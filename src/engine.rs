use crate::config::{ChannelKind, EngineConfig, ShuangpinScheme};
use crate::context::{ContextIndex, RightContextTargets};
use crate::decoder::{
    decode_lattice_full, score_prefix_edge, Candidate, CandidateKind, DecoderHistory, SegmentDetail,
};
use crate::dict_pack::{DictPackEntryConfig, DictPackIndex, DictPackManager, DictPackStats};
use crate::emoji::EmojiMapper;
use crate::input::{InputToken, KeyboardLayout};
use crate::lattice::{build_lattice_from_tokens_at, collect_start_single_char_edges};
use crate::lexicon::Lexicon;
use crate::lm::TrigramLM;
use crate::pinyin::{id_to_syllable, ShuangpinDecoder};
use crate::user_model::{current_unix_ts, UserProfile};
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Storage mode of the active user profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserProfileMode {
    /// Bound to a specific JSON file on disk; commits persist to this file on save.
    File(PathBuf),
    /// Ephemeral in-memory only mode (no profile file bound); learns only in memory
    /// during the current session and never writes to disk.
    InMemory,
}

/// Phase-2 context hint: surrounding text in the active input box + page hotwords / document text.
#[derive(Debug, Clone, Default)]
pub struct ContextHint {
    pub left_context: String,
    pub right_context: String,
    pub page_hotwords: Vec<String>,
    /// Optional one-shot document / page text. For repeated keystrokes on the same page/article,
    /// prefer `ZimeEngine::set_page_context` so the document is indexed once for O(1) lookup.
    pub page_text: String,
}

pub struct ZimeEngine {
    config: EngineConfig,
    layout: KeyboardLayout,
    sp_decoder: ShuangpinDecoder,
    lexicon: Lexicon,
    lm: TrigramLM,
    char_lm: Option<TrigramLM>,
    user_profile: UserProfile,
    user_profile_path: Option<PathBuf>,
    clock_offset_secs: i64,
    /// Tracks consecutive single-char Chinese commits within a short window for automatic phrase learning.
    last_single_commit: Option<(String, Vec<u16>, u64)>,
    /// Rolling recent committed tokens (up to 2) for cross-commit 2-gram/3-gram bridging when
    /// `left_context` is not explicitly supplied on every commit.
    recent_committed: Vec<(String, u64)>,
    /// Persistent Phase-2 surrounding text & pre-indexed page/article context.
    active_left_context: String,
    active_right_context: String,
    active_hotwords: Vec<String>,
    active_context_index: ContextIndex,
    /// Pluggable external domain / hotword dictionary packs (normalized & capped overlay).
    dict_packs: DictPackManager,
    /// Post-ranking Emoji mapper (Rime-ice / OpenCC style: injects Emoji right after matched word).
    emoji_mapper: EmojiMapper,
    workspace_root: Option<PathBuf>,
}

impl ZimeEngine {
    pub fn new(
        config: EngineConfig,
        mut lexicon: Lexicon,
        mut lm: TrigramLM,
        char_lm: Option<TrigramLM>,
    ) -> Self {
        let user_profile = UserProfile {
            half_life_hours: config.user_model.half_life_hours,
            ..UserProfile::default()
        };
        Self::sync_profile_to_lexicon(&user_profile, &mut lexicon);
        if let Some(mlex) = lexicon.mmap_arc() {
            lm.attach_mmap_lexicon_priors(mlex);
        } else {
            lm.attach_lexicon_priors(&lexicon.zh_word_freq);
        }
        let sp_decoder = ShuangpinDecoder::new(config.active_shuangpin());
        let layout = config.spatial.active_layout();
        Self {
            config,
            layout,
            sp_decoder,
            lexicon,
            lm,
            char_lm,
            user_profile,
            user_profile_path: None,
            clock_offset_secs: 0,
            last_single_commit: None,
            recent_committed: Vec::new(),
            active_left_context: String::new(),
            active_right_context: String::new(),
            active_hotwords: Vec::new(),
            active_context_index: ContextIndex::default(),
            dict_packs: DictPackManager::new(),
            emoji_mapper: EmojiMapper::new(),
            workspace_root: None,
        }
    }

    fn sync_profile_to_lexicon(profile: &UserProfile, lexicon: &mut Lexicon) {
        for zw in &profile.zh_words {
            let freq = (50_000.0 + zw.count.weight * 20_000.0) as u64;
            lexicon.add_user_zh_word(&zw.word, &zw.pinyin, freq);
        }
        // Also ensure committed multi-char Chinese words (e.g. `神经` -> `sj`, `好好好` -> `hhh`)
        // remain indexed in `user_jianpin_map` across restarts so they are never truncated out.
        for (word, cnt) in &profile.unigrams {
            let clen = word.chars().count();
            if (2..=6).contains(&clen)
                && cnt.commits >= 1
                && word.chars().all(crate::context::is_cjk_char)
            {
                let freq = (60_000.0 + cnt.weight * 10_000.0) as u64;
                for path in lexicon.phrase_to_syllable_paths(word, 2) {
                    lexicon.add_user_jianpin_word_deferred(word, &path, freq);
                }
            }
        }
        lexicon.finalize_user_jianpin();
        let en_batch: Vec<(&str, u64)> = profile
            .en_words
            .iter()
            .map(|ew| (ew.word.as_str(), (80_000.0 + ew.count.weight * 10_000.0) as u64))
            .collect();
        lexicon.add_user_en_words_batch(&en_batch);
    }

    pub fn from_workspace_dir(root: &Path) -> Result<Self, String> {
        let cfg_path = root.join("config").join("default_config.json");
        let config = if cfg_path.exists() {
            EngineConfig::from_file(&cfg_path)?
        } else {
            EngineConfig::default()
        };
        Self::from_config_in_root(config, root)
    }

    pub fn from_config_in_root(config: EngineConfig, root: &Path) -> Result<Self, String> {
        let resolve = |p: &str| {
            let pb = Path::new(p);
            if pb.is_absolute() {
                pb.to_path_buf()
            } else {
                root.join(pb)
            }
        };

        let zh_paths_owned: Vec<PathBuf> = config
            .zh_dicts
            .iter()
            .map(|p| resolve(p))
            .filter(|p| p.exists())
            .collect();
        if zh_paths_owned.is_empty() {
            return Err("未找到任何可用的中文词库文件".to_string());
        }
        let en_paths_owned: Vec<PathBuf> = config
            .en_dicts
            .iter()
            .map(|p| resolve(p))
            .filter(|p| p.exists())
            .collect();

        let zh_refs: Vec<&Path> = zh_paths_owned.iter().map(|p| p.as_path()).collect();
        let en_refs: Vec<&Path> = en_paths_owned.iter().map(|p| p.as_path()).collect();

        let lex_cache_path = root.join("data").join("lexicon.zlex");
        let mut lexicon = Lexicon::load_or_build_mmap_cache(
            &zh_refs,
            &en_refs,
            config.jianpin_min_freq,
            &lex_cache_path,
        )?;

        let lm = if let Some(bin_rel) = &config.lm_bin {
            let bin_path = resolve(bin_rel);
            if bin_path.exists() {
                TrigramLM::load_binary(&bin_path)?
            } else {
                let mut fallback = TrigramLM::new();
                if let Some(corp_rel) = &config.corpus_path {
                    let corp_path = resolve(corp_rel);
                    if corp_path.exists() {
                        fallback.load_corpus_file(&corp_path)?;
                    }
                }
                fallback
            }
        } else {
            let mut text_lm = TrigramLM::new();
            if let Some(corp_rel) = &config.corpus_path {
                let corp_path = resolve(corp_rel);
                if corp_path.exists() {
                    text_lm.load_corpus_file(&corp_path)?;
                }
            }
            text_lm
        };

        let char_lm = if let Some(clm_rel) = &config.char_lm_bin {
            let clm_path = resolve(clm_rel);
            if clm_path.exists() {
                Some(TrigramLM::load_binary(&clm_path)?)
            } else {
                None
            }
        } else {
            None
        };

        let (user_profile, user_profile_path) =
            if let Some(raw_path) = config.user_model.effective_profile_path() {
                let profile_path = resolve(raw_path);
                let mut profile = if profile_path.exists() {
                    UserProfile::load_from_file(&profile_path).unwrap_or_default()
                } else {
                    UserProfile::default()
                };
                profile.half_life_hours = config.user_model.half_life_hours;
                (profile, Some(profile_path))
            } else {
                let profile = UserProfile {
                    half_life_hours: config.user_model.half_life_hours,
                    ..UserProfile::default()
                };
                (profile, None)
            };
        Self::sync_profile_to_lexicon(&user_profile, &mut lexicon);

        let mut engine = Self::new(config, lexicon, lm, char_lm);
        engine.user_profile = user_profile;
        engine.user_profile_path = user_profile_path;
        engine.workspace_root = Some(root.to_path_buf());
        engine.load_configured_dict_packs(root);
        engine.load_configured_emoji_dicts(root);
        Ok(engine)
    }

    fn load_configured_emoji_dicts(&mut self, root: &Path) {
        self.emoji_mapper.clear();
        for p in &self.config.emoji.dict_paths {
            let pb = Path::new(p);
            let resolved = if pb.is_absolute() {
                pb.to_path_buf()
            } else {
                root.join(pb)
            };
            if resolved.exists() {
                if let Err(err) = self.emoji_mapper.load_from_file(&resolved) {
                    eprintln!("警告: 加载 Emoji 映射表 '{}' 失败: {}", resolved.display(), err);
                }
            }
        }
    }

    pub fn emoji_mapper(&self) -> &EmojiMapper {
        &self.emoji_mapper
    }

    pub fn load_emoji_dict_str(&mut self, content: &str) -> usize {
        self.emoji_mapper.load_from_str(content)
    }

    pub fn reload_emoji_dicts(&mut self) {
        if let Some(root) = self.workspace_root.clone() {
            self.load_configured_emoji_dicts(&root);
        }
    }

    /// Look up whether `word` exists in the base primary trie at `syl_ids`, returning its frequency.
    fn primary_trie_word_freq(&self, word: &str, syl_ids: &[u16]) -> Option<u64> {
        if syl_ids.is_empty() {
            return None;
        }
        let primary = self.lexicon.primary_trie();
        let mut node_idx = 0u32;
        for &sid in syl_ids {
            node_idx = primary.child_of(node_idx, sid)?;
        }
        let cnt = primary.word_count(node_idx);
        for i in 0..cnt {
            let w = primary.word_at(node_idx, i);
            if w.word == word {
                return Some(w.freq);
            }
        }
        None
    }

    /// Populate `display_text` on segments and candidates when:
    /// 1. An active dictionary pack defines an explicit custom display string for `(word, syl_ids)`
    ///    (e.g. `一模一样\tyi mo yi yang\t902\t一模（mú）一样`), OR
    /// 2. `config.decoder.annotate_mispronunciation` is enabled and a multi-char Chinese word matched
    ///    via a non-standard pronunciation (absent at `syl_ids` in base lexicon, present under another
    ///    canonical pronunciation in base lexicon), e.g. `一模（mu）一样`.
    /// `Candidate.text` is NEVER modified so actual commit text remains strictly clean.
    fn annotate_candidates_display(&self, cands: &mut [Candidate]) {
        let active_packs = self.active_dict_packs();
        let auto_annotate = self.config.decoder.annotate_mispronunciation;
        if active_packs.map(|p| p.zh_display.is_empty() && p.zh_display_word.is_empty()).unwrap_or(true)
            && !auto_annotate
        {
            return;
        }

        for cand in cands.iter_mut() {
            let mut any_custom = false;
            for seg in cand.segments.iter_mut() {
                if !matches!(seg.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                    || seg.is_typo
                {
                    continue;
                }
                if let Some(disp) = active_packs.and_then(|p| p.display_text_for(&seg.text, &seg.syl_ids)) {
                    if disp != seg.text {
                        seg.display_text = Some(disp.to_string());
                        any_custom = true;
                        continue;
                    }
                }
                if auto_annotate && seg.syl_ids.len() >= 2 {
                    let chars: Vec<char> = seg.text.chars().collect();
                    if chars.len() == seg.syl_ids.len()
                        && self.primary_trie_word_freq(&seg.text, &seg.syl_ids).is_none()
                    {
                        let mut best_std: Option<(u64, Vec<u16>)> = None;
                        for path in self.lexicon.phrase_to_syllable_paths(&seg.text, 12) {
                            if path.len() == chars.len() && path != seg.syl_ids {
                                if let Some(freq) = self.primary_trie_word_freq(&seg.text, &path) {
                                    if best_std.as_ref().map(|b| freq > b.0).unwrap_or(true) {
                                        best_std = Some((freq, path));
                                    }
                                }
                            }
                        }
                        if let Some((_, std_path)) = best_std {
                            let mut rendered = String::with_capacity(seg.text.len() + 12);
                            let mut diff = false;
                            for (idx, &ch) in chars.iter().enumerate() {
                                rendered.push(ch);
                                if std_path[idx] != seg.syl_ids[idx] {
                                    if let Some(syl_str) = id_to_syllable(std_path[idx]) {
                                        rendered.push('（');
                                        rendered.push_str(syl_str);
                                        rendered.push('）');
                                        diff = true;
                                    }
                                }
                            }
                            if diff {
                                seg.display_text = Some(rendered);
                                any_custom = true;
                            }
                        }
                    }
                }
            }
            if any_custom {
                let mut combined = String::with_capacity(cand.text.len() + 12);
                for seg in &cand.segments {
                    combined.push_str(seg.display_text.as_deref().unwrap_or(&seg.text));
                }
                if combined != cand.text {
                    cand.display_text = Some(combined);
                }
            }
        }
    }

    fn load_configured_dict_packs(&mut self, root: &Path) {
        let configured = self.config.dict_packs.packs.clone();
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        let mut staged_any = false;
        for entry in configured {
            let pb = Path::new(&entry.path);
            let resolved = if pb.is_absolute() {
                pb.to_path_buf()
            } else {
                root.join(pb)
            };
            if resolved.exists() {
                match self.dict_packs.stage_pack_from_file(
                    entry.id.clone(),
                    &resolved,
                    entry.enabled,
                    entry.boost,
                ) {
                    Ok(()) => staged_any = true,
                    Err(err) => eprintln!("警告: 加载词典包 '{}' 失败: {}", entry.id, err),
                }
            }
        }
        if staged_any {
            self.dict_packs.rebuild_index(&self.lexicon, max_boost);
        }
    }

    #[inline]
    fn active_dict_packs(&self) -> Option<&DictPackIndex> {
        if self.config.dict_packs.enabled && !self.dict_packs.index().is_empty() {
            Some(self.dict_packs.index())
        } else {
            None
        }
    }

    pub fn from_config_and_data_dir(config_path: &Path, data_dir: &Path) -> Result<Self, String> {
        let config = EngineConfig::from_file(config_path)?;
        let root = data_dir.parent().unwrap_or(data_dir);
        Self::from_config_in_root(config, root)
    }

    #[inline]
    pub fn effective_now_ts(&self) -> u64 {
        let base = current_unix_ts() as i64;
        (base + self.clock_offset_secs).max(0) as u64
    }

    pub fn advance_virtual_clock_days(&mut self, days: f64) {
        self.clock_offset_secs += (days * 86400.0) as i64;
    }

    pub fn reset_virtual_clock(&mut self) {
        self.clock_offset_secs = 0;
    }

    pub fn decode(&self, input: &str, top_k: usize) -> Vec<Candidate> {
        self.decode_with_context_at(input, top_k, &ContextHint::default(), self.effective_now_ts())
    }

    pub fn decode_at(&self, input: &str, top_k: usize, now_ts: u64) -> Vec<Candidate> {
        self.decode_with_context_at(input, top_k, &ContextHint::default(), now_ts)
    }

    pub fn decode_with_context(
        &self,
        input: &str,
        top_k: usize,
        context: &ContextHint,
    ) -> Vec<Candidate> {
        self.decode_with_context_at(input, top_k, context, self.effective_now_ts())
    }

    pub fn decode_with_context_at(
        &self,
        input: &str,
        top_k: usize,
        context: &ContextHint,
        now_ts: u64,
    ) -> Vec<Candidate> {
        let tokens = InputToken::from_text(input);
        self.decode_tokens_with_context_at(&tokens, top_k, context, now_ts)
    }

    /// Decode a unified `InputToken` stream (physical keys, continuous touch coordinates,
    /// or external soft-key distributions).
    pub fn decode_tokens(&self, tokens: &[InputToken], top_k: usize) -> Vec<Candidate> {
        self.decode_tokens_with_context_at(
            tokens,
            top_k,
            &ContextHint::default(),
            self.effective_now_ts(),
        )
    }

    pub fn decode_tokens_with_context(
        &self,
        tokens: &[InputToken],
        top_k: usize,
        context: &ContextHint,
    ) -> Vec<Candidate> {
        self.decode_tokens_with_context_at(tokens, top_k, context, self.effective_now_ts())
    }

    /// Resolve effective `(left_context, right_context, ContextIndex)` merging per-call hints
    /// with the engine's cached active page/surrounding context (zero-copy when per-call page/hotwords are empty).
    fn resolve_context<'a>(
        &'a self,
        hint: &'a ContextHint,
    ) -> (&'a str, &'a str, Cow<'a, ContextIndex>) {
        let left = if !hint.left_context.is_empty() {
            hint.left_context.as_str()
        } else {
            self.active_left_context.as_str()
        };
        let right = if !hint.right_context.is_empty() {
            hint.right_context.as_str()
        } else {
            self.active_right_context.as_str()
        };
        let need_left_overlay = self.config.context.enabled
            && !left.is_empty()
            && self.active_context_index.needs_left_context_overlay(
                left,
                self.config.context.left_window_chars,
                &self.lexicon,
            );
        let ctx_idx = if hint.page_text.is_empty()
            && hint.page_hotwords.is_empty()
            && !need_left_overlay
        {
            Cow::Borrowed(&self.active_context_index)
        } else {
            let left_tail: String = if need_left_overlay {
                let chars: Vec<char> = left.chars().collect();
                let start = chars
                    .len()
                    .saturating_sub(self.config.context.left_window_chars);
                chars[start..].iter().collect()
            } else {
                String::new()
            };
            let combined_page_text = if left_tail.is_empty() {
                Cow::Borrowed(hint.page_text.as_str())
            } else if hint.page_text.is_empty() {
                Cow::Owned(left_tail)
            } else {
                Cow::Owned(format!("{}\n{}", hint.page_text, left_tail))
            };
            let overlay = ContextIndex::build(
                combined_page_text.as_ref(),
                &hint.page_hotwords,
                &self.lexicon,
                &self.config.context,
            );
            Cow::Owned(self.active_context_index.merged_with(&overlay))
        };
        (left, right, ctx_idx)
    }

    /// Segment a `left_context` string using the engine's dictionary & LM into a `DecoderHistory`.
    pub fn build_left_history(&self, left_context: &str) -> DecoderHistory {
        if !self.config.context.enabled || left_context.is_empty() {
            return DecoderHistory::default();
        }
        DecoderHistory::from_left_context_segmented(
            left_context,
            self.config.context.left_window_chars,
            &self.lexicon,
            &self.lm,
        )
    }

    /// Segment a `right_context` string into terminal right-boundary targets.
    pub fn build_right_targets(&self, right_context: &str) -> Option<RightContextTargets> {
        if !self.config.context.enabled
            || !self.config.context.use_right_context
            || right_context.trim().is_empty()
        {
            return None;
        }
        let rt = RightContextTargets::from_right_context(
            right_context,
            self.config.context.right_window_chars,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_ref(),
        );
        if rt.is_empty() {
            None
        } else {
            Some(rt)
        }
    }

    /// Set persistent input-box left context (text before cursor).
    pub fn set_left_context(&mut self, left: &str) {
        self.active_left_context = left.to_string();
    }

    /// Set persistent input-box right context (text after cursor).
    pub fn set_right_context(&mut self, right: &str) {
        self.active_right_context = right.to_string();
    }

    /// Set both left and right cursor context simultaneously.
    pub fn set_surrounding_context(&mut self, left: &str, right: &str) {
        self.active_left_context = left.to_string();
        self.active_right_context = right.to_string();
    }

    /// Pre-index an entire article / full-page text + explicit frontend hotwords once for O(1) per-keystroke lookup.
    pub fn set_page_context(&mut self, page_text: &str, hotwords: &[String]) {
        self.active_hotwords = hotwords.to_vec();
        self.active_context_index = ContextIndex::build(
            page_text,
            hotwords,
            &self.lexicon,
            &self.config.context,
        );
    }

    /// Replace explicit frontend hotwords while keeping any previously indexed document terms cleared.
    pub fn set_page_hotwords(&mut self, hotwords: &[String]) {
        self.active_hotwords = hotwords.to_vec();
        self.active_context_index = ContextIndex::build(
            "",
            hotwords,
            &self.lexicon,
            &self.config.context,
        );
    }

    /// Append additional frontend hotwords into the active context index without re-indexing the page.
    pub fn add_page_hotwords(&mut self, hotwords: &[String]) {
        self.active_hotwords.extend_from_slice(hotwords);
        self.active_context_index
            .ingest_hotwords(hotwords, &self.lexicon, &self.config.context);
    }

    /// Append additional document / UI element text into the active context index.
    pub fn append_page_text(&mut self, page_text: &str) {
        self.active_context_index
            .ingest_document(page_text, &self.lexicon, &self.config.context);
    }

    /// Clear all surrounding & page/hotword context.
    pub fn clear_context(&mut self) {
        self.active_left_context.clear();
        self.active_right_context.clear();
        self.active_hotwords.clear();
        self.active_context_index.clear();
        self.recent_committed.clear();
    }

    pub fn left_context(&self) -> &str {
        &self.active_left_context
    }

    pub fn right_context(&self) -> &str {
        &self.active_right_context
    }

    pub fn context_index(&self) -> &ContextIndex {
        &self.active_context_index
    }

    pub fn decode_tokens_with_context_at(
        &self,
        tokens: &[InputToken],
        top_k: usize,
        context: &ContextHint,
        now_ts: u64,
    ) -> Vec<Candidate> {
        let (left, _right, _ctx) = self.resolve_context(context);
        let history = self.build_left_history(left);
        self.decode_tokens_with_history_at(tokens, top_k, context, &history, now_ts)
    }

    pub fn decode_tokens_with_history_at(
        &self,
        tokens: &[InputToken],
        top_k: usize,
        context: &ContextHint,
        history: &DecoderHistory,
        now_ts: u64,
    ) -> Vec<Candidate> {
        let (_left, right, ctx_idx) = self.resolve_context(context);
        let right_targets = self.build_right_targets(right);
        let active_ctx = if self.config.context.enabled && !ctx_idx.is_empty() {
            Some(ctx_idx.as_ref())
        } else {
            None
        };
        let active_packs = self.active_dict_packs();
        let lattice = build_lattice_from_tokens_at(
            tokens,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_ref(),
            active_ctx,
            active_packs,
            if self.config.user_model.enabled {
                Some(&self.user_profile)
            } else {
                None
            },
            now_ts,
        );
        let mut cands = decode_lattice_full(
            &lattice,
            &self.config,
            &self.lm,
            self.char_lm.as_ref(),
            Some(&self.user_profile),
            history,
            right_targets.as_ref(),
            active_ctx,
            active_packs,
            now_ts,
            top_k,
        );
        self.annotate_candidates_display(&mut cands);
        cands
    }

    /// Generate a real-IME candidate list combining:
    /// 1. Top full-sentence candidates (`CandidateKind::Full`)
    /// 2. Prefix multi-character words/phrases (`CandidateKind::PrefixWord`)
    /// 3. Exhaustive single-character / single-unit candidates (`CandidateKind::SingleChar`)
    ///
    /// Used for partial selection and single-character commit.
    pub fn decode_ime_candidates(
        &self,
        input: &str,
        full_limit: usize,
        max_total: usize,
    ) -> Vec<Candidate> {
        let tokens = InputToken::from_text(input);
        let history = self.build_left_history(&self.active_left_context);
        self.decode_ime_candidates_with_history(
            &tokens,
            &ContextHint::default(),
            &history,
            full_limit,
            max_total,
        )
    }

    pub fn decode_ime_candidates_with_history(
        &self,
        tokens: &[InputToken],
        context: &ContextHint,
        history: &DecoderHistory,
        full_limit: usize,
        max_total: usize,
    ) -> Vec<Candidate> {
        let n = tokens.len();
        if n == 0 || max_total == 0 {
            return Vec::new();
        }
        let now_ts = self.effective_now_ts();
        let active_user = Some(&self.user_profile);
        let (_left, right, ctx_idx) = self.resolve_context(context);
        let right_targets = self.build_right_targets(right);
        let active_ctx = if self.config.context.enabled && !ctx_idx.is_empty() {
            Some(ctx_idx.as_ref())
        } else {
            None
        };
        let active_packs = self.active_dict_packs();

        let lattice = build_lattice_from_tokens_at(
            tokens,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_ref(),
            active_ctx,
            active_packs,
            if self.config.user_model.enabled {
                Some(&self.user_profile)
            } else {
                None
            },
            now_ts,
        );

        let effective_full = full_limit.max(1);
        let full_cands = decode_lattice_full(
            &lattice,
            &self.config,
            &self.lm,
            self.char_lm.as_ref(),
            active_user,
            history,
            right_targets.as_ref(),
            active_ctx,
            active_packs,
            now_ts,
            effective_full,
        );

        let top_first_channel = full_cands
            .first()
            .and_then(|c| c.segments.first())
            .map(|s| s.channel);

        // Collect multi-char prefix words from position 0 (end < n)
        let mut prefix_words: Vec<(f64, Candidate)> = Vec::new();
        if n > 1 {
            for edge in &lattice.edges_from[0] {
                if edge.end >= n || edge.channel == ChannelKind::Raw {
                    continue;
                }
                let char_cnt = edge.text.chars().count();
                let is_multi_unit = char_cnt >= 2
                    || (matches!(edge.channel, ChannelKind::English | ChannelKind::Number)
                        && edge.end >= 2);
                if !is_multi_unit {
                    continue;
                }
                let raw = lattice.raw_slice(edge.start, edge.end);
                let (mut score, seg) = score_prefix_edge(
                    edge,
                    raw,
                    lattice.len,
                    history,
                    &self.config,
                    &self.lm,
                    self.char_lm.as_ref(),
                    active_user,
                    active_ctx,
                    active_packs,
                    now_ts,
                );
                if top_first_channel == Some(edge.channel) {
                    score += 1.5;
                }
                let rank_score = score + 0.35 * (edge.end as f64);
                let mut consumed = edge.end;
                while consumed < n && lattice.is_sep[consumed] {
                    consumed += 1;
                }
                prefix_words.push((
                    rank_score,
                    Candidate {
                        text: edge.text.clone(),
                        display_text: None,
                        score,
                        eos_lm_score: 0.0,
                        consumed_len: consumed,
                        kind: CandidateKind::PrefixWord,
                        segments: vec![seg],
                    },
                ));
            }
            prefix_words.sort_by(|a, b| b.0.total_cmp(&a.0));
        }

        // Collect exhaustive single-char / single-unit candidates at position 0
        let single_cands = self.score_start_single_chars(
            tokens,
            &lattice,
            history,
            active_ctx,
            top_first_channel,
            now_ts,
            max_total,
        );

        let mut out: Vec<Candidate> = Vec::with_capacity(max_total.min(64));
        let mut seen: HashSet<(String, usize)> = HashSet::new();

        // 1. Top full-sentence candidates
        for c in full_cands {
            if seen.insert((c.text.clone(), c.consumed_len)) {
                out.push(c);
                if out.len() >= max_total {
                    break;
                }
            }
        }

        // 2. Top prefix multi-char word candidates (up to 4)
        let mut prefix_added = 0usize;
        for (_, c) in prefix_words {
            if seen.insert((c.text.clone(), c.consumed_len)) {
                out.push(c);
                prefix_added += 1;
                if prefix_added >= 4 || out.len() >= max_total {
                    break;
                }
            }
        }

        // 3. Exhaustive single-char / single-unit candidates
        for c in single_cands {
            if out.len() >= max_total {
                break;
            }
            if seen.insert((c.text.clone(), c.consumed_len)) {
                out.push(c);
            }
        }

        // 4. Raw fallback if no candidate matched at all
        if out.is_empty() {
            if let Some(raw_edge) = lattice.edges_from[0].first() {
                let raw = lattice.raw_slice(raw_edge.start, raw_edge.end);
                let (score, seg) = score_prefix_edge(
                    raw_edge,
                    raw,
                    lattice.len,
                    history,
                    &self.config,
                    &self.lm,
                    self.char_lm.as_ref(),
                    active_user,
                    active_ctx,
                    active_packs,
                    now_ts,
                );
                out.push(Candidate {
                    text: raw_edge.text.clone(),
                    display_text: None,
                    score,
                    eos_lm_score: 0.0,
                    consumed_len: raw_edge.end,
                    kind: CandidateKind::SingleChar,
                    segments: vec![seg],
                });
            }
        }

        self.annotate_candidates_display(&mut out);
        if self.config.emoji.enabled && !self.emoji_mapper.is_empty() {
            out = self
                .emoji_mapper
                .augment_candidates(out, self.config.emoji.max_per_word, max_total);
        }
        out
    }

    /// Generate pure single-character / single-unit candidates starting at position 0 (exhaustive,
    /// suitable for single-char mode and paging through all homophones).
    pub fn decode_single_chars_with_history(
        &self,
        tokens: &[InputToken],
        context: &ContextHint,
        history: &DecoderHistory,
        max_total: usize,
    ) -> Vec<Candidate> {
        if tokens.is_empty() || max_total == 0 {
            return Vec::new();
        }
        let now_ts = self.effective_now_ts();
        let (_left, _right, ctx_idx) = self.resolve_context(context);
        let active_ctx = if self.config.context.enabled && !ctx_idx.is_empty() {
            Some(ctx_idx.as_ref())
        } else {
            None
        };
        let active_packs = self.active_dict_packs();
        let win_len = tokens.len().min(6);
        let slice = &tokens[..win_len];
        let lattice = build_lattice_from_tokens_at(
            slice,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_ref(),
            active_ctx,
            active_packs,
            if self.config.user_model.enabled {
                Some(&self.user_profile)
            } else {
                None
            },
            now_ts,
        );
        let top1 = decode_lattice_full(
            &lattice,
            &self.config,
            &self.lm,
            self.char_lm.as_ref(),
            Some(&self.user_profile),
            history,
            None,
            active_ctx,
            active_packs,
            now_ts,
            1,
        );
        let top_first_channel = top1
            .first()
            .and_then(|c| c.segments.first())
            .map(|s| s.channel);

        let mut list = self.score_start_single_chars(
            slice,
            &lattice,
            history,
            active_ctx,
            top_first_channel,
            now_ts,
            max_total,
        );
        if list.is_empty() {
            if let Some(raw_edge) = lattice.edges_from[0].first() {
                let raw = lattice.raw_slice(raw_edge.start, raw_edge.end);
                let (score, seg) = score_prefix_edge(
                    raw_edge,
                    raw,
                    lattice.len,
                    history,
                    &self.config,
                    &self.lm,
                    self.char_lm.as_ref(),
                    Some(&self.user_profile),
                    active_ctx,
                    active_packs,
                    now_ts,
                );
                list.push(Candidate {
                    text: raw_edge.text.clone(),
                    display_text: None,
                    score,
                    eos_lm_score: 0.0,
                    consumed_len: raw_edge.end,
                    kind: CandidateKind::SingleChar,
                    segments: vec![seg],
                });
            }
        }
        self.annotate_candidates_display(&mut list);
        if self.config.emoji.enabled && !self.emoji_mapper.is_empty() {
            list = self
                .emoji_mapper
                .augment_candidates(list, self.config.emoji.max_per_word, max_total);
        }
        list
    }

    #[allow(clippy::too_many_arguments)]
    fn score_start_single_chars(
        &self,
        tokens: &[InputToken],
        lattice: &crate::lattice::Lattice,
        history: &DecoderHistory,
        active_ctx: Option<&ContextIndex>,
        preferred_channel: Option<ChannelKind>,
        now_ts: u64,
        max_total: usize,
    ) -> Vec<Candidate> {
        let edges = collect_start_single_char_edges(
            tokens,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_ref(),
        );
        let active_packs = self.active_dict_packs();
        let mut scored: Vec<(f64, Candidate)> = Vec::with_capacity(edges.len());
        for edge in edges {
            let raw = lattice.raw_slice(edge.start, edge.end);
            let (score, seg) = score_prefix_edge(
                &edge,
                raw,
                lattice.len,
                history,
                &self.config,
                &self.lm,
                self.char_lm.as_ref(),
                Some(&self.user_profile),
                active_ctx,
                active_packs,
                now_ts,
            );
            let mut rank_score = score;
            if preferred_channel == Some(edge.channel) {
                rank_score += 1.8;
            }
            let mut consumed = edge.end;
            while consumed < lattice.len && lattice.is_sep[consumed] {
                consumed += 1;
            }
            scored.push((
                rank_score,
                Candidate {
                    text: edge.text,
                    display_text: None,
                    score,
                    eos_lm_score: 0.0,
                    consumed_len: consumed,
                    kind: CandidateKind::SingleChar,
                    segments: vec![seg],
                },
            ));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut seen: HashSet<(String, usize)> = HashSet::new();
        let mut out = Vec::with_capacity(max_total.min(scored.len()));
        for (_, c) in scored {
            if seen.insert((c.text.clone(), c.consumed_len)) {
                out.push(c);
                if out.len() >= max_total {
                    break;
                }
            }
        }
        out
    }

    /// Parse mixed text + inline `@(x,y)` touch coordinate syntax and decode.
    pub fn decode_mixed(&self, mixed_input: &str, top_k: usize) -> Result<Vec<Candidate>, String> {
        self.decode_mixed_with_context(mixed_input, top_k, &ContextHint::default())
    }

    pub fn decode_mixed_with_context(
        &self,
        mixed_input: &str,
        top_k: usize,
        context: &ContextHint,
    ) -> Result<Vec<Candidate>, String> {
        let tokens = InputToken::parse_mixed(mixed_input)?;
        Ok(self.decode_tokens_with_context(&tokens, top_k, context))
    }

    pub fn keyboard_layout(&self) -> &KeyboardLayout {
        &self.layout
    }

    pub fn set_keyboard_layout(&mut self, layout: KeyboardLayout) {
        self.config.spatial.layout_name = layout.name.clone();
        self.config.spatial.custom_layout = Some(layout.clone());
        self.layout = layout;
    }

    pub fn set_keyboard_layout_by_name(&mut self, name: &str) -> Result<(), String> {
        let layout = KeyboardLayout::by_name(name)
            .ok_or_else(|| format!("未知键盘布局 '{}'，可选: qwerty / mobile", name))?;
        self.config.spatial.layout_name = layout.name.clone();
        self.config.spatial.custom_layout = None;
        self.layout = layout;
        Ok(())
    }

    /// Project any `InputToken` into the unified high-dimensional continuous vector space.
    pub fn token_embedding(&self, token: &InputToken) -> Vec<f32> {
        token.to_embedding(&self.layout, &self.config.spatial)
    }

    /// Project any `InputToken` into a sparse soft-key log-probability distribution.
    pub fn token_soft_keys(&self, token: &InputToken) -> Vec<(char, f64)> {
        token.to_soft_keys(&self.layout, &self.config.spatial)
    }

    /// Record a committed candidate into the personalized time-decaying 1/2/3-gram LM.
    pub fn commit_candidate(&mut self, cand: &Candidate) {
        let ts = self.effective_now_ts();
        self.commit_candidate_at(cand, ts);
    }

    pub fn commit_candidate_at(&mut self, cand: &Candidate, now_ts: u64) {
        self.commit_segments_at(&cand.segments, now_ts);
    }

    /// Record an assembled sequence of committed segments into the personalized time-decaying LM.
    pub fn commit_segments(&mut self, segments: &[SegmentDetail]) {
        let ts = self.effective_now_ts();
        self.commit_composed_segments_at(segments, false, ts);
    }

    pub fn commit_segments_at(&mut self, segments: &[SegmentDetail], now_ts: u64) {
        self.commit_composed_segments_at(segments, false, now_ts);
    }

    /// Record committed segments with automatic user-phrase learning:
    /// - When `from_partial_selection` is true (user manually stitched 2+ pieces like `流` + `式`),
    ///   automatically learns contiguous 2..=4 char Chinese phrases into `user_profile.zh_words`
    ///   and live `lexicon`.
    /// - Also detects consecutive single-char Chinese commits within 10s (e.g., `流` then `式`)
    ///   and automatically synthesizes the compound phrase (`流式`).
    pub fn commit_composed_segments(
        &mut self,
        segments: &[SegmentDetail],
        from_partial_selection: bool,
    ) {
        let ts = self.effective_now_ts();
        self.commit_composed_segments_at(segments, from_partial_selection, ts);
    }

    pub fn commit_composed_segments_at(
        &mut self,
        segments: &[SegmentDetail],
        from_partial_selection: bool,
        now_ts: u64,
    ) {
        self.commit_segments_with_left_context_at(segments, None, from_partial_selection, now_ts);
    }

    /// Record committed segments bridged with `left_context` (or `self.active_left_context` /
    /// recent commits within 30s) so typing one word or symbol at a time naturally learns real
    /// personalized 2-grams and 3-grams!
    pub fn commit_segments_with_left_context(
        &mut self,
        segments: &[SegmentDetail],
        left_context: Option<&str>,
        from_partial_selection: bool,
    ) {
        let ts = self.effective_now_ts();
        self.commit_segments_with_left_context_at(segments, left_context, from_partial_selection, ts);
    }

    pub fn commit_segments_with_left_context_at(
        &mut self,
        segments: &[SegmentDetail],
        left_context: Option<&str>,
        from_partial_selection: bool,
        now_ts: u64,
    ) {
        let tokens: Vec<String> = segments
            .iter()
            .map(|s| {
                if s.channel == ChannelKind::English {
                    s.text.to_ascii_lowercase()
                } else {
                    s.text.clone()
                }
            })
            .collect();

        // Determine (prev2, prev1) context bridge:
        // 1. Explicit `left_context` or engine's `active_left_context` (segmented via dictionary!)
        // 2. Fallback to rolling `recent_committed` within 30 seconds for word-by-word typing!
        let eff_left = left_context
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                if !self.active_left_context.trim().is_empty() {
                    Some(self.active_left_context.as_str())
                } else {
                    None
                }
            });

        let (prev2, prev1) = if let Some(left_str) = eff_left {
            let hist = self.build_left_history(left_str);
            (hist.prev2_word, hist.prev1_word)
        } else {
            // Keep only commits within the last 30 seconds
            self.recent_committed
                .retain(|(_, ts)| now_ts.saturating_sub(*ts) <= 30 && *ts <= now_ts);
            match self.recent_committed.len() {
                0 => ("<s>".to_string(), "<s>".to_string()),
                1 => ("<s>".to_string(), self.recent_committed[0].0.clone()),
                len => (
                    self.recent_committed[len - 2].0.clone(),
                    self.recent_committed[len - 1].0.clone(),
                ),
            }
        };

        self.user_profile
            .record_commit_tokens_with_history(&prev2, &prev1, &tokens, now_ts);

        // Record keystroke-conditioned selection preferences (e.g. `yg` -> `应该`),
        // keeping short-code / Jianpin choices independent from full-Shuangpin frequency (`yige` -> `一个`).
        // Never record preferences from hard-typo segments so accidental typo commits cannot hijack exact words.
        for (seg, tok) in segments.iter().zip(tokens.iter()) {
            if !matches!(seg.channel, ChannelKind::Symbol | ChannelKind::Raw)
                && !seg.is_typo
                && seg.raw.len() >= 2
            {
                self.user_profile
                    .record_code_pref(&seg.raw, tok, 1.0, now_ts);
            }
            // Keep existing custom user dictionary entries (`zh_words`/`en_words`) fresh on every re-commit
            if seg.channel == ChannelKind::English {
                self.user_profile
                    .reinforce_existing_en_word(&seg.text, 1.0, now_ts);
            } else if matches!(
                seg.channel,
                ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
            ) {
                self.user_profile
                    .reinforce_existing_zh_word(&seg.text, 1.0, now_ts);
                // Index committed multi-char Chinese words into `user_jianpin_map` (e.g. `神经` -> `sj`)
                // so frequently committed words are never truncated out of Jianpin candidates!
                let clen = seg.text.chars().count();
                if (2..=6).contains(&clen) && !seg.is_typo {
                    if seg.syl_ids.len() == clen {
                        self.lexicon
                            .add_user_jianpin_word(&seg.text, &seg.syl_ids, 140_000);
                    } else if seg.text.chars().all(crate::context::is_cjk_char) {
                        for path in self.lexicon.phrase_to_syllable_paths(&seg.text, 2) {
                            self.lexicon
                                .add_user_jianpin_word(&seg.text, &path, 140_000);
                        }
                    }
                }
            }
        }

        // Update rolling recent_committed tail (last 2 tokens)
        for t in &tokens {
            self.recent_committed.push((t.clone(), now_ts));
        }
        if self.recent_committed.len() > 2 {
            let drop_n = self.recent_committed.len() - 2;
            self.recent_committed.drain(0..drop_n);
        }

        let is_zh_pinyin_seg = |s: &SegmentDetail| -> bool {
            matches!(s.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                && !s.syl_ids.is_empty()
                && s.text.chars().count() == s.syl_ids.len()
        };

        // 0. Auto-learn OOV Chinese segments committed from ContextIndex or DictPackIndex
        //    (e.g. `焚诀`, `未审先知`, `光遇`) so once successfully committed, they persist into
        //    the user dictionary and Jianpin index even after leaving that context!
        for seg in segments {
            if is_zh_pinyin_seg(seg)
                && (seg.ctx_score > 0.0 || seg.pack_score > 0.0)
                && !seg.is_typo
                && (2..=6).contains(&seg.text.chars().count())
                && !self.lexicon.contains_base_zh_word(&seg.text)
            {
                self.learn_auto_phrase_at(&seg.text, &seg.syl_ids, now_ts);
                if seg.raw.len() >= 2 {
                    self.user_profile
                        .record_code_pref(&seg.raw, &seg.text, 1.5, now_ts);
                }
            }
        }

        // 0.5. Auto-learn contiguous 2..=4 char context-boosted Chinese runs (e.g. `未审` + `先知` -> `未审先知`)
        //      and repeated-character utterances (e.g. `好` + `好` + `好` -> `好好好` so `hhh` works!).
        {
            let mut idx = 0;
            while idx < segments.len() {
                if !is_zh_pinyin_seg(&segments[idx]) {
                    idx += 1;
                    continue;
                }
                let start = idx;
                while idx < segments.len() && is_zh_pinyin_seg(&segments[idx]) {
                    idx += 1;
                }
                let run = &segments[start..idx];
                if run.len() >= 2 {
                    let total_chars: usize = run.iter().map(|s| s.text.chars().count()).sum();
                    if (2..=4).contains(&total_chars) {
                        let any_ctx = run.iter().any(|s| s.ctx_score > 0.0);
                        let word: String = run.iter().map(|s| s.text.as_str()).collect();
                        let mut chars_it = word.chars();
                        let all_same_char = chars_it
                            .next()
                            .map(|first| chars_it.all(|c| c == first))
                            .unwrap_or(false);
                        let is_whole_commit = start == 0 && idx == segments.len();
                        let should_learn = (any_ctx && !self.lexicon.contains_base_zh_word(&word))
                            || (is_whole_commit && all_same_char && total_chars >= 3);
                        if should_learn {
                            let syls: Vec<u16> = run
                                .iter()
                                .flat_map(|s| s.syl_ids.iter().copied())
                                .collect();
                            self.learn_auto_phrase_at(&word, &syls, now_ts);
                            let raw_all: String = run.iter().map(|s| s.raw.as_str()).collect();
                            if raw_all.len() >= 2 {
                                self.user_profile
                                    .record_code_pref(&raw_all, &word, 1.5, now_ts);
                            }
                        }
                    }
                }
            }
        }

        // 0.75. Auto-learn frequent ASCII / code-compound runs (e.g. `zime` + `4` + `windows` ->
        //       `zime4windows`, `zime` + `-` + `core` -> `zime-core`, or custom OOV English terms)
        //       so typing a short prefix like `zime` directly surfaces them once used frequently.
        {
            let is_ascii_compound_seg = |s: &SegmentDetail| -> bool {
                if s.is_typo || s.text.is_empty() || !s.text.is_ascii() {
                    return false;
                }
                match s.channel {
                    ChannelKind::English | ChannelKind::Raw => s.text.bytes().all(|b| {
                        b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/')
                    }),
                    ChannelKind::Number => s.text.bytes().all(|b| b.is_ascii_digit()),
                    ChannelKind::Symbol => matches!(s.text.as_str(), "-" | "_" | "." | "/"),
                    _ => false,
                }
            };

            let mut idx = 0;
            while idx < segments.len() {
                if !is_ascii_compound_seg(&segments[idx]) {
                    idx += 1;
                    continue;
                }
                let start = idx;
                while idx < segments.len() && is_ascii_compound_seg(&segments[idx]) {
                    idx += 1;
                }
                let run = &segments[start..idx];
                let compound: String = run.iter().map(|s| s.text.as_str()).collect();
                if !crate::user_model::is_valid_ascii_completion(&compound) {
                    continue;
                }
                let has_digit_or_sep = compound
                    .bytes()
                    .any(|b| b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.' | b'/'));
                let has_raw = run.iter().any(|s| s.channel == ChannelKind::Raw);
                let compound_lower = compound.to_ascii_lowercase();
                let is_oov_en = !self.lexicon.en_words.contains_key(&compound_lower);
                if run.len() >= 2 {
                    if has_digit_or_sep || has_raw || is_oov_en {
                        self.user_profile
                            .add_or_boost_en_word(&compound, 1.0, now_ts);
                        if !has_digit_or_sep {
                            self.lexicon.add_user_en_word(&compound, 140_000);
                        }
                        let raw_all: String = run.iter().map(|s| s.raw.as_str()).collect();
                        if (2..=24).contains(&raw_all.len()) {
                            self.user_profile.record_code_pref(
                                &raw_all,
                                &compound_lower,
                                1.2,
                                now_ts,
                            );
                        }
                    }
                } else if run[0].channel == ChannelKind::English
                    && (has_digit_or_sep || is_oov_en)
                    && !self
                        .user_profile
                        .en_words
                        .iter()
                        .any(|w| w.word.eq_ignore_ascii_case(&compound))
                {
                    self.user_profile.en_words.push(crate::user_model::UserEnWord {
                        word: compound,
                        count: crate::user_model::DecayedCount::new(1.0, now_ts),
                    });
                }
            }
        }

        // 1. Auto-learn compound phrases stitched via partial selection (e.g. `流` + `式` -> `流式`)
        if from_partial_selection {
            let mut idx = 0;
            while idx < segments.len() {
                if !is_zh_pinyin_seg(&segments[idx]) {
                    idx += 1;
                    continue;
                }
                let start = idx;
                while idx < segments.len() && is_zh_pinyin_seg(&segments[idx]) {
                    idx += 1;
                }
                let run = &segments[start..idx];
                if run.len() >= 2 {
                    let total_chars: usize = run.iter().map(|s| s.text.chars().count()).sum();
                    if (2..=4).contains(&total_chars) {
                        let word: String = run.iter().map(|s| s.text.as_str()).collect();
                        let syls: Vec<u16> = run
                            .iter()
                            .flat_map(|s| s.syl_ids.iter().copied())
                            .collect();
                        self.learn_auto_phrase_at(&word, &syls, now_ts);
                        let raw_all: String = run.iter().map(|s| s.raw.as_str()).collect();
                        if raw_all.len() >= 2 {
                            self.user_profile
                                .record_code_pref(&raw_all, &word, 1.5, now_ts);
                        }
                    } else {
                        // Inside a longer stitched sentence, learn adjacent single-char sub-runs (2..=4 chars)
                        let mut j = 0;
                        while j < run.len() {
                            if run[j].text.chars().count() != 1 {
                                j += 1;
                                continue;
                            }
                            let sub_start = j;
                            while j < run.len() && run[j].text.chars().count() == 1 {
                                j += 1;
                            }
                            let sub = &run[sub_start..j];
                            if (2..=4).contains(&sub.len()) {
                                let word: String = sub.iter().map(|s| s.text.as_str()).collect();
                                let syls: Vec<u16> = sub
                                    .iter()
                                    .flat_map(|s| s.syl_ids.iter().copied())
                                    .collect();
                                self.learn_auto_phrase_at(&word, &syls, now_ts);
                                let raw_all: String = sub.iter().map(|s| s.raw.as_str()).collect();
                                if raw_all.len() >= 2 {
                                    self.user_profile
                                        .record_code_pref(&raw_all, &word, 1.5, now_ts);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Also detect consecutive standalone single-char commits within 10s (e.g. `lq`->`流`, then `ui`->`式`)
        //    Only stitch when `eff_left` (if present) actually ends with `prev_word`, preventing
        //    unrelated single-char commits after cursor moves or backspaces from forming garbage phrases!
        if segments.len() == 1
            && is_zh_pinyin_seg(&segments[0])
            && segments[0].text.chars().count() == 1
        {
            let cur_text = segments[0].text.clone();
            let cur_syls = segments[0].syl_ids.clone();
            if let Some((prev_word, prev_syls, prev_ts)) = self.last_single_commit.clone() {
                let eff_left_now = left_context
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| {
                        if !self.active_left_context.trim().is_empty() {
                            Some(self.active_left_context.as_str())
                        } else {
                            None
                        }
                    });
                let adjacent_in_left = eff_left_now.is_none_or(|l| l.ends_with(&prev_word));
                if adjacent_in_left && now_ts.saturating_sub(prev_ts) <= 10 {
                    let combined_chars = prev_word.chars().count() + 1;
                    if (2..=4).contains(&combined_chars) {
                        let mut syls = prev_syls;
                        syls.extend_from_slice(&cur_syls);
                        let combined = format!("{}{}", prev_word, cur_text);
                        self.learn_auto_phrase_at(&combined, &syls, now_ts);
                        self.last_single_commit = Some((combined, syls, now_ts));
                        return;
                    }
                }
            }
            self.last_single_commit = Some((cur_text, cur_syls, now_ts));
        } else {
            self.last_single_commit = None;
        }
    }

    fn learn_auto_phrase_at(&mut self, word: &str, syl_ids: &[u16], now_ts: u64) {
        let syl_strs: Option<Vec<&str>> = syl_ids.iter().map(|&id| id_to_syllable(id)).collect();
        if let Some(parts) = syl_strs {
            let pinyin = parts.join(" ");
            self.lexicon.add_user_zh_word(word, &pinyin, 140_000);
            self.user_profile
                .add_or_boost_zh_word(word, &pinyin, 3.5, now_ts);
        }
    }

    /// Add a custom Chinese word to the user dictionary and live lexicon immediately.
    pub fn add_user_zh_word(&mut self, word: &str, pinyin: &str) -> Result<(), String> {
        let ts = self.effective_now_ts();
        self.add_user_zh_word_at(word, pinyin, ts)
    }

    pub fn add_user_zh_word_at(
        &mut self,
        word: &str,
        pinyin: &str,
        now_ts: u64,
    ) -> Result<(), String> {
        if !self.lexicon.add_user_zh_word(word, pinyin, 120_000) {
            return Err(format!("拼音 '{}' 包含无法识别的音节", pinyin));
        }
        self.user_profile
            .add_or_boost_zh_word(word, pinyin, 2.0, now_ts);
        Ok(())
    }

    /// Add a custom English word to the user dictionary and live lexicon immediately.
    pub fn add_user_en_word(&mut self, word: &str) {
        let ts = self.effective_now_ts();
        self.add_user_en_word_at(word, ts);
    }

    pub fn add_user_en_word_at(&mut self, word: &str, now_ts: u64) {
        self.lexicon.add_user_en_word(word, 95_000);
        self.user_profile.add_or_boost_en_word(word, 2.0, now_ts);
    }

    /// Record a direct raw-English commit (e.g. pressing Enter during composition to output
    /// raw ASCII English such as `antigravity` or `neon`): automatically inserts OOV ASCII words
    /// into the user English lexicon, reinforces user N-grams, and records `code_prefs` so the
    /// word can surface directly on the next input.
    pub fn commit_raw_english_with_left_context(&mut self, raw_en: &str, left_context: &str) {
        let now_ts = self.effective_now_ts();
        self.commit_raw_english_with_left_context_at(raw_en, left_context, now_ts);
    }

    pub fn commit_raw_english_with_left_context_at(
        &mut self,
        raw_en: &str,
        left_context: &str,
        now_ts: u64,
    ) {
        let trimmed = raw_en.trim();
        let len = trimmed.len();
        if !self.config.user_model.enabled || !(2..=32).contains(&len) {
            return;
        }
        // Only auto-learn clean ASCII alphabetic words (or alpha+digit identifiers starting with a letter)
        // so accidental raw keystrokes or punctuation strings don't pollute the English dictionary.
        let is_clean_alpha = trimmed.bytes().all(|b| b.is_ascii_alphabetic());
        if !is_clean_alpha {
            return;
        }
        self.add_user_en_word_at(trimmed, now_ts);
        let lower = trimmed.to_ascii_lowercase();
        self.user_profile
            .record_code_pref(&lower, &lower, 2.0, now_ts);
        let seg = SegmentDetail {
            raw: lower,
            raw_parts: Vec::new(),
            text: trimmed.to_string(),
            display_text: None,
            channel: ChannelKind::English,
            syl_ids: Vec::new(),
            lm_score: 0.0,
            char_lm_score: 0.0,
            user_score: 0.0,
            ctx_score: 0.0,
            pack_score: 0.0,
            typo_score: 0.0,
            is_typo: false,
            lex_score: 0.0,
            channel_score: 0.0,
            switch_score: 0.0,
        };
        let left_opt = if left_context.is_empty() {
            None
        } else {
            Some(left_context)
        };
        self.commit_segments_with_left_context_at(&[seg], left_opt, false, now_ts);
    }

    fn resolve_profile_path(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.to_path_buf()
        } else if let Some(root) = &self.workspace_root {
            root.join(path)
        } else {
            path.to_path_buf()
        }
    }

    pub fn user_profile(&self) -> &UserProfile {
        &self.user_profile
    }

    pub fn user_profile_mut(&mut self) -> &mut UserProfile {
        &mut self.user_profile
    }

    /// Current user profile storage mode (`File(path)` or `InMemory`).
    pub fn user_profile_mode(&self) -> UserProfileMode {
        match &self.user_profile_path {
            Some(p) => UserProfileMode::File(p.clone()),
            None => UserProfileMode::InMemory,
        }
    }

    /// Bound JSON file path for the active user profile, or `None` in ephemeral in-memory mode.
    pub fn user_profile_path(&self) -> Option<&Path> {
        self.user_profile_path.as_deref()
    }

    /// Returns `true` when no profile JSON file is bound (ephemeral in-memory mode, never persisted).
    pub fn is_in_memory_profile(&self) -> bool {
        self.user_profile_path.is_none()
    }

    /// Switch to an isolated user profile backed by a specific JSON file (e.g. `work.json`, `game.json`).
    /// - If `save_previous` is `true` and the previous mode was file-backed, saves the previous profile first.
    /// - Completely clears all previous profile words from the live lexicon overlay and cross-commit
    ///   buffers so zero learned memory leaks across profiles.
    /// - Loads the target JSON if it exists, or starts with a fresh empty profile if it does not yet exist.
    /// - Preserves all active context awareness state (`left_context`, `right_context`, `page_context`,
    ///   hotwords) and external dictionary packs untouched.
    pub fn switch_user_profile(
        &mut self,
        path: &Path,
        save_previous: bool,
    ) -> Result<PathBuf, String> {
        let raw_str = path.to_string_lossy();
        if raw_str.trim().is_empty() {
            self.use_in_memory_profile(save_previous)?;
            return Ok(PathBuf::new());
        }
        let resolved = self.resolve_profile_path(path);

        if save_previous {
            if let Some(old_path) = &self.user_profile_path {
                self.user_profile.save_to_file(old_path)?;
            }
        }

        let mut next_profile = if resolved.exists() {
            UserProfile::load_from_file(&resolved)?
        } else {
            UserProfile::default()
        };
        next_profile.half_life_hours = self.config.user_model.half_life_hours;

        self.lexicon.clear_user_words();
        Self::sync_profile_to_lexicon(&next_profile, &mut self.lexicon);
        self.user_profile = next_profile;
        self.user_profile_path = Some(resolved.clone());
        self.config.user_model.profile_path = raw_str.into_owned();
        self.last_single_commit = None;
        self.recent_committed.clear();
        Ok(resolved)
    }

    /// Switch to an isolated ephemeral in-memory profile (no JSON file bound).
    /// - If `save_previous` is `true` and the previous mode was file-backed, saves the previous profile first.
    /// - Starts with a completely clean in-memory profile; new typing is learned in memory only and
    ///   never persisted to disk.
    /// - Preserves all active context awareness state (`left_context`, `right_context`, `page_context`,
    ///   hotwords) and external dictionary packs untouched.
    pub fn use_in_memory_profile(&mut self, save_previous: bool) -> Result<(), String> {
        if save_previous {
            if let Some(old_path) = &self.user_profile_path {
                self.user_profile.save_to_file(old_path)?;
            }
        }

        let fresh = UserProfile {
            half_life_hours: self.config.user_model.half_life_hours,
            ..UserProfile::default()
        };

        self.lexicon.clear_user_words();
        self.user_profile = fresh;
        self.user_profile_path = None;
        self.config.user_model.profile_path.clear();
        self.last_single_commit = None;
        self.recent_committed.clear();
        Ok(())
    }

    /// Persist the active user profile to disk if (and only if) bound to a JSON file.
    /// In ephemeral in-memory mode (`None`), writes nothing to disk and returns `Ok(None)`.
    pub fn save_user_profile_if_persistent(&self) -> Result<Option<PathBuf>, String> {
        let Some(path) = &self.user_profile_path else {
            return Ok(None);
        };
        self.user_profile.save_to_file(path)?;
        Ok(Some(path.clone()))
    }

    /// Persist the active user profile to disk when bound to a JSON file.
    /// In ephemeral in-memory mode, performs no disk write and returns `Ok(PathBuf::new())`.
    pub fn save_user_profile(&self) -> Result<PathBuf, String> {
        match self.save_user_profile_if_persistent()? {
            Some(path) => Ok(path),
            None => Ok(PathBuf::new()),
        }
    }

    pub fn reset_user_profile(&mut self) {
        let hl = self.config.user_model.half_life_hours;
        self.lexicon.clear_user_words();
        self.user_profile = UserProfile::default();
        self.user_profile.half_life_hours = hl;
        self.last_single_commit = None;
        self.recent_committed.clear();
    }

    pub fn set_typo_enabled(&mut self, enabled: bool) {
        self.config.typo.enabled = enabled;
    }

    pub fn set_fuzzy_enabled(&mut self, enabled: bool) {
        self.config.typo.fuzzy_enabled = enabled;
    }

    pub fn set_user_model_enabled(&mut self, enabled: bool) {
        self.config.user_model.enabled = enabled;
    }

    pub fn set_half_life_hours(&mut self, hours: f64) {
        let h = hours.max(0.1);
        self.config.user_model.half_life_hours = h;
        self.user_profile.half_life_hours = h;
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut EngineConfig {
        &mut self.config
    }

    pub fn layout(&self) -> &KeyboardLayout {
        &self.layout
    }

    pub fn set_layout(&mut self, layout: KeyboardLayout) {
        self.layout = layout;
    }

    pub fn lm_stats(&self) -> (usize, usize, usize) {
        self.lm.stats()
    }

    pub fn char_lm_stats(&self) -> Option<(usize, usize, usize)> {
        self.char_lm.as_ref().map(|m| m.stats())
    }

    pub fn lm_is_mmap(&self) -> (bool, bool) {
        (
            self.lm.is_mmap(),
            self.char_lm.as_ref().map(|m| m.is_mmap()).unwrap_or(false),
        )
    }

    pub fn lm_is_zero_heap_vocab(&self) -> (bool, bool) {
        (
            self.lm.is_zero_heap_vocab(),
            self.char_lm
                .as_ref()
                .map(|m| m.is_zero_heap_vocab())
                .unwrap_or(false),
        )
    }

    pub fn lexicon_is_mmap(&self) -> bool {
        self.lexicon.is_mmap()
    }

    pub fn lexicon_stats(&self) -> (usize, usize, usize) {
        (
            self.lexicon.zh_word_count(),
            self.lexicon.jianpin_count(),
            self.lexicon.en_word_count(),
        )
    }

    pub fn apply_config(&mut self, config: EngineConfig) {
        let prev_path = self.user_profile_path.clone();
        let next_raw = config
            .user_model
            .effective_profile_path()
            .map(|s| s.to_string());
        self.sp_decoder = ShuangpinDecoder::new(config.active_shuangpin());
        self.layout = config.spatial.active_layout();
        self.user_profile.half_life_hours = config.user_model.half_life_hours;
        self.config = config;
        match next_raw {
            Some(raw) => {
                let target = self.resolve_profile_path(Path::new(&raw));
                if prev_path.as_ref() != Some(&target) {
                    let _ = self.switch_user_profile(Path::new(&raw), false);
                }
            }
            None => {
                if prev_path.is_some() {
                    let _ = self.use_in_memory_profile(false);
                }
            }
        }
        if let Some(root) = self.workspace_root.clone() {
            self.dict_packs.clear();
            self.load_configured_dict_packs(&root);
        } else {
            self.dict_packs
                .rebuild_index(&self.lexicon, self.config.dict_packs.max_boost_per_edge);
        }
    }

    // ---- External Pluggable Dictionary / Hotword Packs ----

    /// Load (or replace by `id`) an external dictionary pack from a local file.
    /// Supports 1-col (`word`), 2-col (`word\tpinyin` or `word\tweight`), 3-col (`word\tpinyin\tweight`),
    /// and Rime `.dict.yaml`. Does NOT touch or rebuild the base mmap `lexicon.zlex`.
    pub fn load_dict_pack_file(
        &mut self,
        id: &str,
        path: &Path,
        boost: Option<f64>,
    ) -> Result<DictPackStats, String> {
        let resolved = if path.is_absolute() || path.exists() {
            path.to_path_buf()
        } else if let Some(root) = &self.workspace_root {
            root.join(path)
        } else {
            path.to_path_buf()
        };
        let eff_boost = boost.unwrap_or(self.config.dict_packs.default_boost).max(0.0);
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        let stats = self.dict_packs.load_pack_from_file(
            id.to_string(),
            &resolved,
            true,
            eff_boost,
            &self.lexicon,
            max_boost,
        )?;
        let cfg_path = path.display().to_string();
        if let Some(existing) = self.config.dict_packs.packs.iter_mut().find(|p| p.id == id) {
            existing.path = cfg_path;
            existing.enabled = true;
            existing.boost = eff_boost;
        } else {
            self.config.dict_packs.packs.push(DictPackEntryConfig {
                id: id.to_string(),
                path: cfg_path,
                enabled: true,
                boost: eff_boost,
            });
        }
        Ok(stats)
    }

    /// Load (or replace by `id`) an external dictionary pack directly from in-memory text content.
    pub fn load_dict_pack_str(
        &mut self,
        id: &str,
        content: &str,
        boost: Option<f64>,
    ) -> Result<DictPackStats, String> {
        let eff_boost = boost.unwrap_or(self.config.dict_packs.default_boost).max(0.0);
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        self.dict_packs.load_pack_from_str(
            id.to_string(),
            content,
            None,
            true,
            eff_boost,
            &self.lexicon,
            max_boost,
        )
    }

    pub fn remove_dict_pack(&mut self, id: &str) -> bool {
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        let removed = self.dict_packs.remove_pack(id, &self.lexicon, max_boost);
        if removed {
            self.config.dict_packs.packs.retain(|p| p.id != id);
        }
        removed
    }

    pub fn set_dict_pack_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        let ok = self
            .dict_packs
            .set_pack_enabled(id, enabled, &self.lexicon, max_boost);
        if ok {
            if let Some(p) = self.config.dict_packs.packs.iter_mut().find(|p| p.id == id) {
                p.enabled = enabled;
            }
        }
        ok
    }

    pub fn set_dict_pack_boost(&mut self, id: &str, boost: f64) -> bool {
        let b = boost.max(0.0);
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        let ok = self.dict_packs.set_pack_boost(id, b, &self.lexicon, max_boost);
        if ok {
            if let Some(p) = self.config.dict_packs.packs.iter_mut().find(|p| p.id == id) {
                p.boost = b;
            }
        }
        ok
    }

    pub fn set_dict_packs_enabled(&mut self, enabled: bool) {
        self.config.dict_packs.enabled = enabled;
    }

    pub fn set_dict_packs_max_boost(&mut self, max_boost: f64) {
        let cap = max_boost.max(0.0);
        self.config.dict_packs.max_boost_per_edge = cap;
        self.dict_packs.rebuild_index(&self.lexicon, cap);
    }

    pub fn reload_dict_pack(&mut self, id: &str) -> Result<DictPackStats, String> {
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        self.dict_packs.reload_pack(id, &self.lexicon, max_boost)
    }

    pub fn reload_all_dict_packs(&mut self) -> Result<usize, String> {
        let max_boost = self.config.dict_packs.max_boost_per_edge;
        self.dict_packs.reload_all(&self.lexicon, max_boost)
    }

    pub fn clear_dict_packs(&mut self) {
        self.dict_packs.clear();
        self.config.dict_packs.packs.clear();
    }

    pub fn dict_pack_stats(&self) -> Vec<DictPackStats> {
        self.dict_packs.list_stats()
    }

    pub fn dict_pack_index(&self) -> &DictPackIndex {
        self.dict_packs.index()
    }

    pub fn set_channel_enabled(&mut self, kind: ChannelKind, enabled: bool) {
        if let Some(ch) = self.config.channels.get_mut(kind) {
            ch.enabled = enabled;
        }
    }

    pub fn set_channel_weight(&mut self, kind: ChannelKind, weight: f64) {
        if let Some(ch) = self.config.channels.get_mut(kind) {
            ch.weight = weight;
        }
    }

    pub fn set_only_channels(&mut self, keep: &[ChannelKind]) {
        self.config.channels.set_only(keep);
    }

    pub fn enable_all_channels(&mut self) {
        for kind in ChannelKind::all_configurable() {
            self.set_channel_enabled(kind, true);
        }
    }

    pub fn set_shuangpin_scheme(&mut self, name: &str) -> Result<(), String> {
        let scheme = ShuangpinScheme::by_name(name)
            .ok_or_else(|| format!("未知双拼方案 '{}'，可选: xiaohe / ziranma / microsoft", name))?;
        self.config.shuangpin_scheme = scheme.name.clone();
        self.config.custom_shuangpin = None;
        self.sp_decoder = ShuangpinDecoder::new(scheme);
        Ok(())
    }

    pub fn set_custom_shuangpin(&mut self, scheme: ShuangpinScheme) {
        self.config.shuangpin_scheme = scheme.name.clone();
        self.config.custom_shuangpin = Some(scheme.clone());
        self.sp_decoder = ShuangpinDecoder::new(scheme);
    }

    pub fn set_symbol_mapping(&mut self, key: String, symbols: Vec<String>) {
        self.config
            .symbol_map
            .insert(key.to_ascii_lowercase(), symbols);
    }

    pub fn remove_symbol_mapping(&mut self, key: &str) {
        self.config.symbol_map.remove(&key.to_ascii_lowercase());
    }

    pub fn set_number_mapping(&mut self, key: char, digit: char) {
        self.config
            .number_map
            .insert(key.to_ascii_lowercase(), digit);
    }

    pub fn add_corpus_sentence(&mut self, tokenized_sentence: &str) {
        let tokens: Vec<&str> = tokenized_sentence.split_whitespace().collect();
        self.lm.add_sentence(&tokens);
    }
}
