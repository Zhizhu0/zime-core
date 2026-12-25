use crate::config::{ChannelKind, EngineConfig};
use crate::context::{ContextIndex, RightContextTargets};
use crate::decoder::{
    decode_lattice_full_with_lexicon, score_prefix_edge, Candidate, CandidateKind, DecoderHistory,
    SegmentDetail,
};
use crate::dict_pack::DictPackIndex;
use crate::emoji::EmojiMapper;
use crate::input::{InputToken, KeyboardLayout};
use crate::lattice::{build_lattice_from_tokens_at, collect_start_single_char_edges};
use crate::lexicon::Lexicon;
use crate::lm::TrigramLM;
use crate::neural_lm::NeuralDecodeCtx;
use crate::pinyin::{id_to_syllable, ShuangpinDecoder};
use crate::user_model::UserLexiconView;
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

/// Phase-2 per-call context hint: surrounding text in the active input box + optional one-shot
/// page hotwords / document text.
#[derive(Debug, Clone, Default)]
pub struct ContextHint {
    pub left_context: String,
    pub right_context: String,
    pub page_hotwords: Vec<String>,
    /// Optional one-shot document / page text. For repeated keystrokes on the same page/article,
    /// pass a pre-indexed `ContextIndex` via `DecodeResources::context` for O(1) lookup.
    pub page_text: String,
}

/// Read-only external resources injected by the runtime layer (e.g. `zime-runtime`) into every
/// decode call. `zime-core` never owns, mutates, or persists user profiles, context caches,
/// dictionary packs, or system clocks.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeResources<'a> {
    pub user: Option<&'a UserLexiconView>,
    pub context: Option<&'a ContextIndex>,
    pub dict_packs: Option<&'a DictPackIndex>,
    pub emoji: Option<&'a EmojiMapper>,
    pub neural: Option<NeuralDecodeCtx<'a>>,
    pub now_ts: u64,
}

/// Pure, immutable, read-only IME core engine.
///
/// - Zero filesystem I/O, zero network I/O, zero OS FFI, zero system-clock reads.
/// - Zero `&mut self` methods: safe to wrap in `Arc<ZimeEngine>` and share lock-free across
///   typing threads and background context/indexing threads.
pub struct ZimeEngine {
    config: EngineConfig,
    layout: KeyboardLayout,
    sp_decoder: ShuangpinDecoder,
    lexicon: Arc<Lexicon>,
    lm: Arc<TrigramLM>,
    char_lm: Option<Arc<TrigramLM>>,
}

impl ZimeEngine {
    /// Construct a new read-only `ZimeEngine` from owned core data structures.
    /// Automatically attaches lexicon word priors to `lm` before sealing into immutable `Arc`s.
    pub fn new(
        config: EngineConfig,
        lexicon: Lexicon,
        mut lm: TrigramLM,
        char_lm: Option<TrigramLM>,
    ) -> Self {
        if let Some(mlex) = lexicon.mmap_arc() {
            lm.attach_mmap_lexicon_priors(mlex);
        } else {
            lm.attach_lexicon_priors(&lexicon.zh_word_freq);
        }
        Self::from_arcs(
            config,
            Arc::new(lexicon),
            Arc::new(lm),
            char_lm.map(Arc::new),
        )
    }

    /// Construct a read-only `ZimeEngine` directly from pre-built immutable `Arc` assets.
    pub fn from_arcs(
        config: EngineConfig,
        lexicon: Arc<Lexicon>,
        lm: Arc<TrigramLM>,
        char_lm: Option<Arc<TrigramLM>>,
    ) -> Self {
        let sp_decoder = ShuangpinDecoder::new(config.active_shuangpin());
        let layout = config.spatial.active_layout();
        Self {
            config,
            layout,
            sp_decoder,
            lexicon,
            lm,
            char_lm,
        }
    }

    /// Create a new `ZimeEngine` sharing the exact same immutable `Lexicon` and `TrigramLM` `Arc`s
    /// with an updated `EngineConfig` (O(1), zero model copying, zero mutation of `self`).
    pub fn with_config(&self, config: EngineConfig) -> Self {
        Self::from_arcs(
            config,
            Arc::clone(&self.lexicon),
            Arc::clone(&self.lm),
            self.char_lm.as_ref().map(Arc::clone),
        )
    }

    #[inline]
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    #[inline]
    pub fn keyboard_layout(&self) -> &KeyboardLayout {
        &self.layout
    }

    #[inline]
    pub fn layout(&self) -> &KeyboardLayout {
        &self.layout
    }

    #[inline]
    pub fn sp_decoder(&self) -> &ShuangpinDecoder {
        &self.sp_decoder
    }

    #[inline]
    pub fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    #[inline]
    pub fn lexicon_arc(&self) -> Arc<Lexicon> {
        Arc::clone(&self.lexicon)
    }

    #[inline]
    pub fn lm(&self) -> &TrigramLM {
        &self.lm
    }

    #[inline]
    pub fn lm_arc(&self) -> Arc<TrigramLM> {
        Arc::clone(&self.lm)
    }

    #[inline]
    pub fn char_lm(&self) -> Option<&TrigramLM> {
        self.char_lm.as_deref()
    }

    #[inline]
    pub fn char_lm_arc(&self) -> Option<Arc<TrigramLM>> {
        self.char_lm.as_ref().map(Arc::clone)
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
            self.lexicon.en_word_count(),
            self.lexicon.jianpin_count(),
        )
    }

    /// Project any `InputToken` into the unified high-dimensional continuous vector space.
    pub fn token_embedding(&self, token: &InputToken) -> Vec<f32> {
        token.to_embedding(&self.layout, &self.config.spatial)
    }

    /// Project any `InputToken` into a sparse soft-key log-probability distribution.
    pub fn token_soft_keys(&self, token: &InputToken) -> Vec<(char, f64)> {
        token.to_soft_keys(&self.layout, &self.config.spatial)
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
            self.char_lm.as_deref(),
        );
        if rt.is_empty() {
            None
        } else {
            Some(rt)
        }
    }

    #[inline]
    fn active_dict_packs<'a>(&self, res: &DecodeResources<'a>) -> Option<&'a DictPackIndex> {
        if self.config.dict_packs.enabled {
            res.dict_packs.filter(|idx| !idx.is_empty())
        } else {
            None
        }
    }

    #[inline]
    fn active_user<'a>(&self, res: &DecodeResources<'a>) -> Option<&'a UserLexiconView> {
        if self.config.user_model.enabled {
            res.user.filter(|u| !u.is_empty())
        } else {
            None
        }
    }

    /// Resolve effective `(left_context, right_context, Option<Cow<ContextIndex>>)` merging
    /// per-call hints with the runtime's pre-indexed `ContextIndex`.
    fn resolve_context<'a>(
        &self,
        hint: &'a ContextHint,
        base_ctx: Option<&'a ContextIndex>,
        emoji: Option<&'a EmojiMapper>,
    ) -> (&'a str, &'a str, Option<Cow<'a, ContextIndex>>) {
        let left = hint.left_context.as_str();
        let right = hint.right_context.as_str();
        if !self.config.context.enabled {
            return (left, right, None);
        }

        let need_left_overlay = !left.is_empty()
            && base_ctx.map_or(true, |c| {
                c.needs_left_context_overlay(left, self.config.context.left_window_chars, &self.lexicon)
            });

        if hint.page_text.is_empty() && hint.page_hotwords.is_empty() && !need_left_overlay {
            let borrowed = base_ctx.filter(|c| !c.is_empty()).map(Cow::Borrowed);
            return (left, right, borrowed);
        }

        let left_tail: String = if need_left_overlay {
            let chars: Vec<char> = left.chars().collect();
            let start = chars
                .len()
                .saturating_sub(self.config.context.left_window_chars);
            chars[start..].iter().collect()
        } else {
            String::new()
        };
        let mut overlay = if !hint.page_text.is_empty() || !hint.page_hotwords.is_empty() {
            ContextIndex::build_with_emoji(
                &hint.page_text,
                &hint.page_hotwords,
                &self.lexicon,
                emoji,
                &self.config.context,
            )
        } else {
            ContextIndex::default()
        };
        if !left_tail.is_empty() {
            let mut left_overlay = ContextIndex::default();
            left_overlay.stop_chars = self.lexicon.high_freq_chars().clone();
            left_overlay.ingest_recent_left_context(
                &left_tail,
                &self.lexicon,
                emoji,
                &self.config.context,
            );
            overlay = if overlay.is_empty() {
                left_overlay
            } else {
                overlay.merged_with(&left_overlay)
            };
        }
        let merged = match base_ctx.filter(|c| !c.is_empty()) {
            Some(base) => {
                if overlay.is_empty() {
                    Cow::Borrowed(base)
                } else {
                    Cow::Owned(base.merged_with(&overlay))
                }
            }
            None => {
                if overlay.is_empty() {
                    return (left, right, None);
                }
                Cow::Owned(overlay)
            }
        };
        (left, right, Some(merged))
    }

    /// Populate `display_text` on segments and candidates for custom dict-pack annotations
    /// or mispronunciation hints (`一模（mu）一样`, `联系（xi）`, `列车（che）`).
    /// `Candidate.text` is NEVER modified.
    fn annotate_candidates_display(
        &self,
        cands: &mut [Candidate],
        active_packs: Option<&DictPackIndex>,
    ) {
        let auto_annotate = self.config.decoder.annotate_mispronunciation;
        if active_packs
            .map(|p| p.zh_display.is_empty() && p.zh_display_word.is_empty())
            .unwrap_or(true)
            && !auto_annotate
        {
            return;
        }

        for cand in cands.iter_mut() {
            let mut any_custom = false;
            let seg_len = cand.segments.len();
            let mut custom_set = vec![false; seg_len];

            // 1. Explicit dict-pack custom display text (highest priority, per segment)
            for (si, seg) in cand.segments.iter_mut().enumerate() {
                if !matches!(seg.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                    || seg.is_typo
                {
                    continue;
                }
                if let Some(disp) =
                    active_packs.and_then(|p| p.display_text_for(&seg.text, &seg.syl_ids))
                {
                    if disp != seg.text {
                        seg.display_text = Some(disp.to_string());
                        custom_set[si] = true;
                        any_custom = true;
                    }
                }
            }

            // 2. Auto mispronunciation annotation across both single multi-char segments AND
            //    consecutive non-typo Shuangpin/Quanpin segments forming a known base-lexicon word
            //    (e.g. `联(lian)+系(ji)` -> `联系（xi）`, `列(lie)+车(ju)` -> `列车（che）`).
            if auto_annotate {
                let is_auto_eligible = |si: usize, segs: &[SegmentDetail]| -> bool {
                    let s = &segs[si];
                    !custom_set[si]
                        && matches!(s.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                        && !s.is_typo
                        && !s.syl_ids.is_empty()
                        && s.text.chars().count() == s.syl_ids.len()
                };

                let mut si = 0usize;
                while si < seg_len {
                    if !is_auto_eligible(si, &cand.segments) {
                        si += 1;
                        continue;
                    }
                    // Try longest eligible span starting at `si` (up to 4 segments / 6 chars)
                    let mut matched_end: Option<(usize, Vec<u16>)> = None;
                    let max_end = (si + 4).min(seg_len);
                    let mut combined_text = String::with_capacity(24);
                    let mut combined_syls = Vec::with_capacity(6);
                    let mut spans: Vec<(usize, String, Vec<u16>)> = Vec::with_capacity(4);
                    for sj in si..max_end {
                        if !is_auto_eligible(sj, &cand.segments) {
                            break;
                        }
                        combined_text.push_str(&cand.segments[sj].text);
                        combined_syls.extend_from_slice(&cand.segments[sj].syl_ids);
                        if combined_syls.len() > 6 {
                            break;
                        }
                        if combined_syls.len() >= 2 {
                            spans.push((sj + 1, combined_text.clone(), combined_syls.clone()));
                        }
                    }
                    for (end_idx, text, syls) in spans.into_iter().rev() {
                        let pack_approves = active_packs
                            .map(|p| p.approves_standard_reading(&text, &syls))
                            .unwrap_or(false);
                        if pack_approves {
                            continue;
                        }
                        if let Some(std_path) =
                            self.lexicon.standard_reading_mismatch(&text, &syls)
                        {
                            matched_end = Some((end_idx, std_path));
                            break;
                        }
                    }
                    if let Some((end_idx, std_path)) = matched_end {
                        let mut offset = 0usize;
                        for seg in &mut cand.segments[si..end_idx] {
                            let mut rendered = String::with_capacity(seg.text.len() + 8);
                            let mut diff = false;
                            for (ci, ch) in seg.text.chars().enumerate() {
                                rendered.push(ch);
                                let pos = offset + ci;
                                if std_path[pos] != seg.syl_ids[ci] {
                                    if let Some(syl_str) = id_to_syllable(std_path[pos]) {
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
                            offset += seg.syl_ids.len();
                        }
                        si = end_idx;
                    } else {
                        si += 1;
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

    pub fn decode(&self, input: &str, top_k: usize, res: &DecodeResources<'_>) -> Vec<Candidate> {
        let tokens = InputToken::from_text(input);
        self.decode_tokens_with_context(&tokens, top_k, &ContextHint::default(), res)
    }

    pub fn decode_with_context(
        &self,
        input: &str,
        top_k: usize,
        context: &ContextHint,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        let tokens = InputToken::from_text(input);
        self.decode_tokens_with_context(&tokens, top_k, context, res)
    }

    pub fn decode_tokens(
        &self,
        tokens: &[InputToken],
        top_k: usize,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        self.decode_tokens_with_context(tokens, top_k, &ContextHint::default(), res)
    }

    pub fn decode_tokens_with_context(
        &self,
        tokens: &[InputToken],
        top_k: usize,
        context: &ContextHint,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        let history = self.build_left_history(&context.left_context);
        self.decode_tokens_with_history(tokens, top_k, context, &history, res)
    }

    pub fn decode_tokens_with_history(
        &self,
        tokens: &[InputToken],
        top_k: usize,
        context: &ContextHint,
        history: &DecoderHistory,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        let (_left, right, ctx_idx) = self.resolve_context(context, res.context, res.emoji);
        let right_targets = self.build_right_targets(right);
        let active_ctx = ctx_idx.as_deref();
        let active_packs = self.active_dict_packs(res);
        let active_user = self.active_user(res);
        let active_profile = active_user.map(|u| &u.profile);

        let lattice = build_lattice_from_tokens_at(
            tokens,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_deref(),
            active_ctx,
            active_packs,
            active_user,
            res.now_ts,
        );
        let mut cands = decode_lattice_full_with_lexicon(
            &lattice,
            &self.config,
            &self.lm,
            self.char_lm.as_deref(),
            Some(&self.lexicon),
            active_profile,
            history,
            right_targets.as_ref(),
            active_ctx,
            active_packs,
            res.now_ts,
            top_k,
        );
        self.annotate_candidates_display(&mut cands, active_packs);
        cands
    }

    /// Run ONLY the neural-guided lattice beam search on `tokens` (for non-blocking background
    /// AI suggestion workers without redoing 3-gram/prefix/single-char decoding).
    pub fn decode_neural_beam_only(
        &self,
        tokens: &[InputToken],
        context: &ContextHint,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        let Some(nctx) = res.neural else {
            return Vec::new();
        };
        if tokens.len() < 4 {
            return Vec::new();
        }
        let now_ts = res.now_ts;
        let active_user = self.active_user(res);
        let active_profile = active_user.map(|u| &u.profile);
        let (_left, _right, ctx_idx) = self.resolve_context(context, res.context, res.emoji);
        let active_ctx = ctx_idx.as_deref();
        let active_packs = self.active_dict_packs(res);

        let lattice = build_lattice_from_tokens_at(
            tokens,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_deref(),
            active_ctx,
            active_packs,
            active_user,
            now_ts,
        );
        let mut cands = nctx.model.beam_search_lattice(
            &lattice,
            &self.config,
            active_ctx,
            active_profile,
            now_ts,
            nctx.tokenizer,
            nctx.base_state,
            nctx.base_h,
            nctx.beam_width,
        );
        self.annotate_candidates_display(&mut cands, active_packs);
        cands
    }

    /// Generate a real-IME candidate list combining:
    /// 1. Top full-sentence candidates (`CandidateKind::Full`)
    /// 2. Prefix multi-character words/phrases (`CandidateKind::PrefixWord`)
    /// 3. Exhaustive single-character / single-unit candidates (`CandidateKind::SingleChar`)
    pub fn decode_ime_candidates(
        &self,
        input: &str,
        full_limit: usize,
        max_total: usize,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        let tokens = InputToken::from_text(input);
        self.decode_ime_candidates_with_history(
            &tokens,
            &ContextHint::default(),
            &DecoderHistory::default(),
            full_limit,
            max_total,
            res,
        )
    }

    pub fn decode_ime_candidates_with_history(
        &self,
        tokens: &[InputToken],
        context: &ContextHint,
        history: &DecoderHistory,
        full_limit: usize,
        max_total: usize,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        let n = tokens.len();
        if n == 0 || max_total == 0 {
            return Vec::new();
        }
        let now_ts = res.now_ts;
        let active_user = self.active_user(res);
        let active_profile = active_user.map(|u| &u.profile);
        let (_left, right, ctx_idx) = self.resolve_context(context, res.context, res.emoji);
        let right_targets = self.build_right_targets(right);
        let active_ctx = ctx_idx.as_deref();
        let active_packs = self.active_dict_packs(res);

        let lattice = build_lattice_from_tokens_at(
            tokens,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_deref(),
            active_ctx,
            active_packs,
            active_user,
            now_ts,
        );

        let effective_full = full_limit.max(1);
        let coarse_full_cands = decode_lattice_full_with_lexicon(
            &lattice,
            &self.config,
            &self.lm,
            self.char_lm.as_deref(),
            Some(&self.lexicon),
            active_profile,
            history,
            right_targets.as_ref(),
            active_ctx,
            active_packs,
            now_ts,
            effective_full,
        );
        let full_cands = if let Some(nctx) = res.neural {
            if lattice.len >= 4 {
                let neural_cands = nctx.model.beam_search_lattice(
                    &lattice,
                    &self.config,
                    active_ctx,
                    active_profile,
                    now_ts,
                    nctx.tokenizer,
                    nctx.base_state,
                    nctx.base_h,
                    nctx.beam_width,
                );
                if !neural_cands.is_empty() {
                    let mut merged: Vec<Candidate> = Vec::with_capacity(effective_full);
                    let mut seen_full: HashSet<String> = HashSet::new();
                    for c in neural_cands {
                        if seen_full.insert(c.text.clone()) {
                            merged.push(c);
                            if merged.len() >= effective_full {
                                break;
                            }
                        }
                    }
                    for c in coarse_full_cands {
                        if merged.len() >= effective_full {
                            break;
                        }
                        if seen_full.insert(c.text.clone()) {
                            merged.push(c);
                        }
                    }
                    merged
                } else {
                    coarse_full_cands
                }
            } else {
                coarse_full_cands
            }
        } else {
            coarse_full_cands
        };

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
                    self.char_lm.as_deref(),
                    active_profile,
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
            active_user,
            active_ctx,
            active_packs,
            top_first_channel,
            now_ts,
            max_total,
        );

        let mut out: Vec<Candidate> = Vec::with_capacity(max_total.min(64));
        let mut seen: HashSet<String> = HashSet::new();

        // For long sentences (n >= 9), avoid flooding keys 2.. with low-probability
        // tail-character variants while still keeping competitive full alternatives visible
        // when Rank #1 is uncertain. For medium phrases (6..=8), keep up to 5 full candidates
        // within a reasonable gap so legitimate homophonic sentences stay selectable.
        let (max_display_full, max_full_gap) = if n >= 9 {
            (4usize, 4.5f64)
        } else if n >= 6 {
            (5usize, 7.5f64)
        } else {
            (usize::MAX, f64::INFINITY)
        };
        let best_full_score = full_cands.first().map(|c| c.score).unwrap_or(0.0);
        let mut emitted_full = 0usize;

        for c in full_cands {
            if emitted_full >= 1
                && (emitted_full >= max_display_full || (best_full_score - c.score) > max_full_gap)
            {
                break;
            }
            if seen.insert(c.text.clone()) {
                out.push(c);
                emitted_full += 1;
                if out.len() >= max_total {
                    break;
                }
            }
        }

        let mut prefix_added = 0usize;
        for (_, c) in prefix_words {
            if seen.insert(c.text.clone()) {
                out.push(c);
                prefix_added += 1;
                if prefix_added >= 4 || out.len() >= max_total {
                    break;
                }
            }
        }

        for c in single_cands {
            if out.len() >= max_total {
                break;
            }
            if seen.insert(c.text.clone()) {
                out.push(c);
            }
        }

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
                    self.char_lm.as_deref(),
                    active_profile,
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

        self.annotate_candidates_display(&mut out, active_packs);
        if self.config.emoji.enabled {
            if let Some(em) = res.emoji.filter(|e| !e.is_empty()) {
                out = em.augment_candidates(out, self.config.emoji.max_per_word, max_total);
            }
        }
        out
    }

    /// Generate pure single-character / single-unit candidates starting at position 0.
    pub fn decode_single_chars_with_history(
        &self,
        tokens: &[InputToken],
        context: &ContextHint,
        history: &DecoderHistory,
        max_total: usize,
        res: &DecodeResources<'_>,
    ) -> Vec<Candidate> {
        if tokens.is_empty() || max_total == 0 {
            return Vec::new();
        }
        let now_ts = res.now_ts;
        let active_user = self.active_user(res);
        let active_profile = active_user.map(|u| &u.profile);
        let (_left, _right, ctx_idx) = self.resolve_context(context, res.context, res.emoji);
        let active_ctx = ctx_idx.as_deref();
        let active_packs = self.active_dict_packs(res);
        let win_len = tokens.len().min(6);
        let slice = &tokens[..win_len];
        let lattice = build_lattice_from_tokens_at(
            slice,
            &self.layout,
            &self.config,
            &self.sp_decoder,
            &self.lexicon,
            &self.lm,
            self.char_lm.as_deref(),
            active_ctx,
            active_packs,
            active_user,
            now_ts,
        );
        let top1 = decode_lattice_full_with_lexicon(
            &lattice,
            &self.config,
            &self.lm,
            self.char_lm.as_deref(),
            Some(&self.lexicon),
            active_profile,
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
            active_user,
            active_ctx,
            active_packs,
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
                    self.char_lm.as_deref(),
                    active_profile,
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
        self.annotate_candidates_display(&mut list, active_packs);
        if self.config.emoji.enabled {
            if let Some(em) = res.emoji.filter(|e| !e.is_empty()) {
                list = em.augment_candidates(list, self.config.emoji.max_per_word, max_total);
            }
        }
        list
    }

    #[allow(clippy::too_many_arguments)]
    fn score_start_single_chars(
        &self,
        tokens: &[InputToken],
        lattice: &crate::lattice::Lattice,
        history: &DecoderHistory,
        active_user: Option<&UserLexiconView>,
        active_ctx: Option<&ContextIndex>,
        active_packs: Option<&DictPackIndex>,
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
            active_user,
            &self.lm,
            self.char_lm.as_deref(),
        );
        let active_profile = active_user.map(|u| &u.profile);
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
                self.char_lm.as_deref(),
                active_profile,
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

        let mut seen: HashSet<String> = HashSet::new();
        let mut out = Vec::with_capacity(max_total.min(scored.len()));
        for (_, c) in scored {
            if seen.insert(c.text.clone()) {
                out.push(c);
                if out.len() >= max_total {
                    break;
                }
            }
        }
        out
    }

    /// Parse mixed text + inline `@(x,y)` touch coordinate syntax and decode.
    pub fn decode_mixed(
        &self,
        mixed_input: &str,
        top_k: usize,
        res: &DecodeResources<'_>,
    ) -> Result<Vec<Candidate>, String> {
        self.decode_mixed_with_context(mixed_input, top_k, &ContextHint::default(), res)
    }

    pub fn decode_mixed_with_context(
        &self,
        mixed_input: &str,
        top_k: usize,
        context: &ContextHint,
        res: &DecodeResources<'_>,
    ) -> Result<Vec<Candidate>, String> {
        let tokens = InputToken::parse_mixed(mixed_input)?;
        Ok(self.decode_tokens_with_context(&tokens, top_k, context, res))
    }
}
