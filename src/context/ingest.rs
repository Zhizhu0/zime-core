use super::text::{
    compile_mixed_phrase_with_emoji, en_doc_len_scale, en_hotword_len_scale, is_cjk_char,
    is_code_compound_char, is_code_connector, is_context_space, is_en_stopword,
    is_opt_mixed_symbol, is_title_en_word, norm_ngram_char, normalize_ascii_key, record_en_token,
    split_camel_case, upsert_surface_variant,
};
use super::{ContextConfig, ContextIndex};
use crate::emoji::EmojiMapper;
use crate::lexicon::Lexicon;
use crate::lm::FxHashMap;
use crate::t2s;
use std::cmp::Reverse;
use std::collections::HashMap;

type EnVariantCounts = Vec<(String, u32)>;
type RankedEnBucket = (String, EnVariantCounts, u32);

#[derive(Clone)]
enum DocTok {
    Cjk {
        orig: String,
        simp: String,
        end: usize,
    },
    En {
        raw: String,
        end: usize,
    },
    Num {
        raw: String,
        end: usize,
    },
}

#[derive(Default)]
struct DocCounts {
    zh_counts: HashMap<String, u32>,
    trad_dict_counts: HashMap<String, u32>,
    spaced_zh_counts: HashMap<String, u32>,
    oov_run_counts: HashMap<String, u32>,
    oov_sub_counts: HashMap<String, u32>,
    en_counts: HashMap<String, EnVariantCounts>,
    en_phrase_counts: HashMap<String, (String, u32, bool)>,
    mixed_doc_counts: HashMap<String, u32>,
    num_counts: HashMap<String, u32>,
    bigram_counts: FxHashMap<(char, char), u32>,
    cjk_char_counts: FxHashMap<char, u32>,
}

impl ContextIndex {
    /// Index a Chinese phrase (possibly Traditional and/or containing internal spaces like `"朱 佳 偉"`,
    /// `"確 定"`) into `zh_trie` (and optionally `zh_jianpin`) using `Lexicon`'s reverse char->pinyin
    /// table while preserving the exact original surface text.
    pub(super) fn index_dynamic_zh_phrase(
        &mut self,
        surface_phrase: &str,
        lexicon: &Lexicon,
        add_jianpin: bool,
    ) {
        let compact: String = surface_phrase
            .chars()
            .filter(|c| !is_context_space(*c))
            .collect();
        let char_len = compact.chars().count();
        if !(2..=12).contains(&char_len) {
            return;
        }
        let simp = t2s::to_simplified(&compact);
        let paths = lexicon.phrase_to_syllable_paths(&simp, 6);
        for syl_path in paths {
            self.insert_dynamic_zh_path(&syl_path, surface_phrase, add_jianpin);
        }
    }

    /// Register a space-preserving mixed-script / alphanumeric phrase (e.g. `"Gemini 4 Neon"`,
    /// `"Rust 引擎"`, `"學習交流 2 群"`) for dynamic keystroke matching in the Lattice.
    pub(super) fn add_mixed_phrase(&mut self, surface: &str, boost: f64, lexicon: &Lexicon) {
        self.add_mixed_phrase_with_emoji(surface, boost, lexicon, None);
    }

    pub(super) fn add_mixed_phrase_with_emoji(
        &mut self,
        surface: &str,
        boost: f64,
        lexicon: &Lexicon,
        emoji: Option<&EmojiMapper>,
    ) {
        if self.mixed_phrases.len() >= 128 {
            return;
        }
        if let Some(existing) = self.mixed_phrases.iter_mut().find(|p| p.surface == surface) {
            if boost > existing.boost {
                existing.boost = boost;
            }
            return;
        }
        let Some(phrase) = compile_mixed_phrase_with_emoji(surface, boost, lexicon, emoji) else {
            return;
        };
        if phrase.has_cjk {
            self.zh_boost
                .entry(phrase.surface.clone())
                .and_modify(|v| *v = v.max(boost))
                .or_insert(boost);
        } else {
            let key = normalize_ascii_key(&phrase.surface);
            if key.len() > self.max_en_len {
                self.max_en_len = key.len();
            }
            upsert_surface_variant(&mut self.en_boost, key, phrase.surface.clone(), boost, 4);
        }
        self.mixed_phrases.push(phrase);
    }

    /// Register a compound code/path/symbol token (e.g. `src/context.rs`, `zime-core`,
    /// `user_profile.json`, `std::io`, `C++`, `v1.2.0`) for both literal typing (`src/context.rs`)
    /// and modeless symbol-free typing (`srccontextrs`, `zimecore`, `userprofilejson`).
    pub(super) fn add_literal_compound_token(
        &mut self,
        surface: &str,
        boost: f64,
        lexicon: &Lexicon,
    ) {
        let lower = surface.to_ascii_lowercase();
        let len = lower.len();
        if !(3..=48).contains(&len) || self.literal_tokens.len() >= 1024 {
            return;
        }
        if len > self.max_literal_len {
            self.max_literal_len = len;
        }
        upsert_surface_variant(
            &mut self.literal_tokens,
            lower.clone(),
            surface.to_string(),
            boost,
            3,
        );

        // Also index stripped modeless form (e.g. `srccontextrs` -> `src/context.rs`,
        // `zimecore` -> `zime-core`, `userprofilejson` -> `user_profile.json`)
        let stripped: String = lower.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let has_digit = stripped.bytes().any(|b| b.is_ascii_digit());
        let has_alpha = stripped.bytes().any(|b| b.is_ascii_alphabetic());
        if has_alpha && !has_digit && (4..=32).contains(&stripped.len()) {
            if stripped.len() > self.max_en_len {
                self.max_en_len = stripped.len();
            }
            upsert_surface_variant(&mut self.en_boost, stripped, surface.to_string(), boost, 4);
        } else if has_alpha && has_digit && (3..=24).contains(&stripped.len()) {
            self.add_mixed_phrase(surface, boost, lexicon);
        }

        // For paths (`src/context.rs`), also index the basename (`context.rs` & `contextrs`)
        if let Some(pos) = surface.rfind(['/', '\\']) {
            let base = &surface[pos + 1..];
            if base.len() >= 3 && base.contains('.') && base.len() < surface.len() {
                let base_boost = (boost * 0.85).max(4.5);
                let base_lower = base.to_ascii_lowercase();
                if base_lower.len() > self.max_literal_len {
                    self.max_literal_len = base_lower.len();
                }
                upsert_surface_variant(
                    &mut self.literal_tokens,
                    base_lower.clone(),
                    base.to_string(),
                    base_boost,
                    3,
                );
                let base_stripped: String = base_lower
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .collect();
                if base_stripped.bytes().all(|b| b.is_ascii_alphabetic())
                    && (4..=28).contains(&base_stripped.len())
                {
                    if base_stripped.len() > self.max_en_len {
                        self.max_en_len = base_stripped.len();
                    }
                    upsert_surface_variant(
                        &mut self.en_boost,
                        base_stripped,
                        base.to_string(),
                        base_boost,
                        4,
                    );
                }
            }
        }
    }

    /// Populate temporary page-level character 2-gram & 3-gram tables from any screen text or hotword.
    /// Covers ALL scripts + punctuation/symbols (`负债9000亿美元！`, `src/context.rs`, `46.1万`),
    /// storing both raw surface chars and simplified/ASCII-punct counterparts for seamless lookup.
    pub(super) fn ingest_page_char_ngrams(&mut self, text: &str, weight: u32) {
        const MAX_PAGE_3G: usize = 32_768;
        const MAX_PAGE_2G: usize = 32_768;
        let mut p2 = '\0';
        let mut p1 = '\0';
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' || ch == '\t' {
                p2 = '\0';
                p1 = '\0';
                continue;
            }
            if is_context_space(ch) {
                // Keep space as transparent bridge inside single-line text so `Go` after `打开 `
                // or `美元 !` still connects, while double spaces reset.
                continue;
            }
            let norm_ch = norm_ngram_char(ch);
            let simp_ch = if is_cjk_char(norm_ch) {
                t2s::to_simplified_char(norm_ch)
            } else {
                norm_ch
            };

            if p1 != '\0' {
                if self.page_char_bigrams.len() < MAX_PAGE_2G
                    || self.page_char_bigrams.contains_key(&(p1, norm_ch))
                {
                    *self.page_char_bigrams.entry((p1, norm_ch)).or_insert(0) += weight;
                }
                if simp_ch != norm_ch
                    && (self.page_char_bigrams.len() < MAX_PAGE_2G
                        || self.page_char_bigrams.contains_key(&(p1, simp_ch)))
                {
                    *self.page_char_bigrams.entry((p1, simp_ch)).or_insert(0) += weight;
                }
            }
            if p2 != '\0' && p1 != '\0' {
                if self.page_char_trigrams.len() < MAX_PAGE_3G
                    || self.page_char_trigrams.contains_key(&(p2, p1, norm_ch))
                {
                    *self
                        .page_char_trigrams
                        .entry((p2, p1, norm_ch))
                        .or_insert(0) += weight;
                }
                if simp_ch != norm_ch
                    && (self.page_char_trigrams.len() < MAX_PAGE_3G
                        || self.page_char_trigrams.contains_key(&(p2, p1, simp_ch)))
                {
                    *self
                        .page_char_trigrams
                        .entry((p2, p1, simp_ch))
                        .or_insert(0) += weight;
                }
            }
            p2 = p1;
            p1 = norm_ch;
        }
    }

    /// Index only the Jianpin abbreviation(s) of a 2..=6 char Chinese phrase into `self.zh_jianpin`,
    /// ordered by descending `self.zh_boost`. Used for dictionary-matched context words whose static
    /// frequency is below `jianpin_min_freq` or truncated from static `jianpin_map` buckets.
    pub(super) fn index_zh_jianpin_only(&mut self, surface_phrase: &str, lexicon: &Lexicon) {
        let compact: String = surface_phrase
            .chars()
            .filter(|c| !is_context_space(*c))
            .collect();
        let char_len = compact.chars().count();
        if !(2..=6).contains(&char_len) {
            return;
        }
        let simp = t2s::to_simplified(&compact);
        let paths = lexicon.phrase_to_syllable_paths(&simp, 4);
        let boost_map = &self.zh_boost;
        for syl_path in paths {
            if syl_path.len() < 2 || syl_path.len() > 6 {
                continue;
            }
            if let Some(jp) = Lexicon::syllable_path_jianpin(&syl_path) {
                if jp.len() > self.max_zh_jianpin_len {
                    self.max_zh_jianpin_len = jp.len();
                }
                let list = self.zh_jianpin.entry(jp).or_default();
                if !list.iter().any(|w| w == surface_phrase) {
                    list.push(surface_phrase.to_string());
                    list.sort_by(|a, b| {
                        let ba = boost_map.get(a).copied().unwrap_or(0.0);
                        let bb = boost_map.get(b).copied().unwrap_or(0.0);
                        bb.total_cmp(&ba)
                    });
                    list.truncate(12);
                }
            }
        }
    }

    pub(super) fn insert_dynamic_zh_path(
        &mut self,
        syl_path: &[u16],
        phrase: &str,
        add_jianpin: bool,
    ) {
        if syl_path.len() < 2 {
            return;
        }
        self.zh_trie.insert(syl_path, phrase, 100_000);
        self.dynamic_zh_entries
            .push((syl_path.to_vec(), phrase.to_string(), add_jianpin));
        if add_jianpin && syl_path.len() <= 6 {
            if let Some(jp) = Lexicon::syllable_path_jianpin(syl_path) {
                if jp.len() > self.max_zh_jianpin_len {
                    self.max_zh_jianpin_len = jp.len();
                }
                let boost_map = &self.zh_boost;
                let list = self.zh_jianpin.entry(jp).or_default();
                if !list.iter().any(|w| w == phrase) {
                    list.push(phrase.to_string());
                    list.sort_by(|a, b| {
                        let ba = boost_map.get(a).copied().unwrap_or(0.0);
                        let bb = boost_map.get(b).copied().unwrap_or(0.0);
                        bb.total_cmp(&ba)
                    });
                    list.truncate(12);
                }
            }
        }
    }

    /// Merge explicit frontend hotwords (high priority) into this index.
    /// Preserves original spaces, English casing, and Traditional Chinese surface forms!
    pub fn ingest_hotwords(&mut self, hotwords: &[String], lexicon: &Lexicon, cfg: &ContextConfig) {
        self.ingest_hotwords_with_emoji(hotwords, lexicon, None, cfg);
    }

    pub fn ingest_hotwords_with_emoji(
        &mut self,
        hotwords: &[String],
        lexicon: &Lexicon,
        emoji: Option<&EmojiMapper>,
        cfg: &ContextConfig,
    ) {
        for raw in hotwords {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            self.hotword_count += 1;
            self.ingest_page_char_ngrams(trimmed, 2);

            if let Some(em) = emoji.filter(|e| !e.is_empty()) {
                let hchars: Vec<char> = trimmed.chars().collect();
                let has_em = (0..hchars.len()).any(|idx| em.emoji_cluster_at(&hchars, idx).is_some());
                if has_em {
                    let boost = (cfg.hotword_boost + 3.0).min(cfg.max_boost_per_edge + 4.0);
                    self.add_mixed_phrase_with_emoji(trimmed, boost, lexicon, Some(em));
                    self.extract_doc_emoji_phrases(&hchars, lexicon, em, cfg);
                }
            }

            let is_ascii_alpha_or_space = trimmed
                .chars()
                .all(|c| c.is_ascii_alphabetic() || is_context_space(c))
                && trimmed.chars().any(|c| c.is_ascii_alphabetic());
            let is_ascii_digits = trimmed.bytes().all(|b| b.is_ascii_digit());
            let is_code_compound = !is_ascii_alpha_or_space
                && !is_ascii_digits
                && trimmed.chars().all(is_code_compound_char)
                && trimmed.chars().any(|c| c.is_ascii_alphanumeric())
                && trimmed.chars().any(is_code_connector);

            if is_code_compound {
                let conn_cnt = trimmed.chars().filter(|c| is_code_connector(*c)).count();
                let boost = (cfg.hotword_boost + 4.5 * (conn_cnt.min(3)) as f64)
                    .min(cfg.max_boost_per_edge + 4.5 * (conn_cnt.min(3)) as f64);
                self.add_literal_compound_token(trimmed, boost, lexicon);
                continue;
            }

            if is_ascii_alpha_or_space {
                let compact = normalize_ascii_key(trimmed);
                let len = compact.len();
                let word_cnt = trimmed.split_whitespace().count();
                let has_upper = trimmed.bytes().any(|b| b.is_ascii_uppercase());
                // Align with `en_doc_len_scale`: do not admit arbitrary 2-letter all-lowercase
                // ASCII tokens (`vl`, `gj`, `le`) into `en_boost` where they collide with
                // 2-key Shuangpin syllables.
                let allow_en_hotword =
                    (2..=32).contains(&len) && !(word_cnt == 1 && len == 2 && !has_upper);
                if allow_en_hotword {
                    if len > self.max_en_len {
                        self.max_en_len = len;
                    }
                    let len_scale = if word_cnt >= 2 {
                        1.0
                    } else {
                        en_hotword_len_scale(len)
                    };
                    let phrase_bonus = 5.0 * (word_cnt.saturating_sub(1).min(3)) as f64;
                    let boost = (cfg.hotword_boost * len_scale + phrase_bonus)
                        .min(cfg.max_boost_per_edge + phrase_bonus);
                    upsert_surface_variant(
                        &mut self.en_boost,
                        compact,
                        trimmed.to_string(),
                        boost,
                        4,
                    );
                }
                // If multi-word (e.g. `Google DeepMind`), also register each individual word
                if trimmed.chars().any(is_context_space) {
                    for part in trimmed.split(is_context_space) {
                        let part_has_upper = part.bytes().any(|b| b.is_ascii_uppercase());
                        if part.len() >= 2
                            && part.len() <= 24
                            && !(part.len() == 2 && !part_has_upper)
                        {
                            let lower = part.to_ascii_lowercase();
                            let sub_boost = (cfg.hotword_boost
                                * 0.70
                                * en_hotword_len_scale(lower.len()))
                            .min(cfg.max_boost_per_edge);
                            if lower.len() > self.max_en_len {
                                self.max_en_len = lower.len();
                            }
                            upsert_surface_variant(
                                &mut self.en_boost,
                                lower,
                                part.to_string(),
                                sub_boost,
                                4,
                            );
                        }
                    }
                }
            } else if is_ascii_digits {
                let boost = cfg.hotword_boost.min(cfg.max_boost_per_edge);
                self.num_boost
                    .entry(trimmed.to_string())
                    .and_modify(|v| *v = v.max(boost))
                    .or_insert(boost);
            } else {
                // Check if the entire hotword is a mixed-script / alphanumeric phrase
                // (e.g. `Gemini 4 Neon`, `Rust 引擎`, `學習交流 2 群`, `Python 3`)
                let all_clean_mix = trimmed.chars().all(|c| {
                    is_cjk_char(c)
                        || c.is_ascii_alphanumeric()
                        || is_context_space(c)
                        || is_opt_mixed_symbol(c)
                });
                let has_cjk = trimmed.chars().any(is_cjk_char);
                let has_alpha = trimmed.chars().any(|c| c.is_ascii_alphabetic());
                let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
                let kind_cnt = (has_cjk as u8) + (has_alpha as u8) + (has_digit as u8);
                // Reject polluted raw-shuangpin+CJK strings like `vl了之后` where the only ASCII
                // component is a 1..=2 char all-lowercase run with no digits or uppercase acronym.
                let has_valid_alpha_component = if has_cjk && has_alpha && !has_digit {
                    let mut ok = false;
                    let mut cur_len = 0usize;
                    let mut cur_upper = false;
                    for ch in trimmed.chars() {
                        if ch.is_ascii_alphabetic() {
                            cur_len += 1;
                            if ch.is_ascii_uppercase() {
                                cur_upper = true;
                            }
                        } else {
                            if cur_len >= 3 || cur_upper {
                                ok = true;
                                break;
                            }
                            cur_len = 0;
                            cur_upper = false;
                        }
                    }
                    ok || cur_len >= 3 || cur_upper
                } else {
                    true
                };
                if all_clean_mix && kind_cnt >= 2 && has_valid_alpha_component {
                    let non_space_cnt = trimmed.chars().filter(|c| !is_context_space(*c)).count();
                    let len_bonus = 1.5 * non_space_cnt.saturating_sub(2).min(8) as f64;
                    let boost = (cfg.hotword_boost + len_bonus).min(cfg.max_boost_per_edge + 10.0);
                    self.add_mixed_phrase(trimmed, boost, lexicon);
                }

                // Extract CJK runs (allowing internal single spaces between CJK chars, e.g. `朱 佳 偉`, `確 定`)
                // as well as component English words & digit tokens.
                let all_chars: Vec<char> = trimmed.chars().collect();
                let mut i = 0usize;
                while i < all_chars.len() {
                    if is_cjk_char(all_chars[i]) {
                        let start = i;
                        let mut end = i + 1;
                        i += 1;
                        while i < all_chars.len() {
                            if is_cjk_char(all_chars[i]) {
                                i += 1;
                                end = i;
                            } else if is_context_space(all_chars[i])
                                && i + 1 < all_chars.len()
                                && is_cjk_char(all_chars[i + 1])
                            {
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        let run = &all_chars[start..end];
                        let run_str: String = run.iter().collect();
                        let compact_cjk: String = run
                            .iter()
                            .copied()
                            .filter(|c| !is_context_space(*c))
                            .collect();
                        let rlen = compact_cjk.chars().count();
                        let simp_str = t2s::to_simplified(&compact_cjk);

                        let is_oov = !lexicon.contains_zh_word(&simp_str);
                        let has_space = run_str.chars().any(is_context_space);
                        let per_char_bonus = if is_oov || has_space { 3.2 } else { 1.5 };
                        let len_bonus = per_char_bonus * (rlen.saturating_sub(1)) as f64;
                        let cap_max =
                            cfg.max_boost_per_edge + if is_oov || has_space { 14.0 } else { 6.0 };
                        let boost = (cfg.hotword_boost + len_bonus).min(cap_max);
                        self.zh_boost
                            .entry(run_str.clone())
                            .and_modify(|v| *v = v.max(boost))
                            .or_insert(boost);

                        if (2..=12).contains(&rlen) {
                            self.index_dynamic_zh_phrase(&run_str, lexicon, true);
                            if is_oov && !has_space && (3..=6).contains(&rlen) {
                                self.index_oov_subwords(&run_str, boost, lexicon, cfg, true);
                            }
                        }

                        let simp_chars: Vec<char> = simp_str.chars().collect();
                        for &c in &simp_chars {
                            if !lexicon.is_high_freq_stop_char(c) {
                                self.protected_chars.insert(c);
                                // Mild single-char boost for uncommon chars appearing in page
                                // hotwords (e.g. `钰` in `钰子一`) so typing `yu` brings it to Page 1.
                                let mut buf = [0u8; 4];
                                let cs = c.encode_utf8(&mut buf);
                                let char_boost = (cfg.hotword_boost * 0.50).min(3.8);
                                self.zh_boost
                                    .entry(cs.to_string())
                                    .and_modify(|v| *v = v.max(char_boost))
                                    .or_insert(char_boost);
                            }
                        }
                        for w in simp_chars.windows(2) {
                            let pair = (w[0], w[1]);
                            let bi_boost = (cfg.hotword_boost * 0.65).min(cfg.max_boost_per_edge);
                            self.doc_char_bigrams
                                .entry(pair)
                                .and_modify(|v| *v = v.max(bi_boost))
                                .or_insert(bi_boost);
                        }
                    } else if all_chars[i].is_ascii_alphabetic() {
                        let start = i;
                        while i < all_chars.len() && all_chars[i].is_ascii_alphabetic() {
                            i += 1;
                        }
                        let tok: String = all_chars[start..i].iter().collect();
                        let tok_has_upper = tok.bytes().any(|b| b.is_ascii_uppercase());
                        if tok.len() >= 2
                            && tok.len() <= 24
                            && !(tok.len() == 2 && !tok_has_upper)
                        {
                            let lower = tok.to_ascii_lowercase();
                            if lower.len() > self.max_en_len {
                                self.max_en_len = lower.len();
                            }
                            let sub_boost = (cfg.hotword_boost
                                * 0.85
                                * en_hotword_len_scale(lower.len()))
                            .min(cfg.max_boost_per_edge);
                            upsert_surface_variant(&mut self.en_boost, lower, tok, sub_boost, 4);
                        }
                    } else if all_chars[i].is_ascii_digit() {
                        let start = i;
                        while i < all_chars.len() && all_chars[i].is_ascii_digit() {
                            i += 1;
                        }
                        if i - start >= 2 && i - start <= 16 {
                            let num_str: String = all_chars[start..i].iter().collect();
                            let sub_boost = (cfg.hotword_boost * 0.85).min(cfg.max_boost_per_edge);
                            self.num_boost
                                .entry(num_str)
                                .and_modify(|v| *v = v.max(sub_boost))
                                .or_insert(sub_boost);
                        }
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }

    /// Single-pass ingestion of an ultra-long article / full-page DOM text.
    /// Extracts Chinese dictionary words, non-stopword Chinese char bigrams (for OOV names/terms),
    /// English & code identifiers (splitting camelCase / snake_case), and numbers.
    pub fn ingest_document(&mut self, text: &str, lexicon: &Lexicon, cfg: &ContextConfig) {
        self.ingest_document_with_emoji(text, lexicon, None, cfg);
    }

    pub fn ingest_document_with_emoji(
        &mut self,
        text: &str,
        lexicon: &Lexicon,
        emoji: Option<&EmojiMapper>,
        cfg: &ContextConfig,
    ) {
        if text.is_empty() {
            return;
        }
        self.ingest_page_char_ngrams(text, 1);
        let chars: Vec<char> = text.chars().collect();
        self.source_chars += chars.len();

        self.extract_doc_compound_tokens(&chars, lexicon, cfg);
        if let Some(em) = emoji.filter(|e| !e.is_empty()) {
            self.extract_doc_emoji_phrases(&chars, lexicon, em, cfg);
        }
        let counts = scan_doc_counts(&chars, lexicon);
        self.apply_doc_counts(counts, lexicon, cfg);
    }

    /// Ingest the user's recently typed `left_context` tail as a recency-weighted cache overlay:
    /// runs normal document extraction and adds a modest cache boost to multi-char words/terms
    /// the user literally just typed (e.g. `七喜`, `副支`, `驻场`, `控件`, `荷叶鸡`), without
    /// boosting ubiquitous single chars or distant page labels.
    pub fn ingest_recent_left_context(
        &mut self,
        text: &str,
        lexicon: &Lexicon,
        emoji: Option<&EmojiMapper>,
        cfg: &ContextConfig,
    ) {
        if text.is_empty() {
            return;
        }
        self.ingest_document_with_emoji(text, lexicon, emoji, cfg);
        let cap = cfg.max_boost_per_edge;
        let cache_bonus = 2.4;
        for (word, boost) in &mut self.zh_boost {
            let char_len = word.chars().filter(|c| !is_context_space(*c)).count();
            if char_len >= 2 {
                let eff_cap = (cap + 3.2 * (char_len.saturating_sub(2)) as f64).min(cap + 10.0);
                *boost = (*boost + cache_bonus).min(eff_cap);
            }
        }
        for variants in self.en_boost.values_mut() {
            for (surf, boost) in variants.iter_mut() {
                if surf.len() >= 3 {
                    *boost = (*boost + cache_bonus * 0.6).min(cap);
                }
            }
        }
    }

    /// Extract adjacent CJK/ASCII + Emoji phrases from page text (e.g. `斗⬆️`, `big🥚`, `牛🍺`,
    /// `❤️中国`) using reverse lookup from `EmojiMapper`, indexing them into `mixed_phrases`
    /// so they only appear when actually present in context (never polluting normal typing).
    fn extract_doc_emoji_phrases(
        &mut self,
        chars: &[char],
        lexicon: &Lexicon,
        emoji: &EmojiMapper,
        cfg: &ContextConfig,
    ) {
        let cn = chars.len();
        let mut counts: HashMap<String, u32> = HashMap::new();
        let mut i = 0usize;
        while i < cn {
            if let Some((em_len, em_surface)) = emoji.emoji_cluster_at(chars, i) {
                // 1. Left-adjacent CJK (1-char always, plus 2-char if dictionary word or non-stopword)
                if i > 0 && is_cjk_char(chars[i - 1]) {
                    let s1: String = format!("{}{}", chars[i - 1], em_surface);
                    *counts.entry(s1).or_insert(0) += 1;
                    if i >= 2 && is_cjk_char(chars[i - 2]) {
                        let p2_orig: String = chars[i - 2..i].iter().collect();
                        let p2_simp = t2s::to_simplified(&p2_orig);
                        if lexicon.contains_zh_word(&p2_simp)
                            || (!lexicon.is_high_freq_stop_char(chars[i - 2])
                                && !lexicon.is_high_freq_stop_char(chars[i - 1]))
                        {
                            let s2 = format!("{}{}", p2_orig, em_surface);
                            *counts.entry(s2).or_insert(0) += 1;
                        }
                    }
                } else if i > 0 && chars[i - 1].is_ascii_alphabetic() {
                    // 2. Left-adjacent ASCII word (e.g. `big🥚`)
                    let mut start = i - 1;
                    while start > 0 && chars[start - 1].is_ascii_alphabetic() {
                        start -= 1;
                    }
                    let wlen = i - start;
                    if (2..=12).contains(&wlen) {
                        let prefix: String = chars[start..i].iter().collect();
                        let surface = format!("{}{}", prefix, em_surface);
                        *counts.entry(surface).or_insert(0) += 1;
                    }
                }
                // 3. Right-adjacent CJK (e.g. `❤️中国`, `🔥了`)
                let after = i + em_len;
                if after < cn && is_cjk_char(chars[after]) {
                    let s1 = format!("{}{}", em_surface, chars[after]);
                    *counts.entry(s1).or_insert(0) += 1;
                    if after + 1 < cn && is_cjk_char(chars[after + 1]) {
                        let r2_orig: String = chars[after..after + 2].iter().collect();
                        let r2_simp = t2s::to_simplified(&r2_orig);
                        if lexicon.contains_zh_word(&r2_simp) {
                            let s2 = format!("{}{}", em_surface, r2_orig);
                            *counts.entry(s2).or_insert(0) += 1;
                        }
                    }
                }
                i += em_len;
            } else {
                i += 1;
            }
        }
        for (surface, cnt) in counts {
            let tf_mult = (1.0 + 0.55 * (cnt as f64).ln()).min(2.2);
            let boost = (cfg.doc_word_boost * tf_mult + 3.5).min(cfg.max_boost_per_edge + 4.0);
            self.add_mixed_phrase_with_emoji(&surface, boost, lexicon, Some(emoji));
        }
    }

    /// Extract compound code/path/symbol tokens (`src/context.rs`, `zime-core`,
    /// `user_profile.json`, `std::io`, `C++`, `46.1万`, `Qwen 3.5`) directly from page text.
    fn extract_doc_compound_tokens(
        &mut self,
        chars: &[char],
        lexicon: &Lexicon,
        cfg: &ContextConfig,
    ) {
        let mut ci = 0usize;
        let cn = chars.len();
        let mut comp_counts: HashMap<String, u32> = HashMap::new();
        let mut num_cjk_counts: HashMap<String, u32> = HashMap::new();

        while ci < cn {
            if chars[ci].is_ascii_alphanumeric() {
                let start = ci;
                let mut has_conn = false;
                while ci < cn && is_code_compound_char(chars[ci]) {
                    if is_code_connector(chars[ci]) {
                        has_conn = true;
                    }
                    ci += 1;
                }
                // Trim trailing sentence punctuation like `.` or `:` at end of a sentence
                let mut end = ci;
                while end > start
                    && matches!(chars[end - 1], '.' | ':' | '-' | '/' | '\\')
                    && !(end >= start + 2 && chars[end - 1] == '+' && chars[end - 2] == '+')
                {
                    end -= 1;
                }
                if has_conn && end > start + 2 && end - start <= 48 {
                    let slice: String = chars[start..end].iter().collect();
                    if slice.chars().any(is_code_connector) {
                        // Check for decimal/version + CJK unit like `46.1万` or `3.5亿`
                        if end < cn
                            && is_cjk_char(chars[end])
                            && slice.chars().all(|c| c.is_ascii_digit() || c == '.')
                            && slice.contains('.')
                            && num_cjk_counts.len() < 256
                        {
                            let mut cjk_end = end;
                            while cjk_end < cn && is_cjk_char(chars[cjk_end]) && cjk_end - end < 3 {
                                cjk_end += 1;
                            }
                            let surf: String = chars[start..cjk_end].iter().collect();
                            *num_cjk_counts.entry(surf).or_insert(0) += 1;
                        } else if slice.chars().any(|c| c.is_ascii_alphabetic())
                            && comp_counts.len() < 1024
                        {
                            *comp_counts.entry(slice).or_insert(0) += 1;
                        }
                    }
                }
            } else {
                ci += 1;
            }
        }

        for (tok, cnt) in comp_counts {
            let conn_cnt = tok.chars().filter(|c| is_code_connector(*c)).count();
            let tf_mult = (1.0 + 0.25 * (cnt as f64).ln()).min(1.6);
            let bonus = 4.5 * (conn_cnt.min(3)) as f64;
            let boost =
                (cfg.doc_en_boost * tf_mult + bonus).min(cfg.max_boost_per_edge + bonus);
            self.add_literal_compound_token(&tok, boost, lexicon);
        }
        for (surf, cnt) in num_cjk_counts {
            let tf_mult = (1.0 + 0.25 * (cnt as f64).ln()).min(1.8);
            let boost = (cfg.doc_word_boost * tf_mult + 4.5).min(cfg.max_boost_per_edge + 6.0);
            self.add_mixed_phrase(&surf, boost, lexicon);
        }
    }

    fn apply_doc_counts(&mut self, counts: DocCounts, lexicon: &Lexicon, cfg: &ContextConfig) {
        let cap = cfg.max_doc_terms.max(64);

        // Retain top-TF Chinese words
        let mut zh_vec: Vec<(String, u32)> = counts.zh_counts.into_iter().collect();
        if zh_vec.len() > cap {
            zh_vec.sort_unstable_by_key(|item| Reverse(item.1));
            zh_vec.truncate(cap);
        }
        for (word, cnt) in zh_vec {
            let char_len = word.chars().count();
            let tf_mult = (1.0 + 0.35 * (cnt as f64).ln()).min(2.6);
            let len_mult = if char_len >= 3 { 1.15 } else { 1.0 };
            let boost = (cfg.doc_word_boost * tf_mult * len_mult).min(cfg.max_boost_per_edge);
            self.zh_boost
                .entry(word.clone())
                .and_modify(|v| *v = v.max(boost))
                .or_insert(boost);
            if (2..=6).contains(&char_len) {
                self.index_zh_jianpin_only(&word, lexicon);
            }
        }

        // Retain top-TF English / code tokens while preserving distinct case variants
        let mut en_vec: Vec<RankedEnBucket> = counts
            .en_counts
            .into_iter()
            .map(|(k, variants)| {
                let total: u32 = variants.iter().map(|(_, c)| *c).sum();
                (k, variants, total)
            })
            .collect();
        if en_vec.len() > cap {
            en_vec.sort_unstable_by_key(|item| Reverse(item.2));
            en_vec.truncate(cap);
        }
        for (lower, variants, _) in en_vec {
            for (surface, cnt) in variants {
                let Some(len_scale) = en_doc_len_scale(&lower, &surface) else {
                    continue;
                };
                if lower.len() > self.max_en_len {
                    self.max_en_len = lower.len();
                }
                let tf_mult = (1.0 + 0.25 * (cnt as f64).ln()).min(1.6);
                let boost = (cfg.doc_en_boost * tf_mult * len_scale).min(cfg.max_boost_per_edge);
                upsert_surface_variant(&mut self.en_boost, lower.clone(), surface, boost, 4);
            }
        }

        // Retain top-TF numeric tokens
        let mut num_vec: Vec<(String, u32)> = counts.num_counts.into_iter().collect();
        if num_vec.len() > cap / 2 {
            num_vec.sort_unstable_by_key(|item| Reverse(item.1));
            num_vec.truncate(cap / 2);
        }
        for (num, cnt) in num_vec {
            let tf_mult = (1.0 + 0.25 * (cnt as f64).ln()).min(1.5);
            let num_len_scale = if num.len() <= 2 { 0.25 } else { 1.0 };
            let boost = (cfg.doc_num_boost * tf_mult * num_len_scale).min(cfg.max_boost_per_edge);
            self.num_boost
                .entry(num)
                .and_modify(|v| *v = v.max(boost))
                .or_insert(boost);
        }

        // Retain top-TF non-stopword Chinese char bigrams (for OOV names/phrases)
        let mut bi_vec: Vec<((char, char), u32)> = counts.bigram_counts.into_iter().collect();
        if bi_vec.len() > cap {
            bi_vec.sort_unstable_by_key(|item| Reverse(item.1));
            bi_vec.truncate(cap);
        }
        for (pair, cnt) in bi_vec {
            let tf_mult = (1.0 + 0.30 * (cnt as f64).ln()).min(1.6);
            let boost = (cfg.doc_bigram_boost * tf_mult).min(cfg.max_boost_per_edge * 0.5);
            self.doc_char_bigrams
                .entry(pair)
                .and_modify(|v| *v = v.max(boost))
                .or_insert(boost);
        }

        // Protect up to 1024 non-stopword CJK chars from the page against Lattice single-char truncation
        let mut ch_vec: Vec<(char, u32)> = counts.cjk_char_counts.into_iter().collect();
        if ch_vec.len() > 1024 {
            ch_vec.sort_unstable_by_key(|item| Reverse(item.1));
            ch_vec.truncate(1024);
        }
        for (ch, _) in ch_vec {
            self.protected_chars.insert(ch);
        }

        // Index top OOV short CJK runs (titles/nicknames) & repeated OOV 2..=3 char names into `zh_trie`
        let mut oov_candidates: Vec<(String, u32)> = counts.oov_run_counts.into_iter().collect();
        for (phrase, cnt) in counts.oov_sub_counts {
            if cnt >= 2 {
                oov_candidates.push((phrase, cnt));
            }
        }
        if oov_candidates.len() > 256 {
            oov_candidates.sort_unstable_by_key(|item| Reverse(item.1));
            oov_candidates.truncate(256);
        }
        for (phrase, cnt) in oov_candidates {
            let char_len = phrase.chars().count();
            let tf_mult = (1.0 + 0.35 * (cnt as f64).ln()).min(2.2);
            let len_bonus = 1.2 * (char_len.saturating_sub(2)) as f64;
            let boost =
                (cfg.doc_word_boost * tf_mult + len_bonus).min(cfg.max_boost_per_edge + 3.0);
            self.zh_boost
                .entry(phrase.clone())
                .and_modify(|v| *v = v.max(boost))
                .or_insert(boost);
            self.index_dynamic_zh_phrase(&phrase, lexicon, true);
            if (3..=6).contains(&char_len) && !phrase.chars().any(is_context_space) {
                self.index_oov_subwords(&phrase, boost, lexicon, cfg, true);
            }
        }

        // Also index Traditional-surface dictionary words from page text into `zh_trie`
        if !counts.trad_dict_counts.is_empty() {
            let mut trad_vec: Vec<(String, u32)> = counts.trad_dict_counts.into_iter().collect();
            if trad_vec.len() > 512 {
                trad_vec.sort_unstable_by_key(|item| Reverse(item.1));
                trad_vec.truncate(512);
            }
            for (phrase, _) in trad_vec {
                self.index_dynamic_zh_phrase(&phrase, lexicon, true);
            }
        }

        // Index space-preserving Chinese terms from page text (`確 定`, `朱 佳 偉`, `量子 糾纏`)
        if !counts.spaced_zh_counts.is_empty() {
            let mut spaced_vec: Vec<(String, u32)> = counts.spaced_zh_counts.into_iter().collect();
            if spaced_vec.len() > 128 {
                spaced_vec.sort_unstable_by_key(|item| Reverse(item.1));
                spaced_vec.truncate(128);
            }
            for (phrase, cnt) in spaced_vec {
                let char_len = phrase.chars().filter(|c| !is_context_space(*c)).count();
                let tf_mult = (1.0 + 0.35 * (cnt as f64).ln()).min(2.2);
                let len_bonus = 2.5 * char_len.saturating_sub(1) as f64;
                let boost =
                    (cfg.doc_word_boost * tf_mult + len_bonus).min(cfg.max_boost_per_edge + 8.0);
                self.zh_boost
                    .entry(phrase.clone())
                    .and_modify(|v| *v = v.max(boost))
                    .or_insert(boost);
                self.index_dynamic_zh_phrase(&phrase, lexicon, true);
            }
        }

        // Index space-preserving multi-word English phrases (`Google DeepMind`, `Pull Request`, `beam search`)
        if !counts.en_phrase_counts.is_empty() {
            let mut ep_vec: Vec<(String, (String, u32, bool))> = counts
                .en_phrase_counts
                .into_iter()
                .filter(|(_, (_, cnt, is_title))| *is_title || *cnt >= 2)
                .collect();
            if ep_vec.len() > 256 {
                ep_vec.sort_unstable_by_key(|item| Reverse(item.1 .1));
                ep_vec.truncate(256);
            }
            for (surface, (compact, cnt, _)) in ep_vec {
                if compact.len() > self.max_en_len {
                    self.max_en_len = compact.len();
                }
                let space_cnt = surface.chars().filter(|c| is_context_space(*c)).count();
                let phrase_bonus = 5.0 * (space_cnt.min(3)) as f64;
                let tf_mult = (1.0 + 0.25 * (cnt as f64).ln()).min(1.8);
                let boost = (cfg.doc_en_boost * tf_mult + phrase_bonus)
                    .min(cfg.max_boost_per_edge + phrase_bonus);
                upsert_surface_variant(&mut self.en_boost, compact, surface, boost, 4);
            }
        }

        // Index space-preserving mixed phrases (`Gemini 4 Neon`, `Python 3`, `Rust 引擎`)
        if !counts.mixed_doc_counts.is_empty() {
            let mut mix_vec: Vec<(String, u32)> = counts.mixed_doc_counts.into_iter().collect();
            if mix_vec.len() > 64 {
                mix_vec.sort_unstable_by_key(|item| Reverse(item.1));
                mix_vec.truncate(64);
            }
            for (surface, cnt) in mix_vec {
                let space_cnt = surface.chars().filter(|c| is_context_space(*c)).count();
                let phrase_bonus = 5.0 * (space_cnt.min(3)) as f64;
                let tf_mult = (1.0 + 0.30 * (cnt as f64).ln()).min(2.0);
                let boost = (cfg.doc_en_boost * tf_mult + phrase_bonus)
                    .min(cfg.max_boost_per_edge + phrase_bonus);
                self.add_mixed_phrase(&surface, boost, lexicon);
            }
        }
    }

    /// Compute which character positions in `simp_chars` are covered by any `>= 2`-char dictionary word.
    fn dict_covered_mask(simp_chars: &[char], lexicon: &Lexicon) -> Vec<bool> {
        let len = simp_chars.len();
        let mut covered = vec![false; len];
        let mut buf = String::with_capacity(24);
        for s in 0..len {
            buf.clear();
            buf.push(simp_chars[s]);
            let max_l = (len - s).min(6);
            for l in 2..=max_l {
                buf.push(simp_chars[s + l - 1]);
                if lexicon.contains_zh_word(&buf) {
                    for cov in &mut covered[s..s + l] {
                        *cov = true;
                    }
                }
            }
        }
        covered
    }

    /// Index OOV 2..=3 char subwords/prefixes of an OOV 3..=6 char CJK term (e.g. `基米斗` -> `基米`, `米斗`;
    /// `哈基朱猫` -> `哈基朱`) so users can type a prefix or shortened form of a screen/context proper noun
    /// as a single dynamic word.
    ///
    /// Crucially, slices whose characters are already completely covered by `>= 2`-char dictionary words
    /// (e.g. `班打卡` sliced across `上班`+`打卡` inside `上班打卡提醒`) are NEVER indexed as pseudo-OOV words,
    /// preventing cross-word-boundary garbage slices from hijacking Jianpin/Quanpin decoding.
    fn index_oov_subwords(
        &mut self,
        phrase: &str,
        parent_boost: f64,
        lexicon: &Lexicon,
        cfg: &ContextConfig,
        also_jianpin: bool,
    ) {
        let chars: Vec<char> = phrase.chars().collect();
        let len = chars.len();
        if !(3..=6).contains(&len) || !chars.iter().all(|c| is_cjk_char(*c)) {
            return;
        }
        let simp_chars: Vec<char> = chars.iter().map(|&c| t2s::to_simplified_char(c)).collect();
        let covered = Self::dict_covered_mask(&simp_chars, lexicon);
        if covered.iter().all(|&c| c) {
            return;
        }
        let mut slices: Vec<(usize, usize)> = Vec::new();
        if len <= 4 {
            for s in 0..=(len - 2) {
                slices.push((s, s + 2));
            }
            if len == 4 {
                slices.push((0, 3));
                slices.push((1, 4));
            }
        } else {
            slices.push((0, 2));
            for s in 0..=(len - 3) {
                slices.push((s, s + 3));
            }
        }
        let sub_boost = (parent_boost * 0.85).min(cfg.max_boost_per_edge);
        for (s, e) in slices {
            // Skip any slice fully covered by known dictionary words (cross-word boundary artifacts
            // like `班打卡` from `上班打卡提醒`), and only index slices containing genuine OOV chars.
            if covered[s..e].iter().all(|&c| c) {
                continue;
            }
            let sub: String = chars[s..e].iter().collect();
            let sub_simp = t2s::to_simplified(&sub);
            let mut sc = sub_simp.chars();
            let first = sc.next().unwrap_or('\0');
            let last = sc.last().unwrap_or(first);
            if is_oov_boundary_particle(first)
                || is_oov_boundary_particle(last)
                || lexicon.contains_zh_word(&sub_simp)
            {
                continue;
            }
            self.zh_boost
                .entry(sub.clone())
                .and_modify(|v| *v = v.max(sub_boost))
                .or_insert(sub_boost);
            self.index_dynamic_zh_phrase(&sub, lexicon, also_jianpin);
        }
    }

    /// Fast O(len) check: returns true if `left_context` introduces any unindexed CJK term/char,
    /// English word, or compound code token not yet present in `self`.
    pub fn needs_left_context_overlay(
        &self,
        left_context: &str,
        window_chars: usize,
        lexicon: &Lexicon,
    ) -> bool {
        if left_context.is_empty() || window_chars == 0 {
            return false;
        }
        let chars: Vec<char> = left_context.chars().collect();
        let start = chars.len().saturating_sub(window_chars);
        let tail = &chars[start..];
        let mut i = 0usize;
        while i < tail.len() {
            if is_cjk_char(tail[i]) {
                let rs = i;
                while i < tail.len() && is_cjk_char(tail[i]) {
                    let simp = t2s::to_simplified_char(tail[i]);
                    if !lexicon.is_high_freq_stop_char(simp) && !self.protected_chars.contains(&simp)
                    {
                        return true;
                    }
                    i += 1;
                }
                let run_len = i - rs;
                if (2..=6).contains(&run_len) {
                    let run_str: String = tail[rs..i].iter().collect();
                    if !self.zh_boost.contains_key(&run_str) {
                        return true;
                    }
                } else if run_len > 6 {
                    // Check if any 2..=6 dictionary word in the run is missing from `zh_boost`
                    let mut simp_buf = String::with_capacity(24);
                    for s in rs..i {
                        simp_buf.clear();
                        simp_buf.push(t2s::to_simplified_char(tail[s]));
                        let max_l = (i - s).min(6);
                        for len in 2..=max_l {
                            simp_buf.push(t2s::to_simplified_char(tail[s + len - 1]));
                            if lexicon.contains_zh_word(&simp_buf)
                                && !self.zh_boost.contains_key(&simp_buf)
                            {
                                return true;
                            }
                        }
                    }
                }
            } else if tail[i].is_ascii_alphabetic() {
                let rs = i;
                let mut has_connector = false;
                while i < tail.len() && is_code_compound_char(tail[i]) {
                    if is_code_connector(tail[i]) {
                        has_connector = true;
                    }
                    i += 1;
                }
                let raw: String = tail[rs..i].iter().collect();
                let trimmed = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                if trimmed.len() >= 2 {
                    if has_connector && trimmed.len() >= 3 {
                        let lower_comp = trimmed.to_ascii_lowercase();
                        if !self.literal_tokens.contains_key(&lower_comp) {
                            return true;
                        }
                    }
                    // Check each alphabetic sub-token (and camelCase subwords)
                    let mut k = 0usize;
                    let bytes = trimmed.as_bytes();
                    while k < bytes.len() {
                        if bytes[k].is_ascii_alphabetic() {
                            let ws = k;
                            while k < bytes.len() && bytes[k].is_ascii_alphabetic() {
                                k += 1;
                            }
                            let word = &trimmed[ws..k];
                            let lower = word.to_ascii_lowercase();
                            if en_doc_len_scale(&lower, word).is_some() {
                                let has_surface = self
                                    .en_boost
                                    .get(&lower)
                                    .map(|vs| vs.iter().any(|(s, _)| s == word))
                                    .unwrap_or(false);
                                if !has_surface {
                                    return true;
                                }
                            }
                            for sub in split_camel_case(word) {
                                if sub.len() >= 2 && sub.len() < word.len() {
                                    let sub_lower = sub.to_ascii_lowercase();
                                    if en_doc_len_scale(&sub_lower, &sub).is_some()
                                        && !self.en_boost.contains_key(&sub_lower)
                                    {
                                        return true;
                                    }
                                }
                            }
                        } else {
                            k += 1;
                        }
                    }
                }
            } else {
                i += 1;
            }
        }
        false
    }
}

fn flush_spaced_single_cjk(
    seq: &mut Vec<(char, usize)>,
    out: &mut HashMap<String, u32>,
    lexicon: &Lexicon,
) {
    let m = seq.len();
    if m >= 2 && out.len() < 1024 {
        let mut found_dict_sub = false;
        // Extract any dictionary-verified spaced sub-phrases (handles e.g. `確 定 或 取 消` -> `確 定`, `取 消`
        // and `聯 繫 我 們` -> `聯 繫 我 們`)
        let mut simp_sub = String::with_capacity(16);
        let mut orig_sub = String::with_capacity(24);
        for s in 0..m {
            simp_sub.clear();
            orig_sub.clear();
            let max_l = (m - s).min(6);
            for len in 1..=max_l {
                let c = seq[s + len - 1].0;
                simp_sub.push(t2s::to_simplified_char(c));
                if len > 1 {
                    orig_sub.push(' ');
                }
                orig_sub.push(c);
                if len >= 2 && lexicon.contains_zh_word(&simp_sub) {
                    *out.entry(orig_sub.clone()).or_insert(0) += 1;
                    found_dict_sub = true;
                }
            }
        }
        // If no dictionary match (e.g. OOV spaced name like `朱 佳 偉`), keep the full short run (2..=4 chars)
        if !found_dict_sub && (2..=4).contains(&m) {
            let mut surface = String::with_capacity(m * 4);
            for (idx, &(c, _)) in seq.iter().enumerate() {
                if idx > 0 {
                    surface.push(' ');
                }
                surface.push(c);
            }
            *out.entry(surface).or_insert(0) += 1;
        }
    }
    seq.clear();
}

fn scan_doc_counts(chars: &[char], lexicon: &Lexicon) -> DocCounts {
    let mut counts = DocCounts::default();
    let mut prev2_tok: Option<DocTok> = None;
    let mut prev1_tok: Option<DocTok> = None;
    let mut spaced_single_cjk: Vec<(char, usize)> = Vec::new();

    let n = chars.len();
    let mut i = 0usize;
    let mut simp_buf = String::with_capacity(24);
    let mut orig_buf = String::with_capacity(24);

    while i < n {
        let ch = chars[i];
        if is_cjk_char(ch) {
            let run_start = i;
            while i < n && is_cjk_char(chars[i]) {
                i += 1;
            }
            let orig_run = &chars[run_start..i];
            let rlen = orig_run.len();
            let orig_run_str: String = orig_run.iter().collect();
            let simp_cow = t2s::to_simplified(&orig_run_str);
            let has_trad = matches!(simp_cow, std::borrow::Cow::Owned(_));
            let simp_chars_vec: Vec<char> = if has_trad {
                let v: Vec<char> = simp_cow.chars().collect();
                if v.len() == rlen {
                    v
                } else {
                    orig_run
                        .iter()
                        .map(|&c| t2s::to_simplified_char(c))
                        .collect()
                }
            } else {
                Vec::new()
            };
            let simp_run: &[char] = if has_trad { &simp_chars_vec } else { orig_run };
            let simp_run_str: String = if has_trad {
                simp_cow.into_owned()
            } else {
                orig_run_str.clone()
            };

            // Detect single-char spaced CJK sequences (`確 定`, `朱 佳 偉`, `联 系 我 们`)
            if rlen == 1 {
                let contiguous = spaced_single_cjk
                    .last()
                    .map(|&(_, prev_end)| {
                        run_start == prev_end + 1 && is_context_space(chars[prev_end])
                    })
                    .unwrap_or(false);
                if !contiguous {
                    flush_spaced_single_cjk(
                        &mut spaced_single_cjk,
                        &mut counts.spaced_zh_counts,
                        lexicon,
                    );
                }
                spaced_single_cjk.push((orig_run[0], i));
            } else {
                flush_spaced_single_cjk(
                    &mut spaced_single_cjk,
                    &mut counts.spaced_zh_counts,
                    lexicon,
                );
            }

            // Check single-space adjacency with `prev1_tok`
            let sep_by_space = prev1_tok
                .as_ref()
                .map(|t| {
                    let pend = match t {
                        DocTok::Cjk { end, .. }
                        | DocTok::En { end, .. }
                        | DocTok::Num { end, .. } => *end,
                    };
                    run_start == pend + 1 && is_context_space(chars[pend])
                })
                .unwrap_or(false);

            if sep_by_space {
                match &prev1_tok {
                    Some(DocTok::Cjk {
                        orig: p_orig,
                        simp: p_simp,
                        ..
                    }) => {
                        let total_c = p_simp.chars().count() + rlen;
                        if (2..=6).contains(&total_c) && !(p_simp.chars().count() == 1 && rlen == 1)
                        {
                            let joined_simp = format!("{}{}", p_simp, simp_run_str);
                            if lexicon.contains_zh_word(&joined_simp)
                                && counts.spaced_zh_counts.len() < 1024
                            {
                                let surface = format!("{} {}", p_orig, orig_run_str);
                                *counts.spaced_zh_counts.entry(surface).or_insert(0) += 1;
                            }
                        }
                    }
                    Some(DocTok::En { raw: p_en, .. }) => {
                        let first_upper = p_en
                            .bytes()
                            .next()
                            .map(|b| b.is_ascii_uppercase())
                            .unwrap_or(false);
                        if first_upper
                            && (2..=16).contains(&p_en.len())
                            && (2..=4).contains(&rlen)
                            && lexicon.contains_zh_word(&simp_run_str)
                            && counts.mixed_doc_counts.len() < 512
                        {
                            let surface = format!("{} {}", p_en, orig_run_str);
                            *counts.mixed_doc_counts.entry(surface).or_insert(0) += 1;
                        }
                    }
                    _ => {}
                }
            }

            if (2..=8).contains(&rlen) && !lexicon.contains_zh_word(&simp_run_str) {
                *counts.oov_run_counts.entry(orig_run_str.clone()).or_insert(0) += 1;
            }

            let mut covered_by_dict = vec![false; rlen];
            for s in 0..rlen {
                let c0 = simp_run[s];
                if !lexicon.is_high_freq_stop_char(c0) {
                    *counts.cjk_char_counts.entry(c0).or_insert(0) += 1;
                }
                if s + 1 < rlen {
                    let c1 = simp_run[s + 1];
                    if !lexicon.is_high_freq_stop_char(c0) && !lexicon.is_high_freq_stop_char(c1) {
                        *counts.bigram_counts.entry((c0, c1)).or_insert(0) += 1;
                    }
                }

                simp_buf.clear();
                simp_buf.push(c0);
                if has_trad {
                    orig_buf.clear();
                    orig_buf.push(orig_run[s]);
                }
                let max_l = (rlen - s).min(6);
                for len in 2..=max_l {
                    let last_simp = simp_run[s + len - 1];
                    simp_buf.push(last_simp);
                    if has_trad {
                        orig_buf.push(orig_run[s + len - 1]);
                    }
                    let surface = if has_trad { &orig_buf } else { &simp_buf };
                    if lexicon.contains_zh_word(&simp_buf) {
                        for cov in &mut covered_by_dict[s..s + len] {
                            *cov = true;
                        }
                        if let Some(cnt) = counts.zh_counts.get_mut(surface) {
                            *cnt += 1;
                        } else {
                            counts.zh_counts.insert(surface.clone(), 1);
                        }
                        if has_trad
                            && orig_buf != simp_buf
                            && counts.trad_dict_counts.len() < 4096
                        {
                            if let Some(cnt) = counts.trad_dict_counts.get_mut(&orig_buf) {
                                *cnt += 1;
                            } else {
                                counts.trad_dict_counts.insert(orig_buf.clone(), 1);
                            }
                        }
                    }
                }
            }

            // Record repeated OOV 2..=3 char substrings ONLY when at least one character in the
            // substring is NOT already covered by a dictionary word (preventing cross-word-boundary
            // artifacts like `班打卡` from `上班打卡提醒` from being promoted as pseudo-OOV nouns).
            if counts.oov_sub_counts.len() < 16_384 {
                for s in 0..rlen {
                    let c0 = simp_run[s];
                    if lexicon.is_high_freq_stop_char(c0) {
                        continue;
                    }
                    let max_l = (rlen - s).min(3);
                    for len in 2..=max_l {
                        let last_simp = simp_run[s + len - 1];
                        if lexicon.is_high_freq_stop_char(last_simp) {
                            continue;
                        }
                        if covered_by_dict[s..s + len].iter().all(|&c| c) {
                            continue;
                        }
                        let sub_simp: String = simp_run[s..s + len].iter().collect();
                        if lexicon.contains_zh_word(&sub_simp) {
                            continue;
                        }
                        let surface: String = if has_trad {
                            orig_run[s..s + len].iter().collect()
                        } else {
                            sub_simp
                        };
                        if let Some(cnt) = counts.oov_sub_counts.get_mut(&surface) {
                            *cnt += 1;
                        } else if counts.oov_sub_counts.len() < 16_384 {
                            counts.oov_sub_counts.insert(surface, 1);
                        }
                    }
                }
            }

            // Extract uncovered OOV proper-noun / term islands (2..=4 non-stopword chars not covered
            // by any >=2-char dictionary word in this sentence, e.g. `萧炎修炼了焚诀这部功法` -> `萧炎`, `焚诀`)
            // so single-occurrence OOV context terms become first-class dynamic Lattice edges!
            if rlen >= 2 && counts.oov_run_counts.len() < 1024 {
                let mut u = 0usize;
                while u < rlen {
                    if covered_by_dict[u] || lexicon.is_high_freq_stop_char(simp_run[u]) {
                        u += 1;
                        continue;
                    }
                    let u_start = u;
                    while u < rlen
                        && !covered_by_dict[u]
                        && !lexicon.is_high_freq_stop_char(simp_run[u])
                    {
                        u += 1;
                    }
                    let u_len = u - u_start;
                    if (2..=6).contains(&u_len) {
                        let island: String = orig_run[u_start..u].iter().collect();
                        *counts.oov_run_counts.entry(island).or_insert(0) += 1;
                    }
                }
            }

            prev2_tok = prev1_tok.take();
            prev1_tok = Some(DocTok::Cjk {
                orig: orig_run_str,
                simp: simp_run_str,
                end: i,
            });
        } else if ch.is_ascii_alphabetic() {
            flush_spaced_single_cjk(
                &mut spaced_single_cjk,
                &mut counts.spaced_zh_counts,
                lexicon,
            );
            let run_start = i;
            while i < n && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let raw: String = chars[run_start..i].iter().collect();
            record_en_token(&raw, &mut counts.en_counts);
            for sub in split_camel_case(&raw) {
                if sub.len() >= 2 && sub.len() < raw.len() {
                    record_en_token(&sub, &mut counts.en_counts);
                }
            }

            if let Some(DocTok::En { raw: p1, end: e1 }) = &prev1_tok {
                if run_start == *e1 + 1 && is_context_space(chars[*e1]) {
                    let compact2 =
                        format!("{}{}", p1.to_ascii_lowercase(), raw.to_ascii_lowercase());
                    let is_title2 = is_title_en_word(p1) && is_title_en_word(&raw);
                    if (4..=28).contains(&compact2.len())
                        && (is_title2 || (!is_en_stopword(p1) && !is_en_stopword(&raw)))
                        && counts.en_phrase_counts.len() < 4096
                    {
                        let surf2 = format!("{} {}", p1, raw);
                        counts
                            .en_phrase_counts
                            .entry(surf2)
                            .and_modify(|e| {
                                e.1 += 1;
                                e.2 |= is_title2;
                            })
                            .or_insert((compact2, 1, is_title2));
                    }
                    if let Some(DocTok::En { raw: p2, end: e2 }) = &prev2_tok {
                        let p1_start = *e1 - p1.len();
                        if p1_start == *e2 + 1 && is_context_space(chars[*e2]) {
                            let is_title3 = is_title_en_word(p2) && is_title2;
                            let compact3 = format!(
                                "{}{}{}",
                                p2.to_ascii_lowercase(),
                                p1.to_ascii_lowercase(),
                                raw.to_ascii_lowercase()
                            );
                            if is_title3
                                && (6..=28).contains(&compact3.len())
                                && counts.en_phrase_counts.len() < 4096
                            {
                                let surf3 = format!("{} {} {}", p2, p1, raw);
                                counts
                                    .en_phrase_counts
                                    .entry(surf3)
                                    .and_modify(|e| {
                                        e.1 += 1;
                                        e.2 = true;
                                    })
                                    .or_insert((compact3, 1, true));
                            }
                        }
                    }
                }
            } else if let (
                Some(DocTok::En { raw: p2, end: e2 }),
                Some(DocTok::Num {
                    raw: p1_num,
                    end: e1,
                }),
            ) = (&prev2_tok, &prev1_tok)
            {
                let num_start = *e1 - p1_num.len();
                if run_start == *e1 + 1
                    && is_context_space(chars[*e1])
                    && num_start == *e2 + 1
                    && is_context_space(chars[*e2])
                    && p1_num.len() <= 4
                    && p2.len() + p1_num.len() + raw.len() <= 24
                    && counts.mixed_doc_counts.len() < 512
                {
                    let surf = format!("{} {} {}", p2, p1_num, raw);
                    *counts.mixed_doc_counts.entry(surf).or_insert(0) += 1;
                }
            }

            prev2_tok = prev1_tok.take();
            prev1_tok = Some(DocTok::En { raw, end: i });
        } else if ch.is_ascii_digit() {
            flush_spaced_single_cjk(
                &mut spaced_single_cjk,
                &mut counts.spaced_zh_counts,
                lexicon,
            );
            let run_start = i;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            let len = i - run_start;
            let num_str: String = chars[run_start..i].iter().collect();
            if (2..=16).contains(&len) {
                *counts.num_counts.entry(num_str.clone()).or_insert(0) += 1;
            }
            if let Some(DocTok::En { raw: p_en, end: e1 }) = &prev1_tok {
                if run_start == *e1 + 1
                    && is_context_space(chars[*e1])
                    && (2..=16).contains(&p_en.len())
                    && (1..=4).contains(&len)
                    && is_title_en_word(p_en)
                    && counts.mixed_doc_counts.len() < 512
                {
                    let surf = format!("{} {}", p_en, num_str);
                    *counts.mixed_doc_counts.entry(surf).or_insert(0) += 1;
                }
            }
            prev2_tok = prev1_tok.take();
            prev1_tok = Some(DocTok::Num {
                raw: num_str,
                end: i,
            });
        } else {
            if !is_context_space(ch) {
                flush_spaced_single_cjk(
                    &mut spaced_single_cjk,
                    &mut counts.spaced_zh_counts,
                    lexicon,
                );
                prev2_tok = None;
                prev1_tok = None;
            }
            i += 1;
        }
    }
    flush_spaced_single_cjk(
        &mut spaced_single_cjk,
        &mut counts.spaced_zh_counts,
        lexicon,
    );

    counts
}

/// Grammatical particles that should not form the boundary of an extracted OOV subword
/// (e.g. skip `的罗` / `钰了`, while allowing name/nickname chars like `钰子` from `钰子一`).
#[inline]
fn is_oov_boundary_particle(c: char) -> bool {
    matches!(
        c,
        '的' | '地'
            | '得'
            | '了'
            | '着'
            | '过'
            | '吗'
            | '呢'
            | '吧'
            | '啊'
            | '呀'
            | '哦'
            | '嘛'
            | '是'
            | '在'
            | '不'
            | '和'
            | '与'
            | '把'
            | '被'
            | '给'
            | '对'
            | '从'
            | '到'
            | '都'
            | '也'
            | '就'
            | '才'
            | '很'
            | '太'
            | '更'
            | '最'
            | '而'
            | '但'
            | '却'
            | '或'
            | '若'
            | '如'
            | '以'
            | '为'
            | '之'
            | '于'
    )
}
