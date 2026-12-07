mod ingest;
mod text;

use crate::config::ChannelKind;
use crate::lexicon::{Lexicon, SyllableTrie};
use crate::lm::{FxHashMap, TrigramLM};
use crate::t2s;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub(crate) use self::text::{
    compile_mixed_phrase, normalize_ascii_key, upsert_surface_variant,
};
pub use self::text::{
    is_cjk_char, is_code_compound_char, is_code_connector, is_context_space, segment_context_words,
};

use self::text::{norm_ngram_char, punct_counterpart};

/// Configuration for Phase-2 Context-Aware Decoding (left/right surrounding text,
/// explicit frontend hotwords, and ultra-long document/page context indexing).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextConfig {
    pub enabled: bool,
    /// Maximum number of characters taken from the tail of `left_context`.
    pub left_window_chars: usize,
    /// Maximum number of characters taken from the head of `right_context`.
    pub right_window_chars: usize,
    /// Whether to score the right boundary against `right_context` when cursor is mid-sentence.
    pub use_right_context: bool,
    /// Boost applied to explicit frontend hotwords (`page_hotwords`).
    pub hotword_boost: f64,
    /// Base boost applied to Chinese dictionary words matched in long page/article text.
    pub doc_word_boost: f64,
    /// Base boost applied to English / code identifiers matched in long page/article text.
    pub doc_en_boost: f64,
    /// Base boost applied to numeric tokens matched in long page/article text.
    pub doc_num_boost: f64,
    /// Continuity boost applied to non-stopword Chinese char bigrams from page/article text
    /// (helps OOV proper nouns & brand-new terms like `叶文洁` / `罗辑` / `流式解码`).
    pub doc_bigram_boost: f64,
    /// Maximum distinct terms retained per category when indexing ultra-long documents.
    pub max_doc_terms: usize,
    /// Hard cap on total context boost added to a single lattice edge.
    pub max_boost_per_edge: f64,
    /// When true, a pure-English candidate promoted solely by screen/document context
    /// is demoted from Rank #1 to Rank #2 whenever a valid non-typo Chinese full candidate exists.
    #[serde(default = "default_true_ctx")]
    pub demote_ctx_en_from_first: bool,
}

fn default_true_ctx() -> bool {
    true
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            left_window_chars: 32,
            right_window_chars: 16,
            use_right_context: true,
            hotword_boost: 7.5,
            doc_word_boost: 4.5,
            doc_en_boost: 5.0,
            doc_num_boost: 3.2,
            doc_bigram_boost: 2.2,
            max_doc_terms: 8192,
            max_boost_per_edge: 12.0,
            demote_ctx_en_from_first: true,
        }
    }
}

/// Right-side boundary targets extracted from `right_context` (used at `pos == n` instead of `<EOS>`
/// when editing the middle of an existing sentence).
#[derive(Debug, Clone, Default)]
pub struct RightContextTargets {
    /// Up to 2 following word tokens `(lm_id, unigram_prob)`
    pub words: Vec<(u32, f64)>,
    /// Up to 2 following char tokens `(char_lm_id, unigram_prob)`
    pub chars: Vec<(u32, f64)>,
    /// First raw character of `right_context` (for page char-bigram continuity)
    pub first_char: Option<char>,
}

impl RightContextTargets {
    pub fn is_empty(&self) -> bool {
        self.words.is_empty() && self.chars.is_empty()
    }

    pub fn from_right_context(
        right_context: &str,
        max_chars: usize,
        lexicon: &Lexicon,
        lm: &TrigramLM,
        char_lm: Option<&TrigramLM>,
    ) -> Self {
        let trimmed = right_context.trim_start();
        if trimmed.is_empty() || max_chars == 0 {
            return Self::default();
        }
        let raw_head: String = trimmed.chars().take(max_chars).collect();
        let head = t2s::to_simplified(&raw_head);
        let segs = segment_context_words(&head, lexicon, lm);

        let mut words = Vec::with_capacity(2);
        for tok in segs.iter().take(2) {
            let id = lm.get_id(tok);
            let p1 = lm.unigram_prob_id(id, tok);
            words.push((id, p1));
        }

        let mut chars = Vec::with_capacity(2);
        let mut first_char = None;
        if let Some(clm) = char_lm {
            let mut buf = [0u8; 4];
            for ch in head.chars().filter(|c| !c.is_whitespace()).take(2) {
                if first_char.is_none() {
                    first_char = Some(ch);
                }
                let s = ch.encode_utf8(&mut buf);
                let cid = clm.get_id(s);
                let p1 = clm.unigram_prob_id(cid, "");
                chars.push((cid, p1));
            }
        } else {
            first_char = head.chars().find(|c| !c.is_whitespace());
        }

        Self {
            words,
            chars,
            first_char,
        }
    }
}

/// Single matching atom inside a space-preserving mixed context phrase
/// (e.g. `"Gemini 4 Neon"`, `"Rust 引擎"`, `"學習交流 2 群"`, `"46.1万"`, `"Qwen 3.5"`).
#[derive(Debug, Clone)]
pub enum MixedAtom {
    /// Lowercase ASCII letters matched literally in the keystroke stream
    AsciiAlpha(String),
    /// Single ASCII digit ('0'..='9'), matched as literal digit or via `config.number_map`
    Digit(char),
    /// Optional inline punctuation/connector (e.g. `.` in `46.1万` or `Qwen 3.5`), matched literally OR skipped
    OptSymbol(char),
    /// Single Chinese character's candidate pinyin syllable IDs (matched via active Shuangpin/Quanpin)
    ZhChar([u16; 3], u8),
}

/// Space-preserving mixed-script / alphanumeric context phrase extracted from page text or hotwords.
#[derive(Debug, Clone)]
pub struct MixedPhrase {
    /// Exact original surface text preserving spaces, Traditional characters, and casing
    pub surface: String,
    /// Whether this phrase contains any CJK characters
    pub has_cjk: bool,
    /// Simplified/compact text for LM token & char-LM scoring
    pub lm_text: String,
    /// Ordered sequence of atoms matched against the raw keystroke stream
    pub atoms: Vec<MixedAtom>,
    /// Context boost score
    pub boost: f64,
}

/// Pre-indexed page / article / hotword context for O(1) per-keystroke lookup.
/// Includes a temporary page-level character 2-gram / 3-gram model covering ALL elements
/// (Chinese, English, digits, AND punctuation/symbols like `负债9000亿美元！`, `src/context.rs`)
/// so exact screen sequences receive high-precision contextual boosting without global noise.
#[derive(Debug, Clone, Default)]
pub struct ContextIndex {
    /// Chinese words & explicit Chinese hotwords -> boost score
    pub zh_boost: HashMap<String, f64>,
    /// Space-stripped lowercase English/alphanumeric keys -> `(surface, boost)` variants
    /// preserving distinct casings seen on the page (e.g. both `"Win"` and `"win"`), sorted by descending boost.
    pub en_boost: HashMap<String, Vec<(String, f64)>>,
    /// Exact lowercase code/path/symbol tokens -> `(original surface, boost)` variants
    /// e.g. `"src/context.rs"`, `"zime-core"`, `"user_profile.json"`, `"c++"`, `"std::io"`
    pub literal_tokens: HashMap<String, Vec<(String, f64)>>,
    pub max_literal_len: usize,
    /// Numeric tokens (e.g. "2026", "8080") -> boost score
    pub num_boost: HashMap<String, f64>,
    /// Non-stopword Chinese char bigrams extracted from page/article -> continuity boost
    pub doc_char_bigrams: FxHashMap<(char, char), f64>,
    /// Temporary page-level character 2-gram counts (all scripts + symbols/punctuation!)
    pub page_char_bigrams: FxHashMap<(char, char), u32>,
    /// Temporary page-level character 3-gram counts (all scripts + symbols/punctuation!)
    /// e.g. `('美','元','！')`, `('r','c','/')`, `('x','t','.')`, `('打','开','g')`
    pub page_char_trigrams: FxHashMap<(char, char, char), u32>,
    /// Rare/specific Chinese characters appearing in hotwords or repeated in page text
    /// (ensures OOV name characters like `辑` in `罗辑` are never truncated from the Lattice)
    pub protected_chars: HashSet<char>,
    /// Data-driven high-frequency CJK characters copied from `Lexicon` (for stop-char gating
    /// in `page_char_ngram_boost` without hardcoded character lists).
    pub stop_chars: HashSet<char>,
    /// Dynamic SyllableTrie for Chinese hotwords & OOV/Traditional/spaced page phrases
    /// so OOV names & multi-char phrases become first-class multi-char Lattice edges.
    pub zh_trie: SyllableTrie,
    /// Dynamic Jianpin index for explicit Chinese hotwords (e.g. `zjw` -> `朱佳偉` / `朱 佳 偉`).
    pub zh_jianpin: HashMap<String, Vec<String>>,
    pub max_zh_jianpin_len: usize,
    /// Raw `(syl_ids, phrase, add_jianpin)` list kept for fast exact merging in `merged_with`.
    pub dynamic_zh_entries: Vec<(Vec<u16>, String, bool)>,
    /// Space-preserving mixed-script / alphanumeric phrases (e.g. `"Gemini 4 Neon"`, `"Rust 引擎"`, `"46.1万"`)
    pub mixed_phrases: Vec<MixedPhrase>,
    pub max_en_len: usize,
    pub source_chars: usize,
    pub hotword_count: usize,
}

impl ContextIndex {
    pub fn is_empty(&self) -> bool {
        self.zh_boost.is_empty()
            && self.en_boost.is_empty()
            && self.literal_tokens.is_empty()
            && self.num_boost.is_empty()
            && self.doc_char_bigrams.is_empty()
            && self.page_char_trigrams.is_empty()
            && self.page_char_bigrams.is_empty()
            && self.zh_trie.is_empty()
            && self.mixed_phrases.is_empty()
    }

    /// `(source_chars, hotword_count, zh_terms, en_terms, num_terms, char_bigrams)`
    pub fn stats(&self) -> (usize, usize, usize, usize, usize, usize) {
        (
            self.source_chars,
            self.hotword_count,
            self.zh_boost.len(),
            self.en_boost.len() + self.literal_tokens.len(),
            self.num_boost.len(),
            self.doc_char_bigrams.len() + self.page_char_trigrams.len(),
        )
    }

    pub fn clear(&mut self) {
        self.zh_boost.clear();
        self.en_boost.clear();
        self.literal_tokens.clear();
        self.max_literal_len = 0;
        self.num_boost.clear();
        self.doc_char_bigrams.clear();
        self.page_char_bigrams.clear();
        self.page_char_trigrams.clear();
        self.protected_chars.clear();
        self.stop_chars.clear();
        self.zh_trie = SyllableTrie::default();
        self.zh_jianpin.clear();
        self.max_zh_jianpin_len = 0;
        self.dynamic_zh_entries.clear();
        self.mixed_phrases.clear();
        self.max_en_len = 0;
        self.source_chars = 0;
        self.hotword_count = 0;
    }

    /// Create an empty `ContextIndex` pre-initialized with stop-characters from `lexicon`
    /// for incremental ingestion.
    pub fn new_for_lexicon(lexicon: &Lexicon) -> Self {
        Self {
            stop_chars: lexicon.high_freq_chars().clone(),
            ..Self::default()
        }
    }

    /// Incrementally ingest only newly discovered page text / hotwords into an existing
    /// `ContextIndex` without re-parsing previously ingested content.
    pub fn ingest_incremental(
        &mut self,
        new_text: &str,
        new_hotwords: &[String],
        lexicon: &Lexicon,
        cfg: &ContextConfig,
    ) {
        self.ingest_incremental_with_emoji(new_text, new_hotwords, lexicon, None, cfg);
    }

    /// Incrementally ingest newly discovered page text / hotwords, optionally resolving
    /// emoji/symbol-mixed phrases (e.g. `斗⬆️`, `big🥚`) via `emoji`.
    pub fn ingest_incremental_with_emoji(
        &mut self,
        new_text: &str,
        new_hotwords: &[String],
        lexicon: &Lexicon,
        emoji: Option<&crate::emoji::EmojiMapper>,
        cfg: &ContextConfig,
    ) {
        if !cfg.enabled {
            return;
        }
        if self.stop_chars.is_empty() {
            self.stop_chars = lexicon.high_freq_chars().clone();
        }
        if !new_text.is_empty() {
            self.ingest_document_with_emoji(new_text, lexicon, emoji, cfg);
        }
        if !new_hotwords.is_empty() {
            self.ingest_hotwords_with_emoji(new_hotwords, lexicon, emoji, cfg);
        }
    }

    /// Build a `ContextIndex` from an optional ultra-long page/article text plus explicit hotwords.
    pub fn build(
        page_text: &str,
        hotwords: &[String],
        lexicon: &Lexicon,
        cfg: &ContextConfig,
    ) -> Self {
        Self::build_with_emoji(page_text, hotwords, lexicon, None, cfg)
    }

    /// Build a `ContextIndex` with optional reverse-emoji resolution for context phrases
    /// containing emojis/symbols (e.g. `斗⬆️` -> `dzuh` / `doushang`, `big🥚` -> `bigdj` / `bigdan`).
    pub fn build_with_emoji(
        page_text: &str,
        hotwords: &[String],
        lexicon: &Lexicon,
        emoji: Option<&crate::emoji::EmojiMapper>,
        cfg: &ContextConfig,
    ) -> Self {
        let mut idx = Self::default();
        if !cfg.enabled {
            return idx;
        }
        idx.stop_chars = lexicon.high_freq_chars().clone();
        if !page_text.is_empty() {
            idx.ingest_document_with_emoji(page_text, lexicon, emoji, cfg);
        }
        if !hotwords.is_empty() {
            idx.ingest_hotwords_with_emoji(hotwords, lexicon, emoji, cfg);
        }
        idx
    }

    /// Strict 3-gram-only page lookup (used for 2-letter English tokens like `Go`/`UI` so they
    /// only receive page-3g credit when matching actual surrounding context like `没打开Go的程序`).
    #[inline]
    pub fn page_char_trigram_only_boost(&self, prev2: char, prev1: char, curr: char) -> f64 {
        if self.page_char_trigrams.is_empty() || prev2 == '\0' || prev1 == '\0' {
            return 0.0;
        }
        let c = norm_ngram_char(curr);
        let p1 = norm_ngram_char(prev1);
        let p2 = norm_ngram_char(prev2);
        let tri_cnt = self
            .page_char_trigrams
            .get(&(p2, p1, c))
            .copied()
            .or_else(|| {
                let sp2 = t2s::to_simplified_char(p2);
                let sp1 = t2s::to_simplified_char(p1);
                let sc = t2s::to_simplified_char(c);
                if sp2 != p2 || sp1 != p1 || sc != c {
                    self.page_char_trigrams.get(&(sp2, sp1, sc)).copied()
                } else {
                    None
                }
            });
        tri_cnt
            .map(|cnt| (2.2 + 0.25 * (cnt as f64).ln()).min(2.8))
            .unwrap_or(0.0)
    }

    /// Query the temporary page-level char 3-gram / 2-gram boost for emitting `curr` after `(prev2, prev1)`.
    /// - For `Symbol` channel: exact 3-gram hit (`('美','元','！')`, `('r','c','/')`, `('x','t','.')`)
    ///   yields `+14.0..+15.5` so screen-matched punctuation (`负债9000亿美元！`, `src;context.rs`) jumps to #1,
    ///   while non-matching symbols get `0.0` (zero global punctuation pollution!).
    /// - For non-Symbol channels: exact 3-gram hit yields `+2.2` (+ TF bonus up to `2.8`) per char,
    ///   2-gram hit yields `+0.75` for non-trivial pairs.
    #[inline]
    pub fn page_char_ngram_boost(
        &self,
        prev2: char,
        prev1: char,
        curr: char,
        is_symbol: bool,
    ) -> f64 {
        if self.page_char_trigrams.is_empty() && self.page_char_bigrams.is_empty() {
            return 0.0;
        }
        let c = norm_ngram_char(curr);
        let p1 = if prev1 != '\0' {
            norm_ngram_char(prev1)
        } else {
            '\0'
        };
        let p2 = if prev2 != '\0' {
            norm_ngram_char(prev2)
        } else {
            '\0'
        };

        if p2 != '\0' && p1 != '\0' {
            let tri_cnt = self
                .page_char_trigrams
                .get(&(p2, p1, c))
                .copied()
                .or_else(|| {
                    let sp2 = t2s::to_simplified_char(p2);
                    let sp1 = t2s::to_simplified_char(p1);
                    let sc = t2s::to_simplified_char(c);
                    if sp2 != p2 || sp1 != p1 || sc != c {
                        self.page_char_trigrams.get(&(sp2, sp1, sc)).copied()
                    } else {
                        None
                    }
                });
            if let Some(cnt) = tri_cnt {
                if is_symbol {
                    return (14.0 + 0.4 * (cnt as f64).ln()).min(15.5);
                } else {
                    return (2.2 + 0.25 * (cnt as f64).ln()).min(2.8);
                }
            }
            // Softer fallback for fullwidth/halfwidth punctuation counterpart (`!` ↔ `！`)
            // so the EXACT punctuation on screen always wins strictly over its counterpart!
            if is_symbol {
                if let Some(alt_c) = punct_counterpart(c) {
                    if self.page_char_trigrams.contains_key(&(p2, p1, alt_c)) {
                        return 5.5;
                    }
                }
            }
        }

        if p1 != '\0' {
            if is_symbol {
                if !self.stop_chars.contains(&p1) {
                    if let Some(&cnt) = self.page_char_bigrams.get(&(p1, c)) {
                        return (1.6 + 0.2 * (cnt as f64).ln()).min(2.4);
                    }
                }
            } else if !self.stop_chars.contains(&p1) && !self.stop_chars.contains(&c) {
                if let Some(&cnt) = self.page_char_bigrams.get(&(p1, c)) {
                    return (0.75 + 0.12 * (cnt as f64).ln()).min(1.1);
                }
            }
        }
        0.0
    }

    /// Overlay another index (e.g. per-call `ContextHint`) on top of `self` without mutating `self`.
    pub fn merged_with(&self, overlay: &ContextIndex) -> ContextIndex {
        if self.is_empty() {
            return overlay.clone();
        }
        if overlay.is_empty() {
            return self.clone();
        }
        let mut out = self.clone();
        for (k, &v) in &overlay.zh_boost {
            out.zh_boost
                .entry(k.clone())
                .and_modify(|e| *e = e.max(v))
                .or_insert(v);
        }
        for (k, variants) in &overlay.en_boost {
            if k.len() > out.max_en_len {
                out.max_en_len = k.len();
            }
            for (surf, v) in variants {
                upsert_surface_variant(&mut out.en_boost, k.clone(), surf.clone(), *v, 4);
            }
        }
        for (k, variants) in &overlay.literal_tokens {
            if k.len() > out.max_literal_len {
                out.max_literal_len = k.len();
            }
            for (surf, v) in variants {
                upsert_surface_variant(&mut out.literal_tokens, k.clone(), surf.clone(), *v, 3);
            }
        }
        for (&pair, &cnt) in &overlay.page_char_bigrams {
            *out.page_char_bigrams.entry(pair).or_insert(0) += cnt;
        }
        for (&tri, &cnt) in &overlay.page_char_trigrams {
            *out.page_char_trigrams.entry(tri).or_insert(0) += cnt;
        }
        for (k, &v) in &overlay.num_boost {
            out.num_boost
                .entry(k.clone())
                .and_modify(|e| *e = e.max(v))
                .or_insert(v);
        }
        for (&pair, &v) in &overlay.doc_char_bigrams {
            out.doc_char_bigrams
                .entry(pair)
                .and_modify(|e| *e = e.max(v))
                .or_insert(v);
        }
        for &ch in &overlay.protected_chars {
            out.protected_chars.insert(ch);
        }
        for &ch in &overlay.stop_chars {
            out.stop_chars.insert(ch);
        }
        for (syls, phrase, add_jp) in &overlay.dynamic_zh_entries {
            out.insert_dynamic_zh_path(syls, phrase, *add_jp);
        }
        for (jp, words) in &overlay.zh_jianpin {
            if jp.len() > out.max_zh_jianpin_len {
                out.max_zh_jianpin_len = jp.len();
            }
            let list = out.zh_jianpin.entry(jp.clone()).or_default();
            for w in words {
                if !list.iter().any(|existing| existing == w) {
                    list.push(w.clone());
                }
            }
            list.sort_by(|a, b| {
                let ba = out.zh_boost.get(a).copied().unwrap_or(0.0);
                let bb = out.zh_boost.get(b).copied().unwrap_or(0.0);
                bb.total_cmp(&ba)
            });
            list.truncate(12);
        }
        for mp in &overlay.mixed_phrases {
            if let Some(existing) = out
                .mixed_phrases
                .iter_mut()
                .find(|p| p.surface == mp.surface)
            {
                if mp.boost > existing.boost {
                    existing.boost = mp.boost;
                }
            } else if out.mixed_phrases.len() < 128 {
                out.mixed_phrases.push(mp.clone());
            }
        }
        out.source_chars += overlay.source_chars;
        out.hotword_count += overlay.hotword_count;
        out
    }

    /// Fast O(1) lookup of direct edge context boost.
    #[inline]
    pub fn edge_boost(&self, text: &str, channel: ChannelKind, max_boost: f64) -> f64 {
        match channel {
            ChannelKind::Shuangpin | ChannelKind::Quanpin => {
                let b = self.zh_boost.get(text).copied().unwrap_or(0.0);
                if b <= 0.0 {
                    return 0.0;
                }
                let char_len = text.chars().filter(|c| !is_context_space(*c)).count();
                let eff_cap =
                    (max_boost + 3.2 * (char_len.saturating_sub(2)) as f64).min(max_boost + 14.0);
                b.min(eff_cap)
            }
            ChannelKind::Jianpin => {
                let b = self.zh_boost.get(text).copied().unwrap_or(0.0);
                if b <= 0.0 {
                    return 0.0;
                }
                let char_len = text.chars().filter(|c| !is_context_space(*c)).count();
                if char_len <= 2 {
                    // 2-key Jianpin collides with every 2-key Shuangpin syllable (`gj` = 干 vs 感觉/工具):
                    // strictly cap context boost so Shuangpin retains priority.
                    (b * 0.28).min(2.0)
                } else {
                    // 3+ char Jianpin (e.g. `zjw` -> `朱佳偉`) is far less ambiguous; keep full boost.
                    let eff_cap = (max_boost + 3.2 * (char_len.saturating_sub(2)) as f64)
                        .min(max_boost + 14.0);
                    b.min(eff_cap)
                }
            }
            ChannelKind::English => {
                let lower_raw = text.to_ascii_lowercase();
                if let Some(variants) = self.literal_tokens.get(&lower_raw) {
                    if let Some((_, b)) = variants.iter().find(|(s, _)| s == text) {
                        let conn_cnt = text.chars().filter(|c| is_code_connector(*c)).count();
                        let cap = max_boost + 5.0 * (conn_cnt.min(3)) as f64;
                        return b.min(cap);
                    }
                }
                let key = normalize_ascii_key(text);
                let space_cnt = text.chars().filter(|c| is_context_space(*c)).count();
                let cap = max_boost + 5.0 * (space_cnt.min(3)) as f64;
                self.en_boost
                    .get(&key)
                    .and_then(|variants| variants.iter().find(|(s, _)| s == text).map(|(_, b)| *b))
                    .unwrap_or(0.0)
                    .min(cap)
            }
            ChannelKind::Number => self
                .num_boost
                .get(text)
                .copied()
                .unwrap_or(0.0)
                .min(max_boost),
            ChannelKind::Symbol | ChannelKind::Raw => 0.0,
        }
    }

    /// Fast O(1) lookup of cross-edge Chinese char-bigram continuity boost from page/article text.
    #[inline]
    pub fn char_bigram_boost(&self, prev_char: char, curr_char: char) -> f64 {
        if prev_char == '\0' || curr_char == '\0' || self.doc_char_bigrams.is_empty() {
            return 0.0;
        }
        let p = t2s::to_simplified_char(prev_char);
        let c = t2s::to_simplified_char(curr_char);
        self.doc_char_bigrams.get(&(p, c)).copied().unwrap_or(0.0)
    }
}
