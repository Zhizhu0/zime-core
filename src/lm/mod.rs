mod mmap_tables;

use self::mmap_tables::MmapTables;
use crate::lexicon::MmapLexicon;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Fast non-cryptographic FxHash for integer n-gram keys (3x-5x faster than SipHash).
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.hash;
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        const K: u64 = 0x517cc1b727220a95;
        self.hash = (self.hash.rotate_left(5) ^ (i as u64)).wrapping_mul(K);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(K);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

pub const BOS: &str = "<s>";
pub const EOS: &str = "</s>";
pub const CLASS_NUM: &str = "<NUM>";
pub const CLASS_ENG: &str = "<ENG>";
pub const CLASS_SYM: &str = "<SYM>";
pub const UNK: &str = "<UNK>";

pub const NO_ID: u32 = u32::MAX;

/// High-performance u32-interned Word/Char 3-gram Language Model.
/// Supports instant zero-copy / zero-heap `mmap` loading (`ZIME3G03` CSR + vocab hash format),
/// backward-compatible `ZIME3G02`/`ZIME3G01` loading, and lightweight runtime corpus fallback.
///
/// Offline large-scale model training & format conversion live in `zime-packs/scripts/ngram_trainer`.
#[derive(Debug, Clone)]
pub struct TrigramLM {
    /// Dynamic / legacy vocabulary tables (empty in `ZIME3G03` mmap mode -> 0 heap bytes!)
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    /// Number of vocab IDs served directly from `mmap_tables` (0 for V1/V2/in-memory)
    mmap_vocab_len: usize,
    /// Zero-copy mmap backend when loaded from `ZIME3G03` or `ZIME3G02`
    mmap_tables: Option<MmapTables>,
    /// Dynamic in-memory tables (used for lightweight text fallback / `add_sentence` / legacy V1 files)
    unigram: Vec<f64>,
    dyn_unigram: FxHashMap<u32, f64>,
    bigram: FxHashMap<(u32, u32), u32>,
    bigram_denom: FxHashMap<u32, f64>,
    trigram: FxHashMap<(u32, u32, u32), u32>,
    trigram_denom: FxHashMap<(u32, u32), f64>,
    /// Zero-heap lexicon prior backed directly by `MmapLexicon` (avoids 30 MB duplicate HashMap!)
    mmap_lex_prior: Option<Arc<MmapLexicon>>,
    /// Fallback in-memory lexicon prior for small test lexicons
    lex_unigram_prob: HashMap<String, f64>,
    has_large_lexicon_prior: bool,
    has_large_corpus: bool,
    total_tokens: f64,
    bos_id: u32,
    eos_id: u32,
    class_num_id: u32,
    class_eng_id: u32,
    class_sym_id: u32,
    unk_id: u32,
    backoff_alpha: f64,
    dirichlet_mu2: f64,
    dirichlet_mu3: f64,
}

impl Default for TrigramLM {
    fn default() -> Self {
        Self::new()
    }
}

impl TrigramLM {
    pub fn new() -> Self {
        let mut lm = Self {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            mmap_vocab_len: 0,
            mmap_tables: None,
            unigram: Vec::new(),
            dyn_unigram: FxHashMap::default(),
            bigram: FxHashMap::default(),
            bigram_denom: FxHashMap::default(),
            trigram: FxHashMap::default(),
            trigram_denom: FxHashMap::default(),
            mmap_lex_prior: None,
            lex_unigram_prob: HashMap::new(),
            has_large_lexicon_prior: false,
            has_large_corpus: false,
            total_tokens: 0.0,
            bos_id: 0,
            eos_id: 0,
            class_num_id: 0,
            class_eng_id: 0,
            class_sym_id: 0,
            unk_id: 0,
            backoff_alpha: 0.4,
            dirichlet_mu2: 2.0,
            dirichlet_mu3: 1.5,
        };
        lm.bos_id = lm.intern(BOS);
        lm.eos_id = lm.intern(EOS);
        lm.class_num_id = lm.intern(CLASS_NUM);
        lm.class_eng_id = lm.intern(CLASS_ENG);
        lm.class_sym_id = lm.intern(CLASS_SYM);
        lm.unk_id = lm.intern(UNK);
        lm
    }

    pub fn is_mmap(&self) -> bool {
        self.mmap_tables.is_some()
    }

    pub fn is_zero_heap_vocab(&self) -> bool {
        self.mmap_tables
            .as_ref()
            .map(|m| m.has_mmap_vocab)
            .unwrap_or(false)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.mmap_vocab_len + self.id_to_token.len()
    }

    #[inline]
    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    #[inline]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    #[inline]
    pub fn class_num_id(&self) -> u32 {
        self.class_num_id
    }

    #[inline]
    pub fn class_eng_id(&self) -> u32 {
        self.class_eng_id
    }

    #[inline]
    pub fn class_sym_id(&self) -> u32 {
        self.class_sym_id
    }

    #[inline]
    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn intern(&mut self, tok: &str) -> u32 {
        let existing = self.get_id(tok);
        if existing != NO_ID {
            return existing;
        }
        let id = (self.mmap_vocab_len + self.id_to_token.len()) as u32;
        self.id_to_token.push(tok.to_string());
        self.token_to_id.insert(tok.to_string(), id);
        if self.mmap_tables.is_none() {
            self.unigram.push(0.0);
        }
        id
    }

    #[inline]
    pub fn get_id(&self, tok: &str) -> u32 {
        if let Some(mt) = &self.mmap_tables {
            if mt.has_mmap_vocab {
                let id = mt.lookup_token_id(tok);
                if id != NO_ID {
                    return id;
                }
                if self.token_to_id.is_empty() {
                    return NO_ID;
                }
            }
        }
        self.token_to_id.get(tok).copied().unwrap_or(NO_ID)
    }

    #[inline]
    pub fn unigram_count_id(&self, id: u32) -> f64 {
        if id == NO_ID {
            0.0
        } else {
            self.get_unigram_count(id)
        }
    }

    #[inline]
    fn get_unigram_count(&self, id: u32) -> f64 {
        if let Some(mt) = &self.mmap_tables {
            let base = mt.unigram_count(id);
            if self.dyn_unigram.is_empty() {
                base
            } else {
                base + self.dyn_unigram.get(&id).copied().unwrap_or(0.0)
            }
        } else {
            self.unigram.get(id as usize).copied().unwrap_or(0.0)
        }
    }

    #[inline]
    pub fn has_token(&self, tok: &str) -> bool {
        let id = self.get_id(tok);
        if id != NO_ID {
            self.get_unigram_count(id) > 0.0
        } else {
            false
        }
    }

    pub fn stats(&self) -> (usize, usize, usize) {
        if let Some(mt) = &self.mmap_tables {
            (
                mt.active_unigram_count() + self.dyn_unigram.len(),
                mt.bigram_len + self.bigram.len(),
                mt.trigram_len + self.trigram.len(),
            )
        } else {
            let active_uni = self.unigram.iter().filter(|&&c| c > 0.0).count();
            (active_uni, self.bigram.len(), self.trigram.len())
        }
    }

    pub fn total_tokens(&self) -> f64 {
        self.total_tokens
    }

    pub fn from_corpus_str(corpus: &str) -> Self {
        let mut lm = Self::new();
        lm.train_from_corpus(corpus);
        lm
    }

    pub fn train_from_corpus(&mut self, corpus: &str) {
        for line in corpus.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if !tokens.is_empty() {
                self.add_sentence(&tokens);
            }
        }
        self.refresh_scale_flags();
    }

    pub fn add_sentence(&mut self, tokens: &[&str]) {
        if tokens.is_empty() {
            return;
        }
        let mut seq: Vec<u32> = Vec::with_capacity(tokens.len() + 3);
        seq.push(self.bos_id);
        seq.push(self.bos_id);
        for &tok in tokens {
            let id = self.intern(tok);
            seq.push(id);
        }
        seq.push(self.eos_id);

        let is_mmap = self.mmap_tables.is_some();
        if !is_mmap && self.unigram.len() < self.id_to_token.len() {
            self.unigram.resize(self.id_to_token.len(), 0.0);
        }

        for i in 2..seq.len() {
            let w0 = seq[i - 2];
            let w1 = seq[i - 1];
            let w2 = seq[i];

            if is_mmap {
                *self.dyn_unigram.entry(w2).or_insert(0.0) += 1.0;
            } else {
                self.unigram[w2 as usize] += 1.0;
            }
            self.total_tokens += 1.0;

            *self.bigram.entry((w1, w2)).or_insert(0) += 1;
            *self.bigram_denom.entry(w1).or_insert(0.0) += 1.0;

            *self.trigram.entry((w0, w1, w2)).or_insert(0) += 1;
            *self.trigram_denom.entry((w0, w1)).or_insert(0.0) += 1.0;
        }
    }

    fn refresh_scale_flags(&mut self) {
        self.has_large_corpus = self.total_tokens >= 100_000.0;
    }

    /// Attach a zero-heap `MmapLexicon` prior directly (0 bytes copied!).
    pub fn attach_mmap_lexicon_priors(&mut self, mmap_lex: Arc<MmapLexicon>) {
        self.has_large_lexicon_prior = mmap_lex.is_large_corpus_freq();
        self.mmap_lex_prior = Some(mmap_lex);
        self.lex_unigram_prob.clear();
        self.lex_unigram_prob.shrink_to_fit();
    }

    pub fn attach_lexicon_priors(&mut self, zh_freqs: &HashMap<String, u64>) {
        self.mmap_lex_prior = None;
        self.has_large_lexicon_prior = zh_freqs.len() > 20_000;
        let power = if self.has_large_lexicon_prior {
            0.85
        } else {
            1.0
        };

        let mut sum = 0.0_f64;
        for &freq in zh_freqs.values() {
            sum += (freq.max(1) as f64).powf(power);
        }
        let denom = sum.max(1.0);

        self.lex_unigram_prob.clear();
        self.lex_unigram_prob.reserve(zh_freqs.len());
        for (word, &freq) in zh_freqs {
            let p = ((freq.max(1) as f64).powf(power) / denom).clamp(1e-8, 0.05);
            self.lex_unigram_prob.insert(word.clone(), p);
        }
    }

    #[inline]
    pub fn unigram_prob_id(&self, id: u32, fallback_word: &str) -> f64 {
        let vocab_size = (self.vocab_size() as f64).max(100.0);
        let (corpus_c, corpus_p) = if id != NO_ID {
            let c = self.get_unigram_count(id);
            if c > 0.0 {
                (c, Some((c + 0.1) / (self.total_tokens + 0.1 * vocab_size)))
            } else {
                (0.0, None)
            }
        } else {
            (0.0, None)
        };

        // Fast-path for high-confidence corpus words (zero lexicon hash lookup in hot loop).
        // For low-count corpus words (`0 < c < 500`), fall through to blend with the Rime Ice
        // modern lexicon prior via Bayesian shrinkage so modern everyday words (`实测`, `续航`,
        // `微调` etc.) aren't crushed by small-sample corpus bias or `c=1` vs `c=0` cliffs.
        if let Some(cp) = corpus_p {
            if self.has_large_corpus && corpus_c >= 500.0 {
                return cp.max(1e-9);
            }
        }

        let lex_p = if !fallback_word.is_empty() {
            if let Some(mlex) = &self.mmap_lex_prior {
                mlex.zh_word_prior_prob(fallback_word)
            } else if !self.lex_unigram_prob.is_empty() {
                self.lex_unigram_prob.get(fallback_word).copied()
            } else {
                None
            }
        } else {
            None
        };

        match (corpus_p, lex_p) {
            (Some(cp), Some(lp)) => {
                if self.has_large_corpus {
                    let w = corpus_c / (corpus_c + 150.0);
                    let char_cnt = fallback_word.chars().count();
                    let lex_scaled = if char_cnt >= 2 {
                        (lp * 0.8).clamp(1e-9, 0.01)
                    } else {
                        (lp * 0.4).clamp(1e-9, 0.01)
                    };
                    (w * cp + (1.0 - w) * lex_scaled).max(1e-9)
                } else if self.has_large_lexicon_prior {
                    (0.65 * cp + 0.35 * lp).max(1e-8)
                } else {
                    (0.75 * cp + 0.25 * lp).max(1e-8)
                }
            }
            (Some(cp), None) => cp.max(1e-9),
            (None, Some(lp)) => {
                if self.has_large_corpus {
                    let char_cnt = fallback_word.chars().count();
                    let mult = if char_cnt >= 2 { 0.8 } else { 0.4 };
                    // Multi-char words explicitly present in base extension/Tencent dicts often carry
                    // a flat placeholder weight (e.g. `100`); keep their prior above `2e-7` so they
                    // aren't crushed 30x worse than unknown OOV tokens while avoiding noisy 3-char inflation.
                    let floor = if char_cnt >= 2 { 2e-7 } else { 1e-9 };
                    (lp * mult).clamp(floor, 0.01)
                } else if self.has_large_lexicon_prior {
                    let char_cnt = fallback_word.chars().count();
                    let mult = if char_cnt >= 2 { 2.5 } else { 0.85 };
                    (lp * mult).clamp(1e-8, 0.05)
                } else {
                    (0.35 * lp).max(1e-8)
                }
            }
            (None, None) => {
                if id == self.class_sym_id {
                    1e-4
                } else if id == self.unk_id {
                    1e-7
                } else {
                    1e-6
                }
            }
        }
    }

    #[inline]
    fn lookup_bigram(&self, prev1: u32, id: u32) -> Option<(f64, f64)> {
        if let Some(mt) = &self.mmap_tables {
            if let Some(c2_u32) = mt.bigram_count(prev1, id) {
                let c2 = c2_u32 as f64;
                let denom = mt.bigram_denom(prev1).unwrap_or(c2).max(c2);
                return Some((c2, denom));
            }
        }
        if !self.bigram.is_empty() {
            if let Some(&c2_u32) = self.bigram.get(&(prev1, id)) {
                let c2 = c2_u32 as f64;
                let denom = self
                    .bigram_denom
                    .get(&prev1)
                    .copied()
                    .unwrap_or(c2)
                    .max(c2);
                return Some((c2, denom));
            }
        }
        None
    }

    #[inline]
    fn lookup_trigram(&self, prev2: u32, prev1: u32, id: u32) -> Option<(f64, f64)> {
        if let Some(mt) = &self.mmap_tables {
            if let Some(c3_u32) = mt.trigram_count(prev2, prev1, id) {
                let c3 = c3_u32 as f64;
                let denom = mt.trigram_denom(prev2, prev1).unwrap_or(c3).max(c3);
                return Some((c3, denom));
            }
        }
        if !self.trigram.is_empty() {
            if let Some(&c3_u32) = self.trigram.get(&(prev2, prev1, id)) {
                let c3 = c3_u32 as f64;
                let denom = self
                    .trigram_denom
                    .get(&(prev2, prev1))
                    .copied()
                    .unwrap_or(c3)
                    .max(c3);
                return Some((c3, denom));
            }
        }
        None
    }

    #[inline]
    fn bigram_prob_with_uni(&self, id: u32, p1: f64, prev1: u32) -> f64 {
        if id != NO_ID && prev1 != NO_ID {
            if let Some((c2, denom)) = self.lookup_bigram(prev1, id) {
                return (c2 + self.dirichlet_mu2 * p1) / (denom + self.dirichlet_mu2);
            }
        }
        self.backoff_alpha * p1
    }

    /// Ultra-fast beam-search path using a precomputed unigram probability `p1` (zero String hashing).
    #[inline]
    pub fn log_prob_id_with_uni(&self, id: u32, p1: f64, prev2: u32, prev1: u32) -> f64 {
        let p2 = self.bigram_prob_with_uni(id, p1, prev1);
        let p3 = if id != NO_ID && prev1 != NO_ID && prev2 != NO_ID {
            if let Some((c3, denom)) = self.lookup_trigram(prev2, prev1, id) {
                (c3 + self.dirichlet_mu3 * p2) / (denom + self.dirichlet_mu3)
            } else {
                self.backoff_alpha * p2
            }
        } else {
            self.backoff_alpha * p2
        };
        let p_final = if prev2 == self.bos_id
            && prev1 == self.bos_id
            && id != self.eos_id
            && id != self.bos_id
        {
            0.55 * p3 + 0.45 * p1
        } else {
            p3
        };
        p_final.max(1e-12).ln()
    }

    /// Zero-allocation fast path used by the beam search decoder
    #[inline]
    pub fn log_prob_id(&self, id: u32, fallback_word: &str, prev2: u32, prev1: u32) -> f64 {
        let p1 = self.unigram_prob_id(id, fallback_word);
        self.log_prob_id_with_uni(id, p1, prev2, prev1)
    }

    /// Convenience string-based API
    pub fn log_prob(&self, w: &str, prev2: &str, prev1: &str) -> f64 {
        let id = self.get_id(w);
        let p2 = self.get_id(prev2);
        let p1 = self.get_id(prev1);
        self.log_prob_id(id, w, p2, p1)
    }
}
