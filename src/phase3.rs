//! Phase 3 pure-algorithm core:
//! - Zero-I/O 16K single-char-first `ZimeTokenizer` (bit-for-bit aligned with `zime-packs/scripts/build_phase3_vocab.py`)
//! - Top-K candidate deduplication & prefix-delta compression (`<C>`)
//! - Three-way Dynamic Output Head vocabulary union (`V_dyn`)
//! - Layout-aware keystroke & typo noise simulator (`Shuangpin` / `Quanpin` / `Jianpin` / `Mixed`)
//! - Offline training / distillation sample generator calling the real `ZimeEngine`

use crate::engine::{ContextHint, DecodeResources, ZimeEngine};
use crate::pinyin::{id_to_syllable, match_quanpin_ids_at};
use crate::typo::fuzzy_syllable_variants;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Token category determined in O(1) from contiguous vocabulary ID ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TokenKind {
    Special,
    ByteFallback,
    Symbol,
    ZhChar,
    EnSubword,
}

#[derive(Debug, Clone, Deserialize)]
struct VocabRangesJson {
    #[allow(dead_code)]
    special: [u32; 2],
    byte_fallback: [u32; 2],
    symbol: [u32; 2],
    zh_char: [u32; 2],
    en_subword: [u32; 2],
}

#[derive(Debug, Clone, Deserialize)]
struct VocabSpecJson {
    format: String,
    vocab_size: u32,
    ranges: VocabRangesJson,
    special_tokens: HashMap<String, u32>,
    tokens: Vec<String>,
    bpe_merges: Vec<[String; 2]>,
}

/// Zero-I/O, deterministic 16K single-char-first tokenizer for ZIME Phase 3.
#[derive(Debug, Clone)]
pub struct ZimeTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    special_tokens: HashMap<String, u32>,
    special_list: Vec<(String, u32)>,
    multi_by_first: HashMap<char, Vec<(String, u32)>>,
    merge_ranks: HashMap<(String, String), usize>,
    en_lower_to_ids: HashMap<String, Vec<u32>>,
    max_en_token_len: usize,
    byte_start: u32,
    sym_start: u32,
    sym_end: u32,
    zh_end: u32,
    en_end: u32,
    eos_id: u32,
    sep_id: u32,
}

impl ZimeTokenizer {
    /// Parse a `zime_vocab_16k.json` payload directly from an in-memory JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let spec: VocabSpecJson =
            serde_json::from_str(json).map_err(|e| format!("invalid vocab JSON: {}", e))?;
        if spec.format != "zime-vocab-v1" {
            return Err(format!("unsupported vocab format: {}", spec.format));
        }
        if spec.tokens.len() != spec.vocab_size as usize {
            return Err(format!(
                "vocab_size={} != tokens.len()={}",
                spec.vocab_size,
                spec.tokens.len()
            ));
        }

        let mut token_to_id = HashMap::with_capacity(spec.tokens.len());
        for (i, t) in spec.tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        let mut special_list: Vec<(String, u32)> = spec
            .special_tokens
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let sym_start = spec.ranges.symbol[0];
        let sym_end = spec.ranges.symbol[1];
        let mut multi_by_first: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        for id in sym_start..sym_end {
            let tok = &spec.tokens[id as usize];
            if tok.chars().count() > 1 {
                if let Some(first) = tok.chars().next() {
                    multi_by_first
                        .entry(first)
                        .or_default()
                        .push((tok.clone(), id));
                }
            }
        }
        for arr in multi_by_first.values_mut() {
            arr.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        }

        let mut merge_ranks = HashMap::with_capacity(spec.bpe_merges.len());
        for (rank, [a, b]) in spec.bpe_merges.into_iter().enumerate() {
            merge_ranks.insert((a, b), rank);
        }

        let en_start = spec.ranges.en_subword[0];
        let en_end = spec.ranges.en_subword[1];
        let mut en_lower_to_ids: HashMap<String, Vec<u32>> =
            HashMap::with_capacity((en_end.saturating_sub(en_start)) as usize);
        let mut max_en_token_len = 1usize;
        for id in en_start..en_end {
            let tok = &spec.tokens[id as usize];
            if tok.is_ascii() && !tok.is_empty() {
                max_en_token_len = max_en_token_len.max(tok.len());
                en_lower_to_ids
                    .entry(tok.to_ascii_lowercase())
                    .or_default()
                    .push(id);
            }
        }

        let eos_id = *spec
            .special_tokens
            .get("<EOS>")
            .ok_or_else(|| "missing <EOS> special token".to_string())?;
        let sep_id = *spec
            .special_tokens
            .get("<SEP>")
            .ok_or_else(|| "missing <SEP> special token".to_string())?;

        Ok(Self {
            tokens: spec.tokens,
            token_to_id,
            special_tokens: spec.special_tokens,
            special_list,
            multi_by_first,
            merge_ranks,
            en_lower_to_ids,
            max_en_token_len,
            byte_start: spec.ranges.byte_fallback[0],
            sym_start,
            sym_end,
            zh_end: spec.ranges.zh_char[1],
            en_end,
            eos_id,
            sep_id,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    #[inline]
    pub fn sep_id(&self) -> u32 {
        self.sep_id
    }

    #[inline]
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_tokens.get(name).copied()
    }

    #[inline]
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    #[inline]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    #[inline]
    pub fn token_kind(&self, id: u32) -> TokenKind {
        if id < self.byte_start {
            TokenKind::Special
        } else if id < self.sym_start {
            TokenKind::ByteFallback
        } else if id < self.sym_end {
            TokenKind::Symbol
        } else if id < self.zh_end {
            TokenKind::ZhChar
        } else {
            TokenKind::EnSubword
        }
    }

    /// Half-open token ID range `[start, end)` of single CJK character tokens in the vocabulary.
    #[inline]
    pub fn zh_char_id_range(&self) -> (u32, u32) {
        (self.sym_end, self.zh_end)
    }

    /// Output head only allows `<EOS>`, `Symbol`, `ZhChar`, and `EnSubword`.
    /// Input-only `ByteFallback` and other control tokens are strictly forbidden in `V_dyn`.
    #[inline]
    pub fn is_valid_output_token(&self, id: u32) -> bool {
        id == self.eos_id || (id >= self.sym_start && id < self.en_end)
    }

    /// Return all `EnSubword` token IDs whose ASCII lowercase form equals `lower`
    /// (e.g. `"rust"` -> `["rust", "Rust", "RUST"]`).
    #[inline]
    pub fn en_case_variants(&self, lower: &str) -> &[u32] {
        self.en_lower_to_ids
            .get(lower)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn max_en_token_len(&self) -> usize {
        self.max_en_token_len
    }

    fn encode_ascii_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.len() == 1 {
            if let Some(&id) = self.token_to_id.get(seg) {
                out.push(id);
            }
            return;
        }
        let mut syms: Vec<String> = seg.chars().map(|c| c.to_string()).collect();
        while syms.len() > 1 {
            let mut best_rank: Option<usize> = None;
            let mut best_idx: usize = 0;
            for i in 0..syms.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(syms[i].clone(), syms[i + 1].clone()))
                {
                    if best_rank.map_or(true, |r| rank < r) {
                        best_rank = Some(rank);
                        best_idx = i;
                    }
                }
            }
            if best_rank.is_none() {
                break;
            }
            let a = syms[best_idx].clone();
            let b = syms[best_idx + 1].clone();
            let merged = format!("{}{}", a, b);
            let mut next = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = next;
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            }
        }
    }

    /// Encode UTF-8 text into token IDs (100% lossless round-trip via byte-fallback).
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len());
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let n = bytes.len();

        while i < n {
            let rest = &text[i..];
            let ch = match rest.chars().next() {
                Some(c) => c,
                None => break,
            };

            // 1. Special control tokens
            if allow_special && ch == '<' {
                let mut matched = false;
                for (st, sid) in &self.special_list {
                    if rest.starts_with(st.as_str()) {
                        ids.push(*sid);
                        i += st.len();
                        matched = true;
                        break;
                    }
                }
                if matched {
                    continue;
                }
            }

            // 2. Multi-char symbols / emojis (longest prefix match)
            if let Some(cands) = self.multi_by_first.get(&ch) {
                let mut matched = false;
                for (ms, mid) in cands {
                    if rest.starts_with(ms.as_str()) {
                        ids.push(*mid);
                        i += ms.len();
                        matched = true;
                        break;
                    }
                }
                if matched {
                    continue;
                }
            }

            // 3. Contiguous ASCII alphabetic runs -> camelCase split + BPE
            if ch.is_ascii_alphabetic() {
                let mut j = i + 1;
                while j < n && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                let run = &text[i..j];
                for seg in split_ascii_camel(run) {
                    self.encode_ascii_segment(seg, &mut ids);
                }
                i = j;
                continue;
            }

            // 4. Single CJK char or single symbol/digit/punctuation/emoji
            let ch_len = ch.len_utf8();
            let slice = &text[i..i + ch_len];
            if let Some(&tid) = self.token_to_id.get(slice) {
                if tid >= self.sym_start {
                    ids.push(tid);
                    i += ch_len;
                    continue;
                }
            }

            // 5. UTF-8 byte fallback
            for &b in slice.as_bytes() {
                ids.push(self.byte_start + b as u32);
            }
            i += ch_len;
        }

        ids
    }

    /// Decode token IDs back to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        let flush = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &tid in ids {
            if tid < self.byte_start {
                flush(&mut byte_buf, &mut out);
                if !skip_special {
                    if let Some(s) = self.token_str(tid) {
                        out.push_str(s);
                    }
                }
            } else if tid < self.sym_start {
                byte_buf.push((tid - self.byte_start) as u8);
            } else {
                flush(&mut byte_buf, &mut out);
                if let Some(s) = self.token_str(tid) {
                    out.push_str(s);
                }
            }
        }
        flush(&mut byte_buf, &mut out);
        out
    }
}

/// Split an ASCII alphabetic run into camelCase / acronym segments matching Python `ASCII_CAMEL_RE`:
/// `[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|$)`
pub fn split_ascii_camel(run: &str) -> Vec<&str> {
    let b = run.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if b[i].is_ascii_lowercase() {
            let start = i;
            i += 1;
            while i < n && b[i].is_ascii_lowercase() {
                i += 1;
            }
            out.push(&run[start..i]);
        } else if b[i].is_ascii_uppercase() {
            let start = i;
            if i + 1 < n && b[i + 1].is_ascii_lowercase() {
                i += 2;
                while i < n && b[i].is_ascii_lowercase() {
                    i += 1;
                }
                out.push(&run[start..i]);
            } else {
                i += 1;
                while i < n && b[i].is_ascii_uppercase() {
                    if i + 1 < n && b[i + 1].is_ascii_lowercase() {
                        break;
                    }
                    i += 1;
                }
                out.push(&run[start..i]);
            }
        } else {
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Candidate Deduplication & Prefix-Delta Compression (<C>)
// ---------------------------------------------------------------------------

/// Deduplicate candidates (preserving rank order) and compress shared prefixes relative to the
/// previous candidate to eliminate redundant prefix tokens across Top-50 paths.
///
/// Format: items joined by `<SEP>`. If item `i` shares `k >= 2` leading Unicode chars with item
/// `i - 1`, it is encoded as `={k}{suffix}`; otherwise written verbatim (escaping leading `=` as `=0=`).
pub fn compress_candidates(candidates: &[String], max_count: usize) -> String {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut prev_chars: Vec<char> = Vec::new();
    let mut out = String::new();
    let mut emitted = 0usize;

    for cand in candidates {
        if emitted >= max_count {
            break;
        }
        if cand.is_empty() || !seen.insert(cand.as_str()) {
            continue;
        }
        if emitted > 0 {
            out.push_str("<SEP>");
        }
        let cur_chars: Vec<char> = cand.chars().collect();
        let common = prev_chars
            .iter()
            .zip(cur_chars.iter())
            .take_while(|(a, b)| a == b)
            .count();

        if emitted > 0 && common >= 2 {
            out.push('=');
            out.push_str(&common.to_string());
            let suffix: String = cur_chars[common..].iter().collect();
            if suffix.starts_with(|c: char| c.is_ascii_digit()) {
                out.push(':');
            }
            out.push_str(&suffix);
        } else if cand.starts_with('=') {
            out.push_str("=0:");
            out.push_str(cand);
        } else {
            out.push_str(cand);
        }

        prev_chars = cur_chars;
        emitted += 1;
    }
    out
}

/// Lossless inverse of `compress_candidates`.
pub fn decompress_candidates(compressed: &str) -> Vec<String> {
    if compressed.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    let mut prev_chars: Vec<char> = Vec::new();

    for part in compressed.split("<SEP>") {
        let decoded = if let Some(rest) = part.strip_prefix('=') {
            let digits_end = rest
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count();
            let prefix_len: usize = rest[..digits_end].parse().unwrap_or(0);
            let mut tail = &rest[digits_end..];
            if let Some(stripped) = tail.strip_prefix(':') {
                tail = stripped;
            }
            let mut s: String = prev_chars.iter().take(prefix_len).collect();
            s.push_str(tail);
            s
        } else {
            part.to_string()
        };
        prev_chars = decoded.chars().collect();
        out.push(decoded);
    }
    out
}

// ---------------------------------------------------------------------------
// Three-Way Dynamic Output Head Vocabulary Union (V_dyn)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicVocabStats {
    pub total_tokens: usize,
    pub from_candidates: usize,
    pub from_syllables: usize,
    pub from_context: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicVocab {
    pub token_ids: Vec<u32>,
    pub stats: DynamicVocabStats,
}

/// Build the three-way dynamic output vocabulary union `V_dyn` (PHASE3_DESIGN.md Section 4.2):
/// 1. All valid output tokens appearing in Top-K candidates (`candidates`)
/// 2. Top-N single characters from `ZimeEngine`'s lexicon matching the input keystroke syllables
///    (Shuangpin / Quanpin + fuzzy Mandarin pairs + layout neighbor substitutions) plus mapped symbols/digits
/// 3. All valid output tokens appearing in `<PAGE>`, `<L>`, `<R>` context
/// Always includes `<EOS>`, and strictly excludes `ByteFallback` & other control tokens.
pub fn build_dynamic_vocab(
    engine: &ZimeEngine,
    tokenizer: &ZimeTokenizer,
    keys: &str,
    candidates: &[String],
    page_text: &str,
    left_context: &str,
    right_context: &str,
    max_single_chars_per_syllable: usize,
) -> DynamicVocab {
    let mut all_ids: BTreeSet<u32> = BTreeSet::new();
    all_ids.insert(tokenizer.eos_id());

    // Source 1: Tokens from Top-K candidates (+ English case variants so lowercase coarse
    // candidates like "cuda" or "python" also unlock "CUDA"/"Python" in V_dyn)
    let mut cand_set: HashSet<u32> = HashSet::new();
    for c in candidates {
        for tid in tokenizer.encode(c, false) {
            if tokenizer.is_valid_output_token(tid) {
                cand_set.insert(tid);
                all_ids.insert(tid);
                if tokenizer.token_kind(tid) == TokenKind::EnSubword {
                    if let Some(tok_str) = tokenizer.token_str(tid) {
                        let lower = tok_str.to_ascii_lowercase();
                        for &vid in tokenizer.en_case_variants(&lower) {
                            cand_set.insert(vid);
                            all_ids.insert(vid);
                        }
                    }
                }
            }
        }
    }

    // Source 2: Input keystroke syllables (exact + fuzzy + neighbor key) -> Lexicon single-char Top-N
    let mut syl_ids: HashSet<u16> = HashSet::new();
    let lower_chars: Vec<char> = keys.chars().map(|c| c.to_ascii_lowercase()).collect();
    let sp = engine.sp_decoder();
    let layout = engine.keyboard_layout();
    let cfg = engine.config();

    let add_syl_with_fuzzy = |sid: u16, set: &mut HashSet<u16>| {
        set.insert(sid);
        for fid in fuzzy_syllable_variants(sid) {
            set.insert(fid);
        }
    };

    // Collect neighbor keys for each keystroke position
    let neighbors: Vec<Vec<char>> = lower_chars
        .iter()
        .map(|&ch| {
            let mut ns = vec![ch];
            if ch.is_ascii_lowercase() {
                if let Some((x, y)) = layout.key_pos(ch) {
                    for (nc, dist) in layout.nearest_keys(x, y, 1.35, 5) {
                        if nc.is_ascii_lowercase() && dist > 0.0 && !ns.contains(&nc) {
                            ns.push(nc);
                        }
                    }
                }
            }
            ns
        })
        .collect();

    // 2a. Shuangpin pairs (exact + 1-key neighbor substitutions)
    if sp.is_active() && lower_chars.len() >= 2 {
        for i in 0..lower_chars.len() - 1 {
            let a = lower_chars[i];
            let b = lower_chars[i + 1];
            for &sid in sp.decode_pair_ids(a, b) {
                add_syl_with_fuzzy(sid, &mut syl_ids);
            }
            for &na in neighbors[i].iter().skip(1) {
                for &sid in sp.decode_pair_ids(na, b) {
                    syl_ids.insert(sid);
                }
            }
            for &nb in neighbors[i + 1].iter().skip(1) {
                for &sid in sp.decode_pair_ids(a, nb) {
                    syl_ids.insert(sid);
                }
            }
        }
    }

    // 2b. Quanpin syllables (exact + 1-char neighbor substitutions on substrings of len 2..=6)
    for i in 0..lower_chars.len() {
        for (sid, _) in match_quanpin_ids_at(&lower_chars, i) {
            add_syl_with_fuzzy(sid, &mut syl_ids);
        }
        // Single-key neighbor substitution at position i
        let mut buf = lower_chars.clone();
        for &nc in neighbors[i].iter().skip(1) {
            buf[i] = nc;
            let start = i.saturating_sub(5);
            for s in start..=i {
                for (sid, _) in match_quanpin_ids_at(&buf, s) {
                    syl_ids.insert(sid);
                }
            }
        }
    }

    let mut syl_tok_set: HashSet<u32> = HashSet::new();
    let primary = engine.lexicon().primary_trie();
    let cap = max_single_chars_per_syllable.max(1);
    for &sid in &syl_ids {
        if let Some(node) = primary.child_of(0, sid) {
            let cnt = primary.word_count(node).min(cap);
            for idx in 0..cnt {
                let w = primary.word_at(node, idx);
                if let Some(tid) = tokenizer.token_id(w.word) {
                    if tokenizer.is_valid_output_token(tid) {
                        syl_tok_set.insert(tid);
                        all_ids.insert(tid);
                    }
                }
            }
        }
    }

    // Also include mapped symbols/digits/ASCII letters + case-insensitive EnSubword BPE tokens
    // reachable from raw keys (exact substrings + 1-edit adjacent transpositions for typo slips)
    let max_en_len = tokenizer.max_en_token_len().min(20);
    let mut run_start: Option<usize> = None;
    for idx in 0..=lower_chars.len() {
        let is_alpha = idx < lower_chars.len() && lower_chars[idx].is_ascii_lowercase();
        if is_alpha {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(rs) = run_start.take() {
            let run: String = lower_chars[rs..idx].iter().collect();
            let n = run.len();
            for start in 0..n {
                let end_lim = (start + max_en_len).min(n);
                for end in (start + 1)..=end_lim {
                    for &vid in tokenizer.en_case_variants(&run[start..end]) {
                        syl_tok_set.insert(vid);
                        all_ids.insert(vid);
                    }
                }
            }
            // Single adjacent transposition recovery (e.g. "pythno" -> "python", "ggfu" -> "gguf")
            if n >= 2 && n <= 40 {
                let mut swapped = run.into_bytes();
                for p in 0..swapped.len() - 1 {
                    if swapped[p] != swapped[p + 1] {
                        swapped.swap(p, p + 1);
                        if let Ok(s) = std::str::from_utf8(&swapped) {
                            let win_start = p.saturating_sub(max_en_len);
                            let win_end = (p + 2 + max_en_len).min(s.len());
                            for start in win_start..=p + 1 {
                                let end_lim = (start + max_en_len).min(win_end);
                                for end in (p + 1).max(start + 1)..=end_lim {
                                    for &vid in tokenizer.en_case_variants(&s[start..end]) {
                                        syl_tok_set.insert(vid);
                                        all_ids.insert(vid);
                                    }
                                }
                            }
                        }
                        swapped.swap(p, p + 1);
                    }
                }
            }
        }
    }

    // Include ASCII space when keys contain ASCII alphanumeric (supports "cargo test", "Chrome DevTools")
    if lower_chars.iter().any(|c| c.is_ascii_alphanumeric()) {
        if let Some(sp_id) = tokenizer.token_id(" ") {
            if tokenizer.is_valid_output_token(sp_id) {
                syl_tok_set.insert(sp_id);
                all_ids.insert(sp_id);
            }
        }
    }

    for &ch in &lower_chars {
        let mut ch_buf = [0u8; 4];
        let ch_str = ch.encode_utf8(&mut ch_buf);
        if let Some(tid) = tokenizer.token_id(ch_str) {
            if tokenizer.is_valid_output_token(tid) {
                syl_tok_set.insert(tid);
                all_ids.insert(tid);
            }
        }
        if let Some(syms) = cfg.symbol_map.get(ch_str) {
            for sym in syms {
                for tid in tokenizer.encode(sym, false) {
                    if tokenizer.is_valid_output_token(tid) {
                        syl_tok_set.insert(tid);
                        all_ids.insert(tid);
                    }
                }
            }
        }
        if let Some(&num_ch) = cfg.number_map.get(&ch) {
            let mut num_buf = [0u8; 4];
            let num_str = num_ch.encode_utf8(&mut num_buf);
            if let Some(tid) = tokenizer.token_id(num_str) {
                if tokenizer.is_valid_output_token(tid) {
                    syl_tok_set.insert(tid);
                    all_ids.insert(tid);
                }
            }
        }
    }

    // Source 3: Context tokens (<PAGE>, <L>, <R>) + case variants for English context terms
    let mut ctx_set: HashSet<u32> = HashSet::new();
    for text in [page_text, left_context, right_context] {
        if text.is_empty() {
            continue;
        }
        for tid in tokenizer.encode(text, false) {
            if tokenizer.is_valid_output_token(tid) {
                ctx_set.insert(tid);
                all_ids.insert(tid);
                if tokenizer.token_kind(tid) == TokenKind::EnSubword {
                    if let Some(tok_str) = tokenizer.token_str(tid) {
                        let lower = tok_str.to_ascii_lowercase();
                        for &vid in tokenizer.en_case_variants(&lower) {
                            ctx_set.insert(vid);
                            all_ids.insert(vid);
                        }
                    }
                }
            }
        }
    }

    let token_ids: Vec<u32> = all_ids.into_iter().collect();
    DynamicVocab {
        stats: DynamicVocabStats {
            total_tokens: token_ids.len(),
            from_candidates: cand_set.len(),
            from_syllables: syl_tok_set.len(),
            from_context: ctx_set.len(),
        },
        token_ids,
    }
}

// ---------------------------------------------------------------------------
// Deterministic Keystroke & Physical Typo Noise Simulator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    Shuangpin,
    Quanpin,
    Jianpin,
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseKind {
    NeighborSub,
    Transpose,
    Drop,
    Duplicate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoiseEvent {
    pub pos: usize,
    pub kind: NoiseKind,
    pub original: String,
    pub corrupted: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoiseConfig {
    /// Probability that a sample receives at least one typo noise event (0.0 ..= 1.0).
    pub sample_noise_prob: f64,
    /// Per-keystroke noise rate when noise is active (e.g. 0.08).
    pub char_noise_rate: f64,
    /// Maximum number of noise events per sample (keeps keys realistic & decodable).
    pub max_events_per_sample: usize,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            sample_noise_prob: 0.35,
            char_noise_rate: 0.08,
            max_events_per_sample: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulatedKeystrokes {
    pub clean_keys: String,
    pub noisy_keys: String,
    pub mode: InputMode,
    pub has_noise: bool,
    pub noise_events: Vec<NoiseEvent>,
}

/// Zero-dependency deterministic SplitMix64 PRNG for reproducible dataset generation.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

fn is_cjk(ch: char) -> bool {
    let cp = ch as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
}

/// Reverse-encode a target text into realistic ZIME raw keystrokes (`<K>`) and optionally inject
/// physical keyboard-layout-aware typo noise.
pub fn simulate_keystrokes(
    engine: &ZimeEngine,
    target_text: &str,
    mode: InputMode,
    noise: &NoiseConfig,
    rng: &mut SplitMix64,
) -> Option<SimulatedKeystrokes> {
    let lexicon = engine.lexicon();
    let sp = engine.sp_decoder();
    let cfg = engine.config();
    let use_sp_available = sp.is_active();

    // Build reverse symbol lookup map from EngineConfig (single-char keys)
    let mut sym_to_key: HashMap<&str, &str> = HashMap::new();
    let mut sym_entries: Vec<(&str, &Vec<String>)> = cfg
        .symbol_map
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    sym_entries.sort_by(|a, b| a.0.cmp(b.0));
    for (k, syms) in sym_entries {
        if let Some(first) = syms.first() {
            sym_to_key.entry(first.as_str()).or_insert(k);
        }
    }

    let mut clean_keys = String::with_capacity(target_text.len() * 3);
    let chars: Vec<char> = target_text.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];

        // 1. Contiguous CJK run -> phrase-aware syllable lookup
        if is_cjk(ch) {
            let start = i;
            while i < chars.len() && is_cjk(chars[i]) {
                i += 1;
            }
            let run: String = chars[start..i].iter().collect();
            let syl_ids = segment_cjk_to_syllables(engine, &run)?;
            let effective_mode = match mode {
                InputMode::Shuangpin if use_sp_available => InputMode::Shuangpin,
                InputMode::Shuangpin => InputMode::Quanpin,
                InputMode::Mixed => {
                    if use_sp_available && rng.next_f64() < 0.6 {
                        InputMode::Shuangpin
                    } else {
                        InputMode::Quanpin
                    }
                }
                other => other,
            };

            for sid in syl_ids {
                match effective_mode {
                    InputMode::Shuangpin => {
                        if let Some((a, b)) = sp.encode_syllable(sid) {
                            clean_keys.push(a);
                            clean_keys.push(b);
                        } else if let Some(s) = id_to_syllable(sid) {
                            clean_keys.push_str(s);
                        } else {
                            return None;
                        }
                    }
                    InputMode::Quanpin | InputMode::Mixed => {
                        if let Some(s) = id_to_syllable(sid) {
                            clean_keys.push_str(s);
                        } else {
                            return None;
                        }
                    }
                    InputMode::Jianpin => {
                        if let Some(s) = id_to_syllable(sid) {
                            if let Some(first) = s.chars().next() {
                                clean_keys.push(first);
                            }
                        } else {
                            return None;
                        }
                    }
                }
            }
            continue;
        }

        // 2. ASCII letters & digits (lowercase for modeless typing)
        if ch.is_ascii_alphanumeric() {
            clean_keys.push(ch.to_ascii_lowercase());
            i += 1;
            continue;
        }

        // 3. Mapped punctuation / symbols (e.g. '，' -> 'n' or ',')
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        if let Some(&k) = sym_to_key.get(s) {
            clean_keys.push_str(k);
            i += 1;
            continue;
        }

        // 4. Skip whitespace or unmappable decoration chars in raw keystream
        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        // 5. Fallback: try single char syllable if lexicon knows it
        let mut syl_buf = [0u16; 3];
        if lexicon.char_syllables(ch, &mut syl_buf) > 0 {
            if let Some(syl) = id_to_syllable(syl_buf[0]) {
                clean_keys.push_str(syl);
                i += 1;
                continue;
            }
        }
        return None;
    }

    if clean_keys.is_empty() {
        return None;
    }

    // Optionally inject physical keyboard-layout-aware noise
    let mut noisy_keys = clean_keys.clone();
    let mut noise_events = Vec::new();
    let should_noise = noise.sample_noise_prob > 0.0
        && noise.max_events_per_sample > 0
        && clean_keys.len() >= 3
        && rng.next_f64() < noise.sample_noise_prob;

    if should_noise {
        let layout = engine.keyboard_layout();
        let mut kc: Vec<char> = clean_keys.chars().collect();
        let mut pos = 0usize;
        while pos < kc.len() && noise_events.len() < noise.max_events_per_sample {
            if kc[pos].is_ascii_lowercase() && rng.next_f64() < noise.char_noise_rate {
                let roll = rng.next_f64();
                if roll < 0.65 {
                    // Neighbor substitution based on real physical key distance
                    if let Some((x, y)) = layout.key_pos(kc[pos]) {
                        let cands: Vec<char> = layout
                            .nearest_keys(x, y, 1.35, 5)
                            .into_iter()
                            .filter(|&(c, d)| c.is_ascii_lowercase() && d > 0.0 && c != kc[pos])
                            .map(|(c, _)| c)
                            .collect();
                        if !cands.is_empty() {
                            let rep = cands[rng.gen_range(cands.len())];
                            let orig = kc[pos];
                            kc[pos] = rep;
                            noise_events.push(NoiseEvent {
                                pos,
                                kind: NoiseKind::NeighborSub,
                                original: orig.to_string(),
                                corrupted: rep.to_string(),
                            });
                        }
                    }
                } else if roll < 0.85 && pos + 1 < kc.len() && kc[pos] != kc[pos + 1] {
                    // Adjacent transposition
                    let a = kc[pos];
                    let b = kc[pos + 1];
                    kc.swap(pos, pos + 1);
                    noise_events.push(NoiseEvent {
                        pos,
                        kind: NoiseKind::Transpose,
                        original: format!("{}{}", a, b),
                        corrupted: format!("{}{}", b, a),
                    });
                    pos += 1;
                } else if roll < 0.93 && kc.len() > 3 {
                    // Key drop
                    let orig = kc.remove(pos);
                    noise_events.push(NoiseEvent {
                        pos,
                        kind: NoiseKind::Drop,
                        original: orig.to_string(),
                        corrupted: String::new(),
                    });
                    continue;
                } else {
                    // Key duplicate (double-tap)
                    let orig = kc[pos];
                    kc.insert(pos + 1, orig);
                    noise_events.push(NoiseEvent {
                        pos,
                        kind: NoiseKind::Duplicate,
                        original: orig.to_string(),
                        corrupted: format!("{}{}", orig, orig),
                    });
                    pos += 1;
                }
            }
            pos += 1;
        }
        noisy_keys = kc.into_iter().collect();
    }

    let has_noise = !noise_events.is_empty();
    Some(SimulatedKeystrokes {
        clean_keys,
        noisy_keys,
        mode,
        has_noise,
        noise_events,
    })
}

/// Greedy longest-match phrase-to-syllable conversion backed by `ZimeEngine`'s lexicon.
fn segment_cjk_to_syllables(engine: &ZimeEngine, run: &str) -> Option<Vec<u16>> {
    let lex = engine.lexicon();
    let chars: Vec<char> = run.chars().collect();
    let n = chars.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        let mut matched = false;
        let max_len = (n - i).min(6);
        for len in (2..=max_len).rev() {
            let sub: String = chars[i..i + len].iter().collect();
            if lex.contains_zh_word(&sub) {
                let paths = lex.phrase_to_syllable_paths(&sub, 4);
                if let Some(best) = paths.into_iter().find(|p| p.len() == len) {
                    out.extend(best);
                    i += len;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            let mut buf = [0u16; 3];
            let cnt = lex.char_syllables(chars[i], &mut buf);
            if cnt == 0 {
                return None;
            }
            out.push(buf[0]);
            i += 1;
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// End-to-End Training / Distillation Sample Generator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatagenConfig {
    pub top_k: usize,
    pub mode: InputMode,
    pub noise: NoiseConfig,
    pub max_single_chars_per_syllable: usize,
    pub include_raw_candidates: bool,
    pub include_dynamic_vocab_ids: bool,
}

impl Default for DatagenConfig {
    fn default() -> Self {
        Self {
            top_k: 50,
            mode: InputMode::Mixed,
            noise: NoiseConfig::default(),
            max_single_chars_per_syllable: 12,
            include_raw_candidates: true,
            include_dynamic_vocab_ids: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingSample {
    pub page: String,
    pub left: String,
    pub right: String,
    pub keys: String,
    pub clean_keys: String,
    pub mode: InputMode,
    pub has_noise: bool,
    pub noise_events: Vec<NoiseEvent>,
    pub compressed_candidates: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub candidates: Vec<String>,
    pub target: String,
    /// Full prompt ready for Phase 3 pretraining / distillation:
    /// `<PAGE>...</PAGE><L>...</L><R>...</R><K>...</K><C>...</C><O>`
    pub prompt: String,
    pub target_rank: Option<usize>,
    pub top1_hit: bool,
    pub top5_hit: bool,
    pub top_k_hit: bool,
    pub is_hard_example: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vdyn_stats: Option<DynamicVocabStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_covered_by_vdyn: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vdyn_ids: Option<Vec<u32>>,
}

/// Generate a single Phase 3 sample from explicit `InputToken`s (supporting both physical keystrokes
/// and continuous 2D spatial `InputToken::TouchPoint` coordinates) by running the real `ZimeEngine`.
#[allow(clippy::too_many_arguments)]
pub fn generate_sample_with_tokens(
    engine: &ZimeEngine,
    res: &DecodeResources<'_>,
    tokenizer: Option<&ZimeTokenizer>,
    page_text: &str,
    left_context: &str,
    right_context: &str,
    tokens: &[crate::input::InputToken],
    keys: &str,
    clean_keys: Option<&str>,
    target_text: &str,
    mode: InputMode,
    has_noise: bool,
    noise_events: Vec<NoiseEvent>,
    cfg: &DatagenConfig,
) -> TrainingSample {
    let hint = ContextHint {
        left_context: left_context.to_string(),
        right_context: right_context.to_string(),
        page_hotwords: Vec::new(),
        page_text: page_text.to_string(),
    };

    let decoded = engine.decode_tokens_with_context(tokens, cfg.top_k, &hint, res);
    let mut cand_texts: Vec<String> = Vec::with_capacity(decoded.len());
    let mut seen: HashSet<String> = HashSet::new();
    for c in decoded {
        if !c.text.is_empty() && seen.insert(c.text.clone()) {
            cand_texts.push(c.text);
        }
    }

    let target_rank = cand_texts.iter().position(|c| c == target_text);
    let top1_hit = target_rank == Some(0);
    let top5_hit = target_rank.map_or(false, |r| r < 5);
    let top_k_hit = target_rank.is_some();
    let is_hard_example = !top1_hit;

    let compressed = compress_candidates(&cand_texts, cfg.top_k);
    let prompt = format!(
        "<PAGE>{}</PAGE><L>{}</L><R>{}</R><K>{}</K><C>{}</C><O>",
        page_text, left_context, right_context, keys, compressed
    );

    let (vdyn_stats, target_covered_by_vdyn, vdyn_ids) = if let Some(tok) = tokenizer {
        let vdyn = build_dynamic_vocab(
            engine,
            tok,
            keys,
            &cand_texts,
            page_text,
            left_context,
            right_context,
            cfg.max_single_chars_per_syllable,
        );
        let vdyn_set: HashSet<u32> = vdyn.token_ids.iter().copied().collect();
        let target_ids = tok.encode(target_text, false);
        let covered = !target_ids.is_empty()
            && target_ids.iter().all(|id| vdyn_set.contains(id));
        let ids_opt = if cfg.include_dynamic_vocab_ids {
            Some(vdyn.token_ids)
        } else {
            None
        };
        (Some(vdyn.stats), Some(covered), ids_opt)
    } else {
        (None, None, None)
    };

    TrainingSample {
        page: page_text.to_string(),
        left: left_context.to_string(),
        right: right_context.to_string(),
        keys: keys.to_string(),
        clean_keys: clean_keys.unwrap_or(keys).to_string(),
        mode,
        has_noise,
        noise_events,
        compressed_candidates: compressed,
        candidates: if cfg.include_raw_candidates {
            cand_texts
        } else {
            Vec::new()
        },
        target: target_text.to_string(),
        prompt,
        target_rank,
        top1_hit,
        top5_hit,
        top_k_hit,
        is_hard_example,
        vdyn_stats,
        target_covered_by_vdyn,
        vdyn_ids,
    }
}

/// Generate a single Phase 3 sample from explicit raw keystrokes (`keys`) by running the real
/// `ZimeEngine`. Useful for deterministic golden evaluation sets (e.g. hand-crafted typo slips,
/// cross-candidate composition, and intentional slang/meme preservation benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn generate_sample_with_keys(
    engine: &ZimeEngine,
    res: &DecodeResources<'_>,
    tokenizer: Option<&ZimeTokenizer>,
    page_text: &str,
    left_context: &str,
    right_context: &str,
    keys: &str,
    clean_keys: Option<&str>,
    target_text: &str,
    mode: InputMode,
    has_noise: bool,
    noise_events: Vec<NoiseEvent>,
    cfg: &DatagenConfig,
) -> TrainingSample {
    let tokens = crate::input::InputToken::from_text(keys);
    generate_sample_with_tokens(
        engine,
        res,
        tokenizer,
        page_text,
        left_context,
        right_context,
        &tokens,
        keys,
        clean_keys,
        target_text,
        mode,
        has_noise,
        noise_events,
        cfg,
    )
}

/// Generate a single Phase 3 training/distillation sample by running the real `ZimeEngine`.
#[allow(clippy::too_many_arguments)]
pub fn generate_training_sample(
    engine: &ZimeEngine,
    res: &DecodeResources<'_>,
    tokenizer: Option<&ZimeTokenizer>,
    page_text: &str,
    left_context: &str,
    right_context: &str,
    target_text: &str,
    cfg: &DatagenConfig,
    rng: &mut SplitMix64,
) -> Option<TrainingSample> {
    let sim = simulate_keystrokes(engine, target_text, cfg.mode, &cfg.noise, rng)?;
    Some(generate_sample_with_keys(
        engine,
        res,
        tokenizer,
        page_text,
        left_context,
        right_context,
        &sim.noisy_keys,
        Some(&sim.clean_keys),
        target_text,
        sim.mode,
        sim.has_noise,
        sim.noise_events,
        cfg,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::lexicon::Lexicon;
    use crate::lm::TrigramLM;

    fn sample_vocab_json() -> String {
        let mut tokens: Vec<String> = Vec::new();
        let specials = [
            "<PAD>", "<BOS>", "<EOS>", "<UNK>", "<PAGE>", "</PAGE>", "<L>", "</L>", "<R>",
            "</R>", "<K>", "</K>", "<C>", "</C>", "<O>", "</O>", "<SEP>",
        ];
        for s in specials {
            tokens.push(s.to_string());
        }
        while tokens.len() < 32 {
            tokens.push(format!("<RESERVED_{}>", tokens.len()));
        }
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
        }
        let sym_start = tokens.len() as u32;
        for s in [" ", "，", "。", "……", "🔥", "1", "2", "3"] {
            tokens.push(s.to_string());
        }
        let zh_start = tokens.len() as u32;
        for s in ["你", "好", "做", "坐", "体", "检", "世", "界"] {
            tokens.push(s.to_string());
        }
        let en_start = tokens.len() as u32;
        for c in 'a'..='z' {
            tokens.push(c.to_string());
        }
        for c in 'A'..='Z' {
            tokens.push(c.to_string());
        }
        tokens.push("Ru".to_string());
        tokens.push("st".to_string());
        tokens.push("Rust".to_string());
        let vocab_size = tokens.len() as u32;

        serde_json::json!({
            "format": "zime-vocab-v1",
            "vocab_size": vocab_size,
            "ranges": {
                "special": [0, 32],
                "byte_fallback": [32, 288],
                "symbol": [sym_start, zh_start],
                "zh_char": [zh_start, en_start],
                "en_subword": [en_start, vocab_size]
            },
            "special_tokens": {
                "<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3,
                "<PAGE>": 4, "</PAGE>": 5, "<L>": 6, "</L>": 7,
                "<R>": 8, "</R>": 9, "<K>": 10, "</K>": 11,
                "<C>": 12, "</C>": 13, "<O>": 14, "</O>": 15, "<SEP>": 16
            },
            "tokens": tokens,
            "bpe_merges": [["R", "u"], ["s", "t"], ["Ru", "st"]]
        })
        .to_string()
    }

    #[test]
    fn tokenizer_roundtrip_and_categories() {
        let tok = ZimeTokenizer::from_json_str(&sample_vocab_json()).unwrap();
        let text = "<PAGE>你好Rust……🔥Привет</PAGE><O>做体检<EOS>";
        let ids = tok.encode(text, true);
        assert_eq!(tok.decode(&ids, false), text);

        // Verify "Rust" merged to single BPE token
        let rust_ids = tok.encode("Rust", false);
        assert_eq!(rust_ids.len(), 1);
        assert_eq!(tok.token_kind(rust_ids[0]), TokenKind::EnSubword);
        assert!(tok.is_valid_output_token(rust_ids[0]));

        // Verify Cyrillic falls back to byte tokens and is forbidden in output head
        let cyr_ids = tok.encode("Привет", false);
        assert!(cyr_ids
            .iter()
            .all(|&id| tok.token_kind(id) == TokenKind::ByteFallback));
        assert!(cyr_ids.iter().all(|&id| !tok.is_valid_output_token(id)));
    }

    #[test]
    fn candidate_compression_roundtrip() {
        let cands = vec![
            "今天去医院做体检".to_string(),
            "今天去医院坐体检".to_string(),
            "今天去医院做提检".to_string(),
            "今天去医院做体检".to_string(), // duplicate
            "明天去公园".to_string(),
            "=123测试".to_string(),
        ];
        let comp = compress_candidates(&cands, 50);
        let decomp = decompress_candidates(&comp);
        assert_eq!(
            decomp,
            vec![
                "今天去医院做体检",
                "今天去医院坐体检",
                "今天去医院做提检",
                "明天去公园",
                "=123测试",
            ]
        );
        assert!(comp.len() < cands.join("<SEP>").len());
    }

    #[test]
    fn keystroke_simulation_and_sample_generation() {
        let zh_tsv = "做\tzuo\t5000\n坐\tzuo\t5000\n体\tti\t4000\n检\tjian\t4000\n体检\tti jian\t8000\n做体检\tzuo ti jian\t3000\n坐体检\tzuo ti jian\t4000\n";
        let lex = Lexicon::load_from_str(zh_tsv, "rust\t5000\n");
        let lm = TrigramLM::new();
        let cfg = EngineConfig::default();
        let engine = ZimeEngine::new(cfg, lex, lm, None);
        let tok = ZimeTokenizer::from_json_str(&sample_vocab_json()).unwrap();

        let mut rng = SplitMix64::new(42);
        let dcfg = DatagenConfig {
            top_k: 10,
            mode: InputMode::Quanpin,
            noise: NoiseConfig {
                sample_noise_prob: 0.0,
                ..NoiseConfig::default()
            },
            include_dynamic_vocab_ids: true,
            ..DatagenConfig::default()
        };
        let res = DecodeResources::default();
        let sample = generate_training_sample(
            &engine,
            &res,
            Some(&tok),
            "明天去医院做体检",
            "下午去",
            "",
            "做体检",
            &dcfg,
            &mut rng,
        )
        .expect("should generate sample");

        assert_eq!(sample.clean_keys, "zuotijian");
        assert_eq!(sample.keys, "zuotijian");
        assert!(!sample.candidates.is_empty());
        assert_eq!(sample.target_covered_by_vdyn, Some(true));
        assert!(sample.prompt.contains("<K>zuotijian</K>"));
    }

    #[test]
    fn dynamic_vocab_covers_english_bpe_case_and_transpose() {
        let lex = Lexicon::load_from_str("你\tni\t5000\n好\thao\t5000\n", "rust\t5000\n");
        let lm = TrigramLM::new();
        let engine = ZimeEngine::new(EngineConfig::default(), lex, lm, None);
        let tok = ZimeTokenizer::from_json_str(&sample_vocab_json()).unwrap();
        let rust_id = tok.token_id("Rust").expect("Rust BPE token exists");

        // Exact lowercase keys in mixed string should unlock TitleCase BPE token "Rust"
        let v1 = build_dynamic_vocab(&engine, &tok, "nihaorust", &[], "", "", "", 12);
        assert!(v1.token_ids.contains(&rust_id));

        // Adjacent transposition ("ruts" -> "rust") should also unlock "Rust"
        let v2 = build_dynamic_vocab(&engine, &tok, "ruts", &[], "", "", "", 12);
        assert!(v2.token_ids.contains(&rust_id));
    }
}
