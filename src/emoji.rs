use crate::config::ChannelKind;
use crate::context::{is_cjk_char, MixedAtom};
use crate::decoder::{Candidate, SegmentDetail};
use crate::lexicon::Lexicon;
use crate::t2s;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Normalize an emoji/symbol key by stripping U+FE0F (VS16 variation selector) so
/// `⬆` and `⬆️`, or `❤` and `❤️`, match identically across screen text and emoji dicts.
#[inline]
pub fn normalize_emoji_key(s: &str) -> String {
    s.chars().filter(|&c| c != '\u{FE0F}').collect()
}

fn default_true_emoji() -> bool {
    true
}

fn default_max_emoji_per_word() -> usize {
    1
}

/// Configuration for post-ranking Emoji candidate augmentation (Rime-ice / OpenCC style).
///
/// Rather than competing inside the N-gram Lattice (where Emoji have no corpus LM probability and
/// risk hijacking normal Chinese words), matched Emoji are injected immediately after their
/// corresponding Chinese word/character candidate (e.g. `蛋` at #2 -> `🥚` at #3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmojiConfig {
    #[serde(default = "default_true_emoji")]
    pub enabled: bool,
    /// Paths to Rime/OpenCC-compatible TSV emoji mapping files (`<word>\t<emoji1> <emoji2>...`).
    #[serde(default)]
    pub dict_paths: Vec<String>,
    /// Maximum number of Emoji candidates injected immediately after each matched word/char candidate.
    #[serde(default = "default_max_emoji_per_word")]
    pub max_per_word: usize,
}

impl Default for EmojiConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            dict_paths: Vec::new(),
            max_per_word: default_max_emoji_per_word(),
        }
    }
}

/// Lightweight O(1) word/char <-> Emoji mapping table compatible with Rime-ice / OpenCC `emoji_word.txt`.
#[derive(Debug, Clone, Default)]
pub struct EmojiMapper {
    map: HashMap<String, Vec<String>>,
    /// Reverse index: normalized emoji (without U+FE0F) -> associated words (shortest first).
    rev_map: HashMap<String, Vec<String>>,
    max_rev_chars: usize,
}

impl EmojiMapper {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.rev_map.clear();
        self.max_rev_chars = 0;
    }

    /// Parse Rime-ice / OpenCC format lines:
    /// - `<word>\t<emoji1> <emoji2>...`
    /// - `<word>\t<word> <emoji1> <emoji2>...` (OpenCC style where the first token echoes `<word>` — auto-skipped)
    /// Skips comments (`#`), blank lines, and optional YAML headers (`---` ... `...`).
    pub fn load_from_str(&mut self, content: &str) -> usize {
        let clean = content.strip_prefix('\u{feff}').unwrap_or(content);
        let lines: Vec<&str> = clean.lines().collect();
        let mut start_idx = 0usize;
        if let Some(first_i) = lines.iter().position(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#')
        }) {
            let fl = lines[first_i].trim();
            if fl == "---" || fl.starts_with("name:") || fl.starts_with("version:") {
                if let Some(end_rel) = lines[first_i..].iter().position(|l| l.trim() == "...") {
                    start_idx = first_i + end_rel + 1;
                }
            }
        }

        let mut added = 0usize;
        for line in &lines[start_idx..] {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((raw_key, raw_vals)) = trimmed.split_once('\t') else {
                continue;
            };
            let key = raw_key.trim();
            if key.is_empty() {
                continue;
            }
            let entry = self.map.entry(key.to_string()).or_default();
            for tok in raw_vals.split_whitespace() {
                let tok = tok.trim();
                if tok.is_empty() || tok == key {
                    continue;
                }
                if !entry.iter().any(|e| e == tok) {
                    entry.push(tok.to_string());
                    added += 1;
                }
                let norm_em = normalize_emoji_key(tok);
                if !norm_em.is_empty() && !norm_em.chars().all(|c| c.is_ascii() || is_cjk_char(c)) {
                    let clen = tok.chars().count();
                    if clen > self.max_rev_chars {
                        self.max_rev_chars = clen;
                    }
                    let rev = self.rev_map.entry(norm_em).or_default();
                    if !rev.iter().any(|w| w == key) {
                        rev.push(key.to_string());
                        rev.sort_by_key(|w| w.chars().count());
                        if rev.len() > 8 {
                            rev.truncate(8);
                        }
                    }
                }
            }
            if entry.is_empty() {
                self.map.remove(key);
            }
        }
        added
    }

    #[inline]
    pub fn get(&self, word: &str) -> Option<&[String]> {
        self.map.get(word).map(|v| v.as_slice())
    }

    /// Reverse lookup: return Chinese words associated with an emoji/symbol (shortest first).
    #[inline]
    pub fn words_for_emoji(&self, emoji: &str) -> Option<&[String]> {
        if self.rev_map.is_empty() {
            return None;
        }
        let key = normalize_emoji_key(emoji);
        self.rev_map.get(&key).map(|v| v.as_slice())
    }

    /// Check if `chars[idx..]` begins with a known emoji/symbol cluster in `rev_map`.
    /// Returns `(consumed_char_len, exact_surface_cluster)` on match.
    pub fn emoji_cluster_at(&self, chars: &[char], idx: usize) -> Option<(usize, String)> {
        if self.rev_map.is_empty() || idx >= chars.len() {
            return None;
        }
        let ch0 = chars[idx];
        if ch0.is_ascii() || is_cjk_char(ch0) || ch0.is_whitespace() || ch0 == '\u{FE0F}' {
            return None;
        }
        let max_len = self.max_rev_chars.max(2).min(chars.len() - idx).min(8);
        for len in (1..=max_len).rev() {
            let slice = &chars[idx..idx + len];
            // Avoid stopping right before an attached variation selector U+FE0F
            if idx + len < chars.len() && chars[idx + len] == '\u{FE0F}' {
                continue;
            }
            let norm: String = slice.iter().copied().filter(|&c| c != '\u{FE0F}').collect();
            if !norm.is_empty() && self.rev_map.contains_key(&norm) {
                let surface: String = slice.iter().collect();
                return Some((len, surface));
            }
        }
        None
    }

    /// Convert a known emoji/symbol cluster (e.g. `⬆️`, `🥚`) into matching pinyin `MixedAtom`s
    /// plus representative simplified CJK text for LM scoring (e.g. `⬆️` -> `[ZhChar(shang)]`, `"上"`).
    pub fn emoji_atoms(&self, emoji: &str, lexicon: &Lexicon) -> Option<(Vec<MixedAtom>, String)> {
        let words = self.words_for_emoji(emoji)?;
        // 1. Prefer 1-char CJK words (e.g. `上`, `蛋`, `牛`, `赞`) and union up to 3 distinct syllables
        let mut syl_buf = [0u16; 3];
        let mut syl_cnt = 0usize;
        let mut rep_char: Option<char> = None;
        for w in words {
            let mut it = w.chars();
            let Some(ch) = it.next() else {
                continue;
            };
            if it.next().is_some() || !is_cjk_char(ch) {
                continue;
            }
            let simp = t2s::to_simplified_char(ch);
            let mut tmp = [0u16; 3];
            let c = lexicon.char_syllables(simp, &mut tmp);
            if c > 0 {
                if rep_char.is_none() {
                    rep_char = Some(simp);
                }
                for &sid in &tmp[..c] {
                    if syl_cnt < 3 && !syl_buf[..syl_cnt].contains(&sid) {
                        syl_buf[syl_cnt] = sid;
                        syl_cnt += 1;
                    }
                }
                if syl_cnt >= 3 {
                    break;
                }
            }
        }
        if syl_cnt > 0 {
            let lm = rep_char.map(|c| c.to_string()).unwrap_or_default();
            return Some((vec![MixedAtom::ZhChar(syl_buf, syl_cnt as u8)], lm));
        }

        // 2. Fallback to the shortest multi-char CJK word (e.g. `苹果` for `🍎`)
        for w in words {
            let clen = w.chars().count();
            if !(2..=4).contains(&clen) || !w.chars().all(is_cjk_char) {
                continue;
            }
            let simp = t2s::to_simplified(w);
            let mut atoms = Vec::with_capacity(clen);
            let mut ok = true;
            for ch in simp.chars() {
                let mut tmp = [0u16; 3];
                let c = lexicon.char_syllables(ch, &mut tmp);
                if c == 0 {
                    ok = false;
                    break;
                }
                atoms.push(MixedAtom::ZhChar(tmp, c as u8));
            }
            if ok && !atoms.is_empty() {
                return Some((atoms, simp.into_owned()));
            }
        }
        None
    }

    /// Inject matching Emoji candidates immediately after each matched Chinese word/char candidate
    /// (e.g. if `蛋` is at position #2, `🥚` is placed at position #3).
    ///
    /// Committing an Emoji candidate uses `ChannelKind::Symbol` so it never pollutes Chinese
    /// 3-gram word history.
    pub fn augment_candidates(
        &self,
        candidates: Vec<Candidate>,
        max_per_word: usize,
        max_total: usize,
    ) -> Vec<Candidate> {
        if self.map.is_empty() || max_per_word == 0 || candidates.is_empty() {
            return candidates;
        }
        let mut out: Vec<Candidate> = Vec::with_capacity((candidates.len() + 8).min(max_total.max(candidates.len())));
        let mut seen_emoji: HashSet<(String, usize)> = HashSet::new();

        for cand in candidates {
            let lookup_key = cand.text.clone();
            let consumed = cand.consumed_len;
            let kind = cand.kind;
            let base_score = cand.score;
            let raw_concat: String = cand.segments.iter().map(|s| s.raw.as_str()).collect();
            let cand_syl_ids: Vec<u16> = cand
                .segments
                .iter()
                .flat_map(|s| s.syl_ids.iter().copied())
                .collect();
            let is_zh_like = cand.segments.iter().any(|s| {
                matches!(
                    s.channel,
                    ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
                )
            });

            out.push(cand);
            if out.len() >= max_total {
                break;
            }

            if is_zh_like {
                if let Some(emojis) = self.map.get(&lookup_key) {
                    let mut injected = 0usize;
                    for em in emojis {
                        if injected >= max_per_word || out.len() >= max_total {
                            break;
                        }
                        if !seen_emoji.insert((em.clone(), consumed)) {
                            continue;
                        }
                        let seg = SegmentDetail {
                            raw: raw_concat.clone(),
                            raw_parts: Vec::new(),
                            text: em.clone(),
                            display_text: None,
                            channel: ChannelKind::Symbol,
                            syl_ids: cand_syl_ids.clone(),
                            lm_score: 0.0,
                            char_lm_score: 0.0,
                            user_score: 0.0,
                            ctx_score: 0.0,
                            pack_score: 0.0,
                            typo_score: 0.0,
                            is_typo: false,
                            is_abbr: false,
                            lex_score: 0.0,
                            channel_score: 0.0,
                            switch_score: 0.0,
                        };
                        out.push(Candidate {
                            text: em.clone(),
                            display_text: None,
                            score: base_score - 0.01 * ((injected + 1) as f64),
                            eos_lm_score: 0.0,
                            consumed_len: consumed,
                            kind,
                            segments: vec![seg],
                        });
                        injected += 1;
                    }
                }
            }
        }
        out
    }
}
