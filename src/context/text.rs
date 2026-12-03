use super::{MixedAtom, MixedPhrase};
use crate::lexicon::Lexicon;
use crate::lm::{TrigramLM, NO_ID};
use crate::t2s;
use std::collections::HashMap;

/// Unigram-Viterbi word segmenter for surrounding context windows (matches `zh_trigram.bin`'s
/// training segmentation: e.g. `"先吃饭"` -> `["先", "吃饭"]`, `"我今天想去吃"` -> `["我", "今天", "想", "去", "吃"]`).
pub fn segment_context_words(text: &str, lexicon: &Lexicon, lm: &TrigramLM) -> Vec<String> {
    let norm = t2s::to_simplified(text);
    let chars: Vec<char> = norm.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;

    while i < n {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        if is_cjk_char(ch) {
            let start = i;
            while i < n && is_cjk_char(chars[i]) {
                i += 1;
            }
            out.extend(segment_cjk_viterbi(&chars[start..i], lexicon, lm));
        } else if ch.is_ascii_alphabetic() {
            let start = i;
            while i < n && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let tok: String = chars[start..i].iter().collect();
            out.push(tok);
        } else if ch.is_ascii_digit() {
            let start = i;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            let tok: String = chars[start..i].iter().collect();
            out.push(tok);
        } else {
            out.push(ch.to_string());
            i += 1;
        }
    }

    out
}

fn segment_cjk_viterbi(run: &[char], lexicon: &Lexicon, lm: &TrigramLM) -> Vec<String> {
    let m = run.len();
    if m == 0 {
        return Vec::new();
    }
    let mut dp: Vec<(f64, usize)> = vec![(f64::NEG_INFINITY, 0); m + 1];
    dp[0] = (0.0, 0);
    let mut buf = String::with_capacity(16);

    for i in 0..m {
        if !dp[i].0.is_finite() {
            continue;
        }
        let max_l = (m - i).min(4);
        buf.clear();
        for len in 1..=max_l {
            buf.push(run[i + len - 1]);
            let id = lm.get_id(&buf);
            if len > 1 && id == NO_ID && !lexicon.contains_zh_word(&buf) {
                continue;
            }
            let p = lm.unigram_prob_id(id, &buf);
            let score = dp[i].0 + p.max(1e-12).ln();
            if score > dp[i + len].0 {
                dp[i + len] = (score, i);
            }
        }
    }

    let mut words = Vec::new();
    let mut cur = m;
    while cur > 0 {
        let prev = dp[cur].1;
        words.push(run[prev..cur].iter().collect());
        cur = prev;
    }
    words.reverse();
    words
}

pub(crate) fn upsert_surface_variant(
    map: &mut HashMap<String, Vec<(String, f64)>>,
    key: String,
    surface: String,
    boost: f64,
    max_variants: usize,
) {
    let list = map.entry(key).or_default();
    if let Some(existing) = list.iter_mut().find(|(s, _)| s == &surface) {
        if boost > existing.1 {
            existing.1 = boost;
        }
    } else if list.len() < max_variants {
        list.push((surface, boost));
    } else if let Some(min_pos) = list
        .iter()
        .enumerate()
        .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
        .map(|(idx, _)| idx)
    {
        if boost > list[min_pos].1 {
            list[min_pos] = (surface, boost);
        }
    }
    list.sort_by(|a, b| b.1.total_cmp(&a.1));
}

pub(super) fn record_en_token(raw: &str, map: &mut HashMap<String, Vec<(String, u32)>>) {
    if raw.len() < 2 || raw.len() > 24 {
        return;
    }
    let lower = raw.to_ascii_lowercase();
    let list = map.entry(lower).or_default();
    if let Some(existing) = list.iter_mut().find(|(s, _)| s == raw) {
        existing.1 += 1;
    } else if list.len() < 4 {
        list.push((raw.to_string(), 1));
    }
}

pub(super) fn split_camel_case(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        if bytes[i].is_ascii_uppercase() && bytes[i - 1].is_ascii_lowercase() {
            parts.push(s[start..i].to_string());
            start = i;
        }
    }
    if start > 0 && start < bytes.len() {
        parts.push(s[start..].to_string());
    }
    parts
}

#[inline]
pub fn is_cjk_char(ch: char) -> bool {
    matches!(ch as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF)
}

#[inline]
pub fn is_context_space(ch: char) -> bool {
    ch == ' ' || ch == '\u{00A0}' || ch == '\u{3000}'
}

#[inline]
pub fn is_code_connector(ch: char) -> bool {
    matches!(ch, '/' | '\\' | '.' | '-' | '_' | ':' | '+' | '#' | '@')
}

#[inline]
pub fn is_code_compound_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || is_code_connector(ch)
}

#[inline]
pub(super) fn is_opt_mixed_symbol(ch: char) -> bool {
    matches!(ch, '.' | '-' | '_' | '/' | ':' | '+')
}

#[inline]
pub(super) fn norm_ngram_char(ch: char) -> char {
    // Preserve exact ASCII case so page-level 2-gram / 3-gram context cleanly distinguishes
    // `过滤 win=""` (lowercase `w`) from `Win32` / `Win` (uppercase `W`) on the same screen!
    ch
}

#[inline]
pub(super) fn punct_counterpart(ch: char) -> Option<char> {
    match ch {
        '!' => Some('！'),
        '！' => Some('!'),
        '?' => Some('？'),
        '？' => Some('?'),
        ',' => Some('，'),
        '，' => Some(','),
        '.' => Some('。'),
        '。' => Some('.'),
        ':' => Some('：'),
        '：' => Some(':'),
        ';' => Some('；'),
        '；' => Some(';'),
        '(' => Some('（'),
        '（' => Some('('),
        ')' => Some('）'),
        '）' => Some(')'),
        '[' => Some('【'),
        '【' => Some('['),
        ']' => Some('】'),
        '】' => Some(']'),
        '$' => Some('￥'),
        '￥' => Some('$'),
        _ => None,
    }
}

#[inline]
pub(crate) fn normalize_ascii_key(text: &str) -> String {
    if !text.chars().any(is_context_space) {
        return text.to_ascii_lowercase();
    }
    text.chars()
        .filter(|c| !is_context_space(*c))
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[inline]
pub(super) fn en_hotword_len_scale(len: usize) -> f64 {
    match len {
        0..=2 => 0.45,
        3 => 0.80,
        _ => 1.0,
    }
}

#[inline]
pub(super) fn en_doc_len_scale(lower: &str, surface: &str) -> Option<f64> {
    let has_upper = surface.bytes().any(|b| b.is_ascii_uppercase());
    match lower.len() {
        0..=1 => None,
        2 => {
            // Never harvest arbitrary 2-letter lowercase tokens (`gj`, `yg`, `sp`, `fn`, etc.)
            // from page text into `en_boost`: they collide heavily with 2-key Shuangpin syllables
            // (e.g. `gjle` -> `gj了` hijacking `干了`). Capitalized 2-letter names (`Go`, `UI`, `AI`)
            // remain supported with a mild direct boost, relying on `page_char_trigrams` when matching
            // exact surrounding screen context.
            if !has_upper {
                None
            } else {
                Some(0.20)
            }
        }
        3 => {
            if !has_upper && is_short_en_stopword(lower) {
                None
            } else if has_upper {
                Some(0.85)
            } else {
                Some(0.65)
            }
        }
        _ => Some(1.0),
    }
}

#[inline]
fn is_short_en_stopword(lower: &str) -> bool {
    matches!(
        lower,
        "in" | "to"
            | "on"
            | "of"
            | "is"
            | "it"
            | "as"
            | "at"
            | "by"
            | "or"
            | "be"
            | "do"
            | "no"
            | "so"
            | "we"
            | "he"
            | "me"
            | "my"
            | "up"
            | "if"
            | "an"
            | "us"
            | "am"
            | "go"
            | "the"
            | "and"
            | "for"
            | "not"
            | "are"
            | "was"
            | "you"
            | "can"
            | "all"
            | "one"
            | "our"
            | "out"
            | "has"
            | "had"
            | "but"
            | "its"
            | "too"
            | "how"
            | "who"
            | "why"
            | "now"
            | "see"
            | "may"
            | "any"
            | "off"
            | "did"
            | "way"
    )
}

#[inline]
pub(super) fn is_title_en_word(s: &str) -> bool {
    s.len() >= 2 && s.bytes().next().map(|b| b.is_ascii_uppercase()).unwrap_or(false)
}

#[inline]
pub(super) fn is_en_stopword(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    matches!(
        l.as_str(),
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "you"
            | "can"
            | "will"
            | "all"
            | "one"
            | "our"
            | "out"
            | "into"
            | "over"
            | "then"
            | "than"
            | "when"
            | "what"
            | "which"
            | "also"
            | "some"
            | "more"
            | "most"
            | "very"
            | "just"
            | "only"
            | "such"
    )
}

pub(crate) fn compile_mixed_phrase(
    surface: &str,
    boost: f64,
    lexicon: &Lexicon,
) -> Option<MixedPhrase> {
    let chars: Vec<char> = surface.chars().collect();
    let mut atoms: Vec<MixedAtom> = Vec::new();
    let mut lm_text = String::with_capacity(surface.len());
    let mut has_cjk = false;
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if is_context_space(ch) {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i]
                .iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            atoms.push(MixedAtom::AsciiAlpha(word));
        } else if ch.is_ascii_digit() {
            atoms.push(MixedAtom::Digit(ch));
            i += 1;
        } else if is_opt_mixed_symbol(ch) {
            atoms.push(MixedAtom::OptSymbol(ch));
            i += 1;
        } else if is_cjk_char(ch) {
            has_cjk = true;
            let simp_ch = t2s::to_simplified_char(ch);
            let mut buf = [0u16; 3];
            let cnt = lexicon.char_syllables(simp_ch, &mut buf);
            if cnt == 0 {
                return None;
            }
            atoms.push(MixedAtom::ZhChar(buf, cnt as u8));
            lm_text.push(simp_ch);
            i += 1;
        } else {
            return None;
        }
    }

    if atoms.len() < 2 || atoms.len() > 20 {
        return None;
    }

    Some(MixedPhrase {
        surface: surface.to_string(),
        has_cjk,
        lm_text,
        atoms,
        boost,
    })
}

#[inline]
pub(super) fn is_common_stop_char(ch: char) -> bool {
    matches!(
        ch,
        '的' | '了'
            | '是'
            | '在'
            | '有'
            | '和'
            | '我'
            | '就'
            | '不'
            | '人'
            | '一'
            | '这'
            | '那'
            | '他'
            | '她'
            | '它'
            | '们'
            | '也'
            | '都'
            | '而'
            | '及'
            | '与'
            | '着'
            | '过'
            | '到'
            | '去'
            | '来'
            | '上'
            | '下'
            | '中'
            | '大'
            | '为'
            | '个'
            | '之'
            | '以'
            | '于'
            | '要'
            | '会'
            | '可'
            | '能'
            | '对'
            | '把'
            | '被'
            | '从'
            | '向'
            | '让'
            | '给'
            | '你'
            | '很'
            | '吗'
            | '呢'
            | '吧'
            | '啊'
            | '呀'
            | '哦'
            | '嗯'
    )
}
