use crate::config::{ChannelKind, EngineConfig};
use crate::context::{segment_context_words, ContextIndex, RightContextTargets};
use crate::dict_pack::DictPackIndex;
use crate::lattice::{Lattice, LatticeEdge};
use crate::lexicon::Lexicon;
use crate::lm::{FxHashMap, TrigramLM};
use crate::t2s;
use crate::user_model::UserProfile;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CandidateKind {
    /// Covers the entire remaining input buffer (`consumed_len == lattice.len`).
    Full,
    /// Multi-character word, phrase, number, English word, or symbol prefix (`consumed_len < lattice.len`).
    PrefixWord,
    /// Single character / single syllable / single symbol prefix (for single-char selection & paging).
    SingleChar,
}

impl CandidateKind {
    pub fn label_zh(&self) -> &'static str {
        match self {
            CandidateKind::Full => "整句",
            CandidateKind::PrefixWord => "词",
            CandidateKind::SingleChar => "单字",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SegmentDetail {
    pub raw: String,
    /// Per-syllable raw input slices within this segment (e.g. `["fu", "shu"]` for `复数`,
    /// `["wo", "mw"]` for Shuangpin `我没`, `["z", "d"]` for Jianpin `知道`, `["neon"]` for English).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raw_parts: Vec<String>,
    pub text: String,
    /// Optional display-only surface text differing from committed `text`
    /// (e.g. pronunciation correction hint `"一模（mú）一样"` while committing `"一模一样"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_text: Option<String>,
    pub channel: ChannelKind,
    #[serde(skip)]
    pub syl_ids: Vec<u16>,
    pub lm_score: f64,
    pub char_lm_score: f64,
    pub user_score: f64,
    pub ctx_score: f64,
    pub pack_score: f64,
    pub typo_score: f64,
    pub is_typo: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_abbr: bool,
    pub lex_score: f64,
    pub channel_score: f64,
    pub switch_score: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub text: String,
    /// Optional display-only candidate text (shown in candidate UI, while `text` is committed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_text: Option<String>,
    pub score: f64,
    pub eos_lm_score: f64,
    /// Number of input tokens consumed from the start of the current buffer.
    pub consumed_len: usize,
    pub kind: CandidateKind,
    pub segments: Vec<SegmentDetail>,
}

impl Candidate {
    /// Returns the display string for candidate UIs (falls back to commit `text` when unset).
    #[inline]
    pub fn display_str(&self) -> &str {
        self.display_text.as_deref().unwrap_or(&self.text)
    }
}

/// Initial LM history conditioned on previously committed segments or left context.
#[derive(Debug, Clone)]
pub struct DecoderHistory {
    pub prev2_word: String,
    pub prev1_word: String,
    pub prev2_char: Option<char>,
    pub prev1_char: Option<char>,
    pub prev_channel: Option<ChannelKind>,
}

impl Default for DecoderHistory {
    fn default() -> Self {
        Self {
            prev2_word: "<s>".to_string(),
            prev1_word: "<s>".to_string(),
            prev2_char: None,
            prev1_char: None,
            prev_channel: None,
        }
    }
}

impl DecoderHistory {
    /// Build initial decoder history from already-committed segments in a partial composition,
    /// optionally falling back to a prior `base_left` history when fewer than 2 segments are committed.
    pub fn from_segments(segments: &[SegmentDetail]) -> Self {
        Self::from_segments_with_base(segments, None)
    }

    pub fn from_segments_with_base(
        segments: &[SegmentDetail],
        base: Option<&DecoderHistory>,
    ) -> Self {
        if segments.is_empty() {
            return base.cloned().unwrap_or_default();
        }
        let prev1_word = segments
            .last()
            .map(|s| s.text.clone())
            .unwrap_or_else(|| "<s>".to_string());
        let prev2_word = if segments.len() >= 2 {
            segments[segments.len() - 2].text.clone()
        } else {
            base.map(|b| b.prev1_word.clone())
                .unwrap_or_else(|| "<s>".to_string())
        };
        let prev_channel = segments.last().map(|s| s.channel);

        let mut last_two_chars: Vec<char> = Vec::with_capacity(2);
        for seg in segments.iter().rev() {
            for ch in seg.text.chars().rev() {
                last_two_chars.push(ch);
                if last_two_chars.len() >= 2 {
                    break;
                }
            }
            if last_two_chars.len() >= 2 {
                break;
            }
        }
        let prev1_char = last_two_chars.first().copied();
        let prev2_char = last_two_chars
            .get(1)
            .copied()
            .or_else(|| base.and_then(|b| b.prev1_char));

        Self {
            prev2_word,
            prev1_word,
            prev2_char,
            prev1_char,
            prev_channel,
        }
    }

    /// Build dictionary-segmented decoder history from the last `max_chars` of `left_context`.
    pub fn from_left_context_segmented(
        left_context: &str,
        max_chars: usize,
        lexicon: &Lexicon,
        lm: &TrigramLM,
    ) -> Self {
        let trimmed = left_context.trim_end();
        if trimmed.is_empty() || max_chars == 0 {
            return Self::default();
        }
        let all_chars: Vec<char> = trimmed.chars().collect();
        let start = all_chars.len().saturating_sub(max_chars);
        let tail_str: String = all_chars[start..].iter().collect();
        let norm_tail = t2s::to_simplified(&tail_str);

        let non_ws: Vec<char> = norm_tail
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let prev1_char = non_ws.last().copied();
        let prev2_char = if non_ws.len() >= 2 {
            Some(non_ws[non_ws.len() - 2])
        } else {
            None
        };

        let toks = segment_context_words(&norm_tail, lexicon, lm);
        let prev1_word = toks.last().cloned().unwrap_or_else(|| "<s>".to_string());
        let prev2_word = if toks.len() >= 2 {
            toks[toks.len() - 2].clone()
        } else {
            "<s>".to_string()
        };

        Self {
            prev2_word,
            prev1_word,
            prev2_char,
            prev1_char,
            prev_channel: None,
        }
    }

    /// Lightweight fallback without lexicon (kept for convenience).
    pub fn from_left_context(left_context: &str) -> Self {
        let trimmed = left_context.trim();
        if trimmed.is_empty() {
            return Self::default();
        }
        let norm = t2s::to_simplified(trimmed);
        let chars: Vec<char> = norm.chars().collect();
        let n = chars.len();
        let prev1_char = Some(chars[n - 1]);
        let prev2_char = if n >= 2 { Some(chars[n - 2]) } else { None };

        let mut toks: Vec<String> = Vec::new();
        let mut buf = String::new();
        for &ch in &chars {
            if ch.is_whitespace() {
                if !buf.is_empty() {
                    toks.push(std::mem::take(&mut buf));
                }
            } else if "，。？！；：、,.?!;:()（）\"\"''《》".contains(ch) {
                if !buf.is_empty() {
                    toks.push(std::mem::take(&mut buf));
                }
                toks.push(ch.to_string());
            } else {
                buf.push(ch);
            }
        }
        if !buf.is_empty() {
            toks.push(buf);
        }

        let prev1_word = toks.last().cloned().unwrap_or_else(|| "<s>".to_string());
        let prev2_word = if toks.len() >= 2 {
            toks[toks.len() - 2].clone()
        } else {
            "<s>".to_string()
        };

        Self {
            prev2_word,
            prev1_word,
            prev2_char,
            prev1_char,
            prev_channel: None,
        }
    }

    pub(crate) fn resolve_ids(
        &self,
        lm: &TrigramLM,
        char_lm: Option<&TrigramLM>,
    ) -> (u32, u32, u32, u32) {
        let bos = lm.bos_id();
        let prev2 = if self.prev2_word == "<s>" {
            bos
        } else {
            lm.get_id(&self.prev2_word)
        };
        let prev1 = if self.prev1_word == "<s>" {
            bos
        } else {
            lm.get_id(&self.prev1_word)
        };

        let (cprev2, cprev1) = match char_lm {
            Some(clm) => {
                let cbos = clm.bos_id();
                let mut buf = [0u8; 4];
                let c2 = match self.prev2_char {
                    Some(c) => clm.get_id(c.encode_utf8(&mut buf)),
                    None => cbos,
                };
                let c1 = match self.prev1_char {
                    Some(c) => clm.get_id(c.encode_utf8(&mut buf)),
                    None => cbos,
                };
                (c2, c1)
            }
            None => (0, 0),
        };
        (prev2, prev1, cprev2, cprev1)
    }
}

/// Compact zero-allocation POD node stored in a flat backpointer arena during beam search.
#[derive(Debug, Clone, Copy)]
struct BeamNode {
    score: f64,
    prev2: u32,
    prev1: u32,
    cprev2: u32,
    cprev1: u32,
    prev2_char: char,
    last_char: char,
    prev_channel: Option<ChannelKind>,
    parent: u32,
    edge_pos: u32,
    edge_idx: u32,
}

const ROOT_PARENT: u32 = u32::MAX;

type StateKey = (u32, u32, u32, u32, Option<ChannelKind>);

/// Precomputed position-local metadata for an edge so we never recompute unigram priors,
/// channel/lex/context scores, or user-dictionary membership inside the inner beam loop.
struct EdgeMeta {
    word_uni_prob: f64,
    static_score: f64,
    has_user_entry: bool,
    user_phrase_bonus: f64,
    is_subspan: bool,
    user_scale: f64,
    ctx_override_scale: f64,
    jp_sp_collision: bool,
    is_letter_mapped_sym: bool,
    first_char: char,
    second_last_char: char,
    last_char: char,
    is_zh_channel: bool,
}

#[inline]
fn reading_user_scale(reading_log_prob: f64) -> f64 {
    if reading_log_prob < 0.0 {
        (0.5 * reading_log_prob).exp()
    } else {
        1.0
    }
}

/// Prevent short 2-key Jianpin (`其他`) when Shuangpin is active, 2-letter English (`UI`/`Go`),
/// raw Symbol commits, and hard physical typo edges (`dazi`->`都爱` / `dzai`->`打字`) from stacking
/// excessive user-LM boost and hijacking exact matches.
#[inline]
fn edge_user_scale(edge: &LatticeEdge, is_sp_active: bool, _is_full_input: bool) -> f64 {
    let ch_scale = match edge.channel {
        ChannelKind::Jianpin => {
            if is_sp_active && edge.text.chars().count() <= 2 {
                0.45
            } else {
                0.85
            }
        }
        ChannelKind::English if edge.text.len() <= 2 => 0.35,
        ChannelKind::Symbol => 0.55,
        _ => 1.0,
    };
    let typo_scale = if edge.is_typo {
        0.15
    } else if edge.is_abbr {
        0.55
    } else {
        1.0
    };
    ch_scale * reading_user_scale(edge.reading_log_prob) * typo_scale
}

/// Attenuate dictionary-pack boost on words that already have very high base-LM frequency
/// (e.g. everyday words like `协议`/`公司`/`市场` bundled inside a domain pack) so they do
/// not hijack unrelated homophonic phrases, while preserving full boost for OOV and
/// genuinely domain-specific terms.
#[inline]
fn effective_pack_boost(
    edge: &LatticeEdge,
    raw_pack_boost: f64,
    lm_uni_count: f64,
    is_full_input: bool,
    is_sp_active: bool,
) -> f64 {
    if raw_pack_boost <= 0.0 {
        return 0.0;
    }
    match edge.channel {
        ChannelKind::Shuangpin | ChannelKind::Quanpin if edge.text.chars().count() >= 2 => {
            if lm_uni_count <= 500.0 {
                raw_pack_boost
            } else {
                let t = ((lm_uni_count.ln() - 500.0_f64.ln())
                    / (50_000.0_f64.ln() - 500.0_f64.ln()))
                .clamp(0.0, 1.0);
                raw_pack_boost * (1.0 - 0.80 * t)
            }
        }
        ChannelKind::Jianpin => {
            if lm_uni_count <= 500.0 {
                if is_full_input || !is_sp_active {
                    raw_pack_boost * 1.45
                } else {
                    raw_pack_boost
                }
            } else {
                let t = ((lm_uni_count.ln() - 500.0_f64.ln())
                    / (50_000.0_f64.ln() - 500.0_f64.ln()))
                .clamp(0.0, 1.0);
                raw_pack_boost * (1.0 - 0.75 * t)
            }
        }
        _ => raw_pack_boost,
    }
}

/// Bounded OOV LM compensation for multi-char Chinese terms explicitly present in an active
/// dictionary pack or learned into `user_profile.zh_words`, offsetting their static-corpus UNK
/// deficit without affecting base-dictionary words or sub-span Jianpin hijacking.
#[inline]
fn oov_domain_lm_comp(
    edge: &LatticeEdge,
    lm_uni_count: f64,
    raw_pack_boost: f64,
    user_phrase_bonus: f64,
    is_full_input: bool,
    is_sp_active: bool,
) -> f64 {
    if lm_uni_count > 0.0
        || edge.is_typo
        || !is_zh_channel(edge.channel)
        || edge.text.chars().count() < 2
        || (raw_pack_boost <= 0.0 && user_phrase_bonus <= 0.0)
    {
        return 0.0;
    }
    let base = match edge.channel {
        ChannelKind::Jianpin if is_sp_active && !is_full_input && edge.text.chars().count() <= 2 => {
            0.8
        }
        ChannelKind::Jianpin => 3.2,
        // Avoid double-counting auto-learned 2-char OOV `zh_words` on sub-spans (already boosted
        // by `UserProfile`) so accidental 2-char OOV commits (`是刷`) cannot hijack cohesive phrases,
        // while keeping full OOV compensation for full-input matches, 3+ char phrases, and dict packs.
        _ if !is_full_input && raw_pack_boost <= 0.0 && edge.text.chars().count() <= 2 => 0.0,
        _ => 2.4,
    };
    let ref_boost = if edge.channel == ChannelKind::Jianpin {
        0.90
    } else {
        1.80
    };
    let scale = if user_phrase_bonus > 0.0 {
        1.0
    } else {
        (raw_pack_boost / ref_boost).clamp(0.0, 1.0)
    };
    base * scale
}

/// Attenuate custom `zh_words` phrase bonus on sub-spans that are already well-attested
/// high-frequency base-corpus words (e.g. `有一` with `lm_uni_count >= 500`), so an
/// accidentally auto-learned common sub-word cannot hijack cohesive longer dictionary words
/// (`有一种`), while preserving full boost for OOV / rare personal words (`徐支`, `未审先知`)
/// and exact full-input matches.
#[inline]
fn effective_user_phrase_bonus(raw_phrase_bonus: f64, lm_uni_count: f64, is_subspan: bool) -> f64 {
    if raw_phrase_bonus <= 0.0 || !is_subspan || lm_uni_count <= 200.0 {
        return raw_phrase_bonus;
    }
    let t = ((lm_uni_count - 200.0) / 300.0).clamp(0.0, 1.0);
    raw_phrase_bonus * (1.0 - t)
}

/// IDF-weighted single-char context boost: when a rare/salient Chinese character appears in
/// screen or surrounding context (`protected_chars`), lift it smoothly without boosting
/// ubiquitous everyday characters (`的`/`了`/`是`/`把`/`斯`).
/// Only applies to standalone single-syllable inputs (`is_full_input == true`) or single-char
/// prefix paging, never to single-char sub-spans inside multi-syllable words (otherwise two
/// unrelated screen chars like `少`+`饭` or `解`+`吃` stack and hijack cohesive dictionary words
/// like `烧饭` or `劫持`).
#[inline]
fn single_char_ctx_boost(
    ctx: &ContextIndex,
    edge: &LatticeEdge,
    lm_uni_count: f64,
    max_boost: f64,
    is_full_input: bool,
) -> f64 {
    if !is_full_input || edge.is_typo || !is_zh_channel(edge.channel) || max_boost <= 0.0 {
        return 0.0;
    }
    let mut chars = edge.text.chars();
    let Some(ch) = chars.next() else {
        return 0.0;
    };
    if chars.next().is_some() || !ctx.protected_chars.contains(&ch) || lm_uni_count >= 20_000.0 {
        return 0.0;
    }
    let idf = ((20_000.0 / lm_uni_count.max(10.0)).ln() / (20_000.0_f64 / 10.0).ln()).clamp(0.0, 1.0);
    (9.2 * idf.sqrt()).min(max_boost * 0.78)
}

/// Dampen page context and dictionary-pack boosts on hard typo edges so hotwords / domain
/// terms cannot cancel out typo penalties and hijack valid exact typing, while still breaking
/// ties between competing typo candidates.
#[inline]
fn typo_external_boost_scale(edge: &LatticeEdge) -> f64 {
    if edge.is_typo {
        0.25
    } else if edge.is_abbr {
        0.65
    } else {
        1.0
    }
}

/// Fast O(1) check whether a 2-key ASCII string forms a valid syllable pair in the active
/// Shuangpin config (used by `score_prefix_edge` where no precomputed `Lattice` is passed).
#[inline]
fn is_sp_pair_in_config(config: &EngineConfig, raw_slice: &str) -> bool {
    if raw_slice.len() != 2 {
        return false;
    }
    let bytes = raw_slice.as_bytes();
    let c0 = (bytes[0] as char).to_ascii_lowercase();
    let c1 = (bytes[1] as char).to_ascii_lowercase();
    if !c0.is_ascii_lowercase() || !c1.is_ascii_lowercase() {
        return false;
    }
    let sp = config.active_shuangpin();
    let lower = [c0 as u8, c1 as u8];
    let lower_str = std::str::from_utf8(&lower).unwrap_or("");
    sp.zero_initial.contains_key(lower_str)
        || (sp.initials.contains_key(&c0) && sp.finals.contains_key(&c1))
}

/// Principled class-conditional emission adjustment `log P(w | <ENG>/<NUM>/<SYM>)` missing from
/// class-based 3-gram LMs: `<ENG>` / `<NUM>` aggregate the entire class probability mass into a
/// single LM + char-LM token, so unboosted lowercase English words (`asb`/`mega`/`veto`/`culm`)
/// and letter-mapped numbers (`ytyr->6564`, `qihc->18号`) otherwise undercut valid Chinese words.
#[allow(clippy::too_many_arguments)]
#[inline]
fn edge_class_emission_adj(
    edge: &LatticeEdge,
    n: usize,
    is_full_input: bool,
    is_letter_mapped_num: bool,
    is_letter_mapped_sym: bool,
    ctx_direct: f64,
    raw_pack_direct: f64,
    has_user_entry: bool,
    code_pref_direct: f64,
    ctx_user_override_scale: f64,
) -> f64 {
    if edge.channel == ChannelKind::English {
        let has_explicit_upper = edge.text.chars().any(|c| c.is_ascii_uppercase());
        if edge.is_typo {
            // Full-input English typos (e.g. `rsut -> rust`) already pay `edge.typo_score`;
            // only add the strong class-emission penalty on sub-spans to prevent mid-sentence
            // English typo splices from hijacking Chinese.
            if is_full_input {
                0.0
            } else {
                -6.2
            }
        } else if !is_full_input {
            let has_external_boost =
                ctx_direct > 0.0 || raw_pack_direct > 0.0 || has_user_entry || code_pref_direct > 0.0;
            if !has_explicit_upper && !has_external_boost {
                -3.2
            } else {
                0.0
            }
        } else if !has_explicit_upper && ctx_direct <= 0.0 && raw_pack_direct <= 0.0 {
            // Even on full-input English, lowercase words without explicit casing or context/pack
            // backing must pay an emission cost so `<ENG>` cannot override Chinese words/Jianpin
            // solely via single-token class probability. Strong competing Chinese `code_prefs`
            // (indicated by `ctx_user_override_scale < 1.0`) smoothly deepen this offset.
            let base_cost = if code_pref_direct > 0.0 { -1.6 } else { -3.2 };
            let override_extra = if ctx_user_override_scale < 0.99 {
                -4.8 * (1.0 - ctx_user_override_scale)
            } else {
                0.0
            };
            base_cost + override_extra
        } else {
            0.0
        }
    } else if is_letter_mapped_num {
        if !is_full_input {
            -5.6
        } else if ctx_direct <= 0.0 && raw_pack_direct <= 0.0 {
            // Mild penalty on full-input letter-mapped numbers so pure digits (`qwer -> 1234`,
            // `wpwy -> 2026`) still beat typo guesses (`味儿`) while exact Chinese words win via
            // the post-beam invariant below.
            -1.2
        } else {
            0.0
        }
    } else if is_letter_mapped_sym && n >= 2 {
        if edge.start == 0 {
            -6.5
        } else {
            -2.2
        }
    } else {
        0.0
    }
}

/// Keystroke-conditioned selection preference boost (`raw_code` -> `word`, e.g. `yg` -> `应该`),
/// with full strength on exact whole-input matches and strong attenuation on 2-key Jianpin / short-EN
/// sub-spans when Shuangpin is active so a 2-key preference (`qt`->`其他`) cannot hijack a 4-key
/// Shuangpin word (`qtui`->`确实`).
///
/// For single-character full-input Chinese selections, smoothly interpolates the ceiling from
/// rare characters (`lm_uni_count <= 2_000`, cap `9.5`, keeping `si` -> `嘶` intact) down to
/// ubiquitous high-frequency characters (`lm_uni_count >= 50_000`, like `吧`/`有`/`在`/`是`/`还`),
/// preventing raw keystroke volume from creating a runaway Matthew effect over 3-gram context.
#[allow(clippy::too_many_arguments)]
#[inline]
fn edge_code_pref_score(
    up: &UserProfile,
    edge: &LatticeEdge,
    raw_slice: &str,
    is_full_input: bool,
    is_sp_active: bool,
    jp_sp_collision: bool,
    lm_uni_count: f64,
    has_left_ctx: bool,
    now_ts: u64,
) -> f64 {
    if up.code_prefs.is_empty()
        || edge.is_typo
        || matches!(edge.channel, ChannelKind::Symbol | ChannelKind::Raw)
        || raw_slice.len() < 2
    {
        return 0.0;
    }
    let is_single_zh_full = is_full_input
        && edge.text.chars().count() == 1
        && matches!(edge.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin);
    let raw_cp = if edge.channel == ChannelKind::English {
        let lower = edge.text.to_ascii_lowercase();
        up.code_pref_boost(raw_slice, &lower, now_ts, 3.2, 5.5)
    } else if is_single_zh_full {
        let freq_t = if lm_uni_count <= 2_000.0 {
            0.0
        } else {
            ((lm_uni_count.ln() - 2_000.0_f64.ln())
                / (50_000.0_f64.ln() - 2_000.0_f64.ln()))
            .clamp(0.0, 1.0)
        };
        let (hf_weight, hf_cap) = if has_left_ctx {
            (1.6, 2.4)
        } else {
            (2.4, 4.2)
        };
        let w = 5.0 + (hf_weight - 5.0) * freq_t;
        let cap = 9.5 + (hf_cap - 9.5) * freq_t;
        up.code_pref_boost(raw_slice, &edge.text, now_ts, w, cap)
    } else if is_full_input && !edge.is_abbr {
        // Exact whole-input multi-char Chinese selection (e.g. `jimidou` -> `基米斗`) needs
        // enough headroom beyond 2 commits so repeated user choices can always overcome a
        // competing page-context homophone (`基米豆`), while sub-spans stay strictly capped.
        up.code_pref_boost(raw_slice, &edge.text, now_ts, 3.2, 12.0)
    } else {
        up.code_pref_boost(raw_slice, &edge.text, now_ts, 3.2, 5.5)
    };
    if raw_cp <= 0.0 {
        return 0.0;
    }
    let scale = if is_full_input {
        1.0
    } else {
        match edge.channel {
            // When Shuangpin is active & the 2-key Jianpin collides with a Shuangpin syllable,
            // block code_prefs on sub-spans (`qtui` -> `确实`). When Shuangpin is inactive or
            // non-colliding (`nisj` -> `你神经`, `buyg` -> `不应该`), allow sub-span preference.
            ChannelKind::Jianpin if edge.text.chars().count() <= 2 && jp_sp_collision => 0.0,
            ChannelKind::Jianpin if !is_sp_active => 0.65,
            ChannelKind::Jianpin => 0.35,
            ChannelKind::English if edge.text.len() <= 2 => 0.0,
            _ if edge.text.chars().count() == 1 => 0.0,
            // Non-Jianpin multi-char sub-spans (`一个`, `数据`) already receive personalized unigram
            // & bigram/trigram boosts from `UserProfile`; stacking `code_prefs` on top of sub-spans
            // double-counts frequent sub-words and causes split paths (`早+一个`, `加+数据`) to
            // hijack full dictionary words (`造一个`, `假数据`).
            _ => 0.0,
        }
    };
    raw_cp * scale * reading_user_scale(edge.reading_log_prob)
}

/// Channel switch penalty: penalize mixing Shuangpin-colliding 2-key `Jianpin` with `Shuangpin`
/// mid-word (e.g. `gj[jianpin] + le[shuangpin]` -> `感觉了` hijacking `干了`), while allowing
/// natural Quanpin+Jianpin mixing when Shuangpin is disabled (`nisj` -> `你神经`) and non-colliding
/// Jianpin (`buyg` -> `不应该`, where `yg` is not a valid Shuangpin pair).
#[inline]
fn sp_qp_splice_penalty(config: &EngineConfig) -> f64 {
    let base_pen = config.decoder.switch_penalty;
    let gap = (config.channels.shuangpin.weight - config.channels.quanpin.weight).max(0.0);
    // Prevent splitting a Quanpin word into Quanpin + a 2-key shared syllable in Shuangpin
    // (e.g. `shitu` -> `是(QP)+土(SP)`) from profiting off the Shuangpin-over-Quanpin per-key
    // weight advantage (`2 * (sp_weight - qp_weight)`).
    (base_pen + 2.0 * gap + 0.6).max(base_pen + 1.5)
}

#[inline]
fn channel_switch_score(
    prev: Option<ChannelKind>,
    curr: ChannelKind,
    base_pen: f64,
    sp_qp_splice_pen: f64,
    is_sp_active: bool,
    curr_jp_sp_collision: bool,
    curr_is_letter_mapped_sym: bool,
) -> f64 {
    match prev {
        Some(pch) if pch != curr => {
            let is_jp_zh_splice = (pch == ChannelKind::Jianpin
                && matches!(curr, ChannelKind::Shuangpin | ChannelKind::Quanpin))
                || (curr == ChannelKind::Jianpin
                    && matches!(pch, ChannelKind::Shuangpin | ChannelKind::Quanpin));
            let is_sp_qp_splice = (pch == ChannelKind::Shuangpin && curr == ChannelKind::Quanpin)
                || (pch == ChannelKind::Quanpin && curr == ChannelKind::Shuangpin);
            if is_jp_zh_splice {
                if !is_sp_active {
                    // Pure Quanpin + Jianpin mode: allow seamless Quanpin/Jianpin mixing
                    -base_pen * 0.5
                } else if curr == ChannelKind::Jianpin && !curr_jp_sp_collision {
                    // Non-colliding Jianpin after Shuangpin (e.g. `bu` + `yg` -> `不应该`)
                    -base_pen
                } else {
                    -(base_pen + 4.5)
                }
            } else if is_sp_qp_splice {
                -sp_qp_splice_pen
            } else if curr_is_letter_mapped_sym && pch == ChannelKind::Quanpin {
                // Prevent letter-mapped symbols (`n -> ，`, `m -> ？`) from splitting trailing
                // letters off Quanpin syllables (`faban -> fa+ba+，`, `lin -> li+，`, `dun -> du+，`).
                -(base_pen + 3.0)
            } else if curr_is_letter_mapped_sym && pch == ChannelKind::Number {
                // Prevent `1m -> 1？` when typing alphanumeric units/codes (`1M`).
                -(base_pen + 3.5)
            } else {
                -base_pen
            }
        }
        // Gentle word-boundary segmentation penalty between consecutive same-channel Chinese
        // words (`留`+`长`, `一次`+`行`, `密码`+`况`, `选`+`的事`, `放`+`饭`+`了`): keeps all
        // 1-edge words (`先` vs `西安`, `实测`, `时候`, `srf`) completely unbiased while favoring
        // cohesive multi-character dictionary words over fragmented splits!
        Some(pch)
            if pch == curr && matches!(curr, ChannelKind::Shuangpin | ChannelKind::Quanpin) =>
        {
            -0.30
        }
        _ => 0.0,
    }
}

/// Dampen page char-bigram / char-trigram context boosts on 2-char Jianpin edges when Shuangpin
/// is active so 2-key Jianpin cannot override Shuangpin priority on common words appearing on the page.
#[inline]
fn jianpin_ctx_ngram_scale(edge: &LatticeEdge, is_sp_active: bool) -> f64 {
    if is_sp_active && edge.channel == ChannelKind::Jianpin && edge.text.chars().count() <= 2 {
        0.30
    } else {
        1.0
    }
}

#[inline]
fn score_page_char_ngrams(
    ctx: &ContextIndex,
    prev2: char,
    prev1: char,
    edge_text: &str,
    channel: ChannelKind,
    is_letter_mapped_sym: bool,
) -> f64 {
    if channel == ChannelKind::Raw
        || (ctx.page_char_trigrams.is_empty() && ctx.page_char_bigrams.is_empty())
    {
        return 0.0;
    }
    // Only true punctuation keys (`;`, `,`, `.`, etc.) receive the strong +14..+15.5 symbol-key
    // disambiguation boost; ASCII-letter-mapped symbols (`n -> ，`, `m -> ？`) use regular mild
    // n-gram credit capped at 2.2 so polluted page text (`，3`) cannot hijack valid syllables (`ne -> 呢`).
    let is_sym = channel == ChannelKind::Symbol && !is_letter_mapped_sym;
    let is_en = channel == ChannelKind::English;
    let is_short_en = is_en && edge_text.len() <= 2;
    // Do not let raw/English ASCII context (`vl`) snowball page char trigrams across
    // the script boundary onto a following Chinese edge (`了之后`).
    let (mut p2, mut p1) = if is_zh_channel(channel) && prev1.is_ascii_alphanumeric() {
        ('\0', '\0')
    } else {
        (prev2, prev1)
    };
    let mut sum = 0.0;
    let mut non_space_idx = 0usize;
    for ch in edge_text.chars() {
        if crate::context::is_context_space(ch) {
            continue;
        }
        if is_short_en || (is_en && non_space_idx >= 1) {
            if p2 != '\0' && p1 != '\0' {
                sum += ctx.page_char_trigram_only_boost(p2, p1, ch);
            }
        } else {
            sum += ctx.page_char_ngram_boost(p2, p1, ch, is_sym);
        }
        p2 = p1;
        p1 = ch;
        non_space_idx += 1;
    }
    if is_sym {
        sum.min(15.5)
    } else if is_letter_mapped_sym {
        sum.min(2.2)
    } else {
        sum
    }
}

#[inline]
fn advance_last_two_chars(prev1: char, edge_text: &str) -> (char, char) {
    let mut p2 = '\0';
    let mut p1 = prev1;
    let mut count = 0usize;
    for ch in edge_text.chars() {
        if crate::context::is_context_space(ch) {
            continue;
        }
        p2 = p1;
        p1 = ch;
        count += 1;
    }
    if count == 0 {
        ('\0', prev1)
    } else {
        (p2, p1)
    }
}

#[inline]
fn is_zh_channel(ch: ChannelKind) -> bool {
    matches!(
        ch,
        ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
    )
}

#[inline]
fn edge_channel_score_with_len(
    edge: &LatticeEdge,
    span_len: usize,
    config: &EngineConfig,
    is_sp_active: bool,
) -> f64 {
    let span_len = span_len as f64;
    let base = match edge.channel {
        ChannelKind::Raw => {
            config.decoder.raw_char_penalty * span_len + config.decoder.raw_edge_bias
        }
        other => config
            .channels
            .get(other)
            .map(|ch_cfg| ch_cfg.weight * span_len + ch_cfg.edge_bias)
            .unwrap_or(0.0),
    };
    // In pure Quanpin+Jianpin mode (Shuangpin disabled), compensate exact Jianpin edges for
    // paying multi-character char-LM costs so natural Quanpin+Jianpin (`nisj -> 你神经`) beats
    // hard Quanpin typo guesses (`你死`/`泥塑`) while staying clearly below exact full Quanpin.
    if !is_sp_active && !edge.is_typo && edge.channel == ChannelKind::Jianpin {
        base + 0.9 * span_len.min(4.0)
    } else {
        base
    }
}

#[inline]
fn edge_channel_score(edge: &LatticeEdge, config: &EngineConfig, is_sp_active: bool) -> f64 {
    edge_channel_score_with_len(edge, edge.end - edge.start, config, is_sp_active)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn score_user_boost(
    up: &UserProfile,
    edge: &LatticeEdge,
    prev2: &str,
    prev1: &str,
    config: &EngineConfig,
    now_ts: u64,
    phrase_bonus: f64,
    is_subspan: bool,
) -> f64 {
    if edge.channel == ChannelKind::English {
        let lower = edge.text.to_ascii_lowercase();
        up.score_boost_with_phrase(
            prev2,
            prev1,
            &lower,
            now_ts,
            config.user_model.uni_weight,
            config.user_model.bi_weight,
            config.user_model.tri_weight,
            config.user_model.max_boost,
            0.0,
            is_subspan,
        )
    } else {
        up.score_boost_with_phrase(
            prev2,
            prev1,
            &edge.text,
            now_ts,
            config.user_model.uni_weight,
            config.user_model.bi_weight,
            config.user_model.tri_weight,
            config.user_model.max_boost,
            phrase_bonus,
            is_subspan,
        )
    }
}

struct DecodeCtx<'a> {
    config: &'a EngineConfig,
    lm: &'a TrigramLM,
    char_lm: Option<&'a TrigramLM>,
    use_char_lm: bool,
    lexicon: Option<&'a Lexicon>,
    active_user: Option<&'a UserProfile>,
    active_ctx: Option<&'a ContextIndex>,
    active_packs: Option<&'a DictPackIndex>,
    now_ts: u64,
}

/// Penalty applied when consecutive non-typo Shuangpin/Quanpin segments combine into a known
/// base-lexicon multi-char word using a non-standard reading (e.g. `联(lian)+系(ji)` for `联系`
/// `[lian xi]`, or `列(lie)+车(ju)` for `列车` `[lie che]`). Prevents cross-reading N-gram leakage
/// from hijacking exact-reading dictionary words (`联机`, `列举`) while keeping mispronounced forms
/// accessible (with reading annotations) at a lower rank when no exact word fits better.
const CROSS_SEG_MISPRONUNCIATION_PENALTY: f64 = -4.2;

#[inline]
fn is_reading_check_eligible(channel: ChannelKind, is_typo: bool, is_abbr: bool, text: &str, syl_len: usize) -> bool {
    matches!(channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
        && !is_typo
        && !is_abbr
        && syl_len > 0
        && text.chars().count() == syl_len
}

/// Zero-allocation-fast-path cross-segment mispronunciation check with a per-decode cache so
/// repeated beam histories sharing the same surface/syllable suffix only hit `Lexicon` once.
fn check_cross_seg_mismatch_penalty(
    prior_parts: &[(&str, &[u16])],
    edge_text: &str,
    edge_syls: &[u16],
    dctx: &DecodeCtx<'_>,
    cache: &mut FxHashMap<u64, bool>,
) -> f64 {
    let Some(lex) = dctx.lexicon else {
        return 0.0;
    };
    if prior_parts.is_empty() {
        return 0.0;
    }
    let mut text_buf = [0u8; 32];
    let mut syl_buf = [0u16; 6];
    let mut total_chars = edge_syls.len();
    for back in 0..prior_parts.len() {
        total_chars += prior_parts[back].1.len();
        if total_chars > 4 {
            break;
        }
        if total_chars < 2 {
            continue;
        }
        let mut tlen = 0usize;
        let mut slen = 0usize;
        let mut overflow = false;
        for &(ptxt, psyls) in prior_parts[..=back].iter().rev() {
            let pb = ptxt.as_bytes();
            if tlen + pb.len() > text_buf.len() || slen + psyls.len() > syl_buf.len() {
                overflow = true;
                break;
            }
            text_buf[tlen..tlen + pb.len()].copy_from_slice(pb);
            tlen += pb.len();
            syl_buf[slen..slen + psyls.len()].copy_from_slice(psyls);
            slen += psyls.len();
        }
        let eb = edge_text.as_bytes();
        if overflow || tlen + eb.len() > text_buf.len() || slen + edge_syls.len() > syl_buf.len() {
            break;
        }
        text_buf[tlen..tlen + eb.len()].copy_from_slice(eb);
        tlen += eb.len();
        syl_buf[slen..slen + edge_syls.len()].copy_from_slice(edge_syls);
        slen += edge_syls.len();

        // Fast FNV-1a 64-bit hash over (text_bytes, 0xFF, syl_ids)
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in &text_buf[..tlen] {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
        for &sid in &syl_buf[..slen] {
            h ^= sid as u64;
            h = h.wrapping_mul(0x100000001b3);
        }

        if let Some(&is_mismatch) = cache.get(&h) {
            if is_mismatch {
                return CROSS_SEG_MISPRONUNCIATION_PENALTY;
            }
            continue;
        }

        let combined_text = match std::str::from_utf8(&text_buf[..tlen]) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let combined_syls = &syl_buf[..slen];
        let pack_approves = dctx
            .active_packs
            .map(|p| p.approves_standard_reading(combined_text, combined_syls))
            .unwrap_or(false);
        let is_mismatch = !pack_approves
            && lex
                .standard_reading_mismatch(combined_text, combined_syls)
                .is_some();
        cache.insert(h, is_mismatch);
        if is_mismatch {
            return CROSS_SEG_MISPRONUNCIATION_PENALTY;
        }
    }
    0.0
}

fn beam_cross_seg_mispronunciation_penalty(
    parent_idx: u32,
    edge: &LatticeEdge,
    arena: &[BeamNode],
    lattice: &Lattice,
    dctx: &DecodeCtx<'_>,
    cache: &mut FxHashMap<u64, bool>,
) -> f64 {
    if dctx.lexicon.is_none()
        || !is_reading_check_eligible(
            edge.channel,
            edge.is_typo,
            edge.is_abbr,
            &edge.text,
            edge.syl_ids.len(),
        )
    {
        return 0.0;
    }
    let mut prior_buf: [(&str, &[u16]); 3] = [("", &[]); 3];
    let mut prior_len = 0usize;
    let mut total_chars = edge.syl_ids.len();
    let mut cur_idx = parent_idx;
    while cur_idx != ROOT_PARENT && prior_len < 3 {
        let node = arena[cur_idx as usize];
        if node.parent == ROOT_PARENT {
            break;
        }
        let pedge = &lattice.edges_from[node.edge_pos as usize][node.edge_idx as usize];
        if pedge.is_separator() {
            cur_idx = node.parent;
            continue;
        }
        if !is_reading_check_eligible(
            pedge.channel,
            pedge.is_typo,
            pedge.is_abbr,
            &pedge.text,
            pedge.syl_ids.len(),
        ) {
            break;
        }
        total_chars += pedge.syl_ids.len();
        if total_chars > 4 {
            break;
        }
        prior_buf[prior_len] = (pedge.text.as_str(), pedge.syl_ids.as_slice());
        prior_len += 1;
        cur_idx = node.parent;
    }
    check_cross_seg_mismatch_penalty(
        &prior_buf[..prior_len],
        &edge.text,
        &edge.syl_ids,
        dctx,
        cache,
    )
}

/// Score a single `LatticeEdge` starting from a given `DecoderHistory` (used for prefix & single-char ranking).
#[allow(clippy::too_many_arguments)]
pub fn score_prefix_edge(
    edge: &LatticeEdge,
    raw_label: String,
    lattice_len: usize,
    history: &DecoderHistory,
    config: &EngineConfig,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    user_profile: Option<&UserProfile>,
    context_index: Option<&ContextIndex>,
    dict_packs: Option<&DictPackIndex>,
    now_ts: u64,
) -> (f64, SegmentDetail) {
    let (prev2, prev1, cprev2, cprev1) = history.resolve_ids(lm, char_lm);
    let use_char_lm = char_lm.is_some() && config.decoder.char_lm_weight > 0.0;
    let active_user = if config.user_model.enabled {
        user_profile.filter(|u| !u.is_empty())
    } else {
        None
    };

    let lm_uni_count = lm.unigram_count_id(edge.lm_token_id);
    let lm_score =
        config.decoder.lm_weight * lm.log_prob_id(edge.lm_token_id, &edge.lm_token, prev2, prev1);

    let char_lm_score = if use_char_lm {
        let clm = char_lm.unwrap();
        let mut cp2 = cprev2;
        let mut cp1 = cprev1;
        let mut sum_lp = 0.0;
        for &cid in &edge.char_lm_ids {
            sum_lp += clm.log_prob_id(cid, "", cp2, cp1);
            cp2 = cp1;
            cp1 = cid;
        }
        config.decoder.char_lm_weight * sum_lp
    } else {
        0.0
    };

    let is_sp_active = config.channels.is_enabled(ChannelKind::Shuangpin)
        && !config.active_shuangpin().initials.is_empty();
    let is_full_input = edge.start == 0 && edge.end == lattice_len;
    let is_subspan = !is_full_input && edge.channel != ChannelKind::Jianpin;
    let is_letter_mapped_sym = edge.channel == ChannelKind::Symbol
        && !raw_label.is_empty()
        && raw_label.chars().all(|c| c.is_ascii_alphabetic());

    let raw_user_phrase_bonus = match active_user {
        Some(up) if edge.channel != ChannelKind::English => {
            up.zh_word_phrase_bonus(&edge.text, now_ts)
        }
        _ => 0.0,
    };
    let user_phrase_bonus =
        effective_user_phrase_bonus(raw_user_phrase_bonus, lm_uni_count, is_subspan);
    let jp_sp_collision = is_sp_active
        && edge.channel == ChannelKind::Jianpin
        && (edge.end - edge.start) == 2
        && is_sp_pair_in_config(config, &raw_label);
    let has_left_ctx = history.prev1_char.is_some();
    let user_score = if let Some(up) = active_user {
        let raw_usr = score_user_boost(
            up,
            edge,
            &history.prev2_word,
            &history.prev1_word,
            config,
            now_ts,
            user_phrase_bonus,
            is_subspan,
        );
        let cp_usr = edge_code_pref_score(
            up,
            edge,
            &raw_label,
            is_full_input,
            is_sp_active,
            jp_sp_collision,
            lm_uni_count,
            has_left_ctx,
            now_ts,
        );
        raw_usr * edge_user_scale(edge, is_sp_active, is_full_input) + cp_usr
    } else {
        0.0
    };

    let typo_ext_scale = typo_external_boost_scale(edge);
    let ctx_score = if config.context.enabled {
        if let Some(ctx) = context_index {
            let direct = (ctx.edge_boost(&edge.text, edge.channel, config.context.max_boost_per_edge)
                + single_char_ctx_boost(ctx, edge, lm_uni_count, config.context.max_boost_per_edge, true))
                * typo_ext_scale;
            let jp_ng_scale = jianpin_ctx_ngram_scale(edge, is_sp_active) * typo_ext_scale;
            let bi = if is_zh_channel(edge.channel) {
                if let (Some(pc), Some(fc)) = (history.prev1_char, edge.text.chars().next()) {
                    ctx.char_bigram_boost(pc, fc) * jp_ng_scale
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let page_3g = score_page_char_ngrams(
                ctx,
                history.prev2_char.unwrap_or('\0'),
                history.prev1_char.unwrap_or('\0'),
                &edge.text,
                edge.channel,
                is_letter_mapped_sym,
            ) * jp_ng_scale;
            (direct + bi + page_3g).min(config.context.max_boost_per_edge + 6.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let raw_pack_boost = if config.dict_packs.enabled {
        dict_packs
            .map(|p| {
                p.edge_boost_for_reading(
                    &edge.text,
                    &edge.syl_ids,
                    edge.channel,
                    config.dict_packs.max_boost_per_edge,
                ) * typo_ext_scale
            })
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let pack_score = effective_pack_boost(edge, raw_pack_boost, lm_uni_count, is_full_input, is_sp_active)
        + oov_domain_lm_comp(
            edge,
            lm_uni_count,
            raw_pack_boost,
            user_phrase_bonus,
            is_full_input,
            is_sp_active,
        );

    let lex_score = config.decoder.lex_weight * edge.lex_log_prob + edge.reading_log_prob;
    let channel_score = edge_channel_score(edge, config, is_sp_active);

    let switch_score = channel_switch_score(
        history.prev_channel,
        edge.channel,
        config.decoder.switch_penalty,
        sp_qp_splice_penalty(config),
        is_sp_active,
        jp_sp_collision,
        is_letter_mapped_sym,
    );

    let total = lm_score
        + char_lm_score
        + user_score
        + ctx_score
        + pack_score
        + edge.typo_score
        + lex_score
        + channel_score
        + switch_score;

    let split_logical_tokens = |s: &str| -> Vec<String> {
        let chars: Vec<char> = s.chars().collect();
        let n = chars.len();
        let mut toks = Vec::new();
        let mut i = 0;
        while i < n {
            if chars[i] == '@' && i + 1 < n && chars[i + 1] == '(' {
                if let Some(rel) = chars[(i + 2)..n].iter().position(|&c| c == ')') {
                    let end = i + 2 + rel + 1;
                    toks.push(chars[i..end].iter().collect());
                    i = end;
                    continue;
                }
            }
            toks.push(chars[i].to_string());
            i += 1;
        }
        toks
    };

    let raw_parts = if !edge.syl_lens.is_empty() {
        let toks = split_logical_tokens(&raw_label);
        let total_len: usize = edge.syl_lens.iter().map(|&l| l as usize).sum();
        if total_len == toks.len() {
            let mut parts = Vec::with_capacity(edge.syl_lens.len());
            let mut off = 0usize;
            for &slen in &edge.syl_lens {
                let end = off + slen as usize;
                parts.push(toks[off..end].concat());
                off = end;
            }
            parts
        } else {
            vec![raw_label.clone()]
        }
    } else if edge.channel == ChannelKind::Jianpin {
        split_logical_tokens(&raw_label)
    } else if raw_label.is_empty() {
        Vec::new()
    } else {
        vec![raw_label.clone()]
    };

    let seg = SegmentDetail {
        raw: raw_label,
        raw_parts,
        text: edge.text.clone(),
        display_text: None,
        channel: edge.channel,
        syl_ids: edge.syl_ids.clone(),
        lm_score,
        char_lm_score,
        user_score,
        ctx_score,
        pack_score,
        typo_score: edge.typo_score,
        is_typo: edge.is_typo,
        is_abbr: edge.is_abbr,
        lex_score,
        channel_score,
        switch_score,
    };
    (total, seg)
}

pub fn decode_lattice(
    lattice: &Lattice,
    config: &EngineConfig,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    user_profile: Option<&UserProfile>,
    now_ts: u64,
    top_k: usize,
) -> Vec<Candidate> {
    decode_lattice_full(
        lattice,
        config,
        lm,
        char_lm,
        user_profile,
        &DecoderHistory::default(),
        None,
        None,
        None,
        now_ts,
        top_k,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_lattice_with_history(
    lattice: &Lattice,
    config: &EngineConfig,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    user_profile: Option<&UserProfile>,
    history: &DecoderHistory,
    now_ts: u64,
    top_k: usize,
) -> Vec<Candidate> {
    decode_lattice_full(
        lattice,
        config,
        lm,
        char_lm,
        user_profile,
        history,
        None,
        None,
        None,
        now_ts,
        top_k,
    )
}

/// Full Phase-2 context-aware Beam Search decoder supporting:
/// - Dictionary-segmented `left_context` history
/// - `right_context` boundary scoring (replaces `<EOS>` when editing mid-sentence)
/// - Pre-indexed `ContextIndex` (explicit hotwords + ultra-long page/article boosting & OOV char bigrams)
/// - Pluggable normalized `DictPackIndex` (external domain / hotword dictionary packs)
#[allow(clippy::too_many_arguments)]
pub fn decode_lattice_full(
    lattice: &Lattice,
    config: &EngineConfig,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    user_profile: Option<&UserProfile>,
    history: &DecoderHistory,
    right_targets: Option<&RightContextTargets>,
    context_index: Option<&ContextIndex>,
    dict_packs: Option<&DictPackIndex>,
    now_ts: u64,
    top_k: usize,
) -> Vec<Candidate> {
    decode_lattice_full_with_lexicon(
        lattice,
        config,
        lm,
        char_lm,
        None,
        user_profile,
        history,
        right_targets,
        context_index,
        dict_packs,
        now_ts,
        top_k,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_lattice_full_with_lexicon(
    lattice: &Lattice,
    config: &EngineConfig,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    lexicon: Option<&Lexicon>,
    user_profile: Option<&UserProfile>,
    history: &DecoderHistory,
    right_targets: Option<&RightContextTargets>,
    context_index: Option<&ContextIndex>,
    dict_packs: Option<&DictPackIndex>,
    now_ts: u64,
    top_k: usize,
) -> Vec<Candidate> {
    let n = lattice.len;
    if n == 0 || top_k == 0 {
        return Vec::new();
    }

    let dctx = DecodeCtx {
        config,
        lm,
        char_lm,
        use_char_lm: char_lm.is_some() && config.decoder.char_lm_weight > 0.0,
        lexicon,
        active_user: if config.user_model.enabled {
            user_profile.filter(|u| !u.is_empty())
        } else {
            None
        },
        active_ctx: if config.context.enabled {
            context_index.filter(|c| !c.is_empty())
        } else {
            None
        },
        active_packs: if config.dict_packs.enabled {
            dict_packs.filter(|p| !p.is_empty())
        } else {
            None
        },
        now_ts,
    };

    let (init_prev2, init_prev1, init_cprev2, init_cprev1) = history.resolve_ids(lm, char_lm);
    let has_ctx_bigrams = dctx
        .active_ctx
        .map(|c| !c.doc_char_bigrams.is_empty())
        .unwrap_or(false);
    let has_page_3g = dctx
        .active_ctx
        .map(|c| !c.page_char_trigrams.is_empty() || !c.page_char_bigrams.is_empty())
        .unwrap_or(false);
    let active_right = if config.context.enabled && config.context.use_right_context {
        right_targets.filter(|r| !r.is_empty())
    } else {
        None
    };

    let raw_beam = config.decoder.beam_size.max(top_k * 2).max(16);
    let beam_size = if n > 48 {
        raw_beam.min(28).max(top_k * 2).max(16)
    } else if n > 24 {
        raw_beam.min(48).max(top_k * 2).max(16)
    } else {
        raw_beam
    };
    let max_per_state = config.decoder.max_per_state.max(2);

    let mut arena: Vec<BeamNode> = Vec::with_capacity((n + 1) * beam_size);
    let mut buckets: Vec<Vec<BeamNode>> = vec![Vec::new(); n + 1];
    buckets[0].push(BeamNode {
        score: 0.0,
        prev2: init_prev2,
        prev1: init_prev1,
        cprev2: init_cprev2,
        cprev1: init_cprev1,
        prev2_char: history.prev2_char.unwrap_or('\0'),
        last_char: history.prev1_char.unwrap_or('\0'),
        prev_channel: history.prev_channel,
        parent: ROOT_PARENT,
        edge_pos: 0,
        edge_idx: 0,
    });

    let mut per_state_count: FxHashMap<StateKey, usize> =
        FxHashMap::with_capacity_and_hasher(beam_size * 2, Default::default());
    let mut pruned_indices: Vec<u32> = Vec::with_capacity(beam_size);
    let mut edge_metas: Vec<EdgeMeta> = Vec::new();
    let mut char_uni_cache: FxHashMap<u32, f64> = FxHashMap::default();
    let mut mismatch_cache: FxHashMap<u64, bool> = FxHashMap::default();
    let full_code_best_cp = dctx
        .active_user
        .filter(|u| !u.code_prefs.is_empty())
        .map(|up| {
            let full_code = lattice.primary_slice(0, n);
            let best = up.max_code_pref_weight(&full_code, dctx.now_ts);
            (full_code, best)
        })
        .filter(|(_, best)| *best > 2.5);
    let has_left_ctx = history.prev1_char.is_some();

    for pos in 0..n {
        if buckets[pos].is_empty() {
            continue;
        }

        let mut current = std::mem::take(&mut buckets[pos]);
        let keep_pre = (beam_size * 3).max(64);
        if current.len() > keep_pre + beam_size {
            current.select_nth_unstable_by(keep_pre, |a, b| b.score.total_cmp(&a.score));
            current.truncate(keep_pre);
        }
        current.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

        per_state_count.clear();
        pruned_indices.clear();

        for node in current {
            let key: StateKey = (
                node.prev2,
                node.prev1,
                node.cprev2,
                node.cprev1,
                node.prev_channel,
            );
            let cnt = per_state_count.entry(key).or_insert(0);
            if *cnt < max_per_state {
                *cnt += 1;
                let arena_idx = arena.len() as u32;
                arena.push(node);
                pruned_indices.push(arena_idx);
                if pruned_indices.len() >= beam_size {
                    break;
                }
            }
        }

        let edges = &lattice.edges_from[pos];
        if edges.is_empty() {
            continue;
        }

        precompute_edge_metas(
            edges,
            lattice,
            &dctx,
            full_code_best_cp.as_ref().map(|(c, w)| (c.as_str(), *w)),
            has_left_ctx,
            &mut edge_metas,
            &mut char_uni_cache,
        );

        let lm_w = config.decoder.lm_weight;
        let clm_w = config.decoder.char_lm_weight;
        let sw_pen = config.decoder.switch_penalty;
        let sp_qp_pen = sp_qp_splice_penalty(config);

        for &parent_idx in &pruned_indices {
            let hyp = arena[parent_idx as usize];
            let (u_prev2, u_prev1) = if dctx.active_user.is_some() {
                resolve_user_prev_words(parent_idx, &arena, lattice, history)
            } else {
                ("", "")
            };

            for (e_idx, (edge, meta)) in edges.iter().zip(edge_metas.iter()).enumerate() {
                if edge.is_separator() {
                    buckets[edge.end].push(BeamNode {
                        score: hyp.score,
                        prev2: hyp.prev2,
                        prev1: hyp.prev1,
                        cprev2: hyp.cprev2,
                        cprev1: hyp.cprev1,
                        prev_channel: hyp.prev_channel,
                        prev2_char: hyp.prev2_char,
                        last_char: hyp.last_char,
                        parent: parent_idx,
                        edge_pos: pos as u32,
                        edge_idx: e_idx as u32,
                    });
                    continue;
                }
                let lm_score = lm_w
                    * lm.log_prob_id_with_uni(
                        edge.lm_token_id,
                        meta.word_uni_prob,
                        hyp.prev2,
                        hyp.prev1,
                    );

                let (char_lm_score, next_cprev2, next_cprev1) = if dctx.use_char_lm {
                    let clm = char_lm.unwrap();
                    let mut cp2 = hyp.cprev2;
                    let mut cp1 = hyp.cprev1;
                    let mut sum_lp = 0.0;
                    for &cid in &edge.char_lm_ids {
                        let p1 = char_uni_cache.get(&cid).copied().unwrap_or(1e-6);
                        sum_lp += clm.log_prob_id_with_uni(cid, p1, cp2, cp1);
                        cp2 = cp1;
                        cp1 = cid;
                    }
                    (clm_w * sum_lp, cp2, cp1)
                } else {
                    (0.0, hyp.cprev2, hyp.cprev1)
                };

                let user_score = if meta.has_user_entry {
                    let up = dctx.active_user.unwrap();
                    score_user_boost(
                        up,
                        edge,
                        u_prev2,
                        u_prev1,
                        config,
                        now_ts,
                        meta.user_phrase_bonus,
                        meta.is_subspan,
                    ) * meta.user_scale
                } else {
                    0.0
                };

                let jp_ng_scale = jianpin_ctx_ngram_scale(edge, lattice.is_sp_active)
                    * typo_external_boost_scale(edge)
                    * meta.ctx_override_scale;
                let ctx_bi_score = if has_ctx_bigrams && meta.is_zh_channel {
                    dctx.active_ctx
                        .unwrap()
                        .char_bigram_boost(hyp.last_char, meta.first_char)
                        * jp_ng_scale
                } else {
                    0.0
                };

                let page_3g_score = if has_page_3g {
                    score_page_char_ngrams(
                        dctx.active_ctx.unwrap(),
                        hyp.prev2_char,
                        hyp.last_char,
                        &edge.text,
                        edge.channel,
                        meta.is_letter_mapped_sym,
                    ) * jp_ng_scale
                } else {
                    0.0
                };

                let switch_score = channel_switch_score(
                    hyp.prev_channel,
                    edge.channel,
                    sw_pen,
                    sp_qp_pen,
                    lattice.is_sp_active,
                    meta.jp_sp_collision,
                    meta.is_letter_mapped_sym,
                );

                let cross_reading_pen = beam_cross_seg_mispronunciation_penalty(
                    parent_idx,
                    edge,
                    &arena,
                    lattice,
                    &dctx,
                    &mut mismatch_cache,
                );

                let next_score = hyp.score
                    + lm_score
                    + char_lm_score
                    + user_score
                    + ctx_bi_score
                    + page_3g_score
                    + meta.static_score
                    + switch_score
                    + cross_reading_pen;

                let (next_prev2_char, next_last_char) = if meta.last_char == '\0' {
                    (hyp.prev2_char, hyp.last_char)
                } else if meta.second_last_char != '\0' {
                    (meta.second_last_char, meta.last_char)
                } else {
                    (hyp.last_char, meta.last_char)
                };

                buckets[edge.end].push(BeamNode {
                    score: next_score,
                    prev2: hyp.prev1,
                    prev1: edge.lm_token_id,
                    cprev2: next_cprev2,
                    cprev1: next_cprev1,
                    prev2_char: next_prev2_char,
                    last_char: next_last_char,
                    prev_channel: Some(edge.channel),
                    parent: parent_idx,
                    edge_pos: pos as u32,
                    edge_idx: e_idx as u32,
                });
            }
        }
    }

    let mut terminal = score_terminal_nodes(
        &buckets[n],
        &arena,
        lattice,
        &dctx,
        active_right,
        history,
    );
    terminal.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    extract_unique_candidates(terminal, &arena, lattice, &dctx, history, top_k)
}

/// Precompute per-edge static scores, word unigram probabilities, context/pack boosts,
/// and user-LM membership ONCE per lattice position outside the inner beam loop.
fn precompute_edge_metas(
    edges: &[LatticeEdge],
    lattice: &Lattice,
    dctx: &DecodeCtx<'_>,
    full_code_best_cp: Option<(&str, f64)>,
    has_left_ctx: bool,
    edge_metas: &mut Vec<EdgeMeta>,
    char_uni_cache: &mut FxHashMap<u32, f64>,
) {
    let n = lattice.len;
    edge_metas.clear();
    edge_metas.reserve(edges.len());

    for edge in edges {
        let word_uni_prob = dctx.lm.unigram_prob_id(edge.lm_token_id, &edge.lm_token);
        let lm_uni_count = dctx.lm.unigram_count_id(edge.lm_token_id);
        let lex_score =
            dctx.config.decoder.lex_weight * edge.lex_log_prob + edge.reading_log_prob;
        let eff_span = lattice.effective_span_len(edge.start, edge.end);
        let channel_score =
            edge_channel_score_with_len(edge, eff_span, dctx.config, lattice.is_sp_active);

        let is_full_input = edge.start == 0 && edge.end == n;
        let is_subspan = !is_full_input && edge.channel != ChannelKind::Jianpin;
        let typo_ext_scale = typo_external_boost_scale(edge);
        // When the user has repeatedly selected a specific whole-input word on this exact
        // keystroke (`code_prefs`), smoothly attenuate passive page-context boosts on competing
        // homophones (and their sub-span splits like `基米`+`豆`) so explicit user preference
        // always converges over screen context pollution.
        let ctx_user_override_scale =
            if let (Some(up), Some((full_code, best_w))) = (dctx.active_user, full_code_best_cp) {
                let this_w = if is_full_input {
                    if edge.channel == ChannelKind::English {
                        up.code_pref_weight(full_code, &edge.text.to_ascii_lowercase(), dctx.now_ts)
                    } else {
                        up.code_pref_weight(full_code, &edge.text, dctx.now_ts)
                    }
                } else {
                    0.0
                };
                let gap = (best_w - this_w).max(0.0);
                if gap > 1.5 {
                    1.0 / (1.0 + 0.65 * gap)
                } else {
                    1.0
                }
            } else {
                1.0
            };
        let ctx_direct = dctx
            .active_ctx
            .map(|c| {
                (c.edge_boost(
                    &edge.text,
                    edge.channel,
                    dctx.config.context.max_boost_per_edge,
                ) + single_char_ctx_boost(
                    c,
                    edge,
                    lm_uni_count,
                    dctx.config.context.max_boost_per_edge,
                    is_full_input,
                )) * typo_ext_scale
                    * ctx_user_override_scale
            })
            .unwrap_or(0.0);
        let raw_pack_direct = dctx
            .active_packs
            .map(|p| {
                p.edge_boost_for_reading(
                    &edge.text,
                    &edge.syl_ids,
                    edge.channel,
                    dctx.config.dict_packs.max_boost_per_edge,
                ) * typo_ext_scale
            })
            .unwrap_or(0.0);

        let jp_sp_collision = edge.channel == ChannelKind::Jianpin
            && (edge.end - edge.start) == 2
            && lattice.sp_pair_valid.get(edge.start).copied().unwrap_or(false);
        let primary_slice_opt = if dctx
            .active_user
            .map(|u| !u.code_prefs.is_empty())
            .unwrap_or(false)
        {
            Some(lattice.primary_slice(edge.start, edge.end))
        } else {
            None
        };
        let is_letter_mapped_sym = edge.channel == ChannelKind::Symbol
            && edge.start < edge.end
            && lattice.primary_chars[edge.start..edge.end]
                .iter()
                .all(|c| c.is_ascii_alphabetic());
        let is_letter_mapped_num = edge.channel == ChannelKind::Number
            && edge.start < edge.end
            && lattice.primary_chars[edge.start..edge.end]
                .iter()
                .any(|c| c.is_ascii_alphabetic());

        let raw_user_phrase_bonus = match dctx.active_user {
            Some(up) if edge.channel != ChannelKind::English => up
                .zh_word_phrase_bonus(&edge.text, dctx.now_ts)
                .max(up.custom_phrase_bonus(&edge.text, dctx.now_ts)),
            Some(up) => up.custom_phrase_bonus(&edge.text, dctx.now_ts),
            None => 0.0,
        };
        let user_phrase_bonus =
            effective_user_phrase_bonus(raw_user_phrase_bonus, lm_uni_count, is_subspan);
        let pack_direct = effective_pack_boost(
            edge,
            raw_pack_direct,
            lm_uni_count,
            is_full_input,
            lattice.is_sp_active,
        ) + oov_domain_lm_comp(
            edge,
            lm_uni_count,
            raw_pack_direct,
            user_phrase_bonus,
            is_full_input,
            lattice.is_sp_active,
        );
        let has_user_entry = user_phrase_bonus > 0.0
            || match dctx.active_user {
                Some(up) => {
                    if edge.channel == ChannelKind::English {
                        up.unigrams.contains_key(&edge.text.to_ascii_lowercase())
                    } else {
                        up.unigrams.contains_key(&edge.text)
                    }
                }
                None => false,
            };
        let code_pref_direct = match (dctx.active_user, primary_slice_opt.as_deref()) {
            (Some(up), Some(primary_slice)) if !up.code_prefs.is_empty() => edge_code_pref_score(
                up,
                edge,
                primary_slice,
                is_full_input,
                lattice.is_sp_active,
                jp_sp_collision,
                lm_uni_count,
                has_left_ctx,
                dctx.now_ts,
            ),
            _ => 0.0,
        };

        let class_emission_adj = edge_class_emission_adj(
            edge,
            n,
            is_full_input,
            is_letter_mapped_num,
            is_letter_mapped_sym,
            ctx_direct,
            raw_pack_direct,
            has_user_entry,
            code_pref_direct,
            ctx_user_override_scale,
        );

        if dctx.use_char_lm {
            let clm = dctx.char_lm.unwrap();
            for &cid in &edge.char_lm_ids {
                char_uni_cache
                    .entry(cid)
                    .or_insert_with(|| clm.unigram_prob_id(cid, ""));
            }
        }

        let first_char = edge.text.chars().next().unwrap_or('\0');
        let (second_last_char, last_char) = {
            let mut prev = '\0';
            let mut last = '\0';
            for ch in edge.text.chars() {
                if !crate::context::is_context_space(ch) {
                    prev = last;
                    last = ch;
                }
            }
            (prev, last)
        };

        edge_metas.push(EdgeMeta {
            word_uni_prob,
            static_score: edge.typo_score
                + lex_score
                + channel_score
                + ctx_direct
                + pack_direct
                + code_pref_direct
                + class_emission_adj,
            has_user_entry,
            user_phrase_bonus,
            is_subspan,
            user_scale: edge_user_scale(edge, lattice.is_sp_active, is_full_input),
            ctx_override_scale: ctx_user_override_scale,
            jp_sp_collision,
            is_letter_mapped_sym,
            first_char,
            second_last_char,
            last_char,
            is_zh_channel: is_zh_channel(edge.channel),
        });
    }
}

/// Returns true when the preceding left-context character ends a sentence or clause
/// (punctuation or whitespace), meaning the current input begins a fresh clause.
#[inline]
fn is_clause_boundary_char(ch: char) -> bool {
    ch.is_whitespace() || "，。？！；：、,.?!;:()（）\"\"''“”‘’《》【】「」『』—…·".contains(ch)
}

/// Score right boundary at `pos == n`: either `right_context` transitions (mid-sentence) or `<EOS>`.
fn score_terminal_nodes(
    final_bucket: &[BeamNode],
    arena: &[BeamNode],
    lattice: &Lattice,
    dctx: &DecodeCtx<'_>,
    active_right: Option<&RightContextTargets>,
    history: &DecoderHistory,
) -> Vec<(f64, f64, BeamNode)> {
    let n = lattice.len;
    let has_left_ctx = history.prev1_char.is_some();
    let starts_new_clause = history
        .prev1_char
        .map(is_clause_boundary_char)
        .unwrap_or(true);
    let eos = dctx.lm.eos_id();
    let ceos = dctx.char_lm.map(|m| m.eos_id()).unwrap_or(0);
    let eos_word_uni = dctx.lm.unigram_prob_id(eos, "");
    let ceos_char_uni = dctx
        .char_lm
        .map(|clm| clm.unigram_prob_id(ceos, ""))
        .unwrap_or(1e-6);

    let ends_with_punct = lattice
        .primary_chars
        .last()
        .map(|c| !c.is_ascii_alphanumeric())
        .unwrap_or(false);
    // When `left_context` is present (e.g. `神经` + `ba`), a 2-key syllable completes a
    // multi-word utterance rather than an isolated BOS single char, so evaluate `<EOS>`
    // symmetrically with typing the full sentence in one shot.
    let skip_eos = n == 1 || (n == 2 && !ends_with_punct && !has_left_ctx);
    let eff_n = n + if has_left_ctx { 2 } else { 0 };
    let allow_sparse_eos_shrink = (3..=8).contains(&eff_n) && !ends_with_punct;
    // Use content-word neutral EOS prior (0.24 * eos_uni ≈ -5.38) rather than 0.40 (-4.77),
    // so sparse/rare 2-char words (`区县`, `长堤`) shrunk to neutral do not receive an artificial
    // +1.0 EOS bonus over well-attested common nouns (`曲线`, `场地`), while cohesive 2-char words
    // (`上屏`) still edge out fragmented single-char pairs (`上` + `坪`).
    let neutral_word_eos = dctx.config.decoder.lm_weight * (0.24 * eos_word_uni).max(1e-12).ln();
    let neutral_char_eos = if dctx.use_char_lm {
        dctx.config.decoder.char_lm_weight * (0.24 * ceos_char_uni).max(1e-12).ln()
    } else {
        0.0
    };
    let neutral_eos = neutral_word_eos + neutral_char_eos;

    final_bucket
        .iter()
        .map(|&node| {
            let boundary_score = if let Some(rt) = active_right {
                let mut w_sc = 0.0;
                let mut wp2 = node.prev2;
                let mut wp1 = node.prev1;
                for &(rid, rp1) in &rt.words {
                    w_sc += dctx.config.decoder.lm_weight
                        * dctx.lm.log_prob_id_with_uni(rid, rp1, wp2, wp1);
                    wp2 = wp1;
                    wp1 = rid;
                }
                let mut c_sc = 0.0;
                if dctx.use_char_lm {
                    let clm = dctx.char_lm.unwrap();
                    let mut cp2 = node.cprev2;
                    let mut cp1 = node.cprev1;
                    for &(rcid, rcp1) in &rt.chars {
                        c_sc += dctx.config.decoder.char_lm_weight
                            * clm.log_prob_id_with_uni(rcid, rcp1, cp2, cp1);
                        cp2 = cp1;
                        cp1 = rcid;
                    }
                }
                let r_ctx_bi = if let (Some(ctx), Some(rfc)) = (dctx.active_ctx, rt.first_char) {
                    ctx.char_bigram_boost(node.last_char, rfc)
                } else {
                    0.0
                };
                w_sc + c_sc + r_ctx_bi
            } else if skip_eos {
                0.0
            } else if node.prev_channel == Some(ChannelKind::Number) {
                neutral_eos - 1.35
            } else if node.prev_channel == Some(ChannelKind::Symbol)
                && node.prev2 == dctx.lm.class_num_id()
                && node.last_char == '%'
            {
                0.0
            } else {
                let word_eos = dctx.config.decoder.lm_weight
                    * dctx
                        .lm
                        .log_prob_id_with_uni(eos, eos_word_uni, node.prev2, node.prev1);
                let char_eos = if dctx.use_char_lm {
                    dctx.config.decoder.char_lm_weight
                        * dctx.char_lm.unwrap().log_prob_id_with_uni(
                            ceos,
                            ceos_char_uni,
                            node.cprev2,
                            node.cprev1,
                        )
                } else {
                    0.0
                };
                let last_edge = lattice
                    .edges_from
                    .get(node.edge_pos as usize)
                    .and_then(|v| v.get(node.edge_idx as usize));
                let last_edge_chars = last_edge.map(|e| e.text.chars().count()).unwrap_or(0);
                let last_is_abbr = last_edge.map(|e| e.is_abbr).unwrap_or(false);
                let is_single_segment =
                    node.parent != ROOT_PARENT && arena[node.parent as usize].parent == ROOT_PARENT;
                let prev_edge_chars = if node.parent != ROOT_PARENT {
                    let pnode = arena[node.parent as usize];
                    if pnode.parent != ROOT_PARENT {
                        lattice
                            .edges_from
                            .get(pnode.edge_pos as usize)
                            .and_then(|v| v.get(pnode.edge_idx as usize))
                            .map(|e| e.text.chars().count())
                            .unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    0
                };
                let ends_with_single_char_pair = last_edge_chars == 1 && prev_edge_chars == 1;
                // Data-driven sentence-final particle check: a final character whose
                // unigram-conditioned `<EOS>` probability in `char_lm` significantly exceeds
                // the global `<EOS>` prior (`P(<EOS> | cprev1) > 3.5 * P(<EOS>)`), empirically
                // identifying sentence-final particles (`吧`/`呢`/`吗`/`啊`/`了`) without hardcoding.
                let is_final_particle = dctx.use_char_lm
                    && dctx
                        .char_lm
                        .unwrap()
                        .log_prob_id_with_uni(ceos, ceos_char_uni, 0, node.cprev1)
                        > (3.5 * ceos_char_uni).max(1e-12).ln();
                let mut eff_eos = if allow_sparse_eos_shrink {
                    let prev_uni = dctx.lm.unigram_count_id(node.prev1);
                    let is_clause_end = last_edge_chars >= 3 || is_final_particle;
                    if prev_uni < 500.0 {
                        let shrink = ((500.0 - prev_uni) / 350.0).clamp(0.0, 1.0);
                        let eff_w = (1.0 - shrink) * word_eos + shrink * neutral_word_eos;
                        if is_clause_end {
                            // For 3+ char phrases/clauses (`找出来`, `写一下`, `放反了`) or
                            // sentence-final particles (`神经` + `吧`), keep well-attested `char_eos`.
                            let eff_c = if dctx.use_char_lm {
                                let c_uni = dctx.char_lm.unwrap().unigram_count_id(node.cprev1);
                                if c_uni < 100.0 {
                                    let c_shrink = ((100.0 - c_uni) / 80.0).clamp(0.0, 1.0);
                                    (1.0 - c_shrink) * char_eos + c_shrink * neutral_char_eos
                                } else {
                                    char_eos
                                }
                            } else {
                                0.0
                            };
                            eff_w + eff_c
                        } else {
                            // For standalone 2-char words (`实测` vs `失策`), shrink both toward neutral
                            // so noun/verb endings aren't biased by formal-corpus sentence-end frequency.
                            (1.0 - shrink) * (word_eos + char_eos) + shrink * neutral_eos
                        }
                    } else {
                        word_eos + char_eos
                    }
                } else {
                    word_eos + char_eos
                };
                if !ends_with_punct && node.prev_channel != Some(ChannelKind::Symbol) {
                    // An IME composition buffer is an open prefix, NOT a guaranteed sentence end:
                    // 1. At clause start (`starts_new_clause`) or trailing abbreviation (`is_abbr`),
                    //    floor `<EOS>` at `neutral_eos` so openers (`但是`, `于是`) aren't penalized.
                    // 2. When typing mid-sentence (`has_left_ctx`), soften negative `<EOS>` penalties
                    //    below `neutral_eos` so non-final verbs/prepositions (`把`, `收集`, `耗时`,
                    //    `迁移`, `仪式`) aren't crushed, and moderately attenuate positive `<EOS>`
                    //    windfalls on non-particle words while preserving sentence-final particle
                    //    disambiguation (`神经`+`吧` vs `然后`+`把`) and cold-start BOS ranking
                    //    (`时候`, `先`, `你好`, `输入法`).
                    let ends_with_abbr_complete_qp = last_is_abbr
                        && dctx.config.channels.is_enabled(ChannelKind::Quanpin)
                        && last_edge.and_then(|e| e.syl_lens.last().copied()) == Some(1)
                        && lattice
                            .primary_chars
                            .last()
                            .copied()
                            .map(crate::pinyin::is_complete_single_letter_syllable)
                            .unwrap_or(false);
                    let defer_eos_penalty = (is_single_segment && starts_new_clause)
                        || (last_is_abbr && !ends_with_abbr_complete_qp);
                    if defer_eos_penalty && eff_eos < neutral_eos {
                        eff_eos = neutral_eos;
                    } else if has_left_ctx && eff_eos < neutral_eos {
                        let neg_scale = if is_single_segment { 0.20 } else { 0.40 };
                        eff_eos = neutral_eos + neg_scale * (eff_eos - neutral_eos);
                    } else if has_left_ctx && is_single_segment && eff_eos > neutral_eos {
                        if last_edge_chars == 1 {
                            eff_eos = eff_eos.min(neutral_eos + 2.45);
                        } else {
                            eff_eos = neutral_eos + 0.35 * (eff_eos - neutral_eos);
                        }
                    } else if eff_eos < -7.5 {
                        eff_eos = -7.5 + 0.35 * (eff_eos + 7.5);
                    } else if ends_with_single_char_pair
                        && !is_final_particle
                        && eff_eos > neutral_eos
                    {
                        // When a path ends in two consecutive single-char segments (e.g. `有`+`一`+`中`),
                        // `word_lm` and `char_lm` evaluate the exact same 2-char `<EOS>` trigram twice
                        // (`P(</s> | 一, 中)`), creating an artificial +4.4 title-ending windfall over
                        // cohesive multi-char words (`有一种`) while leaving cohesive words (`时候`, `输入法`)
                        // and word+particle clauses (`神经`+`吧`) completely untouched.
                        eff_eos = neutral_eos + 0.25 * (eff_eos - neutral_eos);
                    }
                }
                eff_eos
            };
            (node.score + boundary_score, boundary_score, node)
        })
        .collect()
}

fn extract_unique_candidates(
    terminal: Vec<(f64, f64, BeamNode)>,
    arena: &[BeamNode],
    lattice: &Lattice,
    dctx: &DecodeCtx<'_>,
    history: &DecoderHistory,
    top_k: usize,
) -> Vec<Candidate> {
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(top_k * 2);
    let mut unique: Vec<Candidate> = Vec::with_capacity(top_k);
    let mut consumed_terminal = 0usize;
    for (idx, &(total_score, eos_lm_score, node)) in terminal.iter().enumerate() {
        consumed_terminal = idx + 1;
        let path_edges = collect_path_edges(node, arena);
        let text: String = path_edges
            .iter()
            .map(|&(p, e)| lattice.edges_from[p][e].text.as_str())
            .collect();
        if !seen.contains_key(&text) {
            seen.insert(text.clone(), unique.len());
            let segments = reconstruct_segments(&path_edges, lattice, dctx, history);
            unique.push(Candidate {
                text,
                display_text: None,
                score: total_score,
                eos_lm_score,
                consumed_len: lattice.len,
                kind: CandidateKind::Full,
                segments,
            });
            if unique.len() >= top_k {
                break;
            }
        }
    }
    if dctx.config.context.enabled
        && dctx.config.context.demote_ctx_en_from_first
        && unique.len() >= 2
    {
        let top_is_ctx_pure_en = !unique[0].segments.is_empty()
            && !unique[0].text.chars().any(crate::context::is_cjk_char)
            && unique[0]
                .segments
                .iter()
                .all(|s| matches!(s.channel, ChannelKind::English | ChannelKind::Raw))
            && unique[0].segments.iter().any(|s| s.ctx_score > 0.0);
        if top_is_ctx_pure_en {
            if let Some(zh_idx) = unique.iter().enumerate().skip(1).find_map(|(idx, c)| {
                let all_zh = !c.segments.is_empty()
                    && c.segments.iter().all(|s| {
                        matches!(
                            s.channel,
                            ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
                        ) && !s.is_typo
                    });
                let has_multi_char_word = c
                    .segments
                    .iter()
                    .any(|s| s.text.chars().count() >= 2);
                if all_zh && has_multi_char_word {
                    Some(idx)
                } else {
                    None
                }
            }) {
                let best_zh = unique.remove(zh_idx);
                unique.insert(0, best_zh);
            }
        }
    }
    // Never let a plain all-lowercase English prefix completion (`is_abbr == true`, e.g. `haji -> hajimi`)
    // hijack Rank #1 when a non-typo Chinese candidate (`哈基米` / `哈基`) exists, while keeping the
    // English completion visible right behind it on Page 1.
    if unique.len() >= 2 {
        let top_is_abbr_en = !unique[0].segments.is_empty()
            && unique[0]
                .segments
                .iter()
                .all(|s| s.channel == ChannelKind::English && !s.is_typo)
            && unique[0].segments.iter().any(|s| s.is_abbr);
        if top_is_abbr_en {
            if let Some(zh_idx) = unique.iter().enumerate().skip(1).find_map(|(idx, c)| {
                let all_zh = !c.segments.is_empty()
                    && c.segments.iter().all(|s| {
                        matches!(
                            s.channel,
                            ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
                        ) && !s.is_typo
                    });
                all_zh.then_some(idx)
            }) {
                let best_zh = unique.remove(zh_idx);
                unique.insert(0, best_zh);
            }
        }
    }
    // Never let an abbreviated Chinese candidate (partial-initial Quanpin/Shuangpin like
    // `zhu -> z+hu = 租户` / `shui -> s+hui = 社会`, or Jianpin in pure Quanpin mode)
    // take Rank #1 when a complete, exact, non-typo, non-abbreviated pinyin candidate
    // exists for the same input. Non-complete inputs (`mxian`, `mguo`, `duil`, `nandshuo`,
    // `sj`, `zjw`) have no exact complete pinyin candidate and stay Rank #1 untouched.
    if !unique.is_empty() {
        let top_is_abbr_zh = !unique[0].segments.is_empty()
            && unique[0].segments.iter().all(|s| {
                matches!(
                    s.channel,
                    ChannelKind::Shuangpin
                        | ChannelKind::Quanpin
                        | ChannelKind::Jianpin
                        | ChannelKind::Symbol
                ) && !s.is_typo
            })
            && unique[0].segments.iter().any(|s| {
                s.is_abbr || (!lattice.is_sp_active && s.channel == ChannelKind::Jianpin)
            });
        if top_is_abbr_zh {
            let is_exact_pinyin_cand = |c: &Candidate| {
                !c.segments.is_empty()
                    && c.segments.iter().all(|s| {
                        matches!(s.channel, ChannelKind::Quanpin | ChannelKind::Shuangpin)
                            && !s.is_typo
                            && !s.is_abbr
                    })
            };
            if let Some(exact_idx) = unique
                .iter()
                .enumerate()
                .skip(1)
                .find_map(|(idx, c)| is_exact_pinyin_cand(c).then_some(idx))
            {
                let best_exact = unique.remove(exact_idx);
                unique.insert(0, best_exact);
            } else if consumed_terminal < terminal.len() {
                for &(total_score, eos_lm_score, node) in &terminal[consumed_terminal..] {
                    let path_edges = collect_path_edges(node, arena);
                    let is_exact_path = !path_edges.is_empty()
                        && path_edges.iter().all(|&(p, e)| {
                            let edge = &lattice.edges_from[p][e];
                            edge.is_separator()
                                || (matches!(
                                    edge.channel,
                                    ChannelKind::Quanpin | ChannelKind::Shuangpin
                                ) && !edge.is_typo
                                    && !edge.is_abbr)
                        });
                    if is_exact_path {
                        let text: String = path_edges
                            .iter()
                            .map(|&(p, e)| lattice.edges_from[p][e].text.as_str())
                            .collect();
                        if !seen.contains_key(&text) {
                            let segments =
                                reconstruct_segments(&path_edges, lattice, dctx, history);
                            unique.insert(
                                0,
                                Candidate {
                                    text,
                                    display_text: None,
                                    score: total_score,
                                    eos_lm_score,
                                    consumed_len: lattice.len,
                                    kind: CandidateKind::Full,
                                    segments,
                                },
                            );
                            if unique.len() > top_k {
                                unique.pop();
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    // Never let a fragmented multi-segment Quanpin char split (e.g. `hei`+`a` -> `黑啊`) take
    // Rank #1 in Shuangpin mode when an exact cohesive non-typo Shuangpin dictionary word
    // (e.g. `喝茶`, `核查`) covers the entire buffer without explicit user preference for the split.
    if lattice.is_sp_active && unique.len() >= 2 {
        let top_is_frag_qp = unique[0].segments.len() >= 2
            && unique[0].segments.iter().all(|s| {
                s.channel == ChannelKind::Quanpin && !s.is_typo && !s.is_abbr
            })
            && dctx
                .active_user
                .map(|up| {
                    let full_code = lattice.primary_slice(0, lattice.len);
                    up.code_pref_weight(&full_code, &unique[0].text, dctx.now_ts) <= 0.5
                })
                .unwrap_or(true);
        if top_is_frag_qp {
            if let Some(sp_idx) = unique.iter().enumerate().skip(1).find_map(|(idx, c)| {
                let is_cohesive_sp = c.segments.len() == 1
                    && c.segments[0].channel == ChannelKind::Shuangpin
                    && !c.segments[0].is_typo
                    && !c.segments[0].is_abbr
                    && c.text.chars().count() >= 2;
                is_cohesive_sp.then_some(idx)
            }) {
                let best_sp = unique.remove(sp_idx);
                unique.insert(0, best_sp);
            } else if consumed_terminal < terminal.len() {
                for &(total_score, eos_lm_score, node) in &terminal[consumed_terminal..] {
                    let path_edges = collect_path_edges(node, arena);
                    if path_edges.len() != 1 {
                        continue;
                    }
                    let (p, e) = path_edges[0];
                    let edge = &lattice.edges_from[p][e];
                    if p == 0
                        && edge.end == lattice.len
                        && edge.channel == ChannelKind::Shuangpin
                        && !edge.is_typo
                        && !edge.is_abbr
                        && edge.text.chars().count() >= 2
                        && !seen.contains_key(&edge.text)
                    {
                        let segments = reconstruct_segments(&path_edges, lattice, dctx, history);
                        unique.insert(
                            0,
                            Candidate {
                                text: edge.text.clone(),
                                display_text: None,
                                score: total_score,
                                eos_lm_score,
                                consumed_len: lattice.len,
                                kind: CandidateKind::Full,
                                segments,
                            },
                        );
                        if unique.len() > top_k {
                            unique.pop();
                        }
                        break;
                    }
                }
            }
        }
    }
    // Never let an unboosted pure letter-mapped number (e.g. `ytyr -> 6564`, `yywu -> 6627`,
    // `tptu -> 5057`) displace an exact non-typo cohesive Chinese dictionary word (`越远`, `云雾`,
    // `贴图`). Literal digit keys (`0-9`), context/pack/user-backed numbers, and inputs with no
    // exact multi-char Chinese word (e.g. `qwer -> 1234`, `wpwy -> 2026`) stay Rank #1 untouched.
    if unique.len() >= 2
        && unique[0].segments.len() == 1
        && unique[0].segments[0].channel == ChannelKind::Number
        && unique[0].segments[0].ctx_score <= 0.0
        && unique[0].segments[0].pack_score <= 0.0
        && unique[0].segments[0].user_score <= 0.0
        && lattice.primary_chars.iter().all(|c| c.is_ascii_alphabetic())
    {
        if let Some(zh_idx) = unique.iter().enumerate().skip(1).find_map(|(idx, c)| {
            let is_exact_zh_word = c.segments.len() == 1
                && matches!(c.segments[0].channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                && !c.segments[0].is_typo
                && !c.segments[0].is_abbr
                && c.text.chars().count() >= 2;
            is_exact_zh_word.then_some(idx)
        }) {
            let best_zh = unique.remove(zh_idx);
            unique.insert(0, best_zh);
        }
    }
    // Guarantee recall & anti-flooding for exact full-span multi-character dictionary words:
    // when an input string matches exact dictionary words (`edge.start == 0 && edge.end == n`),
    // fragmented all-single-char splices (e.g. `是+土`, `是+图`, `是+吐`...) must neither push
    // lower-frequency exact dictionary words (e.g. `识图`) past `top_k` nor flood slots ahead
    // of them. Rank #1 is always preserved untouched.
    if top_k > 1 && !unique.is_empty() && !lattice.edges_from.is_empty() {
        let has_exact_full_dict_edge = lattice.edges_from[0].iter().any(|e| {
            e.end == lattice.len
                && !e.is_typo
                && !e.is_abbr
                && matches!(e.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                && e.text.chars().count() >= 2
        });
        if has_exact_full_dict_edge {
            let max_exact_words = dctx.config.decoder.max_word_candidates.max(top_k);
            let mut exact_count = unique
                .iter()
                .filter(|c| is_exact_full_zh_dict_word(c))
                .count();
            if exact_count < max_exact_words && consumed_terminal < terminal.len() {
                for &(total_score, eos_lm_score, node) in &terminal[consumed_terminal..] {
                    let path_edges = collect_path_edges(node, arena);
                    if path_edges.len() != 1 {
                        continue;
                    }
                    let (p, e) = path_edges[0];
                    let edge = &lattice.edges_from[p][e];
                    if p != 0
                        || edge.end != lattice.len
                        || edge.is_typo
                        || edge.is_abbr
                        || !matches!(edge.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                        || edge.text.chars().count() < 2
                    {
                        continue;
                    }
                    if !seen.contains_key(&edge.text) {
                        let text = edge.text.clone();
                        seen.insert(text.clone(), unique.len());
                        let segments = reconstruct_segments(&path_edges, lattice, dctx, history);
                        unique.push(Candidate {
                            text,
                            display_text: None,
                            score: total_score,
                            eos_lm_score,
                            consumed_len: lattice.len,
                            kind: CandidateKind::Full,
                            segments,
                        });
                        exact_count += 1;
                        if exact_count >= max_exact_words {
                            break;
                        }
                    }
                }
            }
            if unique.len() > 1 && exact_count > 0 {
                // Keep Rank #1 untouched; among slots 2.., place exact single-segment full-span
                // candidates (dictionary words, full numbers, full English words) ahead of
                // multi-segment splices (`是+土`, `是+57`, `丧+857`, ...) while preserving
                // relative score order within each group.
                let mut rest = unique.split_off(1);
                let mut single_seg: Vec<Candidate> = Vec::with_capacity(rest.len());
                let mut multi_seg: Vec<Candidate> = Vec::new();
                for cand in rest.drain(..) {
                    if is_exact_full_single_segment(&cand) {
                        single_seg.push(cand);
                    } else {
                        multi_seg.push(cand);
                    }
                }
                unique.extend(single_seg);
                unique.extend(multi_seg);
                if unique.len() > top_k {
                    unique.truncate(top_k);
                }
            }
            // If Rank #1 is an unboosted all-single-char Chinese splice (e.g. `双`+`了`) that only
            // beat an exact full-span multi-char dictionary word (e.g. `爽了`) via char-LM / EOS
            // bias, even though the word-level 3-gram LM prefers the cohesive dictionary word,
            // promote the best such exact dictionary word to Rank #1. Context-backed splices
            // (e.g. `买了两` + `双了`) naturally keep higher word-LM and stay untouched.
            let top_is_unboosted_char_splice = unique[0].segments.len() >= 2
                && unique[0].segments.iter().all(|s| {
                    matches!(s.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
                        && !s.is_typo
                        && !s.is_abbr
                        && s.text.chars().count() == 1
                        && s.user_score <= 0.0
                        && s.ctx_score <= 0.0
                        && s.pack_score <= 0.0
                });
            if top_is_unboosted_char_splice {
                let splice_word_score: f64 = unique[0]
                    .segments
                    .iter()
                    .map(|s| s.lm_score + s.lex_score)
                    .sum();
                if let Some((best_idx, _)) = unique
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter(|(_, c)| is_exact_full_zh_dict_word(c))
                    .filter_map(|(idx, c)| {
                        let s = &c.segments[0];
                        let wscore =
                            s.lm_score + s.lex_score + s.user_score + s.ctx_score + s.pack_score;
                        (wscore > splice_word_score).then_some((idx, c.score))
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let best_word = unique.remove(best_idx);
                    unique.insert(0, best_word);
                }
            }
        }
    }
    unique
}

#[inline]
fn is_exact_full_zh_dict_word(cand: &Candidate) -> bool {
    if cand.segments.len() != 1 {
        return false;
    }
    let seg = &cand.segments[0];
    matches!(seg.channel, ChannelKind::Shuangpin | ChannelKind::Quanpin)
        && !seg.is_typo
        && !seg.is_abbr
        && seg.text.chars().count() >= 2
}

#[inline]
fn is_exact_full_single_segment(cand: &Candidate) -> bool {
    if cand.segments.len() != 1 {
        return false;
    }
    let seg = &cand.segments[0];
    !seg.is_typo
        && !seg.is_abbr
        && matches!(
            seg.channel,
            ChannelKind::Shuangpin
                | ChannelKind::Quanpin
                | ChannelKind::Number
                | ChannelKind::English
        )
}

#[inline]
fn resolve_user_prev_words<'a>(
    node_idx: u32,
    arena: &[BeamNode],
    lattice: &'a Lattice,
    history: &'a DecoderHistory,
) -> (&'a str, &'a str) {
    let mut cur_idx = node_idx;
    let mut words: [&'a str; 2] = ["", ""];
    let mut found = 0usize;
    while found < 2 {
        let node = arena[cur_idx as usize];
        if node.parent == ROOT_PARENT {
            break;
        }
        let edge = &lattice.edges_from[node.edge_pos as usize][node.edge_idx as usize];
        if !edge.is_separator() {
            words[found] = edge.text.as_str();
            found += 1;
        }
        cur_idx = node.parent;
    }
    match found {
        0 => (history.prev2_word.as_str(), history.prev1_word.as_str()),
        1 => (history.prev1_word.as_str(), words[0]),
        _ => (words[1], words[0]),
    }
}

fn collect_path_edges(final_node: BeamNode, arena: &[BeamNode]) -> Vec<(usize, usize)> {
    let mut path = Vec::new();
    let mut cur = final_node;
    while cur.parent != ROOT_PARENT {
        path.push((cur.edge_pos as usize, cur.edge_idx as usize));
        cur = arena[cur.parent as usize];
    }
    path.reverse();
    path
}

fn reconstruct_segments(
    path_edges: &[(usize, usize)],
    lattice: &Lattice,
    dctx: &DecodeCtx<'_>,
    history: &DecoderHistory,
) -> Vec<SegmentDetail> {
    let config = dctx.config;
    let lm = dctx.lm;
    let char_lm = dctx.char_lm;
    let (mut prev2, mut prev1, mut cprev2, mut cprev1) = history.resolve_ids(lm, char_lm);
    let mut prev_channel = history.prev_channel;
    let mut prev2_char = history.prev2_char.unwrap_or('\0');
    let mut prev_char = history.prev1_char.unwrap_or('\0');

    let mut segments: Vec<SegmentDetail> = Vec::with_capacity(path_edges.len());

    for &(pos, e_idx) in path_edges {
        let edge = &lattice.edges_from[pos][e_idx];
        if edge.is_separator() {
            continue;
        }
        let lm_score = config.decoder.lm_weight
            * lm.log_prob_id(edge.lm_token_id, &edge.lm_token, prev2, prev1);

        let (char_lm_score, next_cprev2, next_cprev1) = if dctx.use_char_lm {
            let clm = char_lm.unwrap();
            let mut cp2 = cprev2;
            let mut cp1 = cprev1;
            let mut sum_lp = 0.0;
            for &cid in &edge.char_lm_ids {
                sum_lp += clm.log_prob_id(cid, "", cp2, cp1);
                cp2 = cp1;
                cp1 = cid;
            }
            (config.decoder.char_lm_weight * sum_lp, cp2, cp1)
        } else {
            (0.0, cprev2, cprev1)
        };

        let (u_prev2, u_prev1) = match segments.len() {
            0 => (history.prev2_word.as_str(), history.prev1_word.as_str()),
            1 => (history.prev1_word.as_str(), segments[0].text.as_str()),
            len => (
                segments[len - 2].text.as_str(),
                segments[len - 1].text.as_str(),
            ),
        };

        let raw_slice = lattice.raw_slice(edge.start, edge.end);
        let primary_slice = lattice.primary_slice(edge.start, edge.end);
        let is_full_input = edge.start == 0 && edge.end == lattice.len;
        let is_subspan = !is_full_input && edge.channel != ChannelKind::Jianpin;
        let jp_sp_collision = edge.channel == ChannelKind::Jianpin
            && (edge.end - edge.start) == 2
            && lattice.sp_pair_valid.get(edge.start).copied().unwrap_or(false);
        let is_letter_mapped_sym = edge.channel == ChannelKind::Symbol
            && edge.start < edge.end
            && lattice.primary_chars[edge.start..edge.end]
                .iter()
                .all(|c| c.is_ascii_alphabetic());

        let lm_uni_count = lm.unigram_count_id(edge.lm_token_id);
        let raw_user_phrase_bonus = match dctx.active_user {
            Some(up) if edge.channel != ChannelKind::English => up
                .zh_word_phrase_bonus(&edge.text, dctx.now_ts)
                .max(up.custom_phrase_bonus(&edge.text, dctx.now_ts)),
            Some(up) => up.custom_phrase_bonus(&edge.text, dctx.now_ts),
            None => 0.0,
        };
        let user_phrase_bonus =
            effective_user_phrase_bonus(raw_user_phrase_bonus, lm_uni_count, is_subspan);
        let user_score = if let Some(up) = dctx.active_user {
            let raw_usr = score_user_boost(
                up,
                edge,
                u_prev2,
                u_prev1,
                config,
                dctx.now_ts,
                user_phrase_bonus,
                is_subspan,
            );
            let cp_usr = edge_code_pref_score(
                up,
                edge,
                &primary_slice,
                is_full_input,
                lattice.is_sp_active,
                jp_sp_collision,
                lm_uni_count,
                history.prev1_char.is_some(),
                dctx.now_ts,
            );
            raw_usr * edge_user_scale(edge, lattice.is_sp_active, is_full_input) + cp_usr
        } else {
            0.0
        };

        let first_char = edge.text.chars().next().unwrap_or('\0');
        let typo_ext_scale = typo_external_boost_scale(edge);
        let ctx_score = if let Some(ctx) = dctx.active_ctx {
            let direct = (ctx.edge_boost(&edge.text, edge.channel, config.context.max_boost_per_edge)
                + single_char_ctx_boost(ctx, edge, lm_uni_count, config.context.max_boost_per_edge, true))
                * typo_ext_scale;
            let jp_ng_scale =
                jianpin_ctx_ngram_scale(edge, lattice.is_sp_active) * typo_ext_scale;
            let bi = if is_zh_channel(edge.channel) {
                ctx.char_bigram_boost(prev_char, first_char) * jp_ng_scale
            } else {
                0.0
            };
            let page_3g = score_page_char_ngrams(
                ctx,
                prev2_char,
                prev_char,
                &edge.text,
                edge.channel,
                is_letter_mapped_sym,
            ) * jp_ng_scale;
            direct + bi + page_3g
        } else {
            0.0
        };

        let raw_pack_score = dctx
            .active_packs
            .map(|p| {
                p.edge_boost_for_reading(
                    &edge.text,
                    &edge.syl_ids,
                    edge.channel,
                    config.dict_packs.max_boost_per_edge,
                ) * typo_ext_scale
            })
            .unwrap_or(0.0);
        let pack_score = effective_pack_boost(
            edge,
            raw_pack_score,
            lm_uni_count,
            is_full_input,
            lattice.is_sp_active,
        ) + oov_domain_lm_comp(
            edge,
            lm_uni_count,
            raw_pack_score,
            user_phrase_bonus,
            is_full_input,
            lattice.is_sp_active,
        );

        let cross_reading_pen = if dctx.lexicon.is_some()
            && is_reading_check_eligible(
                edge.channel,
                edge.is_typo,
                edge.is_abbr,
                &edge.text,
                edge.syl_ids.len(),
            )
        {
            let mut prior_buf: [(&str, &[u16]); 3] = [("", &[]); 3];
            let mut prior_len = 0usize;
            let mut total_chars = edge.syl_ids.len();
            for prev_seg in segments.iter().rev() {
                if prior_len >= 3
                    || !is_reading_check_eligible(
                        prev_seg.channel,
                        prev_seg.is_typo,
                        prev_seg.is_abbr,
                        &prev_seg.text,
                        prev_seg.syl_ids.len(),
                    )
                {
                    break;
                }
                total_chars += prev_seg.syl_ids.len();
                if total_chars > 4 {
                    break;
                }
                prior_buf[prior_len] = (prev_seg.text.as_str(), prev_seg.syl_ids.as_slice());
                prior_len += 1;
            }
            let mut tmp_cache: FxHashMap<u64, bool> = FxHashMap::default();
            check_cross_seg_mismatch_penalty(
                &prior_buf[..prior_len],
                &edge.text,
                &edge.syl_ids,
                dctx,
                &mut tmp_cache,
            )
        } else {
            0.0
        };

        let lex_score = config.decoder.lex_weight * edge.lex_log_prob
            + edge.reading_log_prob
            + cross_reading_pen;
        let eff_span = lattice.effective_span_len(edge.start, edge.end);
        let channel_score =
            edge_channel_score_with_len(edge, eff_span, config, lattice.is_sp_active);
        let switch_score = channel_switch_score(
            prev_channel,
            edge.channel,
            config.decoder.switch_penalty,
            sp_qp_splice_penalty(config),
            lattice.is_sp_active,
            jp_sp_collision,
            is_letter_mapped_sym,
        );

        let raw_parts = extract_edge_raw_parts(edge, lattice);

        segments.push(SegmentDetail {
            raw: raw_slice,
            raw_parts,
            text: edge.text.clone(),
            display_text: None,
            channel: edge.channel,
            syl_ids: edge.syl_ids.clone(),
            lm_score,
            char_lm_score,
            user_score,
            ctx_score,
            pack_score,
            typo_score: edge.typo_score,
            is_typo: edge.is_typo,
            is_abbr: edge.is_abbr,
            lex_score,
            channel_score,
            switch_score,
        });

        prev2 = prev1;
        prev1 = edge.lm_token_id;
        cprev2 = next_cprev2;
        cprev1 = next_cprev1;
        prev_channel = Some(edge.channel);
        let (np2, np1) = advance_last_two_chars(prev_char, &edge.text);
        if np1 != '\0' {
            prev2_char = if np2 != '\0' { np2 } else { prev_char };
            prev_char = np1;
        }
    }

    segments
}

pub(crate) fn extract_edge_raw_parts(edge: &LatticeEdge, lattice: &Lattice) -> Vec<String> {
    if !edge.syl_lens.is_empty() {
        let mut parts = Vec::with_capacity(edge.syl_lens.len());
        let mut pos = edge.start;
        for &slen in &edge.syl_lens {
            while pos < edge.end && lattice.is_sep[pos] {
                pos += 1;
            }
            let end = (pos + slen as usize).min(edge.end);
            if pos < end {
                parts.push(lattice.raw_slice(pos, end));
            }
            pos = end;
        }
        if !parts.is_empty() {
            return parts;
        }
    }
    if edge.channel == ChannelKind::Jianpin {
        let parts: Vec<String> = (edge.start..edge.end)
            .filter(|&k| !lattice.is_sep[k])
            .map(|k| lattice.raw_labels[k].clone())
            .collect();
        if !parts.is_empty() {
            return parts;
        }
    }
    let clean: String = (edge.start..edge.end)
        .filter(|&k| !lattice.is_sep[k])
        .map(|k| lattice.raw_labels[k].as_str())
        .collect();
    if clean.is_empty() {
        Vec::new()
    } else {
        vec![clean]
    }
}
