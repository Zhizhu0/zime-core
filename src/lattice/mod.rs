mod other_channels;
mod pinyin_channels;

use crate::config::{ChannelKind, EngineConfig};
use crate::context::{is_context_space, ContextIndex};
use crate::dict_pack::DictPackIndex;
use crate::input::{InputToken, KeyboardLayout, ResolvedToken};
use crate::lexicon::Lexicon;
use crate::lm::TrigramLM;
use crate::pinyin::ShuangpinDecoder;
use crate::user_model::{UserLexiconView, UserProfile};
use std::collections::HashMap;

pub use self::pinyin_channels::collect_start_single_char_edges;

#[derive(Debug, Clone)]
pub struct LatticeEdge {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub lm_token: String,
    pub lm_token_id: u32,
    pub char_lm_ids: Vec<u32>,
    pub syl_ids: Vec<u16>,
    /// Per-syllable raw token lengths for multi-syllable Shuangpin/Quanpin edges (empty for 1-syllable
    /// or non-pinyin edges to avoid unnecessary heap allocations).
    pub syl_lens: Vec<u8>,
    pub channel: ChannelKind,
    pub lex_log_prob: f64,
    /// Conditional pronunciation log-prior `ln(freq(char, syl) / max_syl_freq(char))` (`<= 0.0`)
    /// for single-character Chinese edges (`0.0` for primary readings and multi-char words).
    pub reading_log_prob: f64,
    pub typo_score: f64,
    /// `true` for hard physical keyboard typo fixes (adjacent-key substitution, transposition,
    /// double-tap collapse, edit-distance-1 English typo); `false` for exact, fuzzy, soft touch,
    /// and trailing-initial completion edges.
    pub is_typo: bool,
    /// `true` when at least one syllable inside this Shuangpin/Quanpin edge was matched via
    /// single-initial abbreviation rather than a complete syllable (e.g. `zhu` -> `z`+`hu` = `租户`,
    /// `mxian` -> `m`+`xian` = `明显`, `duil` -> `dui`+`l` = `对了`, `buyg` -> `bu`+`y`+`g` = `不应该`).
    pub is_abbr: bool,
}

impl LatticeEdge {
    /// True if this edge is a zero-output transparent syllable segmentation boundary (e.g. `` ` ``).
    #[inline]
    pub fn is_separator(&self) -> bool {
        self.text.is_empty() && self.channel == ChannelKind::Raw
    }
}

#[derive(Debug)]
pub struct Lattice {
    pub len: usize,
    pub raw_labels: Vec<String>,
    /// Resolved primary key character per token (e.g. `'g'` even for `TouchPoint`), so
    /// decoder heuristics (EOS punctuation check, letter-mapped symbol check, `code_prefs`)
    /// behave identically across physical keys, touchscreens, and soft-key streams.
    pub primary_chars: Vec<char>,
    pub edges_from: Vec<Vec<LatticeEdge>>,
    /// Whether Shuangpin channel is both enabled and configured with a non-empty scheme.
    pub is_sp_active: bool,
    /// Per-position flag: `true` if `is_sp_active` and `(lower_chars[i], lower_chars[i+1])`
    /// decodes to at least one exact Shuangpin syllable.
    pub sp_pair_valid: Vec<bool>,
    /// Per-position flag: `true` if token `i` is an active syllable segmentation separator (e.g. `` ` ``).
    pub is_sep: Vec<bool>,
}

impl Lattice {
    pub fn raw_slice(&self, start: usize, end: usize) -> String {
        self.raw_labels[start..end].concat()
    }

    pub fn primary_slice(&self, start: usize, end: usize) -> String {
        self.primary_chars[start..end].iter().collect()
    }

    /// Count of non-separator tokens within `[start, end)` so length-fair channel scores are not
    /// inflated when a multi-syllable word spans an internal syllable separator (e.g. `` xi`an ``).
    #[inline]
    pub fn effective_span_len(&self, start: usize, end: usize) -> usize {
        self.is_sep[start..end].iter().filter(|&&b| !b).count()
    }
}

/// Shared read-only context passed to every channel builder during lattice construction.
pub(super) struct LatticeBuildCtx<'a> {
    pub(super) resolved: &'a [ResolvedToken],
    pub(super) lower_chars: &'a [char],
    pub(super) is_sep: &'a [bool],
    pub(super) layout: &'a KeyboardLayout,
    pub(super) config: &'a EngineConfig,
    pub(super) sp_decoder: &'a ShuangpinDecoder,
    pub(super) lexicon: &'a Lexicon,
    pub(super) lm: &'a TrigramLM,
    pub(super) char_lm: Option<&'a TrigramLM>,
    pub(super) active_ctx: Option<&'a ContextIndex>,
    pub(super) active_packs: Option<&'a DictPackIndex>,
    pub(super) user: Option<&'a UserLexiconView>,
    pub(super) now_ts: u64,
}

impl<'a> LatticeBuildCtx<'a> {
    #[inline]
    pub(super) fn user_profile(&self) -> Option<&'a UserProfile> {
        self.user.map(|u| &u.profile)
    }
}

#[inline]
pub(super) fn single_char_reading_log_prob(word: &str, syl_freq: u64, lexicon: &Lexicon) -> f64 {
    if syl_freq == 0 {
        return 0.0;
    }
    let Some(max_freq) = lexicon.zh_word_freq(word) else {
        return 0.0;
    };
    if max_freq <= syl_freq {
        return 0.0;
    }
    ((syl_freq as f64) / (max_freq as f64)).ln().max(-10.0)
}

/// Reading prior for multi-char polyphonic words when the base lexicon contains both a dominant
/// standard reading and a much lower-frequency secondary/colloquial reading (e.g. `不了` at
/// `bu liao` 99999 vs `bu le` 38295). Equal-weight legitimate polyphones (`ratio >= 0.5`) stay 0.0.
#[inline]
pub(super) fn multi_char_reading_log_prob(word: &str, syl_freq: u64, lexicon: &Lexicon) -> f64 {
    if syl_freq == 0 {
        return 0.0;
    }
    let Some(max_freq) = lexicon.zh_word_freq(word) else {
        return 0.0;
    };
    if max_freq <= syl_freq {
        return 0.0;
    }
    let ratio = (syl_freq as f64) / (max_freq as f64);
    if ratio >= 0.5 {
        0.0
    } else {
        ratio.ln().max(-3.5)
    }
}

#[inline]
pub(super) fn context_zh_lm_key(surface: &str) -> String {
    let simp = crate::t2s::to_simplified(surface);
    if !simp.chars().any(is_context_space) {
        simp.into_owned()
    } else {
        simp.chars().filter(|c| !is_context_space(*c)).collect()
    }
}

#[inline]
pub(super) fn chinese_char_ids(word: &str, char_lm: Option<&TrigramLM>) -> Vec<u32> {
    let clm = match char_lm {
        Some(m) => m,
        None => return Vec::new(),
    };
    let mut ids = Vec::with_capacity(word.chars().count());
    let mut buf = [0u8; 4];
    for ch in word.chars() {
        let s = ch.encode_utf8(&mut buf);
        ids.push(clm.get_id(s));
    }
    ids
}

/// Deduplicate identical `(end, text, channel)`, keeping the highest
/// `(typo_score + lex_log_prob + reading_log_prob)`.
pub(super) fn dedup_edges(edges: Vec<LatticeEdge>) -> Vec<LatticeEdge> {
    let mut dedup: HashMap<(usize, String, ChannelKind), LatticeEdge> =
        HashMap::with_capacity(edges.len());
    for edge in edges {
        let key = (edge.end, edge.text.clone(), edge.channel);
        dedup
            .entry(key)
            .and_modify(|existing| {
                if (edge.typo_score + edge.lex_log_prob + edge.reading_log_prob)
                    > (existing.typo_score + existing.lex_log_prob + existing.reading_log_prob)
                {
                    *existing = edge.clone();
                }
            })
            .or_insert(edge);
    }
    dedup.into_values().collect()
}

/// Convenience wrapper for plain text strings (converts each char to `InputToken::PhysicalKey`).
pub fn build_lattice(
    input: &str,
    config: &EngineConfig,
    sp_decoder: &ShuangpinDecoder,
    lexicon: &Lexicon,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    context_boost_words: &[String],
) -> Lattice {
    let tokens = InputToken::from_text(input);
    let layout = config.spatial.active_layout();
    let ctx_idx = if context_boost_words.is_empty() {
        None
    } else {
        Some(ContextIndex::build(
            "",
            context_boost_words,
            lexicon,
            &config.context,
        ))
    };
    build_lattice_from_tokens_at(
        &tokens,
        &layout,
        config,
        sp_decoder,
        lexicon,
        lm,
        char_lm,
        ctx_idx.as_ref(),
        None,
        None,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_lattice_from_tokens_at(
    tokens: &[InputToken],
    layout: &KeyboardLayout,
    config: &EngineConfig,
    sp_decoder: &ShuangpinDecoder,
    lexicon: &Lexicon,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    context_index: Option<&ContextIndex>,
    dict_packs: Option<&DictPackIndex>,
    user: Option<&UserLexiconView>,
    now_ts: u64,
) -> Lattice {
    let n = tokens.len();
    let mut edges_from: Vec<Vec<LatticeEdge>> = vec![Vec::new(); n];

    if n == 0 {
        return Lattice {
            len: 0,
            raw_labels: Vec::new(),
            primary_chars: Vec::new(),
            edges_from,
            is_sp_active: false,
            sp_pair_valid: Vec::new(),
            is_sep: Vec::new(),
        };
    }

    let resolved: Vec<ResolvedToken> = tokens
        .iter()
        .map(|t| {
            t.resolve_with_typo(
                layout,
                &config.spatial,
                config.typo.enabled,
                config.typo.sub_penalty,
            )
        })
        .collect();
    let lower_chars: Vec<char> = resolved.iter().map(|r| r.primary_char).collect();
    let raw_labels: Vec<String> = resolved.iter().map(|r| r.raw_label.clone()).collect();
    let sep_char = config.syllable_separator.map(|c| c.to_ascii_lowercase());
    let has_non_sep = sep_char
        .map(|sc| resolved.iter().any(|r| r.display_char.to_ascii_lowercase() != sc))
        .unwrap_or(false);
    let is_sep: Vec<bool> = if let Some(sc) = sep_char.filter(|_| has_non_sep) {
        resolved
            .iter()
            .map(|r| !r.is_soft && r.display_char.to_ascii_lowercase() == sc)
            .collect()
    } else {
        vec![false; n]
    };
    let is_sp_active = config.channels.is_enabled(ChannelKind::Shuangpin) && sp_decoder.is_active();
    let sp_pair_valid: Vec<bool> = if is_sp_active {
        (0..n)
            .map(|i| {
                i + 1 < n
                    && !is_sep[i]
                    && !is_sep[i + 1]
                    && lower_chars[i].is_ascii_lowercase()
                    && lower_chars[i + 1].is_ascii_lowercase()
                    && !sp_decoder
                        .decode_pair_ids(lower_chars[i], lower_chars[i + 1])
                        .is_empty()
            })
            .collect()
    } else {
        vec![false; n]
    };

    let ctx = LatticeBuildCtx {
        resolved: &resolved,
        lower_chars: &lower_chars,
        is_sep: &is_sep,
        layout,
        config,
        sp_decoder,
        lexicon,
        lm,
        char_lm,
        active_ctx: context_index.filter(|c| !c.is_empty()),
        active_packs: dict_packs.filter(|p| !p.is_empty()),
        user: user.filter(|u| !u.is_empty()),
        now_ts,
    };

    let sp_cands = pinyin_channels::precompute_shuangpin_cands(&ctx);
    let qp_cands = pinyin_channels::precompute_quanpin_cands(&ctx);

    let max_sym_key_len = config
        .symbol_map
        .keys()
        .map(|k| k.chars().count())
        .max()
        .unwrap_or(0);

    for (i, slot) in edges_from.iter_mut().enumerate() {
        if is_sep[i] {
            // Transparent syllable segmentation delimiter edge (e.g. `` ` `` in `` xi`an ``)
            *slot = vec![LatticeEdge {
                start: i,
                end: i + 1,
                text: String::new(),
                lm_token: String::new(),
                lm_token_id: 0,
                char_lm_ids: Vec::new(),
                syl_ids: Vec::new(),
                syl_lens: Vec::new(),
                channel: ChannelKind::Raw,
                lex_log_prob: 0.0,
                reading_log_prob: 0.0,
                typo_score: 0.0,
                is_typo: false,
                is_abbr: false,
            }];
            continue;
        }
        let mut local_edges: Vec<LatticeEdge> = Vec::new();

        // 1. Shuangpin channel (exact + soft touch + fuzzy + typo + trailing-initial completion)
        if is_sp_active {
            pinyin_channels::emit_shuangpin_at(&ctx, i, &sp_cands, &mut local_edges);
        }

        // 2. Quanpin channel (exact + soft touch + fuzzy + typo)
        if config.channels.is_enabled(ChannelKind::Quanpin) {
            pinyin_channels::emit_quanpin_at(&ctx, i, &qp_cands, &mut local_edges);
        }

        // 3. Jianpin channel (exact + soft touch + dynamic hotword & dict-pack Jianpin)
        if config.channels.is_enabled(ChannelKind::Jianpin) {
            other_channels::emit_jianpin_at(&ctx, i, &mut local_edges);
        }

        // 4. Number channel (exact + soft touch)
        if config.channels.is_enabled(ChannelKind::Number) {
            other_channels::emit_number_at(&ctx, i, &mut local_edges);
        }

        // 5. English channel (exact + soft touch + context + dict packs + typo + user prefix completions)
        if config.channels.is_enabled(ChannelKind::English) {
            other_channels::emit_english_at(&ctx, i, &mut local_edges);
            if config.user_model.enabled {
                other_channels::emit_user_prefix_completions_at(&ctx, i, &mut local_edges);
            }
        }

        // 5.5. Space-preserving mixed-script / alphanumeric & literal code/path phrases
        other_channels::emit_overlay_phrases_at(&ctx, i, &mut local_edges);

        // 6. Symbol channel (exact + soft touch)
        if config.channels.is_enabled(ChannelKind::Symbol) && max_sym_key_len > 0 {
            other_channels::emit_symbol_at(&ctx, i, max_sym_key_len, &mut local_edges);
        }

        // 6.5. Single-letter 1-key Chinese initial candidates:
        //      - At trailing position (`i == n - 1`) in all Pinyin modes.
        //      - At non-trailing positions (`i + 1 < n`) in pure Quanpin+Jianpin mode when the
        //        following key cannot combine with `lower_chars[i]` into a Quanpin syllable
        //        (e.g. `wzazd` -> `w` + `za` + `zd` = `我咋知道`, `wqule` -> `我去了`).
        if i == n - 1 {
            pinyin_channels::emit_trailing_single_initial(&ctx, i, &mut local_edges);
        } else if !is_sp_active && config.channels.is_enabled(ChannelKind::Jianpin) {
            pinyin_channels::emit_non_trailing_single_initial(&ctx, i, &mut local_edges);
        }

        // 7. Raw fallback
        if config.decoder.allow_raw_fallback {
            other_channels::emit_raw_fallback_at(&ctx, i, &mut local_edges);
        }

        let mut deduped = dedup_edges(local_edges);
        if resolved[i].is_key_group() && deduped.len() > 160 {
            // Keep T9 beam search strictly bounded by retaining the longest & highest-prior
            // edges per start position while always keeping Raw/Symbol/Number fallbacks.
            deduped.sort_by(|a, b| {
                let pa = matches!(
                    a.channel,
                    ChannelKind::Raw | ChannelKind::Symbol | ChannelKind::Number
                );
                let pb = matches!(
                    b.channel,
                    ChannelKind::Raw | ChannelKind::Symbol | ChannelKind::Number
                );
                pb.cmp(&pa)
                    .then_with(|| (b.end - b.start).cmp(&(a.end - a.start)))
                    .then_with(|| {
                        (b.typo_score + b.lex_log_prob + b.reading_log_prob)
                            .total_cmp(&(a.typo_score + a.lex_log_prob + a.reading_log_prob))
                    })
            });
            deduped.truncate(160);
        }
        *slot = deduped;
    }

    Lattice {
        len: n,
        raw_labels,
        primary_chars: lower_chars,
        edges_from,
        is_sp_active,
        sp_pair_valid,
        is_sep,
    }
}
