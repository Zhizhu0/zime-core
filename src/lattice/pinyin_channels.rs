use super::other_channels::emit_symbol_edges;
use super::{
    chinese_char_ids, context_zh_lm_key, dedup_edges, multi_char_reading_log_prob,
    single_char_reading_log_prob, LatticeBuildCtx, LatticeEdge,
};
use crate::config::{ChannelKind, EngineConfig};
use crate::input::{InputToken, KeyboardLayout, ResolvedToken};
use crate::lexicon::{Lexicon, SyllableTrie, TrieView, WordRef};
use crate::lm::{TrigramLM, CLASS_NUM};
use crate::pinyin::{
    id_to_syllable, is_complete_single_letter_syllable, match_quanpin_ids_at,
    quanpin_initial_syllable_ids, ShuangpinDecoder,
};
use crate::typo::{token_quanpin_candidates_at, token_shuangpin_candidates};
use std::collections::HashMap;

pub(super) type SpCands = Vec<Vec<(u16, usize, f64, bool)>>;
pub(super) type QpCands = Vec<Vec<(u16, usize, f64, bool)>>;

pub(super) fn precompute_shuangpin_cands(ctx: &LatticeBuildCtx<'_>) -> SpCands {
    if !ctx.config.channels.is_enabled(ChannelKind::Shuangpin) || !ctx.sp_decoder.is_active() {
        return Vec::new();
    }
    let n = ctx.resolved.len();
    let allow_typo = ctx.config.typo.enabled;
    let allow_fuzzy = ctx.config.typo.fuzzy_enabled;
    (0..n)
        .map(|i| {
            if ctx.is_sep[i] {
                return Vec::new();
            }
            token_shuangpin_candidates(
                ctx.resolved,
                i,
                ctx.sp_decoder,
                allow_typo,
                allow_fuzzy,
                ctx.config.typo.sub_penalty,
                ctx.config.typo.transpose_penalty,
                ctx.config.typo.fuzzy_penalty,
            )
            .into_iter()
            .filter(|&(_, syl_len, _, _)| {
                !(i..((i + syl_len).min(n))).any(|k| ctx.is_sep[k])
            })
            .collect()
        })
        .collect()
}

pub(super) fn precompute_quanpin_cands(ctx: &LatticeBuildCtx<'_>) -> QpCands {
    if !ctx.config.channels.is_enabled(ChannelKind::Quanpin) {
        return Vec::new();
    }
    let n = ctx.resolved.len();
    let allow_typo = ctx.config.typo.enabled;
    let allow_fuzzy = ctx.config.typo.fuzzy_enabled;
    (0..n)
        .map(|i| {
            if ctx.is_sep[i] {
                return Vec::new();
            }
            token_quanpin_candidates_at(
                ctx.resolved,
                i,
                allow_typo,
                allow_fuzzy,
                ctx.config.typo.sub_penalty,
                ctx.config.typo.transpose_penalty,
                ctx.config.typo.fuzzy_penalty,
            )
            .into_iter()
            .filter(|&(_, syl_len, _, _)| {
                !(i..((i + syl_len).min(n))).any(|k| ctx.is_sep[k])
            })
            .collect()
        })
        .collect()
}

pub(super) fn emit_shuangpin_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    sp_cands: &[Vec<(u16, usize, f64, bool)>],
    out: &mut Vec<LatticeEdge>,
) {
    let mut syl_path: Vec<u16> = Vec::with_capacity(8);
    let mut syl_lens: Vec<u8> = Vec::with_capacity(8);
    let is_t9 = ctx.resolved[i].is_key_group();
    let edge_cap = if is_t9 { out.len() + 120 } else { usize::MAX };
    dfs_shuangpin(
        ctx,
        i,
        i,
        0,
        0,
        0,
        0.0,
        edge_cap,
        &mut syl_path,
        &mut syl_lens,
        ctx.lexicon.primary_trie(),
        sp_cands,
        out,
    );
    if let Some(overlay) = ctx.user.and_then(|u| u.overlay_trie()) {
        syl_path.clear();
        syl_lens.clear();
        let overlay_cap = if is_t9 { out.len() + 40 } else { usize::MAX };
        dfs_shuangpin(
            ctx,
            i,
            i,
            0,
            0,
            0,
            0.0,
            overlay_cap,
            &mut syl_path,
            &mut syl_lens,
            overlay,
            sp_cands,
            out,
        );
    }

    // Dynamic Chinese hotword & OOV page phrase Trie (e.g. `朱佳伟`, `廖佳文`, `你捏了捏朱佳伟`)
    if let Some(c) = ctx.active_ctx {
        if !c.zh_trie.is_empty() {
            syl_path.clear();
            syl_lens.clear();
            dfs_dynamic_shuangpin(
                ctx,
                i,
                i,
                0,
                2,
                0,
                0,
                0.0,
                &mut syl_path,
                &mut syl_lens,
                &c.zh_trie,
                sp_cands,
                false,
                out,
            );
        }
    }

    // External pluggable dictionary pack Trie (supports both multi-char terms & rare single chars)
    if let Some(packs) = ctx.active_packs {
        if !packs.zh_trie.is_empty() {
            syl_path.clear();
            syl_lens.clear();
            dfs_dynamic_shuangpin(
                ctx,
                i,
                i,
                0,
                1,
                0,
                0,
                0.0,
                &mut syl_path,
                &mut syl_lens,
                &packs.zh_trie,
                sp_cands,
                true,
                out,
            );
        }
    }

    // Cross-syllable transposition for 2- and 3-char Shuangpin words (e.g. `nhic` -> `nihc` -> `你好`)
    if ctx.config.typo.enabled && !ctx.resolved[i].is_key_group() {
        add_shuangpin_cross_transpositions(ctx, i, out);
    }
}

pub(super) fn emit_quanpin_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    qp_cands: &[Vec<(u16, usize, f64, bool)>],
    out: &mut Vec<LatticeEdge>,
) {
    let mut syl_path: Vec<u16> = Vec::with_capacity(8);
    let mut syl_lens: Vec<u8> = Vec::with_capacity(8);
    let is_t9 = ctx.resolved[i].is_key_group();
    let edge_cap = if is_t9 { out.len() + 140 } else { usize::MAX };
    dfs_quanpin(
        ctx,
        i,
        i,
        0,
        0,
        0,
        0,
        0.0,
        edge_cap,
        &mut syl_path,
        &mut syl_lens,
        ctx.lexicon.primary_trie(),
        qp_cands,
        out,
    );
    if let Some(overlay) = ctx.user.and_then(|u| u.overlay_trie()) {
        syl_path.clear();
        syl_lens.clear();
        let overlay_cap = if is_t9 { out.len() + 40 } else { usize::MAX };
        dfs_quanpin(
            ctx,
            i,
            i,
            0,
            0,
            0,
            0,
            0.0,
            overlay_cap,
            &mut syl_path,
            &mut syl_lens,
            overlay,
            qp_cands,
            out,
        );
    }

    // Dynamic Chinese hotword & OOV page phrase Trie for Quanpin (`zhujiawei` -> `朱佳伟`)
    if let Some(c) = ctx.active_ctx {
        if !c.zh_trie.is_empty() {
            syl_path.clear();
            syl_lens.clear();
            dfs_dynamic_quanpin(
                ctx,
                i,
                i,
                0,
                2,
                0,
                0,
                0,
                0.0,
                &mut syl_path,
                &mut syl_lens,
                &c.zh_trie,
                qp_cands,
                false,
                out,
            );
        }
    }

    // External pluggable dictionary pack Trie for Quanpin
    if let Some(packs) = ctx.active_packs {
        if !packs.zh_trie.is_empty() {
            syl_path.clear();
            syl_lens.clear();
            dfs_dynamic_quanpin(
                ctx,
                i,
                i,
                0,
                1,
                0,
                0,
                0,
                0.0,
                &mut syl_path,
                &mut syl_lens,
                &packs.zh_trie,
                qp_cands,
                true,
                out,
            );
        }
    }

    // Cross-syllable transposition for Quanpin words (e.g. `nhiao` / `niaho` -> `nihao` -> `你好`)
    if ctx.config.typo.enabled && !ctx.resolved[i].is_key_group() {
        add_quanpin_cross_transpositions(ctx, i, out);
    }
}

/// Emit 1-key Chinese initial candidates at the trailing key (`i == n - 1`).
pub(super) fn emit_trailing_single_initial(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.resolved.len();
    let jp_enabled = ctx.config.channels.is_enabled(ChannelKind::Jianpin);
    // Inside a multi-key buffer (`n > 1`), a trailing 1-key initial is strictly a Jianpin
    // abbreviation and must respect the `jianpin` channel switch.
    let allow_initial = if n == 1 {
        ctx.config.channels.is_enabled(ChannelKind::Shuangpin)
            || ctx.config.channels.is_enabled(ChannelKind::Quanpin)
            || jp_enabled
    } else {
        jp_enabled
    };
    if !allow_initial {
        return;
    }
    let (limit, penalty, is_standalone) = if n == 1 {
        (20, 0.0, true)
    } else {
        (8, -5.5, false)
    };
    emit_single_initial_edges(
        i,
        &ctx.resolved[i],
        ctx.sp_decoder,
        ctx.lexicon,
        ctx.user,
        ctx.config,
        ctx.lm,
        ctx.char_lm,
        limit,
        penalty,
        is_standalone,
        out,
    );
}

/// Returns `true` when `ctx.lower_chars[pos]` is a non-trailing consonant initial that does NOT
/// phonotactically combine with the immediately following token(s) into a standard Quanpin
/// syllable (consonant + vowel, or `zh`/`ch`/`sh` + vowel).
///
/// Shared by `emit_non_trailing_single_initial` and `dfs_quanpin` partial-initial matching so a
/// complete syllable (e.g. `zhe` in `tangzhe`) is never split into `z` + leftover `he`.
fn can_split_non_trailing_quanpin_initial(ctx: &LatticeBuildCtx<'_>, pos: usize) -> bool {
    let n = ctx.lower_chars.len();
    if pos + 1 >= n || ctx.is_sep[pos] || ctx.resolved[pos].is_key_group() {
        return false;
    }
    let ch = ctx.lower_chars[pos];
    if !ch.is_ascii_lowercase()
        || matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'v')
        || quanpin_initial_syllable_ids(ch).is_empty()
    {
        return false;
    }
    if !ctx.is_sep[pos + 1] {
        let next = ctx.lower_chars[pos + 1];
        if matches!(next, 'a' | 'e' | 'i' | 'o' | 'u' | 'v') {
            return false;
        }
        if matches!(ch, 'z' | 'c' | 's')
            && next == 'h'
            && pos + 2 < n
            && !ctx.is_sep[pos + 2]
            && matches!(ctx.lower_chars[pos + 2], 'a' | 'e' | 'i' | 'o' | 'u' | 'v')
        {
            return false;
        }
    }
    true
}

/// Emit 1-key Chinese initial candidates at a non-trailing position (`i + 1 < n`) in pure
/// Quanpin+Jianpin mode (Shuangpin disabled) when `lower_chars[i]` cannot combine phonotactically
/// with the following key into a Quanpin syllable (e.g. `wzazd` -> `w` + `za` + `zd` = `我咋知道`,
/// `wqule` -> `w` + `qu` + `le` = `我去了`, `nshuo` -> `n` + `shuo` = `你说`).
pub(super) fn emit_non_trailing_single_initial(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    if !can_split_non_trailing_quanpin_initial(ctx, i) {
        return;
    }
    emit_single_initial_edges(
        i,
        &ctx.resolved[i],
        ctx.sp_decoder,
        ctx.lexicon,
        ctx.user,
        ctx.config,
        ctx.lm,
        ctx.char_lm,
        6,
        -2.2,
        false,
        out,
    );
}

/// Collect exhaustive single-character / single-unit candidates starting at position `0`
/// (bypassing `max_single_char_candidates` truncation so users can page through all homophones
/// for partial / single-char commit).
#[allow(clippy::too_many_arguments)]
pub fn collect_start_single_char_edges(
    tokens: &[InputToken],
    layout: &KeyboardLayout,
    config: &EngineConfig,
    sp_decoder: &ShuangpinDecoder,
    lexicon: &Lexicon,
    user: Option<&crate::user_model::UserLexiconView>,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
) -> Vec<LatticeEdge> {
    let n = tokens.len();
    if n == 0 {
        return Vec::new();
    }

    let max_win = n.min(7);
    let resolved: Vec<ResolvedToken> = tokens[..max_win]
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
    let allow_typo = config.typo.enabled;
    let allow_fuzzy = config.typo.fuzzy_enabled;

    let mut raw_edges: Vec<LatticeEdge> = Vec::new();
    let is_t9_start = resolved[0].is_key_group();

    // 1. Shuangpin single syllable at 0..syl_len (all homophones in lexicon!)
    if config.channels.is_enabled(ChannelKind::Shuangpin) && sp_decoder.is_active() && n >= 2 {
        let sp_list = token_shuangpin_candidates(
            &resolved,
            0,
            sp_decoder,
            allow_typo,
            allow_fuzzy,
            config.typo.sub_penalty,
            config.typo.transpose_penalty,
            config.typo.fuzzy_penalty,
        );

        let tries = [Some(lexicon.primary_trie()), user.and_then(|u| u.overlay_trie())];
        for (syl_id, syl_len, pen, is_hard_typo) in sp_list {
            if is_t9_start && is_hard_typo {
                continue;
            }
            for trie in tries.into_iter().flatten() {
                if let Some(child_idx) = trie.child_of(0, syl_id) {
                    let wcnt = trie.word_count(child_idx);
                    let wlimit = if is_t9_start { wcnt.min(16) } else { wcnt };
                    for wi in 0..wlimit {
                        let entry = trie.word_at(child_idx, wi);
                        let tid = lm.get_id(entry.word);
                        let cids = chinese_char_ids(entry.word, char_lm);
                        let rlp = single_char_reading_log_prob(entry.word, entry.freq, lexicon);
                        raw_edges.push(LatticeEdge {
                            start: 0,
                            end: syl_len,
                            text: entry.word.to_string(),
                            lm_token: entry.word.to_string(),
                            lm_token_id: tid,
                            char_lm_ids: cids,
                            syl_ids: vec![syl_id],
                            syl_lens: Vec::new(),
                            channel: ChannelKind::Shuangpin,
                            lex_log_prob: entry.log_prob,
                            reading_log_prob: rlp,
                            typo_score: pen,
                            is_typo: is_hard_typo,
                            is_abbr: false,
                        });
                    }
                }
            }
        }
    }

    // 2. Quanpin single syllable at 0..len (all homophones in lexicon!)
    if config.channels.is_enabled(ChannelKind::Quanpin) {
        let qp_list = token_quanpin_candidates_at(
            &resolved,
            0,
            allow_typo,
            allow_fuzzy,
            config.typo.sub_penalty,
            config.typo.transpose_penalty,
            config.typo.fuzzy_penalty,
        );

        let tries = [Some(lexicon.primary_trie()), user.and_then(|u| u.overlay_trie())];
        for (syl_id, syl_len, pen, is_hard_typo) in qp_list {
            if is_t9_start && is_hard_typo {
                continue;
            }
            for trie in tries.into_iter().flatten() {
                if let Some(child_idx) = trie.child_of(0, syl_id) {
                    let wcnt = trie.word_count(child_idx);
                    let wlimit = if is_t9_start { wcnt.min(16) } else { wcnt };
                    for wi in 0..wlimit {
                        let entry = trie.word_at(child_idx, wi);
                        let tid = lm.get_id(entry.word);
                        let cids = chinese_char_ids(entry.word, char_lm);
                        let rlp = single_char_reading_log_prob(entry.word, entry.freq, lexicon);
                        raw_edges.push(LatticeEdge {
                            start: 0,
                            end: syl_len,
                            text: entry.word.to_string(),
                            lm_token: entry.word.to_string(),
                            lm_token_id: tid,
                            char_lm_ids: cids,
                            syl_ids: vec![syl_id],
                            syl_lens: Vec::new(),
                            channel: ChannelKind::Quanpin,
                            lex_log_prob: entry.log_prob,
                            reading_log_prob: rlp,
                            typo_score: pen,
                            is_typo: is_hard_typo,
                            is_abbr: false,
                        });
                    }
                }
            }
        }
    }

    // 3. Single-token Symbol channel at 0..1 (non-hard spatial keys only: primary + touch-boundary)
    if config.channels.is_enabled(ChannelKind::Symbol) {
        let mut key_str = String::with_capacity(4);
        for (ch, sp) in resolved[0].soft_primary_keys() {
            if sp < -6.5 {
                continue;
            }
            key_str.clear();
            key_str.push(ch);
            if let Some(symbols) = config.symbol_map.get(&key_str) {
                emit_symbol_edges(0, 1, symbols, sp, lm, char_lm, &mut raw_edges);
            }
        }
    }

    // 4. Single-token Number digit at 0..1 (non-hard spatial keys only)
    if config.channels.is_enabled(ChannelKind::Number) {
        let cids = char_lm.map(|m| vec![m.class_num_id()]).unwrap_or_default();
        for (ch, sp) in resolved[0].soft_primary_keys() {
            if sp < -6.5 {
                continue;
            }
            let mapped = if let Some(&d) = config.number_map.get(&ch) {
                Some(d)
            } else if config.allow_literal_digits && ch.is_ascii_digit() {
                Some(ch)
            } else {
                None
            };
            if let Some(d) = mapped {
                raw_edges.push(LatticeEdge {
                    start: 0,
                    end: 1,
                    text: d.to_string(),
                    lm_token: CLASS_NUM.to_string(),
                    lm_token_id: lm.class_num_id(),
                    char_lm_ids: cids.clone(),
                    syl_ids: Vec::new(),
                    syl_lens: Vec::new(),
                    channel: ChannelKind::Number,
                    lex_log_prob: -0.25,
                    reading_log_prob: 0.0,
                    typo_score: sp,
                    is_typo: false,
                    is_abbr: false,
                });
            }
        }
    }

    // 4.5. Single-letter 1-key Chinese initial candidates when `n == 1` (exhaustive up to 64 chars for paging!)
    if n == 1 {
        let allow_initial = config.channels.is_enabled(ChannelKind::Shuangpin)
            || config.channels.is_enabled(ChannelKind::Quanpin)
            || config.channels.is_enabled(ChannelKind::Jianpin);
        if allow_initial {
            emit_single_initial_edges(
                0,
                &resolved[0],
                sp_decoder,
                lexicon,
                user,
                config,
                lm,
                char_lm,
                64,
                0.0,
                true,
                &mut raw_edges,
            );
        }
    }

    dedup_edges(raw_edges)
}

/// Emit 1-key initial single-character Chinese candidates (e.g. `w->我`, `d->的`, Xiaohe `u->是`, `v->这`).
#[allow(clippy::too_many_arguments)]
fn emit_single_initial_edges(
    pos: usize,
    tok: &ResolvedToken,
    sp_decoder: &ShuangpinDecoder,
    lexicon: &Lexicon,
    user: Option<&crate::user_model::UserLexiconView>,
    config: &EngineConfig,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    limit: usize,
    base_penalty: f64,
    is_standalone: bool,
    out: &mut Vec<LatticeEdge>,
) {
    let qp_enabled = config.channels.is_enabled(ChannelKind::Quanpin);
    let jp_enabled = config.channels.is_enabled(ChannelKind::Jianpin);
    let use_shuangpin_map =
        config.channels.is_enabled(ChannelKind::Shuangpin) && sp_decoder.is_active();
    // Standalone 1-letter input uses the active Pinyin channel priority for consonant initials
    // (`w->我`, `u->是`, `d->的`) so they naturally rank above collapsed `<NUM>` class tokens.
    // Expansions of already-complete 1-key Quanpin syllables (`a -> an/ai/ang/ao`, `e -> ei/en`,
    // `o -> ou`) are never promoted onto the higher-weight Shuangpin channel.
    let base_channel = if is_standalone {
        if use_shuangpin_map {
            ChannelKind::Shuangpin
        } else if qp_enabled {
            ChannelKind::Quanpin
        } else {
            ChannelKind::Jianpin
        }
    } else if jp_enabled {
        ChannelKind::Jianpin
    } else if use_shuangpin_map {
        ChannelKind::Shuangpin
    } else {
        ChannelKind::Quanpin
    };
    let qp_expand_channel = if jp_enabled {
        ChannelKind::Jianpin
    } else {
        ChannelKind::Quanpin
    };

    // Map word -> (best_freq, best_syl_id, best_spatial_score, is_complete_qp_expansion)
    let mut best_chars: HashMap<&str, (u64, u16, f64, bool)> = HashMap::new();

    for (ch, sp) in tok.soft_primary_keys().take(2) {
        if !ch.is_ascii_lowercase() || sp < -4.5 {
            continue;
        }
        let ch_is_complete_qp = qp_enabled && is_complete_single_letter_syllable(ch);
        if ch_is_complete_qp && !jp_enabled {
            // Exact 1-key Quanpin syllable (`a`/`e`/`o`) is already emitted by the Quanpin
            // channel; do not expand it into `an`/`ai`/`ang`/`ao` when `jianpin` is disabled.
            continue;
        }
        let syl_ids: &[u16] = if use_shuangpin_map {
            sp_decoder.initial_key_syllable_ids(ch)
        } else {
            quanpin_initial_syllable_ids(ch)
        };
        let tries = [Some(lexicon.primary_trie()), user.and_then(|u| u.overlay_trie())];
        for &syl_id in syl_ids {
            // Skip exact 1-letter Quanpin syllable when Quanpin already emits it with `is_abbr = false`.
            if ch_is_complete_qp
                && id_to_syllable(syl_id)
                    .map(|s| s.len() == 1 && s.as_bytes()[0] == ch as u8)
                    .unwrap_or(false)
            {
                continue;
            }
            for trie in tries.into_iter().flatten() {
                if let Some(child_idx) = trie.child_of(0, syl_id) {
                    let take_n = trie.word_count(child_idx).min(10);
                    for wi in 0..take_n {
                        let entry = trie.word_at(child_idx, wi);
                        if entry.word.chars().count() != 1 {
                            continue;
                        }
                        let word = entry.word;
                        best_chars
                            .entry(word)
                            .and_modify(|e| {
                                if sp > e.2 || (sp == e.2 && entry.freq > e.0) {
                                    *e = (entry.freq, syl_id, sp, ch_is_complete_qp);
                                }
                            })
                            .or_insert((entry.freq, syl_id, sp, ch_is_complete_qp));
                    }
                }
            }
        }
    }

    if best_chars.is_empty() {
        return;
    }

    let mut ranked: Vec<(&str, u64, u16, f64, bool)> = best_chars
        .into_iter()
        .map(|(w, (f, sid, sp, is_qp_exp))| (w, f, sid, sp, is_qp_exp))
        .collect();
    ranked.sort_unstable_by(|a, b| b.3.total_cmp(&a.3).then_with(|| b.1.cmp(&a.1)));
    ranked.truncate(limit);

    let max_f = ranked.first().map(|x| x.1 as f64).unwrap_or(1.0).max(1.0);
    for (word, freq, syl_id, sp, is_qp_exp) in ranked {
        let tid = lm.get_id(word);
        let cids = chinese_char_ids(word, char_lm);
        let lex_lp = ((freq as f64) / max_f).ln();
        let rlp = single_char_reading_log_prob(word, freq, lexicon);
        let (channel, extra_pen) = if is_qp_exp {
            (qp_expand_channel, if is_standalone { -2.2 } else { 0.0 })
        } else {
            (base_channel, 0.0)
        };
        out.push(LatticeEdge {
            start: pos,
            end: pos + 1,
            text: word.to_string(),
            lm_token: word.to_string(),
            lm_token_id: tid,
            char_lm_ids: cids,
            syl_ids: vec![syl_id],
            syl_lens: Vec::new(),
            channel,
            lex_log_prob: lex_lp,
            reading_log_prob: rlp,
            typo_score: base_penalty + extra_pen + sp,
            is_typo: false,
            is_abbr: true,
        });
    }
}

/// Shared emission for a trie node in both Shuangpin and Quanpin DFS, preserving user-learned,
/// page-context, and dictionary-pack words beyond the standard candidate cap.
#[allow(clippy::too_many_arguments)]
fn emit_trie_node_words(
    ctx: &LatticeBuildCtx<'_>,
    trie: TrieView<'_>,
    node_idx: u32,
    start: usize,
    end: usize,
    depth: usize,
    typos_used: usize,
    is_abbr: bool,
    typo_score: f64,
    syl_path: &[u16],
    syl_lens: &[u8],
    channel: ChannelKind,
    cap: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let wcnt = trie.word_count(node_idx);
    if depth == 0 || wcnt == 0 {
        return;
    }

    let emit_entry = |entry: WordRef<'_>, out: &mut Vec<LatticeEdge>| {
        let tid = ctx.lm.get_id(entry.word);
        let cids = chinese_char_ids(entry.word, ctx.char_lm);
        let rlp = if depth == 1 {
            single_char_reading_log_prob(entry.word, entry.freq, ctx.lexicon)
        } else {
            multi_char_reading_log_prob(entry.word, entry.freq, ctx.lexicon)
        };
        out.push(LatticeEdge {
            start,
            end,
            text: entry.word.to_string(),
            lm_token: entry.word.to_string(),
            lm_token_id: tid,
            char_lm_ids: cids,
            syl_ids: syl_path.to_vec(),
            syl_lens: if depth >= 2 {
                syl_lens.to_vec()
            } else {
                Vec::new()
            },
            channel,
            lex_log_prob: entry.log_prob,
            reading_log_prob: rlp,
            typo_score,
            is_typo: typos_used > 0,
            is_abbr,
        });
    };

    let take_n = wcnt.min(cap);
    for wi in 0..take_n {
        emit_entry(trie.word_at(node_idx, wi), out);
    }

    // Never truncate user-committed, page-context, or dict-pack characters/words out of the Lattice!
    if typos_used == 0 && wcnt > cap {
        let mut ctx_extra = 0usize;
        for wi in cap..wcnt {
            let entry = trie.word_at(node_idx, wi);
            let in_user = ctx
                .user_profile()
                .map(|up| !up.unigrams.is_empty() && up.unigrams.contains_key(entry.word))
                .unwrap_or(false);
            if in_user {
                emit_entry(entry, out);
                continue;
            }
            if let Some(c) = ctx.active_ctx {
                let in_ctx = if depth == 1 {
                    ctx_extra < 6
                        && entry
                            .word
                            .chars()
                            .next()
                            .map(|ch| c.protected_chars.contains(&ch))
                            .unwrap_or(false)
                } else {
                    c.zh_boost.contains_key(entry.word)
                };
                if in_ctx {
                    emit_entry(entry, out);
                    ctx_extra += 1;
                    continue;
                }
            }
            if let Some(packs) = ctx.active_packs {
                let in_pack = if depth == 1 {
                    ctx_extra < 6
                        && entry
                            .word
                            .chars()
                            .next()
                            .map(|ch| packs.protected_chars.contains(&ch))
                            .unwrap_or(false)
                } else {
                    packs.zh_boost.contains_key(entry.word)
                };
                if in_pack {
                    emit_entry(entry, out);
                    ctx_extra += 1;
                }
            }
        }
    }
}

/// Emit trailing frequent-phrase prefix completions from `UserLexiconView` (e.g. typing `haji`
/// surfaces frequently used `哈基米` when `哈基米` is in `user_profile.zh_words`).
/// When `lexicon` already has an exact multi-char dictionary word at `syl_path` (e.g. `nihao` -> `你好`),
/// completions are marked `is_abbr = true` so the exact word stays Rank #1 while the completion
/// appears right behind it.
#[allow(clippy::too_many_arguments)]
fn emit_user_zh_prefix_completions(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    end: usize,
    syl_path: &[u16],
    syl_lens: &[u8],
    channel: ChannelKind,
    out: &mut Vec<LatticeEdge>,
) {
    let Some(user) = ctx.user else {
        return;
    };
    let completions = user.zh_prefix_completions(syl_path, ctx.now_ts, 3);
    if completions.is_empty() {
        return;
    }
    let primary_has_exact_word = {
        let pt = ctx.lexicon.primary_trie();
        let mut cur = 0u32;
        let mut ok = true;
        for &sid in syl_path {
            if let Some(next) = pt.child_of(cur, sid) {
                cur = next;
            } else {
                ok = false;
                break;
            }
        }
        ok && pt.word_count(cur) > 0
    };
    let (is_abbr, typo_score) = if primary_has_exact_word {
        (true, -1.5)
    } else {
        (false, -0.8)
    };
    for (word, full_syls, _weight, _commits) in completions {
        let tid = ctx.lm.get_id(&word);
        let cids = chinese_char_ids(&word, ctx.char_lm);
        out.push(LatticeEdge {
            start,
            end,
            text: word.clone(),
            lm_token: word,
            lm_token_id: tid,
            char_lm_ids: cids,
            syl_ids: full_syls,
            syl_lens: syl_lens.to_vec(),
            channel,
            lex_log_prob: 0.0,
            reading_log_prob: 0.0,
            typo_score,
            is_typo: false,
            is_abbr,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_shuangpin(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    pos: usize,
    depth: usize,
    node_idx: u32,
    typos_used: usize,
    typo_score: f64,
    edge_cap: usize,
    syl_path: &mut Vec<u16>,
    syl_lens: &mut Vec<u8>,
    trie: TrieView<'_>,
    sp_cands: &[Vec<(u16, usize, f64, bool)>],
    out: &mut Vec<LatticeEdge>,
) {
    if out.len() >= edge_cap {
        return;
    }
    let is_t9 = edge_cap != usize::MAX;
    let cap = if typos_used > 0 {
        if depth == 1 {
            4
        } else {
            5
        }
    } else if depth == 1 {
        if is_t9 {
            ctx.config.decoder.max_single_char_candidates.min(5)
        } else {
            ctx.config.decoder.max_single_char_candidates
        }
    } else if is_t9 {
        ctx.config.decoder.max_word_candidates.min(5)
    } else {
        ctx.config.decoder.max_word_candidates
    };
    // Do not emit isolated 1-character Shuangpin double-tap edges (`depth == 1`, consuming 3 keys
    // for 1 syllable): they lack multi-character lexicon corroboration and collide with 3-digit
    // round numbers (`qpp`=`100`, `ypp`=`600`) and 3-letter doubled English words (`see`, `too`, `app`).
    // Multi-character Shuangpin words (`depth >= 2`, e.g. `nnihc`/`nihcc` -> `你好`) continue normally.
    let suppress_isolated_double_tap = depth == 1 && typos_used > 0 && (pos - start) > 2;
    if !suppress_isolated_double_tap {
        emit_trie_node_words(
            ctx,
            trie,
            node_idx,
            start,
            pos,
            depth,
            typos_used,
            false,
            typo_score,
            syl_path,
            syl_lens,
            ChannelKind::Shuangpin,
            cap,
            out,
        );
    }

    // Advance past any explicit syllable separator tokens between syllables of a multi-char word.
    let n = sp_cands.len();
    let mut pos = pos;
    if depth >= 1 {
        while pos < n && ctx.is_sep[pos] {
            pos += 1;
        }
    }
    if pos >= n {
        if depth >= 2 && typos_used == 0 && !is_t9 {
            emit_user_zh_prefix_completions(
                ctx,
                start,
                n,
                syl_path,
                syl_lens,
                ChannelKind::Shuangpin,
                out,
            );
        }
        return;
    }

    // Trailing-initial Shuangpin word completion at the final incomplete key (`pos == n - 1`):
    // e.g. `wom` (`wo` + `m`) -> `我们`, `uih` (`shi` + `h`) -> `时候`, `nih` (`ni` + `h`) -> `你好`,
    // `lqu` (`liu` + `sh`) -> `流式`/`流失`, `jiqixtx` -> `机器学习`!
    if depth >= 1 && typos_used == 0 && pos + 1 == n && !is_t9 {
        let tok = &ctx.resolved[pos];
        let span_has_exact_jianpin = ctx.config.channels.is_enabled(ChannelKind::Jianpin) && {
            let span_key: String = ctx.lower_chars[start..n].iter().collect();
            ctx.lexicon.has_jianpin(&span_key)
                || ctx
                    .active_ctx
                    .map(|c| c.zh_jianpin.contains_key(&span_key))
                    .unwrap_or(false)
                || ctx
                    .active_packs
                    .map(|p| p.zh_jianpin.contains_key(&span_key))
                    .unwrap_or(false)
        };
        let partial_pen = if span_has_exact_jianpin { -7.5 } else { -1.2 };

        for (ch, sp) in tok.soft_primary_keys().take(2) {
            if !ch.is_ascii_lowercase() || sp < -4.5 {
                continue;
            }
            for &syl_id in ctx.sp_decoder.initial_key_syllable_ids(ch) {
                if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
                    let cwcnt = trie.word_count(child_idx);
                    if cwcnt == 0 {
                        continue;
                    }
                    syl_path.push(syl_id);
                    syl_lens.push(1);
                    for wi in 0..cwcnt.min(4) {
                        let entry = trie.word_at(child_idx, wi);
                        let tid = ctx.lm.get_id(entry.word);
                        let cids = chinese_char_ids(entry.word, ctx.char_lm);
                        out.push(LatticeEdge {
                            start,
                            end: n,
                            text: entry.word.to_string(),
                            lm_token: entry.word.to_string(),
                            lm_token_id: tid,
                            char_lm_ids: cids,
                            syl_ids: syl_path.clone(),
                            syl_lens: syl_lens.clone(),
                            channel: ChannelKind::Shuangpin,
                            lex_log_prob: entry.log_prob,
                            reading_log_prob: 0.0,
                            typo_score: typo_score + partial_pen + sp,
                            is_typo: false,
                            is_abbr: true,
                        });
                    }
                    // Also keep user-learned / context words in trailing-initial completion
                    if cwcnt > 4 {
                        for wi in 4..cwcnt {
                            let entry = trie.word_at(child_idx, wi);
                            let keep = ctx
                                .user_profile()
                                .map(|up| up.unigrams.contains_key(entry.word))
                                .unwrap_or(false)
                                || ctx
                                    .active_ctx
                                    .map(|c| c.zh_boost.contains_key(entry.word))
                                    .unwrap_or(false)
                                || ctx
                                    .active_packs
                                    .map(|p| p.zh_boost.contains_key(entry.word))
                                    .unwrap_or(false);
                            if keep {
                                let tid = ctx.lm.get_id(entry.word);
                                let cids = chinese_char_ids(entry.word, ctx.char_lm);
                                out.push(LatticeEdge {
                                    start,
                                    end: n,
                                    text: entry.word.to_string(),
                                    lm_token: entry.word.to_string(),
                                    lm_token_id: tid,
                                    char_lm_ids: cids,
                                    syl_ids: syl_path.clone(),
                                    syl_lens: syl_lens.clone(),
                                    channel: ChannelKind::Shuangpin,
                                    lex_log_prob: entry.log_prob,
                                    reading_log_prob: 0.0,
                                    typo_score: typo_score + partial_pen + sp,
                                    is_typo: false,
                                    is_abbr: true,
                                });
                            }
                        }
                    }
                    syl_lens.pop();
                    syl_path.pop();
                }
            }
        }
        return;
    }

    // 2-key non-Shuangpin trailing-initial word completion (`pos + 2 == n`, e.g. `buyg -> 不应该`,
    // `buvd -> 不知道`, `nizm -> 你怎么`): ONLY fires when the final 2 letters do NOT form a valid
    // Shuangpin syllable, so valid Shuangpin words are 100% unaffected while natural Shuangpin+Jianpin
    // abbreviations beat hard typo guesses (`不约`)!
    if depth >= 1 && typos_used == 0 && pos + 2 == n {
        let ch1 = ctx.lower_chars[pos];
        let ch2 = ctx.lower_chars[pos + 1];
        if ch1.is_ascii_lowercase()
            && ch2.is_ascii_lowercase()
            && ctx.sp_decoder.decode_pair_ids(ch1, ch2).is_empty()
        {
            for &s1 in ctx.sp_decoder.initial_key_syllable_ids(ch1) {
                if let Some(c1) = trie.child_of(node_idx, s1) {
                    syl_path.push(s1);
                    syl_lens.push(1);
                    for &s2 in ctx.sp_decoder.initial_key_syllable_ids(ch2) {
                        if let Some(c2) = trie.child_of(c1, s2) {
                            let cwcnt = trie.word_count(c2);
                            if cwcnt == 0 {
                                continue;
                            }
                            syl_path.push(s2);
                            syl_lens.push(1);
                            for wi in 0..cwcnt.min(4) {
                                let entry = trie.word_at(c2, wi);
                                let tid = ctx.lm.get_id(entry.word);
                                let cids = chinese_char_ids(entry.word, ctx.char_lm);
                                out.push(LatticeEdge {
                                    start,
                                    end: n,
                                    text: entry.word.to_string(),
                                    lm_token: entry.word.to_string(),
                                    lm_token_id: tid,
                                    char_lm_ids: cids,
                                    syl_ids: syl_path.clone(),
                                    syl_lens: syl_lens.clone(),
                                    channel: ChannelKind::Shuangpin,
                                    lex_log_prob: entry.log_prob,
                                    reading_log_prob: 0.0,
                                    typo_score: typo_score - 2.4,
                                    is_typo: false,
                                    is_abbr: true,
                                });
                            }
                            syl_lens.pop();
                            syl_path.pop();
                        }
                    }
                    syl_lens.pop();
                    syl_path.pop();
                }
            }
        }
    }

    if pos + 2 > n || (is_t9 && depth >= 4) || out.len() >= edge_cap {
        return;
    }

    let max_typos = ctx.config.typo.max_word_typos;
    for &(syl_id, syl_len, pen, is_hard_typo) in &sp_cands[pos] {
        if out.len() >= edge_cap {
            break;
        }
        if pos + syl_len > n {
            continue;
        }
        let next_typos = if is_hard_typo {
            typos_used + 1
        } else {
            typos_used
        };
        if next_typos > max_typos {
            continue;
        }
        let next_score = typo_score + pen;
        if next_score < -9.5 {
            continue;
        }
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            syl_path.push(syl_id);
            syl_lens.push(syl_len as u8);
            dfs_shuangpin(
                ctx,
                start,
                pos + syl_len,
                depth + 1,
                child_idx,
                next_typos,
                next_score,
                edge_cap,
                syl_path,
                syl_lens,
                trie,
                sp_cands,
                out,
            );
            syl_lens.pop();
            syl_path.pop();
        }
    }
}

/// Compute a realistic lexicon log-prior for an external `DictPackIndex` Chinese entry
/// relative to the base lexicon at the same `syl_path`, preventing rare/OOV encyclopedic entries
/// (e.g. `中江` / `长堤` / `渠县`) from masquerading as `lex_log_prob = 0.0` (top-ranked) and
/// overwriting their real base-lexicon frequency penalty during edge deduplication.
fn pack_zh_lex_log_prob(lexicon: &Lexicon, syl_path: &[u16], word: &str) -> f64 {
    if syl_path.is_empty() {
        return 0.0;
    }
    let primary = lexicon.primary_trie();
    let mut node_idx = 0u32;
    for &sid in syl_path {
        let Some(next) = primary.child_of(node_idx, sid) else {
            return 0.0;
        };
        node_idx = next;
    }
    if primary.word_count(node_idx) == 0 {
        return 0.0;
    }
    let top_freq = primary.word_at(node_idx, 0).freq.max(1) as f64;
    if let Some(wf) = lexicon.zh_word_freq(word) {
        ((wf.max(1) as f64) / top_freq).ln().clamp(-6.0, 0.0)
    } else if top_freq >= 5_000.0 {
        (1_500.0 / top_freq).ln().clamp(-5.0, -0.5)
    } else {
        -0.35
    }
}

/// Walk a dynamic `SyllableTrie` (`ContextIndex.zh_trie` or `DictPackIndex.zh_trie`)
/// in Shuangpin mode, including trailing-initial completion (`vujxw` -> `朱佳伟`).
#[allow(clippy::too_many_arguments)]
fn dfs_dynamic_shuangpin(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    pos: usize,
    depth: usize,
    min_depth: usize,
    node_idx: u32,
    typos_used: usize,
    typo_score: f64,
    syl_path: &mut Vec<u16>,
    syl_lens: &mut Vec<u8>,
    trie: &SyllableTrie,
    sp_cands: &[Vec<(u16, usize, f64, bool)>],
    is_dict_pack: bool,
    out: &mut Vec<LatticeEdge>,
) {
    let node = &trie.nodes[node_idx as usize];
    let suppress_isolated_double_tap = depth == 1 && typos_used > 0 && (pos - start) > 2;
    if depth >= min_depth && !suppress_isolated_double_tap && !node.words.is_empty() {
        for entry in node.words.iter().take(6) {
            let lm_key = context_zh_lm_key(&entry.word);
            let tid = ctx.lm.get_id(&lm_key);
            let cids = chinese_char_ids(&lm_key, ctx.char_lm);
            let lex_lp = if is_dict_pack {
                pack_zh_lex_log_prob(ctx.lexicon, syl_path, &entry.word)
            } else {
                0.0
            };
            out.push(LatticeEdge {
                start,
                end: pos,
                text: entry.word.clone(),
                lm_token: lm_key,
                lm_token_id: tid,
                char_lm_ids: cids,
                syl_ids: syl_path.clone(),
                syl_lens: if depth >= 2 {
                    syl_lens.clone()
                } else {
                    Vec::new()
                },
                channel: ChannelKind::Shuangpin,
                lex_log_prob: lex_lp,
                reading_log_prob: 0.0,
                typo_score,
                is_typo: typos_used > 0,
                is_abbr: false,
            });
        }
    }

    if depth >= 12 {
        return;
    }

    let n = sp_cands.len();
    let mut pos = pos;
    if depth >= 1 {
        while pos < n && ctx.is_sep[pos] {
            pos += 1;
        }
    }
    if pos >= n {
        return;
    }
    // Trailing-initial completion for OOV hotwords (e.g. `vujxw` -> `朱佳伟` / `朱佳偉`)
    if depth >= 1 && typos_used == 0 && pos + 1 == n && !ctx.resolved[pos].is_key_group() {
        let tok = &ctx.resolved[pos];
        for (ch, sp) in tok.soft_primary_keys().take(2) {
            if !ch.is_ascii_lowercase() || sp < -4.5 {
                continue;
            }
            for &syl_id in ctx.sp_decoder.initial_key_syllable_ids(ch) {
                if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
                    let child = &trie.nodes[child_idx as usize];
                    if child.words.is_empty() {
                        continue;
                    }
                    syl_path.push(syl_id);
                    syl_lens.push(1);
                    for entry in child.words.iter().take(4) {
                        let lm_key = context_zh_lm_key(&entry.word);
                        let tid = ctx.lm.get_id(&lm_key);
                        let cids = chinese_char_ids(&lm_key, ctx.char_lm);
                        let lex_lp = if is_dict_pack {
                            pack_zh_lex_log_prob(ctx.lexicon, syl_path, &entry.word)
                        } else {
                            0.0
                        };
                        out.push(LatticeEdge {
                            start,
                            end: n,
                            text: entry.word.clone(),
                            lm_token: lm_key,
                            lm_token_id: tid,
                            char_lm_ids: cids,
                            syl_ids: syl_path.clone(),
                            syl_lens: syl_lens.clone(),
                            channel: ChannelKind::Shuangpin,
                            lex_log_prob: lex_lp,
                            reading_log_prob: 0.0,
                            typo_score: typo_score - 1.2 + sp,
                            is_typo: false,
                            is_abbr: true,
                        });
                    }
                    syl_lens.pop();
                    syl_path.pop();
                }
            }
        }
        return;
    }

    if pos + 2 > n {
        return;
    }

    let max_typos = ctx.config.typo.max_word_typos;
    for &(syl_id, syl_len, pen, is_hard_typo) in &sp_cands[pos] {
        if pos + syl_len > n {
            continue;
        }
        let next_typos = if is_hard_typo {
            typos_used + 1
        } else {
            typos_used
        };
        if next_typos > max_typos {
            continue;
        }
        let next_score = typo_score + pen;
        if next_score < -9.5 {
            continue;
        }
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            syl_path.push(syl_id);
            syl_lens.push(syl_len as u8);
            dfs_dynamic_shuangpin(
                ctx,
                start,
                pos + syl_len,
                depth + 1,
                min_depth,
                child_idx,
                next_typos,
                next_score,
                syl_path,
                syl_lens,
                trie,
                sp_cands,
                is_dict_pack,
                out,
            );
            syl_lens.pop();
            syl_path.pop();
        }
    }
}

/// Walk a dynamic `SyllableTrie` (`ContextIndex.zh_trie` or `DictPackIndex.zh_trie`) in Quanpin mode.
#[allow(clippy::too_many_arguments)]
fn dfs_dynamic_quanpin(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    pos: usize,
    depth: usize,
    min_depth: usize,
    node_idx: u32,
    typos_used: usize,
    abbr_used: usize,
    typo_score: f64,
    syl_path: &mut Vec<u16>,
    syl_lens: &mut Vec<u8>,
    trie: &SyllableTrie,
    qp_cands: &[Vec<(u16, usize, f64, bool)>],
    is_dict_pack: bool,
    out: &mut Vec<LatticeEdge>,
) {
    let node = &trie.nodes[node_idx as usize];
    let n = qp_cands.len();
    let ends_with_split_complete_syllable = abbr_used > 0
        && pos < n
        && syl_lens.last() == Some(&1)
        && pos > start
        && !can_split_non_trailing_quanpin_initial(ctx, pos - 1);
    // Only emit words that include at least one full Quanpin syllable (`abbr_used < depth`);
    // pure all-initial sequences are handled by the dedicated Jianpin channel.
    // Also never truncate-emit a word ending in a 1-key initial when that key combines
    // phonotactically with the following leftover letters into a complete syllable (e.g.
    // `tangz` + leftover `he` in `tangzhe`), while still allowing recursion like `z` + `hu` -> `租户`.
    if depth >= min_depth
        && abbr_used < depth
        && !ends_with_split_complete_syllable
        && !node.words.is_empty()
    {
        let cap = if abbr_used > 0 { 4 } else { 6 };
        for entry in node.words.iter().take(cap) {
            let lm_key = context_zh_lm_key(&entry.word);
            let tid = ctx.lm.get_id(&lm_key);
            let cids = chinese_char_ids(&lm_key, ctx.char_lm);
            let lex_lp = if is_dict_pack {
                pack_zh_lex_log_prob(ctx.lexicon, syl_path, &entry.word)
            } else {
                0.0
            };
            out.push(LatticeEdge {
                start,
                end: pos,
                text: entry.word.clone(),
                lm_token: lm_key,
                lm_token_id: tid,
                char_lm_ids: cids,
                syl_ids: syl_path.clone(),
                syl_lens: if depth >= 2 {
                    syl_lens.clone()
                } else {
                    Vec::new()
                },
                channel: ChannelKind::Quanpin,
                lex_log_prob: lex_lp,
                reading_log_prob: 0.0,
                typo_score,
                is_typo: typos_used > 0,
                is_abbr: abbr_used > 0,
            });
        }
    }

    if depth >= 12 {
        return;
    }
    let n = qp_cands.len();
    let mut pos = pos;
    if depth >= 1 {
        while pos < n && ctx.is_sep[pos] {
            pos += 1;
        }
    }
    if pos >= n {
        return;
    }

    let max_typos = ctx.config.typo.max_word_typos;
    for &(syl_id, syl_len, pen, is_hard_typo) in &qp_cands[pos] {
        let next_typos = if is_hard_typo {
            typos_used + 1
        } else {
            typos_used
        };
        if next_typos > max_typos {
            continue;
        }
        // Avoid mixing hard typos with single-initial abbreviation in the same word
        if is_hard_typo && abbr_used > 0 {
            continue;
        }
        let next_score = typo_score + pen;
        if next_score < -9.5 {
            continue;
        }
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            syl_path.push(syl_id);
            syl_lens.push(syl_len as u8);
            dfs_dynamic_quanpin(
                ctx,
                start,
                pos + syl_len,
                depth + 1,
                min_depth,
                child_idx,
                next_typos,
                abbr_used,
                next_score,
                syl_path,
                syl_lens,
                trie,
                qp_cands,
                is_dict_pack,
                out,
            );
            syl_lens.pop();
            syl_path.pop();
        }
    }

    // Pure Quanpin mode (Shuangpin disabled or unconfigured):
    // Support partial-initial matching (leading, mid-word, and trailing) for dynamic
    // ContextIndex and DictPackIndex phrases (e.g. `zhidfyue` -> `质的飞跃`), matching
    // `dfs_quanpin`'s phonotactic and fan-out rules.
    let sp_active =
        ctx.config.channels.is_enabled(ChannelKind::Shuangpin) && ctx.sp_decoder.is_active();
    let jp_enabled = ctx.config.channels.is_enabled(ChannelKind::Jianpin);
    let max_abbr = if depth > abbr_used { 3 } else { 1 };
    if !sp_active
        && jp_enabled
        && !ctx.resolved[start].is_key_group()
        && depth < 6
        && typos_used == 0
        && abbr_used < max_abbr
        && (depth >= 1 || pos + 1 < n)
    {
        let is_trailing = pos + 1 == n;
        if is_trailing {
            let tok = &ctx.resolved[pos];
            let soft_cap = if tok.is_soft { 2 } else { 1 };
            for &(ch, sp) in tok.soft_keys.iter().take(soft_cap) {
                if !ch.is_ascii_lowercase() || sp < -4.5 {
                    continue;
                }
                let trail_pen = if is_complete_single_letter_syllable(ch) {
                    -3.0
                } else {
                    -1.2
                };
                let next_score = typo_score + trail_pen + sp;
                if next_score < -9.5 {
                    continue;
                }
                for &syl_id in quanpin_initial_syllable_ids(ch) {
                    if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
                        syl_path.push(syl_id);
                        syl_lens.push(1);
                        dfs_dynamic_quanpin(
                            ctx,
                            start,
                            n,
                            depth + 1,
                            min_depth,
                            child_idx,
                            0,
                            abbr_used + 1,
                            next_score,
                            syl_path,
                            syl_lens,
                            trie,
                            qp_cands,
                            is_dict_pack,
                            out,
                        );
                        syl_lens.pop();
                        syl_path.pop();
                    }
                }
            }
        } else {
            let ch = ctx.lower_chars[pos];
            if ch.is_ascii_lowercase() {
                let next_score = typo_score - 1.8;
                if next_score >= -9.5 {
                    for &syl_id in quanpin_initial_syllable_ids(ch) {
                        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
                            syl_path.push(syl_id);
                            syl_lens.push(1);
                            dfs_dynamic_quanpin(
                                ctx,
                                start,
                                pos + 1,
                                depth + 1,
                                min_depth,
                                child_idx,
                                0,
                                abbr_used + 1,
                                next_score,
                                syl_path,
                                syl_lens,
                                trie,
                                qp_cands,
                                is_dict_pack,
                                out,
                            );
                            syl_lens.pop();
                            syl_path.pop();
                        }
                    }
                }
            }
        }
    }
}

fn trie_has_exact_sp_word(
    slice: &[char],
    pos: usize,
    node_idx: u32,
    sp_decoder: &ShuangpinDecoder,
    trie: TrieView<'_>,
) -> bool {
    if pos == slice.len() {
        return trie.word_count(node_idx) > 0;
    }
    if pos + 2 > slice.len() {
        return false;
    }
    for &syl_id in sp_decoder.decode_pair_ids(slice[pos], slice[pos + 1]) {
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            if trie_has_exact_sp_word(slice, pos + 2, child_idx, sp_decoder, trie) {
                return true;
            }
        }
    }
    false
}

fn dyn_trie_has_exact_sp_word(
    slice: &[char],
    pos: usize,
    node_idx: u32,
    sp_decoder: &ShuangpinDecoder,
    trie: &SyllableTrie,
) -> bool {
    if pos == slice.len() {
        return !trie.nodes[node_idx as usize].words.is_empty();
    }
    if pos + 2 > slice.len() {
        return false;
    }
    for &syl_id in sp_decoder.decode_pair_ids(slice[pos], slice[pos + 1]) {
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            if dyn_trie_has_exact_sp_word(slice, pos + 2, child_idx, sp_decoder, trie) {
                return true;
            }
        }
    }
    false
}

fn add_shuangpin_cross_transpositions(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.lower_chars.len();
    let has_exact_word = |s: &[char]| -> bool {
        trie_has_exact_sp_word(s, 0, 0, ctx.sp_decoder, ctx.lexicon.primary_trie())
            || ctx
                .user
                .and_then(|u| u.overlay_trie())
                .map(|ov| trie_has_exact_sp_word(s, 0, 0, ctx.sp_decoder, ov))
                .unwrap_or(false)
            || ctx
                .active_ctx
                .map(|c| {
                    !c.zh_trie.is_empty()
                        && dyn_trie_has_exact_sp_word(s, 0, 0, ctx.sp_decoder, &c.zh_trie)
                })
                .unwrap_or(false)
            || ctx
                .active_packs
                .map(|p| {
                    !p.zh_trie.is_empty()
                        && dyn_trie_has_exact_sp_word(s, 0, 0, ctx.sp_decoder, &p.zh_trie)
                })
                .unwrap_or(false)
    };

    for span in [4usize, 6usize] {
        if start + span > n {
            continue;
        }
        if !ctx.lower_chars[start..start + span]
            .iter()
            .all(|c| c.is_ascii_lowercase())
        {
            continue;
        }
        let orig = &ctx.lower_chars[start..start + span];
        // Never rewrite an exact multi-char Shuangpin dictionary word into another word
        // via cross-syllable transposition (e.g. `dazi` (`打字`) <-> `dzai` (`都爱`)).
        if has_exact_word(orig) {
            continue;
        }
        let mut buf = ['\0'; 6];
        buf[..span].copy_from_slice(orig);
        let mut boundary = 1usize;
        while boundary + 1 < span {
            if buf[boundary] != buf[boundary + 1] {
                let win_start = boundary - 1;
                let win_end = boundary + 3;
                // For 3-char spans (`wodzai`), also skip if the swapped 2-syllable window
                // (`dzai` -> `都爱`, `wodz` -> `我都`) is already an exact dictionary word!
                if span == 6 && has_exact_word(&orig[win_start..win_end]) {
                    boundary += 2;
                    continue;
                }
                let both_valid_syllables = !ctx
                    .sp_decoder
                    .decode_pair_ids(orig[win_start], orig[win_start + 1])
                    .is_empty()
                    && !ctx
                        .sp_decoder
                        .decode_pair_ids(orig[win_start + 2], orig[win_start + 3])
                        .is_empty();
                let penalty = if both_valid_syllables {
                    ctx.config.typo.transpose_penalty - 2.0
                } else {
                    ctx.config.typo.transpose_penalty
                };

                buf.swap(boundary, boundary + 1);
                match_exact_shuangpin_slice(
                    ctx,
                    start,
                    start + span,
                    &buf[..span],
                    0,
                    0,
                    ctx.lexicon.primary_trie(),
                    penalty,
                    out,
                );
                if let Some(overlay) = ctx.user.and_then(|u| u.overlay_trie()) {
                    match_exact_shuangpin_slice(
                        ctx,
                        start,
                        start + span,
                        &buf[..span],
                        0,
                        0,
                        overlay,
                        penalty,
                        out,
                    );
                }
                buf.swap(boundary, boundary + 1);
            }
            boundary += 2;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_exact_shuangpin_slice(
    ctx: &LatticeBuildCtx<'_>,
    orig_start: usize,
    orig_end: usize,
    slice: &[char],
    pos: usize,
    node_idx: u32,
    trie: TrieView<'_>,
    penalty: f64,
    out: &mut Vec<LatticeEdge>,
) {
    if pos == slice.len() {
        let take_n = trie.word_count(node_idx).min(4);
        for wi in 0..take_n {
            let entry = trie.word_at(node_idx, wi);
            let tid = ctx.lm.get_id(entry.word);
            let cids = chinese_char_ids(entry.word, ctx.char_lm);
            out.push(LatticeEdge {
                start: orig_start,
                end: orig_end,
                text: entry.word.to_string(),
                lm_token: entry.word.to_string(),
                lm_token_id: tid,
                char_lm_ids: cids,
                syl_ids: Vec::new(),
                syl_lens: Vec::new(),
                channel: ChannelKind::Shuangpin,
                lex_log_prob: entry.log_prob,
                reading_log_prob: 0.0,
                typo_score: penalty,
                is_typo: true,
                is_abbr: false,
            });
        }
        return;
    }
    if pos + 2 > slice.len() {
        return;
    }
    for &syl_id in ctx.sp_decoder.decode_pair_ids(slice[pos], slice[pos + 1]) {
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            match_exact_shuangpin_slice(
                ctx,
                orig_start,
                orig_end,
                slice,
                pos + 2,
                child_idx,
                trie,
                penalty,
                out,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_quanpin(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    pos: usize,
    depth: usize,
    node_idx: u32,
    typos_used: usize,
    abbr_used: usize,
    typo_score: f64,
    edge_cap: usize,
    syl_path: &mut Vec<u16>,
    syl_lens: &mut Vec<u8>,
    trie: TrieView<'_>,
    qp_cands: &[Vec<(u16, usize, f64, bool)>],
    out: &mut Vec<LatticeEdge>,
) {
    if out.len() >= edge_cap {
        return;
    }
    let is_t9 = edge_cap != usize::MAX;
    let cap = if typos_used > 0 || abbr_used > 0 {
        if depth == 1 {
            3
        } else {
            5
        }
    } else if depth == 1 {
        if is_t9 {
            ctx.config.decoder.max_single_char_candidates.min(6)
        } else {
            ctx.config.decoder.max_single_char_candidates
        }
    } else if is_t9 {
        ctx.config.decoder.max_word_candidates.min(5)
    } else {
        ctx.config.decoder.max_word_candidates
    };
    let n = qp_cands.len();
    let ends_with_split_complete_syllable = abbr_used > 0
        && pos < n
        && syl_lens.last() == Some(&1)
        && pos > start
        && !can_split_non_trailing_quanpin_initial(ctx, pos - 1);
    // Only emit words that include at least one full Quanpin syllable (`abbr_used < depth`);
    // all-initial sequences (e.g. `zdfy`) belong to the dedicated Jianpin channel.
    // Also never truncate-emit a word ending in a 1-key initial when that key combines
    // phonotactically with the following leftover letters into a complete syllable (e.g.
    // `tangz` + leftover `he` in `tangzhe`), while still allowing recursion like `z` + `hu` -> `租户`.
    if abbr_used < depth && !ends_with_split_complete_syllable {
        emit_trie_node_words(
            ctx,
            trie,
            node_idx,
            start,
            pos,
            depth,
            typos_used,
            abbr_used > 0,
            typo_score,
            syl_path,
            syl_lens,
            ChannelKind::Quanpin,
            cap,
            out,
        );
    }

    let n = qp_cands.len();
    let mut pos = pos;
    if depth >= 1 {
        while pos < n && ctx.is_sep[pos] {
            pos += 1;
        }
    }
    if pos >= n || (is_t9 && depth >= 4) || out.len() >= edge_cap {
        if pos >= n && depth >= 2 && typos_used == 0 && abbr_used == 0 && !is_t9 {
            emit_user_zh_prefix_completions(
                ctx,
                start,
                n,
                syl_path,
                syl_lens,
                ChannelKind::Quanpin,
                out,
            );
        }
        return;
    }

    let max_typos = ctx.config.typo.max_word_typos;
    for &(syl_id, syl_len, pen, is_hard_typo) in &qp_cands[pos] {
        if out.len() >= edge_cap {
            break;
        }
        let next_typos = if is_hard_typo {
            typos_used + 1
        } else {
            typos_used
        };
        if next_typos > max_typos {
            continue;
        }
        // Avoid mixing hard typos with single-initial abbreviation in the same word
        if is_hard_typo && abbr_used > 0 {
            continue;
        }
        let next_score = typo_score + pen;
        if next_score < -9.5 {
            continue;
        }
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            syl_path.push(syl_id);
            syl_lens.push(syl_len as u8);
            dfs_quanpin(
                ctx,
                start,
                pos + syl_len,
                depth + 1,
                child_idx,
                next_typos,
                abbr_used,
                next_score,
                edge_cap,
                syl_path,
                syl_lens,
                trie,
                qp_cands,
                out,
            );
            syl_lens.pop();
            syl_path.pop();
        }
    }

    // Pure Quanpin mode (Shuangpin disabled or unconfigured):
    // Support partial-initial Quanpin words — leading-initial (`mxian` -> `明显`, `mguo` -> `美国`),
    // mid-word single-initial(s) (`nandshuo` -> `难道说`, `zhidfyue` -> `质的飞跃`),
    // and trailing-initial (`duil` -> `对了`).
    // Once at least one full syllable has anchored the trie path (`depth > abbr_used`), the
    // subtree is narrow enough to allow up to 3 single-initial abbreviations; before any full
    // syllable is matched (`depth == abbr_used`), allow at most 1 leading initial to avoid
    // quadratic fan-out at the root.
    let sp_active =
        ctx.config.channels.is_enabled(ChannelKind::Shuangpin) && ctx.sp_decoder.is_active();
    let jp_enabled = ctx.config.channels.is_enabled(ChannelKind::Jianpin);
    let max_abbr = if depth > abbr_used { 3 } else { 1 };
    if !sp_active
        && jp_enabled
        && !is_t9
        && depth < 6
        && typos_used == 0
        && abbr_used < max_abbr
        && (depth >= 1 || pos + 1 < n)
    {
        let ch = ctx.lower_chars[pos];
        if ch.is_ascii_lowercase() {
            let is_trailing = pos + 1 == n;
            let pen = if depth == 0 {
                -1.8
            } else if is_trailing {
                if is_complete_single_letter_syllable(ch) {
                    -3.0
                } else {
                    -1.2
                }
            } else {
                -1.8
            };
            let next_score = typo_score + pen;
            if next_score >= -9.5 {
                for &syl_id in quanpin_initial_syllable_ids(ch) {
                    if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
                        syl_path.push(syl_id);
                        syl_lens.push(1);
                        dfs_quanpin(
                            ctx,
                            start,
                            pos + 1,
                            depth + 1,
                            child_idx,
                            0,
                            abbr_used + 1,
                            next_score,
                            edge_cap,
                            syl_path,
                            syl_lens,
                            trie,
                            qp_cands,
                            out,
                        );
                        syl_lens.pop();
                        syl_path.pop();
                    }
                }
            }
        }
    }
}

fn trie_has_exact_qp_word(
    slice: &[char],
    pos: usize,
    depth: usize,
    node_idx: u32,
    trie: TrieView<'_>,
) -> bool {
    if pos == slice.len() {
        return depth >= 2 && trie.word_count(node_idx) > 0;
    }
    for (syl_id, syl_len) in match_quanpin_ids_at(slice, pos) {
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            if trie_has_exact_qp_word(slice, pos + syl_len, depth + 1, child_idx, trie) {
                return true;
            }
        }
    }
    false
}

fn dyn_trie_has_exact_qp_word(
    slice: &[char],
    pos: usize,
    depth: usize,
    node_idx: u32,
    trie: &SyllableTrie,
) -> bool {
    if pos == slice.len() {
        return depth >= 2 && !trie.nodes[node_idx as usize].words.is_empty();
    }
    for (syl_id, syl_len) in match_quanpin_ids_at(slice, pos) {
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            if dyn_trie_has_exact_qp_word(slice, pos + syl_len, depth + 1, child_idx, trie) {
                return true;
            }
        }
    }
    false
}

fn can_exact_quanpin_segment(slice: &[char]) -> bool {
    let n = slice.len();
    let mut reachable = 1u16;
    for i in 0..n {
        if (reachable & (1u16 << i)) == 0 {
            continue;
        }
        for (_, syl_len) in match_quanpin_ids_at(slice, i) {
            if i + syl_len <= n {
                reachable |= 1u16 << (i + syl_len);
            }
        }
    }
    (reachable & (1u16 << n)) != 0
}

fn add_quanpin_cross_transpositions(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.lower_chars.len();
    let max_span = (n - start).min(8);
    let ascii_len = (0..max_span)
        .take_while(|&k| ctx.lower_chars[start + k].is_ascii_lowercase())
        .count();

    let has_exact_word = |s: &[char]| -> bool {
        trie_has_exact_qp_word(s, 0, 0, 0, ctx.lexicon.primary_trie())
            || ctx
                .user
                .and_then(|u| u.overlay_trie())
                .map(|ov| trie_has_exact_qp_word(s, 0, 0, 0, ov))
                .unwrap_or(false)
            || ctx
                .active_ctx
                .map(|c| !c.zh_trie.is_empty() && dyn_trie_has_exact_qp_word(s, 0, 0, 0, &c.zh_trie))
                .unwrap_or(false)
            || ctx
                .active_packs
                .map(|p| !p.zh_trie.is_empty() && dyn_trie_has_exact_qp_word(s, 0, 0, 0, &p.zh_trie))
                .unwrap_or(false)
    };

    let mut buf = ['\0'; 8];
    for span in 4..=ascii_len {
        let orig = &ctx.lower_chars[start..start + span];
        if has_exact_word(orig) {
            continue;
        }
        let penalty = if can_exact_quanpin_segment(orig) {
            ctx.config.typo.transpose_penalty - 2.0
        } else {
            ctx.config.typo.transpose_penalty
        };
        buf[..span].copy_from_slice(orig);
        for k in 0..(span - 1) {
            if buf[k] == buf[k + 1] {
                continue;
            }
            buf.swap(k, k + 1);
            match_exact_quanpin_slice(
                ctx,
                start,
                start + span,
                &buf[..span],
                0,
                0,
                0,
                ctx.lexicon.primary_trie(),
                penalty,
                out,
            );
            if let Some(overlay) = ctx.user.and_then(|u| u.overlay_trie()) {
                match_exact_quanpin_slice(
                    ctx,
                    start,
                    start + span,
                    &buf[..span],
                    0,
                    0,
                    0,
                    overlay,
                    penalty,
                    out,
                );
            }
            buf.swap(k, k + 1);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_exact_quanpin_slice(
    ctx: &LatticeBuildCtx<'_>,
    orig_start: usize,
    orig_end: usize,
    slice: &[char],
    pos: usize,
    depth: usize,
    node_idx: u32,
    trie: TrieView<'_>,
    penalty: f64,
    out: &mut Vec<LatticeEdge>,
) {
    if pos == slice.len() {
        if depth >= 2 {
            let take_n = trie.word_count(node_idx).min(3);
            for wi in 0..take_n {
                let entry = trie.word_at(node_idx, wi);
                let tid = ctx.lm.get_id(entry.word);
                let cids = chinese_char_ids(entry.word, ctx.char_lm);
                out.push(LatticeEdge {
                    start: orig_start,
                    end: orig_end,
                    text: entry.word.to_string(),
                    lm_token: entry.word.to_string(),
                    lm_token_id: tid,
                    char_lm_ids: cids,
                    syl_ids: Vec::new(),
                    syl_lens: Vec::new(),
                    channel: ChannelKind::Quanpin,
                    lex_log_prob: entry.log_prob,
                    reading_log_prob: 0.0,
                    typo_score: penalty,
                    is_typo: true,
                    is_abbr: false,
                });
            }
        }
        return;
    }
    for (syl_id, syl_len) in match_quanpin_ids_at(slice, pos) {
        if let Some(child_idx) = trie.child_of(node_idx, syl_id) {
            match_exact_quanpin_slice(
                ctx,
                orig_start,
                orig_end,
                slice,
                pos + syl_len,
                depth + 1,
                child_idx,
                trie,
                penalty,
                out,
            );
        }
    }
}
