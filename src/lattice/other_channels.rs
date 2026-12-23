use super::{chinese_char_ids, context_zh_lm_key, LatticeBuildCtx, LatticeEdge};
use crate::config::{ChannelKind, EngineConfig};
use crate::context::{is_code_compound_char, is_context_space, MixedAtom, MixedPhrase};
use crate::lm::{TrigramLM, CLASS_ENG, CLASS_NUM, CLASS_SYM, UNK};
use crate::pinyin::{match_quanpin_ids_at, ShuangpinDecoder};
use crate::typo::english_typo_penalty;
use std::collections::HashMap;

pub(super) fn emit_jianpin_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.resolved.len();
    let min_len = ctx.config.decoder.jianpin_min_len.max(2);
    let user_max_jp = ctx.user.map(|u| u.max_jianpin_len).unwrap_or(0);
    let ctx_max_jp = ctx.active_ctx.map(|c| c.max_zh_jianpin_len).unwrap_or(0);
    let pack_max_jp = ctx.active_packs.map(|p| p.max_zh_jianpin_len).unwrap_or(0);
    let max_len = ctx
        .lexicon
        .max_jianpin_len
        .max(user_max_jp)
        .max(ctx_max_jp)
        .max(pack_max_jp)
        .min(n - i);
    if max_len < min_len {
        return;
    }

    // Unified token pipeline: works identically for physical keys, touch coordinates, and soft keys!
    // Expands non-hard spatial candidates (`soft_primary_keys`, capped at 2) and queries base lexicon,
    // user Jianpin overlay, active context Jianpin, and dictionary-pack Jianpin uniformly.
    let mut partials: Vec<(String, f64)> = vec![(String::new(), 0.0)];
    let is_t9 = ctx.resolved[i].is_key_group();
    let eff_max_len = if is_t9 { max_len.min(4) } else { max_len };
    for len in 1..=eff_max_len {
        let tok = &ctx.resolved[i + len - 1];
        let take_n = if tok.is_key_group() { 4 } else { 2 };
        let mut next_partials: HashMap<String, f64> = HashMap::new();
        for (prefix, sc) in &partials {
            for (ch, sp) in tok.soft_primary_keys().take(take_n) {
                if !ch.is_ascii_lowercase() {
                    continue;
                }
                let nsc = sc + sp;
                if nsc < -4.5 {
                    continue;
                }
                let mut nk = String::with_capacity(prefix.len() + 1);
                nk.push_str(prefix);
                nk.push(ch);
                next_partials
                    .entry(nk)
                    .and_modify(|v| {
                        if nsc > *v {
                            *v = nsc;
                        }
                    })
                    .or_insert(nsc);
            }
        }
        if next_partials.is_empty() {
            break;
        }
        let mut sorted: Vec<(String, f64)> = next_partials.into_iter().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        sorted.truncate(if is_t9 { 24 } else { 8 });
        if len >= min_len {
            for (key, sc) in &sorted {
                let mut emitted_words: Vec<String> = Vec::new();
                ctx.lexicon
                    .for_each_jianpin(key, ctx.config.decoder.max_word_candidates, |entry| {
                        emitted_words.push(entry.word.to_string());
                        let tid = ctx.lm.get_id(entry.word);
                        let cids = chinese_char_ids(entry.word, ctx.char_lm);
                        out.push(LatticeEdge {
                            start: i,
                            end: i + len,
                            text: entry.word.to_string(),
                            lm_token: entry.word.to_string(),
                            lm_token_id: tid,
                            char_lm_ids: cids,
                            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                            channel: ChannelKind::Jianpin,
                            lex_log_prob: entry.log_prob,
                            reading_log_prob: 0.0,
                            typo_score: *sc,
                            is_typo: false,
                            is_abbr: false,
                        });
                    });
                if let Some(user) = ctx.user {
                    user.for_each_jianpin(key, ctx.config.decoder.max_word_candidates, |entry| {
                        if emitted_words.iter().any(|w| w == entry.word) {
                            return;
                        }
                        emitted_words.push(entry.word.to_string());
                        let tid = ctx.lm.get_id(entry.word);
                        let cids = chinese_char_ids(entry.word, ctx.char_lm);
                        out.push(LatticeEdge {
                            start: i,
                            end: i + len,
                            text: entry.word.to_string(),
                            lm_token: entry.word.to_string(),
                            lm_token_id: tid,
                            char_lm_ids: cids,
                            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                            channel: ChannelKind::Jianpin,
                            lex_log_prob: entry.log_prob,
                            reading_log_prob: 0.0,
                            typo_score: *sc,
                            is_typo: false,
                            is_abbr: false,
                        });
                    });
                }
                if let Some(c) = ctx.active_ctx {
                    if let Some(words) = c.zh_jianpin.get(key) {
                        let sp_active_here = ctx.config.channels.is_enabled(ChannelKind::Shuangpin)
                            && ctx.sp_decoder.is_active();
                        let collides_sp_pair = sp_active_here
                            && len == 2
                            && key.len() == 2
                            && !ctx
                                .sp_decoder
                                .decode_pair_ids(
                                    key.as_bytes()[0] as char,
                                    key.as_bytes()[1] as char,
                                )
                                .is_empty();
                        for word in words.iter().take(6) {
                            if emitted_words.iter().any(|w| w == word) {
                                continue;
                            }
                            let lm_key = context_zh_lm_key(word);
                            if collides_sp_pair && ctx.lexicon.contains_zh_word(&lm_key) {
                                continue;
                            }
                            let tid = ctx.lm.get_id(&lm_key);
                            let cids = chinese_char_ids(&lm_key, ctx.char_lm);
                            // Known dictionary words promoted via context Jianpin use a modest
                            // lexicon prior (instead of 0.0) so routine 2-char page words do not
                            // overpower high-frequency static entries unless backed by context/LM.
                            let ctx_lex_lp = if len <= 2 && ctx.lexicon.contains_zh_word(&lm_key) {
                                -2.5
                            } else {
                                0.0
                            };
                            out.push(LatticeEdge {
                                start: i,
                                end: i + len,
                                text: word.clone(),
                                lm_token: lm_key,
                                lm_token_id: tid,
                                char_lm_ids: cids,
                                syl_ids: Vec::new(),
                                syl_lens: Vec::new(),
                                channel: ChannelKind::Jianpin,
                                lex_log_prob: ctx_lex_lp,
                                reading_log_prob: 0.0,
                                typo_score: *sc,
                                is_typo: false,
                            is_abbr: false,
                            });
                        }
                    }
                }
                if let Some(packs) = ctx.active_packs {
                    if let Some(words) = packs.zh_jianpin.get(key) {
                        for word in words.iter().take(16) {
                            let lm_key = context_zh_lm_key(word);
                            let tid = ctx.lm.get_id(&lm_key);
                            let cids = chinese_char_ids(&lm_key, ctx.char_lm);
                            out.push(LatticeEdge {
                                start: i,
                                end: i + len,
                                text: word.clone(),
                                lm_token: lm_key,
                                lm_token_id: tid,
                                char_lm_ids: cids,
                                syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                                channel: ChannelKind::Jianpin,
                                lex_log_prob: 0.0,
                                reading_log_prob: 0.0,
                                typo_score: *sc,
                                is_typo: false,
                            is_abbr: false,
                            });
                        }
                    }
                }
            }
        }
        partials = sorted;
    }
}

pub(super) fn emit_number_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.resolved.len();
    let max_len = ctx.config.decoder.max_number_len.min(n - i);
    let cids = ctx
        .char_lm
        .map(|m| vec![m.class_num_id()])
        .unwrap_or_default();
    let mut partials: Vec<(String, f64, bool)> = vec![(String::new(), 0.0, false)];

    for len in 1..=max_len {
        let tok = &ctx.resolved[i + len - 1];
        let mut next_map: HashMap<String, (f64, bool)> = HashMap::new();
        for (prefix, sc, used_lmap) in &partials {
            if tok.is_key_group() {
                // On a key-group / T9 keypad, treat the pressed digit key itself as the literal
                // digit instead of applying letter-to-number maps (`q->1`, `p->0`) to expanded T9 letters.
                let ch = tok.display_char;
                if ctx.config.allow_literal_digits && ch.is_ascii_digit() {
                    let nsc = sc - 0.05;
                    if nsc >= -6.5 {
                        let mut nd = String::with_capacity(prefix.len() + 1);
                        nd.push_str(prefix);
                        nd.push(ch);
                        next_map
                            .entry(nd)
                            .and_modify(|v| {
                                if nsc > v.0 {
                                    *v = (nsc, *used_lmap);
                                }
                            })
                            .or_insert((nsc, *used_lmap));
                    }
                }
                continue;
            }
            for (ch, sp) in tok.soft_primary_keys() {
                let (mapped, is_lmap) = if let Some(&d) = ctx.config.number_map.get(&ch) {
                    (Some(d), true)
                } else if ctx.config.allow_literal_digits && ch.is_ascii_digit() {
                    (Some(ch), false)
                } else {
                    (None, false)
                };
                if let Some(d) = mapped {
                    let nsc = sc + sp;
                    if nsc < -6.5 {
                        continue;
                    }
                    let mut nd = String::with_capacity(prefix.len() + 1);
                    nd.push_str(prefix);
                    nd.push(d);
                    let n_lmap = *used_lmap || is_lmap;
                    next_map
                        .entry(nd)
                        .and_modify(|v| {
                            if nsc > v.0 || (nsc == v.0 && !n_lmap && v.1) {
                                *v = (nsc, n_lmap);
                            }
                        })
                        .or_insert((nsc, n_lmap));
                }
            }
        }
        if next_map.is_empty() {
            break;
        }
        let mut sorted: Vec<(String, f64, bool)> = next_map
            .into_iter()
            .map(|(k, (sc, lm))| (k, sc, lm))
            .collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        sorted.truncate(4);
        let lex_bonus = if len >= 2 { 0.15 } else { -0.25 };
        for (digits, sc, used_lmap) in &sorted {
            // 2-key letter-mapped numbers (`pw` -> `02`, `re` -> `43`) collide with complete
            // 2-key Shuangpin Chinese syllables (`配`, `热`): keep literal digit keys (`02`)
            // and longer sequences (`qwer`->`1234`, `wpwy`->`2026`, `q;w`->`1.2`) untouched,
            // while ensuring complete pinyin Chinese always outranks 2-letter mapped numbers.
            let lmap_pen = if *used_lmap && len == 2 { -2.8 } else { 0.0 };
            out.push(LatticeEdge {
                start: i,
                end: i + len,
                text: digits.clone(),
                lm_token: CLASS_NUM.to_string(),
                lm_token_id: ctx.lm.class_num_id(),
                char_lm_ids: cids.clone(),
                syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                channel: ChannelKind::Number,
                lex_log_prob: lex_bonus,
                reading_log_prob: 0.0,
                typo_score: *sc + lmap_pen,
                is_typo: false,
                            is_abbr: false,
            });
        }
        partials = sorted;
    }
}

pub(super) fn emit_english_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.resolved.len();
    let allow_typo = ctx.config.typo.enabled;
    let min_len = ctx.config.decoder.english_min_len.max(1);
    let max_boost_len = ctx
        .active_ctx
        .map(|c| c.max_en_len)
        .unwrap_or(0)
        .max(ctx.active_packs.map(|p| p.max_en_len).unwrap_or(0))
        .max(ctx.user.map(|u| u.max_en_len).unwrap_or(0));
    let max_len = (ctx.lexicon.max_en_len.max(max_boost_len) + 1).min(n - i);
    if max_len < min_len {
        return;
    }
    let cids = ctx
        .char_lm
        .map(|m| vec![m.class_eng_id()])
        .unwrap_or_default();

    // Unified token English pipeline (physical keys + touchpoints + soft keys):
    // expands non-hard spatial candidates (`soft_primary_keys`), preserves explicit Shift casing,
    // applies short lowercase English guards, and falls back to layout-aware Damerau-Levenshtein-1
    // (substitution, transposition, double-tap/insertion, deletion) uniformly across all token types!
    let mut partials: Vec<(String, f64)> = vec![(String::new(), 0.0)];
    let mut primary_buf = String::with_capacity(max_len);
    let mut raw_buf = String::with_capacity(max_len);
    let mut primary_alive = true;
    let mut has_explicit_upper = false;

    for len in 1..=max_len {
        let tok = &ctx.resolved[i + len - 1];
        if primary_alive && tok.primary_char.is_ascii_lowercase() {
            primary_buf.push(tok.primary_char);
            raw_buf.push(tok.display_char);
            if tok.display_char.is_ascii_uppercase() {
                has_explicit_upper = true;
            }
        } else {
            primary_alive = false;
        }

        let mut next_map: HashMap<String, f64> = HashMap::new();
        let take_n = if tok.is_key_group() { 4 } else { 3 };
        for (prefix, sc) in &partials {
            for (ch, sp) in tok.soft_primary_keys().take(take_n) {
                if !ch.is_ascii_lowercase() {
                    continue;
                }
                let nsc = sc + sp;
                if nsc < -6.5 {
                    continue;
                }
                let mut nw = String::with_capacity(prefix.len() + 1);
                nw.push_str(prefix);
                nw.push(ch);
                next_map
                    .entry(nw)
                    .and_modify(|v| {
                        if nsc > *v {
                            *v = nsc;
                        }
                    })
                    .or_insert(nsc);
            }
        }
        if next_map.is_empty() {
            break;
        }
        let mut sorted: Vec<(String, f64)> = next_map.into_iter().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        sorted.truncate(16);

        if len >= min_len {
            let mut any_hit = false;
            for (w, sc) in &sorted {
                let is_primary_word = primary_alive && w == &primary_buf;
                let lex_entry = ctx
                    .user
                    .and_then(|u| u.en_words.get(w))
                    .or_else(|| ctx.lexicon.en_words.get(w));
                let mut emitted_raw = false;
                let mut emitted_lex = false;
                let mut word_hit = false;

                if let Some(variants) = ctx.active_ctx.and_then(|c| c.en_boost.get(w)) {
                    any_hit = true;
                    word_hit = true;
                    for (boosted_surface, _) in variants {
                        if is_primary_word && boosted_surface == &raw_buf {
                            emitted_raw = true;
                        }
                        if let Some(entry) = lex_entry {
                            if boosted_surface == &entry.word {
                                emitted_lex = true;
                            }
                        }
                        let case_pen =
                            if is_primary_word && has_explicit_upper && boosted_surface != &raw_buf
                            {
                                -1.5
                            } else {
                                0.0
                            };
                        let lower_short_pen = if len <= 2
                            && !(is_primary_word && has_explicit_upper)
                            && boosted_surface.bytes().all(|b| b.is_ascii_lowercase())
                        {
                            -2.4
                        } else {
                            0.0
                        };
                        out.push(LatticeEdge {
                            start: i,
                            end: i + len,
                            text: boosted_surface.clone(),
                            lm_token: CLASS_ENG.to_string(),
                            lm_token_id: ctx.lm.class_eng_id(),
                            char_lm_ids: cids.clone(),
                            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                            channel: ChannelKind::English,
                            lex_log_prob: 0.0,
                            reading_log_prob: 0.0,
                            typo_score: *sc + case_pen + lower_short_pen,
                            is_typo: false,
                            is_abbr: false,
                        });
                    }
                }
                let in_ctx_en = ctx
                    .active_ctx
                    .and_then(|c| c.en_boost.get(w))
                    .is_some();
                let short_en_guard =
                    if len <= 2 && !(is_primary_word && has_explicit_upper) && !in_ctx_en {
                        -2.4
                    } else {
                        0.0
                    };
                if let Some(variants) = ctx.active_packs.and_then(|p| p.en_words.get(w)) {
                    any_hit = true;
                    word_hit = true;
                    for (pack_surface, _) in variants {
                        if is_primary_word && pack_surface == &raw_buf {
                            emitted_raw = true;
                        }
                        if let Some(entry) = lex_entry {
                            if pack_surface == &entry.word {
                                emitted_lex = true;
                            }
                        }
                        let case_pen =
                            if is_primary_word && has_explicit_upper && pack_surface != &raw_buf {
                                -1.5
                            } else {
                                0.0
                            };
                        let pack_lex_lp = if len <= 2 {
                            lex_entry.map(|e| e.log_prob).unwrap_or(-2.5)
                        } else {
                            0.0
                        };
                        out.push(LatticeEdge {
                            start: i,
                            end: i + len,
                            text: pack_surface.clone(),
                            lm_token: CLASS_ENG.to_string(),
                            lm_token_id: ctx.lm.class_eng_id(),
                            char_lm_ids: cids.clone(),
                            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                            channel: ChannelKind::English,
                            lex_log_prob: pack_lex_lp,
                            reading_log_prob: 0.0,
                            typo_score: *sc + case_pen + short_en_guard,
                            is_typo: false,
                            is_abbr: false,
                        });
                    }
                }
                if let Some(entry) = lex_entry {
                    any_hit = true;
                    word_hit = true;
                    if !emitted_lex {
                        if is_primary_word && entry.word == raw_buf {
                            emitted_raw = true;
                        }
                        let case_pen =
                            if is_primary_word && has_explicit_upper && entry.word != raw_buf {
                                -1.5
                            } else {
                                0.0
                            };
                        out.push(LatticeEdge {
                            start: i,
                            end: i + len,
                            text: entry.word.clone(),
                            lm_token: CLASS_ENG.to_string(),
                            lm_token_id: ctx.lm.class_eng_id(),
                            char_lm_ids: cids.clone(),
                            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                            channel: ChannelKind::English,
                            lex_log_prob: entry.log_prob,
                            reading_log_prob: 0.0,
                            typo_score: *sc + case_pen + short_en_guard,
                            is_typo: false,
                            is_abbr: false,
                        });
                    }
                }
                if word_hit && is_primary_word && has_explicit_upper && !emitted_raw {
                    out.push(LatticeEdge {
                        start: i,
                        end: i + len,
                        text: raw_buf.clone(),
                        lm_token: CLASS_ENG.to_string(),
                        lm_token_id: ctx.lm.class_eng_id(),
                        char_lm_ids: cids.clone(),
                        syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                        channel: ChannelKind::English,
                        lex_log_prob: lex_entry.map(|e| e.log_prob).unwrap_or(0.0),
                        reading_log_prob: 0.0,
                        typo_score: *sc,
                        is_typo: false,
                            is_abbr: false,
                    });
                }
            }

            if allow_typo && !any_hit && primary_alive && len >= 4 && !ctx.resolved[i].is_key_group()
            {
                emit_english_typo_edges(ctx, i, len, &primary_buf, &cids, out);
            }
        }

        partials = sorted;
    }
}

pub(super) fn emit_overlay_phrases_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let en_enabled = ctx.config.channels.is_enabled(ChannelKind::English);
    if let Some(c) = ctx.active_ctx {
        if !c.literal_tokens.is_empty() && en_enabled {
            emit_literal_token_edges(
                ctx,
                i,
                c.max_literal_len,
                &c.literal_tokens,
                3,
                out,
            );
        }
        if !c.mixed_phrases.is_empty() {
            emit_context_mixed_phrase_edges(ctx, i, &c.mixed_phrases, None, true, out);
        }
    }
    if let Some(packs) = ctx.active_packs {
        if !packs.literal_tokens.is_empty() && en_enabled {
            emit_literal_token_edges(
                ctx,
                i,
                packs.max_literal_len,
                &packs.literal_tokens,
                2,
                out,
            );
        }
        if !packs.mixed_phrases.is_empty() {
            let ch0 = ctx.lower_chars[i];
            if ch0.is_ascii() {
                if let Some(indices) = packs.mixed_by_ascii.get(&(ch0 as u8)) {
                    emit_context_mixed_phrase_edges(
                        ctx,
                        i,
                        &packs.mixed_phrases,
                        Some(indices.as_slice()),
                        false,
                        out,
                    );
                }
            }
            if ch0.is_ascii_lowercase() && !packs.mixed_cjk_indices.is_empty() {
                emit_context_mixed_phrase_edges(
                    ctx,
                    i,
                    &packs.mixed_phrases,
                    Some(packs.mixed_cjk_indices.as_slice()),
                    false,
                    out,
                );
            }
        }
    }
    if let Some(user) = ctx.user {
        if !user.mixed_phrases.is_empty() {
            emit_context_mixed_phrase_edges(ctx, i, &user.mixed_phrases, None, true, out);
        }
    }
}

pub(super) fn emit_symbol_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    max_sym_key_len: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.resolved.len();
    // Single-token symbol keys support full soft-key spatial disambiguation (e.g. tap between n and m)
    // using non-hard spatial keys only so crisp physical keys never leak neighbor symbols.
    let tok = &ctx.resolved[i];
    let mut key_str = String::with_capacity(4);
    for (ch, sp) in tok.soft_primary_keys() {
        if sp < -6.5 {
            continue;
        }
        key_str.clear();
        key_str.push(ch);
        if let Some(symbols) = ctx.config.symbol_map.get(&key_str) {
            emit_symbol_edges(i, i + 1, symbols, sp, ctx.lm, ctx.char_lm, out);
        }
    }

    // Multi-token symbol keys (len >= 2) using primary characters
    if max_sym_key_len >= 2 {
        let max_len = max_sym_key_len.min(n - i);
        let mut key_buf = String::with_capacity(max_len);
        key_buf.push(ctx.lower_chars[i]);
        for len in 2..=max_len {
            key_buf.push(ctx.lower_chars[i + len - 1]);
            if let Some(symbols) = ctx.config.symbol_map.get(&key_buf) {
                emit_symbol_edges(i, i + len, symbols, 0.0, ctx.lm, ctx.char_lm, out);
            }
        }
    }
}

pub(super) fn emit_raw_fallback_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let raw_str = ctx.resolved[i].display_char.to_string();
    let cids = ctx.char_lm.map(|m| vec![m.unk_id()]).unwrap_or_default();
    out.push(LatticeEdge {
        start: i,
        end: i + 1,
        text: raw_str,
        lm_token: UNK.to_string(),
        lm_token_id: ctx.lm.unk_id(),
        char_lm_ids: cids,
        syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
        channel: ChannelKind::Raw,
        lex_log_prob: 0.0,
        reading_log_prob: 0.0,
        typo_score: 0.0,
        is_typo: false,
                            is_abbr: false,
    });
}

pub(super) fn emit_symbol_edges(
    start: usize,
    end: usize,
    symbols: &[String],
    spatial_score: f64,
    lm: &TrigramLM,
    char_lm: Option<&TrigramLM>,
    out: &mut Vec<LatticeEdge>,
) {
    for (rank, sym) in symbols.iter().enumerate() {
        let (lm_tok, lm_tid) = if lm.has_token(sym) {
            (sym.clone(), lm.get_id(sym))
        } else {
            (CLASS_SYM.to_string(), lm.class_sym_id())
        };
        let cids = match char_lm {
            Some(clm) => {
                if clm.has_token(sym) {
                    vec![clm.get_id(sym)]
                } else {
                    vec![clm.class_sym_id()]
                }
            }
            None => Vec::new(),
        };
        let lex_lp = -0.25 * (1.0 + rank as f64).ln();
        out.push(LatticeEdge {
            start,
            end,
            text: sym.clone(),
            lm_token: lm_tok,
            lm_token_id: lm_tid,
            char_lm_ids: cids,
            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
            channel: ChannelKind::Symbol,
            lex_log_prob: lex_lp,
            reading_log_prob: 0.0,
            typo_score: spatial_score,
            is_typo: false,
                            is_abbr: false,
        });
    }
}

fn emit_english_typo_edges(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    len: usize,
    word_buf: &str,
    cids: &[u32],
    out: &mut Vec<LatticeEdge>,
) {
    // Cap typo search length so long Chinese pinyin buffers stay strictly O(n)
    if len < 4 || len > 14 {
        return;
    }
    let bytes = word_buf.as_bytes();
    if bytes.len() != len || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return;
    }

    let sub_pen = ctx.config.typo.sub_penalty;
    let tr_pen = ctx.config.typo.transpose_penalty;
    let mut best_en: Vec<(&str, f64, f64)> = Vec::new();
    let mut try_target = |target_lower: &str| {
        if target_lower.len() < 4 {
            return;
        }
        if let Some(entry) = ctx
            .user
            .and_then(|u| u.en_words.get(target_lower))
            .or_else(|| ctx.lexicon.en_words.get(target_lower))
        {
            if let Some(pen) =
                english_typo_penalty(word_buf, target_lower, ctx.layout, sub_pen, tr_pen)
            {
                if !best_en.iter().any(|(w, _, _)| *w == entry.word.as_str()) {
                    best_en.push((entry.word.as_str(), entry.log_prob, pen));
                }
            }
        }
    };

    if ctx.lexicon.en_words.len() <= 512 {
        for (target_lower, entry) in &ctx.lexicon.en_words {
            let tlen = target_lower.len();
            if tlen + 1 < len || tlen > len + 1 || tlen < 4 {
                continue;
            }
            if let Some(pen) =
                english_typo_penalty(word_buf, target_lower, ctx.layout, sub_pen, tr_pen)
            {
                best_en.push((entry.word.as_str(), entry.log_prob, pen));
            }
        }
        if let Some(user) = ctx.user {
            for (target_lower, entry) in &user.en_words {
                let tlen = target_lower.len();
                if tlen + 1 < len || tlen > len + 1 || tlen < 4 {
                    continue;
                }
                if let Some(pen) =
                    english_typo_penalty(word_buf, target_lower, ctx.layout, sub_pen, tr_pen)
                {
                    if !best_en.iter().any(|(w, _, _)| *w == entry.word.as_str()) {
                        best_en.push((entry.word.as_str(), entry.log_prob, pen));
                    }
                }
            }
        }
    } else {
        // 1. O(1) bucket lookup for all interior edits (first & last byte unchanged)
        let first = bytes[0];
        let last = bytes[len - 1];
        for tlen in (len - 1)..=(len + 1) {
            if let Some(idxs) = ctx
                .lexicon
                .en_typo_buckets
                .get(&(tlen as u8, first, last))
            {
                for &idx in idxs {
                    let target_lower = &ctx.lexicon.en_typo_keys[idx as usize];
                    try_target(target_lower);
                }
            }
            if let Some(user) = ctx.user {
                if let Some(idxs) = user.en_typo_buckets.get(&(tlen as u8, first, last)) {
                    for &idx in idxs {
                        let target_lower = &user.en_typo_keys[idx as usize];
                        try_target(target_lower);
                    }
                }
            }
        }

        // 2. Direct O(1) probes for boundary edits touching index 0 or index `len - 1`
        let mut probe = Vec::with_capacity(len + 1);

        // 2a. Transposition at (0, 1) and (len-2, len-1)
        probe.clear();
        probe.extend_from_slice(bytes);
        probe.swap(0, 1);
        if let Ok(s) = std::str::from_utf8(&probe) {
            try_target(s);
        }
        probe.swap(0, 1);
        probe.swap(len - 2, len - 1);
        if let Ok(s) = std::str::from_utf8(&probe) {
            try_target(s);
        }

        // 2b. Deletion of index 0 or index len-1
        if len >= 5 {
            if let Ok(s) = std::str::from_utf8(&bytes[1..]) {
                try_target(s);
            }
            if let Ok(s) = std::str::from_utf8(&bytes[..len - 1]) {
                try_target(s);
            }
        }

        // 2c. Substitution at index 0 and index len-1
        probe.clear();
        probe.extend_from_slice(bytes);
        for b in b'a'..=b'z' {
            if b != first {
                probe[0] = b;
                if let Ok(s) = std::str::from_utf8(&probe) {
                    try_target(s);
                }
            }
        }
        probe[0] = first;
        for b in b'a'..=b'z' {
            if b != last {
                probe[len - 1] = b;
                if let Ok(s) = std::str::from_utf8(&probe) {
                    try_target(s);
                }
            }
        }

        // 2d. Insertion before index 0 and after index len-1
        probe.clear();
        probe.push(b'a');
        probe.extend_from_slice(bytes);
        for b in b'a'..=b'z' {
            probe[0] = b;
            if let Ok(s) = std::str::from_utf8(&probe) {
                try_target(s);
            }
        }
        probe.clear();
        probe.extend_from_slice(bytes);
        probe.push(b'a');
        for b in b'a'..=b'z' {
            probe[len] = b;
            if let Ok(s) = std::str::from_utf8(&probe) {
                try_target(s);
            }
        }
    }

    best_en.sort_by(|a, b| (b.2 + b.1).total_cmp(&(a.2 + a.1)));
    for (word, lp, pen) in best_en.into_iter().take(3) {
        let lower_key = word.to_ascii_lowercase();
        let canonical = ctx
            .active_ctx
            .and_then(|c| c.en_boost.get(&lower_key))
            .and_then(|vs| vs.iter().find(|(s, _)| s.bytes().any(|b| b.is_ascii_uppercase())))
            .or_else(|| {
                ctx.active_packs
                    .and_then(|p| p.en_words.get(&lower_key))
                    .and_then(|vs| vs.iter().find(|(s, _)| s.bytes().any(|b| b.is_ascii_uppercase())))
            })
            .map(|(s, _)| s.as_str())
            .unwrap_or(word);
        out.push(LatticeEdge {
            start,
            end: start + len,
            text: canonical.to_string(),
            lm_token: CLASS_ENG.to_string(),
            lm_token_id: ctx.lm.class_eng_id(),
            char_lm_ids: cids.to_vec(),
            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
            channel: ChannelKind::English,
            lex_log_prob: lp,
            reading_log_prob: 0.0,
            typo_score: pen,
            is_typo: true,
            is_abbr: false,
        });
    }
}

fn emit_literal_token_edges(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    max_literal_len: usize,
    literal_tokens: &HashMap<String, Vec<(String, f64)>>,
    min_len: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.lower_chars.len();
    if start >= n || !is_code_compound_char(ctx.lower_chars[start]) {
        return;
    }
    let max_len = max_literal_len.min(n - start);
    if max_len < min_len {
        return;
    }
    let cids = ctx
        .char_lm
        .map(|m| vec![m.class_eng_id()])
        .unwrap_or_default();
    let mut buf = String::with_capacity(max_len);
    for len in 1..=max_len {
        let ch = ctx.lower_chars[start + len - 1];
        if !is_code_compound_char(ch) {
            break;
        }
        buf.push(ch);
        if len >= min_len {
            if let Some(variants) = literal_tokens.get(&buf) {
                for (surface, _) in variants {
                    out.push(LatticeEdge {
                        start,
                        end: start + len,
                        text: surface.clone(),
                        lm_token: CLASS_ENG.to_string(),
                        lm_token_id: ctx.lm.class_eng_id(),
                        char_lm_ids: cids.clone(),
                        syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                        channel: ChannelKind::English,
                        lex_log_prob: 0.0,
                        reading_log_prob: 0.0,
                        typo_score: 0.0,
                        is_typo: false,
                            is_abbr: false,
                    });
                }
            }
        }
    }
}

fn emit_context_mixed_phrase_edges(
    ctx: &LatticeBuildCtx<'_>,
    start: usize,
    phrases: &[MixedPhrase],
    indices: Option<&[usize]>,
    allow_number_map_digits: bool,
    out: &mut Vec<LatticeEdge>,
) {
    let n = ctx.lower_chars.len();
    if start >= n {
        return;
    }
    let ch0 = ctx.lower_chars[start];
    let sp_active =
        ctx.config.channels.is_enabled(ChannelKind::Shuangpin) && ctx.sp_decoder.is_active();

    let mut visit = |phrase: &MixedPhrase| {
        // Fast O(1) first-atom rejection
        match phrase.atoms.first() {
            Some(MixedAtom::AsciiAlpha(s)) => {
                if s.as_bytes().first().copied() != Some(ch0 as u8) {
                    return;
                }
            }
            Some(MixedAtom::Digit(d)) => {
                let ok_lit = ctx.config.allow_literal_digits && ch0 == *d;
                let ok_map =
                    allow_number_map_digits && ctx.config.number_map.get(&ch0) == Some(d);
                if !ok_lit && !ok_map {
                    return;
                }
            }
            Some(MixedAtom::OptSymbol(sym)) => {
                if ch0 != *sym && ch0 != ';' {
                    return;
                }
            }
            Some(MixedAtom::ZhChar(..)) => {
                if !ch0.is_ascii_lowercase() {
                    return;
                }
            }
            None => return,
        }

        if let Some((end, used_sp)) = match_mixed_atoms(
            &phrase.atoms,
            0,
            start,
            ctx.lower_chars,
            ctx.sp_decoder,
            ctx.config,
            sp_active,
            allow_number_map_digits,
            true,
        ) {
            // Guard against 2-char license-plate / single-letter mixed pack entries
            // (`新G`, `青D`, `F调`) hijacking lowercase Chinese Quanpin (`yicixing` -> `一次新G`)
            // when the user did not hold Shift for the uppercase ASCII letter.
            let mut extra_pen = 0.0;
            if !allow_number_map_digits && phrase.has_cjk && phrase.atoms.len() == 2 {
                let is_short_cjk_alpha = phrase.atoms.iter().any(|a| match a {
                    MixedAtom::AsciiAlpha(s) => s.len() == 1,
                    _ => false,
                });
                if is_short_cjk_alpha {
                    let has_upper = ctx.resolved[start..end]
                        .iter()
                        .any(|r| r.display_char.is_ascii_uppercase());
                    if !has_upper {
                        extra_pen = -5.5;
                    }
                }
            }

            let (channel, lm_token, lm_tid, cids) = if phrase.has_cjk {
                let ch = if used_sp && sp_active {
                    ChannelKind::Shuangpin
                } else {
                    ChannelKind::Quanpin
                };
                let tid = if !phrase.lm_text.is_empty() {
                    ctx.lm.get_id(&phrase.lm_text)
                } else {
                    ctx.lm.class_eng_id()
                };
                let cids = if let Some(clm) = ctx.char_lm {
                    let mut v = Vec::with_capacity(phrase.atoms.len());
                    let mut buf = [0u8; 4];
                    let mut zh_iter = phrase.lm_text.chars();
                    for atom in &phrase.atoms {
                        match atom {
                            MixedAtom::AsciiAlpha(_) => v.push(clm.class_eng_id()),
                            MixedAtom::Digit(_) => v.push(clm.class_num_id()),
                            MixedAtom::OptSymbol(_) => {}
                            MixedAtom::ZhChar(..) => {
                                if let Some(c) = zh_iter.next() {
                                    v.push(clm.get_id(c.encode_utf8(&mut buf)));
                                }
                            }
                        }
                    }
                    v
                } else {
                    Vec::new()
                };
                let tok = if !phrase.lm_text.is_empty() {
                    phrase.lm_text.clone()
                } else {
                    CLASS_ENG.to_string()
                };
                (ch, tok, tid, cids)
            } else {
                let cids = ctx
                    .char_lm
                    .map(|m| vec![m.class_eng_id()])
                    .unwrap_or_default();
                (
                    ChannelKind::English,
                    CLASS_ENG.to_string(),
                    ctx.lm.class_eng_id(),
                    cids,
                )
            };

            out.push(LatticeEdge {
                start,
                end,
                text: phrase.surface.clone(),
                lm_token,
                lm_token_id: lm_tid,
                char_lm_ids: cids,
                syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
                channel,
                lex_log_prob: 0.0,
                reading_log_prob: 0.0,
                typo_score: extra_pen,
                is_typo: false,
                            is_abbr: false,
            });
        }
    };

    if let Some(idxs) = indices {
        for &idx in idxs {
            visit(&phrases[idx]);
        }
    } else {
        for phrase in phrases {
            visit(phrase);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_mixed_atoms(
    atoms: &[MixedAtom],
    atom_idx: usize,
    mut pos: usize,
    lower_chars: &[char],
    sp_decoder: &ShuangpinDecoder,
    config: &EngineConfig,
    sp_active: bool,
    allow_number_map_digits: bool,
    all_zh_sp: bool,
) -> Option<(usize, bool)> {
    let n = lower_chars.len();
    if atom_idx == atoms.len() {
        return Some((pos, all_zh_sp));
    }
    // Tolerate an optional single space between atoms if user actually typed one
    if atom_idx > 0 && pos < n && is_context_space(lower_chars[pos]) {
        pos += 1;
    }
    if pos >= n {
        return None;
    }

    match &atoms[atom_idx] {
        MixedAtom::AsciiAlpha(word) => {
            let bytes = word.as_bytes();
            let len = bytes.len();
            if pos + len > n {
                return None;
            }
            for (k, &b) in bytes.iter().enumerate() {
                if lower_chars[pos + k] != b as char {
                    return None;
                }
            }
            match_mixed_atoms(
                atoms,
                atom_idx + 1,
                pos + len,
                lower_chars,
                sp_decoder,
                config,
                sp_active,
                allow_number_map_digits,
                all_zh_sp,
            )
        }
        MixedAtom::Digit(d) => {
            let ch = lower_chars[pos];
            let ok = (config.allow_literal_digits && ch == *d)
                || (allow_number_map_digits
                    && config.channels.is_enabled(ChannelKind::Number)
                    && config.number_map.get(&ch) == Some(d));
            if !ok {
                return None;
            }
            match_mixed_atoms(
                atoms,
                atom_idx + 1,
                pos + 1,
                lower_chars,
                sp_decoder,
                config,
                sp_active,
                allow_number_map_digits,
                all_zh_sp,
            )
        }
        MixedAtom::OptSymbol(sym) => {
            // Try consuming literal connector char (or `;` if mapped), else allow skipping it
            // so both `46.1wj` and `461wj` match `46.1万` and both `qwen3.5` and `qwen35` match `Qwen 3.5`!
            if lower_chars[pos] == *sym || lower_chars[pos] == ';' {
                if let Some(res) = match_mixed_atoms(
                    atoms,
                    atom_idx + 1,
                    pos + 1,
                    lower_chars,
                    sp_decoder,
                    config,
                    sp_active,
                    allow_number_map_digits,
                    all_zh_sp,
                ) {
                    return Some(res);
                }
            }
            match_mixed_atoms(
                atoms,
                atom_idx + 1,
                pos,
                lower_chars,
                sp_decoder,
                config,
                sp_active,
                allow_number_map_digits,
                all_zh_sp,
            )
        }
        MixedAtom::ZhChar(syls, cnt) => {
            let valid = &syls[..(*cnt as usize)];
            // Try Shuangpin (2 keys) first if active
            if sp_active && pos + 2 <= n {
                let a = lower_chars[pos];
                let b = lower_chars[pos + 1];
                if a.is_ascii_lowercase() && b.is_ascii_lowercase() {
                    let sp_ids = sp_decoder.decode_pair_ids(a, b);
                    if sp_ids.iter().any(|id| valid.contains(id)) {
                        if let Some(res) = match_mixed_atoms(
                            atoms,
                            atom_idx + 1,
                            pos + 2,
                            lower_chars,
                            sp_decoder,
                            config,
                            sp_active,
                            allow_number_map_digits,
                            all_zh_sp,
                        ) {
                            return Some(res);
                        }
                    }
                }
            }
            // Try Quanpin (1..=6 keys) if enabled
            if config.channels.is_enabled(ChannelKind::Quanpin) {
                for (sid, slen) in match_quanpin_ids_at(lower_chars, pos) {
                    if valid.contains(&sid) {
                        if let Some(res) = match_mixed_atoms(
                            atoms,
                            atom_idx + 1,
                            pos + slen,
                            lower_chars,
                            sp_decoder,
                            config,
                            sp_active,
                            allow_number_map_digits,
                            false,
                        ) {
                            return Some(res);
                        }
                    }
                }
            }
            None
        }
    }
}

/// Emit trailing frequent-word prefix completions from `UserProfile` (e.g. typing `zime`
/// surfaces frequently used `zime4windows` / `zime-core` / `zimeForAndroid`, and `dakdzime`
/// surfaces `打开zime4windows`).
pub(super) fn emit_user_prefix_completions_at(
    ctx: &LatticeBuildCtx<'_>,
    i: usize,
    out: &mut Vec<LatticeEdge>,
) {
    let Some(up) = ctx.user_profile() else {
        return;
    };
    if up.is_empty() {
        return;
    }
    let n = ctx.resolved.len();
    let span_len = n - i;
    if !(3..=20).contains(&span_len) {
        return;
    }
    if !ctx.lower_chars[i].is_ascii_lowercase() {
        return;
    }
    let mut prefix = String::with_capacity(span_len);
    for &ch in &ctx.lower_chars[i..n] {
        if ch.is_ascii_lowercase()
            || ch.is_ascii_digit()
            || matches!(ch, '-' | '_' | '.' | '/')
        {
            prefix.push(ch);
        } else {
            return;
        }
    }

    let empty_map = HashMap::new();
    let nmap = if ctx.config.channels.is_enabled(ChannelKind::Number) {
        &ctx.config.number_map
    } else {
        &empty_map
    };

    let completions = up.prefix_completions(&prefix, ctx.now_ts, nmap, 5);
    if completions.is_empty() {
        return;
    }

    let cids = ctx
        .char_lm
        .map(|m| vec![m.class_eng_id()])
        .unwrap_or_default();

    for (cand, weight, commits) in completions {
        let cand_lower = cand.to_ascii_lowercase();
        let has_digit_or_sep = cand
            .bytes()
            .any(|b| b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.' | b'/'));
        let has_upper = cand.bytes().any(|b| b.is_ascii_uppercase());
        let is_compound = has_digit_or_sep || has_upper;
        let in_unigrams = up.unigrams.contains_key(&cand_lower);

        let typo_score = if !is_compound {
            // Plain all-lowercase alphabetic words (whether in base EN dict or custom)
            // remain visible as secondary completion candidates when frequent enough,
            // marked `is_abbr = true` so they stay on Page 1 without hijacking Chinese at Rank #1.
            if span_len < 4 || commits < 3 || weight < 2.5 {
                continue;
            }
            -2.2
        } else {
            let span_bonus = if span_len >= 4 { 0.8 } else { -0.2 };
            let comp_boost = if in_unigrams {
                (0.8 * (1.0 + weight).ln()).min(1.6)
            } else {
                // Retroactive compound discovered from trigrams (not yet in `unigrams`)
                (2.4 * (1.0 + weight).ln()).min(4.8)
            };
            span_bonus + comp_boost
        };

        out.push(LatticeEdge {
            start: i,
            end: n,
            text: cand,
            lm_token: CLASS_ENG.to_string(),
            lm_token_id: ctx.lm.class_eng_id(),
            char_lm_ids: cids.clone(),
            syl_ids: Vec::new(),
                            syl_lens: Vec::new(),
            channel: ChannelKind::English,
            lex_log_prob: 0.0,
            reading_log_prob: 0.0,
            typo_score,
            is_typo: false,
            is_abbr: !is_compound,
        });
    }
}
