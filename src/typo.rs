use crate::input::{KeyboardLayout, ResolvedToken};
use crate::pinyin::{id_to_syllable, is_syllable_prefix, syllable_to_id, ShuangpinDecoder};

/// Fuzzy Mandarin Pinyin pairs (平翘舌, 鼻边音, 前后鼻音, f/h).
/// Operates purely on matched syllable IDs, so it works identically for physical keys,
/// touchscreen coordinates, and neural soft-key streams.
pub fn fuzzy_syllable_variants(syl_id: u16) -> Vec<u16> {
    let syl = match id_to_syllable(syl_id) {
        Some(s) => s,
        None => return Vec::new(),
    };

    let mut initial_variants: Vec<String> = vec![syl.to_string()];

    // Initial swaps
    let swaps: &[(&str, &str)] = &[
        ("zh", "z"),
        ("ch", "c"),
        ("sh", "s"),
        ("z", "zh"),
        ("c", "ch"),
        ("s", "sh"),
        ("n", "l"),
        ("l", "n"),
        ("r", "l"),
        ("l", "r"),
        ("f", "h"),
        ("h", "f"),
    ];
    for &(from, to) in swaps {
        if let Some(rest) = syl.strip_prefix(from) {
            // Avoid matching "zh" with prefix "z"
            if (from == "z" || from == "c" || from == "s") && rest.starts_with('h') {
                continue;
            }
            let cand = format!("{}{}", to, rest);
            if !initial_variants.contains(&cand) {
                initial_variants.push(cand);
            }
        }
    }

    // Final swaps (an<->ang, en<->eng, in<->ing)
    let mut all_variants = initial_variants.clone();
    let final_swaps: &[(&str, &str)] = &[
        ("ang", "an"),
        ("eng", "en"),
        ("ing", "in"),
        ("an", "ang"),
        ("en", "eng"),
        ("in", "ing"),
    ];
    for base in &initial_variants {
        for &(from, to) in final_swaps {
            if let Some(prefix) = base.strip_suffix(from) {
                if (from == "an" || from == "en" || from == "in") && base.ends_with('g') {
                    continue;
                }
                let cand = format!("{}{}", prefix, to);
                if !all_variants.contains(&cand) {
                    all_variants.push(cand);
                }
            }
        }
    }

    let mut out = Vec::new();
    for v in all_variants {
        if let Some(id) = syllable_to_id(&v) {
            if id != syl_id && !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

/// Unified token-level Shuangpin candidate generator at `pos`.
/// Returns `(syllable_id, consumed_token_len, spatial_or_typo_penalty, is_hard_typo)`.
///
/// Works identically across `PhysicalKey`, `TouchPoint`, and `SoftKeys`:
/// 1. Exact & ambiguous touch-boundary spatial candidates from `ResolvedToken::soft_keys` (`is_hard_typo = false`)
/// 2. Fuzzy Mandarin Pinyin expansion on matched syllables (`is_hard_typo = false`)
/// 3. Layout-aware single-key neighbor substitution directly from `ResolvedToken::soft_keys` (`is_hard_typo = true`)
/// 4. Intra-syllable transposition `(t1, t0)` over non-hard token keys (`is_hard_typo = true`)
/// 5. Double-tap / extra-key collapse over 3 tokens `(t0, t1, t2)` when adjacent tokens duplicate (`is_hard_typo = true`)
#[allow(clippy::too_many_arguments)]
pub fn token_shuangpin_candidates(
    resolved: &[ResolvedToken],
    pos: usize,
    decoder: &ShuangpinDecoder,
    allow_typo: bool,
    allow_fuzzy: bool,
    sub_penalty: f64,
    transpose_penalty: f64,
    fuzzy_penalty: f64,
) -> Vec<(u16, usize, f64, bool)> {
    let n = resolved.len();
    if pos + 2 > n {
        return Vec::new();
    }
    let t0 = &resolved[pos];
    let t1 = &resolved[pos + 1];
    let mut out: Vec<(u16, usize, f64, bool)> = Vec::new();

    let exact_primary_hit = t0.primary_char.is_ascii_lowercase()
        && t1.primary_char.is_ascii_lowercase()
        && !decoder
            .decode_pair_ids(t0.primary_char, t1.primary_char)
            .is_empty();

    // 1. Non-hard spatial candidates (primary keys + ambiguous touch-boundary keys)
    let mut non_hard_hit = false;
    for (a, sa) in t0.soft_primary_keys() {
        if !a.is_ascii_lowercase() {
            continue;
        }
        for (b, sb) in t1.soft_primary_keys() {
            if !b.is_ascii_lowercase() {
                continue;
            }
            let score = sa + sb;
            if score < -7.5 {
                continue;
            }
            let ids = decoder.decode_pair_ids(a, b);
            if !ids.is_empty() {
                non_hard_hit = true;
                for &id in ids {
                    upsert_best_syl(&mut out, id, 2, score, false);
                    if allow_fuzzy {
                        for fid in fuzzy_syllable_variants(id) {
                            upsert_best_syl(&mut out, fid, 2, score + fuzzy_penalty, false);
                        }
                    }
                }
            }
        }
    }

    if !allow_typo || t0.is_key_group() || t1.is_key_group() {
        return out;
    }

    let hard_floor = (sub_penalty - 2.0).min(-8.0);

    // 2. Layout-aware adjacent-key substitution directly from `ResolvedToken::soft_keys`
    //    (only when no non-hard spatial candidate formed a valid syllable, preserving clean typing & speed)
    if !non_hard_hit {
        // Hard deviation on second token `t1`
        for (a, sa) in t0.soft_primary_keys() {
            if !a.is_ascii_lowercase() {
                continue;
            }
            for &(b, sb) in &t1.soft_keys {
                if !b.is_ascii_lowercase() || !t1.is_hard_deviation(sb) {
                    continue;
                }
                let score = sa + sb;
                if score < hard_floor {
                    continue;
                }
                for &id in decoder.decode_pair_ids(a, b) {
                    upsert_best_syl(&mut out, id, 2, score, true);
                }
            }
        }
        // Hard deviation on first token `t0`
        for &(a, sa) in &t0.soft_keys {
            if !a.is_ascii_lowercase() || !t0.is_hard_deviation(sa) {
                continue;
            }
            for (b, sb) in t1.soft_primary_keys() {
                if !b.is_ascii_lowercase() {
                    continue;
                }
                let score = sa + sb;
                if score < hard_floor {
                    continue;
                }
                for &id in decoder.decode_pair_ids(a, b) {
                    upsert_best_syl(&mut out, id, 2, score, true);
                }
            }
        }
    }

    // 3. Intra-syllable transposition `(t1, t0)` over non-hard token candidates
    //    (works for both physical keys `in`->`ni` and slightly off-center touchscreen taps!)
    if !exact_primary_hit {
        for (b, sb) in t1.soft_primary_keys() {
            if !b.is_ascii_lowercase() {
                continue;
            }
            for (a, sa) in t0.soft_primary_keys() {
                if !a.is_ascii_lowercase() || a == b {
                    continue;
                }
                let score = sa + sb + transpose_penalty;
                for &id in decoder.decode_pair_ids(b, a) {
                    upsert_best_syl(&mut out, id, 2, score, true);
                }
            }
        }
    }

    // 4. Double-tap / extra-key collapse over 3 tokens `(t0, t1, t2)` (e.g. `nnihc` or `nihcc` -> `你好`).
    //    Note: in Shuangpin schemes like Xiaohe, most doubled keys (`nn`=`nin`, `cc`=`cao`) are
    //    themselves valid syllables, so we do NOT block on `exact_primary_hit`; the strong
    //    `double_tap_penalty` (`is_hard_typo = true`) ensures clean exact words always win.
    if pos + 3 <= n {
        let t2 = &resolved[pos + 2];
        let double_tap_penalty = (transpose_penalty + 0.4).min(-4.2);

        // Case A: duplicate first key (`t0 ≈ t1`, e.g. `n-n-i` -> `ni`)
        if let Some((dup_a, dup_sc)) = shared_soft_key(t0, t1) {
            for (b, sb) in t2.soft_primary_keys() {
                if !b.is_ascii_lowercase() {
                    continue;
                }
                let score = dup_sc + sb + double_tap_penalty;
                for &id in decoder.decode_pair_ids(dup_a, b) {
                    upsert_best_syl(&mut out, id, 3, score, true);
                }
            }
        }

        // Case B: duplicate second key (`t1 ≈ t2`, e.g. `h-c-c` -> `hc`)
        if let Some((dup_b, dup_sc)) = shared_soft_key(t1, t2) {
            for (a, sa) in t0.soft_primary_keys() {
                if !a.is_ascii_lowercase() {
                    continue;
                }
                let score = sa + dup_sc + double_tap_penalty;
                for &id in decoder.decode_pair_ids(a, dup_b) {
                    upsert_best_syl(&mut out, id, 3, score, true);
                }
            }
        }
    }

    out
}

/// Unified token-level Quanpin candidate generator starting at `pos`.
/// Returns `(syllable_id, consumed_token_len, spatial_or_typo_penalty, is_hard_typo)`.
///
/// Works identically across `PhysicalKey`, `TouchPoint`, and `SoftKeys`:
/// 1. Exact & ambiguous touch-boundary spatial DFS over `ResolvedToken::soft_keys` + fuzzy pinyin
/// 2. Layout-aware single-key neighbor substitution directly from `ResolvedToken::soft_keys`
/// 3. Intra-syllable transposition over token slices (both physical & touch!)
/// 4. Double-tap / extra-key collapse over token slices (e.g. `haoo` -> `hao`, `nii` -> `ni`)
/// 5. Single missing-key recovery for invalid 3..=5-token slices (e.g. `zhng` -> `zhong`, `xig` -> `xing`)
#[allow(clippy::too_many_arguments)]
pub fn token_quanpin_candidates_at(
    resolved: &[ResolvedToken],
    pos: usize,
    allow_typo: bool,
    allow_fuzzy: bool,
    sub_penalty: f64,
    transpose_penalty: f64,
    fuzzy_penalty: f64,
) -> Vec<(u16, usize, f64, bool)> {
    let n = resolved.len();
    let max_len = (n - pos).min(6);
    if max_len == 0 {
        return Vec::new();
    }

    let mut out: Vec<(u16, usize, f64, bool)> = Vec::new();
    let mut exact_max_len = 0usize;
    let mut exact_primary_len_mask: u8 = 0;

    // Record exact primary-char Quanpin hits for clean guarding of transposition/neighbor/missing-key
    let mut primary_buf = String::with_capacity(6);
    for len in 1..=max_len {
        let ch = resolved[pos + len - 1].primary_char;
        if !ch.is_ascii_lowercase() {
            break;
        }
        primary_buf.push(ch);
        if syllable_to_id(&primary_buf).is_some() {
            exact_max_len = len;
            exact_primary_len_mask |= 1u8 << len;
        }
    }

    // 1. Unified non-hard spatial DFS over `soft_primary_keys` + fuzzy expansion
    let mut buf = String::with_capacity(6);
    dfs_token_quanpin(
        resolved,
        pos,
        0,
        max_len,
        0.0,
        0,
        0,
        -6.5,
        allow_fuzzy,
        fuzzy_penalty,
        &mut buf,
        &mut out,
    );

    let any_key_group = (0..max_len).any(|k| resolved[pos + k].is_key_group());
    if !allow_typo || any_key_group {
        if any_key_group {
            // Prioritize longer exact Quanpin syllables (e.g. `zhong`, `huang`, `ni`)
            // over 1-letter vowels (`a`, `e`, `o`) so T9 DFS hits multi-char words first.
            out.sort_by(|a, b| {
                a.3.cmp(&b.3)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.total_cmp(&a.2))
            });
        }
        return out;
    }

    let slice_len = (0..max_len)
        .take_while(|&k| resolved[pos + k].primary_char.is_ascii_lowercase())
        .count();

    // 2. Layout-aware single-key neighbor substitution from `ResolvedToken::soft_keys`
    //    (only when no 2+-char exact syllable matched at `pos`)
    if exact_max_len < 2 && slice_len >= 2 {
        let hard_floor = (sub_penalty - 2.0).min(-8.0);
        buf.clear();
        dfs_token_quanpin(
            resolved,
            pos,
            0,
            slice_len.min(5),
            0.0,
            0,
            1,
            hard_floor,
            false,
            fuzzy_penalty,
            &mut buf,
            &mut out,
        );
    }

    // 3. Unified intra-syllable transposition over token slices (len 2..=6)
    for len in 2..=slice_len {
        if (exact_primary_len_mask & (1u8 << len)) != 0 {
            continue;
        }
        let mut order: [usize; 6] = [0, 1, 2, 3, 4, 5];
        for k in 0..(len - 1) {
            if resolved[pos + k].primary_char == resolved[pos + k + 1].primary_char {
                continue;
            }
            order.swap(k, k + 1);
            buf.clear();
            match_reordered_tokens_quanpin(
                resolved,
                pos,
                &order[..len],
                0,
                0.0,
                transpose_penalty,
                len,
                &mut buf,
                &mut out,
            );
            order.swap(k, k + 1);
        }
    }

    // 4. Unified double-tap / extra-key collapse over token slices (len 3..=7, e.g. `haoo` -> `hao`)
    let double_tap_penalty = (transpose_penalty + 0.6).min(-4.2);
    let max_dt_len = (n - pos).min(7);
    let dt_slice_len = (0..max_dt_len)
        .take_while(|&k| resolved[pos + k].primary_char.is_ascii_lowercase())
        .count();
    for len in 3..=dt_slice_len {
        for k in 0..(len - 1) {
            if let Some((dup_ch, dup_sc)) = shared_soft_key(&resolved[pos + k], &resolved[pos + k + 1])
            {
                let mut order = [0usize; 6];
                let mut oi = 0usize;
                for idx in 0..len {
                    if idx != k + 1 {
                        order[oi] = idx;
                        oi += 1;
                    }
                }
                // Constrain slot `k` to `dup_ch` (with `dup_sc`), match remaining slots via `soft_primary_keys`
                buf.clear();
                match_double_tap_tokens_quanpin(
                    resolved,
                    pos,
                    &order[..oi],
                    k,
                    dup_ch,
                    dup_sc,
                    0,
                    0.0,
                    double_tap_penalty,
                    len,
                    &mut buf,
                    &mut out,
                );
            }
        }
    }

    // 5. Unified single missing-key recovery for invalid 3..=5-token slices (e.g. `zhng` -> `zhong`)
    if exact_max_len < 2 && slice_len >= 3 {
        let missing_penalty = sub_penalty - 0.8;
        const INSERT_CHARS: &[char] = &['a', 'e', 'i', 'o', 'u', 'n', 'g'];
        for len in 3..=slice_len.min(5) {
            if (exact_primary_len_mask & (1u8 << len)) != 0 {
                continue;
            }
            let base_spatial: f64 = resolved[pos..pos + len]
                .iter()
                .map(|r| r.best_log_prob())
                .sum();
            let mut s = String::with_capacity(len + 1);
            for ins_pos in 1..=len {
                for &ins_ch in INSERT_CHARS {
                    s.clear();
                    for idx in 0..len {
                        if idx == ins_pos {
                            s.push(ins_ch);
                        }
                        s.push(resolved[pos + idx].primary_char);
                    }
                    if ins_pos == len {
                        s.push(ins_ch);
                    }
                    if let Some(id) = syllable_to_id(&s) {
                        upsert_best_syl(&mut out, id, len, base_spatial + missing_penalty, true);
                    }
                }
            }
        }
    }

    // 5b. Standard Quanpin `v` -> `u` convention after `j/q/x/y` (e.g. `jv` -> `ju`, `xve` -> `xue`)
    if slice_len >= 2
        && matches!(resolved[pos].primary_char, 'j' | 'q' | 'x' | 'y')
        && resolved[pos + 1].primary_char == 'v'
    {
        let mut s = String::with_capacity(4);
        let mut base_spatial = 0.0;
        for len in 1..=slice_len.min(4) {
            let r = &resolved[pos + len - 1];
            base_spatial += r.best_log_prob();
            s.push(if len == 2 { 'u' } else { r.primary_char });
            if len >= 2 {
                if let Some(id) = syllable_to_id(&s) {
                    upsert_best_syl(&mut out, id, len, base_spatial - 1.5, false);
                }
            }
        }
    }

    out
}

#[inline]
fn shared_soft_key(t0: &ResolvedToken, t1: &ResolvedToken) -> Option<(char, f64)> {
    let mut best: Option<(char, f64)> = None;
    for (c0, s0) in t0.soft_primary_keys().take(2) {
        if !c0.is_ascii_lowercase() {
            continue;
        }
        for (c1, s1) in t1.soft_primary_keys().take(2) {
            if c0 == c1 {
                let sc = s0 + s1;
                if best.map(|b| sc > b.1).unwrap_or(true) {
                    best = Some((c0, sc));
                }
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn dfs_token_quanpin(
    resolved: &[ResolvedToken],
    pos: usize,
    depth: usize,
    max_len: usize,
    cum_score: f64,
    hard_used: usize,
    max_hard: usize,
    score_floor: f64,
    allow_fuzzy: bool,
    fuzzy_penalty: f64,
    buf: &mut String,
    out: &mut Vec<(u16, usize, f64, bool)>,
) {
    if depth >= max_len {
        return;
    }
    let tok = &resolved[pos + depth];
    for &(ch, sp) in &tok.soft_keys {
        if !ch.is_ascii_lowercase() {
            continue;
        }
        let is_hard = tok.is_hard_deviation(sp);
        let next_hard = hard_used + (is_hard as usize);
        if next_hard > max_hard {
            continue;
        }
        let next_score = cum_score + sp;
        if next_score < score_floor {
            continue;
        }
        buf.push(ch);
        if is_syllable_prefix(buf) {
            if let Some(id) = syllable_to_id(buf) {
                let used_hard = next_hard > 0;
                if max_hard == 0 || used_hard {
                    upsert_best_syl(out, id, depth + 1, next_score, used_hard);
                    if allow_fuzzy && !used_hard {
                        for fid in fuzzy_syllable_variants(id) {
                            upsert_best_syl(out, fid, depth + 1, next_score + fuzzy_penalty, false);
                        }
                    }
                }
            }
            dfs_token_quanpin(
                resolved,
                pos,
                depth + 1,
                max_len,
                next_score,
                next_hard,
                max_hard,
                score_floor,
                allow_fuzzy,
                fuzzy_penalty,
                buf,
                out,
            );
        }
        buf.pop();
    }
}

#[allow(clippy::too_many_arguments)]
fn match_reordered_tokens_quanpin(
    resolved: &[ResolvedToken],
    pos: usize,
    order: &[usize],
    depth: usize,
    cum_spatial: f64,
    transpose_penalty: f64,
    consumed_len: usize,
    buf: &mut String,
    out: &mut Vec<(u16, usize, f64, bool)>,
) {
    if depth == order.len() {
        if let Some(id) = syllable_to_id(buf) {
            upsert_best_syl(out, id, consumed_len, cum_spatial + transpose_penalty, true);
        }
        return;
    }
    let tok = &resolved[pos + order[depth]];
    for (ch, sp) in tok.soft_primary_keys().take(2) {
        if !ch.is_ascii_lowercase() {
            continue;
        }
        let next_sp = cum_spatial + sp;
        if next_sp < -3.5 {
            continue;
        }
        buf.push(ch);
        if is_syllable_prefix(buf) {
            match_reordered_tokens_quanpin(
                resolved,
                pos,
                order,
                depth + 1,
                next_sp,
                transpose_penalty,
                consumed_len,
                buf,
                out,
            );
        }
        buf.pop();
    }
}

#[allow(clippy::too_many_arguments)]
fn match_double_tap_tokens_quanpin(
    resolved: &[ResolvedToken],
    pos: usize,
    order: &[usize],
    dup_slot: usize,
    dup_ch: char,
    dup_sc: f64,
    depth: usize,
    cum_spatial: f64,
    double_tap_penalty: f64,
    consumed_len: usize,
    buf: &mut String,
    out: &mut Vec<(u16, usize, f64, bool)>,
) {
    if depth == order.len() {
        if let Some(id) = syllable_to_id(buf) {
            upsert_best_syl(out, id, consumed_len, cum_spatial + double_tap_penalty, true);
        }
        return;
    }
    if depth == dup_slot {
        let next_sp = cum_spatial + dup_sc;
        if next_sp >= -4.0 {
            buf.push(dup_ch);
            if is_syllable_prefix(buf) {
                match_double_tap_tokens_quanpin(
                    resolved,
                    pos,
                    order,
                    dup_slot,
                    dup_ch,
                    dup_sc,
                    depth + 1,
                    next_sp,
                    double_tap_penalty,
                    consumed_len,
                    buf,
                    out,
                );
            }
            buf.pop();
        }
        return;
    }
    let tok = &resolved[pos + order[depth]];
    for (ch, sp) in tok.soft_primary_keys().take(2) {
        if !ch.is_ascii_lowercase() {
            continue;
        }
        let next_sp = cum_spatial + sp;
        if next_sp < -4.0 {
            continue;
        }
        buf.push(ch);
        if is_syllable_prefix(buf) {
            match_double_tap_tokens_quanpin(
                resolved,
                pos,
                order,
                dup_slot,
                dup_ch,
                dup_sc,
                depth + 1,
                next_sp,
                double_tap_penalty,
                consumed_len,
                buf,
                out,
            );
        }
        buf.pop();
    }
}

/// Check if `typed` is within Damerau-Levenshtein distance 1 of `target` (for English typo correction).
/// Uses the active `KeyboardLayout` geometry for substitutions (zero hardcoded QWERTY coordinates),
/// plus transposition, insertion (double-tap/extra key), and deletion (missing key).
pub fn english_typo_penalty(
    typed: &str,
    target: &str,
    layout: &KeyboardLayout,
    sub_penalty: f64,
    transpose_penalty: f64,
) -> Option<f64> {
    if typed == target {
        return Some(0.0);
    }
    let a = typed.as_bytes();
    let b = target.as_bytes();
    let la = a.len();
    let lb = b.len();
    if la < 3 || lb < 3 {
        return None;
    }

    if la == lb {
        let mut diff0 = usize::MAX;
        let mut diff1 = usize::MAX;
        let mut diff_cnt = 0usize;
        for i in 0..la {
            if a[i] != b[i] {
                if diff_cnt == 0 {
                    diff0 = i;
                } else if diff_cnt == 1 {
                    diff1 = i;
                } else {
                    return None;
                }
                diff_cnt += 1;
            }
        }
        match diff_cnt {
            1 => {
                let d = layout.key_distance(a[diff0] as char, b[diff0] as char);
                if d <= 1.28 {
                    Some(sub_penalty - 0.35 * (d - 1.0).max(0.0))
                } else {
                    Some(sub_penalty - 1.5)
                }
            }
            2 => {
                if diff1 == diff0 + 1 && a[diff0] == b[diff1] && a[diff1] == b[diff0] {
                    Some(transpose_penalty)
                } else {
                    None
                }
            }
            _ => None,
        }
    } else if la + 1 == lb {
        let (mut i, mut j) = (0, 0);
        let mut skipped = false;
        while i < la && j < lb {
            if a[i] == b[j] {
                i += 1;
                j += 1;
            } else if !skipped {
                skipped = true;
                j += 1;
            } else {
                return None;
            }
        }
        Some(sub_penalty - 0.5)
    } else if la == lb + 1 {
        let (mut i, mut j) = (0, 0);
        let mut skipped_idx = None;
        while i < la && j < lb {
            if a[i] == b[j] {
                i += 1;
                j += 1;
            } else if skipped_idx.is_none() {
                skipped_idx = Some(i);
                i += 1;
            } else {
                return None;
            }
        }
        let sidx = skipped_idx.unwrap_or(la - 1);
        let is_double_tap =
            (sidx > 0 && a[sidx] == a[sidx - 1]) || (sidx + 1 < la && a[sidx] == a[sidx + 1]);
        if is_double_tap {
            Some((transpose_penalty + 0.6).min(-4.2))
        } else {
            Some(sub_penalty - 0.5)
        }
    } else {
        None
    }
}

#[inline]
fn upsert_best_syl(
    list: &mut Vec<(u16, usize, f64, bool)>,
    id: u16,
    len: usize,
    penalty: f64,
    is_hard_typo: bool,
) {
    if let Some(existing) = list.iter_mut().find(|x| x.0 == id && x.1 == len) {
        if penalty > existing.2 || (penalty == existing.2 && existing.3 && !is_hard_typo) {
            existing.2 = penalty;
            existing.3 = is_hard_typo;
        }
    } else {
        list.push((id, len, penalty, is_hard_typo));
    }
}
