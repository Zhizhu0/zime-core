use std::collections::HashMap;
use std::path::Path;
use zime_core::{
    cosine_similarity, CandidateKind, ChannelKind, CompositionSession, ContextHint, EngineConfig,
    InputToken, KeyGeometry, KeyboardLayout, SelectOutcome, ShuangpinScheme, UserModelConfig,
    UserProfileMode, ZimeEngine,
};

fn load_engine() -> ZimeEngine {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut engine =
        ZimeEngine::from_workspace_dir(root).expect("failed to load engine from workspace");
    // Ensure unit tests start with a clean in-memory user profile
    engine.reset_user_profile();
    engine
}

#[test]
fn test_user_exact_examples() {
    let engine = load_engine();

    // 1. qwer -> 1234
    let r1 = engine.decode("qwer", 5);
    assert_eq!(r1[0].text, "1234", "qwer should decode to 1234, got {:?}", r1);
    assert_eq!(r1[0].segments[0].channel, ChannelKind::Number);

    // 2. wpwy -> 2026
    let r2 = engine.decode("wpwy", 5);
    assert_eq!(r2[0].text, "2026", "wpwy should decode to 2026, got {:?}", r2);
    assert_eq!(r2[0].segments[0].channel, ChannelKind::Number);

    // 3. nihcnnizdzoufmem -> 你好，你在做什么？
    let r3 = engine.decode("nihcnnizdzoufmem", 5);
    assert_eq!(
        r3[0].text, "你好，你在做什么？",
        "nihcnnizdzoufmem should decode to 你好，你在做什么？, got {:?}",
        r3
    );
}

#[test]
fn test_heavy_collision_symbol_key_disambiguated_by_3gram() {
    let engine = load_engine();

    // `;` maps to 27 symbols, yet 3-gram context picks `，` mid-sentence and `？` at end!
    let res = engine.decode("nihc;nizdzoufme;", 5);
    assert_eq!(
        res[0].text, "你好，你在做什么？",
        "All-symbol `;` key should disambiguate to ， and ？ via 3-gram, got {:?}",
        res
    );

    // Standalone `;` still exposes multiple candidate symbols
    let solo = engine.decode(";", 5);
    assert!(solo.len() >= 5);
    assert!(solo.iter().all(|c| c.segments[0].channel == ChannelKind::Symbol));
}

#[test]
fn test_quanpin_jianpin_english_and_mixed_sentences() {
    let engine = load_engine();

    // Quanpin automatically recognized even when Shuangpin is enabled
    let qp = engine.decode("nihao", 5);
    assert_eq!(qp[0].text, "你好");
    assert_eq!(qp[0].segments[0].channel, ChannelKind::Quanpin);

    // Jianpin automatically recognized
    let jp = engine.decode("srf", 5);
    assert_eq!(jp[0].text, "输入法");
    assert_eq!(jp[0].segments[0].channel, ChannelKind::Jianpin);

    // Shuangpin + English mixed input
    let mixed_en = engine.decode("woxihrrust", 5);
    assert_eq!(mixed_en[0].text, "我喜欢rust");

    // Number + Shuangpin mixed input (2026年, NOT 2026，？)
    let mixed_num = engine.decode("wpwynm", 5);
    assert_eq!(mixed_num[0].text, "2026年");
}

#[test]
fn test_channel_priority_weights() {
    let mut engine = load_engine();

    // Ambiguous input `xian`:
    // - Shuangpin (xiaohe): xi + an -> 西安
    // - Quanpin: xian -> 先 / 现
    let sp_first = engine.decode("xian", 5);
    assert_eq!(sp_first[0].text, "西安");
    assert_eq!(sp_first[0].segments[0].channel, ChannelKind::Shuangpin);

    // Raise Quanpin priority above Shuangpin
    engine.set_channel_weight(ChannelKind::Quanpin, 3.8);
    engine.set_channel_weight(ChannelKind::Shuangpin, 1.0);
    let qp_first = engine.decode("xian", 5);
    assert_eq!(qp_first[0].segments[0].channel, ChannelKind::Quanpin);
    assert_eq!(qp_first[0].text, "先");
}

#[test]
fn test_channel_toggle_and_only_mode() {
    let mut engine = load_engine();

    // Keep ONLY Shuangpin: disable number, english, symbol, quanpin, jianpin
    engine.set_only_channels(&[ChannelKind::Shuangpin]);
    let sp_ok = engine.decode("nihc", 3);
    assert_eq!(sp_ok[0].text, "你好");

    let no_num = engine.decode("qwer", 3);
    assert_ne!(no_num[0].text, "1234", "Number channel is disabled");

    // Re-enable all, then disable Shuangpin only
    engine.enable_all_channels();
    engine.set_channel_enabled(ChannelKind::Shuangpin, false);
    let qp_only = engine.decode("xian", 3);
    assert_eq!(qp_only[0].segments[0].channel, ChannelKind::Quanpin);
    assert_eq!(qp_only[0].text, "先");
}

#[test]
fn test_ziranma_and_custom_shuangpin_scheme() {
    let mut engine = load_engine();

    // Switch to Ziranma: ao -> k, ai -> l
    engine.set_shuangpin_scheme("ziranma").unwrap();
    let res = engine.decode("nihknnizlzoufmem", 5);
    assert_eq!(
        res[0].text, "你好，你在做什么？",
        "Ziranma shuangpin + symbols failed: {:?}",
        res
    );

    // Custom shuangpin scheme: map 'x' -> "ao" so "nihx" -> "你好"
    let mut custom = ShuangpinScheme::xiaohe();
    custom.name = "my_custom".to_string();
    custom.finals.insert('x', vec!["ao".to_string()]);
    custom.finals.insert('c', vec!["ia".to_string()]);
    engine.set_custom_shuangpin(custom);

    let custom_res = engine.decode("nihx", 3);
    assert_eq!(custom_res[0].text, "你好");
}

#[test]
fn test_custom_symbol_and_number_rules() {
    let mut engine = load_engine();

    // Remap all symbols onto letter 'z' instead of n/m
    engine.remove_symbol_mapping("n");
    engine.remove_symbol_mapping("m");
    engine.set_symbol_mapping(
        "z".to_string(),
        vec!["，".into(), "？".into(), "。".into(), "！".into()],
    );

    // Now test custom number mapping: a->1, s->2, d->3, f->4
    engine.config_mut().number_map = HashMap::from([('a', '1'), ('s', '2'), ('d', '3'), ('f', '4')]);
    let num_res = engine.decode("asdf", 3);
    assert_eq!(num_res[0].text, "1234");
}

#[test]
fn test_phase2_context_hotword_hook_neon() {
    let engine = load_engine();

    // Without context, `neon` is not in default English lexicon
    let without_ctx = engine.decode("neon", 5);
    assert_ne!(without_ctx[0].text, "neon");

    // With page hotword `neon`, engine surfaces `neon` immediately
    let ctx = ContextHint {
        page_hotwords: vec!["neon".to_string()],
        ..Default::default()
    };
    let with_ctx = engine.decode_with_context("neon", 5, &ctx);
    assert_eq!(with_ctx[0].text, "neon");
    assert_eq!(with_ctx[0].segments[0].channel, ChannelKind::English);
}

#[test]
fn test_rime_ice_rich_vocabulary_and_disambiguation() {
    let engine = load_engine();

    // Rich vocabulary unlocked by Rime Ice 8105 + base.dict.yaml (368k+ entries)
    // wuss + pbyb -> 雾凇拼音 (wu song pin yin)
    let r_ws = engine.decode("wusspbyb", 5);
    assert_eq!(r_ws[0].text, "雾凇拼音", "got {:?}", r_ws);

    // womf + qu + ii + hogo -> 我们去吃火锅 (wo men qu chi huo guo)
    let r_hg = engine.decode("womfquiihogo", 5);
    assert_eq!(r_hg[0].text, "我们去吃火锅", "got {:?}", r_hg);

    // llzilikx -> 量子力学 (liang zi li xue: l+l(iang) z+i l+i x+t(ue) -> llzilixt!)
    let r_lz = engine.decode("llzilixt", 5);
    assert_eq!(r_lz[0].text, "量子力学", "got {:?}", r_lz);

    // jiqixtxi -> 机器学习 (ji qi xue xi)
    let r_ml = engine.decode("jiqixtxi", 5);
    assert_eq!(r_ml[0].text, "机器学习", "got {:?}", r_ml);

    // qiye -> 企业 (shuangpin beats 1863 because shuangpin has higher priority & real freq!)
    let r_qy = engine.decode("qiye", 5);
    assert_eq!(r_qy[0].text, "企业", "got {:?}", r_qy);
    assert!(
        r_qy.iter().any(|c| c.text == "1863"),
        "1863 should still appear in top-5 candidates, got {:?}",
        r_qy
    );

    // Real-world tricky disambiguation: xmiifjzdgjho -> 先吃饭再干活 (NOT 先吃凡在干活)
    let r_cf = engine.decode("xmiifjzdgjho", 5);
    assert_eq!(r_cf[0].text, "先吃饭再干活", "got {:?}", r_cf);

    // Classic polyphone tongue-twister & repeated chars via Hybrid Word+Char 3-gram
    let r_hh = engine.decode("yihhxk,hhhhxk", 5);
    assert_eq!(r_hh[0].text, "一行行，行行行", "got {:?}", r_hh);

    let r_xxx = engine.decode("xkxkxk", 5);
    assert_eq!(r_xxx[0].text, "行行行", "got {:?}", r_xxx);
}

#[test]
fn test_user_dictionary_zh_and_en() {
    let mut engine = load_engine();

    // Custom Chinese word: 雾凇核心 (wu song he xin -> Xiaohe: wusshexb)
    engine
        .add_user_zh_word("雾凇核心", "wu song he xin")
        .expect("add_user_zh_word failed");
    let r_zh = engine.decode("wusshexb", 5);
    assert_eq!(r_zh[0].text, "雾凇核心", "got {:?}", r_zh);

    // Custom English word: neon (not in default lexicon)
    let before = engine.decode("neon", 5);
    assert_ne!(before[0].text, "neon");
    engine.add_user_en_word("neon");
    let after = engine.decode("neon", 5);
    assert_eq!(after[0].text, "neon", "got {:?}", after);
    assert_eq!(after[0].segments[0].channel, ChannelKind::English);
}

#[test]
fn test_personalized_time_decaying_lm() {
    let mut engine = load_engine();
    engine.set_half_life_hours(168.0); // 7 days

    let t0: u64 = 1_700_000_000;
    let initial = engine.decode_at("xmiifjzdgjho", 5, t0);
    assert_eq!(initial[0].text, "先吃饭再干活");
    let alt = initial
        .iter()
        .find(|c| c.text == "先吃饭在干活")
        .expect("expected 先吃饭在干活 in candidates")
        .clone();

    // Commit the user's preferred candidate twice at t0
    engine.commit_candidate_at(&alt, t0);
    engine.commit_candidate_at(&alt, t0 + 10);

    // Immediately after (t0 + 60s), personalized boost promotes `先吃饭在干活` to #1
    let soon = engine.decode_at("xmiifjzdgjho", 5, t0 + 60);
    assert_eq!(
        soon[0].text, "先吃饭在干活",
        "Expected personalized LM to promote committed phrase, got {:?}",
        soon
    );

    // After 60 days (> 8.5 half-lives), boost decays smoothly and base LM regains #1
    let later = engine.decode_at("xmiifjzdgjho", 5, t0 + 60 * 86400);
    assert_eq!(
        later[0].text, "先吃饭再干活",
        "Expected exponential decay after 60 days to restore base ranking, got {:?}",
        later
    );
}

#[test]
fn test_typo_correction_and_fuzzy_pinyin() {
    let mut engine = load_engine();

    // 1. Shuangpin QWERTY neighbor typo: `nijc` (j next to h; `jao` is invalid) -> 你好
    let r_sp_nb = engine.decode("nijc", 5);
    assert_eq!(r_sp_nb[0].text, "你好", "got {:?}", r_sp_nb);

    // 2. Shuangpin in-sentence QWERTY neighbor typo: `yf` (y next to u) -> `uf` (`什么`)
    let r_sp_sent = engine.decode("nihcnnizdzoyfmem", 5);
    assert_eq!(r_sp_sent[0].text, "你好，你在做什么？", "got {:?}", r_sp_sent);

    // 3. Shuangpin cross-boundary transposition: `nhic` -> `nihc` -> 你好
    let r_sp_tr = engine.decode("nhic", 5);
    assert_eq!(r_sp_tr[0].text, "你好", "got {:?}", r_sp_tr);

    // 4. Quanpin transpositions: `nhiao` & `niaho` -> 你好
    assert_eq!(engine.decode("nhiao", 5)[0].text, "你好");
    assert_eq!(engine.decode("niaho", 5)[0].text, "你好");

    // 5. Quanpin QWERTY neighbor typo: `shueufa` (e next to r) -> 输入法
    let r_qp_nb = engine.decode("shueufa", 5);
    assert_eq!(r_qp_nb[0].text, "输入法", "got {:?}", r_qp_nb);

    // 6. Quanpin double-tap typo: `nihaoo` -> 你好
    let r_qp_dup = engine.decode("nihaoo", 5);
    assert_eq!(r_qp_dup[0].text, "你好", "got {:?}", r_qp_dup);

    // 7. English typos: transposition, neighbor substitution, double-tap
    assert_eq!(engine.decode("pytohn", 5)[0].text, "python");
    assert_eq!(engine.decode("rsut", 5)[0].text, "rust");
    assert_eq!(engine.decode("helllo", 5)[0].text, "hello");
    assert_eq!(engine.decode("pythpn", 5)[0].text, "python");

    // 8. Fuzzy Pinyin when enabled (`sijie` -> 世界, `zidao` -> 知道)
    engine.set_fuzzy_enabled(true);
    let r_fz = engine.decode("zidao", 5);
    assert!(
        r_fz.iter().take(3).any(|c| c.text == "知道"),
        "Expected 知道 in top-3 with fuzzy enabled, got {:?}",
        r_fz
    );
}

#[test]
fn test_unified_token_embedding_alignment_and_custom_layout() {
    let mut engine = load_engine();

    // 1. Default QWERTY layout: 'q' is at (0.05, 0.20)
    let v_key_q = engine.token_embedding(&InputToken::key('q'));
    let v_near_q = engine.token_embedding(&InputToken::point(0.06, 0.21));
    let v_key_w = engine.token_embedding(&InputToken::key('w'));
    let v_key_m = engine.token_embedding(&InputToken::key('m'));

    assert!(v_key_q.len() >= 60, "Expected high-dim embedding, got {}", v_key_q.len());
    let sim_q_near = cosine_similarity(&v_key_q, &v_near_q);
    let sim_q_w = cosine_similarity(&v_key_q, &v_key_w);
    let sim_q_m = cosine_similarity(&v_key_q, &v_key_m);
    assert!(
        sim_q_near > 0.97,
        "Touch near 'q' should align closely with physical key 'q', got cos={}",
        sim_q_near
    );
    assert!(sim_q_near > sim_q_w && sim_q_w > sim_q_m);

    // 2. Custom layout where 'q' is explicitly placed at [0.1, 0.3]
    let mut custom_layout = KeyboardLayout::qwerty_staggered();
    custom_layout.name = "custom_q_01_03".to_string();
    if let Some(kg) = custom_layout.keys.iter_mut().find(|k| k.key == 'q') {
        kg.x = 0.10;
        kg.y = 0.30;
    } else {
        custom_layout.keys.push(KeyGeometry {
            key: 'q',
            x: 0.10,
            y: 0.30,
            width: 0.10,
            height: 0.30,
        });
    }
    engine.set_keyboard_layout(custom_layout);

    let v_custom_key_q = engine.token_embedding(&InputToken::key('q'));
    let v_custom_pt = engine.token_embedding(&InputToken::point(0.10, 0.30));
    let v_custom_near = engine.token_embedding(&InputToken::point(0.11, 0.31));
    assert!((cosine_similarity(&v_custom_key_q, &v_custom_pt) - 1.0).abs() < 1e-5);
    assert!(cosine_similarity(&v_custom_key_q, &v_custom_near) > 0.97);
}

#[test]
fn test_touch_coordinate_spatial_disambiguation_across_channels() {
    let mut engine = load_engine();

    // 1. Shuangpin double-valid syllable boundary tap:
    //    `h` is at (0.575, 0.50), `g` is at (0.475, 0.50).
    //    Tap at (0.515, 0.50) is CLOSER to `g` (d=0.40) than `h` (d=0.60),
    //    and `gc` (`gao`) is a completely valid syllable, yet soft spatial token + LM recovers `你好`!
    let r_sp = engine
        .decode_mixed("ni@(0.515,0.50)c", 5)
        .expect("parse mixed failed");
    assert_eq!(r_sp[0].text, "你好", "got {:?}", r_sp);

    // 2. Symbol boundary disambiguation:
    //    `n` (`，`) is at (0.625, 0.80), `m` (`？`) is at (0.725, 0.80).
    //    Tap at (0.685, 0.80) is CLOSER to `m` (`？`) than `n` (`，`),
    //    yet mid-sentence 3-gram context recovers `，` -> `你好，你在做什么？`!
    let r_sym = engine
        .decode_mixed("nihc@(0.685,0.80)nizdzoufmem", 5)
        .expect("parse mixed failed");
    assert_eq!(r_sym[0].text, "你好，你在做什么？", "got {:?}", r_sym);

    // 3. Full touch-only Shuangpin word with realistic finger jitter on every key:
    //    n(0.625,0.80) i(0.75,0.20) h(0.575,0.50) c(0.325,0.80)
    let touch_nihc = vec![
        InputToken::point(0.64, 0.78),
        InputToken::point(0.73, 0.22),
        InputToken::point(0.53, 0.52),
        InputToken::point(0.34, 0.79),
    ];
    let r_all_touch = engine.decode_tokens(&touch_nihc, 5);
    assert_eq!(r_all_touch[0].text, "你好", "got {:?}", r_all_touch);

    // 4. Number channel with jittered touch coordinates: q(0.05,0.20) w(0.15,0.20) e(0.25,0.20) r(0.35,0.20)
    let touch_qwer = vec![
        InputToken::point(0.06, 0.21),
        InputToken::point(0.14, 0.19),
        InputToken::point(0.26, 0.22),
        InputToken::point(0.34, 0.20),
    ];
    let r_num = engine.decode_tokens(&touch_qwer, 5);
    assert_eq!(r_num[0].text, "1234", "got {:?}", r_num);
    assert_eq!(r_num[0].segments[0].channel, ChannelKind::Number);

    // 5. English channel with boundary tap: `rust` where `u(0.65,0.20)` drifts toward `i(0.75,0.20)` at (0.71,0.20)
    let r_en = engine
        .decode_mixed("r@(0.71,0.20)st", 5)
        .expect("parse mixed failed");
    assert_eq!(r_en[0].text, "rust", "got {:?}", r_en);
    assert_eq!(r_en[0].segments[0].channel, ChannelKind::English);

    // 6. Quanpin channel with boundary tap: `nihao` where `h(0.575,0.50)` drifts toward `j(0.675,0.50)` at (0.635,0.50)
    let r_qp = engine
        .decode_mixed("ni@(0.635,0.50)ao", 5)
        .expect("parse mixed failed");
    assert_eq!(r_qp[0].text, "你好", "got {:?}", r_qp);
    assert_eq!(r_qp[0].segments[0].channel, ChannelKind::Quanpin);

    // 7. Mobile keyboard layout preset switching:
    //    On mobile layout, `h` is at (0.60, 0.50), `g` is at (0.50, 0.50).
    engine.set_keyboard_layout_by_name("mobile").unwrap();
    let r_mob = engine
        .decode_mixed("ni@(0.54,0.50)c", 5)
        .expect("parse mixed failed");
    assert_eq!(r_mob[0].text, "你好", "got {:?}", r_mob);
}

#[test]
fn test_partial_selection_single_char_commit_and_context_carryover() {
    let mut engine = load_engine();
    let mut session = CompositionSession::new(9);

    // 1. Long sentence `nihcnnizdzoufmem` -> partially select single char `妮` (2 keys),
    //    then commit remaining tail `好，你在做什么？` -> final `妮好，你在做什么？`!
    session
        .start_mixed("nihcnnizdzoufmem", &engine)
        .expect("start_mixed failed");
    let cands = session.all_candidates();
    assert_eq!(cands[0].text, "你好，你在做什么？");
    assert_eq!(cands[0].kind, CandidateKind::Full);
    assert!(
        cands.iter().any(|c| c.text == "你好" && c.kind == CandidateKind::PrefixWord && c.consumed_len == 4),
        "Expected prefix word 你好(4 keys), got {:?}",
        &cands[..cands.len().min(10)]
    );
    let ni_idx = cands
        .iter()
        .position(|c| c.text == "妮" && c.kind == CandidateKind::SingleChar && c.consumed_len == 2)
        .expect("Expected single char 妮 in exhaustive single-char candidates");

    match session.select_global(ni_idx, &mut engine) {
        SelectOutcome::Partial {
            selected_text,
            committed_so_far,
            remaining_tokens,
        } => {
            assert_eq!(selected_text, "妮");
            assert_eq!(committed_so_far, "妮");
            assert_eq!(remaining_tokens, 14);
        }
        other => panic!("Expected Partial outcome, got {:?}", other),
    }

    // Backspace should undo the partial selection back to cursor 0
    assert!(session.backspace(&engine));
    assert_eq!(session.cursor(), 0);
    assert_eq!(session.committed_text(), "");

    // Re-pick `妮`, then select #1 for the remaining tail (`好，你在做什么？`)
    let ni_idx2 = session
        .all_candidates()
        .iter()
        .position(|c| c.text == "妮" && c.consumed_len == 2)
        .unwrap();
    assert!(matches!(
        session.select_global(ni_idx2, &mut engine),
        SelectOutcome::Partial { .. }
    ));
    let tail_top1 = &session.all_candidates()[0];
    assert_eq!(
        tail_top1.text, "好，你在做什么？",
        "Remaining tail should decode cleanly, got {:?}",
        &session.all_candidates()[..5]
    );
    match session.select_global(0, &mut engine) {
        SelectOutcome::Finished { final_text, .. } => {
            assert_eq!(final_text, "妮好，你在做什么？");
        }
        other => panic!("Expected Finished outcome, got {:?}", other),
    }
    assert!(!session.is_active());

    // 2. Context carryover across partial commit with heavy-collision `;`:
    //    `nihc;nizdzoufme;` -> pick prefix word `你好` (4 keys) -> remaining `;nizdzoufme;`
    //    MUST STILL disambiguate leading `;` to `，` (not `；`) thanks to DecoderHistory!
    session
        .start_mixed("nihc;nizdzoufme;", &engine)
        .expect("start_mixed failed");
    let nh_idx = session
        .all_candidates()
        .iter()
        .position(|c| c.text == "你好" && c.consumed_len == 4)
        .expect("Expected prefix word 你好");
    assert!(matches!(
        session.select_global(nh_idx, &mut engine),
        SelectOutcome::Partial { .. }
    ));
    assert_eq!(
        session.all_candidates()[0].text,
        "，你在做什么？",
        "Committed prefix `你好` should carry over as 3-gram left context so `;` picks `，`, got {:?}",
        &session.all_candidates()[..5]
    );

    // 3. Exhaustive homophone paging & pure single-char mode:
    //    `shi` / `ui` has 30+ Chinese single characters in lexicon (well beyond old 12/24 cap)
    session.start_mixed("ui", &engine).unwrap();
    session.set_single_char_only(true, &engine);
    assert!(
        session.all_candidates().len() > 30,
        "Expected >30 single-char homophones for `shi`, got {}",
        session.all_candidates().len()
    );
    assert!(session.total_pages() >= 4);
    assert!(session.next_page());
    assert_eq!(session.page(), 1);
}

#[test]
fn test_common_words_immune_to_single_char_inflation_and_auto_phrase_learning() {
    let mut engine = load_engine();

    // 1. Even after committing single char `是` 10 times at sentence start,
    //    high-frequency words `时候` (`uihz`) and `事情` (`uiqk`) MUST remain #1 as single 2-char words!
    let shi_cand = engine.decode("ui", 5).into_iter().find(|c| c.text == "是").unwrap();
    for _ in 0..10 {
        engine.commit_candidate(&shi_cand);
    }
    let r_sh = engine.decode("uihz", 5);
    assert_eq!(r_sh[0].text, "时候", "got {:?}", r_sh);
    assert_eq!(r_sh[0].segments.len(), 1, "时候 should decode as a unified 2-char word, got {:?}", r_sh[0]);

    let r_sq = engine.decode("uiqk", 5);
    assert_eq!(r_sq[0].text, "事情", "got {:?}", r_sq);
    assert_eq!(r_sq[0].segments.len(), 1, "事情 should decode as a unified 2-char word, got {:?}", r_sq[0]);

    // 2. Partial selection auto-phrase learning:
    //    Type `lqui`, manually pick single char `流` then single char `式` (even though `式` is rank #20!).
    //    Next time typing `lqui`, `流式` MUST automatically jump to #1 as a learned compound word!
    let mut session = CompositionSession::new(9);
    session.start_mixed("lqui", &engine).unwrap();
    session.set_single_char_only(true, &engine);
    let liu_idx = session
        .all_candidates()
        .iter()
        .position(|c| c.text == "流" && c.consumed_len == 2)
        .expect("Expected single char 流");
    assert!(matches!(
        session.select_global(liu_idx, &mut engine),
        SelectOutcome::Partial { .. }
    ));

    let shi_style_idx = session
        .all_candidates()
        .iter()
        .position(|c| c.text == "式" && c.consumed_len == 2)
        .expect("Expected single char 式 in exhaustive list");
    match session.select_global(shi_style_idx, &mut engine) {
        SelectOutcome::Finished { final_text, .. } => assert_eq!(final_text, "流式"),
        other => panic!("Expected Finished(流式), got {:?}", other),
    }

    // Immediately after 1 partial-selection composition, `lqui` -> `流式` is #1!
    let r_ls = engine.decode("lqui", 5);
    assert_eq!(r_ls[0].text, "流式", "Expected auto-learned 流式 at #1, got {:?}", r_ls);

    // 3. Consecutive standalone single-char commits (`zh` -> `智` then `yr` -> `源`) also auto-learn!
    let mut session2 = CompositionSession::new(9);
    session2.start_mixed("vi", &engine).unwrap();
    session2.set_single_char_only(true, &engine);
    let zhi_idx = session2
        .all_candidates()
        .iter()
        .position(|c| c.text == "智")
        .unwrap();
    assert!(matches!(
        session2.select_global(zhi_idx, &mut engine),
        SelectOutcome::Finished { .. }
    ));

    session2.start_mixed("yr", &engine).unwrap();
    session2.set_single_char_only(true, &engine);
    let yuan_idx = session2
        .all_candidates()
        .iter()
        .position(|c| c.text == "源")
        .unwrap();
    assert!(matches!(
        session2.select_global(yuan_idx, &mut engine),
        SelectOutcome::Finished { .. }
    ));

    let r_zy = engine.decode("viyr", 5);
    assert_eq!(r_zy[0].text, "智源", "Expected consecutive single-char commits to auto-learn 智源, got {:?}", r_zy);
}

#[test]
fn test_phase2_left_right_context_and_ultra_long_page_index() {
    let mut engine = load_engine();

    // 1. Dictionary-segmented left context disambiguation:
    //    `left_context = "你好"` -> `;nizdzoufme;` picks `，` (not `；`)!
    engine.set_left_context("你好");
    let r_left_sym = engine.decode(";nizdzoufme;", 5);
    assert_eq!(
        r_left_sym[0].text, "，你在做什么？",
        "Left context `你好` should disambiguate leading `;` to `，`, got {:?}",
        r_left_sym
    );

    //    `left_context = "先吃饭"` -> `zdgjho` picks `再干活`
    engine.set_left_context("先吃饭");
    let r_left_zh = engine.decode("zdgjho", 5);
    assert_eq!(
        r_left_zh[0].text, "再干活",
        "Left context `先吃饭` should favor `再干活`, got {:?}",
        r_left_zh
    );

    // 2. Right context disambiguation when editing mid-sentence:
    //    Without context, `fj` (fan) is ambiguous (反/翻/范/饭...).
    //    With `left = "吃"` and `right = "再干活"`, `饭` cleanly takes #1!
    engine.set_surrounding_context("吃", "再干活");
    let r_mid = engine.decode("fj", 5);
    assert_eq!(
        r_mid[0].text, "饭",
        "Left `吃` + Right `再干活` should disambiguate `fj` to `饭`, got {:?}",
        r_mid
    );

    //    Right context alone (`right = "的时候"`) anchors `dazi` -> `打字`
    engine.set_surrounding_context("", "的时候");
    let r_right_only = engine.decode("dazi", 5);
    assert_eq!(
        r_right_only[0].text, "打字",
        "Right context `的时候` should keep `打字` at #1, got {:?}",
        r_right_only
    );

    // 3. Explicit frontend hotwords (Chinese + English + Number):
    engine.clear_context();
    engine.set_page_hotwords(&[
        "Antigravity".to_string(),
        "流式".to_string(),
        "2026".to_string(),
    ]);
    assert_eq!(engine.decode("antigravity", 5)[0].text, "Antigravity");
    assert_eq!(engine.decode("lqui", 5)[0].text, "流式");

    // 4. Ultra-long article (~50,000+ chars) pre-indexing & O(1) lookup:
    //    Article contains OOV proper nouns (`罗辑`, `叶文洁`), domain words (`流式`, `量子纠缠`),
    //    and CamelCase code identifiers (`ZimeEngine`, `Conformer`).
    let paragraph = "在科幻小说三体中，面壁者罗辑与天体物理学家叶文洁的对话引出了黑暗森林法则与量子纠缠通信。\
        与此同时，工程团队在 ZimeEngine 中设计了低延迟的流式解码架构，并结合 Conformer 神经网络模型处理输入。\n";
    let mut long_article = String::with_capacity(paragraph.len() * 450);
    for _ in 0..450 {
        long_article.push_str(paragraph);
    }
    assert!(long_article.chars().count() > 45_000);

    let t_idx = std::time::Instant::now();
    engine.set_page_context(&long_article, &[]);
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1000.0;
    assert!(
        idx_ms < 500.0,
        "Indexing 45k-char article took too long: {:.2} ms",
        idx_ms
    );

    // OOV proper noun `罗辑` (`loji`, where `辑` is rank #30+ under `ji`!) surfaces #1!
    let r_lj = engine.decode("loji", 5);
    assert_eq!(
        r_lj[0].text, "罗辑",
        "Long article context should boost OOV name 罗辑 to #1, got {:?}",
        r_lj
    );

    // OOV 3-char proper noun `叶文洁` (`yewfjp`) surfaces #1!
    let r_ywj = engine.decode("yewfjp", 5);
    assert_eq!(
        r_ywj[0].text, "叶文洁",
        "Long article context should boost OOV name 叶文洁 to #1, got {:?}",
        r_ywj
    );

    // Known domain word `流式` (`lqui`) from the article surfaces #1!
    let r_ls = engine.decode("lqui", 5);
    assert_eq!(
        r_ls[0].text, "流式",
        "Long article context should boost 流式 to #1, got {:?}",
        r_ls
    );

    // Code identifier `ZimeEngine` (`zimeengine`) and CamelCase split `Zime` (`zime`) + `Conformer` (`conformer`)!
    assert_eq!(engine.decode("conformer", 5)[0].text, "Conformer");
    assert_eq!(engine.decode("zime", 5)[0].text, "Zime");

    // Verify decoding accuracy with a 45k-char article indexed
    let r_long = engine.decode("nihcnnizdzoufmem", 5);
    assert_eq!(r_long[0].text, "你好，你在做什么？");

    // 5. Real-world UIA chat OOV names & long phrases (e.g. QQ nicknames & poke messages):
    //    `朱佳伟`, `廖佳文`, `你捏了捏朱佳伟`, `学习交流二群` are all OOV in the static dict,
    //    yet dynamic `ContextIndex.zh_trie` turns them into first-class Shuangpin/Quanpin/Jianpin edges!
    engine.set_page_context(
        "QQ 聊天窗口 星期五 学习交流二群 朱佳伟 廖佳文 你捏了捏朱佳伟",
        &[
            "朱佳伟".to_string(),
            "廖佳文".to_string(),
            "你捏了捏朱佳伟".to_string(),
            "学习交流二群".to_string(),
        ],
    );
    assert_eq!(
        engine.decode("ninplenpvujxww", 5)[0].text,
        "你捏了捏朱佳伟"
    );
    assert_eq!(engine.decode("vujxww", 5)[0].text, "朱佳伟");
    assert_eq!(engine.decode("vujxw", 5)[0].text, "朱佳伟");
    assert_eq!(engine.decode("zhujiawei", 5)[0].text, "朱佳伟");
    let r_zjw = engine.decode("zjw", 5);
    assert!(
        r_zjw.iter().take(3).any(|c| c.text == "朱佳伟"),
        "Expected hotword Jianpin `朱佳伟` in Top-3 for `zjw`, got {:?}",
        r_zjw
    );
    assert_eq!(engine.decode("lnjxwf", 5)[0].text, "廖佳文");
    assert_eq!(engine.decode("xtxijnlqerqy", 5)[0].text, "学习交流二群");
}

#[test]
fn test_single_letter_chinese_output_and_cross_commit_context_3gram() {
    let mut engine = load_engine();

    // 0. Verify lexicon and both word/char 3-gram LMs use zero-copy / zero-heap mmap formats.
    assert!(
        engine.lexicon_is_mmap(),
        "Expected Lexicon to load via zero-copy ZIMELX01 mmap cache"
    );
    assert_eq!(
        engine.lm_is_mmap(),
        (true, true),
        "Expected both word and char 3-gram LMs to use mmap"
    );
    assert_eq!(
        engine.lm_is_zero_heap_vocab(),
        (true, true),
        "Expected both word and char 3-gram LMs to use zero-heap ZIME3G03 vocab hash tables"
    );

    // 1. Single-letter 1-key Chinese output across Shuangpin initials (Xiaohe):
    //    `w` -> 我, `d` -> 的, `u` (sh) -> 是, `v` (zh) -> 这/中, `i` (ch) -> 出/成/长
    assert_eq!(engine.decode("w", 5)[0].text, "我");
    assert_eq!(engine.decode("d", 5)[0].text, "的");
    assert_eq!(engine.decode("u", 5)[0].text, "是");
    let r_v = engine.decode("v", 5);
    assert!(
        r_v[0].text == "这" || r_v[0].text == "中",
        "Expected 这 or 中 for Xiaohe `v` (zh), got {:?}",
        r_v
    );
    let r_i = engine.decode("i", 5);
    assert!(
        ["出", "成", "长", "从", "吃", "处"].contains(&r_i[0].text.as_str()),
        "Expected ch-initial char for Xiaohe `i`, got {:?}",
        r_i
    );

    //    Odd-length live typing word completion:
    //    `wom` -> `我们`, `nih` -> `你好`, `uiq` -> `事情`, `jiqixtx` -> `机器学习`,
    //    and `uih` surfaces `时候` in Top-3 standalone and #1 after `吃饭的`!
    assert_eq!(engine.decode("wom", 5)[0].text, "我们");
    assert_eq!(engine.decode("nih", 5)[0].text, "你好");
    let r_uih = engine.decode("uih", 5);
    assert!(
        r_uih.iter().take(3).any(|c| c.text == "时候"),
        "Expected `时候` in Top-3 for `uih`, got {:?}",
        r_uih
    );
    let ctx_shihou = ContextHint {
        left_context: "吃饭的".to_string(),
        ..Default::default()
    };
    assert_eq!(
        engine.decode_with_context("uih", 5, &ctx_shihou)[0].text,
        "时候"
    );
    assert_eq!(engine.decode("uiq", 5)[0].text, "事情");
    assert_eq!(engine.decode("jiqixtx", 5)[0].text, "机器学习");

    // 2. Context-aware cross-commit 2-gram & 3-gram learning (including punctuation/symbols!):
    //    Commit one word/symbol at a time with `left_context` advancing each step:
    //    `你好` -> `，` -> `干活` (simulating a user's personal phrase habit word-by-word!)
    let t0: u64 = 1_750_000_000;
    let c_nihao = engine.decode("nihc", 3).into_iter().find(|c| c.text == "你好").unwrap();
    let c_comma = engine.decode(";", 5).into_iter().find(|c| c.text == "，").unwrap();
    let c_zai = engine.decode("zd", 5).into_iter().find(|c| c.text == "在").unwrap();
    let c_ganhuo = engine.decode("gjho", 3).into_iter().find(|c| c.text == "干活").unwrap();

    // Commit word-by-word: "先吃饭" (left_context) -> "在" -> "干活", twice!
    for round in 0..2u64 {
        let ts = t0 + round * 100;
        engine.commit_segments_with_left_context_at(&c_zai.segments, Some("先吃饭"), false, ts);
        engine.commit_segments_with_left_context_at(&c_ganhuo.segments, Some("先吃饭在"), false, ts + 2);
    }

    // Verify real cross-commit bigrams & trigrams were recorded in user_profile!
    assert!(
        engine.user_profile().bigrams.contains_key("吃饭\t在"),
        "Expected bigram `吃饭\\t在`, got {:?}",
        engine.user_profile().bigrams.keys().collect::<Vec<_>>()
    );
    assert!(
        engine.user_profile().trigrams.contains_key("先\t吃饭\t在"),
        "Expected trigram `先\\t吃饭\\t在`, got {:?}",
        engine.user_profile().trigrams.keys().collect::<Vec<_>>()
    );
    assert!(
        engine.user_profile().trigrams.contains_key("吃饭\t在\t干活"),
        "Expected trigram `吃饭\\t在\\t干活`"
    );

    // Now typing `xmiifjzdgjho` in full immediately reflects the word-by-word learned 3-gram!
    let promoted = engine.decode_at("xmiifjzdgjho", 5, t0 + 200);
    assert_eq!(
        promoted[0].text, "先吃饭在干活",
        "Word-by-word commits with left_context should form 3-grams and promote `先吃饭在干活`, got {:?}",
        promoted
    );

    // 3. Symbol/punctuation cross-commit 3-gram learning without explicit left_context (via rolling commits):
    engine.clear_context();
    engine.commit_segments_with_left_context_at(&c_nihao.segments, None, false, t0 + 300);
    engine.commit_segments_with_left_context_at(&c_comma.segments, None, false, t0 + 302);
    engine.commit_segments_with_left_context_at(&c_ganhuo.segments, None, false, t0 + 304);
    assert!(
        engine.user_profile().bigrams.contains_key("你好\t，"),
        "Expected symbol bigram `你好\\t，`"
    );
    assert!(
        engine.user_profile().trigrams.contains_key("你好\t，\t干活"),
        "Expected symbol-bridged trigram `你好\\t，\\t干活`"
    );
}

#[test]
fn test_polyphone_reading_prior_and_short_word_eos_fix() {
    let mut engine = load_engine();

    // 1. Short standalone modern words like `实测` (`uice` / `shice`) must surface #1 on first try
    //    without being killed by `<EOS>` sentence-final bias.
    let r_uice = engine.decode("uice", 5);
    assert_eq!(
        r_uice[0].text, "实测",
        "Standalone `uice` should rank `实测` #1, got {:?}",
        r_uice
    );
    let r_shice = engine.decode("shice", 5);
    assert_eq!(
        r_shice[0].text, "实测",
        "Standalone `shice` should rank `实测` #1, got {:?}",
        r_shice
    );

    // CompositionSession must expose >2 full homophone words on Page 1 for short words (`uice`)
    let mut session = CompositionSession::new(9);
    session.start_mixed("uice", &engine).unwrap();
    let full_cnt = session
        .current_page_candidates()
        .iter()
        .filter(|c| c.kind == CandidateKind::Full)
        .count();
    assert!(
        full_cnt >= 3,
        "Expected >=3 full homophone words on Page 1 for `uice`, got {} ({:?})",
        full_cnt,
        session.current_page_candidates()
    );
    assert_eq!(session.current_page_candidates()[0].text, "实测");

    // 2. Polyphone reading prior: rare secondary readings must NOT hijack primary homophones!
    //    `di` -> `第`/`地` (NOT `的`), `liao` -> NOT `了`, `huo` -> NOT `和`
    let r_di = engine.decode("di", 5);
    assert_ne!(
        r_di[0].text, "的",
        "`di` must not rank `的[di]` #1, got {:?}",
        r_di
    );
    assert!(
        r_di[0].text == "第" || r_di[0].text == "地",
        "Expected `第` or `地` at #1 for `di`, got {:?}",
        r_di
    );
    let r_liao = engine.decode("liao", 5);
    assert_ne!(
        r_liao[0].text, "了",
        "`liao` must not rank `了[liao]` #1, got {:?}",
        r_liao
    );
    let r_huo = engine.decode("huo", 5);
    assert_ne!(
        r_huo[0].text, "和",
        "`huo` must not rank `和[huo]` #1, got {:?}",
        r_huo
    );

    // Primary readings and multi-char words containing secondary readings stay intact!
    assert_eq!(engine.decode("de", 5)[0].text, "的");
    assert_eq!(engine.decode("le", 5)[0].text, "了");
    assert_eq!(engine.decode("he", 5)[0].text, "和");
    assert_eq!(engine.decode("mudi", 5)[0].text, "目的");
    assert_eq!(engine.decode("diqt", 5)[0].text, "的确");
    assert_eq!(engine.decode("lnjp", 5)[0].text, "了解");

    // 3. Even after heavily committing `的` (via `de`) and `一遍` into user_profile,
    //    typing `diyibm` / `diyibian` MUST still output `第一遍` (NEVER `的一遍`)!
    let de_cand = engine
        .decode("de", 5)
        .into_iter()
        .find(|c| c.text == "的")
        .unwrap();
    for _ in 0..20 {
        engine.commit_candidate(&de_cand);
    }
    let yibian_cand = engine
        .decode("yibm", 5)
        .into_iter()
        .find(|c| c.text == "一遍")
        .unwrap();
    for _ in 0..5 {
        engine.commit_candidate(&yibian_cand);
    }

    let r_dyb_sp = engine.decode("diyibm", 5);
    assert_eq!(
        r_dyb_sp[0].text, "第一遍",
        "Expected `第一遍` at #1 for `diyibm` even with heavy `的`/`一遍` history, got {:?}",
        r_dyb_sp
    );
    let r_dyb_qp = engine.decode("diyibian", 5);
    assert_eq!(
        r_dyb_qp[0].text, "第一遍",
        "Expected `第一遍` at #1 for `diyibian` even with heavy `的`/`一遍` history, got {:?}",
        r_dyb_qp
    );
}

#[test]
fn test_traditional_chinese_context_awareness() {
    use std::borrow::Cow;
    use zime_core::t2s;

    // 0. T2S normalizer: zero-copy for Simplified/ASCII, accurate for Traditional + HK/TW + phrases
    assert!(matches!(t2s::to_simplified("先吃饭再干活 rust 2026"), Cow::Borrowed(_)));
    assert_eq!(t2s::to_simplified("先吃飯再幹活"), "先吃饭再干活");
    assert_eq!(t2s::to_simplified("臺積電與輝達的流式解碼架構"), "台积电与辉达的流式解码架构");
    assert_eq!(t2s::to_simplified("乾燥的頭髮與乾隆皇后以後的發展"), "干燥的头发与乾隆皇后以后的发展");
    assert_eq!(t2s::to_simplified("「學習交流二群」"), "“学习交流二群”");

    let mut engine = load_engine();

    // 1. Traditional `left_context`: `先吃飯` -> `zdgjho` picks `再干活`; `吃飯的` -> `uih` picks `时候`
    engine.set_left_context("先吃飯");
    let r_left = engine.decode("zdgjho", 5);
    assert_eq!(
        r_left[0].text, "再干活",
        "Traditional left_context `先吃飯` should favor `再干活`, got {:?}",
        r_left
    );

    engine.set_left_context("吃飯的");
    let r_left_uih = engine.decode("uih", 5);
    assert_eq!(
        r_left_uih[0].text, "时候",
        "Traditional left_context `吃飯的` should favor `时候`, got {:?}",
        r_left_uih
    );

    // 2. Traditional `right_context`: `的時候` -> `dazi` picks `打字`; `吃 | 再幹活` -> `fj` picks `饭`
    engine.set_surrounding_context("", "的時候");
    let r_right = engine.decode("dazi", 5);
    assert_eq!(
        r_right[0].text, "打字",
        "Traditional right_context `的時候` should anchor `打字`, got {:?}",
        r_right
    );

    engine.set_surrounding_context("吃", "再幹活");
    let r_mid = engine.decode("fj", 5);
    assert_eq!(
        r_mid[0].text, "饭",
        "Traditional surrounding `吃 | 再幹活` should disambiguate `fj` to `饭`, got {:?}",
        r_mid
    );

    // 3. Traditional `page_text`: preserve Traditional surface forms (`羅輯`, `葉文潔`, `量子糾纏`, `解碼`)
    //    for WYSIWYG "所见即所打", while Simplified static words remain available as #2!
    engine.clear_context();
    let trad_para = "在科幻小說三體中，面壁者羅輯與天體物理學家葉文潔的對話引出了黑暗森林法則與量子糾纏通信。\
        與此同時，工程團隊設計了低延遲的流式解碼架構。\n";
    let trad_page = trad_para.repeat(20);
    engine.set_page_context(&trad_page, &[]);
    assert_eq!(engine.decode("loji", 5)[0].text, "羅輯");
    assert_eq!(engine.decode("yewfjp", 5)[0].text, "葉文潔");
    assert_eq!(engine.decode("lqui", 5)[0].text, "流式");
    let r_lzjc = engine.decode("llzijqij", 5);
    assert_eq!(r_lzjc[0].text, "量子糾纏");
    assert!(
        r_lzjc.iter().any(|c| c.text == "量子纠缠"),
        "Simplified `量子纠缠` should remain available as fallback candidate, got {:?}",
        r_lzjc
    );
    assert_eq!(engine.decode("jpma", 5)[0].text, "解碼");

    // 4. Traditional `page_hotwords`: preserve exact Traditional surface & English casing!
    engine.set_page_context(
        "聊天視窗 學習交流二群 朱佳偉 臺積電 OpenCC",
        &[
            "朱佳偉".to_string(),
            "學習交流二群".to_string(),
            "臺積電".to_string(),
            "OpenCC".to_string(),
        ],
    );
    assert_eq!(engine.decode("vujxww", 5)[0].text, "朱佳偉");
    assert_eq!(engine.decode("vujxw", 5)[0].text, "朱佳偉");
    assert_eq!(engine.decode("zhujiawei", 5)[0].text, "朱佳偉");
    assert_eq!(engine.decode("xtxijnlqerqy", 5)[0].text, "學習交流二群");
    assert_eq!(engine.decode("tdjidm", 5)[0].text, "臺積電");
    assert_eq!(engine.decode("opencc", 5)[0].text, "OpenCC");
    let r_zjw = engine.decode("zjw", 5);
    assert!(
        r_zjw.iter().take(3).any(|c| c.text == "朱佳偉"),
        "Expected Traditional hotword `朱佳偉` preserved via Jianpin `zjw`, got {:?}",
        r_zjw
    );
}

#[test]
fn test_space_preserving_context_elements() {
    let mut engine = load_engine();

    // 1. Explicit hotwords with internal spaces (English, Traditional/Simplified CJK, and Mixed):
    engine.set_page_hotwords(&[
        "Google DeepMind".to_string(),
        "Pull Request".to_string(),
        "朱 佳 偉".to_string(),
        "確 定".to_string(),
        "Gemini 4 Neon".to_string(),
        "Rust 引擎".to_string(),
        "學習交流 2 群".to_string(),
    ]);

    // Multi-word English hotwords: continuous typing without spaces outputs exact spaces & casing!
    assert_eq!(engine.decode("googledeepmind", 5)[0].text, "Google DeepMind");
    assert_eq!(engine.decode("pullrequest", 5)[0].text, "Pull Request");
    // Individual component words also stay boosted with exact casing
    assert_eq!(engine.decode("deepmind", 5)[0].text, "DeepMind");

    // Spaced Chinese hotwords (Traditional + spaces preserved in Shuangpin, Quanpin, Jianpin!)
    assert_eq!(engine.decode("vujxww", 5)[0].text, "朱 佳 偉");
    assert_eq!(engine.decode("zhujiawei", 5)[0].text, "朱 佳 偉");
    assert_eq!(engine.decode("qtdk", 5)[0].text, "確 定");
    let r_zjw = engine.decode("zjw", 5);
    assert!(
        r_zjw.iter().take(3).any(|c| c.text == "朱 佳 偉"),
        "Expected spaced Traditional hotword `朱 佳 偉` via Jianpin `zjw`, got {:?}",
        r_zjw
    );

    // Mixed alphanumeric & CJK+English+Digit phrases with spaces (literal digits & top-row number_map!)
    assert_eq!(engine.decode("gemini4neon", 5)[0].text, "Gemini 4 Neon");
    assert_eq!(engine.decode("geminirneon", 5)[0].text, "Gemini 4 Neon");
    assert_eq!(engine.decode("rustybqk", 5)[0].text, "Rust 引擎");
    assert_eq!(engine.decode("rustyinqing", 5)[0].text, "Rust 引擎");
    assert_eq!(engine.decode("xtxijnlq2qy", 5)[0].text, "學習交流 2 群");
    assert_eq!(engine.decode("xtxijnlqwqy", 5)[0].text, "學習交流 2 群");

    // 2. Full-page document extraction of spaced elements (no explicit hotwords):
    engine.clear_context();
    let page = "歡迎使用 Visual Studio Code 開發 Rust 引擎！\
        請提交 Pull Request 並點擊 確 定 或 取 消。\
        我們在 Python 3 與 Gemini 4 Neon 上做了 beam search 實驗，beam search 效果很好。\
        聯 繫 我 們 了解 機器 學習 技術。";
    engine.set_page_context(page, &[]);

    assert_eq!(engine.decode("visualstudiocode", 5)[0].text, "Visual Studio Code");
    assert_eq!(engine.decode("pullrequest", 5)[0].text, "Pull Request");
    assert_eq!(engine.decode("beamsearch", 5)[0].text, "beam search");
    assert_eq!(engine.decode("python3", 5)[0].text, "Python 3");
    assert_eq!(engine.decode("gemini4neon", 5)[0].text, "Gemini 4 Neon");
    assert_eq!(engine.decode("rustybqk", 5)[0].text, "Rust 引擎");
    assert_eq!(engine.decode("qtdk", 5)[0].text, "確 定");
    assert_eq!(engine.decode("quxn", 5)[0].text, "取 消");
    assert_eq!(engine.decode("lmxiwomf", 5)[0].text, "聯 繫 我 們");
    assert_eq!(engine.decode("jiqixtxi", 5)[0].text, "機器 學習");

    // 3. Short 2-letter English UI/menu tokens (e.g. VS Code menu `Go`, `UI`, `me`, `he`)
    //    must NOT hijack 2-key Shuangpin syllables inside Chinese sentences!
    engine.set_page_context(
        "File Edit Selection View Go Run Terminal Help Go UI me he do in to",
        &["Go".to_string(), "UI".to_string()],
    );
    let r_go_sent = engine.decode("mwdakdgodeigxu", 5);
    assert_eq!(
        r_go_sent[0].text, "没打开过的程序",
        "2-letter context word `Go` must not hijack `过` in `没打开过的程序`, got {:?}",
        r_go_sent
    );
    // Standalone `go` still keeps `Go` easily accessible in Top-3!
    let r_go_solo = engine.decode("go", 5);
    assert!(
        r_go_solo.iter().take(3).any(|c| c.text == "Go"),
        "Standalone `go` should still surface `Go` in Top-3, got {:?}",
        r_go_solo
    );
}

#[test]
fn test_page_temporary_3gram_symbols_paths_and_user_inflation_fix() {
    let mut engine = load_engine();

    // 1. Temporary page char 3-gram for exact punctuation/symbols & code paths on screen:
    let page = "46.1万 负债9000亿美元！Anthropic 上市，泡沫要破了吗？\n\
        请修改 src/context.rs 和 zime-core 里的 user_profile.json。";
    engine.set_page_context(page, &[]);

    // Exact punctuation disambiguation via temporary page 3-gram (`('美','元','！')`, `('上','市','，')`, `('了','吗','？')`)
    let r_debt = engine.decode("fuvdopppyimwyr;", 5);
    assert_eq!(
        r_debt[0].text, "负债9000亿美元！",
        "Page 3-gram should pick exact fullwidth `！` for `;` after `负债9000亿美元`, got {:?}",
        r_debt
    );
    let r_bubble = engine.decode("uhui;pcmoycpolema;", 5);
    assert_eq!(
        r_bubble[0].text, "上市，泡沫要破了吗？",
        "Page 3-gram should pick `，` and `？` on `;`, got {:?}",
        r_bubble
    );

    // `;` must expose ALL 32 printable ASCII punctuation/symbols alongside Chinese symbols!
    let solo_syms = engine.decode_ime_candidates(";", 6, 128);
    for ascii_sym in [
        "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/", ":", ";",
        "<", "=", ">", "?", "@", "[", "\\", "]", "^", "_", "`", "{", "|", "}", "~",
    ] {
        assert!(
            solo_syms.iter().any(|c| c.text == ascii_sym),
            "Expected ASCII symbol `{}` under `;`, got {} candidates",
            ascii_sym,
            solo_syms.len()
        );
    }

    // Halfwidth ASCII `!` on screen must win strictly over fullwidth `！` (and vice versa!)
    engine.set_page_context("负债9000亿美元! Hello World! fn foo(bar)", &[]);
    assert_eq!(
        engine.decode("fuvdopppyimwyr;", 5)[0].text,
        "负债9000亿美元!",
        "Page 3-gram should pick exact halfwidth `!` when screen shows halfwidth `!`"
    );
    assert_eq!(
        engine.decode("world;", 5)[0].text,
        "World!",
        "Page 3-gram should pick exact ASCII `!` after `World`"
    );
    engine.set_page_context(page, &[]);

    // Code paths & symbol compounds: work BOTH literally (`src/context.rs`), via `;` (`src;context.rs`),
    // AND modeless without symbols (`srccontextrs`, `zimecore`, `userprofilejson`, `461wj`)!
    assert_eq!(engine.decode("src/context.rs", 5)[0].text, "src/context.rs");
    assert_eq!(engine.decode("srccontextrs", 5)[0].text, "src/context.rs");
    assert_eq!(engine.decode("src;context.rs", 5)[0].text, "src/context.rs");
    assert_eq!(engine.decode("context.rs", 5)[0].text, "context.rs");
    assert_eq!(engine.decode("zime-core", 5)[0].text, "zime-core");
    assert_eq!(engine.decode("zimecore", 5)[0].text, "zime-core");
    assert_eq!(
        engine.decode("user_profile.json", 5)[0].text,
        "user_profile.json"
    );
    assert_eq!(
        engine.decode("userprofilejson", 5)[0].text,
        "user_profile.json"
    );
    assert_eq!(engine.decode("46.1wj", 5)[0].text, "46.1万");
    assert_eq!(engine.decode("461wj", 5)[0].text, "46.1万");

    // 2. Temporary page 3-gram honors exact screen phrase `没打开Go的程序` WHEN it is actually on the page!
    engine.set_page_context("我今天还没打开Go的程序呢", &[]);
    assert_eq!(engine.decode("mwdakdgodeigxu", 5)[0].text, "没打开Go的程序");

    // 3. Bug fixes: `qtui` -> `确实` (NOT `其他UI`) and `dabuiuld` / `uidabuiuld` -> `打不出来` / `是打不出来`
    //    (NOT `大部出来` / `是大部出来`) even after committing `其他`, `UI`, `大`, `部`, `出来`!
    engine.set_page_context("UI 界面 其他", &["UI".to_string()]);
    let c_qt = engine
        .decode("qt", 10)
        .into_iter()
        .find(|c| c.text == "其他")
        .unwrap();
    let c_ui = engine
        .decode("ui", 10)
        .into_iter()
        .find(|c| c.text.eq_ignore_ascii_case("ui"))
        .unwrap();
    for _ in 0..3 {
        engine.commit_segments_with_left_context(&c_qt.segments, None, false);
        engine.commit_segments_with_left_context(&c_ui.segments, Some("其他"), false);
    }
    let r_qtui = engine.decode("qtui", 5);
    assert_eq!(
        r_qtui[0].text, "确实",
        "`qtui` must stay `确实` even after committing `其他` + `UI`, got {:?}",
        r_qtui
    );

    // Even after committing `大`, `部`, and `出来` independently many times (e.g. `大部分`, `出来`),
    // unified 4-char word `打不出来` must still beat split `大 + 部 + 出来`!
    engine.clear_context();
    let c_da = engine
        .decode("da", 5)
        .into_iter()
        .find(|c| c.text == "大")
        .unwrap();
    let c_bu = engine
        .decode("bu", 5)
        .into_iter()
        .find(|c| c.text == "部")
        .unwrap();
    let c_cl = engine
        .decode("iuld", 5)
        .into_iter()
        .find(|c| c.text == "出来")
        .unwrap();
    for _ in 0..5 {
        engine.commit_segments_with_left_context(&c_da.segments, Some("很"), false);
        engine.commit_segments_with_left_context(&c_bu.segments, Some("全"), false);
        engine.commit_segments_with_left_context(&c_cl.segments, Some("跑"), false);
    }
    let r_dbcl = engine.decode("dabuiuld", 5);
    assert_eq!(
        r_dbcl[0].text, "打不出来",
        "`dabuiuld` must decode to `打不出来` (not `大部出来`), got {:?}",
        r_dbcl
    );
    let r_sdbcl = engine.decode("uidabuiuld", 5);
    assert_eq!(
        r_sdbcl[0].text, "是打不出来",
        "`uidabuiuld` must decode to `是打不出来` (not `是大部出来`), got {:?}",
        r_sdbcl
    );
}

#[test]
fn test_case_sensitive_context_english_variants() {
    let mut engine = load_engine();

    // Real-world regression: page mentions `Win` / `Win32` / `WinEvent` MANY times earlier (and in hotwords),
    // AND later contains `过滤 win="" 且无内容的瞬态壳窗口；` with lowercase `win`.
    // Typing `golvwin;;;qpwunwrsdeuytdkeilkz;` MUST preserve lowercase `win` (NOT hijack to `Win`),
    // while `dmydwin32` / `dmydwin` after `调用` preserves uppercase `Win`!
    let page = "\
        Win32 窗口焦点事件监听：WinEvent Hook 捕获 Win 句柄与 Win32 API 状态。\n\
        Win32 调试日志：Win 切换频繁，Win11 下 WinEvent 会产生大量 Win 通知。\n\
        修复方案：\n\
        - 过滤 win=\"\" 且无内容的瞬态壳窗口；\n\
        - 调用 Win 句柄前检查可见性。\n";
    engine.set_page_context(
        page,
        &[
            "Win".to_string(),
            "Win32".to_string(),
            "WinEvent".to_string(),
        ],
    );

    let r_lower = engine.decode("golvwin;;;qpwunwrsdeuytdkeilkz;", 5);
    assert_eq!(
        r_lower[0].text, "过滤win=\"\"且无内容的瞬态壳窗口；",
        "Exact page context `过滤 win=\"\"` must pick lowercase `win` even when `Win`/`Win32` appears many times earlier, got {:?}",
        r_lower
    );

    let r_upper = engine.decode("dnyswinjubk", 5);
    assert_eq!(
        r_upper[0].text, "调用Win句柄",
        "Exact page context `调用 Win 句柄` must pick uppercase `Win`, got {:?}",
        r_upper
    );

    // Standalone `win` exposes BOTH `Win` and `win` in Top-3 candidates!
    let r_solo = engine.decode("win", 5);
    assert!(
        r_solo.iter().take(3).any(|c| c.text == "Win")
            && r_solo.iter().take(3).any(|c| c.text == "win"),
        "Standalone `win` should expose both `Win` and `win` variants, got {:?}",
        r_solo
    );

    // Explicit Shift-uppercase typing also respects the user's casing (`Rust` vs `rust`)
    engine.clear_context();
    assert_eq!(engine.decode("Rust", 5)[0].text, "Rust");
    assert_eq!(engine.decode("rust", 5)[0].text, "rust");
}

#[test]
fn test_dict_pack_all_four_formats_and_demo_files() {
    let mut engine = load_engine();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let packs_repo = root.parent().unwrap().join("zime-packs");
    assert!(
        packs_repo.exists(),
        "Expected sibling extension pack repo at {}",
        packs_repo.display()
    );

    // Mount all 3 demo packs from sibling `../zime-packs/dicts/demos/` simultaneously
    let st_med = engine
        .load_dict_pack_file(
            "medical",
            &packs_repo.join("dicts/demos/medical_demo.txt"),
            Some(3.6),
        )
        .expect("zime-packs medical_demo.txt should load");
    let st_dev = engine
        .load_dict_pack_file(
            "dev",
            &packs_repo.join("dicts/demos/dev_demo.txt"),
            Some(3.8),
        )
        .expect("zime-packs dev_demo.txt should load");
    let st_trend = engine
        .load_dict_pack_file(
            "trending",
            &packs_repo.join("dicts/demos/trending_demo.txt"),
            Some(3.6),
        )
        .expect("zime-packs trending_demo.txt should load");

    assert!(st_med.zh_entries >= 10 && st_med.mixed_entries >= 1);
    assert!(st_dev.en_entries >= 6 && st_dev.mixed_entries >= 3);
    assert!(st_trend.zh_entries >= 7 && st_trend.mixed_entries >= 1);
    assert_eq!(engine.dict_pack_stats().len(), 3);

    // Format 1 (word only, auto-inferred pinyin): `阿莫西林` via Shuangpin (`aamoxilb`) and Quanpin (`amoxilin`)
    let r_amxl_sp = engine.decode("aamoxilb", 5);
    assert_eq!(
        r_amxl_sp[0].text, "阿莫西林",
        "Word-only pack entry `阿莫西林` should decode #1 in Shuangpin, got {:?}",
        r_amxl_sp
    );
    assert!(r_amxl_sp[0].segments[0].pack_score > 0.0);
    let r_amxl_qp = engine.decode("amoxilin", 5);
    assert_eq!(
        r_amxl_qp[0].text, "阿莫西林",
        "Word-only pack entry `阿莫西林` should decode #1 in Quanpin, got {:?}",
        r_amxl_qp
    );

    // Format 2 (word + explicit pinyin for polyphone): `重仓\tzhong cang` (`vsch`) and `大夫\tdai fu` (`ddfu`)
    let r_zc = engine.decode("vsch", 5);
    assert_eq!(
        r_zc[0].text, "重仓",
        "Explicit polyphone pinyin `重仓` (zhong cang) should decode #1, got {:?}",
        r_zc
    );
    let r_df = engine.decode("ddfu", 5);
    assert_eq!(
        r_df[0].text, "大夫",
        "Explicit polyphone pinyin `大夫` (dai fu) should decode #1, got {:?}",
        r_df
    );

    // Format 3 (word + weight): `心肌梗死` (`xbjiggsi`), `红温` (`hswf`), `DeepSeek`, `Vibe Coding`
    assert_eq!(engine.decode("xbjiggsi", 5)[0].text, "心肌梗死");
    assert_eq!(engine.decode("hswf", 5)[0].text, "红温");
    assert_eq!(engine.decode("deepseek", 5)[0].text, "DeepSeek");
    assert_eq!(engine.decode("vibecoding", 5)[0].text, "Vibe Coding");

    // Format 4 (word + pinyin + weight, including mixed-script & Rime YAML header): `MCP协议` (`mcpxpyi`)
    let r_mcp = engine.decode("mcpxpyi", 5);
    assert_eq!(
        r_mcp[0].text, "MCP协议",
        "Mixed-script pack entry `MCP协议` should decode #1, got {:?}",
        r_mcp
    );
    assert_eq!(engine.decode("zimecore", 5)[0].text, "zime-core");
    assert_eq!(engine.decode("nodejs", 5)[0].text, "Node.js");

    // Hot disable & re-enable without rebuilding base lexicon
    assert!(engine.set_dict_pack_enabled("dev", false));
    let r_mcp_off = engine.decode("mcpxpyi", 5);
    assert_ne!(
        r_mcp_off[0].text, "MCP协议",
        "Disabled `dev` pack should stop emitting `MCP协议`, got {:?}",
        r_mcp_off
    );
    assert!(engine.set_dict_pack_enabled("dev", true));
    assert_eq!(engine.decode("mcpxpyi", 5)[0].text, "MCP协议");

    // Unload pack cleanly
    assert!(engine.remove_dict_pack("trending"));
    assert_eq!(engine.dict_pack_stats().len(), 2);

    // Also verify loading all real domain packs from `../zime-packs/dicts/domains/` with 0 skipped entries!
    engine.clear_dict_packs();
    let domain_dir = packs_repo.join("dicts/domains");
    let mut loaded_domains = 0usize;
    for entry in std::fs::read_dir(&domain_dir).expect("read zime-packs/dicts/domains") {
        let path = entry.unwrap().path();
        if path.is_file() {
            let id = path.file_stem().unwrap().to_string_lossy().to_string();
            let st = engine
                .load_dict_pack_file(&id, &path, Some(3.6))
                .expect("domain pack should load cleanly");
            assert_eq!(
                st.skipped_entries, 0,
                "Domain pack {} should have 0 skipped entries, stats={:?}",
                id, st
            );
            assert!(st.total_entries >= 100);
            loaded_domains += 1;
        }
    }
    assert!(loaded_domains >= 7, "Expected >= 7 domain packs in zime-packs");
}

#[test]
fn test_dict_pack_weight_isolation_and_anti_hijack() {
    let mut engine = load_engine();

    // Pack A has an absurdly huge raw weight (999,999,999,999) on an OOV homophone `宏蚊` (hong wen),
    // but its pack-level boost is only 1.8.
    // Pack B has a tiny raw weight (1) on `红温` (hong wen), with pack-level boost 4.2.
    engine
        .load_dict_pack_str(
            "nuke_pack",
            "低权词\t10\n宏蚊\t999999999999\nai\t999999999999\ngo\t999999999999\n",
            Some(1.8),
        )
        .unwrap();
    engine
        .load_dict_pack_str("preferred_pack", "红温\t1\n", Some(4.2))
        .unwrap();

    // 1. Cross-pack isolation: `preferred_pack` (boost=4.2, raw=1) MUST beat `nuke_pack` (boost=1.8, raw=1e12)!
    let r_hw = engine.decode("hswf", 5);
    assert_eq!(
        r_hw[0].text, "红温",
        "Higher pack-level boost must beat absurd raw file weight in another pack, got {:?}",
        r_hw
    );
    // Verify `nuke_pack` boost is strictly capped at its configured pack boost (1.8)
    let nuke_boost = engine.dict_pack_index().edge_boost(
        "宏蚊",
        ChannelKind::Shuangpin,
        engine.config().dict_packs.max_boost_per_edge,
    );
    assert!(
        nuke_boost <= 1.8 + 1e-6,
        "Raw weight 1e12 must be normalized and capped at pack boost 1.8, got {}",
        nuke_boost
    );

    // 2. Global hard cap: even if someone sets a pack boost to 100.0, it is clamped by `max_boost_per_edge` (6.0).
    assert!(engine.set_dict_pack_boost("nuke_pack", 100.0));
    let capped = engine.dict_pack_index().edge_boost(
        "宏蚊",
        ChannelKind::Shuangpin,
        engine.config().dict_packs.max_boost_per_edge,
    );
    assert!(
        capped <= engine.config().dict_packs.max_boost_per_edge + 1e-6,
        "Pack boost must never exceed global max_boost_per_edge, got {}",
        capped
    );
    // Short 2-letter English words (`ai`, `go`) are additionally scaled down (x0.35) to prevent hijacking normal Chinese!
    let short_en_boost = engine.dict_pack_index().edge_boost(
        "ai",
        ChannelKind::English,
        engine.config().dict_packs.max_boost_per_edge,
    );
    assert!(
        short_en_boost <= engine.config().dict_packs.max_boost_per_edge * 0.35 + 1e-6,
        "2-letter English pack entry must be scaled down, got {}",
        short_en_boost
    );

    // 3. Normal sentences & words MUST NOT be hijacked even with extreme pack weights!
    assert_eq!(engine.decode("nihcnnizdzoufmem", 5)[0].text, "你好，你在做什么？");
    assert_eq!(engine.decode("qtui", 5)[0].text, "确实");

    // 4. Page Context (`ContextIndex`) retains top authority over external dictionary packs ("所见即所打")!
    assert!(engine.set_dict_pack_boost("nuke_pack", 1.8));
    engine.set_page_hotwords(&["宏文".to_string()]);
    let r_ctx = engine.decode("hswf", 5);
    assert_eq!(
        r_ctx[0].text, "宏文",
        "Active page context hotword `宏文` must override static dict pack `红温`, got {:?}",
        r_ctx
    );
}

#[test]
fn test_key_conditioned_code_prefs_yg_should_learn_yinggai() {
    let mut engine = load_engine();

    // User frequently commits `一个` via full Shuangpin `yige` (30 times)
    let c_yige = engine
        .decode("yige", 5)
        .into_iter()
        .find(|c| c.text == "一个")
        .expect("`yige` should produce `一个`");
    for _ in 0..30 {
        engine.commit_candidate(&c_yige);
    }

    // Initially `yg` ranks `一个` #1
    let r_before = engine.decode("yg", 8);
    assert_eq!(r_before[0].text, "一个");

    // User explicitly selects `应该` on `yg` twice
    let c_yg_yinggai = r_before
        .into_iter()
        .find(|c| c.text == "应该")
        .expect("`yg` should include `应该`");
    for _ in 0..2 {
        engine.commit_candidate(&c_yg_yinggai);
    }

    // Now `yg` MUST rank `应该` #1 despite 30 `yige`->`一个` commits!
    let r_after = engine.decode("yg", 5);
    assert_eq!(
        r_after[0].text, "应该",
        "Selecting `应该` on `yg` must beat `一个` accumulated from `yige`, got {:?}",
        r_after
    );
    // And full Shuangpin `yige` MUST still rank `一个` #1!
    assert_eq!(engine.decode("yige", 5)[0].text, "一个");
}

#[test]
fn test_shuangpin_beats_jianpin_and_short_en_page_noise_gjle() {
    let mut engine = load_engine();

    // Simulate realistic user history: user has typed `感觉` (10x) and `了` (40x), but NEVER `干了` yet!
    let c_gj = engine
        .decode("gjjt", 5)
        .into_iter()
        .find(|c| c.text == "感觉")
        .unwrap();
    let c_le = engine
        .decode("le", 5)
        .into_iter()
        .find(|c| c.text == "了")
        .unwrap();
    for _ in 0..10 {
        engine.commit_candidate(&c_gj);
    }
    for _ in 0..40 {
        engine.commit_candidate(&c_le);
    }

    // Page text contains common words (`工具`, `感觉`, `感觉了`) AND stray 2-letter lowercase `gj`!
    engine.set_surrounding_context("，比如，我打", "。另外，我已经在上级创建了扩展包的仓库");
    engine.set_page_context(
        "讨论工具和感觉，感觉了很多次，日志里还有 gj 测试工具与感觉。",
        &[],
    );

    let r = engine.decode("gjle", 5);
    assert!(
        !r.iter().take(3).any(|c| c.text == "gj了"),
        "Stray 2-letter lowercase `gj` on page must NOT hijack `gjle` into `gj了`, got {:?}",
        r
    );
    let pos_ganle = r
        .iter()
        .position(|c| c.text == "干了")
        .expect("`干了` must appear in top candidates");
    let pos_ganjuele = r
        .iter()
        .position(|c| c.text == "感觉了")
        .unwrap_or(usize::MAX);
    let pos_gongjule = r
        .iter()
        .position(|c| c.text == "工具了")
        .unwrap_or(usize::MAX);
    assert!(
        pos_ganle < pos_ganjuele && pos_ganle < pos_gongjule,
        "Shuangpin `干了` (pos={}) must rank strictly ahead of Jianpin `感觉了` (pos={}) and `工具了` (pos={}), got {:?}",
        pos_ganle,
        pos_ganjuele,
        pos_gongjule,
        r
    );
    // And without mid-sentence right-context bias, `gjle` decodes `干了` at #1 directly!
    engine.set_surrounding_context("", "");
    assert_eq!(
        engine.decode("gjle", 5)[0].text,
        "干了",
        "Standalone `gjle` must rank `干了` #1 even when `感觉`/`工具`/`gj` are on screen"
    );
}

#[test]
fn test_conjunction_bkqp_beats_bk10_with_page_numbers_and_short_en() {
    let mut engine = load_engine();

    // Even when the page contains `BK`, `bk`, and repeated `10` (timestamps/counts),
    // and the user has NEVER committed `并且` yet, typing `bkqp` must decode `并且` #1 (not `BK10`/`bk10`)!
    engine.set_left_context("原文显示，");
    engine.set_page_context(
        "WorkBuddy 10条记录 BK bk 测试 10 点 10:57 共 10 项",
        &[],
    );

    let r1 = engine.decode("bkqp", 5);
    assert_eq!(
        r1[0].text, "并且",
        "Conjunction `并且` must beat `BK10`/`bk10` after comma, got {:?}",
        r1
    );

    engine.set_left_context("");
    let r2 = engine.decode("bkqp", 5);
    assert_eq!(
        r2[0].text, "并且",
        "Standalone `bkqp` must decode `并且` #1 even with `BK` and `10` on screen, got {:?}",
        r2
    );
}

#[test]
fn test_typo_does_not_hijack_exact_words_dazi_vs_dzai() {
    let mut engine = load_engine();

    // 1. Clean baseline: `dazi` (`打字`) and `dzai` (`都爱`) are both exact Shuangpin words.
    //    Cross-syllable transposition must NEVER rewrite one into the other!
    let r_dazi = engine.decode("dazi", 5);
    assert_eq!(r_dazi[0].text, "打字", "got {:?}", r_dazi);
    assert!(
        !r_dazi.iter().take(3).any(|c| c.text == "都爱"),
        "Exact word `dazi` must not be polluted by cross-transposition `都爱`, got {:?}",
        r_dazi
    );

    let r_dzai = engine.decode("dzai", 5);
    assert_eq!(r_dzai[0].text, "都爱", "got {:?}", r_dzai);
    assert!(
        !r_dzai.iter().take(3).any(|c| c.text == "打字"),
        "Exact word `dzai` must not be polluted by cross-transposition `打字`, got {:?}",
        r_dzai
    );

    // 2. Context baseline: after `我` (or `wodazi`), `dazi` MUST stay `打字` (never `都爱`!)
    engine.set_left_context("我");
    let r_wo_dazi = engine.decode("dazi", 5);
    assert_eq!(
        r_wo_dazi[0].text, "打字",
        "After `我`, exact `dazi` must decode `打字` (not typo `都爱`), got {:?}",
        r_wo_dazi
    );
    engine.clear_context();
    assert_eq!(engine.decode("wodazi", 5)[0].text, "我打字");
    assert_eq!(engine.decode("wodzai", 5)[0].text, "我都爱");

    // 3. Heavy user history on `打字` (20 commits standalone & after `我`) must NEVER make `dzai`
    //    or `wodzai` rank `打字` / `我打字` ahead of exact `都爱` / `我都爱`!
    let c_dazi = engine
        .decode("dazi", 5)
        .into_iter()
        .find(|c| c.text == "打字")
        .unwrap();
    for _ in 0..20 {
        engine.commit_segments_with_left_context(&c_dazi.segments, Some("我"), false);
    }
    let r_dzai_after = engine.decode("dzai", 5);
    assert_eq!(
        r_dzai_after[0].text, "都爱",
        "Typing `dzai` after 20 commits of `打字` must still rank `都爱` #1, got {:?}",
        r_dzai_after
    );
    let r_wodzai_after = engine.decode("wodzai", 5);
    assert_eq!(
        r_wodzai_after[0].text, "我都爱",
        "Typing `wodzai` after 20 commits of `我打字` must still rank `我都爱` #1, got {:?}",
        r_wodzai_after
    );

    // 4. Conversely, heavy user history on `都爱` (20 commits) must NEVER make `dazi` / `wodazi`
    //    output `都爱` / `我都爱`!
    let c_dzai = engine
        .decode("dzai", 5)
        .into_iter()
        .find(|c| c.text == "都爱")
        .unwrap();
    for _ in 0..20 {
        engine.commit_segments_with_left_context(&c_dzai.segments, Some("我"), false);
    }
    let r_dazi_after = engine.decode("dazi", 5);
    assert_eq!(
        r_dazi_after[0].text, "打字",
        "Typing `dazi` after 20 commits of `都爱` must still rank `打字` #1, got {:?}",
        r_dazi_after
    );
    let r_wodazi_after = engine.decode("wodazi", 5);
    assert_eq!(
        r_wodazi_after[0].text, "我打字",
        "Typing `wodazi` after 20 commits of `我都爱` must still rank `我打字` #1, got {:?}",
        r_wodazi_after
    );

    // 5. Even for a non-dictionary 2-char exact syllable sequence (`hazi` -> `哈` + `子`),
    //    committing transposition candidate `厚爱` (`hzai`) 20 times + page hotword `厚爱`
    //    must NOT let typo `厚爱` hijack exact `哈子`!
    let c_houai = engine
        .decode("hzai", 5)
        .into_iter()
        .find(|c| c.text == "厚爱")
        .unwrap();
    for _ in 0..20 {
        engine.commit_candidate(&c_houai);
    }
    engine.set_page_hotwords(&["厚爱".to_string()]);
    let r_hazi = engine.decode("hazi", 5);
    assert_eq!(
        r_hazi[0].text, "哈子",
        "Heavy user history + hotword on `厚爱` must not let typo hijack exact `hazi` -> `哈子`, got {:?}",
        r_hazi
    );

    // 6. Genuine cross-transpositions where no exact word matches (`nhic` -> `你好`, `wmof` -> `我们`) still work!
    engine.clear_context();
    assert_eq!(engine.decode("nhic", 5)[0].text, "你好");
    assert_eq!(engine.decode("wmof", 5)[0].text, "我们");
}

#[test]
fn test_user_profile_isolation_and_ephemeral_in_memory_mode() {
    let mut engine = load_engine();
    let unique_dir = std::env::temp_dir().join(format!(
        "zime_profile_isolation_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&unique_dir).unwrap();
    let work_json = unique_dir.join("work.json");
    let game_json = unique_dir.join("game.json");

    // 1. Switch to `work.json` and learn work-specific Chinese/English words, personalized 3-gram, and code_prefs
    let bound_work = engine
        .switch_user_profile(&work_json, false)
        .expect("switch to work.json failed");
    assert_eq!(bound_work, work_json);
    assert_eq!(engine.user_profile_mode(), UserProfileMode::File(work_json.clone()));
    assert!(!engine.is_in_memory_profile());

    engine
        .add_user_zh_word("智源核心", "zhi yuan he xin")
        .expect("add work zh word");
    engine.add_user_en_word("worktool");

    let alt_zai = engine
        .decode("xmiifjzdgjho", 5)
        .into_iter()
        .find(|c| c.text == "先吃饭在干活")
        .expect("expected 先吃饭在干活 candidate");
    for _ in 0..3 {
        engine.commit_candidate(&alt_zai);
    }
    let yg_yinggai = engine
        .decode("yg", 8)
        .into_iter()
        .find(|c| c.text == "应该")
        .expect("expected 应该 for yg");
    for _ in 0..3 {
        engine.commit_candidate(&yg_yinggai);
    }

    assert_eq!(engine.decode("viyrhexb", 5)[0].text, "智源核心");
    assert_eq!(engine.decode("worktool", 5)[0].text, "worktool");
    assert_eq!(engine.decode("xmiifjzdgjho", 5)[0].text, "先吃饭在干活");
    assert_eq!(engine.decode("yg", 5)[0].text, "应该");

    // 2. Switch to `game.json` (saving `work.json`): EVERYTHING learned in work mode MUST be forgotten!
    let bound_game = engine
        .switch_user_profile(&game_json, true)
        .expect("switch to game.json failed");
    assert_eq!(bound_game, game_json);
    assert!(work_json.exists(), "work.json should have been saved before switching");
    assert_eq!(engine.user_profile_mode(), UserProfileMode::File(game_json.clone()));

    assert_ne!(
        engine.decode("viyrhexb", 5)[0].text,
        "智源核心",
        "Work custom Chinese word must NOT leak into game profile"
    );
    assert_ne!(
        engine.decode("worktool", 5)[0].text,
        "worktool",
        "Work custom English word must NOT leak into game profile"
    );
    assert_eq!(
        engine.decode("xmiifjzdgjho", 5)[0].text,
        "先吃饭再干活",
        "Work personalized LM must NOT leak into game profile"
    );
    assert_ne!(
        engine.decode("yg", 5)[0].text,
        "应该",
        "Work code_prefs must NOT leak into game profile"
    );

    // Learn game-specific vocabulary in `game.json` (verify it's NOT #1 before adding!)
    assert_ne!(engine.decode("moyrfubf", 5)[0].text, "墨渊副本");
    assert_ne!(engine.decode("bossrush", 5)[0].text, "bossrush");
    engine
        .add_user_zh_word("墨渊副本", "mo yuan fu ben")
        .expect("add game zh word");
    engine.add_user_en_word("bossrush");
    assert_eq!(engine.decode("moyrfubf", 5)[0].text, "墨渊副本");
    assert_eq!(engine.decode("bossrush", 5)[0].text, "bossrush");

    // 3. Configure rich context awareness BEFORE switching to ephemeral in-memory mode
    engine.set_surrounding_context("吃", "再干活");
    engine.set_page_context(
        "页面内容包含朱佳伟与 Antigravity，以及 neon 灯效。",
        &["neon".to_string(), "朱佳伟".to_string(), "Antigravity".to_string()],
    );
    assert_eq!(engine.decode("fj", 5)[0].text, "饭");
    assert_eq!(engine.decode("neon", 5)[0].text, "neon");
    assert_eq!(engine.decode("vujxww", 5)[0].text, "朱佳伟");

    // 4. Switch to unspecified / ephemeral in-memory profile (saves `game.json` first)
    engine
        .use_in_memory_profile(true)
        .expect("switch to in-memory profile failed");
    assert!(game_json.exists(), "game.json should have been saved before switching");
    assert!(engine.is_in_memory_profile());
    assert_eq!(engine.user_profile_path(), None);
    assert_eq!(engine.user_profile_mode(), UserProfileMode::InMemory);

    // Neither work nor game learned words leak into ephemeral mode
    assert_ne!(engine.decode("viyrhexb", 5)[0].text, "智源核心");
    assert_ne!(engine.decode("moyrfubf", 5)[0].text, "墨渊副本");
    assert_ne!(engine.decode("worktool", 5)[0].text, "worktool");
    assert_ne!(engine.decode("bossrush", 5)[0].text, "bossrush");

    // Context awareness MUST remain 100% intact in ephemeral in-memory mode!
    assert_eq!(
        engine.decode("fj", 5)[0].text,
        "饭",
        "Surrounding context (吃 | 再干活) must stay intact in in-memory profile mode"
    );
    assert_eq!(
        engine.decode("neon", 5)[0].text,
        "neon",
        "Page hotword `neon` must stay intact in in-memory profile mode"
    );
    assert_eq!(
        engine.decode("vujxww", 5)[0].text,
        "朱佳伟",
        "Page OOV name `朱佳伟` must stay intact in in-memory profile mode"
    );
    assert_eq!(
        engine.decode("antigravity", 5)[0].text,
        "Antigravity",
        "Page hotword `Antigravity` must stay intact in in-memory profile mode"
    );

    // Ephemeral in-memory mode STILL learns in memory during the session...
    engine
        .add_user_zh_word("临时词条", "lin shi ci tiao")
        .expect("add ephemeral zh word");
    engine.add_user_en_word("ephemeralid");
    assert_eq!(engine.decode("lbuicitn", 5)[0].text, "临时词条");
    assert_eq!(engine.decode("ephemeralid", 5)[0].text, "ephemeralid");

    // ...but NEVER persists anything to disk!
    let work_bytes_before = std::fs::read(&work_json).unwrap();
    let game_bytes_before = std::fs::read(&game_json).unwrap();
    assert_eq!(
        engine.save_user_profile_if_persistent().unwrap(),
        None,
        "In-memory mode must never persist a file"
    );
    assert_eq!(engine.save_user_profile().unwrap(), std::path::PathBuf::new());
    assert_eq!(std::fs::read(&work_json).unwrap(), work_bytes_before);
    assert_eq!(std::fs::read(&game_json).unwrap(), game_bytes_before);

    // 5. Switch back to `work.json`: ephemeral words disappear, `work.json` is restored, context stays intact!
    engine
        .switch_user_profile(&work_json, true)
        .expect("switch back to work.json failed");
    assert_ne!(
        engine.decode("lbuicitn", 5)[0].text,
        "临时词条",
        "Ephemeral in-memory Chinese word must vanish after switching back to work.json"
    );
    assert_ne!(
        engine.decode("ephemeralid", 5)[0].text,
        "ephemeralid",
        "Ephemeral in-memory English word must vanish after switching back to work.json"
    );
    assert_ne!(engine.decode("moyrfubf", 5)[0].text, "墨渊副本");
    assert_ne!(engine.decode("bossrush", 5)[0].text, "bossrush");

    // Work profile words & preferences are cleanly restored
    assert_eq!(engine.decode("viyrhexb", 5)[0].text, "智源核心");
    assert_eq!(engine.decode("worktool", 5)[0].text, "worktool");
    assert_eq!(engine.decode("yg", 5)[0].text, "应该");
    // Context awareness is STILL intact after switching profiles!
    assert_eq!(engine.decode("fj", 5)[0].text, "饭");
    assert_eq!(engine.decode("neon", 5)[0].text, "neon");
    assert_eq!(engine.decode("vujxww", 5)[0].text, "朱佳伟");

    // Verify `work.json` on disk was NOT contaminated by ephemeral words
    let work_text = std::fs::read_to_string(&work_json).unwrap();
    assert!(!work_text.contains("临时词条"));
    assert!(!work_text.contains("ephemeralid"));

    // 6. Config JSON startup with `profile_path: null` or `""` starts directly in ephemeral in-memory mode
    let null_cfg: UserModelConfig = serde_json::from_str(
        r#"{"enabled":true,"profile_path":null,"half_life_hours":168.0,"uni_weight":1.6,"bi_weight":2.6,"tri_weight":3.6,"max_boost":7.5}"#,
    )
    .expect("null profile_path should deserialize cleanly");
    assert_eq!(null_cfg.effective_profile_path(), None);

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut mem_cfg = EngineConfig::from_file(&root.join("config").join("default_config.json"))
        .unwrap_or_default();
    mem_cfg.user_model.profile_path.clear();
    let mem_engine = ZimeEngine::from_config_in_root(mem_cfg, root)
        .expect("from_config_in_root with empty profile_path failed");
    assert!(mem_engine.is_in_memory_profile());
    assert_eq!(mem_engine.user_profile_mode(), UserProfileMode::InMemory);
    assert_eq!(mem_engine.save_user_profile_if_persistent().unwrap(), None);

    let _ = std::fs::remove_dir_all(&unique_dir);
}

#[test]
fn test_retrained_fine_grained_symbol_disambiguation_without_user_profile() {
    let mut engine = load_engine();
    engine.use_in_memory_profile(false).unwrap();

    // 1. `<NUM>;<NUM>` -> decimal point `.` at #1 (both literal digits & QWERTY top-row number keys)
    for (raw, expected) in [
        ("1;2", "1.2"),
        ("3;14", "3.14"),
        ("100;5", "100.5"),
        ("q;w", "1.2"),
        ("qpp;t", "100.5"),
    ] {
        let res = engine.decode(raw, 5);
        assert_eq!(
            res[0].text, expected,
            "`{}` should prioritize decimal `{}` without user profile, got {:?}",
            raw, expected, res
        );
    }

    // 2. `<NUM>;` -> percent `%` at #1 (standalone, decimal percent, and mid-sentence)
    for (raw, expected) in [
        ("50;", "50%"),
        ("qpp;", "100%"),
        ("3;14;", "3.14%"),
        ("zgvhle50;", "增长了50%"),
        ("50;deren", "50%的人"),
    ] {
        let res = engine.decode(raw, 5);
        assert_eq!(
            res[0].text, expected,
            "`{}` should prioritize `{}` without user profile, got {:?}",
            raw, expected, res
        );
    }

    // 3. Date-like 3-part `<NUM>;<NUM>;<NUM>` -> `-` (`2026-11-27`), and sentence-end year -> `。`
    assert_eq!(engine.decode("2026;11;27", 5)[0].text, "2026-11-27");
    assert_eq!(engine.decode("jbnmui2026;", 5)[0].text, "今年是2026。");

    // 4. `<ENG>;<ENG>` -> ASCII connectors (`-`, `.`, etc.), never collapsed Chinese bracket `【`
    let en_res = engine.decode("hello;world", 5);
    assert_eq!(en_res[0].text, "hello-world", "got {:?}", en_res);
    assert!(
        en_res.iter().take(3).any(|c| c.text == "hello.world"),
        "Expected `hello.world` in top-3, got {:?}",
        en_res
    );
    assert!(
        !en_res.iter().any(|c| c.text.contains('【')),
        "Collapsed `【` must never pollute `hello;world`, got {:?}",
        en_res
    );
}

#[test]
fn test_fresh_install_single_letter_without_shuangpin_and_sp_off_quanpin_jianpin() {
    // 1. Fresh install (`EngineConfig::empty()`, no shuangpin scheme) + zh lexicon:
    //    Single letters must still produce Chinese initial candidates (not empty / raw only).
    let mini_zh = "我\two\t50000\n你\tni\t40000\n是\tshi\t60000\n说\tshuo\t30000\n";
    let fresh_lex = zime_core::Lexicon::load_from_str(mini_zh, "");
    let fresh_engine = ZimeEngine::new(
        EngineConfig::empty(),
        fresh_lex,
        zime_core::TrigramLM::new(),
        None,
    );
    for key in ["w", "n", "s"] {
        let cands = fresh_engine.decode(key, 5);
        assert!(
            cands
                .iter()
                .any(|c| c.text.chars().all(|ch| ('\u{4E00}'..='\u{9FFF}').contains(&ch))),
            "Fresh install without shuangpin should produce Chinese chars for `{}`, got {:?}",
            key,
            cands
        );
    }

    // 2. Shuangpin disabled: Quanpin + trailing/mid-word initial abbreviation + user Jianpin
    let mut engine = load_engine();
    engine.use_in_memory_profile(false).unwrap();
    engine.set_channel_enabled(ChannelKind::Shuangpin, false);

    assert_eq!(engine.decode("duil", 5)[0].text, "对了");
    assert_eq!(engine.decode("nandshuo", 5)[0].text, "难道说");

    // Committing `神经` via Quanpin dynamically indexes `sj -> 神经` in `user_jianpin_map`
    let sj_cands = engine.decode("shenjing", 5);
    let shenjing = sj_cands
        .iter()
        .find(|c| c.text == "神经")
        .expect("expected `神经` for `shenjing`");
    for _ in 0..5 {
        engine.commit_candidate(shenjing);
    }
    let sj_res = engine.decode("sj", 10);
    assert!(
        sj_res.iter().any(|c| c.text == "神经"),
        "Expected `神经` in `sj` after committing it, got {:?}",
        sj_res
    );
    let nisj_res = engine.decode("nisj", 15);
    assert!(
        nisj_res.iter().any(|c| c.text == "你神经"),
        "Expected `你神经` in `nisj` after committing `神经`, got {:?}",
        nisj_res
    );
}

#[test]
fn test_anti_hijack_numbers_short_en_mixed_packs_and_polluted_context() {
    let mut engine = load_engine();
    engine.use_in_memory_profile(false).unwrap();

    // Load a synthetic pack simulating `zime_zh_en_mixed` + `zime_game_genre_common` short noise
    let noisy_pack = "\
L7\t1000
F7\t1000
R7\t1000
6G\t1000
新G\txin\t1000
GG\t1000
PK\t1000
";
    engine
        .load_dict_pack_str("test_noise", noisy_pack, Some(3.6))
        .unwrap();

    // 1. `pw` -> `配` beats 2-letter mapped number `02`
    assert_eq!(engine.decode("pw", 5)[0].text, "配");

    // 2. `buyg` -> `不应该` beats hard typo `不约` and mixed `不6G`
    assert_eq!(engine.decode("buyg", 5)[0].text, "不应该");

    // 3. Static mixed packs must not match number_map digits or lowercase license-plate noise
    let dalu = engine.decode("dalu", 5);
    assert_eq!(dalu[0].text, "大陆", "got {:?}", dalu);
    assert!(!dalu.iter().any(|c| c.text.contains("L7")));

    let furu = engine.decode("furu", 5);
    assert!(!furu.iter().any(|c| c.text.contains("F7") || c.text.contains("R7")));

    let wjgg = engine.decode("wjgg", 5);
    assert_eq!(wjgg[0].text, "玩梗", "got {:?}", wjgg);

    let uhpk = engine.decode("uhpk", 5);
    assert_eq!(uhpk[0].text, "上屏", "got {:?}", uhpk);

    let yicixing = engine.decode("yicixing", 5);
    assert_eq!(yicixing[0].text, "一次性", "got {:?}", yicixing);
    assert!(!yicixing.iter().any(|c| c.text.contains("新G")));

    // 4. `zsgs` / `zonggong` -> `总共` beats `总工`
    assert_eq!(engine.decode("zsgs", 5)[0].text, "总共");
    assert_eq!(engine.decode("zonggong", 5)[0].text, "总共");

    // 5. `ne` with polluted `，3` page context still outputs `呢` #1
    let ctx_ne = ContextHint {
        page_text: "结果是，3个问题，3次测试，300元".to_string(),
        left_context: "但是".to_string(),
        ..Default::default()
    };
    let ne_res = engine.decode_with_context("ne", 5, &ctx_ne);
    assert_eq!(ne_res[0].text, "呢", "got {:?}", ne_res);
}

#[test]
fn test_context_single_oov_persistence_slow_vocab_decay_and_repeated_jianpin() {
    let mut engine = load_engine();
    engine.use_in_memory_profile(false).unwrap();
    let t0: u64 = 1_760_000_000;

    // 1. Single-occurrence OOV term `焚诀` in page_text must surface #1 for both SP and QP
    let ctx_fj = ContextHint {
        page_text: "萧炎修炼了焚诀这部功法，非常厉害。".to_string(),
        ..Default::default()
    };
    assert_eq!(engine.decode_with_context("ffjt", 5, &ctx_fj)[0].text, "焚诀");
    assert_eq!(engine.decode_with_context("fenjue", 5, &ctx_fj)[0].text, "焚诀");

    // 2. Context OOV phrase `未审先知`: once committed from context, persists without context
    let ctx_wsxz = ContextHint {
        page_text: "系统实现了未审先知功能，未审先知很强大。".to_string(),
        ..Default::default()
    };
    let c_wsxz = engine.decode_with_context("wwufxmvi", 5, &ctx_wsxz);
    assert_eq!(c_wsxz[0].text, "未审先知");
    engine.commit_candidate_at(&c_wsxz[0], t0);
    let after_no_ctx = engine.decode_at("wwufxmvi", 5, t0 + 60);
    assert_eq!(
        after_no_ctx[0].text, "未审先知",
        "Context-committed OOV phrase should persist without context, got {:?}",
        after_no_ctx
    );

    // 3. Slow decay & re-commit reinforcement for custom user words (`徐支`)
    engine
        .add_user_zh_word_at("徐支", "xu zhi", t0)
        .unwrap();
    let r_day2 = engine.decode_at("xuvi", 5, t0 + 2 * 86_400);
    assert_eq!(r_day2[0].text, "徐支", "Custom word decayed too fast after 2 days: {:?}", r_day2);
    engine.commit_candidate_at(&r_day2[0], t0 + 2 * 86_400);
    let r_day10 = engine.decode_at("xuvi", 5, t0 + 10 * 86_400);
    assert_eq!(
        r_day10[0].text, "徐支",
        "Reinforced custom word should remain #1 after 8 more days: {:?}",
        r_day10
    );

    // 4. Repeated-char phrase `好好好` auto-learned on commit so `hhh` surfaces it without context
    let c_hhh = engine.decode_at("hchchc", 5, t0 + 100);
    let haohaohao = c_hhh
        .iter()
        .find(|c| c.text == "好好好")
        .expect("expected `好好好` for `hchchc`");
    for i in 0..3u64 {
        engine.commit_candidate_at(haohaohao, t0 + 100 + i * 5);
    }
    let hhh_res = engine.decode_at("hhh", 5, t0 + 200);
    assert!(
        hhh_res.iter().any(|c| c.text == "好好好"),
        "Expected `好好好` in top-5 for `hhh` after committing it, got {:?}",
        hhh_res
    );

    // 5. Sub-word unigram anti-inflation: heavily committing `一次`/`密码`/`的事` must NOT
    //    prevent first-time `一次性`/`密码框`/`选的是` from ranking #1
    for code in ["yici", "mima", "deui"] {
        let c = engine.decode_at(code, 3, t0 + 300);
        for i in 0..10u64 {
            engine.commit_candidate_at(&c[0], t0 + 300 + i * 2);
        }
    }
    assert_eq!(engine.decode_at("yicixk", 5, t0 + 400)[0].text, "一次性");
    assert_eq!(engine.decode_at("mimakl", 5, t0 + 400)[0].text, "密码框");
    assert_eq!(engine.decode_at("xrdeui", 5, t0 + 400)[0].text, "选的是");
}

#[test]
fn test_long_sentence_decode_completes_cleanly() {
    let engine = load_engine();
    let long_sp = "womfjbtmxkqugsksmfhvuyixxvggeuuqkdj".repeat(4); // 140 chars
    let res = engine.decode(&long_sp, 3);
    assert!(!res.is_empty());
    assert_eq!(res[0].consumed_len, long_sp.len());
}

#[test]
fn test_frequent_compound_prefix_autocomplete() {
    let mut engine = load_engine();
    let t0 = 1_750_000_000u64;

    let make_seg = |raw: &str, text: &str, ch: ChannelKind| zime_core::decoder::SegmentDetail {
        raw: raw.to_string(),
        raw_parts: Vec::new(),
        text: text.to_string(),
        display_text: None,
        channel: ch,
        syl_ids: Vec::new(),
        lm_score: 0.0,
        char_lm_score: 0.0,
        lex_score: 0.0,
        channel_score: 0.0,
        switch_score: 0.0,
        typo_score: 0.0,
        user_score: 0.0,
        ctx_score: 0.0,
        pack_score: 0.0,
        is_typo: false,
    };

    // 1. User types `zime4windows` (`zime` + `4` + `windows`) and `zime-core` (`zime` + `-` + `core`) a few times
    let z4w_segs = vec![
        make_seg("zime", "zime", ChannelKind::Raw),
        make_seg("r", "4", ChannelKind::Number),
        make_seg("windows", "windows", ChannelKind::English),
    ];
    let zcore_segs = vec![
        make_seg("zime", "zime", ChannelKind::Raw),
        make_seg("-", "-", ChannelKind::Symbol),
        make_seg("core", "core", ChannelKind::English),
    ];
    for i in 0..3u64 {
        engine.commit_segments_at(&z4w_segs, t0 + i * 10);
    }
    for i in 0..2u64 {
        engine.commit_segments_at(&zcore_segs, t0 + 50 + i * 10);
    }

    // Typing `zime` must directly surface BOTH `zime4windows` and `zime-core` on Page 1 (Top-5)!
    let r_zime = engine.decode_at("zime", 5, t0 + 100);
    assert!(
        r_zime.iter().any(|c| c.text == "zime4windows"),
        "Expected `zime4windows` in top-5 for `zime`, got {:?}",
        r_zime
    );
    assert!(
        r_zime.iter().any(|c| c.text == "zime-core"),
        "Expected `zime-core` in top-5 for `zime`, got {:?}",
        r_zime
    );

    // ZIME letter-mapped digit prefix `zimer` (`r` -> `4`) surfaces `zime4windows`!
    let r_zimer = engine.decode_at("zimer", 5, t0 + 100);
    assert!(
        r_zimer.iter().take(3).any(|c| c.text == "zime4windows"),
        "Expected `zime4windows` in top-3 for `zimer`, got {:?}",
        r_zimer
    );

    // Connector-stripped prefix `zimec` surfaces `zime-core`!
    let r_zimec = engine.decode_at("zimec", 5, t0 + 100);
    assert!(
        r_zimec.iter().take(3).any(|c| c.text == "zime-core"),
        "Expected `zime-core` in top-3 for `zimec`, got {:?}",
        r_zimec
    );

    // Mid-sentence `dakdzime` surfaces `打开zime4windows`!
    let r_mid = engine.decode_at("dakdzime", 5, t0 + 100);
    assert!(
        r_mid.iter().any(|c| c.text == "打开zime4windows"),
        "Expected `打开zime4windows` in top-5 for `dakdzime`, got {:?}",
        r_mid
    );

    // Selecting `zime4windows` on `zime` reinforces code_pref and ranks it #1!
    let chosen = r_zime
        .into_iter()
        .find(|c| c.text == "zime4windows")
        .unwrap();
    engine.commit_candidate_at(&chosen, t0 + 120);
    let r_zime_after = engine.decode_at("zime", 5, t0 + 130);
    assert_eq!(
        r_zime_after[0].text, "zime4windows",
        "After selecting `zime4windows` on `zime`, it should rank #1, got {:?}",
        r_zime_after
    );

    // 2. Retroactive compatibility: an existing `user_profile.json` that only has `trigrams`
    //    (`zime\t4\twindows`, `zime\t-\tcore`) without `en_words` still surfaces them on `zime`!
    let mut legacy_engine = load_engine();
    legacy_engine.user_profile_mut().trigrams.insert(
        "zime\t4\twindows".to_string(),
        zime_core::user_model::DecayedCount {
            weight: 3.0,
            commits: 3,
            last_ts: t0,
        },
    );
    legacy_engine.user_profile_mut().trigrams.insert(
        "zime\t-\tcore".to_string(),
        zime_core::user_model::DecayedCount {
            weight: 2.0,
            commits: 2,
            last_ts: t0,
        },
    );
    let r_legacy = legacy_engine.decode_at("zime", 5, t0 + 60);
    assert!(
        r_legacy.iter().any(|c| c.text == "zime4windows"),
        "Legacy trigrams should retroactively autocomplete `zime4windows`, got {:?}",
        r_legacy
    );
    assert!(
        r_legacy.iter().any(|c| c.text == "zime-core"),
        "Legacy trigrams should retroactively autocomplete `zime-core`, got {:?}",
        r_legacy
    );

    // 3. Normal Chinese words must NOT be hijacked even if the user has matching custom terms
    engine.add_user_en_word_at("ziji4test", t0 + 140);
    let r_ziji = engine.decode_at("ziji", 5, t0 + 150);
    assert_eq!(
        r_ziji[0].text, "自己",
        "Normal Chinese word `自己` must remain #1 despite `ziji4test`, got {:?}",
        r_ziji
    );
}

#[test]
fn test_context_eos_symmetry_rare_char_oov_subword_pack_jianpin_and_raw_en_learning() {
    let mut engine = load_engine();

    // 1. Left-context EOS symmetry: `神经` + `ba` should rank `吧` #1, matching `神经吧`
    let r_ba_ctx = engine.decode_with_context(
        "ba",
        5,
        &ContextHint {
            left_context: "神经".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(
        r_ba_ctx[0].text, "吧",
        "`神经` + `ba` must prefer `吧` over `把`, got {:?}",
        r_ba_ctx
    );

    // 2. 3-char clause EOS: `vciuld` -> `找出来` beats `照出来`
    let r_find = engine.decode("vciuld", 5);
    assert_eq!(
        r_find[0].text, "找出来",
        "`vciuld` should rank `找出来` #1, got {:?}",
        r_find
    );

    // 3. Polluted hotword/page text `vl了之后` must NOT hijack `vllevihz` -> `装了之后`
    let r_polluted = engine.decode_with_context(
        "vllevihz",
        5,
        &ContextHint {
            page_text: "vl了之后会排在第一位".to_string(),
            page_hotwords: vec!["vl".to_string(), "vl了之后".to_string()],
            ..Default::default()
        },
    );
    assert_eq!(
        r_polluted[0].text, "装了之后",
        "Polluted 2-letter lowercase hotword `vl`/`vl了之后` must not hijack `装了之后`, got {:?}",
        r_polluted
    );

    // 4. OOV subword/prefix extraction from page & left_context: `基米斗` -> `jimi` produces `基米`
    let r_jimi_page = engine.decode_with_context(
        "jimi",
        5,
        &ContextHint {
            page_text: "他说了一句基米斗然后走了".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(
        r_jimi_page[0].text, "基米",
        "OOV subword `基米` from page `基米斗` should rank #1, got {:?}",
        r_jimi_page
    );
    let r_jimi_left = engine.decode_with_context(
        "jimi",
        5,
        &ContextHint {
            left_context: "开源基米斗".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(
        r_jimi_left[0].text, "基米",
        "OOV subword `基米` from left_context `基米斗` should rank #1, got {:?}",
        r_jimi_left
    );

    // 5. Rare single char in context & repeated selection: `嘶` surfaces on page 1 of `si`
    let r_si_ctx = engine.decode_with_context(
        "si",
        9,
        &ContextHint {
            page_text: "上下文中即使有嘶这个字".to_string(),
            ..Default::default()
        },
    );
    assert!(
        r_si_ctx.iter().take(7).any(|c| c.text == "嘶"),
        "Rare char `嘶` present in context should appear on page 1 of `si`, got {:?}",
        r_si_ctx
    );

    // Even WITHOUT context, committing `si` -> `嘶` a few times lifts `嘶` to #1
    let mut sess = CompositionSession::new(7);
    sess.start_mixed("si", &engine).unwrap();
    let si_cand = sess
        .all_candidates()
        .iter()
        .find(|c| c.text == "嘶")
        .cloned()
        .expect("`嘶` must exist in `si` candidates");
    for _ in 0..3 {
        engine.commit_candidate(&si_cand);
    }
    sess.start_mixed("si", &engine).unwrap();
    assert!(
        sess.all_candidates().iter().take(4).any(|c| c.text == "嘶"),
        "After 3 selections of `嘶` on `si`, `嘶` must reach top 4 on page 1, got {:?}",
        &sess.all_candidates()[..5]
    );
    for _ in 0..2 {
        engine.commit_candidate(&si_cand);
    }
    sess.start_mixed("si", &engine).unwrap();
    assert_eq!(
        sess.all_candidates()[0].text,
        "嘶",
        "After 5 selections of `嘶` on `si`, `嘶` must rank #1, got {:?}",
        &sess.all_candidates()[..5]
    );

    // 6. Dict-pack OOV word (`光遇`) + repeated `glyu` commits surfaces on `gy`
    engine
        .load_dict_pack_str("test_sky", "光遇\tguang yu\n", Some(3.6))
        .expect("add test_sky pack");
    let glyu_cands = engine.decode("glyu", 5);
    assert_eq!(glyu_cands[0].text, "光遇");
    for _ in 0..3 {
        engine.commit_candidate(&glyu_cands[0]);
    }
    sess.start_mixed("gy", &engine).unwrap();
    assert!(
        sess.all_candidates().iter().take(7).any(|c| c.text == "光遇"),
        "After installing Sky pack and typing `glyu`, `gy` must show `光遇` on page 1, got {:?}",
        &sess.all_candidates()[..7.min(sess.all_candidates().len())]
    );

    // 7. Enter raw-English auto-learning: committing raw English `mytool` surfaces it directly next time
    engine.commit_raw_english_with_left_context("mytool", "");
    let r_en = engine.decode("mytool", 5);
    assert_eq!(
        r_en[0].text, "mytool",
        "Enter-committed raw English `mytool` should rank #1 on next input, got {:?}",
        r_en
    );
}

#[test]
fn test_unified_token_architecture_pure_touchscreen_all_error_modes() {
    let mut engine = load_engine();
    let layout = engine.layout().clone();
    let touch_seq = |s: &str| -> Vec<InputToken> {
        s.chars()
            .map(|ch| {
                let (x, y) = layout
                    .key_pos(ch)
                    .unwrap_or_else(|| panic!("key '{}' missing in layout", ch));
                InputToken::point(x, y)
            })
            .collect()
    };

    // 1. Pure touchscreen adjacent-key substitution (dead-center wrong neighbor key: `hihc` -> `你好`,
    //    where `h` is right above `n` on QWERTY and `hi` is not a valid Shuangpin syllable)
    let r_touch_sub = engine.decode_tokens(&touch_seq("hihc"), 5);
    assert_eq!(
        r_touch_sub[0].text, "你好",
        "Pure touchscreen dead-center neighbor typo `hihc` must recover `你好`, got {:?}",
        r_touch_sub
    );

    // 2. Pure touchscreen transposition: intra-syllable (`inhc`) & cross-syllable (`nhic`)
    let r_touch_tr_intra = engine.decode_tokens(&touch_seq("inhc"), 5);
    assert_eq!(
        r_touch_tr_intra[0].text, "你好",
        "Pure touchscreen intra-syllable swap `inhc` must recover `你好`, got {:?}",
        r_touch_tr_intra
    );
    let r_touch_tr_cross = engine.decode_tokens(&touch_seq("nhic"), 5);
    assert_eq!(
        r_touch_tr_cross[0].text, "你好",
        "Pure touchscreen cross-syllable swap `nhic` must recover `你好`, got {:?}",
        r_touch_tr_cross
    );

    // 3. Pure touchscreen double-tap / extra-key collapse (Shuangpin `nnihc` & `nihcc`, Quanpin `nihaoo`, English `helllo`)
    let r_touch_sp_dt1 = engine.decode_tokens(&touch_seq("nnihc"), 5);
    assert_eq!(
        r_touch_sp_dt1[0].text, "你好",
        "Pure touchscreen Shuangpin double-tap `nnihc` must recover `你好`, got {:?}",
        r_touch_sp_dt1
    );
    let r_touch_sp_dt2 = engine.decode_tokens(&touch_seq("nihcc"), 5);
    assert_eq!(
        r_touch_sp_dt2[0].text, "你好",
        "Pure touchscreen Shuangpin double-tap `nihcc` must recover `你好`, got {:?}",
        r_touch_sp_dt2
    );
    let r_touch_qp_dt = engine.decode_tokens(&touch_seq("nihaoo"), 5);
    assert_eq!(
        r_touch_qp_dt[0].text, "你好",
        "Pure touchscreen Quanpin double-tap `nihaoo` must recover `你好`, got {:?}",
        r_touch_qp_dt
    );
    let r_touch_en_dt = engine.decode_tokens(&touch_seq("helllo"), 5);
    assert!(
        r_touch_en_dt.iter().any(|c| c.text.eq_ignore_ascii_case("hello")),
        "Pure touchscreen English double-tap `helllo` must recover `hello`, got {:?}",
        r_touch_en_dt
    );

    // 4. Pure touchscreen missing-key recovery (Quanpin `zhngguo` -> `中国`, English `pyton` -> `python`)
    let r_touch_qp_miss = engine.decode_tokens(&touch_seq("zhngguo"), 5);
    assert_eq!(
        r_touch_qp_miss[0].text, "中国",
        "Pure touchscreen Quanpin missing-key `zhngguo` must recover `中国`, got {:?}",
        r_touch_qp_miss
    );
    let r_touch_en_miss = engine.decode_tokens(&touch_seq("pyton"), 5);
    assert!(
        r_touch_en_miss
            .iter()
            .any(|c| c.text.eq_ignore_ascii_case("python")),
        "Pure touchscreen English missing-key `pyton` must recover `python`, got {:?}",
        r_touch_en_miss
    );

    // 5. Pure touchscreen fuzzy pinyin (`fuzzy_enabled = true`: `zhidao` typed as `zidao` in Quanpin)
    engine.config_mut().typo.fuzzy_enabled = true;
    engine.config_mut().channels.shuangpin.enabled = false;
    let r_touch_fuzzy = engine.decode_tokens(&touch_seq("zidao"), 5);
    assert!(
        r_touch_fuzzy.iter().any(|c| c.text == "知道"),
        "Pure touchscreen fuzzy pinyin `zidao` must surface `知道`, got {:?}",
        r_touch_fuzzy
    );

    // 6. Pure touchscreen Jianpin includes DictPack entries (previously missing from soft branch!)
    engine.config_mut().channels.shuangpin.enabled = true;
    engine
        .load_dict_pack_str("touch_sky", "光遇\tguang yu\n", Some(3.6))
        .expect("load touch_sky");
    let r_touch_jp = engine.decode_tokens(&touch_seq("gy"), 16);
    assert!(
        r_touch_jp.iter().any(|c| c.text == "光遇"),
        "Pure touchscreen Jianpin `gy` must surface DictPack word `光遇`, got {:?}",
        r_touch_jp
    );

    // 7. Layout-driven neighbor substitution (ZERO hardcoded QWERTY table):
    //    Swap `'w'` and `'b'` in a custom layout so `'w'` sits directly beside `'n'`.
    //    On standard QWERTY, `'w'` is far from `'n'`, so `wihc` cannot substitute `w`->`n`.
    //    On the custom layout, BOTH physical keys (`wihc`) and pure touchpoints (`wihc`) recover `你好`!
    let mut custom_layout = layout.clone();
    let (w_pos, b_pos) = (
        custom_layout.key_pos('w').unwrap(),
        custom_layout.key_pos('b').unwrap(),
    );
    for k in &mut custom_layout.keys {
        if k.key == 'w' {
            k.x = b_pos.0;
            k.y = b_pos.1;
        } else if k.key == 'b' {
            k.x = w_pos.0;
            k.y = w_pos.1;
        }
    }
    engine.set_layout(custom_layout.clone());
    let custom_touch_seq = |s: &str| -> Vec<InputToken> {
        s.chars()
            .map(|ch| {
                let (x, y) = custom_layout.key_pos(ch).unwrap();
                InputToken::point(x, y)
            })
            .collect()
    };
    let r_custom_phys = engine.decode("wihc", 5);
    assert_eq!(
        r_custom_phys[0].text, "你好",
        "Custom layout physical `wihc` (with `w` next to `n`) must recover `你好`, got {:?}",
        r_custom_phys
    );
    let r_custom_touch = engine.decode_tokens(&custom_touch_seq("wihc"), 5);
    assert_eq!(
        r_custom_touch[0].text, "你好",
        "Custom layout touchscreen `wihc` (with `w` next to `n`) must recover `你好`, got {:?}",
        r_custom_touch
    );
}

#[test]
fn test_v010_quanpin_leading_abbr_separator_display_t9_emoji_and_context_demote() {
    let mut engine = load_engine();

    // 1. Standalone `quxm` ranks `曲线` #1 (neutral EOS fix)
    let r_quxm = engine.decode("quxm", 5);
    assert_eq!(
        r_quxm[0].text, "曲线",
        "Expected `曲线` #1 for `quxm`, got {:?}",
        r_quxm
    );

    // 2. Context pure-English demotion: page containing `ihdi` / `quxm` puts Chinese #1, English #2
    engine.set_page_context("debug ihdi quxm test", &[]);
    let r_ihdi_ctx = engine.decode("ihdi", 5);
    assert_eq!(r_ihdi_ctx[0].text, "场地", "Chinese word must stay #1, got {:?}", r_ihdi_ctx);
    assert_eq!(
        r_ihdi_ctx[1].text, "ihdi",
        "Pure-English context match should appear at #2, got {:?}",
        r_ihdi_ctx
    );
    engine.clear_context();

    // 3. Display text != commit text (explicit 4th column AND automatic mispronunciation annotation)
    let _ = engine
        .load_dict_pack_str(
            "test_cuoyin",
            "一模一样\tyi mo yi yang\t902\t一模（mú）一样\n",
            Some(3.6),
        )
        .expect("load cuoyin pack");
    let r_ymyy = engine.decode("yimoyiyh", 5);
    assert_eq!(r_ymyy[0].text, "一模一样", "Commit text must stay clean, got {:?}", r_ymyy);
    assert_eq!(
        r_ymyy[0].display_str(),
        "一模（mú）一样",
        "Display text must show explicit pronunciation hint, got {:?}",
        r_ymyy[0]
    );
    // Also verify automatic annotation without 4th column
    let _ = engine
        .load_dict_pack_str("test_cuoyin", "一模一样\tyi mo yi yang\t902\n", Some(3.6))
        .expect("reload cuoyin pack");
    let r_ymyy_auto = engine.decode("yimoyiyh", 5);
    assert_eq!(r_ymyy_auto[0].text, "一模一样");
    assert_eq!(
        r_ymyy_auto[0].display_str(),
        "一模（mu）一样",
        "Auto mispronunciation annotation should highlight `模（mu）`, got {:?}",
        r_ymyy_auto[0]
    );
    engine.remove_dict_pack("test_cuoyin");

    // 4. Post-ranking Emoji injection immediately after matched Chinese word/char (`蛋` -> `🥚`)
    engine.load_emoji_dict_str("蛋\t🥚\n鸡蛋\t🥚\n笑\t😄 😂\n");
    let r_dan = engine.decode_ime_candidates("dj", 5, 25);
    let dan_idx = r_dan
        .iter()
        .position(|c| c.text == "蛋")
        .expect("Expected `蛋` in candidates for `dj`");
    assert_eq!(
        r_dan.get(dan_idx + 1).map(|c| c.text.as_str()),
        Some("🥚"),
        "Expected `🥚` immediately after `蛋` at index {}, got {:?}",
        dan_idx + 1,
        r_dan
    );

    // 5. Pure Quanpin mode: leading single-initial abbreviation (`mxian` -> `明显`)
    //    AND syllable separator `` ` `` (`xi`\`an` -> `西安` instead of `先`)
    engine.config_mut().channels.shuangpin.enabled = false;
    let r_mxian = engine.decode("mxian", 5);
    assert!(
        r_mxian.iter().take(3).any(|c| c.text == "明显"),
        "Expected `明显` in Top-3 for `mxian` in pure Quanpin mode, got {:?}",
        r_mxian
    );
    let r_xian_sep = engine.decode("xi`an", 5);
    assert_eq!(
        r_xian_sep[0].text, "西安",
        "Syllable separator `` xi`an `` must decode to `西安`, got {:?}",
        r_xian_sep
    );
    // Trailing separator must not break decoding
    let r_trail_sep = engine.decode("ni`hao`", 5);
    assert_eq!(
        r_trail_sep[0].text, "你好",
        "Trailing separator `` ni`hao` `` must decode to `你好`, got {:?}",
        r_trail_sep
    );

    // 6. Configurable 9-key (T9) via `spatial.key_groups` without changing core code
    let t9_groups: std::collections::HashMap<char, Vec<char>> = [
        ('2', vec!['a', 'b', 'c']),
        ('3', vec!['d', 'e', 'f']),
        ('4', vec!['g', 'h', 'i']),
        ('5', vec!['j', 'k', 'l']),
        ('6', vec!['m', 'n', 'o']),
        ('7', vec!['p', 'q', 'r', 's']),
        ('8', vec!['t', 'u', 'v']),
        ('9', vec!['w', 'x', 'y', 'z']),
    ]
    .into_iter()
    .collect();
    engine.config_mut().spatial.key_groups = t9_groups;
    // `64426` -> `n(6) i(4) h(4) a(2) o(6)` -> `你好`!
    let r_t9 = engine.decode("64426", 5);
    assert_eq!(
        r_t9[0].text, "你好",
        "T9 9-key `64426` should decode to `你好` in Quanpin mode, got {:?}",
        r_t9
    );
}

#[test]
fn test_quanpin_mixed_jianpin_initials_and_auto_segmented_preedit() {
    let mut engine = load_engine();
    engine.clear_context();
    let _ = engine.use_in_memory_profile(false);

    // 1. Auto-inserted syllable separators in Shuangpin + mixed English/Symbol mode
    let mut sess = CompositionSession::new(7);
    sess.start_mixed("nihc;nizdzoufme;", &engine).unwrap();
    assert_eq!(sess.formatted_preedit('\'', Some('`')), "ni'hc;ni'zd'zo'uf'me;");

    sess.start_mixed("nihcnnizdzoufmem", &engine).unwrap();
    assert_eq!(
        sess.formatted_preedit('\'', Some('`')),
        "ni'hc'n'ni'zd'zo'uf'me'm"
    );

    sess.start_mixed("woxihrrust", &engine).unwrap();
    assert_eq!(sess.formatted_preedit('\'', Some('`')), "wo'xi'hr'rust");

    // 2. Pure Quanpin+Jianpin mode (Shuangpin disabled):
    //    - Non-trailing single-initial Jianpin + Quanpin (`wzazd` -> `我咋知道`, `wqule` -> `我去了`)
    //    - Auto-inserted preedit segmentation (`fushu` -> `fu'shu`, `wzazd` -> `w'za'z'd`, `` xi`an `` -> `xi'an`)
    //    - Phonotactic safety: `zhao`/`ban`/`fushu` must NOT be corrupted by single-initial splitting
    engine.config_mut().channels.shuangpin.enabled = false;

    sess.start_mixed("wzazd", &engine).unwrap();
    assert_eq!(
        sess.all_candidates()[0].text,
        "我咋知道",
        "Expected `我咋知道` #1 for `wzazd` in Quanpin mode, got {:?}",
        sess.all_candidates().iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
    );
    assert_eq!(sess.formatted_preedit('\'', Some('`')), "w'za'z'd");

    sess.start_mixed("wqule", &engine).unwrap();
    assert_eq!(
        sess.all_candidates()[0].text,
        "我去了",
        "Expected `我去了` #1 for `wqule` in Quanpin mode"
    );

    sess.start_mixed("fushu", &engine).unwrap();
    assert_eq!(sess.formatted_preedit('\'', Some('`')), "fu'shu");

    sess.start_mixed("xi`an", &engine).unwrap();
    assert_eq!(sess.all_candidates()[0].text, "西安");
    assert_eq!(sess.formatted_preedit('\'', Some('`')), "xi'an");

    sess.start_mixed("xi`", &engine).unwrap();
    assert_eq!(sess.formatted_preedit('\'', Some('`')), "xi'");

    // 3. Left-context EOS smoothing for 2-char content words (`fushu` after `我`/`你`):
    //    `复述` should not be pushed behind rare `负鼠` by unshrunk formal-corpus char EOS!
    engine.set_left_context("你");
    let fushu_ctx = engine.decode("fushu", 10);
    let pos_fushu_verb = fushu_ctx.iter().position(|c| c.text == "复述");
    let pos_fushu_rat = fushu_ctx.iter().position(|c| c.text == "负鼠");
    if let (Some(pv), Some(pr)) = (pos_fushu_verb, pos_fushu_rat) {
        assert!(
            pv < pr,
            "Expected `复述` (#{}) ahead of `负鼠` (#{}) with left_context, got {:?}",
            pv + 1,
            pr + 1,
            fushu_ctx.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_context_jianpin_sp_off_left_en_overlay_and_t9_key1_perf() {
    let mut engine = load_engine();

    // 1. Shuangpin OFF + `文件传输助手` in page context -> `wjcszs` must decode `文件传输助手` #1
    engine.config_mut().channels.shuangpin.enabled = false;
    engine.set_page_context("微信聊天列表：文件传输助手", &[]);
    let r_page = engine.decode("wjcszs", 5);
    assert_eq!(
        r_page[0].text, "文件传输助手",
        "Shuangpin OFF + page context `文件传输助手` must rank #1 for `wjcszs`, got {:?}",
        r_page.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // Also works when `文件传输助手` appears ONLY in `left_context` (no page context)
    engine.set_page_context("", &[]);
    engine.set_left_context("我刚刚发给了文件传输助手，再次打开");
    let r_left = engine.decode("wjcszs", 5);
    assert_eq!(
        r_left[0].text, "文件传输助手",
        "Shuangpin OFF + left_context `文件传输助手` must rank #1 for `wjcszs`, got {:?}",
        r_left.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 2. English words in `left_context` (e.g. Microsoft Word TSF surrounding text without page UIA)
    //    must trigger `needs_left_context_overlay` and boost exact English surface variants.
    engine.set_page_context("", &[]);
    engine.set_left_context("In this paper we evaluate QwenOmni and TensorRT ");
    let r_en = engine.decode("tensorrt", 5);
    assert!(
        r_en.iter().take(2).any(|c| c.text == "TensorRT"),
        "English word `TensorRT` in left_context must appear in top-2 for `tensorrt`, got {:?}",
        r_en.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 3. T9 9-key layout: key '1' maps to ';' + '1', and long T9 sequences decode fast (<200ms).
    let mut t9_groups = std::collections::HashMap::new();
    t9_groups.insert('1', vec![';']);
    t9_groups.insert('2', vec!['a', 'b', 'c']);
    t9_groups.insert('3', vec!['d', 'e', 'f']);
    t9_groups.insert('4', vec!['g', 'h', 'i']);
    t9_groups.insert('5', vec!['j', 'k', 'l']);
    t9_groups.insert('6', vec!['m', 'n', 'o']);
    t9_groups.insert('7', vec!['p', 'q', 'r', 's']);
    t9_groups.insert('8', vec!['t', 'u', 'v']);
    t9_groups.insert('9', vec!['w', 'x', 'y', 'z']);
    engine.config_mut().spatial.key_groups = t9_groups;
    engine.set_left_context("");

    let r_one = engine.decode("1", 10);
    assert!(
        r_one.iter().any(|c| c.text == "，") && r_one.iter().any(|c| c.text == "1"),
        "T9 key `1` must emit both punctuation (`，`) and literal `1`, got {:?}",
        r_one.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    let t0 = std::time::Instant::now();
    let r_t9 = engine.decode("64426966361", 5);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        !r_t9.is_empty(),
        "T9 sequence `64426966361` should produce candidates"
    );
    assert!(
        elapsed_ms < 200,
        "T9 11-key decode should be fast (<200ms), took {}ms",
        elapsed_ms
    );
}
