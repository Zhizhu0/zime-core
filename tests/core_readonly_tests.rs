use std::path::Path;
use std::sync::Arc;
use zime_core::{
    to_traditional, to_traditional_char, ByteBuffer, ChannelKind, CompositionSession,
    ContextConfig, ContextHint, ContextIndex, DecodeResources, EngineConfig, Lexicon, MmapLexicon,
    SelectOutcome, TrigramLM, UserLexiconView, UserProfile, ZimeEngine,
};

fn load_readonly_engine() -> ZimeEngine {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cfg_str = std::fs::read_to_string(root.join("config").join("default_config.json"))
        .expect("default_config.json missing");
    let cfg: EngineConfig = serde_json::from_str(&cfg_str).expect("invalid default_config.json");

    let zlex_path = root.join("data").join("lexicon.zlex");
    let en = std::fs::read_to_string(root.join("data").join("en_words.tsv")).unwrap_or_default();
    let lexicon = if zlex_path.exists() {
        let bytes = std::fs::read(&zlex_path).expect("failed to read lexicon.zlex");
        let mlex = MmapLexicon::from_bytes(ByteBuffer::from_vec(bytes), None)
            .expect("failed to parse lexicon.zlex");
        Lexicon::from_mmap(Arc::new(mlex), &[(&en, false)], 10)
    } else {
        let zh = std::fs::read_to_string(root.join("data").join("rime_ice_zh.tsv"))
            .expect("missing rime_ice_zh.tsv");
        Lexicon::from_dict_strs(&[(&zh, false)], &[(&en, false)], 10)
    };

    let lm_bytes = std::fs::read(root.join("data").join("zh_trigram.bin"))
        .expect("missing zh_trigram.bin");
    let lm = TrigramLM::from_bytes(ByteBuffer::from_vec(lm_bytes)).expect("invalid zh_trigram.bin");

    let char_lm_path = root.join("data").join("zh_char_trigram.bin");
    let char_lm = if char_lm_path.exists() {
        let bytes = std::fs::read(&char_lm_path).expect("failed to read zh_char_trigram.bin");
        Some(TrigramLM::from_bytes(ByteBuffer::from_vec(bytes)).expect("invalid char lm"))
    } else {
        None
    };

    ZimeEngine::new(cfg, lexicon, lm, char_lm)
}

#[test]
fn test_readonly_engine_decode_and_with_config_clone_sharing() {
    let engine = load_readonly_engine();
    let res = DecodeResources::default();

    assert_eq!(engine.decode("qwer", 5, &res)[0].text, "1234");
    assert_eq!(engine.decode("nihc", 5, &res)[0].text, "你好");
    assert_eq!(
        engine.decode("nihc;nizdzoufme;", 5, &res)[0].text,
        "你好，你在做什么？"
    );

    // O(1) immutable config fork sharing the exact same Arc<Lexicon> & Arc<TrigramLM>
    let mut cfg2 = engine.config().clone();
    cfg2.channels.shuangpin.enabled = false;
    let engine_no_sp = engine.with_config(cfg2);
    let xian_sp = engine.decode("xian", 3, &res);
    let xian_qp = engine_no_sp.decode("xian", 3, &res);
    assert_eq!(xian_sp[0].segments[0].channel, ChannelKind::Shuangpin);
    assert_eq!(xian_qp[0].segments[0].channel, ChannelKind::Quanpin);
}

#[test]
fn test_readonly_user_lexicon_view_and_incremental_context_index() {
    let engine = load_readonly_engine();

    // 1. UserLexiconView is built externally by runtime and injected read-only
    let mut profile = UserProfile::default();
    profile.add_or_boost_zh_word("霓虹星图", "ni hong xing tu", 2000.0, 10_000);
    let user_view = UserLexiconView::build(profile, engine.lexicon());
    let res_user = DecodeResources {
        user: Some(&user_view),
        now_ts: 10_005,
        ..DecodeResources::default()
    };
    let cands = engine.decode("nihsxktu", 5, &res_user);
    assert_eq!(
        cands[0].text, "霓虹星图",
        "External UserLexiconView should inject custom word into decode, got {:?}",
        cands
    );

    // 2. Incremental ContextIndex ingestion merges newly arrived chunks into existing index
    let ctx_cfg = ContextConfig::default();
    let mut ctx_idx = ContextIndex::new_for_lexicon(engine.lexicon());
    ctx_idx.ingest_incremental("我们在讨论星辰大海项目", &[], engine.lexicon(), &ctx_cfg);
    let first_chars = ctx_idx.source_chars;
    assert!(first_chars > 0);

    ctx_idx.ingest_incremental("还有一个新术语叫量子灯塔", &[], engine.lexicon(), &ctx_cfg);
    assert!(ctx_idx.source_chars > first_chars);

    let res_ctx = DecodeResources {
        context: Some(&ctx_idx),
        ..DecodeResources::default()
    };
    let cands_ctx = engine.decode_with_context("llzidgta", 5, &ContextHint::default(), &res_ctx);
    assert_eq!(
        cands_ctx[0].text, "量子灯塔",
        "Incrementally ingested context term should decode #1, got {:?}",
        cands_ctx
    );
}

#[test]
fn test_composition_session_with_readonly_engine() {
    let engine = load_readonly_engine();
    let res = DecodeResources::default();
    let mut sess = CompositionSession::new(5);
    let _ = sess.start_mixed("nihc", &engine, &res);
    assert!(sess.is_active());
    let page = sess.current_page_candidates();
    assert!(!page.is_empty());
    assert_eq!(page[0].text, "你好");

    let out = sess.select_global(0, &engine, &res);
    match out {
        SelectOutcome::Finished { final_text, .. } => assert_eq!(final_text, "你好"),
        other => panic!("expected Finished, got {:?}", other),
    }
}

#[test]
fn test_s2t_conversion_chars_and_phrases() {
    assert_eq!(to_traditional_char('简'), '簡');
    assert_eq!(to_traditional_char('体'), '體');
    assert_eq!(to_traditional("简体中文输入法"), "簡體中文輸入法");
    // Phrase disambiguation checks (e.g., 头发 -> 頭髮, 发现 -> 發現, 皇后 -> 皇后, 以后 -> 以後)
    assert_eq!(to_traditional("头发"), "頭髮");
    assert_eq!(to_traditional("发现"), "發現");
    assert_eq!(to_traditional("以后"), "以後");
    assert_eq!(to_traditional("皇后"), "皇后");
}
