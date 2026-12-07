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

#[test]
fn test_formatted_preedit_follows_selected_candidate_and_reading_aware_packs() {
    use zime_core::{DictPackManager, pinyin::syllable_to_id};

    // 1. No-pinyin base dictionary (`<word>\t<weight>`) auto-infers primary syllable paths
    let base_tsv = "假\tjia\t300000\n数\tshu\t400000\n据\tju\t400000\n先\txian\t500000\n西\txi\t500000\n安\tan\t500000\n西安\txi an\t400000\n发\tfa\t500000\n布\tbu\t400000\n不\tbu\t500000\n了\tle\t500000\n了\tliao\t200000\n发布了\tfa bu le\t168535\n不了\tbu liao\t99999\n不了\tbu le\t38295\n";
    let no_pinyin_yaml = "---\nname: test_tencent\n...\n假数据\t100\n";
    let lexicon = Lexicon::from_dict_strs(&[(base_tsv, false), (no_pinyin_yaml, true)], &[], 3000);
    assert_eq!(lexicon.zh_word_freq("假数据"), Some(100));

    let mut cfg = EngineConfig::default();
    cfg.channels.shuangpin.enabled = false;
    cfg.channels.quanpin.enabled = true;
    cfg.decoder.annotate_mispronunciation = true;
    let engine = ZimeEngine::new(cfg, lexicon, TrigramLM::new(), None);

    // 2. formatted_preedit_for_candidate updates separators to match highlighted candidate
    let mut sess = CompositionSession::new(7);
    let _ = sess.start_mixed("xian", &engine, &DecodeResources::default());
    let all = sess.all_candidates();
    let idx_xian = all.iter().position(|c| c.text == "先").expect("先 missing");
    let idx_xi_an = all.iter().position(|c| c.text == "西安").expect("西安 missing");
    assert_eq!(sess.formatted_preedit_for_candidate(idx_xian, '\'', None), "xian");
    assert_eq!(sess.formatted_preedit_for_candidate(idx_xi_an, '\'', None), "xi'an");

    // 3. Explicit-pinyin dict pack (`不了 bu liao`) must NOT boost `不了 bu le`, AND
    //    `不了` matched via secondary reading `bu le` must auto-annotate as `不了（liao）`.
    let mut packs = DictPackManager::new();
    packs
        .load_pack_from_str(
            "poly".to_string(),
            "不了\tbu liao\t45439\n",
            None,
            true,
            3.6,
            engine.lexicon(),
            6.0,
        )
        .expect("load poly pack");
    let bu_liao = vec![syllable_to_id("bu").unwrap(), syllable_to_id("liao").unwrap()];
    let bu_le = vec![syllable_to_id("bu").unwrap(), syllable_to_id("le").unwrap()];
    assert!(
        packs
            .index()
            .edge_boost_for_reading("不了", &bu_liao, ChannelKind::Quanpin, 6.0)
            > 0.0
    );
    assert_eq!(
        packs
            .index()
            .edge_boost_for_reading("不了", &bu_le, ChannelKind::Quanpin, 6.0),
        0.0,
        "Explicit-pinyin pack for `bu liao` must not boost `bu le`"
    );

    let res = DecodeResources {
        dict_packs: Some(packs.index()),
        ..DecodeResources::default()
    };
    let cands = engine.decode("fabule", 5, &res);
    assert_eq!(cands[0].text, "发布了", "Expected 发布了 #1, got {:?}", cands);
    let fabuliao = cands
        .iter()
        .find(|c| c.text == "发不了")
        .expect("发不了 should appear as secondary candidate");
    assert_eq!(
        fabuliao.display_text.as_deref(),
        Some("发不了（liao）"),
        "Secondary reading `不了 (bu le)` must annotate standard reading `liao`"
    );
}

#[test]
fn test_exact_full_span_dict_words_not_crowded_out_by_single_char_splices() {
    let engine = load_readonly_engine();
    let res = DecodeResources::default();

    // Mixed Quanpin + Shuangpin mode: typing `shitu` (Quanpin) and `uitu` (Xiaohe Shuangpin)
    // must keep all exact dictionary homophones (including `识图`) on Page 1 ahead of fragmented
    // single-char splices (`是土`, `是图`, `是吐`, ...).
    for input in ["shitu", "uitu"] {
        let mut sess = CompositionSession::new(7);
        let _ = sess.start_mixed(input, &engine, &res);
        let page1: Vec<&str> = sess
            .current_page_candidates()
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        assert_eq!(
            page1[0], "试图",
            "input `{input}` should keep 试图 at Rank #1, got {page1:?}"
        );
        for word in ["使徒", "师徒", "视图", "仕途", "识图"] {
            assert!(
                page1.contains(&word),
                "input `{input}` should recall exact dict word `{word}` on Page 1, got {page1:?}"
            );
        }
    }

    // Pure Quanpin mode: `shitu` must likewise recall `识图` on Page 1.
    let mut cfg_qp = engine.config().clone();
    cfg_qp.channels.shuangpin.enabled = false;
    let engine_qp = engine.with_config(cfg_qp);
    let mut sess_qp = CompositionSession::new(7);
    let _ = sess_qp.start_mixed("shitu", &engine_qp, &res);
    let page1_qp: Vec<&str> = sess_qp
        .current_page_candidates()
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(page1_qp[0], "试图");
    assert!(
        page1_qp.contains(&"识图"),
        "pure Quanpin `shitu` should recall 识图 on Page 1, got {page1_qp:?}"
    );
}
