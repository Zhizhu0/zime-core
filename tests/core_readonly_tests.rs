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
    //    `不了` matched via its legitimate base-lexicon reading `bu le` must NOT be falsely
    //    annotated as `不了（liao）`.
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
    let cands_bule = engine.decode("bule", 5, &res);
    let bule_cand = cands_bule
        .iter()
        .find(|c| c.text == "不了")
        .expect("不了 should appear for bule");
    assert_eq!(
        bule_cand.display_text, None,
        "Legitimate base-lexicon reading `不了 (bu le)` must not be misannotated as 不了（liao）"
    );

    let cands = engine.decode("fabule", 5, &res);
    assert_eq!(cands[0].text, "发布了", "Expected 发布了 #1, got {:?}", cands);
    let fabuliao = cands
        .iter()
        .find(|c| c.text == "发不了")
        .expect("发不了 should appear as secondary candidate");
    assert_eq!(
        fabuliao.display_text, None,
        "Base-lexicon reading `不了 (bu le)` must not be falsely annotated as 发不了（liao）"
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

#[test]
fn test_pack_approved_polyphone_reading_not_misannotated() {
    use zime_core::DictPackManager;

    let base_tsv = "调\tdiao\t400000\n调\ttiao\t350000\n了\tle\t500000\n调了\tdiao le\t12955\n";
    let lexicon = Lexicon::from_dict_strs(&[(base_tsv, false)], &[], 3000);
    let mut cfg = EngineConfig::default();
    cfg.decoder.annotate_mispronunciation = true;
    let engine = ZimeEngine::new(cfg, lexicon, TrigramLM::new(), None);

    let mut packs = DictPackManager::new();
    packs
        .load_pack_from_str(
            "polyphone_fixes".to_string(),
            "调了\ttiao le\t3948\n",
            None,
            true,
            3.6,
            engine.lexicon(),
            6.0,
        )
        .expect("load polyphone_fixes");

    let res = DecodeResources {
        dict_packs: Some(packs.index()),
        ..DecodeResources::default()
    };
    let cands = engine.decode("tnle", 5, &res);
    let tiaole = cands
        .iter()
        .find(|c| c.text == "调了")
        .expect("调了 should appear for tnle");
    assert_eq!(
        tiaole.display_text, None,
        "Pack-approved reading `调了 (tiao le)` must not be annotated as 调（diao）了"
    );
}

#[test]
fn test_pure_quanpin_exact_beats_symbol_plus_abbr_word() {
    let engine = load_readonly_engine();
    let mut cfg_qp = engine.config().clone();
    cfg_qp.channels.shuangpin.enabled = false;
    cfg_qp.channels.quanpin.enabled = true;
    let engine_qp = engine.with_config(cfg_qp);

    let cands = engine_qp.decode("nani", 5, &DecodeResources::default());
    assert!(
        !cands.is_empty(),
        "pure Quanpin `nani` must produce candidates"
    );
    assert_ne!(
        cands[0].text, "，爱你",
        "pure Quanpin `nani` must not let Symbol+abbr `，爱你` steal Rank #1, got {:?}",
        cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        cands[0]
            .segments
            .iter()
            .all(|s| s.channel == ChannelKind::Quanpin && !s.is_abbr && !s.is_typo),
        "Rank #1 for `nani` should be exact non-abbreviated Quanpin, got {:?}",
        cands[0]
    );
}

#[test]
fn test_user_zh_and_en_prefix_completions_rank_fairly() {
    let engine = load_readonly_engine();
    let now_ts = 1_796_890_000u64;
    let mut profile = UserProfile::default();
    for _ in 0..10 {
        profile.add_or_boost_zh_word("哈基米", "ha ji mi", 2.0, now_ts);
        profile.add_or_boost_en_word("hajimi", 2.0, now_ts);
        profile.add_or_boost_zh_word("你好世界", "ni hao shi jie", 2.0, now_ts);
    }
    for _ in 0..4 {
        profile.add_or_boost_en_word("zime4windows", 2.0, now_ts);
    }
    let view = UserLexiconView::build(profile, engine.lexicon());
    let res = DecodeResources {
        user: Some(&view),
        now_ts,
        ..DecodeResources::default()
    };

    // 1. `haji`: frequent user Chinese phrase `哈基米` completes at Rank #1;
    //    `hajimi` remains available as a secondary candidate without hijacking Chinese!
    let cands = engine.decode("haji", 7, &res);
    assert_eq!(
        cands[0].text, "哈基米",
        "typing `haji` should complete frequent user Chinese phrase `哈基米` at Rank #1, got {:?}",
        cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        cands.iter().skip(1).any(|c| c.text == "hajimi"),
        "typing `haji` should still keep user English word `hajimi` visible as a secondary candidate, got {:?}",
        cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 2. `nihao` (exact base dictionary word `你好`): `你好` stays Rank #1 while `你好世界` completes behind it!
    let nihao_cands = engine.decode("nihc", 7, &res);
    assert_eq!(
        nihao_cands[0].text, "你好",
        "exact dictionary word `你好` must remain Rank #1 ahead of completion `你好世界`, got {:?}",
        nihao_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        nihao_cands.iter().skip(1).any(|c| c.text == "你好世界"),
        "frequent user phrase `你好世界` should appear as a secondary completion on `nihc`, got {:?}",
        nihao_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 3. Code/brand compounds with digits/separators/uppercase still complete at Rank #1
    let comp_cands = engine.decode("zime", 5, &res);
    assert!(
        comp_cands.iter().any(|c| c.text == "zime4windows"),
        "code/brand compound `zime4windows` should still complete on `zime`, got {:?}",
        comp_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn test_page_context_extracts_3char_oov_from_longer_uncovered_run() {
    let engine = load_readonly_engine();
    let mut ctx = ContextIndex::new_for_lexicon(engine.lexicon());
    ctx.ingest_document(
        "今天看到一个叫哈基朱猫的视频非常搞笑",
        engine.lexicon(),
        &ContextConfig::default(),
    );
    let res = DecodeResources {
        context: Some(&ctx),
        ..DecodeResources::default()
    };

    let cands = engine.decode("hajivu", 5, &res);
    assert_eq!(
        cands[0].text, "哈基朱",
        "3-char OOV `哈基朱` embedded in 4..6-char uncovered run must be indexed and ranked #1 for `hajivu`, got {:?}",
        cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn test_exact_dict_word_shuangle_beats_single_char_splice_shuangle() {
    let engine = load_readonly_engine();
    let cands = engine.decode("ulle", 5, &DecodeResources::default());
    assert_eq!(
        cands[0].text, "爽了",
        "Exact dict word `爽了` should outrank single-char splice `双了` for `ulle`, got {:?}",
        cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn test_isolated_opener_and_trailing_abbr_not_penalized_by_eos() {
    let zh = "\
单身\tdan shen\t200000
但是\tdan shi\t500000
神经\tshen jing\t100000
吧\tba\t300000
把\tba\t500000
";
    let lex = Lexicon::from_dict_strs(&[(zh, false)], &[], 3000);
    let mut lm = TrigramLM::new();
    let mut char_lm = TrigramLM::new();

    // `但是` is much more frequent than `单身`, but always continues mid-sentence (never ends at `</s>`),
    // whereas `单身` frequently ends sentences directly at `</s>`.
    for _ in 0..80 {
        lm.add_sentence(&["但是", "神经", "吧"]);
        char_lm.add_sentence(&["但", "是", "神", "经", "吧"]);
    }
    for _ in 0..20 {
        lm.add_sentence(&["单身"]);
        char_lm.add_sentence(&["单", "身"]);
    }
    for _ in 0..40 {
        lm.add_sentence(&["把", "单身"]);
        char_lm.add_sentence(&["把", "单", "身"]);
    }

    let cfg = EngineConfig::default();
    let sp_engine = ZimeEngine::new(cfg.clone(), lex, lm, Some(char_lm));

    // 1. Shuangpin trailing-initial abbreviation `dju` (`dan` + `sh`): `但是` must rank #1 over `单身`.
    let sp_cands = sp_engine.decode("dju", 5, &DecodeResources::default());
    assert_eq!(
        sp_cands[0].text, "但是",
        "isolated trailing-abbr `dju` should rank `但是` #1 over `单身`, got {:?}",
        sp_cands.iter().map(|c| (&c.text, c.score, c.eos_lm_score)).collect::<Vec<_>>()
    );

    // 2. Pure Quanpin trailing-initial abbreviation `dans` (`dan` + `s`): `但是` must rank #1 over `单身`.
    let mut qp_cfg = cfg;
    qp_cfg.channels.shuangpin.enabled = false;
    let qp_engine = sp_engine.with_config(qp_cfg);
    let qp_cands = qp_engine.decode("dans", 5, &DecodeResources::default());
    assert_eq!(
        qp_cands[0].text, "但是",
        "isolated trailing-abbr `dans` should rank `但是` #1 over `单身`, got {:?}",
        qp_cands.iter().map(|c| (&c.text, c.score, c.eos_lm_score)).collect::<Vec<_>>()
    );

    // 3. Fresh clause after comma (`left_context` ending in punctuation): `但是` still ranks #1.
    let comma_hint = ContextHint {
        left_context: "神经，".to_string(),
        ..Default::default()
    };
    let comma_cands = sp_engine.decode_with_context("dju", 5, &comma_hint, &DecodeResources::default());
    assert_eq!(
        comma_cands[0].text, "但是",
        "fresh clause after comma should still rank `但是` #1, got {:?}",
        comma_cands.iter().map(|c| (&c.text, c.score, c.eos_lm_score)).collect::<Vec<_>>()
    );

    // 4. Mid-utterance completion with non-punctuation left context (`神经` + `ba`):
    //    `<EOS>` still identifies sentence-final particle `吧` over higher-unigram `把`.
    let ctx_hint = ContextHint {
        left_context: "神经".to_string(),
        ..Default::default()
    };
    let particle_cands = sp_engine.decode_with_context("ba", 5, &ctx_hint, &DecodeResources::default());
    assert_eq!(
        particle_cands[0].text, "吧",
        "left context `神经` + `ba` must still rank sentence-final particle `吧` #1, got {:?}",
        particle_cands.iter().map(|c| (&c.text, c.score, c.eos_lm_score)).collect::<Vec<_>>()
    );
}

#[test]
fn test_page_context_no_cross_word_oov_slice_hijacking_feishu_daka() {
    let base_engine = load_readonly_engine();
    let mut qp_cfg = base_engine.config().clone();
    qp_cfg.channels.shuangpin.enabled = false;
    qp_cfg.channels.quanpin.enabled = true;
    let engine = base_engine.with_config(qp_cfg);

    let page_text = "\
上班打卡提醒
快到上班时间了，别忘了打卡哦~
去打卡
上班打卡提醒
再不打卡就要迟到了，快去打卡吧~
去打卡
上班极速打卡成功
打卡时间：09:43
打卡地址：平塘路110号";
    let hotwords = vec![
        "上班打卡提醒".to_string(),
        "快到上班时间了，别忘了打卡哦~".to_string(),
        "再不打卡就要迟到了，快去打卡吧~".to_string(),
        "上班极速打卡成功".to_string(),
    ];
    let ctx = ContextIndex::build(
        page_text,
        &hotwords,
        engine.lexicon(),
        &ContextConfig::default(),
    );
    assert!(
        !ctx.zh_boost.contains_key("班打卡"),
        "cross-word slice `班打卡` from `上班打卡提醒` must NEVER be indexed as an OOV word"
    );
    let res = DecodeResources {
        context: Some(&ctx),
        ..DecodeResources::default()
    };
    let cands = engine.decode("zbdkjiuycdl", 5, &res);
    assert_eq!(
        cands[0].text, "再不打卡就要迟到了",
        "pure Quanpin `zbdkjiuycdl` with Feishu screen context must rank `再不打卡就要迟到了` #1, got {:?}",
        cands.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}

#[test]
fn test_single_char_ctx_boost_lifts_standalone_char_without_hijacking_multi_char_words() {
    let engine = load_readonly_engine();
    let page_text = "出租屋多少块钱一个月 我爸问我 刚刚吃饭 [亲你] 钰子一 发布了新视频";
    let ctx = ContextIndex::build(
        page_text,
        &["钰子一".to_string()],
        engine.lexicon(),
        &ContextConfig::default(),
    );
    let res = DecodeResources {
        context: Some(&ctx),
        ..DecodeResources::default()
    };

    // 1. Standalone single-syllable input `yu`: rare page char `钰` MUST still be lifted into Top-5!
    let yu_cands = engine.decode("yu", 6, &res);
    assert!(
        yu_cands.iter().take(5).any(|c| c.text == "钰"),
        "standalone `yu` with `钰子一` on page must lift `钰` into Top-5, got {:?}",
        yu_cands.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 2. Multi-syllable cohesive words: scattered screen chars (`少`/`饭`, `亲`) MUST NOT hijack!
    let shaofan = engine.decode("ucfj", 5, &res);
    assert_eq!(
        shaofan[0].text, "烧饭",
        "`ucfj` must rank `烧饭` #1 despite `少` and `饭` on page, got {:?}",
        shaofan.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
    let tongqin = engine.decode("tsqb", 5, &res);
    assert_eq!(
        tongqin[0].text, "通勤",
        "`tsqb` must rank `通勤` #1 despite `亲` on page, got {:?}",
        tongqin.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}

#[test]
fn test_demote_rejected_top1_recovers_from_accidental_oov_zh_word() {
    let engine = load_readonly_engine();
    let now_ts = 1_797_200_000u64;
    let mut profile = UserProfile::default();
    // Simulate an accidental commit of OOV `收写` hijacking `uzxp` (`手写`)
    profile.add_or_boost_zh_word("收写", "shou xie", 3.5, now_ts);
    profile.record_code_pref("uzxp", "收写", 1.5, now_ts);

    let view_before = UserLexiconView::build(profile.clone(), engine.lexicon());
    let res_before = DecodeResources {
        user: Some(&view_before),
        now_ts,
        ..DecodeResources::default()
    };
    let before = engine.decode("uzxp", 5, &res_before);
    assert_eq!(before[0].text, "收写");

    // User rejects `收写` and picks `手写` twice -> `demote_rejected_top1` decays & cures the hijack
    profile.demote_rejected_top1("uzxp", "收写", now_ts + 1);
    profile.record_code_pref("uzxp", "手写", 1.5, now_ts + 1);
    profile.reinforce_unigram("手写", 1.0, now_ts + 1);
    profile.demote_rejected_top1("uzxp", "收写", now_ts + 2);
    profile.record_code_pref("uzxp", "手写", 1.5, now_ts + 2);

    let view_after = UserLexiconView::build(profile, engine.lexicon());
    let res_after = DecodeResources {
        user: Some(&view_after),
        now_ts: now_ts + 2,
        ..DecodeResources::default()
    };
    let after = engine.decode("uzxp", 5, &res_after);
    assert_eq!(
        after[0].text, "手写",
        "after rejecting `收写` and selecting `手写`, `uzxp` must recover `手写` #1, got {:?}",
        after.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}

#[test]
fn test_quanpin_no_duplicate_candidates_and_no_split_complete_syllable_prefix() {
    let base = load_readonly_engine();
    let mut cfg = base.config().clone();
    cfg.channels.shuangpin.enabled = false;
    cfg.channels.quanpin.enabled = true;
    let engine = base.with_config(cfg);
    let res = DecodeResources::default();

    let cands = engine.decode_ime_candidates("tangzhe", 5, 20, &res);
    assert!(
        !cands.is_empty(),
        "expected candidates for pure Quanpin `tangzhe`"
    );
    assert_eq!(
        cands[0].text, "躺着",
        "`tangzhe` must rank `躺着` #1, got {:?}",
        cands.iter().map(|c| (&c.text, c.consumed_len)).collect::<Vec<_>>()
    );

    // No duplicate candidate texts across full/prefix/single-char tiers
    let mut seen = std::collections::HashSet::new();
    for c in &cands {
        assert!(
            seen.insert(c.text.as_str()),
            "duplicate candidate `{}` in `tangzhe` list: {:?}",
            c.text,
            cands.iter().map(|x| (&x.text, x.consumed_len)).collect::<Vec<_>>()
        );
    }

    // Complete syllable `zhe` must not be split into single-initial `z` + leftover `he`
    assert!(
        !cands.iter().any(|c| c.text == "躺在" || c.text == "堂主"),
        "`tangzhe` must not emit partial-initial prefix words splitting `zhe`: {:?}",
        cands.iter().map(|x| (&x.text, x.consumed_len)).collect::<Vec<_>>()
    );

    // Trailing single-initial (`tangz`) still recalls `躺着`
    let tangz = engine.decode_ime_candidates("tangz", 5, 10, &res);
    assert!(
        tangz.iter().take(5).any(|c| c.text == "躺着"),
        "`tangz` should still recall `躺着`, got {:?}",
        tangz.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // Legitimate partial-initial Quanpin words (non-combining consonant / trailing initial) still work
    let mxian = engine.decode_ime_candidates("mxian", 5, 10, &res);
    assert!(
        mxian.iter().take(5).any(|c| c.text == "明显"),
        "`mxian` should still recall `明显`, got {:?}",
        mxian.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    let duil = engine.decode_ime_candidates("duil", 5, 10, &res);
    assert!(
        duil.iter().take(5).any(|c| c.text == "对了"),
        "`duil` should still recall `对了`, got {:?}",
        duil.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn test_quanpin_multi_partial_initial_zhidfyue() {
    use zime_core::DictPackManager;

    let base = load_readonly_engine();
    let mut cfg = base.config().clone();
    cfg.channels.shuangpin.enabled = false;
    cfg.channels.quanpin.enabled = true;
    let engine = base.with_config(cfg);

    // 1. Dictionary-pack phrase with multiple mid-word single-initial abbreviations:
    //    `zhidfyue` (`zhi` + `d` + `f` + `yue`) -> `质的飞跃`
    let mut packs = DictPackManager::new();
    packs
        .load_pack_from_str(
            "ext".to_string(),
            "质的飞跃\tzhi de fei yue\t100\n",
            None,
            true,
            1.0,
            engine.lexicon(),
            6.0,
        )
        .expect("load dict pack");
    let res_pack = DecodeResources {
        dict_packs: Some(packs.index()),
        ..DecodeResources::default()
    };

    let cands = engine.decode_ime_candidates("zhidfyue", 5, 10, &res_pack);
    assert_eq!(
        cands[0].text, "质的飞跃",
        "`zhidfyue` in pure Quanpin must rank `质的飞跃` #1, got {:?}",
        cands.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 2. Base-lexicon phrase with multiple mid-word single-initial abbreviations:
    //    `buksyi` (`bu` + `k` + `s` + `yi`) -> `不可思议`
    let res = DecodeResources::default();
    let buksyi = engine.decode_ime_candidates("buksyi", 5, 10, &res);
    assert!(
        buksyi.iter().take(3).any(|c| c.text == "不可思议"),
        "`buksyi` in pure Quanpin should recall `不可思议`, got {:?}",
        buksyi.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}

#[test]
fn test_trigram_open_prefix_eos_and_class_emission_guards() {
    let engine = load_readonly_engine();
    let res = DecodeResources::default();

    // 1. Open-prefix `<EOS>` attenuation: mid-sentence single-word inputs (`然后`+`ba`, `先积攒并`+`shouji`)
    //    must not be flipped by sentence-final `<EOS>` swings (`吧`, `手机`).
    let ba_hint = ContextHint {
        left_context: "先用n-gram跑一遍，然后".to_string(),
        ..Default::default()
    };
    let ba_cands = engine.decode_with_context("ba", 5, &ba_hint, &res);
    assert_eq!(
        ba_cands[0].text, "把",
        "`然后` + `ba` should rank `把` #1 over sentence-final `吧`, got {:?}",
        ba_cands.iter().map(|c| (&c.text, c.score, c.eos_lm_score)).collect::<Vec<_>>()
    );

    let sj_hint = ContextHint {
        left_context: "先积攒并".to_string(),
        ..Default::default()
    };
    let sj_cands = engine.decode_with_context("shouji", 5, &sj_hint, &res);
    assert_eq!(
        sj_cands[0].text, "收集",
        "`先积攒并` + `shouji` should rank `收集` #1 over `手机`, got {:?}",
        sj_cands.iter().map(|c| (&c.text, c.score, c.eos_lm_score)).collect::<Vec<_>>()
    );

    // 2. Class-conditional emission cost & letter-mapped symbol anti-arbitrage:
    //    unboosted lowercase English (`bing`) and letter-mapped `,` (`n`) must not hijack
    //    valid Chinese Quanpin words (`hebingdaima`, `nanli`, `dabaofaban`).
    let hb_cands = engine.decode("hebingdaima", 5, &res);
    assert_eq!(
        hb_cands[0].text, "合并代码",
        "`hebingdaima` must rank `合并代码` #1 over English splice `和bing代码`, got {:?}",
        hb_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    let nl_cands = engine.decode("nanli", 5, &res);
    assert!(
        !nl_cands[0].text.starts_with('，'),
        "`nanli` must not be hijacked by letter-mapped symbol `，安利`, got {:?}",
        nl_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    let df_cands = engine.decode("dabaofaban", 5, &res);
    assert!(
        !df_cands[0].text.ends_with('，'),
        "`dabaofaban` must not be hijacked by trailing letter-mapped symbol `打包发吧，`, got {:?}",
        df_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 3. Unconditioned 2-char OOV user sub-span cap: accidental OOV `是刷` must not hijack `实时刷新`.
    let now_ts = 1_797_469_100u64;
    let mut profile = UserProfile::default();
    profile.add_or_boost_zh_word("是刷", "shi shua", 10.0, now_ts);
    profile.reinforce_unigram("是刷", 10.0, now_ts);
    let view = UserLexiconView::build(profile, engine.lexicon());
    let res_user = DecodeResources {
        user: Some(&view),
        now_ts,
        ..Default::default()
    };
    let sssx = engine.decode("uiuiuxxb", 5, &res_user);
    assert_ne!(
        sssx[0].text, "是是刷新",
        "accidental 2-char OOV `是刷` must not hijack `uiuiuxxb`, got {:?}",
        sssx.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}
