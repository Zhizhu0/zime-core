use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use zime_core::{
    cosine_similarity, Candidate, ChannelKind, CompositionSession, EngineConfig, InputToken,
    SelectOutcome, UserProfileMode, ZimeEngine,
};

fn print_help() {
    println!(
        r#"
================ ZIME-Core (无模式混输引擎 · 支持部分上屏/单字选词) ================
直接输入任意字符串（或混入 @(x,y) 触控坐标）即可解码输出候选（含整句 / 前缀词 / 单字）：
  qwer                 -> 1234
  wpwy                 -> 2026
  nihcnnizdzoufmem     -> 你好，你在做什么？
  nihc;nizdzoufme;     -> 你好，你在做什么？（全部标点挂在 ; 上，由 3-gram 消歧）
  woxihrrust           -> 我喜欢rust（双拼 + 英文混输）

部分上屏 / 单字选词快捷操作（有候选激活时生效）：
  1..9                          直接选当前页第 N 个候选（选词/单字后自动续解剩余输入！）
  > / = / :next                 候选下一页（翻看更多单字同音字）
  < / - / :prev                 候选上一页
  ' / :char                     切换「仅看单字」模式（快速挑任意生僻字/单字）
  :back / :undo                 撤销上一次局部上屏
  :cancel / :esc                取消当前组句缓冲区

实时调试与配置命令：
  :help                         显示帮助
  :config                       查看当前通道开关、优先级权重、双拼方案与符号/数字映射
  :toggle <通道> <on|off>       开启/关闭通道（shuangpin/quanpin/jianpin/number/english/symbol）
  :only <通道1,通道2,...>       仅保留指定通道（如 :only shuangpin 或 :only shuangpin,symbol）
  :all                          重新开启全部通道
  :weight <通道> <数值>         设置通道优先级权重（如 :weight shuangpin 4.0）
  :scheme <方案名>              切换双拼方案（xiaohe / ziranma / microsoft）
  :symbol <键> <符号1,符号2...> 配置符号映射（如 :symbol n ， 或 :symbol ; ；,，,。,？,！）
  :delsymbol <键>               删除某个符号映射
  :number <键> <数字>           配置数字映射（如 :number q 1）
  :typo <on|off>                开关键盘纠错（邻键误触 / 字母颠倒 / 连击去重）
  :fuzzy <on|off>               开关模糊音（zh/z, ch/c, sh/s, n/l, f/h, 前后鼻音）
  :layout [qwerty|mobile|show]  查看或切换空间键盘布局（支持触控归一化坐标 @(x,y) 混输）
  :probe <Token1> [Token2]      查看单键或 @(x,y) 的高维向量分布，或对比两者余弦相似度
  :ctx <上文> [| <下文>]        设置输入框光标前/后文（如 :ctx 吃 | 再干活）
  :rctx <下文>                  单独设置输入框光标下文
  :hot <词1,词2,...>            注入前端热词（中/英/数字均可，如 :hot neon,量子纠缠,8080）
  :page <页面文本>              将当前页面/文章段落建入上下文索引
  :pagefile <文件路径>          载入整篇文章或代码文件作为超长上下文索引（O(1) 实时查询）
  :ctxinfo                      查看当前上下游上下文及页面热词索引统计
  :clearctx                     清空上下游上下文与页面索引
  :packs                        查看当前已加载的外部领域/热词词典包列表
  :packadd <路径> [id] [boost]  加载外部词典包（支持 纯词 / 词+拼音 / 词+权重 / 三者全有 / Rime YAML）
  :packdel <id>                 卸载指定词典包
  :packon <id> / :packoff <id>  启用或停用指定词典包
  :packboost <id> <数值>        设置指定词典包的包级 boost 上限（受全局 max_boost 保护）
  :packreload [id]              热重载指定或全部文件词典包（不重建基础词库）
  :commit <页内序号>            选当前页第 N 个候选上屏（等价于直接输入数字 N）
  :addword <中文词> <拼音...>   添加自定义中文词到用户词典（如 :addword 智源 zhi yuan）
  :adden <英文词>               添加自定义英文词到用户词典（如 :adden neon）
  :profile [路径|none]          查看/切换隔离用户画像 JSON（如 :profile data/work.json），none=纯内存不落盘
  :userstats                    查看用户词典与个性化衰减 LM 统计
  :decay <天数>                 模拟时间流逝 N 天（用于实时验证衰减效果，:decay 0 重置）
  :halflife <小时>              设置个性化衰减半衰期（默认 168 小时 = 7 天）
  :resetuser                    清空当前会话的用户画像
  :topk <数量>                  设置每页显示候选数量（默认 9）
  :debug <on|off>               开关分段/通道/LM 得分明细
  :save <文件路径>              保存当前配置为 JSON
  :load <文件路径>              从 JSON 加载配置
  :quit / :exit                 退出
====================================================================================
"#
    );
}

fn print_config(engine: &ZimeEngine) {
    let cfg = engine.config();
    println!("\n--- 当前引擎配置 ---");
    println!("双拼方案: {}", cfg.active_shuangpin().name);
    println!("通道状态与优先级权重（按输入字符加权，越大越优先）:");
    for kind in ChannelKind::all_configurable() {
        if let Some(ch) = cfg.channels.get(kind) {
            println!(
                "  {:<10} enabled={:<5} weight={:>5.2} edge_bias={:>5.2}",
                kind.as_str(),
                ch.enabled,
                ch.weight,
                ch.edge_bias
            );
        }
    }

    let mut num_pairs: Vec<(char, char)> = cfg.number_map.iter().map(|(&k, &v)| (k, v)).collect();
    num_pairs.sort_by_key(|&(_, v)| v);
    let num_str: Vec<String> = num_pairs
        .iter()
        .map(|(k, v)| format!("{}->{}", k, v))
        .collect();
    println!("数字映射: {}", num_str.join(" "));

    let mut sym_keys: Vec<&String> = cfg.symbol_map.keys().collect();
    sym_keys.sort();
    println!("符号映射:");
    for k in sym_keys {
        let syms = &cfg.symbol_map[k];
        if syms.len() > 10 {
            println!(
                "  '{}' -> [{} ... 共{}个符号]",
                k,
                syms[..10].join(" "),
                syms.len()
            );
        } else {
            println!("  '{}' -> [{}]", k, syms.join(" "));
        }
    }
    println!(
        "纠错算法: typo={} fuzzy={} (邻键={:.1}, 颠倒={:.1}, 模糊音={:.1})",
        cfg.typo.enabled,
        cfg.typo.fuzzy_enabled,
        cfg.typo.sub_penalty,
        cfg.typo.transpose_penalty,
        cfg.typo.fuzzy_penalty
    );
    let profile_desc = match engine.user_profile_mode() {
        UserProfileMode::File(p) => format!("文件({})", p.display()),
        UserProfileMode::InMemory => "纯内存临时（不落盘）".to_string(),
    };
    println!(
        "个性化衰减 LM: enabled={} mode={} half_life={:.1}h (uni={:.1}, bi={:.1}, tri={:.1})",
        cfg.user_model.enabled,
        profile_desc,
        cfg.user_model.half_life_hours,
        cfg.user_model.uni_weight,
        cfg.user_model.bi_weight,
        cfg.user_model.tri_weight
    );
    println!(
        "空间输入模型: layout={} sigma={:.2} weight={:.2} emb_dim={}",
        engine.keyboard_layout().name,
        cfg.spatial.default_sigma,
        cfg.spatial.spatial_weight,
        engine
            .keyboard_layout()
            .embedding_dim(cfg.spatial.embedding_fourier_freqs)
    );
    let (src_chars, hw_cnt, zh_t, en_t, num_t, bi_t) = engine.context_index().stats();
    println!(
        "上下文感知: enabled={} left_win={} right_win={} use_right={} | 页面索引: {}字 热词={} 中={} 英={} 数={} 字对={}",
        cfg.context.enabled,
        cfg.context.left_window_chars,
        cfg.context.right_window_chars,
        cfg.context.use_right_context,
        src_chars,
        hw_cnt,
        zh_t,
        en_t,
        num_t,
        bi_t
    );
    let packs = engine.dict_pack_stats();
    let enabled_cnt = packs.iter().filter(|p| p.enabled).count();
    let (p_zh, p_en, p_mix, _) = engine.dict_pack_index().stats();
    println!(
        "外部词典包: enabled={} max_boost={:.1} default_boost={:.1} | 已载={} (启用={}) 索引: 中={} 英={} 混排={}",
        cfg.dict_packs.enabled,
        cfg.dict_packs.max_boost_per_edge,
        cfg.dict_packs.default_boost,
        packs.len(),
        enabled_cnt,
        p_zh,
        p_en,
        p_mix
    );
    println!();
}

fn print_candidates(input: &str, cands: &[Candidate], elapsed_us: u128, debug: bool) {
    if cands.is_empty() {
        println!("(无候选结果)");
        return;
    }
    println!(
        "输入: \"{}\"  ({} 个候选, 耗时 {:.2} ms)",
        input,
        cands.len(),
        (elapsed_us as f64) / 1000.0
    );
    for (idx, c) in cands.iter().enumerate() {
        let summary_path: Vec<String> = c
            .segments
            .iter()
            .map(|s| format!("{}[{}]", s.text, s.channel.as_str()))
            .collect();
        println!(
            "  {}. {:<24} (score={:>7.2})  {}",
            idx + 1,
            c.display_str(),
            c.score,
            summary_path.join(" + ")
        );
        if debug {
            print_debug_segments(c);
        }
    }
}

fn print_debug_segments(c: &Candidate) {
    for seg in &c.segments {
        println!(
            "       raw={:<8} text={:<8} ch={:<9} wlm={:>6.2} clm={:>6.2} usr={:>5.2} ctx={:>5.2} pack={:>5.2} typo={:>5.2} lex={:>5.2} ch_s={:>6.2} sw={:>5.2}",
            seg.raw,
            seg.text,
            seg.channel.as_str(),
            seg.lm_score,
            seg.char_lm_score,
            seg.user_score,
            seg.ctx_score,
            seg.pack_score,
            seg.typo_score,
            seg.lex_score,
            seg.channel_score,
            seg.switch_score
        );
    }
    println!("       <BOUNDARY/EOS> lm={:>6.2}", c.eos_lm_score);
}

fn print_session_page(session: &CompositionSession, elapsed_us: Option<u128>, debug: bool) {
    let page_cands = session.current_page_candidates();
    if page_cands.is_empty() {
        println!("(无候选结果)");
        return;
    }
    let committed = session.committed_text();
    let remaining = session.remaining_raw();
    let mode_tag = if session.single_char_only() {
        "仅单字"
    } else {
        "整句+词+单字"
    };
    let time_str = match elapsed_us {
        Some(us) => format!(", 耗时 {:.2} ms", (us as f64) / 1000.0),
        None => String::new(),
    };
    if committed.is_empty() {
        println!(
            "输入: \"{}\"  [{} | 共 {} 个候选, 第 {}/{} 页{}]",
            remaining,
            mode_tag,
            session.all_candidates().len(),
            session.page() + 1,
            session.total_pages(),
            time_str
        );
    } else {
        println!(
            "已选: 「{}」 | 待选: \"{}\"  [{} | 共 {} 个候选, 第 {}/{} 页{}]",
            committed,
            remaining,
            mode_tag,
            session.all_candidates().len(),
            session.page() + 1,
            session.total_pages(),
            time_str
        );
    }

    for (idx, c) in page_cands.iter().enumerate() {
        let summary_path: Vec<String> = c
            .segments
            .iter()
            .map(|s| format!("{}[{}]", s.text, s.channel.as_str()))
            .collect();
        let tag = format!("[{} {}键]", c.kind.label_zh(), c.consumed_len);
        println!(
            "  {}. {:<20} {:<11} (score={:>7.2})  {}",
            idx + 1,
            c.display_str(),
            tag,
            c.score,
            summary_path.join(" + ")
        );
        if debug {
            print_debug_segments(c);
        }
    }
    println!("  提示: 输入 1-{} 选词/单字上屏 | >/< 翻页 | ' 仅单字 | :back 撤销 | :cancel 取消", page_cands.len());
}

fn handle_select_slot(
    slot: usize,
    session: &mut CompositionSession,
    engine: &mut ZimeEngine,
    debug: bool,
) {
    let t0 = Instant::now();
    match session.select_on_page(slot, engine) {
        SelectOutcome::Partial {
            selected_text,
            committed_so_far,
            remaining_tokens,
        } => {
            let elapsed = t0.elapsed().as_micros();
            println!(
                "✓ 局部上屏「{}」 -> 当前已选:「{}」(余 {} 键)",
                selected_text, committed_so_far, remaining_tokens
            );
            print_session_page(session, Some(elapsed), debug);
        }
        SelectOutcome::Finished { final_text, .. } => {
            match engine.save_user_profile_if_persistent() {
                Ok(Some(p)) => println!(
                    "✅ 上屏完成: 「{}」（已学习并保存至 {}）",
                    final_text,
                    p.display()
                ),
                Ok(None) => println!("✅ 上屏完成: 「{}」（仅内存临时记录，不落盘）", final_text),
                Err(e) => println!("✅ 上屏完成: 「{}」（画像保存失败: {}）", final_text, e),
            }
        }
        SelectOutcome::InvalidIndex => {
            println!(
                "无效候选序号 {}（当前页共有 {} 个候选）",
                slot,
                session.current_page_candidates().len()
            );
        }
    }
}

fn locate_workspace_root() -> PathBuf {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("data").join("zh_lexicon.tsv").exists() {
        return cwd;
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("data").join("zh_lexicon.tsv").exists() {
                return ancestor.to_path_buf();
            }
        }
    }
    cwd
}

fn handle_command(
    line: &str,
    engine: &mut ZimeEngine,
    session: &mut CompositionSession,
    debug: &mut bool,
) -> bool {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.is_empty() {
        return true;
    }
    match parts[0] {
        ":quit" | ":exit" | ":q" => return false,
        ":help" | ":h" => print_help(),
        ":config" | ":cfg" => print_config(engine),
        ":all" => {
            engine.enable_all_channels();
            println!("已开启全部通道。");
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":toggle" => {
            if parts.len() < 3 {
                println!("用法: :toggle <通道> <on|off>");
                return true;
            }
            match ChannelKind::from_name(parts[1]) {
                Some(kind) if kind != ChannelKind::Raw => {
                    let on = matches!(parts[2].to_ascii_lowercase().as_str(), "on" | "1" | "true");
                    engine.set_channel_enabled(kind, on);
                    println!("通道 {} 已{}", kind.as_str(), if on { "开启" } else { "关闭" });
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                }
                _ => println!("未知通道 '{}'", parts[1]),
            }
        }
        ":only" => {
            if parts.len() < 2 {
                println!("用法: :only <通道1,通道2,...>");
                return true;
            }
            let mut keep = Vec::new();
            for name in parts[1].split(',') {
                if let Some(kind) = ChannelKind::from_name(name) {
                    if kind != ChannelKind::Raw {
                        keep.push(kind);
                    }
                } else {
                    println!("忽略未知通道 '{}'", name);
                }
            }
            engine.set_only_channels(&keep);
            let names: Vec<&str> = keep.iter().map(|k| k.as_str()).collect();
            println!("已设置仅保留通道: [{}]", names.join(", "));
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":weight" => {
            if parts.len() < 3 {
                println!("用法: :weight <通道> <权重数值>");
                return true;
            }
            match (ChannelKind::from_name(parts[1]), parts[2].parse::<f64>()) {
                (Some(kind), Ok(w)) if kind != ChannelKind::Raw => {
                    engine.set_channel_weight(kind, w);
                    println!("通道 {} 权重已设为 {:.2}", kind.as_str(), w);
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                }
                _ => println!("参数错误，用法: :weight shuangpin 3.5"),
            }
        }
        ":scheme" => {
            if parts.len() < 2 {
                println!("用法: :scheme <xiaohe|ziranma|microsoft>");
                return true;
            }
            match engine.set_shuangpin_scheme(parts[1]) {
                Ok(()) => {
                    println!("双拼方案已切换为 {}", engine.config().active_shuangpin().name);
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                }
                Err(e) => println!("{}", e),
            }
        }
        ":symbol" => {
            if parts.len() < 3 {
                println!("用法: :symbol <键> <符号1,符号2,...>");
                return true;
            }
            let key = parts[1].to_string();
            let syms: Vec<String> = parts[2]
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect();
            engine.set_symbol_mapping(key.clone(), syms.clone());
            println!("已设置符号映射 '{}' -> {:?}", key, syms);
        }
        ":delsymbol" => {
            if parts.len() < 2 {
                println!("用法: :delsymbol <键>");
                return true;
            }
            engine.remove_symbol_mapping(parts[1]);
            println!("已删除符号映射 '{}'", parts[1]);
        }
        ":number" => {
            if parts.len() < 3 {
                println!("用法: :number <键> <数字>");
                return true;
            }
            if let (Some(k), Some(d)) = (parts[1].chars().next(), parts[2].chars().next()) {
                engine.set_number_mapping(k, d);
                println!("已设置数字映射 '{}' -> '{}'", k, d);
            }
        }
        ":typo" => {
            let on = parts
                .get(1)
                .map(|s| matches!(s.to_ascii_lowercase().as_str(), "on" | "1" | "true"))
                .unwrap_or(!engine.config().typo.enabled);
            engine.set_typo_enabled(on);
            println!("键盘纠错算法已{}", if on { "开启" } else { "关闭" });
        }
        ":fuzzy" => {
            let on = parts
                .get(1)
                .map(|s| matches!(s.to_ascii_lowercase().as_str(), "on" | "1" | "true"))
                .unwrap_or(!engine.config().typo.fuzzy_enabled);
            engine.set_fuzzy_enabled(on);
            println!("模糊音纠错已{}", if on { "开启" } else { "关闭" });
        }
        ":layout" => match parts.get(1).copied() {
            None | Some("show") => {
                let layout = engine.keyboard_layout();
                let cfg = &engine.config().spatial;
                println!(
                    "当前空间布局: {} (unit_x={:.3}, unit_y={:.3}, keys={}, emb_dim={})",
                    layout.name,
                    layout.unit_x,
                    layout.unit_y,
                    layout.keys.len(),
                    layout.embedding_dim(cfg.embedding_fourier_freqs)
                );
                let coords: Vec<String> = layout
                    .keys
                    .iter()
                    .map(|g| format!("{}:({:.3},{:.2})", g.key, g.x, g.y))
                    .collect();
                for chunk in coords.chunks(5) {
                    println!("  {}", chunk.join("  "));
                }
            }
            Some(name) => match engine.set_keyboard_layout_by_name(name) {
                Ok(()) => println!("空间键盘布局已切换为 {}", engine.keyboard_layout().name),
                Err(e) => println!("{}", e),
            },
        },
        ":probe" => {
            if parts.len() < 2 {
                println!("用法: :probe <键或@(x,y)> [对比键或@(x,y)]，例如 :probe q @(0.06,0.21)");
                return true;
            }
            let parse_one = |s: &str| -> Result<InputToken, String> {
                let toks = InputToken::parse_mixed(s)?;
                if toks.len() != 1 {
                    return Err(format!("'{}' 必须是单个按键或单个 @(x,y) 坐标", s));
                }
                Ok(toks.into_iter().next().unwrap())
            };
            let t1 = match parse_one(parts[1]) {
                Ok(t) => t,
                Err(e) => {
                    println!("{}", e);
                    return true;
                }
            };
            let e1 = engine.token_embedding(&t1);
            let cfg = &engine.config().spatial;
            let layout = engine.keyboard_layout();
            if parts.len() >= 3 {
                let t2 = match parse_one(parts[2]) {
                    Ok(t) => t,
                    Err(e) => {
                        println!("{}", e);
                        return true;
                    }
                };
                let e2 = engine.token_embedding(&t2);
                let sim = cosine_similarity(&e1, &e2);
                println!(
                    "向量维度={} | cos({}, {}) = {:.4}",
                    e1.len(),
                    parts[1],
                    parts[2],
                    sim
                );
            } else {
                let top_emb = layout.rank_keys_by_embedding(
                    &e1,
                    cfg.embedding_rbf_sigma,
                    cfg.embedding_fourier_freqs,
                    5,
                );
                let soft = engine.token_soft_keys(&t1);
                let emb_str: Vec<String> = top_emb
                    .iter()
                    .map(|(k, s)| format!("'{}':{:.3}", k, s))
                    .collect();
                let soft_str: Vec<String> = soft
                    .iter()
                    .map(|(k, lp)| format!("'{}':{:.2}", k, lp))
                    .collect();
                println!("Token '{}' (dim={}):", parts[1], e1.len());
                println!("  高维向量余弦 Top-5 : {}", emb_str.join("  "));
                println!("  空间软键对数似然   : {}", soft_str.join("  "));
            }
        }
        ":ctx" => {
            let rest = line.trim_start_matches(":ctx").trim();
            if rest.is_empty() {
                engine.set_surrounding_context("", "");
                println!("已清空光标前后文。");
            } else if let Some((left, right)) = rest.split_once('|') {
                engine.set_surrounding_context(left.trim(), right.trim());
                println!(
                    "已设置光标上下文: 上文=「{}」 | 下文=「{}」",
                    engine.left_context(),
                    engine.right_context()
                );
            } else {
                engine.set_surrounding_context(rest, "");
                println!("已设置光标上文: 「{}」（下文已清空）", engine.left_context());
            }
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":rctx" => {
            let rest = line.trim_start_matches(":rctx").trim();
            engine.set_right_context(rest);
            println!("已设置光标下文: 「{}」", engine.right_context());
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":hot" => {
            let rest = line.trim_start_matches(":hot").trim();
            if rest.is_empty() {
                println!("用法: :hot <词1,词2,...>（如 :hot neon,量子纠缠,8080）");
                return true;
            }
            let words: Vec<String> = rest
                .split([',', '，', ' '])
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            engine.add_page_hotwords(&words);
            let (_, hw, zh, en, num, bi) = engine.context_index().stats();
            println!(
                "已注入 {} 个热词 -> 当前上下文索引: 热词={} 中={} 英={} 数={} 字对={}",
                words.len(),
                hw,
                zh,
                en,
                num,
                bi
            );
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":page" => {
            let rest = line.trim_start_matches(":page").trim();
            if rest.is_empty() {
                println!("用法: :page <页面文本或段落>");
                return true;
            }
            let t0 = Instant::now();
            engine.append_page_text(rest);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (chars, hw, zh, en, num, bi) = engine.context_index().stats();
            println!(
                "页面文本已建索引 ({:.2} ms) | 累计 {} 字 -> 热词={} 中={} 英={} 数={} 字对={}",
                ms, chars, hw, zh, en, num, bi
            );
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":pagefile" => {
            let path_str = line.trim_start_matches(":pagefile").trim();
            if path_str.is_empty() {
                println!("用法: :pagefile <文章或代码文件路径>");
                return true;
            }
            match std::fs::read_to_string(path_str) {
                Ok(content) => {
                    let t0 = Instant::now();
                    engine.set_page_context(&content, &[]);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let (chars, hw, zh, en, num, bi) = engine.context_index().stats();
                    println!(
                        "已载入文件 {} ({} 字, 建索引耗时 {:.2} ms) -> 热词={} 中={} 英={} 数={} 字对={}",
                        path_str, chars, ms, hw, zh, en, num, bi
                    );
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                }
                Err(e) => println!("读取文件 {} 失败: {}", path_str, e),
            }
        }
        ":ctxinfo" => {
            let (chars, hw, zh, en, num, bi) = engine.context_index().stats();
            println!(
                "当前上下文 | 上文=「{}」 | 下文=「{}」",
                engine.left_context(),
                engine.right_context()
            );
            println!(
                "页面索引   | 源文本={}字 热词={} 中={} 英={} 数={} 字对={}",
                chars, hw, zh, en, num, bi
            );
        }
        ":clearctx" => {
            engine.clear_context();
            println!("已清空上下游上下文与页面热词索引。");
            if session.is_active() {
                session.refresh(engine);
                print_session_page(session, None, *debug);
            }
        }
        ":commit" | ":pick" => {
            if !session.is_active() {
                println!("当前没有激活的待选候选，请先输入拼音或字符。");
                return true;
            }
            let idx = parts
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            handle_select_slot(idx, session, engine, *debug);
        }
        ":next" | ":n" => {
            if session.next_page() {
                print_session_page(session, None, *debug);
            } else {
                println!("已是最后一页。");
            }
        }
        ":prev" | ":p" => {
            if session.prev_page() {
                print_session_page(session, None, *debug);
            } else {
                println!("已是第一页。");
            }
        }
        ":char" => {
            if !session.is_active() {
                println!("当前没有激活的输入缓冲区。");
                return true;
            }
            let on = session.toggle_single_char_only(engine);
            println!("候选模式切换为: {}", if on { "仅看单字" } else { "整句+词+单字" });
            print_session_page(session, None, *debug);
        }
        ":back" | ":undo" => {
            if session.backspace(engine) {
                if session.is_active() {
                    print_session_page(session, None, *debug);
                } else {
                    println!("已清空输入缓冲区。");
                }
            } else {
                println!("无可撤销内容。");
            }
        }
        ":cancel" | ":esc" => {
            session.clear();
            println!("已取消当前组句。");
        }
        ":addword" => {
            if parts.len() < 3 {
                println!("用法: :addword <中文词> <空格分隔拼音>（如 :addword 智源 zhi yuan）");
                return true;
            }
            let word = parts[1];
            let pinyin = parts[2..].join(" ");
            match engine.add_user_zh_word(word, &pinyin) {
                Ok(()) => {
                    let _ = engine.save_user_profile_if_persistent();
                    let mode_tip = if engine.is_in_memory_profile() {
                        "（仅内存临时记录，不落盘）"
                    } else {
                        ""
                    };
                    println!("已加入用户词典: '{}' ({}){}", word, pinyin, mode_tip);
                }
                Err(e) => println!("添加失败: {}", e),
            }
        }
        ":adden" => {
            if parts.len() < 2 {
                println!("用法: :adden <英文词>（如 :adden neon）");
                return true;
            }
            let word = parts[1];
            engine.add_user_en_word(word);
            let _ = engine.save_user_profile_if_persistent();
            let mode_tip = if engine.is_in_memory_profile() {
                "（仅内存临时记录，不落盘）"
            } else {
                ""
            };
            println!("已加入英文用户词典: '{}'{}", word, mode_tip);
        }
        ":profile" => {
            let arg = line.trim_start_matches(":profile").trim();
            if arg.is_empty() {
                let up = engine.user_profile();
                match engine.user_profile_mode() {
                    UserProfileMode::File(p) => println!(
                        "当前画像模式: 文件隔离 [{}] | 中文词={} 英文词={} 1g={} 2g={} 3g={}",
                        p.display(),
                        up.zh_words.len(),
                        up.en_words.len(),
                        up.unigrams.len(),
                        up.bigrams.len(),
                        up.trigrams.len()
                    ),
                    UserProfileMode::InMemory => println!(
                        "当前画像模式: 纯内存临时（不落盘） | 中文词={} 英文词={} 1g={} 2g={} 3g={}",
                        up.zh_words.len(),
                        up.en_words.len(),
                        up.unigrams.len(),
                        up.bigrams.len(),
                        up.trigrams.len()
                    ),
                }
            } else if matches!(
                arg.to_ascii_lowercase().as_str(),
                "none" | "memory" | "mem" | "off" | "null"
            ) {
                match engine.use_in_memory_profile(true) {
                    Ok(()) => {
                        println!("已切换为纯内存临时画像模式（不落盘，已隔离旧画像，保留当前上下文感知）。");
                        if session.is_active() {
                            session.refresh(engine);
                            print_session_page(session, None, *debug);
                        }
                    }
                    Err(e) => println!("切换至内存临时画像失败: {}", e),
                }
            } else {
                match engine.switch_user_profile(&PathBuf::from(arg), true) {
                    Ok(resolved) => {
                        let up = engine.user_profile();
                        println!(
                            "已切换至隔离画像 [{}]（中文词={}, 英文词={}, 1g={}, 2g={}, 3g={}；当前上下文感知保持不变）",
                            resolved.display(),
                            up.zh_words.len(),
                            up.en_words.len(),
                            up.unigrams.len(),
                            up.bigrams.len(),
                            up.trigrams.len()
                        );
                        if session.is_active() {
                            session.refresh(engine);
                            print_session_page(session, None, *debug);
                        }
                    }
                    Err(e) => println!("切换画像失败: {}", e),
                }
            }
        }
        ":userstats" => {
            let up = engine.user_profile();
            let mode_str = match engine.user_profile_mode() {
                UserProfileMode::File(p) => format!("文件({})", p.display()),
                UserProfileMode::InMemory => "纯内存临时(不落盘)".to_string(),
            };
            println!(
                "用户画像 [{}] | 中文词={} 英文词={} | 个性化 LM: 1g={} 2g={} 3g={} | 半衰期={:.1}h",
                mode_str,
                up.zh_words.len(),
                up.en_words.len(),
                up.unigrams.len(),
                up.bigrams.len(),
                up.trigrams.len(),
                up.half_life_hours
            );
        }
        ":decay" => {
            if let Some(Ok(days)) = parts.get(1).map(|s| s.parse::<f64>()) {
                if days == 0.0 {
                    engine.reset_virtual_clock();
                    println!("已重置模拟时钟至当前时间。");
                } else {
                    engine.advance_virtual_clock_days(days);
                    println!("已模拟时间流逝 +{:.1} 天。", days);
                }
            } else {
                println!("用法: :decay <天数>（如 :decay 14 模拟14天后，:decay 0 重置）");
            }
        }
        ":halflife" => {
            if let Some(Ok(h)) = parts.get(1).map(|s| s.parse::<f64>()) {
                engine.set_half_life_hours(h);
                println!("个性化衰减半衰期已设为 {:.1} 小时。", h);
            } else {
                println!("用法: :halflife <小时数>");
            }
        }
        ":resetuser" => {
            engine.reset_user_profile();
            match engine.save_user_profile_if_persistent() {
                Ok(Some(p)) => println!("已清空用户词典与个性化语言模型（已同步至 {}）。", p.display()),
                Ok(None) => println!("已清空内存临时画像（不落盘）。"),
                Err(e) => println!("已清空内存画像，但保存失败: {}", e),
            }
        }
        ":topk" => {
            if let Some(Ok(k)) = parts.get(1).map(|s| s.parse::<usize>()) {
                session.set_page_size(k.max(1));
                println!("每页候选数已设为 {}", session.page_size());
                if session.is_active() {
                    print_session_page(session, None, *debug);
                }
            } else {
                println!("用法: :topk <正整数>");
            }
        }
        ":debug" => {
            if let Some(arg) = parts.get(1) {
                *debug = matches!(arg.to_ascii_lowercase().as_str(), "on" | "1" | "true");
            } else {
                *debug = !*debug;
            }
            println!("调试明细已{}", if *debug { "开启" } else { "关闭" });
        }
        ":save" => {
            if let Some(path) = parts.get(1) {
                match engine.config().save_to_file(&PathBuf::from(path)) {
                    Ok(()) => println!("配置已保存到 {}", path),
                    Err(e) => println!("{}", e),
                }
            } else {
                println!("用法: :save <文件路径>");
            }
        }
        ":packs" => {
            let list = engine.dict_pack_stats();
            if list.is_empty() {
                println!(
                    "当前未加载外部词典包（可用 :packadd ../zime-packs/dicts/domains/cs_ai_dev.dict.yaml 加载扩展包）。"
                );
            } else {
                println!(
                    "外部词典包 (全局 enabled={}, max_boost={:.1}):",
                    engine.config().dict_packs.enabled,
                    engine.config().dict_packs.max_boost_per_edge
                );
                for p in list {
                    println!(
                        "  {:<16} [{}] boost={:>4.1} 词条={} (中={} 英={} 混={} 跳过={}) {}",
                        p.id,
                        if p.enabled { "ON " } else { "OFF" },
                        p.boost,
                        p.total_entries,
                        p.zh_entries,
                        p.en_entries,
                        p.mixed_entries,
                        p.skipped_entries,
                        p.path.unwrap_or_else(|| "<memory>".to_string())
                    );
                }
            }
        }
        ":packadd" => {
            if parts.len() < 2 {
                println!("用法: :packadd <文件路径> [id] [boost]");
                return true;
            }
            let path = PathBuf::from(parts[1]);
            let default_id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack")
                .to_string();
            let (id, boost) = match (parts.get(2), parts.get(3)) {
                (Some(a), Some(b)) => (a.to_string(), b.parse::<f64>().ok()),
                (Some(a), None) => {
                    if let Ok(b) = a.parse::<f64>() {
                        (default_id, Some(b))
                    } else {
                        (a.to_string(), None)
                    }
                }
                _ => (default_id, None),
            };
            match engine.load_dict_pack_file(&id, &path, boost) {
                Ok(st) => {
                    println!(
                        "已加载词典包 '{}' (boost={:.1}, 词条={}, 中={}, 英={}, 混={})",
                        st.id,
                        st.boost,
                        st.total_entries,
                        st.zh_entries,
                        st.en_entries,
                        st.mixed_entries
                    );
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                }
                Err(e) => println!("{}", e),
            }
        }
        ":packdel" => {
            if let Some(id) = parts.get(1) {
                if engine.remove_dict_pack(id) {
                    println!("已卸载词典包 '{}'", id);
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                } else {
                    println!("未找到词典包 '{}'", id);
                }
            } else {
                println!("用法: :packdel <id>");
            }
        }
        ":packon" | ":packoff" => {
            let on = parts[0] == ":packon";
            if let Some(id) = parts.get(1) {
                if engine.set_dict_pack_enabled(id, on) {
                    println!("词典包 '{}' 已{}", id, if on { "启用" } else { "停用" });
                    if session.is_active() {
                        session.refresh(engine);
                        print_session_page(session, None, *debug);
                    }
                } else {
                    println!("未找到词典包 '{}'", id);
                }
            } else {
                println!("用法: {} <id>", parts[0]);
            }
        }
        ":packboost" => {
            if parts.len() < 3 {
                println!("用法: :packboost <id> <数值>");
                return true;
            }
            match parts[2].parse::<f64>() {
                Ok(b) if b.is_finite() && b >= 0.0 => {
                    if engine.set_dict_pack_boost(parts[1], b) {
                        println!(
                            "词典包 '{}' boost 已设为 {:.2}（受全局上限 {:.2} 限制）",
                            parts[1],
                            b,
                            engine.config().dict_packs.max_boost_per_edge
                        );
                        if session.is_active() {
                            session.refresh(engine);
                            print_session_page(session, None, *debug);
                        }
                    } else {
                        println!("未找到词典包 '{}'", parts[1]);
                    }
                }
                _ => println!("boost 必须为非负数字，例如: :packboost medical 3.5"),
            }
        }
        ":packreload" => {
            if let Some(id) = parts.get(1) {
                match engine.reload_dict_pack(id) {
                    Ok(st) => {
                        println!(
                            "已重载词典包 '{}' (词条={}, 中={}, 英={}, 混={})",
                            st.id, st.total_entries, st.zh_entries, st.en_entries, st.mixed_entries
                        );
                        if session.is_active() {
                            session.refresh(engine);
                            print_session_page(session, None, *debug);
                        }
                    }
                    Err(e) => println!("{}", e),
                }
            } else {
                match engine.reload_all_dict_packs() {
                    Ok(cnt) => {
                        println!("已热重载 {} 个文件词典包。", cnt);
                        if session.is_active() {
                            session.refresh(engine);
                            print_session_page(session, None, *debug);
                        }
                    }
                    Err(e) => println!("{}", e),
                }
            }
        }
        ":load" => {
            if let Some(path) = parts.get(1) {
                match EngineConfig::from_file(&PathBuf::from(path)) {
                    Ok(cfg) => {
                        engine.apply_config(cfg);
                        println!("已从 {} 加载配置", path);
                    }
                    Err(e) => println!("{}", e),
                }
            } else {
                println!("用法: :load <文件路径>");
            }
        }
        other => println!("未知命令 '{}'，输入 :help 查看帮助。", other),
    }
    true
}

fn print_prompt(session: &CompositionSession, stdout: &mut io::Stdout) {
    if session.is_active() {
        let committed = session.committed_text();
        let rem = session.remaining_raw();
        if committed.is_empty() {
            print!("zime[{}]> ", rem);
        } else {
            print!("zime[已选:{} | 余:{}]> ", committed, rem);
        }
    } else {
        print!("zime> ");
    }
    let _ = stdout.flush();
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let root = locate_workspace_root();

    let mut config_override: Option<PathBuf> = None;
    let mut zh_dict_override: Option<Vec<String>> = None;
    let mut lm_bin_override: Option<Option<String>> = None;
    let mut scheme_override: Option<String> = None;
    let mut only_override: Option<String> = None;
    let mut profile_override: Option<Option<String>> = None;
    let mut pack_overrides: Vec<String> = Vec::new();
    let mut top_k: usize = 9;
    let mut debug = false;
    let mut inputs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" | "-c" => {
                if i + 1 < args.len() {
                    config_override = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else {
                    eprintln!("--config 需要一个文件路径");
                    return;
                }
            }
            "--zh-dict" => {
                if i + 1 < args.len() {
                    zh_dict_override = Some(
                        args[i + 1]
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect(),
                    );
                    i += 2;
                } else {
                    eprintln!("--zh-dict 需要逗号分隔的词库路径（支持 .tsv 或 Rime .dict.yaml）");
                    return;
                }
            }
            "--lm-bin" => {
                if i + 1 < args.len() {
                    lm_bin_override = Some(Some(args[i + 1].clone()));
                    i += 2;
                } else {
                    eprintln!("--lm-bin 需要模型文件路径");
                    return;
                }
            }
            "--no-lm-bin" => {
                lm_bin_override = Some(None);
                i += 1;
            }
            "--scheme" => {
                if i + 1 < args.len() {
                    scheme_override = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("--scheme 需要方案名称");
                    return;
                }
            }
            "--only" => {
                if i + 1 < args.len() {
                    only_override = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("--only 需要逗号分隔的通道列表");
                    return;
                }
            }
            "--pack" => {
                if i + 1 < args.len() {
                    pack_overrides.push(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("--pack 需要词典包路径（或 id=路径）");
                    return;
                }
            }
            "--profile" => {
                if i + 1 < args.len() {
                    profile_override = Some(Some(args[i + 1].clone()));
                    i += 2;
                } else {
                    eprintln!("--profile 需要画像 JSON 路径（如 data/work.json）");
                    return;
                }
            }
            "--no-profile" | "--memory-profile" => {
                profile_override = Some(None);
                i += 1;
            }
            "--top" | "-k" => {
                if i + 1 < args.len() {
                    top_k = args[i + 1].parse().unwrap_or(9).max(1);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--debug" | "-d" => {
                debug = true;
                i += 1;
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            other => {
                inputs.push(other.to_string());
                i += 1;
            }
        }
    }

    let t_load = Instant::now();
    let mut cfg = match config_override {
        Some(cfg_path) => match EngineConfig::from_file(&cfg_path) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("读取配置失败: {}", err);
                std::process::exit(1);
            }
        },
        None => {
            let default_cfg = root.join("config").join("default_config.json");
            if default_cfg.exists() {
                EngineConfig::from_file(&default_cfg).unwrap_or_else(|_| EngineConfig::default())
            } else {
                EngineConfig::default()
            }
        }
    };
    if let Some(dicts) = zh_dict_override {
        cfg.zh_dicts = dicts;
    }
    if let Some(lm_opt) = lm_bin_override {
        if lm_opt.is_none() {
            cfg.char_lm_bin = None;
        }
        cfg.lm_bin = lm_opt;
    }
    if let Some(prof_opt) = profile_override {
        cfg.user_model.profile_path = prof_opt.unwrap_or_default();
    }

    let mut engine = match ZimeEngine::from_config_in_root(cfg, &root) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("初始化引擎失败: {}", err);
            std::process::exit(1);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    if let Some(scheme) = scheme_override {
        if let Err(e) = engine.set_shuangpin_scheme(&scheme) {
            eprintln!("{}", e);
            std::process::exit(1);
        }
    }

    if let Some(only) = only_override {
        let keep: Vec<ChannelKind> = only
            .split(',')
            .filter_map(ChannelKind::from_name)
            .filter(|&k| k != ChannelKind::Raw)
            .collect();
        engine.set_only_channels(&keep);
    }

    for spec in pack_overrides {
        let (id, path_str) = if let Some((lhs, rhs)) = spec.split_once('=') {
            (lhs.trim().to_string(), rhs.trim().to_string())
        } else {
            let p = PathBuf::from(&spec);
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack")
                .to_string();
            (stem, spec)
        };
        if let Err(e) = engine.load_dict_pack_file(&id, &PathBuf::from(&path_str), None) {
            eprintln!("加载词典包 '{}' 失败: {}", id, e);
            std::process::exit(1);
        }
    }

    // Batch CLI mode when inputs are provided on command line
    if !inputs.is_empty() {
        for input in inputs {
            let t0 = Instant::now();
            let cands = if input.contains("@(") {
                match engine.decode_mixed(&input, top_k) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("坐标解析失败: {}", e);
                        continue;
                    }
                }
            } else {
                engine.decode(&input, top_k)
            };
            let elapsed = t0.elapsed().as_micros();
            print_candidates(&input, &cands, elapsed, debug);
        }
        return;
    }

    // Interactive REPL mode with full CompositionSession (partial commit / single-char / paging)
    let (zh_cnt, jp_cnt, en_cnt) = engine.lexicon_stats();
    let (u_cnt, b_cnt, t_cnt) = engine.lm_stats();
    let (w_mmap, c_mmap) = engine.lm_is_mmap();
    let lex_tag = if engine.lexicon_is_mmap() { "[mmap]" } else { "" };
    let w_tag = if w_mmap { "[mmap]" } else { "" };
    let c_tag = if c_mmap { "[mmap]" } else { "" };
    if let Some((cu, cb, ct)) = engine.char_lm_stats() {
        println!(
            "ZIME-Core 启动完成 ({:.1} ms) | 词库{}: 中文 {} 词, 简拼 {}, 英文 {} | 词3g{}: {}/{}/{} | 字3g{}: {}/{}/{}",
            load_ms, lex_tag, zh_cnt, jp_cnt, en_cnt, w_tag, u_cnt, b_cnt, t_cnt, c_tag, cu, cb, ct
        );
    } else {
        println!(
            "ZIME-Core 启动完成 ({:.1} ms) | 词库{}: 中文 {} 词, 简拼 {}, 英文 {} | 词3g{}: {}/{}/{}",
            load_ms, lex_tag, zh_cnt, jp_cnt, en_cnt, w_tag, u_cnt, b_cnt, t_cnt
        );
    }
    println!("输入字符串直接解码（支持 1-9 部分/单字上屏、>/< 翻页、' 仅看单字），输入 :help 查看帮助。");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = CompositionSession::new(top_k);
    print_prompt(&session, &mut stdout);

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            print_prompt(&session, &mut stdout);
            continue;
        }

        if trimmed.starts_with(':') {
            if !handle_command(trimmed, &mut engine, &mut session, &mut debug) {
                break;
            }
        } else if session.is_active() && matches!(trimmed, ">" | "=" | "]") {
            if session.next_page() {
                print_session_page(&session, None, debug);
            } else {
                println!("已是最后一页。");
            }
        } else if session.is_active() && matches!(trimmed, "<" | "-" | "[") {
            if session.prev_page() {
                print_session_page(&session, None, debug);
            } else {
                println!("已是第一页。");
            }
        } else if session.is_active() && trimmed == "'" {
            let on = session.toggle_single_char_only(&engine);
            println!("候选模式切换为: {}", if on { "仅看单字" } else { "整句+词+单字" });
            print_session_page(&session, None, debug);
        } else if session.is_active()
            && trimmed.len() == 1
            && trimmed
                .chars()
                .next()
                .map(|c| c.is_ascii_digit() && c != '0')
                .unwrap_or(false)
        {
            let slot = (trimmed.as_bytes()[0] - b'0') as usize;
            if slot <= session.current_page_candidates().len() {
                handle_select_slot(slot, &mut session, &mut engine, debug);
            } else {
                println!(
                    "当前页只有 {} 个候选（输入 > 翻页或 :cancel 取消）。",
                    session.current_page_candidates().len()
                );
            }
        } else {
            let t0 = Instant::now();
            match session.start_mixed(trimmed, &engine) {
                Ok(_) => {
                    let elapsed = t0.elapsed().as_micros();
                    print_session_page(&session, Some(elapsed), debug);
                }
                Err(e) => println!("输入解析失败: {}", e),
            }
        }

        print_prompt(&session, &mut stdout);
    }
}
