# ZIME-Core (Phase 1)

无模式混输智能输入法核心引擎（Rust 实现）。长期目标与三层架构详见 [GEMINI.md](GEMINI.md)，阶段开发进度与交接记录见 [PROGRESS.md](PROGRESS.md)。

## 当前阶段能力（Phase 1：纯符号引擎 + 词/字双轨 3-gram + 个性化衰减 + 纠错）

- **六通道无模式混输**：双拼（Shuangpin）、全拼（Quanpin）、简拼（Jianpin）、数字（Number）、英文（English）、符号（Symbol）。
- **完全可配置**：
  - 双拼方案：内置 `xiaohe`（小鹤）、`ziranma`（自然码）、`microsoft`（微软），支持在 JSON 中通过 `custom_shuangpin` 完全自定义声母/韵母/零声母键位。
  - 数字映射：默认 `q=1, w=2, e=3, r=4, t=5, y=6, u=7, i=8, o=9, p=0`，可任意修改。
  - 符号映射：支持字母或非字母键（如 `n -> ，`, `m -> ？`, `; -> [全部符号]`），允许重码并由语言模型在语境中自动消歧。
  - 通道开关与优先级权重：可自由开关任意通道、调节每个通道的计算优先级（如双拼优先、全拼优先、仅保留双拼等）。
- **词级 + 字级双轨 3-gram 解码器**：基于多通道词图（DAG Lattice）+ 双轨历史状态 K-Best Beam Search，兼顾词级搭配与跨词边界消歧。
- **用户词典与个性化时间衰减 LM**：支持热添加中/英文用户词并持久化到 `data/user_profile.json`，上屏记录按指数半衰期（默认 7 天）随时间衰减。
- **键盘纠错与模糊音**：基于 QWERTY 2D 错排键距建模，支持双拼/全拼/英文邻键误触、相邻颠倒、连击去重，以及可开关模糊音（`:fuzzy on`）。

## 词库与大规模真实 3-gram 语料集成

- **词库（雾凇拼音词频）**：默认集成从本机雾凇拼音（`8105.dict.yaml` + `base.dict.yaml`，`freq >= 100`）提取的 `data/rime_ice_zh.tsv`（约 36.8 万词条，带真实大语料词频）与自定义补充词库 `data/zh_lexicon.tsv`。底层采用 `u16` 音节 ID + 扁平 Arena Trie，同时也原生支持直接挂载 Rime `.dict.yaml` 文件（`--zh-dict`）。
- **语言模型（真实百万句词级 3-gram）**：运行时零拷贝 `mmap` 加载 `ZIME3G03` 二进制模型（`data/zh_trigram.bin` / `data/zh_char_trigram.bin`，`u32`/`u16` interned ID，标点一等公民 + `<NUM>`/`<ENG>`/`<SYM>` 词类泛化），离线训练与格式升级工具已完全解耦并迁移至 `zime-packs/scripts/ngram_trainer`。

## 快速运行

```powershell
# 1. 运行自动化测试
cargo test --release

# 2. 离线重新训练或升级 3-gram 二进制模型（已解耦至 zime-packs）
# 请在 ../zime-packs 仓库中运行：
# cargo run --manifest-path scripts/ngram_trainer/Cargo.toml --release --bin train_lm -- --max-mb 350 --min-uni 5 --min-bi 3 --min-tri 3

# 3. 单次命令行解码测试（默认使用雾凇词频 + 真实 3-gram 模型）
cargo run --release -- qwer wpwy nihcnnizdzoufmem "nihc;nizdzoufme;" wusspbyb womfquiihogo jbtmtmqivfhcnwomfqugsyrwjba

# 4. 对比旧手工小语料 vs 新百万句真实语料
cargo run --release -- --no-lm-bin niycqunalim womdleyitddmnc "niycufme;"
cargo run --release -- niycqunalim womdleyitddmnc "niycufme;"

# 5. 查看详细分段与得分拆解
cargo run --release -- --debug nihcnnizdzoufmem

# 6. 进入交互式命令行（支持实时 :toggle / :weight / :scheme / :symbol / :only / :debug 等）
cargo run --release
```
