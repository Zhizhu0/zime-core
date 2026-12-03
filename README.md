# ZIME-Core

无模式混输智能输入法核心引擎（Rust 实现）。无需切换中/英/数/符号/双拼/全拼/简拼模式，在同一按键流中自动融合解码并输出目标文本。

> **架构分层说明（Pack-First）**：`zime-core` 专注于纯解码算法、词图构建、语言模型推理与上下文感知能力；完整的双拼方案、数字/符号/Emoji 映射、空间键盘布局（含九键 T9）、大规模词库与预训练 3-gram 二进制语言模型均由独立的 `zime-packs` 仓库维护与分发。生产宿主（如 `zime4windows`）推荐通过 `EngineConfig::empty()` 初始化引擎并按需挂载 `zime-packs` 资源；`EngineConfig::default()` 仅保留最小内置回退方案（`xiaohe` / `ziranma` / `microsoft`、`qwerty` / `mobile` 与内置演示小词库），用于脱离外部包直接运行核心单测与 CLI 验证。

## 核心特性

- **六通道无模式混输**：双拼（Shuangpin）、全拼（Quanpin）、简拼（Jianpin）、数字（Number）、英文（English）、符号（Symbol）。
- **完全可配置**：
  - 双拼方案：支持通过 JSON（`custom_shuangpin` 或挂载 `zime-packs/shuangpin/*.json`）自定义任意声母/韵母/零声母键位；核心库内同时保留 `xiaohe`、`ziranma`、`microsoft` 三个最小默认回退定义供离线单测使用。
  - 数字映射：支持通过 `number_map` 自定义任意按键到数字的映射（核心默认回退配置为 `q=1..p=0`），也可按需清空或关闭。
  - 符号映射：支持字母或非字母键（如 `n -> ，`, `m -> ？`, `; -> [全部符号]`），允许重码并由语言模型在语境中自动消歧。
  - 通道开关与优先级权重：可自由开关任意通道、调节每个通道的计算优先级（如双拼优先、全拼优先、仅保留双拼等）。
- **词级 + 字级双轨 3-gram 解码器**：基于多通道词图（DAG Lattice）+ 双轨历史状态 K-Best Beam Search，兼顾词级搭配与跨词边界消歧。
- **上下文感知解码**：支持结合光标前后文与页面热词/文档索引进行动态候选加权、动态简拼索引与中英数混排消歧，并内置单向繁转简（T2S）上下文归一化以兼容繁体屏幕/历史文本。
- **用户词典与个性化时间衰减 LM**：支持热添加中/英文用户词并持久化到 `data/user_profile.json`，上屏记录按指数半衰期（默认 7 天）随时间衰减。
- **键盘纠错、模糊音与多布局支持**：基于空间键距与键组（`key_groups`）建模，支持内置 `qwerty` / `mobile` 回退布局及通过 `custom_layout` 加载九键（如 `zime-packs/layouts/t9_numpad.json`）等自定义布局；支持邻键误触、相邻颠倒、连击去重及可开关模糊音（`:fuzzy on`）。
- **扩展词库包与后处理增强**：支持热插拔领域词库包（Dict Pack）与 Emoji 候选增强。

## 词库与语言模型

- **随仓库附带的最小验证数据**：仓库仅跟踪用于核心单测与 CLI 演示的轻量数据文件（`config/default_config.json`、`data/corpus.txt`、`data/zh_lexicon.tsv`、`data/en_lexicon.tsv`）。
- **外部大词库（需从 `zime-packs` 获取）**：引擎原生支持加载雾凇拼音等大规模词库（TSV / Rime `.dict.yaml`，通过 `--zh-dict` 或 `EngineConfig.zh_dicts` 挂载），并在本地自动编译零拷贝 `.zlex` 缓存。底层采用 `u16` 音节 ID + 扁平 Arena Trie。
- **语言模型（3-gram，需从 `zime-packs` Releases 获取）**：运行时零拷贝 `mmap` 加载 `ZIME3G03` 二进制模型（`zh_trigram.bin` / `zh_char_trigram.bin`，`u32`/`u16` interned ID，标点一等公民 + `<NUM>`/`<ENG>`/`<SYM>` 词类泛化）。预训练二进制模型与离线训练工具均由 `zime-packs` 仓库维护与分发；未放置二进制模型时，CLI 会自动回退到仓库自带的 `data/corpus.txt` 迷你语料。

## 快速运行

```powershell
# 1. 运行自动化测试（仅使用仓库自带轻量数据即可通过；若本地已放置 zime-packs 大词库与二进制 LM 也会自动覆盖验证）
cargo test --release

# 2. 离线重新训练或升级 3-gram 二进制模型（工具位于 zime-packs 仓库）
# 在 zime-packs 仓库根目录运行：
# cargo run --manifest-path scripts/ngram_trainer/Cargo.toml --release --bin train_lm -- --max-mb 350 --min-uni 5 --min-bi 3 --min-tri 3

# 3. 单次命令行解码测试
cargo run --release -- qwer wpwy nihcnnizdzoufmem "nihc;nizdzoufme;" wusspbyb womfquiihogo jbtmtmqivfhcnwomfqugsyrwjba

# 4. 对比内置基础语料 vs 二进制 3-gram 语言模型（需先将 zime-packs Releases 中的 zh_trigram.bin / zh_char_trigram.bin 放入 data/）
cargo run --release -- --no-lm-bin niycqunalim womdleyitddmnc "niycufme;"
cargo run --release -- niycqunalim womdleyitddmnc "niycufme;"

# 5. 查看详细分段与得分拆解
cargo run --release -- --debug nihcnnizdzoufmem

# 6. 进入交互式命令行（支持实时 :toggle / :weight / :scheme / :symbol / :only / :debug 等）
cargo run --release
```
