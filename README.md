# ZIME-Core

无模式混输智能输入法核心引擎（Rust 实现）。无需切换中/英/数/符号/双拼/全拼/简拼模式，在同一按键流中自动融合解码并输出目标文本。

## 核心特性

- **六通道无模式混输**：双拼（Shuangpin）、全拼（Quanpin）、简拼（Jianpin）、数字（Number）、英文（English）、符号（Symbol）。
- **完全可配置**：
  - 双拼方案：内置 `xiaohe`（小鹤）、`ziranma`（自然码）、`microsoft`（微软），支持在 JSON 中通过 `custom_shuangpin` 完全自定义声母/韵母/零声母键位。
  - 数字映射：默认 `q=1, w=2, e=3, r=4, t=5, y=6, u=7, i=8, o=9, p=0`，可任意修改。
  - 符号映射：支持字母或非字母键（如 `n -> ，`, `m -> ？`, `; -> [全部符号]`），允许重码并由语言模型在语境中自动消歧。
  - 通道开关与优先级权重：可自由开关任意通道、调节每个通道的计算优先级（如双拼优先、全拼优先、仅保留双拼等）。
- **词级 + 字级双轨 3-gram 解码器**：基于多通道词图（DAG Lattice）+ 双轨历史状态 K-Best Beam Search，兼顾词级搭配与跨词边界消歧。
- **上下文感知解码**：支持结合光标前后文与页面热词/文档索引进行动态候选加权与中英数混排消歧。
- **用户词典与个性化时间衰减 LM**：支持热添加中/英文用户词并持久化到 `data/user_profile.json`，上屏记录按指数半衰期（默认 7 天）随时间衰减。
- **键盘纠错、模糊音与多布局支持**：基于空间键距建模，支持 QWERTY / 九键 / 自定义布局、邻键误触、相邻颠倒、连击去重，以及可开关模糊音（`:fuzzy on`）。
- **扩展词库包与后处理增强**：支持热插拔领域词库包（Dict Pack）、Emoji 候选增强与繁简转换。

## 词库与语言模型

- **词库**：支持加载雾凇拼音（Rime Ice，基于 `8105.dict.yaml` + `base.dict.yaml` 提取的 `data/rime_ice_zh.tsv`）与内置补充词库 `data/zh_lexicon.tsv`。底层采用 `u16` 音节 ID + 扁平 Arena Trie，并原生支持直接挂载 Rime `.dict.yaml` 文件（`--zh-dict`）。
- **语言模型（3-gram）**：运行时零拷贝 `mmap` 加载 `ZIME3G03` 二进制模型（`data/zh_trigram.bin` / `data/zh_char_trigram.bin`，`u32`/`u16` interned ID，标点一等公民 + `<NUM>`/`<ENG>`/`<SYM>` 词类泛化）。外部大词库与二进制语言模型包及离线训练工具由独立的 `zime-packs` 仓库维护与分发。

## 快速运行

```powershell
# 1. 运行自动化测试
cargo test --release

# 2. 离线重新训练或升级 3-gram 二进制模型（工具位于 zime-packs 仓库）
# 在 zime-packs 仓库根目录运行：
# cargo run --manifest-path scripts/ngram_trainer/Cargo.toml --release --bin train_lm -- --max-mb 350 --min-uni 5 --min-bi 3 --min-tri 3

# 3. 单次命令行解码测试
cargo run --release -- qwer wpwy nihcnnizdzoufmem "nihc;nizdzoufme;" wusspbyb womfquiihogo jbtmtmqivfhcnwomfqugsyrwjba

# 4. 对比内置基础语料 vs 二进制 3-gram 语言模型
cargo run --release -- --no-lm-bin niycqunalim womdleyitddmnc "niycufme;"
cargo run --release -- niycqunalim womdleyitddmnc "niycufme;"

# 5. 查看详细分段与得分拆解
cargo run --release -- --debug nihcnnizdzoufmem

# 6. 进入交互式命令行（支持实时 :toggle / :weight / :scheme / :symbol / :only / :debug 等）
cargo run --release
```
