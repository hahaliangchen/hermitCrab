# 会话改动文件记录：第十一至十八轮（2026-12-16）

> **状态声明**：本文件为 `main` 分支相对 `origin/main` 基线 `005ca07` 的文件级改动与归档索引，覆盖第十一至十八轮（共 **7** 个提交：6 个既有本地提交 + 本次 B68/B69 收口提交）。**当前仍处于 `AGENTS.md §0` 停训阶段，结构基线未冻结，正式训练、正式续训与正式五种子评测均保持禁止。** 唯一闭环事实来源与验收清单仍为 [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md) 与 [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)。

## 1. 范围与总览

- **日期**：2026-12-16
- **分支与远端**：`main` → `origin`（`https://github.com/hahaliangchen/hermitCrab.git`）
- **基线提交**：`005ca07`（本次推送前 `origin/main`）
- **本次推送提交数**：`7` 个（`9a67ab0`、`889aaaf`、`6abaa40`、`2d66ed7`、`8a34a23`、`65b81fa`，以及本文件所在的第 7 个提交）
- **累计涉及仓库文件**：`26` 个修改文件（净变更 `+3,315 / -383`）+ `1` 个新增文件（本记录文档）= **`27` 个去重文件**
- **本次提交涉及文件**：`18` 个修改文件（`+416 / -86`）+ `1` 个新增文件（本记录文档）= **`19` 个文件**
- **明确未纳入提交的本地目录**：`.codex-workspace-mcp/`、`.quickagent/`、`tools/`（见第 6 节）

---

## 2. 本次提交文件清单（第十七至十八轮：B68 / B69，共 19 文件）

本次提交基于 `65b81fa`，收口第十七轮（L1–L4 零泄漏阶梯语料诊断，仅文档入库、语料与临时钩子留存 `scratch/`）与第十八轮（B68 彻底清除 `MAX_SLOTS = 27`、B69 闭合分支意图筛句）。

### 2.1 B68：彻底移除 `MAX_SLOTS = 27` 与 `Matrix81Workbench`（13 个 Rust 文件）

> `hermitcrab_rs/src/real_recursive_flywheel*` 内已彻底清除全部 `MAX_SLOTS` 与 `Matrix81Workbench` 引用，**未替换为任何新的写死槽位上限**；3 个独立旧模拟器（`matrix81_learning_sim.rs`、`deep_multihop_qa_sim.rs`、`qa_reasoning_sim.rs`）保持未动。

| # | 文件 | 变更行 | 核心改动说明 |
| :-: | :--- | :---: | :--- |
| 1 | [real_recursive_flywheel.rs](../hermitcrab_rs/src/real_recursive_flywheel.rs#L44) | `+203 / -10` | 删除 `const MAX_SLOTS: usize = 27` 与 `Matrix81Workbench` 导入；新增 `DynamicWorkbench`（`weights: Vec<Vec<f64>>`，按 `(active_slots * 3) × (active_slots * 3)` 动态分配，保留等价 API 与算术）；`ordered_frame` 局部窗口改用 `LOCAL_CONTEXT_WINDOW = 27`（仅作窗口半径，不设拒收上限）；`max_w2` 改为 `18` 消除下溢风险。 |
| 2 | [self_explanation.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs) | `+3 / -7` | 改用 `DynamicWorkbench`，移除 `if n > MAX_SLOTS` 拒收，`h` 由 `[0.0; 81]` 改为 `vec![0.0; n * 3]`。 |
| 3 | [events.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) | `+3 / -7` | 改用 `DynamicWorkbench`，`errors` 改为 `vec![0.; targets.len()]`，移除 `t.len() > MAX_SLOTS` 校验。 |
| 4 | [fusion.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/fusion.rs) | `+4 / -5` | `Pass.scores` 改为 `Vec<f64>`，`backward` 接收 `errors: &[f64]`，同步单测断言。 |
| 5 | [independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) | `+19 / -15` | 改用 `DynamicWorkbench`，移除全部 6 处 `tokens.len() > MAX_SLOTS \|\|` 拒收；更新 `replay_preserves_each_occurrence_and_room_even_beyond_training_width` 单测覆盖 `27` 与 `64` 槽。 |
| 6 | [known.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known.rs) | `+0 / -3` | 移除 `t.len() > MAX_SLOTS` 拒收。 |
| 7 | [converge.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge.rs) | `+8 / -11` | `Decoder` 由按 `27` 分页的 `Vec<Matrix81Workbench>` 简化为 `O(N)` `blocks: Vec<Matrix>`。 |
| 8 | [conflict.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict.rs) | `+1 / -4` | 同步回滚语句为 `self.decoder.blocks[d] = old;`。 |
| 9 | [feedback.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict/cycle/feedback.rs) | `+1 / -1` | 同步单测写入 `decoder.blocks[i][0][0] = x;`。 |
| 10 | [recovery.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/recovery.rs) | `+2 / -1` | 将随机探测起点数独立为局部常量 `RANDOM_STARTS = 27`（仅控制探测采样数，保持 RNG 序列）。 |
| 11 | [course.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs) | `+1 / -1` | 移除 `\|\| len > MAX_SLOTS`（保留 `len == 0`）。 |
| 12 | [grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) | `+2 / -6` | `pair_in_stats` 移除 `\|\| words.len() > MAX_SLOTS`（保留 `words.is_empty()`）。 |
| 13 | [reread.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs) | `+6 / -11` | 移除 `Layout::expand` 中的 `> MAX_SLOTS` 截断上限；更新单测为 `expand_grows_past_27_slots_without_truncating`。 |

### 2.2 B69：闭合 `assembly` 分支意图筛句（2 个 Rust 文件）

| # | 文件 | 变更行 | 核心改动说明 |
| :-: | :--- | :---: | :--- |
| 14 | [assembly.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly.rs#L91) | `+16 / -0` | 新增 `Trace::covers_all_roots(&self, bits: &[bool]) -> bool`，复用闭合 `root_mismatch` 不变量（含 `.get()` 边界保护），防止收窄时丢弃 2 跳桥接前提句。 |
| 15 | [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L446) | `+49 / -4` | 新增 `narrow_closed_assembly` 并接入 `Cost::route_answer`（覆盖 5 处调用点）：仅当 `covers_roots` 为真、`chosen` 为 `asm_bits` 非空子集且 `base_chosen == chosen` 时收窄，否则保留完整 `asm_bits`。 |

### 2.3 测试与文档（4 个文件）

| # | 文件 | 变更行 | 核心改动说明 |
| :-: | :--- | :---: | :--- |
| 16 | [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs#L1530) | `+42 / -0` | 新增零 `Book::open` 回归测试 `b68_dynamic_workbench_and_b69_assembly_narrowing_guards`（验证 `DynamicWorkbench` `64`/`128` 槽训练/挖掘/冻结槽/重置，以及 `narrow_closed_assembly` 8 组守卫分支含 `covers_all_roots == false`）。 |
| 17 | [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md) | `+52 / -0` | 堵点台账新增 `B68`、`B69`（`🟡 已修待独立复审`）；`§5` 补入第十七轮（L1–L4 阶梯与漏斗）与第十八轮（B68/B69 与扩容对照）。 |
| 18 | [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md) | `+4 / -0` | 补入 `[x]` `B68` 与 `[x]` `B69` 验收条目。 |
| 19 | [SESSION_20261216_ROUNDS11_18_FILE_LOG.md](SESSION_20261216_ROUNDS11_18_FILE_LOG.md) | 新增 | 本改动文件与归档索引文档。 |

---

## 3. 前置 6 个待推送提交明细（`005ca07..65b81fa`）

### 3.1 `9a67ab0`（2026-12-16 10:53）— 第十一轮 / 十一轮续：B62 与 `v6b` 体检 A/B/C

- **提交主题**：`fix(hermitcrab): 修复 B62 词位级唤醒与跨轮去重，补充 v6b 体检 A/B/C 与新方向口径`
- **概要**：收紧唤醒至词位级 `RereadSplit` 及 `!hop1_verified` 刚验前提；仅置顶 `Woken` 边；新增词位级冲突记录与跨轮去重；`seed 31` `v5 → v6b` 完全同槽重跑 `1,947 → 177`（`-90.9%`）、唤醒 `3,817 → 296`（`-92.2%`）、启蒙跨篇沉淀 `6 → 9`；并发单测 `43/43`、单线程 `30/30`；同步 `v6b` 只读体检 A/B/C（登记 B63/B64），术语收敛为「空间拼装」，`§0.2` 补入「关系共享、证明独立」与反事实屏蔽残余原则。
- **改动文件（7 文件，`+770 / -184`）**：
  - [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md)（`+64 / -4`）
  - [SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md](SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md)（`+5 / -3`）
  - [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)（`+5 / -2`）
  - [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)（`+424 / -141`）
  - [workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)（`+44 / -24`）
  - [tests.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs)（`+48 / -10`）
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)（`+180 / -0`）

### 3.2 `889aaaf`（2026-12-16 13:24）— 第十二轮：B61 阶段一「关系共享，证明独立」

- **提交主题**：`fix(hermitcrab): 实现 B61 阶段一关系共享端口去重、边校验缓存与报告去重`
- **概要**：实现精确 `PortClass` 共享下游 `M2` 计算、批次边证据校验缓存与报告同边去重，不删除任意 `Consolidated` 证明节点；`v6b → v7` 180 题答案 `0` 差异。
- **改动文件（4 文件，`+393 / -32`）**：
  - [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md)（`+33 / -1`）
  - [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)（`+2 / -1`）
  - [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)（`+207 / -30`）
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)（`+151 / -0`）

### 3.3 `6abaa40`（2026-12-16 13:53）— 第十三轮：`§0.2` 分轨早停与深度感知显著门控

- **提交主题**：`feat(hermitcrab): 实现 §0.2 答题/学习分轨早停、深度感知显著门控与反事实低残余停机`
- **概要**：实现答题/学习分轨早停、深度感知显著门控与反事实低残余停机；`v7 → v9c` 暂停数 `131 → 37`、检查次数 `189.2M → 27.5M`。
- **改动文件（7 文件，`+640 / -10`）**：
  - [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md)（`+38 / -0`）
  - [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)（`+3 / -1`）
  - [grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs)（`+2 / -0`）
  - [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)（`+2 / -1`）
  - [inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs)（`+3 / -1`）
  - [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)（`+393 / -7`）
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)（`+199 / -0`）

### 3.4 `2d66ed7`（2026-12-16 15:01）— 第十三轮续 / 第十四轮：B65 修复与 B61 语义验证

- **提交主题**：`fix(hermitcrab): 修复 B65 零范数鞍点早停、补强 B61 语义验证并记录 B64 实验`
- **概要**：`fit_composite` 将 `(|nq - 1.0|, |nk - 1.0|)` 与 `is_finite` 纳入早停残差 `worst`，并以无原点鞍点的单位球梯度 `unit_sphere_grad` 替换旧梯度；`P#/PV#` 最大步数调至 `360`（收敛即早停）。`seed 31` 全部 `162` 间房 `dropped_words 60 → 0`、`global_norm [1.053e-12, 1.082] → [0.9686, 1.0286]`、`out_of_098 75 → 3`、`out_of_090 0`、`bad_align 0`。补强 B61 多根/异见证/撤销/恢复验证；记录 B64a/B64b 单因素实验（补丁已归档未合入）。
- **改动文件（5 文件，`+540 / -19`）**：
  - [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md)（`+43 / -2`）
  - [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)（`+6 / -4`）
  - [chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs)（`+199 / -11`）
  - [blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs)（`+2 / -2`）
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)（`+290 / -0`）

### 3.5 `8a34a23`（2026-12-16 15:26）— 第十五轮：B59 / B63 修复与 `Book::qk_cache`

- **提交主题**：`fix(hermitcrab): 修复 B59/B63、新增 Book::qk_cache 零差缓存并记录 B64a 校准实验`
- **概要**：B59 在 `directed_reread` 暂停且 `assembly` 干净无权威冲突时经 `route_answer` 返回 `Completed`；B63 使零进展轮落入 `§0.2` 早停判据；`Book::qk_cache` 实现零语义差异加速（`v11 == v11c` 逐字节一致，耗时 `43.26s → 17.74s`，`-59.0%`）。`v10 → v11` 零 `OK→WRONG`/`OK→PAUSED`，`换位 0/0(P4) → 4/4(P0)`、`ALL 101/126(W=25,P=54) → 112/138(W=26,P=42)`、`total_actual_checks 45,282,449 → 35,219,354`（`-22.2%`）；定向单测 `71/71`（`1 ignored`）、单线程 `34/34`。B64a 软带校准实验（`b64c2`）因 `verification_checks` 升至 `2.89×`（`33.7M → 97.5M`）且一年级沉淀仍为 `0`，归档未合入。
- **改动文件（7 文件，`+384 / -64`）**：
  - [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md)（`+36 / -3`）
  - [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)（`+5 / -3`）
  - [blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs)（`+81 / -22`）
  - [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)（`+39 / -4`）
  - [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)（`+51 / -32`）
  - [tests.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs)（`+39 / -0`）
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)（`+133 / -0`）

### 3.6 `65b81fa`（2026-12-16 16:25）— 第十六轮：B67 冻结继承与 B66 / `life` 实验

- **提交主题**：`fix(hermitcrab): 修复 B67 阶段二 ConsolidatedBank 冻结继承并记录 B66/life 实验`
- **概要**：新增 `ConsolidatedBank::merge_inherited`（`consolidate.rs:1648`，仅追加保留阶段一条目 `0..inh_n` 原样不改并去重重编号），`Model::fit_directed` 在隔离 `&empty_bank` 收集阶段二见证后合并；固化单测 `m4::b67_merge_inherited_preserves_frozen_entries_and_dedups`（`m4.rs:1463`）。`seed 31` `b66_base → b67_only` 耗时 `17.42s → 17.49s`（`+0.07s`）、阶段二 `10 个 (继承 10 新增 0)`、`180` 题 `0` 差异；定向单测 `72/72`（`1 ignored`）、单线程 `35/35`。B66 召回侧跨通道放宽因 `consolidated_hits` 激增 `4,344 → 57,168 (13.2×) / 105,216 (24.2×)` 且一年级与 `life` 均保持 `pairs=0, entries=0`，全部还原归档。
- **改动文件（5 文件，`+190 / -6`）**：
  - [HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md)（`+31 / -0`）
  - [STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md)（`+3 / -0`）
  - [consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs#L1648)（`+59 / -0`）
  - [inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs)（`+30 / -6`）
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs#L1463)（`+67 / -0`）

---

## 4. 全量去重文件总索引（`005ca07..main`，共 27 文件）

| # | 文件路径 | 涉及提交 / 议题 | 累计净变更 | 角色 |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [docs/HERMITCRAB_CLOSED_LOOP_SPEC.md](HERMITCRAB_CLOSED_LOOP_SPEC.md) | 全部 7 提交（R11–R18） | `+292 / -5` | 唯一闭环规格、堵点台账与各轮实验记录 |
| 2 | [docs/STRUCTURE_FIRST_REIMPLEMENTATION.md](STRUCTURE_FIRST_REIMPLEMENTATION.md) | 全部 7 提交（R11–R18） | `+20 / -3` | 重实现与结构验收清单 |
| 3 | [docs/SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md](SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md) | `9a67ab0`（R11） | `+5 / -3` | 术语收敛为「空间拼装」 |
| 4 | [docs/SESSION_20261216_ROUNDS11_18_FILE_LOG.md](SESSION_20261216_ROUNDS11_18_FILE_LOG.md) | 本提交（R11–R18） | 新增 | 本会话文件级改动与归档索引 |
| 5 | [hermitcrab_rs/src/real_recursive_flywheel.rs](../hermitcrab_rs/src/real_recursive_flywheel.rs) | 本提交（B68） | `+203 / -10` | `DynamicWorkbench` 替代 `MAX_SLOTS=27` / `Matrix81Workbench` |
| 6 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs) | 本提交（B68） | `+3 / -7` | 动态工作台与动态 `h` 向量 |
| 7 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) | 本提交（B68） | `+3 / -7` | 动态工作台与 `errors` 向量 |
| 8 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs) | `2d66ed7`、`8a34a23`（B65 / 缓存） | `+81 / -22` | `P#/PV#` `360` 步预算与 `Book::qk_cache` 零差缓存 |
| 9 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs) | `2d66ed7`（B65） | `+199 / -11` | `fit_composite` 范数早停与 `unit_sphere_grad` |
| 10 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/fusion.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/fusion.rs) | 本提交（B68） | `+4 / -5` | `Pass.scores` 与 `backward` 切片动态化 |
| 11 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) | `6abaa40`、本提交（§0.2 / B68） | `+4 / -6` | 分轨早停透传与移除 `pair_in_stats` `> MAX_SLOTS` |
| 12 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) | `6abaa40`、`8a34a23`、本提交（§0.2 / B59 / B69） | `+89 / -8` | 分轨透传、B59 干净闭合返回、`narrow_closed_assembly` |
| 13 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly.rs) | 本提交（B69） | `+16 / -0` | `Trace::covers_all_roots` 问句根词覆盖守卫 |
| 14 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs) | `6abaa40`、`65b81fa`（§0.2 / B67） | `+33 / -7` | 分轨透传与 `fit_directed` 合并冻结沉淀库 |
| 15 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs) | `65b81fa`（B67） | `+59 / -0` | `ConsolidatedBank::merge_inherited` 仅追加合并 |
| 16 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) | `9a67ab0`、`889aaaf`、`6abaa40`、`8a34a23`（B62 / B61 / §0.2 / B59 / B63） | `+1073 / -208` | 词位唤醒去重、`PortClass` 共享与校验缓存、早停门控、零进展落入早停 |
| 17 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs) | `9a67ab0`（B62） | `+44 / -24` | 工作台唤醒状态与剪枝状态等价辅助 |
| 18 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs) | 本提交（B68） | `+6 / -11` | 移除 `Layout::expand` `> MAX_SLOTS` 截断并更新单测 |
| 19 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) | 本提交（B68） | `+19 / -15` | 移除 6 处 `> MAX_SLOTS` 拒收并更新 64 槽单测 |
| 20 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known.rs) | 本提交（B68） | `+0 / -3` | 移除 `> MAX_SLOTS` 拒收 |
| 21 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge.rs) | 本提交（B68） | `+8 / -11` | `Decoder` 改为 `O(N)` `blocks: Vec<Matrix>` |
| 22 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict.rs) | 本提交（B68） | `+1 / -4` | 同步 `decoder.blocks` 回滚 |
| 23 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict/cycle/feedback.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict/cycle/feedback.rs) | 本提交（B68） | `+1 / -1` | 同步 `decoder.blocks` 单测 |
| 24 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/recovery.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/recovery.rs) | 本提交（B68） | `+2 / -1` | 探测起点数独立为局部 `RANDOM_STARTS = 27` |
| 25 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs) | 本提交（B68） | `+1 / -1` | 移除 `> MAX_SLOTS` 拒收 |
| 26 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs) | `9a67ab0`、`8a34a23`（B62 / B59 / B63） | `+87 / -10` | 推理主链集成回归测试 |
| 27 | [hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs) | 全部 7 提交 | `+1062 / -0` | B62/B61/§0.2/B65/B59/B63/B67/B68/B69 零 `Book::open` 与探针单测 |

---

## 5. 仓库外实验归档索引（会话 `scratch/`，未入 Git）

以下临时实验补丁、分析脚本、零泄漏阶梯语料与日志均保存在本机对话 `scratch/` 目录（`~/.gemini/antigravity/brain/476f114f-463e-4666-ba34-b83f811a14d6/scratch/`，当前总计约 `8.8G`），**未写入仓库、未提交到 Git**；所有临时实验补丁在跑完后均已从工作区还原。

- **补丁文件（7 份）**：
  - `b64_exp_tmp.patch`（`28K`）：第十四轮 B64a/B64b 单因素对照临时补丁（未合入）。
  - `b64a_cal_exp_tmp.patch`（`17K`）：第十五轮 B64a 软带校准实验临时补丁（未合入）。
  - `b66_b67_exp_tmp.patch`（`26K`）：第十六轮 B66 召回侧跨通道放宽与 B67 联合实验临时补丁（B66 已淘汰还原，仅 B67 洁净版入库）。
  - `ladder_hook_tmp.patch`（`9.3K`）：第十七/十八轮阶梯语料加载与逐篇漏斗统计的临时环境变量钩子（已 `git apply -R` 还原）。
  - `b65_clean.patch`（`14K`）、`b59_b63_clean.patch`（`22K`）：对应轮次已合入提交的洁净补丁备份。
  - `b68_b69_clean.patch`（`59K`）：第十八轮补丁快照（**注意**：生成于 `16:56`，早于最终补加的 `Trace::covers_all_roots` 守卫；以 Git 提交为准）。
- **阶梯语料与生成脚本（零泄漏校验 `LEAK=0`，不改动仓库 `data/grade1_qa/`）**：
  - `build_ladder.py`（`33K`）
  - `ladder/`（9 个子目录）：`L0_life`、`L1`、`L1b`、`L1b_9`、`L2`、`L3`、`L3_28`、`L4`、`P_L3_L4`
- **分析脚本（9 个 `.py`）**：
  - `analyze_trace.py`、`audit_v6b.py`、`analyze_rooms.py`、`compare_v7.py`、`analyze_step3_dist.py`、`compare_step3_ab.py`、`analyze_b64.py`、`compare_answers.py`、`analyze_b64_exp.py`
- **日志与辅助产物**：
  - `b64_probe_seed31.json`、`b66_base_vs_v11.diff`（`0` 字节）、`b68_vs_65b81fa.diff`（`0` 字节）、`hermitcrab_v10`（`22M` 临时二进制快照），以及 `v5..v11c`、`b64*`、`b66_*`、`b67_only`、`life_*`、`lad_*`、`b68_*`、`room_audit_seed31`、`step3_residual_probe`、`*_build.log`、`ladder_check.log`。

---

## 6. 明确排除的本地未跟踪目录

以下目录为本机工具链或可视化草稿，**刻意未暂存、未修改、未提交**：

- `.codex-workspace-mcp/`（本地 MCP 进程状态与 `codex_state.db`）
- `.quickagent/`（QuickAgent 本地蓝图缓存）
- `tools/`（含 `tools/viz_3d.html`）

---

## 7. 验证结论与待办边界

### 7.1 本次提交（18 修改文件）已完成的验证

- **残留与格式检查**：`grep -rn "MAX_SLOTS\|Matrix81Workbench\|HERMITCRAB_STAGE1\|HERMITCRAB_LADDER\|LADDER_STAGE" hermitcrab_rs/src/real_recursive_flywheel*` 返回空；`git diff --check` 通过。
- **Debug 单测（在补齐 `Trace::covers_all_roots` 之后执行）**：
  - 并发定向套件（`fusion/chunks/blocks/assembly/reread/no_learn_probes/seminar/minimal_pre_pairing_exclusion/independent/known/grade1_qa/self_explanation/events`，跳过 `classroom_feedback_reaches_memory`）：**`134 passed; 0 failed; 3 ignored`**（`13.26s`，`15` 条既有告警）。
  - 单线程 `no_learn_probes::`：**`36 passed; 0 failed`**（`0.52s`，`15` 条既有告警）。
- **Release `seed 31` 扩容对照（补加 `Trace::covers_all_roots` 之前、临时叠加 `ladder_hook_tmp.patch` 执行，跑完已还原）**：
  - `C0_g1`（`17.23s`，`rc=0`）：与 `65b81fa` 基线逐字节 `IDENTICAL`（`换位 4/4`）。
  - `L3_28`（`18.24s`，`rc=0`）：原 28 槽超长问句不再截断，`wit=32(9p), ent=3`，`训 29/29(P19), 测 2/6(P10)`。
  - `L1b`（`7.69s`，`rc=0`）：原 `37 > 27` 崩溃恢复通过，`wit=111(4p), grp=71, sgl=71, pair=0, ent=0`，`训 30/30(P18), 测 2/11(P5)`；`L1b_g1`（`17.96s`）`S2 wit=5(4p), ent=0`。
  - `PL34_g1`（`primer+L3+L4` 36 篇 / 144 训题，`103.65s`，`rc=0`）：原 `44 > 27` 崩溃恢复通过，`S1 发现集通过=260, 141/144, wit=115(11p), ent=10, 下潜全对 6/6`；`S2 D×D` 初值损失 `5.46 (62/64)`、`wit=2(2p)`、继承 `10`。
  - `L4`（`5.55s`，`rc=0`）：B69 使训练 `下潜全对 0/8 → 8/8`、`整题 27/35 → 35/35`（`测 4/15(P1)`）。
- **过时产物提示**：本机 `hermitcrab_rs/target/release/hermitcrab_rs` 仍为补加 `Trace::covers_all_roots` 之前（且含临时阶梯钩子）的构建产物，待下次 `cargo build --release` 自动重编，届时顺带在 `--release` 下复验 `L1b_g1`/`PL34_g1` 的 `换位` 题（此前因 2 题丢失 2 跳桥接前提 `小燕在方池边。` 为 `2/4`，已补 `covers_all_roots` 并通过单测）。

### 7.2 后续待决项

1. **B64 / B66**：均已做单因素实验并归档未合入，待后续与 `DualDynamicAttn` 权重共享 / `P#` 去秩 1 统筹设计。
2. **代词回指与零字面同义桥**：`L4` 留出题 `它` `0/3`、`他/她` `1/4`、纯零字面改写问 `0/4` 尚未打通。
3. **高见证但全单组现象**：`L1b` 已产出 `wit=111(4p)` 却 `grp=71, sgl=71, pair=0, ent=0`。
4. **高 OOV 退化**：`L1`（`q_oov=19.1%`）留出题 `1/10`，对比 `primer`（`q_oov=5.4%`）`12/15`。
5. **独立复审与基线冻结**：`B61`、`B62`、`B63`、`B65`、`B67`、`B68`、`B69` 等均为 `🟡 已修待独立复审`；未冻结基线且未获项目负责人明确许可前，不启动正式训练与正式评测。
