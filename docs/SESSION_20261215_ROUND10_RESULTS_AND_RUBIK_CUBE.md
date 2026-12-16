# 2026-12-15 纪要：第十轮闭环修复与 `seed 31` 隔离实跑结果 & 关系空间「魔方」构想讨论

> **状态声明**：当前仍严格遵守 [`AGENTS.md §0`](../AGENTS.md) —— **继续禁止正式训练、正式续训与正式五种子评测，尚未冻结结构基线**；本文记录的 Rust 实验均为纯内存、单种子（`seed 31`）、不落盘至仓库的小规模隔离研究实验，M2/M3 为独立 Python/NumPy 合成数学模拟。结论边界以唯一事实来源 [`HERMITCRAB_CLOSED_LOOP_SPEC.md`](HERMITCRAB_CLOSED_LOOP_SPEC.md) 为准。

---

## 目录

- [一、背景与本轮总判断](#一背景与本轮总判断)
- [二、第十轮修复与 `seed 31` 隔离实跑结果](#二第十轮修复与-seed-31-隔离实跑结果)
  - [2.1 已修复的堵点清单（B51–B58、B60）](#21-已修复的堵点清单b51b58b60)
  - [2.2 `seed 31` `--directed-reread` 前后演进（v1 → v5）](#22-seed-31---directed-reread-前后演进v1--v5)
  - [2.3 同 `seed 31` 单因素对照（`--assemble` / `--infer-relations`）](#23-同-seed-31-单因素对照--assemble----infer-relations)
  - [2.4 自动化验证结果与诚实边界](#24-自动化验证结果与诚实边界)
  - [2.5 新暴露的待修项与核心瓶颈](#25-新暴露的待修项与核心瓶颈)
- [三、用户与 QuickAgent 关于「魔方」关系空间的讨论整理](#三用户与-quickagent-关于魔方关系空间的讨论整理)
  - [3.1 讨论脉络与前情（`seq 5638`：从「向量出房」到「方程出房」）](#31-讨论脉络与前情seq-5638从向量出房到方程出房)
  - [3.2 核心构想：关系房不是融成一团，而是像「魔方」一样拼接（`seq 5643`）](#32-核心构想关系房不是融成一团而是像魔方一样拼接seq-5643)
  - [3.3 现有代码是否已具备拼成魔方的条件？（`seq 6404`）](#33-现有代码是否已具备拼成魔方的条件seq-6404)
  - [3.4 关键约束：空间拼装必然遇到 V 型冲突（`seq 6916`）](#34-关键约束空间拼装必然遇到-v-型冲突seq-6916)
  - [3.5 初步数学模拟 M2：四房魔方、殊途同错与弱方向主动查证（`seq 7574`）](#35-初步数学模拟-m2四房魔方殊途同错与弱方向主动查证seq-7574)
  - [3.6 延伸讨论 M3：殊途同错、阴阳分解与相对性（`seq 8562–10327`）](#36-延伸讨论-m3殊途同错阴阳分解与相对性seq-856210327)
- [四、实跑结果与「魔方」构想的相互印证及下一步](#四实跑结果与魔方构想的相互印证及下一步)
- [五、收尾补充（2026-12-16 00:00）：重复探索实测（B62）、「魔方」本意澄清与相对方程组](#五收尾补充2026-12-16-0000重复探索实测b62魔方本意澄清与相对方程组)

---

## 一、背景与本轮总判断

第九轮独立复审在 `04239c6` 后的工作区上暴露了 **B51–B54** 四项等价性与编号偏差；随后在用户与 QuickAgent 的讨论中提出了关系空间**「魔方拼接」**与**「殊途同错 / 相对性」**构想（对应合成模拟 M2、M3 与静态轨迹探针 M4），并放开了隔离研究性训练实验授权。

本轮接力执行了两件事：

1. **修复 B51–B54**，并将 M4 与课堂中原本断言「已知缺陷」的用例反转为等价验收测试。
2. **直接跑通真实整机的单种子（`seed 31`）隔离训练与推理对照**（而非停留在 2 原子合成玩具上），用 `--show` 轨迹逐层定位阻塞，连续清除 **B55–B58、B60** 五个确定性工程堵点。

**核心判断**：

- 此前 `--directed-reread` 几乎全题暂停（`177/180`）、`0` 冲突、`0` 沉淀，**并非数学理论完全跑不通**，而是被 1-hop 独占饥饿（吞掉 `87.6%` 轮次）、`A#` 角色袋假冒物理共享房证据（占 `615/915` 条「已验路径」）、`2×2` 冲突网格丢光 `P#/PV#` 等硬性实现缺陷锁死。
- 清掉上述堵点后，**真实自然语言上首次完整激活了**：`PV#` 冲突拦截（`0 → 2,621`）→ 双跳 `directed_qk_room` 验证（`0 → 1,720`）→ 3 跳+ 派生链（`10k→60k+→10k`，`0 → 41`）→ `Verified` 高层汇聚（`0 → 61`）→ 跨篇 `ConsolidatedBank` 沉淀（启蒙 `0 → 6` 个）与召回（`0 → 3,184` 次）→ 一年级未见同课题首次 `独立复现 1 / 下潜验证 1`。
- 但**目前仍不能判定整体数学理论成立**：仅为单种子 `seed 31`；一年级自由文本仍因缺乏相同填空骨架导致 `关系房 0`、`SO(3)角色桥 0`、`同课 5–6/32`、`新课 4/16` 与 `跨篇沉淀 0`；且仍有 `131/180` 题暂停，新暴露 **B59** 与 **B61** 待修。

---

## 二、第十轮修复与 `seed 31` 隔离实跑结果

### 2.1 已修复的堵点清单（B51–B58、B60）

全部改动均遵守 `AGENTS.md §1–§4`（无硬编码词桥/规则、无 `/ K` 平均稀释、无跨房残差相加、无 `<MASK>` 回退）：

| 编号 | 现象 / 根因 | 改动位置与方案 | 回归验证 |
|---|---|---|---|
| **B51** | 正确召回后原选中目标句消失（接管移除竞争资格，但回送只取 `active_verified_paths`） | [consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：新增 `BoundDerivedEdge` 与 `ExplorationState::active_report_paths`，仅对当前在役且未证伪的 `Consolidated` 节点物化等价 `VerifiedPath` 送入 `verified_report` 与 `selective_accept_scoped`（撤销即归零） | `m4::b51_feedback_equivalence`（含撤销后消息 `2→0`） |
| **B52** | 两支同词位、当前有 `PV#`/`P#` 冲突或缺绑定仍能接管 | [consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)、[relations.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：共用 `branches_have_independent_vias` 与 `verify_bound_edge_no_split`；接管前及首次拿到 `opening` 时强制复核，空边 fail-closed | `m4::b52_condition_checks_enforced`（4 模式等价） |
| **B53** | 双根嵌套召回后 `8→10` 由根 `9` 改归规范序首根 `0` | [consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)：`ProofWitness` 增加 `active_root_id` 等字段，共用 `resolve_via_port_index` 沿活动端口传递驱动根（保留完整 `bound_roots`） | `m4::b53_nested_recall_active_root`（6 组 + 逐根排除） |
| **B54** | 课堂跳过暂停题后编号压缩，下一题判错或触发长度断言 | [seminar.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar.rs)：`Student` 保存 `bank_ids`/`reserve_len`/`history_ids`，`ask`/`practice`/`session` 均按教师原编号索引；`Stats` 单列 `paused_bank`/`paused_train`；`Student::remember` 标 `#[cfg(test)]` | `m4_b54_skipped_prompt_preserves_teacher_address` |
| **B55** | 1-hop `direct_hit` 吞掉 `809/923` 轮（`87.6%`）：直接拿 `hit.first` 与量纲不同的 2-hop `first*gate*relay` 比大小，且命中 1 条即 `break; continue;` | [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：改为仅在 `active_proposals.is_empty()` 时按批（最多 `MAX_CANDIDATES_PER_ROUND`）处理 1-hop `direct_hits`，保留弱根 `peek` | `m4::b55_b56_b58_static_guards`、`turn15`（恢复第 2 轮）、`minimal_pre_pairing_exclusion` |
| **B56** | `DERIVED_GROUND_BASE = 30_000` 与 `ABSTRACT_GROUND_BASE = 30_000` 重叠 | [workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs#L46) 迁至 `60_000`（避开 `10k/20k/30k/40k` 与可视化 `50k`）；[chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L20-L29) 增 `is_abstract_slot` | `m4::b55_b56_b58_static_guards` |
| **B57** | 失败的 hop-1/hop-2 与 `RootTarget`/`ViaTarget` 冲突跨同词位多槽反复占满每轮 `8` 槽；子目标唤醒误清全局缓存 | [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：持久化 `conflicted_*` 与 `failed_hop1/2_pairs`（含 `extra_could_aid_hop` 精确覆盖判断）；新增 `unprune_edge` 仅解除被唤醒边；`selected_props` 改为两阶段多样性选择，`MAX_CANDIDATES_PER_ROUND` 由 `8` 调至 `16`（保持 `DEFAULT_MAX_EXPLORE_ROUNDS = 8`） | `no_learn_probes::` + `seed 31` v4/v5 |
| **B58** | ① `A#` 角色袋假冒物理共享房证据（占 `615/915` 条 v1 已验路径）且灌入工作台膨胀 $O(N^2)$；② `2×2` 冲突网格（如 `小明值日`）多对手并集排除清光全部 `P#`/`PV#` | ① 全部物理证据校验与 `verify_concrete_branch_recovery`（同时补查 `vt/tt.grounded` 上的 `P#/PV#`）跳过 `is_abstract_slot`；[inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs#L250-L265) 的 `pack_atoms` 保留 `A#` 于 `(q_vec, s_vecs)` 软打分但不再灌入具体 `atoms`；② [blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L710-L790) 在 `rival_count ≥ 2` 且并集排除后 `members.len() < 2` 时，回退为仅排除与**全部**冲突对手共有的词干 | `m4::b55_b56_b58_static_guards` + `seed 31`（`30k` 假路径 `615→0`，启蒙 `P#+PV#+PS#` 篇数 `6→9`） |
| **B60** | 放开 2 跳后超时（`>300s`）：`split_cache` 未跨轮持久化、双跳已验仍拆词、拆出 `A#` 与已见原子重复灌回、子目标探测无去重无上限 | [reread.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs)、[relations.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：不透明 `SplitCache` 存入 `ExplorationState`；双跳已验跳过拆词；`RereadSplit` 过滤 `A#` 且 `added_atoms` 仅计未见于 `prior_evidence` 的新原子；子目标探测优先 `hop1_verified`、按缺口去重并设上限 | `seed 31` 启蒙拆块 `2,410→195`、新增原子 `3,145→125`，整跑 `86.1s`（含 `--show`） |

### 2.2 `seed 31` `--directed-reread` 前后演进（v1 → v5）

命令：`hermitcrab_rs.exe test-grade1-qa --primer --directed-reread --check-context [--show] 31`（纯内存、无 `--viz`、输出重定向至会话 `scratch/` 目录）。`v1/v3/v4` 轨迹统计基于 `--show` 导出的 **116** 条含探索轨迹。

| 指标 | v1（修复前） | v3（+B55–B60，`--show`） | v4（+去`A#`/冲突缓存/限16，`--show`） | v5（+`unprune_edge`，无`--show`） |
|---|---:|---:|---:|---:|
| 运行耗时 | — | `86.1s` | `100.8s` | `106.7s` |
| 启蒙 课堂复核样本 / **跨篇沉淀** | `0 / 0` | `2 / 0` | **`67 / 6`** | **`67 / 6`** |
| 启蒙 定向重读全视图损失 | `0.689304 → 0.687888` | `0.683781 → 0.683598` | `0.683781 → 0.674434` | `0.683781 → 0.674434`（更新 `3`） |
| 一年级 课堂复核样本 / 跨篇沉淀 | `0 / 0` | `0 / 0` | `7 / 0` | **`8 / 0`** |
| 一年级 定向重读全视图损失 | `2.079925 → 1.954383` | `2.689349 → 2.559717` | `2.689349 → 2.547270` | `2.689349 → 2.547270`（更新 `14`） |
| 1-hop 独占轮次 | `809 / 923` | `4 / 928` | `12 / 809` | — |
| `30k(A#)` 假验证路径 | `615 / 915` | `692` | **`0`** | — |
| `10k→10k→10k` / 3跳+ `10k→60k+→10k` | `2 / 0` | `661 / 0` | **`2,016 / 41`** | — |
| 双跳 `directed_qk_room` 已验路径 | `0` | `951` | **`1,720`** | — |
| `PV#` 对跖冲突拦截 | `0` | `1,641` | **`2,621`** | — |
| `Verified` 高层 / 沉淀召回命中 | `0 / 0` | `4 / 0`（含 1 条借 `A#`） | **`61 / 3,184`** | — |
| 总暂停 / **完成题**（共 180 题） | `177 / 3` | `177 / 3` | `133 / 47` | **`131 / 49`** |
| 启蒙练习（完成题） | `1/1`（暂停 47） | `1/1`（暂停 47） | `21/21`（暂停 27） | **`21/21`**（暂停 27） |
| 启蒙新组合（完成题） | `0/0`（暂停 16） | `0/0`（暂停 16） | `6/7`（暂停 9） | **`6/7`**（暂停 9） |
| 一年级 训练（完成题） | `1/1`（暂停 63） | `1/1`（暂停 63） | `13/13`（暂停 51） | **`13/13`**（暂停 51；独立复现 `2`/高层复用 `52`/下潜 `3`/改选 `1`） |
| 一年级 同课（未见完成题） | `0/1`（暂停 31） | `0/0`（暂停 32） | `1/5`（暂停 27；改选 `2`） | **`1/7`**（暂停 25；**首次独立复现 `1`/高层候选 `32`/下潜 `1`/改选 `3`**） |
| 一年级 新课 / 换位（完成题） | `0/0` / `0/0` | `0/1` / `0/0` | `0/1` / `0/0` | `0/1`（暂停 15） / `0/0`（暂停 4） |

> 补充：
> - **v2**（仅含 B55–B58 未修 B60）虽首次在启蒙产出 `1` 个课堂复核样本，但因重复拆词建图（启蒙 `拆块 2,410 / 新增原子 3,145`，一年级 `6,201 / 8,587`）运行超 `300s` 被主动中止。
> - **v4 未见题案例**：一年级同课《猫和兔》「怎样观察和比较猫和兔？」初读得分 `[0.527, 0.359, 0.301, -0.211]`（仅中 1/3 句），经 2 次回送改选变为 `[0.563, 0.557, 0.522, -0.341]`（3/3 全中）。

### 2.3 同 `seed 31` 单因素对照（`--assemble` / `--infer-relations`）

| 模式（均含 `--primer --check-context 31`） | 耗时 | 启蒙练习 | 启蒙新组合 | 训练 | 同课 | 新课 | 换位 | 关键结构变化 |
|---|---:|---|---|---|---|---|---|---|
| `--assemble`（v1，B58b 前） | — | `48/48` | `13/16`（空答 3） | `64/64` | `5/32` | `5/16` | `4/4` | 启蒙 `A#0`（`P#+PV#+PS#`）篇 `6`/证 `24`；`no_query_anchor` `12/4`；旧关系纠错 `[0,0]` |
| `--assemble`（v2，B58b 后） | `32s` | `48/48` | `13/16`（空答 `1`，命中句 `16→18/19`） | `64/64` | `6/32` | `4/16` | `4/4`（`closed: 4`） | 启蒙 `A#0` 增至篇 **`9`** / 证 **`64`**；`no_query_anchor` 降至 **`0/0`**；双层 D×D 训练 `47/48→48/48`；旧关系纠错验证 `[0,8]`（矩阵 `6`） |
| `--infer-relations`（单轮，v5） | `32.5s` | `47/48` | `13/16`（空答 1） | `64/64` | `5/32` | `4/16` | `4/4`（`closed: 4`） | 不做多轮探索与沉淀的单轮对照 |
| `--directed-reread`（多轮，v5） | `106.7s` | `21/21`（暂停 27） | `6/7`（暂停 9） | `13/13`（暂停 51） | `1/7`（暂停 25） | `0/1`（暂停 15） | `0/0`（暂停 4） | 启蒙跨篇沉淀 `6` 个，同课首次独立复现 `1`/下潜 `1` |

### 2.4 自动化验证结果与诚实边界

- **并发测试**（`no_learn_probes::` + `seminar::tests::` + `minimal_pre_pairing_exclusion`，跳过 `classroom_feedback_reaches_memory`）：**`42 passed; 0 failed; 0 ignored; 260 filtered out`**（`0.60s`，15 条既有告警，含新增 [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs) 的 `b55_b56_b58_static_guards`）。
- **单线程测试**（`no_learn_probes:: --test-threads=1`）：**`29 passed; 0 failed; 0 ignored; 273 filtered out`**（`0.87s`，15 条既有告警）。
  - *诚实边界*：`B36/B41/B46` 在进程内对合成文本调用 `Book::new`/`Reader::open`（无教材读取、无落盘），属隔离探针而非严格零 `Book::open`；`m4::` 严格零 `Book::open`。`classroom_feedback_reaches_memory_but_not_the_control_or_exam` 在 B54 修复后已跑过通过，后续仅给 `Student::remember` 加了 `#[cfg(test)]` 未重跑。
- **全量 `inference::tests::` 观察**（B55–B58 后跑过一次，`60 passed; 7 failed`）：除 `minimal_pre_pairing_exclusion_abcd_end_to_end`（已按 B55 更新并通过）外，其余 6 项旧测试（[tests.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs) 第 `998, 1273, 1674, 2330, 2416, 2900` 行）因用 `Graph::new` 未往 `tok.grounded` 挂叶，触发既有 `all_leaves_grounded: false` / `recursive_descent_verified: false`，本轮未改。
- **构建与检查**：`cargo build --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16'` 通过（`1m 20s`，`33` 条既有告警）；`python -m py_compile data/grade1_qa/directed_reread_report.py` 与 `git diff --check` 均通过。
- **已同步文档**：[`HERMITCRAB_CLOSED_LOOP_SPEC.md`](HERMITCRAB_CLOSED_LOOP_SPEC.md)、[`STRUCTURE_FIRST_REIMPLEMENTATION.md`](STRUCTURE_FIRST_REIMPLEMENTATION.md)、[`DIRECTED_REREAD_RUN.md`](DIRECTED_REREAD_RUN.md)。

### 2.5 新暴露的待修项与核心瓶颈

1. **B61（`ConsolidatedBank` 笛卡尔积召回膨胀）**：6 条跨篇沉淀在 `小明管的红灯先后有什么变化？` 单题产生 **`880` 条召回命中、`1,067` 个工作台节点、`48.34 MB` 轨迹**，但全部落于同一正确目标行 `target_row = 3`（仅 `110` 个去重覆盖集、`64` 组 `(cid, roots, target_row)`），原因是同词位多槽 `root`/`via` 做了笛卡尔积展开。
2. **B59（暂停拦截闭合 `assembly` 与有界续算）**：`换位` 等题 `assembly` 已闭合（`stage: closed`），但 [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1649-L1677) 在 8 轮暂停时先于 `cost.route_answer` 返回 `Paused`，且 [grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L484) 无有界续算（本轮刻意未改以守住 B41/B46 隔离契约）。
3. **一年级自由文本缺少跨篇桥接**：一年级 16 篇没有相同填空模板，导致 `关系房 0`、`SO(3)角色桥 0`、`同课 5–6/32`、`新课 4/16`、`跨篇沉淀 0`（且 `dual` 因 `OFFSET = 0.5` 偏稠密，`M1` 243 块 / `M2` 284 块）。

---

## 三、用户与 QuickAgent 关于「魔方」关系空间的讨论整理

> 以下整理自 2026-12-15 QuickAgent 会话记录（`codex_state.db`，`seq 5638–10478`），按真实对话顺序保留用户原话与关键数学要点；涉及的 M2/M3 数值来自 QuickAgent 运行的独立 Python 合成模拟（[`verify_room_assembly.py`](../examples/verify_room_assembly.py)、[`verify_relative_relations.py`](../examples/verify_relative_relations.py)），已在 [`HERMITCRAB_CLOSED_LOOP_SPEC.md`](HERMITCRAB_CLOSED_LOOP_SPEC.md#L462-L501) 留档。

### 3.1 讨论脉络与前情（`seq 5638`：从「向量出房」到「方程出房」）

在此前讨论「如何用方程记录推理过程」时，Agent 先提出**「局部存储，全局推理」**：每个关系房保留独立局部 3D 坐标系，推理时通过刚体旋转 $R_i \in SO(3)$ 把局部向量和局部方程 $A_i x_i = b_i$ 一并转入以当前根锚点建立的临时公共坐标系 $\Omega$：

$$x_i^\Omega = R_i x_i, \qquad A_i R_i^T K = b_i, \qquad X_B = R_B f_{A \to B}(R_A^T X_A)$$

同时指出三个关键数学提醒：
1. **单锚点不足以唯一确定 3D 旋转**（存在绕对齐轴的任意自转自由度 $R' = R_b(\theta) R$），需至少两个非共线独立锚点（Kabsch / Wahba 算法）。
2. **坐标闭环**（$R_{C\to A} R_{B\to C} R_{A\to B} \approx I$）与**推理闭环**是两回事，前者只证坐标系一致，不证语义绑定正确。
3. 线性子系统可通过**舒尔补（Schur Complement）**消去内部中间变量 $X_i$，保留对外部端口 $X_e$ 的等价约束 $H_K X_e = b_K$（对应 B51 的「压缩计算但保留能力」）。

### 3.2 核心构想：关系房不是融成一团，而是像「魔方」一样拼接（`seq 5643`）

> **后续澄清（2026-12-16 00:04）**：用户明确指出，**不要把现实魔方的「拧动旋转」理解进去**；「魔方」的本意只是**拼装空间**，并用**相对关系**重新统一整个拼装空间的坐标体系（下文中「旋转重组」系当时 Agent 的自行引申）。详见[第五节](#五收尾补充2026-12-16-0000重复探索实测b62魔方本意澄清与相对方程组)。

> **用户（`seq 5643`）**：「我在想关系空间出房是否可以这样看，将各个关系空间 相融，或是如积木般拼接起来，你可以想想魔方，就是多个立方块组成一个大立方块」

Agent 认为这一直觉比「全部抽到同一个大空房间」更进一步：**「出房」不是把知识搬离房间，而是保留各房内部结构，通过旋转对齐与公共边界「消除隔墙」，拼成更大的复合关系空间。**

- **三种拼接等级（按证据强度，而非物理限定六个面）**：
  - **点连接**（共享 1 个锚点，如「苹果」）：仅适合唤醒与查证，不足以唯一确定 $SO(3)$ 旋转或直接融合。
  - **边连接**（共享 1 条已验证的关系对应）：允许有条件跨房推导。
  - **面连接**（共享多个相容的独立几何约束与角色绑定）：形成稳定拼接边界；多面闭环则成为高层结构验证候选。
- **只统一公共边界，私有关系保持原状**：
  $$P_{ij} x_i = R_{j \to i} P_{ji} x_j$$
  拼装后自然形成带清晰块结构的稀疏方程组（对角块 = 房内局部约束，非对角块 = 跨房接口约束，零块 = 未连接），数学上接近**坐标图册（Atlas）、层论粘合（Sheaf Gluing）与有限元组装（FEM Assembly）**。
- **递归组合与重新定义「高层知识」**：
  - 向上看，大魔方是一块积木（$K^{(2)} = \operatorname{Compose}(K_1^{(1)}, K_2^{(1)}, K_3^{(1)}, K_4^{(1)})$）；向下看，它仍是完整魔方，可按需展开与局部撤销（单个方块 $E$ 失效时只撤依赖它的路径，保留替代路径）。
  - 压缩的是内部计算，保留的是外部可行边界约束与多端口接口：
    $$\mathcal{K}_\partial = \left\{ x_\partial \mid \exists x_{\text{internal}},\ F(x_\partial, x_{\text{internal}}) = 0 \right\}$$
    **不能强行把大魔方压成一个 3D 向量。**
  - **旋转重组**：小块本身不改写，旋转后形成新邻接关系，对应联想、类比与跨领域迁移——「创新来自重组，正确性来自独立验证」。
- **相融 vs 拼接**：结论是**「结构上拼接，公共边界上对齐，数学约束上交汇，高层表达上抽象」**，暂命名为**递归关系积木空间（Recursive Relational Block Space）**。

### 3.3 现有代码是否已具备拼成魔方的条件？（`seq 6404`）

> **用户（`seq 6404`）**：「因为目前寄居蟹的关系空间设计 是具备变成魔方的条件，因为各个关系房并非老死不相往来，而是经常出现相交的特征对吧」

Agent 核对代码后确认，至少已有五项现成基础：
1. **一词多房**：[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L770-L775) 使用 `push` 而非覆盖，允许词同时持有多个房间的局部坐标。
2. **一词位多房激活**：[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L1074-L1106) 保留当前上下文词位在多个 QK 房中的有效投影。
3. **共享锚点与双侧结构锚点**：[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L907-L949) 已实现局部 `SO(3)` 角色桥。
4. **跨房交集思路**：[chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L2149-L2225) 的 P7 探针已有候选交集，下一步是从「结果交集」升为「推理方程交集」$\mathcal{K} = \bigcap_i \{ X \mid F_i(X) = 0 \}$。
5. **多端口递归接口**：工作台已有 `DerivationOp`、`DescentLink`、`PremisePort`、`ConsolidatedProofNode`。

同时指出：寄居蟹比物理魔方更灵活，它不是固定拓扑的立方体，而是**动态生长的多层关系晶体网络**；并且**公共坐标系可以是拼接后的结果，而非拼接前必须预先存在的全局原点**。此外需先区分两种运算——**拼接（Union / Gluing，扩展范围）**与**交汇（Intersection，提炼规律）**——并建议通过多房归属率 $d(w)$、房间交集矩阵 $C = B B^T$、有效几何交集与独立环数 $\beta = E - V + C$ 检验真实数据中「交集有多少是真的」。

### 3.4 关键约束：空间拼装必然遇到 V 型冲突（`seq 6916`）

> **用户（`seq 6916`）**：「但你需要考虑一点，就是，空间的拼装，会出现v型冲突」

Agent 将其定位为整个魔方方案最关键的数学问题：**如果关系房原本就是因为 V 型冲突劈开的，高层拼装时若只靠共享词干粘合，就会把「小明→红球→甲盒」和「小红→蓝球→乙盒」串线。**

- **三类拼接面**：$C_{ij} \in \{+1\ (\text{吸引面}),\ -1\ (\text{排斥面}),\ \bot\ (\text{开放面})\}$，挂在具体接口/角色/条件上，而非整个房间。
- **旋转的利与弊**：
  - 共同刚体旋转严格保持对跖极性：$(R u_A)^T (R u_B) = u_A^T u_B = -1$。
  - **独立旋转陷阱**：若两冲突分支各自对齐到 $+X$（如 [blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L763-L768) 各自对齐主锚点），则 $u_A'^T u_B'$ 可能从 $-1$ 翻成 $+1$，必须联合约束而不能把独立对齐当成无冲突拼接。
- **硬约束与全局冲突**：
  - 必要 V 型冲突不能被大量正向关系的求和项抵消，必须作为硬约束 $(R_i u_i)^T (R_j u_j) \le -\tau_V$。
  - 两两相容不等于整体相容（如 $A \leftrightarrow^+ B \leftrightarrow^+ C \leftrightarrow^- A$）；对同一二值极性绑定，可用符号图环路乘积 $\prod_{e \in \text{Cycle}} s_e = +1$ 快速检出冲突（但不能滥用到非传递语义）。
  - 冲突时不一定拆掉整个魔方，可拆分冲突变量绑定（$D_1, D_2$ 分离），**共享关系算子 $K(x,y,z)$，但不共享未经验证的变量绑定**。
- **三元组接口与冲突约束守恒（直指 B52）**：
  $$\mathcal{R}_i = (\mathcal{F}_i,\ \mathcal{B}_i,\ \mathcal{V}_i)$$
  （内部关系方程、公共连接边界、冲突排斥边界）。若原证明 $P$ 在环境 $X$ 下不合法（$\operatorname{Valid}(P, X) = 0$），则以 $P$ 为唯一依据的捷径 $K_P$ 也必须不合法（$\operatorname{Valid}(K_P, X) = 0$）。
- **六条魔方拼装不变量**：局部几何守恒、极性守恒、角色绑定守恒、闭环一致性、能力守恒、局部可撤销性。

### 3.5 初步数学模拟 M2：四房魔方、殊途同错与弱方向主动查证（`seq 7574`）

> **用户（`seq 7574`）**：「可以，所以要想验证这个数学理论是否能解决当前问题，可以先来个初步模拟，不求完全模拟，那代价太大，即便初步模拟未能完全测出极限，这很正常，因为如果真实训练下，发现这个结构的问题，很可能会带来一种新的发现，和新的策略」

QuickAgent 随后编写并运行了 [`examples/verify_room_assembly.py`](../examples/verify_room_assembly.py)（纯合成四房 $A \to B \to D$ 与 $A \to C \to D$，640 个场景、16 种极性组合，不接触模型/教材/记忆），得到三项核心发现：

1. **极性闭环 & 双重错误（「殊途同错」）**：16 种四边极性组合中，两两均可满足，但整体仅 8 种可行，闭环乘积检出 `8/8` 冲突；拆开 $D$ 的冲突端口后可共存。但当两条支路**同时反号**时，路径一致且闭环乘积为 $+1$，却共同指向错误结论，必须靠独立的 $A\text{–}D$ 绑定才能拒绝。
2. **线性舒尔补等价压缩**：消去两条观测线的深度 $t_1, t_2$，保存按根分开的线性算子 $W_i = H^{-1} Q_i$（$Q_i = I - d_i d_i^T$，$H = \sum_i Q_i$，$K = W_1 p_1 + W_2 p_2$），640 例中压缩解与展开解最大差 **`1.65e-11`**；而丢弃全部回送误差为 `1.0000`，仅保留根 0 误差为 `0.7169`（直观复现并解释了 B51）。
3. **路径夹角与弱方向主动查证**：对两条单位方向约束，$H = 2I - d_1 d_1^T - d_2 d_2^T$ 的最小特征值为 $\lambda_{\min} = 1 - |\cos\theta|$。当夹角小至 `1°`（噪声 $\sigma = 0.001$）时，解沿近平行方向极不稳定（P95 误差 `0.182689`），随机轴单次查证误放 **`32/53`**；改为选择最贴近 $H$ 最小特征向量 $v_{\min}$ 的方向（$j^* = \arg\max_j |a_j^T v_{\min}|$）后，误放降至 **`1/22`**（减少 `96.875%`，正确接受保持 `21`）。高噪声 $\sigma = 0.01$ 时改善有限（`15 → 13`）。
   - 据此提出高层知识可扩展保存 5 元组 $K = (\hat{x}, H, \mathcal{P}, \mathcal{V}, \mathcal{O})$，其中对称 $3\times 3$ 约束信息矩阵 $H$ 仅 6 个独立 `f32`（原始数值 24 字节），让模型能**主动计算「哪个方向最薄弱、最值得查证」**。

### 3.6 延伸讨论 M3：殊途同错、阴阳分解与相对性（`seq 8562–10327`）

M2 暴露出「殊途同错」后，用户进一步把讨论推向了更深一层的抽象（随后形成合成模拟 [`examples/verify_relative_relations.py`](../examples/verify_relative_relations.py)）：

- **用户（`seq 8562`）**：「你提到了殊途同错，其实这并非是一个难堪点，甚至是可以利用的一点，能错到一起去，就证明在错中隐含一种更高级的抽象关系，和殊途同归属于镜面了」
  - 对应数学：寻找对合变换 $T$（$T^2 = I$）使 $K^- = T(K^+)$；正反方向 $u$ 与 $-u$ 在外积 / 实射影空间 $\mathbb{RP}^2$ 下共享同一无向轴 $uu^T = (-u)(-u)^T$，保留极性 $s \in \{-1, +1\}$；同时严格区分随机错误、同源错误、镜面错误与结构性错误（不能把共同错误直接当成事实接管）。
- **用户（`seq 9138`）**：「道家的思想，当人已经知道美了，就必然已经知道丑了，否则不知美丑」
  - **用户（`seq 9502`）**：「是的目前transfomer 训练时只有正确，虽然你能看到它知道什么是错的，但本质上它描述这个错的，也是正确的事实」
  - 对应观点：V 型冲突发生的位置往往就是新认知维度诞生之处（先有区分轴，再有描述它的语言）；区分数值误差、结构误差、关系误差与抽象误差。
- **用户（`seq 9860`）**：「是的，错与对，并非绝对对立，应该类似阴阳图那样，相对对立，又有部分相融」
  - 对应「阴阳分解」（对满足 $T^2 = I$ 的对合算子做对称/反对称投影，$1/2$ 为代数投影系数而非证据平均）：
    $$P_{\text{同}} = \frac{I + T}{2}, \qquad P_{\text{异}} = \frac{I - T}{2}, \qquad x = x_{\text{同}} + x_{\text{异}}, \qquad Tx = x_{\text{同}} - x_{\text{异}}$$
    使魔方拼装从「全拼 / 全不拼」升级为**「部分拼接、部分隔离」**（共同子空间共享，对立子空间靠 V 冲突隔离）。
- **用户（`seq 10327`）**：「是的，没有绝对，只有相对」
  - 对应总结：属性在特定参照系与条件下实时呈现；真正要沉淀的高层知识是变换下保持稳定的**不变量**（M3 盲求变换脚本在 1,728 组合成场景中验证了对合/一般正交恢复、参照切换及「校准对落在不变平面内时弃判而非误判」，详见 [`HERMITCRAB_CLOSED_LOOP_SPEC.md`](HERMITCRAB_CLOSED_LOOP_SPEC.md#L481-L501)）。

---

## 四、实跑结果与「魔方」构想的相互印证及下一步

把第十轮**真实整机实跑**与**魔方构想**放在一起看，几乎每一条都是精确的一一对应：

| 魔方构想 / 模拟发现 | 第十轮真实 `seed 31` 现象 | 启示 |
|---|---|---|
| 舒尔补压缩保留外部端口能力（M2） | **B51** 修复后 `active_report_paths` 恢复等价回送 | 捷径必须保持外部可见作用，不能吞掉原消息 |
| 冲突约束守恒 $\mathcal{V}_i$（`seq 6916`） | **B52** 修复后接管前强检 `PV#`/`P#`，`PV#` 冲突拦截从 `0 → 2,621` | 负向排斥约束必须随捷径一起传承 |
| 「交集有多少是真的？」（`seq 6404`） | **B58a**：`A#` 角色袋制造了 `615/915` 条虚假共享房交集，剔除后真实 `10k` 与跨篇沉淀立刻浮现 | 虚假交集比没有交集更危险，必须先做真实几何/物理交集体检 |
| 部分相容 + 部分对立（`seq 9860`） | **B58b**：`2×2` 人×动作网格中，`小明` 在两句共享却在另一轴对立；改按「全部对手共有」排除后 `P#`/`PV#` 全部复活 | 现实冲突是多轴交叉的，不能用简单并集一刀切 |
| 压缩内部计算、按需展开 | **B61**：6 条沉淀在单题爆出 `880` 个笛卡尔积命中（`1,067` 节点），全指向同一目标行 `3` | 召回层必须从「全量物化」升级为「按目标词位对惰性物化 + `RecallCursor` 备用见证」 |
| 非模板自由文本的锚点稀疏 | 一年级 16 篇 `关系房 0`、`SO(3)角色桥 0`、`跨篇沉淀 0` | 启蒙靠固定模板已拼出 6 块跨篇积木；下一步最硬的门槛是**无固定模板自由文本如何构造可复用的局部关系房与共享锚点桥** |

**下一步建议优先级**：
1. 修 **B61**（按 `(entry, target_row, target_at_a, target_at_b)` 惰性物化召回见证，保留 `turn12/13/14` 多根与异几何语义）。
2. 修 **B59**（确定闭合 `assembly` 与 8 轮 `Paused` 的衔接及 `answer_all` 有界续算口径，守住 B41/B46 契约）。
3. 在真实一年级自由文本上做 `seq 6404` 提出的**房间交集几何体检**（$d(w)$、$C = BB^T$、有效非共线锚点、$\beta = E - V + C$），把主精力转向无模板自由文本的跨篇关系桥接与 `dual` 稠密度（`OFFSET = 0.5`）问题。

---

## 五、收尾补充（2026-12-16 00:00）：重复探索实测（B62）、「魔方」本意澄清与相对方程组

### 5.1 重复探索实测（新登记 **B62**）

针对用户提出的怀疑——*「是不是出现重复探索的路径，好比图遍历总遍历一个分支」*——直接统计了 v4 保存的 `seed 31` 完整轨迹（116 条含探索轨迹，共 **`11,516`** 次 `visit`），证实确实存在严重的同分支空转：

| 重复类型 | 次数 / 占比 | 说明 |
|---|---:|---|
| **完全同槽同边重跑** `(root_at, via_row, via_at, via_slot, tgt_row, tgt_at, tgt_slot)` | **`1,906 / 11,516`（`16.6%`）** | 其中 **`1,902` 次**再次返回 `insufficient`；最严重为《哪一盆后来长出了新叶？》**`60/128`（`47%`）**、《哪种东西很难溶在水里？》**`59/128`（`46%`）**、《到了学校才知道晚了多久？》**`52/128`（`41%`）** |
| **同词位三元组换槽重跑** `(root_at, via, tgt)` | **`3,602 / 11,516`（`31.3%`）** | 含 `2,212` 次 `insufficient`、`896` 次 `conflict`、`491` 次重复 `verified`（`489/2,523 = 19.4%` 的 2 跳已验路径属同词位换槽重复）；最严重为《小芳折好花朵后做了什么？》**`73/128`（`57%`）** |
| **同 hop-2 边换根重跑** `(via → tgt)` | **`4,384 / 11,516`（`38.1%`）** | 同一 `via → tgt` 换不同问句词位反复核验 |
| **双向乒乓** `A→B` 后再查 `B→A` | **`1,955` 次（`114/116` 题）** | 前向/后向之间折返 |
| **子目标唤醒 vs 真正满足** | **`3,744` 次唤醒 → `0` 次满足** | 全量创建 `4,530` 个子目标，唤醒 `2,659` 个（触发 `3,744` 次），满足率 **`0.000%`** |
| **单分支集中度**（每题排第 1 的 `(via_row, via_at)`） | **均值 `23.7%` / 最高 `50.0%`** | 例：《小芳折好花朵后做了什么？》中 `花朵(S2@3)` 被遍历 `34/128` 次 |

- **典型现场**：《小芳折好花朵后做了什么？》中 `花朵(S2@3, slot 20010) -> 了(S3@2, slot 10124)` 与 `-> 了(S3@8)`、`-> 折(S3@1)` 在 **第 2、3、4、5、6、7、8 轮连跑 7 轮**，每次完全同槽且均返回 `insufficient`（`missing_via_target`）。
- **三个精确根因**：
  1. **虚假循环唤醒（主因）**：[workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs#L1347-L1353) 中 `wake_subgoals_on_new_nodes` 只要在 `sg.needed_row` 或 `w_via`/`w_tgt` 上出现任意新 `DerivedRelation`（即使无任何新 `RereadSplit` 拆词），就因新 `nid` 绕过 `tried_triggers` 去唤醒挂起边并从 `suspended_edges`/`evaluated_edges` 移除；同时 [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 选候选时把命中 `subgoal_rows` 的候选置顶，导致死边每轮「假唤醒 → 插队 → 再失败」。（*注：v5 的 `unprune_edge` 仅避免误清无关边，未阻止假唤醒本身把死边放回队列。*）
  2. **跨轮换槽重复**：`selected_props` 仅在单轮内做三元组去重，跨轮仍会用同词位的其他槽或新派生 `60k+` 槽（`derived_via_visits = 677`）重查同一 `(root_at, via, tgt)`（《小东管的红灯》完全同槽重复 `0`，换槽重复 `58/128`）。
  3. **权重贪心与双向乒乓**：缺少跨轮词位级冷却与反向折返降权，已查过的 `A→B` 下轮又走 `B→A`。

### 5.2 「魔方」本意澄清：拼装空间 + 相对坐标体系（后统一改称「空间拼装」）

> **后续命名收敛（2026-12-16 09:20）**：经与项目负责人进一步确认，「魔方」一词容易引发拧动重组、固定六面与单一 3×3×3 立方体的误解，**后续统一改称「空间拼装」**，且定位为**收口现有主链的标尺**（对齐方式、守卫粒度、等价类去重），而非推倒重写一套全新架构（下文保留 2026-12-15 原始讨论措辞供追溯）。

> **用户原意**：「你不要将现实魔方的旋转理解进去，我魔方的本意是拼装空间，而空间关系用相对来重新统一整个空间的坐标体系，由此来找推理过程，看看是否能凝结一个方程代表一种图分支路径」

正式将「魔方」构想收敛为三点（剔除现实魔方「拧动旋转」的类比）：
1. **拼装空间**：把多个独立的局部关系房按共享节点/边/条件粘合成一个大空间。
2. **用「相对」重新统一坐标体系**：不存在永久的绝对坐标或全局原点；选定当前参照基准（如当前问句根锚点 $r$），把各房内部的相对关系（差、方向、先后、互斥）沿拼装接口重标，形成统一的相对坐标网；换参照点时整体读数重标，但节点间相对关系不变。
3. **以「方程组」凝结「一种图分支路径」**：不再把分支存成节点列表 `[A → B → C → D]` 每轮重走，而是消去中间节点，凝结成连接起点与终点的相对约束，用来表达**一类**而非仅**一条**图分支路径。

### 5.3 用「相对方程组」代表一种图分支路径（及 `ReLU²` 单方程等价形式）

因为寄居蟹每步包含非线性的 `ReLU²` 门控与 `PV#` 互斥，不能把分支压成纯线性矩阵连乘（会违反 [`AGENTS.md §2`](../AGENTS.md) 并丢失激活与冲突边界）。**严格来说，一条分支路径 $\gamma$ 凝结出的是一个「等式 + 不等式」的相对约束方程组**：

$$
\Phi_\gamma:\quad
\begin{cases}
F_\gamma(x_0, x_{\text{end}}) = 0 & \text{（等式：起点与终点的相对关系，3D 下含 3 个分量）} \\
g_1(x_0, \text{相对环境}) \ge 0 & \text{（不等式：相对位置谁在前谁在后）} \\
g_2(x_0, \text{相对环境}) \ge 0 & \text{（不等式：} \operatorname{ReLU}^2 \text{ 门控处于激活扇区）} \\
g_3(x_0, \text{相对环境}) \ge 0 & \text{（不等式：} \text{PV\#} \text{ 不发生对跖冲突）}
\end{cases}
$$

- **几何与归类意义**：单写 $F_\gamma = 0$ 是无限延伸的线/面；加上守卫不等式 $g_k \ge 0$ 后截成有边界的局部片。去掉具体人名/颜色后，`小明按下红灯亮`、`小芳按下绿灯亮` 与未见 `小兰按下红灯亮` 可落到**同一个方程组 $\Phi_{\text{开灯}}$**；`关掉/灭了` 与串线错路 `小明→绿灯` 则落到另一方程组或被守卫拒掉。**死胡同分支**也可凝结为「当前相对条件下无解/冲突的封闭方程组」，从而按等价类剪枝、消灭重复遍历。
- **单方程等价形式（复用寄居蟹的 `ReLU²`）**：在实数域上，上述方程组可无损写成唯一一条非负标量方程（若需严格不等式 $g_k > 0$，改写为 $g_k - \varepsilon \ge 0$）：
  $$E_\gamma(x_0, x_{\text{end}}) = \|F_\gamma(x_0, x_{\text{end}})\|^2 + \sum_{k} \operatorname{ReLU}^2\!\big(-g_k(x_0, \text{相对环境})\big) = 0$$
  当且仅当 $F_\gamma = 0$ 且所有 $g_k \ge 0$ 同时成立时 $E_\gamma = 0$（全是非负项，正负不会抵消；不属于跨房向量残差相加或 `/ K` 平均稀释）。多分支的纯代数组合为：
  - **同时成立（殊途同归 / 与）**：$E_{\gamma_1} + E_{\gamma_2} = 0$；
  - **任通其一（分叉 / 或）**：$E_{\gamma_1} \cdot E_{\gamma_2} = 0$。
- **工程存储口径**：两者数学等价，但实现时应存为**可逐项查看的稀疏方程组**（1 个主等式 + 若干独立守卫项），而不是只保留相加后的总标量——否则失败时只能看到 `E_γ > 0`，无法定位究竟是主关系不符还是哪一条 `PV#` 冲突，进而无法做排除法与局部撤销。
- **防误合并注意**：判断两条路径是否属「同一种分支」时，不能只看起点到终点的总相对差（可交换运算会混淆顺序），必须同时核对**相对顺序（有向/非交换性）与守卫集合 $\{g_k \ge 0\}$**。

### 5.4 下次开工的最小第一步

不先大改主链，按顺序推进：
1. **修 B62（收紧假唤醒与跨轮防重）**（*✅ 已于 2026-12-16 第十一轮完成待独立复审*：完全同槽重跑 `1,947→177`、唤醒 `3,817→296`、启蒙跨篇沉淀 `6→9`，并新登记 B63；详见 [`HERMITCRAB_CLOSED_LOOP_SPEC.md`](HERMITCRAB_CLOSED_LOOP_SPEC.md) §5 第十一轮）。
2. **跑「空间拼装 / 相对方程组凝结」只读最小实测（体检 A/B/C）**（*✅ 已于 2026-12-16 完成*：体检 C 证实 B61 为 `9` 条沉淀 → `4,576` 命中 → `1,368,724` Phase-B 候选 → `121` 已验的工程急切实例化膨胀，其中 `4,576→922` 换根 + `922→124` 换 `via` 占 `97.3%`；体检 B 证实无 `PV#` 守卫的 `L2(通道+方向)` 在启蒙/一年级分别将 `84.5%` / `57.3%` 访问混入「已验+冲突」；体检 A 发现 `251/257`（`97.7%`）篇内 `P#/PV#/PS#` 在 `opening.coords` 上为秩 1，非共线锚点对为 `0`，新登记 **B64**；详见 [`HERMITCRAB_CLOSED_LOOP_SPEC.md`](HERMITCRAB_CLOSED_LOOP_SPEC.md) §5 第十一轮续）。
