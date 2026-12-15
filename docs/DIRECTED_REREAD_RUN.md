# 矩阵驱动定向重读、统一递归关系 DAG 工作台与 P0–P3 闭环重构

> **第六轮独立复查：继续停训，不冻结。** 12 项无学习探针通过，替代证明可接管两跳后继，Python 已接受真实撤销报告。补充对照中，Z 的重验轮次能改变无关行 Q 的采纳位，见[核心规格 §5 第六轮独立复查](HERMITCRAB_CLOSED_LOOP_SPEC.md)。

2026-12-15 · [核心规格 §0 / B30–B34](HERMITCRAB_CLOSED_LOOP_SPEC.md) · [重读交接](MATRIX_REREAD_HANDOFF.md) · [独立评分程序](../data/grade1_qa/directed_reread_report.py)

> [!IMPORTANT]
> **当前阶段说明（2026-12-15）**：严格遵守 `AGENTS.md §0`「停训，先闭合递归结构」；旧版 `outputs/directed_reread_audit/`（08:48–08:50 生成）属于重构前数据，不作为当前结构成绩。

## 首轮实现说明（原声明，按 B36–B40 复核）

六大核心环节全部共享同一份工作台推导依赖图（[workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs) + [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) + [consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)）：

1. **真实推导算子保存 + 拓扑 DAG 反事实重放（P0 #1）** — `DerivationOp` / `RelationWorkbench::evaluate_dag_node`
   - 每个 `DerivedRelation` 节点保存完整 `DerivationOp`（上游 `via_node_id`、局部端口索引 `via_port_index / via_port_child_id`、实际 3D 输入 `via_input / target_input`、`forward`、推导输出方向 `output_direction`）。
   - 反事实消融不再拍扁回原始叶向量 `[A, B, D, F]`，而是直接按工作台拓扑 DAG 逐级重放 `C = M2(A, B) → E = M2(C, D) → G1`；当派生方向（如 `[0.6, 0.8, 0]`）偏离原始叶向量（`[1, 0, 0]`）时，推理与验证严格遵循同一条推导链。
2. **高层关系多端口精确归因与分支顺序无关性（P0 #2）** — `PremisePort` / `evaluate_dag_node`
   - 彻底消除 `premises[0]` 单支压回：`ConvergentHigher` 的每个局部端口记录精确 `(port_index, port_child_id)`，重放时对称重算全部组成支路（`u_K' = unit(R_0 v_0' + R_1 v_1')`）并沿实际驱动推理的端口逆旋转 $R_p^T u_K'$ 下潜至对应局部通道。
   - 支持 `G1+G2→K → K(第2端口)+L→M → M+M2→N → N+J→P` 任意深度多级高层递归，调换 `G1/G2` 存储顺序结果完全一致。
3. **入驻前链式递归下潜重验门禁（P0 #3）** — `is_valid_so3` / `verify_tentative_higher_descent` / `verify_recursive_descent`
   - 严格校验真 $SO(3)$（同时满足 $\|R^T R - I\|_\infty \le 10^{-5}$ 与 $|\det(R) - 1| \le 10^{-5}$，拒绝 `det=1` 剪切阵）；
   - 自顶向下传递经 $R^T$ 恢复出的方向（绝不偷读子节点原存 `node.direction`），逐层校核局部轴对齐（`≥ 0.45`）、对每个 `DerivedRelation` 实际过冻结 `DualDynamicAttn` 重验方向一致性，并在叶节点核验 `Graph` 词位绑定；
   - 作为 `DescentVerification::passed()` 的**生效前准入门禁**（`recursive_descent_verified`），任一层失配即阻断高层关系成为 `Verified` 或接管下层分支。
4. **缺前提主动求解与严格三态子目标（P0 #4）** — `SubGoalStatus::Pending → Woken → Satisfied` / `run_active_subgoal_probes`
   - 彻底分离「发现同句候选材料触发唤醒（`Woken`）」与「原挂起边重验通过（`Satisfied`）」；唤醒重验失败则退回 `Pending`（记录已试触发节点防死循环），绝不误标满足。
   - 存在未探测 `Pending` 子目标时，即使矩阵未碰巧提名第二候选，`run_active_subgoal_probes` 也会基于已验锚点的同句/共享房几何邻接主动发起定向重读探测，拆出新 `RereadSplit` 原子注入工作台并唤醒原挂起边完成 `Verified → Satisfied` 小闭环。
5. **调度与自然停机修复 + 边级单跳去重（P1 #5）** — `tried_direct_edges` / `resume_exploration`
   - 证伪强根边、单跳强根失配（按 `(root_id, relation_id, relation_id)` 边级排除）或刚生成未探测子目标时，先探测是否释放了被遮蔽的弱根/待解子目标，绝不误早停。
6. **可恢复递归探索状态 `ExplorationState`（P1 #6）** — `start_exploration` / `resume_exploration` / `finalize_exploration`
   - 将 `wb`、`q_work / ss_work`、边级排除集、`all_split_evidence`、`verified_paths`、`higher_relations` 与全量计费收拢进可保存的 `ExplorationState`；支持 `BudgetReached` 暂停并从断点续跑，与连续运行逐字段一致且续跑 0 重复重验。
7. **递归长期记忆 `ConsolidatedBank`（P1 #7）** — `ConsolidatedProofNode` / `LearningWitness::from_higher_with_workbench`
   - 长期沉淀同时保存**压缩高层接口**（共同轴 + 双独立目标通道与 $SO(3)$ 旋转，常态低成本调用）与**可按需展开的递归证明树**（跨篇核对深层结构兼容性，遇深层快捷召回或冲突时按需展开核验每步中间前提与 $SO(3)$ 完整下潜，缺中间前提直接拒判）。

## 历史测试记录（停训期禁止执行下列整组命令）

七个重点用例均调用 Reader::learn；事后覆盖权重不能取消此前的学习。须先替换夹具，再做无学习对照。

```bash
cd hermitcrab_rs
cargo test --release --offline --locked --features rusqlite/bundled \
  --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' \
  -- bidirectional::inference:: bidirectional::assembly:: bidirectional::reread::
```

原记录覆盖 **39 项测试**（默认并发与 `--test-threads=1` 均通过，改动文件 0 警告），含最新 7 项 P0/P1 结构闭环验收：
- `derived_direction_divergence_matches_real_derivation_dag_not_leaf_vectors`（P0 #1：派生方向 `[0.6, 0.8, 0]` 偏离原始叶向量 `X` 时的拓扑 DAG 重放正反例）；
- `higher_relation_second_port_recursive_convergence_and_branch_order_invariance`（P0 #2：`K` 第 2 端口→`M`→二次汇聚 `N`→`P` 及 `G1/G2` 换序完全不变）；
- `recursive_descent_reverification_gates_corrupted_so3_axis_and_matrix`（P0 #3：拦截 `det=1` 非正交剪切阵、180° 翻转、伪造 `local_axis` 被子层 `M2` 捕获及越界叶绑定）；
- `reread_split_enters_workbench_and_actively_wakes_suspended_subgoal`（P0 #4：Part A 严格区分 `Woken→Pending` 与 `Satisfied`；Part B 零候选 2 下主动子目标探测→拆词→唤醒→原边 `Verified`→`Satisfied`）；
- `falsified_strong_root_and_failed_direct_root_unlock_weaker_root_without_early_stop`（P1 #5：2 跳强根 `PV#` 冲突与 1 跳强根失配均不误早停，下轮释放弱根胜出）；
- `budget_pause_and_resumption_matches_continuous_run_bit_for_bit`（P1 #6：`2 轮暂停 + 6 轮续跑` 与 `连续 8 轮` 逐字段一致且 0 重复重验）；
- `recursive_consolidated_memory_preserves_and_expands_deep_proof_tree`（P1 #7：4 层递归知识跨篇沉淀、证明树展开回叶、篇 3 召回及篇 4 缺中间前提拒判）。

## B36–B40 修复与严格无学习隔离复验（2026-12-15）

- **版本 / 差异标识**：`eb28dba` + 未提交工作区差异（主要涉及 `blocks.rs`、`reread/relations.rs`、`inference/workbench.rs`、`inference/consolidate.rs`、`inference/explore.rs`、`bidirectional.rs`、`inference/tests.rs`、`data/grade1_qa/directed_reread_report.py`）。
- **夹具与固定参数**：`mod no_learn_probes` 全部使用 `SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 0, None, None)`（仅在拆词探针中调用 `confirm_block` 登记单个复合词块）、字面空 `Field` / `Encoder` / `Loop`、`Opening::empty_static()`、显式手写冻结 `DualDynamicAttn` 与 `QkRoom3x6`。`grep -nE "learn|\.fit\(|continue_switch|step_relations"` 在 `mod no_learn_probes` 正文内 **0 命中**（仅匹配模块与函数名）。
- **执行命令（未运行任何含学习测试）**：

```bash
cd hermitcrab_rs
cargo test --release --offline --locked --features rusqlite/bundled \
  --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' \
  -- bidirectional::inference::tests::no_learn_probes::
cargo test --release --offline --locked --features rusqlite/bundled \
  --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' \
  -- bidirectional::inference::tests::no_learn_probes:: --test-threads=1
cd ..
python3 -m py_compile data/grade1_qa/directed_reread_report.py
git diff --check
```

- **结果（最新第六轮，2026-12-15）**：默认并发（`0.02s`）与 `--test-threads=1`（`0.05s`）均为 **`12 passed; 0 failed; 0 ignored; 269 filtered out`**；`real_recursive_flywheel` 改动文件 **0 警告**；`python3 -m py_compile`、11 项 Python 合成审计断言（含四格 `(currently_active, verified)` 下潜判据与高层三态分栏）及 `git diff --check` 全部通过。
- **补充说明（诚实边界）**：
  - `no_learn_probe_b36_loop_answer_end_to_end_and_assembly_guard` 以 0 语料行 `SlimHippocampus` 与空 `Brain` 构建 `Book`，调用正式只读 `Loop::answer` 时会经 `Reader::open` / `Book::open` 构造篇内临时 `Opening`（零 `Reader::learn`、零语料训练、零持久权重改写）；
  - `RecallCursor` 采用 `m1_cache` / `m2_raw_cache` 全量正负交互记忆化（单次 `dual.interaction` 精确计费 `1`，深层与平层 tier-2 通用）配合精确根对作用域的 `completed_root_pairs` / `completed_entries` / `revoked_cover_sets`，而非显式序列化树遍历栈：任意分块预算 `≥ 1` 的总 `dual.interaction` 计费严格守恒（0 重复计费），续算时已记忆化前缀仍在内存中零计费遍历；
  - 不同几何方向的同根中间证明（如 `A` 与 `A'`）在召回时即全部实例化共存；完全同几何（同 `(row, at, channel, vec)`）的兄弟叶（如 48×48 副本或 `A_1/A_2`）按 `ProofGeomSig` 初始只实例化 1 条，并在经 `ExplorationState::revoke_consolidated` 撤销后按精确根对由热缓存零额外 `M1`/`M2` 计费恢复下一条（直接裸调 `wb.revoke_consolidated_node` 会在 `resume_exploration` 入口经 `sync_revoked_state` 触发采纳过滤、签名撤销、孤立叶释放与调度重臂，但不会主动改写 `ExplorationState::recall_cursor`）；
  - `no_learn_probe_turn14_*` 中：`duplicate_edge_origins` 释放用例为手动注入模拟阻塞边（因正常提名 `best_per_pair` 会先选较强的 `K₁→Z`，撤 `K₁` 后 `K₂→Z` 本身未曾落入 `Duplicate`）；Stage 3 新证据恢复经 `inject_reread_split_atom` + `reactivate_for_new_evidence` 以 `RereadSplit` 节点注入，而非向固定前缀 `initial_atoms` 追加新沉淀叶；Python 11 项合成断言与 Rust `serde_json::to_value` 字段断言分别独立运行，未在单测内拉起 `python3` 子进程；
  - `finalize_exploration` 在 `base_scores[s] > 0.5` 且该行在 `atoms` 中仅含唯一原子、同时 `root→via` 经 `P#` `DirectedQkRoom` 或非直跳多跳已验路径证实时，冲突仍撤销该行（因 `base_scores[s]` 为单标量，无词位级归因）。

| 探针 / 覆盖项 | 唯一干预（正反例对照） | 观测结果与真实开销 | 状态 |
|---|---|---|---|
| `no_learn_probe_b36_*`（B36 / R1 / R5） | 非空错答 `[甲]` 经 3 轮递归推得 `[乙]`；对照撤 `D`；问侧拆分槽位隔离；4 组弱旁支 `根→旁→甲`；第 4 轮新增 4 组次词位 `"甲误。"` 对照（raw 共享槽 `10_299` 指向 `误(at=1)`；`P#RV` 已验 `根→旁` 且含 `甲(at=0)` 时冲 `误`；`M1(根,甲)` 抬高行 0 过 `0.5` 时分别冲 `误` 与冲 `甲`） | 主链修订为 `[乙]`，撤 `D` 保持 `false`；无关行 5 被拦截；raw 共享槽及冲次词位 `误` 均保留 `[甲, 乙]`；仅当 `P#RV` 已验冲突直接命中唯一 `M1` 支持者 `甲` 时撤销行 0 得 `[乙]`，且计费守恒 | 探针通过 |
| `no_learn_probe_b36_loop_answer_*`（B36 整机入口） | 完整 `Loop::answer` 走 `PAIRS`（`assembly` 闭合 `{0, 3}`）：A 无改判；B 多轮验证 `如→乙→钟→山` 从非空 `[0]` 翻开行 4；C 撤中间 `M2(乙→钟)` | A 返回 `"甲在红台前。红台上的灯亮了。"`（`changed=0`）；B 中 `assembly` 仍闭合 `{0,3}` 但返回 `"甲在红台前。山很高。"`（`changed=1`，未被覆盖）；C 回退为 `"甲在红台前。红台上的灯亮了。"` | 探针通过 |
| `no_learn_probe_b37_*`（B37 / R2 / R3 / R4） | 派生 `C'=[0.6,0.8,0]` 偏离原始叶 `X`；改变底分 `base ∈ {0.0, 0.6, -10.0}`；反例改 `C'=Z`；深层+浅层汇聚；递归下潜依次注入 `det=1` 剪切阵、180° 翻转、伪造 `local_axis`、越界 `at=99`、合法词位换 `slot`、坏 `ordinal`、翻转 `grounded` 向量及缺失/错序号 `RereadSplit` 证据 | `nomination_weight == premise_weight`（误差 `<1e-9`，不随 `base` 漂移），`causal_activation` 严格按 `ReLU²(base+M1-tau1)` 缩放并在阈值下归零；深层 `marginal == 0.0` 与 `isolated_dag > 0` 分离；全部 8 类篡改负例均被拒绝 | 探针通过 |
| `no_learn_probe_b38_*`（B38 / R1 / R3 / R5 / R6） | `MaterialOnly`（有无休眠桥）；`ConvergentHigher` 双端口同通道 6 不同旋转换序并证伪其一；`ordinal` 导出与不同 `target.at`；新增同词位同房同通道同向不同 `ordinal`（2 份与 10 份超批 `>8`） | 无桥停 `MaterialUnverifiedOnly`、有桥唤醒重验 `Satisfied`；双端口保留且换序差 `<1e-12`；2 份及 10 份同词位 `ordinal` 均全部完成验证（0 无声丢弃、`duplicate_edges=0`） | 探针通过 |
| `no_learn_probe_b39_*`（B39 / R7 / R4） | 4 层跨篇沉淀；篇 3 完整、篇 4 删 `M1`、篇 5 翻 `B`、篇 6 同通道双根换序；召回后消融（完整/撤 `B`/反转根在 `base=0.6>tau1`/下潜断 `M2`/撤销恢复竞争）；16 个反向干扰叶前后换序与 `budget=9` 增量续跑；同通道不同旋转跨分支换序端口恢复 | 权重非硬编码 `1.0` 且 `nomination_matches_forward=true`；撤 `B` 与反转根均归零（`checks≥1`）；撤销恢复底层 `can_compete`；16 干扰叶正反序均召回 1 条，`budget=9` 首步报 `budget_exhausted=true` 且续跑收敛为 1 条；同通道端口换序签名一致、改错/清空索引均被拒 | 探针通过 |
| `no_learn_probe_r3_*`（R3） | `G1+G2→K` 仅第 2 端口接 `L→M→M+M2→N→P`，调换 `G1/G2` 强弱顺序 | 两种顺序均达 `max_tier ≥ 5`、`descent_verified_total ≥ 2`、`gained_independent_path == true`、`candidate_causal_only_count == 0`，全部下潜追溯通过且计费守恒 | 探针通过 |
| `no_learn_probe_r4_*`（R4） | `A/B` 无 `M1`（`base=0 ≤ tau1`）而第三路径 `C` 提供强 `z2 > 0` 背景；对照开启 `A/B` 的 `M1` | 有 `C` 时 `background_z2 > 0`，`without_a/b_survives` 均为 `false`，落为 `CandidateOnly`；开启 `M1` 后通过为 `Verified` | 探针通过 |
| `no_learn_probe_r5_*`（R5） | Part A 同句无关拆词 `"圆盒"`；Part B 零候选 2 下休眠共享房节点触发主动探测 | Part A 仅唤醒后退回 `Pending`（`subgoals_satisfied == 0`），拆词节点进入第 2 轮；Part B 主动探测拆词→唤醒→`Verified`→`Satisfied` | 探针通过 |
| `no_learn_probe_r6_*`（R6 / B40） | 连续 8 轮 vs `2 轮暂停(只读 finalize)+6 轮续跑` 全字段比对（含私有索引与 `RecallCursor`）；强根 `PV#0` 冲突与 1 跳强根失配；对称 `M2` 角色互换失败 | `ExplorationState` 公开字段、`internal_indices_eq`（含 `active_coverers`）、`conflicted_bindings`、`recall_cursor` 与输出位逐一相等、0 已验 ID 重入；弱根第 2 轮胜出且 `peek` 计入 `total_first_checks`；对称 `M2` 记为 `CandidateOnly` 且 `gained_independent_path == false` | 探针通过 |
| `no_learn_probe_turn12_*`（B37 / B39 / R6 / R7） | A 同通道双根 `[0,1]` 原样回放、分别撤根及 6 种按根 ID 覆写/置 `None` 与单根反转；B `[弱根, 强根]` vs `[强根, 弱根]` 换序及撤销全部强根节点；C 无干扰 `budget=10` vs 重复 `budget=9` vs 重复 `budget=1`；D A/B 各 48 个同向异槽副本经 `start_exploration`+`resume_exploration` 对照单次 `100_000`，及紧预算 `6` 续算；E 末行 `at=1` 加 `F2/I2` 双向交换撤销顺序与重撤 | A 原样 `r_a`/`r_b` 回放 `nomination_matches_forward=true`，撤任一根或覆写/反转均归零；B 两种顺序均保留 4 条绑定、权重多重集与后继 `Z` 最高提名权完全一致，撤强根后弱根仍以更低正权提名 `Z`；C `budget=9` 仅 2 次（`9+1=10`）完成，`budget=1` 严格 `10` 次（`10×1=10`）完成；D 48×48 续算清空 `incomplete_recall_entry_ids` 且命中数与总计费等于单次 `100_000`，紧预算 `6` 首轮续算得 1 命中、总计费 `16`（`10` 召回 + `6` 权重重放）；E 仅最后一条有效覆盖撤销时释放共享节点，首次仅释放独有节点，重撤返回空 | 探针通过 |
| `no_learn_probe_turn13_*`（B36 / B37 / B39 / B40） | 1 四层 `K` 接 `Z/W`，`W` 上 `RootTarget` 冲突（`M2` `(4,2)`/`(2,4)`）；2A `W` 上 `RootVia` 冲突（`(4,2)`/`(2,4)`）；2B 验证 `K→Z` 后直接调用 `wb.revoke_consolidated_node(K)`（`disputed` 真/假），并对照含独立 `P→Z` 路径；3 同根 `A` 与 `A'=[0.6,0.8,0]`（`A'` 槽 `10001`/`20001` 及一致重编号 `90002/90001`、撤强切弱、撤尽失效），以及同几何兄弟 `A_1/A_2` 撤销后热缓存恢复 | 1 仅 `K→W` 边被证伪，`K` 保持 `Consolidated`、`K→Z` 保持 `Verified` 且被采纳；2A 两种顺序均撤销 `K`、0 泄漏有效 `K→Z`、`Z` 保持 `0.25` 不采纳；2B 级联 `Falsified`、`DagReplay`/`RecursiveDescentTrace` 均标 `currently_active=false`（`verified=false`）、`v_report.messages` 为空且 `historical_verified_paths` 保留 `1` 条，`P→Z` 存在时 `Z` 保持采纳且依赖 `K` 的 `HigherRelation` 标 `Revoked`；3 `A`/`A'` 共存且 3 组槽号下命中顺序/权重/最高后继提名完全一致，撤强切弱、撤尽归零；`A_1/A_2` 恢复 `K_A2` 仅增 `6` 次权重重放计费（`0` 次新 `M1`/`M2`） | 探针通过 |
| `no_learn_probe_turn14_*`（B36 / B38 / B39 / B40） | 1 `K₁→Z` + 无关 `P→Q`，`A₂ ∈ {X, [0.6,0.8,0]}`，1 轮采纳后撤 `K₁` 续 8 轮（另测模拟 `duplicate_edge_origins` 精准释放）；2 4 根对 + 同几何兄弟 `A₂`，仅撤 `(r2, r2)` 续 1 轮；3/4 全生命周期：8 轮自然停机 → 空续跑幂等 → 撤 `P₁`（`revoke_consolidated` 与裸调 `wb.revoke_consolidated_node`）→ `P₂` 接管采纳 `Z` → 撤 `P₂` 退回 `0.25` → 注入 `RereadSplit` 新证据 `E_new` + `reactivate_for_new_evidence` 续 8 轮，并校验撤销轨迹 JSON 字段 | 1 仅移除 `K₁→Z` 签名并释放被其阻塞的重复边，无关 `P→Q` 签名与重复边保持不变；两种 `A₂` 下 `K₂→Z` 均非 `Duplicate` 且重新采纳 `Z`；2 活跃 `K` 严格 `4→3→4`（非 `7`），未撤 3 对保持原 ID 与 `A₁`；3/4 无干预续跑 `completed_rounds` 不变，两种撤销方式均重启调度由 `P₂` 接管采纳，撤尽 `P₂` 后 `Z` 退回 `0.25`，注入 `E_new` 后再次采纳 `Z`；撤销轨迹 JSON 含 `acyclic=true, all_so3_valid=true, currently_active=false, verified=false` | 探针通过 |
| Python 合成审计（B40） | 第 6 轮 11 项断言：`verify_pre_pairing_exclusion` 四格 `(currently_active, verified)` 矩阵 + 缺 `currently_active` + 非布尔值 + 破坏 `acyclic`/`all_so3_valid` + `classify_gold_higher` 三态分栏（`verified`/`candidate_only`/`revoked`） | `(True,True)` 与 `(False,False)` 通过；`(True,False)`、`(False,True)`、缺字段、非布尔及破坏无环/$SO(3)$ 均抛 `ValueError`；三态分栏分别返回 `(True,0)`、`(False,1)`、`(False,0)`（11/11） | 探针通过 |
