# 寄居蟹停训与递归闭环重实现计划

**当前决定：禁止正式训练，允许隔离、可复现的小规模研究实验，并继续重实现和验收结构。** 阶段状态以[核心闭环规格](HERMITCRAB_CLOSED_LOOP_SPEC.md)为准。本文是执行清单，不是已通过的验收报告。旧实验保留作调查线索，不作为重实现版本的成绩。

## 1. 为什么停训

过去两天反复出现「原环境得分高，换表述、换角色或换材料后明显退化」。这是观察，不是病因。可能是推理链断了，也可能是模型利用了共现、位置或读取器的捷径，还可能是任务、评价口径或知识本身不同。不能仅凭分差认定是哪一种。

例如预期 `A+B→C，C+D→E`，但 C 没有回送。训练仍可能让读取器凭 A 直接猜到 E。继续补题或调参可能提高原题成绩，却掩盖断点。**先回答“这次结论依赖了什么”，再讨论“如何提高得分”。**

## 2. 停训期的操作边界

- **允许**：读代码、重实现、编译、固定权重隔离探针，以及经隔离、可复现的小规模研究性训练实验。记录研究假设、输入、对照、随机种子、步数、结果和局限；实验状态与输出单独隔离，不得写入正式权重或记忆、覆盖既有实验结果，也不得把夹具规则带入正式路径。
- **禁止**：正式训练、正式续训、正式评测，以及以成绩为目标的教材全量训练、调参和补题；不得从局部失分直接推导出扩维、加层、改阈值或引入词表、题型特判的决定。
- **按实际调用判断**：先检查夹具及间接调用是否学习、更新权重、启动训练子进程或写入持久状态，确认实验符合隔离和规模边界后再运行；不因测试名而假设其安全，不直接运行范围不明的测试组。
- **无法验证时**：如果实验性训练无法验证数学理论是否正确，重新回顾整体代码，定位并补全妨碍验证的实现，再用可复现对照重验；证据不足时保持结论未定，不能直接认定理论错误。
- **正式阶段授权**：结构验收、冻结基线并获负责人明确许可后，才可进入正式训练；正式评测另须确认。

## 3. 重实现顺序：先统一一份真实推导记录

在现有 [工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[探索循环](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 和[沉淀模块](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)上逐段接通，不另建只供测试通过的推理器。下面是目标契约，不限定具体类型名。

1. **记录实际发生的推导。** 保存根与有向边、前提引用、原词位和拆分跨度、同房出现序号、实际采用的分支端口、局部通道及方向、门控、变换、支持/冲突证据和版本。词位用于追溯，不作死记特征。相同投影可共享计算，不得合并不同绑定的验证资格。
2. **正推、消融、下潜共用这份记录。** `A+B→C` 后，下一步用 C 的实际输出，不用 B 代替。撤去 A 时重算受影响的后继，保留其他独立证据；记录原路径失效还是替代路径接管。可逆坐标变换检查 `RᵀR≈I`、`det(R)≈1` 和角色恢复；非可逆推导按原前提重算，不用逆旋转冒充证明。复验失败不得授予替代下层计算或沉淀的资格。
3. **调度缺口，而非只给原候选排序。** 明确缺哪条绑定、哪个前提、由谁等待；把缺口交回同一矩阵生成局部查询。新材料只触发复查，原缺口通过核验才算满足。已验证结论退出重复竞争，但仍可服务新推导。证伪、挂起、去重只影响对应绑定。
4. **保留可恢复状态。** 没有可执行候选、可释放的替代边、待处理新证据或可唤醒依赖时才自然停机，并说明剩余阻塞原因。预算耗尽只暂停，保存工作台、待办和排除集合、证据版本与已处理进度；恢复不从初始原子再来一遍。
5. **最后接通记忆。** 保存压缩关系及可展开的证明依赖。区分“唤醒旧知识”“当前适用”“允许替代底层计算”。条件不符或依据失效时，撤回受影响的捷径，恢复底层候选。考试只读，停训期仅用临时副本检验读写边界。

## 4. 最小验收：从同一入口做成对干预

下列各项初始均为**待验**。固定输入和矩阵，走正式探索函数；只替换输入夹具，不直接注入期望的中间结论。每项同时记录正例、反例及第一个分歧节点。

| 编号 | 只改变什么 | 必须观察到什么 |
|---|---|---|
| R1 数据与回送 | 重读新增 D，与不产生 D 对照 | D 在下一轮实际参与产生新边；撤去 D，该路径不再成立。只出现节点 ID 不算通过。 |
| R2 递归推理 | 令 C 的方向不同于 B，只有 C 能接 D | `A+B→C，C+D→E` 可回放；替换成 B 应失败。已验结论作为前提时不重做原证明。 |
| R3 分支与下潜 | 两支汇聚 K，只有第二端口能推出 M；交换分支顺序，再破坏其中一层变换 | M 还能参与下一次汇聚；正确时顺序不影响结论，破坏后在对应层拒绝或回退，不能只打印追溯树。 |
| R4 因果归属 | 隔离两条待验分支，保留第三条背景路径；再分别撤去必要前提 | 背景正信号不替两支作证。存在替代解时允许答案不变，但必须记录依赖和成本变化。 |
| R5 缺口与反馈 | 先给同句无关材料，再给精确补足缺口的证据 | 前者至多唤醒，不标记完成；后者使原边重验成立。没有其他普通提名时，子目标仍能请求查证。 |
| R6 调度与恢复 | 强根失败、弱根有效；同房不同词位；连续 8 轮与 2 轮暂停再续 6 轮 | 弱根能自主参赛，不误去重；同预算下结论、有效依赖及未完任务一致，不重复增信。 |
| R7 记忆与纠错 | 临时保存再加载，交换候选顺序，改变必要条件或撤销叶证据 | 恢复原来的分支与条件，正确匹配不依赖遍历次序；不适用时不封存底层关系，不污染其他知识。 |

**记录模板**：版本/差异标识；夹具与固定参数；预期依赖；唯一干预；实际访问的边、端口和证据；第一处偏差；结论、替代路径及真实开销；通过/失败/未验；证据位置。把结果回填核心规格第 4、5 节。编译成功、函数存在、计数增加、训练满分都不是单独的闭合证据。

## 5. 何时可以恢复学习

1. **结构验收**：R1–R7 有可复核的正反例记录，正式入口与验证共用真实依赖；阻断问题已解决。未验不算通过。
2. **冻结基线**：记录代码版本及未提交差异、固定夹具、验收标准、追踪字段和对照方案。先由项目负责人确认，**不自动复训**。
3. **隔离的小规模研究性学习实验**：每次只变一个因素。保留关系换词/材料，保留词语换角色/条件，分别关闭递归回送与高层捷径。比较答案、实际路径、原始依据、配对及耗时；关闭捷径后答案不变但底层重算增加，也可能说明捷径有效。
4. **另行确认后才做正式训练和多种子评测**：报告新材料迁移、旧知识保持和错误归因。若结构对照失效，回到首个断点，不用追加训练掩盖。结构通过只证明实现符合设计，不证明数学假设或泛化能力成立。

## 6. 里程碑 `f7611c9` 之后的待办清单

2026-12-15 已提交阶段性里程碑 `f7611c9`（统一递归关系工作台、多证明知识生命周期、12 项无学习隔离探针全部通过、Python 11 项审计断言及完整 Rust 接管报告核验通过）。**当前仅完成代码里程碑提交，尚未冻结结构基线，仍继续停训。** 复查原文与实测数值见[核心闭环规格 §5 第六轮独立复查](HERMITCRAB_CLOSED_LOOP_SPEC.md#L360)。

### 6.1 冻结前必须完成（下一版）

- [x] **P0 · B36 / R1、R4：消除 `round >= 2` 全局复算带来的无关路径资格漂移**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)（`finalize_exploration` 中的 `has_review_input`）、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs#L1503-L1623)（`selective_accept_scoped`），并已核对 [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L933-L963) 的 `disputed_rows`（逐行独立且无轮次依赖）。
  - **修复**：移除 `has_later_evidence` 对 `p.round >= 2`、`HigherStatus::Verified` 与 `!state.combined_evidence.is_empty()` 的独享门控，统一为轮次无关的 `has_review_input = has_dispute || !v_report.proposals.is_empty() || !full_ev.is_empty() || has_unrebutted_conflict`（同步更新 `v_report.joint_review`）；`disputed` 仍仅控制未访问争议行的传统 `Detail::discover` 补查及无新证据时的 `mistakes` 复算。
  - **验收**：已固化为 `no_learn_probe_turn15_round_invariant_acceptance_and_downstream_chain`（覆盖 `K₂ → Z` 第 2/3 轮接管不翻动无关首轮 `P → Q`、移除 `P → Q` 负例、仅改 `round` 逐比特不变、`K → Z` 自身轮次不变、`K → Z → W` 维持 `2 → 0 → 2` 及 `r1_evidence`/`combined_evidence` 等价）。
- [x] **P1 · 收口裸调 `RelationWorkbench::revoke_consolidated_node` 的恢复契约**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs#L1067-L1085)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs#L1993-L2103)。
  - **修复**：将 `RelationWorkbench::revoke_consolidated_node` 可见性从 `pub(in super::super)` 收紧为 `pub(super)`（仅限 `inference` 内部与工作台单测），并在 `# Contract` 文档与 `ExplorationState::revoke_consolidated` 注释中显式标明仅作用于工作台而不触发 `recall_cursor` 恢复。
  - **验收**：已在 `no_learn_probe_turn14_full_lifecycle_takeover_multiroots_and_reactivation` 中补全四格组合断言（`{同几何, 异几何} × {revoke_consolidated, 裸调}`），仅 `(同几何, 裸调)` 按契约不重开 `recall_cursor`（`0` 个在役 `K`、`Z = 0.25`）。
- [x] **B44 / R2–R4：双根汇聚逐支根绑定、端口暴露与按根 ID 回放**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)。
  - **修复与验收**：`DescentLink` 新增 `branch_root_id / branch_root`，`record_convergent_higher` 与 `apply_consolidated_hits` 逐支写入根绑定，`active_premise_ports()` 暴露各支根；以 `collect_subgraph_roots` + `resolve_branch_root` 统一四类节点回放、将 `(node_id, branch_root)` 纳入 `memo` 键、显式激活根要求叶 `z1 > 0.0`（并修正 `by_slot` 提前求值越界为惰性 `.then`）。固化为 `no_learn_probe_b44_dual_root_convergence_ports_and_replay`。
- [x] **B43 / R7：二层沉淀召回与跨篇合并统一按存档证明树严格复验**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)。
  - **修复与验收**：移除平层 tier-2 宽松召回分支，全层级统一走 `visit_proof_witnesses`（`forward` 或 `proof_tree` 缺失均 fail-closed）；`consolidate` 全层级按 `(DualBranchSig, ProofSig)` 分组并要求相同 `structural_signature()`。固化为 `no_learn_probe_b43_tier2_recall_enforces_archived_direction`。
- [x] **B42 / R6、R7：自然停机后撤销唯一沉淀捷径重臂调度**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)（`ExplorationState::revoke_consolidated`）。
  - **修复与验收**：将重启条件改为 `!restored.is_empty() || self.has_pending_work()`，同时保持空续跑与重复撤销幂等。固化为 `no_learn_probe_b42_revoke_sole_consolidated_after_natural_stop_rearms`。
- [x] **B41 / R6：显式区分预算暂停与完成并保留续算断点**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)、[grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs)。
  - **修复与验收**：新增 `ExplorationOutcome` / `run_exploration_outcome_with_budget` 与 `AnswerOutcome` / `PausedAnswer` / `Loop::answer_resumable` / `Loop::resume_answer` / `Cost.paused`，暂停时推迟 `cost.close.changed` 与装配提前提交至 `Completed`，并在 `Attempt.paused` / `grade` 汇报暂停数（CLI 自动多轮续算留待后续接线）。固化为 `no_learn_probe_b41_paused_exploration_and_loop_answer_resume`。
- [x] **B45 / R4：前向验证计数改为实际 `gated_cell` 配对并与理论上限分离**（`04239c6` 后工作区已完成，待独立复审）
  - **位置**：[independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs)、[mistakes.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent/mistakes.rs)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)。
  - **修复与验收**：移除 `count_forward_checks`，新增 `ForwardPassCounts` / `forward_passage_counted` 并在 `ExplorationReport` 另列 `verification_forward_checks_upper_bound`（不计入 `total_actual_checks`）。固化为 `no_learn_probe_b45_forward_passage_counted_actual_vs_upper_bound`。
- [x] **B47 / R4、R7：当前底分因果激活门控与汇聚全支激活**（`04239c6` 后工作区已完成，待独立复审）
  - **修复与验收**：保持 `nomination_weight` 独立于 `base_scores`；汇聚回放要求全支 `act > 0.0` 否则 `causal_activation = 0.0`；`start_exploration` / `apply_consolidated_hits` / `compute_consolidated_weight` 显式传入当前 `base_scores`，接管前要求正提名且正因果激活。固化为 `no_learn_probe_b47_causal_activation_gates_takeover_and_convergence`。
- [x] **B48 / R3、R7：多端口共同轴升回、规范化通道与嵌套多根跨篇召回**（`04239c6` 后工作区已完成，待独立复审）
  - **修复与验收**：`workbench.rs` 与 `consolidate.rs` 共用 `lift_port_axis_to_parent`，`from_workbench_node` 按排序后 `children[0].channel` 规范化 `ConvergentHigher` 通道；升级 `origin_root_channel`、`BoundProofNode::Leaf.root_id` 与 `bound_roots` / `root_tuple` 支持任意嵌套多根（含异通道）召回、回放与撤销。固化为 `no_learn_probe_b48_multilevel_port_lift_and_nested_dual_root_recall`。
- [x] **B46 / R6：批答与课堂调用方严格隔离暂停态**（`04239c6` 后工作区已完成，待独立复审）
  - **修复与验收**：`answer_resumable` / `resume_answer` 入口清 `cost.draft` / `cost.control`；`grade1_qa.rs` 与 `seminar.rs` 直接分流 `Paused`（跳过 `silent`/`student`/`rotate_answers`、不计入 `grade` 准确率与分母、保持 `idx < bank.len()` 分界），并保护 `bidirectional.rs:2067`、`memory_audit.rs:343` 与 `chain.rs:590`。固化为 `no_learn_probe_b46_batch_answer_all_and_grade_isolate_paused`。
- [x] **B49 / R3、R4：回放接口拒绝未唯一匹配的显式外根**（`04239c6` 后工作区已完成，待独立复审）
  - **修复与验收**：单/多根统一要求显式 `active_root` 精确匹配（含向量差范数 `≤ 1e-6`）或唯一 `(row, at, slot)` 匹配，否则 `Err(())` 拒绝。固化为 `no_learn_probe_b49_unbound_foreign_root_rejected_even_when_dual_projecting`。
- [x] **B50 / R7：证明树与绑定证明结构完整性校验**（`04239c6` 后工作区已完成，待独立复审）
  - **修复与验收**：新增 `is_well_formed()` 并按 `source` 分派校验元数、方向、`origin_root_channel` 与端口；拒绝非叶空子节点、直挂原始叶的汇聚与 `Convergent(Leaf, Leaf)`；`from_workbench_node` / `from_higher_with_workbench` 失效即返回 `None`。固化为 `no_learn_probe_b50_truncated_proof_tree_and_bound_proof_rejected`。
- [x] **B51–B54 / R1、R3、R4、R6、R7：接管回送等价、当前证据校验、活动根归属与课堂原编号**（第十轮已完成，待独立复审）
  - **修复与验收**：`BoundDerivedEdge` + `active_report_paths` 恢复在役 `Consolidated` 节点等价回送（撤销即清）；共用 `branches_have_independent_vias` + `verify_bound_edge_no_split` 校验当前冲突/缺绑定；`ProofWitness` 沿活动端口传递 `active_root_id`；`seminar.rs` 保留教师原编号并单列 `paused_bank`/`paused_train`（`Student::remember` 标 `#[cfg(test)]`）。`m4::b51..b53` 与 `seminar::tests::m4_b54_*` 已反转为等价验收并通过。
- [x] **B55–B58、B60 / R2、R4–R6：`directed-reread` 单跳饥饿、槽位碰撞、失败/冲突缓存、`A#` 假证据、`2×2` 丢房与拆词缓存**（第十轮已完成，待独立复审）
  - **修复与验收**：1-hop `direct_hits` 仅在无活跃 2 跳提案时批处理；`DERIVED_GROUND_BASE` 迁至 `60_000`；`ExplorationState` 增 `conflicted_*` / `failed_hop1/2_pairs`、`unprune_edge`、`SplitCache` 与子目标探测去重/上限，`MAX_CANDIDATES_PER_ROUND` 调至 `16`；物理证据校验与 `pack_atoms` 排除 `chunks::is_abstract_slot`（保留 `A#` 于 `(q_vec, s_vecs)`），`verify_concrete_branch_recovery` 补查 `grounded`；`blocks.rs` 多对手冲突交集回退。固化 `m4::b55_b56_b58_static_guards`，双模式 `42/42` 与 `29/29` 通过，`seed 31` 首次产出启蒙跨篇沉淀 `6` 个与一年级同课 `独立复现 1 / 下潜验证 1`（见[核心规格 §5 第十轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **§0.2 答题/学习分轨早停、深度感知显著门控与反事实屏蔽低残余停机**（第十三轮已完成，待独立复审）
  - **修复与验收**：先跑临时只读探针（已还原 `tests.rs`）证实中心化 `ReLU²` 单对负响应无 `T/F` 判别力、`40k/60k` 乘积权重比 `10k` 低 3–4 个数量级、全部 `9/9` 启蒙沉淀（`74/88` 样本）与 `5/5` 一年级样本均 `>= 0.01 * r1_max_w`。在 [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 新增 `ExplorationPolicy`（`answer()` 接 `Loop::answer_resumable`，`learning()` 接 `Model::fit_directed`）、`TerminationReason::VerifiedAnswerReady` / `LowResidualStopped`、深度感知显著门控（Phase A `weight >= 0.01`、Phase B 单跳 `relay * gate >= 0.01`、永不压制 `woken_edges`）与 `counterfactual_residual_z2`（仅保留 `can_compete` 重跑 `forward_passage_counted`）；固化零 `Book::open` 探针 `m4::step3_policy_early_stop_and_salience_guard`。双模式 `45/45` 与 `32/32` 通过（含 `b36/b41/b46/r6/turn12–15`）；`seed 31` 隔离对照 `v7→v9c` 总暂停 `131→37`（`-71.8%`，原有 49 题 0 回退）、`total_actual_checks` `189.2M→27.5M`（`-85.49%`）、启蒙跨篇沉淀 `88/9→91/10`、耗时 `42.32s→36.52s`（详见[核心规格 §5 第十三轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **B59 / R6：暂停态拦截闭合 `assembly`（保留未闭合暂停隔离与手动续算口径）**（第十五轮已修，待独立复审；批答自动续算保持关闭）
  - **修复与验收**：[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) 的 `resume_answer` 与 `answer_resumable` 在 `directed_reread` 暂停时检查 `trace.accepted() && !directed_revised` 且 [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) `has_authoritative_conflict_on_bits`（基于可撤销 `has_authoritative_conflict_on_row`）为假，满足即调用 `cost.route_answer` 返回 `AnswerOutcome::Completed(answer)`，同时保留 `cost.route.exploration.termination == BudgetReached` 如实上报（维护 B36 改判优先与 B41/B46 隔离契约）。在 `tests.rs` `no_learn_probe_b36_loop_answer_end_to_end_and_assembly_guard` 追加 Cases (D)/(E) 并在 `m4::b63_*` 覆盖冲突守卫；`seed 31`（`v10→v11`）`换位 0/0(P4)→4/4(P0)`（`停机 {"budget": 4}`），全量 `0` 例 `OK→WRONG`/`OK→PAUSED`（详见[核心规格 §5 第十五轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **B61 / R6、R7：`ConsolidatedBank` 召回笛卡尔积膨胀（阶段一：关系共享，证明独立）**（第十二轮已完成阶段一，第十四轮已完成强化独立验证；节点急切物化留待按需 Phase-2）
  - **修复与验收**：保留全部 `4,576` 个 `Consolidated` 证明节点于 `wb.nodes` 以维护 `turn12/13/14`、`active_coverers` 与 `RecallCursor` 语义；在 [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 新增 `propose_from_workbench` Phase-B 精确 `PortClass`（`(row, slot, channel, ordinal, port_child_id, norm_vec_bits)`，`9,152→884`）+ `best_phase_b_origin` 同权保序、`verify_edges_current_evidence` 单批 `BTreeMap` 缓存（先查 `falsified_edges`）与 `active_report_paths` 同边去重；固化零 `Book::open` 探针 `m4::b61_shared_port_class_and_revocation_guard` 及第十四轮对抗回归 `m4::b61_adversarial_roots_witnesses_revocation_and_resume`（64/64 差分预言机掩码逐字段一致，覆盖不同根/见证/`ancestor_ids`/`constituent_slots`/`1e308` 溢出/`INFINITY`/`NAN`/`-0.0`/平权、正式 `revoke_consolidated` 级联与早停重装、B52 `recheck_cache` 及 `via_is_compound`/`direction`/无 `falsified_edges` 投毒隔离）。定向套件 `46/46` 与单线程 `no_learn_probes::` `33/33` 通过，同 `seed 31 --show`（`v6b→v7`）全部 `180` 答案/`11,074` 访问/`3,062` 已验路径/`4,551` 消息与分数 **0 差异**，`higher_reused_total` `1,368,724→153,702`（`-88.77%`）、`total_relay_checks` `4,179,939→1,660,667`（`-60.27%`）、`physical_qk_reads_total` `139,135→74,247`（`-46.64%`）、`inference.proposals` `12,108→4,556`、耗时 `46.89s→42.32s`（详见[核心规格 §5 第十二轮、第十四轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **B62 / R5、R6：子目标虚假循环唤醒与跨轮重复探索**（第十一轮已完成，待独立复审）
  - **修复与验收**：[workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs) 收紧 `wake_subgoals_on_new_nodes` 至词位级 `RereadSplit`（或 `!hop1_verified` 时 `w_via` 刚变 `w_root` 已验前提），以 `woken_subgoal_edges` 替换整行置顶，`promote_via_premise` 返回 `bool`；[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 将 `conflicted_root_target_pairs`/`conflicted_via_target_pairs` 改为词位级 + 冲突房集合并补传播 `conflicted_bindings`，新增 `failed_token_triples`、`visited_hop2_pairs`、按拆词行局部失效、同 `root_id`/`ordinal`/`target_channel` 已验跳过与反向折返延后，`weak_direction_alignment` 不再建无效子目标。固化 `m4::b62_wakeup_and_dedup_guards` 与 `pruning_state_eq`，并按 R5「至多唤醒」更新 `no_learn_probe_r5`（含同词位无关槽唤醒但不误标完成子例）；双模式 `43/43` 与 `30/30` 通过，同 `seed 31 --show` 完全同槽重跑 `1,947→177`（`-90.9%`）、唤醒 `3,817→296`（`-92.2%`）、启蒙跨篇沉淀 `6→9`（详见[核心规格 §5 第十一轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **B63 / R6：`insufficient`/`material_only` 轮耗尽但仍有未选候选时的提前假停机**（第十五轮已修，待独立复审）
  - **修复与验收**：[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 轮末 `peek` 补入 `insufficient > 0 || material_only > 0`，并以 `keep_exploring = true` 替换零进展轮提前 `continue`，使其落入下方 §0.2 早停判据（`exhaustive()` 与 `recall_budget_exhausted` 仍继续）。固化零 `Book::open` 测试 `m4::b63_insufficient_peek_and_zero_progress_early_stop`；`seed 31`（`v10→v11`）原 `insuf_unseen` 题《秋天\|从天气和树叶能看出哪些变化？》由空答 `WRONG` 转为 `PAUSED`，180 题总暂停 `54→42`、`total_actual_checks 45.3M→35.2M`（`-22.2%`），清理后定向套件 `71/71`（`1 ignored`）与单线程 `no_learn_probes:: 34/34` 全绿（详见[核心规格 §5 第十五轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [ ] **B64 / 第 0 节、不变量 13：篇内 `P#/PV#/PS#` 房 97.7% 秩 1 坍缩及一年级 `bridges = 0`**（第十五轮已保留零差缓存 `Book::qk_cache`；`P#` 数学目标校准补丁归档于 `scratch/b64a_cal_exp_tmp.patch`，生产代码暂未并入：① [blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs) 新增按精确输入键控的 `Book::qk_cache`（克隆新建空缓存、`inherit` 清空），消除 `4,445` 次重复 `Book::open` 拟合，`v11→v11c` 逐字节 `IDENTICAL` 且耗时 `43.26s→17.74s`（`-59.0%`）；② B64a 沉淀折半（`10→5`）定位于 `consolidate.rs:1612–1615` `>= 0.45` 角阈值（`b64c1` `8/13` 对角度失败）；收紧至 `b64c2`（`fwd>=0.96, rev∈[0.80,0.88]`、保留 `i==j`）恢复 `10/10` 沉淀、`hr_ver 24→112`、`ALL 112/138→113/138`（`20.56s`），但属数学目标改动且 `verification_checks 33.7M→97.5M`、一年级沉淀仍 `0`，待确认是否合入；③ 强反向 `b64a2r` 淘汰，原始 `P# ↔ Book D#` 桥 `b64b1/b2` 暂缓；详见[核心规格 §5 第十三轮续、第十四轮、第十五轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）
- [x] **B65 / `fit_composite`：`10/162` 间 `P#/PV#` 房陷入 `Q=K=0` 零范数鞍点早停**（第十四轮已修，待独立复审）
  - **修复与验收**：[chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs) 将 `(|nq - 1.0|, |nk - 1.0|)` 与非有限值保护纳入 `fit_composite` 的 `worst`，并以无原点鞍点的单位球梯度 `unit_sphere_grad`（`v - dir(v)`）替换 `0.5*(n²-1)*v`；[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs) 将 `P#/PV#` 最大步数调至 `360`（收敛即早停）；固化零 `Book::open` 回归测试 `b65_fit_composite_avoids_zero_norm_saddle_and_preserves_all_words`。`seed 31` 全部 `162` 间房 `dropped_words 60→0`、`global_norm [1.053e-12,1.082]→[0.9686,1.0286]`、`out_of_098 75→3`、`out_of_090 0`、`bad_align 0`；`chunks 5/5`、`blocks 5/5`、`assembly 6/6`、`reread 8/8`、定向套件 `46/46`、单线程 `no_learn_probes:: 33/33` 全绿，`release` 告警保持 `34` 条；`v9c→v10` 3 间归零房重新产生真实 QK 读数与路径（详见[核心规格 §5 第十四轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [ ] **B66 / R7、`consolidate.rs`：跨篇沉淀签名绑定原始 `channel` 序号与 `overflow` 扫描顺序**（第十六轮已做单因素对照，补丁归档于 `scratch/b66_b67_exp_tmp.patch`，生产代码已还原：召回侧跨通道放宽 `fam`/`famp`/`famp_src` 虽使启蒙 `single 46→31`、`entries 10→11`，但导致启蒙 `consolidated_hits` 暴涨 `13.2× / 24.2×`（`4,344→57,168 / 105,216`）、耗时 `17.42s→39.98s / 56.74s` 且 `启新` 降 `1` 题，而一年级与 `life` 在全部 5 档下均仍 `pairs=0, entries=0`；待后续与 `DualDynamicAttn` 权重共享/去秩 1 统筹处理，详见[核心规格 §5 第十六轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）
- [x] **B67 / §2：阶段二 `fit_directed` 丢弃阶段一冻结 `ConsolidatedBank`**（第十六轮已修，待独立复审）
  - **修复与验收**：[consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs) 新增 `merge_inherited`（仅追加，保留阶段一条目 `0..inh_n` 原样不改，按精确 `(signature, proof_sig)`、轴 `dot3 >= 0.99` 与 `SO(3)` 旋转 `mat_diff_max < 1e-2` 去重并连续重编号）；[inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs) 仍以 `&empty_bank` 独立收集阶段二见证后再合并继承条目。固化零 `Book::open` 单测 `m4::b67_merge_inherited_preserves_frozen_entries_and_dedups`；定向套件 `72/72`（`1 ignored`）与单线程 `no_learn_probes:: 35/35` 全绿；`seed 31` `b66_base→b67_only` 耗时 `17.42s→17.49s`（`+0.07s`）、阶段二 `10 个 (继承 10 新增 0)`、`180` 题 `0` 差异（详见[核心规格 §5 第十六轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **B68 / §2 开放生长：`MAX_SLOTS = 27` 硬上限阻塞阶梯语料扩容**（第十八轮已修，待独立复审）
  - **修复与验收**：彻底删除 `real_recursive_flywheel*` 全部 `MAX_SLOTS` 与 `Matrix81Workbench` 引用（未改为另一写死上限），在 [real_recursive_flywheel.rs](../hermitcrab_rs/src/real_recursive_flywheel.rs) 新增动态 `DynamicWorkbench`（`Vec<Vec<f64>>`），将 `self_explanation.rs`/`events.rs`/`fusion.rs` 改为 `Vec`、`known/converge.rs` `Decoder` 改为 `O(N)` `blocks: Vec<Matrix>`，并移除全部 `> MAX_SLOTS` 拒收。`seed 31` `C0_g1` 逐字节 `IDENTICAL`（`17.23s`），原崩溃的 `L3_28`（28 槽）、`L1b`（37 槽）与 `P_L3_L4`（36 篇 44 槽）全部 `rc=0`；固化 `m4::b68_dynamic_workbench_and_b69_assembly_narrowing_guards`（64/128 槽）及 `reread`/`independent` `>27` 单测（详见[核心规格 §5 第十八轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [x] **B69 / 关系装配：`assembly` 闭合返回整条分支，未按问句意图筛子句**（第十八轮已修，待独立复审）
  - **修复与验收**：[assembly.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly.rs#L87) 新增 `Trace::covers_all_roots`（复用 `root_mismatch` 不变量），[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) 新增 `narrow_closed_assembly` 并在 `Cost::route_answer` 中仅于 `chosen` 为 `asm_bits` 非空子集、`base_chosen == chosen` 且覆盖全部问句根词时收窄。`L4` 训 `下潜全对 0/8→8/8`（`整题 27/35→35/35`）、`P_L3_L4` S1 `6/6`；补充 `covers_all_roots` 防止丢弃 2 跳桥接前提（如 `小燕在方池边。`）；定向套件 `134/134`（`3 ignored`）与单线程 `no_learn_probes:: 36/36` 全绿（详见[核心规格 §5 第十八轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)）。
- [ ] **B70 / 不变量 11：全链路 7 处两两组合碎片化与 FFN 在前 / QK 在后原型对照**（第二十一轮已完成全部 4 道理想条件考题，隔离原型 `10/10` 通过，正式主链未改）
  - **位置与现状**：已在 [AGENTS.md](../AGENTS.md) 与 [核心规格 §2 不变量 11](HERMITCRAB_CLOSED_LOOP_SPEC.md#L168-L170) 明确禁止以两两组合起步、改以「FFN 在前（整句 3D 共振 + 晶体管回声 + `O(n)` 留一去成分）、QK 在后；高频词豁免先验不硬删；无冲突同房、冲突回滚长房」为准绳。在 [resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)（`#[cfg(test)]`）完成 2 轮晶体管回声端到端反传、`R_0` 海绵收容房 + `z_anti=0.20`、`QkRoom3x6` 同输入 B64 对照（`rank (1,1)→(3,3)`），并新增默认关闭的 `pin_interface` / `skip_true_neg` 与增量 `train_stage`。在 [assembly_gates.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates.rs) 与 [gates_34.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates/gates_34.rs) 完成全部 **4 道理想条件考题**（`events::resonance::` `10/10` 通过，零新增告警）：① **考题 1（空间拼装）**：自动长房 `6/6` 秩 3（打破 `QkRoom3x6` 秩 1），必须钉住**完整**共享接口 $\mathcal{B}_i$（`pin_all` `< 1e-10` 复原秘密 `SO(3)` 且去动词迁移 `3/3` vs `id/rand/zero` 均 `1/3`）；极性编码在差向量 `cos=+0.940`；② **考题 2（相对方程组 $\Phi_\gamma$）**：4 房菱形 Schur 补 `schur_gap=5.8e-15`、守卫 `g1..g4`/撤销/`AND-OR` 全过，去实体/去房号等价类在 `comp_single`（`24→1+1`、`8/8`）、`4_sep_rooms`（`8→1+1`）、`L3_physics`（`12→1+1`、`6/6`）精准收束且 `52/52` 极性全由房内学得；③ **考题 3（`L4` + `两个水池`）**：零字面改写同房 `24/24` / 跨房拼装 `12/12`（`qa 11/12`）；代词绑定单房挤 48 句仅 `9/18`，拆 2 间专房拼装达 `18/18`（`it 12/12`、零共现未见 `18/18` vs `rand 5/18`）；`两个水池` 换位绑定 `8/8`，扁平单房因前缀和交换律致 `q_升≈q_降` 坍缩（`9/18`），拆踏板/水面双相对帧后零拟合自发反向对齐 `cos(dB, R*dW) ∈ [-0.997, -0.975]`（`木桥 9/9`，`稳` 未居中致 `Phi_close(0-fit)=19/24`）；④ **考题 4（增量 3 阶段）**：开启 `pin_interface` 使漂移对 `16→1`、有效边 `6→17`（`rms_edge_max=1.0e-15`）、独立环 `β: 0→2`（`loop_max=1.7e-15`）、跨阶段连通 `2/6→6/6`（迁移 `2/6→4/6`），严守 0-bit 遗忘与 `苹果` `Point` 不误拼。下一步可结合这些硬条件（完整接口 $\mathcal{B}_i$ 钉住、专房/分帧避免扁平前缀同词反角色、路由门控读出）设计面向正式主链的第一刀最小替换方案（仍须先停训评审，不直接改正式训练）；详见[核心规格 §5 第十九–二十一轮](HERMITCRAB_CLOSED_LOOP_SPEC.md)。

### 6.2 后续可选整理（不阻塞结构基线冻结）

- [ ] **真实 `Verdict::Duplicate` 触发对照**：将 `no_learn_probe_turn14_*` 中 `duplicate_edge_origins` 的精准释放用例，从模拟注入阻塞边补齐为经正式 `discover_directed_with_prior` 返回 `Verdict::Duplicate` 触发的对照。
- [ ] **区分原始证明重建与替代拆分路径**：如需支持向运行中状态补充新沉淀叶并重开 `RecallCursor`，提供显式状态接口，明确区分 `E_new → Z`（`RereadSplit` 替代路径）与原始 `P₁ → K` 被重建。
- [ ] **离线审计脚本可选纯 Rust 化**：[directed_reread_report.py](../data/grade1_qa/directed_reread_report.py) 目前仅做离线读 JSON 评分与不变量审计，不参与模型运行；若后续希望仓库不再保留新增 Python 脚本，可迁为纯 Rust 只读审计子命令。

### 6.3 后续版本推进路线

1. **已完成（`f7611c9`）**：递归知识生命周期重构里程碑提交（仍停训、未冻结）。
2. **已完成待提交与独立复审（`04239c6` 后工作区）**：完成第七轮 P0/P1（B36 与裸撤销入口）、第八轮 B41–B45 及第九轮 B46–B50 全部修复，仅跑无学习隔离探针（23/23 并发与单线程通过，269 过滤）、`cargo check --release`、`py_compile` 与 `git diff --check`；仍继续停训、未冻结。
3. **结构基线冻结版**：独立复审统一复核 R1–R7 全部闭环并获项目负责人明确确认后冻结。
4. **最小研究性学习实验**：按隔离边界及 §5 第 3 条做单因素对照（换词/换角色/关闭递归回送/关闭高层捷径）。
5. **正式训练与多种子评测**：另行确认后执行五种子（`31 57 101 2048 20261213`），再推进历史实现债 B13/B14 与 B7 的评估。
