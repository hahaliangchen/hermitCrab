# 寄居蟹模型架构与训练约束

**2026-12-13 · Rust 统一训练入口 `train-school`**

这份文档用于修改和核查当前代码。先读[仓库约束](../AGENTS.md)。[架构白皮书](HERMITCRAB_ARCHITECTURE_AND_MATH.md)和[动态 3D 设计](DYNAMIC_3D_RELATION_TREE_DESIGN.md)保留设计背景。这里以 [train_school](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) 真实调用链为准。新增教材要复用这条链，单独运行某个实验不能证明主线已经接通它。

> 2026-12-14 补记　本文保留阶段性实现记录。目标和当前缺口见[核心设计基准](HERMITCRAB_CLOSED_LOOP_SPEC.md#0-核心设计基准)与[逐项复盘](HERMITCRAB_DESIGN_AUDIT.md)。第 11 节的句级复查属于历史路径。当前 B16/B17 按关系复算，非争议句也可能改变，见[全链路诊断](CHAIN_AUDIT.md)。

## 1. 先分清四种“房”

| 对象 | 作用 | 怎样产生 | 在哪里检查 |
|---|---|---|---|
| 海马体句房 | 保存原句、词位和稀疏倒排记录 | 摄入原文时逐句建立 | [SlimHippocampus](../hermitcrab_rs/src/hippocampus.rs) |
| 初始语义关系房 | 给可替换成分提供局部位置，探索跨房映射 | 学到的片段在至少两个不同前后框架内共同出现，每个框架的左右边界合计至少两字符 | [discover_pairs、build](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs) |
| 关系词的附加单元 | 让同一个 H 或 G 在不同条件下选择不同的 3D 坐标 | 已发现高层关系，具备重复分支和已验证的共同锚点，局部门控通过复核 | [grow::install](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/grow.rs) |
| 冲突探索中的局部子房 | 保留旧解，只对变化的读出追加独立 3D 分支 | 真实对照、几何不可行证明、双向读回，再经过门控验收 | [resolve](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict.rs)、[ConflictRoom](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/grow.rs) |

“语义关系房为 0”不能推出没有句房。“试房成功”也不能推出新的分支能在陌生问题上自动选中。历史 [self_review::VConflictSplitRoom](../hermitcrab_rs/src/self_review/split.rs) 依赖另一套作业和控制器，本入口用 `grow::ConflictRoom`。统计时必须逐项列出。

## 2. 两条数据流

```mermaid
flowchart TD
  T[训练原文] --> M[海马体句房和动态分词]
  M --> I[词位与结构候选]
  M --> B[初始分房与跨房推断]
  T --> Q[按出现位置保留原词]
  I --> A[独立 3D 操作数与局部 81×81]
  B --> A
  Q --> A
  A --> F[经过验证的读出与位置指针]
  F --> H[关系词 H]
  H --> G[关系的关系 G]
  F --> L[按需调度和探索其他路径]
  H --> L
  G --> L
  L --> U[按训练原文复核]
  U -->|稳定| K[下层双视图重读]
  K -->|闭环| S[海马体条件捷径]
  S -->|下一次仅省略重复搜索| L
  U -->|冲突| V[寻找独立对照并检查 3D 容量]
  V -->|原空间可解| D[局部选路与位置重绑定]
  V -->|不可行且试房读回成功| D
  V -->|证据不足或检查不确定| P[保留来源待探索]
  D -->|独立复核通过| R[冻结分支参与以后作答]
  L --> R
```

图中的反馈箭头跨越训练阶段或下次读取。同一道考试题的预测不能回流成该题证据。统一入口以 [Course](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs) 组织课程。先 `fit`，再用训练阶段的结果 `consolidate`，考试只调用 `read`。默认每次运行从空白课程开始。

- **韩信**以事件为输入，后续原文为观察。学生自己发现可复制词位和反复出现的后文，按集合提交，老师比较提交和原文。人名、方向、动作和阶段均没有手写标签。
- **一年级**先记课堂原句与训练问句，再从训练问答中提取短语和分词片段。事件层给出候选读出，阅读层根据问句和候选原句决定选哪些句子，按原顺序提交。复测题、换位题和评分表不参与训练。测验作答允许用当篇可见原文试切词和临时定位，见第 10 节。当前回答能力限于抽取和重组。

## 3. 词、关系和坐标

**词的身份与词的关系分开保存。** 同一个词在同一句的两个位置也各自保留。原词地址由词形与种子生成，不能把这个地址当成词义。关系词同样以 3D 为运算单位，当前需要哪一个关系，就选择相应坐标。上层可以直接调用已验证的 H、G，只有需要重绑定或复查时才访问相关底层路径。

- [LocalIndex](../hermitcrab_rs/src/hippocampus/consolidation.rs) 在句房自己的右手基底中读取位置。按同词及有序邻词匹配，多条同分记录的位置冲突时放弃位置，位置一致但结构标识冲突时只放弃结构。候选来自海马体的替换框，不能视为已验证的语义类别。
- [Encoder、Token](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) 保留原词、词位、邻接、引用、旧房标签、反馈和传入边。多条关系、多人同房都不做均值池化。一个人出现在两种关系中也不把两个空间的向量直接相加。
- [Routes::annotate](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/words.rs) 保存源位置、方向、深度、旋转和增益。跨空间使用共有锚点的 SO(3) 旋转。旋转前后要核对源词和位置，不能拿未验证的中间预测当独立证据。无唯一位置时允许拒答。
- [Bundle、cell](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) 把每个词位的原词和所有命中标签分别投影和配对。一个位置可以有多个 3D 操作数。单个工作台最多 27 个位置，每个位置占 3 个坐标。81×81 是位置块矩阵的规格，不代表词表或关系总量。超窗的问句与候选句组合会报错，不能静默丢词。

对位置块 \(W_{ij}\)，当前独立计算的一项为

\[
s_{ij}=\sum_{k\in K_i}\sum_{v\in V_j}
\left[\operatorname{ReLU}(0.5+k^\top W_{ij}v)^2-0.25\right].
\]

每一对先计算非线性响应，再累加标量分数。零输入贡献为零。没有 Softmax。梯度可以在同一参数上累积。共享块加位置修正也是同一线性映射的参数计算，不允许据此引入跨语义空间的向量残差。独立的“感”不参与当前事实读出。

**动态增长的边界。** 设计中底层记忆以 3D 为原子，默认 3×6 起步，冲突时追加 +3D 并冻结旧块。当前课程的 `Atoms` 具体实现是一个 3D 基坐标和按需追加的 3D 列表，不能把所有对象都描述为已经物理分配了 3×6。一个新单元对应一个可选择的坐标，不要求每次推理展开全部单元。

## 4. 递归学习和已知关系

1. [Student::advance_on](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known.rs) 只训练待学读出。每次练习后，稀疏调用、原始视图、匿名视图和位置重绑定都要通过。冻结通过的层，下一轮将这些层的输出当作额外操作数。复述同一例子可以训练参数，不能增加证据来源。
2. [Lexicon](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge.rs) 从多次同时成立、缺席情况也一致的读出中发现 H，验证同组成员能否相互恢复。再由 [Level](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/next.rs) 寻找不同 H 都能独立通向的共同结果 G。每个起点须在发现和复核两边都有单独成立的见证。H、G 只是源码层级名，不代表人工划定的语义区域。
3. [agenda::develop](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda.rs) 尝试为已有关系词增加分支，反向复查和调整门控。[Event::search、Ledger](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda.rs) 按题调度，保存已知位置和推理依赖。已走通的单元退出本次竞争，同一关系的其他单元仍能参与。搜索另一条路时屏蔽首条路径的依赖，不能拿首条结论给自己作证。
4. [Tutor](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/tutor.rs) 保留已通过的训练路径、错误提交及纠正经验。[Review](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty.rs) 以原文复核当前条件。状态分为成立、稀疏、不符、缺条件。推测和确认用不同标识挂接。能提出问题不等于已经得到答案，尤其不能把“原文没提到”当成老师断言其为假。
5. [一年级训练](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) 先学习问句与候选句的底层开关，再由[跨句图](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)按候选句中的共词建立联系。公共问句前缀不建边。上层需要其他句的中层响应时，屏蔽目的句自身的回路。训练时先按上层误差试调中层，再通过中层回到底层。每次回溯都要求训练误差下降，并保住先前检查正确的各层判定。
6. 老师认可的正选句还须经中层、底层各自选中，才能提名该句实际挂接的读出。关系层用训练原文复核，底层再用两个视图重读。至少两份发现来源和一份独立复核来源、无冲突、旋转往返通过，才允许写入 [Shortcuts](../hermitcrab_rs/src/hippocampus/consolidation.rs)。原句按内容去重。下一题仍要自己找出首条路径和位置，捷径最多省略一次重复搜索。条件冲突就重开，旧记录不擦除。

课程上层按固定顺序打散后取前 3/4 探索，剩余部分用于复核。底层已经读过训练集，不能把内部复核称作陌生题测试。真正的考试另有题本。主线使用 CPU，当前课程会针对局部工作台多轮练习，并在进程内冻结。尚未实现跨会话保存整套课程或无限流式增量接续。分词遇到陌生表面词会保留字符地址，不能据此宣称已经完成任意新词的实时跨房定位。

## 5. V 型冲突的两个入口

| 入口 | 什么时候触发 | 允许使用的证据 |
|---|---|---|
| [遮词追问](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask.rs) | 遮去一个词，发现可区分条件，另例追问排除了原候选 | 可见原文、另一例的老师反馈、独立对照 |
| [训练原文复核](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/tutor.rs) | `Tutor::descend` 遇到 `State::Conflict`，直接交给 [Feedback](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict/cycle/feedback.rs) | 正确训练路径提出的条件与原文行号，发现集负责提名，复核集只验收 |

第二条路不要求第一条路提问成功。两者共用 [contrasts_where、resolve、infeasibility_margin](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict.rs) 以及 [ConflictRoom::fit](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/grow.rs)。这两条路与 `Ledger.conflicts` 的同题位置冲突计数也要区分。当前没有把任意日志中带“冲突”二字的事件都送去分房。

### 从复核失败到下一次作答

1. **记录来源。** 按读出字段和排序后的条件去重。条件可以包含相对位置。每组保留发现侧、复核侧的支持与不符行号集合。多次复习同一行不会变成新证据。缺一侧时暂存，不借复核侧补发现样本。
2. **求同求异。** 目前要求每对原文等长、复制位置集合相同、只变一个词、后文绑定不同，且能无歧义地搬回同一组位置。必须保留共同读出。新入口还要求冲突读出在另一侧消失，并出现替代的正向读出。两个独立对照必须来自四个不重叠的原文行号。只有缺失没有替代、位置含糊或缺第二对时，不开房。
3. **检查容量。** 对发现集中的相关位置布局拟合局部 3D 读出，冻结后核对基准解。候选读出轴不全或原解不能还原时暂缓。读出阈值为 0.5。把正负约束统一写为 \(a_i^T x\ge b_i\)，其中 \(\|x\|=1\)。如果找到非负权重满足

   \[
   \sum_i\lambda_i b_i - \left\|\sum_i\lambda_i a_i\right\| > 0 ,
   \]

   由柯西不等式，当前冻结读出下不存在这样的单位向量。代码使用归一化证书，阈值为 \(10^{-5}\)。没有证书时搜索可行方向，找到就复用原空间。有限采样找不到解仍属未定。证书只适用于这个局部解码器。
4. **试房。** 仅在证书成立后用共同读出作锚点，对变化部分追加 +3D。第一对原文训练局部分支，第二对读回核对。两个单元需经 SO(3) 映射选回自身，且分别还原两套读出。旧局部解码器与旧坐标保持冻结。试房失败就丢弃试验对象。
5. **验收选路。** 新入口对两侧各要求至少两条发现样本和一条复核样本。一年级还要核对变化字段对应的获准原句，重复来源不能跨组充数。只用发现样本训练局部 81×81 门和绑定器，原始与匿名视图选择一致、两侧位置与读出全部复核通过才启用。相同条件下只因位置而不同的同组读出共用选路，作答时重新找人。
6. **作答与保护。** 同时检查输入条件、已有共同读出和适用范围。带相对位置的条件必须能定位到唯一出现位置。已确认的指针不能被改写。新旧分支给出冲突提案时保留原草稿。提案计数与最终读出变化分别记录。新结论不会倒灌为训练原文。

待探索记录只在当前课程内保留。再次调用固化时从冻结训练历史重建，尚无后台补课或跨进程续学。若新增教材后全部卡在第 2 步，先查看不同原文是否真的提供了可对比条件。不能为得到非零开房数伪造反例、手工指定角色、调低证书标准或把测试答案移入训练。

## 6. 本次接线后实际观察

[五种子运行摘录](../data/grade1_qa/teacher/v_conflict_run.txt)基于原有题本。下表只算新增的原文复核入口，每行是种子 31。第一列按读出次数计，接下来三列按条件和字段分组计。一个组可以提供多个可跨位置搬运的对照。

| 课程 | 送达 | 去重 | 发现集缺一侧 | 无合格对照 | 几何检查 | 可复用原空间 | 启用新房 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 一年级原课 | 157 | 97 | 8 | 89 | 0 | 0 | 0 |
| 加已有生活问答 | 285 | 169 | 7 | 162 | 0 | 0 | 0 |
| 韩信 | 28 | 16 | 7 | 8 | 3 | 3 | 0 |

原课 157 次记录在完整训练集中都能找到两侧，但其中 8 组只看发现集缺少一侧。例子是“什么”与“了”的关联。完整原文有 11 条支持、17 条不符，这个条件被不同问句重复提名 6 次。没有证据证明“了”需要两个语义房。不能通过屏蔽虚词来消除这项诊断。

五个种子里，韩信每次都有 3 个对照接受几何检查，都可复用单个 3D 空间。种子 101 有一个门通过验收，在常规 9 题和组合 1 题提出分支，最终读出改变 0 题。其他种子没有新门通过。原来的遮词追问入口在其中 4 个种子各产生一个局部试房，二者不能合并报作新入口的成绩。

五次累计整题正确数与接线前相同。韩信常规 150/150，组合 23/30。原课复测 24/260，加已有生活问答复测 17/260。两套一年级复测均包含 20 次换位测试，全部未通过。当前瓶颈仍包括能提供独立对照的训练材料和只接受单词位差异的提取器。实验没有区分这两项各自造成的影响。

[反馈模块的测试](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask/conflict/cycle/feedback.rs)使用隔离的数值样例，验证同一来源重复提交不能跨过证据门、带符号的条件不能绑定错误位置、原空间可复用时保留旧解、几何矛盾确实能触发 +3D、已确认结果不能被分支推翻。该样例未加入课程，不算教材自发分房。

## 7. 可选的语言启蒙阶段

`train-school grade1 --primer` 先从空白状态学习[启蒙问答](../data/grade1_qa/primer/README.md)，再保留这份冻结读者学习一年级。两段均使用默认两跳主线和自己的海马体、关系词、证据集合、捷径与分支。默认不加此选项时维持原训练方式。

- [continue_switch](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) 为底层、中层、上层分别建立新工作台，复制重叠位置块、共享块、查询向量、同词形与词位引用权重，以及 Raw、Memory、Reading 投影。旧推理块已经含共享修正，恢复训练块前先减一次共享修正。局部房号、结构候选号和情境标识均不按编号复制。
- [prior_reading](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) 在每个新问句上调用冻结的旧关系层。旧读出的编号偏移当前课程的全部读出帧数，在选句端作为独立操作数使用。它们不能参与新课程的原文见证计数。没有把两个阶段的局部空间直接相加或将旧题答案拼接给新题。
- [Graph](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) 在训练与作答时使用相同的挂接方式。审计模式在当前权重下单独遮掉启蒙读出。关系搜索访问统计描述当前课程，未包含调用旧读者的额外开销。第一阶段另行统计，不能据此推算两阶段总耗时。

## 8. 修改前后的回归清单

- 检查 `train-school` 默认路径是否实际调用新逻辑。诊断命令、旧消融入口和测试桩单独列出。
- 保留同词多位置、不同关系坐标、原始和匿名视图。检验换人、换位、反转语态、阶段变化。变量名里带 Room 不等于它确实来自语义房。
- 不增加手写角色、关键词、同义映射或人工分区。训练语料可以由老师编写，学生自行发现条件。老师给出问答或裁定，不能把题目对应的正确关系图塞进模型。
- 分开核查来源数、去重条件数、独立对照数、几何检查次数、试房数、启用数、提议和改读出题数。检查原文不符是否被误算成老师明确否定，检查匿名与原始视图是否被算成两份来源。
- 复查稀疏与全量的一致性，遮盖输入验证它确实参与计算。检查旧读出、旧坐标和原文前缀保持不变。保留错误轨迹供比较，禁止把无闭环推测写成知识。
- 先看逐题输出，再看总分。能复用、能少搜、能换人推理、能主动提问、能自解释是不同验收项。不能以训练损失下降替代这些验证。

### 复现

从仓库根目录执行。默认种子为 31、57、101、2048、20261213。追加 `31` 可单跑。加 `--show` 查看逐题提交。`--no-feedback` 关闭 `consolidate` 及一年级新增中层更新，保留基础跨句回传与遮词追问，不能把它当作单独关闭 V 分房的消融。

```powershell
$env:CARGO_PROFILE_RELEASE_LTO = "false"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
cargo rustc --release --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- -Copt-level=1 -Ccodegen-units=64
$exe = ".\hermitcrab_rs\target\release\hermitcrab_rs.exe"
& $exe train-school grade1 --audit --check-context
& $exe train-school grade1 --audit --check-context --life-qa --keep-rounds
& $exe train-school hanxin --audit
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- self_explanation:: hippocampus:: matrix81_learning_sim::tests
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- --ignored --nocapture --test-threads=1 grade1_qa::bidirectional::memory_audit::
```

[分房前只读核查](../data/grade1_qa/teacher/conflict_audit.txt) · [逐层反哺基线](../data/grade1_qa/FEEDBACK.md) · [韩信早期实验复盘](HANXIN_CYCLE_REVIEW_20261213.md)

## 9. 积木分词与关系发现的接线核查（改动前）

2026-12-13。范围为 `train-school grade1 --primer` 两段课程。只观察已有算法，未改变训练和作答。下文所说的“契合”指用同一段原文的左右部分夹住不同的候选，能还原分别出现过的子句。完全相同的框架只记一次。这是一种可检查的分词证据，不能单独证明语义相同。

### 现有路径

| 位置 | 当前行为 | 缺口 |
|---|---|---|
| [海马体初学](../hermitcrab_rs/src/domain_mining/lexicon.rs) | 挖掘最多 5 字的片段，统计凝聚度和边界。部分弱候选还要检验 [双侧接口](../hermitcrab_rs/src/domain_mining/interlock.rs) 与两个独立同伴。动态规划最大化整句切法的总分 | 强候选可跳过同伴核验。短词得分可以累加，等分时严格大于才更新，可能留下较短切法。没有统一的“同样契合时保留更长片段”准则 |
| [流式补词](../hermitcrab_rs/src/hippocampus.rs) | `rescue_frame_spans` 只合并连续单字中的 2 至 3 字，要求同批同框有不同且互不包含的填充项。旧词频参与部分过滤 | 不会跨过一个已切出的多字块重新试拼。旧语料的完整替换框未加入该轮比较。分词表接纳、句房登记词 ID、语义空间定位是三个操作 |
| [初始关系发现](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs) | `reusable_spans` 直接读句房原文，保留重叠片段。左右邻字都要有变化。两词至少在两个不同框架中可替换，框架剩余长度至少两字。按长度乘框架数排序，筛掉嵌套对 | 框架是去重的前后文本，未要求来自独立篇章。固定句首的片段可能在比较前被过滤。结果没有反向校正海马体分词 |
| [事件编码](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) | 单独用问题建词表，训练回答中可复制的片段也会影响词界。先过滤重叠候选及内含短候选的长片段，再补复制项和重复尾部。读取时从当前位置贪心最长匹配，连续陌生单字会拼接 | 已删的长候选无法靠最长匹配恢复。尾部和陌生片段可能含标点。上下文标签还依赖总词数和绝对位置，一处分歧可使别处失配 |
| [选句与跨句](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) | 直接用海马体切问句和原文，调用 `occurrences`。事件读出可横跨词界，标签挂在候选句片段起点。[跨句图](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) 按原文词形连边 | 片段起点挂标签不能代替完整的词位对齐。选句去掉逗号等标点后拼接，片段匹配可能跨越分句边界。切分改变后同词引用、图边、位置块和 27 个位置的窗口占用都可能变化 |
| [记忆和坐标](../hermitcrab_rs/src/hippocampus/consolidation.rs) | `LocalIndex` 先按词形找桶，再看有序邻词。课程构建时建立索引。原词哈希、记忆位置、已挂关系独立进入 [注意力](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) | 新词尚无桶，邻词无法直接为它定位。[引擎定位](../hermitcrab_rs/src/engine.rs) 需要已有词 ID、锚点和目标空间。当前课程自己的局部房间编号不能直接传给另一套引擎 |
| [反哺与迁移](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs) | 复核结果可触发冲突处理和捷径。第二段可以调用第一段的冻结读出、复用部分参数 | 没有给分词候选发回接受或重切的证据，也没有随生词更新课程位置索引。第二段重新建立海马体，不继承第一段的切词词典 |

另有 [大语料积木 DP](../hermitcrab_rs/src/real_recursive_flywheel.rs) 在独立飞轮实验使用。它仅统计 2 至 3 字、至少五句支持的候选，不能直接解决当前启蒙课的初见词问题。

### 原题实测

种子 31，使用默认两跳、反哺、原始练习频次，启蒙完成后继续学一年级。对每道题仅比较问句，在两个序列中去掉标点、跳过空项，并断言拼接后都与去标点的输入一致。下表的分母是题次。两路切法不同的题中，可能只有一处边界不同。混标点按清洗前事件词位是否同时含字词和标点统计。

| 题本 | 题次 | 两路词界不同 | 事件词位混标点 |
|---|---:|---:|---:|
| 启蒙练习 | 48 | 48 | 30 |
| 启蒙新组合 | 16 | 16 | 8 |
| 启蒙追加复查 | 16 | 16 | 6 |
| 一年级练习 | 64 | 51 | 12 |
| 一年级同课复测 | 32 | 30 | 3 |
| 一年级新课 | 16 | 13 | 2 |

启蒙初始关系对有 19 个不同的成员词形。“按下开关”和“关掉开关”没有海马体整词 ID。已有的“乌鸦”在一年级“乌鸦怎样喝到了水？”中也被事件层拆成两字，选句层保留整词。两路分歧不能直接解释答题得分。

### 复用证据能否找回生词

给每题单独重建一份启蒙海马体，流式加入当篇原文和当前问题，在副本上重跑现有 `reusable_spans` 与 `discover_pairs`。不提供测验答案，不登记指定词，不把结果交给作答路径。该检查扫描副本中的原文，只用于判定已有算法能否发现候选，不能据此宣称实现了在线增量学习。

- 四道相关问题中，“木块”都能与“红球”“蓝球”“皮球”分别共用“＿原来在桌上”“＿到了手里”“＿回到桌上”。拿起、放下两道位置题还可匹配“＿在哪里”。同一副本的分词仍为“木｜块”。三种旧词共享这三种句式，不能算九种独立句式。
- “准备折纸船”和“按下开关”也能在“小明＿”“小芳＿”中替换。这类证据支持把整段当作可复用的动作短语，不能仅凭这两个框架合并二者的含义。
- 后续验证可先比较整句能否由不同原句支持的片段无损拼回，复用证据相当时优先覆盖更多字。完整长片段保留子片段的原文起止位置，遇到内部差异时能重新展开。分词提名、语义定位和永久写入分别验收，测验期间的临时尝试与正式记忆隔离。

[逐题词界和副本核查日志](../data/grade1_qa/primer/block_audit.txt) · [诊断代码](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/memory_audit.rs)

```powershell
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- --test-threads=1 --ignored --nocapture trace_block_boundaries trace_primer_oov
```

## 10. 问答主线的积木分词与生词定位

本节记录第 9 节核查后的实现。适用范围为 `train-school grade1` 的统一训练、启蒙迁移和阅读测验。独立的韩信事件实验仍用它原有的事件词表，作为回归对照。大语料飞轮的三字统计器也未替换。第 9 节保留修改前的观测值。

### 从跨句证据到共享词界

1. [blocks::memory](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs) 在入句房之前对原文和训练问题执行已有的 `spans_from`、`discover_pairs`。保留的替换对为分词提名，词表不接触测验问题和评分答案。与从前相同，训练回答用于学习问答任务。初始关系房仍由模型自行发现。
2. [词表动态规划](../hermitcrab_rs/src/domain_mining/lexicon.rs) 比较整段的累计得分。经跨句证实的块沿用在线词表的按字数计分方式。总分相同时优先选择块长平方和更大的切法。普通凝聚度候选仍有五字窗口，完整替换证据和在线接纳的词没有这个长度上限。一个长块若能拆出已有多字子块，[编码器](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) 会保存内部字节范围，独立引用子词的词形参数。子词不额外占用 81×81 的位置。这一版自动展开一层。
3. [Frames](../hermitcrab_rs/src/hippocampus/frames.rs) 在旧句房上记录按标点分隔的左右全文和实际词形。输入新原文时匹配已知前缀，再检查后缀。候选至少两字，框架剩余至少两字，同一旧词和候选要共享至少两个不同框架。允许跨过已有词重新拼接。两个框架可以来自同一篇文章，不能据此推断它们是跨篇的独立语义证明。
4. [海马体](../hermitcrab_rs/src/hippocampus.rs) 的流式摄入会积累尚不充足的替换证据，重读相同框架只计一次。原有的单字补词仍作为另一条途径。入新句只追加记录，不改写旧句的词位。第二阶段继承旧词形、ID 前缀、词典和框架，复核通过的捷径只能巩固已出现的条件词。旧句的位置倒排、频率和老师反馈不复制为新观察。
5. 阅读时只用当前可见的原文提名生词。问题和候选句使用同一份临时词表。当前事件层、旧课程读出和各层选句用同一组问句词位。原始题面另存，逐层反哺按带原标点的题面匹配，读出标签以候选原句判断跨度。临时视图包含自己的词 ID 和位置索引，题与题之间不积累推测。早期保留的实验入口不使用这条选句链。

### 局部几何与证据边界

- 每个训练关系房保留自己的原始 3D 坐标。只有在同一房里找到至少两个不同的契合词，且它们给出的方向非零，才把这一房的坐标导入 [Dynamic3x6Engine](../hermitcrab_rs/src/engine.rs) 的局部副本，调用 `admit_oov_word_into_space`。不同房间分别计算。锚点不足时仍可识别词界，不补造方向。
- 位置记忆与语义坐标分开。旧课和新课的房间分别编号。[事件读出](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda.rs) 使用本课的原有 Room 投影，[选句注意力](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) 通过 Ground 区分词所在的语义房与问答读出编号。原词、各房坐标和命中的位置各占独立操作数。
- 当前生词位置是由共框推测出的方向，不能拿去充当后续推测的独立证据。题内按需导入与扩容不修改冻结房。旧词投影保护、3×6 闭式定位、拥挤后增长 +3D 由单元测试分别检查。小题实测并不意味着实际触发了扩容或 V 型冲突。
- 单个工作台仍为 27 个位置。当前实现没有把整套课程持久化到磁盘，也没有自动重训所有旧句。新课程从原文建立自己的初始关系房，不能把继承的旧房算成新发现。

复测数据和消融对照见[积木分词复测](../data/grade1_qa/primer/BLOCKS.md)。

## 11. 按需展开积木

这一节取代第 10 节第 2 条中自动展开一层的做法。作用范围为统一问答入口。旧的单句事件实验仍单独运行。

**初读。** [Encoder](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) 不再把子词权重无条件挂上整词的位置。整块占一个位置。独立的原词、句房位置、局部关系坐标、读出与跨句信息仍然保留。[Loop::answer](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) 先完成稀疏选句。当前抽取题训练规范要求非空原文答案。初读空答时将所有候选交回复查。非空时只复查跨句前后结论不同、已访问底层和上层结论不同、或选中后底层单独不认可的句子。未被质疑的选句位保留。空答触发复查的约定不能直接推广到允许无答案的任务。

**定位差异。** [Layout](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs) 比较问句和待查句中不同的块。用原分词器排除整个父块，查找次一级无损切法。子块须在对面作为独立词出现，或以至少两字的片段在另一块中出现。相同的表面词统一展开，重复出现仍各占位置。每层只拆当前块，细读未决时继续下一层。候选切法用的是词形重合，可能碰巧重字，不能作为词义证明。单次严格变短且保留完整原文，任何一行超出 27 个位置则保留上一次判断。没有用固定语义词表或人工指定某个字是否重要。

**细读。** 展开后按新序列重新生成词位、原词引用、记忆命中、关系读出和跨句边。两个局部 81×81 工作台分别读取当前句和带有其他句响应的视图。训练时在原训练问答中探索可对照的切法，沿用原题的正负选句反馈。训练视图是同一来源的练习，不能增加独立证据。对两层同意但答错的训练判断，按肯定与否定方向记录较弱一层到阈值的最大距离。作答时仅当两层同意且较弱的距离严格超过相应错误记录，才结束该句复查。这是训练内保护，不是独立验证的置信度。两个工作台共用练习题，不能视作两份独立证据。

**检验。** `--no-reread` 只关闭作答时的细读，保留相同初读训练过程。`--audit` 同时保留初读、同一细读工作台不拆块、真实展开三个提交，待原有评分器打开评分依据后逐题比较。另在每层分别隐藏各子词的已学词形参数，原始地址、词序与房间信息保留。这项诊断只测当层的选句影响，不等同彻底删除词义。所有对照结果均不回流。诊断下的稀疏与稠密一致性校验仍针对初读。细读使用完整的局部评分。旧的初读注意力调用数不包含新工作台和对照的开销。

[同权重复测与局限](../data/grade1_qa/primer/REREAD.md)

## 12. 整题课堂与老师反馈

统一问答入口可选 [整题课堂](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar.rs)。课程训练后、正式复试前，学生保存选句草稿与实际工作台读出。程序老师只批已交原句和整题。学生可查其他读法、保护已认可部分、提出对另例整答的疑问并复交一次。只在整题核准后尝试复用干预或更新局部 81×81 副本。老师没有提供的句子不能直接拿来做梯度目标。已否定的提交留在记录里，试算不会成为原文证据。

检查实现时分别核对课堂首答、只移除错误项、修订、旧例回放、后题首答、无老师复试。检查追问时对照同一初始模型关闭追问的结果。检查另例检索时查看实际共词以及是否区分了候选，不能把同一条观察反复当成新证据。海马体、分房和低层片段的既有训练保持原样，本次新增整题经验仅在本课程的进程内有效。详见[训练隔离、复现与局限](../data/grade1_qa/CLASSROOM.md)。

## 13. 整题经验逐层反哺

本节更新第 12 节的反馈范围和另例选择。课堂中的[三层复核](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar/cascade.rs)按上层、跨句中层、底层的顺序传递已批位置。接收层必须独自复现，未通过的位置到此停止。局部试调要复算受影响的上游判断并保护此前已通过的练习。整答获准且正选句全部通过后，原文才能成为课程内的复核来源。关系提名来自学生实际挂接的读出，按原文核对位置。旧提名也可由新来源复核。冲突进入分房复核，满足独立证据和闭环要求的条件关系才进入海马体。新反例可停用旧捷径。复试不能反哺。

课堂逐一撤去待证关系和词形权重，检查哪些操作数会改变有分歧的选句。提问要求两题的分歧都受同一操作数影响，且另例能够区分候选。未找到另例的分歧保留待查。没有为特定字词设例外。复现、统计口径和限制见[逐层反哺实验](../data/grade1_qa/CASCADE.md)。
