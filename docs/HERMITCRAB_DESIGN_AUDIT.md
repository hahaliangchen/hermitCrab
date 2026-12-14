# 寄居蟹的核心设计，当前实现到了哪一步

后续[整机装配方案](HERMITCRAB_ASSEMBLY_PLAN.md)列出同一作答入口中的数据传递、分支选择、反哺和联合验收。方案尚未接入模型。

2026-12-14 · 代码基线 `8cc44d8` 加本次工作区 B15–B21 · [设计基准第 0 节](HERMITCRAB_CLOSED_LOOP_SPEC.md#0-核心设计基准) · [调用量明细](HERMITCRAB_DESIGN_COST_AUDIT.csv)

**目前没有足够证据判定整套数学构想有效或无效。** 现有程序能够形成局部关系、调用旧知识、做跨句接力和部分反推。在本次审查的作答路径里，还找不到一次完整记录，能证明所有参与词位一起进入顶层、顶层关系通过检验后实际决定了各角色怎样下潜，最后所有结果又回到同一事件上核验。

最直接的分界在[正式答题函数](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1237)。当前模型先为每个候选句算分，加入两跳作用，按需复查，再返回超过阈值的原句。[输出处](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1411)消费的是选句结果。正确抽取原句有任务价值，但这条路径没有要求模型先给出共同的顶层关系，再用它逐支求解客观词。

## 一、按实际调用顺序复盘

范围为 [train-school 入口](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs#L957)中的 `grade1`、`hanxin` 和直接相关模块。重点核对 B20/B21 使用的启蒙接一年级、两层、跨关系与重读配置。其他年级、独立原型和文档中的实验只作局部证据。下表的“未接通”限于所查路径，不断言其他目录里不存在相似算法。

| 设计要求 | 已有实现与证据 | 仍缺哪一步 |
|---|---|---|
| 词位独立，主体可重现 | [编码](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L199)按词位挂接不同房的向量。[动态通道](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs#L2171)保留同房多向量和原词顺序。B20 的测试记录可以追踪具体原子 | 正式通道没有逐层贯穿的“原出现 → 实体绑定 → 当前角色 → 下级关系”记录。同一人出现两次和两个人同名，尚缺端到端区分与回查 |
| 复合关系保持完整，关系本身可架桥 | [海马体](../hermitcrab_rs/src/hippocampus.rs#L810)发现多词跨度。[槽房](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L828)要求成员重分词后恰好一个词。[角色桥](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L889)依赖共有成员或双侧文字锚框 | “外形”和“食物也”这类跨度在建房时被拒。新课 80 次没有 PS 房，换位 20 次均有房但没有匹配锚框。仅匹配房型或放宽文字条件尚不能验证不同事件的共同作用 |
| 关系再组成关系 | [K/K2](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L542)组合并验证关系，可[解码参与的构成房](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L371)。[A](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L721)从替代路径提取跨篇共用的角色类型 | 这些是可用的上升部件。20 次换位中有 18 次不同 PS 角色的词位出现完全相同的 A 向量集合。原词、其他通道仍在，尚未证明顶层能保留各自的作用与方向 |
| 不同事件可经共同后果相遇 | [H](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge.rs#L142)验证同步激活的读出。[G](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/next.rs#L83)寻找不同来源共同推出的组外结论。[课堂读出](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs#L210)会进入问答路径 | 启蒙 H=4、G=0。一年级 H=0、G=0。64 条记录中 15 组完全同步的读出各仅出现两次，达不到两次发现加一次复核。该证据不足以判断更高层关系是否可学 |
| 所有词位上升到共同空间，验证整体关系 | [打包](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs#L2239)从第一条有效行取共享问侧，分别收集各候选行。[双层注意](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs#L2589)计算问句到各句、再到其他句的有向作用 | 动态 D×D 通道和两个打分阶段都不能充当顶层已确认的证据。未见本题全部参与者的统一关系假设、竞争解释及其通过或拒绝记录。73 次问侧有仅后续行出现的 A，试补后全对数未变 |
| 顶层通过后分支下潜 | [按需读取](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L832)按选句阈值拉取下层分数。[K 交点](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L860)可核对局部构成。[独立五年级原型](../hermitcrab_rs/src/school_grade5/relation_unfold.rs#L193)有按上下文找具体绑定的实现 | 前者由候选句分数需求驱动，后者属于[另一入口](../hermitcrab_rs/src/school_grade5/mod.rs#L113)。尚缺本题顶层选择实际缩小下级关系范围、分别求词并核验主体一致的路径 |
| 下潜冲突反哺原关系 | [重读发现](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs#L138)增加关系，[重新判断](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1203)保留原基础分复算。B20 留出重读改对 6、改错 2 | 争议由选句差异触发，影响可传到未争议项。尚缺“哪个角色的哪条分支不成立 → 退回哪一层 → 哪条替代关系得到独立验证”的记录 |
| 旧知识保护、迁移与追加 | [旧房继承](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L394)、[启蒙读出](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L150)、[阶段间分词反馈](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L800)、[继承双层矩阵](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1044)和[课堂捷径](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs#L162)均有实现 | 不能把继承、命中、产生帮助视为同一步。尚缺从一条已验证旧关系到后来未见事件的再定位、因果贡献和旧能力复测。B14 关注的本篇临时房仍需区分是否具备固化资格 |
| CPU 流式局部学习 | 已有局部空间、冻结和新增 3D 的机制。[训练入口](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L281)先构建课程语料，[双层训练](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1105)反复遍历已打包的训练题 | 现有课程实验可以测局部方案，不能代替“每来一条只更新相关局部、无需全量重练”的在线成本与保持率测试 |

[原始五种子作答诊断](CHAIN_AUDIT.md)记录了 320 次训练作答和 260 次留出作答。当前正式提交全对分别为 320 和 34。[B21](BRIDGE_PROBE.md)对齐了同一批次的桥计数。种子是重复运行，留出部分为 52 道题各运行五次。按答案事后选择的降权组合只能定位问题，不能充当模型自主推理的成绩。

## 二、影响三个目标的具体证据

### 1. 计算量的统计漏了一段正式执行

[稀疏读取](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L832)会记录被访问的上中下层，日志按[这些计数器](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L478)输出。开启双层关系注意后，[下一段正式代码](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1278)重新调用底层、为每个根候选构建中层输入并重算上层。该段位于审计分支之前，关掉审计仍会执行。

B20 配置有中层。设一题有 `n` 个候选句。[incoming](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L210)逐个排除当前根句，每个根又给其余 `n−1` 句评分。这段代码另有底层 `n` 次、中层 `n(n−1)` 次、上层 `n` 次评分调用。它们没有加回上述稀疏计数器。

| 260 次留出作答 | 上层 | 中层 | 底层 |
|---|---:|---:|---:|
| B20 日志中稀疏阶段的计数 | 1,350 | 732 | 932 |
| 之后构造双层注意输入的评分调用，按代码和题长推算 | 1,350 | 5,760 | 1,350 |

复核方式见[分种子和题组明细](HERMITCRAB_DESIGN_COST_AUDIT.csv)。依次提取 B20 每份种子日志的训练、同课、新课、换位四行“实际注意力调用”，逐组核对上层计数与 JSONL 中 `text` 的总句数一致。对每条记录独立求 `n(n−1)` 再求和。留出中层为同课 3,760、新课 1,600、换位 400。

这是调用点计数，未包含建房、检索、额外两跳算子、重读及审计对照，不能直接换成耗时或浮点运算量。排除不同根时输入也可能变化，不能把 5,760 次全部视为可删除计算。**先查两条路径能安全共用哪些中间量，再测实际净收益。** 保留所有词位并不自动降低计算量。如果顶层仍枚举所有词对，或多条下潜路径反复访问同一子问题，收益可能被抵消。

### 2. 旧参数不变、旧知识可达、旧题仍对需要分别验证

[HippocampusPrefix](../hermitcrab_rs/src/hippocampus.rs#L72)检查旧句房文本、轴、已有倒排位置及向量前缀等。它没有覆盖所有分词决策、可训练读出、路由竞争和最终答案。B20、B21 的作答前后检查支持只读边界成立。

[启蒙评测](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L768)发生在一年级学习之前。[第二阶段评测](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L831)检验一年级练习、同课、新课和换位。要测跨阶段遗忘，还要用**学完新阶段的同一个系统**重答相同启蒙旧题。重跑保存下来的旧模型只能作为参照。B20 一次事后调权使训练答对数从 320 降到 270，说明读出变化会影响旧表现，不能把它报告成在线训练已发生的遗忘率。

### 3. 继承到旧信息，距离持续获益还有多远

B20 中有 122 次留出作答使用与训练题重合的门控键。相对只加入新关系，合用旧门控使 74 次连续分数改变，只有 1 次选句改变且仍错。键只标识方向和通道对，不能当作跨阶段同一语义关系的身份证明。当前结果只约束这一处门控，不能据此否定分词、旧房或其他路径的贡献。

## 三、怎样让理论真正接受检验

以下是建议的验收方案，尚未实施。实施时先固定样本、干预、资源预算和通过阈值，保留没有参与设计的新材料。**先证明决定是沿目标路径作出的，再评价这条路径是否划算。**

### 第一步，用一个可反驳的小实验验明路径

沿用设计基准中的授职事件，在不同人名、不同领域和相反方向的独立事件上学习。保留一个从未训练的领域或组合。受益、受损、风险和反常情况只用于构造对照与事后评测，不能变成程序中的关键词或人工关系表。

| 成对改变什么 | 必须能看到什么 | 哪种现象说明尚未通过 |
|---|---|---|
| 换姓名，保留关系 | 上层关系可复用，落回的新名字随输入改变 | 固定返回旧人名或旧句 |
| 姓名相同，交换施受者 | 主体绑定与目标实体一起翻转，两个同名词位都可追踪 | 只保留一个人物或始终选第一个名字 |
| 同一主体重复出现，再加入同名异人 | 出现位置独立，实体归属由关系证据决定 | 同名自动合并，或同一人被无故拆开 |
| 更换事件用词，保留共同作用 | 不同下层路径可到同一个已验证的上层关系，且各自的特殊后果仍在 | 只凭文字锚或共同房型相遇 |
| 固定下层记忆和输入，干预顶层候选或替换为同规模无关路径 | 有区分力的样本上，实际访问的下层分支随顶层解释改变，恢复后能复现。独立替代路径另记 | 顶层解释只在答案算出后生成，或始终全量搜索再贴解释 |
| 目标客观词在当前输入中未明说，但在许可记忆里可推得 | 记录定位该词所需的关系、来源和分支 | 只能复制原句，或把目标提前放进检索线索 |
| 降职却高兴，分别给出和撤去避险证据 | 保留职位损失，区分有依据的补充解释与证据不足 | 遇冲突清掉损失，或无依据补造避险事实 |

每一道题先封存参与词位及其原始跨度、实体绑定、每层关系与来源、顶层候选和通过依据、分支实际访问的房及被排除的房、回溯原因、最终词位和答案。再打开答案批改。检查每层可独立取回的原词位覆盖率以及角色交换、同名异人、重复词的正确率。覆盖率 100% 只代表没丢词，还要检查角色和方向。临时干预在副本中进行，调弱已分配关系保持正值，禁止把本题答案反写成规则。

### 第二步，同一条数据流检验三个收益

| 主张 | 需要的对照 | 记录与可能推翻主张的结果 |
|---|---|---|
| 大幅少算 | 同一实现的全展开参考、当前双层路径、按顶层分治的路径，以及数据、上下文、输出任务和质量可比的 Transformer。固定硬件与线程，区分冷启动和热缓存 | 同时报告每题访问房数、实际关系对、算子次数、CPU 时间、中位与 P95 延迟、峰值内存和每条新知识更新成本。分别增加无关知识、输入词位和分支数。如果整体成本没有下降，或降成本主要靠漏答和降质，该条件下未显示优势 |
| 保护旧知识 | 连续学习 A→B→C，保留每阶段前后的同一套旧题、旧关系和受保护参数快照。另测不存在冲突与真实知识更新两类情形 | 分报受保护位翻转、旧关系调用率、旧题正确转错数除以此前正确数、错转对数、各任务最差跌幅。分母为零记未定义。即使净分不变，成批丢失旧答案也要报告 |
| 新知识持续利用旧知识 | 同等新例和预算下，比较继承旧知识、从头学、仅保留相同分词，以及受控削弱相关旧关系与等量无关关系。训练和评测分别干预 | 记录达到同等质量所需新例数、学习时间、新组合正确率和旧题保持。追踪旧关系何时形成、在哪次新决策被调用、削弱后哪些结果改变。若去掉旧知识同样能学得一样快、一样好，且独立复验无差异，尚无迁移收益证据 |

“大幅”的数值、可接受的质量差和遗忘上限尚未由设计者指定。比较时应预先写定，不能从跑完的数字倒推门槛。当前没有同条件 Transformer 结果，也没有连续多阶段的完整保持与迁移数据。

### 第三步，怎样记录结论

- 词位丢失、没有顶层判定、下潜不受顶层影响，先记为**实现不符合设计**，写清首个失配位置。
- 必需的独立样本不足、干预没有可区分的候选、旧题未复测，记为**证据不足**，列出缺失对照。
- 路径确实生效、对照公平且可复现，仍出现错误绑定、成本反增或旧能力下降，才形成**对具体假设的反例**。写明样本范围、规模和适用条件。
- 通过一个最小实验只能说明这一段机制在这些条件下成立。计算、保护、迁移三项分别报告，不能互相替代。

后续每次修改在[主台账](HERMITCRAB_CLOSED_LOOP_SPEC.md)记录对应设计要求、代码入口、同题前后证据、受影响的其他节点、未验证部分和下一项可推翻当前判断的对照。
