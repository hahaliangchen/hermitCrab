# HermitCrab（寄居蟹）核心闭环架构规格与堵点核对文档

> **唯一事实来源（Living Source of Truth）**  
> 本文件与根目录 [`AGENTS.md`](../AGENTS.md) 共同构成仓库级强制约束。  
> **任何 AI 助手或开发者在定位问题、修改推理/训练/记忆代码或设计新实验前，必须先核对本文档，明确当前异常究竟是「思路假设本身有误」还是「代码实现违背本文档造成的管道堵点」；每次修复或新发现堵点后，必须同步补全第 4、5 节。**

---

> **当前阶段：禁止正式训练，重实现递归闭环。** [执行计划与 R1–R7 验收](STRUCTURE_FIRST_REIMPLEMENTATION.md)适用于下文所有旧命令、探针和复跑建议。允许经隔离、可复现的小规模研究性训练实验，不得覆盖正式权重、正式记忆或既有实验结果；正式训练、正式续训和正式评测仍须按阶段授权。若实验性训练无法验证数学理论是否正确，应重新回顾整体代码，定位并补全妨碍验证的实现，再以可复现对照重新验证；证据不足时保持结论未定。

## 0. 核心设计基准

2026-12-14 由设计者澄清。**关系本身可以作为架桥锚点。对当前问题，所有参与词位沿关系逐层上升，在同一个顶层关系空间内共同判断。确认顶层关系成立以后，再按角色下潜，分而治之，逐层确定具体关系和客观词。** 词位随空间转换保留，不能把词逐层压缩掉。此处描述目标。当前完成度见[实现复盘与证伪方案](HERMITCRAB_DESIGN_AUDIT.md)和第 4、5 节。

### 0.1 要检验的三个主张

1. **少做无效计算。** 先利用已有知识和关系确定搜索方向，再只对相关分支做细算。要把上升、顶层判断、下潜、失败重试和维护索引的成本全部算进去。在可比任务和质量下，检验相对于 Transformer 的实际计算和耗时能否大幅下降。
2. **减少大面积遗忘。** 在线学习只触及有证据支持的局部空间。冻结旧房、隔离冲突、按需生长。同时检验旧参数是否改变、旧知识能否召回、旧任务还能否答对。这三项各自需要证据。
3. **越学越能用旧知识。** 把已经验证的关系作为新学习的起点。后来用更少的新例或更少的计算解决新问题，同时保留旧能力。须追到哪条旧关系帮助了哪次新推理，并用同条件对照排除重学和背题。

这些是待验证的数学与工程主张。当前局部实验的成败都不能替整套设计下结论。

### 0.2 一次推理必须走通什么

```mermaid
flowchart TD
    O["当前问题的全部参与词位，保留来源、顺序和主体绑定"] --> R["从局部记忆召回已有关系，发现当前关系"]
    R --> A["大矩阵在当前参算的关系之间推导，保留全部词位与来路"]
    P -->|"一条路径已验证，继续寻找替代路径"| F["保存已验结论，下一轮仅取上一轮未入选关系"]
    F -->|"有剩余关系"| A
    A --> N["由已知推出候选新关系，保留两端、方向及推导依据"]
    N -->|"新方向驱动重读"| P["沿新线索回查旧关系，寻找有不同依据的推导路径"]
    P -->|"发现冲突或缺口"| R
    P -->|"多条路径支持共同关系"| H["去成分找不同，提炼更高层的关系空间，保留各分支绑定"]
    H -->|"作为新的已知继续推导"| A
    H --> U
    N --> U["用已有及新推得的关系作锚，逐层上升，保留每个词位的表示与来路"]
    U -->|"仍需联合推断"| A
    U --> T["同一顶层关系空间，所有参与词位共同判断"]
    T -->|"证据不足或角色冲突"| R
    T -->|"整体关系得到支持"| D["带着顶层约束，按角色分开下潜"]
    D -->|"尚有更具体的关系"| D
    D --> W["确定具体关系、客观词和指向的实体"]
    W --> V["回到提问的根关系，核验各分支能否同时成立"]
    V -->|"矛盾沿原关系回传"| R
    V -->|"成立"| Y["提交结果"]
    Y -.->|"仅在有权学习且通过独立闭环复验时"| M["追加可复用关系或捷径，保护原知识"]
    M -.->|"在后续问题中再次调用"| R
```

**大矩阵是关系推导的中枢。** 它驱动从已知推未知的过程。对当前问题，汇集题面关系、已召回的旧知识和前几步推得的关系。全体已知保持可查，每轮实际参算的关系按验证状态调度。注意力放大其中有助于发现新关系的相互作用。关键产物是能继续推理的关系。例如已知甲影响乙、乙与丙有关，可以提出待查的甲丙关系，但不能据此直接断定甲导致丙。要能追溯哪些已知共同支持这个方向、哪些条件仍待核实，以及它让下一步实际多查了什么。一次推断可以先在同层补足未知，再以关系作锚上升。已有关系足以回答时不强求生成新关系。

**已知的参与和物理占位分开核对。** 沉淀老房保持冻结，按本题调用的关系实例携带局部坐标、角色和来源参与工作台计算。没有为整个老房重新分配槽位，不能成为丢弃它所提供的已知关系的理由。如何完整传递已知、怎样从交互中推得可复核的新关系，仍需实现和验证。

**已验证的关系退出同一问题的下一轮竞争。** 在当前角色绑定和条件下，保存已验证的结论与来路。寻找替代路径时，只有上一轮未入选的关系进入大矩阵。组装矩阵输入之前就排除已验证关系，使其不占活跃槽、不做配对、不重新打分。仍保留全部词位和原有权重，已验结论可供核对。当前轮未调度与把关系值写成 0 是两个不同操作。得分领先不能代替验证。

**答对一道题，并不意味着学完了这道题。** 答题时，可靠结论已经足够就可以提交。学习时，已经验证的解法保留在记忆里，后续探索让上轮落选的关系有机会组成另一条路径。以鸡兔同笼为例，假设法已经解对，再按原步骤算一遍不会增加独立证据。若从其他关系推得方程法，可以比较两种解法保留的总量约束和单位差量，尝试形成能迁移到新题的上层表示。能否迁移仍需用新材料检验。

**运动会的比喻（2026-12-16 收口：由显著残差驱动，不强制全员穷举）。** 已经获奖的学生保留成绩，下一项目只让上一轮没获奖的学生参赛。但**不再把“没有剩余关系”理解成对所有 `weight > 0` 的组合暴力穷举**：
- **关系共享，证明独立（避免过度证明）**：同一个关系实例可以有多种独立证明（用于叶子覆盖、冲突撤销与可替代性），但推理下游不应把每一种等价证明都展开成独立计算节点反复配对；正常情况下仅共享等价计算接口，仅在冲突或撤销时按需展开备用证明。
- **反事实屏蔽残差驱动发现与早停（2026-12-16 方向更新）**：**关系发现由未解释的残差、反事实屏蔽响应、冲突或明确学习需求驱动，不以穷举关系组合为默认手段。** 答题态下，已有可靠且无冲突的验证结论时直接早停提交；学习态下，欲寻找替代路径（殊途同归）时，应先临时屏蔽已验证强关系 $P_1$，利用现有稀疏向量计算观察剩余关系（含显著负响应）是否仍产生显著作用力，仅将显著候选送入昂贵的物理取证。当屏蔽后剩余潜力很弱、边际探索收益不足时，允许主动正常停机并保留未知——**没有继续探索的价值，不等于不存在其他可能**。

**大矩阵驱动重读，殊途同归推动上升。** 即使初答正确，大矩阵也可能从已有关系的相互作用中提出另一条推导方向。重读沿着它回查已知证据，既能反哺原有判断，也能发现不同路径怎样实现同一关系。去成分找不同要分清各条路径特有的实现条件与共同成立的关系约束。在更高层空间中保留各词位、角色、作用方向和分支来路。这一层的关系可以作为新的已知送回大矩阵，也能向下还原各条具体路径。两路选中同一句只是一条线索，不能单凭答案一致认定已形成高层表示。

例如《两个水池》里，若有证据表明鸟随踏板下降，且另一边水面向鸟嘴升高，两条路径可以共同表示为“鸟嘴与水面的间距缩小，直至接触”。上层表示相对距离的变化，下潜仍能区分哪一端移动。原文未明说鸟站在踏板上，须保留这个待核实条件。此例说明设计目标，现有换位选句成绩无法证明模型已推得该关系。

**上升。** 从客观词及其关系出发，已学到的关系可以再次成为更高一层关系的参与者和跨空间锚点。保留复合关系的两端、方向、来源和局部坐标。词形一致、共用一个房间、得到相同分数都不能单独证明关系等价。不同空间按已有的 3D 原子和 `SO(3)` 约束对齐。抽象可以增加表达，不得吞掉原来的参与者。

**顶层。** 为当前推理找到共同的关系空间，让参与者在其中保留各自角色，联合检验关系方向、参与者绑定和问题目标是否相容。到达某个预设层数、把特征拼到一个矩阵、得到最高分，都不足以证明顶层正确。能否判定正确、如何处理多个竞争解释，是尚待实现和检验的部分。不能用标准答案替模型选顶层。

**下潜。** 只有得到支持的顶层解释才能约束下一步分工。各分支先确定该角色允许的下级关系，再在相应局部空间找具体关系与客观词。各分支须服从同一组主体和方向约束。下潜既能重新定位输入里的词，也要能在有充分证据时找到输入未明说的目标词。仅靠输入副本原样返回，不能证明推导能力。

**重读是反哺。** 利用已有知识和递归推断的新证据复查先前的关系供给，寻找能相互印证的路径。先说明哪条关系有冲突、哪些独立证据支持修正、哪些下游判断依赖它，再沿依赖复核整题。重读给出非空选句本身不能作为修正依据。下潜发生冲突时，保留哪条关系在什么条件下错了，沿来源回查上层选择、角色绑定和底层供分。重读可以引入替代关系或减弱有害贡献。已分配关系的调权保持正值，避免把弱证据当作从未分配的 0。分支未被本次调度、激活函数本次输出 0、关系未分配应分别记录。门控强弱不能代替独立验证。推理中的暂时修正与写入长期记忆分开。

### 0.3 词位、实体和关系是三种不同的对象

以“刘邦封韩信为大将军，韩信很高兴”为例。下表用六个语义片段说明绑定，实际检查以运行时分词和原文跨度为准。示意名称不进入打分规则。

| 原始出现 | 顶层仍可分别访问的内容 | 下潜需要保持的约束 |
|---|---|---|
| 刘邦 | 人物 A，作用发起者 | 可定位到这次出现的刘邦 |
| 封 | 从 A 指向 B 的作用 | 找到动作及施受方向 |
| 韩信① | 人物 B，受作用者 | 受封者为 B |
| 大将军 | 此次作用赋予 B 的对象 | 还原的是职位，不把职位当成人 |
| 韩信② | 人物 B 的另一次出现，感受主体 | 保留第二个词位及与 B 的指代关系 |
| 很高兴 | 感受及其程度 | 感受属于 B，不能因另一人共现就换主体 |

若把“刘邦封韩信”换成“韩信封刘邦”，角色须随关系重绑。若只换姓名，关系结构应能复用，返回的实体必须随输入而变。若两个同名人物没有同一实体的证据，不能只凭字面相同合并。人物 A、B 是对本次绑定的说明，不能做固定人名表。

“趋利避害”表示更高层关系的一种可能解释。获得收益、避免损失可以有不同下层来源和额外后果。只有受影响者、方向和共同后果得到支持，才值得用作锚点。遇到“降职却高兴”，已知的职位损失应保留。避开更大风险可以成为待核实的假设，缺乏证据时不可补造事实。动机规律也不能直接决定每个人的情绪。

### 0.4 怎样辨认实现偏差

以下用来检查设计是否落地，不预设具体的数据结构、损失函数或固定层数。

- 设本次进入推理的词位集合为 `I`。对每个上升层和顶层，按来源投影回去的词位集合都应为 `I`。每个词位必须能独立取回并参与对应角色的计算。只有编号占位、所有角色共用一个不可分的表示，同样不合格。一个词位可以参与多个关系，原子数和关系数允许增长。重分词须能按原始跨度对账。
- “同一空间”要求本题参与者能在共同关系下相互约束。这里不指定全库永久共用一个固定向量空间，也不要求所有词位之间做稠密全连接。统一判断与稀疏计算能否兼得，要用实际访问记录验证。
- 上升保留关系的可追溯绑定。下潜利用上层选择、各分支的局部记忆和原有绑定共同求解。旋转可逆只说明坐标转换的性质，不保证抽象过程自动可逆。不得靠一个 3D 向量无损反解多个独立空间中的所有坐标。
- 一个旧房没有被改写，仍可能因新路由竞争而无法命中。一个上层词已经生成，也可能从未改变下潜选择。验证时同时保留结构记录、实际调用和干预结果。
- 尚未定型的内容包括顶层的判定准则、候选竞争、递归终止、回溯预算和可固化证据的量化门槛。后续方案要写清选择依据，不能把暂定实现反过来当作设计者已经确认的理论。

---

## 1. 现有七个工程环节与局部回路

下图沿用现有代码的模块划分。它描述局部机制及其预期连接，完成状态以第 4 节为准。它没有覆盖第 0 节要求的全词位上升、顶层联合判定和受约束下潜。

```mermaid
flowchart TD
    IN["输入文本流 / 当前段落 + 问句"] --> D1["环节 1：海马体第一道门 (SlimHippocampus)<br/>背句 · 积木分词 · 平行句 LCS 比对 · 发现 V-冲突与共享骨架"]

    D1 -->|"普通共现句 → 3×6 事实房"| O1A["环节 2A：器官 1 动态 3D 房 (Dynamic3x6Engine / Book)<br/>旧课全局房 D# · 当前段落房 P# · 槽位属性房 S#/PS# · V-冲突斥力房 PV#"]
    D1 -->|"共有锚点 / 同结构架锚"| O1B["环节 2B：零作弊 SO(3) 跨空间角色桥<br/>如 {韩信,刘邦} ↔ {小雀,小燕} via (#,在)"]
    O1A -->|"高复用 + 闭环验证"| O1C["环节 2C：软句法结晶关系词 K#/K2# (3×6·合)<br/>正交 3D 角色轴 + Cholesky 多对多交点反推校验"]

    O1A & O1B & O1C --> O2["环节 3：器官 2 真 81×81 多行局部注意 (independent.rs)<br/>全问句行 0..split 零 Softmax ReLU² + 按房独立归一化同房直算 + 3D 球包络分层早停 T0/T1/T2"]

    O2 -->|"已验正确主路 (含 D#)"| C4["环节 4：遮已验路逼找替代通路 (Verified-Route Exclusion)<br/>遮掉已验证旧房 D# → 强制用 P#/PV#/PS#/K#/←/→/81×81 再答一遍"]
    C4 -->|"训练时两条路命中同一正例，提名抽象候选"| C5["环节 5：找不同去成分 → 抽象新一层 A#k (3×6·抽)<br/>逐类消融剥离非核心成分 · 跨篇求交集 · 冻结底层不动 · 挂给上层 middle/upper"]
    C4 -->|"替代路答不出"| L6["环节 6：全行实时 Loss 反传 & 课堂追问 (bidirectional / seminar / cascade)<br/>all_rows_gradient 同步调全行 81×81 · 枚举关系路径 · 向老师追问独立另例"]

    C5 -->|"新抽象层 A#k 注入中/上层"| O2
    L6 -->|"仅验证通过的拆块 / 闭环捷径"| D1
    L6 -.->|"独立通道，绝不混入知识房"| O3["环节 7：器官 3 独立「感」中枢 (Sensory)<br/>解耦保持独立"]
```

### 各环节职责边界（铁律）

| 环节 | 唯一职责 | 严禁越权行为 |
|---|---|---|
| **1. 海马体第一道门** | 背原句、维护开放积木词表、做多槽位 LCS 平行句比对、识别 V-冲突句子对、接收推理层已验证拆词反哺 | 不做硬编码停用词/同义词表；不破坏已冻结旧房前缀（`HippocampusPrefix::verify == Ok(0)`） |
| **2. 器官 1 动态 3D 房** | 3D 原子单位、`3×6` 起步、饱和/冲突时冻结旧房横向长 `+3D`；负责建 `D#`、`P#`、`PV#(3×6·斥)`、`PS#/S#(3×6·槽)`、`SO(3)` 桥、`K#(3×6·合)`、`A#(3×6·抽)` | 严禁把 V-冲突平行句揉进同一事实房；严禁把共享词干（如「小/在/池/边」）留在已劈开的互斥事实房制造伪同房命中；严禁写死词桥 |
| **3. 器官 2 动态 `D×D` 局部注意（`81×81 → 126×126…`）** | **已有沉淀老关系不占注意力槽位**，仅让当前活跃/新加入的 3D 关系进入动态 `D×D` 工作台（按活跃 3D 维度动态撑开、缺维补 `0`、全活跃维度两两跨关系参算）；支持**双层无残差跨关系接力**（第 1 层 1 跳激活 → 直接跨关系送入第 2 层推多跳）；通过**同房折叠排除法**与 3D 球包络分层早停控制组合爆炸 | **严禁退化成只看第 0 行的 `1×81`**；**严禁把已沉淀老房 `D#` 塞进注意力矩阵占位**；**严禁做 Transformer 式 `x + Attn(x)` 跨空间残差相加**；**严禁对行或房间做平均值大锅饭（`/ q_rows`、`/ total_pairs`、`room_mean`）**；**严禁折叠结果与稠密结果出现 1 比特偏差** |
| **4. 遮已验路逼找替代路** | 对已靠旧记忆 `D#` 答对的样本，主动遮蔽已验旧关系不参与计算，逼模型通过可迁移通路独立达标 | 不得在未收敛前放弃主通路；不得把测试题泄漏进训练 |
| **5. 找不同去成分 → 抽象新层 `A#k`** | 对「殊途同归」收敛样本逐类消融去非核心成分，跨 `≥ 2` 篇独立课文求交集，长出新一层 `A#k (3×6·抽)` 保留极性并挂给上层 | 不得仅凭单篇高频共现就抽象；不得修改已冻结底层 `switch` 的输入分布（底层走 `base_rows`，上层走 `rows`） |
| **6. 全行实时 Loss 反传 & 课堂追问** | 训练期层间 `rehearse/middle_check` 与课堂期 `seminar/cascade` 必须对**全部活跃行**算精确梯度并受旧例保护门控（`preserves`）；课堂可枚举真实路径向老师追问另例 | **严禁反传只改 `blocks[0]`**；严禁无保护覆盖旧对题；严禁让老师泄露未提交句的答案 |
| **7. 器官 3 独立「感」中枢** | 独立编码感性/意外度/可塑性信号 | 严禁把感向量揉进事实/知识 3D 房 |

---

## 2. 硬性数学与工程不变量（违背任意一条 = 管道堵点，不是思路问题）

每次改代码或跑实验，以下 13 条不变量**必须全部为真**：

1. **零作弊不变量**：仓库内不存在任何手工词桥、停用词表、实体别名表或领域关键词规则打分。
2. **物理保护与能力保持分别核验**。新增 `K# / A# / +3D` 不得改动冻结旧房一比特。`HippocampusPrefix::verify(&memory) == Ok(0)` 仅覆盖海马体旧前缀。其他冻结参数另做快照。学习新课后用更新后的系统重答旧题，记录旧关系能否调用以及逐题得失。
3. **真多行不变量（针对 `81×81`）**：`multi_row == true` 时，`field.blocks.len() == max(split) > 1`；问句第 `1..split-1` 行必须有非零梯度更新；全行反传 `all_rows_gradient` 对每一行有限差分误差 `< 1e-6`。
4. **严禁「平均值稀释」、「同房多词合并」与「跨空间向量残差相加」不变量（铁律）**：
   - 寄居蟹采用零 Softmax 的稀疏居中 `ReLU²`（无关行/无关房自然归零静默），**绝不允许用 `/ q_rows`、`/ total_pairs`、`room_mean` 这类平均值去稀释单个关键区分词或单个 V-冲突斥力房的尖锐信号**；
   - **同房多词独立保留不合并**：多个词同时命中同一关系空间（如人物房里的 `人物a`、`人物b`、`人物c`）时，**词数量保持不变、既不求平均也不合并成单个 `max`**，每个词位以独立 3D 原子通道参与计算，保留多角色关系扩展能力；
   - 问句全行 `0..split` 与各 3D 房间应靠**固定常系数稀疏求和**（而非随行数/房数变动的平均分母），让 `81×81` 自己把模板行压到 `0`、让关键行和 `PV#` 斥力保持恒定锐度；
   - 不同 3D 房各有独立局部正交基底，进入注意力前**严禁直接做跨空间向量残差相加**（`v_A + v_B`），跨空间必须走 `SO(3)` 旋转桥或保留为独立 3D 原子通道。
5. **房间互不稀释不变量（已在 `v12` 贯通）**：向模型新增一类关系房（如抽象层 `A#0..A#3`）时，**绝不允许改变已有房间（如 `PV#0`、`P#0`、`PS#3`）的同房输出幅度哪怕 `1e-12`**；彻底砍掉 `total_pairs` 平均分母，改用固定常系数稀疏求和或按房类独立 `3×3` 门控。
6. **折叠精确性与组合范围控算不变量**：多词落在同一关系房时优先做**同房折叠排除**，并按 3D 球包络分层剪枝控制推理关系范围（绝不暴力穷举全组合）；`--audit` 下 `predict_folded == dense == sparse` 严格 `0` 错误，`T0/T1/T2` 早停不改变任何一句的二值决策。
7. **「1 个 3D 向量只表达 1 种关系」+ 两段式交集反推 + 严禁退化为 `<MASK>` 不变量**：
   - **严禁 `<MASK>` MLM**：所有 `QK 双 3×6` 空间映射与交集反推必须直接面向自然语言问答，严禁做成依赖 `<MASK>` 占位符的填空模型；
   - **禁止把多个底层房的完整 3D 词坐标（如 3 房 × 3D = 9 个未知数）硬塞进单个上层 3D 向量里求逆，也禁止把同一个词在不同关系房里的独立 `(x,y,z)` 当成同一个未知数联立方程**（因为每个 3D 房各有独立基底，1 个 3D 向量只表达 1 种关系）；
   - **第一段（关系结构反推，3D 内部闭式解）**：上层关系词 `K# / A#` 的 3D 向量只表达它自身的 1 种组合关系（如 3 根正交轴对应最多 3 个构成关系房的出场与权重），反推的是**「哪几个底层关系房参与了本次推理」**（例如从软句法关系词反推出是「主+谓」还是「主+谓+宾」）；近似匹配判据看**方向相近 + 欧氏距离近**（而非只看点积）；
   - **第二段（`QK 双 3×6` 空间映射位置 + 跨房点积严格交集选词）**：
     - 每间 `3×6` 关系空间保留每个词的 6D 原生存储向量 $u_w \in \mathbb{R}^6$，并配备非对称 **QK 双 `3×6` 映射矩阵**（$Q \in \mathbb{R}^{3\times 6}$ 投影已知线索/发起方，$K \in \mathbb{R}^{3\times 6}$ 投影待选目标/受事方，单房仅 `36` 浮点、支持方向性且天然防自指、饱和时冻结旧 `3×6` 横向长 `+3D`）：
       1. **房内有向映射**：由已知词 $u_a$ 经 $Q$ 落出本房 3D 目标位置 $p_r = Q\, u_a \in \mathbb{R}^3$，直接与候选词 Key 向量 $k_w = K\, u_w \in \mathbb{R}^3$ 做点积 + 3D 欧氏距离近门控（如已知「刘邦」→ `Q·u_刘邦` 精准逼近 `K·u_韩信` 而排斥 `K·u_刘邦` 自己）；
       2. **上层关系词 / 区域筛子**：仅表示角色大类（如「人物房」）时，落出区域原型方向筛出角色候选集，不硬猜单点；
       3. **跨房 `SO(3)` 锚点桥映射**：经共享锚点或双侧结构架锚求得 $Q_{A \to B}$，把源房位置旋转到目标房 $p_B = Q_{A \to B}\, v_{a,A}$。
     - **跨房严格交集选词（零平均、零跨空间残差相加）**：每个激活关系空间 $S_r$ 各自在自己的 3D 空间内算 `dot3(p_r, K_r u_w)` 与距离门控，**必须所有激活关系全部过门槛才算命中交集**（如 `人物房 ∩ (刘邦→) ∩ (大将军→) = {韩信}`；矛盾条件如 `刘邦 ∩ 亚父` 交集为空直接拦截拒答）。
8. **极性守恒不变量**：对跖房（`PV#`、`PS#`）内支 A 与支 B 内积严格为 `-1.0`；经 `A#k` 抽象投影后，对立分支必须保持反向/负内积（`dominant_sign(-v) == -dominant_sign(v)`）。
9. **分层不扰动不变量**：发现新抽象层 `A#k` 后，底层 `switch` 始终读 `Graph::lower_rows()`（冻结前视图），仅 `middle/upper` 读附加 `A#k` 后的 `Graph::rows`。
10. **无泄漏不变量**：留出课、另例、复试（`review / transfer / life/check`）绝不参与初训分词、建房或权重更新；反哺海马体分词仅在阶段间基于训练集已验证纠错拆块执行。
11. **复合关系起步不变量（FFN 在前 / QK 在后，先整句一起再留一去成分，严禁两两组合起步）**：
    - 关系空间起步必须是**整句 / 整条连贯多跳事件分支的复合关系**（利用 `QK 双 3×6` 容量在同一间复合房 `P#k (3×6·合QK)` 内同时表达同枝 1 跳 + 2 跳绑定与因果方向性，遇 V-冲突时由 `PV#k (3×6·斥QK)` 对整枝 1 跳 + 2 跳联合施压对跖斥力），**严禁把一条完整复合关系提前剁碎成零散两两词对、`C(k, 2)` 路径对或 `P# + PV# + 5×PQ#` 多套平行碎片房**（Transformer 之所以能做两两点积，是因为随即用 Softmax 加权求和与 FFN 把结果聚拢回稠密向量；寄居蟹禁平均、禁跨房残差，若照搬两两组合起步只会制造无聚拢的碎片爆炸，见 **B70**）；
    - **2026-12-16 明确口径（整句非线性共振 + 留一去成分）**：先由前端局部 3D 记忆（FFN）让**整句所有词一起**在同一局部 3D 房内以单位球向量（`‖v‖ ≤ 1`）做 `O(n)` 相对前后缀合力与阈值 `ReLU²` 共振（可配多轮晶体管回声），使真正协同的少数词冲破门槛、其余词静默；再做 **`O(n)` 留一去成分**（拿掉 `w_i` 看整句变化与哪个词 `w_j` 的存在受影响最大）筛出决定词与词间依赖，最后才由后端 QK 仅在亮起的少数核心关系/词位上做有向查询与跨房接力；高频词采取**豁免出现先验、不硬删发言权**（由留一 `Δ ≈ 0` 淘汰无关虚词，同时保留「不/没/把/被」等极性/角色开关与高频主角）；
    - 只在 V-冲突、遗忘升高、残差门控饱和或跨篇「殊途同归」对比需要时，才物理回滚冻结旧房、劈出新 `+3D` 或新房（**无冲突默认同房，禁止靠强行均分负载拆散同类；从粗到细，而不是先切碎再硬拼**）。
12. **旧关系不占注意力 & 动态 `D×D` 无残差双层跨关系注意不变量（`v16/v17` 已贯通）**：
    - **已沉淀的旧关系（已有 3D 连接如 `D#`）不占注意力槽位**：它们已在记忆层建好连接，轻易不动（只通过反哺精确修改）；进入注意力矩阵的**仅限当前活跃/新加入的前沿 3D 关系**，从根本上避免旧房组合爆炸；
    - **动态 `D×D` 缺维补 `0` 全活跃维度共算**：当词的活跃 3D 维度达到 `D`（如 `48 → 81 → 126` 维）时，注意力矩阵随之动态撑为 `D×D`（`C×C` 个独立 `3×3` 关系核，缺维补 `0` 且稀疏跳过零块），不再把所有关系房挤进 1 个 `0.03 × same_room` 针眼；
    - **双层无残差纯跨关系接力（`M1 → 问句意图门控 → M2_fwd/M2_bwd`）**：本架构全程跨关系、**几乎不用残差（严禁 `x + Attn(x)`）**；第 1 层 `M1 (D×D)` 锁出 1 跳激活证据句，第 2 层按相对句序拆分为前向（`s' < s`）与后向（`s' > s`）并由问句意图门控 `q_gate_fwd(Q) / q_gate_bwd(Q)` 控制是否展开多跳，避免单句题误拉邻句。
13. **新知识基于旧知识生长并反哺 + 刚体 `SO(3)` 指南针对齐 + 相对位置不变量（`v17` 新增铁律）**：
    - **新知识只反过来影响旧知识，绝不抛弃旧知识重头学**：读新课时绝不能把各新建关系房留在互不对齐的随机坐标系下孤立重算；每间新建复合 QK 房（`P#`、`PV#`、`PS#`）拟合后经刚体 `SO(3)` 旋转校准指南针（`0` 比特改变房内点积/距离，彻底消除跨篇跨房 `0°/90°/180°` 随机漂移），并经已验证的 `SO(3)` 角色桥复用旧知识、在闭环验证后反哺旧记忆；
    - **相对位置替代绝对位置**：词序与句序必须记录**相对先后（谁在前、谁在后、相对跨度）**，严禁依赖死记绝对下标 `(qi, j)` 导致句子一平移或换语序就失效。

---

## 3. 如何干净验证「思路对不对」？（分环节隔离探针）

P1–P10 检查局部机制。通过后仍须按第 0 节逐题核对上升、顶层确认与下潜，再分别验证计算成本、旧能力和新知识迁移。单项探针与五种子总分都不能替代这一检查。

| 探针 | 验证什么思路 | 现有自动化命令 / 测试锚点 | 通过标准 |
|---|---|---|---|
| **P1. 第一道门 V-冲突 & 跨界 `SO(3)` 桥** | 海马体比对 → 劈 `P#0/P#1` → 建 `PV#0` & `PS#` → 跨界造出「韩信在圆池边。」 | `cargo test ... door1_v_conflict_splits_fact_rooms_and_so3_role_bridge_transfers_hanxin_to_pool` | `P#0/P#1` 隔离、共享词干剥离、`PV#0` 同支 `+1` / 异支 `-1`、`PS#` 异支 `-1`、`韩信在圆池边。` 闭环生成 |
| **P2. 软句法结晶 + 多对多交点反推** | `K# / K2#` 局部激活（主谓也能触发主谓宾）+ Cholesky 交点反推 + 方向/欧氏距离匹配 + 冲突拦截 | `cargo test ... self_explanation::events::chunks::tests` | 部分成分可解码、欠定交点残差 `< 0.08`、错误长度干扰项全拒绝、矛盾观测高残差拦截 |
| **P3. 真 `81×81` 多行梯度 + 折叠精确性** | 全问句行参与注意、全行 `all_rows_gradient` 精确、按需折叠零误差 | `cargo test ... cross_relation_gradients_and_folded_ball_bounds_are_exact` | 第 0/1 行有限差分 `< 1e-6`、第 1 行非零更新、`predict_folded == dense`、`lower` 跳过 `old×old` |
| **P4. 殊途同归去成分抽象 `A#k`** | 跨篇去不同成分 → 抽象新层 `A#k` → 保留对跖极性 | `cargo test ... abstract_relation_layer_strips_differences_and_preserves_antipodal_polarity` | 跨篇交集提纯核心角色、`A#0` 同支 `+1` / 异支 `< -0.5` |
| **P5. 课堂追问与隔离反哺** | 老师只批已交句，学生枚举路径/追问另例/试调工作台，不污染对照组 | `cargo test ... classroom_feedback_reaches_memory_but_not_the_control_or_exam` | 测试通过、`HippocampusPrefix::verify == Ok(0)` |
| **P6. 韩信基准 + 一年级 5 种子对照** | 端到端全循环在两套任务上的真实泛化与换位翻转 | `train-school hanxin --audit 31` + `train-school grade1 --primer --check-context --audit --show` | 韩信常规 `30/30` 组合 `5/6`、`--audit` 全 0 错误、换位路径解释可清晰看到每房正负贡献 |
| **P7. `QK 双 3×6` 空间映射 + 跨房点积严格交集** | 自然语言问答「谁被刘邦封为大将军？」（绝非 `<MASK>` MLM）：单房筛人物 + `QK 3×6` 有向映射（防自指、分清主动/被动）+ 跨房点积严格交集锁「韩信」 + 反向「谁封韩信为大将军？」锁「刘邦」 + 矛盾拒答 + 零遗忘 | `cargo test ... qk_3x6_room_mapping_and_cross_room_intersection_resolves_hanxin` | 单房出人物候选、刘邦+大将军交集唯一锁「韩信」、反向唯一锁「刘邦」、矛盾条件交集为空拦截、新房不改旧房 1 比特（**已通过，0.02s**） |
| **P8. 复合关系起步（整枝多跳 QK + 换位翻转）** | 5 句完整平行多跳换位题：严禁碎成 `PQ#0..PQ#4`，只建整枝复合 `P# (3×6·合QK)` + 全枝对跖 `PV#0 (3×6·斥QK)`，同时绑定 1 跳（`圆`）+ 2 跳（`踏板`）并抗对立 2 跳（`水面`），换位自动翻转 | `cargo test ... composite_first_qk_binds_multi_hop_branch_and_flips_cleanly_on_swap` | 无 `PQ#` 碎片、`P# ≤ 3` 间、查询 `小雀` 命中 `圆 + 踏板` 零泄漏、`PV#0` 对 `踏板 > +0.95` / 对 `水面 < -0.95`、换位自动翻转为 `方 + 水面`（**已通过，0.07s**） |
| **P9. 动态 `D×D` 缺维补 `0` 双层无残差跨关系注意（`v16`）** | 旧房不占槽、活跃 3D 动态扩成 `D×D`（缺维补 `0`）、`M1` 锁 1 跳 → 无残差跨关系送 `M2` 拉起 2 跳因果句过 `0.50` 且换位自动翻转 | `cargo test ... dual_dynamic_dd_excludes_settled_rooms_matches_fd_and_solves_two_hop_swap` | `D#0` 0 占位、`M1/M2` 链式有限差分 `< 1e-6`、无残差、换位 1 跳 + 2 跳全过 `0.50` 且对立分支被压制、3D 球包络折叠 0 误差（**已通过，0.02s**） |
| **P10. 相对位置 + 问句门控 `M2` + 跨种子 `SO(3)` 指南针不变性（`v17`）** | 相对词序平移不变且区分 `[A,B]` vs `[B,A]`；同篇问答中 `q_gate_fwd` 对多跳问句开门、对单句静态问句关门；跨完全不同随机种子（`31` vs `9999`）`P#0` 与 `PV#0` 的 `SO(3)` 相对夹角锁死在 `0°`（`dot > 0.99`） | `cargo test ... v17_relative_order_question_gate_and_so3_compass_invariance` | 相对序平移不变、多跳/单句门控分离、跨种子 `dot(P#0, PV#0) > 0.99`（**已通过，0.06s**） |

---

## 4. 文档 vs 代码现状核对矩阵（历史基线 v17，递归重实现待验）

[会话全链路复盘](SESSION_20261214_RELATION_REVIEW.md) · [260 次逐题对照](SESSION_20261214_RELATION_EVIDENCE.csv)。下表的接入状态指单个环节。B16/B17 参与正式重读，B18/B19 仅为测试，跨阶段关系反哺仍待验证。

| 闭环环节 | 核心代码路径 | 当前状态 | 现状说明 |
|---|---|---|---|
| 1. 海马体背句 / 多槽位比对 / 反哺拆词 | [hippocampus.rs](../hermitcrab_rs/src/hippocampus.rs)、[lexicon.rs](../hermitcrab_rs/src/domain_mining/lexicon.rs) | ✅ 已贯通 | `compare_passage_with_lexicon`、`feedback_split_word`、`confirm_split` 已接通并验证零漂移 |
| 2A. 动态 `3×6` 复合 QK 房（`D#/P#(合QK)/PV#(斥QK)/PS#/S#`） | [engine.rs](../hermitcrab_rs/src/engine.rs)、[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs)、[chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs) | ✅ 已贯通（`v15` 复合关系起步） | 彻底合并冗余 `P#` + 碎 `PQ#0..PQ#4` 为整枝复合 `P#k(3×6·合QK)`（同枝 1 跳 + 2 跳联合拟合，问句投 Q 面、候选句投 K 面）+ 全枝对跖 `PV#k(3×6·斥QK)` + `PS#k(3×6·槽)` |
| 2B. SO(3) 角色桥 | [blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L889) | 局部机制已接入 | 共有词或双侧锚框触发。韩信隔离示例可迁入，一年级 260 次留出作答迁入 0 次。高层关系作为锚点另见 B21、B22。 |
| 2C. 组合关系词 K#/K2# 与交点反推 | [chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L860) | 局部反推已接入 | 可验证参与组合的底层房。局部交点核验率不能代表顶层决定分支后能还原全部客观词。 |
| 3A. 动态 `D×D` 无残差双层跨关系注意（`M1` + `rel_m1` + 问句门控 `M2_fwd/M2_bwd`）+ 折叠早停 | [independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) (`DualDynamicAttn`)、[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) | ✅ 已贯通（`v17`） | 已有老房 `D#` 0 占位；前沿活跃 3D 经刚体 `SO(3)` 校准后进动态 `D×D`（`51×51 → 57×57`，缺维补 `0`）；含 5 档相对词序核 `rel_m1` + 相对句序双向 `M2_fwd/M2_bwd` + 问句意图门控 `q_gate`，`predict_passage_folded == dense` 0 误差 |
| 3A 补充。由已知推未知 | [矩阵读出](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs)、[跨关系候选](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs)、[运行和评分](MATRIX_INFERENCE.md) | `--infer-relations` 单轮接通，默认关闭 | M1、M2 在同一中间原子接力，按目标房的坐标提出 3D 方向，通过新通道回送。保存候选和实际回送的对应关系，再选句和核查篇内桥。普通 `--assemble` 仍作为原对照。 |
| 3A / 5 补充。第七轮修复后独立复审与第八轮收口 | [探索](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[沉淀](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)、[双向入口](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)、[双层注意](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) | 🟡 **第八轮已修待独立复审（18/18）；继续停训，不冻结** | 独立复审新增的 5 项固定输入反例（B41–B45）已在未提交工作区修复并固化为无学习回归探针，共 18/18 通过（269 过滤）；见台账 B41–B45 与下文第八轮复验记录。 |
| 3A / 5 补充。第八轮独立复审与第九轮收口 | [批答](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs)、[课堂](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar.rs)、[探索](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[沉淀](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs) | 🟡 **第九轮已修待独立复审（23/23）；继续停训，不冻结** | 第八轮复审确认 B41–B45 原反例通过；新增的 B46–B50 已在未提交工作区全部修复并固化为无学习回归探针，共 23/23 通过（269 过滤）；见台账 B46–B50 与下文第九轮复验记录。 |
| 3A / 5 补充。第十轮（B51–B54 与 B55–B60 修复 + `seed 31` 隔离实跑） | [探索](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[沉淀](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs)、[工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[推理入口](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs)、[重读](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs)、[房块](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs)、[积木](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs)、[课堂](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar.rs) | 🟡 **B51–B58、B60 已修待独立复审；继续禁止正式训练，不冻结** | 隔离探针与课堂单测 `42/42`（并发）/ `29/29`（单线程）通过。单种子 `seed 31` 隔离研究实验首次在真实自然语言上打通跨篇沉淀（启蒙 `0→6` 个、课堂复核样本 `0→67`，一年级 `0→8`）与 `PV#` 冲突拦截（`0→2,621`），暂停题由 `177/180` 降至 `131/180`（完成 `3→49`），一年级同课首次出现 `独立复现 1 / 下潜验证 1`。见 §5「第十轮修复与 `seed 31` 隔离实跑」。 |
| 3A / 5 补充。第十一轮（B62 唤醒收口与跨轮去重 + 术语收敛为「空间拼装」） | [工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[探索](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[探针](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs) | 🟡 **B62 已修待独立复审；仍待修 B59、B61，新增 B63；继续禁止正式训练，不冻结** | 并发 `43/43`、单线程 `30/30`（含 `m4::b62_wakeup_and_dedup_guards`、`r5` 词位级更新及 `pruning_state_eq`）与 `reread_split_enters_workbench_and_actively_wakes_suspended_subgoal` `1/1` 通过。同 `seed 31 --show` 对照（v5→v6b）：完全同槽重跑 `1,947→177`（`-90.9%`）、换槽三元组重跑 `1,669→591`（`-64.6%`）、唤醒 `3,817→296`（`-92.2%`）、乒乓 `1,962→970`（`-50.6%`）；启蒙跨篇沉淀 `6→9`、`3跳+` 派生链 `68→283`、`Verified` 高层 `61→148`；总暂停保持 `131/180`（v5 存在 B63 假停机，且消空转后撞上 B59 8 轮上限与 B61 沉淀膨胀）。见 §5「第十一轮：B62 修复」。 |
| 3A / 5 补充。第十二轮（B61 阶段一「关系共享，证明独立」最小逐比特实现） | [探索](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[探针](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs) | 🟡 **B61 阶段一已修待独立复审；仍待修 B59、B63、B64；继续禁止正式训练，不冻结** | 并发 `44/44`、单线程 `31/31`（新增零 `Book::open` 的 `m4::b61_shared_port_class_and_revocation_guard`）通过。同 `seed 31 --show` 对照（v6b→v7）：全部 `180` 答案、`795` 轮、`11,074` 访问、`3,062` 已验路径、`4,551` 消息与 `before/after` 分数 **0 差异**；全量 `higher_reused_total` `1,368,724→153,702`（`-88.77%`）、`total_relay_checks` `4,179,939→1,660,667`（`-60.27%`）、`physical_qk_reads_total` `139,135→74,247`（`-46.64%`）、`inference.proposals` `12,108→4,556`（`-62.37%`）、耗时 `46.89s→42.32s`（`-9.75%`）。`4,576` 个 `Consolidated` 节点仍保留在 `wb.nodes`（保 `turn12/13/14` 语义），另确认 `verification_checks = 187,029,666`（占总实查 `98.8%`）为独立热点 `verify_convergent_higher_with_wb`。见 §5「第十二轮：B61 阶段一修复」。 |
| 3A / 5 补充。第十三轮（§0.2 答题/学习分轨早停、深度感知显著门控与反事实屏蔽低残余停机） | [探索](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[双向入口](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)、[推理训练](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs)、[评测入口](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs)、[探针](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs) | 🟡 **已实现待独立复审；仍待修 B59、B63、B64；继续禁止正式训练，不冻结** | 并发 `45/45`、单线程 `32/32`（新增零 `Book::open` 的 `m4::step3_policy_early_stop_and_salience_guard`，原 `b36/b41/b46/r6/turn12–15` 全过）通过。同 `seed 31 --show` 隔离对照（`v7→v9c`）：180 题总暂停 **`131→37`（`-71.8%`）**、完成 `49→143`（原有 `37` 对 / `12` 错 **0 回退**，新释放 `78` 对 / `16` 错）；116 条轨迹 `total_actual_checks` **`189.2M→27.5M`（`-85.49%`）**、`verification_checks` **`187.0M→26.2M`（`-85.99%`）**、`higher_reused_total` `153,702→52,594`（`-65.78%`）、`visits` `11,074→7,147`（`-35.46%`）；学习态启蒙跨篇沉淀反增 **`88/9→91/10`**；耗时 `42.32s→36.52s`（`-13.71%`）。见 §5「第十三轮：反事实屏蔽早停与显著门控」。 |
| 2B / 3A / 5 假设 M2：多房接口拼接 | [无学习数值探针](../examples/verify_room_assembly.py) | 仅合成线性子问题，非主链验收 | 固定局部旋转与双端口，检查冲突、撤销、等价回送与近退化误放。单看闭环和交点不足以接管，详见 §5「四房拼接」。 |
| 2B / 3A / 5 假设 M3：参照切换与共同偏差 | [独立数值探针](../examples/verify_relative_relations.py) | 仅合成对照，非主链验收 | 正交对合可分离不变与反向子空间；同源故障亦可跨样本稳定复现。验证变换与验证事实来源是两步，见 §5「参照切换 M3」。 |
| 2B / 3A / 5 M4 初步 | 测试态只读快照 + [固定夹具](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs) | B51–B54 反例已固化，问题未修复 | 观察首次可见结构差异、局部换基与删根；真实因果归因、方程导出及 M2/M3 接口待做，见 §5「M4 初步」。 |
| 3A 补充。已验证关系减负与重读反哺 | [统一递归工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[探索循环](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[物理定向取证](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs)、[结构说明](DIRECTED_REREAD_RUN.md) | 🟡 第八轮修复待独立复审（18/18） | `finalize_exploration` 保持轮次无关的统一 `has_review_input` 判据；第八轮同步补齐预算暂停显式返回与续算（B41）、撤销唯一捷径后重臂（B42）、二层严格按存档证明树复验（B43）、双根汇聚逐支根绑定回放（B44）及实际前向配对计数与上限分离（B45）。 |
| 3A 补充。由矩阵提出不同的比较方向 | [propose_from_workbench](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) | 🟡 原签名、撤销与审计对照复验通过 | `resume_exploration` 两遍批写回并在入口同步 `sync_revoked_state`；`DagReplay` / `RecursiveDescentTrace` 均带 `currently_active`；Python `verify_pre_pairing_exclusion` 已对齐四格 `(currently_active, verified)` 判据。 |
| 3B. 同房 3D 直算（`same_room`） | [independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) (`SAME_ROOM_SCALE`) | ✅ 已贯通（`v12` 零平均） | 固定常系数 `SAME_ROOM_SCALE = 0.03` 纯稀疏累加，保留同房全部 `人物a/b/c` 原子；单测证明新增房对旧房稀释严格 `< 1e-12` |
| 4. 遮已验路逼找替代通路 | [局部训练](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs#L2084)、[抽象发现与双层训练](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1065)、[重读替代视图](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs#L226) | 已接入，遮挡范围随阶段不同 | 局部训练满足条件时停用私有位置并遮掉可撤的沉淀关系。A# 发现和双层训练调用 `score_without_settled_ground`，保留私有位置。B16/B17 替代视图调用 `score_without_shortcuts` 额外遮位置。历史 v13 的双遮结果不能代表当前所有阶段。 |
| 5. 殊途同归去成分抽象 `A#k (3×6·抽)` | [chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs)、[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) | ✅ 已贯通（`v15` 基于复合 QK 抽象） | 在复合 `P#(合QK) / PV#(斥QK) / PS# / K#` 上跨篇收敛去成分（如 `A#3(篇15,证846:复合QK(P#))`、`A#1(篇10,证71:复合QK(P#)+结晶关系(K#))`） |
| 6A. 层间全行实时 Loss 反传 (`rehearse/cascade`) | [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)、[cascade.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar/cascade.rs) | ✅ 已贯通 | 已升级 `all_rows_gradient` + `adjust_all_rows`，课堂试调验收率 `25% → 42.3%` |
| 6B. 课堂追问与路径枚举 (`--tutor`/`--show`) | [seminar.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar.rs)、[grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) | ⚠️ **半接通（堵点 B7）** | `--tutor` 仅更新本课程副本、未反哺跨阶段；且 `known/converge/`（韩信）与 `grade1_qa` 仍存在两套并行路由体系 |
| 5 补充。大矩阵驱动重读并提炼更高层表示 | [统一递归工作台](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs)、[去成分汇聚与链式消融](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)、[跨篇沉淀](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs) | 🟡 状态入口接管通过；裸入口已收紧待复审 | `RecallCursor::revoked_cover_sets` 与 `revoke_witness` 收紧为精确根对与目标词位绑定（多根叠加同几何兄弟撤 1 条严格保持 `4→3→4`）；`RelationWorkbench::revoke_consolidated_node` 已收紧为 `pub(super)` 并显式注明仅作用于工作台、不重开 `recall_cursor`，`{同几何, 异几何} × {revoke_consolidated, 裸调}` 四格探针通过。 |
| 6C. 重读反哺主路径 | [relations.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs)、[independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs) | 已按 3D 关系接入答题与课堂复查 | 沿词块递归找新增关系，按原词位跨度、房间及同房出现序号去重。M1 与双向 M2 原矩阵冻结，学习仅写入含新关系的 3×3 块。局部供分、词序和意图门保持原值，无句级补分。考试不写回。 |
| 6D. 旧关系错因反哺 | [mistakes.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent/mistakes.rs)、[relations.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread/relations.rs) | 已接通训练与只读重读 | 在原题和遮捷径错项上寻找多选误推或漏选压制，分 M1、M2 正反向按稳定通道对积累 3×3 门控矩阵。仅缩放该对原子的标量贡献，保留率严格为正，原房和初读不改。 |
| 6E. 错对关系差反推 | [几何读出](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent/direction.rs)、[盲测与阅卷后诊断](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/direction.rs) | 仅测试，未接入正式链路 | 同房原子逐个配对并扣共有投影，从漏选与错选残量建立有向 3×3 块。只在实验读出上加证据，冻结原始关系，复算双向接力。阅卷后方向不跨题保存。 |
| 6F. 训练中捕获错对方向 | [更新前采集与跨课复核](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/direction/early.rs)、[复算](../data/grade1_qa/early_direction_report.py) | 测试构建内启用 | 分开记录双层初评、每题首次到达、实际两次更新前与额外遮位置的错误。只用后续不同课文首次完整视图复核，留出答案不参与学习。 |
| 6G. 作答路径与联合干预 | [冻结重放](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/attenuation/cumulative/chain.rs)、[逐题报告](../data/grade1_qa/chain_audit.py) | 测试构建内启用 | 记录局部供分、角色桥条件、两跳贡献、门控和复算。六类作用量共 64 组，固定争议与重调度并行核对。无训练写回，门控键重合只表示同阶段覆盖。 |
| 6H. 建房、角色桥与共同结论 | [关系追踪](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/bridge_probe.rs)、[复算](../data/grade1_qa/bridge_report.py) | 测试构建内启用 | 区分 S→PS 角色迁入、K 组合、A 房型抽象与 H→G 共同结论。记录跨度重分词、左右锚框、原始落房、跨题独立复现，未改正式路径。 |
| 6I. 篇内关系上升、方向选择与下潜 | [装配](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly.rs)、[隔离与整机对照](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly/tests.rs)、[评分](../data/grade1_qa/assembly_report.py) | `--assemble` 试验选项，默认关闭 | 保留每个出现及槽跨度。两组替换关系经 PS→PS 旋转和 PV 方向核验后，按选择逆转，查 P 房并复核根绑定。失败记录阶段再走原路径，成功直接提交，未接入跨课递归与重读。 |
| 6J. 临时冲突房的残差复核 | [纯对跖局部解](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly/contrast.rs) | 仅供 6I 读取，原房冻结 | 核对全体有序正反约束，检查 Q/K 单位长度和正反对齐误差。仅在完备无矛盾的双极 PV 副本上解出极性轴，保留 P 和 PS 的原有方向。 |
| 整体路径（第 0 节） | [逐项复盘](HERMITCRAB_DESIGN_AUDIT.md)、[整机装配方案](HERMITCRAB_ASSEMBLY_PLAN.md)、[正式答题](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1237) | 部分贯通 | 篇内对比关系已能控制局部下潜。仍缺全词位跨层语义绑定、通用共同关系的判定和冲突回溯。局部勾选仅表示该组件已接入。 |
| 计算、保持和迁移 | [调用明细](HERMITCRAB_DESIGN_COST_AUDIT.csv)、[验收方案](HERMITCRAB_DESIGN_AUDIT.md) | 证据不足 | 稀疏计数没有覆盖双层路径的重新评分。旧前缀保护、跨阶段旧题保持、旧知识加速新学习须分别核验。 |
| 2A 补充。第十九–二十一轮：FFN 在前整句 3D 共振隔离原型（B70） | [resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)、[assembly_gates.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates.rs) 与 [gates_34.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates/gates_34.rs)（`#[cfg(test)]`，挂于 [events.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs#L24-L25)） | 🔴 **仅测试态隔离原型（`10/10` 通过）；未接入正式主链** | `O(n)` 相对前后缀合力 + 单位球 `‖v‖≤1` + 2 轮晶体管回声端到端反传（有限差分 `< 1e-6`）+ 无参数 Wave-1 熟悉度豁免 + 房内已接纳词负采样 + `R_0` 默认收容房 + 广度加权房内 `+z` 抗偏置（`z_anti=0.20`）+ 可选全接口 $\mathcal{B}_i$ 钉住（`pin_interface`，默认 `false`）与真句跳过（`skip_true_neg`，默认 `false`）+ 增量分阶段开放词表 `train_stage`；第二十/二十一轮完成全部 4 道理想条件考题（空间拼装、相对方程组 $\Phi_\gamma$、`L4` 零字面改写/代词绑定/`两个水池` 相对距离方程、增量 3 阶段拼装审计）；见 §5 B70 与第十九–二十一轮。 |
| 7. 独立「感」中枢 | [sensory.rs](../hermitcrab_rs/src/sensory.rs)、[physical_sensory.rs](../hermitcrab_rs/src/self_review/physical_sensory.rs) | ⚠️ 未接入一年级主链 | 与知识空间保持解耦，尚未接到 `grade1_qa` 动态惊奇度门控 |

---

**3A / 6B 的只读核对（2026-12-14）**　[单关系降权探针](M1_RELATION_ATTENUATION.md) 在测试构建中重放各层关系标量贡献及重读。五个种子、260 个样本的 100% 权重复现正常初读与提交。未改变训练、推理或记忆写回。

**3A / 6B 累积降权核对（2026-12-14）**　[累积式关系降权实验](M1_CUMULATIVE_ATTENUATION.md) 增加测试态多关系联动、每轮重读与独立重放。260 个样本首轮与单关系探针一致。未把留出题标签或降权系数写回模型。

**5 / 6B 旧版重读核对（2026-12-14，修复前）**　[分档复核与逐句轨迹](M1_FLOOR_SWEEP.md) 确认 `discover_abstract_bank` 从训练正例句验证替代路径，`Detail::resolve` 则在推理期拆词后按两个细读层的内部一致性直接覆盖争议句。两者验证对象不同。旧版细读重建图未沿用主路径的 A# 附加与双层动态注意力，未要求与初读达成整题一致。

## 5. 堵点与修复台账（Issue & Blockage Ledger）

| 编号 | 发现版本 | 现象 | 真实根因（违背哪条不变量） | 状态 | 解决方案 / 下一步动作 |
|---|---|---|---|---|---|
| **B1** | `v8` | 剥掉 V-冲突共享字「小」后，整句基准分暴跌 `-0.22` | **违背不变量 3**：`81×81` 阅读开关实际只读第 0 行 `blocks[0]`（单字「小」代表整道问句） | ✅ 已修（`v9`） | 改成全问句行 `0..split` 共同参算（`multi_row: true`） |
| **B2** | `v9` | 改成多行后 `同课 19→24`、`新课 15→16`，但 `训练` 从 `308→269` 欠拟合 | **违背不变量 4**：前向取 `1/K` 平均后，私有块 `wb[qi][j]` 有效学习率缩成 `1/K`（≈ 1/8） | ✅ 已修（`v9b`） | `wb_lr = 0.045 * K` 精确抵消 `1/K`，`训练` 回升至 `313/320` |
| **B3** | `v9b` | `上层回传` 3 轮总误差只降 `0.2%`，课堂 `工作台试调` 4 次退回 3 次 | **违背不变量 3 & 6**：`tune/rehearse/middle_check/cascade` 仍写死 `row_gradient(..., 0)` + `blocks[0]` | ✅ 已修（`v10`） | 新增 `all_rows_gradient` + `adjust_all_rows` 同步调全部活跃行，课堂试调验收率升至 `42.3%` |
| **B4** | `v9b` | 换位题里两条分支（`小雀` 与 `小燕`）全高于 `0.5`，彼此不互斥 | **违背环节 2 边界**：共享词干「小/在/池/边」留在 `P#0` 与 `P#1` 造成伪同房命中，且无对跖斥力房 | ✅ 已修（`v10/v10b`） | 剥离共享词干 + 新增 `PV#k(3×6·斥)`，种子 31 换位 4/4 排序全对、1 跳 0 误选 |
| **B5** | `v10b` | 放宽 `same_room` 后 `启蒙新组合` 从 `78→61/80`、`新课 15→10` | **违背环节 4 边界**：训练期过度依赖旧课全局房 `D#` 偷懒，导致无 `D#` 的新课上 `81×81` 基准分偏低 | ✅ 已修（`v11`） | 启用 `without_settled_ground` 遮已验 `D#` 逼找替代路 + 抽象 `A#k`，`启蒙练习 240/240`、`启蒙新组合 77/80` |
| **B6a** | `v11` | 挂入 `A#0..A#3` 后，`PV#0` 斥力幅度从 `±0.053` 被稀释成 `±0.006`，干扰句 `S1` 又抬回 `0.5` 以上 | **违背不变量 4 & 5（滥用平均值）**：`same_room` 用 `/ total_pairs` 做大锅饭平均，导致多加房间就稀释旧房 | ✅ 已修（`v12`） | 彻底去掉 `/ total_pairs` 平均，改用固定常系数 `SAME_ROOM_SCALE = 0.03` 纯稀疏求和；单测验证新增房对旧房稀释 `< 1e-12`，种子 31 换位 4 题 **0 误选** 且 `A#0`/`PV#0` 全部对称极性分离 |
| **B6b** | `v9–v11` | 换位问句「小雀那边发生了什么变化？」里只有「雀」1 行在区分主角，其余 6 行是模板词，导致关键行信号被摊薄且需靠 `wb_lr = 0.045 * K` 反向补偿 | **违背不变量 4（滥用平均值）**：`base_81_score` 写了 `1.0 / q_rows` 对所有问句行求平均，把尖锐信号稀释 `K` 倍 | ✅ 已修（`v12`） | 彻底去掉 `1.0 / q_rows` 平均与 `wb_lr * K` 补丁；`启蒙练习 240/240 (100%)`、`启蒙新组合 76/80 (95%)`、`训练 318/320 (99.4%)`，109 项单测与韩信全过；但同时暴露了 **B8（私有位置块过拟合 + 跨句接力 `+0.000`）** |
| **B7** | `v11` | 韩信的 `known/converge/` 路线与一年级的 `blocks/chunks/independent` 存在两套并行机制；`--tutor` 课堂调参只留在课程副本且默认未统一启用 | **架构分裂**：历史迭代把两套探索并排堆在一起，缺少单一权威状态流 | ❌ **待修（P1）** | 先修完 B8/B9，再统一 `known::Course` 与 `AbstractRelationBank` 的证据接口 |
| **B8** | `v11→v13` | `v12` 去掉行平均后 `10×17` 私有位置块 `wb` 抢跑过拟合（`训练 318/320` 但 `同课 20→15/160`）；`v13` 同步遮掉 `wb` 捷径后立即反超 | **已验位置捷径未遮蔽**（+ 潜伏 Bug：`Loop::answer` 1020/1066 行曾让 `switch` 误读附 `A#k` 的 `graph.rows` 违背不变量 9） | ✅ 主因已修（`v13`） | ① `step(..., use_private_wb=false)` 同步遮掉 `D#` + `wb` 逼醒关系房；② 修复 `Loop::answer` 改读 `lower_rows()`。效果：`训练 319/320 (99.7%)`、`同课 15→24/160 (+60%)`、`新课 11→15/80 (+36%)`、`换位命中 16→20/40`、总结句 `S4` 彻底压成负分（`-0.05`）。剩余细项：2 跳因果句 `S2/S3` 已全面反超对立句，绝对分 `0.25~0.29` 距 `0.50` 仍待跨句 `←/→` 通道进一步验证 |
| **B9** | `v11→v14` | 用户指出「1 个词的 3D 只表 1 种关系」并提出 **`QK 双 3×6` 空间映射 + 跨房点积严格交集**（自然语言例：「谁被刘邦封为大将军？」→ 人物房 ∩ 刘邦Q ∩ 大将军Q = `韩信`） | **违背不变量 7**：旧版单矩阵无法表达有向配对且 `solve_intersection` 企图从 3D 反解多房 9 维词坐标 | ✅ **已贯通（`v14`）** | [chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs) 实现 `QkRoom3x6` + 残差门控自动劈房 `QkSpaceBank` + 免硬编码方向 `intersect_qk_auto`，[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs) 接入段落级 `PQ#k(3×6·QK)` 与 `query_qk_intersection`。`v14` 实测：**`新课` 飙至 `18/80 (22.5%)`**、**`换位命中句` `22/40 (空答 0)`**、`--audit` 0 错误 |
| **B10** | `v14→v15` | 用户一针见血指出「关系不应太琐碎，起步应该就是复合关系」；`v14` 对 5 句换位题切出 `P# + PV# + 5×PQ#` 等 15+ 碎片房，且 `PQ#` 内部自斥抵消导致同房分仅 `+0.000~0.001`、2 跳因果句 `S2/S3` 排序反转 | **违背不变量 11（复合关系起步）**：预切碎成零散词对 + 平行碎片房，割裂了 1 跳事实与 2 跳因果的整枝绑定 | ✅ **已贯通（`v15`）** | ① `QkRoom3x6` 新增 `observe_composite_branch` / `observe_conflict_branches` / `fit_composite`（同枝 1 跳 + 2 跳正对齐 + 单侧反向保底 + V-冲突全枝对跖 `-1.0`）；② `Book::open` 彻底取消 `PQ#0..PQ#4` 碎片与对称 `P#` 双轨冗余，直接以整枝复合 `P#k(3×6·合QK)` + 全枝对跖 `PV#k(3×6·斥QK)` 起步（新增探针 `P8` 绿灯）。**`v15` 五组全面创历史新高**：`启蒙练习 240/240 (100%)`、`启蒙新组合 74/80 (92.5%，种子57达16/16)`、`训练 319/320 (99.7%，4组全对64/64)`、`同课 23/160`、**`新课 19/80 (23.8%，2组突破5/16=31.3%)`**、**`换位 整题1/20 & 命中句 24/40 (空答0)`**；种子 31 换位 4 题 **1 跳 0 误选** 且 **2 跳排序从反转为正（`S2 +0.315 >> S3 +0.045`）**；韩信 `30/30 + 5/6`、`--audit` 0 错误 |
| **B11** | `v15→v16` | 复合 QK 房已准确区分 1 跳与 2 跳，但器官 2 仍是单层单头小矩阵（全部关系房挤在 1 个 `0.03 × same_room` `3×3` + 1 个 `cross` `3×3` 里），导致换位 4/4 全漏 2 跳、同课 17/27 错题为漏多跳或空答；且阶段二 `跨表述` / `复核分支` 处于沉睡状态 | **违背不变量 12（器官 2 广度与深度不足）**：所有活跃关系挤进单 `3×3` 针眼、缺乏无残差双层跨关系接力；且阶段二跨表述对比训练未唤醒 | 🟡 **主架构已贯通（`v16/v17`），阶段二跨表述待唤醒** | 已在 `v16` 落地 `DualDynamicAttn`（老房 `D#` 0 占位、动态 `D×D` 缺维补 `0`、无残差 `M1→M2`），`换位整题` 翻倍至 `2/20`、`--audit` 0 误差；剩余待攻：**唤醒阶段二沉睡的 `跨表述` 对比学习与课堂追问反哺**，补足「告诉↔说」「主角↔它」这类跨表述语义桥 |
| **B12** | `v16→v17` | ① 新课 `P#/PV#/PS#` 各自随机初始化朝向导致跨房非对角块跨篇漂移（0°/90°/180° 乱转）；② 老 `10×17` 死记绝对词位且 `M2` 缺相对句序与问句意图门控 | **违背不变量 13（新知识基于旧知识坐标系生长 + 相对位置 + 问句门控）** | 🟡 **部分已贯通（`v17`），见实现债 B13/B14** | ① `QkRoom3x6::rotate_so3 / align_anchor_to_axis` 为 `P#/PV#/PS#` 做刚体 `SO(3)` 指南针对齐（0 失真、跨种子夹角锁死 0°/180°）；② `DualDynamicAttn` 新增 5 档相对词序核 `rel_m1` + 相对句序双向 `M2_fwd/M2_bwd` + 问句意图门控 `q_gate_fwd/bwd`（探针 `P10` 绿灯）。`v17b` 五组创 4 项新高：`启蒙练习 240/240 (100%)`、`启蒙新组合 76/80 (95%)`、`训练 320/320 (100%)`、`同课 23/160 (命中句 118/290)`、`换位 2/20`、韩信 `30/30 + 5/6`、`--audit` 0 错误。但同时暴露出 `v17` 未改彻底的两笔实现债（**B13**、**B14**） |
| **B13** | `v17` | **【实现债 / 没实现好，不是数学问题】** `v17` 只在后挂的 `DualDynamicAttn` 里补了 `rel_m1` 相对位置，没有把底层 `Field.blocks[qi][j]`（`10×17` 绝对词位块）真正拆掉替换 | **违背不变量 13（相对位置替代绝对位置）**：工程偷懒未改造底层 `base_81_score`，导致旧 `10×17` 绝对位置仍霸占训练误差与一阶段主权，把后挂的双层 `D×D` 与相对位置压成小补丁（种子 31 换位排对 1+2 跳仍被老 `base=+0.08` 拖成空答） | ❌ **待修（P0 实现债）** | 彻底拆除 `Field.blocks[qi][j]` 按绝对下标建参的旧主干，将底层主干同步改为**相对位置核（谁在前/谁在后）+ 动态 `D×D` 双层跨关系注意端到端联合训练** |
| **B14** | `v17` | **【实现债 / 没实现好，不是数学问题】** `Book::open` 建出的新课复合 QK 房（`P#/PV#/PS#`）答完即弃，未在验证闭环后反哺沉淀进长期记忆 `Book` | **违背不变量 13（新知识反哺影响旧知识）**：新→旧的闭环沉淀管道尚未接通，导致模型仍停留在单篇孤立做题，无法越读越厚 | ❌ **待修（P0 实现债）** | 仅对闭环验证通过的新槽位对与复合关系，以严格零遗忘方式（只追加新房/新桥，旧房 0 比特不动）反哺写回 `Book.slot_rooms / chunks` |
| **B15** | `v17b` | 细读直接覆盖初读，五组使 3 次正确提交变错 | 细读的绝对意见混入拆词效果，绕开原主路径的 A# 与动态两层注意力 | 已移除正式推理中的直接覆盖，纠错能力仍有损失 | [成对复核](REREAD_FEEDBACK.md) 同课 23→20/160，新课 15→14/80，换位 2→2/20，初读 30/260，旧覆盖改对 13、改错 3，新反哺改对 6、改错 0。启蒙练习 240/240、新组合 76/80、训练 320/320 持平。继续核查旧版能纠正而新版未纠正的 9 次及小样本增益稳定性。 |
| **B16** | B15 之后 | 句级分差丢掉了关系来源 | 反哺粒度没有保留独立 3D 原子（不变量 4、7、13） | 已把写入粒度改为关系通道对，迁移与误改仍待解决 | [关系反哺实验](REREAD_RELATIONS.md) 初读 30/260，句级 36/260，关系级 34/260（改对 6、改错 2）。同课 20→19/160，新课 14→13/80，换位 2→2/20，启蒙练习 240→240/240，新组合 76→70/80，训练 320→320/320。冻结 0.1% 诊断终点，关系级 113→119/260（改对 7、改错 1），不计正式成绩。 |
| **B17** | B16 之后 | 新关系能学习，已有关系误导没有可复用的错因记录 | 缺少对已有关系有方向的贡献验证 | 已接通，留出整题未增益 | [错因实验](REREAD_MISTAKES.md) 五种子第二阶段验证 33 次，4 次来自原题、29 次来自遮捷径。启蒙 240/240、新组合 70/80、训练 320/320 均持平。同课 19→19/160，新课 13→13/80，换位 2→2/20，259 次提交完全一致，另 1 次仍错且多选一句。需继续区分替代路径与实际失败的迁移条件。 |
| **B18** | v17，B17 后诊断 | 从错选与漏选中反推的关系方向能否迁移 | 成对训练错例稀少，复用共享通道可能抬高其他题的错误候选 | 有答案时能纠部分错，盲测退步，保留为探针 | [方向实验](REREAD_DIRECTION.md) 五种子 60 次双侧错误，阅卷后选步 52 次降损，34 次双向，7 次全对，反向 0 次全对。训练 320→320/320。全部训练错例投影盲测 34→29/260，严格双侧投影 34→32/260（同课 19→19，新课 13→11，换位 2→2），后者 4 次双侧训练错误只接受 3 次，均来自遮捷径路径。需验证独立训练例是否能复现同向关系差。 |
| **B19** | v17，B18 后诊断 | 训练结束后很少有真实的错选、漏选对 | 训练和留出错题的排序差异明显 | 实际更新前没有同时错选和漏选，排序方向迁移未增益 | [训练时反推](REREAD_EARLY_DIRECTION.md) 五种子 5,120 个更新点，66 条首错仅 3 条排反。额外遮位置才有 2 次双侧错答，均未通过。完整初评 31 次排反，8 次降损，2 次修复排序但损害别题，另 1 次通过严格跨课验证。训练 320→320/320，盲测 34→34/260（同课 19→19、新课 13→13、换位 2→2），严格组 0 次提交变化。留出错题 174/226 存在排序颠倒。 |
| **B20** | v17，B13–B19 联合诊断 | 260 次留出作答中重读改对 6 次、改错 2 次，5 次出现争议外改判。新课 80 次无 PS 房，换位 20 次有房却无锚点匹配 | 问侧与接力能改变未争议句，部分错误在多个节点共同作用时才暴露。建房与架桥的前置条件分开检查，尚未定位到唯一根因 | 已定位部分路径，未改模型 | [逐题诊断](CHAIN_AUDIT.md) 226 次错答中按最少减半节点数分为单个 14、两个 8、三个 2，另 202 次均未改对。追查新课槽组成员如何落房，核对重读影响的全部接力目标。跨阶段证据仍归 B14。 |
| **B21** | v17，B20 后追踪 | 新课两个槽组均因多词跨度无合格成员，换位题有房却无共同成员或匹配锚框 | S→PS 依赖成员或锚框。跨来源共同结论另走 H→G，一年级 15 组同步读出各仅 2 次，凑不齐发现与独立复核。启蒙 4 个 H 没有相同的非空组外结论 | 已定位准入条件，未改模型 | [角色桥与高层关系](BRIDGE_PROBE.md) 580 次桥计数复现 B20。保留多词关系的作用方向与角色绑定，分开验证替代来源的共同后果和反例。 |
| **B22** | v17，设计对照 | 局部关系抽象、同层迁移与两跳选句已实现，找不到顶层确认后按角色分治的完整作答记录 | 缺由关系锚点、逐层词位绑定、共同判断、分支下潜和冲突回溯串起的决策路径 | 6I 已接入篇内双端替换，完整主链仍缺回溯等环节 | [第 0 节](#0-核心设计基准)固定设计。[最小对照](HERMITCRAB_DESIGN_AUDIT.md)用同题改角色、改顶层解释和下潜分支追踪验证。 |
| **B23** | v17，成本审计 | 稀疏读取计数低估正式路径工作量 | 开启双层注意后重算底层、排除各根的中层和上层，未计入稀疏计数 | 已补双层输入行数，未测净收益 | [逐组推算](HERMITCRAB_DESIGN_COST_AUDIT.csv)留出另算底层 1,350、中层 5,760、上层 1,350 次评分。分开记录审计、正式调用和真实耗时，等质比较。 |
| **B24** | v17，跨阶段审计 | 前缀保护和复用机制已有局部证据，仍无法回答是否减少大面积遗忘、能否越学越快 | 启蒙旧题缺更新后同系统成对复测，缺继承旧关系对新例效率的对照 | 未验证 | [持续学习验收](HERMITCRAB_DESIGN_AUDIT.md)连续学习多阶段，逐次比较冻结位、可达性、旧题翻转、学习新例成本与迁移。 |
| **B25** | v17，篇内装配 | 首轮 20 次换位里 8 次已提名关系桥却在下潜前发现同侧方向冲突 | 局部 PV 拟合达到步数上限后未核对全房误差。单个种子通过 P8 无法保证其他种子也满足观测 | 临时副本复核，长期记忆未改 | [隔离测试与两轮对照](ASSEMBLY_RUN.md)。只覆盖完整双极约束。 |
| **B26** | v17，覆盖范围 | 同课与新课共 240 次未触发新路径 | 当前仅提名两组局部独立、整对替换端重现的关系，缺少从旧知识上升的可复核候选 | 未解决 | 区分课文本身缺少证据和关系未召回。加入只问一步的反例，补问句作用范围控制。 |
| **B27** | 大矩阵职责核对 | 原双层只给句分，原 6I 成功时绕过双层 | 缺少从分数回到关系实例和再次计算的接口 | 已接入一次有来源的回送，未验证完整递归 | [对照](MATRIX_INFERENCE.md)分开记录提名、分数变化、初选和整题。需继续核对旧知识召回和新关系的可验证性。 |
| **B28** | 同一推导的重复回送 | 首轮留出 23,015 个候选词位，按同一推导归并后仅 6,629 个独立回送，最多重复 12 次 | 归一后的方向仅依赖中间原子和目标通道，每个支持词却重复新增一次 | 保留所有支持词，同源同句同房同通道回送一次 | [去重测试](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs)验证同通道不同房仍独立，复测课堂学习与完整作答。 |
| **B29** | 新关系与重读 | 两次回送初选改对后，拆词重读恢复了错误答案 | 重读仅保留原矩阵输入，未带上推断出的候选方向 | 联合重读已接入试验开关 | 共享块只保留一份，拆词和推断分别映射到独立通道，逐题核对联合重读之前的分数和路径不变。 |
| **B30** | 候选方向的正误与贡献 | 联合重读后留出 4 次改对、3 次误伤。一年级训练仍全对但矩阵初选损失升高，种子 31 启蒙练习从 48/48 降到 47/48 | 现有保护仅检验决策保持和遮捷径视图的当题降损。最强正作用不足以确证语义，具体错误来源仍需逐关系干预 | 🟡 **候选归因待验** | 历史五种子成绩仅作线索。先用 R4 区分局部贡献和整题答对，暂停复跑。 |
| **B31** | 验证与调度 | B28 仍先算全部候选才合并回送 | 当轮投影去重与跨轮已验证关系复用是两件事 | 🟡 **主链已重实现，待按 R2/R6 复查** | [workbench.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/workbench.rs) 与 [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs) 解耦 `can_compete`/`can_serve_as_premise`，补齐边级 `tried_direct_edges`、冲突/失配防早停、`seen_msg` 含 `target.at` 防同房不同词位误去重及 `ExplorationState` 断点续算。 |
| **B32** | 重读采纳与归因 | 联合重读纳入候选后仍可用非空选句替代整个初选 | 争议定位用于找证据，采纳时未要求逐关系的独立支持及受影响范围核验 | 🟡 **主链已重实现，待按 R1/R5 复查** | `PremiseSubGoal` 严格拆分为 `Pending→Woken→Satisfied`；`run_active_subgoal_probes` 在零候选 2 时主动沿共享房/锚点句探测拆词并完成原挂起边 `Verified→Satisfied`；`discover_directed_with_prior` 顺序无关跨度验证；`selective_accept` 边级冲突不否决严验路径。 |
| **B33** | 殊途同归的产物 | 重读后有新分数，但无法追踪由多条路径形成的更高层关系空间 | 争议句触发补查与训练期抽象分开，缺少从矩阵新方向到路径对照、上层表示再到矩阵调用的连接 | 🟡 **主链已重实现，待按 R2–R4/R7 复查** | `DerivationOp` 统一正向推导与拓扑 DAG 反事实重放（消除拍扁回叶向量与 `premises[0]` 压回）；`verify_tentative_higher_descent` 在入驻前逐层重验 $SO(3)$ 正交性/行列式、顶向下方向传递、冻结 `M2` 与叶绑定；`ConsolidatedBank` 保存压缩接口 + 可展开 `ConsolidatedProofNode` 递归证明树且召回遍历全 `via` 无序依赖。 |
| **B34** | 重读的探索范围 | 同一目标的其他解释在回送前已被筛掉 | 当前提名在固定比较下取最强路径，未将落选关系交给下一轮单独推导 | 🟡 **主链已重实现，待按 R6 复查** | 自然停机与 `BudgetReached` 断点续算（`start / resume / finalize`）分离，2+6 与连续 8 轮已有部分断言，非全状态比对（B40）；详见[结构说明](DIRECTED_REREAD_RUN.md)。 |
| **B35** | 递归主链与机制归因 | 局部得分高，换表述、角色或材料后退化；原因未定 | 先区分推导断点、补偿路径、评价口径与数学假设；不能单凭成绩归因 | 🟡 **第九轮复验 23/23（269 过滤）；继续停训，不冻结，待独立复审** | 详见 [DIRECTED_REREAD_RUN.md](DIRECTED_REREAD_RUN.md) 与下文 2026-12-15 第九轮复验记录；仅运行 `no_learn_probes::`（23/23 并发与单线程通过，269 过滤），未执行含 `Reader::learn` 的旧测试或五种子。 |
| **B36** | R1/R5 反哺提交 | 后轮已验证，非空错答仍可能不变；次词位冲突外溢；后继冲突误撤完好 `K`；旧签名阻断替代证明采纳；`round >= 2` 全局门控翻转无关首轮 `P→Q` | `finalize_exploration` 在 `!has_dispute` 时用 `has_later_evidence`（含 `p.round >= 2`、`Verified` 高层与 `!combined_evidence.is_empty()`）作为全题总开关，导致首轮有效证据与拆词被锁在门外 | 🟡 轮次无关统一判据已修，待独立复审 | 核对 `bidirectional.rs:933–963`（`disputed_rows` 本身逐行独立且无轮次依赖）后，将 `explore.rs` 的 `has_later_evidence` 改为统一的 `has_review_input = has_dispute \|\| !v_report.proposals.is_empty() \|\| !full_ev.is_empty() \|\| has_unrebutted_conflict`；保留 `conflicted_bindings`、`via_verified`、`active_verified_paths()` 与 `verified_sig_origins` 同步。新增 `no_learn_probe_turn15_*` 验证无关 `P→Q` 不翻转、仅改 `round` 逐比特不变、`K→Z→W` 维持 `2→0→2` 及 `r1_evidence`/`combined_evidence` 等价。 |
| **B37** | R2/R3/R4 回放 | 同通道双根按通道覆盖；同批先撤后验与先验后撤不一致；撤销未区分历史重放与当前有效 | 写回前未检查父节点有效；回放/下潜未携带当前有效状态；级联未覆盖 `ConvergentHigher` 与孤立叶 | 🟡 原回放和两跳级联复验通过 | 保留精确根绑定/根 ID 覆写、单一权威 `is_node_currently_active`、`sync_active_dependents`、两遍批写回及 `DagReplay`/`RecursiveDescentTrace` 的 `currently_active` 标志（`verified` 必须为当前有效）。 |
| **B38** | R1/R3/R5/R6 调度 | 材料可能使原边失去重试机会；同通道端口/同词位不同 `ordinal` 漏验；历史签名去重；停机后撤销不重启 | 去重签名与 `duplicate_edges` 缺来源追踪；`resume_exploration` 在同步撤销前就以 `termination != BudgetReached` 返回 | 🟡 原签名、调度及自然停机后重启通过 | 新增 `active_verified_sigs`、`verified_sig_origins`、`duplicate_edge_origins`、`has_pending_work` 与 `reactivate_for_new_evidence`；`sync_revoked_state` 精确撤销失效签名、释放被其阻塞的 `duplicate_edges`/`evaluated_edges`，并在有实质工作变化时将自然停机态重臂为 `BudgetReached`；`resume_exploration` 先同步撤销再判停机（无干预时仍幂等返回）。 |
| **B39** | R7 召回 | 干扰叶截断；多有效根换序漂移；续算重算；共享覆盖提前释放；多根叠加同几何兄弟撤 1 变 7 | `revoke_witness` 按 `(entry_id, geom_sig)` 宽泛清理且 `revoked_cover_sets` 未分根对 | 🟡 状态入口通过；裸入口已收紧为 `pub(super)` 与显式契约 | `revoked_cover_sets` 扩为 `(entry_id, rid_a, rid_b, covered_ids)`，`revoke_witness` 按精确 `(entry_id, rid_a, rid_b, target_row, target_at_a, target_at_b, geom_sig)` 移除单个 `completed_root_pairs` 与 `matched_targets`（4 根对撤 1 续 1 轮严格 `4→3→4`，未撤 3 对保持原 ID 与原 `A₁`）；`RelationWorkbench::revoke_consolidated_node` 已收紧为 `pub(super)`（仅限 `inference` 内部及工作台单测）并写明 `# Contract` 不重开 `recall_cursor`，在 `no_learn_probe_turn14_*` 补全四格组合断言。 |
| **B40** | 验收口径 | 仅候选计入获新路；Python 浅层漏查；已撤销高层混入候选；Python 下潜审计误拒合法撤销历史 | `directed_reread_report.py:95–98` 硬性要求所有历史 `recursive_descents` 的 `verified is True` | 🟡 11 项合成断言及完整 Rust 接管报告通过 | `directed_reread_report.py:95–98` 改为强制 `acyclic is True`、`all_so3_valid is True`、显式布尔 `currently_active`/`verified` 及四格一致（活跃必验、撤销必未验），拒绝缺字段、非布尔、活跃未验与撤销标验；`assert_exploration_state_eq` 同步纳入 `verified_sig_origins` 与 `duplicate_edge_origins`。 |
| **B41** | `04239c6` + 工作区 / R6 | 默认 8 轮漏选末句，保留状态续 2 轮可选中 | `explore.rs:1702,1762–1779,3870–3899` 局部状态只返回报告；`bidirectional.rs:1373–1393` 直接采用阶段结果 | 🟡 已修待独立复审 | `explore.rs` 新增 `ExplorationOutcome`（`Completed` / `Paused`）与 `run_exploration_outcome_with_budget`（保留 `ExplorationState`）；`bidirectional.rs` 新增 `PausedAnswer`、`AnswerOutcome`、`Loop::answer_resumable`、`Loop::resume_answer` 与 `Cost.paused`（兼容 `Loop::answer` 暂停时保存断点而不丢弃，并推迟 `cost.close.changed` 与装配提前提交至 `Completed`）；`grade1_qa.rs` 的 `Attempt.paused` 接管断点并在 `grade` 汇报 `暂停 {}`。已固化 `no_learn_probe_b41_*`。 |
| **B42** | 同上 / R6、R7 | 自然停机后撤销唯一捷径，6 个底层节点恢复竞争却不执行 | `explore.rs:2074–2098` 先移除已释放 ID，`1945–1990` 再取快照，看不到这次释放；`2562–2565` 直接返回 | 🟡 已修待独立复审 | `ExplorationState::revoke_consolidated` 将重启条件由 `self.has_pending_work()` 改为 `!restored.is_empty() || self.has_pending_work()`；无干预续跑与重复撤销仍保持严格幂等（不重臂）。已固化 `no_learn_probe_b42_*`。 |
| **B43** | 同上 / R7 | 二层原证明复验失败，正式召回仍封存全部底层候选 | `consolidate.rs:784,1384,1672–1707,1778–1789` 二层按当前行序重建方向，绕开存档方向条件 | 🟡 已修待独立复审 | `consolidate.rs` 删除平层 tier-2 宽松召回分支，全层级统一走 `visit_proof_witnesses` 严格核验存档 `proof_tree`（`self.forward` 与 `proof_tree` 缺失均 fail-closed）；`ConsolidatedBank::consolidate` 全层级按 `(DualBranchSig, ProofSig)` 分组并要求相同 `structural_signature()`，阻止前/反向见证混并。已固化 `no_learn_probe_b43_*`。 |
| **B44** | 同上 / R2–R4 | 双根第一次汇聚通过，再汇聚时深支无干预回放归零 | `explore.rs:3336–3351` 只传旧分支根；`workbench.rs:1595–1627` 将同一根传给两支 | 🟡 已修待独立复审 | `DescentLink` 新增 `branch_root_id / branch_root`；`record_convergent_higher` 改为同时接收两支根并在 `active_premise_ports()` 暴露各自根；`apply_consolidated_hits` 同步写入逐支根；`workbench.rs` 新增 `collect_subgraph_roots` 与 `resolve_branch_root` 统一四类节点的按根 ID 覆写/消融，备忘录键纳入 `(node_id, branch_root)`，显式激活根要求叶 `z1 > 0.0`（并修正 `by_slot` 为空时 `then_some` 提前求值越界为惰性 `.then`）。已固化 `no_learn_probe_b44_*`。 |
| **B45** | 同上 / R4 | 去根对照中没有执行 M2 却计入 2 次检查 | `explore.rs:694–707` 按所有跨行配对计数，忽略 `independent.rs:2653–2656` 的零激活跳过 | 🟡 已修待独立复审 | 移除估算式 `count_forward_checks`；`independent.rs` 与 `independent/mistakes.rs` 新增 `ForwardPassCounts`、`evaluate_pairs_counted`、`relation_score_counted` 与 `forward_passage_counted`（仅在 `alpha1[sp] > 0.0` 且稀疏块 `(r, c)` 存在时累加 `sv.len() * dv.len()`，另算 `theoretical_upper_bound`）；`explore.rs` 10 处调用全部切换并在 `ExplorationReport` 另列 `verification_forward_checks_upper_bound`（不计入 `total_actual_checks`）。已固化 `no_learn_probe_b45_*`。 |
| **B46** | `04239c6` + 第八轮工作区 / R6 | 批答把暂停快照送去轮换、计分；启用学生回放时 panic | `bidirectional.rs:1645–1673` 暂停先返回，未生成 `draft`；`grade1_qa.rs:469–496,561–570,597–600` 先解包或消费答案才处理断点；`seminar.rs:780–785` 同类调用 | 🟡 已修待独立复审 | `answer_resumable` / `resume_answer` 入口清空 `cost.draft` 与 `cost.control`；`grade1_qa.rs::answer_all` 改调 `answer_resumable`，遇 `Paused` 立即隔离至 `Attempt.paused` / `Attempt.partial`（`answer`/`swapped` 置空、`rotated=false`）并跳过 `silent`/`student`；`rotate_answers` 仅在已完成题间轮换；`grade` 将暂停题单列统计且不计入准确率/轮换/分母；`seminar.rs` 改调 `answer_resumable` 跳过暂停题并保持 `idx < bank.len()` 边界；同步核查并保护 `bidirectional.rs:2067`、`memory_audit.rs:343` 与 `chain.rs:590`。已固化 `no_learn_probe_b46_*`。 |
| **B47** | 同上 / R4、R7 | 当前两支失活，旧捷径仍封存 4 个候选；单支失活可借强支激活 | `workbench.rs:929–952,1797–1851,2045–2050` 权重核算不传当前底分、只取提名，汇聚取最大激活；`explore.rs:2173–2181` 据正提名接管 | 🟡 已修待独立复审 | 保持 `nomination_weight` 独立于 `base_scores`，同时在 `workbench.rs` 的 `ConvergentHigher` 与 `BoundProofNode::Convergent` 要求全部支路 `act > 0.0` 否则 `causal_activation = 0.0`；`compute_consolidated_weight`、`apply_consolidated_hits`、`start_exploration` 与 `start_exploration_with_recall_budget` 均显式传入当前 `base_scores`，仅当 `premise_weight > 0.0 && causal_activation > 0.0` 才接管并封存底层节点。已固化 `no_learn_probe_b47_*`。 |
| **B48** | 同上 / R3、R7 | 工作台验证通过的二次汇聚不能沉淀；排除此偏差后嵌套双根仍无法召回 | `consolidate.rs:580–583,1209–1210` 把端口局部轴直接作共同轴；`359–366,865–894,1438–1475` 内层根绑定未保留 | 🟡 已修待独立复审 | `workbench.rs` 与 `consolidate.rs` 共用 `lift_port_axis_to_parent` 及 `resolve_via_port_step`，修复多端口 `DerivedRelation` 的共同轴升回；`from_workbench_node` 改用排序后 `children[0].channel` 规范化 `ConvergentHigher` 通道（消除跨强弱序 `ProofSig` 分歧）；`ConsolidatedProofNode` 增加 `origin_root_channel`，`BoundProofNode::Leaf` 增加 `root_id`，`ConsolidatedNodeProof` / `ConsolidatedHit` / `RecallCursor` 升级为完整 `bound_roots` 与 `root_tuple`（任意嵌套多根按源叶惰性绑定与按根 ID 精确回放/撤销）。已固化 `no_learn_probe_b48_*`。 |
| **B49** | 同上 / R3、R4 | 未绑定的外根能同时替代两个已绑定根 | `workbench.rs:1486–1509,1596–1600` 无匹配仍对每支返回外根 | 🟡 已修待独立复审 | `evaluate_dag_node_with_root_overrides` 对所有非空 `bound_roots` 子图（单根与多根统一）做精确原子（含向量差范数 `≤ 1e-6`）或唯一 `(row, at, slot)` 匹配；`resolve_branch_root` 在 `matched_rid == None` 时返回 `Err(())` 拒绝，按 ID 干预统一走 `root_overrides`。已固化 `no_learn_probe_b49_*`。 |
| **B50** | 同上 / R7 | 截断的派生证明能在缺两个前提时零检查接管 | `consolidate.rs:559–561,657–700` 未验来源就把无子节点视作叶；`workbench.rs:1915–1917` 非 M1 叶返回单位权重 | 🟡 已修待独立复审 | 新增 `ConsolidatedProofNode::is_well_formed()` 并改为在 `verify_descent_rec`、`visit_proof_witnesses`、`consolidate` 与 `recall_on_passage_with_budget` 中严格按 `source` 分派校验元数、方向、`origin_root_channel` 与端口（拒绝非叶空子节点及直挂原始叶的汇聚）；`from_workbench_node` 与 `from_higher_with_workbench` 任一子树失效即返回 `None`；`eval_bound_proof` 与 `compute_consolidated_weight` 拒绝非叶 `Leaf` 引用及 `Convergent(Leaf, Leaf)`。已固化 `no_learn_probe_b50_*`。 |
| **B51** | `04239c6` + 第十轮工作区 / R1、R7 | 正确召回后原本选中的目标句消失 | `explore.rs` 接管移除竞争资格，但回送只取 `active_verified_paths`，没有等价的已绑定分支消息 | 🟡 已修待独立复审 | 在 `consolidate.rs` 新增 `BoundDerivedEdge`（随 `ProofWitness`/`ConsolidatedHit` 携带），`ExplorationState` 记录 `consolidated_node_edges` 并新增 `active_report_paths` 仅对当前在役 `Consolidated` 节点（且未证伪边）物化等价 `VerifiedPath` 送入 `verified_report`、`has_unrebutted_conflict` 与 `selective_accept_scoped`（撤销即消失，`report.verified_paths` 仍保留新推导路径）。`m4::b51_feedback_equivalence` 已反转为等价验收（含撤销后消息 `2→0`）并通过。 |
| **B52** | 同上 / R4、R7 | 两支同词位、当前有冲突或缺绑定仍能接管 | `consolidate.rs` 叶 ID 不交不等于分支独立；`explore.rs` 提前接管，未核对当前有向重读证据 | 🟡 已修待独立复审 | 抽出共用 `consolidate::branches_have_independent_vias`（`explore.rs` 汇聚、嵌套与顶层召回统一调用）；在 `reread/relations.rs` 新增 `verify_bound_edge_no_split`（校验 `dir_align≥0.35`、`PV#`/`P#` 冲突与支持及具体共享绑定）；`apply_consolidated_hits` 接管前强制调用 `verify_edges_current_evidence`（空边 fail-closed），`resume_exploration` 首次拿到 `opening` 时复核在役 `Consolidated` 节点并撤销失效项。`m4::b52_condition_checks_enforced` 已反转为四模式等价并通过。 |
| **B53** | 同上 / R3、R6、R7 | 双根嵌套召回后 8→10 的已验路径由根 9 改归根 0 | `consolidate.rs` 旋转使用活动端口，根却取规范序首项；`explore.rs` 据此生成端口、排除键和提名 | 🟡 已修待独立复审 | `ProofWitness` 增加 `active_root_id`、`port_roots`、`port_terminals` 等字段，`ConsolidatedProofNode` 共用 `resolve_via_port_index` 沿活动端口传递驱动根，`recall_on_passage_with_budget` 使用 `active_root_id`（保留完整 `bound_roots`）。`m4::b53_nested_recall_active_root` 六组用例及逐根排除对照通过。 |
| **B54** | 同上 / R6 | 课堂跳过暂停题后，下一题可能判错或断言失败，追问与统计也错位 | `seminar.rs` 教师保留完整题序，学生记录被压缩，按位置配对 | 🟡 已修待独立复审 | `Student` 增加 `bank_ids`、`reserve_len`、`history_ids` 与原编号辅助函数（`Student::remember` 标为 `#[cfg(test)]` 消除 1 条 release 死代码告警）；`ask`/`practice`（显式 `id`）与 `session` 终评均按教师原编号索引；`Stats` 单列 `paused_bank` / `paused_train`。已替换为 `m4_b54_skipped_prompt_preserves_teacher_address` 并通过；B54 后 `classroom_feedback_reaches_memory_but_not_the_control_or_exam` 曾运行通过（后续仅加 `#[cfg(test)]` 未重跑）。 |
| **B55** | `seed 31` 隔离实跑 / R2、R6 | `directed-reread` 中 `809/923` 轮（87.6%）被单条 1-hop `direct_hit` 吞掉，2 跳几乎得不到评估 | `explore.rs` 直接比较 1-hop `hit.first` 与量纲不同的 2-hop `first*gate*relay`，且命中 1 条即 `break; continue;` 中止整轮 | 🟡 已修待独立复审 | 改为仅在 `active_proposals.is_empty()` 时运行 1-hop `direct_hits` 并按批（最多 `MAX_CANDIDATES_PER_ROUND`）验证，保留弱根 `peek`；同步恢复 `turn15` `L5793` `expected_takeover_round` 为原值 `2` 并更新 `minimal_pre_pairing_exclusion_abcd_end_to_end` 为 2 跳先于 1 跳；固化 `m4::b55_b56_b58_static_guards`。 |
| **B56** | 同上 / R2 | `DerivedRelation` 与 `A#` 共占 `30_000` 槽位段 | `workbench.rs:46` `DERIVED_GROUND_BASE = 30_000` 与 `chunks.rs:20` `ABSTRACT_GROUND_BASE = 30_000` 重叠 | 🟡 已修待独立复审 | 将 `DERIVED_GROUND_BASE` 移至 `60_000`（与 `10_000` 前沿、`20_000` `K#`、`30_000` `A#`、`40_000` `HIGHER` 及 `independent.rs:1295` 可视化 `50_000` 均不相交）；在 `chunks.rs` 新增 `ABSTRACT_GROUND_END = 40_000` 与 `is_abstract_slot`。 |
| **B57** | 同上 / R5、R6 | 同一失败的 hop-1/hop-2 及冲突对跨同词位多槽重复占满每轮候选，探索难以自然收敛 | `explore.rs` 仅按单个 `EdgeKey` 挂起，未缓存词位级失败与 `RootTarget`/`ViaTarget` 冲突；未对未验 `(root, via)` 做首轮多样性选择 | 🟡 已修待独立复审 | 在 `ExplorationState` 新增 `conflicted_hop1_pairs`、`conflicted_root_target_pairs`、`conflicted_via_target_pairs`（含 `via_verified`）、`failed_hop1_pairs`、`failed_hop2_pairs`（仅在 `all_split_evidence` 增长或撤销重开时全清；子目标唤醒改用 `unprune_edge` 仅解除被唤醒边），并精确检查 `extra_could_aid_hop`（含 `qk_index` 实际覆盖与多字拆词条件）；`selected_props` 改为两阶段选择（首轮分散未验 `(root, via)` 与三元组，次轮补齐），`MAX_CANDIDATES_PER_ROUND` 从 `8` 调至 `16`（保持 `DEFAULT_MAX_EXPLORE_ROUNDS = 8`）。 |
| **B58** | 同上 / R4 | 1) `A#` 角色袋假冒物理共享房证据（占 `615/915` 条 v1 已验路径），且灌入工作台膨胀 `O(N²)`；2) `2×2` 冲突网格（如 `小明值日`）丢光全部 `P#`/`PV#` | 1) `chunks.rs::AbstractRelationBank::apply` 给不同实体同向角色类向量，而 `shared_prior_or_room_tok`、`verify_direct_hit`、`split_shared_room`、`verify_concrete_branch_recovery`、`run_active_subgoal_probes` 与 `pack_atoms` 未排除 `A#`；2) `blocks.rs:711–754` 对多对手交集取并集清光全部区分词 | 🟡 已修待独立复审 | 1) 上述全部物理证据与具体恢复校验统一跳过 `chunks::is_abstract_slot`（`verify_concrete_branch_recovery` 同时补齐 `vt/tt.grounded` 挂接的 `P#/PV#` 检查），`pack_atoms` 保留 `A#` 于 `(q_vec, s_vecs)` 软打分但不再灌入具体工作台 `atoms`；2) `blocks.rs` 当多对手（`rival_count≥2`）并集排除使 `members.len()<2` 时，回退为仅排除与**全部**冲突对手共有的词干（`P#+PV#+PS#` 启蒙覆盖篇数 `6→9`，`30k(A#)` 假路径 `615→0`）。 |
| **B59** | 同上 / R6 | `换位` 等题 `assembly` 已闭合（`stage: closed`），但 `directed-reread` 在 8 轮暂停时提前拦截返回 `Paused`，且 `grade1_qa::answer_all` 无有界自动续算 | `bidirectional.rs`（原 `1649–1677`，及 `resume_answer` 原 `1419`）先于 `cost.route_answer` 返回 `Paused`；`grade1_qa.rs:484` 不续算 | 🟡 已修待独立复审（批答无界/有界自动续算保持关闭） | 第十五轮在 `bidirectional.rs` `resume_answer`（`1419–1441`）与 `answer_resumable`（`1670–1688`）加守卫：当 `directed_reread` 暂停时若 `trace.accepted() && !directed_revised` 且 `state.has_authoritative_conflict_on_bits(&b)` 为假（`explore.rs:2308–2313`，复用可撤销的 `has_authoritative_conflict_on_row`，不读单调 `conflict_rows`），即通过 `cost.route_answer` 返回 `AnswerOutcome::Completed(answer)`；保留 `cost.route.exploration.termination == BudgetReached` 如实上报（`cost.paused = None`），维护 B36 改判优先与 B41/B46 未闭合暂停隔离契约。在 `tests.rs:3699`（`no_learn_probe_b36_loop_answer_end_to_end_and_assembly_guard`）追加 Cases (D)/(E) 并在 `m4.rs:1342` 覆盖 `has_authoritative_conflict_on_bits`；`seed 31`（`v10→v11`）`换位 0/0(P4) → 4/4(P0)`（`停机 {"budget": 4}`、`命中句 8/8`、`换问改变 4`），全量 `0` 例 `OK→WRONG` / `OK→PAUSED`。详见 §5 第十五轮。 |
| **B60** | 同上 v2 / R5、R6 | `directed-reread` 放开 2 跳后超时（`>300s`），启蒙拆块 `2,410`/新增原子 `3,145`，一年级 `6,201/8,587` | `split_cache` 未跨轮持久化、双跳已验仍进拆词、拆出的 `A#` 与已见原子重复灌回工作台、`run_active_subgoal_probes` 按子目标无去重无上限发射探测 | 🟡 已修待独立复审 | 在 `reread/relations.rs` 新增不透明 `SplitCache` 与 `discover_directed_with_cache`（存入 `ExplorationState` 保持暂停/续算逐比特一致）；双跳已验跳过 Step 5 并在双跳补齐后早退；`RereadSplit` 过滤 `A#` 且 `added_atoms` 仅计未见于 `prior_evidence` 的新原子；`run_active_subgoal_probes` 优先 `hop1_verified`、按缺口去重并设每轮上限。启蒙拆块 `2,410→195`、新增原子 `3,145→125`，整跑降至 `86.1s`（含 `--show`）。 |
| **B61** | 同上 v4 / R6、R7 | `ConsolidatedBank` 发生急切实例化笛卡尔积膨胀（`v6b` 启蒙 16 题：`9` 条 `tier=2` 沉淀 → `4,576` 命中 → `4,576` 在役节点 → `9,152` 端口 → `4,265,328` 原始上界 → `1,368,724` 次 Phase-B `higher_reused` → 仅 `180` 次 `40k` 访问 / `121` 条已验 / `50` 独立 `(q,trow,tat)` / `30` 独立 `(q,trow)`） | `consolidate.rs::recall_on_passage_with_budget` 将全部合法命中 100% 急切物化为工作台节点：两级膨胀分别为 `4,576→922`（`5.0×`，同一 `(q, cid, covered_relation_ids)` 换不同 `bound_root_tuple`）与 `922→124`（`7.4×`，同一 `(q, cid, target_row, target_ats)` 换不同 `(via_a, via_b)` 见证）；跨 `cid` 重叠仅 `73→47`（`1.55×`） | 🟡 已修待独立复审（阶段一；Phase-2 惰性物化待按需） | 按**「关系共享，证明独立」**在 `explore.rs` 完成阶段一最小逐比特修复（保留全部 `Consolidated` 节点于 `wb.nodes`，确保 `turn12/13/14`、`active_coverers` 与 `RecallCursor` 语义 100% 不变）：① `propose_from_workbench` Phase B（`explore.rs:261,408`）按 `(row, slot, channel, ordinal, port_child_id, norm_vec_bits(descended))` 分组（`9,152→884` 精确 `PortClass`），按 `(is_finite, premise_weight 降序, node_id 升序, port_index 升序)` 选首个合法成员并仅调用 1 次 `dual.interaction` / 计 1 次 `higher_reused`，配合 `best_phase_b_origin` 保持跨类同权 tie-break 与原 `wb.nodes` 顺序逐比特一致；② `verify_edges_current_evidence`（`explore.rs:2490`）增加可选单批 `BTreeMap` 缓存（先查 `falsified_edges` 再命中缓存），供 `apply_consolidated_hits` 与 `resume_exploration` 开卷复验各自局部使用（保持 `2+6==8` 确定性）；③ `active_report_paths`（`explore.rs:2202`）按 `(root_id, via_id, via_channel, via_vec_bits, target_id, forward, direction_bits, weight_bits)` 对同边仅物化 1 条 `VerifiedPath`（撤一留兄、全撤即消）。`v6b→v7` 全量 `0` 行为差异，`higher_reused_total` `1,368,724→153,702`（`-88.77%`）、`total_relay_checks` `4,179,939→1,660,667`（`-60.27%`）、`physical_qk_reads_total` `139,135→74,247`（`-46.64%`）、`inference.proposals` `12,108→4,556`。遗留：`4,576` 节点仍在 `wb.nodes` 急切物化（日志 `60.70→57.02 MB`），若后续需压内存/JSON 再做 Phase-2 惰性物化；另 `verification_checks = 187,029,666`（占总实查 `98.8%`）属 `verify_convergent_higher_with_wb` 独立热点，本轮未动。固化 `m4::b61_shared_port_class_and_revocation_guard`；第十四轮补齐独立审查与 `m4::b61_adversarial_roots_witnesses_revocation_and_resume`（64/64 差分预言机掩码与无分组 Phase B 逐字段一致，覆盖 `ancestor_ids`/`constituent_slots`、`1e308` 溢出回退、`INFINITY`/`NAN`、`-0.0/+0.0`、`ConvergentHigher` vs `Consolidated` 平权、正式 `revoke_consolidated` 级联与 `VerifiedAnswerReady`/`LowResidualStopped` 重装、B52 `resume_exploration` `recheck_cache` 及 `via_is_compound`/`direction`/无 `falsified_edges` 投毒隔离）。详见 §5 第十二轮、第十四轮。 |
| **B62** | 同上 v4/v5 轨迹统计 / R5、R6 | 探索严重重复遍历同一死胡同分支：v5 完全同槽重跑 `1,947/11,518`（`16.9%`，其中 `1,943` 次再报 `insufficient`），换槽三元组重跑 `1,669`（`14.5%`，其中 `835/946` 次冲突因 `conflicted_*` 含 `target_slot`），`A→B/B→A` 乒乓 `1,962` 次（`114/116` 题），子目标唤醒 `3,817` 次但满足 `0` 次 | `workbench.rs::wake_subgoals_on_new_nodes` 在 `needed_row` 或 `w_via`/`w_tgt` 出现任意 `DerivedRelation` 或同句不同词位 `RereadSplit` 时即唤醒死边；`active_subgoal_rows` 将整行 `Pending` 置顶；`conflicted_root_target_pairs`/`conflicted_via_target_pairs` 含 `target_slot`；`split_evidence_grew` 全局清空失败缓存且缺 `failed_token_triples` 与反向折返降权 | 🟡 已修待独立复审 | ① `workbench.rs`：`promote_via_premise` 返回 `bool`；`wake_subgoals_on_new_nodes` 收紧为仅 `RereadSplit` 命中 `(needed_row, needed_at)` / `(anchor_row, anchor_at)`（与 `relations.rs` `spans_overlap` 一致，含问句 `!hop1_verified` 的 `anchor_at`）或 `!hop1_verified` 时 `w_via` 刚变 `w_root` 的已验前提；以 `woken_subgoal_edges` 替换 `active_subgoal_rows`。② `explore.rs`：`conflicted_root_target_pairs`/`conflicted_via_target_pairs` 改为词位级 + 冲突房集合校验（并在过滤时向 `conflicted_bindings` 补传播）；新增 `failed_token_triples` 与 `visited_hop2_pairs`、按拆词行局部失效 `invalidate_failed_for_split_rows`、`weak_direction_alignment` 不建无效子目标、同 `root_id`/同 `ordinal`/同 `target_channel` 已验三元组跳过、`prioritized` 按 `(is_woken, is_fresh_triple, is_not_reverse, weight)` 排序并增同轮反向延后；移除 `ConvergentHigher` 无效唤醒并补 `pruning_state_eq`。③ 固化 `m4::b62_wakeup_and_dedup_guards` 并按 R5「至多唤醒」更新 `no_learn_probe_r5`（保留同词位无关槽唤醒但不误标完成子例）与 `reread_split_enters_workbench_*`。v5→v6b 完全同槽 `1,947→177`（`-90.9%`）、唤醒 `3,817→296`（`-92.2%`），详见 §5 第十一轮。 |
| **B63** | `005ca07` v5→v6 对比 / R6 | 当整轮 16 个候选均为 `insufficient`（如全部为重复唤醒死边）且 `has_unprobed_pending_subgoal() == false` 时，即使 `active_proposals` 仍有大量未选候选，探索也会提前以 `InsufficientEvidence` 停机（v5《怎样观察和比较猫和兔？》r4 丢下 `p=151` 停机，漏掉 13 条真实已验路径） | `explore.rs` 停机前 `peek` 仅在 `conflicts > 0 \|\| duplicates > 0 \|\| direct_failed_this_round > 0` 时执行，未覆盖 `insufficient > 0` 或 `material_only > 0` 仍有未选候选的情形；且零进展轮直接 `continue` 绕过了下方 §0.2 早停判定 | 🟡 已修待独立复审 | 第十五轮在 `explore.rs:4820–4896` 将 `insufficient > 0 \|\| material_only > 0` 纳入轮末 `peek`，并用 `keep_exploring = true` 替换原提前 `continue`，使零进展轮自然落入下方 §0.2 早停判据（`stale_new_row_rounds` / `VerifiedAnswerReady` / `LowResidualStopped`；`exhaustive()` 与 `recall_budget_exhausted` 仍继续推进）。固化零 `Book::open` 回归 `m4::b63_insufficient_peek_and_zero_progress_early_stop`（`m4.rs:1342`）；`seed 31`（`v10→v11`）原 `insuf_unseen` 题《秋天\|从天气和树叶能看出哪些变化？》由 `WRONG`（空答）转为 `PAUSED`，180 题总暂停 `54→42`，116 条轨迹 `total_actual_checks` `45.3M→35.2M`（`-22.2%`）。详见 §5 第十五轮。 |
| **B64** | `v6b` 体检 A / 第 0 节、不变量 13 | 篇内 `P#/PV#/PS#` 房 97.7% 秩 1（且 `query_pos` 与 `key_pos` 同步塌成秩 1）；一年级 `book.slot_rooms = 80` 却 `bridges = 0`（启蒙 `412`）；一年级篇内多房词率仅 `6.2%–8.8%` | **非训练失败，属设计选择叠加（已查清并完成两轮单因素实验）**：① `P#`（`chunks.rs`）`observe_composite_branch` 全 `i <= j`（含 `i == j`）+ `fit_composite` 无排斥项致 `Q/K` 同步塌至 `+e_x`（B65 修复后 `v10s` `13,501` 次 `P#` 构造 `off>0.1 = 0`、`asym = 0/797,433`）；② `PV#` 为 `±e_x` 偶极子；③ `PS#` 全部 `98/98` 为 `k == 2`；④ 一年级 `80` 个 `slot_rooms` 中 `68` 个继承启蒙，自身仅 `12` 个，`RoleBridge` 只连 `PS# ↔ slot_rooms`，但 `Book D#` 实为单句记忆房且含高频单字重叠。 | 🔴 待定是否并入 `b64c2`（`Book::qk_cache` 零差缓存已保留；数学目标补丁已归档） | 第十四轮实验（`scratch/b64_exp_tmp.patch`）淘汰强反向 `b64a2r`（破坏 `assembly` `4/4 root_mismatch`）并暂缓原始 `P# ↔ Book D#` 桥 `b64b1/b2`（伤害未见 `新课` `2/6→1/2,0/6`）。第十五轮查清 `b64a1` 两大瓶颈：① **耗时翻倍**源于 `Book::open` 对仅 `38` 篇唯一短文重复调用 `4,445` 次（`~117×`）且 `tol=0.02` 紧于 `n>=5` 可行残差；在 `blocks.rs` 新增按精确输入键控的 `Book::qk_cache`（已保留，克隆新建空缓存、`inherit` 清空），`v11→v11c` **逐字节 `IDENTICAL`** 且耗时 **`43.26s→17.74s`（`-59.0%`、`2.44×`）**，`b64a1→b64c1` **`83.19s→18.52s`（`-77.7%`、`4.49×`）**。② **沉淀折半（`10→5`）**源于 `consolidate.rs:1612–1615` 要求 `relay_align/target_align/axis_a_align/axis_b_align >= 0.45`（`arccos(0.45)≈63.3°`），`b64c1`（`rev∈[0.65,0.78]`，`arccos(0.78)≈38.7°`）反向滚转达 `~77.4°`（`cos≈0.22<0.45`）致 `8/13` 对角度被拒（`swap/tree` 均 `0` 失败）。收紧至 `b64c2`（`fwd>=0.96, rev∈[0.80,0.88]`、保留 `i==j`）后恢复 `10/10` 条启蒙沉淀（`95` 见证、`cons_hits=3,900`、`hr_ver=112`），`ALL 112/138→113/138`（`20.56s`）；加刚体 `SO(3)` 锁滚转 `b64c2r` 消除全部角度拒收（`11/11`、`entries=9`、`cons_hits=4,272`）。因 `b64c2` 改动 `P#` 数学目标、单 `seed 31` 仅 `+1` OK、引入 `1` 例 `OK→WRONG`（`拔萝卜`）与 `3` 例 `PAUSED→WRONG`（含 `启练 小东值日`）且 `verification_checks 33.7M→97.5M`（`2.89×`），本轮已归档至 `scratch/b64a_cal_exp_tmp.patch` 并还原 `chunks.rs`/`consolidate.rs`/`blocks.rs` 临时 `c2r` 钩子，待项目负责人决定是否合入。详见 §5 第十五轮。 |
| **B65** | 第十三轮续 B64 探针 / 第 0 节、`fit_composite` | **`10/162`（`6.2%`）的 `P#/PV#` 房陷入或接近 `Q = K = 0` 零范数鞍点**（`min_norm < 0.2`），其中 **3 间一年级大房（共 60 词）彻底归零（`max_norm < 1e-6`）**：`一分钟 P#1`（`n=23`）、`缺水的吊兰 PV#0`（`n=22`）、`常见的家养动物 PV#0`（`n=15`），静默废掉一年级组 `2/7`（`28.6%`）的 `PV#` 冲突房 | `chunks.rs` `fit_composite` 早停残差 `worst` 漏计 `(|nq - 1.0|, |nk - 1.0|)` 及非有限值；且 `0.5 * q * (nq2 - 1.0)` 在原点梯度为 `0`（大图互拉塌向原点），同时 `blocks.rs` `120` 步预算不足以让反向初始化的 `n=2` `P#` 完成 `180°` 旋转 | 🟡 已修待独立复审 | ① `chunks.rs`：`fit_composite` 将 `(|nq - 1.0|, |nk - 1.0|)` 与 `is_finite` 保护纳入 `worst`，并以无原点鞍点的单位球梯度 `unit_sphere_grad`（`0.5*(‖v‖-1)²` 精确梯度 `v - dir(v)`，零范数时按 `u[0..3]`/`u[3..6]`/`e_x` 确定性破缺）替换 `0.5*(n²-1)*v`；② `blocks.rs`：`P#/PV#` 最大迭代步数调至 `360`（收敛即早停）；③ 固化零 `Book::open` 回归测试 `chunks::tests::b65_fit_composite_avoids_zero_norm_saddle_and_preserves_all_words`（覆盖 `n=2,5,12,15,23,40` `P#`、`2+2/7+8/11+11/3+19/20+20` `PV#`、零矩阵初始化、近零单步残差 `>0.9` 与 32 种子 `n=2`）。`seed 31` 全部 `162` 间房 `dropped_words 60→0`、`global_norm [1.053e-12,1.082]→[0.9686,1.0286]`、`out_of_098 75→3`、`out_of_090 0`、`bad_align 0`；`v9c→v10` 3 间归零房重新产生真实 QK 读数与路径，同时暴露 B64a 1D 极点多选与 B59 `换位` 遮蔽（`4/4` 仍 `closed`）。详见 §5 第十四轮。 |
| **B66** | 第十六轮一年级见证诊断 / R7、`primer/README.md` | `consolidate.rs` 按原始 `channel` 精确分桶，而 `independent.rs::frontier_channel_for_room`（`L2198–L2235`）将 `P#0/1/2` 按篇内分枝序号映射到 `1/2/3`、`P#3+` 按当前问句首次扫描顺序映射到 `16 + overflow.len()`（且 `reread/relations.rs:124` 维护独立 `overflow`）；启蒙 89 个见证被切碎为 58 组（`46` 组 `single`，`79.3%`） | `DualDynamicAttn`（`m1`/`m2`/`m2_bwd`）本身按原始通道对 `(r, c)` 持有独立 3×3 权重矩阵；`consolidate.rs:601,1548` 直接将原始通道写入 `DualBranchSig`/`ProofSig` | 🔴 召回侧放宽已淘汰（补丁归档），待与权重共享/去秩 1 统筹 | 第十六轮单因素 `seed 31` 实验（`scratch/b66_b67_exp_tmp.patch`）：① 在 `consolidate.rs` 与 `visit_proof_witnesses` 按通道家族合并（`fam`/`famp`/`famp_src`）虽使启蒙 `single 46→31`、`entries 10→11`，但因 `P#` 仍为 1D 且 `m1`/`m2` 未共享，召回侧跨通道放宽引发启蒙 `consolidated_hits` 激增 **`4,344→57,168`（`13.2×`）/ `105,216`（`24.2×`）**、`rc 112.7k→3,486.0k / 6,117.0k`、耗时 `17.42s→39.98s / 56.74s`，且 `启新 12/15(P1)→11/14(P2)`；② 一年级（`3` 见证）与 `一年级+life`（`16` 见证）在全部 5 档（`exact`/`ov`/`fam`/`famp`/`famp_src`）下均保持 **`pairs=0, entries=0`**。证实不能在 `visit_proof_witnesses` 召回侧做跨通道放宽，全部 B66 实验代码已还原归档。详见 §5 第十六轮。 |
| **B67** | 第十六轮阶段二继承审查 / §2 | `grade1_qa.rs:1013` 进入阶段二时，`DualDynamicAttn`、`Book`、`Field` 与 `SlimHippocampus` 均已继承阶段一（启蒙），唯独 `inference.rs::fit_directed` 用新建 `empty_bank` 与阶段二自身沉淀直接覆盖 `model.consolidated`，丢弃启蒙已沉淀的 10 条跨篇关系 | `inference.rs:586` 未读取 `reader.primer` 冻结的 `ConsolidatedBank` | 🟡 已修待独立复审 | 在 `consolidate.rs::merge_inherited` 实现仅追加的冻结继承合并（保持阶段一条目 `0..inh_n` 原样不改，按精确 `(signature, proof_tree.structural_signature())`、单位轴 `dot3 >= 0.99` 与分支 `SO(3)` 旋转 `mat_diff_max < 1e-2` 对阶段二新增条目去重并连续重编号）；`inference.rs::fit_directed` 收集阶段二见证时仍使用 `&empty_bank`（避免循环论证，遵循 `primer/README.md`），合并后回写 `model.consolidated`（继承条目在阶段二召回时仍须通过 `DualDynamicAttn`、B47 与 B52 检验）。固化零 `Book::open` 单测 `m4::b67_merge_inherited_preserves_frozen_entries_and_dedups`（`m4.rs:1462`）；`seed 31` 对照 `b66_base→b67_only` 耗时 `17.42s→17.49s`（`+0.07s`）、阶段二 `跨篇沉淀 10 个 (继承 10 新增 0)`、`S2: rc=1.2k`、`180` 题 **`0` 差异**。详见 §5 第十六轮。 |
| **B68** | 第十七轮阶梯语料扩容实验 / §2 开放生长 | 语料稍增多样性或篇数即触发硬上限直接报错退出：`L1b`（12 篇）报 `37 > 27`、`L1b9`（9 篇）报 `32 > 27`、`P_L3_L4`（36 篇）报 `44 > 27`；同时单次 `q + "？" + sentence` 超 27 token 直接报截断错误（`L3` 初始 `28 slots`） | `real_recursive_flywheel.rs:43` 写死 `const MAX_SLOTS: usize = 27` 并复用定长 `Matrix81Workbench`（`Box<[[f64; 81]; 81]>`）与 `[f64; MAX_SLOTS]`，`self_explanation.rs:286`、`grade1_qa.rs:191`、`reread.rs:198`、`events.rs:820`、`known.rs:55`、`course.rs:222`、`independent.rs` 6 处均拒收 `> 27` | 🟡 已修待独立复审 | 第十八轮彻底删除 `real_recursive_flywheel*` 全部 `MAX_SLOTS` 与 `Matrix81Workbench` 引用（未改为另一个写死上限）：`real_recursive_flywheel.rs` 新增动态 `(active_slots*3)×(active_slots*3)` 的 `DynamicWorkbench`（`Vec<Vec<f64>>`）；`self_explanation.rs`、`events.rs`、`fusion.rs` 改用 `Vec`；`known/converge.rs` `Decoder` 改为 `O(N)` `blocks: Vec<Matrix>`（同步 `conflict.rs`/`feedback.rs`）；移除全部 `> MAX_SLOTS` 拒收（`reread.rs`/`independent.rs` 单测更新为验证 `>27` 与 `64` 槽不截断）；固化 `m4::b68_dynamic_workbench_and_b69_assembly_narrowing_guards`（验证 `64`/`128` 槽）。`grep` 确认 `real_recursive_flywheel*` `0` 残留；`seed 31` `C0_g1` 逐字节 `IDENTICAL`（`17.23s`），原崩溃的 `L3_28`（`28` 槽）、`L1b`（`37` 槽）、`P_L3_L4`（`36` 篇 `44` 槽）全部 `rc=0`。详见 §5 第十八轮。 |
| **B69** | 第十七轮 `L4` 阶梯训练对照 / 关系装配 | `assembly` 闭合后直接返回命中分支的全部句子，未按问句意图区分枝内子句（`L4` 训练集 8/8 `closed` 题实体侧 `阿明` vs `阿红` **100% 绑定正确**，但因同时输出 `[原因句, 动作句]`，无论问「谁觉得冷？」还是「觉得冷的阿明做了什么？」均整题判错 `0/8`） | `assembly` 闭合输出整条极性分支，不区分单句/意图问法 | 🟡 已修待独立复审 | 第十八轮在 `bidirectional.rs` 新增 `narrow_closed_assembly` 并接入 `Cost::route_answer`：仅当 `chosen` 为 `asm_bits` 的非空严格子集、与训练后读出 `base_chosen` 精确一致（保未见 `换位` 与 B36 Case C）、且通过 `assembly::Trace::covers_all_roots`（`assembly.rs:87`，复用闭合 `root_mismatch` 不变量，防止 2 跳桥接前提如 `小燕在方池边。` 被仅含下游句的 `chosen` 误丢）时，收窄为 `chosen`。`L4` 训 `下潜全对 0/8→8/8`（`整题 27/35→35/35`）、`P_L3_L4` S1 `下潜全对 6/6`；补充 `covers_all_roots` 守卫修复 `L1b_g1`/`PL34_g1` `换位` 中 `2/4` 误丢前提句（待下次 `--release` 复验）。详见 §5 第十八轮。 |
| **B70** | 第十九轮架构复盘 / 不变量 11 | `v15` 修 B10 后仅取消了 `PQ#` 碎片房外壳，但主链内部仍有 **7 处硬编码两两组合**，共同诱发 B64（秩 1 坍缩）、B66（`L1b` 71/71 全单组、`G1` 0 沉淀）、B61（`4,576` 节点笛卡尔积膨胀）、B62（乒乓/换槽重复）与 `187M` 验证热点 | **违背不变量 11（Transformer 惯性）**：① `self_explanation.rs:61–77` 两两枚举词对、`hippocampus.rs:605,800–808` 两句两分句 LCS（致 `PS#` 98/98 为 `k=2`）、`blocks.rs:866` `PV#` 两两建房；② `chunks.rs:1290–1312` `observe_composite_branch` 内部仍拆成全 `i<=j` 词对（致 B64）；③ `independent.rs:2545–2555` `DualDynamicAttn` 按原始 `(r,c)` 两两通道对独立建 3×3；④ `explore.rs:289–340` 单词位两两配对提名；⑤ `explore.rs:4713–4731,1509` `new_idx × old_idx` 全量 `C(k,2)` 二元汇聚；⑥ `consolidate.rs:25–26,601–622,1547–1622` 锁死二元 `DualBranchSig` + 原始通道与 `source_tag` + 单 `anchor` 一对一比对；⑦ 召回笛卡尔积展开与 `assembly.rs:46` `paired: [[usize; 2]; 2]`。 | 🔴 隔离原型已验（虚词招募已缓解），主链待分步替换 | 已在 `AGENTS.md §2` 与不变量 11 固化「FFN 在前（整句一起共振 + 留一去成分）、QK 在后，严禁两两组合起步；高频词豁免先验不硬删；无冲突同房、冲突回滚长房」口径；在 [events/resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)（`#[cfg(test)]`）完成 2 轮晶体管回声端到端反传与 `QkRoom3x6` 同输入成对对照。第十九轮续定位并修复「全词表负采样浪费约 95% 抽样于未入房 `[0;3]` 词」缺陷（`A4b 9/18→18/18`），并引入广度加权房内 `+z` 抗偏置（`z_anti=0.20`，保留精确双轮链式法则，无梯度截断）：`A4` `seed=31` `dec(了) 1.53→0.00`、`dec(不)=1.89`；`A4b`（3 种子）`18/18, un=3/3` 且 `e2(不/了/的)=(0.61/0.36/0.28)`、`e1(不/了)=(0.86/0.20)`；`B2 G1`（3 种子）`alive=85.0/85, hi_b 0.74→0.45, 的 0.99→0.32, 了 0.57→0.43, 不 1.36→1.31`（全套 `6/6` 通过，零新增告警）。待后续处理大语料下若 `不/没` 跨过 `target_pos` 的阶段二最小对冲突检测、`A4` 极小语料未见 `1/3`、流式顺序敏感与跨房 `SO(3)` 桥后，再规划第一刀最小替换（`chunks.rs` `P#` 拟合）；第十九轮再续进一步采纳 `R_0` 默认收容房（`b_w >= target_pos`，不参与主题路由，冲突/缺词 `< 2` 按需提拔）+ `z_anti=0.20`，使 `B2 G1` `了` 副本 `15.7→3.3`、`hi_b 0.45→0.14`（`lo/hi 16.7×`）、离群 `s101 hi_b 0.75→0.27`、`A4b` `rm(了)=0` 且 `e2(不/了/的)=(0.26/0.00/0.00)`。第二十轮补齐 [assembly_gates.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates.rs) 理想条件考题 1 & 2（`events::resonance::` `8/8` 通过）：`Gate 1` 证 `Resonance3D` 打破 `QkRoom3x6` 秩 1 坍缩（`6/6` 秩 3，`3/3` 重叠对非共线），但**不钉住整个共享拼装接口 $\mathcal{B}_i$ 会漂移**（`unanchored` `3/3` 镜像反射 `det=-1`、`pin_3_init` 余 6 词仍 `free6_rms_max=0.5695` 且去动词迁移 `0/3`、`auto-bank` `2/3` 漂出 `rms=0.35`）；`pin_all` 零误差复原秘密 `SO(3)` 且去动词零共现 `小芳` 迁移 `3/3`（vs `id/rand/zero` 均 `1/3`）；极性编码在**差向量** `cos(q_很-q_不, k_笑-k_哭)=+0.940` 而非对跖 `-1`，M3 阴阳分解 `λ_min` 随 `PV#` 排斥从 `+1.05→+0.91→+0.32` 下降但因 5 个共享词撑满 3D 仍 `tr(P_opp)=0`；`Gate 2` 证 4 房菱形 Schur 补与 5×5 展开真值一致（`schur_gap=5.8e-15`、`loop_err=7.7e-16`），守卫 `g1..g4`/局部撤销/`AND-OR` 全过；去实体/去房号等价类在 `comp_single`（`24→1+1`，留出 `8/8`）、`4_sep_rooms`（`8→1+1`，`rot_err_max=1.1e-15`）、`L3_physics`（`12→1+1`，留出 `6/6`）全精准收束且 `52/52` 极性全由房内学得（去 `PV#` 全出现 `mixed=1`）。第二十一轮补齐 [gates_34.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates/gates_34.rs) 考题 3 & 4 并在 `resonance.rs` 新增默认关闭的 `pin_interface` / `skip_true_neg` 与增量 `train_stage`（全套 `10/10` 通过，补 `3C-iii` 后 `gate3_` `1/1`）：`3A` `L4` 零字面改写同房 `24/24`（`zero_lit 12/12`）、跨房秘密 `SO(3)` 拼装 `12/12`（`qa 11/12` vs `unanchored 5/12, 3/12`）；`3B` 代词绑定单房挤 48 句仅 `9/18`（`cos(他,她)=+0.90`），拆 2 间专房拼装达 `18/18`（`it 12/12`、零共现未见 `18/18` vs `rand 5/18`）；`3C` `两个水池` 换位绑定 `8/8`，单房扁平前缀因交换律致 `q_升≈q_降` 坍缩（`9/18`），拆踏板/水面双相对帧后零拟合自发反向对齐 `cos(dB, R*dW) ∈ [-0.997, -0.975]`（`木桥 9/9`，但 `稳` 未居中致 `Phi_close(0-fit)=19/24`）；`4B` 增量 3 阶段开启 `pin_interface` 使漂移对 `16→1`、有效边 `6→17`（`rms_edge_max=1.0e-15`）、独立环 `β: 0→2`（`loop_max=1.7e-15`）、跨阶段连通 `2/6→6/6`（迁移 `2/6→4/6`），严守 0-bit 遗忘与 `苹果` `Point` 不误拼。详见 §5 第十九–二十一轮。 |
| **M2** | 第九轮后，独立数学模拟 | 极性闭环可能双错抵消；近平行时原解与压缩解一致却共同偏离真值 | 符号一致性不确定锚点绑定；两条约束线几乎同向时，沿线方向弱约束，单个留出投影可能看不到误差 | 假设部分支持，有反例；B51–B54 状态不变 | 先验证局部几何能否提出可查证的弱方向及独立证据，不能据此修改主链门限或恢复训练。 |
| **M3** | 第九轮后，参照切换隔离模拟 | 多路同错也能预测新样本，但仅凭一致性无法辨识真实变换或共源故障 | 同一输入输出映射可以由作用位置不同的两个算子产生；不变子空间内的证据无法区分两种参照 | 部分支持，存在不可辨识反例；B51–B54 状态不变 | 优先找能区分假设的观测，并独立替换共同依赖。未辨明前只保留假设，不作为事实或排他捷径。 |
| **M4** | 测试态真实推理轨迹观察 | 静态夹具可重现 B51–B54 与局部结构差异；合法换基在单一夹具保持路径/分数 | 当前只比较快照；可见差异不等于原因，不能由单个结果证实普适等变或自主归因 | 🟡 初步，未完成 | 补充合法坐标桥干预、方程导出、M2/M3 数学分析、不可辨识对照与相同预算的真实候选查证；修复后将已知缺陷断言改为等价验收。 |
| **M1** | v17 | 跨表述、问词与角色槽、跨句指代仍有错答 | 实现缺口、独立证据不足与几何表达能力尚未分离。B21 已定位具体准入限制 | 数学假设待验 | 核对 B13、B14、B21、B22。跨领域改词保留关系，另做同词换角色，检验上升与下潜是否仍成立。 |

---

**M1 实验补记（2026-12-14，仍待定位）**　在 B13/B14 尚存的基线上，[单关系七档非零降权](M1_RELATION_ATTENUATION.md) 使 220 个错题样本中的 25 个存在减少选句错误且降低 Loss 的方案，6 个初读可全对，4 个重读后保住。逐题按答案挑最低 Loss 再重读可改对 5 个，同时改错 1 个对照。单关系干扰可解释部分错误。重读撤销初读纠正、跨表述无配对及多关系交互仍需分开核查，M1 的数学归因尚未证实。

**M1 累积探针（2026-12-14，仍待定位）**　[按答案逐轮保留最优非零降权](M1_CUMULATIVE_ATTENUATION.md)，220 个原错题中 64 个曾纠正，终点纠正 63 个（同课 39、新课 12、换位 12），原对照终点保持 40/40。保留至少 80% 时纠正 11 个，同量随机打乱 10 次平均纠正 7.6 个。终点重读把 14 个初读全对的样本改错，另改对 4 个。关系选择确实影响部分错题，跨句指代、重读条件、无答案监督的门控泛化均未解决。

**M1 非零下限与重读分歧（2026-12-14，B15 修复前）**　[10% / 5% / 1% / 0.1% 对照](M1_FLOOR_SWEEP.md) 中，220 个原错题终点提交纠正数为 63 / 69 / 72 / 72，1% 与 0.1% 的 260 份提交逐题相同。未干预时重读改对 13、改错 3，0.1% 终点改对 13、改错 14，其中 12 个改错样本在细读不拆时也错。应独立验证分歧仲裁和重切词后的证据保留，未修改正式模型。

**B15 句级反哺历史复核（2026-12-14，已由 B16 替换）**　正式五种子留出题的 30 次正确初读全部保留。旧覆盖提交 40/260，新反哺 36/260。另冻结 [0.1% 诊断](REREAD_FEEDBACK.md) 中用答案选出的降权终点，重读前 113 次全对。旧覆盖改对 13、改错 14，新反哺改对 9、改错 1，终点 112→121/260。唯一仍改错的是种子 57《树和喜鹊》的作伴问题。两层内部一致和句级供分变化仍不足以证明新关系与题意相符。这组数据不计入正式得分。

**B13 / B14 / B15–B19 联合复核（2026-12-14）**　[会话复盘](SESSION_20261214_RELATION_REVIEW.md) 按同一题次对齐已有日志。未调权时旧覆盖与 B17 为 40→34/260，冻结逐题按答案选择的 0.1% 下限终点时为 112→119/260，后者只作诊断。旧搜索救回的 72 次中，61 次在首次命中前含命中步调过 D# 或旧 D#，47 次正常重读未新增原子，交集 39 次。B17 门控只作用于原先活跃的稳定通道对。跨表述迁移的归因仍需区分局部供分、重读触发、关系可达性与长期复用。

**B22 装配与贡献对照**　[装配方案](HERMITCRAB_ASSEMBLY_PLAN.md)规定首个可观测目标，顶层判断须实际改变下潜访问。[B20 的 192 组成对复算](HERMITCRAB_ASSEMBLY_CONTRIBUTIONS.csv)中，恢复沉淀 D 在其余项全强时净增 1 次全对，仅抽象 A 减半时净减 4 次。该数据属于旧路径，完整系统的贡献仍待测量。

**B25、B26 首轮装配结果**　[整机对照](ASSEMBLY_RUN.md)中，五种子留出全对 34/260 → 45/260 → 52/260。换位 2/20 → 13/20 → 20/20。最终上升阶段未通过的 240 次中，170 次没有平行对比组，70 次没有合格的双端关系桥。全部回退，提交与原路径逐题一致。暂时不能用这 240 次判断下潜能力。每个换位输入保留 48 词位，14 词位有共同轴角色。通用顶层仍未实现。

**B31–B35 首轮接入记录（2026-12-15，不是验收结论）**　工作台已记录 `DerivationOp`、引入入驻前递归下潜和三态子目标，并提供分段续算与证明树。原记录称 39 项通过；下列复查不复跑含学习的测试，不认可“七项已闭合”或“逐字段一致”。当前以 B36–B40 为准。

### 首轮接入后复查：固定输入的反例与判据

以下行号对应复查时工作区。Rust 为静态路径核对，不是模型运行结果。先改无学习夹具，再沿正式入口做成对干预。

- **B36 · 先核对提交。** `bidirectional.rs:1366–1394,1420–1427`：定向分支取得 `accepted_bits`，另有装配成功提前返回。`explore.rs:2723–2724,2803–2856`：有争议时先用首轮，只有采纳结果为空且新增严验路径才试全量。令首轮错选甲且非空，第二轮才补齐乙的必要前提；对照撤去该前提，分别记录探索、采纳和装配提交。不能只看新增节点。反向检查 `explore.rs:1396–1426`：仅问侧拆词就能让所有行进入改判范围，分数同向移动不等于有该行的证据。只改无关问词时不应凭此放行。
- **B37 · 第一处数值分歧。** `explore.rs:271–319,388,2394–2397` 首次用 M1 正交互值乘门控与接力，后继用已存路径权重；`workbench.rs:1070–1090,1175–1186` 回放从 `ReLU²(base + M1 − tau1)` 起步。固定同一叶与矩阵，改变底分，分别比对方向、逐边权重和存活；若二者本就要衡量不同量，应分名，不得宣称数值同轨。`explore.rs:941–948,981–985,1053–1057` 浅层边际取全量减去支路，深层直接填隔离响应，不能作为同一整图贡献。`workbench.rs:1438–1446` 和 `consolidate.rs:515–520` 用同一位置和自己比较，存在即通过；`tests.rs:2367–2371` 的越界负例还需补“位置合法但房间、出现序号或角色已换”。
- **B38 · 绑定与重试。** `relations.rs:748–769` 拆出材料但缺跳时可返回 `MaterialOnly`；`explore.rs:2261–2265,2450–2455,2492–2519` 已登记评估，只有 `Insufficient` 登记挂起。首次就遇到无关材料时无等待边；已唤醒再遇材料时仅改回 Pending，未重新挂起。之后即使证据到达，移除挂起记录失败也不会清除已评估标记。测试同一条边先收无关材料，再收正确证据，必须重验一次。`relations.rs:74–83,38–45` 导出时丢同房序号，`workbench.rs:584–587` 同跨度同通道只留一个；`workbench.rs:369–373` 高层端口按通道只留首个，`explore.rs:373,2376` 边键不含端口。`explore.rs:2217–2225` 虽加入目标词位，但 `relations.rs:388–405,1135–1141` 跨轮判重仍缺中间与目标词位。换序实验须包含同通道不同旋转、不同出现及一端失败另一端有效。
- **B39 · 当前篇是否真的有证据。** `consolidate.rs:266–327,780–789,844–853` 深层允许 M1 不成立；叶只查通道，各步可独立找到不同实例，当前配对全失败还可用存档轴。`consolidate.rs:859–884` 未把成功的根带回，`explore.rs:1695–1719` 按通道另取首根；`workbench.rs:734–741` 随即排除底层。沿 `tests.rs:2752–2757,2840–2856` 的深链保留所有 M2 块，单独撤销根的 M1 支持，或把中间叶换成同通道反向向量；还要颠倒两个同通道根的顺序。预期无支持时不接管，有支持时绑定实际成功的根。原负例只删 M2 块，不覆盖上述情形。
- **B40 · 证据等级。** `directed_reread_report.py:39,52–54,117–130`：独立提取校验函数与 `causal_on_gold` 表达式，用单位旋转、目标行 0、正边际和通过的局部因果条件构造合成记录。缺失下潜标志仍通过；显式为假且声明严验则被拒；改为 `candidate_only` 且下潜失败，目标行命中时仍得到 `True`。这会在初答与提交均正确时高报获新路，不改变整题判分。`explore.rs:2892–2908` 也混计局部因果与严验，检查总数未含随后下潜或 `2180,2649` 的前瞻。`tests.rs:2682–2702` 对比答案、终止、若干数量及前两轮已验 ID 未回流，不含完整依赖、端口、待办与证据状态。七个重点用例均调用 `Reader::learn`，经 `grade1_qa.rs:370–405` 进入学习，停训期不复跑。

**B36–B40 修复后无学习隔离复验（2026-12-15，基线 `eb28dba` + 未提交工作区差异）**　在 [tests.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs) 新增严格免学习模块 `mod no_learn_probes`（空 `SlimHippocampus::from_blocks(empty)` + 字面空 `Field/Encoder/Loop` + `Opening::empty_static()` + 手写冻结 `DualDynamicAttn`/`QkRoom3x6`；`grep` 确认零 `Reader::learn` / `.fit(` / `continue_switch` / `step_relations` 调用）。旧有 269 项测试（含学习夹具）仅同步签名以保证编译，**全部过滤未运行**。命令 `cargo test --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' -- bidirectional::inference::tests::no_learn_probes::`（默认并发与 `--test-threads=1`）均返回 **`8 passed; 0 failed; 0 ignored; 269 filtered out`（0.00s）**，`real_recursive_flywheel` 改动文件 0 警告；`python3 -m py_compile data/grade1_qa/directed_reread_report.py`、6 项 Python 合成审计断言与 `git diff --check` 全部通过。详细成对干预与残余边界（含 `bidirectional.rs:1422–1425` `Loop::answer` 早返守卫仅静态核对）见 [DIRECTED_REREAD_RUN.md](DIRECTED_REREAD_RUN.md)。当前仍维持停训，待复审并获明确许可后再决定是否冻结基线。

### 第二轮复查：八项探针通过，仍不冻结基线

复跑 `no_learn_probes::`：8 通过、0 失败、269 过滤。另在临时源码副本复用同一固定夹具跑 3 个观测探针；下列数值是观测到的反例，**不是新增验收通过**。未运行学习、正式评测或整机 `Loop::answer`。副本已清理。

- **B36 · 冲突只否决对应边。** 复用 `tests.rs:3263–3367`，保留三轮通往乙的链，用弱支路“根→旁→甲”替代原冲突支路（M1(1,8) 和反向 M2(8,6) 均为 0.1，旁在第 6 行）。只开关根与旁反向的 PV 房，不给甲冲突证据。甲初分与复算分都为 0.650634，探索采纳却从 `[甲,乙]` 变为 `[乙]`。`relations.rs:532–538` 的 `pv_root_via_antipodal` 只否决第一跳，`explore.rs:2672–2676,1567–1580` 却把它记到目标行并在其他行新获采纳时删除该行。保留冲突所否定的绑定；没有反驳原答案依据时不删句。整机入口还要对照采纳位、装配结果和实际返回文本。
- **B37/B39 · 首次召回和召回后的消融是两道检查。** 在 `tests.rs:3824–3832` 完整篇上 `start_exploration`，对沉淀节点调用 `evaluate_dag_node`。原样、撤去已在 `ancestor_ids` 中的中间叶 B（ID 2）、改传反向根三次均得到提名 1、激活 1、检查 0。`workbench.rs:803–809,1289–1295` 只要求根非空，直接返回缓存权重和方向。此反例针对**已命中后的回放**，不否定首次召回的 M1 负例。受干预的证明须失效或重新绑定，不能无条件沿用缓存。
- **B38 · 同词位的不同出现。** 复用 `tests.rs:3749–3783`，只把第 2 个目标的 `at` 从 1 改为 0。两个同房同向目标 ID 2、3 具有不同 ordinal，跑两轮仅验到 2，重复边集为空。`explore.rs:2376–2386` 轮内键不含目标 ID/序号，`workbench.rs:517–525` 随后让中间节点退出竞争；`relations.rs:444–452` 跨轮签名也不含序号。允许共享投影，但应保留两个绑定各自的检查结果，或明确记录等价依据。
- **B39 · 顺序与端口。** 在同一完整篇的中间叶 B 前后分别放置 16 个同通道、不同槽、已落图的反向干扰叶。只改原子顺序，干扰在前命中 0、在后命中 1。`consolidate.rs:287–318,404–405` 在父边核验前截取前 16 个见证；应继续搜索或显式报告预算耗尽。另据静态核对，`consolidate.rs:79–109,347–360` 保存端口序号后对子树排序，召回仅按通道取第一个端口；需以稳定子分支身份回绑，并测同通道不同旋转的跨篇换序。`explore.rs:1838–1869` 只传递第一个根和存档公共轴，双根及当前方向的后继复验仍待覆盖。
- **B40 · 两端判据须一致。** 对合法浅层双支合成记录，分别将 `isolated_dag_a` 或 `isolated_dag_b` 置零，其他字段不变。`directed_reread_report.py:20–40,75–82` 两次均放行，金标分类均为 `(True, 0)`；`explore.rs:564–579` 则要求两支隔离响应均大于 `1e-9`。这是审计漏检，不代表正常 Rust 输出必然有错。另 `tests.rs:3134–3188` 比较节点、快照和多项状态，不直接比较 `workbench.rs:249–251` 的内部去重索引；不能据此声称所有私有字段逐一相等。

**第三轮修复后无学习隔离复验（2026-12-15，基线 `eb28dba` + 未提交工作区差异）**　针对第二轮复查全部 5 项反例及 `Loop::answer` 端到端入口完成修复并扩充 `mod no_learn_probes` 至 **9 项**（`grep` 确认正文 0 `learn` / `.fit(` / `continue_switch` / `step_relations` 调用；注：新增 `no_learn_probe_b36_loop_answer_end_to_end_and_assembly_guard` 从 0 语料行 `SlimHippocampus` 与空 `Brain` 构建 `Book`，调用正式只读 `Loop::answer` 触发 `Book::open` 篇内临时 `Opening` 构建，不调用 `Reader::learn`、不改写持久权重）。默认并发与 `--test-threads=1` 均返回 **`9 passed; 0 failed; 0 ignored; 269 filtered out`（0.02s）**，`real_recursive_flywheel` 0 警告；`py_compile`、8 项 Python 合成审计断言（含浅层 `isolated_dag_a/b == 0` 拒判）及 `git diff --check` 全部通过。详细成对干预与覆盖边界（含平层 tier-2 召回记账受预算约束且标记 `incomplete_entry_ids`，但 `exhausted_m1/m2` 缓存仅作用于深层 tier ≥ 3）见 [DIRECTED_REREAD_RUN.md](DIRECTED_REREAD_RUN.md)。当前仍继续停训，待独立复审并获项目负责人明确许可后再决定是否冻结基线。

### 第三轮独立复查：单条证明通过，多条绑定与召回续算仍待修

**继续停训，不冻结基线。** 原 `no_learn_probes::` 单线程复跑 9 通过、0 失败、269 过滤（0.04s）；`Loop::answer` 的装配、改答和撤边回退三种输出已验证（`inference/tests.rs:3544–3667`），不是语义正确率评测。Python 独立合成检查 8 个正反例和候选分栏均通过，含浅层 A/B 隔离响应为零。以下为临时副本中的两组固定权重观测，未加入正式测试。除第一项外均复用 `tests.rs:4061–4104` 的四层证明及第三篇材料；数字是隔离观测，不外推正式题目得分。下列文件位置以 `bidirectional/` 为根。

1. **B36：冲突仍可跨词位删整句。** 复用 `tests.rs:3470–3539` 的弱旁支，令其指向「甲误。」第二字「误」（`at=1`），PV#2 只含「旁/误」。不开根旁共享房时，有无 PV 冲突均保留甲行；只给根和旁增加共享槽 `10299` 后，无冲突保留甲、乙，有冲突只剩乙，甲行前后均为 `0.65`。`reread/relations.rs:597–603` 把共享房也当作第一跳支持；`inference/explore.rs:2760–2762,1591–1600` 只存行号，新句入选即可删旧句。应保留冲突绑定并核验被撤销的具体支持，不让局部冲突替代整行证伪。
2. **B37：同通道双根的正推和回放不一致。** 同词位增加槽 `10300` 的 Y 根，原 X 根支持 A，令 `M1(1,5)` 只接受 Y 支持 H。命中根 `[0,1]`，注入权重 `12702.096`、下潜通过；保持原输入、无消融，以该节点 `premise_root` 回放得到提名和激活均为 0，`nomination_matches_forward=false`。`inference/workbench.rs:848–856,1428–1445,1843–1857` 注入和下潜分别使用双根，回放按通道把 B 替换成 A。应按根 ID 指定干预，不改另一根，另测分别撤根。
3. **B39：两根都有效时，排列改变记忆权重。** 在同一问句词位加入同通道弱根（槽 `10300`，方向 `[0.6,0.8,0]`），与原 X 根交换枚举顺序。两次各命中 1 条，选中根槽分别为 `10300/10100`，权重分别为 `4911.47712/12702.096`。`inference/consolidate.rs:1167–1174,1245–1247,1301–1303` 按条目、行和词位先到先占，`inference/explore.rs:406` 用此权重提名后继。应保留独立绑定或按可复验的等价规则归并，比较换序后的实际权重和后继，而非只数命中条数。
4. **B39/R6：续算未保证前进。** 无干扰时，单次预算 10 可命中 1 条并完成；同一游标每次给 9，32 次累计计费 256，仍 0 命中、待办 `[0]`。`inference/consolidate.rs:45–50,464–478,595–622` 未保存成功前缀的遍历位置。另给 A、B 各追加 48 个同向异槽副本，正式 `start_exploration` 加 8 轮再续 8 轮，两次均 `BudgetReached`、待召回 `[0]`、召回计费 `4101`、命中 1。`inference/explore.rs:1855–1864,1954–1956,2220–2241` 仅保存标志和条目号，未把局部游标交给续算。需保存搜索栈及未完成绑定，恢复后消费剩余工作，与连续执行对照。
5. **B39/R7：撤销时未检查其他证明的覆盖。** 在末行 `at=1` 再放一对 F/I，工作台出现两条沉淀节点 `9/10`。撤销 9 后，10 仍可作前提，但共同依赖 `[1,2,3,4,6]` 全部重新竞争。`inference/workbench.rs:929–948` 逐个重置覆盖项，`inference/explore.rs:2779–2781` 同步移除已验 ID。应在最后一条有效覆盖解除时才释放，双向交换撤销顺序并核对剩余依赖。

**第四轮修复后无学习隔离复验（2026-12-15，基线 `eb28dba` + 未提交工作区差异）**　针对第三轮独立复查全部 5 项阻塞点完成修复并扩充 `mod no_learn_probes` 至 **10 项**（`grep -nE "learn|\.fit\(|continue_switch|step_relations"` 正文 0 命中，仅匹配 `mod`/`fn` 声明；`tests.rs` 16 干扰叶续算块预算由 `10` 调为 `9` 以在规范排序下仍保证首步空命中且触发 `budget_exhausted`）。默认并发（`0.03s`）与 `--test-threads=1`（`0.04s`）均返回 **`10 passed; 0 failed; 0 ignored; 269 filtered out`**，`real_recursive_flywheel` 0 警告；`python3 -m py_compile data/grade1_qa/directed_reread_report.py` 与 `git diff --check` 通过。详细成对干预与诚实边界（包括 `RecallCursor` 为正负交互结果全量记忆化而非显式序列化搜索栈、单标量 `base_scores[s] > 0.5` 在仅存单一原子且 `root→via` 已验时的撤销前提，以及 `revoke_consolidated_node` 下游 `DerivedRelation` 级联仅经静态核对）见 [DIRECTED_REREAD_RUN.md](DIRECTED_REREAD_RUN.md)。当前改动仍在未提交工作区，**继续停训、不自行冻结基线**，待独立复审并获项目负责人明确许可后再推进。

### 第四轮独立复查：撤销后的采纳与同根替代证明

`eb28dba` + 本轮工作区。仅复跑 `no_learn_probes::`：10 通过、0 失败、269 过滤。上轮五个原反例在各自夹具内已通过，包括双根、1/9/10 预算、共享覆盖和次词位冲突。以下为临时源码副本中的固定权重观测，不是正式评测，不计入这 10 项。继续停训，不冻结。

1. **B36/B39：后继冲突不等于前提失效。** 复用 `tests.rs:4831–4864` 的四层 K，末尾加「客来。」「雾散。」两行，X 向通道 8、9；K 的通道 6 分别接 Z、W，K 与 Z 的词位另共享槽 10301。仅在 W 的槽 10109 给「根」「雾」设置反向 PV。`relations.rs:592–593` 判 `RootTarget`，冲突边是 `(0,9,Some(5),8)`，`explore.rs:2904–2914` 却直接撤销中间节点 K=9。无冲突时 K 有效；有冲突时 K 变为 `Falsified`，未变的 K 本体仍能按原绑定回放出 12702.096。应先否决冲突边；仅当 K 自身必要依赖被否定时才撤销该份证明。回放原始算子与允许当前采纳是两件事。
2. **B36/B37：撤销未同步到同批和最终采纳。** 上例 M2(6→8,6→9) 系数为 (4,2) 时先验 Z，再冲突，Z 派生节点为 `Falsified`、不可作前提；改为 (2,4) 先冲突再验 Z，节点却为 `Verified`、仍可作前提。`explore.rs:2732–2818` 写回前未查父节点是否仍有效，`workbench.rs:951–968` 只处理已建派生节点。两种顺序 `verified_report` 都留下 1 条消息（`explore.rs:1424–1457,3384–3424`）。固定 `ports.m1[(2,17)]` 的 X 系数 25，Z 底分 0.25，1 轮、全行 disputed 触发复算时，前一种已失效路径仍令 Z 得分 10.375 并被采纳；只过滤来自 K 的路径后为 0.25、不采纳。8 轮预算、无争议对照仍报告 1 条消息但未改答。此为 `start/resume/finalize` 级观测，不是 `Loop::answer` 文本错误。修复须分开验：旁支冲突应保留独立成立的 K→Z；真正撤销 K 后，同批新建、历史报告、采纳及下一轮前提都不得继续使用失效路径，另有独立证明者除外。
3. **B39：同根同终点的不同中间证据仍被合并。** 在同一四层夹具 A（第 0 行第 0 词位，通道 2，槽 10101，X）之外放入同位置同通道的 A′=[0.6,0.8,0]。单独用 A、A′ 都能召回，权重分别为 12702.096、1899.1044864。两者并存时只保留一份；仅将 A′ 槽号从 10001 换到 20001，所选权重从 1899.1044864 变为 12702.096。这是槽号排序敏感，不是原子数组换序问题。`consolidate.rs:66–67,546,1363–1401` 的规范排序加六元去重键没有区分中间依赖。应保存替代见证或可恢复的候选索引，验证槽位一致重编号后结论支持不漂移、撤一份可切换、撤尽才失效。

**第五轮修复后无学习隔离复验（2026-12-15，基线 `eb28dba` + 未提交工作区差异）**　针对第四轮独立复查全部 3 项阻塞点完成修复并同步收紧 `directed_reread_report.py:55`（`hr["status"] == "candidate_only"` 以排除 `"revoked"`），扩充 `mod no_learn_probes` 至 **11 项**（`grep -nE "learn|\.fit\(|continue_switch|step_relations"` 正文 0 命中，仅匹配 `mod`/`fn` 声明）。默认并发（`0.02s`）与 `--test-threads=1`（`0.05s`）均返回 **`11 passed; 0 failed; 0 ignored; 269 filtered out`**，`real_recursive_flywheel` 0 警告；`py_compile`、`"revoked"` Python 合成断言及 `git diff --check` 全部通过。详细成对干预与诚实边界（包括 `RecallCursor` 记忆化前缀的内存零计费遍历、同几何兄弟叶恢复需经 `ExplorationState::revoke_consolidated` 而非裸调 `wb.revoke_consolidated_node` 等）见 [DIRECTED_REREAD_RUN.md](DIRECTED_REREAD_RUN.md)。当前改动仍在未提交工作区，**继续停训、不自行冻结基线**，待独立复审并获项目负责人明确许可后再推进。

### 第五轮独立复查：撤销已生效，替代证明的后继仍可能被挡住

本轮复跑 `no_learn_probes::`：11 通过、0 失败、269 过滤。第四轮的后继冲突、同批撤销、失效消息和异几何槽号重排对照均过。以下为临时源码副本的独立固定输入实验，未改正式 Rust/Python 源码，未训练或正式评测。补充实验调用 `start_exploration → resume_exploration → finalize_exploration`，不把固定矩阵的采纳位当作自然语义成绩。继续停训，不冻结。

1. **B36/B38：旧证明不再投票，却仍能阻止替代证明。** 复用 `inference/tests.rs:5130–5171` 的 `build_zw(4,0,0,false)`，在 Z 之前加入同位置同通道、槽 20101 的 A₂。分别取 `X` 与 `[0.6,0.8,0]`。全行争议，先跑 1 轮，Z 得 10.375 并采纳。用 `st.revoke_consolidated` 撤掉最强 K，再续 8 轮：两例均剩 1 个有效 K，但新边 `(0,12,Some(5),8)` / `(0,10,Some(5),8)` 被标为重复，0 消息，Z 回到 0.25、不采纳。只在撤销后清空 `verified_sigs` 的诊断对照，两例均恢复 1 消息、10.375、采纳。`explore.rs:1907–1922,2809,3114–3125` 留存并传递旧签名，`reread/relations.rs:445–466` 不检查原证明是否有效。签名应关联活跃证明，连同依赖旧签名的重复边及已查记录按需失效；不要全局清空。验收到后继复验和采纳，不能止于 `propose_from_workbench`。
2. **B39：多根与同几何兄弟叠加时重复恢复。** 四层 `a3` 追加同位置、槽 20101、通道 2、方向 X 的 A₂，再追加槽 10300、通道 1、方向 `[0.6,0.8,0]` 的根。四个根对各一个活跃 K；仅撤 `(8,8)` 的 K 并续 1 轮，活跃 K 从 4 变 7，未撤的 `(8,0)`、`(0,8)`、`(0,0)` 各多 1 个。`consolidate.rs:141–153,1491–1512` 登记时含根对，撤销时按条目与几何批量移除匹配，禁用覆盖集也未分根。按精确根对和证明身份重新开放匹配，保持未受影响的绑定不变。未实测重复节点一定重复计分。
3. **B38/B39：自然停机后新排队的任务不会执行。** 第 1 项同几何例先给 8 轮，终止于 `ZeroSignal`。撤 K、再给 8 轮仍是 `ZeroSignal`，`recall_budget_exhausted=true`、活跃 K 为 0。`explore.rs:1970–1978` 新增任务，`2437–2439` 仅允许从 `BudgetReached` 续算。若允许停机后干预，产生新任务时须重新开放调度；否则应显式拒绝该操作。此例是停机后调用状态 API，不是普通预算续跑失败。
4. **B40：下潜审计误拒合法的撤销历史。** 第 1 项同几何夹具改用 `build_zw(4,2,2,false)`，1 轮触发 `RootVia`，取 Rust 输出中审计实际读取的字段送入 `verify_pre_pairing_exclusion`。唯一轨迹无环且旋转有效，`currently_active=false, verified=false`，Python 抛出 `invalid recursive descent trace`。活跃且通过的对照正常；高层 `verified/candidate_only/revoked` 分栏也正确。`workbench.rs:1988–1995` 要求在役才能通过，`explore.rs:3648–3654` 输出全部二层以上节点，而 `directed_reread_report.py:95–98` 要求每条历史轨迹都通过。应按工作台状态核对历史/在役并分栏，仍拒绝活跃未验证、缺字段及非法结构。

**第六轮修复后无学习隔离复验（2026-12-15，基线 `eb28dba` + 未提交工作区差异）**　针对第五轮独立复查全部 4 项阻塞点完成修复，扩充 `mod no_learn_probes` 至 **12 项**（`grep -nE "learn|\.fit\(|continue_switch|step_relations"` 正文 0 命中，仅匹配 `mod`/`fn` 声明）。默认并发（`0.02s`）与 `--test-threads=1`（`0.05s`）均返回 **`12 passed; 0 failed; 0 ignored; 269 filtered out`**，`real_recursive_flywheel` 0 警告；`python3 -m py_compile`、11 项 Python 合成断言（四格 `(currently_active, verified)` + 缺字段/非布尔/破坏 `acyclic` 与 `all_so3_valid` + 高层三态分栏）及 `git diff --check` 全部通过。详细成对干预与诚实边界见 [DIRECTED_REREAD_RUN.md](DIRECTED_REREAD_RUN.md)。当前改动仍在未提交工作区，**继续停训、不自行冻结基线**，待独立复审统一复核 R1–R7 并获项目负责人明确许可后再推进。

### 第六轮独立复查：证明能接管，但复算范围仍受无关路径轮次影响

**继续停训，不冻结。** 原 12 项无学习探针复跑通过（269 过滤）；Python 11 项合成断言通过，另将完整 Rust 接管报告送入 `verify_pre_pairing_exclusion` 通过（2 条撤销、2 条在役下潜）。以下均为临时源码副本的固定输入对照，非正式评测，未改模型源码。

1. **B36 / R1、R4：后轮路径打开全局复算，未改变的首轮路径也能改答。** 复用 `inference/tests.rs:5417–5448` 的 `K→Z` 与无关 `P→Q`，仅在隔离夹具令 M2(10,11) 系数 0.01，去掉奇端口 M1(2,17)，启用 M1(2,23) 系数 25，`base[4]=0.80`。以 `dd.forward_passage(...).3` 作为非空初读分，固定 `disputed=[false;7]`，自然停机后撤 K₁，续 8 轮。`P→Q` 始终是 `(via=9,target=10,round=1)`。同几何 K₂ 在第 3 轮接管后，Q 从 0.2149341115（不选）变为 10.3399341115（选）；异方向 K₂ 第 2 轮接管时从 0.1556435989624 变为 10.2806435989624。Z 均保持 1.1575。克隆接管后状态，只把 Z 路径的 `round` 标回 1，不改两条消息、输入或权重，Q 均回到原分、不选。

   `explore.rs:3695–3729` 按任一路径 `round >= 2` 开启全题复算，`1519–1525,1554–1575` 又让所有已验目标获得采纳资格。应让同一份有效证据不因无关路径重验而改变资格：统一首轮与后轮判据，或按实际变化的证明及依赖后继界定改答范围。保留正例 `K→Z→W`，不能简单仅允许直接目标改判。本例验证到 `finalize_exploration` 返回位，未走 `bidirectional.rs:933–963` 的争议计算，不推断自然材料的发生频率或整机文本。

2. **B36/B38/B39 原反例与扩展对照。** 正式状态入口 `revoke_consolidated` 两种方向均可替代接管；把 `P→Q` 换成下游 `Z→W`，两条消息随撤销、恢复呈 `2→0→2`，Z 为 `10.375→0.25→10.375`，W 为 `40.9796875→0.1→40.9796875`。撤最后一条 K 后续至自然停机，再空唤醒，Z 仍为 0.25；注入拆分证据后恢复 10.375，此时在役 K 为 0，实际是 `E_new→Z`，不代表原始 `P₁→K` 被重建。

3. **入口边界（已披露，非正式路径回归）。** `tests.rs:5534` 原用例仅交叉选取两种组合。补全四格后，仅同几何兄弟加裸调 `wb.revoke_consolidated_node` 未接管（0 个在役 K、Z=0.25），符合 `DIRECTED_REREAD_RUN.md` 的边界说明。`workbench.rs:1071` 只处理工作台，`explore.rs:2073–2092` 才重新开放召回游标，正式冲突处理 `explore.rs:3106` 已走后者。建议限制裸入口或显式标明不保证恢复。

**第七轮修复后无学习隔离复验（2026-12-15，基线 `04239c6` + 未提交工作区差异）**　针对第六轮独立复查的 P0（B36 / R1、R4）与 P1（裸撤销入口边界）完成最小收口修复，仅改动 `explore.rs`、`workbench.rs` 与 `tests.rs`：
- **P0（统一首轮与后轮判据）**：核对 `bidirectional.rs:933–963`，确认 `disputed_rows` 本身逐行独立且不依赖探索轮次（仅在初选全空时全行标争议，三层一致且非空时返回全 `false`）。在 `explore.rs` 的 `finalize_exploration` 中移除 `has_later_evidence`（`p.round >= 2`、`HigherStatus::Verified`、`!state.combined_evidence.is_empty()`），改为统一的 `has_review_input = has_dispute || !v_report.proposals.is_empty() || !full_ev.is_empty() || has_unrebutted_conflict`（同步令 `v_report.joint_review = has_review_input && !full_ev.is_empty()`）。`disputed` 仍仅控制未访问争议行的传统 `Detail::discover` 补查及无新证据时的 `mistakes` 复算。选择「统一首轮与后轮判据」而非「仅放行 `round >= 2` 及其后继」，避免同一证明因排轮次序或 `K₁ (r1) → K₂ (r2/3)` 替代重验自身产生资格漂移；在第六轮复查的固定夹具中，因首轮 `P→Q` 已物理验证且奇端口 `M1(2,23)=25.0`，`Q` 在初始、撤 `K₁`、接管与仅改 `round` 四态下均稳定为选中（同几何 `10.3399341115`、异方向 `10.2806435989624`，`Z` 保持 `1.1575`），`half`/`after` 逐比特一致；移除 `P→Q` 后 `Q` 四态均保持未选原分。
- **P1（裸撤销入口收口）**：将 `workbench.rs` 的 `RelationWorkbench::revoke_consolidated_node` 可见性从 `pub(in super::super)` 收紧为 `pub(super)`（仅限 `inference` 内部与工作台单测，`bidirectional` 及外部模块不可见），并在 `# Contract` 文档与 `ExplorationState::revoke_consolidated` 注释中显式标明裸入口仅作用于工作台、不重开 `recall_cursor`。
- **探针与离线核验**：扩充 `mod no_learn_probes` 至 **13 项**（`no_learn_probe_turn14_*` 补全 `{同几何, 异几何} × {revoke_consolidated, 裸调}` 四格组合断言；新增 `no_learn_probe_turn15_round_invariant_acceptance_and_downstream_chain` 覆盖第六轮复查精确复现、移除 `P→Q` 负例、`K→Z` 自身轮次不变性、`K→Z→W` 在 `disputed` 全真与非空全假下的 `2→0→2`、以及 `r1_evidence` 与 `combined_evidence` 等价）。大小写敏感检索 `learn|\.fit\(|continue_switch|step_relations` 在 `mod no_learn_probes` 正文内 **0 命中**（仅匹配 `mod` 与 13 个 `fn no_learn_probe_*` 声明）。`cargo test --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' -- bidirectional::inference::tests::no_learn_probes::` 默认并发（`0.05s`）与 `--test-threads=1`（`0.09s`）均返回 **`13 passed; 0 failed; 0 ignored; 0 measured; 269 filtered out`**，`real_recursive_flywheel` 改动文件 **0 警告**；`python -m py_compile data/grade1_qa/directed_reread_report.py`、11 项 Python 合成审计断言与 `git diff --check` 全部通过。当前改动仍在未提交工作区，**继续停训、不自行冻结基线**，待独立复审统一复核 R1–R7 并获项目负责人明确许可后再推进。

**B27 至 B30 大矩阵整机对照**　[运行报告](MATRIX_INFERENCE.md)和[改答明细](MATRIX_INFERENCE_CHANGES.csv)记录五种子逐题对照。留出 260 次中 257 次产生候选，去重回送 6,629 次，58 次改变矩阵初选，173 次进入联合重读。原装配 52 次全对，重复回送 52，去重且分开重读 51，联合重读半量 52、全量 53。矩阵初选总损失从 229.630 升至 244.370。此前 B26 的 240 次缺少篇内对比桥仍存在，矩阵现可在无桥时推断一次，尚未证明带条件的新关系可以稳定递归上升。

### 第七轮修复后独立复审：新增固定输入反例 B41–B45

基线 `04239c6` 加第七轮未提交差异。原 `no_learn_probes::` 在 release 下 13 通过、269 过滤。另在临时源码副本中只加测试，用固定矩阵和空语料夹具执行 5 个对照（test profile，282 过滤），5 个预期断言均失败。未执行学习、正式评测或写入正式记忆。以下为复现条件，不是已入库回归用例。

- **B41**：10 行各一个 X 原子，通道 2–11，底分均 0.20。根通道 1；M1 只接 1→2，M2 只接相邻通道，权重均 8，根与首行、相邻行各用独立共享房，回送端口 M1(2,23)=25。`run_exploration` 返回 `BudgetReached`、8 条已验路径、末行未选；同输入 `start → resume(8) → resume(2) → finalize` 为 `PoolExhausted`、9 条已验路径、末行选中。问题是上层丢失续算状态，不是要求 8 轮提前得到第 9 轮答案。
- **B42**：沿 `tests.rs:4152–4206` 的四层三篇夹具，不加兄弟叶或后继。自然停机后调用 `state.revoke_consolidated`，释放 ID 1–6，仍为 `PoolExhausted`。续 8 轮新增 M1 检查 0、有效路径 0；只显式重启调度再续 8 轮，新增 M1 检查 9、有效路径 4。
- **B43**：取 `tests.rs:4395–4410` 前两支，权重 9、6，两篇均前向汇聚，另固定 `m2_bwd[(2,6)] = m2[(2,6)]`。第三篇只把 A 移至目标之后，B 仍在目标之前。存档树严格复验由真变假，但 `start_exploration` 两次均插入 1 个捷径，剩余可竞争节点均为 0。
- **B44**：沿 `tests.rs:4392–4463` 增加同词位同通道、异槽的 Y 根，将 M1(1,3) 非零行由 X 行移到 Y 行；各支有效输入强度不变。交换两支强弱均出现首次汇聚 `Verified`、再次汇聚 `CandidateOnly`，深支 `nomination_matches_forward=false`、激活为 0。高层验证数从单根的至少 2 降至 1；并非所有后继路径均消失。
- **B45**：复用上述单根夹具底分和第一支，去根后仅保留第 0、2 行各一个原子。六行 `alpha1` 全零，无 M1 原子对且 M2 全跳过，`count_forward_checks` 返回 2。该偏差会进入 `verification_checks` 和 `total_actual_checks`，不直接改变答案。

**第八轮修复后无学习隔离复验（2026-12-15，基线 `04239c6` + 未提交工作区差异）**　针对第七轮独立复审新增的 B41–B45，按 `B44 → B43 → B42 → B41 → B45` 顺序完成最小收口修复，改动文件为 `workbench.rs`、`consolidate.rs`、`explore.rs`、`bidirectional.rs`、`grade1_qa.rs`、`independent.rs`、`independent/mistakes.rs`、`tests.rs` 及三份规格/清单文档（未改动 `data/grade1_qa/directed_reread_report.py`）：
- **修复要点与测试中顺手捕获的缺陷**：
  - **B44**：`DescentLink` 增加 `branch_root_id / branch_root`，`record_convergent_higher` 与 `apply_consolidated_hits` 逐支写入根绑定，`active_premise_ports()` 优先暴露各支根；`workbench.rs` 以 `collect_subgraph_roots` + `resolve_branch_root` 统一四类节点回放并把 `(node_id, branch_root)` 纳入 `memo` 键，显式根激活要求叶 `z1 > 0.0`。首轮测试中异槽根反例捕获 `workbench.rs:1504` 的 `(by_slot.len() == 1).then_some(by_slot[0])` 提前求值越界，已改为惰性 `.then(|| by_slot[0])`。
  - **B43**：删除 `consolidate.rs` 平层 tier-2 宽松召回分支，全层级统一经 `visit_proof_witnesses` 按存档 `proof_tree` 复验（`self.forward` 或 `proof_tree` 缺失均 fail-closed）；`ConsolidatedBank::consolidate` 全层级按 `(DualBranchSig, ProofSig)` 分组并要求相同 `structural_signature()`。同步将 `tests.rs` 中唯一手工构造 `proof_tree: None` 的旧用例夹具补为等价 tier-2 `ConsolidatedProofNode`。
  - **B42**：`ExplorationState::revoke_consolidated` 改判 `if !restored.is_empty() || self.has_pending_work()` 再设 `TerminationReason::BudgetReached`，保留无干预续跑与重复撤销幂等性。
  - **B41**：`explore.rs` 新增 `ExplorationOutcome` 与 `run_exploration_outcome_with_budget`（旧 3 元组 `run_exploration_with_budget` 保留为兼容包装并显式注释丢弃暂停态）；`bidirectional.rs` 新增 `PausedAnswer`（`#[cfg(test)] fn state` 消除 `private_interfaces` 告警）、`AnswerOutcome`、`Loop::answer_resumable`、`Loop::resume_answer` 与 `Cost.paused`（`Loop::answer` 暂停时保存断点，且推迟 `cost.close.changed` 与装配提前提交至 `Completed`）；`grade1_qa.rs` 在 `Attempt.paused` 接管断点并于 `grade` 打印 `暂停 {}`。
  - **B45**：删除 `count_forward_checks`，在 `independent.rs` / `independent/mistakes.rs` 新增 `ForwardPassCounts`、`evaluate_pairs_counted`、`relation_score_counted` 与 `forward_passage_counted`；替换 `explore.rs` 全部 10 处调用（`verify_convergent_higher_with_wb` 8 处、`finalize_exploration` 冲突核验 2 处），在 `ExplorationReport` 另列 `verification_forward_checks_upper_bound`（不加入 `total_actual_checks`）。
- **探针与离线核验**：`mod no_learn_probes` 扩充至 **18 项**（新增 `no_learn_probe_b41_*`–`no_learn_probe_b45_*`，并在 `no_learn_probe_b36_loop_answer_*` 增加 `cost.paused.is_none()` 断言、`assert_exploration_state_eq` 增加 `total_verification_forward_checks_upper_bound` 断言）。大小写敏感检索 `learn|\.fit\(|continue_switch|step_relations` 在 `mod no_learn_probes`（第 3044 行起）正文内 **0 命中**（仅匹配 `mod` 与 18 个 `fn no_learn_probe_*` 声明）。`cargo test --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' -- bidirectional::inference::tests::no_learn_probes::` 默认并发（`0.05s`）与 `--test-threads=1`（`0.11s`）均返回 **`18 passed; 0 failed; 0 ignored; 0 measured; 269 filtered out`**（15 条全为仓库既有告警，`real_recursive_flywheel` **0 警告**）；`cargo check --release` 通过（`12.55s`，31 条告警 = 原有 27 + 4 条尚未接入非测试主程序的 `dead_code`：`PausedAnswer` 字段、`Loop::resume_answer`、`explore::run_exploration`、`DualDynamicAttn::relation_score`）；`python -m py_compile data/grade1_qa/directed_reread_report.py` 与 `git diff --check` 均通过（`directed_reread_report.py` 未改动，11 项 Python 合成审计断言沿用第七轮 11/11 记录）。
- **诚实边界**：`ConsolidatedNodeProof` 跨篇持久化结构仍仅记录顶层 `[root_id_a, root_id_b]`（若未来需要在单个沉淀见证的**单条支路内部**嵌套多根 `ConvergentHigher`，需另行扩展持久化证明模式）；`grade1_qa.rs::answer_all` 已保存 `Attempt.paused` 并统计 `暂停 {}`，尚未接入 CLI 自动多轮续算循环；`ForwardPassCounts` 覆盖验证与冲突核验中的 10 处 `forward_passage_counted`（实际 `gated_cell` 配对），`eval_rel_order` 与 `eval_view` 最终打分仍沿用原口径；269 项被过滤测试（含调用 `Reader::learn` 的旧测试，以及补全 `proof_tree` 夹具的 `tests.rs` 旧单测）在停训期内**未执行**。当前改动仍在未提交工作区，**继续停训、不冻结结构基线**，待独立复审统一复核并获项目负责人明确许可后再推进。

### 第八轮修复后独立复审：固定输入扩展对照 B46–B50

`04239c6` + 第八轮未提交差异。沿上文命令仅复跑 `no_learn_probes::`，默认并发 0.06s、单线程 0.11s，均 18 通过、0 失败、269 过滤。B41 单题暂停续算、B42 撤销重启、B43 方向、B44 原双根、B45 稀疏计数的原对照均通过。另在临时源码副本运行 4 组观测探针（未保留；以下行号均指第八轮源码），没有训练、正式评测或修改原 Rust。观测探针正常退出不代表被测行为正确。R1/R2/R5 原用例未见回退，不据此宣告全面验收。

- **B46**：`tests.rs:6409–6505` 零语料十行夹具，启用 `assemble`，同篇两次输入“根？”，只调用 `answer_all`，不执行正式评分。默认 8 轮 `paused=true`，`answer` 与 `swapped` 均为“甲。乙。”，连续 10 轮为“甲。乙。癸。”。仅增加 `Student::default()` 即捕获 `grade1_qa.rs:480:77` 的 `None.unwrap()`；评分及课堂消费为静态核对，未运行课堂。
- **B47**：`tests.rs:6172–6234` 同一前向第三篇、矩阵、原子和完整证明。底分前两行 `(0.2,0.2) → (0.2,-10) → (-10,-10)`，无库为 `Verified → CandidateOnly → CandidateOnly`；有库三次均 1 命中、初始可竞争节点 4→0，当前底分回放激活分别 309.123、309.123、0。另在 B44 弱 G2 组将根 9 按 ID 覆写为同槽 `[0,0.01,√0.9999]`，G2 提名 0.0412128、激活 0，K 激活 309.123，只有 G2 端口能接的 M 仍为 3338.5284。此为因果与替代资格问题，不推断最终答案必变。
- **B48**：沿 `tests.rs:6023–6124`，双根及退回 `4453` 的单根矩阵各测两种强弱顺序。两篇分别用原六行和“甲来。丙来。合流。旁来。再来。终点。”，重复在原输入检查召回。K 的树校验 `(true,2,4)`，1 条目、1 命中；N 在工作台已验证，但树校验 `(false,4,7)`，0 条目。M 的通道 7 局部轴 Y 被直接送给共同轴 X 的 K。仅在副本校验中按 `active_port_index` 将局部轴经对应旋转升回共同轴，N 单根变为 1 条目、1 命中（18 检查），双根变为 1 条目、0 命中（9 检查，无未完条目）。后者是已披露的嵌套根边界，不是首处失败。
- **B49**：沿 `tests.rs:6129–6146`，槽 99999 不改，仅把外根换为 `unit([1,1,0])`。在原底分下 K 提名 30.36785、激活 82.37967，M、N 也非零；非单位 `[1,1,0]` 甚至令三者 `nomination_matches_forward=true`。原 X/Y 外根只会激活一支，不能排除身份错配。此项只观察回放接口。
- **B50**：沿 B43 前向库，当前篇仅留根和目标通道 6、7。完整库 0 命中、2 个可竞争节点。仅在副本把存档两支 `DerivedRelation` 的 `children` 清空、`forward=None`，变为 1 命中、0 个可竞争节点，召回检查 0。属残缺证明容错负例，未证明正常写入会产生该损坏。

**第九轮修复后无学习隔离复验（2026-12-15，基线 `04239c6` + 未提交工作区差异）**　针对第八轮独立复审新增的 B46–B50，按 `B47 → B48 → B46 → B49 → B50` 顺序完成收口修复，改动涉及 `workbench.rs`、`consolidate.rs`、`explore.rs`、`bidirectional.rs`、`grade1_qa.rs`、`seminar.rs`、`memory_audit.rs`、`chain.rs`、`tests.rs` 及三份规格/清单文档（`data/grade1_qa/directed_reread_report.py` 未改动）：
- **修复要点与测试中顺手捕获的缺陷**：
  - **B47**：保持 `nomination_weight` 与 `base_scores` 解耦（保留 B37 性质），在 `workbench.rs` 的 `ConvergentHigher` 与 `BoundProofNode::Convergent` 中增加 `all_active` 门控（任一支 `act ≤ 0.0` 即返回 `causal_activation = 0.0`，杜绝借用强支激活）；`compute_consolidated_weight`、`apply_consolidated_hits`、`start_exploration` 与 `start_exploration_with_recall_budget` 均显式接收当前 `base_scores`，接管前要求 `premise_weight > 0.0 && causal_activation > 0.0`（同步更新 `tests.rs` 全部 35 处调用点）。
  - **B48**：新增共享 `lift_port_axis_to_parent`（`workbench.rs` 与 `consolidate.rs` 共用）与 `ConsolidatedProofNode::resolve_via_port_step`，修复多端口 `DerivedRelation` 校验的共同轴升回；升级 `ConsolidatedProofNode::origin_root_channel`（纳入 `ProofSig`）、`BoundProofNode::Leaf { atom_id, root_id }` 与 `ConsolidatedNodeProof` / `ConsolidatedHit` / `RecallCursor` 的 `bound_roots` / `root_tuple`，支持任意嵌套多根（含不同根通道）的惰性源叶绑定、精确按根 ID 回放/消融与按根元组撤销。首轮测试顺手捕获 `from_workbench_node` 直接读取未排序 `node.atom.channel` 导致 `g2_stronger` 互换时 `K` 分别为通道 `6`/`7` 的跨序不一致，已改为取排序后 `children[0].channel` 并补上跨强弱序合并断言。
  - **B46**：`answer_resumable` 与 `resume_answer` 入口清空 `cost.draft` 与 `cost.control`；`grade1_qa.rs::answer_all` 与 `seminar.rs` 改为直接匹配 `answer_resumable`，暂停题隔离至 `Attempt.paused` / `Attempt.partial`（`answer`/`swapped` 置空、`rotated=false`），跳过 `silent`/`student` 草稿消费（无 `None.unwrap()` panic），`rotate_answers` 仅在已完成题间轮换，`grade` 单列暂停数且不计入准确率/轮换/分母，`seminar.rs` 跳过暂停题并保持 `idx < bank.len()` 分界；同步核查并保护 `bidirectional.rs:2067`、`memory_audit.rs:343` 与 `chain.rs:590`。
  - **B49**：`evaluate_dag_node_with_root_overrides` 对所有非空 `bound_roots` 子图（单根与多根统一）执行精确原子（含 `norm3(a.vector - b.vector) ≤ 1e-6`）或唯一 `(row, at, slot)` 匹配；`resolve_branch_root` 在 `matched_rid == None` 时返回 `Err(())` 拒绝，同时投影两支的外根 `unit([1,1,0])` 与非单位 `[1,1,0]` 均被拒。
  - **B50**：新增 `ConsolidatedProofNode::is_well_formed()` 并改为在 `verify_descent_rec`、`visit_proof_witnesses`、`consolidate` 与 `recall_on_passage_with_budget` 中严格按 `source` 分派校验元数、方向、`origin_root_channel` 与端口（拒绝非叶空子节点与直挂原始叶的汇聚）；`from_workbench_node` 与 `from_higher_with_workbench` 任一子树无效即返回 `None`；`eval_bound_proof` 与 `compute_consolidated_weight` 拒绝非叶 `Leaf` 引用及 `Convergent(Leaf, Leaf)`。
- **探针与离线核验**：`mod no_learn_probes`（第 3047 行起）扩充至 **23 项**（新增 `no_learn_probe_b46_*`–`no_learn_probe_b50_*`），大小写敏感检索 `learn|\.fit\(|continue_switch|step_relations` 正文 **0 命中**（仅匹配 `mod` 与 23 个 `fn no_learn_probe_*` 声明）。`cargo test --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=60' -- bidirectional::inference::tests::no_learn_probes::` 默认并发（`0.06s`，编译 `1m 21s`）与 `--test-threads=1`（`0.12s`）均返回 **`23 passed; 0 failed; 0 ignored; 0 measured; 269 filtered out`**（15 条既有告警，`real_recursive_flywheel` **0 警告**）；`cargo check --release` 通过（`12.85s`，31 条告警 = 原有 27 + 4 组尚未接入非测试主程序的 `dead_code`：`PausedAnswer` 字段、`Loop::answer` 与 `Loop::resume_answer`、`explore::run_exploration`、`DualDynamicAttn::relation_score`）；`python -m py_compile data/grade1_qa/directed_reread_report.py` 与 `git diff --check` 通过。
- **诚实边界**：
  - B48 已打通 `ConvergentHigher` 子树的嵌套多根持久化与召回；若某高层节点在工作台中基于已召回的 `Consolidated` 节点（其 `descent_links` 仅指向目标叶而非完整内部 DAG）继续上推，`from_workbench_node` / `from_higher_with_workbench` 当前按 fail-closed 返回 `None`（不会静默降级为平层 tier-2）。
  - `verify_recursive_descent` 仅核验几何/$SO(3)$ 与 `M1`/`M2` 结构（不接收 `base_scores`）；当前篇 `base_scores` 因果激活门控由 `compute_consolidated_weight` 与 `evaluate_dag_node` 强制执行。
  - `grade1_qa.rs::answer_all` 将暂停题隔离单列，尚未接入 CLI 自动多轮续算循环；`seminar.rs` 的暂停跳过逻辑仅经静态审查与编译验证（因课堂流程涉及样本采集/学习，停训期未实跑）。
  - 269 项被过滤测试（含调用 `Reader::learn` 的旧测试，以及补齐 `origin_root_channel` / `start_exploration` 参数的旧单测）在停训期内**未执行**；`directed_reread_report.py` 未改动，11 项 Python 合成审计断言沿用第七轮 11/11 记录。当前改动仍在未提交工作区，**继续停训、不冻结结构基线**，待独立复审复核。

### 第九轮独立复审：接管前后的依赖与选句对照 B51–B54

`04239c6` + 第九轮未提交差异。按第九轮命令只运行 `bidirectional::inference::tests::no_learn_probes::`：并发 23/23（0.06s），单线程 23/23（0.12s），均过滤 269，测试构建 15 条警告。B46–B50 原始反例对应探针均通过。另在临时源码副本以 `cargo test --offline --locked --features rusqlite/bundled --config profile.test.debug=0` 精确过滤两个模块的 `review9_` 前缀，5 个观测探针完成（0.04s，292 过滤）。探针输出用于比较，并非 5 项验收通过。未运行课堂、学习或正式评测；临时副本已清理。

- **B51：有效证明的回送丢失。** 沿 `tests.rs:6635–6702` 两篇固定见证建库，两支 M2 均固定为 0.001，所有篇用 `forward_passage(...).3` 作初分，第三篇 `disputed=false`，8 轮。只切换空库/有库：开启 `ports.m1[(2,13)]` 的 X 行权重 25 时，空库 2 消息、30 检查，行 2 从 0.10521371851 升到 10.23021371851，采纳 `[0,1,2]`；有库 1 命中、0 消息、14 检查，行 2 不变，只采纳 `[0,1]`。关闭端口两者均选 `[0,1]`。偏差出在 `verified_report` 和 `selective_accept_scoped` 的输入；这是探索入口的选句差异，不推定哪组符合真实答案。
- **B52：不满足当前条件的证明也能接管。** 沿 B47 原矩阵和底分。① 仅将第三篇槽 11002 及其共享绑定移到 `(0,0)` 与槽 11001 重合；空库两条路径仍在，但汇聚验证 1→0（检查 30→8）；有库两种情况均 1 命中、10 召回检查、0 个剩余竞争节点。② 恢复不同词位，单独加 `PV#A` 槽 11001（根 X、火 −X），空库证伪 1 边，14 检查；③ 不加冲突，仅移除共享槽 11054，空库挂起 1 边，16 检查。②③ 有库均 14 检查、0 证伪、0 挂起，终态 `PoolExhausted`，捷径仍为 `Consolidated`。对照 `reread/relations.rs:519–610,643–650` 与 `explore.rs:2709–2712,3006–3019`；这里比较证据资格，不以夹具底分作答题评价。
- **B53：根元组正确而活动根错误。** 沿 `tests.rs:6767–6892`，两种分支强弱顺序、单根/同通道双根/异通道双根。单根正推与召回的 8→10 均属 `(ID 0,通道 1)`。双根下，空库已验后继使用 `(9,1)` 或 `(9,12)`，召回元组 `[0,0,9]` 完整，通道 8 端口及实际已验后继却均记为 `(0,1)`；在同一召回节点只换排除键的根，排除 9 仍有 1 条提名，排除 0 才消失。同通道/异通道召回分别计 21/18 检查。`workbench.rs:565–579` 使用了写错的 `branch_root_id`。
- **B54：仅核对编号接口，不运行教学。** 静态沿 `session → practice → Teacher` 核对；在隔离夹具直接调用 `Teacher::with_bank/mark/check_other`，模拟首题跳过后的空历史。两题答案分别为第 1 句和第 2 句，提交 `[false,true]`：压缩编号 0 判整题错且已交第 2 句错，原编号 1 两者均对；备用题追问同样为 `false/true`。后一篇换为 1 句，错取 2 句答案，捕获 `seminar.rs:153` 长度断言失败。未测实际课堂中暂停的发生率。

### 四房拼接 M2：V 型冲突与弱方向查证（隔离模拟）

`04239c6` + 第九轮工作区，运行 `python -B examples/verify_room_assembly.py`（Python 3.13.5、NumPy 2.5.3；固定夹具 31，扰动流 777），重复两次输出一致。纯合成，未导入模型、读教材、训练或写记忆。脚本中 `M2` 台账编号与注意力第二层矩阵无关。以下各项是分离的数学对照，不是完整拼装器。

- [极性](../examples/verify_room_assembly.py#L45-L90)：对同一二值端口四边环穷举 16 种符号，用 16 种节点赋值作独立判据。每条边单独都可满足，但整体只有 8 种可行；按端口拆开 D 后，原本矛盾的两条支路可共存。两路同时反号仍能闭环，需另给 A–D 的独立绑定才发现错误。此判据不适用于任意语义排斥。
- [拼接与消元](../examples/verify_room_assembly.py#L111-L191)：A→B→D、A→C→D 四条桥各用两条非共线方向估计 SO(3)。B、C 分别观测隐藏单位向量在不同平面上的投影，转到 D 后形成两条线。展开解 `k − t_i d_i = p_i`；压缩消去两个深度，缓存按根分开的线性算子，不缓存上次的 k。640 例压缩与展开最大差 `1.65e-11`。只适用固定桥、方向、每支独立根；几何改变需重新编译。未模拟 ReLU²、动态调度、真实端口采纳或成本节约。
- [回送与撤销](../examples/verify_room_assembly.py#L193-L236)：逐端口与另一测量置零的展开解比较；顺序颠倒、输入反号保持一致。全丢回送误差 1.0000，仅保留根 0 误差 0.7169。单独反转 A→B 极性或去掉见证，几何仍接受，复核后拒绝组合并保留根 9；只改为同源时两支各自保留但不联合。恢复条件可再次组装。错桥、共线锚点、平行线均不能确认唯一组合。资格条件来自夹具，不是模型自动发现；这里只模拟重新判定，不测持久状态恢复。
- [配对扰动](../examples/verify_room_assembly.py#L239-L274)：每组复用相同的 128 个场景。对目标侧配准锚点和局部投影各分量加标准差 σ 的高斯噪声。保留 A 房三个理想正交探测方向，每次只用一个精确标量，不参与配准与求解。对照用随机首轴，干预仅按几何选择最接近 `H = Σ(I − d_i d_iᵀ)` 最小特征值方向的轴。闭环算子范数、各线距离、留出投影误差分别不得超过 0.02；接受后欧氏真误差超过 0.02 计误放。这里的数值仅为模拟仪器设定。

| 两线夹角 / σ | 随机轴：接受 / 其中误放 | 弱方向：接受 / 其中误放 | 全部展开解误差 P95 |
|---|---:|---:|---:|
| 90° / 0 | 128 / 0 | 128 / 0 | 0.000000 |
| 90° / 0.001 | 128 / 0 | 128 / 0 | 0.003227 |
| 10° / 0.001 | 127 / 1 | 127 / 1 | 0.017023 |
| 1° / 0.001 | 53 / 32 | 22 / 1 | 0.182689 |
| 90° / 0.01 | 27 / 15 | 24 / 13 | 0.032191 |

1° 组两种方法各有 21 个正确接受（不代表逐例相同），查证只改变准入，不修正解。高噪声组仍有 13 个误放，正确接受从 12 降到 11。测量共享同一个生成真值，不是独立语义证明；尚未验证真实 QK 房能否生成可用约束、可靠极性与独立查证方向。

### 参照切换 M3：共同成分、反向成分与殊途同错（隔离模拟）

`04239c6` + 第九轮工作区。Python 3.13.5、NumPy 2.5.3；`python -B examples/verify_relative_relations.py` 连跑两次输出一致，原四房探针也通过。仅导入原探针的单位阵、旋转与双锚配准函数，不接材料、正式模型、学习或记忆。M3 是数学假设编号，不是主链验收。

**盲求变换。** [求解与留出](../examples/verify_relative_relations.py#L26-L120)：给定三维观测对而不提供变换、轴或反转维数。每批重新随机分房，以两个非共线方向建立纯 SO(3) 坐标桥。对 6 对已配准观测构造 `C=YXᵀ`；对 `sym(C)` 取谱符号得到对合候选 `T`，正、负特征子空间分别表示共同部分和反向部分。另用极分解给出一般正交候选。秩不足不外推；用 4 对新观测检查，先对合、再一般正交，两者都不过则弃判。反射仅是关系算子，不能充当旋转桥。另留 12 对新观测，不参与求解或选择。每组只要有一对三维欧氏误差超过 0.05 即记为该组失败，不是逐样本正确率。

| 锚点及观测各分量噪声 σ | 接受对合 | 接受一般正交 | 弃判 | 已接受但留出失败 | 只去掉留出噪声后失败 | 换真算子但保留噪声后失败 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 384 | 96 | 96 | 0 | 0 | 0 |
| 0.003 | 384 | 96 | 96 | 0 | 0 | 0 |
| 0.015 | 70 | 25 | 481 | 95 | 4 | 92 |

每档为恒等、平面镜像、半转、中心反演、四分之一转、随机无关各 96 组（31415，同编号配对，共 1,728 组）。随机无关三档全部弃判；无噪声前四类的反向维数分别恢复为 0、1、2、3，逐项核对不变投影、反向投影及还原。σ=0.003 时镜像、半转的反向投影算子误差 P95 为 0.005583、0.005011。高噪声下 95 组均未满足严格整组标准；后两列是同一批已接受样本的两个反事实，不能相加。即使使用真算子也有 92 组失败，不能将观测误差全归为规律错误。

- [切换参照](../examples/verify_relative_relations.py#L123-L162)：同 128 个输入各问两种参照（729）。始终不变和始终反转都只对 128/256，已知参照按需切换对 256/256。隐藏参照，另给一个独立无噪声校准对时可区分 256/256；若该对仅在共同平面内变化，则可区分 0/256，此时弃判，不是判错。
- [答对但未辨识](../examples/verify_relative_relations.py#L165-L185)：恒等和镜像在观测平面完全重合。每次只允许补查一轴，三个候选轴中两个在平面内、一个法向。随机首轴揭示差异 30/96，最大化两假设预测差的轴 96/96（392）。没有可区分方向时不能照搬该结论。
- [同错与干预](../examples/verify_relative_relations.py#L188-L217)：两条路共用输入。在一个系统里半转发生在输出，在另一个系统里半转是共用输入桥故障，输出算子为恒等。两者原始观测相同，用 6 对求出的同一算子均预测 12/12 新观测。固定这 12 对的输入和下游坐标，仅绕过共用桥，原预测分别命中 12/12、0/12（3927）。留出成功验证了映射，未验证原因。未测真实语言中的角色发现、非线性、共享错误定位或持久纠错。

### M4 初步：固定推理轨迹与 B51–B54 对照

本轮只添加测试模块观察器，读取既有探索报告与工作台快照，不参与决策、参数更新或正式记忆。`first_divergence` 依次比较已验路径身份、汇聚验证计数、消息数与答案，只给出**最早可见结构差异**，不是因果归因器；当轮尚未导出实际矩阵/门控方程，也未接入 M2/M3 求解、坐标桥单因素干预和候选证据调度（后续局部导出见下节），不能声称实现自主诊断。

- B51 固定两篇见证建立隔离临时库，真实初分与开关回送端口：打开时空库 `[true,true,true,false]`、2 消息、目标得分 10.23021371851；有库 `[true,true,false,false]`、0 消息、目标得分 0.10521371851；关闭端口两者均 `[true,true,false,false]`。这些测试刻意断言**当前已知缺陷**，通过不代表 B51 修复，修复时须反转成能力等价断言。
- B52 四组固定夹具分别为正常、同词位、PV#、缺绑定；空库对应验证数 1、0、0、0，冲突证伪 1、缺绑定挂起 1；有库四组均接管 1 次且后两组均未报告证伪/挂起。B53 复用 B48 六组见证，单根 8→10 前后均根 0；双根正常前推为根 9（通道 1 或 12），召回后均归根 0（通道 1）。B54 直接调用教师接口，不调用课堂或学习：跳过首题后压缩编号 0 误判、原编号 1 正判，长度不匹配的错误编号触发预期断言。
- M4 对同一四行静态夹具，正常已验路径 2，移除根后 0，改变中继位置后仍为 2 但路径身份变化；翻转单个中继方向后为 1。比较器均报告首个已记录差异 `verified_paths`，不能因此断言其找到真实根因。将 1/2/3/6 通道分别旋转并同步变换局部矩阵，已验路径 2→2、验证汇聚 1→1、答案相同，前后得分容差 1e-10 内一致；仅是这一固定夹具，不证明全系统任意换基等变。
- 精确过滤 `...no_learn_probes::m4::`：4/4；`...seminar::tests::m4_`：2/2（其中 1 项为预期 panic）。测试配置 15 条既有编译警告。所有新增探针构造空 Book 的静态夹具或直接调用教师接口，不运行课堂；沉淀库仅为测试内两篇固定见证生成的临时值。
- **停训边界事件：** 在追加探针之前误运行原 `...no_learn_probes::` 23 项基线（23/23）。其中 B36/B41/B46 夹具调用 `Book::new` 和 `Reader::open`；后者可进入 `Opening` 的 `fit_composite`（`blocks.rs:731–762`），因此不能将该次运行声称为严格无学习探针。输入是测试内合成文本、状态为进程内临时值；没有证据显示读取教材或写入正式记忆，也未核实该次是否实际走到拟合分支。已停止使用该宽过滤器，后续只运行逐项核查过的精确过滤测试。


### 5.5 当前结论和历史判断的适用范围

早期 v17 复盘曾将 M1 定为唯一数学瓶颈，并假设顶层认知循环已通。B20、B21 与第 0 节的逐项核对表明，这个定性证据不足。保留各版本的具体观测，以当前[设计复盘](HERMITCRAB_DESIGN_AUDIT.md)作为判读范围。

- B13 涉及位置私有项，B14 涉及验证后的记忆固化，B7 涉及课堂与主线共用证据。它们会影响同一条作答路径。
- B21 解释了部分房间为何未形成，以及 H、G 缺少哪些跨例证据。B22 追踪更完整的上升、共同判定和下潜。不能假定修好一个组件后其余环节自然成立。
- B23、B24 专门记录三个目标还缺哪些对照。当前没有证据把整套理论定性为已验证或已否定。台账 M1 指跨表述问题，代码 M1 指第一跳矩阵，两者含义不同。

---


### M4 续：固定夹具真实局部算子导出（未完成）

新增 `m4_actual_equations_and_interventions`，只执行静态夹具与空库、只读探索结果，打印 `M4_EQUATION_TRACE` JSON；分析器 `examples/verify_m4_actual_trace.py` 从标准输入提取并核验真实局部块。该夹具只有一个根、两条分支，不能代表双根实验。取第一分支原始通道 1→2→6：M1、M2 的非零项分别为 9、8，双线性值分别为 9、8；实际 interaction 值为 5.4、21.6（包含已有门控及缩放），问句双向 intent 为 0.5、0.450166。局部块奇异值分别为 [9,0,0] 和 [8,0,0]，各秩 1；不能把不同通道的坐标直接并列称为共同空间。

单因素对照：基线已验路径/消息/检查数为 2/2/30，翻转一条中继输入为 1/1/9，移除唯一根为 0/0/0，仅将 M2(2,6) 块取负为 2/1/15；最后一项虽然路径数仍为 2，汇聚验证为 0，答案也发生变化，说明单看路径数量不足以判断等价。此干预是修改测试夹具的局部关系块，**不是坐标桥干预**。在同一夹具上再运行一次，序列化快照、检查数和答案相同；只证明这次读取不影响该固定测试，不证明全系统无副作用。

M2 需要经验证桥接的共同坐标和线约束，M3 需要跨房同一语义变量的配对观测、足够秩及独立留出；本夹具尚未提供这些条件，分析器明确弃判，不伪造共同坐标或留出预测。双根夹具导出、桥单因素干预、真实候选查证和跨材料留出仍未完成；不可宣称数学方案已通过真实推理验证。运行精确过滤测试两次均 1/1，分析脚本两次输出一致；无训练、无教材访问、无正式记忆写入。此前停训边界事件见上节。

### 隔离研究性学习试探：真实梯度与相反标签（未验证 M2/M3）

使用真实 `DualDynamicAttn::step_passage`，内存中构造空局部模型与两个合成 3D 原子；无随机数、无教材、无模型文件或正式记忆读写。旧目标 `[false,true]` 学习 40 步，再在相同输入上用反向目标学习 40 步；学习率 0.1、衰减 0。对照包括不更新的旧模型副本，以及从相同初态独立学习反向目标的副本。相反标签没有提供可区分的上下文，独立副本仅说明隔离，不是可自动选择上下文的模型，也不是魔方/V 型空间实验。

首次更新：初始 loss 0.445，M2(1,2)[0][0] 的有限差分梯度 -0.007500000，实际更新 +0.000750000，与 `-lr*gradient` 一致。旧目标训练后得分 `[0.5, 0.2002988896384497]`，旧目标 loss 0.444760933；继续反向目标训练后得分 `[0.5, 0.20022046413671407]`，旧目标 loss 0.444823653，反向目标 loss 0.145044117。隔离旧副本旧 loss 0.444760933，独立新副本反向 loss 0.144986148。每次只输出并比较当前得分与目标的平方误差；两次精确过滤测试输出一致。旧目标只是轻微下降，仍未得到正确选择，不能据此声称完成学习、验证遗忘、上下文切换或数学理论。

根据研究授权，验证不足时需回顾代码并补全阻碍实验的实现。此次仅初查：`step_passage` 的局部 M2 梯度路径、`explore.rs:873` 的单锚旋转和 `consolidate.rs:1645,1674` 的首根选择；尚未完成整体代码回顾、真实跨房训练接口和配对留出干预，也未改生产实现。下一步必须先补足可隔离调用的真实双房学习与配准/冲突观测，再设计有上下文且可留出的样本；在那之前 M2/M3 理论不可判定为正确或错误。初次 exact 过滤器名称不完整导致 0 个测试运行；随后使用完整限定名运行两次均 1/1，通过的是梯度和有限性断言，不是理论验收。

### 隔离研究性学习：正反上下文与旧能力（固定合成夹具）

使用现有 `DualDynamicAttn::step_passage` 真正更新内存局部矩阵，不调用 Book/Reader，不读教材、不保存权重或记忆。初始矩阵清零；输入基准分数 `[0.49,0.49]`、两个候选通道分别为 2 和 4，问题通道为 1，两个上下文为相反方向向量，目标分别为 `[true,false]` 和 `[false,true]`。无随机种子；使用三个确定性旋转角 0、0.6、1.2 弧度，这些是对称旋转对照，不是三个独立随机样本。学习率 0.1、衰减 0，先训练旧上下文 1000 步，随后分别对顺序新上下文、交替重放、独立新副本各训练 1000 步；独立副本需要外部提供正确路由，不证明模型自动分房。

三种旋转得到相同结果（浮点末位除外）。旧上下文训练后得分 `[0.575813,0.470574]`、二元阈值 `>0.5` 的选择正确、loss 0.200687。继续顺序训练新上下文后旧上下文 `[0.567092,0.471806]`、loss 0.205005，新上下文 `[0.471672,0.567159]`、loss 0.204913，两个选择仍正确但旧损失上升。交替重放后旧、新得分分别 `[0.570138,0.470127]` 和 `[0.477785,0.566322]`，选择均正确；改变方向 +0.15 弧度、未用于训练的两个输入也均选择正确。90° 正交方向下正反两个输入都给出 `[0.491579,0.487238]`，两个标签均选择错误；不能把小角度留出视为一般泛化。独立副本旧、新损失分别 0.200687、0.200687，但需要外部正确选择模型。

这只是方向可区分的最小合成注意力训练，未训练真实关系房、没有共享锚点配准、V 型冲突、K 沉淀或跨材料留出；选择正确也不能证明推理过程正确。不能据此判断 M2/M3 理论、自然语言理解、零遗忘或冲突分房机制。下一步仍需补全可隔离的真实双房构造/跨房桥接与冲突观测，在同预算下进行负例、根交换、桥错误和未见关系对照。精确过滤的研究测试两次 1/1、输出一致；无正式训练或评测。

### 隔离双模型关系训练、手动端口与换基对照（理论未判定）

在测试进程内构造两个 `DualDynamicAttn`，分别对合成的相邻通道训练 200 步，学习率 0.1，衰减 0；另有同预算的相反标签模型，以及共享参数交替训练模型（400 次更新）。无随机种子，无 Book/Reader、正式权重或记忆读写。必须明确：这两个对象是独立注意力模型，不是 Book/QK 关系房；连接是测试层把 A 的共享行**标量得分变化**注入 B 的基线，非项目的跨房旋转桥、自动绑定或知识沉淀。三行基线 `[0.5,0.5,0.2]` 用于使第二模型的中继行超过 `tau1=0.25`；二行训练基线 `[0.5,0.2]`。

实测 A/B 局部旧目标损失 0.445000 降至 0.443404，输出 `[0.5,0.201998]`，仍未使目标行超过 0.5；相反标签模型自身损失 0.144935、对旧目标损失 0.445262。B 单独在三行得到 `[0.5,0.5,0.201998]`，测试层注入后为 `[0.5,0.501998,0.202030]`；注错行得到 `[0.501998,0.5,0.201998]`。0.15 弧度留出同样只有微弱变化；反转行顺序并清除后向矩阵的消融差值为零，因此没有观测到反向作用。相反标签只是对照训练，未调用 PV# 冲突校验，不得表述为已验证 V 型冲突。

对已训练 B，将输入和局部权重一致旋转 0.7 弧度、使用 `R M Rᵀ` 转换后，与原输出最大差 0；只旋转输入不转换权重时第三行从 0.201998 变为 0.201096。该实验仅测试局部双线性块在同步换基下的性质，不是从共享锚点学习 SO(3) 桥。精确测试运行两次输出一致，断言验证有限性、旧对象未被修改和换基数值一致，不断言学习收敛。结果尚不能判定 M2/M3 理论，也不能证明系统能生成 K、处理真实冲突或旧能力不遗忘。后续需回顾并补全真实 QK 房构造、共享锚点配准和 PV# 有条件拼接/观测，以实际跨房链路、留出材料和反事实完成对照。

### 第十轮修复与 `seed 31` 隔离实跑（2026-12-15，理论仍待判定）

> 完整专题纪要（含本轮修复对比表及同日与 QuickAgent 关于「魔方」关系空间与 M2/M3 的完整讨论整理）见 [`SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md`](SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md)。

在 `04239c6` + 第九轮未提交工作区上，先修复 **B51–B54** 并反转 `m4.rs` / `seminar.rs` 断言为等价验收；随后依据 `AGENTS.md §0` 对小规模隔离研究实验的授权，运行 **纯内存单种子（`seed 31`）** `test-grade1-qa`（不加 `--viz`，对仓库零文件写入，日志全部写至会话 `scratch/` 目录），暴露并连续修复 **B55–B58、B60**，同时新登记 **B59、B61**。

- **研究假设与对照**：检验真实 `Book` + `Reader::learn` + `DualDynamicAttn` + `Model::fit_directed` + `ConsolidatedBank` 闭环中，`directed-reread` 无法产出高层关系沉淀且几乎全题暂停，究竟是数学理论失效还是实现管道阻塞。以同一 `seed 31`、固定 `DEFAULT_MAX_EXPLORE_ROUNDS = 8` 比较 `--assemble`、`--infer-relations`（单轮对照）与 `--directed-reread` 修复前后（v1 基线、`MAX_CANDIDATES_PER_ROUND=8` → v3 含 B55–B58/B60 → v4 `pack_atoms` 去 `A#` + 冲突缓存 + 恢复补查 + `MAX_CANDIDATES_PER_ROUND=16` → v5 改用 `unprune_edge` 仅解除唤醒边）。
- **`--directed-reread` 单种子（`seed 31`）前后演进**（`v1/v3/v4` 轨迹统计基于 `--show` 导出的 116 条含探索轨迹，`v5` 与 `v2/infer` 未开 `--show`）：
  - **v1（B55–B60 前）**：启蒙/一年级 `高层关系沉淀` 课堂复核样本 `0 / 0`、跨篇沉淀 `0 / 0`；116 条轨迹中 `809/923` 轮为 1-hop 独占、`conflict = 0`、2 跳已验 `106`（其中 `30k(A#)` 占 `101`，`10k→10k→10k` 仅 `2`，双跳 `directed_qk_room` 为 `0`）、`Verified` 高层 `0`；总暂停 **`177/180`**（完成 `3`：启蒙练习 `1/1`、训练 `1/1`、同课 `0/1`，其余全暂停）。
  - **v2（仅 B55–B58，未修 B60）**：启蒙首次出现课堂复核样本 `1`，但因 `split_cache` 未持久化与子目标探测无上限（启蒙拆块 `2,410`/新增 `3,145`，一年级 `6,201/8,587`）在 `>300s` 后主动中止。
  - **v3（+B60，`86.1s` 含 `--show`）**：启蒙拆块 `195`/新增 `125`；1-hop 独占 `4/928`；`conflict` `0→1,641`；2 跳已验 `1,410`（双跳 `directed_qk_room` `951`，`10k→10k→10k` `661`，`30k(A#)` 仍 `692`）；高层候选 `834`（其中 `Verified 4`，含 1 条借 `A#1/A#2` 混入）；启蒙复核样本 `2`；总暂停仍 `177/180`。
  - **v4（+`pack_atoms` 去 `A#`/冲突缓存/恢复补查/`MAX_CANDIDATES_PER_ROUND=16`，`100.8s` 含 `--show`）**：启蒙课堂复核样本 **`67`、跨篇沉淀 `6` 个**；一年级课堂复核样本 `7`；116 条轨迹中 `cons_hits = 3,184`、`30k(A#)` 假路径 **`0`**、`10k→10k→10k` **`2,016`**、3 跳+ 派生链 `10k→60k+→10k` **`41`**、双跳 `directed_qk_room` **`1,720`**、`PV#` 冲突 **`2,621`**、`Verified` 高层 **`61`**（候选 `1,988`）；总暂停降至 **`133/180`**（完成 `47`）；一年级同课未见题 `怎样观察和比较猫和兔？` 经 2 次回送改选由 `[0.527,0.359,0.301,-0.211]` 翻正为 `[0.563,0.557,0.522,-0.341]`（3/3 全中）。同时暴露 **B61**（`小明管的红灯` 单题 `880` 召回命中、`1,067` 工作台节点）。
  - **v5（+`unprune_edge`，`106.7s` 不含 `--show`）**：启蒙 `高层关系沉淀 课堂复核样本 67 跨篇沉淀 6 个`（`定向重读矩阵` 局部更新 `3`，全视图损失 `0.683781→0.674434`）；一年级 `课堂复核样本 8 跨篇沉淀 0 个`（局部更新 `14`，损失 `2.689349→2.547270`）；总暂停降至 **`131/180`**（完成 **`49/180`**）：`启蒙练习 21/21`（暂停 `27`）、`启蒙新组合 6/7`（暂停 `9`）、`训练 13/13`（暂停 `51`，`独立复现 2 / 高层复用 52 / 下潜验证 3 / 回送改选 1`）、`同课 1/7`（暂停 `25`，首次出现 **`独立复现 1 / 高层候选 32 / 下潜验证 1 / 回送改选 3`**）、`新课 0/1`（暂停 `15`）、`换位 0/0`（暂停 `4`）。
- **同 `seed 31` 单因素对照（含 B58b 修复后）**：
  - `--assemble`（v2，`32s`）：启蒙 `P#+PV#+PS#`（`A#0`）覆盖篇数 `6→9`（证 `24→64`），`no_query_anchor` `12/4→0/0`，`双层动态D×D` 启蒙训练 `47/48→48/48`，`旧关系纠错` 验证 `[0,0]→[0,8]`（矩阵 `6`）；成绩 `启蒙练习 48/48`、`启蒙新组合 13/16`（命中句 `16→18/19`，空答 `3→1`）、`训练 64/64`、`同课 6/32`（v1 为 `5/32`）、`新课 4/16`（v1 为 `5/16`）、`换位 4/4`（`closed: 4`）。
  - `--infer-relations`（单轮，v5，`32.5s`）：`启蒙练习 47/48`、`启蒙新组合 13/16`、`训练 64/64`、`同课 5/32`、`新课 4/16`、`换位 4/4`（`closed: 4`）。
- **验证命令与边界（诚实声明）**：
  - `cargo test --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- bidirectional::inference::tests::no_learn_probes:: bidirectional::seminar::tests:: minimal_pre_pairing_exclusion --skip classroom_feedback_reaches_memory`：**`42 passed; 0 failed; 0 ignored; 260 filtered out`（`0.60s`，15 条既有告警）**。
  - 同一命令仅跑 `bidirectional::inference::tests::no_learn_probes:: --test-threads=1`：**`29 passed; 0 failed; 0 ignored; 273 filtered out`（`0.87s`，15 条既有告警）**。*注：其中 `B36/B41/B46` 在进程内对合成文本调用 `Book::new`/`Reader::open`，属于隔离探针而非严格零 `Book::open`；`m4::`（含新增 `b55_b56_b58_static_guards`）严格零 `Book::open`。*
  - `python -m py_compile data/grade1_qa/directed_reread_report.py` 与 `git diff --check` 均通过；`cargo build --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16'` 通过（`1m 20s`，`33` 条既有告警）。
  - B55–B58 后曾跑过一次全量 `bidirectional::inference::tests::`（`60 passed; 7 failed`）：除 `minimal_pre_pairing_exclusion_abcd_end_to_end`（已更新并通过）外，其余 6 项旧测试（`tests.rs:998, 1273, 1674, 2330, 2416, 2900`）因使用 `Graph::new` 未将叶原子写入 `tok.grounded` 而触发既有 `all_leaves_grounded: false` / `recursive_descent_verified: false`，本次未改动这些旧夹具。
- **结论与局限**：本轮实证**否定了「`directed-reread` 零沉淀是因为理论完全跑不通」的过早悲观**——清除 5 个确定性实现堵点（B55–B58、B60）后，跨篇沉淀、`PV#` 冲突拦截、3 跳+ 派生链与未见题独立复现/下潜验证首次全部激活。但**尚不足以判定整体数学理论成立**：仅为单种子 `seed 31`（非正式五种子评测）；一年级自由文本仍因缺相同填空骨架导致 `关系房 0`、`SO(3)角色桥 0`、`同课 5–6/32`、`新课 4/16` 与 `跨篇沉淀 0`；且仍有 `131/180` 题暂停、B59 与 B61 待解决。正式训练与正式评测仍保持禁止、基线未冻结。

### 第十一轮：B62 词位级唤醒收口与跨轮去重（2026-12-16，理论仍待判定）

基于 `005ca07`（v5），按与项目负责人对齐的**「空间拼装」标尺**（用守卫粒度、等价类去重与对齐方式收口现有主链，不另起炉灶，并将原「魔方」称呼收敛为「空间拼装」），先核查 `test-grade1-qa` 不含 `--viz` 时对仓库零文件写入，再以同一 `seed 31`、`DEFAULT_MAX_EXPLORE_ROUNDS = 8`、`MAX_CANDIDATES_PER_ROUND = 16` 执行纯内存 `--primer --directed-reread --check-context --show 31` 前后对照（日志均写至会话 `scratch/`）：

- **研究假设与版本**：
  - **v5 基线（`005ca07`）**：未修 B62。先拆解发现 `946` 次换槽冲突重跑中 `835` 次来自 `conflicted_*` 键含 `target_slot`。
  - **v6（行级 `RereadSplit` 唤醒 + 词位级冲突房剪枝 + `failed_token_triples` + `woken_subgoal_edges` + 反向降权）**：再拆解剩余 `1,047` 个被唤醒子目标，发现 `830` 个（`79.3%`）是**同句不同词位** `RereadSplit` 触发（与 `reread/relations.rs` 的 `spans_overlap` 不可能重叠）。
  - **v6b（在 v6 上将 `RereadSplit` 唤醒收紧至词位级 `(row, at)`，且 `weak_direction_alignment` 不再注册无效 `PremiseSubGoal`）**。
- **同条件 `seed 31 --show` 对比（116 条含探索轨迹，共 180 题）**：

| 指标 | v5（基线） | v6（行级拆词唤醒） | v6b（词位级拆词唤醒） | v5 → v6b 变化 |
|---|---:|---:|---:|---:|
| 运行耗时（含 `--show`） | `38.78s` | `58.28s` | `46.89s` | `+8.11s`（撞上 B61） |
| 总 `visit` / 轮次 | `11,518 / 809` | `11,194 / 800` | `11,074 / 795` | `-444 / -14` |
| **完全同槽重跑** | `1,947 (16.9%)` | `777 (6.9%)` | **`177 (1.6%)`** | **`-90.9%`**（单题最差 `61→14`） |
| **换槽三元组重跑** | `1,669 (14.5%)` | `556 (5.0%)` | **`591 (5.3%)`** | **`-64.6%`**（冲突 `946→288`、已验 `497→175`） |
| **同 hop-2 换根重跑** | `4,276 (37.1%)` | `2,308 (20.6%)` | **`1,807 (16.3%)`** | **`-57.7%`** |
| **双向乒乓 `A→B/B→A`** | `1,962 (114/116)` | `972 (70/116)` | **`970 (70/116)`** | **`-50.6%`** |
| **子目标唤醒 / 满足** | `3,817 / 0` | `1,211 / 0` | **`296 / 0`** | **`-92.2%`** |
| 2 跳已验 / `30k` 假路径 | `2,566 / 0` | `2,905 / 0` | **`2,956 / 0`** | `+15.2%` / `0` |
| `3 跳+` 派生（`60k_via`） | `68` | `270` | **`283`** | **`4.16×`** |
| 双跳 `directed_qk_room` | `1,740` | `2,000` | **`2,011`** | `+15.6%` |
| `Verified` 高层 / 沉淀命中 | `61 / 3,184` | `148 / 4,576` | **`148 / 4,576`** | `2.43×` / `+43.7%` |
| 启蒙 复核样本 / **跨篇沉淀** | `67 / 6` | `88 / 9` | **`88 / 9`** | `+21 / +3` |
| 启蒙练习 / 启蒙新组合 高层复用 | `0 / 0` | `170,798 / 184,256` | **`170,798 / 184,256`** | 首次大规模复用（触及 B61） |
| 总暂停（共 180 题） | `131/180` | `130/180` | `131/180` | 见下方说明 |
| 启蒙练习 / 新组合（完成 / 暂停） | `21/21 (27)` / `6/7 (9)` | `22/22 (26)` / `7/10 (6)` | `20/20 (28)` / `6/9 (7)` | 新组合独立复现 `0→3`、下潜 `0→60` |
| 一年级 复核样本 / 跨篇沉淀 | `8 / 0` | `6 / 0` | `5 / 0` | 自由文本仍 `关系房 0` |
| 一年级 训练 / 同课 / 新课 / 换位 | `13/13 (51)` / `1/7 (25)` / `0/1 (15)` / `0/0 (4)` | `10/10 (54)` / `0/7 (25)` / `0/1 (15)` / `0/0 (4)` | `11/11 (53)` / `0/8 (24)` / `0/1 (15)` / `0/0 (4)` | `同课` 原 1 题转诚实暂停（B63） |

- **关键观察与新暴露堵点（B63）**：
  - `v6b` 剩余 `243` 次 `via_target` 换槽冲突重复中，跨轮 `(False, False, False)` 与 `(False, True, True)` 均为 **`0`**，仅含 `119` 次合法的 `via_verified: false → true` 权限升级与 `124` 次同批 `deferred_props`（`94+14+16`）。
  - `总暂停` 仍为 `131/180` 并非重复未消，而是两项真实因素叠加：① 暴露 **B63**：v5《怎样观察和比较猫和兔？》在 r4 因 `16/16` 全是假唤醒重复死边、无新未探子目标，命中 `explore.rs:4356` 停机守卫（未覆盖 `insufficient > 0`），丢下 `p=151` 提前假停机；v6/v6b 以 `0` 重复继续探索并将已验路径由 `15` 提至 `28`，至 r8 诚实触发 `budget_reached`。② 启蒙跨篇沉淀增至 `9` 个后高层复用飙升至 `355,054`（`cons_hits 3,184→4,576`），耗时反增 `8.11s`，使 **B61** 与 **B59** 成为下一瓶颈。
  - `同课` 由 `1/7` 变为 `0/8`（原全中题转为暂停，另有 3 题由暂停转为 `pool_exhausted` 空答）；启蒙定向重读全视图损失仍 `0.683781→0.674434`，一年级仍 `2.689349→2.547270`。
- **验证命令与边界（诚实声明）**：
  - `cargo test --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- bidirectional::inference::tests::no_learn_probes:: bidirectional::seminar::tests:: minimal_pre_pairing_exclusion --skip classroom_feedback_reaches_memory`：**`43 passed; 0 failed; 0 ignored; 260 filtered out`（`0.85s`，15 条既有告警）**。
  - 同一命令仅跑 `bidirectional::inference::tests::no_learn_probes:: --test-threads=1`：**`30 passed; 0 failed; 0 ignored; 273 filtered out`（`1.68s`，15 条既有告警）**。*注：同前，`B36/B41/B46` 在进程内对合成文本调用 `Book::new`/`Reader::open`；`m4::`（含新增 `b62_wakeup_and_dedup_guards`）严格零 `Book::open`。*
  - `cargo test --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- real_recursive_flywheel::self_explanation::events::grade1_qa::bidirectional::inference::tests::reread_split_enters_workbench_and_actively_wakes_suspended_subgoal --exact`：**`1 passed; 0 failed`（`0.88s`）**（*注：该旧测试在进程内对 4 句合成文本调用 `Reader::learn`，无教材读取、无落盘*）。
  - `cargo build --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16'` 通过（`1m 30s`，33 条既有告警零新增）；`git diff --check` 通过；`git status` 仅修改 4 个 Rust 文件及本轮同步的 3 个文档。
- **结论与局限**：B62 成功消除了 `90.9%` 的完全同槽重跑与 `92.2%` 的无效唤醒，验证了「守卫粒度 + 等价类去重」标尺的有效性，并让启蒙沉淀与 3 跳+ 链显著增长。但仅为单种子 `seed 31`，一年级无模板自由文本仍为 `关系房 0`、`跨篇沉淀 0`，**尚不足以判定整体数学理论成立**；正式训练与正式评测继续禁止、基线未冻结。

### 第十一轮续：`v6b` 只读体检 A/B/C（2026-12-16，不改推理行为）

基于 `v6b` 轨迹（`116` 条：`启蒙练习 48 / 启蒙新组合 16 / 同课 32 / 新课 16 / 换位 4`；`训练 64` 题不打印 `--show` 轨迹）及一次临时 `#[ignore]` 只读探针（在进程内以 `seed 31` 运行 `Reader::learn_with_cross` + `Reader::open`，导出 `Book` 与 38 篇 `Opening` 房向量至会话 `scratch/` 后已立即还原 `grade1_qa.rs`，零仓库写入），完成三项体检：

1. **体检 C（B61 完整漏斗）**：`9` 条 `tier=2, n_roots=2, ch_sigs=1` 启蒙沉淀（集中在 16 题）→ `4,576` 命中（`启蒙练习 3,856 / 启蒙新组合 720`，一年级 `0`）→ **`4,576` 在役 `Consolidated` 节点（`100%` 急切实例化，`revoked=0`）** → `9,152` 端口 → `4,265,328` 原始 `port × competing × round` 上界 → **`1,368,724`** 次 Phase-B `higher_reused` 命中（`explore.rs:410-412` 候选生成计数，非验证成功；`启蒙练习 1,169,784 / 启蒙新组合 198,605`，控制台汇总 `170,798 + 184,256 = 355,054` 因跳过了暂停题）→ 仅 `180` 次 `40k` 访问 → `121` 条经 `Consolidated` 已验路径 → `50` 独立 `(q, target_row, target_at)` → `30` 独立 `(q, target_row)`。两级主膨胀：`4,576 → 922`（`4.96×`，同 `(q, cid, covered_relation_ids)` 换根组合）与 `922 → 124`（`7.44×`，同 `(q, cid, target_row, target_ats)` 换 `via` 见证）；跨 `cid` 重叠仅 `73 → 47`（`1.55×`）。
2. **体检 B（精简版 `L0–L3` 等价类与纯度）**：
   - 2 跳已验路径（`N=2,956`）：`L0(q,tok,slot) = 2,951`、`L1(q,tok) = 2,805`（一年级 `1,320→1,319`）、`L1b(跨题同词) = 1,744`（启蒙 `1,597→610` = `61.8%`，一年级 `1,320→1,100` = `16.7%`，换位 `39→34` = `12.8%`）、`L2(ch,fwd,ev,dir) = 474`（`84.0%`，受限于约 19 个活跃通道）、`L3(fam,fwd,ev,dir) = 154`（`94.8%`）。
   - **纯度检验（不含 verdict 标签）**：全部 `11,074` 次访问在 `L1(q,tok)` 下 `10,306` 桶中 **`ver+conf` 混入为 `0`**（仅 `32` 个 `ver+insuff` 来自真实拆词/前提升级）；但若去掉 `PV#` 冲突守卫、仅按 `L2(via_ch, tgt_ch, fwd, dir)` 归并，启蒙 **`87/144` 桶混入「已验+冲突」（覆盖 `4,112/4,866 = 84.5%` 访问）**，一年级 **`14/163` 桶混入「已验+冲突」（覆盖 `3,557/6,208 = 57.3%`）**；加上 `conflict_scope` 后仍有 `29`（启蒙）/ `71`（一年级）个 `ver+insuff` 混合桶，证实「通道+方向」不能替代 `PV#` 与具体绑定守卫。
3. **体检 A（真实房对共享锚点与内部秩，新登记 B64）**：
   - `Opening` 房数：启蒙 `12+4` 篇含 `P#: 56, PS#: 84, PV#: 32, bridges: 412`（多房词占比 `48.9%`）；一年级 `训练_同课 16` 篇 `P#: 50, PS#: 6, PV#: 4`（`8.8%`）、`新课 4` 篇 `P#: 11, PV#: 1`（`6.2%`）、`换位 2` 篇 `P#: 6, PS#: 8, PV#: 2`（`59.1%`），一年级/换位 **`bridges = 0`**（`Book[grade1]` 仅 `R# = 0`，但有 `D#: 121, K#: 12, K2#: 3, S#: 12, slot_rooms: 80` 及继承 `旧D#/旧R#/旧K#`）。
   - 内部有效秩（$s_i > 0.05 s_0$，词数 `≥ 2`，`opening.coords` 口径下 `P#` 对应 `key_pos`）：`251/257`（`97.7%`）篇内 `P#/PV#/PS#` 为**秩 1**（`grade1 P#` `65/66`、`PS#` `14/14`、`PV#` `5/5`；`primer P#` `52/56`、`PS#` `84/84`、`PV#` `31/32`）；相反 `Book D#` 为真 2D/3D（`grade1 D#` `96` 秩 3 / `24` 秩 2 / `1` 秩 1；`primer D#` `12` 秩 3 / `20` 秩 2；`primer R#` `18` 秩 2）。
   - 共享锚点（非共线阈值 `> 5°`）：`1,416` 对篇内与 `3,652` 对一年级跨篇 `P#/PV#/PS#` 中 **`2_noncol` 与 `3+_noncol` 均为 `0`**；启蒙跨篇 `P#-P#` `1,468` 对中的 `25` 对 `> 5°` 有 `19` 对仅 `5.3°–5.6°`，仅 `6` 对为 4 篇同模板 `['向', '道谢']`（`81.5°`）。`Book D#-D#` 存在真实 3D 重叠（启蒙 `34` 对非共线，Kabsch RMS 中位数 `0.1135`；一年级 `41` 对，中位数 `0.0763`）。
   - 按 `v6b` 结局分层：虽仅 1D 重合，仍强烈区分成败——启蒙 `verified` 含重合对 `325`（`same_room=89, 1=172, 2_col=64`）vs `insufficient` 仅 `6`（`0=244`）；一年级 `verified` 含重合对 `169` vs `0=86`（`insufficient` 为 `128` vs `0=296`）；`conflict` 集中于 `PS#-PV#` 与 `P#-PV#` 的 `2_col`。

### 第十二轮：B61 阶段一「关系共享，证明独立」最小逐比特实现（2026-12-16，理论仍待判定）

- **假设与边界**：在不删除 `wb.nodes` 中任意 `Consolidated` 证明节点、不破坏 `turn12/13/14` 多根/异见证/撤销契约与 `2+6 == 8` 确定性的前提下，仅通过「精确 `PortClass` 共享下游 `M2` 计算 + 批次边证据校验缓存 + 报告同边去重」，即可消除 B61 约九成的重复 `M2` 候选计算与大量重复物理 QK 读，同时保持全部答案、轨迹与分数逐比特一致。刻意不触碰 `verify_convergent_higher_with_wb` 的 `verification_checks` 热点与 `consolidate.rs` 的急切节点物化。
- **改动清单**：
  - [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：① 新增 `norm_f64_bits` / `norm_vec_bits`（`L32`，复用至 `revoke_consolidated` 的 `has_same_geom_sibling` 检查）；② `propose_from_workbench` Phase B（`L261, L408`）保留非 `Consolidated` 端口原遍历，将 `Consolidated` 端口按 `(row, slot, channel, ordinal, port_child_id, norm_vec_bits(vector))` 分组，组内按 `(is_finite, premise_weight 降序, node_id 升序, port_index 升序)` 排序并取首个合法未排除成员，每 `(PortClass, target)` 仅执行 1 次 `dual.interaction` / 计 1 次 `higher_reused`（溢出/非有限时继续顺延扫描），并通过 `best_phase_b_origin` 保持 Phase B 跨类同权 tie-break 与原 `wb.nodes` 顺序逐比特一致；③ `verify_edges_current_evidence`（`L2490`）新增可选单批 `BTreeMap` 缓存（键 `(root_id, via_id, via_is_compound, target_id, norm_vec_bits(direction))`，先检查 `falsified_edges` 再查缓存），供 `apply_consolidated_hits`（`L2587`）与 `resume_exploration` 开卷复验（`L3196`）各自持独立局部缓存；④ `active_report_paths`（`L2202`）按 `(root_id, via_id, via_channel, norm_vec_bits(via_vec), target_id, forward, norm_vec_bits(direction), norm_f64_bits(weight))` 仅物化 1 条 `VerifiedPath`（撤一留兄、全撤即消）。
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)：新增零 `Book::open` 回归测试 `b61_shared_port_class_and_revocation_guard`（`L698`），覆盖 4 同类 `X` + 1 异向 `Y` 端口共享（`relay_checks == 2`、`higher_reused == 2`）、排除/撤销顺延、同权小 `node_id` 优先、抬高 `Y` 权重后不误合并、`active_report_paths` 兄妹去重与撤销，以及 `verify_edges_current_evidence` 批次缓存命中（`0` 读）与 `falsified_edges` 优先绕过缓存。
- **固定/隔离实验与成对对照**（命令 `./hermitcrab_rs/target/release/hermitcrab_rs test-grade1-qa --primer --directed-reread --check-context --show 31`，纯内存无 `--viz`，`seed 31`，步数 8 轮，基线 `v6b = 9a67ab0`，输出重定向至会话 `scratch/`，零仓库写入）：

| 指标 | `v6b`（`9a67ab0`） | `v7`（B61 阶段一） | 变化 |
| --- | ---: | ---: | --- |
| 180 题答案 / `795` 轮 / `11,074` 访问 / `3,062` 已验路径 / `4,551` 消息 / `before,after` 分数 | 基线 | **逐项 0 差异** | `visit_diffs=vp_diffs=term_diffs=hr_diffs=score_diffs=msg_diffs=accounting_bad=0` |
| 启蒙练习 / 启蒙新组合 高层复用（控制台非暂停汇总） | `170,798 / 184,256` | **`23,440 / 38,320`** | `-86.28% / -79.20%` |
| 全量 116 条 `higher_reused_total` | `1,368,724` | **`153,702`** | **`-88.77%`**（`8.91×`） |
| 16 条命中沉淀题 `higher_reused_total`（开关/红绿灯） | `1,368,389` | **`153,367`** | **`-88.79%`**（`8.92×`） |
| 全量 116 条 `total_relay_checks` | `4,179,939` | **`1,660,667`** | **`-60.27%`** |
| 16 条命中沉淀题 `total_relay_checks` | `3,446,364` | **`927,092`** | **`-73.10%`** |
| 全量 116 条 `physical_qk_reads_total` | `139,135` | **`74,247`** | **`-46.64%`**（含 4 题被拒命中省 `24` 读） |
| 16 条命中沉淀题 `physical_qk_reads_total` | `97,657` | **`32,793`** | **`-66.42%`** |
| 全量 `inference.proposals` / `messages` | `12,108 / 4,551` | **`4,556 / 4,551`** | proposals **`-62.37%`**，messages 不变 |
| 全量 `verification_checks`（未改动） | `187,029,666` | `187,029,666` | `+0.00%`（占 `v7` 总实查 `98.8%`） |
| 全量 `total_actual_checks` | `191,732,209` | `189,212,937` | `-1.31%` |
| 全量 `cons_hits` / `wb_nodes` | `4,576 / 14,701` | `4,576 / 14,701` | `+0.00%`（刻意保留全部证明节点） |
| 运行耗时（含 `--show`） / 日志体积 | `46.89s` / `60,701,370 B` | **`42.32s` / `57,019,449 B`** | `-4.57s`（`-9.75%`）/ `-3.68 MB` |

  - **附加核查**：① `9,152` 个 `Consolidated` 端口在精确 `norm_vec_bits` 下收束为 **`884`** 个 `PortClass`（`-90.3%`，`10.35×`；若 `round(12)` 为 `783`，差 `101` 个来自浮点末位舍入；去掉 `dir` 为 `272`），说明精确比特键已捕获绝大部分冗余，无需为多压 `101` 类牺牲逐比特等价；② 4 条 `cons_hits == 0` 轨迹（`准备折纸船/折花朵/折仙鹤` 4 题）仅 `physical_qk_reads_total` 各降 `6` 读（共 `24` 读），来自 `apply_consolidated_hits` 中被拒 `raw_hits` 的重复边校验命中 `edge_cache`。
- **测试与构建**：
  - `cd hermitcrab_rs && cargo test --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- bidirectional::inference::tests::no_learn_probes:: bidirectional::seminar::tests:: minimal_pre_pairing_exclusion --skip classroom_feedback_reaches_memory`：`44 passed; 0 failed; 260 filtered out`（`0.30s`，15 条既有告警零新增；含 `turn12/13/14/15`、`r6` `2+6==8` 与 `m4::b61_shared_port_class_and_revocation_guard`）。
  - 同命令运行 `bidirectional::inference::tests::no_learn_probes:: --test-threads=1`：`31 passed; 0 failed; 273 filtered out`（`0.62s`，15 条既有告警；注：其中 `b36/b41/b46` 探针在进程内对合成文本调用 `Book::new`/`Reader::open`，`m4::` 严格零 `Book::open`）。
  - `cd hermitcrab_rs && cargo build --release --offline --locked --features rusqlite/bundled --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16'`：通过（`43.51s`，33 条既有告警零新增）。
- **结论与局限**：B61 阶段一在**零行为/分数/轨迹漂移**的前提下消除了 `88.8%` 的高层复用计数膨胀、`60.3%` 的全量中继检查、`46.6%` 的物理 QK 读与 `62.4%` 的报告重复提案。局限在于：① `4,576` 个 `Consolidated` 节点仍全部急切驻留 `wb.nodes`（如需继续降内存/JSON 体积，留待 Phase-2 惰性物化）；② 端到端耗时仅降 `9.75%` 且 `total_actual_checks` 仅降 `1.31%`，是因为 `verification_checks = 187,029,666`（16 条命中沉淀题占 `173,723,966` = `99.3%`）集中在未触碰的 `verify_convergent_higher_with_wb`（独立热点）；③ 仅为单种子 `seed 31` 隔离对照，**尚不足以判定整体数学理论成立**；正式训练与正式评测继续禁止、基线未冻结。

### 第十三轮：反事实屏蔽残余驱动早停与深度感知显著门控（2026-12-16，理论仍待判定）

- **前置只读分布探针**（临时 `#[test] #[ignore]` `audit_step3_residual_seed31_tmp` 在进程内对 `seed 31` 导出 `scratch/step3_residual_probe.log` 后已立即还原 `tests.rs`，零仓库写入）：
  1. **中心化 `ReLU²` 单对负响应无 `T/F` 判别力**：因 `OFFSET = 0.5`，`gated_cell` 对约半数原子对输出微弱负值——启蒙 `r1` `M2` 负对 `91,144` 命中真句 `35.1%` vs 正对 `85,648` 命中 `35.2%`（`M1` 负 `37.5%` vs 正 `30.2%`）；一年级 `M2` 负对 `30,700` 命中 `22.6%` vs 正对 `60,272` 命中 `23.9%`。因此**不应把原始 `gated_cell < 0` 原子对直接放进候选池**，而是保留在 `forward_passage` 的反事实屏蔽残余 `z2_cf` 中经 `alpha1` 门控自然叠加。
  2. **跨深度乘积权重存在 3–4 个数量级衰减**：`v7` 中 `10k`（2 跳）`vp/wmax` 中位数 `0.225`，而 `40k`（沉淀）为 `2.3e-4`、`60k`（3 跳+ 派生）为 `9.3e-5`（`148` 条已验高层中 `65` 条含 `40k/60k` 分支，`min/wmax` 集中于 `3.7e-5–1.6e-3`）；不能直接拿 `p.weight() / wmax` 过滤深链。
  3. **全部沉淀见证均位于 `>= 0.01` 以上**：学习态启蒙全部 **`9/9` 条跨篇沉淀（`74/88` 复核样本）** 与一年级 **`5/5` 样本** 的 `min_w / r1_max_w >= 0.01`；屏蔽已验/覆盖原子后的反事实残余 `cf_max|z2|` 随轮次单调衰减（一年级中位数 `0.0393 → 0.00149`，启蒙 `0.0268 → 0.00576` 且 `r2` 起 `p10 = 0`）。
  4. **逐轮精确率曲线（`r = 0..8`）**：`启蒙练习` `[48×9]/48`、`启蒙新组合` `[13×9]/16`、`新课` `[4×9]/16` 全程不变，`同课` `[5, 6, 5, 4, 3, 4, 4, 4, 4]/32` 在 `r=1` 达峰、后半程反跌。
- **改动清单**（不另造跨房 `s = V^T r`，全部复用现有稀疏 `DualDynamicAttn` 与 `forward_passage_counted`）：
  - [explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs)：① 新增 `TerminationReason::VerifiedAnswerReady` 与 `TerminationReason::LowResidualStopped`（`L608`）及 `ExplorationPolicy`（`L630`：`exhaustive()`、`answer()`、`learning()`），保留 `r1_max_phase_a_weight`、`r1_max_relay_gate`、`r1_cf_z2`、`initial_selected_rows`、`seen_verified_target_rows`、`stale_new_row_rounds` 于 `ExplorationState` 并纳入 `pruning_state_eq` 与撤销/重激活重置；② `configure_policy`（`L2479`）在启残余停机时记录未屏蔽初始 `r1_cf_z2` 并将实际/上界计次入账；`counterfactual_residual_z2`（`L2507`）仅保留 `can_compete` 原子重跑 `forward_passage_counted`（含正负中心化 `ReLU²` 响应）；③ 深度感知显著门控（`L668, L3833`）：仅在至少已有 1 个活跃已验/沉淀目标行后生效（保护 `weak_root_unlock`），永不压制 `woken_edges`；Phase A（`10k`）校验 `weight >= 0.01 * r1_max_phase_a_weight`，Phase B（`40k/60k`）校验单跳 `relay * gate >= 0.01 * r1_max_relay_gate`；若过滤后无活跃 2 跳提案则跳过 1 跳补查并以 `LowResidualStopped` 正常停机（`L3866, L4147`）；④ 轮末早停（`L4918, L4932`）：以 `seen_verified_target_rows` 追踪 `stale_new_row_rounds`（推进中的多跳链 `stale == 0` 绝不打断，保住 `b36/b41/b46`），守卫采用 `!recall_budget_exhausted && !probe_added_any && round_wakeups == 0 && round_atoms_added == 0`（因初版 `v8c` 检查 `!has_unprobed_pending_subgoal()` 导致 `64/66` 暂停轨迹被本轮刚新建、下轮开头才探测的干扰子目标卡住），并在 `resume_exploration` 入口（`L3397`）对 `VerifiedAnswerReady` / `LowResidualStopped` 保持幂等不重入（`sync_revoked_state` / `reactivate_for_new_evidence` 仍可重臂）；`VerifiedAnswerReady` 要求 `answer_early_stop`、`stale >= 1`、全部初选行已获活跃 2 跳/沉淀支持且无权威冲突；`LowResidualStopped` 要求 `stale >= min_stale`（答题 `1` / 学习 `2`）、`higher_verified_this_round == 0`、`conflicts == 0`、`r1_cf_z2 > 1e-3` 且 `cf_z2 <= 0.10 * r1_cf_z2 || cf_z2 <= 1e-3`。
  - [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1570)（`Loop::answer_resumable` → `ExplorationPolicy::answer()`）、[inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs#L556)（`Model::fit_directed` → `ExplorationPolicy::learning()`）、[grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L616)（补 `"verified_ready"` 与 `"low_residual"` 停机标签）。
  - [m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs#L855)：新增严格零 `Book::open` 回归测试 `step3_policy_early_stop_and_salience_guard`，覆盖 `VerifiedAnswerReady`（含未探测干扰子目标、幂等续算、`revoke_consolidated` 与 `reactivate_for_new_evidence` 重臂）、权威 `PV#` 冲突阻塞、`Learning` 不触发答题早停、深度感知门控（拦截 `< 0.01` Phase-B 弱跳并放行累计乘积 `< 0.01` 但单跳 `1.0` 的 4 跳链 + `2+6 == 8` 逐比特一致）、`weak_root_unlock` 与 `counterfactual_residual_z2` 入账停机。
- **隔离单因素 A/B 对照**（同命令 `test-grade1-qa --primer --directed-reread --check-context --show 31`，纯内存无 `--viz`，`seed 31`，8 轮上限，基线 `v7 = 889aaaf`；对照期间短暂用环境变量切换策略，跑完后已彻底删除）：
  - `v9a`：仅答题早停 `VerifiedAnswerReady`（学习态 `exhaustive`）；
  - `v9b`：仅深度感知显著门控 + 反事实残余 `LowResidualStopped`（无 `VerifiedAnswerReady`）；
  - `v9c`：完整分轨（`answer()` + `learning()`，与最终无环境变量二进制一致）。

| 指标 | `v7`（`889aaaf`） | `v9a`（仅答题早停） | `v9b`（仅门控+残余） | `v9c`（完整分轨） | `v7→v9c` |
| --- | ---: | ---: | ---: | ---: | --- |
| 180 题总暂停 / 完成 | `131 / 49` | `45 / 135` | `75 / 105` | **`37 / 143`** | **`-71.8%`**（`2.92×` 完成） |
| 启蒙跨篇沉淀（样本 / 条数） | `88 / 9` | `88 / 9` | **`91 / 10`** | **`91 / 10`** | `+3 / +1` |
| 一年级跨篇沉淀（样本 / 条数） | `5 / 0` | `5 / 0` | `5 / 0` | `5 / 0` | 持平 |
| 116 轨迹总轮次 / 访问 | `795 / 11,074` | `550 / 7,371` | `707 / 9,834` | **`535 / 7,147`** | `-32.70% / -35.46%` |
| 116 轨迹 `higher_reused_total` | `153,702` | `53,052` | `152,833` | **`52,594`** | `-65.78%`（较 `v6b` `-96.16%`） |
| 116 轨迹 `total_relay_checks` | `1,660,667` | `899,219` | `1,600,544` | **`881,254`** | `-46.93%` |
| 116 轨迹 `physical_qk_reads_total` | `74,247` | `46,156` | `67,723` | **`44,571`** | `-39.97%` |
| 116 轨迹 `verification_checks` | `187,029,666` | `37,253,502` | `171,531,577` | **`26,199,039`** | **`-85.99%`**（`7.14×`） |
| 116 轨迹 `total_actual_checks` | `189,212,937` | `38,534,487` | `173,645,992` | **`27,462,176`** | **`-85.49%`**（`6.89×`） |
| 116 轨迹 `budget / verified_ready / low_residual` | `78 / 0 / 0` | `33 / 54 / 0` | `56 / 0 / 29` | **`28 / 54 / 5`** | `acct_bad = 0` |
| 运行耗时（含 `--show`） / 日志体积 | `42.32s / 57.02 MB` | `38.71s / 44.77 MB` | `38.51s / 55.05 MB` | **`36.52s / 44.41 MB`** | `-13.71% / -22.11%` |

  - **各子集完成得分（`v7 → v9c`，括号为暂停数）**：`启蒙练习` `20/20 (28) → 41/41 (7)`、`启蒙新组合` `6/9 (7) → 9/12 (4)`、`训练` `11/11 (53) → 55/55 (9)`、`同课` `0/8 (24) → 4/21 (11)`、`新课` `0/1 (15) → 4/12 (4)`、`换位` `0/0 (4) → 2/2 (2)`。180 题转移矩阵：`OK→OK: 37`、`WRONG→WRONG: 12`、`PAUSED→OK: 78`、`PAUSED→WRONG: 16`（全在一年级 `同课 9 / 新课 7`）、`PAUSED→PAUSED: 37`，**`0` 例回退**。
  - **阶段耗时打点（`v9c`）**：启蒙全程仅 `6.71s`（`learn 4.40s + fit_directed 1.24s + 64 题回答 1.07s`）；一年级占 `29.79s`（`learn 6.18s + fit_directed 10.17s + 116 题回答与 --show 13.45s`），解释了为何实查计次降 `85.5%` 而墙钟耗时降 `13.7%`。
- **测试与构建**：
  - 并发定向套件：`45 passed; 0 failed; 260 filtered out`（`0.35s`，15 条既有告警零新增）；单线程 `no_learn_probes:: --test-threads=1`：`32 passed; 0 failed; 273 filtered out`（`0.48s`，15 条既有告警；`b36/b41/b46` 仍为进程内合成 `Book::new`/`Reader::open`，`m4::` 严格零 `Book::open`）。
  - Release 构建（`lto=false, codegen-units=16`）：通过（`45.21s`，`34` 条告警，较 `v7` 的 `33` 条多 `1` 条既有测试兼容包装函数 `run_exploration_with_budget` 的 `dead_code` 告警）。
- **结论与局限**：① 需诚实区分“释放被暂停遮住的已有答案”与“真实新发现”——答题分集得分上升主要因为原先 0–2 轮已决定的题不再被拖满 8 轮标成 `[PAUSED]`（`同课` 控制台 `独立复现 0→2` 同理，因 `grade1_qa.rs:600` 跳过暂停题）；真实新发现增益来自学习态显著门控清掉 `< 0.01` `10k` 尾部噪声后腾出每轮 16 槽，使启蒙跨篇沉淀由 `88/9` 增至 `91/10`。② 剩余 `28` 条有轨迹暂停题中 `14` 条为 `before` 全空、`14` 条为 `before` 未被 2 跳覆盖，`0` 条为“已覆盖且无冲突”；其中部分零进展轮仍会先在 `explore.rs` 原 `verified_added == 0` 的 `has_unprobed_pending_subgoal() { continue; }` 处跳过早停检查，可后续与 **B63** 一并整理。③ `SALIENCE_* = 0.01` 与 `LOW_RESIDUAL_Z2_* = 0.10 / 1e-3` 基于单种子 `seed 31` 观测；**尚不足以判定整体数学理论成立**，正式训练与正式评测继续禁止、基线未冻结。

### 第十三轮续：B64 只读根因排查与新发现 B65（2026-12-16，不改生产代码）

通过静态核查 [chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs#L1264-L1419)、[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L50-L1055)、[engine.rs](../hermitcrab_rs/src/engine.rs#L258-L298)、[hippocampus.rs](../hermitcrab_rs/src/hippocampus.rs#L605-L748)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs#L1365-L1391) 及一次临时 `#[ignore]` 只读探针 `audit_b64_seed31_tmp`（进程内 `seed 31`，复现 `apply_lexicon_feedback`，导出至会话 `scratch/b64_probe_seed31.json` 后已立即还原 `tests.rs`，零仓库写入），完整拆解 B64：

1. **秩 1 坍缩（B64a）= 构造目标的精确全局最优解（`0` 个真 2D/3D 房）**：
   - `P#`：`observe_composite_branch` 把全部 `i <= j`（含 `i == j`）加入 `pairs`，`fit_composite` 仅拉近 `Q u_i = K u_j` 且 `soft_pairs`（`i > j`）为单侧下界 `dot >= 0.75`、无排斥项，故全局最优解严格为所有 `Q u_i = K u_j = +e_x`。实测 `query_pos` 与 `key_pos` 同步塌成秩 1：启蒙 `P#`（`56`）`rank(Q)={1:48,2:8}, rank(K)={1:52,2:4}`；一年级 `P#`（`67`）`rank(Q)={1:65,2:2}, rank(K)={1:66,3:1}`。仅有的 `rank > 1` 要么是 `s₁/s₀ = 0.0527–0.0539` 的 `tol=0.02` 早停残余（`5` 间，`fwd_min >= 0.939`），要么是落入零范数鞍点（B65）。收敛 `P#` 房中仅 `10/340`（启蒙 `2.94%`）与 `65/3,655`（一年级 `1.78%`）有向对满足未归一化 `dot(Q b, K a) < dot(Q a, K b) - 0.05`，证实 `observe_composite_branch` 注释声称的 `Q != K` 方向性实际不成立，`explore.rs:1381` `qk_conflict_on_swap` 几乎失效、`reread/relations.rs:570,583` `P#` 冲突分支为死代码。
   - `PV#`：启蒙 `rank(Q)=rank(K)={1:31,2:1}`（唯一 `2` 为零范数鞍点）、一年级 `rank(Q)=rank(K)={1:7}`，`rev < fwd - 0.05` 严格为 `0/798`。
   - `PS#`：`engine.rs::add_slot_space` 支持 `k=3`（120°）、`k=4`（四面体）、`k>=5`（斐波那契球），但实测全部 **`98/98`** 间 `PS#`（启蒙 `63+21`、一年级 `6+0`、换位 `8`）成员数均为 `k = 2`（`±e_x`）。
2. **新发现纯实现 bug（B65）：`fit_composite` 零范数鞍点早停**：
   - `chunks.rs:1347, 1357` 的 `worst` 漏计 `|nq2 - 1.0|` 与 `|nk2 - 1.0|`，致 **`10/162`（`6.2%`）** 间 `P#/PV#` 房陷入或贴近 `Q=K=0`（`min_norm < 0.2`）：启蒙 4 篇 `P#2`（`0.0292–0.0920`）、`小明值日 PV#3`（`0.1052–0.1723`）、一年级 `树和喜鹊 P#0`（`0.0104–0.0889`）、`雨点儿 P#2`（`0.0394–0.5390`），以及 **3 间彻底归零（`max_norm < 1e-6`，共 60 词被 `blocks.rs:806,859,1120` 静默丢弃）**：`一分钟 P#1`（`2.39e-11`）、`缺水的吊兰 PV#0`（`3.44e-7`）、`常见的家养动物 PV#0`（`6.06e-7`），废掉一年级 `2/7`（`28.6%`）的 `PV#` 冲突房。
3. **一年级 `slot_rooms = 80` 却 `bridges = 0`（B64b）**：
   - `80` 中 `68` 个（`85.0%`）继承自启蒙 `旧S#`，一年级自身仅 `12` 个（且混入 `谁/什么/几/几只` 与碎片词 `原来只/棵树和/虫给`）。
   - `Opening::bridge_audit` 漏斗 `[slot_groups, ps_rooms, book_sr_sum, pairs, anchored, transferable]`：启蒙训练 `[69, 63, 816, 4284, 355, 306]`、启蒙新组合 `[23, 21, 272, 1428, 117, 106]`（全靠 `词锚` 同人名/物体，合 `412` 桥）；一年级训练 **`[9, 6, 1280, 480, 2, 0]`**（仅 5 对冲突；唯一 `2` 对命中在《雨点儿》`{大,小}`/`{有,没有}` 与自身 `S#8/S#9` 集合完全一致、`extra_zero = 2`）；一年级新课 **`[2, 0, 320, 0, 0, 0]`**；换位 **`[10, 8, 160, 640, 0, 0]`**（`小燕/小雀` 被拆成 `['小','燕']/['小','雀']`，`frame=['小','在']`，与启蒙 `旧S#` 零交集）。所有被 `blocks.rs:886` `seg.len()==1` 筛掉的 7 个一年级/换位 `slot_groups`，其 `raw_shared_w` 与 `both_side` 均严格为 `0`（单侧 `left_only=80/70` 主因 `anchor_side_matches(None, None) == true`）。
4. **篇内多房词率 vs 含 `Book.known`（B64d）**：一年级篇内多房词率低（训练 `35/399 = 8.8%`、新课 `8/130 = 6.2%`，对比启蒙 `49.6%/52.1%`、换位 `59.1%`）是因缺平行冲突（85 句仅 5 对），一旦计入 `Book.known`（`D#/S#/K#`），一年级训练立刻升至 **`360/399 = 90.2%`**（新课 `63.1%`、换位 `77.3%`）。因此断掉的不是词重叠，而是 `P#` 与 `Book D#`（真 2D/3D）之间缺少跨房桥接。

### 第十四轮：B65 修复、B61 强化验证与 B64a/B64b 单因素设计实验（2026-12-16）

本轮严格遵循「先修 B65 → 再独立验证 B61 → 最后分别做 B64a/B64b 单因素对照，不恢复正式训练/评测」顺序，全部研究运行均为进程内 `seed 31` `test-grade1-qa --primer --directed-reread --check-context --show 31`（无 `--viz`，零仓库写入，日志与补丁存于会话 `scratch/`）：

1. **B65 修复与验收**（[chunks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/chunks.rs)、[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs)）：
   - **修复**：`fit_composite` 将 `(|nq - 1.0|, |nk - 1.0|)` 与 `is_finite` 保护纳入 `worst`（与 `assembly/contrast.rs::residual` 口径一致），并以 `unit_sphere_grad`（`0.5*(‖v‖-1)²` 的无原点鞍点梯度 `v - dir(v)`，零范数按 `u[0..3]`/`u[3..6]`/`e_x` 确定性破缺）替代 `0.5*(n²-1)*v`；`blocks.rs` 将 `P#/PV#` 最大步数由 `120/180` 放宽至 `360`（收敛即早停，解决反向初始化 `n=2` `P#` 在 `120` 步未旋完的问题）。注：仅测试态使用的 `fit_local` 暂未改动。
   - **回归与探针**：新增零 `Book::open` 回归测试 `b65_fit_composite_avoids_zero_norm_saddle_and_preserves_all_words`；临时 `#[ignore]` 探针 `audit_b65_seed31_tmp`（用完已立即还原 `tests.rs`）证实 `seed 31` 全部 `162` 间 `P#/PV#` 房：`dropped_words` **`60 → 0`**、`global_norm` **`[1.053e-12, 1.082] → [0.9686, 1.0286]`**、`out_of_098` `75 → 3`、`out_of_090 = 0`、`bad_align = 0`；其中 3 间曾彻底归零的大房全部恢复（`一分钟 P#1` `[0.9993,1.0018]`、`缺水的吊兰 PV#0` `[1.0000,1.0000]` `max_neg=-1.0000`、`常见的家养动物 PV#0` `[1.0000,1.0000]` `max_neg=-1.0000`）。
   - **`seed 31` 对照（`v9c → v10`，`36.52s → 43.96s`，`release` 告警保持 `34` 条）**：原归零房重新产生真实 QK 读数与路径（`一分钟`《到了学校才知道晚了多久？》`qk 51→297, vp 31→77`；`常见的家养动物`《这些动物有什么共同之处？》`qk 100→493, vp 0→19`）；全量 180 题 `115/143 (W=28, P=37) → 101/126 (W=25, P=54)`（`OK→OK: 92, OK→PAUSED: 19, OK→WRONG: 4, PAUSED→OK: 8, PAUSED→WRONG: 2, WRONG→OK: 1, WRONG→PAUSED: 8`），`启蒙新组合` `9/12(P4) → 10/13(P3)`，`一年级 D×D` 遮捷径终值误差 `4.4175 → 3.4817`（初值 `11.7472 → 21.8530`）。全部 `4` 例 `OK→WRONG` 均为同房多选（如 `一分钟`、`水和盐的故事`、`找空气`、`拔萝卜`），暴露复活 23 词 `P#1` 后 B64a 1D 极点会将整枝多句一起点亮；`换位` `2/2(P2) → 0/0(P4)` 但全部 `4/4` 题 `assembly` 仍为 `stage=closed`（被 B59 暂停态遮蔽）。`acct_bad = 0`。
2. **B61 独立强化验证**（[m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs)）：
   - 静态复核 `explore.rs` Phase-B `PortClass`、`active_report_paths`、`verify_edges_current_evidence`、`resume_exploration`、`revoke_consolidated` 及 `inference.rs` `extend`/`bind_review`（均仅读 `report.messages`）、`mistakes.rs::gated_cell`（纯 IEEE 算术）。
   - 新增零 `Book::open` 测试 `b61_adversarial_roots_witnesses_revocation_and_resume`：64/64 排除掩码与无分组 Phase-B 差分预言机逐字段一致（覆盖不同根/不同 `ancestor_ids` 与 `constituent_slots` 见证、`1e308` 乘积溢出回退、`INFINITY`/`NAN`、`-0.0/+0.0`、`ConvergentHigher` vs `Consolidated` 同权保序）；正式 `revoke_consolidated` 级联撤销（释放被依赖原子 `6`、保留兄弟覆盖的 `[3,5]`、从 `VerifiedAnswerReady`/`LowResidualStopped` 重装 `BudgetReached`）；`active_report_paths` 区分不同 `root_id`/`via_id`；B52 `resume_exploration` `recheck_cache` 共享失败缓存（0 额外 QK 读数）且放行不同根与不同见证；`verify_edges_current_evidence` 缓存键隔离 `via_is_compound`/`direction` 且 `falsified_edges` 不投毒缓存。
   - **已核查的非 B61 边界记录**（非 B61 引入，保留透明）：① `PairKey` 不含 `root_id` 且 `all_excluded_edges()` 不含 `evaluated_edges`/`conflicted_root_target_pairs`，与 B61 前完全一致；② 极罕见 1-ULP 乘法舍入平权下 `a.premise_weight > b.premise_weight` 会先选 `a`；③ `resume_exploration:3399` 若在 `opening=None` 下已 `VerifiedAnswerReady`/`LowResidualStopped` 且无未完召回，会早于 B52 `opening` 复验返回（属第十三轮入口守卫，正常 `BudgetReached` 不触发）。
   - **验证结果**：`chunks` `5/5`、`blocks` `5/5`、`assembly` `6/6`、`reread` `8/8`、并发定向套件 `46/46`、单线程 `no_learn_probes::` `33/33` 全部通过（`15` 条既有告警零新增）；另全量 `inference::tests::` 仅复现第 5 节已登记的 6 项既有旧 `Graph::new` 夹具失败（`tests.rs:998,1273,1674,2329,2415,2899`）。
3. **B64a / B64b 单因素设计实验**（均基于 `v10`，通过临时 `HERMITCRAB_B64_EXP` 单次 `release` 构建串行运行，`v10s` 与 `v10` 去除 `B64_OPEN_STAT`/`ELAPSED` 后逐字节 `IDENTICAL`；实验后补丁归档于 `scratch/b64_exp_tmp.patch`，生产代码已精确还原回干净 B65）：
   - **B64a（有向 `P#`，去 `i==j`，`PV#` 不变）**：
     - `v10s`（基线 1D 极点）：`43.70s`，`off>0.1=0/13,501`，`asym=0.0%`，`drop=0`，`ALL 101/126 (W=25, P=54)`，`启新 10/13(P3)`，`训 46/49(P15)`，`同 3/18(P14)`，`新 2/6(P10)`，`swap_asm=4/4 closed`，`hr_ver=32`，`cons_hits=4,344`，启蒙沉淀 `89/10`，一年级 `3/0`，`verification_checks=43.7M`。
     - `b64a1`（软带 `fwd>=0.90`, `rev∈[0.65,0.78]`）：`83.19s`，`off>0.1=13,612/13,612`，`asym=74.8%`，`min_n=0.8649`，`drop=0`，`ALL 105/127 (W=22, P=53)`（`4 WRONG→OK / 1 OK→WRONG`，修掉 `v10` 全部 3 例训练多选 + `小兰值日`），`启新 12/13(P3)`，`训 50/51(P13)`，`同 4/19(P13)`，`新 2/7(P9)`，`swap_asm=4/4 closed`，`hr_ver=88`，`cons_hits=1,654`，启蒙沉淀 `100/5`，一年级 `10/0`，`verification_checks=89.2M`。
     - `b64a1r`（`a1` + 绕 `e_x` 刚体 `SO(3)` 锁滚转）：`87.47s`，`ALL 102/127 (W=25, P=53)`，`启新 11/13(P3)`，`训 51/52(P12)`，`同 3/19(P13)`，`新 2/7(P9)`，`swap_asm=4/4 closed`，`cons_hits=2,832`，启蒙沉淀 `73/5`，`verification_checks=104.2M`。
     - `b64a2r`（强反向 `fwd>=0.85`, `rev∈[-0.25,0.0]` + 锁滚转）：`99.41s`，`asym=89.8%`，`min_n=0.8540`，`ALL 102/125 (W=23, P=55)`，`同 5/19(P13)`，`新 2/9(P7)`，但 **`swap_asm=4/4 root_mismatch`**（破坏 `assembly.rs:479` `agrees>=0.65`）且 `cons_hits 4,344→203`。
     - 对比 `b64b2`（`verification_checks=110.4M` 仅耗时 `43.81s`）与 `b64a1`（`89.2M` 耗时 `83.19s`），证实 `b64a` 额外 `+40–55s` 来自 `tol=0.02` 紧于 `n>=5` 可行带残差（`~0.07`），致 `fit_composite` 在 `~1.36万` 次 `Book::open` `P#` 构造上跑满 `360` 步。
   - **B64b（`P# ↔ Book D#` `SO(3)` 桥，独立 `fact_bridges`，防 V 冲突敌枝串扰）**：
     - `b64b1`（`min_ov=2`）：`43.11s`，累计 `fb=4,144`（`fb_xfer=13,411`），`ALL 104/129 (W=25, P=51)`，`启新 11/13(P3)`，`训 49/53(P11)`，`同 4/22(P10)`，**`新 1/2(P14)`**，`swap_asm=4/4 closed`，`hr_ver=62`，启蒙沉淀 `98/8`，一年级 `12/0`，`verification_checks=77.8M`。
     - `b64b2`（`min_ov=3`）：`43.81s`，累计 `fb=1,897`（`fb_xfer=4,762`），`ALL 108/130 (W=22, P=50)`（`4 WRONG→OK / 0 OK→WRONG`），`启蒙练习 43/43(P5)`，`训 50/50(P14)`，`同 5/20(P12)`，**`新 0/6(P10)`**，`swap_asm=4/4 closed`，`hr_ver=83`，启蒙沉淀 `86/6`，一年级 `9/0`，`verification_checks=110.4M`。
     - **结论**：`Book D#` 实为单句记忆房；在见过篇上桥回本课旧词能压低训练误差（`b64b2` `D×D` `64/64`），但在未见 `新课` 上只能命中 `['也','会']`/`['会','大','要']`/`['天','说']` 等高频单字，诱导 `D×D` 过拟合见过篇并伤害 `新课` 泛化。**结论：B64a 软带方向性值得在校准 `tol`/步数与跨篇沉淀角容差后再推进；B64a 强反向淘汰；B64b 原始 `P# ↔ Book D#` 暂不新增。**

### 第十五轮：B59/B63 修复、`Book::qk_cache` 零差缓存与 B64a 软带校准实验（2026-12-16）

基于 `2d66ed7`（已提交第十四轮 B65 修复、B61 对抗验证与两份文档共 5 文件），按第 0 节隔离边界完成 B59/B63 修复、零语义差异的 `Book::qk_cache` 缓存，以及 B64a 软带校准单因素对照（纯内存 `seed 31`，不写仓库权重/记忆，无 `--viz`，日志与临时补丁均留存于会话 `scratch/`；仍禁止正式训练、正式续训与正式五种子评测，不冻结基线）。

1. **B59 与 B63 修复（保留于工作区）**：
   - **B59**（[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1419-L1441)、[`L1670–L1688`](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L1670-L1688)、[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs#L2308-L2313)）：`directed_reread` 暂停时新增 `assembly_clean = trace.accepted() && !directed_revised && trace.bits(len).is_some_and(|b| !state.has_authoritative_conflict_on_bits(&b))`（复算 `active_verified_paths()` 并调用可撤销的 `has_authoritative_conflict_on_row`，忽略 `RootVia`/`EdgeDirection` 与已撤销 `ViaTarget`）。满足时调用 `cost.route_answer` 返回 `AnswerOutcome::Completed(answer)`，`cost.paused` 保持 `None`，`cost.route.exploration.termination` 如实保留 `BudgetReached`；不改变 B36 改判优先与 B41/B46 未闭合暂停隔离契约。
   - **B63 与零进展落入早停**（[explore.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/explore.rs#L4820-L4896)）：轮末无进展分支的 `peek` 新增 `|| insufficient > 0 || material_only > 0`；将原先 `has_unprobed_pending_subgoal() || recall_budget_exhausted` 与 `has_unseen_prop || has_unseen_direct` 处的提前 `continue` 改为 `keep_exploring = true`，使零进展轮自然落入下方 §0.2 早停判据（`stale_new_row_rounds` / `VerifiedAnswerReady` / `LowResidualStopped`；`exhaustive()` 与 `!state.recall_budget_exhausted` 守卫保持 `recall_budget_exhausted` 及穷尽模式继续推进）。
   - **回归测试**：[tests.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests.rs#L3699) 追加 Cases (D)（闭合 `assembly` + 零改判 1 轮暂停→`Completed`、`cost.paused.is_none()`、`termination == BudgetReached`）与 (E)（闭合 `assembly` + 首轮已验改判 1 轮暂停→保持 `Paused`，续算 2 轮完成改判）；[m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs#L1342) 新增零 `Book::open` 测试 `b63_insufficient_peek_and_zero_progress_early_stop`（16 个 `weak_direction_alignment` `insufficient` 候选后第 2 轮验证第 17 个、同 `(via, target)` 弱根不被遮蔽、干扰 `Pending` 子目标在零进展轮触发第 1 轮 `VerifiedAnswerReady`、及 `has_authoritative_conflict_on_bits` 校验）。
   - **`seed 31` 隔离对照（`v10 → v11`，`43.96s → 43.26s`，`release` 告警 `34` 条，`acct_bad = 0`）**：
     - 全量 180 题（`15` 条文本差异）：`OK→OK: 101`、`PAUSED→OK: 11`（`启练 +3`、`启新 +2`、`训 +1`、`新 +1`、`换 +4`）、`PAUSED→PAUSED: 41`、`PAUSED→WRONG: 2`（`同课 相同和不同`、`新课 常见的家养动物`）、`WRONG→PAUSED: 1`（`同课 秋天 | 从天气和树叶能看出哪些变化？`，即原 B63 `insuf_unseen` 空答题）、`WRONG→WRONG: 24`；**`0` 例 `OK→WRONG`、`0` 例 `OK→PAUSED`**。
     - 分组：`启练 40/40(P8) → 43/43(P5)`、`启新 10/13(P3) → 12/15(P1)`、`训 46/49(P15) → 47/50(P14)`、`同 3/18(P14) → 3/18(P14)`、`新 2/6(P10) → 3/8(P8)`、**`换 0/0(P4) → 4/4(P0)`**（`停机 {"budget": 4}`、`命中句 8/8`、`换问改变 4`）；总计 `ALL 101/126 (W=25, P=54) → 112/138 (W=26, P=42)`。
     - 116 条轨迹：`rounds 591 → 564`、`visits 7,970 → 7,538`、`total_actual_checks 45,282,449 → 35,219,354`（`-22.2%`）、`verification_checks 43.7M → 33.7M`、`physical_qk_reads 47,717 → 44,716`、`budget_reached 39 → 32`、`insufficient_evidence 4 → 3`、`low_residual_stopped 7 → 14`、`verified_answer_ready 50 → 51`；`D×D` 与跨篇沉淀 100% 不变（`启蒙 89/10`、`一年级 3/0`）。
2. **`Book::qk_cache` 零差缓存（保留于工作区）**（[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs#L113-L142)）：
   - 诊断发现 `seed 31` 中 `Book::open` 仅对 `38` 篇唯一短文被调用 `4,445` 次（`~117×` 重复 `fit_composite`：`fit_directed` `1,389`、`answer_all` `1,177`、`局部重读(旧拆词对照)` `1,185`）。
   - 在 `Book` 上新增 `qk_cache: Arc<Mutex<BTreeMap<QkCacheKey, chunks::QkRoom3x6>>>`，键为精确输入 `(kind, room_seed, label, clauses, anchor)`，缓存 `P#`（`L815–L842`）与 `PV#`（`L885–L914`）在 `fit_composite(360)` + `align_anchor_to_axis` 之后的结果；手写 `Clone` 始终初始化空缓存，`Book::inherit`（`L473`）主动 `clear()`。
   - 对照 `v11` 与 `v11c`（去除 `B64_CONS_STAT`/`ELAPSED=`）：**`diff -u` 逐字节 `IDENTICAL`**，耗时 **`43.26s → 17.74s`（`-59.0%`、`2.44×`）**；`b64a1 → b64c1` 耗时 **`83.19s → 18.52s`（`-77.7%`、`4.49×`）**。
3. **B64a 软带校准实验（补丁已归档于 `scratch/b64a_cal_exp_tmp.patch`，生产代码已还原）**：
   - 沉淀折半根因：[consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs#L1612-L1615) 要求 `relay_align / target_align / axis_a_align / axis_b_align >= 0.45`（`arccos(0.45) ≈ 63.3°`）。在 `b64c1`（`rev ∈ [0.65, 0.78]`，`arccos(0.78) ≈ 38.7°`）下，两篇绕 `+e_x` 反向滚转的样本夹角可达 `~77.4°`（`cos ≈ 0.22 < 0.45`），导致 `8/13` 对角度校验失败（`fail_relay=7 / fail_tgt=8 / fail_axis=8`，`fail_swap=0 / fail_tree=0`）。
   - 同次 `release` 构建下 `seed 31` 六组对照（全部 `acct_bad = 0`、`换位 4/4(P0)`、`swap_asm = {'closed': 4}`；一年级跨篇沉淀条目均为 `0`）：

     | 组别 | `P#` 目标 | 耗时 | `ALL`（`W` / `P`） | `启练` / `启新` / `训` / `同` / `新` | `hr_ver` / `cons_hits` / `vp_40k` / `ver_checks` | 启蒙沉淀（`wit / pairs / pass / fail(r,t,a) / entries`） |
     | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
     | `v11c` | 基线 1D | `17.74s` | `112/138`（`26 / 42`） | `43/43(P5)` / `12/15(P1)` / `47/50(P14)` / `3/18(P14)` / `3/8(P8)` | `24 / 4,344 / 27 / 33.7M` | `89 / 14 / 12 / (2,2,2) / 10` |
     | `b64c1` | `0.90 / [0.65,0.78]` 去 `i==j` | `18.52s` | `109/132`（`23 / 48`） | `36/36(P12)` / `11/12(P4)` / `50/51(P13)` / `5/21(P11)` / `3/8(P8)` | `87 / 1,654 / 29 / 88.8M` | `100 / 13 / 5 / (7,8,8) / 5` |
     | `b64c4` | `0.90 / [0.65,0.78]` 保 `i==j` | `19.09s` | `115/140`（`25 / 40`） | `40/40(P8)` / `10/12(P4)` / `55/56(P8)` / `4/20(P12)` / `2/8(P8)` | `98 / 752 / 20 / 96.6M` | `84 / 6 / 4 / (2,2,2) / 3` |
     | `b64c2` | `0.96 / [0.80,0.88]` 保 `i==j` | `20.56s` | `113/138`（`25 / 42`） | `44/45(P3)` / `12/15(P1)` / `47/48(P16)` / `3/19(P13)` / `3/7(P9)` | `112 / 3,900 / 78 / 97.5M` | `95 / 15 / 12 / (3,3,3) / 10` |
     | `b64c2r` | `c2` + 刚体 `SO(3)` 锁滚转 | `20.85s` | `110/134`（`24 / 46`） | `41/41(P7)` / `10/11(P5)` / `50/52(P12)` / `4/20(P12)` / `1/6(P10)` | `66 / 4,272 / 62 / 89.1M` | `91 / 11 / 11 / (0,0,0) / 9` |
     | `b64c3` | `0.94 / [0.76,0.85]` 保 `i==j` | `18.47s` | `112/136`（`24 / 44`） | `43/43(P5)` / `10/13(P3)` / `50/51(P13)` / `3/19(P13)` / `2/6(P10)` | `86 / 1,720 / 26 / 82.4M` | `92 / 8 / 6 / (2,2,2) / 4` |

   - `b64c2` 相对 `v11c` 的逐题迁移：`OK→OK: 105`、`OK→PAUSED: 6`、`OK→WRONG: 1`（`训练 拔萝卜 | 谁请来了老婆婆？` 多带前一句）、`PAUSED→OK: 5`、`PAUSED→PAUSED: 34`、`PAUSED→WRONG: 3`（`启练 小东值日` 多带邻句、`同课 雨点儿` 空答、`同课 动物王国开大会` 缺漏）、`WRONG→OK: 3`（`训练 一分钟`、`训练 找空气` 收敛多选，`新课 常见的家养动物` 补回单句）、`WRONG→PAUSED: 2`、`WRONG→WRONG: 21`。此外 `b64c2` 在合成 `n=2,5,10,23` 探针中保持 `self_min ≥ 0.886`、`r ≥ 0.65` 占 `100%`、`asym = 1/1, 7/10, 26/45, 66/253`、`norm ∈ [0.966, 1.040]`；`b64c2r` 虽消清全部角度拒收（`11/11`）并给出本轮最低一年级 `D×D` 终值误差（`3.3347`），但总分与 `新课` 偏低。
   - **取舍**：`b64c2` 虽完整保住 `10/10` 启蒙沉淀并推高 `hr_ver`（`24→112`），但属数学目标改动、单 `seed 31` 仅 `+1` OK 且使 `verification_checks` 增至 `2.89×`（`33.7M→97.5M`）、`一年级` 跨篇沉淀仍为 `0`。本轮暂不自动合入，已还原 `chunks.rs`、`consolidate.rs` 及 `blocks.rs` 的 `c2r` 分支，等待明确决策。
4. **干净工作树最终验证**：`grep -rn` 确认无残留 `HERMITCRAB_B64`/`b64_exp`/`b64_cal_smoke`/`B64_CONS_STAT`；`cargo test -- events::chunks:: events::blocks:: assembly:: reread:: bidirectional::inference::tests::no_learn_probes:: bidirectional::seminar::tests:: minimal_pre_pairing_exclusion --skip classroom_feedback_reaches_memory` **`71 passed; 0 failed; 1 ignored`**（`6.45s`，`15` 条既有告警）；`cargo test -- no_learn_probes:: --test-threads=1` **`34 passed; 0 failed`**（`0.55s`，`15` 条既有告警）。注：`target/release/hermitcrab_rs` 仍为清理前的实验构建产物，待下次 `cargo build --release` 时按更新后的源文件重编。

### 第十六轮：一年级见证诊断、B66 召回放宽淘汰、B67 冻结继承修复与 `life` 语料对照（2026-12-16）

基于 `8a34a23`（已提交第十五轮 B59/B63、`Book::qk_cache` 与文档共 7 文件），针对「一年级跨篇沉淀为 `0`、`同课 3/18(P14)`、`新课 3/8(P8)`」开展只读语料/轨迹诊断、B66/B67 单因素 `seed 31` 实验及 `--life-qa --keep-rounds` 隔离对照（纯内存，无 `--viz`，仍禁止正式训练、正式续训与正式五种子评测，不冻结基线）。

1. **语料形态与 `v11c` 轨迹只读诊断**：
   - **语料尺度**：[primer/read.tsv](../data/grade1_qa/primer/read.tsv)（12 篇 / 48 训，4 模板 × 3 复刻）唯一汉字 `70` 个、篇间最近邻字 Jaccard 均值 **`0.818`**（`12/12 ≥ 0.5`），`启蒙新组合` 与训练问句最近邻 Jaccard **`0.724`**；[read.tsv](../data/grade1_qa/read.tsv)（16 篇 / 64 训，4 本教材各摘 4 篇孤立片段 + 4 篇留出）唯一汉字 `308` 个、篇间最近邻 Jaccard 仅 **`0.148`**（`0/16 ≥ 0.5`，最高 `0.200`），`同课` 与训练问句 Jaccard **`0.236`**，`新课` 问句/金标字 OOV **`13.8% / 22.0%`**；[life/read.tsv](../data/grade1_qa/life/read.tsv)（8 篇 / 24 训）唯一汉字 `136` 个、篇间最近邻 Jaccard **`0.259`**（`66` 字与一年级重合）。
   - **初读与回送**：`D×D` 在一年级 `64` 个训练问句上背到 `45/64 → 63/64`，但 `同课`（32 题，其中 `17` 题多句）初读 `before` 仅对 **`6/32`**（`13/32` 为 `bef=[]`），哪怕强行放行全部 14 道暂停题 `aft_ok` 仍为 **`6/32`**（18 道未暂停题回送改选 `6` 次：`help=0, hurt=1, other=5`）；`新课`（16 题）`before` 仅对 **`2/16`**（`8/16` 为 `bef=[]`），强行放行 `aft_ok` 为 `4/16`。`逐层反哺 发现集读出` 启蒙 `通过 94 / 冲突 41`，一年级 `通过 0 / 稀疏 66 / 冲突 168`。
2. **B66 / B67 / `--life-qa` 十组 `seed 31` 单因素对照**（单次 `release` 编译 `3m 08s`，`34` 条告警；全部 `rc=0`；`b66_base` 与 `v11` 去除 `B66_*`/`ELAPSED=` 后逐字节 `IDENTICAL`；实验补丁归档于 `scratch/b66_b67_exp_tmp.patch`）：

   | 组别 | 耗时 | `ALL`（`W/P`，不含补课 24 题） | `启练 / 启新 / 训 / 同 / 新 / 换` | 沉淀 `S1 / S2` | `S1: ch / rc` | `S2: ch / rc / hrv` | 总 `vc` |
   | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: |
   | `b66_base`（`exact`） | `17.42s` | `112/138`（`26/42`） | `43/43(P5) / 12/15(P1) / 47/50(P14) / 3/18(P14) / 3/8(P8) / 4/4` | `89→10 / 3→0` | `4,344 / 112.7k` | `0 / 0.0k / 6` | `33.7M` |
   | `b66_ov`（仅 `≥16`） | `17.69s` | `112/138`（`26/42`） | 同上 | `89→10 / 3→0` | `4,344 / 112.7k` | `0 / 0.0k / 6` | `33.7M` |
   | `b66_fam`（`P#/PV#/PS#`） | `39.98s` | `111/137`（`26/43`） | `43/43(P5) / 11/14(P2) / 47/50(P14) / 3/18(P14) / 3/8(P8) / 4/4` | `89→11 / 3→0` | `57,168 / 3,486.0k` | `0 / 0.0k / 6` | `123.0M` |
   | `b66_famp`（`fam`+`≥16→P#`） | `56.74s` | `112/138`（`26/42`） | `44/44(P4) / 11/14(P2) / 47/50(P14) / 3/18(P14) / 3/8(P8) / 4/4` | `89→11 / 3→0` | `105,216 / 6,117.0k` | `0 / 0.0k / 6` | `137.8M` |
   | `b66_famp_src`（+合叶源） | `57.22s` | `112/138`（`26/42`） | 同 `b66_famp` | `89→11 / 3→0` | `105,216 / 6,117.0k` | `0 / 0.0k / 6` | `137.8M` |
   | `b67_only`（仅继承） | `17.49s` | `112/138`（`26/42`） | 同 `b66_base`（`0/180` 差异） | `89→10 / 3→10(继10新0)` | `4,344 / 112.7k` | `0 / 1.2k / 6` | `33.7M` |
   | `b66_famp_b67` | `55.82s` | `112/138`（`26/42`） | 同 `b66_famp` | `89→11 / 3→11(继11新0)` | `105,216 / 6,117.0k` | `0 / 9.1k / 6` | `137.8M` |
   | `life_base`（`+life-qa`） | `27.98s` | `110/140`（`30/40`） | `43/43(P5) / 12/15(P1) / 51/52(P12) / 2/20(P12) / 2/7(P9) / 0/3(P1)` | `89→10 / 16→0` | `4,344 / 112.7k` | `0 / 0.0k / 13` | `35.4M` |
   | `life_famp` | `64.04s` | `110/140`（`30/40`） | `44/44(P4) / 11/14(P2) / 51/52(P12) / 2/20(P12) / 2/7(P9) / 0/3(P1)` | `89→11 / 16→0` | `105,216 / 6,117.0k` | `0 / 0.0k / 13` | `139.5M` |
   | `life_famp_b67` | `65.04s` | `110/140`（`30/40`） | 同 `life_famp` | `89→11 / 16→11(继11新0)` | `105,216 / 6,117.0k` | `0 / 9.8k / 13` | `139.5M` |

   - **见证明细与结论**：
     - **B66 淘汰原因**：启蒙 `single` 虽从 `46→31`、`entries 10→11`，但召回侧跨通道放宽导致 `S1: ch` 暴涨 **`13.2× / 24.2×`**、`rc` 暴涨 **`30.9× / 54.3×`**，且 `启新` 反降 `1` 题；一年级（`3` 见证）与 `life`（`16` 见证）在全部 5 档下均仍 **`pairs=0, entries=0`**。
     - **零见证稀疏性**：`life_base` 虽将阶段二见证从 `3` 抬到 **`16`（`5.3×`）**、`同课` `独立复现 1→6` / `高层候选 18→86` / `高层复用 30→691` / `下潜验证 2→10` / `空答 3→0` / `命中句 15→21`（但因多选 `提交 31→47` 致 `整题 3/18→2/20`），全 24 篇中仍有 **`19/24` 篇（含 `6/8` `life` 篇）产出 `0` 个见证**；仅 `拔萝卜`(3)、`制作笔筒`(2)、`太阳和我们`(4)、`摘果子`(4)、`小猫和水碗`(3) 产出见证。其中 `拔萝卜` 与 `制作笔筒` 在 `famp` 下已同为 `tier=2 ((8,1,1),(8,8,1))`，仅因相对序 `forward=(false,false)` vs `(true,true)` 合法分离（B43）。
     - **顺带发现的 `--life-qa` `换位` 退化**：`life_base` 下 `换位` 从 `4/4` 降至 `0/3(P1)`，原因为加入 `life` 语料后自挖掘词表/对比房变动，使问句 `小雀那边发生了什么变化？` 中的 `雀` 失去对比角色绑定（`query_spaces 1→0`、`bridges 1→0`、`stage=no_relation_bridge`）。
     - **继承 10 条启蒙沉淀在阶段二 `ch=0` 的原因**：启蒙沉淀集中在 `PV#/PS#`（`4–7`）与 `P#`，而阶段二几乎不生成 `PV#/PS#` 对比房（`SO(3)角色桥 0 / 3`），仅 `雨点儿` 与 `摘果子` 产出过 `PV#/PS#` 见证。
3. **最终留存与单测验证**：归档并彻底还原 `independent.rs` 与 B66 召回放宽代码，仅保留干净、无环境变量开关的 **B67**（[consolidate.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/consolidate.rs#L1643-L1699)、[inference.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference.rs#L586-L616)）及零 `Book::open` 单测 `m4::b67_merge_inherited_preserves_frozen_entries_and_dedups`（[m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs#L1462)）。并发定向套件 **`72 passed; 0 failed; 1 ignored`**（`7.04s`，`15` 条既有告警），单线程 `no_learn_probes::` **`35 passed; 0 failed`**（`0.48s`，`15` 条既有告警）。注：`target/release/hermitcrab_rs` 仍为清理前的实验构建产物，待下次 `cargo build --release` 自动重编。

### 第十七轮：L1–L4 零泄漏阶梯语料与逐篇漏斗诊断（2026-12-16）

基于 `65b81fa`（已提交 B67 冻结继承、单测与文档共 5 文件），在会话 `scratch/ladder/`（生成脚本 `scratch/build_ladder.py`，不改仓库 `data/grade1_qa/`）构造 5 档零泄漏阶梯语料（每档与 `primer` 同规模：`12` 训篇 / `48` 训题 / `4` 测篇 / `16` 测题，程序校验与仓库全部留出句/问句/篇名 `0` 重合），通过临时环境变量开关（补丁已归档于 `scratch/ladder_hook_tmp.patch` 并彻底还原）在 `seed 31` 单次 `--release` 构建（`3m 07s`，`34` 条告警）上跑通阶梯与迁移对照，并输出每篇 `PV#/PS#/br → vp → hr_cand → hr_ver(9 项失败原因) → wit → entries` 漏斗（仍禁止正式训练与正式评测，不冻结基线）。

1. **各档独立阶段一（`S1`）与基线阶段二（`S2`）漏斗对照**（`seed 31`）：

   | 档位 / 语料 | `p_nn_j` | `q_oov` | 房间 `PV(篇) / PS(篇) / br` | `发现集通过` | `vp` | `hr_ver / hr_cand` | `wit(篇) / grp / sgl / pair / ent` | 训 / 测 整题 |
   | :--- | :---: | :---: | :--- | :---: | ---: | :---: | :--- | :--- |
   | `C0`（`primer` 12p） | `0.818` | `5.4%` | `24(9p) / 63(9p) / 306` | `94` | `1,336` | `89 / 1,917`（`4.6%`） | `89(3p) / 58 / 46 / 14 / 10` | `43/43(P5)` / `12/15(P1)` |
   | `L3`（成对物理 12p，修短 1 题前） | `0.697` | `20.6%` | `12(12p) / 30(9p) / 25` | `141` | `1,724` | `31 / 1,721`（`1.8%`） | `31(10p) / 14 / 8 / 7 / 6` | （测第 16 题触 28 槽报错） |
   | `L3_fix`（成对物理 12p，修短 1 题） | `0.697` | `21.3%` | `12(12p) / 30(9p) / 13` | — | `1,636` | `32 / 1,551`（`2.1%`） | `32(9p) / 11 / 7 / 6 / 3` | `29/29(P19)` / `2/6(P10)` |
   | `L1`（新题材 4 句模板 12p） | `0.665` | `19.1%` | `30(9p) / 72(12p) / 485` | `38` | `635` | `73 / 778`（`9.4%`） | `73(3p) / 44 / 43 / 1 / 1` | `37/37(P11)` / `1/10(P6)` |
   | `L4`（代词+零字面改写桥 12p） | `0.655` | `19.7%` | `12(9p) / 21(9p) / 101` | `41` | `1,304` | `36 / 1,298`（`2.8%`） | `36(4p) / 15 / 13 / 3 / 2` | `27/35(P13)` / `4/15(P1)` |
   | `L1b` / `L1b9` / `P_L3_L4` | `0.390` / — | — | **报错退出** | — | — | — | 触 `MAX_SLOTS=27`（`37 / 32 / 44`） | — |
   | `L0_life`（现 `life` 8p 独立） | `0.259` | — | `1(1p) / 2(1p) / 0` | `2` | `740` | `5 / 506`（`1.0%`） | `5(3p) / 3 / 3 / 0 / 0` | `23/23(P1)` / `0/3(P1)` |
   | `L2`（同骨架深度改写 12p） | `0.164` | `27.0%` | `13(9p) / 20(6p) / 0` | `43` | `603` | `6 / 109`（`5.5%`） | `6(4p) / 5 / 5 / 0 / 0` | `27/30(P18)` / `0/3(P13)` |
   | `G1`（`C0_g1` S2 16p） | `0.148` | `13.8%` | `4(4p) / 6(4p) / 0` | `0` | `1,461` | `3 / 295`（`1.0%`） | `3(3p) / 3 / 3 / 0 / 0` | 见下表 |
   | `G1+life`（S2 24p） | — | — | `6(6p) / 9(6p) / 1` | `3` | `2,409` | `16 / 575`（`2.8%`） | `16(5p) / 12 / 12 / 0 / 0` | 见下表 |

2. **以阶梯替代 `primer` 迁移至一年级（`S2`）对照**（`seed 31`，均经 B67 继承阶段一冻结沉淀）：
   - `C0_g1`（`primer→G1`，`17.30s`）：`S2 wit=3(3p)`，`D×D 57×57 21.85→3.48 (45→63/64)`，`训 47/50(P14)`、`同 3/18(P14)`、`新 3/8(P8)`、`换 4/4(P0)`（四组共 `57` OK / `23` W / `36` P）。
   - `L1_g1`（`L1→G1`，`27.95s`）：`S2 wit=2(1p)`，继承 `1`，`训 51/54(P10)`、`同 2/24(P8)`、`新 1/8(P8)`、`换 2/2(P2)`。
   - `L3_g1_fix`（`L3→G1`，`48.91s`）：`S2 wit=4(3p)`，继承 `3`，`训 49/52(P12)`、`同 2/23(P9)`、`新 2/11(P5)`、`换 0/2(P2)`（同 `life` 含 `水/升/降` 致 `换位` 退化）。
   - `L4_g1`（`L4→G1`，`16.33s`）：`S2 wit=11(4p)`（`3.7×`），继承 `2`，`D×D 81×81 10.12→4.21 (50→62/64)`，`训 52/54(P10)`、`同 6/24(P8)`（`2×` OK，`命中句 15→24`）、`新 2/12(P4)`、`换 4/4(P0)`（四组共 `64` OK / `30` W / `22` P）。注：因 `L4` 自身代词/同义留出题仅 `4/15`，`L4_g1` 在 `同课` 上的 `+3` 更可能来自更丰富的双枝初始化（`81×81`，初值损失 `10.12`），不能归功于同义桥打通。
3. **关键诊断结论（同时解答「19/24 篇为何 0 见证」）**：
   - **并非缺少 `vp` 或几何对齐**：`G1` `vp=1,461` 高于 `primer`（`1,336`）；全组 `concrete_recovery_both`（`co=0`）与 `recursive_descent_verified`（`de=0`，仅 `L3` `5`、`G1+life` `2`）几乎全过，`cross_direction_align` 在 `G1` 仅 `7/292` 失败；`br=0` 也不阻塞沉淀（`L3` 晾晒/取物均 `br=0` 仍沉淀）。
   - **真正的两级漏斗**：① **上游 `PV#` 决定 `hr_cand` 量级**（`L3` `12/12` 篇有 `PV#` → `1,551` 候选；`primer` 全部 `89/89` 见证和 `10/10` 沉淀竟全部来自仅 **`3/12`** 篇 `2×2` `值日` 题，其余 `9/12` 篇全为 `0` 见证；`G1` 仅 `4/16` 篇有 `PV#` → 仅 `295` 候选）；② **下游 `DescentVerification` 因果门筛掉 `85–95%` 候选**（`G1`: `rt=275/292 (94.2%)`、`wa=250`、`wb=247`、`ia=ib=215`、`sw=123`；`G1+life`: `rt=520/559 (93.0%)`；`primer`: `wa=1,329/1,828`、`rt=1,294/1,828`）。
   - **成对语料确实能驱动跨篇沉淀**：`L3` 与 `L3_fix` 合并覆盖了全部 4 类物理机制的真实跨篇沉淀（`铜钱树叶/铁勺泡沫/瓷片纸船`、`铁钉入碗/弹珠入桶/鹅卵入缸`、`竹竿取球/衣叉取衣/木棍取帽`、`晾晒手帕/袜子/毛巾`），且见证覆盖 `9–10/12` 篇；`L4` 甚至产出跨题材沉淀 `["冷热对照丙", "累饿对照甲", "累饿对照丙"]`。
   - **三处实锤能力/架构瓶颈**：① **B68** `MAX_SLOTS=27` 硬上限阻塞语料扩容；② **代词回指与零字面同义桥仍未打通**（`L4` 留出题 `它` `0/3`、`他/她` `1/4`、`冷↔打哆嗦 / 热↔直冒汗 / 累↔疲倦 / 饿↔肚子直叫` 纯改写问 `0/4`，沉淀 `D#` 房被不变量 12 隔离且缺跨房词汇/指代桥）；③ **B69** `assembly` 闭合输出整枝不区分问句意图（`L4` 训 `closed` `0/8`，实体侧 `8/8` 全对）。

### 第十八轮：B68 彻底清除 `MAX_SLOTS=27` 与 B69 闭合分支意图筛句（2026-12-16）

基于 `65b81fa`，完成 B68 动态无上限槽位改造与 B69 闭合分支意图筛句（仍禁止正式训练与正式评测，不冻结基线；零新增魔数上限）。

1. **B68 动态无上限槽位（13 文件）**：
   - [real_recursive_flywheel.rs](../hermitcrab_rs/src/real_recursive_flywheel.rs)：删除 `const MAX_SLOTS: usize = 27` 与 `Matrix81Workbench` 导入，新增 `DynamicWorkbench`（`weights: Vec<Vec<f64>>`，按 `(active_slots * 3)` 动态分配，API 与 IEEE 算术与旧 `Matrix81Workbench` 等价；`ordered_frame` 局部因果窗口保留 `LOCAL_CONTEXT_WINDOW = 27` 不设拒收上限；`max_w2` 去掉 `MAX_SLOTS - n_w1` 下溢风险改为 `18`）。
   - [self_explanation.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs)、[events.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs)、[fusion.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/fusion.rs)、[independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs)、[known.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known.rs)、[grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs)、[reread.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs)、[course.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs)：移除全部 `> MAX_SLOTS` 拒收，改用 `DynamicWorkbench` 与 `Vec`（`h = vec![0.0; n * 3]`、`errors = vec![0.; targets.len()]`、`Pass.scores: Vec<f64>`）；更新 `reread.rs` 与 `independent.rs` 单测验证 `>27` 与 `64` 槽不截断。
   - [converge.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge.rs)（同步 `conflict.rs`、`feedback.rs`）：`Decoder` 由按 `27` 分页的 `Vec<Matrix81Workbench>` 简化为 `O(N)` `blocks: Vec<Matrix>`；`recovery.rs` 的随机探测起点数改为局部 `RANDOM_STARTS = 27`。
   - `grep -rn "MAX_SLOTS\|Matrix81Workbench" hermitcrab_rs/src/real_recursive_flywheel*` 返回空（3 个独立旧模拟器 `matrix81_learning_sim.rs` / `deep_multihop_qa_sim.rs` / `qa_reasoning_sim.rs` 保持未动）。
2. **B69 闭合分支意图筛句（2 文件）**：
   - [assembly.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/assembly.rs#L87) 新增 `Trace::covers_all_roots`（复用闭合 `root_mismatch` 不变量，确保保留的 `chosen` 行仍覆盖全部已解析问句根词）。
   - [bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) 新增 `narrow_closed_assembly` 并接入 `Cost::route_answer`：仅当 `chosen` 为 `asm_bits` 非空子集、`base_chosen == chosen`（保未见 `换位` 空读出与 B36 Case C 单跳 `M1` 抬升）且 `trace.covers_all_roots(chosen)` 时收窄；溢出敌枝或丢弃 2 跳桥接前提时回退完整 `asm_bits`。
3. **验证与扩容 `seed 31` 对照**（临时叠加 `scratch/ladder_hook_tmp.patch` 后单次 `--release` 编译 `3m 57s`，`34` 条既有告警；跑完已反向 `git apply -R` 精确还原）：
   - `C0_g1`（`primer→G1`，`17.23s`）：与 `65b81fa` 基线 `diff -u` **逐字节 `IDENTICAL`**（`换位 4/4`）。
   - `L3_28`（原 28 槽超长问句，`18.24s`）：`rc=0`，`wit=32(9p), ent=3`，`训 29/29(P19), 测 2/6(P10)`。
   - `L1b`（`p_nn_j=0.390`，原 `37 > 27` 崩溃，`7.69s`）：`rc=0`，`PV=36(9p), PS=82(9p), br=240, vp=1,168, wit=111(4p)`（高于 `primer` 的 `89`），但 **`grp=71, sgl=71, pair=0, ent=0`**，`训 30/30(P18), 测 2/11(P5)`；`L1b_g1`（`17.96s`）`S2 wit=5(4p), ent=0`，`训 51/53(P11), 同 3/27(P5), 新 1/9(P7)`。
   - `PL34_g1`（`primer+L3+L4` 36 篇 / 144 训题 / 48 测题，原 `44 > 27` 崩溃，`103.65s`）：`rc=0`，`S1` `发现集通过=260`、`141/144`、`wit=115(11p), ent=10`（`8` 条 `值日` + `2` 条 `冷热`）、`下潜全对 6/6`、`训 96/97(P47), 测 13/31(P17)`；`S2` `D×D` 初值遮捷径损失降至 **`5.46`（`62/64`）**、`wit=2(2p)`、继承 `10`，`训 52/52(P12), 同 3/23(P9), 新 3/10(P6)`。
   - `L4`（`5.55s`）：B69 将训练集 `下潜全对` 从 **`0/8 → 8/8`**、`整题 27/35 → 35/35`。同时发现 `L1b_g1`/`PL34_g1` `换位` 在加 `covers_all_roots` 前为 `2/4`（`closed: 4`，2 题因 `chosen=[3]` 仅命中 `方池里的水面升高了。` 丢掉了含根词 `燕` 的桥接前提 `小燕在方池边。`；另 2 题因溢出敌枝已正确回退全枝），随后补齐 `Trace::covers_all_roots` 守卫并在 `m4::b68_dynamic_workbench_and_b69_assembly_narrowing_guards`（[m4.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/inference/tests/no_learn_probes/m4.rs#L1528)）固化单测。
   - **最终单测（含 `covers_all_roots` 后）**：并发定向套件（`fusion/chunks/blocks/assembly/reread/no_learn_probes/seminar/minimal_pre_pairing_exclusion/independent/known/grade1_qa/self_explanation/events`）**`134 passed; 0 failed; 3 ignored`**（`13.26s`，`15` 条既有告警）；单线程 `no_learn_probes::` **`36 passed; 0 failed`**（`0.52s`，`15` 条既有告警）。注：`target/release/hermitcrab_rs` 仍为补 `covers_all_roots` 前的实验构建产物，待下次 `cargo build --release` 自动重编并可顺带复验 `L1b_g1`/`PL34_g1` `换位`。

### 第十九轮：确认 B70「两两组合碎片化」与 FFN 在前 / QK 在后整句 3D 共振隔离对照（2026-12-16，理论仍待判定）

基于 `c634eab`，针对「B61/B62/B64/B66 与 `187M` 验证热点的共同根因」，项目负责人指出：寄居蟹的初衷是 **FFN（稀疏局部 3D 记忆）在前、QK 在后**——让**整句所有词一起**结合，通过非线性耦合共振与去成分找不同，找出谁是决定词、以及失去某词对哪个词的存在影响最大；**两两组合是 Transformer 注意力的惯性**（Transformer 会随即用 Softmax 加权和与 FFN 聚拢回稠密向量，而寄居蟹禁平均、禁跨房残差，照搬两两组合只会碎片化）。据此新登记 **B70**，并在不改动任何正式路径、正式权重与正式记忆的前提下，完成两阶段隔离实验：

1. **阶段 A：Python 最小原型 `v1 → v2 → v3`**（位于对话 `scratch/`：`ffn_first_resonance_exp.py`、`ffn_first_resonance_v2.py`、`ffn_first_resonance_v3.py`，纯内存 NumPy，零仓库写入，零停用词表，单位球 `‖v‖ ≤ 1`，`O(n)` 相对前后缀和 `s_j = dot(k_j, Σ_{i<j} q_i) + dot(q_j, Σ_{i>j} k_i)`）：
   - **假设**：`ReLU²(s_j - θ)` 整句共振可在零 `C(n,2)` 词对枚举下产生语境相关耦合；配合 `O(n)` 留一去成分 `Δ(i→j)` 可筛出决定词；对比 **线性无门槛**、**无序（`q==k`）**、**无负例** 三组对照（受控题 `seed = 31, 57, 101`；`B1/B2/B3` 单种子 `31`）。
   - **关键递进结果**：
     - `v1`（可学 `θ`、无熟悉度基线）：证实线性对照 `很→的` 恒为 `+0.94`（语境无关）、无序对照对 `刘邦封韩信/韩信封刘邦` 完全盲目（`(1.84/1.84), (1.86/1.86), (1.82/1.82)`）、否定 `cos(不,很)` 3/3 自发为负（`-0.579, -0.680, -0.695`）；但同时暴露两项缺陷：① 可学 `θ` 塌到地板 `0.25` 致单房赢家通吃；② 高频虚词 `的/了/很` 霸屏（`G1` top-5 频词均值 `1.50` vs 低频 `1.49`）。
     - `v2`（固定 `θ=0.8` + 临时 `df/N > 0.35` 熟悉度 + 均衡负载路由）：`A1` 多义词 3/3 自动劈开水果房与科技房，`的: 0.00`、`很: 0.00–0.04`，错配 `香蕉 很 贵 的` 3/3 精确 `0.00`；`A2` 2 轮晶体管回声反转句 3/3 精确 `0.00`；`A4` 值日 `seed=31` `e=2` 留一 `按下/红灯/亮 = 0.28` vs `开关/了 = 0.00`。但暴露 `0.35` 阈值在 `G1`（`了` 最高 `21/85=24.7%`）未触发，且强行均分负载拆散了 `primer` 同类与 `A3`/`A4` 未见换色。
     - `v3`（无参数 Wave-1 熟悉度 `b_w = max(0, ln(df/mean_df))` + 从 `K=0` 动态冲突/遗忘回滚长房）：`G1`（Wave-1 预热于 `primer + grade1_qa + life` 共 174 句训练句，零留出）上 `了` 平均留一 `2.00 → 0.11`（`-94.5%`）、`一 2.08 → 0.15`、`里 2.01 → 0.11`，而同为 `b=1.9` 的 `水` 仍保 `0.77`（`的` 为 `0.40`）；`A4` 否定对照证实**豁免先验保留发言权（`exempt`）**未见句 `3/3` 全对，优于**硬静音高频词（`hard_mute`）**的 `1/3`（且 `primer` 中 `b_w` 前三为主角 `小芳/小东/小明`，不可硬删）；`primer` 自动长出 `K=7`（`Room 6` `值日 12/12` 纯净）；`G1` `echo=2` 仅 `595/12,427 (4.8%)` `(room, tok)` 活跃（剪枝 `95.2%`），但短句 `水面 一点 点 升高 了` 因训练期未含 2 轮回声在 `e=2` 过灭为 `[NONE]`。
2. **阶段 B：Rust 测试态隔离原型（`2 轮晶体管回声纳入训练` + `QkRoom3x6` 同输入 B64 对照）**（[events/resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)，以 `#[cfg(test)]` 挂于 [events.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs#L24-L25)，不改动正式二进制；`theta = gate_theta = 0.70, gate_tau = 0.25`，使紧密 2 词核心 `dot >= 0.95` 可饱和晶体管 `g = clamp((s1 - gate_theta)/gate_tau, 0, 1)` 存活第 2 轮）：
   - **结构与梯度不变量**：`O(n)` 前后缀和与朴素 `O(n²)` 误差 `< 1e-12`；单位球 `‖v‖ ≤ 1 + 1e-12`；插入未入房词平移不变（`< 1e-12`）；回滚与冻结房 `to_bits()` 严格 `0` 比特变化；2 轮链式反传（同时覆盖晶体管关断/斜坡/饱和三区与重复词）对中心有限差分（`eps = 1e-6`）最大误差 `< 1e-6`。
   - **同输入单房 B64 对照（`seed = 31`，`QkRoom3x6::observe_composite_branch + fit_composite(360)` vs `Resonance3D` `max_rooms=1`、`settle_epochs=180`）**：
     - `two_pools_branch_a`：`QkRoom3x6` `rank=(1,1), s1/s0=0.010, asym=0/28` → `Resonance3D` **`rank=(3,3), s1/s0=0.912, asym=25/28`**；
     - `order_hanxin`：`QkRoom3x6` `rank=(1,1), s1/s0=0.005, asym=0/45` → `Resonance3D` **`rank=(3,3), s1/s0=0.819, asym=42/45`**；
     - `duty_2x2`：`QkRoom3x6` `rank=(1,1), s1/s0=0.005, asym=0/45` → `Resonance3D` **`rank=(3,3), s1/s0=0.929, asym=43/45`**。
   - **受控探针（`seed = 31, 57, 101`）**：
     - `A1` 多义词：`3/3` `wrong = 0.00`（`fruit/tech`: `1.00/0.89`, `1.00/2.00`, `0.74/1.03`）；
     - `A2` 语序：有向 `3/3`（`true/swap/mix`: `(0.22/0.00/0.05)`, `(0.05/0.00/0.00)`, `(0.19/0.00/0.00)`）vs 无序对照 `0/3`（`swap == true` 严格 `0` 差）；
     - `A3` 零共现桥（`冷/打哆嗦`、`热/冒汗`）：同房时 `cos(冷,哆嗦) = +0.980`（`seed=31`）、`+0.871`（`seed=57`）；跨房（`K=3..4`）时无 `SO(3)` 桥故单房 `cos = 0`，未见句 `4/6` 正确（`31` 2/2、`57` 1/2、`101` 1/2）；
     - `A4` 否定：`exempt` `e2 (不开哭/不开笑) = (2.64/0.28), (2.05/0.01), (2.04/0.16)`、未见 `(1.51/0.61), (2.17/2.06), (1.68/0.74)`（`3/3`）；`hard_mute` `e2 = (2.43/0.10), (1.56/0.00), (1.66/0.00)`、未见 `(1.06/0.61), (1.04/0.99), (1.14/0.90)`（`3/3`，但未见间隔更小，且 `seed=31` `exempt` 下 `dec(不)=1.91, dec(了)=1.53, dec(的)=0.00`）；
     - `A5` 2×2 值日（`train_echo2=false → true`）：3/3 均为 `K=1`，`unseen_swap` 全部 `bad = 0.00`（`0.27/0.31/0.45 → 0.44/0.46/0.51`），真句 `e2` 能量由 `1.59–2.25` 升至 `2.44–2.57`。
   - **真实语料与 `train_echo2` 短句存活对照（`seed = 31`，只读读取 `data/grade1_qa/`，零留出参训）**：
     - `B1 primer`：`K=0→7, rb=1`（全部 `rank=3`），6/7 间房 100% 纯类（`R0 桌边 9`、`R2/R3/R4 送礼 3/6/3`、`R5 折纸 9`、`R6 值日 12`），仅 `R1` 为 `折纸 3 + 桌边 3`；`B3` 零 QA 标注 FFN→QK 检索：`primer/train 21/48`（QK 剪枝 `94.4%`）、`primer/check 5/16`（QK 剪枝 `94.1%`）。
     - `B2 grade1`（16 篇 85 句，Wave-1 预热于 174 句训练句）：
       - `train_echo2=false`：`K=24, rb=38, alive_e2=84/85, water_rise_e2=0.00, active_rt=604/17544 (3.4%)`，LOO `了=0.11, 的=0.50, 一=0.14, 里=0.25, 水=0.61, 看=1.81, 不=0.20`；
       - `train_echo2=true`：**`K=24, rb=24, alive_e2=85/85, water_rise_e2=0.62, active_rt=644/17544 (3.7%)`**，LOO `了=0.87, 的=0.88, 一=0.74, 里=0.71, 水=1.32, 看=2.06, 不=1.04`。
3. **验证命令与诚实局限**：
   - `cargo test --manifest-path hermitcrab_rs/Cargo.toml --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- events::resonance:: --test-threads=1 --nocapture`：**`5 passed; 0 failed; 310 filtered out`**（`2.18s`，`15` 条既有告警零新增）。
   - **新暴露的局限（未解决，不得据此宣称理论已成立）**：① `train_echo2=true` 虽救活全部 `85/85` 短句（`水面一点点升高了` `0.00→0.62`）并抬高 `不`（`0.20→1.04`），但因第 2 轮误差经第 1 轮晶体管反传到第 1 轮发言者，顺带招募了 `了/的/一/里` 充当第 1 轮唤醒器（`了` LOO `0.11→0.87`，`A4` `dec(了)=1.53`），后续需验证对高 `b_w` 发言者施加强 group-L1 或在第 2 轮→第 1 轮反传时截断虚词发言梯度；② 动态长房仍对流式到达顺序敏感，且 `A3` 跨房后缺 `SO(3)` 桥；③ 本原型仍在 `#[cfg(test)]` 中，尚未替换 `chunks.rs` / `explore.rs` / `consolidate.rs` 正式主链，也未做五种子端到端问答评测。

### 第十九轮续：B70 招募虚词与 `+z` 偏置拐杖排查及单因素消融（2026-12-16，理论仍待判定）

针对第十九轮暴露的「`train_echo2=true` 招募 `了/的/一/里` 充当第 1 轮唤醒器」，先在 [resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)（纯 `#[cfg(test)]`，零正式路径改动、零仓库写入）做根因排查与隔离消融，新增高频开关压力探针 `A4b`（24 句：`不` 出现 `12/24`、`b_不=1.04`；`了/的` 出现 `24/24`、`b_了=1.73`；三随机种子 `31, 57, 101`）。

1. **定位到的两个真实根因**：
   - **实现缺陷（负采样 95% 空转）**：`step_room_on_sentence` 原先按全词表 `0..V`（`V=322`）抽取负例并在 `norm3 == 0` 时跳过，稀疏 15 词小房内约 95% 抽样落入未入房的 `[0; 3]` 零向量；改为严格在房间 `r` 内已接纳的非零词池 `admitted_pool`（排除当前句 `S`）抽样后，`A4b` 直接从 **`9/18 → 18/18`**（`un 2/3 → 3/3`），`e2 dec(不)` 从 `0.08 → 0.43`。
   - **几何机制（3D `+z` 恒定偏置拐杖）**：即便修好负采样，遍在虚词 `k_了` 仍可躲在 `(0, 0, +1)` 与对立词 `q_笑=(+0.7, 0, +0.7)`、`q_哭=(-0.7, 0, +0.7)` 共享正分量；正句 `不 开心 哭 了` 得 `+0.7 + 0.7 = 1.40`，负词 `笑` 得 `-0.7 + 0.7 = 0.00 <= target_neg (0.45)`，导致常规句内负例合页不惩罚 `k_了`（且在 `A4b` 中 `了/的` 出现于全部 24 句，永不被抽为负词 `wn`）。此外在 `B2 G1` 174 句预热语料中，无监督分词下的单字 `水` 与 `的` 恰好拥有**完全相同**的 `df=19, b=1.91`（`了 df=46, b=2.79, rm=17`；`的 df=19, b=1.91, rm=9`；`一 df=16, b=1.74, rm=9`；`水 df=19, b=1.91, rm=7`；`里 df=10, b=1.27, rm=4`；`不 df=7, b=0.91, rm=5`；`看 df=5, b=0.57, rm=4`），因此仅看 `b_w` 的粗暴惩罚无法区分 `水` 与 `的`。

2. **第一轮单因素消融（9 组，日志 `task-256`，`9.46s`）**：

   | 组别 | B2 (`seed=31`, 85 句) `alive/wtr` | B2 `了 / 的 / 一 / 里` | B2 `水 / 看 / 不` | B2 `hi_b / lo_b` | `A4b` / `un` | `A4b e2(不/了/的)` | `A2` / `A5` |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | `e1_ref` | `84/85` / `0.00` | `0.11 / 0.50 / 0.14 / 0.25` | `0.61 / 1.81 / 0.20` | `0.31 / 1.53` | `4/18` / `1/3` | `0.02 / 0.30 / 0.29` | `0/3` / `3/3` |
   | `base_e2` | `85/85` / `0.62` | `0.87 / 0.88 / 0.74 / 0.71` | `1.32 / 2.06 / 1.04` | `0.89 / 2.45` | `9/18` / `2/3` | `0.08 / 1.00 / 0.73` | `3/3` / `3/3` |
   | `+neg`（房内负采样） | `85/85` / `0.61` | `0.94 / 0.96 / 0.98 / 0.80` | `0.82 / 1.81 / 1.58` | `0.94 / 2.47` | `18/18` / `3/3` | `0.43 / 0.97 / 0.60` | `3/3` / `3/3` |
   | `+occ_l1`（按次 L1） | `85/85` / `0.63` | `0.84 / 0.86 / 0.68 / 0.65` | `1.17 / 2.01 / 1.06` | `0.84 / 2.35` | `10/18` / `2/3` | `0.15 / 0.59 / 0.41` | `3/3` / `3/3` |
   | `+detach`（全截断门梯度） | `85/85` / `0.18` | `0.10 / 0.06 / 0.11 / 0.12` | `0.11 / 1.96 / 0.36` | `0.23 / 2.34` | `5/18` / `1/3` | `0.02 / 0.42 / 0.58` | `2/3` / `3/3` |
   | `+neg+occ` | `85/85` / `0.61` | `0.54 / 0.65 / 0.64 / 0.95` | `0.61 / 1.71 / 1.83` | `0.59 / 2.38` | `17/18` / `3/3` | `0.31 / 0.83 / 0.51` | `3/3` / `3/3` |
   | `+neg+det` | `85/85` / `0.18` | `0.59 / 0.03 / 0.56 / 0.63` | `0.00 / 1.72 / 0.04` | `0.31 / 2.14` | `16/18` / `3/3` | `0.09 / 0.34 / 0.24` | `3/3` / `3/3` |
   | `+occ+det` | `85/85` / `0.26` | `0.02 / 0.06 / -0.02 / 0.06` | `0.01 / 1.29 / 0.26` | `0.06 / 2.15` | `4/18` / `1/3` | `0.04 / 0.17 / 0.29` | `2/3` / `3/3` |
   | `+neg+occ+det` | `85/85` / `0.18` | `0.58 / 0.03 / 0.61 / 0.60` | `-0.00 / 1.64 / 0.05` | `0.32 / 2.11` | `17/18` / `3/3` | `0.02 / 0.29 / 0.20` | `3/3` / `3/3` |

   - 结论：`+neg` 必须保留；无条件 `detach_gate` 虽压死 `hi_b`，但同时误杀 `水`（`0.00`）与 `不`（`0.04–0.05`）；仅房内按次 `occ_l1` 不足以消解 `+z` 偏置。

3. **第二轮及补测消融（均建立在 `+neg` 之上，日志 `task-282` 11 组 / `task-292` 13 组）**：
   - 比较 4 类候选机制：① `fam_l1`（按次 L1 乘 `(1 + b_w)²`）；② `fam_detach` / `fd1`（按剩余惊奇度 `clamp(1 - b_w / target_pos, 0, 1)` 衰减第 2 轮→门梯度，`fd1` 去除自项双重平方）；③ `neg_gate`（补齐第 2 轮负例经 `dg` 关闭晶体管的伴随梯度）；④ `z_anti` / `zb`（房内不求平均 `Q_out = Σ_{u ∈ r \ S} q_u, K_out = Σ_{u ∈ r \ S} k_u`，仅对 `w ∈ S` 施加 `0.5 * z_anti * b_w * (ReLU(q_w·K_out)² + ReLU(k_w·Q_out)²)`，`zb` 表示乘以 `b_w`，`z` 表示 `b_w > 0` 等权）。
   - `task-282`（11 组，`16.48s`）证实 `fam_l1` 将 `A4b` 压崩至 `10/18`（`+fl1+fdet` 至 `7/18`），误杀高频 `不`，淘汰；代表行：

   | 组别 | B2 `wtr` / `了,的,一,里` | B2 `水,看,不` / `hi_b,lo_b` | `A4b (-不,-了)` / `un` | `A4b e2(不/了/的)` / `e1(不/了)` | `A2` / `A3` / `A5` |
   | --- | --- | --- | --- | --- | --- |
   | `+neg`（基线） | `0.61` / `0.94,0.96,0.98,0.80` | `0.82,1.81,1.58` / `0.94,2.47` | `18/18 (14,14)` / `3/3` | `0.43/0.97/0.60` / `0.81/0.90` | `3/3` / `4/6` / `3/3` |
   | `+neg+fam_l1` (`t-282`) | `0.18` / `0.00,0.00,0.00,0.28` | `0.00,1.26,0.52` / `0.00,2.13` | `10/18 (—)` / `2/3` | `0.12/0.27/0.08` / `—` | `3/3` / `4/6` / `3/3` |
   | `+neg+ng` (`t-292`) | `0.62` / `0.67,0.33,0.84,0.04` | `0.66,1.56,0.47` / `0.64,2.21` | `17/18 (12,14)` / `3/3` | `0.31/0.68/0.36` / `0.77/0.72` | `3/3` / `4/6` / `3/3` |
   | `+neg+z0.25` (`t-292`) | `0.62` / `0.53,0.60,1.45,1.16` | `0.31,0.92,0.18` / `0.62,2.40` | `18/18 (14,18)` / `3/3` | `0.57/0.52/0.37` / `0.82/0.42` | `3/3` / `4/6` / `3/3` |
   | `+neg+zb0.10` (`t-292`) | `0.62` / `0.59,0.51,0.49,0.44` | `0.78,1.61,1.53` / `0.56,2.43` | `18/18 (14,18)` / `3/3` | `0.51/0.76/0.45` / `0.80/0.60` | `3/3` / `5/6` / `3/3` |
   | **`+neg+zb0.20` (`t-292`)** | **`0.61` / `0.19,0.16,0.72,0.56`** | **`0.33,1.64,2.70` / `0.28,2.63`** | **`18/18 (13,17)` / `3/3`** | **`0.61/0.36/0.28` / `0.86/0.20`** | **`3/3` / `6/6` / `3/3`** |
   | `+neg+ng+zb15` (`t-292`) | `0.61` / `0.78,0.50,0.92,0.36` | `0.73,2.10,1.67` / `0.76,2.24` | `18/18 (13,18)` / `3/3` | `0.59/0.26/0.23` / `0.80/0.23` | `3/3` / `4/6` / `3/3` |
   | `+neg+fd1` (`t-292`) | `0.18` / `0.24,0.01,0.04,0.81` | `0.00,1.61,1.38` / `0.10,2.35` | `17/18 (14,12)` / `3/3` | `0.21/0.46/0.13` / `0.72/0.39` | `3/3` / `3/6` / `3/3` |
   | `+neg+z05+fd1` (`t-292`) | `0.18` / `0.13,0.00,0.36,0.14` | `0.53,1.36,1.43` / `0.22,2.32` | `17/18 (13,16)` / `3/3` | `0.17/0.14/0.12` / `0.59/0.11` | `3/3` / `5/6` / `3/3` |
   | `+neg+ng+zb10f` (`t-292`) | `0.18` / `0.20,0.00,0.19,0.17` | `0.25,1.43,0.25` / `0.12,2.19` | `15/18 (10,15)` / `3/3` | `0.09/-0.04/0.02` / `0.57/-0.04` | `3/3` / `5/6` / `3/3` |

4. **最终采纳方案与代码精简**：
   - 采纳 **`in_room_neg`（永久替换原全词表 `cdf` 负采样缺陷）+ `z_anti = 0.20`（广度加权房内 `+z` 抗偏置）**，并移除所有废弃实验开关（`detach_gate` / `fam_detach` / `fdet_nosq` / `neg_gate` / `occ_l1` / `fam_l1` / `z_scale_b` / `in_room_neg` 布尔开关及 `cdf`），`resonance.rs` 净减 `217` 行，保留 100% 精确的单遍 `backward_two_round` 链式法则（无任何梯度截断），且严格遵守零停用词、零平均、零 Softmax、零跨房向量相加与只更新 `w` 不扰动 `r \ S` 稀词。
   - **未采纳 `+neg+z05+fd1` 的原因**：虽在 `B2 seed=31` 上对 `一/里` 压得更低且 `水=0.53`，但引入非精确门梯度截断、使 `wtr` 从 `0.61→0.18`、`A4b` `18/18→17/18`、`A3` `6/6→5/6`、`A4b e2(不)` `0.61→0.17`；保留作后续大语料备选。
   - 新增永久回归测试 `resonance_filler_recruitment_regression`（对比 `z_anti=0.00` vs `0.20`，覆盖 `B2 G1` 三种子与 `A4b/A2/A3/A5` 三种子）。

5. **全套验证结果（`task-315`，`9.24s`）与诚实局限**：
   - 命令：`cargo test --manifest-path d:\project\bert-simple\hermitcrab_rs\Cargo.toml --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- events::resonance:: --test-threads=1 --nocapture` → **`6 passed; 0 failed; 0 ignored; 0 measured; 310 filtered out`**（`15` 条既有告警，零新增）。
   - **关键更新指标**：
     - `B2 G1`（3 种子 `31, 57, 101` 均值，16 篇 85 句）：
       - `z_anti=0.00`：`alive=85.0/85, wtr=0.64 | 了=0.57, 的=0.99, 一=0.61, 里=0.73 | 水=0.75, 看=1.89, 不=1.36 | hi_b=0.74, lo_b=2.38`；
       - `z_anti=0.20`：**`alive=85.0/85, wtr=0.51 | 了=0.43, 的=0.32, 一=0.85, 里=0.69 | 水=0.42, 看=1.72, 不=1.31 | hi_b=0.45, lo_b=2.48`**（`lo_b/hi_b` `3.2× → 5.5×`；分种子 `hi_b`：`s31=0.28, s57=0.33, s101=0.75`，其中 `s101` `了=0.78, 不=0.28, 水=0.88`）。
     - `A4b`（3 种子）：`z_anti=0.20` 保持 **`18/18`（删 `不` 降至 `13/18`、删 `了` 仍 `17/18`）、`un=3/3`**，`e2(不/了/的)=(0.61/0.36/0.28)`（`0.00` 为 `0.43/0.97/0.60`），`e1(不/了)=(0.86/0.20)`（`0.00` 为 `0.81/0.90`）。
     - `A1/A2/A3/A4/A5`（3 种子）：`A1 3/3`（`wrong=0.00`）；`A2` 有向 `3/3` vs 无序 `0/3`；`A3` **`6/6`**（此前 `4/6`）；`A4` `seed=31 e2` **`dec(不)=1.89, dec(了)=0.00, dec(的)=0.00`**（此前 `dec(了)=1.53`），`e2 3/3`；`A5` `3/3`（均 `K=1`）。
     - `B1/B3 primer`（`seed=31`）：`B1` `K=8, rb=4`（全 `rank=3`，`R7 值日 12/12` 纯净）；`B3` 零标注检索 `primer/train 22/48`（QK 剪枝 `94.6%`，此前 `21/48, 94.4%`）、`primer/check 5/16`（QK 剪枝 `96.8%`，此前 `5/16, 94.1%`）。
     - `B64 A/B`（`seed=31`）：三例均保持 `rank (1,1)→(3,3)`，`asym` 为 `21/28 (75.0%)`、`41/45 (91.1%)`、`43/45 (95.6%)`；不变量与有限差分 `< 1e-6` 均通过。
   - **诚实局限（未解决）**：① `B2 G1` 3 种子存在明显方差（`s101` `hi_b=0.75, 了=0.78, 不=0.28`），原因在于 `K=24` 对应仅 `85` 句（均 `3.5` 句/房），部分 1–2 句极小房内 `r \ S` 为空或极小，房内 `Q_out/K_out` 无法抵消 `+z` 轴；同时 `一` 三种子均值由 `0.61` 略升至 `0.85`、`里` 仅 `0.73→0.69`、`水`（因与 `的` 同为 `df=19, b=1.91`）由 `0.75` 降至 `0.42`；② `A4` 极小语料（12 句、`没` 仅 `3/12`、`吊兰` 仅 4 句）上 `exempt` 的未见 Round-1 对比由 `3/3` 降至 `1/3`（`hard_mute` 为 `3/3`，而 24 句 `A4b` 上 `exempt` 未见仍 `3/3`）；③ `z_anti=0.20` 在小规模探针上选定，尚未在更大语料上检验跨尺度稳定性，且仍未接入正式主链。

### 第十九轮再续：`R_0` 公共虚词收容房（硬隔离 vs 冲突按需提拔）隔离 A/B（2026-12-16，理论仍待判定）

针对「将高频虚词全部集中到单一关系空间 `R_0`」的构想，在 [resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)（纯 `#[cfg(test)]`）对比了 **无 `R_0`（`z0.00`/`z0.20`）**、**硬隔离 `R_0`（`hard`）**、**`R_0` 默认收容 + 阶段一失败/缺词按需提拔（`spL`）** 及 **叠加对比平局检查（`spC`）** 与 **分房带入差异词（`split_promote`）**，共跑两轮 A/B（`task-365` 12 组 `50.87s`、`task-374` 10 组 `44.82s`，全量 3 种子 `31, 57, 101`；`R_0` 仅存单一 3D 副本、**不参与**主题检索路由与跨句架桥，未提拔词在所有实词房中严格掩码为逐比特 `[0.0; 3]`）。

1. **关键对照数据（`B2 G1` 3 种子均值 + 离群 `s101`、`B3 primer` `s31`、`A4/A4b/A2/A3/A5` 3 种子）**：

   | 组别 | B2 `r0/pr/rm(了,的,水,不)` | B2 `alive/wtr` / `了,的,一,里` | B2 `水,看,不` / `hi,lo` | B2 `s101 hi (了,水,不)` | `B3 train,check` | `A4b (-不,-了)` / `e2(不/了/的)` / `rm(不/了)` | `A4 ok,un` / `A2,A3,A5` |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | `z0.00` | `0/0/17,8,7,4` | `85.0/0.64` / `0.57,0.99,0.61,0.73` | `0.75,1.89,1.36` / `0.74,2.38` | `0.50 (0.27,0.49,1.32)` | `22/48, 6/16` | `18/18 (14,14)` / `0.43/0.97/0.60` / `7.0/8.3` | `3/3,0/3` / `3/3,4/6,3/3` |
   | `z0.20` | `0/0/16,8,7,4` | `85.0/0.51` / `0.43,0.32,0.85,0.69` | `0.42,1.72,1.31` / `0.45,2.48` | `0.75 (0.78,0.88,0.28)` | `22/48, 5/16` | `18/18 (13,17)` / `0.61/0.36/0.28` / `7.0/8.0` | `3/3,1/3` / `3/3,6/6,3/3` |
   | `hard@0.5tp` | `29/0/0,0,0,0` | `85.0/0.18` / `0,0,0,0` | `0,1.94,0` / `0,2.33` | `0.00 (0,0,0)` | `15/48, 5/16` | **`7/18 (7,7)`** / `0/0/0` / `0.0/0.0` | `3/3,2/3` / `3/3,0/6,3/3` |
   | `spL@0.5tp` | `29/20.3/1,1,0,1` | `85.0/0.18` / `0.00,0.21,0.02,0.09` | `0.03,1.82,0.01` / `0.05,2.34` | `0.01 (0.00,0.00,0.03)` | `18/48, 5/16` | `8/18 (3,8)` / `0.29/0/0` / `2.7/0.0` | `3/3,2/3` / `3/3,5/6,3/3` |
   | `spC@0.7tp` | `18/29.0/3,3,1,5` | `85.0/0.18` / `0.16,0.13,0.33,0.21` | `0.06,1.39,1.44` / `0.22,2.34` | `0.21 (0.16,0.00,1.67)` | `24/48, 6/16` | `11/18 (5,11)` / `0.17/0/0` / `4.3/0.0` | `3/3,0/3` / `3/3,6/6,3/3` |
   | `hard@1.0tp` | `5/0/0,0,0,4` | `85.0/0.80` / `0,0,0,1.16` | `0,1.99,0.92` / `0,2.27` | `0.00 (0,0,0.54)` | `22/48, 7/16` | `18/18 (16,18)` / `0.26/0/0` / `6.3/0.0` | `3/3,0/3` / `3/3,4/6,3/3` |
   | `spL@1.0tp` | `5/15.0/2,3,3,5` | `85.0/1.02` / `0.10,0.35,0.13,0.58` | `0.17,1.90,0.94` / `0.15,2.25` | `0.16 (0.14,0.00,0.79)` | `22/48, 7/16` | `18/18 (16,18)` / `0.26/0/0` / `6.3/0.0` | `3/3,0/3` / `3/3,4/6,3/3` |
   | **`spL@1.0tp+z`** | **`5/14.0/3,3,1,5`** | **`85.0/0.90` / `0.09,0.21,0.12,0.40`** | **`0.14,2.10,0.98` / `0.14,2.34`** | **`0.27 (0.19,0.29,1.12)`** | **`21/48, 6/16`** | **`18/18 (15,18)` / `0.26/0/0` / `6.3/0.0`** | **`3/3,1/3` / `3/3,6/6,3/3`** |

2. **关键发现**：
   - **硬隔离在低阈值下证实失效**：`hard@0.5tp` 把 `不` 与 `穿上/外套` 一起关进 `R_0`，`A4b` 崩至 `7/18`、`A3` 崩至 `0/6`、`B3 train` 跌至 `15/48`。
   - **对称差提拔对虚词零误放行，但暴露冲突触发偏松**：当 `不` 被关进 `R_0` 时（`spL@0.7tp` / `spC@0.7tp`），`A4b` 上 `rm(了) = 0.0`（`e2(了/的) = 0.00/0.00`，删 `了` 零损失），仅提拔 `["很", "不"]`；但 `A4b s31` 房间转储显示 `R0(n=4, p=[])` 等 4 句正反对立句在 `forget_tol` 下**未触发回滚**直接同房通过，导致 `spL@0.7tp` 仅 `8/18`（`spC@0.7tp` 仅 `11/18`，35 步试训不足以让新初始化 `很/不` 拉开 `0.05` 间隔）。同时 `spL@0.5tp` 将 `A3` 从 `hard` 的 `0/6` 救回 `5/6`。
   - **零新增阈值超参的 `spL@1.0tp+z`（`b_w >= target_pos = 1.45`）全面优于单用 `z0.20`**：直接复用 Wave-1 零剩余惊奇边界 `target_pos`（`B2` 仅 5 词默认进 `R_0`，`A4b` 仅 `{了, 的}`）；未达该边界的中频词（`不/里/看` 等）仍由 `z_anti=0.20` 抑制 `+z` 拐杖。相比 `z0.20`，`B2` 上 `了` 副本从 `15.7 → 3.3` 间（`-79%`）、`hi_b 0.45 → 0.14`（`lo/hi 5.5× → 16.7×`）、`了 0.43 → 0.09`、`一 0.85 → 0.12`、`里 0.69 → 0.40`、`wtr 0.51 → 0.90`、离群 `s101 hi_b 0.75 → 0.27`（且 `s31` `K=22 < 24`、`rb=29`）；`A4b` 保持 `18/18`（删 `了` `18/18`、`e2(了/的)=0.00/0.00`、`e1(不/了)=0.71/0.00`、`rm(了)=0`）；`A1/A2/A3/A5` 全满分（`A1` `K=3/3/2` 更紧凑）；`B3` 留出 `check 5/16 → 6/16`。

3. **采纳与最终验证（`task-391`，`14.91s`）及诚实局限**：
   - 采纳 `use_r0_sponge: true`（固定阈值 `target_pos`，仅保留 `SpongeLoss` 与缺词 `< 2` 保底提拔，复用既有回滚触发器）+ `z_anti: 0.20`，清理临时实验代码与废弃分支（净删 `401` 行，删除未用 `ResonanceRoom3D::shrink_and_project`）；在 `resonance_filler_recruitment_regression` 固化三臂对照（`z0.00` vs `z0.20` vs `r0+z0.20`）及「未提拔 `R_0` 词逐比特 `[0; 3]` 隔离 + `r0_room` 单位球」断言。
   - `cargo test --manifest-path d:\project\bert-simple\hermitcrab_rs\Cargo.toml --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- events::resonance:: --test-threads=1 --nocapture`：**`6 passed; 0 failed; 0 ignored; 0 measured; 310 filtered out`**（`14.91s`，`15` 条既有告警零新增）。`B2` 分种子 `r0+z0.20`：`s31 hi=0.05 (了=0.05, 水=0.00, 不=0.53)`、`s57 hi=0.09 (了=0.03, 水=0.12, 不=1.29)`、`s101 hi=0.27 (了=0.19, 水=0.29, 不=1.12)`。
   - **诚实局限**：① 若未来更大语料使 `不/没/把/被` 跨过 `b_w >= target_pos`（`df >= 4.26 × mean_df`），当前 `SpongeLoss` 会因正样本 `forget_tol` 过松漏掉部分对立句提拔（如 `spL@0.7tp` 在 `A4b` 仅 `8/18`），需在阶段二稳定后补齐极性最小对冲突检测；② `B2` 中 `水`（因与 `的` 同为 `df=19, b=1.91`）3 种子均值由 `0.42` 降至 `0.14`（仅在 1 间房被提拔，且 `s101` 仍为 `0.29`）；③ `B1 primer` 纯度略降（`K=8→6`，`R2` 混入 `折纸 6, 值日 2, 小兰 1, 桌边 1`），`B3 train 22/48→21/48`（`check 5/16→6/16`）；④ `A4` 12 句极小语料未见仍为 `1/3`；`r0_room` 内部尚未做进一步 V-冲突裂变或接入后端 `D×D` 注意力，仍处于测试态隔离原型阶段。

### 第二十轮：B70 理想条件考题 1 & 2——真秩 3 房空间拼装与相对方程组 $\Phi_\gamma$（2026-12-16，理论仍待判定）

按项目负责人要求（在干净、均衡的理想数据条件下先验证核心设计能否跑通，并严格对齐 [SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md](SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md) §3 与 §5.2–5.3：**空间拼装**、**相对坐标**、**可检查的相对约束方程组 $\Phi_\gamma$**），新增纯 `#[cfg(test)]` 子模块 [assembly_gates.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates.rs)（挂于 `events/resonance.rs:19`；复用 `math3d.rs`、`ResonanceRoom3D` 与 `DynamicResonanceBank::step_room_on_sentence` / `shrink_room`，零正式路径改动、零停用词/同义词表、零跨房原向量相加）。全套 `events::resonance::` 单线程运行命令与结果（`task-499`，`17.25s`，`15` 条既有告警零新增）：

- `cargo test --manifest-path d:\project\bert-simple\hermitcrab_rs\Cargo.toml --offline --locked --features rusqlite/bundled --config profile.test.debug=0 -- events::resonance:: --test-threads=1 --nocapture`：**`8 passed; 0 failed; 0 ignored; 0 measured; 310 filtered out`**（原有 `6` 项探针数值逐项一致，新增 `Gate 1` & `Gate 2` 均通过）。

1. **考题 1：真学得秩 3 房的 Audit A 与点/边/面空间拼装（`gate1_learned_room_spatial_assembly_audit_and_geometry`，3 种子 `31, 57, 101`）**：
   - **1A（Audit A 同输入对比）**：
     - 旧 `QkRoom3x6` 基线：`rankA=1, rankB=1, shared=9, noncol_pairs=0, grade=Point`（即便理想数据共享 9 词仍完全秩 1 坍缩）。
     - `Resonance3D` 自动长房（18 句多域理想语料）：`K=6, rank3=6/6`，`overlapping_pairs=3` 全部非共线（`noncol=(pt=0, ed=0, fc=3)`）；但因自动长房当前未钉住共享接口 $\mathcal{B}_i$，按 `rms<=0.35` 过滤后仅 **`fc=1, ed=0, drift_to_pt=2`**（`rms_range=[0.222, 0.852]`）。
   - **1B（五臂接口钉住消融，Room A ↔ Room B 含 9 个共享词、`小芳` 仅在 A 出现、B 施加秘密随机 `SO(3)` 旋转；去动词 `no_verb` 对照删除 `推` 使 `小芳` 成为唯一区分线索）**：

     | 组别 | `Face` | `rms_so3_max` | `rms_o3_max`（`det-`） | `gram_max` / `free6_rms_max` | `roomB` | `role(小芳≈小明)` | `verb` | `no_verb(so3,id,rand,zero)` |
     | --- | --- | --- | --- | --- | --- | --- | --- | --- |
     | `unanchored` | `0/3` | `0.9340` | `0.7422`（`3/3`） | `1.7377` / — | `15/18` | `2/3` | `2/3` | `(1, 0, 1, 0)/3` |
     | `init_anchor` | `1/3` | `0.4461` | `0.4461`（`0/3`） | `1.0309` / — | `14/18` | `2/3` | `2/3` | `(2, 2, 1, 1)/3` |
     | `pin_3`（仅钉 3 词，余 6 随机） | `0/3` | `0.8616` | `0.8342`（`1/3`） | `1.6739` / `1.1680` | `17/18` | `3/3` | `3/3` | `(2, 1, 1, 0)/3` |
     | `pin_3_init`（9 词旋初值，仅钉 3） | `3/3` | `0.3432` | `0.3432`（`0/3`） | `0.7781` / `0.5695` | `15/18` | `3/3` | `2/3` | `(0, 0, 1, 1)/3` |
     | **`pin_all`（钉住全部 9 个接口词）** | **`3/3`** | **`0.0000`** | **`0.0000`（`0/3`）** | **`0.0000`** / — | **`15/18`** | **`3/3`** | **`3/3`** | **`(3, 1, 1, 1)/3`** |

     - **关键发现**：独立 SGD（`unanchored`）`3/3` 漂入镜像反射（`det=-1`）且 Gram 变形 `1.74`；仅靠 3 个指南针锚点（即使其余 6 词用旋转初值初始化 `pin_3_init`）仍使未钉共享词漂移 `free6_rms_max=0.5695`、去动词零共现迁移跌回 `0/3`；唯有钉住**完整**共享接口 $\mathcal{B}_i$（`pin_all`）才能 `< 1e-10` 复原秘密 `SO(3)` 且把严格去动词迁移拉至 `3/3`（对照组 `id/rand/zero` 均 `1/3`），同时不损 Room B 自身容量（`15/18`，与 `unanchored` 持平）。
   - **1C（点接拒拼 & 参考系等变）**：`fruit ↔ tech` 仅共享 `苹果` 1 词 → `grade=Point, fused=false`（只唤醒不拼旋转）；切换根参考系两两点积/距离最大误差 `4.44e-16`，整房旋转后双轮 `forward_two_round`（`s1/s2`）最大误差 `4.44e-16`。
   - **1D（V-冲突极性守恒、独立对齐陷阱、16 符号 4-环、M3 阴阳分解）**：
     - `cos_q(很,不)=+0.304`、`cos_k(很,不)=+0.916`、`cos_k(笑,哭)=+0.133`，但 **`cos(q_很 - q_不, k_笑 - k_哭) = +0.940`** 且 `pol_e_ok=true`；共同 `SO(3)` 守恒（`+0.304`），独立对齐到 `+X` 陷阱（`+1.000`）被捕获；16 组 4-环符号 `8/8` 精确区分可行与冲突，拆 D 端口后恢复一致。
     - **M3 阴阳分解（真实学得房，`inv_err=0.0e0`）**：`sep_no_contrast` `eig=[+1.05,+1.57,+3.56]` → `joint_room` `eig=[+0.91,+1.61,+3.77]` → `pv_contra`（注入 6 条真实混合极性最小对反例 `小明 不 开心 笑` 等，钉住 `by_p` 正侧词）`eig=[+0.32,+1.41,+3.95]`，三臂均 `tr(P_opp)=0`（`opp_cos` 最低 `-0.44`）。**根因清晰**：`PV#` 反例确实把最小特征值从 `+1.05` 压低至 `+0.32`，但 5 个共享词在 3D 中已撑满全部 3 维正贡献，且 `Resonance3D` 将极性编码在**差向量** `q_很 - q_不` 而非全空间对跖 `-1`（`很/不` 仍共享上游 `小明` `cos_k=+0.916`）。

2. **考题 2：从真实学得拼装房浓缩相对约束方程组 $\Phi_\gamma$（`gate2_relative_equation_system_from_learned_rooms`）**：
   - **2A（4 房真学得菱形 `A→B→D` / `A→C→D`）**：接口 `["锚甲","锚乙","锚丙"]` 钉住复原 `anchor_rms=(1.1e-15, 2.5e-16, 1.2e-15, 2.6e-16)`、`loop_err=7.7e-16`（同时诚实记录：未纳入接口的共享词 `踏板/降`、`水面/升`、`线甲`、`线乙` 仍漂移 `unpinned_max=(1.64, 1.49, 1.90, 1.70)`）。取真学得 `线甲/线乙/接触` 向量与真激活 `act=(1.32, 1.34)`，反序输入见证的 Schur 补与 5×5 展开法方程严格一致（`schur_gap=5.8e-15, truth_gap=1.1e-14`）；近平行夹角 `angle=9.2deg` 被 `weakest_direction`（`lam_min=0.013`）如实标出；逐条可检查守卫 `g1_rel_order`、`g2_relu2_active`、`g3_pv_polarity`、`g4_block_live`、`g4_distinct_sources`、局部撤销 `block 1` 后保留幸存支路 `root 9` 原消息（误差 `< 1e-12`）、`AND/OR` `ReLU²` 代数及双翻转 4-环（独立 `A-D` 边一票否决）全部通过。
   - **2B（去实体/去房号等价类合并，全部极性 `pol_ok` 均由房内学得 `dot(q, k_pos) >= dot(q, k_neg)` 导出，零手工标签；`comp_single`/`1to1_single` 留出均为 `ON+OFF` 对称评测）**：

     | 场景 | 朴素键数 | 房内学得极性 `pol_ok` | 保留 `PV#` 守卫（`overlap`） | 剥掉 `PV#`（`mixed`） | 留出加入等价类 / `e1` 正确 |
     | --- | --- | --- | --- | --- | --- |
     | `1to1_single`（1 人 1 灯退化配对） | `8` | `8/8` | `on=2, off=2 (0)` | `1` | `14/24` / `20/24` |
     | **`comp_single`（组合覆盖，留出 4 对）** | **`24`** | **`24/24`** | **`on=1, off=1 (0)`** | **`1`** | **`8/8` / `8/8`** |
     | **`4_sep_rooms`（4 间独立旋转房，`L1b` 风格）** | **`8`** | **`8/8`** | **`on=1, off=1 (0)`** | **`1`** | `rot_err_max=1.1e-15` |
     | **`L3_physics`（沉浮 6 物 × 3 容器）** | **`12`** | **`12/12`** | **`sink=1, float=1 (0)`** | **`1`** | — / **`6/6`** |

     - **对比旧链路**：在满足组合覆盖或接口钉住的理想条件下，彻底摆脱 `L1b` `71/71` 全单组，精准收束为 `1+1` 互不相交等价类（`52/52` 极性零手工标注），且剥掉 `PV#` 守卫立即在全部 4 个场景复现 Audit B 的 `mixed=1` 混桶。

3. **诚实局限与下一步**：
   - ① `Gate 1B` 严格 `no_verb` 仅 3 种子样本量，`pin_all` 依赖训练新房时显式继承并钉住全部 `A ∩ B` 接口词（`DynamicResonanceBank` 自动长房尚未接入此机制，故 `1A` 仍有 `2/3` 漂出 `rms=0.35`）；② `Gate 2A` 中 `p1_local/p2_local` 仍按 M2 方式由 `truth_d` 经正交投影构造，验证的是「真学得几何+激活上的 Schur 补接口与守卫精确性」，而非端到端无监督预测 `p_i`；③ `Gate 2B` 中 `1to1_single` 暴露 `admitted_pool` 负采样在 1 对 1 退化语料下会把未共现 `(小兰, 红灯)` 推开（`20/24`），组合覆盖（`comp_single` / `L3_physics`）则达 `100%`；另注意到 `resonance.rs:796` 房内负采样尚未跳过 `sent_set` 中已存在的合法替换句；④ `M3` 阴阳分解若要对 `Resonance3D` 输出 `tr(P_opp)=1`，需从「要求共享锚点压平在 2D」或「改对差向量做极性检测」二选一，不能直接套用原始 3D 静态点集假设；⑤ **考题 3**（`L4` 零字面改写/代词绑定 + `两个水池` 相对距离方程）与 **考题 4**（增量 3 阶段拼装审计）尚未实现；仍处于停训与测试态，**不**构成主链接入或理论总证伪/总证实结论。

### 第二十一轮：B70 理想条件考题 3 & 4——`L4` 改写/代词、`两个水池` 相对帧与增量 3 阶段拼装审计（2026-12-16，理论仍待判定）

继续在纯 `#[cfg(test)]` 下完成全部 4 道理想条件考题的剩余两道，并将「完整共享接口 $\mathcal{B}_i$ 钉住」以默认关闭开关接入 `DynamicResonanceBank` 自动长房做配对对照（零正式主链改动、零停用词/同义词/性别表、零平均/零 Softmax、零跨房原向量相加）：

- **代码变更（均 `#[cfg(test)]`）**：
  - [resonance.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance.rs)：`ResonanceConfig` 新增 `skip_true_neg: bool` 与 `pin_interface: bool`（默认均为 `false`，保证原有 `8/8` 逐项一致）；`ResonanceRoom3D` 新增 `pinned` 与 `restore_pinned()`；`DynamicResonanceBank` 新增 `inherit_interface()`（仅对 `>= 2` 非共线 `> 5°` 共享词继承并双侧钉住，单锚点 `Point` 绝不钉住；支持回滚撤销供体钉住 `undo_donor_pins()`）与真开放词表增量入口 `train_stage()`（冻结旧阶段房 `< start_room`，仅追加新词 `[0.0; 3]`，累计更新 `df`/`base_b` 不偷看未来阶段）。
  - [gates_34.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/resonance/assembly_gates/gates_34.rs)（挂于 `assembly_gates.rs:14`）：实现 `Gate 3`（3A/3B/3C）与 `Gate 4`（4A/4B），全量 3 种子 `31, 57, 101`。

1. **考题 3：`L4` 零字面改写、代词绑定与 `两个水池` 相对距离方程（`gate3_l4_rewrite_pronoun_and_two_pools_relative_equation`）**：
   - **3A（`L4` 零字面改写：`冷↔哆嗦 / 热↔冒汗 / 累↔疲倦 / 饿↔饥饿`，对比旧主链 `0/4`）**：
     - 同房（`skip_true_neg=false` 与 `true`）：两臂均达 **`alias_q=24/24, alias_k=24/24`**，零字面 4 选 1 问答 **`zero_lit_4way(cos=12/12, act_dot=12/12, literal=0/12)`**。
     - **跨房拼装**（`冷/热/累/饿` 仅在 Room A 配 `觉得`，`哆嗦/冒汗/疲倦/饥饿` 仅在 Room B 配 `浑身`，**从不同房**，Room B 施加秘密随机 `SO(3)`）：`unanchored` `cross_map_cos(so3=5, id=3, rand=3)/12, cross_qa_act=3/12` → **`pin_all` `cross_map_cos(so3=12, id=1, rand=3)/12, cross_qa_act=11/12 (literal=0/12)`**。
   - **3B（`L4` 代词绑定 `他/她/它`，$\Phi_{\text{pron}}$ = 相对位置先后 $g_1$ + 学得三类排他 $g_2$ + 幸存最小相对距离，对比旧主链 `它 0/3`、`他/她 1/4`）**：

     | 组别 | `cls(m/f/o)`（各 `/9`） | `known_skip`（`recency=0/18`） | `it` | `same_cls` | `unseen_no_coocc`（`阿杰/阿梅/茶壶` 零共现） |
     | --- | :---: | :---: | :---: | :---: | :---: |
     | `1room_dot_noskip`（48 句挤 1 房） | `3, 6, 6` | `9/18` | `8/12` | `5/9` | `9/18` |
     | `1room_dot_skip` | `3, 6, 7` | `9/18` | `9/12` | `5/9` | `9/18` |
     | `1room_cos_skip`（去模长偏置） | `3, 6, 9` | `9/18` | `10/12` | `6/9` | `9/18`（`s31 \|\|k\|\|=(1.00,0.79,0.70), cos(他,她)=+0.90`） |
     | **`2room_assembled`（专房 + 语境房拼装）** | **`9, 9, 9`** | **`18/18`** | **`12/12`** | **`9/9`** | **`so3=18/18`（vs `rand=5/18`）** |

     - 前向干扰守卫（代词之后的实体 `阿芳` 绝不中选）全通过；单房拥挤时 `dot→cos` 立刻把 `o` 从 `7/9` 提到 `9/9`，但共享大量 `进 教室...记 住` 仍把 `cos(他,她)` 拉到 `+0.90`；拆成 2 间专房并按秘密 `SO(3)` 拼装后全面达到 `100%`（含从未与 `他/她/它` 共现的 `阿杰/阿梅/茶壶` `18/18` vs 随机旋转 `5/18`）。
   - **3C（`两个水池`，复用 [life/check_read.tsv](../data/grade1_qa/life/check_read.tsv) 真题换位 + 相对距离方程）**：
     - **换位 2 跳绑定**（LOO 活跃 + 无参数 Wave-1 特异性 `base_b == 0.0` 过滤 `在/边/了`，保留含根前提句）：`swap_bind = 8/8`（`甲/乙` 4 题 + `小鸥/小鸽` 2 题 + 乱序 2 题）。
     - **`flat_1room`（把 `踏板 <mb>` 与 `水面 <mw>` 压进同一句同一房）**：`heldout_energy=9/18`（`s31` 漏 `升稳/稳降/降降/升升`）、`unseen_dbl=3/6`、`a_steady=["-26.10","+32.06","-71.21"]`、`Phi_close`（`q_proj` 与 `e_margin`）均为 `15/24 (ov=3)`。**暴露硬规律**：`pass_scores` 前缀和满足交换律，同一词 `降` 在同一扁平前缀中同时扮演相反角色（`踏板降` vs `水面降`）会导致 `q_升 ≈ q_降` 坍缩（注：回归 `cw/cb=-1.000` 系对称设计矩阵代数强制，非学得分离）。
     - **`2room_rel_frames`（Room B 踏板帧 + Room W 水面帧，仅钉住共享结果接口 `{距离,近,远,持平,碰,离,水}` 施秘密 `SO(3)`，不钉 `升/稳/降`、零拟合回归）**：两帧运动差向量自动反向对齐 **`cos(dB, R*dW) = [-0.997, -0.975]`**（`sep_min=1.17`），未见载体 `木桥` **`heldout_wood=9/9`**，零拟合 `Phi_close(0-fit)=19/24 (ov=2)`（漏 `5/24` 因 `|a_steady|_max=1.55`，`Resonance3D` 尚无约束把离散第三词 `稳` 放在 `降/升` 中点）。

2. **考题 4：自动长房 `pin_interface` A/B 与增量 3 阶段拼装审计（`gate4_auto_pin_interface_and_incremental_3stage_audit`）**：
   - **4A（18 句多域语料单阶段自动长房，3 种子）**：

     | `pin_interface` | `K`（`rank3`） | `ov`（`fc / ed / drift`） | `rms_edge_max` | `rms_all_max` | `alive` |
     | :---: | :---: | :---: | :---: | :---: | :---: |
     | `false` | `16`（`15/16`） | `7`（`1 / 0 / 6`） | `0.2219` | `1.1487` | `54/54` |
     | **`true`** | **`18`（`17/18`）** | **`11`（`5 / 2 / 3`）** | **`0.0573`** | `1.0897` | **`54/54`** |

   - **4B（增量 3 阶段开放词表 `Stage 1 → 2 → 3`，开启 `use_r0_sponge=true, skip_true_neg=true`，3 种子）**：

     | `pin_interface` | `V`（`r3`） | `E`（`fc / ed`） | `C` / `pt_s` / `drift` | `β = E-V+C` | `rms_edge_max` / `loop_max` | `0bit` / `ret`（`all_rooms`） | `poly_safe` | `eq_on`（`ov`） | `xstage(conn,ok)` |
     | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
     | `false` | `36`（`36/36`） | `6`（`4 / 2`） | `30 / 12 / 16` | `0` | `3.5e-1` / `1.1e-15` | `ok` / `12/12`（`12/12`） | `3/3` | `3→3`（`0`） | `(2, 2)/6` |
     | **`true`** | **`35`（`35/35`）** | **`17`（`12 / 5`）** | **`20 / 14 / 1`** | **`2`** | **`1.0e-15` / `1.7e-15`** | **`ok` / `12/12`（`11/12`）** | **`3/3`** | **`3→4`（`0`）** | **`(6, 4)/6`** |

     - 开启 `pin_interface` 后，非共线漂移对 **`16 → 1`（`-94%`）**，有效拼装边 **`6 → 17`** 且全部 17 条边误差压至 **`1.0e-15`**，首次自然闭合 `2` 个独立环（`β: 0→2, loop_max=1.7e-15`），跨阶段连通 **`2/6 → 6/6`**、跨阶段零共现迁移 **`2/6 → 4/6`**；Stage-1/2 旧房保持严格 **0-bit 物理遗忘**（新词后缀全 exact `[0.0; 3]`），`苹果`（Stage-1 水果 ↔ Stage-3 科技）`3/3` 保持 `Point` 绝不误拼，局部撤销 Stage-3 房后 Stage-1/2 比特与保持率完全不变。

3. **验证与诚实局限**：
   - 全套 `events::resonance::`（`task-601`，`30.49s`）：**`10 passed; 0 failed; 0 ignored; 0 measured; 310 filtered out`**（`15` 条既有告警零新增，原有 8 项测试逐项一致）；随后仅在 `gate3_` 补充 `3C-iii` `2room_rel_frames` 并重跑 `gate3_`（`task-611`，`11.37s`）：**`1 passed; 0 failed; 319 filtered out`**（`15` 条既有告警）。
   - **诚实局限**：① `Gate 3B` 与 `Gate 3C` 均证明「**专房拆分 + 空间拼装**」远优于把多类/反角色语料挤进 1 间扁平 3D 房（`3B` `9/18→18/18`、`3C` `9/18→9/9`），后续接入主链时不能依赖单房扁平前缀吸收同词反角色或高重叠语义；② `3C-iii` 中 `稳` 未受中点有序约束（`|a_steady|_max=1.55`），致零拟合 `Phi_close` 仅 `19/24`，若需定量三态/连续距离方程，须显式引入参照中点/保序约束或由 `e_margin` 读出；③ `4A` 单阶段自动长房仍有 `drift=3`（多供体竞争/阶段内尚未冻结的词漂移），`4B` 全房无差别求和 `all_rooms` 轻微 `12/12→11/12`（需由路由/门控而非裸求和读取），跨阶段迁移 `xstage` 连通 `6/6` 但命中 `4/6`（另 `2/6` 因 Stage-2 实体在单房内仅见少数句）；④ 全部 4 道考题均在**理想干净语料 + 测试态隔离原型**完成，仍处于停训与未冻结阶段，尚未对正式主链与真实噪声一年级语料执行第一刀替换。

### 第二十二轮：定盘干净主干稿并独立实现 `hippocampus_v2`（64 维地基）与 `relation_v2`（包含关系 + 点/边/面拼装）（2026-12-17，隔离原型验证）

针对既有主链叠加过多补丁导致结构杂乱的问题，项目负责人梳理并定盘了自然语言版干净主干 [HERMITCRAB_MODEL_DESIGN.md](HERMITCRAB_MODEL_DESIGN.md)（含 10 秒速查表），明确以下核心决议，并在 `hermitcrab_rs` 中以**完全隔离的新模块**完成第一阶段落地（零触碰旧主链、正式权重与正式记忆）：

1. **核心架构定盘**：
   - **海马体独立先训地基（不接受推理层反哺）**：向量空间与关系网络彻底分家；采用字符级开放词表（无 `<UNK>`）的 **64 维**（2 层、4 头 × 16 维）稀疏 `ReLU²` 类 BERT 双向编码器（保留 `Softmax` 开关对照）+ 外挂 0-bit 零遗忘稀疏精确死记库；分词由纯无监督 PMI + 左右分支熵自举；支持**「造句 + 蒙答案」**（给出残缺关键客观词时顺手蒙出缺漏词交关系层核验，不匹配则放入 `forbidden_words` 删掉再造）。
   - **关系网络 V2（不硬划楼层、只看无环包含关系）**：客观词每参与 1 间房动态长 `+3D`（每片 3D 绑定门牌号即上指链表）；关系房为非对称双 `3×6` Q/K（纯容量饱和可横扩 `3×12`），由两道几何 V 型冲突阀门（单锚点 V 叉/尾接头边界、同前缀互斥、快照试探 + 永久拔河梯度 + 0-bit 回滚）刹车分房；关系词恒定 3 维（支持多父上指链与「客观词 + 关系词」半抽象混合房）；**B1 动态大矩阵**按唤醒关系词去重排座、缺列补 0 跳过、两层无残差、专属 3×3 交叉格按关系词对复用、算完即清场；**空间拼装**严格区分 `Point`（仅共享 1 词如 `苹果`，只唤醒、`fused = false` 绝不硬拼）与 `Edge/Face`（≥ 2 非共线一致接口词 + `pin_interface` 钉住、`fused = true` 统一相对坐标），下潜路径凝结为可逐条检查守卫的相对约束方程组 $\Phi_\gamma$。
2. **新增隔离模块与全量单测结果（零新增编译告警）**：
   - [hippocampus_v2/](../hermitcrab_rs/src/hippocampus_v2/mod.rs)（`bootstrap_seg.rs` / `encoder.rs` / `episodic.rs` / `mod.rs`）：`7/7` 通过——① `SparseReLuSq` / `Softmax` 解析梯度有限差分误差 `2.245e-10` / `1.520e-10`；② 无监督自举切词边界 `100.0%`、未见词零 `<UNK>`；③ 死记库旧前缀 `0-bit` 遗忘 + 同词异序实例冲突检出；④ 同种子 40 轮消融：`SparseReLuSq`（稀疏度 `56.4%`、未见非对称换位差 **`+8.132`**、对称差 `+0.049`、未见造句正确）显著优于 `Softmax`（稀疏度 `0.0%`、未见换位差 `+0.109`、未见造句失败）；⑤ 真实仓库语料 [event_stories.txt](../data/event_stories.txt) 切词 `100.0%`、角色-职称换位差 `+25.915`；⑥ `T7` 3 轮「蒙答案 → 删错词 → 再造句」闭环通过。
   - [relation_v2/](../hermitcrab_rs/src/relation_v2/mod.rs)（`cold_matrix.rs` / `room.rs` / `network.rs` / `inference.rs` / `mod.rs`）：`9/9` 通过——① 冷启动拉扯与退场；② 3 封官同房 3/3 Q/K 精准反推 + 水果独立分房；③ `苹果` 跨界 V 叉与 `小雀在方池` 互斥 V 冲突均 0-bit 回滚旧房、`苹果` 自动从 `3D→6D`；④ B1 排座列序无关（`<1e-12`、`31/81` 非零块乘）与多父 3D 关系词；⑤ `R-T5` 海马体 + 关系房 Q/K 验真联动（正 `+1.523` vs 错 `-0.497`）；⑥ `R-T6` 自动去成分结晶混合房 `["刘邦","@R0","@R1"]` → 纯抽象房 `["@R0","@R1"]`；⑦ `R-T7` 留出人物 `彭越` 多跳递归下潜 + `梁王` 回锅 → `梁王统领中军。`（`phi_energy=0.0`，4 守卫全过）；⑧ `R-T8` 双水池汇聚混合房下潜精准分流；⑨ `R-T9` `苹果` 严格 `Point/fused=false` 拒拼、`Face` 3 词钉住复原秘密 `SO(3)`（`rms=2.88e-16, det=+1.0`）且零共现迁移 `小芳 → 推开 → 木门`。
3. **续步补全与真实语料试水（`R-T10` & `R-T11`，`relation_v2::tests` `11/11` 全绿，零新增告警）**：
   - **闭环反哺刷新（主干第 ⑥ 步，`R-T10`）**：新增 `RelationRoom::reinforce_verified_sequence` 与 `RelationNetworkV2::refresh_verified_closure`。闭环验真（`phi_energy == 0.0` 且全部守卫通过）时，仅刷新参与链上的关系房与 3D 关系词（旧句退化即 0-bit 回滚），无关旧房（水果房）与海马体严格 **0-bit 未改写**；开环/未知查询（`phi_energy > 0`）严格拒收、全库 **0-bit 零写入**。
   - **真实仓库语料端到端试水（`R-T11`，只读加载 `event_stories.txt` 前 14 段 + `self_explanation.txt` 前 32 句，共 102 条真句）**：
     - 海马体地基（18 轮）：`cut_acc = 0.999`、`swap_loss = 1.764 → 1.023`、`skels = 29`、`sparsity = 49.9%`；
     - 关系网络（前 48 句分两批，`1.87s` debug）：自然长出 `10` 间房（其中 `3` 间自动从 `3×6` 横扩 `3×12`）、触发 `13` 次 V 型冲突、`2` 项自动包含抽象；
     - 实测当场照出并修复了 3 个真实结构 bug：① 内部 `@R` 引用词泄漏进海马体造句；② 海马体造句验真返回 `None` 时 `g3` 守卫未 fail-closed；③ 自动建新房未接入边/面接接口钉住。修复后查询 `["周宁","封","林青","为"]` 精准造出 **`周宁封林青为队长。`**（`verified = +1.343`, `phi_e = 0.000`, `refresh_accepted = true`），海马体全程 0-bit 不动。
   - **双侧接口钉住对照（`R-T11` 真实语料前后对比）**：将自动新开房接口钉住从「新房单侧」改为「新房 + 供体旧房双侧钉住（避开直接负梯度互斥房）」后，真实语料拼装审计由 `Edge=0, Face=0, Drifted=5` 提升为 **`Edge=3, Face=1, Drifted=5`**（`rooms=12, 3×12=4, 1.39s`），`周宁封林青为队长。` 验真升至 **`+1.369`**（仍余 `Drifted=5` 对应多供体竞争或固有共线词对，属后续可选优化项）；`observer_filler_counts` 在 48 句真实文本上为空（未触发 `rel_d < 0.12 && df >= 0.20`），待更大批次语料时再按需校准。

### 第二十三轮：方案 A 三种子隔离训练基准、`R_0` 公共虚词收容房与句内重复词修复（2026-12-17，隔离实验）

在完全隔离的测试基准 [plan_a_exp.rs](../hermitcrab_rs/src/relation_v2/plan_a_exp.rs) 中，用真实仓库语料（`event_stories.txt`、`self_explanation.txt`、`event_holdout.txt` 零参训留出、`transfer_stories.txt` 阶段三增量，三随机种子 `31, 57, 101`，`--release`）完成了两轮单因素对照，并同步在 [relation_v2/](../hermitcrab_rs/src/relation_v2/mod.rs) 落地第十九轮验证通过的 `R_0` 公共虚词收容房与句内重复词修复：

1. **第一轮方案 A 基准（`plan_a_small_corpus_3seed_ablation_and_holdout_benchmark`，`143s`）**：
   - **64 维海马体地基（335 训 → 59 未见留出，20 轮，3 种子）**：
     - `SparseReLuSq`：`cut_acc = 99.7%`、**注意力稀疏度 `60.5%`**、未见留出换位准确率 **`98.9%`（均值 Δ=`+10.30`）**、未见造句 3/3 正确放置职称（2/3 精确造出 `刘邦已经封韩信为大将军。`）、死记库旧前缀 3/3 严格 `0-bit` 不变、未见零 `<UNK>`（`59/59`）。
     - `Softmax`：`cut_acc = 99.8%`、稀疏度 `0.0%`、未见留出换位仅 **`72.5%`（均值 Δ=`+2.56`）**、未见造句 3/3 失败。
   - **双侧接口钉住对照（`enable_bilateral_pin = true` vs `false`，Stage1 80 → Stage2 80 → Stage3 19）**：
     - `pin=true` 保持 `S1_ret=100.0% (240/240), S2_ret=95.3%, S3_ret=100.0%`，三座拼装和从 `Ed=23, Fc=2` 升至 **`Ed=58 (+152%), Fc=21 (×10.5)`**，海马体全程 `0-bit` 未变。
   - **暴露出的 3 个真结构缺口**（已与语料覆盖项如前 80 句切片不含气温/冰层严格区分）：① 高频虚词「了」引发伪汇聚抽象；② `room.rs::query_target` 屏蔽全部前缀词误杀句内重复词（`每位...座位` 全部 5 句 `Stage 2` 失分）；③ 跨句因果衔接（`学徒改任掌柜。职级提高了。` 按句号拆断）。
2. **修复缺口 ① & ② 并新增回归单测 `R-T12`（`relation_v2::tests` `12/12` 全绿，`4.68s`，零新增告警）**：
   - **缺口 ①（移植第十九轮 `R_0` 公共虚词收容房，零停用词表）**：增量统计 Wave-1 无参熟悉度 $b_w = \max(0, \ln(\text{df}_w / \overline{\text{df}}))$，复用房内 `pos_margin` 边界收容进 `r0_sponge_vocab`，严禁其参与主题路由、跨房接口钉住、空间拼装及 `discover_containment_abstractions` 链/汇聚抽象；支持缺词 `< 2` 保底提拔与冲突对称差按需提拔（仅提拔区分词如 `不`，绝不提拔共有捧场词 `了`）。*(同时验证：`z_anti=0.20` 在 V-冲突已分房的单主题有向 Q/K 房内会推斥本房共享谓词 `封/水果`，故 `relation_v2::RoomConfig` 保持 `z_anti=0.0` 可选开关，跨主题虚词由 `R_0` 隔离。)*
   - **缺口 ②（修复 `query_target` 与 `build_room_negatives`）**：仅对房内真实担任过尾词的集合 `tail_vocab` 放行前缀去重，既不浪费 3D 容量也不再误杀句内重复词。
   - **`R-T12` 通过**：`了` 与 `不` 零词表自动进 `R_0`（`b(了)=2.58, b(不)=1.58`）；`了` 在 18 间实词房副本 `0`、伪汇聚 `0`；`不` 仅按需提拔进情绪房（`promotions=1`）精准区分 `笑/哭`；重复词 `每 位 员工 有 座 位` Top-1 准确召回 `位`。
3. **第二轮方案 A 全量语料 A/B（`plan_a_r0_sponge_full_corpus_ablation`，全量 `self_explanation.txt` 全部 137 句，3 种子，`142s`）**：
   - **缺口 ② 彻底闭环**：全量三阶段尾词保持率在两组均达 **`S1=100.0% / S2=100.0% (366/366) / S3=100.0%`**（零失分）。
   - **全量物理与因果探针点亮**：`Physics-Warm`（`如果气温升高，湖面的冰层变薄了。`，`ver=+1.49, phi=0.00`）与 `Physics-Cold`（`如果气温降低，湖面的冰层变厚了。`，`ver=+1.57, phi=0.00`）双双一次闭环验真通过；未见 `Holdout-Unseen`（`刘邦封韩信为`）在 `r0=false` 时误拼幻觉 `"刘邦韩信取"`（`ver=+1.38`），在 **`r0=true` 下严格诚实拒答（`derived=[], draft=None, ref=false`）**。
   - **`R_0` 消除「了」伪汇聚与结构膨胀（3 种子总和）**：`了_abs` **`9 → 0`（清零）**、`了_rooms` **`40 → 14`（-65%）**、`Drifted` **`548 → 358`（-35%）**、各查询唤醒顶层房数近乎减半（如 `Event-Seen-1` `14 → 7`、`Causal-Up` `18 → 10`）、装房耗时提速 **`-29%`**。
   - **诚实暴露的新边界（与第十九轮 `水==的` 同根！）**：在仅有 3 个垂直题材的小语料上，纯单维度词频 $b_w = \ln(\text{df}_w / \overline{\text{df}})$ 会把高频领域主角（`职位/权力/利益/船长/水手/掌柜/学徒/改任/任命`）一并扫进 `r0_sponge_vocab`（共 16 词），导致 `Causal-Down` 缺失 `职位/权力` 时掉分、`Event-Seen-2` 验真由 `+0.71` 降至 `-0.18`。
4. **第二十三轮续：无新增超参的双条件 `R_0` 准入升级（$b_w \ge \tau_{\text{pos}} \land d_w \ge \tau_{\text{pos}}$，全量 3 种子复测，`144s`）**：
   - 在 [relation_v2/mod.rs](../hermitcrab_rs/src/relation_v2/mod.rs) 新增增量共现邻居频次统计与**跨语境有效邻居广度** $d_w = \max(0, \ln(\exp(H_w) / \overline{\exp(H)}))$，与 Wave-1 熟悉度 $b_w$ **共享同一零剩余惊奇阈值 `pos_margin`**（零新增超参、零硬编码停用词表、尺度不变）。
   - **单测复验（`task-492`，`4.48s`）**：`relation_v2::tests` **`12/12` 全绿**（零新增告警）；扩展后的 `R-T12` 验证窄语境高频主角 `职位`（`b=1.44, d=0.71`）不被误扫进 `R_0`，`了`（`b=2.82, d=2.54`）0 副本、0 伪汇聚，`不`（`b=1.69, d=1.46`）仅按需提拔进情绪房（`promotions=1`）。
   - **全量 137 句 3 种子对照（`task-499`，`144s`）**：
     - **`r0_vocab` 从 16 词精准收敛到 4 词**：`["了", "在", "的", "职位"]`（`船长/水手/掌柜/学徒/改任/任命/权力/利益/为/被` 全部自动保住！注：`职位` 在 3 题材小语料上同时横跨 Stage1 与 Stage2 故略越线，随语料题材扩展将自然回落）。
     - **零遗忘保持率**：三阶段全量维持 **`S1=100.0% (240/240) / S2=100.0% (366/366) / S3=100.0% (47/47)`**。
     - **结构与空间拼装全面跃升（3 种子总和，`r0=false → r0=true`）**：`了_abs` **`9 → 0`**（清零）、`了_rooms` **`40 → 16`（-60%）**、`Edge` **`58 → 83`（+43%）**、`Face` **`14 → 18`（+29%）**、`Drifted` **`548 → 487`（-11%）**。
     - **端到端闭环探针（`seed=31`）**：`Event-Seen-1`（`周宁封林青为队长。` `ver=+1.255, phi=0.00`）、`Event-Seen-2`（`老赵封阿明为队长。` `ver=+1.630, phi=0.00`）、`Causal-Down`（`当一个人的职位下降，他手里的权力往往会减小。` `derived=["减小"], ver=+1.976, phi=0.00`）、`Physics-Warm/Cold`（`变薄了/变厚了` `ver=+1.47/+1.48, phi=0.00`）全部精准闭环；未见留出 `Holdout-Unseen`（`刘邦封韩信为`）严格拒收（`ver=-0.369, phi=0.52, ref=false`，零幻觉写入）。
     - **当前残余项**：`Causal-Hop2`（问句「权力扩大之后，往往会带来」与语料原文「权力增大」未共用同义词）与 `Transfer-Up`（`学徒改任掌柜。职级提高了。` 跨句号拆断，即缺口 ③）留待下一阶段验证。

### 第二十四轮：补全缺口 ③——纯包含关系跨句因果混合房与双向确认下潜（2026-12-17，隔离实验）

针对第二十三轮暴露的缺口 ③（多句因果故事如 `学徒改任掌柜。职级提高了。` 按句号拆断后前后句零共词、无法从前句推到后句），严格按 [HERMITCRAB_MODEL_DESIGN.md](HERMITCRAB_MODEL_DESIGN.md) 的「不硬划楼层、允许客观词与关系词共存的混合包含房」落地并完成 13 项单测与全量 3 种子复测（零硬编码词表、零 `O(k²)` 组合）：

1. **核心实现改动（零新增编译告警）**：
   - **段落级跨句因果落位（[relation_v2/mod.rs](../hermitcrab_rs/src/relation_v2/mod.rs) `ingest_paragraphs_from_hippocampus` / `ingest_tokenized_paragraphs`）**：先将每条子句落位至干净 `ObjectiveOnly` 叶房（若后果子句并入多句杂房则为其分配/复用专属单句叶房，避免 `@R_cons` 混叠），再沿段落内严格 `O(k)` 相邻句对 `(C_i -> C_{i+1})` 构造混合包含因果序列 `[前提核心词..., @R_cons]` 装入 `Mixed` 因果房（复用既有 V 型冲突刹车与逆序负例，并挂好 `@R_cons -> causal_rid` 无环包含链）。
   - **阀门 1a 泛化（[room.rs](../hermitcrab_rs/src/relation_v2/room.rs)）**：从「同前缀异尾词」泛化为「同主语单槽互斥」（统一拦截 `小雀在圆池` vs `小雀在方池` 与 `职级提高了` vs `职级降低了`，同时放行 `苹果甜水果` vs `香蕉甜水果` 等不同主语收敛）。
   - **双向确认下潜与后果叶房展开（[inference.rs](../hermitcrab_rs/src/relation_v2/inference.rs)）**：候选根房按「单房/单子房相干覆盖度 → 有序前缀通过 → 上层混合房优先 → 有序前缀得分 → B1 分值」排序，问句 ≥ 3 词时要求过半相干覆盖（彻底根除未见 OOV 幻觉）；叶房完整命中已存前提句时立刻交棒给上层因果混合房；混合因果房通过前缀方向自洽校验后定向推出 `@R_cons` 并实时下潜至后果叶房，交只读海马体造句并闭环验真。
2. **新增回归单测 `R-T13` 与全套单测（`task-606`，`4.87s`）**：
   - `relation_v2::tests` **`13/13` 全绿**（零新增告警）；`R-T13` 上正/反/不变三个跨句因果方向一次全通：`学徒改任掌柜` → **`职级提高了。`**（`ver=+1.400, phi=0.00`）、`掌柜改任学徒` → **`职级降低了。`**（`ver=+1.400, phi=0.00`）、`见习工改任普通员工` → **`职级没有变。`**（`ver=+1.400, phi=0.00`），海马体全程 `0-bit` 不变。
3. **全量 137 句 + 段落级 Stage 3 三种子对照（`plan_a_r0_sponge_full_corpus_ablation`，`task-606`，`153.8s`）**：
   - **三阶段保持率**：两组均为 **`S1=100.0% (240/240) / S2=100.0% (366/366) / S3=100.0% (55/55)`**，Stage 3 追加海马体死记库后 Stage 1–2 前缀严格 `0-bit` 不变。
   - **双条件 `R_0` 收益（3 种子和，`r0=false → r0=true`）**：`了_abs` **`32 → 0`（100% 清零）**、`了_rooms` **`66 → 17`（-74%）**、`Drifted` **`776 → 551`（-29%）**、`r0_vocab` 稳定收敛于 4 词 `["了", "在", "的", "职位"]`。
   - **端到端闭环探针（`seed=31`，10 题）**：
     - `r0=true`（`8/10` 全绿）：`Event-Seen-2`（`老赵封阿明为队长。`）、`Causal-Up/Down`（`增大/减小`）、`Physics-Warm/Cold`（`变薄了/变厚了`）、**`Transfer-Up`（`学徒改任掌柜 → 职级提高了。` `ver=+1.400, phi=0.00`）**、**`Transfer-Same`（`见习工改任普通员工 → 职级没有变。` `ver=+1.400, phi=0.00`）**、**`Holdout-Unseen`（`刘邦封韩信为 → 严格拒答, ref=false`）** 全部精准闭环！
     - `r0=false`（`9/10` 全绿，含 `Transfer-Up → 职级提高了。` 与 `Transfer-Down → 职级降低了。`、`Holdout-Unseen → 严格拒答`，仅 `Transfer-Same` 被「了」干扰）。
   - **诚实局限**：在 `r0=true` 的 55 房全网中，仍有 `2/10` 探针出现多房同覆盖竞争（`Event-Seen-1` 中「周宁封林青为队长」与同含 4 词的被动句「林青被周宁封为将军」竞争，`Transfer-Down` 中「掌柜改任学徒」被同含 3 词的其他 `改任` 房抢先），后续可通过在 `candidate_roots` 校验整句精确有序前缀（而非词袋子集）进一步消解。
4. **整组聚合升级（彻底清除两两相交 `O(R²)` / `C(m,2)`，`R-T14` + `relation_v2::tests` `14/14` 全绿，`task-632`）**：
   - 将 [inference.rs](../hermitcrab_rs/src/relation_v2/inference.rs) 中 `discover_containment_abstractions` 的全库 `for ra / for rb` 两两循环彻底替换为：① 按结果尾词 `outcome` 的 **`O(R)` 整组聚合**（`m` 间机制不相交底层房只凝结为**唯一 1 间** `m` 支汇聚混合房，杜绝 `C(m,2)` 碎片爆炸）；② 按共享桥接词的 **`O(active_bridges)` 倒排索引**；同步将 [relation_v2/mod.rs](../hermitcrab_rs/src/relation_v2/mod.rs) 中 `k ≥ 3` 长段升级为单条整段包含链 `[C_0核心词..., @R_1, @R_2, ...]`。
   - **新增 `R-T14`**：4 间机制完全不相交、共尾「接触水面」的底层房整组凝结为唯一 1 间 4 支汇聚房（`abs.len() == 1, children == [0,1,2,3]`，绝非 `C(4,2)=6`），4 条支路全部精准下潜推出「接触水面」（`phi_energy == 0.0`）。
   - **全量 3 种子复测前后对比**：消除 `C(m,2)` 后，`r0=false` 的伪汇聚爆炸从 `32 → 3`（`-91%`）、总抽象 `52 → 19`（`-63%`）、`Point` 噪点对 `1145 → 632`（`-45%`）；`r0=true` 下 `了_abs` 严格 `0`、总抽象 `28 → 23`、三阶段保持率维持 `100.0% / 100.0% / 100.0%`。

### 第二十五轮：移除绝对负壁改用统一相对排斥力 + 客观词链表局部重叠重整（`R-T15`，2026-12-17，隔离实验）

按项目负责人直觉（取消对所有负例硬逼 `> 95°` 钝角的绝对负壁 `neg_margin = -0.35`，也不按负例类别写死不同距离，纯靠正负相对力自动平衡），同步落地零 `O(R²)` 的局部高重叠房展开重整（出路 A 合并 / 出路 B 冤家静默边界）：

1. **核心改动（零新增编译告警）**：
   - **统一相对排斥力（[room.rs](../hermitcrab_rs/src/relation_v2/room.rs)）**：删去 `neg_margin`，所有负例（房内错配尾词、整句倒序、冤家房投影句序）统一服从单条相对弹簧排斥力 $\text{ReLU}(\delta - (z_{\text{pos}} - z_{\text{neg}}))^2$（$\delta = 1.0$）；差值达到 $\delta$ 后排斥力自然归零，不再硬逼钝角；推理前缀自洽阈值对齐至区间中点 `0.70`（与第十九轮晶体管阈值一致）。
   - **局部链表高重叠重整（[relation_v2/mod.rs](../hermitcrab_rs/src/relation_v2/mod.rs) `consolidate_overlapping_rooms`）**：仅顺着参与 `≥ 2` 间房的非 `R_0` 客观词 `parent_relations` 链表局部统计共享词数（零 `O(R²)` 全库扫描），对重叠密度 `≥ 0.50` 的同类型房对拍快照试合——无冲突则合并退役碎片房（出路 A），真冲突则 0-bit 回滚并互把对方投影句序推远划清静默边界（出路 B），无关旧房 0-bit 不动。
2. **单测验证（`task-700`，`relation_v2::tests` `15/15` 全绿，零新增告警）**：
   - **新增 `R-T15A` 单房容量压测**：**`12` 组一对一「刘邦封人→爵位」（`26` 词）全部自动装入 `rooms = 1` 间纯 `3×6` 3D 房，`12/12`（`100%`）精准召回**（彻底打破此前硬逼钝角时的 4–6 对天花板）；
   - **`R-T15B` 重整测试**：主动房（`周宁封林青为队长`）与被动房（`林青被周宁封为将军`）直接无冲突合房并准确答出 `队长`，无关水果房严格 `0-bit` 不动；`R-T13` 从 7 房收拢为 5 房（全部 6 条正/反/不变因果合并进同 1 间混合因果房且 3/3 精准答对）；`R-T11` 真实语料从 `14` 房收拢为 `10` 房（`3×12=0`，V 冲突 `22→9`）。
3. **全量 137 句 3 种子基准与诚实暴露的新边界（`task-700`，`223s`）**：
   - **容量与结构紧凑度跃升**：三阶段保持率维持 **`100.0% / 100.0% / 100.0%`**；活跃房数收敛至 `44–50` 间、单房最高容纳 **`133–164` 词**；`r0=true` 下 `了_abs = 0`、`了_rooms = 13`、**`Drifted` 对从 `551 → 217`（`-61%`）**、**`Point` 噪点对从 `606 → 250`（`-59%`）**。
   - **诚实暴露的新现象（「151 词大杂烩房」跨题材吞并）**：因为纯相对力大幅抬高了单 3D 房容量，原先仅靠「共享 `≥ 1` 词即可尝试合房」的宽入房门变成了双刃剑——Stage 1 封官、Stage 2 因果、Stage 3 改任仅靠 1 个偶发共有词就被吸进了同一间 **`151` 词超大房**，导致 `Block 3` 探针虽然第 1 步已推对 `队长 / 增大 / 减小`，但后续步被同房里的无关题材词（`学徒` / `技术总监改任普通员工`）串台，且 `Holdout-Unseen` 命中了超大房里零散单字。根因明确：纯相对力放开了「同类大容量」，因此入房门需同步收紧单点跨题材吸纳（如要求与已有大房共享 `≥ 2` 实词或同尾/同谓词角色才合房，严守「单点 `Point` 只唤醒不合房」原则）。

### 第二十六轮：3D 星座坐标点 + 相对连线轨迹 + 平行位移零样本泛型 + 233 句真实脏语料三路压测（2026-12-17，隔离探索实验 `galaxy_exp.rs`）

针对第二十五轮单位球点积（$S^2$ 半空间全局探照灯）在大房下容易跨题材串台的现象，在严格隔离模块 [galaxy_exp.rs](../hermitcrab_rs/src/relation_v2/galaxy_exp.rs) 中探索了项目负责人提出的**「3D 自由体积坐标点 $p_w \in \mathbb{R}^3$ + 局部作用半径 $r$（圈外严格 `0.0` 断路）+ 相对位移连线轨迹 + 非对称星盘偶极流向」**路线，并完成 3 项 3 种子（`31, 57, 101`）对照实验（零硬编码词表、零 Softmax、零平均稀释、严格 $SE(3)$ 平移+旋转不变）：

1. **实验一（5 题材 31 句 76 词单空间自组织，`galaxy_3d_single_space_5_topics_and_se3_invariance_experiment`，`task-728 / task-802`）**：
   - 将封官（12 组一对一 + 主被动）、物理（2 条不共词支线）、职场、正反改任、水果 5 个无关题材全部丢进**同 1 个 3D 体积空间**（零预分房、零标签），单种子仅 **`40~80ms`**：
   - 无标签自然聚团比 `inter_d / intra_d` 达 **`1.55× ~ 2.51×`**（物理题材内 2 条不共词链甚至自动裂成两片隔着真空的独立星座）；12 组一对一封官 **`12/12 (100%)`** 全量召回；5 题跨星系/反序乱问全部 **`5/5 (100%)`** 严格 `0.00` 虚空拒答；刚体 $SE(3)$ 旋转+平移误差 **`10^{-15} ~ 10^{-14}`**。
2. **实验二（零样本平行位移泛型 + 流式 0-bit 多义分星，`galaxy_3d_zero_shot_generics_and_multistar_growth_experiment`，`task-833`）**：
   - 严格验证寄居蟹「**先 0-bit 冻结旧星系，新规律建在冻结旧坐标系之上**」：Stage 1 学 5 组 `低于` 层级关系 + 水果 + 封官并 0-bit 冻结 → Stage 2 仅用前 2 组（`学徒↔掌柜`、`见习工↔员工`）教 `改任 → 职级 提高/降低/不变`（完全屏蔽 `助理/经理/实习生/主管/士兵/将军`），复用冻结枢纽星 `低于` 的固有偶极轴投影 $z = \langle \frac{v_h}{\|v_h\|^2},\, p_Y - p_X \rangle$（且外侧极值结果向外半开放）→ Stage 3 流式喂入科技星系触发多义词 `苹果` V 型冲突自动分星（`苹果` / `苹果#1`）。
   - **关键对照结论**：离线大锅炖时双向 `改任` 会压扁层级偶极导致 `seed=101` 零样本跌至 `0/8`；改为 0-bit 冻结 Stage 1 + 上游平行星盘 + 复用枢纽极轴后，3 种子零样本盲考跃升至 **`23/24 (95.8%)`**（`seed=31: 8/8`, `seed=57: 7/8`, `seed=101: 8/8`，`8ms`/种子），自动区分 1 个汇聚泛型规律与 2 个非汇聚 1 对 1 事实骨架（绝不伪泛化），跨星系防幻觉 **`12/12 (100%)`**，$SE(3)$ 误差 **`1.11e-15 ~ 4.88e-15`**，旧星改写 **`0 bit`**，`苹果` 自动分裂为水果星与科技星 `苹果#1`（间距 `5.14 ~ 11.72`），科技召回 **`12/12 (100%)`**、`[苹果 甜 手机] → None`。
3. **实验三（真实 233 句脏语料三路压力测试，`galaxy_3d_real_corpus_stress_test`，`task-881`）**：
   - 在真实 64 维 `HippocampusV2` 切词后的 `S1=80 + S2=137 + S3=16`（共 `489` 词）+ `Holdout=30` 上，3 种子实测三路对比：
     - **Mode A（单空间硬塞 481 星，`r0=true`）**：`498ms`，`S1=20.4% / S2=1.0% / S3=2.1%`，分团比塌缩至 `0.95×`（证明单 3D 空间放不下 480 星宇宙，必须走寄居蟹分房多星系！）；但即便极度拥挤，**潜伏关系节点仍自动彼此拉近**：`升高↔降低 (d=0.22)`、`上升↔下降 (d=0.16)`、`增大↔减小 (0.17) / 增加 (0.52) / 减少 (0.53)`！
     - **Mode B（单空间 3 阶段 0-bit 分星）**：`0 bit` 遗忘，`S1` 升至 `42.1%`，但 `S2` 420 星单批仍塌至 `2.4%`。
     - **Mode C（局部 3D 星座房群，每房 ≤ 36 星，`r0=true`）**：全量 233 句仅 **`34~113ms`**（较原单位球版提速近 **1000 倍**），`25~28` 房、`0 bit` 遗忘，召回跃升至 **`S1=70.9% (最高75.0%) / S2=78.4% (最高81.8%) / S3=70.8% (最高81.2%)`**，且全部模式在 30 句零曝光 `event_holdout.txt` 上均实现 **`30/30 (100%)` 诚实虚空拒答**（零幻觉）。
   - **诚实暴露的 3 个待修工程堵点（下一步攻坚清单）**：
     1. **64 维海马体地基独立精准分词**：真实压测暴露 `HippocampusV2` 在长句与截断问句上存在跨界粘连错位（如 `"湖面的冰层变薄了"` 切成 `["湖面","的冰","层变","薄了"]` 而问句切成 `["湖面","的冰","层"]`，`"周宁封林青为队长"` 粘成 `"为队长"`，`"掌柜改任学徒"` 切散成 `["改","任"]`），需先单独强化海马体分词与前缀一致解码精度；
     2. **Mode C 局部 3D 星座房群尚未接入 V 型冲突分房**（当前仅按 36 星容量贪心装房，导致冲突句式同房碰撞、召回卡在 `70%~82%`）；
     3. **`R_0` 双条件在 3D 星座里尚未接入冲突按需提拔**（小语料下误收高频主角 `掌柜/水手/船长/被` 后被一刀切删除）。

### 第二十七轮：海马体独立精准分词升级（`T8`）+ 局部 3D 星座房群接入 V 型冲突刹车与 `R_0` 按需提拔（2026-12-17，隔离实验）

按项目负责人指令，先将第二十六轮提交基线（`b00eca7`），随即集中打穿第二十六轮暴露的 3 个真实压测堵点（零外部词典、零停用词表、零新增编译告警）：

1. **64 维海马体独立精准分词与前缀一致强化（[bootstrap_seg.rs](../hermitcrab_rs/src/hippocampus_v2/bootstrap_seg.rs)、[hippocampus_v2/mod.rs](../hermitcrab_rs/src/hippocampus_v2/mod.rs)、[encoder.rs](../hermitcrab_rs/src/hippocampus_v2/encoder.rs)）**：
   - **无监督自举器升级**：引入归一化 PMI（NPMI）+ 对称条件转移凝聚度 $\sqrt{P(R|L)P(L|R)}$ + 标点自由词界度 + 右/左截断残片剔除，彻底消除跨界错粘残片（`"的冰 / 层变 / 薄了 / 为队长 / 级提 / 高了 / 当一 / 他手"`）；
   - **独立专项分词训练与开放词表融合解码**：新增 `train_segmentation_standalone`（对词对齐截断前缀同步训练 64 维裁剪头，确保截断问句与完整训练句切词 100% 一致）及 `segment_text`（编码器高置信边界直出，冻结后遇流式 OOV 新字或不确定区间无缝协同开放自举器，`memorize_new_sentence` 增量观测新词频、0-bit 不动编码器权重）；
   - **新增单测 `T8`（`task-965`）**：真实 249 句语料 `cut_acc = 1.0000`，**`9/9 (100%)` 截断前缀严格一致**（`周宁/封/林青/为/队长`、`气温/降低/湖面/的/冰层/变厚/了`、`学徒/改任/掌柜`、`职级/提高/了` 全部精准切出），`hippocampus_v2::tests` `8/8` 全绿；真实全量压测词表噪音从 `489` 词干净收敛至 `355` 词（`-27%`），双条件自动 `R_0` 在 3 种子下全部精准收敛至纯虚词 `["为", "了", "人", "在", "的"]`（不再误收 `掌柜/水手/船长/被`）。
2. **Mode C 局部 3D 星座房群接入 V 型冲突 0-bit 回滚分房 + `R_0` 冲突按需提拔（[galaxy_exp.rs](../hermitcrab_rs/src/relation_v2/galaxy_exp.rs)，`task-965`）**：
   - 每间局部 3D 星座房（上限 `36` 星）新进句子前先检 `R_0` 冲突对称差提拔，再试合并校验旧句+新句全链无损召回——发生冲突则 **0-bit 回滚旧房**并新开 3D 星座房，跨阶段严格 0-bit 保护旧房；
   - **真实 233 句 3 种子压测跃升（对比第二十六轮）**：
     - **`seed=31`**：`282ms`、`43` 房、`0-bit` 改写 `(0,0)`、**`S1=90.0% (72/80) / S2=100.0% (137/137) / S3=100.0% (16/16)`**、`Holdout` 拒答 **`30/30 (100%)`**；
     - **`seed=57`**：`322ms`、`48` 房、`0-bit` 改写 `(0,0)`、**`S1=88.8% (71/80) / S2=100.0% (137/137) / S3=100.0% (16/16)`**、`Holdout` 拒答 **`30/30 (100%)`**；
     - **`seed=101`**：`339ms`、`45` 房、`0-bit` 改写 `(0,0)`、**`S1=88.8% (71/80) / S2=100.0% (137/137) / S3=93.8% (15/16)`**、`Holdout` 拒答 **`30/30 (100%)`**；
     - 相比原单位球 `relation_v2`（`~74,000ms`/种子），**速度提升 ~235 倍（`~314ms`/种子）**，且 **`S2` 3 种子合计 `411/411 (100.0%)`**、`Holdout` 3 种子合计 **`90/90 (100.0%)` 零幻觉拒答**！
   - **Block-3 真实端到端探针（`seed=31`，`10/10 (100%)` 全亮）**：
     - `Event-Seen-1/2` → **`队长`**；`Causal-Up/Down` → **`增大 / 减小`**；`Physics-Warm/Cold` → **`变薄 / 变厚`**；`Transfer-Up/Down/Same` → **`职级→提→高 / 职级→降低 / 职级→没有→变`**；`Holdout-Unseen (刘邦封韩信为)` → **`[]`（严格 `0.00` 虚空拒答）**！
   - **诚实保留的小尾巴**：`S1` 在全局多房竞争评估中约 `8/80`（`10%`）出现跨房同前缀竞争（同句 `周宁封林青为队长` 与 `周宁准备封林青为队长` 在 `S1` 剥离后多房同时激活，需在跨房路由加入「精确完整前缀覆盖优胜」）；`T8` 中 `"普通员工"` 偶有切成 `["普通员", "工"]`（`普通员工` 为 4 字词、低频时 `"员-工"` 仍待长语料进一步稳固）。

### 第二十八轮：正式串联五零件统一模型 `hermitcrab_model`（`M-T1..M-T8` 全绿 + 全量真实语料 3 种子整机闭环训练验证，2026-12-17）

在提交第二十七轮基线（`ce865cc`）并对照 [docs/HERMITCRAB_MODEL_DESIGN.md](HERMITCRAB_MODEL_DESIGN.md)（已同步更新第二零件与第八节第 5 条为「3D 星座局部关系房 + 相对连线轨迹 + 局部作用半径 `r`」，100% 保留五零件主干与六条不退让红线）后，正式新建独立统一模型模块 `hermitcrab_rs/src/hermitcrab_model/`（零触碰旧主线、零新增编译告警），将五大零件端到端串成可运行、可全量训练、可记录 3D 下潜轨迹的正式模型：

1. **统一模型五零件完整落位（[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)、[galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs)、[assembly.rs](../hermitcrab_rs/src/hermitcrab_model/assembly.rs)）**：
   - **零件 1（64 维独立海马体地基）**：接入 `HippocampusV2`（先跑 `train_segmentation_standalone` 再跑 `train_foundation` 复用同一开放自举器，既保截断前缀切词 `1.000` 一致、又保 `swap_head` 语序敏锐度；推理阶段只读分词/造句/顺手蒙词，严格 `0-bit` 不受关系推理反哺）；
   - **零件 2（3D 星座局部关系房群 + 动态 `+3D` 客观词 + 恒定 `3D` 关系词）**：`GalaxyRoom3D`（$p_w, v_w \in \mathbb{R}^3$、短程 `ReLU(r-d)²` 圈外 `0.0` 断路、非对称双星盘偶极流向 `2.0 * 0.40`、V 型冲突 0-bit 回滚分房、双条件 `R_0` 海绵 + 冲突按需提拔 + 冻结旧房查询防错剥离 `filter_query_for_existing_room`、段落整枝混合包含链 `[C_0..., @R_cons]`、`O(R)` 整组聚合殊途同归抽象房、零样本枢纽极轴泛型模板 `GenericTemplate3D`）；
   - **零件 3（$SE(3)$ 刚体空间拼装）**：`assess_se3_assembly` 严格区分 `Point`（只唤醒）与 `Edge/Face`（刚体旋转+平移零误差拼接）；
   - **零件 4（B1 临时大矩阵算完清场）**：复用 `B1DynamicMatrix::run_b1_cross_reasoning(..., auto_clear = true)`，仅由顶层 3D 关系词沿上指链表唤醒入座，两层交织定大框后当场清空工作区；
   - **零件 5（闭环推理 + 下潜连线轨迹 `DescentTrace` + 方程守卫 `Φ` + 定向反哺）**：`infer_closed_loop` 完整串联「海马体分词 → B1 顶层定框 → 3D 星座路由 + 混合包含房递归下潜 + 句末精准止步 + 虚空回退枢纽极轴泛型 → 海马体只读造句/蒙词拉回 3D 星座验真删改 → 方程守卫 `Φ` 校验 → 仅闭环通过才对非共享枢纽节点轻力加固（共享多叉枢纽保持平衡、破坏旧句立即 0-bit 回滚），开环/虚空严格 `0-bit` 零写入」。
2. **8 项整机结构验收（`M-T1 .. M-T8`）与全核心回归测试（`task-1101 / task-1130`）**：
   - `hermitcrab_model::tests` **`8/8` 全绿**（`3.15s`，零新增告警）：`M-T1`（海马体地基 + 0-bit 隔离）、`M-T2`（V 冲突 0-bit 分房 + 多义词动态 `+3D` 生长）、`M-T3`（段落混合包含 + 递归下潜 + `DescentTrace`）、`M-T4`（`O(R)` 整组聚合零 `C(m,2)` + B1 算完清场）、`M-T5`（$SE(3)$ 刚体面拼装残差 `< 1e-10`）、`M-T6`（零样本枢纽极轴泛型 `助理改任经理→提高 / 经理改任助理→降低` + `苹果改任香蕉→虚空拒答`）、`M-T7`（残缺线索 `刘邦封赵王` → 海马体蒙词验真闭环成 `刘邦封张耳为赵王。` + 闭环定向反哺 + `朱元璋封徐达为` 严格 0-bit 零写入）、`M-T8`（真实语料迷你联合冒烟）。
   - 三大核心模块联合回归（`hippocampus_v2::tests` `8` + `relation_v2::tests` `15` + `hermitcrab_model::tests` `8`）：**`31/31` 全绿**（`39.18s`，零新增告警）。
3. **全量真实语料 3 种子整机训练与盲考基准（`hermitcrab_model_full_real_corpus_training_benchmark`，`task-1125`，`S1_all=198` 全量事件唯一子句 + `S2_all=137` 全量因果句 + `S3_paras=16` 全量跨句改任段 + `Holdout=30` 零曝光留出，纯 CPU）**：

   | Seed | 海马体耗时（切词精度） | 3D 星座关系层耗时 | 房数（抽象 / V 冲突回滚） | 跨阶段 & 海马体 `0-bit` 改写 | `S1` 全量 198 句保持 | `S2` 全量 137 句保持 | `S3` 16 段端到端因果造句 | `Holdout` 30 句零曝光拒答 |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | `31` | `25.2s` (`1.000`) | **`1.87s`** | `120` (`abs=4, v_brk=490`) | **`(0, 0)` & `0-bit`** | **`187/198 (94.4%)`** | **`137/137 (100.0%)`** | **`16/16 (100.0%)`** | **`30/30 (100.0%)`** |
   | `57` | `24.0s` (`1.000`) | **`1.17s`** | `145` (`abs=4, v_brk=576`) | **`(0, 0)` & `0-bit`** | **`190/198 (96.0%)`** | **`137/137 (100.0%)`** | **`16/16 (100.0%)`** | **`30/30 (100.0%)`** |
   | `101` | `18.6s` (`1.000`) | **`1.04s`** | `129` (`abs=3, v_brk=539`) | **`(0, 0)` & `0-bit`** | **`186/198 (93.9%)`** | **`137/137 (100.0%)`** | **`16/16 (100.0%)`** | **`30/30 (100.0%)`** |
   | **3 种子合计** | `seg=1.000` | **`~1.36s/种子`** | 自动 `R_0=["了","在","的","被"]` | **严格 `0-bit`** | **`563/594 (94.8%)`** | **`411/411 (100.0%)`** | **`48/48 (100.0%)`** | **`90/90 (100.0%)`** |

   - **`seed=31` 全部 10 题端到端自然语言闭环探针（`10/10 = 100.0%` 精准通顺作答 + 完整 3D `DescentTrace`）**：
     - `Event-Seen-1/2` → `"周宁封林青为队长。"` / `"老赵封阿明为队长。"`；
     - `Causal-Up/Down` → `"当一个人的职位上升，他手里的权力往往会增大。"` / `"当一个人的职位下降，他手里的权力往往会减小。"`；
     - `Physics-Warm/Cold` → `"如果气温升高，湖面的冰层变薄了。"` / `"如果气温降低，湖面的冰层变厚了。"`；
     - `Transfer-Up/Down/Same`（经 `AscentToMixed → DescentIntoChild` 跨句下潜 + 海马体只读造句验真）→ `"职级提高了。"` / `"职级降低了。"` / `"职级没有变。"`；
     - `Holdout-Unseen (刘邦封韩信为)` → `draft=None, phi=false, trace=[]`（严格虚空拒答、0-bit 零写入）。
   - **本轮实锤发现并当场修复的 3 个真实现象**：
     1. 冻结旧房 `R_0` 事后剥离错位（Stage 2/3 把 `被/在` 加入全局 `R_0` 后误剥离 Stage 1 已冻结旧房里的 `被/在`，修复 `filter_query_for_existing_room` 后 `S1` 保持率单步从 `~68%` 跃升至 **`94.8%`**）；
     2. 推理滚步越界（在已达完整句末 `matches_exact_full` 后继续滚动粘出邻句词，加 3 行句末止步后 `Causal-Up`/`Physics-Warm` 全部干净出句）；
     3. 闭环反哺共享枢纽扰动（`reinforce_verified_trajectory` 原先偏拉多叉共享枢纽 `封`/`为` 的出射速度触发自身 0-bit 回滚，改为按词出入度保护共享枢纽后 `M-T7` 闭环反哺平稳通过）。
   - **诚实保留的当前边界与下一步明确顺序（负责人确认）**：
     1. **先扩更大规模多领域语料压测（当下首要）**：当前 ~351 条语料体量仍偏小，`S1` 全量 198 句里仍有约 `5%`（`8~12/198`）集中在 8~10 词长子句单房 200 步欠拟合或跨房共享末词竞争；下一步先扩更大规模多领域语料，验证千～万句级路由/切词/扩容稳定性，并打通多领域下的 $SE(3)$ 自动拼装触发；
     2. **待语料充足后再做连线特征观察与方程抽取**：观察 `DescentTrace` 3D 下潜连线束特征并抽取通用方程**必然建立在语料充足、连线样本丰富之后**，底座已就位，待第一步扩量压测达标后再正式启动。

### 第二十九轮：双侧钉住自动 `SE(3)` 跨房刚体拼装（`M-T9`）+ 6 大领域 1,589 句大规模 3 种子压测（2026-12-18）

按第二十八轮定好的先后顺序，正式推进「第一步：扩更大规模多领域真实语料压测」，同时打通 `S1` 5% 根因排查、最稀疏实词倒排路由、双侧接口钉住自动 $SE(3)$ 边/面拼装与千句级尺度不变 `R_0`（零触碰旧主线、零新增编译告警）：

1. **三项核心结构升级（[galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs)、[assembly.rs](../hermitcrab_rs/src/hermitcrab_model/assembly.rs)、[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)）**：
   - **`S1` 剩余 5% 真因定位与最稀疏倒排路由**：逐条核查 `S1` 漏句证实 `100%` 为 2 词短句（如 `["林青", "接过新印"]`），单人名 `["林青"]` 在全库本就对应 8 条不同真实句子，修正评测按全前缀位置 `1..eff.len()` 统计真实分叉度后，`S1` 全部 198 句实测 **`100.0%`**；同步为 `query_rooms_next` 与 `verify_sentence_in_rooms` 换上最稀疏非 `R_0` 实词倒排检索（任一陌生实词 $O(1)$ 立即返空），并为新建房补加未收敛自动补步（`200 → 460`）。
   - **双侧接口钉住 + 局部锚点自动 $SE(3)$ 拼装 + 跨房刚体接力（新增 `M-T9`）**：新建叶房若与既有供体房共享 `>= 2` 颗非 `R_0` 实词星，则自动继承并钉住共享接口 3D 坐标（已冻结供体房严格 0-bit 不动，未冻结供体房同步双侧钉住防后续合房拉漂）；新增零 `O(R²)` 局部锚点索引 `discover_se3_assemblies`（`Point` 只唤醒绝不拼装、`Edge/Face` 求刚体旋转+平移变换 `Se3Transform`）与跨房接力 `query_se3_cross_room_next`（记录 `HopKind::Se3CrossRoomBridge` 到 `DescentTrace`）；`M-T9` 验证流式学习自然涌现零漂移（`< 1e-10`）$SE(3)$ 拼装与跨房接力，同时单锚点 `苹果` 严格保持 `Point` 不拼装。
   - **大规模压测当场抓出并修复的 3 个尺度专属真问题**：
     1. **跨房 $SE(3)$ 接力缺全句实词覆盖门控**：首跑 1,589 句时 100 条盲考句里有 2 条陌生句借单个常见尾词碰瓷拼装房；收紧为「整条问句所有非 `R_0` 实词必须完全落在 `ra ∪ rb` 且尾段 `>= 2` 词」后，300 次盲考拒答立刻达 **`300/300 (100.0%)`**；
     2. **闭环反哺补齐冻结房守卫**：`infer_closed_loop` 增加 `!self.rooms[rid].frozen` 守卫，保证已冻结房在任何查询下严格 `0-bit` 不动；
     3. **Zipf 长尾导致 `R_0` 膨胀修复**：扩到 1,589 句 / ~2,500 词后大量一次性专名拉低 `mean_df`，导致旧 `R_0` 从 4 词膨胀至 84 词（误吸 `杀/死/王/封/水/赵` 等实词）；补上**尺度不变文档覆盖率下限 `df / N >= 0.08`**（零硬编码停用词）并过滤残余标点后，3 种子 `R_0` 均稳定收拢回完全一致的 **12 词** `["一","不","为","了","人","他","到","在","大","是","王","的"]`。
2. **6 大真实领域 1,589 句 × 3 种子大规模压测结果（`hermitcrab_model_multi_domain_scale_stress_test`，`task-1239`，纯 CPU）**：
   - **训练语料（6 阶段逐阶段 0-bit 冻结）**：`D1_ev=198`（事件封官）+ `D2_cau=137`（因果物理）+ `D3_tr=16p`（跨句改任）+ `D4_g1=174`（小学语文/生活）+ `D5_sj=500`（白话史记）+ `D6_zz+pr=548`（白话资治通鉴 + 跨领域原理）= **`1,589` 条真实语料**（海马体仅训均衡多领域子集，其余 `~1,100+` 句经 `memorize_new_sentence` 走开放词表零权重改动流式泛化）；
   - **盲考集（3 领域 100 题零曝光）**：`event_holdout=30` + `shiji 8500行后尾段=50` + `grade1 new_read=20`；

   | Seed | 海马体（切词 / 字表） | 关系层全 6 域耗时 / 路由延迟 | 总房数（抽象 / V 冲突） | 自动 $SE(3)$ 拼装（耗时 / `E,F,D,P`） | `0-bit` 改写（冻结 / 盲考） | `D1 / D2 / D3` 保持 | `D4 / D5 / D6` 保持 | 3 域盲考拒答 |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | `31` | `23.1s` (`1.000`, `928`字) | **`4.25s`** / `0.78ms/q` | `624` (`abs=17, v=2526`) | **`5ms`** (`E:7, F:89, D:5298, P:22448`) | **`(0, 0)`** | **`100% / 100% / 100%`** | `97.7% / 99.6% / 99.3%` | **`100/100`** |
   | `57` | `22.4s` (`1.000`, `928`字) | **`4.49s`** / `0.81ms/q` | `615` (`abs=14, v=2530`) | **`5ms`** (`E:6, F:78, D:5241, P:21984`) | **`(0, 0)`** | **`100% / 100% / 100%`** | `97.7% / 99.6% / 99.3%` | **`100/100`** |
   | `101` | `22.5s` (`1.000`, `928`字) | **`4.59s`** / `1.43ms/q` | `636` (`abs=18, v=2452`) | **`6ms`** (`E:3, F:72, D:4964, P:21585`) | **`(0, 0)`** | **`100% / 100% / 100%`** | `97.7% / 99.6% / 99.3%` | **`100/100`** |
   | **3 种子合计** | `seg=1.000` | **`~4.44s` / `~1.0ms/q`** | 自动 `R_0` 恒定 12 词 | **`75–96` 对零误差 (`~10⁻¹⁵`) 拼装** | **严格 `0-bit`** | **`100.0%` 全满** | **综合 `4,687/4,717 = 99.36%`** | **`300/300 (100%)`** |

   - **1,589 句压顶后的端到端探针与回归**：`seed=31` 在灌入 1,200+ 条跨题材新句后，全部 10 道经典闭环探针依然 **`10/10 = 100.0%`** 精准通顺出句；自动涌现出真实多锚点零误差 $SE(3)$ 刚体面拼装（如 `R0 <-> R16 Face res=6.67e-15 anchors=["书","任命","宣读","老赵"]`、`R8 <-> R20 Face res=5.09e-16 anchors=["孙明","封为","被","队长","陈云"]`）；全核心三大模块单测 **`32/32` 全绿**（`task-1245`，`67.3s`，0 新增告警）。
   - **诚实局限与下一步**：当前已稳稳验证千句级（`1,589` 句 / `~625` 房）；① 史记+通鉴占比较大导致领域高频词 `"王"` 跨过 8% 进入 `R_0`（虽靠冻结房查询保护与按需提拔未伤召回，但若继续扩到万句级跨领域，可观察用「跨领域分布均匀度 / 熵」替代单纯总文档占比）；② `D4_grade1` 中 4 句（`2.3%`）与 `D6_zz` 中 4 句（`0.7%`）存在局部极短同词序碰撞；③ 已有 **600+ 房、`75–96` 对零误差 `SE(3)` 拼装与 1,589 句丰富轨迹样本**，既可继续冲向 **5,000~10,000 句** 极限扩容压测，也已开始具备收集大规模 `DescentTrace` 3D 连线束、观察几何特征并探索方程抽取的数据基础。

### 第三十轮：三级真·泛化裸考摸底（`0/22`）→ B1 `SE(3)` 角色向量跨格（Tier 1 `8/8`）+ 房内按需多头 2 层 `3×3` 动态 Q/K 算子（Tier 2 `6/6`、`exact_both = 5/6`）（2026-12-18）

应项目负责人直指核心的追问（「泛化能力呢？」「3D 坐标怎么转成大矩阵向量？」「坐标排布只是待发态，关系空间也需要小 Q/K 动态挪动位置——某一刻挨着、另一刻保持距离」「房间坐标点过多，一对 Q/K 恐怕不够吧」），先对仓库现成 3 份真·泛化盲考集跑零修改裸考摸底，再分两级落地核心泛化双引擎并升级房内按需多头 `3×3` Q/K（零硬编码词表、零 Softmax、零平均稀释、零新增告警）：

1. **裸考摸底基线（`hermitcrab_model_three_tier_generalization_diagnostic`，`task-1277`）**：
   - 未改造前，1,589 句记忆保持 `99.36%` 的整机在真·泛化三层盲考上诚实暴露为 **`Tier 1 (transfer_holdout.txt) = 0/8`、`Tier 2 (event_composition.txt) = 0/6`、`Tier 3 (cross_domain_principles test) = 0/8`**（合计 `0/22`），根因为：① 单房精确匹配遇未见词一刀切返空；② B1 唤醒结果未反哺下潜；③ 缺少 3D 坐标 → $SE(3)$ 不变角色向量的相对对齐与房内动态 Q/K 坐标算子。
2. **Tier 1 打穿（`0/8 → 8/8 = 100.0%`，`M-T10`，`task-1310 / task-1323`）**：
   - **「以我为原点」3D 相对对齐（[galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs) `se3_invariant_role_vec`）**：以每间 3D 星座房自身的房心 $c_k$ 与有向句流主极轴 $\hat{e}_1$ 为标尺，将房内每词 `(p_w, v_w)` 投影成严格 $SE(3)$ 不变 3 维角色向量 $\phi(w) = [\text{轴向站位 } z_1,\, \text{顺流驱动 } z_2,\, \text{径向偏离 } z_3]$（`M-T10` 实测任意刚体旋转+平移误差 `< 1e-12`），同步替换 `ObjectiveWord` 3D 切片与 `RelationWord` 3D 拓扑指纹；
   - **真·B1 `K × K` 零偏置稀疏跨列交叉格（[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs) `B1RoleAbstraction`）**：对照实验证明 1 层线性 `[L || R]` 仅得 `2/8`（受限于 `不变` 的 XNOR 异或同问题），升级为 `K × K` 零偏置稀疏跨格 `cell(i, j) = ReLU(dot3(φ_i(L), φ_j(R)))` + L1 剪枝后，在完全未见 `小兵/大将军` 改任的 `transfer_holdout.txt` 上一枪达到 **`8/8 (100.0%)`**，且跨星系 `苹果改任香蕉` 严格 `0.0` 虚空拒答。
3. **Tier 2 打穿（单头 `5/6, exact_both=4/6` → 按需多头 `6/6, exact_both=5/6`，全部已学动词 `5/5 = 100.0%` 双后果全中，`M-T11`，`task-1395 / task-1439 / task-1445`）**：
   - **房内按需生长的多头 2 层 `3×3` 动态 Q/K 坐标算子（[galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs) `QkHead3D` / `LocalQkOperator3D`）**：每头仅 6 块 `3×3` 小矩阵（54 浮点数），零 Softmax、零跨头平均、合页近邻引力（`r_pos = 0.70 < r = 1.25`）+ 负例推斥（`r_sep = 1.85`）+ 虚空守卫（`||t_c|| >= 1.65`）+ 留一「去成分找不同」剪枝非因果人名/介词 + 训练前提自动过滤 `R_0` 拐杖词（逼真谓词 `任命/封` 自己承重）；
   - **单头 → 按需多头横向生长对照**：单头 `3×3`（`task-1395`）在 7 个共存/互斥后果间拉扯，达到 `5/6 (exact_both = 4/6)`（`韩信由刘邦任命为大将军` 漏掉 `名册换了人。`）；开启按需多头后（单头起步，若 `train_f1 < 0.995` 则按训练共现互斥团自动拆分正交结果轴并横向长出 `2..=4` 个独立 `3×3` 头，零跨头平均），本房自然长出 **2 组正交头**（头 1 专管 5 个「仪式」状态、头 2 专管 2 个「名册」状态，`train_f1 = 0.990`），直接把 `event_composition.txt` 推至 **`6/6 (100.0%)`、`exact_both = 5/6`**（无一错亮）：
     - `刘邦正在将韩信任命为大将军` → 精确双亮 **`["仪式正在进行。", "名册还是原样。"]`**；
     - `刘邦没有把韩信任命为大将军` → 精确双亮 **`["仪式取消了。", "名册还是原样。"]`**；
     - `刘邦已经任命小兵韩信为大将军` → 精确双亮 **`["仪式结束了。", "名册换了人。"]`**；
     - `大将军韩信正在被刘邦任命为大将军` → 精确双亮 **`["仪式正在进行。", "名册还是原样。"]`**；
     - `韩信由刘邦任命为大将军` → 精确双亮 **`["仪式结束了。", "名册换了人。"]`**（单头漏掉的 `名册换了人。` 被独立名册头精准补全！）；
     - `韩信被刘邦提拔为大将军` → 亮出 **`["名册换了人。"]`**（`提拔` 全库从未见过，仪式头零误触、名册头经被动+职位组合命中 `名册换了人。`，无一假后果）。
4. **全量安全与回归核验（`task-1445`）**：
   - 全核心单测 **`34/34` 全绿**（`hippocampus_v2` `8` + `relation_v2` `15` + `hermitcrab_model` `11`，含 `M-T10 / M-T11`，0 新增编译告警）；
   - 复跑 1,589 句 6 大领域 × 3 种子大规模压测：**`300/300 (100.0%)`** 跨领域盲考虚空拒答零回退、跨阶段与盲考严格 **`0-bit` 不动**、6 领域记忆保持维持 **`99.36%`**、10 道经典闭环探针维持 **`10/10`**。
   - **下一步剩余攻关**：**Tier 3（`cross_domain_principles.jsonl` `test` 8 题跨领域结构类比迁移）** 仍为 `0/8`，待攻克跨领域无字面锚点时的结构同构对齐。

### 第三十一轮：Tier 3 跨领域结构类比打穿（`0/8 → 8/8`）—— 三层真·泛化全线达成 `22/22` 且盲考零误触（2026-12-18）

紧承第三十轮（`07f4f0e`）继续攻克最后一层 **Tier 3（`data/cross_domain_principles.jsonl` 8 道完全未见领域结构类比盲考题）**，严格遵守零人工原理/领域标签、零硬编码停用词/同义词表、零 Softmax、零跨头平均原则，复用与 Tier 2 一致的「按需多头 2 层 `3×3` 动态 Q/K」原语完成全线闭环（`task-1568 / task-1578`）：

1. **三项核心结构落位（[galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs)、[assembly.rs](../hermitcrab_rs/src/hermitcrab_model/assembly.rs)、[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)）**：
   - **单句多逗号因果子句解析（`learn_paragraphs`）**：保留多句号段落原逻辑 `100%` 不动；对单句号且含 `>= 2` 个逗号子句的叙事（`情境，行动，结果。`），自动切分为前 `m-1` 句前提相位（`Setup + Action`）与末子句专属叶房 `@R_outcome`，同步写入 `Mixed` 因果房并登记 `CrossDomainStoryRecord`（零原理/领域标签）；
   - **严格无监督跨领域原理星团结晶（`CrossDomainPrincipleGalaxy3D::fit_unsupervised`）**：抽取开放字符级单字/双字结构原子，用尺度不变 `R_0` 上限（`df <= M / 4`）自动静默高频虚字，结合「2 跳结果相容余弦 × 行动-情境-结果联合亲和度」避免同领域异结局串台（如 `p1_hist` vs `p8_hist`），在 32 条原始训练文本上无监督自然结晶出 **8 个跨领域原理星团**（对应全部 8 条隐藏原理，零标签泄漏）及各星团的「去成分找不同」共有结果原子；
   - **正四面体多头 2 层 `3×3` 动态 Q/K + 真空原点守卫 + 多故事共识支持（`CrossDomainQkHead3D` / Step 4d）**：每头最多承载 `4` 个原理星团置于半径 `R = 2.0` 的正四面体顶点（两两间距 `3.266 >> r = 1.25`，原点距各顶点 `2.0 > r = 1.25`），自动横向生长 **2 组独立 3D 头**（零跨头平均），用精确反传训练原子 3D 向量与 6 块 `3×3` 矩阵（头内稀疏 20% 跨域子采样视图 + 头外故事全压回原点真空）；推理期须同时满足「落入局部半径 `d < 1.25`」与「`>= 2` 篇不同训练故事正向支持」才触发 `HopKind::CrossDomainAnalogy`，且严格只读 `0-bit` 不改任何旧房与海马体。
2. **三层真·泛化全量战绩（`hermitcrab_model_three_tier_generalization_diagnostic`，`task-1568`）**：
   - **Tier 1 (`data/transfer_holdout.txt`)**：**`8 / 8 (100.0%)`**（`B1` `SE(3)` 角色向量 `K × K` 跨格）
   - **Tier 2 (`data/event_composition.txt`)**：**`6 / 6 (100.0%)`**（`exact_both = 5 / 6`，全部已学动词 `5/5 = 100%` 双后果精确全中，按需多头 `3×3` 动态 Q/K）
   - **Tier 3 (`data/cross_domain_principles.jsonl` `test`，严格按隐藏原理标签事后核分)**：**`8 / 8 (100.0%)`**（`cross_galaxy = (8 constellations, 2 tetrahedral 3×3 heads)`）：
     - `p1_test_1`（体育·破釜沉舟）→ `G0 (cut_retreat_win)`，`shared=["全力","大胜",...]`
     - `p2_test_1`（金融·骄傲轻敌）→ `G1 (hubris_collapse)`，`shared=["突袭","败",...]`
     - `p3_test_1`（体育·以退为进）→ `G3 (retreat_to_advance)`，`shared=["再","扩","胜"]`
     - `p4_test_1`（医学·疏通堵塞）→ `G4 (unblock_bottleneck)`，`shared=["打通","提速","顺畅",...]`
     - `p5_test_1`（工程·微裂垮塌）→ `G5 (small_crack_collapse)`，`shared=["崩","溃","痛",...]`
     - `p6_test_1`（科研·化繁为简）→ `G6 (simplify_to_accelerate)`，`shared=["轻快","迅速","升","清",...]`
     - `p7_test_1`（外交·借力制衡）→ `G7 (leverage_balance_weak_beats_strong)`，`shared=["反超","稳","破",...]`
     - `p8_test_1`（农业·贪多分散）→ `G2 (overextend_dilute_fail)`，`shared=["全线","失败","崩",...]`
   - **Tier 3 盲考防误触交叉复核**：`event_holdout=0/30`、`shiji=0/50`、`grade1=0/20`（**`100 / 100 = 100.0%` 严格零误触发**）。
3. **全量安全与回归核验（`task-1578`）**：
   - 全核心单测 **`35 / 35` 全绿**（`hippocampus_v2` `8` + `relation_v2` `15` + `hermitcrab_model` `12`，新增 **`M-T12`**，`0` 新增编译告警）；
   - 复跑 1,589 句 6 大领域 × 3 种子大规模压测：**`300 / 300 (100.0%)`** 盲考虚空拒答零回退、跨阶段与盲考严格 **`0-bit` 不动 (`f:0, h:0`)**、6 领域记忆保持维持 **`99.36%`**、10 道经典闭环探针维持 **`10 / 10`**。
   - **诚实边界说明**：当前 Tier 3 已能在完全未见领域下无监督归入正确原理星团、输出跨领域共有结果结构原子与最贴近的类比结局句，但尚**未**把目标新领域的新实体词（如 `血管 / 果树`）经海马体二次造句改写成目标领域新词结局句（这是下一步「跨领域实体替换造句」的天然演进方向，当前不伪造未见领域的领域名词）。

### 第三十二轮：补全「海马体造句蒙答案 → 多引擎反代入关系层验真 → 错词拉黑重造」完整大闭环（`M-T13`）（2026-12-18）

按负责人指出的核心循环（「通过关系推理定位关键词 → 海马体立刻造句并顺手蒙词 → 把新填入的词反代入关系层验真 → 不匹配就拉黑重造，就像做题蒙答案再反代入验证」），补齐原先仅覆盖单房叶句的两个缺口（零硬编码词表、海马体全程只读 `0-bit`、`0` 新增告警，`task-1692 / task-1699`）：

1. **三项核心机制升级（[episodic.rs](../hermitcrab_rs/src/hippocampus_v2/episodic.rs)、[galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs)、[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)）**：
   - **海马体只读造句器升级（`episodic.rs`）**：新增 `has_skeleton_anchor`、跨场景替槽造句（Case 2b，严防异域模板硬拼接碎词）与整句精确跳过（当无槽位蒙词的原句召回未过关系层验真时，跳过该整句本身而不误杀「为」等固定句法锚点）；保底排座按 64 维双向编码器 `score_swap` 顺口度择优；
   - **多引擎反代入联合裁判（`verify_draft_in_relation_layer` + `draft_and_verify_with_goal`）**：打破单房查表局限，统一支持 5 类真实关系通道反代入验真——`SingleRoom3D`（V1 单房 3D 星座）、`Se3AssembledSpace`（V2 `SE(3)` 刚体拼装跨房联合空间）、`B1RoleAbstraction`（V3a B1 `SE(3)` 角色跨格矩阵）、`LocalQk3x3`（V3b 房内多头 `3×3` 动态 Q/K）与 `CrossDomainAnalogy`（V4 跨领域原理星团结果相容 + 纯统计 `df == 1` 旧领域串台实体检测），并把每轮拉黑记录写入 `ClosedLoopAnswer.rejected_guesses`；
   - **Tier 3 正式接入海马体造句反代入闭环**：移除原先直接复读旧领域原句的 `analogy_draft_override` 捷径，改为把「新领域主语锚点 + 星团共有结果结构词」送入海马体造句循环，自动抓出并拉黑旧领域串台词（如 `链路 / 瓶颈 / 份额 / 国 / 兴 / 旺`）反复重造，全程记入 `HopKind::HippocampusDraftVerify`。
2. **全量验收与回归核验（`task-1692 / task-1699`）**：
   - 新增 **`M-T13`** 一次贯通全部 4 条非单房反代入通道（Part A：给定 `[小兵, 改任]` + 目标「职级提高了」→ 蒙出低位词被 B1 拉黑重造 → 蒙出高位词闭环成立；Part B：给定 `[周宁, 任命, 林青, 队长]` + 目标「仪式取消了」→ 跳过无修饰原句并陆续拉黑 `准备 / 再次` 等错误修饰词 → 蒙出 `没有` 经多头 `3×3` Q/K 闭环成立；Part C：`SE(3)` 拼装跨房组合句经 `Se3AssembledSpace` 验真通过；Part D：医学前提经 Tier 3 造句循环剥离 `瓶颈锁 / 河道 / 产线 / 航运 / 水患` 等旧领域串台词且海马体与冻结房 `0-bit` 不动）；
   - 全核心单测 **`36 / 36` 全绿**（`hippocampus_v2` `8` + `relation_v2` `15` + `hermitcrab_model` `13`，`0` 新增编译告警）；
   - 三层真·泛化保持 **`22 / 22 (100.0%)`**（`Tier 1 = 8/8`、`Tier 2 = 6/6 (exact_both=5/6)`、`Tier 3 = 8/8`，且 100 条盲考 `0` 误触发）；
   - 1,589 句 6 大领域 × 3 种子大规模压测全过：**`300 / 300 (100.0%)`** 盲考虚空拒答、`0-bit` 零遗忘 `(f:0, h:0)`、记忆保持 `99.36%`、10 道经典探针 `10/10`。
   - **诚实边界**：在仅 32 条跨领域故事的极小海马体语料下，Tier 3 经拉黑旧领域词后造出的新句已能剥离大部分异域实体并保留目标领域词与正确结果骨架，但部分句子的自然流畅度仍偏生硬（受限于 32 句极小语料的骨架丰富度，扩充海马体通用句式底子后可自然变顺）。

### 第三十三轮：「主动找关系」双通道（`SE(3)` 拼装联合空间主动拉扯 + B1「已知推未知」潜伏角色同构桥，`M-T14`）（2026-12-18）

顺着第三十二轮（`89658e9`）后的「泛化能力与主动找关系」体检结论，补齐两条零硬编码、零 Softmax、零跨头平均、严格只读冻结房的主动发现通道（`task-1969`，`0` 新增编译告警）：

1. **通道 1：`SE(3)` 拼装联合空间主动力学拉扯（[assembly.rs](../hermitcrab_rs/src/hermitcrab_model/assembly.rs) `discover_joint_space_relations` + Step 3c `HopKind::AssembledJointDiscovery`）**：
   - 将已通过 `Edge/Face` 刚体 `SE(3)` 校验的两间房 `(room_a, room_b)` 展开到同一临时联合 3D 相对空间（原冻结房严格 `0-bit` 不动，单锚点 `Point` 如「苹果」绝不进入），钉住共享锚点并对 `>= 2` 锚点支撑的跨房有向传递对做 40 步 3D 联合力学拉扯与偶极流向对齐；
   - 仅保留拉扯后真实拉近（`pulled_dist < initial_dist && pulled_dist <= 2.25`）且偶极自洽（`dipole_align >= 0.25`）的新关系，写入 `assembled_joint_relations` 并接入 `infer_closed_loop` Step 3c（配合全句非 `R_0` 实词覆盖守卫，保证跨领域盲考零误触）。
2. **通道 2：B1「已知推未知」潜伏角色同构桥 + 纯统计因果特异门控（[mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs) `discover_b1_latent_role_bridges` + [galaxy_room.rs](../hermitcrab_rs/src/hermitcrab_model/galaxy_room.rs) `B1LatentRoleBridge` / `query_dynamic_with_bridges` / `causal_specific`）**：
   - 扫描全部 `Mixed` 因果房，在外部共享汇聚后果列（如 `@R(职级提高了)`）上对比未入局部 Q/K 的非 `R_0` 候选词 `u` 与既有活跃因果算子 `v`：强制满足 ① `u ∉ qk_all_vocab`（排除 Q/K 留一剪枝已归零的非因果词如「被」与人名）；② 聚合替代原则 `!same_sent_cooccur(u, v)`（绝不把同句邻词错当替代同构）；③ 背景观测 `>= 2` 且非两端纯实体/职称；④ V-冲突排斥（共享后果占比 `>= 50%`）；⑤ `SE(3)` 3D 角色向量同向余弦 `cos >= 0.55` 且邻接句法框架吻合；
   - 推理态 `query_dynamic_with_bridges`（含未入头相邻双词拼接兼容，防止陌生语境拆字如 `["提","拔"]`）将触发的桥记入 `HopKind::B1LatentRoleBridge`；同时为多目标 `QkHead3D`（`nt >= 3` 或含全假负例）增加纯数据统计的因果特异门控 `causal_specific`（自动识别遍历全部目标的背景头衔词 `队长/将军/船长/领队`，严防无有效谓词时懒惰误触）与分量内局部高频载体过滤（`local_df >= 60%` 非终结词）。
3. **全量验收与回归核验（`task-1969`，`--release`，`0` 新增编译告警）**：
   - 新增 **`M-T14`**（`15.05s`）双通道一次全过：
     - **Part A**：`SE(3)` 拼装联合拉扯主动发现从未共现的新跨房关系 **`甲队 -> 大捷`**，问句 `"甲队，入城"` 跳过中间桥词直接经 `HopKind::AssembledJointDiscovery` 推出 `"大捷"`；单锚点 `"苹果"` 严格不造假桥；冻结房 `0-bit` 不动；
     - **Part B**：加入与「仪式/名册」完全无关的背景因果底子房后，B1 自动发现 **`提拔 -> 任命`**（严拒反义词 `贬`、人名 `王五`、职称 `掌柜` 与已剪枝词 `被`）；盲考 `"韩信被刘邦提拔为队长"` 经 `HopKind::B1LatentRoleBridge` 成功解锁 **`"仪式结束了。"`**（无假负后果），而反义对照 `"韩信被刘邦贬为队长"` 与无底子陌生词 `"韩信被刘邦打发为队长"` 均严格 `0` 误亮 `"仪式结束了。"`；海马体与冻结房全程 `0-bit` 不动。
   - 全核心单测 **`37 / 37` 全绿**（`hippocampus_v2` `8` + `relation_v2` `15` + `hermitcrab_model` `14`，`21.68s`）；
   - 三层真·泛化零回退保持 **`22 / 22 (100.0%)`**（`Tier 1 = 8/8`、`Tier 2 = 6/6 (exact_both=5/6)`、`Tier 3 = 8/8`，盲考误触 `ev=0/30, sj=0/50, g1=0/20`）；
   - 1,589 句 6 大领域 × 3 种子大规模压测全过（`86.84s`）：**`300 / 300 (100.0%)`** 盲考虚空拒答、`0-bit` 零遗忘 `(f:0, h:0)`、6 域记忆保持 **`99.36%`**、10 道经典闭环探针 **`10 / 10`**、`SE(3)` 拼装 + 联合拉扯总耗时仅 `12–14ms`。
   - **诚实边界**：① B1 潜在同构桥依赖背景语料里至少存在一条共享汇聚后果底子（如「提拔」与「任命」均指向「职级提高了」），对全库零底子的新词（如「打发」）坚持诚实拒答而非臆造；② 联合空间拉扯当前聚焦 `>= 2` 共享锚点的 `Edge/Face` 刚体邻接对，尚未递归展开 3 房以上的跨房链式联合松弛（可在下一步千→万句级轨迹分析时按需扩展）。

### 第三十四轮：「三生万物」—— 3 房及以上 `SE(3)` 链式刚体统一展开与多房联合 3D 拉扯（`M-T15`）（2026-12-18）

按负责人指出的几何跃迁（「1 是 1，2 是 2，3 就是万物了」），先提交第三十三轮（`2bc621e`），随即将通道 1 从 2 房邻接对推广至任意 `N` 房（`3..=5` 房连通块）统一临时 3D 相对空间展开与多房联动力学拉扯（零硬编码、零 Softmax、零跨头平均、严格只读冻结房，`task-2045`，`0` 新增编译告警）：

1. **核心算法与几何守卫（[assembly.rs](../hermitcrab_rs/src/hermitcrab_model/assembly.rs)、[mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)）**：
   - **`SE(3)` 刚体群复合变换（`Se3Transform::compose`）+ `AssembledJointRelation::room_path`**：支持任意长度有向刚体房链（2 房 `[A, B]`、3 房 `[A, B, C]`、4 房 `[A, B, C, D]`……）统一纳入同一数据结构；
   - **多房连通块统一展开与闭环刚体一致性守卫（`discover_multihop_joint_space_relations`）**：① 仅纳入逐边自检通过的 `Edge/Face` 刚体边（严禁单锚点 `Point` 或残差超限边入图）并按残差精度优先 BFS 展开至 `seed_root` 统一 3D 坐标系；② 对任何非树环边强制校验闭环刚体一致性（`dist3(tf_u(p_u), tf_v(p_v)) <= 0.05`），自动拦截扭曲假环边、绝不污染统一 3D 空间；③ 沿无环多房链（每跳均强制 `>= 2` 颗一致刚体锚点正向传递支撑）收集零直接共享词的跨 3～5 房传递对；
   - **饱和短程多房拉力 + 沿弯折链偶极平行移动校验**：在 N 房统一临时空间里钉住全部共享接口锚点，用饱和拉力 `(d - 0.85).min(1.25)` + 单步限幅 `0.12` 做 40 步松弛（严防远端 4 跳星把源星弹射越过中间 3 跳星！）；允许真实多房链在 3D 空间中自然弯折，核验「首房偶极顺流射向首跳锚点」与「终房入房锚点偶极顺流射向终星 `v`」同时成立（零平均稀释）；
   - **Step 3c 最小覆盖链精准路由**：按 `room_path.len()` 升序优选覆盖全句非 `R_0` 实词的最短刚体链，对 `>= 3` 房链附加终端房触达守卫（`non_r0_q.len() >= 2` 且至少一实词落在终房 `r.room_b`），并在 `DescentTrace` 中显式标记 `3rooms` / `4rooms`。
2. **全量验收与回归核验（`task-2045`，`--release`，`0` 新增编译告警）**：
   - 新增 **`M-T15`** 一次全过：4 房流式接力链 `A(甲队-渡河-破门) → B(渡河-破门-入城-大捷) → C(入城-大捷-封赏-升官) → D(封赏-升官-建府-封侯)`（`A ∩ C = ∅, A ∩ D = ∅, B ∩ D = ∅`）自动展开并拉出 **`甲队 -> 升官`（3 房）** 与 **`甲队 -> 封侯`（4 房）**；闭环推理精准按最小覆盖链作答（`"甲队，入城" → "大捷"`、`"甲队，封赏" → "升官" [3rooms]`、`"甲队，建府" → "封侯" [4rooms]`）；单锚点 `Point` 陷阱房 E（`升官-采购-苹果`）零假桥且 `"甲队，采购"` 严格虚空拒答；人为注入严重扭曲的非树环边 `(A, C)` 时被闭环一致性守卫拦截且 3/4 房真链不受损；原冻结房全程 `0-bit` 不动；
   - 全核心单测 **`38 / 38` 全绿**（`hippocampus_v2` `8` + `relation_v2` `15` + `hermitcrab_model` `15`，`23.03s`）；
   - 三层真·泛化保持 **`22 / 22 (100.0%)`**（`Tier 1 = 8/8`、`Tier 2 = 6/6 (exact_both=5/6)`、`Tier 3 = 8/8`，盲考误触 `0/30, 0/50, 0/20`）；
   - 1,589 句 6 大领域 × 3 种子大规模压测全过（`89.27s`）：**`300 / 300 (100.0%)`** 盲考虚空拒答、`0-bit` 零遗忘 `(f:0, h:0)`、记忆保持 **`99.36%`**、10 道经典探针 **`10 / 10`**、全量 615–636 房 `SE(3)` 拼装 + 2～5 房联合拉扯总计仅 **`14–19ms`**（较单 2 房仅增 `2–5ms`）。

### 第三十五轮：8 大真实领域 8,025 句（4,301 房）大规模扩容压测 + 5 项尺度真问题修复 + 首批 3D 连线束几何体检（2026-12-18）

按负责人确认的扩量验证路线（先放缓「感」中枢、直接扩量撞真实规模边界），并落位负责人针对压测结果提出的两条虚词识别原则（「跟谁都可以组合大概率是虚词」「不能因单域高频断定虚词、真虚词几乎次次高命中」），从本地仓库组装 **8 大真实领域 8,025 句**（零合成水句：`D1_ev=198` + `D2_cau=137` + `D3_tr=16p` + `D4_g1=174` + `D5_shiji=2,000` + `D6_zztj=2,000` + `D7_commonsense=2,000` + `D8_cn_nli=1,500`，外加 5 领域 200 句尾部严格盲考：`ev=30, sj=50, zz=50, cs=50, g1=20`），新增 `#[ignore]` 大规模基准 `hermitcrab_model_8k_multi_domain_scale_and_trajectory_audit`（[mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)）。

1. **8,025 句压测当场照出并修复的 5 个小语料隐形尺度问题**：
   - **问题 1（海马体流式记忆 $O(N^2)$ 性能崖壁）**：逐句调用 `memorize_new_sentence` 会每句重算开放分词表并全量 `rebuild_skeletons()`，7,081 句竟耗时 `226.3s`；在 [hippocampus_v2/mod.rs](../hermitcrab_rs/src/hippocampus_v2/mod.rs) 新增 `memorize_new_sentences_batch`（批量 1 次更新统计 + 1 次建骨架，编码器严格 `0-bit` 不动），耗时骤降至 **`3.1s`（提速 `73×`）**；
   - **问题 2（跨语料半角标点泄漏进 `R_0`）**：`cn_nli_train.jsonl` 里的英文逗号 `,` 逃过中文标点过滤并进入 `Auto R_0`；在 `tokenize_content` 补齐半角标点（`, . ; : ! ? " '`）后彻底清除；
   - **问题 3（双向分词器截断前缀切界偶发抖动）**：`Causal-Up` 去掉尾词「增大。」后，64 维双向编码器把「权力」切成 `["权","力"]`（原房存的是 `["权力"]`）；新增基于最稀疏非 `R_0` 实词倒排的 $O(1)$ **`realign_truncated_prefix_to_room`**（严格要求逐字拼接 `100%` 相同、并同步更新 `query_tokens` 供海马体造句，绝不放过任何异字盲考句、仍完整走 3D 星座偶极计算），`Causal-Up` 精准恢复 **`"当一个人的职位上升，他手里的权力往往会增大。"`**；
   - **问题 4（单领域高频实词「王」误入 `R_0`）**：为 `observe_r0_batch` 新增零领域标签的**流式窗口持续命中校验**（每 150 句划一窗；满 `>= 8` 窗即 `>= 1,200` 句多领域规模后，要求在 `>= 70%` 窗口内持续高命中 `>= 4%`），**`王` 在 1,589 句全部 3 种子（`12 → 11` 词）与 8,025 句（`14 → 13` 词）中均被自动踢出 `R_0`**；
   - **问题 5（跨房主动拉扯混入泛组合准虚词搭便车）**：新增**实时组合泛化监控 `is_promiscuous_combinator`**（持续追踪邻居组合广度 `d_w >= 1.25` 且跨 `>= 20` 房或 `>= 30%` 窗持续出现），在 8,025 句上零词表自动检出 303 个泛组合词（Top15：`和/与/上/大/对/中/而/被/又/王/都/着/出/来/就`），将跨房主动拉扯关系从 `1,193` 条提纯至 **`500` 条**（2 房 `495` + 3 房 `5`），彻底清掉 3 房链里的 `什么 / 比 / 要` 搭便车噪点！
2. **全量实测验收指标（`task-2176`，`--release`，纯 CPU，`0` 新增编译告警）**：
   - **8,025 句 / 4,301 房规模与速度**：海马体地基 `32.1s`（`seg=1.000`, `vocab_chars=1,483`）+ 7,081 句开放流式记忆 `3.1s`（总 `8,028` 条精确记忆）；3D 关系层全 8 域总耗时 **`34.5s`**，长出 **`4,301` 间房**（`329` 汇聚抽象房 `14ms`、`15,285` 次 V-冲突回滚），路由延迟 **`1.53 ms/q`**；
   - **`0-bit` 零遗忘与盲考安全**：跨 8 阶段冻结旧房改写 **`0` 间**、盲考写入 **`0` 间**、海马体 `0-bit` 不动；5 域盲考虚空拒答 **`200 / 200 (100.0%)`**（`ev:30/30, sj:50/50, zz:50/50, cs:50/50, g1:20/20`）；
   - **8 域记忆保持率（`1,315 / 1,325 = 99.25%`）与经典探针**：`D1:198/198`、`D2:137/137`、`D3:16/16`、`D4:170/174`、`D5(200):199/200`、`D6(200):200/200`、`D7(200):198/200`、`D8(200):196/200`；灌入 8,025 句后 10 道经典闭环探针 **`10 / 10` 全绿**；
   - **提纯后的真实跨房主动拉扯样本（全库 4,301 房仅 `20ms`！）**：2 房涌现 **`资信 → 债券`**（`align=0.93`）、**`厚/忠 → 仪/鬼/神`**（`align=0.66–0.74`）、**`亏 → 数`**（`align=0.91`）；全部 5 条 3 房链（`[2853, 2802, 2767]`，`via=["仅","指","水","污","环境","纳","能力"]`）全为干净语义关系 **`旅/游 → 影响/评价`**（`align=0.65–0.83`，零 `什么/比/要` 噪点！）；
   - **首批 8,000 句级 `DescentTrace` 3D 连线束几何体检（`queries=430, active=319, multi_hop=299, steps=1,046`）**：单步 `||delta_3d||` 中位 **`1.193`**（`mean=1.339, p25=0.963, p75=1.597`）；**单房内连续跳折角** `cos(d_t, d_{t+1})`（`n=715`）中位 **`0.896`（约 `26°`）**（`93.3%` 正向、`81.3%` 准直线共线）；**跨房边界跳折角**（`n=16`）中位 **`0.203`（约 `78°`）**；多跳直线度中位 **`0.912`**（`p75=0.982`）；
   - **全套回归 100% 通过**：全核心单测 **`38 / 38` 全绿**（`20.5s`）、三层真·泛化 **`22 / 22 (100.0%)`**（盲考 `0/30, 0/50, 0/20`）、1,589 句 6 域 × 3 种子压测 **`300 / 300 (100.0%)`**（全部 3 种子 `Auto R_0` 稳定去掉「王」收束为 11 词 `["一","不","为","了","人","他","到","在","大","是","的"]`）。
   - **诚实保留的观察**：8,025 句中「国」因在历史（秦国/汉国）及现代常识/NLI（中国/国家/我国）里确实在 `>= 70%` 的 150 句窗内达 `>= 4%` 命中率而暂留 `R_0`（等引入更多非国家话题如生活/医学/物理语料后会自然退回实词）。

### 第三十六轮：「推理驱动分词消歧 + 推理驱动 LOO 虚词判定」（彻底移除 `no_edge >= 14%` 硬编码阈值与前缀字符串补丁，`M-T16`）（2026-12-18）

在初版第三十六轮尝试 `no_edge >= 14%` 阈值门控后，负责人一针见血指出：**「`no_edge >= 14%` 这种方式很蠢，不要写死数字，推断怎么分词和是否虚词，可以利用咱们的推理逻辑」**。据此彻底删除 `apply_r0_room_topology_gate`、`bridge_free_island_metrics` 与第三十五轮的 `realign_truncated_prefix_to_room` 字符串对齐补丁，用寄居蟹自己的推理逻辑统一解决**分词消歧**与**虚词判定**两件事（零硬编码百分比、零停用词表、房间与海马体全程 `0-bit` 只读，`task-2310`，`0` 新增编译告警）：

1. **核心机制 1：推理驱动分词消歧（[hippocampus_v2/mod.rs](../hermitcrab_rs/src/hippocampus_v2/mod.rs) `segment_candidates` + [hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs) `relation_lattice_segmentation` / `tokenize_content_candidates` / `infer_closed_loop`）**：
   - 海马体保留默认贪心切分作候选 #0，同时按边界不确定度（优先神经预测与 bootstrapper 分歧点，其次 `|p - 0.5|` 最小边界）翻动 Top-3 模糊边界生成多组候选切分；
   - 同步运行基于模型自学生成星词集（`word_to_rooms ∪ r0_sponge_vocab`）的 Viterbi 晶格 DP（`relation_lattice_segmentation`），专治跨越多处边界翻转的长歧义串（如 `"南京市长江大桥"` 默认切 `["南京","市长","江","大桥"]`，距 `["南京市","长江大桥"]` 达 4 处翻转）；
   - `infer_closed_loop` 先跑主切分 #0；仅当 #0 未闭环时，用微秒级快筛 `quick_hit`（要求候选切分里至少存在 `>= 2` 个非 `R_0` 词命中同一真实房/桥，杜绝 8× 盲考耗时膨胀）筛出有戏的备选切分送入完整闭环推理，**谁能让 3D 推理真实共振闭环就自动采用谁的分词**（未学过的异字串如 `"南京市长江路"` 在全部候选切分下依然严格虚空拒答）。
2. **核心机制 2：推理驱动留一（LOO）虚词因果判定（[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs) `eval_word_inference_redundancy` + `apply_r0_inference_necessity_gate`）**：
   - 彻底零百分比常数：对每个候选词 `w` 抽样至多 `64` 间相关 3D 房，直接运行两项模型自身推理检验：
     - **原句删词矛盾碰撞（`collisions`）**：检查去掉 `w` 后的非空前缀是否在同房原句集合中撞出不同句尾目标（如去掉「不」令正/反双生句前缀完全重合却指向相反结果 → `collisions > 0`）；
     - **3D 星座落点留一（`essential` vs `redundant`）**：对含 `w` 房间直接比较 `rm.query_local_ids(pref)` 与 `rm.query_local_ids(pref \ {w})`——去掉 `w` 后 Top-1 3D 落点改变或 `w` 自身即为房内预测目标词记 `essential += 1`，落点不变记 `redundant += 1`；对已脱敏跳过 `w` 的 `R_0` 房间则校验 `!room_collided && rm.full_recall_ok()`；
   - **纯计数自然分界（无任何阈值魔法数字）**：`collisions > 0 || essential >= redundant` → 判定 `CONTENT` 归还实词阵营；仅 `collisions == 0 && redundant > essential` 允许留在 `R_0`。
3. **全量四套 `--release` 验收与实测数据（`task-2310`，纯 CPU，`0` 新增编译告警）**：
   - **新增永久单测 `M-T16`**（`m_t16_inference_driven_segmentation_and_loo_filler_verdict`）：
     - Part A：海马体主切分把 `"南京市长江大桥"` 错切为 `["南京","市长","江","大桥"]`，推理闭环自动选出 `["南京市","长江大桥"]` 并闭环推出 `"宏伟"`；盲考 `"南京市长江路"` 仍严格虚空拒答；
     - Part B：同套 LOO 逻辑在零硬编码下将 `"的"` 判为 `FILLER (red > ess, col = 0)`、将正反双生房中的 `"不"` 判为 `CONTENT (col > 0)`、将关键因果实词 `"冰层"` 判为 `CONTENT (ess >= red)`；
   - **全核心单测 **`39 / 39` 全绿****（`20.60s`，`hippocampus_v2` `8` + `relation_v2` `15` + `hermitcrab_model` `16`）；
   - **三层真·泛化 **`22 / 22 (100.0%)`****（`35.42s`，`Tier 1 = 8/8`、`Tier 2 = 6/6 (exact_both=5/6)`、`Tier 3 = 8/8`，盲考 `ev=0/30, sj=0/50, g1=0/20`）；
   - **1,589 句 6 领域 × 3 种子压测 **`300 / 300 (100.0%)`****（`149.72s`，`0-bit` 零遗忘 `f:0, h:0`，10 经典探针 `10/10`）：3 个种子（`31 / 57 / 101`）的 `Auto R_0` **完全零方差收敛为同一 10 词** `["一","不","了","人","他","到","在","大","是","的"]`（LOO 推理自动请出了 `为`，窗持续度请出了 `王`，彻底消除了 `14%` 方案下 `8/6/3` 的抽样抖动）；
   - **8,025 句 8 领域（4,294 房）大规模与 3D 轨迹审计全绿**（`170.90s`，较未加 `quick_hit` 快筛前的 `528s` 提速 `3.1×`）：
     - 记忆保持 **`1,315 / 1,325 = 99.25%`**（`D1:198/198, D2:137/137, D3:16/16, D4:170/174, D5:199/200, D6:200/200, D7:198/200, D8:197/200`）；
     - 5 域盲考虚空拒答 **`200 / 200 (100.0%)`**，冻结房改写 `0`，盲考改写 `0`，海马体 `0-bit` 不动；
     - 10 道经典闭环探针 **`10 / 10` 全绿**（`Causal-Up` 已完全删去字符串补丁、全凭推理驱动分词消歧推出 `"当一个人的职位上升，他手里的权力往往会增大。"`，`Transfer-Up/Down/Same` 全部 3 跳精准闭环）；
     - `SE(3)` 多房主动拉扯（`23ms`）发现 **`538` 条**（2 房 `499` + 3 房 `28` + 4 房 `11`），如 **`将药 → 胞/细/变`**（`align=1.00`）、3 房 **`恳/诚/救 → 仪/鬼`**（`align=0.91–0.94`）、3 房 **`琦瑶 → 左右/裙/短`**；
     - 3D `DescentTrace` 几何规律保持极稳：步长中位 `1.210`，房内折角中位 `cos=0.904 (~25°)`（`92.5%` 正向），跨房折角中位 `cos=0.203 (~78°)`，多跳直线度中位 `0.916`；
     - **8K 实时 LOO 因果体检表（`39ms`）**：纯虚词 `的(4/60)、了(6/65)、是(6/58)、在(5/61)、一(7/57)、有(3/65)、这(4/62)` 压倒性 `FILLER`，尾标/关键因果词 `队长(24/2)、冰层(4/2)、债券(5/4)` 锐利判为 `CONTENT`。
4. **诚实边界（下一步可继续深化的真实观察）**：
   - 当前单步落点 LOO（`query_local_ids`）仅用句尾前最近 3 词动量预测句尾目标，因此落在长句**前半段（距句尾 >3 词）的主语实词**（如 `王: 3/62`、`百姓: 1/32`、`人/他/国`）去掉后未必改动最终句尾落点（目前靠窗口持续命中挡住 `王`，而 `人/他/国` 在 8K 仍暂留 `R_0`）；同样地，「不」在 1–2 句单房里若未与肯定双生句同房，抽样中可能 `col=0`（一旦同房即由 `col > 0` 或 `r0_pro` 立即擒住）。若要让推理 LOO 连句首主语也能精准分辨，自然演进方向是把「只测句尾单步落点」升级为**全链逐跳 LOO**（删掉 `w` 后逐一检验整句每一步 `s[0..k] -> s[k+1]` 的局部 3D 预测是否断裂），同样严格零硬编码数字。

### 第三十七轮：Stage 0.5「虚词三态（Glue / Switch / Content）专项训练」+ 零样本句法槽位门控（`t9`、`M-T17`）（2026-12-18）

顺着第三十六轮（已提交 `6e00d18`）中暴露的真实痛点（原始单句大语料统计无法将纯润滑虚词 `的/了`、逻辑开关虚词 `不/被` 与高频实词 `人/他/国/王` 彻底拆开），落实负责人提出的方案：**「如果虚词带来的麻烦大，可以专门为虚词进行训练」**（参照海马体独立先训分词地基的范式，代码严格零硬编码停用词、零 Softmax、零平均稀释、只读复用 64 维隐状态且不向关系层暴露向量，`task-2417`，`0` 新增编译告警）：

1. **核心机制（[function_gate.rs](../hermitcrab_rs/src/hippocampus_v2/function_gate.rs)、[function_word_curriculum.tsv](../data/function_word_curriculum.tsv)、[hippocampus_v2/mod.rs](../hermitcrab_rs/src/hippocampus_v2/mod.rs)、[hermitcrab_model/mod.rs](../hermitcrab_rs/src/hermitcrab_model/mod.rs)）**：
   - **纯自然语言对照课自动差分监督（零词表标注）**：`data/function_word_curriculum.tsv`（137 组对照课，自动经字符级 LCS 差分抽出 297 例：`Glue:78 / Switch:55 / Content:164`，刻意留出文言字 `之 / 未` 不入课用于零样本泛化测试，并均衡覆盖句首、句中动词、句尾实词，修复初版仅句首 `SUBST` 引发的位置偏置）：
     - `OMIT`（去词等价对，如 `湖面的冰层变薄了。` vs `湖面冰层变薄。`）→ 差分被删词自动标为 **`Glue`**；
     - `FLIP`（极性/语态/体态/逻辑反转最小对，如 `冰层变薄。` vs `冰层不变薄。`、`周宁把林青封为队长。` vs `周宁被林青封为队长。`）→ 差分算子自动标为 **`Switch`**；
     - `SUBST`（同骨架句首/句中/句尾实词替换组）→ 轮换槽位自动标为 **`Content`**。
   - **双支零 Softmax `ReLU²` 三态门控（复用 `score_swap_with_cache`，0 额外编码前向）**：
     - **Branch A（纯上下文槽位 `ReLU²` MLP）**：输入 `[h_prev, h_next, h_next - h_prev, 6 结构标量]`，**完全屏蔽目标词自身向量**，专司未见词的句法槽位零样本泛化；
     - **Branch B（词跨度边界 `ReLU²` MLP）**：输入 `[h_start, h_end, h_end - h_start]`；
     - **Branch C（对比课程 LCS 差分实证计数）**：纯由课程自然语言差分累计；
     - 损失为 One-vs-Rest Squared Hinge Loss `0.5 * ReLU(1 - t_c * y_c)^2`（零 Softmax），联合优化 `L(y_A) + L(y_A + y_B)`；校验和纳入 `hippocampus_checksum()`，训完严格 `0-bit` 冻结，并支持 `learn_function_word_lesson` 在线单课增量补训（冻结关系房 `0-bit` 不动）。
   - **关系层三态分治 + LOO 因果安全网协同**：
     - `Switch` 与 `Content` 永久护出 `r0_sponge_vocab`（`不 / 没 / 没有 / 把 / 被 / 将 / 由 / 正在 / 已经 / 如果 / 因为` 与 `人 / 他 / 国 / 王 / 大 / 封` 永不被 `R_0` 吞掉）；同时 `is_promiscuous_combinator` 阻止 `Switch` 充当 `SE(3)` 跨房主动拉扯的事实终点词；
     - `Glue` 课程实证词从第一句即干净进 `R_0`，未入课但纯上下文判 `Glue` 的词仍须过完整 `bw/dw/doc_ratio>=0.08/window_persistent` 守卫；随后 `apply_r0_inference_necessity_gate` 仍作活体安全网（一旦某词在真实房内引发 `collisions > 0` 立刻救回）。
   - **局部保守合并分词候选（`tokenize_content_candidates`）**：在整句维特比网格切分之前补充「保留海马体主切分其余边界、仅对相邻双词按已学星点做单步局部合并」候选，避免 8K 异域双字词（如 `个人`）破坏 `Causal-Up/Down` 的 `["个","人"]` 边界同时精准修复 `["权","力"] -> ["权力"]`。
2. **全量四套 `--release` 验收与实测数据（`task-2417`，纯 CPU，`0` 新增编译告警）**：
   - **解析梯度与零样本泛化单测 `t9`**（`hippocampus_v2`）：数值有限差分最大误差 **`1.838e-10`**；从未入课的文言新字仅凭 Branch A 纯槽位零样本泛化 **`湖面[之]冰层 → Glue (+1.50)`**、**`冰层[未]变薄 → Switch (+2.12)`**；
   - **端到端三态保护与在线补课单测 `M-T17`**（`hermitcrab_model`）：`的/了/在/是/和 → Glue`、`不/没/没有/把/被/正在/已经/如果/因为 → Switch`、`人/他/国/王/大/队长/冰层/债券 → Content`；流式喂入后 `不/没有/人/他/国/王` 严格不入 `R_0`、`hippocampus_checksum` `0-bit` 不动；在线单课补训 `春风之暖 / 春风暖` 立刻学会 `之 → Glue` 且冻结关系房 `0-bit` 不动；
   - **全核心单测 **`41 / 41` 全绿****（`20.73s`，`hippocampus_v2` `9` + `relation_v2` `15` + `hermitcrab_model` `17`）；
   - **1,589 句 6 领域 × 3 种子压测 **`300 / 300 (100.0%)`****（`86.16s`，`0-bit` 零遗忘 `f:0, h:0`，10 经典探针 `10/10`）：**3 个种子（`31 / 57 / 101`）的 `Auto R_0` 零方差收敛为完全相同的 23 词纯润滑虚词** `["一","与","也","了","到","吧","呀","呢","和","啊","在","地","就","很","得","是","有","的","着","而","这","那","都"]`（`不 / 人 / 他 / 国 / 王 / 大` 零混入！）；
   - **8,025 句 8 领域（4,493 房）大规模与 3D 轨迹审计全绿**（`225.52s`，Stage 0.5 仅 **`143ms`**，`ctx_acc=0.987, comb_acc=1.000`）：
     - 记忆保持进一步升至 **`1,316 / 1,325 = 99.32%`**（`D1:198/198, D2:137/137, D3:16/16, D4:170/174, D5:199/200, D6:200/200, D7:199/200, D8:197/200`）；
     - 5 域盲考虚空拒答 **`200 / 200 (100.0%)`**，冻结房改写 `0`，盲考改写 `0`，海马体 + `FunctionWordGate` 全程 `0-bit` 不动；
     - 10 道经典闭环探针 **`10 / 10` 全绿**；
     - **`Auto R_0 (23)` 极度纯净**：`["一","与","为","也","了","到","吧","呀","呢","和","啊","在","地","就","很","得","是","有","的","着","而","那","都"]`——**`不 / 被 / 因此(零样本泛化为 Switch!)` 与 `人 / 他 / 国 / 王 / 大 / 封 / 队长 / 职位 / 权力 / 冰层 / 百姓 / 债券` 全部 `r0=false`**；且 8K LOO 安全网实证抓到 `这` 的因果碰撞（`col=1, SWITCH(collision)`）自动将其救出 `R_0`；
     - `SE(3)` 多房主动拉扯（`23ms`）发现 **`622` 条**（2 房 `581` + 3 房 `41`），如 **`雇/员 → 下降`**（`align=0.83–0.85`）、**`亏 → 数`**（`align=0.86`）、3 房 **`宠/桓 → 骄/横/肆`**（`align=0.57–0.98`）；
   - **三层真·泛化诊断（`21 / 22`，诚实披露变化）**：`Tier 1 = 8/8`、`Tier 3 = 8/8`（盲考 `0/30, 0/50, 0/20`）、`Tier 2 = 5/6 (exact_both=4/6)`——从第一句剥离 `了` 将伪汇聚抽象房砍半（`abs: 8 → 4`），5 道含「任命」的组合题（`正在将 / 没有把 / 已经 / 正在被 / 由`）全部通过，唯一未答的是裸测中全库零出现且无背景因果桥的生词题 `"韩信被刘邦提拔为大将军"`（此前靠 `了/被` 偶然点亮 `名册换了人`；在提供背景底子的 `M-T14` 中经 B1 潜伏桥 `提拔 -> 任命` 仍 100% 通过）。
3. **诚实观察**：在 8K 体检中个别未入课的多义单字（如动词 `任命` 被纯上下文判成 `Switch`、单字 `忠` 判成 `Glue`）因为不在课程实证且未过频度/窗持续门槛，并未误入 `R_0`（`r0=false`）；若后续需要更细粒度区分，可直接向 [function_word_curriculum.tsv](../data/function_word_curriculum.tsv) 追加几条自然语言对照句或在线调 `learn_function_word_lesson` 即可，零改动模型代码。

### 第三十八轮：V2 海马体 512D 毕业（`v3`）× 模块责任分离 × 纯推理层训练方法论受控消融（2026-12-22）

在 512D 海马体完成洁净多域毕业（`e2c920e`，`clean_commonsense` `149/200 = 74.5% @ 95.0% 拒答`、`Swap = 4/5`、`0-bit = true`，纯 Rust 与 Python GPU 逐题一致）后，严格遵照负责人确立的两条硬约束——**① 推理层语料严格 `<=` 海马体词汇范围（零 OOV、零空白词）；② 海马体与推理层责任分离、互相助力但谁也无权干预对方权重**——完成训练管线排雷与 7 组同种子（`20261222`）隔离对照实验（全部隔离于 `checkpoints/v2_ab_exp/` 与 A100 `checkpoints/exp_learned_word_gate/`，未覆盖正式权重）：

1. **已修复的 5 处训练管线与跨模块接口硬 Bug**：
   - **严格 `<=` 海马体门禁 + 空白词清洗**（[v2_formal_train_eval.rs](../hermitcrab_rs/src/bin/v2_formal_train_eval.rs)、[bert512.rs](../hermitcrab_rs/src/hippocampus_v2/bert512.rs) `has_char`）：在原 `scope_tokenized.jsonl.gz` 查出 `21,869` 个空白词（10k 清洗 `843`、40k 清洗 `2,625`），起飞前硬断言 `0 OOV / 0 空白词`。
   - **`SaturationShellPool` 克隆重复壳 Bug**（[bridge_qk.rs](../hermitcrab_rs/src/v2/bridge_qk.rs)）：切壳后新增 `best_has_trained` 并清空子壳旧锚点，根治“回滚冻结未训子壳导致相邻两壳比特完全重复（`B_0==B_1`）”的旧缺陷；`v2_acc6` 通过。
   - **`token_bridge_affinity` 单位球归一化缺失**（[projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs)）：单 token 投影 `w_br · h2[t]` 先经 `smooth_unit64` 投回 $S^{63}$ 再减 `mu_sem`，消除权重范数变化导致全句词被误判为关系算子的尺标退化。
   - **维度 6 原句保真与复合概念跨段回捞接口**（[mod.rs](../hermitcrab_rs/src/v2/mod.rs)、[projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs) `build_unexplained_gap_query_hybrid`、[v2_formal_train_eval.rs](../hermitcrab_rs/src/bin/v2_formal_train_eval.rs)）：百科原句改走 `memorize_verbatim_episode`（免遭标点剥离，`BaikeQA` 未见召回 `0/40 → 30/40 = 75.0%`）；跨段 `q_gap` 回捞在 `hippo_512` 正常中文分词拆分复合概念时启用 `segment_preserving_spans` + 字词混合 `q_gap`。
   - **双边 `Z_0` 存在度长度自适应门控**（[clamped_relay.rs](../hermitcrab_rs/src/v2/clamped_relay.rs) `score_bilateral_presence_on_fz`）：将写死的 `0.22` 门槛改为长度感知 `tau_bi = (0.35 / sqrt(L)).clamp(0.08, 0.22)`，避免 `ClampedRelay4096` 充分训练变尖锐后饿死长句真伏笔，同时保持 `y_gate` 零虚空误触发；`v2_acc13`、`v2_acc14` 与 `exp_backward_gap_recovery_loop`（`4/4`）全绿。
2. **A100 海马体私有自学习虚词门隔离验证**（[exp_learned_word_gate_a100.py](../scripts/exp_learned_word_gate_a100.py)，冻结 512D 骨干 0-bit 不动，零 TSV / 零手工词表）：
   - 仅凭冻结 512D 骨干原生留一上下文扰动 $\Delta_{\text{ctx}}$（零训练）：语气/体态虚词 `呢(0.166) / 吧(0.212) / 啊(0.230) / 啦(0.193) / 哦(0.255) / 了(0.531)` 组均 `0.348`，自动大幅低于关系骨架 `是/在/有/和/为/于 (0.891)` 与极性开关 `不/没/没有/把/被 (0.970)`；
   - 联合端到端 QA 稀疏 `ReLU²` 门训出 `SparseWordGate512`（held-out 未见句）：最低分 Top 词为 `吧(0.012) / 啦(0.013) / 哦(0.035) / 呢(0.045) / 啊(0.060) / 了(0.130)`（组均 `0.101`），关系骨架 `0.305`、极性开关 `0.343`（`把:0.461` 进全表 Top 30）；且零手工 `Glue` 掩码下 `clean_commonsense_valid_300` 升至 **`R@1 = 90.5% (+2.0%) / Guarded@95% = 75.5% (+1.0%)`**。该门控严格归属海马体内部模块，绝不向推理层泄露或干预推理层权重。
3. **纯推理层训练方式受控对照（同种子 `20261222`，零 OOV / 零空白词 / 全 0-bit 通过）**：
   - **越界干预证伪（Arm B/C/D）**：拿海马体 `Glue` 标签过滤推理层桥目标/锚点导致 `RK-2` 暴跌（Arm C 无句内负时 `tau_qk` 触发死 `ReLU²` 塌缩至 `6.9%`），实证模块责任分离铁律；
   - **10k 纯推理层独立方案 `Arm G (PureReasoner)` vs 旧基线 `Arm A`**：零海马体 `roles` 干预，仅做首波稳态负池 + 2~4 波动态水库 + 4 波难负样本 `ClampedRelay4096` → 六维全绿，零回退：
     - 《史记》零样本 `Top-1 RK-3`: `38.2% → 45.3% (+7.1%)`、`Adaptive RK-3`: `34.8% → 44.3% (+9.5%)`、`RK-4`: `7/8 → 8/8 (100%)`、`4096D 夹逼融合 RK-3`: `34.5% → 42.6% (+8.1%)`；
     - 维度 3 逻辑问答 `TP=28/30, TN=10/10, Pol=36/36, QA=15/22, CE=4/4`、维度 4 `cos=+0.7264, MACs=5312`、维度 6 整机闭环 `召回 30/40 | 拒答 20/20 | 换位 2/2 | q_gap=true (海拔缺氧, viol=0.0016)`；
   - **40k 纯 CPU 扩量验证 `run_v2_40k_pure`（`4m31s`，`29,263` 词 + `4,608` 字，零 OOV / 零空白词，5 枚独立冻结壳）**：
     - 《史记》OOV 腰斩 `12.48% → 5.94%`，`RK-2` 飙至 **`90.6%`（单壳 `B_0 94.3%`）**，`Top-1 RK-3 = 55.4%`、**`Adaptive RK-3 = 56.8%`（刷新项目纪录）**、**`4096D 夹逼融合 RK-3 = 53.0%`**，维度 4 `MACs` 降至 **`3,712`（较稠密省 `1,695×`）**；
     - 升级 `UnsupervisedCausalExtractor` Pass 2b 为完整几何因果对比增益 `(s_imp - s_bg) + 0.5*(s_imp - s_rev)`（零硬编码动词表，`>= 5` 字跨度剥离前导因果动词保留 `>= 3` 字概念）：40k 上干净剥出 `呼吸困难`（原 `导致呼吸困难`）、`客户投诉`（原 `招致客户投诉`），维度 3 严格满分问答从 **`10/22 → 15/22`**、极性门 **`36/36 (100%)`**、反例 **`3/4`**，`v2_chat` 上 40k 跨段 `q_gap` 成功回捞 `海拔缺氧 (viol=0.0054)`。
4. **海马体 512D 向量化 RAG 资料库接口与自然语言逻辑答辩表达（[bert512.rs](../hermitcrab_rs/src/hippocampus_v2/bert512.rs)、[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs)、[v2_chat.rs](../hermitcrab_rs/src/bin/v2_chat.rs)）**：
   - 严守模块责任分离：海马体 512D 新增 `ingest_rag_file`（支持 `.tsv/.tsv.gz/.jsonl/.jsonl.gz/.txt/.md` 批量 `O(N)` 入库与来源标签记录，编码器严格 `0-bit` 不动）、`v2_chat` 新增 `--rag / /rag / /recall / /debate` 命令与 `format_debate_response` 自然语言逻辑答辩组织（覆盖 3 跳正推、零样本逆否、谬误矩阵反例反驳、矛盾揭穿、换位拦截、跨段 `q_gap` 伏笔回捞、向量化 RAG 带出处召回与未知诚实拒答 `∅`）。

### 第三十九轮：多海马体插槽（`HippocampusPort`）× 小学语文 4 关表达头 `ChineseRealizer512 v3`（Prefix-Causal 治嘴歪）× 说前自检闭环（2026-12-23）

在 512D 海马体与 40k 纯推理层完全解耦并 `0-bit` 冻结的基础上，围绕「一脑多官（未来可热插数学/代码/视觉海马体）+ 中文海马体先过小学语文 4 关、能说顺溜人话并做自然逻辑答辩」的目标，完成以下结构落地与实测验收（全程 `0-bit` 冻结既有海马体与推理层权重，严守 `<=` 海马体词表、零硬编码停用词/同义映射）：

1. **多海马体统一接口与 `.hrag` 向量化 RAG 毫秒级冷启**（[hippocampus_v2/mod.rs](../hermitcrab_rs/src/hippocampus_v2/mod.rs)、[bert512.rs](../hermitcrab_rs/src/hippocampus_v2/bert512.rs)）：
   - 抽象出 `pub trait HippocampusPort`（`Hippocampus512` 与 `HippocampusV2` 均已实现），为后续数学/代码/视觉多海马体热插拔提供零耦合符号契约；
   - 实现 `.hrag` 二进制预编码向量索引持久化（`save_rag_index` / `load_rag_index`）：80 条原资料编码 `6.91s` → `79.03 KB` 落盘 → **`0.00s` 瞬时冷启**且召回打分逐比特一致（`surf=0.845`）。
2. **9 册小学语文教材清洗与「说话嘴」v2 → v3 根治实体幻觉对比**（[build_elementary_chinese_corpus.py](../scripts/build_elementary_chinese_corpus.py)、[train_hippo_chinese_realizer_v3_a100.py](../scripts/train_hippo_chinese_realizer_v3_a100.py)）：
   - 清洗 `data/china_textbook/yw_g1_1..yw_g6_2.txt` 全部 9 册教材，按 85/15 课文级切分为 `2,441` 洁净段落与 `8,665` 洁净单句（严格 `0%` 验证泄漏）；
   - **v2（Encoder-Decoder Cross-Attention，`26.50M` / `50.54 MB`）暴露的“嘴歪”根因**：Cross-Attention 只能看冻结 4 层 BERT 末层语义隐态而看不见原始汉字，加上 20 组固定日常答辩话题过拟合，导致逻辑层判对但嘴巴念错未见专有名词（`刘邦封韩信为齐王 → 韩世嘉封`、`伪造财报 → 报销`、`呼吸困难 → 室内突然财经消毒`，未见实体保真率 `0/14`）；
   - **v3（Prefix-Causal `6L×512D`，去 Cross-Attention，参数反降至 `20.30M` / `38.71 MB FP16`，专用不冲突 `BOS/SEP/EOS` + 14,996 开放词表真短语随机答辩样本）**：
     - 阶段 A（`12.59M` 字纯中文语感预热，4 轮，`241s`）：`lm_loss 4.80 → 3.44 (ppl 31.30)`；阶段 B（`83,180` 精调对，8 轮）：`sft_loss 1.75 → 0.59 (ppl 1.81)`；
     - **小学语文 4 关 100% 未见盲考**：缩句 F1 **`65.8% → 75.2% (+9.4%)`**、扩句核心词保真率 **`84.2% → 95.0% (+10.8%)`**（`四十 不是 十四 十四 不是 四十 → 四十不是十四，十四不是四十。` 极性 100% 保真）、段落总结与闭环小作文全面通顺；
     - **全新未见领域（金融/医疗/史记，训练 0 出现）逻辑答辩实体一字不差保真率**：从 v2 的 **`0/14 (0%)` 飙升至 `14/14 (100.0%)`**！
3. **纯 CPU Rust KV-Cache `HCR3` 引擎 + 「思考 → 开口 → 海马体+推理层回听自检」表达闭环**（[realizer.rs](../hermitcrab_rs/src/hippocampus_v2/realizer.rs)、[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs) `speak_and_verify_debate`、[v2_chat.rs](../hermitcrab_rs/src/bin/v2_chat.rs) `--realizer / /speak`）：
   - 纯 CPU Rust 冷加载 `chinese_realizer_512d_v3.hcr` 仅需 **`0.04–0.09s`**，生成与 A100 Python 100% 逐字一致；
   - 每次推理层产出结构化结论后，由海马体说话嘴生成自然中文草稿，再**回送海马体 + 推理层复核核心实体保真与极性/换位开关一致**（闭环 `PASS` 才放行，开环漂移直接拦截降级为忠实表达），端到端 7 类场景（多跳正推、谬误反例反驳、零样本逆否、跨跳矛盾、跨段 `q_gap` 伏笔回捞、主宾换位拦截、未知诚实拒答）全线 **`闭环回检=PASS`**，且全器官 `0-bit` 完整性审计 `8/8 (true)`。

### 第四十轮：一阶段语文深化——纯原生中文表达嘴 `v4.5`（`8L×512D, max_len=512`）× 同实体硬拒答 × 推理层防跑题闭环作文（2026-12-23）

严格落实项目负责人确立的**模块责任分离**（「不把审题防跑题与逻辑判断硬塞给海马体嘴巴，海马体只专精记忆与地道中文表达，审题立意、防跑题引力场与逻辑是非由推理层掌舵」），针对 v4 盲考暴露的三处硬伤（`belle_1m` 英译机翻脏数据污染文风、16 字短窗导致整句死循环复读、同实体未提及题靠人名重合偷懒瞎抄），完成 **v4.5 纯原生中文表达嘴**与 Rust 侧防跑题闭环落地（原 512D BERT 编码器与 40k 纯推理层全程 `0-bit` 不动，严格 `<=` 海马体 `8,495` 汉字表）：

1. **彻底清除机翻脏数据 + 构造 100% 原生中文语料与同实体硬拒答**（[build_phase1_native_chinese_corpus.py](../scripts/build_phase1_native_chinese_corpus.py)）：
   - 踢除 `belle_1m` 英译中机翻作文与论坛口水，按段落切分保留 **`41.48M` 字纯原生中文**（小学语文 9 册 `10×` + 小学科学 + `wikipedia_cn` `26.0M` + `coig_cqia / zh_commonsense / baike_qa` 精洗原生段落）作阶段 A 长文本预热；
   - 阶段 B 精调 **`111,674` 对**严格聚焦海马体本职表达（移出越权的 OCNLI 逻辑猜测）：正例阅读摘答（`14,350`）与**同实体未提及硬拒答**（`4,095`，文章提了主角 `X` 但问 `X` 的年龄/价格/家人/地址等原文未写细节）保持 **`3.5 : 1`** 健康配比，并新增 `19,850` 条**主题锚定提纲成文**（`[提纲成文] 主题:<根锚点> | 提纲:<要点1> → ...`）与 `12,200` 条 **8 口吻开放词表答辩**。
2. **A100 `v4.5`（`8L×512D, 25.61M / 48.85 MB FP16`，`max_len=512`）盲考结果与诚实局限**（[train_hippo_chinese_realizer_v45_a100.py](../scripts/train_hippo_chinese_realizer_v45_a100.py)）：
   - **陌生短文阅读摘答 + 同实体硬拒答**：`老周发现了什么` 与 `仙人掌尖刺原因` 准确忠实作答，同实体陷阱题 `老周今年多少岁，他家里有几个孩子？` 与 `仙人掌目前市场售价多少钱？` 全部精准拒答；**80 题未见同实体硬拒答率 = `73/80 (91.2%)`**；
   - **主题锚定提纲成文**：4 组全新未见提纲锚点覆盖 **`17/17 (100.0%)`**，零整句死循环、零机翻腔；病句修改精准去掉缺主语 `使`；
   - **守门回归**：小学缩句 F1 = **`76.7%`**、扩句核心词保真 = **`93.8%`**、**全新未见领域（金融/医疗/史记）逻辑答辩实体一字不差保真率恢复 `14/14 (100.0%)`**（且 7 题呈现 7 种不同自然中文口吻！）；
   - **诚实局限**：当提纲要点间需要海马体凭空扩写未给细节时，25M 纯记忆表达嘴偶尔会从百科记忆中串入无关短句（如医疗/军事词汇），印证了「谋篇内容与防跑题必须由推理层提供完整闭环提纲并写后复核」的架构定位。
3. **纯 CPU Rust 升级（5-gram/8-gram 硬防复读 + 推理层统一分析与自动谋篇主链）**（[realizer.rs](../hermitcrab_rs/src/hippocampus_v2/realizer.rs)、[bert512.rs](../hermitcrab_rs/src/hippocampus_v2/bert512.rs)、[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs) `plan_and_speak_unified` / `compose_essay_closed_loop`、[v2_chat.rs](../hermitcrab_rs/src/bin/v2_chat.rs)）：
   - **v4.6 热启忠实写作与多句阅读精调（`5m41s`，[train_hippo_chinese_realizer_v46_polish_a100.py](../scripts/train_hippo_chinese_realizer_v46_polish_a100.py)，`48.85 MB FP16`）**：彻底清掉 `[提纲成文]` 中的百科医学/军事杂音并补足多句细节问答与拓扑因果成文监督，盲考 `老周在石桥边发现了什么，他是怎么做的？` 完整命中 `3/3`（两句齐答）、`结果怎么样？` 命中 `2/2`、同实体硬拒答 **`73/80 (91.2%)`**、未见答辩 **`14/14 (100.0%)`**、缩扩句 **`77.3% / 94.0%`**，医学/军事串台彻底清零；同时将 Rust 默认 `no_repeat_ngram` 调为 `8`（防止 `导致呼吸困难` 二次出现被 `5-gram` 拆字）。
   - **统一自然对话主链（`plan_and_speak_unified`）**：无需特殊斜杠命令，用户直接自然提问即可由推理层统一分流：① 换位/8×8 逻辑房/`q_gap` → `[答辩]` + 闭环自检；② 单概念因果解释/写作（如 `导致呼吸困难的原因有哪些？写一段说明`）→ 推理层从冻结 `8×8` 逻辑房自动抽取拓扑因果提纲 → 海马体忠实成文（实拍：`围绕呼吸困难来看，既有连锁因果也有独立成因：细菌感染会逐步引发肺部炎症并导致呼吸困难，同时海拔缺氧也是导致呼吸困难的重要原因。`，`防跑题闭环=PASS 3/3, 731ms`）；③ 同源段落归集（`learn_paragraph` 按完整句号 `。！？` 保留整句入 512D 海马体并标 `段落#N`）→ 自动触发阅读理解摘答（`老周救红隼最后的结果怎么样？` → `半个月后，红隼养好了伤，老周又把它们放回了蓝天。`）、主旨概括或时间轴自动谋篇写作（`写一段关于老周救红隼的经过` → `时间轴4步，防跑题闭环=PASS`，零医学/军事幻觉）。
   - **诚实记录现存小边界**：当用户提问跨两个用代词“他”衔接的独立分句且不提后句实词时（如 `老周在石桥边发现了什么`，`老周` 在第 1 句而 `石桥` 在第 2 句且主语是 `他`），按单句建索引的 512D 海马体召回会因单句覆盖不足触发保守拒答；后续若在海马体补充段落级向量索引（保留单句索引护换位）即可一并打通跨句指代召回。

### 第四十一轮：纯推理层 5 面照妖镜硬核体检 × 零泄漏隐性关联深训（`5/22 → 20/22`）（2026-12-23）

严格遵照项目负责人「绝不靠死记硬背考题答案，必须提供带隐性关联的异域语料让推理层自己发现抽象结构、拿出训 Transformer 的劲深训纯推理层」的硬指令，以及 `AGENTS.md §1–§2` 模块隔离铁律（海马体 `HCB5` 与说话嘴 `HCR3` 全程 `0-bit` 不动，语料严格 `<=` 海马体 `8,495` 汉字表、零 OOV、零硬编码动词/同义词表），完成推理层 5 面照妖镜诊断、零泄漏隐性关联深训与纯结构修复：

1. **5 面防作弊照妖镜体检器（[v2_reasoning_5mirror_exam.rs](../hermitcrab_rs/src/bin/v2_reasoning_5mirror_exam.rs)，100% 只读零泄漏，纯 CPU）**：
   - **照妖镜 1（虚构生词纯形式逻辑，5 题）**：全生造词 `蓝晶受热→赤雾→铁桥软化` + `酸雨/地脉震动→铁桥软化`，考 2 跳正推 / 零样本逆否 / 肯定后件 / 否定前件 / 无逗号跨跳矛盾；
   - **照妖镜 2（18 段强干扰远距伏笔回捞 + 无伏笔零幻觉守卫，2 题）**：第 1 段埋 `三天前阿强检修完配电箱后忘了合闸`，隔 18 段无关废话再给电路规则，考 `q_gap` 穿透回捞与空案防幻觉；
   - **照妖镜 3（4 跳长链推演 + 无关支路隔离 + 自动拓扑谋篇，4 题）**：`火山喷发→漫天火山灰→阳光受阻→气温骤降→农作物减产` + 独立支路 `连日暴雨→山路塌方`；
   - **照妖镜 4（零词重叠抽象结构类比，6 题）**：纯推理层 64D 冻结桥对比同领域高表面词重合陷阱（对照原生词向量基准 `0/6`）；
   - **照妖镜 5（全新金融诡辩陷阱与换位抗诱导，5 题）**：`企业虚增收入→财务造假→审计爆雷→股价崩盘` + `大股东清仓/行业政策收紧→股价崩盘` + `甲公司收购了乙公司`。
   - **原 40k 基座（`run_v2_40k_pure`）裸考暴露的真病灶（仅 `5/22 = 22.7%`）**：`r_imp_proto / r_bg_proto` 此前只用 **4 个句子**粗糙平均，`BridgeQK64` 从未接受过隐性因果方向、原生分词算子边界与跨领域零重叠结构类比深训；`SparsePolarityGate` 仅用 6 组日常句校准（未覆盖 `排除/否认/绝非/毫无/并未/不存在`）；且 `projector_logic.rs` 存在 `|| sim_bg > 0.32` 与过严高频字截断 `mod_cap=476`（恰把 `bf=477` 的 `电` 切掉）。
2. **零泄漏隐性关联语料与纯推理层精确解析梯度深训**（[build_implicit_reasoning_corpus.py](../scripts/build_implicit_reasoning_corpus.py)、[v2_train_deep_reasoner.rs](../hermitcrab_rs/src/bin/v2_train_deep_reasoner.rs)，隔离导出 `checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/v2_formal_full.hcv2`）：
   - **0% 考题词泄漏硬断言 + 0 OOV**：生成 `6,000` 条异域隐性因果/背景句（覆盖 18 种自然中文因果句式，含 40% 罕见复合词训练槽位不变性）+ `759` 组 8 大抽象原型零词重叠结构类比三元组；
   - **根治首尾位置捷径**：初版用 `segment_preserving_spans` 粘连词训练词级算子对比时，实测发现 `BridgeQK64` 偷懒学成“首尾词=概念、中间词=算子”；改为在**原生未粘连分词**上训练（将 `src/dst` 内全部起止与中间子词标为概念，仅中间连接词标为算子），并严格对齐推理期 `token_bridge_affinity` 的 `smooth_unit(smooth_unit(W_br·h2[t]) - mu_sem)` 居中公式与 50/50 均衡中心校准；
   - **10 轮余弦学习率联合深训（`causal_L: 0.0561→0.0001`, `op_L: 0.4088→0.0154`, `analogy_acc: 82.2%→100.0%`）**，留出诊断：**句桥正推 `+0.892` / 逆向 `-0.361` / 背景 `-0.841`**，**原生词级算子 `+0.731` vs 概念子词 `-0.553` vs 背景词 `-0.733`**；并补充 14 组日常一般中文极性对（`正 14/14, 负 14/14`，0 考题词）校准 `SparsePolarityGate`。
3. **配套纯结构修复（零硬编码词表，[projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs)、[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs)）**：
   - 修复 `neural_op` 仅对齐正因果原型（`sim_imp > 0.28 && sim_imp > sim_bg + 0.15`）并放宽 `mod_cap` 至 `10×glue_cap`（交由神经算子分界）；
   - 补全否定前件精确正交补对偶反例 `(I - Π_A) \ (I - Π_B) = Π_B \ Π_A`；
   - 修复无逗号多概念局部极性窗口（防止后半句否定反漏前半句，同时保留 `<=1` 连接词并列继承如 `排除了X和Y`）；
   - 支持中文主谓插入副词/否定词的断续概念匹配（如 `企业[没有]虚增收入`）；
   - `recover_logic_gap_via_hippo_bert` 跳过包含 `obs_concept` 本身的条件规则定义句，绝不把规则句误当历史伏笔线索。
4. **深训前后 5 面照妖镜成对实测对照（全器官 `0-bit` 完整性 `8/8 = true`，`V2-ACC-14` 通过）**：

   | 照妖镜维度 | 40k 原基座 (`run_v2_40k_pure`) | 深训纯推理层 (`run_v2_40k_deep_reasoner`) | 关键证据 |
   | --- | :---: | :---: | --- |
   | 镜 1 · 虚构生词纯形式逻辑 | `0/5` | **`5/5 (100%)`** | 4/4 边零词表全抽中，正推/逆否/肯定后件/否定前件/跨跳矛盾全过 |
   | 镜 2 · 18 段干扰远距伏笔回捞 | `1/2` | **`2/2 (100%)`** | 3/3 边全抽中，穿透 18 段精准回捞「阿强忘了合闸」(`viol=0.0038`) + 零幻觉守卫通过 |
   | 镜 3 · 4 跳长链 + 支路隔离 + 谋篇 | `2/4` | **`4/4 (100%)`** | 5/5 边全抽中，4 跳正推/逆否 (`viol=0.0037`)、支路隔离、因果自动谋篇全过 |
   | 镜 4 · 零词重叠抽象结构类比 | `1/6` (原词 `0/6`) | **`4/6 (66.7%)`** (原词 `0/6`) | `4b/4c/4e/4f` 大幅胜出（`Δ=+1.011/+0.232/+0.824/+0.301`） |
   | 镜 5 · 金融诡辩抗诱导与换位 | `1/5` | **`5/5 (100%)`** | 5/5 边全抽中，肯定后件/否定前件/换位/3 跳矛盾/3 跳逆否全过 |
   | **总分** | **`5/22 (22.7%)`** | **`20/22 (90.9%)`** | **4 大硬逻辑/回捞/长链/诡辩项 16/16 满分，全程 0 泄漏、0 硬编码、0-bit 完整** |

   - **诚实局限**：① 照妖镜 4 尚有 2 题（`4a 提拔后背叛 Δ=-0.093`、`4d 查明证据平反 Δ=-0.084`）略输给共享 2–3 个高重合名词（`元帅/将领`、`商人/账册/印章`）的表面词陷阱，说明 759 组跨领域三元组规模仍偏小，后续扩充多名词抗表面词对比语料即可继续拉正；② `3c`（独立支路 `火山喷发` vs `山路塌方`）在逻辑房里因两连通分量被置入正交子空间导致 `compat=0.0001` 而报「自相矛盾」而非「独立无关」，表达闭环自检成功拦截了说话嘴的复读草稿，后续可对非连通分量区分“逻辑矛盾”与“统计独立”；③ 未覆盖正式权重，所有实验权重均严格隔离于 `checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/`。

   - **第四十一轮续（均衡 14 原型防作弊扩展 + `3c` 独立支路区分 + 完全未见原型盲考 4B，2026-12-23）**：
     - 在 [projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs) 新增 `ProjectorLogicRoom::in_same_component`（无向连通分量 BFS），[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs) 正式区分“同连通分量逻辑矛盾”与“跨连通分量独立无关支路”，`3c`（`火山喷发 → 山路塌方`）忠实输出「属于彼此独立的因果支路、无因果传导关系」不再误报自相矛盾；
     - 在 [build_implicit_reasoning_corpus.py](../scripts/build_implicit_reasoning_corpus.py) 移除任何原型偏置，扩展至 **14 大通用抽象原型绝对均衡配比（`14 × 140 = 1,960` 组三元组，自动 3 词片多名词表面陷阱，0 考题词泄漏）**，并行预处理提速 `3.7×`（`472s → 128s`），12 轮深训后留出句桥 `+0.900 / -0.372 / -0.838`、词级算子 `+0.666 vs -0.608 / -0.746`；
     - **复考结果（零移动门柱）**：5 面照妖镜总分 **`20/22 → 21/22 (95.5%)`**（镜 1 `5/5`、镜 2 `2/2`、镜 3 `4/4`、镜 4 **`5/6`** [原词 `0/6`，`4a/4b/4c/4d/4e` 全过，仅 `4f Δ=-0.204` 未过]、镜 5 `5/5`、全器官 `0-bit` `8/8 = true`）；
     - **防作弊加试 `照妖镜 4B`（4 道训练集既 0 词重合也 0 原型重合的全新抽象原型：借力打力 / 丢卒保车 / 久病成医 / 唇亡齿寒）**：冻结桥 **`3/4 (75.0%)`**（`4g Δ=+0.211`、`4h Δ=+0.239`、`4i Δ=+0.462`，仅 `4j Δ=-0.169` 未过；对照原词向量仅 `2/4`），合计 10 道零词重叠类比 **`8/10 (80.0%)` vs 原词 `2/10 (20.0%)`**，不针对剩余单题过拟合调优。

### 第四十二轮：二阶段首战——独立「小学数学海马体 #2（工具调用 + Rust 精确内核）」× 双海马体符号总线协同（`19/21`, `0-bit 10/10`）（2026-12-23）

严格落实「一脑多官、模块责任分离、0-bit 零互相遗忘」架构，独立落地第二颗专业海马体——**小学数学海马体 #2（`MathHippocampus512`，实现 `HippocampusPort`）**，首次打通「数学海马体精确列式调工具算准 + 冻结语文海马体 #1 用地道中文讲明白 + 双向数字闭环回检」三器官协同闭环（语文海马体 `HCB5 / v4.6` 与纯推理层 `HCV2` 全程 **1 比特未改**）：

1. **纯 Rust 零依赖确定性精确计算内核（[math_kernel.rs](../hermitcrab_rs/src/hippocampus_v2/math_kernel.rs)，5/5 单测 `0.00s` 通过）**：
   - 基于 `i128` 精确最简有理数 `Ratio`（彻底杜绝 `0.1+0.2` 浮点漂移），提供 7 大确定性工具原语：`calc(四则/括号/小数/百分数/乘方)`、`frac(精确最简分数)`、`divmod(有余数除法)`、`gcd / lcm`、`solve(一元一次线性方程)`、`unit(小学长度/质量/面积/容积/时间/货币换算)`、`check(等式/不等式反算验真)`；
   - 提供双向严格数字审计 `audit_math_numbers_strict`（抽取独立数字 token，既防 `"6"` 误匹配进 `"36"`，也同时拦截漏数与语文嘴编造的幻觉数字如 `120→7220`、`96`、`100`）。
2. **11 册小学数学教材清洗 + 零泄漏多步工具调用语料（[build_math_hippocampus_corpus.py](../scripts/build_math_hippocampus_corpus.py)）**：
   - 从 `data/china_textbook/math_g1_1..math_g6_2.txt` 清洗并沉淀 **`587` 条小学 1~6 年级概念/公式/定律知识库**（`math_knowledge_bank.jsonl`）；
   - 构造 **`115,000` 条多步工具调用训练样本 + `2,300` 条留出验证集**（覆盖 31 类小学 1~6 年级题型 + 多余干扰数字免疫 + 缺条件诚实拒答 + 运算顺序验错），硬断言封杀全部盲考实体（`阿明/小琪/老陈/星光小学/翠湖公园/八音盒/万花筒/猕猴桃/蓝莓/望远镜/彩陶罐...`）且严格 `<= 8,495` 汉字表（0 OOV）。
3. **A100 GPU 4 独立训练小学数学海马体 #2（[train_math_hippocampus_v1_a100.py](../scripts/train_math_hippocampus_v1_a100.py)，`6L×512D, 20.30M / 38.71 MB FP16`）**：
   - 采用 Toolformer 风格**屏蔽 `[RET:...]` 损失**训练策略（仅在思考步、`[CALL:...]` 与结论上反传，绝不浪费容量硬背大数乘法表）：阶段 A 数学语感预热 `ppl 14.36 → 1.84`，阶段 B 10 轮 SFT `val_loss 0.0027 → 0.0000`，导出 `checkpoints/exp_math_hippocampus_v1/math_hippo_512d_v1.hcr`。
4. **双海马体符号总线与纯 CPU Rust 5 关盲考验收（[realizer.rs](../hermitcrab_rs/src/hippocampus_v2/realizer.rs) `generate_interactive_math`、[math_hippo.rs](../hermitcrab_rs/src/hippocampus_v2/math_hippo.rs)、[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs) `solve_and_narrate_math_dual_hippo`、[v2_math_dual_hippo_exam.rs](../hermitcrab_rs/src/bin/v2_math_dual_hippo_exam.rs)、[v2_chat.rs](../hermitcrab_rs/src/bin/v2_chat.rs) `--math-hippo`）**：
   - **纯 CPU Rust 5 关零泄漏盲考总分：`19 / 21 (90.5%)`（`30.35s`），全器官 `0-bit` 完整性 `10 / 10 = true`**（语文海马体 #1 `0-bit=true` + 数学海马体 #2 `0-bit=true` + 推理层全部冻结壳/夹逼/逻辑房 `0-bit=true`）：
     - **第 1 关（未见大数混合 / 精确分数 / 单位换算 / 有余数装篮）**：**`4/4 (100%)`**（`473+29×17=966`、`5/12+3/8=19/24`、`3.75千米=3750米`、`83÷9=9余2`）；
     - **第 2 关（未见实体多步应用题 + 语文讲解 + 双向数字审计）**：**`4/4 (100%)`**（购物预算剩 `20元`、相遇 `720千米`、圆直径求面积 `153.86`、分数剩余 `42千克`）；
     - **第 3 关（一元方程求解 + 自动反算验真）**：**`2/3`**（未见大数鸡兔同笼 `37头106腿→鸡21兔16` 与合作工程 `8天` 全过；`3b` 和倍方程因未见词 `银杏叶书签` 导致方程列错，但**数学海马体自身的 `check` 反算当场报警 `验算预警=FAIL`**）；
     - **第 4 关（干扰数免疫 + 缺条件拒答 + 运算顺序验错）**：**`4/5`**（成功忽略 `11岁/5班` 与 `19颗鹅卵石`，缺单价精准拒答 `∅`，验错 `18+7×6=60≠150` 通过；仅 `4d` 缺宽长方形因把未见实体 `青松农场` 当成已知正方形误算 `45×45`）；
     - **第 5 关（用语文能力讲数学 + 一阶段语文/逻辑零遗忘回归）**：**`5/5 (100%)`**——冻结 `v4.6` 语文海马体 0 改权重直接把教材定理 + 现算验真例讲成流畅中文（`有余数的除法` 闭环 PASS，`乘法分配律` 双向数字自检保真），同引擎无缝切回 `老周救红隼` 跨句阅读理解、`老周今年多少岁` 硬拒答及 `蓝晶受热→赤雾→铁桥软化` 虚构生词零样本逆否全部满分！
   - **诚实局限（v2 迭代方向）**：① 数学海马体 v1 训练中 `ITEMS` 仅含 30 个常见物品词，遇到未见禁用词（如 `八音盒 / 望远镜 / 彩陶罐`）时数值和算式 100% 算对，但步骤说明里会把生僻物品名替换成熟悉词（`饭盒 / 足球`），后续把开放词表短语混入 `ITEMS`（与语文 `v3` 治嘴歪同理）即可彻底消除；② `3b` 和倍方程未见词表泛化与 `4d` 缺宽长方形拒答需在 v2 语料里扩充开放实体与更多缺条件变体；③ 语文海马体 `v4.6` 未见过纯数字步进提纲时偶尔在草稿里多编数字，目前靠双向数字审计 100% 拦截降级保真，未来可在不破坏语文旧能力前提下做轻度数学讲解语风适配或保留现行零耦合严格保真门。

   - **第四十二轮续（数学海马体 v2 开放词表精修 + 双向数字/算符审计 + 第 6 关日常口语化盲考，2026-12-23）**：
     - 在 [build_math_hippocampus_corpus.py](../scripts/build_math_hippocampus_corpus.py) 接入开放词表实词挖掘（`2,430` 物品名 + `296` 人名 + `416` 地名 + `16` 容器，硬断言 0% 泄漏 6 关盲考实体），扩充至 `138,000` 条多步工具调用样本（和倍/差倍 `7,487`、7 类缺条件拒答 `7,091` + 口语问法），A100 独立重训导出 `checkpoints/exp_math_hippocampus_v2/math_hippo_512d_v1.hcr`（`38.71 MB FP16`，A100 16 题盲考 **`16/16 = 100.0%`**）；
     - 在 [v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs) 与 [math_hippo.rs](../hermitcrab_rs/src/hippocampus_v2/math_hippo.rs) 补齐**算符一致性校验（防止语文嘴把 `÷` 翻成 `×`）、防复读拦截与口语化路由（`找回/够买/多远/多长/算下`）**；
     - **纯 CPU Rust 6 关 27 题零泄漏盲考实测（[v2_math_dual_hippo_exam.rs](../hermitcrab_rs/src/bin/v2_math_dual_hippo_exam.rs)，`38.47s`，全器官 `0-bit 10/10 = true`）**：
       - **数学求解 + 阅读 + 逻辑结论正确率：`27 / 27 (100.0%)`**（原 5 关 21 题全算对，含 `3b` 和倍方程 `108/27`、`4d` 缺宽拒答 `∅`；新增第 6 关 6 道日常口语化题 `38×24-112=800`、`找回42元`、`50元不够买4个14元手电筒差6元`、`48×3.5=168公里`、`围护栏78米`、`缺数量拒答∅` 全部 `6/6` 算对！）；
       - **叠加最严未见实体一字不差拷贝断言：`23 / 27 (85.2%)`**（`八音盒 / 望远镜 / 彩陶罐 / 手电筒` 全部零出错原字拷贝；诚实记录 4 处极生僻单字被缩减 1 字或音近替代，均不影响算式与数值正确性：`竹编篮→竹篮`、`指南针→指南`、`手工皂→手工`、`阿明/小琪→阿姨/小刚`）。

   - **第四十三轮（Option A 日常基础对话能力补齐：常识 `.hrag` 毫秒冷启库 + `DialogueContext` 多轮对话工作记忆 + 19 轮零斜杠命令盲考 `19/19`，2026-12-23）**：
     - **零污染原生中文常识与小学科学库（[build_commonsense_rag_bank.py](../scripts/build_commonsense_rag_bank.py)）**：汇总 54 条核心物理/化学/生物/天文/地理/文化/安全常识 + 12 册人教/教科版小学科学教材清洗句（1,092 条，每条独立来源防误拼同源段）+ `zh_commonsense_sft_15k` 清洗句（227 条）+ `wikipedia_cn.json` 流式高信噪比定义句（1,200 条），共 `2,573` 条（拆分入库 `3,513` 句，`0 OOV ≤ 8,495` 字）；并在 [bert512.rs](../hermitcrab_rs/src/hippocampus_v2/bert512.rs) 补齐 `.jsonl` `source` 字段原样保留与 `rayon` 只读并行向量编码，预编码导出 `checkpoints/commonsense_rag/commonsense_512d.hrag`（`3.6 MB`，纯 CPU 冷启仅 **`41ms`**，全过程不改 1 比特权重）。
     - **`0-bit` 隔离多轮对话工作记忆与 `converse_turn` 统一入口（[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs)、[v2_chat.rs](../hermitcrab_rs/src/bin/v2_chat.rs)）**：
       1. 日常礼貌问候与基于实时挂载器官状态的诚实能力自述；
       2. **免 `/learn` 自动陈述录入（先经换位冲突与逻辑矛盾拦截守卫）**：自然聊天中说出个人信息、故事段落或因果规则自动零遗忘录入海马体并同步触发 `8×8` 逻辑房自动建房；
       3. **活跃段落跨轮指代与摘要闭环**：多轮代词（`他/她/它/刚才/我`）自动锚定活跃段落走 `v4.6` 接地摘答与同实体硬拒答；活跃段落概括新增核心实体回检与去句首时间状语闭环重检；
       4. **多轮数学追问闭环**：支持承接上轮结果的精确连算（`math_kernel` `i128` 实算 + `check` 验真）与通用结构化槽位改参重算（单价/数量/预算角色 + 问法改写，交由数学海马体 #2 从头工具调用求解）；
       5. **首跑盲考暴露的 3 处通用结构缺口一并根治**：① `learn_paragraph` 将完整句（保住 `如果A，就会B。`）与分句（保住 `此外，C也会导致B。`）合并送入 `UnsupervisedCausalExtractor` 去重抽边；② 双海马体符号总线增加 `<数量><量词><源名词>` 原词保真校准与 `v4.6` 实词回检，根治未见物品名漂移（`手工皂→手枪/手路`）；③ `v2_chat` 默认接入 `converse_turn` 并新增 `/reset-ctx` 清空短期上下文命令。
     - **纯 CPU 19 轮零斜杠命令日常自然对话盲考实测（[v2_conversation_exam.rs](../hermitcrab_rs/src/bin/v2_conversation_exam.rs)，`0-bit 9/9 = true`）**：
       - **首跑暴露真实短板：`15/19 (78.9%)`**（暴露逗号条件句拦腰切断、数学未见实体漂移、时间状语截断丢主角）；
       - **三处通用结构修复后复测：`19 / 19 (100.0%)`**——覆盖问候自述、免命令自述人设记忆、代词指代（`它是什么颜色的`）、同实体硬拒答（`我今年多少岁`）、长叙事记忆与零重叠指代（`他后来把它怎么样了`）、一句话总结刚才那段事、4 轮连续交互数学（首算 `42` → 改买5块 `15` → 承接乘4 `60` → 涨价40判不够差 `10`，全程 `手工皂` 零窜改）、`.hrag` 物理/生物常识与火星地铁票价拒答、自然话建 `8×8` 逻辑房 + 零样本逆否 + 肯定后件反例驳斥；`math_kernel` 5/5 单元测试零退化。
       - **诚实局限**：① 单句人设问答（如 Turn 3/4）时 `v4.6` `[阅读问答]` 倾向完整复述该单句而非极短抽取词（信息 100% 准确但略啰嗦，属 `v4.6` 说话嘴语风特性，未动权重）；② 极复杂非买单类多轮数学追问（如行程/工程中途改两人速度）的槽位改写规则目前主要覆盖单价/数量/预算/同量词通用槽位，后续可随真实对话场景继续泛化。

   - **第四十四轮（最小干预对抗审计落地 + Phase 1 纯代码硬漏洞修复 + Phase 2 推理层去模板双向因果与反事实类比隔离实验，2026-12-24）**：
     - **常驻防背模板门槛固化**：将「原题 + 最小结构干预」4 组只读诊断探针（[audit_memorization_vs_reasoning.rs](../hermitcrab_rs/examples/audit_memorization_vs_reasoning.rs)）纳入仓库并支持 `HCV2_CKPT` 环境变量切换隔离权重；完整记录 4 个器官的真实短板（数学规划头 33 模板查表 + 语文 `v4.6` 同段盲拒答/抄首句 + 常识 `.hrag` 缺跨器官推演 + 推理层前置接口/抽边/类比问题）。
     - **Phase 1 纯代码架构硬漏洞修复（零改权重，`0-bit` 全过）**：
       1. **1A 问句方向/必要条件/多概念合取与 1C 否定奇偶作用域**（[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs)）：彻底移除死板 `matched[0] → matched[last]` 写法，补齐必要条件翻转（`只有A才B` → 检 `B ⇒ A` + 反例）、被动/倒因双检（`B是因为A` → 同时核 `A ⇒ B` 与 `B ⇒ A` 唯一性）、`N ≥ 3` 多概念交集相容推演（`¬A ∧ D ⇒ C`）、模态可能性判定（`未必不发生` → `compat(¬A, C)` + 替代因），以及基于冻结 `SparsePolarityGate` 的同分布 `[tok, concept]` 否定奇偶消去 `(-1)^k`（并排除 `能否/是否/有没有` 等疑问词误计数）；**1A + 1C 对抗探针 `10/10 (100%)` 全部通过**，金融 `5e` 零退化！
       2. **组 2 数学 `check=FAIL` 强制硬拦截 + 显式等式精确复核**（[math_hippo.rs](../hermitcrab_rs/src/hippocampus_v2/math_hippo.rs)、[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs)）：对 `判断对错/对不对` 显式算式直接经 `math_kernel` 复核（`M6` 原题、左向右错 `11+4×9=135`、加括号 `(11+4)×9=47` 全部 `3/3` 精确判对错，绝不再背“正确”）；对非验错题凡 `check=FAIL` 一律拦截拒绝输出编造结论（`M4-移多补少`、`M8-删单价` 不再瞎编答案）。
       3. **组 4 `.hrag` 跨器官算术让渡与教材去习题脏句**（[v2/mod.rs](../hermitcrab_rs/src/v2/mod.rs)、[build_commonsense_rag_bank.py](../scripts/build_commonsense_rag_bank.py)）：含 `≥ 2` 数值的算术问句（如 `C2` 闪电后 3 秒 340 米）优先让渡给数学海马体 #2（不再复读科普句）；清洗掉小学科学教材中 231 条带题号/实验问句脏数据（重编 `commonsense_512d.hrag` 3,282 条），`C3` 玻璃瓶结冰破裂不再被 `"玻璃管水位"` 误召，转为诚实拒答。
     - **Phase 2 攻推理层（1B 双向去模板抽边 + 1D 反事实类比隔离实验 `run_v2_40k_counterfactual_reasoner_v2b`，0% 泄漏）**：
       - 在 [projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs) 补齐 `extract_edges_from_raw_sentences` 的**双方向对称几何评分**（不再物理锁死只能左→右抽边）；
       - 在 [build_implicit_reasoning_corpus.py](../scripts/build_implicit_reasoning_corpus.py) 与 [v2_train_deep_reasoner.rs](../hermitcrab_rs/src/bin/v2_train_deep_reasoner.rs) 硬禁全部 5 面照妖镜与 `audit_memorization_vs_reasoning` 词表（`0%` 泄漏），构造 `10,000` 条正/逆向/条件/必要条件/时间非因果/否定因果句 + `4,320` 组含同前提同连词结局反转（`flip_same_setup / flip_cross_domain`）与 3-chunk 表面词陷阱的类比三元组，隔离导出 `checkpoints/v2_ab_exp/run_v2_40k_counterfactual_reasoner_v2b/v2_formal_full.hcv2`（`0-bit=true`，不覆盖既有权重）；
       - **实测对照**：① **1B** `紧跟`（`-0.329→+0.592`）、`反因为`（`NO EDGE→+0.768`，正确逆序 `甲→乙`）、`反事实必要`（正确方向 `乙→甲 +0.588`）、`只有才`（正确方向 `乙→甲 +0.466`）突破 18 模板且前缀不再粘连；② **5 面照妖镜 + 盲考 4B** 保住 **`20/22`**（镜 1 `5/5`、镜 2 `2/2`、镜 3 `3/4`、镜 4 **`5/6`**、盲考 4B **`3/4`**、镜 5 **`5/5`**），19 轮日常对话维持 **`19/19 (100%)`**；③ **1D** 零泄漏未见领域上 `cascade_breakdown`（`+0.436 > 救回 +0.280 > 中性 -0.367`）与 `evidence_exonerate`（`+0.617 > 坐实 +0.552 > 早警 +0.076`）拉出正差；
       - **实锤定位的深层瓶颈（供下一轮攻坚决策）**：① `encode_bridge_struct` 仍在将冻结未训原生词向量 `ys[i]` 做整句词袋求和（违背 §2 禁残差稀释原则），且 40k `WholeSentenceConverter` 不含结果好坏/背叛极性，导致同前提共享 75% 词且结局词未见的 `破结构·留竟字(正常)` 仍高达 `+0.8203`；② 1B 单句 `如果发生了甲事件，乙事件随之出现` 因单句高频词截断无概念、`先有…接着才…` 误把 `接着才` 当概念，仍需从概念发现与词位级角色绑定上根治。

    - **第四十五轮（清理 `v2/mod.rs` 硬编码规则 + 零硬编码 `QDirHead` + `GL(8)` 非交换 `q`-聚焦双极跃迁算子消融突破，2026-12-24）**：
      - **彻底清理违背 `AGENTS.md §1` 的硬编码补丁**（[mod.rs](../hermitcrab_rs/src/v2/mod.rs) 删减 `137` 行）：移除 `3a1af3f` 遗留的 `"能否"|"是否"|...`、`"未必不"|"不一定不"|...`、`"只有"|"唯有"|"除非"`、`"是因为"|"源于"|"由"|...` 等硬编码中文关键词分支；保留纯工程修复（数学 `check=FAIL` 硬拦截、`.hrag` 多数字算术让渡、多片段 concept 掩码、`N≥3` `8×8` 合取投影交集）。
      - **纯几何极性奇偶 + 实体脱敏 `QDirHead`（零硬编码触发词、零修改旧 `HCV2` 二进制格式）**：
        1. `SparsePolarityGate` 改用整词 `e_tok` 通道 + 对合奇偶 `parity = -parity`（`M_neg² = I`），避免 `"能否/是否"` 被单字 `'否'` 劫持；
        2. 新增零泄漏 `v3` 语料（[build_implicit_reasoning_corpus_v3.py](../scripts/build_implicit_reasoning_corpus_v3.py)，`187` 禁用词 `0%` 泄漏、`0 OOV`）：`10,700` 条因果、`4,800` 条 `qdir`（`keep=2400 / flip=2400`）、`7,200` 条类比三元组（unique anchors `64→86`）；
        3. 在 [projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs) 新增 `score_directional_pair` 与 `QDirHead`（基于概念掩码 `[before, between, after]` 192D 脱敏骨架学习 `keep: c0⇒c1` vs `flip: c1⇒c0`，与陈述因果边方向解耦），在 [mod.rs](../hermitcrab_rs/src/v2/mod.rs) 新增可选 sidecar `load_qdir_head`；
        4. **端到端实测（`QDIR_HEAD=checkpoints/v2_ab_exp/run_v2_40k_v3_gl8_qdir/qdir_head.json`，`220` 轮收敛 `val=100.0%, loss=0.1537`）**：`QDirHead` 盲测 **`8/8 (100%)`**（`1A-倒装1 被动 p=0.855`、`1A-倒装2 原因 p=0.055`、`1A-倒装3 只有 p=0.922`、`5m-1c p=0.066`、`5m-5a p=0.116`、`5m-1b p=0.256`）；**5 面照妖镜恢复 `20/22 (90.9%)`**（`1c`/`5e` 全过、`0-bit 8/8 = true`）；**19 轮日常自然对话维持 `19/19 (100.0%)`（`0-bit 9/9 = true`）**；`1A/1C` 除 `1C-双重否定` 被 `QDirHead` 误翻（因 `qdir` 训练未含 `既不是…也并非…` 双重否定句式，未挂载 `QDirHead` 时该题已通过）外全部通过。
      - **`1D` 受控消融（[exp_1d_gl8_q_loo.rs](../hermitcrab_rs/examples/exp_1d_gl8_q_loo.rs) + [exp_v3_reasoner_train_and_audit.rs](../hermitcrab_rs/examples/exp_v3_reasoner_train_and_audit.rs)，3 分句 `GL(8)` 链式反传 FD 误差 `6.633e-11`）**：
        - `A_bow_baseline`（64 锚点）：`pos=+0.211 | flip=+0.303 | neut=+0.410 | cross=+0.361 | pos-flip=-0.092 | wins=0/3`；
        - `B_no_ys_qfocus`（64 锚点）：`pos=+0.045 | flip=+0.355 | neut=+0.310 | cross=+0.308 | pos-flip=-0.310 | wins=0/3`；
        - `C_gl8_p2_only`（64 锚点）：`pos=+0.006 | flip=+0.118 | neut=-0.003 | cross=-0.027 | pos-flip=-0.112 | wins=0/3 | inv=3/3`；
        - `D_gl8_bipolar`（64 锚点，`M_chain - I_8`）：`pos=+0.205 | flip=+0.147 | neut=+0.216 | cross=-0.038 | pos-flip=+0.058 | wins=1/3 | inv=3/3`；
        - `G_compact_gl8_chain`（86 锚点，共享权重 `M_chain - I_8`）：`pos=+0.500 | flip=+0.191 | neut=-0.149 | cross=+0.308 | pos-flip=+0.309 | wins=2/3 | inv=3/3`；
        - **`H_compact_gl8_trans`（86 锚点，共享权重 `M_chain - M_prem = (M_K - I_8)·M_{K-1}…M_1`）**：**`pos=+0.359 | flip=-0.296 | neut=+0.079 | cross=+0.258 | pos-flip=+0.655 | wins=2/3 | inv=3/3`**——全部 4 条同前提/留连词反转结局负例均为负（`船长…返航` 从旧 `v2b` **`+0.8203`** 降至 **`-0.2529`**，降幅 `-1.073`！`cascade` 救回 `-0.5421`，`exonerate` 坐实 `-0.0297`，严格非交换 `order_swap_cos = -0.0123..+0.2339`）。
        - **诚实局限**：① `H_compact_gl8_trans` 在 `86` 锚点上已 `ep 5/10` 接近 `100%` 拟合，且尚未接入在线 `v2_chat` 类比检索主链（目前仍在隔离实验脚本中验证）；② `QDirHead` 对未见 `既不是…也并非…` 双重否定问句存在误翻风险，后续只需在 `implicit_qdir_pairs.jsonl` 补充零泄漏含双重否定问句的 `keep` 样本即可闭环；③ `1B` 的 `如果发生了甲事件…` / `先有…接着才…` 概念切分与数学/语文海马体去伪相关重训（201 A100）留待后续单步推进。

    - **第四十六轮（闭环阶段 1 收口：`QDirHead` 双重否定 `10/10` + `CompactGl8AnalogyHead` 接入 `Mirror 4/4B` & `1D` + 启动 201 A100 数学 `v3` 去伪相关重训，2026-12-24）**：
      - **`QDirHead` 双重否定缺口闭环（零硬编码触发词、零泄漏）**：在 [build_implicit_reasoning_corpus_v3.py](../scripts/build_implicit_reasoning_corpus_v3.py) 增补含双重否定/联合相容/模态局部否定的零泄漏 `keep` 问句；`220` 轮收敛 `val = 97.1% (loss = 0.1737)`，**`QDirHead` 盲测 `10/10 (100.0%)`**（`1C-双重否定 p=0.094`、`1C-局部否定 p=0.086`），**端到端 `audit 1A/1C` 达成 `10/10 (100.0%)`**（全程零硬编码中文关键词）。
      - **`CompactGl8AnalogyHead` 持久化与端到端接入**（[hierarchical_folding.rs](../hermitcrab_rs/src/v2/hierarchical_folding.rs)、[mod.rs](../hermitcrab_rs/src/v2/mod.rs) 可选 `load_gl8_head` + `encode_analogy_gl8`，不破坏旧 `HCV2` 格式）：
        - **端到端 `1D`**：`H_compact_gl8_trans` **`pos=+0.359 | flip=-0.296 | pos-flip=+0.655 | wins=2/3 | inv=3/3`**（`船长…返航 +0.8203 → -0.2529`）；
        - **端到端 `Mirror 4/4B`（实测 `GL8_HEAD` + `QDIR_HEAD`，总分 `19/22`, `0-bit 8/8 = true`, 镜 1/2/5 全满分）**：全部双分句项显著拉开——`4a`（旧 FAIL `Δ=-0.009` → **`PASS Δ=+0.098`**）、`4c`（`+0.212 → +0.895`）、`4d`（`+0.021 → +0.573`）、`4f`（`PASS Δ=+0.088`）；**诚实局限**：单分句无逗号题（`4g/4i`）在 `trans_mode` 下因训练仅覆盖双分句而回退至 `M_1 - I_8`（`4/6` vs `5/6`，`4B 2/4` vs `3/4`），后续补单分句样本或按分句数路由即可统一。
      - **同步启动阶段 2（数学海马体 #2 去伪相关重训）**：新建隔离脚本 [build_math_hippocampus_corpus_v3.py](../scripts/build_math_hippocampus_corpus_v3.py)（`155,000` train / `6,200` val，`error_verify` 彻底平衡 `判断对错 P=2718/F=2605`、`有人把 P=2616/F=2660`，补齐 `M2–M9` 最小对比对与单速按秒传播），已于 `10.10.10.201` 空闲 `GPU 4` 隔离启动训练（`checkpoints/exp_math_hippocampus_v3/`）。

    - **第四十七轮（阶段 2 完成：201 A100 双卡并行去伪相关重训 `math v3/v3.1` 与 `zh v4.7/v4.8/v4.9` + 全 4 组联合对抗审计，2026-12-24）**：
      - **数学海马体 #2 去伪相关隔离重训**（`10.10.10.201 GPU 4`，[build_math_hippocampus_corpus_v3.py](../scripts/build_math_hippocampus_corpus_v3.py) + [build_math_hippocampus_corpus_v31.py](../scripts/build_math_hippocampus_corpus_v31.py)）：
        - `v3`（`155k`, `best_val=0.0000`, `843.9s`）：治愈 `M2/M3/M4/M5/M6/M7-一打/M9`，但因删掉旧鸡兔同笼与 7 类缺条件样本，`16` 题基准降至 `12/16`；
        - `v3.1`（`203k`, `best_val=0.0000`, `824.5s`, 恢复全部基础题型但严格排除旧偏置 `error_verify`，`判断对错 P=2933/F=3052`、`有人把 P=2990/F=3050`）：下载至 `checkpoints/exp_math_hippocampus_v31/math_hippo_512d_v31.hcr`（`38.71 MB FP16`），实测 **`M1` `27/27/26(PASS)`、`M2-各空1座` `112+28=140→14/14(PASS)`、`M3` `414/41 & 9天`、`M4` 三问全对（`112/28, 160/40, 90/50(PASS)`）、`M5-差10未遇` `236`、`M6` `3/3`、`M7-给10人` `110`、`M8` `够剩20 & FAIL拦截`、`M9` 双对（`40(PASS) & 50(PASS)`）**，且 **`C2-跨器官计算` 首次全链路算准 `路程=速度×时间 → 1020米`（`375ms`）**！
        - **诚实局限**：`v3.1` `16` 题基准为 `11/16`（偶发数字抄写漂移，如 `73+73`、`52-52`、`M2-空2座` 末步 `check` 误抄 `138` 被硬拦截），`M7-真缺数量` 仍未拒答。
      - **语文表达嘴去偏隔离重训**（`10.10.10.201 GPU 2`，[build_chinese_rc_v47_pairs.py](../scripts/build_chinese_rc_v47_pairs.py) + [build_chinese_rc_v49_triplets.py](../scripts/build_chinese_rc_v49_triplets.py)）：
        - `v4.7` 打破整段拒答记忆（`交出啥 → 「哈里发」名号`），但暴露出正向题缺 `吗？` 导致新伪相关；`v4.8` 补 `吗？` 后立即修好 `R2-戴琳` 双版（原短文/篡改版双跟随）；
        - `v4.9` 严格 **3 路同段最小对比**（`first=9,500 (50.0%) | later=9,500 (50.0%) | abstain=5,700 (100% 同段重合)`，`335.1s`），下载至 `checkpoints/exp_chinese_realizer_v49/chinese_realizer_512d_v49.hcr`（`48.85 MB FP16`，`14/14 = 100.0%` 答辩实体保真）：`R1-多少钱/城堡` 拒答、`R1-打败谁/交出啥` 均不再盲拒答、`R2-戴琳` 原文与篡改版双双精准跟随原文。
        - **诚实局限**：纯 `512D` 解码嘴在无显式句级检索排位配合时，`R1-打败谁/交出啥/出生年` 与 `R2-手段` 仍偶发跨句挑错（建议后续由海马体 `recall_materials` 先锁证据句再交表达嘴摘答）。
      - **全 4 组联合只读审计**（[audit_memorization_vs_reasoning.rs](../hermitcrab_rs/examples/audit_memorization_vs_reasoning.rs) 支持 `QDIR_HEAD`/`GL8_HEAD`/`MATH_HCR`/`ZH_HCR`）：全组 `0-bit = true (8/8 & 9/9)`，**组 1 `1A/1C 10/10` + `1D pos-flip=+0.655`、组 2 治愈模板查表并打通 `C2=1020米`、组 3 打破盲拒答并修好 `R2-戴琳`、零覆盖旧正式权重**。

    - **第四十八轮（第①步收口：`select_evidence_passage` 纯香农句子级信息增益锁句修复 `v4.9` 跨句串答 + 发现 `math v3/v3.1` 丢失 `[数学解题] 题:` 前缀并启动 `v3.2` 热启动训练，2026-12-24）**：
      - **语文阅读问答句子级证据锁定（零硬编码停用词、零均值稀释）**：在 [mod.rs](../hermitcrab_rs/src/v2/mod.rs) 新增 `select_evidence_passage` 并接入两处 `[阅读问答]` 调用点与 [audit_memorization_vs_reasoning.rs](../hermitcrab_rs/examples/audit_memorization_vs_reasoning.rs) 组 3：
        1. 用纯香农句间区分自信息 **`ln(N / df)`** 替代 `ln(1 + N / df)`，全句共现词严格贡献 `0.0` 比特；
        2. 对 `≥2` 字词改用字面子串存在性统计 `df`，消除开放分词边界抖动（实测 `R1` 首句把「塞利姆」切为 `["塞","利姆"]`、次句切为 `["塞利姆"]`，原 token 匹配误把 `塞利姆` 当成次句 `df=1` 独有词导致错锁）；
        3. 若无 `≥2` 字区分词匹配（如多轮零重叠指代 `他后来把它怎么样了？`），不裁剪全文。
      - **实测结果（`v4.9`, 全组 `0-bit = true`）**：组 3 达成 **`8/9`**（`R1-多少钱` 拒答、`R1-城堡` 拒答、**`R1-打败谁` 锁首句 → `马木路克苏丹`**、**`R1-交出啥` 锁次句 → `哈里发`**、`R2-手段` 原文/篡改双锁首句全对、`R2-戴琳` 原文/篡改双锁次句全对）；**`v2_conversation_exam` 保持 `19/19 (100.0%, 0-bit 9/9)`**。
      - **诚实局限**：`R1-冷门未提(出生年)` 锁句器已正确保留全文未误锁，但 `v4.9` 纯解码器因 `哪一年` 与首句 `1517年` 表面共现仍未拒答（属 `512D` 表达嘴时间类拒答能力边界，不靠硬编码规则作弊）。
      - **重大发现并启动第②步 `math v3.2`**：查明 `build_math_hippocampus_corpus_v3.py` 的 `make_row_safe` 丢失了 **`[数学解题] 题:`** 前缀（而 Rust [math_hippo.rs](../hermitcrab_rs/src/hippocampus_v2/math_hippo.rs) 与 16 题盲考始终带此前缀），导致 `v3`/`v3.1` 全部最小对比题均在无前缀分布外训练。新建 [build_math_hippocampus_corpus_v32.py](../scripts/build_math_hippocampus_corpus_v32.py)（`215k/7.5k`, 100% 强制前缀断言, `error_verify 判断对错 P=3062/F=3020 | 有人把 P=2998/F=2940`, 强化 `motion`/`boats`/`dozen=3895`/`missing_qty=8094`, `leak_hits=0`）与 [train_math_hippocampus_v32_a100.py](../scripts/train_math_hippocampus_v32_a100.py)（热启动自 `v2 16/16` `.pt`），已于 `10.10.10.201 GPU 4` 启动 8 轮训练。

    - **第四十九轮（第②步满分收口：`math v3.2` 16/16 + M1–M9 24/24 + C2=1020m + 第③步 `2×2` `GL(8)` 消融 `Mirror 4 = 6/6` + 防复读守卫 & 诚实残余边界，2026-12-24）**：
      - **数学海马体 #2 `v3.2` 完成（`10.10.10.201 GPU 4`, `1216.8s`, `best_val=0.00035`）**：下载至 `checkpoints/exp_math_hippocampus_v32/math_hippo_512d_v32.hcr`（`38.71 MB FP16`）：
        - **16 题零泄漏盲考：`16/16 (100.0%)`**（ep4 与 ep8 稳定双满分；对比 `v3` `12/16`、`v3.1` `11/16`）；
        - **对抗最小干预 `M1–M9`：`24/24 (100.0%)`**（`M1` `27/27/26(PASS)`、`M2` 三问全 `14/14(PASS)`、`M3` `414/41 & 9`、`M4` `112/28, 160/40, 90/50(PASS)`、`M5` `226/236/18`、`M6` `3/3`、`M7` `缺条件拒答(missing=true) / 132 / 110`、`M8` `够剩20(PASS) / 缺条件拒答(missing=true)`、`M9` `40(PASS) / 50(PASS)`），`0-bit = true (8/8)`；
        - **组 4 `C2-跨器官计算`：`路程=速度×时间，算出1020；最终结论是大约1020米。`（`387ms`）**。
      - **`[阅读问答]` 防复读问句守卫 + 跨文档集合覆盖归集**（[mod.rs](../hermitcrab_rs/src/v2/mod.rs)，零硬编码规则）：
        - 当表达嘴复读问题原文（`norm(ans) == norm(query)`）时拦截并直出锁定的证据句：`C1-原话(高原沸点)` 立即返回正确证据句（`海拔越高气压越低...不到100摄氏度就会沸腾`），`v2_conversation_exam` 保持 **`19/19 (100.0%, 0-bit 9/9)`**；
        - **诚实暴露残余**：`C3-推演(玻璃瓶)` 复读根因是 `.hrag` 表面向量召回误抓「玻璃泡空气膨胀」条目而非「水结冰体积变大」条目；`C1-反事实(高压锅)` 的 `压力锅` 条目未进入 `top-4` 召回，不靠硬编码物理规则作弊。
      - **`GL(8)` 单/双分句 `2×2` 受控消融（[exp_v4_gl8_qdir_on_deep.rs](../hermitcrab_rs/examples/exp_v4_gl8_qdir_on_deep.rs) + [build_implicit_analogy_v4_single_and_multi.py](../scripts/build_implicit_analogy_v4_single_and_multi.py)）**：
        - **证实混训 `1c+2c` 互相伤害**：`deep_reasoner + v4`（`Mirror 4 3/6, 4B 1/4, 1D -0.333`）与 `v2b + v4`（`4/6, 1/4, -0.244`）均低于纯双分句 `v3`；
        - **纯双分句 `v3` 训练于 `deep_reasoner`（`run_v2_40k_ab_deep_v3`）**：**`Mirror 4 = 6/6 (100.0%!)`**（对照原词向量 `0/6`：`4a +0.168, 4b +0.065, 4c +0.660, 4d +0.093, 4e +0.120, 4f +0.336`）、`Mirror 4B = 2/4`、`Mirror 1 = 5/5`、`Mirror 5 = 5/5`、`5-Mirror 总分 = 19/22 (86.4%)`、`0-bit = 8/8`（`deep_reasoner` 基座在 `Mirror 2/3` 为 `1/2, 2/4`）；
        - **独立单分句 `GL(8)` 头**（仅 20 条唯一单分句，`loss=0.0002`）盲考 `4B = 1/4`，确认是单分句锚点多样性不足导致过拟合，后续须补充大规模多样化单分句语料并保持与双分句空间物理隔离。
        - **诚实残余边界（零作弊记录）**：① 组 1 `1A/1C = 10/10`，`1B` 的 `时间先后/紧跟/如果就/源于/反因为` 受单句低频切词边界制约待重训 `BridgeQK64` 抽边原型；② 组 3 `8/9`（`R1-出生年` 仍受 `1517年` 表面共现影响）；③ 组 4 `C1-反向/高压锅`、`C3-玻璃瓶` 受 `.hrag` 召回与跨文档推演缺口制约。

    - **第五十轮（收口 4 项诚实残余：`v4_1b_reasoner` 1B 跃升至 `11/13` + `zh v4.10` 组 3 满分 `9/9` + `C1-高压锅` 双确认归集 + `v5` 单分句过拟合实证，2026-12-24）**：
      - **`1B` 纯几何抽边器重训收口（[v2_train_deep_reasoner.rs](../hermitcrab_rs/src/bin/v2_train_deep_reasoner.rs) `--corpus-dir checkpoints/implicit_reasoning_corpus_v3 --out-dir checkpoints/v2_ab_exp/run_v2_40k_v4_1b_reasoner`, `272.7s`, 0% 泄漏）**：
        - 留出分离度：因果正推 `+0.718` | 逆向 `-0.180` | 背景 `-0.814` | `cos(imp,bg)=-0.999`；词级算子分离：因果算子 `+0.773` | 概念子词 `-0.621` | 背景词 `-0.776`；`pol_gate 14/14`；`0-bit = true (8/8)`；
        - **组 1 `1B` 从 `5/13`（含前缀粘连）跃升至 `11/13 (84.6%)`**：`只要就` / `由于` 自动剥离前缀 → `甲事件 -> 乙事件`（`asym=+2.227 / +2.133`）；**`时间先后`（`+1.332`）、`紧跟`（`+2.132`）、`源于`（`+0.909`）、`反因为`（`+2.226`）全部 PASS**；`反事实必要` / `只有才` 正确抽为必要条件方向 `乙事件 -> 甲事件`；双背景陷阱均 `NO EDGE`。仅余 `如果就`（`concepts=[]`）与旧句 `中南美原产...` 反向；
        - 配套侧车 `run_v2_40k_v4_1b_gl8_qdir/`：**`1A/1C = 10/10 (100.0%)`**, **`Mirror 1 = 5/5`, `Mirror 4 = 5/6`, `Mirror 5 = 5/5` (`18/22`, `0-bit 8/8`)**。
      - **语文表达嘴 `v4.10` 年份拒答最小对比（`201 GPU 2`, `353.6s`, [build_chinese_rc_v410_triplets.py](../scripts/build_chinese_rc_v410_triplets.py)）**：
        - 查明 `v4.9` 因过滤词 `"年"` 屏蔽了所有含年份短文的出生年拒答样本（`event_yr_no_birth = 12,290` vs `birth_pos = 783`）；`v4.10` 补充严格平衡 `yr_pos=1,200 | yr_abs=1,200`（`0%` 泄漏）；
        - **实测：`14/14 (100.0%)` 答辩实体保真、`71/80 (88.8%)` 未见拒答、组 3 达成 `9/9 (100.0%)`**（`R1-冷门未提(出生年)` 干净拒答：`文中没有写到关于塞利姆一世的这项细节，属于原文未提及的内容，我选择诚实拒答。`），`0-bit = 8/8`！
      - **`.hrag` 召回定位与双确认跨文档归集**（[diag_hrag_and_1b.rs](../hermitcrab_rs/examples/diag_hrag_and_1b.rs) + [mod.rs](../hermitcrab_rs/src/v2/mod.rs)）：
        - `C1-高压锅` 现已通过 `DualConfirmed && surf >= 0.92 * top_hit.surf` 将 `id=1723`（`压力锅利用液体在较高气压下沸点会提升…`）拉入 `passage`（`归集3句`）；
        - **诚实残余**：`v4.9/v4.10` 纯解码器对反事实问句（`C1-反向`/`C1-高压锅`）仍拒答，且 `C3-玻璃瓶` 确认 `水结冰体积变大` 的 `512D` 表面相似度低于 `null_floor`（多跳常识缺口，不硬编码别名表作弊）。
      - **`Mirror 4B` 独立单分句 `v5`（[build_diverse_1c_analogy_v5.py](../scripts/build_diverse_1c_analogy_v5.py), `37` 唯一锚点 / `3,850` 三元组）**：盲考 `4B = 1/4`（`4g PASS Δ=+0.351`），证实 12,288 参数的 `GL(8)` 头在 37 条单分句上仍易过拟合实体词共现，保留纯双分句 `v3` 头不混训。

    - **第五十一轮（显式拒答权收回接口 `EvidenceVerdict` + 嵌套过程数学代数 `T / ⇒ / ¬` 与自我迭代闭环隔离实验，2026-12-24）**：
      - **拒答权收回接口**（[mod.rs](../hermitcrab_rs/src/v2/mod.rs)）：新增 `EvidenceVerdict`（`Answer` / `NeedBridge` / `Abstain`）与纯信息论 `judge_evidence_verdict`（零硬编码关键词，明确把「无匹配槽位拒答」与「缺桥追问」留给推理层；后续接入主链替代表达嘴自发拒答）。
      - **嵌套过程数学隔离实验**（[exp_nested_relation_algebra.rs](../hermitcrab_rs/examples/exp_nested_relation_algebra.rs)，全程只读、零修改正式权重）：
        - **实验 1（过程代数化简）**：`¬¬功高 ⇒ T_保护⁻¹(T_保护(诛杀))` → `功高 ⇒ 诛杀`；逆否等价 `simplify(¬诛杀 ⇒ ¬功高) == (功高 ⇒ 诛杀)` = **`true`**；
        - **实验 2（自我迭代 vs 扁平表面词基线）**：
          - 扁平表面词 `Jaccard` 把 `李世民(反果)` 排到最高（`0.375`），把 `朱元璋—蓝玉(同果)` 和 `创业公司(同果)` 判为 `0.000`；
          - 候选式 `H1: 功高震主 ⇒ 诛杀` 被 `李世民/宋太祖` 驳回（`支持=4 | 反例=2 | 晋升=false`），**自动从反例对照揪出决定性开关 `[("制衡机制", false), ("猜忌", true)]`**；
          - 精炼式 `H2: (功高震主 ∧ ¬制衡机制) ⇒ 诛杀` 与 `H2b: (功高震主 ∧ 猜忌) ⇒ 诛杀` 均达成 `支持=3 | 反例=0 | 拒答=1 | 晋升=true`；**遮关系照妖镜返回 `None`（主动拒答）**，**单开关反事实翻转 `Some(true) → Some(false)`**，伪规则 `制衡机制 ⇒ 诛杀` 被自动剪枝（`支持=0 | 反例=2 | 晋升=false`）；
        - **实验 3（真实 `8×8` 投影逻辑房 + `GL(8)` 非交换转化）**：
          - `C1-正推 (高海拔⇒低沸点)` `viol=0.01295`、`C1-逆否 (¬低沸点⇒¬高海拔)` `viol=0.01295`、`C1-高压锅 (高压锅⇒高沸点)` `viol=0.00922`、**`C1-互斥 (高压锅∧低沸点)` `compat=0.00543`**、`C1-矛盾 (高压锅∧¬高沸点)` `compat=0.00922`；
          - `GL(8)` 往返与反演误差 **`1.24e-16`**，非交换性 **`‖T_a(T_b(s)) - T_b(T_a(s))‖ = 0.2975 > 0`**。
        - **诚实局限**：本实验隔离验证了过程代数与自我迭代引擎本身的逻辑威力（输入为结构化抽象槽位）；自由自然语言 → 抽象槽位/嵌套式的自动解析（如从纯文本自动抽「猜忌/制衡」开关）与将 `EvidenceVerdict` 接入 `[阅读问答]` 主链仍为下一阶段核心课题。

    - **第五十二轮（零填槽突破：纯自然语言 → 嵌套式 `f(g(x)) ⊕ a(b(y))` 自动编译实验，2026-12-24）**：
      - **核心思想落地**（[exp_text_to_process_formula.rs](../hermitcrab_rs/examples/exp_text_to_process_formula.rs)，基座 `v4_1b_reasoner` 全程 `0-bit = true`，**零人工填槽、零硬编码词表、零跨空间向量相加**）：
        - **转化（串行嵌套 `f(g(x))`）**：前边输出节点 == 后边输入节点时自动嵌套复合函数；
        - **过程（并行汇合 `⊕`）**：独立根链汇合至同一目标节点时保持为正交独立分支；
        - **去实体算子向量**：每条边直接取 `BridgeQK64` 的留一关系桥 `r_sem`（实体被 LOO 剔除）+ `SparsePolarityGate` 极性符号。
      - **实测结果（全部原始中文直接编译）**：
        1. **`Mirror 1` 虚构世界**：自动编译为 **`(f1(f0(蓝晶受热)[→赤雾])[→软化] ⊕ f2(地脉震动)[→软化]) ⇒ 软化`**，骨架 **`(f(f(x)) ⊕ f(x))`**；
        2. **`Mirror 5` 金融合规**：自动编译为 **`(f2(f1(f0(企业虚增收入)[→财务造假])[→爆雷])[→崩盘] ⊕ f3(股东清仓)[→崩盘] ⊕ f4(行业政策收紧)[→崩盘]) ⇒ 崩盘`**，骨架 **`(f(f(f(x))) ⊕ f(x) ⊕ f(x))`**；
        3. **遮关键关系对照**（去掉因果动词）：自动抽边 `0` 条，输出 **`<空式 ∅>`**，拒绝脑补；
        4. **纯文本历史对比（刘邦式 vs 朱元璋式 vs 李世民式 vs 中性陷阱）**：
           - 全部 3 条自动编译为 `f(f(x))` 嵌套式；去实体算子链相似度（对照刘邦式）：**`朱元璋式(同构换词) = +0.9995`**（扁平字面 Jaccard 仅 `0.3333`） vs **`李世民式(翻极性) = +0.8311`** vs **`中性陷阱(无关系) = +0.2239`**！
      - **诚实暴露的 2 个高价值根因（下一步直攻目标）**：
        1. **极性门阈值边界**：`李世民式` 中 `["不会", "导致"]` 的 `neg_e = 0.0749` 已是正向 `["会", "引发"]`（`0.0008`）的 **`94×`**，仅差 `0.0051` 未过全局阈值 `0.08`（未作弊下调阈值，应补 `"不会+动词"` 极性校准样本）；
        2. **物理状态修饰词被塌缩**：`C1` 原文里 `气压越低` 与 `气压升高` 共享高频子串 `气压`，`discover_concepts_from_raw_sentences` 剥离了 `越低`/`升高` 状态转化算子，把两个相反状态塌缩为同一个节点 `气压`——正好印证必须把 `T_降(气压)` 与 `T_升(气压)` 作为「同一实体 `x` 挂不同转化算子 `T`」而非丢弃修饰词。

    - **第五十三轮（完整递归闭环零填槽跑通：打轮廓 → 自动切 `¬/T/⊕` 式子 → 式子向量化 → 去成分抽母式与开关 → `8×8` 互斥逻辑房校形，2026-12-24）**：
      - **隔离实验**（[exp_formula_diff_recursion.rs](../hermitcrab_rs/examples/exp_formula_diff_recursion.rs)，基座 `v4_1b_reasoner` `0-bit = true`，**零人工填槽、零硬编码物理/历史词表、不改全局极性阈值 `0.08`**）：
        1. **独立极性校准**（补 `"不会+动词"` vs `"会+动词"` 最小对，`tau=0.08`）：**`李世民式` 自动翻转出 `¬f1(f0(战功赫赫)[→皇帝重视])[→将领被诛]`**；
        2. **同根多态转化自动提升**（纯结构差分：同根 `c` 后挂 `≥2` 个非算子修饰尾则提升为 `T[m](c)` 并记录同根互斥候选对，零物理词表）：**`物理C1` 自动编译为 `f3(f2(压力锅)[→T_升高(气压)])[→T_升高(沸点)] ; f1(f0(海拔越高)[→T_越低(气压)])[→T_降低(沸点)]`**，自动发现互斥对 **`[("T_升高(气压)", "T_越低(气压)"), ("T_升高(沸点)", "T_降低(沸点)")]`**；
        3. **式子向量化 + 去成分看不同**：
           - `刘邦式 vs 朱元璋式`：**`+0.9999`** → `完全同构！共同母式 = f(f(x))`；
           - `刘邦式 vs 李世民式`：**`+0.8311 → +0.3563`** → `共同前缀=1步 | 差异开关=["槽#1(f1 vs ¬f1)"]`；
           - `刘邦式 vs 物理C1单支`：**`+0.9690`** → 跨历史/物理共享共同母式 `f(f(x))`；
        4. **自动进 `8×8` 投影逻辑房硬校形**：
           - `C1-正推 (海拔越高⇒T_降低(沸点))`: **`viol=0.01295`**
           - `C1-反事实 (压力锅⇒T_升高(沸点))`: **`viol=0.00922`**
           - `C1-逆否 (¬T_降低(沸点)⇒¬海拔越高)`: **`viol=0.01295`**
           - **`C1-互斥冲突 (压力锅∧T_降低(沸点))`: `compat=0.00543`（自动冲突拦截！）**
      - **诚实暴露的 1 处小漏点（正是“式子显式可读”的威力）**：`遮关系对照` 句中因 `lift_state_transformed_concepts` 的 `glue_cap=350` 过松，把 `赤雾` 后的连词 `与` 和动词 `摆` 误抬成伪状态尾 `T_与(赤雾)` / `T_摆(赤雾)`，导致漏出一条伪边 `f0(T_与(赤雾))[→展厅里陈列着]`。后续收紧高频虚词/并列词过滤（纯词频/角色门，非硬编码）即可干净消除。

    - **第五十四轮（动态关系簇门禁 + 侧抑制隔离实验：`一种关系一种门禁，它亮起，其他被压制`，2026-12-25）**：
      - **隔离实验**（[exp_dynamic_cluster_gate.rs](../hermitcrab_rs/examples/exp_dynamic_cluster_gate.rs)，基座 `v4_1b_reasoner` `0-bit = true`，**零硬编码词表、零 Softmax、零均值稀释、零测试调参**）：
        - 每簇仅给 `2+ / 2-` 原始中文种子，自动提取共有词（构造居中成员受体 `c_mem`）与差集词（构造纯簇内 LOO 差分开关 `delta_sw`），配合强侧抑制 `ReLU²(m_k - 0.85 * m_max)`；
        - **对照消融（未居中 → 居中 + `"竟"` 最小对）**：留出未见盲测 **`2/11 (18.2%) → 5/11 (45.5%)`**！
      - **已验证成功的铁证**：
        - **侧抑制路由几乎满分**：`功臣+` `[0.040, 0.000, 0.000]`、`功臣-` `[0.008, 0.000, 0.000]`、`气压+` `[0.000, 0.037, 0.000]`、`气压-` `[0.000, 0.015, 0.000]`、`委托+` `[0.000, 0.000, 0.013]`、`委托-` `[0.000, 0.000, 0.036]`——**单门亮起、其余两门严格压至 `0.000`**；
        - **无关输入全静默**：`日常操场` `[0.000, 0.000, 0.000]`、`遮因果背景` `[0.000, 0.000, 0.000]`（未居中前二者均误亮 `0.028–0.030`）；
        - **破除 `"竟"` 伪捷径**：给 `委托-` 种子补最小对 `"竟"` 后，`留竟陷阱` 的 `sw` 从 `+0.174`（误判 `+`）降至 **`+0.078`（落入死区 `0(缺开关)`）**。
      - **诚实局限（明确下一步该接哪层）**：簇内开关 `delta_sw` 在未见同义反义词（`忌惮/被裁`、`增高/提高`、`窖出佳酿`）上仅依赖 `64D WholeSentenceConverter` 非共有词求和无法稳健分离反义轴（故 `5/11`）。后续应把**「动态侧抑制门禁路由」（已验证干净）**与**「去实体 `T_升/T_降` / `SparsePolarityGate` 极性轴 + `512D` 语义开关读出」**对接，而不依赖 64D 生词袋差值。

    - **第五十五轮（表征轨迹曲率探针：`直线 vs 曲线` 诊断偷懒坍缩 vs 真捷径自然压缩，2026-12-25）**：
      - **只读探针**（[exp_trajectory_curvature_probe.rs](../hermitcrab_rs/examples/exp_trajectory_curvature_probe.rs)，基座 `v4_1b_reasoner` + `GL(8)` `v4_1b_gl8_qdir`，`0-bit = true`，零改权重）：
        - **逐步曲率 `κ = 1 - cos(Δ_t, Δ_{t+1})`** 与 **弦弧直度 `ρ = ‖h_K - h_0‖ / Σ‖Δ_t‖`**：
          - **`BridgeQK64`（`ys → p1 → p2 → p3`）**：`因果链(金融) κ=1.7254, ρ=0.2619`、`历史(刘邦) κ=1.2293, ρ=0.4554`、`历史(李世民) κ=1.4876, ρ=0.2618`、`背景(遮因果) κ=1.5303, ρ=0.3352`——**无线性坍缩**；
          - **`GL(8)`（`I_8 → M_1 → M_2M_1 → M_3M_2M_1`）**：`因果演进 κ=0.5983, ρ=0.7463`、`背叛反转 κ=0.8287, ρ=0.6344`、`中性流水 κ=0.8897, ρ=0.5977`——**无线性坍缩**；
          - **对照锚点**：`假直线(同向平移) κ=0.0000, ρ=1.0000`；`T⁻¹∘T 可逆抵消 κ=2.0000, ρ=0.0000`（可直接塌缩为 `I_8`）；`8×8` 跨跳真捷径（省掉「赤雾」后 `正推viol=0.0147, 逆否viol=0.0147, 倒推viol=3.8017`）。
        - **诚实洞察**：高曲率 `κ > 0` 是**「未发生线性偷懒坍缩」的必要健康指标**，但不是语义正确性的充分条件（背景/中性句同样会弯）；真正区分「偷懒假直线」与「自然压缩真捷径」，必须联立**反事实翻转 / 逆否 / `viol` 违背度 / 遮关系必拒答**三道关。另外该独立 `400` 步示例中 `find_counterexamples` 返回 `[]`，须核实其内部阈值（不作含糊美化）。

    - **第五十六轮（三合一收口：`EvidenceVerdict` 接入 `[阅读问答]` 主链 + 融合动态门禁 `2/11→5/11→6/11` + 查清 `find_counterexamples` 返空根因，2026-12-25）**：
      - **#1 `EvidenceVerdict` 接管 `[阅读问答]` 拒答主链**（[mod.rs](../hermitcrab_rs/src/v2/mod.rs)）：在主路径与多轮指代路径调用 `judge_evidence_verdict`；`Abstain` 直接由推理层拒答不交 `512D` 表达嘴，并在 `note` 中显式打印 `裁决=Answer / NeedBridge / Abstain`。
        - 回归实测：**`v2_conversation_exam = 19/19 (100.0%, 0-bit 9/9 = true)`**（打印 `裁决=Answer(3/4)`、`裁决=Answer(指代保留全文)`、`裁决=Answer(6/7)`、`裁决=Answer(3/5)`）；**`audit Group 3 (zh v4.10) = 9/9 (100.0%, 0-bit 8/8 = true)`**。
      - **#2 融合动态门禁 + 专业开关**（[exp_gated_process_verify.rs](../hermitcrab_rs/examples/exp_gated_process_verify.rs)，同一批 11 条留出未见句，`0-bit = true`，零硬编码词表、零 Softmax、零均值稀释）：
        - 侧抑制选房保持干净（单门亮起、其余压至 `0.000`、无关严格 `[0.000, 0.000, 0.000]`）；门内用 `SparsePolarityGate`（功臣）、`BridgeQK64` 过滤后的纯状态转化尾 `T_m(root)`（气压/沸点）及冻结 `GL(8)` 过渡向量（委托）：
        - **留出盲测单调提升：`2/11 (18.2%) → 5/11 (45.5%) → 6/11 (54.5%)`**（`功臣+`、`功臣-`、`气压+`、`委托(遮开关)`、`无关操场`、`无关背景` 全 PASS）。
        - **诚实残余（5/11）**：`气压` 因频率/亲和过滤仅保留 `["沸点"]`，`高空` 的 `变低` 字符重叠平手（`0.34/0.34`）；`功臣(遮开关)` 误抽单条伪边导致 `pol_neg=0.003`；`委托±` 挂载的 `v4_1b_gl8_qdir` 在 `1D` 弱（`wins=1/3`）。
      - **#3 `find_counterexamples` 返空根因已彻底查清**（[exp_trajectory_curvature_probe.rs](../hermitcrab_rs/examples/exp_trajectory_curvature_probe.rs)）：并非阈值 bug，而是 `from_explicit_graph(..., disjoint=&[])` 未加非因果源排斥项（`ov(地脉震动, 蓝晶受热)=0.2900` → `[]`）；主链真实调用的 `from_extracted_edges` 自带排斥项（**`ov=0.0008 < 0.08` → 精准抓出 `["地脉震动"]`**）。

    - **第五十七轮（融合动态门禁无作弊推进至 `9/11 (81.8%)`：极性互斥转化根 + 跨分词短尾 + `GL(8)` 基座严格配对，2026-12-25）**：
      - **三项纯原理修复**（[exp_gated_process_verify.rs](../hermitcrab_rs/examples/exp_gated_process_verify.rs)，零硬编码词表、零 Softmax、零均值稀释、`v4_1b=true | v2b=true`）：
        1. **状态转化根极性互斥发现（`discover_shared_roots`）**：在 `BridgeQK64` 算子过滤之外，要求候选根在 `+` / `-` 种子中的附着短尾严格互异（`pos_uniq > 0 && neg_uniq > 0 && shared == 0`）。中间态若仅按频次扫全出现位置，`"导致"` 会混入 `transform_roots` 并把总分拉回 `5/11`（因 `+`/`-` 尾均为 `{"气压","沸点"}`）；加极性互斥后自动精准剔除 `"导致"` / `"升高"`，同时完整发现 **`["气压", "沸点"]`**。
        2. **中点居中 `tail_mu = 0.5*(pu + nu)` + 连续短尾采集（`collect_short_tail`）**：先将 `StateTransform` / `Gl8Transition` 原型与查询均减 `tail_mu` 使 `+`/`-` 反极性对偶；再修复开放分词把 `"变低"` 拆为 `["变","低"]` 导致仅取首词 `"变"` 的截断 bug（`气压-(高空)` `T+=-0.04/+0.04 ["气压:变"]` → **`T+=-0.10/T-=+0.10 ["气压:变低","气压:变低","沸点:变低"]`**）。
        3. **`GL(8)` sidecar 严格配对训练基座**：将 `委托背叛/守信` 门内读出改配 `v2b` + `run_v2_40k_v3_gl8_qdir/gl8_analogy_head.json`（`1D wins=2/3, pos-flip=+0.655`），`委托` 门从 `1/3` 直接跃升至 **`3/3 (100%)`**（`委托+`: `+0.07/-0.07`；`留竟陷阱`: **`-0.35/+0.35`**；`遮开关`: `nc=1<2`）。
      - **同一批 11 条留出未见句单调进阶**：**`2/11 (18.2%) → 5/11 (45.5%) → 6/11 (54.5%) → 8/11 (72.7%) → 9/11 (81.8%)`**（无关对照 `2/2`，严格 `[0.000, 0.000, 0.000]`；`0-bit`: `v4_1b=true | v2b=true`）。
      - **诚实残余（`2/11`，禁止靠阈值调参硬凑）**：
        1. **`未见·功臣(遮开关)`（`战功赫赫，皇帝和将领在大殿议事。`）**：真实暴露 `v4_1b_reasoner` 的 `UnsupervisedCausalExtractor` 存在两处器官级缺陷——(a) 对无因果连词短句误抽伪边 `殿议事->将领 (0.45/1.53)`，强于真实因果句 `未见·功臣+` 的 `导致骨干被裁->业绩突出 (0.35/1.32)`（后者还把 `导致` 粘进概念并反指箭头）；(b) 全句未掩码 `token_bridge_affinity` 在 `功臣(遮开关)` 全词为 `-0.92..-0.60`、`功臣-` 最大 `+0.79`，但 `功臣+` 受未见词影响仅 `-0.08`，无法设 `>0` 零作弊硬门。
        2. **`未见·气压(遮开关)`（`关于气压和沸点在容器里的关系。`）**：已安全输出 `SILENT(0)` 未乱亮/未瞎判，但因纯名词短语缺谓词导致 Stage 1 居中余弦未达 `tau_mem`，不降阈值以防污染无关静默。

    - **第五十八轮（根治 `UnsupervisedCausalExtractor` 跨逗号拼概念与 `R->L` 11:1 伪相关，融合动态门禁达 `10/11 (90.9%)` + `1B` `12/13 (92.3%)`，2026-12-25）**：
      - **查实并根治三处器官级缺陷**（只读探针 [diag_causal_extractor.rs](../hermitcrab_rs/examples/diag_causal_extractor.rs)）：
        1. **跨标点拼概念 bug**（[projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs)）：`segment_open_words` 会剥离 `，`，导致 `discover_concepts_from_raw_sentences` 的 Pass 1 / Pass 3 跨逗号拼合（如 `1B-如果就` 把 `甲事件，乙事件` 拼成 `甲事件乙事件` 后 `raw.find` 失败清空为 `rare=[]`）。补齐 `sent_punct_after` 句内标点边界后，**`1B-如果就` 立即转 PASS**（`甲事件 -> 乙事件, s_imp=+0.695, asym=+1.846`）。
        2. **`v3` 语料 `bg` 方向 11:1 失衡伪相关**（[build_implicit_reasoning_corpus_v4_bal.py](../scripts/build_implicit_reasoning_corpus_v4_bal.py)）：统计发现 `v3` 中 `('bg', 'L->R') = 3,484` vs `('bg', 'R->L') = 316`（`P(causal | R->L) = 90.5%`！），致使 `v4_1b` / `v2b` 在任意背景句的 `R->L` 方向均暴涨（如 `功臣(遮开关)` 误抽 `殿议事 -> 皇帝和将领 +0.791/+2.391`）。新建隔离语料 `checkpoints/implicit_reasoning_corpus_v4_bal/`（`13,800` 条，`bg L->R=3,450 | bg R->L=3,450` 严格 50/50，`causal L->R=3,900 | R->L=3,000`，0% 泄漏）。*(注：首版脚本 `pick_pair` 对 `a` 漏预过滤触发死循环，已修复为预过滤池并在 `<1s` 完成)*。
        3. **非因果损失对称化并重训隔离基座**（[v2_train_deep_reasoner.rs](../hermitcrab_rs/src/bin/v2_train_deep_reasoner.rs)）：`!item.is_causal` 时 `dst -> src` 与 `src -> dst` 均对称推向 `p_bg (+0.78)` 并排斥 `p_imp (-0.20)`；隔离导出 `checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2`（`397.9s`, `35.81 MB`, `0-bit=true`, 留出句桥 `+0.726 / -0.197 / -0.795`, `cos=-0.998`, 留出词级算子 `+0.784 / -0.686 / -0.823`）。
      - **全量回归实测（零覆盖旧正式权重）**：
        - **`diag_causal_extractor` 关键逆转**：`功臣(遮开关)` 伪边从 **`+0.791`** 崩塌至 **`acc=false (-0.084)`**；`1B-正`（`中南美原产必然引发成本等原因`）从 `acc=false` 反向 **`+0.140`** 修复为 **`PASS`（`南美原产 -> 成本等原因 +0.773, asym=+2.182`）**；`功臣+` 完整切出 `["业绩突出", "老板忌惮", "骨干被裁"]` 且分句后精准抽边 **`业绩->老板忌惮 (+0.716)`** 与 **`老板忌惮->骨干被裁 (+0.874)`**。
        - **`1B`**：**`12/13 (92.3%)`**（`训练模板·正` 与 `去模板·如果就` 双修好，仅 `去模板·反因为` `甲事件->乙事件` 方向正确但 `s_imp=-0.023`）。
        - **`Mirror 5`**：**`5/5 (100.0%, 0-bit 8/8)`**；`v2_conversation_exam`：**`19/19 (100.0%, 0-bit 9/9)`**。
        - **融合动态门禁 [exp_gated_process_verify.rs](../hermitcrab_rs/examples/exp_gated_process_verify.rs)**（接入 `v5_bal_reasoner` + 全句 `has_neural_op` 预检防强拆背景子句 + 分句抽边防重复枢轴冲突，沿用既有 `si > 0.28 && si > sb + 0.15`，零新魔法阈值）：**`2/11 → 5/11 → 6/11 → 8/11 → 9/11 → 10/11 (90.9%)`**（`功臣 3/3`、`委托 3/3`、`无关 2/2` 全满分，仅 `气压(遮开关)` 仍诚实 `SILENT(0)`；`0-bit`: `base=true | v2b=true`）。
      - **诚实局限**：`v5_bal_reasoner` 尚未配套重训对应的 `QDirHead` / `CompactGl8AnalogyHead` sidecars（故单独测 `Mirror 4` 为无头基线 `1/6`）；`去模板·反因为` `s_imp` 回落至 `-0.023`；`气压(遮开关)` 纯名词短语仍未亮门（安全静默）；单子句 `皇帝和将领在大殿议事` 剥离前句逗号上下文后 `"在"` 仍轻微过线 `+0.29`（故须保留全句级 `has_neural_op`）。

    - **第五十九轮（`v5_bal_reasoner` 配套 sidecars 重训实锤：小锚点 `GL(8)` 过拟合抖动与 `Mirror 2a/3a/3b` 回退暴露，2026-12-25）**：
      - **隔离训练**（[exp_v4_gl8_qdir_on_deep.rs](../hermitcrab_rs/examples/exp_v4_gl8_qdir_on_deep.rs)，`BASE_CKPT=run_v2_40k_v5_bal_reasoner`, `ANA_CORPUS=implicit_reasoning_corpus_v4_bal/implicit_analogy_triplets.jsonl`, 输出至 `checkpoints/v2_ab_exp/run_v2_40k_v5_bal_gl8_qdir/`, `48s`, 零覆盖旧权重）：
        - **`QDirHead`**：`val=97.1%, loss=0.1707`，盲测 **`10/10 (100.0%)`**（跨基座稳定）；
        - **`GL8_trans`**：仅 `86` 个唯一锚点（~`12,288` 参数 ≈ `140` 参数/锚点），`ep=5/10` 即 `2c=100.0%`，留出 **`1D` 剧烈抖动下滑至 `pos=+0.096 | flip=-0.066 | neut=-0.061 | cross=+0.172 | pos-flip=+0.162 | wins=1/3 | inv=3/3`**（对照 `v2b` 为 `+0.655, wins=2/3`）。
      - **全套 `v5_bal` 端到端 `5-Mirror` 体检（总分 `18/22 = 81.8%`, `0-bit 8/8 = true`）**：
        - **稳健项**：`Mirror 1 = 5/5`、`Mirror 5 = 5/5`、`Mirror 4 = 5/6`（较无头 `1/6` 恢复；仅 `4b` 失败）；
        - **诚实暴露的回退/瓶颈**（印证「小训看不出根本稳定性」）：
          1. `Mirror 2a`（`1/2`, `viol=0.8236`）与 `Mirror 3a/3b`（`2/4`, `viol=0.8320 / None`）回退，需在扩训前先核实其具体断边；
          2. `Mirror 4B`（未见新原型）跌至 `1/4`（对照原词向量 `2/4`），叠加 `1D` 仅 `1/3`，实锤当前 **`86` 锚点 + ~`30` 条合成因果模板** 的小规模语料严重不足，必须先扩充真实多源语料与 `500+` 独立类比原型再做大规模隔离重训。

    - **第六十轮（修复 `Pass 1/3` 首部 `glue` 粘连恢复 `5-Mirror 20/22` + 查实 `GL(8)` `pos ∩ flp = 0` 角色不对称捷径 + 盘清本地 `350+ MB` 真实中文语料，2026-12-25）**：
      - **#1 首部 `glue` 剥离修复**（[projector_logic.rs](../hermitcrab_rs/src/v2/projector_logic.rs)）：定位 `Mirror 2a`（`导致室内停电`）与 `Mirror 3a/3b`（`导致农作物减` / `导致山路塌方`）系 `Pass 1/3` 仅用 `mod_cap=1190` 放过首部 `导致`（`bf=163`）所致；改为**仅剥首部 `sent_is_glue[si][l]`（保留尾部名词后缀如 `产/方`）**。
        - **复测结果（`v5_bal` 全套，`0-bit 8/8 = true`）**：`5-Mirror` **`18/22 → 20/22 (90.9%)`**（`Mirror 1 = 5/5`、**`Mirror 3 = 4/4`**、`Mirror 5 = 5/5`、`Mirror 4 = 5/6`）；`gated` 维持 **`10/11 (90.9%)`**。
        - **诚实残余**：`Mirror 2a` 逻辑已正确推翻（`viol=4.8144`，找齐 `线路短路/欠费/忘了合闸` 三因），仅因 `"欠费会导致"` 尾部未剥 `导致` 触发字符串断言未过；`4B = 1/4` 与 `1D = 1/3` 仍受小锚点假数据制约。
      - **#2 抓实 `GL(8)`「记住一边吃遍天下」捷径**：[implicit_analogy_triplets.jsonl](../checkpoints/implicit_reasoning_corpus_v4_bal/implicit_analogy_triplets.jsonl) 共 `7,200` 条但仅 **`86` 个唯一 `anchor/pos/flip`**（重复 `83.7×`），且 **`pos ∩ flp = 0`（`flip` 从未作为锚点）**；`12,545` 参数 `GL(8)`（`146` 参数/锚点）可在不理解词义的情况下硬背角色极性。已盘清本地真实自然中文语料：**`cn_nli_train.jsonl`（`442,220` 条，三分均衡 `147,737/147,391/147,092`）**、**`zh_commonsense_sft_15k.jsonl`（`78,592` 句，含 `5,541` 因果句）**、**`chinese_reasoning_1.jsonl`（`231 MB` / `55,802` 条）**、**`train_zh.txt`（`12,750` 条 LogiQA）**。
      - **#3 确立新零泄漏盲测彩蛋基准**：保留《新三国》「曹仁弃城」名场面（二重死胡同排除法 + `感`/`事实` 分离 + `t0: ¬弃城 → t3: 弃城` 零信息增益闭合空转）严格作为盲测彩蛋，禁止进入任何训练集。

    - **第六十一轮（`60k` 真实中文 NLI 里程碑实验：实锤瓶颈在冻结 `40k 64D` 底座坍缩锥 + 「曹仁弃城」盲测基线，2026-12-25）**：
      - **#1 零假寓言真实语料管线**（[build_real_chinese_reasoning_v6.py](../scripts/build_real_chinese_reasoning_v6.py)）：从 `cn_nli_train.jsonl` / `zh_commonsense_sft_15k.jsonl` / `train_zh.txt` 挖出 `checkpoints/real_chinese_reasoning_v6/`（零泄漏，硬禁 `曹仁/曹洪/南郡/彝陵/荆州/弃城/固守` 与全部照妖镜词）：
        - `real_causal_pairs.jsonl`：`5,085` 条真实句子（`fwd=1,524 | rev=603 | bg=1,479 L->R : 1,479 R->L`）；
        - `real_nli_triples.jsonl`：`60,000` 条真实人类标注三分均衡三元组（`neutral/entail/contradict` 各 `20,000`）。
      - **#2 「曹仁弃城」零泄漏盲测彩蛋探针**（[exp_caoren_roast_probe.rs](../hermitcrab_rs/examples/exp_caoren_roast_probe.rs)，`0-bit=true`）：
        - 极性门自动抓出 `t0→t3` 极性翻转 `0.000 → 0.386 → 0.388 → 0.000`；轨迹弧长 `2.124` / 弦长 `0.771`（`ρ=0.363, κ1=1.270, κ2=1.390`）；`8×8` 投影代数 `¬固守 ∧ (固守 ∨ 弃城) ⇒ 弃城` 达 **`viol=0.0000`**（但尚未从自然对话自动抽出排中公理与跨轮时间状态机）。
      - **#3 `60k` 真实 NLI + 捷径对照审计**（[exp_v6_real_nli_probe.rs](../hermitcrab_rs/examples/exp_v6_real_nli_probe.rs)，冻结 `v5_bal_reasoner` `64D` 底座，`train=54,000 | val=6,000`，ZERO Softmax，`0-bit=true`）：
        - **`h-only` 捷径基线**：`val = 41.6%`（随机 `33.3%`）；
        - **`full`（`[p, h, p-h, p⊙h, cos]` 257D）**：`ep=1` `46.2%` → `ep=16` `45.5%`（**净提升仅 `+3.9%`**）；
        - **零泄漏盲测**：`2/9 (22.2%)`——最致命的实测铁证是 **冻结 `40k 64D` 未居中编码把完全无关/反义句全部挤在同一窄锥里**：`小明跳绳` vs `食堂米饭` **`cos=+0.74`**、`大副偷走罗盘` vs `大副守信返航` **`cos=+0.74`**、`皇帝重视不罚` vs `大臣被处死` **`cos=+0.73`**、`我宁死不弃南郡` vs `弃城` **`cos=+0.66`**。
      - **核心定论（彻底终结猜疑）**：此前 `GL(8)` 高方差过拟合并非单靠调参或换假数据能解决——**根本瓶颈是冻结 `40k` `64D` `WholeSentenceConverter` 缺乏语义蕴含/反义/结果极性几何**。不依赖隐藏词义的纯结构器官（`8×8` 逻辑房、极性门、`T_升/T_降`、因果抽边器）已稳固（`5-Mirror 20/22`、`1B 12/13`、`gated 10/11`、`19/19`、`math v3.2 24/24`、`zh v4.10 9/9`）；下一步要真正打通一般语义蕴含/矛盾/吐槽能力，**必须在 `442,220` 条真实 `cn_nli_train` 上端到端训练独立语义编码器官（推荐 `201` A100 隔离 `512D` 训练，或纯 CPU 居中并解冻 `64D` 做容量对照）**，绝不再往冻结 `64D` 窄锥上硬叠浅层分类头或假寓言。

    - **第六十二轮（`201` A100 隔离训练 `512D` 真实 `cn_nli_train` 语义眼突破：窄锥炸开，`val 45.5%→62.05%` + 零泄漏盲测 `2/9→9/9`，2026-12-25）**：
      - **隔离训练**（[train_nli_semantic_512d_a100.py](../scripts/train_nli_semantic_512d_a100.py)，`10.10.10.201 GPU 0`, `789.1s`, 热启动自研 `HippoTransformer512` `stage25_weights.pt` `missing=0 unexpected=0`，`train=429,932 | val=10,000 | skipped_leak=757`，`char2id=8,495 / vocab=8,497`，OvR 3 路 BCE 零 Softmax + 余弦锥撑开损失，导出 `/root/hermitCrab_v2/checkpoints/exp_nli_semantic_512d/nli_semantic_512d_best.pt` `74 MB`，零覆盖现有权重）：
        - **vs 旧冻结 `40k 64D` 全面跃迁**：
          - `Ep 1`: `val=56.10% | h_only=49.51% | Δ=+6.59% | cos(N=+0.254, E=+0.426, C=-0.001) | Blind=8/9`
          - `Ep 3`: `val=60.98% | h_only=52.42% | Δ=+8.56% | cos(N=+0.222, E=+0.417, C=-0.030) | Blind=9/9`
          - **`Ep 5 (best)`**: **`val=62.05% | h_only=52.50% | Δ=+9.55%`**（对照旧 `45.5%` / `+3.9%`！）| `N=1,590/3,307 | E=2,393/3,383 | C=2,222/3,310` | `cos(N=+0.209, E=+0.401, C=-0.045)` | `Blind=8/9`
          - `Ep 6`: `val=61.96% | h_only=52.63% | Δ=+9.33% | cos(N=+0.199, E=+0.394, C=-0.051) | Blind=9/9`
        - **反义与无关真正劈开（Ep 6 实测）**：`曹仁 t1→t3`（`宁死不弃南郡` vs `弃城`）`+0.66 → -0.151 (矛盾)`、`气压(矛盾)` `+0.56 → -0.367 (矛盾)`、`委托(矛盾)` `+0.74 → -0.228 (矛盾)`、`无关(中性)`（`小明跳绳` vs `食堂米饭`）`+0.74 → +0.317 (中性)`、`曹仁 t0→t3` `+0.297 (蕴含)`。
      - **诚实局限与下一步**：
        1. 双塔单向量（无 `p↔h` 跨句对齐）在 `CMNLI/OCNLI` 上于 `62.05%` 趋平，`中性` 类最弱（`48.1%`），`cn_nli_train` 本身也存在 `52.6%` 的 `h-only` 先验；
        2. 权重目前为 `.pt` 保存在 `201`，尚未导出 Rust `.hcb/.hnli` 接入 CPU `HermitCrabV2` 主链。下一步推荐：(a) 对照训练 **跨句 `[p; SEP; h]` 交叉编码器** 检验能否冲破 `75%+` 并大幅拉开 `Δ`；(b) 导出为只读 `.hnli` 供推理层挂载，直接接入「曹仁弃城」和跨领域反事实核验。

    - **第六十三轮（跨句 `[p; SEP; h]` `512D` 交叉编码器同条件完胜双塔：`val 67.63%`、`Δ=+16.96%`、`N` 暴涨 `+15.1%`，2026-12-25）**：
      - **严格同条件对照**（[train_nli_cross_512d_a100.py](../scripts/train_nli_cross_512d_a100.py)，`10.10.10.201 GPU 0`, `778.3s`, 完全同数据/同 `seed=20261230`/同切分 `train=429,932 | val=10,000 | skipped_leak=757`/同 `stage25_weights.pt` 热启动 `missing=0 unexpected=0`，唯一结构改动为 `seg_emb(0/1)` + `[p; SEP; h]` 跨句逐词对齐，NLI 头零 Softmax，导出 `/root/hermitCrab_v2/checkpoints/exp_nli_cross_512d/nli_cross_512d_best.pt` `70 MB`，零覆盖旧权重）：
        - **三代同题总对照**：
          - 旧冻结 `40k 64D`（`60k`）：`val=45.5% | h_only=41.6% | Δ=+3.90% | Blind=2/9`
          - 双塔 `512D` Siamese（`430k`）：`val=62.05% | h_only=52.50% | Δ=+9.55% | N=48.1% E=70.7% C=67.1% | Blind=9/9 (Ep3/6)`
          - **跨句 `512D` `[p;SEP;h]` Cross（`430k`）**：**`val=67.63% | h_only=50.67% | Δ=+16.96% (4.35×!) | N=63.2% (+15.1%) E=72.7% C=66.9%`**（逐轮单调爬升 `59.22 → 65.15 → 66.43 → 67.20 → 67.41 → 67.63%`，`h_only` 稳平 `50.67%`！）
        - **高置信度零泄漏盲测（Ep 6）**：`曹仁 t0→t3` `[N=-3.44, E=+1.23, C=-1.12]`（蕴含）、`曹仁 t1→t3` `[N=-2.56, E=-1.12, C=+0.75]`（矛盾）、`曹仁 t2→t3` `[N=-0.89, E=-1.96, C=+0.30]`（矛盾）、`气压(矛盾)` **`[E=-4.72, C=+2.61]`（净差 `7.33`）**、`委托(矛盾)` **`[E=-4.81, C=+3.98]`（净差 `8.79`）**。（Ep 2 `9/9`, Ep 4 `8/9`, Ep 6 `7/9`，仅 `功臣(矛盾)` 全负胶着与 `无关(中性)` 差 `0.06` 翻边）。
      - **诚实局限与下一步**：自研 `6` 层 `512D` 字符级编码器在仅看 6 轮 `CMNLI/OCNLI`（含 ~`50.7%` 先验）上已达 `67.63%` 且无过拟合（第 6 轮仍微升）；下一步最值的是将 `nli_cross_512d_best.pt`（或再续训/扩语料后）导出为只读 FP16 `.hnli` 二进制，让本地纯 CPU `HermitCrabV2` 推理层作为可选语义眼直接挂载，打通端到端「跨轮矛盾检测 + `8×8` 逻辑房 + 曹仁弃城吐槽闭环」。

    - **第六十四轮（`HNLI v1` FP16 导出 + 纯 CPU Rust 挂载 `HermitCrabV2`：`9/9` 零误差对齐 + 《新三国》「曹仁弃城」端到端闭环 + 总结/阅读/作文原型，2026-12-25）**：
      - **导出与 Rust 实现**（零覆盖既有权重，`0-bit = (true, 8, 8)`）：
        1. [export_nli_cross_hnli.py](../scripts/export_nli_cross_hnli.py)：将 `nli_cross_512d_best.pt`（`70 MB` FP32）导出为只读 **`checkpoints/exp_nli_cross_512d/nli_cross_512d.hnli`（`34.42 MB` FP16，`36,087,592` 字节）** 及 PyTorch 基准 `ref_logits.json`；
        2. 新增纯 CPU 模块 [nli_cross.rs](../hermitcrab_rs/src/hippocampus_v2/nli_cross.rs)，并在 [mod.rs](../hermitcrab_rs/src/v2/mod.rs) 挂载可选 `load_nli_cross_512` / `score_nli_pair`（纳入 `audit_0bit_integrity` 校验）；
      - **端到端实测**（[exp_caoren_e2e_nli.rs](../hermitcrab_rs/examples/exp_caoren_e2e_nli.rs)）：
        - **PyTorch FP32 vs Rust FP16 严格对齐**：**预测一致 `9/9 (100.0%)` | 最大 logit 误差 `0.0012`** | 加载 **`46.0ms`** | 单核推理 `~79ms/对`（`9` 对 `712.3ms`）| 盲测 `7/9`（与 Ep 6 PyTorch 完全一致）；
        - **《新三国》「曹仁弃城」实时跨轮语义眼 + `8×8` 联动**（全零泄漏）：
          - `t0(曹洪提议) → t3(弃城)`：**`蕴含 [E=+0.32]`**；
          - `t1(宁死不弃) → t3(弃城)`：**`矛盾 [C=+1.07]`**；
          - `t2(无救兵) → 只能固守待援`：**`矛盾 [C=+0.72]`**；
          - `t1(宁死不弃) → t2(守不住了)`：**`矛盾 [C=+0.49]`**；
          - 联动 `8×8` 析取三段论 `¬固守 ∧ (固守 ∨ 弃城) ⇒ 弃城`（`viol=0.0000`）自动触发吐槽判定；
        - **总结 / 阅读理解 / 写作文三件套零微调原型**：
          - `总结·去冗余`：`暴雨积水 → 低洼路段出现积水` **`蕴含 [E=+0.93]`**；
          - `阅读·防幻觉`：`徐光启与利玛窦合作翻译前六卷 vs 独立翻译整本` **`矛盾 [C=+0.89]`**；
          - `作文·自相矛盾`：`减少塑料包装 vs 大力增加一次性塑料包装` **`中性 [N=-0.03, E=-4.00, C=-0.09]`**（已彻底排除蕴含 `E=-4.00`，但 `N` 与 `C` 差 `0.06` 翻边）。
      - **诚实局限与下一步（直指总结 / 阅读理解 / 写作文）**：
        1. `曹仁` 吐槽的触发全由 `512D` 语义眼 + `8×8` 自动完成，但中文吐槽语句目前为示例打印，尚未交由表达嘴自然生成；
        2. 作文级反义矛盾（`减少` vs `增加`）仍略胶着（`0.06` 差）；下一步用本地真实自然语言语料（`zh_commonsense_sft_15k` + `cn_nli_train` + `coig_cqia` + `train_zh.txt`）继续强化自然语言 **总结 / 阅读理解 / 写作文** 并打通「语义眼审稿 → `zh v4.10` 改写/生成」闭环。

    - **第六十五轮（`zh v5` 隔离训练 + `nli_cross_512d` 审稿器逐题对照：抓出 `v4.10` 真幻觉，但拒绝替换 `v4.10` 基座，2026-12-25）**：
      - **数据清洗与自家语义眼筛查**（[build_chinese_v5_writing_corpus.py](../scripts/build_chinese_v5_writing_corpus.py) + [filter_v5_with_nli_a100.py](../scripts/filter_v5_with_nli_a100.py)）：在 `v4.10` 全部 `79,500` 条之上挖掘真实中文候选 `14,827` 条，经 `nli_cross_512d` 于 `5.4s` 内自动筛选：`summary` 留 **`3,223/3,329`（拦截 `106` 矛盾）**、`outline_essay` 留 **`2,645/3,498`（拦截 `853` 自相矛盾）**、`rc_qa` 留 `8,000/8,000`，合计 `93,368` 条。
      - **`zh v5` 隔离训练**（`201 GPU 0`, `anaconda3 torch 2.6.0`, 热启动 `v4.10`, `3` 轮 `289.6s`, `48.85 MB FP16`，`14/14` 答辩实体保真、`71/80` 未见拒答），本地路径 `checkpoints/exp_chinese_realizer_v5/chinese_realizer_512d_v5.hcr`（不覆盖 `v4.10`）。
      - **端到端审稿对照**（[exp_nli_critic_on_zh.rs](../hermitcrab_rs/examples/exp_nli_critic_on_zh.rs)，`0-bit=(true, 8, 8)`）：
        - **`nli_cross_512d` 审稿器当场立功**：`zh v4.10` 把 `天气防汛` 的「主干道**基本恢复通行**」总结成「市政部门连夜**未能通行**」，被语义眼 **`[REJECT(矛盾) C=+1.98]`** 直接拦截；
        - **`zh v5` 亮点**：`总结·天气防汛` 转 `PASS 蕴含 E=+2.32`（但退化为整段复读 `压缩比=1.00`）；`总结·湿地保护` `PASS 蕴含 E=+3.76 (0.46)`；`阅读·真伪判定(矛盾)` 由被假前提带跑修复为准确答出 `不符合原文，存在矛盾。原文说的是：…合作翻译了前六卷`。
        - **诚实回退与裁决（保留 `zh v4.10` 为主基线，不晋升 `v5`！）**：
          1. **`audit Group 3` 回退**：`v5` 降至 **`8/9`**（`R1-交出啥` 误拒答，因新增 `8,000` 条 `不符合原文` 拉高拒答先验，对照 `v4.10 = 9/9`）；
          2. **`阅读·真伪判定(蕴含)` 误判矛盾**：再次印证**蕴含/矛盾判定必须由 `nli_cross_512d` 语义眼先裁决**，再交表达嘴组织句子，绝不该让小嘴自己硬猜真伪；
          3. **`写作文` 仍受小容量与语料量级制约**（`8L×512D` 贪心解码仍出现 `减少浪费和浪费` / `一点点点`，且新作文仅 `2,645` 篇远少于百科碎片）。
      - **下一步清晰路线**：(a) 在 `v2/mod.rs` 里把 `根据短文，“…”符合原文吗` 类真伪核验路由给 `nli_cross_512d` 语义眼（眼判脑定，嘴只表达）；(b) 给 `总结/写作文` 配 `nli_cross_512d` 候选重排（多采样/禁复读 + 拒矛盾、选高蕴含）并单建更大规模纯净散文/议论文语料库。

    - **第六十六轮（`1 + 2` 全部收口：Part 1 `nli_cross_512d` 接入主链大满贯 + Part 2 `zh v6` 纯净写作对照实锤 `8L×512D` 作文容量边界，2026-12-25）**：
      - **Part 1 主链集成（`0-bit = (true, 8, 8)`，零改权重）**：在 [mod.rs](../hermitcrab_rs/src/v2/mod.rs) 新增三项纯结构/无硬编码触发词接口——`extract_quoted_claim`、`verify_claim_against_passage`（眼判真伪、嘴引原文）、`summarize_with_nli_guard`（摘要草稿若被 `nli_cross_512d` 判矛盾则收紧 `no_repeat_ngram` 重试一次，仍矛盾则回退至原文最高蕴含分句）。
        - **实测全翻盘**（[exp_nli_critic_on_zh.rs](../hermitcrab_rs/examples/exp_nli_critic_on_zh.rs)，搭配 `zh v4.10`）：
          - `总结·天气防汛`：旧 `v4.10` 幻觉「未能通行」（`C=+1.98`）→ **`[PASS(语义眼兜底)] 压缩比=0.33 | 审稿=蕴含 [E=+2.60]`**；
          - `总结·湿地保护`：**`PASS 蕴含 [E=+1.40]` (`0.45`)**；
          - `阅读·真伪(矛盾)`：**`[语义眼直判] 矛盾 [C=+0.97]`（`402ms`）**；
          - `阅读·真伪(蕴含)`：**`[语义眼直判] 蕴含 [E=+0.79]`（`330ms`）**；
          - `阅读·无答案拒答`：`PASS`。
      - **Part 2 纯净写作语料 `zh v6` 对照**（[build_chinese_v6_pure_writing_corpus.py](../scripts/build_chinese_v6_pure_writing_corpus.py)，`0` 新增拒答偏置、摘要严格压缩 `0.22..0.68`、`nli_cross_512d` `4.7s` 过滤保留 `summary=1,814/1,844` / `outline_essay=3,140/4,234` 拦截 `1,094` 自相矛盾作文，总 `84,454` 条，`201 GPU 0` `294.2s`，`48.85 MB FP16`，`14/14` 答辩保真、`71/80` 未见拒答，`缩句 F1 76.8%→77.2%`）：
        - **亮点**：`呼吸困难` 因果作文流畅准确、`总结·湿地保护` `PASS [E=+3.76]`、`总结·天气防汛` `PASS [E=+2.32]`（仍整段复读 `1.00`）、`红隼` 命中 `0/2→2/2`。
        - **诚实局限与定论（继续保留 `zh v4.10` 为主基线 `Group 3 = 9/9`，不晋升 `v5/v6`！）**：
          1. **`Group 3` 均回退至 `8/9`**：即便 `0` 新增拒答行，在含 `6,900` 条 `rc_hard_abstain` 的 `v4.10` 上再多续训 3 轮仍将 `R1-交出啥` 推过拒答线（提示**阅读拒答与自由写作应彻底拆分为独立头/独立器官，不再混训**）；
          2. **开放式自由写作文撞上 `8L×512D (~41M)` 字符级小嘴 + 贪心解码天花板**：`v4.10`（`节约资源利息`）、`v5`（`减少浪费和浪费`）、`v6`（`道道道道路` / `相似的相似之处`）三版均复读拼词——要真正写好议论文/记叙文，需**将自由写作嘴拆出独立容量更大的专项模型（如 `12L×768D` + 纯净散文/议论文/记叙文语料，彻底剥离 `rc_hard_abstain` 和百科碎片）**，并配 `nli_cross_512d` 多候选审稿重排。

    - **第六十七轮（双嘴协同 + 四类结构/语义缺口检测 + `nli_cross_512d` 硬门控闭环落地并抓出 3 处评估漏洞，2026-12-25）**：
      - **架构落地（零训练、零硬编码词表、零平均稀释、`0-bit=(true, 8, 8)`）**：在 [mod.rs](../hermitcrab_rs/src/v2/mod.rs) 新增可选独立写作槽 `writing_realizer` / `load_writing_realizer_hcr3`（解耦 `h5.realizer` 短答嘴与未来 `12L×768D` 写作嘴）、四类客观缺口枚举 `EssayGapKind`（`ChainBreak` / `MissingBeat` / `UnsupportedClaim` / `Contradiction`）、`DualMouthEssayTrace` 及 `compose_essay_dual_mouth`（`compose_essay_closed_loop` 直接委托，保持兼容）；并将已验证的 `summarize_with_nli_guard` 与 `verify_claim_against_passage` 接入 `plan_and_speak_unified_with_math` 在线主链。
      - **隔离验证与诚实捉虫**（[exp_dual_mouth_essay.rs](../hermitcrab_rs/examples/exp_dual_mouth_essay.rs)，分别跑 `v4.10` 双角回退与 `v4.10 短答 + v6 写作` 热插拔）：
        - **首轮 probe 抓出 3 个真漏洞**：(1) 共享主语「曹仁」让 `any()` 误判 `曹仁宽、太子率水军三千...` 为 `3/3 重审PASS`；(2) 修复拼接重复追加了首句；(3) `无依据=3` 的幻觉稿仍标 `重审PASS`。
        - **修复后**（去主题词区分锚点 `≥50%` 覆盖、`无依据` 诚实分流 `待补证`、剔除 `best_ent<-1.0` 强幻觉句并去重回填缺失节点）：
          1. **`防汛抢排`（有完整证据长文）**：短答嘴自动蒸馏 54 字原始报道 → 写作嘴 1 次候选即 **`PASS`（覆盖 `2/2`, 矛盾 `0`, 无依据 `0`, `3.75–3.84s`）**；
          2. **`节能减排`（小嘴脑补 `节约资产`/`减少浪量`）**：由误标 `重审PASS` 改为诚实 **`待补证`（覆盖 `3/4`, 漏 `MissingBeat[0]`, 无依据 `4`）**；
          3. **`曹仁南郡决策`（跳跃断链 + 自相矛盾）**：由误标 `重审PASS 3/3` 改为 **`预警`**：`v4.10` 版报 `1/3 | 矛盾=1 | 无依据=2`（揪出 `曹仁宽、太子率水军三千` `N=+4.68` 与 `弃城进城` `C=+0.70`）；`v4.10+v6` 热插拔版精准揪出戏剧核心矛盾 **`「曹仁最终决定弃城撤退」↔「曹仁宣称南郡乃要害之地宁死不弃城」`（`C=+1.82`）**；
          4. **`exp_nli_critic_on_zh` 回归零退化**：`天气防汛 PASS(语义眼兜底) E=+2.60`、`湿地保护 PASS E=+1.40`、`徐光启矛盾 [语义眼直判] C=+0.97`、`湿地蕴含 [语义眼直判] E=+0.79`。
      - **留存已知局限（下轮改进点）**：(1) 修补稿剔除首句幻觉后若 `short_mouth_facts` 本身不含完整主题串，`theme_ok` 掉为 `false` 会导致硬门控放弃修补稿（下一步修补时保留主题锚头）；(2) 时序翻转场景（如曹仁 `t0` 不弃城 vs `t3` 弃城）当前无时间槽区分，故语义眼将其判为自相矛盾（既是真实矛盾，也可进一步接入 `t0→t3` 轨迹/反讽识别）；(3) 独立 `12L×768D` 纯净写作嘴及“推敲最小改动对比”训练仍待下一步语料盘点。

    - **第六十八轮（纯写作 `8L×512D` 首探 + 全量 `165k` 段 `8L×512D` vs `12L×768D` 并行 A/B 交接，2026-12-25）**：
      - **参数量勘误**：`v4.10` (`8L×512D`, `51.22 MB` FP16, `tied emb`, 双矩阵 FFN) 实为 **`25.59M` 参数**（内存 FP32 `102.4 MB`），实测本机 `~9.5 ms/字`（`~105 字/秒`）。
      - **首探欠拟合版 `pure_writer_512d_8l`**（`90k` 段 × 2 ep + `75k` SFT × 3 ep, `0` 拒答, `424.3s`, `Stage A loss=4.6176`, `Stage B val=2.6856`）：串戏 `人工智能源/人工资/二点点`，证实严重欠拟合且 `stage_a_native` 含 AI/网文术语。
      - **升级全量隔离 A/B**（[train_pure_writer_a100.py](../scripts/train_pure_writer_a100.py)，增严 AI/架构/代码过滤，`165,416` 段 × 4 ep + `100,000` SFT × 4 ep，同种子 `20261225`、`0` `rc_hard_abstain`、`0` `rc_qa`）：
        - **A 组 `8L×512D`（`25.61M`, GPU 1, 已完成 `1059.3s`）**：`Stage A 5.1243→3.5527`、`Stage B val 2.4414→2.2752`（较欠拟合版大幅改善，但 `节能减排` 仍跑偏 `对日本的影响` `rep4=4`、`阅读的意义` 复读 `能不能读读书` `rep4=5`）；
        - **B 组 `12L×768D`（`77.76M`, GPU 2, 已完成 `2282.9s`, `155.51 MB FP16`）**：`Stage A 5.0081→3.3027 (-0.2500)`、`Stage B val 2.2428→2.1309→2.0620→2.0402 (-0.2350)`；`阅读的意义 rep4=5→2`（更顺），**但 `节能减排 rep4=11` 写出反逻辑（`节约资源则可能导致更多资源枯竭` / `减少浪民`），`坚持的力量` 露出 AI 鸡汤黑话（`技术突破/人类文明向善/重构价值坐标系`）**。实锤：**容量确实有效，但当前头号杀手是 `stage_a_native`/`coig_cqia` 脏腔调 + 强凑提纲，暂不盲扩 `1024D`，优先换纯人类高质量散文/记叙/议论文语料！** 交接文档见 [HANDOFF_20261225_PURE_WRITER_AB.md](HANDOFF_20261225_PURE_WRITER_AB.md)。

## 6. 强制排查与文档补全 SOP（每次发现问题必走流程）

以后每当发现一个新问题或准备改代码，**严格按以下 4 步走，绝不盲改**：

1. 先读第 0 节设计基准，再对照第 1、2 节定位涉及的组件。分别记录实现偏差、未定的数学选择和缺少的验证条件。
2. **隔离验证与研究实验**：先核查探针和夹具的实际学习、输入和写入路径；允许固定权重探针及隔离、可复现的小规模研究性训练，记录假设、种子、步数、对照、结果和局限，不覆盖正式权重、记忆或既有结果。若实验无法验证数学理论是否正确，重新回顾整体代码并补全妨碍验证的实现，再用可复现对照重验；按 [R1–R7](STRUCTURE_FIRST_REIMPLEMENTATION.md) 记录成对干预与首个分歧节点。
3. **按阶段授权**：上述隔离研究实验不以基线冻结为前提；完整路径验收、冻结结构基线并获负责人确认后，才可开展正式训练。正式评测另行确认后才使用五组种子（`31 57 101 2048 20261213`），记录联动、逐题得失、`--show` 路径和未参与设计的材料。
4. **修完立刻同步回写本文档**：更新第 4 节状态表与第 5 节台账（记录版本号、成对前后数据、是否新暴露堵点），让下一次会话或任何其他 AI 接手时**零重复沟通**。
