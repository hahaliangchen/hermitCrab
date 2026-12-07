# HermitCrab（寄居蟹）架构设计思想与数学原理全景白皮书

> **核心定位**：一套从第一性原理出发、完全脱离传统离线全量 Transformer 范式的 **纯 CPU、零 PyTorch、动态在线学习、物理零遗忘、白盒可解释四器官 + 系统 2 认知智能引擎**。

---

## 一、第一性原理：为什么从地基上就不是 Transformer？

传统深度学习与 Transformer 的底层范式是**全局函数拟合** $y = f_\Theta(x)$：将全世界所有知识、推理与表达压缩进固定词表、固定维度的全局共享权重 $\Theta$ 中，通过海量数据多轮离线 Epoch 与全局反向传播统一逼近。这一范式天然伴随三道结构性瓶颈：

1. **排列刚性与灾难性遗忘（Permutation Rigidity & Catastrophic Forgetting）**：全局函数一旦在某处微调（如增量学入“苹果手机”），共享 Embedding 行与 FFN 权重会被梯度拉偏，导致“苹果是水果”发生物理漂移；
2. **Softmax 注意力的非负加法纠缠**：$\sum_i \alpha_i V_i$（$\alpha_i \in (0, 1)$）只能做正权重混合，无法在底层直接完成**减法去成分**与**逻辑翻转（负负得正）**，只能靠巨型 FFN 堆参数硬拟合；
3. **权重与资料混为一谈**：模型被迫用几十亿参数死记硬背海量原文，既臃肿又难以实时更新。

**HermitCrab 的根本转向**：严格区分两类数学性质截然不同的认知对象，用两套正交数学底座分别承载：

| 认知对象 | 数学本质 | HermitCrab 底层实现 | 核心性质 |
| :--- | :--- | :--- | :--- |
| **世界知识与感官度量（System 1）** | **无序模糊向量集合拓扑** | 局部动态 `3×6 → 3×9 → 3×15` 概念空间 + 独立「感」力场 + 外部 SQLite RAG | 置换不变（不怕乱序）、天然带模糊程度边界、**物理遗忘率 `0.0000%`**、动态开放词表 |
| **形式演绎与状态演进（System 2）** | **确定性有向函数与群代数** | $O(6)$ 对合逻辑算子 $N$ + 双极有向闭包矩阵 $T^*$ + 向量编译分段直线函数 $F_{\text{logic}}(x)$ | 严格非对称（`A→B ≠ B→A`）、传递闭包、逆否等价、逐步确定性验算且**全程图像化白盒** |

---

## 二、总体拓扑：四器官反转皮层 + 外部 SQLite RAG 闭环

传统 Transformer 是“**全局注意力在前、巨型 FFN 记忆在后**”；HermitCrab 将其彻底反转，并将**核心智力精华权重**与**外部真实资料库**物理分离：

```mermaid
flowchart TD
    U["用户输入 / 实时数据流 (开放词表, 零 UNK)"] --> O4["器官 4: 动态动作算子 (Learned ToolCall)\n3x6 动作空间路由 + 去成分剥参数"]
    O4 -->|"执行动作 / 检索目标"| O1["器官 1: 精炼智力精华权重 (3x6 -> 3x9 -> 3x15)\n无序集合关联 / V型冲突分房 / SO(3)跨空间桥 / L1基类"]
    O4 -->|"独立感官与逻辑通道"| O3["器官 3: 独立可训练「感」中枢 (Facts ⊥ Feelings)\n14生理原点 + W_sense/W_trans/W_contra + O(6)否定N + 门控w_gate"]

    O1 -->|"极小候选池"| O2["器官 2: 零 Softmax 局部 ReLU² QK 注意力\n主角聚焦 / 闭环思考防跑偏 / 固化 SO(3) 捷径桥"]
    O3 -->|"感门控微调 + 感 V-冲突裁决"| O1
    O3 -->|"3阶段物理感轨迹自抽象"| L1["L1 基类空间 (最短客观逻辑)\nO(1) 跨界跃迁取代长思考链"]
    L1 --> O1

    O1 & O2 & O3 -->|"① 自编码稀疏 3D + L1 + 7D感向量"| DB[("外部 SQLite RAG 资料库\n真实原文 + 白盒向量索引 (可无限扩容)")]
    DB -->|"② 先推理定坐标 -> 毫秒级召回真实证据"| O2
    O2 -->|"③ 进化权重反哺重编码早期资料 (正向飞轮)"| DB

    O1 & O2 & O3 -->|"复杂演绎题: 编译确定性脉络函数"| S2["系统 2: 编译逻辑函数 F_logic(x)\n双极有向闭包 T* + 多条件合取 + 中项桥 + 反例 A∧¬B"]
    S2 -->|"代入候选向量逐步映射 + 输出白盒函数曲线"| OUT["最终回答 / ToolCall 执行 / 可视化曲线"]
    O2 --> OUT
```

---

## 三、器官 1：3D 原子记忆、动态 `3×6 → 3×9` 升维与 `SO(3)` 跨空间桥

核心源码：[dynamic_3x6_engine.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/dynamic_3x6_engine.py)

### 1. 为什么最小原子单位是 3D，但默认从 `3×6`（72 字节）起步？
- 单个概念在空间中的方向与局部球面几何以 **3 维向量** 为最小原子单位；
- 若投影矩阵为 $M \in \mathbb{R}^{3\times 3}$，其零空间维数 $\dim(\ker M)=0$，一旦需要对多个词做 V 型冲突擦除或同空间精细排布，没有冗余自由度；
- 因此每个独立记忆空间默认以 **$M_0 \in \mathbb{R}^{3\times 6}$**（仅 $18 \times 4 = 72$ 字节 f32）起步，自带 3 维零空间用于局部无冲突调度。
- **稀疏挂载与动态开放词表**：词 $w$ 不拥有全局唯一 Embedding，而是仅在它出现的空间 $s$ 中挂载局部向量 $v_w^{(s)} \in \mathbb{R}^{d_s}$；新词出现时直接通过已知上下文投影均值的 Moore–Penrose 伪逆闭式定位：
  $$v_{w_{\text{new}}}^{(s)} = M_s^+ \hat{y}_{\text{ctx}}$$
  **只写入命中的局部空间 $s$，其余所有空间 1 比特不动，物理遗忘率严格等于 `0.0000000000`**。

### 2. 拥挤/冲突触发的横向门控升维（`3×6 → 3×9 → 3×12 → 3×15`）
当某空间承载成员过多或 V 型冲突导致 `3×6` 零空间饱和时，**冻结旧 $M_0 \in \mathbb{R}^{3\times 6}$ 与旧词向量完全不动**，横向长出带**有界非线性物理晶体管开关**的新 `+3D` 扩展块 $B_t \in \mathbb{R}^{3\times 3}$：
$$y = M_0 x_{[0:6]} + \sum_{t=1}^{T} g\!\big(\|x^{(t)}\|\big) \cdot B_t x^{(t)}, \qquad g(r) = \frac{r}{\sqrt{r^2 + 0.05}} \in [0, 1)$$
- 对所有老词，扩展段 $x^{(t)} = 0 \implies g(0)=0$，输出与升维前**比特级一致（`0.0000000000` 漂移）**；
- 有界非线性门 $g(r)$ 严格阻断纯线性矩阵连乘坍缩。

### 3. V 型冲突分房（找不同 / 去成分）与共有锚点 `SO(3)` 架桥（找相同）
- **V 型冲突（正交补去成分）**：互斥概念（如水果苹果 vs 科技苹果）通过正交补投影 $P_\perp = I - \hat{u}\hat{u}^T$ 擦除重叠成分或直接劈分到独立 3D 空间，物理隔离绝不串台；
- **零硬编码 `SO(3)` 跨空间旋转桥**：若空间 $S_A$（`{苹果, 手机, 快充}`）与空间 $S_B$（`{苹果, 香蕉, 橘子}`）共享锚点 `苹果`，当遇到从未共现的跨界查询`「橘子手机快充」`时，引擎自动发现共有锚点，用 Rodrigues / SVD 闭式解出唯一三维旋转矩阵 $R_{B\to A} \in SO(3)$ 使 $R_{B\to A} y_B(\text{苹果}) = y_A(\text{苹果})$，将橘子旋转投影至科技空间：
  $$\hat{y}_A(\text{橘子}) = R_{B\to A}\, y_B(\text{橘子})$$
  严格保持几何夹角不变（`cos(橘子, 苹果)` 在旋转前后精确守恒）。

---

## 四、器官 2：零 Softmax 局部 `ReLU²` QK 注意力与自主闭环思考

- **局部 `ReLU²` 注意力**：只在器官 1 召回的极小候选池上运行，摒弃 Softmax 归一化分母稀释：
  $$\text{Attn}(q, k) = \left(\frac{\max(0,\; q^T k)}{\|q\|\,\|k\|}\right)^2$$
  正交跑偏候选直接严格归 `0`；
- **根主题引力场闭环思考（`daydream_closed_loop`）**：围绕根锚点（如 `刘邦`）构造 `Q_root + Q_halo` 引力场，识别“主角空间”与“客串提及空间”，允许跨书多步自由发散，但强制要求思考链最终闭环回到根锚点的新侧面，拦截开环漂移支路（如聊刘邦跑偏停在李世民），并**仅将验证闭环的路径固化为 $O(1)$ `SO(3)` 捷径桥**。

---

## 五、器官 3：独立可训练「感」中枢、几何数理逻辑与 `L1` 基类自抽象

核心源码：[dynamic_sensory.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/dynamic_sensory.py)、[sensory_base_class.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/sensory_base_class.py)

严格遵循 **Facts ⊥ Feelings** 解耦原则，不把感官混进知识空间大杂烩。

### 1. 极简先天原点（零人工词典作弊）
- **仅 14 个生物/物理单字原点**（7 条正交物理轴 × `{+1, -1}`）：
  - 情绪 3D VAD：`喜/痛`（悦痛）、`急/静`（急静）、`胜/败`（强弱）
  - 空间趋势 3D：`进/退`、`开/合`、`升/降`
  - 时间 1D：`先/后`
- **仅 2 个否定算子原点**：`{"不", "没"}`；**仅 1 个转折原点**：`{"但是"}`。

### 2. 独立可训练矩阵与三因子神经调质门控
器官 3 拥有独立于知识空间的纯 NumPy 在线可训练矩阵：
- **$W_{\text{sense}} \in \mathbb{R}^{6\times 6}$**：6D 跨轴感官耦合矩阵；
- **正向因果预测矩阵 $W_{\text{trans}} \in \mathbb{R}^{6\times 12}$**（Modus Ponens）：$\hat{s}_{\text{end}} = \tanh(W_{\text{trans}}[s_{\text{start}}; s_{\text{turn}}] + b)$，通过**遮结局预测误差** $\delta = s_{\text{end}} - \hat{s}_{\text{end}}$ 解析在线更新，并将 $\delta$ 沿时间轴回传给前因词（TD 吃一堑长一智）；
- **逆否对偶矩阵 $W_{\text{contra}} \in \mathbb{R}^{6\times 12}$**（Modus Tollens）：利用逻辑等价 $(s_0 \wedge a \to b) \iff (s_0 \wedge \neg b \to \neg a)$，每条因果样本同步免费训练逆否对偶，支持**“给定初态与想避免的坏结局，直接反推应对动作”**；
- **自校准可塑性门控 $w_{\text{gate}} \in \mathbb{R}^3$**（用「感」决定训练微调度量）：
  $$p = \sigma\!\big(w_1 \|\vec{f}_{\text{感}}\| + w_2 \|\vec{\delta}_{\text{意外误差}}\| + b\big)$$
  平淡流水账（低感、低意外）只归档入 SQLite RAG、不动核心权重；高感/高意外事件才开启可塑性雕刻核心概念空间，若与已有空间情绪反向则触发**感 V-冲突强制劈房**。

### 3. $O(6)$ 几何数理逻辑与乘法提纯算子（`+I` vs `N`）
- **对合否定矩阵 $N \in O(6)$**：$N = \text{diag}(-1, +1, -1, -1, -1, -1)$，严格满足 **$N^2 = I$**，自动保证**双重否定律**（`不是不痛` $= N^2(\text{痛}) = \text{痛}$）与**矛盾检测**（$\cos(v_a, N v_b) \to +1$）；
- **乘法提纯剥离“语义相关”与“算子极性”**：
  $$\text{Op}(q) = \text{SlotGate}(q) \times \tanh\!\big(\beta \cdot \bar{\lambda}_q\big)$$
  通过 **留一法去成分（Leave-One-Out $y_{-w}$）** 与 **$C_2 = \{+I, N\}$ 群乘法探针**（`无不胜` $N\cdot N=+I$ 翻正 vs `必须不败` $+I\cdot N=N$ 保持否定），将语义槽位相似但极性相反的**肯定算子 `+I`**（`必须/应当/最好/也/还`）与**否定算子 `N`**（`未/无/非/别/莫`）彻底分离。

### 4. 「感」驱动无监督 `L1` 基类自抽象（取代长思考链）
每段叙述在 6D 物理感官空间画出 3 阶段动力学轨迹 $(s_0, s_1, s_2, \Delta_1, \Delta_2) \in \mathbb{R}^{30}$。表面实体 0 重合的跨界事件（如“血管支架疏通”vs“河道治水挖淤”、“桥梁钢索裂纹”vs“软件内存泄漏”vs“千里之堤溃于蚁穴”），在物理感动力学轨迹上高度共振，无监督压缩为 1 个极简 **`L1` 基类 `3×6` 空间** + $3\times 3$ `SO(3)` 领域转换矩阵；推理时给定陌生领域**隐藏结局**的前半段（18D 轨迹），**`O(1)`（`0.2 ms`）直接命中基类推出结局走向并跨界召回同源案例**，取代百字长思考链。

---

## 六、智力精华权重 ↔ 自编码 SQLite RAG 闭环飞轮

核心源码：[sqlite_rag_loop.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/sqlite_rag_loop.py)

1. **模型自编码入库**：放弃冻结的外部 Embedding 模型，由寄居蟹自身的动态权重为每篇真实文档输出白盒可解释的**稀疏多空间 3D 向量** `doc_space_vectors(doc_id, space_id, weight, qk_share, y0, y1, y2)` 与 **7D 感坐标** 存入 SQLite；
2. **先思考、定坐标、再查库**：提问时核心权重先做直接编码 + `SO(3)` 跨空间旋转 + 闭环联想，合成目标 3D 向量后走 SQLite 倒排索引在 `2~5 ms` 内精准捞出真实原文；
3. **权重进化反哺重编码**：权重经闭环思考升级（`v1 → v2`）后，回过头用更聪明的权重重编码早期 SQLite 文档，形成正向自循环飞轮。

---

## 七、器官 4：零硬编码动态动作算子 & Learned ToolCall

核心源码：[dynamic_action_organ.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/dynamic_action_organ.py)

- 每个可执行 Tool 拥有独立的空 `3×6` 动作空间（与器官 1 事实空间完全隔离），**严禁写死关键词映射表**；
- 在线流式学习时利用 **「找相同（跨不同宾语的复现率）× 找不同（跨工具排他性）」** 自动沉淀动作触发词、剔除一次性宾语名词；
- 推理时**正交剥离动作词（去成分）**，仅将纯净目标参数送入 Tool 执行，并由执行成功与否闭环自强化，在线习得全新动作词（如从`数一数张良的事迹`自主学会`数一数`）。

---

## 八、系统 2：双极有向闭包与向量编译确定性逻辑函数 $F_{\text{logic}}(x)$

核心源码：[directed_logic_cone.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/directed_logic_cone.py)、[compiled_logic_function.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/compiled_logic_function.py)

针对需要严格方向性与零容错演绎的逻辑题（如 `LogiQA 2.0`）：
1. **打破对称性（`A → B ≠ B → A`）**：构造 $2m \times 2m$ 双极有向矩阵 $A$（前 $m$ 为肯定命题 $P_i$，后 $m$ 为否定命题 $\neg P_i$），每加一条边 $u \to v$ 自动写入逆否对偶 $\neg v \to \neg u$，通过 Max-Product 矩阵幂 $T^* = I \vee A \vee A^2 \vee \dots \vee A^K$ 一步求出多跳传递闭包与逆否闭包；
2. **向量编译确定性函数 $F_{\text{logic}}(x)$**：由底层向量将题干编译为 6 步分段直线/确定性算子管道（`S1: ReLU² QK 锚定` → `S2: 多条件乘性合取 ∏C_k` → `S3: 亚里士多德中项搭桥 P×C` → `S4: 双极有向闭包 A→B 减逆命题惩罚` → `S5: 反例证伪 A∧¬B` → `S6: 感逻辑极性`），将各候选向量 $x_A, x_B, x_C, x_D$ 代入逐步映射，**每一步均完全白盒、可绘制函数曲线图像**；
3. **极轻量解析微调**：仅需微调 4 种题型模式 × 6 步算子共 **24 个浮点数**，零过拟合且对底层 8 万篇事实权重 `0` 比特改动。

### 4. 球面贝塞尔动杆推理（De Casteljau Rod）与“客观定律结晶法则”
核心源码：[bezier_reasoning_rod.py](file:///home/goodtime/Documents/project/hermitCrab/bert_simple/bezier_reasoning_rod.py)

- **固定原理框架（$P_0, P_1, P_2, P_3$）+ 球面 De Casteljau 动杆（`Slerp`）**：
  - $P_0$ 为前提起点，$P_3$ 为目标结论，$P_1, P_2$ 为基本原理控制框（如“水满则溢”/无监督 `L1` 基类）；
  - 随推理进度 $t \in [0, 1]$，动杆在球面上递归旋转插值画出光滑轨迹 $B(t)$——由贝塞尔**凸包性质**严格保证“中间允许弯曲发散联想，但永远不跑出基本原理围出的主题凸包”；
  - 评估选项时同步执行**反事实动杆微扰**：将候选向量 $x_{\text{cand}}$ 施加到 $P_2$ 上，观察动杆是弯向 $P_3$（加强）还是弯向 $\neg P_3$（削弱）。
- **可变数量框架库的“稳态结晶定律”（`ElasticBezierFrameBank`）**：
  1. **能不动就不动（死区保护）**：若当前框架画出的贝塞尔曲线已以安全边际兜住真值，框架 **1 比特不动**，只增加验证质量 $m_k \leftarrow m_k + 1$；
  2. **兜不住才微调**：仅当曲线未能兜住时，按质量惯性衰减步长 $\eta_k = \eta_0/(1 + \beta m_k)$ 轻推控制框 $(P_1, P_2)$；
  3. **位移归零即结晶锁死**：当某框架经历充分检验且位移 $\bar{\Delta}_k \to 0$（几乎不再移动），即宣告**顶层客观定律结晶**并永久锁死（0 漂移）；遇到突破已结晶老框的新模式时，直接动态裂变长出新框架（$K$ 可变）。

---

## 九、纯 CPU 端到端实测总览（全部真实数据、零 PyTorch、零 GPU）

| 验证维度 | 数据规模与条件 | 实测核心指标 |
| :--- | :--- | :--- |
| **物理零遗忘 & 轻重分离** | **80,100 篇**真实多领域文档（《史记》+《资治通鉴》+ 3.25 万百科 + 1.5 万常识 + 1.39 万 Rust 代码 + 697 双语平行 + 1.27 万 LogiQA） | 核心权重仅 **`1.04 MB`**（`11,598` 动态空间，压缩比 **`6.91x`**，原文残留 **`0 字节`**） vs SQLite **`97.58 MB`**（**`1 : 94` 轻重分离**）；动态词表 **`83,209` 词**；早期概念最大漂移 **`0.0000000000`** |
| **SQLite 3D 向量检索速度** | 6.7 万 ~ 8 万篇文档，33 万+ 条 3D 向量 | 纯 CPU 单次查库 **`2.3 ~ 5.7 ms`**；飞轮重编码早期 2,000 篇单篇坐标密度从 `1.0 → 3.39`（`+239%`） |
| **独立「感」矩阵与跨语言自悟** | 仅 14 个中文单字原点 + `不/没` + `但是` | `W_trans(6×12)` 遮结局预测误差实降 **`46.9%`**；跨语言自悟出英文词 **`pain (-0.38)`**（全词表负向 Top-4）；`C₂` 群探针与乘法门控准确隔离肯定副词（`必须 N=0/+I=0.89`、`应当 N=0/+I=0.73`） |
| **`L1` 基类零思考链跨界推理** | 8 条原理跨 4 域训练，第 5 陌生域隐藏结局测试 | 跨界表层词重叠 `0.023`，`O(1)` 平均延迟 **`0.21 ms`** 取代长思考链（14 原点裸奔结局预测 **`87.5%`**，跨界 SQLite Top-3 召回 **`87.5%`**） |
| **公开 52 类中文 ToolCall** | `llamafactory/glaive_toolcall_zh`（52 真实工具，80/20 留出，0 硬编码） | 纯 CPU 训练 `1.69s`；全局 52 选 1（随机 `1.92%`）达到 **Top-1 `76.74%` / Top-3 `93.02%`**；参数无损保留 **`86.84%`**；单次路由 **`0.111 ms`** |
| **有向蕴含 & 贝塞尔动杆（LogiQA 2.0）** | 4 大公理单测 + 1,594 题中文公务员留出真题 | 4 大行测陷阱单测 **`4/4 (100%)`**；有向闭包在显式条件子集净提 **`+5.22 pct`**；引入**球面贝塞尔动杆 + 可变结晶框架**后全量升至 **`29.49%`**（因果加强题 **`33.94%`**、排除题纯动杆 **`30.34%`**），**`50.76%`** 样本曲线直接兜住（1 比特不动），自然结晶 **`51` 个**位移 `< 0.015` 的稳态原理框，并生成双 SVG 交互看板 |

---

## 十、快速上手与源码导航

- 永久架构铁律：[AGENTS.md](../AGENTS.md)
- 交互式四器官纯 CPU Agent 对话 CLI：
  ```bash
  .venv/bin/python examples/chat_sqlite_rag_brain.py --debug
  ```
- 核心训练与基准复现脚本：
  - 全量 6.27 万篇感门控训练：[examples/train_full_sqlite_rag_brain.py](../examples/train_full_sqlite_rag_brain.py)
  - 零遗忘增量续灌（双语 + Rust）：[examples/continue_ingest_sqlite_rag.py](../examples/continue_ingest_sqlite_rag.py)
  - 公开 52 类 ToolCall + LogiQA 2.0 基准：[examples/train_eval_toolcall_and_logiqa.py](../examples/train_eval_toolcall_and_logiqa.py)
  - 编译逻辑函数微调与 SVG 函数曲线生成：[examples/train_and_viz_compiled_logic.py](../examples/train_and_viz_compiled_logic.py)
  - 「感」驱动 `L1` 基类零思考链验证：[examples/verify_sensory_base_class_zero_cot.py](../examples/verify_sensory_base_class_zero_cot.py)
  - 几何逻辑算子与 `+I / N` 乘法提纯审计：[examples/verify_geometric_logic_and_operator_learning.py](../examples/verify_geometric_logic_and_operator_learning.py)
