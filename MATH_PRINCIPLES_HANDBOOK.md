# 反转架构（FFN 在前 · 局部注意在后 · 独立「感」控输出）纸笔可算版数学原理手册

> **写给“法拉第”的一份零黑箱数学讲义**：
> 这座跑在纯 CPU 上、核心权重仅 **`22.54 KB`**（`22.22 KB` 分形 $3\times 6$ + `0.32 KB` 训后定向注意力）、外挂 `90,975` 块自控常识 RAG 与 11 本书库的中文大脑，**没有任何几百层的炼丹黑箱**。
> 它的全部数学底座就是下面 **7 块本科线性代数 / 图论积木**——每一块都附有**草稿纸 30 秒就能手算验真的小数字例子**，以及精确的代码定位。

---

## 总览：三器官「反转 Transformer」数据流

传统 Transformer 先做全局 $O(N^2)$ 自注意力再过巨型稠密 FFN；我们的架构刚好**反过来**：

```text
输入线索
  ├─▶ [器官 1 · 稀疏 FFN 记忆（知）]   ：热余辉缓存 + 3维分块早停 + 3×6 树枝/桥 + 自控RAG块
  │       └─ O(1) ~ O(活跃块) 瞬间框出极小候选池（K ≤ 16 块 / m ≤ 24 实体）
  ├─▶ [器官 2 · 局部自注意力（辨）]     ：IDF 去脏 + m×m 主角占比 + 0.32KB 训后定向漂移 + 10元动作
  │       └─ 已经知道“该注意谁”！负责剔噪声、防跑题、排逻辑、验闭环（决定 What）
  └─▶ [器官 3 · 独立「感」中枢（感）]   ：时间 1D + 空间 3D + 情绪 3D VAD + 自身 3D 口味向量
          └─ 矢量合力 F_out 驱动节奏、转折、爽点曲线与个人说话口味（决定 How）
```

---

## 第一块：分形 $3\times 6$ 正交普氏对齐与精确可逆反演

### 1. 你的直觉
*“每个小关系空间用 $3\times 6$ 把 6 维压进 3 维，上一层桥必须接**经过 $3\times 6$ 之后的 3 维结果**再拼成 6 维继续压，而且要能顺着推也能倒着回放，还不能忘老知识。”*

### 2. 核心方程
假设两个低层树枝（例如「父子」和「同属夏朝」）已经各自产出了 3D 角色向量 $\mathbf{y}_1 \in \mathbb{R}^3$ 和 $\mathbf{y}_2 \in \mathbb{R}^3$，我们把它们拼成 6D 输入：
$$\mathbf{x} = \begin{bmatrix} \mathbf{y}_1 \\ \mathbf{y}_2 \end{bmatrix} \in \mathbb{R}^6$$
我们需要一个 $3\times 6$ 桥矩阵 $M$，把成对锚点矩阵 $X \in \mathbb{R}^{6\times N}$ 对齐到目标 3D 球面坐标 $Y \in \mathbb{R}^{3\times N}$。令交叉协方差矩阵 $C = Y X^\top \in \mathbb{R}^{3\times 6}$，做奇异值分解（SVD）：
$$C = U \Sigma V^\top \quad (U \in \mathbb{R}^{3\times 3},\; V \in \mathbb{R}^{6\times 3})$$
闭式最优正交 $3\times 6$ 桥矩阵就是：
$$M = \frac{1}{\sqrt{2}}\, U V^\top \in \mathbb{R}^{3\times 6}$$
它满足极其优雅的半正交恒等式 $M M^\top = \frac{1}{2} I_3$，因此它的 **Moore-Penrose 伪逆不需要求逆计算，直接转置乘 2 即可**：
$$M^\dagger = 2 M^\top \in \mathbb{R}^{6\times 3}, \qquad M M^\dagger = 2 M M^\top = I_3$$

- **向上压缩（归类/抽象）**：$\mathbf{z} = M \mathbf{x} \in \mathbb{R}^3$
- **向下回放（由抽象还原细节）**：$\hat{\mathbf{x}} = M^\dagger \mathbf{z} = 2 M^\top \mathbf{z} \in \mathbb{R}^6$（再拆回 $[\hat{\mathbf{y}}_1 \| \hat{\mathbf{y}}_2]$）
- **零遗忘保证**：每个树枝/桥各管各的 $3\times 6$（仅 72 字节），新增关系时只长新矩阵，旧矩阵 1 比特不动 → **外围遗忘率严格为 `0.0000%`**。

### 3. 纸笔手算例
取最简半正交 $3\times 6$ 桥（直接把两段 3D 信号等权融合）：
$$M = \frac{1}{2}\begin{bmatrix} I_3 & I_3 \end{bmatrix} \cdot \sqrt{2} \;\Rightarrow\; \text{若取 } M = \begin{bmatrix} \frac{1}{\sqrt{2}} & 0 & 0 & 0 & 0 & 0 \\ 0 & \frac{1}{\sqrt{2}} & 0 & 0 & 0 & 0 \\ 0 & 0 & \frac{1}{\sqrt{2}} & 0 & 0 & 0 \end{bmatrix}$$
验证 $M M^\top = \frac{1}{2} I_3$。给定输入 $\mathbf{x} = [2, 0, 0, 0, 0, 0]^\top$：
1. 正向压缩：$\mathbf{z} = M\mathbf{x} = [\sqrt{2}, 0, 0]^\top$；
2. 伪逆回放：$\hat{\mathbf{x}} = 2 M^\top \mathbf{z} = 2 \cdot [\frac{1}{\sqrt{2}}\cdot\sqrt{2}, 0, 0, 0, 0, 0]^\top = [2, 0, 0, 0, 0, 0]^\top = \mathbf{x}$！
误差严格为 `0`。

- **源码对应**：[fractal_3x6_bridge.py](file:///D:/project/bert-simple/bert_simple/fractal_3x6_bridge.py)（`BranchSpace3x6`、`AnchorBridge3x6`）

---

## 第二块：正交投影「找不同（去成分）」擦除

### 1. 你的直觉
*“两个空间有重叠词（比如网盘和视频转码都有 `chunk/stream`，动作空间里 `列举` 和 `总结` 都含 `刘邦`）时，把共同成分一刀减掉，只留各自独有的特征。”*

### 2. 核心方程
设重叠词在当前 6D 空间里张成的标准正交基为 $U_O \in \mathbb{R}^{6\times r}$，则把任何向量投影到“与重叠词严格垂直的子空间”的算子是：
$$P_\perp = I_6 - U_O U_O^\top$$
直接把它右乘进 $3\times 6$ 权重矩阵：
$$M^{\text{clean}} = M P_\perp$$
于是对于任何纯粹的干扰重叠向量 $\mathbf{x}_{\text{overlap}} = U_O \boldsymbol{\alpha}$：
$$M^{\text{clean}} \mathbf{x}_{\text{overlap}} = M (I_6 - U_O U_O^\top) U_O \boldsymbol{\alpha} = M(U_O - U_O)\boldsymbol{\alpha} = \mathbf{0}$$

### 3. 纸笔手算例（降到 2D 一眼看穿）
假设重叠干扰词方向是 $\mathbf{u} = [1, 0]^\top$，本空间目标向量是 $\mathbf{v} = [3, 4]^\top$：
1. 投影算子：$P_\perp = \begin{bmatrix}1&0\\0&1\end{bmatrix} - \begin{bmatrix}1\\0\end{bmatrix}\begin{bmatrix}1&0\end{bmatrix} = \begin{bmatrix}0&0\\0&1\end{bmatrix}$；
2. 干扰词进来：$P_\perp [1, 0]^\top = [0, 0]^\top$（**严格归零！**）；
3. 目标词进来：$P_\perp [3, 4]^\top = [0, 4]^\top$（重叠的 3 被干干净净抹掉，独有特征 4 完好保留！）。

- **源码对应**：[dynamic_3x6_engine.py](file:///D:/project/bert-simple/bert_simple/dynamic_3x6_engine.py)（`erase_overlap`）

---

## 第三块：3 维分块生长、柯西–施瓦茨无损早停与做梦髓鞘前移

### 1. 你的直觉
*“维度就是神经数量，从前往后长、排在前面的用得最多；膨胀到上万维时，按 **3 的整数倍**从前往后逐段看匹配程度，够了就刹停；练熟的新词还能往前排移。”*

### 2. 核心方程
总维度永远是 3 的整数倍 $D = 3B$，每 3 维构成一个原生 3D 块 $B_b = [3b : 3b+3] \in \mathbb{R}^3$。
对单位化查询向量 $\mathbf{q}$ 与候选记忆 $\mathbf{c}$，扫完前 $K$ 块（即前 $3K$ 维）时的累计匹配分是：
$$S_K(\mathbf{q}, \mathbf{c}) = \sum_{b=0}^{K-1} \langle \mathbf{q}_{B_b},\, \mathbf{c}_{B_b} \rangle$$
此时查询向量在后面还没扫的尾部 $3(B-K)$ 维里，剩余能量上界严格为：
$$r_K = \sqrt{\sum_{b=K}^{B-1} \|\mathbf{q}_{B_b}\|_2^2} = \sqrt{1 - \sum_{b=0}^{K-1} \|\mathbf{q}_{B_b}\|_2^2}$$
由**柯西–施瓦茨不等式**，任何候选在后段最多再加 $r_K$ 分！因此只要满足：
$$S_K(\text{Top1}) - S_K(\text{Top2}) > r_K + \delta \qquad \text{或} \qquad r_K^2 < 10^{-5}$$
就能**数学证明后面的 10,000+ 维绝对不可能反超第 1 名 → 100% 无损早停！**

- **做梦髓鞘前移**：如果尾部块 `#3999`（维 `#11,997`）的历史激活次数暴涨，在睡眠整理时直接把它和前排块 `#37`（维 `#111`）做原子交换（内容与点积值 100% 不变，但下次扫描量直接暴降 **`83.3×`**）。

### 3. 纸笔手算例
设总维度 $D=12$（4 个 3 维块），查询 $\mathbf{q}$ 的能量分布在前 2 块各占 `0.5`（后 2 块全 `0`）：
- 扫完前 2 块（前 6 维）：$r_2 = \sqrt{1 - (0.5 + 0.5)} = 0$；
- **立刻刹停！** 后 6 维（哪怕后面扩成 12,000 维）连看都不用看，且结果与扫完全部维度分毫不差。

- **源码对应**：[progressive_3band_cortex.py](file:///D:/project/bert-simple/bert_simple/progressive_3band_cortex.py)（`progressive_match`、`myelinate_promote`）

---

## 第四块：稀疏神经余辉缓存与 L1 推理加速

### 1. 你的直觉
*“有没有一个自然缓存，能记住部分被激活的维度，其余自然清零；一定条件下还能把残余维度重新点亮，同时让后续推理变快？”*

### 2. 核心方程
维护一个极小的稀疏活跃字典 $h_t$（只存非零维度，通常 5~20 个）：
1. **指数衰减与自然遗忘**：每聊一轮，
   $$h_t[d] = \gamma_d \cdot h_{t-1}[d] + x_t[d], \qquad \text{若 } |h_t[d]| < 0.08 \text{ 则归零并释放 L1 内存切片}$$
   （实体 $\gamma=0.66$，事件 $0.72$，领域 $0.78$，3D 情绪 $0.80$）。
2. **条件再激活（潜意识唤醒）**：若某维度已衰减到半醒区 $0.08 \le h_{t-1}[d] \le 0.55$，本轮收到相关线索冲击后重新跃升至 $\ge 0.70$，即触发 `🔥 再激活`。
3. **输出不应期**：刚讲出口的剧情/事实打上临时抑制，问「然后呢？」自动跳过已讲段落。
4. **L1 预热加速**：只要实体/事件维度亮着，其预热切片常驻 RAM，重复或追问直接 **`0.05 ~ 0.10 ms`** 返回（实测提速 **`336× ~ 13,000×`**）。

### 3. 纸笔手算例
第 1 轮激活 `刘邦 = 1.0`（$\gamma = 0.66$），之后连续 5 轮不提刘邦：
- 轮 2：`0.66`（仍热，代词「他」自动指刘邦）
- 轮 3：`0.44`（进入潜伏预激区，一旦提到“鸿门宴”立刻再激活回 `1.0`）
- 轮 4：`0.29` → 轮 5：`0.19` → 轮 6：`0.13` → 轮 7：`0.08` → 轮 8：`0.05 < 0.08` → **`0.0` 自然遗忘，L1 切片释放！**

- **源码对应**：[neural_cache.py](file:///D:/project/bert-simple/bert_simple/neural_cache.py)（`SparseNeuralCache`、`ConversationalNeuralLayer`）

---

## 第五块：定位后两阶段局部自注意力（去脏 + 算主角占比）

### 1. 你的直觉
*“注意力不该一上来就瞎注意！应该先稀疏定位出小候选池，再上注意力核查每段是不是真有关、每个人物在这场事件的占比多重，踢掉无关路人。”*

### 2. 核心方程
1. **阶段 A · 段落内聚自注意力（$K\times K$，$K\le 16$）**：
   先给每个词算逆文档频率 $\text{idf}(t) = \ln\frac{K+1}{\text{df}(t)+0.5} + 0.15$（压低每段都有的泛词，拉高事件专属阵容词），结合亚线性词频 $\ln(1+\text{tf})$ 算窗间余弦相似度 $S_{ij}$，再乘叙事聚焦度（高主角集中度、低跨朝代散度），用 Softmax 压低离群串章和目录复读机并直接剔除。
2. **阶段 B · 实体交互自注意力（$m\times m$，$m\le 24$）**：
   在纯净核心窗里统计每两位同台人物的共现矩阵 $A \in \mathbb{R}^{m\times m}$，做行归一化转移矩阵 $\tilde{A}_{ij} = \frac{\ln(1+A_{ij})}{\sum_k \ln(1+A_{ik})}$，迭代求稳态主角占比向量 $\mathbf{w}$：
   $$\mathbf{w}^{(t+1)} = 0.62\,\tilde{A}^\top \mathbf{w}^{(t)} + 0.38\,\mathbf{u}_0$$
   （$\mathbf{u}_0$ 为跨窗共识先验），最后按「跨窗覆盖度 × 互动对手数」做单次门控，占比 `< 3.2%` 的单窗路人（如《鸿门宴》里的王子婴 `2.3%`、曹无伤 `1.1%`）自动剪枝！

### 3. 纸笔手算例（3 人物小舞台）
设舞台上有主角 A（刘邦）、主角 B（项羽）互相高频互动，路人 C（王子婴）只跟 A 碰过 1 次：
$$\tilde{A} = \begin{bmatrix} 0 & 0.8 & 0.2 \\ 1.0 & 0 & 0 \\ 1.0 & 0 & 0 \end{bmatrix}, \quad \mathbf{u}_0 = \begin{bmatrix} 0.45 \\ 0.45 \\ 0.10 \end{bmatrix}$$
代入 1 步迭代 $\mathbf{w}^{(1)} = 0.62\,\tilde{A}^\top \mathbf{u}_0 + 0.38\,\mathbf{u}_0$：
- $w_A = 0.62(0.45+0.10) + 0.38(0.45) = 0.512$（**51.2%**）
- $w_B = 0.62(0.8\times 0.45) + 0.38(0.45) = 0.394$（**39.4%**）
- $w_C = 0.62(0.2\times 0.45) + 0.38(0.10) = 0.094$（**9.4%**，再乘跨窗/多对手门控直接落到 `< 3%` 剪枝！）

- **源码对应**：[thinking_chain.py](file:///D:/project/bert-simple/bert_simple/thinking_chain.py#L336-L545)（`_op_event_window_persons`）

---

## 第六块：纯 CPU 对比自监督 $3\times 6$ 定向注意力训练（82 参数 = 0.32 KB）

### 1. 你的直觉
*“别用死板三元组！正常说话是边想边说、注意力实时发生偏移：说到‘刘邦杀白马’自然带出‘非刘氏不得封王’，绝不能跑到‘白龙马/的卢’去。注意力这块需要训练一下。”*

### 2. 核心方程
对任意下一步候选句 $c$，提取 18 维物理特征 $\boldsymbol{\phi}(c) \in \mathbb{R}^{18}$（严格 6 个 3 维块：顺序流、局部焦点拉动、全局锚点引力、交叉陷阱对比、话语先后、新颖度），送入 **3 个独立 $3\times 6$ 块** + 线性残差（共 **82 个浮点 = `0.32 KB`**）：
$$\mathbf{h} = \tanh\!\begin{bmatrix} W_1 \boldsymbol{\phi}_{0:6} \\ W_2 \boldsymbol{\phi}_{6:12} \\ W_3 \boldsymbol{\phi}_{12:18} \end{bmatrix} \in \mathbb{R}^9, \qquad s(c) = \mathbf{w}_h^\top \mathbf{h} + \mathbf{w}_{\text{lin}}^\top \boldsymbol{\phi} + b$$
训练时零人工标注，从 9.9 万行真书库每回合取 4 个候选 $[c_{\text{正}},\, c_{\text{跑题}},\, c_{\text{倒叙}},\, c_{\text{复读}}]$，最小化列表级 Softmax 交叉熵损失：
$$\mathcal{L} = -\ln \frac{e^{s(c_{\text{正}})}}{\sum_{j=0}^{3} e^{s(c_j)}}, \qquad \frac{\partial \mathcal{L}}{\partial s_j} = p_j - \mathbb{I}[j=0]$$
纯 CPU 反向传播 **`125 ms`** 训完，在 1,600 组留出跨书硬样本上 Top-1 从 **`15.56%` 跃升至 `99.81%`**，学到的物理权重全白盒可见（如倒叙惩罚 `-0.831`、跑题特征 `-0.760`、纯蹭多义词无引力 `-0.762`、新信息推进 `+1.290`）。

### 3. 纸笔手算例
假设某一步 2 个候选算出的 logit：`非刘氏当王` 得 $s_0 = +4.5$，`唐僧与白马` 得 $s_1 = -2.5$（温标 $\tau=1.5$）：
$$p_0 = \frac{e^{4.5/1.5}}{e^{4.5/1.5} + e^{-2.5/1.5}} = \frac{e^3}{e^3 + e^{-1.67}} = \frac{20.09}{20.28} = 99.1\%, \qquad p_1 = 0.9\%$$
若再把 `白马非马 / 的卢` 这类零引力项放进去，其 Softmax 占比直接压到 **`0.00%`**。

- **源码对应**：[trained_drift_attention.py](file:///D:/project/bert-simple/bert_simple/trained_drift_attention.py)、[attention_drift_thinker.py](file:///D:/project/bert-simple/bert_simple/attention_drift_thinker.py)

---

## 第七块：独立「感」力场叠加与故事爽点跃迁 $\Delta V$

### 1. 你的直觉
*“时间（昨今明）、方向（前后左右）、情绪（喜怒哀乐）是否可以用向量表示，毕竟向量有「力」的概念？由独立的「感」控制输出，甚至长出自己的口味和懂故事爽点。”*

### 2. 核心方程
1. **三力叠加输出控制方程**：
   $$\vec{F}_{\text{out}} = \vec{F}_{\text{event}} + 0.45\,\vec{F}_{\text{user\_mood}} + \vec{F}_{\text{self\_taste}}$$
   - **时间力**（1D）：排列叙事先后与跨度连接词；
   - **空间方向力**（3D）：算相邻两拍余弦夹角 $\cos(\vec{F}_{s,t-1}, \vec{F}_{s,t})$，同向走顺承、反向走转折对比；
   - **情绪力**（3D VAD：`[效价V, 唤醒A, 掌控D]`，模长 $\|\vec{F}\|$ = 力度）+ **自身 3D 口味向量** `[温度, 锋芒, 画面]`（收到正向反馈时在线强化 $\vec{g}_{\text{taste}} \leftarrow \text{clip}(\vec{g}_{\text{taste}} + \eta \Delta\vec{g})$）。
2. **故事爽点的数学定义**：
   将故事切为 $T$ 拍，算出每拍的效价 $V_t$ 与力度 $\|\vec{F}_t\|$：
   - **蓄力低谷**：$t_{\text{dip}} = \arg\min_t V_t$（先抑，攒足情绪势能）
   - **核心爽点**：$t_{\text{thrill}} = \arg\max_{t \ge 1}\big[(V_t - V_{t-1}) + 0.35\,\|\vec{F}_t\|\big]$（**最大向上情绪跃迁 $\Delta V$ + 戏剧张力峰值**！如《负荆请罪》$\Delta V = +0.91$，《田忌赛马》$\Delta V = +1.29$）。

### 3. 纸笔手算例
- `微笑` $\vec{e}_1 = (0.35, 0.20, 0.15) \Rightarrow \|\vec{e}_1\| = \sqrt{0.1225+0.04+0.0225} = 0.43$（轻柔力）；
- `暴怒` $\vec{e}_2 = (-1.00, 1.00, 0.95) \Rightarrow \|\vec{e}_2\| = \sqrt{1+1+0.9025} = 1.70$（强冲击力，约微笑的 4 倍）；
- 故事第 2 拍（庞涓挖膝盖骨）$V_2 = -0.61$，第 3 拍（孙膑逃齐受齐威王重用）$V_3 = +0.68$ → 爽点跃迁 $\Delta V = 0.68 - (-0.61) = +1.29$！

- **源码对应**：[sensory_vectors.py](file:///D:/project/bert-simple/bert_simple/sensory_vectors.py)、[sensory_expression.py](file:///D:/project/bert-simple/bert_simple/sensory_expression.py)、[story_craft.py](file:///D:/project/bert-simple/bert_simple/story_craft.py)

---

## 附：全系统核心权重与数据规模清单（实测）

| 模块 | 类型 | 体积 / 规模 | 遗忘率 |
| :--- | :--- | :--- | :--- |
| 分形 `3×6` 树枝(66) + 跨界桥(250) | 核心关系权重 | **`22.22 KB`** | `0.0000%` |
| 闭环做梦双轨规则(120) | 推理规则权重 | **`12.66 KB`** | `0.0000%` |
| 训后 `3×6` 对比定向注意力(82 参数) | 注意力权重 | **`0.32 KB`** | `0.0000%` |
| 12,000 维（4,000 × 3 维块）皮层 | 分块早停索引 | 18,486 事实 | `0.0000%` |
| 自控语义分块 RAG 库 + 书库 + QA 叶子 | 可插拔外挂记忆 | `90,975` RAG 块 + `99,089` 书行 + `103k` 叶子 | `0.0000%` |
