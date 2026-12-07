# HermitCrab（寄居蟹）路线 2 深度复盘：实现偏移诊断、全量训练数据清单与真·推理进化蓝图

> **编写日期**：2026-12-07  
> **文档性质**：百万级实验诚实复盘 + 原始设计偏移溯源 + 路线 2（Route 2）架构纠偏方案 + 全量公开数据集可复现下载地址  
> **仓库铁律**：严格遵守 [AGENTS.md](../AGENTS.md)（严禁写死词桥/同义表/手工领域规则、坚守动态在线学习范式与可验证闭环）

---

## 一、全量训练与评测数据集清单（含真实可复现下载地址）

本项目所有真实语料均未提交至 Git（位于 `.gitignore` 忽略目录 `data/chinese_open/`、`data/code_open/`、`data/logic_open/`、`data/toolcall_open/`），任何开发者均可按以下官方 HuggingFace 直链（国内可替换为 `https://hf-mirror.com/...`）一键复现全量 **~1.35 GB / 133.6 万+ 条**训练与评测环境。

### 1.1 大规模中文百科、问答与深度推理语料（133.6 万条主干）

| 本地路径 | 体积 | 实测条数 | 格式 | 官方可复现下载地址（HuggingFace） |
|---|---:|---:|---|---|
| `data/chinese_open/massive_scale/wikipedia_cn.json` | 501 MB | 254,547 | JSON Array (`completion`) | `https://huggingface.co/datasets/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json` |
| `data/chinese_open/massive_scale/belle_1m.json` | 437 MB | 917,338 | JSONL (`instruction/input/output`) | `https://huggingface.co/datasets/BelleGroup/train_1M_CN/resolve/main/Belle_open_source_1M.json` |
| `data/chinese_open/massive_scale/chinese_reasoning_1.jsonl` | 231 MB | 55,801 | JSONL (`prompt/response`) | `https://huggingface.co/datasets/Mxode/Chinese-Instruct/resolve/main/chinese-reasoning-distil/train-1.jsonl` |
| *(可选扩展)* `chinese_reasoning_2.jsonl` | 395 MB | — | JSONL (`prompt/response`) | `https://huggingface.co/datasets/Mxode/Chinese-Instruct/resolve/main/chinese-reasoning-distil/train-2.jsonl` |
| `data/chinese_open/massive_scale/coig_cqia.jsonl` | 20 MB | 10,306 | JSONL (`prompt/response`) | `https://huggingface.co/datasets/Mxode/Chinese-Instruct/resolve/main/coig-cqia/train.jsonl` |
| `data/chinese_open/massive_scale/ruozhiba_gpt4o.json` | 1.6 MB | 2,449 | JSON Array (`instruction/output`) | `https://huggingface.co/datasets/hfl/ruozhiba_gpt4/resolve/main/ruozhiba_qa2449_gpt4o.json` |
| `data/chinese_open/baike_qa2019/baike_qa_train.json` | 37 MB*(采样35k)* / 全量~1.1GB | 34,874*(采样)* | JSONL (`title/desc/answer/category`) | `https://huggingface.co/datasets/ZhouLV/Chinese-Train-Datasets/resolve/main/baike2018qa/baike_qa_train.json` |
| `data/chinese_open/commonsense/zh_commonsense_sft_train0.parquet` | 67 MB | — | Parquet | `https://huggingface.co/datasets/hellorobot/zh-common-sense-sft-v1/resolve/main/train-00000.parquet` |
| `data/chinese_open/commonsense/zh_commonsense_sft_val.parquet` | 1.5 MB | — | Parquet | `https://huggingface.co/datasets/hellorobot/zh-common-sense-sft-v1/resolve/main/val-00000.parquet` |
| `data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl` | 12 MB | 15,000 | JSONL (`q/a`，由上述 Parquet 导出) | 同上 `hellorobot/zh-common-sense-sft-v1` |
| `data/chinese_open/commonsense/wikihow_en_zh.jsonl` | 655 KB | 750 | JSONL (`en/zh`) | `https://huggingface.co/datasets/cahya/wikihow-en-zh/resolve/main/train.jsonl` |

### 1.2 逻辑推理与工具调用硬评测基准

| 本地路径 | 体积 | 条数 | 用途 | 官方可复现下载地址（HuggingFace） |
|---|---:|---:|---|---|
| `data/logic_open/train_zh.txt` | 9.2 MB | 12,751 | **LogiQA 2.0 中文公务员逻辑训练集** | `https://huggingface.co/datasets/datatune/LogiQA2.0` (`train_zh.txt`) |
| `data/logic_open/dev_zh.txt` | 1.2 MB | 1,569 | **LogiQA 2.0 验证集** | `https://huggingface.co/datasets/datatune/LogiQA2.0` (`dev_zh.txt`) |
| `data/logic_open/test_zh.txt` | 1.2 MB | 1,594 | **LogiQA 2.0 严格留出盲测集** | `https://huggingface.co/datasets/datatune/LogiQA2.0` (`test_zh.txt`) |
| `data/toolcall_open/glaive_toolcall_zh_1k.json` | 2.3 MB | 1,000 (52工具) | **中文工具调用真实基准** | `https://huggingface.co/datasets/llamafactory/glaive_toolcall_zh` |

### 1.3 代码与中文历史语料

| 本地路径 | 体积 | 实测条数 | 官方可复现下载地址 / 来源 |
|---|---:|---:|---|
| `data/code_open/magicoder_rust_3.9k.jsonl` | 11 MB | 3,909 | `https://huggingface.co/datasets/WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K/resolve/main/data-oss_instruct-cleaned_english.jsonl` |
| `data/code_open/rust_coder_train0.parquet` (`rust_coder_10k.jsonl`) | 1.4 MB / 2.4 MB | 10,000 | `https://huggingface.co/datasets/Convence/Rust-Coder` (`train/`) |
| `data/code_open/ysr_rust_instruct.parquet` | 91 KB | — | `https://huggingface.co/datasets/ysr/rust_instruction_dataset/resolve/main/data/train-00000-of-00001.parquet` |
| `data/code_open/cosqa_*.parquet` | ~3.5 MB | — | `https://huggingface.co/datasets/CoIR-Retrieval/cosqa` (`corpus/`, `queries/`, `data/`) |
| `data/shiji/segmented/shiji_segmented.txt` | 1.1 MB | 9,260 | 仓库内自带白话/切词版《史记》 |
| `data/history_washed/zizhitongjian_segmented.txt` | 1.3 MB | 8,958 | 仓库内本地清洗版《资治通鉴》 |

> 附：仓库内现成下载脚本见 [examples/download_baike_qa.py](../examples/download_baike_qa.py)、[examples/download_commonsense_data.py](../examples/download_commonsense_data.py)、[examples/download_code_datasets.py](../examples/download_code_datasets.py)。

---

## 二、迄今实测数据与 4 项“指标幻觉”的彻底剥离

### 2.1 已经跑通的真实工程事实

1. **纯 Rust 零依赖高速底座已成型**（[hermitcrab_rs/](../hermitcrab_rs)）：
   - 纯 CPU、零 PyTorch/GPU，34.7 分钟流式吞吐 **1,335,943 条**真实语料，生成 **2.04 GB** 自编码 SQLite 库（`7,909,191` 条稀疏 3D 向量索引），加载权重 `1.82s`，检索延迟 `13~30 ms`；
   - 较 Python 版本提速约 **100×**（前 9.5 万条 Python ~19 分钟，Rust 仅 `17.5s`）。
2. **多层嵌套 De Casteljau 动框消融实验出现真实信号**（[hermitcrab_rs/src/logic_bezier.rs](../hermitcrab_rs/src/logic_bezier.rs)，`LogiQA 2.0` 1,594 题留出盲测）：
   - 仅外层定框 L0：`24.15%`（`weaken 22.4% / deduce 19.7% / strengthen 27.6%`）
   - + 第 1 层概念缺口/多约束/量词/$T^*$ 动框 L1：`25.09%`（`+0.94 pts`）
   - + 第 2 层 De Casteljau 内层动杆 + 133 万 `SO(3)` 桥 L2：**`29.11%`**（`+4.96 pts`；`weaken 38.8% / strengthen 31.5% / deduce 27.9%`）
   - + 三层嵌套弹性结晶库：`28.61%`（**`weaken 40.8% (+18.4 pts)`**、**`deduce 29.3% (+9.6 pts)`**、**`definition 29.7%`**）。
   - **诚实结论**：多层动框在削弱题与演绎题上确有真实增益，但全量仍卡在 `29.1%`，距离目标 `75%` 存在本质性的架构鸿沟。

### 2.2 必须坚决戳破的 4 个“指标幻觉”

在向路线 2 迈进前，以下四个容易产生自我误导的指标必须全部降级为“工程监测项”，**不得再作为“推理能力/Scaling Law 证明”使用**：

| 过去容易误读的表象 | 源码级真相诊断 | 后续铁律 |
|---|---|---|
| **① `max_drift = 0.0000000000`（零遗忘）** | [engine.rs](../hermitcrab_rs/src/engine.rs) 中 `m0` 为随机正交初始化后**永久锁死**，升维仅追加正交块 `ext_blocks`，旧词前 6 维与旧矩阵 1 字节未改。这是 **append-only 索引的结构恒等式**，代价是消灭了共享权重被误差倒逼抽象的动力（稳定性-可塑性困境）。 | 后续改用**真实旧任务保留率评测**（在共享权重参与微调后，实测旧知识/旧推理任务准确率是否掉点），不再把“不修改旧数组”当成克服遗忘。 |
| **② 贝塞尔 `112/192` 结晶 + `80.7%` 死区免疫** | [bezier.rs](../hermitcrab_rs/src/bezier.rs) 使用 `alpha = 0.14 / (1 + 0.08 * support)`，命中数千次后学习率物理归零；且 6D 球面 $S^5$ 放 192 个 `cos >= 0.78` 球冠后覆盖率极高。哪怕喂随机乱序噪声也可能出现高死区率与 `ema_disp → 0`。 | **砍掉 `1/t` 步长衰减**，并强制增设**乱序/随机语料零假设对照组**；只有“真实语料显著优于乱序对照且能在未见测试集提分”才算真定律结晶。 |
| **③ `W_trans` 误差从 `0.296 → 0.115` (-61.3%)** | `w_trans` 仅 `6×12 = 72` 个参数，30 万条时已跌至 `0.113`，此后到 133 万条在 `0.11~0.14` 原地横跳，容量早已吃满。后期检索效果提升来自 SQLite 语料覆盖率，而非这 72 个参数的 Scaling。 | 停止将 72 参数线性层的早期拟合称作 Scaling Law；扩容到真正具备容量伸缩性的共享参数主干。 |
| **④ `3x15` 封顶拥挤导致吞吐掉 11 倍与召回串台** | 133.6 万条后 13,264 个空间触达 `3x15` 上限仍继续并入新词，吞吐从 `7,309` 跌至 `654 docs/s`，且出现查 `刘邦 鸿门宴` 召回 `秦始皇 蒙恬` 的大桶串台。 | 空间触顶后**严禁继续硬塞**，立即封存并自动分裂子空间（用 `SO(3)` 桥互联）。 |

---

## 三、核心溯源：当前实现究竟在哪 4 处“偏移”了你的原始设计？

你提出了一个非常关键的判断：**“这块有所偏移，正常情况下我的设计是能做到这点的。”**  
对照 [AGENTS.md](../AGENTS.md) 与整个演进过程，当前代码在落地时确实在 **4 个关键环节发生了严重简化与偏移**，把原本应该具备高维演化与推理潜力的架构，不小心写成了“静态倒排索引 + 6D 极性聚类器”：

### 偏移 1：把“动态可训练的 3×6 局部概念流形”写偏成了“永不微调的随机正交哈希桶”
- **原设计意图**：以 `3×6` 为最小原子单位，遇到新知识局部可塑、冲突时 V 型劈分、容量饱和时冻结旧底座并横向长出带物理开关的新 `+3D` 单元，让概念几何位置在真实语境中逐步精确对齐。
- **实际实现偏移**：`engine.rs` 里 `m0` 一出生就是**纯高斯随机正交矩阵**，此后读完 133 万条文档 **1 个浮点数都没根据误差更新过**；新词只是拿随机矩阵伪逆 `m0^+` 随便投到一个随机方向。结果 5.6 万个房间里装的不是“提炼后的语义几何”，而是 5.6 万个互不相干的随机哈希抽屉。

### 偏移 2：把“器官 2（局部注意力在后）”写偏成了“无序词袋（Bag-of-Words）IDF 点积”
- **原设计意图**（[AGENTS.md](../AGENTS.md) 第 2 条）：记忆先召回极小候选池，随后由 **零 Softmax 的局部 `ReLU²` QK 注意力** 识别主角占比、区分词间指向关系、过滤正交跑偏并控制思考方向。
- **实际实现偏移**：分词后直接做成无序集合 `token_ids` 求和/均值池化。**语序、主语-谓词-宾语绑定、量词管辖范围（“所有 A 是 B” vs “所有 B 是 A”）、否定词修饰范围（“不是所有人都去” vs “所有人都没去”）在进门第 1 毫秒就被全部抹平。** 器官 2 从“序列交互注意力”退化成了“词袋重合度打分”。

### 偏移 3：把“可训练的多层贝塞尔动框/动杆”写偏成了“6D 单字情绪球面上的 `1/t` 聚类”
- **原设计意图**：固定外框代表顶层客观定律，内部多层动框与动杆随具体问题旋转演化；**框架能不动就不动，动的前提是真实推理曲线兜不住了**，靠真实推理误差把框架打磨到稳定。
- **实际实现偏移**：
  1. 空间维度被死锁在由 14 个单字种子（`喜痛急静胜败进退开合升降先后`）拉出来的 **6 维情感/空间向量**——这只能表征宏观好坏升降，完全装不下实体、条件、量词与多跳逻辑关系；
  2. 更新规则被写成了 `alpha = 1 / (1 + beta * support)` 的盲目衰减，而不是**由真实预测/推理错题误差驱动**；
  3. 直到最近一版 [logic_bezier.rs](../hermitcrab_rs/src/logic_bezier.rs) 才开始尝试把多层动框挪出 6D 空间，但输入端依然受限于偏移 1 和偏移 2 的词袋瓶颈。

### 偏移 4：漏掉了最关键的动力引擎——“强误差驱动的可验证闭环自训练”
- **原设计意图**（[AGENTS.md](../AGENTS.md) 第 3 条）：模型围绕主题发散推导，**只从验证闭环中自训练**，把验证通过的路径固化，错的开环漂移直接拦截并纠偏。
- **实际实现偏移**：133.6 万条纯 Rust 灌库全程是“单向吃数据写索引”，**没有任何 Next-Span 预测误差、逻辑矛盾误差或代码/题解验证误差反向传播回核心权重**。没有误差倒逼，任何神经网络都不会“变聪明”，只会把外挂数据库变大。

---

## 四、路线 2（Route 2）架构纠偏与真·推理进化蓝图

路线 2 的目标不是推翻寄居蟹去抄一个黑盒 PyTorch 大模型，而是**把上述 4 处实现偏移彻底掰回正轨**——保留寄居蟹最具价值的基因（**极简核心 + 外挂 SQLite 记忆、局部可控扩容、零 Softmax `ReLU²` 注意力、多层贝塞尔动框/动杆、可验证闭环自训练**），同时补齐“真·推理”缺掉的三大刚需：**共享高维可训练表征 + 保序与角色绑定交互 + 强误差反向传播**。

```mermaid
flowchart TD
    In["原始自然语言序列 (保留精确语序/位置/标点)"] --> Tok["全链路动态开放词表分词 (无 UNK)"]
    Tok --> O1["器官 1 (纠偏): 共享可训练低秩主干 W_shared + 局部3x6门控扩容 + 满员分裂"]
    O1 --> RAG["外部自编码 SQLite 海马体 (133万+真实语料, FTS5+3D几何双检)"]
    O1 --> O2["器官 2 (纠偏): 保序 RoPE + 零Softmax ReLU² 序列局部注意力 (主宾/量词/否定作用域绑定)"]
    RAG -->|"按需召回隐含常识/桥接证据"| O2
    O2 --> S2["System 2 (纠偏): 高维多层嵌套贝塞尔动框/动杆 (L0定框 -> L1实体约束动框 -> L2推理动杆)"]
    S2 --> Cone["双极有向闭包 T* / 形式约束求解器 (验证矛盾与逆否)"]
    Cone -->|"可验证闭环误差信号 (err > τ 才动!)"| Err{"误差死区门控 (err > τ ?)"}
    Err -->|"err <= τ: 零改动 (真结晶)"| Out["输出推理结论 + 证据链"]
    Err -->|"err > τ: 反向传播更新共享主干 + 弹调动框 + 冲突时+3D扩容"| O1
```

### 阶段 0：立好科学零假设与硬基线（杜绝任何自嗨）

在写第一行路线 2 新架构代码之前，先在 `hermitcrab_rs` 里固化 **3 条铁面无私的对照基线**：
1. **乱序零假设对照（Shuffled-Null Control）**：把输入句子的词序、分句顺序随机打乱，跑贝塞尔框架更新。任何声称“发现规律/结晶”的新指标，必须证明在真实语料上的**泛化损失 / 预测准确率**显著碾压乱序对照。
2. **LogiQA 2.0 纯 BM25 / 词重叠基线**：在 1,594 题盲测集上公布纯随机（25%）、纯 BM25、当前多层动框（29.11%）三条基线，后续每次改动必须严格同口径对比。
3. **133 万条检索横向基线（SQLite FTS5 vs HermitCrab）**：修完 `3x15` 满员自动分裂后，在固定评测集上对比 Recall@1 / MRR@10 / 延迟 / 体积，确保海马体底座本身硬实力过关。

### 阶段 1：纠偏器官 1 —— “共享可训练主干 + 误差死区保护 + 满员分裂”

破解“锁死随机投影桶不学习”与“全量微调会遗忘”的稳定性-可塑性困境：
- **双轨表征（共享抽象皮层 + 局部零冲突海马体）**：
  - **共享可训练核心投影** $W_{\text{shared}} \in \mathbb{R}^{d \times d}$（例如 $d = 64$ 或 $128$，仍可在纯 CPU Rust/SIMD 上毫秒级前向与反传）：所有词与短语首先穿过共享高维语义主干，**被迫在同一片有限高维空间内竞争与压缩**，从而真正萌发出跨领域的共享抽象（同义改写、上下位关系、因果模式）；
  - **局部动态 `3×6 → 3×9 → 3×15` 记忆空间**：挂载在共享表征之上负责精细事实定位与 V 型冲突隔离；一旦达到成员上限（如 36 个词）**立即封存并分裂新子空间**，彻底根治百万级串台与吞吐退化。
- **反遗忘不靠“永远不改旧权重”，而靠“双机制稳态”**：
  - 共享主干使用 **重放缓冲（从 SQLite 海马体毫秒抽样旧记忆锚点）+ 局部低秩弹性保护（仅对高误差方向更新）**，实测旧任务留存率而非空谈恒等式。

### 阶段 2：纠偏器官 2 —— “保序、辨角色的纯 CPU 零 Softmax `ReLU²` 序列注意力”

把丢掉的语序、主宾方向、量词与否定作用域彻底找回来：
- 取消“全句拍扁成无序词袋”的做法，保留完整 token 序列 $X = [x_1, x_2, \dots, x_L] \in \mathbb{R}^{L \times d}$；
- 引入 **RoPE（旋转位置编码）** —— 注意：RoPE 本身就是 **2D/3D 空间里的旋转群 $SO(2)/SO(3)$**，与寄居蟹的旋转几何基因天然统一！
- 执行 **2~4 层纯 CPU 零 Softmax 的 `ReLU²` 局部因果/双向 QK 注意力**：
  $$\mathrm{Attn}(Q, K, V) = \frac{\mathrm{ReLU}(Q K^\top / \sqrt{d})^2}{\|\mathrm{ReLU}(Q K^\top / \sqrt{d})^2\|_1 + \varepsilon} V$$
- **直接收益**：
  - 否定词“不/没/并非”通过相对位置旋转精确绑定到它紧跟的谓词槽位，不再污染整句；
  - “所有 A 都是 B” 与 “所有 B 都是 A” 在 RoPE 旋转后的不对称注意权重上产生完全不同的输出向量；
  - 多实体关系（甲/乙/丙/丁）能够在序列交互层内形成清晰的 `(实体, 角色, 属性)` 绑定状态。

### 阶段 3：纠偏 System 2 —— “高维误差驱动的多层贝塞尔动框 + 形式逻辑/实体约束求解”

1. **彻底移除 `1/t` 假冻结，改用纯误差驱动死区更新**：
   - 每个层级（L0 外定框、L1 中动框、L2 内动杆）维护可训练控制极点 $F_k \in S^{d-1}$；
   - **唯一更新条件**：当且仅当下游可验证任务损失（如正确选项与干扰项的间隔损失、或下一推理步预测误差）超过死区阈值 $\mathcal{L} > \tau_{\text{dead}}$ 时，才对命中的框架施加**与误差成正比的黎曼球面梯度更新**（恒定小步长 $\eta$，不再盲目 $1/t$ 归零！）；
   - 当一个框架在**未见验证集**上持续保持 $\mathcal{L} \le \tau_{\text{dead}}$、自然不再触发更新时，才是真正经受住检验的**客观规律结晶**。
2. **让多层动框工作在“高维序列绑定状态”上，而不是 6D 情感均值上**：
   - **L0 外层定框**：高维推理范式流形（演绎/加强/削弱/定义/约束求解）；
   - **L1 第 1 层动框**：由器官 2 序列注意力提取出的**保序前提极点、结论极点、多实体-属性槽位状态**构成；
   - **L2 第 2 层动框/动杆**：将候选选项与从 133 万条 SQLite 海马体召回的常识证据作为动极点滑入 L1，经 De Casteljau 球面插值生成内层动杆轨迹与切线，再与双极有向闭包 $T^*$（检验逆否/逆命题谬误）联合裁决。

### 阶段 4：落地“强误差驱动的可验证闭环自训练”（纯 CPU Rust 自动微分 / 解析梯度）

- **训练范式**：依然坚持纯 CPU Rust（可引入 `rayon` 多核并行吃满本地 24 核 CPU，比单核再快 10~15×！），采用 **流式在线小步长 + SQLite 经验回放**，拒绝盲目全量离线多 Epoch 覆盖旧记忆；
- **三大强误差监督信号（全部零作弊、可客观自动验证）**：
  1. **自监督序列预测误差（Next-Span / Masked-Clause Contrastive Loss）**：从 133 万条百科/维基/推理语料中，挖掉后半句或中间因果桥，强迫共享主干 + 器官 2 序列注意力 + 贝塞尔动杆去预测被遮挡的真实后续语义（错就反向传播，逼迫共享权重真正学会语言组合与因果抽象！）；
  2. **有监督形式推理对比间隔误差**：在 `LogiQA 2.0 train_zh.txt`（12,751 题）+ `chinese_reasoning_1.jsonl`（55,801 条推理链）上流式训练，严守 `dev_zh.txt` 调参、`test_zh.txt` 绝对盲测；
  3. **可验证代码 / 形式逻辑闭环自训练**：仅将通过双极闭包自洽性或可执行验证的推导路径固化进海马体与 `SO(3)` 桥。

---

## 五、清晰的阶段性里程碑验收标准（全硬指标）

| 里程碑 | 核心交付 | 硬验收标准（不达标不进入下一阶段） |
|---|---|---|
| **M0：科学对照组与底座止血** | 修复 `3x15` 满员分裂；实现 BM25 基线、SQLite FTS5 基线、乱序语料零假设检验 | ① 百万级吞吐稳态不崩、无 `刘邦→秦始皇` 串台；② 公开 FTS5 vs HermitCrab 真实检索 Recall@1/MRR@10；③ 乱序对照彻底揭穿旧 `1/t` 伪结晶 |
| **M1：保序 RoPE + 零 Softmax `ReLU²` 序列注意力 + 共享可训练主干（Rust 24核）** | 实现纯 Rust 共享高维主干（`d=64/128`）+ 2 层 RoPE `ReLU²` 序列注意力 + 解析反向传播 | ① 真实语料遮挡因果预测显著碾压乱序对照与词袋基线；② 精准区分“所有 A 是 B”与“所有 B 是 A”及否定作用域（100% 通过合成最小逻辑探针） |
| **M2：纯误差驱动高维多层贝塞尔动框 + LogiQA 2.0 冲刺** | 移除 `1/t` 冻结，把多层动框接到 M1 高维序列状态 + `LogiQA train` + `chinese_reasoning` 流式闭环训练 | ① `LogiQA 2.0` 未见测试集（1,594 题）**突破 `45% → 55%+`**（较当前 `29.11%` 实现质变跃升），并实测旧任务保留率 |
| **M3：多实体约束求解 + 常识海马体闭环冲击更高上限** | 结合 133 万条海马体精准隐含前提检索与多实体槽位约束推理 | 进一步向 `65% ~ 75%` 区间推进，并给出每类题型（演绎/削弱/加强/定义/约束排座）的诚实上限拆解 |

---

> **下一步执行建议**：按里程碑从 **M0 → M1** 扎实推进——先在纯 Rust 里把 **M0（乱序零假设检验 + BM25/FTS5 基线 + `3x15` 满员分裂）** 跑出铁证，立刻启动 **M1（纯 Rust 24 核可训练共享主干 + RoPE 零 Softmax `ReLU²` 序列注意力 + 误差驱动多层贝塞尔动框）**，把实现彻底拉回你的原始设计轨道。
