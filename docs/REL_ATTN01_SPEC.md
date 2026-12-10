# HermitCrab（寄居蟹）任务书：`REL-ATTN-01`
# 不割裂的多层关系词 `ReLU²` 注意力中枢（关系全遍历 → 主辅判权与压制 → 高阶关系向上折叠）
# 双试金石验收：`C25` 深度常识逻辑重测 + `C26` 无明示词语文主旨/思乡之情总结盲测

> **任务编号**：`REL-ATTN-01`（面向深层语义理解的核心认知引擎跃迁）  
> **前置基线**：本地 `HEAD` @ `3f02237`（`G6-03` 脱拐杖重构完成，`C24=20/20`，`98/98` 单测绿灯，1–5 年级冻结漂移 `0.0000000000`；同时 `C25` X 光体检以 `12/24` 如实暴露了单层句式与无向词袋共现的 4 大硬伤：`发高烧→用冷水泼头`、`过马路→闭眼冲过去`、`铁棒vs木棒→木棒`、`春发秋落→冬发夏落`、`绿植关黑柜→拒答`）  
> **核心架构洞察（用户亲定第一性原理）**：  
> - **Transformer 的割裂根源**：不分客观词与关系词，上来对所有词元算点积、再把关注分加权平均 $V$ 搅成黑盒向量糊糊，强指望下一层从糊糊里重新猜出抽象关系；  
> - **寄居蟹的「不割裂」多层关系词注意力**：  
>   1. **客观词**留在冻结海马体（器官 1）与物理/情感感官（器官 2/3）中，绝不搅成黑盒向量，只负责**点亮全部共存的关系节点**并供最终海马体展开说话；  
>   2. **注意力只跑在「关系词 × 关系词」的小空间里（零 Softmax `ReLU²`）**：  
>      - **Layer 1（关系全遍历）**：不再只抓单一浅层句式，而是把整段文本中共存的全部关系节点 $\{r_1, \dots, r_m\}$ 全部遍历点亮；  
>      - **Layer 2（主辅判权与压制）**：在关系节点之间运行多层 `ReLU²` 协同强化与冲突压制注意力，白盒评判**谁是主关系（Primary）、谁是辅关系（Auxiliary）、谁被更高优先关系压制（Suppressed）**（例如 `生理病症→就医` 压制浅层的 `发烫↔冷水` 机械物理对冲！）；  
>      - **Layer 3（高阶关系向上折叠）**：将胜出的主关系沿其冻结 3D 关系坐标复合/贝塞尔收束，向上折叠落入高阶抽象关系（逻辑复合如 `必要条件 × 缺失否定 → 条件违背`；语文主旨如 `空间远离 × 故土归属 × 眷恋惆怅 → 思乡之情`），与 `REL-UNFOLD-01` 向下展开完全对称！  
> **执行对象**：Hermes（必须无条件遵守仓库根目录 `AGENTS.md`）

---

## 一、铁律红线（绝对禁止越界）

1. **严禁篡改封存考卷与冻结记忆**：
   - `school_grade4/causal_rooms.rs`、`school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade5/exam.rs` `git diff` 严格 **0 字节**；
   - `school_grade6/exam.rs` 中已封存的 **`C20 / C21 / C22a / C22b / C23 / C24 / C25` 全部既有题目 0 删除 / 0 篡改**（仅允许在末尾只追加新增的 `C26` 语文主旨盲测集！）；
   - 严禁触碰 C3 成人封存盲测集；
   - 1–5 年级全部 `27,185` 间旧器官 1 房及冻结参数最大位漂移严格 **`0.0000000000`**，既有 `C20..C24` 及 `[Grade 5]` / `[Grade 6]` 毕业达标零退化。
2. **严禁作弊与无明示词硬锁**：
   - **禁止为 `C25` 或 `C26` 写死考题答案表或关键词作弊表**；
   - **`C26` 无明示词硬锁**：`C26` 全部 18 篇语文阅读短文正文中**绝对禁止出现其对应标准主旨的标签原词**（例如考“思乡之情”的正文 0 出现 `思乡 / 乡愁 / 想家 / 思念故乡`；考“托物言志”的正文 0 出现 `托物 / 言志 / 坚韧 / 品格 / 赞美`；考“愧疚与自我反省”的正文 0 出现 `愧疚 / 后悔 / 自责 / 反省`），必须新增单元测试 `c26_passages_contain_zero_answer_label_leaks` 代码硬断言！
   - 扩展 `g6_curriculum_has_zero_overlap_with_sealed_exam`：硬锁 `REL-ATTN-01` 的独立关系训练课程与 `C25 / C26` 全部题目、正文、选项、人物名 **严格 0 重叠**；
   - `MultiLayerRelationAttention` 中全部抽象关系节点的 3D 坐标学完/初始化冻结后，在多层注意力、折叠与验证过程中 **`max_flipped_bits == 0`**；
   - 全部新增可微参数（Layer 2 关系协同/压制 QK 权重 + Layer 3 高阶折叠权重）必须提供手写解析梯度与中心有限差分校验（**`< 1e-7`**），并接入 `test-grade6` 启动门禁！
3. **彻底砍死“纯词袋高分硬蒙”**：
   - 在 `commonsense_audit.rs`（`C25`）与 `C26` 中，当 Layer 1–3 遍历不出任何显著主关系支撑、或遇到未见证外星词时，**必须诚实拒答**，严禁退回器官 1 纯词袋共现硬选出 `闭眼冲过去 / 灶台 / 冰块 / 用冷水泼头` 这类荒谬错误！

---

## 二、核心引擎规格：新建 `hermitcrab_rs/src/school_grade6/relation_attention.rs`

构建可复用的通用多层关系词注意力中枢 `MultiLayerRelationAttention`（零 Softmax、零黑盒 V-soup、纯 CPU 毫秒级）：

### 2.1 抽象关系词典与冻结 3D 关系坐标（只管关系词，绝不混入客观词！）
定义跨领域通用的抽象关系节点集 `RelationKind`（每个节点拥有固定冻结的单位 3D 坐标 $p_r \in \mathbb{R}^3$，严禁在推理或注意力中篡改 $p_r$）：
1. **逻辑与结构类关系**：
   - `RequiredCondition`（必要条件：`X` 需要/离不开 `P`）
   - `MissingNegation`（缺失/否定/反极性状态：无/缺少/漆黑/反条件）
   - `ComparativeGt`（定向比较：`A` 比 `B` 更 `P`，带严格方向性）
   - `PairedBinding`（成对有序绑定：`(K1→V1, K2→V2)`）
   - `ConditionContradiction`（前提与环境冲突）
2. **物理与生活功能类关系**（直接对接只读 `PHYS-02`、`MisconceptionGuard`、`WorldStateOrgan` 与器官 1 海马体，不另起炉灶重复硬编码！）：
   - `PhysicalThermal` / `PhysicalWet` / `PhysicalLight` / `PhysicalForce`（4 维物理势作用）
   - `PhaseStateChange`（物质三态变化：凝固/融化/汽化蒸发）
   - `BiologicalNeed`（生命体征与生物存活需求）
   - `HealthMedical`（人体病症与医疗照顾需求）
   - `SafetyHazard`（安全禁忌与生命/财产风险）
   - `FunctionalAffordance`（日常物品-场所-季节功能匹配）
3. **语篇意象与情感类关系**（直接对接只读器官 1 海马体意象锚点 + 冻结器官 3 `PureSensoryOrgan3` 情感极性！）：
   - `SpatialDistanceAway`（远离/他乡/客居/漂泊/归途空间距）
   - `HomeKinshipAnchor`（故乡/老屋/故土/亲人/母爱/童年意象锚点）
   - `ObjectTenacity`（植物/景物对抗风雪/逆境挺立不屈）
   - `SelflessDedication`（默默辛劳/照料他人/不计回报行为）
   - `NatureSceneProjection`（纯写景渲染与情景交融）
   - `MistakeRemorse`（失误/伤害他人/迟疑后的自我审视）
   - `AffectWarmth` / `AffectMelancholy` / `AffectAdmire` / `AffectGuilt`（由冻结器官 3 驱动的情感基调关系节点）

### 2.2 三层不割裂的关系注意力流水线
1. **Layer 1：关系全遍历（`traverse_relations`）**
   - 给定文本与只读器官（器官 1 海马体 + `PHYS-02` + 器官 3 + `WorldStateOrgan`），**遍历检测所有共存的活跃关系**，输出 `Vec<ActiveRelation>`（含 `kind`, `coord: Point`, `activation: f64`, `polarity: f64`, `evidence: String`）。
   - 特别要求：
     - 从文本和冻结课本海马体中提取定向比较（`A 比 B 更...`）、必要条件（`需要 / 离不开 / 低于...才...`）与成对结构（`...时..., ...时...`），**绝不退化为无方向词袋**；
     - 允许同句同时点亮多条互相竞争的关系（例如 `发高烧发烫 + 用冷水泼头` 同时点亮 `PhysicalThermal`、`HealthMedical` 与 `SafetyHazard`！）。
2. **Layer 2：关系词 × 关系词 零 Softmax `ReLU²` 主辅判权与压制（`attend_relations`）**
   - 用独立的关系交互课程（纯抽象关系组合监督，**0 考题文本重叠！**）通过手写解析梯度训练 2 轮可微的 `ReLU²` 协同矩阵 $Q^+, K^+$ 与压制矩阵 $Q^-, K^-$（中心有限差分 `< 1e-7`）：
     - 每一轮更新只调整各关系的**主辅显著度权重 $a_i^{(l)}$**（绝不破坏或篡改冻结的 3D 关系坐标 $p_i$！）：
       $$a_i^{(l+1)} = \text{clamp}\!\left(a_i^{(l)} + \eta_+\sum_{j \neq i}\text{ReLU}^2(\langle q_i^+, k_j^+\rangle)\,a_j^{(l)} - \eta_-\sum_{j \neq i}\text{ReLU}^2(\langle q_i^-, k_j^-\rangle)\,a_j^{(l)},\; 0,\; 2\right)$$
     - 自动将活跃关系划分为三档并白盒打印：**`Primary`（主关系） / `Auxiliary`（辅关系） / `Suppressed`（被压制关系）**；
     - 验证核心动力学：
       - `HealthMedical` + `SafetyHazard` 自动压制 `PhysicalThermal`（杜绝 `发高烧→用冷水泼头`）；
       - `SafetyHazard` 压制无安全支撑的表面共现（杜绝 `过马路→闭眼冲过去`）；
       - `RequiredCondition` 与 `MissingNegation / Contradiction` 互相协同升为主关系！
3. **Layer 3：主关系向上折叠成高阶抽象结论 / 语文主旨（`fold_higher_relations`）**
   - 将 Layer 2 胜出的主/辅关系加权合成高阶 3D 语义轨迹（基于冻结 3D 关系坐标 $p_r$ 与主辅权重 $a_r^{(2)}$），通过可微 `ReLU²` 高阶折叠头（解析梯度 `< 1e-7`）收束为：
     - **逻辑裁决高阶态**：`ConditionViolated`（必要条件违背 → 否）、`HazardBlocked`（安全禁忌否决）、`DirectionalCompare`（定向比较胜出）、`PairedOrderValid`（成对绑定匹配）、`InsufficientPrimary`（无显著主关系 → **诚实拒答**）；
     - **6 大语文中心思想/思想感情高阶态（`LiteraryTheme`）**：
       1. `思乡之情`（`SpatialDistanceAway × HomeKinshipAnchor × AffectMelancholy/Warmth`）
       2. `亲情温暖与感恩`（`HomeKinshipAnchor × SelflessDedication × AffectWarmth`）
       3. `赞美默默奉献`（`SelflessDedication × AffectAdmire`）
       4. `托物言志`（`ObjectTenacity × AffectAdmire`）
       5. `借景抒情`（`NatureSceneProjection × AffectMelancholy/Warmth`）
       6. `愧疚与自我反省`（`MistakeRemorse × AffectGuilt`）
   - 接入只读 **`HabitChunkAssembler`**（海马体短句拼装器）：根据折叠出的高阶主旨与主关系，从 36,140 间海马体房中检索高共振真实短句见证，拼出白盒可读总结！

---

## 三、双试金石验收规格（`C25` 重测 + `C26` 新增）

### 试金石 1：用 `MultiLayerRelationAttention` 升级 `C25` 推理（原 24 题 0 字节改动！）
- 重构 `hermitcrab_rs/src/school_grade6/commonsense_audit.rs`：
  - **彻底取消“无结构证据时退回纯词袋共现硬选最高分”的逻辑！** 改为通过 `MultiLayerRelationAttention` 遍历问题与各选项的共存关系 → Layer 2 主辅压制 → Layer 3 高阶复合裁决（必要条件逆推、定向比较、成对绑定、安全与医疗主关系压制）；无主关系或含外星词则严格诚实拒答；
  - 针对 `G6-03` 暴露的小学缺课短板（如缺少日常起居/生活安全基础常识文本），允许在只读独立常识知识库中补充**通用的小学日常健康/安全/生活基础短句**（**严禁包含 `C25` 24 题原句或考题专有选项表述**，由反泄漏单测硬锁 0 重叠，绝不修改已冻结的 1–6 年级 36,140 间课本房！）；
  - **透明目标与审计**：
    - `C25` 外星拒答保持 **`2/2`**；
    - 荒谬词袋错选（`闭眼冲过去 / 用冷水泼头 / 灶台 / 冰块 / 生锈氧化 / 木棒 / 冬发夏落`）大幅清除；
    - `C25` 已作答准确率 **`≥ 90%`**，总分由 `12/24` 显著跃升（目标 **`≥ 18/24`**，未覆盖的诚实拒答，绝不造假！）。

### 试金石 2：新增 `C26` 无明示词语文阅读中心思想与思想感情盲测（18 题，只追加到 `school_grade6/exam.rs` 末尾！）
- 18 篇小学高年级/初一水平原创短文（每类 3 篇 × 6 大主旨 = 18 篇，每篇 60–140 字，含具体写景、细节动作、时空远近与情感流露）；
- **铁律**：每篇正文通过代码单测 `c26_passages_contain_zero_answer_label_leaks` 严格校验 **0 出现其答案主旨原词**，且与 `curriculum.rs` 人物/句子/意象组合 **0 重叠**；
- 要求每题打印完整白盒链路：
  - `[C26 #01] primary_rels=[SpatialDistanceAway(0.91), HomeKinshipAnchor(0.84), AffectMelancholy(0.76)] suppressed=[...] -> folded=「思乡之情」 expected=「思乡之情」 | hippo_summary=「...」 (witness_rooms=[...])`
- 验收目标：**`C26 >= 15/18 (≥ 83%)`**，全部关系坐标 **`max_flipped_bits == 0`**。

---

## 四、单元测试与全部 7 条 Release 验收命令

### 1. 必补单元测试（放在 `relation_attention.rs` 与 `school_grade6/mod.rs`）
1. **`relation_attention_gradient_matches_finite_difference`**：Layer 2 协同/压制注意力与 Layer 3 高阶折叠头中心有限差分梯度最大误差 **`< 1e-7`**；
2. **`relation_attention_primary_suppresses_shallow_and_preserves_frozen_coords`**：验证同时点亮 `HealthMedical + SafetyHazard + PhysicalThermal` 时，Layer 2 自动将 `HealthMedical` 升为主关系并压制 `PhysicalThermal`；同时点亮 `RequiredCondition + MissingNegation` 时 Layer 3 折叠出 `ConditionViolated`；全程抽象关系 3D 坐标 **`max_flipped_bits == 0`**；
3. **`c26_passages_contain_zero_answer_label_leaks`**：硬断言 `C26` 全部 18 篇语文短文正文 **0 出现其对应主旨答案原词**；
4. 扩展 **`g6_curriculum_has_zero_overlap_with_sealed_exam`**：硬锁 `REL-ATTN-01` 独立课程与 `C25 / C26` 全部题目、正文、人物名 **严格 0 重叠**。

### 2. 必跑全部 7 条 Release 验收命令（全部退出 `0`）

```bash
cargo build --release --manifest-path hermitcrab_rs/Cargo.toml
cargo test --release --manifest-path hermitcrab_rs/Cargo.toml
./hermitcrab_rs/target/release/hermitcrab_rs test-grade4
./hermitcrab_rs/target/release/hermitcrab_rs test-domain-mining
./hermitcrab_rs/target/release/hermitcrab_rs test-self-review
./hermitcrab_rs/target/release/hermitcrab_rs test-grade5
./hermitcrab_rs/target/release/hermitcrab_rs test-grade6
```

### 3. 交付核对清单
- [ ] 四份旧冻结文件 `git diff` 严格 **0 字节**；`school_grade6/exam.rs` 原有 `C20..C25` **0 删除 / 0 篡改**（仅末尾只追加 `C26`）；未碰 C3 封存盲测；
- [ ] 全部解析梯度 `< 1e-7`；`MultiLayerRelationAttention` 抽象关系坐标 `max_flipped_bits == 0`；
- [ ] `C25` 已作答准确率显著跃升且彻底消除荒谬词袋乱蒙（外星 `2/2` 拒答）；`C26` 无明示词语文主旨折叠 **`≥ 15/18`**；
- [ ] 1–5 年级全部 `27,185` 间旧器官 1 房与冻结参数漂移严格 **`0.0000000000`**，既有 `C20..C24` 及 `[Grade 5]` / `[Grade 6]` 毕业达标全绿；
- [ ] 在 `docs/HERMITCRAB_V3_TEACHER_HANDOFF.md` 末尾追加 `### 12.4 REL-ATTN-01`（并同步更新 `docs/ELEMENTARY_GRADUATION_REPORT.md` 末尾的 `C25` 前后对比与 `C26` 语文主旨折叠实测样例），100% 如实记录成效与剩余局限；
- [ ] 仅本地 `git commit`（不提交 `.quickagent/`、`.codex-workspace-mcp/`、`data/`，**暂不 `git push`**）。
