# HermitCrab（寄居蟹）任务书：`G6-01` 六年级开学
# 保留错误记忆的物理自省辨错 + 分数比例/圆与百分数 `SO(3)` + 潜台词双轨理解

> **任务编号**：`G6-01`（小学六年级开学与全科引擎搭建，向小学毕业冲刺）  
> **前置基线**：本地 `HEAD` @ `a11f972`（小学五年级已正式全科毕业：`[Grade 5] course targets met`；Release 单测 `87/87`；`C14b=16/20`、`C17=11/12`、`C18a=18/20`、`C18b=14/16`、`C19a=16/16`、`C19b=14/14`、`C19c=15/16`、`HIPPO-GEN-02` `half_stitch=40/61`、1–4 年级及 27,185 间器官 1 房冻结漂移 `0.0000000000`）  
> **核心哲学（用户亲定架构原则）**：  
> 1. **允许脑子里存在错误信息，但必须做到“知道这是错误”**：严禁删除或篡改已冻结的四年级 `ELEMENTARY_PHYSICS` 历史示范（其中保留着早年老师误写的 `"阳光/吹干/露珠"`、`"热风/晒干/露珠"`、`"阳光/烤干/衣服"`），冻结记忆 **1 比特不动**；模型必须依靠高阶物理感官前置条件校验，独立识别出它们错在哪个物理轴，将它们记入只读「谬误隔离本（Errata Quarantine）」，说话时不再当真事实输出，而是明确指出错误原因！  
> 2. **潜台词的本质是“表面一套描述 ↔ 另一份描述/语境事实的映射（描述的描述）”**：用双轨贝塞尔轨迹（表层陈述轨 vs 语境事实/动作轨）显式建模字面直述、委婉反语与动作暗含意图，绝不靠关键词白名单作弊！  
> **执行对象**：Hermes（必须无条件遵守仓库根目录 `AGENTS.md`）

---

## 一、铁律红线（绝对禁止越界）

1. **严格零遗忘与历史冻结**：
   - **绝对不修改** `school_grade4/causal_rooms.rs` 中的 `ELEMENTARY_PHYSICS` 及原 1–5 年级任何冻结参数与封存考卷（`school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade5/exam.rs` `git diff` 严格 **0 字节**）；
   - 六年级课本仅允许以**只追加（append-only）**方式写入器官 1 海马体；追加后，1–5 年级全部 `27,185` 间旧房及倒排前缀、原 11 层 / 16 胞 / 7 `SO(3)` / 23 旧物理房、五年级冻结曲线/方程/数学路由的最大 IEEE-754 位漂移必须严格 **`0.0000000000`**；
   - 原 1–5 年级全部 6 条验收命令零退化，严禁触碰 C3 成人封存盲测集。
2. **严禁作弊（贯穿全部 4 个六年级模块）**：
   - `MisconceptionGuard` 严禁手写 `"阳光不能吹干"` / `"热风不能晒干"` 字符串规则，必须由多轴物理前置条件（冷热/水湿/光源/施力 4 轴）自然检出；
   - `RatioSO3` / `C22a` / `C22b` 严禁直接用 Rust 原生乘除法代替算盘算最终答案，所有分数约分、比例缩放、百分数及圆周几何计算必须经过 `SO(3)` 几何算盘正算 + 逆验闭环；
   - `SubtextDualTrack` 严禁写死潜台词句式映射表，必须新增 `g6_curriculum_has_zero_overlap_with_sealed_exam` 反泄漏单测，硬断言六年级独立课程与六年级封存卷 `school_grade6/exam.rs` 的人物名、整句、题干、谬误三元组 **严格 0 重叠**；
   - 所有新增可微模块必须提供手写解析梯度 + 中心有限差分校验（`< 1e-7`），并在 `test-grade6` 启动时强门禁。
3. **诚实汇报红线**：
   - 本轮 `G6-01` 为六年级开学首轮建制与摸底，**绝不允许为追求首轮就过毕业线而放宽门禁或拿考卷调参**；无论首轮哪些科目达标、哪些尚未达标，均须 100% 如实记录。

---

## 二、子任务 1：拉取 6 本官方六年级原生文字层课本 + `C20` 课本精排

1. **课本来源（与五年级同源、同版本校验标准）**：
   - 从 `https://raw.githubusercontent.com/TapXWorld/ChinaTextbook/e2b3f62213c77bb8c33c5be355f97625ea1b8b61/...` 下载 6 本官方六年级 PDF 到 `data/china_textbook/`，用 `pdftotext` 提取原生文字层并写 `.source`（版本号 + 精确 GitHub Raw URL）：
     - `yw_g6_1` / `yw_g6_2`（统编版 语文六年级上/下册）
     - `math_g6_1` / `math_g6_2`（人教版 数学六年级上/下册）
     - `sci_g6_1` / `sci_g6_2`（原生文字层 科学六年级上/下册，如大象社版/人教鄂教版/教科版，凡汉字数 `< 1000` 的扫描版立即换原生文字版）
   - 严禁把 `data/` 加入 `git` 追踪。
2. **只追加学习与 `C20` 盲测**：
   - 在 `hermitcrab_rs/src/school_grade6/` 下新建六年级模块（`mod.rs`, `exam.rs`, `curriculum.rs`, `misconception.rs`, `ratio_so3.rs`, `math_g6.rs`, `subtext.rs`），并在 `main.rs` 注册 CLI 命令 `test-grade6`（支持 `--curriculum-only`）；
   - 将 6 本六年级课本只追加进冻结的 1–5 年级器官 1（`27,185 → 27,185 + N` 间房），用 `MemoryPrefix` 验证 1–5 年级前缀 **0 位漂移** 且 1–5 年级按前缀复考 R@3 无退化；
   - 在 `school_grade6/exam.rs` 编写封存 **`C20` 六年级课本精排题**（6 本书 × 2 题 = 12 题，毕业线 `local R@3 >= 90%` 即 `>= 11/12`）。

---

## 三、子任务 2：`MisconceptionGuard` 保留错误记忆的物理自省辨错（`C21`）

新建 `hermitcrab_rs/src/school_grade6/misconception.rs`，在**完全不修改四年级冻结 `ELEMENTARY_PHYSICS` 和旧房 1 比特**的前提下，让模型具备「识别脑中已有错误记忆并说明原因」的能力：

### 2.1 多轴物理动作前置条件向量 $r_v \in \mathbb{R}^4$（零手写实体规则）
- 依托已有 `PHYS-02`（`PhysicalSensoryOrgan` 4 轴：`0=冷热势, 1=水湿势, 2=光源势, 3=施力轻重势`），为动作动词建立**前置多轴需求检定器**：
  1. **动作构成与语料见证学习**：一个动作在物理世界生效不仅要看结果，还要求施事端具备该动作依赖的**物理通道前置条件**（例如通过只读课本/科学语料中动词自身的感官共现分布，或拆解双字复合动词的前缀动作素在 4 轴上的观测分布——如“吹-”落在施力风力轴、“晒-/照-”落在光源+热轴、“烤-/烘-/烧-”落在高热轴、“淋-/洒-/浇-”落在水湿轴，**完全由 `PhysicalSensoryOrgan` 与只读语料词素共现自然统计，严禁手写实体名词表！**）；
  2. **三类错误独立判定（返回结构化 `MisconceptionVerdict`）**：
     - **`Valid`**：施事端满足该动作的全部必要物理轴前置条件，且与受事端满足主动源极物理势差方向；
     - **`MissingPrecondition { axis, required_sign, actual }`**：施事端在动作所需的物理轴上缺少对应势能（例如 `阳光` 有光源势但施力轴 `0.0`，执行需要施力轴的 `吹干` → 检出「缺少施力轻重势」；`热风` 有风/热势但光源轴 `0.0`，执行需要光源轴的 `晒干` → 检出「缺少光源势」；`阳光` 缺少明火高热烘烤特征或高热/光轴不匹配时如实给出观测结果！）；
     - **`RoleInverted { axis }`**：施受方向反置（如 `露珠晒干太阳`、`花瓣吹落大风`、`大地照亮阳光`）；
     - **`NoActiveSource / Unattested`**：跨轴荒谬或外星词（如 `火炉吹散衣服`、`水滴烘干书页`、`玻璃凝结月光`、`琼玛/菲索拉/格涅鲁`）。
  3. **可微门禁打分头 + 解析梯度校验 `< 1e-7`**。

### 2.2 历史记忆只读自省与「谬误隔离本（Errata Quarantine）」
- 对继承自四年级 `ELEMENTARY_PHYSICS` 的全部绑定做只读物理自省扫描（**不改原数组、不改 `RelationRegister` 冻结坐标，`max_flipped_bits == 0`**）：
  - 打印 `[G6 Errata] quarantined=... / total=...`，逐条列出被模型自己揪出来的历史错误记忆（重点核验 **`阳光/吹干/露珠`**、**`热风/晒干/露珠`** 等是否被模型独立识别并说出缺失的物理轴，同时验证真常识如 `太阳/晒干/衣服`、`热风/吹干/露珠`、`太阳/照亮/大地`、`大风/吹落/树叶` 未被误杀！）；
  - 将只读 `MisconceptionGuard` 接入六年级海马体拼装展示链路：
    - 合法真记忆 → 正常用 `HabitChunkAssembler` 拼出自然句；
    - 被隔离的错误记忆 → **拒绝当作真事实拼出**，改为输出白盒纠错报告（例：`[G6 Errata Guard] rejected 「阳光/吹干/露珠」: 缺少施力轻重势 (actor_phi=..., required_axis=施力轻重势)`），并展示拦截前后多步海马体链的洁净度对比！
- **封存盲测 `C21`（16 题，放在 `school_grade6/exam.rs`）**：
  - 8 道物理合理正例 + 8 道谬误负例（涵盖前置条件缺失、施受倒置、跨轴荒谬），与独立示范 0 重叠；毕业目标 `>= 14/16 (87.5%)` 且三大经典荒谬陷阱 + 外星词 100% 拒答。

---

## 四、子任务 3：六年级数学 `SO(3)` 算盘（`C22a` 分数乘除与比例 + `C22b` 圆与百分数综合应用题）

### 3.1 `RatioSO3`（`school_grade6/ratio_so3.rs` + `C22a` 16 题）
- 延续 `CakeFractionSO3` / `DecimalSO3` / `EquationSO3` 的纯几何相位算盘路线（严禁原生算术直接出答案）：
  - 在二维双轴 `SO(3)` 旋转状态 `(R_num, R_den)` 上实现：
    1. **分数乘法与分数除法（倒数轴交换 + 双轴相位复合）**；
    2. **最简整数比化简（几何公因子步进约分 + 正算逆验闭环）**；
    3. **比例方程求解**（$a : b = c : x$、$x : b = c : d$，经 `SO(3)` 交叉相位守恒与逆旋转求解，并做前向代入闭环检验）；
  - 含手写解析梯度路由头（`gradient_error() < 1e-7`）；
  - **封存盲测 `C22a`（16 题）**：含纯符号分数乘除（4 题）、比与比例方程（4 题）、中文分数/按比分配题（8 题）；毕业目标 `>= 15/16 (≥ 90%)` 且纯符号 `8/8`。

### 3.2 `MathG6`（`school_grade6/math_g6.rs` + `C22b` 16 题）
- 面向六年级核心应用题（**百分数增减/折扣/成数、圆的周长 $C = 2\pi r$ 与面积 $S = \pi r^2$（课本标准 $\pi = 3.14$）、以及 3–4 步跨概念综合组合题**）：
  - 复用冻结 `DecimalSO3` + `RatioSO3` 做全部运算与正算/逆验闭环剪枝；
  - 延续五年级零样本泛化纪律：**训练课程严格禁止包含 4 数/跨概念终极组合实例**，留出 3–4 道零样本新组合题放入封存 `C22b` 检验真实多步组合泛化能力；
  - 含手写解析梯度路由头（`gradient_error() < 1e-7`）；
  - **封存盲测 `C22b`（16 题，含 `>= 3` 道零样本新组合题）**；毕业目标 `>= 14/16 (≥ 85%)`。

---

## 五、子任务 4：`SubtextDualTrack` 六年级潜台词与“描述的描述”双轨理解（`C23`）

新建 `hermitcrab_rs/src/school_grade6/subtext.rs`，落地用户关于潜台词的几何直觉：

1. **双轨贝塞尔表征（零 Softmax、零关键词作弊）**：
   - **表层陈述轨（Surface Track）**：人物口头说出的话或字面评价（经 `EventEncoder` + 冻结器官 3 `PureSensoryOrgan3` 投影到 3D 态空间）；
   - **语境事实/动作轨（Context-Action Track）**：客观环境状态、实际动作与结果（结合只读器官 1 海马体与 `EventEncoder` 投影）；
   - **双轨几何关系（“表面一套描述 ↔ 另一份描述的映射”）**：
     - **同向共振**（`dot3(surface, context) > 0`）：字面直述；
     - **反差张力**（`dot3(surface, context) < 0`）：反语 / 客套 / 委婉拒绝 / 口是心非（如嘴上说“没事/挺好”，行动却默默收拾残局或皱眉躲开）；
     - **隐含动作映射**（“描述的描述”：无口头明说，但多步动作轨的贝塞尔终点指向特定态度/意图，如主动让出资源、默默承担不便 → 隐含关心/体谅/敷衍/推诿）；
   - 送入可冻结增长的局部 `ReLU²` 3D 胞打分头（`gradient_error() < 1e-7`），仅用完全独立的 `SUBTEXT_CURRICULUM` 与 `SUBTEXT_DEV` 训练和标定阈值，严禁碰 `exam::SUBTEXT`。
2. **接入只读海马体短句解释（白盒展示）**：
   - 对 `C23` 中的代表性样本，调用只读 `HippocampalHabitBank` 召回与推断意图高共振的课本短句见证并打印白盒解释日志（零硬编码解释模板）。
3. **封存盲测 `C23`（20 题：10 段六年级水平短文 × 正/反隐含意图各 1 问，覆盖字面直述、委婉拒绝/反语、动作隐含意图三类）**；毕业目标 `>= 17/20 (≥ 85%)`。

---

## 六、单元测试、反泄漏审计与全套 7 条验收命令

### 1. 必写单元测试（放在 `school_grade6/` 各子模块）
1. **`g6_curriculum_has_zero_overlap_with_sealed_exam`**：硬断言六年级所有独立课程（`misconception / ratio / math_g6 / subtext`）与 `school_grade6/exam.rs` 的人物名、整句、题干、谬误三元组 **严格 0 重叠**；
2. **`misconception_guard_catches_historical_errata_without_mutating_grade4`**：验证在不修改四年级冻结数据 1 比特的前提下，独立检出 `"阳光/吹干/露珠"`（缺施力势）与 `"热风/晒干/露珠"`（缺光源势），同时放行 `"太阳/晒干/衣服"`、`"热风/吹干/露珠"`、`"太阳/照亮/大地"`，并拒绝三大荒谬陷阱与外星词；
3. **`ratio_so3_closure_and_zero_native_shortcut`**：验证分数乘除、最简比、比例方程的 `SO(3)` 正算与逆验闭环及解析梯度 `< 1e-7`；
4. **`subtext_dual_track_separates_literal_irony_and_action_implication`**：验证表层轨与语境轨反差（反语/委婉拒绝）与同向直述在 3D 几何上的可分性，且只读推理 0 写入、解析梯度 `< 1e-7`；
5. **`grade6_append_only_preserves_grade1_to_5_prefix_bits`**：验证追加六年级 6 本课本后，1–5 年级全部 `27,185` 间旧房及倒排前缀 IEEE-754 位漂移严格 **`0.0000000000`**。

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
- [ ] `school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade4/causal_rooms.rs`、`school_grade5/exam.rs` `git diff` 严格 **0 字节**；未触碰 C3 封存盲测；
- [ ] 6 本六年级官方原生文字层 PDF 均已校验 `>= 1000` 汉字与 `.source` 溯源（且不提交 `data/`）；
- [ ] 全部新增与原有解析梯度 `< 1e-7`；反泄漏单测与全量 Release 单测 100% 绿灯；
- [ ] 1–5 年级既有全套科目 0 退化，`[Grade 5] course targets met` 保持通过，全脑冻结漂移严格 **`0.0000000000`**；
- [ ] 在 `docs/HERMITCRAB_V3_TEACHER_HANDOFF.md` 末尾追加 `### 12.1 G6-01`，100% 如实记录六年级 6 本课本统计、`C20 / C21 / C22a / C22b / C23` 首轮实测成绩、被揪出的历史谬误清单与剩余局限；
- [ ] 仅本地 `git commit`（不提交 `.quickagent/`、`.codex-workspace-mcp/`、`data/`，**暂不 `git push`**）。
