# HermitCrab（寄居蟹）任务书：`HIPPO-GEN-01` 海马体短句习惯拼装生成器

> **任务编号**：`HIPPO-GEN-01`（承接 `REL-UNFOLD-01` 的可逆关系展开 + `PHYS-01b` 绿色基线 `f88d123`）  
> **前置基线**：本地 `HEAD` @ `f88d123`（Release 单测 `74/74`、6 条标准命令全部退出 `0`、`REL-UNFOLD-01` 已实现关系词 0 位翻转 `61/61` 展开、1–4 年级全脑冻结漂移 `0.0000000000`）  
> **核心理念来源（用户架构直觉）**：  
> 1. **上层思考链**：抽象关系词坐标决定贝塞尔曲线（绝不反过来微调关系词坐标），思考链是在已有的关系词中串联闭环线，再把关系词展开为具体词锚点；  
> 2. **底层海马体生成**：答案生成**不是**传统 Transformer 的逐 token 自回归预测，而是**记忆习惯驱动的短句块拼装（Chunk-Based Hippocampal Assembly）**——一个主要锚词带着它在海马体（器官 1）中习得的习惯短句块，经局部 `ReLU²` 注意力筛选、边界嵌合与闭环回读自检，快速拼凑成自然流畅的句子。  
> **执行对象**：外部执行 AI（必须无条件遵守仓库根目录 `AGENTS.md`）

---

## 一、现状诊断：为什么 `REL-UNFOLD-01` 还缺最后一块拼图？

打开 `hermitcrab_rs/src/school_grade5/relation_unfold.rs` 第 213–214 行，可以看到目前关系展开后的“说话”只是占位的硬编码模板：

```rust
let [actor, verb, patient] = binding.words.map(|i| self.words[i].text.as_str());
Some((binding, format!("{actor}把{patient}{verb}了")))
```

这带来三个硬伤：
1. **死模板不是学习**：无论什么动词都硬套 `"{actor}把{patient}{verb}了"`，导致单元测试第 516 行甚至输出了 `"小舟把渔网载着了"` 这种不符合中文自然习惯的病句；
2. **割裂了器官 1 海马体**：寄居蟹脑子里已经完整存着 1–5 年级官方课本 **27,185 间海马体记忆房** + 科学/常识只读语料，里面天然富含真实中文的短句习惯块，却在生成回答时完全没有动用；
3. **只能吐单句，无法拼多步思考链**：当上层贝塞尔关系链走过 2–3 个连续节点（或围绕一个主题展开多个侧面）时，缺乏“主锚词携带惯用短句块 → 边界去重嵌合 → 闭环回读自检”的统一生成器官。

---

## 二、铁律红线（绝对禁止越界）

1. **严禁手写任何句子拼接模板**：
   - `hippo_generator.rs` 与 `relation_unfold.rs` 中**禁止出现硬编码句式模板**（例如禁止手写 `format!("{a}把{b}{v}了")`、`"因为{x}，所以{y}"`、`"{a}导致{b}"`、动词→句式手工映射表等）；
   - 所有用于拼装的短句块（Habit Chunk）与槽位习惯架（Habit Frame）**必须 100% 从只读语料（器官 1 海马体 + 已授权本地科学/常识只读语料）自动挖掘出来，并强制记录来源房号 `witness_room` 与语料支持度**。
2. **严禁逐 token 自回归 / Softmax 语言模型**：
   - 不做词表级 Softmax 采样，不做自回归逐字/逐词预测；最小生成单位是**锚词携带的海马体习惯短句块（Habit Chunk）**，局部竞争打分仅使用**零 Softmax 的 `ReLU²` 局部注意力**。
3. **严禁修改任何冻结参数与封存考卷**：
   - 三份考卷（`school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade5/exam.rs`）必须保持 **0 字节改动**；严禁读取或触碰 C3 成人封存盲测集；
   - `RelationRegister` 中所有抽象关系节点坐标最大位翻转必须严格 **`0`**（`max_flipped_bits == 0`）；
   - 原 1–4 年级 11 层、16 胞、7 个 `SO(3)` 项、23 个旧物理房及 19,107 / 27,185 间器官 1 海马体房的最大 IEEE-754 位漂移必须严格 **`0.0000000000`**。
4. **严禁放宽防幻觉与跨域隔离**：
   - 跨领域类比（如 `橘子 → 手机`，$\Delta_{\text{域间}} \ge 0.55$）时，严禁把源领域具体属性短句块（如 `剥皮 / 酸甜`）拼进目标域输出，具体属性分必须严格保持 **`IEEE +0.0`**；
   - 遇到海马体无见证的外星词或荒谬组合（如 `琼玛/菲索拉/格涅鲁`、`玻璃/凝结/月光`、`火炉/吹散/衣服`、`水滴/烘干/书页`），必须**诚实拒答（返回 `None`）**，绝不胡编乱造。

---

## 三、架构与算法规格（新建 `hermitcrab_rs/src/school_grade5/hippo_generator.rs`）

在 `hermitcrab_rs/src/school_grade5/` 下新增模块 `hippo_generator.rs`，并在 `relation_unfold.rs` 与 `school_grade5/mod.rs` 中接入。整体分为 4 个清晰组件：

### 组件 1：海马体短句习惯库 `HippocampalHabitBank`（只读自挖掘，零修改原房）
只读遍历已冻结的 `TextbookMemoryOrgan1` 记忆房（及 `ScienceCorpus` 只读常识窗），不做全词表大杂烩，仅按两种自然习惯结构建立稀疏倒排索引：

1. **锚词携带短句块（`AnchorChunk`）**：
   - 针对分句中出现的关键锚词 $w$，提取其真实存在的局部自然短句块（例如围绕 $w$ 的 2–12 字自然动宾/主谓/修饰短句片），记录：
     - `anchor: String`（主锚词）、`text: String`（真实短句块）、`anchor_pos: ChunkPos`（左端/中枢/右端）；
     - `coord: Point`（该短句块在器官 1 3D 空间中的归一化几何重心）；
     - `left_token / right_token: String`（左右边界接缝词，用于积木嵌合与去重）；
     - `support: usize`（独立出现房数）、`sources: usize`（跨来源数）、`witness_room: usize`（代表性真实房号）。
2. **关系动作槽位习惯架（`VerbHabitFrame`）**：
   - 当真实语料分句中出现受支持的关系动词/连接词 $v$（以及其两侧的真实名词槽位 `SlotA` / `SlotB`）时，自动从原句抽取出该动词（及其同类动词簇）的真实句法习惯架，记录：
     - `verb: String`（或槽位原型）；
     - `order: SlotOrder`（`AVB` 如“小舟载着货物” / `ABV` 如“阳光把露珠晒干了” / `BVA` 如“湿布被太阳晒干了”）；
     - `prefix / mid / suffix: String`（**完全从原句中位于 `A`、`v`、`B` 之间的真实连接片段统计抽取**，例如在大量“把”字句见证下自然抽出 `mid = "把"`、`suffix = "了"`；在“小舟载着货物”类见证下自然抽出 `mid = ""`、`suffix = ""`；仅保留在多条独立见证中高频复现、且长度 $\le 3$ 字的真实功能衔接片，严禁人工硬编码！）；
     - `coord: Point`（该习惯架对应的 3D 几何重心）、`support: usize`、`witness_room: usize`、`witness_text: String`。
   - **冷启动兜底（同样零模板硬编码）**：若某个具体动词 $v$ 本身在海马体中的直接整句见证较少，允许通过器官 1 3D 几何最近邻（`ReLU²` 余弦共振最高的同类已见证关系动词，且需满足角色方向一致与最小几何共振阈值）借用其 `VerbHabitFrame`；若连同类高共振见证也没有，则诚实返回空（触发拒答），**绝不退回硬编码字符串拼接**。

### 组件 2：零 Softmax `ReLU²` 可微短句拼装打分头 `ChunkScoreHead`
对于给定目标展开请求（单步绑定 `(actor, verb, patient)` 或多步链 `[binding_1, binding_2, ...]`）与候选习惯块/习惯架，构造 4 维几何/习惯特征向量 $f \in \mathbb{R}^4$：
- $f_0$：**主题 3D 几何共振**：$\text{ReLU}^2(\langle u_{\text{chunk}}, u_{\text{target}} \rangle)$（锚定思考链方向，防止同名异域跑偏）；
- $f_1$：**角色槽位一致性**：施事/受事与展开绑定角色及习惯架 `SlotOrder` 的几何/方向对齐度；
- $f_2$：**接口嵌合平滑度**：相邻短句块拼接处的接缝重叠消重与无结巴得分（若出现重复词叠拼或角色倒置直接扣分/否决）；
- $f_3$：**海马体习惯稳健支持度**：$\log(1 + \text{support})$ 归一化后的习惯强度（来自多篇独立房的真实习惯优先于孤例）。

用小型可微线性/铰链打分头 $s(w, f) = \langle w, f \rangle$（含手写解析梯度与独立对比样本微调，严格隔离考卷），实现：
- `pub(super) fn gradient_error() -> f64`：中心有限差分校验（$h = 10^{-6}$），要求最大误差 **`< 1e-7`**，接入 `school_grade5/mod.rs` 启动梯度门禁！

### 组件 3：单步与多步短句拼装器 `HabitChunkAssembler`
实现两类生成入口（均返回完整白盒结构 `AssembledUtterance`，包含 `text`、所用 `chunks/frames`、每个 chunk 的 `witness_room`、`resonance_score`、`closed_loop_ok`）：

1. **单步关系展开拼装（替换 `relation_unfold.rs` 第 214 行死模板！）**：
   - 输入：冻结的 `RelationBezierChain` + 展开得到的具体绑定 `(actor, verb, patient)` + 目标 3D 方向 + `cross_domain_delta`；
   - 流程：
     1. 若 `cross_domain_delta >= 0.55` 或任一锚词触发外星/无见证检查 → 立即阻断具体属性拼装（返回结构-only 或 `None`）；
     2. 从 `HippocampalHabitBank` 稀疏召回该动词/锚词的候选 `VerbHabitFrame` 与修饰/衔接 `AnchorChunk`（Top-K $\le 16$）；
     3. 用 `ChunkScoreHead`（零 Softmax `ReLU²` 局部竞争）选出最优习惯架，把 `(actor, verb, patient)` 嵌合进该真实习惯架；
     4. 自动消除边界重复字词（例如不会拼出 `"晒干干了"` 或 `"小舟把渔网载着了"`）；
     5. 送入**组件 4 闭环回读自检**，通过后才返回 `Some(...)`。
2. **多步思考链短句快速拼装（`assemble_chain`）**：
   - 输入：一条闭环贝塞尔关系链展开后的多步锚词绑定序列 `[step_1, step_2, ...]`（例如从根锚点出发经过中间关系节点再闭环回根锚点的新侧面）；
   - 每个主锚词带着它召回的习惯短句块快速拼装各子句，并用从海马体统计出的自然分句衔接方式（如共享主语省略去重 + 语料见证的自然标点/连词，严禁硬编码固定模板）顺滑拼合为完整多句表达；
   - 同样必须经过**组件 4 闭环回读自检**。

### 组件 4：闭环回读自检 `verify_closed_loop`（防跑偏 & 防反置）
对拼装出来的句子 `text` 执行三项强制校验（任一失败即判定拒答或回退次优候选，绝不吐错误答案）：
1. **角色方向保真自检**：校验输出句中 `actor`、`verb`、`patient` 的相对语法顺序与所选 `SlotOrder` 一致，绝不把 `太阳/晒干/露珠` 拼成 `露珠晒干太阳`（若是被动 `BVA` 习惯架，则必须存在真实语料见证的被动标记且方向与绑定严格等价）；
2. **根主题引力场闭环自检**：将输出句投影回器官 1 3D 空间，检验其与根锚点/目标绑定中心的 `ReLU²` 局部注意力大于正交漂移阈值，确保没有在拼装中途跑偏到无关实体；
3. **无结巴 / 无空洞校验**：禁止连续重复同一短句块或动词，禁止未替换的占位符残留。

---

## 四、单元测试与审计打印要求（透明、可证伪）

### 1. 必写单元测试（放在 `hippo_generator.rs` 及更新 `relation_unfold.rs` 单测）
1. **`gradient_matches_finite_difference`**：解析梯度最大误差 `< 1e-7`；
2. **`natural_chunk_assembly_not_hardcoded_ba_template`**：
   - 构造只读小型海马体语料（包含类似 `"货船载着木箱。" / "木船载着青菜。"` 与 `"热风把露珠晒干了。" / "烈日把衣物晒干了。"`）；
   - 验证：
     - `("小舟", "载着", "渔网")` 必须自然拼出 **`"小舟载着渔网"`**（严禁再出现 `"小舟把渔网载着了"`！）；
     - `("太阳", "晒干", "湿布")` 必须按真实语料习惯自然拼出合法句子（如 `"太阳把湿布晒干了"` 或 `"太阳晒干了湿布"`），且携带真实 `witness_room`；
3. **`multistep_chain_chunk_stitching_and_dedup`**：
   - 验证多步闭环展开（如 2 步关系链）能把多个锚词的习惯短句块拼成连贯表达，且共享主语不结巴、闭环回读自检通过；
4. **`cross_domain_blocking_and_alien_abstention`**：
   - `delta >= 0.55`（如 `橘子 → 手机`）绝不拼出源域属性短句块（`剥皮/酸甜` 严格 `IEEE +0.0`）；
   - 外星词与荒谬三元组（`琼玛/菲索拉/格涅鲁`、`玻璃/凝结/月光`、`火炉/吹散/衣服`、`水滴/烘干/书页`）100% 返回 `None`（诚实拒答）。

### 2. `test-grade5` 透明日志输出（在 `relation_unfold::audit` 中打印）
运行时清晰打印以下白盒日志（供人工逐条抽查）：
- `[HIPPO gradient] ...`（必须 `< 1e-7`）
- `[HIPPO bank] scanned_rooms=... anchor_chunks=... verb_frames=... (read-only, 0 bits modified)`
- `[HIPPO unfold]`（打印至少 8 条真实单步关系展开）：展示 `fold=A/V/B`、选用的 `frame` 与 `witness_room`、局部 `ReLU²` 分数、拼装句 `assembled=「...」`、以及 `closed_loop=ok`；
- `[HIPPO chain]`（打印至少 5 条真实多步闭环思考链拼装）：展示 `path=[...]`、各步展开锚词、召回的习惯块来源房号、最终拼装多句 `assembled=「...」` 与根主题闭环注意力值；
- `[HIPPO guard]`：打印 `橘子→手机 Δ=1.000` 具体属性短句块阻断为 `+0.0`，以及 4 组外星/荒谬三元组 `4/4 abstained`；
- `[REL summary]` 保持 `max_flipped_bits=0 overlap=0`，并追加 `hippo_assembled=.../... hippo_closed_loop=.../...`。

---

## 五、必跑 6 条验收命令 & 文档交付

执行完成并全部自检通过后，**必须逐条跑完以下全部 6 条命令且全部退出 `0`**：

```bash
cargo build --release --manifest-path hermitcrab_rs/Cargo.toml
cargo test --release --manifest-path hermitcrab_rs/Cargo.toml
./hermitcrab_rs/target/release/hermitcrab_rs test-grade4
./hermitcrab_rs/target/release/hermitcrab_rs test-domain-mining
./hermitcrab_rs/target/release/hermitcrab_rs test-self-review
./hermitcrab_rs/target/release/hermitcrab_rs test-grade5
```

验收检查清单：
- [ ] `hippo_generator.rs` 与 `relation_unfold.rs` 中**零硬编码句子模板**（无 `format!("{a}把{b}{v}了")` 等死模板）；
- [ ] `cargo test --release` 全部通过（原有 74 个 + 本次新增单测全部绿灯）；
- [ ] 三份封存考卷（`school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade5/exam.rs`）`git diff` 严格 **0 字节**；
- [ ] `RelationRegister` 抽象关系节点 `max_flipped_bits == 0`；
- [ ] 原 1–4 年级冻结位漂移严格 **`0.0000000000`**，既有成绩无退化（`C14b=14/20`、`C17=11/12`、`C18a=14/20`、`C18b=12/16`、`C19a=16/16`、`C19b=14/14`、`C19c=15/16`）；
- [ ] 在 `docs/HERMITCRAB_V3_TEACHER_HANDOFF.md` 末尾追加 `### 11.6 HIPPO-GEN-01`，**100% 如实记录**海马体习惯库规模、单步/多步拼装实测样例、拒答/跨域守卫结果、单测数与零漂移日志（包括任何仍然存在的拼装不自然或语料覆盖不足局限，严禁美化）；
- [ ] 仅在本地 `git commit`（只提交本次相关代码与文档，严禁提交 `.codex-workspace-mcp/`、`.quickagent/`、`data/`，**暂不 `git push`**）。
