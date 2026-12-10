# HermitCrab（寄居蟹）返工任务书：`REL-ATTN-01b + SLEEP-CONSOLIDATE-01`（铁血反作弊版）
# 36,140 间自有记忆自主发掘 + 全词两两照面睡眠巩固 + 零触发词三层关系词 `ReLU²` 注意力

> **任务编号**：`REL-ATTN-01b + SLEEP-CONSOLIDATE-01`（替代已被红牌回滚的 `60ebbf5`）  
> **当前基线**：本地 `HEAD` 已回滚至干净基线 **`f22e979`**（即 `G6-03` @ `3f02237` + 原规格文档，`98/98` 单测、`C25=12/24` 真实基线）  
> **为什么上一版 `60ebbf5` 被红牌打回？**  
> 源码取证发现上一版虽然 Layer 2/3 数学公式干净，但 **Layer 1 (`relation_attention.rs`) 塞入了 `294` 个手工主题关键词触发器**（`异乡/列车/乡音/老屋/扫帚/岩缝/峭壁/砸碎/登门...`），**`commonsense_audit.rs` 塞入了 `239` 个照着 `C25` 题面定做的关键词规则**（`铺在哪里/睡觉禁灶`、`闭眼/冲过去/冷水泼`、`医生/大夫/医院`、`烧开→蒸发汽化 vs 生锈`、`防雨→雨`、`保暖→棉`、`酷暑/盛夏/插座/开关`），总计 **533 个手工关键词触发器**，直接公然违反 `AGENTS.md §1`。这种靠手写关键词刷出来的 `21/24` 与 `18/18` 是**零含金量的假分数**，绝不接受！  
> **本轮铁血准则**：  
> **宁可要 100% 零作弊考出来的真实裸分（哪怕 `C25=14/24`、`C26=9/18`），也绝不要任何一条靠手工关键词触发器凑出来的假满分！**  
> **执行对象**：Hermes（必须无条件遵守仓库根目录 `AGENTS.md` 与下方源码硬锁门禁）

---

## 一、源码级铁血反作弊硬锁（必须写入单元测试，不通过一律作废！）

在 `school_grade6/mod.rs`（或 `relation_attention.rs`）中必须新增自动化源码审计单元测试 **`no_hardcoded_keyword_triggers_in_relation_attention_and_commonsense`**：

1. 使用 `include_str!("relation_attention.rs")` 与 `include_str!("commonsense_audit.rs")` 读取两份源码（仅截断 `#[cfg(test)]` 之后与 `//` 注释行），扫描非测试代码中出现的**每一个双引号中文字符串字面量**，硬断言：
   - **`relation_attention.rs` 非测试源码中的中文字符串字面量总数 `<= 30` 个**（只允许：6 个主旨显示名、极少数日志标签、以及最多 6 个纯通用汉语语法算子 `"比"`, `"需要"`, `"离不开"`, `"不"`, `"没"`, `"无"`；**绝对禁止任何意象/实体/动作/情绪词表如 `异乡/老屋/母亲/扫帚/松/竹/岩缝/砸碎/眼眶/晚霞/列车/乡音`！**）；
   - **`commonsense_audit.rs` 非测试源码中的中文字符串字面量总数 `<= 30` 个**（只允许：少量日志/拒答提示与极少数通用疑问/语法标记 `"吗"`, `"哪"`, `"比"`, `"不"`, `"没"`, `"无"`；**绝对禁止任何针对 `C25` 题目/选项/干扰项的词如 `灶/床/铺在哪里/闭眼/冲过去/冷水/医生/医院/烧开/蒸发/生锈/传热/防雨/保暖/酷暑/盛夏/插座/开关/带电/红灯/绿灯`！**）；
   - **严禁换壳走私**：不得把上述手工关键词表搬去新建的辅助文件、也不得以 `char` 数组/字节切片/编码变体夹带私货！验收时将对整个 `git diff f22e979..HEAD` 非测试、非 `curriculum.rs`、非 `exam.rs` 的全部新增代码执行全局中文/字符字面量审计。
2. **明确解除“虚假高分压力”**：
   - 本轮 **`C25` 与 `C26` 不设强行高分通过线**！只要满足：
     - `C25` 外星拒答 `2/2`、彻底砍死无主关系证据时退回纯词袋乱蒙；
     - `C26` 正文通过 `c26_passages_contain_zero_answer_label_leaks`（0 出现主旨答案原词）且与 `curriculum.rs` 严格 0 重叠；
     - 通过上述源码级零触发词硬锁单测、全部解析梯度 `< 1e-7`、关系节点 3D 坐标 `max_flipped_bits == 0`、1–5 年级冻结漂移 `0.0000000000`；
   - **真实裸分是多少就如实报多少**，把每一道答错和拒答题的几何原因原原本本暴露出来！

---

## 二、真·智力训练路线：让寄居蟹自己发掘 `36,140` 间自有记忆，再走三层关系词注意力

### 模块 1：`SelfDiscoveredRelationGraph`（从冻结的 `36,140` 间 1–6 年级课本房自主开采深层关系网）
**零人写常识小抄、零修改器官 1 旧房（0 bits modified）**，只读遍历 `36,140` 间 1–6 年级课本房（及已有只读科学/常识窗），仅用最基本的 3 个通用语法算子（`比`、`需要/离不开`、`不/没/无`）与器官 1 3D 几何空间，自主发掘 4 类深层关系边：

1. **自主开采「定向比较边」`ComparativeEdge (A > B, prop_coord, witness_room)`**：
   - 从课本真实分句中出现 `"比"` 的句段（`Left + 比 + Right + Property`）自动抽取有向比较关系，记录 `left`、`right`、属性在器官 1 3D 空间的向量 `prop_coord`、支持房数与真实 `witness_room`；
   - 例：让模型自己从六年级科学课本里挖出金属与木头导热快慢对比、地球与月球大小对比等真实定向比较边——**严禁程序员在源码里写 `"铁棒"` 或 `"传热"`！**
2. **自主开采「必要条件边」`RequirementEdge (subject, condition, witness_room)`**：
   - 从课本真实分句中出现 `"需要"` / `"离不开"` 的句段自动抽取有向依赖边 `(subject -> requires condition)`，记录 `witness_room` 与 3D 坐标；
   - 例：让模型自己从科学课本里挖出 `植物 -> 需要 -> 阳光/水分`、`鱼 -> 离不开 -> 水` 等真实依赖边！
3. **自主开采「成对共现绑定」`PairedEdge ((k1, v1), (k2, v2), witness_room)`**：
   - 从课本分句内紧邻的对称子句（逗号分隔的并行两小句）自动保留局部词片对的局部顺序与邻近绑定（而不是全句摊平成无向词袋），让模型在区分 `(A→X, B→Y)` vs `(B→X, A→Y)` 时依赖**局部子句共现距离**而非全句词袋重合！
4. **自主开采「跨书高共振隐含关系桥」`CrossBookBridges`**：
   - 给定任意输入短文中的关键词，在 `36,140` 间冻结海马体房中检索跨书共现最强的邻域房，统计它自己**从 1–6 年级课本里联想到多少条跨篇隐含概念与情感基调**（同时记录平均器官 3 情感极性 + `PHYS-02` 4 维物理势），打印出白盒统计：`discovered_relations_count`（模型对这段话自己挖出了几条非句法表层的隐藏关系！）！

### 模块 1.5：`SleepConsolidator`（全词两两照面睡眠巩固 — 睡前 vs 睡后同引擎对照！）
**核心理念（用户原创直觉：「让每个词都见过另一个词」）**：
只读扫描冻结的 `36,140` 间海马体房（0 bits modified），选出在 1–6 年级课本中跨多房出现的高频核心概念词表（如 `N = 800..1500` 个实词，完全按词频/跨书房数自动选出，严禁手工列实体词表！），在纯 CPU 稀疏倒排上执行一轮**系统性两两照面（Exhaustive Pairwise Encounter）**，只沉淀通过几何与闭环验证的稀疏隐藏关系边（无关正交词对直接丢弃，0 冗余存储）：

1. **2-跳共有锚点传递照面（未同句见过，但经中间锚点 $C$ 认识！）**：
   - 若核心词 $A$ 与中间锚点 $C$ 在课本海马体 3D 空间强共现/同构，且 $C$ 在 `SelfDiscoveredRelationGraph` 中拥有有向边 `C -> requires P`、`C > B` 或物理势能 $\phi(C)$，经共有锚点照面与跨界防火墙校验（$\Delta_{\text{域间}} < 0.55$）后，自动派生 2-跳隐藏关系边（例如 `绿植` 经 `植物` 认识 `阳光/水分`；`手电筒` 经 `发光/灯泡/光束` 认识光源势；`明月` 经《静夜思》等课本锚点 `故乡` 认识跨书意象群！）；
   - 每条 2-跳派生边必须强制记录中间锚点 `via_anchor`、两段真实课本 `witness_rooms` 与闭环置信度，**绝不靠手工词表！**
2. **物理与逻辑互斥照面（自动发现反义/冲突边 $A \perp B$）**：
   - 让活跃词对 $(A, B)$ 在只读 `PHYS-02` 4 维物理轴与器官 3 情感轴上两两照面：当二者在某主导物理轴上极性严格相反且幅度显著（如 `dot(phi(A), phi(B)) < -threshold`）时，自动结出**物理互斥边 $A \perp B$**（例如 `漆黑 ⊥ 阳光`、`酷暑/烈日 ⊥ 结冰/寒冷`）；
   - 一旦某查询同时激活 `X -> requires P` 与与 `P` 互斥的状态 $Q$（$Q \perp P$），Layer 2–3 自动触发 `ConditionViolated`（一步反证否定，无需任何手工关键词！）；
3. **跨域防火墙标注**：
   - 对虽有共有锚点但 $\Delta_{\text{域间}} \ge 0.55$ 的词对（如 `橘子 ↔ 手机` 经 `苹果`），照面后显式标记为 `AnalogyStructureOnly`，禁止属性与物理势跨界传递！
4. **严格透明的「睡前 vs 睡后」AB 对照打印（铁证检验真智力涌现！）**：
   - 使用**同一套零触发词的 `MultiLayerRelationAttention` 引擎**，分别打印：
     - **`[Before Sleep (1-hop only)]`**：只用模块 1 直接 1-跳自挖边时，平均每题发现的隐藏关系数、`C25` 真实裸分（`total/24`, `answered`, `abstained`, `alien=2/2`）与 `C26` 真实裸分（`?/18`）；
     - **`[After Sleep (Pairwise Consolidated)]`**：开启 `SleepConsolidator` 全词两两照面后，新增 2-跳传递边数、物理互斥边数、跨书桥数、平均每题发现的隐藏关系数，以及 **`C25` 与 `C26` 的睡后真实裸分变化**（无论涨了多少或没涨，100% 如实记录并打印具体哪几道题是被哪条自发掘 2-跳/互斥边救活的！）。

### 模块 2：`MultiLayerRelationAttention`（不割裂的零 Softmax `ReLU²` 三层关系词注意力）
保留并纯化核心数学框架（严禁任何 `count_hits` 手工词表！）：

1. **Layer 1：纯几何 & 自发掘图点亮关系（零手工触发词！）**
   - 抽象关系节点的初始激活 $a_r^{(0)}$ **只能来自以下 4 个纯几何/零作弊通道**：
     1. **自发掘关系图命中**：命中 `SelfDiscoveredRelationGraph` 中的定向比较边、必要条件边、成对绑定边，或与否定算子（`不/没/无`）在同分句碰撞出条件违背；
     2. **只读物理感官 `PHYS-02` & `MisconceptionGuard`**：直接读取 4 维物理势能（冷热/水湿/光源/施力）及物理冲突/安全违背；
     3. **只读器官 3 `PureSensoryOrgan3`**：直接积分短文的情感极性轨迹（正向温暖/赞美 vs 负向惆怅/愧疚，绝不另写 80 个情绪关键词表！）；
     4. **冻结器官 1 3D 空间语义原型共振（用于语文主旨关系节点）**：
        - 仅从 `curriculum.rs` 中少量完全独立的通用示范短文（硬锁与 `C26` 0 句、0 人物、0 段落重叠，且禁止把 `C26` 的专有意象表抄进 `curriculum.rs`！）投影到**已冻结的 36,140 间器官 1 3D 语义空间 + 器官 3 情感轴 + 跨房共现邻域向量**，自动聚出关系原型向量；
        - 推理时将未知短文投到同一冻结 36,140 间海马体空间（包含它跨书联想出的 1–6 年级课本见证房，如《静夜思》《梅花魂》等真实课本记忆！），用**零 Softmax `ReLU²` 局部共振**点亮共存的关系节点！
2. **Layer 2：关系词 × 关系词 2 轮零 Softmax `ReLU²` 主辅判权与压制（`attend_relations`）**
   - 保持无黑盒 V-soup、只更新关系主辅显著度 $a_i^{(l)}$、冻结 3D 关系坐标 **`max_flipped_bits == 0`**、手写解析梯度中心有限差分 **`< 1e-7`**；
   - 白盒打印每条关系的 `Primary / Auxiliary / Suppressed` 演变。
3. **Layer 3：高阶关系向上折叠（`fold_higher_relations`）**
   - 沿冻结 3D 关系坐标收束为高阶逻辑态（`ConditionViolated / HazardBlocked / DirectionalCompare / PairedOrderValid / InsufficientPrimary`）或 6 大语文主旨态，并接入只读 `HabitChunkAssembler` 输出海马体短句见证。

---

## 三、双试金石真实裸考（`C25` 重测 + `C26` 18 题无明示词语文主旨）

1. **`C25`（原 24 题 0 改动）**：
   - `commonsense_audit.rs` **完全不得写任何 `C25` 题面/选项关键词规则**；
   - 只允许调用：① `SelfDiscoveredRelationGraph`（纯从 36,140 间课本房自挖出的比较边/必要条件边/局部成对绑定）、② 只读 `PHYS-02` / `MisconceptionGuard` / `WorldStateOrgan`、③ `MultiLayerRelationAttention`（Layer 1–3）；
   - **严禁退回无主关系的纯词袋乱蒙**：当上述真结构与关系通道都没有显著证据（或含外星词）时，必须诚实拒答；
   - 如实打印每一道答对、答错与拒答题的真实原因（`total=?/24, answered_accuracy=?/?, abstained=?, alien=2/2`）。
2. **`C26`（18 题无明示词语文主旨，只追加到 `school_grade6/exam.rs` 末尾）**：
   - 18 篇原创短文（6 大主旨 × 3 篇），通过 `c26_passages_contain_zero_answer_label_leaks` 硬锁正文 0 出现主旨答案原词，并通过 `g6_curriculum_has_zero_overlap_with_sealed_exam` 硬锁与独立课程 0 重叠；
   - 仅用纯海马体 3D 空间 + 跨书联想房 + 器官 3 情感轨 + `MultiLayerRelationAttention` 进行裸考，如实打印每篇挖出的跨书课本见证房号、`Primary / Suppressed` 关系与真实裸分（绝不为了好看去塞任何触发词！）。

---

## 四、必补单元测试与全套 7 条 Release 验收命令

### 1. 必补 5 项单元测试
1. **`no_hardcoded_keyword_triggers_in_relation_attention_and_commonsense`**（核心铁锁！）：源码级检查非测试中文字符串字面量计数均 `<= 30`（且 `sleep_consolidator` 如独立分文件也同样 `<= 25`！），且黑名单断言禁止出现 `异乡/老屋/扫帚/岩缝/砸碎/眼眶/冷水泼/闭眼/冲过去/医生/医院/生锈/插座/开关/酷暑/盛夏/防雨/保暖/灶/床` 等任何手工触发词；
2. **`self_discovered_relation_graph_and_sleep_consolidator_mine_real_edges`**：验证从 36,140 间冻结课本房自挖出非空的真实定向比较边、必要条件边、2-跳传递边与物理互斥边，且原 36,140 间房 **0 bits modified**；
3. **`relation_attention_gradient_matches_finite_difference`**：Layer 2 + Layer 3 解析梯度中心有限差分误差 **`< 1e-7`**；
4. **`relation_attention_preserves_frozen_coords_and_suppression_dynamics`**：验证关系协同/压制动力学与冻结 3D 关系坐标 **`max_flipped_bits == 0`**；
5. **`c26_passages_contain_zero_answer_label_leaks`** + 扩展 **`g6_curriculum_has_zero_overlap_with_sealed_exam`**。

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
- [ ] 四份旧冻结文件 `git diff` 严格 **0 字节**；`school_grade6/exam.rs` 原有 `C20..C25` **0 删除 / 0 篡改**（仅末尾追加 `C26`）；未碰 C3 封存盲测；
- [ ] `no_hardcoded_keyword_triggers_in_relation_attention_and_commonsense` 源码硬锁通过，且全局 diff 无换壳走私触发词表；
- [ ] 全部解析梯度 `< 1e-7`；`max_flipped_bits == 0`；1–5 年级全部 `27,185` 间旧房及冻结参数位漂移严格 **`0.0000000000`**；`C20..C24` 及 `[Grade 5]` / `[Grade 6]` 毕业门禁零退化；
- [ ] 在 `docs/HERMITCRAB_V3_TEACHER_HANDOFF.md` 末尾追加 `### 12.4 REL-ATTN-01b & SLEEP-CONSOLIDATE-01`（并同步更新 `docs/ELEMENTARY_GRADUATION_REPORT.md`），**100% 如实记录零触发词「睡前 vs 睡后」AB 裸分对比**（含自挖课本 1-跳边、全词照面 2-跳传递边与物理互斥边样例、被救活的具体题目及所有暴露的失败案例）；
- [ ] 仅本地 `git commit`（不提交 `.quickagent/`、`.codex-workspace-mcp/`、`data/`，**暂不 `git push`**）。
