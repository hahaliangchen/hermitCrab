# HermitCrab（寄居蟹）任务书：`G5-04` 五年级全科毕业冲刺
# 攻克 `C18a` 叙事时序轨迹（`≥ 17/20`）与 `C18b` 过程开放语义异常定位（`≥ 14/16`）

> **任务编号**：`G5-04`（五年级毕业决战）  
> **前置基线**：本地 `HEAD` @ `885bee2`（`PHYS-02 + HIPPO-GEN-02` 已合入，Release 单测 `83/83`，`C14b=16/20`、`HIPPO half_stitch=40/61`、1–4 年级冻结漂移 `0.0000000000`）  
> **当前五年级毕业门禁缺口**（见 `hermitcrab_rs/src/school_grade5/mod.rs` 第 247–254 行）：  
> - `C17` 课本精排 R@3：`11/12 (91.7% ≥ 90%)` ✅ 已达标  
> - `C19a` 小数乘除 `SO(3)`：`16/16 (100%)` ✅ 已达标  
> - `C19b` 简易方程 `SO(3)`：`14/14 (100%, 符号 7/7)` ✅ 已达标  
> - `C19c` 多边形与多步应用题：`15/16 (93.8% ≥ 85%, 四数组合 3/3)` ✅ 已达标  
> - **`C18a` 叙事阅读理解**：当前 `14/20 (70%)` → **目标 `≥ 17/20 (85%)`**（当前 10/10 负例全对，6 道错题全为正例漏报！）  
> - **`C18b` 自然过程异常链识别**：当前 `12/16 (75%)` → **目标 `≥ 14/16 (87.5%)`**（同时提升错步定位，当前 `4/8`）  
> **执行对象**：Hermes（必须无条件遵守仓库根目录 `AGENTS.md`）

---

## 一、铁律红线（防作弊死线，任何一条违规即判失败）

1. **严格隔离封存考卷（严禁读题写规则！）**：
   - 三份封存考卷（`school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade5/exam.rs`）`git diff` 必须严格 **0 字节**；
   - **严禁**把 `school_grade5/exam.rs` 中的人物姓名、特定故事桥段、特定任务名词、或特定自然过程错步文本复制或变相写进 `curriculum.rs`、`events.rs` 或 `bezier_thought.rs`！
   - 必须新增**自动化反泄漏单元测试**：校验 `curriculum.rs`（`EVENTS / STORIES / QUERIES / NARRATIVE_DEV / NARRATIVE_PROPOSALS / PROCESS / PROCESS_DEV / PROCESS_PROPOSALS`）与 `exam::READING / exam::PROCESS` 的**故事人物名 0 重叠、整句/过程步 0 重叠**；
   - 严禁读取或触碰 C3 成人封存盲测集。
2. **只读推理与严格零遗忘**：
   - `test-grade5` 评分前后的 `trajectory_bits` 必须逐比特一致（`if trajectory_bits != (narrative.bits(), process.bits())`）；
   - `MergeHead` 若横向长出新 3D 胞（如 `2 → 3` 胞），旧胞参数必须严格冻结（`bit drift == 0`）；
   - 原 1–4 年级 11 层、16 胞、7 个 `SO(3)` 项、23 个旧物理房及 19,107 / 27,185 间器官 1 海马体房的最大 IEEE-754 位漂移必须严格 **`0.0000000000`**；
   - `C14b=16/20`、`PHYS-02` `32/32 × 4` 裸考、`HIPPO-GEN-02` `61/61`、`REL` `max_flipped_bits == 0` 必须全部零退化；
   - 所有新增可微打分头/编码器必须继续通过 `gradient_error() < 1e-7` 中心有限差分校验。
3. **诚实汇报红线**：
   - 若严格遵守零泄漏前提下仍某项差 1 题未过线，必须 100% 如实记录，严禁拿 `exam.rs` 反复网格调参凑阈值。

---

## 二、子任务 1：攻克 `C18a` 叙事阅读理解（结构性修补 `events.rs` + 独立 `curriculum.rs`）

通过代码审计 `hermitcrab_rs/src/school_grade5/events.rs`，定位到导致 `C18a` 出现 **6 道系统性正例漏报（且负例 10/10 全对）** 的 4 处纯几何/结构硬伤：

### 1.1 修复时间焦点坍缩 Bug（`events.rs:496–500`）
- **现存硬伤**：第 496–500 行把 `["后来", "最后", "最终", "起初", "原先"]` 混进同一个标量 `recent`！导致“问起点态度（`起初/原先`）”和“问终点态度（`后来/最终`）”在特征空间里完全不可区分。
- **结构修复**：
  - 严格拆分为 3 个独立几何时间门控：
    - `every`（全程不变态：`始终 / 一直 / 一向 / 从未`）；
    - `initial_focus`（起点焦点：`起初 / 原先 / 起先 / 一开始 / 曾经`）；
    - `final_focus`（终点焦点：`后来 / 最后 / 最终 / 终于`）；
  - 将查询极性 $p$ 与不同时间焦点下的主角轨迹（起点 $t_0$、终点 $a$、全段最弱端 $\min(t_0[0], a[0])$、转折增量 $a[0]-t_0[0]$）构成清晰几何交互特征，送入 `MergeHead`（并同步把 `gradient_error()` 完整覆盖新的 `KEYS` 维度，确保 `< 1e-7`！）。

### 1.2 修复句内态度转折被平均抹平的 Bug（`events.rs:406–470`）
- **现存硬伤**：`bundle()` 把同一句号（`。`）内的所有逗号（`，`）分句求均值压成一个点。遇到中文极常见的句内转折（如“某人起初不肯，后来看到实情便点头同意了”），前负后正的逗号分句在句内平均后互相抵消归零，直接毁掉了 `先疑后转` 的终点态度 $a[0]$！
- **结构修复**：
  - 在 `bundle()` 中遍历逗号分句时，若同一角色在同一句内前后分句的态度/语义发生**明显翻转或跨阶段转折**（例如前分句与当前分句在主态轴 `state[0]` 符号相反，或出现通用时间转折标示），立即先将前半段推进轨迹 `tracks[side]`，再把后半段作为新时间点独立推入，**绝不把转折前后的正负态度平均抵消**！
  - 同时改进 `bundle()` 的主语/代词指代归属，确保无显式重复姓名但紧接逗号的后续动作分句能稳定归属到当前活跃角色（不丢最后一步动作！）。

### 1.3 补足独立课程的双人物对照训练 + 修复阈值过偏问题（`curriculum.rs` & `events.rs`）
- **现存硬伤**：
  1. `curriculum.rs` 中的 `STORIES` 全部是**单人物、短单句**故事（仅 8 篇 / 16 问），`MergeHead` 在课程里根本没见过“双人物对照（主角 vs 旁观者）”与“句内转折”，只能靠 10 条 `NARRATIVE_DEV` 硬推高 `out.threshold`，结果把所有 `先疑后转` 正例一刀切到了阈值以下；
  2. `events.rs:337–349` 的阈值选择仅允许 `cut >= 0.` 且在并列时强偏向最高阈值，放大了漏报；
- **结构修复**：
  - 在 `curriculum.rs` 中扩充**完全独立的双人物对照故事与多类型查询**（严格 0 重叠于 `exam.rs`！覆盖 `践行 / 旁观 / 先疑后转 / 先赞后弃` 四类轨迹，每类均含双人物对照、句内转折、以及“问起点 / 问终点 / 问全程 / 问旁观者（张冠李戴负例）”四类独立查询），并同步丰富 `EVENTS` 中通用汉语态度/转折动词（纯通用词，严禁抄考题特定动作词）与 `NARRATIVE_DEV` 独立验证集（含充足的 `先疑后转` 正例与反例，以便校准均衡阈值）；
  - 按铁律支持 `MergeHead` 冻结旧胞横向增长（如 2 胞吃紧时冻结前 2 胞位型不变、新增第 3 枚 3D 胞），确保独立课程与独立开发集均高区分度且**不偏科牺牲召回**（均衡目标：开发集正反例召回均衡，取正反间隔中点阈值而非贴近正例上沿！）。

---

## 三、子任务 2：攻克 `C18b` 自然过程异常链识别与定位（`events.rs` `Process` + `bezier_thought.rs`）

通过代码审计 `hermitcrab_rs/src/school_grade5/events.rs:569–648` 与 `test-grade5` 诊断日志，定位到 `C18b` 卡在 `12/16`（定位 `4/8`）的 3 处纯几何硬伤：

### 2.1 终结 `Process::phase()` 未知词盲视碰撞（接通只读冻结器官 1 海马体！）
- **现存硬伤**：`Process::phase()` 只保留出现在极小 `PROCESS` 课程字典 `encoder.0` 里的 2-字片，把不在 `PROCESS` 里的新词全部静默丢弃。一旦某个错步把第一步换成了不合理的科学过程词，因为这些词不在 `encoder.0` 中，错步投影点与原步完全碰撞（实测 item 2 合法与非法链都精确算出 `peak=0.230, residual=0.173, closure=0.078`，完全分不开！）。
- **结构修复（纯只读、零作弊！）**：
  - 将已冻结的 1–5 年级 **器官 1 海马体（27,185 间课本房，含完整 `sci_g1..g5` 科学课本）** 以只读引用传入 `Process::teach(memory)` 与 `Process::judge(...)`（绝不修改器官 1 1 比特！）；
  - 每个过程步骤同时构造：
    1. 原有 `EventEncoder` 过程相位 3D 坐标 $p_{\text{enc}} \in \mathbb{R}^3$；
    2. 只读器官 1 课本海马体 3D 语义向量 $p_{\text{mem}} \in \mathbb{R}^3$（利用 `TextbookMemoryOrgan1` 已有的词向量与倒排重心，覆盖 1–5 年级全部自然/科学词汇，彻底消灭未知词静默丢弃导致的投影碰撞！）；
    3. 与当前过程类参考链各步骤之间的**局部语义对齐度（Organ-1 `ReLU²` 共振 + bigram 覆盖变化）**：当某一步被替换为风马牛不相及的物理/生物事件时，哪怕它在小字典 `EventEncoder` 里恰好撞了几个字，在 27,185 间课本海马体 3D 空间里其该步位置会产生显著的局部尖峰异常！

### 2.2 全位点结构负例蒸馏 + 首/末步端点锚定（不再只练 `swap(1,2)`！）
- **现存硬伤**：
  1. `PROCESS_DEV`（`events.rs:601–604`）只构造了 `broken.swap(1, 2)` 这一种中步互换负例，从没在蒸馏和门禁标定中见过**首步错位/替换（step 1）**和**末步错位/替换（step 4）**；
  2. `DynamicBezierChain::relative(axis)` 以 `points[0]` 为原点做相对位移，当 `step 0` 被损坏时原点整体漂移，单看相对帧误差很容易漏掉首步错误或把错步定偏一位。
- **结构修复**：
  - 在 `PROCESS_DEV` 的验证与门禁标定中，为每条独立开发链自动构造覆盖全部位点的结构负例：
    - `swap(0, 1)` / 跨过程替换首步（首步损坏）；
    - `swap(1, 2)`（中步错序）；
    - `swap(2, 3)` / 跨过程替换末步（末步损坏）；
  - 在 `Process::judge` 中融合**两路几何证据**（全部只读、可解释）：
    1. **相对动框贝塞尔轨迹误差**（原有 `DynamicBezierChain` 曲率/切向/残差/闭环误差）；
    2. **逐步相位锚点偏差（Step-Anchor Deviation，含起止端点与 Organ-1 局部 `ReLU²` 语义偏离）**：显式计算第 $k \in \{0,1,2,3\}$ 步相对该过程类验证核心帧在第 $k$ 相位点的联合偏移 $d_k$，从而：
       - 直接暴露首步与末步替换错误（哪怕相对位移碰巧相近！）；
       - 精准锁定最大异常步 `corrupt_location = argmax_k d_k + 1`（彻底解决错步定位偏移问题！）；
  - 过程门禁阈值由独立的 `PROCESS_DEV`（含全位点负例）自动标定，**绝不使用 `exam::PROCESS` 调参**；同时在 `curriculum.rs` 中可适度扩充独立的自然/生活多步过程样本（如常见四季/气象/植物/工艺过程，严格 0 重叠于 `exam::PROCESS`！）。

---

## 四、单元测试与验收要求

### 1. 必增单元测试（放在 `events.rs` / `curriculum.rs`）
1. **`curriculum_has_zero_overlap_with_sealed_exam`**：硬断言 `curriculum.rs` 中所有故事人物名、故事分句、过程步骤与 `exam::READING` / `exam::PROCESS` **严格 0 重叠**（直接从代码层面锁死零作弊！）；
2. **`narrative_intra_sentence_turn_and_time_focus_separation`**：验证句内转折（`起初不肯，后来主动同意`）不会因平均抵消而丢失终点态度，且“问起初”与“问后来”产生清晰的相反时间焦点特征；
3. **`process_open_organ1_projection_detects_first_and_last_step_corruption`**：验证接入只读器官 1 3D 投影后，即使首步或末步被替换为小字典 `EventEncoder` 之外的词，也能打破碰撞并精准定位异常步（`step 1` / `step 4`），且原器官 1 记忆房 **0 位翻转**；
4. **`narrative_merge_head_growth_freezes_earlier_cells`**：验证 `MergeHead` 增长新胞时旧胞 IEEE-754 位漂移严格为 `0`，且 `events::gradient_error() < 1e-7`。

### 2. 必跑全部 6 条 Release 验收命令（均退出 `0`）

```bash
cargo build --release --manifest-path hermitcrab_rs/Cargo.toml
cargo test --release --manifest-path hermitcrab_rs/Cargo.toml
./hermitcrab_rs/target/release/hermitcrab_rs test-grade4
./hermitcrab_rs/target/release/hermitcrab_rs test-domain-mining
./hermitcrab_rs/target/release/hermitcrab_rs test-self-review
./hermitcrab_rs/target/release/hermitcrab_rs test-grade5
```

### 3. 交付核对清单
- [ ] 三份封存考卷（`school_grade4/exam.rs`、`school_grade4/causal_exam.rs`、`school_grade5/exam.rs`）`git diff` 严格 **0 字节**，未触碰 C3 封存盲测；
- [ ] 反泄漏单测 `curriculum_has_zero_overlap_with_sealed_exam` 通过；全部解析梯度 `< 1e-7`；
- [ ] `test-grade5` 冲刺目标：**`C18a ≥ 17/20`**、**`C18b ≥ 14/16`**（且错步定位提升），触发 **`[Grade 5] course targets met`**（若严格零泄漏下仍有未达项，100% 诚实汇报，绝不作弊）；
- [ ] 全部既有能力零退化：`C17 ≥ 11/12`、`C19a=16/16`、`C19b=14/14`、`C19c ≥ 15/16`、`C14b=16/20`、`PHYS-02` `32/32 × 4` 裸考、`HIPPO-GEN-02` `61/61` (`half_stitch ≥ 40/61`)、`REL` `max_flipped_bits=0`、`Stress +1/+2` 零写入零漂移、1–4 年级全脑冻结漂移 **`0.0000000000`**；
- [ ] 在 `docs/HERMITCRAB_V3_TEACHER_HANDOFF.md` 末尾追加 `### 11.8 G5-04`，如实记录五年级毕业验收全指标与剩余局限；
- [ ] 仅本地 `git commit`（不提交 `.quickagent/`、`.codex-workspace-mcp/`、`data/`，**暂不 `git push`**）。
