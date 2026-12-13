# 从韩信六题到一年级，谁在什么时刻教学生

2026-12-13。对照本次对话、[韩信分阶段记录](EVENT_ATTENTION_HANXIN.md)、[闭环复盘](HANXIN_CYCLE_REVIEW_20261213.md)和[教材架构](HERMITCRAB_TRAIN_SCHOOL_ARCHITECTURE.md)。本次只核查和复跑，未调整训练或语料。

## 先分清三件事

* **再查一条路**可以发生在初答正确时。保留原结果，屏蔽它依赖的单元，从其余关系中找独立解释。另一条路得出相同结果才有机会抽象共性，分歧则需要查条件。已熟练且复核无冲突的关系可以略过重复搜索。
* **知道哪里还缺证据**靠对比原文、成功路径、失败路径和干预结果。证据不足、结果矛盾、路径从未访问、访问过但没影响结论，要分开记。即使所有层都同意，也可能一起答错。老师的否定提供一条独立的重查理由。
* **从反馈中学习**要求留下批改前的草稿、实际依赖和老师的有限判断。学生保护已通过的部分，比较旧例，自行提出新候选。修订还要能在下一题没有老师时产生可检查的作用。拆词、交换词位、停用单元都是试验，不能增加证据来源。

## 韩信做过的试验和当前的边界

各行来自不同时期的对照实验。一次训练命令不一定执行所有实验。

| 韩信的动作 | 一年级当前走到哪里 |
|---|---|
| 保留原词和位置，关系单独参与计算。按已知条件找另一条路，检查弱关系，尝试从多条路径抽象 H、G | 课程共用搜索、位置绑定和关系抽象，随后给候选句挂接读出。整题选句没有保存对应的两条独立解法及其依赖 |
| 保存成功与失败的实际提交，对照共同旧事件。去成分、换位置、停用单元查差异。两条都错时保护其余结论，屏蔽两路依赖找第三路 | 底层 Tutor 有训练路径回放。整题细读仅在空答或跨层判断不同等情况下触发。审计时的子词遮盖只记统计，不进入纠错经验 |
| 由缺失的条件或未经验证的判断产生疑问，选能区分候选的观察。查另例，追问，允许全部解释失效 | 训练遮词时有自动老师查另例。实际答题时，底层的待问字符串只进入输出和计数，未收到答复，也未据此调度整题复查 |
| 另例否定后从差异构造候选。冻结空间确实不能兼容时才试 +3D。验证局部开关和指代，回放旧题，失败回退 | 课程有遮词和原文复核两个入口。整题细读发生在课程反哺之后，其成功或失败不会沿本轮反哺路径返回 |
| 把批改过的经验用于后题，分别测首答、老师反馈后修订、后续无老师复试 | 教材有已标注的问答练习、层间误差回传、旧例保护和冻结后打分。缺少整题提交、有限批改、学生复盘、再独立应用的连续记录 |

### 老师的权限曾经变过

早期[主动探索](EVENT_ATTENTION_HANXIN.md#一次批改后的主动探索)实验退回错误提交和漏答数量。[双错试验](EVENT_ATTENTION_HANXIN.md#老师只否定两条路径后能否找到第三条路)只否定学生已提交的两路。[经验试验](EVENT_ATTENTION_HANXIN.md#保留错解并迁移纠错经验)只批已交的完整后文及整题，白卷只知道整题错，最多一次修订。未交的部分不提示。另例试验以独立故事回答学生的观察，同一来源追问多次只算一次。上述结果不可合并为一条学习曲线。

经验试验中，只用旧成功记录为 22/30，加前题已验证的纠错经验为 26/30，再允许本题批改为 29/30。后来分房回放在六题上仍为 26/30。历史记录未证明理解动机或情绪。

## 种子 31 的现场核查

在仓库根目录运行已构建的 release 程序。

```powershell
$env:RAYON_NUM_THREADS = "5"
& .\hermitcrab_rs\target\release\hermitcrab_rs.exe train-school grade1 --primer --audit --check-context --show 31
```

| 日志项目 | 启蒙 | 一年级当前课程 |
|---|---:|---:|
| 训练路径通过 / 初错 / 修正经验 | 47 / 1 / 0 | 64 / 0 / 0 |
| 练习整题通过 | 48/48 | 62/64 |
| 遮词尝试 / 生成问题 / 匹配另例 | 306 / 26 / 0 | 435 / 0 / 0 |
| 去重冲突 / 发现集缺一侧 / 无独立对照 | 29 / 10 / 19 | 82 / 7 / 75 |
| 经原文复核进入几何检查 | 0 | 0 |
| 当前课程指针 / H / G | 5 / 4 / 0 | 0 / 0 / 0 |

一年级当前课程的统计不含启蒙前置课程额外挂接的操作数。82 个冲突都停在几何检查前。这里没有证据说明 3D 容量已经耗尽。

同课、新课、换位的待问计数为 11、7、4，合计 22/52，当前课程原文确认计数均为 0。整题复测为 6、2、0 题正确。遮词时的问题和答题时的问题属于不同阶段。

“乌鸦怎样喝到了水？”的实际待问是“老师，能给我另一个例子，沿用「乌鸦怎样喝到了水？」的句式，让我看出「乌鸦」是否成立吗？” 学生多选了起初喝不到水，漏选水面升高。这个待问没有区分两个不同的选句方案。错因来自事后核对，不能直接送回学生。

## 可定位的断点

1. [curriculum](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L86) 把问题作为事件，训练答案拆成去重的短句和词块。[Tutor::fit](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/tutor.rs#L245) 批改时又只取冻结读出可以表达的部分。因此底层通过不能保证全文选句完整。
2. [Graph::assemble](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L54) 先让课程读取问题，再将片段挂接到候选句。[Tutor::read](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/tutor.rs#L316) 提问时还没有看到最终选句之间的分歧。
3. [Loop::fit](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L668) 先反哺再训练细读。[Detail::fit](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs#L133) 在训练中对所有可切分的行构造视图，沿用原训练选句标签。按需限制发生在作答时。
4. [Loop::answer](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs#L691) 统计待问，[Detail::resolve](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs#L255) 用当前切法和两层结果更新提交。[answer_all](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L373) 后的评分保持冻结。正式考试继续隔离答案。需要补课的地方在训练阶段。

## 下一次验证应留下什么

只用训练题安排交互练习，保留未参与反馈的复试。逐题核查初答和依赖、触发原因、老师实际返回的比特、学生保留和排除的部分、主动查找的其他来源、修订与回退，以及对下一题的影响。老师可以评价问题是否区分了学生自己的假设。没有独立证据时保留疑问。不得把答案拆成学生没提过的提示，也不能通过遍问所有候选来套取答案。
