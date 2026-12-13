# 一年级问答中海马体和关系房的实际参与情况

这是接入位置向量和结构候选之前的基线。修改后的路径和对照见[逐层反哺](FEEDBACK.md)。

2026-12-13，种子 31，原练习频次。只加了测试探针，训练材料、推理逻辑和权重更新方式不变。[原始输出摘录](teacher/memory_audit.txt)

## 从海马体到注意力

1. [Reader::learn](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L177)把短读逐句展开，接上训练问句，调用 [SlimHippocampus::from_corpus](../../hermitcrab_rs/src/hippocampus.rs#L318)。每行各自建房，记录分词、房内词位、3D 坐标、词出现过的房数和左右邻接索引。房内坐标由房间基底与词位决定。房间之间没有存储篇章先后或问答配对。配对由后面的训练代码使用。
2. 海马体可以按需计算结构替换候选。原课在「拉着」前找到了「老婆婆、小姑娘」，也在「水面」的位置提出了「把、黄叶」。这些候选表示局部结构相似，不能直接认定语义相同。正常问答流程没有调用 `extract_relation_sets`、`analyze_structure` 或 `recall_top_k`。下表中的候选来自额外的只读查询。
3. [Brain 的分房逻辑](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation.rs#L33)重新扫描句房原文。至少两个字符的片段须有多样的左右边界。两个片段要在至少两种完整前后文中互换，且每种前后文合计至少两个字符。只有通过这些筛选才建立初始关系房。后续找映射时还需要同一条记录内的相邻分句。跨句号的事件在切句后已经分属不同记录。这里没有使用原先独立实验中的 `VConflictSplitRoom`、`RelationInferenceZone` 或大语料聚类器。
4. [问句编码器](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs#L159)可接收 Brain 的房内向量和跨房推断标签，也从训练问句另学邻接和位置标签。[独立注意力](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs#L49)确实有读取这些操作数的通道。一年级两档实际命中房向量和跨房推断标签均为零。原课 52 道复测题上，独立遮掉问句上下文标签能改变 8008 个底层读出中的 7392 个分数。这里对每道原始问句遍历所有冻结读出，计数不等同于按需调度的实际调用数。
5. [选句编码器](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L197)另建，初始房向量表和推断表为空。选句用海马体分词，按词形哈希和种子产生地址。这里的 `postings` 只记同一输入中相同词出现的位置。[挂接](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs#L112)写入 `prior` 的来源是问句预测的答案片段所对应的读出方向。即使操作数名为 `Frame::Room`，也不能据此认定它来自海马体的句房。
6. [提问](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/ask.rs#L267)在预测后文和核查结果上选择问题。原课「了」在 41/149 个房间里作为独立词出现，43 个词位中有 42 个被结构分析归为固定位置，1 个可替换。这个判断使用频率阈值和候选数量，不代表已经学懂时态或完成义。单字仍可由问答适配器作为预测目标，提问时未参考上述判断。

## 观察值

| 训练材料 | 句房 | 词形 / 多字 | 词位 | 结构替换候选组 / 涉及词形 | 可复用片段 | 共用过完整前后文的词对 | 关系房 / 跨房路径 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原课 85 句及 64 问 | 149 | 382 / 160 | 934 | 207 / 143 | 131 | 0 | 0 / 0 |
| 加生活短读和问答，共 126 句及 88 问 | 214 | 512 / 255 | 1291 | 298 / 205 | 198 | 1 | 0 / 0 |
| 韩信旧知识对照 | 137 | 未统计 | 未统计 | 未统计 | 141 | 27 | 11 / 7 |

生活材料中唯一共用过完整前后文的词对是「升高、怎样变」，仅一次。韩信语料有 8 对通过筛选。韩信六题中，问句工作台收到 32 个房向量操作数和 16 个推理标签，分别遮掉两类输入都能改变 102/102 个底层读出的分数。这里只检验数值参与，不表示每个读出的最终选择都会改变。

韩信实验的 H、G 属于冻结读出之后的高层抽象。原课唯一的 H 包含「察、观」两个字，补课后此种子没有 H。两档都没有 G。这些统计与海马体句房数、Brain 的关系房数分开计算。

## 同权重遮挡

每档独立训练后，用同课 32 问、新课 16 问、前文换位 4 问，共 270 个候选句。用完整两跳计算比对上层分数的二进制值，并核对过阈值 0.5 的选择。全程未加载复测评分答案。

| 单独遮掉的信息 | 原课改分 / 改选 | 补课后改分 / 改选 |
|---|---:|---:|
| 海马体句房基底及词位 3D 坐标 | 0 / 0 | 0 / 0 |
| 跨句共词连接 | 239 / 11 | 237 / 5 |
| 问句预测的答案片段向量 | 142 / 3 | 135 / 0 |

坐标在独立、同词表、同位置的海马体副本上清零，仅用于推理期比较。两档中独立查询的前五项召回分数或排序均有 52/52 次变化。保留分词，模型最终选句分数均无变化。该对照无法衡量分词本身的贡献。原课乌鸦题的「水面一点点升高了」原分 0.013820，遮片段后为 -0.005429，补课后分别为 0.095028 和 0.084314。该句在选句范围内，得分一直未过阈值。

## 复现

[测试探针](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/memory_audit.rs)只在测试构建中编译。以下两项为独立诊断，默认不参与普通测试。

```powershell
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- trace_grade1_memory --ignored --nocapture
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- trace_memory_thresholds --ignored --nocapture
```
