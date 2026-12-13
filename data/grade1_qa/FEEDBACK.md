# 逐层反哺与海马体复用

本页是原文冲突接入分房之前的对照。后续实现和复测见[统一训练架构](../../docs/HERMITCRAB_TRAIN_SCHOOL_ARCHITECTURE.md)。

2026-12-13。使用仓库现有教材，从空白模型开始。没有增加训练样本、人工关系类别或虚词表。[运行摘录](teacher/feedback.txt)和[改动前的海马体检查](MEMORY_AUDIT.md)分开保存。

## 训练与作答

1. [海马体](../../hermitcrab_rs/src/hippocampus/consolidation.rs)按句房的右手基底还原词位坐标。输入时按同词的左右邻词查找，多个同等匹配的位置不一致就放弃位置，只有结构候选不一致就放弃结构候选。原词、位置、由替换框产生的候选各用单独的 3D 操作数进入 [81×81](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs)。未匹配的词照常保留。没有把召回的整句话当答案。
2. [一年级适配](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs)用原短语和海马体分出的词构成可学片段。独立单字仍有机会出现。两个实验组都使用这套分词和位置输入。
3. [跨句回传](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs)先根据顶层误差更新中层，再按更新后的中层继续传到底层。遮住目的句自身的回路。每次尝试只接受降低训练平方误差且保住已检查的各层正确判定的更新。种子 31 原课的中层更新使上层训练误差从 14.509387 降至 14.473439。种子 101 原课回退了中层更新。
4. 一年级中，老师认可的正选句还要经中层、底层各自选中，才能提名该句上实际挂接的模型读出。韩信任务直接从事件读出开始。两者都由[关系复核](../../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/tutor.rs)从发现集的正确路径提出条件，在训练原文里核查，底层用正常和匿名两个视图独立重读。命中的条件至少要有两份发现来源、一份独立复核来源，且无反例，才允许保存可逆 SO(3) 映射。问答按原句去重，韩信按原事件去重。训练轮次、推测、考试答案都不增加支持。
5. 推理先形成当前输入的首条路径。条件、位置、旋转往返、原文复核和当前路径一致时，才跳过对应关系的第二次搜索。遇到冲突或缺条件仍然探索。审计时额外关闭捷径重算，对比标签和待提问文本。原句房与旧位置记录保持不变。已学捷径目前随本次课程保留，只对同一套冻结读出有效，未跨进程保存。

## 五个种子的对照

种子依次为 31、57、101、2048、20261213。关闭组使用 `--no-feedback`，保留原有跨句回传和新接入的前向输入，关掉新增中层更新和海马体固化。下表按相同题目重复五次累计。访问数统计关系搜索访问的节点，不包含训练、复查原文、审计重算等时间。

| 任务 | 整题正确，关闭和开启相同 | 关闭时访问 | 开启时访问 | 跳过二次搜索 |
|---|---:|---:|---:|---:|
| 韩信常规 | 150/150 | 10405 | 6044 | 328 |
| 韩信组合 | 23/30 | 1943 | 1833 | 7 |
| 一年级原课练习 | 292/320 | 115203 | 115203 | 0 |
| 一年级原课复测 | 24/260 | 26658 | 26658 | 0 |
| 原课加已有生活问答练习 | 386/440 | 226331 | 223577 | 35 |
| 原课加已有生活问答复测 | 17/260 | 36637 | 36637 | 0 |

韩信组合按种子为 5、3、4、5、6 题正确。五次分别固化 45、47、46、45、45 条条件。组合题中还有 43 次命中经核查后继续探索。常规和组合的节点访问分别减少 41.9% 和 5.7%，不能据此推算端到端耗时。

## 一年级具体学到了什么

原课每个种子都固化 0 条。种子 31 有 76 个老师认可的正选句通过三层选句判定，可提名 295 个问句和读出组合。关系核查还要从路径正确的发现集样例出发，这个集合与提名集合的统计口径不同。发现集检查的 228 个读出中有 71 个证据不足，157 个有冲突，0 个可进入固化。海马体没有拿到可供复用的完整证明。

加已有生活问答后，每个种子固化两条。种子 31 的原文条件如下。

| 模型找到的输入条件 | 读出 | 发现来源 | 复核来源 | 结果 |
|---|---|---:|---:|---|
| 纸条 | 纸条 | 2 | 1 | 可复用 |
| 水、碰到同时出现 | 水面 | 2 | 1 | 可复用 |
| 喝水 | 低下头 | 2 | 0 | 暂缓 |

这张表来自审计输出。输入条件与读出仅代表教材中的局部关联。两个可复用条件都没有让学生学会解释乌鸦喝水。原课五个种子中仍有两次追问“了”。在原课种子 20261213 和生活问答种子 101 下，开启反哺之后各少选了一句背景，仍然多选“乌鸦起初喝不到水”，漏选“水面一点点升高了”。生活问答种子 57 的拔萝卜题也少选了一句无关内容。两套教材逐题比较仅这三份回答变化。三次均在复测未命中捷径时发生，来自中层更新及其后续回传。

同课、新课、换位三组复测分别有 32、16、4 题。原课累计整题正确 14/160、10/80、0/20，加入生活问答后为 10/160、7/80、0/20。固定权重，仅遮掉选句端的海马体位置和结构候选，原课改变 29/1350 个候选句的判定，生活问答改变 31/1350 个。改变判定只能说明参与计算，无法单独证明增益。

另跑了种子 31 的两项只读诊断。把海马体句房坐标清零并重建选句索引，原课 270 个候选句有 266 个分数变化、3 个判定变化，加生活问答后为 264 个和 3 个。旧 Brain 的语义分房在这两套一年级材料中仍得到 0 间房、0 条跨房路径。韩信对照为 11 间和 7 条。局部结构候选与旧语义分房是两条不同的输入通道。

## 复现

从仓库根目录运行。第一次用五个默认种子，追加单个数字可只跑一个种子。复测答案只在提交后评分。日志中每种课程的关系调度依次对应全部练习、同课、新课、换位，生活问答的练习成绩分两行打印。

```powershell
$env:CARGO_PROFILE_RELEASE_LTO = "false"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
cargo rustc --release --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- -Copt-level=1 -Ccodegen-units=64
$exe = ".\hermitcrab_rs\target\release\hermitcrab_rs.exe"
& $exe train-school grade1 --check-context --audit --show
& $exe train-school grade1 --check-context --audit --show --no-feedback
& $exe train-school grade1 --check-context --audit --show --life-qa --keep-rounds
& $exe train-school grade1 --check-context --audit --show --life-qa --keep-rounds --no-feedback
& $exe train-school hanxin --audit
& $exe train-school hanxin --audit --no-feedback
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- self_explanation:: hippocampus:: matrix81_learning_sim::tests
cargo test --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- --ignored --nocapture grade1_qa::bidirectional::memory_audit::
```
