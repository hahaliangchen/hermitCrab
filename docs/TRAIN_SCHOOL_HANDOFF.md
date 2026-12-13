# 寄居蟹训练与开发交接

2026-12-14 更新见[逐层反哺和复测](../data/grade1_qa/CASCADE.md)与[架构第 13 节](HERMITCRAB_TRAIN_SCHOOL_ARCHITECTURE.md#13-整题经验逐层反哺)。下文保留上轮记录，当前课堂已将整题经验逐层传到关系复核和海马体。

2026-12-13，代码版本 `9036b3f`。本轮目标是让学生在老师只批对错的条件下，利用已经验证的局部关系复查整题，并在另一题独立应用。当前一年级读者输出原文选句，尚不能自由组织语言解释自己的推理。

## 先读结论

- 使用完整原训练集时，五种子一年级练习从 310/320 到 313/320，无老师复试仍为 31/260。
- 先学每四篇的前三篇，第四篇逐题批改。课堂首答从 4/80 经前题经验到 6/80，老师批改后达到 39/80。只删除被否定项也有 36/80。无老师复试从 43/260 到 44/260，改对两次，改错一次。换位题仍为 0/20。
- 另例实验里，学生问了 12 次，其中 6 次仅因共词“了”找到另一题。允许追问的组比不追问组在课堂多对 1 题，复试少对 2 题。当前证据支持有限的当题纠错，尚未验证稳定迁移。各模式的初训材料不同，只比较同一模式的成对结果。

下一轮优先验证**学生能否判断另一道题的经验适不适用于当前分歧**。暂不扩大语料，不把开房数、提问数或课堂改对数作为优化目标。完整结果见[整题课堂报告](../data/grade1_qa/CLASSROOM.md)，另有[运行记录](../data/grade1_qa/classroom_runs.txt)和[韩信与教材接线核查](HANXIN_GRADE1_TEACHER_AUDIT.md)。

## 从干净检出开始训练

在仓库根目录运行 PowerShell。使用 Rust 稳定工具链和本机 C/C++ 构建工具，启用随依赖编译的 SQLite。首次使用先获取锁文件列出的依赖，已有缓存时跳过第一条。基础命令只使用 CPU。

```powershell
cargo fetch --locked --manifest-path hermitcrab_rs/Cargo.toml
$env:RAYON_NUM_THREADS = "5"
$env:CARGO_PROFILE_RELEASE_LTO = "false"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
cargo rustc --release --offline --locked --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- -Copt-level=1 -Ccodegen-units=64
if ($LASTEXITCODE) { throw "构建失败" }
$exe = ".\hermitcrab_rs\target\release\hermitcrab_rs.exe"

# 先跑一个种子，检查原词定位及新旧入口
& $exe train-school hanxin --audit 31
& $exe train-school grade1 --primer --tutor-split --check-context --audit --show 31

# 再运行完整对照。省略种子会依次运行 31、57、101、2048、20261213
foreach ($mode in @("--tutor","--tutor-split","--tutor-bank")) {
    & $exe train-school grade1 --primer $mode --audit --check-context --show
    if ($LASTEXITCODE) { throw "课堂失败 $mode" }
}
```

运行时按当前课程重建记忆和局部参数。命令退出后整题历史不会自动进入新进程。可在命令末尾追加 `| Tee-Object -FilePath <日志路径>` 保存记录，日志应放在训练输入以外。历史韩信阶段实验另用 `& $exe test-event-attention --recursive --abstract --cycle 31`。统一入口的韩信复试与带本题批改的历史实验评分条件不同，详见[当日复盘](HANXIN_CYCLE_REVIEW_20261213.md)。

| 开关 | 本次要查的内容 |
|---|---|
| 不加课堂开关 | 保留原始主线。可在相同种子下对照原答 |
| `--primer` | 先学启蒙，再向一年级提供原有参数与关系操作数。两门课分别建整题经验 |
| `--tutor` | 在原训练题完整练习后复查遗留错误 |
| `--tutor-split` | 按篇留出四分之一只参加课堂，观察初答和修订 |
| `--tutor-bank` | 每四篇取两篇初训、一篇另例、一篇课堂。自动运行同一底座的禁止追问组 |
| `--audit` | 检查初读稀疏与稠密是否相符，记录整块、细读不拆和动态展开三组提交 |
| `--check-context` | 追加换位题，专查相同候选句在不同前文下能否改变选择 |
| `--show` | 逐题打印初答、异路、另例、复交、暂存及复试改答 |
| `--no-reread`、`--no-feedback` | 分别诊断关闭作答时的细读、关闭既有层间部分回传和课程固化。整题课堂有自己的开关 |

### 数据如何进入模型

1. [教师手册](../data/grade1_qa/README.md)列明 TSV 格式。读文是课名和正文，训练对是课名、问题和能从原文依次抽出的答案。正文和问题进入分词及记忆。示范答案给原有监督训练，课堂只返回学生实际提交的真假。篇名只用于索引、隔离和评分。
2. 先划篇再创建读者。留篇和另例不能偷渡进初训。复试用 `review.tsv`、`transfer.tsv`、`life/check.tsv` 与相应题本。严禁递归扫描目录当语料，目录同时包含批改依据、预测和诊断日志。开发时已反复看过这些复试题，成绩只作回归。
3. 每条输入保留实际词位。海马体、原词、读出及动态关系坐标保持独立。局部 81×81 可以多轮练习，进入新课程不应无差别重训全部记忆。当前实现仍有按课程批量构建的部分，不能将这轮结果宣传为长期在线学习已经完成。

## 代码从哪里查

| 环节 | 入口 | 出问题时先查什么 |
|---|---|---|
| 训练分派和题本隔离 | [main.rs](../hermitcrab_rs/src/main.rs)、[grade1_qa.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa.rs) 的 `classroom`、`Reader::learn`、`answer_all`、`grade` | 留出篇是否早于分词排除，老师是否在整组交卷后才打开考试依据 |
| 分词、词位和空间 | [lexicon.rs](../hermitcrab_rs/src/domain_mining/lexicon.rs)、[blocks.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/blocks.rs)、[events.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events.rs) | 陌生词是否可定位，重复词是否仍有各自位置，是否混加不同基底的向量 |
| 关系调度与记忆 | [course.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/course.rs)、[agenda.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda.rs)、[tutor.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/known/converge/agenda/contrast/equivalent/third/experience/uncertainty/tutor.rs)、[consolidation.rs](../hermitcrab_rs/src/hippocampus/consolidation.rs) | 片段确认与整题通过要分开看。冲突缺对照时不启动几何扩容 |
| 局部矩阵与跨句 | [independent.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/independent.rs)、[bidirectional.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional.rs) | 底层选句、中层响应、上层改变和回放否决。检查一条链有无沿自身回环作证 |
| 读不懂时拆分 | [reread.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/reread.rs) | 区分请求、实际拆分、层次、改答。检查超过窗口是否保留上次判断 |
| 整题反馈 | [seminar.rs](../hermitcrab_rs/src/real_recursive_flywheel/self_explanation/events/grade1_qa/bidirectional/seminar.rs) | `Trace::observe` 产生真实读法，`Teacher::mark` 只批已交句和整题，`Student::ask` 寻找可区分的观察，`practice` 只复交一次，`remember` 和 `adapt` 分别保留经验及试调局部副本，`replay` 在另一题重算 |

三个容易漏掉的边界。低层的“待问”与“课堂追问”有各自的触发和计数。课堂试调即使通过也只更新本课程副本，尚未继续传到关系层和海马体。不同读法可能共享同一条底层路径，不能因它们同意就把支持数翻倍。其他架构细节见[模型架构](HERMITCRAB_TRAIN_SCHOOL_ARCHITECTURE.md)。

## 下一轮怎么做

先只动一个环节，固定现有语料、种子、分篇与批改次数。每次测试都保存失败题，不能只摘成功轨迹。

1. **验证追问的条件**。目前同词即可召回，而“开会地点”和“大雨点儿”能共用“点”。让学生分别移去疑似成分，记录本题和另例中哪两条路径的选择随之改变。再用来源独立的自然对照复核这种差异，答错时尝试推翻“这两题可以互相作证”的假设。不要手列停用词、指代位置或同义词表。
2. **保留不确定性**。把问题分成没有可比较方案、方案可区分但缺少证据、不同观察互相冲突。程序老师可只答学生已提出的观察是否成立。另例的错不能直接判本题的路线错。对照“不开追问”“现有追问”“经过条件复核的追问”，分别数改对、改错、改后仍错以及拒答。
3. **再验证逐层反哺**。由已通过的整题修订提名实际用过的关系与位置，按已有原文复核机制逐层验收。用同一条材料的多个视图只能得到一个来源。检查独立来源、旧例和反例后再考虑捷径。遇到冲突先查对照是否成立，几何证书支持才试 +3D。失败保留历史，禁止把整题答案直接写成关系标签。
4. **衡量是否学会**。先看下一道没批改过的题，再看同课、新课、换位的成对结果。单独报告关闭某环节的变化，不以局部 loss 或课堂答对率替代复试。若新课和换位仍无稳定改善，复查路径和材料可辨识性，再决定是否补充少量自然问答。开放式自解释另设评价，不能把选出原句等同于自解释。

### 交付前检查

```powershell
cargo test --locked --offline --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- --test-threads=3 self_explanation:: hippocampus:: matrix81_learning_sim::tests domain_mining::
cargo test --locked --offline --manifest-path hermitcrab_rs/Cargo.toml --features rusqlite/bundled -- --test-threads=3 occurrence_frame_preserves deep_multihop_qa_sim::tests qa_reasoning_sim::tests relation_inference_sim::tests hierarchy_cot_sim::tests
```

本轮两批定向测试分别通过 92 项和 5 项，未运行全仓全部测试。韩信统一入口种子 31 常规 30/30，组合 5/6。每次换训练入口都应核对以下记录。

- 学生先提交，老师后批改。空答不透露遗漏数量。题本与另例互斥，不能重复探问同一另例。
- 记录初答、候选路径、老师返回的具体比特、保护的原句、被否定的错误、复交及回退原因。
- 统计是否真正形成独立另例、是否实际改变下一题、是否保住旧例。即使计数为零也保留报告。
- 旧训练步骤仍可单独复现。记录当前版本、种子、开关和分母，区分默认行为与实验开关。
