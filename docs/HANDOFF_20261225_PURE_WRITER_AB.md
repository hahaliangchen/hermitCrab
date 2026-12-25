# 交接报告 · 2026-12-25 · 双嘴闭环 + 纯写作 `8L×512D` vs `12L×768D` A/B 实验

> **给家里接手的 AI**：本报告记录截至 `2026-12-25 17:34 CST` 的全部进展与 `10.10.10.201` 上的在跑任务。**不含任何密码/密钥**（SSH 凭据由负责人本地提供）。严禁覆盖正式权重、严禁推送非授权文件、严禁碰 `201` 上无关 Docker 容器或他人 GPU 进程（GPU 0 / 4–7）。

---

## 1. 今天已提交到 `main` 的关键成果

1. **语义眼（`nli_cross_512d.hnli`）+ 防幻觉护栏**：
   - `verify_claim_against_passage` / `summarize_with_nli_guard` 已接入 `hermitcrab_rs/src/v2/mod.rs` 主链（`f9e98bc`、`7d6fd45`）。
   - `zh v4.10`（`8L×512D`, `25.59M` 参数, `51.22 MB` FP16）继续保留为主短答嘴（`audit Group 3 = 9/9`，不碰）。
2. **双嘴协同 + 四类缺口检测闭环（`7d6fd45`）**：
   - 新增可选独立写作槽 `writing_realizer` / `load_writing_realizer_hcr3`（与 `h5.realizer` 短答嘴完全解耦，热插拔不污染 `9/9`）。
   - 新增 `EssayGapKind`（`ChainBreak` / `MissingBeat` / `UnsupportedClaim` / `Contradiction`）、`DualMouthEssayTrace` 与 `compose_essay_dual_mouth`（`compose_essay_closed_loop` 直接委托），严格硬门控字典序挑选 3 个确定性候选（零平均稀释、零硬编码中文词表）。
   - 隔离探针：`hermitcrab_rs/examples/exp_dual_mouth_essay.rs`（`0-bit=(true, 8, 8)`）：
     - `防汛抢排`：`PASS`（2/2, 矛盾=0, 无依据=0, ~3.8s）
     - `节能减排`：`待补证`（3/4, 无依据=4，抓住 `节约资产/减少浪量`）
     - `曹仁南郡决策`：`预警`（抓出 `曹仁宽、太子率水军三千` `N=+4.68` 与戏剧核心矛盾 `决定弃城撤退 ↔ 宁死不弃城` `C=+1.82`）
3. **参数量勘误 & CPU 推理速度估算（实测锚点：Ryzen AI 9 HX 370, 24 线程, `v4.10` FP32 `~9.5 ms/字` / `~105 字/秒`）**：
   - `8L×512D`（当前 `v4.10`）：`25.59M` (`51.2 MB` FP16 / `102.4 MB` FP32) → `~105 字/秒`（Q8 约 `316`）
   - `8L×768D`：`54.12M` (`108.2 MB` / `216.5 MB`) → `~50 字/秒`（Q8 约 `149`）
   - `12L×768D`：`77.72M` (`155.4 MB` / `310.9 MB`) → `~35 字/秒`（Q8 约 `104`）
   - `8L×1024D`：`93.13M` (`186.3 MB` / `372.5 MB`) → `~29 字/秒`（Q8 约 `87`）
   - `12L×1024D`：`135.08M` (`270.2 MB` / `540.3 MB`) → `~20 字/秒`（Q8 约 `60`）
4. **词表归属核对**：
   - 推理层（`.hcv2`）独有一份动态开放词表（`converter` 词级 + `char_converter` 字级 + `hippo_bert` 64D）。
   - `512D` 组共用另一套 `HCB5` 固定 `8,495` 字符表（加 `BOS/SEP/EOS` 共 `8,500`）：`realizer` / `writing_realizer` 复用 `h5.char_to_id` / `h5.id_to_char`；`nli_cross_512d.hnli` 文件头自带同源表。生僻字可能映射 ID `1`。

---

## 2. `10.10.10.201` 纯写作 A/B 实验最新状态（`17:34 CST`）

脚本：`scripts/train_pure_writer_a100.py`（从零训练，**同语料、同种子 `20261225`、`batch_size=96`、`0` 条 `rc_hard_abstain`、`0` 条 `rc_qa`**，过滤 `人工智能/算法/大模型/架构/接口` 等噪声词）。

- 语料规模：`stage_a_total = 165,416` 段（`elementary_yw: 1,315`, `wikihow_zh: 287`, `coig_cqia: 11,187`, `stage_a_native: 152,627`）；`stage_b_train = 100,000`、`stage_b_val = 1,200`。
- 词表对齐：`Vocab=8500 (BOS=8497, SEP=8498, EOS=8499)`，导出标准 FP16 `HCR3` 直接热插拔进 `writing_realizer`。

| 组别 | GPU / 状态 | 参数量 | Stage A Loss (`4 ep`) | Stage B Val Loss (`4 ep`) | 耗时 | 输出路径 (`201`) |
| --- | --- | ---: | --- | --- | ---: | --- |
| **A：`8L×512D`** | GPU 1 / **已完成** | `25.61M` (`51.22 MB`) | `5.1243 → 4.0418 → 3.7074 → 3.5527` | `2.4414 → 2.3584 → 2.2992 → 2.2752` | `1059.3s` | `/root/hermitCrab_v2/checkpoints/exp_pure_writer_ab_512d_8l/pure_writer_512d_8l.hcr` |
| **B：`12L×768D`** | GPU 2 (`PID 2582939`) / **跑第 4/4 轮** (`40.4 GiB, 98%`，预计 `17:36–17:38` 完成) | `77.76M` (`~155 MB`) | `5.0081 → 3.8533 → 3.4895 →` **`3.3027`** | `2.2428 → 2.1309 →` **`2.0620`**（ep3/4，ep4 待出） | ~`2260s` | `/root/hermitCrab_v2/checkpoints/exp_pure_writer_ab_768d_12l/pure_writer_768d_12l.hcr` |

### 已出炉的 A 组（`8L×512D` 喂饱版）盲测观察
- 相比欠拟合首轮（`loss=4.62`, `人工资/二点点`）有明显提升，`坚持的力量` 已能写出连贯句子（*"每天进步一点点，就会发现自己的生活，这样的生活，不仅能让人们在生活中得到满足，还能让自己的生命变得更加丰富"*）。
- **但仍存在跑偏串戏与复读**：`节能减排` 串戏到 `"对日本的影响 / 在日本的影像中"`（`rep4=4`）；`阅读的意义` 复读 `"能不能读懂，能不能读读书"`（`rep4=5`）；`总结·天气防汛` 整段复读；`总结·湿地保护` 准确压缩。
- **B 组（`12L×768D`）Stage A `-0.250`、Stage B ep3 val `-0.237` 的差距很显著**——等 ep4 完结拉回看真实样本文笔。

---

## 3. 回家后给 AI 的直达检查与验收命令

### (1) 查看 `201` 是否已完结 & 读取两份报告
```bash
ssh root@10.10.10.201 "
ps aux | grep train_pure_writer_a100 | grep -v grep || echo 'ALL DONE';
nvidia-smi --id=1,2 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader;
echo '=== 512D ==='; tail -n 30 /root/hermitCrab_v2/logs/pure_writer_ab_512d_8l.log;
echo '=== 768D ==='; tail -n 35 /root/hermitCrab_v2/logs/pure_writer_ab_768d_12l.log;
ls -lh /root/hermitCrab_v2/checkpoints/exp_pure_writer_ab_512d_8l/ /root/hermitCrab_v2/checkpoints/exp_pure_writer_ab_768d_12l/
"
```

### (2) 拉回两份 `HCR3` 权重与 `report.json` 到本地
```bash
mkdir -p checkpoints/exp_pure_writer_ab_512d_8l checkpoints/exp_pure_writer_ab_768d_12l
scp root@10.10.10.201:/root/hermitCrab_v2/checkpoints/exp_pure_writer_ab_512d_8l/* checkpoints/exp_pure_writer_ab_512d_8l/
scp root@10.10.10.201:/root/hermitCrab_v2/checkpoints/exp_pure_writer_ab_768d_12l/* checkpoints/exp_pure_writer_ab_768d_12l/
```

### (3) 在双嘴闭环 + `nli_cross_512d` 审稿器下做同题对照
```bash
SHORT_HCR=checkpoints/exp_chinese_realizer_v410/chinese_realizer_512d_v410.hcr \
WRITER_HCR=checkpoints/exp_pure_writer_ab_512d_8l/pure_writer_512d_8l.hcr \
./hermitcrab_rs/target/release/examples/exp_dual_mouth_essay

SHORT_HCR=checkpoints/exp_chinese_realizer_v410/chinese_realizer_512d_v410.hcr \
WRITER_HCR=checkpoints/exp_pure_writer_ab_768d_12l/pure_writer_768d_12l.hcr \
./hermitcrab_rs/target/release/examples/exp_dual_mouth_essay
```
*(若本地未编 release，先 `cargo build --release --manifest-path hermitcrab_rs/Cargo.toml --example exp_dual_mouth_essay`。)*

---

## 4. 下一步建议路线
1. 先看 B 组（`12L×768D`）完结后的 **`report.json`、`rep4`、无依据/矛盾数** 与真实文笔：
   - 若 `12L×768D` 明显消除 `"对日本的影响 / 能不能读读书"` 这类跑偏复读，就说明独立 `12L×768D` 写作嘴路线成立；后续可给 `realizer.rs` 加 `INT8/Q8` 解码加速（`35 → ~104 字/秒`）；
   - 若 `12L×768D` 仍明显跑偏，再在空闲卡补跑 **C 组 `8L×1024D`（`93.1M`）**，并扩充纯散文/议论文语料（当前 `stage_a_native` 仍含大量维基百科碎片）。
2. 顺手修掉 `compose_essay_dual_mouth` 的已知小瑕疵：剔除首句幻觉做修补时保留主题锚头，避免 `theme_ok` 掉为 `false` 导致硬门控丢弃更干净的修补稿。
3. 中期方向：准备「最小改动对比 + 改动理由」语料（如「僧推/敲月下门」），把修辞与推敲真正作为**多维约束反事实推理**接入推理层与独立「感」中枢（器官 3）。

---

## 5. 附记：关于昨天（`12-24` `14:17`）`201` 停容器核查
已全量核查两个会话日志（`3f276812-...` 与 `51c75469-...`）及 `journalctl -u docker`：昨天 `14:14:58–14:30:00` 本会话未连过 `201`，未执行任何 `docker stop/kill/systemctl`。但 `201` 在 **`14:18:07–14:19:09 CST`** 确实有 7 个容器被手动停掉（日志 `hasBeenManuallyStopped=true`，非 OOM、非宿主机重启）。**未擅自重启上述容器。**
