"""End-to-End 10-Pillar Verification Suite for the Unified `InvertedCortexBrain` Core."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.inverted_brain_core import InvertedCortexBrain


def main() -> None:
    brain = InvertedCortexBrain()
    print(f"[BOOT] InvertedCortexBrain ready in {brain.boot_ms:.2f} ms")
    assert brain.boot_ms < 200.0, f"boot too slow: {brain.boot_ms}"

    checks: list[tuple[str, bool, str]] = []

    # 1. 3×6 2-Hop Kinship Deduction
    r1 = brain.ask("鲧的孙子是谁？", use_neural_cache=False)
    checks.append(("1. 3×6 二跳多跳推理 (鲧→禹→启)", r1["answered"] and "启" in r1["answer"], f"{r1['ms']:.2f}ms | {r1['answer'][:45]}"))

    # 2. Embodied Sensory Physics Vectors
    r2 = brain.ask("昨天加2天是哪天？", use_neural_cache=False)
    checks.append(("2. 感官时间向量 (昨天+2天=明天)", r2["answered"] and "明天" in r2["answer"], f"{r2['ms']:.2f}ms | {r2['answer'][:45]}"))

    # 3. Post-Localization m×m Event Self-Attention
    r3 = brain.ask("鸿门宴的人物有谁？", use_neural_cache=True)
    ok3 = r3["answered"] and all(p in r3["answer"] for p in ("刘邦", "项羽", "张良", "樊哙", "项伯", "项庄", "范增")) and ("韩信" not in r3["answer"])
    checks.append(("3. 定位后 m×m 自注意力 (鸿门宴七大主角)", ok3, f"{r3['ms']:.2f}ms | {r3['mode']}"))

    # 4. Sparse Neural Afterglow L1 Speedup
    r4 = brain.ask("范增在鸿门宴占比多少？", use_neural_cache=True)
    ok4 = r4["answered"] and "4.2%" in r4["answer"] and r4["ms"] < 5.0
    checks.append(("4. 稀疏神经余辉 L1 热命中提速", ok4, f"{r4['ms']:.2f}ms | {r4['mode']}"))

    # 5. Trained 0.32 KB 3×6 Contrastive Attention Drift (Zero Triples!)
    r5 = brain.ask("项庄舞剑", use_neural_cache=False)
    ok5 = r5["answered"] and "项伯" in r5["answer"] and "樊哙" in r5["answer"] and "闻鸡起舞" not in r5["answer"]
    checks.append(("5. 训后 0.32KB 3×6 零三元组注意力漂移", ok5, f"{r5['ms']:.2f}ms | {r5['answer'][:50]}"))

    # 6. 12,000-Dim Progressive 3-Band Cortex + Early Exit
    cortex = brain.get_progressive_cortex()
    r6 = cortex.progressive_match(["刘邦", "打败", "项羽"], skip_empty_chunks=False, record_activation=False)
    ok6 = r6.total_dims == 12000 and r6.early_exited and r6.dims_scanned < 1500 and r6.top_hits[0][0] == "刘邦打败项羽"
    checks.append(("6. 12,000维 3维分块无损早停", ok6, f"{r6.dims_scanned}/{r6.total_dims} dims ({r6.scan_ratio*100:.1f}%) | {r6.elapsed_ms:.3f}ms"))

    # 7. Self-Chunked 3-Band Commonsense RAG (90,975 chunks)
    r7 = brain.ask("下雨天出门为什么要带伞？", use_neural_cache=False)
    ok7 = r7["answered"] and "挡雨" in r7["answer"] and r7["ms"] < 50.0
    checks.append(("7. 9万块自控常识 RAG 推理重述", ok7, f"{r7['ms']:.2f}ms | {r7['answer'][:45]}"))

    # 8. 10-Primitive Martial-Arts Action Agent Kernel (External Workspace Tool)
    r8 = brain.ask("列举 bert-simple 里行数最多的 5 个 py 文件", use_neural_cache=False)
    ok8 = r8["answered"] and ".py" in r8["answer"]
    checks.append(("8. 10元动作 Agent 外调代码库", ok8, f"{r8['ms']:.2f}ms | {r8['mode']}"))

    # 9. Story Dissection (Emotion Curve & Thrill ΔV) + Gen-2 Zero-Template RAG Original Invention
    r9a = brain.ask("分析负荆请罪的爽点和情绪曲线", use_neural_cache=True)
    r9b = brain.ask("用智谋逆袭编一个关于种苹果的果农的故事", use_neural_cache=True)
    ok9 = (
        r9a["answered"]
        and "格局反杀" in r9a["answer"]
        and r9b["answered"]
        and "二代去骨架创作自检" in r9b["answer"]
        and "苹果" in r9b["answer"]
    )
    checks.append(("9. 拆书学爽点 + 二代去骨架 RAG 编原创故事", ok9, f"dissect={r9a['ms']:.1f}ms, compose={r9b['ms']:.2f}ms"))

    # 10. Honest Abstention on Unseen Nonsense
    r10 = brain.ask("外星人在火星上开了一家奶茶店吗？", use_neural_cache=False)
    checks.append(("10. 未知事实诚实拒答 (零幻觉)", not r10["answered"], f"{r10['ms']:.2f}ms | {r10['answer']}"))

    # 11. Trained 0.65 KB 3×6 Contradiction-Detector Head (Conflict Catch + Consistent No-False-Alarm)
    r11a = brain.ask("「刘邦在鸿门宴上杀了项羽」和「项羽在鸿门宴上放走了刘邦」矛盾吗？", use_neural_cache=False)
    r11b = brain.ask("「刘邦赴鸿门宴拜见项羽」和「刘邦带张良樊哙赴鸿门宴拜见项羽并脱身」矛盾吗？", use_neural_cache=False)
    ok11 = (
        r11a["answered"]
        and r11a.get("contradiction_detail", {}).get("is_contradiction") is True
        and r11b["answered"]
        and r11b.get("contradiction_detail", {}).get("is_contradiction") is False
    )
    p_a = r11a.get("contradiction_detail", {}).get("contradiction_prob", 0.0) * 100
    p_b = r11b.get("contradiction_detail", {}).get("contradiction_prob", 0.0) * 100
    checks.append(("11. 训后0.65KB 3×6矛盾嗅觉头", ok11, f"冲突P={p_a:.1f}% vs 一致P={p_b:.1f}% ({r11a['ms']:.1f}ms)"))

    # 12. Trained 0.32 KB 3×6 Code Blueprint Radar (Rust + Python Agent Localization)
    r12 = brain.code_blueprint.locate_feature_code("持续动态后训练的冲突法庭和 EWC 在线微调代码在哪？", repo_id="bert-simple", top_k=3)
    ok12 = bool(r12.get("ok")) and any("continual_posttrain.py" in x["file_path"] for x in r12.get("results", []))
    top_loc = r12["results"][0]["location"] if r12.get("results") else "none"
    checks.append(("12. 训后0.32KB 3×6智能代码蓝图", ok12, f"{r12.get('ms', 0):.1f}ms | Top1={top_loc}"))

    passed = 0
    print("\n=== 统一内核 InvertedCortexBrain 十项全能验收 ===")
    for name, ok, info in checks:
        mark = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{mark}] {name:34s} | {info}")
    print(f"\n总计通过: {passed} / {len(checks)}")
    if passed != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
