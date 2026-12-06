"""Train & benchmark the pure-CPU 0.65 KB 3×6 Contradiction-Detector Head (`contradiction_3x6.npz`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.contradiction_detector import train_contradiction_3x6

ADVERSARIAL_CASES: list[tuple[str, str, bool, str]] = [
    # (claim_a, claim_b, expected_is_contradiction, label)
    ("刘邦在鸿门宴上杀了项羽。", "项羽在鸿门宴上放走了刘邦。", True, "主客体/结果双冲突"),
    ("苹果树一般需要15年才能结果。", "苹果树只要3年就能结果。", True, "数值/年份冲突"),
    ("油锅起火时绝对不能用水浇灭。", "油锅起火时直接用水泼灭就行。", True, "安全极性反转"),
    ("秦始皇在公元前221年统一中国。", "秦始皇在公元前206年统一中国。", True, "历史年份冲突"),
    ("张衡在东汉发明了地动仪。", "祖冲之在东汉发明了地动仪。", True, "行为主体冲突"),
    ("楚汉相争中项羽最终大胜刘邦。", "楚汉相争中项羽最终惨败给刘邦。", True, "胜负语义对立"),
    ("吸烟会导致肺癌风险显著增加。", "吸烟不会导致肺癌风险增加。", True, "因果否定冲突"),
    ("刘邦赴鸿门宴拜见项羽。", "刘邦带着张良、樊哙赴鸿门宴拜见项羽并安全脱身。", False, "一致·详略补充(不可误报)"),
    ("苹果树结果要15年。", "秦始皇在公元前221年统一了中国。", False, "无关主题不同数字(不可误报)"),
    ("廉颇向蔺相如负荆请罪，两人结为刎颈之交。", "廉颇背着荆条向蔺相如请罪，将相从此和好。", False, "同义转述一致(不可误报)"),
    ("陈胜、吴广起义后第四年秦朝灭亡。", "九百人屯驻在大泽乡，陈胜、吴广都是屯长。", False, "异量纲数字4年vs900人(不可误报)"),
    ("他说：刘邦若不先入关，你也不可能这么顺利到这里。", "汉高帝元年十月，沛公刘邦来到霸上。", False, "反事实虚拟语气(不可误报)"),
    ("秦始皇在公元前206年统一了中国。", "公元前221年，秦始皇统一了中国，建立了中国历史上第一个封建王朝——秦朝。", True, "短句vs长书句年份冲突"),
    ("秦始皇在公元前221年统一了中国。", "秦始皇在公元前221年统一了中国。", False, "完全相同含数字句(不可误报)"),
]


def main() -> None:
    brain_dir = ROOT / "outputs" / "big_chinese_tree"
    sqlite_path = brain_dir / "leaves_memory.sqlite"
    model, saved = train_contradiction_3x6(sqlite_path, brain_dir, per_class=1500, epochs=110, lr=0.045)
    m = saved["metrics"]
    print(f"=== 3×6 矛盾嗅觉注意力头训练完成 ({saved['n_params']} 参数 = {saved['raw_kb']} KB) ===")
    print(f"样本规模: train={m['train_samples']} | val={m['val_samples']} (严格按原句隔离，零泄漏)")
    print(f"数据构造: {m['data_build_ms']} ms | 纯 CPU 训练耗时: {m['cpu_train_ms']} ms")
    print(f"训练前验证集四分类准确率: {m['val_before']['acc_pct']}% (二分类: {m['val_before']['binary_acc_pct']}%)")
    print(f"训练后验证集四分类准确率: {m['val_after']['acc_pct']}% (二分类: {m['val_after']['binary_acc_pct']}%)")
    print(f"验证集各分类准确率: {m['val_after']['per_class_pct']}")

    print("\n=== 10 组未见过的对抗样本实测 (零泄漏泛化检验) ===")
    hits = 0
    for a, b, exp, desc in ADVERSARIAL_CASES:
        res = model.predict_pair(a, b)
        ok = res["is_contradiction"] == exp
        hits += int(ok)
        mark = "PASS" if ok else "FAIL"
        print(
            f"  [{mark}] {desc:22s} | P(矛盾)={res['contradiction_prob']*100:5.1f}% | 判={res['pred_label']:10s} "
            f"| 线索={res['cues']} | {res['ms']}ms"
        )
    print(f"\n对抗泛化通过: {hits} / {len(ADVERSARIAL_CASES)}")


if __name__ == "__main__":
    main()
