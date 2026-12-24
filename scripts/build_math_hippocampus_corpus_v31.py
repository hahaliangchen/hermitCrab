#!/usr/bin/env python3
"""
HermitCrab Math Hippocampus #2 · Complete De-Spurious Corpus v3.1 (Additive!)
==============================================================================
Combines **ALL** base open-vocab skills from v2 (`chicken_rabbit`, `bare solve`,
`7-type missing_cond_abstain`, `无关物品干扰`, `motion_meet_time/catchup`, `work_direct`)
WITH **ALL** v3 minimal-contrast de-spurious groups (`error_verify` 50/50 balanced inside
EVERY prompt framing, `motion` opp/gap/same-dir/single-sec, `boats` full/empty/per-boat/extra,
`work` direct/sequential, `transfer`/`sum_mult`/`diff_mult`, `implicit dozen`/`per-person`,
`discount` vs `age distractor`), with ZERO audit-benchmark leakage!

Writes cleanly to `checkpoints/math_hippocampus_corpus_v31/`.
"""

import json
import random
import time
from pathlib import Path
from typing import Dict, List

import build_math_hippocampus_corpus as base
import build_math_hippocampus_corpus_v3 as v3


def gen_base_distractor_and_missing_safe(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    """Only modes 0 (distractor immunity incl. unrelated items) & 1 (all 7 missing_cond types).
    Strictly EXCLUDES old biased `error_verify` mode 2!"""
    name = base.pick_name(rng)
    it, u = base.pick_item(rng)
    if rng.random() < 0.45:
        n = rng.randint(2, 12)
        p = rng.randint(4, 38)
        cost = n * p
        if rng.random() < 0.45:
            age = rng.randint(7, 15)
            cls = rng.randint(1, 8)
            budget = cost + rng.randint(5, 70)
            rem = budget - cost
            q = f"今年{age}岁的{name}在{cls}班上学，他带了{budget}元去买{n}{u}单价{p}元的{it}，还剩多少元？"
            sol = (
                f"步1:年龄和班级属于干扰信息，先算买{it}总价。[CALL:calc({n}*{p})][RET:{cost}] "
                f"步2:用带的钱减去花费求剩余。[CALL:calc({budget}-{cost})][RET:{rem}] "
                f"验算:[CALL:check({cost}+{rem}=={budget})][RET:PASS] "
                f"结论:还剩{rem}元"
            )
        else:
            it2, u2 = base.pick_item(rng)
            while it2 == it:
                it2, u2 = base.pick_item(rng)
            extra_n = rng.randint(3, 25)
            q = f"桌上有{extra_n}{u2}{it2}，{name}又花了每{u}{p}元买了{n}{u}{it}，买{it}一共花了多少元？"
            sol = (
                f"步1:桌上{it2}数量与买{it}花费无关，直接算总价。[CALL:calc({n}*{p})][RET:{cost}] "
                f"结论:一共花了{cost}元"
            )
        return v3.make_row_safe(q, sol, "distractor_all", char2id)
    else:
        sub = rng.randrange(7)
        place = base.pick_place(rng)
        if sub == 0:
            n = rng.randint(3, 20)
            q = f"{name}去{place}买了{n}{u}{it}，一共花了多少钱？"
            sol = f"缺条件:题目只给了数量({n}{u})，没有给出每{u}{it}的单价，无法计算总价，拒绝编造答案。"
        elif sub == 1:
            p = rng.randint(5, 40)
            q = f"{name}买了一些单价{p}元的{it}，一共花了多少钱？"
            sol = f"缺条件:题目只给了单价({p}元)，没有给出购买数量，无法计算总价，拒绝编造答案。"
        elif sub == 2:
            t = rng.randint(2, 10)
            q = f"一辆车从{place}连续行驶了{t}小时，它一共行驶了多少千米？"
            sol = f"缺条件:题目只给了行驶时间({t}小时)，没有给出行驶速度，无法计算总路程，拒绝编造答案。"
        elif sub == 3:
            l = rng.randint(6, 60)
            q = rng.choice([
                f"一个长方形{place}的长是{l}米，它的面积是多少平方米？",
                f"一块长方形{place}长{l}米，求它的周长是多少米？",
            ])
            sol = f"缺条件:题目只给了长方形的长({l}米)，没有给出宽，无法计算面积或周长，拒绝编造答案。"
        elif sub == 4:
            w = rng.randint(4, 35)
            q = f"一个长方形{place}的宽是{w}米，它的面积是多少平方米？"
            sol = f"缺条件:题目只给了长方形的宽({w}米)，没有给出长，无法计算面积，拒绝编造答案。"
        elif sub == 5:
            b = rng.randint(5, 40)
            q = f"一个三角形的底是{b}厘米，它的面积是多少平方厘米？"
            sol = f"缺条件:题目只给了三角形的底({b}厘米)，没有给出高，无法计算面积，拒绝编造答案。"
        else:
            tot = rng.randint(20, 95)
            q = f"{place}里共有{tot}{u}{it}，分成两堆后第一堆比第二堆多一些，两堆各有多少{u}？"
            sol = "缺条件:题目没有给出两堆具体相差多少或倍数关系，无法算出准确数量，拒绝编造答案。"
        return v3.make_row_safe(q, sol, "missing_7type_abstain", char2id)


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/math_hippocampus_corpus_v31"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = base.load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    base.OPEN_NAMES, base.OPEN_ITEMS, base.OPEN_PLACES, base.OPEN_CONTAINERS = base.build_open_vocab_pools(root, char2id)

    rng_tr = random.Random(20261226)
    rng_va = random.Random(20269997)

    gens = [
        # Complete base open-vocab skills (zero biased error_verify!)
        (base.gen_pure_arithmetic, 18000),
        (base.gen_divmod_word, 9000),
        (base.gen_shopping_budget, 18000),
        (base.gen_geometry, 14000),
        (base.gen_fraction_ratio_word, 10000),
        (base.gen_linear_equations_word, 16000),
        (gen_base_distractor_and_missing_safe, 16000),
        # De-spurious minimal-contrast groups (M2–M9 + single-speed physics!)
        (v3.gen_despurious_error_verify, 18000),
        (v3.gen_contrast_motion, 18000),
        (v3.gen_contrast_boats, 14000),
        (v3.gen_contrast_work, 14000),
        (v3.gen_contrast_transfer_sum_diff, 12000),
        (v3.gen_contrast_implicit_and_missing, 14000),
        (v3.gen_contrast_discount_vs_distractor, 12000),
    ]

    def build_split(rng: random.Random, scale: float) -> List[Dict]:
        rows: List[Dict] = []
        for fn, target in gens:
            t_n = max(60, int(target * scale))
            got = 0
            tries = 0
            while got < t_n and tries < t_n * 6:
                tries += 1
                r = fn(rng, char2id)
                if r is not None:
                    rows.append(r)
                    got += 1
        rng.shuffle(rows)
        return rows

    train_rows = build_split(rng_tr, 1.0)
    val_rows = build_split(rng_va, 0.035)

    jp = sum(1 for r in train_rows if "判断对错" in r["prompt"] and "[RET:PASS]" in r["target"])
    jf = sum(1 for r in train_rows if "判断对错" in r["prompt"] and "[RET:FAIL]" in r["target"])
    sp = sum(1 for r in train_rows if "有人把" in r["prompt"] and "[RET:PASS]" in r["target"])
    sf = sum(1 for r in train_rows if "有人把" in r["prompt"] and "[RET:FAIL]" in r["target"])
    assert jp > 100 and jf > 100 and sp > 100 and sf > 100, f"Imbalanced: {jp}/{jf} {sp}/{sf}"

    for fn, data in [("math_tool_train.jsonl", train_rows), ("math_tool_val.jsonl", val_rows)]:
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Math Corpus v3.1 Ready in {time.time()-t0:.1f}s] train={len(train_rows)} val={len(val_rows)}\n"
        f"  · error_verify平衡审计: 判断对错(P={jp}, F={jf}) | 有人把(P={sp}, F={sf})"
    )


if __name__ == "__main__":
    main()
