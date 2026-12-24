#!/usr/bin/env python3
"""
HermitCrab Math Hippocampus #2 · De-Spurious Corpus v3.2 (Additive!)
=====================================================================
Builds cleanly to `checkpoints/math_hippocampus_corpus_v32/` (never overwrites v2/v3/v31).
Improvements over v3.1 (strictly minimal-contrast & zero benchmark leakage):
  - Keeps ALL base open-vocab skills (`chicken_rabbit`, `bare solve`, `7-type missing`,
    `unrelated_item_distractor`, `pure arithmetic`, `geometry`, `fractions`, `divmod`).
  - Keeps STRICT 50/50 PASS/FAIL balance inside EVERY `error_verify` prompt framing
    (`判断对错`, `有人把`, bare `正确吗`).
  - Strengthens `motion` 4-mode minimal contrasts (especially `s1 < s2` vs `s1 > s2` same-dir,
    `opp_meet`, `opp_gap`, `single_sec`) to eliminate duplicate-number copy slips.
  - Strengthens `boats` 4-mode minimal contrasts (`恰好坐满`, `空着k个座位`, `每船留k空位`, `多出k人`)
    with explicit `总座位数` binding so final `check` RHS tracks `cap` rather than `ppl`.
  - Strengthens `implicit_dozen` / `implicit_per_person` vs `missing_qty_abstain` (`一些`/`若干`)
    & `missing_item1_price_abstain` so `一打（12u）` never double-multiplies and `一些` strictly abstains.
  - Strictly blocks audit-exam AND blind-exam literal fingerprints (0% leakage).
"""

import json
import random
import time
from pathlib import Path
from typing import Dict, List

import build_math_hippocampus_corpus as base
import build_math_hippocampus_corpus_v3 as v3
import build_math_hippocampus_corpus_v31 as v31


def gen_implicit_and_missing_v32(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    """Balanced minimal contrasts separating implicit quantities (`一打`/`给k人每人m`)
    from truly missing quantities (`一些`/`若干`) and missing item-1 price."""
    name = base.pick_name(rng)
    it, u = base.pick_item(rng)
    p = rng.randint(4, 38)
    mode = rng.randrange(5)
    if mode == 0:
        # Single-multiplier implicit dozen (strictly 12*p, NEVER double-multiply!)
        n = 12
        cost = n * p
        phr = rng.choice([
            f"{name}买了一打（12{u}）单价{p}元的{it}，一共花了多少钱？",
            f"{name}在商店买了一打（共12{u}）{it}，每{u}{p}元，一共花了多少钱？",
        ])
        sol = (
            f"步1:一打就是12{u}，直接用12乘单价求总价。[CALL:calc({n}*{p})][RET:{cost}] "
            f"结论:一共花了{cost}元"
        )
        return v3.make_row_safe(phr, sol, "implicit_dozen_v32", char2id)
    elif mode == 1:
        # Two-step per-person indirect quantity (ppl * per * p)
        ppl = rng.randint(5, 28)
        per = rng.choice([1, 2, 3, 4])
        qty = ppl * per
        cost = qty * p
        phr = rng.choice([
            f"{name}给班里{ppl}位同学每人买了{per}{u}单价{p}元的{it}，一共花了多少钱？",
            f"{name}为{ppl}名队员每人准备了{per}{u}{it}，每{u}{p}元，一共要花多少钱？",
        ])
        sol = (
            f"步1:先求一共买了多少{u}。[CALL:calc({ppl}*{per})][RET:{qty}] "
            f"步2:乘单价求总价。[CALL:calc({qty}*{p})][RET:{cost}] "
            f"结论:一共花了{cost}元"
        )
        return v3.make_row_safe(phr, sol, "implicit_per_person_v32", char2id)
    elif mode in (2, 3):
        # Truly missing quantity -> MUST abstain!
        qword = rng.choice(["一些", "若干", "几"])
        phr = rng.choice([
            f"{name}买了{qword}单价{p}元的{it}，一共花了多少钱？",
            f"{name}去买单价{p}元的{it}，一共买了{qword}{u}，总共花了多少钱？",
        ])
        sol = f"缺条件:题目只给了单价({p}元)，没有给出具体购买数量，无法计算总价，拒绝编造答案。"
        return v3.make_row_safe(phr, sol, "missing_qty_abstain_v32", char2id)
    else:
        it2, u2 = base.pick_item(rng)
        while it2 == it:
            it2, u2 = base.pick_item(rng)
        n1 = rng.randint(2, 9)
        n2 = rng.randint(1, 5)
        p2 = rng.randint(10, 50)
        budget = rng.randint(100, 260)
        phr = f"{name}买了{n1}{u}{it}，又买了{n2}{u2}{p2}元的{it2}，带了{budget}元够不够？还剩多少元？"
        sol = f"缺条件:题目没有给出{it}的单价，无法计算总花费和剩余金额，拒绝编造答案。"
        return v3.make_row_safe(phr, sol, "missing_item1_price_abstain_v32", char2id)


def gen_boats_v32(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    """Identical 4-mode boat contrast, with explicit `总座位数` binding before `check`."""
    c1, c2 = rng.choice([(4, 6), (5, 8), (4, 7), (3, 5)])
    n1 = rng.randint(3, 18)
    n2 = rng.randint(3, 18)
    tot_boats = n1 + n2
    cap = c1 * n1 + c2 * n2
    mode = rng.randrange(4)
    if mode == 0:
        ppl = cap
        q = f"全班{ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，恰好坐满，小船和大船各租了几条？"
        sol = (
            f"步1:恰好坐满，总座位数={ppl}，设小船x条。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={ppl})][RET:{n1}] "
            f"步2:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:按总座位数{ppl}核对。[CALL:check({c1}*{n1}+{c2}*{n2}=={ppl})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    elif mode == 1:
        empty = rng.randint(1, 6)
        ppl = cap - empty
        q = f"全班{ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，最后还空着{empty}个座位，小船和大船各租了几条？"
        sol = (
            f"步1:总座位数=人数+空座数。[CALL:calc({ppl}+{empty})][RET:{cap}] "
            f"步2:设小船x条按总座位数{cap}列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={cap})][RET:{n1}] "
            f"步3:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:按总座位数{cap}核对。[CALL:check({c1}*{n1}+{c2}*{n2}=={cap})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    elif mode == 2:
        k = rng.choice([1, 2])
        if c1 <= k:
            return None
        empty = k * tot_boats
        ppl = cap - empty
        q = f"全班{ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，每条船都留{k}个空位，小船和大船各租了几条？"
        sol = (
            f"步1:先算总共空出的座位数。[CALL:calc({tot_boats}*{k})][RET:{empty}] "
            f"步2:总座位数=人数+空座数。[CALL:calc({ppl}+{empty})][RET:{cap}] "
            f"步3:设小船x条按总座位数{cap}列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={cap})][RET:{n1}] "
            f"步4:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:按总座位数{cap}核对。[CALL:check({c1}*{n1}+{c2}*{n2}=={cap})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    else:
        extra = rng.randint(1, 6)
        ppl = cap + extra
        q = f"全班{ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，坐满后还有{extra}人没座位，小船和大船各租了几条？"
        sol = (
            f"步1:总座位数=人数-没座人数。[CALL:calc({ppl}-{extra})][RET:{cap}] "
            f"步2:设小船x条按总座位数{cap}列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={cap})][RET:{n1}] "
            f"步3:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:按总座位数{cap}核对。[CALL:check({c1}*{n1}+{c2}*{n2}=={cap})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    return v3.make_row_safe(q, sol, "boats_contrast_v32", char2id)


def gen_motion_v32(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    """Explicitly balances `s1 < s2` and `s1 > s2` for same-direction, plus opp_meet/opp_gap/single_sec."""
    v1_name, v2_name = rng.choice(base.VEHICLES)
    p1, p2 = base.pick_place(rng), base.pick_place(rng)
    while p2 == p1:
        p2 = base.pick_place(rng)
    s1 = rng.randint(25, 95)
    s2 = rng.randint(25, 95)
    while abs(s1 - s2) < 3:
        s2 = rng.randint(25, 95)
    t = rng.randint(2, 9)
    mode = rng.randrange(4)
    if mode == 0:
        vsum = s1 + s2
        dist = vsum * t
        q = f"{v1_name}和{v2_name}同时从{p1}和{p2}相向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时相遇，两地相距多少千米？"
        sol = (
            f"步1:相向相遇求两车速度和({s1}与{s2})。[CALL:calc({s1}+{s2})][RET:{vsum}] "
            f"步2:速度和乘时间。[CALL:calc({vsum}*{t})][RET:{dist}] "
            f"结论:两地相距{dist}千米"
        )
        return v3.make_row_safe(q, sol, "motion_opp_meet_v32", char2id)
    elif mode == 1:
        vsum = s1 + s2
        traveled = vsum * t
        gap = rng.randint(5, 45)
        dist = traveled + gap
        q = f"{v1_name}和{v2_name}同时从两地相向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时后两车还相距{gap}千米没有相遇，两地相距多少千米？"
        sol = (
            f"步1:相向行驶求两车速度和({s1}与{s2})。[CALL:calc({s1}+{s2})][RET:{vsum}] "
            f"步2:算已行驶的总路程。[CALL:calc({vsum}*{t})][RET:{traveled}] "
            f"步3:加上尚未相遇的距离。[CALL:calc({traveled}+{gap})][RET:{dist}] "
            f"结论:两地相距{dist}千米"
        )
        return v3.make_row_safe(q, sol, "motion_opp_gap_v32", char2id)
    elif mode == 2:
        hi, lo = max(s1, s2), min(s1, s2)
        vdiff = hi - lo
        dist = vdiff * t
        q = f"{v1_name}和{v2_name}同时从同一地点同向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时后两车相距多少千米？"
        sol = (
            f"步1:同地同向用较快速度{hi}减较慢速度{lo}。[CALL:calc({hi}-{lo})][RET:{vdiff}] "
            f"步2:速度差乘时间求相距距离。[CALL:calc({vdiff}*{t})][RET:{dist}] "
            f"结论:两车相距{dist}千米"
        )
        return v3.make_row_safe(q, sol, "motion_same_dir_v32", char2id)
    else:
        spd = rng.randint(120, 650)
        sec = rng.randint(2, 12)
        dist = spd * sec
        q = rng.choice([
            f"已知传播速度约为每秒{spd}米，经过{sec}秒后到达，距离大约是多少米？",
            f"某物体每秒移动{spd}米，持续{sec}秒后移动了多少米？",
        ])
        sol = (
            f"步1:路程=速度×时间。[CALL:calc({spd}*{sec})][RET:{dist}] "
            f"结论:大约{dist}米"
        )
        return v3.make_row_safe(q, sol, "motion_single_sec_v32", char2id)


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/math_hippocampus_corpus_v32"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = base.load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    base.OPEN_NAMES, base.OPEN_ITEMS, base.OPEN_PLACES, base.OPEN_CONTAINERS = base.build_open_vocab_pools(root, char2id)

    rng_tr = random.Random(20261227)
    rng_va = random.Random(20269995)

    gens = [
        # Complete base open-vocab skills (zero biased error_verify!)
        (base.gen_pure_arithmetic, 18000),
        (base.gen_divmod_word, 9000),
        (base.gen_shopping_budget, 18000),
        (base.gen_geometry, 14000),
        (base.gen_fraction_ratio_word, 10000),
        (base.gen_linear_equations_word, 16000),
        (v31.gen_base_distractor_and_missing_safe, 16000),
        # De-spurious minimal-contrast groups (boosted v3.2!)
        (v3.gen_despurious_error_verify, 18000),
        (gen_motion_v32, 22000),
        (gen_boats_v32, 16000),
        (v3.gen_contrast_work, 14000),
        (v3.gen_contrast_transfer_sum_diff, 12000),
        (gen_implicit_and_missing_v32, 20000),
        (v3.gen_contrast_discount_vs_distractor, 12000),
    ]

    BANNED = (
        "132盒", "52千米", "61千米", "340米", "11+4", "苗师傅", "乐乐和马华", "刘爷爷",
        "小晨买了4条毛巾", "473+29", "八音盒", "万花筒", "猕猴桃", "向日葵花坛", "海风文具店",
        "青松农场", "18+7×6", "73千米", "47千米", "106条腿", "银杏叶书签",
    )

    def build_split(rng: random.Random, scale: float) -> List[Dict]:
        rows: List[Dict] = []
        for fn, target in gens:
            t_n = max(60, int(target * scale))
            got = 0
            tries = 0
            while got < t_n and tries < t_n * 8:
                tries += 1
                r = fn(rng, char2id)
                if r is not None:
                    # Match Rust `math_hippo.rs:283` and `run_blind_math_exam` EXACTLY!
                    p = r["prompt"]
                    if any(bad in p for bad in BANNED):
                        continue
                    if not p.startswith("[数学解题] 题:"):
                        r = dict(r)
                        r["prompt"] = f"[数学解题] 题:{p}"
                    rows.append(r)
                    got += 1
        rng.shuffle(rows)
        return rows

    train_rows = build_split(rng_tr, 1.0)
    val_rows = build_split(rng_va, 0.035)

    # Hard format check: 100% of rows MUST carry exact `[数学解题] 题:` prefix!
    assert all(r["prompt"].startswith("[数学解题] 题:") for r in train_rows + val_rows), "Missing prompt prefix!"

    # Hard balance assertions
    jp = sum(1 for r in train_rows if "判断对错" in r["prompt"] and "[RET:PASS]" in r["target"])
    jf = sum(1 for r in train_rows if "判断对错" in r["prompt"] and "[RET:FAIL]" in r["target"])
    sp = sum(1 for r in train_rows if "有人把" in r["prompt"] and "[RET:PASS]" in r["target"])
    sf = sum(1 for r in train_rows if "有人把" in r["prompt"] and "[RET:FAIL]" in r["target"])
    dz = sum(1 for r in train_rows if r.get("kind") == "implicit_dozen_v32")
    mq = sum(1 for r in train_rows if r.get("kind") == "missing_qty_abstain_v32")
    assert jp > 100 and jf > 100 and sp > 100 and sf > 100, f"Imbalanced error_verify: {jp}/{jf} {sp}/{sf}"
    assert dz > 3000 and mq > 7000, f"Under-represented dozen/missing: dz={dz} mq={mq}"

    # Hard zero-leak check against both audit & blind-exam literal fingerprints
    leak_hits = sum(1 for r in train_rows + val_rows if any(bad in r["prompt"] for bad in BANNED))
    assert leak_hits == 0, f"LEAK DETECTED: {leak_hits}"

    for fn, data in [("math_tool_train.jsonl", train_rows), ("math_tool_val.jsonl", val_rows)]:
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Math Corpus v3.2 Ready in {time.time()-t0:.1f}s] train={len(train_rows)} val={len(val_rows)}\n"
        f"  · error_verify平衡: 判断对错(P={jp}, F={jf}) | 有人把(P={sp}, F={sf})\n"
        f"  · 隐含/缺量对照: dozen={dz} | missing_qty={mq} | leak_hits={leak_hits}"
    )


if __name__ == "__main__":
    main()
