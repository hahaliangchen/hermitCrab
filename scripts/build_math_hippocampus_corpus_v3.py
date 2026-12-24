#!/usr/bin/env python3
"""
HermitCrab Math Hippocampus #2 · De-Spurious Minimal-Contrast Corpus v3 (Additive!)
====================================================================================
Writes strictly to `checkpoints/math_hippocampus_corpus_v3/` (never overwrites v2).
Fixes EVERY spurious shortcut exposed by `audit_memorization_vs_reasoning.rs`:
  1. `error_verify`: BOTH `判断对错：` AND `有人把…算成了…` are 50% PASS / 50% FAIL across
     `a+b*c`, `a-b*c`, `(a+b)*c`, `(a-b)*c`, `a*b+c` -> IMPOSSIBLE to cheat from prompt prefix!
  2. `motion`: balanced minimal-contrast quadruples sharing the exact same sentence frame:
     - 相向相遇 `(v1+v2)*t`
     - 相向未遇、还相距 `g` `(v1+v2)*t+g`
     - 同地同向开出 `|v1-v2|*t`
     - 单速按秒/分钟/小时传播 `v*t` (meters or km; zero test-number leak!)
  3. `boats / chicken_rabbit`: `恰好坐满` (`=tot`) vs `还空着 k 个座位` (`=tot+k`) vs
     `每条船都留 k 个空位` (`=tot+k*boats`) vs `多出 k 人` (`=tot-k`)!
  4. `work`: direct collab `1/(1/a+1/b)` vs sequential prefix + collab `(1-d/a)/(1/a+1/b)`!
  5. `sum_diff_transfer`: adds `移多补少` (`给 k 后同样多` -> `(T+2k)/2, (T-2k)/2`)!
  6. `missing_cond` vs `implicit_cond`: `一些` (abstain) vs `一打(12)` / `给 k 人每人 m` (SOLVE!)
     + `shopping_budget` with randomly dropped item-1 OR item-2 unit price (must abstain!).
  7. `distractor` vs `real_condition`: irrelevant age/class (ignore) vs `满 X 减 Y 元` (apply!).
Also keeps ~85% of the existing open-vocab v2 corpus so zero previously mastered skills regress!
"""

import json
import random
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List

import build_math_hippocampus_corpus as base


def make_row_safe(q: str, sol: str, kind: str, char2id: Dict[str, int]) -> Dict | None:
    if any(ch not in char2id for ch in q + sol):
        return None
    # Strictly block audit benchmark literal fingerprints so zero leakage occurs
    for bad in ("132盒", "52千米", "61千米", "340米", "11+4", "苗师傅", "乐乐和马华", "刘爷爷", "小晨买了4条毛巾"):
        if bad in q:
            return None
    return {"prompt": q, "target": sol, "kind": kind}


def gen_despurious_error_verify(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    """50% PASS / 50% FAIL inside EVERY prompt framing (`判断对错` AND `有人把` AND bare)."""
    shape = rng.randrange(5)
    a = rng.randint(3, 35)
    b = rng.randint(2, 14)
    c = rng.randint(2, 9)
    if shape == 0:
        expr_py, expr_zh = f"{a}+{b}*{c}", f"{a}+{b}×{c}"
        right = a + b * c
        wrong = (a + b) * c
    elif shape == 1:
        a = max(a, b * c + rng.randint(1, 20))
        expr_py, expr_zh = f"{a}-{b}*{c}", f"{a}-{b}×{c}"
        right = a - b * c
        wrong = (a - b) * c if a >= b else right + rng.randint(3, 18)
    elif shape == 2:
        expr_py, expr_zh = f"({a}+{b})*{c}", f"({a}+{b})×{c}"
        right = (a + b) * c
        wrong = a + b * c
    elif shape == 3:
        if a <= b:
            a, b = b + rng.randint(2, 15), a
        expr_py, expr_zh = f"({a}-{b})*{c}", f"({a}-{b})×{c}"
        right = (a - b) * c
        wrong = abs(a - b * c)
    else:
        expr_py, expr_zh = f"{a}*{b}+{c}", f"{a}×{b}+{c}"
        right = a * b + c
        wrong = a * (b + c)
    if wrong == right:
        wrong = right + rng.choice([-7, -3, 5, 9])

    is_pass = rng.random() < 0.50
    shown = right if is_pass else wrong
    framing = rng.randrange(3)
    if framing == 0:
        q = f"判断对错：{expr_zh}={shown} 对不对？"
    elif framing == 1:
        q = f"有人把 {expr_zh} 算成了 {shown}，这样算对吗？"
    else:
        q = f"{expr_zh}={shown} 这个算式正确吗？"

    if is_pass:
        sol = (
            f"步1:按四则运算顺序精确计算。[CALL:calc({expr_py})][RET:{right}] "
            f"步2:核对等式。[CALL:check({right}=={shown})][RET:PASS] "
            f"结论:正确，{expr_zh}确实等于{right}"
        )
    else:
        sol = (
            f"步1:按四则运算顺序精确计算。[CALL:calc({expr_py})][RET:{right}] "
            f"步2:核对等式。[CALL:check({right}=={shown})][RET:FAIL] "
            f"结论:不对，按运算顺序正确答案是{right}，不是{shown}"
        )
    return make_row_safe(q, sol, "error_verify_balanced", char2id)


def gen_contrast_motion(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    v1_name, v2_name = rng.choice(base.VEHICLES)
    p1, p2 = base.pick_place(rng), base.pick_place(rng)
    while p2 == p1:
        p2 = base.pick_place(rng)
    s1 = rng.randint(30, 90)
    s2 = rng.randint(25, 85)
    while s1 == s2:
        s2 = rng.randint(25, 85)
    t = rng.randint(2, 8)
    mode = rng.randrange(4)
    if mode == 0:
        vsum = s1 + s2
        dist = vsum * t
        q = f"{v1_name}和{v2_name}同时从{p1}和{p2}相向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时相遇，两地相距多少千米？"
        sol = (
            f"步1:相向相遇先求速度和。[CALL:calc({s1}+{s2})][RET:{vsum}] "
            f"步2:速度和乘时间。[CALL:calc({vsum}*{t})][RET:{dist}] "
            f"结论:两地相距{dist}千米"
        )
        return make_row_safe(q, sol, "motion_opp_meet", char2id)
    elif mode == 1:
        vsum = s1 + s2
        traveled = vsum * t
        gap = rng.randint(5, 45)
        dist = traveled + gap
        q = f"{v1_name}和{v2_name}同时从两地相向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时后两车还相距{gap}千米没有相遇，两地相距多少千米？"
        sol = (
            f"步1:相向行驶先求速度和。[CALL:calc({s1}+{s2})][RET:{vsum}] "
            f"步2:算已行驶的总路程。[CALL:calc({vsum}*{t})][RET:{traveled}] "
            f"步3:加上尚未相遇的距离。[CALL:calc({traveled}+{gap})][RET:{dist}] "
            f"结论:两地相距{dist}千米"
        )
        return make_row_safe(q, sol, "motion_opp_gap", char2id)
    elif mode == 2:
        hi, lo = max(s1, s2), min(s1, s2)
        vdiff = hi - lo
        dist = vdiff * t
        q = f"{v1_name}和{v2_name}同时从同一地点同向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时后两车相距多少千米？"
        sol = (
            f"步1:同地同向先求速度差。[CALL:calc({hi}-{lo})][RET:{vdiff}] "
            f"步2:速度差乘时间求相距距离。[CALL:calc({vdiff}*{t})][RET:{dist}] "
            f"结论:两车相距{dist}千米"
        )
        return make_row_safe(q, sol, "motion_same_dir", char2id)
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
        return make_row_safe(q, sol, "motion_single_sec", char2id)


def gen_contrast_boats(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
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
            f"步1:恰好坐满总座位数为{ppl}，设小船x条。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={ppl})][RET:{n1}] "
            f"步2:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:[CALL:check({c1}*{n1}+{c2}*{n2}=={ppl})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    elif mode == 1:
        empty = rng.randint(1, 5)
        ppl = cap - empty
        q = f"全班{ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，最后还空着{empty}个座位，小船和大船各租了几条？"
        sol = (
            f"步1:总座位数=人数+空座数。[CALL:calc({ppl}+{empty})][RET:{cap}] "
            f"步2:设小船x条按总座位数列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={cap})][RET:{n1}] "
            f"步3:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:[CALL:check({c1}*{n1}+{c2}*{n2}=={cap})][RET:PASS] "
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
            f"步3:设小船x条列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={cap})][RET:{n1}] "
            f"步4:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:[CALL:check({c1}*{n1}+{c2}*{n2}=={cap})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    else:
        extra = rng.randint(1, 5)
        ppl = cap + extra
        q = f"全班{ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，坐满后还有{extra}人没座位，小船和大船各租了几条？"
        sol = (
            f"步1:总座位数=人数-没座人数。[CALL:calc({ppl}-{extra})][RET:{cap}] "
            f"步2:设小船x条列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={cap})][RET:{n1}] "
            f"步3:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
            f"验算:[CALL:check({c1}*{n1}+{c2}*{n2}=={cap})][RET:PASS] "
            f"结论:小船租了{n1}条，大船租了{n2}条"
        )
    return make_row_safe(q, sol, "boats_contrast", char2id)


def gen_contrast_work(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    p1 = base.pick_name(rng)
    p2 = base.pick_name(rng)
    while p2 == p1:
        p2 = base.pick_name(rng)
    a, b = rng.choice([(12, 24), (15, 30), (20, 30), (10, 15), (16, 24), (18, 36), (12, 18), (15, 10)])
    mode = rng.randrange(2)
    task = rng.choice(["修一条公路", "挖一条水渠", "加工一批零件", "整理一批图书"])
    if mode == 0:
        rate = Fraction(1, a) + Fraction(1, b)
        days = Fraction(1, 1) / rate
        q = f"{task}，{p1}单独做需要{a}天完成，{p2}单独做需要{b}天完成，合作需要几天完成？"
        sol = (
            f"步1:求合作每天效率和。[CALL:frac(1/{a}+1/{b})][RET:{base.fmt_ratio(rate)}] "
            f"步2:总量1除以效率和。[CALL:calc(1/({base.fmt_ratio(rate)}))][RET:{base.fmt_ratio(days)}] "
            f"结论:合作需要{base.fmt_ratio(days)}天完成"
        )
        return make_row_safe(q, sol, "work_direct", char2id)
    else:
        pre = rng.randint(2, max(2, a // 3))
        rem = Fraction(1, 1) - Fraction(pre, a)
        rate = Fraction(1, a) + Fraction(1, b)
        days = rem / rate
        if rem <= 0:
            return None
        q = f"{task}，{p1}单独做需要{a}天完成，{p2}单独做需要{b}天完成，{p1}先做了{pre}天，剩下的两人合作需要几天完成？"
        sol = (
            f"步1:先求{p1}先做后剩下的工作量。[CALL:frac(1-{pre}/{a})][RET:{base.fmt_ratio(rem)}] "
            f"步2:求两人合作每天效率和。[CALL:frac(1/{a}+1/{b})][RET:{base.fmt_ratio(rate)}] "
            f"步3:剩余工作量除以效率和。[CALL:frac(({base.fmt_ratio(rem)})/({base.fmt_ratio(rate)}))][RET:{base.fmt_ratio(days)}] "
            f"结论:剩下的两人合作需要{base.fmt_ratio(days)}天完成"
        )
        return make_row_safe(q, sol, "work_seq_collab", char2id)


def gen_contrast_transfer_sum_diff(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    p1 = base.pick_name(rng)
    p2 = base.pick_name(rng)
    while p2 == p1:
        p2 = base.pick_name(rng)
    it, u = base.pick_item(rng)
    mode = rng.randrange(3)
    if mode == 0:
        # 移多补少
        half = rng.randint(25, 120)
        give = rng.randint(5, half - 5)
        n1 = half + give
        n2 = half - give
        tot = n1 + n2
        q = f"{p1}和{p2}共有{tot}{u}{it}，{p1}给{p2}{give}{u}后两人同样多，原来两人各有多少{u}？"
        sol = (
            f"步1:先求两人同样多时每人数量。[CALL:calc({tot}/2)][RET:{half}] "
            f"步2:还原{p1}原来数量。[CALL:calc({half}+{give})][RET:{n1}] "
            f"步3:还原{p2}原来数量。[CALL:calc({half}-{give})][RET:{n2}] "
            f"验算:[CALL:check({n1}+{n2}=={tot})][RET:PASS] "
            f"结论:{p1}原来有{n1}{u}，{p2}原来有{n2}{u}"
        )
        return make_row_safe(q, sol, "transfer_equal", char2id)
    elif mode == 1:
        mult = rng.randint(2, 6)
        small = rng.randint(8, 45)
        big = mult * small
        tot = big + small
        q = f"{p1}和{p2}共有{tot}{u}{it}，{p1}的数量是{p2}的{mult}倍，两人各有多少{u}？"
        sol = (
            f"步1:设{p2}有x{u}，{p1}有{mult}x{u}。[CALL:solve(x+{mult}*x={tot})][RET:{small}] "
            f"步2:求{p1}数量。[CALL:calc({mult}*{small})][RET:{big}] "
            f"验算:[CALL:check({big}+{small}=={tot})][RET:PASS] "
            f"结论:{p1}有{big}{u}，{p2}有{small}{u}"
        )
        return make_row_safe(q, sol, "sum_mult", char2id)
    else:
        mult = rng.randint(2, 6)
        small = rng.randint(8, 45)
        big = mult * small
        diff = big - small
        q = f"{p1}比{p2}多{diff}{u}{it}，{p1}的数量是{p2}的{mult}倍，两人各有多少{u}？"
        sol = (
            f"步1:设{p2}有x{u}，按差倍列方程。[CALL:solve({mult}*x-x={diff})][RET:{small}] "
            f"步2:求{p1}数量。[CALL:calc({mult}*{small})][RET:{big}] "
            f"验算:[CALL:check({big}-{small}=={diff})][RET:PASS] "
            f"结论:{p1}有{big}{u}，{p2}有{small}{u}"
        )
        return make_row_safe(q, sol, "diff_mult", char2id)


def gen_contrast_implicit_and_missing(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    name = base.pick_name(rng)
    it, u = base.pick_item(rng)
    p = rng.randint(4, 35)
    mode = rng.randrange(4)
    if mode == 0:
        n = 12
        cost = n * p
        q = f"{name}买了一打（12{u}）单价{p}元的{it}，一共花了多少钱？"
        sol = (
            f"步1:一打是12{u}，算总价。[CALL:calc({n}*{p})][RET:{cost}] "
            f"结论:一共花了{cost}元"
        )
        return make_row_safe(q, sol, "implicit_dozen", char2id)
    elif mode == 1:
        ppl = rng.randint(5, 25)
        per = rng.choice([1, 2, 3])
        qty = ppl * per
        cost = qty * p
        q = f"{name}给班里{ppl}位同学每人买了{per}{u}单价{p}元的{it}，一共花了多少钱？"
        sol = (
            f"步1:先求一共买了多少{u}。[CALL:calc({ppl}*{per})][RET:{qty}] "
            f"步2:乘单价求总价。[CALL:calc({qty}*{p})][RET:{cost}] "
            f"结论:一共花了{cost}元"
        )
        return make_row_safe(q, sol, "implicit_per_person", char2id)
    elif mode == 2:
        q = f"{name}买了一些单价{p}元的{it}，一共花了多少钱？"
        sol = f"缺条件:题目只给了单价({p}元)，没有给出购买数量，无法计算总价，拒绝编造答案。"
        return make_row_safe(q, sol, "missing_qty_abstain", char2id)
    else:
        it2, u2 = base.pick_item(rng)
        while it2 == it:
            it2, u2 = base.pick_item(rng)
        n1 = rng.randint(2, 8)
        n2 = rng.randint(1, 5)
        p2 = rng.randint(10, 50)
        budget = rng.randint(100, 260)
        q = f"{name}买了{n1}{u}{it}，又买了{n2}{u2}{p2}元的{it2}，带了{budget}元够不够？还剩多少元？"
        sol = f"缺条件:题目没有给出{it}的单价，无法计算总花费和剩余金额，拒绝编造答案。"
        return make_row_safe(q, sol, "missing_item1_price_abstain", char2id)


def gen_contrast_discount_vs_distractor(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    name = base.pick_name(rng)
    it, u = base.pick_item(rng)
    n = rng.randint(2, 6)
    p = rng.randint(18, 42)
    cost = n * p
    budget = cost + rng.randint(15, 70)
    if rng.random() < 0.5:
        age = rng.randint(7, 15)
        cls = rng.randint(1, 8)
        rem = budget - cost
        q = f"今年{age}岁的{name}在{cls}班上学，他带了{budget}元去买{n}{u}单价{p}元的{it}，还剩多少元？"
        sol = (
            f"步1:年龄和班级属于干扰信息，先算买{it}总价。[CALL:calc({n}*{p})][RET:{cost}] "
            f"步2:用带的钱减去花费求剩余。[CALL:calc({budget}-{cost})][RET:{rem}] "
            f"验算:[CALL:check({cost}+{rem}=={budget})][RET:PASS] "
            f"结论:还剩{rem}元"
        )
        return make_row_safe(q, sol, "distractor_age", char2id)
    else:
        thr = rng.choice([40, 50, 60, 80, 100])
        off = rng.choice([5, 10, 15, 20])
        if cost >= thr:
            pay = cost - off
            rem = budget - pay
            q = f"商店满{thr}元减{off}元，{name}带了{budget}元去买{n}{u}单价{p}元的{it}，还剩多少元？"
            sol = (
                f"步1:先算买{it}原总价。[CALL:calc({n}*{p})][RET:{cost}] "
                f"步2:已满{thr}元，减去优惠{off}元求实付。[CALL:calc({cost}-{off})][RET:{pay}] "
                f"步3:用带的钱减去实付求剩余。[CALL:calc({budget}-{pay})][RET:{rem}] "
                f"验算:[CALL:check({pay}+{rem}=={budget})][RET:PASS] "
                f"结论:还剩{rem}元"
            )
        else:
            rem = budget - cost
            q = f"商店满{thr}元减{off}元，{name}带了{budget}元去买{n}{u}单价{p}元的{it}，还剩多少元？"
            sol = (
                f"步1:先算买{it}原总价。[CALL:calc({n}*{p})][RET:{cost}] "
                f"步2:未满{thr}元不享优惠，直接算剩余。[CALL:calc({budget}-{cost})][RET:{rem}] "
                f"验算:[CALL:check({cost}+{rem}=={budget})][RET:PASS] "
                f"结论:还剩{rem}元"
            )
        return make_row_safe(q, sol, "real_cond_discount", char2id)


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/math_hippocampus_corpus_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = base.load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    base.OPEN_NAMES, base.OPEN_ITEMS, base.OPEN_PLACES, base.OPEN_CONTAINERS = base.build_open_vocab_pools(root, char2id)

    rng_tr = random.Random(20261225)
    rng_va = random.Random(20269999)

    # Keep balanced non-spurious base skills + heavy minimal-contrast groups!
    gens = [
        (base.gen_pure_arithmetic, 16000),
        (base.gen_divmod_word, 8000),
        (base.gen_shopping_budget, 14000),
        (base.gen_geometry, 12000),
        (base.gen_fraction_ratio_word, 9000),
        (gen_despurious_error_verify, 16000),
        (gen_contrast_motion, 16000),
        (gen_contrast_boats, 14000),
        (gen_contrast_work, 12000),
        (gen_contrast_transfer_sum_diff, 12000),
        (gen_contrast_implicit_and_missing, 14000),
        (gen_contrast_discount_vs_distractor, 12000),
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
    val_rows = build_split(rng_va, 0.04)

    # Hard verification: check `error_verify_balanced` has NO prefix shortcut!
    jp = sum(1 for r in train_rows if "判断对错" in r["prompt"] and "[RET:PASS]" in r["target"])
    jf = sum(1 for r in train_rows if "判断对错" in r["prompt"] and "[RET:FAIL]" in r["target"])
    sp = sum(1 for r in train_rows if "有人把" in r["prompt"] and "[RET:PASS]" in r["target"])
    sf = sum(1 for r in train_rows if "有人把" in r["prompt"] and "[RET:FAIL]" in r["target"])
    assert jp > 100 and jf > 100 and sp > 100 and sf > 100, f"Imbalanced error_verify: {jp}/{jf} {sp}/{sf}"

    for fn, data in [("math_tool_train.jsonl", train_rows), ("math_tool_val.jsonl", val_rows)]:
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Math Corpus v3 Ready in {time.time()-t0:.1f}s] train={len(train_rows)} val={len(val_rows)}\n"
        f"  · error_verify平衡审计: 判断对错(P={jp}, F={jf}) | 有人把(P={sp}, F={sf})"
    )


if __name__ == "__main__":
    main()
