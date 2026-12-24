#!/usr/bin/env python3
"""
HermitCrab V2 · Zero-Leakage Single-Clause + Multi-Clause Analogy Corpus v4 (Additive!)
========================================================================================
Never overwrites `implicit_reasoning_corpus_v2` or `v3`!
Adds **single-clause (no-comma, `nc == 1`)** counterfactual analogy triplets alongside
all `v3` 2-clause triplets (`nc == 2`) so `CompactGl8AnalogyHead` learns BOTH:
  - Single-clause operator readout (`M_1 - I_8`) — fixes single-clause zero-overlap analogies!
  - Multi-clause transition readout (`(M_K - I_8)·M_{K-1}…M_1`) — preserves `1D` `pos-flip`!

Strictly blocks ALL words/entities from 5-Mirror, 4B, Shiji, Conversation Exam, and `audit`.
"""

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

from build_implicit_reasoning_corpus import is_safe
from build_phase1_chinese_corpus import load_hcb5_char2id

EXTRA_FORBID_4B = (
    "水手", "海峡", "滑翔员", "气流", "壁虎", "断尾", "暴风雪", "铁匠", "钢坯", "宝刀",
    "面包师", "欧包", "防波堤", "内港", "哨站", "补给营", "渔民", "缆绳", "浮标",
)


def safe_v4(txt: str, char2id: Dict[str, int]) -> bool:
    if any(b in txt for b in EXTRA_FORBID_4B):
        return False
    return is_safe(txt, char2id)


def build_single_clause_triplets(char2id: Dict[str, int], seed: int = 20261228) -> List[Dict]:
    """Single-clause (zero commas!) counterfactual analogy pairs across diverse unseen domains."""
    rng = random.Random(seed)
    # Each tuple: (pos_single_clause, flip_same_setup_single_clause, neutral_single_clause)
    archs: Dict[str, List[Tuple[str, str, str]]] = {
        "leverage_momentum": [
            ("信鸽顺着北风展翅轻松飞越戈壁。", "信鸽在木棚里梳理羽毛并啄食谷粒。", "信鸽逆着狂风振翅却退回原处。"),
            ("木筏顺着急流漂行省力穿过峡谷。", "木筏系在浅滩石桩上晾晒竹竿。", "木筏顶着暗礁打转始终停在原地。"),
            ("骑手趁着下坡滑行迅速甩开追兵。", "骑手站在林边牵着马匹喝清泉。", "骑手陷入泥沼勉强拉住缰绳停下。"),
            ("风筝借着晚风攀升稳稳跃过松林。", "风筝平放在草地上整理细棉线。", "风筝被树枝勾住扯破纸翼坠落。"),
        ],
        "sacrifice_preserve": [
            ("牧民雪夜舍弃破帐篷护住羊群安全转移。", "牧民清晨坐在草坡上清点羊铃与缰绳。", "牧民执意搬运破帐篷导致整群羊迷失雪原。"),
            ("商队遇沙暴丢下沉重陶罐保住全员脱险。", "商队在绿洲驿站擦拭陶罐并核对货单。", "商队死守沉重陶罐结果全员被困沙丘。"),
            ("猎户弃下旧木篓翻过断崖顺利脱离险境。", "猎户靠在木屋门边编织新的竹篾木篓。", "猎户紧抓旧木篓滑落坡底扭伤脚踝。"),
            ("园丁忍痛剪去病枝保住老果树来年丰收。", "园丁坐在院中磨快修枝剪并整理草帽。", "园丁舍不得剪病枝致使整棵果树枯死。"),
        ],
        "learn_from_failure": [
            ("陶师屡次烧塌釉面后摸准温度烧出名瓶。", "陶师坐在坯房里擦拭转盘并清点木炭。", "陶师多次烧裂釉面后依然盲目加火毁坯。"),
            ("琴师反复断弦后掌握力度弹出清越乐曲。", "琴师在窗边摆好木琴并整理备用的琴弦。", "琴师不断勒断琴弦却始终不知放松指力。"),
            ("棋手连败多局后悟出定式赢下关键复赛。", "棋手在凉亭里摆齐木盒与黑白云子。", "棋手连输多盘后依旧照搬旧招再遭惨败。"),
            ("裁缝屡次裁偏衣袖后练准尺寸做出合体长衫。", "裁缝铺平棉布并整齐摆放软尺与剪刀。", "裁缝反复裁错衣袖却拒不重量肩宽尺码。"),
        ],
        "shield_collapse_expose": [
            ("外围石墙崩塌导致内院仓库直面洪水侵袭。", "管库人在石墙外巡查并记录木箱编号。", "外围石墙加固后稳稳挡住暴雨保护内院。"),
            ("前排林带枯毁致使农田瞬间暴露于狂风之下。", "农夫在林带旁修补篱笆并摆放木桶。", "前排林带茂密生长为后方农田挡住风沙。"),
            ("老屋檐瓦脱落造成木梁直接受雨淋腐朽。", "木匠在檐下扶稳木梯并清点备用瓦片。", "老屋檐瓦补齐后稳稳保护木梁干燥如初。"),
            ("桥墩护栏被冲断让桥面行人直接面临跌落风险。", "巡路人沿护栏查看漆面并写下检修日期。", "桥墩护栏修固后安心护住过往行人通行。"),
        ],
        "trust_abuse_betray_1c": [
            ("老掌柜托付徒弟账册却被徒弟卷款潜逃。", "徒弟站在柜台旁擦拭算盘与青布封皮。", "老掌柜托付徒弟账册后徒弟守信理清全账。"),
            ("馆长委任新助手保管印章竟被私自盗卖。", "助手在书桌前整齐摆放印泥盒与登记册。", "馆长委任新助手保管印章后助手妥善守护。"),
            ("茶农把秘制炒青法传给邻居反遭对方压价抢客。", "茶农和邻居在晒场边并排摊开刚采嫩叶。", "茶农把秘制炒青法传给邻居后双方互助共赢。"),
        ],
        "early_warn_prevent_1c": [
            ("值班员发现管道微漏立刻关闭阀门免去爆裂。", "值班员在仪表盘前抄录上午水压与温度。", "值班员发现管道微漏却置之不理终致爆裂。"),
            ("船老大察觉天边乌云迅速返港躲过海上风浪。", "船老大蹲在船头整理锚链与旧麻绳。", "船老大察觉天边乌云仍强行出海遭遇倾覆。"),
            ("教师看到学生面色苍白立即联系校医化险为夷。", "教师站在讲台前整理点名册与粉笔盒。", "教师看到学生面色苍白却未在意导致晕倒。"),
        ],
    }
    # NOTE: each tuple above is (pos, neutral, flip) — fix order carefully:
    fixed: Dict[str, List[Tuple[str, str, str]]] = {}
    for ar, items in archs.items():
        fixed[ar] = [(p, fl, nt) for (p, nt, fl) in items]

    arch_names = list(fixed.keys())
    triplets: List[Dict] = []
    for ar in arch_names:
        clean = [(p, fl, nt) for (p, fl, nt) in fixed[ar] if safe_v4(p, char2id) and safe_v4(fl, char2id) and safe_v4(nt, char2id)]
        n = len(clean)
        if n < 2:
            print(f"  [skip {ar}] only {n}/{len(fixed[ar])} clean rows")
            continue
        ar_tr: List[Dict] = []
        for i in range(n):
            anc, flip_i, neut_i = clean[i]
            for j in range(n):
                if i == j:
                    continue
                pos_j, flip_j, _ = clean[j]
                ar_tr.append({"archetype": ar, "clause_cnt": 1, "neg_kind": "flip_same_setup", "anchor": anc, "pos_iso": pos_j, "neg_trap": flip_i})
                ar_tr.append({"archetype": ar, "clause_cnt": 1, "neg_kind": "flip_cross_domain", "anchor": anc, "pos_iso": pos_j, "neg_trap": flip_j})
                other_ar = rng.choice([k for k in arch_names if k != ar])
                other_pos = rng.choice(fixed[other_ar])[0]
                if safe_v4(other_pos, char2id):
                    ar_tr.append({"archetype": ar, "clause_cnt": 1, "neg_kind": "cross_arch", "anchor": anc, "pos_iso": pos_j, "neg_trap": other_pos})
                ar_tr.append({"archetype": ar, "clause_cnt": 1, "neg_kind": "neutral", "anchor": anc, "pos_iso": pos_j, "neg_trap": neut_i})
        rng.shuffle(ar_tr)
        # 400 per single-clause archetype -> 2,400 balanced single-clause triplets!
        for k in range(400):
            triplets.append(ar_tr[k % len(ar_tr)])
    return triplets


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/implicit_reasoning_corpus_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")

    # Reuse all v3 2-clause triplets cleanly (filtered against 4B forbid list too!)
    v3_path = root / "checkpoints/implicit_reasoning_corpus_v3/implicit_analogy_triplets.jsonl"
    multi_rows: List[Dict] = []
    with v3_path.open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if all(safe_v4(r[k], char2id) for k in ("anchor", "pos_iso", "neg_trap")):
                r["clause_cnt"] = 2
                multi_rows.append(r)

    single_rows = build_single_clause_triplets(char2id)
    rng = random.Random(20261228)
    # Mix ~72% 2-clause + ~28% 1-clause (~9,600 total)
    all_rows = multi_rows + single_rows
    rng.shuffle(all_rows)

    for r in all_rows:
        for k in ("anchor", "pos_iso", "neg_trap"):
            assert safe_v4(r[k], char2id), f"Leak in v4 analogy: {r[k]}"

    out_path = out_dir / "implicit_analogy_triplets_v4.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Analogy Corpus v4 Ready in {time.time()-t0:.1f}s] total={len(all_rows)} "
        f"(2-clause={len(multi_rows)}, 1-clause={len(single_rows)}, 0% leak)"
    )


if __name__ == "__main__":
    main()
