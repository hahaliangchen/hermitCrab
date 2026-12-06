"""Pure-CPU Self-Supervised Contrastive 3×6 Contradiction-Detector Head (`contradiction_3x6.npz`).

Gives the brain a genuine, trained "skepticism / contradiction sense" (自发质疑与矛盾嗅觉)
instead of relying on hardcoded probes or naive word-overlap heuristics!

Architecture (strictly 3-multiple native fractal blocks):
  - Input:  18-dim pair feature vector φ(A, B) = 6 × 3D blocks:
      [0:3]   Shared Entity Anchor & Role-Swap Geometry
      [3:6]   Polarity, Negation & Antonym Opposition
      [6:9]   Numeric / Year / Dynasty Quantitative Discrepancy
      [9:12]  Actor / Target / Causal Outcome Conflict
      [12:15] Multiplicative Cross-Interaction Gates (Entity × Conflict)
      [15:18] Paraphrase Similarity, Detail-Expansion & Double-Negation Guard
  - Core:   3 independent 3×6 fractal blocks (54 weights) -> 9D latent -> 4-class Softmax
            + linear residual (72 weights) + 4 biases = 166 trainable params (0.65 KB!).
  - Classes:
      0: 逻辑一致/无冲突 (Consistent / Detail Expansion / Unrelated)
      1: 否定·极性反转   (Polarity / Negation / Antonym Contradiction)
      2: 数值·时间冲突   (Numeric / Year / Dynasty Contradiction)
      3: 主体·结果对立   (Role-Swap / Actor / Outcome Contradiction)
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import jieba  # type: ignore
import jieba.posseg as pseg  # type: ignore
import numpy as np

jieba.setLogLevel(20)

CLASS_NAMES = [
    "逻辑一致/详略补充",
    "否定·极性反转矛盾",
    "数值·时间冲突矛盾",
    "主体·结果对立矛盾",
]

FEATURE_NAMES = [
    # Block 0 [0:3]: Shared Anchor & Role-Swap
    "token_jaccard",
    "shared_entity_ratio",
    "subject_role_swap",
    # Block 1 [3:6]: Polarity & Negation
    "negation_xor",
    "antonym_pair_hit",
    "valence_opposition",
    # Block 2 [6:9]: Numeric & Temporal
    "both_have_numbers",
    "number_mismatch_ratio",
    "dynasty_time_conflict",
    # Block 3 [9:12]: Actor / Target / Causal Conflict
    "shared_verb_diff_target",
    "diff_actor_same_pred",
    "causal_order_flip",
    # Block 4 [12:15]: Entity-Gated Conflict Interactions
    "entity_x_negation",
    "entity_x_antonym",
    "entity_x_num_mismatch",
    # Block 5 [15:18]: Equivalence, Expansion & Rhetoric Guard
    "char_bigram_sim",
    "detail_expansion_asym",
    "double_negation_guard",
]

NEGATION_WORDS = (
    "没有", "并未", "未曾", "并不", "不是", "不能", "不可", "不得", "不要", "绝不",
    "切忌", "禁止", "没能", "未能", "并未", "不会", "无须", "无需", "否认", "拒绝",
    "未杀", "没杀", "不杀", "不该", "不应", "不可能", "不再", "从未", "毫不",
)
DOUBLE_NEG_PATTERNS = ("并非没有", "并非不", "不得不", "不能不", "不可不", "未尝不", "没有不", "不是不", "若不", "如果不", "倘若不", "要不是", "若非")

ANTONYM_PAIRS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("杀了", "斩杀", "杀死", "处死", "杀害", "刺杀", "诛杀", "击杀", "杀掉"), ("放走", "释放", "赦免", "饶恕", "饶了", "活捉", "留活口", "逃脱", "脱身", "未杀", "没杀")),
    (("大胜", "胜利", "打赢", "击败", "获胜", "取胜", "赢了", "攻克"), ("大败", "惨败", "失败", "战败", "输了", "败北", "失守", "溃败")),
    (("成功", "达成", "实现", "完成", "有效"), ("失败", "落空", "破产", "无效", "失效")),
    (("增加", "上升", "升高", "提高", "增长", "扩大", "增强", "加重"), ("减少", "下降", "降低", "减弱", "缩小", "减轻", "衰退")),
    (("有益", "好处", "利于", "安全", "可靠", "健康", "保护"), ("有害", "危害", "危险", "伤身", "中毒", "致癌", "损坏", "破坏")),
    (("同意", "赞成", "支持", "接受", "批准", "听从", "采纳"), ("反对", "拒绝", "否决", "抵制", "不听", "驳回")),
    (("结冰", "凝固", "冻结"), ("融化", "熔化", "沸腾", "蒸发", "汽化")),
    (("进攻", "出兵", "讨伐", "攻打"), ("撤退", "退兵", "投降", "休战", "求和")),
    (("用水浇", "用水扑", "用水泼", "加水", "泼水"), ("不能用水", "切忌用水", "禁止用水", "不要用水", "盖上锅盖", "绝不能用水")),
    (("真", "正确", "确实", "属实"), ("假", "错误", "虚假", "伪造", "不实")),
    (("早", "提前", "先"), ("晚", "推迟", "后")),
    (("生", "存活", "活着", "幸存"), ("死", "病逝", "身亡", "去世", "遇害", "自杀", "自刎")),
]

ASYMMETRIC_VERBS = (
    "杀", "击败", "打败", "封", "放走", "救", "刺杀", "灭", "攻打", "俘虏",
    "背叛", "推荐", "任命", "超越", "取代", "教导", "帮助", "讨伐", "战胜", "害死",
)

DYNASTY_WORDS = ("夏", "商", "周", "春秋", "战国", "秦", "汉", "西汉", "东汉", "三国", "晋", "南北朝", "隋", "唐", "宋", "元", "明", "清", "民国")

STOP_TOKENS = frozenset(
    "的 了 在 是 和 与 及 或 也 都 就 很 非常 比较 可以 能够 应该 需要 一个 一种 自己 我们 他们 人们 "
    "因为 所以 但是 然而 如果 虽然 不仅 而且 此外 同时 然后 接着 后来 最终 已经 正在 将会 通过 进行 "
    "关于 对于 根据 按照 由于 为了 作为 以及 一些 许多 很多 这个 那个 这些 那些 什么 怎么 为什么".split()
)

CN_NUM_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "百": 100, "千": 1000, "万": 10000,
}

POS_VALENCE = ("胜利", "成功", "有益", "安全", "保护", "提高", "改善", "健康", "称赞", "赞扬", "放走", "救", "和平", "统一")
NEG_VALENCE = ("失败", "惨败", "有害", "危险", "火灾", "中毒", "死亡", "杀害", "斩杀", "毁坏", "亏损", "错误", "崩溃", "自杀")


def _parse_cn_number(s: str) -> float | None:
    """Convert simple Chinese numeral (e.g. '三', '十五', '三十万', '二百') to float."""
    if not s:
        return None
    if re.match(r"^\d+(\.\d+)?$", s):
        return float(s)
    total = 0.0
    section = 0.0
    num = 0.0
    has_any = False
    for ch in s:
        if ch not in CN_NUM_MAP:
            return None
        has_any = True
        val = CN_NUM_MAP[ch]
        if val < 10:
            num = float(val)
        elif val == 10:
            section += (num if num > 0 else 1.0) * 10.0
            num = 0.0
        elif val in (100, 1000):
            section += (num if num > 0 else 1.0) * float(val)
            num = 0.0
        elif val == 10000:
            section = (section + num if (section + num) > 0 else 1.0) * 10000.0
            total += section
            section = 0.0
            num = 0.0
    if not has_any:
        return None
    return total + section + num


UNIT_GROUPS = {
    "年": "year", "载": "year", "岁": "year", "纪": "year",
    "月": "month", "日": "day", "天": "day",
    "人": "people", "军": "people", "万大军": "people", "众": "people",
    "度": "temp", "℃": "temp",
    "里": "dist", "米": "dist", "公里": "dist",
    "斤": "weight", "两": "weight", "克": "weight",
    "次": "times", "回": "times", "倍": "ratio",
}


def _extract_numbers_with_units(text: str) -> list[tuple[float, str]]:
    """Extract (numeric_value, unit_group) pairs so '4年' is NEVER falsely compared against '900人'!"""
    nums: list[tuple[float, str]] = []
    # Arabic numbers with optional BCE prefix and trailing unit
    for m in re.finditer(r"(公元前)?(\d+(?:\.\d+)?)\s*(万大军|公里|℃|[年载岁月日天人军度里米斤两克次回倍万个座卷章]?)", text):
        v = float(m.group(2))
        unit_raw = m.group(3)
        if unit_raw == "万":
            v *= 10000.0
            ug = "people" if "人" in text[m.end() : m.end() + 2] or "军" in text[m.end() : m.end() + 2] else "generic"
        elif unit_raw == "万大军":
            v *= 10000.0
            ug = "people"
        else:
            ug = "year" if m.group(1) else UNIT_GROUPS.get(unit_raw, "generic")
        if m.group(1):
            v = -v
        nums.append((v, ug))
    # Chinese numerals followed by explicit units
    for m in re.finditer(r"([一二两三四五六七八九十百千万]{1,5})(万大军|公里|年|载|月|日|天|次|倍|岁|人|万|里|斤|度|个|座|卷|章|回|军)", text):
        val = _parse_cn_number(m.group(1))
        if val is not None:
            u_raw = m.group(2)
            if u_raw.startswith("万") and val < 10000:
                val *= 10000.0
            ug = UNIT_GROUPS.get(u_raw, "people" if u_raw == "万" else "generic")
            nums.append((val, ug))
    return nums


def _tokenize_content(text: str) -> tuple[list[str], set[str], set[str]]:
    """Return (content_tokens, entity_tokens, verb_tokens) using jieba posseg."""
    content: list[str] = []
    entities: set[str] = set()
    verbs: set[str] = set()
    for w, flag in pseg.cut(text):
        w = w.strip()
        if len(w) < 2 or not re.match(r"^[\u4e00-\u9fff]+$", w):
            continue
        if w in STOP_TOKENS:
            continue
        content.append(w)
        if flag.startswith(("nr", "ns", "nt", "nz", "n")):
            entities.add(w)
        if flag.startswith("v"):
            verbs.add(w)
    # Also capture 1-char known asymmetric verbs
    for v in ASYMMETRIC_VERBS:
        if v in text:
            verbs.add(v)
    return content, entities, verbs


def _has_negation(text: str) -> tuple[bool, bool]:
    """Return (effective_negated, has_double_negation)."""
    has_dbl = any(p in text for p in DOUBLE_NEG_PATTERNS)
    if has_dbl:
        return False, True
    if any(nw in text for nw in NEGATION_WORDS):
        return True, False
    # Single-char '不'/'没'/'未' immediately before a Chinese verb/char (excluding common compounds like '不过'/'不仅'/'不同')
    cleaned = re.sub(r"(不过|不仅|不但|不只|不同|不少|不断|不停|不久|不如|不管|不论|不必|不然|不料|不愧|居然没|长生不死|不知|不由|不禁|不免)", "", text)
    if re.search(r"[不没未非无][\u4e00-\u9fff]", cleaned):
        return True, False
    return False, False


def _rough_valence(text: str) -> float:
    p = sum(1 for w in POS_VALENCE if w in text)
    n = sum(1 for w in NEG_VALENCE if w in text)
    neg, _ = _has_negation(text)
    raw = (p - n) / (p + n + 1.0)
    return -raw if neg and abs(raw) > 0.1 else raw


def extract_pair_features(claim_a: str, claim_b: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract the 18-dim (6 × 3D blocks) contradiction feature vector + interpretable evidence."""
    a = claim_a.strip()
    b = claim_b.strip()

    toks_a, ents_a, verbs_a = _tokenize_content(a)
    toks_b, ents_b, verbs_b = _tokenize_content(b)
    set_a, set_b = set(toks_a), set(toks_b)

    # Block 0 [0:3]: Shared anchor & role-swap
    tok_inter = set_a & set_b
    tok_union = set_a | set_b
    token_jaccard = len(tok_inter) / (len(tok_union) + 1e-8)

    ent_inter = ents_a & ents_b
    ent_min = min(len(ents_a), len(ents_b))
    shared_entity_ratio = len(ent_inter) / (ent_min + 1e-8) if ent_min > 0 else token_jaccard
    shared_entity_ratio = min(1.0, shared_entity_ratio)

    # Subject-object role swap detection: if >=2 shared entities reverse left-to-right order around an asymmetric verb!
    subject_role_swap = 0.0
    swap_detail = ""
    shared_ent_list = sorted(ent_inter, key=len, reverse=True)
    if len(shared_ent_list) >= 2:
        # Check pairs of distinct shared entities that appear on opposite sides of an asymmetric verb
        for i in range(min(4, len(shared_ent_list))):
            for j in range(i + 1, min(4, len(shared_ent_list))):
                e1, e2 = shared_ent_list[i], shared_ent_list[j]
                if e1 in e2 or e2 in e1:
                    continue
                pa1, pa2 = a.find(e1), a.find(e2)
                pb1, pb2 = b.find(e1), b.find(e2)
                if pa1 >= 0 and pa2 >= 0 and pb1 >= 0 and pb2 >= 0:
                    if (pa1 - pa2) * (pb1 - pb2) < 0:
                        # Check if an asymmetric verb sits between or right after them in both!
                        has_asym = any(v in a and v in b for v in ASYMMETRIC_VERBS) or bool(verbs_a & verbs_b)
                        if has_asym:
                            subject_role_swap = 1.0
                            swap_detail = f"主客体倒置({e1}⇄{e2})"
                            break
            if subject_role_swap > 0.5:
                break

    # Block 1 [3:6]: Polarity, negation & antonym opposition
    neg_a, dbl_a = _has_negation(a)
    neg_b, dbl_b = _has_negation(b)
    negation_xor = 1.0 if (neg_a != neg_b) else 0.0
    double_negation_guard = 1.0 if (dbl_a or dbl_b) else 0.0

    antonym_hit = 0.0
    antonym_detail = ""
    for g1, g2 in ANTONYM_PAIRS:
        a1 = next((w for w in g1 if w in a), None)
        b2 = next((w for w in g2 if w in b), None)
        if a1 and b2:
            antonym_hit = 1.0
            antonym_detail = f"语义对立({a1} vs {b2})"
            break
        a2 = next((w for w in g2 if w in a), None)
        b1 = next((w for w in g1 if w in b), None)
        if a2 and b1:
            antonym_hit = 1.0
            antonym_detail = f"语义对立({a2} vs {b1})"
            break

    va, vb = _rough_valence(a), _rough_valence(b)
    valence_opp = min(1.0, abs(va - vb)) if (va * vb < 0) else min(0.5, abs(va - vb) * 0.5)

    # Block 2 [6:9]: Quantitative & temporal conflict (UNIT-AWARE so '4年' != '900人' never false-alarms!)
    nums_a = _extract_numbers_with_units(a)
    nums_b = _extract_numbers_with_units(b)
    both_have_numbers = 0.0
    number_mismatch_ratio = 0.0
    num_detail = ""
    if nums_a and nums_b:
        compatible_pairs: list[tuple[float, float]] = []
        for na, ua in nums_a:
            for nb, ub in nums_b:
                if ua == ub or (ua == "generic" and ub != "year") or (ub == "generic" and ua != "year"):
                    compatible_pairs.append((na, nb))
        if compatible_pairs:
            both_have_numbers = 1.0
            exact_matches = sum(1 for na, nb in compatible_pairs if abs(na - nb) < 1e-6)
            min_rel_diff = 1.0
            best_pair = compatible_pairs[0]
            for na, nb in compatible_pairs:
                if abs(na - nb) < 1e-6:
                    min_rel_diff = 0.0
                else:
                    rel = abs(na - nb) / (max(abs(na), abs(nb)) + 1.0)
                    if rel < min_rel_diff:
                        min_rel_diff = rel
                        best_pair = (na, nb)
            if exact_matches == 0:
                number_mismatch_ratio = min(1.0, 0.55 + 0.45 * min_rel_diff)
                num_detail = f"同量纲数值/年份冲突({best_pair[0]:g} vs {best_pair[1]:g})"
            elif len(nums_a) == len(nums_b) and exact_matches < len(nums_a):
                diff_pairs = [(na, nb) for na, nb in compatible_pairs if abs(na - nb) > 1e-6]
                if diff_pairs:
                    number_mismatch_ratio = 0.80
                    num_detail = f"同量纲数值/年份冲突({diff_pairs[0][0]:g} vs {diff_pairs[0][1]:g})"

    dyn_a = {d for d in DYNASTY_WORDS if d in a}
    dyn_b = {d for d in DYNASTY_WORDS if d in b}
    dynasty_conflict = 0.0
    if dyn_a and dyn_b and not (dyn_a & dyn_b):
        dynasty_conflict = 1.0
        if not num_detail:
            num_detail = f"朝代/时期冲突({next(iter(dyn_a))} vs {next(iter(dyn_b))})"
    if ("公元前" in a) != ("公元前" in b) and ("公元" in a and "公元" in b):
        dynasty_conflict = 1.0
        num_detail = "纪元前后冲突(公元前 vs 公元后)"

    # Block 3 [9:12]: Actor / target / causal outcome conflict
    shared_verbs = verbs_a & verbs_b
    sym_diff_ents = (ents_a ^ ents_b)
    # Check if same verb + high overlap, yet ONE specific entity is replaced (not mere additive expansion!)
    ent_only_a = ents_a - ents_b
    ent_only_b = ents_b - ents_a
    # Replacement signature: BOTH A and B have unique entities not in the other, AND genuine lexical alignment (kills BLOG vs Rust false alarms!)
    len_ratio = min(len(a), len(b)) / (max(len(a), len(b)) + 1e-8)
    mutual_replacement = (
        len(ent_only_a) >= 1
        and len(ent_only_b) >= 1
        and len(ent_inter) >= 1
        and len_ratio >= 0.55
        and token_jaccard >= 0.25
    )

    shared_verb_diff_target = 0.0
    diff_actor_same_pred = 0.0
    role_detail = ""
    if mutual_replacement and shared_verbs:
        # Compare positions of replaced entity vs shared verb: before verb = actor diff, after verb = target diff!
        v0 = next(iter(shared_verbs))
        va_pos, vb_pos = a.find(v0), b.find(v0)
        ea0, eb0 = next(iter(ent_only_a)), next(iter(ent_only_b))
        if va_pos >= 0 and vb_pos >= 0:
            if a.find(ea0) < va_pos and b.find(eb0) < vb_pos:
                diff_actor_same_pred = 1.0
                role_detail = f"行为主体冲突({ea0} vs {eb0})"
            elif a.find(ea0) > va_pos and b.find(eb0) > vb_pos:
                shared_verb_diff_target = 1.0
                role_detail = f"对象/结果冲突({ea0} vs {eb0})"
            else:
                shared_verb_diff_target = 0.65
                role_detail = f"实体替换冲突({ea0} vs {eb0})"

    # Causal order flip around '导致/引起/因为/所以'
    causal_flip = 0.0
    for cw in ("导致", "引起", "造成", "使得"):
        if cw in a and cw in b:
            al, ar = a.split(cw, 1)
            bl, br = b.split(cw, 1)
            al_t, ar_t = set(_tokenize_content(al)[0]), set(_tokenize_content(ar)[0])
            bl_t, br_t = set(_tokenize_content(bl)[0]), set(_tokenize_content(br)[0])
            if (al_t & br_t) and (ar_t & bl_t) and not (al_t & bl_t):
                causal_flip = 1.0
                role_detail = f"因果倒置({cw})"
                break

    # Block 4 [12:15]: Entity-gated multiplicative interactions (kills false alarms on unrelated OR single-word overlap!)
    anchor_gate = 0.55 * shared_entity_ratio + 0.45 * min(1.0, token_jaccard * 2.6)
    entity_x_neg = anchor_gate * negation_xor
    entity_x_ant = anchor_gate * antonym_hit
    entity_x_num = anchor_gate * max(number_mismatch_ratio, dynasty_conflict)

    # Block 5 [15:18]: Paraphrase / detail-expansion guard
    bi_a = {a[i : i + 2] for i in range(len(a) - 1)} if len(a) >= 2 else set()
    bi_b = {b[i : i + 2] for i in range(len(b) - 1)} if len(b) >= 2 else set()
    char_bigram_sim = len(bi_a & bi_b) / (len(bi_a | bi_b) + 1e-8)

    # One-sided detail expansion: one side is a near-subset of the other + longer!
    subset_cov = len(tok_inter) / (min(len(set_a), len(set_b)) + 1e-8) if (set_a and set_b) else 0.0
    one_sided_extra = 1.0 if ((len(ent_only_a) == 0) != (len(ent_only_b) == 0)) else 0.0
    detail_expansion_asym = min(1.0, subset_cov * (1.0 - len_ratio) * 1.6 + 0.35 * one_sided_extra * subset_cov)

    vec = np.array(
        [
            float(token_jaccard),
            float(shared_entity_ratio),
            float(subject_role_swap),
            float(negation_xor),
            float(antonym_hit),
            float(valence_opp),
            float(both_have_numbers),
            float(number_mismatch_ratio),
            float(dynasty_conflict),
            float(shared_verb_diff_target),
            float(diff_actor_same_pred),
            float(causal_flip),
            float(entity_x_neg),
            float(entity_x_ant),
            float(entity_x_num),
            float(char_bigram_sim),
            float(detail_expansion_asym),
            float(double_negation_guard),
        ],
        dtype=np.float64,
    )

    cues = [x for x in (swap_detail, antonym_detail, num_detail, role_detail) if x]
    if negation_xor > 0.5 and anchor_gate >= 0.25 and not cues:
        cues.append("肯定/否定极性相反")
    meta = {
        "shared_entities": sorted(ent_inter)[:5],
        "cues": cues,
        "anchor_gate": round(float(anchor_gate), 3),
    }
    return vec, meta


class TrainedContradictionHead3x6:
    """Compact 3×6 fractal-block contradiction classifier (166 trainable params = 0.65 KB!)."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_blocks: np.ndarray = rng.normal(0.0, 0.25, size=(3, 3, 6))  # 54 params
        self.W_hidden: np.ndarray = rng.normal(0.0, 0.25, size=(4, 9))     # 36 params
        self.W_linear: np.ndarray = np.zeros((4, 18), dtype=np.float64)    # 72 params
        self.b: np.ndarray = np.zeros((4,), dtype=np.float64)              # 4 params
        self.trained: bool = False
        self.online_updates: int = 0
        self.metrics: dict[str, Any] = {}
        self._replay_cache: tuple[np.ndarray, np.ndarray] | None = None

    def forward_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass on X (N, 18) -> (logits (N, 4), probs (N, 4), hidden (N, 9))."""
        h0 = np.tanh(X[:, 0:6] @ self.W_blocks[0].T)
        h1 = np.tanh(X[:, 6:12] @ self.W_blocks[1].T)
        h2 = np.tanh(X[:, 12:18] @ self.W_blocks[2].T)
        H = np.concatenate([h0, h1, h2], axis=1)  # (N, 9)
        logits = H @ self.W_hidden.T + X @ self.W_linear.T + self.b[None, :]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return logits, probs, H

    def predict_pair(self, claim_a: str, claim_b: str) -> dict[str, Any]:
        """Score two Chinese claims for logical contradiction with exact probabilities & conflict type."""
        t0 = time.perf_counter()
        phi, meta = extract_pair_features(claim_a, claim_b)
        _, probs, _ = self.forward_batch(phi[None, :])
        p = probs[0]
        pred_cls = int(np.argmax(p))
        contradiction_prob = float(1.0 - p[0])
        is_contradiction = (pred_cls != 0) and (contradiction_prob >= 0.55)
        return {
            "is_contradiction": is_contradiction,
            "pred_class": pred_cls,
            "pred_label": CLASS_NAMES[pred_cls],
            "contradiction_prob": round(contradiction_prob, 4),
            "class_probs": {CLASS_NAMES[i]: round(float(p[i]), 4) for i in range(4)},
            "shared_entities": meta["shared_entities"],
            "cues": meta["cues"],
            "anchor_gate": meta["anchor_gate"],
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _get_replay_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        """Canonical 8-pair (2 per class) Experience Replay anchors preventing catastrophic forgetting."""
        if self._replay_cache is not None:
            return self._replay_cache
        anchors = [
            ("刘邦赴鸿门宴拜见项羽。", "刘邦带着张良、樊哙赴鸿门宴拜见项羽并安全脱身。", 0),
            ("陈胜起义后第四年秦朝灭亡。", "九百人屯驻在大泽乡，陈胜、吴广都是屯长。", 0),
            ("油锅起火绝对不能用水浇灭。", "油锅起火直接用水泼灭就行。", 1),
            ("吸烟会导致肺癌风险增加。", "吸烟不会导致肺癌风险增加。", 1),
            ("秦始皇在公元前221年统一中国。", "秦始皇在公元前206年统一中国。", 2),
            ("苹果树一般需要15年结果。", "苹果树只要3年就能结果。", 2),
            ("张衡在东汉发明了地动仪。", "祖冲之在东汉发明了地动仪。", 3),
            ("刘邦在鸿门宴上杀了项羽。", "项羽在鸿门宴上杀了刘邦。", 3),
        ]
        xs = [extract_pair_features(a, b)[0] for a, b, _ in anchors]
        ys = [y for _, _, y in anchors]
        self._replay_cache = (np.stack(xs, axis=0), np.array(ys, dtype=np.int64))
        return self._replay_cache

    def online_posttrain_pair(
        self,
        claim_a: str,
        claim_b: str,
        target_class: int,
        out_dir: Path | None = None,
        steps: int = 8,
        lr: float = 0.035,
        ewc_lambda: float = 0.08,
    ) -> dict[str, Any]:
        """True Continual Dynamic Post-Training: EWC + Experience Replay online micro-gradient update (~2 ms CPU!)."""
        t0 = time.perf_counter()
        target_class = max(0, min(3, int(target_class)))
        phi, _ = extract_pair_features(claim_a, claim_b)
        before_p = self.forward_batch(phi[None, :])[1][0]
        before_contra = float(1.0 - before_p[0])

        X_rep, y_rep = self._get_replay_anchors()
        # Combine live feedback (weight=2.0) + canonical replay anchors (weight=1.0) + EWC elastic anchor!
        X_batch = np.vstack([phi[None, :], phi[None, :], X_rep])
        y_batch = np.concatenate([np.array([target_class, target_class], dtype=np.int64), y_rep])
        N = len(y_batch)
        onehot = np.zeros((N, 4), dtype=np.float64)
        onehot[np.arange(N), y_batch] = 1.0

        # Snapshot anchor weights for Elastic Weight Consolidation (EWC)
        W_blocks_0 = self.W_blocks.copy()
        W_hidden_0 = self.W_hidden.copy()
        W_linear_0 = self.W_linear.copy()
        b_0 = self.b.copy()

        for _ in range(steps):
            _, probs, H = self.forward_batch(X_batch)
            dlogits = (probs - onehot) / N
            g_b = np.sum(dlogits, axis=0) + ewc_lambda * (self.b - b_0)
            g_W_linear = dlogits.T @ X_batch + ewc_lambda * (self.W_linear - W_linear_0)
            g_W_hidden = dlogits.T @ H + ewc_lambda * (self.W_hidden - W_hidden_0)
            dH = dlogits @ self.W_hidden
            dZ = dH * (1.0 - H * H)
            g_W_blocks = np.zeros_like(self.W_blocks)
            for bi in range(3):
                g_W_blocks[bi] = (
                    dZ[:, bi * 3 : (bi + 1) * 3].T @ X_batch[:, bi * 6 : (bi + 1) * 6]
                    + ewc_lambda * (self.W_blocks[bi] - W_blocks_0[bi])
                )
            self.W_blocks -= lr * g_W_blocks
            self.W_hidden -= lr * g_W_hidden
            self.W_linear -= lr * g_W_linear
            self.b -= lr * g_b

        after_p = self.forward_batch(phi[None, :])[1][0]
        after_contra = float(1.0 - after_p[0])
        self.online_updates += 1
        if out_dir is not None:
            self.save(out_dir)

        return {
            "ok": True,
            "target_class": target_class,
            "target_label": CLASS_NAMES[target_class],
            "before_contradiction_prob": round(before_contra, 4),
            "after_contradiction_prob": round(after_contra, 4),
            "delta_prob": round(after_contra - before_contra, 4),
            "online_updates": self.online_updates,
            "ewc_steps": steps,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def save(self, out_dir: Path) -> dict[str, Any]:
        npz_path = out_dir / "contradiction_3x6.npz"
        meta_path = out_dir / "contradiction_3x6_meta.json"
        np.savez_compressed(
            npz_path,
            W_blocks=self.W_blocks.astype(np.float32),
            W_hidden=self.W_hidden.astype(np.float32),
            W_linear=self.W_linear.astype(np.float32),
            b=self.b.astype(np.float32),
        )
        n_params = int(self.W_blocks.size + self.W_hidden.size + self.W_linear.size + self.b.size)
        payload = {
            "n_params": n_params,
            "raw_kb": round(n_params * 4 / 1024.0, 3),
            "trained": self.trained,
            "online_updates": self.online_updates,
            "classes": CLASS_NAMES,
            "metrics": self.metrics,
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    @classmethod
    def load(cls, out_dir: Path) -> "TrainedContradictionHead3x6 | None":
        npz_path = out_dir / "contradiction_3x6.npz"
        meta_path = out_dir / "contradiction_3x6_meta.json"
        if not npz_path.exists():
            return None
        model = cls()
        data = np.load(npz_path)
        model.W_blocks = data["W_blocks"].astype(np.float64)
        model.W_hidden = data["W_hidden"].astype(np.float64)
        model.W_linear = data["W_linear"].astype(np.float64)
        model.b = data["b"].astype(np.float64)
        model.trained = True
        if meta_path.exists():
            try:
                m_json = json.loads(meta_path.read_text(encoding="utf-8"))
                model.metrics = m_json.get("metrics", {})
                model.online_updates = int(m_json.get("online_updates", 0))
            except Exception:
                pass
        return model


# ----------------------------------------------------------------------
# Self-Supervised Real-Corpus Contradiction Dataset Builder & CPU Trainer
# ----------------------------------------------------------------------
def _make_consistent_pair(s: str, other_s: str, rng: random.Random) -> tuple[str, str]:
    """Generate diverse consistent pairs: identical/same-number paraphrase, reorder, detail expansion, or unrelated."""
    mode = rng.random()
    parts = [p.strip() for p in re.split(r"[，,；;]+", s) if len(p.strip()) >= 4]
    if mode < 0.22:
        # Same-length / exact or light-paraphrase consistent pair (teaches: matching numbers => 100% consistent!)
        alt = s.replace("。", "").replace("，", "、", 1) + "。" if "，" in s else s
        return s, alt
    if mode < 0.48 and len(parts) >= 2:
        # Clause reorder / subset condensation (same meaning!)
        return s, "，".join(parts[: max(1, len(parts) - 1)]) + "。"
    if mode < 0.76:
        # Consistent detail addition (adds harmless context without contradicting!)
        suffix = rng.choice(["，史书对此也有详细记载。", "，这在当时产生了深远影响。", "，这件事后来广为流传。", "，在日常生活中十分常见。"])
        return s, s.rstrip("。！？") + suffix
    # Hard negative: two UNRELATED factual sentences (must NOT be flagged as contradiction!)
    return s, other_s


def _maybe_add_extra_clause(s: str, rng: random.Random) -> str:
    """35% of the time, add a harmless background clause to ONE side of a conflict so the model
    NEVER uses 'sentence B is longer' as a shortcut to ignore real contradictions!"""
    if rng.random() < 0.35:
        extra = rng.choice([
            "，建立了历史上第一个统一王朝并实行郡县制。",
            "，这件事在后世典籍与常识中广为流传。",
            "，对当时的社会格局产生了深远的影响。",
            "，需要注意相关操作细节与安全规范。",
        ])
        return s.rstrip("。！？") + extra
    return s


def _make_polarity_conflict(s: str, rng: random.Random) -> tuple[str, str] | None:
    """Flip polarity/negation or swap a real antonym inside a genuine corpus sentence."""
    # Try antonym swap first (richest semantic polarity conflict!)
    for g1, g2 in ANTONYM_PAIRS:
        for w in g1:
            if w in s:
                return s, s.replace(w, rng.choice(g2), 1)
        for w in g2:
            if w in s:
                return s, s.replace(w, rng.choice(g1), 1)
    # Try negation insertion/removal around common predicates
    for pat, repl in [
        ("是", "不是"), ("能", "不能"), ("会", "不会"), ("可以", "绝对不能"),
        ("导致", "不会导致"), ("需要", "不需要"), ("适合", "不适合"),
        ("应该", "不应该"), ("有", "没有"), ("杀了", "并没有杀"), ("击败", "未能击败"),
    ]:
        if pat in s and f"不{pat}" not in s and f"没{pat}" not in s:
            return s, s.replace(pat, repl, 1)
    return None


def _make_numeric_conflict(s: str, rng: random.Random) -> tuple[str, str] | None:
    """Perturb a real year, Arabic number, Chinese numeral, or dynasty inside a genuine corpus sentence."""
    m = re.search(r"(公元前)?(\d+)", s)
    if m:
        val = int(m.group(2))
        delta = rng.choice([2, 3, 5, 10, 20, 50])
        new_val = max(1, val + delta if rng.random() < 0.6 else max(1, val - delta))
        if new_val == val:
            new_val = val + 3
        s2 = s[: m.start(2)] + str(new_val) + s[m.end(2) :]
        return s, s2
    m2 = re.search(r"([二三四五六七八九十])(年|月|天|次|倍|岁|万|里|度|个)", s)
    if m2:
        alts = [c for c in "二三四五六七八九十" if c != m2.group(1)]
        s2 = s[: m2.start(1)] + rng.choice(alts) + s[m2.end(1) :]
        return s, s2
    for d in ("秦", "汉", "唐", "宋", "明", "清", "三国", "战国"):
        if d in s:
            other = rng.choice([x for x in ("秦", "汉", "唐", "宋", "明", "清") if x != d])
            return s, s.replace(d, other, 1)
    return None


def _make_role_outcome_conflict(s: str, alt_entities: list[str], rng: random.Random) -> tuple[str, str] | None:
    """Swap actor/object roles around an asymmetric verb OR corrupt the actor/target entity."""
    _, ents, verbs = _tokenize_content(s)
    ent_list = sorted(ents, key=len, reverse=True)
    # Strategy A: Role swap around an asymmetric verb
    if len(ent_list) >= 2 and any(v in s for v in ASYMMETRIC_VERBS):
        e1, e2 = ent_list[0], ent_list[1]
        if e1 not in e2 and e2 not in e1:
            tmp = "\u0000"
            s2 = s.replace(e1, tmp, 1).replace(e2, e1, 1).replace(tmp, e2, 1)
            if s2 != s:
                return s, s2
    # Strategy B: Causal flip around '导致/引起/造成'
    for cw in ("导致", "引起", "造成"):
        if cw in s:
            left, right = s.split(cw, 1)
            left = left.strip("，,。 ")
            right = right.strip("，,。 ")
            if len(left) >= 4 and len(right) >= 4:
                return s, f"{right}{cw}{left}。"
    # Strategy C: Corrupt actor/target entity while keeping same predicate & anchor!
    if len(ent_list) >= 2 and verbs and alt_entities:
        victim = rng.choice(ent_list[:2])
        repl = rng.choice(alt_entities)
        if repl != victim and repl not in s:
            return s, s.replace(victim, repl, 1)
    return None


def build_contradiction_dataset(
    sqlite_path: Path,
    per_class: int = 1500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly source-disjoint (80% train / 20% val) 4-class contradiction dataset from real corpus!"""
    rng = random.Random(seed)
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()

    book_rows = cur.execute(
        "SELECT text FROM book_passages WHERE LENGTH(text) BETWEEN 18 AND 65 ORDER BY RANDOM() LIMIT 7000"
    ).fetchall()
    rag_rows = cur.execute(
        "SELECT text FROM rag_chunks WHERE LENGTH(text) BETWEEN 18 AND 75 ORDER BY RANDOM() LIMIT 5000"
    ).fetchall()
    fact_rows = cur.execute(
        "SELECT subj, rel, obj FROM facts WHERE LENGTH(subj) >= 2 AND LENGTH(obj) >= 2 ORDER BY RANDOM() LIMIT 3000"
    ).fetchall()
    conn.close()

    pool: list[str] = []
    for (t,) in book_rows + rag_rows:
        # Take clean first sentence
        sent = re.split(r"[。！？!?\n]+", t.strip())[0].strip()
        if 14 <= len(sent) <= 58 and sum(1 for c in sent if "\u4e00" <= c <= "\u9fff") >= len(sent) * 0.65:
            if not any(b in sent for b in ("REFLECTIONS", "◎", "男：", "女：", "问：", "？", "?")):
                pool.append(sent + "。")
    for s, p, o in fact_rows:
        if len(p) >= 1 and len(o) <= 18:
            pool.append(f"{s}的{p}是{o}。")

    rng.shuffle(pool)
    split_idx = int(len(pool) * 0.80)
    train_sents = pool[:split_idx]
    val_sents = pool[split_idx:]
    alt_entities = ["刘邦", "项羽", "曹操", "孙权", "韩信", "张良", "秦始皇", "汉武帝", "李世民", "岳飞", "司马迁", "诸葛亮", "咸阳", "洛阳", "长安", "太阳", "地球", "氧气", "二氧化碳", "维生素"]

    def _sample_split(sents: list[str], target_conflict_cls: int) -> tuple[np.ndarray, np.ndarray]:
        # Balanced 50% Consistent (Class 0 = 3 * target_conflict_cls) vs 50% Conflict (Classes 1, 2, 3)!
        num_sents = [s for s in sents if re.search(r"\d|[二三四五六七八九十](?:年|天|次|岁|万)", s)]
        target_counts = [target_conflict_cls * 3, target_conflict_cls, target_conflict_cls, target_conflict_cls]
        X_list: list[np.ndarray] = []
        y_list: list[int] = []
        counts = [0, 0, 0, 0]
        n_s = len(sents)
        idx = 0
        max_iters = target_conflict_cls * 35
        iters = 0
        while any(counts[c] < target_counts[c] for c in range(4)) and iters < max_iters:
            iters += 1
            s = sents[idx % n_s]
            other = sents[(idx + 73) % n_s]
            idx += 1

            # Class 0: Consistent (3× budget -> exact 50/50 binary prior, including hard unrelated numeric pairs!)
            if counts[0] < target_counts[0]:
                if num_sents and rng.random() < 0.16:
                    a = rng.choice(num_sents)
                    b = rng.choice(num_sents)
                    if a == b:
                        b = other
                else:
                    a, b = _make_consistent_pair(s, other, rng)
                phi, _ = extract_pair_features(a, b)
                X_list.append(phi)
                y_list.append(0)
                counts[0] += 1

            # Class 1: Polarity / Negation (with 35% asymmetric length so detail expansion can't mask conflict!)
            if counts[1] < target_counts[1]:
                pair = _make_polarity_conflict(s, rng)
                if pair is not None:
                    a, b = pair if rng.random() < 0.5 else (pair[1], pair[0])
                    b = _maybe_add_extra_clause(b, rng)
                    phi, _ = extract_pair_features(a, b)
                    X_list.append(phi)
                    y_list.append(1)
                    counts[1] += 1

            # Class 2: Numeric / Time (with 35% asymmetric length so long book passage vs short claim STILL catches year conflict!)
            if counts[2] < target_counts[2]:
                pair = _make_numeric_conflict(s, rng)
                if pair is not None:
                    a, b = pair if rng.random() < 0.5 else (pair[1], pair[0])
                    b = _maybe_add_extra_clause(b, rng)
                    phi, _ = extract_pair_features(a, b)
                    X_list.append(phi)
                    y_list.append(2)
                    counts[2] += 1

            # Class 3: Role / Outcome
            if counts[3] < target_counts[3]:
                pair = _make_role_outcome_conflict(s, alt_entities, rng)
                if pair is not None:
                    a, b = pair if rng.random() < 0.5 else (pair[1], pair[0])
                    b = _maybe_add_extra_clause(b, rng)
                    phi, _ = extract_pair_features(a, b)
                    X_list.append(phi)
                    y_list.append(3)
                    counts[3] += 1

        X = np.stack(X_list, axis=0)
        y = np.array(y_list, dtype=np.int64)
        perm = rng.sample(range(len(y)), len(y))
        return X[perm], y[perm]

    # Use per_class=1000 per conflict class + 3000 consistent = 6,000 balanced 50/50 pairs!
    conflict_n = max(400, int(per_class * 0.67))
    X_train, y_train = _sample_split(train_sents, int(conflict_n * 0.80))
    X_val, y_val = _sample_split(val_sents, int(conflict_n * 0.20))
    return X_train, y_train, X_val, y_val


def train_contradiction_3x6(
    sqlite_path: Path,
    out_dir: Path,
    per_class: int = 1500,
    epochs: int = 90,
    lr: float = 0.04,
    l2: float = 1e-4,
    seed: int = 42,
) -> tuple[TrainedContradictionHead3x6, dict[str, Any]]:
    """Train the 166-param 3×6 Contradiction-Detector Head on CPU with Adam + exact backprop."""
    t_all = time.perf_counter()
    X_tr, y_tr, X_va, y_va = build_contradiction_dataset(sqlite_path, per_class=per_class, seed=seed)
    t_data = time.perf_counter()

    model = TrainedContradictionHead3x6(seed=seed)

    def _eval(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        _, probs, _ = model.forward_batch(X)
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))
        # Binary contradiction detection (cls > 0 vs cls == 0)
        bin_acc = float(np.mean((preds > 0) == (y > 0)))
        per_cls = {}
        for c in range(4):
            mask = y == c
            per_cls[CLASS_NAMES[c]] = round(float(np.mean(preds[mask] == c)) * 100.0, 2) if np.any(mask) else 0.0
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-9, 1.0))))
        return {"acc_pct": round(acc * 100.0, 2), "binary_acc_pct": round(bin_acc * 100.0, 2), "loss": round(loss, 4), "per_class_pct": per_cls}

    before_val = _eval(X_va, y_va)

    # Adam state
    params = [model.W_blocks, model.W_hidden, model.W_linear, model.b]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    N = len(y_tr)
    onehot = np.zeros((N, 4), dtype=np.float64)
    onehot[np.arange(N), y_tr] = 1.0

    t_train_start = time.perf_counter()
    for step in range(1, epochs + 1):
        _, probs, H = model.forward_batch(X_tr)
        dlogits = (probs - onehot) / N  # (N, 4)

        g_b = np.sum(dlogits, axis=0)
        g_W_linear = dlogits.T @ X_tr + l2 * model.W_linear
        g_W_hidden = dlogits.T @ H + l2 * model.W_hidden

        dH = dlogits @ model.W_hidden  # (N, 9)
        dZ = dH * (1.0 - H * H)        # tanh derivative
        g_W_blocks = np.zeros_like(model.W_blocks)
        for bi in range(3):
            g_W_blocks[bi] = dZ[:, bi * 3 : (bi + 1) * 3].T @ X_tr[:, bi * 6 : (bi + 1) * 6] + l2 * model.W_blocks[bi]

        grads = [g_W_blocks, g_W_hidden, g_W_linear, g_b]
        for idx, (p, g) in enumerate(zip(params, grads)):
            m_st[idx] = beta1 * m_st[idx] + (1.0 - beta1) * g
            v_st[idx] = beta2 * v_st[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_st[idx] / (1.0 - beta1 ** step)
            v_hat = v_st[idx] / (1.0 - beta2 ** step)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    train_ms = round((time.perf_counter() - t_train_start) * 1000.0, 2)
    after_tr = _eval(X_tr, y_tr)
    after_val = _eval(X_va, y_va)

    model.trained = True
    model.metrics = {
        "train_samples": int(len(y_tr)),
        "val_samples": int(len(y_va)),
        "data_build_ms": round((t_data - t_all) * 1000.0, 2),
        "cpu_train_ms": train_ms,
        "val_before": before_val,
        "val_after": after_val,
        "train_after": after_tr,
    }
    saved = model.save(out_dir)
    return model, saved
