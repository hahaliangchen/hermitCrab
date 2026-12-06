"""Embodied Sensory Physics Vector Primitives (Pure CPU, NumPy).

Models fundamental human sensory axes as true physical vectors with BOTH
direction (polarity) and magnitude (force / intensity / degree):
  1. Time Sensory Axis (1D directed line):
       past (-) <--- now (0) ---> future (+)
       Supports exact vector addition & delta comparisons (e.g., 昨天 + 2天 = 明天).
  2. Space / Direction Sensory Frame (3D orthogonal frame in R^3):
       X = 东/右 (+) <-> 西/左 (-)
       Y = 北/前 (+) <-> 南/后 (-)
       Z = 上/高 (+) <-> 下/低 (-)
       Supports vector composition (东 + 北 = 东北), distance magnitude, and SO(3) turns.
  3. Emotion Sensory Force Field (3D Valence-Arousal-Dominance in R^3):
       X (Valence)   = 喜/悦 (+) <-> 悲/厌 (-)
       Y (Arousal)   = 怒/狂喜/惊 (+) <-> 平静/低落 (-)
       Z (Dominance) = 主动/抗争/怒 (+) <-> 被动/恐惧/怕 (-)
       Vector norm ||v|| directly measures emotional force / intensity!
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

# ----------------------------------------------------------------------
# 1. Time Sensory Axis (1D scalar vector in days relative to "今天" = 0.0)
# ----------------------------------------------------------------------
TIME_WORDS: dict[str, float] = {
    "远古": -365000.0,
    "古代": -36500.0,
    "过去": -365.0,
    "前年": -730.0,
    "去年": -365.0,
    "上个月": -30.0,
    "上周": -7.0,
    "大前天": -3.0,
    "前天": -2.0,
    "昨天": -1.0,
    "刚才": -0.05,
    "刚刚": -0.05,
    "现在": 0.0,
    "今天": 0.0,
    "此刻": 0.0,
    "待会": 0.05,
    "一会儿": 0.05,
    "明天": 1.0,
    "后天": 2.0,
    "大后天": 3.0,
    "下周": 7.0,
    "下个月": 30.0,
    "明年": 365.0,
    "后年": 730.0,
    "未来": 365.0,
    "后世": 3650.0,
}

DAY_LABELS: dict[int, str] = {
    -3: "大前天",
    -2: "前天",
    -1: "昨天",
    0: "今天",
    1: "明天",
    2: "后天",
    3: "大后天",
}

CN_NUM: dict[str, float] = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

# ----------------------------------------------------------------------
# 2. Space / Direction Sensory Vectors (exact 3D orthogonal basis in R^3)
# ----------------------------------------------------------------------
DIR_VECTORS: dict[str, np.ndarray] = {
    "东": np.array([1.0, 0.0, 0.0]),
    "西": np.array([-1.0, 0.0, 0.0]),
    "北": np.array([0.0, 1.0, 0.0]),
    "南": np.array([0.0, -1.0, 0.0]),
    "右": np.array([1.0, 0.0, 0.0]),
    "左": np.array([-1.0, 0.0, 0.0]),
    "前": np.array([0.0, 1.0, 0.0]),
    "后": np.array([0.0, -1.0, 0.0]),
    "上": np.array([0.0, 0.0, 1.0]),
    "下": np.array([0.0, 0.0, -1.0]),
    "高": np.array([0.0, 0.0, 1.0]),
    "低": np.array([0.0, 0.0, -1.0]),
    "东北": np.array([1.0, 1.0, 0.0]) / math.sqrt(2),
    "西北": np.array([-1.0, 1.0, 0.0]) / math.sqrt(2),
    "东南": np.array([1.0, -1.0, 0.0]) / math.sqrt(2),
    "西南": np.array([-1.0, -1.0, 0.0]) / math.sqrt(2),
}

# ----------------------------------------------------------------------
# 3. Emotion Sensory Force Field (3D VAD: Valence, Arousal, Dominance)
#    Norm ||v|| directly encodes emotional force / intensity!
# ----------------------------------------------------------------------
EMOTION_VECTORS: dict[str, np.ndarray] = {
    # 喜 (Joy family — positive Valence, ascending force magnitude!)
    "平静": np.array([0.05, 0.05, 0.05]),
    "舒心": np.array([0.30, 0.15, 0.15]),
    "微笑": np.array([0.35, 0.20, 0.15]),
    "开心": np.array([0.65, 0.50, 0.35]),
    "高兴": np.array([0.70, 0.55, 0.40]),
    "喜悦": np.array([0.75, 0.60, 0.45]),
    "大喜": np.array([0.90, 0.80, 0.55]),
    "狂喜": np.array([1.00, 0.95, 0.65]),
    # 怒 (Anger family — negative Valence, high Arousal, high Dominance!)
    "不悦": np.array([-0.30, 0.25, 0.20]),
    "生气": np.array([-0.60, 0.65, 0.55]),
    "愤怒": np.array([-0.80, 0.85, 0.75]),
    "大怒": np.array([-0.90, 0.95, 0.85]),
    "暴怒": np.array([-1.00, 1.00, 0.95]),
    # 哀 (Sadness family — negative Valence, low Arousal, low Dominance!)
    "失落": np.array([-0.35, -0.30, -0.25]),
    "难过": np.array([-0.60, -0.45, -0.40]),
    "悲伤": np.array([-0.75, -0.60, -0.55]),
    "哀伤": np.array([-0.80, -0.65, -0.60]),
    "悲痛": np.array([-0.95, -0.75, -0.70]),
    "绝望": np.array([-1.00, -0.85, -0.90]),
    # 惧/惊 (Fear / Surprise family — negative Valence, high Arousal, LOW Dominance!)
    "担心": np.array([-0.35, 0.35, -0.35]),
    "害怕": np.array([-0.65, 0.70, -0.65]),
    "恐惧": np.array([-0.85, 0.85, -0.85]),
    "惊恐": np.array([-0.95, 0.98, -0.90]),
    "惊讶": np.array([0.10, 0.85, -0.15]),
    # 复合历史/生活情绪
    "悲愤": np.array([-0.88, 0.70, 0.55]),  # 哀 + 怒 向量合成！
    "欣慰": np.array([0.60, 0.20, 0.35]),
    "敬佩": np.array([0.65, 0.35, 0.15]),
    "嫉妒": np.array([-0.55, 0.55, 0.20]),
}


def _parse_num(s: str) -> float:
    s = s.strip()
    if s in CN_NUM:
        return CN_NUM[s]
    try:
        return float(s)
    except ValueError:
        return 1.0


def decode_direction_3d(vec: np.ndarray, prefer_compass: bool = True) -> str:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return "原点（位移抵消为 0）"
    u = vec / norm
    x, y, z = float(u[0]), float(u[1]), float(u[2])
    parts: list[str] = []
    if prefer_compass:
        if x > 0.25:
            parts.append("东")
        elif x < -0.25:
            parts.append("西")
        if y > 0.25:
            parts.append("北")
        elif y < -0.25:
            parts.append("南")
    else:
        if x > 0.25:
            parts.append("右")
        elif x < -0.25:
            parts.append("左")
        if y > 0.25:
            parts.append("前")
        elif y < -0.25:
            parts.append("后")
    if z > 0.25:
        parts.append("上")
    elif z < -0.25:
        parts.append("下")
    if not parts:
        return "原点"
    return "".join(parts) + "方向"


class SensoryVectorEngine:
    """Executes real physics-vector arithmetic on Time (1D), Space (3D), and Emotion (3D)."""

    def eval_time(self, expr: str) -> dict[str, Any]:
        """Evaluate natural Chinese time vector expressions like '昨天加2天' or '后天减3天'."""
        base_word = "今天"
        base_val = 0.0
        for w in sorted(TIME_WORDS.keys(), key=len, reverse=True):
            if w in expr:
                base_word = w
                base_val = TIME_WORDS[w]
                break

        delta = 0.0
        ops: list[str] = [f"起点向量 t({base_word}) = {base_val:+.1f} 天"]
        for m in re.finditer(r"(加|加上|往后|过|后|再过|减|减去|往前|前)\s*([0-9一二两三四五六七八九十]+)\s*(天|日|周|个月|年)?", expr):
            op, num_s, unit = m.group(1), m.group(2), m.group(3) or "天"
            val = _parse_num(num_s)
            mult = {"天": 1.0, "日": 1.0, "周": 7.0, "个月": 30.0, "年": 365.0}.get(unit, 1.0)
            sign = -1.0 if op in ("减", "减去", "往前", "前") else 1.0
            step = sign * val * mult
            delta += step
            ops.append(f"时间平移向量 {step:+.1f} 天 ({op}{num_s}{unit})")

        # Also handle "X天前" / "X天后"
        if delta == 0.0:
            for m in re.finditer(r"([0-9一二两三四五六七八九十]+)\s*(天|日|周|个月|年)\s*(后|之后|以后|前|之前|以前)", expr):
                val = _parse_num(m.group(1))
                unit = m.group(2)
                sign = -1.0 if m.group(3) in ("前", "之前", "以前") else 1.0
                mult = {"天": 1.0, "日": 1.0, "周": 7.0, "个月": 30.0, "年": 365.0}.get(unit, 1.0)
                step = sign * val * mult
                delta += step
                ops.append(f"时间平移向量 {step:+.1f} 天")

        final_t = base_val + delta
        rounded = int(round(final_t))
        if abs(final_t - rounded) < 1e-6 and rounded in DAY_LABELS:
            label = DAY_LABELS[rounded]
        elif final_t > 0:
            label = f"{final_t:.0f} 天后（未来方向 +{final_t:.0f}）"
        elif final_t < 0:
            label = f"{abs(final_t):.0f} 天前（过去方向 {final_t:.0f}）"
        else:
            label = "今天 (0)"

        ops.append(f"合向量 t_final = {final_t:+.1f} 天 → 解码为【{label}】")
        return {
            "kind": "time_1d",
            "base": base_word,
            "base_val": base_val,
            "delta": delta,
            "final_val": final_t,
            "label": label,
            "steps": ops,
        }

    def eval_space(self, expr: str) -> dict[str, Any]:
        """Compose 3D direction vectors (e.g., '向东走3步再向北走3步' or '向前5米再向左5米')."""
        acc = np.zeros(3, dtype=np.float64)
        steps: list[str] = []
        prefer_compass = any(c in expr for c in "东西南北")

        # Match patterns like "向东走3步" / "往北5米" / "东3" / "向东"
        matches = list(
            re.finditer(
                r"(?:向|往|朝)?(东北|西北|东南|西南|东|西|南|北|前|后|左|右|上|下)(?:走|行|移动|飞|退|移)?\s*([0-9一二两三四五六七八九十]+)?",
                expr,
            )
        )
        for m in matches:
            d_word = m.group(1)
            mag = _parse_num(m.group(2)) if m.group(2) else 1.0
            v = DIR_VECTORS[d_word] * mag
            acc += v
            steps.append(f"叠加方向力向量 [{d_word} × {mag:g}] = ({v[0]:+.2f}, {v[1]:+.2f}, {v[2]:+.2f})")

        dist = float(np.linalg.norm(acc))
        decoded = decode_direction_3d(acc, prefer_compass=prefer_compass)
        steps.append(
            f"3D 合向量 = ({acc[0]:+.2f}, {acc[1]:+.2f}, {acc[2]:+.2f}) | 净位移模长 = {dist:.2f} → 【{decoded}】"
        )
        return {
            "kind": "space_3d",
            "vector": [round(float(x), 3) for x in acc],
            "distance": round(dist, 3),
            "label": decoded,
            "steps": steps,
        }

    def eval_emotion(self, words: list[str]) -> dict[str, Any]:
        """Compare or compose 3D emotional force vectors (Valence, Arousal, Dominance)."""
        found = [(w, EMOTION_VECTORS[w]) for w in words if w in EMOTION_VECTORS]
        if not found:
            return {"kind": "emotion_3d", "ok": False, "error": "未识别到内置情绪词"}

        details = []
        for w, v in found:
            force = float(np.linalg.norm(v))
            details.append(
                {
                    "word": w,
                    "valence": round(float(v[0]), 2),
                    "arousal": round(float(v[1]), 2),
                    "dominance": round(float(v[2]), 2),
                    "force": round(force, 3),
                }
            )

        summary_lines = []
        steps = [
            f"情绪力向量 [{d['word']}]: 效价={d['valence']:+.2f}, 能量={d['arousal']:+.2f}, 主动性={d['dominance']:+.2f} | 力度模长 ||v|| = {d['force']:.3f}"
            for d in details
        ]
        if len(found) == 1:
            d0 = details[0]
            pol = "正向(喜悦)" if d0["valence"] > 0.1 else ("负向(痛/怒/惧)" if d0["valence"] < -0.1 else "中性")
            eng = "高能量爆发" if d0["arousal"] > 0.4 else ("低能量内敛" if d0["arousal"] < -0.2 else "温和")
            summary_lines.append(f"「{d0['word']}」属于{pol}·{eng}情绪，情感力度 ||v|| = {d0['force']:.3f}。")
        else:
            # Compare first two emotions + compute cosine & vector sum!
            (w1, v1), (w2, v2) = found[0], found[1]
            f1, f2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            cos = float(np.dot(v1, v2) / (f1 * f2 + 1e-12))
            stronger = w1 if f1 >= f2 else w2
            v_sum = v1 + v2
            # Nearest emotion to vector sum
            best_comp = max(
                EMOTION_VECTORS.items(),
                key=lambda kv: float(np.dot(kv[1], v_sum) / (np.linalg.norm(kv[1]) * np.linalg.norm(v_sum) + 1e-12)),
            )[0]
            steps.append(
                f"向量对比：夹角余弦 cos({w1}, {w2}) = {cos:+.3f} | 力度更强 = 【{stronger}】 | 向量叠加近似【{best_comp}】"
            )
            rel_desc = "同向情绪（只是力度不同）" if cos > 0.80 else ("正交/不同维度情绪" if cos > -0.2 else "相反极性情绪（互相抵消）")
            summary_lines.append(
                f"「{w1}」(力度 {f1:.2f}) 与「{w2}」(力度 {f2:.2f}) 夹角余弦 = {cos:+.3f}，属于{rel_desc}；"
                f"情绪力度更强的是【{stronger}】（两者叠加向量最接近【{best_comp}】）。"
            )

        return {
            "kind": "emotion_3d",
            "ok": True,
            "items": details,
            "summary": "".join(summary_lines),
            "steps": steps,
        }

    def try_answer(self, question: str) -> dict[str, Any] | None:
        """Auto-detect Time / Space / Emotion sensory physics questions in chat!"""
        # 1) Time vector arithmetic
        has_time_word = any(w in question for w in ("昨天", "今天", "明天", "前天", "后天", "大前天", "大后天"))
        has_time_op = bool(re.search(r"(加|减|往后|往前|过|后|前)\s*[0-9一二两三四五六七八九十]+|[0-9一二两三四五六七八九十]+\s*(天|日|周)(后|前)", question))
        if has_time_word and has_time_op:
            r = self.eval_time(question)
            return {
                "answered": True,
                "mode": "感官物理向量 · 时间 1D 运算",
                "domain": "时间感官向量",
                "answer": f"按时间数轴向量计算，结果是：【{r['label']}】。",
                "thinking_steps": r["steps"],
                "terms": [r["base"], r["label"]],
            }

        # 2) Space 3D vector walk
        dir_hits = re.findall(r"(?:向|往|朝)(东北|西北|东南|西南|东|西|南|北|前|后|左|右|上|下)", question)
        if len(dir_hits) >= 2 or (len(dir_hits) == 1 and any(k in question for k in ("方向", "位移", "在哪", "走到", "距离"))):
            r = self.eval_space(question)
            return {
                "answered": True,
                "mode": "感官物理向量 · 空间 3D 合成",
                "domain": "方向感官向量",
                "answer": f"经 3D 空间向量叠加，合方向为【{r['label']}】，净位移模长 = {r['distance']:.2f}。",
                "thinking_steps": r["steps"],
                "terms": dir_hits,
            }

        # 3) Emotion 3D force comparison / query
        emo_hits = [w for w in sorted(EMOTION_VECTORS.keys(), key=len, reverse=True) if w in question]
        emo_hits = list(dict.fromkeys(emo_hits))
        if len(emo_hits) >= 2 or (len(emo_hits) == 1 and any(k in question for k in ("情绪", "强烈", "力度", "程度", "向量", "感觉"))):
            r = self.eval_emotion(emo_hits[:3])
            if r.get("ok"):
                return {
                    "answered": True,
                    "mode": "感官物理向量 · 情绪 3D 力场",
                    "domain": "情绪感官向量",
                    "answer": r["summary"],
                    "thinking_steps": r["steps"],
                    "terms": emo_hits[:3],
                }

        return None
