"""Organ 3: Independent Sensory-Force Expression Organ (「感」独立表达控制机构).

Closes the full-circle unification of the Inverted-Transformer (FFN-First, Attention-Second, Sense-Third):
  Organ 1 (Sparse 3x6 FFN Memory)   -> Retrieves candidate facts & stories in O(1)
  Organ 2 (Local m×m Self-Attention)-> Verifies truth, protagonist weights, and logical closure (WHAT)
  Organ 3 (Sensory Expression Organ)-> Applies real physical vector forces (HOW):
        F_out = F_event + F_user_mood + F_self_taste

Three True Physical Sensory Force Vectors driving language realization:
  1. Time Force Vector  (1D: past - <-> future +):
       Orders clauses along chronological/causal arcs and chooses temporal pacing connectives
       (e.g. 短跨度 "当场/紧接着" vs 长跨度 "起初…后来…最终").
  2. Space / Direction Force Vector (3D: advance/retreat, rise/fall, align/oppose):
       Measures semantic alignment cos(F_a, F_b) between consecutive facts:
         cos > 0 (same direction)  -> progressive flow ("顺势 / 紧接着 / 一路")
         cos < 0 (opposing force)  -> dramatic turn / contrast ("偏偏 / 谁知 / 反观")
         Z > 0 / Z < 0             -> rise vs fall imagery ("势起 / 翻盘" vs "急转直下 / 惜败")
  3. Emotion Force Vector (3D VAD: Valence, Arousal, Dominance; norm ||F|| = emotional force!):
       Scales pacing, emphasis, sentence punchiness, and personal voice!
       Combined with the model's own persistent 3D Taste Force F_self_taste = [Warmth, Sharpness, Imagery],
       which subtly self-evolves from live conversational feedback!
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .sensory_vectors import EMOTION_VECTORS

# Semantic action/predicate -> (TimeDelta, Space3D [forward, outward, up], Emotion3D [V, A, D])
# Encodes the physical "feel" (force direction & magnitude) of Chinese verbs/events!
PREDICATE_FORCES: dict[str, tuple[float, tuple[float, float, float], tuple[float, float, float]]] = {
    # High-tension conflict / victory / crisis
    "杀": (0.2, (0.8, 0.3, -0.6), (-0.75, 0.90, 0.70)),
    "诛杀": (0.3, (0.8, 0.2, -0.7), (-0.80, 0.92, 0.75)),
    "打败": (0.5, (0.95, 0.4, 0.85), (0.55, 0.85, 0.90)),
    "战胜": (0.6, (0.95, 0.4, 0.90), (0.70, 0.85, 0.92)),
    "攻": (0.2, (0.9, 0.5, 0.3), (-0.25, 0.85, 0.80)),
    "破": (0.4, (0.95, 0.3, 0.7), (0.40, 0.85, 0.85)),
    "逃": (0.3, (-0.9, -0.4, -0.3), (-0.45, 0.80, -0.55)),
    "退": (0.2, (-0.75, -0.3, -0.1), (-0.10, 0.35, 0.20)),
    "招降": (0.4, (0.6, 0.2, 0.7), (0.45, 0.50, 0.80)),
    "投降": (0.5, (-0.8, -0.5, -0.8), (-0.55, 0.40, -0.85)),
    "自刎": (1.0, (-0.6, -0.5, -1.0), (-0.95, 0.85, 0.30)),
    "灭": (0.8, (0.85, 0.2, -0.7), (-0.40, 0.85, 0.85)),
    # Rise / appointment / governance
    "任命": (0.3, (0.5, 0.4, 0.65), (0.45, 0.35, 0.65)),
    "封": (0.6, (0.5, 0.5, 0.80), (0.60, 0.45, 0.75)),
    "称王": (0.7, (0.7, 0.5, 0.95), (0.65, 0.70, 0.95)),
    "当上": (0.7, (0.6, 0.4, 0.90), (0.65, 0.55, 0.85)),
    "大赦": (0.8, (0.4, 0.7, 0.60), (0.70, 0.40, 0.75)),
    "统一": (0.9, (0.9, 0.8, 0.95), (0.75, 0.80, 0.95)),
    "建立": (0.6, (0.7, 0.6, 0.85), (0.65, 0.55, 0.80)),
    # Strategy / persuasion / danger
    "献计": (0.2, (0.6, 0.5, 0.4), (0.30, 0.55, 0.60)),
    "舞剑": (0.3, (0.7, 0.2, 0.1), (-0.30, 0.92, 0.50)),
    "鸿门宴": (0.3, (0.5, -0.2, 0.1), (-0.25, 0.95, 0.40)),
    "怀疑": (0.4, (-0.4, -0.6, -0.3), (-0.55, 0.50, -0.20)),
    # Everyday / science / health
    "富含": (0.1, (0.3, 0.6, 0.5), (0.55, 0.25, 0.35)),
    "含有": (0.1, (0.2, 0.5, 0.3), (0.35, 0.15, 0.25)),
    "治疗": (0.4, (0.6, 0.4, 0.7), (0.60, 0.30, 0.60)),
    "预防": (0.2, (0.4, 0.6, 0.5), (0.50, 0.20, 0.55)),
    "导致": (0.5, (0.7, 0.1, -0.5), (-0.55, 0.55, -0.35)),
    "引起": (0.4, (0.6, 0.1, -0.4), (-0.45, 0.45, -0.30)),
    "去除": (0.4, (0.6, 0.5, 0.5), (0.50, 0.30, 0.60)),
}

# Named taste presets (all are simply points in the 3D Self-Taste Vector space!)
TASTE_PRESETS: dict[str, tuple[float, float, float, str]] = {
    "storyteller": (0.55, 0.45, 0.85, "说书品史味（画面强、有起伏）"),
    "friend": (0.85, 0.15, 0.30, "老友茶话味（温润松弛、接地气）"),
    "sharp": (-0.15, 0.90, 0.35, "冷峻犀利味（直戳要害、带锋芒）"),
    "calm": (0.10, -0.45, -0.50, "理性克制味（冷静简练、重逻辑）"),
}


def extract_contextual_clause(subj: str, rel: str, obj: str, sample: str, max_len: int = 44) -> str:
    """Recover a faithful, complete Chinese short clause from the original `sample` sentence.

    Prevents truncated `(S, R, O)` triple distortion such as:
      - `(刘邦, 杀, 白马)` -> `汉高祖刘邦杀白马，要大臣们歃血为盟`
      - `(鸿门宴, 杀, 刘邦)` -> `项羽不服，决定在鸿门宴上杀了刘邦，后来没杀`
      - `(刘邦, 派, 函谷关)` -> `沛公派人把守函谷关`
    """
    fallback = f"{subj}{rel}{obj}"
    s = (sample or "").strip()
    if not s or len(s) < 6:
        return fallback

    # 1. Pick the sentence in `sample` that anchors this triple
    sents = [seg.strip() for seg in re.split(r"[。！？!?\n]+", s) if seg.strip()]
    best_sent = sents[0] if sents else s
    best_hits = -1
    for sent in sents:
        h = (2 if rel in sent else 0) + (1 if subj in sent else 0) + (1 if obj in sent else 0)
        if h > best_hits:
            best_hits = h
            best_sent = sent

    # 2. Split into comma sub-clauses and keep the core clause + immediate context/negation/purpose
    parts = [p.strip() for p in re.split(r"[,，;；]+", best_sent) if p.strip()]
    if not parts:
        return fallback

    core_idx = 0
    core_score = -1
    for i, p in enumerate(parts):
        sc = (3 if rel in p else 0) + (2 if obj in p else 0) + (2 if subj in p else 0)
        if sc > core_score:
            core_score = sc
            core_idx = i

    chosen = [parts[core_idx]]
    # Prepend immediate subject clause if core clause omitted the subject (e.g. "汉高祖刘邦时, 杀白马" or "项羽不服, 决定在鸿门宴上杀了刘邦")
    if core_idx > 0 and subj not in chosen[0] and len(parts[core_idx - 1]) <= 16:
        prev = re.sub(r"^(按理讲[^，,]*|但是|但|不过|其实|后来|于是|所以|因为)", "", parts[core_idx - 1]).strip()
        if prev and not any(bad in prev for bad in ("诡辩", "首先", "其次", "以下")):
            chosen.insert(0, prev)
    # Append immediate next clause if it carries purpose/outcome/negation ("要大臣们歃血为盟", "后来没杀")
    if core_idx + 1 < len(parts):
        nxt = parts[core_idx + 1]
        if len("，".join(chosen)) + len(nxt) <= max_len and not any(bad in nxt for bad in ("诡辩", "首先", "其次", "有几点", "评论")):
            chosen.append(nxt)

    clause = "，".join(chosen)
    # Clean conversational filler / leading connectors
    clause = re.sub(r"^(按理讲是|之所以|但是|但|不过|而且|并且|然后|于是)", "", clause).strip("，,：: ")
    clause = clause.replace("之所以", "")
    # Ensure subject isn't awkwardly split as "汉高祖刘邦时，杀白马" -> "汉高祖刘邦杀白马"
    clause = re.sub(r"时，(?=[杀派攻打建封])", "", clause)
    if len(clause) > max_len:
        clause = clause[:max_len].rstrip("，,、 ") + "…"
    return clause if len(clause) >= 5 else fallback


@dataclass
class SensoryForceState:
    time_force: float         # scalar temporal arc force
    space_force: np.ndarray   # 3D [advance/retreat, open/close, rise/fall]
    emotion_force: np.ndarray # 3D [Valence, Arousal, Dominance]
    total_magnitude: float    # ||F_emo|| + 0.5 * ||F_space||
    dominant_feel: str        # human-readable sensory label ("高张力对峙" / "逆袭上升" / "温和舒缓" ...)


class SensoryExpressionOrgan:
    """Independent「感」control organ: applies physical sensory forces to sculpt natural human speech."""

    def __init__(self, state_path: Path | None = None):
        self.state_path = state_path
        # Model's own 3D Taste Vector: [Warmth (温度), Sharpness (锋芒), Imagery (画面)] in [-1, 1]^3
        self.self_taste: np.ndarray = np.array([0.55, 0.45, 0.75], dtype=np.float64)
        self.taste_updates: int = 0
        self.last_force_report: dict[str, Any] = {}
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path and self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                vec = data.get("self_taste")
                if isinstance(vec, list) and len(vec) == 3:
                    self.self_taste = np.clip(np.array(vec, dtype=np.float64), -1.0, 1.0)
                self.taste_updates = int(data.get("taste_updates", 0))
            except Exception:
                pass

    def _save_state(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.write_text(
                json.dumps(
                    {
                        "self_taste": [round(float(x), 3) for x in self.self_taste],
                        "taste_updates": self.taste_updates,
                        "style_label": self.describe_taste(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def set_taste(self, warmth: float, sharpness: float, imagery: float) -> dict[str, Any]:
        self.self_taste = np.clip(np.array([warmth, sharpness, imagery], dtype=np.float64), -1.0, 1.0)
        self._save_state()
        return self.get_taste_state()

    def set_preset(self, preset_name: str) -> dict[str, Any]:
        if preset_name in TASTE_PRESETS:
            w, s, im, _ = TASTE_PRESETS[preset_name]
            return self.set_taste(w, s, im)
        return self.get_taste_state()

    def reinforce_from_feedback(self, reward: float, last_style_delta: np.ndarray | None = None) -> None:
        """Self-evolve the model's own taste vector when the user enjoys or dislikes a response!"""
        eta = 0.08 * max(-1.0, min(1.0, reward))
        delta = last_style_delta if last_style_delta is not None else np.array([0.4, 0.35, 0.45])
        self.self_taste = np.clip(self.self_taste + eta * delta, -1.0, 1.0)
        self.taste_updates += 1
        self._save_state()

    def describe_taste(self) -> str:
        w, s, im = float(self.self_taste[0]), float(self.self_taste[1]), float(self.self_taste[2])
        if s >= 0.65 and w <= 0.2:
            return "冷峻犀利味"
        if im >= 0.60 and s >= 0.25:
            return "说书品史味"
        if w >= 0.60 and s < 0.45:
            return "老友茶话味"
        if s <= -0.20 and im <= -0.20:
            return "理性克制味"
        return "平衡自然味"

    def get_taste_state(self) -> dict[str, Any]:
        return {
            "self_taste": [round(float(x), 2) for x in self.self_taste],
            "warmth": round(float(self.self_taste[0]), 2),
            "sharpness": round(float(self.self_taste[1]), 2),
            "imagery": round(float(self.self_taste[2]), 2),
            "style_label": self.describe_taste(),
            "taste_updates": self.taste_updates,
            "last_force": self.last_force_report,
        }

    # ------------------------------------------------------------------
    # Physical Force Measurement on Text / Facts
    # ------------------------------------------------------------------
    def measure_clause_force(self, text: str) -> SensoryForceState:
        """Compute (Time, Space3D, Emotion3D) physical force vectors for a clause or fact."""
        t_acc = 0.0
        s_acc = np.zeros(3, dtype=np.float64)
        e_acc = np.zeros(3, dtype=np.float64)
        hits = 0

        for kw, (tf, sf, ef) in PREDICATE_FORCES.items():
            if kw in text:
                t_acc += tf
                s_acc += np.array(sf, dtype=np.float64)
                e_acc += np.array(ef, dtype=np.float64)
                hits += 1

        for ekw, evec in EMOTION_VECTORS.items():
            if len(ekw) >= 2 and ekw in text:
                e_acc += np.array(evec, dtype=np.float64)
                hits += 1

        if hits > 0:
            t_acc /= hits
            # Cap norms cleanly while preserving real vector force magnitude
            if np.linalg.norm(s_acc) > 1.6:
                s_acc = s_acc / np.linalg.norm(s_acc) * 1.6
            if np.linalg.norm(e_acc) > 1.8:
                e_acc = e_acc / np.linalg.norm(e_acc) * 1.8

        e_mag = float(np.linalg.norm(e_acc))
        s_mag = float(np.linalg.norm(s_acc))
        total_mag = e_mag + 0.5 * s_mag

        # Classify the resultant physical feel
        if e_acc[1] >= 0.70 and e_acc[0] < 0.0:
            feel = "高张力博弈/险局"
        elif s_acc[2] >= 0.55 and e_acc[0] >= 0.25:
            feel = "势起翻盘/高光"
        elif s_acc[2] <= -0.55 and e_acc[0] <= -0.35:
            feel = "急转直下/悲壮"
        elif e_acc[0] >= 0.30:
            feel = "轻快正向"
        elif e_acc[0] <= -0.30:
            feel = "沉重警示"
        else:
            feel = "平稳叙事"

        return SensoryForceState(
            time_force=round(t_acc, 2),
            space_force=s_acc,
            emotion_force=e_acc,
            total_magnitude=round(total_mag, 2),
            dominant_feel=feel,
        )

    def superpose_forces(
        self,
        event_force: SensoryForceState,
        user_mood_vad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        """Compute resultant output driving force: F_out = F_event + 0.45*F_user_mood + F_self_taste."""
        u_vad = np.array(user_mood_vad, dtype=np.float64)
        f_emo_out = event_force.emotion_force + 0.45 * u_vad
        # Warmth lifts Valence slightly; Sharpness amplifies Arousal/Dominance; Imagery amplifies Space force!
        w, sharp, img = float(self.self_taste[0]), float(self.self_taste[1]), float(self.self_taste[2])
        f_emo_out = f_emo_out + np.array([0.25 * w, 0.30 * sharp, 0.25 * sharp], dtype=np.float64)
        f_space_out = event_force.space_force * (1.0 + 0.35 * img)

        mag = float(np.linalg.norm(f_emo_out))
        report = {
            "event_feel": event_force.dominant_feel,
            "time_force": event_force.time_force,
            "space_force": [round(float(x), 2) for x in f_space_out],
            "emotion_force_out": [round(float(x), 2) for x in f_emo_out],
            "force_magnitude": round(mag, 2),
            "style_label": self.describe_taste(),
            "self_taste": [round(float(x), 2) for x in self.self_taste],
        }
        self.last_force_report = report
        return report

    # ------------------------------------------------------------------
    # Compositional Human-Language Realizers Driven by Resultant Force F_out
    # ------------------------------------------------------------------
    def _clean_story_sentence(self, s: str) -> str:
        """Strip ugly PDF figure captions / leading broken quotes before speaking."""
        txt = s.strip()
        # Strip leading OCR caption chunks ending with 本纪 / 遗址 / 复原图 / 陶俑 / 器皿
        txt = re.sub(r"^.*?(遗址|复原图|器皿|陶俑|大瓦当|图录|插图)[^\u3002。]*?(?=[项刘张韩樊范曹孙诸])", "", txt)
        txt = txt.lstrip("”’\"」】 】")
        txt = re.sub(r"^【[^】]{1,8}】", "", txt).strip()
        return txt

    def sculpt_entity_story(
        self,
        entity: str,
        raw_stories: list[str],
        fact_clauses: list[str],
        peers: list[str],
        is_continue: bool = False,
        user_mood_vad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[str, dict[str, Any]]:
        """Sculpt raw facts + story beats into natural Chinese prose governed by Time/Space/Emotion forces."""
        cleaned_stories = [self._clean_story_sentence(x) for x in raw_stories]
        cleaned_stories = [x for x in cleaned_stories if len(x) >= 12]

        # 1. Measure physical sensory force of each beat and sort by Time Force (or Tension!)
        beat_forces = [(st, self.measure_clause_force(st)) for st in cleaned_stories]
        all_text = " ".join(cleaned_stories + fact_clauses)
        agg_force = self.measure_clause_force(all_text)
        f_out = self.superpose_forces(agg_force, user_mood_vad)

        w, sharp, img = float(self.self_taste[0]), float(self.self_taste[1]), float(self.self_taste[2])
        e_mag = f_out["force_magnitude"]

        # 2. Opening controlled by Self-Taste & Force Magnitude
        if is_continue:
            if img >= 0.55:
                opener = f"紧接着往后走，{entity}这段戏更有看头："
            elif sharp >= 0.60:
                opener = f"往后看就见真章了——"
            elif w >= 0.55:
                opener = f"接着跟你顺着说{entity}后面的事儿："
            else:
                opener = f"关于{entity}的后续脉络："
        else:
            if sharp >= 0.60 and w <= 0.25:
                opener = f"说白了，看{entity}别只看名头，得看他在关键节点上怎么出牌。"
            elif img >= 0.55:
                opener = f"聊起{entity}，画面一下就拉回那个风起云涌的节骨眼上了——"
            elif w >= 0.55:
                opener = f"哈哈，提起{entity}咱可有的聊了，我挑两段最有意思的跟你唠唠："
            else:
                opener = f"先给你拎出{entity}最核心的两段脉络："

        # 3. Connect consecutive beats using Space-Direction Alignment Force (cos > 0 -> 顺承, cos < 0 -> 转折!)
        woven_parts: list[str] = []
        prev_space: np.ndarray | None = None
        for idx, (st, bf) in enumerate(beat_forces[:2]):
            # Ensure clean sentence ending
            s_clean = st.rstrip("，,;；")
            if not s_clean.endswith(("。", "！", "？", "”")):
                s_clean += "。"
            if idx == 0:
                prefix = "最初，" if (not is_continue and img >= 0.5 and not s_clean.startswith(("起初", "最初", "后来"))) else ""
                woven_parts.append(prefix + s_clean)
            else:
                cos_dir = 0.0
                if prev_space is not None and np.linalg.norm(prev_space) > 1e-4 and np.linalg.norm(bf.space_force) > 1e-4:
                    cos_dir = float(np.dot(prev_space, bf.space_force) / (np.linalg.norm(prev_space) * np.linalg.norm(bf.space_force)))
                if cos_dir < -0.15:
                    conn = "可偏偏话锋一转，" if img >= 0.5 else "不过紧接着，"
                elif bf.time_force >= 0.45:
                    conn = "没过多久，" if img >= 0.5 else "随后，"
                else:
                    conn = "顺势往下，" if sharp >= 0.5 else "紧接着，"
                woven_parts.append(conn + s_clean)
            prev_space = bf.space_force

        # 4. Weave key 3x6 relation facts cleanly without robotic "标签是：A，B，C"
        fact_line = ""
        if fact_clauses:
            # Deduplicate noisy/reversed clauses and merge smoothly
            uniq_fc = list(dict.fromkeys(fact_clauses))[:3]
            if sharp >= 0.60:
                fact_line = f"把这几条线拧成一句话就是：{'；'.join(uniq_fc)}。"
            elif img >= 0.55:
                fact_line = f"一路看下来，最扎眼的几个转折点就是「{'」「'.join(uniq_fc)}」。"
            else:
                fact_line = f"总结起来，核心脉络围绕着：{'、'.join(uniq_fc)}。"

        # 5. Taste-infused punchline / sensory takeaway + natural hook
        takeaway = ""
        if e_mag >= 0.95 and (sharp >= 0.40 or img >= 0.50):
            if agg_force.dominant_feel == "高张力博弈/险局":
                takeaway = "这股刀尖上走钢丝的张力，换成一般人早乱了阵脚。"
            elif agg_force.dominant_feel == "势起翻盘/高光":
                takeaway = "一路从低谷硬生生把局势掰正过来，这股劲头真不简单。"
            elif agg_force.dominant_feel == "急转直下/悲壮":
                takeaway = "读到这儿总免不了替那股大起大落叹一口气。"

        hook = ""
        if peers:
            p0 = peers[0]
            if len(peers) >= 2:
                if w >= 0.55:
                    hook = f"\n想听{entity}后面怎么收场的直接说“然后呢”，或者咱顺道拐去聊聊{p0}、{peers[1]}？"
                elif sharp >= 0.60:
                    hook = f"\n继续往下深挖（说“然后呢”），还是直接把他和{p0}拉出来对比？"
                else:
                    hook = f"\n可说“然后呢”继续推进，或切换至「{p0}」「{peers[1]}」。"
            else:
                hook = f"\n想接着听直接说“然后呢”，也可以聊聊他和{p0}的交集。"

        body = "".join(woven_parts)
        segments = [opener, body]
        if fact_line:
            segments.append(fact_line)
        if takeaway:
            segments.append(takeaway)
        final_text = "\n".join(seg for seg in segments if seg) + hook
        return final_text, f_out

    def sculpt_event_cast(
        self,
        event_kw: str,
        protagonists: list[tuple[float, str, int]],
        win_refs: str,
        scanned_lines: int,
        user_mood_vad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[str, dict[str, Any]]:
        """Sculpt Organ-2 verified event protagonist shares into natural, force-driven Chinese."""
        top_names = [p for _, p, _ in protagonists]
        share_str = "、".join(f"{p}({pct*100:.1f}%)" for pct, p, _ in protagonists)
        ev_force = self.measure_clause_force(event_kw + " " + " ".join(top_names))
        f_out = self.superpose_forces(ev_force, user_mood_vad)
        w, sharp, img = float(self.self_taste[0]), float(self.self_taste[1]), float(self.self_taste[2])

        if len(protagonists) >= 3:
            p1, p2 = protagonists[0][1], protagonists[1][1]
            rest = [p for _, p, _ in protagonists[2:]]
            if img >= 0.55:
                lead = f"要说「{event_kw}」这场戏，真正撑起全场正面交锋的头号双雄是 {p1} 和 {p2}；身边推动局势的关键推手还有 {'、'.join(rest)}。"
            elif sharp >= 0.60:
                lead = f"把无关路人全剔干净，「{event_kw}」的棋盘上就这 {len(protagonists)} 颗真棋子：核心是 {p1} 对垒 {p2}，外围穿针引线的是 {'、'.join(rest)}。"
            elif w >= 0.55:
                lead = f"聊到「{event_kw}」，最核心的肯定是 {p1} 和 {p2} 啦，旁边戏份很重、缺一不可的还有 {'、'.join(rest)}。"
            else:
                lead = f"「{event_kw}」经自注意力核验后的核心人物共 {len(protagonists)} 位："
            text = f"{lead}\n戏份占比：{share_str}。（依据：{win_refs} 等 {scanned_lines} 行）"
        else:
            text = f"「{event_kw}」的核心人物有：{share_str}。（依据：{win_refs} 等 {scanned_lines} 行）"

        return text, f_out

    def sculpt_contrast(
        self,
        e1: str,
        e2: str,
        u1: list[str],
        u2: list[str],
        shared: list[str],
        user_mood_vad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[str, dict[str, Any]]:
        """Sculpt two-entity contrast into sharp, natural Chinese prose governed by Space-Opposition Force."""
        ev_force = self.measure_clause_force(" ".join(u1 + u2 + shared))
        # Contrast inherently injects opposing Space force!
        ev_force.space_force[0] = -0.75
        f_out = self.superpose_forces(ev_force, user_mood_vad)
        w, sharp, img = float(self.self_taste[0]), float(self.self_taste[1]), float(self.self_taste[2])

        c1 = "、".join(u1[:3]) if u1 else "暂无独有记录"
        c2 = "、".join(u2[:3]) if u2 else "暂无独有记录"
        if sharp >= 0.60:
            opener = f"把 {e1} 和 {e2} 放在同一张桌子上比，反差其实一眼就能看穿："
            mid = f"{e1} 这边的核心印记是「{c1}」；反观 {e2}，走的却是另一条路——「{c2}」。"
        elif img >= 0.55:
            opener = f"提起 {e1} 和 {e2}，俩人简直像是硬币的两面："
            mid = f"{e1} 这一头，最鲜明的是「{c1}」；而 {e2} 那一头，最扎眼的是「{c2}」。"
        elif w >= 0.55:
            opener = f"你要拿 {e1} 和 {e2} 放一块儿聊，区别还挺明显的："
            mid = f"{e1} 更偏向「{c1}」，{e2} 则是「{c2}」。"
        else:
            opener = f"{e1} 与 {e2} 的核心差异："
            mid = f"• {e1}：{c1}\n• {e2}：{c2}"

        tail = f"\n不过俩人也有直接交锋/交集的地方：{'、'.join(shared[:2])}。" if shared else ""
        return opener + "\n" + mid + tail, f_out
