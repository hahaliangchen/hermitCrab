"""Sparse Leaky Neural-Dimension Working Memory Cache & Conversational Chatter Engine.

Core Biological Principle ("Dimensions = Neurons"):
  - Unused dimensions stay strictly at 0.0 (zero cost).
  - Active dimensions decay exponentially turn-by-turn:
        h_t[d] = gamma_d * h_{t-1}[d] + x_t[d]
  - Natural forgetting: any dimension with |h_t[d]| < epsilon (0.08) drops to 0.0
    and automatically evicts its attached L1 working-memory neighborhood slice.
  - Conditional re-ignition (Priming / Partial Memory): a warm sub-threshold dimension
    (0.08 ~ 0.45) is immediately boosted back to consciousness when a connected cue arrives.
  - Refractory inhibition: recently spoken facts/passages enter a temporary refractory set
    so "然后呢 / 再说说" naturally advances without repeating itself.
  - Real inference speedup: while a dimension stays glowing hot in RAM, its pre-warmed
    L1 neighborhood & verified attention results answer follow-ups in < 1 ms (vs ~50 ms cold SQLite).
"""

from __future__ import annotations

import math
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

import jieba  # type: ignore

from .multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard
from .sensory_expression import SensoryExpressionOrgan, extract_contextual_clause
from .sensory_vectors import EMOTION_VECTORS, SensoryVectorEngine
from .story_craft import StoryCraftTeacher
from .storyteller import StorytellerEngine
from .thinking_chain import KNOWN_PERSONS

jieba.setLogLevel(20)

# Biological decay half-lives per neuron class
DECAY_GAMMA: dict[str, float] = {
    "entity": 0.66,  # sharp focus switch while keeping top 2-3 recent entities warm
    "event": 0.72,   # event stays warm across 3-4 follow-up turns
    "domain": 0.78,  # domain context lingers for disambiguation (e.g. 水果 vs 科技)
    "mood": 0.80,    # 3D VAD emotional afterglow persists across 4-5 turns
}
FORGET_THRESHOLD = 0.08

# Colloquial emotion cues mapped to VAD tuples (extends EMOTION_VAD with everyday speech)
CHAT_EMOTION_CUES: dict[str, tuple[float, float, float, str]] = {
    "累": (-0.65, -0.55, -0.45, "疲惫"),
    "好累": (-0.75, -0.60, -0.50, "疲惫"),
    "累死": (-0.85, -0.55, -0.55, "极度疲惫"),
    "困": (-0.35, -0.75, -0.35, "犯困"),
    "加班": (-0.55, 0.25, -0.45, "工作疲惫"),
    "烦": (-0.65, 0.45, -0.25, "烦躁"),
    "好烦": (-0.75, 0.55, -0.30, "烦躁"),
    "郁闷": (-0.70, -0.20, -0.45, "郁闷"),
    "难过": (-0.80, -0.25, -0.50, "低落"),
    "伤心": (-0.85, -0.20, -0.55, "伤心"),
    "焦虑": (-0.65, 0.70, -0.55, "焦虑"),
    "压力大": (-0.65, 0.60, -0.50, "高压"),
    "失眠": (-0.60, 0.40, -0.50, "失眠疲惫"),
    "睡不着": (-0.55, 0.35, -0.45, "失眠"),
    "无聊": (-0.30, -0.65, -0.20, "无聊"),
    "生气": (-0.75, 0.75, 0.20, "生气"),
    "气死": (-0.88, 0.88, 0.25, "气愤"),
    "开心": (0.85, 0.55, 0.50, "开心"),
    "高兴": (0.80, 0.50, 0.45, "高兴"),
    "爽": (0.85, 0.70, 0.65, "畅快"),
    "激动": (0.75, 0.85, 0.45, "激动"),
    "哈哈": (0.70, 0.50, 0.40, "愉快"),
    "太好了": (0.85, 0.60, 0.50, "欣喜"),
    "棒": (0.75, 0.45, 0.45, "赞赏"),
    "厉害": (0.75, 0.50, 0.50, "赞叹"),
    "牛": (0.75, 0.55, 0.55, "赞叹"),
    "不错": (0.60, 0.25, 0.35, "满意"),
}

GREETING_WORDS = (
    "你好", "您好", "嗨", "哈喽", "hello", "hi", "在吗", "在不在", "早上好", "上午好", "中午好", "下午好", "晚上好",
)
PRAISE_WORDS = ("真棒", "太棒了", "厉害", "牛逼", "牛啊", "可以啊", "不错啊", "答得不错", "有意思", "聪明", "谢谢", "多谢", "感谢")
BYE_WORDS = ("再见", "拜拜", "晚安", "先走了", "回聊", "下回聊")
CONTINUE_CUES = ("然后呢", "后来呢", "接着说", "继续说", "展开说说", "再说说", "还有吗", "还有呢", "详细说说", "多讲点", "再讲讲")
SINGULAR_PRONOUNS = ("他", "她", "它", "这人", "那人", "这位", "那位", "这个", "那个", "这家伙")
PAIR_PRONOUNS = ("他俩", "他们俩", "她俩", "两人", "这两个", "那两个", "俩人")
CHAT_TOPIC_VERBS = ("聊聊", "聊一聊", "说说", "说一说", "讲讲", "讲一讲", "谈谈", "介绍一下", "科普一下")


@dataclass
class ActiveDim:
    key: str
    kind: str  # entity | event | domain | mood
    label: str
    value: float
    last_turn: int
    reignited: bool = False
    l1_hits: int = 0


@dataclass
class L1EntitySlice:
    entity: str
    facts: list[tuple[str, str, str, int, str, str]] = field(default_factory=list)
    stories: list[tuple[str, int, str]] = field(default_factory=list)
    peers: list[str] = field(default_factory=list)
    built_ms: float = 0.0


class SparseNeuralCache:
    """Biologically-inspired sparse dimension afterglow cache with L1 subgraph priming."""

    def __init__(self, forget_threshold: float = FORGET_THRESHOLD):
        self.forget_threshold = forget_threshold
        self.turn: int = 0
        self.dims: dict[str, ActiveDim] = {}
        # L1 pre-warmed memory tied strictly to live dimension lifetimes!
        self.l1_entities: dict[str, L1EntitySlice] = {}
        self.l1_events: dict[str, dict[str, Any]] = {}
        self.l1_answers: dict[str, dict[str, Any]] = {}
        # Refractory inhibition (prevents repeating already-spoken beats)
        self.spoken_keys: set[str] = set()
        # Lightweight last-turn intent metadata for "那项羽呢？" continuity
        self.last_question: str = ""
        self.last_intent: str = ""  # "chat_entity" | "event_persons" | "contrast" | "nutrition" | "general"
        self.last_primary_entity: str = ""
        self.evicted_last_turn: list[str] = []
        self.reignited_last_turn: list[str] = []
        self.total_l1_hits: int = 0

    def reset(self) -> None:
        self.turn = 0
        self.dims.clear()
        self.l1_entities.clear()
        self.l1_events.clear()
        self.l1_answers.clear()
        self.spoken_keys.clear()
        self.last_question = ""
        self.last_intent = ""
        self.last_primary_entity = ""
        self.evicted_last_turn = []
        self.reignited_last_turn = []

    def decay_step(self) -> list[str]:
        """Advance one conversational beat: exponentially decay all active dims & evict < threshold."""
        self.turn += 1
        self.evicted_last_turn = []
        self.reignited_last_turn = []
        to_remove: list[str] = []

        for k, node in self.dims.items():
            gamma = DECAY_GAMMA.get(node.kind, 0.70)
            node.value *= gamma
            node.reignited = False
            if abs(node.value) < self.forget_threshold:
                to_remove.append(k)

        for k in to_remove:
            node = self.dims.pop(k)
            self.evicted_last_turn.append(node.label)
            # Evict paired L1 RAM slice the moment its neuron fades back to 0.0!
            if node.kind == "entity":
                self.l1_entities.pop(node.label, None)
            elif node.kind == "event":
                self.l1_events.pop(node.label, None)
                # Also drop L1 query answers anchored to that forgotten event
                for qk in [x for x in self.l1_answers if node.label in x]:
                    self.l1_answers.pop(qk, None)

        return self.evicted_last_turn

    def fire(self, kind: str, label: str, impulse: float = 0.85) -> ActiveDim:
        """Excite a neuron/dimension. Detects conditional re-ignition of warm sub-threshold dims!"""
        key = f"{kind}:{label}"
        existing = self.dims.get(key)
        if existing is not None:
            was_warm_sub = (kind != "mood") and (self.forget_threshold <= abs(existing.value) <= 0.55)
            if kind == "mood":
                new_val = max(-1.0, min(1.0, existing.value * 0.55 + impulse * 0.75))
            else:
                new_val = min(1.0, existing.value * 0.55 + impulse)
            existing.value = new_val
            existing.last_turn = self.turn
            if was_warm_sub and new_val >= 0.70:
                existing.reignited = True
                if label not in self.reignited_last_turn:
                    self.reignited_last_turn.append(label)
            return existing

        val = max(-1.0, min(1.0, impulse)) if kind == "mood" else min(1.0, max(0.0, impulse))
        node = ActiveDim(key=key, kind=kind, label=label, value=val, last_turn=self.turn)
        self.dims[key] = node
        return node

    def top_dims(self, kind: str | None = None, limit: int = 8) -> list[ActiveDim]:
        nodes = [n for n in self.dims.values() if kind is None or n.kind == kind]
        nodes.sort(key=lambda n: (abs(n.value), n.last_turn), reverse=True)
        return nodes[:limit]

    def hottest_entities(self, limit: int = 3) -> list[str]:
        return [n.label for n in self.top_dims("entity", limit=limit)]

    def hottest_event(self) -> str | None:
        evts = self.top_dims("event", limit=1)
        return evts[0].label if evts else None

    def hottest_domain(self) -> str | None:
        doms = self.top_dims("domain", limit=1)
        return doms[0].label if doms else None

    def mood_vad(self) -> tuple[float, float, float]:
        v = self.dims["mood:效价V"].value if "mood:效价V" in self.dims else 0.0
        a = self.dims["mood:唤醒A"].value if "mood:唤醒A" in self.dims else 0.0
        d = self.dims["mood:掌控D"].value if "mood:掌控D" in self.dims else 0.0
        return (round(v, 2), round(a, 2), round(d, 2))

    def snapshot(self) -> dict[str, Any]:
        """Compact JSON snapshot for live UI visualization of glowing neural dimensions."""
        active = self.top_dims(limit=14)
        return {
            "turn": self.turn,
            "active_count": len(self.dims),
            "l1_cached_entities": len(self.l1_entities),
            "l1_cached_events": len(self.l1_events),
            "total_l1_hits": self.total_l1_hits,
            "mood_vad": list(self.mood_vad()),
            "evicted": list(self.evicted_last_turn),
            "reignited": list(self.reignited_last_turn),
            "dims": [
                {
                    "kind": n.kind,
                    "label": n.label,
                    "value": round(n.value, 2),
                    "reignited": n.reignited,
                    "l1": (n.kind == "entity" and n.label in self.l1_entities)
                    or (n.kind == "event" and n.label in self.l1_events),
                }
                for n in active
            ],
        }


class ConversationalNeuralLayer:
    """Wraps SparseNeuralCache around PersistentChineseBrain for natural chatting + L1 speedup."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        pos_guard: FastPOSNounGuard,
        sensory: SensoryVectorEngine,
        sense_organ: SensoryExpressionOrgan | None = None,
    ):
        self.conn = conn
        self.pos_guard = pos_guard
        self.sensory = sensory
        self.sense_organ = sense_organ or SensoryExpressionOrgan()
        self.storyteller = StorytellerEngine(self.conn, self.sense_organ)
        self.story_craft = StoryCraftTeacher(
            self.conn,
            self.sense_organ,
            self.storyteller,
            state_path=(self.sense_organ.state_path.parent / "story_craft.json") if self.sense_organ.state_path else None,
        )
        self.dmn_report_fn: Any = None
        self.cache = SparseNeuralCache()

    # ------------------------------------------------------------------
    # L1 Working-Memory Priming (Subgraph Pre-warming for Hot Entities)
    # ------------------------------------------------------------------
    def _ensure_l1_entity(self, entity: str) -> tuple[L1EntitySlice, bool]:
        """Return (L1EntitySlice, was_l1_hit). Cold build takes ~5-15ms; L1 hit takes ~0.01ms!"""
        ent = CANONICAL_ALIASES.get(entity, entity)
        if ent in self.cache.l1_entities:
            node = self.cache.dims.get(f"entity:{ent}")
            if node is not None:
                node.l1_hits += 1
            self.cache.total_l1_hits += 1
            return self.cache.l1_entities[ent], True

        t0 = time.perf_counter()
        cur = self.conn.cursor()
        facts = cur.execute(
            "SELECT subj, rel, obj, freq, domains, sample FROM facts "
            "WHERE subj = ? OR obj = ? ORDER BY freq DESC LIMIT 12",
            (ent, ent),
        ).fetchall()

        # Pull vivid narrative sentences from books (filtered away from noisy metadata/English)
        raw_passages = cur.execute(
            "SELECT book, line_no, text FROM book_passages WHERE text LIKE ? "
            "ORDER BY CASE WHEN book = '史记' THEN 0 WHEN book = '二十五史' THEN 1 WHEN book = '资治通鉴' THEN 2 WHEN book = '中华成语典故' THEN 3 ELSE 4 END, line_no LIMIT 36",
            (f"%{ent}%",),
        ).fetchall()
        stories: list[tuple[str, int, str]] = []
        seen_prefix: set[str] = set()
        for b, lno, txt in raw_passages:
            clean_t = txt.strip()
            if len(clean_t) < 18 or len(clean_t) > 130:
                continue
            if any(bad in clean_t for bad in ("REFLECTIONS", "经典故事", "出版社", "目录", "充值", "手游")):
                continue
            pref = clean_t[:14]
            if pref in seen_prefix:
                continue
            seen_prefix.add(pref)
            stories.append((b, lno, clean_t))
            if len(stories) >= 12:
                break

        # Extract top co-appearing known peer entities for natural follow-up hooks
        peer_cnt: dict[str, int] = {}
        for s, _, o, freq, _, _ in facts:
            other = o if s == ent else s
            if other != ent and len(other) >= 2:
                peer_cnt[other] = peer_cnt.get(other, 0) + int(freq)
        for _, _, stxt in stories[:8]:
            for kp in KNOWN_PERSONS:
                if kp != ent and len(kp) >= 2 and kp in stxt:
                    c_kp = CANONICAL_ALIASES.get(kp, kp)
                    if c_kp != ent:
                        peer_cnt[c_kp] = peer_cnt.get(c_kp, 0) + 3
        peers = [p for p, _ in sorted(peer_cnt.items(), key=lambda x: x[1], reverse=True)[:5]]

        sl = L1EntitySlice(
            entity=ent,
            facts=[(s, r, o, int(fr), d, smp or "") for s, r, o, fr, d, smp in facts],
            stories=stories,
            peers=peers,
            built_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.cache.l1_entities[ent] = sl
        return sl, False

    def _detect_chat_emotions(self, text: str) -> list[tuple[str, float, float, float, str]]:
        hits: list[tuple[str, float, float, float, str]] = []
        # Match longer cues first so "好累"/"累死" wins over "累"
        for kw in sorted(CHAT_EMOTION_CUES.keys(), key=len, reverse=True):
            if kw in text:
                v, a, d, tag = CHAT_EMOTION_CUES[kw]
                hits.append((kw, v, a, d, tag))
                if len(hits) >= 2:
                    break
        if not hits:
            for kw, vec in EMOTION_VECTORS.items():
                if len(kw) >= 2 and kw in text:
                    hits.append((kw, float(vec[0]), float(vec[1]), float(vec[2]), kw))
                    if len(hits) >= 2:
                        break
        return hits

    def _detect_explicit_entities(self, text: str) -> list[str]:
        found: list[str] = []
        for kp in sorted(KNOWN_PERSONS, key=len, reverse=True):
            if len(kp) >= 2 and kp in text:
                c = CANONICAL_ALIASES.get(kp, kp)
                if c not in found:
                    found.append(c)
        if not found:
            cleaned = re.sub(r"(聊聊|聊一聊|说说|讲讲|谈谈|介绍一下|关于|一下|吗|呢|啊|吧|？|\?)", " ", text)
            for tok in jieba.cut(cleaned):
                t = CANONICAL_ALIASES.get(tok.strip(), tok.strip())
                if len(t) >= 2 and self.pos_guard.is_clean_anchor(t) and t not in {
                    "今天", "明天", "昨天", "刚才", "刚刚", "时候", "东西", "事情", "故事", "历史", "问题", "意思", "感觉", "记忆", "维度",
                }:
                    if t not in found:
                        found.append(t)
        return found[:4]

    # ------------------------------------------------------------------
    # Pre-Inference Stage: Decay + Conditional Re-Ignition + Pronoun Resolution
    # ------------------------------------------------------------------
    def pre_process(self, question: str) -> dict[str, Any]:
        """Run biological decay, check conditional re-ignition & L1 fast-path, and resolve pronouns."""
        q = question.strip()
        self.cache.decay_step()

        # 1. Detect & inject emotional VAD neurons if user expresses emotion
        emo_hits = self._detect_chat_emotions(q)
        if emo_hits:
            avg_v = sum(h[1] for h in emo_hits) / len(emo_hits)
            avg_a = sum(h[2] for h in emo_hits) / len(emo_hits)
            avg_d = sum(h[3] for h in emo_hits) / len(emo_hits)
            self.cache.fire("mood", "效价V", avg_v)
            self.cache.fire("mood", "唤醒A", avg_a)
            self.cache.fire("mood", "掌控D", avg_d)

        # 2. Check conditional re-ignition of warm sub-threshold event/entity neurons!
        #    E.g., user mentions "范增"/"舞剑"/"宴会" 3 turns after "鸿门宴" -> re-ignites evt:鸿门宴!
        reignited_events: list[str] = []
        for evt_name, evt_data in list(self.cache.l1_events.items()):
            cast = evt_data.get("cast", [])
            if evt_name in q or any(p in q for p in cast[:6]) or (
                any(cue in q for cue in ("那场", "那个事件", "刚才那个", "那件事", "宴会", "战役", "舞剑"))
                and f"event:{evt_name}" in self.cache.dims
            ):
                self.cache.fire("event", evt_name, 0.85)
                reignited_events.append(evt_name)

        # 3. Resolve pronouns ("他/她/它/他俩") & "那XX呢？" from hottest active entity dimensions!
        resolved_q = q
        resolution_note = ""
        explicit_ents = self._detect_explicit_entities(q)
        hot_ents = self.cache.hottest_entities(limit=3)

        # Pair pronoun ("他俩谁厉害？" / "他们俩有什么区别？")
        if not explicit_ents and any(p in q for p in PAIR_PRONOUNS) and len(hot_ents) >= 2:
            e1, e2 = hot_ents[0], hot_ents[1]
            for p in PAIR_PRONOUNS:
                if p in resolved_q:
                    resolved_q = resolved_q.replace(p, f"{e1}和{e2}", 1)
                    break
            if any(k in resolved_q for k in ("厉害", "强", "好", "比")):
                resolved_q = f"{e1}和{e2}有什么不同？"
            resolution_note = f"神经余辉补全指代：「他俩」→ {e1} + {e2}"
            self.cache.fire("entity", e1, 0.80)
            self.cache.fire("entity", e2, 0.80)
        # Singular pronoun ("他后来怎么样？" / "他最大的对手是谁？" / "它有什么营养？")
        elif not explicit_ents and any(p in q for p in SINGULAR_PRONOUNS) and hot_ents:
            target = hot_ents[0]
            for p in SINGULAR_PRONOUNS:
                if p in resolved_q:
                    resolved_q = resolved_q.replace(p, target, 1)
                    break
            resolution_note = f"神经余辉补全指代：→ {target} (活跃度 {self.cache.dims[f'entity:{target}'].value:.2f})"
            self.cache.fire("entity", target, 0.80)
        # Elliptical switch ("那项羽呢？" / "项羽呢？" / "那赤壁之战呢？")
        elif re.match(r"^(那|还有|换成)?[\u4e00-\u9fff]{2,5}(呢|怎么样|咋样)[？\?]?$", q) and explicit_ents:
            new_ent = explicit_ents[0]
            if self.cache.last_intent == "event_persons":
                resolved_q = f"{new_ent}的人物有谁？"
                resolution_note = f"承接上一轮意图[事件人物] + 切换主角 → {new_ent}"
            elif self.cache.last_intent == "nutrition":
                resolved_q = f"{new_ent}有什么营养价值？"
                resolution_note = f"承接上一轮意图[营养] + 切换主角 → {new_ent}"
            else:
                resolved_q = f"聊聊{new_ent}"
                resolution_note = f"承接话题切换 → 聊聊 {new_ent}"
            self.cache.fire("entity", new_ent, 0.90)

        return {
            "original_q": q,
            "resolved_q": resolved_q,
            "resolution_note": resolution_note,
            "explicit_ents": explicit_ents,
            "emo_hits": emo_hits,
            "reignited_events": reignited_events,
        }

    # ------------------------------------------------------------------
    # Fast L1 Cache Hit & Natural Conversational Layer ("唠嗑")
    # ------------------------------------------------------------------
    def try_fast_or_chat(self, pre: dict[str, Any], t0: float) -> dict[str, Any] | None:
        q = pre["original_q"]
        rq = pre["resolved_q"]
        emo_hits = pre["emo_hits"]
        note = pre["resolution_note"]

        # 0. Memory self-inspection / reset ("你刚才记住了什么？" / "清空记忆")
        if any(k in q for k in ("清空记忆", "重置记忆", "忘掉刚才", "忘了刚才")):
            self.cache.reset()
            self.storyteller.reset()
            return self._wrap(
                "好嘞，我已经把短期活跃神经维度全部归零清空了（长期书库和 3×6 权重完好无损），咱们重新起个话头吧！",
                mode="🧠 神经缓存已清零",
                domain="工作记忆",
                steps=["① 收到手动清零指令 → 所有短期活跃维度归零，L1 预热切片同步释放"],
                t0=t0,
            )

        if any(k in q for k in ("自己在想什么", "刚才在想什么", "发呆想啥", "你在想什么", "自己学了什么", "内心独白", "自省一下")):
            if callable(self.dmn_report_fn):
                txt = self.dmn_report_fn(force_new=("自省一下" in q))
                return self._wrap(
                    txt,
                    mode="💭 默认模式 · 元认知自省",
                    domain="自主思维意识",
                    steps=["① 读取默认模式网络（DMN）最新后台思考独白与元认知状态"],
                    t0=t0,
                )

        if any(k in q for k in ("记住了什么", "记住什么", "聊到哪", "聊了什么", "活跃维度", "神经缓存")):
            top = self.cache.top_dims(limit=8)
            if not top:
                ans = "我现在短期神经缓存里还是空的（所有临时维度都是 0.0），咱们刚起头呢！你想聊点啥？历史、百科还是随便扯闲篇都行。"
            else:
                desc = "、".join(f"{n.label}({n.value:+.2f})" if n.kind == "mood" else f"{n.label}({n.value:.2f})" for n in top)
                ans = f"我脑子里现在还亮着的短期维度有：{desc}。"
                if self.cache.evicted_last_turn:
                    ans += f"\n刚才已经自然衰减归零的有：{'、'.join(self.cache.evicted_last_turn)}。"
                ans += "\n你可以直接顺着这些亮着的词接着问（比如直接说“他后来呢”或“他俩谁厉害”），我会直接从热缓存里秒接！"
            return self._wrap(
                ans,
                mode="🧠 工作记忆自省",
                domain="神经余辉缓存",
                steps=[f"① 读取当前稀疏神经余辉表：共 {len(self.cache.dims)} 个活跃维度，L1 预热实体 {len(self.cache.l1_entities)} 个"],
                t0=t0,
            )

        # 1. L1 Hot-Dimension Fast Hit for Repeated/Sub-Question Event Queries! (< 0.5 ms vs ~60 ms!)
        for evt_name, evt_data in self.cache.l1_events.items():
            if evt_name in rq and any(k in rq for k in ("人物", "有谁", "哪些人", "都有谁", "占比", "除了", "主角")):
                self.cache.total_l1_hits += 1
                self.cache.fire("event", evt_name, 0.95)
                cold_ms = evt_data.get("cold_ms", 55.0)
                cast_shares = evt_data.get("cast_shares", [])
                # Check if user asks specifically about one person in the event ("范增在鸿门宴占比多少？")
                asked_p = [p for p, _ in cast_shares if p in rq and p != evt_name]
                if "占比" in rq and asked_p:
                    p_hit = asked_p[0]
                    pct = dict(cast_shares)[p_hit]
                    ans = f"刚才「{evt_name}」的神经缓存还热着呢！{p_hit} 在这场事件里的交互注意力占比是 {pct*100:.1f}%。"
                elif "除了" in rq:
                    excl = [p for p, _ in cast_shares if p in rq]
                    rest = [f"{p}({pct*100:.1f}%)" for p, pct in cast_shares if p not in excl]
                    ans = f"在「{evt_name}」里除了{'、'.join(excl)}，核心人物还有：{'、'.join(rest)}。"
                else:
                    # Re-sculpt the cached verified cast dynamically through Organ 3 (current Sensory Force & Taste!)
                    protags = [(pct, p, 3) for p, pct in cast_shares]
                    ans, f_rep = self.sense_organ.sculpt_event_cast(
                        evt_name,
                        protags,
                        evt_data.get("win_refs", "热缓存"),
                        evt_data.get("scanned_lines", 0),
                        user_mood_vad=self.cache.mood_vad(),
                    )
                elapsed = (time.perf_counter() - t0) * 1000.0
                speedup = cold_ms / max(elapsed, 0.05)
                return self._wrap(
                    ans,
                    mode=f"⚡ 神经缓存L1热命中 · 感[{self.sense_organ.describe_taste()}] (提速 {speedup:.0f}×)",
                    domain=evt_data.get("domain", "热缓存"),
                    steps=[
                        f"① 命中仍在余辉中的热维度 [事件:{evt_name}]（无需重扫书库与重算自注意力）",
                        f"② 器官3「感」按当前口味向量 {self.sense_organ.get_taste_state()['self_taste']} 实时塑形输出（耗时 {elapsed:.2f} ms，提速 {speedup:.0f}×）",
                    ],
                    terms=[evt_name] + [p for p, _ in cast_shares[:5]],
                    t0=t0,
                    l1_hit=True,
                )

        # 1B. Exact hot L1 answer cache hit for repeated questions while topic stays warm
        q_norm = re.sub(r"[？\?！!。，,\s]", "", rq)
        if q_norm in self.cache.l1_answers:
            cached = self.cache.l1_answers[q_norm]
            self.cache.total_l1_hits += 1
            elapsed = (time.perf_counter() - t0) * 1000.0
            cold_ms = cached.get("cold_ms", 25.0)
            speedup = cold_ms / max(elapsed, 0.05)
            return self._wrap(
                cached["answer"],
                mode=f"⚡ 神经缓存L1热命中 (提速 {speedup:.0f}×)",
                domain=cached.get("domain", "热缓存"),
                steps=[f"① 话题神经维度仍处于激活余辉中 → 直接 L1 热命中（{elapsed:.2f} ms vs 冷启动 {cold_ms:.1f} ms）"],
                terms=cached.get("terms", []),
                t0=t0,
                l1_hit=True,
            )

        # 2. Pure Greetings / Identity / Farewell / Praise ("你好" / "你是谁" / "厉害" / "晚安")
        q_short = re.sub(r"[，,。！!？\?~\s]", "", q).lower()
        if any(q_short == g or (len(q_short) <= 6 and g in q_short) for g in GREETING_WORDS):
            hot = self.cache.hottest_entities(2)
            if hot:
                ans = f"嗨，我在呢！刚才咱正聊到「{'、'.join(hot)}」，脑子里这几个维度还热乎着呢。你想接着往下聊，还是换个新鲜话题？"
            else:
                ans = "嗨！我是跑在你本地 CPU 上的 3×6 分形小大脑。查历史、拆关系、算感官向量或者纯唠嗑都行——今天想聊点啥，或者吐槽两句？"
            return self._wrap(ans, mode="💬 自然唠嗑 · 寒暄", domain="日常对话", t0=t0)

        if any(k in q for k in ("你是谁", "你叫什么", "介绍一下你自己", "你能干嘛", "你会什么")):
            ans = (
                "我是你亲手搭起来的纯 CPU 稀疏 3×6 大脑：核心权重才 22 KB，外挂了 11 本书和 10 万条记忆叶子。"
                "\n现在我还多了一层「神经维度余辉缓存」——跟你聊过的人和事会在脑子里亮一会儿，聊越深接话越快，隔几轮不提就会自然归零忘掉。想试哪块？"
            )
            return self._wrap(ans, mode="💬 自然唠嗑 · 自我认知", domain="日常对话", t0=t0)

        if any(k in q_short for k in BYE_WORDS) and len(q_short) <= 10:
            ans = "好嘞，去忙/早点歇着！我这边的短期活跃维度过会儿会慢慢暗下去，核心记忆和教过我的东西都会稳稳存着，随时回来接着唠。"
            return self._wrap(ans, mode="💬 自然唠嗑 · 道别", domain="日常对话", t0=t0)

        if any(k in q_short for k in PRAISE_WORDS) and len(q_short) <= 12 and not any(k in q for k in ("谁", "什么", "怎么", "为什么")):
            # Positive feedback gently reinforces the model's own 3D Taste Vector!
            self.sense_organ.reinforce_from_feedback(+1.0)
            hot = self.cache.hottest_entities(1)
            tail = f"顺着「{hot[0]}」还想深挖点啥，或者换道更刁钻的题来考我？" if hot else "客气啥！咱接着聊，或者丢个难一点的问题来测试我的破绽。"
            return self._wrap(
                f"哈哈，被夸了我也把刚才这套「{self.sense_organ.describe_taste()}」悄悄强化了一点！{tail}",
                mode="💬 自然唠嗑 · 正向强化口味",
                domain="感官口味演化",
                steps=[f"① 收到正向反馈 → 自主微调自身 3D 口味向量至 {self.sense_organ.get_taste_state()['self_taste']} ({self.sense_organ.describe_taste()})"],
                t0=t0,
            )

        # 3. Emotional Empathy & Casual Life Banter (driven by 3D VAD Sensory Vector!)
        #    Guard: never intercept factual/comparison questions ("暴怒和微笑哪个更强烈？" / "他俩谁厉害？")
        is_question_or_rewrite = bool(note) or any(k in q for k in ("谁", "什么", "怎么", "为什么", "哪个", "对比", "向量", "强烈", "合起来", "相加", "减去", "不同", "区别"))
        if emo_hits and not is_question_or_rewrite and len(q) <= 32 and not pre["explicit_ents"]:
            v, a, d = self.cache.mood_vad()
            tag = emo_hits[0][4]
            steps = [
                f"① 感官情绪维度激活：检测到「{emo_hits[0][0]}」({tag}) → 3D 情绪余辉更新为 VAD=({v:+.2f}, {a:+.2f}, {d:+.2f})",
                "② 语用路由判定为「情绪倾诉/闲聊」→ 拦截百科库冷冰冰科普，切入共情接话通道",
            ]
            if v <= -0.35 and a <= 0.15:
                ans = (
                    f"听出来你现在挺{tag}的，先别硬撑着啦。大脑和身体一样，电量低的时候强行运转效率反而掉得快——"
                    "是今天活儿太密了，还是昨晚没睡好？想安静歇会儿，或者我给你讲段轻松的历史小故事换换脑子？"
                )
            elif v <= -0.35 and a > 0.15:
                ans = (
                    f"隔着屏幕都能感觉到这股{tag}劲儿（唤醒度 A={a:+.2f}）。遇到堵心的事别憋着，说说咋回事？"
                    "哪怕我帮不上现实里的忙，当个靠谱的树洞陪你吐槽两句也行。"
                )
            elif v >= 0.45:
                ans = f"哈哈听着就挺{tag}！心情正高涨（效价 V={v:+.2f}），遇到啥好事了？快分享分享，顺便趁状态好咱聊点有意思的！"
            else:
                ans = "有点提不起劲儿是吧？要不我从书库里随手抽一段有意思的历史典故给你解解闷，或者咱聊聊你最近在琢磨的事？"
            return self._wrap(ans, mode=f"💬 情绪共情唠嗑 (VAD {v:+.1f}/{a:+.1f})", domain="感官情绪对话", steps=steps, t0=t0)

        # Casual everyday food/boredom/story prompts
        if any(k in q for k in ("吃什么", "吃啥", "推荐点吃的", "吃点啥")) and len(q) <= 18:
            v, _, _ = self.cache.mood_vad()
            if v < -0.3:
                ans = "看你刚才状态有点累，今晚别折腾太油腻的——来碗热乎的番茄鸡蛋面、皮蛋瘦肉粥，或者清淡点的炖菜配米饭最舒服。你偏向汤汤水水的还是想吃点重口解馋的？"
            else:
                ans = "想省事就来份盖浇饭或热干面/牛肉面；想犒劳自己可以整顿烤肉、火锅或者砂锅煲！你今天更想吃辣的、清淡的还是面食？"
            return self._wrap(
                ans,
                mode="💬 日常闲聊 · 顺着情绪推荐",
                domain="生活闲聊",
                steps=[f"① 读取当前情绪余辉 V={v:+.2f}，结合生活场景口语回应（不误入百科搜索）"],
                t0=t0,
            )

        # 3A. Story Craft Teacher: Dissect Emotion Curve & Thrill Points ("分析负荆请罪的爽点") OR Invent New Story ("自己编一个故事")!
        self.story_craft.conn = self.conn
        self.storyteller.conn = self.conn
        is_dissect = any(k in q for k in ("爽点", "情绪曲线", "拆解", "拉片", "为什么好看", "好在哪")) and (
            any(k in q for k in ("故事", "负荆请罪", "田忌赛马", "鸿门宴", "卧薪尝胆", "围魏救赵", "草船借箭", "完璧归赵", "破釜沉舟", "孔雀"))
            or self.storyteller.active_story is not None
        )
        if is_dissect:
            target_q = q
            if not any(ex in q for ex in ("负荆请罪", "田忌赛马", "鸿门宴", "卧薪尝胆", "围魏救赵", "草船借箭", "完璧归赵", "破釜沉舟", "孔雀")) and self.storyteller.active_story is not None:
                target_q = self.storyteller.active_story.title
            ds = self.story_craft.dissect_story(target_q)
            if ds.get("ok"):
                self.cache.fire("event", ds["title"], 0.95)
                self.cache.fire("domain", ds["archetype"], 0.90)
                return self._wrap(
                    ds["summary"],
                    mode=f"🎬 拆书学爽点 · 【{ds['archetype']}】",
                    domain=ds["source"],
                    steps=[
                        f"① 将《{ds['title']}》拆成 {len(ds['beats'])} 个戏剧节拍，逐拍计算 3D 情绪力场 (V, A, D)",
                        f"② 自动锁定蓄力低谷（第 {ds['dip_beat']} 拍）与核心爽点（第 {ds['thrill_beat']} 拍，情绪跃迁 ΔV={ds['thrill_delta_v']:+.2f}）",
                        f"③ 抽象归类为【{ds['archetype']}】叙事力场曲线并持久化记忆（共习得 {ds['learned_count']} 篇）",
                    ],
                    terms=[ds["title"], ds["archetype"]],
                    t0=t0,
                )

        is_compose = any(k in q for k in ("编一个", "编个", "自己编", "创作一个", "写个原创", "写一个原创", "现编", "套路编")) or (
            any(k in q for k in ("编", "创作", "原创")) and "故事" in q
        )
        if is_compose:
            cp = self.story_craft.compose_original_story(q, user_mood_vad=self.cache.mood_vad())
            if cp.get("ok"):
                self.cache.fire("event", cp["title"], 0.95)
                self.cache.fire("domain", f"{cp['setting']}·{cp['archetype']}", 0.90)
                ab_steps = [
                    f"第 {b['act']} 幕（{b['role']}）：目标效价 V={b['target_V']:+.2f} | 实测自检 V={b['actual_V']:+.2f}, 唤醒 A={b['actual_A']:+.2f}"
                    for b in cp["audit_beats"]
                ]
                return self._wrap(
                    cp["story_text"],
                    mode=f"✍️ 原创编故事 · {cp['setting']}×【{cp['archetype']}】",
                    domain="叙事力场创作",
                    steps=[f"① 调取已学【{cp['archetype']}】情绪力场曲线 + 器官3「感」口味[{self.sense_organ.describe_taste()}]"] + ab_steps,
                    terms=[cp["title"], cp["archetype"], cp["setting"]],
                    t0=t0,
                )

        # 3B. Three-Organ Storyteller ("讲个负荆请罪的故事" / "讲个睡前故事" / "讲个哲理故事" / "再讲一个"!)
        self.storyteller.conn = self.conn
        if self.storyteller.is_story_request(q):
            st_res = self.storyteller.tell_story(q, user_mood_vad=self.cache.mood_vad(), is_continue=False)
            if st_res.get("ok"):
                self.cache.fire("event", st_res["title"], 0.95)
                self.cache.fire("domain", st_res["source"], 0.80)
                for idx_c, ch in enumerate(st_res.get("characters", [])[:4]):
                    self.cache.fire("entity", ch, max(0.50, 0.90 - idx_c * 0.12))
                self.cache.last_intent = "story"
                f_rep = st_res.get("force", {})
                steps = [
                    f"① 器官1定位完整故事章节：《{st_res['title']}》（来源：{st_res['source']}，已过滤目录与词典元信息）",
                    f"② 器官3「感」力场说书塑形：体感={f_rep.get('event_feel', '自然')} | 合力 ||F||={f_rep.get('force_magnitude', 0.0)} | 口味={self.sense_organ.describe_taste()}",
                ]
                if st_res.get("characters"):
                    steps.append(f"③ 故事主角已点亮进神经余辉缓存：{'、'.join(st_res['characters'])}（你可以直接追问他们或说「接着讲」）")
                return self._wrap(
                    st_res["text"],
                    mode=f"📖 三器官说书 · 《{st_res['title']}》",
                    domain=st_res["source"],
                    steps=steps,
                    terms=[st_res["title"]] + st_res.get("characters", [])[:4],
                    t0=t0,
                )

        # 4. Progressive Continuation ("然后呢？" / "接着讲" / "接着说" / "再说说" / "还有吗" / "他后来怎么样？")
        is_continue = any(c in q for c in CONTINUE_CUES + ("接着讲", "继续讲", "结局呢", "后来怎么样")) or (
            any(k in q for k in ("后来", "后面", "之后", "结局", "怎么样了", "咋样了"))
            and (not pre["explicit_ents"] or len(q) <= 10)
        )
        if is_continue:
            # If we are mid-story and user says "接着讲 / 后来呢？", seamlessly continue the exact story chapter!
            if (
                self.cache.last_intent == "story"
                and self.storyteller.active_story is not None
                and not self.storyteller.active_story.finished
                and not pre["explicit_ents"]
            ):
                st_res = self.storyteller.tell_story(q, user_mood_vad=self.cache.mood_vad(), is_continue=True)
                if st_res.get("ok"):
                    self.cache.fire("event", st_res["title"], 0.95)
                    for ch in st_res.get("characters", [])[:4]:
                        self.cache.fire("entity", ch, 0.85)
                    return self._wrap(
                        st_res["text"],
                        mode=f"📖 续讲故事 · 《{st_res['title']}》",
                        domain=st_res["source"],
                        steps=[f"① 沿活跃故事游标无缝续讲《{st_res['title']}》下一剧情段（零复读）"],
                        terms=[st_res["title"]] + st_res.get("characters", [])[:4],
                        t0=t0,
                    )
            target = pre["explicit_ents"][0] if pre["explicit_ents"] else (self.cache.hottest_entities(1)[0] if self.cache.hottest_entities(1) else "")
            if target:
                return self._tell_entity_story(target, is_continue=True, note=note or f"沿热维度 [{target}] 跳过已讲不应期继续往下讲", t0=t0)
            return self._wrap("咱们刚才还没锁定主角呢——你想让我接着讲谁，或者哪个事件？", mode="💬 唠嗑追问", domain="工作记忆", t0=t0)

        # 5. Open-ended Conversational Topic Start ("聊聊刘邦" / "说说曹操" / "讲讲苹果")
        if any(v in rq for v in CHAT_TOPIC_VERBS) and not any(k in rq for k in ("区别", "不同", "对比", "有谁", "哪些人", "行数", "文件", "模块")):
            ents = self._detect_explicit_entities(rq)
            if ents:
                return self._tell_entity_story(ents[0], is_continue=False, note=note, t0=t0)

        return None

    def _tell_entity_story(self, entity: str, is_continue: bool, note: str, t0: float) -> dict[str, Any]:
        """Deliver conversational, non-repetitive story beats using L1 neural cache + refractory inhibition."""
        ent = CANONICAL_ALIASES.get(entity, entity)
        self.cache.fire("entity", ent, 0.95)
        self.cache.last_intent = "chat_entity"
        self.cache.last_primary_entity = ent

        sl, was_l1 = self._ensure_l1_entity(ent)

        # Pick 2-3 fresh, non-refractory story beats or facts
        picked_lines: list[str] = []
        picked_sources: list[str] = []
        for b, lno, txt in sl.stories:
            ref_key = f"story:{b}:{lno}"
            if ref_key in self.cache.spoken_keys:
                continue
            self.cache.spoken_keys.add(ref_key)
            picked_lines.append(txt)
            picked_sources.append(f"《{b}》L{lno}")
            if len(picked_lines) >= 2:
                break

        fact_clauses: list[str] = []
        for s, r, o, _, dom, smp in sl.facts:
            fkey = f"fact:{s}:{r}:{o}"
            if fkey in self.cache.spoken_keys:
                continue
            self.cache.spoken_keys.add(fkey)
            fact_clauses.append(extract_contextual_clause(s, r, o, smp))
            if dom:
                self.cache.fire("domain", dom.split("·")[0], 0.70)
            if len(fact_clauses) >= 2:
                break

        if not picked_lines and not fact_clauses:
            ans = f"关于「{ent}」我脑子里这一轮能顺口讲的精彩段子差不多都倒给你啦！要不咱聊聊跟他关系很近的{'、'.join(sl.peers[:2]) if sl.peers else '别的人物'}？"
            f_report = self.sense_organ.get_taste_state()
        else:
            # Excite top peers mildly (sub-threshold priming!) so user can immediately pivot to them!
            if sl.peers:
                self.cache.fire("entity", sl.peers[0], 0.42)
                if len(sl.peers) >= 2:
                    self.cache.fire("entity", sl.peers[1], 0.34)
            # Organ 3 (「感」) sculpts the raw beats & facts using Time/Space/Emotion Vector Forces!
            ans, f_report = self.sense_organ.sculpt_entity_story(
                entity=ent,
                raw_stories=picked_lines,
                fact_clauses=fact_clauses,
                peers=sl.peers,
                is_continue=is_continue,
                user_mood_vad=self.cache.mood_vad(),
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        steps = []
        if note:
            steps.append(f"① {note}")
        if was_l1:
            speedup = sl.built_ms / max(elapsed, 0.05)
            steps.append(f"⚡ 器官1命中 L1 神经预热切片 [{ent}]（免查 SQLite，耗时 {elapsed:.2f} ms vs 首次冷建 {sl.built_ms:.1f} ms，提速 {speedup:.0f}×）")
            mode = f"⚡ 热缓存唠嗑 · 感[{self.sense_organ.describe_taste()}]"
        else:
            steps.append(f"❄️ 器官1冷激活 [{ent}]：从书库预热 {len(sl.stories)} 段剧情 + {len(sl.facts)} 条关系入 L1 神经切片")
            mode = f"💬 自然唠嗑 · 感[{self.sense_organ.describe_taste()}]"
        steps.append(
            f"🎭 器官3「感」力场叠加：事件体感={f_report.get('event_feel', '自然')} | "
            f"合力强度 ||F||={f_report.get('force_magnitude', 0.0)} | 自身口味={self.sense_organ.describe_taste()} {self.sense_organ.get_taste_state()['self_taste']}"
        )
        steps.append(f"② 不应期抑制已讲段落（{', '.join(picked_sources) or '关系事实'}），并轻度预激活关联人物维度：{', '.join(sl.peers[:3]) or '无'}")

        return self._wrap(
            ans,
            mode=mode,
            domain="三器官唠嗑",
            steps=steps,
            terms=[ent] + sl.peers[:3],
            t0=t0,
            l1_hit=was_l1,
        )

    # ------------------------------------------------------------------
    # Post-Inference Stage: Excite Fired Dims & Populate L1 Cache
    # ------------------------------------------------------------------
    def post_record(self, pre: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """Inject newly activated entities/events/domains into SparseNeuralCache and attach live snapshot."""
        rq = pre["resolved_q"]
        mode = str(result.get("mode", ""))
        domain = str(result.get("domain", ""))
        terms = list(result.get("terms") or [])
        cold_ms = float(result.get("ms", 0.0))

        # 1. Inject domain neuron
        if domain:
            primary_dom = domain.split("·")[0].strip()
            if primary_dom and len(primary_dom) <= 10:
                self.cache.fire("domain", primary_dom, 0.85)

        # 2. If this was a Two-Stage Event Self-Attention result -> cache the verified cast in L1
        #    AND pass through Organ 3 (「感」) to sculpt natural human prose with current taste force!
        if "自注意力主角校验" in mode and terms:
            evt_kw = terms[0]
            self.cache.fire("event", evt_kw, 1.0)
            self.cache.last_intent = "event_persons"
            raw_ans = str(result.get("answer", ""))
            cast_shares = [(m.group(1), float(m.group(2)) / 100.0) for m in re.finditer(r"([\u4e00-\u9fff]{2,4})\((\d+\.\d+)%\)", raw_ans)]
            ref_m = re.search(r"依据：(.+?)\s*等\s*(\d+)\s*行", raw_ans)
            win_refs = ref_m.group(1) if ref_m else "书库核心窗"
            scanned_lines = int(ref_m.group(2)) if ref_m else 0
            if cast_shares:
                protags = [(pct, p, 3) for p, pct in cast_shares]
                sculpted, f_rep = self.sense_organ.sculpt_event_cast(
                    evt_kw, protags, win_refs, scanned_lines, user_mood_vad=self.cache.mood_vad()
                )
                result["answer"] = sculpted
                steps = list(result.get("thinking_steps") or [])
                steps.append(
                    f"⑤ 器官3「感」力场表达：体感={f_rep['event_feel']} | 合力 ||F||={f_rep['force_magnitude']} | 口味={f_rep['style_label']}"
                )
                result["thinking_steps"] = steps
            self.cache.l1_events[evt_kw] = {
                "answer": result.get("answer", ""),
                "domain": domain,
                "cast": [p for p, _ in cast_shares],
                "cast_shares": cast_shares,
                "win_refs": win_refs,
                "scanned_lines": scanned_lines,
                "cold_ms": cold_ms,
            }
            for idx_p, (p, pct) in enumerate(cast_shares[:6]):
                self.cache.fire("entity", p, min(0.95, 0.40 + pct * 2.2 - idx_p * 0.04))
        elif "双锚对比" in mode:
            # Pass Organ-2 contrast diff through Organ-3 Space-Opposition Force realizer!
            raw_ans = str(result.get("answer", ""))
            m1 = re.search(r"【([^】]+?)\s*独有脉络】([^\n]+)", raw_ans)
            m2 = re.search(r"【([^】]+?)\s*独有脉络】([^\n]+)", raw_ans[m1.end():]) if m1 else None
            if m1 and m2:
                e1, e2 = m1.group(1).strip(), m2.group(1).strip()
                u1 = [x.strip() for x in m1.group(2).split("；") if x.strip()]
                u2 = [x.strip() for x in m2.group(2).split("；") if x.strip()]
                shared = [x for x in u1 if x in u2]
                u1_only = [x for x in u1 if x not in shared] or u1
                u2_only = [x for x in u2 if x not in shared] or u2
                sculpted, f_rep = self.sense_organ.sculpt_contrast(
                    e1, e2, u1_only, u2_only, shared, user_mood_vad=self.cache.mood_vad()
                )
                result["answer"] = sculpted
                steps = list(result.get("thinking_steps") or [])
                steps.append(
                    f"🎭 器官3「感」反向空间力塑形：空间力={f_rep['space_force']} | 口味={f_rep['style_label']}"
                )
                result["thinking_steps"] = steps
            self.cache.last_intent = "contrast"
            for idx_t, t in enumerate(terms[:4]):
                if len(t) >= 2:
                    self.cache.fire("entity", t, max(0.55, 0.92 - idx_t * 0.10))
        else:
            # Record entity neurons & intent
            if any(k in rq for k in ("营养", "成分")):
                self.cache.last_intent = "nutrition"
            elif any(k in rq for k in ("不同", "区别", "对比")):
                self.cache.last_intent = "contrast"
            else:
                self.cache.last_intent = "general"

            for idx_t, t in enumerate(terms[:4]):
                if len(t) >= 2 and t not in {"后世", "不同", "区别", "人物"}:
                    self.cache.fire("entity", t, max(0.45, 0.92 - idx_t * 0.14))
                    # Pre-warm L1 slice for the hottest primary entity if answered cleanly
                    if idx_t == 0 and result.get("answered") and t in KNOWN_PERSONS:
                        self._ensure_l1_entity(t)

            # Cache cold non-trivial answers in L1 tied to current hot dims (max 16 entries)
            if result.get("answered") and cold_ms >= 3.0:
                q_norm = re.sub(r"[？\?！!。，,\s]", "", rq)
                if len(self.cache.l1_answers) >= 16:
                    self.cache.l1_answers.pop(next(iter(self.cache.l1_answers)))
                self.cache.l1_answers[q_norm] = {
                    "answer": result.get("answer", ""),
                    "domain": domain,
                    "terms": terms,
                    "cold_ms": cold_ms,
                }

        # Prepend pronoun/re-ignition note into thinking_steps if one occurred
        if pre["resolution_note"]:
            steps = list(result.get("thinking_steps") or [])
            steps.insert(0, f"🧠 {pre['resolution_note']}")
            result["thinking_steps"] = steps

        self.cache.last_question = rq
        result["neural_cache"] = self.cache.snapshot()
        result["sensory_taste"] = self.sense_organ.get_taste_state()
        return result

    def _wrap(
        self,
        answer: str,
        mode: str,
        domain: str,
        t0: float,
        steps: list[str] | None = None,
        terms: list[str] | None = None,
        l1_hit: bool = False,
    ) -> dict[str, Any]:
        return {
            "answered": True,
            "mode": mode,
            "domain": domain,
            "answer": answer,
            "thinking_steps": steps or [],
            "terms": terms or [],
            "l1_hit": l1_hit,
            "ms": (time.perf_counter() - t0) * 1000.0,
            "neural_cache": self.cache.snapshot(),
            "sensory_taste": self.sense_organ.get_taste_state(),
        }
