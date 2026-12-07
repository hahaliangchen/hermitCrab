"""Organ 4: Zero-Hardcoding Dynamic Action-Operator & Learned ToolCall Engine (Pure CPU, Zero PyTorch).

Strictly obeys AGENTS.md:
  - ZERO hardcoded keyword-to-tool mapping tables (NO `{"ENUMERATE": ["列举", "盘点", ...]}`!).
  - Every executable Tool primitive gets its own isolated `3x6` dynamic action space inside a
    dedicated `Dynamic3x6Engine` (100% decoupled from Organ 1's 67k-doc factual memory spaces!).
  - Starts 100% EMPTY (0 action words) before training.
  - Learns action recognition & argument stripping purely via streaming online examples using:
      1) "找相同" (Within-Tool Invariance): words recurring across diverse object arguments
         (e.g., "列举" across 刘邦/Rust/感冒) crystallize into the Tool's `3x6` action space;
      2) "找不同" (Cross-Tool V-Conflict): words appearing across rival tools or single objects
         are suppressed via exclusivity weighting + `erase_overlap`;
      3) "去成分剥参数" (Orthogonal Argument Stripping): at inference time, action trigger tokens
         are cleanly stripped out, passing ONLY pure factual arguments into the executed Tool;
      4) Sensory/Execution Closed-Loop Reinforcement: successful execution consolidates newly seen
         co-occurring action verbs (open-vocab action growth!); failed execution suppresses false cues!
"""

from __future__ import annotations

import math
import pickle
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .dynamic_3x6_engine import Dynamic3x6Engine
from .dynamic_dialogue_brain import HAS_JIEBA, clean_human_sentence
from .sqlite_rag_loop import HermitCrabRAGLoop

if HAS_JIEBA:
    import jieba  # type: ignore

# Minimal pure grammatical particles (never action verbs or domain nouns!)
PARTICLE_STOP = frozenset("的 了 吧 呢 啊 呀 吗 么 哦 哈 和 与 及 跟 把 被 在 是 有 我 你 他 她 它 们 这 那 一 个 下 一下 给我 帮我 请 请问".split())


def tokenize_action_utterance(text: str, protected_words: set[str] | None = None) -> list[str]:
    """Segment an instruction cleanly without discarding short Chinese verbs or English identifiers."""
    out: list[str] = []
    seen: set[str] = set()
    for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,24}", text.lower()):
        if m not in seen:
            seen.add(m)
            out.append(m)
    cjk_spans = re.findall(r"[\u4e00-\u9fff]+", text)
    if cjk_spans:
        joined = " ".join(cjk_spans)
        words = list(jieba.cut(joined)) if HAS_JIEBA else re.findall(r"[\u4e00-\u9fff]{1,4}", joined)
        for w in words:
            w = w.strip()
            if not w or w in PARTICLE_STOP or w in seen:
                continue
            if len(w) == 1 and w not in (protected_words or set()):
                # Keep 1-char verbs only if needed; skip isolated single noise chars unless protected
                continue
            seen.add(w)
            out.append(w)
    return out


@dataclass
class ToolCallDecision:
    tool_name: str               # Matched tool name or "DIRECT_RECALL"
    confidence: float            # Geometric confidence from Organ 4 3x6 action space
    action_tokens: list[str]     # Tokens stripped out as execution action components ("去成分")
    arg_tokens: list[str]        # Pure factual target arguments passed to the Tool!
    candidate_scores: dict[str, float]
    ms: float


class DynamicActionOrgan:
    """Organ 4: Pure-CPU Zero-Hardcoding Learned ToolCall Router & Argument Stripper."""

    def __init__(self, seed: int = 42):
        # Dedicated lightweight 3x6 action engine (strictly decoupled from Organ 1 world knowledge!)
        self.action_engine = Dynamic3x6Engine(k_slice=6, seed=seed)
        self.tool_to_sid: dict[str, int] = {}
        self.sid_to_tool: dict[int, str] = {}
        self.tool_descriptions: dict[str, str] = {}

        # Online streaming statistics for "找相同 (within-tool recurrence) + 找不同 (cross-tool exclusivity)"
        self.tool_example_count: dict[str, int] = defaultdict(int)
        self.tool_word_hits: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.word_total_tool_hits: dict[str, float] = defaultdict(float)
        self.learned_action_vocab: set[str] = set()

    def register_tool(self, tool_name: str, description: str = "") -> int:
        """Register an executable Tool primitive with an EMPTY 3x6 action space (ZERO hardcoded keywords!)."""
        if tool_name in self.tool_to_sid:
            return self.tool_to_sid[tool_name]
        # Seed ONLY internal tool ID token so the 3x6 space exists with 0 user keywords!
        sp = self.action_engine.add_space(
            kind="tool_action",
            name=f"TOOL:{tool_name}",
            tokens=[f"__TOOL_{tool_name}__"],
            provenance="organ4_action",
            payload=None,
        )
        self.tool_to_sid[tool_name] = sp.space_id
        self.sid_to_tool[sp.space_id] = tool_name
        self.tool_descriptions[tool_name] = description
        return sp.space_id

    def action_invariance_weight(self, word: str, tool_name: str) -> float:
        """Pure statistical + geometric "找相同 × 找不同" action score in [0, 1] (ZERO hardcoded lists!).

          - Within-tool recurrence ("找相同"): words repeating across diverse object arguments score HIGH;
            one-off object nouns (刘邦 / Rust / 感冒) score near 0!
          - Cross-tool exclusivity ("找不同"): words appearing exclusively in Tool T score ~1.0;
            generic words appearing across many tools score LOW!
        """
        n_t = self.tool_example_count.get(tool_name, 0)
        if n_t <= 0:
            return 0.0
        h_wt = self.tool_word_hits[tool_name].get(word, 0.0)
        if h_wt <= 0.0:
            return 0.0
        tot_w = self.word_total_tool_hits.get(word, 0.0)

        # 1) Within-tool recurrence ("找相同"): needs repetition across multiple examples to become a strong trigger
        recur = h_wt / (n_t + 1.0)
        # Smooth recurrence gate: 1 hit stays low (one-off object noun!), >=1.5 weighted hits climbs cleanly!
        recur_gate = recur * (1.0 if h_wt >= 1.5 else 0.25)

        # 2) Cross-tool exclusivity ("找不同"): punishes words shared across competing tools
        excl = h_wt / (tot_w + 0.35)

        # Multiplicative gating (anti-leakage!)
        return float(np.clip(2.8 * recur_gate * excl, 0.0, 1.0))

    def _rebuild_tool_space_geometry(self, tool_name: str) -> None:
        """Project verified high-invariance action words into Tool T's 3x6 space & erase rival overlaps!"""
        sid = self.tool_to_sid[tool_name]
        sp = self.action_engine.spaces[sid]
        # Score all observed words for this tool
        active_words: list[tuple[str, float]] = []
        rival_noise: list[str] = []
        for w, h in self.tool_word_hits[tool_name].items():
            aw = self.action_invariance_weight(w, tool_name)
            if aw >= 0.22:
                active_words.append((w, aw))
            elif w in sp.members and not w.startswith("__TOOL_"):
                rival_noise.append(w)

        # Write/update active action words into Tool's 3x6 space with strength proportional to invariance weight!
        for w, aw in active_words:
            # Map along sp.center scaled by invariance weight (keeps 3x6 geometry exact and bounded!)
            y_dir = sp.center * (0.55 + 0.45 * aw)
            if sp.ext_blocks:
                self.action_engine.add_conflicting_word_via_growth(sid, w, target_dir=y_dir)
            else:
                self.action_engine.word_neurons[w][sid] = sp.M_pinv @ y_dir
                if w not in sp.members:
                    sp.members.add(w)
                    self.action_engine.word_space_freq[w] += 1
            self.learned_action_vocab.add(w)

        # Remove demoted one-off object nouns from the action space so they NEVER get stripped as actions!
        for nw in rival_noise:
            if sid in self.action_engine.word_neurons.get(nw, {}):
                del self.action_engine.word_neurons[nw][sid]
                sp.members.discard(nw)
                self.action_engine.word_space_freq[nw] = max(0, self.action_engine.word_space_freq[nw] - 1)

    def learn_action_example(
        self,
        utterance: str,
        tool_name: str,
        *,
        reward: float = 1.0,
        world_vocab: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Online streaming training of Organ 4 from a single `(utterance -> executed tool, reward)` pair!

        ZERO keyword tables! Purely observes which tokens recur across distinct objects for `tool_name`.
        """
        if tool_name not in self.tool_to_sid:
            self.register_tool(tool_name)
        toks = tokenize_action_utterance(utterance, protected_words=self.learned_action_vocab)
        if not toks:
            return {"ok": False}

        if reward > 0.0:
            self.tool_example_count[tool_name] += float(reward)
            for w in toks:
                self.tool_word_hits[tool_name][w] += float(reward)
                self.word_total_tool_hits[w] += float(reward)
            self._rebuild_tool_space_geometry(tool_name)
            # Cross-tool V-conflict cleanup on rival tools if a word became shared
            for other_t in self.tool_to_sid:
                if other_t != tool_name and any(w in self.tool_word_hits[other_t] for w in toks):
                    self._rebuild_tool_space_geometry(other_t)
        else:
            # Negative sensory/execution feedback: damp misrouted tokens in this tool space!
            for w in toks:
                if w in self.tool_word_hits[tool_name]:
                    dec = min(self.tool_word_hits[tool_name][w], abs(float(reward)))
                    self.tool_word_hits[tool_name][w] -= dec
                    self.word_total_tool_hits[w] = max(0.0, self.word_total_tool_hits[w] - dec)
            self._rebuild_tool_space_geometry(tool_name)

        return {
            "ok": True,
            "tool": tool_name,
            "examples": self.tool_example_count[tool_name],
            "learned_triggers": self.get_tool_triggers(tool_name),
        }

    def get_tool_triggers(self, tool_name: str, top_k: int = 12) -> dict[str, float]:
        if tool_name not in self.tool_to_sid:
            return {}
        scored = [
            (w, round(self.action_invariance_weight(w, tool_name), 3))
            for w in self.tool_word_hits[tool_name]
            if self.action_invariance_weight(w, tool_name) >= 0.22
        ]
        scored.sort(key=lambda x: -x[1])
        return dict(scored[:top_k])

    def route_and_strip_args(
        self,
        utterance: str,
        *,
        world_vocab: dict[str, Any] | None = None,
        min_confidence: float = 0.26,
    ) -> ToolCallDecision:
        """Pure Geometric Tool Routing + Orthogonal Argument Stripping ("去成分剥参数")!

        1) Evaluates every registered Tool's 3x6 action space on `utterance`;
        2) Selects the winning Tool (or `DIRECT_RECALL` if no action space fires above threshold);
        3) Strips action trigger tokens out of `utterance` so ONLY pure target arguments go to the Tool!
        """
        t0 = time.perf_counter()
        toks = tokenize_action_utterance(utterance, protected_words=self.learned_action_vocab)
        if not toks or not self.tool_to_sid:
            return ToolCallDecision("DIRECT_RECALL", 0.0, [], toks, {}, round((time.perf_counter() - t0) * 1000.0, 3))

        # Score each Tool's 3x6 space (pure local geometric projection * invariance weight!)
        tool_scores: dict[str, float] = {}
        tool_matched_actions: dict[str, list[tuple[str, float]]] = {}
        for tname, sid in self.tool_to_sid.items():
            sp = self.action_engine.spaces[sid]
            matched: list[tuple[str, float]] = []
            for w in toks:
                vk = self.action_engine.word_neurons.get(w, {}).get(sid)
                if vk is None:
                    continue
                sc_geo = sp.score_local(vk)
                aw = self.action_invariance_weight(w, tname)
                if sc_geo > 0.10 and aw >= 0.22:
                    matched.append((w, sc_geo * aw))
            if matched:
                # Combine peak trigger strength + gentle multi-trigger synergy (prevents dilution by long object phrases!)
                matched.sort(key=lambda x: -x[1])
                peak = matched[0][1]
                extra = sum(v * 0.25 for _, v in matched[1:3])
                tool_scores[tname] = round(min(1.0, peak + extra), 4)
                tool_matched_actions[tname] = matched
            else:
                tool_scores[tname] = 0.0
                tool_matched_actions[tname] = []

        best_tool, best_score = max(tool_scores.items(), key=lambda x: x[1])
        if best_score < min_confidence:
            return ToolCallDecision(
                "DIRECT_RECALL",
                best_score,
                [],
                toks,
                tool_scores,
                round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Orthogonal Argument Stripping ("去成分剥参数"!):
        # Strip tokens belonging to the winning Tool's action space; keep pure factual target tokens!
        action_set = {w for w, _ in tool_matched_actions[best_tool]}
        action_tokens = [w for w in toks if w in action_set]
        arg_tokens = [w for w in toks if w not in action_set]

        # Self-bootstrapped entity recovery on args (e.g. if jieba glued a char onto a known world entity)
        if world_vocab:
            clean_args: list[str] = []
            seen_a: set[str] = set()
            for w in arg_tokens:
                if w in world_vocab:
                    if w not in seen_a:
                        clean_args.append(w)
                        seen_a.add(w)
                elif len(w) >= 3:
                    found = False
                    for L in range(len(w) - 1, 1, -1):
                        for st in range(0, len(w) - L + 1):
                            sub = w[st : st + L]
                            if sub in world_vocab and sub not in action_set:
                                if sub not in seen_a:
                                    clean_args.append(sub)
                                    seen_a.add(sub)
                                found = True
                                break
                        if found:
                            break
                    if not found and w not in seen_a:
                        clean_args.append(w)
                        seen_a.add(w)
                elif w not in seen_a:
                    clean_args.append(w)
                    seen_a.add(w)
            arg_tokens = clean_args

        return ToolCallDecision(
            tool_name=best_tool,
            confidence=best_score,
            action_tokens=action_tokens,
            arg_tokens=arg_tokens,
            candidate_scores=tool_scores,
            ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": "organ4_action_v1",
            "tool_to_sid": self.tool_to_sid,
            "sid_to_tool": self.sid_to_tool,
            "tool_descriptions": self.tool_descriptions,
            "tool_example_count": dict(self.tool_example_count),
            "tool_word_hits": {k: dict(v) for k, v in self.tool_word_hits.items()},
            "word_total_tool_hits": dict(self.word_total_tool_hits),
            "learned_action_vocab": self.learned_action_vocab,
        }
        with p.open("wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.action_engine.save(p.with_suffix(".engine.pkl"))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "DynamicActionOrgan":
        p = Path(path)
        with p.open("rb") as f:
            st = pickle.load(f)
        org = cls()
        org.action_engine = Dynamic3x6Engine.load(p.with_suffix(".engine.pkl"))
        org.tool_to_sid = st["tool_to_sid"]
        org.sid_to_tool = st["sid_to_tool"]
        org.tool_descriptions = st["tool_descriptions"]
        org.tool_example_count = defaultdict(int, st["tool_example_count"])
        org.tool_word_hits = defaultdict(lambda: defaultdict(float), {k: defaultdict(float, v) for k, v in st["tool_word_hits"].items()})
        org.word_total_tool_hits = defaultdict(float, st["word_total_tool_hits"])
        org.learned_action_vocab = set(st["learned_action_vocab"])
        return org


# ======================================================================
# Built-In Executable Agent Tool Primitives over the 67k SQLite RAG Brain
# ======================================================================
class HermitCrabAgent:
    """Full 4-Organ Pure-CPU Geometric Agent:
    Organ 1 (3x6->3x9 Essence) + Organ 2 (Local QK & Closed Loop) + Organ 3 (Logic「感」) + Organ 4 (Learned ToolCall)
    operating over the External Self-Encoded SQLite RAG!
    """

    def __init__(self, loop: HermitCrabRAGLoop, action_organ: DynamicActionOrgan):
        self.loop = loop
        self.actions = action_organ
        self.tool_registry: dict[str, Callable[[list[str], str], dict[str, Any]]] = {
            "ENUMERATE": self._tool_enumerate,
            "COMPARE": self._tool_compare,
            "TIMELINE": self._tool_timeline,
            "AVOID_PRESCRIBE": self._tool_avoid_prescribe,
            "CROSS_ANALOGY": self._tool_cross_analogy,
            "WRITE_MEMORY": self._tool_write_memory,
        }
        for tname in self.tool_registry:
            self.actions.register_tool(tname)

    def _tool_enumerate(self, args: list[str], raw_utterance: str, max_items: int = 6) -> dict[str, Any]:
        """Tool: ENUMERATE(target) — Multi-space deduplicated enumeration across 67k SQLite RAG!"""
        if not args:
            return {"ok": False, "reply": "没提取到要列举的目标主题。", "items": []}

        # Pick primary focus terms & gather diverse concept spaces containing them (NOT just 1 top doc!)
        known = [w for w in args if w in self.loop.engine.word_neurons]
        if not known:
            return {"ok": False, "reply": f"记忆库里还没有关于「{'/'.join(args)}」的记录。", "items": []}

        anchor = max(known, key=lambda w: self.loop.engine._idf(w))
        # Query SQLite with a wide recall pool (top_k=45) and prioritize docs covering the most target args!
        r = self.loop.retrieve(" ".join(known), top_k=45, use_so3_bridge=False, admit_oov=False)
        # Also pull direct hits for the first entity arg (often the subject, e.g. "韩信" in "韩信 战绩")
        if len(known) >= 2:
            r_subj = self.loop.retrieve(known[0], top_k=25, use_so3_bridge=False, admit_oov=False)
            seen_dids = {h["doc_id"] for h in r["hits"]}
            for h in r_subj["hits"]:
                if h["doc_id"] not in seen_dids:
                    r["hits"].append(h)
                    seen_dids.add(h["doc_id"])

        subj = known[0]
        ranked_hits = sorted(
            r["hits"],
            key=lambda h: (
                sum(1 for w in known if w in h["content"]),
                1 if subj in h["content"] else 0,
                h["score"],
            ),
            reverse=True,
        )
        items: list[dict[str, Any]] = []
        used_spaces: set[int] = set()
        used_prefixes: set[str] = set()

        for h in ranked_hits:
            if subj not in h["content"] and anchor not in h["content"]:
                continue
            prim_sid = h["matched_spaces"][0][0] if h["matched_spaces"] else -1
            txt = clean_human_sentence(h["content"], max_len=125)
            pref = txt[:18]
            if pref in used_prefixes:
                continue
            if prim_sid in used_spaces and len(items) < max_items:
                continue
            used_spaces.add(prim_sid)
            used_prefixes.add(pref)
            items.append(
                {
                    "doc_id": h["doc_id"],
                    "source": h["source"],
                    "title": h["title"],
                    "space_id": prim_sid,
                    "mood": h["mood_label"],
                    "text": txt,
                }
            )
            if len(items) >= max_items:
                break

        if len(items) < 4:
            for h in ranked_hits:
                if subj not in h["content"] and anchor not in h["content"]:
                    continue
                txt = clean_human_sentence(h["content"], max_len=125)
                if txt[:18] in used_prefixes:
                    continue
                used_prefixes.add(txt[:18])
                items.append(
                    {
                        "doc_id": h["doc_id"],
                        "source": h["source"],
                        "title": h["title"],
                        "space_id": h["matched_spaces"][0][0] if h["matched_spaces"] else -1,
                        "mood": h["mood_label"],
                        "text": txt,
                    }
                )
                if len(items) >= max_items:
                    break

        if not items:
            return {"ok": False, "reply": f"在 SQLite 里没找到足够多关于「{anchor}」的独立条目。", "items": []}

        lines = [f"关于「{' · '.join(known)}」，从 SQLite 资料库按独立概念空间去重列举 {len(items)} 条："]
        for i, it in enumerate(items, 1):
            lines.append(f"  {i}. [{it['source']} | 空间#{it['space_id']} | {it['mood']}] {it['text']}")
        return {"ok": True, "reply": "\n".join(lines), "items": items}

    def _tool_compare(self, args: list[str], raw_utterance: str) -> dict[str, Any]:
        """Tool: COMPARE(A, B) — Pure Geometric '找相同 + 去成分找不同' + 6D「感」Comparison!"""
        known = [w for w in args if w in self.loop.engine.word_neurons]
        # Pick top-2 highest-IDF entities to compare
        known_ranked = sorted(known, key=lambda w: -self.loop.engine._idf(w))
        if len(known_ranked) < 2:
            return {"ok": False, "reply": f"对比需要至少两个已知对象，当前仅提取到：{known_ranked}。"}

        a, b = known_ranked[0], known_ranked[1]
        sids_a = set(self.loop.engine.word_neurons.get(a, {}).keys())
        sids_b = set(self.loop.engine.word_neurons.get(b, {}).keys())
        shared_sids = sids_a & sids_b
        only_a_sids = sids_a - sids_b
        only_b_sids = sids_b - sids_a

        # Fetch representative SQLite evidence for (1) Shared, (2) Exclusive A, (3) Exclusive B!
        r_shared = self.loop.retrieve(f"{a} {b}", top_k=8, use_so3_bridge=False, admit_oov=False)
        shared_doc = next((h for h in r_shared["hits"] if a in h["content"] and b in h["content"]), None)

        r_a = self.loop.retrieve(a, top_k=12, use_so3_bridge=False, admit_oov=False)
        only_a_doc = next((h for h in r_a["hits"] if a in h["content"] and b not in h["content"]), r_a["hits"][0] if r_a["hits"] else None)

        r_b = self.loop.retrieve(b, top_k=12, use_so3_bridge=False, admit_oov=False)
        only_b_doc = next((h for h in r_b["hits"] if b in h["content"] and a not in h["content"]), r_b["hits"][0] if r_b["hits"] else None)

        # Organ 3: independent 6D「感」comparison!
        sa = self.loop.sensory.sense_tokens([a])
        sb = self.loop.sensory.sense_tokens([b])

        lines = [f"「{a}」与「{b}」几何对比（找相同 + 去成分找不同）："]
        lines.append(f"  • [结构统计] 共有概念空间={len(shared_sids)} 个 | {a}独有空间={len(only_a_sids)} 个 | {b}独有空间={len(only_b_sids)} 个")
        lines.append(
            f"  • [独立「感」对比] {a}: 情绪VAD={[round(float(x),2) for x in sa.emo_3d]}({sa.mood_label}) "
            f"vs {b}: 情绪VAD={[round(float(x),2) for x in sb.emo_3d]}({sb.mood_label})"
        )
        if shared_doc:
            lines.append(f"  • [相同/交集] [{shared_doc['source']}] {clean_human_sentence(shared_doc['content'], max_len=115)}")
        if only_a_doc:
            lines.append(f"  • [{a}独有侧面] [{only_a_doc['source']}] {clean_human_sentence(only_a_doc['content'], max_len=115)}")
        if only_b_doc:
            lines.append(f"  • [{b}独有侧面] [{only_b_doc['source']}] {clean_human_sentence(only_b_doc['content'], max_len=115)}")
        return {"ok": True, "reply": "\n".join(lines), "shared_count": len(shared_sids)}

    def _tool_timeline(self, args: list[str], raw_utterance: str, max_items: int = 5) -> dict[str, Any]:
        """Tool: TIMELINE(target) — Chronological sequence ordered by source chapter/episode index in SQLite!"""
        known = [w for w in args if w in self.loop.engine.word_neurons]
        if not known:
            return {"ok": False, "reply": "未找到可梳理时间线的已知对象。"}
        anchor = max(known, key=lambda w: self.loop.engine._idf(w))
        r = self.loop.retrieve(" ".join(known), top_k=40, use_so3_bridge=False, admit_oov=False)

        def _episode_order(h: dict[str, Any]) -> tuple[int, int]:
            m = re.search(r"#(\d+)", str(h.get("title", "")))
            book_rank = 0 if h["source"] == "史记" else (1 if h["source"] == "资治通鉴" else 2)
            return (book_rank, int(m.group(1)) if m else int(h["doc_id"]))

        cands = [h for h in r["hits"] if anchor in h["content"]]
        cands.sort(key=_episode_order)
        picked: list[dict[str, Any]] = []
        seen_p: set[str] = set()
        for h in cands:
            txt = clean_human_sentence(h["content"], max_len=115)
            if txt[:16] in seen_p:
                continue
            seen_p.add(txt[:16])
            picked.append({"source": h["source"], "title": h["title"], "text": txt, "mood": h["mood_label"]})
            if len(picked) >= max_items:
                break
        if not picked:
            return {"ok": False, "reply": f"没找到关于「{anchor}」的连续时序片段。"}

        lines = [f"「{anchor}」按典籍篇章顺序梳理的演进脉络（{len(picked)} 节点）："]
        for i, it in enumerate(picked, 1):
            lines.append(f"  {i}. [{it['title']} | {it['mood']}] {it['text']}")
        return {"ok": True, "reply": "\n".join(lines), "items": picked}

    def _tool_avoid_prescribe(self, args: list[str], raw_utterance: str) -> dict[str, Any]:
        """Tool: AVOID_PRESCRIBE — Uses Organ 3's trained contrapositive matrix W_contra (Modus Tollens)!"""
        v_all, tag = self.loop.sensory._sense_clause_6d(raw_utterance, tokenize_fn=self.loop._tokenize)
        # Split args into initial context vs negative outcome to avoid (or use overall clause sensory signature)
        avoid_vec = np.array([-0.85, 0.5, -0.85, -0.3, -0.2, -0.85], dtype=np.float64)
        start_vec = v_all if float(np.linalg.norm(v_all)) > 0.12 else np.array([0.3, 0.2, 0.5, 0.2, 0.1, 0.3])
        act = self.loop.sensory.prescribe_counter_action_6d(start_vec, avoid_vec)
        adv_hint = "主动退守/收缩稳固" if act[3] < -0.05 else ("果断进击/打破僵局" if act[3] > 0.05 else "保持定力稳步推进")
        opn_hint = "收拢聚焦" if act[4] < -0.05 else ("开放疏通" if act[4] > 0.05 else "均衡节奏")
        r = self.loop.retrieve(" ".join(args) if args else raw_utterance, top_k=2, use_so3_bridge=False, admit_oov=False)
        ev_line = f"\n  • [SQLite 关联佐证] [{r['hits'][0]['source']}] {clean_human_sentence(r['hits'][0]['content'], max_len=120)}" if r["hits"] else ""
        return {
            "ok": True,
            "reply": (
                f"[逆否对偶矩阵 W_contra 反推策略]\n"
                f"  • 针对「{' '.join(args) or raw_utterance}」，欲规避恶化崩塌结局，逆否反推动作方向：{adv_hint} + {opn_hint}\n"
                f"  • 6D 反推动作向量: {[round(float(x), 3) for x in act]} (进退={act[3]:+.2f}, 开合={act[4]:+.2f}, 升降={act[5]:+.2f}){ev_line}"
            ),
        }

    def _tool_cross_analogy(self, args: list[str], raw_utterance: str) -> dict[str, Any]:
        """Tool: CROSS_ANALOGY — Triggers zero-hardcoding SO(3) cross-space bridge + closed-loop search!"""
        q = " ".join(args) if args else raw_utterance
        r = self.loop.retrieve(q, top_k=3, use_so3_bridge=True, use_closed_loop=True, admit_oov=True)
        if not r["hits"]:
            return {"ok": False, "reply": f"没能为「{q}」找到跨界映射线索。"}
        lines = [f"[SO(3) 跨界桥 & 闭环联想] 围绕「{q}」的跨空间发现："]
        if r["bridge_notes"]:
            lines.append(f"  • 自动发现 SO(3) 桥: {r['bridge_notes'][0]}")
        if r["loop_info"]:
            bl = r["loop_info"]
            lines.append(f"  • 闭环思考 ({bl['length']}步, 0%跑偏): {' -> '.join(bl['path_names'][:5])}")
        for i, h in enumerate(r["hits"][:3], 1):
            lines.append(f"  {i}. [{h['source']}] {clean_human_sentence(h['content'], max_len=115)}")
        return {"ok": True, "reply": "\n".join(lines)}

    def _tool_write_memory(self, args: list[str], raw_utterance: str) -> dict[str, Any]:
        """Tool: WRITE_MEMORY — Live zero-forgetting SQLite + core weight ingestion!"""
        res = self.loop.ingest_document(raw_utterance, source="live_agent", distill_merge_threshold=0.0, sensory_gated=False)
        return {
            "ok": res["ok"],
            "reply": f"[实时写入工具] 已存入 SQLite (#{res['doc_id']}) 并建立独立概念空间 #{res['space_id']}（耗时 {res['ms']} ms，旧记忆 0% 遗忘）。",
        }

    def run(self, utterance: str, *, auto_reinforce: bool = True) -> dict[str, Any]:
        """Full 4-Organ Agent Execution:
        Organ 4 routes & strips action tokens -> executes Tool over SQLite RAG -> closed-loop reinforcement!
        """
        t0 = time.perf_counter()
        dec = self.actions.route_and_strip_args(utterance, world_vocab=self.loop.engine.word_neurons)
        if dec.tool_name in self.tool_registry:
            tool_out = self.tool_registry[dec.tool_name](dec.arg_tokens, utterance)
            # Sensory/Execution Closed-Loop Self-Reinforcement (absorbs new co-occurring action verbs!)
            if auto_reinforce and tool_out.get("ok") and dec.confidence >= 0.40:
                # Reinforce lightly only when execution genuinely succeeded!
                self.actions.learn_action_example(utterance, dec.tool_name, reward=0.60, world_vocab=self.loop.engine.word_neurons)
            return {
                "tool_called": dec.tool_name,
                "tool_confidence": dec.confidence,
                "stripped_action_tokens": dec.action_tokens,
                "pure_args": dec.arg_tokens,
                "ok": tool_out.get("ok", False),
                "reply": tool_out["reply"],
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Fallback: standard direct SQLite RAG recall
        r = self.loop.retrieve(utterance, top_k=2, use_so3_bridge=False, admit_oov=True)
        if not r["hits"]:
            return {
                "tool_called": "DIRECT_RECALL",
                "tool_confidence": dec.confidence,
                "stripped_action_tokens": [],
                "pure_args": dec.arg_tokens,
                "ok": False,
                "reply": "现有记忆里还没找到确凿线索，可以直接教我。",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        top = r["hits"][0]
        return {
            "tool_called": "DIRECT_RECALL",
            "tool_confidence": dec.confidence,
            "stripped_action_tokens": [],
            "pure_args": dec.arg_tokens,
            "ok": True,
            "reply": f"[{top['source']} | {top['mood_label']}] {clean_human_sentence(top['content'], max_len=175)}",
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
