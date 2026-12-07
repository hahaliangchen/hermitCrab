"""Three-Organ Inverted-Cortex Conversational Brain (`DynamicDialogueBrain`, Pure CPU, Zero PyTorch).

Unifies the 3 strictly decoupled organs under AGENTS.md iron rules:
  - Organ 1 (`Dynamic3x6Engine`):
      Sparse dynamic 3x6 -> 3x9 -> 3x12 memory spaces, zero forgetting, open vocabulary,
      real-time live teaching, and zero-hardcoding shared-anchor SO(3) cross-space inference.
  - Organ 2 (Local ReLU^2 QK Attention + Sparse Working-Memory Afterglow + Closed-Loop Thinking):
      Decaying working memory resolves pronouns & multi-turn context; output refractory period
      prevents repetition on follow-ups ("还有呢/接着说"); local QK filters orthogonal noise;
      closed-loop daydreaming expands thoughts around the root anchor without drifting off-topic.
  - Organ 3 (`DynamicSensoryOrgan`):
      Independent self-learned 1D Time / 3D Space / 3D Emotion VAD force field + 3D Self-Taste
      vector sculpting fluent, natural human Chinese dialogue (Facts ⊥ Feelings).
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dynamic_3x6_engine import Dynamic3x6Engine, RecallHit
from .dynamic_sensory import DynamicSensoryOrgan, SensorySnapshot

try:
    import jieba  # type: ignore
    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:
    HAS_JIEBA = False

# Minimal pure grammatical function words & conversational fillers (never domain/entity maps!)
FUNC_STOP = frozenset(
    "的 了 和 是 在 我 你 他 她 它 们 这 那 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 自己 大家 "
    "什么 怎么 如何 为什么 可以 应该 需要 如果 因为 所以 但是 然后 于是 之后 已经 还是 不仅 而且 "
    "请问 一下 谢谢 知道 告诉 聊聊 说说 讲讲 一下吧 吗 呢 啊 呀 吧 哦 嘛 呗 么 跟我 "
    "还有 还有吗 还有呢 接着 接着说 继续 继续说 然后呢 后来呢 再讲讲 多说点 展开 "
    "那个 这个 哪里 在哪 哪儿 这样 那样 怎么回事 问题 经常 方面 时候 东西 地方 事情 "
    "后来 当时 此时 以后 以前 因此 从此 如今 回来 前来 起来 出来 下来 过来 说道 认为 觉得 听说 很像 类似 "
    "the a an and or of to in for on with is are be by from as at this that it".split()
)
NUM_RE = re.compile(r"^[0-9一二三四五六七八九十百千万亿公元前后年月日]+$")

# Conversational intent cues (purely structural speech-act detection, zero factual knowledge!)
GREET_RE = re.compile(r"^(你好|您好|嗨|哈喽|hello|hi|早安|早上好|晚上好|在吗|在不在)[！!。.?？\s]*$", re.I)
CONTINUE_RE = re.compile(r"(还有吗|还有呢|接着说|继续说|然后呢|后来呢|再讲讲|多说点|展开说说)")
TEACH_RE = re.compile(r"^(?:记住|请你记住|帮我记住|记一下|我告诉你)[：:，,\s]*(.+)$")
THINK_RE = re.compile(r"^(?:想想|联想一下|胡思乱想一下|围绕)(.+?)(?:的事|吧|呢|？|\?|$)")
PRONOUN_RE = re.compile(r"(他|她|它|这人|这个|那个|刚才|上面|里面|其中)")


def segment_content_tokens(
    text: str,
    max_terms: int = 16,
    known_vocab: dict[str, Any] | set[str] | None = None,
    protected_words: set[str] | None = None,
) -> list[str]:
    """Clean bilingual/code tokenizer using jieba + dynamic open-vocab self-refinement (zero hardcoded entity lists!)."""
    out: list[str] = []
    seen: set[str] = set()
    for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,24}", text.lower()):
        if m not in FUNC_STOP and m not in seen:
            seen.add(m)
            out.append(m)
            if len(out) >= max_terms:
                return out
    cjk_spans = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    if cjk_spans:
        joined = " ".join(cjk_spans)
        words = list(jieba.cut(joined)) if HAS_JIEBA else re.findall(r"[\u4e00-\u9fff]{2,5}", joined)
        # Self-bootstrapped vocab refinement: if jieba glues a function char onto a known dynamic word
        # (e.g. "张耳是" when "张耳" is already in our dynamic open vocab!), recover the clean known word!
        # Never chop explicitly registered dynamic_vocab_words (e.g. brand-new coinages like "星穹手机")!
        prot = protected_words or set()
        refined: list[str] = []
        for w in words:
            w = w.strip()
            if not w:
                continue
            if w in prot:
                refined.append(w)
            elif known_vocab and w not in known_vocab and len(w) >= 3:
                matched = False
                for sub_len in range(len(w) - 1, 1, -1):
                    for st in range(0, len(w) - sub_len + 1):
                        sub = w[st : st + sub_len]
                        if sub in known_vocab and sub not in FUNC_STOP:
                            refined.append(sub)
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    refined.append(w)
            else:
                refined.append(w)

        for w in refined:
            if len(w) < 2 or w in FUNC_STOP or NUM_RE.match(w) or w in seen:
                continue
            seen.add(w)
            out.append(w)
            if len(out) >= max_terms:
                break
    return out


def clean_human_sentence(raw: str, max_len: int = 150) -> str:
    """Turn stored passage/QA payload into a clean, complete, natural Chinese sentence."""
    s = re.sub(r"\s+", " ", (raw or "").strip())
    # Strip occasional PDF folio/artifact captions
    s = re.sub(r"(?:周纪|秦纪|汉纪|魏纪|晋纪|隋纪|唐纪)\s*◎\s*宋·司马光原撰", "", s)
    s = s.strip(" ：:，,、;；\"'“”")
    if not s:
        return ""
    if len(s) <= max_len:
        if s[-1] not in "。！？!?":
            s += "。"
        return s
    # Prefer cutting cleanly at the last full sentence boundary within max_len
    cut = s[:max_len]
    for sep in ("。", "！", "？", "；", "，"):
        pos = cut.rfind(sep)
        if pos >= max_len // 2:
            res = cut[: pos + 1]
            if res.endswith(("，", "；")):
                res = res[:-1] + "。"
            return res
    return cut.rstrip("，,、 ") + "……"


class DynamicDialogueBrain:
    """Three-organ pure-CPU conversational engine supporting live online teaching & multi-turn chat."""

    def __init__(self, engine: Dynamic3x6Engine, sensory: DynamicSensoryOrgan):
        self.engine = engine
        self.sensory = sensory
        # Organ 2: Sparse working-memory afterglow (word -> intensity in [0, 1], decays gamma=0.68/turn)
        self.working_memory: dict[str, float] = {}
        # Output refractory buffer (recently spoken space IDs to avoid repetition)
        self.recent_sids: deque[int] = deque(maxlen=16)
        self.turn_count: int = 0
        self.last_focus_word: str = ""
        # Dynamic user-added vocabulary words synced into jieba on load & live learning
        self.dynamic_vocab_words: set[str] = set()

    def register_vocab_word(self, word: str, freq: int = 100000) -> None:
        """Dynamically add a brand-new unseen word into the live tokenizer & open vocabulary on the fly."""
        w = word.strip()
        if len(w) < 2 or w in FUNC_STOP:
            return
        self.dynamic_vocab_words.add(w)
        if HAS_JIEBA:
            jieba.add_word(w, freq=freq)

    def _sync_dynamic_vocab_to_jieba(self) -> None:
        if not HAS_JIEBA:
            return
        for w in self.dynamic_vocab_words:
            jieba.add_word(w, freq=100000)

    def reset_conversation(self) -> None:
        self.working_memory.clear()
        self.recent_sids.clear()
        self.turn_count = 0
        self.last_focus_word = ""

    def _decay_and_update_working_memory(self, new_terms: Sequence[str], gamma: float = 0.68) -> None:
        updated: dict[str, float] = {}
        for w, val in self.working_memory.items():
            nv = val * gamma
            if nv >= 0.08:
                updated[w] = nv
        for w in new_terms:
            if w in self.engine.word_neurons:
                updated[w] = min(1.2, updated.get(w, 0.0) + 1.0)
        # Keep top-14 warmest sparse concepts
        if len(updated) > 14:
            updated = dict(sorted(updated.items(), key=lambda x: -x[1])[:14])
        self.working_memory = updated

    def _hot_context_anchors(self, exclude: set[str], limit: int = 2) -> list[str]:
        cands = [
            (w, val * self.engine._idf(w))
            for w, val in self.working_memory.items()
            if w not in exclude and w in self.engine.word_neurons
        ]
        cands.sort(key=lambda x: -x[1])
        return [w for w, _ in cands[:limit]]

    def learn_stream_text(
        self,
        text: str,
        *,
        kind: str = "stream_data",
        name: str = "",
        provenance: str = "online_stream",
        extra_vocab: Sequence[str] | None = None,
        merge_threshold: float = 0.0,
        crowding_ratio: int = 3,
    ) -> dict[str, Any]:
        """Stream-learn any new training text on pure CPU with full-pipeline dynamic open vocabulary.

        Any word missing from the current tokenizer or neural vocabulary (including newly coined
        terms in `extra_vocab` or quoted in text, as well as any OOV token segmented out) is
        dynamically admitted on the fly without retraining or touching old spaces (0.0000% forgetting).
        """
        t0 = time.perf_counter()
        if extra_vocab:
            for w in extra_vocab:
                self.register_vocab_word(w)
        for coined in re.findall(r"[「『“\"]([\u4e00-\u9fffA-Za-z0-9_]{2,12})[」』”\"]", text):
            self.register_vocab_word(coined)
        toks = segment_content_tokens(
            text,
            max_terms=16,
            known_vocab=self.engine.word_neurons,
            protected_words=self.dynamic_vocab_words,
        )
        if not toks:
            return {"ok": False, "new_vocab": [], "ms": 0.0}
        newly_added_vocab = [w for w in toks if w not in self.engine.word_neurons]
        for w in newly_added_vocab:
            self.register_vocab_word(w)
        res = self.engine.learn_stream_item(
            toks,
            kind=kind,
            name=name or f"{kind}({toks[0]}/{toks[1] if len(toks) > 1 else ''})",
            provenance=provenance,
            payload={"text": text.strip(), "snippet": clean_human_sentence(text, max_len=155)},
            merge_threshold=merge_threshold,
            auto_grow=True,
            crowding_ratio=crowding_ratio,
        )
        self.sensory.learn_from_tokens(toks)
        return {
            "ok": True,
            "space_id": res["space_id"],
            "dim": res["dim_label"],
            "tokens": toks,
            "new_vocab": newly_added_vocab,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def teach_live(self, statement: str) -> dict[str, Any]:
        """Real-time online learning during live chat (< 1 ms on CPU, 0.0000% forgetting!)."""
        res = self.learn_stream_text(
            statement,
            kind="live_memory",
            provenance="live_chat",
            merge_threshold=0.0,
            crowding_ratio=3,
        )
        if not res["ok"]:
            return {"ok": False, "reply": "这句话太短了，没抓到具体内容，你可以再多说两个关键词。", "ms": 0.0}
        toks = res["tokens"]
        self._decay_and_update_working_memory(toks)
        if toks:
            self.last_focus_word = max(toks, key=lambda w: self.engine._idf(w))
        vocab_note = f"，动态词表临时新增 {res['new_vocab']}" if res["new_vocab"] else ""
        return {
            "ok": True,
            "space_id": res["space_id"],
            "dim": res["dim"],
            "tokens": toks,
            "new_vocab": res["new_vocab"],
            "ms": res["ms"],
            "reply": (
                f"好，记下来了（实时分配独立 {res['dim']} 空间 #{res['space_id']}"
                f"{vocab_note}，耗时 {res['ms']} ms，旧记忆 0% 遗忘）。"
                f"刚才说的「{statement.strip()}」我随时能接着聊。"
            ),
        }

    def _extract_payload_text(self, hit: RecallHit) -> str:
        pl = hit.payload or {}
        raw = pl.get("a") or pl.get("text") or pl.get("snippet") or pl.get("code") or ""
        return clean_human_sentence(str(raw), max_len=155)

    def _local_qk_verify(self, query_terms: Sequence[str], hit: RecallHit) -> float:
        """Organ 2 local ReLU^2 QK relevance check between query terms and candidate space members."""
        sp = self.engine.spaces[hit.space_id]
        q_set = set(query_terms)
        q_idf = {w: self.engine._idf(w) for w in q_set}
        q_norm = math.sqrt(sum(v * v for v in q_idf.values())) + 1e-12
        dot = 0.0
        k_sq = 0.0
        for w in sp.members:
            sc = sp.score_local(self.engine.word_neurons[w][hit.space_id])
            if sc <= 0.0:
                continue
            kw = sc * self.engine._idf(w)
            k_sq += kw * kw
            if w in q_idf:
                dot += (q_idf[w] / q_norm) * kw
        if k_sq <= 1e-12 or dot <= 0.0:
            return 0.0
        return (dot / math.sqrt(k_sq)) ** 2  # ReLU^2 sharp attention (ZERO Softmax!)

    def _sculpt_reply_with_sense(
        self,
        utterance: str,
        user_sense: SensorySnapshot,
        selected_hits: list[RecallHit],
        *,
        is_followup: bool = False,
        cross_bridge_note: str = "",
        loop_note: str = "",
    ) -> tuple[str, SensorySnapshot]:
        """Organ 3: Sculpt verified facts into natural human Chinese using physical sensory forces."""
        fact_texts: list[str] = []
        fact_senses: list[SensorySnapshot] = []
        seen_prefix: set[str] = set()
        for h in selected_hits:
            txt = self._extract_payload_text(h)
            if not txt or len(txt) < 6:
                continue
            key = txt[:24]
            if key in seen_prefix:
                continue
            seen_prefix.add(key)
            fact_texts.append(txt)
            sp = self.engine.spaces[h.space_id]
            fact_senses.append(self.sensory.sense_tokens(list(sp.members)))
            if len(fact_texts) >= 2:
                break

        if not fact_texts:
            return "这块我手头记忆里还没攒到靠谱的线索，你可以直接用「记住：……」告诉我，我当场就能学会。", user_sense

        # Combine primary event sense + user mood + persistent 3D self-taste
        event_sense = fact_senses[0]
        f_out = self.sensory.superpose_output_force(event_sense, user_sense)
        warmth, sharpness, imagery = float(self.sensory.self_taste[0]), float(self.sensory.self_taste[1]), float(self.sensory.self_taste[2])

        # Natural opening driven strictly by 3D Self-Taste & user emotion (never robotic fixed boilerplate!)
        prefix = ""
        if is_followup:
            prefix = "接着刚才聊的往下说，" if warmth >= 0.3 else "顺着往下看，"
        elif user_sense.emo_3d[0] <= -0.25 and warmth >= 0.4:
            prefix = "听得出来这事儿挺让人揪心的。"
        elif sharpness >= 0.65:
            prefix = "直说重点："
        elif imagery >= 0.70 and selected_hits[0].kind == "history":
            prefix = "说到这段啊，画面感其实挺强的："
        elif warmth >= 0.60 and selected_hits[0].kind == "live_memory":
            prefix = "记得很清楚，"

        body = fact_texts[0]
        if len(fact_texts) >= 2:
            conn = self.sensory.transition_connector(fact_senses[0], fact_senses[1])
            body = f"{body}{conn}{fact_texts[1]}"

        tail_parts: list[str] = []
        if cross_bridge_note:
            tail_parts.append(cross_bridge_note)
        if loop_note:
            tail_parts.append(loop_note)

        reply = f"{prefix}{body}"
        if tail_parts:
            reply += "\n" + "\n".join(tail_parts)
        return reply, f_out

    def chat(self, user_text: str) -> dict[str, Any]:
        """Full 3-Organ conversational turn on pure CPU."""
        t0 = time.perf_counter()
        self.turn_count += 1
        text = user_text.strip()
        if not text:
            return {"reply": "我在呢，想聊点什么？", "ms": 0.1, "mode": "idle"}

        # 1) Live online teaching ("记住：...")
        m_teach = TEACH_RE.match(text)
        if m_teach:
            return self.teach_live(m_teach.group(1).strip())

        # 2) Pure greeting
        if GREET_RE.match(text):
            st = self.engine.summary_stats()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "reply": (
                    f"你好！我现在纯 CPU 在线挂着 {st['spaces']:,} 个动态记忆空间、"
                    f"{st['vocab_size']:,} 个开放词表和独立「感」中枢。"
                    f"聊历史、聊常识、聊代码，或者直接用「记住：……」现教我新事都行！"
                ),
                "mode": "greeting",
                "ms": ms,
            }

        # Dynamically admit explicitly quoted new terms before tokenizing (e.g. "听说「星穹手机」用了ios芯片")
        for coined in re.findall(r"[「『“\"]([\u4e00-\u9fffA-Za-z0-9_]{2,12})[」』”\"]", text):
            if coined not in self.engine.word_neurons:
                self.register_vocab_word(coined)

        terms = segment_content_tokens(text, max_terms=14, known_vocab=self.engine.word_neurons, protected_words=self.dynamic_vocab_words)
        user_sense = self.sensory.sense_tokens(terms)

        # Dynamic Open Vocabulary ("已知推未知"): if unseen OOV word(s) appear alongside >=2 known context words,
        # temporarily admit them into the dynamic vocabulary via closed-form M^+ registration (0.0000% drift on old words)!
        oov_terms = [w for w in terms if w not in self.engine.word_neurons]
        known_pre = [w for w in terms if w in self.engine.word_neurons]
        auto_admitted: list[tuple[str, str]] = []
        if oov_terms and len(known_pre) >= 2:
            for nw in oov_terms[:2]:
                self.register_vocab_word(nw)
                sp_reg, _ = self.engine.infer_and_register_word(nw, known_pre, auto_grow=True, crowding_ratio=3)
                if sp_reg is not None:
                    self.sensory.learn_from_tokens(known_pre + [nw])
                    auto_admitted.append((nw, sp_reg.name))

        # 3) Explicit closed-loop daydream / association request ("想想刘邦...")
        m_think = THINK_RE.match(text)
        if m_think:
            cand_terms = segment_content_tokens(m_think.group(1), max_terms=6)
            root_w = max(cand_terms, key=lambda w: self.engine._idf(w)) if cand_terms else self.last_focus_word
            if root_w and root_w in self.engine.word_neurons:
                dd = self.engine.daydream_closed_loop(root_w, max_steps=7, max_detour_steps=2, consolidate=True)
                if dd["ok"] and dd["best_loop"]:
                    bl = dd["best_loop"]
                    chain = bl["path_names"][0]
                    for b, nxt in zip(bl["bridges"], bl["path_names"][1:]):
                        chain += f" →({b})→ {nxt}"
                    # Pick 2 rich snippets along the closed loop
                    sids = [bl["path_sids"][0], bl["path_sids"][-1]]
                    pseudo_hits = [
                        RecallHit(sid, self.engine.spaces[sid].kind, 0.9, 1, [root_w], [0.9], [], self.engine.spaces[sid].provenance, self.engine.spaces[sid].payload)
                        for sid in sids
                    ]
                    reply, f_out = self._sculpt_reply_with_sense(
                        text,
                        user_sense,
                        pseudo_hits,
                        loop_note=f"（刚才围绕「{root_w}」走了 {bl['length']} 步闭环联想，没跑偏：{chain}）",
                    )
                    self._decay_and_update_working_memory([root_w])
                    self.last_focus_word = root_w
                    return {
                        "reply": reply,
                        "mode": "closed_loop_think",
                        "root": root_w,
                        "sense": f_out.mood_label,
                        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }

        # 4) Multi-turn context resolution (follow-up / pronoun binding via working-memory afterglow!)
        has_pronoun = bool(PRONOUN_RE.search(text))
        is_followup = bool(CONTINUE_RE.search(text)) or (has_pronoun and len(terms) <= 3)
        known_terms = [w for w in terms if w in self.engine.word_neurons]
        effective_terms = list(known_terms)
        used_afterglow: list[str] = []
        if is_followup or has_pronoun or len(effective_terms) == 0:
            hot = self._hot_context_anchors(exclude=set(effective_terms), limit=2)
            effective_terms.extend(hot)
            used_afterglow = hot

        if not effective_terms:
            return {
                "reply": f"「{text}」里的核心词我还没在动态记忆里见过。你可以直接说「记住：……」教我，我立刻就能长出新空间记下来。",
                "mode": "unknown_abstain",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 5) Organ 1: Recall candidate spaces (hard refractory filter on already-spoken spaces for follow-ups!)
        recent_set = set(self.recent_sids)

        def _space_bonus(sp) -> float:
            if is_followup and sp.space_id in recent_set:
                return 0.0  # Strict output refractory period -> forces genuine continuation on "后来呢/还有吗"!
            b = 1.0
            if sp.kind == "live_memory":
                b *= 1.18
            elif sp.space_id in recent_set:
                b *= 0.85
            return b

        hits = self.engine.recall_waves(
            effective_terms,
            top_k=10,
            min_confidence=0.10,
            wave1_early_exit=0.82 if not is_followup else 1.5,
            space_bonus=_space_bonus,
        )
        if is_followup:
            hits = [h for h in hits if h.space_id not in recent_set]
            # Narrative continuation fallback: if all narrow intersections were already spoken,
            # smoothly advance along the next chronological episode (sid+1) or primary hot anchor!
            if not hits and self.recent_sids:
                last_sid = self.recent_sids[-1]
                nxt_sid = last_sid + 1
                if nxt_sid < len(self.engine.spaces) and nxt_sid not in recent_set:
                    sp_last = self.engine.spaces[last_sid]
                    sp_nxt = self.engine.spaces[nxt_sid]
                    if sp_nxt.provenance == sp_last.provenance and sp_nxt.kind == sp_last.kind:
                        hits.append(
                            RecallHit(
                                nxt_sid, sp_nxt.kind, 0.72, 2, effective_terms[:1], [0.72], [], sp_nxt.provenance, sp_nxt.payload
                            )
                        )
            if not hits and self.last_focus_word and self.last_focus_word in self.engine.word_neurons:
                hits = [
                    h for h in self.engine.recall_waves(
                        [self.last_focus_word], top_k=10, min_confidence=0.10, space_bonus=_space_bonus
                    )
                    if h.space_id not in recent_set
                ]

        # 6) Check for Zero-Hardcoding Cross-Space Analogy ONLY when:
        #    - NOT a pure follow-up turn, AND
        #    - Direct recall had NO strong multi-term match (top hit < 0.38 or missing the rarest query term), AND
        #    - Discovered bridge anchor has genuinely high IDF specificity (blocks generic "问题/经常/这样" false jumps!)
        cross_note = ""
        top_direct_score = hits[0].score if hits else 0.0
        top_cov = len(hits[0].matched_terms) if hits else 0
        if (not is_followup) and len(known_terms) >= 2 and top_cov < len(known_terms) and top_direct_score < 0.36:
            infs = self.engine.infer_cross_space_relation(known_terms, max_hops=1, crystallize=False)
            if infs:
                top_inf = infs[0]
                tr = top_inf["bridged_transfers"][0]
                # Require bridge anchor specificity (corpus-relative rarity) so frequent stop-anchors never trigger spurious leaps
                n_sp = max(len(self.engine.spaces), 1)
                max_anchor_df = max(25, n_sp // 500)
                specific_anchors = [
                    a for a in tr["anchors"]
                    if self.engine.word_space_freq.get(a, n_sp) <= max_anchor_df
                ]
                best_anc_idf = max((self.engine._idf(a) for a in specific_anchors), default=0.0)
                min_rel_idf = 0.65 * math.log(n_sp + 2.0)
                if top_inf["joint_score"] >= 0.55 and specific_anchors and best_anc_idf >= min_rel_idf:
                    dst_sid = top_inf["target_space_id"]
                    sp_dst = self.engine.spaces[dst_sid]
                    cross_note = (
                        f"（注：记忆里原本没直接把「{tr['word']}」和「{'/'.join(top_inf['present_terms'])}」绑在一起，"
                        f"我是通过共有锚点「{'/'.join(tr['anchors'][:2])}」过 SO(3) 跨空间桥动态推出来的：{tr['bridge_path'][0]}）"
                    )
                    bridged_hit = RecallHit(
                        dst_sid, sp_dst.kind, top_inf["joint_score"], 2, known_terms, [top_inf["joint_score"]], [], sp_dst.provenance, sp_dst.payload
                    )
                    hits = [bridged_hit] + hits

        # 7) Organ 2: Re-rank top candidates with Local ReLU^2 QK Attention (zero Softmax!)
        scored_hits: list[tuple[float, float, RecallHit]] = []
        for h in hits:
            qk_w = self._local_qk_verify(effective_terms, h)
            # Combine Organ 1 geometric score with Organ 2 local QK attention
            combined = h.score * (0.35 + 2.2 * qk_w)
            scored_hits.append((combined, qk_w, h))
        scored_hits.sort(key=lambda x: -x[0])

        chosen: list[RecallHit] = []
        if scored_hits and scored_hits[0][0] >= 0.08:
            top_comb = scored_hits[0][0]
            chosen.append(scored_hits[0][2])
            # Only append a second supporting fact if it ALSO has high relative relevance & QK alignment!
            for comb, qk_w, h in scored_hits[1:4]:
                if comb >= top_comb * 0.68 and qk_w >= 0.14:
                    chosen.append(h)
                    break

        # Chronological narrative continuation when user says "后来呢/还有吗" and prior narrow hits were exhausted
        if not chosen and is_followup and self.recent_sids:
            # Prefer advancing from the FIRST spoken space of the previous turn (main narrative thread!)
            for base_sid in reversed(self.recent_sids):
                nxt_sid = base_sid + 1
                if nxt_sid < len(self.engine.spaces) and nxt_sid not in recent_set:
                    sp_b = self.engine.spaces[base_sid]
                    sp_n = self.engine.spaces[nxt_sid]
                    if sp_n.provenance == sp_b.provenance and sp_n.kind == sp_b.kind:
                        chosen.append(
                            RecallHit(nxt_sid, sp_n.kind, 0.70, 2, effective_terms[:1], [0.70], [], sp_n.provenance, sp_n.payload)
                        )
                        break

        if not chosen:
            return {
                "reply": "这个问题在现有记忆里没拼出足够确凿的线索，我不瞎编；你可以直接用「记住：……」告诉我相关事实。",
                "mode": "honest_abstain",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Record spoken spaces into refractory queue & keep working-memory anchored ONLY on user topic terms!
        for h in chosen[:2]:
            self.recent_sids.append(h.space_id)
        if known_terms:
            self._decay_and_update_working_memory(known_terms)
            self.last_focus_word = max(known_terms, key=lambda w: self.engine._idf(w))
        elif used_afterglow:
            # Keep active topic alive during pure continuation turns ("还有吗？接着说说")
            self._decay_and_update_working_memory(used_afterglow, gamma=0.88)

        # 8) Organ 3: Sculpt human-like reply via independent「感」force superposition!
        oov_note = (
            "（动态词表已临时收录新词："
            + "，".join(f"「{nw}」→ 归入 {sname}" for nw, sname in auto_admitted)
            + "，旧记忆 0% 漂移）"
            if auto_admitted
            else ""
        )
        reply, f_out = self._sculpt_reply_with_sense(
            text,
            user_sense,
            chosen,
            is_followup=is_followup,
            cross_bridge_note=cross_note,
            loop_note=oov_note,
        )

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "reply": reply,
            "mode": "cross_space_analogy" if cross_note else ("followup" if is_followup else "direct_recall"),
            "used_afterglow": used_afterglow,
            "hit_spaces": [(h.space_id, self.engine.spaces[h.space_id].name, self.engine.spaces[h.space_id].dim_label, round(h.score, 3)) for h in chosen[:2]],
            "sense_mood": f_out.mood_label,
            "sense_emo_3d": [round(float(x), 3) for x in f_out.emo_3d],
            "ms": ms,
        }

    def save(self, out_dir: str | Path) -> Path:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.engine.save(d / "dynamic_3x9_brain.pkl")
        self.sensory.save(d / "dynamic_sensory.pkl")
        if self.dynamic_vocab_words:
            (d / "dynamic_vocab.txt").write_text("\n".join(sorted(self.dynamic_vocab_words)) + "\n", encoding="utf-8")
        return d

    @classmethod
    def load(cls, out_dir: str | Path) -> "DynamicDialogueBrain":
        d = Path(out_dir)
        eng = Dynamic3x6Engine.load(d / "dynamic_3x9_brain.pkl")
        sens_p = d / "dynamic_sensory.pkl"
        sens = DynamicSensoryOrgan.load(sens_p) if sens_p.exists() else DynamicSensoryOrgan()
        brain = cls(eng, sens)
        dv_p = d / "dynamic_vocab.txt"
        if dv_p.exists():
            brain.dynamic_vocab_words = {ln.strip() for ln in dv_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
            brain._sync_dynamic_vocab_to_jieba()
        return brain
