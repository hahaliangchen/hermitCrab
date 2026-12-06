"""Self-Chunked 3-Band Vectorized RAG & Human Commonsense Reasoning Layer (Pure CPU).

Core Philosophy ("权重只记关系，真实数据交给模型自控分块向量化 RAG 层"):
  1. Model-Autonomous Semantic Chunking (`chunk_text`):
     Splits raw documents/articles/dialogues along natural semantic boundary drops
     (cosine cohesion drop between adjacent sentences) instead of blind fixed-length slicing.
  2. Sparse 3-Multiple Vectorization & B-Tree Indexing (`ingest_documents`, `ingest_commonsense_edges`):
     Maps each chunk into indexed sparse concept tokens + a compact 3D vector signature
     stored persistently in SQLite (`rag_chunks`, `rag_token_index`, `commonsense_edges`).
  3. Autonomous Lookup -> Local Self-Attention Filter -> Reasoning & Re-Expression (`query_and_reason`):
     - Stage 1 (FFN-First): Sub-millisecond inverted lookup retrieves K <= 16 candidate chunks
       plus matching 1-hop / 2-hop everyday commonsense relation chains.
     - Stage 2 (Local Attention-Second): IDF-weighted Query × Chunk & Chunk × Chunk Cohesion
       Self-Attention scores each chunk and prunes noisy/off-topic blocks.
     - Stage 3 (Reason & Re-Express): Extracts exact intent-aligned evidence clauses, fuses
       causal/functional commonsense chains, and re-expresses cleanly in natural Chinese!
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from typing import Any

import jieba  # type: ignore
import numpy as np

from .multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard

jieba.setLogLevel(20)

RAG_STOP = frozenset(
    "的 了 是 在 和 与 跟 就 都 而 及 着 之 乎 者 也 吗 呢 啊 吧 呀 哦 嗯 把 被 让 给 对 向 从 到 "
    "一个 一种 一些 这个 那个 这样 那样 什么 怎么 怎样 如何 为什么 为啥 时候 地方 可以 可能 因为 所以 "
    "但是 不过 如果 应该 需要 非常 比较 一下 大家 人们 我们 你们 他们 自己 请问 告诉 知道 觉得".split()
)

# Chinese ConceptNet standard relation mapping (keeps core relation space crisp & human-readable!)
CONCEPTNET_REL_CN: dict[str, str] = {
    "UsedFor": "用于",
    "CapableOf": "能够",
    "Causes": "导致",
    "HasProperty": "具有属性",
    "AtLocation": "常见于",
    "PartOf": "属于部分",
    "IsA": "是一种",
    "HasA": "拥有",
    "HasPrerequisite": "前提是",
    "MotivatedByGoal": "目的是",
    "Desires": "想要",
    "CausesDesire": "促使",
    "HasSubevent": "包含步骤",
    "MadeOf": "由…制成",
    "Antonym": "反义是",
    "ReceivesAction": "可以被",
    "LocatedNear": "常靠近",
}


class SelfChunked3BandRAG:
    """Model-autonomous semantic chunker, 3-band sparse vectorizer, local-attention filter & re-expresser."""

    def __init__(self, conn: sqlite3.Connection, pos_guard: FastPOSNounGuard):
        self.conn = conn
        self.pos_guard = pos_guard
        self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        cur = self.conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS rag_chunks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "source TEXT NOT NULL, "
            "domain TEXT NOT NULL, "
            "title TEXT NOT NULL, "
            "text TEXT NOT NULL, "
            "tokens TEXT NOT NULL, "
            "vec3 BLOB)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS rag_token_index ("
            "token TEXT NOT NULL, "
            "chunk_id INTEGER NOT NULL, "
            "weight REAL NOT NULL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS commonsense_edges ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "subj TEXT NOT NULL, "
            "rel TEXT NOT NULL, "
            "obj TEXT NOT NULL, "
            "weight REAL NOT NULL, "
            "source TEXT NOT NULL)"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rti_token ON rag_token_index(token)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rti_chunk ON rag_token_index(chunk_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cse_subj ON commonsense_edges(subj)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cse_obj ON commonsense_edges(obj)")
        self.conn.commit()
        self._schema_ready = True

    def tokenize(self, text: str) -> list[str]:
        out: list[str] = []
        for w in jieba.cut(text):
            w = w.strip()
            if len(w) < 2 or w in RAG_STOP:
                continue
            if not re.match(r"^[\u4e00-\u9fffA-Za-z0-9]+$", w):
                continue
            c = CANONICAL_ALIASES.get(w, w)
            if c not in RAG_STOP:
                out.append(c)
        return out

    def _chunk_vec3(self, tokens: list[str]) -> np.ndarray:
        """Deterministic compact 3D directional signature of a semantic chunk (native 3-dim block)."""
        v = np.zeros(3, dtype=np.float32)
        for tok in tokens[:24]:
            h = 2166136261
            for ch in tok:
                h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
            v[0] += ((h & 0x3FF) / 511.5) - 1.0
            v[1] += (((h >> 10) & 0x3FF) / 511.5) - 1.0
            v[2] += (((h >> 20) & 0x3FF) / 511.5) - 1.0
        n = float(np.linalg.norm(v))
        return v / (n + 1e-8)

    # ------------------------------------------------------------------
    # 1. Model-Autonomous Semantic Chunking (Cohesion-Boundary Splitting)
    # ------------------------------------------------------------------
    def semantic_chunk_text(self, text: str, max_chars: int = 220, min_chars: int = 28) -> list[str]:
        """Autonomously split text at semantic topic-shift boundaries (NOT dumb fixed-width cuts!)."""
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if len(clean) <= max_chars:
            return [clean] if len(clean) >= 10 else []

        sents = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*", clean) if s.strip()]
        if len(sents) <= 1:
            return [clean[:max_chars]]

        sent_toks = [set(self.tokenize(s)) for s in sents]
        chunks: list[str] = []
        buf: list[str] = [sents[0]]
        buf_len = len(sents[0])

        for i in range(1, len(sents)):
            prev_t = sent_toks[i - 1]
            curr_t = sent_toks[i]
            # Semantic cohesion between consecutive sentences
            if prev_t and curr_t:
                cohesion = len(prev_t & curr_t) / (math.sqrt(len(prev_t) * len(curr_t)) + 1e-8)
            else:
                cohesion = 0.0
            # Cut if topic shifts sharply AND current chunk has enough body, OR if max_chars exceeded
            if (buf_len >= min_chars and cohesion < 0.08 and buf_len + len(sents[i]) > 110) or (buf_len + len(sents[i]) > max_chars):
                chunks.append("".join(buf))
                buf = [sents[i]]
                buf_len = len(sents[i])
            else:
                buf.append(sents[i])
                buf_len += len(sents[i])
        if buf:
            chunks.append("".join(buf))
        return [c for c in chunks if len(c) >= 12]

    def ingest_documents(
        self,
        docs: list[tuple[str, str, str, str]],  # (source, domain, title, raw_text)
        clear_source: str | None = None,
    ) -> dict[str, Any]:
        """Autonomously chunk, vectorize, and index a batch of real documents into SQLite RAG."""
        t0 = time.perf_counter()
        self.ensure_schema()
        cur = self.conn.cursor()

        if clear_source:
            old_ids = [r[0] for r in cur.execute("SELECT id FROM rag_chunks WHERE source = ?", (clear_source,)).fetchall()]
            if old_ids:
                for i in range(0, len(old_ids), 500):
                    batch = old_ids[i : i + 500]
                    ph = ",".join("?" for _ in batch)
                    cur.execute(f"DELETE FROM rag_token_index WHERE chunk_id IN ({ph})", batch)
                cur.execute("DELETE FROM rag_chunks WHERE source = ?", (clear_source,))

        n_chunks = 0
        n_postings = 0
        idx_batch: list[tuple[str, int, float]] = []

        for source, domain, title, raw_text in docs:
            pieces = self.semantic_chunk_text(raw_text)
            for piece in pieces:
                toks = self.tokenize(f"{title} {piece}")
                if not toks:
                    continue
                cnt = Counter(toks)
                uniq_toks = [t for t, _ in cnt.most_common(18)]
                vec3 = self._chunk_vec3(uniq_toks).tobytes()
                cur.execute(
                    "INSERT INTO rag_chunks (source, domain, title, text, tokens, vec3) VALUES (?, ?, ?, ?, ?, ?)",
                    (source, domain, title[:80], piece, " ".join(uniq_toks), vec3),
                )
                cid = int(cur.lastrowid)
                n_chunks += 1
                title_toks = set(self.tokenize(title))
                for tok, tf in cnt.most_common(16):
                    w = (1.5 if tok in title_toks else 1.0) * (1.0 + math.log1p(tf))
                    idx_batch.append((tok, cid, round(w, 3)))
                    n_postings += 1
                if len(idx_batch) >= 25000:
                    cur.executemany("INSERT INTO rag_token_index (token, chunk_id, weight) VALUES (?, ?, ?)", idx_batch)
                    idx_batch.clear()

        if idx_batch:
            cur.executemany("INSERT INTO rag_token_index (token, chunk_id, weight) VALUES (?, ?, ?)", idx_batch)
        self.conn.commit()
        return {
            "docs_in": len(docs),
            "chunks_created": n_chunks,
            "postings_created": n_postings,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def ingest_commonsense_edges(
        self,
        edges: list[tuple[str, str, str, float, str]],  # (subj, rel_cn, obj, weight, source)
        clear_source: str | None = None,
    ) -> dict[str, Any]:
        """Store clean everyday human commonsense relations (weights/relations only, fast B-tree indexed!)."""
        t0 = time.perf_counter()
        self.ensure_schema()
        cur = self.conn.cursor()
        if clear_source:
            cur.execute("DELETE FROM commonsense_edges WHERE source = ?", (clear_source,))
        cur.executemany(
            "INSERT INTO commonsense_edges (subj, rel, obj, weight, source) VALUES (?, ?, ?, ?, ?)",
            edges,
        )
        self.conn.commit()
        return {"edges_ingested": len(edges), "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    def get_stats(self) -> dict[str, int]:
        self.ensure_schema()
        cur = self.conn.cursor()
        n_chunks = cur.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]
        n_edges = cur.execute("SELECT COUNT(*) FROM commonsense_edges").fetchone()[0]
        return {"rag_chunks": int(n_chunks), "commonsense_edges": int(n_edges)}

    # ------------------------------------------------------------------
    # 2. Autonomous Lookup -> Local Self-Attention Filter -> Reason & Re-Express
    # ------------------------------------------------------------------
    def _retrieve_commonsense_chain(self, q_terms: list[str], question: str) -> list[tuple[str, str, str, float, str]]:
        """Lookup 1-hop & 2-hop everyday commonsense relations connecting query terms cleanly!"""
        cur = self.conn.cursor()
        # Cleanly match both multi-char terms AND full compound subjects (e.g. "油锅起火") via exact token/substring
        # while blocking false 1-char matches embedded inside unrelated compounds (e.g. "电" inside "电动车"!).
        q_tok_set = set(q_terms)
        raw_toks = [w.strip() for w in jieba.cut(question) if w.strip()]
        expand_terms = list(q_terms)
        for t in raw_toks:
            if len(t) == 1 and t in {"伞", "水", "冰", "火", "刀", "床", "电", "灯", "药", "饭", "菜", "车", "雪", "风", "盐", "糖", "油", "铁"}:
                if t not in expand_terms:
                    expand_terms.append(t)
        # Also catch multi-char compound subjects present verbatim in question (e.g. "油锅起火", "肚子饿", "下雨")
        verbatim_rows = cur.execute(
            "SELECT subj, rel, obj, weight, source FROM commonsense_edges "
            "WHERE LENGTH(subj) >= 2 AND ? LIKE '%' || subj || '%' ORDER BY weight DESC LIMIT 12",
            (question,),
        ).fetchall()

        rows = list(verbatim_rows)
        if expand_terms:
            ph = ",".join("?" for _ in expand_terms)
            rows.extend(
                cur.execute(
                    f"SELECT subj, rel, obj, weight, source FROM commonsense_edges "
                    f"WHERE subj IN ({ph}) OR obj IN ({ph}) ORDER BY weight DESC LIMIT 24",
                    expand_terms + expand_terms,
                ).fetchall()
            )
        if not rows:
            return []

        intent_boost: set[str] = set()
        if any(k in question for k in ("为什么", "为啥", "原因", "会怎样", "会怎么样", "结果", "怎么办")):
            intent_boost = {"导致", "目的是", "前提是", "促使", "用于", "具有属性"}
        elif any(k in question for k in ("有什么用", "用来", "干嘛", "干什么", "功能", "作用")):
            intent_boost = {"用于", "能够", "目的是"}
        elif any(k in question for k in ("在哪", "哪里", "什么地方")):
            intent_boost = {"常见于", "常靠近"}
        elif any(k in question for k in ("是什么", "属于")):
            intent_boost = {"是一种", "属于部分", "由…制成", "具有属性"}

        q_set = set(expand_terms)
        scored: list[tuple[float, tuple[str, str, str, float, str]]] = []
        seen_e: set[tuple[str, str, str]] = set()
        for s, r, o, wt, src in rows:
            if (s, r, o) in seen_e:
                continue
            # Never match a 1-char edge like "电" unless it appeared as a standalone token (not inside "电动车"!)
            if len(s) == 1 and s not in raw_toks:
                continue
            seen_e.add((s, r, o))
            sc = float(wt)
            if (s in q_set or s in question) and (o in q_set or o in question):
                sc *= 2.8
            elif s in q_set or (len(s) >= 2 and s in question):
                sc *= 1.45
            if r in intent_boost:
                sc *= 1.55
            scored.append((sc, (s, r, o, float(wt), src)))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:4]]

    def query_and_reason(self, question: str) -> dict[str, Any] | None:
        """Autonomously locate chunks + commonsense chains, filter via local attention, and re-express!"""
        t0 = time.perf_counter()
        self.ensure_schema()
        cur = self.conn.cursor()
        q_terms = list(dict.fromkeys(self.tokenize(question)))
        if not q_terms:
            return None

        # Stage 1A: Commonsense relation chains (ConceptNet / everyday causal-functional backbone)
        cs_edges = self._retrieve_commonsense_chain(q_terms, question)

        # Stage 1B: Fast B-tree lookup on model-chunked RAG blocks (`rag_token_index`)
        ph = ",".join("?" for _ in q_terms)
        cand_rows = cur.execute(
            f"SELECT c.id, c.source, c.domain, c.title, c.text, c.tokens, "
            f"COUNT(DISTINCT i.token) AS hit_n, SUM(i.weight) AS sum_w "
            f"FROM rag_token_index i JOIN rag_chunks c ON c.id = i.chunk_id "
            f"WHERE i.token IN ({ph}) AND c.domain NOT LIKE '已更新归档%' "
            f"GROUP BY c.id ORDER BY hit_n DESC, sum_w DESC LIMIT 14",
            q_terms,
        ).fetchall()

        if not cand_rows and not cs_edges:
            return None

        # Stage 2: Local K×K Self-Attention Chunk Filtering (Query Alignment × Inter-Chunk Cohesion!)
        q_set = set(q_terms)
        kept_chunks: list[tuple[float, dict[str, Any]]] = []
        dropped_n = 0
        if cand_rows:
            K = len(cand_rows)
            bags = [set(r[5].split()) for r in cand_rows]
            df: Counter = Counter()
            for bg in bags:
                for tk in bg:
                    df[tk] += 1

            def _idf_sim(s1: set[str], s2: set[str]) -> float:
                com = s1 & s2
                if not com:
                    return 0.0
                num = sum(math.log((K + 1.5) / (df[t] + 0.5)) + 0.2 for t in com)
                den = math.sqrt(len(s1) * len(s2)) + 1e-8
                return num / den

            q_scores = np.zeros(K, dtype=np.float64)
            coh_scores = np.zeros(K, dtype=np.float64)
            for i in range(K):
                cid, src, dom, title, txt, toks, hit_n, sum_w = cand_rows[i]
                q_cov = hit_n / max(len(q_terms), 1)
                title_hit = sum(1 for t in q_terms if t in title) / max(len(q_terms), 1)
                posttrain_boost = 0.22 if src in ("verified_posttrain", "continual_posttrain", "dual_version_posttrain") or src.startswith("local_doc:") else 0.0
                q_scores[i] = 0.55 * q_cov + 0.25 * title_hit + 0.20 * min(1.0, sum_w / 8.0) + posttrain_boost
                if K >= 2:
                    sims = sorted((_idf_sim(bags[i], bags[j]) for j in range(K) if j != i), reverse=True)
                    coh_scores[i] = float(np.mean(sims[: min(3, len(sims))]))
                else:
                    coh_scores[i] = 0.5

            raw_attn = q_scores * (0.65 + 0.35 * coh_scores)
            max_a = float(np.max(raw_attn)) + 1e-12
            attn_probs = np.exp((raw_attn - max_a) * 6.0)
            attn_probs /= float(np.sum(attn_probs)) + 1e-12

            for i in range(K):
                cid, src, dom, title, txt, toks, hit_n, sum_w = cand_rows[i]
                # Strict multi-concept coverage gate: require >=2 matched concepts whenever question has >=2 terms!
                min_hits = 2 if len(q_terms) >= 2 else 1
                if hit_n >= min_hits and raw_attn[i] >= max(0.42, max_a * 0.68):
                    kept_chunks.append(
                        (
                            float(attn_probs[i]),
                            {
                                "id": cid,
                                "source": src,
                                "domain": dom,
                                "title": title,
                                "text": txt,
                                "hit_n": hit_n,
                                "q_score": round(float(raw_attn[i]), 3),
                            },
                        )
                    )
                else:
                    dropped_n += 1
            kept_chunks.sort(key=lambda x: x[0], reverse=True)
            kept_chunks = kept_chunks[:3]

        # Only answer when we have solid commonsense relation evidence OR strong chunk hit!
        has_strong_cs = bool(cs_edges) and (
            any(s in q_set or o in q_set or (len(s) >= 2 and s in question) for s, _, o, _, _ in cs_edges)
        )
        if not kept_chunks and not has_strong_cs:
            return None

        # Stage 3: Reason over Commonsense Relations + Filtered Chunks and Re-Express in Natural Chinese!
        steps: list[str] = [
            f"① 模型自查分块 RAG：从概念 {q_terms[:5]} 检索到 {len(cand_rows)} 个候选语义块 + {len(cs_edges)} 条人类常识关系"
        ]
        if cand_rows:
            steps.append(
                f"② 局部 {len(cand_rows)}×{len(cand_rows)} 自注意力筛选：锁定 {len(kept_chunks)} 个高内聚核心块，自动剔除 {dropped_n} 个低相关噪声块"
            )

        re_parts: list[str] = []
        used_sources: list[str] = []

        # 3A. Synthesize logical commonsense explanation cleanly from ConceptNet / everyday relations
        if cs_edges:
            cs_clauses = []
            for s, r, o, _, src in cs_edges[:4]:
                if r == "由…制成":
                    cs_clauses.append(f"{s}通常由{o}制成")
                elif r == "具有属性":
                    cs_clauses.append(f"{s}本身{o}")
                else:
                    cs_clauses.append(f"{s}{r}{o}")
                if src not in used_sources:
                    used_sources.append(src)
            steps.append(f"③ 常识关系推理链：{'；'.join(cs_clauses)}")
            if any(k in question for k in ("为什么", "为啥")):
                re_parts.append("从日常常识的因果来看：" + "，".join(cs_clauses) + "。")
            elif any(k in question for k in ("有什么用", "用来", "干嘛")):
                re_parts.append("在日常生活里，" + "，".join(cs_clauses) + "。")
            elif any(k in question for k in ("会怎样", "会怎么样")):
                re_parts.append("按物理与生活常识推演：" + "，".join(cs_clauses) + "。")
            else:
                re_parts.append("结合基础常识：" + "，".join(cs_clauses) + "。")

        # 3B. Distill & re-express the most relevant sentences from top attention-filtered RAG chunks
        if kept_chunks:
            best_sents: list[str] = []
            seen_s: set[str] = set()
            for att_w, ch in kept_chunks:
                if ch["source"] not in used_sources:
                    used_sources.append(ch["source"])
                sents = [s.strip() for s in re.split(r"[。！？!?]+", ch["text"]) if len(s.strip()) >= 8]
                # Pick sentence inside chunk with highest query-term relevance
                scored_s = sorted(
                    sents,
                    key=lambda s: (sum(1 for t in q_terms if t in s), -abs(len(s) - 36)),
                    reverse=True,
                )
                for s_pick in scored_s[:2]:
                    key = s_pick[:16]
                    if key not in seen_s:
                        seen_s.add(key)
                        best_sents.append(s_pick)
                        break
            if best_sents:
                if re_parts:
                    re_parts.append("进一步参考相关常识资料：" + "；".join(best_sents[:2]) + "。")
                else:
                    re_parts.append("综合筛选后的核心信息来说：" + "；".join(best_sents[:2]) + "。")
                steps.append(
                    f"④ 筛选重述：从 Top-{len(kept_chunks)} 高注意力块（{', '.join(c['title'][:14] for _, c in kept_chunks)}）提炼要点并重新组织表述"
                )

        if not re_parts:
            return None

        answer = "\n".join(re_parts)
        return {
            "answered": True,
            "mode": f"📚 常识推理 · 自控分块RAG({len(cs_edges)}关系/{len(kept_chunks)}块)",
            "domain": "·".join(used_sources[:2]) or "人类日常常识",
            "answer": answer,
            "thinking_steps": steps,
            "terms": q_terms[:6],
            "ms": (time.perf_counter() - t0) * 1000.0,
        }
