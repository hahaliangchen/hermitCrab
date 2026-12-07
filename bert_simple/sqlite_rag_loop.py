"""Intelligence-Essence Weights <-> Self-Encoded SQLite RAG Closed Loop (Pure CPU, Zero PyTorch).

Implements the exact HermitCrab architectural split:
  1. Core Weights (`Dynamic3x6Engine` + `DynamicSensoryOrgan`) = LEAN INTELLIGENCE ESSENCE:
       - Stores ONLY distilled dynamic concept spaces (3x6 -> 3x9 -> 3x12), V-conflict boundaries,
         SO(3) cross-space reasoning bridges, Organ-2 local ReLU^2 QK attention, and independent 7D「感」.
       - Stores ZERO raw document text/payloads inside model weights!
  2. External SQLite Database (`SQLiteVectorStore`) = REAL GROUND-TRUTH ARCHIVE + SELF-ENCODED VECTORS:
       - Stores real documents (`《史记》`, `《资治通鉴》`, encyclopedia, code, live notes, etc.)
         indexed strictly by the sparse multi-space 3D + 7D「感」vectors DEFINED BY THE MODEL ITSELF!
  3. True Positive Closed Loop (Flywheel):
       [Real Docs] --(Model encodes sparse 3D + 7D「感」vectors)--> [SQLite RAG DB]
            ^                                                             |
            | (4) Smarter weights re-encode & sharpen SQLite vectors      | (2) Query -> Weights reason
            |     + consolidate verified closed-loop SO(3) bridges        |     (SO(3) bridge / closed-loop)
            |                                                             v     -> query SQLite by 3D vec
       [Core Intelligence Weights (3x6->3x9 + QK + 感)] <-------- [Precise Real Evidence Retrieved]
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dynamic_3x6_engine import Dynamic3x6Engine
from .dynamic_dialogue_brain import FUNC_STOP, HAS_JIEBA, clean_human_sentence, segment_content_tokens
from .dynamic_sensory import DynamicSensoryOrgan, SensorySnapshot

if HAS_JIEBA:
    import jieba  # type: ignore


class SQLiteVectorStore:
    """Zero-dependency pure-CPU SQLite vector database for model-defined sparse 3D + 7D「感」vectors."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                source       TEXT NOT NULL DEFAULT '',
                title        TEXT NOT NULL DEFAULT '',
                content      TEXT NOT NULL,
                tokens_json  TEXT NOT NULL,
                emo_v        REAL NOT NULL DEFAULT 0.0,
                emo_a        REAL NOT NULL DEFAULT 0.0,
                emo_d        REAL NOT NULL DEFAULT 0.0,
                sp_x         REAL NOT NULL DEFAULT 0.0,
                sp_y         REAL NOT NULL DEFAULT 0.0,
                sp_z         REAL NOT NULL DEFAULT 0.0,
                time_1d      REAL NOT NULL DEFAULT 0.0,
                mood_label   TEXT NOT NULL DEFAULT '',
                coord_count  INTEGER NOT NULL DEFAULT 0,
                enc_version  INTEGER NOT NULL DEFAULT 1,
                created_at   REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS doc_space_vectors (
                doc_id   INTEGER NOT NULL,
                space_id INTEGER NOT NULL,
                weight   REAL NOT NULL,
                qk_share REAL NOT NULL,
                y0       REAL NOT NULL,
                y1       REAL NOT NULL,
                y2       REAL NOT NULL,
                PRIMARY KEY (doc_id, space_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_dsv_space_w ON doc_space_vectors(space_id, weight DESC);
            CREATE INDEX IF NOT EXISTS idx_doc_source ON documents(source);
            CREATE INDEX IF NOT EXISTS idx_doc_ver ON documents(enc_version);
            CREATE TABLE IF NOT EXISTS rag_meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO rag_meta(key, value) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM rag_meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return row["value"]

    def insert_document(
        self,
        *,
        source: str,
        title: str,
        content: str,
        tokens: Sequence[str],
        coords: Sequence[dict[str, Any]],
        sense: SensorySnapshot,
        enc_version: int = 1,
        commit: bool = True,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO documents (
                source, title, content, tokens_json,
                emo_v, emo_a, emo_d, sp_x, sp_y, sp_z, time_1d, mood_label,
                coord_count, enc_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                title,
                content,
                json.dumps(list(tokens), ensure_ascii=False),
                float(sense.emo_3d[0]),
                float(sense.emo_3d[1]),
                float(sense.emo_3d[2]),
                float(sense.space_3d[0]),
                float(sense.space_3d[1]),
                float(sense.space_3d[2]),
                float(sense.time_1d),
                sense.mood_label,
                len(coords),
                int(enc_version),
                time.time(),
            ),
        )
        doc_id = int(cur.lastrowid)
        if coords:
            rows = [
                (
                    doc_id,
                    int(c["space_id"]),
                    float(c["weight"]),
                    float(c.get("qk_share", 0.0)),
                    float(c["y3d"][0]),
                    float(c["y3d"][1]),
                    float(c["y3d"][2]),
                )
                for c in coords
            ]
            self.conn.executemany(
                "INSERT OR REPLACE INTO doc_space_vectors(doc_id, space_id, weight, qk_share, y0, y1, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        if commit:
            self.conn.commit()
        return doc_id

    def update_document_vectors(
        self,
        doc_id: int,
        coords: Sequence[dict[str, Any]],
        sense: SensorySnapshot,
        enc_version: int,
        *,
        commit: bool = False,
    ) -> None:
        """Atomically overwrite a document's model-defined vectors after core weights evolve."""
        self.conn.execute("DELETE FROM doc_space_vectors WHERE doc_id = ?", (doc_id,))
        if coords:
            rows = [
                (
                    doc_id,
                    int(c["space_id"]),
                    float(c["weight"]),
                    float(c.get("qk_share", 0.0)),
                    float(c["y3d"][0]),
                    float(c["y3d"][1]),
                    float(c["y3d"][2]),
                )
                for c in coords
            ]
            self.conn.executemany(
                "INSERT OR REPLACE INTO doc_space_vectors(doc_id, space_id, weight, qk_share, y0, y1, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        self.conn.execute(
            """
            UPDATE documents
               SET emo_v = ?, emo_a = ?, emo_d = ?,
                   sp_x = ?, sp_y = ?, sp_z = ?,
                   time_1d = ?, mood_label = ?,
                   coord_count = ?, enc_version = ?
             WHERE doc_id = ?
            """,
            (
                float(sense.emo_3d[0]),
                float(sense.emo_3d[1]),
                float(sense.emo_3d[2]),
                float(sense.space_3d[0]),
                float(sense.space_3d[1]),
                float(sense.space_3d[2]),
                float(sense.time_1d),
                sense.mood_label,
                len(coords),
                int(enc_version),
                doc_id,
            ),
        )
        if commit:
            self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def search_by_signature(
        self,
        query_coords: Sequence[dict[str, Any]],
        *,
        query_sense: SensorySnapshot | None = None,
        top_k: int = 5,
        sense_weight: float = 0.10,
        source_filter: str | None = None,
        per_space_cap: int = 400,
    ) -> list[dict[str, Any]]:
        """Indexed sparse multi-space 3D geometric + 7D「感」retrieval directly over SQLite!"""
        if not query_coords:
            return []

        q_map: dict[int, tuple[float, np.ndarray, str]] = {
            int(c["space_id"]): (
                float(c["weight"]),
                np.asarray(c["y3d"], dtype=np.float64),
                str(c.get("source", "direct")),
            )
            for c in query_coords
        }

        # Sparse inverted SQLite lookup: touch ONLY docs sharing at least one active concept space!
        doc_geo_scores: dict[int, float] = defaultdict(float)
        doc_matched_spaces: dict[int, list[tuple[int, float, str]]] = defaultdict(list)

        for sid, (qw, qy, qsrc) in q_map.items():
            if source_filter:
                rows = self.conn.execute(
                    """
                    SELECT dsv.doc_id, dsv.weight, dsv.y0, dsv.y1, dsv.y2
                      FROM doc_space_vectors dsv
                      JOIN documents d ON d.doc_id = dsv.doc_id
                     WHERE dsv.space_id = ? AND d.source = ?
                     ORDER BY dsv.weight DESC
                     LIMIT ?
                    """,
                    (sid, source_filter, per_space_cap),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    """
                    SELECT doc_id, weight, y0, y1, y2
                      FROM doc_space_vectors
                     WHERE space_id = ?
                     ORDER BY weight DESC
                     LIMIT ?
                    """,
                    (sid, per_space_cap),
                ).fetchall()

            q0, q1, q2 = float(qy[0]), float(qy[1]), float(qy[2])
            for r in rows:
                did = int(r["doc_id"])
                dw = float(r["weight"])
                cos3 = max(0.0, q0 * float(r["y0"]) + q1 * float(r["y1"]) + q2 * float(r["y2"]))
                # Combine space activation weight + exact 3D directional cosine inside that concept sphere!
                contrib = qw * dw * (0.25 + 0.75 * cos3)
                doc_geo_scores[did] += contrib
                doc_matched_spaces[did].append((sid, round(cos3, 4), qsrc))

        if not doc_geo_scores:
            return []

        # Fetch top candidate metadata from `documents` and apply optional Organ-3 7D sensory affinity
        top_cand_ids = [did for did, _ in sorted(doc_geo_scores.items(), key=lambda x: -x[1])[: max(top_k * 5, 25)]]
        placeholders = ",".join("?" for _ in top_cand_ids)
        doc_rows = self.conn.execute(
            f"SELECT * FROM documents WHERE doc_id IN ({placeholders})",
            top_cand_ids,
        ).fetchall()

        q_emo = query_sense.emo_3d if query_sense is not None else None
        q_emo_norm = float(np.linalg.norm(q_emo)) if q_emo is not None else 0.0

        ranked: list[dict[str, Any]] = []
        for r in doc_rows:
            did = int(r["doc_id"])
            geo = doc_geo_scores[did]
            s_bonus = 0.0
            if q_emo is not None and q_emo_norm > 0.15 and sense_weight > 0.0:
                d_emo = np.array([r["emo_v"], r["emo_a"], r["emo_d"]], dtype=np.float64)
                dn = float(np.linalg.norm(d_emo))
                if dn > 0.10:
                    s_cos = float(np.dot(q_emo, d_emo) / (q_emo_norm * dn))
                    s_bonus = sense_weight * max(0.0, s_cos)
            total = geo + s_bonus
            ranked.append(
                {
                    "doc_id": did,
                    "source": r["source"],
                    "title": r["title"],
                    "content": r["content"],
                    "score": round(total, 5),
                    "geo_score": round(geo, 5),
                    "sense_bonus": round(s_bonus, 5),
                    "mood_label": r["mood_label"],
                    "emo_3d": [round(float(r["emo_v"]), 3), round(float(r["emo_a"]), 3), round(float(r["emo_d"]), 3)],
                    "matched_spaces": doc_matched_spaces[did],
                    "enc_version": int(r["enc_version"]),
                }
            )

        ranked.sort(key=lambda x: -x["score"])
        return ranked[:top_k]

    def fetch_docs_for_reencode(self, max_enc_version: int, limit: int = 500) -> list[sqlite3.Row]:
        """Prioritize documents encoded with older brain weights and sparser vector coverage."""
        return self.conn.execute(
            """
            SELECT doc_id, content, tokens_json, coord_count, enc_version
              FROM documents
             WHERE enc_version < ?
             ORDER BY coord_count ASC, doc_id ASC
             LIMIT ?
            """,
            (max_enc_version, limit),
        ).fetchall()

    def stats(self) -> dict[str, Any]:
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        n_docs = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        n_vecs = int(self.conn.execute("SELECT COUNT(*) FROM doc_space_vectors").fetchone()[0])
        avg_coords = round(n_vecs / max(n_docs, 1), 2)
        db_kb = round(self.db_path.stat().st_size / 1024.0, 2) if self.db_path.exists() else 0.0
        ver_rows = self.conn.execute("SELECT enc_version, COUNT(*) AS c FROM documents GROUP BY enc_version").fetchall()
        return {
            "db_path": str(self.db_path),
            "documents": n_docs,
            "space_vector_rows": n_vecs,
            "avg_active_spaces_per_doc": avg_coords,
            "db_size_kb": db_kb,
            "enc_versions": {int(r["enc_version"]): int(r["c"]) for r in ver_rows},
        }

    def close(self) -> None:
        self.conn.close()


class HermitCrabRAGLoop:
    """Closed-Loop Self-Encoding System: Lean Intelligence-Essence Weights <-> External SQLite RAG."""

    def __init__(
        self,
        engine: Dynamic3x6Engine,
        sensory: DynamicSensoryOrgan,
        store: SQLiteVectorStore,
    ):
        self.engine = engine
        self.sensory = sensory
        self.store = store
        self.dynamic_vocab_words: set[str] = set()
        self.brain_version: int = int(store.get_meta("brain_version", 1))
        self.total_ingested: int = 0
        self.total_reencoded: int = 0
        self.sculpted_count: int = 0
        self.sqlite_only_count: int = 0
        self.sensory_veto_splits: int = 0
        self.space_sense_map: dict[int, np.ndarray] = {}

    def register_vocab_word(self, word: str, freq: int = 100000) -> None:
        w = word.strip()
        if len(w) < 2 or w in FUNC_STOP:
            return
        self.dynamic_vocab_words.add(w)
        if HAS_JIEBA:
            jieba.add_word(w, freq=freq)

    def _tokenize(self, text: str, max_terms: int = 16, extra_vocab: Sequence[str] | None = None) -> list[str]:
        if extra_vocab:
            for w in extra_vocab:
                self.register_vocab_word(w)
        for coined in re.findall(r"[「『“\"]([\u4e00-\u9fffA-Za-z0-9_]{2,12})[」』”\"]", text):
            self.register_vocab_word(coined)
        return segment_content_tokens(
            text,
            max_terms=max_terms,
            known_vocab=self.engine.word_neurons,
            protected_words=self.dynamic_vocab_words,
        )

    def encode_document(self, tokens: Sequence[str], *, top_k: int = 6) -> tuple[list[dict[str, Any]], SensorySnapshot]:
        """Let HermitCrab's own lean dynamic weights define the document's native 3D + 7D「感」vectors."""
        coords = self.engine.encode_concept_signature(tokens, top_k=top_k, min_confidence=0.022)
        sense = self.sensory.sense_tokens(tokens)
        return coords, sense

    def ingest_document(
        self,
        content: str,
        *,
        source: str = "corpus",
        title: str = "",
        extra_vocab: Sequence[str] | None = None,
        rival_terms: Sequence[str] | None = None,
        distill_merge_threshold: float = 0.065,
        crowding_ratio: int = 3,
        max_in_dim: int = 15,
        top_k_coords: int = 6,
        sensory_gated: bool = False,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Step 1 of the Closed Loop:
        1) Organ 3 (`DynamicSensoryOrgan`) runs its trainable standalone matrices (`W_trans`, `W_sense`, `w_gate`)
           via TD outcome backprop + contrastive pivots + masked-outcome surprise error;
        2) If `sensory_gated=True`, the trainable「感」plasticity gate decides whether this document
           deserves sculpting core weights (high intensity / surprise) or goes straight to SQLite RAG
           (keeping core weights hyper-lean as pure Intelligence Essence!);
        3) Sensory V-Conflict veto: prevents opposite-valence events from collapsing into the same space;
        4) Model self-encodes the document into sparse multi-space 3D + 7D「感」vectors and stores in SQLite!
        """
        t0 = time.perf_counter()
        toks = self._tokenize(content, max_terms=14, extra_vocab=extra_vocab)
        if not toks:
            return {"ok": False, "doc_id": -1, "ms": 0.0}

        new_vocab = [w for w in toks if w not in self.engine.word_neurons]
        for w in new_vocab:
            self.register_vocab_word(w)

        # 1) Train standalone Organ 3 matrices & obtain neuromodulatory plasticity gate signal!
        tok_fn = lambda s: self._tokenize(s, max_terms=10)
        mod_sig = self.sensory.train_step_text(content, tokenize_fn=tok_fn)

        # 2) Decide core-weight plasticity strictly via the trainable「感」gate (when sensory_gated=True)
        pre_coords = self.engine.encode_concept_signature(toks, top_k=top_k_coords, min_confidence=0.022) if sensory_gated and len(self.engine.spaces) >= 12 else []
        eff_merge_thresh = distill_merge_threshold
        sculpted = True
        sensory_veto = False

        if sensory_gated and (not mod_sig.should_sculpt_weights) and pre_coords and (rival_terms is None):
            # Routine/flat document with low intensity & low surprise -> archive in SQLite RAG ONLY!
            # ZERO new spaces spawned in core weights!
            sculpted = False
            self.sqlite_only_count += 1
            learn_res = {"space_id": pre_coords[0]["space_id"], "merged": True, "upgraded": False}
            # Still lightly admit up to 2 unseen words into top matching space via closed-form M^+ (0% drift)
            known_toks = [w for w in toks if w in self.engine.word_neurons]
            if new_vocab and len(known_toks) >= 2:
                for nw in new_vocab[:2]:
                    self.engine.infer_and_register_word(nw, known_toks, auto_grow=True, crowding_ratio=crowding_ratio)
        else:
            # High-「感」or high-surprise event (or cold start) -> sculpt core intelligence weights!
            # Check Sensory V-Conflict: if top candidate space has OPPOSITE emotional polarity, VETO merge!
            if sensory_gated and pre_coords and eff_merge_thresh > 0.0:
                top_sid = pre_coords[0]["space_id"]
                sp_emo = self.space_sense_map.get(top_sid)
                d_emo = mod_sig.sense.emo_3d
                if sp_emo is not None and float(np.linalg.norm(sp_emo)) > 0.15 and float(np.linalg.norm(d_emo)) > 0.15:
                    cos_e = float(np.dot(sp_emo, d_emo) / (np.linalg.norm(sp_emo) * np.linalg.norm(d_emo)))
                    if cos_e < -0.25:
                        eff_merge_thresh = 0.0  # Sensory V-Conflict veto -> split into independent space!
                        sensory_veto = True
                        self.sensory_veto_splits += 1

            learn_res = self.engine.learn_stream_item(
                toks,
                kind="concept",
                name=f"概念({'/'.join(toks[:3])})",
                provenance=source,
                payload=None,  # Strict separation: raw data lives ONLY in SQLite RAG!
                merge_threshold=eff_merge_thresh,
                rival_tokens=rival_terms,
                auto_grow=True,
                max_in_dim=max_in_dim,
                crowding_ratio=crowding_ratio,
            )
            self.sculpted_count += 1
            if learn_res["space_id"] >= 0:
                sid = learn_res["space_id"]
                prev_e = self.space_sense_map.get(sid)
                self.space_sense_map[sid] = (
                    mod_sig.sense.emo_3d.copy()
                    if prev_e is None
                    else (0.75 * prev_e + 0.25 * mod_sig.sense.emo_3d)
                )

        # 3) Model self-encodes the document into its own white-box sparse 3D + 7D「感」vectors
        if (not sculpted) and pre_coords:
            coords = pre_coords
            sense = mod_sig.sense
        else:
            coords, sense = self.encode_document(toks, top_k=top_k_coords)
        if not coords and learn_res["space_id"] >= 0:
            sp = self.engine.spaces[learn_res["space_id"]]
            coords = [
                {
                    "space_id": sp.space_id,
                    "space_name": sp.name,
                    "weight": 1.0,
                    "qk_share": 1.0,
                    "y3d": sp.center.copy(),
                    "source": "direct",
                }
            ]

        doc_id = self.store.insert_document(
            source=source,
            title=title or clean_human_sentence(content, max_len=28),
            content=content.strip(),
            tokens=toks,
            coords=coords,
            sense=sense,
            enc_version=self.brain_version,
            commit=commit,
        )
        self.total_ingested += 1
        return {
            "ok": True,
            "doc_id": doc_id,
            "space_id": learn_res["space_id"],
            "merged_into_existing_concept": learn_res["merged"],
            "dim_upgraded": learn_res["upgraded"],
            "sculpted_core_weights": sculpted,
            "sensory_veto_split": sensory_veto,
            "plasticity": mod_sig.plasticity,
            "surprise": mod_sig.surprise,
            "new_vocab": new_vocab,
            "coord_count": len(coords),
            "mood": sense.mood_label,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        use_so3_bridge: bool = True,
        use_closed_loop: bool = False,
        sense_weight: float = 0.10,
        source_filter: str | None = None,
        admit_oov: bool = True,
    ) -> dict[str, Any]:
        """Step 2 of the Closed Loop:
        Query -> Core Intelligence Weights reason (direct + SO(3) bridge + optional closed-loop)
              -> synthesize target sparse 3D + 7D「感」vector
              -> query SQLite RAG for exact ground-truth documents!
        """
        t0 = time.perf_counter()
        terms = self._tokenize(query, max_terms=14)
        oov_terms = [w for w in terms if w not in self.engine.word_neurons]
        known_pre = [w for w in terms if w in self.engine.word_neurons]
        admitted: list[tuple[str, str]] = []
        if admit_oov and oov_terms and len(known_pre) >= 2:
            for nw in oov_terms[:2]:
                self.register_vocab_word(nw)
                sp_reg, _ = self.engine.infer_and_register_word(nw, known_pre, auto_grow=True, crowding_ratio=4)
                if sp_reg is not None:
                    self.sensory.learn_from_tokens(known_pre + [nw])
                    admitted.append((nw, sp_reg.name))

        q_terms = [w for w in terms if w in self.engine.word_neurons]
        q_sense = self.sensory.sense_tokens(terms)
        enc = self.engine.encode_query_with_reasoning(
            q_terms,
            top_k=6,
            use_so3_bridge=use_so3_bridge,
            use_closed_loop=use_closed_loop,
        )
        hits = self.store.search_by_signature(
            enc["coords"],
            query_sense=q_sense,
            top_k=top_k,
            sense_weight=sense_weight,
            source_filter=source_filter,
        )
        return {
            "query": query,
            "terms": q_terms,
            "admitted_oov": admitted,
            "query_coords": [
                {
                    "space_id": c["space_id"],
                    "space_name": c["space_name"],
                    "weight": c["weight"],
                    "source": c.get("source", "direct"),
                    "y3d": [round(float(x), 3) for x in c["y3d"]],
                }
                for c in enc["coords"]
            ],
            "bridge_notes": enc["bridge_notes"],
            "loop_info": enc["loop_info"],
            "query_sense": {
                "mood": q_sense.mood_label,
                "emo_3d": [round(float(x), 3) for x in q_sense.emo_3d],
            },
            "hits": hits,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def evolve_and_reencode(
        self,
        *,
        hub_limit: int = 40,
        max_steps: int = 7,
        max_reencode: int = 600,
        top_k_coords: int = 6,
    ) -> dict[str, Any]:
        """Steps 3 & 4 of the Closed Loop (Self-Improving Flywheel):
        3) Autonomous Organ-2 closed-loop thinking consolidates verified SO(3) bridges into core weights;
        4) The smarter core weights re-encode older/sparser SQLite documents, upgrading their 3D +「感」vectors!
        """
        t0 = time.perf_counter()
        bridges_before = len(self.engine.learned_bridges)

        # Pick richest concept hubs (excluding ultra-frequent generic words)
        n_sp = max(len(self.engine.spaces), 1)
        max_df = max(20, int(n_sp * 0.20))
        hubs = [
            w for w, df in sorted(self.engine.word_space_freq.items(), key=lambda x: -x[1])
            if 3 <= df <= max_df and len(w) >= 2
        ][:hub_limit]

        closed_loops_found = 0
        for h in hubs:
            dd = self.engine.daydream_closed_loop(h, max_steps=max_steps, max_detour_steps=2, consolidate=True)
            if dd["ok"]:
                closed_loops_found += 1

        self.brain_version += 1
        self.store.set_meta("brain_version", self.brain_version)
        bridges_after = len(self.engine.learned_bridges)

        # Re-encode SQLite documents with the evolved core weights!
        rows = self.store.fetch_docs_for_reencode(self.brain_version, limit=max_reencode)
        old_coords_sum = 0
        new_coords_sum = 0
        reencoded = 0
        for r in rows:
            did = int(r["doc_id"])
            old_coords_sum += int(r["coord_count"])
            toks = json.loads(r["tokens_json"])
            new_coords, new_sense = self.encode_document(toks, top_k=top_k_coords)
            new_coords_sum += len(new_coords)
            self.store.update_document_vectors(did, new_coords, new_sense, self.brain_version, commit=False)
            reencoded += 1
        self.store.commit()
        self.total_reencoded += reencoded

        return {
            "brain_version": self.brain_version,
            "hubs_thought": len(hubs),
            "closed_loops_verified": closed_loops_found,
            "new_so3_bridges": bridges_after - bridges_before,
            "total_so3_bridges": bridges_after,
            "docs_reencoded": reencoded,
            "avg_coords_before": round(old_coords_sum / max(reencoded, 1), 2),
            "avg_coords_after": round(new_coords_sum / max(reencoded, 1), 2),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def summary(self) -> dict[str, Any]:
        eng_st = self.engine.summary_stats()
        db_st = self.store.stats()
        compression = round(db_st["documents"] / max(eng_st["spaces"], 1), 2)
        return {
            "brain_version": self.brain_version,
            "essence_weights": eng_st,
            "sensory_organ": self.sensory.summary_stats(),
            "sqlite_rag": db_st,
            "doc_to_concept_space_ratio": compression,
            "zero_raw_text_in_weights": all(not sp.payload for sp in self.engine.spaces),
        }

    def save_weights(self, brain_dir: str | Path) -> Path:
        d = Path(brain_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.engine.save(d / "essence_weights.pkl")
        self.sensory.save(d / "essence_sensory.pkl")
        if self.dynamic_vocab_words:
            (d / "dynamic_vocab.txt").write_text("\n".join(sorted(self.dynamic_vocab_words)) + "\n", encoding="utf-8")
        return d

    @classmethod
    def load(cls, brain_dir: str | Path, db_path: str | Path) -> "HermitCrabRAGLoop":
        d = Path(brain_dir)
        eng = Dynamic3x6Engine.load(d / "essence_weights.pkl")
        sens = DynamicSensoryOrgan.load(d / "essence_sensory.pkl")
        store = SQLiteVectorStore(db_path)
        loop = cls(eng, sens, store)
        dv_p = d / "dynamic_vocab.txt"
        if dv_p.exists():
            for ln in dv_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    loop.register_vocab_word(ln.strip())
        return loop
