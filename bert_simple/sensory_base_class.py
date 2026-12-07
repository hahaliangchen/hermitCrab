"""Sensory-Driven Unsupervised Self-Abstraction: Emergent L1 Base-Class Spaces Replacing Long CoT.

Core Philosophy:
  "思考的本质，跨界找共通点，然后压缩成一个最短的客观逻辑，是让模型能学会自我抽象，找基类，找共同点然后转换；
   这个基类是用来取代思考链的，尤其是训练时「感」可以参与进去，因为人类在发现某种事物本质类似时，也是基于感。"

Zero-Cheating Architecture (Pure CPU, Zero PyTorch, Zero Hardcoded Principle Labels):
  1. Unsupervised Cross-Domain Discovery:
       - Model NEVER sees any principle label during training.
       - Organ 3 (`DynamicSensoryOrgan`) maps every document in SQLite to its physical 3-Phase
         Sensory Dynamics trajectory (Start -> Action/Turn -> Outcome, plus Δ1 & Δ2 velocities).
       - Finds cross-domain resonance clusters whose surface entity overlap is near 0, yet whose
         physical sensory trajectories strongly align (pure structural isomorphism!).
  2. Shortest Objective Logic Compression (Emergent L1 `3x6` Base Classes):
       - Each resonant cross-domain cluster compresses into ONE lean L1 `3x6` Base-Class space
         storing its invariant Start -> Turn -> Outcome force prototype + a 3x3 SO(3) conversion
         matrix (only 9 floats!) to each child L0 domain space.
       - Writes L1 Base-Class coordinates back into SQLite (`doc_base_vectors`), so SQLite stores
         BOTH L0 factual coordinates and L1 deep-principle coordinates!
  3. O(1) Zero-CoT Inference & Cross-Domain Conversion:
       - Given an unseen incomplete premise (outcome HIDDEN, brand-new domain!):
       - Extracts 18D premise sensory dynamics `(Start, Turn, Δ1)` -> O(1) matches the emergent
         L1 Base Class -> immediately predicts the objective outcome trajectory `(Valence, Dominance,
         Rise/Fall)` WITHOUT generating a long Chain-of-Thought -> converts via L1 Base Class to
         retrieve structurally isomorphic precedents across all domains from SQLite!
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .dynamic_3x6_engine import Dynamic3x6Engine
from .dynamic_dialogue_brain import segment_content_tokens
from .dynamic_sensory import DynamicSensoryOrgan, SensoryTrajectory
from .sqlite_rag_loop import SQLiteVectorStore


@dataclass
class AbstractBaseClass:
    """An emergent L1 Base-Class space compressed from cross-domain sensory-isomorphic L0 spaces."""
    base_id: int
    space_id: int                      # Real 3x6 atomic space inside Dynamic3x6Engine (kind="base_class")
    logic_formula: str                 # Auto-compressed shortest physical logic formula (ZERO human labels!)
    proto_start_6d: np.ndarray
    proto_turn_6d: np.ndarray
    proto_end_6d: np.ndarray
    proto_full_30d: np.ndarray
    proto_premise_18d: np.ndarray
    member_doc_ids: list[int] = field(default_factory=list)
    child_space_ids: list[int] = field(default_factory=list)
    child_domains: list[str] = field(default_factory=list)
    child_so3_transforms: dict[int, np.ndarray] = field(default_factory=dict)  # child_sid -> R (3x3 SO(3))
    avg_intra_sim: float = 0.0
    avg_surface_overlap: float = 0.0


def _phase_6d_to_short_logic(vec6: np.ndarray) -> str:
    """Compress a 6D physical sensory prototype [V, A, D, Adv/Ret, Open/Close, Rise/Fall] into shortest objective tag."""
    v, a, d, adv, opn, ris = [float(x) for x in vec6]
    parts: list[str] = []
    if v >= 0.22:
        parts.append("胜/顺")
    elif v <= -0.22:
        parts.append("困/败")
    if d >= 0.25:
        parts.append("强压")
    elif d <= -0.25:
        parts.append("弱势")
    if adv >= 0.22:
        parts.append("进击")
    elif adv <= -0.22:
        parts.append("退守")
    if opn >= 0.25:
        parts.append("扩张/疏通")
    elif opn <= -0.25:
        parts.append("收缩/断退")
    if ris >= 0.25:
        parts.append("上升")
    elif ris <= -0.25:
        parts.append("下滑/崩塌")
    return "·".join(parts[:3]) if parts else "稳态"


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SensoryBaseClassEngine:
    """Unsupervised L1 Self-Abstraction & Zero-CoT O(1) Reasoning Engine over SQLite RAG."""

    def __init__(
        self,
        engine: Dynamic3x6Engine,
        sensory: DynamicSensoryOrgan,
        store: SQLiteVectorStore,
    ):
        self.engine = engine
        self.sensory = sensory
        self.store = store
        self.base_classes: list[AbstractBaseClass] = []
        self._init_base_table()

    def _init_base_table(self) -> None:
        self.store.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS base_classes (
                base_id        INTEGER PRIMARY KEY,
                space_id       INTEGER NOT NULL,
                logic_formula  TEXT NOT NULL,
                member_count   INTEGER NOT NULL,
                domain_count   INTEGER NOT NULL,
                avg_intra_sim  REAL NOT NULL,
                proto_json     TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS doc_base_vectors (
                doc_id       INTEGER NOT NULL,
                base_id      INTEGER NOT NULL,
                sim_full     REAL NOT NULL,
                sim_premise  REAL NOT NULL,
                y0           REAL NOT NULL,
                y1           REAL NOT NULL,
                y2           REAL NOT NULL,
                PRIMARY KEY (doc_id, base_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_dbv_base ON doc_base_vectors(base_id, sim_full DESC);
            """
        )
        self.store.conn.commit()

    def discover_base_classes(
        self,
        *,
        source_filter: Sequence[str] | None = None,
        sim_threshold: float = 0.62,
        min_members: int = 2,
        min_distinct_domains: int = 2,
        max_surface_overlap: float = 0.30,
    ) -> dict[str, Any]:
        """Unsupervised cross-domain self-abstraction driven by Organ 3 physical「感」trajectories.

        NEVER reads any ground-truth principle labels!
        Finds clusters of documents from distinct domains whose surface vocabulary overlap is low
        but whose 3-phase physical sensory kinematics strongly resonate -> compresses each cluster
        into a single L1 `3x6` Base Class space + 3x3 SO(3) conversion matrices + SQLite L1 vectors.
        """
        t0 = time.perf_counter()
        if source_filter:
            ph = ",".join("?" for _ in source_filter)
            rows = self.store.conn.execute(
                f"SELECT doc_id, source, title, content, tokens_json FROM documents WHERE source IN ({ph}) ORDER BY doc_id",
                list(source_filter),
            ).fetchall()
        else:
            rows = self.store.conn.execute(
                "SELECT doc_id, source, title, content, tokens_json FROM documents ORDER BY doc_id"
            ).fetchall()

        if len(rows) < min_members:
            return {"ok": False, "base_classes": 0, "ms": 0.0}

        # 1) Extract 3-phase physical sensory trajectory for every document (ZERO label access!)
        items: list[dict[str, Any]] = []
        tok_fn = lambda s: segment_content_tokens(s, max_terms=10, known_vocab=self.engine.word_neurons)
        for r in rows:
            did = int(r["doc_id"])
            traj = self.sensory.sense_text_trajectory(r["content"], tokenize_fn=tok_fn, is_premise_only=False)
            if float(np.linalg.norm(traj.traj_full_30d)) < 0.1:
                continue
            toks = set(json.loads(r["tokens_json"]))
            # Primary L0 space of this document in SQLite
            sp_row = self.store.conn.execute(
                "SELECT space_id, y0, y1, y2 FROM doc_space_vectors WHERE doc_id = ? ORDER BY weight DESC LIMIT 1",
                (did,),
            ).fetchone()
            items.append(
                {
                    "doc_id": did,
                    "source": str(r["source"]),
                    "title": str(r["title"]),
                    "tokens": toks,
                    "traj": traj,
                    "l0_sid": int(sp_row["space_id"]) if sp_row else -1,
                    "l0_y3d": np.array([sp_row["y0"], sp_row["y1"], sp_row["y2"]], dtype=np.float64)
                    if sp_row
                    else np.array([1.0, 0.0, 0.0]),
                }
            )

        n = len(items)
        if n < min_members:
            return {"ok": False, "base_classes": 0, "ms": 0.0}

        # 2) Pure-CPU Average-Linkage Agglomerative Clustering in 30D Physical Sensory Dynamics Space
        #    (Zero sklearn, zero PyTorch, zero hardcoded labels!)
        mat = np.stack([it["traj"].traj_full_30d for it in items], axis=0)  # (N, 30)
        sim_mat = mat @ mat.T  # Exact cosine similarity matrix in [-1, 1]

        clusters: list[list[int]] = [[i] for i in range(n)]
        while len(clusters) > 1:
            best_sim = -1.0
            best_pair: tuple[int, int] | None = None
            for i in range(len(clusters)):
                ci = clusters[i]
                for j in range(i + 1, len(clusters)):
                    cj = clusters[j]
                    # Average linkage cosine similarity across all cross-pairs
                    sub = sim_mat[np.ix_(ci, cj)]
                    avg_s = float(np.mean(sub))
                    # Also enforce minimum pairwise compatibility so unrelated concepts never chain-merge!
                    min_s = float(np.min(sub))
                    if avg_s >= sim_threshold and min_s >= sim_threshold - 0.14 and avg_s > best_sim:
                        best_sim = avg_s
                        best_pair = (i, j)
            if best_pair is None:
                break
            a, b = best_pair
            clusters[a] = clusters[a] + clusters[b]
            clusters.pop(b)

        # 3) Filter clusters by Cross-Domain & Shortest-Objective-Logic MDL criteria -> spawn L1 3x6 Base Classes!
        self.base_classes.clear()
        self.store.conn.execute("DELETE FROM base_classes")
        self.store.conn.execute("DELETE FROM doc_base_vectors")

        clusters.sort(key=lambda c: -len(c))
        for idxs in clusters:
            if len(idxs) < min_members:
                continue
            domains = sorted({items[k]["source"] for k in idxs})
            if len(domains) < min_distinct_domains:
                continue

            # Measure cross-domain surface vocabulary overlap (confirms true cross-domain abstraction, not lexical cloning!)
            overlaps: list[float] = []
            sims: list[float] = []
            for p_i in range(len(idxs)):
                for p_j in range(p_i + 1, len(idxs)):
                    overlaps.append(_jaccard(items[idxs[p_i]]["tokens"], items[idxs[p_j]]["tokens"]))
                    sims.append(float(sim_mat[idxs[p_i], idxs[p_j]]))
            avg_ov = float(np.mean(overlaps)) if overlaps else 0.0
            avg_sim = float(np.mean(sims)) if sims else 1.0
            if avg_ov > max_surface_overlap:
                continue

            # Compress into Shortest Objective Logic prototype (Start -> Turn -> Outcome)
            p_start = np.mean([items[k]["traj"].start_6d for k in idxs], axis=0)
            p_turn = np.mean([items[k]["traj"].turn_6d for k in idxs], axis=0)
            p_end = np.mean([items[k]["traj"].end_6d for k in idxs], axis=0)
            p_d1 = p_turn - p_start
            p_d2 = p_end - p_turn

            raw_full = np.concatenate([p_start, p_turn, p_end, 0.70 * p_d1, 0.70 * p_d2])
            p_full = raw_full / (float(np.linalg.norm(raw_full)) + 1e-12)

            raw_prem = np.concatenate([p_start, p_turn, 0.70 * p_d1])
            p_prem = raw_prem / (float(np.linalg.norm(raw_prem)) + 1e-12)

            formula = (
                f"[{_phase_6d_to_short_logic(p_start)}] → "
                f"[{_phase_6d_to_short_logic(p_turn)}] → "
                f"[{_phase_6d_to_short_logic(p_end)}]"
            )

            # Spawn a real L1 3x6 Base-Class space inside Dynamic3x6Engine (ZERO raw doc text!)
            base_id = len(self.base_classes)
            abstract_tokens = [f"L1_BASE_{base_id}", f"S0:{_phase_6d_to_short_logic(p_start)}", f"S1:{_phase_6d_to_short_logic(p_turn)}", f"S2:{_phase_6d_to_short_logic(p_end)}"]
            sp_base = self.engine.add_space(
                kind="base_class",
                name=f"L1基类#{base_id}({formula})",
                tokens=abstract_tokens,
                provenance="self_abstracted",
                payload=None,
            )

            # Compute exact 3x3 SO(3) domain conversion matrices R_i: Child_L0_3D -> Base_L1_3D (only 9 floats each!)
            child_sids: list[int] = []
            so3_map: dict[int, np.ndarray] = {}
            doc_ids: list[int] = []
            for k in idxs:
                it = items[k]
                doc_ids.append(it["doc_id"])
                csid = it["l0_sid"]
                if csid >= 0 and csid not in so3_map:
                    child_sids.append(csid)
                    u_child = it["l0_y3d"]
                    R_c2b = self.engine._align_so3_vectors([u_child], [sp_base.center])
                    so3_map[csid] = R_c2b

            bc = AbstractBaseClass(
                base_id=base_id,
                space_id=sp_base.space_id,
                logic_formula=formula,
                proto_start_6d=p_start,
                proto_turn_6d=p_turn,
                proto_end_6d=p_end,
                proto_full_30d=p_full,
                proto_premise_18d=p_prem,
                member_doc_ids=doc_ids,
                child_space_ids=child_sids,
                child_domains=domains,
                child_so3_transforms=so3_map,
                avg_intra_sim=round(avg_sim, 4),
                avg_surface_overlap=round(avg_ov, 4),
            )
            self.base_classes.append(bc)

            # Persist emergent L1 Base Class into SQLite
            self.store.conn.execute(
                "INSERT INTO base_classes(base_id, space_id, logic_formula, member_count, domain_count, avg_intra_sim, proto_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    base_id,
                    sp_base.space_id,
                    formula,
                    len(doc_ids),
                    len(domains),
                    bc.avg_intra_sim,
                    json.dumps(
                        {
                            "start_6d": [round(float(x), 4) for x in p_start],
                            "turn_6d": [round(float(x), 4) for x in p_turn],
                            "end_6d": [round(float(x), 4) for x in p_end],
                            "domains": domains,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )

        # 4) Self-encode EVERY document's L1 Base-Class coordinates into SQLite (`doc_base_vectors`)!
        if self.base_classes:
            for it in items:
                did = it["doc_id"]
                tr = it["traj"]
                scored: list[tuple[float, float, AbstractBaseClass]] = []
                for bc in self.base_classes:
                    sf = float(np.dot(tr.traj_full_30d, bc.proto_full_30d))
                    sp_s = float(np.dot(tr.traj_premise_18d, bc.proto_premise_18d))
                    if sf >= 0.45:
                        scored.append((sf, sp_s, bc))
                scored.sort(key=lambda x: -x[0])
                for sf, sp_s, bc in scored[:2]:
                    # 3D canonical position in the L1 Base-Class sphere
                    R_c2b = bc.child_so3_transforms.get(it["l0_sid"], np.eye(3, dtype=np.float64))
                    y_base = R_c2b @ it["l0_y3d"]
                    y_base /= float(np.linalg.norm(y_base)) + 1e-12
                    self.store.conn.execute(
                        "INSERT OR REPLACE INTO doc_base_vectors(doc_id, base_id, sim_full, sim_premise, y0, y1, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (did, bc.base_id, round(sf, 5), round(sp_s, 5), float(y_base[0]), float(y_base[1]), float(y_base[2])),
                    )
        self.store.conn.commit()

        return {
            "ok": True,
            "docs_scanned": n,
            "discovered_base_classes": len(self.base_classes),
            "avg_surface_overlap": round(float(np.mean([b.avg_surface_overlap for b in self.base_classes])), 4) if self.base_classes else 0.0,
            "avg_intra_sensory_sim": round(float(np.mean([b.avg_intra_sim for b in self.base_classes])), 4) if self.base_classes else 0.0,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def reason_without_cot(
        self,
        unseen_premise: str,
        *,
        top_k_analogs: int = 4,
    ) -> dict[str, Any]:
        """O(1) Base-Class Direct Leap — Replaces Long Chain-of-Thought!

        Takes an INCOMPLETE premise from a brand-new unseen domain (outcome HIDDEN):
          1) Computes 18D premise sensory dynamics `(Start, Turn, Δ1)`;
          2) O(1) matches the emergent L1 Base Class;
          3) Directly predicts the objective outcome force vector (`Valence, Dominance, Rise/Fall`)
             WITHOUT generating a single CoT token;
          4) Converts through the L1 Base Class to fetch cross-domain isomorphic precedents from SQLite!
        """
        t0 = time.perf_counter()
        tok_fn = lambda s: segment_content_tokens(s, max_terms=10, known_vocab=self.engine.word_neurons)
        q_traj = self.sensory.sense_text_trajectory(unseen_premise, tokenize_fn=tok_fn, is_premise_only=True)
        if not self.base_classes:
            return {"ok": False, "ms": 0.0}

        # O(1) Premise-to-BaseClass geometric resonance (replaces multi-step CoT!)
        ranked_bases: list[tuple[float, AbstractBaseClass]] = []
        for bc in self.base_classes:
            sim = float(np.dot(q_traj.traj_premise_18d, bc.proto_premise_18d))
            ranked_bases.append((sim, bc))
        ranked_bases.sort(key=lambda x: -x[0])

        best_sim, best_bc = ranked_bases[0]
        pred_end = best_bc.proto_end_6d
        pred_direction = "正向反转/上升成功" if (pred_end[0] + pred_end[5]) >= 0.0 else "负向恶化/崩塌失败"

        # Convert via L1 Base Class -> retrieve structurally isomorphic cross-domain real docs from SQLite!
        rows = self.store.conn.execute(
            """
            SELECT d.doc_id, d.source, d.title, d.content, dbv.sim_full
              FROM doc_base_vectors dbv
              JOIN documents d ON d.doc_id = dbv.doc_id
             WHERE dbv.base_id = ?
             ORDER BY dbv.sim_full DESC
             LIMIT ?
            """,
            (best_bc.base_id, top_k_analogs),
        ).fetchall()

        analogs = [
            {
                "doc_id": int(r["doc_id"]),
                "domain": str(r["source"]),
                "title": str(r["title"]),
                "content": str(r["content"]),
                "base_sim": round(float(r["sim_full"]), 4),
            }
            for r in rows
        ]
        return {
            "ok": True,
            "premise": unseen_premise,
            "premise_phases": q_traj.phase_labels[:2],
            "matched_base_id": best_bc.base_id,
            "matched_logic_formula": best_bc.logic_formula,
            "premise_resonance": round(best_sim, 4),
            "predicted_outcome_6d": [round(float(x), 3) for x in pred_end],
            "predicted_outcome_polarity": pred_direction,
            "predicted_outcome_tag": _phase_6d_to_short_logic(pred_end),
            "cross_domain_analogs": analogs,
            "ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
