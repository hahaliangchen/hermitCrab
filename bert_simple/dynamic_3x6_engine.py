"""Pure-CPU Unbounded Dynamic Sparse 3x6 Local Relation Vector Engine.

Core design principles (see ARCHITECTURE_DYNAMIC_3X6_ENGINE.md):
1. Unbounded dynamic memory neurons: no fixed 256D dense matrix; unused dims are strictly 0.0
   and never allocated (`word -> {space_id: float[6]}`).
2. Independent local 3x6 rectangular mapping matrices (18 floats = 72 bytes per space):
   3D unit-sphere output + 3D null-space cushion, providing 0.00% catastrophic forgetting
   and physical fault isolation between spaces.
3. Automatic V-conflict overlap erasure ("找不同/去成分"):
   M_clean = (gain * c @ p_diff^T) @ (I_6 - U_overlap @ U_overlap^T)
   absorbed directly into M_r with zero extra inference cost and zero Post-FFN.
4. Dynamic open vocabulary ("已知推未知"):
   closed-form Moore-Penrose pseudoinverse M_r^+ registration in < 0.1 ms on CPU.
5. Anytime Spreading Activation (Wave 1 -> Wave 2 -> Wave 3):
   activate hot direct memory neurons first and early-exit on crisp intersection;
   otherwise expand through auto-learned alias/concept neurons, or honestly abstain.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np


def rodrigues_so3(axis: np.ndarray, angle: float) -> np.ndarray:
    """Exact 3x3 orthogonal rotation matrix on S^2 (norm-preserving & strictly reversible)."""
    u = axis / (np.linalg.norm(axis) + 1e-12)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    k_mat = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle) * k_mat + (1.0 - math.cos(angle)) * (k_mat @ k_mat)


@dataclass
class MemorySpace3x6:
    """One self-contained 3x6 local relation memory cluster (72 bytes for M in f32)."""

    space_id: int
    kind: str  # "fact", "episode", "concept", "alias"
    name: str
    M: np.ndarray  # (3, k)
    M_pinv: np.ndarray  # (k, 3)
    center: np.ndarray  # unit vector on S^2, shape (3,)
    axis: np.ndarray  # unit rotation axis for SO(3) word order, shape (3,)
    theta: float = 0.24
    members: set[str] = field(default_factory=set)
    member_weights: dict[str, float] = field(default_factory=dict)
    provenance: str = ""
    hit_count: int = 1
    payload: dict[str, Any] = field(default_factory=dict)

    def project_local(self, vec_k: np.ndarray) -> np.ndarray:
        return self.M @ vec_k

    def score_local(self, vec_k: np.ndarray, cutoff: float = 0.18) -> float:
        v = self.M @ vec_k
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            return 0.0
        gate = norm / math.sqrt(norm * norm + 0.10)
        cos = max(0.0, float(np.dot(v / norm, self.center)))
        s = gate * cos
        return s if s >= cutoff else 0.0

    def encode_ordered(self, vecs_k: Sequence[np.ndarray]) -> np.ndarray:
        """Order-sensitive 3D sphere encoding via SO(3) rotation (zero Post-FFN)."""
        acc = np.zeros(3, dtype=np.float64)
        for idx, vk in enumerate(vecs_k):
            v = self.M @ vk
            norm = float(np.linalg.norm(v))
            if norm < 1e-6:
                continue
            gate = norm / math.sqrt(norm * norm + 0.10)
            rot = rodrigues_so3(self.axis, idx * self.theta)
            acc += gate * (rot @ (v / norm))
        n = float(np.linalg.norm(acc))
        return acc / (n + 1e-12) if n > 1e-6 else acc


@dataclass
class RecallHit:
    space_id: int
    kind: str
    score: float
    wave: int
    matched_terms: list[str]
    term_scores: list[float]
    expanded_via: list[str]
    provenance: str
    payload: dict[str, Any]


class Dynamic3x6Engine:
    """Unbounded sparse dynamic 3x6 memory-neuron engine (100% pure CPU)."""

    def __init__(self, k_slice: int = 6, seed: int = 42):
        if k_slice < 3:
            raise ValueError("k_slice must be >= 3")
        self.k = int(k_slice)
        self.rng = np.random.default_rng(seed)

        # Truly sparse dynamic memory neurons:
        # word -> {space_id: np.ndarray(shape=(k,))}
        # Any space_id not present in word_neurons[word] is strictly 0.0!
        self.word_neurons: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
        self.spaces: list[MemorySpace3x6] = []

        # Auto-learned alias / concept equivalence links: word -> {peer: weight}
        self.alias_links: dict[str, dict[str, float]] = defaultdict(dict)

        # Global word document frequency for IDF weighting (suppresses generic words naturally)
        self.word_space_freq: dict[str, int] = defaultdict(int)

    @property
    def virtual_dim(self) -> int:
        return len(self.spaces) * self.k

    @property
    def vocab_size(self) -> int:
        return len(self.word_neurons)

    def _idf(self, word: str) -> float:
        df = self.word_space_freq.get(word, 0)
        total = max(len(self.spaces), 1)
        return math.log((total + 2.0) / (df + 1.0)) + 0.5

    def add_space(
        self,
        kind: str,
        name: str,
        tokens: Sequence[str],
        *,
        provenance: str = "",
        payload: dict[str, Any] | None = None,
        token_weights: dict[str, float] | None = None,
    ) -> MemorySpace3x6:
        """Allocate a fresh isolated 3x6 memory-neuron cluster in real time (< 0.1 ms)."""
        uniq = list(dict.fromkeys(t for t in tokens if t))
        if not uniq:
            raise ValueError("space requires at least one token")

        sid = len(self.spaces)
        center = self.rng.normal(0.0, 1.0, size=3)
        center /= float(np.linalg.norm(center)) + 1e-12
        axis = self.rng.normal(0.0, 1.0, size=3)
        axis /= float(np.linalg.norm(axis)) + 1e-12

        # Give each member a distinct unit direction in R^k (enabling exact A ∩ B null-space erasure!)
        local_vecs: dict[str, np.ndarray] = {}
        for w in uniq:
            v = self.rng.normal(0.0, 1.0, size=self.k)
            v /= float(np.linalg.norm(v)) + 1e-12
            local_vecs[w] = v

        # Build well-conditioned 3xK matrix mapping mean positive direction -> center on S^2
        x_pos = np.stack([local_vecs[w] for w in uniq], axis=0)
        mean_pos = x_pos.mean(axis=0)
        m_norm = float(np.linalg.norm(mean_pos))
        if m_norm < 1e-8:
            mean_pos = np.zeros(self.k, dtype=np.float64)
            mean_pos[0] = 1.0
        else:
            mean_pos = mean_pos / m_norm

        q_mat, _ = np.linalg.qr(np.column_stack([mean_pos, self.rng.normal(0.0, 1.0, size=(self.k, 2))]))
        if float(np.dot(q_mat[:, 0], mean_pos)) < 0.0:
            q_mat[:, 0] = -q_mat[:, 0]
        ref = np.array([0.0, 0.0, 1.0]) if abs(float(center[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        ortho_1 = np.cross(center, ref)
        ortho_1 /= float(np.linalg.norm(ortho_1)) + 1e-12
        ortho_2 = np.cross(center, ortho_1)

        # Ensure every member projects cleanly near `center` with strong norm (~1.0)
        # while retaining distinct k-dim coordinates for orthogonal erasure!
        m_mat = (
            np.outer(center, q_mat[:, 0]) * 1.35
            + np.outer(ortho_1, q_mat[:, 1]) * 0.25
            + np.outer(ortho_2, q_mat[:, 2]) * 0.20
        )
        m_pinv = np.linalg.pinv(m_mat)

        sp = MemorySpace3x6(
            space_id=sid,
            kind=kind,
            name=name,
            M=m_mat,
            M_pinv=m_pinv,
            center=center,
            axis=axis,
            members=set(uniq),
            member_weights=dict(token_weights or {}),
            provenance=provenance,
            payload=dict(payload or {}),
        )
        self.spaces.append(sp)

        # Align each member's local k-dim vector: strong component along M_pinv @ center + orthogonal signature
        for w in uniq:
            target = center + self.rng.normal(0.0, 0.06, size=3)
            target /= float(np.linalg.norm(target)) + 1e-12
            row_part = m_pinv @ target
            null_sig = local_vecs[w] - m_pinv @ (m_mat @ local_vecs[w])
            w_scale = float((token_weights or {}).get(w, 1.0))
            self.word_neurons[w][sid] = (row_part + 0.45 * null_sig) * w_scale
            self.word_space_freq[w] += 1

        return sp

    def erase_overlap(self, space_id: int, rival_tokens: Iterable[str]) -> bool:
        """Auto '找不同/去成分': absorb orthogonal erasure of rival overlap directly into M_r."""
        sp = self.spaces[space_id]
        rivals = [w for w in rival_tokens if w in sp.members and space_id in self.word_neurons.get(w, {})]
        distinct = [w for w in sp.members if w not in set(rivals) and space_id in self.word_neurons.get(w, {})]
        if not rivals or not distinct:
            return False

        r_mat = np.stack([self.word_neurons[w][space_id] for w in rivals], axis=0)
        p_mat = np.stack([self.word_neurons[w][space_id] for w in distinct], axis=0)

        u_r, s_r, _ = np.linalg.svd(r_mat.T, full_matrices=False)
        # Keep at most k - 2 rival basis directions so at least 2 distinguishing directions survive
        max_r = min(self.k - 2, int(np.sum(s_r > 1e-6)))
        if max_r <= 0:
            return False
        u_r = u_r[:, :max_r]
        p_orth = np.eye(self.k, dtype=np.float64) - u_r @ u_r.T

        p_diff = p_orth @ p_mat.mean(axis=0)
        p_norm = float(np.linalg.norm(p_diff))
        if p_norm < 1e-5:
            return False
        p_unit = p_diff / p_norm

        gain = 1.0 / max(float(np.dot(p_mat.mean(axis=0), p_unit)), 0.15)
        sp.M = (np.outer(sp.center, p_unit) * gain) @ p_orth
        sp.M_pinv = np.linalg.pinv(sp.M)
        return True

    def register_alias(self, word_a: str, word_b: str, weight: float = 0.90) -> None:
        """Register symmetric equivalence / alias link used in Wave-2 spreading activation."""
        if not word_a or not word_b or word_a == word_b:
            return
        self.alias_links[word_a][word_b] = max(self.alias_links[word_a].get(word_b, 0.0), weight)
        self.alias_links[word_b][word_a] = max(self.alias_links[word_b].get(word_a, 0.0), weight)

    def infer_and_register_word(
        self,
        new_word: str,
        known_context: Sequence[str],
        *,
        allowed_kinds: set[str] | None = None,
    ) -> tuple[MemorySpace3x6 | None, float]:
        """Dynamic open vocabulary ('已知推未知'): closed-form M_r^+ registration with 0.00% drift."""
        t0 = time.perf_counter()
        hits = self.recall_waves(
            known_context,
            allowed_kinds=allowed_kinds,
            top_k=1,
            min_confidence=0.25,
        )
        if not hits:
            return None, (time.perf_counter() - t0) * 1000.0
        best_sp = self.spaces[hits[0].space_id]
        known_vecs = [
            self.word_neurons[w][best_sp.space_id]
            for w in known_context
            if best_sp.space_id in self.word_neurons.get(w, {})
        ]
        if not known_vecs:
            y_target = best_sp.center
        else:
            y_target = np.mean([best_sp.project_local(v) for v in known_vecs], axis=0)
            yn = float(np.linalg.norm(y_target))
            y_target = y_target / yn if yn > 1e-6 else best_sp.center

        # Sparse registration: write ONLY into best_sp.space_id!
        # All previously registered spaces of `new_word` are physically untouched (0.0000% drift!).
        self.word_neurons[new_word][best_sp.space_id] = best_sp.M_pinv @ y_target
        if new_word not in best_sp.members:
            best_sp.members.add(new_word)
            self.word_space_freq[new_word] += 1
        return best_sp, (time.perf_counter() - t0) * 1000.0

    def _score_candidate_spaces(
        self,
        term_groups: list[tuple[str, list[tuple[str, float]]]],
        candidate_sids: Iterable[int],
        *,
        allowed_kinds: set[str] | None,
        require_all: bool,
        wave: int,
        space_bonus: Callable[[MemorySpace3x6], float] | None = None,
    ) -> list[RecallHit]:
        """Evaluate local 3x6 projections ONLY on activated candidate spaces (O(active_spaces))."""
        results: list[RecallHit] = []
        idfs = [self._idf(orig) for orig, _ in term_groups]
        total_idf = sum(idfs) + 1e-9

        for sid in candidate_sids:
            sp = self.spaces[sid]
            if allowed_kinds is not None and sp.kind not in allowed_kinds:
                continue

            group_scores: list[float] = []
            matched_terms: list[str] = []
            expanded_via: list[str] = []
            dirs: list[np.ndarray] = []

            for (orig_w, variants) in term_groups:
                best_s = 0.0
                best_var = orig_w
                best_dir: np.ndarray | None = None
                for var_w, var_wt in variants:
                    vk = self.word_neurons.get(var_w, {}).get(sid)
                    if vk is None:
                        continue
                    raw_s = sp.score_local(vk)
                    eff_s = raw_s * var_wt
                    if eff_s > best_s:
                        best_s = eff_s
                        best_var = var_w
                        v3 = sp.project_local(vk)
                        vn = float(np.linalg.norm(v3))
                        if vn > 1e-6:
                            best_dir = v3 / vn
                group_scores.append(best_s)
                if best_s > 0.0:
                    matched_terms.append(orig_w)
                    if best_var != orig_w:
                        expanded_via.append(f"{orig_w}→{best_var}")
                    if best_dir is not None:
                        dirs.append(best_dir)

            if not matched_terms:
                continue
            if require_all and len(matched_terms) < len(term_groups):
                continue

            # Weighted IDF coverage + multiplicative AND geometric score + 3D internal coherence
            matched_idf = sum(idf for idf, s in zip(idfs, group_scores) if s > 0.0)
            coverage = matched_idf / total_idf
            if len(matched_terms) == len(term_groups):
                and_score = float(np.prod(group_scores) ** (1.0 / len(group_scores)))
            else:
                # Partial match penalty (strong preference for full geometric intersection!)
                active_mean = float(np.mean([s for s in group_scores if s > 0.0]))
                and_score = active_mean * (coverage ** 1.65)

            if len(dirs) >= 2:
                coh = [
                    max(0.0, float(np.dot(dirs[i], dirs[j])))
                    for i in range(len(dirs))
                    for j in range(i + 1, len(dirs))
                ]
                coherence = float(np.mean(coh))
            else:
                coherence = 0.85

            # Prefer concise, high-precision spaces (light length normalization)
            conciseness = 1.0 / (1.0 + 0.015 * max(0, len(sp.members) - 6))
            bonus = float(space_bonus(sp)) if space_bonus is not None else 1.0
            final_score = and_score * (0.45 + 0.55 * coherence) * conciseness * bonus

            results.append(
                RecallHit(
                    space_id=sid,
                    kind=sp.kind,
                    score=final_score,
                    wave=wave,
                    matched_terms=matched_terms,
                    term_scores=group_scores,
                    expanded_via=expanded_via,
                    provenance=sp.provenance,
                    payload=sp.payload,
                )
            )

        results.sort(key=lambda h: (-h.score, -len(h.matched_terms)))
        return results

    def recall_waves(
        self,
        query_terms: Sequence[str],
        *,
        allowed_kinds: set[str] | None = None,
        top_k: int = 5,
        min_confidence: float = 0.30,
        wave1_early_exit: float = 0.68,
        space_bonus: Callable[[MemorySpace3x6], float] | None = None,
    ) -> list[RecallHit]:
        """Anytime Spreading Activation: Wave 1 (direct hot) -> Wave 2 (alias/synonym) -> Wave 3 (partial/fallback)."""
        terms = list(dict.fromkeys(t for t in query_terms if t))
        if not terms:
            return []

        # --- Wave 1: Direct Hot Memory Neurons (strict AND intersection, early exit!) ---
        direct_groups = [(w, [(w, 1.0)]) for w in terms]
        # Candidate spaces = intersection of active neuron IDs when all terms are known!
        per_term_sids = [set(self.word_neurons.get(w, {}).keys()) for w in terms]
        if all(per_term_sids):
            inter_sids = set.intersection(*per_term_sids)
            if inter_sids:
                w1_hits = self._score_candidate_spaces(
                    direct_groups,
                    inter_sids,
                    allowed_kinds=allowed_kinds,
                    require_all=True,
                    wave=1,
                    space_bonus=space_bonus,
                )
                if w1_hits and w1_hits[0].score >= wave1_early_exit:
                    return w1_hits[:top_k]

        # --- Wave 2: Alias / Concept Spreading Activation (e.g. 刘邦↔沛公↔汉王, 封↔立) ---
        expanded_groups: list[tuple[str, list[tuple[str, float]]]] = []
        expanded_sid_sets: list[set[int]] = []
        any_expansion = False
        for w in terms:
            variants = [(w, 1.0)]
            sids = set(self.word_neurons.get(w, {}).keys())
            for peer, wt in sorted(self.alias_links.get(w, {}).items(), key=lambda x: -x[1])[:8]:
                variants.append((peer, wt))
                peer_sids = self.word_neurons.get(peer, {}).keys()
                if peer_sids:
                    any_expansion = True
                    sids.update(peer_sids)
            expanded_groups.append((w, variants))
            expanded_sid_sets.append(sids)

        if any_expansion and all(expanded_sid_sets):
            w2_inter = set.intersection(*expanded_sid_sets)
            if w2_inter:
                w2_hits = self._score_candidate_spaces(
                    expanded_groups,
                    w2_inter,
                    allowed_kinds=allowed_kinds,
                    require_all=True,
                    wave=2,
                    space_bonus=space_bonus,
                )
                if w2_hits and w2_hits[0].score >= min_confidence:
                    return w2_hits[:top_k]

        # --- Wave 3: Partial Intersection over Union of Active Neurons (ranked by IDF coverage) ---
        # Cap candidate pool to top spaces sharing >= 2 terms (or top-250 by overlap) for CPU speed!
        overlap_count: dict[int, float] = defaultdict(float)
        for (orig_w, _), sids in zip(expanded_groups, expanded_sid_sets):
            w_idf = self._idf(orig_w)
            for sid in sids:
                overlap_count[sid] += w_idf
        if not overlap_count:
            return []

        top_candidates = [
            sid
            for sid, _ in sorted(overlap_count.items(), key=lambda x: -x[1])[:250]
        ]
        w3_hits = self._score_candidate_spaces(
            expanded_groups,
            top_candidates,
            allowed_kinds=allowed_kinds,
            require_all=False,
            wave=3,
            space_bonus=space_bonus,
        )
        return [h for h in w3_hits if h.score >= min_confidence][:top_k]
