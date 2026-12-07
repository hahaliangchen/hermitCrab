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
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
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
    """One self-contained local relation memory cluster (starts at 3x6 = 72 bytes, dynamically grows +3D -> 3x9 -> 3x12)."""

    space_id: int
    kind: str  # "fact", "episode", "concept", "alias"
    name: str
    M: np.ndarray  # (3, k_base) base 3x6 matrix
    M_pinv: np.ndarray  # (k_base, 3)
    center: np.ndarray  # unit vector on S^2, shape (3,)
    axis: np.ndarray  # unit rotation axis for SO(3) word order, shape (3,)
    theta: float = 0.24
    members: set[str] = field(default_factory=set)
    member_weights: dict[str, float] = field(default_factory=dict)
    provenance: str = ""
    hit_count: int = 1
    payload: dict[str, Any] = field(default_factory=dict)
    # Gated horizontal +3D extension blocks (each B is (3, 3) = 36 bytes; breaks linear collapse & preserves 0% drift!)
    ext_blocks: list[np.ndarray] = field(default_factory=list)
    ext_pinvs: list[np.ndarray] = field(default_factory=list)
    ext_gate_thresholds: list[float] = field(default_factory=list)

    @property
    def base_dim(self) -> int:
        return int(self.M.shape[1])

    @property
    def in_dim(self) -> int:
        return int(self.M.shape[1]) + 3 * len(self.ext_blocks)

    @property
    def dim_label(self) -> str:
        return f"3x{self.in_dim}"

    @property
    def weight_bytes_f32(self) -> int:
        return (self.M.size + sum(b.size for b in self.ext_blocks)) * 4

    def project_local(self, vec_k: np.ndarray) -> np.ndarray:
        """Project local sparse vector through base 3x6 + gated +3D extensions (0.0000 drift on old 6D vectors!)."""
        base_d = int(self.M.shape[1])
        vlen = int(vec_k.shape[0])
        if vlen >= base_d:
            out = self.M @ vec_k[:base_d]
        else:
            padded = np.zeros(base_d, dtype=np.float64)
            padded[:vlen] = vec_k
            out = self.M @ padded

        if not self.ext_blocks or vlen <= base_d:
            return out

        offset = base_d
        for b_mat, thresh in zip(self.ext_blocks, self.ext_gate_thresholds):
            if vlen <= offset:
                break
            seg = vec_k[offset : offset + 3]
            if seg.shape[0] < 3:
                tmp = np.zeros(3, dtype=np.float64)
                tmp[: seg.shape[0]] = seg
                seg = tmp
            seg_norm = float(np.linalg.norm(seg))
            if seg_norm > thresh:
                # Bounded nonlinear transistor conduction in (0, 1] -> mathematically prevents linear collapse!
                gate = seg_norm / math.sqrt(seg_norm * seg_norm + 0.05)
                out = out + gate * (b_mat @ seg)
            offset += 3
        return out

    def score_local(self, vec_k: np.ndarray, cutoff: float = 0.18) -> float:
        v = self.project_local(vec_k)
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
            v = self.project_local(vk)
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
        self.total_dim_upgrades: int = 0
        # Dynamically discovered & closed-loop-verified SO(3) cross-space bridges (ZERO hardcoding!)
        # (src_sid, dst_sid) -> {"R": np.ndarray(3,3), "anchors": list[str], "hits": int, "loop_verified": bool}
        self.learned_bridges: dict[tuple[int, int], dict[str, Any]] = {}

    @property
    def virtual_dim(self) -> int:
        return sum(sp.in_dim for sp in self.spaces)

    @property
    def total_weight_bytes_f32(self) -> int:
        return sum(sp.weight_bytes_f32 for sp in self.spaces)

    def space_dim_histogram(self) -> dict[str, int]:
        hist: dict[str, int] = defaultdict(int)
        for sp in self.spaces:
            hist[sp.dim_label] += 1
        return dict(sorted(hist.items()))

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

    def grow_space_3d(self, space_id: int, gate_threshold: float = 1e-4) -> int:
        """In-place gated horizontal growth (+3D unit: 3x6 -> 3x9 -> 3x12) with 0.0000 drift on old words!

        Freezes the existing 3x6 base untouched; appends an orthonormal 3x3 control unit gated by
        a physical transistor switch. Existing words keep length-6 vectors (new 3D slice implicitly 0 -> switch OFF!).
        Returns the space's new total input dimension.
        """
        sp = self.spaces[space_id]
        raw3 = self.rng.normal(0.0, 1.0, size=(3, 3))
        q3, _ = np.linalg.qr(raw3)
        if np.linalg.det(q3) < 0:
            q3[:, 2] *= -1.0
        gain = 1.35
        b_mat = q3 * gain
        b_pinv = q3.T / gain  # Exact inverse: b_mat @ b_pinv == I_3!
        sp.ext_blocks.append(b_mat)
        sp.ext_pinvs.append(b_pinv)
        sp.ext_gate_thresholds.append(float(gate_threshold))
        self.total_dim_upgrades += 1
        return sp.in_dim

    @staticmethod
    def _solve_gated_3d_segment(b_pinv: np.ndarray, y_needed: np.ndarray) -> np.ndarray:
        """Closed-form inverse of `gate(||s||) * (B @ s) = y_needed`, where gate(r) = r / sqrt(r^2 + 0.05)."""
        s0 = b_pinv @ y_needed
        n0 = float(np.linalg.norm(s0))
        if n0 < 1e-9:
            return np.zeros(3, dtype=np.float64)
        # Want r^2 / sqrt(r^2 + 0.05) = n0  =>  r^4 - n0^2 r^2 - 0.05 n0^2 = 0
        r2 = 0.5 * (n0 * n0 + math.sqrt(n0**4 + 0.20 * n0 * n0))
        r = math.sqrt(max(r2, 1e-12))
        return s0 * (r / n0)

    def _pad_vec_to(self, vec: np.ndarray, dim: int) -> np.ndarray:
        if vec.shape[0] >= dim:
            return vec[:dim].copy()
        out = np.zeros(dim, dtype=np.float64)
        out[: vec.shape[0]] = vec
        return out

    def add_conflicting_word_via_growth(
        self,
        space_id: int,
        new_word: str,
        target_dir: np.ndarray | None = None,
        *,
        max_in_dim: int = 15,
    ) -> int:
        """Add a word to an existing space via a freshly grown gated +3D block (0.0000 drift on old 3x6 words!)."""
        sp = self.spaces[space_id]
        if sp.in_dim < max_in_dim and (not sp.ext_blocks):
            self.grow_space_3d(space_id)
        elif not sp.ext_blocks:
            self.grow_space_3d(space_id)

        y_target = sp.center if target_dir is None else (target_dir / (float(np.linalg.norm(target_dir)) + 1e-12))
        y_target = y_target * 1.15
        existing = self.word_neurons.get(new_word, {}).get(space_id)
        base_d = sp.base_dim
        if existing is None:
            v_new = np.zeros(sp.in_dim, dtype=np.float64)
            y_needed = y_target
        else:
            v_new = self._pad_vec_to(existing, sp.in_dim)
            y_needed = y_target - sp.project_local(v_new)

        seg = self._solve_gated_3d_segment(sp.ext_pinvs[-1], y_needed)
        offset = base_d + 3 * (len(sp.ext_blocks) - 1)
        v_new[offset : offset + 3] = seg
        self.word_neurons[new_word][space_id] = v_new
        if new_word not in sp.members:
            sp.members.add(new_word)
            self.word_space_freq[new_word] += 1
        return sp.in_dim

    def erase_overlap(
        self,
        space_id: int,
        rival_tokens: Iterable[str],
        *,
        auto_grow: bool = True,
        max_in_dim: int = 15,
    ) -> bool:
        """Auto '找不同/去成分': absorb orthogonal erasure of rival overlap into M_r.

        When the rival overlap rank saturates the base 3x6 null space (too many vectors / conflicts for 3x6
        to manage cleanly), automatically triggers gated horizontal +3D growth (3x6 -> 3x9 -> 3x12):
          - Rival overlap tokens stay strictly 0 in the newly grown 3D block (transistor switch OFF -> score 0.0000!)
          - Distinct tokens of this space receive exact closed-form coordinates in the new gated 3D block!
          - All OTHER spaces in the engine remain 100% untouched (0.0000% forgetting).
        """
        sp = self.spaces[space_id]
        rival_set = set(rival_tokens)
        rivals = [w for w in rival_set if w in sp.members and space_id in self.word_neurons.get(w, {})]
        distinct = [w for w in sp.members if w not in rival_set and space_id in self.word_neurons.get(w, {})]
        if not rivals or not distinct:
            return False

        base_d = sp.base_dim
        r_base = np.stack([self._pad_vec_to(self.word_neurons[w][space_id], base_d) for w in rivals], axis=0)
        p_base = np.stack([self._pad_vec_to(self.word_neurons[w][space_id], base_d) for w in distinct], axis=0)

        u_r, s_r, _ = np.linalg.svd(r_base.T, full_matrices=False)
        true_rank = int(np.sum(s_r > 1e-6))

        # Check whether base 3x6 still has enough null-space headroom without crushing ANY distinct token
        can_fit_in_base = true_rank <= (base_d - 2)
        p_orth_ok = False
        m_cand: np.ndarray | None = None
        if can_fit_in_base and true_rank > 0:
            u_sub = u_r[:, :true_rank]
            p_orth = np.eye(base_d, dtype=np.float64) - u_sub @ u_sub.T
            p_diff = p_orth @ p_base.mean(axis=0)
            p_norm = float(np.linalg.norm(p_diff))
            if p_norm >= 0.25:
                p_unit = p_diff / p_norm
                gain = 1.0 / max(float(np.dot(p_base.mean(axis=0), p_unit)), 0.15)
                m_try = (np.outer(sp.center, p_unit) * gain) @ p_orth
                # Verify EVERY distinct positive token actually survives with crisp score >= 0.65
                min_pos_score = 1.0
                for v_pos in p_base:
                    v3 = m_try @ v_pos
                    vn = float(np.linalg.norm(v3))
                    if vn < 1e-6:
                        sc = 0.0
                    else:
                        sc = (vn / math.sqrt(vn * vn + 0.10)) * max(0.0, float(np.dot(v3 / vn, sp.center)))
                    if sc < min_pos_score:
                        min_pos_score = sc
                if min_pos_score >= 0.65:
                    m_cand = m_try
                    p_orth_ok = True

        # Path 1: Base 3x6 has ample null space -> stay compact 3x6 (72 bytes!)
        if p_orth_ok and m_cand is not None and not sp.ext_blocks:
            sp.M = m_cand
            sp.M_pinv = np.linalg.pinv(sp.M)
            return True

        # Path 2: Base 3x6 is overloaded by V-conflicts!
        if not auto_grow or sp.in_dim >= max_in_dim:
            # Best-effort fallback inside fixed base_d (same as legacy fixed 3x6)
            max_r = min(base_d - 2, true_rank)
            if max_r <= 0:
                return False
            u_sub = u_r[:, :max_r]
            p_orth_fb = np.eye(base_d, dtype=np.float64) - u_sub @ u_sub.T
            p_diff_fb = p_orth_fb @ p_base.mean(axis=0)
            pn = float(np.linalg.norm(p_diff_fb))
            if pn < 1e-5:
                return False
            pu = p_diff_fb / pn
            gain = 1.0 / max(float(np.dot(p_base.mean(axis=0), pu)), 0.15)
            sp.M = (np.outer(sp.center, pu) * gain) @ p_orth_fb
            sp.M_pinv = np.linalg.pinv(sp.M)
            return True

        # --- Dynamic Gated +3D Growth (3x6 -> 3x9 -> 3x12)! ---
        # 1) Erase ALL rival overlap directions across base_d (and any prior ext blocks) cleanly:
        if true_rank >= base_d:
            # Rivals completely span base R^6 -> silence saturated base block; fresh gated +3D block takes over!
            sp.M = np.zeros_like(sp.M)
            sp.M_pinv = np.zeros_like(sp.M_pinv)
        elif true_rank > 0:
            u_sub = u_r[:, :true_rank]
            p_orth_full = np.eye(base_d, dtype=np.float64) - u_sub @ u_sub.T
            sp.M = sp.M @ p_orth_full
            sp.M_pinv = np.linalg.pinv(sp.M)

        # Also silence rival tokens on any previously grown ext blocks so rivals stay strictly 0.0000
        for w in rivals:
            vw = self.word_neurons[w][space_id]
            if vw.shape[0] > base_d:
                vw_clean = vw.copy()
                vw_clean[base_d:] = 0.0
                self.word_neurons[w][space_id] = vw_clean

        # 2) Append a fresh gated 3D control unit (+3D: 3x6 -> 3x9!)
        new_dim = self.grow_space_3d(space_id)
        b_pinv_new = sp.ext_pinvs[-1]
        offset = new_dim - 3

        # 3) Place each distinct token cleanly onto sp.center via the new gated 3D unit
        #    (while rival tokens remain strictly [0, 0, 0] in [offset:offset+3] -> transistor OFF -> 0.0000!)
        for w in distinct:
            vw = self._pad_vec_to(self.word_neurons[w][space_id], new_dim)
            cur_y = sp.project_local(vw)
            w_scale = float(sp.member_weights.get(w, 1.0))
            target_y = sp.center * (1.25 * max(0.5, min(w_scale, 2.0)))
            y_needed = target_y - cur_y
            vw[offset : offset + 3] = self._solve_gated_3d_segment(b_pinv_new, y_needed)
            self.word_neurons[w][space_id] = vw

        return True

    def learn_stream_item(
        self,
        tokens: Sequence[str],
        *,
        kind: str = "fact",
        name: str = "",
        provenance: str = "",
        payload: dict[str, Any] | None = None,
        merge_threshold: float = 0.0,
        rival_tokens: Iterable[str] | None = None,
        auto_grow: bool = True,
        max_in_dim: int = 15,
        crowding_ratio: int = 2,
    ) -> dict[str, Any]:
        """True Real-Time Online Dynamic Learning (1 item at a time, pure CPU, zero epochs, zero PyTorch!).

        - If `merge_threshold > 0` and an existing space of the same `kind` matches above threshold,
          incrementally absorbs unseen tokens into that space (auto-growing 3x6 -> 3x9 -> 3x12 when crowded,
          with 0.0000 drift on existing words!).
        - Otherwise allocates a fresh isolated 3x6 space (0.0000% forgetting on all prior spaces!).
        - If `rival_tokens` is provided, automatically runs '找不同/去成分' with gated 3x6 -> 3x9 growth
          whenever the 3x6 null space is saturated.
        """
        t0 = time.perf_counter()
        uniq = list(dict.fromkeys(t for t in tokens if t))
        if not uniq:
            return {"space_id": -1, "dim_label": "3x6", "ms": 0.0, "merged": False, "upgraded": False}

        upgraded = False
        if merge_threshold > 0.0 and self.spaces:
            hits = self.recall_waves(
                uniq,
                allowed_kinds={kind},
                top_k=1,
                min_confidence=merge_threshold,
                wave1_early_exit=merge_threshold,
            )
            if hits:
                sp_hit = self.spaces[hits[0].space_id]
                dim_before = sp_hit.in_dim
                sp_hit.hit_count += 1
                known_vecs = [
                    self.word_neurons[w][sp_hit.space_id]
                    for w in uniq
                    if sp_hit.space_id in self.word_neurons.get(w, {})
                ]
                y_target = (
                    np.mean([sp_hit.project_local(v) for v in known_vecs], axis=0)
                    if known_vecs
                    else sp_hit.center
                )
                yn = float(np.linalg.norm(y_target))
                y_target = y_target / yn if yn > 1e-6 else sp_hit.center

                unseen = [w for w in uniq if sp_hit.space_id not in self.word_neurons.get(w, {})]
                for w in unseen:
                    # Crowding Trigger: if current 3xK carries too many vectors (> crowding_ratio * in_dim),
                    # freeze old block and grow a fresh gated +3D unit (3x6 -> 3x9 -> 3x12)!
                    if auto_grow and len(sp_hit.members) >= crowding_ratio * sp_hit.in_dim and sp_hit.in_dim < max_in_dim:
                        self.grow_space_3d(sp_hit.space_id)
                    if sp_hit.ext_blocks:
                        self.add_conflicting_word_via_growth(sp_hit.space_id, w, target_dir=y_target, max_in_dim=max_in_dim)
                    else:
                        self.word_neurons[w][sp_hit.space_id] = sp_hit.M_pinv @ y_target
                        sp_hit.members.add(w)
                        self.word_space_freq[w] += 1

                if rival_tokens:
                    self.erase_overlap(sp_hit.space_id, rival_tokens, auto_grow=auto_grow, max_in_dim=max_in_dim)
                upgraded = sp_hit.in_dim > dim_before
                return {
                    "space_id": sp_hit.space_id,
                    "dim_label": sp_hit.dim_label,
                    "ms": (time.perf_counter() - t0) * 1000.0,
                    "merged": True,
                    "upgraded": upgraded,
                    "new_words": len(unseen),
                }

        sp_new = self.add_space(
            kind=kind,
            name=name or f"stream_{len(self.spaces)}",
            tokens=uniq,
            provenance=provenance,
            payload=payload,
        )
        dim_before = sp_new.in_dim
        if auto_grow and len(sp_new.members) > crowding_ratio * sp_new.in_dim and sp_new.in_dim < max_in_dim:
            # Space initialized with many vectors: immediately provision a gated +3D control unit for future disambiguation
            self.grow_space_3d(sp_new.space_id)
        if rival_tokens:
            self.erase_overlap(sp_new.space_id, rival_tokens, auto_grow=auto_grow, max_in_dim=max_in_dim)
        upgraded = sp_new.in_dim > dim_before
        return {
            "space_id": sp_new.space_id,
            "dim_label": sp_new.dim_label,
            "ms": (time.perf_counter() - t0) * 1000.0,
            "merged": False,
            "upgraded": upgraded,
            "new_words": len(uniq),
        }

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
        min_confidence: float = 0.15,
        auto_grow: bool = True,
        crowding_ratio: int = 2,
        max_in_dim: int = 15,
    ) -> tuple[MemorySpace3x6 | None, float]:
        """Dynamic open vocabulary ('已知推未知'): closed-form registration with 0.00% drift & auto 3x6->3x9 growth."""
        t0 = time.perf_counter()
        ctx = [w for w in dict.fromkeys(known_context) if w in self.word_neurons]
        if not ctx:
            return None, (time.perf_counter() - t0) * 1000.0
        hits = self.recall_waves(
            ctx,
            allowed_kinds=allowed_kinds,
            top_k=1,
            min_confidence=min_confidence,
        )
        # If long/noisy context diluted Wave-3 coverage, focus on the top-2 highest-IDF anchor terms (pure statistical IDF!)
        if not hits and len(ctx) > 2:
            top_ctx = sorted(ctx, key=lambda w: -self._idf(w))[:2]
            hits = self.recall_waves(
                top_ctx,
                allowed_kinds=allowed_kinds,
                top_k=1,
                min_confidence=min_confidence,
            )
        if not hits:
            return None, (time.perf_counter() - t0) * 1000.0
        best_sp = self.spaces[hits[0].space_id]
        known_vecs = [
            self.word_neurons[w][best_sp.space_id]
            for w in ctx
            if best_sp.space_id in self.word_neurons.get(w, {})
        ]
        if not known_vecs:
            y_target = best_sp.center
        else:
            y_target = np.mean([best_sp.project_local(v) for v in known_vecs], axis=0)
            yn = float(np.linalg.norm(y_target))
            y_target = y_target / yn if yn > 1e-6 else best_sp.center

        # Crowding trigger: if 3x6 carries too many vectors, freeze base 3x6 & grow gated +3D (3x6 -> 3x9)!
        if auto_grow and len(best_sp.members) >= crowding_ratio * best_sp.in_dim and best_sp.in_dim < max_in_dim:
            self.grow_space_3d(best_sp.space_id)

        # Sparse registration: write ONLY into best_sp.space_id!
        # All previously registered spaces of `new_word` & old words in `best_sp` have 0.0000% drift!
        if best_sp.ext_blocks:
            self.add_conflicting_word_via_growth(best_sp.space_id, new_word, target_dir=y_target, max_in_dim=max_in_dim)
        else:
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

    # ======================================================================
    # Pure-Geometry Zero-Hardcoding Cross-Space Anchor Bridge (SO(3))
    # ======================================================================
    @staticmethod
    def _align_so3_vectors(src_vecs: Sequence[np.ndarray], dst_vecs: Sequence[np.ndarray]) -> np.ndarray:
        """Exact closed-form SO(3) rotation aligning 3D unit vectors from source space -> target space."""
        if len(src_vecs) == 1:
            u = src_vecs[0] / (float(np.linalg.norm(src_vecs[0])) + 1e-12)
            v = dst_vecs[0] / (float(np.linalg.norm(dst_vecs[0])) + 1e-12)
            dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
            if dot > 1.0 - 1e-8:
                return np.eye(3, dtype=np.float64)
            if dot < -1.0 + 1e-8:
                ref = np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
                axis = np.cross(u, ref)
                return rodrigues_so3(axis, math.pi)
            axis = np.cross(u, v)
            return rodrigues_so3(axis, math.acos(dot))

        U = np.stack([x / (float(np.linalg.norm(x)) + 1e-12) for x in src_vecs], axis=1)  # (3, n)
        V = np.stack([y / (float(np.linalg.norm(y)) + 1e-12) for y in dst_vecs], axis=1)  # (3, n)
        H = V @ U.T
        u_s, _, vt_s = np.linalg.svd(H)
        R = u_s @ vt_s
        if np.linalg.det(R) < 0:
            u_s[:, -1] *= -1.0
            R = u_s @ vt_s
        return R

    def _unit_3d_in_space(self, word: str, space_id: int) -> np.ndarray | None:
        vk = self.word_neurons.get(word, {}).get(space_id)
        if vk is None:
            return None
        v3 = self.spaces[space_id].project_local(vk)
        n = float(np.linalg.norm(v3))
        return (v3 / n) if n > 1e-6 else None

    def compute_anchor_bridge_so3(self, src_sid: int, dst_sid: int) -> dict[str, Any] | None:
        """Auto-discover shared anchor word(s) between two isolated spaces and solve exact SO(3) rotation bridge."""
        if src_sid == dst_sid:
            return None
        sp_src = self.spaces[src_sid]
        sp_dst = self.spaces[dst_sid]
        shared = sorted(
            w for w in (sp_src.members & sp_dst.members)
            if sp_src.score_local(self.word_neurons[w][src_sid]) > 0.0
            and sp_dst.score_local(self.word_neurons[w][dst_sid]) > 0.0
        )
        if not shared:
            return None

        src_vecs: list[np.ndarray] = []
        dst_vecs: list[np.ndarray] = []
        valid_anchors: list[str] = []
        for a in shared:
            u = self._unit_3d_in_space(a, src_sid)
            v = self._unit_3d_in_space(a, dst_sid)
            if u is not None and v is not None:
                src_vecs.append(u)
                dst_vecs.append(v)
                valid_anchors.append(a)
        if not valid_anchors:
            return None

        R = self._align_so3_vectors(src_vecs, dst_vecs)
        align_cos = float(np.mean([float(np.dot(R @ u, v)) for u, v in zip(src_vecs, dst_vecs)]))
        anchor_idf = max(self._idf(a) for a in valid_anchors)
        return {
            "src_sid": src_sid,
            "dst_sid": dst_sid,
            "src_name": sp_src.name,
            "dst_name": sp_dst.name,
            "anchors": valid_anchors,
            "R": R,
            "align_cos": align_cos,
            "anchor_idf": anchor_idf,
        }

    def infer_cross_space_relation(
        self,
        query_terms: Sequence[str],
        *,
        max_hops: int = 2,
        crystallize: bool = False,
        max_in_dim: int = 15,
    ) -> list[dict[str, Any]]:
        """Zero-Hardcoding Dynamic Cross-Space Analogy & Transfer Reasoning via Shared Anchor SO(3) Bridges.

        Example: Engine learned Space A {苹果, 手机, iOS} and Space B {苹果, 香蕉, 橘子} (V-conflict separated).
        Query arrives: ["橘子", "手机", "iOS"] — '橘子' was NEVER seen in Space A, ZERO hardcoded bridges!
        Engine auto-discovers shared anchor '苹果' = S_A ∩ S_B, computes SO(3) rotation R_{B->A}, projects
        y_B(橘子) -> y_hat_A(橘子), preserving exact angle to '苹果', and dynamically infers the brand analogy!
        If `crystallize=True`, writes y_hat_A(橘子) via gated +3D growth (3x6 -> 3x9) with 0.0000 drift!
        """
        t0 = time.perf_counter()
        terms = list(dict.fromkeys(t for t in query_terms if t))
        if len(terms) < 2:
            return []

        # Collect top candidate target spaces ranked by IDF overlap with query_terms (keeps O(active) fast at 50k+ spaces!)
        term_sids = {w: set(self.word_neurons.get(w, {}).keys()) for w in terms}
        cand_weights: dict[int, float] = defaultdict(float)
        for w, sids in term_sids.items():
            wi = self._idf(w)
            for sid in sids:
                cand_weights[sid] += wi
        ranked_targets = [sid for sid, _ in sorted(cand_weights.items(), key=lambda x: -x[1])[:80]]

        inferences: list[dict[str, Any]] = []
        for dst_sid in ranked_targets:
            sp_dst = self.spaces[dst_sid]
            present = [
                w for w in terms
                if dst_sid in term_sids[w] and sp_dst.score_local(self.word_neurons[w][dst_sid]) > 0.0
            ]
            missing = [w for w in terms if w not in present and term_sids[w]]
            if not present or not missing:
                continue

            # For each missing term, check O(1) closed-loop-learned SO(3) shortcuts FIRST, then 1-hop / 2-hop bridges!
            transfers: list[dict[str, Any]] = []
            all_bridged = True
            for mw in missing:
                best_tr: dict[str, Any] | None = None
                # Cap source spaces per missing word to top-30 highest-scoring spaces for CPU speed
                mw_sids = sorted(
                    term_sids[mw],
                    key=lambda s: -self.spaces[s].score_local(self.word_neurons[mw][s]),
                )[:30]
                for src_sid in mw_sids:
                    if src_sid == dst_sid:
                        continue
                    u_mw = self._unit_3d_in_space(mw, src_sid)
                    if u_mw is None:
                        continue
                    src_score = self.spaces[src_sid].score_local(self.word_neurons[mw][src_sid])
                    if src_score <= 0.0:
                        continue

                    # 0) O(1) Self-Trained Closed-Loop SO(3) Shortcut Bridge (handles multi-hop leaps instantaneously!)
                    lb = self.learned_bridges.get((src_sid, dst_sid))
                    lb_rev = None if lb is not None else self.learned_bridges.get((dst_sid, src_sid))
                    if lb is not None or lb_rev is not None:
                        R_lb = lb["R"] if lb is not None else lb_rev["R"].T  # Exact SO(3) inverse = transpose!
                        anc_lb = (lb or lb_rev)["anchors"]
                        y_hat = R_lb @ u_mw
                        y_hat /= float(np.linalg.norm(y_hat)) + 1e-12
                        dst_center_cos = max(0.0, float(np.dot(y_hat, sp_dst.center)))
                        # Small confidence boost for closed-loop-verified associations
                        tr_score = src_score * dst_center_cos * 0.98
                        cand = {
                            "word": mw,
                            "hops": 0,  # O(1) consolidated closed-loop shortcut!
                            "via_learned_shortcut": True,
                            "src_sid": src_sid,
                            "src_name": self.spaces[src_sid].name,
                            "dst_sid": dst_sid,
                            "dst_name": sp_dst.name,
                            "bridge_path": [f"{self.spaces[src_sid].name} ==(闭环自训桥:{'→'.join(anc_lb[:4])})==> {sp_dst.name}"],
                            "anchors": list(anc_lb),
                            "projected_3d": y_hat,
                            "dst_center_cos": round(dst_center_cos, 4),
                            "transfer_score": round(tr_score, 4),
                        }
                        if best_tr is None or cand["transfer_score"] > best_tr["transfer_score"]:
                            best_tr = cand
                        continue

                    # 1-hop direct shared-anchor bridge: src_sid -> dst_sid
                    br1 = self.compute_anchor_bridge_so3(src_sid, dst_sid)
                    if br1 is not None:
                        y_hat = br1["R"] @ u_mw
                        y_hat /= float(np.linalg.norm(y_hat)) + 1e-12
                        anchor_w = br1["anchors"][0]
                        y_anc_src = self._unit_3d_in_space(anchor_w, src_sid)
                        y_anc_dst = self._unit_3d_in_space(anchor_w, dst_sid)
                        cos_src = float(np.dot(u_mw, y_anc_src)) if y_anc_src is not None else 0.0
                        cos_dst = float(np.dot(y_hat, y_anc_dst)) if y_anc_dst is not None else 0.0
                        dst_center_cos = max(0.0, float(np.dot(y_hat, sp_dst.center)))
                        # Penalize slightly vs direct membership, reward strong anchor alignment & geometry
                        tr_score = src_score * dst_center_cos * br1["align_cos"]
                        cand = {
                            "word": mw,
                            "hops": 1,
                            "src_sid": src_sid,
                            "src_name": self.spaces[src_sid].name,
                            "dst_sid": dst_sid,
                            "dst_name": sp_dst.name,
                            "bridge_path": [f"{self.spaces[src_sid].name} --({','.join(br1['anchors'][:2])})--> {sp_dst.name}"],
                            "anchors": br1["anchors"],
                            "projected_3d": y_hat,
                            "cos_to_anchor_in_src": round(cos_src, 6),
                            "cos_to_anchor_in_dst": round(cos_dst, 6),
                            "dst_center_cos": round(dst_center_cos, 4),
                            "transfer_score": round(tr_score, 4),
                        }
                        if best_tr is None or cand["transfer_score"] > best_tr["transfer_score"]:
                            best_tr = cand
                    elif max_hops >= 2:
                        # 2-hop bridge: src_sid --(a1)--> mid_sid --(a2)--> dst_sid
                        src_neighbors: set[int] = set()
                        for tok in self.spaces[src_sid].members:
                            src_neighbors.update(self.word_neurons.get(tok, {}).keys())
                        src_neighbors.discard(src_sid)
                        src_neighbors.discard(dst_sid)
                        for mid_sid in src_neighbors:
                            if not (self.spaces[mid_sid].members & sp_dst.members):
                                continue
                            b_a = self.compute_anchor_bridge_so3(src_sid, mid_sid)
                            b_b = self.compute_anchor_bridge_so3(mid_sid, dst_sid)
                            if b_a is None or b_b is None:
                                continue
                            R_comp = b_b["R"] @ b_a["R"]
                            y_hat = R_comp @ u_mw
                            y_hat /= float(np.linalg.norm(y_hat)) + 1e-12
                            dst_center_cos = max(0.0, float(np.dot(y_hat, sp_dst.center)))
                            tr_score = src_score * dst_center_cos * b_a["align_cos"] * b_b["align_cos"] * 0.90
                            cand = {
                                "word": mw,
                                "hops": 2,
                                "src_sid": src_sid,
                                "src_name": self.spaces[src_sid].name,
                                "dst_sid": dst_sid,
                                "dst_name": sp_dst.name,
                                "bridge_path": [
                                    f"{self.spaces[src_sid].name} --({','.join(b_a['anchors'][:2])})--> {self.spaces[mid_sid].name}",
                                    f"{self.spaces[mid_sid].name} --({','.join(b_b['anchors'][:2])})--> {sp_dst.name}",
                                ],
                                "anchors": b_a["anchors"][:2] + b_b["anchors"][:2],
                                "projected_3d": y_hat,
                                "dst_center_cos": round(dst_center_cos, 4),
                                "transfer_score": round(tr_score, 4),
                            }
                            if best_tr is None or cand["transfer_score"] > best_tr["transfer_score"]:
                                best_tr = cand

                if best_tr is None:
                    all_bridged = False
                    break
                transfers.append(best_tr)

            if not all_bridged or not transfers:
                continue

            present_scores = [sp_dst.score_local(self.word_neurons[w][dst_sid]) for w in present]
            all_scores = present_scores + [tr["transfer_score"] for tr in transfers]
            joint_score = float(np.prod(all_scores) ** (1.0 / len(all_scores)))
            inferences.append(
                {
                    "target_space_id": dst_sid,
                    "target_space_name": sp_dst.name,
                    "target_dim": sp_dst.dim_label,
                    "present_terms": present,
                    "bridged_transfers": transfers,
                    "joint_score": round(joint_score, 4),
                    "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            )

        inferences.sort(key=lambda x: (-x["joint_score"], -len(x["present_terms"])))

        if crystallize and inferences:
            top = inferences[0]
            dst_sid = top["target_space_id"]
            for tr in top["bridged_transfers"]:
                self.add_conflicting_word_via_growth(
                    dst_sid,
                    tr["word"],
                    target_dir=tr["projected_3d"],
                    max_in_dim=max_in_dim,
                )
            top["crystallized_dim"] = self.spaces[dst_sid].dim_label

        return inferences

    # ======================================================================
    # Root-Anchored Closed-Loop Daydreaming ("记忆召回在前 · 局部注意力控漂移在后")
    # ======================================================================
    def _build_root_attention_query(
        self, root_word: str, root_sids: set[int]
    ) -> tuple[dict[str, float], dict[str, float], dict[int, float]]:
        """Build:
          1. `q_root`: full Root Query field (for separating true protagonist spaces vs cameo mentions)
          2. `q_halo`: context-halo Query field EXCLUDING `root_word` itself (so valid detour spaces like
             '张良_谋士' or '通鉴_鸿门宴' that don't repeat the literal token '刘邦' still score strong Q·K
             attention, while orthogonal drift spaces like '田光/老子/李世民' stay ~0.000!)
          3. `protagonist_attn`: per-space protagonist alignment score for each space mentioning `root_word`.
        """
        tf_root: dict[str, float] = defaultdict(float)
        for sid in root_sids:
            sp = self.spaces[sid]
            for w in sp.members:
                sc = sp.score_local(self.word_neurons[w][sid])
                if sc > 0.0:
                    tf_root[w] += sc

        q_root: dict[str, float] = {}
        q_halo: dict[str, float] = {}
        for w, freq in tf_root.items():
            w_idf = self._idf(w)
            weight = math.log1p(freq) * w_idf
            q_root[w] = weight * (2.2 if w == root_word else 1.0)
            if w != root_word:
                q_halo[w] = weight

        n_root = math.sqrt(sum(v * v for v in q_root.values())) + 1e-12
        q_root = {w: v / n_root for w, v in q_root.items()}
        n_halo = math.sqrt(sum(v * v for v in q_halo.values())) + 1e-12
        q_halo = {w: v / n_halo for w, v in q_halo.items()}

        protagonist_attn: dict[int, float] = {}
        for sid in root_sids:
            protagonist_attn[sid] = self._qk_space_attention(q_root, sid)
        return q_root, q_halo, protagonist_attn

    def _qk_space_attention(self, q_sparse: dict[str, float], sid: int) -> float:
        """Pure ReLU^2 sparse Q·K cosine attention (ZERO Softmax!) between Query field and space K."""
        sp = self.spaces[sid]
        dot = 0.0
        k_sq = 0.0
        for w in sp.members:
            sc = sp.score_local(self.word_neurons[w][sid])
            if sc <= 0.0:
                continue
            kw = sc * self._idf(w)
            k_sq += kw * kw
            qv = q_sparse.get(w)
            if qv is not None:
                dot += qv * kw
        if k_sq <= 1e-12 or dot <= 0.0:
            return 0.0
        cos = dot / math.sqrt(k_sq)
        return cos  # caller applies ReLU^2 cutoff cleanly

    def daydream_closed_loop(
        self,
        root_word: str,
        *,
        max_steps: int = 8,
        max_detour_steps: int = 2,
        min_bridge_idf: float | None = None,
        min_qk_gravity: float = 0.08,
        consolidate: bool = True,
        beam_width: int = 32,
    ) -> dict[str, Any]:
        """Inverted-Architecture Autonomous Closed-Loop Thinking (FFN/Memory First -> Local ReLU^2 QK Attention Second).

        Organ 1 (Sparse Dynamic Memory) recalls candidate neighbor spaces via shared anchor bridges.
        Organ 2 (Local ReLU^2 QK Attention — ZERO Softmax, ZERO hardcoded entity lists!):
          - Evaluates every candidate hop K_next against the global Root Focus Query Q_root:
              * Orthogonal passerby jumps ("门口->田光", "阐述->老子") have Q·K ≈ 0 -> HARD ZERO CUTOFF!
              * Protagonist attention separates true `root_word` spaces from cameo analogies ("豁达如刘邦" in Li Shimin),
                so cameo analogies may appear as mid-chain detours if bridged, but CANNOT hijack the closed-loop endpoint!
          - Enforces strict non-backtracking closed-loop return to a true protagonist facet of `root_word`.
        """
        t0 = time.perf_counter()
        raw_root_sids = {
            sid for sid, vk in self.word_neurons.get(root_word, {}).items()
            if self.spaces[sid].score_local(vk) > 0.0
        }
        if not raw_root_sids:
            return {"ok": False, "root": root_word, "reason": "root_word not in dynamic memory"}

        # Organ 2: Build global Root Query Q_root, context-halo Query Q_halo, & protagonist attention scores
        q_root, q_halo, root_prot_scores = self._build_root_attention_query(root_word, raw_root_sids)
        # True protagonist spaces of `root_word` (cameo/metaphor mentions with low Q_root alignment stay as detour-only!)
        if len(raw_root_sids) >= 4:
            prot_floor = float(np.percentile(list(root_prot_scores.values()), 25))
            core_root_sids = {sid for sid, sc in root_prot_scores.items() if sc >= prot_floor}
            if not core_root_sids:
                core_root_sids = set(raw_root_sids)
        else:
            core_root_sids = set(raw_root_sids)
        cameo_root_sids = raw_root_sids - core_root_sids

        all_idfs = [self._idf(w) for w in self.word_space_freq] if self.word_space_freq else [1.0]
        idf_floor = float(min_bridge_idf) if min_bridge_idf is not None else float(np.percentile(all_idfs, 15))

        # Cache local QK attention scores: core spaces use Q_root; detour spaces use Q_halo (context halo)!
        qk_cache: dict[int, float] = dict(root_prot_scores)

        def _get_qk_gravity(sid: int) -> float:
            val = qk_cache.get(sid)
            if val is None:
                val = self._qk_space_attention(q_halo, sid)
                qk_cache[sid] = val
            return val

        # Helper: Organ 1 recalls candidate neighbor spaces -> Organ 2 filters & ranks via ReLU^2 QK attention!
        max_generic_df = max(120, len(self.spaces) // 40)

        def _neighbors(sid: int) -> tuple[list[tuple[int, str, float, float, float]], list[dict[str, str]]]:
            sp = self.spaces[sid]
            cand_bridges: dict[int, list[str]] = defaultdict(list)
            for w in sp.members:
                if w != root_word and self.word_space_freq.get(w, 0) > max_generic_df:
                    continue
                if sp.score_local(self.word_neurons[w][sid]) <= 0.0:
                    continue
                postings = self.word_neurons.get(w, ())
                if len(postings) > max_generic_df:
                    # For very high-frequency root_word itself, focus on top core protagonist spaces
                    iter_sids = core_root_sids if w == root_word else list(postings)[:max_generic_df]
                else:
                    iter_sids = postings
                for nsid in iter_sids:
                    if nsid == sid:
                        continue
                    if self.spaces[nsid].score_local(self.word_neurons[w][nsid]) > 0.0:
                        cand_bridges[nsid].append(w)

            kept: list[tuple[int, str, float, float, float]] = []
            pruned_by_attn: list[dict[str, str]] = []
            for nsid, shared_ws in cand_bridges.items():
                # Prefer non-root specific bridge words when available (richer associative leaps than repeating root_word!)
                non_root_ws = [x for x in shared_ws if x != root_word]
                pool_ws = non_root_ws if non_root_ws else shared_ws
                best_w = max(pool_ws, key=lambda x: self._idf(x) * (1.0 + 4.0 * q_halo.get(x, 0.0)))
                best_idf = self._idf(best_w)
                eff_idf = best_idf + 0.35 * (len(shared_ws) - 1)
                if eff_idf < idf_floor and best_w != root_word:
                    continue

                # Organ 2 Local Attention Gate: ReLU^2(Q_halo · K_next) hard zero cutoff!
                qk_cos = _get_qk_gravity(nsid)
                eff_floor = min_qk_gravity * (0.65 if len(shared_ws) >= 2 else 1.0)
                if nsid not in core_root_sids and qk_cos < eff_floor:
                    pruned_by_attn.append(
                        {
                            "blocked_space": self.spaces[nsid].name,
                            "via_bridge": best_w,
                            "from_space": sp.name,
                            "reason": f"局部 QK 注意力截断 (Q_halo·K={qk_cos:.3f} < {eff_floor:.3f}，与「{root_word}」焦点场正交跑偏)",
                        }
                    )
                    continue

                # ReLU^2 sharp attention weight (ZERO Softmax!) + diversity bonus for non-root creative leaps
                attn_w = max(0.0, qk_cos) ** 2
                br = self.compute_anchor_bridge_so3(sid, nsid)
                align = br["align_cos"] if br is not None else 0.5
                kept.append((nsid, best_w, eff_idf, align, attn_w))

            kept.sort(key=lambda x: -((0.15 + x[4]) * x[2] * x[3] * (1.35 if x[1] != root_word else 0.85)))
            return kept[:24], pruned_by_attn

        closed_loops: list[dict[str, Any]] = []
        rejected_drifts: list[dict[str, Any]] = []
        seen_rejects: set[tuple[str, str]] = set()

        # Start strictly from top protagonist spaces of `root_word`
        start_sids = sorted(core_root_sids, key=lambda s: -root_prot_scores.get(s, 0.0))[:20]
        frontier: list[tuple[list[int], list[str], int, set[str], float]] = [
            ([s0], [], 0, set(), 0.0) for s0 in start_sids
        ]

        for step in range(1, max_steps + 1):
            next_frontier: list[tuple[list[int], list[str], int, set[str], float]] = []
            for path, bridges, detour, used_ws, sc in frontier:
                cur = path[-1]
                visited = set(path)
                expanded_any = False
                nbrs, attn_pruned = _neighbors(cur)
                for p_rec in attn_pruned:
                    key_r = (p_rec["via_bridge"], p_rec["blocked_space"])
                    if key_r not in seen_rejects and len(rejected_drifts) < 16:
                        seen_rejects.add(key_r)
                        rejected_drifts.append(p_rec)

                for nsid, b_word, eff_idf, align, attn_w in nbrs:
                    if nsid in visited:
                        continue
                    if b_word != root_word and b_word in used_ws:
                        continue

                    in_core_root = nsid in core_root_sids
                    new_detour = 0 if in_core_root else (detour + 1)
                    if new_detour > max_detour_steps:
                        key_r = (b_word, self.spaces[nsid].name)
                        if key_r not in seen_rejects and len(rejected_drifts) < 16:
                            seen_rejects.add(key_r)
                            rejected_drifts.append(
                                {
                                    "blocked_space": self.spaces[nsid].name,
                                    "via_bridge": b_word,
                                    "from_space": self.spaces[cur].name,
                                    "reason": f"超出根锚点「{root_word}」引力范围 (detour={new_detour} > {max_detour_steps})",
                                }
                            )
                        continue

                    # Attention-weighted hop score: rewards high ReLU^2 Q·K resonance AND diverse associative bridges!
                    bridge_div = 1.35 if b_word != root_word else 0.85
                    hop_gain = eff_idf * align * (0.25 + 4.0 * attn_w) * bridge_div * (1.20 if not in_core_root else 1.0)
                    new_path = path + [nsid]
                    new_bridges = bridges + [b_word]
                    new_used = set(used_ws)
                    if b_word != root_word:
                        new_used.add(b_word)
                    new_sc = sc + hop_gain
                    expanded_any = True

                    # Valid closed loop ONLY when returning to a TRUE protagonist space of `root_word`!
                    if in_core_root and len(new_path) >= 2:
                        detour_count = sum(1 for sid_x in new_path if sid_x not in core_root_sids)
                        mean_qk = float(np.mean([_get_qk_gravity(x) for x in new_path]))
                        loop_score = new_sc + 2.0 * len(new_path) + 1.0 * detour_count + 6.0 * mean_qk
                        closed_loops.append(
                            {
                                "path_sids": new_path,
                                "path_names": [self.spaces[x].name for x in new_path],
                                "bridges": new_bridges,
                                "length": len(new_path),
                                "detour_spaces": [self.spaces[x].name for x in new_path if x not in core_root_sids],
                                "root_facets_covered": sum(1 for x in new_path if x in core_root_sids),
                                "mean_qk_gravity": round(mean_qk, 4),
                                "score": round(loop_score, 3),
                            }
                        )

                    next_frontier.append((new_path, new_bridges, new_detour, new_used, new_sc))

                if not expanded_any and cur not in core_root_sids:
                    key_r = (bridges[-1] if bridges else "", self.spaces[cur].name)
                    if key_r not in seen_rejects and len(rejected_drifts) < 16:
                        seen_rejects.add(key_r)
                        rejected_drifts.append(
                            {
                                "blocked_space": self.spaces[cur].name,
                                "via_bridge": bridges[-1] if bridges else "",
                                "from_space": self.spaces[path[-2]].name if len(path) >= 2 else "",
                                "reason": f"开环漂移死路：无法通过有效锚点闭环回到「{root_word}」主角空间",
                            }
                        )

            if not next_frontier:
                break
            next_frontier.sort(key=lambda item: (-item[4], item[2]))
            frontier = next_frontier[:beam_width]

        closed_loops.sort(key=lambda c: (-c["length"], -c["score"]))
        best_loop = closed_loops[0] if closed_loops else None

        # Self-Training Consolidation: only learn shortcuts from VERIFIED closed loops!
        consolidated_bridges: list[str] = []
        if consolidate and best_loop is not None:
            p_sids = best_loop["path_sids"]
            for i in range(len(p_sids) - 1):
                s_a, s_b = p_sids[i], p_sids[i + 1]
                br = self.compute_anchor_bridge_so3(s_a, s_b)
                if br is not None:
                    key = (s_a, s_b)
                    prev_hits = self.learned_bridges.get(key, {}).get("hits", 0)
                    self.learned_bridges[key] = {
                        "R": br["R"],
                        "anchors": br["anchors"],
                        "hits": prev_hits + 1,
                        "loop_verified": True,
                    }
            closing_root_sid = p_sids[-1]
            for idx, mid_sid in enumerate(p_sids):
                if mid_sid in core_root_sids:
                    continue
                R_acc = np.eye(3, dtype=np.float64)
                ok = True
                for j in range(idx, len(p_sids) - 1):
                    br_j = self.compute_anchor_bridge_so3(p_sids[j], p_sids[j + 1])
                    if br_j is None:
                        ok = False
                        break
                    R_acc = br_j["R"] @ R_acc
                if ok:
                    key = (mid_sid, closing_root_sid)
                    prev_hits = self.learned_bridges.get(key, {}).get("hits", 0)
                    self.learned_bridges[key] = {
                        "R": R_acc,
                        "anchors": best_loop["bridges"][idx:],
                        "hits": prev_hits + 1,
                        "loop_verified": True,
                    }
                    consolidated_bridges.append(
                        f"{self.spaces[mid_sid].name} ==> {self.spaces[closing_root_sid].name} (via {'→'.join(best_loop['bridges'][idx:])})"
                    )

        return {
            "ok": best_loop is not None,
            "root": root_word,
            "root_space_count": len(core_root_sids),
            "cameo_space_count": len(cameo_root_sids),
            "closed_loop_count": len(closed_loops),
            "best_loop": best_loop,
            "rejected_drifts": rejected_drifts[:6],
            "consolidated_shortcuts": consolidated_bridges,
            "ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ======================================================================
    # Self-Encoding Sparse Multi-Space 3D Vectorizer (Model -> External RAG)
    # ======================================================================
    def _local_qk_alignment(self, tokens: Sequence[str], space_id: int) -> float:
        """Organ-2 zero-Softmax ReLU^2 local QK alignment between token set and a concept space."""
        sp = self.spaces[space_id]
        q_idf = {w: self._idf(w) for w in dict.fromkeys(tokens) if w in self.word_neurons}
        if not q_idf:
            return 0.0
        q_norm = math.sqrt(sum(v * v for v in q_idf.values())) + 1e-12
        dot = 0.0
        k_sq = 0.0
        for w in sp.members:
            sc = sp.score_local(self.word_neurons[w][space_id])
            if sc <= 0.0:
                continue
            kw = sc * self._idf(w)
            k_sq += kw * kw
            if w in q_idf:
                dot += (q_idf[w] / q_norm) * kw
        if k_sq <= 1e-12 or dot <= 0.0:
            return 0.0
        return float((dot / math.sqrt(k_sq)) ** 2)

    def encode_concept_signature(
        self,
        tokens: Sequence[str],
        *,
        top_k: int = 6,
        min_confidence: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Encode any document/query into a sparse white-box multi-space 3D coordinate signature.

        Each active entry specifies:
          - `space_id`: which distilled concept space (3x6 -> 3x9 -> 3x12) fired
          - `weight`: L2-normalized importance weight across active spaces
          - `qk_share`: Organ-2 ReLU^2 local attention focus
          - `y3d`: exact unit 3D direction vector inside that space's 3D semantic sphere
        """
        uniq = [w for w in dict.fromkeys(tokens) if w in self.word_neurons]
        if not uniq or not self.spaces:
            return []

        hits = self.recall_waves(
            uniq,
            top_k=max(top_k * 2, 12),
            min_confidence=min_confidence,
            wave1_early_exit=1.5,  # Collect full multi-space concept profile, never truncate at 1 space
        )
        if not hits:
            return []

        raw_coords: list[dict[str, Any]] = []
        for h in hits:
            sp = self.spaces[h.space_id]
            y_acc = np.zeros(3, dtype=np.float64)
            w_acc = 0.0
            for w in uniq:
                vk = self.word_neurons.get(w, {}).get(h.space_id)
                if vk is None:
                    continue
                sc = sp.score_local(vk)
                if sc <= 0.0:
                    continue
                v3 = sp.project_local(vk)
                vn = float(np.linalg.norm(v3))
                if vn > 1e-6:
                    wt = sc * self._idf(w)
                    y_acc += (v3 / vn) * wt
                    w_acc += wt
            if w_acc <= 1e-9 or float(np.linalg.norm(y_acc)) <= 1e-6:
                y_unit = sp.center.copy()
            else:
                y_unit = y_acc / float(np.linalg.norm(y_acc))

            qk = self._local_qk_alignment(uniq, h.space_id)
            raw_w = float(h.score * (0.35 + 2.0 * qk))
            raw_coords.append(
                {
                    "space_id": h.space_id,
                    "space_name": sp.name,
                    "raw_weight": raw_w,
                    "qk_share": round(qk, 4),
                    "y3d": y_unit,
                    "source": "direct",
                }
            )

        raw_coords.sort(key=lambda c: -c["raw_weight"])
        selected = raw_coords[:top_k]
        norm_w = math.sqrt(sum(c["raw_weight"] ** 2 for c in selected)) + 1e-12
        for c in selected:
            c["weight"] = round(c["raw_weight"] / norm_w, 6)
            del c["raw_weight"]
        return selected

    def encode_query_with_reasoning(
        self,
        query_terms: Sequence[str],
        *,
        top_k: int = 6,
        use_so3_bridge: bool = True,
        use_closed_loop: bool = False,
        max_bridge_hops: int = 1,
    ) -> dict[str, Any]:
        """Intelligence-First Query Vector Synthesis:
        1) Direct concept-space encoding (Organ 1 + Organ 2)
        2) Optional zero-hardcoding SO(3) cross-space transfer injecting reasoned target 3D coords
        3) Optional Organ-2 closed-loop daydreaming injecting verified multi-angle coords
        """
        uniq = [w for w in dict.fromkeys(query_terms) if w in self.word_neurons]
        coords = self.encode_concept_signature(uniq, top_k=top_k, min_confidence=0.05)
        coord_map: dict[int, dict[str, Any]] = {c["space_id"]: dict(c) for c in coords}
        bridge_notes: list[str] = []
        loop_info: dict[str, Any] | None = None

        # 2) SO(3) Cross-Space Bridge Reasoning -> synthesize target 3D coordinate in a space never co-seen with query!
        if use_so3_bridge and len(uniq) >= 2:
            infs = self.infer_cross_space_relation(uniq, max_hops=max_bridge_hops, crystallize=False)
            n_sp = max(len(self.spaces), 1)
            max_anc_df = max(25, n_sp // 400) if n_sp > 200 else n_sp
            for inf in infs[:2]:
                tr = inf["bridged_transfers"][0]
                ancs = [a for a in tr["anchors"] if self.word_space_freq.get(a, n_sp) <= max_anc_df]
                if not ancs or inf["joint_score"] < 0.45:
                    continue
                dst_sid = inf["target_space_id"]
                y_hat = np.asarray(tr["projected_3d"], dtype=np.float64)
                y_hat /= float(np.linalg.norm(y_hat)) + 1e-12
                bridge_w = float(inf["joint_score"]) * 0.95
                if dst_sid not in coord_map or bridge_w > coord_map[dst_sid]["weight"]:
                    coord_map[dst_sid] = {
                        "space_id": dst_sid,
                        "space_name": self.spaces[dst_sid].name,
                        "weight": bridge_w,
                        "qk_share": round(float(tr["dst_center_cos"]), 4),
                        "y3d": y_hat,
                        "source": "so3_bridge",
                    }
                bridge_notes.append(tr["bridge_path"][0])

        # 3) Organ-2 Closed-Loop Thinking -> inject verified multi-angle coordinates around root anchor
        if use_closed_loop and uniq:
            root_w = max(uniq, key=lambda w: self._idf(w))
            dd = self.daydream_closed_loop(root_w, max_steps=6, max_detour_steps=2, consolidate=True)
            if dd["ok"] and dd["best_loop"]:
                loop_info = dd["best_loop"]
                for sid in dd["best_loop"]["path_sids"]:
                    if sid not in coord_map:
                        sp = self.spaces[sid]
                        y_r = self._unit_3d_in_space(root_w, sid)
                        coord_map[sid] = {
                            "space_id": sid,
                            "space_name": sp.name,
                            "weight": 0.42,
                            "qk_share": 0.50,
                            "y3d": y_r if y_r is not None else sp.center.copy(),
                            "source": "closed_loop",
                        }

        merged = sorted(coord_map.values(), key=lambda c: -c["weight"])[: max(top_k + 2, 8)]
        norm_w = math.sqrt(sum(c["weight"] ** 2 for c in merged)) + 1e-12
        for c in merged:
            c["weight"] = round(c["weight"] / norm_w, 6)
        return {
            "coords": merged,
            "bridge_notes": bridge_notes,
            "loop_info": loop_info,
        }

    # ======================================================================
    # Persistence (Save / Load for Real Continual CPU Brain)
    # ======================================================================
    def summary_stats(self) -> dict[str, Any]:
        return {
            "spaces": len(self.spaces),
            "vocab_size": self.vocab_size,
            "virtual_dim": self.virtual_dim,
            "weight_kb_f32": round(self.total_weight_bytes_f32 / 1024.0, 2),
            "dim_histogram": self.space_dim_histogram(),
            "total_dim_upgrades": self.total_dim_upgrades,
            "learned_closed_loop_bridges": len(self.learned_bridges),
        }

    def save(self, path: str | Path) -> Path:
        """Persist the entire dynamic 3x6->3x9 brain (spaces, sparse neurons, learned bridges) to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": "dynamic_3x6_to_3x9_v2",
            "k": self.k,
            "spaces": self.spaces,
            "word_neurons": dict(self.word_neurons),
            "alias_links": {k: dict(v) for k, v in self.alias_links.items()},
            "word_space_freq": dict(self.word_space_freq),
            "total_dim_upgrades": self.total_dim_upgrades,
            "learned_bridges": self.learned_bridges,
        }
        with p.open("wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @classmethod
    def load(cls, path: str | Path, seed: int = 42) -> "Dynamic3x6Engine":
        """Reload a persisted dynamic brain instantaneously on pure CPU for continual online learning."""
        p = Path(path)
        with p.open("rb") as f:
            state = pickle.load(f)
        eng = cls(k_slice=int(state.get("k", 6)), seed=seed)
        eng.spaces = state["spaces"]
        eng.word_neurons = defaultdict(dict, state["word_neurons"])
        eng.alias_links = defaultdict(dict, {k: dict(v) for k, v in state.get("alias_links", {}).items()})
        eng.word_space_freq = defaultdict(int, state["word_space_freq"])
        eng.total_dim_upgrades = int(state.get("total_dim_upgrades", 0))
        eng.learned_bridges = dict(state.get("learned_bridges", {}))
        return eng
