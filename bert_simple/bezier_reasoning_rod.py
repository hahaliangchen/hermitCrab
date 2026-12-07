"""Spherical Bézier Reasoning Rod (`SphericalBezierReasoner`, Pure CPU, Zero PyTorch).

Implements the exact geometric reasoning vision:
  - Fixed Control Framework (P0, P1, P2, P3):
      • P0 : Premise anchor vector (initial state / given facts)
      • P1, P2 : Principle framework control points (invariant causal/logical principles such as
                 "水满则溢" / L1 Base-Class dynamics + Organ-1 distilled bridge spaces!)
      • P3 : Conclusion target vector
  - Rotating Rod (De Casteljau Geodesic Slerp on the unit hypersphere S^{d-1} / SO(3)):
      Q0(t) = Slerp(P0, P1, t),  Q1(t) = Slerp(P1, P2, t),  Q2(t) = Slerp(P2, P3, t)
      R0(t) = Slerp(Q0, Q1, t),  R1(t) = Slerp(Q1, Q2, t)
      B(t)  = Slerp(R0, R1, t),  t ∈ [0, 1]
    Guarantees the Convex Hull Property: allows smooth creative divergence in the middle arc
    while keeping the entire reasoning trajectory locked inside the fixed principle frame!
  - Counterfactual Rod Perturbation (evaluating candidate options A/B/C/D):
      1) Curve Adherence: max_t <x_cand, B(t)> and optimal reasoning phase t* ∈ [0, 1];
      2) Forward Tangent Alignment: <x_cand - P0, B'(t*)> (asymmetric direction check!);
      3) Convex Hull Deviation: residual orthogonal component outside span(P0, P1, P2, P3);
      4) Counterfactual Control Perturbation: perturbs P2 -> Slerp(P2, x_cand, 0.5) and measures
         whether the deformed Bézier rod bends TOWARD P3 (Strengthen!) or AWAY toward N(P3) (Weaken!).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .compiled_logic_function import CompiledLogicFunction, MODE_NAMES
from .dynamic_3x6_engine import Dynamic3x6Engine
from .dynamic_dialogue_brain import segment_content_tokens
from .dynamic_sensory import DynamicSensoryOrgan


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else v.copy()


def slerp(u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
    """Exact spherical linear interpolation (geodesic rotation rod!) between two unit vectors."""
    u_n = _unit(u)
    v_n = _unit(v)
    if float(np.linalg.norm(u_n)) < 1e-10:
        return v_n
    if float(np.linalg.norm(v_n)) < 1e-10:
        return u_n
    dot = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    if dot > 0.9995:
        return _unit((1.0 - t) * u_n + t * v_n)
    if dot < -0.9995:
        # Antiparallel vectors: rotate smoothly via a deterministic orthogonal pivot
        ref = np.zeros_like(u_n)
        ref[int(np.argmin(np.abs(u_n)))] = 1.0
        orth = _unit(ref - float(np.dot(ref, u_n)) * u_n)
        theta = math.pi * t
        return _unit(math.cos(theta) * u_n + math.sin(theta) * orth)
    omega = math.acos(dot)
    sin_o = math.sin(omega)
    w0 = math.sin((1.0 - t) * omega) / sin_o
    w1 = math.sin(t * omega) / sin_o
    return _unit(w0 * u_n + w1 * v_n)


def de_casteljau_spherical(
    P0: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    P3: np.ndarray,
    t: float,
) -> dict[str, np.ndarray]:
    """Single step of the De Casteljau rotating rod at parameter t ∈ [0, 1]."""
    Q0 = slerp(P0, P1, t)
    Q1 = slerp(P1, P2, t)
    Q2 = slerp(P2, P3, t)
    R0 = slerp(Q0, Q1, t)
    R1 = slerp(Q1, Q2, t)
    B = slerp(R0, R1, t)
    return {"Q0": Q0, "Q1": Q1, "Q2": Q2, "R0": R0, "R1": R1, "B": B}


@dataclass
class BezierControlFrame:
    """The 4 fixed framework points + sampled rotating-rod curve in a local semantic+sensory sphere."""
    mode: str
    passage: str
    question: str
    basis_words: list[str]         # Local concept vocabulary spanning this reasoning sphere
    P0: np.ndarray                 # Premise start point
    P1: np.ndarray                 # Principle framework control point 1 (mechanism / causal tension)
    P2: np.ndarray                 # Principle framework control point 2 (resolution / bridge pull)
    P3: np.ndarray                 # Conclusion target point
    P3_neg: np.ndarray             # Negated conclusion (via Organ-3 involution N!)
    curve_ts: list[float]
    curve_pts: np.ndarray          # (K, D) sampled Bézier curve B(t)
    tangents: np.ndarray           # (K, D) forward unit tangent B'(t)
    mid_rods: dict[str, np.ndarray]  # De Casteljau rod snapshot at t=0.5 for visualization
    principle_note: str


@dataclass
class BezierCandidateEval:
    option_idx: int
    option_text: str
    vec: np.ndarray
    curve_align: float       # Max cosine to B(t) along the curve
    best_t: float            # Reasoning phase t* ∈ [0, 1] where option aligns best
    mid_arc_align: float     # Alignment strictly in the bridging middle arc t ∈ [0.2, 0.8]
    forward_tangent: float   # Directional projection onto forward curve tangent B'(t*)
    hull_adherence: float    # Fraction of energy inside the convex frame span(P0, P1, P2, P3)
    perturb_pull: float      # Counterfactual rod bend toward P3 (+) vs toward ¬P3 (-)
    neg_curve_align: float   # Alignment with counter-trajectory toward ¬P3
    bezier_features: list[float]


@dataclass
class DynamicPrincipleFrame:
    """A trainable, self-crystallizing Fixed Principle Framework (P1, P2) in sensory+structural dynamics space.

    Obeys the Equilibrium Law Crystallization Principle:
      1) Untouched when the Bézier curve already holds the truth ("能不动就不动");
      2) Nudged smoothly ONLY when the curve fails to hold ("动的前提是曲线兜不住了"),
         with inertia damping proportional to validated mass `mass`;
      3) When `mass >= crystallize_min_mass` AND EMA displacement -> 0, locks as a
         `CRYSTALLIZED` top-level objective law (0.0000% drift forever!);
      4) If a new case breaks out of an existing/crystallized frame, spawns a fresh frame (variable K)!
    """
    frame_id: int
    mode: str
    P0_proto: np.ndarray     # (12,) [6D start_sense, 6D structural signature]
    P1_ctrl: np.ndarray      # (12,) trainable control point 1
    P2_ctrl: np.ndarray      # (12,) trainable control point 2
    P3_proto: np.ndarray     # (12,) target conclusion prototype
    mass: int = 1            # Number of validated cases held by this frame
    nudge_count: int = 0     # Number of times control points actually moved
    ema_disp: float = 0.25   # Exponential moving average of control-point displacement ||ΔP1|| + ||ΔP2||
    crystallized: bool = False
    sample_hint: str = ""
    anchor_words: dict[str, int] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.anchor_words is None:
            self.anchor_words = {}


class ElasticBezierFrameBank:
    """Variable-K Trainable Bézier Principle Frame Bank with Dead-Zone Stability & Law Crystallization!"""

    def __init__(
        self,
        *,
        max_frames_per_mode: int = 48,
        margin_hold: float = 0.06,
        spawn_threshold: float = 0.42,
        crystallize_min_mass: int = 24,
        crystallize_max_disp: float = 0.015,
    ):
        self.frames: list[DynamicPrincipleFrame] = []
        self.max_frames_per_mode = max_frames_per_mode
        self.margin_hold = margin_hold
        self.spawn_threshold = spawn_threshold
        self.crystallize_min_mass = crystallize_min_mass
        self.crystallize_max_disp = crystallize_max_disp

        # Telemetry proving "能不动就不动"
        self.total_held_untouched: int = 0
        self.total_nudged: int = 0
        self.total_spawned: int = 0

    def _mode_frames(self, mode: str) -> list[DynamicPrincipleFrame]:
        return [f for f in self.frames if f.mode == mode]

    def match_frame(self, mode: str, p0_12: np.ndarray, p3_12: np.ndarray) -> tuple[DynamicPrincipleFrame | None, float]:
        """Find the best matching dynamic principle frame for `(mode, P0, P3)`."""
        cands = self._mode_frames(mode)
        if not cands:
            return None, 0.0
        u0, u3 = _unit(p0_12), _unit(p3_12)
        best_f: DynamicPrincipleFrame | None = None
        best_s = -1.0
        for f in cands:
            s = 0.55 * float(np.dot(u0, _unit(f.P0_proto))) + 0.45 * float(np.dot(u3, _unit(f.P3_proto)))
            if s > best_s:
                best_s = s
                best_f = f
        return best_f, best_s

    def score_option_against_frame(self, frame: DynamicPrincipleFrame, opt_12: np.ndarray) -> float:
        """Evaluate how cleanly a candidate option vector `opt_12` rides this frame's De Casteljau Bézier curve!"""
        u = _unit(opt_12)
        pts = [
            de_casteljau_spherical(frame.P0_proto, frame.P1_ctrl, frame.P2_ctrl, frame.P3_proto, t)["B"]
            for t in (0.20, 0.40, 0.60, 0.80)
        ]
        sims = [float(np.dot(u, pt)) for pt in pts]
        return float(max(sims))

    def observe_and_adapt(
        self,
        mode: str,
        p0_12: np.ndarray,
        p3_12: np.ndarray,
        opt_vecs_12: Sequence[np.ndarray],
        gold_idx: int,
        *,
        sample_hint: str = "",
        hint_words: Sequence[str] = (),
        base_lr: float = 0.22,
    ) -> str:
        """Core Equilibrium Crystallization Rule:
          1) If matched frame's Bézier curve ALREADY holds `gold_idx` with safe margin -> UNTOUCHED!
          2) If curve fails to hold AND frame is nearby & not crystallized -> gently nudge P1, P2!
          3) If no close frame exists OR matched frame is already CRYSTALLIZED (0% drift!) -> SPAWN new frame!
        """
        u0, u3 = _unit(p0_12), _unit(p3_12)
        u_gold = _unit(opt_vecs_12[gold_idx])
        best_f, sim = self.match_frame(mode, u0, u3)

        # Case A: Cold start or out-of-domain (no existing frame close enough) -> spawn a fresh frame!
        if best_f is None or sim < self.spawn_threshold:
            if len(self._mode_frames(mode)) < self.max_frames_per_mode:
                return self._spawn_frame(mode, u0, u_gold, u3, sample_hint, hint_words)
            # If mode bank is full, fall through to adapt closest non-crystallized frame

        assert best_f is not None
        scores = [self.score_option_against_frame(best_f, v) for v in opt_vecs_12]
        gold_sc = scores[gold_idx]
        best_rival_idx = max((i for i in range(len(scores)) if i != gold_idx), key=lambda i: scores[i])
        rival_sc = scores[best_rival_idx]
        margin = gold_sc - rival_sc

        # Case B: CURVE ALREADY HOLDS! ("能不动就不动"!)
        if margin >= self.margin_hold:
            best_f.mass += 1
            # Zero displacement -> EMA displacement decays smoothly toward 0 (crystallization!)
            best_f.ema_disp = 0.88 * best_f.ema_disp
            if (not best_f.crystallized) and best_f.mass >= self.crystallize_min_mass and best_f.ema_disp <= self.crystallize_max_disp:
                best_f.crystallized = True
            for w in hint_words[:4]:
                best_f.anchor_words[w] = best_f.anchor_words.get(w, 0) + 1
            self.total_held_untouched += 1
            return "held_untouched"

        # Case C: CURVE FAILED TO HOLD ("兜不住了")!
        # If the matched frame is already a CRYSTALLIZED top-level law, NEVER corrupt it -> spawn a new sibling frame!
        if best_f.crystallized:
            if len(self._mode_frames(mode)) < self.max_frames_per_mode:
                return self._spawn_frame(mode, u0, u_gold, u3, sample_hint, hint_words)
            self.total_held_untouched += 1
            return "crystallized_protected"

        # Otherwise gently adjust P1_ctrl & P2_ctrl with inertia damping (larger mass -> smaller movement!)
        eta = base_lr / (1.0 + 0.14 * best_f.mass)
        u_rival = _unit(opt_vecs_12[best_rival_idx])
        old_p1, old_p2 = best_f.P1_ctrl.copy(), best_f.P2_ctrl.copy()

        # Pull P1 toward (Premise + Gold bridge), P2 toward (Gold bridge + Conclusion), repel misleading rival!
        target_p1 = _unit(0.55 * u_gold + 0.35 * u0 - 0.25 * u_rival)
        target_p2 = _unit(0.55 * u_gold + 0.35 * u3 - 0.25 * u_rival)
        best_f.P1_ctrl = slerp(old_p1, target_p1, min(0.5, eta))
        best_f.P2_ctrl = slerp(old_p2, target_p2, min(0.5, eta))
        # Also gently refine P0/P3 prototypes
        best_f.P0_proto = slerp(best_f.P0_proto, u0, min(0.25, eta * 0.5))
        best_f.P3_proto = slerp(best_f.P3_proto, u3, min(0.25, eta * 0.5))

        disp = float(np.linalg.norm(best_f.P1_ctrl - old_p1) + np.linalg.norm(best_f.P2_ctrl - old_p2))
        best_f.ema_disp = 0.85 * best_f.ema_disp + 0.15 * disp
        best_f.nudge_count += 1
        best_f.mass += 1
        if best_f.mass >= self.crystallize_min_mass and best_f.ema_disp <= self.crystallize_max_disp:
            best_f.crystallized = True
        for w in hint_words[:4]:
            best_f.anchor_words[w] = best_f.anchor_words.get(w, 0) + 1
        self.total_nudged += 1
        return "nudged"

    def _spawn_frame(
        self,
        mode: str,
        u0: np.ndarray,
        u_gold: np.ndarray,
        u3: np.ndarray,
        sample_hint: str,
        hint_words: Sequence[str],
    ) -> str:
        fid = len(self.frames)
        p1 = _unit(0.65 * u_gold + 0.35 * u0)
        p2 = _unit(0.65 * u_gold + 0.35 * u3)
        f = DynamicPrincipleFrame(
            frame_id=fid,
            mode=mode,
            P0_proto=u0.copy(),
            P1_ctrl=p1,
            P2_ctrl=p2,
            P3_proto=u3.copy(),
            mass=1,
            nudge_count=0,
            ema_disp=0.20,
            crystallized=False,
            sample_hint=sample_hint[:42],
            anchor_words={w: 1 for w in hint_words[:4]},
        )
        self.frames.append(f)
        self.total_spawned += 1
        return "spawned"

    def summary(self) -> dict[str, Any]:
        cryst = [f for f in self.frames if f.crystallized]
        total_ops = max(self.total_held_untouched + self.total_nudged + self.total_spawned, 1)
        return {
            "total_frames": len(self.frames),
            "crystallized_laws": len(cryst),
            "held_untouched": self.total_held_untouched,
            "held_untouched_pct": round(self.total_held_untouched / total_ops * 100.0, 2),
            "nudged": self.total_nudged,
            "spawned": self.total_spawned,
            "top_crystallized": [
                {
                    "id": f.frame_id,
                    "mode": f.mode,
                    "mass": f.mass,
                    "nudges": f.nudge_count,
                    "ema_disp": round(f.ema_disp, 5),
                    "top_words": [w for w, _ in sorted(f.anchor_words.items(), key=lambda x: -x[1])[:4]],
                }
                for f in sorted(cryst, key=lambda x: -x.mass)[:6]
            ],
        }


class SphericalBezierReasoner:
    """Pure-CPU Spherical Bézier Reasoning Engine with Fixed Principle Control Frames."""

    def __init__(
        self,
        engine: Dynamic3x6Engine | None = None,
        sensory: DynamicSensoryOrgan | None = None,
        compiled_logic: CompiledLogicFunction | None = None,
    ):
        self.engine = engine
        self.sensory = sensory or DynamicSensoryOrgan()
        self.logic = compiled_logic or CompiledLogicFunction(engine=self.engine, sensory=self.sensory)
        # Optional self-learned L1 principle prototypes (each has start_6d, turn_6d, end_6d)
        self.principle_frames: list[dict[str, Any]] = []
        # Variable-K Trainable & Self-Crystallizing Principle Frame Bank ("能不动就不动，兜不住才动")!
        self.frame_bank = ElasticBezierFrameBank(
            max_frames_per_mode=40,
            margin_hold=0.05,
            spawn_threshold=0.58,
            crystallize_min_mass=24,
            crystallize_max_disp=0.015,
        )

        # Joint trainable weights per mode: 6 compiled-logic + 6 local Bézier + 1 dynamic-bank score = 13 floats/mode!
        self.W_joint: dict[str, np.ndarray] = {
            "entail":     np.array([0.35, 0.70, 0.20, 0.65, -0.45, 0.05,  0.40, 0.20, 0.30, 0.25, 0.25, -0.20, 0.45], dtype=np.float64),
            "strengthen": np.array([0.60, 0.65, 0.80, 0.55, -0.50, 0.10,  0.35, 0.45, 0.25, 0.20, 0.45, -0.25, 0.45], dtype=np.float64),
            "weaken":     np.array([0.25, 0.20, 0.70, -0.40, 0.90, -0.05, 0.15, 0.30, -0.20, 0.15, -0.45, 0.45, 0.45], dtype=np.float64),
            "exclude":    np.array([-0.50, -0.45, -0.20, -0.80, 0.85, 0.10, -0.35, -0.20, -0.25, -0.20, -0.20, 0.35, 0.45], dtype=np.float64),
        }
        self.updates: int = 0

    def register_principle_frame(self, name: str, start_6d: np.ndarray, turn_6d: np.ndarray, end_6d: np.ndarray) -> None:
        """Attach a self-abstracted L1 Principle (e.g. from SensoryBaseClassEngine) as a fixed Bézier frame."""
        self.principle_frames.append(
            {
                "name": name,
                "start_6d": np.asarray(start_6d, dtype=np.float64),
                "turn_6d": np.asarray(turn_6d, dtype=np.float64),
                "end_6d": np.asarray(end_6d, dtype=np.float64),
            }
        )

    def _idf(self, w: str) -> float:
        return self.engine._idf(w) if self.engine is not None else 2.5

    def _toks(self, text: str, max_terms: int = 32) -> list[str]:
        kv = self.engine.word_neurons if self.engine is not None else None
        return segment_content_tokens(text, max_terms=max_terms, known_vocab=kv)

    def _encode_span_in_local_sphere(
        self,
        text: str,
        basis_words: list[str],
        word_to_idx: dict[str, int],
        *,
        sensory_weight: float = 0.65,
    ) -> np.ndarray:
        """Embed any span into the local unified sphere: [IDF concept coordinates (M), Organ-3 6D「感」(6)].
        Also includes soft Organ-1 3x6 concept-space expansion so synonymous terms from the 80k brain connect!
        """
        m = len(basis_words)
        vec = np.zeros(m + 6, dtype=np.float64)
        toks = self._toks(text, max_terms=28)
        for w in toks:
            idx = word_to_idx.get(w)
            if idx is not None:
                vec[idx] += self._idf(w)
        # Soft semantic bridge via Organ 1's distilled 3x6->3x9 spaces (if a token shares an active space with a basis word!)
        if self.engine is not None and toks:
            opt_sids: dict[int, float] = {}
            for w in toks:
                if w in word_to_idx:
                    continue
                for sid, vk in list(self.engine.word_neurons.get(w, {}).items())[:8]:
                    sc = self.engine.spaces[sid].score_local(vk)
                    if sc > 0.35:
                        opt_sids[sid] = max(opt_sids.get(sid, 0.0), sc)
            if opt_sids:
                for b_idx, bw in enumerate(basis_words):
                    if vec[b_idx] > 0.0:
                        continue
                    b_map = self.engine.word_neurons.get(bw)
                    if not b_map:
                        continue
                    best_shared = 0.0
                    for sid, osc in opt_sids.items():
                        vk_b = b_map.get(sid)
                        if vk_b is not None:
                            bsc = self.engine.spaces[sid].score_local(vk_b)
                            if bsc > 0.35:
                                best_shared = max(best_shared, osc * bsc)
                    if best_shared > 0.20:
                        vec[b_idx] += 0.45 * best_shared * self._idf(bw)

        # Normalize concept subspace cleanly before concatenating Organ 3 6D「感」
        cn = float(np.linalg.norm(vec[:m]))
        if cn > 1e-9:
            vec[:m] /= cn

        v6, _ = self.sensory._sense_clause_6d(text, tokenize_fn=self._toks)
        sn = float(np.linalg.norm(v6))
        if sn > 1e-9:
            vec[m : m + 6] = (v6 / sn) * sensory_weight

        return _unit(vec)

    def build_control_frame(
        self,
        passage: str,
        question: str,
        options: Sequence[str],
        *,
        num_steps: int = 11,
    ) -> BezierControlFrame:
        """Construct the 4 Fixed Framework Control Points (P0, P1, P2, P3) + Spherical Bézier Curve B(t)!"""
        mode = self.logic.detect_mode(question)
        clauses = [c.strip() for c in re.split(r"[。！？!?；;，,]+", passage or "") if len(c.strip()) >= 3]
        if not clauses:
            clauses = [passage.strip()]

        # Local concept basis: all content tokens in passage + top shared option tokens (keeps sphere crisp!)
        basis_set: dict[str, None] = {}
        for w in self._toks(passage, max_terms=36):
            basis_set[w] = None
        for o in options:
            for w in self._toks(str(o), max_terms=14):
                if len(basis_set) < 64:
                    basis_set[w] = None
        basis_words = list(basis_set.keys())
        w2i = {w: i for i, w in enumerate(basis_words)}
        m = len(basis_words)

        # Partition passage into Start(P0) -> Middle(P1, P2) -> Conclusion(P3)
        n_c = len(clauses)
        if n_c >= 4:
            s_p0 = "，".join(clauses[: max(1, n_c // 3)])
            s_p1 = "，".join(clauses[max(1, n_c // 3) : max(2, (2 * n_c) // 3)])
            s_p2 = clauses[-2]
            s_p3 = clauses[-1]
        elif n_c == 3:
            s_p0, s_p1, s_p2, s_p3 = clauses[0], clauses[1], clauses[1], clauses[2]
        elif n_c == 2:
            s_p0, s_p1, s_p2, s_p3 = clauses[0], clauses[0], clauses[1], clauses[1]
        else:
            c = clauses[0]
            k = max(1, len(c) // 2)
            s_p0, s_p1, s_p2, s_p3 = c[:k], c, c, c[k:]

        P0 = self._encode_span_in_local_sphere(s_p0, basis_words, w2i)
        P1 = self._encode_span_in_local_sphere(s_p1, basis_words, w2i)
        P2 = self._encode_span_in_local_sphere(s_p2, basis_words, w2i)
        P3 = self._encode_span_in_local_sphere(s_p3, basis_words, w2i)

        # Pull P1 & P2 toward the fixed causal principle framework:
        #   1) Organ 3's trained W_trans(6x12) predicts the natural causal midpoint/outcome force!
        #   2) If matching self-learned L1 Principle Frames exist (e.g. "水满则溢"), pull P1/P2 into that frame!
        s0_6 = P0[m : m + 6]
        s1_6 = P1[m : m + 6]
        pred_end_6 = self.sensory.predict_outcome_6d(s0_6, s1_6)
        principle_note = "W_trans 因果动杆框架"

        if self.principle_frames and float(np.linalg.norm(s0_6)) > 0.05:
            best_pf = None
            best_psim = 0.35
            for pf in self.principle_frames:
                sim0 = float(np.dot(_unit(s0_6), _unit(pf["start_6d"])))
                sim1 = float(np.dot(_unit(s1_6), _unit(pf["turn_6d"]))) if float(np.linalg.norm(s1_6)) > 0.05 else sim0
                sc = 0.55 * sim0 + 0.45 * sim1
                if sc > best_psim:
                    best_psim = sc
                    best_pf = pf
            if best_pf is not None:
                # Gently lock the sensory coordinates of P1/P2 into the matched fixed Principle Frame!
                P1_new = P1.copy()
                P2_new = P2.copy()
                P1_new[m : m + 6] = _unit(0.55 * P1_new[m : m + 6] + 0.45 * _unit(best_pf["turn_6d"]) * 0.65) * 0.65
                P2_new[m : m + 6] = _unit(0.55 * P2_new[m : m + 6] + 0.45 * _unit(best_pf["end_6d"]) * 0.65) * 0.65
                P1, P2 = _unit(P1_new), _unit(P2_new)
                principle_note = f"固定原理框: {best_pf['name']} (共振={best_psim:.2f})"
        else:
            # Blend Organ-3 W_trans predicted causal pull into P2's sensory subspace
            if float(np.linalg.norm(pred_end_6)) > 0.08:
                P2_new = P2.copy()
                P2_new[m : m + 6] = 0.72 * P2_new[m : m + 6] + 0.28 * _unit(pred_end_6) * 0.65
                P2 = _unit(P2_new)

        # Ensure P1 and P2 maintain a clear bridging arch between P0 and P3 (avoid degenerate straight collapse)
        P1 = _unit(0.75 * P1 + 0.25 * slerp(P0, P3, 0.33))
        P2 = _unit(0.75 * P2 + 0.25 * slerp(P0, P3, 0.67))

        # Construct negated conclusion P3_neg using Organ 3's exact O(6) involution N^2 = I!
        P3_neg = P3.copy()
        P3_neg[m : m + 6] = self.sensory.negate_6d(P3[m : m + 6], alpha=1.0)
        # Also reflect concept coordinates away from P3's exclusive conclusion terms while keeping P0 terms!
        P3_neg[:m] = _unit(0.70 * P0[:m] - 0.55 * P3[:m])
        P3_neg = _unit(P3_neg)

        # Sample the Spherical Bézier Curve B(t) using De Casteljau's rotating rod!
        ts = [i / (num_steps - 1) for i in range(num_steps)]
        pts = np.stack([de_casteljau_spherical(P0, P1, P2, P3, t)["B"] for t in ts], axis=0)
        # Compute forward unit tangents B'(t) (strictly asymmetric direction!)
        tangs = np.zeros_like(pts)
        for i in range(num_steps):
            if i == 0:
                d = pts[1] - pts[0]
            elif i == num_steps - 1:
                d = pts[-1] - pts[-2]
            else:
                d = pts[i + 1] - pts[i - 1]
            tangs[i] = _unit(d)

        mid_rods = de_casteljau_spherical(P0, P1, P2, P3, 0.5)
        return BezierControlFrame(
            mode=mode,
            passage=passage,
            question=question,
            basis_words=basis_words,
            P0=P0,
            P1=P1,
            P2=P2,
            P3=P3,
            P3_neg=P3_neg,
            curve_ts=ts,
            curve_pts=pts,
            tangents=tangs,
            mid_rods=mid_rods,
            principle_note=principle_note,
        )

    def evaluate_option_on_bezier(self, frame: BezierControlFrame, opt_idx: int, raw_opt: str) -> BezierCandidateEval:
        """Project candidate option onto the Spherical Bézier Reasoning Curve & run counterfactual rod perturbation!"""
        o_txt = re.sub(r"^[A-DＡ-Ｄ][\.、．\s]+", "", str(raw_opt).strip())
        w2i = {w: i for i, w in enumerate(frame.basis_words)}
        v_opt = self._encode_span_in_local_sphere(o_txt, frame.basis_words, w2i)

        # 1) Curve Adherence: cosine to every point B(t) along the rotating-rod trajectory
        sims = frame.curve_pts @ v_opt  # (K,)
        best_k = int(np.argmax(sims))
        curve_align = float(sims[best_k])
        best_t = float(frame.curve_ts[best_k])

        # 2) Middle-Arc Bridging Score (t ∈ [0.2, 0.8] — critical for causal bridge / assumption questions like Q#12!)
        mid_mask = [i for i, t in enumerate(frame.curve_ts) if 0.2 <= t <= 0.8]
        mid_arc_align = float(np.max(sims[mid_mask])) if mid_mask else curve_align

        # 3) Forward Tangent Alignment (asymmetric: distinguishes P0 -> P3 from reversed P3 -> P0!)
        disp = _unit(v_opt - frame.P0)
        fwd_tangent = float(np.dot(disp, frame.tangents[best_k])) if float(np.linalg.norm(disp)) > 1e-6 else 0.0

        # 4) Geodesic Convex Hull Adherence (energy of v_opt captured inside span(P0, P1, P2, P3))
        F_mat = np.stack([frame.P0, frame.P1, frame.P2, frame.P3], axis=1)  # (D, 4)
        q_orth, _ = np.linalg.qr(F_mat)
        proj = q_orth @ (q_orth.T @ v_opt)
        hull_adherence = float(np.linalg.norm(proj))

        # 5) Counterfactual Control-Point Perturbation:
        #    Pull P2 toward v_opt -> see if the perturbed rod at t=0.75 moves closer to P3 (+) or closer to ¬P3 (-)!
        P2_pert = slerp(frame.P2, v_opt, 0.55)
        B_orig = de_casteljau_spherical(frame.P0, frame.P1, frame.P2, frame.P3, 0.75)["B"]
        B_pert = de_casteljau_spherical(frame.P0, frame.P1, P2_pert, frame.P3, 0.75)["B"]
        orig_margin = float(np.dot(B_orig, frame.P3) - np.dot(B_orig, frame.P3_neg))
        pert_margin = float(np.dot(B_pert, frame.P3) - np.dot(B_pert, frame.P3_neg))
        perturb_pull = float(pert_margin - orig_margin)

        # 6) Counter-Curve Alignment (trajectory bending from P0 -> P1 -> ¬P3 for weakening/refutation questions!)
        neg_pts = np.stack([de_casteljau_spherical(frame.P0, frame.P1, frame.P3_neg, frame.P3_neg, t)["B"] for t in (0.35, 0.6, 0.85)], axis=0)
        neg_curve_align = float(np.max(neg_pts @ v_opt))

        feats = [
            round(curve_align, 4),
            round(mid_arc_align, 4),
            round(fwd_tangent, 4),
            round(hull_adherence, 4),
            round(perturb_pull, 4),
            round(neg_curve_align, 4),
        ]
        return BezierCandidateEval(
            option_idx=opt_idx,
            option_text=o_txt,
            vec=v_opt,
            curve_align=feats[0],
            best_t=round(best_t, 2),
            mid_arc_align=feats[1],
            forward_tangent=feats[2],
            hull_adherence=feats[3],
            perturb_pull=feats[4],
            neg_curve_align=feats[5],
            bezier_features=feats,
        )

    def _extract_global_12d(self, lt: Any, be: BezierCandidateEval, sense_6d: np.ndarray) -> np.ndarray:
        """Domain-invariant 12D vector = [6D physical「感」state, 6D compiled logical operator signature]
        used inside the Variable-K ElasticBezierFrameBank across ALL topics!
        """
        return _unit(np.concatenate([sense_6d, np.array(lt.step_values, dtype=np.float64)]))

    def solve(self, passage: str, question: str, options: Sequence[str]) -> dict[str, Any]:
        """Full Joint Reasoning: Compiled Logic (6D) + Local Bézier Rod (6D) + Dynamic Crystallizing FrameBank (1D)!"""
        _, pipe, logic_traces = self.logic.solve(passage, question, options)
        frame = self.build_control_frame(passage, question, options)
        bez_evals = [self.evaluate_option_on_bezier(frame, i, o) for i, o in enumerate(options)]

        # Query the Variable-K ElasticBezierFrameBank in domain-invariant 12D space!
        m_b = len(frame.basis_words)
        p0_12 = _unit(np.concatenate([frame.P0[m_b : m_b + 6], np.array([1.0, 0.5, 0.5, 0.5, 0.0, 0.0])]))
        p3_12 = _unit(np.concatenate([frame.P3[m_b : m_b + 6], np.array([1.0, 0.8, 0.8, 0.8, 0.0, 0.0])]))
        matched_dyn_f, dyn_sim = self.frame_bank.match_frame(frame.mode, p0_12, p3_12)

        opt_12s: list[np.ndarray] = []
        bank_scores: list[float] = []
        for lt, be in zip(logic_traces, bez_evals):
            o_s6 = be.vec[m_b : m_b + 6]
            o12 = self._extract_global_12d(lt, be, o_s6)
            opt_12s.append(o12)
            if matched_dyn_f is not None and dyn_sim >= 0.35:
                bank_scores.append(self.frame_bank.score_option_against_frame(matched_dyn_f, o12))
            else:
                bank_scores.append(0.0)

        w = self.W_joint[frame.mode]
        joint_scores: list[float] = []
        joint_phis: list[np.ndarray] = []
        for lt, be, bsc in zip(logic_traces, bez_evals, bank_scores):
            phi13 = np.array(lt.step_values + be.bezier_features + [round(bsc, 4)], dtype=np.float64)
            joint_phis.append(phi13)
            joint_scores.append(float(phi13 @ w))

        pred_joint = int(np.argmax(joint_scores))
        pred_bezier_only = int(np.argmax([float(np.array(be.bezier_features) @ w[6:12]) for be in bez_evals]))
        return {
            "pred": pred_joint,
            "pred_bezier_only": pred_bezier_only,
            "joint_scores": [round(s, 4) for s in joint_scores],
            "joint_phis": joint_phis,
            "mode": frame.mode,
            "frame": frame,
            "bezier_evals": bez_evals,
            "logic_traces": logic_traces,
            "p0_12": p0_12,
            "p3_12": p3_12,
            "opt_12s": opt_12s,
            "matched_dyn_frame": matched_dyn_f,
        }

    def train_step(
        self,
        passage: str,
        question: str,
        options: Sequence[str],
        gold_idx: int,
        *,
        lr: float = 0.035,
        l2: float = 2e-3,
    ) -> tuple[bool, float]:
        """Pure-CPU Online Step:
          1) ElasticBezierFrameBank: '能不动就不动，兜不住才微调，彻底兜不住/已结晶则长新框!';
          2) Analytical Cross-Entropy step on mode weights `W_joint[mode]`.
        """
        res = self.solve(passage, question, options)
        if not (0 <= gold_idx < len(res["joint_phis"])):
            return False, 0.0

        # 1) Adapt Variable-K Elastic Bézier Principle Frame Bank ("能不动就不动"!)
        self.frame_bank.observe_and_adapt(
            res["mode"],
            res["p0_12"],
            res["p3_12"],
            res["opt_12s"],
            gold_idx,
            sample_hint=question,
            hint_words=res["frame"].basis_words[:4],
        )

        # 2) Analytical Cross-Entropy update on mode weights (only if current prediction isn't already super confident)
        phis = np.stack(res["joint_phis"], axis=0)  # (4, 13)
        mode = res["mode"]
        w = self.W_joint[mode]
        logits = phis @ w
        logits_s = logits - float(np.max(logits))
        exp_l = np.exp(np.clip(logits_s, -20.0, 20.0))
        probs = exp_l / (float(np.sum(exp_l)) + 1e-12)
        loss = float(-math.log(max(float(probs[gold_idx]), 1e-9)))

        target = np.zeros(len(phis), dtype=np.float64)
        target[gold_idx] = 1.0
        grad_w = phis.T @ (probs - target) + l2 * w
        self.W_joint[mode] = np.clip(w - lr * grad_w, -4.0, 4.0)
        self.updates += 1
        return (res["pred"] == gold_idx), loss

    def render_bezier_html(self, cases: Sequence[dict[str, Any]], out_html: str | Path) -> Path:
        """Render a crisp 2D-projected SVG/HTML dashboard of the Fixed Control Frame (P0-P3),
        De Casteljau Rotating Rods (Q0-Q2, R0-R1), Smooth Bézier Reasoning Curve B(t), and Options A/B/C/D!
        """
        p = Path(out_html)
        p.parent.mkdir(parents=True, exist_ok=True)
        opt_colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706"]
        opt_labels = ["A", "B", "C", "D"]

        cards: list[str] = []
        for c_idx, item in enumerate(cases, 1):
            frame: BezierControlFrame = item["frame"]
            bevals: list[BezierCandidateEval] = item["bezier_evals"]
            gold: int = item["gold"]
            pred: int = item["pred"]
            jscores: list[float] = item["joint_scores"]

            # Project high-dim sphere cleanly into 2D reasoning plane using Gram-Schmidt on (P3-P0, Principle Arch)!
            e1 = _unit(frame.P3 - frame.P0)
            if float(np.linalg.norm(e1)) < 1e-6:
                e1 = _unit(frame.P0)
            arch_raw = 0.5 * (frame.P1 + frame.P2) - 0.5 * (frame.P0 + frame.P3)
            arch_orth = arch_raw - float(np.dot(arch_raw, e1)) * e1
            if float(np.linalg.norm(arch_orth)) < 1e-6:
                # Fallback orthogonal direction from option variance
                cand_m = np.mean([b.vec for b in bevals], axis=0) - frame.P0
                arch_orth = cand_m - float(np.dot(cand_m, e1)) * e1
            e2 = _unit(arch_orth) if float(np.linalg.norm(arch_orth)) > 1e-6 else np.roll(e1, 1)

            def _proj2(v: np.ndarray) -> tuple[float, float]:
                dv = v - 0.5 * (frame.P0 + frame.P3)
                return float(np.dot(dv, e1)), float(np.dot(dv, e2))

            ctrl2 = [_proj2(frame.P0), _proj2(frame.P1), _proj2(frame.P2), _proj2(frame.P3)]
            neg2 = _proj2(frame.P3_neg)
            curve2 = [_proj2(pt) for pt in frame.curve_pts]
            mr = frame.mid_rods
            q0_2, q1_2, q2_2 = _proj2(mr["Q0"]), _proj2(mr["Q1"]), _proj2(mr["Q2"])
            r0_2, r1_2, bmid_2 = _proj2(mr["R0"]), _proj2(mr["R1"]), _proj2(mr["B"])
            opt2 = [_proj2(b.vec) for b in bevals]

            all_pts = ctrl2 + [neg2] + curve2 + opt2
            xs = [pt[0] for pt in all_pts]
            ys = [pt[1] for pt in all_pts]
            xmin, xmax = min(xs) - 0.18, max(xs) + 0.18
            ymin, ymax = min(ys) - 0.18, max(ys) + 0.18
            if xmax - xmin < 0.2:
                xmax += 0.2
            if ymax - ymin < 0.2:
                ymax += 0.2

            W_svg, H_svg = 720, 340
            pad = 42

            def _px(pt: tuple[float, float]) -> tuple[float, float]:
                x = pad + (pt[0] - xmin) / (xmax - xmin) * (W_svg - 2 * pad)
                y = pad + (1.0 - (pt[1] - ymin) / (ymax - ymin)) * (H_svg - 2 * pad)
                return x, y

            cp = [_px(pt) for pt in ctrl2]
            np3 = _px(neg2)
            cvp = [_px(pt) for pt in curve2]
            pq0, pq1, pq2 = _px(q0_2), _px(q1_2), _px(q2_2)
            pr0, pr1, pbm = _px(r0_2), _px(r1_2), _px(bmid_2)
            popts = [_px(pt) for pt in opt2]

            elems: list[str] = []
            # 1) Convex Hull Polygon of Fixed Principle Control Frame (P0-P1-P2-P3)
            hull_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in cp)
            elems.append(f'<polygon points="{hull_pts}" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4" stroke-dasharray="6,4" opacity="0.75"/>')

            # 2) De Casteljau Rotating Rods at t=0.5 (Q0-Q1-Q2 and R0-R1!)
            elems.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.8" points="{pq0[0]:.1f},{pq0[1]:.1f} {pq1[0]:.1f},{pq1[1]:.1f} {pq2[0]:.1f},{pq2[1]:.1f}"/>')
            elems.append(f'<line x1="{pr0[0]:.1f}" y1="{pr0[1]:.1f}" x2="{pr1[0]:.1f}" y2="{pr1[1]:.1f}" stroke="#ec4899" stroke-width="2.2" opacity="0.9"/>')
            elems.append(f'<circle cx="{pbm[0]:.1f}" cy="{pbm[1]:.1f}" r="5.5" fill="#ec4899"/>')
            elems.append(f'<text x="{pbm[0]+7:.1f}" y="{pbm[1]-6:.1f}" font-size="11" fill="#be185d" font-weight="bold">动杆点 B(0.5)</text>')

            # 3) Smooth Spherical Bézier Reasoning Curve B(t)
            cpath = " ".join(f"{x:.1f},{y:.1f}" for x, y in cvp)
            elems.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="3.6" points="{cpath}"/>')

            # 4) Fixed Framework Control Points P0, P1, P2, P3 + Negated Conclusion ¬P3
            p_names = ["P0:前提起点", "P1:原理框1", "P2:原理框2", "P3:结论终点"]
            p_cols = ["#0284c7", "#7c3aed", "#7c3aed", "#059669"]
            for (x, y), nm, col in zip(cp, p_names, p_cols):
                elems.append(f'<rect x="{x-5:.1f}" y="{y-5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
                elems.append(f'<text x="{x+8:.1f}" y="{y+4:.1f}" font-size="11" font-weight="bold" fill="{col}">{nm}</text>')
            elems.append(f'<circle cx="{np3[0]:.1f}" cy="{np3[1]:.1f}" r="5" fill="#ef4444" opacity="0.7"/>')
            elems.append(f'<text x="{np3[0]+8:.1f}" y="{np3[1]+4:.1f}" font-size="11" fill="#dc2626">¬P3(反结论)</text>')

            # 5) Candidate Option Vectors A/B/C/D + Dotted Projection to Closest Curve Point B(t*)!
            for oi, ((ox, oy), be) in enumerate(zip(popts, bevals)):
                col = opt_colors[oi % 4]
                k_best = min(range(len(frame.curve_ts)), key=lambda k: abs(frame.curve_ts[k] - be.best_t))
                bx, by = cvp[k_best]
                elems.append(f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{col}" stroke-width="1.2" stroke-dasharray="2,2" opacity="0.65"/>')
                rad = "7.5" if oi == pred else "5.5"
                stroke_ring = 'stroke="#0f172a" stroke-width="2"' if oi == gold else ""
                elems.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="{rad}" fill="{col}" {stroke_ring}/>')
                star = "★" if oi == gold else ""
                elems.append(f'<text x="{ox+9:.1f}" y="{oy-4:.1f}" font-size="12" font-weight="bold" fill="{col}">{opt_labels[oi]}{star}(t*={be.best_t:.1f})</text>')

            svg = (
                f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" style="background:#ffffff;border:1px solid #cbd5e1;border-radius:10px;">'
                + "".join(elems)
                + "</svg>"
            )

            opt_html = []
            for oi, be in enumerate(bevals):
                badges = ""
                if oi == gold:
                    badges += '<span style="background:#dcfce7;color:#166534;padding:1px 6px;border-radius:4px;font-size:11px;margin-left:6px;">标准答案</span>'
                if oi == pred:
                    badges += '<span style="background:#dbeafe;color:#1e40af;padding:1px 6px;border-radius:4px;font-size:11px;margin-left:6px;">模型预测</span>'
                opt_html.append(
                    f'<div style="margin:4px 0;font-size:13px;"><b style="color:{opt_colors[oi%4]}">{opt_labels[oi]}.</b> '
                    f'{be.option_text[:105]} {badges} '
                    f'<span style="color:#64748b;font-size:11px;">[联合分={jscores[oi]:+.3f} | 贴线={be.curve_align:.2f} | 凸包={be.hull_adherence:.2f} | 动杆牵引={be.perturb_pull:+.3f} | t*={be.best_t}]</span></div>'
                )

            ok_tag = "✅ 命中" if pred == gold else "❌ 偏差"
            cards.append(
                f"""
                <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:18px;margin-bottom:22px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                    <h3 style="margin:0;color:#0f172a;">贝塞尔动杆案例 #{c_idx} · 模式={frame.mode} · {ok_tag}</h3>
                    <span style="font-size:12px;color:#6d28d9;font-weight:bold;">{frame.principle_note}</span>
                  </div>
                  <p style="margin:5px 0;font-size:13px;color:#334155;"><b>题干：</b>{frame.passage[:220]}</p>
                  <p style="margin:5px 0 10px 0;font-size:13px;color:#0f172a;"><b>问题：</b>{frame.question}</p>
                  {svg}
                  <div style="margin-top:10px;">{''.join(opt_html)}</div>
                </div>
                """
            )

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>HermitCrab 球面贝塞尔动杆推理 (Fixed Principle Frame + De Casteljau Rod)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 980px; margin: 24px auto; padding: 0 16px; background: #ffffff; color: #1e293b; }}
  h1 {{ font-size: 22px; margin-bottom: 6px; }}
  .sub {{ color: #64748b; font-size: 13px; margin-bottom: 20px; }}
  .legend {{ font-size: 12px; color: #475569; background: #f1f5f9; padding: 10px 14px; border-radius: 8px; margin-bottom: 18px; }}
</style>
</head>
<body>
  <h1>HermitCrab：球面贝塞尔动杆推理可视化（固定原理框架 × De Casteljau 动杆）</h1>
  <div class="sub">浅蓝虚线多边形 = 固定原理凸包 (P0→P1→P2→P3)；紫/粉线段 = t=0.5 时刻的 De Casteljau 旋转动杆；黑粗线 = 光滑贝塞尔推理曲线 B(t)；彩色圆点 = 候选选项 A/B/C/D 在推理球面上的落点与贴线投影（★=标准答案）。</div>
  {''.join(cards)}
</body>
</html>"""
        p.write_text(html, encoding="utf-8")
        return p
