"""Trainable Independent「感」Organ v3: Geometric Logic Algebra + Minimal-Origin Self-Learned Operators.

Strictly obeys AGENTS.md (ZERO PyTorch, ZERO hardcoded domain/event tables, ZERO hardcoded synonym lists!):
  1. Minimal Innate Biological & Logical Origins:
       - Sensory Axis Origins (ONLY 14 single chars = 7 orthogonal axes x {+1, -1}):
           喜/痛 (Valence), 急/静 (Arousal), 胜/败 (Dominance),
           进/退 (Advance/Retreat), 开/合 (Open/Close), 升/降 (Rise/Fall), 先/后 (Time).
       - Negation Operator Origin (ONLY 2 single chars!): {"不", "没"}
       - Contrast Pivot Origin (ONLY 1 word!): {"但是"}
       - ZERO hardcoded lists of 无/非/别/莫/未/勿/并非/不要/然而/却/不过/可是/反而!
         All other negation & contrast operators MUST emerge organically during streaming training
         by distributional slot equivalence with {"不", "没"} + algebraic polarity-reversal evidence!
  2. Rigorous Geometric Logic Algebra in O(6):
       - Involution Negation Matrix `N ∈ O(6)` strictly satisfying `N^2 = I` (Double Negation: ¬¬A = A!):
           Flips polarized axes (Valence, Dominance, Advance/Retreat, Open/Close, Rise/Fall) while
           preserving Arousal magnitude (`N = diag(-1, +1, -1, -1, -1, -1)`).
       - Continuous Operator Morphism for any token q with learned `neg_strength α_q ∈ [0, 1]`:
           O(q) = (1 - α_q) I + α_q N
       - Modus Ponens (Forward Causal Matrix `W_trans`, 6x12): (s_start, s_turn) -> s_end_hat
       - Modus Tollens / Contrapositive Dual Matrix (`W_contra`, 6x12): (s_start, N(s_end)) -> N(s_turn)
         Every real causal observation `(s0, s1 -> s2)` simultaneously trains its contrapositive dual
         `(s0, ¬s2 -> ¬s1)` for backward prescription ("how to avoid collapse? -> apply ¬action")!
       - Contradiction Detector (`A ∧ ¬A = ⊥`): exact geometric check `cos(v_a, N @ v_b)`.
  3. Neuromodulatory Plasticity Gate (`w_gate`):
       - Self-calibrating gate `σ(w1*||感|| + w2*||δ|| + b)` controlling core-weight fine-tuning.
"""

from __future__ import annotations

import math
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# 1) ONLY 14 primitive biological/physical axis endpoints (7 orthogonal axes x {+1, -1})
INNATE_EMO_AXIOMS: dict[str, tuple[float, float, float]] = {
    "喜": (1.0, 0.3, 0.2),    # +Valence (悦)
    "痛": (-1.0, 0.3, -0.3),  # -Valence (痛)
    "急": (0.0, 1.0, 0.0),    # +Arousal (急)
    "静": (0.1, -1.0, 0.1),   # -Arousal (静)
    "胜": (0.6, 0.4, 1.0),    # +Dominance (胜)
    "败": (-0.6, 0.2, -1.0),  # -Dominance (败)
}

INNATE_SPACE_AXIOMS: dict[str, tuple[float, float, float]] = {
    "进": (1.0, 0.0, 0.0),    # +Advance (进)
    "退": (-1.0, 0.0, 0.0),   # -Retreat (退)
    "开": (0.0, 1.0, 0.0),    # +Open (开)
    "合": (0.0, -1.0, 0.0),   # -Close (合)
    "升": (0.0, 0.0, 1.0),    # +Rise (升)
    "降": (0.0, 0.0, -1.0),   # -Fall (降)
}

INNATE_TIME_AXIOMS: dict[str, float] = {
    "先": -1.0,               # Past / Before
    "后": 1.0,                # Future / After
}

# 2) ONLY 2 innate negation operator origins + 1 innate contrast origin!
#    ALL other negation words (无/非/别/莫/未/勿/并非/不要/...) and contrast words (然而/却/不过/可是/...)
#    MUST be learned organically from streaming text!
INNATE_NEG_ORIGINS: frozenset[str] = frozenset({"不", "没"})
INNATE_CONTRAST_ORIGINS: frozenset[str] = frozenset({"但是"})

# Exact Involution Negation Matrix N ∈ O(6) satisfying N^2 = I (Double Negation: ¬¬v = v!):
# Axes: [Valence, Arousal, Dominance, Advance/Retreat, Open/Close, Rise/Fall]
# Negation flips polarized direction axes while preserving Arousal energy!
NEG_INVOLUTION_6x6: np.ndarray = np.diag([-1.0, 1.0, -1.0, -1.0, -1.0, -1.0]).astype(np.float64)


@dataclass
class SensorySnapshot:
    time_1d: float
    space_3d: np.ndarray
    emo_3d: np.ndarray
    magnitude: float
    mood_label: str


@dataclass
class SensoryTrajectory:
    """3-Phase Physical Sensory Dynamics (Start -> Action/Turn -> Outcome) for Self-Abstraction."""
    start_6d: np.ndarray
    turn_6d: np.ndarray
    end_6d: np.ndarray
    delta1_6d: np.ndarray
    delta2_6d: np.ndarray
    traj_full_30d: np.ndarray
    traj_premise_18d: np.ndarray
    phase_labels: tuple[str, str, str]


@dataclass
class NeuromodulationSignal:
    """Output of the trainable「感」plasticity gate governing core weight fine-tuning!"""
    intensity: float
    surprise: float
    plasticity: float
    should_sculpt_weights: bool
    pred_end_6d: np.ndarray
    actual_end_6d: np.ndarray
    sense: SensorySnapshot


class DynamicSensoryOrgan:
    """Pure-CPU, online trainable independent「感」organ with Geometric Logic Algebra & Self-Learned Operators."""

    def __init__(self, target_plasticity_rate: float = 0.30, seed: int = 42):
        rng = np.random.default_rng(seed)
        # 1) Dynamic open-vocabulary sparse sensory coordinates (ONLY 14 biological origins!)
        self.word_emo: dict[str, np.ndarray] = {k: np.array(v, dtype=np.float64) for k, v in INNATE_EMO_AXIOMS.items()}
        self.word_space: dict[str, np.ndarray] = {k: np.array(v, dtype=np.float64) for k, v in INNATE_SPACE_AXIOMS.items()}
        self.word_time: dict[str, float] = dict(INNATE_TIME_AXIOMS)
        self.word_hits: dict[str, int] = {k: 30 for k in set(INNATE_EMO_AXIOMS) | set(INNATE_SPACE_AXIOMS) | set(INNATE_TIME_AXIOMS)}

        self._anchored_emo = frozenset(INNATE_EMO_AXIOMS)
        self._anchored_space = frozenset(INNATE_SPACE_AXIOMS)
        self._anchored_time = frozenset(INNATE_TIME_AXIOMS)

        # 2) Self-Learned Logical Operators (seeded ONLY with {"不", "没"} and {"但是"}!)
        #    Strictly decoupled into Negation N (`neg_strength`) vs Affirmative +I (`aff_strength`)
        #    via Multiplicative Gating: op_score(q) = SlotGate(q) * SignedPolarityEvidence(q)!
        self.neg_strength: dict[str, float] = {k: 1.0 for k in INNATE_NEG_ORIGINS}
        self.aff_strength: dict[str, float] = {}
        self.op_eigenvalue: dict[str, float] = {k: -1.0 for k in INNATE_NEG_ORIGINS}
        self.contrast_strength: dict[str, float] = {k: 1.0 for k in INNATE_CONTRAST_ORIGINS}
        # Distributional right-neighbor slot profiles for operator discovery (prefix -> {next_char_or_tok: count})
        self._neg_origin_slots: dict[str, int] = defaultdict(int)
        self._prefix_slots: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._prefix_total: dict[str, int] = defaultdict(int)
        self._prefix_flip_evidence: dict[str, float] = defaultdict(float)
        self._prefix_align_evidence: dict[str, float] = defaultdict(float)
        self._contrast_opp_hits: dict[str, int] = defaultdict(int)
        self._contrast_total_hits: dict[str, int] = defaultdict(int)

        # 3) Standalone Trainable Matrices in O(6) / R^(6x12) (Pure NumPy, Online Analytical Updates!)
        self.N_op: np.ndarray = NEG_INVOLUTION_6x6.copy()  # Exact involution: N @ N == I_6!
        self.W_sense: np.ndarray = np.eye(6, dtype=np.float64) + rng.normal(0.0, 0.01, size=(6, 6))
        # Forward Modus Ponens matrix: (s_start, s_turn) -> s_end_hat
        self.W_trans: np.ndarray = np.hstack([0.35 * np.eye(6), 0.55 * np.eye(6)]) + rng.normal(0.0, 0.02, size=(6, 12))
        self.b_trans: np.ndarray = np.zeros(6, dtype=np.float64)
        # Backward Modus Tollens / Contrapositive Dual matrix: (s_start, N(s_end)) -> N(s_turn)
        self.W_contra: np.ndarray = np.hstack([0.20 * np.eye(6), 0.65 * np.eye(6)]) + rng.normal(0.0, 0.02, size=(6, 12))
        self.b_contra: np.ndarray = np.zeros(6, dtype=np.float64)

        # 4) Trainable Neuromodulatory Plasticity Gate (self-calibrating homeostatic bias)
        self.w_gate: np.ndarray = np.array([2.2, 2.8, -1.5], dtype=np.float64)
        self.target_plasticity_rate: float = float(target_plasticity_rate)
        self.ema_sculpt_rate: float = float(target_plasticity_rate)
        self.ema_surprise: float = 0.0
        self.surprise_history: list[float] = []

        # 5) Persistent 3D Self-Taste Vector
        self.self_taste: np.ndarray = np.array([0.65, 0.25, 0.55], dtype=np.float64)
        self.stream_updates: int = 0
        self.matrix_updates: int = 0

    # ======================================================================
    # Geometric Logic Algebra (Involution N^2=I, Continuous O(α), Contradiction, Modus Tollens)
    # ======================================================================
    def negate_6d(self, v6: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """Apply continuous geometric negation operator O(α) = (1 - α) I + α N (exact involution at α=1: N^2=I)."""
        a = float(np.clip(alpha, 0.0, 1.0))
        if a <= 1e-6:
            return v6.copy()
        if a >= 1.0 - 1e-6:
            return self.N_op @ v6
        return (1.0 - a) * v6 + a * (self.N_op @ v6)

    def compose_negation_chain(self, alphas: Sequence[float]) -> np.ndarray:
        """Algebraic composition of sequential negation operators: O(α_k) ... O(α_1).
        For double negation ("不是不好", α1=1, α2=1): N @ N == I_6 automatically!
        """
        M = np.eye(6, dtype=np.float64)
        for a in alphas:
            a_c = float(np.clip(a, 0.0, 1.0))
            if a_c > 0.15:
                O_a = (1.0 - a_c) * np.eye(6, dtype=np.float64) + a_c * self.N_op
                M = O_a @ M
        return M

    def logical_contradiction_score(self, v_a: np.ndarray, v_b: np.ndarray) -> float:
        """Exact geometric contradiction measure for (A ∧ ¬A = ⊥): cos(v_a, N @ v_b) in [-1, 1].
        Returns close to +1.0 when v_b ≈ ¬v_a (logical contradiction!).
        """
        na, nb = float(np.linalg.norm(v_a)), float(np.linalg.norm(v_b))
        if na < 0.08 or nb < 0.08:
            return 0.0
        return float(np.dot(v_a, self.N_op @ v_b) / (na * nb))

    def predict_outcome_6d(self, start_6d: np.ndarray, turn_6d: np.ndarray) -> np.ndarray:
        """Modus Ponens (Forward): (Start, Action) -> Predicted Outcome via trained W_trans."""
        x12 = np.concatenate([start_6d, turn_6d])
        return np.tanh(self.W_trans @ x12 + self.b_trans)

    def prescribe_counter_action_6d(self, start_6d: np.ndarray, outcome_to_avoid_6d: np.ndarray) -> np.ndarray:
        """Modus Tollens / Contrapositive (Backward): (Start, ¬AvoidedOutcome) -> Prescribed ¬Action via W_contra!
        Uses exact logical equivalence: (s0 ∧ a → b) ⇔ (s0 ∧ ¬b → ¬a).
        """
        desired_end = self.negate_6d(outcome_to_avoid_6d, alpha=1.0)
        x12 = np.concatenate([start_6d, desired_end])
        return np.tanh(self.W_contra @ x12 + self.b_contra)

    def get_neg_strength(self, token: str) -> float:
        """Return learned negation operator strength α ∈ [0, 1] for a word or prefix char.
        For compound words starting with a strong learned negation char (e.g. "不要", "不能", "没有"),
        inherits operator strength strictly from the learned table (seeded ONLY with 不 & 没!).
        """
        if not token:
            return 0.0
        direct = self.neg_strength.get(token, 0.0)
        if direct > 0.0:
            return direct
        # Single-char negation prefix inside 2-char function compound (e.g. "不要", "不是", "没有" -> starts with 不/没!)
        if len(token) == 2 and token[0] in self.neg_strength and self.neg_strength[token[0]] >= 0.55:
            # Exclude content words that already have strong independent non-operator sensory identity?
            # Pure grammatical check: if second char frequently follows 不/没 in our learned origin slots!
            if self._neg_origin_slots.get(token[1], 0) >= 3 or token[0] in INNATE_NEG_ORIGINS:
                return self.neg_strength[token[0]] * 0.95
        return 0.0

    def get_contrast_strength(self, token: str) -> float:
        return self.contrast_strength.get(token, 0.0)

    def _observe_prefix_slot_and_update_operator(self, prefix: str, target_word: str, target_ch: str) -> None:
        """Self-learn negation operators purely by distributional slot alignment with {"不", "没"}!

        If prefix `q` (e.g. "别", "无", "非", "未", "莫", "并非") repeatedly precedes the EXACT same
        predicate/verb slots that follow {"不", "没"} (e.g. 能/会/要/是/敢/怕/可/法/必/足/得/知...),
        its distributional cosine similarity to {"不", "没"} rises naturally -> `neg_strength[q]` climbs!
        """
        if not prefix or len(prefix) > 2 or not re.match(r"^[\u4e00-\u9fff]+$", prefix):
            return
        if prefix in self._anchored_emo or prefix in self._anchored_space or prefix in self._anchored_time:
            return
        slot_key = target_ch if target_ch else (target_word[0] if target_word else "")
        if not slot_key or not re.match(r"^[\u4e00-\u9fff]$", slot_key):
            return

        if prefix in INNATE_NEG_ORIGINS:
            self._neg_origin_slots[slot_key] += 1
            return

        # Track candidate prefix's right-neighbor slot distribution (capped for lean memory at 69k+ scale)
        if prefix not in self._prefix_total and len(self._prefix_total) >= 12000:
            return
        self._prefix_total[prefix] += 1
        if len(self._prefix_slots[prefix]) < 120 or slot_key in self._prefix_slots[prefix]:
            self._prefix_slots[prefix][slot_key] += 1

        # Periodically recompute distributional alignment with {"不", "没"} once prefix has >= 6 observations
        tot = self._prefix_total[prefix]
        if tot >= 6 and (tot <= 20 or tot % 10 == 0) and len(self._neg_origin_slots) >= 8:
            self._recompute_neg_operator_strength(prefix)

    def _recompute_neg_operator_strength(self, prefix: str) -> None:
        """Pure Multiplicative Decoupling of Semantic/Slot Relevance from Logical Polarity (+I vs N)!

            op_score(q) = SlotGate(q) * tanh(2.4 * (align_q - flip_q) / (align_q + flip_q + 1.5))

          - SlotGate(q) == 0 -> never an operator (filters out content nouns/verbs)
          - Polarity evidence == 0 -> op_score == 0 (mere semantic/slot similarity NEVER causes false negation!)
          - op_score(q) > +0.14 -> Affirmative Operator (+I): e.g. 必须 / 肯定 / 还 / 也
          - op_score(q) < -0.14 -> Negation Operator (N, N^2=I): e.g. 未 / 无 / 非 / 别 / 莫 / 勿
        """
        if prefix in INNATE_NEG_ORIGINS:
            self.neg_strength[prefix] = 1.0
            self.op_eigenvalue[prefix] = -1.0
            return
        p_slots = self._prefix_slots.get(prefix)
        if not p_slots:
            return

        # 1) SlotGate(q) ∈ [0, 1]: distributional slot alignment with {"不", "没"} x paradigmatic exclusion
        dot = 0.0
        np_sq = 0.0
        for k, c in p_slots.items():
            wp = math.log1p(c)
            np_sq += wp * wp
            oc = self._neg_origin_slots.get(k, 0)
            if oc > 0:
                dot += wp * math.log1p(oc)
        no_sq = sum(math.log1p(c) ** 2 for c in self._neg_origin_slots.values())
        slot_cos = dot / (math.sqrt(np_sq) * math.sqrt(no_sq) + 1e-12)
        total_origin_obs = max(sum(self._neg_origin_slots.values()), 1)
        min_slot_cnt = 1 if total_origin_obs < 40 else 3
        overlap_mass = sum(c for k, c in p_slots.items() if self._neg_origin_slots.get(k, 0) >= min_slot_cnt) / max(self._prefix_total[prefix], 1)
        target_freq = self._neg_origin_slots.get(prefix[0], 0) / total_origin_obs if len(prefix) == 1 else 0.0
        target_penalty = math.exp(-55.0 * target_freq)

        slot_gate = float(np.clip((slot_cos - 0.18) / 0.38, 0.0, 1.0)) * float(np.clip(overlap_mass / 0.35, 0.0, 1.0)) * target_penalty

        # 2) Unbiased Signed Polarity Evidence from Leave-One-Out (LOO) & C_2 Group Multiplication Probe (O_q · N ≟ I)!
        flips = self._prefix_flip_evidence.get(prefix, 0.0)
        aligns = self._prefix_align_evidence.get(prefix, 0.0)
        ev_total = flips + aligns
        if slot_gate < 0.22 or ev_total < 0.45:
            # Multiplicative zero-gate: without BOTH operator slot AND polarity proof, NEVER assume negation!
            self.neg_strength.pop(prefix, None)
            self.aff_strength.pop(prefix, None)
            self.op_eigenvalue.pop(prefix, None)
            return

        lam_signed = (aligns - flips) / (ev_total + 1.2)  # +1 -> Affirmative (+I), -1 -> Negation (N)
        op_score = float(slot_gate * math.tanh(2.6 * lam_signed))
        self.op_eigenvalue[prefix] = round(op_score, 4)

        if op_score <= -0.12:
            # Pure Negation Operator N!
            self.neg_strength[prefix] = round(float(np.clip(abs(op_score) * 1.45, 0.20, 0.96)), 4)
            self.aff_strength.pop(prefix, None)
        elif op_score >= 0.12:
            # Pure Affirmative Operator +I (explicitly excluded from neg_strength!)
            self.aff_strength[prefix] = round(float(np.clip(op_score * 1.45, 0.20, 0.96)), 4)
            self.neg_strength.pop(prefix, None)
        else:
            self.neg_strength.pop(prefix, None)
            self.aff_strength.pop(prefix, None)

    def _observe_contrast_pivot(self, clause_text: str, clause_tokens: Sequence[str], cos_prev_next: float) -> None:
        """Self-learn contrastive XOR pivots purely from observing opposite-polarity clause transitions!
        Seeded ONLY with {"但是"}; discovers 然而/却/不过/可是/反而 organically!
        """
        if not clause_tokens:
            return
        # Candidate pivot is the leading 1-2 char word at the head of the clause (or first token)
        cands: list[str] = []
        lead2 = clause_text[:2]
        if len(lead2) == 2 and re.match(r"^[\u4e00-\u9fff]{2}$", lead2):
            cands.append(lead2)
        if clause_tokens and len(clause_tokens[0]) <= 2 and clause_tokens[0] not in cands:
            cands.append(clause_tokens[0])

        is_opposite = cos_prev_next < -0.22
        for c in cands:
            if c in INNATE_CONTRAST_ORIGINS or c in self._anchored_emo or c in self._anchored_space:
                continue
            self._contrast_total_hits[c] += 1
            if is_opposite:
                self._contrast_opp_hits[c] += 1
            tot = self._contrast_total_hits[c]
            if tot >= 5:
                opp_rate = self._contrast_opp_hits[c] / tot
                if opp_rate >= 0.45:
                    self.contrast_strength[c] = round(float(np.clip((opp_rate - 0.30) / 0.45, 0.0, 0.95)), 4)
                elif c in self.contrast_strength and opp_rate < 0.30:
                    del self.contrast_strength[c]

    def _clause_contrast_strength(self, clause_text: str, clause_tokens: Sequence[str]) -> float:
        """Return max learned contrast pivot strength at the head of a clause (seeded ONLY with 但是!)."""
        best = 0.0
        for p, s in self.contrast_strength.items():
            if clause_text.startswith(p) or p in clause_tokens[:2]:
                if s > best:
                    best = s
        return best

    def _parse_clause_logic_units(
        self,
        clause: str,
        toks: Sequence[str],
    ) -> list[tuple[str, np.ndarray, float]]:
        """Parse a clause into `(content_token, composed_negation_matrix_6x6, effective_neg_alpha)`.

        Automatically handles:
          - Single negation: "不要悲观" -> ("悲观", N, 1.0)
          - Double negation: "不是不痛" -> ("痛", N @ N == I_6, 0.0!)
          - Learned operators: once "别"/"无"/"非"/"未"/"莫" aligns with "不"/"没", automatically applies O(α)!
        Also feeds right-neighbor slot observations into `_observe_prefix_slot_and_update_operator`!
        """
        # Build lightweight ordered token stream preserving single-char operator boundaries (e.g. 不/没/别/无/非/未/莫)
        # Scan left-to-right over the raw clause characters + tokenized words!
        ordered: list[str] = []
        i = 0
        tok_set = set(toks)
        n = len(clause)
        while i < n:
            ch = clause[i]
            if not re.match(r"[\u4e00-\u9fffA-Za-z0-9_]", ch):
                i += 1
                continue
            # Check if a known single-char negation origin/learned op sits right here (e.g. "不", "没", "别", "无")
            # OR a 2-char compound negation ("不要", "不是", "没有", "并非")!
            if i + 2 <= n and clause[i : i + 2] in self.neg_strength and self.neg_strength[clause[i : i + 2]] >= 0.45:
                ordered.append(clause[i : i + 2])
                i += 2
                continue
            if ch in self.neg_strength and self.neg_strength[ch] >= 0.45:
                ordered.append(ch)
                i += 1
                continue
            # Match longest token from `toks` starting at i
            matched = ""
            for L in (4, 3, 2):
                if i + L <= n and clause[i : i + L] in tok_set:
                    matched = clause[i : i + L]
                    break
            if matched:
                ordered.append(matched)
                i += len(matched)
            else:
                ordered.append(ch)
                i += 1

        # Record distributional slot observations for BOTH token boundaries AND internal 2-char morpheme splits
        # (so jieba-glued words like "无法/未能/别怕/莫敢/并非" naturally expose prefix->slot pairs to compare with 不/没!)
        for idx in range(len(ordered)):
            cur = ordered[idx]
            if len(cur) == 2 and re.match(r"^[\u4e00-\u9fff]{2}$", cur):
                self._observe_prefix_slot_and_update_operator(cur[0], cur[1], cur[1])
            if idx + 1 < len(ordered):
                nxt = ordered[idx + 1]
                if len(cur) <= 2 and nxt:
                    self._observe_prefix_slot_and_update_operator(cur, nxt, nxt[0])

        # Compose algebraic negation chains onto content words (handles double negation N^2 = I seamlessly!)
        units: list[tuple[str, np.ndarray, float]] = []
        pending_alphas: list[float] = []
        pending_prefixes: list[str] = []
        for idx, tok in enumerate(ordered):
            a_neg = self.get_neg_strength(tok)
            if a_neg >= 0.40:
                pending_alphas.append(a_neg)
                pending_prefixes.append(tok)
                # Cap negation scope to consecutive operator chains (max 3 hops)
                if len(pending_alphas) > 3:
                    pending_alphas = pending_alphas[-3:]
                continue

            # If this is a short auxiliary char immediately following a negation origin ("不要", "不能", "不是", "没有"),
            # keep the negation scope alive onto the NEXT predicate/content word!
            if pending_alphas and len(tok) == 1 and self._neg_origin_slots.get(tok, 0) >= 3 and idx + 1 < len(ordered):
                # Do NOT consume the negation on the auxiliary char "要/是/能/会" — carry it onto "悲观/成功"!
                continue

            M_op = self.compose_negation_chain(pending_alphas) if pending_alphas else np.eye(6, dtype=np.float64)
            # Effective negation indicator: 0.0 for identity (or double negation N^2=I!), 1.0 for single negation N!
            eff_alpha = float(np.clip((1.0 - M_op[0, 0]) * 0.5, 0.0, 1.0))
            if len(tok) >= 2 or tok in self._anchored_emo or tok in self._anchored_space:
                units.append((tok, M_op, eff_alpha))
            pending_alphas.clear()
            pending_prefixes.clear()

        return units

    # ======================================================================
    # Core Word Lookup & Online Updates
    # ======================================================================
    @staticmethod
    def _norm_weighted_mean(vecs: list[np.ndarray]) -> np.ndarray:
        if len(vecs) == 1:
            return vecs[0].copy()
        weights = np.array([float(np.dot(v, v)) + 1e-4 for v in vecs], dtype=np.float64)
        wsum = float(np.sum(weights))
        if wsum <= 1e-12:
            return np.mean(vecs, axis=0)
        stacked = np.stack(vecs, axis=0)
        return np.sum(stacked * (weights[:, None] / wsum), axis=0)

    def _innate_emo_prior(self, tok: str) -> np.ndarray | None:
        hits = [self.word_emo[ch] for ch in tok if ch in self._anchored_emo]
        return np.mean(hits, axis=0) if hits else None

    def _innate_space_prior(self, tok: str) -> np.ndarray | None:
        hits = [self.word_space[ch] for ch in tok if ch in self._anchored_space]
        return np.mean(hits, axis=0) if hits else None

    def _lookup_emo(self, tok: str) -> np.ndarray | None:
        v = self.word_emo.get(tok)
        return v if v is not None else self._innate_emo_prior(tok)

    def _lookup_space(self, tok: str) -> np.ndarray | None:
        v = self.word_space.get(tok)
        return v if v is not None else self._innate_space_prior(tok)

    def _lookup_time(self, tok: str) -> float | None:
        v = self.word_time.get(tok)
        if v is not None:
            return v
        hits = [self.word_time[ch] for ch in tok if ch in self._anchored_time]
        return float(np.mean(hits)) if hits else None

    def _lookup_word_6d(self, tok: str) -> np.ndarray | None:
        ev = self._lookup_emo(tok)
        sv = self._lookup_space(tok)
        if ev is None and sv is None:
            return None
        return np.concatenate([
            ev if ev is not None else np.zeros(3, dtype=np.float64),
            sv if sv is not None else np.zeros(3, dtype=np.float64),
        ])

    def _apply_sensory_matrix(self, raw6: np.ndarray) -> np.ndarray:
        if float(np.linalg.norm(raw6)) < 1e-8:
            return raw6
        return np.tanh(self.W_sense @ raw6)

    def _update_word_6d(self, tok: str, target6: np.ndarray, lr_scale: float = 0.20) -> None:
        if len(tok) < 2:
            return
        if tok in self.neg_strength or tok in self.contrast_strength:
            return
        cnt = self.word_hits.get(tok, 0)
        eta = lr_scale / math.sqrt(1.0 + 0.12 * cnt)

        t_emo = np.clip(target6[:3], -1.0, 1.0)
        if float(np.linalg.norm(t_emo)) > 0.05 and tok not in self._anchored_emo:
            prev = self.word_emo.get(tok)
            prior = self._innate_emo_prior(tok)
            if prev is None:
                val = t_emo * 0.55 if prior is None else (0.55 * prior + 0.45 * t_emo)
            else:
                val = (1.0 - eta) * prev + eta * t_emo
                if prior is not None:
                    val = 0.78 * val + 0.22 * prior
            self.word_emo[tok] = np.clip(val, -1.0, 1.0)

        t_sp = np.clip(target6[3:6], -1.0, 1.0)
        if float(np.linalg.norm(t_sp)) > 0.05 and tok not in self._anchored_space:
            prev_s = self.word_space.get(tok)
            prior_s = self._innate_space_prior(tok)
            if prev_s is None:
                val_s = t_sp * 0.55 if prior_s is None else (0.55 * prior_s + 0.45 * t_sp)
            else:
                val_s = (1.0 - eta) * prev_s + eta * t_sp
                if prior_s is not None:
                    val_s = 0.78 * val_s + 0.22 * prior_s
            self.word_space[tok] = np.clip(val_s, -1.0, 1.0)

        self.word_hits[tok] = cnt + 1

    def learn_from_tokens(self, tokens: Sequence[str], lr_base: float = 0.18) -> None:
        uniq = list(dict.fromkeys(t for t in tokens if t))
        if len(uniq) < 2:
            return
        emo_vecs = [v for t in uniq if (v := self._lookup_emo(t)) is not None]
        sp_vecs = [v for t in uniq if (v := self._lookup_space(t)) is not None]
        sent_emo = np.clip(self._norm_weighted_mean(emo_vecs), -1.0, 1.0) if emo_vecs else np.zeros(3)
        sent_sp = np.clip(self._norm_weighted_mean(sp_vecs), -1.0, 1.0) if sp_vecs else np.zeros(3)
        sent6 = np.concatenate([sent_emo, sent_sp])
        if float(np.linalg.norm(sent6)) > 0.08:
            for t in uniq:
                self._update_word_6d(t, sent6, lr_scale=lr_base)
        self.stream_updates += 1

    def _raw_clause_6d_with_logic(self, clause: str, units: Sequence[tuple[str, np.ndarray, float]]) -> np.ndarray:
        """Evaluate a clause's 6D sensory vector respecting geometric negation operators O(α) & N^2 = I!"""
        vecs6: list[np.ndarray] = []
        for tok, M_op, _ in units:
            v6 = self._lookup_word_6d(tok)
            if v6 is not None:
                vecs6.append(M_op @ v6)
        # Include standalone innate chars ONLY if not already captured inside a negated unit
        covered_chars = "".join(u[0] for u in units)
        for ch in clause:
            if ch in covered_chars:
                continue
            if ch in self._anchored_emo or ch in self._anchored_space:
                v6 = self._lookup_word_6d(ch)
                if v6 is not None:
                    vecs6.append(v6)
        if not vecs6:
            return np.zeros(6, dtype=np.float64)
        return self._norm_weighted_mean(vecs6)

    def _update_operator_polarity_evidence(
        self,
        clauses: Sequence[str],
        clause_toks: Sequence[Sequence[str]],
        clause_units: Sequence[Sequence[tuple[str, np.ndarray, float]]],
        mapped_vecs: Sequence[np.ndarray],
    ) -> None:
        """Unbiased Operator Polarity Separation (+I vs N) using TWO pure algebraic laws:
          1) Leave-One-Out (LOO / 去成分): subtract `w` itself from context so y_{-w} has ZERO self-correlation,
             then test Δλ = cos(y_{-w}, +v_w) - cos(y_{-w}, N·v_w);
          2) C_2 Group Multiplication Probe (`O_q · N ≟ I`): when `q` sits right before origin `不/没`
             (e.g. `无不胜` vs `必须不败`), double negation flipping back to `+v_w` proves `O_q = N`,
             while staying at `N·v_w` proves `O_q = +I`!
        """
        n_c = len(clauses)
        for i in range(n_c):
            clause = clauses[i]
            units_i = clause_units[i]

            # Build candidate target list: both polarized multi-char tokens AND single innate sensory chars in clause
            targets: list[tuple[str, int, np.ndarray]] = []
            seen_pos: set[int] = set()
            for tok in clause_toks[i]:
                if tok and tok[0] in INNATE_NEG_ORIGINS:
                    # e.g. "不败" is already handled as C_2 probe (`q + 不 + 败`) at the root char "败"!
                    continue
                v_w = self._lookup_word_6d(tok)
                if v_w is not None and float(np.linalg.norm(v_w)) >= 0.24:
                    p = clause.find(tok)
                    if p >= 1 and p not in seen_pos:
                        targets.append((tok, p, v_w))
                        seen_pos.add(p)
            for p, ch in enumerate(clause):
                if p >= 1 and p not in seen_pos and (ch in self._anchored_emo or ch in self._anchored_space):
                    v_ch = self._lookup_word_6d(ch)
                    if v_ch is not None and float(np.linalg.norm(v_ch)) >= 0.24:
                        targets.append((ch, p, v_ch))
                        seen_pos.add(p)

            if not targets:
                continue

            # External neighboring clause vectors (contrast-aware!)
            ext_vecs: list[np.ndarray] = []
            if i + 1 < n_c and float(np.linalg.norm(mapped_vecs[i + 1])) > 0.14:
                c_next = self._clause_contrast_strength(clauses[i + 1], clause_toks[i + 1])
                v_nxt = self.negate_6d(mapped_vecs[i + 1], alpha=c_next) if c_next >= 0.45 else mapped_vecs[i + 1]
                ext_vecs.append(0.90 * v_nxt)
            if i > 0 and float(np.linalg.norm(mapped_vecs[i - 1])) > 0.14:
                c_cur = self._clause_contrast_strength(clause, clause_toks[i])
                v_prv = self.negate_6d(mapped_vecs[i - 1], alpha=c_cur) if c_cur >= 0.45 else mapped_vecs[i - 1]
                ext_vecs.append(0.55 * v_prv)

            for tok, pos, v_w in targets:
                # Leave-One-Out (去成分): collect all OTHER sensory units in clause i excluding `tok` + external clauses!
                loo_parts: list[np.ndarray] = list(ext_vecs)
                for u_tok, M_u, _ in units_i:
                    if u_tok == tok or tok in u_tok or u_tok in tok:
                        continue
                    v_u = self._lookup_word_6d(u_tok)
                    if v_u is not None and float(np.linalg.norm(v_u)) > 0.14:
                        loo_parts.append(M_u @ v_u)
                if not loo_parts:
                    continue
                y_loo = self._norm_weighted_mean(loo_parts)
                ny = float(np.linalg.norm(y_loo))
                nw = float(np.linalg.norm(v_w))
                if ny < 0.14 or nw < 0.24:
                    continue

                # Likelihood ratio between +I hypothesis (+v_w) and N hypothesis (N @ v_w)
                s_pos = float(np.dot(y_loo, v_w) / (ny * nw))
                s_neg = float(np.dot(y_loo, self.N_op @ v_w) / (ny * nw))
                diff = s_pos - s_neg  # > 0 => context aligns with +v_w; < 0 => context aligns with N·v_w!
                if abs(diff) < 0.16:
                    continue

                # Check C_2 Group Multiplication Probe FIRST: `q + (不/没) + w` (e.g. 无不胜 vs 必须不败)!
                prev1 = clause[pos - 1]
                if prev1 in INNATE_NEG_ORIGINS and pos >= 2:
                    # Extract candidate 1-char and 2-char prefix right before 不/没
                    probe_cands = [clause[pos - 2]]
                    if pos >= 3 and re.match(r"^[\u4e00-\u9fff]{2}$", clause[pos - 3 : pos - 1]):
                        probe_cands.append(clause[pos - 3 : pos - 1])
                    for q in probe_cands:
                        if not re.match(r"^[\u4e00-\u9fff]+$", q) or q in INNATE_NEG_ORIGINS:
                            continue
                        # Group table: O_q · N = +I (diff > 0 -> double negation!) => O_q = N (flip!)
                        #              O_q · N =  N (diff < 0 -> stays negated!)   => O_q = +I (align!)
                        if diff > 0.16:
                            self._prefix_flip_evidence[q] += min(1.5, abs(diff) * 1.2)
                        else:
                            self._prefix_align_evidence[q] += min(1.5, abs(diff) * 1.2)
                        if self._prefix_total.get(q, 0) >= 4:
                            self._recompute_neg_operator_strength(q)
                    continue

                # Direct LOO Polarity Test: `q + w` (1-char or 2-char prefix right before `w`)
                direct_cands: list[str] = []
                if re.match(r"^[\u4e00-\u9fff]$", prev1) and prev1 not in INNATE_NEG_ORIGINS:
                    direct_cands.append(prev1)
                if pos >= 2:
                    prev2 = clause[pos - 2 : pos]
                    if re.match(r"^[\u4e00-\u9fff]{2}$", prev2) and prev2[0] not in INNATE_NEG_ORIGINS and prev2[1] not in INNATE_NEG_ORIGINS:
                        direct_cands.append(prev2)

                for q in direct_cands:
                    if q in self._anchored_emo or q in self._anchored_space or q in self._anchored_time:
                        continue
                    if diff < -0.16:
                        # y_{-w} aligned with N·v_w -> `q` FLIPPED `w`!
                        self._prefix_flip_evidence[q] += min(1.2, abs(diff))
                    else:
                        # y_{-w} aligned with +v_w -> `q` PRESERVED `w`!
                        self._prefix_align_evidence[q] += min(1.2, abs(diff))
                    if self._prefix_total.get(q, 0) >= 4:
                        self._recompute_neg_operator_strength(q)

    def train_step_text(
        self,
        text: str,
        *,
        tokenize_fn: Callable[[str], Sequence[str]] | None = None,
        lr_word: float = 0.20,
        lr_matrix: float = 0.04,
        td_gamma: float = 0.72,
    ) -> NeuromodulationSignal:
        """Online Trainable Step with Geometric Logic (Involution N^2=I, Self-Learned Operators,
        Contrapositive Dual Training `(A->B) <=> (~B->~A)`, and Homeostatic Plasticity Gate!).
        """
        clauses = [c.strip() for c in re.split(r"[，,；;。！？!?\n]+", text or "") if len(c.strip()) >= 2]
        tok_getter = tokenize_fn or (lambda s: re.findall(r"[\u4e00-\u9fff]{2,4}", s))

        if not clauses:
            z6 = np.zeros(6, dtype=np.float64)
            snap = SensorySnapshot(0.0, np.zeros(3), np.zeros(3), 0.0, "平和自然")
            return NeuromodulationSignal(0.0, 0.0, 0.0, False, z6, z6, snap)

        clause_toks = [list(dict.fromkeys(tok_getter(c))) for c in clauses]
        clause_units = [self._parse_clause_logic_units(c, ts) for c, ts in zip(clauses, clause_toks)]
        raw_vecs = [self._raw_clause_6d_with_logic(c, us) for c, us in zip(clauses, clause_units)]
        mapped_vecs = [self._apply_sensory_matrix(v) for v in raw_vecs]

        # Feed unbiased Leave-One-Out (LOO) + C_2 Group Multiplication Probe to separate +I vs N!
        self._update_operator_polarity_evidence(clauses, clause_toks, clause_units, mapped_vecs)

        # Pathway A + B: Logic-Aware Sequential Propagation!
        # Crucial algebraic property: if word `w` is under negation operator M_op (e.g. "不要悲观" -> M_op = N),
        # updating `w` from clause target `T` applies the INVERSE operator `M_op^T @ T` (for N, N^T = N)!
        # Thus `¬(悲观) → 胜` automatically updates `悲观 ← N(胜)` (NEGATIVE!), NEVER positive!
        for i in range(len(clauses)):
            vi = mapped_vecs[i]
            if float(np.linalg.norm(vi)) > 0.12:
                for tok, M_op, _ in clause_units[i]:
                    self._update_word_6d(tok, M_op.T @ vi, lr_scale=lr_word * 0.55)

            if i + 1 < len(clauses):
                vj = mapped_vecs[i + 1]
                ni, nj = float(np.linalg.norm(vi)), float(np.linalg.norm(vj))
                if ni > 0.14 and nj > 0.14:
                    cos_ij = float(np.dot(vi, vj) / (ni * nj))
                    self._observe_contrast_pivot(clauses[i + 1], clause_toks[i + 1], cos_ij)

                c_str = self._clause_contrast_strength(clauses[i + 1], clause_toks[i + 1])
                if c_str >= 0.45:
                    # Contrastive XOR Pivot ("但是" & self-learned 然而/却/不过): apply N_op across boundary!
                    if nj > 0.14:
                        opp_target = self.negate_6d(vj, alpha=c_str) * 0.75
                        for tok, M_op, _ in clause_units[i]:
                            self._update_word_6d(tok, M_op.T @ opp_target, lr_scale=lr_word * 0.85)
                    if ni > 0.14:
                        opp_next = self.negate_6d(vi, alpha=c_str) * 0.75
                        for tok, M_op, _ in clause_units[i + 1]:
                            self._update_word_6d(tok, M_op.T @ opp_next, lr_scale=lr_word * 0.65)
                else:
                    # Temporal TD Outcome Back-Propagation with exact inverse-negation operator `M_op^T`!
                    if nj > 0.14:
                        td_target = td_gamma * vj
                        for tok, M_op, _ in clause_units[i]:
                            self._update_word_6d(tok, M_op.T @ td_target, lr_scale=lr_word * 0.80)

        # Pathway C: Forward Modus Ponens (`W_trans`) + Backward Contrapositive Dual (`W_contra`)!
        n_c = len(clauses)
        if n_c >= 3:
            s0 = mapped_vecs[0]
            s1 = self._norm_weighted_mean(mapped_vecs[1:-1])
            s2 = mapped_vecs[-1]
            prem_units = [u for us in clause_units[:-1] for u in us]
        elif n_c == 2:
            s0 = mapped_vecs[0]
            s1 = mapped_vecs[0]
            s2 = mapped_vecs[1]
            prem_units = clause_units[0]
        else:
            s0 = mapped_vecs[0]
            s1 = mapped_vecs[0]
            s2 = mapped_vecs[0]
            prem_units = clause_units[0]

        x12 = np.concatenate([s0, s1])
        pred_end = np.tanh(self.W_trans @ x12 + self.b_trans)
        delta = s2 - pred_end

        s2_norm = float(np.linalg.norm(s2))
        x_norm = float(np.linalg.norm(x12))
        surprise = float(np.linalg.norm(delta)) if (n_c >= 2 and s2_norm > 0.10) else 0.0

        if n_c >= 2 and s2_norm > 0.10 and x_norm > 0.08:
            # 1) Forward Modus Ponens update: (s0, s1) -> s2
            d_z = delta * (1.0 - pred_end * pred_end)
            self.W_trans = np.clip(self.W_trans + lr_matrix * np.outer(d_z, x12), -2.5, 2.5)
            self.b_trans = np.clip(self.b_trans + lr_matrix * 0.5 * d_z, -1.0, 1.0)

            # 2) Contrapositive Dual Update `(s0 ∧ s1 -> s2) <=> (s0 ∧ ¬s2 -> ¬s1)`!
            #    Trains W_contra for backward prescription / Modus Tollens at ZERO extra data cost!
            if float(np.linalg.norm(s1)) > 0.10:
                not_s2 = self.N_op @ s2
                not_s1 = self.N_op @ s1
                xc12 = np.concatenate([s0, not_s2])
                pred_not_s1 = np.tanh(self.W_contra @ xc12 + self.b_contra)
                d_c = (not_s1 - pred_not_s1) * (1.0 - pred_not_s1 * pred_not_s1)
                self.W_contra = np.clip(self.W_contra + lr_matrix * np.outer(d_c, xc12), -2.5, 2.5)
                self.b_contra = np.clip(self.b_contra + lr_matrix * 0.5 * d_c, -1.0, 1.0)

            # 3) Cross-axis readout matrix `W_sense` gentle refinement
            raw_end = raw_vecs[-1]
            if float(np.linalg.norm(raw_end)) > 0.10:
                self.W_sense = np.clip(
                    self.W_sense + (lr_matrix * 0.25) * np.outer(d_z, raw_end) - 0.002 * (self.W_sense - np.eye(6)),
                    -2.0,
                    2.0,
                )

            # 4) Logic-aware surprise credit assignment into premise words (with exact M_op^T!)
            if surprise > 0.22:
                grad_x12 = self.W_trans.T @ d_z
                nudge6 = np.clip(0.5 * (grad_x12[:6] + grad_x12[6:]), -0.8, 0.8)
                target_prem = s2 * 0.65 + nudge6 * 0.35
                for tok, M_op, _ in prem_units[:8]:
                    self._update_word_6d(tok, M_op.T @ target_prem, lr_scale=lr_word * 0.50)

            self.matrix_updates += 1
            self.ema_surprise = 0.96 * self.ema_surprise + 0.04 * surprise if self.matrix_updates > 1 else surprise
            if len(self.surprise_history) < 30000:
                self.surprise_history.append(surprise)

        all_toks = list(dict.fromkeys(t for ts in clause_toks for t in ts))
        snap = self.sense_tokens(all_toks)
        peak_mag = max((float(np.linalg.norm(v)) for v in mapped_vecs), default=0.0)
        intensity = 0.55 * peak_mag + 0.45 * snap.magnitude

        gate_logit = float(self.w_gate[0] * intensity + self.w_gate[1] * surprise + self.w_gate[2])
        plasticity = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, gate_logit))))
        should_sculpt = plasticity >= 0.50

        # Homeostatic bias self-calibration
        self.ema_sculpt_rate = 0.97 * self.ema_sculpt_rate + 0.03 * (1.0 if should_sculpt else 0.0)
        self.w_gate[2] = float(np.clip(self.w_gate[2] + 0.08 * (self.target_plasticity_rate - self.ema_sculpt_rate), -6.0, 2.0))

        self.stream_updates += 1
        return NeuromodulationSignal(
            intensity=round(intensity, 4),
            surprise=round(surprise, 4),
            plasticity=round(plasticity, 4),
            should_sculpt_weights=should_sculpt,
            pred_end_6d=pred_end,
            actual_end_6d=s2,
            sense=snap,
        )

    def sense_tokens(self, tokens: Sequence[str]) -> SensorySnapshot:
        emo_list = [v for t in tokens if (v := self._lookup_emo(t)) is not None]
        sp_list = [v for t in tokens if (v := self._lookup_space(t)) is not None]
        tm_list = [v for t in tokens if (v := self._lookup_time(t)) is not None]

        raw_emo = self._norm_weighted_mean(emo_list) if emo_list else np.zeros(3, dtype=np.float64)
        raw_sp = self._norm_weighted_mean(sp_list) if sp_list else np.zeros(3, dtype=np.float64)
        mapped6 = self._apply_sensory_matrix(np.concatenate([raw_emo, raw_sp]))
        emo, space = mapped6[:3], mapped6[3:6]

        if tm_list:
            tm_w = [abs(x) + 1e-3 for x in tm_list]
            tm = float(sum(x * w for x, w in zip(tm_list, tm_w)) / sum(tm_w))
        else:
            tm = 0.0

        mag = float(np.linalg.norm(emo) + 0.4 * np.linalg.norm(space))
        v, a, d = float(emo[0]), float(emo[1]), float(emo[2])
        if mag < 0.12:
            label = "平和自然"
        elif v >= 0.25 and a >= 0.25:
            label = "昂扬明快"
        elif v >= 0.20:
            label = "温和舒朗"
        elif v <= -0.25 and a >= 0.25 and d >= 0.15:
            label = "剑拔弩张"
        elif v <= -0.25 and d <= -0.15:
            label = "低沉紧迫"
        elif v <= -0.20:
            label = "沉郁叹惋"
        elif a >= 0.30:
            label = "紧凑急切"
        else:
            label = "平稳叙事"
        return SensorySnapshot(time_1d=round(tm, 3), space_3d=space, emo_3d=emo, magnitude=round(mag, 3), mood_label=label)

    def superpose_output_force(self, event_sense: SensorySnapshot, user_sense: SensorySnapshot) -> SensorySnapshot:
        emo_out = np.clip(event_sense.emo_3d + 0.45 * user_sense.emo_3d + 0.30 * self.self_taste, -1.0, 1.0)
        sp_out = np.clip(event_sense.space_3d + 0.30 * user_sense.space_3d, -1.0, 1.0)
        tm_out = float(np.clip(event_sense.time_1d + 0.25 * user_sense.time_1d, -1.0, 1.0))
        mag = float(np.linalg.norm(emo_out) + 0.4 * np.linalg.norm(sp_out))
        v, a, d = float(emo_out[0]), float(emo_out[1]), float(emo_out[2])
        if mag < 0.18:
            label = "平静坦诚"
        elif v >= 0.30 and a >= 0.25:
            label = "热忱有劲"
        elif v >= 0.20:
            label = "温和亲切"
        elif v <= -0.22 and a >= 0.25:
            label = "凝重锋利"
        elif v <= -0.20:
            label = "共情沉稳"
        else:
            label = "娓娓道来"
        return SensorySnapshot(time_1d=round(tm_out, 3), space_3d=sp_out, emo_3d=emo_out, magnitude=round(mag, 3), mood_label=label)

    def transition_connector(self, prev_s: SensorySnapshot, next_s: SensorySnapshot) -> str:
        n1, n2 = float(np.linalg.norm(prev_s.space_3d)), float(np.linalg.norm(next_s.space_3d))
        cos_sp = float(np.dot(prev_s.space_3d, next_s.space_3d) / (n1 * n2)) if (n1 > 0.05 and n2 > 0.05) else 0.0
        dv = float(next_s.emo_3d[0] - prev_s.emo_3d[0])
        dt = float(next_s.time_1d - prev_s.time_1d)
        if dv >= 0.28:
            return "紧接着局面一转，"
        if dv <= -0.28 or cos_sp < -0.25:
            return "不过话锋一转，"
        if dt >= 0.20:
            return "再往后，"
        if cos_sp > 0.25:
            return "顺着这个脉络，"
        return "另外，"

    def _sense_clause_6d(self, clause: str, tokenize_fn: Callable[[str], Sequence[str]] | None = None) -> tuple[np.ndarray, str]:
        toks = list(tokenize_fn(clause)) if tokenize_fn is not None else re.findall(r"[\u4e00-\u9fff]{2,4}", clause)
        units = self._parse_clause_logic_units(clause, toks)
        raw6 = self._raw_clause_6d_with_logic(clause, units)
        vec6 = self._apply_sensory_matrix(raw6)
        emo, sp = vec6[:3], vec6[3:6]
        tags: list[str] = []
        if emo[0] >= 0.22:
            tags.append("正向")
        elif emo[0] <= -0.22:
            tags.append("危困")
        if emo[2] >= 0.22:
            tags.append("强压")
        elif emo[2] <= -0.22:
            tags.append("弱势")
        if sp[0] >= 0.22:
            tags.append("进击")
        elif sp[0] <= -0.22:
            tags.append("退守")
        if sp[1] >= 0.22:
            tags.append("扩开")
        elif sp[1] <= -0.22:
            tags.append("收拢")
        if sp[2] >= 0.22:
            tags.append("上升")
        elif sp[2] <= -0.22:
            tags.append("下滑")
        label = "/".join(tags[:3]) if tags else "平稳"
        return vec6, label

    def sense_text_trajectory(
        self,
        text: str,
        *,
        tokenize_fn: Callable[[str], Sequence[str]] | None = None,
        is_premise_only: bool = False,
    ) -> SensoryTrajectory:
        clauses = [c.strip() for c in re.split(r"[，,；;。！？!?\n]+", text or "") if len(c.strip()) >= 3]
        if not clauses:
            z6 = np.zeros(6, dtype=np.float64)
            return SensoryTrajectory(z6, z6, z6, z6, z6, np.zeros(30), np.zeros(18), ("平稳", "平稳", "平稳"))

        if is_premise_only:
            if len(clauses) == 1:
                c = clauses[0]
                mid = max(1, len(c) // 2)
                c_start, c_turn = c[:mid], c[mid:]
            else:
                split = max(1, len(clauses) // 2)
                c_start = "，".join(clauses[:split])
                c_turn = "，".join(clauses[split:])
            s0, l0 = self._sense_clause_6d(c_start, tokenize_fn)
            s1, l1 = self._sense_clause_6d(c_turn, tokenize_fn)
            s2, l2 = np.zeros(6, dtype=np.float64), "待推演"
        else:
            n = len(clauses)
            if n == 1:
                c = clauses[0]
                k1, k2 = max(1, len(c) // 3), max(2, 2 * len(c) // 3)
                c_start, c_turn, c_end = c[:k1], c[k1:k2], c[k2:]
            elif n == 2:
                c_start, c_turn, c_end = clauses[0], clauses[0] + "，" + clauses[1], clauses[1]
            else:
                c_start = clauses[0]
                c_turn = "，".join(clauses[1:-1])
                c_end = clauses[-1]
            s0, l0 = self._sense_clause_6d(c_start, tokenize_fn)
            s1, l1 = self._sense_clause_6d(c_turn, tokenize_fn)
            s2, l2 = self._sense_clause_6d(c_end, tokenize_fn)

        d1 = s1 - s0
        d2 = s2 - s1
        raw_full = np.concatenate([s0, s1, s2, 0.70 * d1, 0.70 * d2])
        nf = float(np.linalg.norm(raw_full))
        traj_full = raw_full / nf if nf > 1e-9 else raw_full

        raw_prem = np.concatenate([s0, s1, 0.70 * d1])
        np_norm = float(np.linalg.norm(raw_prem))
        traj_prem = raw_prem / np_norm if np_norm > 1e-9 else raw_prem

        return SensoryTrajectory(
            start_6d=s0,
            turn_6d=s1,
            end_6d=s2,
            delta1_6d=d1,
            delta2_6d=d2,
            traj_full_30d=traj_full,
            traj_premise_18d=traj_prem,
            phase_labels=(l0, l1, l2),
        )

    def set_taste(self, preset_or_vec: str | Sequence[float]) -> None:
        presets = {
            "friend": (0.80, 0.10, 0.35),
            "storyteller": (0.50, 0.45, 0.85),
            "sharp": (-0.15, 0.85, 0.35),
            "calm": (0.15, -0.35, -0.30),
        }
        vec = presets.get(preset_or_vec, presets["friend"]) if isinstance(preset_or_vec, str) else tuple(float(x) for x in preset_or_vec)
        self.self_taste = np.clip(np.array(vec, dtype=np.float64), -1.0, 1.0)

    def learned_operators_report(self) -> dict[str, Any]:
        learned_neg = {
            k: v for k, v in sorted(self.neg_strength.items(), key=lambda x: -x[1])
            if k not in INNATE_NEG_ORIGINS
        }
        learned_aff = {
            k: v for k, v in sorted(self.aff_strength.items(), key=lambda x: -x[1])
        }
        learned_con = {
            k: v for k, v in sorted(self.contrast_strength.items(), key=lambda x: -x[1])
            if k not in INNATE_CONTRAST_ORIGINS
        }
        return {
            "innate_neg_origins": sorted(INNATE_NEG_ORIGINS),
            "self_learned_neg_operators_N": dict(list(learned_neg.items())[:20]),
            "self_learned_aff_operators_I": dict(list(learned_aff.items())[:20]),
            "innate_contrast_origins": sorted(INNATE_CONTRAST_ORIGINS),
            "self_learned_contrast_operators": dict(list(learned_con.items())[:15]),
        }

    def summary_stats(self) -> dict[str, Any]:
        return {
            "innate_origin_chars": len(self._anchored_emo) + len(self._anchored_space) + len(self._anchored_time),
            "innate_neg_origins": len(INNATE_NEG_ORIGINS),
            "self_learned_neg_ops": len(self.neg_strength) - len(INNATE_NEG_ORIGINS),
            "self_learned_contrast_ops": len(self.contrast_strength) - len(INNATE_CONTRAST_ORIGINS),
            "learned_emo_words": len(self.word_emo),
            "learned_space_words": len(self.word_space),
            "learned_time_words": len(self.word_time),
            "stream_updates": self.stream_updates,
            "matrix_updates": self.matrix_updates,
            "ema_surprise": round(self.ema_surprise, 4),
            "ema_sculpt_rate": round(self.ema_sculpt_rate, 4),
            "w_gate": [round(float(x), 3) for x in self.w_gate],
            "self_taste": [round(float(x), 3) for x in self.self_taste],
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "version": "trainable_sensory_logic_v3",
            "word_emo": self.word_emo,
            "word_space": self.word_space,
            "word_time": self.word_time,
            "word_hits": self.word_hits,
            "neg_strength": self.neg_strength,
            "aff_strength": self.aff_strength,
            "op_eigenvalue": self.op_eigenvalue,
            "contrast_strength": self.contrast_strength,
            "neg_origin_slots": dict(self._neg_origin_slots),
            "W_sense": self.W_sense,
            "W_trans": self.W_trans,
            "b_trans": self.b_trans,
            "W_contra": self.W_contra,
            "b_contra": self.b_contra,
            "w_gate": self.w_gate,
            "target_plasticity_rate": self.target_plasticity_rate,
            "ema_sculpt_rate": self.ema_sculpt_rate,
            "ema_surprise": self.ema_surprise,
            "self_taste": self.self_taste,
            "stream_updates": self.stream_updates,
            "matrix_updates": self.matrix_updates,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "DynamicSensoryOrgan":
        org = cls(target_plasticity_rate=float(state.get("target_plasticity_rate", 0.30)))
        org.word_emo = state["word_emo"]
        org.word_space = state["word_space"]
        org.word_time = state["word_time"]
        org.word_hits = state["word_hits"]
        if "neg_strength" in state:
            org.neg_strength = dict(state["neg_strength"])
            org.aff_strength = dict(state.get("aff_strength", {}))
            org.op_eigenvalue = dict(state.get("op_eigenvalue", {}))
            org.contrast_strength = dict(state["contrast_strength"])
            org._neg_origin_slots = defaultdict(int, state.get("neg_origin_slots", {}))
        if "W_sense" in state:
            org.W_sense = state["W_sense"]
            org.W_trans = state["W_trans"]
            org.b_trans = state["b_trans"]
            org.w_gate = state["w_gate"]
            org.ema_sculpt_rate = float(state.get("ema_sculpt_rate", 0.30))
            org.ema_surprise = float(state.get("ema_surprise", 0.0))
            org.matrix_updates = int(state.get("matrix_updates", 0))
        if "W_contra" in state:
            org.W_contra = state["W_contra"]
            org.b_contra = state["b_contra"]
        org.self_taste = state["self_taste"]
        org.stream_updates = int(state.get("stream_updates", 0))
        return org

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self.to_state(), f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "DynamicSensoryOrgan":
        with Path(path).open("rb") as f:
            return cls.from_state(pickle.load(f))
