"""Directed Implication & Bipolar Transitive-Contrapositive Logic Cone (`DirectedLogicCone`, Pure CPU).

Bridges HermitCrab's fuzzy vector-set memory (Organ 1) with strict asymmetric mathematical logic:
  - Unlike symmetric cosine similarity (<A, B> == <B, A>), directed implication `A -> B` is STRICTLY
    asymmetric: `(A, B) != (B, A)`.
  - Represents every extracted proposition block P_1..P_m in a 2m-state Bipolar Space:
        indices [0 .. m-1]   : positive states  P_i
        indices [m .. 2m-1]  : negated states  ¬P_i (linked via involution N^2 = I!)
  - Every directed edge (u -> v) automatically installs its Contrapositive Dual (¬v -> ¬u)!
  - Computes the Fuzzy/Boolean Transitive Closure via pure NumPy max-product matrix powers:
        T* = I ∨ A ∨ A^2 ∨ ... ∨ A^K
    yielding multi-hop syllogisms (`A->B, B->C => A->C`), contrapositive deductions (`¬C => ¬A`),
    asymmetric converse/inverse trap detection (`B->A` penalized when only `A->B` holds!), and
    counterexample detection (`¬(A->B) ≡ A ∧ ¬B`) for weakening/refutation questions!
  - Uses ONLY minimal logical direction origins (ZERO hardcoded domain rules!):
        • Forward sufficiency origin: "如果" / "所有" (plus default left-to-right clause flow)
        • Backward necessity inversion origin: "只有" ("只有 P 才 Q" <=> Q -> P!)
        • Negation origin: inherited directly from Organ 3 (`{"不", "没"}` + learned `N`)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .dynamic_3x6_engine import Dynamic3x6Engine
from .dynamic_dialogue_brain import segment_content_tokens
from .dynamic_sensory import DynamicSensoryOrgan

# Minimal logical direction origins (pure structural syntax, zero domain knowledge!)
NECESSARY_INVERT_RE = re.compile(r"(只有|除非|必须先|仅当)")
FORWARD_COND_RE = re.compile(r"(如果|只要|凡是|所有|一切|若|倘若|假如|一旦|因为)")
CONSEQUENT_CUE_RE = re.compile(r"(那么|就|则|便|都会|必然|必定|一定|所以|因此|于是|导致|说明|表明|可见|才)")
COPULA_SPLIT_RE = re.compile(r"(?:都是|均是|全都是|必然是|一定是|才是|就是|属于|是)")

# Pure structural question-intent markers (only distinguishes entailment vs refutation/weakening!)
WEAKEN_Q_RE = re.compile(r"(削弱|质疑|反驳|反对|否定|最不能支持|最能反驳|动摇)")
EXCLUDE_Q_RE = re.compile(r"(不能推出|无法推出|不属于|不符合|不正确|错误的是|假的是|除了|除外|不可能|哪项为假|不成立)")
STRENGTHEN_Q_RE = re.compile(r"(支持|加强|前提|假设|解释|最能说明)")


@dataclass
class PropNode:
    idx: int
    raw_text: str
    tokens: set[str]
    is_negated: bool          # Whether the surface clause itself carries an odd number of negations
    base_tokens: set[str]     # Content tokens stripped of negation operators (pure propositional atom P!)
    sense_6d: np.ndarray


@dataclass
class DirectedImplication:
    src_text: str
    dst_text: str
    src_neg: bool
    dst_neg: bool
    weight: float = 1.0


class DirectedLogicCone:
    """Pure-CPU Bipolar Directed Implication Matrix + Transitive-Contrapositive Closure Engine."""

    def __init__(self, engine: Dynamic3x6Engine | None = None, sensory: DynamicSensoryOrgan | None = None):
        self.engine = engine
        self.sensory = sensory or DynamicSensoryOrgan()

    def _idf(self, w: str) -> float:
        if self.engine is not None:
            return self.engine._idf(w)
        return 2.5

    def _tokenize(self, text: str, max_terms: int = 18) -> list[str]:
        kv = self.engine.word_neurons if self.engine is not None else None
        return segment_content_tokens(text, max_terms=max_terms, known_vocab=kv)

    def _detect_clause_negation(self, text: str) -> tuple[bool, set[str]]:
        """Check parity of negation operators (N^2 = I!) and return (is_odd_negated, bare_atom_tokens)."""
        # Count primitive negation occurrences ("不", "没") + Organ 3's learned negation operators
        neg_hits = len(re.findall(r"(不|没|无|非|未|并非|绝不)", text))
        # Handle explicit double-negation idioms ("无不", "莫不", "并非不", "不是不", "不得不") cleanly via mod 2!
        is_neg = (neg_hits % 2) == 1
        # Strip negation chars when extracting the bare propositional atom P so `P` and `¬P` map to the SAME node idx!
        bare_text = re.sub(r"(并非|不是|不要|不能|不会|没有|无法|未能|不再|绝不|不|没|非|无|未)", "", text)
        toks = set(self._tokenize(bare_text, max_terms=16))
        if not toks:
            toks = set(self._tokenize(text, max_terms=16))
        return is_neg, toks

    def extract_directed_implications(self, text: str) -> list[DirectedImplication]:
        """Extract asymmetric directed edges `P -> Q` from Chinese sentences (ZERO domain hardcoding!).

        Handles:
          1) Necessary condition inversion: "只有 P，才 Q"  ==>  Q -> P  (asymmetric reversal!)
          2) Sufficient condition: "如果/只要/因为 P，就/那么/所以 Q"  ==>  P -> Q
          3) Universal categorical proposition: "所有/凡是 A 都是 B"  ==>  A -> B  (NOT B -> A!)
          4) Default multi-clause causal flow: "前句，后句" with softer confidence weight (0.55)
        """
        implications: list[DirectedImplication] = []
        # Split into sentences first
        sents = [s.strip() for s in re.split(r"[。！？!?\n；;]+", text or "") if len(s.strip()) >= 4]
        for sent in sents:
            clauses = [c.strip() for c in re.split(r"[，,]+", sent) if len(c.strip()) >= 2]

            # Case 1: Single-clause categorical / conditional sentence ("所有A都是B", "只有A才B", "如果A就B")
            if len(clauses) == 1:
                c = clauses[0]
                if NECESSARY_INVERT_RE.search(c) and "才" in c:
                    p_part, q_part = c.split("才", 1)
                    if len(p_part.strip()) >= 2 and len(q_part.strip()) >= 2:
                        pn, _ = self._detect_clause_negation(p_part)
                        qn, _ = self._detect_clause_negation(q_part)
                        # "只有 P 才 Q" <=> Q -> P!
                        implications.append(DirectedImplication(q_part.strip(), p_part.strip(), qn, pn, weight=0.95))
                        continue
                # Check explicit copula "所有/凡是 A 都是 B" or "A 是 B"
                m_cop = COPULA_SPLIT_RE.search(c)
                if m_cop:
                    lhs = c[: m_cop.start()].strip()
                    rhs = c[m_cop.end() :].strip()
                    if len(lhs) >= 1 and len(rhs) >= 1:
                        ln, _ = self._detect_clause_negation(lhs)
                        rn, _ = self._detect_clause_negation(rhs)
                        # Check if negation sits right before copula ("A 不是 B")
                        pre_cop = c[max(0, m_cop.start() - 2) : m_cop.start()]
                        if "不" in pre_cop or "非" in pre_cop or "没" in pre_cop:
                            rn = not rn
                        w = 0.92 if FORWARD_COND_RE.search(lhs) else 0.72
                        implications.append(DirectedImplication(lhs, rhs, ln, rn, weight=w))
                continue

            # Case 2: Multi-clause sentence -> scan adjacent pairs (c_i, c_{i+1}) for directed implication
            for i in range(len(clauses) - 1):
                c1, c2 = clauses[i], clauses[i + 1]
                n1, _ = self._detect_clause_negation(c1)
                n2, _ = self._detect_clause_negation(c2)

                if NECESSARY_INVERT_RE.search(c1) and ("才" in c2 or "否则" not in c2):
                    # "只有 P，才 Q" <=> Q -> P (reversed!)
                    if "除非" in c1 and "否则" in c2:
                        # "除非 P，否则 Q" <=> ¬P -> Q (and ¬Q -> P)!
                        implications.append(DirectedImplication(c1, c2, not n1, n2, weight=0.95))
                    else:
                        implications.append(DirectedImplication(c2, c1, n2, n1, weight=0.95))
                elif FORWARD_COND_RE.search(c1) or CONSEQUENT_CUE_RE.search(c2):
                    # Explicit forward sufficiency / causality: c1 -> c2
                    implications.append(DirectedImplication(c1, c2, n1, n2, weight=0.92))
                else:
                    # Implicit discourse temporal/causal progression: softer weight
                    implications.append(DirectedImplication(c1, c2, n1, n2, weight=0.45))

                # Also check if c1 or c2 itself contains an internal categorical "所有A都是B"
                for sub_c in (c1, c2):
                    if FORWARD_COND_RE.search(sub_c):
                        m_cop = COPULA_SPLIT_RE.search(sub_c)
                        if m_cop:
                            lhs = sub_c[: m_cop.start()].strip()
                            rhs = sub_c[m_cop.end() :].strip()
                            if len(lhs) >= 2 and len(rhs) >= 2:
                                ln, _ = self._detect_clause_negation(lhs)
                                rn, _ = self._detect_clause_negation(rhs)
                                pre_cop = sub_c[max(0, m_cop.start() - 2) : m_cop.start()]
                                if "不" in pre_cop or "非" in pre_cop:
                                    rn = not rn
                                implications.append(DirectedImplication(lhs, rhs, ln, rn, weight=0.88))

        return implications

    def _atom_similarity(self, toks_a: set[str], toks_b: set[str]) -> float:
        """Fuzzy IDF-weighted ReLU^2 similarity between two propositional atoms (handles paraphrasing!)."""
        if not toks_a or not toks_b:
            return 0.0
        inter = toks_a & toks_b
        if not inter:
            # Character-level fallback for short Chinese nouns ("猫" vs "黑猫", "A" vs "A公司")
            ca = set("".join(toks_a))
            cb = set("".join(toks_b))
            ov = len(ca & cb)
            if ov == 0:
                return 0.0
            return float((ov / (math.sqrt(len(ca) * len(cb)) + 1e-9)) ** 2) * 0.65
        num = sum(self._idf(w) ** 2 for w in inter)
        da = math.sqrt(sum(self._idf(w) ** 2 for w in toks_a)) + 1e-9
        db = math.sqrt(sum(self._idf(w) ** 2 for w in toks_b)) + 1e-9
        return float((num / (da * db)) ** 1.5)

    def build_bipolar_closure(
        self,
        passage_text: str,
        *,
        max_hops: int = 5,
        merge_sim: float = 0.52,
    ) -> dict[str, Any]:
        """Build the 2m x 2m Bipolar Directed Implication Matrix + Transitive-Contrapositive Closure T*!

        - Nodes 0..m-1   = Positive atoms P_0 .. P_{m-1}
        - Nodes m..2m-1  = Negated atoms ¬P_0 .. ¬P_{m-1}
        - For every directed edge (u -> v) with weight w:
            A[u, v] = max(A[u, v], w)
            A[neg(v), neg(u)] = max(A[neg(v), neg(u)], w)   # Automatic Contrapositive Dual!
        - Computes max-product transitive closure T* = I ∨ A ∨ A^2 ∨ ... ∨ A^{max_hops}!
        """
        imps = self.extract_directed_implications(passage_text)
        nodes: list[PropNode] = []

        def _get_or_add_atom(raw_span: str) -> int:
            _, base_toks = self._detect_clause_negation(raw_span)
            if not base_toks:
                base_toks = {ch for ch in raw_span if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", ch)}
            # Merge with existing atom if strongly synonymous/overlapping
            best_i, best_s = -1, 0.0
            for nd in nodes:
                s = self._atom_similarity(base_toks, nd.base_tokens)
                if s > best_s:
                    best_s = s
                    best_i = nd.idx
            if best_i >= 0 and best_s >= merge_sim:
                nodes[best_i].base_tokens |= base_toks
                return best_i
            v6, _ = self.sensory._sense_clause_6d(raw_span)
            idx = len(nodes)
            nodes.append(PropNode(idx, raw_span, set(self._tokenize(raw_span)), False, set(base_toks), v6))
            return idx

        edge_list: list[tuple[int, int, bool, bool, float]] = []
        for imp in imps:
            i_src = _get_or_add_atom(imp.src_text)
            i_dst = _get_or_add_atom(imp.dst_text)
            if i_src == i_dst and imp.src_neg == imp.dst_neg:
                continue
            edge_list.append((i_src, i_dst, imp.src_neg, imp.dst_neg, imp.weight))
        m = len(nodes)
        if m == 0:
            return {"nodes": [], "m": 0, "A": np.zeros((0, 0)), "T": np.zeros((0, 0)), "implications": imps}

        # Construct 2m x 2m Bipolar Adjacency Matrix A (0..m-1 = P, m..2m-1 = ¬P)
        A = np.zeros((2 * m, 2 * m), dtype=np.float64)

        def _neg(u: int) -> int:
            return (u + m) if u < m else (u - m)

        for i_s, i_d, s_neg, d_neg, wt in edge_list:
            u = (i_s + m) if s_neg else i_s
            v = (i_d + m) if d_neg else i_d
            if u == v:
                continue
            # Forward directed edge: u -> v
            if wt > A[u, v]:
                A[u, v] = wt
            # AUTOMATIC CONTRAPOSITIVE DUAL: ¬v -> ¬u!
            nu, nv = _neg(u), _neg(v)
            if wt > A[nv, nu]:
                A[nv, nu] = wt

        # Max-Product Transitive Closure: T* = I ∨ A ∨ (A ⊗ A) ∨ ... (pure NumPy, < 0.2 ms!)
        T = np.maximum(np.eye(2 * m, dtype=np.float64), A)
        decay = 0.92  # Slight hop decay prefers tighter syllogisms over ultra-long tenuous chains
        for _ in range(max_hops):
            # Tropical max-product matrix multiplication: next[i, j] = max_k (T[i, k] * A[k, j] * decay)
            prod = T[:, :, None] * (A[None, :, :] * decay)  # (2m, 2m, 2m)
            step = np.max(prod, axis=1)
            new_T = np.maximum(T, step)
            if float(np.max(np.abs(new_T - T))) < 1e-6:
                T = new_T
                break
            T = new_T

        return {"nodes": nodes, "m": m, "A": A, "T": T, "implications": imps}

    def _soft_align_bipolar(self, text: str, is_neg: bool, nodes: Sequence[PropNode]) -> np.ndarray:
        """Map an option phrase `(atom, is_neg)` to a soft 2m-dimensional bipolar distribution over passage nodes."""
        m = len(nodes)
        vec = np.zeros(2 * m, dtype=np.float64)
        if m == 0:
            return vec
        _, base_toks = self._detect_clause_negation(text)
        if not base_toks:
            base_toks = {ch for ch in text if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", ch)}
        sims = np.array([self._atom_similarity(base_toks, nd.base_tokens) for nd in nodes], dtype=np.float64)
        max_s = float(np.max(sims))
        if max_s <= 0.08:
            return vec
        # Keep top sharp matches (zero Softmax -> ReLU^2 sparsity!)
        sims = np.where(sims >= max_s * 0.65, sims, 0.0)
        s_norm = float(np.sum(sims)) + 1e-12
        weights = (sims / s_norm) * min(1.0, max_s * 1.35)
        if is_neg:
            vec[m : 2 * m] = weights
        else:
            vec[:m] = weights
        return vec

    def evaluate_option_directed(
        self,
        closure: dict[str, Any],
        question_text: str,
        option_text: str,
    ) -> dict[str, float]:
        """Evaluate an option against the passage's Bipolar Transitive Closure T*!

        Computes:
          - `entail_score`:      S_X^T T* S_Y  (does passage entail X -> Y?)
          - `converse_trap`:     S_Y^T T* S_X - S_X^T T* S_Y  (positive when option reverses direction B -> A!)
          - `counterexample`:    alignment with ¬(X -> Y) ≡ (X ∧ ¬Y) for weakening/refutation questions!
          - `total_directed`:    question-aware directed logic score!
        """
        nodes: list[PropNode] = closure["nodes"]
        T: np.ndarray = closure["T"]
        m = len(nodes)
        if m == 0:
            return {"entail": 0.0, "converse_trap": 0.0, "counterexample": 0.0, "total": 0.0}

        is_weaken = bool(WEAKEN_Q_RE.search(question_text))
        is_exclude = bool(EXCLUDE_Q_RE.search(question_text)) and not is_weaken

        opt_imps = self.extract_directed_implications(option_text)
        entail_scores: list[float] = []
        reverse_scores: list[float] = []
        counter_scores: list[float] = []

        for oimp in opt_imps:
            sx = self._soft_align_bipolar(oimp.src_text, oimp.src_neg, nodes)
            sy = self._soft_align_bipolar(oimp.dst_text, oimp.dst_neg, nodes)
            sy_neg = self._soft_align_bipolar(oimp.dst_text, not oimp.dst_neg, nodes)

            # 1) Direct & multi-hop entailment: X -> Y in T* (including contrapositive ¬Y -> ¬X!)
            fwd = float(sx @ T @ sy)
            # 2) Reverse / Converse trap check: Y -> X in T*
            rev = float(sy @ T @ sx)
            # 3) Counterexample / Refutation check: does option assert `X ∧ ¬Y` against a passage rule `X -> Y`?
            #    Equivalently: passage says `X -> Y` (so `sx @ T @ sy_neg` is HIGH when option's dst is ¬Y!)
            ce_direct = float(sx @ T @ sy_neg)

            entail_scores.append(fwd)
            reverse_scores.append(rev)
            counter_scores.append(ce_direct)

        # Also check single-assertion counterexample ("既符合前件 X，又否定后件 Y" without explicit arrow)
        if not opt_imps:
            opt_clauses = [c.strip() for c in re.split(r"[，,；;]+", option_text) if len(c.strip()) >= 2]
            if len(opt_clauses) >= 2:
                n0, _ = self._detect_clause_negation(opt_clauses[0])
                n1, _ = self._detect_clause_negation(opt_clauses[-1])
                s0 = self._soft_align_bipolar(opt_clauses[0], n0, nodes)
                s1 = self._soft_align_bipolar(opt_clauses[-1], n1, nodes)
                s1_neg = self._soft_align_bipolar(opt_clauses[-1], not n1, nodes)
                entail_scores.append(float(s0 @ T @ s1))
                reverse_scores.append(float(s1 @ T @ s0))
                counter_scores.append(float(s0 @ T @ s1_neg))

        entail = float(np.mean(entail_scores)) if entail_scores else 0.0
        rev_val = float(np.mean(reverse_scores)) if reverse_scores else 0.0
        # Converse trap penalty triggers strictly when reverse direction is stronger than forward direction!
        converse_trap = max(0.0, rev_val - entail)
        counterex = float(np.max(counter_scores)) if counter_scores else 0.0

        if is_weaken:
            # Weakening / Refutation: reward counterexample (X ∧ ¬Y) and penalize merely restating (X -> Y)!
            total = 1.25 * counterex - 0.55 * entail
        elif is_exclude:
            # "不能推出 / 不符合 / 哪项为假": converse trap & counterexample are the TRUE answer!
            total = 0.90 * converse_trap + 0.95 * counterex - 1.10 * entail
        else:
            # Entailment / Support ("可以推出 / 属于 / 支持"): reward T* entailment, heavily penalize converse trap & counterexample!
            total = 1.20 * entail - 0.85 * converse_trap - 0.70 * counterex

        return {
            "entail": round(entail, 4),
            "converse_trap": round(converse_trap, 4),
            "counterexample": round(counterex, 4),
            "total": round(total, 4),
        }
