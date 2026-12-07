"""Compiled Deterministic Reasoning Function (`CompiledLogicFunction`, Pure CPU, Zero PyTorch).

Implements the exact two-stage Neuro-Symbolic execution paradigm:
  Stage 1 — Vector Layer Compiles a Reasoning Function `F_logic(·)` from Passage + Question:
      Uses Organ 1 (3x6->3x9 concept memory), Organ 2 (ReLU^2 local QK), Organ 3 (Geometric Logic `N^2=I`),
      and `DirectedLogicCone` (bipolar transitive-contrapositive closure T*) to dynamically compile
      an explicit, inspectable, piecewise-linear reasoning pipeline of 6 pure mathematical operators:
        Step 1 [f_qk]     : ReLU^2 local QK grounding with passage entities
        Step 2 [f_conj]   : Łukasiewicz / multiplicative multi-condition conjunction across passage clauses
                            (penalizes options missing necessary conditions in definitions/multi-premise rules!)
        Step 3 [f_bridge] : Aristotelian Middle-Term Syllogism Bridge `QK(Premise, x) * QK(Conclusion, x)`
                            (identifies options linking the exact premise -> conclusion causal gap!)
        Step 4 [f_impl]   : Bipolar Directed Implication `S_X^T T* S_Y` minus Converse Trap `ReLU(rev - fwd)`
                            (enforces strict asymmetry: A->B != B->A, plus multi-hop & contrapositive!)
        Step 5 [f_ce]     : Counterexample / Refutation Identity `¬(X->Y) ≡ X ∧ ¬Y`
        Step 6 [f_sense]  : Organ 3 Geometric Logic「感」alignment (with involution N on negated questions)

  Stage 2 — Plug Candidate Vectors `x_A, x_B, x_C, x_D` into `F_logic(x)` Step-by-Step:
      Produces BOTH the final deterministic score AND the full step-by-step function curve
      `curve(t) = cumulative F_t(x)` for white-box visualization!

  Online Fine-Tuning (ONLY 24 trainable floats across 4 structural modes — ZERO overfitting, 0% drift on Organ 1!):
      Analytically updates the mode-conditioned linear compiler weights `W_mode ∈ R^{4 x 6}` via
      pure NumPy pairwise margin / softmax-CE gradient on labeled reasoning streams (e.g. LogiQA train).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .directed_logic_cone import (
    DirectedLogicCone,
    EXCLUDE_Q_RE,
    STRENGTHEN_Q_RE,
    WEAKEN_Q_RE,
)
from .dynamic_3x6_engine import Dynamic3x6Engine
from .dynamic_dialogue_brain import segment_content_tokens
from .dynamic_sensory import DynamicSensoryOrgan

MODE_NAMES = ("entail", "strengthen", "weaken", "exclude")
STEP_NAMES = (
    "S1:语义锚定(ReLU² QK)",
    "S2:多条件合取(∏C_k)",
    "S3:中项搭桥(P×C)",
    "S4:有向闭包(A→B−逆)",
    "S5:反例证伪(A∧¬B)",
    "S6:感逻辑极性(N·感)",
)


@dataclass
class CompiledQuestionPipeline:
    mode: str                          # One of MODE_NAMES
    passage: str
    question: str
    passage_clauses: list[str]
    clause_token_sets: list[set[str]]
    premise_tokens: set[str]
    conclusion_tokens: set[str]
    all_passage_tokens: set[str]
    passage_sense_6d: np.ndarray
    closure: dict[str, Any]


@dataclass
class CandidateTrace:
    option_idx: int
    option_text: str
    step_values: list[float]           # Raw 6 mathematical operator outputs [f1 .. f6]
    step_contribs: list[float]         # Weighted contributions [w1*f1 .. w6*f6]
    cumulative_curve: list[float]      # Step-by-step function trajectory y(t) for plotting!
    final_score: float


class CompiledLogicFunction:
    """Vector-Compiled Deterministic Logic Function with Pure-CPU Analytical Online Fine-Tuning."""

    def __init__(self, engine: Dynamic3x6Engine | None = None, sensory: DynamicSensoryOrgan | None = None):
        self.engine = engine
        self.sensory = sensory or DynamicSensoryOrgan()
        self.cone = DirectedLogicCone(engine=self.engine, sensory=self.sensory)

        # ONLY 4 x 6 = 24 trainable float weights (one 6D linear vector per structural question mode)!
        # Initialized with clean mathematical logic priors (no domain hardcoding!)
        self.W: dict[str, np.ndarray] = {
            "entail":     np.array([0.55, 0.55, 0.40, 0.90, -0.50, 0.15], dtype=np.float64),
            "strengthen": np.array([0.45, 0.45, 0.85, 0.70, -0.60, 0.20], dtype=np.float64),
            "weaken":     np.array([0.20, 0.15, 0.75, -0.45, 1.00, -0.25], dtype=np.float64),
            "exclude":    np.array([-0.55, -0.55, -0.25, -0.85, 0.85, -0.20], dtype=np.float64),
        }
        self.updates: int = 0

    def _idf(self, w: str) -> float:
        return self.engine._idf(w) if self.engine is not None else 2.5

    def _toks(self, text: str, max_terms: int = 36) -> list[str]:
        kv = self.engine.word_neurons if self.engine is not None else None
        return segment_content_tokens(text, max_terms=max_terms, known_vocab=kv)

    def _qk_relu2(self, set_a: set[str], set_b: set[str]) -> float:
        """Organ 2 zero-Softmax IDF-weighted ReLU^2 QK alignment in [0, 1]."""
        if not set_a or not set_b:
            return 0.0
        inter = set_a & set_b
        if not inter:
            return 0.0
        num = sum(self._idf(w) ** 2 for w in inter)
        da = math.sqrt(sum(self._idf(w) ** 2 for w in set_a)) + 1e-9
        db = math.sqrt(sum(self._idf(w) ** 2 for w in set_b)) + 1e-9
        return float((num / (da * db)) ** 2)

    def _clause_coverage_ratio(self, clause_toks: set[str], opt_toks: set[str]) -> float:
        """How strongly option satisfies a single condition clause C_k (recall-oriented IDF coverage)."""
        if not clause_toks or not opt_toks:
            return 0.0
        inter = clause_toks & opt_toks
        if not inter:
            return 0.0
        matched = sum(self._idf(w) for w in inter)
        total = sum(self._idf(w) for w in clause_toks) + 1e-9
        return float(min(1.0, matched / total))

    def detect_mode(self, question: str) -> str:
        if WEAKEN_Q_RE.search(question):
            return "weaken"
        if EXCLUDE_Q_RE.search(question):
            return "exclude"
        if STRENGTHEN_Q_RE.search(question):
            return "strengthen"
        return "entail"

    def compile_question(self, passage: str, question: str) -> CompiledQuestionPipeline:
        """Stage 1: Compile a passage + question into an explicit deterministic reasoning pipeline F_logic(·)."""
        mode = self.detect_mode(question)
        raw_clauses = [c.strip() for c in re.split(r"[。！？!?；;，,]+", passage or "") if len(c.strip()) >= 3]
        if not raw_clauses:
            raw_clauses = [passage.strip()]
        clause_sets = [set(self._toks(c, max_terms=16)) for c in raw_clauses]
        clause_sets = [s for s in clause_sets if s]
        all_toks = set(self._toks(passage, max_terms=48))

        # Split passage into Premise half (earlier clauses) and Conclusion half (final 1-2 clauses)
        # for Aristotelian Middle-Term Bridge computation `QK(Premise, x) * QK(Conclusion, x)`!
        if len(clause_sets) >= 2:
            split = max(1, len(clause_sets) - max(1, len(clause_sets) // 3))
            prem_toks = set().union(*clause_sets[:split])
            conc_toks = set().union(*clause_sets[split:])
        else:
            prem_toks = set(all_toks)
            conc_toks = set(all_toks)

        p_v6, _ = self.sensory._sense_clause_6d(passage, tokenize_fn=self._toks)
        closure = self.cone.build_bipolar_closure(passage)

        return CompiledQuestionPipeline(
            mode=mode,
            passage=passage,
            question=question,
            passage_clauses=raw_clauses,
            clause_token_sets=clause_sets,
            premise_tokens=prem_toks,
            conclusion_tokens=conc_toks,
            all_passage_tokens=all_toks,
            passage_sense_6d=p_v6,
            closure=closure,
        )

    def evaluate_candidate(self, pipe: CompiledQuestionPipeline, option_idx: int, raw_option: str) -> CandidateTrace:
        """Stage 2: Plug candidate vector `x_cand` into compiled function `F_logic(x)` and record full curve!"""
        o_txt = re.sub(r"^[A-DＡ-Ｄ][\.、．\s]+", "", str(raw_option).strip())
        o_toks = set(self._toks(o_txt, max_terms=30))

        # Step 1 [f_qk]: Organ 2 ReLU^2 local QK semantic grounding
        f_qk = self._qk_relu2(pipe.all_passage_tokens, o_toks)

        # Step 2 [f_conj]: Multi-Condition Conjunction (geometric / Łukasiewicz coverage across distinct clauses!)
        # Rewards options covering MULTIPLE distinct conditions of a definition/multi-premise passage,
        # rather than matching only 1 repeated keyword!
        if pipe.clause_token_sets and o_toks:
            covs = sorted(
                (self._clause_coverage_ratio(cs, o_toks) for cs in pipe.clause_token_sets),
                reverse=True,
            )
            # Take top-3 condition clauses (or all if <3) and combine multiplicatively (geometric mean!)
            k_c = min(3, len(covs))
            top_c = covs[:k_c]
            prod_c = 1.0
            for cv in top_c:
                prod_c *= (cv + 0.02)
            f_conj = float(prod_c ** (1.0 / k_c) - 0.02)
        else:
            f_conj = 0.0

        # Step 3 [f_bridge]: Aristotelian Middle-Term Syllogism Bridge = sqrt(QK(Premise, x) * QK(Conclusion, x))
        # Multiplicative AND: strictly requires connecting BOTH Premise AND Conclusion!
        q_p = self._qk_relu2(pipe.premise_tokens, o_toks)
        q_c = self._qk_relu2(pipe.conclusion_tokens, o_toks)
        f_bridge = float(math.sqrt(max(0.0, q_p * q_c)))

        # Step 4 [f_impl] & Step 5 [f_ce]: Bipolar Directed Implication Closure T* (strictly asymmetric!)
        d_ev = self.cone.evaluate_option_directed(pipe.closure, pipe.question, o_txt)
        # Net directed implication = forward entailment minus converse trap penalty!
        f_impl = float(d_ev["entail"] - 0.85 * d_ev["converse_trap"])
        f_ce = float(d_ev["counterexample"])

        # Step 6 [f_sense]: Organ 3 Geometric Logic「感」alignment
        o_v6, _ = self.sensory._sense_clause_6d(o_txt, tokenize_fn=self._toks)
        np_v, no_v = float(np.linalg.norm(pipe.passage_sense_6d)), float(np.linalg.norm(o_v6))
        if np_v > 0.12 and no_v > 0.12:
            f_sense = float(np.dot(pipe.passage_sense_6d, o_v6) / (np_v * no_v))
        else:
            f_sense = 0.0

        phi = np.array([f_qk, f_conj, f_bridge, f_impl, f_ce, f_sense], dtype=np.float64)
        w = self.W[pipe.mode]
        contribs = w * phi
        cum_curve = np.cumsum(contribs)
        return CandidateTrace(
            option_idx=option_idx,
            option_text=o_txt,
            step_values=[round(float(x), 4) for x in phi],
            step_contribs=[round(float(x), 4) for x in contribs],
            cumulative_curve=[round(float(x), 4) for x in cum_curve],
            final_score=round(float(cum_curve[-1]), 4),
        )

    def solve(self, passage: str, question: str, options: Sequence[str]) -> tuple[int, CompiledQuestionPipeline, list[CandidateTrace]]:
        pipe = self.compile_question(passage, question)
        traces = [self.evaluate_candidate(pipe, i, o) for i, o in enumerate(options)]
        pred = int(np.argmax([t.final_score for t in traces]))
        return pred, pipe, traces

    def train_step(
        self,
        passage: str,
        question: str,
        options: Sequence[str],
        gold_idx: int,
        *,
        lr: float = 0.03,
        l2: float = 1e-3,
    ) -> tuple[bool, float]:
        """Pure-CPU analytical gradient update on ONLY the 6D mode weight vector `W[mode]` (ZERO PyTorch!)."""
        pred, pipe, traces = self.solve(passage, question, options)
        if not (0 <= gold_idx < len(traces)):
            return False, 0.0

        phis = np.stack([np.array(t.step_values, dtype=np.float64) for t in traces], axis=0)  # (4, 6)
        w = self.W[pipe.mode]
        logits = phis @ w  # (4,)
        logits_shift = logits - float(np.max(logits))
        exp_l = np.exp(np.clip(logits_shift, -20.0, 20.0))
        probs = exp_l / (float(np.sum(exp_l)) + 1e-12)
        loss = float(-math.log(max(float(probs[gold_idx]), 1e-9)))

        # Analytical Cross-Entropy gradient: ∂L/∂w = sum_i (p_i - 1_{i=gold}) * phi_i
        target = np.zeros(len(traces), dtype=np.float64)
        target[gold_idx] = 1.0
        grad_w = phis.T @ (probs - target) + l2 * w
        self.W[pipe.mode] = np.clip(w - lr * grad_w, -4.0, 4.0)
        self.updates += 1
        return (pred == gold_idx), loss

    def render_html_visualization(
        self,
        samples: Sequence[dict[str, Any]],
        out_html: str | Path,
    ) -> Path:
        """Generate a clean, zero-dependency interactive SVG + HTML Reasoning Function Curve Dashboard!"""
        p = Path(out_html)
        p.parent.mkdir(parents=True, exist_ok=True)
        colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706"]
        labels = ["A", "B", "C", "D"]

        cards_html: list[str] = []
        for s_idx, item in enumerate(samples, 1):
            pipe: CompiledQuestionPipeline = item["pipe"]
            traces: list[CandidateTrace] = item["traces"]
            gold: int = item["gold"]
            pred: int = item["pred"]

            # Compute SVG y-axis bounds cleanly
            all_y = [0.0] + [y for t in traces for y in t.cumulative_curve]
            y_min = min(all_y) - 0.15
            y_max = max(all_y) + 0.15
            if abs(y_max - y_min) < 0.2:
                y_max += 0.2

            W_svg, H_svg = 680, 270
            pad_l, pad_r, pad_t, pad_b = 58, 30, 24, 52
            plot_w = W_svg - pad_l - pad_r
            plot_h = H_svg - pad_t - pad_b

            def _sx(step_i: int) -> float:
                return pad_l + (step_i / 6.0) * plot_w

            def _sy(val: float) -> float:
                return pad_t + (1.0 - (val - y_min) / (y_max - y_min)) * plot_h

            # Zero baseline + vertical step grid
            y0_px = _sy(0.0)
            grid_lines = [
                f'<line x1="{pad_l}" y1="{y0_px:.1f}" x2="{W_svg-pad_r}" y2="{y0_px:.1f}" stroke="#94a3b8" stroke-dasharray="4,4" stroke-width="1.2"/>'
            ]
            x_ticks = [f'<text x="{_sx(0):.1f}" y="{H_svg-14}" font-size="11" text-anchor="middle" fill="#475569">S0:初始</text>']
            short_steps = ["S1:QK锚定", "S2:多条件∏", "S3:中项桥", "S4:有向A→B", "S5:反例A∧¬B", "S6:感极性"]
            for si in range(1, 7):
                xx = _sx(si)
                grid_lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H_svg-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
                x_ticks.append(f'<text x="{xx:.1f}" y="{H_svg-14}" font-size="11" text-anchor="middle" fill="#475569">{short_steps[si-1]}</text>')

            # Plot candidate curves y(t) = F_t(x_cand)
            polylines: list[str] = []
            for ti, tr in enumerate(traces):
                pts = [f"{_sx(0):.1f},{_sy(0.0):.1f}"] + [f"{_sx(si+1):.1f},{_sy(v):.1f}" for si, v in enumerate(tr.cumulative_curve)]
                sw = "3.4" if ti == pred else "1.8"
                dash = "" if ti == pred else 'stroke-dasharray="5,3"'
                op = "1.0" if ti == pred else "0.75"
                col = colors[ti % 4]
                polylines.append(
                    f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" {dash} opacity="{op}" points="{" ".join(pts)}"/>'
                )
                for si, v in enumerate(tr.cumulative_curve):
                    r_dot = "4.2" if ti == pred else "2.8"
                    polylines.append(f'<circle cx="{_sx(si+1):.1f}" cy="{_sy(v):.1f}" r="{r_dot}" fill="{col}"/>')
                # End label
                end_y = _sy(tr.cumulative_curve[-1])
                tag = f"{labels[ti]}({tr.final_score:+.2f})" + ("★" if ti == gold else "")
                polylines.append(f'<text x="{_sx(6)+5:.1f}" y="{end_y+4:.1f}" font-size="11" font-weight="bold" fill="{col}">{tag}</text>')

            svg = (
                f'<svg viewBox="0 0 {W_svg+65} {H_svg}" width="100%" style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;">'
                + "".join(grid_lines + x_ticks + polylines)
                + "</svg>"
            )

            # Directed edges extracted from passage
            edges_str = " ； ".join(
                f"{'¬' if imp.src_neg else ''}[{imp.src_text[:12]}] → {'¬' if imp.dst_neg else ''}[{imp.dst_text[:12]}]"
                for imp in pipe.closure.get("implications", [])[:5]
            ) or "（多条件合取 + 中项搭桥模式）"

            opt_rows = []
            for ti, tr in enumerate(traces):
                badge = ""
                if ti == gold:
                    badge += '<span style="background:#dcfce7;color:#166534;padding:1px 6px;border-radius:4px;font-size:11px;margin-left:6px;">标准答案</span>'
                if ti == pred:
                    badge += '<span style="background:#dbeafe;color:#1e40af;padding:1px 6px;border-radius:4px;font-size:11px;margin-left:6px;">模型预测</span>'
                opt_rows.append(
                    f'<div style="margin:4px 0;font-size:13px;"><b style="color:{colors[ti%4]}">{labels[ti]}.</b> '
                    f'{tr.option_text[:110]} {badge} '
                    f'<span style="color:#64748b;font-size:11px;">[最终={tr.final_score:+.3f} | 步进={tr.cumulative_curve}]</span></div>'
                )

            ok_tag = "✅ 命中" if pred == gold else "❌ 偏差"
            cards_html.append(
                f"""
                <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:18px;margin-bottom:22px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                    <h3 style="margin:0;color:#0f172a;">案例 #{s_idx} · 模式={pipe.mode} · {ok_tag}</h3>
                    <span style="font-size:12px;color:#475569;">编译函数权重 W[{pipe.mode}] = {[round(float(x),2) for x in self.W[pipe.mode]]}</span>
                  </div>
                  <p style="margin:6px 0;font-size:13px;color:#334155;"><b>题干：</b>{pipe.passage[:220]}</p>
                  <p style="margin:6px 0;font-size:13px;color:#0f172a;"><b>问题：</b>{pipe.question}</p>
                  <p style="margin:6px 0 12px 0;font-size:12px;color:#0369a1;"><b>编译出的有向逻辑脉络：</b>{edges_str}</p>
                  {svg}
                  <div style="margin-top:10px;">{''.join(opt_rows)}</div>
                </div>
                """
            )

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>HermitCrab 编译逻辑函数 F_logic(x) 推理曲线可视化</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; background: #ffffff; color: #1e293b; }}
  h1 {{ font-size: 22px; margin-bottom: 6px; }}
  .sub {{ color: #64748b; font-size: 13px; margin-bottom: 20px; }}
</style>
</head>
<body>
  <h1>HermitCrab：向量编译逻辑函数 F_logic(x) 逐步映射曲线（完全白盒）</h1>
  <div class="sub">每条折线表示把候选向量 x_A / x_B / x_C / x_D 代入同一编译脉络函数 F_logic(·) 后，在 6 个确定性数学算子上的累积映射轨迹（★ 标出标准答案，实粗线为模型预测）。</div>
  {''.join(cards_html)}
</body>
</html>"""
        p.write_text(html, encoding="utf-8")
        return p
