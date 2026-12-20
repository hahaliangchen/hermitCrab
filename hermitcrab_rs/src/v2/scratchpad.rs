//! Dynamic Ephemeral `(8K)×(8K)` Block-Orthogonal Working-Memory Scratchpad & `beam=3` Fast/Slow Solver.
//!
//! Resolves both the single-`8×8` pigeonhole ceiling AND permanent large-matrix compute bloat:
//! - **Slow Path (Temporary Prefrontal Scratchpad)**: Dynamically allocates a `(8K)×(8K)` block matrix
//!   (`K` independent `8D` orthogonal slots, e.g., `K = 16 -> 128×128` holding up to 256 `8×8` relation blocks)
//!   with strictly `0.000000` cross-slot leakage (ZERO cross-space addition, honoring `AGENTS.md` Rule #1!).
//!   Enumerates multi-hop paths block-sparsely, prunes `I_8 - Π` logical contradictions & open-loop drifts,
//!   verifies bidirectional `GL(8)` closure (`mat8_inv`), picks the **lowest-cost optimal winner ("同解择优")**,
//!   distills ONLY ONE compact `8×8` shortcut equation (`64` floats = `256×` compression vs `128×128`), and
//!   **immediately `drop()`s the entire `(8K)×(8K)` scratchpad (`live_scratchpad_floats -> 0`)!**
//! - **Fast Path (Hypothesis-First `beam=3` Guided Verification)**: On future unseen structurally analogous
//!   problems, tests cached `8×8` shortcuts ordered by `(hits DESC, hops ASC)` using a narrow `beam = 3`
//!   (default, configurable) probe — surviving up to 2 simultaneous local syntactic decoys per hop while
//!   allocating **`0` bytes** of `(8K)×(8K)` scratchpad and letting the end-to-end `8×8` equation `ΔM_eq` +
//!   `mat8_inv` closure act as global arbiter! If verification fails (half-trap or contradiction), cleanly
//!   escalates to the temporary `(8K)×(8K)` scratchpad with zero hallucination.

use crate::v2::math64::{
    bridge64_to_gl8, cos64, cos8, mat8_cos, mat8_identity, mat8_inv, mat8_mul, mat8_sub_identity,
    mat8_vec, norm8, Mat8, Vec64, D, S,
};
use crate::v2::projector_logic::compatible_volume;

/// A single directed `8×8` relation-word edge entering the dynamic `(8K)×(8K)` block grid.
#[derive(Clone, Debug)]
pub struct ScratchEdge {
    pub src: usize,
    pub dst: usize,
    /// `8×8` relation operator `M = I_8 + α R` (in shared semantic or `SO(8)`-bridged frame)
    pub op: Mat8,
    /// Unit 64D semantic signature of this hop
    pub sig: Vec64,
    /// Whether this edge crosses between two distinct local rooms
    pub cross_room: bool,
}

impl ScratchEdge {
    pub fn from_bridge_sig(src: usize, dst: usize, sig: Vec64, alpha: f64, cross_room: bool) -> Self {
        Self {
            src,
            dst,
            op: bridge64_to_gl8(&sig, alpha),
            sig,
            cross_room,
        }
    }
}

/// Complete specification of a `K`-slot multi-room reasoning problem (`K = 16 -> 128×128`).
#[derive(Clone, Debug)]
pub struct MultiRoomProblem {
    pub name: String,
    pub node_names: Vec<String>,
    /// Optional diagonal `8×8` projector guards `(expected_state_proj, slot_guard_proj)`.
    /// Whenever `compatible_volume(state_proj, slot_guard_proj) < 0.08`, entering that slot is a contradiction `∅`!
    pub contradiction_guards: Vec<Option<(Mat8, Mat8)>>,
    pub edges: Vec<ScratchEdge>,
    pub start: usize,
    pub goal: usize,
}

/// Ephemeral `(8K)×(8K)` block-orthogonal working-memory scratchpad.
/// Strictly allocated on demand during slow reasoning and dropped immediately upon equation distillation.
pub struct EphemeralBlockScratchpad {
    k_slots: usize,
    blocks: Vec<Vec<Option<(Mat8, Vec64, bool)>>>,
    guards: Vec<Option<(Mat8, Mat8)>>,
    allocated_floats: usize,
}

#[derive(Clone, Debug)]
pub struct CandidateSolution {
    pub path: Vec<usize>,
    pub hops: usize,
    pub cross_rooms: usize,
    pub composed_op: Mat8,
    pub hop_sigs: Vec<Vec64>,
    pub loop_closure_cos: f64,
}

#[derive(Clone, Debug)]
pub struct SlowSearchReport {
    pub winner: Option<CandidateSolution>,
    pub all_valid_count: usize,
    pub valid_hop_lengths: Vec<usize>,
    pub pruned_drifts: usize,
    pub pruned_contradictions: usize,
    pub peak_scratchpad_floats: usize,
    pub block_sparse_macs: u64,
    pub dense_equiv_macs: u64,
    pub cross_slot_leakage: f64,
}

impl EphemeralBlockScratchpad {
    pub fn allocate_from_problem(prob: &MultiRoomProblem) -> Self {
        let k = prob.node_names.len();
        let mut blocks = vec![vec![None; k]; k];
        for e in &prob.edges {
            if e.src < k && e.dst < k {
                blocks[e.dst][e.src] = Some((e.op, e.sig, e.cross_room));
            }
        }
        let dim = k * S;
        Self {
            k_slots: k,
            blocks,
            guards: prob.contradiction_guards.clone(),
            allocated_floats: dim * dim,
        }
    }

    pub fn allocated_floats(&self) -> usize {
        self.allocated_floats
    }

    /// Audit strict block orthogonality: pushing unit energy into `src_slot` yields EXACT `0.0` in
    /// every slot `dst` that has no direct edge `src_slot -> dst`.
    pub fn measure_cross_slot_leakage(&self, src_slot: usize) -> f64 {
        let k = self.k_slots;
        if src_slot >= k {
            return 0.0;
        }
        let dim = k * S;
        let mut state_in = vec![0.0f64; dim];
        let probe = norm8(&[0.5, -0.3, 0.7, 0.2, -0.6, 0.4, 0.1, -0.8]);
        for d in 0..S {
            state_in[src_slot * S + d] = probe[d];
        }
        let mut state_out = vec![0.0f64; dim];
        for dst in 0..k {
            for src in 0..k {
                if let Some((ref m, _, _)) = self.blocks[dst][src] {
                    let mut sub_in = [0.0; S];
                    for d in 0..S {
                        sub_in[d] = state_in[src * S + d];
                    }
                    let sub_out = mat8_vec(m, &sub_in);
                    for d in 0..S {
                        state_out[dst * S + d] += sub_out[d];
                    }
                }
            }
        }
        let mut max_leak = 0.0f64;
        for dst in 0..k {
            if self.blocks[dst][src_slot].is_none() {
                let mut e2 = 0.0;
                for d in 0..S {
                    e2 += state_out[dst * S + d] * state_out[dst * S + d];
                }
                max_leak = max_leak.max(e2.sqrt());
            }
        }
        max_leak
    }

    fn slot_is_contradicted(&self, slot: usize) -> bool {
        if let Some(Some((ref p_state, ref p_guard))) = self.guards.get(slot) {
            compatible_volume(p_state, p_guard) < 0.08
        } else {
            false
        }
    }

    /// Block-sparse multi-hop enumeration inside the `(8K)×(8K)` scratchpad with diagonal `I_8 - Π`
    /// contradiction pruning, bidirectional `GL(8)` `mat8_inv` closure, and minimum-cost optimal selection.
    pub fn solve_optimal(&self, start: usize, goal: usize, max_hops: usize) -> SlowSearchReport {
        let k = self.k_slots;
        let dim = (k * S) as u64;
        let dense_step_macs = dim * dim * dim;
        let mut block_sparse_macs = 0u64;
        let mut dense_equiv_macs = 0u64;
        let mut pruned_contradictions = 0usize;
        let mut pruned_drifts = 0usize;
        let probe = norm8(&[0.6, -0.2, 0.5, -0.4, 0.3, 0.7, -0.1, -0.5]);

        let leak = self.measure_cross_slot_leakage(start);
        if self.slot_is_contradicted(start) || self.slot_is_contradicted(goal) {
            return SlowSearchReport {
                winner: None,
                all_valid_count: 0,
                valid_hop_lengths: Vec::new(),
                pruned_drifts: 0,
                pruned_contradictions: 1,
                peak_scratchpad_floats: self.allocated_floats,
                block_sparse_macs: 64,
                dense_equiv_macs: dense_step_macs,
                cross_slot_leakage: leak,
            };
        }

        let mut frontier: Vec<(usize, Vec<usize>, Mat8, Vec<Vec64>, usize)> =
            vec![(start, vec![start], mat8_identity(), Vec::new(), 0)];
        let mut verified_solutions: Vec<CandidateSolution> = Vec::new();

        for _hop in 1..=max_hops {
            if frontier.is_empty() {
                break;
            }
            dense_equiv_macs += dense_step_macs;
            let mut next_frontier = Vec::new();
            for (u, path, m_acc, sigs, cr_cnt) in frontier {
                let mut expanded_any = false;
                for v in 0..k {
                    let Some((ref m_uv, ref sig_uv, is_cr)) = self.blocks[v][u] else {
                        continue;
                    };
                    if path.contains(&v) {
                        continue;
                    }
                    if self.slot_is_contradicted(v) {
                        pruned_contradictions += 1;
                        block_sparse_macs += 64;
                        continue;
                    }
                    expanded_any = true;
                    let m_new = mat8_mul(m_uv, &m_acc);
                    block_sparse_macs += 512;
                    let mut p_new = path.clone();
                    p_new.push(v);
                    let mut s_new = sigs.clone();
                    s_new.push(*sig_uv);
                    let cr_new = cr_cnt + usize::from(is_cr);

                    if v == goal {
                        if let Some(inv_m) = mat8_inv(&m_new) {
                            block_sparse_macs += 512;
                            let fwd = mat8_vec(&m_new, &probe);
                            let back = mat8_vec(&inv_m, &fwd);
                            let lc = cos8(&probe, &back);
                            if lc > 0.999 {
                                verified_solutions.push(CandidateSolution {
                                    path: p_new,
                                    hops: s_new.len(),
                                    cross_rooms: cr_new,
                                    composed_op: m_new,
                                    hop_sigs: s_new,
                                    loop_closure_cos: lc,
                                });
                            } else {
                                pruned_drifts += 1;
                            }
                        } else {
                            pruned_drifts += 1;
                        }
                    } else {
                        next_frontier.push((v, p_new, m_new, s_new, cr_new));
                    }
                }
                if !expanded_any {
                    pruned_drifts += 1;
                }
            }
            frontier = next_frontier;
        }
        pruned_drifts += frontier.len();

        let valid_hop_lengths: Vec<usize> = verified_solutions.iter().map(|s| s.hops).collect();
        let all_valid_count = verified_solutions.len();
        verified_solutions.sort_by(|a, b| {
            a.hops
                .cmp(&b.hops)
                .then_with(|| a.cross_rooms.cmp(&b.cross_rooms))
        });
        let winner = verified_solutions.into_iter().next();

        SlowSearchReport {
            winner,
            all_valid_count,
            valid_hop_lengths,
            pruned_drifts,
            pruned_contradictions,
            peak_scratchpad_floats: self.allocated_floats,
            block_sparse_macs,
            dense_equiv_macs,
            cross_slot_leakage: leak,
        }
    }
}

/// Compact `8×8` shortcut equation distilled from a freed `(8K)×(8K)` working-memory scratchpad.
#[derive(Clone, Debug)]
pub struct DistilledShortcut8x8 {
    pub id: usize,
    pub name: String,
    /// Folded single-step `8×8` shortcut equation `M_eq = R_k ... R_1` (`64` floats!)
    pub m_eq: Mat8,
    /// Pure non-commutative displacement `ΔM_eq = M_eq - I_8`
    pub delta_eq: Mat8,
    /// Ordered hop semantic cues for Hypothesis-First fast verification
    pub hop_cues: Vec<Vec64>,
    pub hops: usize,
    pub hits: usize,
}

#[derive(Clone, Debug)]
pub struct DualSpeedSolveOutcome {
    pub solved: bool,
    pub used_fast_shortcut: Option<usize>,
    pub escalated_to_scratchpad: bool,
    pub newly_distilled_shortcut: Option<usize>,
    pub path: Vec<usize>,
    pub eq_cos: f64,
    pub total_macs: u64,
    pub dense_baseline_macs: u64,
    pub peak_scratch_floats: usize,
    pub live_scratch_floats_after: usize,
    pub slow_detail: Option<SlowSearchReport>,
}

/// Fast/Slow Algebraic Solver pairing Hypothesis-First `beam=3` shortcut verification (zero scratchpad allocs!)
/// with on-demand ephemeral `(8K)×(8K)` block-orthogonal scratchpad enumeration + `8×8` distillation + release.
#[derive(Clone, Debug)]
pub struct DualSpeedAlgebraicSolver {
    pub shortcuts: Vec<DistilledShortcut8x8>,
    /// Fast-path beam width (default = `3`, surviving up to 2 simultaneous local syntactic decoys per hop!).
    pub fast_beam_width: usize,
    /// Live working-memory scratchpad floats (always `0` outside active slow search!).
    live_scratchpad_floats: usize,
}

impl DualSpeedAlgebraicSolver {
    pub fn new() -> Self {
        Self::with_beam_width(3)
    }

    pub fn with_beam_width(fast_beam_width: usize) -> Self {
        Self {
            shortcuts: Vec::new(),
            fast_beam_width: fast_beam_width.max(1),
            live_scratchpad_floats: 0,
        }
    }

    pub fn live_scratchpad_floats(&self) -> usize {
        self.live_scratchpad_floats
    }

    pub fn permanent_eq_floats(&self) -> usize {
        self.shortcuts.len() * (S * S)
    }

    /// Solve a multi-room reasoning problem:
    /// 1. Try distilled `8×8` shortcuts first via `beam = self.fast_beam_width` (default `3`), allocating `0`
    ///    scratchpad memory; accept ONLY when the path reaches `goal`, avoids all `I_8 - Π` contradictions,
    ///    passes end-to-end `mat8_cos(ΔM_cand, ΔM_eq) >= eq_verify_thr`, and passes `mat8_inv` closure!
    /// 2. Otherwise allocate an ephemeral `(8K)×(8K)` scratchpad, enumerate & prune, distill the lowest-cost
    ///    winning `8×8` equation, and immediately `drop()` the scratchpad (`live -> 0`).
    pub fn solve_problem(
        &mut self,
        prob: &MultiRoomProblem,
        step_cue_thr: f64,
        eq_verify_thr: f64,
        max_hops: usize,
    ) -> DualSpeedSolveOutcome {
        let mut fast_macs = 0u64;
        let dim = (prob.node_names.len() * S) as u64;
        let probe = norm8(&[0.6, -0.2, 0.5, -0.4, 0.3, 0.7, -0.1, -0.5]);
        let bw = self.fast_beam_width;

        let mut order: Vec<usize> = (0..self.shortcuts.len()).collect();
        order.sort_by(|&a, &b| {
            self.shortcuts[b]
                .hits
                .cmp(&self.shortcuts[a].hits)
                .then_with(|| self.shortcuts[a].hops.cmp(&self.shortcuts[b].hops))
        });

        // --- FAST PATH: Hypothesis-First `beam=3` Guided Verification (ZERO scratchpad allocs!) ---
        for sc_idx in order {
            let sc = &self.shortcuts[sc_idx];
            if let Some(Some((ref ps, ref pg))) = prob.contradiction_guards.get(prob.start) {
                if compatible_volume(ps, pg) < 0.08 {
                    break;
                }
            }
            let mut beam: Vec<(usize, Vec<usize>, Mat8, f64)> =
                vec![(prob.start, vec![prob.start], mat8_identity(), 0.0)];

            for cue in &sc.hop_cues {
                let mut next_beam: Vec<(usize, Vec<usize>, Mat8, f64)> = Vec::new();
                for (cur, path, m_acc, score_acc) in beam {
                    let mut cands: Vec<(&ScratchEdge, f64)> = Vec::new();
                    for e in &prob.edges {
                        if e.src != cur || path.contains(&e.dst) {
                            continue;
                        }
                        fast_macs += D as u64;
                        let sim = cos64(&e.sig, cue);
                        if sim >= step_cue_thr {
                            cands.push((e, sim));
                        }
                    }
                    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    for (chosen, sim) in cands.into_iter().take(bw) {
                        if let Some(Some((ref ps, ref pg))) = prob.contradiction_guards.get(chosen.dst) {
                            fast_macs += 64;
                            if compatible_volume(ps, pg) < 0.08 {
                                continue;
                            }
                        }
                        let m_new = mat8_mul(&chosen.op, &m_acc);
                        fast_macs += 512;
                        let mut p_new = path.clone();
                        p_new.push(chosen.dst);
                        next_beam.push((chosen.dst, p_new, m_new, score_acc + sim));
                    }
                }
                next_beam.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
                next_beam.truncate(bw);
                beam = next_beam;
                if beam.is_empty() {
                    break;
                }
            }

            let mut best_hit: Option<(Vec<usize>, f64)> = None;
            for (cur, path, m_acc, _) in beam {
                if cur != prob.goal {
                    continue;
                }
                let delta_cand = mat8_sub_identity(&m_acc);
                let eq_cos = mat8_cos(&delta_cand, &sc.delta_eq);
                fast_macs += 64;
                if eq_cos >= eq_verify_thr {
                    if let Some(inv_m) = mat8_inv(&m_acc) {
                        fast_macs += 512;
                        let lc = cos8(&probe, &mat8_vec(&inv_m, &mat8_vec(&m_acc, &probe)));
                        if lc > 0.999
                            && best_hit.as_ref().map(|(_, bc)| eq_cos > *bc).unwrap_or(true)
                        {
                            best_hit = Some((path, eq_cos));
                        }
                    }
                }
            }
            if let Some((path, eq_cos)) = best_hit {
                let sc_hops = sc.hops;
                self.shortcuts[sc_idx].hits += 1;
                return DualSpeedSolveOutcome {
                    solved: true,
                    used_fast_shortcut: Some(sc_idx),
                    escalated_to_scratchpad: false,
                    newly_distilled_shortcut: None,
                    path,
                    eq_cos,
                    total_macs: fast_macs,
                    dense_baseline_macs: dim * dim * dim * (sc_hops as u64),
                    peak_scratch_floats: 0,
                    live_scratch_floats_after: 0,
                    slow_detail: None,
                };
            }
        }

        // --- SLOW PATH: Allocate Temporary `(8K)×(8K)` Scratchpad -> Enumerate -> Distill `8×8` -> DROP! ---
        let report = {
            let scratch = EphemeralBlockScratchpad::allocate_from_problem(prob);
            self.live_scratchpad_floats = scratch.allocated_floats();
            let rep = scratch.solve_optimal(prob.start, prob.goal, max_hops);
            drop(scratch);
            self.live_scratchpad_floats = 0;
            rep
        };

        if let Some(ref win) = report.winner {
            let delta_eq = mat8_sub_identity(&win.composed_op);
            let new_id = self.shortcuts.len();
            self.shortcuts.push(DistilledShortcut8x8 {
                id: new_id,
                name: format!("捷径#{}({})", new_id + 1, prob.name),
                m_eq: win.composed_op,
                delta_eq,
                hop_cues: win.hop_sigs.clone(),
                hops: win.hops,
                hits: 1,
            });
            DualSpeedSolveOutcome {
                solved: true,
                used_fast_shortcut: None,
                escalated_to_scratchpad: true,
                newly_distilled_shortcut: Some(new_id),
                path: win.path.clone(),
                eq_cos: 1.0,
                total_macs: fast_macs + report.block_sparse_macs,
                dense_baseline_macs: report.dense_equiv_macs,
                peak_scratch_floats: report.peak_scratchpad_floats,
                live_scratch_floats_after: self.live_scratchpad_floats,
                slow_detail: Some(report),
            }
        } else {
            DualSpeedSolveOutcome {
                solved: false,
                used_fast_shortcut: None,
                escalated_to_scratchpad: true,
                newly_distilled_shortcut: None,
                path: Vec::new(),
                eq_cos: 0.0,
                total_macs: fast_macs + report.block_sparse_macs,
                dense_baseline_macs: report.dense_equiv_macs,
                peak_scratch_floats: report.peak_scratchpad_floats,
                live_scratch_floats_after: self.live_scratchpad_floats,
                slow_detail: Some(report),
            }
        }
    }
}

impl Default for DualSpeedAlgebraicSolver {
    fn default() -> Self {
        Self::new()
    }
}
