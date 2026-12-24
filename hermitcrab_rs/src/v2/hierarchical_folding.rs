//! Multi-Level Hierarchical Folding Engine (`L1..L4 -> H1 (2-Hop) -> H2 (4-Hop)`).
//!
//! Implements HermitCrab's verified closed-loop hierarchical compression & concept emergence:
//! 1. **Lower Isolated Shells (`L1..L_M`)**: Each frozen shell knows ONLY its own 1-hop facet.
//!    Edges are constructed strictly from centered decoupled semantic bridges (`r_cent = unit(r_sem - mu_sem)`)
//!    lifted into invertible `GL(8)` operators `M = I_8 + alpha * M(r_cent)`.
//! 2. **Full Anchor-Broadcast Multi-Hop Relay + Drift Pruning**: Crawls `L1 -> excl L1 -> L2 -> ... -> L4`,
//!    auditing all sibling outgoing branches at every anchor and pruning open-loop drift branches immediately.
//! 3. **Bidirectional `GL(8)` Closed-Loop Audit (`cos(x, M⁻¹ M x) > 0.9999`)**: Only strictly closed,
//!    invertible multi-hop paths are allowed to fold upward — open-loop drift never enters memory!
//! 4. **Staircase Compression (`4 hops -> 2 H1 steps -> 1 H2 step`)**:
//!    - Stage 0 folds verified 2-hop halves `(M_2·M_1)` & `(M_4·M_3)` into `H1` macros.
//!    - Stage 1 uses `H1` (`4 -> 2` steps) and promotes verified macro pairs into `H2` 4-hop super-concepts.
//!    - Stage 2 matches unseen zero-overlap analogs directly on `H2` in `1` step while rejecting BOTH
//!      full polarity/semantic traps and half-broken traps (which stop cleanly at `H1_front` without hallucinating `H2`).
//! 5. **Unsupervised Concept Emergence**: Pure centered 4-hop non-commutative displacement
//!    `ΔM_4 = M_4·M_3·M_2·M_1 - I_8` naturally clusters homologous cross-era chains with ZERO labels.

use crate::v2::math64::{
    bridge64_to_gl8, cos64, cos8, mat8_cos, mat8_inv, mat8_mul, mat8_sub_identity, mat8_vec,
    smooth_unit64, Mat8, Vec64, D, S,
};

/// Single 1-hop fact stored inside an isolated lower frozen shell `L_k`.
#[derive(Clone, Debug)]
pub struct LowerEdge {
    pub shell_id: usize,
    pub src: String,
    pub dst: String,
    pub clause: String,
    pub r_cent: Vec64,
    pub gl8_op: Mat8,
}

/// Folded 2-hop macro operator inside Layer `H1`.
#[derive(Clone, Debug)]
pub struct H1Macro {
    pub name: String,
    pub half_idx: usize, // 0 = front (L1+L2), 1 = back (L3+L4)
    pub gl8_comp: Mat8,
    pub disp: Mat8, // Pure non-commutative displacement `M2·M1 - I_8`
    pub p1: Vec64,
    pub p2: Vec64,
}

/// Folded 4-hop super-concept operator inside Layer `H2`.
#[derive(Clone, Debug)]
pub struct H2SuperConcept {
    pub name: String,
    pub front_idx: usize,
    pub back_idx: usize,
    pub gl8_comp4: Mat8,
    pub disp4: Mat8, // Pure 4-hop displacement `M4·M3·M2·M1 - I_8`
    pub p: [Vec64; 4],
}

/// Detailed match readout on Layer `H1` or Layer `H2`.
#[derive(Clone, Debug)]
pub struct LayerMatch {
    pub best_idx: usize,
    pub combined: f64,
    pub weakest_step: f64,
    pub disp_cos: f64,
    pub all_scores: Vec<f64>,
}

/// Outcome of inferring a 4-hop chain with multi-level early-stop (`H2 -> H1 -> L1..L4`).
#[derive(Clone, Debug)]
pub struct HierarchicalInferReport {
    pub hops_used: usize,
    pub h2_hit: Option<usize>,
    pub h1_front_hit: Option<usize>,
    pub h1_back_hit: Option<usize>,
    pub h2_match: Option<LayerMatch>,
    pub h1_front_match: Option<LayerMatch>,
    pub h1_back_match: Option<LayerMatch>,
}

/// Multi-level closed-loop hierarchical folding engine (`L1..L4 -> H1 -> H2`).
pub struct HierarchicalFoldingEngine {
    pub lower_shells: [Vec<LowerEdge>; 4],
    pub h1_pool: Vec<H1Macro>,
    pub h2_pool: Vec<H2SuperConcept>,
    pub gl8_alpha: f64,
    pub h1_thresh: f64,
    pub h2_thresh: f64,
}

impl HierarchicalFoldingEngine {
    pub fn new(gl8_alpha: f64, h1_thresh: f64, h2_thresh: f64) -> Self {
        Self {
            lower_shells: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            h1_pool: Vec::new(),
            h2_pool: Vec::new(),
            gl8_alpha,
            h1_thresh,
            h2_thresh,
        }
    }

    /// Center a raw semantic bridge vector by the shell's unlabeled local-span cone mean `mu_sem`,
    /// lift into `GL(8)`, and insert into isolated lower shell `shell_id` (`0..4`).
    pub fn insert_lower_edge(
        &mut self,
        shell_id: usize,
        src: &str,
        dst: &str,
        clause: &str,
        r_sem_raw: &Vec64,
        mu_sem: &Vec64,
    ) {
        assert!(shell_id < 4, "HierarchicalFoldingEngine supports 4 lower shells (0..4)");
        let mut r_sub = [0.0; D];
        for d in 0..D {
            r_sub[d] = r_sem_raw[d] - mu_sem[d];
        }
        let r_cent = smooth_unit64(&r_sub).0;
        let gl8_op = bridge64_to_gl8(&r_cent, self.gl8_alpha);
        self.lower_shells[shell_id].push(LowerEdge {
            shell_id,
            src: src.to_string(),
            dst: dst.to_string(),
            clause: clause.to_string(),
            r_cent,
            gl8_op,
        });
    }

    /// Full anchor-broadcast crawl across `L1 -> excl L1 -> L2 -> excl L1,L2 -> L3 -> excl L1..L3 -> L4`.
    /// Audits ALL sibling branches at each anchor and returns `(verified_4hop_edges, pruned_drift_count)`.
    pub fn crawl_4hop_broadcast(&self, src: &str, tgt: &str) -> (Option<[LowerEdge; 4]>, usize) {
        let mut found: Option<[LowerEdge; 4]> = None;
        let mut drifts = 0usize;
        for e0 in self.lower_shells[0].iter().filter(|e| e.src == src) {
            for e1 in self.lower_shells[1].iter().filter(|e| e.src == e0.dst) {
                if !self.lower_shells[2].iter().any(|e| e.src == e1.dst) {
                    drifts += 1;
                    continue;
                }
                for e2 in self.lower_shells[2].iter().filter(|e| e.src == e1.dst) {
                    if !self.lower_shells[3].iter().any(|e| e.src == e2.dst) {
                        drifts += 1;
                        continue;
                    }
                    for e3 in self.lower_shells[3].iter().filter(|e| e.src == e2.dst) {
                        if e3.dst == tgt {
                            found = Some([e0.clone(), e1.clone(), e2.clone(), e3.clone()]);
                        } else {
                            drifts += 1;
                        }
                    }
                }
            }
        }
        (found, drifts)
    }

    /// Verify strict bidirectional `GL(8)` closed-loop invertibility `cos(x, M⁻¹ · M · x) > 0.9999`.
    pub fn verify_gl8_bidirectional_loop(m: &Mat8, probe: &[f64; S]) -> Option<f64> {
        let m_inv = mat8_inv(m)?;
        let y = mat8_vec(m, probe);
        let x_back = mat8_vec(&m_inv, &y);
        let c = cos8(probe, &x_back);
        if c > 0.9999 { Some(c) } else { None }
    }

    /// Compute pure centered non-commutative 4-hop displacement `ΔM_4 = M_4·M_3·M_2·M_1 - I_8`
    /// (zero-label super-concept geometric signature).
    pub fn emergent_4hop_displacement(es: &[LowerEdge; 4]) -> Mat8 {
        let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
        let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
        mat8_sub_identity(&mat8_mul(&m34, &m12))
    }

    /// Stage 0: Verify bidirectional 4-hop loop and fold its two 2-hop halves into `H1` macros.
    pub fn fold_cold_4hop_into_h1(
        &mut self,
        es: &[LowerEdge; 4],
        front_name: &str,
        back_name: &str,
        probe: &[f64; S],
    ) -> Option<(usize, usize, f64)> {
        let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
        let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
        let m_all = mat8_mul(&m34, &m12);
        let loop_cos = Self::verify_gl8_bidirectional_loop(&m_all, probe)?;
        let idx_f = self.h1_pool.len();
        self.h1_pool.push(H1Macro {
            name: front_name.to_string(),
            half_idx: 0,
            gl8_comp: m12,
            disp: mat8_sub_identity(&m12),
            p1: es[0].r_cent,
            p2: es[1].r_cent,
        });
        let idx_b = self.h1_pool.len();
        self.h1_pool.push(H1Macro {
            name: back_name.to_string(),
            half_idx: 1,
            gl8_comp: m34,
            disp: mat8_sub_identity(&m34),
            p1: es[2].r_cent,
            p2: es[3].r_cent,
        });
        Some((idx_f, idx_b, loop_cos))
    }

    /// Match a 2-hop pair against existing `H1` macros using weakest-link `min(s1, s2)` + pure displacement `M2·M1 - I_8`.
    pub fn match_h1(&self, half_idx: usize, ea: &LowerEdge, eb: &LowerEdge) -> Option<LayerMatch> {
        let disp = mat8_sub_identity(&mat8_mul(&eb.gl8_op, &ea.gl8_op));
        let mut best: Option<(usize, f64, f64, f64)> = None;
        let mut all_scores = Vec::new();
        for (idx, m) in self.h1_pool.iter().enumerate() {
            if m.half_idx != half_idx {
                continue;
            }
            let s1 = cos64(&ea.r_cent, &m.p1);
            let s2 = cos64(&eb.r_cent, &m.p2);
            let op_s = mat8_cos(&disp, &m.disp);
            let weak = s1.min(s2);
            let comb = 0.5 * weak + 0.5 * op_s;
            all_scores.push(comb);
            if best.is_none() || comb > best.unwrap().1 {
                best = Some((idx, comb, weak, op_s));
            }
        }
        best.map(|(best_idx, combined, weakest_step, disp_cos)| LayerMatch {
            best_idx,
            combined,
            weakest_step,
            disp_cos,
            all_scores,
        })
    }

    /// Match a 4-hop chain against existing `H2` super-concepts using weakest-link across all 4 hops + pure 4-hop displacement.
    pub fn match_h2(&self, es: &[LowerEdge; 4]) -> Option<LayerMatch> {
        let disp4 = Self::emergent_4hop_displacement(es);
        let mut best: Option<(usize, f64, f64, f64)> = None;
        let mut all_scores = Vec::with_capacity(self.h2_pool.len());
        for (idx, sc) in self.h2_pool.iter().enumerate() {
            let mut weak = f64::INFINITY;
            for k in 0..4 {
                weak = weak.min(cos64(&es[k].r_cent, &sc.p[k]));
            }
            let op4 = mat8_cos(&disp4, &sc.disp4);
            let comb = 0.5 * weak + 0.5 * op4;
            all_scores.push(comb);
            if best.is_none() || comb > best.unwrap().1 {
                best = Some((idx, comb, weak, op4));
            }
        }
        best.map(|(best_idx, combined, weakest_step, disp_cos)| LayerMatch {
            best_idx,
            combined,
            weakest_step,
            disp_cos,
            all_scores,
        })
    }

    /// Stage 1: Evaluate a 4-hop chain via `H1` (`4 -> 2` steps); if both `H1` halves verify and
    /// close bijectively, promote the composite macro pair into Layer `H2`!
    pub fn promote_verified_h1_pair_to_h2(
        &mut self,
        es: &[LowerEdge; 4],
        h2_name: &str,
        probe: &[f64; S],
    ) -> (usize, Option<usize>) {
        let mf = self.match_h1(0, &es[0], &es[1]);
        let mb = self.match_h1(1, &es[2], &es[3]);
        let f_hit = mf.as_ref().map(|m| m.weakest_step > 0.0 && m.combined >= self.h1_thresh).unwrap_or(false);
        let b_hit = mb.as_ref().map(|m| m.weakest_step > 0.0 && m.combined >= self.h1_thresh).unwrap_or(false);
        let hops = (if f_hit { 1 } else { 2 }) + (if b_hit { 1 } else { 2 });

        if f_hit && b_hit {
            let fi = mf.as_ref().unwrap().best_idx;
            let bi = mb.as_ref().unwrap().best_idx;
            let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
            let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
            let m4 = mat8_mul(&m34, &m12);
            if Self::verify_gl8_bidirectional_loop(&m4, probe).is_some() {
                let seed0_disp4 = mat8_sub_identity(&mat8_mul(&self.h1_pool[bi].gl8_comp, &self.h1_pool[fi].gl8_comp));
                let cur_disp4 = mat8_sub_identity(&m4);
                let mut avg_disp4 = [[0.0; S]; S];
                for r in 0..S {
                    for c in 0..S {
                        avg_disp4[r][c] = 0.5 * (seed0_disp4[r][c] + cur_disp4[r][c]);
                    }
                }
                let merge_p = |a: &Vec64, b: &Vec64| -> Vec64 {
                    let mut s = [0.0; D];
                    for d in 0..D {
                        s[d] = a[d] + b[d];
                    }
                    smooth_unit64(&s).0
                };
                let h2_idx = self.h2_pool.len();
                self.h2_pool.push(H2SuperConcept {
                    name: h2_name.to_string(),
                    front_idx: fi,
                    back_idx: bi,
                    gl8_comp4: m4,
                    disp4: avg_disp4,
                    p: [
                        merge_p(&self.h1_pool[fi].p1, &es[0].r_cent),
                        merge_p(&self.h1_pool[fi].p2, &es[1].r_cent),
                        merge_p(&self.h1_pool[bi].p1, &es[2].r_cent),
                        merge_p(&self.h1_pool[bi].p2, &es[3].r_cent),
                    ],
                });
                return (hops, Some(h2_idx));
            }
        }
        (hops, None)
    }

    /// Stage 2: Infer a 4-hop chain with multi-level early-stop (`H2` 1-step -> `H1` 2-step -> `L1..L4` 4-hop fallback).
    pub fn infer_4hop_with_early_stop(&self, es: &[LowerEdge; 4]) -> HierarchicalInferReport {
        let h2_match = self.match_h2(es);
        let h1_front_match = self.match_h1(0, &es[0], &es[1]);
        let h1_back_match = self.match_h1(1, &es[2], &es[3]);

        let h2_hit = h2_match
            .as_ref()
            .filter(|m| m.weakest_step > 0.0 && m.combined >= self.h2_thresh)
            .map(|m| m.best_idx);
        let h1_front_hit = h1_front_match
            .as_ref()
            .filter(|m| m.weakest_step > 0.0 && m.combined >= self.h1_thresh)
            .map(|m| m.best_idx);
        let h1_back_hit = h1_back_match
            .as_ref()
            .filter(|m| m.weakest_step > 0.0 && m.combined >= self.h1_thresh)
            .map(|m| m.best_idx);

        let hops_used = if h2_hit.is_some() {
            1
        } else {
            (if h1_front_hit.is_some() { 1 } else { 2 }) + (if h1_back_hit.is_some() { 1 } else { 2 })
        };

        HierarchicalInferReport {
            hops_used,
            h2_hit,
            h1_front_hit,
            h1_back_hit,
            h2_match,
            h1_front_match,
            h1_back_match,
        }
    }
}

/// Compact, overfitting-resistant non-commutative `GL(8)` clause transition head (`q`-conditioned
/// sparse `ReLU²` focus + bipolar attended token polarity + `M_K…M_2·M_1 - M_prem`).
/// Zero hardcoded cue words; stored as optional sidecar JSON without altering `HCV2` binary format.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompactGl8AnalogyHead {
    pub q_role: Vec<Vec<f64>>,          // 2 × 64
    pub w_k_shared: Vec<Vec<f64>>,      // 64 × 64
    pub tau: f64,
    pub w_cl_shared: Vec<Vec<f64>>,     // 64 × 64
    pub r_slot_bias: Vec<Vec<f64>>,     // 2 × 64
    pub w_pol: Vec<Vec<f64>>,           // 64 × 64
    pub alpha: f64,
    pub trans_mode: bool,
}

impl CompactGl8AnalogyHead {
    pub fn save_to_json<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), String> {
        let s = serde_json::to_string(self).map_err(|e| format!("ser gl8 head failed: {}", e))?;
        std::fs::write(path.as_ref(), s).map_err(|e| format!("write gl8 head failed: {}", e))
    }

    pub fn load_from_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, String> {
        let s = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read gl8 head failed: {}", e))?;
        let h: Self =
            serde_json::from_str(&s).map_err(|e| format!("parse gl8 head failed: {}", e))?;
        if h.q_role.len() != 2 || h.w_k_shared.len() != D || h.w_cl_shared.len() != D || h.w_pol.len() != D {
            return Err("gl8 analogy head shape mismatch".to_string());
        }
        Ok(h)
    }

    #[inline]
    fn mv(w: &[Vec<f64>], x: &Vec64) -> Vec64 {
        let mut out = [0.0; D];
        for r in 0..D {
            let row = &w[r];
            let mut acc = 0.0;
            for c in 0..D {
                acc += row[c] * x[c];
            }
            out[r] = acc;
        }
        out
    }

    /// Encode pre-segmented clause pairs `(ys, p2_h)` via non-commutative `GL(8)` composition.
    pub fn encode_clauses(&self, cls: &[(Vec<Vec64>, Vec<Vec64>)]) -> Vec64 {
        use crate::v2::math64::{dot64, mat8_identity, mat8_mul, mat8_to_vec64};
        if cls.is_empty() {
            return [0.0; D];
        }
        let nc = cls.len();
        let mut prod = mat8_identity();
        let mut prem = mat8_identity();
        for (ci, (cys, p2h)) in cls.iter().enumerate() {
            let slot = if ci + 1 == nc { 1 } else { 0 };
            let n = cys.len();
            if n == 0 {
                continue;
            }
            let mut qu = [0.0; D];
            qu.copy_from_slice(&self.q_role[slot][..D]);
            let mut w_v = Vec::with_capacity(n);
            let mut val_v = Vec::with_capacity(n);
            let mut ws = 0.0;
            for t in 0..n {
                let py = Self::mv(&self.w_pol, &cys[t]);
                let mut ft = [0.0; D];
                let mut vl = [0.0; D];
                for d in 0..D {
                    ft[d] = p2h[t][d] + 0.5 * py[d];
                    vl[d] = p2h[t][d] + py[d];
                }
                let kr = Self::mv(&self.w_k_shared, &ft);
                let ku = smooth_unit64(&kr).0;
                let z = dot64(&qu, &ku) - self.tau;
                let w = if z > 0.0 { z * z } else { 0.0 };
                ws += w;
                w_v.push(w);
                val_v.push(vl);
            }
            let mut focus = [0.0; D];
            if ws < 1e-8 {
                let inv = 1.0 / (n as f64);
                for t in 0..n {
                    for d in 0..D {
                        focus[d] += inv * val_v[t][d];
                    }
                }
            } else {
                let inv = 1.0 / (ws + 1e-6);
                for t in 0..n {
                    if w_v[t] > 0.0 {
                        let wt = w_v[t] * inv;
                        for d in 0..D {
                            focus[d] += wt * val_v[t][d];
                        }
                    }
                }
            }
            let mut r_raw = Self::mv(&self.w_cl_shared, &focus);
            for d in 0..D {
                r_raw[d] += self.r_slot_bias[slot][d];
            }
            let r_u = smooth_unit64(&r_raw).0;
            let m = bridge64_to_gl8(&r_u, self.alpha);
            if ci + 1 < nc {
                prem = mat8_mul(&m, &prem);
            }
            prod = mat8_mul(&m, &prod);
        }
        let dm = if self.trans_mode && nc >= 2 {
            let mut d = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    d[i][j] = prod[i][j] - prem[i][j];
                }
            }
            d
        } else {
            mat8_sub_identity(&prod)
        };
        smooth_unit64(&mat8_to_vec64(&dm)).0
    }
}
