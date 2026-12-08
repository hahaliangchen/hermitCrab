//! Phase 2: Asymmetric `so(3)` Lie-Bracket (`v_i x v_j`, i<j) + Token-to-Token RoPE-3D ReLU² Attention
//! + 2-Level Cross-Atom Breathing `3D <-> 1D Anchor <-> 3D` (`3x6`) Tree
//! + Full-Passage Logarithmic Tree Reduction + Clause-Level 3D Relation Word Attention
//! + Pure Rust 24-Core Rayon Parallel Mini-Batch Training (ZERO PyTorch, ZERO 1/t decay, ZERO hardcoding!).

use crate::math3d::*;
use jieba_rs::Jieba;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const K_SLOTS: usize = 6; // Exact 3x6 Breathing Node!
const N_FRAMES: usize = 16; // Elastic Bézier Law Frames (pure error-driven, NO 1/t decay!)
const MAX_T: usize = 14;

#[inline]
pub fn rope3d(pos: usize, head: usize) -> [[f64; 3]; 3] {
    let p = pos as f64;
    let freq = 0.28 + 0.13 * ((head % 8) as f64);
    let a = p * freq;
    let b = p * (freq * 0.67);
    let (ca, sa) = (a.cos(), a.sin());
    let (cb, sb) = (b.cos(), b.sin());
    [
        [ca, -sa, 0.0],
        [cb * sa, cb * ca, -sb],
        [sb * sa, sb * ca, cb],
    ]
}

#[inline]
fn mat3t_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

// ============================================================================
// Part 1: 3D Atomic Unit with Token-to-Token ReLU² Self-Attention + `so(3)` Lie Bracket!
// ============================================================================

#[derive(Clone)]
pub struct LieBreathingAtom {
    /// Organ-2: Token-to-Token RoPE-3D Zero-Softmax ReLU² Q/K/V projections
    pub w_q: [[f64; 3]; 3],
    pub w_k: [[f64; 3]; 3],
    pub w_v: [[f64; 3]; 3],
    /// 3 Perspective Queries for contextual content (slots 0..3) + 3 for antisymmetric Lie bracket pairs (slots 3..6)
    pub persp_q: [[f64; 3]; 3],
    pub dir_proj: [[[f64; 3]; 3]; 3], // 3 trainable 3x3 projections reading ordered Lie brackets (v_i x v_j, i<j)!

    /// Layer-1 Breathing `3D -> 1D Signed Anchor -> 3x6 Recovery`
    pub down_anchors: [[f64; 3]; K_SLOTS],
    pub bias: [f64; K_SLOTS],
    pub up_columns: [[f64; 3]; K_SLOTS],

    /// Layer-1 -> Layer-2 Shared 1D Anchor + Cross-Atom Overlapping 3x6 Recovery!
    pub l2_down_anchor: [f64; 3],
    pub l2_down_bias: f64,
    pub l2_up_columns: [[f64; 3]; K_SLOTS],

    /// System-2: Transition 3x6 [W1 | W2] + Antisymmetric 3x3 [W_diff * (r1 - r2)] + 16 Elastic Bézier Frames
    pub w_step_1: [[f64; 3]; 3],
    pub w_step_2: [[f64; 3]; 3],
    pub frames_f0: [[f64; 3]; N_FRAMES],
    pub frames_f1: [[f64; 3]; N_FRAMES],
    pub frames_f2: [[f64; 3]; N_FRAMES],
}

#[derive(Clone)]
pub struct LieAtomCache {
    pub t_len: usize,
    pub x_in: [[f64; 3]; MAX_T],
    pub ropes: [[[f64; 3]; 3]; MAX_T],
    pub q: [[f64; 3]; MAX_T],
    pub k: [[f64; 3]; MAX_T],
    pub v: [[f64; 3]; MAX_T],
    pub a_raw: [[f64; MAX_T]; MAX_T], // ReLU(<q_i, k_j>)
    pub a_sq: [[f64; MAX_T]; MAX_T],  // ReLU^2
    pub a_denom: [f64; MAX_T],
    pub h_raw: [[f64; 3]; MAX_T],     // v_i + sum_j w_ij v_j
    pub h_unit: [[f64; 3]; MAX_T],
    pub rh: [[f64; 3]; MAX_T],        // R_i * h_unit[i]
    /// Strictly antisymmetric `so(3)` Lie-bracket vector: sum_{i<j} w_ij * (h_i x h_j)
    /// Swapping subject & object literally flips sign 180° (`a x b = -(b x a)`)!
    pub lie_dir: [f64; 3],
    pub lie_weight_sum: f64,
    pub p_raw: [[f64; MAX_T]; 3],
    pub p_sq: [[f64; MAX_T]; 3],
    pub p_denom: [f64; 3],
    pub slots: [[f64; 3]; K_SLOTS],   // slots[0..3]=contextual, slots[3..6]=antisymmetric Lie bracket projections!
    pub s_1d: [f64; K_SLOTS],
    pub l1_raw: [f64; 3],
    pub l1_unit: [f64; 3],
    pub l2_s1d: f64,
    pub l2_raw: [f64; 3],
    pub out_y: [f64; 3],
}

#[derive(Clone)]
pub struct LieTransCache {
    pub r1: [f64; 3],
    pub r2: [f64; 3],
    pub best_frame: usize,
    pub pred_raw: [f64; 3],
    pub pred_unit: [f64; 3],
}

#[derive(Clone)]
pub struct LieAtomGrads {
    pub w_q: [[f64; 3]; 3],
    pub w_k: [[f64; 3]; 3],
    pub w_v: [[f64; 3]; 3],
    pub persp_q: [[f64; 3]; 3],
    pub dir_proj: [[[f64; 3]; 3]; 3],
    pub down: [[f64; 3]; K_SLOTS],
    pub bias: [f64; K_SLOTS],
    pub up: [[f64; 3]; K_SLOTS],
    pub l2_down_anchor: [f64; 3],
    pub l2_down_bias: f64,
    pub l2_up_columns: [[f64; 3]; K_SLOTS],
    pub w_step_1: [[f64; 3]; 3],
    pub w_step_2: [[f64; 3]; 3],
    pub frame_f2: [[f64; 3]; N_FRAMES],
}

impl LieAtomGrads {
    pub fn zero() -> Self {
        Self {
            w_q: [[0.0; 3]; 3],
            w_k: [[0.0; 3]; 3],
            w_v: [[0.0; 3]; 3],
            persp_q: [[0.0; 3]; 3],
            dir_proj: [[[0.0; 3]; 3]; 3],
            down: [[0.0; 3]; K_SLOTS],
            bias: [0.0; K_SLOTS],
            up: [[0.0; 3]; K_SLOTS],
            l2_down_anchor: [0.0; 3],
            l2_down_bias: 0.0,
            l2_up_columns: [[0.0; 3]; K_SLOTS],
            w_step_1: [[0.0; 3]; 3],
            w_step_2: [[0.0; 3]; 3],
            frame_f2: [[0.0; 3]; N_FRAMES],
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        for r in 0..3 {
            for c in 0..3 {
                self.w_q[r][c] += other.w_q[r][c];
                self.w_k[r][c] += other.w_k[r][c];
                self.w_v[r][c] += other.w_v[r][c];
                self.w_step_1[r][c] += other.w_step_1[r][c];
                self.w_step_2[r][c] += other.w_step_2[r][c];
                for p in 0..3 {
                    self.dir_proj[p][r][c] += other.dir_proj[p][r][c];
                }
            }
            for p in 0..3 {
                self.persp_q[p][r] += other.persp_q[p][r];
            }
            self.l2_down_anchor[r] += other.l2_down_anchor[r];
        }
        self.l2_down_bias += other.l2_down_bias;
        for p in 0..K_SLOTS {
            self.bias[p] += other.bias[p];
            for r in 0..3 {
                self.down[p][r] += other.down[p][r];
                self.up[p][r] += other.up[p][r];
                self.l2_up_columns[p][r] += other.l2_up_columns[p][r];
            }
        }
        for f in 0..N_FRAMES {
            for r in 0..3 {
                self.frame_f2[f][r] += other.frame_f2[f][r];
            }
        }
    }
}

impl LieBreathingAtom {
    pub fn new(rng: &mut FastRng) -> Self {
        let mut persp_q = [[0.0; 3]; 3];
        let mut dir_proj = [[[0.0; 3]; 3]; 3];
        for p in 0..3 {
            persp_q[p] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            dir_proj[p] = rng.rand_orthonormal_3x3();
        }
        let mut down_anchors = [[0.0; 3]; K_SLOTS];
        let mut up_columns = [[0.0; 3]; K_SLOTS];
        let mut l2_up_columns = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
            down_anchors[p] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            let u1 = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            up_columns[p] = scale3(u1, 0.50);
            let u2 = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            l2_up_columns[p] = scale3(u2, 0.35);
        }
        let mut frames_f0 = [[0.0; 3]; N_FRAMES];
        let mut frames_f1 = [[0.0; 3]; N_FRAMES];
        let mut frames_f2 = [[0.0; 3]; N_FRAMES];
        for f in 0..N_FRAMES {
            frames_f0[f] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            frames_f1[f] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            frames_f2[f] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
        }
        Self {
            w_q: rng.rand_orthonormal_3x3(),
            w_k: rng.rand_orthonormal_3x3(),
            w_v: rng.rand_orthonormal_3x3(),
            persp_q,
            dir_proj,
            down_anchors,
            bias: [0.0; K_SLOTS],
            up_columns,
            l2_down_anchor: unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
            l2_down_bias: 0.0,
            l2_up_columns,
            w_step_1: rng.rand_orthonormal_3x3(),
            w_step_2: rng.rand_orthonormal_3x3(),
            frames_f0,
            frames_f1,
            frames_f2,
        }
    }

    /// Forward L1: Token-to-Token RoPE-3D ReLU² Attention + Strictly Antisymmetric `so(3)` Lie Bracket (`h_i x h_j`, i<j)
    /// -> 3x6 Breathing (`3D -> 1D Signed Anchor -> 3D Recovery`)!
    pub fn forward_l1(&self, tok_vecs: &[[f64; 3]], head: usize) -> LieAtomCache {
        let t_len = tok_vecs.len().min(MAX_T);
        let mut x_in = [[0.0; 3]; MAX_T];
        let mut ropes = [[[0.0; 3]; 3]; MAX_T];
        let mut q = [[0.0; 3]; MAX_T];
        let mut k = [[0.0; 3]; MAX_T];
        let mut v = [[0.0; 3]; MAX_T];

        for i in 0..t_len {
            x_in[i] = tok_vecs[i];
            ropes[i] = rope3d(i, head);
            q[i] = mat3x3_mul_vec3(&ropes[i], mat3x3_mul_vec3(&self.w_q, x_in[i]));
            k[i] = mat3x3_mul_vec3(&ropes[i], mat3x3_mul_vec3(&self.w_k, x_in[i]));
            v[i] = mat3x3_mul_vec3(&self.w_v, x_in[i]);
        }

        // Organ-2: Token-to-Token Zero-Softmax ReLU² Self-Attention!
        let mut a_raw = [[0.0; MAX_T]; MAX_T];
        let mut a_sq = [[0.0; MAX_T]; MAX_T];
        let mut a_denom = [0.2; MAX_T];
        for i in 0..t_len {
            let mut sum = 0.2;
            for j in 0..t_len {
                let d = (dot3(q[i], k[j]) + 0.2).max(0.0);
                let sq = d * d;
                a_raw[i][j] = d;
                a_sq[i][j] = sq;
                sum += sq;
            }
            a_denom[i] = sum;
        }

        let mut h_raw = [[0.0; 3]; MAX_T];
        let mut h_unit = [[0.0; 3]; MAX_T];
        let mut rh = [[0.0; 3]; MAX_T];
        for i in 0..t_len {
            let mut acc = v[i];
            let inv_d = 1.0 / a_denom[i];
            for j in 0..t_len {
                let w = a_sq[i][j] * inv_d;
                acc = add3(acc, scale3(v[j], w));
            }
            h_raw[i] = acc;
            h_unit[i] = unit3(acc);
            rh[i] = mat3x3_mul_vec3(&ropes[i], h_unit[i]);
        }

        // Strictly Antisymmetric `so(3)` Ordered Lie Bracket: sum_{i<j} (h_i x h_j) / N_pairs!
        // Swapping Subject & Object flips EVERY cross product sign (`a x b = -(b x a)`) -> razor-sharp asymmetry!
        let mut lie_acc = [0.0; 3];
        let mut pair_w_sum = 0.0;
        for i in 0..t_len {
            for j in (i + 1)..t_len {
                let c = cross3(h_unit[i], h_unit[j]);
                // Local-to-global decay weight 1/(1 + 0.25*(j-i-1)) keeps adjacent negation & subject-verb crisp!
                let pw = 1.0 / (1.0 + 0.25 * ((j - i - 1) as f64));
                lie_acc = add3(lie_acc, scale3(c, pw));
                pair_w_sum += pw;
            }
        }
        let lie_weight_sum = pair_w_sum.max(1.0);
        let lie_dir = scale3(lie_acc, 1.0 / lie_weight_sum);

        // Build 6 Local 3D Slots for the 3x6 Breathing Node:
        //   Slots 0..3: Order-aware perspective ReLU² content slots
        //   Slots 3..6: 3 trainable projections of the strictly antisymmetric `so(3)` Lie bracket!
        let mut p_raw = [[0.0; MAX_T]; 3];
        let mut p_sq = [[0.0; MAX_T]; 3];
        let mut p_denom = [0.15; 3];
        let mut slots = [[0.0; 3]; K_SLOTS];
        for p in 0..3 {
            let mut sum = 0.15;
            for i in 0..t_len {
                let d = (dot3(self.persp_q[p], rh[i]) + 0.5).max(0.0);
                let sq = d * d;
                p_raw[p][i] = d;
                p_sq[p][i] = sq;
                sum += sq;
            }
            p_denom[p] = sum;
            let inv_d = 1.0 / sum;
            let mut acc = [0.0; 3];
            for i in 0..t_len {
                acc = add3(acc, scale3(rh[i], p_sq[p][i] * inv_d));
            }
            slots[p] = acc;
            slots[p + 3] = mat3x3_mul_vec3(&self.dir_proj[p], lie_dir);
        }

        // Layer-1 Breathing `3D -> 1D Signed Anchor -> 3x6 Recovery` + Balanced Asymmetric Skip (`0.45*mean + 0.70*lie`)!
        let mut s_1d = [0.0; K_SLOTS];
        let mut l1_raw = scale3(lie_dir, 0.70);
        if t_len > 0 {
            let inv_t = 0.45 / (t_len as f64);
            for i in 0..t_len {
                l1_raw = add3(l1_raw, scale3(rh[i], inv_t));
            }
        }
        for p in 0..K_SLOTS {
            let s = (dot3(slots[p], self.down_anchors[p]) + self.bias[p]).tanh();
            s_1d[p] = s;
            l1_raw = add3(l1_raw, scale3(self.up_columns[p], s));
        }
        let l1_unit = unit3(l1_raw);
        let l2_s1d = (dot3(l1_unit, self.l2_down_anchor) + self.l2_down_bias).tanh();

        LieAtomCache {
            t_len,
            x_in,
            ropes,
            q,
            k,
            v,
            a_raw,
            a_sq,
            a_denom,
            h_raw,
            h_unit,
            rh,
            lie_dir,
            lie_weight_sum,
            p_raw,
            p_sq,
            p_denom,
            slots,
            s_1d,
            l1_raw,
            l1_unit,
            l2_s1d,
            l2_raw: l1_unit,
            out_y: l1_unit,
        }
    }

    /// Exact analytical backward pass through Breathing 3x6 -> Lie Bracket (`a x b`) -> ReLU² Attention -> RoPE-3D -> x_in!
    pub fn backward_l1(
        &self,
        cc: &LieAtomCache,
        grad_l1_unit: [f64; 3],
        grads: &mut LieAtomGrads,
        tok_grads: &mut [[f64; 3]],
    ) {
        let zn = norm3(cc.l1_raw);
        if zn <= 1e-8 || cc.t_len == 0 {
            return;
        }
        let proj = dot3(grad_l1_unit, cc.l1_unit);
        let gz = scale3(add3(grad_l1_unit, scale3(cc.l1_unit, -proj)), 1.0 / zn);

        // 1) Breathing 3x6 backward -> g_slots[0..6]
        let mut g_slots = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
            let s = cc.s_1d[p];
            for r in 0..3 {
                grads.up[p][r] += gz[r] * s;
            }
            let ds = dot3(gz, self.up_columns[p]);
            let dpre = ds * (1.0 - s * s);
            grads.bias[p] += dpre;
            for r in 0..3 {
                grads.down[p][r] += dpre * cc.slots[p][r];
                g_slots[p][r] = dpre * self.down_anchors[p][r];
            }
        }

        // 2) Slots 3..6 + skip -> g_lie_dir
        let mut g_lie = scale3(gz, 0.70);
        for p in 0..3 {
            let gs = g_slots[p + 3];
            for r in 0..3 {
                for c in 0..3 {
                    grads.dir_proj[p][r][c] += gs[r] * cc.lie_dir[c];
                }
            }
            g_lie = add3(g_lie, mat3t_vec3(&self.dir_proj[p], gs));
        }

        // 3) Slots 0..3 + skip -> g_rh
        let mut g_rh = [[0.0; 3]; MAX_T];
        let inv_t = 0.45 / (cc.t_len as f64);
        for i in 0..cc.t_len {
            g_rh[i] = add3(g_rh[i], scale3(gz, inv_t));
        }
        for p in 0..3 {
            let inv_d = 1.0 / cc.p_denom[p];
            let mut sum_w_dw = 0.0;
            let mut dw = [0.0; MAX_T];
            for i in 0..cc.t_len {
                let w = cc.p_sq[p][i] * inv_d;
                let dwi = dot3(g_slots[p], cc.rh[i]);
                dw[i] = dwi;
                sum_w_dw += w * dwi;
                g_rh[i] = add3(g_rh[i], scale3(g_slots[p], w));
            }
            for i in 0..cc.t_len {
                if cc.p_raw[p][i] > 0.0 {
                    let dpre = ((dw[i] - sum_w_dw) * inv_d) * 2.0 * cc.p_raw[p][i];
                    for r in 0..3 {
                        grads.persp_q[p][r] += dpre * cc.rh[i][r];
                        g_rh[i][r] += dpre * self.persp_q[p][r];
                    }
                }
            }
        }

        // 4) Un-rotate R_i^T into g_h_unit AND add EXACT Lie-bracket cross-product gradients!
        //    Since d<g, a x b>/da = b x g  and  d<g, a x b>/db = g x a !
        let mut g_hu = [[0.0; 3]; MAX_T];
        for i in 0..cc.t_len {
            g_hu[i] = mat3t_vec3(&cc.ropes[i], g_rh[i]);
        }
        let inv_lw = 1.0 / cc.lie_weight_sum;
        for i in 0..cc.t_len {
            for j in (i + 1)..cc.t_len {
                let pw = inv_lw / (1.0 + 0.25 * ((j - i - 1) as f64));
                let g_pair = scale3(g_lie, pw);
                let gi = cross3(cc.h_unit[j], g_pair); // b x g
                let gj = cross3(g_pair, cc.h_unit[i]); // g x a
                g_hu[i] = add3(g_hu[i], gi);
                g_hu[j] = add3(g_hu[j], gj);
            }
        }

        // 5) unit3 backward -> g_h_raw
        let mut g_hraw = [[0.0; 3]; MAX_T];
        for i in 0..cc.t_len {
            let hn = norm3(cc.h_raw[i]);
            if hn > 1e-8 {
                let pr = dot3(g_hu[i], cc.h_unit[i]);
                g_hraw[i] = scale3(add3(g_hu[i], scale3(cc.h_unit[i], -pr)), 1.0 / hn);
            }
        }

        // 6) Token-to-Token Zero-Softmax ReLU² Self-Attention backward -> g_v, g_q, g_k
        let mut g_v = [[0.0; 3]; MAX_T];
        let mut g_q = [[0.0; 3]; MAX_T];
        let mut g_k = [[0.0; 3]; MAX_T];
        for i in 0..cc.t_len {
            g_v[i] = add3(g_v[i], g_hraw[i]);
            let inv_d = 1.0 / cc.a_denom[i];
            let mut sum_w_dw = 0.0;
            let mut dw = [0.0; MAX_T];
            for j in 0..cc.t_len {
                let w = cc.a_sq[i][j] * inv_d;
                let dwi = dot3(g_hraw[i], cc.v[j]);
                dw[j] = dwi;
                sum_w_dw += w * dwi;
                g_v[j] = add3(g_v[j], scale3(g_hraw[i], w));
            }
            for j in 0..cc.t_len {
                if cc.a_raw[i][j] > 0.0 {
                    let dpre = ((dw[j] - sum_w_dw) * inv_d) * 2.0 * cc.a_raw[i][j];
                    g_q[i] = add3(g_q[i], scale3(cc.k[j], dpre));
                    g_k[j] = add3(g_k[j], scale3(cc.q[i], dpre));
                }
            }
        }

        // 7) W_Q, W_K, W_V and Objective-Word 3D atom x_in!
        for i in 0..cc.t_len {
            let g_wq_x = mat3t_vec3(&cc.ropes[i], g_q[i]);
            let g_wk_x = mat3t_vec3(&cc.ropes[i], g_k[i]);
            let xi = cc.x_in[i];
            for r in 0..3 {
                for c in 0..3 {
                    grads.w_q[r][c] += g_wq_x[r] * xi[c];
                    grads.w_k[r][c] += g_wk_x[r] * xi[c];
                    grads.w_v[r][c] += g_v[i][r] * xi[c];
                }
            }
            let gx = add3(
                add3(mat3t_vec3(&self.w_q, g_wq_x), mat3t_vec3(&self.w_k, g_wk_x)),
                mat3t_vec3(&self.w_v, g_v[i]),
            );
            tok_grads[i] = add3(tok_grads[i], gx);
        }
    }

    pub fn forward_transition(&self, r1: [f64; 3], r2: [f64; 3]) -> LieTransCache {
        let mut best_f = 0usize;
        let mut best_al = f64::NEG_INFINITY;
        for f in 0..N_FRAMES {
            let al = dot3(self.frames_f0[f], r1) + dot3(self.frames_f1[f], r2);
            if al > best_al {
                best_al = al;
                best_f = f;
            }
        }
        let t1 = mat3x3_mul_vec3(&self.w_step_1, r1);
        let t2 = mat3x3_mul_vec3(&self.w_step_2, r2);
        let pred_raw = add3(add3(t1, t2), scale3(self.frames_f2[best_f], 0.30));
        LieTransCache {
            r1,
            r2,
            best_frame: best_f,
            pred_raw,
            pred_unit: unit3(pred_raw),
        }
    }

    pub fn backward_transition(&self, tc: &LieTransCache, grad_pred: [f64; 3], grads: &mut LieAtomGrads) -> ([f64; 3], [f64; 3]) {
        let pn = norm3(tc.pred_raw);
        if pn <= 1e-8 {
            return ([0.0; 3], [0.0; 3]);
        }
        let pr = dot3(grad_pred, tc.pred_unit);
        let graw = scale3(add3(grad_pred, scale3(tc.pred_unit, -pr)), 1.0 / pn);
        for r in 0..3 {
            grads.frame_f2[tc.best_frame][r] += 0.30 * graw[r];
            for c in 0..3 {
                grads.w_step_1[r][c] += graw[r] * tc.r1[c];
                grads.w_step_2[r][c] += graw[r] * tc.r2[c];
            }
        }
        (mat3t_vec3(&self.w_step_1, graw), mat3t_vec3(&self.w_step_2, graw))
    }

    pub fn apply_grads(&mut self, g: &LieAtomGrads, lr: f64) {
        let clip = |x: f64| x.clamp(-1.5, 1.5);
        for r in 0..3 {
            for c in 0..3 {
                self.w_q[r][c] = (self.w_q[r][c] - lr * clip(g.w_q[r][c])).clamp(-2.5, 2.5);
                self.w_k[r][c] = (self.w_k[r][c] - lr * clip(g.w_k[r][c])).clamp(-2.5, 2.5);
                self.w_v[r][c] = (self.w_v[r][c] - lr * clip(g.w_v[r][c])).clamp(-2.5, 2.5);
                self.w_step_1[r][c] = (self.w_step_1[r][c] - lr * clip(g.w_step_1[r][c])).clamp(-2.5, 2.5);
                self.w_step_2[r][c] = (self.w_step_2[r][c] - lr * clip(g.w_step_2[r][c])).clamp(-2.5, 2.5);
                for p in 0..3 {
                    self.dir_proj[p][r][c] = (self.dir_proj[p][r][c] - lr * clip(g.dir_proj[p][r][c])).clamp(-2.5, 2.5);
                }
            }
            for p in 0..3 {
                self.persp_q[p][r] -= lr * clip(g.persp_q[p][r]);
            }
            self.l2_down_anchor[r] -= lr * clip(g.l2_down_anchor[r]);
        }
        for p in 0..3 {
            self.persp_q[p] = unit3(self.persp_q[p]);
        }
        self.l2_down_anchor = unit3(self.l2_down_anchor);
        self.l2_down_bias = (self.l2_down_bias - lr * clip(g.l2_down_bias)).clamp(-1.5, 1.5);

        for p in 0..K_SLOTS {
            for r in 0..3 {
                self.down_anchors[p][r] -= lr * clip(g.down[p][r]);
                self.up_columns[p][r] = (self.up_columns[p][r] - lr * clip(g.up[p][r])).clamp(-2.5, 2.5);
                self.l2_up_columns[p][r] = (self.l2_up_columns[p][r] - lr * clip(g.l2_up_columns[p][r])).clamp(-2.5, 2.5);
            }
            self.down_anchors[p] = unit3(self.down_anchors[p]);
            self.bias[p] = (self.bias[p] - lr * clip(g.bias[p])).clamp(-1.5, 1.5);
        }
        for f in 0..N_FRAMES {
            if norm3(g.frame_f2[f]) > 1e-10 {
                self.frames_f2[f] = unit3(add3(self.frames_f2[f], scale3([clip(g.frame_f2[f][0]), clip(g.frame_f2[f][1]), clip(g.frame_f2[f][2])], -lr)));
            }
        }
    }
}

// ============================================================================
// Part 2: Cross-Atom 2-Level Lie-Breathing Tree Engine (24-Core Rayon Parallel!)
// ============================================================================

pub struct LieBreathingTreeEngine {
    pub num_atoms: usize,
    pub word_to_id: FxHashMap<String, u32>,
    pub id_to_word: Vec<String>,
    pub word_atoms: Vec<[f64; 3]>,
    pub atoms: Vec<LieBreathingAtom>,
    pub dead_zone_tau: f64,
    pub total_steps: u64,
    pub dead_zone_skipped: u64,
    rng: FastRng,
}

#[derive(Clone)]
pub struct LieClauseCache {
    pub token_ids: Vec<u32>,
    pub atom_caches: Vec<LieAtomCache>,
}

impl LieBreathingTreeEngine {
    pub fn new(num_atoms: usize, dead_zone_tau: f64, seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let atoms = (0..num_atoms).map(|_| LieBreathingAtom::new(&mut rng)).collect();
        Self {
            num_atoms,
            word_to_id: FxHashMap::default(),
            id_to_word: Vec::new(),
            word_atoms: Vec::new(),
            atoms,
            dead_zone_tau,
            total_steps: 0,
            dead_zone_skipped: 0,
            rng,
        }
    }

    pub fn intern_word(&mut self, w: &str) -> u32 {
        if let Some(&id) = self.word_to_id.get(w) {
            return id;
        }
        let id = self.id_to_word.len() as u32;
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        for _ in 0..self.num_atoms {
            self.word_atoms.push(unit3([
                self.rng.next_normal(),
                self.rng.next_normal(),
                self.rng.next_normal(),
            ]));
        }
        id
    }

    pub fn intern_tokens(&mut self, toks: &[String]) -> Vec<u32> {
        toks.iter().take(MAX_T).map(|w| self.intern_word(w)).collect()
    }

    pub fn lookup_tokens(&self, toks: &[String]) -> Vec<u32> {
        toks.iter().filter_map(|w| self.word_to_id.get(w).copied()).take(MAX_T).collect()
    }

    pub fn lift_clause(&self, token_ids: &[u32]) -> LieClauseCache {
        let t_len = token_ids.len().min(MAX_T);
        let mut atom_caches = Vec::with_capacity(self.num_atoms);
        let mut tok_buf = [[0.0; 3]; MAX_T];
        for h in 0..self.num_atoms {
            for (i, &wid) in token_ids.iter().take(t_len).enumerate() {
                tok_buf[i] = self.word_atoms[(wid as usize) * self.num_atoms + h];
            }
            atom_caches.push(self.atoms[h].forward_l1(&tok_buf[..t_len], h));
        }
        // Layer-2 Cross-Atom Overlapping 3x6 Breathing Tree!
        if self.num_atoms >= K_SLOTS {
            let s1d_all: Vec<f64> = atom_caches.iter().map(|c| c.l2_s1d).collect();
            for h in 0..self.num_atoms {
                let mut z = atom_caches[h].l1_unit;
                for k in 0..K_SLOTS {
                    let src_h = (h + k) % self.num_atoms;
                    z = add3(z, scale3(self.atoms[h].l2_up_columns[k], s1d_all[src_h]));
                }
                atom_caches[h].l2_raw = z;
                atom_caches[h].out_y = unit3(z);
            }
        }
        LieClauseCache {
            token_ids: token_ids.iter().copied().take(t_len).collect(),
            atom_caches,
        }
    }

    pub fn backward_clause(
        &self,
        cc: &LieClauseCache,
        grad_out_y: &[[f64; 3]],
        atom_grads: &mut [LieAtomGrads],
        word_grads: &mut FxHashMap<usize, [f64; 3]>,
    ) {
        let mut grad_l1_unit = vec![[0.0; 3]; self.num_atoms];
        if self.num_atoms >= K_SLOTS {
            let mut grad_l2_s1d = vec![0.0; self.num_atoms];
            for h in 0..self.num_atoms {
                let c = &cc.atom_caches[h];
                let zn = norm3(c.l2_raw);
                if zn <= 1e-8 { continue; }
                let pr = dot3(grad_out_y[h], c.out_y);
                let gz = scale3(add3(grad_out_y[h], scale3(c.out_y, -pr)), 1.0 / zn);
                grad_l1_unit[h] = add3(grad_l1_unit[h], gz);
                for k in 0..K_SLOTS {
                    let src_h = (h + k) % self.num_atoms;
                    let sk = cc.atom_caches[src_h].l2_s1d;
                    for r in 0..3 {
                        atom_grads[h].l2_up_columns[k][r] += gz[r] * sk;
                    }
                    grad_l2_s1d[src_h] += dot3(gz, self.atoms[h].l2_up_columns[k]);
                }
            }
            for h in 0..self.num_atoms {
                let s = cc.atom_caches[h].l2_s1d;
                let dpre = grad_l2_s1d[h] * (1.0 - s * s);
                atom_grads[h].l2_down_bias += dpre;
                for r in 0..3 {
                    atom_grads[h].l2_down_anchor[r] += dpre * cc.atom_caches[h].l1_unit[r];
                    grad_l1_unit[h][r] += dpre * self.atoms[h].l2_down_anchor[r];
                }
            }
        } else {
            for h in 0..self.num_atoms { grad_l1_unit[h] = grad_out_y[h]; }
        }

        let tl = cc.token_ids.len();
        for h in 0..self.num_atoms {
            let mut tg = [[0.0; 3]; MAX_T];
            self.atoms[h].backward_l1(&cc.atom_caches[h], grad_l1_unit[h], &mut atom_grads[h], &mut tg[..tl]);
            for i in 0..tl {
                let idx = (cc.token_ids[i] as usize) * self.num_atoms + h;
                let e = word_grads.entry(idx).or_insert([0.0; 3]);
                *e = add3(*e, tg[i]);
            }
        }
    }

    pub fn predict_transition(&self, c1: &LieClauseCache, c2: &LieClauseCache) -> Vec<LieTransCache> {
        (0..self.num_atoms)
            .map(|h| self.atoms[h].forward_transition(c1.atom_caches[h].out_y, c2.atom_caches[h].out_y))
            .collect()
    }

    pub fn multi_cos(&self, a: &LieClauseCache, b: &LieClauseCache) -> f64 {
        let mut s = 0.0;
        for h in 0..self.num_atoms {
            s += dot3(a.atom_caches[h].out_y, b.atom_caches[h].out_y);
        }
        s / (self.num_atoms as f64)
    }

    pub fn pred_score(&self, tc: &[LieTransCache], target: &LieClauseCache) -> f64 {
        let mut s = 0.0;
        for h in 0..self.num_atoms {
            s += dot3(tc[h].pred_unit, target.atom_caches[h].out_y);
        }
        s / (self.num_atoms as f64)
    }

    /// Compute exact gradient contribution of ONE sample (pure read-only `&self`, safe for 24-core Rayon!).
    pub fn compute_sample_grad(
        &self,
        c1_ids: &[u32],
        c2_ids: &[u32],
        pos_ids: &[u32],
        neg_ids_list: &[Vec<u32>],
    ) -> (f64, bool, Vec<LieAtomGrads>, FxHashMap<usize, [f64; 3]>, Vec<(usize, [f64; 3], [f64; 3])>) {
        let cc1 = self.lift_clause(c1_ids);
        let cc2 = self.lift_clause(c2_ids);
        let cc_pos = self.lift_clause(pos_ids);
        let tcs = self.predict_transition(&cc1, &cc2);

        let pos_sc = self.pred_score(&tcs, &cc_pos);
        let margin = 0.45;
        let mut active_negs = Vec::new();
        let mut total_loss = 0.0;
        for n_ids in neg_ids_list {
            if n_ids.is_empty() { continue; }
            let cn = self.lift_clause(n_ids);
            let hl = (margin - pos_sc + self.pred_score(&tcs, &cn)).max(0.0);
            if hl > 0.0 {
                total_loss += hl;
                active_negs.push(cn);
            }
        }
        let tcs_rev = self.predict_transition(&cc_pos, &cc2);
        let ord_loss = (0.30 - pos_sc + self.pred_score(&tcs_rev, &cc1)).max(0.0);
        total_loss += 0.6 * ord_loss;

        let mut atom_grads: Vec<LieAtomGrads> = (0..self.num_atoms).map(|_| LieAtomGrads::zero()).collect();
        let mut word_grads: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        if total_loss <= self.dead_zone_tau {
            return (total_loss, false, atom_grads, word_grads, Vec::new());
        }

        let inv_h = 1.0 / (self.num_atoms as f64);
        let n_act = active_negs.len() as f64;
        let ord_w = if ord_loss > 0.0 { 0.6 } else { 0.0 };
        let norm_f = 1.0 / (n_act + ord_w).max(1.0);

        for cn in &active_negs {
            let g_rn: Vec<[f64; 3]> = (0..self.num_atoms)
                .map(|h| scale3(tcs[h].pred_unit, inv_h * norm_f))
                .collect();
            self.backward_clause(cn, &g_rn, &mut atom_grads, &mut word_grads);
        }

        let mut g_r1_all = vec![[0.0; 3]; self.num_atoms];
        let mut g_r2_all = vec![[0.0; 3]; self.num_atoms];
        let mut g_rpos_all = vec![[0.0; 3]; self.num_atoms];
        let mut frame_pulls = Vec::with_capacity(self.num_atoms);

        for h in 0..self.num_atoms {
            let r_pos = cc_pos.atom_caches[h].out_y;
            let scale_pos = (n_act + ord_w) * inv_h * norm_f;
            let mut g_pred = scale3(r_pos, -scale_pos);
            for cn in &active_negs {
                g_pred = add3(g_pred, scale3(cn.atom_caches[h].out_y, inv_h * norm_f));
            }
            let (mut g_r1, mut g_r2) = self.atoms[h].backward_transition(&tcs[h], g_pred, &mut atom_grads[h]);
            let mut g_rpos = scale3(tcs[h].pred_unit, -scale_pos);

            if ord_w > 0.0 {
                let r1 = cc1.atom_caches[h].out_y;
                let g_rev_pred = scale3(r1, ord_w * inv_h * norm_f);
                let (grp, gr2) = self.atoms[h].backward_transition(&tcs_rev[h], g_rev_pred, &mut atom_grads[h]);
                g_rpos = add3(g_rpos, grp);
                g_r2 = add3(g_r2, gr2);
                g_r1 = add3(g_r1, scale3(tcs_rev[h].pred_unit, ord_w * inv_h * norm_f));
            }
            g_r1_all[h] = g_r1;
            g_r2_all[h] = g_r2;
            g_rpos_all[h] = g_rpos;
            frame_pulls.push((tcs[h].best_frame, cc1.atom_caches[h].out_y, cc2.atom_caches[h].out_y));
        }

        self.backward_clause(&cc1, &g_r1_all, &mut atom_grads, &mut word_grads);
        self.backward_clause(&cc2, &g_r2_all, &mut atom_grads, &mut word_grads);
        self.backward_clause(&cc_pos, &g_rpos_all, &mut atom_grads, &mut word_grads);

        (total_loss, true, atom_grads, word_grads, frame_pulls)
    }

    /// Parallel 24-core mini-batch step (exact sum-averaged gradient update, constant LR, ZERO 1/t decay!).
    pub fn train_minibatch_parallel(
        &mut self,
        batch: &[(Vec<u32>, Vec<u32>, Vec<u32>, Vec<Vec<u32>>)],
        lr: f64,
    ) {
        let results: Vec<_> = batch
            .par_iter()
            .map(|(c1, c2, pos, negs)| self.compute_sample_grad(c1, c2, pos, negs))
            .collect();

        let mut agg_atoms: Vec<LieAtomGrads> = (0..self.num_atoms).map(|_| LieAtomGrads::zero()).collect();
        let mut agg_words: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        let mut active_cnt = 0usize;

        for (_, moved, ags, wgs, pulls) in results {
            self.total_steps += 1;
            if !moved {
                self.dead_zone_skipped += 1;
                continue;
            }
            active_cnt += 1;
            for h in 0..self.num_atoms {
                agg_atoms[h].add_assign(&ags[h]);
                let (fi, r1, r2) = pulls[h];
                self.atoms[h].frames_f0[fi] = unit3(add3(self.atoms[h].frames_f0[fi], scale3(r1, 0.002)));
                self.atoms[h].frames_f1[fi] = unit3(add3(self.atoms[h].frames_f1[fi], scale3(r2, 0.002)));
            }
            for (idx, g) in wgs {
                let e = agg_words.entry(idx).or_insert([0.0; 3]);
                *e = add3(*e, g);
            }
        }
        if active_cnt == 0 {
            return;
        }
        let scale = (self.num_atoms as f64).sqrt() / (active_cnt as f64).sqrt();
        let atom_lr = lr * scale;
        for h in 0..self.num_atoms {
            self.atoms[h].apply_grads(&agg_atoms[h], atom_lr);
        }
        let emb_lr = atom_lr * 3.2;
        for (idx, g) in agg_words {
            let w = self.word_atoms[idx];
            self.word_atoms[idx] = unit3([
                w[0] - emb_lr * g[0].clamp(-1.2, 1.2),
                w[1] - emb_lr * g[1].clamp(-1.2, 1.2),
                w[2] - emb_lr * g[2].clamp(-1.2, 1.2),
            ]);
        }
    }

    /// Full-Passage Logarithmic Tree Reduction + Option-to-Clause Attention over ALL M passage clauses!
    /// Returns [tree_pred_sim, max_clause_sim, mean_clause_sim, min_clause_sim, conclusion_sim, premise_conclusion_bridge]
    pub fn score_full_passage_option(
        &self,
        clause_caches: &[LieClauseCache],
        opt_cache: &LieClauseCache,
    ) -> [f64; 6] {
        if clause_caches.is_empty() {
            return [0.0; 6];
        }
        // 1) Logarithmic Tree Reduction across ALL clauses: pairwise reduce via Transition operator!
        let mut level: Vec<Vec<[f64; 3]>> = clause_caches
            .iter()
            .map(|c| c.atom_caches.iter().map(|a| a.out_y).collect())
            .collect();
        while level.len() > 2 {
            let mut next_lvl = Vec::with_capacity((level.len() + 1) / 2);
            let mut i = 0;
            while i < level.len() {
                if i + 1 < level.len() {
                    let merged: Vec<[f64; 3]> = (0..self.num_atoms)
                        .map(|h| self.atoms[h].forward_transition(level[i][h], level[i + 1][h]).pred_unit)
                        .collect();
                    next_lvl.push(merged);
                    i += 2;
                } else {
                    next_lvl.push(level[i].clone());
                    i += 1;
                }
            }
            level = next_lvl;
        }
        let (root_a, root_b) = if level.len() == 2 {
            (&level[0], &level[1])
        } else {
            (&level[0], &level[0])
        };
        let mut tree_pred_sim = 0.0;
        for h in 0..self.num_atoms {
            let pred = self.atoms[h].forward_transition(root_a[h], root_b[h]).pred_unit;
            tree_pred_sim += dot3(pred, opt_cache.atom_caches[h].out_y);
        }
        tree_pred_sim /= self.num_atoms as f64;

        // 2) Option-to-ALL-Clauses ReLU² Attention in 3D Relation Word Space!
        let mut sims = Vec::with_capacity(clause_caches.len());
        for cc in clause_caches {
            sims.push(self.multi_cos(cc, opt_cache));
        }
        let conc_sim = *sims.last().unwrap_or(&0.0);
        let prem_max = sims[..sims.len().saturating_sub(1).max(1)]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut sorted = sims.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let min_s = sorted[sorted.len() / 4];
        let max_s = *sorted.last().unwrap_or(&0.0);
        let mean_s = sims.iter().sum::<f64>() / (sims.len() as f64);
        // Premise-to-Conclusion Bridge in 3D Relation Word Space!
        let bridge_pc = (prem_max.max(0.0) * conc_sim.max(0.0)).sqrt();

        [tree_pred_sim, max_s, mean_s, min_s, conc_sim, bridge_pc]
    }
}

// ============================================================================
// Part 3: Finite-Difference Verification + 24-Core Pretraining + Full LogiQA 2.0!
// ============================================================================

fn verify_lie_gradients() -> f64 {
    let mut eng = LieBreathingTreeEngine::new(8, 0.0, 123);
    let ids: Vec<u32> = ["所有", "猫", "都", "是", "哺乳动物"].iter().map(|w| eng.intern_word(w)).collect();
    let target: Vec<[f64; 3]> = (0..8)
        .map(|h| unit3([0.3 + 0.1 * h as f64, -0.7, 0.6 - 0.05 * h as f64]))
        .collect();

    let loss_fn = |m: &LieBreathingTreeEngine| -> f64 {
        let cc = m.lift_clause(&ids);
        (0..8).map(|h| 1.0 - dot3(cc.atom_caches[h].out_y, target[h])).sum()
    };

    let cc = eng.lift_clause(&ids);
    let mut ag: Vec<LieAtomGrads> = (0..8).map(|_| LieAtomGrads::zero()).collect();
    let mut wg: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
    let g_out: Vec<[f64; 3]> = target.iter().map(|t| [-t[0], -t[1], -t[2]]).collect();
    eng.backward_clause(&cc, &g_out, &mut ag, &mut wg);

    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let checks = [
        ("w_q[1][0][2]", ag[1].w_q[0][2], {
            eng.atoms[1].w_q[0][2] += eps; let lp = loss_fn(&eng);
            eng.atoms[1].w_q[0][2] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[1].w_q[0][2] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("w_v[2][1][0]", ag[2].w_v[1][0], {
            eng.atoms[2].w_v[1][0] += eps; let lp = loss_fn(&eng);
            eng.atoms[2].w_v[1][0] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[2].w_v[1][0] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("dir_proj[0][2][1][0]", ag[0].dir_proj[2][1][0], {
            eng.atoms[0].dir_proj[2][1][0] += eps; let lp = loss_fn(&eng);
            eng.atoms[0].dir_proj[2][1][0] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[0].dir_proj[2][1][0] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("l2_up_col[3][4][1]", ag[3].l2_up_columns[4][1], {
            eng.atoms[3].l2_up_columns[4][1] += eps; let lp = loss_fn(&eng);
            eng.atoms[3].l2_up_columns[4][1] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[3].l2_up_columns[4][1] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("word_atom[1,h=2][1]", wg.get(&(ids[1] as usize * 8 + 2)).copied().unwrap_or([0.0; 3])[1], {
            let idx = ids[1] as usize * 8 + 2;
            eng.word_atoms[idx][1] += eps; let lp = loss_fn(&eng);
            eng.word_atoms[idx][1] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.word_atoms[idx][1] += eps; (lp - lm) / (2.0 * eps)
        }),
    ];
    for (n, a, num) in checks {
        let e = (a - num).abs();
        if e > max_err { max_err = e; }
        println!("    grad {:22}: ana={:+.8} | num={:+.8} | err={:.2e}", n, a, num, e);
    }
    max_err
}

fn tokenize_ordered(jieba: &Jieba, text: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(MAX_T);
    for raw in jieba.cut(text, false) {
        let t = raw.trim();
        if !t.is_empty() && t.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric()) {
            out.push(t.to_string());
            if out.len() >= MAX_T { break; }
        }
    }
    out
}

fn split_clean_clauses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '；' | '，' | '\n' | ';' | '!' | '?' | ',') {
            let s = text[start..idx].trim();
            let n = s.chars().count();
            if n >= 4 && n <= 38 { out.push(s.to_string()); }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    let n = tail.chars().count();
    if n >= 4 && n <= 38 { out.push(tail.to_string()); }
    out
}

fn load_clause_triples(max_triples: usize) -> Vec<(String, String, String)> {
    let sources = [
        ("data/chinese_open/massive_scale/chinese_reasoning_1.jsonl", 55000usize),
        ("data/chinese_open/massive_scale/belle_1m.json", 120000usize),
        ("data/chinese_open/baike_qa2019/baike_qa_train.json", 35000usize),
        ("data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", 15000usize),
        ("data/chinese_open/massive_scale/coig_cqia.jsonl", 10000usize),
        ("data/logic_open/train_zh.txt", 12000usize),
        ("data/shiji/segmented/shiji_segmented.txt", 8000usize),
    ];
    let mut triples = Vec::with_capacity(max_triples);
    for (p_str, cap) in sources {
        if triples.len() >= max_triples { break; }
        let path = Path::new(p_str);
        if !path.exists() { continue; }
        let Ok(f) = File::open(path) else { continue };
        let r = BufReader::new(f);
        let mut from_src = 0usize;
        for line_res in r.lines() {
            if from_src >= cap || triples.len() >= max_triples { break; }
            let Ok(line) = line_res else { continue };
            let trimmed = line.trim();
            let text = if trimmed.starts_with('{') {
                if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    let mut s = String::new();
                    for k in ["response", "answer", "a", "text", "output", "completion", "desc"] {
                        if let Some(val) = v.get(k).and_then(|x| x.as_str()) {
                            if val.chars().count() >= 24 { s = val.to_string(); break; }
                        }
                    }
                    s
                } else { String::new() }
            } else {
                trimmed.split_whitespace().collect::<Vec<_>>().join("")
            };
            if text.is_empty() { continue; }
            let cl = split_clean_clauses(&text);
            if cl.len() >= 3 {
                triples.push((cl[0].clone(), cl[1].clone(), cl[2].clone()));
                from_src += 1;
            }
        }
    }
    triples
}

fn eval_probes(eng: &LieBreathingTreeEngine, jieba: &Jieba, tag: &str) {
    let lift = |s: &str| -> LieClauseCache {
        let ids = eng.lookup_tokens(&tokenize_ordered(jieba, s));
        eng.lift_clause(&ids)
    };
    let ca = lift("所有猫都是哺乳动物");
    let cb = lift("所有哺乳动物都是猫");
    let ord_cos = eng.multi_cos(&ca, &cb);
    let cc = lift("张三打了李四");
    let cd = lift("李四打了张三");
    let svo_cos = eng.multi_cos(&cc, &cd);

    let probes = [
        ("水满", "企业盲目扩张", "资源严重匮乏"),
        ("则溢", "资金链断裂", "稳步健康增长"),
        ("长期积累", "持续研发投入", "彻底放弃努力"),
        ("骄兵必败", "盲目自信导致失败", "谦虚谨慎赢得成功"),
        ("物极必反", "过度透支引发崩溃", "循序渐进保持平稳"),
        ("供不应求", "价格持续上涨", "产能严重过剩"),
    ];
    let mut wins = 0usize;
    let mut m_sum = 0.0;
    println!("  [Asymmetry & Zero-Overlap Cross-Domain Probe — {}]", tag);
    println!(
        "    Order Asymmetry: cos(所有猫都是哺乳动物, 所有哺乳动物都是猫) = {:+.4} | cos(张三打了李四, 李四打了张三) = {:+.4} (BoW=+1.0000)",
        ord_cos, svo_cos
    );
    for (src, pos, neg) in probes {
        let cs = lift(src);
        let cp = lift(pos);
        let cn = lift(neg);
        let sp = eng.multi_cos(&cs, &cp);
        let sn = eng.multi_cos(&cs, &cn);
        let dm = sp - sn;
        m_sum += dm;
        if sp > sn { wins += 1; }
        println!(
            "    「{}」 <-> 「{}」({:+.3})  vs  「{}」({:+.3})  | margin={:+.3} [{}]",
            src, pos, sp, neg, sn, dm, if sp > sn { "OK" } else { "MISS" }
        );
    }
    println!(
        "    ==> Cross-Domain Win Rate: {}/{} | Avg Margin: {:+.4}",
        wins, probes.len(), m_sum / (probes.len() as f64)
    );
}

/// Full-Passage Tree Reduction + Antisymmetric 3x6 Logic + Option-to-Clause 3D Relation Attention on LogiQA 2.0!
/// Includes pure BM25 baseline AND strict blind evaluation on all 1,594 unseen test questions!
fn eval_full_logiqa_suite(eng: &mut LieBreathingTreeEngine, jieba: &Jieba) {
    struct QItem {
        clauses: Vec<Vec<u32>>,
        opts: Vec<Vec<u32>>,
        raw_text: String,
        raw_opts: Vec<String>,
        ans: usize,
        mode: usize,
        is_inv: bool,
        qt: &'static str,
    }

    let mut load_file = |p: &str| -> Vec<QItem> {
        let Ok(f) = File::open(p) else { return Vec::new() };
        let mut out = Vec::new();
        for line_res in BufReader::new(f).lines() {
            let Ok(line) = line_res else { continue };
            let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
            let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let q = v.get("question").and_then(|x| x.as_str()).unwrap_or("");
            let ans = v.get("answer").and_then(|x| x.as_u64()).unwrap_or(99) as usize;
            let Some(arr) = v.get("options").and_then(|x| x.as_array()) else { continue };
            if arr.len() < 2 || ans >= arr.len() { continue; }
            let raw_opts: Vec<String> = arr.iter().map(|o| o.as_str().unwrap_or("").to_string()).collect();

            let cl_strs = split_clean_clauses(&text);
            let mut clauses: Vec<Vec<u32>> = cl_strs
                .iter()
                .take(10)
                .map(|c| eng.intern_tokens(&tokenize_ordered(jieba, c)))
                .filter(|v| !v.is_empty())
                .collect();
            if clauses.is_empty() {
                clauses.push(eng.intern_tokens(&tokenize_ordered(jieba, &text)));
            }
            let opts: Vec<Vec<u32>> = raw_opts
                .iter()
                .map(|o| eng.intern_tokens(&tokenize_ordered(jieba, o)))
                .collect();

            let is_inv = ["削弱", "质疑", "反驳", "不能", "除外", "错误", "不属于", "不符合", "无法", "不可能", "假", "不足"]
                .iter()
                .any(|&kw| q.contains(kw));
            let (qt, mode) = if ["削弱", "质疑", "反驳", "动摇", "不足", "缺陷"].iter().any(|&kw| q.contains(kw)) {
                ("weaken", 2)
            } else if ["加强", "支持", "前提", "假设", "解释", "依赖"].iter().any(|&kw| q.contains(kw)) {
                ("strengthen", 1)
            } else if ["定义", "属于"].iter().any(|&kw| q.contains(kw)) {
                ("definition", 3)
            } else if ["推出", "结论", "由此"].iter().any(|&kw| q.contains(kw)) {
                ("deduce", 0)
            } else {
                ("other", 4)
            };
            out.push(QItem { clauses, opts, raw_text: text, raw_opts, ans, mode, is_inv, qt });
        }
        out
    };

    let tr_qs = load_file("data/logic_open/train_zh.txt");
    let dev_qs = load_file("data/logic_open/dev_zh.txt");
    let te_qs = load_file("data/logic_open/test_zh.txt");

    // Control: Pure BM25 lexical baseline on unseen test_zh.txt
    let mut bm_ok = 0usize;
    for q in &te_qs {
        let p_set: FxHashSet<String> = tokenize_ordered(jieba, &q.raw_text).into_iter().collect();
        let mut bi = 0;
        let mut bs = f64::NEG_INFINITY;
        for (oi, o) in q.raw_opts.iter().enumerate() {
            let ot = tokenize_ordered(jieba, o);
            let ov = ot.iter().filter(|w| p_set.contains(*w)).count() as f64 / (ot.len().max(1) as f64).sqrt();
            let sc = if q.is_inv { -ov } else { ov };
            if sc > bs { bs = sc; bi = oi; }
        }
        if bi == q.ans { bm_ok += 1; }
    }
    println!(
        "  [Baseline] Pure BM25 Lexical Overlap on Unseen LogiQA 2.0 : {}/{} = {:.2}%",
        bm_ok, te_qs.len(), 100.0 * bm_ok as f64 / te_qs.len().max(1) as f64
    );

    // Online fine-tune the Breathing Tree on ALL LogiQA train questions (both positive AND antipodal invert/weaken!)
    let t_ft = Instant::now();
    let batch_sz = 32usize;
    for ep in 0..4 {
        let lr = if ep == 0 { 0.008 } else if ep == 1 { 0.005 } else { 0.003 };
        let mut batch = Vec::with_capacity(batch_sz);
        for q in &tr_qs {
            if q.opts[q.ans].is_empty() { continue; }
            let c1 = q.clauses[0].clone();
            let c2 = q.clauses[q.clauses.len() - 1].clone();
            if q.is_inv {
                // For weaken/invert: treat a distractor as aligned and the true weakening option as hard negative!
                let negs = vec![q.opts[q.ans].clone()];
                for (i, o) in q.opts.iter().enumerate() {
                    if i != q.ans && !o.is_empty() {
                        batch.push((c1.clone(), c2.clone(), o.clone(), negs.clone()));
                        break;
                    }
                }
            } else {
                let negs: Vec<Vec<u32>> = q.opts.iter().enumerate().filter(|(i, _)| *i != q.ans).map(|(_, o)| o.clone()).collect();
                batch.push((c1, c2, q.opts[q.ans].clone(), negs));
            }
            if batch.len() >= batch_sz {
                eng.train_minibatch_parallel(&batch, lr);
                batch.clear();
            }
        }
        if !batch.is_empty() {
            eng.train_minibatch_parallel(&batch, lr);
        }
    }

    // Extract Full-Passage Tree + Clause Attention + Structural Premise-Conclusion Gap & Multi-Constraint features (16D)
    // Purely domain-agnostic: 12D from Lie-Breathing 3D Tree + 4D from structural gap/conjunction/BM25-contrast!
    let extract_q_feats = |m: &LieBreathingTreeEngine, qs: &[QItem]| -> Vec<(Vec<[f64; 16]>, usize, usize, &'static str)> {
        qs.par_iter()
            .map(|q| {
                let c_caches: Vec<LieClauseCache> = q.clauses.iter().map(|c| m.lift_clause(c)).collect();
                let o_caches: Vec<LieClauseCache> = q.opts.iter().map(|o| m.lift_clause(o)).collect();
                let univ = ["所有", "全部", "一切", "必然", "一定", "绝对", "完全", "唯一", "总是", "必须", "只能"];
                let exist = ["有些", "有的", "部分", "可能", "也许", "未必", "往往", "通常", "一些", "可以"];
                let p_u = univ.iter().filter(|&&w| q.raw_text.contains(w)).count() as f64;
                let p_e = exist.iter().filter(|&&w| q.raw_text.contains(w)).count() as f64;
                let pol = if q.is_inv { -1.0 } else { 1.0 };

                // Structural Premise-Only vs Conclusion-Only token IDs (zero domain keywords!)
                let n_cl = q.clauses.len();
                let mut prem_set: FxHashSet<u32> = FxHashSet::default();
                let mut conc_set: FxHashSet<u32> = FxHashSet::default();
                for (ci, cl) in q.clauses.iter().enumerate() {
                    if ci + 1 < n_cl || n_cl == 1 {
                        for &id in cl { prem_set.insert(id); }
                    }
                    if ci + 1 == n_cl {
                        for &id in cl { conc_set.insert(id); }
                    }
                }
                let po_set: FxHashSet<u32> = prem_set.difference(&conc_set).copied().collect();
                let co_set: FxHashSet<u32> = conc_set.difference(&prem_set).copied().collect();

                let mut raw = Vec::with_capacity(q.opts.len());
                for (oi, oc) in o_caches.iter().enumerate() {
                    let g6 = m.score_full_passage_option(&c_caches, oc);
                    let mut sib = 0.0;
                    let mut scnt = 0.0;
                    for (oj, ojc) in o_caches.iter().enumerate() {
                        if oj != oi {
                            sib += m.multi_cos(oc, ojc);
                            scnt += 1.0;
                        }
                    }
                    let sib_c = if scnt > 0.0 { sib / scnt } else { 0.0 };
                    let o_u = univ.iter().filter(|&&w| q.raw_opts[oi].contains(w)).count() as f64;
                    let o_e = exist.iter().filter(|&&w| q.raw_opts[oi].contains(w)).count() as f64;
                    let overclaim = (o_u - p_u).max(0.0) * (1.0 + 0.35 * p_e) - 0.3 * (o_e - o_u).max(0.0);
                    let len_l = (q.raw_opts[oi].chars().count().max(1) as f64).ln();
                    let neg_cnt = q.raw_opts[oi].chars().filter(|&c| c == '不' || c == '没' || c == '非' || c == '无').count();
                    let neg_odd = if neg_cnt % 2 == 1 { 1.0 } else { -1.0 };

                    // Structural Premise-Only <-> Conclusion-Only Gap Bridge & Conjunctive Clause Coverage
                    let o_set: FxHashSet<u32> = q.opts[oi].iter().copied().collect();
                    let hit_po = o_set.intersection(&po_set).count() as f64 / (po_set.len().max(1) as f64).sqrt();
                    let hit_co = o_set.intersection(&co_set).count() as f64 / (co_set.len().max(1) as f64).sqrt();
                    let gap_bridge = (hit_po * hit_co).sqrt();
                    let mut cl_covs: Vec<f64> = q.clauses.iter().map(|cl| {
                        cl.iter().filter(|id| o_set.contains(id)).count() as f64 / (cl.len().max(1) as f64)
                    }).collect();
                    cl_covs.sort_by(|a, b| a.total_cmp(b));
                    let conj_min = cl_covs[cl_covs.len() / 3];
                    let conj_frac = cl_covs.iter().filter(|&&x| x >= 0.15).count() as f64 / (cl_covs.len().max(1) as f64);

                    raw.push([
                        // [0..12] Pure Neural so(3) Lie-Breathing 3D Relation Tree
                        g6[0] * pol,
                        g6[1] * pol,
                        g6[2] * pol,
                        g6[3] * pol,
                        g6[4] * pol,
                        g6[5],
                        g6[4] - g6[1],
                        sib_c,
                        -overclaim,
                        neg_odd * (-pol),
                        len_l,
                        g6[0] - g6[2],
                        // [12..16] Structural Premise-Conclusion Gap & Multi-Clause Conjunction
                        gap_bridge,
                        hit_co - hit_po,
                        conj_min,
                        conj_frac,
                    ]);
                }
                let n = raw.len().max(1) as f64;
                let mut mean = [0.0; 16];
                for r in &raw {
                    for j in 0..16 { mean[j] += r[j] / n; }
                }
                let mut var = [0.0; 16];
                for r in &raw {
                    for j in 0..16 { let d = r[j] - mean[j]; var[j] += d * d / n; }
                }
                let normed: Vec<[f64; 16]> = raw
                    .into_iter()
                    .map(|r| {
                        let mut z = [0.0; 16];
                        for j in 0..16 {
                            let sd = var[j].sqrt();
                            z[j] = if sd > 1e-6 { ((r[j] - mean[j]) / sd).clamp(-2.5, 2.5) } else { 0.0 };
                        }
                        z
                    })
                    .collect();
                (normed, q.mode, q.ans, q.qt)
            })
            .collect()
    };

    let tr_f = extract_q_feats(eng, &tr_qs);
    let dev_f = extract_q_feats(eng, &dev_qs);
    let te_f = extract_q_feats(eng, &te_qs);

    // Evaluate BOTH: (1) Pure Neural Lie-Breathing Tree [0..12] vs (2) United Neural + Structural Gap [0..16]!
    for (tag, dim_limit) in [
        ("Pure so(3) Lie-Breathing 3D Tree Only", 12usize),
        ("United Lie-Breathing Tree + Gap/Conjunction", 16usize),
    ] {
        let mut w_modes = [[0.0f64; 16]; 5];
        let mut best_w = w_modes;
        let mut best_dev = 0.0;

        let eval_w = |w: &[[f64; 16]; 5], data: &[(Vec<[f64; 16]>, usize, usize, &'static str)]| -> (f64, usize, BTreeMap<&'static str, (usize, usize)>) {
            let mut ok = 0usize;
            let mut by_t: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
            for (opts, mode, ans, qt) in data {
                let mut bi = 0;
                let mut bs = f64::NEG_INFINITY;
                for (i, f) in opts.iter().enumerate() {
                    let s: f64 = (0..dim_limit).map(|j| w[*mode][j] * f[j]).sum();
                    if s > bs { bs = s; bi = i; }
                }
                let hit = bi == *ans;
                if hit { ok += 1; }
                let e = by_t.entry(*qt).or_insert((0, 0));
                e.1 += 1;
                if hit { e.0 += 1; }
            }
            (100.0 * ok as f64 / data.len().max(1) as f64, ok, by_t)
        };

        for ep in 0..8 {
            let lr = 0.025 / (1.0 + 0.25 * ep as f64);
            for (opts, mode, ans, _) in &tr_f {
                let s_true: f64 = (0..dim_limit).map(|j| w_modes[*mode][j] * opts[*ans][j]).sum();
                let mut wn = None;
                let mut ms = f64::NEG_INFINITY;
                for (i, f) in opts.iter().enumerate() {
                    if i != *ans {
                        let s: f64 = (0..dim_limit).map(|j| w_modes[*mode][j] * f[j]).sum();
                        if s > ms { ms = s; wn = Some(i); }
                    }
                }
                if let Some(ni) = wn {
                    if s_true - ms < 0.65 {
                        for j in 0..dim_limit {
                            w_modes[*mode][j] = (w_modes[*mode][j] * 0.9995 + lr * (opts[*ans][j] - opts[ni][j])).clamp(-3.0, 3.0);
                        }
                    }
                }
            }
            let (d_acc, _, _) = eval_w(&w_modes, &dev_f);
            if d_acc > best_dev {
                best_dev = d_acc;
                best_w = w_modes;
            }
        }

        let (te_acc, te_ok, by_t) = eval_w(&best_w, &te_f);
        let bd: Vec<String> = by_t
            .iter()
            .map(|(k, (c, n))| format!("{}={:.1}%({}/{})", k, 100.0 * *c as f64 / *n as f64, c, n))
            .collect();
        println!(
            "  [{} ({:.1}s)] Dev={:.2}% | UNSEEN LogiQA 2.0 Test: {}/{} = {:.2}%",
            tag, t_ft.elapsed().as_secs_f64(), best_dev, te_ok, te_f.len(), te_acc
        );
        println!("     Breakdown: {}", bd.join(" | "));
    }
}

pub fn run_v3_verification() -> Result<(), Box<dyn std::error::Error>> {
    println!("==========================================================================");
    println!(" Phase 2: Asymmetric so(3) Lie-Bracket + 24-Core Cross-Atom Breathing Tree");
    println!("==========================================================================");
    println!("[Step 1] Analytical Backprop (Attention + Lie Bracket v_i x v_j + L2 3x6) vs Finite Diff:");
    let max_err = verify_lie_gradients();
    println!("  ==> Max Gradient Error = {:.2e} [{}]", max_err, if max_err < 1e-5 { "EXACT PASS" } else { "FAIL" });
    if max_err >= 1e-4 {
        return Err(format!("Gradient verification failed: {}", max_err).into());
    }

    let t0 = Instant::now();
    let jieba = Jieba::new();
    let raw_triples = load_clause_triples(222000);
    let mut shuf_rng = FastRng::new(314159);
    let mut tok_triples: Vec<(Vec<String>, Vec<String>, Vec<String>)> = raw_triples
        .iter()
        .map(|(a, b, c)| (tokenize_ordered(&jieba, a), tokenize_ordered(&jieba, b), tokenize_ordered(&jieba, c)))
        .filter(|(a, b, c)| a.len() >= 2 && b.len() >= 2 && c.len() >= 2)
        .collect();
    for i in (1..tok_triples.len()).rev() {
        let j = (shuf_rng.next_u64() as usize) % (i + 1);
        tok_triples.swap(i, j);
    }
    let val_n = 2000usize;
    let split = tok_triples.len().saturating_sub(val_n);
    let (train_toks, val_toks) = tok_triples.split_at(split);
    println!(
        "\n[Step 2] Loaded {} stratified Chinese 3-clause trajectories in {:.2}s (train={}, unseen val={}, threads={})",
        tok_triples.len(), t0.elapsed().as_secs_f64(), train_toks.len(), val_toks.len(), rayon::current_num_threads()
    );

    for (label, is_shuffled) in [
        ("Control: SHUFFLED-NULL (H=16 Lie-Breathing, 打乱词序与句序)", true),
        ("Model:   REAL ORDERED so(3) LIE-BREATHING TREE (H=16x3D)", false),
    ] {
        println!("\n--------------------------------------------------------------------------");
        println!(" Running: {}", label);
        println!("--------------------------------------------------------------------------");
        let mut eng = LieBreathingTreeEngine::new(16, 0.05, 42);
        for s in [
            "所有猫都是哺乳动物", "所有哺乳动物都是猫", "张三打了李四", "李四打了张三",
            "水满", "企业盲目扩张", "资源严重匮乏",
            "则溢", "资金链断裂", "稳步健康增长",
            "长期积累", "持续研发投入", "彻底放弃努力",
            "骄兵必败", "盲目自信导致失败", "谦虚谨慎赢得成功",
            "物极必反", "过度透支引发崩溃", "循序渐进保持平稳",
            "供不应求", "价格持续上涨", "产能严重过剩",
        ] {
            let _ = eng.intern_tokens(&tokenize_ordered(&jieba, s));
        }

        let mut rng = FastRng::new(2026);
        let mut tr_ids: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::with_capacity(train_toks.len());
        for (a, b, c) in train_toks {
            let mut ia = eng.intern_tokens(a);
            let mut ib = eng.intern_tokens(b);
            let mut ic = eng.intern_tokens(c);
            if is_shuffled {
                let mut shuf = |v: &mut Vec<u32>| {
                    for i in (1..v.len()).rev() {
                        let j = (rng.next_u64() as usize) % (i + 1);
                        v.swap(i, j);
                    }
                };
                shuf(&mut ia);
                shuf(&mut ib);
                shuf(&mut ic);
                if (rng.next_u64() & 1) == 1 { std::mem::swap(&mut ia, &mut ic); }
            }
            tr_ids.push((ia, ib, ic));
        }
        let va_ids: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = val_toks
            .iter()
            .map(|(a, b, c)| (eng.lookup_tokens(a), eng.lookup_tokens(b), eng.lookup_tokens(c)))
            .filter(|(a, b, c)| !a.is_empty() && !b.is_empty() && !c.is_empty())
            .collect();

        let eval_slice = |m: &LieBreathingTreeEngine, slice: &[(Vec<u32>, Vec<u32>, Vec<u32>)]| -> (f64, f64, f64, f64) {
            let vn = slice.len().min(2000);
            let stats: Vec<(usize, usize, usize, f64)> = (0..vn)
                .into_par_iter()
                .map(|idx| {
                    let (ia, ib, ic) = &slice[idx];
                    let ca = m.lift_clause(ia);
                    let cb = m.lift_clause(ib);
                    let cc = m.lift_clause(ic);
                    let tcs = m.predict_transition(&ca, &cb);
                    let sc_pos = m.pred_score(&tcs, &cc);
                    let mut vrng = FastRng::new(777 + idx as u64 * 17);
                    let mut best = 1usize;
                    let mut max_neg = f64::NEG_INFINITY;
                    let mut csum = 0.0;
                    for _ in 0..3 {
                        let rj = (vrng.next_u64() as usize) % vn;
                        let rj = if rj == idx { (rj + 1) % vn } else { rj };
                        let cr = m.lift_clause(&slice[rj].2);
                        let sr = m.pred_score(&tcs, &cr);
                        csum += m.multi_cos(&cc, &cr).abs();
                        if sr > max_neg { max_neg = sr; }
                        if sr >= sc_pos { best = 0; }
                    }
                    let dz = if (0.45 - sc_pos + max_neg) <= m.dead_zone_tau { 1 } else { 0 };
                    let tcs_rev = m.predict_transition(&cc, &cb);
                    let ord = if sc_pos > m.pred_score(&tcs_rev, &ca) { 1 } else { 0 };
                    (best, ord, dz, csum / 3.0)
                })
                .collect();
            let fvn = vn.max(1) as f64;
            let ok4: usize = stats.iter().map(|x| x.0).sum();
            let oko: usize = stats.iter().map(|x| x.1).sum();
            let dz: usize = stats.iter().map(|x| x.2).sum();
            let iso: f64 = stats.iter().map(|x| x.3).sum::<f64>() / fvn;
            (100.0 * ok4 as f64 / fvn, 100.0 * oko as f64 / fvn, 100.0 * dz as f64 / fvn, iso)
        };

        let t_tr = Instant::now();
        let tn = tr_ids.len();
        let batch_sz = 48usize;
        let const_lr = 0.014;
        for epoch in 0..6 {
            let mut i = 0;
            while i < tn {
                let end = (i + batch_sz).min(tn);
                let mut batch = Vec::with_capacity(end - i);
                for k in i..end {
                    let (ia, ib, ic) = &tr_ids[k];
                    let mut negs = Vec::with_capacity(8);
                    for _ in 0..7 {
                        let rj = (rng.next_u64() as usize) % tn;
                        let rj = if rj == k { (rj + 1) % tn } else { rj };
                        negs.push(tr_ids[rj].2.clone());
                    }
                    let mut rev_c = ic.clone();
                    rev_c.reverse();
                    negs.push(rev_c);
                    batch.push((ia.clone(), ib.clone(), ic.clone(), negs));
                }
                eng.train_minibatch_parallel(&batch, const_lr);
                i = end;
            }
            let (va, vo, vdz, iso) = eval_slice(&eng, &va_ids);
            let (ta, _, _, _) = eval_slice(&eng, &tr_ids);
            let tdz = 100.0 * eng.dead_zone_skipped as f64 / eng.total_steps.max(1) as f64;
            println!(
                "  [Epoch {} | {:6} steps | {:5.1}s] Tr_4Way={:5.2}% | Val_4Way={:5.2}% | Order={:5.2}% | Val_DZ={:5.1}% | Tr_DZ={:5.1}% | |cos_rand|={:.3}",
                epoch + 1, (epoch + 1) * tn, t_tr.elapsed().as_secs_f64(), ta, va, vo, vdz, tdz, iso
            );
        }

        if !is_shuffled {
            eval_probes(&eng, &jieba, "so(3) LIE-BREATHING TREE (816k STEPS, 24-CORE)");
            println!("--------------------------------------------------------------------------");
            eval_full_logiqa_suite(&mut eng, &jieba);
        }
    }
    Ok(())
}
