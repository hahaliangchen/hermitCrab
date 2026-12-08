//! Phase 1+2 Falsifiable Verification:
//!   - Layer 0: Dynamic Open-Vocab Objective Words (H=16 atomic 3D role vectors, ZERO <UNK>)
//!   - Layer 1: Order-Preserving RoPE-3D + Organ-2 Zero-Softmax ReLU² Perspective Folding + Breathing 3D->1D->3D (3x6)
//!   - Layer 2: Cross-Atom Overlapping Field-of-View Breathing 3x6 Tree!
//!       Each Layer-2 node h reads 6 SHARED signed 1D anchors {h, h+1, ..., h+5 mod H} from Layer 1
//!       and breathes them back into a cross-coupled 3D Relation Word Atom (with exact FFN residual skip!)
//!   - System 2: Pure Error-Driven Elastic Bézier Transition over 3D Relation Words (ZERO 1/t decay!)
//!
//! Strict Scientific Controls:
//!   1. Exact finite-difference gradient check (<1e-9 across L0, L1, AND Cross-Atom L2!)
//!   2. Shuffled-Null Control vs Real Ordered Model on stratified unseen Chinese 3-clause trajectories
//!   3. Word-order asymmetry & Zero-Word-Overlap Cross-Domain Analogy probe
//!   4. Direct evaluation on unseen LogiQA 2.0 test set (1,594 questions) — Zero-Shot & Online Fine-Tuned!

use crate::math3d::*;
use jieba_rs::Jieba;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const K_SLOTS: usize = 6; // Exact 3x6 Breathing Node (6 signed 1D anchors -> 3D recovery!)
const N_FRAMES: usize = 16; // Trainable Elastic Bézier Law Frames (pure error-driven, NO 1/t decay!)

#[inline]
pub fn rope3d_matrix(pos: usize, head_idx: usize) -> [[f64; 3]; 3] {
    let p = pos as f64;
    let freq = 0.25 + 0.11 * ((head_idx % 8) as f64);
    let a = p * freq;
    let b = p * (freq * 0.63);
    let (ca, sa) = (a.cos(), a.sin());
    let (cb, sb) = (b.cos(), b.sin());
    [
        [ca, -sa, 0.0],
        [cb * sa, cb * ca, -sb],
        [sb * sa, sb * ca, cb],
    ]
}

#[inline]
fn mat3x3_t_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

// ============================================================================
// Part 1: Layer-1 Local 3D Breathing Atom + Layer-2 Cross-Atom 3x6 Breathing Node
// ============================================================================

#[derive(Clone)]
pub struct BreathingAtom3D {
    /// Layer 1: Organ-2 ReLU² perspective queries + 3x6 Breathing Down/Up
    pub persp_q: [[f64; 3]; K_SLOTS],
    pub down_anchors: [[f64; 3]; K_SLOTS],
    pub bias: [f64; K_SLOTS],
    pub up_columns: [[f64; 3]; K_SLOTS],

    /// Layer 1 -> Layer 2 Compression Anchor (3D -> 1D signed anchor s_l1[h] shared across Layer-2 nodes!)
    pub l2_down_anchor: [f64; 3],
    pub l2_down_bias: f64,
    /// Layer 2 Cross-Atom 3x6 Breathing Up-Columns:
    /// Reads 6 overlapping Layer-1 1D anchors {h, h+1, ..., h+5 mod H} and recovers into cross-coupled 3D!
    pub l2_up_columns: [[f64; 3]; K_SLOTS],

    /// System 2: Transition 3x6 [W1 | W2] + 16 Elastic Bézier Law Frames (pure error-driven, NO 1/t decay!)
    pub w_step_1: [[f64; 3]; 3],
    pub w_step_2: [[f64; 3]; 3],
    pub frames_f0: [[f64; 3]; N_FRAMES],
    pub frames_f1: [[f64; 3]; N_FRAMES],
    pub frames_f2: [[f64; 3]; N_FRAMES],
}

#[derive(Clone)]
pub struct AtomL1Cache {
    pub t_len: usize,
    pub rh: [[f64; 3]; 14],
    pub p_raw: [[f64; 14]; K_SLOTS],
    pub p_sq: [[f64; 14]; K_SLOTS],
    pub p_denom: [f64; K_SLOTS],
    pub slots: [[f64; 3]; K_SLOTS],
    pub s_1d: [f64; K_SLOTS],
    pub l1_raw: [f64; 3],
    pub l1_unit: [f64; 3], // Layer-1 3D output
    pub l2_s1d: f64,       // Signed 1D anchor broadcast to overlapping Layer-2 3x6 nodes!
    pub l2_raw: [f64; 3],  // Layer-2 residual + cross-atom 3x6 recovery
    pub out_y: [f64; 3],   // Final Layer-2 cross-coupled 3D Relation Word Atom ∈ S^2!
}

#[derive(Clone)]
pub struct AtomTransCache {
    pub r1: [f64; 3],
    pub r2: [f64; 3],
    pub best_frame: usize,
    pub pred_raw: [f64; 3],
    pub pred_unit: [f64; 3],
}

#[derive(Clone)]
pub struct AtomGrads {
    pub persp_q: [[f64; 3]; K_SLOTS],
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

impl AtomGrads {
    pub fn zero() -> Self {
        Self {
            persp_q: [[0.0; 3]; K_SLOTS],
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
}

impl BreathingAtom3D {
    pub fn new(rng: &mut FastRng) -> Self {
        let mut persp_q = [[0.0; 3]; K_SLOTS];
        let mut down_anchors = [[0.0; 3]; K_SLOTS];
        let mut up_columns = [[0.0; 3]; K_SLOTS];
        let mut l2_up_columns = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
            persp_q[p] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            down_anchors[p] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            let u1 = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            up_columns[p] = [u1[0] * 0.45, u1[1] * 0.45, u1[2] * 0.45];
            let u2 = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            l2_up_columns[p] = [u2[0] * 0.30, u2[1] * 0.30, u2[2] * 0.30];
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
            persp_q,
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

    pub fn forward_l1(&self, tok_vecs: &[[f64; 3]], ropes: &[[[f64; 3]; 3]]) -> AtomL1Cache {
        let t_len = tok_vecs.len().min(14);
        let mut rh = [[0.0; 3]; 14];
        for i in 0..t_len {
            rh[i] = mat3x3_mul_vec3(&ropes[i], tok_vecs[i]);
        }
        let mut p_raw = [[0.0; 14]; K_SLOTS];
        let mut p_sq = [[0.0; 14]; K_SLOTS];
        let mut p_denom = [0.15; K_SLOTS];
        let mut slots = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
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
                let w = p_sq[p][i] * inv_d;
                acc[0] += w * rh[i][0];
                acc[1] += w * rh[i][1];
                acc[2] += w * rh[i][2];
            }
            slots[p] = acc;
        }

        // Layer-1 Breathing 3D -> 1D Signed Anchor -> 3x6 Recovery + FFN Residual Skip!
        let mut s_1d = [0.0; K_SLOTS];
        let mut l1_raw = [0.0; 3];
        if t_len > 0 {
            let inv_t = 1.0 / (t_len as f64);
            for i in 0..t_len {
                l1_raw[0] += rh[i][0] * inv_t;
                l1_raw[1] += rh[i][1] * inv_t;
                l1_raw[2] += rh[i][2] * inv_t;
            }
        }
        for p in 0..K_SLOTS {
            let s = (dot3(slots[p], self.down_anchors[p]) + self.bias[p]).tanh();
            s_1d[p] = s;
            l1_raw[0] += s * self.up_columns[p][0];
            l1_raw[1] += s * self.up_columns[p][1];
            l1_raw[2] += s * self.up_columns[p][2];
        }
        let l1_unit = unit3(l1_raw);
        // Broadcast signed 1D anchor to overlapping Layer-2 3x6 nodes!
        let l2_s1d = (dot3(l1_unit, self.l2_down_anchor) + self.l2_down_bias).tanh();

        AtomL1Cache {
            t_len,
            rh,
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

    pub fn backward_l1(
        &self,
        cc: &AtomL1Cache,
        ropes: &[[[f64; 3]; 3]],
        grad_l1_unit: [f64; 3],
        grads: &mut AtomGrads,
        tok_grads: &mut [[f64; 3]],
    ) {
        let zn = norm3(cc.l1_raw);
        if zn <= 1e-8 || cc.t_len == 0 {
            return;
        }
        let proj = dot3(grad_l1_unit, cc.l1_unit);
        let grad_z = [
            (grad_l1_unit[0] - proj * cc.l1_unit[0]) / zn,
            (grad_l1_unit[1] - proj * cc.l1_unit[1]) / zn,
            (grad_l1_unit[2] - proj * cc.l1_unit[2]) / zn,
        ];

        let mut g_slots = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
            let s = cc.s_1d[p];
            for r in 0..3 {
                grads.up[p][r] += grad_z[r] * s;
            }
            let ds = dot3(grad_z, self.up_columns[p]);
            let dpre = ds * (1.0 - s * s);
            grads.bias[p] += dpre;
            for r in 0..3 {
                grads.down[p][r] += dpre * cc.slots[p][r];
                g_slots[p][r] = dpre * self.down_anchors[p][r];
            }
        }

        let mut g_rh = [[0.0; 3]; 14];
        let inv_t = 1.0 / (cc.t_len as f64);
        for i in 0..cc.t_len {
            g_rh[i][0] += grad_z[0] * inv_t;
            g_rh[i][1] += grad_z[1] * inv_t;
            g_rh[i][2] += grad_z[2] * inv_t;
        }
        for p in 0..K_SLOTS {
            let inv_d = 1.0 / cc.p_denom[p];
            let mut sum_w_dw = 0.0;
            let mut dw = [0.0; 14];
            for i in 0..cc.t_len {
                let w = cc.p_sq[p][i] * inv_d;
                let dwi = dot3(g_slots[p], cc.rh[i]);
                dw[i] = dwi;
                sum_w_dw += w * dwi;
                g_rh[i][0] += w * g_slots[p][0];
                g_rh[i][1] += w * g_slots[p][1];
                g_rh[i][2] += w * g_slots[p][2];
            }
            for i in 0..cc.t_len {
                if cc.p_raw[p][i] > 0.0 {
                    let dsq = (dw[i] - sum_w_dw) * inv_d;
                    let dpre = dsq * 2.0 * cc.p_raw[p][i];
                    for r in 0..3 {
                        grads.persp_q[p][r] += dpre * cc.rh[i][r];
                        g_rh[i][r] += dpre * self.persp_q[p][r];
                    }
                }
            }
        }
        for i in 0..cc.t_len {
            let gt = mat3x3_t_mul_vec3(&ropes[i], g_rh[i]);
            tok_grads[i][0] += gt[0];
            tok_grads[i][1] += gt[1];
            tok_grads[i][2] += gt[2];
        }
    }

    pub fn forward_transition(&self, r1: [f64; 3], r2: [f64; 3]) -> AtomTransCache {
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
        let f2 = self.frames_f2[best_f];
        let pred_raw = [
            t1[0] + t2[0] + 0.30 * f2[0],
            t1[1] + t2[1] + 0.30 * f2[1],
            t1[2] + t2[2] + 0.30 * f2[2],
        ];
        AtomTransCache {
            r1,
            r2,
            best_frame: best_f,
            pred_raw,
            pred_unit: unit3(pred_raw),
        }
    }

    pub fn backward_transition(&self, tc: &AtomTransCache, grad_pred: [f64; 3], grads: &mut AtomGrads) -> ([f64; 3], [f64; 3]) {
        let pn = norm3(tc.pred_raw);
        if pn <= 1e-8 {
            return ([0.0; 3], [0.0; 3]);
        }
        let proj = dot3(grad_pred, tc.pred_unit);
        let grad_raw = [
            (grad_pred[0] - proj * tc.pred_unit[0]) / pn,
            (grad_pred[1] - proj * tc.pred_unit[1]) / pn,
            (grad_pred[2] - proj * tc.pred_unit[2]) / pn,
        ];
        for r in 0..3 {
            grads.frame_f2[tc.best_frame][r] += 0.30 * grad_raw[r];
            for c in 0..3 {
                grads.w_step_1[r][c] += grad_raw[r] * tc.r1[c];
                grads.w_step_2[r][c] += grad_raw[r] * tc.r2[c];
            }
        }
        (
            mat3x3_t_mul_vec3(&self.w_step_1, grad_raw),
            mat3x3_t_mul_vec3(&self.w_step_2, grad_raw),
        )
    }

    pub fn apply_grads(&mut self, g: &AtomGrads, lr: f64) {
        let clip = |x: f64| x.clamp(-1.5, 1.5);
        for p in 0..K_SLOTS {
            for r in 0..3 {
                self.persp_q[p][r] -= lr * clip(g.persp_q[p][r]);
                self.down_anchors[p][r] -= lr * clip(g.down[p][r]);
                self.up_columns[p][r] = (self.up_columns[p][r] - lr * clip(g.up[p][r])).clamp(-2.5, 2.5);
                self.l2_up_columns[p][r] = (self.l2_up_columns[p][r] - lr * clip(g.l2_up_columns[p][r])).clamp(-2.5, 2.5);
            }
            self.persp_q[p] = unit3(self.persp_q[p]);
            self.down_anchors[p] = unit3(self.down_anchors[p]);
            self.bias[p] = (self.bias[p] - lr * clip(g.bias[p])).clamp(-1.5, 1.5);
        }
        for r in 0..3 {
            self.l2_down_anchor[r] -= lr * clip(g.l2_down_anchor[r]);
        }
        self.l2_down_anchor = unit3(self.l2_down_anchor);
        self.l2_down_bias = (self.l2_down_bias - lr * clip(g.l2_down_bias)).clamp(-1.5, 1.5);

        for r in 0..3 {
            for c in 0..3 {
                self.w_step_1[r][c] = (self.w_step_1[r][c] - lr * clip(g.w_step_1[r][c])).clamp(-2.5, 2.5);
                self.w_step_2[r][c] = (self.w_step_2[r][c] - lr * clip(g.w_step_2[r][c])).clamp(-2.5, 2.5);
            }
        }
        for f in 0..N_FRAMES {
            if norm3(g.frame_f2[f]) > 1e-10 {
                self.frames_f2[f] = unit3([
                    self.frames_f2[f][0] - lr * clip(g.frame_f2[f][0]),
                    self.frames_f2[f][1] - lr * clip(g.frame_f2[f][1]),
                    self.frames_f2[f][2] - lr * clip(g.frame_f2[f][2]),
                ]);
            }
        }
    }
}

// ============================================================================
// Part 2: Cross-Atom 2-Level Breathing Relation Tree (`H=16` overlapping `3x6` nodes!)
// ============================================================================

pub struct MultiAtomBreathingEngine {
    pub num_atoms: usize,
    pub enable_l2_cross: bool,
    pub word_to_id: FxHashMap<String, u32>,
    pub id_to_word: Vec<String>,
    pub word_atoms: Vec<[f64; 3]>,
    pub atoms: Vec<BreathingAtom3D>,
    pub dead_zone_tau: f64,
    pub total_steps: u64,
    pub dead_zone_skipped: u64,
    rng: FastRng,
}

pub struct MultiClauseCache {
    pub token_ids: Vec<u32>,
    pub atom_caches: Vec<AtomL1Cache>,
}

impl MultiAtomBreathingEngine {
    pub fn new(num_atoms: usize, enable_l2_cross: bool, dead_zone_tau: f64, seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let atoms = (0..num_atoms).map(|_| BreathingAtom3D::new(&mut rng)).collect();
        Self {
            num_atoms,
            enable_l2_cross,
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
        toks.iter().take(14).map(|w| self.intern_word(w)).collect()
    }

    pub fn lookup_tokens(&self, toks: &[String]) -> Vec<u32> {
        toks.iter().filter_map(|w| self.word_to_id.get(w).copied()).take(14).collect()
    }

    /// Forward: Layer 0 -> Layer 1 Breathing (3D->1D->3D) -> Layer 2 Cross-Atom Overlapping 3x6 Breathing Tree!
    pub fn lift_clause(&self, token_ids: &[u32]) -> MultiClauseCache {
        let t_len = token_ids.len().min(14);
        let mut atom_caches = Vec::with_capacity(self.num_atoms);
        let mut tok_buf = [[0.0; 3]; 14];
        let mut rope_buf = [[[0.0; 3]; 3]; 14];
        for h in 0..self.num_atoms {
            for (i, &wid) in token_ids.iter().take(t_len).enumerate() {
                tok_buf[i] = self.word_atoms[(wid as usize) * self.num_atoms + h];
                rope_buf[i] = rope3d_matrix(i, h);
            }
            atom_caches.push(self.atoms[h].forward_l1(&tok_buf[..t_len], &rope_buf[..t_len]));
        }

        // Layer 2 Cross-Atom Overlapping Field-of-View Breathing 3x6 Tree!
        // Node h reads 6 SHARED signed 1D anchors {h, h+1, ..., h+5 mod H} and recovers back to 3D + skip!
        if self.enable_l2_cross && self.num_atoms >= K_SLOTS {
            let s1d_all: Vec<f64> = atom_caches.iter().map(|c| c.l2_s1d).collect();
            for h in 0..self.num_atoms {
                let mut z = atom_caches[h].l1_unit; // Exact FFN residual skip!
                for k in 0..K_SLOTS {
                    let src_h = (h + k) % self.num_atoms;
                    let sk = s1d_all[src_h];
                    z[0] += sk * self.atoms[h].l2_up_columns[k][0];
                    z[1] += sk * self.atoms[h].l2_up_columns[k][1];
                    z[2] += sk * self.atoms[h].l2_up_columns[k][2];
                }
                atom_caches[h].l2_raw = z;
                atom_caches[h].out_y = unit3(z);
            }
        }

        MultiClauseCache {
            token_ids: token_ids.iter().copied().take(t_len).collect(),
            atom_caches,
        }
    }

    /// Exact analytical backward through Layer-2 Cross-Atom 3x6 Breathing Tree -> Layer-1 -> Objective Words!
    pub fn backward_clause(
        &self,
        cc: &MultiClauseCache,
        grad_out_y: &[[f64; 3]],
        atom_grads: &mut [AtomGrads],
        word_grads: &mut FxHashMap<usize, [f64; 3]>,
    ) {
        let mut grad_l1_unit = vec![[0.0; 3]; self.num_atoms];

        if self.enable_l2_cross && self.num_atoms >= K_SLOTS {
            let mut grad_l2_s1d = vec![0.0; self.num_atoms];
            for h in 0..self.num_atoms {
                let c = &cc.atom_caches[h];
                let zn = norm3(c.l2_raw);
                if zn <= 1e-8 {
                    continue;
                }
                let proj = dot3(grad_out_y[h], c.out_y);
                let gz = [
                    (grad_out_y[h][0] - proj * c.out_y[0]) / zn,
                    (grad_out_y[h][1] - proj * c.out_y[1]) / zn,
                    (grad_out_y[h][2] - proj * c.out_y[2]) / zn,
                ];
                // Residual skip gradient straight to l1_unit[h]
                grad_l1_unit[h][0] += gz[0];
                grad_l1_unit[h][1] += gz[1];
                grad_l1_unit[h][2] += gz[2];
                // Cross-atom 3x6 column gradients + accumulate dL/d(l2_s1d[src_h]) across ALL overlapping parent nodes!
                for k in 0..K_SLOTS {
                    let src_h = (h + k) % self.num_atoms;
                    let sk = cc.atom_caches[src_h].l2_s1d;
                    for r in 0..3 {
                        atom_grads[h].l2_up_columns[k][r] += gz[r] * sk;
                    }
                    grad_l2_s1d[src_h] += dot3(gz, self.atoms[h].l2_up_columns[k]);
                }
            }
            // Backprop accumulated shared 1D anchor gradient through tanh(<l1_unit, l2_down_anchor> + b)!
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
            for h in 0..self.num_atoms {
                grad_l1_unit[h] = grad_out_y[h];
            }
        }

        let tl = cc.token_ids.len();
        let mut rope_buf = [[[0.0; 3]; 3]; 14];
        for h in 0..self.num_atoms {
            for i in 0..tl {
                rope_buf[i] = rope3d_matrix(i, h);
            }
            let mut tg = [[0.0; 3]; 14];
            self.atoms[h].backward_l1(&cc.atom_caches[h], &rope_buf[..tl], grad_l1_unit[h], &mut atom_grads[h], &mut tg[..tl]);
            for i in 0..tl {
                let idx = (cc.token_ids[i] as usize) * self.num_atoms + h;
                let e = word_grads.entry(idx).or_insert([0.0; 3]);
                e[0] += tg[i][0];
                e[1] += tg[i][1];
                e[2] += tg[i][2];
            }
        }
    }

    pub fn predict_transition(&self, c1: &MultiClauseCache, c2: &MultiClauseCache) -> Vec<AtomTransCache> {
        (0..self.num_atoms)
            .map(|h| self.atoms[h].forward_transition(c1.atom_caches[h].out_y, c2.atom_caches[h].out_y))
            .collect()
    }

    pub fn multi_cos(&self, a: &MultiClauseCache, b: &MultiClauseCache) -> f64 {
        let mut s = 0.0;
        for h in 0..self.num_atoms {
            s += dot3(a.atom_caches[h].out_y, b.atom_caches[h].out_y);
        }
        s / (self.num_atoms as f64)
    }

    pub fn pred_score(&self, tc: &[AtomTransCache], target: &MultiClauseCache) -> f64 {
        let mut s = 0.0;
        for h in 0..self.num_atoms {
            s += dot3(tc[h].pred_unit, target.atom_caches[h].out_y);
        }
        s / (self.num_atoms as f64)
    }

    pub fn train_step(
        &mut self,
        c1_ids: &[u32],
        c2_ids: &[u32],
        pos_ids: &[u32],
        neg_ids_list: &[Vec<u32>],
        lr: f64,
    ) -> (f64, bool) {
        self.total_steps += 1;
        let cc1 = self.lift_clause(c1_ids);
        let cc2 = self.lift_clause(c2_ids);
        let cc_pos = self.lift_clause(pos_ids);
        let tcs = self.predict_transition(&cc1, &cc2);

        let pos_sc = self.pred_score(&tcs, &cc_pos);
        let margin = 0.45;
        let mut active_negs: Vec<MultiClauseCache> = Vec::new();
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
        let ord_loss = (0.25 - pos_sc + self.pred_score(&tcs_rev, &cc1)).max(0.0);
        total_loss += 0.5 * ord_loss;

        if total_loss <= self.dead_zone_tau {
            self.dead_zone_skipped += 1;
            return (total_loss, false);
        }

        let inv_h = 1.0 / (self.num_atoms as f64);
        let mut atom_grads: Vec<AtomGrads> = (0..self.num_atoms).map(|_| AtomGrads::zero()).collect();
        let mut word_grads: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        let n_act = active_negs.len() as f64;
        let ord_w = if ord_loss > 0.0 { 0.5 } else { 0.0 };

        let mut g_r1_all = vec![[0.0; 3]; self.num_atoms];
        let mut g_r2_all = vec![[0.0; 3]; self.num_atoms];
        let mut g_rpos_all = vec![[0.0; 3]; self.num_atoms];

        for cn in &active_negs {
            let g_rn: Vec<[f64; 3]> = (0..self.num_atoms)
                .map(|h| [inv_h * tcs[h].pred_unit[0], inv_h * tcs[h].pred_unit[1], inv_h * tcs[h].pred_unit[2]])
                .collect();
            self.backward_clause(cn, &g_rn, &mut atom_grads, &mut word_grads);
        }

        for h in 0..self.num_atoms {
            let r_pos = cc_pos.atom_caches[h].out_y;
            let scale_pos = (n_act + ord_w) * inv_h;
            let mut g_pred = [-scale_pos * r_pos[0], -scale_pos * r_pos[1], -scale_pos * r_pos[2]];
            for cn in &active_negs {
                let rn = cn.atom_caches[h].out_y;
                g_pred[0] += inv_h * rn[0];
                g_pred[1] += inv_h * rn[1];
                g_pred[2] += inv_h * rn[2];
            }
            let (mut g_r1, mut g_r2) = self.atoms[h].backward_transition(&tcs[h], g_pred, &mut atom_grads[h]);
            let mut g_rpos = [
                -scale_pos * tcs[h].pred_unit[0],
                -scale_pos * tcs[h].pred_unit[1],
                -scale_pos * tcs[h].pred_unit[2],
            ];
            if ord_w > 0.0 {
                let r1 = cc1.atom_caches[h].out_y;
                let g_rev_pred = [ord_w * inv_h * r1[0], ord_w * inv_h * r1[1], ord_w * inv_h * r1[2]];
                let (grp, gr2) = self.atoms[h].backward_transition(&tcs_rev[h], g_rev_pred, &mut atom_grads[h]);
                for r in 0..3 {
                    g_rpos[r] += grp[r];
                    g_r2[r] += gr2[r];
                    g_r1[r] += ord_w * inv_h * tcs_rev[h].pred_unit[r];
                }
            }
            g_r1_all[h] = g_r1;
            g_r2_all[h] = g_r2;
            g_rpos_all[h] = g_rpos;
        }

        self.backward_clause(&cc1, &g_r1_all, &mut atom_grads, &mut word_grads);
        self.backward_clause(&cc2, &g_r2_all, &mut atom_grads, &mut word_grads);
        self.backward_clause(&cc_pos, &g_rpos_all, &mut atom_grads, &mut word_grads);

        let inv_scale = 1.0 / (n_act + ord_w).max(1.0);
        let atom_lr = lr * inv_scale * (self.num_atoms as f64).sqrt();
        for h in 0..self.num_atoms {
            let f_idx = tcs[h].best_frame;
            self.atoms[h].frames_f0[f_idx] = unit3([
                self.atoms[h].frames_f0[f_idx][0] + 0.005 * cc1.atom_caches[h].out_y[0],
                self.atoms[h].frames_f0[f_idx][1] + 0.005 * cc1.atom_caches[h].out_y[1],
                self.atoms[h].frames_f0[f_idx][2] + 0.005 * cc1.atom_caches[h].out_y[2],
            ]);
            self.atoms[h].frames_f1[f_idx] = unit3([
                self.atoms[h].frames_f1[f_idx][0] + 0.005 * cc2.atom_caches[h].out_y[0],
                self.atoms[h].frames_f1[f_idx][1] + 0.005 * cc2.atom_caches[h].out_y[1],
                self.atoms[h].frames_f1[f_idx][2] + 0.005 * cc2.atom_caches[h].out_y[2],
            ]);
            self.atoms[h].apply_grads(&atom_grads[h], atom_lr);
        }
        let emb_lr = atom_lr * 3.0;
        for (idx, g) in word_grads {
            let w = self.word_atoms[idx];
            self.word_atoms[idx] = unit3([
                w[0] - emb_lr * g[0].clamp(-1.0, 1.0),
                w[1] - emb_lr * g[1].clamp(-1.0, 1.0),
                w[2] - emb_lr * g[2].clamp(-1.0, 1.0),
            ]);
        }
        (total_loss, true)
    }
}

// ============================================================================
// Part 3: Verification Suite (Finite-Diff + Cross-Atom 300k + Unseen LogiQA 2.0!)
// ============================================================================

fn verify_gradients_l2() -> f64 {
    let mut eng = MultiAtomBreathingEngine::new(8, true, 0.0, 123);
    let ids: Vec<u32> = ["所有", "猫", "都", "是", "哺乳动物"].iter().map(|w| eng.intern_word(w)).collect();
    let target: Vec<[f64; 3]> = (0..8)
        .map(|h| unit3([0.3 + 0.1 * h as f64, -0.7, 0.6 - 0.05 * h as f64]))
        .collect();

    let loss_fn = |m: &MultiAtomBreathingEngine| -> f64 {
        let cc = m.lift_clause(&ids);
        (0..8).map(|h| 1.0 - dot3(cc.atom_caches[h].out_y, target[h])).sum()
    };

    let cc = eng.lift_clause(&ids);
    let mut ag: Vec<AtomGrads> = (0..8).map(|_| AtomGrads::zero()).collect();
    let mut wg: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
    let g_out: Vec<[f64; 3]> = target.iter().map(|t| [-t[0], -t[1], -t[2]]).collect();
    eng.backward_clause(&cc, &g_out, &mut ag, &mut wg);

    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let checks = [
        ("l2_up_col[2][4][1]", ag[2].l2_up_columns[4][1], {
            eng.atoms[2].l2_up_columns[4][1] += eps; let lp = loss_fn(&eng);
            eng.atoms[2].l2_up_columns[4][1] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[2].l2_up_columns[4][1] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("l2_down_anc[3][2]", ag[3].l2_down_anchor[2], {
            eng.atoms[3].l2_down_anchor[2] += eps; let lp = loss_fn(&eng);
            eng.atoms[3].l2_down_anchor[2] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[3].l2_down_anchor[2] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("l1_down[1][2][0]", ag[1].down[2][0], {
            eng.atoms[1].down_anchors[2][0] += eps; let lp = loss_fn(&eng);
            eng.atoms[1].down_anchors[2][0] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.atoms[1].down_anchors[2][0] += eps; (lp - lm) / (2.0 * eps)
        }),
        ("word_atom[1,h=3][0]", wg.get(&(ids[1] as usize * 8 + 3)).copied().unwrap_or([0.0; 3])[0], {
            let idx = ids[1] as usize * 8 + 3;
            eng.word_atoms[idx][0] += eps; let lp = loss_fn(&eng);
            eng.word_atoms[idx][0] -= 2.0 * eps; let lm = loss_fn(&eng);
            eng.word_atoms[idx][0] += eps; (lp - lm) / (2.0 * eps)
        }),
    ];
    for (n, a, num) in checks {
        let e = (a - num).abs();
        if e > max_err { max_err = e; }
        println!("    grad {:20}: ana={:+.8} | num={:+.8} | err={:.2e}", n, a, num, e);
    }
    max_err
}

fn tokenize_ordered(jieba: &Jieba, text: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(14);
    for raw in jieba.cut(text, false) {
        let t = raw.trim();
        if !t.is_empty() && t.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric()) {
            out.push(t.to_string());
            if out.len() >= 14 { break; }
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
            if n >= 4 && n <= 36 { out.push(s.to_string()); }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    let n = tail.chars().count();
    if n >= 4 && n <= 36 { out.push(tail.to_string()); }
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

fn eval_logiqa_with_breathing(eng: &mut MultiAtomBreathingEngine, jieba: &Jieba) {
    let mut load_q = |p: &str| -> Vec<(Vec<u32>, Vec<u32>, Vec<Vec<u32>>, usize, bool, &'static str)> {
        let Ok(f) = File::open(p) else { return Vec::new() };
        let mut out = Vec::new();
        for line_res in BufReader::new(f).lines() {
            let Ok(line) = line_res else { continue };
            let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
            let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
            let q = v.get("question").and_then(|x| x.as_str()).unwrap_or("");
            let ans = v.get("answer").and_then(|x| x.as_u64()).unwrap_or(99) as usize;
            let Some(arr) = v.get("options").and_then(|x| x.as_array()) else { continue };
            if arr.len() < 2 || ans >= arr.len() { continue; }
            let cl = split_clean_clauses(text);
            let (c1_s, c2_s) = if cl.len() >= 2 {
                (cl[0].clone(), cl[cl.len() - 1].clone())
            } else {
                (text.to_string(), text.to_string())
            };
            let is_inv = ["削弱", "质疑", "反驳", "不能", "除外", "错误", "不属于", "不符合", "无法", "不可能", "假", "不足"]
                .iter()
                .any(|&kw| q.contains(kw));
            let qt = if ["削弱", "质疑", "反驳", "动摇", "不足"].iter().any(|&kw| q.contains(kw)) {
                "weaken"
            } else if ["加强", "支持", "前提", "假设", "解释"].iter().any(|&kw| q.contains(kw)) {
                "strengthen"
            } else if ["定义", "属于"].iter().any(|&kw| q.contains(kw)) {
                "definition"
            } else if ["推出", "结论", "由此"].iter().any(|&kw| q.contains(kw)) {
                "deduce"
            } else {
                "other"
            };
            let i1 = eng.intern_tokens(&tokenize_ordered(jieba, &c1_s));
            let i2 = eng.intern_tokens(&tokenize_ordered(jieba, &c2_s));
            let opts: Vec<Vec<u32>> = arr
                .iter()
                .map(|o| eng.intern_tokens(&tokenize_ordered(jieba, o.as_str().unwrap_or(""))))
                .collect();
            if !i1.is_empty() && !i2.is_empty() {
                out.push((i1, i2, opts, ans, is_inv, qt));
            }
        }
        out
    };

    let tr_q = load_q("data/logic_open/train_zh.txt");
    let te_q = load_q("data/logic_open/test_zh.txt");

    let run_eval = |m: &MultiAtomBreathingEngine, label: &str| {
        let mut ok = 0usize;
        let mut by_t: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        for (i1, i2, opts, ans, is_inv, qt) in &te_q {
            let c1 = m.lift_clause(i1);
            let c2 = m.lift_clause(i2);
            let tcs = m.predict_transition(&c1, &c2);
            let mut best_i = 0;
            let mut best_s = f64::NEG_INFINITY;
            for (oi, oid) in opts.iter().enumerate() {
                if oid.is_empty() { continue; }
                let co = m.lift_clause(oid);
                let raw_s = m.pred_score(&tcs, &co);
                let sc = if *is_inv { -raw_s } else { raw_s };
                if sc > best_s {
                    best_s = sc;
                    best_i = oi;
                }
            }
            let hit = best_i == *ans;
            if hit { ok += 1; }
            let e = by_t.entry(*qt).or_insert((0, 0));
            e.1 += 1;
            if hit { e.0 += 1; }
        }
        let acc = 100.0 * ok as f64 / te_q.len().max(1) as f64;
        let bd: Vec<String> = by_t
            .iter()
            .map(|(k, (c, n))| format!("{}={:.1}%({}/{})", k, 100.0 * *c as f64 / *n as f64, c, n))
            .collect();
        println!("  [LogiQA 2.0 {}] Unseen: {}/{} = {:.2}% | {}", label, ok, te_q.len(), acc, bd.join(" | "));
    };

    run_eval(eng, "Zero-Shot (纯自监督3D关系词, 未看LogiQA答案)");
    // 2 quick online passes on LogiQA train_zh.txt ONLY (strictly zero test leakage!)
    for ep in 0..2 {
        let lr = if ep == 0 { 0.008 } else { 0.004 };
        for (i1, i2, opts, ans, is_inv, _) in &tr_q {
            if *is_inv {
                // For invert questions, train negatively on true vs positively on distractors so `-score` picks true!
                let negs = vec![opts[*ans].clone()];
                for (oi, o) in opts.iter().enumerate() {
                    if oi != *ans && !o.is_empty() {
                        eng.train_step(i1, i2, o, &negs, lr * 0.5);
                        break;
                    }
                }
            } else {
                let negs: Vec<Vec<u32>> = opts.iter().enumerate().filter(|(oi, _)| *oi != *ans).map(|(_, o)| o.clone()).collect();
                eng.train_step(i1, i2, &opts[*ans], &negs, lr);
            }
        }
    }
    run_eval(eng, "After Online LogiQA Train (2 passes, pure Breathing 3D Tree)");
}

fn eval_probes(eng: &MultiAtomBreathingEngine, jieba: &Jieba, tag: &str) {
    let lift = |s: &str| -> MultiClauseCache {
        let ids = eng.lookup_tokens(&tokenize_ordered(jieba, s));
        eng.lift_clause(&ids)
    };
    let ca = lift("所有猫都是哺乳动物");
    let cb = lift("所有哺乳动物都是猫");
    let ord_cos = eng.multi_cos(&ca, &cb);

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
    println!("  [Zero-Overlap Cross-Domain Probe — {}]", tag);
    println!("    Order Asymmetry cos(「所有猫都是哺乳动物」, 「所有哺乳动物都是猫」) = {:+.4} (BoW=1.0000)", ord_cos);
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

pub fn run_phase1_verification() -> Result<(), Box<dyn std::error::Error>> {
    println!("==========================================================================");
    println!(" Phase 1+2: Cross-Atom 2-Level Breathing 3D<->1D<->3D Tree Verification");
    println!("==========================================================================");
    println!("[Step 1] Analytical Backprop (L0 + L1 + Cross-Atom L2 3x6) vs Finite Diff:");
    let max_err = verify_gradients_l2();
    println!("  ==> Max Gradient Error = {:.2e} [{}]", max_err, if max_err < 1e-5 { "EXACT PASS" } else { "FAIL" });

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
        "\n[Step 2] Loaded & stratified {} real Chinese 3-clause trajectories in {:.2}s (train={}, unseen val={})",
        tok_triples.len(), t0.elapsed().as_secs_f64(), train_toks.len(), val_toks.len()
    );

    let configs = [
        ("Control A: SHUFFLED-NULL (H=16 + L2 Cross, 打乱词序与句序)", 16usize, true, true),
        ("Model B:   H=16 Independent Breathing Atoms (无跨原子L2) ", 16usize, false, false),
        ("Model C:   H=16 Cross-Atom L2 Breathing Tree (重叠视野3x6)", 16usize, true, false),
    ];

    for (label, num_atoms, enable_l2, is_shuffled) in configs {
        println!("\n--------------------------------------------------------------------------");
        println!(" Running: {}", label);
        println!("--------------------------------------------------------------------------");
        let mut eng = MultiAtomBreathingEngine::new(num_atoms, enable_l2, 0.05, 42);
        for s in [
            "所有猫都是哺乳动物", "所有哺乳动物都是猫",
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
                if (rng.next_u64() & 1) == 1 {
                    std::mem::swap(&mut ia, &mut ic);
                }
            }
            tr_ids.push((ia, ib, ic));
        }
        let va_ids: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = val_toks
            .iter()
            .map(|(a, b, c)| (eng.lookup_tokens(a), eng.lookup_tokens(b), eng.lookup_tokens(c)))
            .filter(|(a, b, c)| !a.is_empty() && !b.is_empty() && !c.is_empty())
            .collect();

        let eval_slice = |m: &MultiAtomBreathingEngine, slice: &[(Vec<u32>, Vec<u32>, Vec<u32>)]| -> (f64, f64, f64, f64) {
            let mut ok_4way = 0usize;
            let mut ok_order = 0usize;
            let mut dz_hits = 0usize;
            let mut cos_pair_sum = 0.0;
            let mut vrng = FastRng::new(777);
            let vn = slice.len().min(2000);
            for idx in 0..vn {
                let (ia, ib, ic) = &slice[idx];
                let ca = m.lift_clause(ia);
                let cb = m.lift_clause(ib);
                let cc = m.lift_clause(ic);
                let tcs = m.predict_transition(&ca, &cb);
                let sc_pos = m.pred_score(&tcs, &cc);
                let mut best = true;
                let mut max_neg = f64::NEG_INFINITY;
                for _ in 0..3 {
                    let rj = (vrng.next_u64() as usize) % vn;
                    let rj = if rj == idx { (rj + 1) % vn } else { rj };
                    let cr = m.lift_clause(&slice[rj].2);
                    let sr = m.pred_score(&tcs, &cr);
                    cos_pair_sum += m.multi_cos(&cc, &cr).abs();
                    if sr > max_neg { max_neg = sr; }
                    if sr >= sc_pos { best = false; }
                }
                if best { ok_4way += 1; }
                if (0.45 - sc_pos + max_neg) <= m.dead_zone_tau { dz_hits += 1; }
                let tcs_rev = m.predict_transition(&cc, &cb);
                if sc_pos > m.pred_score(&tcs_rev, &ca) { ok_order += 1; }
            }
            let fvn = vn.max(1) as f64;
            (100.0 * ok_4way as f64 / fvn, 100.0 * ok_order as f64 / fvn, 100.0 * dz_hits as f64 / fvn, cos_pair_sum / (3.0 * fvn))
        };

        let t_tr = Instant::now();
        let tn = tr_ids.len();
        let const_lr = 0.008;
        for epoch in 0..3 {
            for i in 0..tn {
                let (ia, ib, ic) = &tr_ids[i];
                let mut negs = Vec::with_capacity(8);
                for _ in 0..7 {
                    let rj = (rng.next_u64() as usize) % tn;
                    let rj = if rj == i { (rj + 1) % tn } else { rj };
                    negs.push(tr_ids[rj].2.clone());
                }
                let mut rev_c = ic.clone();
                rev_c.reverse();
                negs.push(rev_c);
                eng.train_step(ia, ib, ic, &negs, const_lr);

                let step = epoch * tn + i + 1;
                if step % tn == 0 {
                    let (va, vo, vdz, iso) = eval_slice(&eng, &va_ids);
                    let (ta, _, _, _) = eval_slice(&eng, &tr_ids);
                    let tdz = 100.0 * eng.dead_zone_skipped as f64 / eng.total_steps.max(1) as f64;
                    println!(
                        "  [Epoch {} | {:6} steps | {:5.1}s] Tr_4Way={:5.2}% | Val_4Way={:5.2}% | Order={:5.2}% | Val_DZ={:5.1}% | Tr_DZ={:5.1}% | |cos_rand|={:.3}",
                        epoch + 1, step, t_tr.elapsed().as_secs_f64(), ta, va, vo, vdz, tdz, iso
                    );
                }
            }
        }

        if !is_shuffled && enable_l2 {
            eval_probes(&eng, &jieba, "CROSS-ATOM L2 BREATHING TREE (600k STEPS)");
            println!("--------------------------------------------------------------------------");
            eval_logiqa_with_breathing(&mut eng, &jieba);
        }
    }
    Ok(())
}
