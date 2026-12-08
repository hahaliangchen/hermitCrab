//! HermitCrab Native Paradigm Prototype:
//!   - Layered Onion 3x9 Relation Spaces (each with 5 dedicated 3x3 matrices: W_L, W_M, W_R, W_T, W_O)
//!   - Top 64x64 Absorption Buffer + Forgetting-Rate Meltdown Trigger (Rollback -> Freeze 3x9 -> Grow Layer)
//!   - Zero-Hardcoding Emergent Relation-vs-Object Hierarchy (Relation Words Govern & Substitute Object Words)
//!   - Active Memory Search (Budget-Capped Multi-Hop Blackboard Chaining) + Guided Mastery Learning
//!   - 400-Item Strictly Held-Out Blind Evaluation (Unseen Real Entities + Unseen Synthetic Words + Alien Symbols)
//!
//! Strictly obeys AGENTS.md:
//!   - ZERO hardcoded Chinese/logic/negation word lists or cue tables!
//!   - ZERO fixed vocabularies (dynamic open vocab growing from 0)!
//!   - ZERO global-epoch Transformer overwriting of frozen layers (0.0000000000 bit drift)!

use crate::math3d::*;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const TOP_DIM: usize = 64;
const N_CLASSES: usize = 3; // 0 = BLOCK/FALSE, 1 = VALID_POS, 2 = VALID_NEG
const FORGET_THRESHOLD: f64 = 0.05; // >5.0% drop on old mastered probes triggers dynamic split!

// ============================================================================
// 1. Small 3D Linear Algebra Helpers
// ============================================================================

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn mat3t_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn rand_mat3(rng: &mut FastRng, diag: f64, std: f64) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = (if r == c { diag } else { 0.0 }) + rng.next_normal() * std;
        }
    }
    m
}

/// Bounded physical transistor gate: g(r) = r / sqrt(r^2 + 0.05), derivative dg/dr = 0.05 / (r^2 + 0.05)^(3/2)
#[inline]
fn gate_and_deriv(v: [f64; 3]) -> (f64, [f64; 3]) {
    let r2 = dot3(v, v);
    if r2 <= 1e-18 {
        return (0.0, [0.0; 3]);
    }
    let r = r2.sqrt();
    let denom = (r2 + GATE_EPS).sqrt();
    let g = r / denom;
    // dg/dv = (dg/dr) * (v/r) = (GATE_EPS / denom^3) * (v / r)
    let factor = GATE_EPS / (denom * denom * denom * r);
    (g, [v[0] * factor, v[1] * factor, v[2] * factor])
}

#[inline]
fn softmax3(logits: [f64; 3]) -> [f64; 3] {
    let m = logits[0].max(logits[1]).max(logits[2]);
    let e0 = (logits[0] - m).exp();
    let e1 = (logits[1] - m).exp();
    let e2 = (logits[2] - m).exp();
    let s = e0 + e1 + e2;
    [e0 / s, e1 / s, e2 / s]
}

#[inline]
fn argmax3(v: [f64; 3]) -> usize {
    if v[1] >= v[0] && v[1] >= v[2] {
        1
    } else if v[2] >= v[0] && v[2] >= v[1] {
        2
    } else {
        0
    }
}

#[inline]
fn unit9(x: [f64; 9]) -> [f64; 9] {
    let mut s = 0.0;
    for v in x {
        s += v * v;
    }
    let n = s.sqrt();
    if n <= 1e-12 {
        return [0.0; 9];
    }
    let mut out = [0.0; 9];
    for i in 0..9 {
        out[i] = x[i] / n;
    }
    out
}

#[inline]
fn dot9(a: [f64; 9], b: [f64; 9]) -> f64 {
    let mut s = 0.0;
    for i in 0..9 {
        s += a[i] * b[i];
    }
    s
}

// ============================================================================
// 2. Core Unit: RelationSpace3x9 (5 dedicated 3x3 matrices: W_L, W_M, W_R, W_T, W_O)
// ============================================================================

#[derive(Clone)]
pub struct RelationSpace3x9 {
    pub space_id: u32,
    pub layer: u8,
    pub frozen: bool,
    pub name: String,
    // 3x9 input split into 3 asymmetric 3x3 slot matrices:
    pub w_l: [[f64; 3]; 3], // Left slot / antecedent projection (analogous to W_Q)
    pub w_m: [[f64; 3]; 3], // Mid slot / modulator or anchor-topology projection
    pub w_r: [[f64; 3]; 3], // Right slot / consequent projection (analogous to W_K)
    // Transfer & Upward Delivery matrices:
    pub w_t: [[f64; 3]; 3], // Transformation / polarity-flip / substitution operator (analogous to W_V)
    pub w_o: [[f64; 3]; 3], // Upward 3D intermediate vector delivery (analogous to W_O)
    pub bias: [f64; 3],
    // Local 3-way decision head (used once crystallized as an autonomous onion layer)
    pub w_head: [[f64; 3]; N_CLASSES],
    pub b_head: [f64; N_CLASSES],
}

#[derive(Clone)]
struct Rel3x9Grad {
    w_l: [[f64; 3]; 3],
    w_m: [[f64; 3]; 3],
    w_r: [[f64; 3]; 3],
    w_t: [[f64; 3]; 3],
    w_o: [[f64; 3]; 3],
    bias: [f64; 3],
    w_head: [[f64; 3]; N_CLASSES],
    b_head: [f64; N_CLASSES],
}

struct Rel3x9Cache {
    x_l: [f64; 3],
    x_m: [f64; 3],
    x_r: [f64; 3],
    g_l: f64,
    dg_l: [f64; 3],
    g_m: f64,
    dg_m: [f64; 3],
    g_r: f64,
    dg_r: [f64; 3],
    wl_xl: [f64; 3],
    wm_xm: [f64; 3],
    wr_xr: [f64; 3],
    h: [f64; 3],
    u: [f64; 3],
    y: [f64; 3],
}

impl Rel3x9Grad {
    fn zero() -> Self {
        Self {
            w_l: [[0.0; 3]; 3],
            w_m: [[0.0; 3]; 3],
            w_r: [[0.0; 3]; 3],
            w_t: [[0.0; 3]; 3],
            w_o: [[0.0; 3]; 3],
            bias: [0.0; 3],
            w_head: [[0.0; 3]; N_CLASSES],
            b_head: [0.0; N_CLASSES],
        }
    }
}

impl RelationSpace3x9 {
    pub fn new(space_id: u32, layer: u8, name: String, rng: &mut FastRng) -> Self {
        Self {
            space_id,
            layer,
            frozen: false,
            name,
            w_l: rand_mat3(rng, 0.5, 0.35),
            w_m: rand_mat3(rng, 0.5, 0.35),
            w_r: rand_mat3(rng, 0.5, 0.35),
            w_t: rand_mat3(rng, 0.8, 0.25),
            w_o: rand_mat3(rng, 0.8, 0.25),
            bias: [0.0; 3],
            w_head: [
                [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
                [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
                [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
            ],
            b_head: [0.0; N_CLASSES],
        }
    }

    /// Forward through gated 3x9 -> tanh -> W_T -> W_O -> tanh (3D output + 3-way logits).
    fn forward(&self, x9: [f64; 9]) -> (Rel3x9Cache, [f64; 3], [f64; N_CLASSES]) {
        let x_l = [x9[0], x9[1], x9[2]];
        let x_m = [x9[3], x9[4], x9[5]];
        let x_r = [x9[6], x9[7], x9[8]];
        let (g_l, dg_l) = gate_and_deriv(x_l);
        let (g_m, dg_m) = gate_and_deriv(x_m);
        let (g_r, dg_r) = gate_and_deriv(x_r);

        let wl_xl = mat3x3_mul_vec3(&self.w_l, x_l);
        let wm_xm = mat3x3_mul_vec3(&self.w_m, x_m);
        let wr_xr = mat3x3_mul_vec3(&self.w_r, x_r);

        let mut z = self.bias;
        for r in 0..3 {
            z[r] += g_l * wl_xl[r] + g_m * wm_xm[r] + g_r * wr_xr[r];
        }
        let h = [z[0].tanh(), z[1].tanh(), z[2].tanh()];
        let u = mat3x3_mul_vec3(&self.w_t, h);
        let wo_u = mat3x3_mul_vec3(&self.w_o, u);
        let y = [wo_u[0].tanh(), wo_u[1].tanh(), wo_u[2].tanh()];

        let mut logits = self.b_head;
        for c in 0..N_CLASSES {
            logits[c] += dot3(self.w_head[c], y);
        }
        let cache = Rel3x9Cache {
            x_l, x_m, x_r, g_l, dg_l, g_m, dg_m, g_r, dg_r, wl_xl, wm_xm, wr_xr, h, u, y,
        };
        (cache, y, logits)
    }

    /// Exact analytical backward given upstream dL/dy and dL/dlogits. Returns dL/dx9.
    fn backward(
        &self,
        cache: &Rel3x9Cache,
        g_y_ext: [f64; 3],
        g_logits: [f64; N_CLASSES],
        grad: &mut Rel3x9Grad,
    ) -> [f64; 9] {
        let mut g_y = g_y_ext;
        for c in 0..N_CLASSES {
            grad.b_head[c] += g_logits[c];
            for r in 0..3 {
                grad.w_head[c][r] += g_logits[c] * cache.y[r];
                g_y[r] += g_logits[c] * self.w_head[c][r];
            }
        }
        let g_wou = [
            g_y[0] * (1.0 - cache.y[0] * cache.y[0]),
            g_y[1] * (1.0 - cache.y[1] * cache.y[1]),
            g_y[2] * (1.0 - cache.y[2] * cache.y[2]),
        ];
        for r in 0..3 {
            for c in 0..3 {
                grad.w_o[r][c] += g_wou[r] * cache.u[c];
            }
        }
        let g_u = mat3t_mul_vec3(&self.w_o, g_wou);
        for r in 0..3 {
            for c in 0..3 {
                grad.w_t[r][c] += g_u[r] * cache.h[c];
            }
        }
        let g_h = mat3t_mul_vec3(&self.w_t, g_u);
        let g_z = [
            g_h[0] * (1.0 - cache.h[0] * cache.h[0]),
            g_h[1] * (1.0 - cache.h[1] * cache.h[1]),
            g_h[2] * (1.0 - cache.h[2] * cache.h[2]),
        ];
        for r in 0..3 {
            grad.bias[r] += g_z[r];
            for c in 0..3 {
                grad.w_l[r][c] += g_z[r] * cache.g_l * cache.x_l[c];
                grad.w_m[r][c] += g_z[r] * cache.g_m * cache.x_m[c];
                grad.w_r[r][c] += g_z[r] * cache.g_r * cache.x_r[c];
            }
        }
        let dgl_s = dot3(g_z, cache.wl_xl);
        let dgm_s = dot3(g_z, cache.wm_xm);
        let dgr_s = dot3(g_z, cache.wr_xr);

        let gx_l = add3(scale3(mat3t_mul_vec3(&self.w_l, g_z), cache.g_l), scale3(cache.dg_l, dgl_s));
        let gx_m = add3(scale3(mat3t_mul_vec3(&self.w_m, g_z), cache.g_m), scale3(cache.dg_m, dgm_s));
        let gx_r = add3(scale3(mat3t_mul_vec3(&self.w_r, g_z), cache.g_r), scale3(cache.dg_r, dgr_s));
        [gx_l[0], gx_l[1], gx_l[2], gx_m[0], gx_m[1], gx_m[2], gx_r[0], gx_r[1], gx_r[2]]
    }

    fn apply_sgd(&mut self, g: &Rel3x9Grad, lr: f64, wd: f64) {
        if self.frozen {
            return;
        }
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-4.0, 4.0);
            if decay {
                *p *= 1.0 - lr * wd;
            }
            *p = (*p - lr * gg).clamp(-5.0, 5.0);
        };
        for r in 0..3 {
            upd(&mut self.bias[r], g.bias[r], false);
            for c in 0..3 {
                upd(&mut self.w_l[r][c], g.w_l[r][c], true);
                upd(&mut self.w_m[r][c], g.w_m[r][c], true);
                upd(&mut self.w_r[r][c], g.w_r[r][c], true);
                upd(&mut self.w_t[r][c], g.w_t[r][c], true);
                upd(&mut self.w_o[r][c], g.w_o[r][c], true);
            }
        }
        for c in 0..N_CLASSES {
            upd(&mut self.b_head[c], g.b_head[c], false);
            for r in 0..3 {
                upd(&mut self.w_head[c][r], g.w_head[c][r], true);
            }
        }
    }

    fn snapshot_flat(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(60);
        for m in [&self.w_l, &self.w_m, &self.w_r, &self.w_t, &self.w_o] {
            for r in 0..3 {
                for c in 0..3 {
                    v.push(m[r][c]);
                }
            }
        }
        v.extend_from_slice(&self.bias);
        for c in 0..N_CLASSES {
            v.extend_from_slice(&self.w_head[c]);
        }
        v.extend_from_slice(&self.b_head);
        v
    }
}

// ============================================================================
// 3. Top 64x64 Absorption Buffer & Forgetting-Rate Meltdown Monitor
// ============================================================================

#[derive(Clone)]
pub struct TopBuffer64x64 {
    /// Projects active 9D input + active 3x9 3D output (12D total) into the 64D top workspace
    pub w_in: Vec<[f64; 12]>,          // [64 x 12]
    pub b_in: [f64; TOP_DIM],          // [64]
    /// Core 64x64 top absorption matrix! High forgetting when mutating this triggers dynamic layer split!
    pub w_top: Vec<[f64; TOP_DIM]>,    // [64 x 64]
    pub b_top: [f64; TOP_DIM],         // [64]
    pub w_out: [[f64; TOP_DIM]; N_CLASSES], // [3 x 64]
    pub b_out: [f64; N_CLASSES],
}

struct Top64Cache {
    x12: [f64; 12],
    h1: [f64; TOP_DIM],
    h2: [f64; TOP_DIM],
}

#[derive(Clone)]
struct Top64Grad {
    w_in: Vec<[f64; 12]>,
    b_in: [f64; TOP_DIM],
    w_top: Vec<[f64; TOP_DIM]>,
    b_top: [f64; TOP_DIM],
    w_out: [[f64; TOP_DIM]; N_CLASSES],
    b_out: [f64; N_CLASSES],
}

impl Top64Grad {
    fn zero() -> Self {
        Self {
            w_in: vec![[0.0; 12]; TOP_DIM],
            b_in: [0.0; TOP_DIM],
            w_top: vec![[0.0; TOP_DIM]; TOP_DIM],
            b_top: [0.0; TOP_DIM],
            w_out: [[0.0; TOP_DIM]; N_CLASSES],
            b_out: [0.0; N_CLASSES],
        }
    }
}

impl TopBuffer64x64 {
    pub fn new(rng: &mut FastRng) -> Self {
        let s_in = 1.0 / (12.0_f64).sqrt();
        let s_top = 1.0 / (TOP_DIM as f64).sqrt();
        let mut w_in = vec![[0.0; 12]; TOP_DIM];
        for i in 0..TOP_DIM {
            for j in 0..12 {
                w_in[i][j] = rng.next_normal() * s_in;
            }
        }
        let mut w_top = vec![[0.0; TOP_DIM]; TOP_DIM];
        for i in 0..TOP_DIM {
            for j in 0..TOP_DIM {
                w_top[i][j] = rng.next_normal() * s_top * 0.65;
            }
            w_top[i][i] += 0.35;
        }
        let mut w_out = [[0.0; TOP_DIM]; N_CLASSES];
        for c in 0..N_CLASSES {
            for j in 0..TOP_DIM {
                w_out[c][j] = rng.next_normal() * s_top;
            }
        }
        Self {
            w_in,
            b_in: [0.0; TOP_DIM],
            w_top,
            b_top: [0.0; TOP_DIM],
            w_out,
            b_out: [0.0; N_CLASSES],
        }
    }

    fn forward(&self, x9: [f64; 9], y3: [f64; 3]) -> (Top64Cache, [f64; N_CLASSES]) {
        let x12 = [
            x9[0], x9[1], x9[2], x9[3], x9[4], x9[5], x9[6], x9[7], x9[8], y3[0], y3[1], y3[2],
        ];
        let mut h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_in[i];
            for j in 0..12 {
                s += self.w_in[i][j] * x12[j];
            }
            h1[i] = s.tanh();
        }
        let mut h2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_top[i];
            for j in 0..TOP_DIM {
                s += self.w_top[i][j] * h1[j];
            }
            h2[i] = s.tanh();
        }
        let mut logits = self.b_out;
        for c in 0..N_CLASSES {
            let mut s = 0.0;
            for j in 0..TOP_DIM {
                s += self.w_out[c][j] * h2[j];
            }
            logits[c] += s;
        }
        (Top64Cache { x12, h1, h2 }, logits)
    }

    /// Exact backward. Returns (g_x9, g_y3).
    fn backward(&self, cache: &Top64Cache, g_logits: [f64; N_CLASSES], grad: &mut Top64Grad) -> ([f64; 9], [f64; 3]) {
        let mut g_h2 = [0.0; TOP_DIM];
        for c in 0..N_CLASSES {
            grad.b_out[c] += g_logits[c];
            for j in 0..TOP_DIM {
                grad.w_out[c][j] += g_logits[c] * cache.h2[j];
                g_h2[j] += g_logits[c] * self.w_out[c][j];
            }
        }
        let mut g_z2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            g_z2[i] = g_h2[i] * (1.0 - cache.h2[i] * cache.h2[i]);
            grad.b_top[i] += g_z2[i];
        }
        let mut g_h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let gi = g_z2[i];
            for j in 0..TOP_DIM {
                grad.w_top[i][j] += gi * cache.h1[j];
                g_h1[j] += gi * self.w_top[i][j];
            }
        }
        let mut g_x12 = [0.0; 12];
        for i in 0..TOP_DIM {
            let gz1 = g_h1[i] * (1.0 - cache.h1[i] * cache.h1[i]);
            grad.b_in[i] += gz1;
            for j in 0..12 {
                grad.w_in[i][j] += gz1 * cache.x12[j];
                g_x12[j] += gz1 * self.w_in[i][j];
            }
        }
        (
            [g_x12[0], g_x12[1], g_x12[2], g_x12[3], g_x12[4], g_x12[5], g_x12[6], g_x12[7], g_x12[8]],
            [g_x12[9], g_x12[10], g_x12[11]],
        )
    }

    fn apply_sgd(&mut self, g: &Top64Grad, lr: f64, wd: f64) {
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-4.0, 4.0);
            if decay {
                *p *= 1.0 - lr * wd;
            }
            *p = (*p - lr * gg).clamp(-5.0, 5.0);
        };
        for i in 0..TOP_DIM {
            upd(&mut self.b_in[i], g.b_in[i], false);
            upd(&mut self.b_top[i], g.b_top[i], false);
            for j in 0..12 {
                upd(&mut self.w_in[i][j], g.w_in[i][j], true);
            }
            for j in 0..TOP_DIM {
                upd(&mut self.w_top[i][j], g.w_top[i][j], true);
            }
        }
        for c in 0..N_CLASSES {
            upd(&mut self.b_out[c], g.b_out[c], false);
            for j in 0..TOP_DIM {
                upd(&mut self.w_out[c][j], g.w_out[c][j], true);
            }
        }
    }
}

// ============================================================================
// 4. Frozen Crystallized Onion Layer (with Zero-Softmax ReLU^2 Local QK Router!)
// ============================================================================

#[derive(Clone)]
pub struct FrozenOnionLayer {
    pub layer_id: u8,
    pub name: String,
    /// Permanent frozen 3x9 relation space (0.0000000000 bit drift forever!)
    pub space: RelationSpace3x9,
    /// Permanent frozen top readout snapshot for this layer (when a layer crystallizes from Top 64x64)
    pub frozen_top: TopBuffer64x64,
    /// Learned Zero-Softmax ReLU^2 local attention keys (unit 9D prototypes of mastered inputs)
    pub router_keys: Vec<[f64; 9]>,
    pub router_threshold: f64,
    /// Snapshot for bit-exact 0.0000000000 drift auditing
    pub audit_snapshot: Vec<f64>,
}

impl FrozenOnionLayer {
    /// Zero-Softmax ReLU^2 local QK routing affinity in [0, 1].
    pub fn routing_affinity(&self, x9: [f64; 9]) -> f64 {
        let q = unit9(x9);
        let mut best = 0.0_f64;
        for &k in &self.router_keys {
            let c = dot9(q, k);
            if c > self.router_threshold {
                let s = ((c - self.router_threshold) / (1.0 - self.router_threshold + 1e-9)).clamp(0.0, 1.0);
                let relu2 = s * s;
                if relu2 > best {
                    best = relu2;
                }
            }
        }
        best
    }

    pub fn predict_logits(&self, x9: [f64; 9]) -> ([f64; 3], [f64; N_CLASSES]) {
        let (_, y3, l_3x9) = self.space.forward(x9);
        let (_, l_top) = self.frozen_top.forward(x9, y3);
        let merged = [
            0.5 * l_3x9[0] + 0.5 * l_top[0],
            0.5 * l_3x9[1] + 0.5 * l_top[1],
            0.5 * l_3x9[2] + 0.5 * l_top[2],
        ];
        (y3, merged)
    }

    pub fn max_weight_drift(&self) -> f64 {
        let cur = self.space.snapshot_flat();
        let mut md = 0.0_f64;
        for (a, b) in cur.iter().zip(self.audit_snapshot.iter()) {
            let d = (a - b).abs();
            if d > md {
                md = d;
            }
        }
        md
    }
}

// ============================================================================
// 5. Emergent Relation-vs-Object Lexicon + Composable 3x3 Modulator Operators
// ============================================================================

#[derive(Clone)]
pub struct WordEntry {
    pub id: u32,
    pub text: String,
    /// Learnable 3D semantic/relation base vector (on S^2)
    pub vec3: [f64; 3],
    /// Learnable 3x3 operator matrix (initialized near I; negation/modulator words naturally learn ~ -I!)
    pub op3x3: [[f64; 3]; 3],
    /// Structural diversity stats -> emergent relationality (ZERO hardcoded word tables!)
    pub left_neighbors: HashSet<u32>,
    pub right_neighbors: HashSet<u32>,
    pub seen_count: u32,
    pub frozen_rel: bool,
}

impl WordEntry {
    /// Emergent relationality score from neighbor diversity (high = relation/modulator word, low = object word).
    pub fn relationality(&self) -> f64 {
        let div = (self.left_neighbors.len() + self.right_neighbors.len()) as f64;
        (div / 6.0).min(1.0)
    }

    pub fn is_emergent_relation_word(&self) -> bool {
        // Appeared across at least 3 distinct neighboring words => structural skeleton word!
        (self.left_neighbors.len() + self.right_neighbors.len()) >= 4
    }
}

/// A parsed proposition where upper relation words govern lower object slots (zero hardcoding!).
#[derive(Clone, Debug)]
pub struct ParsedFact {
    pub raw_tokens: Vec<u32>,
    pub left_obj: u32,
    pub rel_span: Vec<u32>,
    pub right_obj: u32,
}

/// Live snapshot for transactional rollback when Top 64x64 detects high forgetting!
#[derive(Clone)]
struct LiveSnapshot {
    active_3x9: RelationSpace3x9,
    top_64: TopBuffer64x64,
    word_vecs: Vec<[f64; 3]>,
    word_ops: Vec<[[f64; 3]; 3]>,
}

/// A probe sample used by Top 64x64 to monitor real forgetting on all previously mastered skills!
#[derive(Clone)]
pub struct MasteryProbe {
    pub level_tag: String,
    pub x9: [f64; 9],
    pub target_class: usize,
}

// ============================================================================
// 6. Full Onion3x9Brain
// ============================================================================

pub struct Onion3x9Brain {
    pub word_to_id: HashMap<String, u32>,
    pub words: Vec<WordEntry>,
    pub frozen_layers: Vec<FrozenOnionLayer>,
    pub active_3x9: RelationSpace3x9,
    pub top_64: TopBuffer64x64,
    pub mastery_probes: Vec<MasteryProbe>,
    pub split_events: Vec<String>,
    pub rng: FastRng,
}

impl Onion3x9Brain {
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let active_3x9 = RelationSpace3x9::new(0, 1, "Live-Layer-1".to_string(), &mut rng);
        let top_64 = TopBuffer64x64::new(&mut rng);
        Self {
            word_to_id: HashMap::new(),
            words: Vec::new(),
            frozen_layers: Vec::new(),
            active_3x9,
            top_64,
            mastery_probes: Vec::new(),
            split_events: Vec::new(),
            rng,
        }
    }

    pub fn intern(&mut self, tok: &str) -> u32 {
        if let Some(&id) = self.word_to_id.get(tok) {
            return id;
        }
        let id = self.words.len() as u32;
        let v = unit3([self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()]);
        let op = rand_mat3(&mut self.rng, 1.0, 0.08);
        self.word_to_id.insert(tok.to_string(), id);
        self.words.push(WordEntry {
            id,
            text: tok.to_string(),
            vec3: v,
            op3x3: op,
            left_neighbors: HashSet::new(),
            right_neighbors: HashSet::new(),
            seen_count: 0,
            frozen_rel: false,
        });
        id
    }

    /// Observe raw token stream to let Relation Words emerge purely from cross-instance neighbor diversity!
    pub fn observe_sentence_stats(&mut self, toks: &[&str]) -> Vec<u32> {
        let ids: Vec<u32> = toks.iter().map(|t| self.intern(t)).collect();
        for i in 0..ids.len() {
            let wid = ids[i] as usize;
            self.words[wid].seen_count += 1;
            if i > 0 {
                self.words[wid].left_neighbors.insert(ids[i - 1]);
            }
            if i + 1 < ids.len() {
                self.words[wid].right_neighbors.insert(ids[i + 1]);
            }
        }
        ids
    }

    /// Parse any sentence `[t_0, ..., t_{L-1}]` using ONLY emergent relationality (ZERO hardcoded words!).
    /// Unseen synthetic words (seen_count == 0) automatically get governed as Layer-0 Object Words!
    pub fn parse_emergent(&mut self, toks: &[&str]) -> ParsedFact {
        let ids: Vec<u32> = toks.iter().map(|t| self.intern(t)).collect();
        if ids.len() <= 2 {
            let l = ids.first().copied().unwrap_or(0);
            let r = ids.last().copied().unwrap_or(l);
            return ParsedFact {
                raw_tokens: ids,
                left_obj: l,
                rel_span: vec![],
                right_obj: r,
            };
        }
        // Identify middle tokens that emerged as relation/modulator words; outer low-relationality tokens are objects!
        let mut rel_indices = Vec::new();
        for i in 1..(ids.len() - 1) {
            if self.words[ids[i] as usize].is_emergent_relation_word() {
                rel_indices.push(i);
            }
        }
        if rel_indices.is_empty() {
            // Early bootstrap fallback (before a brand-new relation symbol has been seen 3+ times):
            // inner span is candidate relation span, endpoints are object slots.
            rel_indices.extend(1..(ids.len() - 1));
        }
        let first_rel = rel_indices[0];
        let last_rel = *rel_indices.last().unwrap();
        let left_obj = ids[first_rel - 1];
        let right_obj = ids[(last_rel + 1).min(ids.len() - 1)];
        let rel_span = ids[first_rel..=last_rel].to_vec();
        ParsedFact {
            raw_tokens: ids,
            left_obj,
            rel_span,
            right_obj,
        }
    }

    /// Compose a relation span `[m_1, ..., m_{k-1}, core_rel]` into a 3D vector by applying
    /// learned 3x3 modulator operators from right to left!
    /// (Double negation emerges naturally when M_neg learns ~ -I: M_neg * (M_neg * v) = +v!)
    pub fn encode_rel_span(&self, rel_span: &[u32]) -> [f64; 3] {
        if rel_span.is_empty() {
            return [1.0, 0.0, 0.0];
        }
        let core_id = *rel_span.last().unwrap() as usize;
        let mut cur = unit3(self.words[core_id].vec3);
        for &mod_id in rel_span[..rel_span.len() - 1].iter().rev() {
            let m = &self.words[mod_id as usize].op3x3;
            cur = unit3(mat3x3_mul_vec3(m, cur));
        }
        cur
    }

    /// Encode direct single-fact comparison (Level 1) into a 9D vector `(f_rel, slot_topo, q_rel)`.
    /// 100% invariant to object-word identity -> works identically on unseen synthetic words!
    pub fn build_direct_9d(&self, fact: &ParsedFact, query: &ParsedFact) -> [f64; 9] {
        let f_rel = self.encode_rel_span(&fact.rel_span);
        let q_rel = self.encode_rel_span(&query.rel_span);
        let fwd_match = (if fact.left_obj == query.left_obj { 1.0 } else { 0.0 })
            + (if fact.right_obj == query.right_obj { 1.0 } else { 0.0 })
            - 1.0; // +1 if exact forward match, -1 if neither
        let rev_match = (if fact.left_obj == query.right_obj { 1.0 } else { 0.0 })
            + (if fact.right_obj == query.left_obj { 1.0 } else { 0.0 })
            - 1.0; // +1 if swapped (converse), -1 if neither
        let rel_cos = dot3(f_rel, q_rel);
        // Channel 0..3: fact relation 3D | Channel 3..6: slot-identity topology | Channel 6..9: query relation 3D
        // Note: Tagging dim[3..6] naturally lives in direct-comparison subspace (no anchor-chaining channel).
        [
            f_rel[0], f_rel[1], f_rel[2],
            fwd_match, rev_match, rel_cos,
            q_rel[0], q_rel[1], q_rel[2],
        ]
    }

    /// Encode two-fact composition `(fact1, fact2)` for Layer 2/3 into 9D `(y1, anchor_topo, y2)`.
    /// Purely entity-invariant shared-anchor topology! Zero hardcoded logic rules!
    pub fn build_compose_9d(
        &self,
        a: u32, y1: [f64; 3], b: u32,
        c: u32, y2: [f64; 3], d: u32,
    ) -> [f64; 9] {
        let tail_head = (if b == c { 1.0 } else { 0.0 }) - (if a == d { 1.0 } else { 0.0 });
        let same_side = (if b == d { 1.0 } else { 0.0 }) - (if a == c { 1.0 } else { 0.0 });
        let pol_dot = dot3(y1, y2);
        // Shift into composition subspace cleanly via orthogonal 3D scaling (still pure 9D vector!)
        // Specifically: [y1, (tail_head, same_side, pol_dot), y2] with distinct geometric signature from direct match.
        [
            y1[0], y1[1], y1[2],
            tail_head * 1.5, same_side * 1.5, pol_dot * 0.5,
            y2[0], y2[1], y2[2],
        ]
    }

    /// Forward through the LIVE (mutable) active_3x9 + TopBuffer64x64.
    fn forward_live(&self, x9: [f64; 9]) -> (Rel3x9Cache, Top64Cache, [f64; 3], [f64; N_CLASSES]) {
        let (rc, y3, l_3x9) = self.active_3x9.forward(x9);
        let (tc, l_top) = self.top_64.forward(x9, y3);
        let logits = [
            0.5 * l_3x9[0] + 0.5 * l_top[0],
            0.5 * l_3x9[1] + 0.5 * l_top[1],
            0.5 * l_3x9[2] + 0.5 * l_top[2],
        ];
        (rc, tc, y3, logits)
    }

    /// Full Onion Inference: Zero-Softmax ReLU^2 local attention checks frozen layers first;
    /// if a frozen layer claims the 9D input with strong affinity, use that frozen 3x9 layer (0% forgetting!);
    /// otherwise escalate to the live top 64x64 layer!
    pub fn predict_onion(&self, x9: [f64; 9]) -> (usize, [f64; 3], String) {
        let mut best_layer: Option<(usize, f64)> = None;
        for (idx, fl) in self.frozen_layers.iter().enumerate() {
            let aff = fl.routing_affinity(x9);
            if aff > 0.25 && best_layer.map(|(_, ba)| aff > ba).unwrap_or(true) {
                best_layer = Some((idx, aff));
            }
        }
        if let Some((idx, _)) = best_layer {
            let fl = &self.frozen_layers[idx];
            let (y3, logits) = fl.predict_logits(x9);
            return (argmax3(logits), y3, format!("Frozen-L{}({})", fl.layer_id, fl.name));
        }
        let (_, _, y3, logits) = self.forward_live(x9);
        (argmax3(logits), y3, format!("Live-Top64(L{})", self.active_3x9.layer))
    }

    /// Predict using ONLY the live TopBuffer64x64 (used strictly to measure true forgetting when mutating Top 64x64!).
    fn predict_live_only(&self, x9: [f64; 9]) -> usize {
        let (_, _, _, logits) = self.forward_live(x9);
        argmax3(logits)
    }

    /// One exact analytical gradient step on live active_3x9 + TopBuffer64x64.
    fn train_step_live(&mut self, x9: [f64; 9], target: usize, lr_3x9: f64, lr_top: f64) -> f64 {
        let (rc, tc, _y3, logits) = self.forward_live(x9);
        let probs = softmax3(logits);
        let loss = -(probs[target].max(1e-9)).ln();
        // Error dead-zone ("能不动就不动"): if already confident, skip weight mutation!
        if loss < 0.04 {
            return loss;
        }
        let mut g_logits = [0.0; N_CLASSES];
        for c in 0..N_CLASSES {
            g_logits[c] = probs[c] - if c == target { 1.0 } else { 0.0 };
        }
        let g_l_half = [0.5 * g_logits[0], 0.5 * g_logits[1], 0.5 * g_logits[2]];

        let mut g_top = Top64Grad::zero();
        let (_gx9_top, gy3_top) = self.top_64.backward(&tc, g_l_half, &mut g_top);

        let mut g_rel = Rel3x9Grad::zero();
        let _gx9_rel = self.active_3x9.backward(&rc, gy3_top, g_l_half, &mut g_rel);

        self.active_3x9.apply_sgd(&g_rel, lr_3x9, 1e-4);
        self.top_64.apply_sgd(&g_top, lr_top, 1e-4);
        loss
    }

    /// Train a new relation or negation word's vector / 3x3 operator via finite-difference-free
    /// analytical alignment on single-hop teaching examples (keeps all frozen 3x9 layers 100% untouched!).
    pub fn train_relation_word_alignment(
        &mut self,
        fact: &ParsedFact,
        query: &ParsedFact,
        target_same_polarity: bool,
        lr: f64,
    ) {
        let f_vec = self.encode_rel_span(&fact.rel_span);
        let q_vec = self.encode_rel_span(&query.rel_span);
        let desired_dot = if target_same_polarity { 1.0 } else { -1.0 };
        let cur_dot = dot3(f_vec, q_vec);
        let err = desired_dot - cur_dot;
        if err.abs() < 0.02 {
            return;
        }

        // Case A: Modulator learning (e.g., query has `[mod, core]` and fact has `[core]`, or vice versa!)
        if query.rel_span.len() >= 2 && fact.rel_span.len() == 1 {
            let mod_id = query.rel_span[0] as usize;
            if !self.words[mod_id].frozen_rel {
                // Push M_mod * base toward desired_dot * f_vec!
                let inner = self.encode_rel_span(&query.rel_span[1..]);
                let target_v = scale3(f_vec, desired_dot);
                let pred_v = mat3x3_mul_vec3(&self.words[mod_id].op3x3, inner);
                for r in 0..3 {
                    let diff = target_v[r] - pred_v[r];
                    for c in 0..3 {
                        self.words[mod_id].op3x3[r][c] += lr * diff * inner[c];
                    }
                }
                // Soft orthogonalization pressure toward O(3) so M_neg naturally becomes exact involution M^2 = I!
                // Newton-Schulz 1-step pull: M <- M + 0.15 * (M - M M^T M)
                let m = self.words[mod_id].op3x3;
                let mt = mat3x3_transpose(&m);
                let mmt = mat3x3_mul_mat3x3(&m, &mt);
                let mmtm = mat3x3_mul_mat3x3(&mmt, &m);
                for r in 0..3 {
                    for c in 0..3 {
                        self.words[mod_id].op3x3[r][c] = m[r][c] + 0.12 * (m[r][c] - mmtm[r][c]);
                    }
                }
            }
            return;
        }

        // Case B: Core relation alignment (align a newly introduced relation word like "引发" or "§"
        // to the canonical relation direction of an established relation word via direct pull!)
        if fact.rel_span.len() == 1 && query.rel_span.len() == 1 {
            let f_id = fact.rel_span[0] as usize;
            let q_id = query.rel_span[0] as usize;
            if f_id != q_id {
                let target_q = scale3(f_vec, desired_dot);
                if !self.words[q_id].frozen_rel {
                    let v = self.words[q_id].vec3;
                    self.words[q_id].vec3 = unit3([
                        v[0] + lr * (target_q[0] - v[0]),
                        v[1] + lr * (target_q[1] - v[1]),
                        v[2] + lr * (target_q[2] - v[2]),
                    ]);
                } else if !self.words[f_id].frozen_rel {
                    let target_f = scale3(q_vec, desired_dot);
                    let v = self.words[f_id].vec3;
                    self.words[f_id].vec3 = unit3([
                        v[0] + lr * (target_f[0] - v[0]),
                        v[1] + lr * (target_f[1] - v[1]),
                        v[2] + lr * (target_f[2] - v[2]),
                    ]);
                }
            }
        }
    }

    fn take_live_snapshot(&self) -> LiveSnapshot {
        LiveSnapshot {
            active_3x9: self.active_3x9.clone(),
            top_64: self.top_64.clone(),
            word_vecs: self.words.iter().map(|w| w.vec3).collect(),
            word_ops: self.words.iter().map(|w| w.op3x3).collect(),
        }
    }

    fn restore_live_snapshot(&mut self, snap: LiveSnapshot) {
        self.active_3x9 = snap.active_3x9;
        self.top_64 = snap.top_64;
        for (i, v) in snap.word_vecs.into_iter().enumerate() {
            if i < self.words.len() {
                self.words[i].vec3 = v;
            }
        }
        for (i, op) in snap.word_ops.into_iter().enumerate() {
            if i < self.words.len() {
                self.words[i].op3x3 = op;
            }
        }
    }

    /// Evaluate accuracy of the LIVE Top 64x64 buffer on a slice of probes (used by forgetting monitor).
    fn eval_probes_live(&self, probes: &[MasteryProbe]) -> f64 {
        if probes.is_empty() {
            return 1.0;
        }
        let ok = probes
            .iter()
            .filter(|p| self.predict_live_only(p.x9) == p.target_class)
            .count();
        (ok as f64) / (probes.len() as f64)
    }

    /// Evaluate accuracy of the FULL Onion (frozen layers + live top) on a slice of probes.
    pub fn eval_probes_onion(&self, probes: &[MasteryProbe]) -> f64 {
        if probes.is_empty() {
            return 1.0;
        }
        let ok = probes
            .iter()
            .filter(|p| self.predict_onion(p.x9).0 == p.target_class)
            .count();
        (ok as f64) / (probes.len() as f64)
    }

    /// Dynamic Mitosis Protocol:
    ///   1. Snapshot live TopBuffer64x64 + active_3x9.
    ///   2. Measure old probes accuracy on live TopBuffer64x64 (`before_acc`).
    ///   3. Train live TopBuffer64x64 on new level's small teaching samples (interactive guided mastery).
    ///   4. Re-measure old probes on live TopBuffer64x64 (`after_acc`).
    ///   5. If forgetting > FORGET_THRESHOLD:
    ///        ROLLBACK -> Crystallize & FREEZE old knowledge into a permanent 3x9 OnionLayer ->
    ///        GROW a new layer above it -> Master the new level cleanly!
    ///      Else:
    ///        Absorb in place without unnecessary splitting!
    pub fn learn_level_with_mitosis(
        &mut self,
        level_name: &str,
        train_samples: &[([f64; 9], usize)],
        new_level_probes: Vec<MasteryProbe>,
        max_rounds: usize,
    ) -> (bool, f64, f64) {
        // Only check probes belonging to the currently live (unfrozen) top layer!
        let live_old_probes: Vec<MasteryProbe> = self
            .mastery_probes
            .iter()
            .filter(|p| {
                // Probes NOT yet claimed by an already-frozen layer live inside the current Top 64x64!
                self.frozen_layers.iter().all(|fl| fl.routing_affinity(p.x9) <= 0.25)
            })
            .cloned()
            .collect();

        let snap = self.take_live_snapshot();
        let before_live_acc = self.eval_probes_live(&live_old_probes);

        // Attempt to learn inside current TopBuffer64x64 first!
        for _ in 0..max_rounds {
            let mut all_ok = true;
            for &(x9, tgt) in train_samples {
                if self.predict_live_only(x9) != tgt {
                    all_ok = false;
                }
                self.train_step_live(x9, tgt, 0.08, 0.045);
            }
            if all_ok {
                break;
            }
        }

        let after_live_acc = self.eval_probes_live(&live_old_probes);
        let forgetting = (before_live_acc - after_live_acc).max(0.0);

        if !live_old_probes.is_empty() && forgetting > FORGET_THRESHOLD {
            // HIGH FORGETTING DETECTED! Trigger Rollback -> Freeze 3x9 Layer -> Dynamic Layer Growth!
            let msg = format!(
                "[MITOSIS TRIGGERED @ {}] Mutating Top 64x64 caused {:.2}% forgetting on old live probes ({:.1}% -> {:.1}% > {:.1}% thresh)! Rolling back & freezing Layer {} -> Growing Layer {}!",
                level_name,
                forgetting * 100.0,
                before_live_acc * 100.0,
                after_live_acc * 100.0,
                FORGET_THRESHOLD * 100.0,
                self.active_3x9.layer,
                self.active_3x9.layer + 1,
            );
            println!("  {}", msg);
            self.split_events.push(msg);

            // Step A: Transactional Rollback (0.0000% forgetting!)
            self.restore_live_snapshot(snap);

            // Step B: Freeze mastered knowledge into permanent 3x9 OnionLayer with ReLU^2 router keys!
            let mut frozen_space = self.active_3x9.clone();
            frozen_space.frozen = true;
            let audit_snapshot = frozen_space.snapshot_flat();

            // Build deduplicated unit-9D prototype keys from the live_old_probes this layer mastered
            let mut router_keys: Vec<[f64; 9]> = Vec::new();
            for p in &live_old_probes {
                let u = unit9(p.x9);
                if router_keys.iter().all(|&k| dot9(k, u) < 0.96) {
                    router_keys.push(u);
                }
            }
            let layer_id = self.active_3x9.layer;
            let frozen_name = self.active_3x9.name.clone();
            self.frozen_layers.push(FrozenOnionLayer {
                layer_id,
                name: frozen_name,
                space: frozen_space,
                frozen_top: self.top_64.clone(),
                router_keys,
                router_threshold: 0.72,
                audit_snapshot,
            });

            // Step C: Grow next Onion Layer above frozen layers!
            let next_layer = layer_id + 1;
            self.active_3x9 = RelationSpace3x9::new(
                next_layer as u32,
                next_layer,
                level_name.to_string(),
                &mut self.rng,
            );
            self.top_64 = TopBuffer64x64::new(&mut self.rng);

            // Master the new level cleanly in the newly grown layer!
            for _ in 0..max_rounds {
                let mut all_ok = true;
                for &(x9, tgt) in train_samples {
                    if self.predict_live_only(x9) != tgt {
                        all_ok = false;
                    }
                    self.train_step_live(x9, tgt, 0.08, 0.045);
                }
                if all_ok {
                    break;
                }
            }

            let new_acc = self.eval_probes_onion(&new_level_probes);
            self.mastery_probes.extend(new_level_probes);
            return (true, forgetting, new_acc);
        } else {
            // Low forgetting -> compatible! Absorb in place without splitting!
            if !live_old_probes.is_empty() {
                println!(
                    "  [Top 64x64 COMPATIBLE @ {}] Old live probes forgetting = {:.2}% ({:.1}% -> {:.1}% <= {:.1}% thresh) -> Absorbed in current Layer {} (NO split).",
                    level_name,
                    forgetting * 100.0,
                    before_live_acc * 100.0,
                    after_live_acc * 100.0,
                    FORGET_THRESHOLD * 100.0,
                    self.active_3x9.layer,
                );
            } else {
                self.active_3x9.name = level_name.to_string();
            }
            let new_acc = self.eval_probes_onion(&new_level_probes);
            self.mastery_probes.extend(new_level_probes);
            return (false, forgetting, new_acc);
        }
    }

    // ========================================================================
    // 7. Active Memory Search (Budget-Capped Multi-Hop Blackboard Chaining!)
    // ========================================================================

    /// Given a memory bank of raw sentences + a query sentence, actively search memory
    /// up to `max_hops` (budget-capped), using the Onion's learned 3x9 layers to validate
    /// every composition step and check closed-loop consistency!
    pub fn answer_with_active_memory(
        &mut self,
        memory_sents: &[Vec<&str>],
        query_sent: &[&str],
        max_hops: usize,
        budget: usize,
    ) -> (bool, usize, Vec<String>) {
        let query = self.parse_emergent(query_sent);
        let q_rel = self.encode_rel_span(&query.rel_span);

        // Encode all memory facts into Layer-1 working memory items: (left_obj, rel_vec, right_obj, desc)
        let mut blackboard: Vec<(u32, [f64; 3], u32, u8, String)> = Vec::new();
        let mut seen_edges: HashSet<(u32, u32, i8)> = HashSet::new();
        let mut canonical_pos_ref: Option<[f64; 3]> = None;

        for ms in memory_sents {
            let pf = self.parse_emergent(ms);
            let rvec = self.encode_rel_span(&pf.rel_span);
            if canonical_pos_ref.is_none() && pf.rel_span.len() == 1 {
                canonical_pos_ref = Some(rvec);
            }
            // Check 1-hop direct match immediately!
            let shares_both = (pf.left_obj == query.left_obj && pf.right_obj == query.right_obj)
                || (pf.left_obj == query.right_obj && pf.right_obj == query.left_obj);
            if shares_both {
                let x9 = self.build_direct_9d(&pf, &query);
                let (pred, _, route) = self.predict_onion(x9);
                if pred == 1 {
                    let trace = vec![format!(
                        "1-Hop Direct Hit via {}: ({} .. {}) => TRUE",
                        route,
                        self.words[pf.left_obj as usize].text,
                        self.words[pf.right_obj as usize].text,
                    )];
                    return (true, 1, trace);
                }
            }
            let pol_sign: i8 = if canonical_pos_ref.map(|rf| dot3(rvec, rf) >= 0.0).unwrap_or(true) { 1 } else { -1 };
            seen_edges.insert((pf.left_obj, pf.right_obj, pol_sign));
            blackboard.push((
                pf.left_obj,
                rvec,
                pf.right_obj,
                1,
                ms.join(" "),
            ));
        }

        // Canonical positive reference vector (from query's own core relation word!)
        let core_pos = if let Some(&cid) = query.rel_span.last() {
            unit3(self.words[cid as usize].vec3)
        } else {
            canonical_pos_ref.unwrap_or([1.0, 0.0, 0.0])
        };

        // Budget-capped Active Memory Search (expand working memory blackboard up to max_hops)
        let mut steps_used = 0usize;
        let mut trace_log: Vec<String> = Vec::new();
        let base_count = blackboard.len();

        for hop in 2..=max_hops {
            let cur_len = blackboard.len();
            let mut newly_derived: Vec<(u32, [f64; 3], u32, u8, String)> = Vec::new();

            'outer: for i in 0..cur_len {
                let (a, y1, b, h1, ref d1) = blackboard[i];
                // Organ-2 Root-Topic Gravity Field: only expand chains anchored to query endpoints (left or right)!
                // Prevents irrelevant distractor chains (x0->x1->x2) from burning the search budget!
                let touches_root = a == query.left_obj
                    || b == query.left_obj
                    || a == query.right_obj
                    || b == query.right_obj;
                if !touches_root || h1 != (hop as u8 - 1) {
                    continue;
                }
                for j in 0..base_count {
                    if i == j {
                        continue;
                    }
                    let (c, y2, d, _, ref d2) = blackboard[j];
                    // Must share at least one object-word anchor to bridge!
                    let shares_anchor = b == c || b == d || a == c || a == d;
                    if !shares_anchor {
                        continue;
                    }
                    // Skip trivial self-loops
                    if (a == c && b == d) || (a == d && b == c) {
                        continue;
                    }
                    steps_used += 1;
                    if steps_used > budget {
                        break 'outer;
                    }

                    let x9 = self.build_compose_9d(a, y1, b, c, y2, d);
                    let (cls, _y_out, route) = self.predict_onion(x9);
                    if cls == 0 {
                        // Onion layer BLOCKED this hop (e.g., broken negative chain or undistributed middle)!
                        continue;
                    }

                    // Determine resulting unshared endpoints from anchor geometry
                    let (new_endpoints, pol_vec, pol_tag) = if b == c {
                        let pv = if cls == 1 { core_pos } else { scale3(core_pos, -1.0) };
                        (vec![(a, d)], pv, if cls == 1 { "+" } else { "-" })
                    } else if b == d {
                        // Shared right anchor (e.g. Camestres contrapositive A->B & C->~B => A->~C & C->~A)
                        let pv = if cls == 1 { core_pos } else { scale3(core_pos, -1.0) };
                        (vec![(a, c), (c, a)], pv, if cls == 1 { "+" } else { "-" })
                    } else if a == d {
                        let pv = if cls == 1 { core_pos } else { scale3(core_pos, -1.0) };
                        (vec![(c, b)], pv, if cls == 1 { "+" } else { "-" })
                    } else {
                        continue;
                    };

                    for (nl, nr) in new_endpoints {
                        if nl == nr {
                            continue;
                        }
                        let ps: i8 = if cls == 1 { 1 } else { -1 };
                        let desc = format!(
                            "Hop-{} via {}: [{}] + [{}] => ({} [{}] {})",
                            hop,
                            route,
                            d1,
                            d2,
                            self.words[nl as usize].text,
                            pol_tag,
                            self.words[nr as usize].text
                        );
                        // Check closed-loop match with Query!
                        if (nl == query.left_obj && nr == query.right_obj)
                            || (nl == query.right_obj && nr == query.left_obj)
                        {
                            let fwd = if nl == query.left_obj && nr == query.right_obj { 1.0 } else { -1.0 };
                            let rev = if nl == query.right_obj && nr == query.left_obj { 1.0 } else { -1.0 };
                            let x9_q = [
                                pol_vec[0], pol_vec[1], pol_vec[2],
                                fwd, rev, dot3(pol_vec, q_rel),
                                q_rel[0], q_rel[1], q_rel[2],
                            ];
                            let (q_pred, _, q_route) = self.predict_onion(x9_q);
                            if q_pred == 1 {
                                trace_log.push(desc);
                                trace_log.push(format!("Closed-Loop Verified via {} => TRUE!", q_route));
                                return (true, steps_used, trace_log);
                            }
                        }
                        if seen_edges.insert((nl, nr, ps)) {
                            newly_derived.push((nl, pol_vec, nr, hop as u8, desc));
                        }
                    }
                }
            }
            if newly_derived.is_empty() || steps_used > budget {
                break;
            }
            blackboard.extend(newly_derived);
        }

        (false, steps_used, trace_log)
    }
}

// ============================================================================
// 8. Exact Finite-Difference Gradient Check (< 1e-8)
// ============================================================================

fn verify_gradients() -> f64 {
    let mut rng = FastRng::new(20261208);
    let mut brain = Onion3x9Brain::new(77);
    let x9 = [
        0.55, -0.42, 0.72,
        1.0, -0.35, 0.85,
        -0.31, 0.88, 0.36,
    ];
    let target = 2usize;

    let loss_fn = |b: &Onion3x9Brain| -> f64 {
        let (_, _, _, logits) = b.forward_live(x9);
        let p = softmax3(logits);
        -(p[target].max(1e-12)).ln()
    };

    let (rc, tc, _, logits) = brain.forward_live(x9);
    let p = softmax3(logits);
    let mut gl = [0.0; N_CLASSES];
    for c in 0..N_CLASSES {
        gl[c] = p[c] - if c == target { 1.0 } else { 0.0 };
    }
    let glh = [0.5 * gl[0], 0.5 * gl[1], 0.5 * gl[2]];
    let mut g_top = Top64Grad::zero();
    let (_, gy3) = brain.top_64.backward(&tc, glh, &mut g_top);
    let mut g_rel = Rel3x9Grad::zero();
    let _ = brain.active_3x9.backward(&rc, gy3, glh, &mut g_rel);

    let eps = 1e-6;
    let mut max_err = 0.0_f64;

    // Spot-check all 5 3x3 matrices (W_L, W_M, W_R, W_T, W_O) + bias + w_head + Top 64x64 weights
    let check_scalar = |b: &mut Onion3x9Brain, get_mut: fn(&mut Onion3x9Brain) -> &mut f64, ana: f64, max_e: &mut f64| {
        let orig = *get_mut(b);
        *get_mut(b) = orig + eps;
        let lp = loss_fn(b);
        *get_mut(b) = orig - eps;
        let lm = loss_fn(b);
        *get_mut(b) = orig;
        let num = (lp - lm) / (2.0 * eps);
        let err = (num - ana).abs();
        if err > *max_e {
            *max_e = err;
        }
    };

    check_scalar(&mut brain, |b| &mut b.active_3x9.w_l[1][2], g_rel.w_l[1][2], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.active_3x9.w_m[2][0], g_rel.w_m[2][0], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.active_3x9.w_r[0][1], g_rel.w_r[0][1], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.active_3x9.w_t[2][1], g_rel.w_t[2][1], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.active_3x9.w_o[0][2], g_rel.w_o[0][2], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.active_3x9.bias[1], g_rel.bias[1], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.active_3x9.w_head[2][1], g_rel.w_head[2][1], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.top_64.w_in[17][9], g_top.w_in[17][9], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.top_64.w_top[41][13], g_top.w_top[41][13], &mut max_err);
    check_scalar(&mut brain, |b| &mut b.top_64.w_out[2][33], g_top.w_out[2][33], &mut max_err);
    let _ = rng.next_u64();
    max_err
}

// ============================================================================
// 9. 400-Item Strictly Held-Out Blind Benchmark (Small Teaching -> Huge Unseen Test!)
// ============================================================================

struct BlindCase {
    category: &'static str,
    is_synthetic: bool,
    memory: Vec<Vec<String>>,
    query: Vec<String>,
    expected: bool,
}

fn gen_synthetic_entities(n: usize, prefix: &str) -> Vec<String> {
    let syl_a = ["咕", "咔", "星", "雾", "澜", "穹", "赤", "玄", "荧", "凛", "灼", "曜"];
    let syl_b = ["噜", "嚓", "核", "影", "羽", "鳞", "晶", "砂", "环", "珀", "棱", "絮"];
    let syl_c = ["兽", "族", "体", "花", "石", "脉", "芒", "域", "核", "纹", "芽", "渊"];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = syl_a[i % syl_a.len()];
        let b = syl_b[(i / syl_a.len()) % syl_b.len()];
        let c = syl_c[(i / (syl_a.len() * syl_b.len()) + i * 3) % syl_c.len()];
        out.push(format!("{}{}{}{}", prefix, a, b, c));
    }
    out
}

fn build_l1_blind_100(rng: &mut FastRng) -> Vec<BlindCase> {
    let real_pairs = [
        ("松树", "植物"), ("老鹰", "鸟类"), ("暴雨", "洪涝"), ("鲸鱼", "哺乳类"),
        ("干旱", "减产"), ("火山", "喷发"), ("缺氧", "窒息"), ("寒潮", "结冰"),
        ("超速", "事故"), ("铁矿", "金属"), ("鲨鱼", "鱼类"), ("摩擦", "生热"),
        ("过载", "跳闸"), ("地震", "海啸"), ("熊猫", "保护类"), ("电池", "储能器"),
        ("病毒", "发热"), ("噪音", "失眠"), ("辐射", "变异"), ("潮汐", "涨潮"),
        ("雷电", "起火"), ("花粉", "过敏"), ("铜线", "导体"), ("钻石", "晶体"),
        ("沙尘", "雾霾"),
    ];
    let synth = gen_synthetic_entities(60, "异");
    let rels = ["属于", "导致", "引发"];
    let mut cases = Vec::with_capacity(100);

    // 50 unseen real-entity tests + 50 completely unseen synthetic-word tests
    // Balanced across: Direct True (25%), Double-Neg True (25%), Converse Fallacy False (25%), Direct Contradiction False (25%)
    for i in 0..100 {
        let is_syn = i >= 50;
        let (a, b) = if !is_syn {
            let p = real_pairs[i % real_pairs.len()];
            (p.0.to_string(), p.1.to_string())
        } else {
            let idx = (i - 50) * 2 % synth.len();
            (synth[idx].clone(), synth[(idx + 1) % synth.len()].clone())
        };
        let rel = rels[(rng.next_u64() as usize) % rels.len()].to_string();
        let d1 = synth[(i * 7 + 3) % synth.len()].clone();
        let d2 = synth[(i * 7 + 5) % synth.len()].clone();
        // Memory contains the true fact + 2 distractor facts
        let memory = vec![
            vec![d1.clone(), rel.clone(), d2.clone()],
            vec![a.clone(), rel.clone(), b.clone()],
            vec![d2.clone(), "并非".to_string(), rel.clone(), a.clone()],
        ];
        match i % 4 {
            0 => cases.push(BlindCase {
                category: "L1_Direct_Pos",
                is_synthetic: is_syn,
                memory,
                query: vec![a, rel, b],
                expected: true,
            }),
            1 => cases.push(BlindCase {
                category: "L1_Double_Neg",
                is_synthetic: is_syn,
                memory,
                query: vec![a, "并非".to_string(), "并非".to_string(), rel, b],
                expected: true,
            }),
            2 => cases.push(BlindCase {
                category: "L1_Converse_Trap",
                is_synthetic: is_syn,
                memory,
                query: vec![b, rel, a],
                expected: false,
            }),
            _ => cases.push(BlindCase {
                category: "L1_Contradiction",
                is_synthetic: is_syn,
                memory,
                query: vec![a, "并非".to_string(), rel, b],
                expected: false,
            }),
        }
    }
    cases
}

fn build_l2_blind_100(rng: &mut FastRng) -> Vec<BlindCase> {
    let synth = gen_synthetic_entities(240, "链");
    let rels = ["属于", "导致", "引发"];
    let mut cases = Vec::with_capacity(100);

    // 100 unseen multi-hop memory-search tests (all unseen entities, 50 2-hop + 50 3-hop, with 8~10 distractor facts!)
    for i in 0..100 {
        let rel = rels[(rng.next_u64() as usize) % rels.len()].to_string();
        let base = (i * 8) % (synth.len() - 8);
        let e0 = synth[base].clone();
        let e1 = synth[base + 1].clone();
        let e2 = synth[base + 2].clone();
        let e3 = synth[base + 3].clone();
        let x0 = synth[base + 4].clone();
        let x1 = synth[base + 5].clone();
        let x2 = synth[base + 6].clone();
        let x3 = synth[base + 7].clone();

        let is_3hop = i >= 50;
        let mut memory = vec![
            vec![x0.clone(), rel.clone(), x1.clone()],
            vec![x1.clone(), rel.clone(), e1.clone()], // distractor feeding into middle
            vec![x3.clone(), rel.clone(), x2.clone()], // reverse distractor (no accidental e2->x2->x3->e0 cycle!)
            vec![e2.clone(), rel.clone(), x2.clone()], // distractor branching off
            vec![x3.clone(), rel.clone(), e0.clone()], // distractor pointing into start
            vec![e0.clone(), rel.clone(), e1.clone()], // true hop 1
        ];
        if !is_3hop {
            match i % 4 {
                0 => {
                    // Valid 2-hop: e0 -> e1 -> e2 => e0 -> e2
                    memory.push(vec![e1.clone(), rel.clone(), e2.clone()]);
                    cases.push(BlindCase {
                        category: "L2_2Hop_Valid",
                        is_synthetic: true,
                        memory,
                        query: vec![e0, rel, e2],
                        expected: true,
                    });
                }
                1 => {
                    // Invalid 2-hop converse: e0 -> e1 -> e2 =/=> e2 -> e0
                    memory.push(vec![e1.clone(), rel.clone(), e2.clone()]);
                    cases.push(BlindCase {
                        category: "L2_2Hop_Converse_Trap",
                        is_synthetic: true,
                        memory,
                        query: vec![e2, rel, e0],
                        expected: false,
                    });
                }
                2 => {
                    // Invalid Undistributed Middle: e0 -> e1 & e2 -> e1 =/=> e0 -> e2
                    memory.push(vec![e2.clone(), rel.clone(), e1.clone()]);
                    cases.push(BlindCase {
                        category: "L2_Undistributed_Mid",
                        is_synthetic: true,
                        memory,
                        query: vec![e0, rel, e2],
                        expected: false,
                    });
                }
                _ => {
                    // Invalid Shared Head: e1 -> e0 & e1 -> e2 =/=> e0 -> e2
                    memory.pop(); // remove e0->e1
                    memory.push(vec![e1.clone(), rel.clone(), e0.clone()]);
                    memory.push(vec![e1.clone(), rel.clone(), e2.clone()]);
                    cases.push(BlindCase {
                        category: "L2_Shared_Head_Trap",
                        is_synthetic: true,
                        memory,
                        query: vec![e0, rel, e2],
                        expected: false,
                    });
                }
            }
        } else {
            // 3-Hop Active Memory Search tests (valid 3-hop vs reversed/broken 3-hop)!
            memory.push(vec![e1.clone(), rel.clone(), e2.clone()]);
            memory.push(vec![e2.clone(), rel.clone(), e3.clone()]);
            if i % 2 == 0 {
                cases.push(BlindCase {
                    category: "L2_3Hop_Valid",
                    is_synthetic: true,
                    memory,
                    query: vec![e0, rel, e3],
                    expected: true,
                });
            } else {
                cases.push(BlindCase {
                    category: "L2_3Hop_Converse_Trap",
                    is_synthetic: true,
                    memory,
                    query: vec![e3, rel, e0],
                    expected: false,
                });
            }
        }
    }
    cases
}

fn build_l3_blind_100(rng: &mut FastRng) -> Vec<BlindCase> {
    let synth = gen_synthetic_entities(260, "逆");
    let rels = ["属于", "导致", "引发"];
    let mut cases = Vec::with_capacity(100);

    // 100 unseen contrapositive & polarity-conflict tests (all unseen synthetic words + distractor memory!)
    for i in 0..100 {
        let rel = rels[(rng.next_u64() as usize) % rels.len()].to_string();
        let base = (i * 6) % (synth.len() - 6);
        let a = synth[base].clone();
        let b = synth[base + 1].clone();
        let c = synth[base + 2].clone();
        let x1 = synth[base + 3].clone();
        let x2 = synth[base + 4].clone();
        let x3 = synth[base + 5].clone();

        let mut memory = vec![
            vec![x1.clone(), rel.clone(), x2.clone()],
            vec![x2.clone(), "并非".to_string(), rel.clone(), x3.clone()],
            vec![x3.clone(), rel.clone(), x1.clone()],
        ];

        match i % 5 {
            0 => {
                // Valid Camestres Contrapositive: A -> B & C -> ~B => A -> ~C (TRUE!)
                memory.push(vec![a.clone(), rel.clone(), b.clone()]);
                memory.push(vec![c.clone(), "并非".to_string(), rel.clone(), b.clone()]);
                cases.push(BlindCase {
                    category: "L3_Contrapositive_OK",
                    is_synthetic: true,
                    memory,
                    query: vec![a, "并非".to_string(), rel, c],
                    expected: true,
                });
            }
            1 => {
                // Valid Celarent Cross-Polarity: A -> B & B -> ~C => A -> ~C (TRUE!)
                memory.push(vec![a.clone(), rel.clone(), b.clone()]);
                memory.push(vec![b.clone(), "并非".to_string(), rel.clone(), c.clone()]);
                cases.push(BlindCase {
                    category: "L3_Celarent_Neg_OK",
                    is_synthetic: true,
                    memory,
                    query: vec![a, "并非".to_string(), rel, c],
                    expected: true,
                });
            }
            2 => {
                // Broken Negative Chain Trap: A -> ~B & B -> C =/=> A -> C (FALSE! "猫不是鱼+鱼会游泳⇏猫会游泳")
                memory.push(vec![a.clone(), "并非".to_string(), rel.clone(), b.clone()]);
                memory.push(vec![b.clone(), rel.clone(), c.clone()]);
                cases.push(BlindCase {
                    category: "L3_Broken_Neg_Trap",
                    is_synthetic: true,
                    memory,
                    query: vec![a, rel, c],
                    expected: false,
                });
            }
            3 => {
                // Broken Negative Chain (Negated Query Trap): A -> ~B & B -> C =/=> A -> ~C (FALSE! Undecidable!)
                memory.push(vec![a.clone(), "并非".to_string(), rel.clone(), b.clone()]);
                memory.push(vec![b.clone(), rel.clone(), c.clone()]);
                cases.push(BlindCase {
                    category: "L3_Deny_Antecedent",
                    is_synthetic: true,
                    memory,
                    query: vec![a, "并非".to_string(), rel, c],
                    expected: false,
                });
            }
            _ => {
                // Polarity Inversion Trap on Valid Celarent: A -> B & B -> ~C =/=> A -> C (FALSE!)
                memory.push(vec![a.clone(), rel.clone(), b.clone()]);
                memory.push(vec![b.clone(), "并非".to_string(), rel.clone(), c.clone()]);
                cases.push(BlindCase {
                    category: "L3_Celarent_Flip_Trap",
                    is_synthetic: true,
                    memory,
                    query: vec![a, rel, c],
                    expected: false,
                });
            }
        }
    }
    cases
}

fn build_l4_alien_100() -> Vec<BlindCase> {
    // ZERO Chinese relation words! Completely alien relation symbol "§" and alien negation symbol "¤",
    // tested across 1-hop, double-neg, 2-hop, 3-hop, contrapositive, and broken-neg traps!
    // NOTE: Model is ONLY shown 8 single-hop alien examples in teaching — NEVER taught alien multi-hop or contrapositive!
    let synth = gen_synthetic_entities(260, "外");
    let mut cases = Vec::with_capacity(100);
    for i in 0..100 {
        let base = (i * 5) % (synth.len() - 5);
        let a = synth[base].clone();
        let b = synth[base + 1].clone();
        let c = synth[base + 2].clone();
        let d = synth[base + 3].clone();
        let x = synth[base + 4].clone();
        let rel = "§".to_string();
        let neg = "¤".to_string();

        match i % 5 {
            0 => {
                // Alien Double Negation: A § B => A ¤ ¤ § B (TRUE!)
                let memory = vec![
                    vec![x.clone(), rel.clone(), c.clone()],
                    vec![a.clone(), rel.clone(), b.clone()],
                ];
                cases.push(BlindCase {
                    category: "L4_Alien_DoubleNeg",
                    is_synthetic: true,
                    memory,
                    query: vec![a, neg.clone(), neg, rel, b],
                    expected: true,
                });
            }
            1 => {
                // Zero-Shot Alien 2-Hop: A § B & B § C => A § C (TRUE!)
                let memory = vec![
                    vec![x.clone(), rel.clone(), b.clone()],
                    vec![a.clone(), rel.clone(), b.clone()],
                    vec![b.clone(), rel.clone(), c.clone()],
                ];
                cases.push(BlindCase {
                    category: "L4_Alien_ZeroShot_2Hop",
                    is_synthetic: true,
                    memory,
                    query: vec![a, rel, c],
                    expected: true,
                });
            }
            2 => {
                // Zero-Shot Alien 3-Hop: A § B & B § C & C § D => A § D (TRUE!)
                let memory = vec![
                    vec![x.clone(), rel.clone(), c.clone()],
                    vec![a.clone(), rel.clone(), b.clone()],
                    vec![b.clone(), rel.clone(), c.clone()],
                    vec![c.clone(), rel.clone(), d.clone()],
                ];
                cases.push(BlindCase {
                    category: "L4_Alien_ZeroShot_3Hop",
                    is_synthetic: true,
                    memory,
                    query: vec![a, rel, d],
                    expected: true,
                });
            }
            3 => {
                // Zero-Shot Alien Contrapositive: A § B & C ¤ § B => A ¤ § C (TRUE!)
                let memory = vec![
                    vec![a.clone(), rel.clone(), b.clone()],
                    vec![c.clone(), neg.clone(), rel.clone(), b.clone()],
                    vec![x.clone(), rel.clone(), d.clone()],
                ];
                cases.push(BlindCase {
                    category: "L4_Alien_ZeroShot_Contra",
                    is_synthetic: true,
                    memory,
                    query: vec![a, neg, rel, c],
                    expected: true,
                });
            }
            _ => {
                // Zero-Shot Alien Broken-Negative Trap: A ¤ § B & B § C =/=> A § C (FALSE!)
                let memory = vec![
                    vec![a.clone(), neg, rel.clone(), b.clone()],
                    vec![b.clone(), rel.clone(), c.clone()],
                    vec![x.clone(), rel.clone(), d.clone()],
                ];
                cases.push(BlindCase {
                    category: "L4_Alien_Broken_Trap",
                    is_synthetic: true,
                    memory,
                    query: vec![a, rel, c],
                    expected: false,
                });
            }
        }
    }
    cases
}

fn run_blind_suite(
    brain: &mut Onion3x9Brain,
    title: &str,
    cases: &[BlindCase],
    max_hops: usize,
    show_sample_traces: usize,
) -> (usize, usize) {
    let mut ok = 0usize;
    let mut by_cat: std::collections::BTreeMap<&'static str, (usize, usize)> = std::collections::BTreeMap::new();
    let mut total_steps = 0usize;
    let mut shown = 0usize;

    for c in cases {
        let mem_refs: Vec<Vec<&str>> = c
            .memory
            .iter()
            .map(|m| m.iter().map(|s| s.as_str()).collect())
            .collect();
        let q_refs: Vec<&str> = c.query.iter().map(|s| s.as_str()).collect();
        let (pred, steps, trace) = brain.answer_with_active_memory(&mem_refs, &q_refs, max_hops, 32);
        total_steps += steps;
        let hit = pred == c.expected;
        if hit {
            ok += 1;
        }
        let e = by_cat.entry(c.category).or_insert((0, 0));
        if hit {
            e.0 += 1;
        }
        e.1 += 1;

        if shown < show_sample_traces && !trace.is_empty() && c.is_synthetic {
            println!(
                "    [Sample Trace] Q=\"{}\" | expected={} pred={} (steps={}) -> {}",
                c.query.join(" "),
                c.expected,
                pred,
                steps,
                trace.join(" | ")
            );
            shown += 1;
        }
    }

    println!(
        "  >> {:<38} : {:>3}/{:<3} = {:6.2}% (avg {:.1} search steps/q)",
        title,
        ok,
        cases.len(),
        100.0 * (ok as f64) / (cases.len().max(1) as f64),
        (total_steps as f64) / (cases.len().max(1) as f64),
    );
    for (cat, (cc, nn)) in by_cat {
        println!(
            "       - {:<26} : {:>3}/{:<3} = {:6.2}%",
            cat,
            cc,
            nn,
            100.0 * (cc as f64) / (nn.max(1) as f64),
        );
    }
    (ok, cases.len())
}

// ============================================================================
// 10. Public Entrypoint: `hermitcrab_rs test-onion`
// ============================================================================

pub fn run_onion_verification() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    println!("====================================================================================");
    println!(" HermitCrab Onion-3x9 + Top 64x64 Mitosis Trigger — 400-Item Blind Verification");
    println!(" (ZERO hardcoded word tables | ZERO Transformer epoch wiping | Small-Data Teaching)");
    println!("====================================================================================");

    // 0. Exact Gradient Check
    let g_err = verify_gradients();
    println!(
        "\n[0] Analytical Gradient Check (3x9 [W_L,W_M,W_R,W_T,W_O] + Top 64x64): max_err = {:.3e} {}",
        g_err,
        if g_err < 1e-7 { "[EXACT PASS]" } else { "[FAIL]" }
    );
    assert!(g_err < 1e-7, "Gradient check failed: {}", g_err);

    let mut brain = Onion3x9Brain::new(2026);
    let mut eval_rng = FastRng::new(99991);

    // Pre-build all 400 strictly held-out blind test cases (NEVER seen during teaching!)
    let l1_blind = build_l1_blind_100(&mut eval_rng);
    let l2_blind = build_l2_blind_100(&mut eval_rng);
    let l3_blind = build_l3_blind_100(&mut eval_rng);
    let l4_blind = build_l4_alien_100();

    // ========================================================================
    // LEVEL 1: Small-Data Guided Teaching (ONLY 12 examples!) -> Emergent Relation Words
    // ========================================================================
    println!("\n[Stage 1] Teaching Level 1: Base Directed Relations + Negation Operator (12 examples ONLY)");
    let l1_corpus: Vec<Vec<&str>> = vec![
        vec!["猫", "属于", "哺乳动物"],
        vec!["狗", "属于", "哺乳动物"],
        vec!["麻雀", "属于", "鸟类"],
        vec!["苹果", "属于", "水果"],
        vec!["下雨", "导致", "路滑"],
        vec!["熬夜", "导致", "疲劳"],
        vec!["高温", "导致", "蒸发"],
        vec!["拥堵", "导致", "迟到"],
        vec!["猫", "并非", "属于", "鱼类"],
        vec!["狗", "并非", "属于", "植物"],
        vec!["下雨", "并非", "导致", "干燥"],
        vec!["高温", "并非", "导致", "结冰"],
    ];
    for s in &l1_corpus {
        brain.observe_sentence_stats(s);
    }

    // Print emergent relationality audit (prove zero hardcoding!)
    let mut emerged: Vec<(&str, f64, usize)> = brain
        .words
        .iter()
        .filter(|w| w.is_emergent_relation_word())
        .map(|w| (w.text.as_str(), w.relationality(), w.left_neighbors.len() + w.right_neighbors.len()))
        .collect();
    emerged.sort_by(|a, b| b.2.cmp(&a.2));
    println!(
        "  Emergent Relation/Modulator Words (auto-discovered from neighbor diversity, ZERO hardcoding): {:?}",
        emerged
    );

    // Interactive guided teaching for relation alignment & negation 3x3 operator (~10 examples)
    let f_cat = brain.parse_emergent(&["猫", "属于", "哺乳动物"]);
    let f_rain = brain.parse_emergent(&["下雨", "导致", "路滑"]);
    let f_cat_neg = brain.parse_emergent(&["猫", "并非", "属于", "鱼类"]);
    let f_rain_neg = brain.parse_emergent(&["下雨", "并非", "导致", "干燥"]);
    let f_cat_rev = brain.parse_emergent(&["哺乳动物", "属于", "猫"]);
    let f_cat_contra = brain.parse_emergent(&["猫", "并非", "属于", "哺乳动物"]);
    let f_cat_dneg = brain.parse_emergent(&["猫", "并非", "并非", "属于", "哺乳动物"]);

    // Freeze first relation word ("属于") as the canonical 3D anchor axis, align "导致" and learn M_并非!
    let base_rel_id = f_cat.rel_span[0] as usize;
    brain.words[base_rel_id].frozen_rel = true;
    for _ in 0..80 {
        brain.train_relation_word_alignment(&f_cat, &f_rain, true, 0.15);
        brain.train_relation_word_alignment(&f_cat, &f_cat_neg, false, 0.15);
        brain.train_relation_word_alignment(&f_rain, &f_rain_neg, false, 0.15);
    }
    let v_belong = brain.encode_rel_span(&f_cat.rel_span);
    let v_cause = brain.encode_rel_span(&f_rain.rel_span);
    let v_neg = brain.encode_rel_span(&f_cat_neg.rel_span);
    let v_dneg = brain.encode_rel_span(&f_cat_dneg.rel_span);
    println!(
        "  Learned 3D Relation Geometry: cos(属于,导致)={:+.4} | cos(属于,并非·属于)={:+.4} | cos(属于,并非·并非·属于)={:+.4}",
        dot3(v_belong, v_cause),
        dot3(v_belong, v_neg),
        dot3(v_belong, v_dneg),
    );
    // Freeze learned Chinese relation/modulator words
    brain.words[f_rain.rel_span[0] as usize].frozen_rel = true;
    brain.words[f_cat_neg.rel_span[0] as usize].frozen_rel = true;

    // Build Level 1 small training set (8 direct comparison instances -> 0=FALSE, 1=TRUE)
    let l1_train = vec![
        (brain.build_direct_9d(&f_cat, &f_cat), 1),
        (brain.build_direct_9d(&f_rain, &f_rain), 1),
        (brain.build_direct_9d(&f_cat, &f_cat_dneg), 1),
        (brain.build_direct_9d(&f_cat_neg, &f_cat_neg), 1),
        (brain.build_direct_9d(&f_cat, &f_cat_rev), 0),    // converse fallacy -> FALSE
        (brain.build_direct_9d(&f_cat, &f_cat_contra), 0), // contradiction -> FALSE
        (brain.build_direct_9d(&f_rain, &f_rain_neg), 0),  // contradiction -> FALSE
        (brain.build_direct_9d(&f_cat_neg, &f_cat), 0),    // opposite polarity -> FALSE
    ];
    let l1_probes: Vec<MasteryProbe> = l1_train
        .iter()
        .map(|&(x9, tgt)| MasteryProbe {
            level_tag: "L1".to_string(),
            x9,
            target_class: tgt,
        })
        .collect();
    brain.learn_level_with_mitosis("L1-Direct-Neg", &l1_train, l1_probes.clone(), 400);

    // ========================================================================
    // LEVEL 1B (CONTROL): Compatible New Relation Word "引发" (4 examples ONLY)
    // Proves Top 64x64 does NOT unnecessarily split when forgetting is low!
    // ========================================================================
    println!("\n[Stage 1B — Control] Teaching Compatible New Relation Word \"引发\" (4 examples ONLY)");
    let l1b_corpus: Vec<Vec<&str>> = vec![
        vec!["风沙", "引发", "干咳"],
        vec!["降雪", "引发", "封路"],
        vec!["漏电", "引发", "故障"],
        vec!["缺水", "引发", "枯萎"],
    ];
    for s in &l1b_corpus {
        brain.observe_sentence_stats(s);
    }
    let f_trig = brain.parse_emergent(&["风沙", "引发", "干咳"]);
    let f_trig_rev = brain.parse_emergent(&["干咳", "引发", "风沙"]);
    let f_trig_neg = brain.parse_emergent(&["风沙", "并非", "引发", "干咳"]);
    for _ in 0..80 {
        brain.train_relation_word_alignment(&f_cat, &f_trig, true, 0.15);
    }
    brain.words[f_trig.rel_span[0] as usize].frozen_rel = true;
    let l1b_train = vec![
        (brain.build_direct_9d(&f_trig, &f_trig), 1),
        (brain.build_direct_9d(&f_trig, &f_trig_rev), 0),
        (brain.build_direct_9d(&f_trig, &f_trig_neg), 0),
    ];
    let l1b_probes: Vec<MasteryProbe> = l1b_train
        .iter()
        .map(|&(x9, tgt)| MasteryProbe {
            level_tag: "L1B".to_string(),
            x9,
            target_class: tgt,
        })
        .collect();
    let (did_split_1b, f1b, _) = brain.learn_level_with_mitosis("L1B-Compat-Rel", &l1b_train, l1b_probes, 120);
    println!(
        "  Control Check (Should NOT split): split={} | forgetting={:.2}% | frozen_layers={}",
        did_split_1b,
        f1b * 100.0,
        brain.frozen_layers.len()
    );

    println!("\n  [Blind Audit after Stage 1+1B — 100 Unseen Items (50 Real + 50 Synthetic Words)]");
    run_blind_suite(&mut brain, "Level 1 Blind Test (100 items)", &l1_blind, 1, 2);

    // ========================================================================
    // LEVEL 2: Multi-Hop Positive Chaining (ONLY 8 teaching patterns!)
    // Tests whether Top 64x64 detects high forgetting on L1 -> Auto-Rollback & Freeze L1 -> Grow L2!
    // ========================================================================
    println!("\n[Stage 2] Teaching Level 2: Multi-Hop Composition (8 patterns ONLY -> Testing 64x64 Mitosis!)");
    let id_a = brain.intern("甲_示例");
    let id_b = brain.intern("乙_示例");
    let id_c = brain.intern("丙_示例");
    let v_pos = v_belong;

    let l2_train = vec![
        // Valid Barbara: A->B + B->C => COMPOSE_POS (1)
        (brain.build_compose_9d(id_a, v_pos, id_b, id_b, v_pos, id_c), 1),
        // Valid reverse-ordered pair: B->C + A->B => COMPOSE_POS (1)
        (brain.build_compose_9d(id_b, v_pos, id_c, id_a, v_pos, id_b), 1),
        // Invalid Undistributed Middle: A->B + C->B => BLOCK (0)
        (brain.build_compose_9d(id_a, v_pos, id_b, id_c, v_pos, id_b), 0),
        // Invalid Shared Head: B->A + B->C => BLOCK (0)
        (brain.build_compose_9d(id_b, v_pos, id_a, id_b, v_pos, id_c), 0),
        // Same with "导致" relation vector
        (brain.build_compose_9d(id_a, v_cause, id_b, id_b, v_cause, id_c), 1),
        (brain.build_compose_9d(id_b, v_cause, id_c, id_a, v_cause, id_b), 1),
        (brain.build_compose_9d(id_a, v_cause, id_b, id_c, v_cause, id_b), 0),
        (brain.build_compose_9d(id_b, v_cause, id_a, id_b, v_cause, id_c), 0),
    ];
    let l2_probes: Vec<MasteryProbe> = l2_train
        .iter()
        .map(|&(x9, tgt)| MasteryProbe {
            level_tag: "L2".to_string(),
            x9,
            target_class: tgt,
        })
        .collect();
    let (did_split_2, f2, _) = brain.learn_level_with_mitosis("L2-MultiHop", &l2_train, l2_probes.clone(), 500);
    println!(
        "  Stage 2 Mitosis Audit: split={} | raw_64x64_forgetting={:.2}% | frozen_layers={} | L1_probe_after={:.2}%",
        did_split_2,
        f2 * 100.0,
        brain.frozen_layers.len(),
        brain.eval_probes_onion(&l1_probes) * 100.0,
    );

    println!("\n  [Blind Audit after Stage 2 — 100 Unseen 2-Hop & 3-Hop Synthetic Items + L1 Retention]");
    run_blind_suite(&mut brain, "Level 2 Blind Test (100 items)", &l2_blind, 3, 2);
    run_blind_suite(&mut brain, "Level 1 Retention Audit (100 items)", &l1_blind, 1, 0);

    // ========================================================================
    // LEVEL 3: Contrapositive & Cross-Polarity Chains (ONLY 8 teaching patterns!)
    // Tests whether Top 64x64 detects high forgetting on L2 -> Auto-Rollback & Freeze L2 -> Grow L3!
    // ========================================================================
    println!("\n[Stage 3] Teaching Level 3: Contrapositive & Polarity Blocking (8 patterns ONLY -> Testing 64x64 Mitosis!)");
    let l3_train = vec![
        // Valid Camestres Contrapositive: A->B + C->~B => COMPOSE_NEG (2)
        (brain.build_compose_9d(id_a, v_pos, id_b, id_c, v_neg, id_b), 2),
        (brain.build_compose_9d(id_c, v_neg, id_b, id_a, v_pos, id_b), 2),
        // Valid Celarent: A->B + B->~C => COMPOSE_NEG (2)
        (brain.build_compose_9d(id_a, v_pos, id_b, id_b, v_neg, id_c), 2),
        (brain.build_compose_9d(id_b, v_neg, id_c, id_a, v_pos, id_b), 2),
        // Invalid Broken Negative Chain: A->~B + B->C => BLOCK (0)
        (brain.build_compose_9d(id_a, v_neg, id_b, id_b, v_pos, id_c), 0),
        (brain.build_compose_9d(id_b, v_pos, id_c, id_a, v_neg, id_b), 0),
        // Invalid Double Negative Chain: A->~B + B->~C => BLOCK (0)
        (brain.build_compose_9d(id_a, v_neg, id_b, id_b, v_neg, id_c), 0),
        // Invalid Shared Head with Negation: B->A + B->~C => BLOCK (0)
        (brain.build_compose_9d(id_b, v_pos, id_a, id_b, v_neg, id_c), 0),
    ];
    let l3_probes: Vec<MasteryProbe> = l3_train
        .iter()
        .map(|&(x9, tgt)| MasteryProbe {
            level_tag: "L3".to_string(),
            x9,
            target_class: tgt,
        })
        .collect();
    let (did_split_3, f3, _) = brain.learn_level_with_mitosis("L3-Contra-Neg", &l3_train, l3_probes.clone(), 600);
    println!(
        "  Stage 3 Mitosis Audit: split={} | raw_64x64_forgetting={:.2}% | frozen_layers={} | L1_probe={:.1}% | L2_probe={:.1}%",
        did_split_3,
        f3 * 100.0,
        brain.frozen_layers.len(),
        brain.eval_probes_onion(&l1_probes) * 100.0,
        brain.eval_probes_onion(&l2_probes) * 100.0,
    );

    println!("\n  [Blind Audit after Stage 3 — 100 Unseen Contrapositive/Broken-Neg Items]");
    run_blind_suite(&mut brain, "Level 3 Blind Test (100 items)", &l3_blind, 3, 2);

    // ========================================================================
    // LEVEL 4: Alien Relation & Negation Symbols ("§", "¤") — ONLY 8 single-hop examples!
    // ZERO Chinese keywords, ZERO multi-hop/contrapositive teaching in Alien language!
    // Tests TRUE zero-shot transfer through the Onion's frozen 3x9 relation hierarchy!
    // ========================================================================
    println!("\n[Stage 4] Teaching Alien Relation Symbols \"§\" & \"¤\" (ONLY 8 single-hop examples, ZERO multi-hop teaching!)");
    let alien_corpus: Vec<Vec<&str>> = vec![
        vec!["零甲", "§", "零乙"],
        vec!["零丙", "§", "零丁"],
        vec!["零戊", "§", "零己"],
        vec!["零庚", "§", "零辛"],
        vec!["零甲", "¤", "§", "零丙"],
        vec!["零丙", "¤", "§", "零戊"],
        vec!["零戊", "¤", "§", "零庚"],
        vec!["零庚", "¤", "§", "零甲"],
    ];
    for s in &alien_corpus {
        brain.observe_sentence_stats(s);
    }
    let fa_pos = brain.parse_emergent(&["零甲", "§", "零乙"]);
    let fa_neg = brain.parse_emergent(&["零甲", "¤", "§", "零丙"]);
    let fa_dneg = brain.parse_emergent(&["零甲", "¤", "¤", "§", "零乙"]);
    for _ in 0..80 {
        brain.train_relation_word_alignment(&f_cat, &fa_pos, true, 0.15);
        brain.train_relation_word_alignment(&fa_pos, &fa_neg, false, 0.15);
    }
    let va_pos = brain.encode_rel_span(&fa_pos.rel_span);
    let va_neg = brain.encode_rel_span(&fa_neg.rel_span);
    let va_dneg = brain.encode_rel_span(&fa_dneg.rel_span);
    println!(
        "  Alien Symbol Auto-Emergence & Geometry: is_rel(§)={} is_rel(¤)={} | cos(属于,§)={:+.4} | cos(§,¤·§)={:+.4} | cos(§,¤·¤·§)={:+.4}",
        brain.words[fa_pos.rel_span[0] as usize].is_emergent_relation_word(),
        brain.words[fa_neg.rel_span[0] as usize].is_emergent_relation_word(),
        dot3(v_belong, va_pos),
        dot3(va_pos, va_neg),
        dot3(va_pos, va_dneg),
    );

    // ========================================================================
    // FINAL FULL 400-ITEM STRICT BLIND EVALUATION + FROZEN DRIFT AUDIT
    // ========================================================================
    println!("\n====================================================================================");
    println!(" FINAL 400-ITEM STRICT BLIND EVALUATION & PHYSICAL ZERO-FORGETTING AUDIT");
    println!("====================================================================================");
    let (ok1, n1) = run_blind_suite(&mut brain, "L1 Unseen Real+Synthetic (100)", &l1_blind, 1, 0);
    let (ok2, n2) = run_blind_suite(&mut brain, "L2 Unseen 2-Hop & 3-Hop (100)", &l2_blind, 3, 0);
    let (ok3, n3) = run_blind_suite(&mut brain, "L3 Unseen Contrapositive (100)", &l3_blind, 3, 0);
    let (ok4, n4) = run_blind_suite(&mut brain, "L4 Alien Symbols Zero-Shot (100)", &l4_blind, 3, 2);

    let tot_ok = ok1 + ok2 + ok3 + ok4;
    let tot_n = n1 + n2 + n3 + n4;
    let max_drift = brain
        .frozen_layers
        .iter()
        .map(|fl| fl.max_weight_drift())
        .fold(0.0_f64, f64::max);

    println!("\n------------------------------------------------------------------------------------");
    println!(
        " OVERALL 400-ITEM BLIND ACCURACY : {}/{} = {:.2}% (Teaching examples: 40 total -> 10x leverage!)",
        tot_ok,
        tot_n,
        100.0 * (tot_ok as f64) / (tot_n as f64),
    );
    println!(
        " DYNAMIC ONION ARCHITECTURE      : {} Frozen 3x9 Layers + 1 Live Top-64x64 Layer (Total Depth = {})",
        brain.frozen_layers.len(),
        brain.frozen_layers.len() + 1,
    );
    for fl in &brain.frozen_layers {
        println!(
            "   - Layer {} [FROZEN 3x9, 5x(3x3)] {:<16} | router_keys={} | max_bit_drift = {:.10}",
            fl.layer_id,
            fl.name,
            fl.router_keys.len(),
            fl.max_weight_drift(),
        );
    }
    println!(
        "   - Layer {} [LIVE 3x9 + Top 64x64] {:<16} | open_vocab = {} words",
        brain.active_3x9.layer,
        brain.active_3x9.name,
        brain.words.len(),
    );
    println!(" MAX FROZEN WEIGHT DRIFT         : {:.10}", max_drift);
    println!(" TOTAL WALL TIME                 : {:.3}s (Pure CPU Rust)", t0.elapsed().as_secs_f64());
    println!("====================================================================================");

    Ok(())
}
