//! Isolated Controlled Probe for HermitCrab V2:
//! `O(n)` Whole-Sentence `64×64` Bilateral Clamped Relay (`4,096D`) + Sparse `ReLU²` Gating
//! + Unit-Sphere `S^{4095}` Scale Alignment + Multi-Query `Q = [q_1..q_k]` Bidirectional Spotlight.
//!
//! Strictly obeys `AGENTS.md` iron laws:
//! - Isolated research test (`tests/exp_clamped_4096d_relay_probe.rs`); NEVER touches `src/` or checkpoints.
//! - ZERO hardcoded synonym/negation/keyword lists, ZERO Softmax, ZERO `/n` mean dilution,
//!   ZERO cross-space residual addition (`x + f(x)`).
//! - Exact analytical gradients verified against central finite differences (`max_err < 1e-8`).
//! - Fixed deterministic seed (`20261221`), identical optimizer & step counts across all arms.
//!
//! Run with:
//! `cargo test --release --test exp_clamped_4096d_relay_probe -- --nocapture`

use hermitcrab_rs::v2::converter::WholeSentenceConverter;
use hermitcrab_rs::v2::math64::{
    cos64, dot64, normalize64, smooth_unit64, smooth_unit64_bwd, Rng64, Vec64, D, S,
};
use std::time::Instant;

const DD: usize = D * D; // 4096
const EPS_F: f64 = 1e-4;
const PREFIX_DECAY: f64 = 0.72;

// ============================================================================
// 1. Flat Heap-Backed 64×64 Matrix & 4096D Unit-Sphere / Sparse-Gate Primitives
// ============================================================================

fn orth_mat64(rng: &mut Rng64) -> Vec<f64> {
    let protos = rng.orthogonal_prototypes(D);
    let mut m = vec![0.0; DD];
    for r in 0..D {
        for c in 0..D {
            m[r * D + c] = protos[r][c];
        }
    }
    m
}

fn rand_mat(rng: &mut Rng64, rows: usize, cols: usize, scale: f64) -> Vec<f64> {
    let s = scale / (cols as f64).sqrt();
    let mut m = vec![0.0; rows * cols];
    for x in &mut m {
        *x = rng.gauss() * s;
    }
    m
}

#[inline]
fn matvec64(m: &[f64], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for r in 0..D {
        let row = &m[r * D..(r + 1) * D];
        let mut s = 0.0;
        for c in 0..D {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
    out
}

#[inline]
fn matvec64_t(m: &[f64], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for r in 0..D {
        let xr = x[r];
        if xr == 0.0 {
            continue;
        }
        let row = &m[r * D..(r + 1) * D];
        for c in 0..D {
            out[c] += row[c] * xr;
        }
    }
    out
}

/// Sparse-aware `T = L * Z` (`64×64 * 64×64`): skips exact `0.0` entries in `Z`.
/// Returns `(T, nonzeros_in_Z, actual_macs)`.
fn sparse_mul_lz(l: &[f64], z: &[f64]) -> (Vec<f64>, usize, usize) {
    let mut t = vec![0.0; DD];
    let mut nnz = 0usize;
    // T[r, c] = sum_k L[r, k] * Z[k, c]
    for k in 0..D {
        let zrow = &z[k * D..(k + 1) * D];
        // Collect nonzero columns of row k of Z
        let mut nz_cols: [(usize, f64); D] = [(0, 0.0); D];
        let mut cnt = 0usize;
        for c in 0..D {
            let v = zrow[c];
            if v != 0.0 {
                nz_cols[cnt] = (c, v);
                cnt += 1;
            }
        }
        if cnt == 0 {
            continue;
        }
        nnz += cnt;
        for r in 0..D {
            let lrk = l[r * D + k];
            let trow = &mut t[r * D..(r + 1) * D];
            for idx in 0..cnt {
                let (c, zkc) = nz_cols[idx];
                trow[c] += lrk * zkc;
            }
        }
    }
    (t, nnz, nnz * D)
}

/// `U = T * R^T` (`64×64 * 64×64`), skipping exact `0.0` entries in `T`.
/// Returns `(U, nonzeros_in_T, actual_macs)`.
fn sparse_mul_trt(t: &[f64], r_mat: &[f64]) -> (Vec<f64>, usize, usize) {
    let mut u = vec![0.0; DD];
    let mut nnz_t = 0usize;
    for i in 0..D {
        let trow = &t[i * D..(i + 1) * D];
        let mut nz_k: [(usize, f64); D] = [(0, 0.0); D];
        let mut cnt = 0usize;
        for k in 0..D {
            let v = trow[k];
            if v != 0.0 {
                nz_k[cnt] = (k, v);
                cnt += 1;
            }
        }
        if cnt == 0 {
            continue;
        }
        nnz_t += cnt;
        let urow = &mut u[i * D..(i + 1) * D];
        for j in 0..D {
            let rrow = &r_mat[j * D..(j + 1) * D];
            let mut s = 0.0;
            for idx in 0..cnt {
                let (k, tik) = nz_k[idx];
                s += tik * rrow[k];
            }
            urow[j] = s;
        }
    }
    (u, nnz_t, nnz_t * D)
}

/// Dense `C = A * B` (`64×64`).
fn matmul64(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; DD];
    for i in 0..D {
        let arow = &a[i * D..(i + 1) * D];
        let crow = &mut c[i * D..(i + 1) * D];
        for k in 0..D {
            let aik = arow[k];
            if aik == 0.0 {
                continue;
            }
            let brow = &b[k * D..(k + 1) * D];
            for j in 0..D {
                crow[j] += aik * brow[j];
            }
        }
    }
    c
}

/// Dense `C = A * B^T` (`64×64`).
fn matmul64_bt(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; DD];
    for i in 0..D {
        let arow = &a[i * D..(i + 1) * D];
        let crow = &mut c[i * D..(i + 1) * D];
        for j in 0..D {
            let brow = &b[j * D..(j + 1) * D];
            let mut s = 0.0;
            for k in 0..D {
                s += arow[k] * brow[k];
            }
            crow[j] = s;
        }
    }
    c
}

/// Dense `C = A^T * B` (`64×64`).
fn matmul64_at(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; DD];
    for k in 0..D {
        let arow = &a[k * D..(k + 1) * D];
        let brow = &b[k * D..(k + 1) * D];
        for i in 0..D {
            let aki = arow[i];
            if aki == 0.0 {
                continue;
            }
            let crow = &mut c[i * D..(i + 1) * D];
            for j in 0..D {
                crow[j] += aki * brow[j];
            }
        }
    }
    c
}

/// Frobenius smooth unit-sphere projection on `S^{4095}`: `z / sqrt(EPS_F² + ||z||_F²)`.
fn smooth_unit4096(z: &[f64]) -> (Vec<f64>, f64) {
    let mut n2 = 0.0;
    for &v in z {
        n2 += v * v;
    }
    let denom = (EPS_F * EPS_F + n2).sqrt();
    let inv = 1.0 / denom;
    let out = z.iter().map(|&v| v * inv).collect();
    (out, denom)
}

fn smooth_unit4096_bwd(z: &[f64], denom: f64, g_out: &[f64]) -> Vec<f64> {
    let mut dot = 0.0;
    for i in 0..DD {
        dot += g_out[i] * z[i];
    }
    let inv = 1.0 / denom;
    let inv3 = inv * inv * inv;
    let mut g_in = vec![0.0; DD];
    for i in 0..DD {
        g_in[i] = g_out[i] * inv - z[i] * (dot * inv3);
    }
    g_in
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateMode {
    OneSidedReLU2,
    TwoSidedSignedReLU2,
}

#[inline]
fn gate_fwd(x: f64, tau: f64, mode: GateMode) -> f64 {
    match mode {
        GateMode::OneSidedReLU2 => {
            let d = x - tau;
            if d > 0.0 {
                d * d
            } else {
                0.0
            }
        }
        GateMode::TwoSidedSignedReLU2 => {
            let ax = x.abs();
            let d = ax - tau;
            if d > 0.0 {
                if x >= 0.0 {
                    d * d
                } else {
                    -(d * d)
                }
            } else {
                0.0
            }
        }
    }
}

#[inline]
fn gate_bwd(x: f64, tau: f64, mode: GateMode, g_out: f64) -> (f64, f64) {
    match mode {
        GateMode::OneSidedReLU2 => {
            let d = x - tau;
            if d > 0.0 {
                let s = 2.0 * d * g_out;
                (s, -s)
            } else {
                (0.0, 0.0)
            }
        }
        GateMode::TwoSidedSignedReLU2 => {
            let ax = x.abs();
            let d = ax - tau;
            if d > 0.0 {
                let dx = 2.0 * d * g_out;
                let sgn = if x >= 0.0 { 1.0 } else { -1.0 };
                let dtau = -2.0 * sgn * d * g_out;
                (dx, dtau)
            } else {
                (0.0, 0.0)
            }
        }
    }
}

/// Simple Adam state for a flat parameter slice.
struct AdamState {
    m: Vec<f64>,
    v: Vec<f64>,
    t: usize,
}

impl AdamState {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f64], grads: &[f64], lr: f64) {
        self.t += 1;
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grads[i].clamp(-5.0, 5.0);
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

// ============================================================================
// 2. Clamped 4096D Relay Engine (Arms 3a / 3b / 3c) + 8×8 Crystallization
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct ClampedConfig {
    unit_sphere: bool,
    gate_mode: GateMode,
    init_tau1: f64,
    init_tau2: f64,
    tau_min: f64,
    tau_max: f64,
}

struct ClampedRelay4096 {
    cfg: ClampedConfig,
    bos: Vec64,
    l1: Vec<f64>, // 64×64
    r1: Vec<f64>, // 64×64
    l2: Vec<f64>, // 64×64
    r2: Vec<f64>, // 64×64
    tau1: f64,
    tau2: f64,
    // Optional 8×8 crystallization projections: M_{8×8} = P8 * Z2 * Q8^T
    p8: Vec<f64>, // 8×64
    q8: Vec<f64>, // 8×64
    opt_l1: AdamState,
    opt_r1: AdamState,
    opt_l2: AdamState,
    opt_r2: AdamState,
    opt_tau: AdamState,
}

struct ClampedForwardCache {
    ps: Vec<Vec64>,
    as_: Vec<Vec64>,
    bs: Vec<Vec64>,
    z0: Vec<f64>,
    z0_norm: Vec<f64>,
    z0_denom: f64,
    z1: Vec<f64>,
    t_mat: Vec<f64>,
    u_raw: Vec<f64>,
    u_norm: Vec<f64>,
    u_denom: f64,
    z2: Vec<f64>,
    nnz_z1: usize,
    nnz_z2: usize,
    step3_macs: usize,
}

struct ClampedGrad {
    l1: Vec<f64>,
    r1: Vec<f64>,
    l2: Vec<f64>,
    r2: Vec<f64>,
    tau1: f64,
    tau2: f64,
    p8: Vec<f64>,
    q8: Vec<f64>,
}

impl ClampedGrad {
    fn zeros() -> Self {
        Self {
            l1: vec![0.0; DD],
            r1: vec![0.0; DD],
            l2: vec![0.0; DD],
            r2: vec![0.0; DD],
            tau1: 0.0,
            tau2: 0.0,
            p8: vec![0.0; S * D],
            q8: vec![0.0; S * D],
        }
    }
}

impl ClampedRelay4096 {
    fn new(seed: u64, cfg: ClampedConfig) -> Self {
        let mut rng = Rng64::new(seed);
        let bos = rng.unit_vec64();
        let l1 = orth_mat64(&mut rng);
        let r1 = orth_mat64(&mut rng);
        let l2 = orth_mat64(&mut rng);
        let r2 = orth_mat64(&mut rng);
        let p8 = rand_mat(&mut rng, S, D, 1.0);
        let q8 = rand_mat(&mut rng, S, D, 1.0);
        Self {
            cfg,
            bos,
            l1,
            r1,
            l2,
            r2,
            tau1: cfg.init_tau1,
            tau2: cfg.init_tau2,
            p8,
            q8,
            opt_l1: AdamState::new(DD),
            opt_r1: AdamState::new(DD),
            opt_l2: AdamState::new(DD),
            opt_r2: AdamState::new(DD),
            opt_tau: AdamState::new(2),
        }
    }

    fn param_count(&self) -> usize {
        4 * DD + 2 // L1, R1, L2, R2, tau1, tau2 = 16,386
    }

    /// Build `Z0 -> Z1 -> Z2` for a whole sentence `ys` in `O(n)` + sparse Step 3 clamp.
    fn forward_table(&self, ys: &[Vec64]) -> ClampedForwardCache {
        let n = ys.len();
        let mut ps = Vec::with_capacity(n);
        let mut as_ = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        let mut z0 = vec![0.0; DD];

        let mut p = self.bos;
        for t in 0..n {
            ps.push(p);
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, &ys[t]);
            for i in 0..D {
                let ai = a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += ai * b[j];
                }
            }
            as_.push(a);
            bs.push(b);
            let mut next_p = [0.0; D];
            for k in 0..D {
                next_p[k] = PREFIX_DECAY * p[k] + ys[t][k];
            }
            p = next_p;
        }

        let (z0_norm, z0_denom) = if self.cfg.unit_sphere {
            smooth_unit4096(&z0)
        } else {
            (z0.clone(), 1.0)
        };

        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = gate_fwd(z0_norm[i], self.tau1, self.cfg.gate_mode);
        }

        let (t_mat, nnz_z1, macs_lz) = sparse_mul_lz(&self.l2, &z1);
        let (u_raw, _nnz_t, macs_trt) = sparse_mul_trt(&t_mat, &self.r2);

        let (u_norm, u_denom) = if self.cfg.unit_sphere {
            smooth_unit4096(&u_raw)
        } else {
            (u_raw.clone(), 1.0)
        };

        let mut z2 = vec![0.0; DD];
        let mut nnz_z2 = 0usize;
        for i in 0..DD {
            let v = gate_fwd(u_norm[i], self.tau2, self.cfg.gate_mode);
            if v != 0.0 {
                nnz_z2 += 1;
            }
            z2[i] = v;
        }

        ClampedForwardCache {
            ps,
            as_,
            bs,
            z0,
            z0_norm,
            z0_denom,
            z1,
            t_mat,
            u_raw,
            u_norm,
            u_denom,
            z2,
            nnz_z1,
            nnz_z2,
            step3_macs: macs_lz + macs_trt,
        }
    }

    /// Read out `u_out = smooth_unit64(Z2 * q)` (backward/general) or `smooth_unit64(Z2^T * q)` (forward: earlier -> later).
    fn readout(&self, cache: &ClampedForwardCache, q: &Vec64, forward_dir: bool) -> (Vec64, Vec64, f64) {
        let raw = if forward_dir {
            matvec64_t(&cache.z2, q)
        } else {
            matvec64(&cache.z2, q)
        };
        let (u, denom) = smooth_unit64(&raw);
        (u, raw, denom)
    }

    /// Crystallize ephemeral 4096D `Z2` into permanent `8×8` operator `M8 = P8 * Z2 * Q8^T` (64 floats).
    fn crystallize_8x8(&self, z2: &[f64]) -> Vec<f64> {
        // tmp[a, j] = sum_i P8[a, i] * Z2[i, j]  (8×64)
        let mut tmp = vec![0.0; S * D];
        for a in 0..S {
            for i in 0..D {
                let pai = self.p8[a * D + i];
                let zrow = &z2[i * D..(i + 1) * D];
                let trow = &mut tmp[a * D..(a + 1) * D];
                for j in 0..D {
                    trow[j] += pai * zrow[j];
                }
            }
        }
        // m8[a, b] = sum_j tmp[a, j] * Q8[b, j]  (8×8)
        let mut m8 = vec![0.0; S * S];
        for a in 0..S {
            for b in 0..S {
                let mut s = 0.0;
                for j in 0..D {
                    s += tmp[a * D + j] * self.q8[b * D + j];
                }
                m8[a * S + b] = s;
            }
        }
        m8
    }

    /// Backpropagate `g_z2` through `Z2 <- U <- T <- Z1 <- Z0 <- (L1, R1, tau1, tau2)`.
    fn backward_from_z2(
        &self,
        ys: &[Vec64],
        cache: &ClampedForwardCache,
        g_z2: &[f64],
        grad: &mut ClampedGrad,
    ) {
        // Step 3 gate backward
        let mut g_u_norm = vec![0.0; DD];
        for i in 0..DD {
            let (dx, dtau) = gate_bwd(cache.u_norm[i], self.tau2, self.cfg.gate_mode, g_z2[i]);
            g_u_norm[i] = dx;
            grad.tau2 += dtau;
        }
        let g_u_raw = if self.cfg.unit_sphere {
            smooth_unit4096_bwd(&cache.u_raw, cache.u_denom, &g_u_norm)
        } else {
            g_u_norm
        };

        // U = L2 * Z1 * R2^T
        // A = g_u_raw * R2  (64×64)
        let a_mat = matmul64(&g_u_raw, &self.r2);
        // g_L2 += A * Z1^T
        let g_l2 = matmul64_bt(&a_mat, &cache.z1);
        // g_R2 += g_u_raw^T * T   (since T = L2 * Z1)
        let g_r2 = matmul64_at(&g_u_raw, &cache.t_mat);
        // g_Z1 = L2^T * A
        let g_z1 = matmul64_at(&self.l2, &a_mat);
        for i in 0..DD {
            grad.l2[i] += g_l2[i];
            grad.r2[i] += g_r2[i];
        }

        // Step 2 gate backward
        let mut g_z0_norm = vec![0.0; DD];
        for i in 0..DD {
            let (dx, dtau) = gate_bwd(cache.z0_norm[i], self.tau1, self.cfg.gate_mode, g_z1[i]);
            g_z0_norm[i] = dx;
            grad.tau1 += dtau;
        }
        let g_z0 = if self.cfg.unit_sphere {
            smooth_unit4096_bwd(&cache.z0, cache.z0_denom, &g_z0_norm)
        } else {
            g_z0_norm
        };

        // Step 1 backward: Z0 = sum_t a_t b_t^T
        for t in 0..ys.len() {
            let g_a = matvec64(&g_z0, &cache.bs[t]);
            let g_b = matvec64_t(&g_z0, &cache.as_[t]);
            let p_t = &cache.ps[t];
            let y_t = &ys[t];
            for i in 0..D {
                let gai = g_a[i];
                let gbi = g_b[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                let r1_row = &mut grad.r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += gai * p_t[j];
                    r1_row[j] += gbi * y_t[j];
                }
            }
        }
    }

    /// Backpropagate crystallization loss `g_m8` (`8×8`) into `p8, q8` and return `g_z2`.
    fn backward_crystallize(&self, z2: &[f64], g_m8: &[f64], grad: &mut ClampedGrad) -> Vec<f64> {
        // tmp[a, j] = sum_i P8[a, i] * Z2[i, j]
        let mut tmp = vec![0.0; S * D];
        for a in 0..S {
            for i in 0..D {
                let pai = self.p8[a * D + i];
                for j in 0..D {
                    tmp[a * D + j] += pai * z2[i * D + j];
                }
            }
        }
        // g_Q8[b, j] += sum_a g_m8[a, b] * tmp[a, j]
        // g_tmp[a, j] = sum_b g_m8[a, b] * Q8[b, j]
        let mut g_tmp = vec![0.0; S * D];
        for a in 0..S {
            for b in 0..S {
                let gm = g_m8[a * S + b];
                for j in 0..D {
                    grad.q8[b * D + j] += gm * tmp[a * D + j];
                    g_tmp[a * D + j] += gm * self.q8[b * D + j];
                }
            }
        }
        // g_P8[a, i] += sum_j g_tmp[a, j] * Z2[i, j]
        // g_Z2[i, j] = sum_a P8[a, i] * g_tmp[a, j]
        let mut g_z2 = vec![0.0; DD];
        for a in 0..S {
            for i in 0..D {
                let pai = self.p8[a * D + i];
                let mut s = 0.0;
                for j in 0..D {
                    let gt = g_tmp[a * D + j];
                    s += gt * z2[i * D + j];
                    g_z2[i * D + j] += pai * gt;
                }
                grad.p8[a * D + i] += s;
            }
        }
        g_z2
    }

    /// Train on one `(ys, q, target, negatives)` sample with cosine margin loss (ZERO Softmax!).
    fn train_step(
        &mut self,
        ys: &[Vec64],
        q: &Vec64,
        target: &Vec64,
        negs: &[Vec64],
        lr: f64,
        forward_dir: bool,
    ) -> f64 {
        let cache = self.forward_table(ys);
        let (u_out, raw, denom) = self.readout(&cache, q, forward_dir);

        // Loss = (1 - dot(u_out, target)) + sum_neg ReLU(dot(u_out, neg) - 0.10)^2
        let pos_cos = dot64(&u_out, target);
        let mut loss = 1.0 - pos_cos;
        let mut g_u = [0.0; D];
        for i in 0..D {
            g_u[i] = -target[i];
        }
        let neg_margin = 0.10;
        for neg in negs {
            let nc = dot64(&u_out, neg);
            let viol = nc - neg_margin;
            if viol > 0.0 {
                loss += viol * viol;
                let s = 2.0 * viol;
                for i in 0..D {
                    g_u[i] += s * neg[i];
                }
            }
        }

        let g_raw = smooth_unit64_bwd(&raw, denom, &g_u);
        let mut g_z2 = vec![0.0; DD];
        if forward_dir {
            // raw = Z2^T * q => g_z2[i, j] = q[i] * g_raw[j]
            for i in 0..D {
                let qi = q[i];
                let row = &mut g_z2[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = qi * g_raw[j];
                }
            }
        } else {
            // raw = Z2 * q => g_z2[i, j] = g_raw[i] * q[j]
            for i in 0..D {
                let gri = g_raw[i];
                let row = &mut g_z2[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = gri * q[j];
                }
            }
        }
        let mut grad = ClampedGrad::zeros();
        self.backward_from_z2(ys, &cache, &g_z2, &mut grad);

        self.opt_l1.step(&mut self.l1, &grad.l1, lr);
        self.opt_r1.step(&mut self.r1, &grad.r1, lr);
        self.opt_l2.step(&mut self.l2, &grad.l2, lr);
        self.opt_r2.step(&mut self.r2, &grad.r2, lr);
        let mut taus = [self.tau1, self.tau2];
        self.opt_tau.step(&mut taus, &[grad.tau1, grad.tau2], lr * 0.25);
        self.tau1 = taus[0].clamp(self.cfg.tau_min, self.cfg.tau_max);
        self.tau2 = taus[1].clamp(self.cfg.tau_min, self.cfg.tau_max);
        loss
    }
}

// ============================================================================
// 3. Control Arms: Arm 1 (Vec64), Arm 1b (16K MLP), Arm 2 (Linear Table), Arm 4 (Dense 512)
// ============================================================================

/// Arm 1: Single-layer 64×64 vector relay (O(n) decayed vector summary + query bilinear/sum, ~8K params).
struct Arm1VectorRelay {
    w_s: Vec<f64>, // 64×64
    w_q: Vec<f64>, // 64×64
    opt_s: AdamState,
    opt_q: AdamState,
}

impl Arm1VectorRelay {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_s: orth_mat64(&mut rng),
            w_q: orth_mat64(&mut rng),
            opt_s: AdamState::new(DD),
            opt_q: AdamState::new(DD),
        }
    }

    fn param_count(&self) -> usize {
        2 * DD
    }

    fn summarize(ys: &[Vec64]) -> Vec64 {
        let mut p = [0.0; D];
        for y in ys {
            for i in 0..D {
                p[i] = PREFIX_DECAY * p[i] + y[i];
            }
        }
        smooth_unit64(&p).0
    }

    fn predict(&self, ys: &[Vec64], q: &Vec64) -> Vec64 {
        let s = Self::summarize(ys);
        let a = matvec64(&self.w_s, &s);
        let b = matvec64(&self.w_q, q);
        let mut raw = [0.0; D];
        for i in 0..D {
            raw[i] = a[i] * b[i];
        }
        smooth_unit64(&raw).0
    }

    fn train_step(&mut self, ys: &[Vec64], q: &Vec64, target: &Vec64, negs: &[Vec64], lr: f64) {
        let s = Self::summarize(ys);
        let a = matvec64(&self.w_s, &s);
        let b = matvec64(&self.w_q, q);
        let mut raw = [0.0; D];
        for i in 0..D {
            raw[i] = a[i] * b[i];
        }
        let (u_out, denom) = smooth_unit64(&raw);
        let mut g_u = [0.0; D];
        for i in 0..D {
            g_u[i] = -target[i];
        }
        for neg in negs {
            let viol = dot64(&u_out, neg) - 0.10;
            if viol > 0.0 {
                let sc = 2.0 * viol;
                for i in 0..D {
                    g_u[i] += sc * neg[i];
                }
            }
        }
        let g_raw = smooth_unit64_bwd(&raw, denom, &g_u);
        let mut g_ws = vec![0.0; DD];
        let mut g_wq = vec![0.0; DD];
        for i in 0..D {
            let ga = g_raw[i] * b[i];
            let gb = g_raw[i] * a[i];
            for j in 0..D {
                g_ws[i * D + j] = ga * s[j];
                g_wq[i * D + j] = gb * q[j];
            }
        }
        self.opt_s.step(&mut self.w_s, &g_ws, lr);
        self.opt_q.step(&mut self.w_q, &g_wq, lr);
    }
}

/// Generic 2-layer dense MLP on `[s_early, s_late, q]` (Arm 1b: hidden=64 => 16K equal-param; Arm 4: hidden=384 => 98K dense).
/// Note: splits sentence into early-half and late-half unit vectors (128D) + q (64D) = 192D input so it has basic order visibility.
struct DenseMlpRelay {
    h_dim: usize,
    in_dim: usize, // 3 * D = 192
    w1: Vec<f64>,  // h_dim × in_dim
    b1: Vec<f64>,  // h_dim
    w2: Vec<f64>,  // D × h_dim
    opt_w1: AdamState,
    opt_b1: AdamState,
    opt_w2: AdamState,
}

impl DenseMlpRelay {
    fn new(seed: u64, h_dim: usize) -> Self {
        let mut rng = Rng64::new(seed);
        let in_dim = 3 * D;
        Self {
            h_dim,
            in_dim,
            w1: rand_mat(&mut rng, h_dim, in_dim, 1.2),
            b1: vec![0.0; h_dim],
            w2: rand_mat(&mut rng, D, h_dim, 1.0),
            opt_w1: AdamState::new(h_dim * in_dim),
            opt_b1: AdamState::new(h_dim),
            opt_w2: AdamState::new(D * h_dim),
        }
    }

    fn param_count(&self) -> usize {
        self.h_dim * self.in_dim + self.h_dim + D * self.h_dim
    }

    fn encode_input(&self, ys: &[Vec64], q: &Vec64) -> Vec<f64> {
        let mid = (ys.len() / 2).max(1);
        let mut s1 = [0.0; D];
        let mut s2 = [0.0; D];
        for (idx, y) in ys.iter().enumerate() {
            if idx < mid {
                for i in 0..D {
                    s1[i] = PREFIX_DECAY * s1[i] + y[i];
                }
            } else {
                for i in 0..D {
                    s2[i] = PREFIX_DECAY * s2[i] + y[i];
                }
            }
        }
        let u1 = smooth_unit64(&s1).0;
        let u2 = smooth_unit64(&s2).0;
        let mut x = Vec::with_capacity(self.in_dim);
        x.extend_from_slice(&u1);
        x.extend_from_slice(&u2);
        x.extend_from_slice(q);
        x
    }

    fn predict(&self, ys: &[Vec64], q: &Vec64) -> Vec64 {
        let x = self.encode_input(ys, q);
        let mut h = vec![0.0; self.h_dim];
        for r in 0..self.h_dim {
            let mut s = self.b1[r];
            let row = &self.w1[r * self.in_dim..(r + 1) * self.in_dim];
            for c in 0..self.in_dim {
                s += row[c] * x[c];
            }
            h[r] = if s > 0.0 { s * s } else { 0.0 };
        }
        let mut raw = [0.0; D];
        for r in 0..D {
            let mut s = 0.0;
            let row = &self.w2[r * self.h_dim..(r + 1) * self.h_dim];
            for c in 0..self.h_dim {
                s += row[c] * h[c];
            }
            raw[r] = s;
        }
        smooth_unit64(&raw).0
    }

    fn train_step(&mut self, ys: &[Vec64], q: &Vec64, target: &Vec64, negs: &[Vec64], lr: f64) {
        let x = self.encode_input(ys, q);
        let mut pre = vec![0.0; self.h_dim];
        let mut h = vec![0.0; self.h_dim];
        for r in 0..self.h_dim {
            let mut s = self.b1[r];
            let row = &self.w1[r * self.in_dim..(r + 1) * self.in_dim];
            for c in 0..self.in_dim {
                s += row[c] * x[c];
            }
            pre[r] = s;
            h[r] = if s > 0.0 { s * s } else { 0.0 };
        }
        let mut raw = [0.0; D];
        for r in 0..D {
            let mut s = 0.0;
            let row = &self.w2[r * self.h_dim..(r + 1) * self.h_dim];
            for c in 0..self.h_dim {
                s += row[c] * h[c];
            }
            raw[r] = s;
        }
        let (u_out, denom) = smooth_unit64(&raw);
        let mut g_u = [0.0; D];
        for i in 0..D {
            g_u[i] = -target[i];
        }
        for neg in negs {
            let viol = dot64(&u_out, neg) - 0.10;
            if viol > 0.0 {
                let sc = 2.0 * viol;
                for i in 0..D {
                    g_u[i] += sc * neg[i];
                }
            }
        }
        let g_raw = smooth_unit64_bwd(&raw, denom, &g_u);
        let mut g_w2 = vec![0.0; D * self.h_dim];
        let mut g_h = vec![0.0; self.h_dim];
        for r in 0..D {
            let gr = g_raw[r];
            for c in 0..self.h_dim {
                g_w2[r * self.h_dim + c] = gr * h[c];
                g_h[c] += gr * self.w2[r * self.h_dim + c];
            }
        }
        let mut g_w1 = vec![0.0; self.h_dim * self.in_dim];
        let mut g_b1 = vec![0.0; self.h_dim];
        for r in 0..self.h_dim {
            if pre[r] > 0.0 {
                let gp = g_h[r] * 2.0 * pre[r];
                g_b1[r] = gp;
                for c in 0..self.in_dim {
                    g_w1[r * self.in_dim + c] = gp * x[c];
                }
            }
        }
        self.opt_w2.step(&mut self.w2, &g_w2, lr);
        self.opt_w1.step(&mut self.w1, &g_w1, lr);
        self.opt_b1.step(&mut self.b1, &g_b1, lr);
    }
}

/// Arm 2: O(n) Linear Attention / Fast-Weight Table `Z0 = sum (L1 p_t)(R1 y_t)^T`, direct query `unit(Z0 q)`.
struct Arm2LinearTable {
    bos: Vec64,
    l1: Vec<f64>,
    r1: Vec<f64>,
    opt_l1: AdamState,
    opt_r1: AdamState,
}

impl Arm2LinearTable {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let bos = rng.unit_vec64();
        let l1 = orth_mat64(&mut rng);
        let r1 = orth_mat64(&mut rng);
        Self {
            bos,
            l1,
            r1,
            opt_l1: AdamState::new(DD),
            opt_r1: AdamState::new(DD),
        }
    }

    fn param_count(&self) -> usize {
        2 * DD
    }

    fn build_table(&self, ys: &[Vec64]) -> (Vec<f64>, Vec<Vec64>, Vec<Vec64>, Vec<Vec64>) {
        let n = ys.len();
        let mut ps = Vec::with_capacity(n);
        let mut as_ = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;
        for t in 0..n {
            ps.push(p);
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, &ys[t]);
            for i in 0..D {
                let ai = a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += ai * b[j];
                }
            }
            as_.push(a);
            bs.push(b);
            let mut next_p = [0.0; D];
            for k in 0..D {
                next_p[k] = PREFIX_DECAY * p[k] + ys[t][k];
            }
            p = next_p;
        }
        (z0, ps, as_, bs)
    }

    fn predict(&self, ys: &[Vec64], q: &Vec64, forward_dir: bool) -> Vec64 {
        let (z0, _, _, _) = self.build_table(ys);
        let raw = if forward_dir {
            matvec64_t(&z0, q)
        } else {
            matvec64(&z0, q)
        };
        smooth_unit64(&raw).0
    }

    fn train_step(
        &mut self,
        ys: &[Vec64],
        q: &Vec64,
        target: &Vec64,
        negs: &[Vec64],
        lr: f64,
        forward_dir: bool,
    ) {
        let (z0, ps, as_, bs) = self.build_table(ys);
        let raw = if forward_dir {
            matvec64_t(&z0, q)
        } else {
            matvec64(&z0, q)
        };
        let (u_out, denom) = smooth_unit64(&raw);
        let mut g_u = [0.0; D];
        for i in 0..D {
            g_u[i] = -target[i];
        }
        for neg in negs {
            let viol = dot64(&u_out, neg) - 0.10;
            if viol > 0.0 {
                let sc = 2.0 * viol;
                for i in 0..D {
                    g_u[i] += sc * neg[i];
                }
            }
        }
        let g_raw = smooth_unit64_bwd(&raw, denom, &g_u);
        let mut g_l1 = vec![0.0; DD];
        let mut g_r1 = vec![0.0; DD];
        for t in 0..ys.len() {
            let (g_a, g_b) = if forward_dir {
                // g_z0 = q * g_raw^T => g_a = q * (g_raw · b_t), g_b = g_raw * (q · a_t)
                let gb_dot = dot64(&g_raw, &bs[t]);
                let qa_dot = dot64(q, &as_[t]);
                let mut ga = [0.0; D];
                let mut gb = [0.0; D];
                for i in 0..D {
                    ga[i] = q[i] * gb_dot;
                    gb[i] = g_raw[i] * qa_dot;
                }
                (ga, gb)
            } else {
                // g_z0 = g_raw * q^T => g_a = g_raw * (q · b_t), g_b = q * (g_raw · a_t)
                let qb = dot64(q, &bs[t]);
                let ga_dot = dot64(&g_raw, &as_[t]);
                let mut ga = [0.0; D];
                let mut gb = [0.0; D];
                for i in 0..D {
                    ga[i] = g_raw[i] * qb;
                    gb[i] = q[i] * ga_dot;
                }
                (ga, gb)
            };
            for i in 0..D {
                let gai = g_a[i];
                let gbi = g_b[i];
                let l1_row = &mut g_l1[i * D..(i + 1) * D];
                let r1_row = &mut g_r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += gai * ps[t][j];
                    r1_row[j] += gbi * ys[t][j];
                }
            }
        }
        self.opt_l1.step(&mut self.l1, &g_l1, lr);
        self.opt_r1.step(&mut self.r1, &g_r1, lr);
    }
}

// ============================================================================
// 4. Test 1: Exact Analytical Gradients (< 1e-8) + Length Scale-Drift Audit
// ============================================================================

#[test]
fn test_clamped_4096d_analytical_gradients_and_scale_invariance() {
    println!("\n=== [Test 1A] Exact Analytical Gradient Verification (eps = 3e-7) ===");
    let configs = [
        (
            "Arm3a_Fixed_OneSided",
            ClampedConfig {
                unit_sphere: false,
                gate_mode: GateMode::OneSidedReLU2,
                init_tau1: 0.02,
                init_tau2: 0.005,
                tau_min: 0.001,
                tau_max: 2.0,
            },
        ),
        (
            "Arm3b_UnitS4095_OneSided",
            ClampedConfig {
                unit_sphere: true,
                gate_mode: GateMode::OneSidedReLU2,
                init_tau1: 0.012,
                init_tau2: 0.012,
                tau_min: 0.001,
                tau_max: 0.25,
            },
        ),
        (
            "Arm3c_UnitS4095_Signed",
            ClampedConfig {
                unit_sphere: true,
                gate_mode: GateMode::TwoSidedSignedReLU2,
                init_tau1: 0.012,
                init_tau2: 0.012,
                tau_min: 0.001,
                tau_max: 0.25,
            },
        ),
    ];

    let mut rng = Rng64::new(20261221);
    let ys: Vec<Vec64> = (0..5).map(|_| rng.unit_vec64()).collect();
    let q = rng.unit_vec64();
    let tgt = rng.unit_vec64();
    let m8_tgt: Vec<f64> = (0..S * S).map(|_| rng.gauss() * 0.2).collect();
    let eps = 3e-7;

    for (name, cfg) in configs {
        let mut model = ClampedRelay4096::new(9911, cfg);
        let eval_loss = |m: &ClampedRelay4096| -> f64 {
            let c = m.forward_table(&ys);
            let (u, _, _) = m.readout(&c, &q, false);
            let m8 = m.crystallize_8x8(&c.z2);
            let mut l = 1.0 - dot64(&u, &tgt);
            for i in 0..S * S {
                let d = m8[i] - m8_tgt[i];
                l += 0.5 * d * d;
            }
            l
        };

        let cache = model.forward_table(&ys);
        let (u, raw, denom) = model.readout(&cache, &q, false);
        let m8 = model.crystallize_8x8(&cache.z2);
        let mut g_u = [0.0; D];
        for i in 0..D {
            g_u[i] = -tgt[i];
        }
        let g_raw = smooth_unit64_bwd(&raw, denom, &g_u);
        let g_m8: Vec<f64> = (0..S * S).map(|i| m8[i] - m8_tgt[i]).collect();

        let mut grad = ClampedGrad::zeros();
        let mut g_z2 = model.backward_crystallize(&cache.z2, &g_m8, &mut grad);
        for i in 0..D {
            for j in 0..D {
                g_z2[i * D + j] += g_raw[i] * q[j];
            }
        }
        model.backward_from_z2(&ys, &cache, &g_z2, &mut grad);

        // Verify sampled coordinates across every parameter block + exact tau1, tau2
        let mut max_err = 0.0f64;
        let sample_idx = [0usize, 17, 131, 513, 1999, 4095];
        for &idx in &sample_idx {
            // L1
            let orig = model.l1[idx];
            model.l1[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.l1[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.l1[idx] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.l1[idx]).abs());

            // R1
            let orig = model.r1[idx];
            model.r1[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.r1[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.r1[idx] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.r1[idx]).abs());

            // L2
            let orig = model.l2[idx];
            model.l2[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.l2[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.l2[idx] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.l2[idx]).abs());

            // R2
            let orig = model.r2[idx];
            model.r2[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.r2[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.r2[idx] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.r2[idx]).abs());
        }
        for idx in [0usize, 37, 255, 511] {
            let orig = model.p8[idx];
            model.p8[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.p8[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.p8[idx] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.p8[idx]).abs());

            let orig = model.q8[idx];
            model.q8[idx] = orig + eps;
            let lp = eval_loss(&model);
            model.q8[idx] = orig - eps;
            let lm = eval_loss(&model);
            model.q8[idx] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.q8[idx]).abs());
        }
        // tau1 & tau2
        let orig_t1 = model.tau1;
        model.tau1 = orig_t1 + eps;
        let lp = eval_loss(&model);
        model.tau1 = orig_t1 - eps;
        let lm = eval_loss(&model);
        model.tau1 = orig_t1;
        let err_t1 = ((lp - lm) / (2.0 * eps) - grad.tau1).abs();

        let orig_t2 = model.tau2;
        model.tau2 = orig_t2 + eps;
        let lp = eval_loss(&model);
        model.tau2 = orig_t2 - eps;
        let lm = eval_loss(&model);
        model.tau2 = orig_t2;
        let err_t2 = ((lp - lm) / (2.0 * eps) - grad.tau2).abs();
        max_err = max_err.max(err_t1).max(err_t2);

        println!(
            "  {:<26} | max_grad_err = {:.3e} (tau1={:.3e}, tau2={:.3e}) | Z1_nnz={}/4096 Z2_nnz={}/4096 | u_cos={:+.4}",
            name,
            max_err,
            err_t1,
            err_t2,
            cache.nnz_z1,
            cache.nnz_z2,
            dot64(&u, &tgt)
        );
        assert!(
            max_err < 1e-8,
            "{} analytical gradient error too large: {:.3e}",
            name,
            max_err
        );
    }

    println!("\n=== [Test 1B] Direct Diagnosis of Sentence-Length Scale Drift (len = 4 vs 16 vs 48) ===");
    let core: Vec<Vec64> = (0..4).map(|_| rng.unit_vec64()).collect();
    let fillers: Vec<Vec64> = (0..44).map(|_| rng.unit_vec64()).collect();
    let m_fixed_high = ClampedRelay4096::new(
        777,
        ClampedConfig {
            unit_sphere: false,
            gate_mode: GateMode::OneSidedReLU2,
            init_tau1: 0.22, // tuned for 48-token noise floor
            init_tau2: 0.02,
            tau_min: 0.005,
            tau_max: 2.0,
        },
    );
    let m_fixed_low = ClampedRelay4096::new(
        777,
        ClampedConfig {
            unit_sphere: false,
            gate_mode: GateMode::OneSidedReLU2,
            init_tau1: 0.05, // tuned for 4-token short sentence
            init_tau2: 0.005,
            tau_min: 0.005,
            tau_max: 2.0,
        },
    );
    let m_unit = ClampedRelay4096::new(
        777,
        ClampedConfig {
            unit_sphere: true,
            gate_mode: GateMode::TwoSidedSignedReLU2,
            init_tau1: 0.030, // ~2σ on S^{4095}
            init_tau2: 0.030,
            tau_min: 0.005,
            tau_max: 0.25,
        },
    );

    println!("  len | Z0_rms  | Z0_max | Fixed(τ=0.22) Z1_act% | Fixed(τ=0.05) Z1_act% | UnitS4095(τ=0.030) Z1_act% | Step3_MACs(Unit)");
    for &len in &[4usize, 12, 24, 48] {
        let mut s = core.clone();
        s.extend_from_slice(&fillers[..len - 4]);
        let c_fh = m_fixed_high.forward_table(&s);
        let c_fl = m_fixed_low.forward_table(&s);
        let c_u = m_unit.forward_table(&s);
        let z0_rms = (c_fh.z0.iter().map(|v| v * v).sum::<f64>() / DD as f64).sqrt();
        let z0_max = c_fh.z0.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        println!(
            "  {:>3} | {:.5} | {:.4} |        {:>5.1}% ({:>4}) |        {:>5.1}% ({:>4}) |             {:>5.1}% ({:>4}) | {:>7}",
            len,
            z0_rms,
            z0_max,
            100.0 * c_fh.nnz_z1 as f64 / DD as f64,
            c_fh.nnz_z1,
            100.0 * c_fl.nnz_z1 as f64 / DD as f64,
            c_fl.nnz_z1,
            100.0 * c_u.nnz_z1 as f64 / DD as f64,
            c_u.nnz_z1,
            c_u.step3_macs
        );
    }
}

// ============================================================================
// 5. Test 2: Comprehensive 7-Arm Controlled Benchmarks (Bench 1, 2, 3, 4)
// ============================================================================

struct Sample {
    ys: Vec<Vec64>,
    q: Vec64,
    target_idx: usize,
}

fn eval_top1<F>(samples: &[Sample], cands: &[Vec64], mut pred_fn: F) -> f64
where
    F: FnMut(&[Vec64], &Vec64) -> Vec64,
{
    let mut ok = 0usize;
    for s in samples {
        let u = pred_fn(&s.ys, &s.q);
        let mut best_i = 0;
        let mut best_c = f64::NEG_INFINITY;
        for (i, c) in cands.iter().enumerate() {
            let sc = cos64(&u, c);
            if sc > best_c {
                best_c = sc;
                best_i = i;
            }
        }
        if best_i == s.target_idx {
            ok += 1;
        }
    }
    ok as f64 / samples.len().max(1) as f64
}

/// Helper to run all 7 arms on the exact same train/eval dataset & seed.
struct BenchScores {
    arm_names: Vec<&'static str>,
    params: Vec<usize>,
    scores: Vec<Vec<f64>>, // per arm, per test split
    us_per_sent: Vec<f64>,
    z1_sparsity: Vec<Option<f64>>,
    z2_sparsity: Vec<Option<f64>>,
}

fn run_seven_arms(
    train: &[Sample],
    eval_splits: &[(&str, &[Sample])],
    cands: &[Vec64],
    epochs: usize,
    lr: f64,
    seed: u64,
    forward_dir: bool,
) -> BenchScores {
    let mut arm1 = Arm1VectorRelay::new(seed + 1);
    let mut arm1b = DenseMlpRelay::new(seed + 2, 64); // 64*192 + 64 + 64*64 = 16,448 ≈ 16K
    let mut arm2 = Arm2LinearTable::new(seed + 3);
    let mut arm3a = ClampedRelay4096::new(
        seed + 4,
        ClampedConfig {
            unit_sphere: false,
            gate_mode: GateMode::OneSidedReLU2,
            init_tau1: 0.04,
            init_tau2: 0.005,
            tau_min: 0.002,
            tau_max: 1.5,
        },
    );
    let mut arm3b = ClampedRelay4096::new(
        seed + 5,
        ClampedConfig {
            unit_sphere: true,
            gate_mode: GateMode::OneSidedReLU2,
            init_tau1: 0.008,
            init_tau2: 0.008,
            tau_min: 0.002,
            tau_max: 0.08,
        },
    );
    let mut arm3c = ClampedRelay4096::new(
        seed + 6,
        ClampedConfig {
            unit_sphere: true,
            gate_mode: GateMode::TwoSidedSignedReLU2,
            init_tau1: 0.008,
            init_tau2: 0.008,
            tau_min: 0.002,
            tau_max: 0.08,
        },
    );
    let mut arm4 = DenseMlpRelay::new(seed + 7, 384); // 384*192 + 384 + 64*384 = 98,688 (~6× larger)

    let mut rng = Rng64::new(seed + 100);
    let mut order: Vec<usize> = (0..train.len()).collect();

    for ep in 0..epochs {
        // Deterministic Fisher-Yates shuffle
        for i in (1..order.len()).rev() {
            let j = rng.usize_below(i + 1);
            order.swap(i, j);
        }
        let cur_lr = lr * (0.25 + 0.75 * (1.0 - ep as f64 / epochs as f64));
        for &idx in &order {
            let s = &train[idx];
            let target = &cands[s.target_idx];
            let negs: Vec<Vec64> = cands
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != s.target_idx)
                .map(|(_, c)| *c)
                .collect();
            arm1.train_step(&s.ys, &s.q, target, &negs, cur_lr);
            arm1b.train_step(&s.ys, &s.q, target, &negs, cur_lr);
            arm2.train_step(&s.ys, &s.q, target, &negs, cur_lr, forward_dir);
            arm3a.train_step(&s.ys, &s.q, target, &negs, cur_lr, forward_dir);
            arm3b.train_step(&s.ys, &s.q, target, &negs, cur_lr, forward_dir);
            arm3c.train_step(&s.ys, &s.q, target, &negs, cur_lr, forward_dir);
            arm4.train_step(&s.ys, &s.q, target, &negs, cur_lr);
        }
    }

    let arm_names = vec![
        "Arm1_Vec64",
        "Arm1b_MLP16K",
        "Arm2_LinearZ0",
        "Arm3a_ClampFix+",
        "Arm3b_ClampUnit+",
        "Arm3c_ClampUnit±",
        "Arm4_Dense98K",
    ];
    let params = vec![
        arm1.param_count(),
        arm1b.param_count(),
        arm2.param_count(),
        arm3a.param_count(),
        arm3b.param_count(),
        arm3c.param_count(),
        arm4.param_count(),
    ];

    let mut scores = vec![Vec::new(); 7];
    let mut us_per_sent = vec![0.0; 7];
    let mut z1_sparsity = vec![None; 7];
    let mut z2_sparsity = vec![None; 7];

    // Measure latency on first eval split
    let timing_split = eval_splits[0].1;
    let reps = (200 / timing_split.len().max(1)).max(1);
    let total_calls = (timing_split.len() * reps) as f64;

    let t0 = Instant::now();
    for _ in 0..reps {
        for s in timing_split {
            std::hint::black_box(arm1.predict(&s.ys, &s.q));
        }
    }
    us_per_sent[0] = t0.elapsed().as_secs_f64() * 1e6 / total_calls;

    let t0 = Instant::now();
    for _ in 0..reps {
        for s in timing_split {
            std::hint::black_box(arm1b.predict(&s.ys, &s.q));
        }
    }
    us_per_sent[1] = t0.elapsed().as_secs_f64() * 1e6 / total_calls;

    let t0 = Instant::now();
    for _ in 0..reps {
        for s in timing_split {
            std::hint::black_box(arm2.predict(&s.ys, &s.q, forward_dir));
        }
    }
    us_per_sent[2] = t0.elapsed().as_secs_f64() * 1e6 / total_calls;

    for (arm_i, model) in [(3usize, &arm3a), (4, &arm3b), (5, &arm3c)] {
        let mut sum_sp1 = 0.0;
        let mut sum_sp2 = 0.0;
        let t0 = Instant::now();
        for r in 0..reps {
            for s in timing_split {
                let c = model.forward_table(&s.ys);
                if r == 0 {
                    sum_sp1 += 1.0 - c.nnz_z1 as f64 / DD as f64;
                    sum_sp2 += 1.0 - c.nnz_z2 as f64 / DD as f64;
                }
                std::hint::black_box(model.readout(&c, &s.q, forward_dir).0);
            }
        }
        us_per_sent[arm_i] = t0.elapsed().as_secs_f64() * 1e6 / total_calls;
        z1_sparsity[arm_i] = Some(sum_sp1 / timing_split.len() as f64);
        z2_sparsity[arm_i] = Some(sum_sp2 / timing_split.len() as f64);
    }

    let t0 = Instant::now();
    for _ in 0..reps {
        for s in timing_split {
            std::hint::black_box(arm4.predict(&s.ys, &s.q));
        }
    }
    us_per_sent[6] = t0.elapsed().as_secs_f64() * 1e6 / total_calls;

    for (_, split) in eval_splits {
        scores[0].push(eval_top1(split, cands, |ys, q| arm1.predict(ys, q)));
        scores[1].push(eval_top1(split, cands, |ys, q| arm1b.predict(ys, q)));
        scores[2].push(eval_top1(split, cands, |ys, q| arm2.predict(ys, q, forward_dir)));
        scores[3].push(eval_top1(split, cands, |ys, q| {
            let c = arm3a.forward_table(ys);
            arm3a.readout(&c, q, forward_dir).0
        }));
        scores[4].push(eval_top1(split, cands, |ys, q| {
            let c = arm3b.forward_table(ys);
            arm3b.readout(&c, q, forward_dir).0
        }));
        scores[5].push(eval_top1(split, cands, |ys, q| {
            let c = arm3c.forward_table(ys);
            arm3c.readout(&c, q, forward_dir).0
        }));
        scores[6].push(eval_top1(split, cands, |ys, q| arm4.predict(ys, q)));
    }

    BenchScores {
        arm_names,
        params,
        scores,
        us_per_sent,
        z1_sparsity,
        z2_sparsity,
    }
}

fn print_bench_table(title: &str, split_names: &[&str], res: &BenchScores) {
    println!("\n=== {} ===", title);
    print!("  {:<18} | {:>7}", "Arm", "Params");
    for sn in split_names {
        print!(" | {:>12}", sn);
    }
    println!(" | {:>8} | {:>15}", "us/sent", "Sparsity(Z1/Z2)");
    println!("  {}", "-".repeat(52 + 15 * split_names.len()));
    for i in 0..res.arm_names.len() {
        print!("  {:<18} | {:>7}", res.arm_names[i], res.params[i]);
        for &sc in &res.scores[i] {
            print!(" | {:>11.1}%", 100.0 * sc);
        }
        let sp = match (res.z1_sparsity[i], res.z2_sparsity[i]) {
            (Some(s1), Some(s2)) => format!("{:>5.1}% / {:>5.1}%", 100.0 * s1, 100.0 * s2),
            _ => "      -        ".to_string(),
        };
        println!(" | {:>7.1} | {}", res.us_per_sent[i], sp);
    }
}

#[test]
fn test_clamped_4096d_controlled_arms_and_multiquery_probe() {
    let mut rng = Rng64::new(20261221);

    // ------------------------------------------------------------------------
    // BENCH 1: Unseen Compositional Generalization + Short(5) vs Long(32) Noise Stress
    // ------------------------------------------------------------------------
    // 8 Entities (E0..E7), 4 Relations (R0..R3), 8 Outcomes/Targets (T0..T7), 24 Distractors.
    // Rule: each (Entity_group in 0..4, Relation in 0..4) maps to a specific Target_idx = (eg * 2 + r) % 8.
    // Wait: make it genuinely relational & compositional:
    // Sentence contains 2 simultaneous clauses: `[E_a, R_1, T_1]` AND `[E_b, R_2, T_2]`
    // surrounded by variable-length distractors! Query `q = E_a` -> must output `T_1` (NOT `T_2`!).
    // Train sees only 60% of `(Entity, Target)` pairs; Test uses strictly UNSEEN `(Entity, Target)` pairs!
    {
        let entities: Vec<Vec64> = (0..12).map(|_| rng.unit_vec64()).collect();
        let targets: Vec<Vec64> = (0..8).map(|_| rng.unit_vec64()).collect();
        let rels: Vec<Vec64> = (0..4).map(|_| rng.unit_vec64()).collect();
        let fillers: Vec<Vec64> = (0..32).map(|_| rng.unit_vec64()).collect();

        let make_comp_sample = |rng: &mut Rng64,
                                e1: usize,
                                t1: usize,
                                e2: usize,
                                t2: usize,
                                n_fillers: usize,
                                query_first: bool|
         -> Sample {
            let mut ys = Vec::new();
            let pre_f = n_fillers / 3;
            let mid_f = n_fillers / 3;
            let post_f = n_fillers - pre_f - mid_f;
            for _ in 0..pre_f {
                ys.push(fillers[rng.usize_below(fillers.len())]);
            }
            ys.push(entities[e1]);
            ys.push(rels[rng.usize_below(rels.len())]);
            ys.push(targets[t1]);
            for _ in 0..mid_f {
                ys.push(fillers[rng.usize_below(fillers.len())]);
            }
            ys.push(entities[e2]);
            ys.push(rels[rng.usize_below(rels.len())]);
            ys.push(targets[t2]);
            for _ in 0..post_f {
                ys.push(fillers[rng.usize_below(fillers.len())]);
            }
            if query_first {
                Sample {
                    ys,
                    q: entities[e1],
                    target_idx: t1,
                }
            } else {
                Sample {
                    ys,
                    q: entities[e2],
                    target_idx: t2,
                }
            }
        };

        // Partition (e, t) pairs: (e + t) % 5 != 0 -> train (80% pairs); (e + t) % 5 == 0 -> strictly unseen test!
        let mut train = Vec::new();
        let mut test_short = Vec::new();
        let mut test_long = Vec::new();

        for _ in 0..480 {
            let e1 = rng.usize_below(entities.len());
            let mut e2 = rng.usize_below(entities.len());
            while e2 == e1 {
                e2 = rng.usize_below(entities.len());
            }
            let mut t1 = rng.usize_below(targets.len());
            while (e1 + t1) % 5 == 0 {
                t1 = rng.usize_below(targets.len());
            }
            let mut t2 = rng.usize_below(targets.len());
            while t2 == t1 || (e2 + t2) % 5 == 0 {
                t2 = rng.usize_below(targets.len());
            }
            let n_fill = [0usize, 3, 6, 12, 18][rng.usize_below(5)];
            let qf = rng.usize_below(2) == 0;
            train.push(make_comp_sample(&mut rng, e1, t1, e2, t2, n_fill, qf));
        }

        for _ in 0..120 {
            let e1 = rng.usize_below(entities.len());
            let mut e2 = rng.usize_below(entities.len());
            while e2 == e1 {
                e2 = rng.usize_below(entities.len());
            }
            // Pick strictly UNSEEN (e, t) pairs for queried entity!
            let unseen_t1: Vec<usize> = (0..targets.len()).filter(|&t| (e1 + t) % 5 == 0).collect();
            let t1 = unseen_t1[rng.usize_below(unseen_t1.len())];
            let mut t2 = rng.usize_below(targets.len());
            while t2 == t1 {
                t2 = rng.usize_below(targets.len());
            }
            let qf = rng.usize_below(2) == 0;
            let (ea, ta, eb, tb) = if qf { (e1, t1, e2, t2) } else { (e2, t2, e1, t1) };
            test_short.push(make_comp_sample(&mut rng, ea, ta, eb, tb, 0, qf));
            test_long.push(make_comp_sample(&mut rng, ea, ta, eb, tb, 28, qf));
        }

        // Forward readout (`Z2^T * q`) matches earlier Entity (row) to retrieve later Target (col)!
        let res = run_seven_arms(
            &train,
            &[
                ("UnseenShort6", &test_short),
                ("UnseenLong34", &test_long),
            ],
            &targets,
            24,
            0.004,
            20261221,
            true,
        );
        print_bench_table(
            "Bench 1: Unseen Entity×Target Compositional Binding (Short 6-tok vs Noisy Long 34-tok, 8-way chance=12.5%)",
            &["UnseenShort6", "UnseenLong34"],
            &res,
        );
    }

    // ------------------------------------------------------------------------
    // BENCH 2: 100% Same-BoW Order Reversal + Negation/Double-Negation + 2-Factor XOR
    // ------------------------------------------------------------------------
    {
        // 4 outcomes for XOR/polarity + 8 entities for same-BoW order reversal -> unified 4-class nonlinear benchmark
        // Task B2a (100% Same-BoW Order Reversal): `[A, 封, B]` vs `[B, 封, A]`
        //   Query `q_dir` + `A`: Is `A` the AGENT (class 0) or PATIENT (class 1)?
        // Task B2b (Negation & Double-Negation Flip):
        //   `[A, 信任, B]` -> class 0 (AFFIRM)
        //   `[A, 没有, 信任, B]` -> class 1 (NEGATE)
        //   `[A, 并非, 没有, 信任, B]` -> class 0 (DOUBLE-NEG -> AFFIRM!)
        // Task B2c (2-Factor Nonlinear XOR):
        //   (功高, 外敌未灭) -> class 2 (重用)
        //   (功高, 天下已定) -> class 3 (猜忌)
        //   (无功, 外敌未灭) -> class 3 (警惕/防备 -> XOR parity!)
        //   (无功, 天下已定) -> class 2 (安抚/留用 -> XOR parity!)
        //   Embedded inside variable-length filler words & swapped clause order!
        let classes: Vec<Vec64> = rng.orthogonal_prototypes(4);
        let entities: Vec<Vec64> = (0..12).map(|_| rng.unit_vec64()).collect();
        let v_seal = rng.unit_vec64();
        let v_trust = rng.unit_vec64();
        let v_not1 = rng.unit_vec64(); // 没有
        let v_not2 = rng.unit_vec64(); // 并非
        let v_merit_hi = rng.unit_vec64();
        let v_merit_lo = rng.unit_vec64();
        let v_war = rng.unit_vec64();
        let v_peace = rng.unit_vec64();
        let fillers: Vec<Vec64> = (0..24).map(|_| rng.unit_vec64()).collect();
        let q_role = rng.unit_vec64();
        let q_pol = rng.unit_vec64();
        let q_xor = rng.unit_vec64();

        let mut train = Vec::new();
        let mut test_order = Vec::new();
        let mut test_neg = Vec::new();
        let mut test_xor = Vec::new();

        // Entities 0..8 for train, Entities 8..12 strictly UNSEEN for test!
        for _ in 0..160 {
            let a = rng.usize_below(8);
            let mut b = rng.usize_below(8);
            while b == a {
                b = rng.usize_below(8);
            }
            // Same-BoW pair: [a, seal, b] vs [b, seal, a] with query = unit(q_role + a)
            let mut qa = [0.0; D];
            for i in 0..D {
                qa[i] = q_role[i] + entities[a][i];
            }
            let qa = normalize64(&qa);
            let f1 = fillers[rng.usize_below(fillers.len())];
            train.push(Sample {
                ys: vec![f1, entities[a], v_seal, entities[b]],
                q: qa,
                target_idx: 0,
            });
            train.push(Sample {
                ys: vec![f1, entities[b], v_seal, entities[a]],
                q: qa,
                target_idx: 1,
            });
        }
        for _ in 0..120 {
            let a = rng.usize_below(8);
            let b = rng.usize_below(8);
            let f1 = fillers[rng.usize_below(fillers.len())];
            let f2 = fillers[rng.usize_below(fillers.len())];
            train.push(Sample {
                ys: vec![f1, entities[a], v_trust, entities[b], f2],
                q: q_pol,
                target_idx: 0,
            });
            train.push(Sample {
                ys: vec![f1, entities[a], v_not1, v_trust, entities[b], f2],
                q: q_pol,
                target_idx: 1,
            });
            train.push(Sample {
                ys: vec![f1, entities[a], v_not2, v_not1, v_trust, entities[b], f2],
                q: q_pol,
                target_idx: 0,
            });
        }
        for _ in 0..120 {
            let a = rng.usize_below(8);
            let f1 = fillers[rng.usize_below(fillers.len())];
            let f2 = fillers[rng.usize_below(fillers.len())];
            for &(m_hi, war) in &[(true, true), (true, false), (false, true), (false, false)] {
                let vm = if m_hi { v_merit_hi } else { v_merit_lo };
                let vw = if war { v_war } else { v_peace };
                let swap = rng.usize_below(2) == 0;
                let ys = if swap {
                    vec![f1, entities[a], vm, f2, vw]
                } else {
                    vec![f1, vw, entities[a], f2, vm]
                };
                // Pure XOR: (m_hi == war) -> class 2, (m_hi != war) -> class 3
                let tgt = if m_hi == war { 2 } else { 3 };
                train.push(Sample {
                    ys,
                    q: q_xor,
                    target_idx: tgt,
                });
            }
        }

        // Strictly UNSEEN entities 8..12 for test!
        for _ in 0..60 {
            let a = 8 + rng.usize_below(4);
            let mut b = 8 + rng.usize_below(4);
            while b == a {
                b = 8 + rng.usize_below(4);
            }
            let mut qa = [0.0; D];
            for i in 0..D {
                qa[i] = q_role[i] + entities[a][i];
            }
            let qa = normalize64(&qa);
            let f1 = fillers[rng.usize_below(fillers.len())];
            let f2 = fillers[rng.usize_below(fillers.len())];
            test_order.push(Sample {
                ys: vec![f1, entities[a], v_seal, entities[b], f2],
                q: qa,
                target_idx: 0,
            });
            test_order.push(Sample {
                ys: vec![f1, entities[b], v_seal, entities[a], f2],
                q: qa,
                target_idx: 1,
            });
        }
        for _ in 0..40 {
            let a = 8 + rng.usize_below(4);
            let b = 8 + rng.usize_below(4);
            let f1 = fillers[rng.usize_below(fillers.len())];
            let f2 = fillers[rng.usize_below(fillers.len())];
            test_neg.push(Sample {
                ys: vec![f1, entities[a], v_trust, entities[b], f2],
                q: q_pol,
                target_idx: 0,
            });
            test_neg.push(Sample {
                ys: vec![f1, entities[a], v_not1, v_trust, entities[b], f2],
                q: q_pol,
                target_idx: 1,
            });
            test_neg.push(Sample {
                ys: vec![f1, entities[a], v_not2, v_not1, v_trust, entities[b], f2],
                q: q_pol,
                target_idx: 0,
            });
        }
        for _ in 0..30 {
            let a = 8 + rng.usize_below(4);
            let f1 = fillers[rng.usize_below(fillers.len())];
            let f2 = fillers[rng.usize_below(fillers.len())];
            let f3 = fillers[rng.usize_below(fillers.len())];
            for &(m_hi, war) in &[(true, true), (true, false), (false, true), (false, false)] {
                let vm = if m_hi { v_merit_hi } else { v_merit_lo };
                let vw = if war { v_war } else { v_peace };
                let ys = if rng.usize_below(2) == 0 {
                    vec![f1, entities[a], vm, f2, vw, f3]
                } else {
                    vec![f1, vw, f2, entities[a], vm, f3]
                };
                test_xor.push(Sample {
                    ys,
                    q: q_xor,
                    target_idx: if m_hi == war { 2 } else { 3 },
                });
            }
        }

        let res = run_seven_arms(
            &train,
            &[
                ("SameBoWOrder", &test_order),
                ("Neg&DblNeg", &test_neg),
                ("2FactorXOR", &test_xor),
            ],
            &classes,
            24,
            0.004,
            20261221 + 50,
            false,
        );
        print_bench_table(
            "Bench 2: Same-BoW Order Reversal + Negation/Double-Negation + 2-Factor Nonlinear XOR (Unseen Entities)",
            &["SameBoWOrder", "Neg&DblNeg", "2FactorXOR"],
            &res,
        );
    }

    // ------------------------------------------------------------------------
    // BENCH 3: Multi-Query Spotlight Q=[q1,q2] & 2-Hop "老王讲刘邦封韩信的故事" (Anti-Regex!)
    // ------------------------------------------------------------------------
    println!("\n=== Bench 3: Multi-Query Q=[q1,q2] & 2-Hop '老王讲刘邦封韩信的故事' (Method A vs Method B) ===");
    {
        // Zero training needed to test raw geometric propagation in Z0 — pure algebraic structure!
        // Plus verify with orthogonal L1, R1 on 100 unseen randomized noisy sentences.
        let narrators: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
        let heroes: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
        let bridges: Vec<Vec64> = (0..4).map(|_| rng.unit_vec64()).collect(); // 故事/传说/旧事/秘闻
        let v_tell = rng.unit_vec64(); // 讲
        let v_buy = rng.unit_vec64(); // 买
        let v_seal = rng.unit_vec64(); // 封
        let v_defeat = rng.unit_vec64(); // 击败
        let v_assist = rng.unit_vec64(); // 辅佐
        let actions_hero = [v_seal, v_defeat, v_assist];
        let actions_nar = [v_tell, v_buy];
        let fillers: Vec<Vec64> = (0..30).map(|_| rng.unit_vec64()).collect();

        // Build clean directional adjacency table Z_adj = sum_{t=1..n-1} y_{t-1} y_t^T + 0.5 * y_{t-2} y_t^T
        // (exact O(n) special case of Z0 with L1=R1=I and decay=0.5, preserving strict direction!)
        let build_adj = |ys: &[Vec64]| -> Vec<f64> {
            let mut z = vec![0.0; DD];
            let mut p = [0.0; D];
            for t in 0..ys.len() {
                if t > 0 {
                    for i in 0..D {
                        let pi = p[i];
                        let row = &mut z[i * D..(i + 1) * D];
                        for j in 0..D {
                            row[j] += pi * ys[t][j];
                        }
                    }
                }
                for k in 0..D {
                    p[k] = 0.50 * p[k] + ys[t][k];
                }
            }
            z
        };

        let n_trials = 100usize;
        let mut c1_method_a_ok = 0usize;
        let mut c1_method_b_ok = 0usize;
        let mut c2_multi_q_ok = 0usize;
        let mut c2_sum_q_ok = 0usize;
        let mut c3_bridge_pinpoint_ok = 0usize;
        let mut c3_linked_scores = Vec::new();
        let mut c3_unlinked_scores = Vec::new();

        for _ in 0..n_trials {
            let nar_i = rng.usize_below(narrators.len());
            let mut nar_distract = rng.usize_below(narrators.len());
            while nar_distract == nar_i {
                nar_distract = rng.usize_below(narrators.len());
            }
            let h1 = rng.usize_below(heroes.len());
            let mut h2 = rng.usize_below(heroes.len());
            while h2 == h1 {
                h2 = rng.usize_below(heroes.len());
            }
            let br_i = rng.usize_below(bridges.len());
            let act_h = rng.usize_below(actions_hero.len());

            // Linked 2-hop sentence:
            // [f0, f1, nar_distract, buy, f2, f3, nar_i, tell, bridge, bridge, h1, act_h, h2, f4, f5]
            // Notice: there is EVEN a distractor narrator (`nar_distract买菜`) in the SAME sentence!
            let f = |rng: &mut Rng64| fillers[rng.usize_below(fillers.len())];
            let linked_ys = vec![
                f(&mut rng),
                f(&mut rng),
                narrators[nar_distract],
                v_buy,
                f(&mut rng),
                f(&mut rng),
                narrators[nar_i],
                v_tell,
                bridges[br_i],
                bridges[br_i],
                heroes[h1],
                actions_hero[act_h],
                heroes[h2],
                f(&mut rng),
                f(&mut rng),
            ];
            let bridge_pos_a = 8usize;
            let bridge_pos_b = 9usize;

            // Unlinked island sentence:
            // [f0, f1, nar_i, buy, f2, f3, f4, f5, f6, f7, h1, act_h, h2, f8]
            let unlinked_ys = vec![
                f(&mut rng),
                f(&mut rng),
                narrators[nar_i],
                v_buy,
                f(&mut rng),
                f(&mut rng),
                f(&mut rng),
                f(&mut rng),
                f(&mut rng),
                f(&mut rng),
                heroes[h1],
                actions_hero[act_h],
                heroes[h2],
                f(&mut rng),
            ];

            let q_hero = heroes[h1];
            let q_nar = narrators[nar_i];

            // --- C1: 2-Hop Indirect Narrator Retrieval from q_hero ONLY ---
            // Method A ("高级正则" pre-filter tokens by cos(q_hero, y_t) > 0.25 before building Z0):
            let filtered_ys: Vec<Vec64> = linked_ys
                .iter()
                .copied()
                .filter(|y| cos64(&q_hero, y) > 0.25)
                .collect();
            let z_a = build_adj(&filtered_ys);
            let hop1_a = smooth_unit64(&matvec64(&z_a, &q_hero)).0;
            let hop2_a = smooth_unit64(&matvec64(&z_a, &hop1_a)).0;
            let best_a = (0..narrators.len())
                .max_by(|&i, &j| {
                    cos64(&hop2_a, &narrators[i])
                        .partial_cmp(&cos64(&hop2_a, &narrators[j]))
                        .unwrap()
                })
                .unwrap();
            if best_a == nar_i && cos64(&hop2_a, &narrators[best_a]) > 0.15 {
                c1_method_a_ok += 1;
            }

            // Method B (Full Z0 table -> 1st hop backward `Z0 * q_hero` -> sparse re-center -> 2nd hop `Z0 * hop1` -> 3rd hop):
            let z_b = build_adj(&linked_ys);
            // Hop 1 from hero -> recalls bridge (`故事`)
            let h1_vec = smooth_unit64(&matvec64(&z_b, &q_hero)).0;
            // Sparse projection onto sentence tokens (in-table spotlight sharpening, ZERO Softmax!)
            let mut h1_sharp = [0.0; D];
            for y in &linked_ys {
                let c = cos64(&h1_vec, y) - 0.30;
                if c > 0.0 {
                    let w = c * c;
                    for k in 0..D {
                        h1_sharp[k] += w * y[k];
                    }
                }
            }
            let h1_sharp = smooth_unit64(&h1_sharp).0;
            // Hop 2 from bridge -> recalls `讲` + `nar_i`
            let h2_vec = smooth_unit64(&matvec64(&z_b, &h1_sharp)).0;
            // Hop 3 from `讲` -> sharpens `nar_i` (skipping `nar_distract`!)
            let mut h2_sharp = [0.0; D];
            for y in &linked_ys {
                let c = cos64(&h2_vec, y) - 0.25;
                if c > 0.0 {
                    let w = c * c;
                    for k in 0..D {
                        h2_sharp[k] += w * y[k];
                    }
                }
            }
            let h2_sharp = smooth_unit64(&h2_sharp).0;
            let h3_vec = smooth_unit64(&matvec64(&z_b, &h2_sharp)).0;
            // Score each narrator by max(hop2, hop3) reachability
            let best_b = (0..narrators.len())
                .max_by(|&i, &j| {
                    let si = cos64(&h2_vec, &narrators[i]).max(cos64(&h3_vec, &narrators[i]));
                    let sj = cos64(&h2_vec, &narrators[j]).max(cos64(&h3_vec, &narrators[j]));
                    si.partial_cmp(&sj).unwrap()
                })
                .unwrap();
            if best_b == nar_i {
                c1_method_b_ok += 1;
            }

            // --- C2: Multi-Query Parallel Q = [q_nar, q_hero] vs Naive Summed unit(q_nar + q_hero) ---
            // Forward readout `Z0^T * q`: for `q_nar` expect `v_tell`, for `q_hero` expect `actions_hero[act_h]`
            let out_nar = smooth_unit64(&matvec64_t(&z_b, &q_nar)).0;
            let out_hero = smooth_unit64(&matvec64_t(&z_b, &q_hero)).0;
            let nar_ok = cos64(&out_nar, &actions_nar[0]) > cos64(&out_nar, &actions_nar[1]);
            let hero_best = (0..actions_hero.len())
                .max_by(|&i, &j| {
                    cos64(&out_hero, &actions_hero[i])
                        .partial_cmp(&cos64(&out_hero, &actions_hero[j]))
                        .unwrap()
                })
                .unwrap();
            if nar_ok && hero_best == act_h {
                c2_multi_q_ok += 1;
            }
            // Naive summed query `q_sum = unit(q_nar + q_hero)` tries to retrieve both simultaneously from one readout:
            let mut q_sum = [0.0; D];
            for k in 0..D {
                q_sum[k] = q_nar[k] + q_hero[k];
            }
            let q_sum = normalize64(&q_sum);
            let out_sum = smooth_unit64(&matvec64_t(&z_b, &q_sum)).0;
            // Summed query loses attribution: check if it can cleanly rank both `v_tell` and `actions_hero[act_h]`
            // above the OTHER entity's distractor action (`v_buy` and wrong hero actions) — and distinguish which belongs to whom!
            // Specifically, check Top-1 on the 5 combined actions (impossible to answer 2 distinct questions from 1 vector!)
            let all_acts = [v_tell, v_buy, v_seal, v_defeat, v_assist];
            let sum_top1 = (0..all_acts.len())
                .max_by(|&i, &j| {
                    cos64(&out_sum, &all_acts[i])
                        .partial_cmp(&cos64(&out_sum, &all_acts[j]))
                        .unwrap()
                })
                .unwrap();
            // Even generously checking if `out_sum` gives >0.55 cosine to BOTH targets:
            if cos64(&out_sum, &v_tell) > 0.55
                && cos64(&out_sum, &actions_hero[act_h]) > 0.55
                && sum_top1 != 1
            {
                c2_sum_q_ok += 1;
            }

            // --- C3: Bidirectional Meet-in-the-Middle Bridge Discovery (真·双边夹逼交汇) ---
            let score_meet = |ys: &[Vec64], z: &[f64]| -> (usize, f64) {
                let sharpen = |v: &Vec64, tau: f64| -> Vec64 {
                    let mut out = [0.0; D];
                    for y in ys {
                        let c = cos64(v, y) - tau;
                        if c > 0.0 {
                            let w = c * c;
                            for k in 0..D {
                                out[k] += w * y[k];
                            }
                        }
                    }
                    smooth_unit64(&out).0
                };
                // Forward 1+2 hop from q_nar (`Z^T`) with sparse sharpening between hops!
                let f1 = smooth_unit64(&matvec64_t(z, &q_nar)).0;
                let f1s = sharpen(&f1, 0.30);
                let f2 = smooth_unit64(&matvec64_t(z, &f1s)).0;
                // Backward 1+2 hop from q_hero (`Z`) with sparse sharpening between hops!
                let b1 = smooth_unit64(&matvec64(z, &q_hero)).0;
                let b1s = sharpen(&b1, 0.30);
                let b2 = smooth_unit64(&matvec64(z, &b1s)).0;
                let mut best_pos = 0;
                let mut best_val = 0.0f64;
                for (pos, y) in ys.iter().enumerate() {
                    // Exclude the two seed entities themselves
                    if cos64(y, &q_nar) > 0.90 || cos64(y, &q_hero) > 0.90 {
                        continue;
                    }
                    let fwd = (cos64(&f1, y) - 0.30)
                        .max(0.0)
                        .max((cos64(&f2, y) - 0.30).max(0.0));
                    let bwd = (cos64(&b1, y) - 0.30)
                        .max(0.0)
                        .max((cos64(&b2, y) - 0.30).max(0.0));
                    // Gödel min intersection (ZERO addition!)
                    let meet = fwd.min(bwd);
                    if meet > best_val {
                        best_val = meet;
                        best_pos = pos;
                    }
                }
                (best_pos, best_val)
            };

            let (pos_l, val_l) = score_meet(&linked_ys, &z_b);
            let z_un = build_adj(&unlinked_ys);
            let (_, val_u) = score_meet(&unlinked_ys, &z_un);
            // Bridge tokens are `tell (7)` or `bridge (8, 9)`
            if (pos_l == 7 || pos_l == bridge_pos_a || pos_l == bridge_pos_b) && val_l > 0.10 {
                c3_bridge_pinpoint_ok += 1;
            }
            c3_linked_scores.push(val_l);
            c3_unlinked_scores.push(val_u);
        }

        let mean_l = c3_linked_scores.iter().sum::<f64>() / n_trials as f64;
        let mean_u = c3_unlinked_scores.iter().sum::<f64>() / n_trials as f64;
        let mut sep_ok = 0usize;
        let sep_tau = 0.25; // midpoint between linked (~0.51) and unlinked (~0.14)
        for i in 0..n_trials {
            if c3_linked_scores[i] > sep_tau && c3_unlinked_scores[i] < sep_tau {
                sep_ok += 1;
            }
        }
        println!(
            "  [C1 2-Hop Indirect Narrator from q=刘邦]  Method A (pre-filter regex): {:>3}/{} ({:>5.1}%)  vs  Method B (Full Z0 + 2-hop): {:>3}/{} ({:>5.1}%)",
            c1_method_a_ok,
            n_trials,
            100.0 * c1_method_a_ok as f64 / n_trials as f64,
            c1_method_b_ok,
            n_trials,
            100.0 * c1_method_b_ok as f64 / n_trials as f64
        );
        println!(
            "  [C2 Multi-Query Q=[q1,q2] Parallel]      Summed unit(q1+q2) >0.55 both: {:>3}/{} ({:>5.1}%)  vs  Independent Q=[q1,q2] both exact: {:>3}/{} ({:>5.1}%)",
            c2_sum_q_ok,
            n_trials,
            100.0 * c2_sum_q_ok as f64 / n_trials as f64,
            c2_multi_q_ok,
            n_trials,
            100.0 * c2_multi_q_ok as f64 / n_trials as f64
        );
        let mut auroc_num = 0.0f64;
        for &l in &c3_linked_scores {
            for &u in &c3_unlinked_scores {
                if l > u {
                    auroc_num += 1.0;
                } else if (l - u).abs() < 1e-12 {
                    auroc_num += 0.5;
                }
            }
        }
        let c3_auroc = auroc_num / (n_trials * n_trials) as f64;
        println!(
            "  [C3 Bidirectional Meet-in-Middle Bridge] Pinpoint 讲/故事: {:>3}/{} ({:>5.1}%) | Linked mean={:.3} vs Unlinked island mean={:.3} | AUROC={:.3} | Clean sep(τ={:.2}): {:>3}/{}",
            c3_bridge_pinpoint_ok,
            n_trials,
            100.0 * c3_bridge_pinpoint_ok as f64 / n_trials as f64,
            mean_l,
            mean_u,
            c3_auroc,
            sep_tau,
            sep_ok,
            n_trials
        );
        assert!(
            c1_method_b_ok >= 95 && c1_method_a_ok <= 5,
            "Expected Method B to rescue 2-hop narrator while Method A fails"
        );
        assert!(
            c2_multi_q_ok >= 95,
            "Expected multi-query Q=[q1,q2] parallel readout >= 95%"
        );
        assert!(
            c3_bridge_pinpoint_ok >= 95 && c3_auroc >= 0.90,
            "Expected bidirectional meet-in-the-middle bridge discovery to succeed (auroc={:.3})",
            c3_auroc
        );
    }

    // ------------------------------------------------------------------------
    // BENCH 4: Real Chinese `event_stories.txt` -> Unseen `event_holdout.txt`
    //          (Real Unsupervised `WholeSentenceConverter` + Multi-Query + 8×8 Crystallization)
    // ------------------------------------------------------------------------
    let train_path = "../data/event_stories.txt";
    let holdout_path = "../data/event_holdout.txt";
    if let (Ok(train_txt), Ok(hold_txt)) = (
        std::fs::read_to_string(train_path),
        std::fs::read_to_string(holdout_path),
    ) {
        let parse_stories = |txt: &str| -> Vec<(Vec<String>, usize, usize)> {
            let mut out = Vec::new();
            for line in txt.lines() {
                let l = line.trim();
                if l.is_empty() {
                    continue;
                }
                let clauses: Vec<&str> = l.split('。').filter(|s| !s.trim().is_empty()).collect();
                if clauses.len() < 4 {
                    continue;
                }
                // Pure character-level open tokenization of clause 0 (ZERO dictionary / ZERO Jieba hacks)
                let toks: Vec<String> = clauses[0].chars().map(|c| c.to_string()).collect();
                // Outcome 1 (Ceremony state): 0=结束, 1=尚未开始, 2=正在进行, 3=取消, (4=误会解开 -> skip or map)
                let cer = if l.contains("仪式结束了") {
                    Some(0usize)
                } else if l.contains("仪式尚未开始") {
                    Some(1)
                } else if l.contains("仪式正在进行") {
                    Some(2)
                } else if l.contains("仪式取消了") {
                    Some(3)
                } else {
                    None
                };
                // Outcome 2 (Roster change): 4=名册换了人, 5=名册还是原样
                let ros = if l.contains("名册换了人") {
                    Some(4usize)
                } else if l.contains("名册还是原样") {
                    Some(5)
                } else {
                    None
                };
                if let (Some(c), Some(r)) = (cer, ros) {
                    out.push((toks, c, r));
                }
            }
            out
        };

        let tr_raw = parse_stories(&train_txt);
        let ho_raw = parse_stories(&hold_txt);

        // Train unsupervised WholeSentenceConverter ONLY on train stories (0-bit frozen!)
        let mut conv = WholeSentenceConverter::new(20261221);
        let tr_clauses: Vec<Vec<usize>> = tr_raw
            .iter()
            .map(|(toks, _, _)| conv.encode_strings_mut(toks))
            .collect();
        conv.train_corpus(&tr_clauses, 18, 0.05, 0.08, 6, 0.15, 1.0);
        conv.freeze();
        assert!(conv.verify_frozen_0bit());

        // Identity-anchored dual view (Arm 4 law: keeps `没有` crisp vs `已经`) + native 1-shot OOV assimilation!
        let conv_view = conv.build_identity_anchored_view(0.60);
        let encode_clause = |toks: &[String]| -> Vec<Vec64> {
            conv_view.convert_clause_strings(toks)
        };

        let cands6 = rng.orthogonal_prototypes(6);
        let q_cer = rng.unit_vec64();
        let q_ros = rng.unit_vec64();

        let mut train_s = Vec::new();
        for (toks, c, r) in &tr_raw {
            let ys = encode_clause(toks);
            train_s.push(Sample {
                ys: ys.clone(),
                q: q_cer,
                target_idx: *c,
            });
            train_s.push(Sample {
                ys,
                q: q_ros,
                target_idx: *r,
            });
        }
        let mut hold_cer = Vec::new();
        let mut hold_ros = Vec::new();
        for (toks, c, r) in &ho_raw {
            let ys = encode_clause(toks);
            hold_cer.push(Sample {
                ys: ys.clone(),
                q: q_cer,
                target_idx: *c,
            });
            hold_ros.push(Sample {
                ys,
                q: q_ros,
                target_idx: *r,
            });
        }

        let res = run_seven_arms(
            &train_s,
            &[
                ("HoldoutCer4", &hold_cer),
                ("HoldoutRos2", &hold_ros),
            ],
            &cands6,
            30,
            0.004,
            20261221 + 99,
            false,
        );
        print_bench_table(
            &format!(
                "Bench 4: Real Chinese `event_stories` ({}) -> Strictly Unseen `event_holdout` ({} stories, 2 queries: Ceremony4 + Roster2)",
                tr_raw.len(),
                ho_raw.len()
            ),
            &["HoldoutCer4", "HoldoutRos2"],
            &res,
        );

        // Quick 8×8 crystallization check on Arm3c: compress 4096D Z2 -> 64 floats (64×) and drop Z!
        let mut cryst_model = ClampedRelay4096::new(
            20261221 + 99 + 6,
            ClampedConfig {
                unit_sphere: true,
                gate_mode: GateMode::TwoSidedSignedReLU2,
                init_tau1: 0.015,
                init_tau2: 0.015,
                tau_min: 0.003,
                tau_max: 0.12,
            },
        );
        for _ in 0..25 {
            for s in &train_s {
                let target = &cands6[s.target_idx];
                let negs: Vec<Vec64> = cands6
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != s.target_idx)
                    .map(|(_, c)| *c)
                    .collect();
                cryst_model.train_step(&s.ys, &s.q, target, &negs, 0.004, false);
            }
        }
        // Check 8×8 crystallized operator similarity: same ceremony class vs different ceremony class on unseen holdout
        let mut m8s: Vec<(usize, Vec<f64>)> = Vec::new();
        for (toks, c, _) in &ho_raw {
            let ys = encode_clause(toks);
            let cache = cryst_model.forward_table(&ys);
            let m8 = cryst_model.crystallize_8x8(&cache.z2);
            drop(cache); // Ephemeral 4096D tables dropped immediately -> 0 live floats!
            m8s.push((*c, m8));
        }
        let cos_slice = |a: &[f64], b: &[f64]| -> f64 {
            let mut dot = 0.0;
            let mut na = 0.0;
            let mut nb = 0.0;
            for i in 0..a.len() {
                dot += a[i] * b[i];
                na += a[i] * a[i];
                nb += b[i] * b[i];
            }
            if na < 1e-12 || nb < 1e-12 {
                0.0
            } else {
                dot / (na.sqrt() * nb.sqrt())
            }
        };
        let (mut same_sum, mut same_cnt, mut diff_sum, mut diff_cnt) = (0.0, 0usize, 0.0, 0usize);
        for i in 0..m8s.len() {
            for j in (i + 1)..m8s.len() {
                let sc = cos_slice(&m8s[i].1, &m8s[j].1);
                if m8s[i].0 == m8s[j].0 {
                    same_sum += sc;
                    same_cnt += 1;
                } else {
                    diff_sum += sc;
                    diff_cnt += 1;
                }
            }
        }
        println!(
            "  [8×8 Crystallization P8·Z2·Q8^T (4096 -> 64 floats = 64×, Z dropped -> 0)] Holdout same-event cos = {:+.4} vs diff-event cos = {:+.4} (margin = {:+.4})",
            same_sum / same_cnt.max(1) as f64,
            diff_sum / diff_cnt.max(1) as f64,
            same_sum / same_cnt.max(1) as f64 - diff_sum / diff_cnt.max(1) as f64
        );
    } else {
        println!("\n[Bench 4 skipped: data/event_stories.txt not found]");
    }
}
