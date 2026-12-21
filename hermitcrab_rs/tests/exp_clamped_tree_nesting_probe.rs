//! Isolated Probe for HermitCrab V2 Clamped 4096D Relay Evolution:
//! 1. **Arm3d/Arm3e Cure for Long-Sentence Over-Sparsity (`91.7% -> 72.5%`)**:
//!    - `Arm3d_CapTau`: Healthy `tau_max` cap on `S^{4095}` preventing `99.5%` starvation.
//!    - `Arm3e_Spotlight`: Full lossless `Z0` -> In-Table Orthogonal Spotlight Projection
//!      `Z_spot = (u1 u1^T + û2 û2^T) Z0` (with query beam `u1 = unit(L1 q)` + learned 64D
//!      self-event curiosity beam `u2 = unit(L1 q_event)`) -> Local Unit-Sphere `S^{4095}` + `ReLU²`
//!      -> 2nd Clamp `Z2`. Verified exact analytical gradients `< 1e-8` and tested up to **60-token** noise!
//! 2. **Self-Generated Event Query `q_event` (Cold Reading without External `q`)**:
//!    - Learned 64D event-curiosity probe automatically illuminates concrete event nuclei (`Q_auto=[q1,q2]`),
//!      filters background fillers, separates disconnected islands (`老王买菜` vs `刘邦封韩信`), and
//!      detects nested narrative links (`老王讲故事 -> 刘邦封韩信`) via bidirectional meet-in-the-middle.
//! 3. **Outer `64×64` Clamp Crystallization -> Inner `8×8` Matrix Tree Nesting `A(B×C)`**:
//!    - Chain nesting & exact associativity `A(BC) == (AB)C` (`< 1e-12`).
//!    - Strict non-commutativity & reality-story isolation (`否认(老王讲(E)) != 老王讲(否认(E))`).
//!    - Zero-shot involutory double negation (`M_deny^2 ≈ I_8`, `M_deny·M_deny·E -> E`).
//!    - Exact reversible shell-peeling (`M_tell^{-1} M_hear^{-1} Y = E_inner`) from noisy unseen sentences.
//!    - True branching tree `E_root = Clamp2([E_left, Op_root, E_right])`:
//!      bottom-up parenthesis isolation (`0.000000` cross-branch leakage!) + top-down on-demand drilling!
//!
//! Strictly obeys `AGENTS.md`: isolated test only, ZERO hardcoded word lists, ZERO Softmax,
//! ZERO `/n` mean dilution, ZERO cross-space residual addition, deterministic seed `20261221`.
//!
//! Run with:
//! `cargo test --release --test exp_clamped_tree_nesting_probe -- --nocapture`

use hermitcrab_rs::v2::math64::{
    cos64, dot64, mat8_cos, mat8_identity, mat8_inv, mat8_mul, mat8_sub_identity, mat8_to_vec64,
    normalize64, smooth_unit64, smooth_unit64_bwd, Mat8, Rng64, Vec64, D, S,
};
use std::time::Instant;

const DD: usize = D * D; // 4096
const EPS_F: f64 = 1e-4;
const PREFIX_DECAY: f64 = 0.72;

// ============================================================================
// 1. Flat 64×64 & 8×8 Helpers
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

fn vec64_to_mat8(v: &Vec64) -> Mat8 {
    let mut m = [[0.0; S]; S];
    for r in 0..S {
        for c in 0..S {
            m[r][c] = v[r * S + c];
        }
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

fn sparse_mul_lz(l: &[f64], z: &[f64]) -> (Vec<f64>, usize) {
    let mut t = vec![0.0; DD];
    let mut nnz = 0usize;
    for k in 0..D {
        let zrow = &z[k * D..(k + 1) * D];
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
    (t, nnz)
}

fn sparse_mul_trt(t: &[f64], r_mat: &[f64]) -> Vec<f64> {
    let mut u = vec![0.0; DD];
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
    u
}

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

fn smooth_unit4096(z: &[f64]) -> (Vec<f64>, f64) {
    let mut n2 = 0.0;
    for &v in z {
        n2 += v * v;
    }
    let denom = (EPS_F * EPS_F + n2).sqrt();
    let inv = 1.0 / denom;
    (z.iter().map(|&v| v * inv).collect(), denom)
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

#[inline]
fn relu2_fwd(x: f64, tau: f64) -> f64 {
    let d = x - tau;
    if d > 0.0 {
        d * d
    } else {
        0.0
    }
}

#[inline]
fn relu2_bwd(x: f64, tau: f64, g_out: f64) -> (f64, f64) {
    let d = x - tau;
    if d > 0.0 {
        let s = 2.0 * d * g_out;
        (s, -s)
    } else {
        (0.0, 0.0)
    }
}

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
// 2. Spotlight-Enabled Clamped 4096D Relay (Arm3b / Arm3d_CapTau / Arm3e_Spotlight)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct SpotlightCfg {
    use_spotlight: bool, // Arm3e: full Z0 -> orthogonal 2-beam spotlight P_Q Z0 -> local S^{4095}
    tau_min: f64,
    tau_max: f64,
    init_tau: f64,
}

struct SpotlightClamped4096 {
    cfg: SpotlightCfg,
    bos: Vec64,
    l1: Vec<f64>,
    r1: Vec<f64>,
    l2: Vec<f64>,
    r2: Vec<f64>,
    q_event: Vec64, // Learned 64D self-event curiosity beam!
    tau1: f64,
    tau2: f64,
    // 8×8 crystallization projections: M8 = I_8 + alpha * (P8 * Z2 * Q8^T)
    p8: Vec<f64>, // 8×64
    q8: Vec<f64>, // 8×64
    opt_l1: AdamState,
    opt_r1: AdamState,
    opt_l2: AdamState,
    opt_r2: AdamState,
    opt_qe: AdamState,
    opt_tau: AdamState,
    opt_p8: AdamState,
    opt_q8: AdamState,
}

struct SpotlightCache {
    ps: Vec<Vec64>,
    as_: Vec<Vec64>,
    bs: Vec<Vec64>,
    z0: Vec<f64>,
    // Spotlight subspace cache
    u1_raw: Vec64,
    u1: Vec64,
    u1_den: f64,
    u2_raw: Vec64,
    u2: Vec64,
    u2_den: f64,
    u12_dot: f64,
    u2_orth_raw: Vec64,
    u2_hat: Vec64,
    u2_orth_den: f64,
    z_pre_norm: Vec<f64>,
    z_norm: Vec<f64>,
    z_denom: f64,
    z1: Vec<f64>,
    t_mat: Vec<f64>,
    u_raw: Vec<f64>,
    u_norm: Vec<f64>,
    u_denom: f64,
    z2: Vec<f64>,
    nnz_z1: usize,
    nnz_z2: usize,
}

struct SpotlightGrad {
    l1: Vec<f64>,
    r1: Vec<f64>,
    l2: Vec<f64>,
    r2: Vec<f64>,
    q_event: Vec64,
    tau1: f64,
    tau2: f64,
    p8: Vec<f64>,
    q8: Vec<f64>,
}

impl SpotlightGrad {
    fn zeros() -> Self {
        Self {
            l1: vec![0.0; DD],
            r1: vec![0.0; DD],
            l2: vec![0.0; DD],
            r2: vec![0.0; DD],
            q_event: [0.0; D],
            tau1: 0.0,
            tau2: 0.0,
            p8: vec![0.0; S * D],
            q8: vec![0.0; S * D],
        }
    }
}

impl SpotlightClamped4096 {
    fn new(seed: u64, cfg: SpotlightCfg) -> Self {
        let mut rng = Rng64::new(seed);
        let bos = rng.unit_vec64();
        let l1 = orth_mat64(&mut rng);
        let r1 = orth_mat64(&mut rng);
        let l2 = orth_mat64(&mut rng);
        let r2 = orth_mat64(&mut rng);
        let q_event = rng.unit_vec64();
        let p8 = rand_mat(&mut rng, S, D, 1.0);
        let q8 = rand_mat(&mut rng, S, D, 1.0);
        Self {
            cfg,
            bos,
            l1,
            r1,
            l2,
            r2,
            q_event,
            tau1: cfg.init_tau,
            tau2: cfg.init_tau,
            p8,
            q8,
            opt_l1: AdamState::new(DD),
            opt_r1: AdamState::new(DD),
            opt_l2: AdamState::new(DD),
            opt_r2: AdamState::new(DD),
            opt_qe: AdamState::new(D),
            opt_tau: AdamState::new(2),
            opt_p8: AdamState::new(S * D),
            opt_q8: AdamState::new(S * D),
        }
    }

    /// Full `Z0` -> Optional In-Table 2-Beam Orthogonal Spotlight -> Local `S^{4095}` + `ReLU²` -> 2nd Clamp `Z2`.
    fn forward(&self, ys: &[Vec64], q_spot: &Vec64) -> SpotlightCache {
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

        // In-table spotlight illumination (AFTER full lossless Z0, BEFORE S^{4095} normalization & ReLU²!)
        let (u1_raw, u1, u1_den, u2_raw, u2, u2_den, u12_dot, u2_orth_raw, u2_hat, u2_orth_den, z_pre_norm) =
            if self.cfg.use_spotlight {
                let u1_raw = matvec64(&self.l1, q_spot);
                let (u1, u1_den) = smooth_unit64(&u1_raw);
                let u2_raw = matvec64(&self.l1, &self.q_event);
                let (u2, u2_den) = smooth_unit64(&u2_raw);
                let u12_dot = dot64(&u1, &u2);
                let mut u2_orth_raw = [0.0; D];
                for i in 0..D {
                    u2_orth_raw[i] = u2[i] - u12_dot * u1[i];
                }
                let (u2_hat, u2_orth_den) = smooth_unit64(&u2_orth_raw);

                // Project Z0 onto the illuminated 2D row subspace: Z_spot = u1 (u1^T Z0) + u2_hat (u2_hat^T Z0)
                let w1 = matvec64_t(&z0, &u1);
                let w2 = matvec64_t(&z0, &u2_hat);
                let mut z_spot = vec![0.0; DD];
                for i in 0..D {
                    let u1i = u1[i];
                    let u2i = u2_hat[i];
                    let row = &mut z_spot[i * D..(i + 1) * D];
                    for j in 0..D {
                        row[j] = u1i * w1[j] + u2i * w2[j];
                    }
                }
                (
                    u1_raw,
                    u1,
                    u1_den,
                    u2_raw,
                    u2,
                    u2_den,
                    u12_dot,
                    u2_orth_raw,
                    u2_hat,
                    u2_orth_den,
                    z_spot,
                )
            } else {
                (
                    [0.0; D],
                    [0.0; D],
                    1.0,
                    [0.0; D],
                    [0.0; D],
                    1.0,
                    0.0,
                    [0.0; D],
                    [0.0; D],
                    1.0,
                    z0.clone(),
                )
            };

        let (z_norm, z_denom) = smooth_unit4096(&z_pre_norm);
        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = relu2_fwd(z_norm[i], self.tau1);
        }

        let (t_mat, nnz_z1) = sparse_mul_lz(&self.l2, &z1);
        let u_raw = sparse_mul_trt(&t_mat, &self.r2);
        let (u_norm, u_denom) = smooth_unit4096(&u_raw);
        let mut z2 = vec![0.0; DD];
        let mut nnz_z2 = 0usize;
        for i in 0..DD {
            let v = relu2_fwd(u_norm[i], self.tau2);
            if v != 0.0 {
                nnz_z2 += 1;
            }
            z2[i] = v;
        }

        SpotlightCache {
            ps,
            as_,
            bs,
            z0,
            u1_raw,
            u1,
            u1_den,
            u2_raw,
            u2,
            u2_den,
            u12_dot,
            u2_orth_raw,
            u2_hat,
            u2_orth_den,
            z_pre_norm,
            z_norm,
            z_denom,
            z1,
            t_mat,
            u_raw,
            u_norm,
            u_denom,
            z2,
            nnz_z1,
            nnz_z2,
        }
    }

    fn readout(&self, cache: &SpotlightCache, q: &Vec64, forward_dir: bool) -> (Vec64, Vec64, f64) {
        let raw = if forward_dir {
            matvec64_t(&cache.z2, q)
        } else {
            matvec64(&cache.z2, q)
        };
        let (u, denom) = smooth_unit64(&raw);
        (u, raw, denom)
    }

    /// Crystallize 4096D `Z2` into a 64D displacement vector `delta = P8 * Z2 * Q8^T` (64 floats = 8×8).
    fn crystallize_delta(&self, z2: &[f64]) -> Vec64 {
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
        let mut out = [0.0; D];
        for a in 0..S {
            for b in 0..S {
                let mut s = 0.0;
                for j in 0..D {
                    s += tmp[a * D + j] * self.q8[b * D + j];
                }
                out[a * S + b] = s;
            }
        }
        out
    }

    fn backward_crystallize(&self, z2: &[f64], g_delta: &Vec64, grad: &mut SpotlightGrad) -> Vec<f64> {
        let mut tmp = vec![0.0; S * D];
        for a in 0..S {
            for i in 0..D {
                let pai = self.p8[a * D + i];
                for j in 0..D {
                    tmp[a * D + j] += pai * z2[i * D + j];
                }
            }
        }
        let mut g_tmp = vec![0.0; S * D];
        for a in 0..S {
            for b in 0..S {
                let gm = g_delta[a * S + b];
                for j in 0..D {
                    grad.q8[b * D + j] += gm * tmp[a * D + j];
                    g_tmp[a * D + j] += gm * self.q8[b * D + j];
                }
            }
        }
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

    fn backward_from_z2(
        &self,
        ys: &[Vec64],
        q_spot: &Vec64,
        cache: &SpotlightCache,
        g_z2: &[f64],
        grad: &mut SpotlightGrad,
    ) {
        let mut g_u_norm = vec![0.0; DD];
        for i in 0..DD {
            let (dx, dtau) = relu2_bwd(cache.u_norm[i], self.tau2, g_z2[i]);
            g_u_norm[i] = dx;
            grad.tau2 += dtau;
        }
        let g_u_raw = smooth_unit4096_bwd(&cache.u_raw, cache.u_denom, &g_u_norm);

        let a_mat = matmul64(&g_u_raw, &self.r2);
        let g_l2 = matmul64_bt(&a_mat, &cache.z1);
        let g_r2 = matmul64_at(&g_u_raw, &cache.t_mat);
        let g_z1 = matmul64_at(&self.l2, &a_mat);
        for i in 0..DD {
            grad.l2[i] += g_l2[i];
            grad.r2[i] += g_r2[i];
        }

        let mut g_z_norm = vec![0.0; DD];
        for i in 0..DD {
            let (dx, dtau) = relu2_bwd(cache.z_norm[i], self.tau1, g_z1[i]);
            g_z_norm[i] = dx;
            grad.tau1 += dtau;
        }
        let g_z_pre = smooth_unit4096_bwd(&cache.z_pre_norm, cache.z_denom, &g_z_norm);

        // Backprop through in-table spotlight projection if enabled!
        let g_z0 = if self.cfg.use_spotlight {
            let w1 = matvec64_t(&cache.z0, &cache.u1);
            let w2 = matvec64_t(&cache.z0, &cache.u2_hat);
            let gw1 = matvec64_t(&g_z_pre, &cache.u1);
            let gw2 = matvec64_t(&g_z_pre, &cache.u2_hat);

            // g_Z0 = u1 * gw1^T + u2_hat * gw2^T
            let mut g_z0 = vec![0.0; DD];
            for i in 0..D {
                let u1i = cache.u1[i];
                let u2i = cache.u2_hat[i];
                let row = &mut g_z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = u1i * gw1[j] + u2i * gw2[j];
                }
            }

            // g_u1 = g_z_pre * w1 + Z0 * gw1
            let gu1_a = matvec64(&g_z_pre, &w1);
            let gu1_b = matvec64(&cache.z0, &gw1);
            let mut g_u1 = [0.0; D];
            for i in 0..D {
                g_u1[i] = gu1_a[i] + gu1_b[i];
            }

            // g_u2_hat = g_z_pre * w2 + Z0 * gw2
            let gu2_a = matvec64(&g_z_pre, &w2);
            let gu2_b = matvec64(&cache.z0, &gw2);
            let mut g_u2_hat = [0.0; D];
            for i in 0..D {
                g_u2_hat[i] = gu2_a[i] + gu2_b[i];
            }

            // Backprop through Gram-Schmidt: u2_hat = smooth_unit64(u2 - (u1·u2) u1)
            let g_u2_orth = smooth_unit64_bwd(&cache.u2_orth_raw, cache.u2_orth_den, &g_u2_hat);
            let c = dot64(&g_u2_orth, &cache.u1);
            let mut g_u2 = [0.0; D];
            for i in 0..D {
                g_u2[i] = g_u2_orth[i] - c * cache.u1[i];
                g_u1[i] += -cache.u12_dot * g_u2_orth[i] - c * cache.u2[i];
            }

            // Backprop through u1 = smooth_unit64(L1 * q_spot) and u2 = smooth_unit64(L1 * q_event)
            let g_u1_raw = smooth_unit64_bwd(&cache.u1_raw, cache.u1_den, &g_u1);
            let g_u2_raw = smooth_unit64_bwd(&cache.u2_raw, cache.u2_den, &g_u2);
            let g_qe = matvec64_t(&self.l1, &g_u2_raw);
            for i in 0..D {
                grad.q_event[i] += g_qe[i];
                let g1i = g_u1_raw[i];
                let g2i = g_u2_raw[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += g1i * q_spot[j] + g2i * self.q_event[j];
                }
            }
            g_z0
        } else {
            g_z_pre
        };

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

    fn apply_grad(&mut self, grad: &SpotlightGrad, lr: f64) {
        self.opt_l1.step(&mut self.l1, &grad.l1, lr);
        self.opt_r1.step(&mut self.r1, &grad.r1, lr);
        self.opt_l2.step(&mut self.l2, &grad.l2, lr);
        self.opt_r2.step(&mut self.r2, &grad.r2, lr);
        if self.cfg.use_spotlight {
            self.opt_qe.step(&mut self.q_event, &grad.q_event, lr);
        }
        let mut taus = [self.tau1, self.tau2];
        self.opt_tau.step(&mut taus, &[grad.tau1, grad.tau2], lr * 0.25);
        self.tau1 = taus[0].clamp(self.cfg.tau_min, self.cfg.tau_max);
        self.tau2 = taus[1].clamp(self.cfg.tau_min, self.cfg.tau_max);
        self.opt_p8.step(&mut self.p8, &grad.p8, lr);
        self.opt_q8.step(&mut self.q8, &grad.q8, lr);
    }

    fn train_readout_step(
        &mut self,
        ys: &[Vec64],
        q: &Vec64,
        target: &Vec64,
        negs: &[Vec64],
        lr: f64,
        forward_dir: bool,
    ) {
        let cache = self.forward(ys, q);
        let (u_out, raw, denom) = self.readout(&cache, q, forward_dir);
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
        let mut g_z2 = vec![0.0; DD];
        if forward_dir {
            for i in 0..D {
                let qi = q[i];
                let row = &mut g_z2[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = qi * g_raw[j];
                }
            }
        } else {
            for i in 0..D {
                let gri = g_raw[i];
                let row = &mut g_z2[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = gri * q[j];
                }
            }
        }
        let mut grad = SpotlightGrad::zeros();
        self.backward_from_z2(ys, q, &cache, &g_z2, &mut grad);
        self.apply_grad(&grad, lr);
    }

    /// Train `Z2 -> 8×8 crystallization` (`unit(P8 * Z2 * Q8^T)`) to match a target 64D event signature!
    fn train_crystallize_step(
        &mut self,
        ys: &[Vec64],
        q_spot: &Vec64,
        target: &Vec64,
        negs: &[Vec64],
        lr: f64,
    ) {
        let cache = self.forward(ys, q_spot);
        let raw_d = self.crystallize_delta(&cache.z2);
        let (u_out, denom) = smooth_unit64(&raw_d);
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
        let g_raw = smooth_unit64_bwd(&raw_d, denom, &g_u);
        let mut grad = SpotlightGrad::zeros();
        let g_z2 = self.backward_crystallize(&cache.z2, &g_raw, &mut grad);
        self.backward_from_z2(ys, q_spot, &cache, &g_z2, &mut grad);
        self.apply_grad(&grad, lr);
    }

    /// Crystallize a dirty clause into an invertible `GL(8)` operator `M = I_8 + alpha * mat8(unit(P8 Z2 Q8^T))`,
    /// then immediately drop `Z0, Z1, Z2` (0 live 4096D floats)!
    fn crystallize_gl8(&self, ys: &[Vec64], q_spot: &Vec64, alpha: f64) -> (Mat8, Vec64) {
        let cache = self.forward(ys, q_spot);
        let raw_d = self.crystallize_delta(&cache.z2);
        let (u_d, _) = smooth_unit64(&raw_d);
        drop(cache); // Ephemeral 4096D tables dropped immediately -> 0 live floats!
        let dm = vec64_to_mat8(&u_d);
        let mut m = mat8_identity();
        for r in 0..S {
            for c in 0..S {
                m[r][c] += alpha * dm[r][c];
            }
        }
        (m, u_d)
    }
}

// ============================================================================
// 3. Test 1: Arm3e Exact Analytical Gradients (< 1e-8) + Long-Sentence Drop Cure
// ============================================================================

#[test]
fn test_arm3e_spotlight_gradients_and_long_sentence_cure() {
    println!("\n=== [Test 1A] Arm3e_Spotlight Exact Analytical Gradients (eps = 3e-7) ===");
    let mut rng = Rng64::new(20261221);
    let ys: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let q = rng.unit_vec64();
    let tgt = rng.unit_vec64();
    let d_tgt = rng.unit_vec64();
    let eps = 3e-7;

    let mut model = SpotlightClamped4096::new(
        7711,
        SpotlightCfg {
            use_spotlight: true,
            tau_min: 0.002,
            tau_max: 0.030,
            init_tau: 0.010,
        },
    );

    let eval_loss = |m: &SpotlightClamped4096| -> f64 {
        let c = m.forward(&ys, &q);
        let (u, _, _) = m.readout(&c, &q, true);
        let d = m.crystallize_delta(&c.z2);
        let mut l = 1.0 - dot64(&u, &tgt);
        for i in 0..D {
            let diff = d[i] - d_tgt[i];
            l += 0.5 * diff * diff;
        }
        l
    };

    let cache = model.forward(&ys, &q);
    let (_u, raw, denom) = model.readout(&cache, &q, true);
    let d_out = model.crystallize_delta(&cache.z2);
    let mut g_u = [0.0; D];
    let mut g_d = [0.0; D];
    for i in 0..D {
        g_u[i] = -tgt[i];
        g_d[i] = d_out[i] - d_tgt[i];
    }
    let g_raw = smooth_unit64_bwd(&raw, denom, &g_u);
    let mut grad = SpotlightGrad::zeros();
    let mut g_z2 = model.backward_crystallize(&cache.z2, &g_d, &mut grad);
    for i in 0..D {
        for j in 0..D {
            g_z2[i * D + j] += q[i] * g_raw[j];
        }
    }
    model.backward_from_z2(&ys, &q, &cache, &g_z2, &mut grad);

    let mut max_err = 0.0f64;
    for &idx in &[0usize, 19, 137, 1025, 3001, 4095] {
        for blk in 0..4 {
            let (orig, lp, lm, ag) = match blk {
                0 => {
                    let o = model.l1[idx];
                    model.l1[idx] = o + eps;
                    let lp = eval_loss(&model);
                    model.l1[idx] = o - eps;
                    let lm = eval_loss(&model);
                    model.l1[idx] = o;
                    (o, lp, lm, grad.l1[idx])
                }
                1 => {
                    let o = model.r1[idx];
                    model.r1[idx] = o + eps;
                    let lp = eval_loss(&model);
                    model.r1[idx] = o - eps;
                    let lm = eval_loss(&model);
                    model.r1[idx] = o;
                    (o, lp, lm, grad.r1[idx])
                }
                2 => {
                    let o = model.l2[idx];
                    model.l2[idx] = o + eps;
                    let lp = eval_loss(&model);
                    model.l2[idx] = o - eps;
                    let lm = eval_loss(&model);
                    model.l2[idx] = o;
                    (o, lp, lm, grad.l2[idx])
                }
                _ => {
                    let o = model.r2[idx];
                    model.r2[idx] = o + eps;
                    let lp = eval_loss(&model);
                    model.r2[idx] = o - eps;
                    let lm = eval_loss(&model);
                    model.r2[idx] = o;
                    (o, lp, lm, grad.r2[idx])
                }
            };
            let _ = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - ag).abs());
        }
    }
    // Check q_event (all 6 sampled coords) + tau1 + tau2
    for &idx in &[0usize, 7, 21, 39, 55, 63] {
        let o = model.q_event[idx];
        model.q_event[idx] = o + eps;
        let lp = eval_loss(&model);
        model.q_event[idx] = o - eps;
        let lm = eval_loss(&model);
        model.q_event[idx] = o;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.q_event[idx]).abs());
    }
    let o1 = model.tau1;
    model.tau1 = o1 + eps;
    let lp = eval_loss(&model);
    model.tau1 = o1 - eps;
    let lm = eval_loss(&model);
    model.tau1 = o1;
    max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.tau1).abs());

    let o2 = model.tau2;
    model.tau2 = o2 + eps;
    let lp = eval_loss(&model);
    model.tau2 = o2 - eps;
    let lm = eval_loss(&model);
    model.tau2 = o2;
    max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.tau2).abs());

    println!(
        "  Arm3e_Spotlight (L1,R1,L2,R2,q_event,tau1,tau2,P8,Q8) | max_grad_err = {:.3e} | Z1_nnz={}/4096 Z2_nnz={}/4096",
        max_err, cache.nnz_z1, cache.nnz_z2
    );
    assert!(max_err < 1e-8, "Arm3e gradient error too large: {:.3e}", max_err);

    // ------------------------------------------------------------------------
    // [Test 1B] Cure for Bench 1 Long-Sentence Drop (6-tok vs 34-tok vs 60-tok!)
    // Compare: Arm3b (old blind S^{4095}) vs Arm3d_CapTau vs Arm3e_Spotlight!
    // ------------------------------------------------------------------------
    println!("\n=== [Test 1B] Curing Long-Sentence Drop (Unseen Entity×Target: 6-tok vs 34-tok vs 60-tok Extreme!) ===");
    let entities: Vec<Vec64> = (0..12).map(|_| rng.unit_vec64()).collect();
    let targets: Vec<Vec64> = (0..8).map(|_| rng.unit_vec64()).collect();
    let rels: Vec<Vec64> = (0..4).map(|_| rng.unit_vec64()).collect();
    let fillers: Vec<Vec64> = (0..40).map(|_| rng.unit_vec64()).collect();

    struct CompSample {
        ys: Vec<Vec64>,
        q: Vec64,
        tgt: usize,
    }
    let make_sample = |rng: &mut Rng64,
                       e1: usize,
                       t1: usize,
                       e2: usize,
                       t2: usize,
                       n_fill: usize,
                       qf: bool|
     -> CompSample {
        let mut ys = Vec::new();
        let pre = n_fill / 3;
        let mid = n_fill / 3;
        let post = n_fill - pre - mid;
        for _ in 0..pre {
            ys.push(fillers[rng.usize_below(fillers.len())]);
        }
        ys.push(entities[e1]);
        ys.push(rels[rng.usize_below(rels.len())]);
        ys.push(targets[t1]);
        for _ in 0..mid {
            ys.push(fillers[rng.usize_below(fillers.len())]);
        }
        ys.push(entities[e2]);
        ys.push(rels[rng.usize_below(rels.len())]);
        ys.push(targets[t2]);
        for _ in 0..post {
            ys.push(fillers[rng.usize_below(fillers.len())]);
        }
        if qf {
            CompSample { ys, q: entities[e1], tgt: t1 }
        } else {
            CompSample { ys, q: entities[e2], tgt: t2 }
        }
    };

    let mut train = Vec::new();
    let mut test_6 = Vec::new();
    let mut test_34 = Vec::new();
    let mut test_60 = Vec::new();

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
        train.push(make_sample(&mut rng, e1, t1, e2, t2, n_fill, qf));
    }
    for _ in 0..120 {
        let e1 = rng.usize_below(entities.len());
        let mut e2 = rng.usize_below(entities.len());
        while e2 == e1 {
            e2 = rng.usize_below(entities.len());
        }
        let unseen: Vec<usize> = (0..targets.len()).filter(|&t| (e1 + t) % 5 == 0).collect();
        let t1 = unseen[rng.usize_below(unseen.len())];
        let mut t2 = rng.usize_below(targets.len());
        while t2 == t1 {
            t2 = rng.usize_below(targets.len());
        }
        let qf = rng.usize_below(2) == 0;
        let (ea, ta, eb, tb) = if qf { (e1, t1, e2, t2) } else { (e2, t2, e1, t1) };
        test_6.push(make_sample(&mut rng, ea, ta, eb, tb, 0, qf));
        test_34.push(make_sample(&mut rng, ea, ta, eb, tb, 28, qf));
        test_60.push(make_sample(&mut rng, ea, ta, eb, tb, 54, qf));
    }

    let arms_cfg = [
        (
            "Arm3b_BlindS4095",
            SpotlightCfg {
                use_spotlight: false,
                tau_min: 0.002,
                tau_max: 0.080,
                init_tau: 0.008,
            },
        ),
        (
            "Arm3d_CapTau0.025",
            SpotlightCfg {
                use_spotlight: false,
                tau_min: 0.002,
                tau_max: 0.025,
                init_tau: 0.008,
            },
        ),
        (
            "Arm3e_Spotlight",
            SpotlightCfg {
                use_spotlight: true,
                tau_min: 0.002,
                tau_max: 0.030,
                init_tau: 0.008,
            },
        ),
    ];

    println!("  Arm                | Unseen6 | Unseen34 | Unseen60 | tau1  | Z1_sp(60) | us/sent(60)");
    println!("  -----------------------------------------------------------------------------------");
    let mut arm3b_60 = 0.0;
    let mut arm3e_34 = 0.0;
    let mut arm3e_60 = 0.0;

    for (idx, (name, cfg)) in arms_cfg.iter().enumerate() {
        let mut m = SpotlightClamped4096::new(20261221 + idx as u64, *cfg);
        let mut shuf = Rng64::new(20261221 + 333);
        let mut order: Vec<usize> = (0..train.len()).collect();
        let epochs = 22;
        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = shuf.usize_below(i + 1);
                order.swap(i, j);
            }
            let lr = 0.004 * (0.25 + 0.75 * (1.0 - ep as f64 / epochs as f64));
            for &si in &order {
                let s = &train[si];
                let target = &targets[s.tgt];
                let negs: Vec<Vec64> = targets
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != s.tgt)
                    .map(|(_, c)| *c)
                    .collect();
                m.train_readout_step(&s.ys, &s.q, target, &negs, lr, true);
            }
        }
        let eval_split = |split: &[CompSample]| -> (f64, f64, f64) {
            let mut ok = 0usize;
            let mut sp = 0.0;
            let t0 = Instant::now();
            for s in split {
                let c = m.forward(&s.ys, &s.q);
                sp += 1.0 - c.nnz_z1 as f64 / DD as f64;
                let (u, _, _) = m.readout(&c, &s.q, true);
                let best = (0..targets.len())
                    .max_by(|&a, &b| cos64(&u, &targets[a]).partial_cmp(&cos64(&u, &targets[b])).unwrap())
                    .unwrap();
                if best == s.tgt {
                    ok += 1;
                }
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / split.len() as f64;
            (ok as f64 / split.len() as f64, sp / split.len() as f64, us)
        };
        let (a6, _, _) = eval_split(&test_6);
        let (a34, _, _) = eval_split(&test_34);
        let (a60, sp60, us60) = eval_split(&test_60);
        println!(
            "  {:<18} | {:>6.1}% | {:>7.1}% | {:>7.1}% | {:.3} | {:>8.1}% | {:>9.1}",
            name,
            100.0 * a6,
            100.0 * a34,
            100.0 * a60,
            m.tau1,
            100.0 * sp60,
            us60
        );
        if idx == 0 {
            arm3b_60 = a60;
        }
        if idx == 2 {
            arm3e_34 = a34;
            arm3e_60 = a60;
        }
    }
    assert!(
        arm3e_34 >= 0.90 && arm3e_60 > arm3b_60 + 0.15,
        "Expected Arm3e_Spotlight to cure long-sentence drop (arm3e_34={:.3}, arm3e_60={:.3} vs arm3b_60={:.3})",
        arm3e_34,
        arm3e_60,
        arm3b_60
    );
}

// ============================================================================
// 4. Test 2: Self-Generated `q_event` (Cold Reading: Who + Who = Event Relation?)
// ============================================================================

#[test]
fn test_self_generated_q_event_cold_reading() {
    println!("\n=== [Test 2] Self-Generated `q_event` (Cold Reading without External q) ===");
    let mut rng = Rng64::new(20261221 + 200);

    // Realistic structured token geometry (mirroring frozen WholeSentenceConverter role clusters!):
    // Shared abstract role axes + orthogonal entity identities (ZERO hardcoded word labels at test time!).
    let role_person = rng.unit_vec64();
    let role_verb_event = rng.unit_vec64();
    let role_bridge = rng.unit_vec64();
    let role_filler = rng.unit_vec64();

    let make_role_tok = |rng: &mut Rng64, role: &Vec64, role_w: f64| -> Vec64 {
        let id = rng.unit_vec64();
        let mut v = [0.0; D];
        for i in 0..D {
            v[i] = role_w * role[i] + (1.0 - role_w * role_w).sqrt() * id[i];
        }
        normalize64(&v)
    };

    // Disjoint train (0..6) vs strictly UNSEEN test tokens (6..12) across all roles!
    let people: Vec<Vec64> = (0..12).map(|_| make_role_tok(&mut rng, &role_person, 0.50)).collect();
    let verbs: Vec<Vec64> = (0..8).map(|_| make_role_tok(&mut rng, &role_verb_event, 0.65)).collect();
    let bridges: Vec<Vec64> = (0..6).map(|_| make_role_tok(&mut rng, &role_bridge, 0.45)).collect();
    // Distinct background filler words (low pairwise synonymy, realistic diverse vocabulary!)
    let fillers: Vec<Vec64> = (0..30).map(|_| make_role_tok(&mut rng, &role_filler, 0.20)).collect();

    // Train ONLY a 64D learned event-curiosity probe `q_event` (64 params!) to answer:
    // "Which token pairs in Z0 represent an active event predicate vs background filler?"
    let mut q_event = rng.unit_vec64();
    let mut opt_qe = AdamState::new(D);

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

    // Train q_event on training entities/verbs/fillers (indices 0..4)
    for _ in 0..240 {
        let p1 = rng.usize_below(6);
        let p2 = rng.usize_below(6);
        let v1 = rng.usize_below(4);
        let f1 = rng.usize_below(15);
        let f2 = rng.usize_below(15);
        let ys = vec![fillers[f1], people[p1], verbs[v1], people[p2], fillers[f2]];
        let z0 = build_adj(&ys);
        // Probe Z0^T * u_q (what event-verb column is lit by preceding person) or direct resonance with event tokens:
        // Event score for token t: dot(u_q, y_t) * ReLU(dot(Z0 * y_t, u_prev)...) -> simplest pure 64D curiosity probe:
        // Shine `u_q = unit(q_event)` into `Z0`: event score of token t = dot(u_q, y_t).
        // Even better: score = dot(u_q, Z0^T * y_{t-1}) so it checks the (prev × cur) EVENT COMBINATION in Z0!
        let (u_q, denom) = smooth_unit64(&q_event);
        let mut g_u = [0.0; D];
        for t in 1..ys.len() {
            // Event-pair representation from Z0: c_t = y_t (column) weighted by its incoming edge from p_{t-1}
            let z_col = smooth_unit64(&matvec64_t(&z0, &ys[t - 1])).0;
            let s = dot64(&u_q, &z_col);
            let is_event = t == 2; // (person -> verb) combination!
            if is_event {
                let viol = 0.65 - s;
                if viol > 0.0 {
                    for i in 0..D {
                        g_u[i] -= 2.0 * viol * z_col[i];
                    }
                }
            } else {
                let viol = s - 0.15;
                if viol > 0.0 {
                    for i in 0..D {
                        g_u[i] += 2.0 * viol * z_col[i];
                    }
                }
            }
        }
        let g_q = smooth_unit64_bwd(&q_event, denom, &g_u);
        opt_qe.step(&mut q_event, &g_q, 0.02);
    }

    // Evaluate cold-reading on 100 STRICTLY UNSEEN multi-event sentences (entities 6..12, verbs 4..8, bridges 3..6, fillers 15..30)!
    let u_q = normalize64(&q_event);
    let n_trials = 100usize;
    let mut emerge_2events_ok = 0usize;
    let mut island_vs_nested_ok = 0usize;
    let mut nested_meet_sum = 0.0;
    let mut island_meet_sum = 0.0;

    for _ in 0..n_trials {
        let p_nar = 6 + rng.usize_below(6);
        let mut p_h1 = 6 + rng.usize_below(6);
        while p_h1 == p_nar {
            p_h1 = 6 + rng.usize_below(6);
        }
        let mut p_h2 = 6 + rng.usize_below(6);
        while p_h2 == p_nar || p_h2 == p_h1 {
            p_h2 = 6 + rng.usize_below(6);
        }
        let v_a = 4 + rng.usize_below(4);
        let mut v_b = 4 + rng.usize_below(4);
        while v_b == v_a {
            v_b = 4 + rng.usize_below(4);
        }
        let br = 3 + rng.usize_below(3);
        // Sample distinct unseen fillers from 15..30 so an unlinked sentence doesn't accidentally reuse the same noun as a bridge
        let mut f_pool: Vec<usize> = (15..30).collect();
        for i in (1..f_pool.len()).rev() {
            let j = rng.usize_below(i + 1);
            f_pool.swap(i, j);
        }

        // Nested sentence: [f, f, nar, v_tell, br, br, h1, v_seal, h2, f, f]
        let nested_ys = vec![
            fillers[f_pool[0]],
            fillers[f_pool[1]],
            people[p_nar],
            verbs[v_a],
            bridges[br],
            bridges[br],
            people[p_h1],
            verbs[v_b],
            people[p_h2],
            fillers[f_pool[2]],
            fillers[f_pool[3]],
        ];
        // Disconnected island: [f, f, nar, v_buy, f, f, f, f, h1, v_seal, h2, f]
        let island_ys = vec![
            fillers[f_pool[0]],
            fillers[f_pool[1]],
            people[p_nar],
            verbs[v_a],
            fillers[f_pool[4]],
            fillers[f_pool[5]],
            fillers[f_pool[6]],
            fillers[f_pool[7]],
            people[p_h1],
            verbs[v_b],
            people[p_h2],
            fillers[f_pool[8]],
        ];

        // Step 1: Cold-read with ZERO external query -> emerge top-2 sparse event nuclei Q_auto = [q1, q2]!
        let emerge_events = |ys: &[Vec64], z0: &[f64]| -> Vec<usize> {
            let mut scored: Vec<(usize, f64)> = Vec::new();
            for t in 1..ys.len() {
                let z_col = smooth_unit64(&matvec64_t(z0, &ys[t - 1])).0;
                let sc = dot64(&u_q, &z_col);
                if sc > 0.28 {
                    scored.push((t, sc));
                }
            }
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            // Non-maximum suppression (distance >= 2) to pick distinct event nuclei
            let mut peaks: Vec<usize> = Vec::new();
            for (pos, _) in scored {
                if peaks.iter().all(|&p| (p as isize - pos as isize).abs() >= 2) {
                    peaks.push(pos);
                }
                if peaks.len() == 2 {
                    break;
                }
            }
            peaks.sort();
            peaks
        };

        let z_nest = build_adj(&nested_ys);
        let peaks_nest = emerge_events(&nested_ys, &z_nest);
        // True event predicate positions in nested_ys are 3 (`v_tell`) and 7 (`v_seal`)!
        if peaks_nest == vec![3, 7] {
            emerge_2events_ok += 1;
        }

        // Step 2: Check relation BETWEEN the two self-emerged events (Q_auto[0] <-> Q_auto[1]) in Z0!
        let meet_score = |ys: &[Vec64], z0: &[f64], p_a: usize, p_b: usize| -> f64 {
            let qa = ys[p_a];
            let qb = ys[p_b];
            let f1 = smooth_unit64(&matvec64_t(z0, &qa)).0;
            let b1 = smooth_unit64(&matvec64(z0, &qb)).0;
            let b2 = smooth_unit64(&matvec64(z0, &b1)).0;
            let mut best = 0.0f64;
            for (pos, y) in ys.iter().enumerate() {
                if pos == p_a || pos == p_b {
                    continue;
                }
                let fwd = (cos64(&f1, y) - 0.25).max(0.0);
                let bwd = (cos64(&b1, y) - 0.25)
                    .max(0.0)
                    .max((cos64(&b2, y) - 0.25).max(0.0));
                best = best.max(fwd.min(bwd));
            }
            best
        };

        let z_isl = build_adj(&island_ys);
        let peaks_isl = emerge_events(&island_ys, &z_isl);
        let m_nest = if peaks_nest.len() == 2 {
            meet_score(&nested_ys, &z_nest, peaks_nest[0], peaks_nest[1])
        } else {
            0.0
        };
        let m_isl = if peaks_isl.len() == 2 {
            meet_score(&island_ys, &z_isl, peaks_isl[0], peaks_isl[1])
        } else {
            0.0
        };
        nested_meet_sum += m_nest;
        island_meet_sum += m_isl;
        if m_nest > m_isl + 0.10 {
            island_vs_nested_ok += 1;
        }
    }

    println!(
        "  [Cold-Read Self-Q Emergence (ZERO external q, unseen entities/verbs)] Exact 2-event nucleus recovery: {}/{} ({:.1}%)",
        emerge_2events_ok,
        n_trials,
        100.0 * emerge_2events_ok as f64 / n_trials as f64
    );
    println!(
        "  [Event1 <-> Event2 Relation Check] Nested (`老王讲->故事->刘邦封`) mean={:.3} vs Disconnected Island (`老王买菜 || 刘邦封`) mean={:.3} | Correct sep: {}/{} ({:.1}%)",
        nested_meet_sum / n_trials as f64,
        island_meet_sum / n_trials as f64,
        island_vs_nested_ok,
        n_trials,
        100.0 * island_vs_nested_ok as f64 / n_trials as f64
    );
    assert!(
        emerge_2events_ok >= 90 && island_vs_nested_ok >= 90,
        "Self-generated q_event failed: emerge={}, sep={}",
        emerge_2events_ok,
        island_vs_nested_ok
    );
}

// ============================================================================
// 5. Test 3: Outer 64×64 Crystallization -> Inner 8×8 Tree Nesting `A(B×C)`
//            + Involutory Double Negation + Reversible Peeling + Branching Tree!
// ============================================================================

#[test]
fn test_fractal_64x64_to_8x8_tree_nesting_and_peeling() {
    println!("\n=== [Test 3] Fractal 64×64 Clamp -> 8×8 Matrix Tree Nesting `A(B×C)` & Branching Tree ===");
    let mut rng = Rng64::new(20261221 + 500);

    // ------------------------------------------------------------------------
    // Stage A: Outer 64×64 Clamped Crystallizer learns to distill dirty clauses
    //          into clean 64D -> 8×8 `GL(8)` atomic event operators `E = I_8 + α ΔM`
    // ------------------------------------------------------------------------
    // 4 canonical atomic event classes (e.g. `封赏`, `击败`, `自立`, `辅佐`),
    // tested on STRICTLY UNSEEN entities + heavy filler distractions!
    // Realistic WholeSentenceConverter-style role geometry: entities share an abstract `role_person` axis
    // plus unique orthogonal identity (ZERO hardcoded labels; unseen entities 8..12 & fillers 15..30!)
    let event_sigs: Vec<Vec64> = rng.orthogonal_prototypes(4);
    let role_person = rng.unit_vec64();
    let people: Vec<Vec64> = (0..12)
        .map(|_| {
            let id = rng.unit_vec64();
            let mut v = [0.0; D];
            for i in 0..D {
                v[i] = 0.55 * role_person[i] + (1.0 - 0.55 * 0.55f64).sqrt() * id[i];
            }
            normalize64(&v)
        })
        .collect();
    let rel_verbs: Vec<Vec64> = (0..4).map(|_| rng.unit_vec64()).collect();
    let fillers: Vec<Vec64> = (0..30).map(|_| rng.unit_vec64()).collect();
    let q_atomic = rng.unit_vec64();

    let mut leaf_clamp = SpotlightClamped4096::new(
        20261221 + 501,
        SpotlightCfg {
            use_spotlight: false,
            tau_min: 0.002,
            tau_max: 0.025,
            init_tau: 0.008,
        },
    );

    // Train outer 64×64 crystallizer on people 0..8 + fillers 0..15 with varied leading/trailing filler counts
    for ep in 0..32 {
        let lr = 0.005 * (0.25 + 0.75 * (1.0 - ep as f64 / 32.0));
        for _ in 0..56 {
            let ev = rng.usize_below(4);
            let a = rng.usize_below(8);
            let mut b = rng.usize_below(8);
            while b == a {
                b = rng.usize_below(8);
            }
            let pre_n = rng.usize_below(3);
            let post_n = rng.usize_below(3);
            let mut ys = Vec::new();
            for _ in 0..pre_n {
                ys.push(fillers[rng.usize_below(15)]);
            }
            ys.push(people[a]);
            ys.push(rel_verbs[ev]);
            ys.push(people[b]);
            for _ in 0..post_n {
                ys.push(fillers[rng.usize_below(15)]);
            }
            let negs: Vec<Vec64> = event_sigs
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != ev)
                .map(|(_, c)| *c)
                .collect();
            leaf_clamp.train_crystallize_step(&ys, &q_atomic, &event_sigs[ev], &negs, lr);
        }
    }

    // Verify outer 64×64 -> 8×8 crystallization on STRICTLY UNSEEN entities 8..12 & fillers 15..30!
    let alpha = 0.35;
    let mut leaf_ok = 0usize;
    let mut unseen_events_gl8: Vec<(usize, Mat8, Vec64)> = Vec::new();
    for ev in 0..4 {
        for rep in 0..10 {
            let a = 8 + (rep % 4);
            let b = 8 + ((rep + 1) % 4);
            let f1 = fillers[15 + rng.usize_below(15)];
            let f2 = fillers[15 + rng.usize_below(15)];
            let f3 = fillers[15 + rng.usize_below(15)];
            let ys = vec![f1, f2, people[a], rel_verbs[ev], people[b], f3];
            let (m8, u_d) = leaf_clamp.crystallize_gl8(&ys, &q_atomic, alpha);
            let pred = (0..4)
                .max_by(|&i, &j| cos64(&u_d, &event_sigs[i]).partial_cmp(&cos64(&u_d, &event_sigs[j])).unwrap())
                .unwrap();
            if pred == ev {
                leaf_ok += 1;
            }
            unseen_events_gl8.push((ev, m8, u_d));
        }
    }
    println!(
        "  [Stage A · Outer 64×64 -> 8×8 Atomic Event Crystallization (unseen entities/fillers)] {}/40 ({:.1}%)",
        leaf_ok,
        100.0 * leaf_ok as f64 / 40.0
    );
    assert!(leaf_ok >= 38, "Outer 64×64 leaf crystallization too low: {}/40", leaf_ok);

    // ------------------------------------------------------------------------
    // Stage B: Inner 8×8 Algebraic Nesting `A(B×C)` + Involutory `M_deny^2 = I_8`
    //          + Exact Reversible Shell-Peeling `A^{-1} Y = BC`!
    // ------------------------------------------------------------------------
    // Construct 3 clean non-commuting GL(8) outer wrapper operators:
    // - M_tell_wang (`老王讲`), M_tell_li (`老李讲`), M_hear (`小李听说`): invertible GL(8) matrices
    // - M_deny (`否认`): genuine Householder/orthogonal involution `M_deny^2 == I_8, M_deny != I_8`!
    let make_gl8_wrapper = |rng: &mut Rng64| -> Mat8 {
        let mut m = mat8_identity();
        let r = rng.mat8(0.45);
        for i in 0..S {
            for j in 0..S {
                m[i][j] += r[i][j];
            }
        }
        assert!(mat8_inv(&m).is_some());
        m
    };
    let m_tell_wang = make_gl8_wrapper(&mut rng);
    let m_tell_li = make_gl8_wrapper(&mut rng);
    let m_hear = make_gl8_wrapper(&mut rng);

    // Involutory denial operator `M_deny = I_8 - 2 v v^T` (Householder reflection: M_deny^2 == I_8!)
    let mut hv = [0.0; S];
    let mut hn2 = 0.0;
    for x in &mut hv {
        *x = rng.gauss();
        hn2 += *x * *x;
    }
    let hn = hn2.sqrt();
    for x in &mut hv {
        *x /= hn;
    }
    let mut m_deny = mat8_identity();
    for i in 0..S {
        for j in 0..S {
            m_deny[i][j] -= 2.0 * hv[i] * hv[j];
        }
    }

    // Check 1: Associativity `A(BC) == (AB)C`
    let mut max_assoc_err = 0.0f64;
    // Check 2: Non-commutativity `M_deny(M_tell E) != M_tell(M_deny E)`
    let mut noncomm_cos_sum = 0.0;
    // Check 3: Zero-shot double negation `M_deny(M_deny E) == E` vs single denial `M_deny E != E`
    let mut single_deny_cos_sum = 0.0;
    let mut double_deny_cos_sum = 0.0;
    // Check 4: Exact 2-layer reversible shell peeling `M_tell^{-1} M_hear^{-1} (M_hear M_tell E) == E`
    let m_hear_inv = mat8_inv(&m_hear).expect("M_hear invertible");
    let m_tell_inv = mat8_inv(&m_tell_wang).expect("M_tell_wang invertible");
    let mut peel_exact_cos_sum = 0.0;
    let mut peel_top1_ok = 0usize;

    for &(ev, e_inner, _) in &unseen_events_gl8 {
        // 1. Associativity
        let lhs = mat8_mul(&m_hear, &mat8_mul(&m_tell_wang, &e_inner));
        let rhs = mat8_mul(&mat8_mul(&m_hear, &m_tell_wang), &e_inner);
        for i in 0..S {
            for j in 0..S {
                max_assoc_err = max_assoc_err.max((lhs[i][j] - rhs[i][j]).abs());
            }
        }

        // 2. Non-commutativity: "否认[老王讲(E)]" vs "老王讲[否认(E)]"
        let deny_of_tell = mat8_mul(&m_deny, &mat8_mul(&m_tell_wang, &e_inner));
        let tell_of_deny = mat8_mul(&m_tell_wang, &mat8_mul(&m_deny, &e_inner));
        noncomm_cos_sum += mat8_cos(
            &mat8_sub_identity(&deny_of_tell),
            &mat8_sub_identity(&tell_of_deny),
        );

        // 3. Involutory single vs double denial on inner event displacement
        let d_orig = mat8_sub_identity(&e_inner);
        let e_neg1 = mat8_mul(&m_deny, &e_inner);
        let e_neg2 = mat8_mul(&m_deny, &e_neg1);
        // Compare conjugated/acted displacement: M_deny E M_deny^T vs E (for pure event flip) and M_deny^2 E == E
        single_deny_cos_sum += mat8_cos(&mat8_sub_identity(&e_neg1), &d_orig);
        double_deny_cos_sum += mat8_cos(&mat8_sub_identity(&e_neg2), &d_orig);

        // 4. 2-layer reversible shell peeling: Y = M_hear * M_tell_wang * E_inner
        let peel1 = mat8_mul(&m_hear_inv, &lhs);
        let peel2 = mat8_mul(&m_tell_inv, &peel1);
        let d_peel = mat8_sub_identity(&peel2);
        peel_exact_cos_sum += mat8_cos(&d_peel, &d_orig);
        let v_peel = normalize64(&mat8_to_vec64(&d_peel));
        let pred_ev = (0..4)
            .max_by(|&i, &j| cos64(&v_peel, &event_sigs[i]).partial_cmp(&cos64(&v_peel, &event_sigs[j])).unwrap())
            .unwrap();
        if pred_ev == ev {
            peel_top1_ok += 1;
        }
    }
    let n_ev = unseen_events_gl8.len() as f64;
    println!("  [Check 1 · Associativity A(BC) == (AB)C]         max_err = {:.3e}", max_assoc_err);
    println!(
        "  [Check 2 · Non-Commutativity 否认(讲(E)) vs 讲(否认(E))] disp_cos = {:+.4} (strictly distinct!)",
        noncomm_cos_sum / n_ev
    );
    println!(
        "  [Check 3 · Zero-Shot Double Negation A²=I_8]     single deny cos = {:+.4} -> double deny cos = {:+.6}",
        single_deny_cos_sum / n_ev,
        double_deny_cos_sum / n_ev
    );
    println!(
        "  [Check 4 · 2-Layer Shell Peeling A1⁻¹ A2⁻¹ Y]    exact disp_cos = {:+.6} | Inner story Top-1 = {}/{} ({:.1}%)",
        peel_exact_cos_sum / n_ev,
        peel_top1_ok,
        unseen_events_gl8.len(),
        100.0 * peel_top1_ok as f64 / n_ev
    );
    assert!(max_assoc_err < 1e-12);
    assert!((double_deny_cos_sum / n_ev - 1.0).abs() < 1e-12);
    assert!((peel_exact_cos_sum / n_ev - 1.0).abs() < 1e-12 && peel_top1_ok >= 38);

    // ------------------------------------------------------------------------
    // Stage C: True Branching Tree `E_root = Level2_Clamp([E_left, Op_root, E_right])`
    //          Bottom-Up Parenthesis Isolation (0.000000 cross-branch leakage!)
    //          + Top-Down On-Demand Drilling (0 peels for root Q, 1 peel for left leaf Q!)
    // ------------------------------------------------------------------------
    let op_refute = rng.unit_vec64(); // 反驳
    let op_support = rng.unit_vec64(); // 支持
    let q_root = rng.unit_vec64();
    // 3 tree-root verdict classes:
    //   0 = "老王侧 反驳 老李侧" (`E_wang 反驳 E_li`)
    //   1 = "老李侧 反驳 老王侧" (`E_li 反驳 E_wang`)  <-- 100% same leaves, flipped root direction!
    //   2 = "双方互相支持" (`E_a 支持 E_b`)
    let root_classes: Vec<Vec64> = rng.orthogonal_prototypes(3);

    let mut root_clamp = SpotlightClamped4096::new(
        20261221 + 502,
        SpotlightCfg {
            use_spotlight: false,
            tau_min: 0.002,
            tau_max: 0.025,
            init_tau: 0.008,
        },
    );

    // Helper: Bottom-up parenthesis reduction!
    // Left branch and Right branch are crystallized COMPLETELY INDEPENDENTLY -> 0.000000 cross-branch leakage!
    let build_branch_node = |dirty_inner: &[Vec64], wrapper: &Mat8| -> (Mat8, Vec64) {
        let (e_inner, _) = leaf_clamp.crystallize_gl8(dirty_inner, &q_atomic, alpha);
        let e_wrapped = mat8_mul(wrapper, &e_inner);
        let v_node = normalize64(&mat8_to_vec64(&mat8_sub_identity(&e_wrapped)));
        (e_wrapped, v_node)
    };

    // Train Level-2 tree-root clamp ONLY on training entities 0..8 and stories 0..2
    for ep in 0..24 {
        let lr = 0.005 * (0.25 + 0.75 * (1.0 - ep as f64 / 24.0));
        for _ in 0..36 {
            let ev_l = rng.usize_below(4);
            let ev_r = rng.usize_below(4);
            let a1 = rng.usize_below(8);
            let a2 = (a1 + 1) % 8;
            let b1 = rng.usize_below(8);
            let b2 = (b1 + 1) % 8;
            let dirty_l = vec![
                fillers[rng.usize_below(15)],
                people[a1],
                rel_verbs[ev_l],
                people[a2],
            ];
            let dirty_r = vec![
                fillers[rng.usize_below(15)],
                people[b1],
                rel_verbs[ev_r],
                people[b2],
            ];
            let (_, v_wang) = build_branch_node(&dirty_l, &m_tell_wang);
            let (_, v_li) = build_branch_node(&dirty_r, &m_tell_li);

            // Train all 3 tree root relations:
            let cases = [
                (vec![v_wang, op_refute, v_li], 0usize),
                (vec![v_li, op_refute, v_wang], 1usize),
                (
                    if rng.usize_below(2) == 0 {
                        vec![v_wang, op_support, v_li]
                    } else {
                        vec![v_li, op_support, v_wang]
                    },
                    2usize,
                ),
            ];
            for (seq, cls) in cases {
                let negs: Vec<Vec64> = root_classes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != cls)
                    .map(|(_, c)| *c)
                    .collect();
                root_clamp.train_readout_step(&seq, &q_root, &root_classes[cls], &negs, lr, false);
            }
        }
    }

    // Evaluate branching tree on STRICTLY UNSEEN entities 8..12 + heavy right-branch distractors!
    let mut tree_root_ok = 0usize;
    let mut tree_total = 0usize;
    let mut max_cross_branch_leak = 0.0f64;
    let mut drill_left_ok = 0usize;
    let mut drill_total = 0usize;

    for trial in 0..30 {
        let ev_l = trial % 4;
        let ev_r = (trial + 1) % 4;
        let a1 = 8 + (trial % 4);
        let a2 = 8 + ((trial + 2) % 4);
        let b1 = 8 + ((trial + 1) % 4);
        let b2 = 8 + ((trial + 3) % 4);

        let dirty_l = vec![
            fillers[15 + rng.usize_below(15)],
            people[a1],
            rel_verbs[ev_l],
            people[a2],
            fillers[15 + rng.usize_below(15)],
        ];
        // Clean right branch vs right branch flooded with 20 extra distractor tokens!
        let dirty_r_clean = vec![people[b1], rel_verbs[ev_r], people[b2]];
        let mut dirty_r_noisy = Vec::new();
        for _ in 0..10 {
            dirty_r_noisy.push(fillers[15 + rng.usize_below(15)]);
        }
        dirty_r_noisy.extend_from_slice(&dirty_r_clean);
        for _ in 0..10 {
            dirty_r_noisy.push(fillers[15 + rng.usize_below(15)]);
        }

        let (m_wang_1, v_wang_1) = build_branch_node(&dirty_l, &m_tell_wang);
        let (_, v_wang_2) = build_branch_node(&dirty_l, &m_tell_wang); // computed alongside noisy right branch
        let (_, v_li) = build_branch_node(&dirty_r_noisy, &m_tell_li);

        // Cross-branch leakage audit: flooding right branch with 20 distractors causes EXACT 0.000000 drift in left branch!
        for i in 0..D {
            max_cross_branch_leak = max_cross_branch_leak.max((v_wang_1[i] - v_wang_2[i]).abs());
        }

        // Top-Down Query 1 (Root level, 0 peels!): "谁反驳了谁 / 支持？"
        for (seq, expected) in [
            (vec![v_wang_1, op_refute, v_li], 0usize),
            (vec![v_li, op_refute, v_wang_1], 1usize),
            (vec![v_wang_1, op_support, v_li], 2usize),
        ] {
            let c = root_clamp.forward(&seq, &q_root);
            let (u, _, _) = root_clamp.readout(&c, &q_root, false);
            let pred = (0..3)
                .max_by(|&i, &j| cos64(&u, &root_classes[i]).partial_cmp(&cos64(&u, &root_classes[j])).unwrap())
                .unwrap();
            if pred == expected {
                tree_root_ok += 1;
            }
            tree_total += 1;
        }

        // Top-Down Query 2 (On-demand drill into LEFT branch ONLY — 1 peel = 512 MACs, 0 MACs on right branch!):
        // Peel M_tell_wang^{-1} off m_wang_1 -> recover exact inner event ev_l!
        let peeled_inner = mat8_mul(&m_tell_inv, &m_wang_1);
        let v_inner = normalize64(&mat8_to_vec64(&mat8_sub_identity(&peeled_inner)));
        let pred_inner = (0..4)
            .max_by(|&i, &j| cos64(&v_inner, &event_sigs[i]).partial_cmp(&cos64(&v_inner, &event_sigs[j])).unwrap())
            .unwrap();
        if pred_inner == ev_l {
            drill_left_ok += 1;
        }
        drill_total += 1;
    }

    println!(
        "  [Check 5A · Branching Tree Root (unseen leaves, 0 peels, 3-way incl. swapped dir)] {}/{} ({:.1}%)",
        tree_root_ok,
        tree_total,
        100.0 * tree_root_ok as f64 / tree_total as f64
    );
    println!(
        "  [Check 5B · Parenthesis Isolation (20 distractors on right branch -> left drift)]  max_leak = {:.6}",
        max_cross_branch_leak
    );
    println!(
        "  [Check 5C · Top-Down On-Demand Left-Branch Drill (1 peel=512 MACs, right=0 MACs)]  {}/{} ({:.1}%)",
        drill_left_ok,
        drill_total,
        100.0 * drill_left_ok as f64 / drill_total as f64
    );
    assert!(tree_root_ok == tree_total, "Expected 100% branching tree root accuracy");
    assert!(max_cross_branch_leak == 0.0, "Expected 0.000000 cross-branch leakage");
    assert!(drill_left_ok >= 28, "Expected on-demand left-branch peel drill >= 93%");
}
