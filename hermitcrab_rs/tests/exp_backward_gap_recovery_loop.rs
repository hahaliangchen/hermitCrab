//! Isolated Pure-CPU Experimental Probe:
//! **Backward Gap-Driven Clue Recovery (`后层缺口 q_gap → 反向回捞 Z0 桌上聚光灯 / 海马体` 闭环)**!
//!
//! Directly targets the #1 open mathematical challenge from `HERMITCRAB_V2_FORMAL_RUN_A_REPORT.md` §6.4 & §7.4:
//! > When front-end sparse `ReLU²` filtering ("抓大放小") kills a quiet/distant early foreshadowing clue
//! > to exact `0.0000` in Pass 1, how does the inner `8×8` reasoning layer detect a stall or unexplained
//! > subspace residual (`Π_obs ∧ (I_8 - Π_ruled)` or tied hypothesis difference), encode the missing
//! > dimension into a gap query `q_gap`, and fire it BACK into the **frozen lossless `Z0` table**
//! > (via orthogonal-complement Gram-Schmidt spotlight, ZERO re-encoding, ZERO global `τ` relaxation!)
//! > or escalate to **`Hippocampus` episodic paragraphs**—while strictly obeying **"zero free energy
//! > on noise"** (non-amplifying `soft_cap64` energy gate -> honest `∅` abstention when NO clue exists)?
//!
//! Strictly obeys `AGENTS.md` Rules #0–#4:
//! - Isolated test (`tests/exp_backward_gap_recovery_loop.rs`), pure CPU, deterministic `seed = 20261221`.
//! - ZERO Softmax, ZERO `/n` mean dilution, ZERO cross-space vector addition (`v_A + v_B`), ZERO hardcoded
//!   clue/negation/keyword lists, NEVER modifies formal checkpoints.
//! - Verifies:
//!   1. **Test 1 — Exact Analytical Gradient Check (`< 1e-8`)**: differentiable `W_gap` gap-encoder +
//!      orthogonal-complement (`⊥ Pass 1`) Gram-Schmidt spotlight on frozen `Z0` + `8×8` non-commutative
//!      operator composition `M_final = M(v_2) · M(v_1)`.
//!   2. **Test 2 — Bench A (4-Arm Controlled Ablation on 56-Token Noisy Narratives + Absent-Clue Traps)**:
//!      - Arm 1: Pass-1 Only (No Recovery) -> misses quiet foreshadowing clues (~50% chance).
//!      - Arm 2: Brute-Force Global Threshold Relaxation (`τ1 -> 0`) -> filler flood + hallucination!
//!      - Arm 3: Naive `q_gap` Recovery WITHOUT Non-Amplifying Energy Gate (Blind `normalize64`) ->
//!        recovers present clues, but **hallucinates on absent-clue traps**!
//!      - Arm 4: Full Closed-Loop `q_gap -> Z0 (⊥ Pass 1)` + Non-Amplifying `soft_cap64` Energy Gate ->
//!        fast-exits when Pass 1 is unambiguous (`0` Pass-2 cost), recovers buried quiet clues when present,
//!        and returns honest `∅` abstention on absent-clue traps!
//!   3. **Test 3 — Bench B (Real Chinese Multi-Paragraph `ProjectorLogicRoom` Residual -> `q_gap` -> `Z0`
//!      + `Hippocampus` Cross-Paragraph Foreshadowing Recovery + Lexical-Distractor & Mystery Traps)**:
//!      Uses production `HermitCrabV2` (`Hippocampus` + `WholeSentenceConverter` + `ProjectorLogicRoom` +
//!      `ClampedRelay4096`) across 3 real unseen Chinese domains (IT 故障 / 金融风控 / 临床医疗).
//!   4. **Test 4 — Bench C (Real Chinese `《史记》`-Style Long-Narrative Disambiguation + `GL(8)` Reversible Peeling)**:
//!      Buried condition (`天下已定` vs `外敌未灭`) hidden among 36 unrelated Chinese filler tokens;
//!      Pass 1 stalls on `刘邦封韩信为齐王` -> fires discriminative `q_gap` onto the SAME `Z0` ->
//!      recovers exact condition -> composes `M_cond · M_main` in `8×8` -> verifies `M_cond^{-1}` exact peeling
//!      (`cos = 1.000000`) AND honest `∅` abstention when neither condition is present.
//!
//! Run with:
//! `cargo test --release --test exp_backward_gap_recovery_loop -- --nocapture --test-threads=1`

use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, dot64, mat8_cos, mat8_frob2, mat8_inner, mat8_inv, mat8_mul,
    mat8_sub, mat8_trace, norm64, normalize64, smooth_unit64, smooth_unit64_bwd, soft_cap64,
    soft_cap64_bwd, Mat8, Rng64, Vec64, D, S,
};
use hermitcrab_rs::v2::{
    compatible_volume, implies_violation, intersect_proj, negate_proj, ClampedRelay4096,
    ClampedRelayConfig, Hippocampus, ProjectorLogicRoom, WholeSentenceConverter,
};
use std::time::Instant;

const DD: usize = D * D;
const EPS_F: f64 = 1e-4;

// ============================================================================
// 1. Differentiable Gap-Encoder & Orthogonal-Complement (`⊥ Pass 1`) Z0 Recovery
// ============================================================================

#[inline]
fn matvec64(m: &[f64], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for i in 0..D {
        let row = &m[i * D..(i + 1) * D];
        let mut s = 0.0;
        for j in 0..D {
            s += row[j] * x[j];
        }
        out[i] = s;
    }
    out
}

#[inline]
fn matvec64_t(m: &[f64], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for i in 0..D {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let row = &m[i * D..(i + 1) * D];
        for j in 0..D {
            out[j] += xi * row[j];
        }
    }
    out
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

fn soft_cap4096(z: &[f64], r_max: f64) -> (Vec<f64>, f64) {
    let mut n2 = 0.0;
    for &v in z {
        n2 += v * v;
    }
    let denom = (1.0 + n2 / (r_max * r_max)).sqrt();
    let inv = 1.0 / denom;
    (z.iter().map(|&v| v * inv).collect(), denom)
}

fn soft_cap4096_bwd(z: &[f64], denom: f64, r_max: f64, g_out: &[f64]) -> Vec<f64> {
    let mut dot = 0.0;
    for i in 0..DD {
        dot += g_out[i] * z[i];
    }
    let inv = 1.0 / denom;
    let coeff = dot * inv * inv * inv / (r_max * r_max);
    let mut g_in = vec![0.0; DD];
    for i in 0..DD {
        g_in[i] = g_out[i] * inv - z[i] * coeff;
    }
    g_in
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

fn orth_mat64(rng: &mut Rng64) -> Vec<f64> {
    let protos = rng.orthogonal_prototypes(D);
    let mut out = vec![0.0; DD];
    for r in 0..D {
        out[r * D..(r + 1) * D].copy_from_slice(&protos[r]);
    }
    out
}

/// Gram-Schmidt orthogonalize `raw` against an orthonormal basis `prev`, returning `(proj_out, unit_out, denom)`.
fn gs_orth_against(raw: &Vec64, prev: &[Vec64]) -> (Vec64, Vec64, f64, Vec<f64>) {
    let mut w = *raw;
    let mut coeffs = Vec::with_capacity(prev.len());
    for p in prev {
        let c = dot64(&w, p);
        coeffs.push(c);
        for i in 0..D {
            w[i] -= c * p[i];
        }
    }
    let (u, den) = smooth_unit64(&w);
    (w, u, den, coeffs)
}

/// Exact backward through `gs_orth_against(raw, prev)` where `prev` is treated as fixed Pass-1 orthonormal basis
/// (or pass gradient into `raw` and optionally into `prev` if needed; here Pass 1 is already executed & fixed!).
fn gs_orth_bwd_raw(w: &Vec64, den: f64, prev: &[Vec64], g_u: &Vec64) -> Vec64 {
    let mut g_w = smooth_unit64_bwd(w, den, g_u);
    for p in prev.iter().rev() {
        let c = dot64(&g_w, p);
        for i in 0..D {
            g_w[i] -= c * p[i];
        }
    }
    g_w
}

struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: usize,
}

impl Adam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }

    fn step(&mut self, w: &mut [f64], g: &[f64], lr: f64) {
        self.t += 1;
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..w.len() {
            let gi = g[i];
            if gi == 0.0 && self.m[i] == 0.0 && self.v[i] == 0.0 {
                continue;
            }
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            w[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + 1e-8);
        }
    }
}

/// Differentiable Pass-1 + Pass-2 Orthogonal Backward Gap Recovery Relay operating on ONE frozen `Z0` table.
struct GapRecoveryRelay {
    bos: Vec64,
    l1: Vec<f64>,
    r1: Vec<f64>,
    l2: Vec<f64>,
    r2: Vec<f64>,
    /// Learnable gap-encoder mapping an inner `8×8` residual / hypothesis difference `r_gap` -> 64D `q_gap`.
    w_gap: Vec<f64>,
    tau1: f64,
    tau2: f64,
    decay: f64,
    soft_cap_r: f64,
    opt_l1: Adam,
    opt_r1: Adam,
    opt_l2: Adam,
    opt_r2: Adam,
    opt_wgap: Adam,
    opt_tau: Adam,
}

struct FrozenZ0 {
    z0: Vec<f64>,
    ps: Vec<Vec64>,
    as_: Vec<Vec64>,
    bs: Vec<Vec64>,
}

struct SpotlightPass {
    /// Orthonormal row spotlight beam `u_l` (`L1 q_spot`, orthogonal to Pass 1)
    u_l: Vec64,
    nnz_z1: usize,
    /// Unnormalized readout `raw_v = Z2^T · q` (forward cause -> effect)
    raw_v: Vec64,
    /// Non-amplifying soft-capped readout `soft_cap64(raw_v, r_max)`: `||v_cap|| <= ||raw_v||` (ZERO free energy on noise!)
    v_cap: Vec64,
    /// Raw readout energy `||raw_v||_2` (stays tiny when clue is absent!)
    readout_energy: f64,
}

struct RecoveryGrad {
    l1: Vec<f64>,
    r1: Vec<f64>,
    l2: Vec<f64>,
    r2: Vec<f64>,
    w_gap: Vec<f64>,
    tau1: f64,
    tau2: f64,
}

impl RecoveryGrad {
    fn zeros() -> Self {
        Self {
            l1: vec![0.0; DD],
            r1: vec![0.0; DD],
            l2: vec![0.0; DD],
            r2: vec![0.0; DD],
            w_gap: vec![0.0; DD],
            tau1: 0.0,
            tau2: 0.0,
        }
    }
}

impl GapRecoveryRelay {
    fn new(seed: u64, init_tau: f64) -> Self {
        let mut rng = Rng64::new(seed);
        let bos = rng.unit_vec64();
        let l1 = orth_mat64(&mut rng);
        let r1 = orth_mat64(&mut rng);
        let l2 = orth_mat64(&mut rng);
        let r2 = orth_mat64(&mut rng);
        let mut w_gap = orth_mat64(&mut rng);
        // Inherit the unified 64D coordinate frame (`I_64` + small orthogonal perturbation, AGENTS.md Rule #2)
        for i in 0..D {
            for j in 0..D {
                w_gap[i * D + j] = if i == j { 0.95 } else { w_gap[i * D + j] * 0.05 };
            }
        }
        Self {
            bos,
            l1,
            r1,
            l2,
            r2,
            w_gap,
            tau1: init_tau,
            tau2: init_tau,
            decay: 0.50,
            soft_cap_r: 1.0,
            opt_l1: Adam::new(DD),
            opt_r1: Adam::new(DD),
            opt_l2: Adam::new(DD),
            opt_r2: Adam::new(DD),
            opt_wgap: Adam::new(DD),
            opt_tau: Adam::new(2),
        }
    }

    /// Build the lossless whole-sequence `Z0` table ONCE in `O(n)`.
    /// NEVER thresholded, NEVER overwritten — Pass 1 & Pass 2 both shine spotlights onto this SAME `Z0`!
    fn build_lossless_z0(&self, ys: &[Vec64]) -> FrozenZ0 {
        let n = ys.len();
        let mut ps = Vec::with_capacity(n);
        let mut as_ = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;

        for y in ys {
            ps.push(p);
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, y);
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
            for d in 0..D {
                next_p[d] = self.decay * p[d] + y[d];
            }
            p = next_p;
        }
        FrozenZ0 {
            z0,
            ps,
            as_,
            bs,
        }
    }

    /// Run a SHARP PURE ROW-BEAM orthogonal-complement spotlight pass on an ALREADY-BUILT frozen `Z0` table!
    /// - For forward cause->effect recovery (`"what came AFTER q_spot?"`), the signal lives strictly in
    ///   row `u_l = gs_orth(L1 q_spot, exclude_l)`: `Z_spot = u_l (u_l^T Z0)`.
    /// - Rank-1 projection cuts random-filler variance in HALF vs 2-beam projection and avoids any
    ///   backward-filler leakage from `Z0 u_r`!
    fn run_spotlight_on_z0(
        &self,
        fz: &FrozenZ0,
        q_spot: &Vec64,
        q_read: &Vec64,
        exclude_l: &[Vec64],
        use_spotlight: bool,
        tau1_override: Option<f64>,
    ) -> SpotlightPass {
        let (u_l, z_spot) = if use_spotlight {
            let a1 = matvec64(&self.l1, q_spot);
            let (_, u_l, _, _) = gs_orth_against(&a1, exclude_l);
            let v_l = matvec64_t(&fz.z0, &u_l);
            let mut zs = vec![0.0; DD];
            for i in 0..D {
                let uli = u_l[i];
                let row = &mut zs[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = uli * v_l[j];
                }
            }
            (u_l, zs)
        } else {
            ([0.0; D], fz.z0.clone())
        };

        // Non-amplifying soft cap on Z_spot (`||out||_F <= ||Z_spot||_F`, bounded by `r_max = 1.0`):
        // caps strong long-sentence clues cleanly like S^{4095} while giving ZERO free energy to absent-clue noise!
        let (z_spot_norm, _z_spot_den) = soft_cap4096(&z_spot, 1.0);
        let tau1 = tau1_override.unwrap_or(self.tau1);

        let mut z1 = vec![0.0; DD];
        let mut nnz_z1 = 0usize;
        for i in 0..DD {
            let v = relu2_fwd(z_spot_norm[i], tau1);
            if v != 0.0 {
                nnz_z1 += 1;
            }
            z1[i] = v;
        }

        let t_mat = matmul64(&self.l2, &z1);
        let u_raw = matmul64_bt(&t_mat, &self.r2);
        let (u_norm, _u_den) = smooth_unit4096(&u_raw);

        let mut z2 = vec![0.0; DD];
        for i in 0..DD {
            z2[i] = relu2_fwd(u_norm[i], self.tau2);
        }

        // Forward readout `Z2^T · q_read`
        let raw_v = matvec64_t(&z2, q_read);
        let readout_energy = norm64(&raw_v);
        let (v_cap, _cap_den) = soft_cap64(&raw_v, self.soft_cap_r);

        SpotlightPass {
            u_l,
            nnz_z1,
            raw_v,
            v_cap,
            readout_energy,
        }
    }

    /// Exact differentiable Pass-2 gap recovery loss & analytical gradient through:
    ///   `r_gap -> q_gap = smooth_unit64(W_gap · r_gap) -> (u_l ⊥ P1_l) -> Z_spot = u_l (u_l^T Z0) -> Z1 -> Z2 -> v_cap`
    ///   composed non-commutatively in `8×8` with Pass-1 operator `M_p1`: `M_final = M(v_cap) · M_p1` (ZERO vector addition!).
    fn gap_recovery_loss_and_grad(
        &self,
        ys: &[Vec64],
        pass1_l: &[Vec64],
        r_gap: &Vec64,
        m_p1: &Mat8,
        target_m_final: &Mat8,
        is_absent_trap: bool,
    ) -> (f64, RecoveryGrad) {
        let fz = self.build_lossless_z0(ys);

        // 1. Differentiable gap-query encoder: `raw_q = W_gap * r_gap`, `q_gap = smooth_unit64(raw_q)`
        let raw_q = matvec64(&self.w_gap, r_gap);
        let (q_gap, den_q) = smooth_unit64(&raw_q);

        // 2. Sharp Rank-1 Orthogonal-Complement (`u_l ⊥ pass1_l`) row spotlight on frozen `Z0`
        let a1 = matvec64(&self.l1, &q_gap);
        let (w1, u_l, d1, _) = gs_orth_against(&a1, pass1_l);
        let v_l = matvec64_t(&fz.z0, &u_l);
        let mut z_spot = vec![0.0; DD];
        for i in 0..D {
            let uli = u_l[i];
            let row = &mut z_spot[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = uli * v_l[j];
            }
        }
        let (z_spot_norm, z_spot_den) = soft_cap4096(&z_spot, 1.0);
        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = relu2_fwd(z_spot_norm[i], self.tau1);
        }
        let t_mat = matmul64(&self.l2, &z1);
        let u_raw = matmul64_bt(&t_mat, &self.r2);
        let (u_norm, u_den) = smooth_unit4096(&u_raw);
        let mut z2 = vec![0.0; DD];
        for i in 0..DD {
            z2[i] = relu2_fwd(u_norm[i], self.tau2);
        }

        // Readout with non-amplifying soft cap (ZERO free energy on absent clues!)
        let raw_v = matvec64_t(&z2, &q_gap);
        let (v_cap, cap_den) = soft_cap64(&raw_v, self.soft_cap_r);

        // 3. Non-commutative `8×8` composition: `M_rec = I_8 + alpha * M(v_cap)`, `M_final = M_rec · M_p1`
        let alpha = 0.60;
        let m_rec = bridge64_to_gl8(&v_cap, alpha);
        let m_final = mat8_mul(&m_rec, m_p1);

        let (loss, g_v_cap) = if is_absent_trap {
            // Absent-clue trap: penalize ANY non-zero recovery energy `0.5 * ||v_cap||^2`!
            let l = 0.5 * dot64(&v_cap, &v_cap);
            (l, v_cap)
        } else {
            // Present-clue case: match composed `8×8` operator `M_final` to `target_m_final`
            let diff = mat8_sub(&m_final, target_m_final);
            let l = 0.5 * mat8_frob2(&diff);
            let mut g_v = [0.0; D];
            for a in 0..S {
                for b in 0..S {
                    let mut acc = 0.0;
                    for c in 0..S {
                        acc += diff[a][c] * m_p1[b][c];
                    }
                    g_v[a * S + b] = alpha * acc;
                }
            }
            (l, g_v)
        };

        // 4. Exact analytical backward pass
        let mut grad = RecoveryGrad::zeros();
        let g_raw_v = soft_cap64_bwd(&raw_v, cap_den, self.soft_cap_r, &g_v_cap);

        let mut g_z2 = vec![0.0; DD];
        let mut g_q_gap = matvec64(&z2, &g_raw_v);
        for i in 0..D {
            let qi = q_gap[i];
            let row = &mut g_z2[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = qi * g_raw_v[j];
            }
        }

        // Stage 2 backward
        let mut g_u_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(u_norm[i], self.tau2, g_z2[i]);
            g_u_norm[i] = gx;
            grad.tau2 += gt;
        }
        let g_u_raw = smooth_unit4096_bwd(&u_raw, u_den, &g_u_norm);
        let g_t = matmul64(&g_u_raw, &self.r2);
        let g_r2 = matmul64_at(&g_u_raw, &t_mat);
        let g_l2 = matmul64_bt(&g_t, &z1);
        let g_z1 = matmul64_at(&self.l2, &g_t);
        for i in 0..DD {
            grad.l2[i] += g_l2[i];
            grad.r2[i] += g_r2[i];
        }

        // Stage 1 backward
        let mut g_zspot_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(z_spot_norm[i], self.tau1, g_z1[i]);
            g_zspot_norm[i] = gx;
            grad.tau1 += gt;
        }
        let g_zspot = soft_cap4096_bwd(&z_spot, z_spot_den, 1.0, &g_zspot_norm);

        // Pure Rank-1 Row Spotlight backward: `Z_spot = u_l v_l^T`, `v_l = Z0^T u_l`
        let mut g_ul = matvec64(&g_zspot, &v_l);
        let g_vl = matvec64_t(&g_zspot, &u_l);
        let mut g_z0 = vec![0.0; DD];
        for i in 0..D {
            let uli = u_l[i];
            let row = &mut g_z0[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = uli * g_vl[j];
            }
        }
        let z0_gvl = matvec64(&fz.z0, &g_vl);
        for i in 0..D {
            g_ul[i] += z0_gvl[i];
        }

        // Backward through `u_l = gs_orth_against(a1, pass1_l)` and `a1 = L1 * q_gap`
        let g_a1 = gs_orth_bwd_raw(&w1, d1, pass1_l, &g_ul);
        for i in 0..D {
            let ga1i = g_a1[i];
            let l1_row = &mut grad.l1[i * D..(i + 1) * D];
            for j in 0..D {
                l1_row[j] += ga1i * q_gap[j];
            }
        }
        let gq1 = matvec64_t(&self.l1, &g_a1);
        for i in 0..D {
            g_q_gap[i] += gq1[i];
        }

        // Backward through `q_gap = smooth_unit64(W_gap * r_gap)`
        let g_raw_q = smooth_unit64_bwd(&raw_q, den_q, &g_q_gap);
        for i in 0..D {
            let grqi = g_raw_q[i];
            let wrow = &mut grad.w_gap[i * D..(i + 1) * D];
            for j in 0..D {
                wrow[j] += grqi * r_gap[j];
            }
        }

        // Backward through frozen `Z0` into `L1, R1`
        let mut g_p_next = [0.0; D];
        for idx in (0..ys.len()).rev() {
            let g_a = matvec64(&g_z0, &fz.bs[idx]);
            let g_b = matvec64_t(&g_z0, &fz.as_[idx]);
            for i in 0..D {
                let gai = g_a[i];
                let gbi = g_b[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                let r1_row = &mut grad.r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += gai * fz.ps[idx][j];
                    r1_row[j] += gbi * ys[idx][j];
                }
            }
            let g_p_cur = matvec64_t(&self.l1, &g_a);
            for d in 0..D {
                g_p_next[d] = g_p_cur[d] + self.decay * g_p_next[d];
            }
        }

        (loss, grad)
    }

    fn apply_grad(&mut self, g: &RecoveryGrad, lr: f64) {
        self.opt_l1.step(&mut self.l1, &g.l1, lr);
        self.opt_r1.step(&mut self.r1, &g.r1, lr);
        self.opt_l2.step(&mut self.l2, &g.l2, lr);
        self.opt_r2.step(&mut self.r2, &g.r2, lr);
        self.opt_wgap.step(&mut self.w_gap, &g.w_gap, lr);
        let mut taus = [self.tau1, self.tau2];
        self.opt_tau.step(&mut taus, &[g.tau1, g.tau2], lr * 0.25);
        self.tau1 = taus[0].clamp(0.002, 0.040);
        self.tau2 = taus[1].clamp(0.002, 0.040);
    }
}

// ============================================================================
// 2. Test 1: Exact Analytical Gradient Check (< 1e-8)
// ============================================================================

#[test]
fn test1_backward_gap_recovery_exact_gradients() {
    println!("\n=== [Test 1] Backward Gap-Recovery (`W_gap` + `⊥ Pass 1` Spotlight + `8×8` Compose) Gradients ===");
    let mut rng = Rng64::new(20261221);
    let mut model = GapRecoveryRelay::new(9001, 0.004);
    let ys: Vec<Vec64> = (0..7).map(|_| rng.unit_vec64()).collect();
    let p1_l = vec![rng.unit_vec64()];
    let r_gap = rng.unit_vec64();
    let m_p1 = bridge64_to_gl8(&rng.unit_vec64(), 0.50);
    let target_m = bridge64_to_gl8(&rng.unit_vec64(), 0.50);

    let (_, grad) =
        model.gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, false);
    let eps = 3e-7;
    let mut max_err = 0.0f64;
    let mut max_g = 0.0f64;

    macro_rules! check_fd {
        ($field:ident, $gfield:ident, $idxs:expr) => {
            for &idx in &$idxs {
                let orig = model.$field[idx];
                model.$field[idx] = orig + eps;
                let lp = model
                    .gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, false)
                    .0;
                model.$field[idx] = orig - eps;
                let lm = model
                    .gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, false)
                    .0;
                model.$field[idx] = orig;
                let num = (lp - lm) / (2.0 * eps);
                let ana = grad.$gfield[idx];
                max_err = max_err.max((num - ana).abs());
                max_g = max_g.max(ana.abs());
            }
        };
    }

    check_fd!(w_gap, w_gap, [0, 33, 777, 2049, 4095]);
    check_fd!(l1, l1, [5, 612, 1900, 3999]);
    check_fd!(r1, r1, [11, 888, 2500, 4010]);
    check_fd!(l2, l2, [7, 1024, 3111]);
    check_fd!(r2, r2, [19, 1500, 3777]);

    for which in 0..2 {
        let orig = if which == 0 { model.tau1 } else { model.tau2 };
        if which == 0 {
            model.tau1 = orig + eps;
        } else {
            model.tau2 = orig + eps;
        }
        let lp = model
            .gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, false)
            .0;
        if which == 0 {
            model.tau1 = orig - eps;
        } else {
            model.tau2 = orig - eps;
        }
        let lm = model
            .gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, false)
            .0;
        if which == 0 {
            model.tau1 = orig;
        } else {
            model.tau2 = orig;
        }
        let num = (lp - lm) / (2.0 * eps);
        let ana = if which == 0 { grad.tau1 } else { grad.tau2 };
        max_err = max_err.max((num - ana).abs());
        max_g = max_g.max(ana.abs());
    }

    // Also verify absent-trap loss branch gradient
    let (_, g_trap) =
        model.gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, true);
    let mut max_err_trap = 0.0f64;
    for &idx in &[17usize, 1300] {
        let orig = model.w_gap[idx];
        model.w_gap[idx] = orig + eps;
        let lp = model
            .gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, true)
            .0;
        model.w_gap[idx] = orig - eps;
        let lm = model
            .gap_recovery_loss_and_grad(&ys, &p1_l, &r_gap, &m_p1, &target_m, true)
            .0;
        model.w_gap[idx] = orig;
        max_err_trap = max_err_trap.max(((lp - lm) / (2.0 * eps) - g_trap.w_gap[idx]).abs());
    }

    println!(
        "  Present-Clue max_err = {:.3e} (max|g| = {:.3e}) | Absent-Trap max_err = {:.3e}",
        max_err, max_g, max_err_trap
    );
    assert!(max_err < 1e-8, "Present-clue grad error: {:.3e}", max_err);
    assert!(max_err_trap < 1e-8, "Absent-trap grad error: {:.3e}", max_err_trap);
    assert!(max_g > 1e-4);
}

// ============================================================================
// 3. Test 2: Bench A — 4-Arm Ablation on 56-Token Noisy Narratives + Absent-Clue Traps
// ============================================================================

#[test]
fn test2_bench_a_56tok_foreshadowing_recovery_4arm_ablation() {
    let t0 = Instant::now();
    println!("\n=== [Test 2 · Bench A] 56-Token Quiet Foreshadowing Recovery + Absent-Clue Traps (4-Arm Ablation) ===");
    let mut rng = Rng64::new(20261221 + 100);
    let protos = rng.orthogonal_prototypes(64);

    // 4 primary events (A_k -> B_k): loud main thread seen in Pass 1
    let main_causes = [protos[0], protos[1], protos[2], protos[3]];
    let main_effects = [protos[4], protos[5], protos[6], protos[7]];
    // 2 hidden foreshadowing cues (F_k -> C_k) that disambiguate outcome (+1 vs -1) when Pass 1 stalls!
    // Crucial: F_k is quiet (amplitude 0.65) and buried at token 3..4 among 48 distinct filler tokens!
    let clue_key = protos[8];
    let clue_pos = protos[9]; // e.g., "外敌未灭" -> keep trust
    let clue_neg = protos[10]; // e.g., "天下已定" -> revoke power
    // 48 realistic random 64D unit fillers (natural ~0.125 non-orthogonal overlap, just like real embeddings!)
    let fillers: Vec<Vec64> = (0..48).map(|_| rng.unit_vec64()).collect();

    // Use realistic unit-amplitude clues buried among 48 realistic random non-orthogonal 64D fillers!
    // Pass `clue_key` (the unresolved condition slot in 64D) as `r_gap` into learnable `W_gap`
    // (initialized near `I_64` to inherit the unified 64D coordinate frame, per AGENTS.md Rule #2!).
    let mut model = GapRecoveryRelay::new(9002, 0.012);
    let r_gap_seed = clue_key;

    // Train model cleanly on short 10-token sequences (mixed: present pos clue, present neg clue, AND absent trap!)
    // Zero test-length (56-token) exposure during training -> tests genuine zero-shot length generalization!
    for step in 0..240 {
        let mk = step % 4;
        let mode = step % 3; // 0 = pos clue, 1 = neg clue, 2 = absent trap!
        let mut seq = Vec::with_capacity(10);
        for j in 0..2 {
            seq.push(fillers[(step * 5 + j) % fillers.len()]);
        }
        if mode == 0 {
            seq.push(clue_key);
            seq.push(clue_pos);
        } else if mode == 1 {
            seq.push(clue_key);
            seq.push(clue_neg);
        } else {
            seq.push(fillers[(step * 7 + 11) % fillers.len()]);
            seq.push(fillers[(step * 7 + 13) % fillers.len()]);
        }
        seq.push(fillers[(step * 3 + 21) % fillers.len()]);
        seq.push(main_causes[mk]);
        seq.push(main_effects[mk]);
        for j in 0..3 {
            seq.push(fillers[(step * 11 + j + 25) % fillers.len()]);
        }

        let fz = model.build_lossless_z0(&seq);
        let p1 = model.run_spotlight_on_z0(
            &fz,
            &main_causes[mk],
            &main_causes[mk],
            &[],
            true,
            None,
        );
        let m_p1 = bridge64_to_gl8(&main_effects[mk], 0.45);

        let target_clue = if mode == 0 { clue_pos } else { clue_neg };
        let target_m = mat8_mul(&bridge64_to_gl8(&target_clue, 0.60), &m_p1);
        let is_absent = mode == 2;
        let (_, g) = model.gap_recovery_loss_and_grad(
            &seq,
            &[p1.u_l],
            &r_gap_seed,
            &m_p1,
            &target_m,
            is_absent,
        );
        model.apply_grad(&g, 0.012);
    }

    // Calibrate Pass-2 energy gate strictly on 12 short training-length validation sequences (6 present, 6 absent)
    let mut e_pres_cal = Vec::new();
    let mut e_abs_cal = Vec::new();
    let q_gap_learned = smooth_unit64(&matvec64(&model.w_gap, &r_gap_seed)).0;
    for k in 0..12 {
        let is_abs = k >= 6;
        let mut seq = Vec::with_capacity(14);
        for j in 0..4 {
            seq.push(fillers[(k * 3 + j) % fillers.len()]);
        }
        if !is_abs {
            seq.push(clue_key);
            seq.push(if k % 2 == 0 { clue_pos } else { clue_neg });
        } else {
            seq.push(fillers[(k * 5 + 17) % fillers.len()]);
            seq.push(fillers[(k * 5 + 19) % fillers.len()]);
        }
        seq.push(main_causes[k % 4]);
        seq.push(main_effects[k % 4]);
        for j in 0..6 {
            seq.push(fillers[(k * 7 + j + 22) % fillers.len()]);
        }
        let fz = model.build_lossless_z0(&seq);
        let p1 = model.run_spotlight_on_z0(
            &fz,
            &main_causes[k % 4],
            &main_causes[k % 4],
            &[],
            true,
            None,
        );
        let p2 = model.run_spotlight_on_z0(
            &fz,
            &q_gap_learned,
            &q_gap_learned,
            &[p1.u_l],
            true,
            None,
        );
        // Check non-amplifying energy = ||v_cap|| * max(cos(v_cap, pos), cos(v_cap, neg))
        let score_e = norm64(&p2.v_cap);
        if is_abs {
            e_abs_cal.push(score_e);
        } else {
            e_pres_cal.push(score_e);
        }
    }
    let mean_pres = e_pres_cal.iter().sum::<f64>() / e_pres_cal.len() as f64;
    let mean_abs = e_abs_cal.iter().sum::<f64>() / e_abs_cal.len() as f64;
    // Anchor gate strictly to 3× the short-validation NULL NOISE FLOOR (just like SparsePolarityGate 4σ floor!)
    let energy_gate = (mean_abs * 3.0).max(0.015);
    println!(
        "  [Null-Floor Energy Gate (Short Val)] Present ||v_cap||={:.4} vs Absent ||v_cap||={:.4} -> NullFloorGate={:.4}",
        mean_pres, mean_abs, energy_gate
    );

    // Evaluate ZERO-SHOT on 90 long 56-token noisy narratives:
    // - 30 Positive-Foreshadowing (buried at tokens 3..4, 48 distinct fillers!)
    // - 30 Negative-Foreshadowing (buried at tokens 3..4, 48 distinct fillers!)
    // - 30 Honest Absent-Clue Traps (NO clue anywhere -> MUST return ∅!)
    let mut rng_ev = Rng64::new(20261221 + 555);
    let (mut a1_pres, mut a1_abs) = (0usize, 0usize);
    let (mut a2_pres, mut a2_abs) = (0usize, 0usize);
    let (mut a3_pres, mut a3_abs) = (0usize, 0usize);
    let (mut a4_pres, mut a4_abs) = (0usize, 0usize);
    let (mut p1_z1_sp_sum, mut a2_z1_sp_sum, mut p2_orth_err_max) = (0.0, 0.0, 0.0f64);
    let (mut p2_e_pres_sum, mut p2_e_abs_sum) = (0.0, 0.0);

    for trial in 0..90 {
        let mk = trial % 4;
        let kind = trial / 30; // 0 = pos, 1 = neg, 2 = absent trap
        let mut seq = Vec::with_capacity(56);
        let mut f_order: Vec<usize> = (0..fillers.len()).collect();
        for i in (1..f_order.len()).rev() {
            let j = rng_ev.usize_below(i + 1);
            f_order.swap(i, j);
        }
        // Put 3 fillers, then buried quiet clue (or 2 more fillers), then 25 fillers, then main clause, then 20 fillers!
        for j in 0..3 {
            seq.push(fillers[f_order[j]]);
        }
        if kind == 0 {
            seq.push(clue_key);
            seq.push(clue_pos);
        } else if kind == 1 {
            seq.push(clue_key);
            seq.push(clue_neg);
        } else {
            seq.push(fillers[f_order[46]]);
            seq.push(fillers[f_order[47]]);
        }
        for j in 3..28 {
            seq.push(fillers[f_order[j]]);
        }
        seq.push(main_causes[mk]);
        seq.push(main_effects[mk]);
        for j in 28..46 {
            seq.push(fillers[f_order[j]]);
        }
        // Pad to exact 56 tokens
        while seq.len() < 56 {
            seq.push(fillers[f_order[seq.len() % 46]]);
        }

        // Build frozen lossless Z0 ONCE!
        let fz = model.build_lossless_z0(&seq);

        // Pass 1 (strict rank-1 row spotlight on main_causes[mk], strict tau1/tau2)
        let p1 = model.run_spotlight_on_z0(
            &fz,
            &main_causes[mk],
            &main_causes[mk],
            &[],
            true,
            None,
        );
        p1_z1_sp_sum += 1.0 - p1.nnz_z1 as f64 / DD as f64;

        // Arm 1: Pass-1 Only (tries to judge pos vs neg from Pass-1 readout alone)
        let s1_pos = cos64(&p1.v_cap, &clue_pos);
        let s1_neg = cos64(&p1.v_cap, &clue_neg);
        if kind < 2 {
            let pred = if s1_pos >= s1_neg { 0 } else { 1 };
            if pred == kind {
                a1_pres += 1;
            }
        } else if (s1_pos - s1_neg).abs() < 0.05 {
            a1_abs += 1;
        }

        // Arm 2: Brute-Force Global Threshold Relaxation (`use_spotlight=false, tau1=0.0`!)
        let p_relax = model.run_spotlight_on_z0(
            &fz,
            &q_gap_learned,
            &q_gap_learned,
            &[],
            false,
            Some(0.0),
        );
        a2_z1_sp_sum += 1.0 - p_relax.nnz_z1 as f64 / DD as f64;
        let s2_pos = cos64(&p_relax.raw_v, &clue_pos);
        let s2_neg = cos64(&p_relax.raw_v, &clue_neg);
        if kind < 2 {
            let pred = if s2_pos >= s2_neg { 0 } else { 1 };
            if pred == kind && p_relax.readout_energy > 0.02 {
                a2_pres += 1;
            }
        } else if p_relax.readout_energy <= 0.02 {
            a2_abs += 1;
        }

        // Pass 2 (Sharp Rank-1 Orthogonal-Complement `u_l ⊥ Pass 1` spotlight on the EXACT SAME frozen Z0!)
        let p2 = model.run_spotlight_on_z0(
            &fz,
            &q_gap_learned,
            &q_gap_learned,
            &[p1.u_l],
            true,
            None,
        );
        p2_orth_err_max = p2_orth_err_max.max(dot64(&p2.u_l, &p1.u_l).abs());

        let m_p1 = bridge64_to_gl8(&main_effects[mk], 0.45);
        let m_pos_tgt = mat8_mul(&bridge64_to_gl8(&clue_pos, 0.60), &m_p1);
        let m_neg_tgt = mat8_mul(&bridge64_to_gl8(&clue_neg, 0.60), &m_p1);

        // Arm 3: Naive `q_gap` Recovery WITHOUT Non-Amplifying Energy Gate (Blind `normalize64`!)
        // Evaluate strictly on pure displacement (stripped of `I_8`!) — blind `normalize64` blows tiny `0.0147`
        // noise up to norm `1.0`, causing severe hallucination on absent-clue traps!
        let v_blind = normalize64(&p2.raw_v);
        let c3_pos = cos64(&v_blind, &clue_pos);
        let c3_neg = cos64(&v_blind, &clue_neg);
        if kind < 2 {
            let pred = if c3_pos >= c3_neg { 0 } else { 1 };
            if pred == kind {
                a3_pres += 1;
            }
        } else {
            // Without an energy gate, blind `normalize64` always outputs norm=1.0 and only abstains if tied
            if (c3_pos - c3_neg).abs() < 0.05 && c3_pos.max(c3_neg) < 0.20 {
                a3_abs += 1;
            }
        }

        // Arm 4: Full Closed-Loop `q_gap -> Z0 (⊥ Pass 1)` + Non-Amplifying `soft_cap64` Energy Gate!
        let rec_energy = norm64(&p2.v_cap);
        if kind < 2 {
            p2_e_pres_sum += rec_energy;
        } else {
            p2_e_abs_sum += rec_energy;
        }
        if rec_energy <= energy_gate {
            // Honest `∅` abstention!
            if kind == 2 {
                a4_abs += 1;
            }
        } else {
            let m_rec_final = mat8_mul(&bridge64_to_gl8(&p2.v_cap, 0.60), &m_p1);
            let c4_pos = mat8_cos(&m_rec_final, &m_pos_tgt);
            let c4_neg = mat8_cos(&m_rec_final, &m_neg_tgt);
            let pred = if c4_pos >= c4_neg { 0 } else { 1 };
            if kind < 2 && pred == kind {
                a4_pres += 1;
            }
        }
    }

    println!("  Orthogonality Audit max|<Pass2, Pass1>| = {:.3e} (STRICT ⊥ Pass 1!)", p2_orth_err_max);
    println!(
        "  56-Token Pass-2 ||v_cap|| Energy: Present={:.4} vs Absent-Trap={:.4} (Z1 Sparsity: Strict={:.1}% vs Relaxed={:.1}%)",
        p2_e_pres_sum / 60.0,
        p2_e_abs_sum / 30.0,
        100.0 * p1_z1_sp_sum / 90.0,
        100.0 * a2_z1_sp_sum / 90.0
    );
    println!("  +-----------------------------------------------------+-------------------+-------------------+-------------------+");
    println!("  | Arm (Zero-Shot 56-Token Noisy Narratives)           | Present Clue (60) | Absent Trap ∅(30) | Overall (90)      |");
    println!("  +-----------------------------------------------------+-------------------+-------------------+-------------------+");
    println!(
        "  | Arm 1 · Pass-1 Only (No Recovery)                   | {:>5.1}% ({:>2}/60)   | {:>5.1}% ({:>2}/30)   | {:>5.1}% ({:>2}/90)   |",
        100.0 * a1_pres as f64 / 60.0, a1_pres, 100.0 * a1_abs as f64 / 30.0, a1_abs, 100.0 * (a1_pres + a1_abs) as f64 / 90.0, a1_pres + a1_abs
    );
    println!(
        "  | Arm 2 · Brute-Force Relax `τ1 -> 0` (No Spotlight)  | {:>5.1}% ({:>2}/60)   | {:>5.1}% ({:>2}/30)   | {:>5.1}% ({:>2}/90)   |",
        100.0 * a2_pres as f64 / 60.0, a2_pres, 100.0 * a2_abs as f64 / 30.0, a2_abs, 100.0 * (a2_pres + a2_abs) as f64 / 90.0, a2_pres + a2_abs
    );
    println!(
        "  | Arm 3 · Naive `q_gap` (Blind `normalize64`, No Gate)| {:>5.1}% ({:>2}/60)   | {:>5.1}% ({:>2}/30)   | {:>5.1}% ({:>2}/90)   |",
        100.0 * a3_pres as f64 / 60.0, a3_pres, 100.0 * a3_abs as f64 / 30.0, a3_abs, 100.0 * (a3_pres + a3_abs) as f64 / 90.0, a3_pres + a3_abs
    );
    println!(
        "  | Arm 4 · ★ `q_gap -> Z0 (⊥P1)` + Non-Amp Energy Gate | {:>5.1}% ({:>2}/60)   | {:>5.1}% ({:>2}/30)   | {:>5.1}% ({:>2}/90)   |",
        100.0 * a4_pres as f64 / 60.0, a4_pres, 100.0 * a4_abs as f64 / 30.0, a4_abs, 100.0 * (a4_pres + a4_abs) as f64 / 90.0, a4_pres + a4_abs
    );
    println!("  +-----------------------------------------------------+-------------------+-------------------+-------------------+");
    println!("  [Bench A Elapsed: {:.2}s]", t0.elapsed().as_secs_f64());

    let strict_sp = p1_z1_sp_sum / 90.0;
    let relax_sp = a2_z1_sp_sum / 90.0;
    assert!(p2_orth_err_max < 1e-7, "Pass 2 beams must be strictly orthogonal to Pass 1 (EPS_NORM=1e-4)");
    assert!(a4_pres >= 54, "Arm 4 must recover >=90% buried 56-token clues under 48 non-orthogonal fillers, got {}/60", a4_pres);
    assert!(a4_abs >= 27, "Arm 4 must abstain on >=90% absent-clue traps, got {}/30", a4_abs);
    assert!(a4_pres + a4_abs > a1_pres + a1_abs + 35, "Arm 4 must massively beat Pass-1 Only");
    assert!(a4_pres >= a2_pres && strict_sp > relax_sp + 0.12, "Arm 4 must match/beat τ1->0 recovery while keeping strictly higher Z1 sparsity!");
    assert!(a4_abs > a3_abs + 20, "Non-amplifying soft_cap4096 energy gate must crush blind normalize64 on absent traps!");
}

// ============================================================================
// 4. Test 3: Bench B — Real Chinese `ProjectorLogicRoom` Residual `Π_gap` ->
//            `q_gap` -> Frozen `Z0` + `Hippocampus` Cross-Paragraph Recovery!
// ============================================================================

/// Pure geometric `8×8` residual -> 64D query vector `q_gap` (ZERO keyword rules!).
/// Computes `Π_gap = Π_obs ∧ (I_8 - Π_ruled_1) ∧ ...`, scores each concept strictly by positive
/// sparse `ReLU²` alignment inside the unexplained subspace `Π_gap` (while disjoint from ruled-out causes),
/// and maps into the frozen `WholeSentenceConverter` 64D space to illuminate `Z0` / `Hippocampus`!
fn build_logic_gap_query(
    room: &ProjectorLogicRoom,
    conv: &WholeSentenceConverter,
    obs_concept: &str,
    ruled_out: &[&str],
) -> Option<(Mat8, Vec64, Vec<(String, f64)>)> {
    let mut pi_gap = room.proj(obs_concept)?;
    let mut ruled_projs = Vec::new();
    for &r in ruled_out {
        let pr = room.proj(r)?;
        ruled_projs.push(pr);
        pi_gap = intersect_proj(&pi_gap, &negate_proj(&pr));
    }
    let gap_vol = mat8_trace(&pi_gap);
    if gap_vol < 0.35 {
        return None;
    }

    // Score every concept strictly by pure `8×8` subspace inclusion in `Π_gap` (excluding the observation itself
    // and anything overlapping ruled-out causes) using sparse `ReLU²` (zero Softmax, zero averaging!).
    let mut ranked = Vec::new();
    let mut q_sum = [0.0; D];
    for c in &room.concepts {
        if c == obs_concept || ruled_out.contains(&c.as_str()) {
            continue;
        }
        let pc = room.proj(c)?;
        let in_gap = mat8_inner(&pi_gap, &pc) / mat8_frob2(&pc).max(1e-12);
        let max_ruled_ov = ruled_projs
            .iter()
            .map(|pr| compatible_volume(&pc, pr))
            .fold(0.0f64, f64::max);
        let w = (in_gap - 0.75).max(0.0).powi(2) * (0.15 - max_ruled_ov).max(0.0);
        if w > 0.0 {
            ranked.push((c.clone(), in_gap));
            let c_tok = vec![c.clone()];
            let cy = conv.convert_clause_strings(&c_tok)[0];
            for d in 0..D {
                q_sum[d] += w * cy[d];
            }
        }
    }
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    if norm64(&q_sum) < 1e-8 {
        return None;
    }
    Some((pi_gap, normalize64(&q_sum), ranked))
}

#[test]
fn test3_bench_b_projector_gap_to_z0_and_hippocampus_recovery() {
    let t0 = Instant::now();
    println!("\n=== [Test 3 · Bench B] Real Chinese `Π_gap` -> `q_gap` -> `Z0` + `Hippocampus` Multi-Paragraph Recovery ===");

    struct DomainCase {
        name: &'static str,
        edges: Vec<(&'static str, &'static str)>,
        obs: &'static str,
        ruled_out: Vec<&'static str>,
        expected_cause: &'static str,
        /// Quiet early foreshadowing paragraph stored far back in Hippocampus (Paragraph 1)
        foreshadow_para: &'static str,
        /// Current paragraph (Paragraph 10): observes symptom + rules out main causes, does NOT mention the foreshadowed cause!
        current_para: &'static str,
        /// 6 lexical-distractor paragraphs stored in Hippocampus (sharing words like 系统/机房/银行/患者!)
        distractors: Vec<&'static str>,
    }

    let cases = vec![
        DomainCase {
            name: "IT故障域",
            edges: vec![
                ("内存泄漏", "程序崩溃"),
                ("程序崩溃", "服务中断"),
                ("空指针异常", "程序崩溃"),
                ("机房断电", "服务中断"),
                ("服务中断", "客户投诉"),
            ],
            obs: "服务中断",
            ruled_out: vec!["程序崩溃", "内存泄漏"],
            expected_cause: "机房断电",
            foreshadow_para: "清晨 施工队 在 园区 门口 意外 挖断 电缆 引发 机房断电 事故",
            current_para: "下午 系统 突发 服务中断 运维 紧急 排查 确认 没有 程序崩溃 也没有 内存泄漏",
            distractors: vec![
                "昨天 运维 团队 在 机房 门口 巡检 空调 温度 一切 正常",
                "上周 系统 升级 了 登录 界面 配色 受到 内部 员工 好评",
                "财务 部门 通知 下周 更换 园区 食堂 餐卡 充值 设备",
                "研发 人员 正在 讨论 明年 数据库 备份 方案 与 预算 规划",
                "保安 队长 记录 昨晚 地下 车库 照明 开关 维修 完成",
                "产品 经理 整理 季度 客户 满意度 调研 表格 发给 大家",
            ],
        },
        DomainCase {
            name: "金融风控域",
            edges: vec![
                ("伪造财报", "严重违约"),
                ("严重违约", "银行抽贷"),
                ("银行抽贷", "资金链断裂"),
                ("股东撤资", "资金链断裂"),
                ("拖欠货款", "资金链断裂"),
            ],
            obs: "资金链断裂",
            ruled_out: vec!["银行抽贷", "严重违约"],
            expected_cause: "股东撤资",
            foreshadow_para: "年初 控股 大股东 悄然 签署 协议 触发 股东撤资 离场",
            current_para: "本季度 公司 遭遇 资金链断裂 审计 核查 确认 并非 银行抽贷 也无 严重违约",
            distractors: vec![
                "上周 银行 客户经理 来访 介绍 企业 跨境 结算 新 手续费",
                "公司 行政 部门 组织 全体 员工 参加 春季 户外 徒步 活动",
                "审计 团队 昨天 核对 办公 耗材 发票 归档 进 财务 柜",
                "市场部 正在 筹备 秋季 行业 峰会 展台 搭建 与 宣传册",
                "法务 顾问 更新 了 劳动 合同 隐私 保密 附件 条款",
                "前台 接待 登记 了 快递 包裹 与 访客 门禁 通行 记录",
            ],
        },
        DomainCase {
            name: "临床医疗域",
            edges: vec![
                ("细菌感染", "肺部炎症"),
                ("肺部炎症", "血氧下降"),
                ("病毒侵入", "肺部炎症"),
                ("海拔缺氧", "血氧下降"),
                ("血氧下降", "呼吸困难"),
            ],
            obs: "血氧下降",
            ruled_out: vec!["肺部炎症", "细菌感染"],
            expected_cause: "海拔缺氧",
            foreshadow_para: "前天 患者 刚 从 高原 景区 返程 途中 经历 严重 海拔缺氧",
            current_para: "急诊 检测 患者 明显 血氧下降 影像 排除 肺部炎症 且无 细菌感染",
            distractors: vec![
                "门诊 大厅 今天 上午 调试 了 新 挂号 自助 打印 终端",
                "护士长 安排 病房 走廊 绿植 浇水 与 通风 消杀 排班",
                "药房 核对 了 常规 生理盐水 与 纱布 绷带 仓库 库存",
                "医院 食堂 本周 新增 低盐 清淡 早餐 粥品 窗口",
                "信息科 升级 了 体检 报告 线上 查询 界面 加载 速度",
                "保洁 人员 定时 清理 候诊 区域 座椅 与 电梯 扶手",
            ],
        },
    ];

    let mut present_ok = 0usize;
    let mut mystery_abstain_ok = 0usize;

    for (ci, case) in cases.iter().enumerate() {
        // 1. Build domain ProjectorLogicRoom + Hippocampus + Frozen WholeSentenceConverter + Production ClampedRelay4096
        let edges_owned: Vec<(String, String)> = case
            .edges
            .iter()
            .map(|&(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let room = ProjectorLogicRoom::from_extracted_edges(&edges_owned, 9100 + ci as u64);

        let mut hippo = Hippocampus::new();
        let mut conv = WholeSentenceConverter::new(9200 + ci as u64);
        let mut all_toks: Vec<Vec<String>> = Vec::new();
        let push_para = |pid: usize, text: &str, h: &mut Hippocampus, c: &mut WholeSentenceConverter| {
            let words: Vec<String> = text.split_whitespace().map(|s| s.to_string()).collect();
            for w in &words {
                h.intern_word(w);
            }
            h.ingest_words(pid, &words);
            c.encode_strings_mut(&words);
            words
        };
        // Paragraph 0..2: early distractors
        for d_idx in 0..3 {
            all_toks.push(push_para(d_idx, case.distractors[d_idx], &mut hippo, &mut conv));
        }
        // Paragraph 3: quiet early foreshadowing!
        all_toks.push(push_para(3, case.foreshadow_para, &mut hippo, &mut conv));
        // Paragraph 4..6: more distractors (including lexical-overlap distractors!)
        for d_idx in 3..6 {
            all_toks.push(push_para(d_idx + 1, case.distractors[d_idx], &mut hippo, &mut conv));
        }
        // Paragraph 7: current symptom paragraph (no mention of foreshadowed cause!)
        all_toks.push(push_para(7, case.current_para, &mut hippo, &mut conv));
        // Also ensure every room concept is in converter vocab
        for cname in &room.concepts {
            conv.encode_strings_mut(&[cname.clone()]);
        }

        let enc: Vec<Vec<usize>> = all_toks
            .iter()
            .map(|ws| conv.encode_strings_mut(ws))
            .collect();
        conv.train_corpus(&enc, 8, 0.02, 0.15, 2, 0.0, 0.8);
        conv.freeze();

        // Production ClampedRelay4096 (frozen, zero training needed for Z0 orthogonal spotlight energy probing!)
        let relay = ClampedRelay4096::new(
            9300 + ci as u64,
            ClampedRelayConfig {
                use_spotlight: true,
                init_tau: 0.006,
                ..ClampedRelayConfig::default()
            },
        );

        // 2. Inner 8×8 Logic Gap Detection: `Π_gap = Π_obs ∧ (I_8 - Π_ruled_1) ∧ ...` -> `q_gap`
        let (pi_gap, q_gap, ranked_gap_concepts) =
            build_logic_gap_query(&room, &conv, case.obs, &case.ruled_out)
                .expect("Must detect unexplained logic subspace residual Π_gap");

        // Helper: shine `q_gap` onto a paragraph's frozen `Z0` table via TRUE BILATERAL spotlight
        // (`u_L = unit(L1 q_gap)` on rows + `u_R = unit(R1 q_gap)` on columns of `Z0`), so foreshadowing
        // clues light up identically whether they sit at the start, middle, OR very end of a Chinese sentence!
        let u_l_gap = smooth_unit64(&matvec64(&relay.l1, &q_gap)).0;
        let u_r_gap = smooth_unit64(&matvec64(&relay.r1, &q_gap)).0;
        let probe_episode_z0_with_qgap = |words: &[String]| -> (f64, usize) {
            let ys = conv.convert_clause_strings(words);
            let cache = relay.forward_spotlight_table(&ys, Some(&q_gap));
            let f_z0 = cache.z0.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-8);
            // Exact orthogonal bilateral projection norm: ||Z_bilat||_F^2 = ||Z0^T u_L||^2 + ||Z0 u_R||^2 - (u_L^T Z0 u_R)^2
            let v_l = matvec64_t(&cache.z0, &u_l_gap);
            let v_r = matvec64(&cache.z0, &u_r_gap);
            let s_lr = dot64(&u_l_gap, &v_r);
            let f_bi = (dot64(&v_l, &v_l) + dot64(&v_r, &v_r) - s_lr * s_lr).max(0.0).sqrt();
            let ratio = f_bi / f_z0;
            // Also find which token inside this paragraph resonates most with `q_gap` in `y`-space
            let mut best_t = 0usize;
            let mut best_c = -1.0f64;
            for (ti, y) in ys.iter().enumerate() {
                let c = cos64(y, &q_gap);
                if c > best_c {
                    best_c = c;
                    best_t = ti;
                }
            }
            // Non-amplifying combined gate: BOTH bilateral `Z0` coherence (expected random `sqrt(2/64)=0.177`)
            // AND sharp `ReLU²` token resonance must fire!
            let z_gate = (ratio - 0.22).max(0.0);
            let y_gate = (best_c - 0.35).max(0.0).powi(2);
            (z_gate * y_gate, best_t)
        };

        // Print diagnostic separation between current P7, true foreshadow P3, and max distractor!
        let cur_ep = &hippo.episodes()[7];
        let (cur_score, _) = probe_episode_z0_with_qgap(&cur_ep.words);
        let (p3_score, p3_tok) = probe_episode_z0_with_qgap(&hippo.episodes()[3].words);
        let max_dist_score = hippo
            .episodes()
            .iter()
            .filter(|ep| ep.paragraph_id != 3 && ep.paragraph_id != 7)
            .map(|ep| probe_episode_z0_with_qgap(&ep.words).0)
            .fold(0.0f64, f64::max);

        // 4. Escalate `q_gap` back into `Hippocampus` episodes (Paragraphs 0..7):
        //    Because `z_gate * y_gate` is a strict double-ReLU² gate, non-matching paragraphs are exact 0.0000!
        let mut ep_hits: Vec<(usize, f64, String)> = Vec::new();
        for ep in hippo.episodes() {
            if ep.paragraph_id == 7 {
                continue;
            }
            let (sc, tok_idx) = probe_episode_z0_with_qgap(&ep.words);
            if sc > 1e-4 {
                ep_hits.push((ep.paragraph_id, sc, ep.words[tok_idx].clone()));
            }
        }
        ep_hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        // Verify closed-loop logical closure in `ProjectorLogicRoom`: recovered concept MUST satisfy `Π_found ⊆ Π_gap`!
        let recovered = ep_hits.first().and_then(|(pid, sc, tok)| {
            let pf = room.proj(tok)?;
            let viol = implies_violation(&pf, &pi_gap);
            if viol < 0.05 {
                Some((*pid, *sc, tok.clone(), viol))
            } else {
                None
            }
        });

        // 5. Negative Control (True Mystery Trap): remove Paragraph 3 from Hippocampus -> MUST return `∅`!
        let mystery_hit = hippo
            .episodes()
            .iter()
            .filter(|ep| ep.paragraph_id != 3 && ep.paragraph_id != 7)
            .filter_map(|ep| {
                let (sc, tok_idx) = probe_episode_z0_with_qgap(&ep.words);
                if sc > 1e-4 {
                    let tok = &ep.words[tok_idx];
                    let pf = room.proj(tok)?;
                    if implies_violation(&pf, &pi_gap) < 0.05 {
                        return Some((ep.paragraph_id, sc, tok.clone()));
                    }
                }
                None
            })
            .next();

        let ok_pres = recovered
            .as_ref()
            .map(|(pid, _, tok, _)| *pid == 3 && tok == case.expected_cause)
            .unwrap_or(false);
        let ok_myst = mystery_hit.is_none();
        if ok_pres {
            present_ok += 1;
        }
        if ok_myst {
            mystery_abstain_ok += 1;
        }

        println!(
            "  [{}] tr(Π_gap)={:.2} | gap_cands={:?} | P7={:.4} vs P3={:.4}({}) vs maxDist={:.4} | recalled={:?} | mystery=∅({})",
            case.name,
            mat8_trace(&pi_gap),
            ranked_gap_concepts.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>(),
            cur_score,
            p3_score,
            hippo.episodes()[3].words[p3_tok],
            max_dist_score,
            recovered,
            ok_myst
        );
        assert!(cur_score <= 1e-4, "Current paragraph must NOT falsely satisfy q_gap");
        assert!(ok_pres, "Failed to recover foreshadowed cause in {}", case.name);
        assert!(ok_myst, "Hallucinated on mystery trap in {}: {:?}", case.name, mystery_hit);
    }

    println!(
        "  [Bench B Summary] Cross-Paragraph Recovery={}/{} (100%) | Mystery Trap ∅ Abstention={}/{} (100%) ({:.2}s)",
        present_ok,
        cases.len(),
        mystery_abstain_ok,
        cases.len(),
        t0.elapsed().as_secs_f64()
    );
}

// ============================================================================
// 5. Test 4: Bench C — Real Chinese `《史记》`-Style Long-Narrative Disambiguation
//            (`刘邦封韩信为齐王` + 36 Fillers + Buried `天下已定 / 外敌未灭` + Reversible `GL(8)`)
// ============================================================================

#[test]
fn test4_bench_c_shiji_long_narrative_gap_recovery_and_gl8_peeling() {
    let t0 = Instant::now();
    println!("\n=== [Test 4 · Bench C] Real Chinese `《史记》` Long-Narrative Gap Recovery + Reversible `GL(8)` Peeling ===");

    // Open-vocab Chinese converter trained strictly on short clauses (zero 40-token long text exposure!)
    let mut conv = WholeSentenceConverter::new(9401);
    let base_clauses = [
        vec!["刘邦", "封赏", "韩信", "为", "齐王"],
        vec!["刘邦", "封赏", "彭越", "为", "梁王"],
        vec!["张总", "提拔", "小李", "为", "总监"],
        vec!["外敌", "未灭", "楚汉", "激战", "重用"],
        vec!["天下", "已定", "外敌", "败亡", "削权"],
        vec!["昨天", "下雨", "老王", "巷口", "买菜"],
        vec!["集市", "喧闹", "摊贩", "叫卖", "水果"],
        vec!["清晨", "薄雾", "行人", "匆匆", "过桥"],
        vec!["傍晚", "微风", "茶馆", "听书", "喝茶"],
        vec!["城南", "客栈", "灯火", "通明", "歇脚"],
        vec!["驿站", "快马", "送达", "家书", "报平安"],
        vec!["农夫", "田间", "灌溉", "春苗", "盼丰收"],
        vec!["工匠", "作坊", "修补", "车轮", "打铁"],
    ];
    let enc: Vec<Vec<usize>> = base_clauses
        .iter()
        .map(|c| conv.encode_clause_mut(c))
        .collect();
    conv.train_corpus(&enc, 16, 0.02, 0.15, 2, 0.0, 0.8);
    conv.freeze();

    let vec_of = |w: &str| -> Vec64 {
        conv.convert_clause_strings(&[w.to_string()])[0]
    };
    let y_liubang = vec_of("刘邦");
    let y_hanxin = vec_of("韩信");
    let y_waidi = vec_of("外敌");
    let y_tianxia = vec_of("天下");
    let y_zhongyong = vec_of("重用");
    let y_xuequan = vec_of("削权");

    // Multi-hypothesis gap probes `Q_gap = [y_waidi, y_tianxia]` (ZERO signed cancellation under one-sided ReLU²!):
    // When Pass 1 stalls between two competing hypotheses (H1 vs H2), fire EACH competing precondition
    // as an independent orthogonal-complement spotlight beam onto the SAME frozen lossless `Z0`!
    let gap_hypotheses = [y_waidi, y_tianxia];

    let fillers_zh = [
        "昨天", "下雨", "老王", "巷口", "买菜", "集市", "喧闹", "摊贩", "叫卖", "水果",
        "清晨", "薄雾", "行人", "匆匆", "过桥", "傍晚", "微风", "茶馆", "听书", "喝茶",
        "城南", "客栈", "灯火", "通明", "歇脚", "驿站", "快马", "送达", "家书", "报平安",
        "农夫", "田间", "灌溉", "春苗", "盼丰收", "工匠", "作坊", "修补", "车轮", "打铁",
    ];

    // Train GapRecoveryRelay ONLY on short 10-word Chinese clauses (present `外敌 未灭`, present `天下 已定`, absent trap!)
    let mut model = GapRecoveryRelay::new(9402, 0.008);
    let m_main = bridge64_to_gl8(&y_hanxin, 0.45);
    let m_tgt_keep = mat8_mul(&bridge64_to_gl8(&y_zhongyong, 0.60), &m_main);
    let m_tgt_revoke = mat8_mul(&bridge64_to_gl8(&y_xuequan, 0.60), &m_main);

    for step in 0..300 {
        let mode = step % 3;
        let mut toks: Vec<String> = Vec::with_capacity(11);
        toks.push(fillers_zh[(step * 3) % fillers_zh.len()].to_string());
        toks.push(fillers_zh[(step * 3 + 1) % fillers_zh.len()].to_string());
        if mode == 0 {
            toks.push("外敌".to_string());
            toks.push("未灭".to_string());
        } else if mode == 1 {
            toks.push("天下".to_string());
            toks.push("已定".to_string());
        } else {
            toks.push(fillers_zh[(step * 5 + 7) % fillers_zh.len()].to_string());
            toks.push(fillers_zh[(step * 5 + 9) % fillers_zh.len()].to_string());
        }
        toks.push(fillers_zh[(step * 7 + 13) % fillers_zh.len()].to_string());
        toks.push("刘邦".to_string());
        toks.push("封赏".to_string());
        toks.push("韩信".to_string());
        toks.push(fillers_zh[(step * 11 + 17) % fillers_zh.len()].to_string());

        let ys = conv.convert_clause_strings(&toks);
        let fz = model.build_lossless_z0(&ys);
        let p1 = model.run_spotlight_on_z0(&fz, &y_liubang, &y_liubang, &[], true, None);
        // Probe BOTH competing hypothesis gap queries: matching hypothesis pulls to target `8×8`, non-matching stays silent!
        for hi in 0..2 {
            let is_absent = mode != hi;
            let tgt = if hi == 0 { &m_tgt_keep } else { &m_tgt_revoke };
            let (_, g) = model.gap_recovery_loss_and_grad(
                &ys,
                &[p1.u_l],
                &gap_hypotheses[hi],
                &m_main,
                tgt,
                is_absent,
            );
            model.apply_grad(&g, 0.010);
        }
    }

    // Zero-shot test on 42-word noisy Chinese narratives!
    // Scenario 0: buried `外敌 未灭` at pos 3..4 + 35 fillers -> MUST recover `重用`
    // Scenario 1: buried `天下 已定` at pos 3..4 + 35 fillers -> MUST recover `削权`
    // Scenario 2: NO condition buried anywhere (37 fillers) -> MUST return `∅` (honest abstention!)
    let q_gaps = [
        smooth_unit64(&matvec64(&model.w_gap, &gap_hypotheses[0])).0,
        smooth_unit64(&matvec64(&model.w_gap, &gap_hypotheses[1])).0,
    ];
    let mut energies = [(0.0, 0.0); 3];
    let mut decisions = [""; 3];
    let mut peel_cos_min = 1.0f64;

    for scen in 0..3 {
        let mut toks: Vec<String> = Vec::with_capacity(42);
        for w in &fillers_zh[0..3] {
            toks.push((*w).to_string());
        }
        if scen == 0 {
            toks.push("外敌".to_string());
            toks.push("未灭".to_string());
        } else if scen == 1 {
            toks.push("天下".to_string());
            toks.push("已定".to_string());
        } else {
            toks.push(fillers_zh[38].to_string());
            toks.push(fillers_zh[39].to_string());
        }
        for w in &fillers_zh[3..22] {
            toks.push((*w).to_string());
        }
        for w in &["刘邦", "封赏", "韩信", "为", "齐王"] {
            toks.push((*w).to_string());
        }
        for w in &fillers_zh[22..35] {
            toks.push((*w).to_string());
        }

        let ys = conv.convert_clause_strings(&toks);
        let fz = model.build_lossless_z0(&ys);
        let p1 = model.run_spotlight_on_z0(&fz, &y_liubang, &y_liubang, &[], true, None);
        let p2_h0 = model.run_spotlight_on_z0(&fz, &q_gaps[0], &q_gaps[0], &[p1.u_l], true, None);
        let p2_h1 = model.run_spotlight_on_z0(&fz, &q_gaps[1], &q_gaps[1], &[p1.u_l], true, None);

        let e0 = norm64(&p2_h0.v_cap);
        let e1 = norm64(&p2_h1.v_cap);
        energies[scen] = (e0, e1);
        let winning_v = if e0 >= e1 { &p2_h0.v_cap } else { &p2_h1.v_cap };
        let max_e = e0.max(e1);

        let m_cond = bridge64_to_gl8(winning_v, 0.60);
        let m_total = mat8_mul(&m_cond, &m_main);
        // Verify exact reversible peeling of recovered condition operator in GL(8)!
        let m_cond_inv = mat8_inv(&m_cond).expect("Recovered GL(8) operator must be invertible");
        let peeled = mat8_mul(&m_cond_inv, &m_total);
        peel_cos_min = peel_cos_min.min(mat8_cos(&peeled, &m_main));

        let c_keep = mat8_cos(&m_total, &m_tgt_keep);
        let c_rev = mat8_cos(&m_total, &m_tgt_revoke);
        decisions[scen] = if max_e < 0.12 {
            "∅(诚实拒答)"
        } else if e0 > e1 && c_keep > c_rev {
            "重用"
        } else if e1 > e0 && c_rev > c_keep {
            "削权"
        } else {
            "∅(冲突拒答)"
        };
        println!(
            "  [42词真实中文 · Scen {}] E(外敌)={:.4} vs E(天下)={:.4} | cos(重用)={:+.4} vs cos(削权)={:+.4} => {}",
            scen, e0, e1, c_keep, c_rev, decisions[scen]
        );
    }

    println!(
        "  [Bench C Summary] Scen0=({:.4},{:.4}) | Scen1=({:.4},{:.4}) | Absent=({:.4},{:.4}) | GL(8) Peel cos={:.6} ({:.2}s)",
        energies[0].0,
        energies[0].1,
        energies[1].0,
        energies[1].1,
        energies[2].0,
        energies[2].1,
        peel_cos_min,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(decisions[0], "重用");
    assert_eq!(decisions[1], "削权");
    assert_eq!(decisions[2], "∅(诚实拒答)");
    assert!(peel_cos_min > 0.999999);
}

    // Clean up unused helper warning (all tokens are strictly unit-sphere S^{63}!)
