//! Decoupled Semantic Bridge (`M_sem · (I + P[rb])`) + Leave-One-Out Causal Impact `Δ`
//! + Saturation Auto-Shelling Pool + Progress-Driven (`ΔProgress`) Shell Routing.
//!
//! Core verified invariants (see `docs/HERMITCRAB_V2_TWO_LAYER_DESIGN.md`):
//! 1. **Decoupled Semantic Bridge**: `r_sem = smooth_unit64(W_br · deck)` contains ZERO additive
//!    positional bucket bias `v_edge_rel[rb]`. Positional/directional transport is factored strictly
//!    into the `8×8` right-operator `Z = (I_8 + M(v_edge_rel[rb])) · X_src`, `raw_eq = M(r_sem) · Z`.
//! 2. **Pure `O(n)` Leave-One-Out Causal Impact `Δ`** (ZERO static DF-IDF, ZERO manual word lists):
//!    - High-frequency polarity/voice switches (`不是 / 没 / 被`) are exempted from frequency penalty
//!      during rotating-mask training, while `W_pred` naturally learns syntactic predictability.
//!    - At readout, dropping each token `k` (`S \ {k}`) computes contextual self-surprisal `I_surp(k)`
//!      and true causal flip `Δ_eq(k) + Δ_end(k)`, yielding `w_loo(k) = ReLU²(I_surp · √(Δ_eq + Δ_end))`.
//! 3. **Growth Axis (`SaturationShellPool`)**: Unsupervised self-anchor crowding drift
//!    (`a_err - min_a_err > delta_sat`) triggers rollback to peak snapshot -> `0-bit` freeze ->
//!    spawning a child shell inheriting the parent's coordinate frame (`0.0000%` forgetting!).
//! 4. **Inference Axis (`ΔProgress` Elimination & Early-Stop)**: Each frozen shell scores its
//!    range-narrowing sharpness `cos(u_eq, y_op) - bg_mean`; queries select `1..K` advancing shells
//!    with sparse `ReLU²` weights and score candidates strictly inside each active shell's local space.

use crate::v2::math64::{
    checksum_f64_slice, cos64, dot64, matvec64_unit, smooth_unit64, smooth_unit64_bwd, soft_cap64,
    soft_cap64_bwd, Rng64, Vec64, D, S,
};
use crate::v2::outer_blocks::DEFAULT_EVENT_CAP;

pub const BRIDGE_REL_BUCKETS: usize = 6;
const EPS_BR: f64 = 1e-8;
const SQRT_EPS_BR: f64 = 1e-4;

#[inline]
pub fn bridge_rel_bucket(diff: isize) -> usize {
    if diff <= -4 {
        0
    } else if diff <= -2 {
        1
    } else if diff == -1 {
        2
    } else if diff == 1 {
        3
    } else if diff <= 3 {
        4
    } else {
        5
    }
}

/// Per-token leave-one-out causal diagnostic produced by `compute_loo_causal_weights`.
#[derive(Clone, Debug)]
pub struct TokenLooStats {
    pub pos: usize,
    pub surprisal: f64,
    pub delta_eq: f64,
    pub delta_end: f64,
    pub w_loo: f64,
}

/// Complete ZERO-`<MASK>` bridge readout for one `(sp -> op)` relation inside a single shell.
#[derive(Clone, Debug)]
pub struct BridgeReadout {
    /// Pure decoupled semantic bridge unit vector `r_sem` (ZERO `v_edge_rel[rb]` DC bias).
    pub r_sem: Vec64,
    /// Range-narrowing progress `cos(u_eq, y_op) - mean_{t != sp, op} cos(u_eq, y_t)`.
    pub delta_progress: f64,
    /// Whether the QK attention link `(sp, op)` beats the mean background pair in the same sentence.
    pub qk_link_beat: bool,
    /// Per-token leave-one-out causal diagnostics.
    pub loo_stats: Vec<TokenLooStats>,
}

/// Internal forward cache for one sparse `ReLU²` relative-position QK pass.
pub struct QKPassCache {
    pub inp: Vec<Vec64>,
    pub raw_q: Vec<Vec64>,
    pub u_q: Vec<Vec64>,
    pub den_q: Vec<f64>,
    pub raw_k: Vec<Vec64>,
    pub u_k: Vec<Vec64>,
    pub den_k: Vec<f64>,
    pub v: Vec<Vec64>,
    pub z: Vec<f64>,
    pub p: Vec<f64>,
    pub a: Vec<f64>,
    pub msg: Vec<Vec64>,
    pub pre: Vec<Vec64>,
    pub act: Vec<Vec64>,
    pub h: Vec<Vec64>,
    pub h_den: Vec<f64>,
}

struct BridgeCache {
    src_i: usize,
    tgt_m: usize,
    rb_edge: usize,
    deck: Vec64,
    raw_r: Vec64,
    r_vec: Vec64,
    den_r: f64,
    x_vec: Vec64,
    z_vec: Vec64,
    raw_eq: Vec64,
    den_eq: f64,
    d_u_eq: Vec64,
}

struct StepCache {
    m_pos: usize,
    pass: QKPassCache,
    raw_pred: Vec64,
    den_pred: f64,
    d_u_pred: Vec64,
    bridges: Vec<BridgeCache>,
}

/// Exact analytical gradient accumulator for `DecoupledBridgeQK64`.
pub struct BridgeQKGrad {
    pub w_q: [[f64; D]; D],
    pub w_k: [[f64; D]; D],
    pub w_v: [[f64; D]; D],
    pub w_self: [[f64; D]; D],
    pub w_msg: [[f64; D]; D],
    pub w_pred: [[f64; D]; D],
    pub w_br: [[f64; D]; D],
    pub w_src: [[f64; D]; D],
    pub b_h: Vec64,
    pub b_rel: [f64; BRIDGE_REL_BUCKETS],
    pub v_rel: [Vec64; BRIDGE_REL_BUCKETS],
    pub v_from: [Vec64; BRIDGE_REL_BUCKETS],
    pub v_to: [Vec64; BRIDGE_REL_BUCKETS],
    pub v_edge_rel: [Vec64; BRIDGE_REL_BUCKETS],
    pub q_slot: Vec64,
    pub g_qk: f64,
    pub tau_qk: f64,
    pub gamma_qk: f64,
}

impl BridgeQKGrad {
    pub fn zero_box() -> Box<Self> {
        Box::new(Self {
            w_q: [[0.0; D]; D],
            w_k: [[0.0; D]; D],
            w_v: [[0.0; D]; D],
            w_self: [[0.0; D]; D],
            w_msg: [[0.0; D]; D],
            w_pred: [[0.0; D]; D],
            w_br: [[0.0; D]; D],
            w_src: [[0.0; D]; D],
            b_h: [0.0; D],
            b_rel: [0.0; BRIDGE_REL_BUCKETS],
            v_rel: [[0.0; D]; BRIDGE_REL_BUCKETS],
            v_from: [[0.0; D]; BRIDGE_REL_BUCKETS],
            v_to: [[0.0; D]; BRIDGE_REL_BUCKETS],
            v_edge_rel: [[0.0; D]; BRIDGE_REL_BUCKETS],
            q_slot: [0.0; D],
            g_qk: 0.0,
            tau_qk: 0.0,
            gamma_qk: 0.0,
        })
    }
}

/// Single `~33K`-parameter `64×64` Token-QK + Decoupled `8×8` Semantic Bridge shell.
#[derive(Clone)]
pub struct DecoupledBridgeQK64 {
    pub w_q: [[f64; D]; D],
    pub w_k: [[f64; D]; D],
    pub w_v: [[f64; D]; D],
    pub w_self: [[f64; D]; D],
    pub w_msg: [[f64; D]; D],
    pub w_pred: [[f64; D]; D],
    pub w_br: [[f64; D]; D],
    pub w_src: [[f64; D]; D],
    pub b_h: Vec64,
    pub b_rel: [f64; BRIDGE_REL_BUCKETS],
    pub v_rel: [Vec64; BRIDGE_REL_BUCKETS],
    pub v_from: [Vec64; BRIDGE_REL_BUCKETS],
    pub v_to: [Vec64; BRIDGE_REL_BUCKETS],
    pub v_edge_rel: [Vec64; BRIDGE_REL_BUCKETS],
    pub q_slot: Vec64,
    pub g_qk: f64,
    pub tau_qk: f64,
    pub gamma_qk: f64,
    frozen_checksum: Option<u64>,
}

impl DecoupledBridgeQK64 {
    pub fn new(seed: u64) -> Box<Self> {
        let mut rng = Rng64::new(seed);
        let mut mk = |sc: f64| -> [Vec64; BRIDGE_REL_BUCKETS] {
            let mut a = [[0.0; D]; BRIDGE_REL_BUCKETS];
            for b in 0..BRIDGE_REL_BUCKETS {
                for j in 0..D {
                    a[b][j] = rng.gauss() * sc;
                }
            }
            a
        };
        let v_rel = mk(0.08);
        let v_from = mk(0.08);
        let v_to = mk(0.08);
        let v_edge_rel = mk(0.10);
        Box::new(Self {
            w_q: rng.mat64(0.75),
            w_k: rng.mat64(0.75),
            w_v: rng.mat64(0.55),
            w_self: rng.mat64(0.55),
            w_msg: rng.mat64(0.55),
            w_pred: rng.mat64(0.80),
            w_br: rng.mat64(0.75),
            w_src: rng.mat64(0.85),
            b_h: [0.08; D],
            b_rel: [0.02, 0.08, 0.20, 0.20, 0.08, 0.02],
            v_rel,
            v_from,
            v_to,
            v_edge_rel,
            q_slot: rng.unit_vec64(),
            g_qk: 1.6,
            tau_qk: -0.05,
            gamma_qk: 0.55,
            frozen_checksum: None,
        })
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.gamma_qk * self.gamma_qk + 0.01
    }

    pub fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(8 * D * D + 30 * D);
        for r in &self.w_q { flat.extend_from_slice(r); }
        for r in &self.w_k { flat.extend_from_slice(r); }
        for r in &self.w_v { flat.extend_from_slice(r); }
        for r in &self.w_self { flat.extend_from_slice(r); }
        for r in &self.w_msg { flat.extend_from_slice(r); }
        for r in &self.w_pred { flat.extend_from_slice(r); }
        for r in &self.w_br { flat.extend_from_slice(r); }
        for r in &self.w_src { flat.extend_from_slice(r); }
        flat.extend_from_slice(&self.b_h);
        flat.extend_from_slice(&self.b_rel);
        for v in &self.v_rel { flat.extend_from_slice(v); }
        for v in &self.v_from { flat.extend_from_slice(v); }
        for v in &self.v_to { flat.extend_from_slice(v); }
        for v in &self.v_edge_rel { flat.extend_from_slice(v); }
        flat.extend_from_slice(&self.q_slot);
        flat.push(self.g_qk);
        flat.push(self.tau_qk);
        flat.push(self.gamma_qk);
        checksum_f64_slice(&flat)
    }

    pub fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen_checksum.is_some()
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }

    pub fn frozen_checksum(&self) -> Option<u64> {
        self.frozen_checksum
    }

    /// Restore persisted `frozen_checksum` and verify bit-exact `0-bit` integrity.
    pub fn restore_and_verify_frozen(&mut self, expected: Option<u64>) -> Result<(), String> {
        self.frozen_checksum = expected;
        if let Some(ck) = expected {
            let actual = self.checksum();
            if actual != ck {
                return Err(format!(
                    "DecoupledBridgeQK64 0-bit checksum mismatch: expected {:#x}, got {:#x}",
                    ck, actual
                ));
            }
        }
        Ok(())
    }

    /// Spawn a plastic child shell inheriting this shell's learned coordinate frame
    /// (parent remains strictly `0-bit` frozen!).
    pub fn spawn_child_inheriting_frame(&self) -> Box<Self> {
        let mut child = Box::new(self.clone());
        child.frozen_checksum = None;
        child
    }

    #[inline(never)]
    pub fn forward_qk_pass(&self, inp: &[Vec64]) -> QKPassCache {
        let n = inp.len();
        let (mut raw_q, mut u_q, mut den_q) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut raw_k, mut u_k, mut den_k) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let (rq, uq, dq) = matvec64_unit(&self.w_q, &inp[i]);
            let (rk, uk, dk) = matvec64_unit(&self.w_k, &inp[i]);
            let mut vi = [0.0; D];
            for r in 0..D {
                let mut acc = 0.0;
                for c in 0..D {
                    acc += self.w_v[r][c] * inp[i][c];
                }
                vi[r] = acc;
            }
            raw_q.push(rq);
            u_q.push(uq);
            den_q.push(dq);
            raw_k.push(rk);
            u_k.push(uk);
            den_k.push(dk);
            v.push(vi);
        }
        let gam2 = self.gam2();
        let (mut z, mut p, mut a) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]);
        let mut msg = vec![[0.0; D]; n];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let rb = bridge_rel_bucket(j as isize - i as isize);
                let zij = self.g_qk * dot64(&u_q[i], &u_k[j]) + self.b_rel[rb] - self.tau_qk;
                let pij = zij.max(0.0);
                let aij = (pij * pij) / (pij * pij + gam2);
                let idx = i * n + j;
                z[idx] = zij;
                p[idx] = pij;
                a[idx] = aij;
                if aij > 0.0 {
                    for d in 0..D {
                        msg[i][d] += aij * (v[j][d] + self.v_rel[rb][d]);
                    }
                }
            }
        }
        let (mut pre, mut act, mut h, mut h_den) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for i in 0..n {
            let mut pr = self.b_h;
            for r in 0..D {
                let mut acc = pr[r];
                for c in 0..D {
                    acc += self.w_self[r][c] * inp[i][c] + self.w_msg[r][c] * msg[i][c];
                }
                pr[r] = acc;
            }
            let mut ac = [0.0; D];
            for r in 0..D {
                let rr = pr[r].max(0.0);
                ac[r] = rr * rr;
            }
            let (hi, hdi) = soft_cap64(&ac, DEFAULT_EVENT_CAP);
            pre.push(pr);
            act.push(ac);
            h.push(hi);
            h_den.push(hdi);
        }
        QKPassCache {
            inp: inp.to_vec(),
            raw_q,
            u_q,
            den_q,
            raw_k,
            u_k,
            den_k,
            v,
            z,
            p,
            a,
            msg,
            pre,
            act,
            h,
            h_den,
        }
    }

    #[inline(never)]
    pub fn backprop_qk_pass(
        &self,
        c: &QKPassCache,
        g_h: &[Vec64],
        g_a_ext: &[f64],
        grad: &mut BridgeQKGrad,
    ) -> Vec<Vec64> {
        let n = c.inp.len();
        let gam2 = self.gam2();
        let mut g_inp = vec![[0.0; D]; n];
        let mut g_msg = vec![[0.0; D]; n];
        for i in 0..n {
            if !g_h[i].iter().any(|&v| v != 0.0) {
                continue;
            }
            let g_act = soft_cap64_bwd(&c.act[i], c.h_den[i], DEFAULT_EVENT_CAP, &g_h[i]);
            for r in 0..D {
                if c.pre[i][r] > 0.0 && g_act[r] != 0.0 {
                    let gp = g_act[r] * 2.0 * c.pre[i][r];
                    grad.b_h[r] += gp;
                    for col in 0..D {
                        grad.w_self[r][col] += gp * c.inp[i][col];
                        grad.w_msg[r][col] += gp * c.msg[i][col];
                        g_inp[i][col] += self.w_self[r][col] * gp;
                        g_msg[i][col] += self.w_msg[r][col] * gp;
                    }
                }
            }
        }
        let (mut g_uq, mut g_uk, mut g_v) = (vec![[0.0; D]; n], vec![[0.0; D]; n], vec![[0.0; D]; n]);
        for i in 0..n {
            let has_msg = g_msg[i].iter().any(|&v| v != 0.0);
            let has_ext = (0..n).any(|j| g_a_ext[i * n + j] != 0.0);
            if !has_msg && !has_ext {
                continue;
            }
            for j in 0..n {
                if i == j {
                    continue;
                }
                let idx = i * n + j;
                let aij = c.a[idx];
                let rb = bridge_rel_bucket(j as isize - i as isize);
                let mut da = g_a_ext[idx];
                if has_msg {
                    for d in 0..D {
                        let gm = g_msg[i][d];
                        da += gm * (c.v[j][d] + self.v_rel[rb][d]);
                        if aij > 0.0 {
                            g_v[j][d] += gm * aij;
                            grad.v_rel[rb][d] += gm * aij;
                        }
                    }
                }
                if c.z[idx] > 0.0 && da != 0.0 {
                    let pij = c.p[idx];
                    let den = pij * pij + gam2;
                    let den2 = den * den;
                    let dz = da * (2.0 * pij * gam2 / den2);
                    grad.gamma_qk += da * (-2.0 * self.gamma_qk * pij * pij / den2);
                    grad.b_rel[rb] += dz;
                    grad.tau_qk += -dz;
                    grad.g_qk += dz * dot64(&c.u_q[i], &c.u_k[j]);
                    let d_dot = dz * self.g_qk;
                    for d in 0..D {
                        g_uq[i][d] += d_dot * c.u_k[j][d];
                        g_uk[j][d] += d_dot * c.u_q[i][d];
                    }
                }
            }
        }
        for i in 0..n {
            if g_v[i].iter().any(|&v| v != 0.0) {
                for r in 0..D {
                    let gv = g_v[i][r];
                    for col in 0..D {
                        grad.w_v[r][col] += gv * c.inp[i][col];
                        g_inp[i][col] += self.w_v[r][col] * gv;
                    }
                }
            }
            if g_uq[i].iter().any(|&v| v != 0.0) {
                let grq = smooth_unit64_bwd(&c.raw_q[i], c.den_q[i], &g_uq[i]);
                for r in 0..D {
                    let g = grq[r];
                    for col in 0..D {
                        grad.w_q[r][col] += g * c.inp[i][col];
                        g_inp[i][col] += self.w_q[r][col] * g;
                    }
                }
            }
            if g_uk[i].iter().any(|&v| v != 0.0) {
                let grk = smooth_unit64_bwd(&c.raw_k[i], c.den_k[i], &g_uk[i]);
                for r in 0..D {
                    let g = grk[r];
                    for col in 0..D {
                        grad.w_k[r][col] += g * c.inp[i][col];
                        g_inp[i][col] += self.w_k[r][col] * g;
                    }
                }
            }
        }
        g_inp
    }

    /// Extract pure decoupled semantic bridge operator `r_sem = smooth_unit64(W_br · deck)`
    /// (ZERO additive `v_edge_rel[rb_edge]` DC pedestal).
    #[inline(never)]
    pub fn extract_bridge_deck_and_op(
        &self,
        ys: &[Vec64],
        hs: &[Vec64],
        a_mat: &[f64],
        token_w: &[f64],
        src_i: usize,
        tgt_m: usize,
    ) -> (Vec64, Vec64, Vec64, f64) {
        let n = ys.len();
        let mut deck = [0.0; D];
        for k in 0..n {
            if k == src_i || k == tgt_m {
                continue;
            }
            let s_ik = 0.5 * (a_mat[src_i * n + k] + a_mat[k * n + src_i]);
            let s_mk = 0.5 * (a_mat[tgt_m * n + k] + a_mat[k * n + tgt_m]);
            let wk = ((s_ik * s_mk + EPS_BR).sqrt() - SQRT_EPS_BR) * token_w[k];
            if wk > 0.0 {
                let rb_from = bridge_rel_bucket(k as isize - src_i as isize);
                let rb_to = bridge_rel_bucket(tgt_m as isize - k as isize);
                for d in 0..D {
                    deck[d] += wk * (ys[k][d] + hs[k][d] + self.v_from[rb_from][d] + self.v_to[rb_to][d]);
                }
            }
        }
        let mut raw_r = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D {
                acc += self.w_br[row][col] * deck[col];
            }
            raw_r[row] = acc;
        }
        let (r_vec, den_r) = smooth_unit64(&raw_r);
        (deck, raw_r, r_vec, den_r)
    }

    /// Decoupled unary bridge equation:
    ///   `Z = (I_8 + M(v_edge_rel[rb_edge])) · X_src`, `raw_eq = M(r_sem) · Z`, `u_eq = smooth_unit64(raw_eq)`.
    #[inline(never)]
    pub fn apply_unary_bridge_eq(
        &self,
        r_sem: &Vec64,
        y_src: &Vec64,
        rb_edge: usize,
    ) -> (Vec64, Vec64, Vec64, Vec64, f64) {
        let mut x_vec = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D {
                acc += self.w_src[row][col] * y_src[col];
            }
            x_vec[row] = acc;
        }
        let p_bias = &self.v_edge_rel[rb_edge];
        let mut z_vec = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut sum = x_vec[a * S + c];
                for b in 0..S {
                    sum += p_bias[a * S + b] * x_vec[b * S + c];
                }
                z_vec[a * S + c] = sum;
            }
        }
        let mut raw_eq = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut sum = 0.0;
                for b in 0..S {
                    sum += r_sem[a * S + b] * z_vec[b * S + c];
                }
                raw_eq[a * S + c] = sum;
            }
        }
        let (u_eq, den_eq) = smooth_unit64(&raw_eq);
        (x_vec, z_vec, raw_eq, u_eq, den_eq)
    }

    /// Exact multi-step rotating-mask + decoupled `8×8` unary bridge BPTT loss & analytical gradients.
    #[inline(never)]
    pub fn rotating_bridge_loss_and_grad(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
        targets: &[usize],
        anchors_per_target: &[Vec<usize>],
        negs_per_target: &[Vec<Vec64>],
    ) -> (f64, Box<BridgeQKGrad>) {
        let n = ys.len();
        let r_cnt = targets.len();
        let mut grad = BridgeQKGrad::zero_box();
        if r_cnt == 0 || n < 2 {
            return (0.0, grad);
        }

        let mut total_loss = 0.0;
        let mut s_cur: Vec<Vec64> = ys.to_vec();
        let mut step_caches = Vec::with_capacity(r_cnt);
        for r in 0..r_cnt {
            let m_pos = targets[r];
            let mut inp = s_cur.clone();
            inp[m_pos] = self.q_slot;
            let pass = self.forward_qk_pass(&inp);
            let (raw_pred, u_pred, den_pred) = matvec64_unit(&self.w_pred, &pass.h[m_pos]);
            let gold = &ys[m_pos];
            let negs = &negs_per_target[r];
            let has_bridges = !anchors_per_target[r].is_empty();
            let w_slot = (if has_bridges { 0.55 } else { 1.0 }) / ((r_cnt * negs.len().max(1)) as f64);

            let s_pos = dot64(&u_pred, gold);
            let mut d_u_pred = [0.0; D];
            for neg in negs {
                let gap = 0.55 - (s_pos - dot64(&u_pred, neg));
                if gap > 0.0 {
                    total_loss += 0.5 * w_slot * gap * gap;
                    let k = w_slot * gap;
                    for d in 0..D {
                        d_u_pred[d] += -k * gold[d] + k * neg[d];
                    }
                }
            }

            let mut bridges = Vec::with_capacity(anchors_per_target[r].len());
            if has_bridges {
                let n_br = anchors_per_target[r].len();
                let w_br_loss = 0.45 / ((r_cnt * n_br * (negs.len() + 1)) as f64);
                for &src_i in &anchors_per_target[r] {
                    if src_i == m_pos || src_i >= n {
                        continue;
                    }
                    let rb_edge = bridge_rel_bucket(m_pos as isize - src_i as isize);
                    let (deck, raw_r, r_vec, den_r) =
                        self.extract_bridge_deck_and_op(ys, &pass.h, &pass.a, token_w, src_i, m_pos);
                    let (x_vec, z_vec, raw_eq, u_eq, den_eq) =
                        self.apply_unary_bridge_eq(&r_vec, &ys[src_i], rb_edge);
                    let sp_eq = dot64(&u_eq, gold);
                    let mut d_u_eq = [0.0; D];
                    for neg in negs.iter().chain(std::iter::once(&ys[src_i])) {
                        let gap = 0.55 - (sp_eq - dot64(&u_eq, neg));
                        if gap > 0.0 {
                            total_loss += 0.5 * w_br_loss * gap * gap;
                            let k = w_br_loss * gap;
                            for d in 0..D {
                                d_u_eq[d] += -k * gold[d] + k * neg[d];
                            }
                        }
                    }
                    bridges.push(BridgeCache {
                        src_i,
                        tgt_m: m_pos,
                        rb_edge,
                        deck,
                        raw_r,
                        r_vec,
                        den_r,
                        x_vec,
                        z_vec,
                        raw_eq,
                        den_eq,
                        d_u_eq,
                    });
                }
            }

            let mut s_next = pass.h.clone();
            for d in 0..D {
                s_next[m_pos][d] = 0.5 * ys[m_pos][d] + 0.5 * pass.h[m_pos][d];
            }
            s_cur = s_next;
            step_caches.push(StepCache {
                m_pos,
                pass,
                raw_pred,
                den_pred,
                d_u_pred,
                bridges,
            });
        }

        let mut g_s_carry = vec![[0.0; D]; n];
        for r in (0..r_cnt).rev() {
            let sc = &step_caches[r];
            let m_pos = sc.m_pos;
            let mut g_h = vec![[0.0; D]; n];
            let mut g_a_ext = vec![0.0; n * n];
            if r + 1 < r_cnt {
                for t in 0..n {
                    let mult = if t == m_pos { 0.5 } else { 1.0 };
                    for d in 0..D {
                        g_h[t][d] += mult * g_s_carry[t][d];
                    }
                }
            }
            if sc.d_u_pred.iter().any(|&v| v != 0.0) {
                let gr_p = smooth_unit64_bwd(&sc.raw_pred, sc.den_pred, &sc.d_u_pred);
                for row in 0..D {
                    let g = gr_p[row];
                    for col in 0..D {
                        grad.w_pred[row][col] += g * sc.pass.h[m_pos][col];
                        g_h[m_pos][col] += self.w_pred[row][col] * g;
                    }
                }
            }
            for bc in &sc.bridges {
                if !bc.d_u_eq.iter().any(|&v| v != 0.0) {
                    continue;
                }
                let g_raw_eq = smooth_unit64_bwd(&bc.raw_eq, bc.den_eq, &bc.d_u_eq);
                let (mut g_r_vec, mut g_z_vec) = ([0.0; D], [0.0; D]);
                for a in 0..S {
                    for c in 0..S {
                        let g = g_raw_eq[a * S + c];
                        for b in 0..S {
                            g_r_vec[a * S + b] += g * bc.z_vec[b * S + c];
                            g_z_vec[b * S + c] += g * bc.r_vec[a * S + b];
                        }
                    }
                }
                let p_bias = &self.v_edge_rel[bc.rb_edge];
                let mut g_x_vec = g_z_vec;
                for a in 0..S {
                    for c in 0..S {
                        let gz = g_z_vec[a * S + c];
                        for b in 0..S {
                            grad.v_edge_rel[bc.rb_edge][a * S + b] += gz * bc.x_vec[b * S + c];
                            g_x_vec[b * S + c] += p_bias[a * S + b] * gz;
                        }
                    }
                }
                for row in 0..D {
                    let gx = g_x_vec[row];
                    for col in 0..D {
                        grad.w_src[row][col] += gx * ys[bc.src_i][col];
                    }
                }
                let g_raw_r = smooth_unit64_bwd(&bc.raw_r, bc.den_r, &g_r_vec);
                let mut g_deck = [0.0; D];
                for row in 0..D {
                    let gr = g_raw_r[row];
                    for col in 0..D {
                        grad.w_br[row][col] += gr * bc.deck[col];
                        g_deck[col] += self.w_br[row][col] * gr;
                    }
                }
                for k in 0..n {
                    if k == bc.src_i || k == bc.tgt_m {
                        continue;
                    }
                    let s_ik = 0.5 * (sc.pass.a[bc.src_i * n + k] + sc.pass.a[k * n + bc.src_i]);
                    let s_mk = 0.5 * (sc.pass.a[bc.tgt_m * n + k] + sc.pass.a[k * n + bc.tgt_m]);
                    let sqrt_p = (s_ik * s_mk + EPS_BR).sqrt();
                    let ik = token_w[k];
                    let wk = (sqrt_p - SQRT_EPS_BR) * ik;
                    let rb_from = bridge_rel_bucket(k as isize - bc.src_i as isize);
                    let rb_to = bridge_rel_bucket(bc.tgt_m as isize - k as isize);
                    let mut d_wk = 0.0;
                    for d in 0..D {
                        let gd = g_deck[d];
                        d_wk += gd
                            * (ys[k][d]
                                + sc.pass.h[k][d]
                                + self.v_from[rb_from][d]
                                + self.v_to[rb_to][d]);
                        if wk > 0.0 {
                            g_h[k][d] += wk * gd;
                            grad.v_from[rb_from][d] += wk * gd;
                            grad.v_to[rb_to][d] += wk * gd;
                        }
                    }
                    let d_prod = (d_wk * ik) * (0.5 / sqrt_p);
                    g_a_ext[bc.src_i * n + k] += 0.5 * d_prod * s_mk;
                    g_a_ext[k * n + bc.src_i] += 0.5 * d_prod * s_mk;
                    g_a_ext[bc.tgt_m * n + k] += 0.5 * d_prod * s_ik;
                    g_a_ext[k * n + bc.tgt_m] += 0.5 * d_prod * s_ik;
                }
            }
            let g_inp = self.backprop_qk_pass(&sc.pass, &g_h, &g_a_ext, &mut grad);
            for d in 0..D {
                grad.q_slot[d] += g_inp[m_pos][d];
            }
            g_s_carry = vec![[0.0; D]; n];
            for t in 0..n {
                if t != m_pos {
                    g_s_carry[t] = g_inp[t];
                }
            }
        }
        (total_loss, grad)
    }

    pub fn apply_grad(&mut self, g: &BridgeQKGrad, lr: f64, wd: f64) {
        assert!(!self.is_frozen(), "0-bit freeze violated on DecoupledBridgeQK64!");
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for b in 0..BRIDGE_REL_BUCKETS {
            self.b_rel[b] = (self.b_rel[b] * keep - lr * 1.5 * clip(g.b_rel[b])).clamp(-2.0, 3.0);
            for d in 0..D {
                self.v_rel[b][d] = self.v_rel[b][d] * keep - lr * clip(g.v_rel[b][d]);
                self.v_from[b][d] = self.v_from[b][d] * keep - lr * clip(g.v_from[b][d]);
                self.v_to[b][d] = self.v_to[b][d] * keep - lr * clip(g.v_to[b][d]);
                self.v_edge_rel[b][d] = self.v_edge_rel[b][d] * keep - lr * clip(g.v_edge_rel[b][d]);
            }
        }
        for i in 0..D {
            self.b_h[i] = self.b_h[i] * keep - lr * clip(g.b_h[i]);
            self.q_slot[i] = self.q_slot[i] * keep - lr * clip(g.q_slot[i]);
            for j in 0..D {
                self.w_q[i][j] = self.w_q[i][j] * keep - lr * clip(g.w_q[i][j]);
                self.w_k[i][j] = self.w_k[i][j] * keep - lr * clip(g.w_k[i][j]);
                self.w_v[i][j] = self.w_v[i][j] * keep - lr * clip(g.w_v[i][j]);
                self.w_self[i][j] = self.w_self[i][j] * keep - lr * clip(g.w_self[i][j]);
                self.w_msg[i][j] = self.w_msg[i][j] * keep - lr * clip(g.w_msg[i][j]);
                self.w_pred[i][j] = self.w_pred[i][j] * keep - lr * clip(g.w_pred[i][j]);
                self.w_br[i][j] = self.w_br[i][j] * keep - lr * clip(g.w_br[i][j]);
                self.w_src[i][j] = self.w_src[i][j] * keep - lr * clip(g.w_src[i][j]);
            }
        }
        self.g_qk = (self.g_qk - lr * 1.5 * clip(g.g_qk)).clamp(0.1, 10.0);
        self.tau_qk = (self.tau_qk - lr * 1.5 * clip(g.tau_qk)).clamp(-1.0, 3.0);
        self.gamma_qk = (self.gamma_qk - lr * 1.5 * clip(g.gamma_qk)).clamp(0.10, 1.5);
    }

    /// Unlabeled single-token slot self-prediction error `1 - cos(u_pred(pos), y_pos)`.
    pub fn slot_error(&self, ys: &[Vec64], pos: usize) -> f64 {
        let mut inp = ys.to_vec();
        inp[pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[pos]);
        1.0 - dot64(&u_pred, &ys[pos])
    }

    /// Contextual self-surprisal `I_surp(k | S \ {k}) = ReLU(1 - cos(u_pred(k), y_k))`.
    pub fn token_surprisal(&self, ys: &[Vec64], pos: usize) -> f64 {
        self.slot_error(ys, pos).max(0.0)
    }

    /// Unlabeled context self-progress on unmasked context tokens (for candidate-free RK-3 shell routing).
    pub fn context_self_progress(&self, ys: &[Vec64], probes: &[usize]) -> f64 {
        if probes.is_empty() {
            return 0.0;
        }
        let mut sum_fit = 0.0;
        for &t in probes {
            sum_fit += 1.0 - self.slot_error(ys, t);
        }
        sum_fit / (probes.len() as f64)
    }

    /// True `O(n)` Leave-One-Out Causal Impact weights (ZERO static DF-IDF, ZERO manual word lists).
    pub fn compute_loo_causal_weights(
        &self,
        ys: &[Vec64],
        sp: usize,
        op: usize,
    ) -> (Vec<f64>, Vec<TokenLooStats>) {
        let n = ys.len();
        let ones = vec![1.0; n];
        let p1_full = self.forward_qk_pass(ys);
        let p2_full = self.forward_qk_pass(&p1_full.h);
        let rb_full = bridge_rel_bucket(op as isize - sp as isize);
        let r_full = self
            .extract_bridge_deck_and_op(ys, &p2_full.h, &p2_full.a, &ones, sp, op)
            .2;
        let u_eq_full = self.apply_unary_bridge_eq(&r_full, &ys[sp], rb_full).3;

        let mut raw_w = vec![0.0f64; n];
        let mut stats = Vec::new();
        let mut max_w = 0.0f64;
        for k in 0..n {
            if k == sp || k == op {
                continue;
            }
            let surprisal = self.token_surprisal(ys, k);
            let mut ys_drop = Vec::with_capacity(n - 1);
            for t in 0..n {
                if t != k {
                    ys_drop.push(ys[t]);
                }
            }
            let sp_d = if sp > k { sp - 1 } else { sp };
            let op_d = if op > k { op - 1 } else { op };
            let p1_d = self.forward_qk_pass(&ys_drop);
            let p2_d = self.forward_qk_pass(&p1_d.h);
            let delta_end = 0.5
                * ((1.0 - cos64(&p2_full.h[sp], &p2_d.h[sp_d])).max(0.0)
                    + (1.0 - cos64(&p2_full.h[op], &p2_d.h[op_d])).max(0.0));
            let delta_eq = if ys_drop.len() <= 2 {
                1.0
            } else {
                let ones_d = vec![1.0; ys_drop.len()];
                let rb_d = bridge_rel_bucket(op_d as isize - sp_d as isize);
                let r_d = self
                    .extract_bridge_deck_and_op(&ys_drop, &p2_d.h, &p2_d.a, &ones_d, sp_d, op_d)
                    .2;
                let u_eq_d = self.apply_unary_bridge_eq(&r_d, &ys_drop[sp_d], rb_d).3;
                (1.0 - cos64(&u_eq_full, &u_eq_d)).max(0.0)
            };
            let w_val = (surprisal * (delta_eq + delta_end + 1e-12).sqrt()).powi(2);
            raw_w[k] = w_val;
            if w_val > max_w {
                max_w = w_val;
            }
            stats.push(TokenLooStats {
                pos: k,
                surprisal,
                delta_eq,
                delta_end,
                w_loo: w_val,
            });
        }
        if max_w > 1e-12 {
            for k in 0..n {
                raw_w[k] /= max_w;
            }
            for st in &mut stats {
                st.w_loo /= max_w;
            }
        }
        (raw_w, stats)
    }

    /// ZERO-`<MASK>` pure decoupled semantic bridge + narrowing-progress `ΔProgress` readout via LOO causal weights.
    pub fn extract_loo_semantic_bridge_and_progress(
        &self,
        ys: &[Vec64],
        sp: usize,
        op: usize,
    ) -> BridgeReadout {
        let (loo_w, loo_stats) = self.compute_loo_causal_weights(ys, sp, op);
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        let r_sem = self
            .extract_bridge_deck_and_op(ys, &p2.h, &p2.a, &loo_w, sp, op)
            .2;
        let rb_edge = bridge_rel_bucket(op as isize - sp as isize);
        let u_eq = self.apply_unary_bridge_eq(&r_sem, &ys[sp], rb_edge).3;

        let tgt_sim = dot64(&u_eq, &ys[op]);
        let (mut bg_sum, mut bg_cnt) = (0.0, 0usize);
        for t in 0..ys.len() {
            if t != sp && t != op {
                bg_sum += dot64(&u_eq, &ys[t]);
                bg_cnt += 1;
            }
        }
        let bg_mean = if bg_cnt > 0 { bg_sum / (bg_cnt as f64) } else { 0.0 };
        let delta_progress = tgt_sim - bg_mean;

        let n = ys.len();
        let a_mat = &p2.a;
        let link_sc = |u: usize, v: usize| -> f64 {
            let dir = 0.5 * (a_mat[u * n + v] + a_mat[v * n + u]);
            let mut b2 = 0.0f64;
            for k in 0..n {
                if k == u || k == v {
                    continue;
                }
                let s1 = 0.5 * (a_mat[u * n + k] + a_mat[k * n + u]);
                let s2 = 0.5 * (a_mat[v * n + k] + a_mat[k * n + v]);
                b2 = b2.max((s1 * s2).sqrt());
            }
            dir + b2
        };
        let so = link_sc(sp, op);
        let (mut sum_o, mut cnt_o) = (0.0, 0usize);
        for u in 0..n {
            for v in (u + 1)..n {
                if !((u == sp && v == op) || (u == op && v == sp)) {
                    sum_o += link_sc(u, v);
                    cnt_o += 1;
                }
            }
        }
        let qk_link_beat = cnt_o > 0 && so > sum_o / (cnt_o as f64);

        BridgeReadout {
            r_sem,
            delta_progress,
            qk_link_beat,
            loo_stats,
        }
    }

    /// Calibrate the shell's unlabeled local-span (`2..5` tokens) semantic cone mean `mu_sem`
    /// so cross-clause comparisons strip generic syntactic DC offset cleanly without test peeking.
    pub fn calibrate_local_cone_mean(&self, unlabeled_clauses: &[Vec<Vec64>], max_samples: usize) -> Vec64 {
        let mut mu = [0.0; D];
        let mut cnt = 0usize;
        for ys in unlabeled_clauses {
            if ys.len() < 5 {
                continue;
            }
            let op = (2 + (cnt % 3)).min(ys.len() - 1);
            let ro = self.extract_loo_semantic_bridge_and_progress(ys, 0, op);
            for d in 0..D {
                mu[d] += ro.r_sem[d];
            }
            cnt += 1;
            if cnt >= max_samples {
                break;
            }
        }
        if cnt > 0 {
            for d in 0..D {
                mu[d] /= cnt as f64;
            }
        }
        mu
    }

    pub fn predict_slot_and_bridge(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
        m_pos: usize,
        anchor_i: Option<usize>,
    ) -> (Vec64, Vec64) {
        let mut inp = ys.to_vec();
        inp[m_pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[m_pos]);
        let u_eq = if let Some(ai) = anchor_i {
            let rb_edge = bridge_rel_bucket(m_pos as isize - ai as isize);
            let (_, _, r_vec, _) = self.extract_bridge_deck_and_op(ys, &p1.h, &p1.a, token_w, ai, m_pos);
            self.apply_unary_bridge_eq(&r_vec, &ys[ai], rb_edge).3
        } else {
            u_pred
        };
        (u_pred, u_eq)
    }
}

/// Diagnostic report emitted after each chunk audit inside `SaturationShellPool`.
#[derive(Clone, Debug)]
pub struct ShellAuditReport {
    pub shell_index: usize,
    pub anchor_err: f64,
    pub min_anchor_err: f64,
    pub crowding_drift: f64,
    pub triggered_split: bool,
    pub frozen_count: usize,
}

/// Parallel shell pool governed by HermitCrab's Two Physical Rulers:
/// - **Growth Axis (Saturation)**: Detects crowding/forgetting drift on self-anchors -> rolls back to
///   peak snapshot -> `0-bit` freezes parent -> spawns child inheriting parent's coordinate frame.
/// - **Inference Axis (`ΔProgress`)**: Eliminates non-advancing shells with sparse `ReLU²` query weights
///   and scores candidates strictly inside each active shell's own local coordinate space.
pub struct SaturationShellPool {
    pub frozen_shells: Vec<Box<DecoupledBridgeQK64>>,
    pub active: Box<DecoupledBridgeQK64>,
    best_snap: Box<DecoupledBridgeQK64>,
    best_has_trained: bool,
    active_anchors: Vec<(Vec<Vec64>, usize)>,
    min_anchor_err: f64,
    chunks_in_active: usize,
    pub delta_sat: f64,
    pub min_chunks_before_split: usize,
    pub max_frozen_shells: usize,
}

impl SaturationShellPool {
    pub fn new(seed: u64, delta_sat: f64, min_chunks_before_split: usize, max_total_shells: usize) -> Self {
        let active = DecoupledBridgeQK64::new(seed);
        let best_snap = active.clone();
        Self {
            frozen_shells: Vec::new(),
            active,
            best_snap,
            best_has_trained: false,
            active_anchors: Vec::new(),
            min_anchor_err: f64::INFINITY,
            chunks_in_active: 0,
            delta_sat,
            min_chunks_before_split,
            max_frozen_shells: max_total_shells.saturating_sub(1),
        }
    }

    pub fn set_initial_anchors(&mut self, anchors: Vec<(Vec<Vec64>, usize)>) {
        self.active_anchors = anchors;
    }

    fn eval_anchors(blk: &DecoupledBridgeQK64, anchors: &[(Vec<Vec64>, usize)]) -> f64 {
        if anchors.is_empty() {
            return 1.0;
        }
        let mut s = 0.0;
        for (ys, pos) in anchors {
            s += blk.slot_error(ys, *pos);
        }
        s / (anchors.len() as f64)
    }

    /// Audit the active shell after a streaming chunk; if crowding drift crosses `delta_sat`,
    /// automatically roll back to `best_snap`, `0-bit` freeze parent, and spawn an inherited-frame child shell!
    pub fn audit_chunk_and_maybe_split(
        &mut self,
        next_chunk_anchors: Vec<(Vec<Vec64>, usize)>,
    ) -> ShellAuditReport {
        self.chunks_in_active += 1;
        let shell_index = self.frozen_shells.len();
        // After a split, bind the child shell's anchors & peak snapshot on its FIRST trained chunk
        // so it can never roll back and freeze an untrained duplicate of its parent!
        if self.active_anchors.is_empty() {
            self.active_anchors = next_chunk_anchors;
            let a_err = Self::eval_anchors(&self.active, &self.active_anchors);
            self.min_anchor_err = a_err;
            self.best_snap = self.active.clone();
            self.best_has_trained = true;
            return ShellAuditReport {
                shell_index,
                anchor_err: a_err,
                min_anchor_err: self.min_anchor_err,
                crowding_drift: 0.0,
                triggered_split: false,
                frozen_count: self.frozen_shells.len(),
            };
        }
        let a_err = Self::eval_anchors(&self.active, &self.active_anchors);
        let drift = if self.min_anchor_err.is_finite() {
            a_err - self.min_anchor_err
        } else {
            0.0
        };
        if !self.best_has_trained || a_err < self.min_anchor_err {
            self.min_anchor_err = a_err;
            self.best_snap = self.active.clone();
            self.best_has_trained = true;
        }
        let mut triggered_split = false;

        if self.chunks_in_active >= self.min_chunks_before_split
            && drift > self.delta_sat
            && self.best_has_trained
            && self.frozen_shells.len() < self.max_frozen_shells
        {
            triggered_split = true;
            let mut parent = self.best_snap.clone();
            parent.freeze();
            let child = parent.spawn_child_inheriting_frame();
            self.frozen_shells.push(parent);
            self.active = child;
            self.active_anchors.clear();
            self.min_anchor_err = f64::INFINITY;
            self.best_snap = self.active.clone();
            self.best_has_trained = false;
            self.chunks_in_active = 0;
        }

        ShellAuditReport {
            shell_index,
            anchor_err: a_err,
            min_anchor_err: self.min_anchor_err,
            crowding_drift: drift,
            triggered_split,
            frozen_count: self.frozen_shells.len(),
        }
    }

    /// Freeze the final mature active shell and seal it into `frozen_shells`.
    pub fn seal_active_shell(&mut self) {
        if !self.active.is_frozen() {
            let mut snap = self.active.clone();
            snap.freeze();
            self.frozen_shells.push(snap);
            self.active.freeze();
        }
    }

    /// Audit `0-bit` integrity across every frozen shell (`(ok_count, total_frozen)`).
    pub fn verify_all_frozen_0bit(&self) -> (usize, usize) {
        let ok = self
            .frozen_shells
            .iter()
            .filter(|b| b.is_frozen() && b.verify_frozen_0bit())
            .count();
        (ok, self.frozen_shells.len())
    }

    /// Read a `(sp -> op)` relation across all frozen shells via pure LOO causal impact `Δ`.
    pub fn readout_all_frozen(&self, ys: &[Vec64], sp: usize, op: usize) -> Vec<BridgeReadout> {
        self.frozen_shells
            .iter()
            .map(|b| b.extract_loo_semantic_bridge_and_progress(ys, sp, op))
            .collect()
    }

    /// Query-directed sparse `ReLU²` shell progress weights (`margin = 0.0` gives Top-1 early-stop;
    /// `margin = 0.06` activates `1` shell when 1 leads clearly and `2..K` when close).
    /// Returns `(weights, active_count, top1_shell_idx)`.
    pub fn query_progress_weights(readouts: &[BridgeReadout], margin: f64) -> (Vec<f64>, usize, usize) {
        if readouts.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let mut max_p = f64::NEG_INFINITY;
        let mut best_b = 0usize;
        for (bi, ro) in readouts.iter().enumerate() {
            if ro.delta_progress > max_p {
                max_p = ro.delta_progress;
                best_b = bi;
            }
        }
        let thresh = max_p - margin;
        let mut ws = vec![0.0; readouts.len()];
        let mut active_cnt = 0usize;
        let mut w_sum = 0.0;
        for (bi, ro) in readouts.iter().enumerate() {
            let z = (ro.delta_progress - thresh).max(0.0);
            if z > 0.0 || bi == best_b {
                let g = z * z + if bi == best_b { 1e-4 } else { 0.0 };
                ws[bi] = g;
                w_sum += g;
                active_cnt += 1;
            }
        }
        if w_sum > 1e-12 {
            for w in &mut ws {
                *w /= w_sum;
            }
        }
        (ws, active_cnt, best_b)
    }

    /// Score candidate readouts strictly inside the query's active shell subspaces (ZERO cross-space vector addition!).
    pub fn score_in_query_shells(
        query_weights: &[f64],
        query_readouts: &[BridgeReadout],
        cand_readouts: &[BridgeReadout],
    ) -> f64 {
        let mut s = 0.0;
        for (bi, &w) in query_weights.iter().enumerate() {
            if w > 0.0 && bi < query_readouts.len() && bi < cand_readouts.len() {
                s += w * cos64(&query_readouts[bi].r_sem, &cand_readouts[bi].r_sem);
            }
        }
        s
    }
}
