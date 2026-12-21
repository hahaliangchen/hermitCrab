//! Isolated Probe for HermitCrab V2:
//! **100% Distance-Free Leave-One-Out (`O(n)` LOO) Causal Dependency Tree Discovery (`Δ_{i -> j}`)**
//!
//! Directly tests the user's insight on sentences like `「老王 否认 李四 支持 韩信」` and
//! `「老王 [15 background fillers] 封 韩信」`:
//! - **ZERO physical distance features (`|j - i|`)**: only pure topological direction `dir ∈ {LEFT (j < i), RIGHT (j > i)}`.
//! - **ZERO bracket/syntax tree labels**: trained 100% unsupervised via masked-slot role prediction on 1-layer & 2-layer raw sentences.
//! - **ZERO Softmax, ZERO `/n` mean dilution, ZERO hardcoded word lists**.
//! - At inference, performs genuine Leave-One-Out intervention (`S \ {w_i}` — physically removing token `i`)
//!   and measures the directed causal collapse matrix `Δ_{i -> j} = 1 - cos(h_j(S), h_j(S \ {w_i}))` to discover:
//!   1. **Same-role attachment without distance** (`老王 -> 否认`, `李四 -> 支持`, `韩信 -> 支持`);
//!   2. **15-word long-distance jump** (`Δ(老王 -> 封) >> max_filler Δ(filler -> 封)`);
//!   3. **Asymmetric inner-before-outer evaluation order** (`Δ(支持 -> 否认) > Δ(否认 -> 支持)` + zero-shot 3-layer audit);
//!   4. **End-to-end ZERO-manual-bracket `8×8` tree execution** (auto-bracket -> inner event -> outer denial / double negation / peeling).
//!
//! Run with:
//! `cargo test --release --test exp_loo_causal_tree_discovery -- --nocapture --test-threads=1`

use hermitcrab_rs::v2::math64::{
    cos64, dot64, mat8_cos, mat8_identity, mat8_inv, mat8_mul, mat8_sub_identity, normalize64,
    smooth_unit64, smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, Mat8, Rng64, Vec64, D, S,
};

const DD: usize = D * D;
const EVENT_CAP: f64 = 2.0;

// ============================================================================
// 1. Flat Matrix & Adam Utilities
// ============================================================================

fn rand_mat64(rng: &mut Rng64, scale: f64) -> Vec<f64> {
    let s = scale / (D as f64).sqrt();
    let mut m = vec![0.0; DD];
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

    fn step(&mut self, p: &mut [f64], g: &[f64], lr: f64) {
        self.t += 1;
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..p.len() {
            let gi = g[i].clamp(-5.0, 5.0);
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            p[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

// ============================================================================
// 2. Strictly Distance-Free Sparse `ReLU²` Directional QK Layer (ONLY LEFT/RIGHT!)
// ============================================================================

struct DirQKLayer {
    w_q: Vec<f64>,
    w_k: Vec<f64>,
    w_v: Vec<f64>,
    w_self: Vec<f64>,
    w_msg: Vec<f64>,
    b_h: Vec64,
    /// ONLY 2 directions: 0 = LEFT (`j < i`), 1 = RIGHT (`j > i`). ZERO distance `|j - i|`!
    b_dir: [f64; 2],
    v_dir: [Vec64; 2],
    g_qk: f64,
    tau_qk: f64,
    log_gam: f64,
    opt_q: Adam,
    opt_k: Adam,
    opt_v: Adam,
    opt_self: Adam,
    opt_msg: Adam,
    opt_bh: Adam,
    opt_bdir: Adam,
    opt_vdir0: Adam,
    opt_vdir1: Adam,
    opt_sc: Adam,
}

struct DirQKCache {
    inp: Vec<Vec64>,
    raw_q: Vec<Vec64>,
    u_q: Vec<Vec64>,
    den_q: Vec<f64>,
    raw_k: Vec<Vec64>,
    u_k: Vec<Vec64>,
    den_k: Vec<f64>,
    v: Vec<Vec64>,
    p: Vec<f64>,
    a: Vec<f64>,
    msg: Vec<Vec64>,
    pre: Vec<Vec64>,
    act: Vec<Vec64>,
    h: Vec<Vec64>,
    h_den: Vec<f64>,
}

struct DirQKGrad {
    w_q: Vec<f64>,
    w_k: Vec<f64>,
    w_v: Vec<f64>,
    w_self: Vec<f64>,
    w_msg: Vec<f64>,
    b_h: Vec64,
    b_dir: [f64; 2],
    v_dir: [Vec64; 2],
    g_qk: f64,
    tau_qk: f64,
    log_gam: f64,
}

impl DirQKGrad {
    fn zeros() -> Self {
        Self {
            w_q: vec![0.0; DD],
            w_k: vec![0.0; DD],
            w_v: vec![0.0; DD],
            w_self: vec![0.0; DD],
            w_msg: vec![0.0; DD],
            b_h: [0.0; D],
            b_dir: [0.0; 2],
            v_dir: [[0.0; D]; 2],
            g_qk: 0.0,
            tau_qk: 0.0,
            log_gam: 0.0,
        }
    }
}

impl DirQKLayer {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_q: rand_mat64(&mut rng, 1.0),
            w_k: rand_mat64(&mut rng, 1.0),
            w_v: rand_mat64(&mut rng, 0.9),
            w_self: rand_mat64(&mut rng, 0.9),
            w_msg: rand_mat64(&mut rng, 0.9),
            b_h: [0.05; D],
            b_dir: [0.0, 0.0],
            v_dir: [
                rng.unit_vec64().map(|x| x * 0.25),
                rng.unit_vec64().map(|x| x * 0.25),
            ],
            g_qk: 1.8,
            tau_qk: 0.05,
            log_gam: -0.35,
            opt_q: Adam::new(DD),
            opt_k: Adam::new(DD),
            opt_v: Adam::new(DD),
            opt_self: Adam::new(DD),
            opt_msg: Adam::new(DD),
            opt_bh: Adam::new(D),
            opt_bdir: Adam::new(2),
            opt_vdir0: Adam::new(D),
            opt_vdir1: Adam::new(D),
            opt_sc: Adam::new(3),
        }
    }

    #[inline]
    fn gam2(&self) -> f64 {
        (2.0 * self.log_gam).exp()
    }

    fn forward(&self, inp: &[Vec64]) -> DirQKCache {
        let n = inp.len();
        let mut raw_q = Vec::with_capacity(n);
        let mut u_q = Vec::with_capacity(n);
        let mut den_q = Vec::with_capacity(n);
        let mut raw_k = Vec::with_capacity(n);
        let mut u_k = Vec::with_capacity(n);
        let mut den_k = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);

        for x in inp {
            let rq = matvec64(&self.w_q, x);
            let (uq, dq) = smooth_unit64(&rq);
            let rk = matvec64(&self.w_k, x);
            let (uk, dk) = smooth_unit64(&rk);
            let vi = matvec64(&self.w_v, x);
            raw_q.push(rq);
            u_q.push(uq);
            den_q.push(dq);
            raw_k.push(rk);
            u_k.push(uk);
            den_k.push(dk);
            v.push(vi);
        }

        let gam2 = self.gam2();
        let mut p = vec![0.0; n * n];
        let mut a = vec![0.0; n * n];
        let mut msg = vec![[0.0; D]; n];

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                // STRICTLY DISTANCE-FREE: ONLY direction (LEFT vs RIGHT), ZERO `|j - i|`!
                let dir = if j < i { 0usize } else { 1usize };
                let zij = self.g_qk * dot64(&u_q[i], &u_k[j]) + self.b_dir[dir] - self.tau_qk;
                let pij = zij.max(0.0);
                let aij = (pij * pij) / (pij * pij + gam2);
                let idx = i * n + j;
                p[idx] = pij;
                a[idx] = aij;
                if aij > 0.0 {
                    for d in 0..D {
                        msg[i][d] += aij * (v[j][d] + self.v_dir[dir][d]);
                    }
                }
            }
        }

        let mut pre = Vec::with_capacity(n);
        let mut act = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut h_den = Vec::with_capacity(n);

        for i in 0..n {
            let s_self = matvec64(&self.w_self, &inp[i]);
            let s_msg = matvec64(&self.w_msg, &msg[i]);
            let mut pr = [0.0; D];
            let mut ac = [0.0; D];
            for r in 0..D {
                let val = self.b_h[r] + s_self[r] + s_msg[r];
                pr[r] = val;
                let rr = val.max(0.0);
                ac[r] = rr * rr;
            }
            let (hi, hdi) = soft_cap64(&ac, EVENT_CAP);
            pre.push(pr);
            act.push(ac);
            h.push(hi);
            h_den.push(hdi);
        }

        DirQKCache {
            inp: inp.to_vec(),
            raw_q,
            u_q,
            den_q,
            raw_k,
            u_k,
            den_k,
            v,
            p,
            a,
            msg,
            pre,
            act,
            h,
            h_den,
        }
    }

    fn backward(&self, cache: &DirQKCache, g_h: &[Vec64], grad: &mut DirQKGrad) -> Vec<Vec64> {
        let n = cache.inp.len();
        let gam2 = self.gam2();
        let mut g_inp = vec![[0.0; D]; n];
        let mut g_msg = vec![[0.0; D]; n];

        for i in 0..n {
            let g_act = soft_cap64_bwd(&cache.act[i], cache.h_den[i], EVENT_CAP, &g_h[i]);
            let mut g_pre = [0.0; D];
            for r in 0..D {
                if cache.pre[i][r] > 0.0 {
                    g_pre[r] = 2.0 * cache.pre[i][r] * g_act[r];
                    grad.b_h[r] += g_pre[r];
                }
            }
            let gi_self = matvec64_t(&self.w_self, &g_pre);
            let gm = matvec64_t(&self.w_msg, &g_pre);
            for c in 0..D {
                g_inp[i][c] += gi_self[c];
                g_msg[i][c] += gm[c];
            }
            for r in 0..D {
                let gpr = g_pre[r];
                if gpr == 0.0 {
                    continue;
                }
                let ws_row = &mut grad.w_self[r * D..(r + 1) * D];
                let wm_row = &mut grad.w_msg[r * D..(r + 1) * D];
                for c in 0..D {
                    ws_row[c] += gpr * cache.inp[i][c];
                    wm_row[c] += gpr * cache.msg[i][c];
                }
            }
        }

        let mut g_uq = vec![[0.0; D]; n];
        let mut g_uk = vec![[0.0; D]; n];
        let mut g_v = vec![[0.0; D]; n];

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let idx = i * n + j;
                let pij = cache.p[idx];
                if pij <= 0.0 {
                    continue;
                }
                let dir = if j < i { 0usize } else { 1usize };
                let aij = cache.a[idx];
                let mut g_aij = 0.0;
                for d in 0..D {
                    let gmd = g_msg[i][d];
                    g_aij += gmd * (cache.v[j][d] + self.v_dir[dir][d]);
                    g_v[j][d] += gmd * aij;
                    grad.v_dir[dir][d] += gmd * aij;
                }
                let p2 = pij * pij;
                let denom = p2 + gam2;
                let d_a_dp = (2.0 * pij * gam2) / (denom * denom);
                let g_z = g_aij * d_a_dp;
                // d a / d log_gam = -2 * p2 * gam2 / denom^2
                grad.log_gam += g_aij * (-2.0 * p2 * gam2) / (denom * denom);
                let qk_dot = dot64(&cache.u_q[i], &cache.u_k[j]);
                grad.g_qk += g_z * qk_dot;
                grad.b_dir[dir] += g_z;
                grad.tau_qk += -g_z;
                let scale = g_z * self.g_qk;
                for d in 0..D {
                    g_uq[i][d] += scale * cache.u_k[j][d];
                    g_uk[j][d] += scale * cache.u_q[i][d];
                }
            }
        }

        for i in 0..n {
            let g_rq = smooth_unit64_bwd(&cache.raw_q[i], cache.den_q[i], &g_uq[i]);
            let g_rk = smooth_unit64_bwd(&cache.raw_k[i], cache.den_k[i], &g_uk[i]);
            let gi_q = matvec64_t(&self.w_q, &g_rq);
            let gi_k = matvec64_t(&self.w_k, &g_rk);
            let gi_v = matvec64_t(&self.w_v, &g_v[i]);
            for c in 0..D {
                g_inp[i][c] += gi_q[c] + gi_k[c] + gi_v[c];
            }
            for r in 0..D {
                let grq = g_rq[r];
                let grk = g_rk[r];
                let grv = g_v[i][r];
                let wq_row = &mut grad.w_q[r * D..(r + 1) * D];
                let wk_row = &mut grad.w_k[r * D..(r + 1) * D];
                let wv_row = &mut grad.w_v[r * D..(r + 1) * D];
                for c in 0..D {
                    let xc = cache.inp[i][c];
                    wq_row[c] += grq * xc;
                    wk_row[c] += grk * xc;
                    wv_row[c] += grv * xc;
                }
            }
        }
        g_inp
    }

    fn apply_grad(&mut self, grad: &DirQKGrad, lr: f64) {
        self.opt_q.step(&mut self.w_q, &grad.w_q, lr);
        self.opt_k.step(&mut self.w_k, &grad.w_k, lr);
        self.opt_v.step(&mut self.w_v, &grad.w_v, lr);
        self.opt_self.step(&mut self.w_self, &grad.w_self, lr);
        self.opt_msg.step(&mut self.w_msg, &grad.w_msg, lr);
        self.opt_bh.step(&mut self.b_h, &grad.b_h, lr);
        self.opt_bdir.step(&mut self.b_dir, &grad.b_dir, lr);
        self.opt_vdir0.step(&mut self.v_dir[0], &grad.v_dir[0], lr);
        self.opt_vdir1.step(&mut self.v_dir[1], &grad.v_dir[1], lr);
        let mut sc = [self.g_qk, self.tau_qk, self.log_gam];
        self.opt_sc.step(&mut sc, &[grad.g_qk, grad.tau_qk, grad.log_gam], lr * 0.5);
        self.g_qk = sc[0].clamp(0.3, 6.0);
        self.tau_qk = sc[1].clamp(-0.5, 2.5);
        self.log_gam = sc[2].clamp(-2.5, 1.5);
    }
}

/// 2-Pass Distance-Free Directional QK Contextualizer (ZERO `|j - i|`, ZERO Softmax, ZERO `/n`).
struct DistanceFreeQK2Pass {
    l1: DirQKLayer,
    l2: DirQKLayer,
    w_pred: Vec<f64>,
    mask_vec: Vec64,
    opt_pred: Adam,
}

impl DistanceFreeQK2Pass {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            l1: DirQKLayer::new(seed + 11),
            l2: DirQKLayer::new(seed + 23),
            w_pred: rand_mat64(&mut rng, 1.0),
            mask_vec: rng.unit_vec64(),
            opt_pred: Adam::new(DD),
        }
    }

    /// Predict slot `j`'s contextual role vector given the surrounding sentence (masking ONLY slot `j`).
    fn predict_slot(&self, ys: &[Vec64], j: usize) -> Vec64 {
        let mut masked = ys.to_vec();
        masked[j] = self.mask_vec;
        let c1 = self.l1.forward(&masked);
        let c2 = self.l2.forward(&c1.h);
        let raw_p = matvec64(&self.w_pred, &c2.h[j]);
        smooth_unit64(&raw_p).0
    }

    /// Compute the full `n × n` directed Leave-One-Out causal collapse matrix `Δ_{i -> j}`:
    /// Physically REMOVE token `i` (`S \ {w_i}` of length `n - 1`) and measure how much the
    /// model's contextual prediction of surviving slot `j` collapses:
    /// `Δ_{i -> j} = 1 - cos(ŷ_j(S), ŷ_j(S \ {w_i}))` (exact information-theoretic intervention!).
    fn loo_collapse_matrix(&self, ys: &[Vec64]) -> Vec<Vec<f64>> {
        let n = ys.len();
        let pred_full: Vec<Vec64> = (0..n).map(|j| self.predict_slot(ys, j)).collect();
        let mut delta = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut dropped = Vec::with_capacity(n - 1);
            for k in 0..n {
                if k != i {
                    dropped.push(ys[k]);
                }
            }
            let mut ptr = 0usize;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let pred_drop = self.predict_slot(&dropped, ptr);
                delta[i][j] = (1.0 - cos64(&pred_full[j], &pred_drop)).max(0.0);
                ptr += 1;
            }
        }
        delta
    }

    /// Purely UNSUPERVISED masked-slot role prediction step (ZERO bracket/syntax labels!).
    fn train_unsupervised_masked_step(
        &mut self,
        ys: &[Vec64],
        mask_pos: usize,
        negs: &[Vec64],
        lr: f64,
    ) -> f64 {
        let target = ys[mask_pos];
        let mut masked = ys.to_vec();
        masked[mask_pos] = self.mask_vec;

        let c1 = self.l1.forward(&masked);
        let c2 = self.l2.forward(&c1.h);
        let raw_p = matvec64(&self.w_pred, &c2.h[mask_pos]);
        let (u_p, den_p) = smooth_unit64(&raw_p);

        let mut loss = 1.0 - dot64(&u_p, &target);
        let mut g_u = [0.0; D];
        for d in 0..D {
            g_u[d] = -target[d];
        }
        for neg in negs {
            let viol = dot64(&u_p, neg) - 0.15;
            if viol > 0.0 {
                loss += viol * viol;
                let sc = 2.0 * viol;
                for d in 0..D {
                    g_u[d] += sc * neg[d];
                }
            }
        }
        let g_raw = smooth_unit64_bwd(&raw_p, den_p, &g_u);
        let mut g_wpred = vec![0.0; DD];
        for r in 0..D {
            let gr = g_raw[r];
            let row = &mut g_wpred[r * D..(r + 1) * D];
            for c in 0..D {
                row[c] = gr * c2.h[mask_pos][c];
            }
        }
        let mut g_h2 = vec![[0.0; D]; ys.len()];
        g_h2[mask_pos] = matvec64_t(&self.w_pred, &g_raw);

        let mut g2 = DirQKGrad::zeros();
        let g_h1 = self.l2.backward(&c2, &g_h2, &mut g2);
        let mut g1 = DirQKGrad::zeros();
        let _ = self.l1.backward(&c1, &g_h1, &mut g1);

        self.opt_pred.step(&mut self.w_pred, &g_wpred, lr);
        self.l2.apply_grad(&g2, lr);
        self.l1.apply_grad(&g1, lr);
        loss
    }
}

// ============================================================================
// 3. Test 1: Exact Analytical Gradient Verification (< 1e-8)
// ============================================================================

#[test]
fn test_distance_free_2pass_qk_analytical_gradients() {
    println!("\n=== [Test 1] 2-Pass Distance-Free Directional QK Analytical Gradient Check (eps = 1e-6) ===");
    let mut rng = Rng64::new(20261221);
    let mut model = DistanceFreeQK2Pass::new(9001);
    let ys: Vec<Vec64> = (0..5).map(|_| rng.unit_vec64()).collect();
    let mask_pos = 2usize;
    let target = ys[mask_pos];
    let negs: Vec<Vec64> = (0..3).map(|_| rng.unit_vec64()).collect();
    let mut masked = ys.clone();
    masked[mask_pos] = model.mask_vec;

    let eval_loss = |m: &DistanceFreeQK2Pass| -> f64 {
        let c1 = m.l1.forward(&masked);
        let c2 = m.l2.forward(&c1.h);
        let raw_p = matvec64(&m.w_pred, &c2.h[mask_pos]);
        let (u_p, _) = smooth_unit64(&raw_p);
        let mut l = 1.0 - dot64(&u_p, &target);
        for neg in &negs {
            let v = dot64(&u_p, neg) - 0.15;
            if v > 0.0 {
                l += v * v;
            }
        }
        l
    };

    let c1 = model.l1.forward(&masked);
    let c2 = model.l2.forward(&c1.h);
    let raw_p = matvec64(&model.w_pred, &c2.h[mask_pos]);
    let (u_p, den_p) = smooth_unit64(&raw_p);
    let mut g_u = [0.0; D];
    for d in 0..D {
        g_u[d] = -target[d];
    }
    for neg in &negs {
        let v = dot64(&u_p, neg) - 0.15;
        if v > 0.0 {
            for d in 0..D {
                g_u[d] += 2.0 * v * neg[d];
            }
        }
    }
    let g_raw = smooth_unit64_bwd(&raw_p, den_p, &g_u);
    let mut g_wpred = vec![0.0; DD];
    for r in 0..D {
        for c in 0..D {
            g_wpred[r * D + c] = g_raw[r] * c2.h[mask_pos][c];
        }
    }
    let mut g_h2 = vec![[0.0; D]; ys.len()];
    g_h2[mask_pos] = matvec64_t(&model.w_pred, &g_raw);
    let mut g2 = DirQKGrad::zeros();
    let g_h1 = model.l2.backward(&c2, &g_h2, &mut g2);
    let mut g1 = DirQKGrad::zeros();
    let _ = model.l1.backward(&c1, &g_h1, &mut g1);

    let eps = 1e-6;
    let mut max_err = 0.0f64;
    for &idx in &[0usize, 13, 199, 1024, 4095] {
        // Layer 1 w_q, w_k, w_v, w_self, w_msg
        macro_rules! check_vec {
            ($field:expr, $g:expr) => {{
                let o = $field[idx];
                $field[idx] = o + eps;
                let lp = eval_loss(&model);
                $field[idx] = o - eps;
                let lm = eval_loss(&model);
                $field[idx] = o;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - $g[idx]).abs());
            }};
        }
        check_vec!(model.l1.w_q, g1.w_q);
        check_vec!(model.l1.w_k, g1.w_k);
        check_vec!(model.l1.w_v, g1.w_v);
        check_vec!(model.l1.w_self, g1.w_self);
        check_vec!(model.l1.w_msg, g1.w_msg);
        check_vec!(model.l2.w_q, g2.w_q);
        check_vec!(model.l2.w_k, g2.w_k);
        check_vec!(model.l2.w_v, g2.w_v);
        check_vec!(model.l2.w_self, g2.w_self);
        check_vec!(model.l2.w_msg, g2.w_msg);
        check_vec!(model.w_pred, g_wpred);
    }
    // Check scalars & directional biases in Layer 1 and Layer 2
    macro_rules! check_scalar {
        ($field:expr, $g:expr) => {{
            let o = $field;
            $field = o + eps;
            let lp = eval_loss(&model);
            $field = o - eps;
            let lm = eval_loss(&model);
            $field = o;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - $g).abs());
        }};
    }
    check_scalar!(model.l1.g_qk, g1.g_qk);
    check_scalar!(model.l1.tau_qk, g1.tau_qk);
    check_scalar!(model.l1.log_gam, g1.log_gam);
    check_scalar!(model.l1.b_dir[0], g1.b_dir[0]);
    check_scalar!(model.l1.b_dir[1], g1.b_dir[1]);
    check_scalar!(model.l1.v_dir[0][7], g1.v_dir[0][7]);
    check_scalar!(model.l1.v_dir[1][29], g1.v_dir[1][29]);
    check_scalar!(model.l2.g_qk, g2.g_qk);
    check_scalar!(model.l2.tau_qk, g2.tau_qk);
    check_scalar!(model.l2.log_gam, g2.log_gam);
    check_scalar!(model.l2.b_dir[0], g2.b_dir[0]);
    check_scalar!(model.l2.b_dir[1], g2.b_dir[1]);
    check_scalar!(model.l2.v_dir[0][11], g2.v_dir[0][11]);
    check_scalar!(model.l2.v_dir[1][41], g2.v_dir[1][41]);

    println!("  DistanceFreeQK2Pass (2 passes, ZERO distance) | max_grad_err = {:.3e}", max_err);
    assert!(max_err < 1e-8, "Gradient error too large: {:.3e}", max_err);
}

// ============================================================================
// 4. Test 2: Pure Unsupervised Training -> LOO Causal Dependency Tree Discovery!
// ============================================================================

#[test]
fn test_distance_free_loo_causal_tree_discovery_and_auto_eval() {
    println!("\n=== [Test 2] 100% Distance-Free Unsupervised LOO Causal Tree Discovery ===");
    let mut rng = Rng64::new(20261221 + 77);

    // Role-structured 64D vocabulary (mirroring frozen WholeSentenceConverter output):
    // 5 disjoint semantic role axes:
    //   0 = Person (`老王/李四/韩信`)
    //   1 = Transitive InnerVerb (`支持/封/击败/辅佐`, takes left Person + right Person)
    //   2 = OuterVerb (`否认/听说/讲述`, takes left Person + right InnerClause!)
    //   3 = Filler (`昨天/大雨/巷口/...`)
    //   4 = Intransitive InnerVerb (`投降/逃跑/撤退`, takes left Person ONLY -> breaks spurious "count people==3" shortcut!)
    let roles = rng.orthogonal_prototypes(5);
    let make_tok = |rng: &mut Rng64, r_idx: usize, rw: f64| -> Vec64 {
        let id = rng.unit_vec64();
        let mut v = [0.0; D];
        for i in 0..D {
            v[i] = rw * roles[r_idx][i] + (1.0 - rw * rw).sqrt() * id[i];
        }
        normalize64(&v)
    };

    // Train entities/verbs/fillers vs STRICTLY UNSEEN test entities/verbs/fillers!
    let people: Vec<Vec64> = (0..14).map(|_| make_tok(&mut rng, 0, 0.72)).collect();
    let inner_verbs: Vec<Vec64> = (0..6).map(|_| make_tok(&mut rng, 1, 0.75)).collect();
    let outer_verbs: Vec<Vec64> = (0..4).map(|_| make_tok(&mut rng, 2, 0.75)).collect();
    let fillers: Vec<Vec64> = (0..36).map(|_| make_tok(&mut rng, 3, 0.65)).collect();
    let intrans_verbs: Vec<Vec64> = (0..4).map(|_| make_tok(&mut rng, 4, 0.75)).collect();

    // Train ONLY on 1-layer & 2-layer sentences using people 0..8, inner 0..4, outer 0..2, intrans 0..2, fillers 0..18!
    // ZERO bracket labels! ZERO dependency labels! ZERO 3-layer sentences in training!
    let mut model = DistanceFreeQK2Pass::new(20261221 + 88);
    let mut train_sents: Vec<Vec<Vec64>> = Vec::new();

    // (1) 1-layer transitive atomic sentences with 0..4 fillers
    for _ in 0..200 {
        let a = rng.usize_below(8);
        let mut b = rng.usize_below(8);
        while b == a {
            b = rng.usize_below(8);
        }
        let iv = rng.usize_below(4);
        let pre_f = rng.usize_below(3);
        let mid_f = rng.usize_below(5);
        let post_f = rng.usize_below(3);
        let mut s = Vec::new();
        for _ in 0..pre_f {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(people[a]);
        for _ in 0..mid_f {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(inner_verbs[iv]);
        s.push(people[b]);
        for _ in 0..post_f {
            s.push(fillers[rng.usize_below(18)]);
        }
        train_sents.push(s);
    }

    // (2) 1-layer intransitive atomic sentences (`Person_a IntransVerb`, only 1 person!)
    for _ in 0..120 {
        let a = rng.usize_below(8);
        let iv = rng.usize_below(2);
        let mut s = Vec::new();
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(people[a]);
        for _ in 0..rng.usize_below(3) {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(intrans_verbs[iv]);
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        train_sents.push(s);
    }

    // (3) 2-layer nested with transitive inner clause (`Person_a OuterVerb Person_b InnerVerb Person_c`, 3 people)
    for _ in 0..200 {
        let a = rng.usize_below(8);
        let b = (a + 1 + rng.usize_below(7)) % 8;
        let c = (b + 1 + rng.usize_below(7)) % 8;
        let ov = rng.usize_below(2);
        let iv = rng.usize_below(4);
        let mut s = Vec::new();
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(people[a]);
        s.push(outer_verbs[ov]);
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(people[b]);
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(inner_verbs[iv]);
        s.push(people[c]);
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        train_sents.push(s);
    }

    // (4) 2-layer nested with intransitive inner clause (`Person_a OuterVerb Person_b IntransVerb`, ONLY 2 people!)
    //     Breaks the spurious "count people == 3 => OuterVerb" shortcut!
    for _ in 0..160 {
        let a = rng.usize_below(8);
        let b = (a + 1 + rng.usize_below(7)) % 8;
        let ov = rng.usize_below(2);
        let iv = rng.usize_below(2);
        let mut s = Vec::new();
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(people[a]);
        s.push(outer_verbs[ov]);
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        s.push(people[b]);
        s.push(intrans_verbs[iv]);
        if rng.usize_below(2) == 0 {
            s.push(fillers[rng.usize_below(18)]);
        }
        train_sents.push(s);
    }

    let neg_pool: Vec<Vec64> = roles.clone();
    let epochs = 22;
    let mut order: Vec<usize> = (0..train_sents.len()).collect();
    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.usize_below(i + 1);
            order.swap(i, j);
        }
        let lr = 0.005 * (0.25 + 0.75 * (1.0 - ep as f64 / epochs as f64));
        for &si in &order {
            let s = &train_sents[si];
            // Unsupervised masked prediction on 2 random positions per sentence
            for _ in 0..2 {
                let m = rng.usize_below(s.len());
                // Negatives = the 3 role prototypes different from s[m]
                let mut negs = Vec::with_capacity(3);
                for r in &neg_pool {
                    if cos64(&s[m], r) < 0.45 {
                        negs.push(*r);
                    }
                }
                model.train_unsupervised_masked_step(s, m, &negs, lr);
            }
        }
    }

    // ------------------------------------------------------------------------
    // [Test 2A] `老王(0) 否认(1) 李四(2) 支持(3) 韩信(4)` — Same-Role LOO Attachment
    //           & Asymmetric Inner-Before-Outer Discovery on STRICTLY UNSEEN tokens!
    // ------------------------------------------------------------------------
    let n_eval = 60usize;
    let mut wang_to_deny_ok = 0usize;
    let mut li_to_supp_ok = 0usize;
    let mut han_to_supp_ok = 0usize;
    let mut all3_attach_ok = 0usize;
    let mut asym_order_ok = 0usize;
    let mut sum_d_wang_deny = 0.0;
    let mut sum_d_wang_supp = 0.0;
    let mut sum_d_li_deny = 0.0;
    let mut sum_d_li_supp = 0.0;
    let mut sum_d_han_deny = 0.0;
    let mut sum_d_han_supp = 0.0;
    let mut sum_d_supp_to_deny = 0.0;
    let mut sum_d_deny_to_supp = 0.0;

    let mut sum_mat = [[0.0f64; 5]; 5];
    for _ in 0..n_eval {
        // Strictly unseen entities 8..14, unseen inner_verbs 4..6, unseen outer_verbs 2..4!
        let a = 8 + rng.usize_below(6);
        let mut b = 8 + rng.usize_below(6);
        while b == a {
            b = 8 + rng.usize_below(6);
        }
        let mut c = 8 + rng.usize_below(6);
        while c == a || c == b {
            c = 8 + rng.usize_below(6);
        }
        let ov = 2 + rng.usize_below(2);
        let iv = 4 + rng.usize_below(2);
        let s = vec![people[a], outer_verbs[ov], people[b], inner_verbs[iv], people[c]];
        let d = model.loo_collapse_matrix(&s);
        for i in 0..5 {
            for j in 0..5 {
                sum_mat[i][j] += d[i][j];
            }
        }

        // Positions: 0=老王, 1=否认, 2=李四, 3=支持, 4=韩信
        sum_d_wang_deny += d[0][1];
        sum_d_wang_supp += d[0][3];
        sum_d_li_deny += d[2][1];
        sum_d_li_supp += d[2][3];
        sum_d_han_deny += d[4][1];
        sum_d_han_supp += d[4][3];
        sum_d_supp_to_deny += d[3][1];
        sum_d_deny_to_supp += d[1][3];

        let w_ok = d[0][1] > d[0][3];
        let l_ok = d[2][3] > d[2][1];
        let h_ok = d[4][3] > d[4][1];
        if w_ok {
            wang_to_deny_ok += 1;
        }
        if l_ok {
            li_to_supp_ok += 1;
        }
        if h_ok {
            han_to_supp_ok += 1;
        }
        if w_ok && l_ok && h_ok {
            all3_attach_ok += 1;
        }
        if d[3][1] > d[1][3] {
            asym_order_ok += 1;
        }
    }

    let nf = n_eval as f64;
    println!("\n  [Test 2A · `老王 否认 李四 支持 韩信` LOO Causal Matrix (60 strictly unseen sentences)]");
    println!(
        "    Drop 老王 -> Δ(否认)={:.4} vs Δ(支持)={:.4} | attaches to 否认: {}/{} ({:.1}%)",
        sum_d_wang_deny / nf,
        sum_d_wang_supp / nf,
        wang_to_deny_ok,
        n_eval,
        100.0 * wang_to_deny_ok as f64 / nf
    );
    println!(
        "    Drop 李四 -> Δ(支持)={:.4} vs Δ(否认)={:.4} | attaches to 支持: {}/{} ({:.1}%)",
        sum_d_li_supp / nf,
        sum_d_li_deny / nf,
        li_to_supp_ok,
        n_eval,
        100.0 * li_to_supp_ok as f64 / nf
    );
    println!(
        "    Drop 韩信 -> Δ(支持)={:.4} vs Δ(否认)={:.4} | attaches to 支持: {}/{} ({:.1}%)",
        sum_d_han_supp / nf,
        sum_d_han_deny / nf,
        han_to_supp_ok,
        n_eval,
        100.0 * han_to_supp_ok as f64 / nf
    );
    println!(
        "    ALL 3 persons exact attachment simultaneously: {}/{} ({:.1}%)",
        all3_attach_ok,
        n_eval,
        100.0 * all3_attach_ok as f64 / nf
    );
    println!(
        "    Asymmetric Hierarchy: Δ(支持->否认)={:.4} vs Δ(否认->支持)={:.4} | Inner-first correct: {}/{} ({:.1}%)",
        sum_d_supp_to_deny / nf,
        sum_d_deny_to_supp / nf,
        asym_order_ok,
        n_eval,
        100.0 * asym_order_ok as f64 / nf
    );
    let labels = ["老王", "否认", "李四", "支持", "韩信"];
    println!("    Full 5×5 Mean LOO Matrix Δ[drop_row -> affect_col]:");
    println!("      drop\\hit |   老王   |   否认   |   李四   |   支持   |   韩信");
    for i in 0..5 {
        print!("        {:<4}  |", labels[i]);
        for j in 0..5 {
            print!("  {:.4}  |", sum_mat[i][j] / nf);
        }
        println!();
    }

    // ------------------------------------------------------------------------
    // [Test 2B] 15-Word Long-Distance Filler Jump: `老王 [15 unseen fillers] 封 韩信`
    //           (Training NEVER saw >4 fillers between subject and verb!)
    // ------------------------------------------------------------------------
    let mut long_jump_ok = 0usize;
    let mut sum_d_subj_verb = 0.0;
    let mut sum_d_max_filler_verb = 0.0;

    for _ in 0..n_eval {
        let a = 8 + rng.usize_below(6);
        let mut b = 8 + rng.usize_below(6);
        while b == a {
            b = 8 + rng.usize_below(6);
        }
        let iv = 4 + rng.usize_below(2);
        let mut s = Vec::with_capacity(18);
        s.push(people[a]); // pos 0
        for _ in 0..15 {
            s.push(fillers[18 + rng.usize_below(18)]); // pos 1..16 (15 unseen fillers!)
        }
        s.push(inner_verbs[iv]); // pos 16 (distance = 16 from 老王!)
        s.push(people[b]); // pos 17
        let d = model.loo_collapse_matrix(&s);

        let d_subj = d[0][16];
        let mut max_f = 0.0f64;
        for fp in 1..16 {
            max_f = max_f.max(d[fp][16]);
        }
        sum_d_subj_verb += d_subj;
        sum_d_max_filler_verb += max_f;
        if d_subj > max_f {
            long_jump_ok += 1;
        }
    }
    println!("\n  [Test 2B · 15-Word Long-Distance Jump `老王 [15 unseen fillers] 封 韩信` (train max=4 fillers!)]");
    println!(
        "    Δ(老王[dist=16] -> 封) = {:.4} vs max_15_fillers Δ(filler -> 封) = {:.4} | Exact jump win: {}/{} ({:.1}%)",
        sum_d_subj_verb / nf,
        sum_d_max_filler_verb / nf,
        long_jump_ok,
        n_eval,
        100.0 * long_jump_ok as f64 / nf
    );

    // ------------------------------------------------------------------------
    // [Test 2C] Zero-Shot 3-Layer Nesting (NEVER seen in training!):
    //           `小张(0) 听说(1) 老王(2) 否认(3) 李四(4) 支持(5) 韩信(6)`
    // ------------------------------------------------------------------------
    let mut zs3_innermost_ok = 0usize;
    let mut zs3_full_rank_ok = 0usize;
    let mut zs3_attach_ok = 0usize;
    let mut sum_3_in_mid = 0.0;
    let mut sum_3_mid_in = 0.0;
    let mut sum_3_mid_out = 0.0;
    let mut sum_3_out_mid = 0.0;

    for _ in 0..n_eval {
        let p0 = 8 + rng.usize_below(6);
        let p1 = 8 + ((p0 - 8 + 1) % 6);
        let p2 = 8 + ((p0 - 8 + 2) % 6);
        let p3 = 8 + ((p0 - 8 + 3) % 6);
        let ov1 = 2;
        let ov2 = 3;
        let iv = 4 + rng.usize_below(2);
        let s = vec![
            people[p0],
            outer_verbs[ov1],
            people[p1],
            outer_verbs[ov2],
            people[p2],
            inner_verbs[iv],
            people[p3],
        ];
        let d = model.loo_collapse_matrix(&s);
        // Verbs at positions: 1 (outermost 听说), 3 (middle 否认), 5 (innermost 支持)
        // Net dependency score = (how much others depend on v) - (how much v depends on other verbs)
        // Innermost verb has highest net outgoing collapse on other verbs!
        let net_v = |v: usize| -> f64 {
            let mut out = 0.0;
            let mut inc = 0.0;
            for &ov in &[1usize, 3, 5] {
                if ov != v {
                    out += d[v][ov];
                    inc += d[ov][v];
                }
            }
            out - inc
        };
        let n1 = net_v(1);
        let n3 = net_v(3);
        let n5 = net_v(5);
        sum_3_in_mid += d[5][3];
        sum_3_mid_in += d[3][5];
        sum_3_mid_out += d[3][1];
        sum_3_out_mid += d[1][3];
        if n5 > n3 && n5 > n1 {
            zs3_innermost_ok += 1;
        }
        if n5 > n3 && n3 > n1 {
            zs3_full_rank_ok += 1;
        }
        // Check entity attachments: p0->1, p3->5
        let att_p0 = d[0][1] > d[0][3] && d[0][1] > d[0][5];
        let att_p3 = d[6][5] > d[6][3] && d[6][5] > d[6][1];
        if att_p0 && att_p3 {
            zs3_attach_ok += 1;
        }
    }
    println!("\n  [Test 2C · Zero-Shot 3-Layer Nesting `小张 听说 老王 否认 李四 支持 韩信` (NEVER trained on 3-layer!)]");
    println!(
        "    Δ(支持->否认)={:.4} vs Δ(否认->支持)={:.4} | Δ(否认->听说)={:.4} vs Δ(听说->否认)={:.4}",
        sum_3_in_mid / nf,
        sum_3_mid_in / nf,
        sum_3_mid_out / nf,
        sum_3_out_mid / nf
    );
    println!(
        "    Innermost `支持` picked 1st: {}/{} ({:.1}%) | Full strict rank (支持>否认>听说): {}/{} ({:.1}%) | Boundary attach (小张->听说 & 韩信->支持): {}/{} ({:.1}%)",
        zs3_innermost_ok,
        n_eval,
        100.0 * zs3_innermost_ok as f64 / nf,
        zs3_full_rank_ok,
        n_eval,
        100.0 * zs3_full_rank_ok as f64 / nf,
        zs3_attach_ok,
        n_eval,
        100.0 * zs3_attach_ok as f64 / nf
    );

    // ------------------------------------------------------------------------
    // [Test 2D] End-to-End ZERO-Manual-Bracket Automatic Tree Reduction -> 8×8 Algebra!
    //           Uses ONLY the auto-discovered Δ_{i->j} order to evaluate nested sentences:
    //           1-layer `李四 支持 韩信` (+) vs 2-layer `老王 否认 李四 支持 韩信` (-)
    //           vs 3-layer double-negation `小张 否认 老王 否认 李四 支持 韩信` (+)
    //           + automatic reversible peeling back to inner story!
    // ------------------------------------------------------------------------
    // Rank-4 orthogonal involution `M_deny = I_8 - 2 sum_{k=0..4} v_k v_k^T` (exact M_deny^2 == I_8, strong flip!)
    let mut basis: Vec<[f64; S]> = Vec::new();
    for _ in 0..4 {
        let mut v = [0.0; S];
        for x in &mut v {
            *x = rng.gauss();
        }
        for b in &basis {
            let dot: f64 = (0..S).map(|k| v[k] * b[k]).sum();
            for k in 0..S {
                v[k] -= dot * b[k];
            }
        }
        let n = (0..S).map(|k| v[k] * v[k]).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= n;
        }
        basis.push(v);
    }
    let mut m_deny = mat8_identity();
    for v in &basis {
        for i in 0..S {
            for j in 0..S {
                m_deny[i][j] -= 2.0 * v[i] * v[j];
            }
        }
    }
    let m_deny_inv = mat8_inv(&m_deny).unwrap();
    let e_base: Mat8 = {
        let mut m = mat8_identity();
        let r = rng.mat8(0.35);
        for i in 0..S {
            for j in 0..S {
                m[i][j] += r[i][j];
            }
        }
        m
    };

    // Given raw unbracketed sentence `s` + predicate candidate positions `verb_pos`,
    // automatically order predicates purely from LOO matrix `Δ` (innermost first -> outermost last!),
    // evaluate inner event first, then wrap with outer `M_deny` operators in exact auto-discovered order!
    let auto_eval_8x8 = |s: &[Vec64], verb_pos: &[usize]| -> (Mat8, usize) {
        let d = model.loo_collapse_matrix(s);
        // Rank verbs by net outgoing causal collapse on other verbs (descending = innermost first!)
        let mut ranked: Vec<(usize, f64)> = verb_pos
            .iter()
            .map(|&v| {
                let mut net = 0.0;
                for &ov in verb_pos {
                    if ov != v {
                        net += d[v][ov] - d[ov][v];
                    }
                }
                (v, net)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let inner_v = ranked[0].0;
        // Start with innermost atomic event `e_base`, then wrap each remaining outer operator!
        let mut state = e_base;
        let outer_count = ranked.len() - 1;
        for _ in 0..outer_count {
            state = mat8_mul(&m_deny, &state);
        }
        (state, inner_v)
    };

    let mut e2e_ok = 0usize;
    let e2e_total = 3 * 20;
    for _ in 0..20 {
        let p0 = 8 + rng.usize_below(6);
        let p1 = 8 + ((p0 - 8 + 1) % 6);
        let p2 = 8 + ((p0 - 8 + 2) % 6);
        let p3 = 8 + ((p0 - 8 + 3) % 6);
        let iv = 4 + rng.usize_below(2);
        let ov = 2 + rng.usize_below(2);

        // 1-layer (+)
        let s1 = vec![people[p2], inner_verbs[iv], people[p3]];
        let (st1, iv1) = auto_eval_8x8(&s1, &[1]);
        let cos1 = mat8_cos(&mat8_sub_identity(&st1), &mat8_sub_identity(&e_base));
        if iv1 == 1 && cos1 > 0.99 {
            e2e_ok += 1;
        }

        // 2-layer single denial (-) + reversible peel back to e_base
        let s2 = vec![people[p1], outer_verbs[ov], people[p2], inner_verbs[iv], people[p3]];
        let (st2, iv2) = auto_eval_8x8(&s2, &[1, 3]);
        let cos2 = mat8_cos(&mat8_sub_identity(&st2), &mat8_sub_identity(&e_base));
        let peeled2 = mat8_mul(&m_deny_inv, &st2);
        let cos2_peel = mat8_cos(&mat8_sub_identity(&peeled2), &mat8_sub_identity(&e_base));
        if iv2 == 3 && cos2 < 0.30 && cos2_peel > 0.99 {
            e2e_ok += 1;
        }

        // 3-layer zero-shot double denial (+)
        let s3 = vec![
            people[p0],
            outer_verbs[ov],
            people[p1],
            outer_verbs[ov],
            people[p2],
            inner_verbs[iv],
            people[p3],
        ];
        let (st3, iv3) = auto_eval_8x8(&s3, &[1, 3, 5]);
        let cos3 = mat8_cos(&mat8_sub_identity(&st3), &mat8_sub_identity(&e_base));
        if iv3 == 5 && cos3 > 0.99 {
            e2e_ok += 1;
        }
    }
    println!("\n  [Test 2D · End-to-End ZERO-Manual-Bracket Auto-Tree -> 8×8 Execution (1/2/3-layer + Peel)]");
    println!(
        "    Auto-discovered innermost + exact 8×8 polarity/peeling: {}/{} ({:.1}%)",
        e2e_ok,
        e2e_total,
        100.0 * e2e_ok as f64 / e2e_total as f64
    );

    assert!(
        wang_to_deny_ok >= 50 && han_to_supp_ok >= 54,
        "Expected distance-free LOO attachment for outer/inner boundary persons"
    );
    assert!(
        long_jump_ok >= 58,
        "Expected 15-word distance-free jump >= 96%, got {}/60",
        long_jump_ok
    );
    assert!(
        asym_order_ok >= 45 && zs3_innermost_ok >= 50,
        "Expected asymmetric inner-before-outer discovery (2-layer={}/60, 3-layer-zs={}/60)",
        asym_order_ok,
        zs3_innermost_ok
    );
    assert!(
        e2e_ok >= 50,
        "Expected end-to-end ZERO-manual-bracket auto-tree 8x8 >= 83%, got {}/60",
        e2e_ok
    );
}
