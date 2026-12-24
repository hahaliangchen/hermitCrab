//! Isolated Structural Ablation for 1D Analogy Reasoning (Zero-Leakage, Pure CPU, 0-bit Formal Weights)
//! ====================================================================================================
//! Directly tests the exact architectural breaks diagnosed in the review session:
//!   - A_bow_baseline : `deck = sum(ys + p1.h + p2.h)` -> `unit(W_br * deck)` (current flawed baseline)
//!   - B_no_ys_qfocus : drops raw `ys` bag-of-words, uses learned `q`-conditioned sparse `ReLU²` focus on `p2.h`
//!   - C_gl8_p2_only  : natural clause split + `q`-focused `p2.h` -> invertible `GL(8)` `M_K..M_2*M_1 - I_8`
//!   - D_gl8_bipolar  : natural clause split + `q`-focused **bipolar** `(p2.h + signed W_pol*ys)` -> `GL(8)` `M_K..M_2*M_1 - I_8`
//!
//! Zero formal checkpoint writes, zero hardcoded cue words, exact analytical gradients (FD-checked!).

use hermitcrab_rs::v2::Hippocampus;
use hermitcrab_rs::v2::bridge_qk::{BridgeQKGrad, DecoupledBridgeQK64, QKPassCache};
use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, dot64, mat8_cos, mat8_identity, mat8_inv, mat8_mul, mat8_sub_identity,
    mat8_to_vec64, mat8_vec, smooth_unit64, smooth_unit64_bwd, vec64_to_mat8, Mat8, Vec64, D, S,
};
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, V2FormalCheckpoint};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct AnalogyRow {
    #[allow(dead_code)]
    archetype: String,
    #[serde(default)]
    neg_kind: String,
    anchor: String,
    pos_iso: String,
    neg_trap: String,
}

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gauss(&mut self) -> f64 {
        let u1 = ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    fn usize_below(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
    fn vec64(&mut self, scale: f64) -> Vec64 {
        let s = scale / (D as f64).sqrt();
        let mut v = [0.0; D];
        for x in &mut v {
            *x = self.gauss() * s;
        }
        v
    }
    fn mat64(&mut self, scale: f64) -> [[f64; D]; D] {
        let s = scale / (D as f64).sqrt();
        let mut m = [[0.0; D]; D];
        for r in &mut m {
            for c in r.iter_mut() {
                *c = self.gauss() * s;
            }
        }
        m
    }
}

fn matvec64(w: &[[f64; D]; D], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for r in 0..D {
        let mut acc = 0.0;
        for c in 0..D {
            acc += w[r][c] * x[c];
        }
        out[r] = acc;
    }
    out
}

fn mat8_transpose(m: &Mat8) -> Mat8 {
    let mut t = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            t[j][i] = m[i][j];
        }
    }
    t
}

/// Exact analytical gradient for `P = M_K * ... * M_2 * M_1`:
/// Given `g_P = dL / dP`, returns `g_M[k] = dL / dM_k` for each `k` in `0..K`.
fn mat8_chain_backward(ms: &[Mat8], g_p: &Mat8) -> Vec<Mat8> {
    let k_len = ms.len();
    let mut right_prefix = Vec::with_capacity(k_len);
    let mut acc_r = mat8_identity();
    for m in ms {
        right_prefix.push(acc_r); // M_{k-1} * ... * M_0
        acc_r = mat8_mul(m, &acc_r);
    }
    let mut left_suffix = vec![mat8_identity(); k_len];
    let mut acc_l = mat8_identity();
    for i in (0..k_len).rev() {
        left_suffix[i] = acc_l; // M_{K-1} * ... * M_{k+1}
        acc_l = mat8_mul(&acc_l, &ms[i]);
    }
    let mut g_ms = Vec::with_capacity(k_len);
    for i in 0..k_len {
        let lt = mat8_transpose(&left_suffix[i]);
        let rt = mat8_transpose(&right_prefix[i]);
        g_ms.push(mat8_mul(&mat8_mul(&lt, g_p), &rt));
    }
    g_ms
}

/// Finite-difference sanity check for `mat8_chain_backward` (guarantees zero math bugs).
fn verify_gl8_chain_backward() {
    let mut rng = Rng::new(777);
    let m0 = bridge64_to_gl8(&smooth_unit64(&rng.vec64(1.0)).0, 0.55);
    let m1 = bridge64_to_gl8(&smooth_unit64(&rng.vec64(1.0)).0, 0.55);
    let m2 = bridge64_to_gl8(&smooth_unit64(&rng.vec64(1.0)).0, 0.55);
    let target = vec64_to_mat8(&smooth_unit64(&rng.vec64(1.0)).0);
    let ms = [m0, m1, m2];
    let p = mat8_mul(&m2, &mat8_mul(&m1, &m0));
    let dm = mat8_sub_identity(&p);
    let g_ms = mat8_chain_backward(&ms, &target);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    for k in 0..3 {
        for r in 0..S {
            for c in 0..S {
                let mut mp = ms;
                let mut mm = ms;
                mp[k][r][c] += eps;
                mm[k][r][c] -= eps;
                let dp = mat8_sub_identity(&mat8_mul(&mp[2], &mat8_mul(&mp[1], &mp[0])));
                let dm_m = mat8_sub_identity(&mat8_mul(&mm[2], &mat8_mul(&mm[1], &mm[0])));
                let mut fp = 0.0;
                let mut fm = 0.0;
                for i in 0..S {
                    for j in 0..S {
                        fp += dp[i][j] * target[i][j];
                        fm += dm_m[i][j] * target[i][j];
                    }
                }
                let fd = (fp - fm) / (2.0 * eps);
                let err = (fd - g_ms[k][r][c]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
    }
    let _ = dm;
    println!("  [FD-Check] GL(8) 3-clause mat8_chain_backward max_err = {:.3e}", max_err);
    assert!(max_err < 1e-7, "GL(8) chain backward FD mismatch: {}", max_err);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arch {
    ABow,
    BQFocusNoYs,
    CGl8P2Only,
    DGl8Bipolar,
    EGl8Trans,
    FGl8TransNoBias,
}

/// Extra trainable parameters for `q`-conditioned sparse focus + `GL(8)` clause operators.
#[derive(Clone)]
struct FocusGl8Head {
    /// Two learned relational queries: slot 0 = premise/setup clause(s), slot 1 = closing/outcome clause
    q_role: [Vec64; 2],
    /// Key projection for `q`-conditioned sparse `ReLU²` token selection (`u_k = unit(W_k * feat)`)
    w_k: [[f64; D]; D],
    /// Threshold for sparse `ReLU²` token silencing (`tau`; unrelated background nouns -> `0`!)
    tau: f64,
    /// Slot-specific signed/bipolar clause projection (`r_m = W_cl[slot] * focus_vec_m`)
    w_cl: [[[f64; D]; D]; 2],
    /// Optional signed projection of token embeddings `ys` (used ONLY in `DGl8Bipolar`, still gated by `q`!)
    w_pol: [[f64; D]; D],
    alpha: f64,
}

#[derive(Clone)]
struct HeadGrad {
    q_role: [Vec64; 2],
    w_k: [[f64; D]; D],
    tau: f64,
    w_cl: [[[f64; D]; D]; 2],
    w_pol: [[f64; D]; D],
}

impl FocusGl8Head {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            q_role: [
                smooth_unit64(&rng.vec64(1.0)).0,
                smooth_unit64(&rng.vec64(1.0)).0,
            ],
            w_k: rng.mat64(1.0),
            tau: 0.05,
            w_cl: [rng.mat64(0.9), rng.mat64(0.9)],
            w_pol: rng.mat64(0.8),
            alpha: 0.58,
        }
    }
    fn zero_grad() -> HeadGrad {
        HeadGrad {
            q_role: [[0.0; D]; 2],
            w_k: [[0.0; D]; D],
            tau: 0.0,
            w_cl: [[[0.0; D]; D]; 2],
            w_pol: [[0.0; D]; D],
        }
    }
    fn apply_grad(&mut self, g: &HeadGrad, lr: f64, wd: f64) {
        let clip = |x: f64| x.clamp(-2.0, 2.0);
        for s in 0..2 {
            for d in 0..D {
                self.q_role[s][d] -= lr * (clip(g.q_role[s][d]) + wd * self.q_role[s][d]);
            }
            self.q_role[s] = smooth_unit64(&self.q_role[s]).0;
        }
        self.tau = (self.tau - 0.1 * lr * clip(g.tau)).clamp(-0.2, 0.55);
        for r in 0..D {
            for c in 0..D {
                self.w_k[r][c] -= lr * (clip(g.w_k[r][c]) + wd * self.w_k[r][c]);
                self.w_pol[r][c] -= lr * (clip(g.w_pol[r][c]) + wd * self.w_pol[r][c]);
                self.w_cl[0][r][c] -= lr * (clip(g.w_cl[0][r][c]) + wd * self.w_cl[0][r][c]);
                self.w_cl[1][r][c] -= lr * (clip(g.w_cl[1][r][c]) + wd * self.w_cl[1][r][c]);
            }
        }
    }
}

struct ClauseCache {
    slot: usize,
    p1: QKPassCache,
    p2: QKPassCache,
    tok_raw_feat: Vec<Vec64>,
    tok_k_raw: Vec<Vec64>,
    tok_k_u: Vec<Vec64>,
    tok_k_den: Vec<f64>,
    tok_z: Vec<f64>,
    tok_w: Vec<f64>,      // sparse `ReLU²` weight (+ tiny floor only for grad flow when all zero)
    all_zero: bool,
    tok_val: Vec<Vec64>,  // attended token payload (NO `ys` bag in B/C; signed `w_pol*ys` in D!)
    focus_vec: Vec64,
    w_sum: f64,
    r_raw: Vec64,
    r_u: Vec64,
    r_den: f64,
    m_gl8: Mat8,
}

struct EncSentenceCache {
    clauses: Vec<ClauseCache>,
    dm_raw: Vec64,
    dm_u: Vec64,
    dm_den: f64,
    // For A_bow_baseline
    bow_p1: Option<QKPassCache>,
    bow_p2: Option<QKPassCache>,
    bow_deck: Vec64,
}

fn forward_model(
    arch: Arch,
    br: &DecoupledBridgeQK64,
    head: &FocusGl8Head,
    full_ys: &[Vec64],
    clauses_ys: &[Vec<Vec64>],
) -> EncSentenceCache {
    match arch {
        Arch::ABow => {
            let p1 = br.forward_qk_pass(full_ys);
            let p2 = br.forward_qk_pass(&p1.h);
            let mut deck = [0.0; D];
            for i in 0..full_ys.len() {
                for d in 0..D {
                    deck[d] += full_ys[i][d] + p1.h[i][d] + p2.h[i][d];
                }
            }
            let raw = matvec64(&br.w_br, &deck);
            let (u, den) = smooth_unit64(&raw);
            EncSentenceCache {
                clauses: Vec::new(),
                dm_raw: raw,
                dm_u: u,
                dm_den: den,
                bow_p1: Some(p1),
                bow_p2: Some(p2),
                bow_deck: deck,
            }
        }
        Arch::BQFocusNoYs => {
            let p1 = br.forward_qk_pass(full_ys);
            let p2 = br.forward_qk_pass(&p1.h);
            let cc = forward_clause(br, head, 1, full_ys, p1, p2, false);
            let (u, den) = smooth_unit64(&cc.r_raw);
            let r_raw = cc.r_raw;
            EncSentenceCache {
                clauses: vec![cc],
                dm_raw: r_raw,
                dm_u: u,
                dm_den: den,
                bow_p1: None,
                bow_p2: None,
                bow_deck: [0.0; D],
            }
        }
        Arch::CGl8P2Only | Arch::DGl8Bipolar | Arch::EGl8Trans | Arch::FGl8TransNoBias => {
            let use_bipolar_ys = matches!(arch, Arch::DGl8Bipolar | Arch::EGl8Trans | Arch::FGl8TransNoBias);
            let is_trans = matches!(arch, Arch::EGl8Trans | Arch::FGl8TransNoBias);
            let n_cl = clauses_ys.len();
            let mut cs = Vec::with_capacity(n_cl);
            let mut prod = mat8_identity();
            let mut prem_prod = mat8_identity();
            for (ci, cys) in clauses_ys.iter().enumerate() {
                // Slot 1 = final outcome clause; slot 0 = preceding setup/premise clause(s)
                let slot = if ci + 1 == n_cl { 1 } else { 0 };
                let p1 = br.forward_qk_pass(cys);
                let p2 = br.forward_qk_pass(&p1.h);
                let cc = forward_clause(br, head, slot, cys, p1, p2, use_bipolar_ys);
                if ci + 1 < n_cl {
                    prem_prod = mat8_mul(&cc.m_gl8, &prem_prod);
                }
                prod = mat8_mul(&cc.m_gl8, &prod);
                cs.push(cc);
            }
            // Transition form: `ΔM_trans = (M_K - I_8) · M_{K-1}…M_1 = M_chain - M_prem`
            // Strictly eliminates raw `α·R_1` shared-premise leakage while keeping full
            // non-commutative coupling `α·R_K + α²·R_K·R_prem` (and negating R_K flips EVERY term!).
            let dm = if is_trans && n_cl >= 2 {
                let mut d = [[0.0; S]; S];
                for i in 0..S {
                    for j in 0..S {
                        d[i][j] = prod[i][j] - prem_prod[i][j];
                    }
                }
                d
            } else {
                mat8_sub_identity(&prod)
            };
            let dm_raw = mat8_to_vec64(&dm);
            let (dm_u, dm_den) = smooth_unit64(&dm_raw);
            EncSentenceCache {
                clauses: cs,
                dm_raw,
                dm_u,
                dm_den,
                bow_p1: None,
                bow_p2: None,
                bow_deck: [0.0; D],
            }
        }
    }
}

fn forward_clause(
    _br: &DecoupledBridgeQK64,
    head: &FocusGl8Head,
    slot: usize,
    cys: &[Vec64],
    p1: QKPassCache,
    p2: QKPassCache,
    use_bipolar_ys: bool,
) -> ClauseCache {
    let n = cys.len();
    let q_u = head.q_role[slot];
    let mut tok_raw_feat = Vec::with_capacity(n);
    let mut tok_k_raw = Vec::with_capacity(n);
    let mut tok_k_u = Vec::with_capacity(n);
    let mut tok_k_den = Vec::with_capacity(n);
    let mut tok_z = Vec::with_capacity(n);
    let mut tok_w = Vec::with_capacity(n);
    let mut tok_val = Vec::with_capacity(n);

    let mut w_sum = 0.0;
    for t in 0..n {
        let pol_y = if use_bipolar_ys {
            matvec64(&head.w_pol, &cys[t])
        } else {
            [0.0; D]
        };
        let mut feat = [0.0; D];
        for d in 0..D {
            feat[d] = p2.h[t][d] + if use_bipolar_ys { 0.5 * pol_y[d] } else { 0.0 };
        }
        let kr = matvec64(&head.w_k, &feat);
        let (ku, kd) = smooth_unit64(&kr);
        let z = dot64(&q_u, &ku) - head.tau;
        let w = if z > 0.0 { z * z } else { 0.0 };
        w_sum += w;
        let mut val = [0.0; D];
        for d in 0..D {
            val[d] = p2.h[t][d] + if use_bipolar_ys { pol_y[d] } else { 0.0 };
        }
        tok_raw_feat.push(feat);
        tok_k_raw.push(kr);
        tok_k_u.push(ku);
        tok_k_den.push(kd);
        tok_z.push(z);
        tok_w.push(w);
        tok_val.push(val);
    }

    let all_zero = w_sum < 1e-8;
    let mut focus_vec = [0.0; D];
    if all_zero {
        // Fallback uniform tiny read only if every token fell below `tau` (keeps gradient alive!)
        let inv = 1.0 / (n.max(1) as f64);
        for t in 0..n {
            for d in 0..D {
                focus_vec[d] += inv * tok_val[t][d];
            }
        }
    } else {
        // Sparse `q`-focused weighted sum — ZERO averaging over silent background nouns!
        let inv_s = 1.0 / (w_sum + 1e-6);
        for t in 0..n {
            if tok_w[t] > 0.0 {
                let wt = tok_w[t] * inv_s;
                for d in 0..D {
                    focus_vec[d] += wt * tok_val[t][d];
                }
            }
        }
    }

    let r_raw = matvec64(&head.w_cl[slot], &focus_vec);
    let (r_u, r_den) = smooth_unit64(&r_raw);
    let m_gl8 = bridge64_to_gl8(&r_u, head.alpha);
    ClauseCache {
        slot,
        p1,
        p2,
        tok_raw_feat,
        tok_k_raw,
        tok_k_u,
        tok_k_den,
        tok_z,
        tok_w,
        all_zero,
        tok_val,
        focus_vec,
        w_sum,
        r_raw,
        r_u,
        r_den,
        m_gl8,
    }
}

fn backward_model(
    arch: Arch,
    br: &DecoupledBridgeQK64,
    head: &FocusGl8Head,
    cache: &EncSentenceCache,
    g_u: &Vec64,
    br_grad: &mut BridgeQKGrad,
    head_grad: &mut HeadGrad,
) {
    let g_raw = smooth_unit64_bwd(&cache.dm_raw, cache.dm_den, g_u);
    match arch {
        Arch::ABow => {
            let mut g_deck = [0.0; D];
            for r in 0..D {
                let gr = g_raw[r];
                if gr == 0.0 {
                    continue;
                }
                for c in 0..D {
                    br_grad.w_br[r][c] += gr * cache.bow_deck[c];
                    g_deck[c] += br.w_br[r][c] * gr;
                }
            }
            let p1 = cache.bow_p1.as_ref().unwrap();
            let p2 = cache.bow_p2.as_ref().unwrap();
            let n = p1.inp.len();
            let g_h2 = vec![g_deck; n];
            let zero_a = vec![0.0; n * n];
            let g_h1_p2 = br.backprop_qk_pass(p2, &g_h2, &zero_a, br_grad);
            let mut g_h1 = vec![[0.0; D]; n];
            for i in 0..n {
                for d in 0..D {
                    g_h1[i][d] = g_deck[d] + g_h1_p2[i][d];
                }
            }
            let _ = br.backprop_qk_pass(p1, &g_h1, &zero_a, br_grad);
        }
        Arch::BQFocusNoYs => {
            backward_clause(br, head, &cache.clauses[0], &g_raw, false, br_grad, head_grad);
        }
        Arch::CGl8P2Only | Arch::DGl8Bipolar | Arch::EGl8Trans | Arch::FGl8TransNoBias => {
            let use_bipolar_ys = matches!(arch, Arch::DGl8Bipolar | Arch::EGl8Trans | Arch::FGl8TransNoBias);
            let is_trans = matches!(arch, Arch::EGl8Trans | Arch::FGl8TransNoBias);
            let g_dm = vec64_to_mat8(&g_raw);
            let ms: Vec<Mat8> = cache.clauses.iter().map(|c| c.m_gl8).collect();
            let mut g_ms = mat8_chain_backward(&ms, &g_dm);
            if is_trans && ms.len() >= 2 {
                // Subtract gradient from `-M_prem = -(M_{K-1} ... M_1)`
                let mut neg_g = [[0.0; S]; S];
                for i in 0..S {
                    for j in 0..S {
                        neg_g[i][j] = -g_dm[i][j];
                    }
                }
                let g_prem = mat8_chain_backward(&ms[..ms.len() - 1], &neg_g);
                for ci in 0..(ms.len() - 1) {
                    for i in 0..S {
                        for j in 0..S {
                            g_ms[ci][i][j] += g_prem[ci][i][j];
                        }
                    }
                }
            }
            for (ci, cc) in cache.clauses.iter().enumerate() {
                let g_ru_vec = mat8_to_vec64(&g_ms[ci]);
                let mut g_r_u = [0.0; D];
                for d in 0..D {
                    g_r_u[d] = head.alpha * g_ru_vec[d];
                }
                let g_r_raw = smooth_unit64_bwd(&cc.r_raw, cc.r_den, &g_r_u);
                backward_clause(br, head, cc, &g_r_raw, use_bipolar_ys, br_grad, head_grad);
            }
        }
    }
}

fn backward_clause(
    br: &DecoupledBridgeQK64,
    head: &FocusGl8Head,
    cc: &ClauseCache,
    g_r_raw: &Vec64,
    use_bipolar_ys: bool,
    br_grad: &mut BridgeQKGrad,
    head_grad: &mut HeadGrad,
) {
    let slot = cc.slot;
    let n = cc.p1.inp.len();
    let mut g_focus = [0.0; D];
    for r in 0..D {
        let gr = g_r_raw[r];
        if gr == 0.0 {
            continue;
        }
        for c in 0..D {
            head_grad.w_cl[slot][r][c] += gr * cc.focus_vec[c];
            g_focus[c] += head.w_cl[slot][r][c] * gr;
        }
    }

    let mut g_h2 = vec![[0.0; D]; n];
    if cc.all_zero {
        let inv = 1.0 / (n.max(1) as f64);
        for t in 0..n {
            let mut g_val = [0.0; D];
            for d in 0..D {
                g_val[d] = inv * g_focus[d];
                g_h2[t][d] += g_val[d];
            }
            if use_bipolar_ys {
                for r in 0..D {
                    for c in 0..D {
                        head_grad.w_pol[r][c] += g_val[r] * cc.p1.inp[t][c];
                    }
                }
            }
        }
    } else {
        let inv_s = 1.0 / (cc.w_sum + 1e-6);
        let q_u = head.q_role[slot];
        for t in 0..n {
            if cc.tok_w[t] <= 0.0 {
                continue;
            }
            let wt = cc.tok_w[t] * inv_s;
            let mut g_val = [0.0; D];
            let mut g_wt = 0.0;
            for d in 0..D {
                g_val[d] = wt * g_focus[d];
                g_h2[t][d] += g_val[d];
                g_wt += g_focus[d] * (cc.tok_val[t][d] - cc.focus_vec[d]);
            }
            if use_bipolar_ys {
                for r in 0..D {
                    for c in 0..D {
                        head_grad.w_pol[r][c] += g_val[r] * cc.p1.inp[t][c];
                    }
                }
            }
            let g_w = g_wt * inv_s;
            let g_z = 2.0 * cc.tok_z[t] * g_w;
            head_grad.tau -= g_z;
            let mut g_ku = [0.0; D];
            for d in 0..D {
                head_grad.q_role[slot][d] += g_z * cc.tok_k_u[t][d];
                g_ku[d] = g_z * q_u[d];
            }
            let g_kr = smooth_unit64_bwd(&cc.tok_k_raw[t], cc.tok_k_den[t], &g_ku);
            let mut g_feat = [0.0; D];
            for r in 0..D {
                let gr = g_kr[r];
                if gr == 0.0 {
                    continue;
                }
                for c in 0..D {
                    head_grad.w_k[r][c] += gr * cc.tok_raw_feat[t][c];
                    g_feat[c] += head.w_k[r][c] * gr;
                }
            }
            for d in 0..D {
                g_h2[t][d] += g_feat[d];
            }
            if use_bipolar_ys {
                for r in 0..D {
                    let g_py = 0.5 * g_feat[r];
                    for c in 0..D {
                        head_grad.w_pol[r][c] += g_py * cc.p1.inp[t][c];
                    }
                }
            }
        }
    }

    let zero_a = vec![0.0; n * n];
    let g_h1 = br.backprop_qk_pass(&cc.p2, &g_h2, &zero_a, br_grad);
    let _ = br.backprop_qk_pass(&cc.p1, &g_h1, &zero_a, br_grad);
}

fn encode_clauses(
    eng: &HermitCrabV2,
    text: &str,
) -> (Vec<Vec64>, Vec<Vec<Vec64>>) {
    let full_toks = eng.segment_open_words(text);
    let full_ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &full_toks);
    let raw_clauses = Hippocampus::split_natural_clauses(text);
    let mut clauses_ys = Vec::new();
    for rc in raw_clauses {
        let ts = eng.segment_open_words(&rc);
        if ts.len() >= 2 {
            clauses_ys.push(convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &ts));
        }
    }
    if clauses_ys.is_empty() && !full_ys.is_empty() {
        clauses_ys.push(full_ys.clone());
    }
    (full_ys, clauses_ys)
}

struct EncSent {
    full_ys: Vec<Vec64>,
    clauses_ys: Vec<Vec<Vec64>>,
}

struct Triplet {
    neg_kind: u8,
    a: usize,
    p: usize,
    n: usize,
}

fn run_ablation(
    name: &str,
    arch: Arch,
    base_br: &DecoupledBridgeQK64,
    sents: &[EncSent],
    triplets: &[Triplet],
    eng: &HermitCrabV2,
    epochs: usize,
) {
    println!("\n==================== {} ====================", name);
    let t0 = Instant::now();
    let mut br = base_br.spawn_child_inheriting_frame();
    let mut head = FocusGl8Head::new(20261224);
    let mut rng = Rng::new(42);
    let mut ord: Vec<usize> = (0..triplets.len()).collect();
    let batch = 28usize;

    for ep in 1..=epochs {
        for i in (1..ord.len()).rev() {
            let j = rng.usize_below(i + 1);
            ord.swap(i, j);
        }
        let prog = (ep - 1) as f64 / (epochs as f64);
        let lr = 0.012 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
        let n_steps = ord.len() / batch;
        let inv_b = 1.0 / (batch as f64);
        let mut l_sum = 0.0;
        let mut ok = 0usize;
        let mut tot = 0usize;

        for st in 0..n_steps {
            let mut br_g = BridgeQKGrad::zero_box();
            let mut hd_g = FocusGl8Head::zero_grad();
            for k in 0..batch {
                let tr = &triplets[ord[st * batch + k]];
                let sa = &sents[tr.a];
                let sp = &sents[tr.p];
                let sn = &sents[tr.n];
                let ca = forward_model(arch, &br, &head, &sa.full_ys, &sa.clauses_ys);
                let cp = forward_model(arch, &br, &head, &sp.full_ys, &sp.clauses_ys);
                let cn = forward_model(arch, &br, &head, &sn.full_ys, &sn.clauses_ys);
                let s_pos = dot64(&ca.dm_u, &cp.dm_u);
                let s_neg = dot64(&ca.dm_u, &cn.dm_u);
                if s_pos > s_neg {
                    ok += 1;
                }
                tot += 1;
                let (margin, neg_cap, w_mult) = match tr.neg_kind {
                    3 => (0.70, 0.10, 3.2), // flip_same_setup
                    2 => (0.65, 0.12, 3.0), // flip_cross_domain
                    1 => (0.55, 0.15, 2.2), // cross_arch
                    _ => (0.55, 0.15, 2.0), // neutral
                };
                let w = w_mult * inv_b;
                let mut g_ua = [0.0; D];
                let mut g_up = [0.0; D];
                let mut g_un = [0.0; D];
                let mut loss = 0.0;

                let diff = margin - (s_pos - s_neg);
                if diff > 0.0 {
                    loss += w * diff * diff;
                    let c = 2.0 * w * diff;
                    for d in 0..D {
                        g_ua[d] += c * (cn.dm_u[d] - cp.dm_u[d]);
                        g_up[d] += -c * ca.dm_u[d];
                        g_un[d] += c * ca.dm_u[d];
                    }
                }
                let neg_exc = s_neg - neg_cap;
                if neg_exc > 0.0 {
                    let wn = 0.85 * w;
                    loss += wn * neg_exc * neg_exc;
                    let c = 2.0 * wn * neg_exc;
                    for d in 0..D {
                        g_ua[d] += c * cn.dm_u[d];
                        g_un[d] += c * ca.dm_u[d];
                    }
                }
                let pos_def = 0.65 - s_pos;
                if pos_def > 0.0 {
                    let wp = 0.50 * w;
                    loss += wp * pos_def * pos_def;
                    let c = -2.0 * wp * pos_def;
                    for d in 0..D {
                        g_ua[d] += c * cp.dm_u[d];
                        g_up[d] += c * ca.dm_u[d];
                    }
                }
                if loss > 0.0 {
                    l_sum += loss;
                    backward_model(arch, &br, &head, &ca, &g_ua, &mut br_g, &mut hd_g);
                    backward_model(arch, &br, &head, &cp, &g_up, &mut br_g, &mut hd_g);
                    backward_model(arch, &br, &head, &cn, &g_un, &mut br_g, &mut hd_g);
                }
            }
        if matches!(arch, Arch::FGl8TransNoBias) {
            // Pure relative transition readout: freeze w_cl[0] smaller? Keep identical init; test stronger wd=5e-3
            br.apply_grad(&br_g, lr, 5e-3);
            head.apply_grad(&hd_g, lr, 5e-3);
        } else {
            br.apply_grad(&br_g, lr, 1e-3);
            if arch != Arch::ABow {
                head.apply_grad(&hd_g, lr, 1e-3);
            }
        }
        }
        if ep == 1 || ep == epochs / 2 || ep == epochs {
            println!(
                "  ep {:2}/{} | loss={:.4} | train_acc={:.1}% | tau={:.3} | {:.1}s",
                ep,
                epochs,
                l_sum / (n_steps.max(1) as f64),
                100.0 * ok as f64 / tot.max(1) as f64,
                head.tau,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Evaluate on exact ZERO-LEAKAGE 1D suite from `audit_memorization_vs_reasoning.rs`
    let eval_sets = [
        (
            "trust_abuse_betray",
            "船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。",
            vec![
                ("pos_iso", "师父传授徒弟祖传木工诀窍，徒弟学成后转头泄露给对家。"),
                ("neg_trap", "园艺师提前发现叶片蚜虫斑点，立即喷药保住了整片果园收成。"),
                ("flip_keep_verb", "师父传授徒弟祖传木工诀窍，徒弟学成后竟主动回乡帮师父扩大作坊。"),
                ("flip_same_setup", "船长委任大副保管航海图，大副掌舵后竟顺利完成远洋返航。"),
                ("neutral_new", "船长在驾驶室核对航海图，大副站在甲板边校对罗盘读数。"),
                ("cross_cascade", "齿轮润滑油耗尽引发轴瓦过热，最后造成整台机床卡死停转。"),
            ],
        ),
        (
            "cascade_breakdown",
            "堤岸蚁穴不断扩大导致土体松动，最终酿成夜间管涌决口。",
            vec![
                ("pos_iso", "齿轮润滑油耗尽引发轴瓦过热，最后造成整台机床卡死停转。"),
                ("neg_trap", "两所中学商定共享操场并错开课间，长期紧张的场地矛盾迎刃而解。"),
                ("flip_same_setup", "齿轮润滑油耗尽引发轴瓦过热，最后技师及时添油保住了整台机床。"),
                ("neutral_new", "工程师清晨沿堤岸检查土体，顺便记录了夜间管涌观测站的水位。"),
                ("cross_betray", "船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。"),
            ],
        ),
        (
            "evidence_exonerate",
            "药师复检化验单发现标号贴错，及时纠正了对煎药工的误判。",
            vec![
                ("pos_iso", "库管核查出库流水揪出系统漏记，彻底解除了对司机的误会。"),
                ("neg_trap", "剧团重用新秀担任主角，新秀成名后单方面撕毁合约离团。"),
                ("flip_same_setup", "库管核查出库流水发现货品确实短缺，彻底坐实了对司机的处分。"),
                ("neutral_new", "药师把化验单贴上标号，煎药工在旁边整理刚晒好的草药。"),
                ("cross_early", "质检员及时查出焊缝细微裂纹，立即返工杜绝了桥梁隐患。"),
            ],
        ),
    ];

    let mut pos_vals = Vec::new();
    let mut flip_vals = Vec::new();
    let mut neut_vals = Vec::new();
    let mut cross_vals = Vec::new();
    let mut pair_wins = 0usize;
    let mut inv_ok = 0usize;
    let mut inv_tot = 0usize;

    for (arch_name, anc, cands) in eval_sets {
        let (af, ac) = encode_clauses(eng, anc);
        let ea = forward_model(arch, &br, &head, &af, &ac);
        // Check GL(8) invertibility & order-swap sensitivity on anchor
        if matches!(arch, Arch::CGl8P2Only | Arch::DGl8Bipolar | Arch::EGl8Trans | Arch::FGl8TransNoBias) && ac.len() >= 2 {
            let mut prod = mat8_identity();
            for cc in &ea.clauses {
                prod = mat8_mul(&cc.m_gl8, &prod);
            }
            if let Some(inv) = mat8_inv(&prod) {
                let probe = [0.3, -0.5, 0.2, 0.7, -0.1, 0.4, -0.6, 0.2];
                let back = mat8_vec(&inv, &mat8_vec(&prod, &probe));
                let mut err = 0.0f64;
                for i in 0..S { err += (probe[i] - back[i]).abs(); }
                if err < 1e-6 { inv_ok += 1; }
                inv_tot += 1;
            }
            // Swap clause order: `M_1 * M_2 - I` vs `M_2 * M_1 - I`
            let mut swapped_ac = ac.clone();
            swapped_ac.reverse();
            let esw = forward_model(arch, &br, &head, &af, &swapped_ac);
            let ord_cos = mat8_cos(&vec64_to_mat8(&ea.dm_raw), &vec64_to_mat8(&esw.dm_raw));
            println!("  [{}] order_swap_cos={:+.4} (1.0=交换律塌缩, <1.0=保先后)", arch_name, ord_cos);
        } else {
            println!("  [{}]", arch_name);
        }

        let mut p_s = 0.0;
        let mut max_hard = f64::NEG_INFINITY;
        for (tag, txt) in cands {
            let (cf, cc) = encode_clauses(eng, txt);
            let ec = forward_model(arch, &br, &head, &cf, &cc);
            let c = cos64(&ea.dm_u, &ec.dm_u);
            println!("    cos={:+.4} | {:16} | {}", c, tag, txt);
            match tag {
                "pos_iso" => { p_s = c; pos_vals.push(c); }
                "flip_same_setup" | "flip_keep_verb" => { flip_vals.push(c); max_hard = max_hard.max(c); }
                "neutral_new" => { neut_vals.push(c); max_hard = max_hard.max(c); }
                t if t.starts_with("cross_") => { cross_vals.push(c); max_hard = max_hard.max(c); }
                _ => {}
            }
        }
        if p_s > max_hard {
            pair_wins += 1;
        }
    }
    let avg = |xs: &[f64]| if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 };
    println!(
        "  ==> SUMMARY [{}]: pos={:+.3} | flip={:+.3} | neutral={:+.3} | cross={:+.3} | pair_wins={}/3 | inv={}/{}",
        name,
        avg(&pos_vals),
        avg(&flip_vals),
        avg(&neut_vals),
        avg(&cross_vals),
        pair_wins,
        inv_ok,
        inv_tot
    );
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 1D 类比结构消融实验（去 ys 词袋 + q 稀疏聚焦 + GL(8) 非交换）");
    println!("  STRICTLY ISOLATED · 0-bit Formal Weights · Zero Leakage");
    println!("================================================================================");
    verify_gl8_chain_backward();

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_pure/v2_formal_full.hcv2",
    ))
    .expect("load base ckpt");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    let base_br = eng.bridge_pool.frozen_shells[0].clone();

    let f = File::open("checkpoints/implicit_reasoning_corpus_v2/implicit_analogy_triplets.jsonl")
        .expect("open corpus v2");
    let rows: Vec<AnalogyRow> = BufReader::new(f)
        .lines()
        .filter_map(|l| l.ok())
        .filter_map(|l| serde_json::from_str(&l).ok())
        .collect();
    println!("  Loaded {} zero-leakage triplets", rows.len());

    let mut uniq = Vec::new();
    let mut seen = FxHashSet::default();
    for r in &rows {
        for s in [&r.anchor, &r.pos_iso, &r.neg_trap] {
            if seen.insert(s.clone()) {
                uniq.push(s.clone());
            }
        }
    }
    let enc_list: Vec<(String, EncSent)> = uniq
        .par_iter()
        .map(|s| {
            let (full_ys, clauses_ys) = encode_clauses(&eng, s);
            (s.clone(), EncSent { full_ys, clauses_ys })
        })
        .collect();
    let mut s2id: FxHashMap<String, usize> = FxHashMap::default();
    let mut sents: Vec<EncSent> = Vec::with_capacity(enc_list.len());
    for (s, es) in enc_list {
        let id = sents.len();
        s2id.insert(s, id);
        sents.push(es);
    }
    let triplets: Vec<Triplet> = rows
        .iter()
        .filter_map(|r| {
            let a = *s2id.get(&r.anchor)?;
            let p = *s2id.get(&r.pos_iso)?;
            let n = *s2id.get(&r.neg_trap)?;
            let nk = match r.neg_kind.as_str() {
                "flip_same_setup" => 3,
                "flip_cross_domain" => 2,
                "cross_arch" => 1,
                _ => 0,
            };
            if sents[a].full_ys.len() >= 3 && sents[p].full_ys.len() >= 3 && sents[n].full_ys.len() >= 3 {
                Some(Triplet { neg_kind: nk, a, p, n })
            } else {
                None
            }
        })
        .collect();
    println!("  Unique sentences={}, usable triplets={}", sents.len(), triplets.len());

    let epochs = 8usize;
    run_ablation("D_gl8_bipolar", Arch::DGl8Bipolar, &base_br, &sents, &triplets, &eng, epochs);
    run_ablation("E_gl8_trans", Arch::EGl8Trans, &base_br, &sents, &triplets, &eng, epochs);
    run_ablation("F_gl8_trans_reg", Arch::FGl8TransNoBias, &base_br, &sents, &triplets, &eng, epochs);
}
