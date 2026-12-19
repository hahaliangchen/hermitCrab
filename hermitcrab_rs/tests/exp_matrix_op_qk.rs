//! Isolated Research Prototype: 8x8 Relation Matrices Operated Like 64D Vectors
//! + Soft Magnitude Suppression ("合力要方向，力度要抑制") + Top-Level QK
//! + Pure Reasoning (ZERO text generation!) + Progressive Clue Narrowing on Real Shiji Data!
//!
//! Experiments:
//!   - Exp-M0: Exact analytical gradient check via central finite differences (< 1e-6).
//!   - Exp-M1: Train ONLY 2-hop kinship rules -> ZERO-SHOT blind test on 10 unseen 3-hop & 4-hop
//!             implicit chains! Side-by-side ablation:
//!             (1) Simple Vector Addition (`v1 + v2`)
//!             (2) 8x8 Matrix Multiplication WITHOUT magnitude suppression
//!             (3) 8x8 Matrix Multiplication + Soft Magnitude Suppression + Top-Level QK
//!   - Exp-M2: Equation Solving for Unknown Intermediate Relations (`M_1 * ? = M_res`,
//!             `? * M_2 = M_res`, and 3-hop missing middle link `父 -> ? -> 妻 = 伯母`).
//!   - Exp-M3: Real Shiji 173-Unit Historical Relation Graph (`shiji_units_merged_173.jsonl`,
//!             346 real facts) — Pure Reasoning Progressive Clue Narrowing (1 -> 2 -> 3 clues,
//!             plus contradiction -> empty set abstention!).

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const S: usize = 8; // 8x8 matrix = 64 floats = 1 64D vector!
const D: usize = S * S; // 64
const SUPPRESS_EPS: f64 = 0.25; // Soft magnitude suppression: g(M) = M / sqrt(eps^2 + ||M||_F^2)
const TARGET_NORM: f64 = 2.2; // Gentle base operator norm target (~singular values near 0.8-1.0)

type Mat8 = [[f64; S]; S];
type Vec64 = [f64; D];

// ============================================================================
// Deterministic PRNG & 8x8 / 64D Math Utilities
// ============================================================================
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
    fn mat8(&mut self, target_frob: f64) -> Mat8 {
        let mut m = [[0.0; S]; S];
        let mut n2 = 0.0;
        for row in &mut m {
            for cell in row {
                *cell = self.next_signed();
                n2 += *cell * *cell;
            }
        }
        let scale = target_frob / n2.sqrt().max(1e-12);
        for row in &mut m {
            for cell in row {
                *cell *= scale;
            }
        }
        m
    }
    fn vec64(&mut self, target_norm: f64) -> Vec64 {
        let mut v = [0.0; D];
        let mut n2 = 0.0;
        for x in &mut v {
            *x = self.next_signed();
            n2 += *x * *x;
        }
        let scale = target_norm / n2.sqrt().max(1e-12);
        for x in &mut v {
            *x *= scale;
        }
        v
    }
}

fn mat8_eye() -> Mat8 {
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        m[i][i] = 1.0;
    }
    m
}

fn mat8_mul(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S]; S];
    for i in 0..S {
        for k in 0..S {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..S {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn mat8_mul_bt(a: &Mat8, b: &Mat8) -> Mat8 {
    // A * B^T
    let mut c = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            let mut s = 0.0;
            for k in 0..S {
                s += a[i][k] * b[j][k];
            }
            c[i][j] = s;
        }
    }
    c
}

fn mat8_at_mul(a: &Mat8, b: &Mat8) -> Mat8 {
    // A^T * B
    let mut c = [[0.0; S]; S];
    for i in 0..S {
        for k in 0..S {
            let aki = a[k][i];
            if aki == 0.0 {
                continue;
            }
            for j in 0..S {
                c[i][j] += aki * b[k][j];
            }
        }
    }
    c
}

fn mat8_frob2(a: &Mat8) -> f64 {
    let mut s = 0.0;
    for i in 0..S {
        for j in 0..S {
            s += a[i][j] * a[i][j];
        }
    }
    s
}

fn mat8_frob(a: &Mat8) -> f64 {
    mat8_frob2(a).sqrt()
}

fn mat8_inner(a: &Mat8, b: &Mat8) -> f64 {
    let mut s = 0.0;
    for i in 0..S {
        for j in 0..S {
            s += a[i][j] * b[i][j];
        }
    }
    s
}

/// Soft magnitude suppression ("合力要方向，力度要抑制"):
///   g(M) = M / sqrt(eps^2 + ||M||_F^2)
/// - Exact zero stays exact zero (`g(0) = 0`) — never amplifies noise!
/// - Active multi-hop products are softly capped strictly below norm 1.0!
fn suppress_mat8(m: &Mat8, enabled: bool) -> (Mat8, f64) {
    if !enabled {
        return (*m, 1.0);
    }
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + mat8_frob2(m)).sqrt();
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] / denom;
        }
    }
    (out, denom)
}

/// Exact analytical backward of `g(M) = M / denom`:
///   dM = G / denom - (<G, M> / denom^3) * M
fn suppress_mat8_backward(m: &Mat8, denom: f64, g_out: &Mat8, enabled: bool) -> Mat8 {
    if !enabled {
        return *g_out;
    }
    let dot_gm = mat8_inner(g_out, m);
    let inv_d = 1.0 / denom;
    let coeff = dot_gm * inv_d * inv_d * inv_d;
    let mut dm = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            dm[i][j] = g_out[i][j] * inv_d - coeff * m[i][j];
        }
    }
    dm
}

fn mat8_to_vec64(m: &Mat8) -> Vec64 {
    let mut v = [0.0; D];
    for i in 0..S {
        for j in 0..S {
            v[i * S + j] = m[i][j];
        }
    }
    v
}

fn vec64_to_mat8(v: &Vec64) -> Mat8 {
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            m[i][j] = v[i * S + j];
        }
    }
    m
}

fn dot64(a: &Vec64, b: &Vec64) -> f64 {
    let mut s = 0.0;
    for i in 0..D {
        s += a[i] * b[i];
    }
    s
}

// ============================================================================
// Engine 1: MatrixOpQK — 8x8 Relation Operators + Soft Magnitude Suppression + Top-Level QK
// ============================================================================
struct MatrixOpQK {
    rel_names: Vec<String>,
    name_to_id: FxHashMap<String, usize>,
    ops: Vec<Mat8>,
    /// Optional top-level QK projection matrices over the 64D (= 8x8) operator space.
    /// When `use_qk_proj == false`, Q = K = I (pure direct Frobenius matrix inner product).
    /// When `use_qk_proj == true`, Q = W_Q * vec(g(M_合)), K_x = W_K * vec(g(M_x)) with
    /// gentle symmetric tie `||W_Q - I||^2 + ||W_K - I||^2` so operator algebra stays closed for 3/4-hop!
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    use_suppression: bool,
    use_qk_proj: bool,
    rng: Rng64,
}

impl MatrixOpQK {
    fn new(seed: u64, use_suppression: bool, use_qk_proj: bool) -> Self {
        let rng = Rng64::new(seed);
        let mut eye64 = [[0.0; D]; D];
        for i in 0..D {
            eye64[i][i] = 1.0;
        }
        Self {
            rel_names: Vec::new(),
            name_to_id: FxHashMap::default(),
            ops: Vec::new(),
            w_q: eye64,
            w_k: eye64,
            use_suppression,
            use_qk_proj,
            rng,
        }
    }

    fn intern(&mut self, name: &str) -> usize {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.rel_names.len();
        self.rel_names.push(name.to_string());
        self.name_to_id.insert(name.to_string(), id);
        let init_norm = if self.use_suppression {
            TARGET_NORM
        } else {
            1.6
        };
        let m = self.rng.mat8(init_norm);
        self.ops.push(m);
        id
    }

    fn id(&self, name: &str) -> usize {
        *self
            .name_to_id
            .get(name)
            .unwrap_or_else(|| panic!("unknown rel: {}", name))
    }

    /// Compose an ordered chain `[r_0, r_1, ..., r_{k-1}]` into ONE 8x8 resultant matrix:
    ///   M_raw = M[r_{k-1}] * ... * M[r_1] * M[r_0]
    /// Returns `(prefixes, M_sup, denom)`.
    fn compose_chain(&self, chain: &[usize]) -> (Vec<Mat8>, Mat8, f64) {
        let mut prefixes = Vec::with_capacity(chain.len() + 1);
        let mut cur = mat8_eye();
        prefixes.push(cur);
        for &r in chain {
            cur = mat8_mul(&self.ops[r], &cur);
            prefixes.push(cur);
        }
        let m_raw = prefixes[chain.len()];
        let (m_sup, denom) = suppress_mat8(&m_raw, self.use_suppression);
        (prefixes, m_sup, denom)
    }

    fn project_q(&self, m_sup: &Mat8) -> Vec64 {
        let v = mat8_to_vec64(m_sup);
        if !self.use_qk_proj {
            return v;
        }
        let mut out = [0.0; D];
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += self.w_q[i][j] * v[j];
            }
            out[i] = s;
        }
        out
    }

    fn project_k(&self, m_sup: &Mat8) -> Vec64 {
        let v = mat8_to_vec64(m_sup);
        if !self.use_qk_proj {
            return v;
        }
        let mut out = [0.0; D];
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += self.w_k[i][j] * v[j];
            }
            out[i] = s;
        }
        out
    }

    fn score_chain_vs_rel(&self, chain: &[usize], cand: usize) -> (f64, f64) {
        let (prefixes, q_sup, _) = self.compose_chain(chain);
        let raw_norm = mat8_frob(&prefixes[chain.len()]);
        let (k_sup, _) = suppress_mat8(&self.ops[cand], self.use_suppression);
        let q = self.project_q(&q_sup);
        let k = self.project_k(&k_sup);
        (dot64(&q, &k), raw_norm)
    }

    fn rank_chain(&self, chain: &[usize]) -> (Vec<(usize, f64)>, f64) {
        let (prefixes, q_sup, _) = self.compose_chain(chain);
        let raw_norm = mat8_frob(&prefixes[chain.len()]);
        let q = self.project_q(&q_sup);
        let mut scored: Vec<(usize, f64)> = (0..self.ops.len())
            .map(|r| {
                let (k_sup, _) = suppress_mat8(&self.ops[r], self.use_suppression);
                let k = self.project_k(&k_sup);
                (r, dot64(&q, &k))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        (scored, raw_norm)
    }

    /// Exact loss & analytical gradient for a batch of `(chain, target_rel)` composition rules.
    /// Zero Softmax, zero averaging dilution:
    ///   - Positive: 0.5 * (Q(M_合) · K(M_target) - 1)^2
    ///   - Negatives (other relations): 0.5 * max(0, Q(M_合) · K(M_neg) - margin)^2
    ///   - Magnitude stability (when `use_suppression`): gentle norm anchor keeping ||M_r||_F ~ TARGET_NORM
    ///     AND algebraic closure keeping ||M_raw||_F ~ TARGET_NORM so 3/4-hop never decays/explodes!
    fn loss_and_grad(
        &self,
        rules: &[(Vec<usize>, usize)],
        d_ops: &mut [Mat8],
        d_wq: &mut [[f64; D]; D],
        d_wk: &mut [[f64; D]; D],
    ) -> f64 {
        let mut total_loss = 0.0;
        let n_rels = self.ops.len();

        // Precompute suppressed keys & projected keys for all candidate relations
        let mut k_sups = Vec::with_capacity(n_rels);
        let mut k_denoms = Vec::with_capacity(n_rels);
        let mut k_vecs = Vec::with_capacity(n_rels);
        for r in 0..n_rels {
            let (ks, kd) = suppress_mat8(&self.ops[r], self.use_suppression);
            k_vecs.push(self.project_k(&ks));
            k_sups.push(ks);
            k_denoms.push(kd);
        }

        let mut d_k_vecs = vec![[0.0; D]; n_rels];

        for (chain, target) in rules {
            let (prefixes, q_sup, q_denom) = self.compose_chain(chain);
            let m_raw = prefixes[chain.len()];
            let q_vec = self.project_q(&q_sup);

            let mut d_q_vec = [0.0; D];

            // Positive target
            let sc_pos = dot64(&q_vec, &k_vecs[*target]);
            let err_pos = sc_pos - 1.0;
            total_loss += 0.5 * err_pos * err_pos;
            for i in 0..D {
                d_q_vec[i] += err_pos * k_vecs[*target][i];
                d_k_vecs[*target][i] += err_pos * q_vec[i];
            }

            // Negative targets (sparse hinge squared at margin 0.05)
            let neg_margin = 0.05;
            for cand in 0..n_rels {
                if cand == *target {
                    continue;
                }
                let sc = dot64(&q_vec, &k_vecs[cand]);
                if sc > neg_margin {
                    let e = sc - neg_margin;
                    total_loss += 0.5 * e * e;
                    for i in 0..D {
                        d_q_vec[i] += e * k_vecs[cand][i];
                        d_k_vecs[cand][i] += e * q_vec[i];
                    }
                }
            }

            // Backprop Q projection -> d_q_sup
            let d_q_sup_vec = if self.use_qk_proj {
                let q_in = mat8_to_vec64(&q_sup);
                let mut dv = [0.0; D];
                for i in 0..D {
                    let g = d_q_vec[i];
                    if g == 0.0 {
                        continue;
                    }
                    for j in 0..D {
                        d_wq[i][j] += g * q_in[j];
                        dv[j] += self.w_q[i][j] * g;
                    }
                }
                dv
            } else {
                d_q_vec
            };
            let d_q_sup = vec64_to_mat8(&d_q_sup_vec);

            // Backprop soft suppression -> d_m_raw
            let mut d_m_raw =
                suppress_mat8_backward(&m_raw, q_denom, &d_q_sup, self.use_suppression);

            // Direct algebraic closure term (ONLY when suppression enabled):
            // enforces `M_raw == M_target` directly in 8x8 operator space (so M_3*(M_2*M_1) and
            // M_4*M_3*M_2*M_1 hold exact algebraic closure without compounding drift across 4 hops!).
            if self.use_suppression {
                let lambda_eq = 0.12;
                let tgt = &self.ops[*target];
                for i in 0..S {
                    for j in 0..S {
                        let diff = m_raw[i][j] - tgt[i][j];
                        total_loss += 0.5 * lambda_eq * diff * diff;
                        d_m_raw[i][j] += lambda_eq * diff;
                        d_ops[*target][i][j] -= lambda_eq * diff;
                    }
                }
            }

            // Exact backprop through 8x8 matrix multiplication chain P_{t+1} = M[r_t] * P_t
            let mut g_cur = d_m_raw;
            for t in (0..chain.len()).rev() {
                let r = chain[t];
                let dm = mat8_mul_bt(&g_cur, &prefixes[t]);
                for i in 0..S {
                    for j in 0..S {
                        d_ops[r][i][j] += dm[i][j];
                    }
                }
                g_cur = mat8_at_mul(&self.ops[r], &g_cur);
            }
        }

        // Backprop K projection & suppression for every relation
        for r in 0..n_rels {
            let d_k_sup_vec = if self.use_qk_proj {
                let k_in = mat8_to_vec64(&k_sups[r]);
                let mut dv = [0.0; D];
                for i in 0..D {
                    let g = d_k_vecs[r][i];
                    if g == 0.0 {
                        continue;
                    }
                    for j in 0..D {
                        d_wk[i][j] += g * k_in[j];
                        dv[j] += self.w_k[i][j] * g;
                    }
                }
                dv
            } else {
                d_k_vecs[r]
            };
            let d_k_sup = vec64_to_mat8(&d_k_sup_vec);
            let dm_k = suppress_mat8_backward(&self.ops[r], k_denoms[r], &d_k_sup, self.use_suppression);
            for i in 0..S {
                for j in 0..S {
                    d_ops[r][i][j] += dm_k[i][j];
                }
            }

            // Base operator magnitude stabilization (keeps ||M_r||_F near TARGET_NORM, without forcing
            // rank-8 invertibility so real many-to-one semigroups like `兄∘父 = 父` fit cleanly!)
            if self.use_suppression {
                let lambda_base = 0.04;
                let rn = mat8_frob(&self.ops[r]);
                if rn > 1e-12 {
                    let diff = rn - TARGET_NORM;
                    total_loss += 0.5 * lambda_base * diff * diff;
                    let c = lambda_base * diff / rn;
                    for i in 0..S {
                        for j in 0..S {
                            d_ops[r][i][j] += c * self.ops[r][i][j];
                        }
                    }
                }
            }
        }

        // Keep top-level QK close to shared geometry (`0.5 * lambda_qk * (||W_Q - I||^2 + ||W_K - I||^2)`)
        // so QK sharpens operator alignment without breaking multi-hop algebraic closure!
        if self.use_qk_proj {
            let lambda_qk = 0.08;
            for i in 0..D {
                for j in 0..D {
                    let eye = if i == j { 1.0 } else { 0.0 };
                    let dq = self.w_q[i][j] - eye;
                    let dk = self.w_k[i][j] - eye;
                    total_loss += 0.5 * lambda_qk * (dq * dq + dk * dk);
                    d_wq[i][j] += lambda_qk * dq;
                    d_wk[i][j] += lambda_qk * dk;
                }
            }
        }

        total_loss
    }

    fn train(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) -> f64 {
        let n_rels = self.ops.len();
        let mut last_loss = f64::MAX;
        for _ in 0..steps {
            let mut d_ops = vec![[[0.0; S]; S]; n_rels];
            let mut d_wq = [[0.0; D]; D];
            let mut d_wk = [[0.0; D]; D];
            let loss = self.loss_and_grad(rules, &mut d_ops, &mut d_wq, &mut d_wk);
            last_loss = loss;

            let mut gn2 = 0.0;
            for dm in &d_ops {
                gn2 += mat8_frob2(dm);
            }
            if self.use_qk_proj {
                for i in 0..D {
                    for j in 0..D {
                        gn2 += d_wq[i][j] * d_wq[i][j] + d_wk[i][j] * d_wk[i][j];
                    }
                }
            }
            let gn = gn2.sqrt();
            let scale = if gn > 6.0 { 6.0 / gn } else { 1.0 };
            let step = lr * scale;

            for r in 0..n_rels {
                for i in 0..S {
                    for j in 0..S {
                        self.ops[r][i][j] -= step * d_ops[r][i][j];
                    }
                }
            }
            if self.use_qk_proj {
                for i in 0..D {
                    for j in 0..D {
                        self.w_q[i][j] -= step * 0.25 * d_wq[i][j];
                        self.w_k[i][j] -= step * 0.25 * d_wk[i][j];
                    }
                }
            }
        }
        last_loss
    }
}

// ============================================================================
// Baseline for Ablation: Naive Additive Vector Composition (`v_1 + v_2`) + QK
// ============================================================================
struct NaiveAddVectorQK {
    vecs: Vec<Vec64>,
    w_q: [[f64; D]; D],
}

impl NaiveAddVectorQK {
    fn new(n_rels: usize, seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let vecs = (0..n_rels).map(|_| rng.vec64(1.0)).collect();
        let mut w_q = [[0.0; D]; D];
        for i in 0..D {
            w_q[i][i] = 1.0;
        }
        Self { vecs, w_q }
    }

    fn compose(&self, chain: &[usize]) -> Vec64 {
        let mut sum = [0.0; D];
        for &r in chain {
            for i in 0..D {
                sum[i] += self.vecs[r][i];
            }
        }
        let denom = (SUPPRESS_EPS * SUPPRESS_EPS + dot64(&sum, &sum)).sqrt();
        for x in &mut sum {
            *x /= denom;
        }
        let mut q = [0.0; D];
        for i in 0..D {
            for j in 0..D {
                q[i] += self.w_q[i][j] * sum[j];
            }
        }
        q
    }

    fn train(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) {
        let n = self.vecs.len();
        for _ in 0..steps {
            let mut d_vecs = vec![[0.0; D]; n];
            let mut d_wq = [[0.0; D]; D];
            for (chain, target) in rules {
                let mut sum = [0.0; D];
                for &r in chain {
                    for i in 0..D {
                        sum[i] += self.vecs[r][i];
                    }
                }
                let denom = (SUPPRESS_EPS * SUPPRESS_EPS + dot64(&sum, &sum)).sqrt();
                let mut sup = [0.0; D];
                for i in 0..D {
                    sup[i] = sum[i] / denom;
                }
                let mut q = [0.0; D];
                for i in 0..D {
                    for j in 0..D {
                        q[i] += self.w_q[i][j] * sup[j];
                    }
                }
                let mut dq = [0.0; D];
                for cand in 0..n {
                    let sc = dot64(&q, &self.vecs[cand]);
                    if cand == *target {
                        let e = sc - 1.0;
                        for i in 0..D {
                            dq[i] += e * self.vecs[cand][i];
                            d_vecs[cand][i] += e * q[i];
                        }
                    } else if sc > 0.05 {
                        let e = sc - 0.05;
                        for i in 0..D {
                            dq[i] += e * self.vecs[cand][i];
                            d_vecs[cand][i] += e * q[i];
                        }
                    }
                }
                let mut dsup = [0.0; D];
                for i in 0..D {
                    for j in 0..D {
                        d_wq[i][j] += dq[i] * sup[j];
                        dsup[j] += self.w_q[i][j] * dq[i];
                    }
                }
                let dot_gs = dot64(&dsup, &sum);
                let inv_d = 1.0 / denom;
                let coeff = dot_gs * inv_d * inv_d * inv_d;
                for &r in chain {
                    for i in 0..D {
                        d_vecs[r][i] += dsup[i] * inv_d - coeff * sum[i];
                    }
                }
            }
            for r in 0..n {
                for i in 0..D {
                    self.vecs[r][i] -= lr * d_vecs[r][i];
                }
                let vn = dot64(&self.vecs[r], &self.vecs[r]).sqrt();
                if vn > 1.0 {
                    for i in 0..D {
                        self.vecs[r][i] /= vn;
                    }
                }
            }
            for i in 0..D {
                for j in 0..D {
                    self.w_q[i][j] -= lr * 0.25 * d_wq[i][j];
                }
            }
        }
    }

    fn predict(&self, chain: &[usize]) -> usize {
        let q = self.compose(chain);
        let mut best = (0, -1e9);
        for r in 0..self.vecs.len() {
            let sc = dot64(&q, &self.vecs[r]);
            if sc > best.1 {
                best = (r, sc);
            }
        }
        best.0
    }
}

// ============================================================================
// Exp-M0: Analytical Gradient Verification via Central Finite Differences (< 1e-6)
// ============================================================================
#[test]
fn exp_m0_matrix_op_qk_gradient_check() {
    let mut m = MatrixOpQK::new(20261219, true, true);
    let r0 = m.intern("父");
    let r1 = m.intern("兄");
    let r2 = m.intern("伯父");
    let r3 = m.intern("妻");
    let r4 = m.intern("伯母");
    // Perturb W_Q and W_K slightly off identity so projection gradients are non-trivial
    for i in 0..D {
        for j in 0..D {
            if (i + j) % 7 == 0 {
                m.w_q[i][j] += 0.03;
                m.w_k[i][j] -= 0.02;
            }
        }
    }
    // Include 2-hop, repeated-operator (`父 -> 父`), and 3-hop chains in gradient check!
    let rules = vec![
        (vec![r0, r1], r2),
        (vec![r0, r0], r2),
        (vec![r0, r1, r3], r4),
    ];

    let mut d_ops = vec![[[0.0; S]; S]; m.ops.len()];
    let mut d_wq = [[0.0; D]; D];
    let mut d_wk = [[0.0; D]; D];
    let base_loss = m.loss_and_grad(&rules, &mut d_ops, &mut d_wq, &mut d_wk);
    assert!(base_loss > 0.1, "base loss should be non-trivial");

    let eval_loss = |model: &MatrixOpQK| -> f64 {
        let mut a = vec![[[0.0; S]; S]; model.ops.len()];
        let mut b = [[0.0; D]; D];
        let mut c = [[0.0; D]; D];
        model.loss_and_grad(&rules, &mut a, &mut b, &mut c)
    };

    let eps = 1e-6;
    let mut max_err = 0.0f64;

    for &r in &[r0, r1, r2, r3] {
        for &(i, j) in &[(0, 0), (2, 5), (7, 3)] {
            let orig = m.ops[r][i][j];
            m.ops[r][i][j] = orig + eps;
            let lp = eval_loss(&m);
            m.ops[r][i][j] = orig - eps;
            let lm = eval_loss(&m);
            m.ops[r][i][j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - d_ops[r][i][j]).abs());
        }
    }
    for &(i, j) in &[(0, 0), (11, 29), (47, 63)] {
        let orig_q = m.w_q[i][j];
        m.w_q[i][j] = orig_q + eps;
        let lp = eval_loss(&m);
        m.w_q[i][j] = orig_q - eps;
        let lm = eval_loss(&m);
        m.w_q[i][j] = orig_q;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_wq[i][j]).abs());

        let orig_k = m.w_k[i][j];
        m.w_k[i][j] = orig_k + eps;
        let lp = eval_loss(&m);
        m.w_k[i][j] = orig_k - eps;
        let lm = eval_loss(&m);
        m.w_k[i][j] = orig_k;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_wk[i][j]).abs());
    }

    println!(
        "[Exp-M0] 8x8矩阵连乘 + 力度软抑制 + 顶层QK 有限差分梯度最大误差 = {:.3e}",
        max_err
    );
    assert!(max_err < 1e-6, "analytical gradient error too large: {}", max_err);
}

// ============================================================================
// Exp-M1 & Exp-M2: Zero-Shot 3-Hop & 4-Hop Implicit Relation Synthesis + Equation Solving!
// ============================================================================
fn build_kinship_benchmark(m: &mut MatrixOpQK) -> (Vec<(Vec<usize>, usize)>, Vec<(&'static str, Vec<usize>, usize)>) {
    let names = [
        "父", "母", "兄", "弟", "妻", "夫", "祖父", "外祖父", "伯父", "叔父", "舅父", "伯母", "叔母", "舅母",
    ];
    for n in &names {
        m.intern(n);
    }
    let id = |s: &str| m.id(s);

    // Training set: ONLY 18 two-hop rules! ZERO 3-hop or 4-hop examples!
    // Notation: [r1, r2] -> target means "X的r1的r2 = target" (`M[r2] * M[r1] = M[target]`).
    let train_2hop: Vec<(Vec<usize>, usize)> = vec![
        (vec![id("父"), id("父")], id("祖父")),
        (vec![id("父"), id("兄")], id("伯父")),
        (vec![id("兄"), id("父")], id("父")),   // 非交换对照! 哥哥的爸爸=爸爸 ≠ 爸爸的哥哥=伯父
        (vec![id("父"), id("弟")], id("叔父")),
        (vec![id("弟"), id("父")], id("父")),   // 非交换对照!
        (vec![id("父"), id("妻")], id("母")),
        (vec![id("母"), id("夫")], id("父")),
        (vec![id("母"), id("父")], id("外祖父")),
        (vec![id("母"), id("兄")], id("舅父")),
        (vec![id("伯父"), id("父")], id("祖父")),
        (vec![id("叔父"), id("父")], id("祖父")),
        (vec![id("舅父"), id("父")], id("外祖父")),
        (vec![id("伯父"), id("妻")], id("伯母")),
        (vec![id("叔父"), id("妻")], id("叔母")),
        (vec![id("舅父"), id("妻")], id("舅母")),
        (vec![id("兄"), id("兄")], id("兄")),
        (vec![id("弟"), id("弟")], id("弟")),
        (vec![id("伯父"), id("兄")], id("伯父")),
    ];

    // ZERO-SHOT Blind Test: 10 completely UNSEEN 3-hop & 4-hop implicit chains!
    let blind_multihop: Vec<(&'static str, Vec<usize>, usize)> = vec![
        ("3跳: 兄->父->兄 (哥哥的爸爸的哥哥)", vec![id("兄"), id("父"), id("兄")], id("伯父")),
        ("3跳: 弟->父->弟 (弟弟的爸爸的弟弟)", vec![id("弟"), id("父"), id("弟")], id("叔父")),
        ("3跳: 父->兄->妻 (爸爸的哥哥的妻子)", vec![id("父"), id("兄"), id("妻")], id("伯母")),
        ("3跳: 父->弟->妻 (爸爸的弟弟的妻子)", vec![id("父"), id("弟"), id("妻")], id("叔母")),
        ("3跳: 父->妻->兄 (爸爸的妻子的哥哥)", vec![id("父"), id("妻"), id("兄")], id("舅父")),
        ("3跳: 父->妻->父 (爸爸的妻子的爸爸)", vec![id("父"), id("妻"), id("父")], id("外祖父")),
        ("4跳: 兄->父->妻->兄 (哥->父->妻->哥)", vec![id("兄"), id("父"), id("妻"), id("兄")], id("舅父")),
        ("4跳: 弟->父->弟->妻 (弟->父->弟->妻)", vec![id("弟"), id("父"), id("弟"), id("妻")], id("叔母")),
        ("4跳: 父->妻->兄->妻 (父->妻->哥->妻)", vec![id("父"), id("妻"), id("兄"), id("妻")], id("舅母")),
        ("4跳: 兄->父->兄->父 (哥->父->哥->父)", vec![id("兄"), id("父"), id("兄"), id("父")], id("祖父")),
    ];

    (train_2hop, blind_multihop)
}

#[test]
fn exp_m1_m2_implicit_multihop_and_equation_solving() {
    println!("\n####################################################################");
    println!("#  [实验 M1] 只训18条2跳规则 -> 零样本直推10条未见3跳/4跳隐形关系  #");
    println!("####################################################################");

    // (1) Baseline: Simple Vector Addition (`v1 + v2`)
    let mut ref_m = MatrixOpQK::new(20261219, true, true);
    let (train_rules, blind_chains) = build_kinship_benchmark(&mut ref_m);

    let mut add_base = NaiveAddVectorQK::new(ref_m.ops.len(), 20261219);
    add_base.train(&train_rules, 1500, 0.08);
    let add_train_ok = train_rules
        .iter()
        .filter(|(c, t)| add_base.predict(c) == *t)
        .count();
    let add_blind_ok = blind_chains
        .iter()
        .filter(|(_, c, t)| add_base.predict(c) == *t)
        .count();

    // (2) Ablation: 8x8 Matrix Multiplication WITHOUT magnitude suppression (no soft cap, no norm anchor)
    let mut m_nosup = MatrixOpQK::new(20261219, false, false);
    let (train_ns, blind_ns) = build_kinship_benchmark(&mut m_nosup);
    let loss_ns = m_nosup.train(&train_ns, 2200, 0.04);
    let ns_train_ok = train_ns
        .iter()
        .filter(|(c, t)| m_nosup.rank_chain(c).0[0].0 == *t)
        .count();
    let mut ns_blind_ok = 0usize;
    let mut ns_norms = Vec::new();
    for (_, c, t) in &blind_ns {
        let (ranked, rn) = m_nosup.rank_chain(c);
        ns_norms.push(rn);
        if ranked[0].0 == *t {
            ns_blind_ok += 1;
        }
    }

    // (3) Full Method: 8x8 Matrix Multiplication + Soft Magnitude Suppression + Top-Level QK
    let mut m_full = MatrixOpQK::new(20261219, true, true);
    let (train_f, blind_f) = build_kinship_benchmark(&mut m_full);
    let t0 = Instant::now();
    let loss_f = m_full.train(&train_f, 2200, 0.06);
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let f_train_ok = train_f
        .iter()
        .filter(|(c, t)| m_full.rank_chain(c).0[0].0 == *t)
        .count();
    let mut f_blind_ok = 0usize;
    let mut f_norms = Vec::new();
    println!("\n--- [M1 逐条零样本 3跳/4跳隐形关系明细 (8x8合力 + 力度抑制 + 顶层QK)] ---");
    for (desc, c, t) in &blind_f {
        let (ranked, rn) = m_full.rank_chain(c);
        f_norms.push(rn);
        let (top_id, top_sc) = ranked[0];
        let (sec_id, sec_sc) = ranked[1];
        let hit = top_id == *t;
        if hit {
            f_blind_ok += 1;
        }
        println!(
            "  {} | {} | Top1={}({:.3}) Top2={}({:.3}) | 期望={} | ||M_raw||={:.2}",
            if hit { "PASS" } else { "MISS" },
            desc,
            m_full.rel_names[top_id],
            top_sc,
            m_full.rel_names[sec_id],
            sec_sc,
            m_full.rel_names[*t],
            rn
        );
    }

    let ns_min = ns_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let ns_max = ns_norms.iter().copied().fold(0.0f64, f64::max);
    let f_min = f_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let f_max = f_norms.iter().copied().fold(0.0f64, f64::max);

    println!("\n--- [M1 三方法同台对照总表] ---");
    println!(
        "  (1) 简单向量相加 (v1+v2)+QK:        2跳训练={:>2}/18 | 零样本3/4跳={:>2}/10 (顺序颠倒必挂!)",
        add_train_ok, add_blind_ok
    );
    println!(
        "  (2) 8x8连乘(无力度抑制):            2跳训练={:>2}/18 | 零样本3/4跳={:>2}/10 | 3/4跳模长区间=[{:.2}, {:.2}] | loss={:.4}",
        ns_train_ok, ns_blind_ok, ns_min, ns_max, loss_ns
    );
    println!(
        "  (3) 8x8连乘+力度软抑制+顶层QK:      2跳训练={:>2}/18 | 零样本3/4跳={:>2}/10 | 3/4跳模长区间=[{:.2}, {:.2}] | loss={:.4} ({:.1}ms)",
        f_train_ok, f_blind_ok, f_min, f_max, loss_f, train_ms
    );

    // Check explicit non-commutativity on `父->兄` vs `兄->父`
    let r_fx = m_full.rank_chain(&[m_full.id("父"), m_full.id("兄")]).0[0].0;
    let r_xf = m_full.rank_chain(&[m_full.id("兄"), m_full.id("父")]).0[0].0;
    println!(
        "  [非交换验真] 父->兄 = {} | 兄->父 = {} (严格区分先后顺序!)",
        m_full.rel_names[r_fx], m_full.rel_names[r_xf]
    );
    assert_eq!(m_full.rel_names[r_fx], "伯父");
    assert_eq!(m_full.rel_names[r_xf], "父");

    // ========================================================================
    // Exp-M2: Equation Solving for Unknown Intermediate Relation X!
    // ========================================================================
    println!("\n####################################################################");
    println!("#  [实验 M2] 多元方程解未知关系 X (已知部分链 + 目标结果 -> 反解?) #");
    println!("####################################################################");

    // Solve `prefix + [X] + suffix = target` by plugging each unknown candidate X into the
    // 8x8 resultant matrix equation and scoring via Top-Level QK!
    let eq_cases: Vec<(&str, Vec<usize>, Vec<usize>, usize, usize)> = vec![
        ("方程1: 父 -> ? = 伯父", vec![m_full.id("父")], vec![], m_full.id("伯父"), m_full.id("兄")),
        ("方程2: 父 -> ? = 叔父", vec![m_full.id("父")], vec![], m_full.id("叔父"), m_full.id("弟")),
        ("方程3: ? -> 妻 = 伯母", vec![], vec![m_full.id("妻")], m_full.id("伯母"), m_full.id("伯父")),
        ("方程4(3跳填中间!): 父 -> ? -> 妻 = 伯母", vec![m_full.id("父")], vec![m_full.id("妻")], m_full.id("伯母"), m_full.id("兄")),
        ("方程5(3跳填中间!): 父 -> ? -> 兄 = 舅父", vec![m_full.id("父")], vec![m_full.id("兄")], m_full.id("舅父"), m_full.id("妻")),
        ("方程6(4跳填中间!): 兄 -> 父 -> ? -> 妻 = 叔母", vec![m_full.id("兄"), m_full.id("父")], vec![m_full.id("妻")], m_full.id("叔母"), m_full.id("弟")),
    ];

    let mut eq_ok = 0usize;
    for (label, pref, suff, target, expected_x) in &eq_cases {
        let mut cands: Vec<(usize, f64)> = (0..m_full.ops.len())
            .map(|x| {
                let mut chain = pref.clone();
                chain.push(x);
                chain.extend(suff.iter().copied());
                let (sc, _) = m_full.score_chain_vs_rel(&chain, *target);
                (x, sc)
            })
            .collect();
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let hit = cands[0].0 == *expected_x;
        if hit {
            eq_ok += 1;
        }
        println!(
            "  {} | {} => Top1={}({:.3}) Top2={}({:.3}) [期望: {}]",
            if hit { "PASS" } else { "MISS" },
            label,
            m_full.rel_names[cands[0].0],
            cands[0].1,
            m_full.rel_names[cands[1].0],
            cands[1].1,
            m_full.rel_names[*expected_x]
        );
    }
    println!("[Exp-M2 总结] 方程反解未知关系通过 = {}/{}", eq_ok, eq_cases.len());

    assert_eq!(f_train_ok, train_f.len(), "All 18 two-hop training rules must converge");
    assert!(
        f_blind_ok >= 8,
        "8x8 MatrixOp+Suppress+QK should generalize zero-shot to >= 8/10 unseen 3/4-hop chains (got {})",
        f_blind_ok
    );
    assert!(eq_ok >= 5, "Equation solving should pass >= 5/6 (got {})", eq_ok);
}

// ============================================================================
// Exp-M3: Real Shiji 173-Unit Historical Relation Graph (`shiji_units_merged_173.jsonl`)
//   Pure Reasoning (ZERO text generation!) — Progressive Clue Narrowing!
//   Every clue `(relation_type, value)` is an 8x8 (=64D) spotlight operator + QK scorer
//   over real historical entities. Adding clues progressively narrows candidates via
//   ReLU Spotlight Intersection (1 clue -> 2 clues -> 3 clues -> Contradiction = Empty!).
// ============================================================================
#[test]
fn exp_m3_real_shiji_progressive_clue_narrowing() {
    println!("\n####################################################################");
    println!("#  [实验 M3] 真实史记173单元关系网: 纯推理逐线索缩范围 (零生成!)   #");
    println!("####################################################################");

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("data")
        .join("shiji")
        .join("units")
        .join("shiji_units_merged_173.jsonl");
    let file = File::open(&path).unwrap_or_else(|e| panic!("cannot open {:?}: {}", path, e));
    let reader = BufReader::new(file);

    // Parse real historical facts into pure `(clue_key -> entity_set)` reasoning constraints!
    // ZERO text generation, ZERO `[MASK]` templates!
    let mut clue_to_entities: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
    let mut all_entities_set: FxHashSet<String> = FxHashSet::default();
    let mut raw_fact_count = 0usize;

    for line in reader.lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).unwrap();
        if let Some(facts) = v.get("facts").and_then(|f| f.as_array()) {
            for f in facts {
                let rtype = f.get("relation_type").and_then(|x| x.as_str()).unwrap_or("");
                let roles = match f.get("roles").and_then(|x| x.as_object()) {
                    Some(o) => o,
                    None => continue,
                };
                if rtype == "TITLE_OF" {
                    continue; // Symmetric duplicate of HAS_TITLE
                }
                raw_fact_count += 1;
                let get_s = |k: &str| roles.get(k).and_then(|x| x.as_str()).unwrap_or("").trim();

                match rtype {
                    "HAS_TITLE" => {
                        let subj = get_s("subject");
                        let obj = get_s("object");
                        if !subj.is_empty() && !obj.is_empty() {
                            clue_to_entities
                                .entry(format!("官职:{}", obj))
                                .or_default()
                                .insert(subj.to_string());
                            all_entities_set.insert(subj.to_string());
                        }
                    }
                    "APPOINT" => {
                        let actor = get_s("actor");
                        let rec = get_s("recipient");
                        let title = get_s("title");
                        if !rec.is_empty() {
                            all_entities_set.insert(rec.to_string());
                            if !actor.is_empty() {
                                clue_to_entities
                                    .entry(format!("受封于:{}", actor))
                                    .or_default()
                                    .insert(rec.to_string());
                            }
                            if !title.is_empty() {
                                clue_to_entities
                                    .entry(format!("官职:{}", title))
                                    .or_default()
                                    .insert(rec.to_string());
                            }
                        }
                    }
                    "BORN_IN" => {
                        let subj = get_s("subject");
                        let obj = get_s("object");
                        if !subj.is_empty() && !obj.is_empty() {
                            clue_to_entities
                                .entry(format!("籍贯:{}", obj))
                                .or_default()
                                .insert(subj.to_string());
                            all_entities_set.insert(subj.to_string());
                        }
                    }
                    "ALIAS_OF" | "SIBLING_OF" | "PARENT_OF" | "CHILD_OF" | "GRANDPARENT_OF"
                    | "GRANDCHILD_OF" => {
                        let subj = get_s("subject");
                        let obj = get_s("object");
                        if !subj.is_empty() && !obj.is_empty() {
                            clue_to_entities
                                .entry(format!("{}:{}", rtype, obj))
                                .or_default()
                                .insert(subj.to_string());
                            all_entities_set.insert(subj.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut entities: Vec<String> = all_entities_set.into_iter().collect();
    entities.sort();
    let ent_to_id: FxHashMap<String, usize> = entities
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect();

    let mut clues: Vec<String> = clue_to_entities.keys().cloned().collect();
    clues.sort();
    let clue_to_id: FxHashMap<String, usize> = clues
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect();

    println!(
        "[史记加载] 原始有效事实={} | 去重历史人物数={} | 独立关系线索数={}",
        raw_fact_count,
        entities.len(),
        clues.len()
    );

    // Train pure 64D (=8x8) Clue-Spotlight -> Entity QK space!
    // Each clue `c` has a 64D query vector `q_c = g(M_c)` (soft magnitude suppressed);
    // each historical entity `e` has a 64D key vector `k_e` (unit-ball capped).
    // Loss: every entity satisfying clue `c` lights up equally at `1.0` (1x == 10,000x!),
    // every non-matching entity is suppressed strictly to `<= 0.0` (sparse ReLU² silence!).
    let mut rng = Rng64::new(20261225);
    let mut clue_vecs: Vec<Vec64> = (0..clues.len()).map(|_| rng.vec64(1.5)).collect();
    let mut ent_vecs: Vec<Vec64> = (0..entities.len()).map(|_| rng.vec64(0.9)).collect();

    let clue_pos_ids: Vec<Vec<usize>> = clues
        .iter()
        .map(|c| {
            let mut v: Vec<usize> = clue_to_entities[c]
                .iter()
                .map(|e| ent_to_id[e])
                .collect();
            v.sort_unstable();
            v
        })
        .collect();

    let t0 = Instant::now();
    let clue_spot_cap = 2.5;
    let mut last_loss = 0.0;
    for _step in 0..600 {
        let mut d_clues = vec![[0.0; D]; clues.len()];
        let mut d_ents = vec![[0.0; D]; entities.len()];
        let mut loss = 0.0;

        for (cid, pos_list) in clue_pos_ids.iter().enumerate() {
            let raw = &clue_vecs[cid];
            let denom = (SUPPRESS_EPS * SUPPRESS_EPS + dot64(raw, raw)).sqrt();
            let scale = clue_spot_cap / denom;
            let mut q = [0.0; D];
            for i in 0..D {
                q[i] = raw[i] * scale;
            }

            let mut dq = [0.0; D];
            for eid in 0..entities.len() {
                let sc = dot64(&q, &ent_vecs[eid]);
                if pos_list.binary_search(&eid).is_ok() {
                    let e = sc - 1.0;
                    loss += 0.5 * e * e;
                    for i in 0..D {
                        dq[i] += e * ent_vecs[eid][i];
                        d_ents[eid][i] += e * q[i];
                    }
                } else if sc > 0.0 {
                    loss += 0.5 * sc * sc;
                    for i in 0..D {
                        dq[i] += sc * ent_vecs[eid][i];
                        d_ents[eid][i] += sc * q[i];
                    }
                }
            }
            // Exact backward of soft suppression on clue vector
            let dot_qr = dot64(&dq, raw);
            let inv_d = clue_spot_cap / denom;
            let coeff = clue_spot_cap * dot_qr / (denom * denom * denom);
            for i in 0..D {
                d_clues[cid][i] += dq[i] * inv_d - coeff * raw[i];
            }
        }
        last_loss = loss;
        let lr = 0.12;
        for cid in 0..clues.len() {
            for i in 0..D {
                clue_vecs[cid][i] -= lr * d_clues[cid][i];
            }
        }
        for eid in 0..entities.len() {
            for i in 0..D {
                ent_vecs[eid][i] -= lr * 0.4 * d_ents[eid][i];
            }
            let en = dot64(&ent_vecs[eid], &ent_vecs[eid]).sqrt();
            if en > 1.0 {
                for i in 0..D {
                    ent_vecs[eid][i] /= en;
                }
            }
        }
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[64D 纯推理空间训练完成] 耗时={:.1}ms | final_loss={:.4e} (全部 {} 位人物 + {} 条线索装入单一 64D 空间!)",
        train_ms,
        last_loss,
        entities.len(),
        clues.len()
    );

    // Helper: compute spotlight activation vector over all entities for one clue (ReLU clamped >= 0)
    let clue_spotlight = |clue_name: &str| -> Vec<f64> {
        let Some(&cid) = clue_to_id.get(clue_name) else {
            return vec![0.0; entities.len()];
        };
        let raw = &clue_vecs[cid];
        let denom = (SUPPRESS_EPS * SUPPRESS_EPS + dot64(raw, raw)).sqrt();
        let scale = clue_spot_cap / denom;
        let mut q = [0.0; D];
        for i in 0..D {
            q[i] = raw[i] * scale;
        }
        (0..entities.len())
            .map(|eid| dot64(&q, &ent_vecs[eid]).max(0.0))
            .collect()
    };

    // Progressive Clue Narrowing via Gödel `min` Spotlight Intersection:
    // Strict one-vote veto (any 0.0 immediately extinguishes candidate) + ZERO exponential decay across k clues!
    let test_narrowing = |title: &str, clue_seq: &[&str], expected_final: Option<&str>| {
        println!("\n  [逐线索缩范围: {}]", title);
        let mut cur_scores = vec![f64::INFINITY; entities.len()];
        for (step_idx, &clue_name) in clue_seq.iter().enumerate() {
            let spot = clue_spotlight(clue_name);
            for i in 0..entities.len() {
                cur_scores[i] = cur_scores[i].min(spot[i]);
            }
            let mut active: Vec<(usize, f64)> = cur_scores
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s > 0.25)
                .map(|(i, &s)| (i, s))
                .collect();
            active.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let preview: Vec<String> = active
                .iter()
                .take(8)
                .map(|&(id, s)| format!("{}({:.2})", entities[id], s))
                .collect();
            println!(
                "    +线索{}: {:<16} => 存活候选数={:>2} | {}",
                step_idx + 1,
                clue_name,
                active.len(),
                if active.is_empty() {
                    "∅ (交集为空，拒答!)".to_string()
                } else {
                    preview.join(", ")
                }
            );
        }
        let mut final_active: Vec<(usize, f64)> = cur_scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.25)
            .map(|(i, &s)| (i, s))
            .collect();
        final_active.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        match expected_final {
            Some(exp) => {
                assert_eq!(
                    final_active.len(),
                    1,
                    "{} should narrow down to exact 1 candidate, got {:?}",
                    title,
                    final_active
                        .iter()
                        .map(|&(i, s)| (&entities[i], s))
                        .collect::<Vec<_>>()
                );
                assert_eq!(entities[final_active[0].0], exp);
            }
            None => {
                assert!(
                    final_active.is_empty(),
                    "{} should be empty intersection (contradiction), got {:?}",
                    title,
                    final_active
                        .iter()
                        .map(|&(i, s)| (&entities[i], s))
                        .collect::<Vec<_>>()
                );
            }
        }
    };

    test_narrowing("锁定灌婴", &["官职:丞相", "官职:大将", "受封于:汉王"], Some("灌婴"));
    test_narrowing("锁定李斯", &["官职:丞相", "籍贯:楚国"], Some("李斯"));
    test_narrowing("锁定周亚夫", &["官职:丞相", "官职:太尉"], Some("周亚夫"));
    test_narrowing("锁定樊哙", &["官职:列侯", "官职:将军"], Some("樊哙"));
    test_narrowing("锁定廉颇", &["官职:将军", "官职:大将军"], Some("廉颇"));
    test_narrowing("锁定张骞", &["官职:中郎将", "籍贯:汉中"], Some("张骞"));
    test_narrowing("矛盾线索(丞相∩汉中籍贯)", &["官职:丞相", "籍贯:汉中"], None);
    test_narrowing("矛盾线索(齐王∩秦始皇封)", &["官职:齐王", "受封于:秦始皇"], None);

    println!("\n[Exp-M3 验收] 史记真实346条事实 64D纯推理逐线索缩范围 + 矛盾空集拒答 8/8 全通!");
}
