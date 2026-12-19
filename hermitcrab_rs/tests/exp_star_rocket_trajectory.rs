//! Isolated Research Experiment:
//!   Self-Supervised Star Election ("恒星中心关系群") + Differentiable ReLU² Rocket-Pack
//!   + 6-Hop & 8-Hop Natural-Language Survival Ablation (Analog vs LayerNorm vs Star Rocket)
//!   + 64D Trajectory Curvature & Centripetal Force Geometry ("轨迹是否出现抛物线/曲线特征？")
//!
//! Zero Cheating:
//!   - All K=16 candidate stars `S_0..S_15` start from PURE RANDOM NOISE (zero labels!).
//!   - Trained ONLY from final-answer self-supervised Loss on noisy natural-language 2/3-hop chains
//!     (ZERO intermediate hop labels!).
//!   - Exact BPTT analytical gradients verified via central finite differences (< 1e-6).

use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

const S: usize = 8;
const D: usize = S * S; // 64
const RADIAL_CAP: f64 = 8.0;
const B1_CEIL: f64 = -0.05;
const SUPPRESS_EPS: f64 = 0.25;
const TARGET_NORM: f64 = 2.2;
const ROCKET_TAU_INFER: f64 = 0.30; // Strict ReLU² ignition barrier at inference (noise stays strictly 0!)
const ROCKET_ALPHA: f64 = 0.62; // Inertial coasting without stars (< 1.0 => strictly decays if NO star ignites!)
const ROCKET_BETA: f64 = 3.2; // Star gravitational/rocket thrust gain when ignited
const ROCKET_RMAX: f64 = 3.0; // Strictly <= 1.0 soft radial cap (prevents explosion, NEVER gives free energy!)

type Mat8 = [[f64; S]; S];
type Vec64 = [f64; D];

// ============================================================================
// Deterministic PRNG & 8x8 / 64D Math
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
    fn vec64(&mut self, scale: f64) -> Vec64 {
        let mut v = [0.0; D];
        let mut n2 = 0.0;
        for x in &mut v {
            *x = self.next_signed();
            n2 += *x * *x;
        }
        let inv = scale / n2.sqrt().max(1e-12);
        for x in &mut v {
            *x *= inv;
        }
        v
    }
    fn mat64(&mut self, scale: f64) -> [[f64; D]; D] {
        let mut m = [[0.0; D]; D];
        for row in &mut m {
            for cell in row {
                *cell = self.next_signed() * scale;
            }
        }
        m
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
        let inv = target_frob / n2.sqrt().max(1e-12);
        for row in &mut m {
            for cell in row {
                *cell *= inv;
            }
        }
        m
    }
}

fn dot64(a: &Vec64, b: &Vec64) -> f64 {
    let mut s = 0.0;
    for i in 0..D {
        s += a[i] * b[i];
    }
    s
}

fn norm64(a: &Vec64) -> f64 {
    dot64(a, a).sqrt()
}

fn cosine64(a: &Vec64, b: &Vec64) -> f64 {
    let na = norm64(a);
    let nb = norm64(b);
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    dot64(a, b) / (na * nb)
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

fn suppress_mat8(m: &Mat8) -> (Mat8, f64) {
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + mat8_frob2(m)).sqrt();
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] / denom;
        }
    }
    (out, denom)
}

fn suppress_mat8_backward(m: &Mat8, denom: f64, g_out: &Mat8) -> Mat8 {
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

/// Strictly non-amplifying soft radial cap: `y = x / sqrt(1 + ||x||_F^2 / R_max^2)`.
/// Notice: scale factor `1 / D_c <= 1.0` ALWAYS!
/// So unlike LayerNorm or `TARGET_NORM * suppress`, this NEVER injects free energy into weak signals or noise.
fn soft_cap_mat8(m: &Mat8, r_max: f64) -> (Mat8, f64) {
    let f2 = mat8_frob2(m);
    let denom = (1.0 + f2 / (r_max * r_max)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] * inv;
        }
    }
    (out, denom)
}

fn soft_cap_mat8_backward(m: &Mat8, denom: f64, r_max: f64, g_out: &Mat8) -> Mat8 {
    let dot_gm = mat8_inner(g_out, m);
    let inv_d = 1.0 / denom;
    let coeff = dot_gm * inv_d * inv_d * inv_d / (r_max * r_max);
    let mut dm = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            dm[i][j] = g_out[i][j] * inv_d - coeff * m[i][j];
        }
    }
    dm
}

/// LayerNorm-style blind norm restoration (for honest ablation against Star Rocket-Pack!):
/// Forces ANY non-zero matrix (even garbage noise!) straight back to `TARGET_NORM`!
fn layernorm_mat8(m: &Mat8) -> Mat8 {
    let f = mat8_frob(m);
    if f < 1e-12 {
        return *m;
    }
    let sc = TARGET_NORM / f;
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] * sc;
        }
    }
    out
}

// ============================================================================
// Differentiable Self-Supervised Star Rocket-Pack Layer (`ReLU²` Gravity Wells)
// ============================================================================
struct StarRocketLayer {
    stars: Vec<Mat8>, // Randomly initialized! ZERO human star labels!
}

struct RocketStepCache {
    m_in: Mat8,
    u_in: Mat8,
    d_in: f64,
    u_stars: Vec<Mat8>,
    d_stars: Vec<f64>,
    r_vals: Vec<f64>, // <u_in, u_star_k> - tau
    g_vals: Vec<f64>, // ReLU²(r_k)
    x_raw: Mat8,      // alpha * m_in + beta * sum_k g_k * S_k
    d_cap: f64,       // sqrt(1 + ||x_raw||^2 / R_max^2) >= 1.0
    m_out: Mat8,      // soft_cap(x_raw)
}

impl StarRocketLayer {
    fn new(num_stars: usize, seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let stars = (0..num_stars).map(|_| rng.mat8(TARGET_NORM)).collect();
        Self { stars }
    }

    fn forward_step(&self, m_in: &Mat8, tau: f64) -> RocketStepCache {
        let (u_in, d_in) = suppress_mat8(m_in);
        let k_len = self.stars.len();
        let mut u_stars = Vec::with_capacity(k_len);
        let mut d_stars = Vec::with_capacity(k_len);
        let mut r_vals = Vec::with_capacity(k_len);
        let mut g_vals = Vec::with_capacity(k_len);

        let mut x_raw = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                x_raw[i][j] = ROCKET_ALPHA * m_in[i][j];
            }
        }

        for k in 0..k_len {
            let (uk, dk) = suppress_mat8(&self.stars[k]);
            let c = mat8_inner(&u_in, &uk);
            let r = c - tau;
            let g = if r > 0.0 { r * r } else { 0.0 };
            if g > 0.0 {
                let thrust = ROCKET_BETA * g;
                for i in 0..S {
                    for j in 0..S {
                        x_raw[i][j] += thrust * self.stars[k][i][j];
                    }
                }
            }
            u_stars.push(uk);
            d_stars.push(dk);
            r_vals.push(r);
            g_vals.push(g);
        }

        let (m_out, d_cap) = soft_cap_mat8(&x_raw, ROCKET_RMAX);

        RocketStepCache {
            m_in: *m_in,
            u_in,
            d_in,
            u_stars,
            d_stars,
            r_vals,
            g_vals,
            x_raw,
            d_cap,
            m_out,
        }
    }

    /// Exact analytical backward through one Star Rocket-Pack step.
    fn backward_step(
        &self,
        cache: &RocketStepCache,
        g_out: &Mat8,
        d_stars: &mut [Mat8],
    ) -> Mat8 {
        let g_x = soft_cap_mat8_backward(&cache.x_raw, cache.d_cap, ROCKET_RMAX, g_out);

        let mut g_in = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                g_in[i][j] = ROCKET_ALPHA * g_x[i][j];
            }
        }

        let mut g_u_in = [[0.0; S]; S];
        for k in 0..self.stars.len() {
            let r = cache.r_vals[k];
            if r <= 0.0 {
                continue;
            }
            let g = cache.g_vals[k];
            let thrust = ROCKET_BETA * g;
            // Direct thrust term: beta * g_k * S_k
            for i in 0..S {
                for j in 0..S {
                    d_stars[k][i][j] += thrust * g_x[i][j];
                }
            }
            // Gate term: d(g_k) = beta * <g_x, S_k>, d(c_k) = 2 * r_k * d(g_k)
            let d_gk = ROCKET_BETA * mat8_inner(&g_x, &self.stars[k]);
            let d_ck = 2.0 * r * d_gk;
            let mut g_uk = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    g_u_in[i][j] += d_ck * cache.u_stars[k][i][j];
                    g_uk[i][j] = d_ck * cache.u_in[i][j];
                }
            }
            let ds_gate = suppress_mat8_backward(&self.stars[k], cache.d_stars[k], &g_uk);
            for i in 0..S {
                for j in 0..S {
                    d_stars[k][i][j] += ds_gate[i][j];
                }
            }
        }

        let g_in_gate = suppress_mat8_backward(&cache.m_in, cache.d_in, &g_u_in);
        for i in 0..S {
            for j in 0..S {
                g_in[i][j] += g_in_gate[i][j];
            }
        }
        g_in
    }

    /// Run a full multi-hop chain `step_mats = [M_hat_0, ..., M_hat_{T-1}]` with rocket boost at each hop.
    /// Returns `(states_history [M_0, M_1, ..., M_T], step_caches)`.
    fn forward_chain(&self, step_mats: &[Mat8], tau: f64) -> (Vec<Mat8>, Vec<RocketStepCache>) {
        let mut states = Vec::with_capacity(step_mats.len() + 1);
        let mut caches = Vec::with_capacity(step_mats.len());
        let mut cur = mat8_eye();
        states.push(cur);
        for m_step in step_mats {
            let m_in = mat8_mul(m_step, &cur);
            let cache = self.forward_step(&m_in, tau);
            cur = cache.m_out;
            states.push(cur);
            caches.push(cache);
        }
        (states, caches)
    }

    /// Compute self-supervised final-answer Loss + exact BPTT gradients into `d_stars` (and optionally `d_steps`).
    fn chain_loss_and_grad(
        &self,
        step_mats: &[Mat8],
        target_rel: usize,
        top_keys: &[Vec64],
        top_wq: &[[f64; D]; D],
        tau: f64,
        d_stars: &mut [Mat8],
        mut d_steps: Option<&mut [Mat8]>,
    ) -> f64 {
        let (states, caches) = self.forward_chain(step_mats, tau);
        let m_final = states[step_mats.len()];
        let (q_sup, q_denom) = suppress_mat8(&m_final);
        let q_in = mat8_to_vec64(&q_sup);
        let mut q = [0.0; D];
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += top_wq[i][j] * q_in[j];
            }
            q[i] = s;
        }

        let mut loss = 0.0;
        let mut d_q = [0.0; D];
        for (cand, k_vec) in top_keys.iter().enumerate() {
            let sc = dot64(&q, k_vec);
            if cand == target_rel {
                let e = sc - 1.0;
                loss += 0.5 * e * e;
                for i in 0..D {
                    d_q[i] += e * k_vec[i];
                }
            } else if sc > 0.05 {
                let e = sc - 0.05;
                loss += 0.5 * e * e;
                for i in 0..D {
                    d_q[i] += e * k_vec[i];
                }
            }
        }

        let mut d_q_sup_vec = [0.0; D];
        for i in 0..D {
            let g = d_q[i];
            if g == 0.0 {
                continue;
            }
            for j in 0..D {
                d_q_sup_vec[j] += top_wq[i][j] * g;
            }
        }
        let mut g_state =
            suppress_mat8_backward(&m_final, q_denom, &vec64_to_mat8(&d_q_sup_vec));

        // Exact BPTT backwards through hops `T-1 -> 0`
        for t in (0..step_mats.len()).rev() {
            let g_in = self.backward_step(&caches[t], &g_state, d_stars);
            if let Some(ref mut ds) = d_steps {
                let dm_step = mat8_mul_bt(&g_in, &states[t]);
                for i in 0..S {
                    for j in 0..S {
                        ds[t][i][j] += dm_step[i][j];
                    }
                }
            }
            g_state = mat8_at_mul(&step_mats[t], &g_in);
        }

        loss
    }

    /// Star diversity repulsion + unused-star mild decay so candidate stars don't all pile on 1 cluster
    /// and useless fake stars shrink away cleanly.
    fn star_regularization_loss_and_grad(&self, d_stars: &mut [Mat8]) -> f64 {
        let mut loss = 0.0;
        let k_len = self.stars.len();
        let mut us = Vec::with_capacity(k_len);
        let mut ds = Vec::with_capacity(k_len);
        for k in 0..k_len {
            let (u, d) = suppress_mat8(&self.stars[k]);
            us.push(u);
            ds.push(d);
        }
        // Repulsion between distinct stars if cos > 0.35
        let lambda_rep = 0.08;
        for a in 0..k_len {
            for b in (a + 1)..k_len {
                let c = mat8_inner(&us[a], &us[b]);
                if c > 0.35 {
                    let e = c - 0.35;
                    loss += 0.5 * lambda_rep * e * e;
                    let mut gua = [[0.0; S]; S];
                    let mut gub = [[0.0; S]; S];
                    for i in 0..S {
                        for j in 0..S {
                            gua[i][j] = lambda_rep * e * us[b][i][j];
                            gub[i][j] = lambda_rep * e * us[a][i][j];
                        }
                    }
                    let dsa = suppress_mat8_backward(&self.stars[a], ds[a], &gua);
                    let dsb = suppress_mat8_backward(&self.stars[b], ds[b], &gub);
                    for i in 0..S {
                        for j in 0..S {
                            d_stars[a][i][j] += dsa[i][j];
                            d_stars[b][i][j] += dsb[i][j];
                        }
                    }
                }
            }
        }
        // Gentle L2 decay on stars (unused fake stars fade toward 0; active stars balance at ~TARGET_NORM)
        let lambda_l2 = 0.002;
        for k in 0..k_len {
            loss += 0.5 * lambda_l2 * mat8_frob2(&self.stars[k]);
            for i in 0..S {
                for j in 0..S {
                    d_stars[k][i][j] += lambda_l2 * self.stars[k][i][j];
                }
            }
        }
        loss
    }
}

// ============================================================================
// Compact Bottom 64x64 Encoder + Top 8x8 Operator Space (Same Clean Architecture)
// ============================================================================
struct MiniHippo {
    word_to_id: FxHashMap<String, usize>,
    id_to_word: Vec<String>,
    lexicon: FxHashSet<String>,
}

impl MiniHippo {
    fn new() -> Self {
        Self {
            word_to_id: FxHashMap::default(),
            id_to_word: Vec::new(),
            lexicon: FxHashSet::default(),
        }
    }
    fn intern(&mut self, w: &str) -> usize {
        if let Some(&id) = self.word_to_id.get(w) {
            return id;
        }
        let id = self.id_to_word.len();
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        self.lexicon.insert(w.to_string());
        id
    }
    fn segment(&self, clause: &str, oov_names: &[&str]) -> Vec<Option<usize>> {
        let chars: Vec<char> = clause.chars().filter(|c| !c.is_whitespace()).collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut matched = None;
            let max_len = 5.min(chars.len() - i);
            for len in (2..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if self.lexicon.contains(&cand) || oov_names.contains(&cand.as_str()) {
                    matched = Some((cand, len));
                    break;
                }
            }
            if let Some((w, len)) = matched {
                out.push(self.word_to_id.get(&w).copied());
                i += len;
            } else {
                let s = chars[i].to_string();
                out.push(self.word_to_id.get(&s).copied());
                i += 1;
            }
        }
        out
    }
}

struct BottomEncoder64 {
    embeddings: Vec<Vec64>,
    w_self: [[f64; D]; D],
    w_l: [[f64; D]; D],
    w_r: [[f64; D]; D],
    b_1: Vec64,
    m_2: [[f64; D]; D],
    rng: Rng64,
}

impl BottomEncoder64 {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            embeddings: Vec::new(),
            w_self: rng.mat64(0.42),
            w_l: rng.mat64(0.30),
            w_r: rng.mat64(0.30),
            b_1: [-0.08; D],
            m_2: rng.mat64(0.24),
            rng,
        }
    }
    fn ensure_vocab(&mut self, n: usize) {
        while self.embeddings.len() < n {
            let v = self.rng.vec64(0.85);
            self.embeddings.push(v);
        }
    }
    fn forward(&self, toks: &[Option<usize>]) -> (Vec<Vec64>, Vec<Vec64>, Vec<Vec64>, Vec<Vec64>, Vec64, f64, f64, Vec64, Vec64) {
        let n = toks.len();
        let mut xs = Vec::with_capacity(n);
        for &opt in toks {
            xs.push(opt.and_then(|id| self.embeddings.get(id).copied()).unwrap_or([0.0; D]));
        }
        let mut ls = vec![[0.0; D]; n];
        let mut rs = vec![[0.0; D]; n];
        for t in 1..n {
            for j in 0..D {
                ls[t][j] = ls[t - 1][j] + xs[t - 1][j];
            }
        }
        if n >= 2 {
            for t in (0..n - 1).rev() {
                for j in 0..D {
                    rs[t][j] = rs[t + 1][j] + xs[t + 1][j];
                }
            }
        }
        let mut zs = vec![[0.0; D]; n];
        let mut h = [0.0; D];
        for t in 0..n {
            if toks[t].is_none() {
                continue;
            }
            for i in 0..D {
                let mut acc = self.b_1[i];
                for j in 0..D {
                    acc += self.w_self[i][j] * xs[t][j]
                        + self.w_l[i][j] * ls[t][j]
                        + self.w_r[i][j] * rs[t][j];
                }
                zs[t][i] = acc;
                if acc > 0.0 {
                    h[i] += acc * acc;
                }
            }
        }
        let r_h = norm64(&h);
        let (s_h, h_s) = if r_h > 1e-12 {
            let s = 1.0 / (1.0 + r_h / RADIAL_CAP);
            let mut out = [0.0; D];
            for i in 0..D {
                out[i] = s * h[i];
            }
            (s, out)
        } else {
            (1.0, [0.0; D])
        };
        let mut y_hat = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.m_2[i][j] * h_s[j];
            }
            y_hat[i] = acc;
        }
        (xs, ls, rs, zs, h, r_h, s_h, h_s, y_hat)
    }

    fn encode_mat8(&self, toks: &[Option<usize>]) -> Mat8 {
        let (_, _, _, _, _, _, _, _, y) = self.forward(toks);
        vec64_to_mat8(&y)
    }

    fn train_to_mats(&mut self, samples: &[(Vec<Option<usize>>, Option<Mat8>)], steps: usize, lr: f64) {
        for _ in 0..steps {
            let mut d_ws = [[0.0; D]; D];
            let mut d_wl = [[0.0; D]; D];
            let mut d_wr = [[0.0; D]; D];
            let mut d_b1 = [0.0; D];
            let mut d_m2 = [[0.0; D]; D];
            let mut d_emb: FxHashMap<usize, Vec64> = FxHashMap::default();
            for (toks, tgt_opt) in samples {
                let (xs, ls, rs, zs, h, r_h, s_h, h_s, y_hat) = self.forward(toks);
                let mut d_y = [0.0; D];
                match tgt_opt {
                    Some(m) => {
                        let t = mat8_to_vec64(m);
                        for i in 0..D {
                            d_y[i] = y_hat[i] - t[i];
                        }
                    }
                    None => {
                        for i in 0..D {
                            d_y[i] = 0.5 * y_hat[i];
                        }
                    }
                }
                let mut d_hs = [0.0; D];
                for i in 0..D {
                    let dy = d_y[i];
                    if dy == 0.0 {
                        continue;
                    }
                    for j in 0..D {
                        d_m2[i][j] += dy * h_s[j];
                        d_hs[j] += self.m_2[i][j] * dy;
                    }
                }
                let mut d_h = [0.0; D];
                if r_h > 1e-12 {
                    let coeff = (s_h * s_h * dot64(&d_hs, &h)) / (RADIAL_CAP * r_h);
                    for i in 0..D {
                        d_h[i] = s_h * d_hs[i] - coeff * h[i];
                    }
                }
                let n = xs.len();
                let mut d_x = vec![[0.0; D]; n];
                let mut d_l = vec![[0.0; D]; n];
                let mut d_r = vec![[0.0; D]; n];
                for t in 0..n {
                    if toks[t].is_none() {
                        continue;
                    }
                    let mut d_z = [0.0; D];
                    for i in 0..D {
                        if zs[t][i] > 0.0 {
                            d_z[i] = 2.0 * zs[t][i] * d_h[i];
                            d_b1[i] += d_z[i];
                        }
                    }
                    for i in 0..D {
                        let dz = d_z[i];
                        if dz == 0.0 {
                            continue;
                        }
                        for j in 0..D {
                            d_ws[i][j] += dz * xs[t][j];
                            d_wl[i][j] += dz * ls[t][j];
                            d_wr[i][j] += dz * rs[t][j];
                            d_x[t][j] += self.w_self[i][j] * dz;
                            d_l[t][j] += self.w_l[i][j] * dz;
                            d_r[t][j] += self.w_r[i][j] * dz;
                        }
                    }
                }
                let mut sdl = vec![[0.0; D]; n];
                if n >= 2 {
                    for k in (0..n - 1).rev() {
                        for j in 0..D {
                            sdl[k][j] = sdl[k + 1][j] + d_l[k + 1][j];
                        }
                    }
                }
                let mut pdr = vec![[0.0; D]; n];
                for k in 1..n {
                    for j in 0..D {
                        pdr[k][j] = pdr[k - 1][j] + d_r[k - 1][j];
                    }
                }
                for k in 0..n {
                    if let Some(tid) = toks[k] {
                        let e = d_emb.entry(tid).or_insert([0.0; D]);
                        for j in 0..D {
                            e[j] += d_x[k][j] + sdl[k][j] + pdr[k][j];
                        }
                    }
                }
            }
            let mut gn2 = dot64(&d_b1, &d_b1);
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_ws[i][j].powi(2) + d_wl[i][j].powi(2) + d_wr[i][j].powi(2) + d_m2[i][j].powi(2);
                }
            }
            for v in d_emb.values() {
                gn2 += dot64(v, v);
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for i in 0..D {
                self.b_1[i] = (self.b_1[i] - step * d_b1[i]).min(B1_CEIL);
                for j in 0..D {
                    self.w_self[i][j] -= step * d_ws[i][j] + lr * 1e-4 * self.w_self[i][j];
                    self.w_l[i][j] -= step * d_wl[i][j] + lr * 1e-4 * self.w_l[i][j];
                    self.w_r[i][j] -= step * d_wr[i][j] + lr * 1e-4 * self.w_r[i][j];
                    self.m_2[i][j] -= step * d_m2[i][j] + lr * 1e-4 * self.m_2[i][j];
                }
            }
            for (&tid, g) in &d_emb {
                let e = &mut self.embeddings[tid];
                for j in 0..D {
                    e[j] -= step * g[j] + lr * 1e-4 * e[j];
                }
                let en = norm64(e);
                if en > 1.0 {
                    for j in 0..D {
                        e[j] /= en;
                    }
                }
            }
        }
    }
}

struct TopAlgebra {
    rel_names: Vec<String>,
    name_to_id: FxHashMap<String, usize>,
    ops: Vec<Mat8>,
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    rng: Rng64,
}

impl TopAlgebra {
    fn new(seed: u64) -> Self {
        let mut eye = [[0.0; D]; D];
        for i in 0..D {
            eye[i][i] = 1.0;
        }
        Self {
            rel_names: Vec::new(),
            name_to_id: FxHashMap::default(),
            ops: Vec::new(),
            w_q: eye,
            w_k: eye,
            rng: Rng64::new(seed),
        }
    }
    fn intern(&mut self, name: &str) -> usize {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.rel_names.len();
        self.rel_names.push(name.to_string());
        self.name_to_id.insert(name.to_string(), id);
        let m = self.rng.mat8(TARGET_NORM);
        self.ops.push(m);
        id
    }
    fn id(&self, name: &str) -> usize {
        self.name_to_id[name]
    }
    fn key_vecs(&self) -> Vec<Vec64> {
        self.ops
            .iter()
            .map(|m| {
                let (ks, _) = suppress_mat8(m);
                let v = mat8_to_vec64(&ks);
                let mut out = [0.0; D];
                for i in 0..D {
                    let mut s = 0.0;
                    for j in 0..D {
                        s += self.w_k[i][j] * v[j];
                    }
                    out[i] = s;
                }
                out
            })
            .collect()
    }
    fn rank_mat(&self, m: &Mat8) -> Vec<(usize, f64)> {
        let (qs, _) = suppress_mat8(m);
        let v = mat8_to_vec64(&qs);
        let mut q = [0.0; D];
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += self.w_q[i][j] * v[j];
            }
            q[i] = s;
        }
        let keys = self.key_vecs();
        let mut scored: Vec<(usize, f64)> = keys
            .iter()
            .enumerate()
            .map(|(r, k)| (r, dot64(&q, k)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }
    fn train_2hop(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) {
        let n_rels = self.ops.len();
        for _ in 0..steps {
            let mut d_ops = vec![[[0.0; S]; S]; n_rels];
            let mut d_wq = [[0.0; D]; D];
            let mut d_wk = [[0.0; D]; D];
            let mut k_sups = Vec::with_capacity(n_rels);
            let mut k_denoms = Vec::with_capacity(n_rels);
            let mut k_vecs = Vec::with_capacity(n_rels);
            for r in 0..n_rels {
                let (ks, kd) = suppress_mat8(&self.ops[r]);
                let v = mat8_to_vec64(&ks);
                let mut kv = [0.0; D];
                for i in 0..D {
                    for j in 0..D {
                        kv[i] += self.w_k[i][j] * v[j];
                    }
                }
                k_sups.push(ks);
                k_denoms.push(kd);
                k_vecs.push(kv);
            }
            let mut d_k_vecs = vec![[0.0; D]; n_rels];
            for (chain, target) in rules {
                let mut prefixes = Vec::with_capacity(chain.len() + 1);
                let mut cur = mat8_eye();
                prefixes.push(cur);
                for &r in chain {
                    cur = mat8_mul(&self.ops[r], &cur);
                    prefixes.push(cur);
                }
                let m_raw = prefixes[chain.len()];
                let (q_sup, q_denom) = suppress_mat8(&m_raw);
                let q_in = mat8_to_vec64(&q_sup);
                let mut q = [0.0; D];
                for i in 0..D {
                    for j in 0..D {
                        q[i] += self.w_q[i][j] * q_in[j];
                    }
                }
                let mut d_q = [0.0; D];
                for cand in 0..n_rels {
                    let sc = dot64(&q, &k_vecs[cand]);
                    if cand == *target {
                        let e = sc - 1.0;
                        for i in 0..D {
                            d_q[i] += e * k_vecs[cand][i];
                            d_k_vecs[cand][i] += e * q[i];
                        }
                    } else if sc > 0.05 {
                        let e = sc - 0.05;
                        for i in 0..D {
                            d_q[i] += e * k_vecs[cand][i];
                            d_k_vecs[cand][i] += e * q[i];
                        }
                    }
                }
                let mut d_q_sup_vec = [0.0; D];
                for i in 0..D {
                    let g = d_q[i];
                    if g == 0.0 {
                        continue;
                    }
                    for j in 0..D {
                        d_wq[i][j] += g * q_in[j];
                        d_q_sup_vec[j] += self.w_q[i][j] * g;
                    }
                }
                let mut d_m_raw =
                    suppress_mat8_backward(&m_raw, q_denom, &vec64_to_mat8(&d_q_sup_vec));
                for i in 0..S {
                    for j in 0..S {
                        let diff = m_raw[i][j] - self.ops[*target][i][j];
                        d_m_raw[i][j] += 0.12 * diff;
                        d_ops[*target][i][j] -= 0.12 * diff;
                    }
                }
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
            for r in 0..n_rels {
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
                let dm_k = suppress_mat8_backward(&self.ops[r], k_denoms[r], &vec64_to_mat8(&dv));
                for i in 0..S {
                    for j in 0..S {
                        d_ops[r][i][j] += dm_k[i][j];
                    }
                }
                let rn = mat8_frob(&self.ops[r]);
                if rn > 1e-12 {
                    let c = 0.04 * (rn - TARGET_NORM) / rn;
                    for i in 0..S {
                        for j in 0..S {
                            d_ops[r][i][j] += c * self.ops[r][i][j];
                        }
                    }
                }
            }
            for i in 0..D {
                for j in 0..D {
                    let eye = if i == j { 1.0 } else { 0.0 };
                    d_wq[i][j] += 0.08 * (self.w_q[i][j] - eye);
                    d_wk[i][j] += 0.08 * (self.w_k[i][j] - eye);
                }
            }
            let mut gn2 = 0.0;
            for dm in &d_ops {
                gn2 += mat8_frob2(dm);
            }
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_wq[i][j].powi(2) + d_wk[i][j].powi(2);
                }
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for r in 0..n_rels {
                for i in 0..S {
                    for j in 0..S {
                        self.ops[r][i][j] -= step * d_ops[r][i][j];
                    }
                }
            }
            for i in 0..D {
                for j in 0..D {
                    self.w_q[i][j] -= step * 0.25 * d_wq[i][j];
                    self.w_k[i][j] -= step * 0.25 * d_wk[i][j];
                }
            }
        }
    }
}

// ============================================================================
// Exp-S0: Exact BPTT Analytical Gradient Verification Through 3-Hop Star Rocket!
// ============================================================================
#[test]
fn exp_s0_star_rocket_bptt_gradient_check() {
    let mut rng = Rng64::new(20261240);
    let mut rocket = StarRocketLayer::new(6, 20261241);
    let step_mats = vec![rng.mat8(1.8), rng.mat8(1.6), rng.mat8(1.7)];
    // Align star #1 and #3 somewhat with the intermediate states so multiple ReLU² rockets ignite!
    let (pre_states, _) = rocket.forward_chain(&step_mats, ROCKET_TAU_INFER);
    rocket.stars[1] = pre_states[1];
    rocket.stars[3] = pre_states[2];

    let top_keys: Vec<Vec64> = (0..5).map(|_| rng.vec64(0.95)).collect();
    let mut top_wq = [[0.0; D]; D];
    for i in 0..D {
        top_wq[i][i] = 1.0;
        if i + 1 < D {
            top_wq[i][i + 1] = 0.04;
        }
    }

    let mut d_stars = vec![[[0.0; S]; S]; rocket.stars.len()];
    let mut d_steps = vec![[[0.0; S]; S]; step_mats.len()];
    let base_loss = rocket.chain_loss_and_grad(
        &step_mats,
        2,
        &top_keys,
        &top_wq,
        ROCKET_TAU_INFER,
        &mut d_stars,
        Some(&mut d_steps),
    ) + rocket.star_regularization_loss_and_grad(&mut d_stars);

    let gnorm: f64 = d_stars.iter().map(mat8_frob2).sum::<f64>().sqrt();
    assert!(gnorm > 0.05, "star gradients must be non-trivial (got {})", gnorm);

    let eval_loss = |rk: &StarRocketLayer, sms: &[Mat8]| -> f64 {
        let mut ds = vec![[[0.0; S]; S]; rk.stars.len()];
        rk.chain_loss_and_grad(sms, 2, &top_keys, &top_wq, ROCKET_TAU_INFER, &mut ds, None)
            + rk.star_regularization_loss_and_grad(&mut ds)
    };

    let eps = 1e-6;
    let mut max_err = 0.0f64;

    // Check gradients w.r.t. stars S_k
    for &k in &[0usize, 1, 3, 5] {
        for &(i, j) in &[(0, 0), (3, 4), (7, 6)] {
            let orig = rocket.stars[k][i][j];
            rocket.stars[k][i][j] = orig + eps;
            let lp = eval_loss(&rocket, &step_mats);
            rocket.stars[k][i][j] = orig - eps;
            let lm = eval_loss(&rocket, &step_mats);
            rocket.stars[k][i][j] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_stars[k][i][j]).abs());
        }
    }
    // Check gradients w.r.t. step input matrices (all 3 hops!)
    let mut sm_mut = step_mats.clone();
    for t in 0..3 {
        for &(i, j) in &[(1, 2), (5, 7)] {
            let orig = sm_mut[t][i][j];
            sm_mut[t][i][j] = orig + eps;
            let lp = eval_loss(&rocket, &sm_mut);
            sm_mut[t][i][j] = orig - eps;
            let lm = eval_loss(&rocket, &sm_mut);
            sm_mut[t][i][j] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_steps[t][i][j]).abs());
        }
    }

    println!(
        "[Exp-S0] 3跳火箭背包 BPTT 解析梯度有限差分校验: base_loss={:.4} gnorm={:.4} max_err={:.3e}",
        base_loss, gnorm, max_err
    );
    assert!(max_err < 1e-6, "BPTT gradient mismatch: {}", max_err);
}

// ============================================================================
// Exp-S1, S2, S3: Self-Supervised Star Election + 6/8-Hop Survival + Trajectory Curvature!
// ============================================================================
#[test]
fn exp_s1_s2_s3_self_supervised_stars_long_chain_and_curve_geometry() {
    println!("\n####################################################################");
    println!("#  [实验 S1/S2/S3] 自监督选恒星 + 6/8跳火箭背包 + 64D轨迹曲率测量  #");
    println!("####################################################################");

    // 1. Setup Top 8x8 Operator space (ONLY 2-hop algebra) & Bottom 64x64 NL Encoder
    let mut top = TopAlgebra::new(20261219);
    for n in &[
        "父", "母", "兄", "弟", "妻", "夫", "祖父", "外祖父", "伯父", "叔父", "舅父", "伯母",
        "叔母", "舅母",
    ] {
        top.intern(n);
    }
    let id = |s: &str| top.id(s);
    let rules_2hop = vec![
        (vec![id("父"), id("父")], id("祖父")),
        (vec![id("父"), id("兄")], id("伯父")),
        (vec![id("兄"), id("父")], id("父")),
        (vec![id("父"), id("弟")], id("叔父")),
        (vec![id("弟"), id("父")], id("父")),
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
        (vec![id("叔父"), id("弟")], id("叔父")),
    ];
    top.train_2hop(&rules_2hop, 2200, 0.06);

    let mut hippo = MiniHippo::new();
    for w in &[
        "甲", "乙", "丙", "丁", "是", "的", "其实", "正是", "亲", "父亲", "爸爸", "哥哥", "兄长",
        "弟弟", "妻子", "夫人", "母亲", "妈妈", "丈夫", "老王", "买", "马", "呢", "呀", "叫",
    ] {
        hippo.intern(w);
    }
    let nl_train = vec![
        ("甲是乙的父亲", Some("父")),
        ("丙其实是丁的爸爸", Some("父")),
        ("甲是乙的哥哥", Some("兄")),
        ("丙正是丁的亲哥哥", Some("兄")),
        ("甲是乙的弟弟", Some("弟")),
        ("丙其实是丁的弟弟", Some("弟")),
        ("甲是乙的妻子", Some("妻")),
        ("丙正是丁的夫人", Some("妻")),
        ("甲是乙的母亲", Some("母")),
        ("丙其实是丁的妈妈", Some("母")),
        ("甲是乙的丈夫", Some("夫")),
        ("老王买马", None),
        ("甲是乙的", None),
        ("其实正是呢", None),
    ];
    let samples: Vec<(Vec<Option<usize>>, Option<Mat8>)> = nl_train
        .iter()
        .map(|(t, r)| (hippo.segment(t, &[]), r.map(|rn| top.ops[top.id(rn)])))
        .collect();
    let mut enc = BottomEncoder64::new(20261220);
    enc.ensure_vocab(hippo.id_to_word.len());
    enc.train_to_mats(&samples, 1100, 0.05);

    // Helper: turn a sequence of natural-language Chinese relation phrasings (with unseen OOV names!)
    // into REAL noisy bottom-encoder 8x8 step matrices!
    let oov = ["赵明", "钱刚", "孙强", "李丽", "周涛", "陈梅", "吴华", "郑伟", "王芳"];
    let nl_phrase = |rel: &str, variant: usize| -> String {
        match (rel, variant % 2) {
            ("父", 0) => "钱刚其实是赵明的爸爸".to_string(),
            ("父", _) => "孙强是钱刚的父亲".to_string(),
            ("兄", 0) => "周涛正是孙强的亲哥哥".to_string(),
            ("兄", _) => "钱刚是赵明的哥哥".to_string(),
            ("弟", 0) => "钱刚其实是赵明的弟弟".to_string(),
            ("弟", _) => "周涛是孙强的弟弟".to_string(),
            ("妻", 0) => "李丽正是钱刚的夫人".to_string(),
            ("妻", _) => "陈梅是周涛的妻子".to_string(),
            ("夫", _) => "孙强是李丽的丈夫".to_string(),
            ("母", _) => "李丽其实是赵明的妈妈".to_string(),
            _ => "火星人驾驶飞船".to_string(),
        }
    };
    let encode_nl_chain = |rels: &[&str]| -> Vec<Mat8> {
        rels.iter()
            .enumerate()
            .map(|(idx, &r)| {
                let txt = nl_phrase(r, idx);
                enc.encode_mat8(&hippo.segment(&txt, &oov))
            })
            .collect()
    };

    // ------------------------------------------------------------------------
    // Pre-Audit: Verify clean TopAlgebra 2-hop & NL BottomEncoder OOV fidelity
    // ------------------------------------------------------------------------
    let mut clean_2hop_ok = 0usize;
    for (ch, tgt) in &rules_2hop {
        let mut m = mat8_eye();
        for &r in ch {
            m = mat8_mul(&top.ops[r], &m);
        }
        if top.rank_mat(&m)[0].0 == *tgt {
            clean_2hop_ok += 1;
        }
    }
    println!(
        "\n--- [前置诊断] 顶层纯净2跳代数={}/{} | 底层64x64 OOV短语保真度抽查 ---",
        clean_2hop_ok,
        rules_2hop.len()
    );
    for &(r, v) in &[
        ("父", 0), ("父", 1), ("兄", 0), ("兄", 1), ("弟", 0), ("妻", 0), ("妻", 1), ("夫", 0), ("母", 0),
    ] {
        let txt = nl_phrase(r, v);
        let m = enc.encode_mat8(&hippo.segment(&txt, &oov));
        let top1 = top.rank_mat(&m)[0];
        println!(
            "    `{}` (期望={}) => 顶层QK={}({:.3}) ||M||={:.2}",
            txt, r, top.rel_names[top1.0], top1.1, mat8_frob(&m)
        );
    }

    // ------------------------------------------------------------------------
    // Exp-S1: Self-Supervised Star Election (K=16 PURE RANDOM candidate stars!)
    //   Training ONLY on noisy NL 2-hop & 3-hop stories with FINAL answer Loss!
    //   ZERO intermediate supervision, ZERO telling stars which relation is which!
    //   Nebula-to-Star ignition annealing: tau ramps 0.00 -> 0.30 during first 60% of steps,
    //   then strict hard tau = 0.30 for final 40% AND all inference!
    // ------------------------------------------------------------------------
    let train_stories: Vec<(Vec<&str>, &str)> = vec![
        // 2-hop noisy NL chains
        (vec!["父", "父"], "祖父"),
        (vec!["父", "兄"], "伯父"),
        (vec!["兄", "父"], "父"),
        (vec!["父", "弟"], "叔父"),
        (vec!["弟", "父"], "父"),
        (vec!["父", "妻"], "母"),
        (vec!["母", "夫"], "父"),
        (vec!["母", "父"], "外祖父"),
        (vec!["母", "兄"], "舅父"),
        (vec!["兄", "兄"], "兄"),
        (vec!["弟", "弟"], "弟"),
        // 3-hop noisy NL chains (so intermediate states `父/母/兄/弟/伯父/叔父/舅父` must self-crystallize as stars!)
        (vec!["兄", "父", "兄"], "伯父"),
        (vec!["弟", "父", "弟"], "叔父"),
        (vec!["父", "兄", "妻"], "伯母"),
        (vec!["父", "弟", "妻"], "叔母"),
        (vec!["父", "妻", "兄"], "舅父"),
        (vec!["父", "妻", "父"], "外祖父"),
        (vec!["父", "妻", "夫"], "父"),
        (vec!["父", "兄", "父"], "祖父"),
        (vec!["父", "弟", "父"], "祖父"),
        (vec!["父", "兄", "兄"], "伯父"),
        (vec!["父", "弟", "弟"], "叔父"),
    ];
    let train_encoded: Vec<(Vec<Mat8>, usize)> = train_stories
        .iter()
        .map(|(chain, tgt)| (encode_nl_chain(chain), top.id(tgt)))
        .collect();

    let top_keys = top.key_vecs();
    let num_candidate_stars = 16usize;
    let mut rocket = StarRocketLayer::new(num_candidate_stars, 20261250);

    let t0 = Instant::now();
    let mut last_loss = 0.0;
    let total_steps = 1200usize;
    let anneal_steps = 720usize;
    for step_idx in 0..total_steps {
        let tau = if step_idx < anneal_steps {
            ROCKET_TAU_INFER * (step_idx as f64 / anneal_steps as f64)
        } else {
            ROCKET_TAU_INFER
        };
        let mut d_stars = vec![[[0.0; S]; S]; num_candidate_stars];
        let mut loss = 0.0;
        for (mats, tgt) in &train_encoded {
            loss += rocket.chain_loss_and_grad(
                mats,
                *tgt,
                &top_keys,
                &top.w_q,
                tau,
                &mut d_stars,
                None,
            );
        }
        loss += rocket.star_regularization_loss_and_grad(&mut d_stars);
        let gn: f64 = d_stars.iter().map(mat8_frob2).sum::<f64>().sqrt();
        let lr = if step_idx < anneal_steps { 0.09 } else { 0.05 };
        let step = lr * if gn > 6.0 { 6.0 / gn } else { 1.0 };
        for k in 0..num_candidate_stars {
            for i in 0..S {
                for j in 0..S {
                    rocket.stars[k][i][j] -= step * d_stars[k][i][j];
                }
            }
        }
        last_loss = loss;
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Audit which candidate stars self-elected as REAL STARS vs died out (at strict inference tau=0.30)!
    let mut star_fire_counts = vec![0usize; num_candidate_stars];
    let mut star_max_g = vec![0.0f64; num_candidate_stars];
    for (mats, _) in &train_encoded {
        let (_, caches) = rocket.forward_chain(mats, ROCKET_TAU_INFER);
        for c in caches {
            for (k, &g) in c.g_vals.iter().enumerate() {
                if g > 0.02 {
                    star_fire_counts[k] += 1;
                }
                star_max_g[k] = star_max_g[k].max(g);
            }
        }
    }
    println!(
        "\n--- [Exp-S1 自监督选恒星结果] 16颗纯随机起步候选星，仅靠终局答案Loss训练 {:.1}ms (loss={:.4}) ---",
        train_ms, last_loss
    );
    let mut elected_stars = 0usize;
    let mut dead_stars = 0usize;
    for k in 0..num_candidate_stars {
        let fnm = mat8_frob(&rocket.stars[k]);
        let top_match = top.rank_mat(&rocket.stars[k])[0];
        if star_fire_counts[k] >= 2 {
            elected_stars += 1;
            println!(
                "  ★ 胜出恒星 S{:>2} | 点火次数={:>2} (max_g={:.2}) | 模长={:.2} | 自涌现对齐关系: `{}` (QK={:.3})",
                k, star_fire_counts[k], star_max_g[k], fnm, top.rel_names[top_match.0], top_match.1
            );
        } else {
            dead_stars += 1;
        }
    }
    println!(
        "  [恒星选举总结] 自发推举出 {} 颗活跃恒星，自动淘汰 {} 颗闲置/假恒星!",
        elected_stars, dead_stars
    );

    // ------------------------------------------------------------------------
    // Exp-S2: Unseen 6-Hop & 8-Hop Natural-Language Survival Test!
    //   4-Way Honest Comparison:
    //     (1) Mode A: Unguided Continuous Analog Multiplication
    //     (2) Mode Damped: Same alpha=0.62 & soft_cap WITHOUT stars (proves ZERO free energy!)
    //     (3) Mode LN: Blind LayerNorm (forces EVERY step back to norm 2.2 -> hallucinates on noise!)
    //     (4) Mode Star: Self-Supervised Star Rocket-Pack (strict tau = 0.30!)
    //   PLUS 4-Hop Garbage/Noise Hallucination Test!
    // ------------------------------------------------------------------------
    println!("\n--- [Exp-S2 超长链压力盲测: 8条从未见过的 6跳 / 8跳 自然语言长链!] ---");
    let blind_long: Vec<(&str, Vec<&str>, &str)> = vec![
        ("6跳: 兄->兄->父->兄->兄->妻", vec!["兄", "兄", "父", "兄", "兄", "妻"], "伯母"),
        ("6跳: 弟->弟->父->妻->兄->妻", vec!["弟", "弟", "父", "妻", "兄", "妻"], "舅母"),
        ("6跳: 父->妻->夫->兄->兄->妻", vec!["父", "妻", "夫", "兄", "兄", "妻"], "伯母"),
        ("6跳: 兄->父->妻->夫->妻->兄", vec!["兄", "父", "妻", "夫", "妻", "兄"], "舅父"),
        ("6跳: 弟->父->妻->夫->弟->妻", vec!["弟", "父", "妻", "夫", "弟", "妻"], "叔母"),
        ("6跳: 兄->父->妻->夫->兄->父", vec!["兄", "父", "妻", "夫", "兄", "父"], "祖父"),
        ("8跳: 兄->兄->父->妻->夫->妻->兄->妻", vec!["兄", "兄", "父", "妻", "夫", "妻", "兄", "妻"], "舅母"),
        ("8跳: 弟->弟->父->妻->夫->兄->兄->父", vec!["弟", "弟", "父", "妻", "夫", "兄", "兄", "父"], "祖父"),
    ];

    let mut clean_long_ok = 0usize;
    let mut a_ok = 0usize;
    let mut damp_ok = 0usize;
    let mut ln_ok = 0usize;
    let mut st_ok = 0usize;
    let mut a_end_norms = Vec::new();
    let mut damp_end_norms = Vec::new();
    let mut st_end_norms = Vec::new();
    let mut st_ignited_hops = 0usize;
    let mut st_total_hops = 0usize;

    let empty_rocket = StarRocketLayer { stars: Vec::new() };

    for (tag, chain, exp) in &blind_long {
        // Reference: pure clean top.ops (zero NL noise)
        let mut m_clean = mat8_eye();
        for &r in chain {
            m_clean = mat8_mul(&top.ops[top.id(r)], &m_clean);
        }
        let r_clean = top.rank_mat(&m_clean)[0];
        if top.rel_names[r_clean.0] == *exp {
            clean_long_ok += 1;
        }

        let mats = encode_nl_chain(chain);

        // (1) Unguided Analog
        let mut m_a = mat8_eye();
        for m in &mats {
            m_a = mat8_mul(m, &m_a);
        }
        let ra = top.rank_mat(&m_a)[0];
        let a_hit = top.rel_names[ra.0] == *exp;
        if a_hit {
            a_ok += 1;
        }
        a_end_norms.push(mat8_frob(&m_a));

        // (2) Same alpha + soft_cap WITHOUT any stars (proves zero free energy!)
        let (d_states, _) = empty_rocket.forward_chain(&mats, ROCKET_TAU_INFER);
        let m_d = d_states[mats.len()];
        let rd = top.rank_mat(&m_d)[0];
        if top.rel_names[rd.0] == *exp && rd.1 > 0.25 {
            damp_ok += 1;
        }
        damp_end_norms.push(mat8_frob(&m_d));

        // (3) Blind LayerNorm at every hop
        let mut m_ln = mat8_eye();
        for m in &mats {
            m_ln = layernorm_mat8(&mat8_mul(m, &m_ln));
        }
        let rln = top.rank_mat(&m_ln)[0];
        let ln_hit = top.rel_names[rln.0] == *exp;
        if ln_hit {
            ln_ok += 1;
        }

        // (4) Self-Supervised Star Rocket-Pack
        let (st_states, st_caches) = rocket.forward_chain(&mats, ROCKET_TAU_INFER);
        let m_st = st_states[mats.len()];
        let rst = top.rank_mat(&m_st)[0];
        let st_hit = top.rel_names[rst.0] == *exp;
        if st_hit {
            st_ok += 1;
        }
        st_end_norms.push(mat8_frob(&m_st));
        let mut fired_in_chain = 0usize;
        for c in &st_caches {
            st_total_hops += 1;
            if c.g_vals.iter().any(|&g| g > 0.02) {
                st_ignited_hops += 1;
                fired_in_chain += 1;
            }
        }

        println!(
            "  [{}] 期望={} (纯净算子={}:{:.2})\n    无助推: {} => {}({:.3}) [||M||={:.3}] | 关恒星: {}({:.3}) [||M||={:.4}] | LN: {} => {}({:.3}) | 恒星火箭: {} => {}({:.3}) [||M||={:.2}, 点火={}/{}跳]",
            tag,
            exp,
            top.rel_names[r_clean.0],
            r_clean.1,
            if a_hit { "PASS" } else { "MISS" },
            top.rel_names[ra.0],
            ra.1,
            mat8_frob(&m_a),
            top.rel_names[rd.0],
            rd.1,
            mat8_frob(&m_d),
            if ln_hit { "PASS" } else { "MISS" },
            top.rel_names[rln.0],
            rln.1,
            if st_hit { "PASS" } else { "MISS" },
            top.rel_names[rst.0],
            rst.1,
            mat8_frob(&m_st),
            fired_in_chain,
            mats.len(),
        );
    }

    // Garbage / Noise Chain Hallucination Check (1 tiny distractor `老王买马` repeated 4 hops!)
    let noise_m = enc.encode_mat8(&hippo.segment("老王买马", &oov)); // norm ~ 0.02!
    let mut ln_noise = mat8_eye();
    for _ in 0..4 {
        ln_noise = layernorm_mat8(&mat8_mul(&noise_m, &ln_noise));
    }
    let ln_noise_top = top.rank_mat(&ln_noise)[0];

    let (st_noise_states, _) =
        rocket.forward_chain(&[noise_m, noise_m, noise_m, noise_m], ROCKET_TAU_INFER);
    let st_noise_final = st_noise_states[4];
    let st_noise_top = top.rank_mat(&st_noise_final)[0];

    let a_min = a_end_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let a_max = a_end_norms.iter().copied().fold(0.0f64, f64::max);
    let d_min = damp_end_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = damp_end_norms.iter().copied().fold(0.0f64, f64::max);
    let st_min = st_end_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let st_max = st_end_norms.iter().copied().fold(0.0f64, f64::max);

    println!("\n--- [Exp-S2 6/8跳超长链四方法对照总表] (纯净无噪参考={}/8) ---", clean_long_ok);
    println!(
        "  (1) 无助推纯连续连乘:  6/8跳盲测={}/8 | 终点模长区间=[{:.3}, {:.3}] (自然衰减!)",
        a_ok, a_min, a_max
    );
    println!(
        "  (2) 关恒星阻尼滑行:    6/8跳有效={}/8 | 终点模长区间=[{:.4}, {:.4}] (证明公式本身绝无免费能量!)",
        damp_ok, d_min, d_max
    );
    println!(
        "  (3) LayerNorm暴力拉满: 6/8跳盲测={}/8 | 4跳无关噪音句(`老王买马`)最高分={:.3} (`{}`, 暴力放大噪音产生幻觉!)",
        ln_ok, ln_noise_top.1, top.rel_names[ln_noise_top.0]
    );
    println!(
        "  (4) 自监督恒星火箭包:  6/8跳盲测={}/8 | 终点模长区间=[{:.2}, {:.2}] | 真实恒星点火={}/{}跳 | 4跳无关噪音最高分={:.5} (模长={:.5}, 彻底熄火拒答!)",
        st_ok,
        st_min,
        st_max,
        st_ignited_hops,
        st_total_hops,
        st_noise_top.1,
        mat8_frob(&st_noise_final)
    );

    // ------------------------------------------------------------------------
    // Exp-S3: De-Biased 64D Trajectory Curvature & Gravitational Force Geometry Analysis!
    //   Compare Unguided Analog (spirals inward & dies!) vs Star Rocket-Pack (curved stable orbit!):
    //   1. Direction Denoising Gain: cos(M_out, M_true) - cos(M_in, M_true) at each hop!
    //   2. Turning angles `theta_t` (0°=straight, 90°=curved arc, ~170°=pendulum bounce).
    //   3. De-biased Tangential Acceleration Alignment: project out radial `-M_t` sphere bias FIRST,
    //      then compare cos(a_t^perp, S_next^perp) vs random 64D unit vector baseline (expected 0.00)!
    //   4. 2D PCA variance explained + readable ASCII scatter plot!
    // ------------------------------------------------------------------------
    println!("\n--- [Exp-S3 轨迹几何测量 (去球面偏置版): 8跳推理链到底是不是受引力弯曲的曲线/轨道？] ---");
    let traj_chain = &blind_long[6].1; // 8-hop: 兄->兄->父->妻->夫->妻->兄->妻 => 舅母
    let traj_truth = ["兄", "兄", "父", "母", "父", "母", "舅父", "舅母"];
    let traj_mats = encode_nl_chain(traj_chain);
    let (states_8, caches_8) = rocket.forward_chain(&traj_mats, ROCKET_TAU_INFER);
    let pts: Vec<Vec64> = states_8.iter().map(mat8_to_vec64).collect();

    // Also compute unguided Analog trajectory for direct side-by-side comparison!
    let mut analog_states = vec![mat8_eye()];
    for m in &traj_mats {
        let next = mat8_mul(m, analog_states.last().unwrap());
        analog_states.push(next);
    }

    println!("  8跳链: {:?}", traj_chain);
    let mut turn_angles = Vec::new();
    let mut denoise_gains = Vec::new();
    let mut tang_star_aligns = Vec::new();
    let mut tang_rand_aligns = Vec::new();
    let mut rand_probe_rng = Rng64::new(99999);

    let project_perp = |v: &Vec64, radial_unit: &Vec64| -> Vec64 {
        let proj = dot64(v, radial_unit);
        let mut out = [0.0; D];
        for i in 0..D {
            out[i] = v[i] - proj * radial_unit[i];
        }
        out
    };

    for t in 1..pts.len() {
        let m_norm = norm64(&pts[t]);
        let a_norm = mat8_frob(&analog_states[t]);
        let top_rel = top.rank_mat(&states_8[t])[0];
        let cache = &caches_8[t - 1];
        let true_vec = mat8_to_vec64(&top.ops[top.id(traj_truth[t - 1])]);
        let in_vec = mat8_to_vec64(&cache.m_in);
        let cos_before = cosine64(&in_vec, &true_vec);
        let cos_after = cosine64(&pts[t], &true_vec);
        let gain = cos_after - cos_before;
        denoise_gains.push(gain);

        let best_star = cache
            .g_vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        let star_tag = if *best_star.1 > 0.01 {
            format!("S{:>2}(g={:.2})", best_star.0, best_star.1)
        } else {
            "熄火(g=0.00)".to_string()
        };

        if t + 1 < pts.len() {
            let mut v_prev = [0.0; D];
            let mut v_next = [0.0; D];
            let mut accel = [0.0; D];
            for i in 0..D {
                v_prev[i] = pts[t][i] - pts[t - 1][i];
                v_next[i] = pts[t + 1][i] - pts[t][i];
                accel[i] = v_next[i] - v_prev[i];
            }
            let c_turn = cosine64(&v_prev, &v_next).clamp(-1.0, 1.0);
            let deg = c_turn.acos().to_degrees();
            turn_angles.push(deg);

            // De-biased tangential check: remove radial `pts[t]` direction from BOTH `accel` and next star!
            let mut u_rad = [0.0; D];
            let pn = norm64(&pts[t]).max(1e-12);
            for i in 0..D {
                u_rad[i] = pts[t][i] / pn;
            }
            let acc_perp = project_perp(&accel, &u_rad);
            let next_cache = &caches_8[t];
            let next_best = next_cache
                .g_vals
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();
            let tang_str = if *next_best.1 > 0.01 {
                let s_next_vec = mat8_to_vec64(&rocket.stars[next_best.0]);
                let s_perp = project_perp(&s_next_vec, &u_rad);
                let align = cosine64(&acc_perp, &s_perp);
                let r_vec = rand_probe_rng.vec64(1.0);
                let r_perp = project_perp(&r_vec, &u_rad);
                let rand_align = cosine64(&acc_perp, &r_perp);
                tang_star_aligns.push(align);
                tang_rand_aligns.push(rand_align);
                format!("{:+.3} (随机基线{:+.3})", align, rand_align)
            } else {
                "N/A(下跳未点火)".to_string()
            };

            println!(
                "    步{:>2}(+`{}`): 状态≈{}({:.2}) | 模长(火箭={:.2} vs 无助推={:.2}) | 火箭{} | 纠偏Δcos={:+.3} | 转角={:>5.1}° | 去偏置切向引力={}",
                t,
                traj_chain[t - 1],
                top.rel_names[top_rel.0],
                top_rel.1,
                m_norm,
                a_norm,
                star_tag,
                gain,
                deg,
                tang_str
            );
        } else {
            println!(
                "    步{:>2}(+`{}`): 终点≈{}({:.2}) | 模长(火箭={:.2} vs 无助推={:.2}) | 火箭{} | 纠偏Δcos={:+.3}",
                t,
                traj_chain[t - 1],
                top.rel_names[top_rel.0],
                top_rel.1,
                m_norm,
                a_norm,
                star_tag,
                gain
            );
        }
    }

    // 2D PCA projection of the 8-hop trajectory + ASCII orbit visualization!
    let mean_pt = {
        let mut m = [0.0; D];
        for p in &pts {
            for i in 0..D {
                m[i] += p[i] / pts.len() as f64;
            }
        }
        m
    };
    let centered: Vec<Vec64> = pts
        .iter()
        .map(|p| {
            let mut c = [0.0; D];
            for i in 0..D {
                c[i] = p[i] - mean_pt[i];
            }
            c
        })
        .collect();
    let power_pc = |data: &[Vec64], ortho: Option<&Vec64>, seed_v: u64| -> Vec64 {
        let mut r = Rng64::new(seed_v);
        let mut v = r.vec64(1.0);
        for _ in 0..40 {
            let mut next = [0.0; D];
            for row in data {
                let proj = dot64(row, &v);
                for i in 0..D {
                    next[i] += proj * row[i];
                }
            }
            if let Some(o) = ortho {
                let ov = dot64(&next, o);
                for i in 0..D {
                    next[i] -= ov * o[i];
                }
            }
            let n = norm64(&next).max(1e-12);
            for i in 0..D {
                v[i] = next[i] / n;
            }
        }
        v
    };
    let pc1 = power_pc(&centered, None, 101);
    let pc2 = power_pc(&centered, Some(&pc1), 202);
    let mut tot_var = 0.0;
    let mut var12 = 0.0;
    let mut coords_2d = Vec::new();
    println!("\n  [8跳轨道 2D 主平面投影坐标 (PC1, PC2)]");
    for (t, c) in centered.iter().enumerate() {
        let x = dot64(c, &pc1);
        let y = dot64(c, &pc2);
        tot_var += dot64(c, c);
        var12 += x * x + y * y;
        coords_2d.push((x, y));
        let lbl = if t == 0 {
            "起点I".to_string()
        } else {
            let r = top.rank_mat(&states_8[t])[0].0;
            format!("步{}({})", t, top.rel_names[r])
        };
        println!("    {:<12}: (x={:+.3}, y={:+.3})", lbl, x, y);
    }

    // Compact 25x13 ASCII scatter plot of the 2D projected orbit (0..8 = trajectory hops, * = active stars)
    let w_grid = 37usize;
    let h_grid = 13usize;
    let mut grid = vec![vec!['.'; w_grid]; h_grid];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &coords_2d {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let sx = (max_x - min_x).max(1e-6);
    let sy = (max_y - min_y).max(1e-6);
    let to_cell = |x: f64, y: f64| -> (usize, usize) {
        let cx = (((x - min_x) / sx) * (w_grid - 1) as f64)
            .round()
            .clamp(0.0, (w_grid - 1) as f64) as usize;
        let cy = (((max_y - y) / sy) * (h_grid - 1) as f64)
            .round()
            .clamp(0.0, (h_grid - 1) as f64) as usize;
        (cx, cy)
    };
    // Plot elected stars first as '*'
    for k in 0..num_candidate_stars {
        if star_fire_counts[k] >= 2 {
            let sv = mat8_to_vec64(&rocket.stars[k]);
            let mut sc = [0.0; D];
            for i in 0..D {
                sc[i] = sv[i] - mean_pt[i];
            }
            let (cx, cy) = to_cell(dot64(&sc, &pc1), dot64(&sc, &pc2));
            grid[cy][cx] = '*';
        }
    }
    // Plot hops 0..8
    for (t, &(x, y)) in coords_2d.iter().enumerate() {
        let (cx, cy) = to_cell(x, y);
        grid[cy][cx] = char::from_digit(t as u32, 10).unwrap_or('X');
    }
    println!("\n  [8跳轨道 2D 俯视图: 0=起点I, 1..8=第1..8跳状态, *=自涌现恒星]");
    for row in &grid {
        let line: String = row.iter().collect();
        println!("    |{}|", line);
    }

    let avg_turn = turn_angles.iter().sum::<f64>() / turn_angles.len().max(1) as f64;
    let avg_gain = denoise_gains.iter().sum::<f64>() / denoise_gains.len().max(1) as f64;
    let avg_tang_star = if tang_star_aligns.is_empty() {
        0.0
    } else {
        tang_star_aligns.iter().sum::<f64>() / tang_star_aligns.len() as f64
    };
    let avg_tang_rand = if tang_rand_aligns.is_empty() {
        0.0
    } else {
        tang_rand_aligns.iter().sum::<f64>() / tang_rand_aligns.len() as f64
    };
    println!(
        "  [轨道几何总结] 前2主成分方差={:.1}% | 平均转角={:.1}° | 恒星纠偏均增益Δcos={:+.4} | 去偏置切向引力对齐={:+.3} (随机基线={:+.3})",
        100.0 * var12 / tot_var.max(1e-12),
        avg_turn,
        avg_gain,
        avg_tang_star,
        avg_tang_rand
    );

    assert!(
        elected_stars >= 4,
        "Self-supervised star election should crystallize >= 4 active stars (got {})",
        elected_stars
    );
    assert!(
        st_noise_top.1 < 0.05 && mat8_frob(&st_noise_final) < 0.05,
        "Star Rocket-Pack must extinguish 4-hop garbage noise, unlike LayerNorm!"
    );
    assert!(
        st_ok >= 7,
        "Star Rocket-Pack should solve >= 7/8 unseen 6/8-hop NL chains (got {})",
        st_ok
    );
}
