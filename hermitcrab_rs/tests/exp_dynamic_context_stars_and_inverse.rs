//! Isolated Research Experiment:
//!   1. Context-Conditioned Dynamic Star Field ("不是某个词永远是恒星，而是在当前上下文下属它关系交织最多!")
//!      - ZERO permanent global stars! Every learned relation `O_r` starts equal across multiple domains
//!        living in the SAME 64D (`8x8`) space (Domain 1: Kinship; Domain 2: Han-Chu Military & Politics).
//!      - Given a live context `C`, each relation's contextual gravitational mass `w_r(C)` is computed
//!        purely from 2-round algebraic intersection resonance (ReLU² closed-loop degree, zero Softmax,
//!        zero averaging dilution, zero domain tags).
//!   2. Unified Active/Passive & Forward/Reverse via Closed-Loop Retraction (`O_r · M = M_己` or `M · O_r = M_己`)
//!      - ZERO explicit `+1/-1` polarity bit! ZERO hardcoded `"被" = -1` rules!
//!      - Uses a learned idempotent Self-Return operator `M_己` (not rigid full-rank `I_8`), so
//!        many-to-one projections (`父·兄=父`, `统帅·同袍=统帅`) coexist with exact reverse loops
//!        (`父·子=己`, `统帅·麾下=己`, `受封·封赏=己`, `妻·夫=己`) with ZERO algebraic contradiction!
//!   3. Round-Trip Forward/Reverse Trajectory Geometry ("同一条曲线的正走与倒走").

use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

const S: usize = 8;
const D: usize = S * S; // 64
const RADIAL_CAP: f64 = 8.0;
const B1_CEIL: f64 = -0.05;
const SUPPRESS_EPS: f64 = 0.25;
const TARGET_NORM: f64 = 2.2;

// Dynamic Contextual Star Rocket physics (ZERO free energy: soft_cap <= 1.0, alpha < 1.0!)
const CTX_TAU: f64 = 0.55; // Strict ReLU² resonance threshold (rejects stray undefined-product grazes!)
const CTX_MASS_FLOOR: f64 = 0.05; // Minimum intertwining mass required to condense into a Star
const CTX_GAMMA: f64 = 2.8; // Mass saturation gain `w_r(C) = tanh(gamma * ReLU(mass_r - floor))`
const ROCKET_TAU: f64 = 0.32; // Strict ReLU² ignition barrier at each reasoning hop
const ROCKET_ALPHA: f64 = 0.62; // Inertial coasting (< 1.0 => strictly decays without active stars!)
const ROCKET_BETA: f64 = 3.2; // Gravitational rocket thrust gain
const ROCKET_RMAX: f64 = 3.0; // Strictly non-amplifying radial cap

type Mat8 = [[f64; S]; S];
type Vec64 = [f64; D];

// ============================================================================
// Deterministic PRNG & 8x8 / 64D Linear Algebra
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
    let inv = 1.0 / denom;
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] * inv;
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

/// Strictly non-amplifying radial cap: `y = x / sqrt(1 + ||x||^2 / R_max^2)`.
/// Scale factor is ALWAYS `<= 1.0`: prevents blow-up, NEVER grants free energy to weak signals or noise.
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

// ============================================================================
// Dynamic Context-Conditioned Star Field ("在某上下文下，属它关系交织最多!")
// ============================================================================
struct DynamicStarField {
    /// Contextual gravitational mass `w_r(C) in [0, 1)` for every operator `O_r` in the library.
    /// Zero for unrelated domains, peripheral relations, or garbage contexts!
    masses: Vec<f64>,
    /// Raw intertwining score `a_r^(2)` before saturation (for transparent inspection).
    raw_intertwine: Vec<f64>,
}

struct DynamicRocketCache {
    m_in: Mat8,
    u_in: Mat8,
    d_in: f64,
    u_ops: Vec<Mat8>,
    d_ops: Vec<f64>,
    r_vals: Vec<f64>, // <u_in, u_op_r> - tau
    g_vals: Vec<f64>, // ReLU²(r_r)
    x_raw: Mat8,      // alpha * m_in + beta * sum_r w_r(C) * g_r * O_r
    d_cap: f64,
    m_out: Mat8,
}

/// Deduplicate identical clause operators in a context so repeating the same sentence 10,000x
/// cannot artificially inflate intertwining mass (respects the 1x == 10,000x iron rule!).
fn deduplicate_context_clauses(clauses: &[Mat8]) -> Vec<Mat8> {
    let mut uniq: Vec<Mat8> = Vec::new();
    for m in clauses {
        let nm = mat8_frob(m);
        if nm < 1e-6 {
            continue;
        }
        let vm = mat8_to_vec64(m);
        let is_dup = uniq.iter().any(|u| {
            let vu = mat8_to_vec64(u);
            cosine64(&vm, &vu) > 0.985 && (mat8_frob(u) - nm).abs() < 0.20 * nm.max(1.0)
        });
        if !is_dup {
            uniq.push(*m);
        }
    }
    uniq
}

/// Compute LIVE contextual gravitational masses `w_r(C)` purely from algebraic intertwining!
/// - NO permanent stars, NO domain IDs, NO Softmax, NO averaging dilution.
/// - Round 1: direct active clauses `U_C` + 2-hop intersections `A · B` (`A, B in U_C`).
/// - Round 2: hub intertwining expansion `A · O_h` for Round-1 waking hubs `O_h`,
///            so multi-hop hub cliques (`父/母/伯父/舅父` vs `统帅/盟友/劲敌/友帅/敌帅` vs
///            `受封/封赏/友主/敌主`) self-crystallize strictly inside the active context!
fn elect_context_stars(ops: &[Mat8], context_clauses: &[Mat8]) -> DynamicStarField {
    let n_rels = ops.len();
    let u_ops: Vec<Mat8> = ops.iter().map(|m| suppress_mat8(m).0).collect();
    let uniq = deduplicate_context_clauses(context_clauses);

    // Round 1: 1-hop direct presence + 2-hop pairwise intersections among distinct context clauses
    let mut a1 = vec![0.0f64; n_rels];
    let mut probe_cloud = Vec::with_capacity(uniq.len() + uniq.len() * uniq.len());
    for m in &uniq {
        probe_cloud.push((1.0f64, *m));
    }
    for a in &uniq {
        for b in &uniq {
            probe_cloud.push((1.0f64, mat8_mul(a, b)));
        }
    }
    for (wt, p) in &probe_cloud {
        let (up, _) = suppress_mat8(p);
        for r in 0..n_rels {
            let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
            if c > 0.0 {
                a1[r] += wt * c * c;
            }
        }
    }

    // Round 2: closed-loop hub intertwining (`A · O_h` for waking hubs `O_h` and active clauses `A`)
    let mut a2 = a1.clone();
    for h in 0..n_rels {
        if a1[h] <= 0.03 {
            continue;
        }
        let hub_wt = a1[h].min(1.0);
        for a in &uniq {
            let prod = mat8_mul(a, &ops[h]);
            let (up, _) = suppress_mat8(&prod);
            for r in 0..n_rels {
                let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
                if c > 0.0 {
                    a2[r] += hub_wt * c * c;
                }
            }
        }
    }

    let masses: Vec<f64> = a2
        .iter()
        .map(|&v| {
            let excess = (v - CTX_MASS_FLOOR).max(0.0);
            (CTX_GAMMA * excess).tanh()
        })
        .collect();
    DynamicStarField {
        masses,
        raw_intertwine: a2,
    }
}

fn dynamic_rocket_step(ops: &[Mat8], masses: &[f64], m_in: &Mat8) -> DynamicRocketCache {
    let (u_in, d_in) = suppress_mat8(m_in);
    let n_rels = ops.len();
    let mut u_ops = Vec::with_capacity(n_rels);
    let mut d_ops = Vec::with_capacity(n_rels);
    let mut r_vals = Vec::with_capacity(n_rels);
    let mut g_vals = Vec::with_capacity(n_rels);

    let mut x_raw = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            x_raw[i][j] = ROCKET_ALPHA * m_in[i][j];
        }
    }

    for k in 0..n_rels {
        let (uk, dk) = suppress_mat8(&ops[k]);
        let c = mat8_inner(&u_in, &uk);
        let r = c - ROCKET_TAU;
        let g = if r > 0.0 { r * r } else { 0.0 };
        let w = masses[k];
        if w > 0.0 && g > 0.0 {
            let thrust = ROCKET_BETA * w * g;
            for i in 0..S {
                for j in 0..S {
                    x_raw[i][j] += thrust * ops[k][i][j];
                }
            }
        }
        u_ops.push(uk);
        d_ops.push(dk);
        r_vals.push(r);
        g_vals.push(g);
    }

    let (m_out, d_cap) = soft_cap_mat8(&x_raw, ROCKET_RMAX);
    DynamicRocketCache {
        m_in: *m_in,
        u_in,
        d_in,
        u_ops,
        d_ops,
        r_vals,
        g_vals,
        x_raw,
        d_cap,
        m_out,
    }
}

/// Exact analytical backward through one Dynamic Contextual Star Rocket step
/// (returns `dL/dm_in` and accumulates `dL/d_masses` and `dL/d_ops`).
fn dynamic_rocket_step_backward(
    ops: &[Mat8],
    masses: &[f64],
    cache: &DynamicRocketCache,
    g_out: &Mat8,
    d_masses: &mut [f64],
    d_ops: &mut [Mat8],
) -> Mat8 {
    let g_x = soft_cap_mat8_backward(&cache.x_raw, cache.d_cap, ROCKET_RMAX, g_out);
    let mut g_in = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            g_in[i][j] = ROCKET_ALPHA * g_x[i][j];
        }
    }

    let mut g_u_in = [[0.0; S]; S];
    for k in 0..ops.len() {
        let r = cache.r_vals[k];
        let w = masses[k];
        if r <= 0.0 {
            continue;
        }
        let g = cache.g_vals[k];
        let gx_dot_ok = mat8_inner(&g_x, &ops[k]);
        // Gradient w.r.t. dynamic contextual mass `w_k(C)`
        d_masses[k] += ROCKET_BETA * g * gx_dot_ok;
        if w <= 0.0 {
            continue;
        }
        // Direct thrust gradient w.r.t. `O_k`
        let thrust = ROCKET_BETA * w * g;
        for i in 0..S {
            for j in 0..S {
                d_ops[k][i][j] += thrust * g_x[i][j];
            }
        }
        // Gate gradient: `d(g_k) = beta * w_k * <g_x, O_k>`, `d(c_k) = 2 * r_k * d(g_k)`
        let d_ck = 2.0 * r * ROCKET_BETA * w * gx_dot_ok;
        let mut g_uk = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                g_u_in[i][j] += d_ck * cache.u_ops[k][i][j];
                g_uk[i][j] = d_ck * cache.u_in[i][j];
            }
        }
        let do_gate = suppress_mat8_backward(&ops[k], cache.d_ops[k], &g_uk);
        for i in 0..S {
            for j in 0..S {
                d_ops[k][i][j] += do_gate[i][j];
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

fn forward_dynamic_chain(
    ops: &[Mat8],
    masses: &[f64],
    step_mats: &[Mat8],
) -> (Vec<Mat8>, Vec<DynamicRocketCache>) {
    let mut states = Vec::with_capacity(step_mats.len() + 1);
    let mut caches = Vec::with_capacity(step_mats.len());
    let mut cur = mat8_eye();
    states.push(cur);
    for m_step in step_mats {
        let m_in = mat8_mul(m_step, &cur);
        let cache = dynamic_rocket_step(ops, masses, &m_in);
        cur = cache.m_out;
        states.push(cur);
        caches.push(cache);
    }
    (states, caches)
}

// ============================================================================
// Hippocampus Lexicon + Entity Graph + Bottom 64x64 Encoder + Top 8x8 Algebra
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

    /// Extract ordered entity appearances in a clause: returns `(first_entity, second_entity)` in text order.
    fn extract_clause_entities<'a>(clause: &str, entities: &[&'a str]) -> Option<(&'a str, &'a str)> {
        let mut hits: Vec<(usize, &'a str)> = Vec::new();
        for &e in entities {
            if let Some(pos) = clause.find(e) {
                hits.push((pos, e));
            }
        }
        hits.sort_by_key(|x| x.0);
        if hits.len() >= 2 {
            Some((hits[0].1, hits[1].1))
        } else {
            None
        }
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
    fn forward(
        &self,
        toks: &[Option<usize>],
    ) -> (
        Vec<Vec64>,
        Vec<Vec64>,
        Vec<Vec64>,
        Vec<Vec64>,
        Vec64,
        f64,
        f64,
        Vec64,
        Vec64,
    ) {
        let n = toks.len();
        let mut xs = Vec::with_capacity(n);
        for &opt in toks {
            xs.push(
                opt.and_then(|id| self.embeddings.get(id).copied())
                    .unwrap_or([0.0; D]),
            );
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

    fn train_to_mats(
        &mut self,
        samples: &[(Vec<Option<usize>>, Option<Mat8>)],
        steps: usize,
        lr: f64,
    ) {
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
                    gn2 += d_ws[i][j].powi(2)
                        + d_wl[i][j].powi(2)
                        + d_wr[i][j].powi(2)
                        + d_m2[i][j].powi(2);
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
    fn score_against(&self, m: &Mat8, target_id: usize) -> f64 {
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
        let (ks, _) = suppress_mat8(&self.ops[target_id]);
        let kv = mat8_to_vec64(&ks);
        let mut k = [0.0; D];
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += self.w_k[i][j] * kv[j];
            }
            k[i] = s;
        }
        dot64(&q, &k)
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

    /// Unified Reverse / Active-Passive Solver (ZERO explicit `+1/-1` polarity bit!):
    /// Finds the operator `O_r` that closes the loop back to learned Self-Return `M_己`:
    ///   `max( QK(O_r · M_edge, M_己), QK(M_edge · O_r, M_己) )`
    /// Works identically for 1-to-1 inverses (`封赏↔受封`, `妻↔夫`) AND many-to-one
    /// retractions (`父↔子`, `统帅↔麾下`)!
    fn solve_closed_loop_reverse(&self, m_edge: &Mat8, self_id: usize) -> (usize, f64, Mat8) {
        let mut best_id = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        for r in 0..self.ops.len() {
            if r == self_id {
                continue;
            }
            let left_loop = mat8_mul(&self.ops[r], m_edge);
            let right_loop = mat8_mul(m_edge, &self.ops[r]);
            let sc = self
                .score_against(&left_loop, self_id)
                .max(self.score_against(&right_loop, self_id));
            if sc > best_sc {
                best_sc = sc;
                best_id = r;
            }
        }
        (best_id, best_sc, self.ops[best_id])
    }

    fn train_2hop(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) -> f64 {
        let n_rels = self.ops.len();
        let mut last_loss = 0.0;
        for _ in 0..steps {
            let mut d_ops = vec![[[0.0; S]; S]; n_rels];
            let mut d_wq = [[0.0; D]; D];
            let mut d_wk = [[0.0; D]; D];
            let mut total_loss = 0.0;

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
                        total_loss += 0.5 * e * e;
                        for i in 0..D {
                            d_q[i] += e * k_vecs[cand][i];
                            d_k_vecs[cand][i] += e * q[i];
                        }
                    } else if sc > 0.05 {
                        let e = sc - 0.05;
                        total_loss += 0.5 * e * e;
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
                        total_loss += 0.5 * 0.14 * diff * diff;
                        d_m_raw[i][j] += 0.14 * diff;
                        d_ops[*target][i][j] -= 0.14 * diff;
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
            last_loss = total_loss;
        }
        last_loss
    }
}

// ============================================================================
// Exp-D0: Analytical Gradient Check for Dynamic Context-Star Rocket BPTT
// ============================================================================
#[test]
fn exp_d0_dynamic_star_rocket_bptt_gradient_check() {
    let mut rng = Rng64::new(20261260);
    let mut ops: Vec<Mat8> = (0..6).map(|_| rng.mat8(TARGET_NORM)).collect();
    let step_mats = vec![rng.mat8(1.8), rng.mat8(1.7), rng.mat8(1.9)];
    let masses = vec![0.0, 0.85, 0.0, 0.72, 0.40, 0.0];

    // Place ops[1] and ops[3] near intermediate states so multiple weighted dynamic stars ignite!
    let (pre_states, _) = forward_dynamic_chain(&ops, &masses, &step_mats);
    ops[1] = pre_states[1];
    ops[3] = pre_states[2];

    let target = rng.mat8(2.0);
    let eval_and_grad = |cur_ops: &[Mat8], cur_masses: &[f64], cur_steps: &[Mat8]| {
        let (states, caches) = forward_dynamic_chain(cur_ops, cur_masses, cur_steps);
        let m_end = states[cur_steps.len()];
        let mut loss = 0.0;
        let mut g_state = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                let d = m_end[i][j] - target[i][j];
                loss += 0.5 * d * d;
                g_state[i][j] = d;
            }
        }
        let mut d_masses = vec![0.0; cur_masses.len()];
        let mut d_ops = vec![[[0.0; S]; S]; cur_ops.len()];
        let mut d_steps = vec![[[0.0; S]; S]; cur_steps.len()];
        for t in (0..cur_steps.len()).rev() {
            let g_in = dynamic_rocket_step_backward(
                cur_ops,
                cur_masses,
                &caches[t],
                &g_state,
                &mut d_masses,
                &mut d_ops,
            );
            let dm = mat8_mul_bt(&g_in, &states[t]);
            for i in 0..S {
                for j in 0..S {
                    d_steps[t][i][j] += dm[i][j];
                }
            }
            g_state = mat8_at_mul(&cur_steps[t], &g_in);
        }
        (loss, d_masses, d_ops, d_steps)
    };

    let (base_loss, d_masses, d_ops, d_steps) = eval_and_grad(&ops, &masses, &step_mats);
    let m_gnorm = d_masses.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(m_gnorm > 0.05, "mass gradients must be active (got {})", m_gnorm);

    let eps = 1e-6;
    let mut max_err = 0.0f64;

    // 1. Check gradients w.r.t. dynamic contextual masses `w_r(C)`
    let mut m_mut = masses.clone();
    for k in 0..masses.len() {
        let orig = m_mut[k];
        m_mut[k] = orig + eps;
        let lp = eval_and_grad(&ops, &m_mut, &step_mats).0;
        m_mut[k] = orig - eps;
        let lm = eval_and_grad(&ops, &m_mut, &step_mats).0;
        m_mut[k] = orig;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_masses[k]).abs());
    }
    // 2. Check gradients w.r.t. operator matrices `O_k`
    let mut o_mut = ops.clone();
    for &k in &[1usize, 3, 4] {
        for &(i, j) in &[(0, 1), (4, 5), (7, 2)] {
            let orig = o_mut[k][i][j];
            o_mut[k][i][j] = orig + eps;
            let lp = eval_and_grad(&o_mut, &masses, &step_mats).0;
            o_mut[k][i][j] = orig - eps;
            let lm = eval_and_grad(&o_mut, &masses, &step_mats).0;
            o_mut[k][i][j] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_ops[k][i][j]).abs());
        }
    }
    // 3. Check gradients w.r.t. step inputs across all 3 hops
    let mut s_mut = step_mats.clone();
    for t in 0..3 {
        for &(i, j) in &[(2, 3), (6, 7)] {
            let orig = s_mut[t][i][j];
            s_mut[t][i][j] = orig + eps;
            let lp = eval_and_grad(&ops, &masses, &s_mut).0;
            s_mut[t][i][j] = orig - eps;
            let lm = eval_and_grad(&ops, &masses, &s_mut).0;
            s_mut[t][i][j] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - d_steps[t][i][j]).abs());
        }
    }

    println!(
        "[Exp-D0] 语境动态恒星火箭 3跳 BPTT 梯度校验: base_loss={:.4} mass_gnorm={:.4} max_err={:.3e}",
        base_loss, m_gnorm, max_err
    );
    assert!(max_err < 1e-6, "Dynamic star BPTT gradient mismatch: {}", max_err);
}

// ============================================================================
// Exp-D1, D2, D3, D4: Multi-Domain Context-Switched Stars + Unified Inverse Loop + Round-Trip Orbit!
// ============================================================================
#[test]
fn exp_d1_d2_d3_d4_dynamic_context_stars_and_inverse_closed_loop() {
    println!("\n##########################################################################");
    println!("#  [实验 D1/D2/D3/D4] 语境动态恒星 + 互逆闭环主被动统一 + 往返轨道几何  #");
    println!("##########################################################################");

    // ------------------------------------------------------------------------
    // Step 1: ONE shared 64D (8x8) Operator Space holding TWO completely distinct domains
    //   Domain 1 (宗族家谱): 父, 母, 子, 兄, 弟, 妻, 夫, 同胞, 伯父, 叔父, 舅父, 伯母, 叔母, 舅母, 祖父, 外祖父
    //   Domain 2 (楚汉军政): 统帅, 麾下, 同袍, 封赏, 受封, 盟友, 劲敌, 友帅, 敌帅, 友主, 敌主
    //   Shared Closed-Loop Return: 己 (learned idempotent self-return, ZERO full-rank I_8 contradiction!)
    // ------------------------------------------------------------------------
    let mut top = TopAlgebra::new(20261270);
    let kinship_rels = [
        "父", "母", "子", "兄", "弟", "妻", "夫", "同胞", "伯父", "叔父", "舅父", "伯母", "叔母",
        "舅母", "祖父", "外祖父",
    ];
    let military_rels = [
        "统帅", "麾下", "同袍", "封赏", "受封", "盟友", "劲敌", "友帅", "敌帅", "友主", "敌主",
        "同朝", "部从",
    ];
    let self_id = top.intern("己");
    for n in &kinship_rels {
        top.intern(n);
    }
    for n in &military_rels {
        top.intern(n);
    }
    let id = |s: &str| top.id(s);

    let rules_2hop: Vec<(Vec<usize>, usize)> = vec![
        // --- Universal Self-Return idempotence & neutrality (`己`) ---
        (vec![id("己"), id("己")], id("己")),
        (vec![id("己"), id("父")], id("父")),
        (vec![id("己"), id("母")], id("母")),
        (vec![id("己"), id("兄")], id("兄")),
        (vec![id("己"), id("弟")], id("弟")),
        (vec![id("己"), id("妻")], id("妻")),
        (vec![id("己"), id("夫")], id("夫")),
        (vec![id("己"), id("子")], id("子")),
        (vec![id("己"), id("统帅")], id("统帅")),
        (vec![id("己"), id("麾下")], id("麾下")),
        (vec![id("己"), id("封赏")], id("封赏")),
        (vec![id("己"), id("受封")], id("受封")),
        (vec![id("己"), id("盟友")], id("盟友")),
        (vec![id("己"), id("劲敌")], id("劲敌")),
        // --- Domain 1: Kinship Algebra + Closed-Loop Reverse Pairs (`父↔子`, `妻↔夫`) ---
        (vec![id("子"), id("父")], id("己")), // son's father = self (`M_父 · M_子 = M_己`)
        (vec![id("父"), id("子")], id("同胞")), // father's son = sibling (`M_子 · M_父 = M_同胞`, non-commutative!)
        (vec![id("同胞"), id("父")], id("父")), // sibling's father = father
        (vec![id("子"), id("母")], id("妻")), // son's mother = wife (`M_母 · M_子 = M_妻`)
        (vec![id("妻"), id("夫")], id("己")), // wife's husband = self
        (vec![id("夫"), id("妻")], id("己")), // husband's wife = self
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
        // --- Domain 2: Han-Chu Military & Active/Passive Enfeoffment (`统帅↔麾下`, `封赏↔受封`) ---
        (vec![id("麾下"), id("统帅")], id("己")), // subordinate's commander = self (`M_统帅 · M_麾下 = M_己`)
        (vec![id("统帅"), id("麾下")], id("同袍")), // commander's subordinate = comrade
        (vec![id("同袍"), id("同袍")], id("同袍")),
        (vec![id("同袍"), id("统帅")], id("统帅")),
        (vec![id("封赏"), id("受封")], id("己")), // active -> passive closed loop!
        (vec![id("受封"), id("封赏")], id("己")), // passive -> active closed loop!
        (vec![id("盟友"), id("盟友")], id("盟友")),
        (vec![id("盟友"), id("劲敌")], id("劲敌")),
        (vec![id("劲敌"), id("盟友")], id("劲敌")),
        (vec![id("劲敌"), id("劲敌")], id("盟友")), // enemy's enemy = ally!
        (vec![id("统帅"), id("盟友")], id("友帅")),
        (vec![id("统帅"), id("劲敌")], id("敌帅")),
        (vec![id("友帅"), id("盟友")], id("友帅")),
        (vec![id("友帅"), id("劲敌")], id("敌帅")),
        (vec![id("敌帅"), id("盟友")], id("敌帅")),
        (vec![id("敌帅"), id("劲敌")], id("友帅")),
        (vec![id("受封"), id("盟友")], id("友主")),
        (vec![id("受封"), id("劲敌")], id("敌主")),
        (vec![id("友主"), id("盟友")], id("友主")),
        (vec![id("友主"), id("劲敌")], id("敌主")),
        (vec![id("敌主"), id("盟友")], id("敌主")),
        (vec![id("敌主"), id("劲敌")], id("友主")),
        // Nested Han-Chu active/passive + command round-trip closure (`受封 -> 麾下 -> 封赏 -> 受封 -> 统帅 -> 封赏 = 己`):
        (vec![id("受封"), id("麾下")], id("同朝")),
        (vec![id("同朝"), id("统帅")], id("受封")),
        (vec![id("同朝"), id("封赏")], id("部从")),
        (vec![id("部从"), id("受封")], id("同朝")),
    ];

    let t_alg = Instant::now();
    let alg_loss = top.train_2hop(&rules_2hop, 3000, 0.055);
    let id = |s: &str| top.id(s);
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
        "\n[初始化] 单一64D空间容纳双领域({}个关系, {}条2跳代数) | 训练 {:.1}ms | loss={:.4} | 纯净2跳={}/{}",
        top.ops.len(),
        rules_2hop.len(),
        t_alg.elapsed().as_secs_f64() * 1000.0,
        alg_loss,
        clean_2hop_ok,
        rules_2hop.len()
    );
    assert_eq!(clean_2hop_ok, rules_2hop.len(), "All 2-hop rules across both domains must converge!");

    // ------------------------------------------------------------------------
    // Step 2: Bottom 64x64 Natural-Language Encoder (trains raw Chinese clauses for BOTH domains!)
    //   ZERO hardcoded active/passive rules (`被` is just an ordinary word embedding in L_t/R_t!).
    // ------------------------------------------------------------------------
    let mut hippo = MiniHippo::new();
    for w in &[
        "甲", "乙", "丙", "丁", "是", "的", "其实", "正是", "亲", "父亲", "爸爸", "哥哥", "弟弟",
        "妻子", "夫人", "母亲", "妈妈", "丈夫", "儿子", "孩儿", "被", "了", "封赏", "册封", "统帅",
        "主帅", "麾下", "部将", "同袍", "战友", "盟友", "友军", "劲敌", "死敌", "老王", "买",
        "马", "呢", "呀",
    ] {
        hippo.intern(w);
    }

    let nl_train: Vec<(&str, Option<&str>)> = vec![
        // Domain 1: Kinship (also mix seen & unseen entity names for entity-invariance!)
        ("甲是乙的父亲", Some("父")),
        ("戊是己的父亲", Some("父")),
        ("丙其实是丁的爸爸", Some("父")),
        ("庚其实是辛的爸爸", Some("父")),
        ("甲是乙的母亲", Some("母")),
        ("丙其实是丁的妈妈", Some("母")),
        ("戊其实是己的妈妈", Some("母")),
        ("甲是乙的儿子", Some("子")),
        ("戊是己的儿子", Some("子")),
        ("丙其实是丁的孩儿", Some("子")),
        ("庚其实是辛的孩儿", Some("子")),
        ("甲是乙的哥哥", Some("兄")),
        ("戊是己的哥哥", Some("兄")),
        ("丙正是丁的亲哥哥", Some("兄")),
        ("庚正是辛的亲哥哥", Some("兄")),
        ("甲是乙的弟弟", Some("弟")),
        ("丙其实是丁的弟弟", Some("弟")),
        ("戊其实是己的弟弟", Some("弟")),
        ("甲是乙的妻子", Some("妻")),
        ("戊是己的妻子", Some("妻")),
        ("丙正是丁的夫人", Some("妻")),
        ("庚正是辛的夫人", Some("妻")),
        ("甲是乙的丈夫", Some("夫")),
        ("戊是己的丈夫", Some("夫")),
        // Domain 2: Military & Active/Passive (Notice: ZERO explicit `+1/-1` polarity bit!)
        // Include both known names (甲/乙) and unseen entity names (戊/己/庚/辛) so the
        // 64x64 encoder cannot cheat by memorizing `甲/乙` embeddings!
        ("甲是乙的统帅", Some("统帅")),
        ("戊是己的统帅", Some("统帅")),
        ("丙正是丁的主帅", Some("统帅")),
        ("庚正是辛的主帅", Some("统帅")),
        ("甲是乙的麾下", Some("麾下")),
        ("戊其实是己的部将", Some("麾下")),
        ("丙其实是丁的部将", Some("麾下")),
        ("甲是乙的同袍", Some("同袍")),
        ("戊正是己的战友", Some("同袍")),
        ("丙正是丁的战友", Some("同袍")),
        ("甲封赏了乙", Some("封赏")),
        ("戊封赏了己", Some("封赏")),
        ("丙册封了丁", Some("封赏")),
        ("庚册封了辛", Some("封赏")),
        ("甲被乙封赏", Some("受封")),
        ("戊被己封赏", Some("受封")),
        ("丙被丁册封", Some("受封")),
        ("庚被辛册封", Some("受封")),
        ("甲是乙的盟友", Some("盟友")),
        ("戊正是己的友军", Some("盟友")),
        ("丙正是丁的友军", Some("盟友")),
        ("甲是乙的劲敌", Some("劲敌")),
        ("戊其实是己的死敌", Some("劲敌")),
        ("丙其实是丁的死敌", Some("劲敌")),
        // Distractors & bare function words -> strict 0
        ("老王买马", None),
        ("甲是乙的", None),
        ("戊被己了", None),
        ("甲被乙了", None),
        ("其实正是呢", None),
    ];

    let train_oov = ["戊", "己", "庚", "辛"];
    let samples: Vec<(Vec<Option<usize>>, Option<Mat8>)> = nl_train
        .iter()
        .map(|(t, r)| (hippo.segment(t, &train_oov), r.map(|rn| top.ops[top.id(rn)])))
        .collect();
    let mut enc = BottomEncoder64::new(20261271);
    enc.ensure_vocab(hippo.id_to_word.len());
    enc.train_to_mats(&samples, 1800, 0.045);

    let oov = [
        "赵明", "钱刚", "孙强", "李丽", "周涛", "陈梅", "项羽", "彭越", "张良", "陈平", "周勃",
        "樊哙",
    ];
    let nl_phrase = |rel: &str, variant: usize| -> String {
        match (rel, variant % 2) {
            ("父", 0) => "钱刚其实是赵明的爸爸".to_string(),
            ("父", _) => "孙强是钱刚的父亲".to_string(),
            ("母", _) => "李丽其实是赵明的妈妈".to_string(),
            ("子", 0) => "赵明其实是钱刚的孩儿".to_string(),
            ("子", _) => "赵明是钱刚的儿子".to_string(),
            ("兄", 0) => "周涛正是孙强的亲哥哥".to_string(),
            ("兄", _) => "钱刚是赵明的哥哥".to_string(),
            ("弟", 0) => "钱刚其实是赵明的弟弟".to_string(),
            ("弟", _) => "周涛是孙强的弟弟".to_string(),
            ("妻", 0) => "李丽正是钱刚的夫人".to_string(),
            ("妻", _) => "陈梅是周涛的妻子".to_string(),
            ("夫", _) => "孙强是李丽的丈夫".to_string(),
            ("统帅", 0) => "项羽正是彭越的主帅".to_string(),
            ("统帅", _) => "项羽是彭越的统帅".to_string(),
            ("麾下", 0) => "周勃其实是彭越的部将".to_string(),
            ("麾下", _) => "周勃是彭越的麾下".to_string(),
            ("同袍", 0) => "樊哙正是周勃的战友".to_string(),
            ("同袍", _) => "樊哙是周勃的同袍".to_string(),
            ("封赏", 0) => "项羽封赏了彭越".to_string(),
            ("封赏", _) => "项羽册封了彭越".to_string(),
            ("受封", 0) => "彭越被项羽封赏".to_string(),
            ("受封", _) => "彭越被项羽册封".to_string(),
            ("盟友", 0) => "陈平正是张良的友军".to_string(),
            ("盟友", _) => "陈平是张良的盟友".to_string(),
            ("劲敌", 0) => "张良其实是项羽的死敌".to_string(),
            ("劲敌", _) => "张良是项羽的劲敌".to_string(),
            _ => "老王买马".to_string(),
        }
    };
    let encode_nl_chain = |rels: &[&str]| -> Vec<Mat8> {
        rels.iter()
            .enumerate()
            .map(|(idx, &r)| enc.encode_mat8(&hippo.segment(&nl_phrase(r, idx), &oov)))
            .collect()
    };

    // ========================================================================
    // Exp-D1: Dynamic Context-Switched Star Election ("不是永远恒星，而是当前上下文交织最多!")
    // ========================================================================
    println!("\n--- [Exp-D1 语境动态恒星切换验证: 同一64D大脑，零重训、零领域标签、随上下文实时换星!] ---");
    let contexts: Vec<(&str, Vec<&str>, &[&str], &[&str])> = vec![
        (
            "语境A: 宗族父系长链 (兄/父/妻/夫)",
            vec!["兄", "父", "妻", "夫", "兄"],
            &["父", "母", "伯父"],
            &["统帅", "受封", "劲敌", "盟友", "敌帅"],
        ),
        (
            "语境B: 楚汉统帅战局 (同袍/统帅/盟友/劲敌)",
            vec!["同袍", "统帅", "劲敌", "盟友", "劲敌"],
            &["统帅", "劲敌", "盟友", "敌帅", "友帅"],
            &["父", "母", "伯父", "舅父", "受封"],
        ),
        (
            "语境C: 楚汉主被动封赏 (封赏/受封/盟友/劲敌)",
            vec!["封赏", "受封", "劲敌", "盟友", "劲敌"],
            &["受封", "封赏", "劲敌", "盟友", "友主", "敌主"],
            &["父", "母", "伯父", "统帅", "同袍"],
        ),
        (
            "语境D1(同领域子语境): 纯父系 (兄/父)",
            vec!["兄", "父", "兄"],
            &["父", "兄", "伯父"],
            &["母", "舅父", "外祖父"],
        ),
        (
            "语境D2(同领域子语境): 纯母系 (母/兄)",
            vec!["母", "兄", "母"],
            &["母", "兄", "舅父"],
            &["父", "伯父", "祖父"],
        ),
        (
            "语境E: 无关胡编噪音 (`老王买马`x4)",
            vec!["老王买马", "老王买马", "老王买马", "老王买马"],
            &[],
            &["父", "母", "统帅", "劲敌", "受封"],
        ),
    ];

    for (title, chain, must_be_stars, must_be_dormant) in &contexts {
        let mats = encode_nl_chain(chain);
        let field = elect_context_stars(&top.ops, &mats);
        let mut ranked: Vec<(usize, f64, f64)> = (0..top.ops.len())
            .map(|r| (r, field.masses[r], field.raw_intertwine[r]))
            .filter(|x| x.1 > 0.05)
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let top_str: Vec<String> = ranked
            .iter()
            .take(7)
            .map(|&(r, w, raw)| format!("★{}({:.2},交织={:.2})", top.rel_names[r], w, raw))
            .collect();
        let dormant_max = must_be_dormant
            .iter()
            .map(|&name| field.masses[id(name)])
            .fold(0.0f64, f64::max);
        println!("  [{}]", title);
        println!(
            "    实时亮起恒星({}颗): {}",
            ranked.len(),
            if top_str.is_empty() {
                "无 (全宇宙彻底熄火!)".to_string()
            } else {
                top_str.join(" | ")
            }
        );
        println!(
            "    无关域/非本语境词最高恒星质量: {:.5} (检查集合={:?})",
            dormant_max, must_be_dormant
        );
        for &need in *must_be_stars {
            assert!(
                field.masses[id(need)] > 0.35,
                "[{}] expected `{}` to ignite dynamically (got mass={:.4})",
                title,
                need,
                field.masses[id(need)]
            );
        }
        assert!(
            dormant_max < 0.02,
            "[{}] expected dormant relations {:?} to stay off (<0.02), got {:.4}",
            title,
            must_be_dormant,
            dormant_max
        );
    }

    // ========================================================================
    // Exp-D2: Multi-Domain 6/8-Hop Survival Ablation (10 Unseen Long Chains!)
    //   Compare:
    //     (1) Unguided Analog
    //     (2) Stars OFF (alpha=0.62 damped — proves ZERO free energy!)
    //     (3) Static Kinship-Only Global Stars (proves static stars FAIL on new domains!)
    //     (4) Dynamic Context-Switched Star Rocket-Pack (solves BOTH domains + rejects noise!)
    // ========================================================================
    println!("\n--- [Exp-D2 双领域 6/8跳 超长链压力盲测 (宗族5条 + 楚汉军政5条 = 10条未见长链)] ---");
    let blind_10: Vec<(&str, Vec<&str>, &str)> = vec![
        // Domain 1: Kinship (5 unseen 6/8-hop chains)
        ("宗族6跳: 兄->兄->父->兄->兄->妻", vec!["兄", "兄", "父", "兄", "兄", "妻"], "伯母"),
        ("宗族6跳: 父->妻->夫->兄->兄->妻", vec!["父", "妻", "夫", "兄", "兄", "妻"], "伯母"),
        ("宗族6跳: 兄->父->妻->夫->妻->兄", vec!["兄", "父", "妻", "夫", "妻", "兄"], "舅父"),
        ("宗族8跳: 兄->兄->父->妻->夫->妻->兄->妻", vec!["兄", "兄", "父", "妻", "夫", "妻", "兄", "妻"], "舅母"),
        ("宗族6跳: 子->父->父->兄->兄->妻", vec!["子", "父", "父", "兄", "兄", "妻"], "伯母"),
        // Domain 2: Han-Chu Military & Active/Passive Enfeoffment (5 unseen 6/8-hop chains!)
        ("楚汉6跳: 同袍->同袍->统帅->劲敌->盟友->劲敌", vec!["同袍", "同袍", "统帅", "劲敌", "盟友", "劲敌"], "友帅"),
        ("楚汉6跳: 麾下->统帅->统帅->劲敌->劲敌->劲敌", vec!["麾下", "统帅", "统帅", "劲敌", "劲敌", "劲敌"], "敌帅"),
        ("楚汉8跳: 同袍->麾下->统帅->同袍->统帅->劲敌->盟友->劲敌", vec!["同袍", "麾下", "统帅", "同袍", "统帅", "劲敌", "盟友", "劲敌"], "友帅"),
        ("楚汉6跳: 封赏->受封->受封->劲敌->盟友->劲敌", vec!["封赏", "受封", "受封", "劲敌", "盟友", "劲敌"], "友主"),
        ("楚汉8跳: 受封->封赏->受封->劲敌->劲敌->盟友->劲敌->盟友", vec!["受封", "封赏", "受封", "劲敌", "劲敌", "盟友", "劲敌", "盟友"], "敌主"),
    ];

    // Static global stars baseline: ONLY Kinship stars frozen permanently (simulating static global star bank!)
    let mut static_kinship_masses = vec![0.0f64; top.ops.len()];
    for &kname in &["父", "母", "兄", "伯父", "舅父", "己"] {
        static_kinship_masses[id(kname)] = 0.90;
    }
    let zero_masses = vec![0.0f64; top.ops.len()];

    let mut clean_ok = 0usize;
    let mut analog_ok = 0usize;
    let mut damp_ok = 0usize;
    let mut static_ok = 0usize;
    let mut static_mil_ok = 0usize;
    let mut dyn_ok = 0usize;
    let mut analog_norms = Vec::new();
    let mut damp_norms = Vec::new();
    let mut static_mil_norms = Vec::new();
    let mut dyn_norms = Vec::new();
    let pass_score = 0.65; // Confident reasoning readout bar (collapsed signals < 0.50 fail!)

    for (idx, (tag, chain, exp)) in blind_10.iter().enumerate() {
        let mut m_clean = mat8_eye();
        for &r in chain {
            m_clean = mat8_mul(&top.ops[id(r)], &m_clean);
        }
        let r_clean = top.rank_mat(&m_clean)[0];
        if top.rel_names[r_clean.0] == *exp {
            clean_ok += 1;
        }

        let mats = encode_nl_chain(chain);

        // (1) Unguided Analog
        let mut m_a = mat8_eye();
        for m in &mats {
            m_a = mat8_mul(m, &m_a);
        }
        let ra = top.rank_mat(&m_a)[0];
        let a_hit = top.rel_names[ra.0] == *exp && ra.1 >= pass_score;
        if a_hit {
            analog_ok += 1;
        }
        analog_norms.push(mat8_frob(&m_a));

        // (2) Stars OFF damped
        let (d_st, _) = forward_dynamic_chain(&top.ops, &zero_masses, &mats);
        let m_d = d_st[mats.len()];
        let rd = top.rank_mat(&m_d)[0];
        if top.rel_names[rd.0] == *exp && rd.1 >= pass_score {
            damp_ok += 1;
        }
        damp_norms.push(mat8_frob(&m_d));

        // (3) Static Global Kinship-Only Stars
        let (s_st, _) = forward_dynamic_chain(&top.ops, &static_kinship_masses, &mats);
        let m_s = s_st[mats.len()];
        let rs = top.rank_mat(&m_s)[0];
        let s_hit = top.rel_names[rs.0] == *exp && rs.1 >= pass_score;
        if s_hit {
            static_ok += 1;
            if idx >= 5 {
                static_mil_ok += 1;
            }
        }
        if idx >= 5 {
            static_mil_norms.push(mat8_frob(&m_s));
        }

        // (4) Dynamic Context-Switched Star Rocket-Pack!
        let ctx_field = elect_context_stars(&top.ops, &mats);
        let (dy_st, dy_caches) = forward_dynamic_chain(&top.ops, &ctx_field.masses, &mats);
        let m_dy = dy_st[mats.len()];
        let rdy = top.rank_mat(&m_dy)[0];
        let dy_hit = top.rel_names[rdy.0] == *exp && rdy.1 >= pass_score;
        if dy_hit {
            dyn_ok += 1;
        }
        dyn_norms.push(mat8_frob(&m_dy));
        let fired_hops = dy_caches
            .iter()
            .filter(|c| {
                c.g_vals
                    .iter()
                    .enumerate()
                    .any(|(k, &g)| ctx_field.masses[k] * g > 0.02)
            })
            .count();

        println!(
            "  [{}] 期望={} (纯净={}:{:.2})\n    无助推:{}({:.2},||{:.2}||) | 静态恒星:{}({:.2},||{:.3}||) | 动态语境恒星:{} => {}({:.3},||{:.2}||,点火={}/{})",
            tag,
            exp,
            top.rel_names[r_clean.0],
            r_clean.1,
            top.rel_names[ra.0],
            ra.1,
            mat8_frob(&m_a),
            top.rel_names[rs.0],
            rs.1,
            mat8_frob(&m_s),
            if dy_hit { "PASS" } else { "MISS" },
            top.rel_names[rdy.0],
            rdy.1,
            mat8_frob(&m_dy),
            fired_hops,
            mats.len()
        );
    }

    // 4-hop garbage noise check under Dynamic Context Stars
    let noise_mats = encode_nl_chain(&["老王买马", "老王买马", "老王买马", "老王买马"]);
    let noise_field = elect_context_stars(&top.ops, &noise_mats);
    let (n_st, _) = forward_dynamic_chain(&top.ops, &noise_field.masses, &noise_mats);
    let n_final = n_st[4];
    let n_top = top.rank_mat(&n_final)[0];

    let a_min = analog_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let a_max = analog_norms.iter().copied().fold(0.0f64, f64::max);
    let d_min = damp_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = damp_norms.iter().copied().fold(0.0f64, f64::max);
    let sm_min = static_mil_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let sm_max = static_mil_norms.iter().copied().fold(0.0f64, f64::max);
    let dy_min = dyn_norms.iter().copied().fold(f64::INFINITY, f64::min);
    let dy_max = dyn_norms.iter().copied().fold(0.0f64, f64::max);

    println!("\n--- [Exp-D2 双领域超长链四方法对照总表] (纯净无噪上限={}/10, 高置信门槛>=0.65) ---", clean_ok);
    println!(
        "  (1) 无助推纯连续连乘:  高置信={}/10 | 终点模长=[{:.3}, {:.3}]",
        analog_ok, a_min, a_max
    );
    println!(
        "  (2) 关恒星阻尼滑行:    高置信={}/10 | 终点模长=[{:.4}, {:.4}] (铁证: 绝无免费能量!)",
        damp_ok, d_min, d_max
    );
    println!(
        "  (3) 静态永久恒星(宗族): 总高置信={}/10 | 切到楚汉军政={}/5 (楚汉终点模长=[{:.3}, {:.3}], 永久恒星切域熄火崩盘!)",
        static_ok, static_mil_ok, sm_min, sm_max
    );
    println!(
        "  (4) 语境动态恒星火箭包: 总高置信={}/10 | 终点模长=[{:.2}, {:.2}] | 4跳噪音最高分={:.5} (模长={:.5}, 彻底熄火!)",
        dyn_ok,
        dy_min,
        dy_max,
        n_top.1,
        mat8_frob(&n_final)
    );

    // ========================================================================
    // Exp-D3: Unified Active/Passive & Forward/Reverse Closed-Loop Solver (ZERO +/- polarity!)
    // ========================================================================
    println!("\n--- [Exp-D3 零显式正负极: 单一互逆闭环方程 (O_r·M=己 或 M·O_r=己) 统一主被动与正反说!] ---");
    let reverse_tests: Vec<(&str, &str, &str)> = vec![
        ("主动->被动", "项羽封赏了彭越", "受封"),
        ("被动->主动", "彭越被项羽封赏", "封赏"),
        ("主动->被动(变体)", "项羽册封了彭越", "受封"),
        ("被动->主动(变体)", "彭越被项羽册封", "封赏"),
        ("统帅->麾下", "项羽正是彭越的主帅", "麾下"),
        ("麾下->统帅", "周勃其实是彭越的部将", "统帅"),
        ("父亲->儿子", "钱刚其实是赵明的爸爸", "子"),
        ("儿子->父亲", "赵明其实是钱刚的孩儿", "父"),
        ("妻子->丈夫", "李丽正是钱刚的夫人", "夫"),
        ("丈夫->妻子", "孙强是李丽的丈夫", "妻"),
    ];
    let mut rev_ok = 0usize;
    for (tag, sentence, expected_rev) in &reverse_tests {
        let m_nl = enc.encode_mat8(&hippo.segment(sentence, &oov));
        let fwd_top = top.rank_mat(&m_nl)[0];
        let (rev_id, rev_sc, _) = top.solve_closed_loop_reverse(&m_nl, self_id);
        let hit = top.rel_names[rev_id] == *expected_rev;
        if hit {
            rev_ok += 1;
        }
        println!(
            "  [{}] `{}` -> 底层读出=`{}`({:.2}) -> 闭环反推=`{}`({:.3}) [期望=`{}`] {}",
            tag,
            sentence,
            top.rel_names[fwd_top.0],
            fwd_top.1,
            top.rel_names[rev_id],
            rev_sc,
            expected_rev,
            if hit { "PASS" } else { "MISS" }
        );
    }
    println!("  [互逆闭环反推总计] {}/{} (全程零显式+/-符号位、零硬编码`被=-1`规则!)", rev_ok, reverse_tests.len());

    // End-to-End Mixed Active vs Passive Natural-Language Paragraph Equivalence Test!
    println!("\n--- [Exp-D3b 端到端自然语言主被动等价验证: 同一个楚汉故事，换主被动语态结果完全合拢!] ---");
    let story_passive = ["彭越被项羽封赏", "张良其实是项羽的死敌", "陈平正是张良的友军", "周勃是陈平的劲敌"];
    let story_active = ["项羽封赏了彭越", "张良其实是项羽的死敌", "陈平正是张良的友军", "周勃是陈平的劲敌"];

    let run_e2e_story = |clauses: &[&str], start: &str, goal: &str| -> (usize, f64, Mat8) {
        // Build directed edge list from Hippocampus entity extraction:
        //   "A封赏了B" / "A被B封赏" -> `A -> B` (`m_nl`)
        //   "A是B的R"               -> `B -> A` (`m_nl`)
        let mut adj: FxHashMap<&str, Vec<(&str, Mat8)>> = FxHashMap::default();
        let mut ctx_mats = Vec::new();
        for &cl in clauses {
            let m_nl = enc.encode_mat8(&hippo.segment(cl, &oov));
            ctx_mats.push(m_nl);
            if let Some((e1, e2)) = MiniHippo::extract_clause_entities(cl, &oov) {
                let (src, dst) = if cl.contains("的") { (e2, e1) } else { (e1, e2) };
                // Forward edge: `src -> dst` uses raw `m_nl`
                adj.entry(src).or_default().push((dst, m_nl));
                // Reverse edge: `dst -> src` automatically solved via closed-loop equation `M_rev · m_nl = 己`!
                let (_, _, m_rev) = top.solve_closed_loop_reverse(&m_nl, self_id);
                ctx_mats.push(m_rev);
                adj.entry(dst).or_default().push((src, m_rev));
            }
        }
        // BFS from `start` to `goal`
        let mut q = std::collections::VecDeque::new();
        let mut vis = FxHashSet::default();
        let mut parent: FxHashMap<&str, (&str, Mat8)> = FxHashMap::default();
        q.push_back(start);
        vis.insert(start);
        while let Some(u) = q.pop_front() {
            if u == goal {
                break;
            }
            if let Some(edges) = adj.get(u) {
                for &(v, m) in edges {
                    if !vis.contains(v) {
                        vis.insert(v);
                        parent.insert(v, (u, m));
                        q.push_back(v);
                    }
                }
            }
        }
        let mut path_mats = Vec::new();
        let mut cur = goal;
        while let Some(&(prev, m)) = parent.get(cur) {
            path_mats.push(m);
            cur = prev;
        }
        path_mats.reverse();
        let ctx_field = elect_context_stars(&top.ops, &ctx_mats);
        let (states, _) = forward_dynamic_chain(&top.ops, &ctx_field.masses, &path_mats);
        let m_end = *states.last().unwrap();
        let best = top.rank_mat(&m_end)[0];
        (best.0, best.1, m_end)
    };

    let (p_id, p_sc, p_mat) = run_e2e_story(&story_passive, "彭越", "周勃");
    let (a_id, a_sc, a_mat) = run_e2e_story(&story_active, "彭越", "周勃");
    let pa_cos = cosine64(&mat8_to_vec64(&p_mat), &mat8_to_vec64(&a_mat));
    println!(
        "  被动版 (`彭越被项羽封赏...`): 彭越->周勃 = `{}`({:.3})",
        top.rel_names[p_id], p_sc
    );
    println!(
        "  主动版 (`项羽封赏了彭越...`): 彭越->周勃 = `{}`({:.3}) (自动闭环反推首跳!)",
        top.rel_names[a_id], a_sc
    );
    println!(
        "  主被动双版终态 64D 余弦一致性 = {:.4} (期望=`友主`)",
        pa_cos
    );

    // ========================================================================
    // Exp-D4: Round-Trip Forward/Reverse Curve Geometry ("同一条曲线的正走与倒走!")
    //   6-hop Han-Chu nested active/passive + command round-trip:
    //     去程 (步1..3): 受封(刘邦) -> 麾下(曹参/同朝) -> 封赏(灌婴/部从)
    //     回程 (步4..6): 受封(回曹参/同朝!) -> 统帅(回刘邦/受封!) -> 封赏(回韩信/己!)
    //   Every mirror pair (步1↔步5 = 受封, 步2↔步4 = 同朝) must retrace the EXACT SAME curve!
    // ========================================================================
    println!("\n--- [Exp-D4 往返闭合轨道几何: 去程3跳(`受封->麾下->封赏`) + 原路倒走3跳(`受封->统帅->封赏`) 沿曲线闭合回 `己`!] ---");
    let round_trip = vec!["受封", "麾下", "封赏", "受封", "统帅", "封赏"];
    let rt_mats = encode_nl_chain(&round_trip);
    let rt_field = elect_context_stars(&top.ops, &rt_mats);
    let (rt_states, rt_caches) = forward_dynamic_chain(&top.ops, &rt_field.masses, &rt_mats);
    let rt_pts: Vec<Vec64> = rt_states.iter().map(mat8_to_vec64).collect();

    for t in 1..rt_pts.len() {
        let top_r = top.rank_mat(&rt_states[t])[0];
        let c = &rt_caches[t - 1];
        let best_s = c
            .g_vals
            .iter()
            .enumerate()
            .map(|(k, &g)| (k, rt_field.masses[k] * g))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let turn_str = if t + 1 < rt_pts.len() {
            let mut vp = [0.0; D];
            let mut vn = [0.0; D];
            for i in 0..D {
                vp[i] = rt_pts[t][i] - rt_pts[t - 1][i];
                vn[i] = rt_pts[t + 1][i] - rt_pts[t][i];
            }
            format!("{:>5.1}°", cosine64(&vp, &vn).clamp(-1.0, 1.0).acos().to_degrees())
        } else {
            " 闭合终点 ".to_string()
        };
        println!(
            "    步{:>2} (+`{}`): 状态≈{}({:.2}) ||M||={:.2} | 动态恒星★{}(推力={:.2}) | 转角={}",
            t,
            round_trip[t - 1],
            top.rel_names[top_r.0],
            top_r.1,
            norm64(&rt_pts[t]),
            top.rel_names[best_s.0],
            best_s.1,
            turn_str
        );
    }

    // Measure exact forward/reverse curve mirror symmetry: 步1↔5 (`受封`) & 步2↔4 (`同朝`)!
    let sym_1_5 = cosine64(&rt_pts[1], &rt_pts[5]); // outbound `受封` vs return `受封`
    let sym_2_4 = cosine64(&rt_pts[2], &rt_pts[4]); // outbound `同朝` vs return `同朝`
    let rt_end_top = top.rank_mat(&rt_states[6])[0];
    let rt_kinship_max = kinship_rels
        .iter()
        .map(|&k| rt_field.masses[id(k)])
        .fold(0.0f64, f64::max);

    // 2D PCA projection + ASCII scatter plot of the 6-hop round-trip loop!
    let mut mean_pt = [0.0; D];
    for p in &rt_pts {
        for i in 0..D {
            mean_pt[i] += p[i] / rt_pts.len() as f64;
        }
    }
    let centered: Vec<Vec64> = rt_pts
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
    let pc1 = power_pc(&centered, None, 301);
    let pc2 = power_pc(&centered, Some(&pc1), 402);
    let mut tot_var = 0.0;
    let mut var12 = 0.0;
    let mut coords = Vec::new();
    for c in &centered {
        let x = dot64(c, &pc1);
        let y = dot64(c, &pc2);
        tot_var += dot64(c, c);
        var12 += x * x + y * y;
        coords.push((x, y));
    }

    let w_grid = 37usize;
    let h_grid = 11usize;
    let mut grid = vec![vec!['.'; w_grid]; h_grid];
    let min_x = coords.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let max_x = coords.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = coords.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let max_y = coords.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    let sx = (max_x - min_x).max(1e-6);
    let sy = (max_y - min_y).max(1e-6);
    for (t, &(x, y)) in coords.iter().enumerate() {
        let cx = (((x - min_x) / sx) * (w_grid - 1) as f64)
            .round()
            .clamp(0.0, (w_grid - 1) as f64) as usize;
        let cy = (((max_y - y) / sy) * (h_grid - 1) as f64)
            .round()
            .clamp(0.0, (h_grid - 1) as f64) as usize;
        let ch = char::from_digit(t as u32, 10).unwrap_or('X');
        if grid[cy][cx] == '.' {
            grid[cy][cx] = ch;
        } else {
            grid[cy][cx] = '@'; // exact forward/return overlap!
        }
    }
    println!("\n  [往返闭环 2D 俯视图: 0=起点I, 1..3=去程(受封->同朝->部从), 4..6=回程(同朝->受封->己), @=去/回原路重合点!]");
    for row in &grid {
        let line: String = row.iter().collect();
        println!("    |{}|", line);
    }
    println!(
        "  [往返轨道总结] 终点=`{}`({:.3}) | 去/回原路镜像重合余弦: 步1↔5(受封)={:.3}, 步2↔4(同朝)={:.3} | 2D解释方差={:.1}% | 宗族恒星漏电={:.5}",
        top.rel_names[rt_end_top.0],
        rt_end_top.1,
        sym_1_5,
        sym_2_4,
        100.0 * var12 / tot_var.max(1e-12),
        rt_kinship_max
    );

    // Final strict assertions!
    assert_eq!(damp_ok, 0, "Damped no-star baseline must die out (zero free energy!)");
    assert_eq!(
        static_mil_ok, 0,
        "Static Kinship-only stars must collapse on Han-Chu Military long chains (got {}/5)",
        static_mil_ok
    );
    assert!(
        dyn_ok >= 9,
        "Dynamic Context Star Rocket-Pack must solve >= 9/10 cross-domain 6/8-hop NL chains (got {})",
        dyn_ok
    );
    assert!(
        n_top.1 < 0.05 && mat8_frob(&n_final) < 0.05,
        "Dynamic Context Star Rocket must strictly extinguish 4-hop garbage noise!"
    );
    assert_eq!(rev_ok, reverse_tests.len(), "Closed-loop reverse solver must solve 10/10 pairs!");
    assert_eq!(top.rel_names[p_id], "友主");
    assert_eq!(top.rel_names[a_id], "友主");
    assert!(pa_cos > 0.90, "Active and passive stories must converge to same 64D state!");
    assert_eq!(top.rel_names[rt_end_top.0], "己", "Round-trip orbit must close cleanly back onto 己!");
    assert!(
        sym_1_5 > 0.90 && sym_2_4 > 0.90,
        "Forward and reverse trajectories must retrace the same curved orbit!"
    );
}
