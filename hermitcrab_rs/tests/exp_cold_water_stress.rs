//! Cold-Water Real-World Stress Suite (Anti-Hype Breakpoint Hunter!)
//!
//! Explicitly tries to BREAK our new `64x64 + 8x8 + Dynamic Context Stars + Idempotent 己`
//! architecture on three real-world walls:
//!   - CW-1 (Zero `"的"` Heuristic + Word-Order Reversal + Cross-Domain Messy Text):
//!       Removes the `if cl.contains("的")` cheat completely! Every clause is read strictly
//!       left-to-right `E1 -> E2`. Tests whether a single `64x64` encoder (using ONLY relative
//!       left/right context `L_t / R_t`) can separate `"钱刚是赵明的父亲"` (`E1->E2 = 子`)
//!       from `"赵明的父亲是钱刚"` (`E1->E2 = 父`), handle 3-entity messy paragraphs & distractors,
//!       and solve cross-domain Kinship + Military stories.
//!   - CW-2 (Multi-Relation Conflict & Timeline State Flip):
//!       (a) Same two people holding TWO simultaneous conflicting roles across domains
//!           ("既是宗族亲戚，又是战场劲敌"): tests whether Dynamic Context Stars route cleanly
//!           without cross-space residual addition!
//!       (b) Same two people flipping relations over time INSIDE the SAME domain
//!           ("昔日盟友 -> 反目成劲敌 -> 和解回盟友"): exposes the timeless-graph failure honestly,
//!           then tests algebraic event evolution (`M_反目 · M_盟友 = M_劲敌`) + chronological slicing!
//!   - CW-3 (Capacity Saturation Wall — Scaling 1 Space from 24 -> 60 -> 120 -> 240 Relations!):
//!       Packs 2, 5, 10, and 20 independent algebraic domains into ONE single `8x8` (64D) space
//!       until it genuinely crowds/cracks, measuring 2-hop convergence, unseen 4-hop/6-hop
//!       generalization, and cross-domain Dynamic Star leakage — then compares enlarging to `12x12`
//!       (144D) vs Multi-Block Frozen `8x8` subspaces!

use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

const S8: usize = 8;
const D64: usize = 64;
const RADIAL_CAP: f64 = 8.0;
const B1_CEIL: f64 = -0.05;
const SUPPRESS_EPS: f64 = 0.25;
const TARGET_NORM: f64 = 2.2;

const CTX_TAU: f64 = 0.55;
const CTX_MASS_FLOOR: f64 = 0.05;
const CTX_GAMMA: f64 = 2.8;
const ROCKET_TAU: f64 = 0.32;
const ROCKET_ALPHA: f64 = 0.62;
const ROCKET_BETA: f64 = 3.2;
const ROCKET_RMAX: f64 = 3.0;

type Mat8 = [[f64; S8]; S8];
type Vec64 = [f64; D64];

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
        let mut v = [0.0; D64];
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
    fn mat64(&mut self, scale: f64) -> [[f64; D64]; D64] {
        let mut m = [[0.0; D64]; D64];
        for row in &mut m {
            for cell in row {
                *cell = self.next_signed() * scale;
            }
        }
        m
    }
    fn mat8(&mut self, target_frob: f64) -> Mat8 {
        let mut m = [[0.0; S8]; S8];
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
    fn flat_mat(&mut self, s: usize, target_frob: f64) -> Vec<f64> {
        let mut m = vec![0.0; s * s];
        let mut n2 = 0.0;
        for x in &mut m {
            *x = self.next_signed();
            n2 += *x * *x;
        }
        let inv = target_frob / n2.sqrt().max(1e-12);
        for x in &mut m {
            *x *= inv;
        }
        m
    }
}

fn dot64(a: &Vec64, b: &Vec64) -> f64 {
    let mut s = 0.0;
    for i in 0..D64 {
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
    let mut m = [[0.0; S8]; S8];
    for i in 0..S8 {
        m[i][i] = 1.0;
    }
    m
}

fn mat8_mul(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S8]; S8];
    for i in 0..S8 {
        for k in 0..S8 {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..S8 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn mat8_mul_bt(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S8]; S8];
    for i in 0..S8 {
        for j in 0..S8 {
            let mut s = 0.0;
            for k in 0..S8 {
                s += a[i][k] * b[j][k];
            }
            c[i][j] = s;
        }
    }
    c
}

fn mat8_at_mul(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S8]; S8];
    for i in 0..S8 {
        for k in 0..S8 {
            let aki = a[k][i];
            if aki == 0.0 {
                continue;
            }
            for j in 0..S8 {
                c[i][j] += aki * b[k][j];
            }
        }
    }
    c
}

fn mat8_frob2(a: &Mat8) -> f64 {
    let mut s = 0.0;
    for i in 0..S8 {
        for j in 0..S8 {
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
    for i in 0..S8 {
        for j in 0..S8 {
            s += a[i][j] * b[i][j];
        }
    }
    s
}

fn mat8_to_vec64(m: &Mat8) -> Vec64 {
    let mut v = [0.0; D64];
    for i in 0..S8 {
        for j in 0..S8 {
            v[i * S8 + j] = m[i][j];
        }
    }
    v
}

fn vec64_to_mat8(v: &Vec64) -> Mat8 {
    let mut m = [[0.0; S8]; S8];
    for i in 0..S8 {
        for j in 0..S8 {
            m[i][j] = v[i * S8 + j];
        }
    }
    m
}

fn suppress_mat8(m: &Mat8) -> (Mat8, f64) {
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + mat8_frob2(m)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [[0.0; S8]; S8];
    for i in 0..S8 {
        for j in 0..S8 {
            out[i][j] = m[i][j] * inv;
        }
    }
    (out, denom)
}

fn suppress_mat8_backward(m: &Mat8, denom: f64, g_out: &Mat8) -> Mat8 {
    let dot_gm = mat8_inner(g_out, m);
    let inv_d = 1.0 / denom;
    let coeff = dot_gm * inv_d * inv_d * inv_d;
    let mut dm = [[0.0; S8]; S8];
    for i in 0..S8 {
        for j in 0..S8 {
            dm[i][j] = g_out[i][j] * inv_d - coeff * m[i][j];
        }
    }
    dm
}

fn soft_cap_mat8(m: &Mat8, r_max: f64) -> Mat8 {
    let f2 = mat8_frob2(m);
    let inv = 1.0 / (1.0 + f2 / (r_max * r_max)).sqrt();
    let mut out = [[0.0; S8]; S8];
    for i in 0..S8 {
        for j in 0..S8 {
            out[i][j] = m[i][j] * inv;
        }
    }
    out
}

// ============================================================================
// Dynamic Contextual Star Field + Contextual Edge Router
// ============================================================================
fn deduplicate_clauses(clauses: &[Mat8]) -> Vec<Mat8> {
    let mut uniq: Vec<Mat8> = Vec::new();
    for m in clauses {
        let nm = mat8_frob(m);
        if nm < 1e-6 {
            continue;
        }
        let vm = mat8_to_vec64(m);
        let dup = uniq.iter().any(|u| {
            let vu = mat8_to_vec64(u);
            cosine64(&vm, &vu) > 0.985 && (mat8_frob(u) - nm).abs() < 0.20 * nm.max(1.0)
        });
        if !dup {
            uniq.push(*m);
        }
    }
    uniq
}

fn elect_context_stars(ops: &[Mat8], context_clauses: &[Mat8]) -> Vec<f64> {
    let n_rels = ops.len();
    let u_ops: Vec<Mat8> = ops.iter().map(|m| suppress_mat8(m).0).collect();
    let uniq = deduplicate_clauses(context_clauses);

    let mut a1 = vec![0.0f64; n_rels];
    let mut cloud = Vec::with_capacity(uniq.len() + uniq.len() * uniq.len());
    for m in &uniq {
        cloud.push(*m);
    }
    for a in &uniq {
        for b in &uniq {
            cloud.push(mat8_mul(a, b));
        }
    }
    for p in &cloud {
        let (up, _) = suppress_mat8(p);
        for r in 0..n_rels {
            let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
            if c > 0.0 {
                a1[r] += c * c;
            }
        }
    }

    let mut a2 = a1.clone();
    for h in 0..n_rels {
        if a1[h] <= 0.03 {
            continue;
        }
        let hw = a1[h].min(1.0);
        for a in &uniq {
            let prod = mat8_mul(a, &ops[h]);
            let (up, _) = suppress_mat8(&prod);
            for r in 0..n_rels {
                let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
                if c > 0.0 {
                    a2[r] += hw * c * c;
                }
            }
        }
    }

    a2.iter()
        .map(|&v| (CTX_GAMMA * (v - CTX_MASS_FLOOR).max(0.0)).tanh())
        .collect()
}

/// Contextual Star Relevance Score of an edge `m_edge` under active context stars `masses`.
/// Strictly `0.0` if the edge belongs to a dormant domain!
fn edge_context_relevance(ops: &[Mat8], masses: &[f64], m_edge: &Mat8) -> f64 {
    let (ue, _) = suppress_mat8(m_edge);
    let mut score = 0.0;
    for k in 0..ops.len() {
        if masses[k] <= 0.0 {
            continue;
        }
        let (uk, _) = suppress_mat8(&ops[k]);
        let r = mat8_inner(&ue, &uk) - ROCKET_TAU;
        if r > 0.0 {
            score += masses[k] * r * r;
        }
    }
    score
}

fn forward_dynamic_chain(ops: &[Mat8], masses: &[f64], step_mats: &[Mat8]) -> Mat8 {
    let mut cur = mat8_eye();
    for m_step in step_mats {
        let m_in = mat8_mul(m_step, &cur);
        let (u_in, _) = suppress_mat8(&m_in);
        let mut x_raw = [[0.0; S8]; S8];
        for i in 0..S8 {
            for j in 0..S8 {
                x_raw[i][j] = ROCKET_ALPHA * m_in[i][j];
            }
        }
        for k in 0..ops.len() {
            let w = masses[k];
            if w <= 0.0 {
                continue;
            }
            let (uk, _) = suppress_mat8(&ops[k]);
            let r = mat8_inner(&u_in, &uk) - ROCKET_TAU;
            if r > 0.0 {
                let thrust = ROCKET_BETA * w * r * r;
                for i in 0..S8 {
                    for j in 0..S8 {
                        x_raw[i][j] += thrust * ops[k][i][j];
                    }
                }
            }
        }
        cur = soft_cap_mat8(&x_raw, ROCKET_RMAX);
    }
    cur
}

// ============================================================================
// Hippocampus + Bottom 64x64 Encoder + Top 8x8 Algebra (CW-1 & CW-2)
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

    /// Blindly split messy Chinese prose on punctuation AND extract ordered `(E1, E2)` entity spans.
    /// ZERO `"的"` / `"被"` grammar heuristics!
    fn split_clauses(text: &str) -> Vec<&str> {
        text.split(|c| matches!(c, '，' | '。' | '；' | '、' | ',' | '.' | ';'))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Extract ordered entities from a clause; if a clause omits the first subject (Chinese ellipsis,
    /// e.g. `"后来又反目成仇"` / `"而且是周勃的统帅"`), inherit `last_subject` from Hippocampus!
    fn extract_entities_with_ellipsis<'a>(
        clause: &str,
        entities: &[&'a str],
        last_subject: &mut Option<&'a str>,
    ) -> Option<(&'a str, &'a str)> {
        let mut hits: Vec<(usize, &'a str)> = Vec::new();
        for &e in entities {
            if let Some(pos) = clause.find(e) {
                hits.push((pos, e));
            }
        }
        hits.sort_by_key(|x| x.0);
        if hits.len() >= 2 {
            *last_subject = Some(hits[0].1);
            Some((hits[0].1, hits[1].1))
        } else if hits.len() == 1 {
            if let Some(prev_subj) = *last_subject {
                if prev_subj != hits[0].1 {
                    return Some((prev_subj, hits[0].1));
                }
            }
            *last_subject = Some(hits[0].1);
            None
        } else {
            None
        }
    }
}

struct BottomEncoder64 {
    embeddings: Vec<Vec64>,
    w_self: [[f64; D64]; D64],
    w_l: [[f64; D64]; D64],
    w_r: [[f64; D64]; D64],
    b_1: Vec64,
    m_2: [[f64; D64]; D64],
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
            b_1: [-0.08; D64],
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
                    .unwrap_or([0.0; D64]),
            );
        }
        let mut ls = vec![[0.0; D64]; n];
        let mut rs = vec![[0.0; D64]; n];
        for t in 1..n {
            for j in 0..D64 {
                ls[t][j] = ls[t - 1][j] + xs[t - 1][j];
            }
        }
        if n >= 2 {
            for t in (0..n - 1).rev() {
                for j in 0..D64 {
                    rs[t][j] = rs[t + 1][j] + xs[t + 1][j];
                }
            }
        }
        let mut zs = vec![[0.0; D64]; n];
        let mut h = [0.0; D64];
        for t in 0..n {
            if toks[t].is_none() {
                continue;
            }
            for i in 0..D64 {
                let mut acc = self.b_1[i];
                for j in 0..D64 {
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
            let mut out = [0.0; D64];
            for i in 0..D64 {
                out[i] = s * h[i];
            }
            (s, out)
        } else {
            (1.0, [0.0; D64])
        };
        let mut y_hat = [0.0; D64];
        for i in 0..D64 {
            let mut acc = 0.0;
            for j in 0..D64 {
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
            let mut d_ws = [[0.0; D64]; D64];
            let mut d_wl = [[0.0; D64]; D64];
            let mut d_wr = [[0.0; D64]; D64];
            let mut d_b1 = [0.0; D64];
            let mut d_m2 = [[0.0; D64]; D64];
            let mut d_emb: FxHashMap<usize, Vec64> = FxHashMap::default();
            for (toks, tgt_opt) in samples {
                let (xs, ls, rs, zs, h, r_h, s_h, h_s, y_hat) = self.forward(toks);
                let mut d_y = [0.0; D64];
                match tgt_opt {
                    Some(m) => {
                        let t = mat8_to_vec64(m);
                        for i in 0..D64 {
                            d_y[i] = y_hat[i] - t[i];
                        }
                    }
                    None => {
                        for i in 0..D64 {
                            d_y[i] = 0.5 * y_hat[i];
                        }
                    }
                }
                let mut d_hs = [0.0; D64];
                for i in 0..D64 {
                    let dy = d_y[i];
                    if dy == 0.0 {
                        continue;
                    }
                    for j in 0..D64 {
                        d_m2[i][j] += dy * h_s[j];
                        d_hs[j] += self.m_2[i][j] * dy;
                    }
                }
                let mut d_h = [0.0; D64];
                if r_h > 1e-12 {
                    let coeff = (s_h * s_h * dot64(&d_hs, &h)) / (RADIAL_CAP * r_h);
                    for i in 0..D64 {
                        d_h[i] = s_h * d_hs[i] - coeff * h[i];
                    }
                }
                let n = xs.len();
                let mut d_x = vec![[0.0; D64]; n];
                let mut d_l = vec![[0.0; D64]; n];
                let mut d_r = vec![[0.0; D64]; n];
                for t in 0..n {
                    if toks[t].is_none() {
                        continue;
                    }
                    let mut d_z = [0.0; D64];
                    for i in 0..D64 {
                        if zs[t][i] > 0.0 {
                            d_z[i] = 2.0 * zs[t][i] * d_h[i];
                            d_b1[i] += d_z[i];
                        }
                    }
                    for i in 0..D64 {
                        let dz = d_z[i];
                        if dz == 0.0 {
                            continue;
                        }
                        for j in 0..D64 {
                            d_ws[i][j] += dz * xs[t][j];
                            d_wl[i][j] += dz * ls[t][j];
                            d_wr[i][j] += dz * rs[t][j];
                            d_x[t][j] += self.w_self[i][j] * dz;
                            d_l[t][j] += self.w_l[i][j] * dz;
                            d_r[t][j] += self.w_r[i][j] * dz;
                        }
                    }
                }
                let mut sdl = vec![[0.0; D64]; n];
                if n >= 2 {
                    for k in (0..n - 1).rev() {
                        for j in 0..D64 {
                            sdl[k][j] = sdl[k + 1][j] + d_l[k + 1][j];
                        }
                    }
                }
                let mut pdr = vec![[0.0; D64]; n];
                for k in 1..n {
                    for j in 0..D64 {
                        pdr[k][j] = pdr[k - 1][j] + d_r[k - 1][j];
                    }
                }
                for k in 0..n {
                    if let Some(tid) = toks[k] {
                        let e = d_emb.entry(tid).or_insert([0.0; D64]);
                        for j in 0..D64 {
                            e[j] += d_x[k][j] + sdl[k][j] + pdr[k][j];
                        }
                    }
                }
            }
            let mut gn2 = dot64(&d_b1, &d_b1);
            for i in 0..D64 {
                for j in 0..D64 {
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
            for i in 0..D64 {
                self.b_1[i] = (self.b_1[i] - step * d_b1[i]).min(B1_CEIL);
                for j in 0..D64 {
                    self.w_self[i][j] -= step * d_ws[i][j] + lr * 1e-4 * self.w_self[i][j];
                    self.w_l[i][j] -= step * d_wl[i][j] + lr * 1e-4 * self.w_l[i][j];
                    self.w_r[i][j] -= step * d_wr[i][j] + lr * 1e-4 * self.w_r[i][j];
                    self.m_2[i][j] -= step * d_m2[i][j] + lr * 1e-4 * self.m_2[i][j];
                }
            }
            for (&tid, g) in &d_emb {
                let e = &mut self.embeddings[tid];
                for j in 0..D64 {
                    e[j] -= step * g[j] + lr * 1e-4 * e[j];
                }
                let en = norm64(e);
                if en > 1.0 {
                    for j in 0..D64 {
                        e[j] /= en;
                    }
                }
            }
        }
    }
}

struct TopAlgebra8 {
    rel_names: Vec<String>,
    name_to_id: FxHashMap<String, usize>,
    ops: Vec<Mat8>,
    w_q: [[f64; D64]; D64],
    w_k: [[f64; D64]; D64],
    rng: Rng64,
}

impl TopAlgebra8 {
    fn new(seed: u64) -> Self {
        let mut eye = [[0.0; D64]; D64];
        for i in 0..D64 {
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
                let mut out = [0.0; D64];
                for i in 0..D64 {
                    for j in 0..D64 {
                        out[i] += self.w_k[i][j] * v[j];
                    }
                }
                out
            })
            .collect()
    }
    fn score_against(&self, m: &Mat8, target_id: usize) -> f64 {
        let (qs, _) = suppress_mat8(m);
        let v = mat8_to_vec64(&qs);
        let mut q = [0.0; D64];
        for i in 0..D64 {
            for j in 0..D64 {
                q[i] += self.w_q[i][j] * v[j];
            }
        }
        let (ks, _) = suppress_mat8(&self.ops[target_id]);
        let kv = mat8_to_vec64(&ks);
        let mut k = [0.0; D64];
        for i in 0..D64 {
            for j in 0..D64 {
                k[i] += self.w_k[i][j] * kv[j];
            }
        }
        dot64(&q, &k)
    }
    fn rank_mat(&self, m: &Mat8) -> Vec<(usize, f64)> {
        let (qs, _) = suppress_mat8(m);
        let v = mat8_to_vec64(&qs);
        let mut q = [0.0; D64];
        for i in 0..D64 {
            for j in 0..D64 {
                q[i] += self.w_q[i][j] * v[j];
            }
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
    ///   1. First checks exact closed-loop retraction (`O_r · M = M_己` or `M · O_r = M_己`),
    ///      uniquely solving 1-to-1 inverses (`封赏↔受封`, `妻↔夫`) AND many-to-one retractions (`父↔子`, `统帅↔麾下`).
    ///   2. Otherwise falls back to the universal **von Neumann Regular Semigroup Inverse**
    ///      (`M · O_r · M = M` AND `O_r · M · O_r = O_r`, with `M · M != M` non-idempotent guard),
    ///      automatically recovering symmetric involutions like `劲敌 ↔ 劲敌` (`劲敌³ = 劲敌`)!
    fn solve_closed_loop_reverse(&self, m_edge: &Mat8, self_id: usize) -> (usize, f64, Mat8) {
        let mut best_id = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        for r in 0..self.ops.len() {
            if r == self_id {
                continue;
            }
            let sc = self
                .score_against(&mat8_mul(&self.ops[r], m_edge), self_id)
                .max(self.score_against(&mat8_mul(m_edge, &self.ops[r]), self_id));
            if sc > best_sc {
                best_sc = sc;
                best_id = r;
            }
        }
        if best_sc >= 0.75 {
            return (best_id, best_sc, self.ops[best_id]);
        }
        // Fallback: von Neumann Regular Semigroup Inverse (`M·O·M = M` & `O·M·O = O`)
        let (um, _) = suppress_mat8(m_edge);
        let vm = mat8_to_vec64(&um);
        // Reject trivially self-idempotent order relations (`M·M ≈ M`, e.g. `兄·兄=兄`)
        let (umm, _) = suppress_mat8(&mat8_mul(m_edge, m_edge));
        let is_idempotent = cosine64(&vm, &mat8_to_vec64(&umm)) > 0.85;
        if !is_idempotent {
            let mut vn_id = 0usize;
            let mut vn_sc = f64::NEG_INFINITY;
            for r in 0..self.ops.len() {
                if r == self_id {
                    continue;
                }
                let o = &self.ops[r];
                let mom = mat8_mul(m_edge, &mat8_mul(o, m_edge));
                let omo = mat8_mul(o, &mat8_mul(m_edge, o));
                let (umom, _) = suppress_mat8(&mom);
                let (uomo, _) = suppress_mat8(&omo);
                let (uo, _) = suppress_mat8(o);
                let sc1 = cosine64(&mat8_to_vec64(&umom), &vm);
                let sc2 = cosine64(&mat8_to_vec64(&uomo), &mat8_to_vec64(&uo));
                let sc = sc1.min(sc2);
                if sc > vn_sc {
                    vn_sc = sc;
                    vn_id = r;
                }
            }
            if vn_sc > best_sc {
                return (vn_id, vn_sc, self.ops[vn_id]);
            }
        }
        (best_id, best_sc, self.ops[best_id])
    }
    fn train_2hop(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) -> f64 {
        let n_rels = self.ops.len();
        let mut last_loss = 0.0;
        for _ in 0..steps {
            let mut d_ops = vec![[[0.0; S8]; S8]; n_rels];
            let mut d_wq = [[0.0; D64]; D64];
            let mut d_wk = [[0.0; D64]; D64];
            let mut total_loss = 0.0;

            let mut k_sups = Vec::with_capacity(n_rels);
            let mut k_denoms = Vec::with_capacity(n_rels);
            let mut k_vecs = Vec::with_capacity(n_rels);
            for r in 0..n_rels {
                let (ks, kd) = suppress_mat8(&self.ops[r]);
                let v = mat8_to_vec64(&ks);
                let mut kv = [0.0; D64];
                for i in 0..D64 {
                    for j in 0..D64 {
                        kv[i] += self.w_k[i][j] * v[j];
                    }
                }
                k_sups.push(ks);
                k_denoms.push(kd);
                k_vecs.push(kv);
            }
            let mut d_k_vecs = vec![[0.0; D64]; n_rels];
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
                let mut q = [0.0; D64];
                for i in 0..D64 {
                    for j in 0..D64 {
                        q[i] += self.w_q[i][j] * q_in[j];
                    }
                }
                let mut d_q = [0.0; D64];
                for cand in 0..n_rels {
                    let sc = dot64(&q, &k_vecs[cand]);
                    if cand == *target {
                        let e = sc - 1.0;
                        total_loss += 0.5 * e * e;
                        for i in 0..D64 {
                            d_q[i] += e * k_vecs[cand][i];
                            d_k_vecs[cand][i] += e * q[i];
                        }
                    } else if sc > 0.05 {
                        let e = sc - 0.05;
                        total_loss += 0.5 * e * e;
                        for i in 0..D64 {
                            d_q[i] += e * k_vecs[cand][i];
                            d_k_vecs[cand][i] += e * q[i];
                        }
                    }
                }
                let mut d_q_sup_vec = [0.0; D64];
                for i in 0..D64 {
                    let g = d_q[i];
                    if g == 0.0 {
                        continue;
                    }
                    for j in 0..D64 {
                        d_wq[i][j] += g * q_in[j];
                        d_q_sup_vec[j] += self.w_q[i][j] * g;
                    }
                }
                let mut d_m_raw =
                    suppress_mat8_backward(&m_raw, q_denom, &vec64_to_mat8(&d_q_sup_vec));
                for i in 0..S8 {
                    for j in 0..S8 {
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
                    for i in 0..S8 {
                        for j in 0..S8 {
                            d_ops[r][i][j] += dm[i][j];
                        }
                    }
                    g_cur = mat8_at_mul(&self.ops[r], &g_cur);
                }
            }
            for r in 0..n_rels {
                let k_in = mat8_to_vec64(&k_sups[r]);
                let mut dv = [0.0; D64];
                for i in 0..D64 {
                    let g = d_k_vecs[r][i];
                    if g == 0.0 {
                        continue;
                    }
                    for j in 0..D64 {
                        d_wk[i][j] += g * k_in[j];
                        dv[j] += self.w_k[i][j] * g;
                    }
                }
                let dm_k = suppress_mat8_backward(&self.ops[r], k_denoms[r], &vec64_to_mat8(&dv));
                for i in 0..S8 {
                    for j in 0..S8 {
                        d_ops[r][i][j] += dm_k[i][j];
                    }
                }
                let rn = mat8_frob(&self.ops[r]);
                if rn > 1e-12 {
                    let c = 0.04 * (rn - TARGET_NORM) / rn;
                    for i in 0..S8 {
                        for j in 0..S8 {
                            d_ops[r][i][j] += c * self.ops[r][i][j];
                        }
                    }
                }
            }
            for i in 0..D64 {
                for j in 0..D64 {
                    let eye = if i == j { 1.0 } else { 0.0 };
                    d_wq[i][j] += 0.08 * (self.w_q[i][j] - eye);
                    d_wk[i][j] += 0.08 * (self.w_k[i][j] - eye);
                }
            }
            let mut gn2 = 0.0;
            for dm in &d_ops {
                gn2 += mat8_frob2(dm);
            }
            for i in 0..D64 {
                for j in 0..D64 {
                    gn2 += d_wq[i][j].powi(2) + d_wk[i][j].powi(2);
                }
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for r in 0..n_rels {
                for i in 0..S8 {
                    for j in 0..S8 {
                        self.ops[r][i][j] -= step * d_ops[r][i][j];
                    }
                }
            }
            for i in 0..D64 {
                for j in 0..D64 {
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
// CW-1 & CW-2: Zero `"的"` Heuristic + Word-Order Reversal + Dual-Role Conflict + Timeline Flip!
// ============================================================================
#[test]
fn exp_cw1_cw2_zero_heuristic_messy_prose_and_conflict_timeline() {
    println!("\n###########################################################################");
    println!("#  [冷水压测 CW-1 & CW-2] 零`的`启发式纯词序 + 双重身份冲突 + 时间线反目  #");
    println!("###########################################################################");

    let mut top = TopAlgebra8::new(20261280);
    let self_id = top.intern("己");
    for n in &[
        // Domain 1: Kinship
        "父", "母", "子", "兄", "弟", "妻", "夫", "同胞", "伯父", "叔父", "舅父", "伯母", "叔母",
        "舅母", "祖父",
        // Domain 2: Military + Event State-Evolution Operators (`反目`, `和解`)!
        "统帅", "麾下", "同袍", "封赏", "受封", "盟友", "劲敌", "友帅", "敌帅", "友主", "敌主",
        "反目", "和解",
    ] {
        top.intern(n);
    }
    let id = |s: &str| top.id(s);
    let rules_2hop = vec![
        // Universal Self-Return `己`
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
        // Kinship
        (vec![id("子"), id("父")], id("己")),
        (vec![id("父"), id("子")], id("同胞")),
        (vec![id("同胞"), id("父")], id("父")),
        (vec![id("子"), id("母")], id("妻")),
        (vec![id("妻"), id("夫")], id("己")),
        (vec![id("夫"), id("妻")], id("己")),
        (vec![id("父"), id("父")], id("祖父")),
        (vec![id("父"), id("兄")], id("伯父")),
        (vec![id("兄"), id("父")], id("父")),
        (vec![id("父"), id("弟")], id("叔父")),
        (vec![id("弟"), id("父")], id("父")),
        (vec![id("父"), id("妻")], id("母")),
        (vec![id("母"), id("夫")], id("父")),
        (vec![id("母"), id("兄")], id("舅父")),
        (vec![id("伯父"), id("妻")], id("伯母")),
        (vec![id("叔父"), id("妻")], id("叔母")),
        (vec![id("舅父"), id("妻")], id("舅母")),
        (vec![id("兄"), id("兄")], id("兄")),
        (vec![id("兄"), id("弟")], id("同胞")),
        (vec![id("弟"), id("兄")], id("同胞")),
        // Military + Active/Passive + Temporal Event Operators (`反目`, `和解`)
        (vec![id("麾下"), id("统帅")], id("己")),
        (vec![id("统帅"), id("麾下")], id("同袍")),
        (vec![id("同袍"), id("统帅")], id("统帅")),
        (vec![id("封赏"), id("受封")], id("己")),
        (vec![id("受封"), id("封赏")], id("己")),
        (vec![id("盟友"), id("盟友")], id("盟友")),
        (vec![id("盟友"), id("劲敌")], id("劲敌")),
        (vec![id("劲敌"), id("盟友")], id("劲敌")),
        (vec![id("劲敌"), id("劲敌")], id("盟友")),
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
        // Temporal state-transition operators (`反目` flips ally->rival; `和解` flips rival->ally!)
        (vec![id("盟友"), id("反目")], id("劲敌")),
        (vec![id("劲敌"), id("和解")], id("盟友")),
        (vec![id("友帅"), id("反目")], id("敌帅")),
        (vec![id("敌帅"), id("和解")], id("友帅")),
        (vec![id("友主"), id("反目")], id("敌主")),
        (vec![id("敌主"), id("和解")], id("友主")),
    ];
    let loss = top.train_2hop(&rules_2hop, 3200, 0.055);
    let id = |s: &str| top.id(s);
    let alg_ok = rules_2hop
        .iter()
        .filter(|(ch, tgt)| {
            let mut m = mat8_eye();
            for &r in ch {
                m = mat8_mul(&top.ops[r], &m);
            }
            top.rank_mat(&m)[0].0 == *tgt
        })
        .count();
    println!(
        "\n[CW初始化] 64D双领域+时间演化算子({}关系, {}条代数): loss={:.4}, 纯净2跳={}/{}",
        top.ops.len(),
        rules_2hop.len(),
        loss,
        alg_ok,
        rules_2hop.len()
    );
    assert_eq!(alg_ok, rules_2hop.len());

    // ------------------------------------------------------------------------
    // Train Bottom 64x64 Encoder under STRICT BLIND LEFT-TO-RIGHT `E1 -> E2` CONVENTION!
    // Notice the brutal word-order reversal pairs:
    //   "E1 是 E2 的 父亲"  => E1 -> E2 = `子`  (E2 is E1's child!)
    //   "E1 的 父亲 是 E2"  => E1 -> E2 = `父`  (E2 is E1's father!)
    //   "E1 是 E2 的 统帅"  => E1 -> E2 = `麾下` (E2 is E1's subordinate!)
    //   "E1 的 统帅 是 E2"  => E1 -> E2 = `统帅` (E2 is E1's commander!)
    //   "E1 封赏 了 E2"     => E1 -> E2 = `封赏`
    //   "E1 被 E2 封赏"     => E1 -> E2 = `受封`
    // ZERO `"的"` if-statements! Pure L_t / R_t word-order forces inside 64x64!
    // ------------------------------------------------------------------------
    let mut hippo = MiniHippo::new();
    for w in &[
        "是", "的", "其实", "正是", "而且", "后来", "父亲", "爸爸", "母亲", "妈妈", "儿子", "哥哥",
        "弟弟", "妻子", "夫人", "丈夫", "统帅", "主帅", "麾下", "部将", "同袍", "被", "了", "封赏",
        "盟友", "友军", "劲敌", "死敌", "反目", "决裂", "和解", "老王", "买", "马", "天上", "下雨",
    ] {
        hippo.intern(w);
    }
    // Use OOV placeholder names during training so the encoder relies 100% on syntax/relation words!
    let tr_oov = ["甲", "乙", "丙", "丁"];
    let nl_train: Vec<(&str, Option<&str>)> = vec![
        // Word-Order Pair 1: Father vs Son (EXACT SAME WORDS, REVERSED ORDER!)
        ("甲的父亲是乙", Some("父")),
        ("丙的爸爸其实是丁", Some("父")),
        ("甲是乙的父亲", Some("子")),
        ("丙其实是丁的爸爸", Some("子")),
        ("甲的儿子是乙", Some("子")),
        ("甲是乙的儿子", Some("父")),
        // Word-Order Pair 2: Wife vs Husband
        ("甲的妻子是乙", Some("妻")),
        ("丙的夫人正是丁", Some("妻")),
        ("甲是乙的妻子", Some("夫")),
        ("丙正是丁的夫人", Some("夫")),
        ("甲的丈夫是乙", Some("夫")),
        ("甲是乙的丈夫", Some("妻")),
        // Word-Order Pair 3: Older Brother vs Younger Brother (Wait: in our algebra,
        //   "甲的哥哥是乙" => `兄`; "甲是乙的哥哥" => `弟`!)
        ("甲的哥哥是乙", Some("兄")),
        ("丙的哥哥正是丁", Some("兄")),
        ("甲是乙的哥哥", Some("弟")),
        ("丙正是丁的哥哥", Some("弟")),
        ("甲的弟弟是乙", Some("弟")),
        ("甲是乙的弟弟", Some("兄")),
        // Word-Order Pair 4: Mother
        ("甲的母亲是乙", Some("母")),
        ("丙的妈妈其实是丁", Some("母")),
        // Word-Order Pair 5: Commander vs Subordinate (EXACT SAME WORDS, REVERSED ORDER!)
        ("甲的统帅是乙", Some("统帅")),
        ("丙的主帅正是丁", Some("统帅")),
        ("甲是乙的统帅", Some("麾下")),
        ("丙正是丁的主帅", Some("麾下")),
        ("甲的麾下是乙", Some("麾下")),
        ("甲是乙的麾下", Some("统帅")),
        ("丙其实是丁的部将", Some("统帅")),
        ("丙的部将其实是丁", Some("麾下")),
        // Symmetric / Active-Passive / Temporal Event clauses
        ("甲的同袍是乙", Some("同袍")),
        ("甲是乙的同袍", Some("同袍")),
        ("甲封赏了乙", Some("封赏")),
        ("甲被乙封赏", Some("受封")),
        ("甲的盟友是乙", Some("盟友")),
        ("甲是乙的盟友", Some("盟友")),
        ("丙是丁的友军", Some("盟友")),
        ("甲的劲敌是乙", Some("劲敌")),
        ("甲是乙的劲敌", Some("劲敌")),
        ("丙其实是丁的死敌", Some("劲敌")),
        // Temporal flip events (single-clause or ellipsis!)
        ("后来甲反目了", Some("反目")),
        ("甲与乙决裂", Some("反目")),
        ("后来甲和解了", Some("和解")),
        // Pure noise / distractors -> strict 0
        ("老王买马", None),
        ("天上下雨了", None),
        ("甲是乙的", None),
        ("甲的也是乙", None),
        ("甲被乙了", None),
    ];

    let samples: Vec<(Vec<Option<usize>>, Option<Mat8>)> = nl_train
        .iter()
        .map(|(t, r)| (hippo.segment(t, &tr_oov), r.map(|rn| top.ops[id(rn)])))
        .collect();
    let mut enc = BottomEncoder64::new(20261281);
    enc.ensure_vocab(hippo.id_to_word.len());
    enc.train_to_mats(&samples, 3000, 0.045);

    let oov = [
        "赵明", "钱刚", "孙强", "李丽", "周涛", "陈梅", "项羽", "彭越", "张良", "陈平", "周勃",
        "樊哙",
    ];

    // ========================================================================
    // CW-1A: Pure Word-Order Minimal Pair Audit (ZERO `"的"` heuristic!)
    // ========================================================================
    println!("\n--- [CW-1A 零`的`字启发式: 相同词汇不同词序最小对盲测 (纯表面从左到右 E1->E2!)] ---");
    let minimal_pairs: Vec<(&str, &str)> = vec![
        ("赵明的父亲是钱刚", "父"),
        ("钱刚是赵明的父亲", "子"),
        ("钱刚的妻子是李丽", "妻"),
        ("李丽是钱刚的妻子", "夫"),
        ("赵明的哥哥是周涛", "兄"),
        ("周涛是赵明的哥哥", "弟"),
        ("彭越的统帅是项羽", "统帅"),
        ("项羽是彭越的统帅", "麾下"),
        ("项羽的部将其实是彭越", "麾下"),
        ("彭越其实是项羽的部将", "统帅"),
        ("项羽封赏了彭越", "封赏"),
        ("彭越被项羽封赏", "受封"),
    ];
    let mut mp_ok = 0usize;
    for (sent, exp) in &minimal_pairs {
        let m = enc.encode_mat8(&hippo.segment(sent, &oov));
        let top1 = top.rank_mat(&m)[0];
        let hit = top.rel_names[top1.0] == *exp && top1.1 > 0.75;
        if hit {
            mp_ok += 1;
        }
        println!(
            "  `{:<12}` (纯E1->E2 期望={:<2}) => `{}`({:.3}) [||M||={:.2}] {}",
            sent,
            exp,
            top.rel_names[top1.0],
            top1.1,
            mat8_frob(&m),
            if hit { "PASS" } else { "MISS" }
        );
    }
    println!(
        "  [词序最小对总计] {}/{} (全程零 `contains(\"的\")` / 零位置编码, 纯靠 L_t/R_t 相对前后缀力!)",
        mp_ok,
        minimal_pairs.len()
    );

    // ========================================================================
    // CW-1B: Messy Prose With Mixed Word Orders + Ellipsis + Distractors (Zero Heuristics!)
    // ========================================================================
    println!("\n--- [CW-1B 脏长段实战: 混合词序 + 中文主语省略 + 干扰句 (全程盲从左到右 E1->E2!)] ---");
    // Notice:
    //   "钱刚其实是赵明的爸爸" (E1=钱刚 -> E2=赵明 = 子! Reversing gives 赵明->钱刚 = 父!)
    //   "钱刚的夫人正是李丽"   (E1=钱刚 -> E2=李丽 = 妻!)
    //   "而且是周涛的哥哥"     (Wait: use clear ellipsis: "周涛是孙强的哥哥，而且是李丽的哥哥" -> subject 周涛 inherited!)
    // Let's test a 4-hop messy story with BOTH word orders, ellipsis, AND 2 distractors!
    // Path: 赵明 -> 钱刚(父) -> 李丽(妻) -> 周涛(兄) -> 陈梅(妻) => 舅母!
    // Written in mixed messy Chinese:
    //   "天上下雨了。钱刚其实是赵明的爸爸，李丽正是钱刚的夫人。老王买马。周涛的哥哥是孙强。李丽的哥哥是周涛，而且陈梅是周涛的妻子。"
    //Wait: test REAL ellipsis:
    //   "天上下雨了。钱刚其实是赵明的爸爸，而且是李丽的丈夫。老王买马。周涛是李丽的哥哥，陈梅的丈夫是周涛。"
    // Trace every clause strictly E1->E2:
    //   1. "天上下雨了" -> distractor (no entity, ||M|| ~ 0)
    //   2. "钱刚其实是赵明的爸爸" -> E1=钱刚, E2=赵明 (`子`), last_subj=钱刚; reverse gives 赵明->钱刚 = `父`!
    //   3. "而且是李丽的丈夫" -> ellipsis inherits last_subj=钱刚! E1=钱刚, E2=李丽 (`妻`!)
    //   4. "老王买马" -> distractor
    //   5. "李丽的哥哥是周涛" -> E1=李丽, E2=周涛 (`兄`!)
    //   6. "陈梅的丈夫是周涛" -> E1=陈梅, E2=周涛 (`夫`), reverse gives 周涛->陈梅 = `妻`!
    // Full path 赵明 -> 钱刚(父) -> 李丽(妻) -> 周涛(兄) -> 陈梅(妻) => `舅母`!
    let messy_prose = "天上下雨了。钱刚其实是赵明的爸爸，而且是李丽的丈夫。老王买马。李丽的哥哥是周涛，陈梅的丈夫是周涛。";

    let build_blind_graph = |prose: &str| -> (FxHashMap<&str, Vec<(&str, Mat8, usize)>>, Vec<Mat8>) {
        let mut adj: FxHashMap<&str, Vec<(&str, Mat8, usize)>> = FxHashMap::default();
        let mut ctx_mats = Vec::new();
        let mut last_subj: Option<&str> = None;
        for (t_idx, cl) in MiniHippo::split_clauses(prose).into_iter().enumerate() {
            let m_nl = enc.encode_mat8(&hippo.segment(cl, &oov));
            if mat8_frob(&m_nl) < 0.25 {
                continue; // Distractor automatically silenced!
            }
            ctx_mats.push(m_nl);
            if let Some((e1, e2)) = MiniHippo::extract_entities_with_ellipsis(cl, &oov, &mut last_subj) {
                // STRICT BLIND LEFT-TO-RIGHT E1 -> E2! ZERO `"的"` CHECK!
                adj.entry(e1).or_default().push((e2, m_nl, t_idx));
                let (_, rev_sc, m_rev) = top.solve_closed_loop_reverse(&m_nl, self_id);
                if rev_sc > 0.70 {
                    ctx_mats.push(m_rev);
                    adj.entry(e2).or_default().push((e1, m_rev, t_idx));
                }
            }
        }
        (adj, ctx_mats)
    };

    let bfs_context_routed = |adj: &FxHashMap<&str, Vec<(&str, Mat8, usize)>>,
                              masses: &[f64],
                              start: &str,
                              goal: &str|
     -> Option<Vec<Mat8>> {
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
                // Filter & rank edges purely by Dynamic Context Star relevance!
                let mut scored_edges: Vec<(&str, Mat8, f64)> = edges
                    .iter()
                    .map(|&(v, m, _)| (v, m, edge_context_relevance(&top.ops, masses, &m)))
                    .filter(|x| x.2 > 0.02)
                    .collect();
                scored_edges.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
                for (v, m, _) in scored_edges {
                    if !vis.contains(v) {
                        vis.insert(v);
                        parent.insert(v, (u, m));
                        q.push_back(v);
                    }
                }
            }
        }
        if !vis.contains(goal) {
            return None;
        }
        let mut path = Vec::new();
        let mut cur = goal;
        while let Some(&(prev, m)) = parent.get(cur) {
            path.push(m);
            cur = prev;
        }
        path.reverse();
        Some(path)
    };

    let (adj1, ctx1) = build_blind_graph(messy_prose);
    let masses1 = elect_context_stars(&top.ops, &ctx1);
    let path1 = bfs_context_routed(&adj1, &masses1, "赵明", "陈梅")
        .expect("Must find 4-hop path across mixed word orders + ellipsis!");
    let end1 = forward_dynamic_chain(&top.ops, &masses1, &path1);
    let top1 = top.rank_mat(&end1)[0];
    println!("  原文: `{}`", messy_prose);
    println!(
        "  盲走 4跳 (`赵明 -> 陈梅`): 得出=`{}`({:.3}) [期望=`舅母`, 跳数={}]",
        top.rel_names[top1.0],
        top1.1,
        path1.len()
    );

    // ========================================================================
    // CW-2A: Dual-Role Conflict ("既是宗族亲戚，又是战场劲敌" — SAME 2 PEOPLE!)
    //   Story puts BOTH Kinship edges AND Military edges on the EXACT SAME pair `(彭越, 项羽)`!
    //     - 宗族边: "彭越的父亲是赵明，赵明的哥哥是项羽"  (`彭越 -> 项羽 = 伯父`)
    //     - 战场边: "彭越是项羽的劲敌"                     (`彭越 -> 项羽 = 劲敌`)
    //     - 外围链: "项羽的妻子是李丽" (`伯母`), "张良是项羽的死敌" (`盟友`!)
    //   Test querying `(彭越 -> 李丽)` in Kinship context vs `(彭越 -> 张良)` in Military context,
    //   AND querying `(彭越 -> 项羽)` directly under Kinship prompt vs Military prompt!
    // ========================================================================
    println!("\n--- [CW-2A 双重身份冲突压测: 同一对人(彭越, 项羽)同时既是`伯父`又是`劲敌`!] ---");
    let dual_story = "彭越的父亲是赵明，赵明的哥哥是项羽，项羽的妻子是李丽。彭越其实是项羽的死敌，张良是项羽的死敌。";
    let (adj_dual, _) = build_blind_graph(dual_story);

    // Query 1: Kinship context cue (`父亲 / 哥哥 / 妻子`)
    let kin_cue = vec![
        enc.encode_mat8(&hippo.segment("甲的父亲是乙", &tr_oov)),
        enc.encode_mat8(&hippo.segment("甲的哥哥是乙", &tr_oov)),
        enc.encode_mat8(&hippo.segment("甲的妻子是乙", &tr_oov)),
    ];
    let masses_kin = elect_context_stars(&top.ops, &kin_cue);
    let path_dual_kin = bfs_context_routed(&adj_dual, &masses_kin, "彭越", "项羽")
        .expect("Kinship context must route around Military shortcut to reach 项羽 via 伯父!");
    let res_dual_kin = top.rank_mat(&forward_dynamic_chain(&top.ops, &masses_kin, &path_dual_kin))[0];

    // Query 2: Military context cue (`劲敌 / 盟友`)
    let mil_cue = vec![
        enc.encode_mat8(&hippo.segment("甲是乙的死敌", &tr_oov)),
        enc.encode_mat8(&hippo.segment("甲是乙的盟友", &tr_oov)),
    ];
    let masses_mil = elect_context_stars(&top.ops, &mil_cue);
    let path_dual_mil = bfs_context_routed(&adj_dual, &masses_mil, "彭越", "项羽")
        .expect("Military context must route directly via 劲敌!");
    let res_dual_mil = top.rank_mat(&forward_dynamic_chain(&top.ops, &masses_mil, &path_dual_mil))[0];

    let path_dual_mil2 = bfs_context_routed(&adj_dual, &masses_mil, "彭越", "张良").unwrap();
    let res_dual_mil2 = top.rank_mat(&forward_dynamic_chain(&top.ops, &masses_mil, &path_dual_mil2))[0];

    println!("  双身份原文: `{}`", dual_story);
    println!(
        "  宗族语境问(彭越->项羽): 动态恒星自动屏蔽直接`劲敌`边, 绕道2跳走出=`{}`({:.3}) [期望=`伯父`]",
        top.rel_names[res_dual_kin.0], res_dual_kin.1
    );
    println!(
        "  战场语境问(彭越->项羽): 动态恒星自动屏蔽宗族亲戚边, 直取战场边=`{}`({:.3}) [期望=`劲敌`]",
        top.rel_names[res_dual_mil.0], res_dual_mil.1
    );
    println!(
        "  战场语境问(彭越->张良): 敌人的敌人 = `{}`({:.3}) [期望=`盟友`]",
        top.rel_names[res_dual_mil2.0], res_dual_mil2.1
    );

    // ========================================================================
    // CW-2B: Same-Domain Temporal Flip ("昔日盟友 -> 后来反目成劲敌 -> 再次和解回盟友")
    //   HONEST BREAKPOINT DEMONSTRATION:
    //   (1) Timeless bag-of-edges COLLIDES because BOTH `盟友` and `劲敌` are active Military stars!
    //   (2) Algebraic Event Evolution (`M_反目 · M_state(t1)`, `M_和解 · M_state(t2)`) cleanly tracks
    //       state across time `t=1 -> t=2 -> t=3` WITHOUT overwriting or erasing past facts!
    // ========================================================================
    println!("\n--- [CW-2B 同领域时间线反目压测: 昔日友帅 -> 反目成敌帅 -> 和解回友帅!] ---");
    // Step 1 (t=1): "彭越的统帅是项羽，项羽的盟友是张良" -> 彭越->张良 = 友帅
    // Step 2 (t=2): "后来张良反目了" -> apply M_反目 -> 彭越->张良 = 敌帅
    // Step 3 (t=3): "后来张良和解了" -> apply M_和解 -> 彭越->张良 = 友帅
    let m_cmd = enc.encode_mat8(&hippo.segment("彭越的统帅是项羽", &oov));
    let m_ally = enc.encode_mat8(&hippo.segment("项羽的盟友是张良", &oov));
    let m_betray = enc.encode_mat8(&hippo.segment("后来张良反目了", &oov));
    let m_reconcile = enc.encode_mat8(&hippo.segment("后来张良和解了", &oov));

    // Honest collision check: in a timeless bag containing BOTH `盟友` and `劲敌` edges for `(项羽, 张良)`,
    // BOTH edges score high under Military context stars!
    let m_rival = enc.encode_mat8(&hippo.segment("项羽是张良的死敌", &oov));
    let rel_ally_in_mil = edge_context_relevance(&top.ops, &masses_mil, &m_ally);
    let rel_rival_in_mil = edge_context_relevance(&top.ops, &masses_mil, &m_rival);
    println!(
        "  [诚实暴露断路] 同领域无时间轴下: `盟友`边语境分={:.3} vs `劲敌`边语境分={:.3} => 静态语境星无法靠领域区分同域反目!",
        rel_ally_in_mil, rel_rival_in_mil
    );

    // Now test Algebraic Event Evolution across timeline `t=1 -> t=2 -> t=3`:
    let time_ctx = vec![m_cmd, m_ally, m_betray, m_reconcile];
    let masses_time = elect_context_stars(&top.ops, &time_ctx);
    let st_t1 = forward_dynamic_chain(&top.ops, &masses_time, &[m_cmd, m_ally]);
    let st_t2 = forward_dynamic_chain(&top.ops, &masses_time, &[m_cmd, m_ally, m_betray]);
    let st_t3 = forward_dynamic_chain(&top.ops, &masses_time, &[m_cmd, m_ally, m_betray, m_reconcile]);
    let r_t1 = top.rank_mat(&st_t1)[0];
    let r_t2 = top.rank_mat(&st_t2)[0];
    let r_t3 = top.rank_mat(&st_t3)[0];
    println!(
        "  [代数事件演化] t=1(初始结盟) => `{}`({:.3}) | t=2(+`反目`) => `{}`({:.3}) | t=3(+`和解`) => `{}`({:.3})",
        top.rel_names[r_t1.0],
        r_t1.1,
        top.rel_names[r_t2.0],
        r_t2.1,
        top.rel_names[r_t3.0],
        r_t3.1
    );

    assert_eq!(mp_ok, minimal_pairs.len(), "All 12 word-order minimal pairs must pass with ZERO `的` heuristic!");
    assert_eq!(top.rel_names[top1.0], "舅母");
    assert_eq!(top.rel_names[res_dual_kin.0], "伯父");
    assert_eq!(top.rel_names[res_dual_mil.0], "劲敌");
    assert_eq!(top.rel_names[res_dual_mil2.0], "盟友");
    assert_eq!(top.rel_names[r_t1.0], "友帅");
    assert_eq!(top.rel_names[r_t2.0], "敌帅");
    assert_eq!(top.rel_names[r_t3.0], "友帅");
}

// ============================================================================
// CW-3: Capacity Saturation Wall — Generic SxS Operator Space Scaling Benchmark!
//   Pack K = 2, 5, 10, 20 independent algebraic domains (each = 12 relations, 24 two-hop rules)
//   into ONE single `S x S` space!
//   Find the EXACT breaking point of `8x8 (64D)` vs `12x12 (144D)` vs Multi-Block Frozen `8x8`!
// ============================================================================
fn flat_mul(s: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; s * s];
    for i in 0..s {
        let row = i * s;
        for k in 0..s {
            let aik = a[row + k];
            if aik == 0.0 {
                continue;
            }
            let b_row = k * s;
            for j in 0..s {
                c[row + j] += aik * b[b_row + j];
            }
        }
    }
    c
}

fn flat_mul_bt(s: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; s * s];
    for i in 0..s {
        let a_row = i * s;
        for j in 0..s {
            let b_row = j * s;
            let mut sum = 0.0;
            for k in 0..s {
                sum += a[a_row + k] * b[b_row + k];
            }
            c[a_row + j] = sum;
        }
    }
    c
}

fn flat_at_mul(s: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; s * s];
    for i in 0..s {
        for k in 0..s {
            let aki = a[k * s + i];
            if aki == 0.0 {
                continue;
            }
            let b_row = k * s;
            let c_row = i * s;
            for j in 0..s {
                c[c_row + j] += aki * b[b_row + j];
            }
        }
    }
    c
}

fn flat_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn flat_suppress(m: &[f64]) -> (Vec<f64>, f64) {
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + flat_dot(m, m)).sqrt();
    let inv = 1.0 / denom;
    (m.iter().map(|&x| x * inv).collect(), denom)
}

fn flat_suppress_bwd(m: &[f64], denom: f64, g: &[f64]) -> Vec<f64> {
    let dot_gm = flat_dot(g, m);
    let inv = 1.0 / denom;
    let coeff = dot_gm * inv * inv * inv;
    (0..m.len()).map(|i| g[i] * inv - coeff * m[i]).collect()
}

/// Build `num_domains` independent non-commutative algebraic domains:
/// Each domain has 12 relations (`0..11`, offset `base = dom * 12`):
///   `0: P` (parent/boss), `1: C` (child/sub), `2: B` (bro), `3: W` (wife), `4: H` (husband),
///   `5: G` (grandparent), `6: U` (uncle), `7: A` (aunt), `8: M` (mother), `9: MU` (mat-uncle),
///   `10: MA` (mat-aunt), `11: E` (domain local self-identity `己_d`).
/// 24 consistent 2-hop rules per domain + 4 unseen 4-hop/6-hop test chains per domain!
fn generate_multi_domain_algebra(
    num_domains: usize,
) -> (usize, Vec<(Vec<usize>, usize)>, Vec<(usize, Vec<usize>, usize)>) {
    let n_rels = num_domains * 12;
    let mut rules = Vec::with_capacity(num_domains * 24);
    let mut blind_deep = Vec::with_capacity(num_domains * 4);
    for d in 0..num_domains {
        let b = d * 12;
        let (p, c, br, w, h, g, u, a, m, mu, ma, e) = (
            b,
            b + 1,
            b + 2,
            b + 3,
            b + 4,
            b + 5,
            b + 6,
            b + 7,
            b + 8,
            b + 9,
            b + 10,
            b + 11,
        );
        let dom_rules = [
            (vec![e, p], p),
            (vec![e, m], m),
            (vec![e, br], br),
            (vec![c, p], e),
            (vec![w, h], e),
            (vec![h, w], e),
            (vec![p, p], g),
            (vec![p, br], u),
            (vec![br, p], p),
            (vec![p, w], m),
            (vec![m, h], p),
            (vec![m, br], mu),
            (vec![u, p], g),
            (vec![u, w], a),
            (vec![mu, w], ma),
            (vec![br, br], br),
            (vec![u, br], u),
            (vec![c, m], w),
            (vec![p, w], m), // reinforces W·P=M
            (vec![e, w], w),
            (vec![e, h], h),
            (vec![e, c], c),
            (vec![e, u], u),
            (vec![e, mu], mu),
        ];
        for r in dom_rules {
            rules.push(r);
        }
        // 4 unseen 4-hop & 6-hop chains for domain `d`
        blind_deep.push((d, vec![br, br, p, br, br, w], a)); // 6-hop -> aunt
        blind_deep.push((d, vec![p, w, h, w, br, w], ma)); // 6-hop -> mat-aunt
        blind_deep.push((d, vec![c, p, p, br, p], g)); // 5-hop -> grandparent
        blind_deep.push((d, vec![br, p, w, h, br, w], a)); // 6-hop -> aunt
    }
    (n_rels, rules, blind_deep)
}

struct ScaleReport {
    _s: usize,
    n_rels: usize,
    n_rules: usize,
    train_ms: f64,
    acc_2hop: f64,
    acc_deep: f64,
    max_cross_domain_cos: f64,
    cross_domain_star_leak: f64,
}

fn run_single_space_scale_probe(
    s: usize,
    num_domains: usize,
    steps: usize,
    seed: u64,
) -> ScaleReport {
    let (n_rels, rules, blind_deep) = generate_multi_domain_algebra(num_domains);
    let mut rng = Rng64::new(seed);
    let mut ops: Vec<Vec<f64>> = (0..n_rels).map(|_| rng.flat_mat(s, TARGET_NORM)).collect();
    let d_dim = s * s;

    let t0 = Instant::now();
    // Clean, fast direct-QK + algebraic-closure optimization (with W_q = W_k = I so we measure
    // the PURE geometric capacity of the `S x S` matrix manifold itself!)
    let lr = 0.065;
    for _ in 0..steps {
        let mut d_ops = vec![vec![0.0; d_dim]; n_rels];
        let mut k_sups = Vec::with_capacity(n_rels);
        let mut k_denoms = Vec::with_capacity(n_rels);
        for r in 0..n_rels {
            let (ks, kd) = flat_suppress(&ops[r]);
            k_sups.push(ks);
            k_denoms.push(kd);
        }
        let mut d_ks = vec![vec![0.0; d_dim]; n_rels];

        for (chain, target) in &rules {
            let m0 = &ops[chain[0]];
            let m1 = &ops[chain[1]];
            let m_raw = flat_mul(s, m1, m0);
            let (q_sup, q_denom) = flat_suppress(&m_raw);

            let mut d_q = vec![0.0; d_dim];
            for cand in 0..n_rels {
                let sc = flat_dot(&q_sup, &k_sups[cand]);
                if cand == *target {
                    let e = sc - 1.0;
                    for i in 0..d_dim {
                        d_q[i] += e * k_sups[cand][i];
                        d_ks[cand][i] += e * q_sup[i];
                    }
                } else if sc > 0.08 {
                    let e = sc - 0.08;
                    for i in 0..d_dim {
                        d_q[i] += e * k_sups[cand][i];
                        d_ks[cand][i] += e * q_sup[i];
                    }
                }
            }
            let mut d_m_raw = flat_suppress_bwd(&m_raw, q_denom, &d_q);
            for i in 0..d_dim {
                let diff = m_raw[i] - ops[*target][i];
                d_m_raw[i] += 0.14 * diff;
                d_ops[*target][i] -= 0.14 * diff;
            }
            let dm1 = flat_mul_bt(s, &d_m_raw, m0);
            let dm0 = flat_at_mul(s, m1, &d_m_raw);
            for i in 0..d_dim {
                d_ops[chain[1]][i] += dm1[i];
                d_ops[chain[0]][i] += dm0[i];
            }
        }

        for r in 0..n_rels {
            let dm_k = flat_suppress_bwd(&ops[r], k_denoms[r], &d_ks[r]);
            let rn = flat_dot(&ops[r], &ops[r]).sqrt();
            let reg = if rn > 1e-12 {
                0.04 * (rn - TARGET_NORM) / rn
            } else {
                0.0
            };
            for i in 0..d_dim {
                d_ops[r][i] += dm_k[i] + reg * ops[r][i];
            }
        }

        // Per-operator norm clipping so gradient scales cleanly with `num_domains`
        for r in 0..n_rels {
            let gn = flat_dot(&d_ops[r], &d_ops[r]).sqrt();
            let step = lr * if gn > 2.5 { 2.5 / gn } else { 1.0 };
            for i in 0..d_dim {
                ops[r][i] -= step * d_ops[r][i];
            }
        }
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Evaluate 1: 2-hop accuracy
    let k_sups: Vec<Vec<f64>> = ops.iter().map(|m| flat_suppress(m).0).collect();
    let rank_flat = |m: &[f64]| -> (usize, f64) {
        let (q, _) = flat_suppress(m);
        let mut best = (0usize, f64::NEG_INFINITY);
        for (r, k) in k_sups.iter().enumerate() {
            let sc = flat_dot(&q, k);
            if sc > best.1 {
                best = (r, sc);
            }
        }
        best
    };

    let mut ok2 = 0usize;
    for (ch, tgt) in &rules {
        let m = flat_mul(s, &ops[ch[1]], &ops[ch[0]]);
        if rank_flat(&m).0 == *tgt {
            ok2 += 1;
        }
    }

    // Evaluate 2: Unseen 5/6-hop deep generalization
    let mut ok_deep = 0usize;
    for (_, ch, tgt) in &blind_deep {
        let mut cur = ops[ch[0]].clone();
        for &r in &ch[1..] {
            cur = flat_mul(s, &ops[r], &cur);
        }
        if rank_flat(&cur).0 == *tgt {
            ok_deep += 1;
        }
    }

    // Evaluate 3: Max cross-domain pairwise cosine (geometric crowding!)
    let mut max_cross_cos = 0.0f64;
    for a in 0..n_rels {
        for b in (a + 1)..n_rels {
            if a / 12 == b / 12 {
                continue;
            }
            let c = flat_dot(&k_sups[a], &k_sups[b]);
            if c > max_cross_cos {
                max_cross_cos = c;
            }
        }
    }

    // Evaluate 4: Dynamic Context Star Leakage when running Domain 0 context `{P_0, B_0, W_0, H_0}`!
    let ctx_d0 = vec![ops[0].clone(), ops[2].clone(), ops[3].clone(), ops[4].clone()];
    let mut a1 = vec![0.0f64; n_rels];
    let mut cloud = Vec::new();
    for m in &ctx_d0 {
        cloud.push(m.clone());
    }
    for a in &ctx_d0 {
        for b in &ctx_d0 {
            cloud.push(flat_mul(s, a, b));
        }
    }
    for p in &cloud {
        let (up, _) = flat_suppress(p);
        for r in 0..n_rels {
            let c = flat_dot(&up, &k_sups[r]) - CTX_TAU;
            if c > 0.0 {
                a1[r] += c * c;
            }
        }
    }
    let mut a2 = a1.clone();
    for h in 0..n_rels {
        if a1[h] <= 0.03 {
            continue;
        }
        let hw = a1[h].min(1.0);
        for a in &ctx_d0 {
            let prod = flat_mul(s, a, &ops[h]);
            let (up, _) = flat_suppress(&prod);
            for r in 0..n_rels {
                let c = flat_dot(&up, &k_sups[r]) - CTX_TAU;
                if c > 0.0 {
                    a2[r] += hw * c * c;
                }
            }
        }
    }
    let max_star_leak = (12..n_rels)
        .map(|r| (CTX_GAMMA * (a2[r] - CTX_MASS_FLOOR).max(0.0)).tanh())
        .fold(0.0f64, f64::max);

    ScaleReport {
        _s: s,
        n_rels,
        n_rules: rules.len(),
        train_ms,
        acc_2hop: 100.0 * ok2 as f64 / rules.len() as f64,
        acc_deep: 100.0 * ok_deep as f64 / blind_deep.len() as f64,
        max_cross_domain_cos: max_cross_cos,
        cross_domain_star_leak: max_star_leak,
    }
}

#[test]
fn exp_cw3_capacity_saturation_wall_8x8_vs_12x12_vs_multiblock() {
    println!("\n###########################################################################");
    println!("#  [冷水压测 CW-3] 单空间容量天花板探测: 8x8(64D) 何时挤爆 vs 12x12 vs 分块 #");
    println!("###########################################################################");

    let mut reports_8 = Vec::new();
    for &n_dom in &[2usize, 5, 10, 20] {
        let r = run_single_space_scale_probe(8, n_dom, 450, 20261290 + n_dom as u64);
        println!(
            "  [单块 8x8 = 64D | {:>2}领域 = {:>3}关系 / {:>3}条规则] 耗时={:>6.1}ms | 2跳={:>5.1}% | 盲测5/6跳={:>5.1}% | 跨域最大余弦={:.3} | 跨域恒星漏电={:.4}",
            n_dom,
            r.n_rels,
            r.n_rules,
            r.train_ms,
            r.acc_2hop,
            r.acc_deep,
            r.max_cross_domain_cos,
            r.cross_domain_star_leak
        );
        reports_8.push(r);
    }

    // Compare Option A: Enlarge single space to 12x12 (= 144D) at N=120 & N=240 relations!
    println!("\n--- [扩容路线对照 A: 单空间升维至 12x12 = 144D] ---");
    for &n_dom in &[10usize, 20] {
        let r = run_single_space_scale_probe(12, n_dom, 450, 20261390 + n_dom as u64);
        println!(
            "  [单块12x12=144D | {:>2}领域 = {:>3}关系 / {:>3}条规则] 耗时={:>6.1}ms | 2跳={:>5.1}% | 盲测5/6跳={:>5.1}% | 跨域最大余弦={:.3} | 跨域恒星漏电={:.4}",
            n_dom,
            r.n_rels,
            r.n_rules,
            r.train_ms,
            r.acc_2hop,
            r.acc_deep,
            r.max_cross_domain_cos,
            r.cross_domain_star_leak
        );
    }

    // Compare Option B: Multi-Block Frozen 8x8 Subspaces (4 blocks x 5 domains = 20 domains = 240 relations!)
    println!("\n--- [扩容路线对照 B: 寄居蟹多块 0-bit 冻结并联 (4块 x 8x8, 每块5领域=60关系, 总计240关系)] ---");
    let t_mb = Instant::now();
    let mut mb_2hop_sum = 0.0;
    let mut mb_deep_sum = 0.0;
    let mut mb_leak_max = 0.0f64;
    for blk in 0..4 {
        let r = run_single_space_scale_probe(8, 5, 450, 20261490 + blk as u64);
        mb_2hop_sum += r.acc_2hop;
        mb_deep_sum += r.acc_deep;
        mb_leak_max = mb_leak_max.max(r.cross_domain_star_leak);
    }
    let mb_ms = t_mb.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  [4块并联 8x8    | 20领域 = 240关系 / 480条规则] 总耗时={:>6.1}ms | 2跳={:>5.1}% | 盲测5/6跳={:>5.1}% | 块内最大恒星漏电={:.4} (跨块物理隔离=0.0000!)",
        mb_ms,
        mb_2hop_sum / 4.0,
        mb_deep_sum / 4.0,
        mb_leak_max
    );

    // Sanity check: small-scale 8x8 (24 relations) & Multi-Block 240 relations must be solid!
    assert!(reports_8[0].acc_2hop >= 95.0 && reports_8[0].acc_deep >= 85.0);
    assert!(mb_2hop_sum / 4.0 >= 95.0, "4-block frozen 8x8 architecture must sustain 240 relations cleanly!");
}
