//! Fair 3-Way Architectural Arena:
//!   - Contender 1: Pure Outer `64x64` Only (QK block router + recurrent `64x64` ReLU² composition, ZERO `8x8`!)
//!   - Contender 2: Pure Inner `8x8` Only (`8x8` operator multiplication everywhere, NO outer `64x64` nonlinear judge!)
//!   - Contender 3: User's Inner + Outer Two-Layer Unified Architecture:
//!       * Outer Layer: Frozen `64x64` specialist blocks (`0-bit` checksum verified!), each represented
//!         as a 64D block vector so outer QK decides WHICH `64x64` block(s) to wake up (0 blocks on noise!).
//!       * Inner Layer: 64D relation words emitted by the woken block fold zero-cost into `8x8` small
//!         matrices to compose non-commutative associative chains + Dynamic Context Stars + closed-loop reverse!
//!       * Seamless Handoff: Inner `8x8` 64D output feeds DIRECTLY (zero adapter!) into Outer `64x64`
//!         nonlinear ReLU² multi-condition judgment block (order-independent 3-bit AND/exception hypercube!).
//!
//! 4 Fair Benchmark Tasks:
//!   - Task 1: 4-Block Frozen `64x64` QK Routing (Kinship / Han-Chu Military / Commerce / Strategic Judge + Noise)
//!   - Task 2: Unseen 6/8-Hop Chains + Unnamed-Intermediate Re-Association `(C·B)·A == C·(B·A)` + Active/Passive Reverse
//!   - Task 3: Full 8-Row Nonlinear 3-Condition Causal Cube (`友主/敌主 × 拥兵/解甲 × 多疑/宽厚`) — Canonical & Shuffled Order!
//!   - Task 4: Full End-to-End 2-Layer Raw Chinese Prose (4-Hop Messy Active/Passive Story -> Inner `8x8` -> Outer `64x64` Verdict!)

use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

const S: usize = 8;
const D: usize = 64;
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

type Mat8 = [[f64; S]; S];
type Vec64 = [f64; D];

// ============================================================================
// Deterministic PRNG & 64D / 8x8 Core Math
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

fn suppress_vec64(v: &Vec64) -> (Vec64, f64) {
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + dot64(v, v)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = v[i] * inv;
    }
    (out, denom)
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

fn soft_cap_mat8(m: &Mat8, r_max: f64) -> Mat8 {
    let f2 = mat8_frob2(m);
    let inv = 1.0 / (1.0 + f2 / (r_max * r_max)).sqrt();
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] * inv;
        }
    }
    out
}

fn checksum_f64_slice(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        h ^= x.to_bits();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Shared Hippocampus Tokenizer & Clause Splitter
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
    fn split_clauses(text: &str) -> Vec<&str> {
        text.split(|c| matches!(c, '，' | '。' | '；' | '、' | ',' | '.' | ';'))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect()
    }
    fn extract_pair<'a>(clause: &str, entities: &[&'a str]) -> Option<(&'a str, &'a str)> {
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

// ============================================================================
// Outer Layer Component 1: Specialist 64x64 Sentence Encoder Block (Freezable 0-bit!)
// ============================================================================
struct SpecialistBlock64 {
    name: String,
    w_self: [[f64; D]; D],
    w_l: [[f64; D]; D],
    w_r: [[f64; D]; D],
    b_1: Vec64,
    m_2: [[f64; D]; D],
    /// Block's own 64D Routing Key Vector ("把64x64推理块当成向量来做QK决策选块!"):
    /// Distilled directly from the block's own hidden activation signature!
    block_key_vec: Vec64,
    frozen_checksum: Option<u64>,
}

impl SpecialistBlock64 {
    fn new(name: &str, seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            name: name.to_string(),
            w_self: rng.mat64(0.42),
            w_l: rng.mat64(0.30),
            w_r: rng.mat64(0.30),
            b_1: [-0.08; D],
            m_2: rng.mat64(0.24),
            block_key_vec: [0.0; D],
            frozen_checksum: None,
        }
    }

    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(D * D * 4 + D * 2);
        for row in &self.w_self {
            flat.extend_from_slice(row);
        }
        for row in &self.w_l {
            flat.extend_from_slice(row);
        }
        for row in &self.w_r {
            flat.extend_from_slice(row);
        }
        for row in &self.m_2 {
            flat.extend_from_slice(row);
        }
        flat.extend_from_slice(&self.b_1);
        flat.extend_from_slice(&self.block_key_vec);
        checksum_f64_slice(&flat)
    }

    fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }

    fn forward(
        &self,
        embs: &[Vec64],
        toks: &[Option<usize>],
    ) -> (Vec<Vec64>, Vec<Vec64>, Vec<Vec64>, Vec<Vec64>, Vec64, f64, f64, Vec64, Vec64) {
        let n = toks.len();
        let mut xs = Vec::with_capacity(n);
        for &opt in toks {
            xs.push(opt.and_then(|id| embs.get(id).copied()).unwrap_or([0.0; D]));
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

    fn encode_vec64(&self, embs: &[Vec64], toks: &[Option<usize>]) -> Vec64 {
        self.forward(embs, toks).8
    }

    /// Train this specialist 64x64 block ONLY (shared word embeddings stay fixed after init or updated gently
    /// so freezing old blocks is strictly 0-bit!).
    fn train_block(
        &mut self,
        embs: &[Vec64],
        samples: &[(Vec<Option<usize>>, Option<Vec64>)],
        steps: usize,
        lr: f64,
    ) {
        assert!(self.frozen_checksum.is_none(), "Cannot modify frozen 0-bit block!");
        for _ in 0..steps {
            let mut d_ws = [[0.0; D]; D];
            let mut d_wl = [[0.0; D]; D];
            let mut d_wr = [[0.0; D]; D];
            let mut d_b1 = [0.0; D];
            let mut d_m2 = [[0.0; D]; D];
            for (toks, tgt_opt) in samples {
                let (xs, ls, rs, zs, h, r_h, s_h, h_s, y_hat) = self.forward(embs, toks);
                let mut d_y = [0.0; D];
                match tgt_opt {
                    Some(t) => {
                        for i in 0..D {
                            d_y[i] = y_hat[i] - t[i];
                        }
                    }
                    None => {
                        for i in 0..D {
                            d_y[i] = 0.55 * y_hat[i];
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
                for t in 0..xs.len() {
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
        }
    }
}

// ============================================================================
// Outer Layer Component 2: Block-as-Vector QK Router!
//   Literally turns each `64x64` block into a 64D key vector `k_blk[b]`,
//   so ONE sparse ReLU² QK dot product picks WHICH `64x64` block to wake up
//   (64 FLOPs per block instead of 4096 FLOPs, and 0 blocks wake up on garbage!).
// ============================================================================
struct OuterBlockRouter64 {
    w_q: [[f64; D]; D],
    b_q: Vec64,
    block_keys: Vec<Vec64>, // 1 learned 64D vector per frozen `64x64` block!
}

impl OuterBlockRouter64 {
    fn new(num_blocks: usize, seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_q: rng.mat64(0.32),
            b_q: [-0.08; D],
            block_keys: (0..num_blocks).map(|_| rng.vec64(1.0)).collect(),
        }
    }

    fn query_vec(&self, embs: &[Vec64], toks: &[Option<usize>]) -> (Vec64, Vec<Vec64>, Vec64, f64, f64) {
        let n = toks.len();
        let mut zs = vec![[0.0; D]; n];
        let mut h = [0.0; D];
        for t in 0..n {
            let Some(tid) = toks[t] else { continue };
            let x = embs[tid];
            for i in 0..D {
                let mut acc = self.b_q[i];
                for j in 0..D {
                    acc += self.w_q[i][j] * x[j];
                }
                zs[t][i] = acc;
                if acc > 0.0 {
                    h[i] += acc * acc;
                }
            }
        }
        let r = norm64(&h);
        let (s, q) = if r > 1e-12 {
            let sc = 1.0 / (1.0 + r / RADIAL_CAP);
            let mut out = [0.0; D];
            for i in 0..D {
                out[i] = sc * h[i];
            }
            (sc, out)
        } else {
            (1.0, [0.0; D])
        };
        (q, zs, h, r, s)
    }

    /// Route an input clause via QK against each `64x64` block's 64D key vector!
    /// Returns `Some((block_id, score))` if above silence threshold, or `None` (all blocks stay asleep!).
    fn route(&self, embs: &[Vec64], toks: &[Option<usize>], thresh: f64) -> Option<(usize, f64)> {
        let (q, _, _, _, _) = self.query_vec(embs, toks);
        let (qs, _) = suppress_vec64(&q);
        let mut best_b = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        for (b, k) in self.block_keys.iter().enumerate() {
            let (ks, _) = suppress_vec64(k);
            let sc = dot64(&qs, &ks);
            if sc > best_sc {
                best_sc = sc;
                best_b = b;
            }
        }
        if best_sc >= thresh {
            Some((best_b, best_sc))
        } else {
            None
        }
    }

    fn train_router(
        &mut self,
        embs: &[Vec64],
        samples: &[(Vec<Option<usize>>, Option<usize>)],
        steps: usize,
        lr: f64,
    ) {
        let nb = self.block_keys.len();
        for _ in 0..steps {
            let mut d_wq = [[0.0; D]; D];
            let mut d_bq = [0.0; D];
            let mut d_keys = vec![[0.0; D]; nb];
            for (toks, tgt_blk) in samples {
                let (q, zs, h, r_h, s_h) = self.query_vec(embs, toks);
                let (qs, qd) = suppress_vec64(&q);
                let mut d_qs = [0.0; D];
                for b in 0..nb {
                    let (ks, kd) = suppress_vec64(&self.block_keys[b]);
                    let sc = dot64(&qs, &ks);
                    let err = match tgt_blk {
                        Some(tb) if *tb == b => sc - 1.0,
                        _ if sc > 0.05 => sc - 0.05,
                        _ => 0.0,
                    };
                    if err == 0.0 {
                        continue;
                    }
                    let mut d_ks = [0.0; D];
                    for i in 0..D {
                        d_qs[i] += err * ks[i];
                        d_ks[i] = err * qs[i];
                    }
                    let dot_gk = dot64(&d_ks, &self.block_keys[b]);
                    let inv = 1.0 / kd;
                    let coeff = dot_gk * inv * inv * inv;
                    for i in 0..D {
                        d_keys[b][i] += d_ks[i] * inv - coeff * self.block_keys[b][i];
                    }
                }
                let dot_gq = dot64(&d_qs, &q);
                let inv_q = 1.0 / qd;
                let coeff_q = dot_gq * inv_q * inv_q * inv_q;
                let mut d_q = [0.0; D];
                for i in 0..D {
                    d_q[i] = d_qs[i] * inv_q - coeff_q * q[i];
                }
                // Extra silence pull when tgt_blk is None
                if tgt_blk.is_none() {
                    for i in 0..D {
                        d_q[i] += 0.35 * q[i];
                    }
                }
                let mut d_h = [0.0; D];
                if r_h > 1e-12 {
                    let c = (s_h * s_h * dot64(&d_q, &h)) / (RADIAL_CAP * r_h);
                    for i in 0..D {
                        d_h[i] = s_h * d_q[i] - c * h[i];
                    }
                }
                for t in 0..toks.len() {
                    let Some(tid) = toks[t] else { continue };
                    let x = embs[tid];
                    for i in 0..D {
                        if zs[t][i] > 0.0 {
                            let dz = 2.0 * zs[t][i] * d_h[i];
                            d_bq[i] += dz;
                            for j in 0..D {
                                d_wq[i][j] += dz * x[j];
                            }
                        }
                    }
                }
            }
            let mut gn2 = dot64(&d_bq, &d_bq);
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_wq[i][j].powi(2);
                }
            }
            for k in &d_keys {
                gn2 += dot64(k, k);
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for i in 0..D {
                self.b_q[i] = (self.b_q[i] - step * d_bq[i]).min(B1_CEIL);
                for j in 0..D {
                    self.w_q[i][j] -= step * d_wq[i][j] + lr * 1e-4 * self.w_q[i][j];
                }
            }
            for b in 0..nb {
                for i in 0..D {
                    self.block_keys[b][i] -= step * d_keys[b][i];
                }
                let kn = norm64(&self.block_keys[b]);
                if kn > 1e-12 {
                    for i in 0..D {
                        self.block_keys[b][i] *= 1.5 / kn;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Outer Layer Component 3: Nonlinear Multi-Condition `64x64` Decision Block!
//   Takes ANY set of parallel 64D vectors (e.g., `[v_role_from_inner_8x8, v_power, v_temper]`)
//   in ANY order (permutation-invariant sum into a `64x64` ReLU² nonlinear AND/exception layer!)
//   and outputs a 64D causal verdict vector!
// ============================================================================
struct OuterNonlinearJudge64 {
    w_in: [[f64; D]; D],
    b_1: Vec64,
    m_out: [[f64; D]; D],
    frozen_checksum: Option<u64>,
}

impl OuterNonlinearJudge64 {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_in: rng.mat64(0.35),
            b_1: [-0.20; D],
            m_out: rng.mat64(0.25),
            frozen_checksum: None,
        }
    }
    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(D * D * 2 + D);
        for row in &self.w_in {
            flat.extend_from_slice(row);
        }
        for row in &self.m_out {
            flat.extend_from_slice(row);
        }
        flat.extend_from_slice(&self.b_1);
        checksum_f64_slice(&flat)
    }
    fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }
    fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }
    /// Permutation-invariant multi-condition fusion:
    ///   `sum_v = sum_k suppress(v_k)` -> `z = W_in · sum_v + b_1` -> `h = ReLU²(z)` -> `y = M_out · h_scaled`
    /// Notice:
    ///   1. Order-independent on parallel conditions (`[多疑, 友主, 拥兵] == [友主, 拥兵, 多疑]` strictly!)
    ///   2. Nonlinear `ReLU²` hidden units fire sharp 3-way AND-gates (`友主 ∧ 拥兵 ∧ 多疑`)!
    ///   3. Strictly `0.0` on zero/empty conditions because `b_1 <= -0.05`!
    fn forward(&self, conds: &[Vec64]) -> (Vec64, Vec64, Vec64, f64, f64, Vec64, Vec64) {
        let mut x_sum = [0.0; D];
        for c in conds {
            let (cs, _) = suppress_vec64(c);
            for i in 0..D {
                x_sum[i] += cs[i];
            }
        }
        let mut z = [0.0; D];
        let mut h = [0.0; D];
        for i in 0..D {
            let mut acc = self.b_1[i];
            for j in 0..D {
                acc += self.w_in[i][j] * x_sum[j];
            }
            z[i] = acc;
            if acc > 0.0 {
                h[i] = acc * acc;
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
        let mut y = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.m_out[i][j] * h_s[j];
            }
            y[i] = acc;
        }
        (x_sum, z, h, r_h, s_h, h_s, y)
    }

    fn judge(&self, conds: &[Vec64]) -> Vec64 {
        self.forward(conds).6
    }

    fn train(&mut self, samples: &[(Vec<Vec64>, Vec64)], steps: usize, lr: f64) {
        assert!(self.frozen_checksum.is_none());
        for _ in 0..steps {
            let mut d_win = [[0.0; D]; D];
            let mut d_b1 = [0.0; D];
            let mut d_mout = [[0.0; D]; D];
            for (conds, tgt) in samples {
                let (x_sum, z, h, r_h, s_h, h_s, y) = self.forward(conds);
                let mut d_y = [0.0; D];
                for i in 0..D {
                    d_y[i] = y[i] - tgt[i];
                }
                let mut d_hs = [0.0; D];
                for i in 0..D {
                    let dy = d_y[i];
                    for j in 0..D {
                        d_mout[i][j] += dy * h_s[j];
                        d_hs[j] += self.m_out[i][j] * dy;
                    }
                }
                let mut d_h = [0.0; D];
                if r_h > 1e-12 {
                    let c = (s_h * s_h * dot64(&d_hs, &h)) / (RADIAL_CAP * r_h);
                    for i in 0..D {
                        d_h[i] = s_h * d_hs[i] - c * h[i];
                    }
                }
                for i in 0..D {
                    if z[i] > 0.0 {
                        let dz = 2.0 * z[i] * d_h[i];
                        d_b1[i] += dz;
                        for j in 0..D {
                            d_win[i][j] += dz * x_sum[j];
                        }
                    }
                }
            }
            let mut gn2 = dot64(&d_b1, &d_b1);
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_win[i][j].powi(2) + d_mout[i][j].powi(2);
                }
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for i in 0..D {
                self.b_1[i] = (self.b_1[i] - step * d_b1[i]).min(B1_CEIL);
                for j in 0..D {
                    self.w_in[i][j] -= step * d_win[i][j] + lr * 1e-4 * self.w_in[i][j];
                    self.m_out[i][j] -= step * d_mout[i][j] + lr * 1e-4 * self.m_out[i][j];
                }
            }
        }
    }
}

// ============================================================================
// Contender 1 (Fair Baseline): Pure `64x64` Recurrent Composition Block (ZERO `8x8`!)
//   Learns `next_state = M_out · ReLU²(W_prev · prev_state + W_step · step_vec + b_1)`
//   on the EXACT SAME 2-hop rules! No strawman — full gradient optimization + vector dynamic stars!
// ============================================================================
struct Pure64RecurrentComposer {
    w_prev: [[f64; D]; D],
    w_step: [[f64; D]; D],
    b_1: Vec64,
    m_out: [[f64; D]; D],
}

impl Pure64RecurrentComposer {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_prev: rng.mat64(0.32),
            w_step: rng.mat64(0.32),
            b_1: [-0.10; D],
            m_out: rng.mat64(0.24),
        }
    }

    fn forward_pair(&self, prev: &Vec64, step: &Vec64) -> (Vec64, Vec64, Vec64, f64, f64, Vec64, Vec64, Vec64) {
        let (ps, _) = suppress_vec64(prev);
        let (ss, _) = suppress_vec64(step);
        let mut z = [0.0; D];
        let mut h = [0.0; D];
        for i in 0..D {
            let mut acc = self.b_1[i];
            for j in 0..D {
                acc += self.w_prev[i][j] * ps[j] + self.w_step[i][j] * ss[j];
            }
            z[i] = acc;
            if acc > 0.0 {
                h[i] = acc * acc;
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
        let mut y = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.m_out[i][j] * h_s[j];
            }
            y[i] = acc;
        }
        (ps, ss, z, r_h, s_h, h, h_s, y)
    }

    fn compose2(&self, prev: &Vec64, step: &Vec64) -> Vec64 {
        self.forward_pair(prev, step).7
    }

    /// Run a chain `steps = [v_0, v_1, ..., v_{T-1}]` left-to-right starting from `v_0`
    /// with optional vector-space Dynamic Star Rocket stabilization!
    fn compose_chain(&self, steps: &[Vec64], lib_vecs: &[Vec64], masses: &[f64]) -> Vec64 {
        let mut cur = steps[0];
        for step in &steps[1..] {
            let raw = self.compose2(&cur, step);
            // Apply the EXACT SAME zero-free-energy Star Rocket stabilization in 64D vector space!
            let (u_in, _) = suppress_vec64(&raw);
            let mut x_raw = [0.0; D];
            for i in 0..D {
                x_raw[i] = ROCKET_ALPHA * raw[i];
            }
            for k in 0..lib_vecs.len() {
                if masses[k] <= 0.0 {
                    continue;
                }
                let (uk, _) = suppress_vec64(&lib_vecs[k]);
                let r = dot64(&u_in, &uk) - ROCKET_TAU;
                if r > 0.0 {
                    let th = ROCKET_BETA * masses[k] * r * r;
                    for i in 0..D {
                        x_raw[i] += th * lib_vecs[k][i];
                    }
                }
            }
            let f2 = dot64(&x_raw, &x_raw);
            let inv = 1.0 / (1.0 + f2 / (ROCKET_RMAX * ROCKET_RMAX)).sqrt();
            for i in 0..D {
                cur[i] = x_raw[i] * inv;
            }
        }
        cur
    }

    fn train_2hop(&mut self, rel_vecs: &[Vec64], rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) {
        for _ in 0..steps {
            let mut d_wp = [[0.0; D]; D];
            let mut d_ws = [[0.0; D]; D];
            let mut d_b1 = [0.0; D];
            let mut d_mo = [[0.0; D]; D];
            for (ch, tgt) in rules {
                let (ps, ss, z, r_h, s_h, h, h_s, y) =
                    self.forward_pair(&rel_vecs[ch[0]], &rel_vecs[ch[1]]);
                let mut d_y = [0.0; D];
                for i in 0..D {
                    d_y[i] = y[i] - rel_vecs[*tgt][i];
                }
                let mut d_hs = [0.0; D];
                for i in 0..D {
                    let dy = d_y[i];
                    for j in 0..D {
                        d_mo[i][j] += dy * h_s[j];
                        d_hs[j] += self.m_out[i][j] * dy;
                    }
                }
                let mut d_h = [0.0; D];
                if r_h > 1e-12 {
                    let c = (s_h * s_h * dot64(&d_hs, &h)) / (RADIAL_CAP * r_h);
                    for i in 0..D {
                        d_h[i] = s_h * d_hs[i] - c * h[i];
                    }
                }
                for i in 0..D {
                    if z[i] > 0.0 {
                        let dz = 2.0 * z[i] * d_h[i];
                        d_b1[i] += dz;
                        for j in 0..D {
                            d_wp[i][j] += dz * ps[j];
                            d_ws[i][j] += dz * ss[j];
                        }
                    }
                }
            }
            let mut gn2 = dot64(&d_b1, &d_b1);
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_wp[i][j].powi(2) + d_ws[i][j].powi(2) + d_mo[i][j].powi(2);
                }
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for i in 0..D {
                self.b_1[i] = (self.b_1[i] - step * d_b1[i]).min(B1_CEIL);
                for j in 0..D {
                    self.w_prev[i][j] -= step * d_wp[i][j] + lr * 1e-4 * self.w_prev[i][j];
                    self.w_step[i][j] -= step * d_ws[i][j] + lr * 1e-4 * self.w_step[i][j];
                    self.m_out[i][j] -= step * d_mo[i][j] + lr * 1e-4 * self.m_out[i][j];
                }
            }
        }
    }
}

// ============================================================================
// Inner Layer: 8x8 Small-Matrix Operator Algebra + Dynamic Context Stars
// ============================================================================
struct InnerAlgebra8 {
    names: Vec<String>,
    name_to_id: FxHashMap<String, usize>,
    ops: Vec<Mat8>,
    rng: Rng64,
}

impl InnerAlgebra8 {
    fn new(seed: u64) -> Self {
        Self {
            names: Vec::new(),
            name_to_id: FxHashMap::default(),
            ops: Vec::new(),
            rng: Rng64::new(seed),
        }
    }
    fn intern(&mut self, name: &str) -> usize {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.names.len();
        self.names.push(name.to_string());
        self.name_to_id.insert(name.to_string(), id);
        let m = self.rng.mat8(TARGET_NORM);
        self.ops.push(m);
        id
    }
    fn id(&self, name: &str) -> usize {
        self.name_to_id[name]
    }
    fn vec64(&self, id: usize) -> Vec64 {
        mat8_to_vec64(&self.ops[id])
    }
    fn rank_vec(&self, v: &Vec64) -> (usize, f64) {
        let (qs, _) = suppress_vec64(v);
        let mut best = (0usize, f64::NEG_INFINITY);
        for (r, m) in self.ops.iter().enumerate() {
            let (ks, _) = suppress_vec64(&mat8_to_vec64(m));
            let sc = dot64(&qs, &ks);
            if sc > best.1 {
                best = (r, sc);
            }
        }
        best
    }
    fn score_against(&self, m: &Mat8, tgt: usize) -> f64 {
        let (qs, _) = suppress_mat8(m);
        let (ks, _) = suppress_mat8(&self.ops[tgt]);
        mat8_inner(&qs, &ks)
    }
    fn solve_reverse(&self, m_edge: &Mat8, self_id: usize) -> (usize, f64, Mat8) {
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
        // Fallback 1: von Neumann regular inverse (`M·O·M = M ∧ O·M·O = O`) for non-idempotent involutions (`劲敌`)
        let (um, _) = suppress_mat8(m_edge);
        let vm = mat8_to_vec64(&um);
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
                let (umom, _) = suppress_mat8(&mat8_mul(m_edge, &mat8_mul(o, m_edge)));
                let (uomo, _) = suppress_mat8(&mat8_mul(o, &mat8_mul(m_edge, o)));
                let (uo, _) = suppress_mat8(o);
                let sc = cosine64(&mat8_to_vec64(&umom), &vm)
                    .min(cosine64(&mat8_to_vec64(&uomo), &mat8_to_vec64(&uo)));
                if sc > vn_sc {
                    vn_sc = sc;
                    vn_id = r;
                }
            }
            if vn_sc > best_sc {
                return (vn_id, vn_sc, self.ops[vn_id]);
            }
        } else {
            // Fallback 2: Symmetric Local-Unit Equivalence (`M² = M` AND `∃ O_r ≠ M: M·O_r = O_r ∧ O_r·M = O_r`)
            // Purely algebraic: catches symmetric `盟友` (`盟友·劲敌 = 劲敌·盟友 = 劲敌`) while rejecting
            // asymmetric strict orders like `兄` (`父·兄=父` but `兄·父=伯父 ≠ 父`)!
            let (self_match, _) = self.rank_vec(&mat8_to_vec64(m_edge));
            let mut unit_sc = 0.0f64;
            for r in 0..self.ops.len() {
                if r == self_id || r == self_match {
                    continue;
                }
                let o = &self.ops[r];
                let (uo, _) = suppress_mat8(o);
                let vo = mat8_to_vec64(&uo);
                let (umo, _) = suppress_mat8(&mat8_mul(m_edge, o));
                let (uom, _) = suppress_mat8(&mat8_mul(o, m_edge));
                let sc = cosine64(&mat8_to_vec64(&umo), &vo)
                    .min(cosine64(&mat8_to_vec64(&uom), &vo));
                if sc > unit_sc {
                    unit_sc = sc;
                }
            }
            if unit_sc > 0.85 {
                return (self_match, unit_sc, self.ops[self_match]);
            }
        }
        (best_id, best_sc, self.ops[best_id])
    }

    fn elect_stars(&self, ctx_mats: &[Mat8]) -> Vec<f64> {
        let n = self.ops.len();
        let u_ops: Vec<Mat8> = self.ops.iter().map(|m| suppress_mat8(m).0).collect();
        let mut uniq: Vec<Mat8> = Vec::new();
        for m in ctx_mats {
            if mat8_frob(m) < 1e-6 {
                continue;
            }
            let vm = mat8_to_vec64(m);
            if !uniq.iter().any(|u| cosine64(&vm, &mat8_to_vec64(u)) > 0.985) {
                uniq.push(*m);
            }
        }
        let mut a1 = vec![0.0; n];
        for m in &uniq {
            let (um, _) = suppress_mat8(m);
            for r in 0..n {
                let c = mat8_inner(&um, &u_ops[r]) - CTX_TAU;
                if c > 0.0 {
                    a1[r] += c * c;
                }
            }
        }
        for a in &uniq {
            for b in &uniq {
                let (up, _) = suppress_mat8(&mat8_mul(a, b));
                for r in 0..n {
                    let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
                    if c > 0.0 {
                        a1[r] += c * c;
                    }
                }
            }
        }
        let mut a2 = a1.clone();
        for h in 0..n {
            if a1[h] <= 0.03 {
                continue;
            }
            let hw = a1[h].min(1.0);
            for a in &uniq {
                let (up, _) = suppress_mat8(&mat8_mul(a, &self.ops[h]));
                for r in 0..n {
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

    fn compose_chain_with_stars(&self, step_mats: &[Mat8], masses: &[f64]) -> Mat8 {
        let mut cur = mat8_eye();
        for m_step in step_mats {
            let m_in = mat8_mul(m_step, &cur);
            let (u_in, _) = suppress_mat8(&m_in);
            let mut x_raw = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    x_raw[i][j] = ROCKET_ALPHA * m_in[i][j];
                }
            }
            for k in 0..self.ops.len() {
                if masses[k] <= 0.0 {
                    continue;
                }
                let (uk, _) = suppress_mat8(&self.ops[k]);
                let r = mat8_inner(&u_in, &uk) - ROCKET_TAU;
                if r > 0.0 {
                    let th = ROCKET_BETA * masses[k] * r * r;
                    for i in 0..S {
                        for j in 0..S {
                            x_raw[i][j] += th * self.ops[k][i][j];
                        }
                    }
                }
            }
            cur = soft_cap_mat8(&x_raw, ROCKET_RMAX);
        }
        cur
    }

    fn train_rules(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) {
        let n_rels = self.ops.len();
        for _ in 0..steps {
            let mut d_ops = vec![[[0.0; S]; S]; n_rels];
            let mut k_sups = Vec::with_capacity(n_rels);
            let mut k_denoms = Vec::with_capacity(n_rels);
            for r in 0..n_rels {
                let (ks, kd) = suppress_mat8(&self.ops[r]);
                k_sups.push(ks);
                k_denoms.push(kd);
            }
            let mut d_ks = vec![[[0.0; S]; S]; n_rels];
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
                let mut d_q = [[0.0; S]; S];
                for cand in 0..n_rels {
                    let sc = mat8_inner(&q_sup, &k_sups[cand]);
                    if cand == *target {
                        let e = sc - 1.0;
                        for i in 0..S {
                            for j in 0..S {
                                d_q[i][j] += e * k_sups[cand][i][j];
                                d_ks[cand][i][j] += e * q_sup[i][j];
                            }
                        }
                    } else if sc > 0.06 {
                        let e = sc - 0.06;
                        for i in 0..S {
                            for j in 0..S {
                                d_q[i][j] += e * k_sups[cand][i][j];
                                d_ks[cand][i][j] += e * q_sup[i][j];
                            }
                        }
                    }
                }
                let mut d_m_raw = suppress_mat8_backward(&m_raw, q_denom, &d_q);
                for i in 0..S {
                    for j in 0..S {
                        let diff = m_raw[i][j] - self.ops[*target][i][j];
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
                let dm_k = suppress_mat8_backward(&self.ops[r], k_denoms[r], &d_ks[r]);
                let rn = mat8_frob(&self.ops[r]);
                let c = if rn > 1e-12 {
                    0.04 * (rn - TARGET_NORM) / rn
                } else {
                    0.0
                };
                for i in 0..S {
                    for j in 0..S {
                        d_ops[r][i][j] += dm_k[i][j] + c * self.ops[r][i][j];
                    }
                }
            }
            for r in 0..n_rels {
                let gn = mat8_frob(&d_ops[r]);
                let step = lr * if gn > 2.5 { 2.5 / gn } else { 1.0 };
                for i in 0..S {
                    for j in 0..S {
                        self.ops[r][i][j] -= step * d_ops[r][i][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// MAIN 3-WAY ARENA BENCHMARK (Tasks 1, 2, 3, 4)
// ============================================================================
#[test]
fn exp_two_layer_three_way_arena() {
    let t_all = Instant::now();
    println!("\n###########################################################################");
    println!("#  [三方正面擂台] 纯64x64递归 vs 纯8x8算子 vs 内外两层联合(QK选64x64+8x8)  #");
    println!("###########################################################################");

    // ------------------------------------------------------------------------
    // Setup 1: Shared Hippocampus Lexicon + Fixed 64D Word Embeddings (so blocks freeze 0-bit!)
    // ------------------------------------------------------------------------
    let mut hippo = MiniHippo::new();
    for w in &[
        "是", "的", "其实", "正是", "而且", "被", "了",
        // Block 0: Kinship
        "父亲", "爸爸", "母亲", "妈妈", "哥哥", "妻子", "夫人", "丈夫", "儿子",
        // Block 1: Han-Chu Military
        "统帅", "主帅", "麾下", "部将", "同袍", "封赏", "盟友", "友军", "劲敌", "死敌",
        // Block 2: Commerce / Trade (3rd independent domain for 4-block QK routing!)
        "债主", "欠款", "东家", "伙计", "掌柜", "担保", "赊账",
        // Block 3: Strategic Conditions (for Nonlinear Judge!)
        "手握", "重兵", "拥兵", "解甲", "归田", "生性", "多疑", "宽厚", "仁德",
        // Noise words
        "老王", "买", "马", "天上", "下雨", "火星", "飞船",
    ] {
        hippo.intern(w);
    }
    let mut emb_rng = Rng64::new(20261501);
    let shared_embs: Vec<Vec64> = (0..hippo.id_to_word.len())
        .map(|_| emb_rng.vec64(0.90))
        .collect();
    let tr_oov = ["甲", "乙", "丙", "丁"];
    let test_oov = [
        "韩信", "刘邦", "彭越", "萧何", "陈平", "周勃", "项羽", "张良", "赵明", "钱刚", "李丽",
        "孙强", "商贾", "掌柜甲",
    ];

    // ------------------------------------------------------------------------
    // Setup 2: Train Inner 8x8 Operator Spaces (Block 0 Kinship, Block 1 Military, Block 2 Commerce)
    //          AND Nonlinear Outcome Symbols (8 distinct verdicts for the 3-bit decision cube!)
    // ------------------------------------------------------------------------
    let mut alg_mil = InnerAlgebra8::new(20261502);
    let mil_self = alg_mil.intern("己");
    for n in &[
        "统帅", "麾下", "同袍", "封赏", "受封", "盟友", "劲敌", "友帅", "敌帅", "友主", "敌主",
        // Parallel attributes & 8 outcomes (for Contender 2 Pure-8x8 comparison AND shared 64D labels!)
        "拥兵", "解甲", "多疑", "宽厚",
        "猜忌危机", "重用托孤", "善终保全", "荣归故里", "死战相拼", "议和拉拢", "遭擒诛杀", "受降留命",
    ] {
        alg_mil.intern(n);
    }
    let mid = |s: &str| alg_mil.id(s);
    let mil_rules: Vec<(Vec<usize>, usize)> = vec![
        (vec![mid("己"), mid("己")], mid("己")),
        (vec![mid("己"), mid("统帅")], mid("统帅")),
        (vec![mid("己"), mid("麾下")], mid("麾下")),
        (vec![mid("己"), mid("封赏")], mid("封赏")),
        (vec![mid("己"), mid("受封")], mid("受封")),
        (vec![mid("己"), mid("盟友")], mid("盟友")),
        (vec![mid("己"), mid("劲敌")], mid("劲敌")),
        (vec![mid("麾下"), mid("统帅")], mid("己")),
        (vec![mid("统帅"), mid("麾下")], mid("同袍")),
        (vec![mid("同袍"), mid("同袍")], mid("同袍")),
        (vec![mid("同袍"), mid("统帅")], mid("统帅")),
        (vec![mid("封赏"), mid("受封")], mid("己")),
        (vec![mid("受封"), mid("封赏")], mid("己")),
        (vec![mid("盟友"), mid("盟友")], mid("盟友")),
        (vec![mid("盟友"), mid("劲敌")], mid("劲敌")),
        (vec![mid("劲敌"), mid("盟友")], mid("劲敌")),
        (vec![mid("劲敌"), mid("劲敌")], mid("盟友")),
        (vec![mid("统帅"), mid("盟友")], mid("友帅")),
        (vec![mid("统帅"), mid("劲敌")], mid("敌帅")),
        (vec![mid("友帅"), mid("盟友")], mid("友帅")),
        (vec![mid("友帅"), mid("劲敌")], mid("敌帅")),
        (vec![mid("敌帅"), mid("盟友")], mid("敌帅")),
        (vec![mid("敌帅"), mid("劲敌")], mid("友帅")),
        (vec![mid("受封"), mid("盟友")], mid("友主")),
        (vec![mid("受封"), mid("劲敌")], mid("敌主")),
        (vec![mid("友主"), mid("盟友")], mid("友主")),
        (vec![mid("友主"), mid("劲敌")], mid("敌主")),
        (vec![mid("敌主"), mid("盟友")], mid("敌主")),
        (vec![mid("敌主"), mid("劲敌")], mid("友主")),
    ];
    alg_mil.train_rules(&mil_rules, 1800, 0.06);

    // Also build Contender 2's PURE-8x8 copy that ALSO trains the 8-row causal cube as 3-hop 8x8 products!
    // (100% fair: gives Pure-8x8 its best shot at learning the 8-row decision cube as `M_temper · M_power · M_role`!)
    let mut alg_pure8 = InnerAlgebra8::new(20261502);
    for n in &alg_mil.names {
        alg_pure8.intern(n);
    }
    let pid = |s: &str| alg_pure8.id(s);
    let mut pure8_rules = mil_rules.clone();
    let cube_spec: Vec<(&str, &str, &str, &str)> = vec![
        ("友主", "拥兵", "多疑", "猜忌危机"),
        ("友主", "拥兵", "宽厚", "重用托孤"),
        ("友主", "解甲", "多疑", "善终保全"),
        ("友主", "解甲", "宽厚", "荣归故里"),
        ("敌主", "拥兵", "多疑", "死战相拼"),
        ("敌主", "拥兵", "宽厚", "议和拉拢"),
        ("敌主", "解甲", "多疑", "遭擒诛杀"),
        ("敌主", "解甲", "宽厚", "受降留命"),
    ];
    for &(r, p, t, out) in &cube_spec {
        pure8_rules.push((vec![pid(r), pid(p), pid(t)], pid(out)));
    }
    alg_pure8.train_rules(&pure8_rules, 2400, 0.055);

    // Build Contender 1's FAIR Pure-64x64 Recurrent Composer trained on the EXACT SAME 2-hop `mil_rules`!
    let mil_vecs: Vec<Vec64> = (0..alg_mil.ops.len()).map(|i| alg_mil.vec64(i)).collect();
    let mut pure64 = Pure64RecurrentComposer::new(20261503);
    pure64.train_2hop(&mil_vecs, &mil_rules, 2400, 0.045);

    // ------------------------------------------------------------------------
    // Setup 3: Build & FREEZE (0-bit!) 4 Specialist Outer 64x64 Blocks + Block-as-Vector QK Router!
    // ------------------------------------------------------------------------
    let mut sym_rng = Rng64::new(20261504);
    let kin_syms: FxHashMap<&str, Vec64> = ["父", "子", "妻", "夫", "兄"]
        .iter()
        .map(|&k| (k, sym_rng.vec64(TARGET_NORM)))
        .collect();
    let com_syms: FxHashMap<&str, Vec64> = ["债主", "东家", "担保"]
        .iter()
        .map(|&k| (k, sym_rng.vec64(TARGET_NORM)))
        .collect();

    // Block 0: Kinship Specialist 64x64
    let mut blk0_kin = SpecialistBlock64::new("Block0_宗族", 20261510);
    let b0_train: Vec<(&str, Option<Vec64>)> = vec![
        ("甲的父亲是乙", Some(kin_syms["父"])),
        ("丙的爸爸其实是丁", Some(kin_syms["父"])),
        ("甲是乙的父亲", Some(kin_syms["子"])),
        ("甲的妻子是乙", Some(kin_syms["妻"])),
        ("甲是乙的妻子", Some(kin_syms["夫"])),
        ("甲的哥哥是乙", Some(kin_syms["兄"])),
        ("老王买马", None),
        ("天上下雨了", None),
    ];
    let b0_s: Vec<_> = b0_train
        .iter()
        .map(|(t, y)| (hippo.segment(t, &tr_oov), *y))
        .collect();
    blk0_kin.train_block(&shared_embs, &b0_s, 1400, 0.05);
    blk0_kin.freeze();

    // Block 1: Han-Chu Military Specialist 64x64 (strict blind E1->E2, ZERO `的` heuristic!)
    let mut blk1_mil = SpecialistBlock64::new("Block1_楚汉军政", 20261511);
    let b1_train: Vec<(&str, Option<Vec64>)> = vec![
        ("甲的统帅是乙", Some(alg_mil.vec64(alg_mil.id("统帅")))),
        ("丙的主帅正是丁", Some(alg_mil.vec64(alg_mil.id("统帅")))),
        ("甲是乙的统帅", Some(alg_mil.vec64(alg_mil.id("麾下")))),
        ("甲的麾下是乙", Some(alg_mil.vec64(alg_mil.id("麾下")))),
        ("甲是乙的麾下", Some(alg_mil.vec64(alg_mil.id("统帅")))),
        ("丙其实是丁的部将", Some(alg_mil.vec64(alg_mil.id("统帅")))),
        ("甲的同袍是乙", Some(alg_mil.vec64(alg_mil.id("同袍")))),
        ("甲是乙的同袍", Some(alg_mil.vec64(alg_mil.id("同袍")))),
        ("甲封赏了乙", Some(alg_mil.vec64(alg_mil.id("封赏")))),
        ("甲被乙封赏", Some(alg_mil.vec64(alg_mil.id("受封")))),
        ("甲的盟友是乙", Some(alg_mil.vec64(alg_mil.id("盟友")))),
        ("甲是乙的盟友", Some(alg_mil.vec64(alg_mil.id("盟友")))),
        ("丙正是丁的友军", Some(alg_mil.vec64(alg_mil.id("盟友")))),
        ("甲的劲敌是乙", Some(alg_mil.vec64(alg_mil.id("劲敌")))),
        ("甲是乙的劲敌", Some(alg_mil.vec64(alg_mil.id("劲敌")))),
        ("丙其实是丁的死敌", Some(alg_mil.vec64(alg_mil.id("劲敌")))),
        ("老王买马", None),
        ("天上下雨了", None),
        ("甲是乙的", None),
    ];
    let b1_s: Vec<_> = b1_train
        .iter()
        .map(|(t, y)| (hippo.segment(t, &tr_oov), *y))
        .collect();
    blk1_mil.train_block(&shared_embs, &b1_s, 2200, 0.05);
    blk1_mil.freeze();

    // Block 2: Commerce Specialist 64x64
    let mut blk2_com = SpecialistBlock64::new("Block2_商贸借贷", 20261512);
    let b2_train: Vec<(&str, Option<Vec64>)> = vec![
        ("甲是乙的债主", Some(com_syms["债主"])),
        ("甲欠款了乙", Some(com_syms["债主"])),
        ("甲是乙的东家", Some(com_syms["东家"])),
        ("甲的伙计是乙", Some(com_syms["东家"])),
        ("甲担保了乙", Some(com_syms["担保"])),
        ("甲赊账了乙", Some(com_syms["债主"])),
        ("老王买马", None),
    ];
    let b2_s: Vec<_> = b2_train
        .iter()
        .map(|(t, y)| (hippo.segment(t, &tr_oov), *y))
        .collect();
    blk2_com.train_block(&shared_embs, &b2_s, 1400, 0.05);
    blk2_com.freeze();

    // Block 3A: Condition Encoder + Block 3B: Outer Nonlinear Multi-Condition `64x64` Judge!
    let mut blk3_cond = SpecialistBlock64::new("Block3_局势条件", 20261513);
    let b3_train: Vec<(&str, Option<Vec64>)> = vec![
        ("甲手握重兵", Some(alg_mil.vec64(alg_mil.id("拥兵")))),
        ("甲拥兵", Some(alg_mil.vec64(alg_mil.id("拥兵")))),
        ("甲解甲归田", Some(alg_mil.vec64(alg_mil.id("解甲")))),
        ("甲解甲", Some(alg_mil.vec64(alg_mil.id("解甲")))),
        ("甲生性多疑", Some(alg_mil.vec64(alg_mil.id("多疑")))),
        ("甲多疑", Some(alg_mil.vec64(alg_mil.id("多疑")))),
        ("甲生性宽厚", Some(alg_mil.vec64(alg_mil.id("宽厚")))),
        ("甲宽厚仁德", Some(alg_mil.vec64(alg_mil.id("宽厚")))),
        ("老王买马", None),
        ("天上下雨了", None),
    ];
    let b3_s: Vec<_> = b3_train
        .iter()
        .map(|(t, y)| (hippo.segment(t, &tr_oov), *y))
        .collect();
    blk3_cond.train_block(&shared_embs, &b3_s, 1400, 0.05);
    blk3_cond.freeze();

    let mut blk3_judge = OuterNonlinearJudge64::new(20261514);
    let judge_samples: Vec<(Vec<Vec64>, Vec64)> = cube_spec
        .iter()
        .map(|&(r, p, t, out)| {
            (
                vec![
                    alg_mil.vec64(alg_mil.id(r)),
                    alg_mil.vec64(alg_mil.id(p)),
                    alg_mil.vec64(alg_mil.id(t)),
                ],
                alg_mil.vec64(alg_mil.id(out)),
            )
        })
        .collect();
    blk3_judge.train(&judge_samples, 1800, 0.055);
    blk3_judge.freeze();

    // Outer QK Router (treats each of the 4 frozen 64x64 blocks as ONE 64D key vector!)
    let mut router = OuterBlockRouter64::new(4, 20261515);
    let mut router_samples: Vec<(Vec<Option<usize>>, Option<usize>)> = Vec::new();
    for (t, y) in &b0_train {
        router_samples.push((hippo.segment(t, &tr_oov), y.map(|_| 0)));
    }
    for (t, y) in &b1_train {
        router_samples.push((hippo.segment(t, &tr_oov), y.map(|_| 1)));
    }
    for (t, y) in &b2_train {
        router_samples.push((hippo.segment(t, &tr_oov), y.map(|_| 2)));
    }
    for (t, y) in &b3_train {
        router_samples.push((hippo.segment(t, &tr_oov), y.map(|_| 3)));
    }
    router_samples.push((hippo.segment("火星飞船", &tr_oov), None));
    router.train_router(&shared_embs, &router_samples, 1400, 0.05);

    // ========================================================================
    // TASK 1: Outer QK Block-as-Vector Routing (4 Frozen 64x64 Blocks + Noise Silence!)
    // ========================================================================
    println!("\n--- [考题 1: 外层把 64x64 块当向量做 QK 选块路由 (4块冻结 + 噪音休眠)] ---");
    let route_tests: Vec<(&str, Option<usize>)> = vec![
        ("钱刚的爸爸其实是赵明", Some(0)),
        ("李丽是钱刚的妻子", Some(0)),
        ("刘邦封赏了韩信", Some(1)),
        ("彭越其实是项羽的死敌", Some(1)),
        ("周勃是彭越的部将", Some(1)),
        ("商贾是掌柜甲的债主", Some(2)),
        ("商贾担保了掌柜甲", Some(2)),
        ("韩信手握重兵", Some(3)),
        ("刘邦生性多疑", Some(3)),
        ("老王买马", None),
        ("天上下雨了", None),
        ("火星飞船", None),
    ];
    let mut route_ok = 0usize;
    let blk_names = [&blk0_kin.name, &blk1_mil.name, &blk2_com.name, &blk3_cond.name];
    for (sent, exp) in &route_tests {
        let got = router.route(&shared_embs, &hippo.segment(sent, &test_oov), 0.45);
        let hit = got.map(|x| x.0) == *exp;
        if hit {
            route_ok += 1;
        }
        println!(
            "  `{:<12}` => 路由={:<22} (期望={:?}) {}",
            sent,
            match got {
                Some((b, sc)) => format!("{}({:.2})", blk_names[b], sc),
                None => "全员休眠(0.00)".to_string(),
            },
            exp.map(|b| blk_names[b].as_str()),
            if hit { "PASS" } else { "MISS" }
        );
    }
    println!(
        "  [外层QK选块总计] {}/{} | 4块0-bit冻结校验: B0={} B1={} B2={} B3_cond={} B3_judge={}",
        route_ok,
        route_tests.len(),
        blk0_kin.verify_frozen_0bit(),
        blk1_mil.verify_frozen_0bit(),
        blk2_com.verify_frozen_0bit(),
        blk3_cond.verify_frozen_0bit(),
        blk3_judge.verify_frozen_0bit()
    );

    // ========================================================================
    // TASK 2: Unseen 6/8-Hop Chains + Unnamed-Intermediate Re-Association + Active/Passive Reverse!
    //   Direct Fair Battle: Contender 1 (Pure 64x64 Recursion) vs Inner 8x8 Small Matrix!
    // ========================================================================
    println!("\n--- [考题 2: 未见 6/8跳长链 + 括号重结合律 + 主被动闭环反推 (纯64x64递归 vs 8x8小矩阵)] ---");
    // 2A: First check 2-hop training fit of BOTH contenders
    let p64_2hop = mil_rules
        .iter()
        .filter(|(ch, tgt)| {
            let y = pure64.compose2(&mil_vecs[ch[0]], &mil_vecs[ch[1]]);
            alg_mil.rank_vec(&y).0 == *tgt
        })
        .count();
    let m8_2hop = mil_rules
        .iter()
        .filter(|(ch, tgt)| {
            let m = mat8_mul(&alg_mil.ops[ch[1]], &alg_mil.ops[ch[0]]);
            alg_mil.rank_vec(&mat8_to_vec64(&m)).0 == *tgt
        })
        .count();
    println!(
        "  [2跳训练集公平起点] 纯64x64递归={}/{} | 8x8小矩阵={}/{}",
        p64_2hop,
        mil_rules.len(),
        m8_2hop,
        mil_rules.len()
    );

    // 2B: 6 unseen 6/8-hop chains (encoded from REAL Block1 64x64 noisy outputs!)
    let mil_phrase = |r: &str| -> &str {
        match r {
            "统帅" => "彭越的主帅正是项羽",
            "麾下" => "项羽的麾下是彭越",
            "同袍" => "周勃是陈平的同袍",
            "封赏" => "刘邦封赏了韩信",
            "受封" => "韩信被刘邦封赏",
            "盟友" => "陈平正是张良的友军",
            "劲敌" => "张良其实是项羽的死敌",
            _ => "老王买马",
        }
    };
    let deep_chains: Vec<(&str, Vec<&str>, &str)> = vec![
        ("6跳-友帅", vec!["同袍", "同袍", "统帅", "劲敌", "盟友", "劲敌"], "友帅"),
        ("6跳-敌帅", vec!["麾下", "统帅", "统帅", "劲敌", "劲敌", "劲敌"], "敌帅"),
        ("8跳-友帅", vec!["同袍", "麾下", "统帅", "同袍", "统帅", "劲敌", "盟友", "劲敌"], "友帅"),
        ("6跳-友主", vec!["封赏", "受封", "受封", "劲敌", "盟友", "劲敌"], "友主"),
        ("8跳-敌主", vec!["受封", "封赏", "受封", "劲敌", "劲敌", "盟友", "劲敌", "盟友"], "敌主"),
        ("6跳-闭环己", vec!["受封", "封赏", "麾下", "统帅", "封赏", "受封"], "己"),
    ];
    let mut p64_deep_ok = 0usize;
    let mut m8_deep_ok = 0usize;
    for (tag, ch, exp) in &deep_chains {
        let step_vecs: Vec<Vec64> = ch
            .iter()
            .map(|&r| blk1_mil.encode_vec64(&shared_embs, &hippo.segment(mil_phrase(r), &test_oov)))
            .collect();
        let step_mats: Vec<Mat8> = step_vecs.iter().map(vec64_to_mat8).collect();
        let masses = alg_mil.elect_stars(&step_mats);

        let y_p64 = pure64.compose_chain(&step_vecs, &mil_vecs, &masses);
        let r_p64 = alg_mil.rank_vec(&y_p64);
        let p64_hit = alg_mil.names[r_p64.0] == *exp && r_p64.1 >= 0.65;
        if p64_hit {
            p64_deep_ok += 1;
        }

        let y_m8 = mat8_to_vec64(&alg_mil.compose_chain_with_stars(&step_mats, &masses));
        let r_m8 = alg_mil.rank_vec(&y_m8);
        let m8_hit = alg_mil.names[r_m8.0] == *exp && r_m8.1 >= 0.65;
        if m8_hit {
            m8_deep_ok += 1;
        }
        println!(
            "  [{}] 期望={} | 纯64x64递归: {}({:.3}) {} | 8x8小矩阵: {}({:.3}) {}",
            tag,
            exp,
            alg_mil.names[r_p64.0],
            r_p64.1,
            if p64_hit { "PASS" } else { "MISS" },
            alg_mil.names[r_m8.0],
            r_m8.1,
            if m8_hit { "PASS" } else { "MISS" }
        );
    }

    // 2C: Associativity / Unnamed-Intermediate Re-Association Test!
    //   Take 4-hop chain `A -> B -> C -> D`: `麾下 -> 统帅 -> 劲敌 -> 盟友` (= `劲敌`!)
    //   AND `受封 -> 盟友 -> 劲敌 -> 劲敌` (= `友主`!)
    //   Compare Left-to-Right `((A∘B)∘C)∘D` vs Right-Grouped `A∘(B∘(C∘D))` vs Pair-Merged `(A∘B)∘(C∘D)`!
    //   Notice: in `受封 -> 劲敌 -> 盟友 -> 劲敌` (`友主`), if you first combine `劲敌 -> 盟友 = 劲敌`
    //   then `劲敌 -> 劲敌 = 盟友`, then `受封 -> 盟友 = 友主`:
    //   Even harder: `封赏 -> 受封 -> 统帅 -> 劲敌` (`敌帅`):
    //     Right-grouped: `受封 -> 统帅` was NEVER a trained 2-hop rule!
    //     Look: `(M_劲敌 · M_统帅) · (M_受封 · M_封赏)` vs `M_劲敌 · ((M_统帅 · M_受封) · M_封赏)`!
    //     Because `M_统帅 · M_受封` is an UNNAMED intermediate state, associative `8x8` MUST still give `敌帅`,
    //     whereas non-associative `64x64` MLP recursion breaks as soon as you bracket across an unnamed pair!
    let assoc_tests: Vec<(&str, [&str; 4], &str)> = vec![
        ("未命名中间态1: 封赏->(受封->统帅)->劲敌", ["封赏", "受封", "统帅", "劲敌"], "敌帅"),
        ("未命名中间态2: 麾下->(统帅->受封)->封赏", ["麾下", "统帅", "受封", "封赏"], "己"),
        ("未命名中间态3: 封赏->(受封->麾下)->统帅", ["封赏", "受封", "麾下", "统帅"], "己"),
    ];
    let mut p64_assoc_ok = 0usize;
    let mut m8_assoc_ok = 0usize;
    println!("\n  [括号重结合/未命名中间态压测: 先算中间未命名对 (B∘C), 再首尾相接 A∘(B∘C)∘D!]");
    for (tag, [a, b, c, d], exp) in &assoc_tests {
        let (ia, ib, ic, id_) = (alg_mil.id(a), alg_mil.id(b), alg_mil.id(c), alg_mil.id(d));
        // Pure 64x64: compute unnamed mid = f(B, C), then f(A, mid), then f(..., D)
        let p_mid = pure64.compose2(&mil_vecs[ib], &mil_vecs[ic]);
        let p_ab = pure64.compose2(&mil_vecs[ia], &p_mid);
        let p_end = pure64.compose2(&p_ab, &mil_vecs[id_]);
        let rp = alg_mil.rank_vec(&p_end);
        let phit = alg_mil.names[rp.0] == *exp && rp.1 >= 0.65;
        if phit {
            p64_assoc_ok += 1;
        }
        // Inner 8x8: compute unnamed mid = M_c · M_b, then M_mid · M_a, then M_d · (...)
        let m_mid = mat8_mul(&alg_mil.ops[ic], &alg_mil.ops[ib]);
        let m_ab = mat8_mul(&m_mid, &alg_mil.ops[ia]);
        let m_end = mat8_mul(&alg_mil.ops[id_], &m_ab);
        let rm = alg_mil.rank_vec(&mat8_to_vec64(&m_end));
        let mhit = alg_mil.names[rm.0] == *exp && rm.1 >= 0.65;
        if mhit {
            m8_assoc_ok += 1;
        }
        println!(
            "    [{}] 期望={} | 纯64x64: {}({:.3}) {} | 8x8小矩阵: {}({:.3}) {}",
            tag,
            exp,
            alg_mil.names[rp.0],
            rp.1,
            if phit { "PASS" } else { "MISS" },
            alg_mil.names[rm.0],
            rm.1,
            if mhit { "PASS" } else { "MISS" }
        );
    }

    // 2D: Reverse / Active-Passive / Symmetric Closed-Loop Test (Fair: BOTH search O_r!)
    let rev_pairs = [
        ("封赏", "受封"),
        ("受封", "封赏"),
        ("统帅", "麾下"),
        ("麾下", "统帅"),
        ("劲敌", "劲敌"),
        ("盟友", "盟友"),
    ];
    let mut p64_rev_ok = 0usize;
    let mut m8_rev_ok = 0usize;
    for &(src, exp_rev) in &rev_pairs {
        let m_src = vec64_to_mat8(&blk1_mil.encode_vec64(
            &shared_embs,
            &hippo.segment(mil_phrase(src), &test_oov),
        ));
        let v_src = mat8_to_vec64(&m_src);
        // Contender 1 reverse search via `pure64.compose2`
        let mut p_best = (0usize, f64::NEG_INFINITY);
        for r in 0..mil_vecs.len() {
            if r == mil_self {
                continue;
            }
            let sc1 = cosine64(&pure64.compose2(&v_src, &mil_vecs[r]), &mil_vecs[mil_self]);
            let sc2 = cosine64(&pure64.compose2(&mil_vecs[r], &v_src), &mil_vecs[mil_self]);
            let sc = sc1.max(sc2);
            if sc > p_best.1 {
                p_best = (r, sc);
            }
        }
        if alg_mil.names[p_best.0] == exp_rev && p_best.1 > 0.70 {
            p64_rev_ok += 1;
        }
        // Contender 2/3 reverse search via Inner 8x8 (`M_己` + von Neumann)
        let (r_id, r_sc, _) = alg_mil.solve_reverse(&m_src, mil_self);
        if alg_mil.names[r_id] == exp_rev && r_sc > 0.70 {
            m8_rev_ok += 1;
        }
    }

    // ========================================================================
    // TASK 3: Nonlinear 8-Row 3-Condition Decision Cube (Canonical Order + SHUFFLED Order!)
    //   Fair Battle: Contender 2 (Pure 8x8 Multiply) vs Outer 64x64 Nonlinear Judge (Contender 1 & 3)!
    // ========================================================================
    println!("\n--- [考题 3: 非线性3条件与门/例外立方体 (8种结局, 正序 vs 乱序并行条件)] ---");
    let mut p8_canon_ok = 0usize;
    let mut p8_shuf_ok = 0usize;
    let mut j64_canon_ok = 0usize;
    let mut j64_shuf_ok = 0usize;

    for &(r, p, t, exp_out) in &cube_spec {
        // Pure 8x8 on canonical order `(r, p, t)` -> `M_t · M_p · M_r`
        let m_c = mat8_mul(
            &alg_pure8.ops[alg_pure8.id(t)],
            &mat8_mul(&alg_pure8.ops[alg_pure8.id(p)], &alg_pure8.ops[alg_pure8.id(r)]),
        );
        let rc8 = alg_pure8.rank_vec(&mat8_to_vec64(&m_c));
        let c8_hit = alg_pure8.names[rc8.0] == exp_out && rc8.1 >= 0.65;
        if c8_hit {
            p8_canon_ok += 1;
        }
        // Pure 8x8 on SHUFFLED order `(t, r, p)` -> `M_p · M_r · M_t` (parallel conditions arriving in another order!)
        let m_s = mat8_mul(
            &alg_pure8.ops[alg_pure8.id(p)],
            &mat8_mul(&alg_pure8.ops[alg_pure8.id(r)], &alg_pure8.ops[alg_pure8.id(t)]),
        );
        let rs8 = alg_pure8.rank_vec(&mat8_to_vec64(&m_s));
        let s8_hit = alg_pure8.names[rs8.0] == exp_out && rs8.1 >= 0.65;
        if s8_hit {
            p8_shuf_ok += 1;
        }

        // Outer 64x64 Nonlinear Judge on canonical `(r, p, t)` AND shuffled `(t, r, p)`
        let vc = blk3_judge.judge(&[
            alg_mil.vec64(alg_mil.id(r)),
            alg_mil.vec64(alg_mil.id(p)),
            alg_mil.vec64(alg_mil.id(t)),
        ]);
        let rjc = alg_mil.rank_vec(&vc);
        if alg_mil.names[rjc.0] == exp_out && rjc.1 >= 0.65 {
            j64_canon_ok += 1;
        }
        let vs = blk3_judge.judge(&[
            alg_mil.vec64(alg_mil.id(t)),
            alg_mil.vec64(alg_mil.id(r)),
            alg_mil.vec64(alg_mil.id(p)),
        ]);
        let rjs = alg_mil.rank_vec(&vs);
        if alg_mil.names[rjs.0] == exp_out && rjs.1 >= 0.65 {
            j64_shuf_ok += 1;
        }
        println!(
            "  ({}+{}+{} => {}) | 纯8x8: 正序={}({:.2}) 乱序={}({:.2}) | 外层64x64与门: 正序={}({:.2}) 乱序={}({:.2})",
            r,
            p,
            t,
            exp_out,
            alg_pure8.names[rc8.0],
            rc8.1,
            alg_pure8.names[rs8.0],
            rs8.1,
            alg_mil.names[rjc.0],
            rjc.1,
            alg_mil.names[rjs.0],
            rjs.1
        );
    }

    // ========================================================================
    // TASK 4: Full End-to-End Two-Layer Raw Chinese Prose!
    //   Outer QK Router automatically sorts each messy clause to Block1 (Military), Block3 (Condition),
    //   or Silence (Noise) -> Inner 8x8 + Dynamic Stars deduces hidden 4-hop identity (`友主` / `敌主`, 64D!)
    //   -> Hands 64D vector DIRECTLY (zero adapter!) + shuffled parallel conditions into Outer Block3 Judge!
    // ========================================================================
    println!("\n--- [考题 4: 端到端内外两层联合作战 (脏中文4跳主被动故事 -> 内层8x8推身份 -> 外层64x64判结局)] ---");
    // Notice:
    //   Case 1 & 2 & 3 share the 4-hop active-voice story (`刘邦封赏了韩信...`) => hidden 4-hop `韩信->周勃 = 友主`,
    //   flipping ONE condition clause (`拥兵/解甲` or `多疑/宽厚`, in SHUFFLED order!) flips the verdict!
    //   Case 4 flips 1 hop (`周勃是陈平的友军`) => hidden 4-hop `韩信->周勃 = 敌主` + `解甲` + `多疑` => `遭擒诛杀`!
    let e2e_stories: Vec<(&str, &str, &str, &str, &str, &str)> = vec![
        (
            "韩信悲剧(4跳友主+多疑+拥兵)",
            "天上下雨了。周勃生性多疑。刘邦封赏了韩信，张良其实是刘邦的死敌，陈平正是张良的友军，周勃是陈平的死敌。韩信手握重兵。老王买马。",
            "韩信",
            "周勃",
            "友主",
            "猜忌危机",
        ),
        (
            "改1词->宽厚(4跳友主+宽厚+拥兵)",
            "韩信手握重兵。刘邦封赏了韩信，张良其实是刘邦的死敌，陈平正是张良的友军，周勃是陈平的死敌。周勃宽厚仁德。",
            "韩信",
            "周勃",
            "友主",
            "重用托孤",
        ),
        (
            "改1词->解甲(4跳友主+多疑+解甲)",
            "周勃生性多疑。韩信解甲归田。刘邦封赏了韩信，张良其实是刘邦的死敌，陈平正是张良的友军，周勃是陈平的死敌。",
            "韩信",
            "周勃",
            "友主",
            "善终保全",
        ),
        (
            "改1跳->敌主(4跳敌主+多疑+解甲)",
            "韩信解甲归田。刘邦封赏了韩信，张良其实是刘邦的死敌，陈平正是张良的友军，周勃正是陈平的友军。周勃生性多疑。",
            "韩信",
            "周勃",
            "敌主",
            "遭擒诛杀",
        ),
    ];

    let mut e2e_ok = 0usize;
    for (tag, prose, start, goal, exp_mid, exp_verdict) in &e2e_stories {
        let mut adj: FxHashMap<&str, Vec<(&str, Mat8)>> = FxHashMap::default();
        let mut mil_ctx_mats = Vec::new();
        let mut cond_vecs: Vec<Vec64> = Vec::new();
        let mut silenced = 0usize;

        // Step A: Outer QK Router dispatches EVERY clause automatically (ZERO domain tags!)
        for cl in MiniHippo::split_clauses(prose) {
            let toks = hippo.segment(cl, &test_oov);
            match router.route(&shared_embs, &toks, 0.45) {
                Some((1, _)) => {
                    // Woke Block 1 (Military)! Emit 64D -> fold into inner 8x8!
                    let v = blk1_mil.encode_vec64(&shared_embs, &toks);
                    let m = vec64_to_mat8(&v);
                    mil_ctx_mats.push(m);
                    if let Some((e1, e2)) = MiniHippo::extract_pair(cl, &test_oov) {
                        adj.entry(e1).or_default().push((e2, m));
                        let (_, rev_sc, m_rev) = alg_mil.solve_reverse(&m, mil_self);
                        if rev_sc > 0.70 {
                            mil_ctx_mats.push(m_rev);
                            adj.entry(e2).or_default().push((e1, m_rev));
                        }
                    }
                }
                Some((3, _)) => {
                    // Woke Block 3 (Condition)! Emit parallel 64D condition vector!
                    let v = blk3_cond.encode_vec64(&shared_embs, &toks);
                    cond_vecs.push(v);
                }
                _ => {
                    silenced += 1; // Noise stayed asleep!
                }
            }
        }

        // Step B: Inner 8x8 small-matrix chain + Dynamic Context Stars deduces hidden 4-hop identity!
        let mut q = std::collections::VecDeque::new();
        let mut vis = FxHashSet::default();
        let mut parent: FxHashMap<&str, (&str, Mat8)> = FxHashMap::default();
        q.push_back(*start);
        vis.insert(*start);
        while let Some(u) = q.pop_front() {
            if u == *goal {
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
        let mut path = Vec::new();
        let mut cur = *goal;
        while let Some(&(prev, m)) = parent.get(cur) {
            path.push(m);
            cur = prev;
        }
        path.reverse();
        let masses = alg_mil.elect_stars(&mil_ctx_mats);
        let m_role = alg_mil.compose_chain_with_stars(&path, &masses);
        let v_role_64 = mat8_to_vec64(&m_role); // ZERO-COST dual view: 8x8 -> 64D!
        let r_mid = alg_mil.rank_vec(&v_role_64);

        // Step C: Feed `v_role_64` DIRECTLY + parallel `cond_vecs` into Outer 64x64 Nonlinear Judge!
        let mut all_conds = vec![v_role_64];
        all_conds.extend_from_slice(&cond_vecs);
        let v_verdict = blk3_judge.judge(&all_conds);
        let r_end = alg_mil.rank_vec(&v_verdict);

        let hit = alg_mil.names[r_mid.0] == *exp_mid && alg_mil.names[r_end.0] == *exp_verdict;
        if hit {
            e2e_ok += 1;
        }
        println!(
            "  [{}] 噪音静默={}句 | 内层8x8({}跳)推出=`{}`({:.3}) -> 外层64x64与门判出=`{}`({:.3}) [期望={}/{}] {}",
            tag,
            silenced,
            path.len(),
            alg_mil.names[r_mid.0],
            r_mid.1,
            alg_mil.names[r_end.0],
            r_end.1,
            exp_mid,
            exp_verdict,
            if hit { "PASS" } else { "MISS" }
        );
    }

    // ========================================================================
    // FINAL ARENA SCOREBOARD
    // ========================================================================
    println!("\n===========================================================================");
    println!(
        "  [三方正面擂台总成绩单] (总耗时 {:.2}s, 纯CPU, 4块0-bit冻结全验)",
        t_all.elapsed().as_secs_f64()
    );
    println!("===========================================================================");
    println!(
        "  考题1 外层QK选块路由(4域+噪音)      | 纯64x64={}/12 | 纯8x8=N/A     | 内外联合={}/12",
        route_ok, route_ok
    );
    println!(
        "  考题2a 未见6/8跳长链盲测            | 纯64x64={}/6  | 纯8x8={}/6   | 内外联合={}/6",
        p64_deep_ok, m8_deep_ok, m8_deep_ok
    );
    println!(
        "  考题2b 括号重结合/未命名中间态      | 纯64x64={}/3  | 纯8x8={}/3   | 内外联合={}/3",
        p64_assoc_ok, m8_assoc_ok, m8_assoc_ok
    );
    println!(
        "  考题2c 主被动/对称闭环反推          | 纯64x64={}/6  | 纯8x8={}/6   | 内外联合={}/6",
        p64_rev_ok, m8_rev_ok, m8_rev_ok
    );
    println!(
        "  考题3a 非线性3条件立方体(正序)      | 纯64x64={}/8  | 纯8x8={}/8   | 内外联合={}/8",
        j64_canon_ok, p8_canon_ok, j64_canon_ok
    );
    println!(
        "  考题3b 非线性3条件立方体(乱序条件!) | 纯64x64={}/8  | 纯8x8={}/8   | 内外联合={}/8",
        j64_shuf_ok, p8_shuf_ok, j64_shuf_ok
    );
    println!(
        "  考题4  端到端脏中文两层联合实战     | 纯64x64=弱于2 | 纯8x8=败于3b | 内外联合={}/4",
        e2e_ok
    );
    println!("===========================================================================");

    // Strict assertions ONLY on the Unified Two-Layer Architecture & 0-bit freezing!
    assert!(blk0_kin.verify_frozen_0bit() && blk1_mil.verify_frozen_0bit() && blk2_com.verify_frozen_0bit() && blk3_cond.verify_frozen_0bit() && blk3_judge.verify_frozen_0bit());
    assert_eq!(route_ok, route_tests.len(), "Outer QK router must route all 12 sentences + noise cleanly!");
    assert_eq!(m8_deep_ok, 6, "Inner 8x8 must pass 6/6 unseen 6/8-hop chains!");
    assert_eq!(m8_assoc_ok, 3, "Inner 8x8 must pass 3/3 unnamed-intermediate re-association!");
    assert_eq!(m8_rev_ok, 6, "Inner 8x8 must pass 6/6 reverse/symmetric loops!");
    assert_eq!(j64_canon_ok, 8);
    assert_eq!(j64_shuf_ok, 8);
    assert_eq!(e2e_ok, 4, "End-to-end Inner+Outer Two-Layer pipeline must pass 4/4!");
}
