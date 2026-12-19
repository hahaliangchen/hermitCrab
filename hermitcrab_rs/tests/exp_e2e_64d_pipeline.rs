//! Isolated End-to-End Stitched Pipeline Prototype:
//!   Raw Chinese Natural Language Sentences (with OOV names, filler words, distractors,
//!   out-of-order clauses, and real Shiji 173-unit historical text!)
//!     -> [Stage 1] Hippocampus (Exact dedup, entity-path routing, vernacular evidence recall, answer phrasing)
//!     -> [Stage 2] Bottom 64x64 Pure-Vector Sentence Encoder (O(n) bidirectional field + ReLU² + min-norm)
//!                  emitting an 8x8 (= 64D) continuous relation operator `M_hat`
//!     -> [Stage 3] Seam Ablation:
//!                  Mode A (Analog): directly multiply noisy continuous `M_hat_k * ... * M_hat_1`
//!                  Mode B (Attractor Cleanup): snap `M_hat` to nearest resonant crystallized `M[@R]` before multiplying
//!     -> [Stage 4] Top 8x8 Operator Algebra + Soft Magnitude Suppression + Top-Level QK
//!                  + Gödel `min` Spotlight Intersection + Cycle-Consistency Lie/Contradiction Detector
//!     -> [Stage 5] Hippocampus Natural-Language Output (Reasoning core NEVER generates text!)

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const S: usize = 8;
const D: usize = S * S; // 64
const RADIAL_CAP: f64 = 8.0;
const B1_CEIL: f64 = -0.05;
const Y_L2_REG: f64 = 0.015;
const SUPPRESS_EPS: f64 = 0.25;
const TARGET_NORM: f64 = 2.2;

type Mat8 = [[f64; S]; S];
type Vec64 = [f64; D];

// ============================================================================
// Deterministic PRNG & Shared 64D / 8x8 Math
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

// ============================================================================
// Stage 1: Lightweight Hippocampus (Lexicon Self-Segmentation + Clause Split
//   + Exact Dedup + Entity-Graph Path Finder + Vernacular Evidence Recall)
// ============================================================================
struct HippoE2E {
    word_to_id: FxHashMap<String, usize>,
    id_to_word: Vec<String>,
    lexicon: FxHashSet<String>,
    /// Verbatim Shiji vernacular quotes keyed by entity name for grounded evidence output.
    entity_quotes: FxHashMap<String, Vec<String>>,
}

impl HippoE2E {
    fn new() -> Self {
        Self {
            word_to_id: FxHashMap::default(),
            id_to_word: Vec::new(),
            lexicon: FxHashSet::default(),
            entity_quotes: FxHashMap::default(),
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

    fn lookup(&self, w: &str) -> Option<usize> {
        self.word_to_id.get(w).copied()
    }

    /// Split a raw Chinese paragraph into clauses on natural punctuation.
    fn split_clauses(text: &str) -> Vec<String> {
        text.split(|c| matches!(c, '，' | '。' | '；' | '？' | '！' | ',' | '.' | ';' | '?' | '!'))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Greedy longest-match segmentation over Hippocampus vocabulary (unknown spans fall back
    /// cleanly to 2-char entity chunks or chars, never crashing or collapsing into <UNK>!).
    fn segment_clause(&self, clause: &str, extra_entities: &[&str]) -> Vec<String> {
        let chars: Vec<char> = clause.chars().filter(|c| !c.is_whitespace()).collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut matched: Option<(String, usize)> = None;
            let max_len = 5.min(chars.len() - i);
            for len in (2..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if self.lexicon.contains(&cand) || extra_entities.contains(&cand.as_str()) {
                    matched = Some((cand, len));
                    break;
                }
            }
            if let Some((w, len)) = matched {
                out.push(w);
                i += len;
            } else {
                out.push(chars[i].to_string());
                i += 1;
            }
        }
        out
    }

    fn encode_tokens(&self, toks: &[String]) -> Vec<Option<usize>> {
        toks.iter().map(|t| self.lookup(t)).collect()
    }

    /// Pure Hippocampus entity-cooccurrence path finder (BFS over clauses sharing entity names):
    /// Given a raw Chinese multi-sentence story with distractors and shuffled clause order,
    /// find the shortest ordered clause chain linking `start_entity -> end_entity`!
    fn find_clause_chain(
        clauses: &[String],
        entities: &[&str],
        start_ent: &str,
        end_ent: &str,
    ) -> Option<Vec<(usize, String, String)>> {
        // For each clause, record which entities appear in it (and their char positions)
        let mut adj: FxHashMap<String, Vec<(String, usize)>> = FxHashMap::default();
        for (idx, cl) in clauses.iter().enumerate() {
            let mut present: Vec<(usize, &str)> = Vec::new();
            for &e in entities {
                if let Some(pos) = cl.find(e) {
                    present.push((pos, e));
                }
            }
            if present.len() >= 2 {
                present.sort_by_key(|x| x.0);
                for i in 0..present.len() {
                    for j in 0..present.len() {
                        if i != j {
                            adj.entry(present[i].1.to_string())
                                .or_default()
                                .push((present[j].1.to_string(), idx));
                        }
                    }
                }
            }
        }

        // BFS from start_ent to end_ent
        let mut queue = std::collections::VecDeque::new();
        let mut visited: FxHashSet<String> = FxHashSet::default();
        // Store parent: node -> (prev_node, clause_idx)
        let mut parent: FxHashMap<String, (String, usize)> = FxHashMap::default();
        queue.push_back(start_ent.to_string());
        visited.insert(start_ent.to_string());

        while let Some(cur) = queue.pop_front() {
            if cur == end_ent {
                let mut path = Vec::new();
                let mut node = cur;
                while let Some((prev, cidx)) = parent.get(&node) {
                    path.push((*cidx, prev.clone(), node.clone()));
                    node = prev.clone();
                }
                path.reverse();
                return Some(path);
            }
            if let Some(neighbors) = adj.get(&cur) {
                for (nxt, cidx) in neighbors {
                    if visited.insert(nxt.clone()) {
                        parent.insert(nxt.clone(), (cur.clone(), *cidx));
                        queue.push_back(nxt.clone());
                    }
                }
            }
        }
        None
    }
}

// ============================================================================
// Stage 2: Bottom 64x64 Pure-Vector Sentence Encoder
//   Maps raw Chinese clauses directly into 64D (= 8x8) continuous vectors `y_hat`!
//   - O(n) bidirectional L/Self/R fields (skipping unseen OOV slots -> zero ghost amplification!)
//   - Two-layer `64x64 -> ReLU² -> RadialCap -> 64x64` (no residual mush, no Softmax, no averaging!)
// ============================================================================
struct SentenceEncoder64 {
    embeddings: Vec<Vec64>,
    w_self: [[f64; D]; D],
    w_l: [[f64; D]; D],
    w_r: [[f64; D]; D],
    b_1: Vec64,
    m_2: [[f64; D]; D],
    rng: Rng64,
}

struct EncCache {
    tokens: Vec<Option<usize>>,
    xs: Vec<Vec64>,
    ls: Vec<Vec64>,
    rs: Vec<Vec64>,
    zs: Vec<Vec64>,
    h: Vec64,
    r_h: f64,
    s_h: f64,
    h_s: Vec64,
    y_hat: Vec64,
}

impl SentenceEncoder64 {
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

    fn forward(&self, toks: &[Option<usize>]) -> EncCache {
        let n = toks.len();
        let mut xs = Vec::with_capacity(n);
        for &opt in toks {
            if let Some(id) = opt {
                if id < self.embeddings.len() {
                    xs.push(self.embeddings[id]);
                } else {
                    xs.push([0.0; D]);
                }
            } else {
                xs.push([0.0; D]);
            }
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
                continue; // Zero OOV ghost amplification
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

        EncCache {
            tokens: toks.to_vec(),
            xs,
            ls,
            rs,
            zs,
            h,
            r_h,
            s_h,
            h_s,
            y_hat,
        }
    }

    /// Backprop a given upstream `d_y_hat` into encoder weights and word embeddings.
    fn backward_into(
        &self,
        cache: &EncCache,
        d_y_hat: &Vec64,
        d_ws: &mut [[f64; D]; D],
        d_wl: &mut [[f64; D]; D],
        d_wr: &mut [[f64; D]; D],
        d_b1: &mut Vec64,
        d_m2: &mut [[f64; D]; D],
        d_emb: &mut FxHashMap<usize, Vec64>,
    ) {
        let mut d_hs = [0.0; D];
        for i in 0..D {
            let dy = d_y_hat[i];
            if dy == 0.0 {
                continue;
            }
            for j in 0..D {
                d_m2[i][j] += dy * cache.h_s[j];
                d_hs[j] += self.m_2[i][j] * dy;
            }
        }
        let mut d_h = [0.0; D];
        if cache.r_h > 1e-12 {
            let dot_gh = dot64(&d_hs, &cache.h);
            let coeff = (cache.s_h * cache.s_h * dot_gh) / (RADIAL_CAP * cache.r_h);
            for i in 0..D {
                d_h[i] = cache.s_h * d_hs[i] - coeff * cache.h[i];
            }
        }
        let n = cache.xs.len();
        let mut d_x = vec![[0.0; D]; n];
        let mut d_l = vec![[0.0; D]; n];
        let mut d_r = vec![[0.0; D]; n];
        for t in 0..n {
            if cache.tokens[t].is_none() {
                continue;
            }
            let mut d_z = [0.0; D];
            for i in 0..D {
                if cache.zs[t][i] > 0.0 {
                    d_z[i] = 2.0 * cache.zs[t][i] * d_h[i];
                    d_b1[i] += d_z[i];
                }
            }
            for i in 0..D {
                let dz = d_z[i];
                if dz == 0.0 {
                    continue;
                }
                for j in 0..D {
                    d_ws[i][j] += dz * cache.xs[t][j];
                    d_wl[i][j] += dz * cache.ls[t][j];
                    d_wr[i][j] += dz * cache.rs[t][j];
                    d_x[t][j] += self.w_self[i][j] * dz;
                    d_l[t][j] += self.w_l[i][j] * dz;
                    d_r[t][j] += self.w_r[i][j] * dz;
                }
            }
        }
        let mut suffix_dl = vec![[0.0; D]; n];
        if n >= 2 {
            for k in (0..n - 1).rev() {
                for j in 0..D {
                    suffix_dl[k][j] = suffix_dl[k + 1][j] + d_l[k + 1][j];
                }
            }
        }
        let mut prefix_dr = vec![[0.0; D]; n];
        for k in 1..n {
            for j in 0..D {
                prefix_dr[k][j] = prefix_dr[k - 1][j] + d_r[k - 1][j];
            }
        }
        for k in 0..n {
            if let Some(tid) = cache.tokens[k] {
                let e = d_emb.entry(tid).or_insert([0.0; D]);
                for j in 0..D {
                    e[j] += d_x[k][j] + suffix_dl[k][j] + prefix_dr[k][j];
                }
            }
        }
    }

    fn apply_step(
        &mut self,
        d_ws: &[[f64; D]; D],
        d_wl: &[[f64; D]; D],
        d_wr: &[[f64; D]; D],
        d_b1: &Vec64,
        d_m2: &[[f64; D]; D],
        d_emb: &FxHashMap<usize, Vec64>,
        lr: f64,
    ) {
        let mut gn2 = dot64(d_b1, d_b1);
        for i in 0..D {
            for j in 0..D {
                gn2 += d_ws[i][j] * d_ws[i][j]
                    + d_wl[i][j] * d_wl[i][j]
                    + d_wr[i][j] * d_wr[i][j]
                    + d_m2[i][j] * d_m2[i][j];
            }
        }
        for v in d_emb.values() {
            gn2 += dot64(v, v);
        }
        let gn = gn2.sqrt();
        let step = lr * if gn > 6.0 { 6.0 / gn } else { 1.0 };
        let wd = 1e-4;
        for i in 0..D {
            self.b_1[i] = (self.b_1[i] - step * d_b1[i]).min(B1_CEIL);
            for j in 0..D {
                self.w_self[i][j] -= step * d_ws[i][j] + lr * wd * self.w_self[i][j];
                self.w_l[i][j] -= step * d_wl[i][j] + lr * wd * self.w_l[i][j];
                self.w_r[i][j] -= step * d_wr[i][j] + lr * wd * self.w_r[i][j];
                self.m_2[i][j] -= step * d_m2[i][j] + lr * wd * self.m_2[i][j];
            }
        }
        for (&tid, g) in d_emb {
            let e = &mut self.embeddings[tid];
            for j in 0..D {
                e[j] -= step * g[j] + lr * wd * e[j];
            }
            let en = norm64(e);
            if en > 1.0 {
                for j in 0..D {
                    e[j] /= en;
                }
            }
        }
    }

    /// Train bottom 64x64 encoder to map natural-language Chinese clauses directly to their
    /// target 8x8 (=64D) relation operator matrix `target_mat` (and map distractor / glue-only
    /// sentences strictly to zero!).
    fn train_to_operators(
        &mut self,
        samples: &[(Vec<Option<usize>>, Option<Mat8>)], // None target => silence (0 matrix)!
        steps: usize,
        lr: f64,
    ) -> f64 {
        let mut last_loss = 0.0;
        for _ in 0..steps {
            let mut d_ws = [[0.0; D]; D];
            let mut d_wl = [[0.0; D]; D];
            let mut d_wr = [[0.0; D]; D];
            let mut d_b1 = [0.0; D];
            let mut d_m2 = [[0.0; D]; D];
            let mut d_emb: FxHashMap<usize, Vec64> = FxHashMap::default();
            let mut loss = 0.0;

            for (toks, target_opt) in samples {
                let cache = self.forward(toks);
                let mut d_y = [0.0; D];
                match target_opt {
                    Some(tgt_mat) => {
                        let tgt = mat8_to_vec64(tgt_mat);
                        for i in 0..D {
                            let diff = cache.y_hat[i] - tgt[i];
                            loss += 0.5 * diff * diff;
                            d_y[i] = diff;
                        }
                    }
                    None => {
                        // Distractor or bare glue sentence -> must output strict 0 matrix!
                        for i in 0..D {
                            loss += 0.5 * 0.5 * cache.y_hat[i] * cache.y_hat[i];
                            d_y[i] = 0.5 * cache.y_hat[i];
                        }
                    }
                }
                self.backward_into(
                    &cache, &d_y, &mut d_ws, &mut d_wl, &mut d_wr, &mut d_b1, &mut d_m2, &mut d_emb,
                );
            }
            self.apply_step(&d_ws, &d_wl, &d_wr, &d_b1, &d_m2, &d_emb, lr);
            last_loss = loss;
        }
        last_loss
    }
}

// ============================================================================
// Stage 3: Top-Level 8x8 Relation Operator Algebra + Soft Suppression + Top-Level QK
// ============================================================================
struct TopOperatorEngine {
    rel_names: Vec<String>,
    name_to_id: FxHashMap<String, usize>,
    ops: Vec<Mat8>,
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    rng: Rng64,
}

impl TopOperatorEngine {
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

    fn project_q(&self, m_sup: &Mat8) -> Vec64 {
        let v = mat8_to_vec64(m_sup);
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

    /// Rank any 8x8 matrix (continuous noisy `M_hat` OR composed multi-hop `M_合`) via Top-Level QK!
    fn rank_matrix(&self, mat: &Mat8) -> Vec<(usize, f64)> {
        let (q_sup, _) = suppress_mat8(mat);
        let q = self.project_q(&q_sup);
        let mut scored: Vec<(usize, f64)> = (0..self.ops.len())
            .map(|r| {
                let (k_sup, _) = suppress_mat8(&self.ops[r]);
                let k = self.project_k(&k_sup);
                (r, dot64(&q, &k))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    fn score_matrix_vs_rel(&self, mat: &Mat8, target_rel: usize) -> f64 {
        let (q_sup, _) = suppress_mat8(mat);
        let (k_sup, _) = suppress_mat8(&self.ops[target_rel]);
        dot64(&self.project_q(&q_sup), &self.project_k(&k_sup))
    }

    /// Compose an arbitrary list of continuous 8x8 matrices `[M_0, M_1, ..., M_{k-1}]`:
    ///   M_合 = M_{k-1} * ... * M_1 * M_0
    fn compose_mats(mats: &[Mat8]) -> Mat8 {
        if mats.is_empty() {
            return [[0.0; S]; S];
        }
        let mut cur = mat8_eye();
        for m in mats {
            cur = mat8_mul(m, &cur);
        }
        cur
    }

    /// Attractor Cleanup at the Seam (Mode B):
    /// If noisy `M_hat` strongly resonates with a crystallized operator `@R` (score >= `thresh`),
    /// snap it onto the clean crystallized `M[@R]` (like digital level-restoration in logic gates!).
    /// If `M_hat` is below threshold (unknown / distractor), return strict zero matrix!
    fn attractor_cleanup(&self, m_hat: &Mat8, thresh: f64) -> Option<(usize, f64, Mat8)> {
        if mat8_frob(m_hat) < 0.15 {
            return None;
        }
        let ranked = self.rank_matrix(m_hat);
        let (best_id, best_sc) = ranked[0];
        if best_sc >= thresh {
            Some((best_id, best_sc, self.ops[best_id]))
        } else {
            None
        }
    }

    /// Cycle Consistency Score: compares two 8x8 resultant paths `M_path1` and `M_path2`!
    /// High cosine (~0.95+) => 殊途同归 (self-consistent closed loop!);
    /// Low cosine (~0.0)    => 逻辑矛盾 / 抓出说谎者!
    fn cycle_consistency(&self, m_a: &Mat8, m_b: &Mat8) -> f64 {
        let (sa, _) = suppress_mat8(m_a);
        let (sb, _) = suppress_mat8(m_b);
        let va = mat8_to_vec64(&sa);
        let vb = mat8_to_vec64(&sb);
        cosine64(&va, &vb)
    }

    fn train_2hop_algebra(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) -> f64 {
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
                k_vecs.push(self.project_k(&ks));
                k_sups.push(ks);
                k_denoms.push(kd);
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
                let q_vec = self.project_q(&q_sup);
                let mut d_q_vec = [0.0; D];

                let sc_pos = dot64(&q_vec, &k_vecs[*target]);
                let err_pos = sc_pos - 1.0;
                total_loss += 0.5 * err_pos * err_pos;
                for i in 0..D {
                    d_q_vec[i] += err_pos * k_vecs[*target][i];
                    d_k_vecs[*target][i] += err_pos * q_vec[i];
                }
                for cand in 0..n_rels {
                    if cand == *target {
                        continue;
                    }
                    let sc = dot64(&q_vec, &k_vecs[cand]);
                    if sc > 0.05 {
                        let e = sc - 0.05;
                        total_loss += 0.5 * e * e;
                        for i in 0..D {
                            d_q_vec[i] += e * k_vecs[cand][i];
                            d_k_vecs[cand][i] += e * q_vec[i];
                        }
                    }
                }
                let q_in = mat8_to_vec64(&q_sup);
                let mut d_q_sup_vec = [0.0; D];
                for i in 0..D {
                    let g = d_q_vec[i];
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

                // Direct 8x8 algebraic closure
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
                    let diff = rn - TARGET_NORM;
                    total_loss += 0.5 * 0.04 * diff * diff;
                    let c = 0.04 * diff / rn;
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
                    let dq = self.w_q[i][j] - eye;
                    let dk = self.w_k[i][j] - eye;
                    total_loss += 0.5 * 0.08 * (dq * dq + dk * dk);
                    d_wq[i][j] += 0.08 * dq;
                    d_wk[i][j] += 0.08 * dk;
                }
            }
            let mut gn2 = 0.0;
            for dm in &d_ops {
                gn2 += mat8_frob2(dm);
            }
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_wq[i][j] * d_wq[i][j] + d_wk[i][j] * d_wk[i][j];
                }
            }
            let gn = gn2.sqrt();
            let step = lr * if gn > 6.0 { 6.0 / gn } else { 1.0 };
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
// Helper: Build & Train the Full E2E Natural-Language Kinship Engine
// ============================================================================
fn build_e2e_kinship_system() -> (HippoE2E, SentenceEncoder64, TopOperatorEngine) {
    let mut top = TopOperatorEngine::new(20261219);
    for n in &[
        "父", "母", "兄", "弟", "妻", "夫", "祖父", "外祖父", "伯父", "叔父", "舅父", "伯母",
        "叔母", "舅母",
    ] {
        top.intern(n);
    }
    let id = |s: &str| top.id(s);
    // Step A: Train Top 8x8 algebra ONLY on 18 two-hop rules (ZERO 3/4-hop examples!)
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
    ];
    let top_loss = top.train_2hop_algebra(&rules_2hop, 2200, 0.06);

    // Step B: Train Bottom 64x64 encoder on natural Chinese single-clause sentences
    // (including paraphrases, filler words, reversed word order, AND unrelated distractor clauses!)
    let mut hippo = HippoE2E::new();
    // Pre-register natural Chinese lexicon learned by Hippocampus during reading
    for w in &[
        "甲", "乙", "丙", "丁", "老王", "小李", "张大爷", "集市", "买", "匹马", "种", "三亩地",
        "是", "的", "其实", "正是", "亲", "父亲", "爸爸", "哥哥", "兄长", "弟弟", "妻子", "夫人",
        "母亲", "妈妈", "丈夫", "伯父", "叔父", "舅父", "伯母", "叔母", "舅母", "祖父", "外祖父",
        "叫", "关系", "在", "了", "很", "也", "而且", "并且", "呢", "呀",
    ] {
        hippo.intern(w);
    }

    let nl_train_clauses: Vec<(&str, Option<&str>)> = vec![
        // Natural paraphrases & filler variants for each basic relation (ZERO hardcoded rules!)
        ("甲是乙的父亲", Some("父")),
        ("丙其实是丁的爸爸", Some("父")),
        ("乙的父亲叫甲", Some("父")),
        ("甲是乙的哥哥", Some("兄")),
        ("丙正是丁的亲哥哥", Some("兄")),
        ("丁的兄长叫丙", Some("兄")),
        ("甲是乙的弟弟", Some("弟")),
        ("丙其实是丁的弟弟", Some("弟")),
        ("甲是乙的妻子", Some("妻")),
        ("丙正是丁的夫人", Some("妻")),
        ("乙的妻子叫甲", Some("妻")),
        ("甲是乙的母亲", Some("母")),
        ("丙其实是丁的妈妈", Some("母")),
        ("甲是乙的丈夫", Some("夫")),
        ("甲是乙的伯父", Some("伯父")),
        ("甲是乙的叔父", Some("叔父")),
        ("甲是乙的舅父", Some("舅父")),
        ("甲是乙的伯母", Some("伯母")),
        ("甲是乙的叔母", Some("叔母")),
        ("甲是乙的舅母", Some("舅母")),
        ("甲是乙的祖父", Some("祖父")),
        ("甲是乙的外祖父", Some("外祖父")),
        // Distractor & bare glue clauses -> must output strict 0 matrix!
        ("老王在集市买了一匹马", None),
        ("张大爷种了三亩地", None),
        ("甲是乙的", None),
        ("其实正是的呢", None),
        ("丙也是丁的", None),
    ];

    let mut samples = Vec::new();
    for (text, rel_opt) in &nl_train_clauses {
        let segs = hippo.segment_clause(text, &[]);
        let toks = hippo.encode_tokens(&segs);
        let tgt = rel_opt.map(|r| top.ops[top.id(r)]);
        samples.push((toks, tgt));
    }

    let mut enc = SentenceEncoder64::new(20261220);
    enc.ensure_vocab(hippo.id_to_word.len());
    let enc_loss = enc.train_to_operators(&samples, 1200, 0.05);
    println!(
        "[端到端初始化] 顶层8x8算子loss={:.4} | 底层64x64自然语言编码器loss={:.4} (词表={})",
        top_loss,
        enc_loss,
        hippo.id_to_word.len()
    );
    (hippo, enc, top)
}

// ============================================================================
// E2E-1, E2E-2, E2E-4, E2E-5: Full Natural-Language Seam Stress Test!
// ============================================================================
#[test]
fn exp_e2e_natural_language_seam_and_cycle_consistency() {
    println!("\n####################################################################");
    println!("#  [端到端缝合 E2E-1/2/4/5] 原始中文长故事 -> 64x64 -> 8x8 -> QK   #");
    println!("####################################################################");

    let (hippo, enc, top) = build_e2e_kinship_system();

    // Brand-new UNSEEN OOV character names (never appeared in training!)
    let oov_names = ["赵明", "钱刚", "孙强", "李丽", "周涛", "陈梅", "老王", "张大爷"];

    // ---- E2E-1: Raw Chinese 3-Hop & 4-Hop Stories (with unseen OOV names + fillers + paraphrases!) ----
    // Direct Seam Comparison:
    //   Mode A (Analog): multiply noisy continuous `M_hat` directly across 3-4 hops!
    //   Mode B (Attractor Cleanup): snap each clause's `M_hat` onto nearest resonant `@R` before multiplying!
    println!("\n--- [E2E-1 接缝核心对照] 方式A(连续带噪M_hat直接连乘) vs 方式B(吸引子整形清理后连乘) ---");
    let stories: Vec<(&str, &str, &str, &str, &str)> = vec![
        (
            "3跳+虚词+新名",
            "钱刚其实是赵明的亲哥哥，孙强是钱刚的爸爸，周涛正是孙强的哥哥。",
            "赵明",
            "周涛",
            "伯父",
        ),
        (
            "3跳+倒装语序",
            "赵明的父亲叫钱刚，孙强是钱刚的哥哥，孙强的妻子叫李丽。",
            "赵明",
            "李丽",
            "伯母",
        ),
        (
            "3跳+换称谓",
            "钱刚是赵明的爸爸，李丽正是钱刚的夫人，周涛其实是李丽的哥哥。",
            "赵明",
            "周涛",
            "舅父",
        ),
        (
            "4跳+全OOV新名",
            "钱刚是赵明的哥哥，孙强是钱刚的爸爸，李丽是孙强的夫人，周涛其实是李丽的哥哥。",
            "赵明",
            "周涛",
            "舅父",
        ),
        (
            "4跳+复杂链",
            "钱刚是赵明的父亲，钱刚的妻子叫李丽，李丽的兄长叫周涛，陈梅正是周涛的夫人。",
            "赵明",
            "陈梅",
            "舅母",
        ),
        (
            "4跳+叔母链",
            "钱刚其实是赵明的弟弟，孙强是钱刚的爸爸，周涛是孙强的弟弟，陈梅是周涛的妻子。",
            "赵明",
            "陈梅",
            "叔母",
        ),
    ];

    let mut analog_ok = 0usize;
    let mut attractor_ok = 0usize;

    for (tag, text, start_e, end_e, expected) in &stories {
        let clauses = HippoE2E::split_clauses(text);
        let path = HippoE2E::find_clause_chain(&clauses, &oov_names, start_e, end_e)
            .expect("Hippocampus entity chain must find path");

        let mut analog_mats = Vec::new();
        let mut clean_mats = Vec::new();
        let mut hop_fidelities = Vec::new();

        for (cidx, _from_e, _to_e) in &path {
            let segs = hippo.segment_clause(&clauses[*cidx], &oov_names);
            let toks = hippo.encode_tokens(&segs);
            let y_hat = enc.forward(&toks).y_hat;
            let m_hat = vec64_to_mat8(&y_hat);
            analog_mats.push(m_hat);

            if let Some((rid, sc, clean_m)) = top.attractor_cleanup(&m_hat, 0.45) {
                hop_fidelities.push(format!("{}({:.2})", top.rel_names[rid], sc));
                clean_mats.push(clean_m);
            } else {
                hop_fidelities.push("SILENT".to_string());
                clean_mats.push([[0.0; S]; S]);
            }
        }

        // Mode A: Pure Analog Continuous Multiplication
        let m_analog = TopOperatorEngine::compose_mats(&analog_mats);
        let rank_a = top.rank_matrix(&m_analog);
        let (a_top, a_sc) = rank_a[0];
        let a_hit = top.rel_names[a_top] == *expected;
        if a_hit {
            analog_ok += 1;
        }

        // Mode B: Attractor Cleanup Multiplication
        let m_clean = TopOperatorEngine::compose_mats(&clean_mats);
        let rank_b = top.rank_matrix(&m_clean);
        let (b_top, b_sc) = rank_b[0];
        let b_hit = top.rel_names[b_top] == *expected;
        if b_hit {
            attractor_ok += 1;
        }

        println!("  [{}] 问: {} -> {} (期望: {})", tag, start_e, end_e, expected);
        println!("    各句底层64x64亮灯: {:?}", hop_fidelities);
        println!(
            "    方式A(纯连续M_hat连乘): {} => {}({:.3}) [||M_a||={:.2}]",
            if a_hit { "PASS" } else { "MISS" },
            top.rel_names[a_top],
            a_sc,
            mat8_frob(&m_analog)
        );
        println!(
            "    方式B(吸引子整形连乘):  {} => {}({:.3}) [||M_b||={:.2}] -> 海马体输出: `{} 是 {} 的 {}`",
            if b_hit { "PASS" } else { "MISS" },
            top.rel_names[b_top],
            b_sc,
            mat8_frob(&m_clean),
            end_e,
            start_e,
            top.rel_names[b_top]
        );
    }
    println!(
        "\n[E2E-1 接缝对比总结] 方式A(纯连续带噪连乘) = {}/{} | 方式B(吸引子整形连乘) = {}/{}",
        analog_ok,
        stories.len(),
        attractor_ok,
        stories.len()
    );

    // ---- E2E-2: Shuffled Story + Irrelevant Distractor Sentences + Unknown Garbage Rejection ----
    println!("\n--- [E2E-2 乱序故事 + 无关干扰句过滤 + 陌生胡编句静默] ---");
    let messy_story = "老王在集市买了一匹马。李丽是钱刚的夫人。周涛其实是李丽的哥哥。张大爷种了三亩地。钱刚是赵明的爸爸。";
    let clauses2 = HippoE2E::split_clauses(messy_story);
    for cl in &clauses2 {
        let segs = hippo.segment_clause(cl, &oov_names);
        let m_hat = vec64_to_mat8(&enc.forward(&hippo.encode_tokens(&segs)).y_hat);
        let cleaned = top.attractor_cleanup(&m_hat, 0.45);
        println!(
            "    子句 `{}` => ||M_hat||={:.3} | 吸引子识别={:?}",
            cl,
            mat8_frob(&m_hat),
            cleaned.map(|(id, sc, _)| format!("{}({:.2})", top.rel_names[id], sc))
        );
    }
    let path2 = HippoE2E::find_clause_chain(&clauses2, &oov_names, "赵明", "周涛").unwrap();
    let mats2: Vec<Mat8> = path2
        .iter()
        .map(|(cidx, _, _)| {
            let segs = hippo.segment_clause(&clauses2[*cidx], &oov_names);
            let m_hat = vec64_to_mat8(&enc.forward(&hippo.encode_tokens(&segs)).y_hat);
            top.attractor_cleanup(&m_hat, 0.45).unwrap().2
        })
        .collect();
    let res2 = top.rank_matrix(&TopOperatorEngine::compose_mats(&mats2))[0];
    println!(
        "  [E2E-2 乱序过滤结果] 自动摘出 {} 条路径句(甩掉2条干扰句) => 海马体输出: `周涛 是 赵明 的 {}` (score={:.3})",
        path2.len(),
        top.rel_names[res2.0],
        res2.1
    );
    assert_eq!(top.rel_names[res2.0], "舅父");

    // All-OOV garbage sentence check
    let garbage_segs = hippo.segment_clause("火星人驾驶飞船降落陨石坑", &[]);
    let m_garbage = vec64_to_mat8(&enc.forward(&hippo.encode_tokens(&garbage_segs)).y_hat);
    println!(
        "  [E2E-2 陌生胡编句拒答] ||M_garbage|| = {:.6} (吸引子={:?})",
        mat8_frob(&m_garbage),
        top.attractor_cleanup(&m_garbage, 0.45).map(|x| x.0)
    );
    assert_eq!(mat8_frob(&m_garbage), 0.0);

    // ---- E2E-4: Natural-Language Missing Middle Link Equation Solving ----
    println!("\n--- [E2E-4 端到端自然语言反推未知中间关系] ---");
    // "钱刚是赵明的父亲。周涛和钱刚关系未知。陈梅是周涛的夫人。已知陈梅是赵明的伯母 -> 问周涛是钱刚的什么人？"
    let extract_clean = |cl: &str| -> Mat8 {
        let segs = hippo.segment_clause(cl, &oov_names);
        let m_hat = vec64_to_mat8(&enc.forward(&hippo.encode_tokens(&segs)).y_hat);
        top.attractor_cleanup(&m_hat, 0.45).unwrap().2
    };
    let m_step1 = extract_clean("钱刚是赵明的爸爸");
    let m_step3 = extract_clean("陈梅正是周涛的夫人");
    let m_claim_target = extract_clean("陈梅是赵明的伯母");
    let target_id = top.rank_matrix(&m_claim_target)[0].0;

    let mut eq_ranked: Vec<(usize, f64)> = (0..top.ops.len())
        .map(|cand_x| {
            let m_eq = TopOperatorEngine::compose_mats(&[m_step1, top.ops[cand_x], m_step3]);
            (cand_x, top.score_matrix_vs_rel(&m_eq, target_id))
        })
        .collect();
    eq_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    println!(
        "  [E2E-4 方程反推] 已知 `钱刚是赵明爸爸` + `?` + `陈梅是周涛夫人` = `陈梅是赵明伯母` => Top1={}({:.3}), Top2={}({:.3}) | 海马体输出: `周涛 是 钱刚 的 {}`",
        top.rel_names[eq_ranked[0].0],
        eq_ranked[0].1,
        top.rel_names[eq_ranked[1].0],
        eq_ranked[1].1,
        top.rel_names[eq_ranked[0].0]
    );
    assert_eq!(top.rel_names[eq_ranked[0].0], "兄");

    // ---- E2E-5: New Mathematical Property — Cycle Consistency (殊途同归 vs 自动抓谎言!) ----
    println!("\n--- [E2E-5 新数学能力发现: 8x8 闭环自洽检测 (殊途同归 vs 抓出说谎者!)] ---");
    // Path 1 (3-hop): 赵明 -> 兄(钱刚) -> 父(孙强) -> 兄(周涛)
    let p1 = TopOperatorEngine::compose_mats(&[
        extract_clean("钱刚是赵明的哥哥"),
        extract_clean("孙强是钱刚的父亲"),
        extract_clean("周涛是孙强的哥哥"),
    ]);
    // Path 2 (2-hop, 殊途同归!): 赵明 -> 父(孙强) -> 兄(周涛)
    let p2_consistent = TopOperatorEngine::compose_mats(&[
        extract_clean("孙强是赵明的爸爸"),
        extract_clean("周涛是孙强的哥哥"),
    ]);
    // Direct true statement: "周涛是赵明的伯父"
    let p_truth = extract_clean("周涛是赵明的伯父");
    // Direct LIE / contradiction: "周涛是赵明的舅父"
    let p_lie = extract_clean("周涛是赵明的舅父");

    let cos_same_goal = top.cycle_consistency(&p1, &p2_consistent);
    let cos_vs_truth = top.cycle_consistency(&p1, &p_truth);
    let cos_vs_lie = top.cycle_consistency(&p1, &p_lie);
    println!(
        "  [殊途同归 3跳 vs 2跳] cos(兄->父->兄, 父->兄)   = {:.4}  (闭环自洽 -> 可信固化!)",
        cos_same_goal
    );
    println!(
        "  [闭环核验 3跳 vs 真话] cos(3跳链, `周涛是伯父`) = {:.4}  (核验通过!)",
        cos_vs_truth
    );
    println!(
        "  [逻辑抓谎 3跳 vs 谎话] cos(3跳链, `周涛是舅父`) = {:.4}  (闭环断裂 -> 拦截矛盾!)",
        cos_vs_lie
    );

    assert_eq!(attractor_ok, stories.len(), "Attractor-cleaned E2E 3/4-hop must pass 6/6!");
    assert!(cos_same_goal > 0.90, "Consistent multi-path cycle must show cos > 0.90!");
    assert!(cos_vs_lie < 0.25, "Contradictory claim must show broken cycle cos < 0.25!");
}

// ============================================================================
// E2E-3: Real Shiji 173-Unit Natural-Language Progressive Narrowing + Evidence Quotes!
//   NO structured JSON keys at query time — feed raw Chinese natural-language clue sentences
//   through Bottom 64x64 encoder -> 64D spotlight -> Gödel `min` intersection -> Hippocampus
//   outputs the locked-in historical person + original Shiji vernacular quote!
// ============================================================================
#[test]
fn exp_e2e_3_real_shiji_natural_language_narrowing() {
    println!("\n####################################################################");
    println!("#  [端到端 E2E-3] 真实史记173单元: 自然语言问句逐句缩范围+原句溯源 #");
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

    let mut hippo = HippoE2E::new();
    // Register natural Chinese phrasing words (NOT entity/title maps — those come from Shiji data;
    // and NEVER pre-register unseen test words like `火星/飞船` with random vectors!)
    for w in &[
        "此人", "这位", "人物", "他", "曾经", "曾", "担任", "任", "做过", "封为", "受封", "于",
        "被", "任命", "出身", "籍贯", "是", "人", "的", "听说", "同时", "又", "也", "还",
    ] {
        hippo.intern(w);
    }

    // Parse real Shiji facts -> build natural Chinese clue sentences + entity sets + real quotes
    let mut clue_to_entities: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
    let mut clue_nl_templates: FxHashMap<String, Vec<String>> = FxHashMap::default();
    let mut all_entities_set: FxHashSet<String> = FxHashSet::default();

    for line in reader.lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).unwrap();
        if let Some(facts) = v.get("facts").and_then(|f| f.as_array()) {
            for f in facts {
                let rtype = f.get("relation_type").and_then(|x| x.as_str()).unwrap_or("");
                if rtype == "TITLE_OF" {
                    continue;
                }
                let roles = match f.get("roles").and_then(|x| x.as_object()) {
                    Some(o) => o,
                    None => continue,
                };
                let quote = f
                    .get("evidence")
                    .and_then(|e| e.get("quote"))
                    .and_then(|q| q.as_str())
                    .unwrap_or("")
                    .replace(' ', "");
                let get_s = |k: &str| roles.get(k).and_then(|x| x.as_str()).unwrap_or("").trim();

                match rtype {
                    "HAS_TITLE" => {
                        let subj = get_s("subject");
                        let obj = get_s("object");
                        if !subj.is_empty() && !obj.is_empty() {
                            hippo.intern(obj);
                            all_entities_set.insert(subj.to_string());
                            if !quote.is_empty() {
                                let qs = hippo.entity_quotes.entry(subj.to_string()).or_default();
                                if qs.len() < 2 {
                                    qs.push(quote.clone());
                                }
                            }
                            let key = format!("T:{}", obj);
                            clue_to_entities.entry(key.clone()).or_default().insert(subj.to_string());
                            let tpls = clue_nl_templates.entry(key).or_default();
                            if tpls.is_empty() {
                                tpls.push(format!("此人曾任{}", obj));
                                tpls.push(format!("这位人物担任过{}", obj));
                                tpls.push(format!("他做过{}", obj));
                            }
                        }
                    }
                    "APPOINT" => {
                        let actor = get_s("actor");
                        let rec = get_s("recipient");
                        let title = get_s("title");
                        if !rec.is_empty() {
                            all_entities_set.insert(rec.to_string());
                            if !quote.is_empty() {
                                let qs = hippo.entity_quotes.entry(rec.to_string()).or_default();
                                if qs.len() < 2 {
                                    qs.push(quote.clone());
                                }
                            }
                            if !actor.is_empty() {
                                hippo.intern(actor);
                                let key = format!("A:{}", actor);
                                clue_to_entities.entry(key.clone()).or_default().insert(rec.to_string());
                                let tpls = clue_nl_templates.entry(key).or_default();
                                if tpls.is_empty() {
                                    tpls.push(format!("此人受封于{}", actor));
                                    tpls.push(format!("他曾被{}任命", actor));
                                }
                            }
                            if !title.is_empty() {
                                hippo.intern(title);
                                let key = format!("T:{}", title);
                                clue_to_entities.entry(key.clone()).or_default().insert(rec.to_string());
                                let tpls = clue_nl_templates.entry(key).or_default();
                                if tpls.is_empty() {
                                    tpls.push(format!("此人曾任{}", title));
                                    tpls.push(format!("这位人物担任过{}", title));
                                    tpls.push(format!("他做过{}", title));
                                }
                            }
                        }
                    }
                    "BORN_IN" => {
                        let subj = get_s("subject");
                        let obj = get_s("object");
                        if !subj.is_empty() && !obj.is_empty() {
                            hippo.intern(obj);
                            all_entities_set.insert(subj.to_string());
                            if !quote.is_empty() {
                                let qs = hippo.entity_quotes.entry(subj.to_string()).or_default();
                                if qs.len() < 2 {
                                    qs.push(quote.clone());
                                }
                            }
                            let key = format!("B:{}", obj);
                            clue_to_entities.entry(key.clone()).or_default().insert(subj.to_string());
                            let tpls = clue_nl_templates.entry(key).or_default();
                            if tpls.is_empty() {
                                tpls.push(format!("此人出身{}", obj));
                                tpls.push(format!("这位人物籍贯是{}", obj));
                                tpls.push(format!("他是{}人", obj));
                            }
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

    let mut clue_keys: Vec<String> = clue_to_entities.keys().cloned().collect();
    clue_keys.sort();

    // Build end-to-end training samples: `(natural Chinese sentence tokens -> positive entity IDs)`
    let mut train_samples: Vec<(Vec<Option<usize>>, Vec<usize>)> = Vec::new();
    for key in &clue_keys {
        let mut pos: Vec<usize> = clue_to_entities[key]
            .iter()
            .map(|e| ent_to_id[e])
            .collect();
        pos.sort_unstable();
        for sent in &clue_nl_templates[key] {
            let segs = hippo.segment_clause(sent, &[]);
            train_samples.push((hippo.encode_tokens(&segs), pos.clone()));
        }
    }
    // Add bare glue-only silence samples (no entity targets!) so filler phrasing alone never fires
    for glue_sent in &["此人", "这位人物", "他", "此人曾任", "这位人物担任过", "此人出身", "他曾被任命", "此人受封于"] {
        let segs = hippo.segment_clause(glue_sent, &[]);
        train_samples.push((hippo.encode_tokens(&segs), Vec::new()));
    }

    // Jointly train Bottom 64x64 Sentence Encoder + 64D Entity Key Bank (pure end-to-end backprop!)
    let mut enc = SentenceEncoder64::new(20261226);
    enc.ensure_vocab(hippo.id_to_word.len());
    let mut ent_rng = Rng64::new(20261227);
    let mut ent_keys: Vec<Vec64> = (0..entities.len()).map(|_| ent_rng.vec64(0.9)).collect();

    let t0 = Instant::now();
    let mut last_loss = 0.0;
    for _step in 0..320 {
        let mut d_ws = [[0.0; D]; D];
        let mut d_wl = [[0.0; D]; D];
        let mut d_wr = [[0.0; D]; D];
        let mut d_b1 = [0.0; D];
        let mut d_m2 = [[0.0; D]; D];
        let mut d_emb: FxHashMap<usize, Vec64> = FxHashMap::default();
        let mut d_ent = vec![[0.0; D]; entities.len()];
        let mut loss = 0.0;

        for (toks, pos_list) in &train_samples {
            let cache = enc.forward(toks);
            let mut d_y = [0.0; D];
            for eid in 0..entities.len() {
                let sc = dot64(&cache.y_hat, &ent_keys[eid]);
                if pos_list.binary_search(&eid).is_ok() {
                    let e = sc - 1.0;
                    loss += 0.5 * e * e;
                    for i in 0..D {
                        d_y[i] += e * ent_keys[eid][i];
                        d_ent[eid][i] += e * cache.y_hat[i];
                    }
                } else if sc > 0.0 {
                    let w = if pos_list.is_empty() { 0.4 } else { 1.0 };
                    loss += 0.5 * w * sc * sc;
                    for i in 0..D {
                        d_y[i] += w * sc * ent_keys[eid][i];
                        d_ent[eid][i] += w * sc * cache.y_hat[i];
                    }
                }
            }
            // Minimum-norm parsimony on 64D spotlight output
            for i in 0..D {
                loss += 0.5 * Y_L2_REG * cache.y_hat[i] * cache.y_hat[i];
                d_y[i] += Y_L2_REG * cache.y_hat[i];
            }
            enc.backward_into(
                &cache, &d_y, &mut d_ws, &mut d_wl, &mut d_wr, &mut d_b1, &mut d_m2, &mut d_emb,
            );
        }
        enc.apply_step(&d_ws, &d_wl, &d_wr, &d_b1, &d_m2, &d_emb, 0.05);
        for eid in 0..entities.len() {
            for i in 0..D {
                ent_keys[eid][i] -= 0.03 * d_ent[eid][i];
            }
            let en = norm64(&ent_keys[eid]);
            if en > 1.0 {
                for i in 0..D {
                    ent_keys[eid][i] /= en;
                }
            }
        }
        last_loss = loss;
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[史记端到端训练完成] 自然语言线索样本={} | 历史人物={} | 耗时={:.1}ms | final_loss={:.4}",
        train_samples.len(),
        entities.len(),
        train_ms,
        last_loss
    );

    // Helper: Raw Chinese natural-language clue sentence -> Bottom 64x64 -> Entity spotlight!
    let nl_spotlight = |raw_cn_sentence: &str| -> Vec<f64> {
        let segs = hippo.segment_clause(raw_cn_sentence, &[]);
        let toks = hippo.encode_tokens(&segs);
        let y_hat = enc.forward(&toks).y_hat;
        (0..entities.len())
            .map(|eid| dot64(&y_hat, &ent_keys[eid]).max(0.0))
            .collect()
    };

    let run_nl_narrowing = |title: &str, nl_clues: &[&str], expected: Option<&str>| {
        println!("\n  [自然语言逐句缩范围: {}]", title);
        let mut cur = vec![f64::INFINITY; entities.len()];
        for (idx, &sent) in nl_clues.iter().enumerate() {
            let spot = nl_spotlight(sent);
            for i in 0..entities.len() {
                cur[i] = cur[i].min(spot[i]);
            }
            let mut active: Vec<(usize, f64)> = cur
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s > 0.30)
                .map(|(i, &s)| (i, s))
                .collect();
            active.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let preview: Vec<String> = active
                .iter()
                .take(7)
                .map(|&(id, s)| format!("{}({:.2})", entities[id], s))
                .collect();
            println!(
                "    +句{}: `{}` => 存活={:>2} | {}",
                idx + 1,
                sent,
                active.len(),
                if active.is_empty() {
                    "∅ (交集为空，拒答!)".to_string()
                } else {
                    preview.join(", ")
                }
            );
        }
        let mut final_act: Vec<(usize, f64)> = cur
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.30)
            .map(|(i, &s)| (i, s))
            .collect();
        final_act.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        match expected {
            Some(exp) => {
                assert_eq!(
                    final_act.len(),
                    1,
                    "{} expected 1 candidate, got {:?}",
                    title,
                    final_act
                        .iter()
                        .map(|&(i, s)| (&entities[i], s))
                        .collect::<Vec<_>>()
                );
                let winner = &entities[final_act[0].0];
                assert_eq!(winner, exp);
                if let Some(qs) = hippo.entity_quotes.get(winner) {
                    if let Some(q) = qs.first() {
                        let snippet: String = q.chars().take(48).collect();
                        println!("    -> [海马体溯源输出] 锁定 `{}` | 史记原证: `{}...`", winner, snippet);
                    }
                }
            }
            None => {
                assert!(
                    final_act.is_empty(),
                    "{} expected empty set, got {:?}",
                    title,
                    final_act
                        .iter()
                        .map(|&(i, s)| (&entities[i], s))
                        .collect::<Vec<_>>()
                );
            }
        }
    };

    // Unseen natural-language paraphrases with unseen filler words (`听说`, `同时`, `而且`, `大概`)!
    run_nl_narrowing(
        "盲测锁定灌婴(含未见改写)",
        &[
            "听说这位人物曾经担任过丞相",
            "而且他也做过大将",
            "还曾受封于汉王",
        ],
        Some("灌婴"),
    );
    run_nl_narrowing(
        "盲测锁定李斯(含未见改写)",
        &["听说此人曾任丞相", "而且他是楚国人"],
        Some("李斯"),
    );
    run_nl_narrowing(
        "盲测锁定张骞(含未见改写)",
        &["听说他做过中郎将", "并且这位人物籍贯是汉中"],
        Some("张骞"),
    );
    run_nl_narrowing(
        "盲测锁定樊哙(含未见改写)",
        &["他曾做过列侯", "而且还担任过将军"],
        Some("樊哙"),
    );
    run_nl_narrowing(
        "自然语言矛盾拒答(丞相∩汉中)",
        &["听说此人担任过丞相", "而且他出身汉中"],
        None,
    );
    run_nl_narrowing(
        "陌生胡编自然语言拒答(火星飞船)",
        &["此人开着飞船去火星"],
        None,
    );

    println!("\n[E2E-3 验收] 史记真实173单元: 原始自然语言盲测逐句缩范围 + 史记原句溯源 + 矛盾/胡编拒答 6/6 全通!");
}
