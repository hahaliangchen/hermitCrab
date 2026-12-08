//! HermitCrab Natural Dialogue Experiment on Real Chinese C3 Dialogues (5,616 real multi-turn dialogues):
//!   "人记住话不是按字记（记意群/上下文），老师不能直接给答案，要循循善诱！"
//!
//! Strictly obeys AGENTS.md:
//!   - ZERO hardcoded Chinese cue/stopword/speaker/negation dictionaries!
//!   - Dynamic open vocabulary (2-char meaning chunks + unigrams, weighted by online IDF so filler chars
//!     naturally fade and core meaning-chunks stand out!)
//!   - Stage 1 (Gist Memorization & Next-Turn Recall): Memorizes dialogue turns as meaning-chunk 3D
//!       memories and learns semantic 3D vectors via Next-Turn Recall (proving it remembers the flow of talk!).
//!   - Stage 2 (Shallow Relations — Direct Turn/Speaker Grounding) ->
//!   - Stage 3 (Deeper Relations — Cross-Turn Causal / Multi-Turn Inference & Implied Meaning)
//!     trained with a TRUE SOCRATIC GUIDED TEACHER:
//!       * Attempt 0: Student thinks completely blind (0 hints) -> if right, reinforce gently!
//!       * Hint 1   : Teacher spotlights relevant speaker/turn (NO answer revealed!) -> student retries!
//!       * Hint 2   : Teacher adds the adjacent causal/reply turn bridge (STILL no answer!) -> student retries!
//!       * Level 3  : Only if student still cannot deduce it, teacher reveals answer, updates active 3x9 + Top 64x64,
//!                    monitors forgetting on shallow probes (Rollback -> Freeze 3x9 -> Grow Layer on meltdown!),
//!                    and asks student to redo blind!
//!   - Strictly held-out 500-dialogue blind evaluation (0 passage overlap, 0 hints at test time),
//!     benchmarked side-by-side against Random, BM25/Overlap, and Direct-Answer Teacher!

use crate::math3d::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const TOP_DIM: usize = 64;
const FORGET_THRESHOLD: f64 = 0.05;

// ============================================================================
// 1. Minimal Zero-Dependency JSONL Parser for C3 Dialogues
// ============================================================================

#[derive(Clone, Debug)]
pub struct DialogueTurn {
    pub speaker: String,
    pub text: String,
    pub chunks: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct C3DialogueItem {
    pub context_raw: String,
    pub turns: Vec<DialogueTurn>,
    pub question: String,
    pub q_chunks: Vec<u32>,
    pub choices: Vec<String>,
    pub c_chunks: Vec<Vec<u32>>,
    pub answer_idx: usize,
    pub is_deep_relation: bool, // Derived purely from whether gold answer sits on a cross-turn / low-overlap deeper relation
}

fn parse_json_string(chars: &[char], start: usize) -> Option<(String, usize)> {
    if start >= chars.len() || chars[start] != '"' {
        return None;
    }
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '"' {
            return Some((out, i + 1));
        }
        if ch == '\\' && i + 1 < chars.len() {
            i += 1;
            match chars[i] {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' if i + 4 < chars.len() => {
                    let hex: String = chars[i + 1..i + 5].iter().collect();
                    if let Ok(v) = u32::from_str_radix(&hex, 16) {
                        if let Some(uc) = char::from_u32(v) {
                            out.push(uc);
                        }
                    }
                    i += 4;
                }
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
        i += 1;
    }
    None
}

fn extract_json_field_str(chars: &[char], key: &str) -> Option<String> {
    let needle: Vec<char> = format!("\"{}\"", key).chars().collect();
    let n = needle.len();
    for i in 0..chars.len().saturating_sub(n + 2) {
        if chars[i..i + n] == needle[..] {
            let mut j = i + n;
            while j < chars.len() && (chars[j].is_whitespace() || chars[j] == ':') {
                j += 1;
            }
            if let Some((s, _)) = parse_json_string(chars, j) {
                return Some(s);
            }
        }
    }
    None
}

fn extract_json_field_str_array(chars: &[char], key: &str) -> Option<Vec<String>> {
    let needle: Vec<char> = format!("\"{}\"", key).chars().collect();
    let n = needle.len();
    for i in 0..chars.len().saturating_sub(n + 2) {
        if chars[i..i + n] == needle[..] {
            let mut j = i + n;
            while j < chars.len() && (chars[j].is_whitespace() || chars[j] == ':') {
                j += 1;
            }
            if j >= chars.len() || chars[j] != '[' {
                return None;
            }
            j += 1;
            let mut arr = Vec::new();
            while j < chars.len() {
                while j < chars.len() && (chars[j].is_whitespace() || chars[j] == ',') {
                    j += 1;
                }
                if j >= chars.len() || chars[j] == ']' {
                    return Some(arr);
                }
                if let Some((s, next_j)) = parse_json_string(chars, j) {
                    arr.push(s);
                    j = next_j;
                } else {
                    break;
                }
            }
        }
    }
    None
}

// ============================================================================
// 2. Open-Vocab Meaning-Chunk Lexicon (Gist Representation, ZERO Stopwords!)
// ============================================================================

#[derive(Clone)]
pub struct MeaningLexicon {
    pub chunk_to_id: HashMap<String, u32>,
    pub id_to_chunk: Vec<String>,
    pub df: Vec<u32>,
    pub total_turns: u32,
    /// Learnable 3D semantic vector per meaning chunk (trained via Stage 1 Next-Turn Recall!)
    pub vec3: Vec<[f64; 3]>,
    pub rng: FastRng,
}

impl MeaningLexicon {
    pub fn new(seed: u64) -> Self {
        Self {
            chunk_to_id: HashMap::new(),
            id_to_chunk: Vec::new(),
            df: Vec::new(),
            total_turns: 1,
            vec3: Vec::new(),
            rng: FastRng::new(seed),
        }
    }

    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.chunk_to_id.get(s) {
            return id;
        }
        let id = self.id_to_chunk.len() as u32;
        self.chunk_to_id.insert(s.to_string(), id);
        self.id_to_chunk.push(s.to_string());
        self.df.push(0);
        let v = unit3([self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()]);
        self.vec3.push(v);
        id
    }

    /// Extract character unigrams + overlapping 2-char meaning chunks (ZERO external tokenizer/dict!).
    pub fn extract_chunks(&mut self, text: &str, update_df: bool) -> Vec<u32> {
        let mut clean_chars: Vec<char> = Vec::new();
        for ch in text.chars() {
            if ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ch.is_ascii_alphanumeric() {
                clean_chars.push(ch);
            }
        }
        let mut ids = Vec::with_capacity(clean_chars.len() * 2);
        let mut seen = HashSet::new();
        // 2-char meaning chunks carry strong gist semantics (e.g., `律师`, `力气`, `打针`, `晕船`, `饭店`)
        for w in clean_chars.windows(2) {
            let mut s = String::with_capacity(8);
            s.push(w[0]);
            s.push(w[1]);
            let id = self.intern(&s);
            if seen.insert(id) {
                ids.push(id);
            }
        }
        // Single-char atoms for fallback generalization
        for &c in &clean_chars {
            let mut s = String::with_capacity(4);
            s.push(c);
            let id = self.intern(&s);
            if seen.insert(id) {
                ids.push(id);
            }
        }
        if update_df {
            self.total_turns += 1;
            for &id in &ids {
                self.df[id as usize] += 1;
            }
        }
        ids
    }

    /// Dynamic IDF weight: high-frequency filler chars (`的/了/呀/呢/吧`) naturally fade,
    /// while core meaning chunks (`律师/没力气/打针`) naturally stand out — ZERO hardcoded stopwords!
    #[inline]
    pub fn idf(&self, id: u32) -> f64 {
        let n = (self.total_turns as f64).max(2.0);
        let d = (self.df.get(id as usize).copied().unwrap_or(0) as f64) + 1.0;
        let is_bigram = self.id_to_chunk.get(id as usize).map(|s| s.chars().count() >= 2).unwrap_or(false);
        let base = ((n + 1.0) / d).ln() + 0.5;
        if is_bigram { base * 1.6 } else { base * 0.7 }
    }

    /// Compute IDF-weighted 3D gist vector of a chunk set on S^2.
    pub fn encode_gist_3d(&self, chunks: &[u32]) -> [f64; 3] {
        let mut acc = [0.0; 3];
        for &id in chunks {
            let w = self.idf(id);
            let v = self.vec3[id as usize];
            acc[0] += w * v[0];
            acc[1] += w * v[1];
            acc[2] += w * v[2];
        }
        unit3(acc)
    }

    /// IDF-weighted meaning overlap `(recall_of_a, precision_in_b, f1)` between two chunk sets.
    pub fn gist_overlap(&self, a: &[u32], b: &[u32]) -> (f64, f64, f64) {
        if a.is_empty() || b.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let b_set: HashSet<u32> = b.iter().copied().collect();
        let mut inter = 0.0;
        let mut wa = 0.0;
        for &id in a {
            let w = self.idf(id);
            wa += w;
            if b_set.contains(&id) {
                inter += w;
            }
        }
        let mut wb = 0.0;
        for &id in b {
            wb += self.idf(id);
        }
        let rec = inter / (wa + 1e-9);
        let prec = inter / (wb + 1e-9);
        let f1 = if rec + prec > 1e-9 { 2.0 * rec * prec / (rec + prec) } else { 0.0 };
        (rec, prec, f1)
    }

    /// Extract top-K highest-IDF meaning chunks to show how the model remembers GIST (not verbatim chars!).
    pub fn top_gist_words(&self, chunks: &[u32], k: usize) -> Vec<String> {
        let mut scored: Vec<(f64, &str)> = chunks
            .iter()
            .filter_map(|&id| {
                let s = self.id_to_chunk.get(id as usize)?;
                if s.chars().count() >= 2 {
                    Some((self.idf(id), s.as_str()))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.into_iter().take(k).map(|(_, s)| s.to_string()).collect()
    }
}

// ============================================================================
// 3. 3D Math + RelationSpace3x9 (5x 3x3 Matrices) + TopBuffer64x64 + FrozenLayer
// ============================================================================

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn mat3t_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn rand_mat3(rng: &mut FastRng, diag: f64, std: f64) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = (if r == c { diag } else { 0.0 }) + rng.next_normal() * std;
        }
    }
    m
}

#[inline]
fn gate_and_deriv(v: [f64; 3]) -> (f64, [f64; 3]) {
    let r2 = dot3(v, v);
    if r2 <= 1e-18 {
        return (0.0, [0.0; 3]);
    }
    let r = r2.sqrt();
    let denom = (r2 + GATE_EPS).sqrt();
    let g = r / denom;
    let factor = GATE_EPS / (denom * denom * denom * r);
    (g, [v[0] * factor, v[1] * factor, v[2] * factor])
}

#[inline]
fn unit9(x: [f64; 9]) -> [f64; 9] {
    let n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n <= 1e-12 {
        return [0.0; 9];
    }
    let mut o = [0.0; 9];
    for i in 0..9 { o[i] = x[i] / n; }
    o
}

#[inline]
fn dot9(a: [f64; 9], b: [f64; 9]) -> f64 {
    let mut s = 0.0;
    for i in 0..9 { s += a[i] * b[i]; }
    s
}

#[derive(Clone)]
pub struct RelationSpace3x9 {
    pub layer: u8,
    pub frozen: bool,
    pub name: String,
    pub w_l: [[f64; 3]; 3],
    pub w_m: [[f64; 3]; 3],
    pub w_r: [[f64; 3]; 3],
    pub w_t: [[f64; 3]; 3],
    pub w_o: [[f64; 3]; 3],
    pub bias: [f64; 3],
    pub w_score: [f64; 3],
    pub b_score: f64,
}

#[derive(Clone)]
struct Rel3x9Grad {
    w_l: [[f64; 3]; 3],
    w_m: [[f64; 3]; 3],
    w_r: [[f64; 3]; 3],
    w_t: [[f64; 3]; 3],
    w_o: [[f64; 3]; 3],
    bias: [f64; 3],
    w_score: [f64; 3],
    b_score: f64,
}

struct Rel3x9Cache {
    x_l: [f64; 3], x_m: [f64; 3], x_r: [f64; 3],
    g_l: f64, dg_l: [f64; 3],
    g_m: f64, dg_m: [f64; 3],
    g_r: f64, dg_r: [f64; 3],
    wl_xl: [f64; 3], wm_xm: [f64; 3], wr_xr: [f64; 3],
    h: [f64; 3], u: [f64; 3], y: [f64; 3],
}

impl Rel3x9Grad {
    fn zero() -> Self {
        Self {
            w_l: [[0.0; 3]; 3], w_m: [[0.0; 3]; 3], w_r: [[0.0; 3]; 3],
            w_t: [[0.0; 3]; 3], w_o: [[0.0; 3]; 3], bias: [0.0; 3],
            w_score: [0.0; 3], b_score: 0.0,
        }
    }
}

impl RelationSpace3x9 {
    pub fn new(layer: u8, name: String, rng: &mut FastRng) -> Self {
        Self {
            layer, frozen: false, name,
            w_l: rand_mat3(rng, 0.5, 0.30),
            w_m: rand_mat3(rng, 0.5, 0.30),
            w_r: rand_mat3(rng, 0.5, 0.30),
            w_t: rand_mat3(rng, 0.8, 0.20),
            w_o: rand_mat3(rng, 0.8, 0.20),
            bias: [0.0; 3],
            w_score: [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
            b_score: 0.0,
        }
    }

    fn forward(&self, x9: [f64; 9]) -> (Rel3x9Cache, [f64; 3], f64) {
        let x_l = [x9[0], x9[1], x9[2]];
        let x_m = [x9[3], x9[4], x9[5]];
        let x_r = [x9[6], x9[7], x9[8]];
        let (g_l, dg_l) = gate_and_deriv(x_l);
        let (g_m, dg_m) = gate_and_deriv(x_m);
        let (g_r, dg_r) = gate_and_deriv(x_r);
        let wl_xl = mat3x3_mul_vec3(&self.w_l, x_l);
        let wm_xm = mat3x3_mul_vec3(&self.w_m, x_m);
        let wr_xr = mat3x3_mul_vec3(&self.w_r, x_r);
        let mut z = self.bias;
        for r in 0..3 {
            z[r] += g_l * wl_xl[r] + g_m * wm_xm[r] + g_r * wr_xr[r];
        }
        let h = [z[0].tanh(), z[1].tanh(), z[2].tanh()];
        let u = mat3x3_mul_vec3(&self.w_t, h);
        let wou = mat3x3_mul_vec3(&self.w_o, u);
        let y = [wou[0].tanh(), wou[1].tanh(), wou[2].tanh()];
        let score = self.b_score + dot3(self.w_score, y);
        (
            Rel3x9Cache { x_l, x_m, x_r, g_l, dg_l, g_m, dg_m, g_r, dg_r, wl_xl, wm_xm, wr_xr, h, u, y },
            y,
            score,
        )
    }

    fn backward(&self, cache: &Rel3x9Cache, g_y_ext: [f64; 3], g_sc: f64, grad: &mut Rel3x9Grad) -> [f64; 9] {
        grad.b_score += g_sc;
        let mut g_y = g_y_ext;
        for r in 0..3 {
            grad.w_score[r] += g_sc * cache.y[r];
            g_y[r] += g_sc * self.w_score[r];
        }
        let g_wou = [
            g_y[0] * (1.0 - cache.y[0] * cache.y[0]),
            g_y[1] * (1.0 - cache.y[1] * cache.y[1]),
            g_y[2] * (1.0 - cache.y[2] * cache.y[2]),
        ];
        for r in 0..3 {
            for c in 0..3 { grad.w_o[r][c] += g_wou[r] * cache.u[c]; }
        }
        let g_u = mat3t_mul_vec3(&self.w_o, g_wou);
        for r in 0..3 {
            for c in 0..3 { grad.w_t[r][c] += g_u[r] * cache.h[c]; }
        }
        let g_h = mat3t_mul_vec3(&self.w_t, g_u);
        let g_z = [
            g_h[0] * (1.0 - cache.h[0] * cache.h[0]),
            g_h[1] * (1.0 - cache.h[1] * cache.h[1]),
            g_h[2] * (1.0 - cache.h[2] * cache.h[2]),
        ];
        for r in 0..3 {
            grad.bias[r] += g_z[r];
            for c in 0..3 {
                grad.w_l[r][c] += g_z[r] * cache.g_l * cache.x_l[c];
                grad.w_m[r][c] += g_z[r] * cache.g_m * cache.x_m[c];
                grad.w_r[r][c] += g_z[r] * cache.g_r * cache.x_r[c];
            }
        }
        let gx_l = add3(scale3(mat3t_mul_vec3(&self.w_l, g_z), cache.g_l), scale3(cache.dg_l, dot3(g_z, cache.wl_xl)));
        let gx_m = add3(scale3(mat3t_mul_vec3(&self.w_m, g_z), cache.g_m), scale3(cache.dg_m, dot3(g_z, cache.wm_xm)));
        let gx_r = add3(scale3(mat3t_mul_vec3(&self.w_r, g_z), cache.g_r), scale3(cache.dg_r, dot3(g_z, cache.wr_xr)));
        [gx_l[0], gx_l[1], gx_l[2], gx_m[0], gx_m[1], gx_m[2], gx_r[0], gx_r[1], gx_r[2]]
    }

    fn apply_sgd(&mut self, g: &Rel3x9Grad, lr: f64, wd: f64) {
        if self.frozen { return; }
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-4.0, 4.0);
            if decay { *p *= 1.0 - lr * wd; }
            *p = (*p - lr * gg).clamp(-5.0, 5.0);
        };
        upd(&mut self.b_score, g.b_score, false);
        for r in 0..3 {
            upd(&mut self.bias[r], g.bias[r], false);
            upd(&mut self.w_score[r], g.w_score[r], true);
            for c in 0..3 {
                upd(&mut self.w_l[r][c], g.w_l[r][c], true);
                upd(&mut self.w_m[r][c], g.w_m[r][c], true);
                upd(&mut self.w_r[r][c], g.w_r[r][c], true);
                upd(&mut self.w_t[r][c], g.w_t[r][c], true);
                upd(&mut self.w_o[r][c], g.w_o[r][c], true);
            }
        }
    }

    fn snapshot_flat(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(56);
        for m in [&self.w_l, &self.w_m, &self.w_r, &self.w_t, &self.w_o] {
            for r in 0..3 { for c in 0..3 { v.push(m[r][c]); } }
        }
        v.extend_from_slice(&self.bias);
        v.extend_from_slice(&self.w_score);
        v.push(self.b_score);
        v
    }
}

#[derive(Clone)]
pub struct TopBuffer64x64 {
    pub w_in: Vec<[f64; 12]>,
    pub b_in: [f64; TOP_DIM],
    pub w_top: Vec<[f64; TOP_DIM]>,
    pub b_top: [f64; TOP_DIM],
    pub w_out: [f64; TOP_DIM],
    pub b_out: f64,
}

struct Top64Cache {
    x12: [f64; 12],
    h1: [f64; TOP_DIM],
    h2: [f64; TOP_DIM],
}

#[derive(Clone)]
struct Top64Grad {
    w_in: Vec<[f64; 12]>,
    b_in: [f64; TOP_DIM],
    w_top: Vec<[f64; TOP_DIM]>,
    b_top: [f64; TOP_DIM],
    w_out: [f64; TOP_DIM],
    b_out: f64,
}

impl Top64Grad {
    fn zero() -> Self {
        Self {
            w_in: vec![[0.0; 12]; TOP_DIM],
            b_in: [0.0; TOP_DIM],
            w_top: vec![[0.0; TOP_DIM]; TOP_DIM],
            b_top: [0.0; TOP_DIM],
            w_out: [0.0; TOP_DIM],
            b_out: 0.0,
        }
    }
}

impl TopBuffer64x64 {
    pub fn new(rng: &mut FastRng) -> Self {
        let s_in = 1.0 / (12.0_f64).sqrt();
        let s_top = 1.0 / (TOP_DIM as f64).sqrt();
        let mut w_in = vec![[0.0; 12]; TOP_DIM];
        for i in 0..TOP_DIM { for j in 0..12 { w_in[i][j] = rng.next_normal() * s_in; } }
        let mut w_top = vec![[0.0; TOP_DIM]; TOP_DIM];
        for i in 0..TOP_DIM {
            for j in 0..TOP_DIM { w_top[i][j] = rng.next_normal() * s_top * 0.55; }
            w_top[i][i] += 0.35;
        }
        let mut w_out = [0.0; TOP_DIM];
        for j in 0..TOP_DIM { w_out[j] = rng.next_normal() * s_top; }
        Self { w_in, b_in: [0.0; TOP_DIM], w_top, b_top: [0.0; TOP_DIM], w_out, b_out: 0.0 }
    }

    fn forward(&self, x9: [f64; 9], y3: [f64; 3]) -> (Top64Cache, f64) {
        let x12 = [x9[0], x9[1], x9[2], x9[3], x9[4], x9[5], x9[6], x9[7], x9[8], y3[0], y3[1], y3[2]];
        let mut h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_in[i];
            for j in 0..12 { s += self.w_in[i][j] * x12[j]; }
            h1[i] = s.tanh();
        }
        let mut h2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_top[i];
            for j in 0..TOP_DIM { s += self.w_top[i][j] * h1[j]; }
            h2[i] = s.tanh();
        }
        let mut sc = self.b_out;
        for j in 0..TOP_DIM { sc += self.w_out[j] * h2[j]; }
        (Top64Cache { x12, h1, h2 }, sc)
    }

    fn backward(&self, cache: &Top64Cache, g_sc: f64, grad: &mut Top64Grad) -> ([f64; 9], [f64; 3]) {
        grad.b_out += g_sc;
        let mut g_z2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            grad.w_out[i] += g_sc * cache.h2[i];
            g_z2[i] = g_sc * self.w_out[i] * (1.0 - cache.h2[i] * cache.h2[i]);
            grad.b_top[i] += g_z2[i];
        }
        let mut g_h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let gi = g_z2[i];
            for j in 0..TOP_DIM {
                grad.w_top[i][j] += gi * cache.h1[j];
                g_h1[j] += gi * self.w_top[i][j];
            }
        }
        let mut g_x12 = [0.0; 12];
        for i in 0..TOP_DIM {
            let gz1 = g_h1[i] * (1.0 - cache.h1[i] * cache.h1[i]);
            grad.b_in[i] += gz1;
            for j in 0..12 {
                grad.w_in[i][j] += gz1 * cache.x12[j];
                g_x12[j] += gz1 * self.w_in[i][j];
            }
        }
        (
            [g_x12[0], g_x12[1], g_x12[2], g_x12[3], g_x12[4], g_x12[5], g_x12[6], g_x12[7], g_x12[8]],
            [g_x12[9], g_x12[10], g_x12[11]],
        )
    }

    fn apply_sgd(&mut self, g: &Top64Grad, lr: f64, wd: f64) {
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-4.0, 4.0);
            if decay { *p *= 1.0 - lr * wd; }
            *p = (*p - lr * gg).clamp(-5.0, 5.0);
        };
        upd(&mut self.b_out, g.b_out, false);
        for i in 0..TOP_DIM {
            upd(&mut self.b_in[i], g.b_in[i], false);
            upd(&mut self.b_top[i], g.b_top[i], false);
            upd(&mut self.w_out[i], g.w_out[i], true);
            for j in 0..12 { upd(&mut self.w_in[i][j], g.w_in[i][j], true); }
            for j in 0..TOP_DIM { upd(&mut self.w_top[i][j], g.w_top[i][j], true); }
        }
    }
}

#[derive(Clone)]
pub struct FrozenOnionLayer {
    pub layer_id: u8,
    pub name: String,
    pub space: RelationSpace3x9,
    pub frozen_top: TopBuffer64x64,
    pub router_keys: Vec<[f64; 9]>,
    pub router_threshold: f64,
    pub audit_snapshot: Vec<f64>,
}

impl FrozenOnionLayer {
    pub fn routing_affinity(&self, x9: [f64; 9]) -> f64 {
        let q = unit9(x9);
        let mut best = 0.0_f64;
        for &k in &self.router_keys {
            let c = dot9(q, k);
            if c > self.router_threshold {
                let s = ((c - self.router_threshold) / (1.0 - self.router_threshold + 1e-9)).clamp(0.0, 1.0);
                let r2 = s * s;
                if r2 > best { best = r2; }
            }
        }
        best
    }

    pub fn score(&self, x9: [f64; 9]) -> f64 {
        let (_, y3, s3) = self.space.forward(x9);
        let (_, st) = self.frozen_top.forward(x9, y3);
        0.5 * s3 + 0.5 * st
    }

    pub fn max_weight_drift(&self) -> f64 {
        let cur = self.space.snapshot_flat();
        cur.iter().zip(self.audit_snapshot.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max)
    }
}

// ============================================================================
// 4. Natural Dialogue Onion Brain + Learned Turn-Focus Attention + Socratic Loop
// ============================================================================

#[derive(Clone)]
pub struct DialogueBrain {
    pub lex: MeaningLexicon,
    /// Stage 1: Learned 3x3 turn-transition matrix (maps Turn_t gist -> expected Turn_{t+1} gist!)
    pub w_turn_next: [[f64; 3]; 3],
    /// Stage 2/3: Learned Organ-2 Turn-Focus Attention weights (decides WHICH turns in a dialogue matter!)
    /// [speaker_match, q_turn_overlap, q_turn_3d_cos, recency_bias, cross_turn_shift_weight]
    pub w_focus: [f64; 5],
    /// Onion 3x9 + Top 64x64 layers
    pub frozen_layers: Vec<FrozenOnionLayer>,
    pub active_3x9: RelationSpace3x9,
    pub top_64: TopBuffer64x64,
    pub rng: FastRng,
}

impl DialogueBrain {
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let active_3x9 = RelationSpace3x9::new(1, "L1-Shallow-Dialogue".to_string(), &mut rng);
        let top_64 = TopBuffer64x64::new(&mut rng);
        Self {
            lex: MeaningLexicon::new(seed + 17),
            w_turn_next: rand_mat3(&mut rng, 0.85, 0.15),
            w_focus: [0.5, 0.8, 0.3, 0.2, 0.1], // Starts naive, refined via Socratic Hint-1 & Hint-2!
            frozen_layers: Vec::new(),
            active_3x9,
            top_64,
            rng,
        }
    }

    // ------------------------------------------------------------------------
    // Stage 1: Gist Memorization & Next-Turn Recall Training (ZERO verbatim char memorization!)
    // ------------------------------------------------------------------------
    pub fn train_stage1_gist_memory(&mut self, train_items: &[C3DialogueItem], epochs: usize) -> (f64, f64) {
        // Deduplicate dialogues so we train on unique real conversations
        let mut unique_turns: Vec<&[DialogueTurn]> = Vec::new();
        let mut seen_ctx: HashSet<&str> = HashSet::new();
        for it in train_items {
            if seen_ctx.insert(it.context_raw.as_str()) && it.turns.len() >= 2 {
                unique_turns.push(&it.turns);
            }
        }
        let n_dlg = unique_turns.len();
        let lr_vec = 0.045;
        let lr_mat = 0.015;

        for _ep in 0..epochs {
            for (di, turns) in unique_turns.iter().enumerate() {
                for t in 0..(turns.len() - 1) {
                    let g_cur = self.lex.encode_gist_3d(&turns[t].chunks);
                    let g_nxt = self.lex.encode_gist_3d(&turns[t + 1].chunks);
                    let pred = unit3(mat3x3_mul_vec3(&self.w_turn_next, g_cur));

                    // Pull predicted next-turn gist toward true next turn, push away from 3 random other-dialogue turns!
                    let pos_cos = dot3(pred, g_nxt);
                    let mut g_pred = [0.0; 3];
                    if pos_cos < 0.85 {
                        for r in 0..3 { g_pred[r] += (g_nxt[r] - pred[r]) * 0.6; }
                    }
                    // Negative turns from other conversations (prevents collapse to a single vector!)
                    for k in 1..=3 {
                        let od = (di + k * 37 + t * 13) % n_dlg;
                        if od == di { continue; }
                        let ot = &unique_turns[od][0];
                        let g_neg = self.lex.encode_gist_3d(&ot.chunks);
                        let nc = dot3(pred, g_neg);
                        if nc > -0.15 {
                            for r in 0..3 { g_pred[r] -= g_neg[r] * 0.25; }
                            // Also push negative turn's chunks slightly away
                            for &cid in &ot.chunks {
                                let v = self.lex.vec3[cid as usize];
                                self.lex.vec3[cid as usize] = unit3([
                                    v[0] - lr_vec * 0.15 * pred[0],
                                    v[1] - lr_vec * 0.15 * pred[1],
                                    v[2] - lr_vec * 0.15 * pred[2],
                                ]);
                            }
                        }
                    }

                    // Update W_turn_next (3x3) & positive next-turn chunk vectors
                    for r in 0..3 {
                        for c in 0..3 {
                            self.w_turn_next[r][c] += lr_mat * g_pred[r] * g_cur[c];
                        }
                    }
                    for &cid in &turns[t + 1].chunks {
                        let v = self.lex.vec3[cid as usize];
                        let w = (self.lex.idf(cid) / 6.0).clamp(0.2, 1.5);
                        self.lex.vec3[cid as usize] = unit3([
                            v[0] + lr_vec * w * pred[0] * 0.35,
                            v[1] + lr_vec * w * pred[1] * 0.35,
                            v[2] + lr_vec * w * pred[2] * 0.35,
                        ]);
                    }
                }
            }
        }

        // Measure Stage 1 Gist Continuation Recall@1 & Recall@3 (out of 16 candidate turns from memory!)
        let mut r1 = 0usize;
        let mut r3 = 0usize;
        let mut tot = 0usize;
        for (di, turns) in unique_turns.iter().take(200).enumerate() {
            for t in 0..(turns.len() - 1) {
                let g_cur = self.lex.encode_gist_3d(&turns[t].chunks);
                let pred = unit3(mat3x3_mul_vec3(&self.w_turn_next, g_cur));
                let true_g = self.lex.encode_gist_3d(&turns[t + 1].chunks);
                let (_, _, true_ov) = self.lex.gist_overlap(&turns[t].chunks, &turns[t + 1].chunks);
                let true_sc = dot3(pred, true_g) + 0.6 * true_ov;

                let mut rank = 1usize;
                for k in 1..16 {
                    let od = (di + k * 29 + t * 7) % n_dlg;
                    if od == di { continue; }
                    let ot = &unique_turns[od][k % unique_turns[od].len()];
                    let ng = self.lex.encode_gist_3d(&ot.chunks);
                    let (_, _, nov) = self.lex.gist_overlap(&turns[t].chunks, &ot.chunks);
                    let nsc = dot3(pred, ng) + 0.6 * nov;
                    if nsc >= true_sc {
                        rank += 1;
                    }
                }
                if rank == 1 { r1 += 1; }
                if rank <= 3 { r3 += 1; }
                tot += 1;
            }
        }
        (100.0 * r1 as f64 / tot.max(1) as f64, 100.0 * r3 as f64 / tot.max(1) as f64)
    }

    // ------------------------------------------------------------------------
    // Organ-2 Turn-Focus Attention + 9D Multi-Layer Dialogue Relation Encoding
    // ------------------------------------------------------------------------

    /// Compute Zero-Softmax ReLU^2 attention weights over dialogue turns!
    /// Optional Socratic Teacher scaffolding hints (ONLY used during interactive training, NEVER at test time!):
    ///   - `hint_turn`: Level-1 hint spotlighting the relevant speaker/turn
    ///   - `hint_bridge_turn`: Level-2 hint adding the adjacent causal/reply turn!
    fn compute_turn_attention(
        &self,
        item: &C3DialogueItem,
        hint_turn: Option<usize>,
        hint_bridge_turn: Option<usize>,
    ) -> (Vec<f64>, Vec<f64>) {
        let nt = item.turns.len().max(1);
        let q_gist = self.lex.encode_gist_3d(&item.q_chunks);
        let mut raw_scores = vec![0.0; nt];

        for (ti, turn) in item.turns.iter().enumerate() {
            // Speaker match: does the question mention this turn's speaker symbol (e.g. `男` or `女`, zero hardcoding!)?
            let spk_hit = if !turn.speaker.is_empty() && item.question.contains(turn.speaker.as_str()) {
                1.0
            } else {
                0.0
            };
            let (_, _, q_ov) = self.lex.gist_overlap(&item.q_chunks, &turn.chunks);
            let t_gist = self.lex.encode_gist_3d(&turn.chunks);
            let q_cos = dot3(q_gist, t_gist).max(0.0);
            let recency = (ti as f64 + 1.0) / (nt as f64);

            let mut sc = self.w_focus[0] * spk_hit
                + self.w_focus[1] * q_ov
                + self.w_focus[2] * q_cos
                + self.w_focus[3] * recency
                + 0.15;

            // Socratic Teacher scaffolding hints (strictly during training when student fails blind attempt!)
            if let Some(ht) = hint_turn {
                if ti == ht {
                    sc += 1.6;
                }
            }
            if let Some(hb) = hint_bridge_turn {
                if ti == hb {
                    sc += 1.2;
                }
            }
            raw_scores[ti] = sc.max(0.0);
        }

        // Zero-Softmax ReLU^2 normalization!
        let mut primary = vec![0.0; nt];
        let mut sum_p = 1e-9;
        for ti in 0..nt {
            let a = raw_scores[ti] * raw_scores[ti];
            primary[ti] = a;
            sum_p += a;
        }
        for ti in 0..nt {
            primary[ti] /= sum_p;
        }

        // Deeper Cross-Turn Context attention: shifts spotlight onto adjacent reply/cause turns (`ti-1`, `ti+1`)!
        let mut neighbor = vec![0.0; nt];
        let mut sum_n = 1e-9;
        for ti in 0..nt {
            let mut acc = 0.0;
            if ti > 0 { acc += primary[ti - 1] * 0.9; }
            if ti + 1 < nt { acc += primary[ti + 1] * 1.1; }
            if let Some(hb) = hint_bridge_turn {
                if ti == hb { acc += 1.5; }
            }
            neighbor[ti] = acc;
            sum_n += acc;
        }
        for ti in 0..nt {
            neighbor[ti] /= sum_n;
        }
        (primary, neighbor)
    }

    /// Encode each candidate choice into a 9D `(Shallow-Focus 3D | Choice-Gist-Match 3D | Deep-CrossTurn 3D)` vector,
    /// centered across the sibling choices of THIS dialogue!
    fn encode_choices_9d(
        &self,
        item: &C3DialogueItem,
        hint_turn: Option<usize>,
        hint_bridge_turn: Option<usize>,
    ) -> (Vec<[f64; 9]>, Vec<f64>) {
        let (attn_p, attn_n) = self.compute_turn_attention(item, hint_turn, hint_bridge_turn);
        let nc = item.choices.len();
        let q_gist = self.lex.encode_gist_3d(&item.q_chunks);

        // Build speaker-matched turns vs non-speaker turns
        let mut raw_feats: Vec<[f64; 9]> = Vec::with_capacity(nc);
        for ci in 0..nc {
            let c_chunks = &item.c_chunks[ci];
            let c_gist = self.lex.encode_gist_3d(c_chunks);

            // Channel L (0..3): Shallow Focused-Turn Direct Alignment
            let mut att_rec = 0.0;
            let mut att_prec = 0.0;
            let mut att_cos = 0.0;
            // Channel M (3..6): Max-Turn Sharp Peak + Speaker-Specific vs Other-Speaker Contrast!
            let mut max_turn_f1 = 0.0_f64;
            let mut spk_f1 = 0.0;
            let mut other_spk_f1 = 0.0;
            let mut spk_w = 1e-6;
            let mut oth_w = 1e-6;
            // Channel R (6..9): Deeper Cross-Turn Causal/Reply Bridge + Turn-Transition Coherence + Non-Question New Info!
            let mut nbr_f1 = 0.0;
            let mut trans_coh = 0.0;
            let (_, _, q_c_ov) = self.lex.gist_overlap(&item.q_chunks, c_chunks);

            for (ti, turn) in item.turns.iter().enumerate() {
                let (rec, prec, f1) = self.lex.gist_overlap(&turn.chunks, c_chunks);
                let t_gist = self.lex.encode_gist_3d(&turn.chunks);
                let tc = dot3(t_gist, c_gist);
                att_rec += attn_p[ti] * rec;
                att_prec += attn_p[ti] * prec;
                att_cos += attn_p[ti] * tc;

                if f1 > max_turn_f1 {
                    max_turn_f1 = f1;
                }
                let spk_hit = !turn.speaker.is_empty() && item.question.contains(turn.speaker.as_str());
                if spk_hit {
                    spk_f1 += f1;
                    spk_w += 1.0;
                } else {
                    other_spk_f1 += f1;
                    oth_w += 1.0;
                }

                // Deeper cross-turn neighbor alignment & Stage-1 learned turn-transition coherence!
                nbr_f1 += attn_n[ti] * (0.5 * rec + 0.5 * prec);
                let pred_next = unit3(mat3x3_mul_vec3(&self.w_turn_next, t_gist));
                trans_coh += attn_p[ti] * dot3(pred_next, c_gist);
            }
            let spk_contrast = (spk_f1 / spk_w) - (other_spk_f1 / oth_w);
            let q_gist_cos = dot3(q_gist, c_gist);
            let new_info_gain = (att_prec - 0.5 * q_c_ov).max(-0.5);

            raw_feats.push([
                att_rec * 2.0,
                att_prec * 2.0,
                att_cos,
                max_turn_f1 * 2.0,
                spk_contrast * 2.0,
                q_gist_cos,
                nbr_f1 * 2.5,
                trans_coh,
                new_info_gain * 1.5,
            ]);
        }

        // Zero-center each of the 9 channels across the sibling choices of THIS question!
        let mut mean = [0.0; 9];
        for f in &raw_feats {
            for j in 0..9 { mean[j] += f[j] / (nc.max(1) as f64); }
        }
        for f in &mut raw_feats {
            for j in 0..9 { f[j] -= mean[j]; }
        }
        (raw_feats, attn_p)
    }

    fn score_live_only(&self, x9: [f64; 9]) -> (Rel3x9Cache, Top64Cache, f64) {
        let (rc, y3, s3) = self.active_3x9.forward(x9);
        let (tc, st) = self.top_64.forward(x9, y3);
        (rc, tc, 0.5 * s3 + 0.5 * st)
    }

    /// Full Onion Choice Prediction: ReLU^2 local attention routes to matching frozen 3x9 layer or live Top 64x64!
    pub fn predict_choice_onion(
        &self,
        item: &C3DialogueItem,
        hint_turn: Option<usize>,
        hint_bridge_turn: Option<usize>,
    ) -> (usize, String, Vec<f64>) {
        let (feats, attn_p) = self.encode_choices_9d(item, hint_turn, hint_bridge_turn);
        let mut best_ci = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        let mut used_route = String::new();

        for (ci, &x9) in feats.iter().enumerate() {
            let mut best_fl: Option<(usize, f64)> = None;
            for (idx, fl) in self.frozen_layers.iter().enumerate() {
                let aff = fl.routing_affinity(x9);
                if aff > 0.25 && best_fl.map(|(_, ba)| aff > ba).unwrap_or(true) {
                    best_fl = Some((idx, aff));
                }
            }
            let (sc, route) = if let Some((idx, _)) = best_fl {
                let fl = &self.frozen_layers[idx];
                (fl.score(x9), format!("Frozen-L{}({})", fl.layer_id, fl.name))
            } else {
                let (_, _, s) = self.score_live_only(x9);
                (s, format!("Live-Top64(L{})", self.active_3x9.layer))
            };
            if sc > best_sc {
                best_sc = sc;
                best_ci = ci;
                used_route = route;
            }
        }
        (best_ci, used_route, attn_p)
    }

    fn predict_choice_live_only(&self, item: &C3DialogueItem) -> usize {
        let (feats, _) = self.encode_choices_9d(item, None, None);
        let mut best_ci = 0;
        let mut best_sc = f64::NEG_INFINITY;
        for (ci, &x9) in feats.iter().enumerate() {
            let (_, _, s) = self.score_live_only(x9);
            if s > best_sc {
                best_sc = s;
                best_ci = ci;
            }
        }
        best_ci
    }

    /// One exact analytical cross-entropy step over the 3~4 choices of a dialogue!
    fn train_mc_step_live(&mut self, feats: &[[f64; 9]], gold: usize, lr_3x9: f64, lr_top: f64) -> f64 {
        let nc = feats.len();
        let mut caches = Vec::with_capacity(nc);
        let mut scores = Vec::with_capacity(nc);
        let mut max_s = f64::NEG_INFINITY;
        for &x9 in feats {
            let (rc, tc, s) = self.score_live_only(x9);
            if s > max_s { max_s = s; }
            scores.push(s);
            caches.push((rc, tc));
        }
        let mut probs = vec![0.0; nc];
        let mut sum_e = 0.0;
        for i in 0..nc {
            probs[i] = ((scores[i] - max_s) * 2.5).exp();
            sum_e += probs[i];
        }
        for i in 0..nc { probs[i] /= sum_e; }
        let loss = -(probs[gold].max(1e-9)).ln();
        // Error dead-zone ("能不动就不动"): already clearly understood -> 0 weight mutation!
        if loss < 0.12 {
            return loss;
        }
        let mut g_rel = Rel3x9Grad::zero();
        let mut g_top = Top64Grad::zero();
        for i in 0..nc {
            let ds = 0.5 * 2.5 * (probs[i] - if i == gold { 1.0 } else { 0.0 });
            let (ref rc, ref tc) = caches[i];
            let (_, gy3) = self.top_64.backward(tc, ds, &mut g_top);
            let _ = self.active_3x9.backward(rc, gy3, ds, &mut g_rel);
        }
        self.active_3x9.apply_sgd(&g_rel, lr_3x9, 5e-4);
        self.top_64.apply_sgd(&g_top, lr_top, 5e-4);
        loss
    }

    /// Teacher helper (training ONLY): identifies the evidence turn & adjacent bridge turn for scaffolding!
    fn teacher_locate_evidence_turns(&self, item: &C3DialogueItem) -> (usize, Option<usize>) {
        let gold_chunks = &item.c_chunks[item.answer_idx];
        let mut best_t = 0usize;
        let mut best_sc = -1.0_f64;
        for (ti, turn) in item.turns.iter().enumerate() {
            let (rec, prec, f1) = self.lex.gist_overlap(&turn.chunks, gold_chunks);
            let sc = f1 + 0.3 * prec + 0.2 * rec;
            if sc > best_sc {
                best_sc = sc;
                best_t = ti;
            }
        }
        // Adjacent turn carrying question/causal context
        let bridge = if best_t > 0 {
            Some(best_t - 1)
        } else if best_t + 1 < item.turns.len() {
            Some(best_t + 1)
        } else {
            None
        };
        (best_t, bridge)
    }

    /// Socratic Guided Teaching on one dialogue!
    /// Returns outcome code: 0 = Self-Solved (0 hints!), 1 = Hint-1 Solved, 2 = Hint-2 Solved, 3 = Teacher-Revealed.
    pub fn socratic_teach_one(&mut self, item: &C3DialogueItem, lr_3x9: f64, lr_top: f64) -> u8 {
        // Attempt 0: Student tries completely BLIND (ZERO hints)!
        let (feats0, attn0) = self.encode_choices_9d(item, None, None);
        let pred0 = self.predict_choice_live_only(item);
        if pred0 == item.answer_idx {
            // Positive confirmation! Only tiny dead-zone stabilizing update!
            self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9 * 0.25, lr_top * 0.25);
            return 0;
        }

        // Teacher does NOT give the answer yet!
        // Hint Level 1: Spotlight the key turn / speaker and ask student to think again!
        let (ev_turn, bridge_turn) = self.teacher_locate_evidence_turns(item);
        let (feats1, _) = self.encode_choices_9d(item, Some(ev_turn), None);
        let mut pred1 = 0;
        let mut best1 = f64::NEG_INFINITY;
        for (ci, &x9) in feats1.iter().enumerate() {
            let (_, _, s) = self.score_live_only(x9);
            if s > best1 { best1 = s; pred1 = ci; }
        }
        if pred1 == item.answer_idx {
            // Student figured it out once spotlighted!
            // Teach Organ-2 focus weights (`w_focus`) to pay attention to that turn ON ITS OWN next time!
            let t_ev = &item.turns[ev_turn];
            let spk_hit = if !t_ev.speaker.is_empty() && item.question.contains(t_ev.speaker.as_str()) { 1.0 } else { 0.0 };
            let (_, _, q_ov) = self.lex.gist_overlap(&item.q_chunks, &t_ev.chunks);
            let q_cos = dot3(self.lex.encode_gist_3d(&item.q_chunks), self.lex.encode_gist_3d(&t_ev.chunks)).max(0.0);
            let rec = (ev_turn as f64 + 1.0) / (item.turns.len().max(1) as f64);
            let miss_mass = (1.0 - attn0[ev_turn]).clamp(0.0, 1.0);
            self.w_focus[0] = (self.w_focus[0] + 0.04 * miss_mass * spk_hit).clamp(0.0, 3.0);
            self.w_focus[1] = (self.w_focus[1] + 0.04 * miss_mass * q_ov).clamp(0.0, 3.0);
            self.w_focus[2] = (self.w_focus[2] + 0.03 * miss_mass * q_cos).clamp(0.0, 3.0);
            self.w_focus[3] = (self.w_focus[3] + 0.02 * miss_mass * (rec - 0.5)).clamp(0.0, 2.0);
            // Consolidate the student's OWN successful reasoning path (using unhinted features gently + hinted features)
            self.train_mc_step_live(&feats1, item.answer_idx, lr_3x9 * 0.6, lr_top * 0.6);
            self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9 * 0.5, lr_top * 0.5);
            return 1;
        }

        // Hint Level 2: Still couldn't deduce -> Teacher adds the adjacent causal/reply bridge turn (STILL NO ANSWER!)
        if let Some(bt) = bridge_turn {
            let (feats2, _) = self.encode_choices_9d(item, Some(ev_turn), Some(bt));
            let mut pred2 = 0;
            let mut best2 = f64::NEG_INFINITY;
            for (ci, &x9) in feats2.iter().enumerate() {
                let (_, _, s) = self.score_live_only(x9);
                if s > best2 { best2 = s; pred2 = ci; }
            }
            if pred2 == item.answer_idx {
                // Student solved via 2-turn bridge! Consolidate!
                self.w_focus[4] = (self.w_focus[4] + 0.04).clamp(0.0, 2.5);
                self.train_mc_step_live(&feats2, item.answer_idx, lr_3x9 * 0.8, lr_top * 0.8);
                self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9 * 0.6, lr_top * 0.6);
                return 2;
            }
        }

        // Level 3 Fallback: Student genuinely couldn't deduce even after 2 hints -> Teacher demonstrates answer,
        // updates active 3x9 + Top 64x64, then student RE-TRIES blind!
        for _ in 0..3 {
            self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9, lr_top);
            if self.predict_choice_live_only(item) == item.answer_idx {
                break;
            }
        }
        3
    }

    /// Baseline: Traditional "slam the answer directly" teacher (for honest A/B comparison!).
    pub fn direct_teach_one(&mut self, item: &C3DialogueItem, lr_3x9: f64, lr_top: f64) {
        let (feats0, _) = self.encode_choices_9d(item, None, None);
        self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9, lr_top);
    }

    pub fn eval_live_acc(&self, items: &[C3DialogueItem]) -> f64 {
        if items.is_empty() { return 1.0; }
        let ok = items.iter().filter(|it| self.predict_choice_live_only(it) == it.answer_idx).count();
        (ok as f64) / (items.len() as f64)
    }

    pub fn eval_onion_acc(&self, items: &[C3DialogueItem]) -> (usize, usize) {
        let mut ok = 0usize;
        for it in items {
            if self.predict_choice_onion(it, None, None).0 == it.answer_idx {
                ok += 1;
            }
        }
        (ok, items.len())
    }

    /// Freeze current mastered Layer into permanent 3x9 OnionLayer and grow a new layer above it!
    pub fn freeze_and_grow_layer(&mut self, mastered_items: &[C3DialogueItem], next_name: &str) {
        let mut frozen_space = self.active_3x9.clone();
        frozen_space.frozen = true;
        let audit_snapshot = frozen_space.snapshot_flat();

        let mut router_keys: Vec<[f64; 9]> = Vec::new();
        for it in mastered_items {
            let (feats, _) = self.encode_choices_9d(it, None, None);
            let u = unit9(feats[it.answer_idx]);
            if router_keys.len() < 48 && router_keys.iter().all(|&k| dot9(k, u) < 0.90) {
                router_keys.push(u);
            }
        }
        let lid = self.active_3x9.layer;
        let lname = self.active_3x9.name.clone();
        self.frozen_layers.push(FrozenOnionLayer {
            layer_id: lid,
            name: lname,
            space: frozen_space,
            frozen_top: self.top_64.clone(),
            router_keys,
            router_threshold: 0.62,
            audit_snapshot,
        });
        self.active_3x9 = RelationSpace3x9::new(lid + 1, next_name.to_string(), &mut self.rng);
        self.top_64 = TopBuffer64x64::new(&mut self.rng);
    }
}

// ============================================================================
// 5. Data Loading & Strict Context-Disjoint Train/Blind Split on Real C3 Dialogues
// ============================================================================

fn parse_dialogue_turns(ctx: &str, lex: &mut MeaningLexicon, update_df: bool) -> Vec<DialogueTurn> {
    let mut turns = Vec::new();
    for line in ctx.split('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let (speaker, body) = if let Some(pos) = trimmed.find('：') {
            (trimmed[..pos].trim().to_string(), trimmed[pos + '：'.len_utf8()..].trim().to_string())
        } else if let Some(pos) = trimmed.find(':') {
            (trimmed[..pos].trim().to_string(), trimmed[pos + 1..].trim().to_string())
        } else {
            (String::new(), trimmed.to_string())
        };
        if body.is_empty() { continue; }
        let chunks = lex.extract_chunks(&body, update_df);
        turns.push(DialogueTurn { speaker, text: body, chunks });
    }
    turns
}

fn load_c3_dialogues(path: &Path, lex: &mut MeaningLexicon, max_train_ctx: usize, max_test_ctx: usize) -> std::io::Result<(Vec<C3DialogueItem>, Vec<C3DialogueItem>)> {
    let f = File::open(path)?;
    let r = BufReader::new(f);
    let mut raw_records: Vec<(String, String, Vec<String>, usize)> = Vec::new();

    for line_res in r.lines() {
        let Ok(line) = line_res else { continue };
        let chars: Vec<char> = line.chars().collect();
        let Some(split) = extract_json_field_str(&chars, "split") else { continue };
        if split != "train" { continue; }
        let Some(ctx) = extract_json_field_str(&chars, "context") else { continue };
        // Keep real multi-turn dialogues (lines with speaker colon `：`)
        if ctx.matches('：').count() < 2 || !ctx.contains('\n') { continue; }
        let Some(q) = extract_json_field_str(&chars, "question") else { continue };
        let Some(ans) = extract_json_field_str(&chars, "answer") else { continue };
        let Some(choices) = extract_json_field_str_array(&chars, "choice") else { continue };
        if choices.len() < 3 || ans.is_empty() { continue; }
        let Some(ans_idx) = choices.iter().position(|c| c == &ans) else { continue };
        raw_records.push((ctx, q, choices, ans_idx));
    }

    // Group strictly by unique context so ZERO dialogue ever leaks from train to blind test!
    let mut train_ctxs: HashSet<String> = HashSet::new();
    let mut test_ctxs: HashSet<String> = HashSet::new();
    let mut train_raw = Vec::new();
    let mut test_raw = Vec::new();

    for rec in raw_records {
        if train_ctxs.contains(&rec.0) {
            train_raw.push(rec);
        } else if test_ctxs.contains(&rec.0) {
            test_raw.push(rec);
        } else if train_ctxs.len() < max_train_ctx {
            train_ctxs.insert(rec.0.clone());
            train_raw.push(rec);
        } else if test_ctxs.len() < max_test_ctx {
            test_ctxs.insert(rec.0.clone());
            test_raw.push(rec);
        } else {
            break;
        }
    }

    // Build train items (updating online DF strictly on train dialogues!)
    let mut train_items = Vec::with_capacity(train_raw.len());
    for (ctx, q, choices, ans_idx) in train_raw {
        let turns = parse_dialogue_turns(&ctx, lex, true);
        if turns.len() < 2 { continue; }
        let q_chunks = lex.extract_chunks(&q, false);
        let c_chunks: Vec<Vec<u32>> = choices.iter().map(|c| lex.extract_chunks(c, false)).collect();
        // Classify shallow vs deeper relation purely by whether the gold answer has strong surface overlap with a single turn!
        let max_gold_ov = turns
            .iter()
            .map(|t| lex.gist_overlap(&t.chunks, &c_chunks[ans_idx]).2)
            .fold(0.0_f64, f64::max);
        let is_deep = max_gold_ov < 0.35;
        train_items.push(C3DialogueItem {
            context_raw: ctx, turns, question: q, q_chunks, choices, c_chunks, answer_idx: ans_idx, is_deep_relation: is_deep,
        });
    }

    // Build strictly held-out blind test items (update_df = false!)
    let mut test_items = Vec::with_capacity(test_raw.len());
    for (ctx, q, choices, ans_idx) in test_raw {
        let turns = parse_dialogue_turns(&ctx, lex, false);
        if turns.len() < 2 { continue; }
        let q_chunks = lex.extract_chunks(&q, false);
        let c_chunks: Vec<Vec<u32>> = choices.iter().map(|c| lex.extract_chunks(c, false)).collect();
        let max_gold_ov = turns
            .iter()
            .map(|t| lex.gist_overlap(&t.chunks, &c_chunks[ans_idx]).2)
            .fold(0.0_f64, f64::max);
        let is_deep = max_gold_ov < 0.35;
        test_items.push(C3DialogueItem {
            context_raw: ctx, turns, question: q, q_chunks, choices, c_chunks, answer_idx: ans_idx, is_deep_relation: is_deep,
        });
    }

    Ok((train_items, test_items))
}

fn eval_bm25_surface_baseline(lex: &MeaningLexicon, items: &[C3DialogueItem]) -> (usize, usize) {
    let mut ok = 0usize;
    for it in items {
        let mut best_c = 0;
        let mut best_s = -1.0_f64;
        for (ci, cc) in it.c_chunks.iter().enumerate() {
            let s = it.turns.iter().map(|t| lex.gist_overlap(&t.chunks, cc).2).fold(0.0_f64, f64::max);
            if s > best_s { best_s = s; best_c = ci; }
        }
        if best_c == it.answer_idx { ok += 1; }
    }
    (ok, items.len())
}

// ============================================================================
// 6. Public Entrypoint: `hermitcrab_rs test-dialogue`
// ============================================================================

pub fn run_dialogue_teacher_verification() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    println!("========================================================================================");
    println!(" HermitCrab Real Natural Dialogue Experiment (C3 Chinese Dialogues)");
    println!(" Stage 1: Gist Memory -> Stage 2: Shallow Relations -> Stage 3: Deep Relations (Socratic)");
    println!(" (ZERO hardcoded Chinese cue/stopword/speaker tables | Pure CPU Rust)");
    println!("========================================================================================");

    let data_path = Path::new("data/chinese_open/qg_datasets/c3_reasoning_qa.jsonl");
    let mut brain = DialogueBrain::new(20261208);

    // Load 400 unique train dialogues (~550 QA) + 400 strictly unseen blind dialogues (~550 QA, 0 overlap!)
    let (train_all, test_all) = load_c3_dialogues(data_path, &mut brain.lex, 400, 400)?;
    let train_shallow: Vec<C3DialogueItem> = train_all.iter().filter(|x| !x.is_deep_relation).cloned().collect();
    let train_deep: Vec<C3DialogueItem> = train_all.iter().filter(|x| x.is_deep_relation).cloned().collect();
    let test_shallow: Vec<C3DialogueItem> = test_all.iter().filter(|x| !x.is_deep_relation).cloned().collect();
    let test_deep: Vec<C3DialogueItem> = test_all.iter().filter(|x| x.is_deep_relation).cloned().collect();

    println!(
        "\n[Dataset] Loaded real C3 Chinese multi-turn dialogues (strict context-disjoint split!):"
    );
    println!(
        "  - Train Pool : {} QAs ({} shallow direct + {} deeper cross-turn/implied) | open meaning-chunks = {}",
        train_all.len(), train_shallow.len(), train_deep.len(), brain.lex.id_to_chunk.len()
    );
    println!(
        "  - Blind Test : {} QAs ({} shallow direct + {} deeper cross-turn/implied) [ZERO hints, ZERO overlap!]",
        test_all.len(), test_shallow.len(), test_deep.len()
    );

    let rand_exp: f64 = test_all.iter().map(|it| 1.0 / (it.choices.len() as f64)).sum::<f64>() * 100.0 / (test_all.len() as f64);
    let (bm_ok, bm_n) = eval_bm25_surface_baseline(&brain.lex, &test_all);
    let (bm_sh_ok, bm_sh_n) = eval_bm25_surface_baseline(&brain.lex, &test_shallow);
    let (bm_dp_ok, bm_dp_n) = eval_bm25_surface_baseline(&brain.lex, &test_deep);
    println!(
        "\n[Hard Baselines on {} Unseen Real C3 Dialogues]",
        test_all.len()
    );
    println!("  - Random Guess Baseline        : {:.2}%", rand_exp);
    println!(
        "  - Pure Surface Overlap (BM25)  : {}/{} = {:.2}% (Shallow {:.2}% | Deeper {:.2}%)",
        bm_ok, bm_n, 100.0 * bm_ok as f64 / bm_n as f64,
        100.0 * bm_sh_ok as f64 / bm_sh_n.max(1) as f64,
        100.0 * bm_dp_ok as f64 / bm_dp_n.max(1) as f64,
    );

    // ========================================================================
    // STAGE 1: Gist Memorization & Next-Turn Recall (Not verbatim char-by-char!)
    // ========================================================================
    println!("\n[Stage 1] Gist Memorization & Dialogue Continuation (remembering meaning chunks, NOT char-by-char!)");
    let (r1, r3) = brain.train_stage1_gist_memory(&train_all, 6);
    println!(
        "  Next-Turn Gist Recall (16-way, random=6.25%): Recall@1 = {:.2}% | Recall@3 = {:.2}%",
        r1, r3
    );
    // Show how the model remembers the GIST of 2 real memorized dialogues
    for it in train_all.iter().take(2) {
        let t0_g = brain.lex.top_gist_words(&it.turns[0].chunks, 4);
        let t1_g = brain.lex.top_gist_words(&it.turns[1].chunks, 4);
        println!("    [Gist Memory] 原话1「{}：{}」 -> 记住的核心意群: {:?}", it.turns[0].speaker, it.turns[0].text, t0_g);
        println!("                  接话2「{}：{}」 -> 记住的核心意群: {:?}", it.turns[1].speaker, it.turns[1].text, t1_g);
    }

    // Clone Stage-1 brain for fair A/B comparison: Direct-Answer Teacher vs Socratic Guided Teacher!
    let mut direct_brain = brain.clone();

    // ========================================================================
    // CONTROL A: Traditional Direct-Answer Teacher ("一上来直接把答案拍脸上")
    // ========================================================================
    println!("\n[Control A — Direct-Answer Teacher] Slamming gold answer directly (3 passes on Train Pool)...");
    for _ in 0..3 {
        for it in &train_all {
            direct_brain.direct_teach_one(it, 0.03, 0.02);
        }
    }
    let (dir_ok, dir_n) = direct_brain.eval_onion_acc(&test_all);
    let (dir_sh_ok, dir_sh_n) = direct_brain.eval_onion_acc(&test_shallow);
    let (dir_dp_ok, dir_dp_n) = direct_brain.eval_onion_acc(&test_deep);
    println!(
        "  >> Direct-Answer Blind Test    : {}/{} = {:.2}% (Shallow {:.2}% | Deeper {:.2}%)",
        dir_ok, dir_n, 100.0 * dir_ok as f64 / dir_n as f64,
        100.0 * dir_sh_ok as f64 / dir_sh_n.max(1) as f64,
        100.0 * dir_dp_ok as f64 / dir_dp_n.max(1) as f64,
    );

    // ========================================================================
    // STAGE 2 (SOCRATIC): Teach Shallow Dialogue Relations (Speaker + Direct Turn Grounding)
    // ========================================================================
    println!("\n[Stage 2 — Socratic Teacher] Teaching Shallow Dialogue Relations ({} dialogues, progressive hints!)", train_shallow.len());
    for round in 1..=3 {
        let mut counts = [0usize; 4];
        for it in &train_shallow {
            let code = brain.socratic_teach_one(it, 0.03, 0.02);
            counts[code as usize] += 1;
        }
        let n = train_shallow.len().max(1) as f64;
        println!(
            "  Round {}: Self-Solved={:.1}% ({}) | Hint1(Speaker/Turn)={:.1}% ({}) | Hint2(Bridge)={:.1}% ({}) | Revealed={:.1}% ({})",
            round,
            100.0 * counts[0] as f64 / n, counts[0],
            100.0 * counts[1] as f64 / n, counts[1],
            100.0 * counts[2] as f64 / n, counts[2],
            100.0 * counts[3] as f64 / n, counts[3],
        );
    }
    println!(
        "  Learned Organ-2 Focus Weights (from Socratic Hint-1/2): spk={:.3}, q_ov={:.3}, q_cos={:.3}, recency={:.3}, bridge={:.3}",
        brain.w_focus[0], brain.w_focus[1], brain.w_focus[2], brain.w_focus[3], brain.w_focus[4]
    );
    let (s2_ok, s2_n) = brain.eval_onion_acc(&test_all);
    let (s2_sh_ok, s2_sh_n) = brain.eval_onion_acc(&test_shallow);
    let (s2_dp_ok, s2_dp_n) = brain.eval_onion_acc(&test_deep);
    println!(
        "  >> After Stage 2 (Shallow Only): {}/{} = {:.2}% (Shallow {:.2}% | Deeper {:.2}%)",
        s2_ok, s2_n, 100.0 * s2_ok as f64 / s2_n as f64,
        100.0 * s2_sh_ok as f64 / s2_sh_n.max(1) as f64,
        100.0 * s2_dp_ok as f64 / s2_dp_n.max(1) as f64,
    );

    // ========================================================================
    // STAGE 3 (SOCRATIC + TOP 64x64 MITOSIS): Teach Deeper Cross-Turn & Implied Relations!
    // ========================================================================
    println!("\n[Stage 3 — Socratic Teacher + Top 64x64 Mitosis] Teaching Deeper Relations ({} dialogues)...", train_deep.len());
    let before_shallow_acc = brain.eval_live_acc(&train_shallow);
    let snap_3x9 = brain.active_3x9.clone();
    let snap_top = brain.top_64.clone();
    let snap_focus = brain.w_focus;

    for round in 1..=3 {
        let mut counts = [0usize; 4];
        for it in &train_deep {
            let code = brain.socratic_teach_one(it, 0.035, 0.025);
            counts[code as usize] += 1;
        }
        let n = train_deep.len().max(1) as f64;
        println!(
            "  [Probe Top64] Round {}: Self-Solved={:.1}% | Hint1={:.1}% | Hint2={:.1}% | Revealed={:.1}%",
            round,
            100.0 * counts[0] as f64 / n,
            100.0 * counts[1] as f64 / n,
            100.0 * counts[2] as f64 / n,
            100.0 * counts[3] as f64 / n,
        );
    }

    let after_shallow_acc = brain.eval_live_acc(&train_shallow);
    let forgetting = (before_shallow_acc - after_shallow_acc).max(0.0);
    if forgetting > FORGET_THRESHOLD {
        println!(
            "  [MITOSIS TRIGGERED @ Stage 3 Deeper Relations!] Mutating Top 64x64 caused {:.2}% forgetting on Shallow Dialogues ({:.1}% -> {:.1}% > {:.1}% thresh)!",
            forgetting * 100.0, before_shallow_acc * 100.0, after_shallow_acc * 100.0, FORGET_THRESHOLD * 100.0
        );
        println!("  -> Rolling back Top 64x64 -> Freezing Layer 1 (Shallow 3x9) -> Growing Layer 2 (Deep 3x9)!");
        brain.active_3x9 = snap_3x9;
        brain.top_64 = snap_top;
        brain.w_focus = snap_focus;
        brain.freeze_and_grow_layer(&train_shallow, "L2-Deep-Dialogue");

        // Re-teach Stage 3 cleanly in the newly grown Layer 2!
        for _ in 0..3 {
            for it in &train_deep {
                brain.socratic_teach_one(it, 0.035, 0.025);
            }
        }
    } else {
        println!(
            "  [Top 64x64 COMPATIBLE @ Stage 3] Shallow forgetting = {:.2}% ({:.1}% -> {:.1}% <= {:.1}%) -> Absorbed in Layer 1 (NO split).",
            forgetting * 100.0, before_shallow_acc * 100.0, after_shallow_acc * 100.0, FORGET_THRESHOLD * 100.0
        );
    }

    // ========================================================================
    // FINAL BLIND EVALUATION + REAL UNSEEN DIALOGUE CASE WALKTHROUGHS
    // ========================================================================
    let (fin_ok, fin_n) = brain.eval_onion_acc(&test_all);
    let (fin_sh_ok, fin_sh_n) = brain.eval_onion_acc(&test_shallow);
    let (fin_dp_ok, fin_dp_n) = brain.eval_onion_acc(&test_deep);
    let max_drift = brain.frozen_layers.iter().map(|fl| fl.max_weight_drift()).fold(0.0_f64, f64::max);

    println!("\n========================================================================================");
    println!(" FINAL BLIND EVALUATION ON {} STRICTLY UNSEEN REAL C3 CHINESE DIALOGUES (0 HINTS!)", fin_n);
    println!("========================================================================================");
    println!("  Random Baseline                      : {:6.2}%", rand_exp);
    println!(
        "  Pure Surface Overlap (BM25)          : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        bm_ok, bm_n, 100.0 * bm_ok as f64 / bm_n as f64,
        100.0 * bm_sh_ok as f64 / bm_sh_n.max(1) as f64,
        100.0 * bm_dp_ok as f64 / bm_dp_n.max(1) as f64,
    );
    println!(
        "  Control A (Direct-Answer Teacher)    : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        dir_ok, dir_n, 100.0 * dir_ok as f64 / dir_n as f64,
        100.0 * dir_sh_ok as f64 / dir_sh_n.max(1) as f64,
        100.0 * dir_dp_ok as f64 / dir_dp_n.max(1) as f64,
    );
    println!(
        "  Stage 2 Only (Socratic Shallow)      : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        s2_ok, s2_n, 100.0 * s2_ok as f64 / s2_n as f64,
        100.0 * s2_sh_ok as f64 / s2_sh_n.max(1) as f64,
        100.0 * s2_dp_ok as f64 / s2_dp_n.max(1) as f64,
    );
    println!(
        "  Stage 3 Full (Socratic + Onion 3x9)  : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        fin_ok, fin_n, 100.0 * fin_ok as f64 / fin_n as f64,
        100.0 * fin_sh_ok as f64 / fin_sh_n.max(1) as f64,
        100.0 * fin_dp_ok as f64 / fin_dp_n.max(1) as f64,
    );
    println!(
        "  Frozen Onion Layers = {} | Max Frozen Drift = {:.10} | Wall Time = {:.2}s",
        brain.frozen_layers.len(), max_drift, t0.elapsed().as_secs_f64()
    );

    // Honest Case Study: show 3 solved unseen dialogues + 2 failed unseen deeper dialogues!
    println!("\n[Unseen Real C3 Dialogue Case Audit — Honest Wins & Failures]");
    let mut shown_win = 0usize;
    let mut shown_fail = 0usize;
    for it in &test_all {
        let (pred, route, attn) = brain.predict_choice_onion(it, None, None);
        let best_t = attn.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
        if pred == it.answer_idx && it.is_deep_relation && shown_win < 3 {
            println!("  [WIN / Deep] 问：{} | 聚焦轮次 #{}:「{}：{}」", it.question, best_t, it.turns[best_t].speaker, it.turns[best_t].text);
            println!("               模型选：「{}」 == 正确答案（经 {}）", it.choices[pred], route);
            shown_win += 1;
        } else if pred != it.answer_idx && it.is_deep_relation && shown_fail < 2 {
            println!("  [FAIL / Deep] 问：{} | 对话首尾：「{}」...「{}」", it.question, it.turns[0].text, it.turns.last().unwrap().text);
            println!("                模型误选：「{}」 vs 正确答案：「{}」（经 {}）", it.choices[pred], it.choices[it.answer_idx], route);
            shown_fail += 1;
        }
        if shown_win >= 3 && shown_fail >= 2 { break; }
    }
    println!("========================================================================================");
    Ok(())
}
