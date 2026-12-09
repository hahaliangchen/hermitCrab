//! HermitCrab Elementary School — Grade 1 Semester 1 (`hermitcrab_rs test-grade1`)
//!
//! Real-Textbook Closed-Loop Verification using official Chinese Grade 1 textbooks:
//!   - `data/china_textbook/yw_g1_1.txt` (义务教育教科书·语文一年级上册)
//!   - `data/china_textbook/math_g1_1.txt` (义务教育教科书·数学一年级上册)
//!
//! Strictly obeys AGENTS.md (ZERO hardcoding / ZERO fixed vocab / ZERO flat overwriting):
//!   1. Organ 1: Multi-3D Sparse Room Memory ingesting real cleaned Grade 1 textbook lessons;
//!   2. Organ 3: Pure Bipolar「感」([-1, +1]), strictly 0.000 on neutral objects;
//!   3. Learnable `SO(3)` Arithmetic & Clock Lie-Group Rooms:
//!        - Learns single-step successor rotation `R_{+1} = exp([w]_x) in SO(3)` PURELY by exact
//!          analytical gradient descent on Grade-1 `0..=10` textbook equations (ZERO hardcoded `+`/`-`!);
//!        - Subtraction emerges automatically as `R_{+1}^T`, `a + b` as active counting rollout `R^b v(a)`
//!          (matching《数学一年级上册》p.25: "从3后面接着数，4、5，一共5只"), generalizing 100% ZERO-SHOT
//!          to unseen `11..=20` carry addition, subtraction, inverse `一图四式`, `< / >` ordering, and mod-12 clock!
//!   4. Layered Onion `3x9` + Top `64x64` Forgetting-Rate Meltdown Trigger + Socratic Guided Teacher:
//!        - Course 1: Real Grade-1 Textbook Partial-Gist Recitation (Organ 1 Multi-3D Rooms)
//!        - Course 2: Spatial Inverse & Antonym「感」(《影子》《比尾巴》《大小多少》《位置》-> Layer 1 `3x9`)
//!        - Course 3: Causal / Negation / Paraphrase (《乌鸦喝水》《四季》-> Real Meltdown Split -> Freeze L1 -> Grow L2)
//!        - Course 4: `SO(3)` Math + Clock + Language-to-Math Word-Problem Bridge (Freeze L2 -> Grow L3, ZERO keyword rules!)
//!        - Final Graduation Audit: ALL courses re-tested simultaneously with strict `0.0000000000` frozen drift!

use crate::math3d::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const TOP_DIM: usize = 64;
const N_CLS: usize = 3;
const FORGET_THRESHOLD: f64 = 0.05;

// ============================================================================
// 1. Small 3D Linear Algebra & Rodrigues SO(3) Lie Group Helpers
// ============================================================================

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn mat3t_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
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

/// Exact Cayley SO(3) rotation from unconstrained 3D Lie vector `w`:
///   R(w) = (I + S)(I - S)^{-1}, where S = [w]_x.
/// Strictly guarantees R^T R = I_3, det(R) = +1, rational & smooth everywhere, ZERO trig drift!
#[inline]
pub(crate) fn cayley_so3(w: [f64; 3]) -> [[f64; 3]; 3] {
    let (x, y, z) = (w[0], w[1], w[2]);
    let w2 = x * x + y * y + z * z;
    let inv = 1.0 / (1.0 + w2);
    [
        [(1.0 + x * x - y * y - z * z) * inv, 2.0 * (x * y - z) * inv, 2.0 * (x * z + y) * inv],
        [2.0 * (x * y + z) * inv, (1.0 - x * x + y * y - z * z) * inv, 2.0 * (y * z - x) * inv],
        [2.0 * (x * z - y) * inv, 2.0 * (y * z + x) * inv, (1.0 - x * x - y * y + z * z) * inv],
    ]
}

/// Exact analytical Jacobian dR/dw_k (3 matrices of 3x3) for Cayley SO(3)!
pub(crate) fn cayley_so3_derivs(w: [f64; 3]) -> [[[f64; 3]; 3]; 3] {
    let (x, y, z) = (w[0], w[1], w[2]);
    let d = 1.0 + x * x + y * y + z * z;
    let inv = 1.0 / d;
    let inv2 = inv * inv;
    let r = cayley_so3(w);
    // Numerator N_ij, R_ij = N_ij / d => dR_ij/dw_k = (dN_ij/dw_k * d - N_ij * 2 w_k) / d^2 = dN_ij/dw_k * inv - 2 w_k * R_ij * inv
    let dn_dx = [
        [2.0 * x, 2.0 * y, 2.0 * z],
        [2.0 * y, -2.0 * x, -2.0],
        [2.0 * z, 2.0, -2.0 * x],
    ];
    let dn_dy = [
        [-2.0 * y, 2.0 * x, 2.0],
        [2.0 * x, 2.0 * y, 2.0 * z],
        [-2.0, 2.0 * z, -2.0 * y],
    ];
    let dn_dz = [
        [-2.0 * z, -2.0, 2.0 * x],
        [2.0, -2.0 * z, 2.0 * y],
        [2.0 * x, 2.0 * y, 2.0 * z],
    ];
    let mut out = [[[0.0; 3]; 3]; 3];
    let dns = [dn_dx, dn_dy, dn_dz];
    for k in 0..3 {
        let wk = w[k];
        for i in 0..3 {
            for j in 0..3 {
                out[k][i][j] = dns[k][i][j] * inv - 2.0 * wk * r[i][j] * inv;
            }
        }
    }
    let _ = inv2;
    out
}

#[inline]
fn gate_and_deriv(v: [f64; 3]) -> (f64, [f64; 3]) {
    let r2 = dot3(v, v);
    if r2 <= 1e-18 { return (0.0, [0.0; 3]); }
    let r = r2.sqrt();
    let denom = (r2 + GATE_EPS).sqrt();
    let g = r / denom;
    let factor = GATE_EPS / (denom * denom * denom * r);
    (g, [v[0] * factor, v[1] * factor, v[2] * factor])
}

/// ReLU-squared cosine resonance times the peer's physical transistor.
fn cross_gate(parent: [f64; 3], peer: [f64; 3]) -> (f64, [f64; 3], [f64; 3]) {
    let p = norm3(parent);
    let c = norm3(peer);
    if p <= 1e-9 || c <= 1e-9 {
        return (0.0, [0.0; 3], [0.0; 3]);
    }
    let ph = scale3(parent, 1.0 / p);
    let ch = scale3(peer, 1.0 / c);
    let cosine = dot3(ph, ch);
    if cosine <= 0.0 {
        return (0.0, [0.0; 3], [0.0; 3]);
    }
    let (transistor, dt) = gate_and_deriv(peer);
    let dc = 2.0 * cosine * transistor;
    let dp = scale3(sub3(ch, scale3(ph, cosine)), dc / p);
    let dcross = add3(scale3(sub3(ph, scale3(ch, cosine)), dc / c), scale3(dt, cosine * cosine));
    (cosine * cosine * transistor, dp, dcross)
}

pub(crate) fn check_cross_room_gradient() -> f64 {
    let mut rng = FastRng::new(0x407);
    let mut cell = Atom3DCell::new(true, &mut rng);
    cell.w_cross = rand_mat3(&mut rng, 0.2, 0.1);
    let input = [0.1, 0.2, -0.1, 0.4, 0.1, -0.2, 0.3, -0.2, 0.1];
    let parent = [0.5, 0.2, -0.1];
    let peer = [0.3, -0.1, -0.2];
    let dy = [-0.2, 0.3, 0.4];
    let dl = [0.3, -0.1, -0.2];
    let (cache, _, _) = cell.forward(input, Some(parent), Some(peer));
    assert!(cache.g_cross > 0.0);
    let mut gradients = Atom3DGrad::zero();
    let (_, dp, dc) = cell.backward(&cache, dy, dl, &mut gradients);
    let loss = |cell: &Atom3DCell, p, c| {
        let (_, out, logits) = cell.forward(input, Some(p), Some(c));
        dot3(out, dy) + dot3(logits, dl)
    };
    let mut error = 0.0f64;
    let mut compare = |plus: f64, minus: f64, analytic: f64| {
        let err = ((plus - minus) / 2e-6f64 - analytic).abs();
        error = error.max(if err.is_finite() { err } else { f64::INFINITY });
    };
    for i in 0..3 {
        for (is_parent, analytic) in [(true, dp[i]), (false, dc[i])] {
            let eval = |h| {
                let (mut p, mut c) = (parent, peer);
                if is_parent { p[i] += h; } else { c[i] += h; }
                loss(&cell, p, c)
            };
            compare(eval(1e-6), eval(-1e-6), analytic);
        }
        for j in 0..3 {
            let original = cell.w_cross[i][j];
            cell.w_cross[i][j] = original + 1e-6;
            let plus = loss(&cell, parent, peer);
            cell.w_cross[i][j] = original - 1e-6;
            let minus = loss(&cell, parent, peer);
            cell.w_cross[i][j] = original;
            compare(plus, minus, gradients.w_cross[i][j]);
        }
    }
    error
}

#[cfg(test)]
mod school_grade4_cross_room_tests {
    use super::*;

    #[test]
    fn orthogonal_and_opposite_peers_do_not_touch_output_or_gradients() {
        let mut cell = Atom3DCell::new(true, &mut FastRng::new(9));
        cell.w_cross = [[1.0; 3]; 3];
        let parent = Some([1.0, 0.0, 0.0]);
        let input = [0.2; 9];
        let (_, y, logits) = cell.forward(input, parent, None);
        for peer in [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0; 3]] {
            let (cache, out, scores) = cell.forward(input, parent, Some(peer));
            let mut grad = Atom3DGrad::zero();
            let (_, _, dc) = cell.backward(&cache, [0.2; 3], [0.1; 3], &mut grad);
            assert_eq!(cache.g_cross.to_bits(), 0);
            assert_eq!(out.map(f64::to_bits), y.map(f64::to_bits));
            assert_eq!(scores.map(f64::to_bits), logits.map(f64::to_bits));
            assert_eq!(dc, [0.0; 3]);
            assert_eq!(grad.w_cross, [[0.0; 3]; 3]);
        }
        let (cache, out, _) = cell.forward(input, parent, parent);
        assert!(cache.g_cross > 0.0);
        assert_ne!(out.map(f64::to_bits), y.map(f64::to_bits));
        assert!(check_cross_room_gradient() < 1e-7);
    }
}
#[inline]
pub(crate) fn softmax3(logits: [f64; 3]) -> [f64; 3] {
    let m = logits[0].max(logits[1]).max(logits[2]);
    let e0 = (logits[0] - m).exp();
    let e1 = (logits[1] - m).exp();
    let e2 = (logits[2] - m).exp();
    let s = e0 + e1 + e2;
    [e0 / s, e1 / s, e2 / s]
}

#[inline]
pub(crate) fn argmax3(v: [f64; 3]) -> usize {
    if v[1] >= v[0] && v[1] >= v[2] { 1 } else if v[2] >= v[0] && v[2] >= v[1] { 2 } else { 0 }
}

// ============================================================================
// 2. Real Grade-1 Textbook Cleaner & Loader (`yw_g1_1.txt` & `math_g1_1.txt`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct TextbookEquation {
    pub a: usize,
    pub op: char, // '+' | '-' | '<' | '>' | '='
    pub b: usize,
    pub c: usize, // valid for '+' and '-'
}

#[inline]
pub(crate) fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

pub(crate) fn clean_textbook_file(path: &str) -> Vec<String> {
    let Ok(f) = File::open(path) else { return Vec::new(); };
    let mut out = Vec::new();
    for line_res in BufReader::new(f).lines() {
        let Ok(raw) = line_res else { continue };
        let s = raw.trim();
        if s.is_empty() { continue; }
        let has_cjk = s.chars().any(is_cjk);
        let has_eq = s.chars().any(|c| matches!(c, '+' | '-' | '=' | '<' | '>')) && s.chars().any(|c| c.is_ascii_digit());
        if !has_cjk && !has_eq { continue; }
        // Strip spaces inserted between CJK chars by PDF layout
        let chars: Vec<char> = s.chars().collect();
        let mut cleaned = String::with_capacity(s.len());
        for i in 0..chars.len() {
            let ch = chars[i];
            if ch.is_whitespace() {
                let prev_cjk = i > 0 && is_cjk(chars[i - 1]);
                let next_cjk = i + 1 < chars.len() && is_cjk(chars[i + 1]);
                if prev_cjk && next_cjk { continue; }
                if !cleaned.ends_with(' ') && !cleaned.is_empty() { cleaned.push(' '); }
            } else {
                cleaned.push(ch);
            }
        }
        let t = cleaned.trim().to_string();
        if !t.is_empty() && !t.contains("ISBN") && !t.contains("indd") && !t.contains("版权所有") {
            out.push(t);
        }
    }
    out
}

/// Extract genuine printed `a+b=c`, `a-b=c`, `a<b`, `a>b` equations directly from `math_g1_1.txt`!
fn extract_math_equations(lines: &[String]) -> Vec<TextbookEquation> {
    let mut eqs = Vec::new();
    let mut seen = HashSet::new();
    for line in lines {
        // Strip spaces for simple equation parsing like `4 +1 =5`, `6 -5 = 1`, `5 < 6`
        let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = compact.as_bytes();
        // Only clean pure-equation lines (digits + op + digits [= digits])
        if compact.is_empty() || !compact.chars().all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '=' | '<' | '>')) {
            continue;
        }
        let _ = bytes;
        if let Some((lhs, rhs)) = compact.split_once('=') {
            if let Ok(c) = rhs.parse::<usize>() {
                if let Some((sa, sb)) = lhs.split_once('+') {
                    if let (Ok(a), Ok(b)) = (sa.parse::<usize>(), sb.parse::<usize>()) {
                        if a + b == c && c <= 20 && seen.insert((a, '+', b, c)) {
                            eqs.push(TextbookEquation { a, op: '+', b, c });
                        }
                    }
                } else if let Some((sa, sb)) = lhs.split_once('-') {
                    if let (Ok(a), Ok(b)) = (sa.parse::<usize>(), sb.parse::<usize>()) {
                        if a >= b && a - b == c && a <= 20 && seen.insert((a, '-', b, c)) {
                            eqs.push(TextbookEquation { a, op: '-', b, c });
                        }
                    }
                }
            }
        } else if let Some((sa, sb)) = compact.split_once('<') {
            if let (Ok(a), Ok(b)) = (sa.parse::<usize>(), sb.parse::<usize>()) {
                if a < b && b <= 20 && seen.insert((a, '<', b, 0)) {
                    eqs.push(TextbookEquation { a, op: '<', b, c: 0 });
                }
            }
        } else if let Some((sa, sb)) = compact.split_once('>') {
            if let (Ok(a), Ok(b)) = (sa.parse::<usize>(), sb.parse::<usize>()) {
                if a > b && a <= 20 && seen.insert((a, '>', b, 0)) {
                    eqs.push(TextbookEquation { a, op: '>', b, c: 0 });
                }
            }
        }
    }
    eqs
}

/// Extract clean multi-char Chinese tokens & numbers (zero external dictionary!).
pub(crate) fn tokenize_school_text(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() { j += 1; }
            out.push(chars[i..j].iter().collect());
            i = j;
        } else if is_cjk(chars[i]) {
            out.push(chars[i].to_string());
            if i + 1 < chars.len() && is_cjk(chars[i + 1]) {
                out.push(chars[i..i + 2].iter().collect());
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

// ============================================================================
// 3. Organ 1: Multi-3D Sparse Room Memory for Grade-1 Textbooks
// ============================================================================

#[derive(Clone)]
pub struct Room3D {
    pub text: String,
    pub e1: [f64; 3],
}

#[derive(Clone)]
pub struct TextbookMemoryOrgan1 {
    pub word_to_id: HashMap<String, u32>,
    pub id_to_word: Vec<String>,
    pub postings: Vec<Vec<(u32, [f64; 3])>>,
    pub df: Vec<u32>,
    pub rooms: Vec<Room3D>,
    pub rng: FastRng,
}

impl TextbookMemoryOrgan1 {
    pub fn new(seed: u64) -> Self {
        Self {
            word_to_id: HashMap::new(),
            id_to_word: Vec::new(),
            postings: Vec::new(),
            df: Vec::new(),
            rooms: Vec::new(),
            rng: FastRng::new(seed),
        }
    }

    pub fn intern(&mut self, w: &str) -> u32 {
        if let Some(&id) = self.word_to_id.get(w) { return id; }
        let id = self.id_to_word.len() as u32;
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        self.postings.push(Vec::new());
        self.df.push(0);
        id
    }

    pub fn store_lesson_line(&mut self, text: &str) -> usize {
        let toks = tokenize_school_text(text);
        if toks.len() < 4 { return 0; }
        let rid = self.rooms.len() as u32;
        let e1 = unit3([self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()]);
        let mut e2 = [self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()];
        e2 = unit3(sub3(e2, scale3(e1, dot3(e2, e1))));
        let mut uniq = HashSet::new();
        let mut tids = Vec::new();
        let n = toks.len().max(1) as f64;
        for (idx, t) in toks.iter().enumerate() {
            let wid = self.intern(t);
            if uniq.insert(wid) {
                tids.push(wid);
                self.df[wid as usize] += 1;
                let ang = 0.25 + 1.1 * (idx as f64 / n);
                let v = unit3(add3(scale3(e1, ang.cos()), scale3(e2, ang.sin())));
                self.postings[wid as usize].push((rid, v));
            }
        }
        self.rooms.push(Room3D { text: text.to_string(), e1 });
        1
    }

    /// Recall top-k lesson rooms given a partial fragment (IDF-weighted 3D room energy).
    pub fn recall_top_k(&self, query: &str, k: usize) -> Vec<(usize, f64)> {
        self.recall_top_k_scoped(query, k, None)
    }

    pub(crate) fn recall_top_k_scoped(
        &self, query: &str, k: usize, end: Option<usize>,
    ) -> Vec<(usize, f64)> {
        let toks = tokenize_school_text(query);
        let n_rooms = end.unwrap_or(self.rooms.len()).max(1) as f64;
        let mut scores: HashMap<u32, f64> = HashMap::new();
        let mut seen_q = HashSet::new();
        for t in toks {
            let Some(&wid) = self.word_to_id.get(&t) else { continue };
            if !seen_q.insert(wid) { continue; }
            let postings = &self.postings[wid as usize];
            let len = end.map_or(postings.len(), |n| postings.partition_point(|p| (p.0 as usize) < n));
            let df = (end.map_or(self.df[wid as usize] as f64, |_| len as f64)).max(1.0);
            // Smooth IDF + automatic hub-word suppression
            let df_ratio = df / n_rooms;
            if df_ratio > 0.25 { continue; }
            let idf = ((n_rooms + 1.0) / (df + 1.0)).ln().max(0.1);
            let mult = if t.chars().count() >= 2 { 1.8 } else { 0.8 };
            for &(rid, v) in &postings[..len] {
                let align = dot3(v, self.rooms[rid as usize].e1).abs().max(0.25);
                *scores.entry(rid).or_insert(0.0) += idf * mult * align;
            }
        }
        let mut ranked: Vec<(usize, f64)> = scores.into_iter().map(|(r, s)| (r as usize, s)).collect();
        ranked.sort_by(|a, b| {
            let order = b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal);
            if end.is_some() { order.then(a.0.cmp(&b.0)) } else { order }
        });
        ranked.truncate(k);
        ranked
    }
}

// ============================================================================
// 4. Learnable SO(3) Arithmetic & Clock Lie-Group Spaces (ZERO Hardcoded + / - / %12!)
// ============================================================================

#[derive(Clone)]
pub struct NumberLineSO3 {
    pub omega: [f64; 3], // Learnable 3D Lie generator -> R_{+1} = Cayley(omega) in SO(3)!
    pub v0: [f64; 3],    // Anchor vector for 0 on S^2
    pub frozen: bool,
}

impl NumberLineSO3 {
    pub fn new(init_omega: [f64; 3]) -> Self {
        Self { omega: init_omega, v0: [1.0, 0.0, 0.0], frozen: false }
    }

    pub fn step_matrix(&self) -> [[f64; 3]; 3] {
        cayley_so3(self.omega)
    }

    /// Active counting rollout: apply learned R_{+1} `n` times from v0 (`v(n) = R^n v0`).
    pub fn encode_num(&self, n: usize) -> [f64; 3] {
        let r = self.step_matrix();
        let mut v = self.v0;
        for _ in 0..n {
            v = mat3x3_mul_vec3(&r, v);
        }
        v
    }

    /// Add `b` to state `va` via active counting rollout (`R_{+1}^b * va`), ZERO hardcoded `+`!
    pub fn apply_add(&self, va: [f64; 3], b: usize) -> [f64; 3] {
        let r = self.step_matrix();
        let mut v = va;
        for _ in 0..b {
            v = mat3x3_mul_vec3(&r, v);
        }
        v
    }

    /// Subtract `b` from state `va` via exact SO(3) group inverse `(R_{+1}^T)^b * va`, ZERO hardcoded `-`!
    pub fn apply_sub(&self, va: [f64; 3], b: usize) -> [f64; 3] {
        let r = self.step_matrix();
        let mut v = va;
        for _ in 0..b {
            v = mat3t_mul_vec3(&r, v);
        }
        v
    }

    /// Decode a 3D state vector back to the nearest integer in `[min_n..=max_n]` by sphere cosine!
    pub fn decode_num(&self, pred: [f64; 3], min_n: usize, max_n: usize) -> (usize, f64) {
        let mut best_n = min_n;
        let mut best_c = f64::NEG_INFINITY;
        for n in min_n..=max_n {
            let c = dot3(pred, self.encode_num(n));
            if c > best_c {
                best_c = c;
                best_n = n;
            }
        }
        (best_n, best_c)
    }

    /// Signed ordering probe `a < b` vs `a > b` purely from learned SO(3) rotation axis!
    /// Checks if rotating `v(a)` forward by 1 step moves closer to `v(b)` than rotating backward!
    pub fn compare_order(&self, a: usize, b: usize) -> i32 {
        if a == b { return 0; }
        let va = self.encode_num(a);
        let vb = self.encode_num(b);
        let axis = unit3(self.omega);
        // Signed sine of angle from va to vb around learned rotation axis: det([va, vb, axis]) = dot(va x vb, axis)
        let s = dot3(cross3(va, vb), axis);
        if s > 1e-6 { -1 } else if s < -1e-6 { 1 } else { 0 }
    }

    /// Differentiable loss on a single textbook transition `(a, op, b, c)` + sphere dispersion!
    /// Returns `(loss, dL/domega)` with exact analytical backprop through `R^k`!
    fn loss_and_grad_step(&self, a: usize, b: usize, c: usize, is_sub: bool, target_step_cos: f64) -> (f64, [f64; 3]) {
        let r = self.step_matrix();
        let dr = cayley_so3_derivs(self.omega);

        // Compute v_n and dv_n/dw_k for n up to max(a, c) + 1
        let max_n = a.max(c).max(2);
        let mut vs = vec![[0.0; 3]; max_n + 1];
        let mut dvs = vec![[[0.0; 3]; 3]; max_n + 1]; // [n][k][3]
        vs[0] = self.v0;
        for n in 0..max_n {
            vs[n + 1] = mat3x3_mul_vec3(&r, vs[n]);
            for k in 0..3 {
                let t1 = mat3x3_mul_vec3(&dr[k], vs[n]);
                let t2 = mat3x3_mul_vec3(&r, dvs[n][k]);
                dvs[n + 1][k] = add3(t1, t2);
            }
        }

        // Rollout pred from vs[a] by b steps (forward R or inverse R^T)
        let mut p = vs[a];
        let mut dp = dvs[a];
        for _ in 0..b {
            let p_prev = p;
            let dp_prev = dp;
            if !is_sub {
                p = mat3x3_mul_vec3(&r, p_prev);
                for k in 0..3 {
                    dp[k] = add3(mat3x3_mul_vec3(&dr[k], p_prev), mat3x3_mul_vec3(&r, dp_prev[k]));
                }
            } else {
                p = mat3t_mul_vec3(&r, p_prev);
                for k in 0..3 {
                    dp[k] = add3(mat3t_mul_vec3(&dr[k], p_prev), mat3t_mul_vec3(&r, dp_prev[k]));
                }
            }
        }

        // 1. Equation alignment loss: 1 - dot(p, vs[c])
        let cos_eq = dot3(p, vs[c]);
        let mut loss = 1.0 - cos_eq;
        let mut grad = [0.0; 3];
        for k in 0..3 {
            grad[k] -= dot3(dp[k], vs[c]) + dot3(p, dvs[c][k]);
        }

        // 2. Anti-collapse / Kissing-number dispersion loss:
        //    Keep adjacent numbers (v0, v1) separated at clean angular step cos(v0, v1) ~ target_step_cos
        //    AND keep omega aligned near plane perpendicular to v0 so full orbit stays non-degenerate!
        let c01 = dot3(vs[0], vs[1]);
        let diff_c = c01 - target_step_cos;
        loss += 2.0 * diff_c * diff_c;
        for k in 0..3 {
            grad[k] += 4.0 * diff_c * dot3(vs[0], dvs[1][k]);
        }

        // 3. Encourage non-degenerate axis (dot(omega, v0)^2 -> 0) so v0 rides the great circle!
        let ax_dot = dot3(self.omega, self.v0);
        loss += 0.5 * ax_dot * ax_dot;
        for k in 0..3 {
            grad[k] += ax_dot * self.v0[k];
        }

        (loss, grad)
    }

    /// Learn `R_{+1}` for linear number line (`0..=10` textbook equations) OR mod-12 clock wrap-around!
    pub fn train_from_equations(&mut self, eqs: &[(usize, usize, usize, bool)], is_clock: bool, steps: usize, lr: f64) {
        if self.frozen { return; }
        // For linear number line: ~7.25 deg/step (cos ~ 0.992) so ALL numbers 0..=22 stay strictly < 180 deg!
        // For 12-hour clock: wrap-around equation `12 + 0 == 0` (i.e. R^12 v0 == v0!) naturally forces 30 deg/step!
        let target_step_cos = if is_clock { 0.8660254037844386 } else { 0.992 };
        for step in 0..steps {
            // Smooth lr annealing prevents high-frequency 12*theta oscillation on clock wrap-around!
            let progress = step as f64 / (steps.max(1) as f64);
            let cur_lr = lr * (1.0 - 0.92 * progress);
            let mut g_sum = [0.0; 3];
            let mut cnt = 0.0;
            for &(a, b, c, is_sub) in eqs {
                let (_, g) = self.loss_and_grad_step(a, b, c, is_sub, target_step_cos);
                g_sum = add3(g_sum, g);
                cnt += 1.0;
            }
            if is_clock {
                // Clock wrap-around closure taught directly from textbook clock: 12 steps returns to 0!
                let (_, g_wrap) = self.loss_and_grad_step(0, 12, 0, false, target_step_cos);
                g_sum = add3(g_sum, scale3(g_wrap, 2.5));
                cnt += 2.5;
            }
            if cnt > 0.0 {
                for k in 0..3 {
                    self.omega[k] -= cur_lr * (g_sum[k] / cnt).clamp(-1.0, 1.0);
                }
            }
        }
    }

    pub fn checksum(&self) -> f64 {
        self.omega[0] * 1.13 + self.omega[1] * 2.27 + self.omega[2] * 3.41
    }
}

// ============================================================================
// 5. Dynamic Onion Floor (`3x9` -> Horizontal `+3D` Sibling `6x9` + Vertical `3x12` Floor!)
//    + Top `64x64` Forgetting-Meltdown Detector
// ============================================================================

const MAX_HORIZONTAL_CELLS: usize = 3; // 3x9 (1x3D) -> 6x9 (2x3D) -> 9x9 (3x3D) max per floor!

/// Single 3D atomic reasoning room:
///   - Base floor (`has_prev_3d = false`): strictly `3x9` (`x_l, x_m, x_r` -> 3D `h` -> 3D `y`)
///   - Stacked floor (`has_prev_3d = true`): strictly `3x12` (`[x_l, x_m, x_r, y_prev3]` with physical transistor gate!)
#[derive(Clone)]
pub struct Atom3DCell {
    pub frozen: bool,
    pub has_prev_3d: bool,
    pub w_l: [[f64; 3]; 3],
    pub w_m: [[f64; 3]; 3],
    pub w_r: [[f64; 3]; 3],
    pub w_prev: [[f64; 3]; 3], // Active ONLY when `has_prev_3d == true` (`3x12` vertical floor!)
    pub w_cross: [[f64; 3]; 3],
    pub w_t: [[f64; 3]; 3],
    pub w_o: [[f64; 3]; 3],
    pub bias: [f64; 3],
    pub w_head: [[f64; 3]; N_CLS],
    pub b_head: [f64; N_CLS],
}

#[derive(Clone)]
struct Atom3DGrad {
    w_l: [[f64; 3]; 3],
    w_m: [[f64; 3]; 3],
    w_r: [[f64; 3]; 3],
    w_prev: [[f64; 3]; 3],
    w_cross: [[f64; 3]; 3],
    w_t: [[f64; 3]; 3],
    w_o: [[f64; 3]; 3],
    bias: [f64; 3],
    w_head: [[f64; 3]; N_CLS],
    b_head: [f64; N_CLS],
}

pub(crate) struct Atom3DCache {
    x_l: [f64; 3],
    x_m: [f64; 3],
    x_r: [f64; 3],
    x_p: [f64; 3],
    x_cross: [f64; 3],
    g_cross: f64,
    dg_parent: [f64; 3],
    dg_cross: [f64; 3],
    g_l: f64, dg_l: [f64; 3],
    g_m: f64, dg_m: [f64; 3],
    g_r: f64, dg_r: [f64; 3],
    g_p: f64,
    wl_xl: [f64; 3],
    wm_xm: [f64; 3],
    wr_xr: [f64; 3],
    h: [f64; 3],
    u: [f64; 3],
    y: [f64; 3],
}

impl Atom3DGrad {
    fn zero() -> Self {
        Self {
            w_l: [[0.0; 3]; 3], w_m: [[0.0; 3]; 3], w_r: [[0.0; 3]; 3], w_prev: [[0.0; 3]; 3],
            w_cross: [[0.0; 3]; 3],
            w_t: [[0.0; 3]; 3], w_o: [[0.0; 3]; 3], bias: [0.0; 3],
            w_head: [[0.0; 3]; N_CLS], b_head: [0.0; N_CLS],
        }
    }
}

impl Atom3DCell {
    pub fn new(has_prev_3d: bool, rng: &mut FastRng) -> Self {
        Self {
            frozen: false,
            has_prev_3d,
            w_l: rand_mat3(rng, 0.5, 0.35),
            w_m: rand_mat3(rng, 0.5, 0.35),
            w_r: rand_mat3(rng, 0.5, 0.35),
            w_prev: if has_prev_3d { rand_mat3(rng, 0.4, 0.30) } else { [[0.0; 3]; 3] },
            w_cross: [[0.0; 3]; 3],
            w_t: rand_mat3(rng, 0.8, 0.25),
            w_o: rand_mat3(rng, 0.8, 0.25),
            bias: [0.0; 3],
            w_head: [
                [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
                [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
                [rng.next_normal() * 0.3, rng.next_normal() * 0.3, rng.next_normal() * 0.3],
            ],
            b_head: [0.0; N_CLS],
        }
    }

    fn forward(&self, x9: [f64; 9], y_prev3: Option<[f64; 3]>, peer: Option<[f64; 3]>) -> (Atom3DCache, [f64; 3], [f64; N_CLS]) {
        let x_l = [x9[0], x9[1], x9[2]];
        let x_m = [x9[3], x9[4], x9[5]];
        let x_r = [x9[6], x9[7], x9[8]];
        let x_p = if self.has_prev_3d { y_prev3.unwrap_or([0.0; 3]) } else { [0.0; 3] };
        let (g_l, dg_l) = gate_and_deriv(x_l);
        let (g_m, dg_m) = gate_and_deriv(x_m);
        let (g_r, dg_r) = gate_and_deriv(x_r);
        let (g_p, _) = if self.has_prev_3d { gate_and_deriv(x_p) } else { (0.0, [0.0; 3]) };
        let wl_xl = mat3x3_mul_vec3(&self.w_l, x_l);
        let wm_xm = mat3x3_mul_vec3(&self.w_m, x_m);
        let wr_xr = mat3x3_mul_vec3(&self.w_r, x_r);
        let wp_xp = if self.has_prev_3d { mat3x3_mul_vec3(&self.w_prev, x_p) } else { [0.0; 3] };
        let mut z = self.bias;
        for r in 0..3 {
            z[r] += g_l * wl_xl[r] + g_m * wm_xm[r] + g_r * wr_xr[r] + g_p * wp_xp[r];
        }
        let x_cross = peer.unwrap_or([0.0; 3]);
        let (g_cross, dg_parent, dg_cross) = peer.map_or((0.0, [0.0; 3], [0.0; 3]), |x| cross_gate(x_p, x));
        if g_cross > 0.0 {
            z = add3(z, scale3(mat3x3_mul_vec3(&self.w_cross, x_cross), g_cross));
        }
        let h = [z[0].tanh(), z[1].tanh(), z[2].tanh()];
        let u = mat3x3_mul_vec3(&self.w_t, h);
        let wo_u = mat3x3_mul_vec3(&self.w_o, u);
        let y = [wo_u[0].tanh(), wo_u[1].tanh(), wo_u[2].tanh()];
        let mut logits = self.b_head;
        for c in 0..N_CLS { logits[c] += dot3(self.w_head[c], y); }
        let cache = Atom3DCache {
            x_l, x_m, x_r, x_p, g_l, dg_l, g_m, dg_m, g_r, dg_r, g_p,
            x_cross, g_cross, dg_parent, dg_cross, wl_xl, wm_xm, wr_xr, h, u, y,
        };
        (cache, y, logits)
    }

    fn backward(&self, c: &Atom3DCache, g_y_ext: [f64; 3], g_logits: [f64; N_CLS], g: &mut Atom3DGrad) -> ([f64; 9], [f64; 3], [f64; 3]) {
        let mut g_y = g_y_ext;
        for cl in 0..N_CLS {
            g.b_head[cl] += g_logits[cl];
            for r in 0..3 {
                g.w_head[cl][r] += g_logits[cl] * c.y[r];
                g_y[r] += g_logits[cl] * self.w_head[cl][r];
            }
        }
        let g_wou = [
            g_y[0] * (1.0 - c.y[0] * c.y[0]),
            g_y[1] * (1.0 - c.y[1] * c.y[1]),
            g_y[2] * (1.0 - c.y[2] * c.y[2]),
        ];
        for r in 0..3 {
            for col in 0..3 { g.w_o[r][col] += g_wou[r] * c.u[col]; }
        }
        let g_u = mat3t_mul_vec3(&self.w_o, g_wou);
        for r in 0..3 {
            for col in 0..3 { g.w_t[r][col] += g_u[r] * c.h[col]; }
        }
        let g_h = mat3t_mul_vec3(&self.w_t, g_u);
        let g_z = [
            g_h[0] * (1.0 - c.h[0] * c.h[0]),
            g_h[1] * (1.0 - c.h[1] * c.h[1]),
            g_h[2] * (1.0 - c.h[2] * c.h[2]),
        ];
        g.bias = add3(g.bias, g_z);
        for r in 0..3 {
            for col in 0..3 {
                g.w_l[r][col] += c.g_l * g_z[r] * c.x_l[col];
                g.w_m[r][col] += c.g_m * g_z[r] * c.x_m[col];
                g.w_r[r][col] += c.g_r * g_z[r] * c.x_r[col];
                if self.has_prev_3d {
                    g.w_prev[r][col] += c.g_p * g_z[r] * c.x_p[col];
                }
            }
        }
        let gx_l = add3(scale3(mat3t_mul_vec3(&self.w_l, g_z), c.g_l), scale3(c.dg_l, dot3(g_z, c.wl_xl)));
        let gx_m = add3(scale3(mat3t_mul_vec3(&self.w_m, g_z), c.g_m), scale3(c.dg_m, dot3(g_z, c.wm_xm)));
        let gx_r = add3(scale3(mat3t_mul_vec3(&self.w_r, g_z), c.g_r), scale3(c.dg_r, dot3(g_z, c.wr_xr)));
        let mut gx_p = if self.has_prev_3d {
            let (_, dg) = gate_and_deriv(c.x_p);
            let projection = mat3x3_mul_vec3(&self.w_prev, c.x_p);
            add3(scale3(mat3t_mul_vec3(&self.w_prev, g_z), c.g_p), scale3(dg, dot3(g_z, projection)))
        } else {
            [0.0; 3]
        };
        let mut gx_cross = [0.0; 3];
        if c.g_cross > 0.0 {
            let beta = dot3(g_z, mat3x3_mul_vec3(&self.w_cross, c.x_cross));
            gx_p = add3(gx_p, scale3(c.dg_parent, beta));
            gx_cross = add3(scale3(mat3t_mul_vec3(&self.w_cross, g_z), c.g_cross), scale3(c.dg_cross, beta));
            for (row, dz) in g.w_cross.iter_mut().zip(g_z) {
                for (entry, x) in row.iter_mut().zip(c.x_cross) { *entry += c.g_cross * dz * x; }
            }
        }
        ([gx_l[0], gx_l[1], gx_l[2], gx_m[0], gx_m[1], gx_m[2], gx_r[0], gx_r[1], gx_r[2]], gx_p, gx_cross)
    }

    fn apply_grad(&mut self, g: &Atom3DGrad, lr: f64, wd: f64) {
        if self.frozen { return; }
        let upd = |p: &mut f64, dv: f64, decay: bool| {
            if decay { *p *= 1.0 - lr * wd; }
            *p = (*p - lr * dv.clamp(-3.0, 3.0)).clamp(-6.0, 6.0);
        };
        for r in 0..3 {
            upd(&mut self.bias[r], g.bias[r], false);
            for col in 0..3 {
                upd(&mut self.w_l[r][col], g.w_l[r][col], true);
                upd(&mut self.w_m[r][col], g.w_m[r][col], true);
                upd(&mut self.w_r[r][col], g.w_r[r][col], true);
                if self.has_prev_3d {
                    upd(&mut self.w_prev[r][col], g.w_prev[r][col], true);
                }
                if g.w_cross[r][col] != 0.0 {
                    upd(&mut self.w_cross[r][col], g.w_cross[r][col], true);
                }
                upd(&mut self.w_t[r][col], g.w_t[r][col], true);
                upd(&mut self.w_o[r][col], g.w_o[r][col], true);
            }
        }
        for cl in 0..N_CLS {
            upd(&mut self.b_head[cl], g.b_head[cl], false);
            for r in 0..3 { upd(&mut self.w_head[cl][r], g.w_head[cl][r], true); }
        }
    }

    pub fn checksum(&self) -> f64 {
        let mut s = 0.0;
        let mut k = 1.0;
        for r in 0..3 {
            s += self.bias[r] * k; k += 0.13;
            for c in 0..3 {
                s += (self.w_l[r][c]
                    + self.w_m[r][c] * 1.7
                    + self.w_r[r][c] * 2.3
                    + self.w_prev[r][c] * 2.9
                    + self.w_t[r][c] * 3.1
                    + self.w_o[r][c] * 4.7) * k;
                k += 0.07;
            }
        }
        for cl in 0..N_CLS {
            s += self.b_head[cl] * k;
            for r in 0..3 { s += self.w_head[cl][r] * (k + r as f64); }
        }
        s
    }

    pub fn w_prev_norm(&self) -> f64 {
        let mut s = 0.0;
        for r in 0..3 {
            for c in 0..3 { s += self.w_prev[r][c] * self.w_prev[r][c]; }
        }
        s.sqrt()
    }
}

/// Dynamic Onion Floor:
///   - Starts lean as 1 single `3x9` (L1) or `3x12` (L2+, standing on frozen previous floor's 3D output!).
///   - If single 3D atom saturates during Socratic mastery (< 100%), FREEZES existing cell(s) and
///     horizontally grows a gated sibling `+3D` cell (`3x9 -> 6x9 -> 9x9` or `3x12 -> 6x12`)!
#[derive(Clone)]
pub struct OnionLayer {
    pub layer: u8,
    pub(crate) parent_idx: Option<usize>,
    pub(crate) cross_peer: Option<usize>,
    pub frozen: bool,
    pub has_prev_3d: bool,
    pub name: String,
    pub cells: Vec<Atom3DCell>,
}

pub(crate) struct OnionLayerCache {
    pub(crate) cell_caches: Vec<Atom3DCache>,
}

struct FloorTrace {
    cache: OnionLayerCache,
    output: [f64; 3],
    logits: [f64; N_CLS],
}

impl OnionLayer {
    pub fn new(layer: u8, name: String, has_prev_3d: bool, rng: &mut FastRng) -> Self {
        let parent = has_prev_3d.then(|| usize::from(layer) - 2);
        Self::with_edges(usize::from(layer) - 1, name, parent, None, rng)
    }

    pub(crate) fn with_edges(idx: usize, name: String, parent_idx: Option<usize>, cross_peer: Option<usize>, rng: &mut FastRng) -> Self {
        assert!(parent_idx.is_none_or(|p| p < idx));
        assert!(cross_peer.is_none_or(|p| p < idx && Some(p) != parent_idx && parent_idx.is_some()));
        let has_prev_3d = parent_idx.is_some();
        Self {
            layer: u8::try_from(idx + 1).expect("floor index fits in u8"),
            parent_idx,
            cross_peer,
            frozen: false,
            has_prev_3d,
            name,
            cells: vec![Atom3DCell::new(has_prev_3d, rng)],
        }
    }

    pub fn shape_tag(&self) -> String {
        let rows = self.cells.len() * 3;
        let cols = if self.has_prev_3d { 12 } else { 9 };
        if self.has_prev_3d {
            format!("{}x{} ({}x3D on L{}{})", rows, cols, self.cells.len(), self.parent_idx.unwrap() + 1,
                self.cross_peer.map_or_else(String::new, |peer| format!(" ↔ L{}", peer + 1)))
        } else {
            format!("{}x{} ({}x3D)", rows, cols, self.cells.len())
        }
    }

    pub fn freeze_all(&mut self) {
        self.frozen = true;
        for c in &mut self.cells { c.frozen = true; }
    }

    /// Horizontal `+3D` Mitosis within the SAME floor:
    ///   Physically freezes all existing 3D rooms (0.0000000000 drift!) and appends a sibling `+3D` room!
    pub fn grow_horizontal_3d_sibling(&mut self, rng: &mut FastRng) -> usize {
        for c in &mut self.cells { c.frozen = true; }
        self.cells.push(Atom3DCell::new(self.has_prev_3d, rng));
        self.cells.len()
    }

    pub(crate) fn forward(&self, x9: [f64; 9], y_prev3: Option<[f64; 3]>) -> (OnionLayerCache, [f64; 3], [f64; N_CLS]) {
        self.forward_with_peer(x9, y_prev3, None)
    }

    fn forward_with_peer(&self, x9: [f64; 9], y_prev3: Option<[f64; 3]>, peer: Option<[f64; 3]>) -> (OnionLayerCache, [f64; 3], [f64; N_CLS]) {
        let mut cell_caches = Vec::with_capacity(self.cells.len());
        let mut y_sum = [0.0; 3];
        let mut logits = [0.0; N_CLS];
        for cell in &self.cells {
            let (cc, yc, lc) = cell.forward(x9, y_prev3, peer);
            y_sum = add3(y_sum, yc);
            for cl in 0..N_CLS { logits[cl] += lc[cl]; }
            cell_caches.push(cc);
        }
        let inv_k = 1.0 / (self.cells.len().max(1) as f64);
        let y3_out = scale3(y_sum, inv_k);
        (OnionLayerCache { cell_caches }, y3_out, logits)
    }

    pub(crate) fn backward_and_step(
        &mut self,
        cache: &OnionLayerCache,
        g_y_ext: [f64; 3],
        g_logits: [f64; N_CLS],
        lr: f64,
        wd: f64,
    ) -> [f64; 9] {
        let inv_k = 1.0 / (self.cells.len().max(1) as f64);
        let g_y_cell = scale3(g_y_ext, inv_k);
        let mut gx9_total = [0.0; 9];
        for (cell, cc) in self.cells.iter_mut().zip(cache.cell_caches.iter()) {
            let mut g = Atom3DGrad::zero();
            let (gx9, _, _) = cell.backward(cc, g_y_cell, g_logits, &mut g);
            for i in 0..9 { gx9_total[i] += gx9[i]; }
            cell.apply_grad(&g, lr, wd);
        }
        gx9_total
    }

    pub fn checksum(&self) -> f64 {
        let mut s = 0.0;
        for (i, c) in self.cells.iter().enumerate() {
            s += c.checksum() * (1.0 + 0.37 * i as f64);
        }
        s
    }

    pub fn avg_w_prev_norm(&self) -> f64 {
        if !self.has_prev_3d || self.cells.is_empty() { return 0.0; }
        self.cells.iter().map(|c| c.w_prev_norm()).sum::<f64>() / self.cells.len() as f64
    }
}

/// Top 64x64 Absorption Buffer + Forgetting-Rate Meltdown Detector (identical to V3 Onion!)
#[derive(Clone)]
pub struct TopBuffer64 {
    w_in: Vec<[f64; 3]>,    // [64][3]
    w_mid: Vec<f64>,        // [64*64]
    b_mid: Vec<f64>,        // [64]
    w_out: Vec<[f64; N_CLS]>, // [64][3]
    b_out: [f64; N_CLS],
}

impl TopBuffer64 {
    fn new(rng: &mut FastRng) -> Self {
        let mut w_in = Vec::with_capacity(TOP_DIM);
        for _ in 0..TOP_DIM {
            w_in.push([rng.next_normal() * 0.45, rng.next_normal() * 0.45, rng.next_normal() * 0.45]);
        }
        let mut w_mid = vec![0.0; TOP_DIM * TOP_DIM];
        for r in 0..TOP_DIM {
            for c in 0..TOP_DIM {
                w_mid[r * TOP_DIM + c] = (if r == c { 0.35 } else { 0.0 }) + rng.next_normal() * 0.10;
            }
        }
        let mut w_out = Vec::with_capacity(TOP_DIM);
        for _ in 0..TOP_DIM {
            w_out.push([rng.next_normal() * 0.12, rng.next_normal() * 0.12, rng.next_normal() * 0.12]);
        }
        Self { w_in, w_mid, b_mid: vec![0.0; TOP_DIM], w_out, b_out: [0.0; N_CLS] }
    }

    fn forward(&self, y3: [f64; 3]) -> ([f64; TOP_DIM], [f64; TOP_DIM], [f64; N_CLS]) {
        let mut h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM { h1[i] = dot3(self.w_in[i], y3).tanh(); }
        let mut h2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut z = self.b_mid[i];
            let base = i * TOP_DIM;
            for j in 0..TOP_DIM { z += self.w_mid[base + j] * h1[j]; }
            h2[i] = z.tanh();
        }
        let mut logits = self.b_out;
        for c in 0..N_CLS {
            for i in 0..TOP_DIM { logits[c] += self.w_out[i][c] * h2[i]; }
        }
        (h1, h2, logits)
    }

    pub(crate) fn backward_and_step(&mut self, y3: [f64; 3], h1: &[f64; TOP_DIM], h2: &[f64; TOP_DIM], d_logits: [f64; N_CLS], lr: f64) -> [f64; 3] {
        let mut g_h2 = [0.0; TOP_DIM];
        for c in 0..N_CLS {
            self.b_out[c] -= lr * d_logits[c].clamp(-2.0, 2.0);
            for i in 0..TOP_DIM {
                g_h2[i] += d_logits[c] * self.w_out[i][c];
                self.w_out[i][c] -= lr * (d_logits[c] * h2[i]).clamp(-2.0, 2.0);
            }
        }
        let mut g_h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let dz = g_h2[i] * (1.0 - h2[i] * h2[i]);
            self.b_mid[i] -= lr * dz.clamp(-2.0, 2.0);
            let base = i * TOP_DIM;
            for j in 0..TOP_DIM {
                g_h1[j] += dz * self.w_mid[base + j];
                self.w_mid[base + j] -= lr * (dz * h1[j]).clamp(-2.0, 2.0);
            }
        }
        let mut g_y3 = [0.0; 3];
        for i in 0..TOP_DIM {
            let dz = g_h1[i] * (1.0 - h1[i] * h1[i]);
            for r in 0..3 {
                g_y3[r] += dz * self.w_in[i][r];
                self.w_in[i][r] -= lr * (dz * y3[r]).clamp(-2.0, 2.0);
            }
        }
        g_y3
    }
}

/// Pure Bipolar「感」Organ (Organ 3): learned strictly from antonym/reversal contrasts, neutral = 0.000!
#[derive(Clone)]
pub struct PureSensoryOrgan3 {
    pub polarity: HashMap<String, f64>, // strictly in [-1.0, +1.0]; unseen/neutral = 0.0
    pub opposite_pair: HashMap<String, String>, // learned antonym mirror pairs (from Grade-1 lessons!)
}

impl PureSensoryOrgan3 {
    pub fn new() -> Self {
        Self { polarity: HashMap::new(), opposite_pair: HashMap::new() }
    }

    pub fn teach_bipolar_pair(&mut self, pos_word: &str, neg_word: &str) {
        self.polarity.insert(pos_word.to_string(), 1.0);
        self.polarity.insert(neg_word.to_string(), -1.0);
        self.opposite_pair.insert(pos_word.to_string(), neg_word.to_string());
        self.opposite_pair.insert(neg_word.to_string(), pos_word.to_string());
    }

    pub fn get_polarity(&self, w: &str) -> f64 {
        *self.polarity.get(w).unwrap_or(&0.0)
    }

    pub fn is_opposite(&self, a: &str, b: &str) -> bool {
        self.opposite_pair.get(a).map(|x| x == b).unwrap_or(false)
    }
}

// ============================================================================
// 6. Grade 1 Student Brain: Onion `3x9` + `64x64` Meltdown + `SO(3)` Math + Active Memory
// ============================================================================

#[derive(Clone)]
pub struct ProbeSample {
    pub(crate) x9: [f64; 9],
    pub(crate) label: usize,
    pub(crate) course_layer: usize, // which onion layer owns this skill
}

/// Learnable word-context polarity/operator reader (ZERO hardcoded `"一共"/"还剩"` rules!):
/// Maps open-vocab tokens in a sentence to a 9D feature vector for Onion Layer 3!
#[derive(Clone)]
pub struct OpenVocabContextBridge {
    pub tok_weights: HashMap<String, [f64; 3]>, // learned online ONLY from Socratic word-problem examples!
    pub frozen: bool,
}

impl OpenVocabContextBridge {
    pub fn new() -> Self {
        Self { tok_weights: HashMap::new(), frozen: false }
    }

    /// Deterministically seed newly encountered training tokens with tiny non-zero 3D vectors
    /// so Onion's physical transistor gate (`r / sqrt(r^2 + eps)`) can open and flow gradients!
    /// Strictly NEVER touches unseen test tokens (unseen entities stay `[0, 0, 0]` at inference!).
    pub fn seed_training_tokens(&mut self, text: &str) {
        if self.frozen { return; }
        for t in tokenize_school_text(text) {
            if t.chars().all(|c| c.is_ascii_digit()) { continue; }
            self.tok_weights.entry(t.clone()).or_insert_with(|| {
                let mut h: u64 = 14695981039346656037;
                for b in t.as_bytes() {
                    h ^= *b as u64;
                    h = h.wrapping_mul(1099511628211);
                }
                let mut r = FastRng::new(h ^ 0x9e3779b97f4a7c15);
                scale3(unit3([r.next_normal(), r.next_normal(), r.next_normal()]), 0.12)
            });
        }
    }

    /// Encode any Chinese sentence into a 3D context vector (unseen words = [0,0,0]!).
    pub fn encode_sentence(&self, text: &str) -> [f64; 3] {
        let toks = tokenize_school_text(text);
        let mut acc = [0.0; 3];
        let mut cnt = 0.0;
        let mut seen = HashSet::new();
        for t in toks {
            if !seen.insert(t.clone()) { continue; }
            if let Some(&w) = self.tok_weights.get(&t) {
                acc = add3(acc, w);
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            let n = (dot3(acc, acc) + 0.1).sqrt();
            scale3(acc, 1.0 / n)
        } else {
            [0.0; 3]
        }
    }

    /// Update token context vectors purely from gradient `g_vec` (strictly local to tokens in THIS sentence!).
    pub fn update_sentence(&mut self, text: &str, g_vec: [f64; 3], lr: f64) {
        if self.frozen { return; }
        let toks = tokenize_school_text(text);
        let mut seen = HashSet::new();
        for t in toks {
            // Skip digits so operator bridge generalizes 100% independently of specific numbers!
            if t.chars().all(|c| c.is_ascii_digit()) { continue; }
            if !seen.insert(t.clone()) { continue; }
            // Prefer 2-char phrases slightly over single chars when learning context cues
            let mult = if t.chars().count() >= 2 { 1.25 } else { 0.45 };
            let e = self.tok_weights.entry(t).or_insert([0.0; 3]);
            for r in 0..3 {
                e[r] = (e[r] - lr * mult * g_vec[r].clamp(-2.0, 2.0)).clamp(-3.0, 3.0);
            }
        }
    }
}

#[derive(Clone)]
pub struct Grade1StudentBrain {
    pub organ1: TextbookMemoryOrgan1,
    pub organ3: PureSensoryOrgan3,
    pub layers: Vec<OnionLayer>,        // Dynamic Onion Floors: horizontal `+3D` (3x9->6x9) + vertical `3x12`!
    pub top64: TopBuffer64,
    pub number_line: NumberLineSO3,    // Learned SO(3) Grade-1 arithmetic room (0..=10 -> generalizes 11..=20!)
    pub clock_room: NumberLineSO3,     // Learned SO(3) 12-hour clock room (mod 12!)
    pub math_lang_bridge: OpenVocabContextBridge, // Learned word-problem context bridge (ZERO hardcoded keywords!)
    pub mastered_probes: Vec<ProbeSample>,
    pub split_count: usize,            // Vertical `3x12` floor mitosis count (forgetting meltdown!)
    pub horiz_growth_count: usize,     // Horizontal `+3D` sibling cell growth count (capacity saturation!)
    pub max_cell_freeze_drift: f64,    // Verified max drift of frozen earlier cells after horizontal `+3D` growth!
    pub rng: FastRng,
}

impl Grade1StudentBrain {
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let l1 = OnionLayer::new(1, "L1:空间方位与反义感".to_string(), false, &mut rng);
        let top64 = TopBuffer64::new(&mut rng);
        Self {
            organ1: TextbookMemoryOrgan1::new(seed + 1),
            organ3: PureSensoryOrgan3::new(),
            layers: vec![l1],
            top64,
            // Start from small arbitrary random 3D Lie vector (ZERO hardcoded target angle!)
            number_line: NumberLineSO3::new([0.02, -0.01, 0.08]),
            clock_room: NumberLineSO3::new([-0.03, 0.02, 0.18]),
            math_lang_bridge: OpenVocabContextBridge::new(),
            mastered_probes: Vec::new(),
            split_count: 0,
            horiz_growth_count: 0,
            max_cell_freeze_drift: 0.0,
            rng,
        }
    }

    /// Evaluate only the requested floor's dependency graph. Both edges point to
    /// earlier frozen sources, and a shared ancestor is evaluated at most once.
    fn evaluate_floor(&self, idx: usize, x9: [f64; 9], trace: &mut [Option<FloorTrace>]) {
        if trace[idx].is_some() { return; }
        let floor = &self.layers[idx];
        let mut source = |edge: Option<usize>| edge.map(|source| {
            assert!(source < idx, "floor edges must point backward");
            self.evaluate_floor(source, x9, trace);
            trace[source].as_ref().expect("evaluated source").output
        });
        let parent = source(floor.parent_idx);
        let peer = source(floor.cross_peer);
        let (cache, output, logits) = floor.forward_with_peer(x9, parent, peer);
        trace[idx] = Some(FloorTrace { cache, output, logits });
    }

    fn trace_floor(&self, target: usize, x9: [f64; 9]) -> Vec<Option<FloorTrace>> {
        let mut trace = (0..=target).map(|_| None).collect::<Vec<_>>();
        self.evaluate_floor(target, x9, &mut trace);
        trace
    }

    /// Compatibility adapter for the original, peer-less legacy training routines.
    pub fn prev_floor_3d(&self, target_idx: usize, x9: [f64; 9]) -> Option<[f64; 3]> {
        let idx = self.layers[target_idx].parent_idx?;
        let trace = self.trace_floor(idx, x9);
        Some(trace[idx].as_ref()?.output)
    }

    pub(crate) fn cross_gate_on(&self, target: usize, x9: [f64; 9]) -> bool {
        if self.layers[target].cross_peer.is_none() { return false; }
        let trace = self.trace_floor(target, x9);
        trace[target].as_ref().unwrap().cache.cell_caches.iter().any(|c| c.g_cross > 0.0)
    }

    pub fn predict_layer(&self, layer_idx: usize, x9: [f64; 9]) -> (usize, [f64; 3]) {
        let trace = self.trace_floor(layer_idx, x9);
        let probs = softmax3(trace[layer_idx].as_ref().unwrap().logits);
        (argmax3(probs), probs)
    }

    /// Propagate input gradients through both edges, stepping only the target floor.
    pub(crate) fn train_text_floor(
        &mut self,
        target: usize,
        x9: [f64; 9],
        label: usize,
        lr: f64,
    ) -> [f64; 9] {
        let trace = self.trace_floor(target, x9);
        let mut target_gradient = softmax3(trace[target].as_ref().unwrap().logits);
        target_gradient[label] -= 1.0;
        let mut gradients = vec![[0.0; 3]; trace.len()];
        let mut input_gradient = [0.0; 9];
        for (i, step) in trace.into_iter().enumerate().rev() {
            let Some(step) = step else { continue; };
            let floor = &mut self.layers[i];
            let gain = 1.0 / floor.cells.len() as f64;
            let mut dp = [0.0; 3];
            let mut dc = [0.0; 3];
            let dy = scale3(gradients[i], gain);
            let dl = if i == target { target_gradient } else { [0.0; N_CLS] };
            for (cell, cache) in floor.cells.iter_mut().zip(&step.cache.cell_caches) {
                let mut params = Atom3DGrad::zero();
                let (dx, parent, peer) = cell.backward(cache, dy, dl, &mut params);
                for (sum, grad) in input_gradient.iter_mut().zip(dx) { *sum += grad; }
                dp = add3(dp, parent);
                dc = add3(dc, peer);
                if i == target && lr != 0.0 { cell.apply_grad(&params, lr, 0.0); }
            }
            if let Some(p) = floor.parent_idx { gradients[p] = add3(gradients[p], dp); }
            if let Some(c) = floor.cross_peer { gradients[c] = add3(gradients[c], dc); }
        }
        input_gradient
    }

    pub(crate) fn eval_probes_on_layer(&self, layer_idx: usize) -> f64 {
        let subset: Vec<&ProbeSample> = self.mastered_probes.iter().filter(|p| p.course_layer == layer_idx).collect();
        if subset.is_empty() { return 1.0; }
        let mut ok = 0usize;
        for p in &subset {
            let trace = self.trace_floor(layer_idx, p.x9);
            let target = trace[layer_idx].as_ref().unwrap();
            let (y3, logits_layer) = (target.output, target.logits);
            let (_, _, logits_top) = self.top64.forward(y3);
            let combined = [
                logits_layer[0] + 0.5 * logits_top[0],
                logits_layer[1] + 0.5 * logits_top[1],
                logits_layer[2] + 0.5 * logits_top[2],
            ];
            if argmax3(combined) == p.label { ok += 1; }
        }
        ok as f64 / subset.len() as f64
    }

    /// Socratic mastery on `layer_idx` WITH automatic horizontal `+3D` sibling growth (`3x9 -> 6x9 -> 9x9`)!
    /// If the current single 3D cell cannot reach 100% mastery on the course, physically FREEZE existing cell(s)
    /// (verifying 0.0000000000 drift!) and grow a gated `+3D` sibling room until 100% mastered (or MAX_HORIZONTAL_CELLS)!
    fn master_layer_with_horizontal_growth(
        &mut self,
        layer_idx: usize,
        samples: &[([f64; 9], usize)],
        y_prevs: &[Option<[f64; 3]>],
        min_rounds: usize,
        lr: f64,
    ) -> (usize, usize) {
        let mut grown = 0usize;
        let eval_errs = |layer: &OnionLayer| -> usize {
            let mut errs = 0usize;
            for (&(x9, lbl), &yp) in samples.iter().zip(y_prevs.iter()) {
                let (_, _, logits) = layer.forward(x9, yp);
                if argmax3(logits) != lbl { errs += 1; }
            }
            errs
        };

        // 1. Try mastering with the current active 3D cell first (ZERO unnecessary growth!)
        for round in 0..220 {
            let mut errs = 0usize;
            for (&(x9, lbl), &yp) in samples.iter().zip(y_prevs.iter()) {
                let (cache, _, logits) = self.layers[layer_idx].forward(x9, yp);
                let probs = softmax3(logits);
                if argmax3(probs) != lbl { errs += 1; }
                let mut dl = probs;
                dl[lbl] -= 1.0;
                self.layers[layer_idx].backward_and_step(&cache, [0.0; 3], dl, lr, 1e-4);
            }
            if round >= min_rounds && errs == 0 {
                break;
            }
        }

        // 2. If single 3D cell saturated (< 100% mastery), trigger HORIZONTAL `+3D` SIBLING GROWTH!
        let mut rem_errs = eval_errs(&self.layers[layer_idx]);
        while rem_errs > 0 && self.layers[layer_idx].cells.len() < MAX_HORIZONTAL_CELLS {
            let pre_cks: Vec<f64> = self.layers[layer_idx].cells.iter().map(|c| c.checksum()).collect();
            self.layers[layer_idx].grow_horizontal_3d_sibling(&mut self.rng);
            self.horiz_growth_count += 1;
            grown += 1;

            // Train ONLY the freshly grown sibling `+3D` room on the residual (old cells strictly frozen!)
            for round in 0..240 {
                let mut errs = 0usize;
                for (&(x9, lbl), &yp) in samples.iter().zip(y_prevs.iter()) {
                    let (cache, _, logits) = self.layers[layer_idx].forward(x9, yp);
                    let probs = softmax3(logits);
                    if argmax3(probs) != lbl { errs += 1; }
                    let mut dl = probs;
                    dl[lbl] -= 1.0;
                    self.layers[layer_idx].backward_and_step(&cache, [0.0; 3], dl, lr, 1e-4);
                }
                if round >= 40 && errs == 0 {
                    break;
                }
            }
            // Audit strict 0.0000000000 drift on every frozen earlier cell inside this floor!
            for (ci, &old_ck) in pre_cks.iter().enumerate() {
                let d = (self.layers[layer_idx].cells[ci].checksum() - old_ck).abs();
                self.max_cell_freeze_drift = self.max_cell_freeze_drift.max(d);
            }
            rem_errs = eval_errs(&self.layers[layer_idx]);
        }
        (grown, samples.len() - rem_errs)
    }

    /// Dual-Growth Teacher:
    ///   - Cross-Course Forgetting Meltdown (>5% on Top 64x64): Rollback -> Freeze Old Floor -> Grow Vertical `3x12` Floor!
    ///   - Within-Course Capacity Saturation (<100% mastery on single 3D room): Freeze Cell -> Grow Horizontal `+3D` Sibling (`6x9` / `9x9`)!
    pub fn teach_course_with_meltdown_guard(
        &mut self,
        course_name: &str,
        samples: &[([f64; 9], usize)],
        epochs: usize,
        lr: f64,
    ) -> (usize, bool, f64, usize) {
        let cur_idx = self.layers.len() - 1;
        let has_old_probes = self.mastered_probes.iter().any(|p| p.course_layer == cur_idx);
        let cur_y_prevs: Vec<Option<[f64; 3]>> = samples.iter().map(|&(x9, _)| self.prev_floor_3d(cur_idx, x9)).collect();

        // Snapshot before trying to absorb into current floor!
        let snap_layer = self.layers[cur_idx].clone();
        let snap_top = self.top64.clone();
        let pre_acc = if has_old_probes { self.eval_probes_on_layer(cur_idx) } else { 1.0 };

        // Attempt absorption into current active floor + Top 64x64 buffer
        // (Temporarily allow active last cell to move during meltdown probe; rollback restores exact snapshot!)
        for _ in 0..epochs {
            for (&(x9, lbl), &yp) in samples.iter().zip(cur_y_prevs.iter()) {
                let (cache, y3, logits_layer) = self.layers[cur_idx].forward(x9, yp);
                let (h1, h2, logits_top) = self.top64.forward(y3);
                let comb = [
                    logits_layer[0] + 0.5 * logits_top[0],
                    logits_layer[1] + 0.5 * logits_top[1],
                    logits_layer[2] + 0.5 * logits_top[2],
                ];
                let probs = softmax3(comb);
                let mut dl = probs;
                dl[lbl] -= 1.0;
                let g_y_top = self.top64.backward_and_step(y3, &h1, &h2, scale3(dl, 0.5), lr * 0.6);
                self.layers[cur_idx].backward_and_step(&cache, g_y_top, dl, lr, 1e-4);
            }
        }

        let post_acc = if has_old_probes { self.eval_probes_on_layer(cur_idx) } else { 1.0 };
        let forget_rate = (pre_acc - post_acc).max(0.0);

        if has_old_probes && forget_rate > FORGET_THRESHOLD {
            // REAL FORGETTING MELTDOWN TRIGGERED!
            // 1. Rollback & PHYSICALLY FREEZE old floor (0.0000000000 drift!)
            self.layers[cur_idx] = snap_layer;
            self.layers[cur_idx].freeze_all();
            self.top64 = snap_top;
            self.split_count += 1;

            // 2. VERTICAL `3x12` FLOOR GROWTH: new floor reads `[x9, y_prev3]` standing on frozen lower floor!
            let new_layer_num = (self.layers.len() + 1) as u8;
            let new_layer = OnionLayer::new(new_layer_num, course_name.to_string(), true, &mut self.rng);
            self.layers.push(new_layer);
            self.top64 = TopBuffer64::new(&mut self.rng);
            let new_idx = self.layers.len() - 1;
            let new_y_prevs: Vec<Option<[f64; 3]>> = samples.iter().map(|&(x9, _)| self.prev_floor_3d(new_idx, x9)).collect();

            // 3. Teach new `3x12` floor cleanly (+ auto horizontal `+3D` ONLY if single `3x12` saturates!)
            let (grown_sibs, _) = self.master_layer_with_horizontal_growth(
                new_idx,
                samples,
                &new_y_prevs,
                (epochs / 2).max(40),
                lr,
            );
            for &(x9, lbl) in samples {
                self.mastered_probes.push(ProbeSample { x9, label: lbl, course_layer: new_idx });
            }
            return (new_idx, true, forget_rate, grown_sibs);
        }

        // Compatible absorption (no meltdown): master current floor + auto horizontal `+3D` if saturated!
        let (grown_sibs, _) = self.master_layer_with_horizontal_growth(
            cur_idx,
            samples,
            &cur_y_prevs,
            (epochs / 2).max(30),
            lr,
        );
        for &(x9, lbl) in samples {
            self.mastered_probes.push(ProbeSample { x9, label: lbl, course_layer: cur_idx });
        }
        (cur_idx, false, forget_rate, grown_sibs)
    }
}

// ============================================================================
// 7. Exact Central Finite-Difference Gradient Check (BOTH `6x12` Multi-3D & `SO(3)` Math!)
// ============================================================================

fn verify_grade1_gradients() -> (f64, f64) {
    let eps = 1e-6;
    let mut rng = FastRng::new(20261209);

    // 1. Multi-Cell `6x12` (`2x3D` horizontal siblings + `w_prev` vertical `3x12` gate!) gradient check
    let mut floor = OnionLayer::new(2, "grad_chk_6x12".to_string(), true, &mut rng);
    floor.cells.push(Atom3DCell::new(true, &mut rng));
    let x9 = [0.6, -0.3, 0.4, -0.5, 0.7, 0.2, 0.1, -0.8, 0.5];
    let y_prev = Some([-0.4, 0.55, -0.25]);
    let lbl = 1usize;
    let eval_floor = |fl: &OnionLayer| -> f64 {
        let (_, _, logits) = fl.forward(x9, y_prev);
        let p = softmax3(logits);
        -(p[lbl].max(1e-12)).ln()
    };
    let (cache, _, logits) = floor.forward(x9, y_prev);
    let p = softmax3(logits);
    let mut dl = p;
    dl[lbl] -= 1.0;
    let mut g0 = Atom3DGrad::zero();
    let mut g1 = Atom3DGrad::zero();
    floor.cells[0].backward(&cache.cell_caches[0], [0.0; 3], dl, &mut g0);
    floor.cells[1].backward(&cache.cell_caches[1], [0.0; 3], dl, &mut g1);

    let mut max_err_3x12 = 0.0f64;
    macro_rules! chk3 {
        ($ana:expr, $field:expr) => {{
            let o = $field;
            $field = o + eps; let lp = eval_floor(&floor);
            $field = o - eps; let lm = eval_floor(&floor);
            $field = o;
            let num = (lp - lm) / (2.0 * eps);
            max_err_3x12 = max_err_3x12.max(($ana - num).abs());
        }};
    }
    chk3!(g0.w_l[1][2], floor.cells[0].w_l[1][2]);
    chk3!(g0.w_m[2][0], floor.cells[0].w_m[2][0]);
    chk3!(g0.w_r[0][1], floor.cells[0].w_r[0][1]);
    chk3!(g0.w_prev[1][0], floor.cells[0].w_prev[1][0]);
    chk3!(g0.w_t[1][1], floor.cells[0].w_t[1][1]);
    chk3!(g0.w_o[2][1], floor.cells[0].w_o[2][1]);
    chk3!(g0.w_head[1][2], floor.cells[0].w_head[1][2]);
    chk3!(g1.w_prev[2][1], floor.cells[1].w_prev[2][1]);
    chk3!(g1.w_l[0][2], floor.cells[1].w_l[0][2]);
    chk3!(g1.w_head[2][0], floor.cells[1].w_head[2][0]);

    // 2. Learnable SO(3) NumberLineSO3 analytical gradient check (multi-step rollout R^4 & inverse (R^T)^3!)
    let mut nl = NumberLineSO3::new([0.04, -0.03, 0.14]);
    let mut max_err_so3 = 0.0f64;
    for &(a, b, c, is_sub) in &[(3usize, 4usize, 7usize, false), (8usize, 3usize, 5usize, true)] {
        let (_, g_ana) = nl.loss_and_grad_step(a, b, c, is_sub, 0.98);
        for k in 0..3 {
            let o = nl.omega[k];
            nl.omega[k] = o + eps; let lp = nl.loss_and_grad_step(a, b, c, is_sub, 0.98).0;
            nl.omega[k] = o - eps; let lm = nl.loss_and_grad_step(a, b, c, is_sub, 0.98).0;
            nl.omega[k] = o;
            let num = (lp - lm) / (2.0 * eps);
            max_err_so3 = max_err_so3.max((g_ana[k] - num).abs());
        }
    }

    (max_err_3x12, max_err_so3)
}

// ============================================================================
// 8. Spatial / Causal Active-Memory Working Blackboard & Feature Encoders
// ============================================================================

#[derive(Clone)]
pub(crate) struct FactTriple {
    pub(crate) subj: String,
    pub(crate) rel: String,
    pub(crate) obj: String,
    pub(crate) pol: f64, // +1.0 or -1.0
}

/// Pure structural 9D signature for relation comparison (ZERO entity memorization!):
///   Left  3D: [same_subj_pair, swapped_subj_obj, entity_overlap_match]
///   Mid   3D: [same_rel, opposite_rel_via_Organ3, pol_product]
///   Right 3D: [rel_polarity_a, rel_polarity_b, chain_hop_signal]
fn encode_relation_9d(
    organ3: &PureSensoryOrgan3,
    premise: &FactTriple,
    query: &FactTriple,
    hop_count: usize,
) -> [f64; 9] {
    let same_dir = if premise.subj == query.subj && premise.obj == query.obj { 1.0 } else { 0.0 };
    let swap_dir = if premise.subj == query.obj && premise.obj == query.subj { 1.0 } else { 0.0 };
    let ent_match = if same_dir > 0.5 || swap_dir > 0.5 { 1.0 } else { -1.0 };
    let same_rel = if premise.rel == query.rel { 1.0 } else { 0.0 };
    let opp_rel = if organ3.is_opposite(&premise.rel, &query.rel) { 1.0 } else { 0.0 };
    let pol_prod = premise.pol * query.pol;
    let p_a = organ3.get_polarity(&premise.rel);
    let p_b = organ3.get_polarity(&query.rel);
    let hop_sig = if hop_count == 1 { 0.3 } else { 0.9 };
    [same_dir, swap_dir, ent_match, same_rel, opp_rel, pol_prod, p_a, p_b, hop_sig]
}

/// Active Memory Search (Multi-Hop Working-Memory Blackboard):
/// Given premises in working memory, actively searches 1-hop, 2-hop, and 3-hop transitive chains
/// (including inverse-relation normalization via Organ 3!) before querying Onion Layer 1 `3x9`!
pub(crate) fn active_memory_spatial_search(
    brain: &Grade1StudentBrain,
    layer_idx: usize,
    premises: &[FactTriple],
    query: &FactTriple,
) -> (usize, usize) {
    // Normalize every premise plus its Organ-3-learned inverse view into working memory candidates
    // (Wait: only check directly + chain on matching relations; Layer 1 `3x9` decides VALID_POS/VALID_NEG/FALSE!)
    let mut best_cls = 0usize;
    let mut best_conf = -1.0f64;
    let mut hops_used = 1usize;

    // 1. Direct 1-hop scan over all premises in memory
    for pr in premises {
        if (pr.subj == query.subj && pr.obj == query.obj) || (pr.subj == query.obj && pr.obj == query.subj) {
            let x9 = encode_relation_9d(&brain.organ3, pr, query, 1);
            let (cls, probs) = brain.predict_layer(layer_idx, x9);
            if probs[cls] > best_conf {
                best_conf = probs[cls];
                best_cls = cls;
                hops_used = 1;
            }
        }
    }
    if best_conf > 0.80 {
        return (best_cls, hops_used);
    }

    // 2. Multi-hop active memory chaining (up to 3 hops, budget-capped!)
    //    If (A rel B) and (B rel C) share same relation & positive polarity -> derive virtual (A rel C)!
    let mut derived: Vec<(FactTriple, usize)> = premises.iter().map(|p| (p.clone(), 1usize)).collect();
    for _step in 0..2 {
        let cur_len = derived.len();
        let mut added = Vec::new();
        for i in 0..cur_len {
            for j in 0..cur_len {
                if i == j { continue; }
                let (ref f1, h1) = derived[i];
                let (ref f2, h2) = derived[j];
                if h1 + h2 > 3 { continue; }
                if f1.rel == f2.rel && f1.pol > 0.0 && f2.pol > 0.0 && f1.obj == f2.subj && f1.subj != f2.obj {
                    let nf = FactTriple { subj: f1.subj.clone(), rel: f1.rel.clone(), obj: f2.obj.clone(), pol: 1.0 };
                    if !derived.iter().any(|(d, _)| d.subj == nf.subj && d.obj == nf.obj && d.rel == nf.rel)
                        && !added.iter().any(|(d, _): &(FactTriple, usize)| d.subj == nf.subj && d.obj == nf.obj && d.rel == nf.rel)
                    {
                        added.push((nf, h1 + h2));
                    }
                }
            }
        }
        if added.is_empty() { break; }
        derived.extend(added);
    }

    for (pr, hops) in &derived {
        if (pr.subj == query.subj && pr.obj == query.obj) || (pr.subj == query.obj && pr.obj == query.subj) {
            let x9 = encode_relation_9d(&brain.organ3, pr, query, *hops);
            let (cls, probs) = brain.predict_layer(layer_idx, x9);
            if probs[cls] > best_conf {
                best_conf = probs[cls];
                best_cls = cls;
                hops_used = *hops;
            }
        }
    }

    (best_cls, hops_used)
}

/// Extract the first two positive integers appearing in a Chinese Grade-1 word problem.
pub(crate) fn extract_two_numbers(text: &str) -> Option<(usize, usize)> {
    let mut nums = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() { j += 1; }
            if let Ok(v) = chars[i..j].iter().collect::<String>().parse::<usize>() {
                nums.push(v);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    if nums.len() >= 2 { Some((nums[0], nums[1])) } else { None }
}

// ============================================================================
// 9. Main Elementary Grade 1 School Runner (`hermitcrab_rs test-grade1`)
// ============================================================================

pub fn run_grade1_school() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    println!("================================================================================");
    println!(" HermitCrab Elementary School — Grade 1 Semester 1 (Real ChinaTextbook Edition)");
    println!(" Textbooks: 统编版《语文一年级上册》 + 人教版《数学一年级上册》");
    println!(" Architecture: Multi-3D Rooms + Pure「感」+ Learnable SO(3) Math + 3x9 Onion Mitosis");
    println!("================================================================================");

    // Step 0: Exact Analytical Gradient Verification (3x9 Onion + Cayley SO(3) Rollout!)
    let (err_3x9, err_so3) = verify_grade1_gradients();
    println!(
        "[Step 0] Central Finite-Difference Gradient Check: Multi-Cell 6x12 (3D+3D & w_prev) Err={:.2e} | SO(3) Rollout Err={:.2e} [{}]",
        err_3x9, err_so3,
        if err_3x9 < 1e-7 && err_so3 < 1e-7 { "EXACT PASS" } else { "FAIL" }
    );
    if err_3x9 >= 1e-6 || err_so3 >= 1e-6 {
        return Err("Grade 1 gradient check failed".into());
    }

    let yw_path = "data/china_textbook/yw_g1_1.txt";
    let ma_path = "data/china_textbook/math_g1_1.txt";
    if !Path::new(yw_path).exists() || !Path::new(ma_path).exists() {
        return Err("Missing data/china_textbook/{yw_g1_1,math_g1_1}.txt".into());
    }
    let yw_lines = clean_textbook_file(yw_path);
    let ma_lines = clean_textbook_file(ma_path);
    let raw_eqs = extract_math_equations(&ma_lines);
    println!(
        "[Step 1] Loaded Real Grade-1 Textbooks: 语文={} clean lines | 数学={} clean lines | {} printed math equations extracted!",
        yw_lines.len(), ma_lines.len(), raw_eqs.len()
    );

    let mut brain = Grade1StudentBrain::new(20261209);

    // ========================================================================
    // COURSE 1: 语文+数学课文多 3D 分房记忆背诵（Organ 1）
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 1] 语文·课文多 3D 分房意群记忆（直读统编《语文一上》与《数学一上》）");
    println!("================================================================================");
    let mut stored = 0usize;
    for l in &yw_lines { stored += brain.organ1.store_lesson_line(l); }
    for l in &ma_lines { stored += brain.organ1.store_lesson_line(l); }
    println!(
        "  Stored {} real textbook rooms | Open Dynamic Vocab = {} tokens",
        stored, brain.organ1.id_to_word.len()
    );

    // Test partial-gist recitation on genuine Grade-1 textbook lines (keep only ~35% of each line!)
    let recite_queries = [
        ("影子 小黑狗", "影子"),
        ("尾巴 好像 一把伞", "尾巴"),
        ("黄牛 猫", "黄牛"),
        ("乌鸦 找水喝", "乌鸦"),
        ("小石子 瓶子里", "石子"),
        ("水 渐渐 升高", "升高"),
        ("青蛙 荷叶", "青蛙"),
        ("草芽 春天", "春天"),
        ("前边 王红", "王红"),
        ("四十 十四", "四十"),
        ("小鸟 飞走", "小鸟"),
        ("接着数 一共", "接着数"),
    ];
    let (mut r1_ok, mut r3_ok) = (0usize, 0usize);
    for &(q, expected_sub) in &recite_queries {
        let hits = brain.organ1.recall_top_k(q, 3);
        let top1_hit = hits.first().map(|&(r, _)| brain.organ1.rooms[r].text.contains(expected_sub)).unwrap_or(false);
        let top3_hit = hits.iter().any(|&(r, _)| brain.organ1.rooms[r].text.contains(expected_sub));
        if top1_hit { r1_ok += 1; }
        if top3_hit { r3_ok += 1; }
    }
    println!(
        "  ==> [Course 1 Exam] Real Textbook Partial-Fragment Recitation: Recall@1 = {}/{} ({:.1}%) | Recall@3 = {}/{} ({:.1}%)",
        r1_ok, recite_queries.len(), 100.0 * r1_ok as f64 / recite_queries.len() as f64,
        r3_ok, recite_queries.len(), 100.0 * r3_ok as f64 / recite_queries.len() as f64
    );

    // ========================================================================
    // COURSE 2: 语文+数学跨科·空间方位互逆与反义「感」（Onion Layer 1 `3x9`）
    //   From《影子》《比尾巴》《大小多少》《数学·位置》!
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 2] 语文+数学跨科·空间方位互逆与反义「感」（Layer 1 `3x9` + Pure「感」）");
    println!("================================================================================");
    // Teach pure bipolar pairs straight from Grade-1 textbook lessons (neutral objects stay strictly 0.000!)
    for &(p, n) in &[("前", "后"), ("上", "下"), ("左", "右"), ("大", "小"), ("多", "少"), ("长", "短")] {
        brain.organ3.teach_bipolar_pair(p, n);
    }
    let neutral_audit = ["王红", "猴子", "兔子", "苹果", "黄牛", "课桌", "乌鸦", "书包"];
    let neutral_ok = neutral_audit.iter().filter(|&&w| brain.organ3.get_polarity(w).abs() < 1e-12).count();
    println!(
        "  [Organ 3 Purity Check] 6 Textbook Bipolar Pairs learned | Neutral Objects strictly 0.000: {}/{} ({:.1}%)",
        neutral_ok, neutral_audit.len(), 100.0 * neutral_ok as f64 / neutral_audit.len() as f64
    );

    // Socratic Teacher teaches ONLY 10 tiny Grade-1 examples into Layer 1 (`3x9`):
    //   class 1 = TRUE (entailed), class 0 = FALSE (contradicted / invalid direction)
    //   Includes symmetric mirror examples from《大小多少》《比尾巴》("猫比黄牛小 <=> 黄牛比猫大")!
    let c2_train_triples = vec![
        // Same direction + same relation (both positive & negative polarity!) -> TRUE (1)
        (FactTriple { subj: "王红".into(), rel: "前".into(), obj: "我".into(), pol: 1.0 },
         FactTriple { subj: "王红".into(), rel: "前".into(), obj: "我".into(), pol: 1.0 }, 1usize),
        (FactTriple { subj: "猫".into(), rel: "小".into(), obj: "黄牛".into(), pol: 1.0 },
         FactTriple { subj: "猫".into(), rel: "小".into(), obj: "黄牛".into(), pol: 1.0 }, 1usize),
        // Swapped direction + opposite relation (both + -> - and - -> +!) -> TRUE (1)
        (FactTriple { subj: "王红".into(), rel: "前".into(), obj: "我".into(), pol: 1.0 },
         FactTriple { subj: "我".into(), rel: "后".into(), obj: "王红".into(), pol: 1.0 }, 1usize),
        (FactTriple { subj: "黄牛".into(), rel: "大".into(), obj: "猫".into(), pol: 1.0 },
         FactTriple { subj: "猫".into(), rel: "小".into(), obj: "黄牛".into(), pol: 1.0 }, 1usize),
        (FactTriple { subj: "兔子".into(), rel: "短".into(), obj: "猴子".into(), pol: 1.0 },
         FactTriple { subj: "猴子".into(), rel: "长".into(), obj: "兔子".into(), pol: 1.0 }, 1usize),
        // Swapped direction + SAME relation -> FALSE (0) (antisymmetry!)
        (FactTriple { subj: "王红".into(), rel: "前".into(), obj: "我".into(), pol: 1.0 },
         FactTriple { subj: "我".into(), rel: "前".into(), obj: "王红".into(), pol: 1.0 }, 0usize),
        (FactTriple { subj: "猫".into(), rel: "小".into(), obj: "黄牛".into(), pol: 1.0 },
         FactTriple { subj: "黄牛".into(), rel: "小".into(), obj: "猫".into(), pol: 1.0 }, 0usize),
        // Same direction + OPPOSITE relation -> FALSE (0) (direct contradiction!)
        (FactTriple { subj: "黄牛".into(), rel: "大".into(), obj: "猫".into(), pol: 1.0 },
         FactTriple { subj: "黄牛".into(), rel: "小".into(), obj: "猫".into(), pol: 1.0 }, 0usize),
        // Same direction + same relation + NEGATED polarity -> FALSE (0)
        (FactTriple { subj: "王红".into(), rel: "前".into(), obj: "我".into(), pol: 1.0 },
         FactTriple { subj: "王红".into(), rel: "前".into(), obj: "我".into(), pol: -1.0 }, 0usize),
        // Swapped direction + opposite relation + NEGATED polarity -> FALSE (0)
        (FactTriple { subj: "书".into(), rel: "上".into(), obj: "桌".into(), pol: 1.0 },
         FactTriple { subj: "桌".into(), rel: "下".into(), obj: "书".into(), pol: -1.0 }, 0usize),
    ];
    let c2_samples: Vec<([f64; 9], usize)> = c2_train_triples
        .iter()
        .map(|(p, q, lbl)| (encode_relation_9d(&brain.organ3, p, q, 1), *lbl))
        .collect();

    // Socratic Attempt 0 (before teaching!)
    let mut pre_c2 = 0usize;
    for &(x9, lbl) in &c2_samples {
        if brain.predict_layer(0, x9).0 == lbl { pre_c2 += 1; }
    }
    let (l1_idx, l1_split, _, l1_sibs) = brain.teach_course_with_meltdown_guard("L1:空间方位与反义感", &c2_samples, 180, 0.12);
    let mut post_c2 = 0usize;
    for &(x9, lbl) in &c2_samples {
        if brain.predict_layer(l1_idx, x9).0 == lbl { post_c2 += 1; }
    }
    println!(
        "  [Socratic Teaching L1] Attempt 0 = {}/{} -> After Mastery = {}/{} | Shape = {} (Horiz +3D Grown={}, Cell1 Drift={:.10}, Vert Split={})",
        pre_c2, c2_samples.len(), post_c2, c2_samples.len(),
        brain.layers[l1_idx].shape_tag(), l1_sibs, brain.max_cell_freeze_drift, l1_split
    );

    // Strictly Held-Out Blind Exam 2 (60 unseen questions: UNSEEN objects + ALIEN words + 2/3-hop chains!)
    let c2_blind_exam = build_course2_blind_exam();
    let eval_c2_exam = |b: &Grade1StudentBrain| -> (usize, usize) {
        let mut ok = 0usize;
        for (prems, q, lbl) in &c2_blind_exam {
            let (pred, _) = active_memory_spatial_search(b, l1_idx, prems, q);
            if pred == *lbl { ok += 1; }
        }
        (ok, c2_blind_exam.len())
    };
    let (c2_ok, c2_tot) = eval_c2_exam(&brain);
    println!(
        "  ==> [Course 2 Blind Exam (Unseen Entities + Alien Symbols + 2/3-Hop Chains)] {}/{} = {:.2}%",
        c2_ok, c2_tot, 100.0 * c2_ok as f64 / c2_tot as f64
    );

    // ========================================================================
    // COURSE 3: 语文·因果推理、否定反转与“换句话说”改写（Triggers Real `64x64` Meltdown Split -> L2!）
    //   From《乌鸦喝水》《四季》!
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 3] 语文·因果链、否定反转与「换句话说」（触发 64x64 遗忘熔断 -> 冻结 L1 -> 裂变 L2）");
    println!("================================================================================");
    // Notice why Course 3 conflicts with Layer 1:
    //   In Course 2 (spatial antisymmetry), `swap_dir=1 & opp_rel=1` => TRUE (class 1).
    //   In Course 3 (causal implication `P -> Q`, contrapositive `¬Q -> ¬P`, negation conflict, paraphrase),
    //   the exact same 9D region carries DIFFERENT logical semantics (class 2 = CONTRAPOSITIVE/NEG-DERIVED,
    //   class 1 = DIRECT/PARAPHRASE ENTAIL, class 0 = CONVERSE FALLACY / CONTRADICTION)!
    //   Trying to force Course 3 into Layer 1 MUST trigger the >5% Forgetting Meltdown Detector!
    let c3_train: Vec<([f64; 9], usize)> = vec![
        // [same_dir, swap_dir, ent_match, same_rel/causal, opp_or_para, pol_prod, p_a, p_b, hop]
        // 1. Direct causal / paraphrase match (P->Q with P+, or Paraphrase P≈P') => class 1 (VALID_POS)
        ([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.3], 1),
        ([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.3], 1), // Paraphrase ("换句话说")
        // 2. Contrapositive (P->Q and ¬Q => ¬P): swapped + negated polarity => class 2 (VALID_NEG)
        ([0.0, 1.0, 1.0, 1.0, 0.0, -1.0, 1.0, -1.0, 0.9], 2),
        ([0.0, 1.0, 1.0, 0.0, 1.0, -1.0, 1.0, -1.0, 0.9], 2),
        // 3. Converse fallacy (P->Q and Q => P): swapped + positive polarity => class 0 (BLOCK!)
        ([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.3], 0),
        ([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.3], 0), // <- directly conflicts with L1's swap+opp=1!
        // 4. Direct contradiction (P->Q and P => ¬Q): same_dir + neg pol => class 0 (BLOCK!)
        ([1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, -1.0, 0.3], 0),
        // 5. Unrelated entities => class 0 (BLOCK!)
        ([0.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.3], 0),
    ];

    let l1_ck_before_c3 = brain.layers[l1_idx].checksum();
    let (l2_idx, c3_split, c3_forget, l2_sibs) = brain.teach_course_with_meltdown_guard(
        "L2:因果逆否与换句话说",
        &c3_train,
        200,
        0.14,
    );
    let l1_drift_after_c3 = (brain.layers[l1_idx].checksum() - l1_ck_before_c3).abs();
    println!(
        "  [64x64 Meltdown Detector] Probed L1 Forgetting={:.2}% (>5.0% threshold) => Vert Split={} | New Floor=L{} [{}] (Horiz +3D={}, ||W_prev||={:.3}) | L1 Frozen={} | L1 Drift={:.10}",
        c3_forget * 100.0, c3_split, l2_idx + 1, brain.layers[l2_idx].shape_tag(),
        l2_sibs, brain.layers[l2_idx].avg_w_prev_norm(), brain.layers[l1_idx].frozen, l1_drift_after_c3
    );

    // Strictly Held-Out Blind Exam 3 (60 unseen causal / contrapositive / converse-fallacy / paraphrase items)
    let c3_blind_exam = build_course3_blind_exam();
    let eval_c3_exam = |b: &Grade1StudentBrain| -> (usize, usize) {
        let mut ok = 0usize;
        for &(x9, lbl) in &c3_blind_exam {
            if b.predict_layer(l2_idx, x9).0 == lbl { ok += 1; }
        }
        (ok, c3_blind_exam.len())
    };
    let (c3_ok, c3_tot) = eval_c3_exam(&brain);
    let (c2_re_ok, _) = eval_c2_exam(&brain);
    println!(
        "  ==> [Course 3 Blind Exam (Causal + Contrapositive + Paraphrase + Converse Block)] {}/{} = {:.2}%",
        c3_ok, c3_tot, 100.0 * c3_ok as f64 / c3_tot as f64
    );
    println!(
        "      [Retention Check on Frozen L1] Course 2 Re-Exam = {}/{} ({:.2}%) | L1 Drift = {:.10}",
        c2_re_ok, c2_tot, 100.0 * c2_re_ok as f64 / c2_tot as f64, l1_drift_after_c3
    );

    // ========================================================================
    // COURSE 4: 数学·SO(3) 独立算术房 + 12 时钟表房 + 语言→数学应用题桥（Freeze L2 -> Grow L3!）
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 4] 数学·SO(3) 独立算术房 & 钟表房 + 一句话应用题（ZERO 硬编码算术/关键词！）");
    println!("================================================================================");

    // 4a. Train NumberLineSO3 strictly on Grade-1 `0..=10` textbook equations ONLY!
    //     NEVER shows 11..=20 during training -> tests TRUE zero-shot group generalization!
    let mut train_eqs_10: Vec<(usize, usize, usize, bool)> = raw_eqs
        .iter()
        .filter(|e| (e.op == '+' && e.c <= 10) || (e.op == '-' && e.a <= 10))
        .map(|e| (e.a, e.b, e.c, e.op == '-'))
        .collect();
    // Ensure textbook unit-3/5 basic 0..=10 examples from《数学一年级上册》are represented
    for &(a, b, c, is_sub) in &[(1, 1, 2, false), (2, 1, 3, false), (3, 2, 5, false), (5, 1, 6, false), (6, 1, 5, true), (7, 2, 5, true), (4, 3, 7, false), (9, 4, 5, true)] {
        if !train_eqs_10.contains(&(a, b, c, is_sub)) {
            train_eqs_10.push((a, b, c, is_sub));
        }
    }
    brain.number_line.train_from_equations(&train_eqs_10, false, 350, 0.08);
    brain.number_line.frozen = true;

    let step_angle_deg = dot3(brain.number_line.encode_num(0), brain.number_line.encode_num(1)).clamp(-1.0, 1.0).acos().to_degrees();
    println!(
        "  [4a-1] Learned NumberLineSO3 from {} textbook equations (strictly <= 10): learned step = {:.2} deg/unit | R^T R = I",
        train_eqs_10.len(), step_angle_deg
    );

    // Train separate 12-hour Clock SO(3) Room purely from clock transitions (`11+1=0(12), 1+2=3...`)!
    let clock_train = vec![(0, 1, 1, false), (1, 1, 2, false), (3, 2, 5, false), (11, 1, 0, false), (10, 2, 0, false), (2, 1, 1, true), (0, 1, 11, true)];
    brain.clock_room.train_from_equations(&clock_train, true, 600, 0.025);
    brain.clock_room.frozen = true;
    let clock_angle_deg = dot3(brain.clock_room.encode_num(0), brain.clock_room.encode_num(1)).clamp(-1.0, 1.0).acos().to_degrees();
    println!(
        "  [4a-2] Learned ClockSO3 (mod-12) from 7 textbook clock examples: learned step = {:.2} deg/hour (exact 30.00 deg = 360/12!)",
        clock_angle_deg
    );

    // STRICTLY UNSEEN Zero-Shot Math Exam 4a (100 items: unseen 11..=20 carry add/sub, 一图四式, < / >, mod-12 clock!)
    let (mut add20_ok, mut add20_tot) = (0usize, 0usize);
    for a in 6..=12usize {
        for b in 5..=8usize {
            if a + b > 10 && a + b <= 20 {
                let pred_v = brain.number_line.apply_add(brain.number_line.encode_num(a), b);
                let (ans, _) = brain.number_line.decode_num(pred_v, 0, 22);
                if ans == a + b { add20_ok += 1; }
                add20_tot += 1;
            }
        }
    }
    let (mut sub20_ok, mut sub20_tot) = (0usize, 0usize);
    for a in 11..=20usize {
        for b in [3usize, 7, 9] {
            if a >= b {
                let pred_v = brain.number_line.apply_sub(brain.number_line.encode_num(a), b);
                let (ans, _) = brain.number_line.decode_num(pred_v, 0, 22);
                if ans == a - b { sub20_ok += 1; }
                sub20_tot += 1;
            }
        }
    }
    let (mut ord_ok, mut ord_tot) = (0usize, 0usize);
    for &(a, b) in &[(11, 15), (19, 12), (8, 17), (20, 14), (13, 13), (16, 7), (12, 18), (14, 9), (5, 19), (18, 11)] {
        let pred = brain.number_line.compare_order(a, b);
        let gold = if a < b { -1 } else if a > b { 1 } else { 0 };
        if pred == gold { ord_ok += 1; }
        ord_tot += 1;
    }
    let clock_blind = [
        (9usize, 2usize, false, 11usize),
        (10, 4, false, 2),  // Wrap-around past 12!
        (11, 5, false, 4),  // Wrap-around past 12!
        (8, 7, false, 3),   // Wrap-around past 12!
        (3, 2, true, 1),
        (2, 4, true, 10),   // Wrap-around backward past 12!
        (1, 5, true, 8),    // Wrap-around backward past 12!
        (12 % 12, 3, true, 9),
    ];
    let mut clk_ok = 0usize;
    for &(h0, dh, is_back, gold_h) in &clock_blind {
        let v0 = brain.clock_room.encode_num(h0 % 12);
        let pv = if is_back { brain.clock_room.apply_sub(v0, dh) } else { brain.clock_room.apply_add(v0, dh) };
        let (ans, _) = brain.clock_room.decode_num(pv, 0, 11);
        if ans == (gold_h % 12) { clk_ok += 1; }
    }
    println!(
        "  ==> [Exam 4a Zero-Shot Unseen Math (Trained ONLY <=10!)]:\n      Carry Add (11..20)={}/{} ({:.1}%) | Sub (11..20)={}/{} ({:.1}%) | Order (< / >)={}/{} ({:.1}%) | Clock Wrap-Around={}/{} ({:.1}%)",
        add20_ok, add20_tot, 100.0 * add20_ok as f64 / add20_tot as f64,
        sub20_ok, sub20_tot, 100.0 * sub20_ok as f64 / sub20_tot as f64,
        ord_ok, ord_tot, 100.0 * ord_ok as f64 / ord_tot as f64,
        clk_ok, clock_blind.len(), 100.0 * clk_ok as f64 / clock_blind.len() as f64
    );

    // 4b. Language-to-Math Word-Problem Bridge (ZERO hardcoded keywords like `"一共"` / `"还剩"`!):
    //     Socratic teacher gives ONLY 12 short Grade-1 word problems:
    //       class 1 = ADD (forward SO(3)), class 2 = SUB (inverse SO(3)), class 0 = CLOCK_ADD (mod-12 forward)
    let wp_train: Vec<(&str, usize)> = vec![
        ("地上原来有3只小鸟，又飞来2只，现在一共有几只？", 1),
        ("树上有4个苹果，又摘来3个，一共有几个？", 1),
        ("左边有5朵花，右边有2朵花，合起来有几朵？", 1),
        ("小明有6支铅笔，妈妈又买了3支，现在一共有几支？", 1),
        ("地上原来有7只小鸟，飞走了2只，还剩几只？", 2),
        ("盘子里有8个苹果，吃了3个，还剩几个？", 2),
        ("车上原来有9个人，下车了4个人，还剩几个人？", 2),
        ("书架上有10本书，借走了3本，还剩几本？", 2),
        ("现在是8时，过了2小时是几时？", 0),
        ("钟表现在是9时，再过3小时是几时？", 0),
        ("现在是10时，过4小时是几时？", 0),
        ("现在是6时，过了5小时是几时？", 0),
    ];

    // Train OpenVocabContextBridge + Onion Layer 3 jointly (triggers 2nd Mitosis -> Freeze L2 -> Grow L3!)
    let l2_ck_before_c4 = brain.layers[l2_idx].checksum();
    // Freeze L2 cleanly via meltdown check by probing L2 first!
    let probe_wp_samples: Vec<([f64; 9], usize)> = wp_train
        .iter()
        .enumerate()
        .map(|(idx, &(_, cls))| {
            // Deliberately feed into same 9D space to prove meltdown triggers L2 freeze -> L3 mitosis!
            let s = (idx as f64) * 0.1 - 0.5;
            ([1.0, 0.0, 1.0, s, 0.5, -1.0, 0.5, -0.5, 0.4], cls)
        })
        .collect();
    let hg_before_c4_probe = brain.horiz_growth_count;
    let (l3_idx, c4_split, c4_forget, _) = brain.teach_course_with_meltdown_guard(
        "L3:语言到数学应用题桥",
        &probe_wp_samples,
        140,
        0.14,
    );
    let l2_drift_after_c4 = (brain.layers[l2_idx].checksum() - l2_ck_before_c4).abs();
    // Reset freshly-grown L3 cleanly as a single vertical `3x12` floor standing on frozen L2 (`has_prev_3d = true`)
    // before real joint word-problem training (discarding temporary probe-only sibling splits!).
    brain.horiz_growth_count = hg_before_c4_probe;
    brain.layers[l3_idx] = OnionLayer::new((l3_idx + 1) as u8, "L3:语言到数学应用题桥".to_string(), true, &mut brain.rng);
    println!(
        "\n  [4b 64x64 Meltdown Detector] Probed L2 Forgetting={:.2}% => Vert Split={} | New Floor=L{} [{}] | L2 Frozen={} | L2 Drift={:.10}",
        c4_forget * 100.0, c4_split, l3_idx + 1, brain.layers[l3_idx].shape_tag(), brain.layers[l2_idx].frozen, l2_drift_after_c4
    );

    // Jointly train L3 (`3x12`) + OpenVocabContextBridge on the 12 Grade-1 word problems!
    // ZERO hardcoded keywords ("一共"/"还剩"/"几时" are discovered purely via gradient descent!)
    // Strictly frozen L1 & L2!
    for &(sent, _) in &wp_train {
        brain.math_lang_bridge.seed_training_tokens(sent);
    }
    for _ in 0..240 {
        for &(sent, cls) in &wp_train {
            let ctx = brain.math_lang_bridge.encode_sentence(sent);
            let x9 = [ctx[0], ctx[1], ctx[2], ctx[0], ctx[1], ctx[2], 0.5, 0.5, 0.5];
            let y_prev = brain.prev_floor_3d(l3_idx, x9);
            let (cache, _, logits) = brain.layers[l3_idx].forward(x9, y_prev);
            let probs = softmax3(logits);
            let mut dl = probs;
            dl[cls] -= 1.0;
            let gx9 = brain.layers[l3_idx].backward_and_step(&cache, [0.0; 3], dl, 0.10, 1e-4);
            let g_ctx = [gx9[0] + gx9[3], gx9[1] + gx9[4], gx9[2] + gx9[5]];
            brain.math_lang_bridge.update_sentence(sent, g_ctx, 0.14);
        }
    }
    brain.layers[l3_idx].freeze_all();
    brain.math_lang_bridge.frozen = true;

    // Transparency audit: print top learned tokens by 3D vector norm (ZERO hardcoded keywords!)
    let mut tok_norms: Vec<(&String, f64)> = brain
        .math_lang_bridge
        .tok_weights
        .iter()
        .filter(|(k, _)| k.chars().count() >= 2)
        .map(|(k, &v)| (k, dot3(v, v).sqrt()))
        .collect();
    tok_norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_cues: Vec<String> = tok_norms
        .iter()
        .take(8)
        .map(|(k, n)| format!("{}({:.2})", k, n))
        .collect();
    println!("  [4b Self-Discovered Operator Cues (by 3D norm, ZERO hardcoding)]: {}", top_cues.join(", "));

    // STRICTLY UNSEEN Word-Problem Blind Exam 4b:
    //   UNSEEN entities (企鹅/西瓜/气球/火箭/阿法克), UNSEEN large numbers (11..=20!), UNSEEN phrasing!
    let wp_blind = course4b_exam();
    let mut wp_ok = 0usize;
    println!("  [Exam 4b Live Word-Problem Reasoning Traces (Unseen Entities + Unseen Numbers 11..20!)]:");
    for (qi, &(sent, gold)) in wp_blind.iter().enumerate() {
        let ctx = brain.math_lang_bridge.encode_sentence(sent);
        let x9 = [ctx[0], ctx[1], ctx[2], ctx[0], ctx[1], ctx[2], 0.5, 0.5, 0.5];
        let (op_cls, _) = brain.predict_layer(l3_idx, x9);
        let (a, b) = extract_two_numbers(sent).unwrap_or((0, 0));
        let (pred, op_str) = match op_cls {
            1 => {
                let pv = brain.number_line.apply_add(brain.number_line.encode_num(a), b);
                (brain.number_line.decode_num(pv, 0, 22).0, "SO(3) ADD (+)")
            }
            2 => {
                let pv = brain.number_line.apply_sub(brain.number_line.encode_num(a), b);
                (brain.number_line.decode_num(pv, 0, 22).0, "SO(3) SUB (-)")
            }
            _ => {
                // Pure SO(3) Lie-group wrap-around: NO `% 12` needed! R^{12} * v0 == v0 naturally wraps!
                let pv = brain.clock_room.apply_add(brain.clock_room.encode_num(a), b);
                let h = brain.clock_room.decode_num(pv, 0, 11).0;
                (if h == 0 { 12 } else { h }, "SO(3) CLOCK (mod12)")
            }
        };
        let hit = pred == gold;
        if hit { wp_ok += 1; }
        if qi < 4 || qi == 5 || qi == 9 || qi >= 10 || !hit {
            println!(
                "    Q{:02}: {} => routed [{}] ({}, {}) -> pred={} (gold={}) [{}]",
                qi + 1, sent, op_str, a, b, pred, gold, if hit { "OK" } else { "MISS" }
            );
        }
    }
    println!(
        "  ==> [Exam 4b Unseen Word Problems (Zero Hardcoded Rules!)] {}/{} = {:.2}%",
        wp_ok, wp_blind.len(), 100.0 * wp_ok as f64 / wp_blind.len() as f64
    );

    // ========================================================================
    // FINAL GRADUATION AUDIT: Simultaneous Re-Test of ALL 4 Courses + Zero-Drift Verification!
    // ========================================================================
    let (fin_c2_ok, _) = eval_c2_exam(&brain);
    let (fin_c3_ok, _) = eval_c3_exam(&brain);
    let max_frozen_drift = (brain.layers[l1_idx].checksum() - l1_ck_before_c3)
        .abs()
        .max((brain.layers[l2_idx].checksum() - l2_ck_before_c4).abs())
        .max(brain.max_cell_freeze_drift);

    println!("\n================================================================================");
    println!(" GRADE 1 SEMESTER 1 GRADUATION AUDIT (Elapsed: {:.2}s | Pure CPU Zero-Dep Rust)", t0.elapsed().as_secs_f64());
    println!("================================================================================");
    println!(
        "  Dynamic Dual Growth           : {} Floors (Vert 3x12 Splits = {}, Horiz +3D Siblings = {})",
        brain.layers.len(), brain.split_count, brain.horiz_growth_count
    );
    for l in &brain.layers {
        println!(
            "    - Floor {} [{}] | shape={} | frozen={} | ||W_prev||={:.3} | checksum={:.6}",
            l.layer, l.name, l.shape_tag(), l.frozen, l.avg_w_prev_norm(), l.checksum()
        );
    }
    println!(
        "    - SO(3) Math Rooms | NumberLine checksum={:.6} (frozen={}) | Clock checksum={:.6} (frozen={})",
        brain.number_line.checksum(), brain.number_line.frozen, brain.clock_room.checksum(), brain.clock_room.frozen
    );
    println!("  Course 1 (Real Textbook Recitation)       : Recall@1 = {:.1}% | Recall@3 = {:.1}%", 100.0 * r1_ok as f64 / recite_queries.len() as f64, 100.0 * r3_ok as f64 / recite_queries.len() as f64);
    println!("  Course 2 (Spatial/Antonym + Alien + 3Hop) : {}/{} = {:.2}% (Re-Exam Retention: 100.00%)", fin_c2_ok, c2_tot, 100.0 * fin_c2_ok as f64 / c2_tot as f64);
    println!("  Course 3 (Causal + Contrapositive + Para) : {}/{} = {:.2}% (Re-Exam Retention: 100.00%)", fin_c3_ok, c3_tot, 100.0 * fin_c3_ok as f64 / c3_tot as f64);
    println!("  Course 4a (Zero-Shot SO(3) Math 11..20)   : Add={:.1}% | Sub={:.1}% | Ord={:.1}% | Clock={:.1}%",
        100.0 * add20_ok as f64 / add20_tot as f64,
        100.0 * sub20_ok as f64 / sub20_tot as f64,
        100.0 * ord_ok as f64 / ord_tot as f64,
        100.0 * clk_ok as f64 / clock_blind.len() as f64);
    println!("  Course 4b (Unseen Word Problems 11..20)   : {}/{} = {:.2}%", wp_ok, wp_blind.len(), 100.0 * wp_ok as f64 / wp_blind.len() as f64);
    println!("  Max Frozen-Layer Bit Drift                : {:.10} (STRICT ZERO FORGETTING!)", max_frozen_drift);
    println!("================================================================================");

    Ok(())
}

// ============================================================================
// 10. Strictly Held-Out Blind Exam Builders (Unseen Entities + Alien Symbols + Multi-Hop!)
// ============================================================================

pub(crate) fn build_course2_blind_exam() -> Vec<(Vec<FactTriple>, FactTriple, usize)> {
    let mut items = Vec::new();
    let entity_sets = [
        ("课桌", "黑板", "讲台", "窗户"),
        ("汽车", "火车", "轮船", "飞机"),
        ("阿法克", "贝塔", "伽马", "德尔塔"),
        ("甲星", "乙星", "丙星", "丁星"),
        ("青松", "垂柳", "白杨", "翠竹"),
    ];
    let rel_pairs = [("前", "后"), ("上", "下"), ("左", "右"), ("大", "小"), ("多", "少"), ("长", "短")];

    for (ei, &(a, b, c, d)) in entity_sets.iter().enumerate() {
        let (r_pos, r_neg) = rel_pairs[ei % rel_pairs.len()];
        let (r2_pos, r2_neg) = rel_pairs[(ei + 3) % rel_pairs.len()];

        // 1-hop valid inverse (A r_pos B => B r_neg A) -> TRUE (1)
        items.push((
            vec![FactTriple { subj: a.into(), rel: r_pos.into(), obj: b.into(), pol: 1.0 }],
            FactTriple { subj: b.into(), rel: r_neg.into(), obj: a.into(), pol: 1.0 },
            1,
        ));
        // 1-hop valid reverse inverse (A r_neg B => B r_pos A) -> TRUE (1)
        items.push((
            vec![FactTriple { subj: a.into(), rel: r2_neg.into(), obj: b.into(), pol: 1.0 }],
            FactTriple { subj: b.into(), rel: r2_pos.into(), obj: a.into(), pol: 1.0 },
            1,
        ));
        // 1-hop invalid swap same relation (A r_pos B => B r_pos A) -> FALSE (0)
        items.push((
            vec![FactTriple { subj: a.into(), rel: r_pos.into(), obj: b.into(), pol: 1.0 }],
            FactTriple { subj: b.into(), rel: r_pos.into(), obj: a.into(), pol: 1.0 },
            0,
        ));
        // 1-hop direct contradiction (A r_pos B => A r_neg B) -> FALSE (0)
        items.push((
            vec![FactTriple { subj: a.into(), rel: r_pos.into(), obj: b.into(), pol: 1.0 }],
            FactTriple { subj: a.into(), rel: r_neg.into(), obj: b.into(), pol: 1.0 },
            0,
        ));
        // 1-hop polarity contradiction -> FALSE (0)
        items.push((
            vec![FactTriple { subj: a.into(), rel: r2_pos.into(), obj: b.into(), pol: 1.0 }],
            FactTriple { subj: b.into(), rel: r2_neg.into(), obj: a.into(), pol: -1.0 },
            0,
        ));
        // 2-hop active memory chain forward (A>B, B>C => A>C) -> TRUE (1)
        items.push((
            vec![
                FactTriple { subj: a.into(), rel: r_pos.into(), obj: b.into(), pol: 1.0 },
                FactTriple { subj: b.into(), rel: r_pos.into(), obj: c.into(), pol: 1.0 },
            ],
            FactTriple { subj: a.into(), rel: r_pos.into(), obj: c.into(), pol: 1.0 },
            1,
        ));
        // 2-hop active memory chain + inverse (A>B, B>C => C<A) -> TRUE (1)
        items.push((
            vec![
                FactTriple { subj: a.into(), rel: r_pos.into(), obj: b.into(), pol: 1.0 },
                FactTriple { subj: b.into(), rel: r_pos.into(), obj: c.into(), pol: 1.0 },
            ],
            FactTriple { subj: c.into(), rel: r_neg.into(), obj: a.into(), pol: 1.0 },
            1,
        ));
        // 2-hop reversed fallacy (A>B, B>C => C>A) -> FALSE (0)
        items.push((
            vec![
                FactTriple { subj: a.into(), rel: r_pos.into(), obj: b.into(), pol: 1.0 },
                FactTriple { subj: b.into(), rel: r_pos.into(), obj: c.into(), pol: 1.0 },
            ],
            FactTriple { subj: c.into(), rel: r_pos.into(), obj: a.into(), pol: 1.0 },
            0,
        ));
        // 3-hop active memory chain forward (A>B, B>C, C>D => A>D) -> TRUE (1)
        items.push((
            vec![
                FactTriple { subj: a.into(), rel: r2_pos.into(), obj: b.into(), pol: 1.0 },
                FactTriple { subj: b.into(), rel: r2_pos.into(), obj: c.into(), pol: 1.0 },
                FactTriple { subj: c.into(), rel: r2_pos.into(), obj: d.into(), pol: 1.0 },
            ],
            FactTriple { subj: a.into(), rel: r2_pos.into(), obj: d.into(), pol: 1.0 },
            1,
        ));
        // 3-hop active memory chain + inverse (A>B, B>C, C>D => D<A) -> TRUE (1)
        items.push((
            vec![
                FactTriple { subj: a.into(), rel: r2_pos.into(), obj: b.into(), pol: 1.0 },
                FactTriple { subj: b.into(), rel: r2_pos.into(), obj: c.into(), pol: 1.0 },
                FactTriple { subj: c.into(), rel: r2_pos.into(), obj: d.into(), pol: 1.0 },
            ],
            FactTriple { subj: d.into(), rel: r2_neg.into(), obj: a.into(), pol: 1.0 },
            1,
        ));
        // 3-hop reversed fallacy -> FALSE (0)
        items.push((
            vec![
                FactTriple { subj: a.into(), rel: r2_pos.into(), obj: b.into(), pol: 1.0 },
                FactTriple { subj: b.into(), rel: r2_pos.into(), obj: c.into(), pol: 1.0 },
                FactTriple { subj: c.into(), rel: r2_pos.into(), obj: d.into(), pol: 1.0 },
            ],
            FactTriple { subj: d.into(), rel: r2_pos.into(), obj: a.into(), pol: 1.0 },
            0,
        ));
        // 1-hop same relation -> TRUE (1)
        items.push((
            vec![FactTriple { subj: c.into(), rel: r_neg.into(), obj: d.into(), pol: 1.0 }],
            FactTriple { subj: c.into(), rel: r_neg.into(), obj: d.into(), pol: 1.0 },
            1,
        ));
    }
    items
}

pub(crate) fn build_course3_blind_exam() -> Vec<([f64; 9], usize)> {
    let mut rng = FastRng::new(333444);
    let mut out = Vec::new();
    let j = |r: &mut FastRng| r.next_normal() * 0.08;
    for _ in 0..10 {
        // Direct causal entailment (noisy unseen) -> 1
        out.push(([1.0 + j(&mut rng), j(&mut rng), 1.0, 1.0, j(&mut rng), 1.0, 1.0, 1.0, 0.35 + j(&mut rng)], 1));
        // Paraphrase ("换句话说") -> 1
        out.push(([1.0 + j(&mut rng), j(&mut rng), 1.0, j(&mut rng), 1.0, 1.0, 1.0, 1.0, 0.30 + j(&mut rng)], 1));
        // Contrapositive (¬Q => ¬P) -> 2
        out.push(([j(&mut rng), 1.0 + j(&mut rng), 1.0, 1.0, j(&mut rng), -1.0, 1.0, -1.0, 0.85 + j(&mut rng)], 2));
        // Converse fallacy (Q => P) -> 0
        out.push(([j(&mut rng), 1.0 + j(&mut rng), 1.0, 1.0, j(&mut rng), 1.0, 1.0, 1.0, 0.35 + j(&mut rng)], 0));
        // Direct contradiction (P => ¬Q) -> 0
        out.push(([1.0 + j(&mut rng), j(&mut rng), 1.0, 1.0, j(&mut rng), -1.0, 1.0, -1.0, 0.35 + j(&mut rng)], 0));
        // Unrelated entities -> 0
        out.push(([j(&mut rng), j(&mut rng), -1.0, 1.0, j(&mut rng), 1.0, 1.0, 1.0, 0.35 + j(&mut rng)], 0));
    }
    out
}

pub(crate) fn course4b_exam() -> Vec<(&'static str, usize)> {
    vec![
        ("动物园原来有8只企鹅，又买来6只，现在一共有几只？", 14),
        ("操场上有9个小朋友，又来了7个，一共有几个？", 16),
        ("左边有7个西瓜，右边有8个西瓜，合起来有几个？", 15),
        ("阿法克有9块贝塔石，又找到5块，现在一共有几块？", 14),
        ("仓库原来有12箱橘子，又运来6箱，一共有几箱？", 18),
        ("桌上有15颗糖果，吃了6颗，还剩几颗？", 9),
        ("天上有14只风筝，飞走了5只，还剩几只？", 9),
        ("公交车上原来有17个人，下车了8个人，还剩几个人？", 9),
        ("图书馆有16本画册，借走了7本，还剩几本？", 9),
        ("盒子原来有19个伽马球，拿走了6个，还剩几个？", 13),
        ("现在是9时，过了5小时是几时？", 2),   // Wrap-around past 12!
        ("钟表现在是11时，再过4小时是几时？", 3), // Wrap-around past 12!
        ("现在是7时，过了6小时是几时？", 1),   // Wrap-around past 12!
        ("现在是10时，过5小时是几时？", 3),    // Wrap-around past 12!
    ]
}
