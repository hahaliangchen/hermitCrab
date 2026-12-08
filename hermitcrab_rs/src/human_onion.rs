//! HermitCrab Direction B: "First Learn to Speak Human (Memorize Raw Chinese), Then Understand Relations!"
//!
//! Developmental Two-Stage Native Paradigm (ZERO hardcoded Chinese dictionaries / stopwords / rules):
//!   1. Stage 0 (Verbatim Speech Memorization -> Unsupervised Character-LCS Frame Induction):
//!        Memorizes raw continuous Chinese sentences (NO spaces, NO external tokenizer!).
//!        Self-clusters sentences by character-level LCS overlap and automatically peels out
//!        invariant "human speech shells" (e.g., `所有的[X]都是[Y]`, `只要[X]，就会[Y]`,
//!        `[X]并不是[Y]`, `只有[X]，才能[Y]`, `除非[X]，否则不会[Y]`, `[X]和[Y]是一回事`)
//!        versus replaceable object-phrase slots `[X]`, `[Y]`!
//!   2. Stage 1..3 (Understand Meaning via Layered 3x9 Relation Spaces + Top 64x64 Mitosis Trigger):
//!        Learns each speech frame's 3D meaning vector (forward entailment vs negation vs REVERSED
//!        necessary condition vs SYMMETRIC equivalence!) purely through small-data Q&A interaction!
//!        Whenever mutating Top 64x64 causes >5% forgetting on previously mastered human speech laws,
//!        automatically rolls back, freezes the mastered 3x9 layer (0.0000000000 drift), and grows a new layer!
//!   3. Stage 4 (360-Item Strictly Held-Out Natural Chinese Blind Test + Natural-Language Speaking):
//!        Tests unseen real-world sentences, noisy/verbose chatter sentences, unseen synthetic phrases,
//!        inverted `只有…才能…`/`除非…否则不会…` traps, symmetric object-phrase substitution,
//!        mixed-pattern multi-hop memory search, AND generates human-readable Chinese explanations
//!        using its own memorized speech shells!

use crate::math3d::*;
use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

const TOP_DIM: usize = 64;
const N_CLASSES: usize = 4; // 0 = BLOCK/FALSE, 1 = VALID_POS (X->Y), 2 = VALID_NEG (X->~Y), 3 = VALID_REV_POS (Y->X)
const FORGET_THRESHOLD: f64 = 0.05;

// ============================================================================
// 1. Small 3D Linear Algebra & Gated Helpers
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
fn softmax4(logits: [f64; N_CLASSES]) -> [f64; N_CLASSES] {
    let m = logits[0].max(logits[1]).max(logits[2]).max(logits[3]);
    let mut e = [0.0; N_CLASSES];
    let mut s = 0.0;
    for c in 0..N_CLASSES {
        e[c] = (logits[c] - m).exp();
        s += e[c];
    }
    for c in 0..N_CLASSES {
        e[c] /= s;
    }
    e
}

#[inline]
fn argmax4(v: [f64; N_CLASSES]) -> usize {
    let mut best = 0;
    for c in 1..N_CLASSES {
        if v[c] > v[best] {
            best = c;
        }
    }
    best
}

#[inline]
fn unit9(x: [f64; 9]) -> [f64; 9] {
    let mut s = 0.0;
    for v in x {
        s += v * v;
    }
    let n = s.sqrt();
    if n <= 1e-12 {
        return [0.0; 9];
    }
    let mut out = [0.0; 9];
    for i in 0..9 {
        out[i] = x[i] / n;
    }
    out
}

#[inline]
fn dot9(a: [f64; 9], b: [f64; 9]) -> f64 {
    let mut s = 0.0;
    for i in 0..9 {
        s += a[i] * b[i];
    }
    s
}

// ============================================================================
// 2. Unsupervised Character-LCS Human Speech Memorization & Frame Discovery
//    (ZERO hardcoded Chinese keywords, ZERO stopwords, ZERO external tokenizer!)
// ============================================================================

fn strip_end_punct(s: &str) -> String {
    s.trim()
        .trim_end_matches(|c| matches!(c, '。' | '！' | '？' | '.' | '!' | '?' | '；' | ';'))
        .to_string()
}

/// Exact Longest Common Subsequence (LCS) over Unicode scalar values (chars).
fn char_lcs(a: &[char], b: &[char]) -> Vec<char> {
    let n = a.len();
    let m = b.len();
    let mut dp = vec![vec![0u16; m + 1]; n + 1];
    for i in 0..n {
        for j in 0..m {
            dp[i + 1][j + 1] = if a[i] == b[j] {
                dp[i][j] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut out = Vec::with_capacity(dp[n][m] as usize);
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        if a[i - 1] == b[j - 1] {
            out.push(a[i - 1]);
            i -= 1;
            j -= 1;
        } else if dp[i - 1][j] >= dp[i][j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    out.reverse();
    out
}

/// Extract contiguous invariant anchor chunks given a sentence and its common subsequence.
fn split_into_contiguous_anchors(sent: &[char], common: &[char]) -> (Vec<String>, bool, bool) {
    // Match `common` greedily onto `sent` to find which characters are contiguous anchors vs separated by variable slots!
    let mut pos = Vec::with_capacity(common.len());
    let mut si = 0usize;
    for &ch in common {
        while si < sent.len() && sent[si] != ch {
            si += 1;
        }
        if si < sent.len() {
            pos.push(si);
            si += 1;
        }
    }
    if pos.is_empty() {
        return (Vec::new(), false, false);
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    cur.push(sent[pos[0]]);
    for k in 1..pos.len() {
        if pos[k] == pos[k - 1] + 1 {
            cur.push(sent[pos[k]]);
        } else {
            chunks.push(cur);
            cur = String::new();
            cur.push(sent[pos[k]]);
        }
    }
    chunks.push(cur);

    // Further split any chunk at pure punctuation boundaries (e.g. `，就会` -> `就会`) so noisy adverbs
    // inserted after a comma (like `，往往就会`) still cleanly match the verbal anchor!
    let mut clean_chunks = Vec::new();
    for ch in chunks {
        for part in ch.split(|c| matches!(c, '，' | ',' | '、')) {
            let t = part.trim();
            if !t.is_empty() {
                clean_chunks.push(t.to_string());
            }
        }
    }
    let starts_with_slot = pos[0] > 0;
    let ends_with_slot = *pos.last().unwrap() + 1 < sent.len();
    (clean_chunks, starts_with_slot, ends_with_slot)
}

#[derive(Clone, Debug)]
pub struct SpeechFrame {
    pub frame_id: usize,
    /// Ordered invariant character anchors auto-peeled from memorized sentences!
    pub anchors: Vec<String>,
    pub starts_with_slot: bool,
    pub ends_with_slot: bool,
    /// Example memorized human sentences that gave birth to this frame (for verbatim recall & speaking!)
    pub examples: Vec<String>,
    /// Learnable 3D semantic meaning vector on S^2 (randomly initialized — learns direction/polarity/symmetry!)
    pub vec3: [f64; 3],
    pub frozen_vec: bool,
}

impl SpeechFrame {
    pub fn display_pattern(&self) -> String {
        if self.anchors.is_empty() {
            return "[X] ? [Y]".to_string();
        }
        if self.starts_with_slot && self.anchors.len() == 1 {
            format!("[X] {} [Y]", self.anchors[0])
        } else if self.starts_with_slot && self.anchors.len() >= 2 {
            format!("[X] {} [Y] {}", self.anchors[0], self.anchors[1])
        } else if !self.starts_with_slot && self.anchors.len() >= 2 {
            format!("{} [X] {} [Y]", self.anchors[0], self.anchors[1])
        } else {
            format!("{} [X] [Y]", self.anchors[0])
        }
    }

    /// Speak human Chinese! Fill this memorized speech frame with two inferred phrases!
    pub fn speak(&self, x: &str, y: &str) -> String {
        if self.starts_with_slot && self.anchors.len() == 1 {
            format!("{}{}{}。", x, self.anchors[0], y)
        } else if self.starts_with_slot && self.anchors.len() >= 2 {
            format!("{}{}{}{}。", x, self.anchors[0], y, self.anchors[1])
        } else if !self.starts_with_slot && self.anchors.len() >= 2 {
            // Check whether memorized examples had a comma before anchor[1]
            let has_comma = self.examples.first().map(|e| e.contains('，')).unwrap_or(false);
            if has_comma {
                format!("{}{}，{}{}。", self.anchors[0], x, self.anchors[1], y)
            } else {
                format!("{}{}{}{}。", self.anchors[0], x, self.anchors[1], y)
            }
        } else {
            format!("{}{}{}。", self.anchors.first().cloned().unwrap_or_default(), x, y)
        }
    }

    /// Try matching this speech frame against a raw (possibly noisy/verbose!) Chinese sentence.
    /// Returns `(match_score, left_slot_phrase, right_slot_phrase)` if matched.
    pub fn try_parse(&self, raw_sent: &str) -> Option<(usize, String, String)> {
        let s = strip_end_punct(raw_sent);
        if self.anchors.is_empty() {
            return None;
        }
        // Locate all anchors in order
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(self.anchors.len());
        let mut cursor = 0usize;
        let mut total_anchor_chars = 0usize;
        for a in &self.anchors {
            let pos = s[cursor..].find(a.as_str())?;
            let abs_start = cursor + pos;
            let abs_end = abs_start + a.len();
            spans.push((abs_start, abs_end));
            cursor = abs_end;
            total_anchor_chars += a.chars().count();
        }

        let (raw_x, raw_y) = if !self.starts_with_slot && spans.len() >= 2 {
            // Pattern like: `只要 [X] ， 就会 [Y]` or `所有的 [X] 都是 [Y]`
            // Anything before spans[0].0 (like `其实据观察，`) is automatically peeled off!
            let x_slice = &s[spans[0].1..spans[1].0];
            // If a comma separates X from intervening filler before anchor[1] (e.g. `持续熬夜，往往`), keep the clause before comma!
            let x_clean = x_slice.split('，').next().unwrap_or(x_slice).trim();
            let y_clean = s[spans[1].1..].trim();
            (x_clean.to_string(), y_clean.to_string())
        } else if self.starts_with_slot && spans.len() == 1 {
            // Pattern like: `[X] 并不是 [Y]`
            // If chatter precedes a comma (e.g. `实际上，鲸鱼根本并不是鱼类`), take the last comma-clause before anchor[0]!
            let left_part = &s[..spans[0].0];
            let x_clean = left_part.rsplit('，').next().unwrap_or(left_part).trim();
            let y_clean = s[spans[0].1..].trim();
            (x_clean.to_string(), y_clean.to_string())
        } else if self.starts_with_slot && spans.len() >= 2 {
            // Pattern like: `[X] 和 [Y] 是一回事`
            let left_part = &s[..spans[0].0];
            let x_clean = left_part.rsplit('，').next().unwrap_or(left_part).trim();
            let y_clean = s[spans[0].1..spans[1].0].trim();
            (x_clean.to_string(), y_clean.to_string())
        } else {
            return None;
        };

        if raw_x.is_empty() || raw_y.is_empty() {
            return None;
        }
        // Score favors frames covering MORE invariant anchor characters (prevents shorter frame stealing longer one!)
        Some((total_anchor_chars * 10 + spans.len(), raw_x, raw_y))
    }
}

/// Soft entity/phrase matching (ZERO hardcoded stopwords!):
/// Handles both exact unseen synthetic phrases ("咕噜兽" == "咕噜兽") AND noisy modified Chinese phrases
/// ("持续熬夜" vs "长期持续熬夜" or "鲸鱼" vs "鲸鱼其实").
pub fn phrases_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let la = ac.len();
    let lb = bc.len();
    if la < 2 || lb < 2 {
        return false;
    }
    // Contiguous substring containment (e.g. `农田积水` inside `迅速农田积水` or `鲸鱼` inside `鲸鱼根本`)
    let (shorter, longer, s_len, l_len) = if la <= lb {
        (a, b, la, lb)
    } else {
        (b, a, lb, la)
    };
    if longer.contains(shorter) && (s_len as f64) / (l_len as f64) >= 0.45 {
        return true;
    }
    // Character-LCS overlap >= 0.72 for minor noisy insertions inside a phrase (e.g. `免疫力下降` vs `免疫力迅速下降`)
    let lcs_len = char_lcs(&ac, &bc).len();
    let recall_short = (lcs_len as f64) / (s_len as f64);
    let jaccard = (lcs_len as f64) / ((la + lb - lcs_len) as f64);
    recall_short >= 0.99 && jaccard >= 0.50
}

// ============================================================================
// 3. RelationSpace3x9 (5 dedicated 3x3 matrices) + TopBuffer64x64 + FrozenOnionLayer
// ============================================================================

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
    pub w_head: [[f64; 3]; N_CLASSES],
    pub b_head: [f64; N_CLASSES],
}

#[derive(Clone)]
struct Rel3x9Grad {
    w_l: [[f64; 3]; 3],
    w_m: [[f64; 3]; 3],
    w_r: [[f64; 3]; 3],
    w_t: [[f64; 3]; 3],
    w_o: [[f64; 3]; 3],
    bias: [f64; 3],
    w_head: [[f64; 3]; N_CLASSES],
    b_head: [f64; N_CLASSES],
}

struct Rel3x9Cache {
    x_l: [f64; 3],
    x_m: [f64; 3],
    x_r: [f64; 3],
    g_l: f64,
    dg_l: [f64; 3],
    g_m: f64,
    dg_m: [f64; 3],
    g_r: f64,
    dg_r: [f64; 3],
    wl_xl: [f64; 3],
    wm_xm: [f64; 3],
    wr_xr: [f64; 3],
    h: [f64; 3],
    u: [f64; 3],
    y: [f64; 3],
}

impl Rel3x9Grad {
    fn zero() -> Self {
        Self {
            w_l: [[0.0; 3]; 3],
            w_m: [[0.0; 3]; 3],
            w_r: [[0.0; 3]; 3],
            w_t: [[0.0; 3]; 3],
            w_o: [[0.0; 3]; 3],
            bias: [0.0; 3],
            w_head: [[0.0; 3]; N_CLASSES],
            b_head: [0.0; N_CLASSES],
        }
    }
}

impl RelationSpace3x9 {
    pub fn new(layer: u8, name: String, rng: &mut FastRng) -> Self {
        let mut w_head = [[0.0; 3]; N_CLASSES];
        for c in 0..N_CLASSES {
            for r in 0..3 {
                w_head[c][r] = rng.next_normal() * 0.3;
            }
        }
        Self {
            layer,
            frozen: false,
            name,
            w_l: rand_mat3(rng, 0.5, 0.35),
            w_m: rand_mat3(rng, 0.5, 0.35),
            w_r: rand_mat3(rng, 0.5, 0.35),
            w_t: rand_mat3(rng, 0.8, 0.25),
            w_o: rand_mat3(rng, 0.8, 0.25),
            bias: [0.0; 3],
            w_head,
            b_head: [0.0; N_CLASSES],
        }
    }

    fn forward(&self, x9: [f64; 9]) -> (Rel3x9Cache, [f64; 3], [f64; N_CLASSES]) {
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
        let wo_u = mat3x3_mul_vec3(&self.w_o, u);
        let y = [wo_u[0].tanh(), wo_u[1].tanh(), wo_u[2].tanh()];

        let mut logits = self.b_head;
        for c in 0..N_CLASSES {
            logits[c] += dot3(self.w_head[c], y);
        }
        (
            Rel3x9Cache {
                x_l, x_m, x_r, g_l, dg_l, g_m, dg_m, g_r, dg_r, wl_xl, wm_xm, wr_xr, h, u, y,
            },
            y,
            logits,
        )
    }

    fn backward(
        &self,
        cache: &Rel3x9Cache,
        g_y_ext: [f64; 3],
        g_logits: [f64; N_CLASSES],
        grad: &mut Rel3x9Grad,
    ) -> [f64; 9] {
        let mut g_y = g_y_ext;
        for c in 0..N_CLASSES {
            grad.b_head[c] += g_logits[c];
            for r in 0..3 {
                grad.w_head[c][r] += g_logits[c] * cache.y[r];
                g_y[r] += g_logits[c] * self.w_head[c][r];
            }
        }
        let g_wou = [
            g_y[0] * (1.0 - cache.y[0] * cache.y[0]),
            g_y[1] * (1.0 - cache.y[1] * cache.y[1]),
            g_y[2] * (1.0 - cache.y[2] * cache.y[2]),
        ];
        for r in 0..3 {
            for c in 0..3 {
                grad.w_o[r][c] += g_wou[r] * cache.u[c];
            }
        }
        let g_u = mat3t_mul_vec3(&self.w_o, g_wou);
        for r in 0..3 {
            for c in 0..3 {
                grad.w_t[r][c] += g_u[r] * cache.h[c];
            }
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
        let dgl_s = dot3(g_z, cache.wl_xl);
        let dgm_s = dot3(g_z, cache.wm_xm);
        let dgr_s = dot3(g_z, cache.wr_xr);

        let gx_l = add3(scale3(mat3t_mul_vec3(&self.w_l, g_z), cache.g_l), scale3(cache.dg_l, dgl_s));
        let gx_m = add3(scale3(mat3t_mul_vec3(&self.w_m, g_z), cache.g_m), scale3(cache.dg_m, dgm_s));
        let gx_r = add3(scale3(mat3t_mul_vec3(&self.w_r, g_z), cache.g_r), scale3(cache.dg_r, dgr_s));
        [gx_l[0], gx_l[1], gx_l[2], gx_m[0], gx_m[1], gx_m[2], gx_r[0], gx_r[1], gx_r[2]]
    }

    fn apply_sgd(&mut self, g: &Rel3x9Grad, lr: f64, wd: f64) {
        if self.frozen {
            return;
        }
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-4.0, 4.0);
            if decay {
                *p *= 1.0 - lr * wd;
            }
            *p = (*p - lr * gg).clamp(-5.0, 5.0);
        };
        for r in 0..3 {
            upd(&mut self.bias[r], g.bias[r], false);
            for c in 0..3 {
                upd(&mut self.w_l[r][c], g.w_l[r][c], true);
                upd(&mut self.w_m[r][c], g.w_m[r][c], true);
                upd(&mut self.w_r[r][c], g.w_r[r][c], true);
                upd(&mut self.w_t[r][c], g.w_t[r][c], true);
                upd(&mut self.w_o[r][c], g.w_o[r][c], true);
            }
        }
        for c in 0..N_CLASSES {
            upd(&mut self.b_head[c], g.b_head[c], false);
            for r in 0..3 {
                upd(&mut self.w_head[c][r], g.w_head[c][r], true);
            }
        }
    }

    fn snapshot_flat(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(64);
        for m in [&self.w_l, &self.w_m, &self.w_r, &self.w_t, &self.w_o] {
            for r in 0..3 {
                for c in 0..3 {
                    v.push(m[r][c]);
                }
            }
        }
        v.extend_from_slice(&self.bias);
        for c in 0..N_CLASSES {
            v.extend_from_slice(&self.w_head[c]);
        }
        v.extend_from_slice(&self.b_head);
        v
    }
}

#[derive(Clone)]
pub struct TopBuffer64x64 {
    pub w_in: Vec<[f64; 12]>,
    pub b_in: [f64; TOP_DIM],
    pub w_top: Vec<[f64; TOP_DIM]>,
    pub b_top: [f64; TOP_DIM],
    pub w_out: [[f64; TOP_DIM]; N_CLASSES],
    pub b_out: [f64; N_CLASSES],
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
    w_out: [[f64; TOP_DIM]; N_CLASSES],
    b_out: [f64; N_CLASSES],
}

impl Top64Grad {
    fn zero() -> Self {
        Self {
            w_in: vec![[0.0; 12]; TOP_DIM],
            b_in: [0.0; TOP_DIM],
            w_top: vec![[0.0; TOP_DIM]; TOP_DIM],
            b_top: [0.0; TOP_DIM],
            w_out: [[0.0; TOP_DIM]; N_CLASSES],
            b_out: [0.0; N_CLASSES],
        }
    }
}

impl TopBuffer64x64 {
    pub fn new(rng: &mut FastRng) -> Self {
        let s_in = 1.0 / (12.0_f64).sqrt();
        let s_top = 1.0 / (TOP_DIM as f64).sqrt();
        let mut w_in = vec![[0.0; 12]; TOP_DIM];
        for i in 0..TOP_DIM {
            for j in 0..12 {
                w_in[i][j] = rng.next_normal() * s_in;
            }
        }
        let mut w_top = vec![[0.0; TOP_DIM]; TOP_DIM];
        for i in 0..TOP_DIM {
            for j in 0..TOP_DIM {
                w_top[i][j] = rng.next_normal() * s_top * 0.65;
            }
            w_top[i][i] += 0.35;
        }
        let mut w_out = [[0.0; TOP_DIM]; N_CLASSES];
        for c in 0..N_CLASSES {
            for j in 0..TOP_DIM {
                w_out[c][j] = rng.next_normal() * s_top;
            }
        }
        Self {
            w_in,
            b_in: [0.0; TOP_DIM],
            w_top,
            b_top: [0.0; TOP_DIM],
            w_out,
            b_out: [0.0; N_CLASSES],
        }
    }

    fn forward(&self, x9: [f64; 9], y3: [f64; 3]) -> (Top64Cache, [f64; N_CLASSES]) {
        let x12 = [
            x9[0], x9[1], x9[2], x9[3], x9[4], x9[5], x9[6], x9[7], x9[8], y3[0], y3[1], y3[2],
        ];
        let mut h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_in[i];
            for j in 0..12 {
                s += self.w_in[i][j] * x12[j];
            }
            h1[i] = s.tanh();
        }
        let mut h2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_top[i];
            for j in 0..TOP_DIM {
                s += self.w_top[i][j] * h1[j];
            }
            h2[i] = s.tanh();
        }
        let mut logits = self.b_out;
        for c in 0..N_CLASSES {
            let mut s = 0.0;
            for j in 0..TOP_DIM {
                s += self.w_out[c][j] * h2[j];
            }
            logits[c] += s;
        }
        (Top64Cache { x12, h1, h2 }, logits)
    }

    fn backward(&self, cache: &Top64Cache, g_logits: [f64; N_CLASSES], grad: &mut Top64Grad) -> ([f64; 9], [f64; 3]) {
        let mut g_h2 = [0.0; TOP_DIM];
        for c in 0..N_CLASSES {
            grad.b_out[c] += g_logits[c];
            for j in 0..TOP_DIM {
                grad.w_out[c][j] += g_logits[c] * cache.h2[j];
                g_h2[j] += g_logits[c] * self.w_out[c][j];
            }
        }
        let mut g_z2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            g_z2[i] = g_h2[i] * (1.0 - cache.h2[i] * cache.h2[i]);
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
            if decay {
                *p *= 1.0 - lr * wd;
            }
            *p = (*p - lr * gg).clamp(-5.0, 5.0);
        };
        for i in 0..TOP_DIM {
            upd(&mut self.b_in[i], g.b_in[i], false);
            upd(&mut self.b_top[i], g.b_top[i], false);
            for j in 0..12 {
                upd(&mut self.w_in[i][j], g.w_in[i][j], true);
            }
            for j in 0..TOP_DIM {
                upd(&mut self.w_top[i][j], g.w_top[i][j], true);
            }
        }
        for c in 0..N_CLASSES {
            upd(&mut self.b_out[c], g.b_out[c], false);
            for j in 0..TOP_DIM {
                upd(&mut self.w_out[c][j], g.w_out[c][j], true);
            }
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
                let relu2 = s * s;
                if relu2 > best {
                    best = relu2;
                }
            }
        }
        best
    }

    pub fn predict_logits(&self, x9: [f64; 9]) -> ([f64; 3], [f64; N_CLASSES]) {
        let (_, y3, l_3x9) = self.space.forward(x9);
        let (_, l_top) = self.frozen_top.forward(x9, y3);
        let mut merged = [0.0; N_CLASSES];
        for c in 0..N_CLASSES {
            merged[c] = 0.5 * l_3x9[c] + 0.5 * l_top[c];
        }
        (y3, merged)
    }

    pub fn max_weight_drift(&self) -> f64 {
        let cur = self.space.snapshot_flat();
        let mut md = 0.0_f64;
        for (a, b) in cur.iter().zip(self.audit_snapshot.iter()) {
            let d = (a - b).abs();
            if d > md {
                md = d;
            }
        }
        md
    }
}

// ============================================================================
// 4. Full Human-Speech Onion Brain
// ============================================================================

#[derive(Clone)]
pub struct ParsedHumanSentence {
    pub frame_id: usize,
    pub left: String,
    pub right: String,
    pub raw: String,
}

#[derive(Clone)]
struct LiveSnapshot {
    active_3x9: RelationSpace3x9,
    top_64: TopBuffer64x64,
    frame_vecs: Vec<[f64; 3]>,
}

#[derive(Clone)]
pub struct MasteryProbe {
    pub x9: [f64; 9],
    pub target_class: usize,
}

pub struct HumanOnionBrain {
    /// Raw verbatim memorized human sentences (Stage 0: "先死记硬背人话"!)
    pub memorized_sentences: Vec<String>,
    /// Auto-discovered human speech frames (peeled out via pure character-LCS, ZERO hardcoding!)
    pub frames: Vec<SpeechFrame>,
    pub frozen_layers: Vec<FrozenOnionLayer>,
    pub active_3x9: RelationSpace3x9,
    pub top_64: TopBuffer64x64,
    pub mastery_probes: Vec<MasteryProbe>,
    pub rng: FastRng,
}

impl HumanOnionBrain {
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let active_3x9 = RelationSpace3x9::new(1, "Live-L1".to_string(), &mut rng);
        let top_64 = TopBuffer64x64::new(&mut rng);
        Self {
            memorized_sentences: Vec::new(),
            frames: Vec::new(),
            frozen_layers: Vec::new(),
            active_3x9,
            top_64,
            mastery_probes: Vec::new(),
            rng,
        }
    }

    /// Stage 0: Memorize raw continuous Chinese sentences verbatim, self-cluster via character-LCS,
    /// and peel out invariant human-speech frames with ZERO dictionary/keyword hardcoding!
    pub fn memorize_and_induce_frames(&mut self, raw_sents: &[&str]) -> Vec<usize> {
        let clean: Vec<String> = raw_sents.iter().map(|s| strip_end_punct(s)).collect();
        for s in &clean {
            self.memorized_sentences.push(s.clone());
        }

        // Greedy self-clustering by pairwise character-LCS >= 3 characters!
        let mut clusters: Vec<Vec<Vec<char>>> = Vec::new();
        let mut cluster_raws: Vec<Vec<String>> = Vec::new();
        for s in &clean {
            let chars: Vec<char> = s.chars().collect();
            let mut best_ci: Option<(usize, usize)> = None;
            for (ci, members) in clusters.iter().enumerate() {
                // Compute LCS with cluster's current consensus subsequence
                let mut common = members[0].clone();
                for m in members.iter().skip(1) {
                    common = char_lcs(&common, m);
                }
                let next_common = char_lcs(&common, &chars);
                // Must keep at least 3 invariant characters across the cluster (and >= 2 contiguous chars)
                let (anchors, _, _) = split_into_contiguous_anchors(&chars, &next_common);
                let max_anchor_len = anchors.iter().map(|a| a.chars().count()).max().unwrap_or(0);
                let tot_anchor_len: usize = anchors.iter().map(|a| a.chars().count()).sum();
                if tot_anchor_len >= 3 && max_anchor_len >= 2 && anchors.len() <= 2 {
                    if best_ci.map(|(_, bl)| tot_anchor_len > bl).unwrap_or(true) {
                        best_ci = Some((ci, tot_anchor_len));
                    }
                }
            }
            if let Some((ci, _)) = best_ci {
                clusters[ci].push(chars);
                cluster_raws[ci].push(s.clone());
            } else {
                clusters.push(vec![chars]);
                cluster_raws.push(vec![s.clone()]);
            }
        }

        let mut new_frame_ids = Vec::new();
        for (ci, members) in clusters.iter().enumerate() {
            if members.len() < 3 {
                continue; // Need >= 3 distinct memorized examples before crystallizing a speech shell!
            }
            let mut common = members[0].clone();
            for m in members.iter().skip(1) {
                common = char_lcs(&common, m);
            }
            let (anchors, starts_with_slot, ends_with_slot) = split_into_contiguous_anchors(&members[0], &common);
            if anchors.is_empty() {
                continue;
            }
            // Skip if an identical frame already exists
            if self.frames.iter().any(|f| f.anchors == anchors && f.starts_with_slot == starts_with_slot) {
                continue;
            }
            let fid = self.frames.len();
            let v = unit3([self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()]);
            self.frames.push(SpeechFrame {
                frame_id: fid,
                anchors,
                starts_with_slot,
                ends_with_slot,
                examples: cluster_raws[ci].clone(),
                vec3: v,
                frozen_vec: false,
            });
            new_frame_ids.push(fid);
        }
        new_frame_ids
    }

    /// Parse any raw (possibly noisy/verbose!) Chinese sentence using ONLY the auto-induced speech frames.
    pub fn parse_human(&self, raw_sent: &str) -> Option<ParsedHumanSentence> {
        let mut best: Option<(usize, usize, String, String)> = None;
        for f in &self.frames {
            if let Some((sc, lx, ry)) = f.try_parse(raw_sent) {
                if best.as_ref().map(|b| sc > b.0).unwrap_or(true) {
                    best = Some((sc, f.frame_id, lx, ry));
                }
            }
        }
        best.map(|(_, fid, left, right)| ParsedHumanSentence {
            frame_id: fid,
            left,
            right,
            raw: strip_end_punct(raw_sent),
        })
    }

    /// Encode direct comparison between a Fact sentence and a Query sentence into 9D.
    /// Completely invariant to object-phrase wording -> works on noisy phrases AND unseen synthetic words!
    pub fn build_direct_9d(&self, fact: &ParsedHumanSentence, query: &ParsedHumanSentence) -> [f64; 9] {
        let fv = unit3(self.frames[fact.frame_id].vec3);
        let qv = unit3(self.frames[query.frame_id].vec3);
        let fwd = (if phrases_match(&fact.left, &query.left) { 1.0 } else { 0.0 })
            + (if phrases_match(&fact.right, &query.right) { 1.0 } else { 0.0 })
            - 1.0; // +1 if exact forward match
        let rev = (if phrases_match(&fact.left, &query.right) { 1.0 } else { 0.0 })
            + (if phrases_match(&fact.right, &query.left) { 1.0 } else { 0.0 })
            - 1.0; // +1 if swapped match (critical for `只有X才能Y` & `X和Y是一回事`!)
        let rel_cos = dot3(fv, qv);
        [
            fv[0], fv[1], fv[2],
            fwd, rev, rel_cos,
            qv[0], qv[1], qv[2],
        ]
    }

    /// Encode two-fact composition `(a, fv1, b)` + `(c, fv2, d)` into 9D composition space!
    pub fn build_compose_9d(
        &self,
        a: &str, fv1: [f64; 3], b: &str,
        c: &str, fv2: [f64; 3], d: &str,
    ) -> [f64; 9] {
        let tail_head = (if phrases_match(b, c) { 1.0 } else { 0.0 })
            - (if phrases_match(a, d) { 1.0 } else { 0.0 });
        let same_side = (if phrases_match(b, d) { 1.0 } else { 0.0 })
            - (if phrases_match(a, c) { 1.0 } else { 0.0 });
        let pol_dot = dot3(fv1, fv2);
        [
            fv1[0], fv1[1], fv1[2],
            tail_head * 1.5, same_side * 1.5, pol_dot * 0.5,
            fv2[0], fv2[1], fv2[2],
        ]
    }

    fn forward_live(&self, x9: [f64; 9]) -> (Rel3x9Cache, Top64Cache, [f64; 3], [f64; N_CLASSES]) {
        let (rc, y3, l_3x9) = self.active_3x9.forward(x9);
        let (tc, l_top) = self.top_64.forward(x9, y3);
        let mut logits = [0.0; N_CLASSES];
        for c in 0..N_CLASSES {
            logits[c] = 0.5 * l_3x9[c] + 0.5 * l_top[c];
        }
        (rc, tc, y3, logits)
    }

    fn predict_live_only(&self, x9: [f64; 9]) -> usize {
        let (_, _, _, logits) = self.forward_live(x9);
        argmax4(logits)
    }

    pub fn predict_onion(&self, x9: [f64; 9]) -> (usize, [f64; 3], String) {
        let mut best_layer: Option<(usize, f64)> = None;
        for (idx, fl) in self.frozen_layers.iter().enumerate() {
            let aff = fl.routing_affinity(x9);
            if aff > 0.25 && best_layer.map(|(_, ba)| aff > ba).unwrap_or(true) {
                best_layer = Some((idx, aff));
            }
        }
        if let Some((idx, _)) = best_layer {
            let fl = &self.frozen_layers[idx];
            let (y3, logits) = fl.predict_logits(x9);
            return (argmax4(logits), y3, format!("Frozen-L{}({})", fl.layer_id, fl.name));
        }
        let (_, _, y3, logits) = self.forward_live(x9);
        (argmax4(logits), y3, format!("Live-Top64(L{})", self.active_3x9.layer))
    }

    fn train_step_live(&mut self, x9: [f64; 9], target: usize, lr_3x9: f64, lr_top: f64) -> f64 {
        let (rc, tc, _, logits) = self.forward_live(x9);
        let probs = softmax4(logits);
        let loss = -(probs[target].max(1e-9)).ln();
        if loss < 0.04 {
            return loss;
        }
        let mut gl = [0.0; N_CLASSES];
        for c in 0..N_CLASSES {
            gl[c] = 0.5 * (probs[c] - if c == target { 1.0 } else { 0.0 });
        }
        let mut g_top = Top64Grad::zero();
        let (_, gy3) = self.top_64.backward(&tc, gl, &mut g_top);
        let mut g_rel = Rel3x9Grad::zero();
        let _ = self.active_3x9.backward(&rc, gy3, gl, &mut g_rel);
        self.active_3x9.apply_sgd(&g_rel, lr_3x9, 1e-4);
        self.top_64.apply_sgd(&g_top, lr_top, 1e-4);
        loss
    }

    /// Learn relative 3D meaning alignment between two speech frames from interactive teaching feedback!
    /// target_cos: +1.0 (same meaning), -1.0 (negated meaning), 0.0 (orthogonal distinct logical family!).
    pub fn align_frame_meaning(&mut self, fid_ref: usize, fid_target: usize, target_cos: f64, lr: f64) {
        if self.frames[fid_target].frozen_vec {
            return;
        }
        let r = unit3(self.frames[fid_ref].vec3);
        let v = unit3(self.frames[fid_target].vec3);
        let cur = dot3(r, v);
        let err = target_cos - cur;
        if err.abs() < 0.015 {
            return;
        }
        // Push v along r toward target_cos on S^2!
        let next = unit3([
            v[0] + lr * err * r[0],
            v[1] + lr * err * r[1],
            v[2] + lr * err * r[2],
        ]);
        if norm3(next) > 0.5 {
            self.frames[fid_target].vec3 = next;
        }
    }

    fn take_live_snapshot(&self) -> LiveSnapshot {
        LiveSnapshot {
            active_3x9: self.active_3x9.clone(),
            top_64: self.top_64.clone(),
            frame_vecs: self.frames.iter().map(|f| f.vec3).collect(),
        }
    }

    fn restore_live_snapshot(&mut self, snap: LiveSnapshot) {
        self.active_3x9 = snap.active_3x9;
        self.top_64 = snap.top_64;
        for (i, v) in snap.frame_vecs.into_iter().enumerate() {
            if i < self.frames.len() {
                self.frames[i].vec3 = v;
            }
        }
    }

    fn eval_probes_live(&self, probes: &[MasteryProbe]) -> f64 {
        if probes.is_empty() {
            return 1.0;
        }
        let ok = probes.iter().filter(|p| self.predict_live_only(p.x9) == p.target_class).count();
        (ok as f64) / (probes.len() as f64)
    }

    pub fn eval_probes_onion(&self, probes: &[MasteryProbe]) -> f64 {
        if probes.is_empty() {
            return 1.0;
        }
        let ok = probes.iter().filter(|p| self.predict_onion(p.x9).0 == p.target_class).count();
        (ok as f64) / (probes.len() as f64)
    }

    /// Top 64x64 Forgetting-Rate Mitosis Trigger:
    /// Mutate Top 64x64 -> Measure old live probes forgetting -> If >5%, Rollback & Freeze 3x9 Layer -> Grow Layer!
    pub fn learn_level_with_mitosis(
        &mut self,
        level_name: &str,
        train_samples: &[([f64; 9], usize)],
        new_probes: Vec<MasteryProbe>,
        max_rounds: usize,
    ) -> (bool, f64, f64) {
        let live_old_probes: Vec<MasteryProbe> = self
            .mastery_probes
            .iter()
            .filter(|p| self.frozen_layers.iter().all(|fl| fl.routing_affinity(p.x9) <= 0.25))
            .cloned()
            .collect();

        let snap = self.take_live_snapshot();
        let before_acc = self.eval_probes_live(&live_old_probes);

        for _ in 0..max_rounds {
            let mut all_ok = true;
            for &(x9, tgt) in train_samples {
                if self.predict_live_only(x9) != tgt {
                    all_ok = false;
                }
                self.train_step_live(x9, tgt, 0.085, 0.05);
            }
            if all_ok {
                break;
            }
        }

        let after_acc = self.eval_probes_live(&live_old_probes);
        let forgetting = (before_acc - after_acc).max(0.0);

        if !live_old_probes.is_empty() && forgetting > FORGET_THRESHOLD {
            println!(
                "  [MITOSIS TRIGGERED @ {}] Mutating Top 64x64 caused {:.2}% forgetting ({:.1}% -> {:.1}% > {:.1}% thresh)! Rolling back & freezing Layer {} -> Growing Layer {}!",
                level_name,
                forgetting * 100.0,
                before_acc * 100.0,
                after_acc * 100.0,
                FORGET_THRESHOLD * 100.0,
                self.active_3x9.layer,
                self.active_3x9.layer + 1,
            );

            self.restore_live_snapshot(snap);

            let mut frozen_space = self.active_3x9.clone();
            frozen_space.frozen = true;
            let audit_snapshot = frozen_space.snapshot_flat();

            let mut router_keys: Vec<[f64; 9]> = Vec::new();
            for p in &live_old_probes {
                let u = unit9(p.x9);
                if router_keys.iter().all(|&k| dot9(k, u) < 0.96) {
                    router_keys.push(u);
                }
            }
            let layer_id = self.active_3x9.layer;
            let frozen_name = self.active_3x9.name.clone();
            self.frozen_layers.push(FrozenOnionLayer {
                layer_id,
                name: frozen_name,
                space: frozen_space,
                frozen_top: self.top_64.clone(),
                router_keys,
                router_threshold: 0.72,
                audit_snapshot,
            });

            let next_layer = layer_id + 1;
            self.active_3x9 = RelationSpace3x9::new(next_layer, level_name.to_string(), &mut self.rng);
            self.top_64 = TopBuffer64x64::new(&mut self.rng);

            for _ in 0..max_rounds {
                let mut all_ok = true;
                for &(x9, tgt) in train_samples {
                    if self.predict_live_only(x9) != tgt {
                        all_ok = false;
                    }
                    self.train_step_live(x9, tgt, 0.085, 0.05);
                }
                if all_ok {
                    break;
                }
            }
            let new_acc = self.eval_probes_onion(&new_probes);
            self.mastery_probes.extend(new_probes);
            (true, forgetting, new_acc)
        } else {
            if !live_old_probes.is_empty() {
                println!(
                    "  [Top 64x64 COMPATIBLE @ {}] Old live probes forgetting = {:.2}% ({:.1}% -> {:.1}% <= {:.1}%) -> Absorbed in Layer {} (NO split).",
                    level_name,
                    forgetting * 100.0,
                    before_acc * 100.0,
                    after_acc * 100.0,
                    FORGET_THRESHOLD * 100.0,
                    self.active_3x9.layer,
                );
            } else {
                self.active_3x9.name = level_name.to_string();
            }
            let new_acc = self.eval_probes_onion(&new_probes);
            self.mastery_probes.extend(new_probes);
            (false, forgetting, new_acc)
        }
    }

    // ========================================================================
    // 5. Active Memory Search Over Natural Chinese + "Speak Human" Generation!
    // ========================================================================

    /// Find the closest memorized speech frame for speaking a conclusion of vector `v_target`.
    fn pick_speaking_frame(&self, v_target: [f64; 3], preferred_fid: usize) -> usize {
        if preferred_fid < self.frames.len() && dot3(unit3(self.frames[preferred_fid].vec3), v_target) > 0.85 {
            return preferred_fid;
        }
        let mut best_id = 0usize;
        let mut best_c = -2.0_f64;
        for f in &self.frames {
            let c = dot3(unit3(f.vec3), v_target);
            if c > best_c {
                best_c = c;
                best_id = f.frame_id;
            }
        }
        best_id
    }

    /// Answer a natural Chinese query against a memory bank of natural Chinese sentences!
    /// Returns `(is_supported, steps_used, human_chinese_explanation)`!
    pub fn answer_human_query(
        &self,
        memory_sents: &[String],
        query_sent: &str,
        canonical_pos: [f64; 3],
        max_hops: usize,
        budget: usize,
    ) -> (bool, usize, String) {
        let Some(query) = self.parse_human(query_sent) else {
            return (false, 0, "我还没听懂这句话的句式。".to_string());
        };
        let q_vec = unit3(self.frames[query.frame_id].vec3);
        let neg_vec = scale3(canonical_pos, -1.0);

        // Parse every memory sentence using auto-induced human speech frames!
        // Working memory blackboard entry: (left_phrase, rel_3d_vec, right_phrase, hop_depth, human_text)
        let mut blackboard: Vec<(String, [f64; 3], String, u8, String)> = Vec::new();
        let mut seen: HashSet<(String, String, i8)> = HashSet::new();

        for ms in memory_sents {
            let Some(pf) = self.parse_human(ms) else { continue };
            let fv = unit3(self.frames[pf.frame_id].vec3);

            // 1-Hop Direct Check via Onion!
            let shares_both = (phrases_match(&pf.left, &query.left) && phrases_match(&pf.right, &query.right))
                || (phrases_match(&pf.left, &query.right) && phrases_match(&pf.right, &query.left));
            if shares_both {
                let x9 = self.build_direct_9d(&pf, &query);
                let (pred, _, route) = self.predict_onion(x9);
                if pred == 1 {
                    let spoken = self.frames[query.frame_id].speak(&query.left, &query.right);
                    let reply = format!(
                        "成立！依据记忆「{}」（经 {} 验证），可直接得出：{}",
                        pf.raw, route, spoken
                    );
                    return (true, 1, reply);
                }
            }

            // Normalize any reversed-direction frame onto the working blackboard?
            // NO HARDCODING! Instead, ask the Onion's OWN learned direct-match layer whether `(pf.right -> pf.left)`
            // matches `canonical_pos` (using a probe query)! If the Onion itself learned `pf` means `Y -> X`,
            // the blackboard stores the normalized directional edge `(pf.right, canonical_pos, pf.left)`!
            let probe_rev_x9 = [
                fv[0], fv[1], fv[2],
                -1.0, 1.0, dot3(fv, canonical_pos),
                canonical_pos[0], canonical_pos[1], canonical_pos[2],
            ];
            let (rev_pred, _, _) = self.predict_onion(probe_rev_x9);
            if rev_pred == 1 {
                // Onion itself knows this speech frame reverses direction (like `只有X才能Y` -> `Y => X`)!
                // Check if it's ALSO forward-valid (symmetric like `X和Y是一回事`!):
                let probe_fwd_x9 = [
                    fv[0], fv[1], fv[2],
                    1.0, -1.0, dot3(fv, canonical_pos),
                    canonical_pos[0], canonical_pos[1], canonical_pos[2],
                ];
                let (fwd_pred, _, _) = self.predict_onion(probe_fwd_x9);
                if fwd_pred == 1 {
                    // Symmetric equivalence: add BOTH `(left, +pos, right)` and `(right, +pos, left)` to blackboard!
                    seen.insert((pf.left.clone(), pf.right.clone(), 1));
                    seen.insert((pf.right.clone(), pf.left.clone(), 1));
                    blackboard.push((pf.left.clone(), canonical_pos, pf.right.clone(), 1, pf.raw.clone()));
                    blackboard.push((pf.right.clone(), canonical_pos, pf.left.clone(), 1, pf.raw.clone()));
                } else {
                    // Pure reversed necessary condition (`Y => X`)!
                    seen.insert((pf.right.clone(), pf.left.clone(), 1));
                    blackboard.push((pf.right.clone(), canonical_pos, pf.left.clone(), 1, pf.raw.clone()));
                }
            } else {
                // Standard forward direction (positive or negative)
                let ps: i8 = if dot3(fv, canonical_pos) >= 0.0 { 1 } else { -1 };
                let norm_v = if ps > 0 { canonical_pos } else { neg_vec };
                seen.insert((pf.left.clone(), pf.right.clone(), ps));
                blackboard.push((pf.left.clone(), norm_v, pf.right.clone(), 1, pf.raw.clone()));
            }
        }

        // Budget-capped Active Memory Search with Organ-2 Root-Topic Gravity Field!
        let mut steps_used = 0usize;
        let base_count = blackboard.len();

        for hop in 2..=max_hops {
            let cur_len = blackboard.len();
            let mut newly_derived: Vec<(String, [f64; 3], String, u8, String)> = Vec::new();

            'outer: for i in 0..cur_len {
                let (ref a, y1, ref b, h1, ref d1) = blackboard[i];
                let touches_root = phrases_match(a, &query.left)
                    || phrases_match(b, &query.left)
                    || phrases_match(a, &query.right)
                    || phrases_match(b, &query.right);
                if !touches_root || h1 != (hop as u8 - 1) {
                    continue;
                }
                for j in 0..base_count {
                    if i == j {
                        continue;
                    }
                    let (ref c, y2, ref d, _, ref d2) = blackboard[j];
                    let shares_anchor = phrases_match(b, c)
                        || phrases_match(b, d)
                        || phrases_match(a, c)
                        || phrases_match(a, d);
                    if !shares_anchor {
                        continue;
                    }
                    if (phrases_match(a, c) && phrases_match(b, d))
                        || (phrases_match(a, d) && phrases_match(b, c))
                    {
                        continue;
                    }
                    steps_used += 1;
                    if steps_used > budget {
                        break 'outer;
                    }

                    let x9 = self.build_compose_9d(a, y1, b, c, y2, d);
                    let (cls, _, route) = self.predict_onion(x9);
                    if cls == 0 {
                        continue; // Blocked by Onion!
                    }

                    let pol_vec = if cls == 1 { canonical_pos } else { neg_vec };
                    let endpoints = if phrases_match(b, c) {
                        vec![(a.clone(), d.clone())]
                    } else if phrases_match(b, d) {
                        vec![(a.clone(), c.clone()), (c.clone(), a.clone())]
                    } else if phrases_match(a, d) {
                        vec![(c.clone(), b.clone())]
                    } else {
                        continue;
                    };

                    for (nl, nr) in endpoints {
                        if phrases_match(&nl, &nr) {
                            continue;
                        }
                        let ps: i8 = if cls == 1 { 1 } else { -1 };
                        let speak_fid = self.pick_speaking_frame(pol_vec, query.frame_id);
                        let mid_spoken = self.frames[speak_fid].speak(&nl, &nr);
                        let chain_desc = format!("由「{}」结合「{}」（经 {}），推出「{}」", d1, d2, route, mid_spoken);

                        // Closed-Loop Check against Query (works even if Query itself is `只有…才能…` or `并不是`!)
                        let hits_q = (phrases_match(&nl, &query.left) && phrases_match(&nr, &query.right))
                            || (phrases_match(&nl, &query.right) && phrases_match(&nr, &query.left));
                        if hits_q {
                            let fwd = if phrases_match(&nl, &query.left) && phrases_match(&nr, &query.right) { 1.0 } else { -1.0 };
                            let rev = if phrases_match(&nl, &query.right) && phrases_match(&nr, &query.left) { 1.0 } else { -1.0 };
                            let x9_q = [
                                pol_vec[0], pol_vec[1], pol_vec[2],
                                fwd, rev, dot3(pol_vec, q_vec),
                                q_vec[0], q_vec[1], q_vec[2],
                            ];
                            let (q_pred, _, q_route) = self.predict_onion(x9_q);
                            if q_pred == 1 {
                                let final_spoken = self.frames[query.frame_id].speak(&query.left, &query.right);
                                let reply = format!(
                                    "成立！{}；最终（经 {} 闭环确认）：{}",
                                    chain_desc, q_route, final_spoken
                                );
                                return (true, steps_used, reply);
                            }
                        }

                        if seen.insert((nl.clone(), nr.clone(), ps)) {
                            newly_derived.push((nl, pol_vec, nr, hop as u8, chain_desc));
                        }
                    }
                }
            }
            if newly_derived.is_empty() || steps_used > budget {
                break;
            }
            blackboard.extend(newly_derived);
        }

        let spoken_q = self.frames[query.frame_id].speak(&query.left, &query.right);
        (
            false,
            steps_used,
            format!("不成立（或无法推出）：翻查记忆（{}步）后，无法闭环证出「{}」", steps_used, spoken_q),
        )
    }
}

// ============================================================================
// 6. 360-Item Strictly Held-Out Natural Chinese Blind Benchmark
// ============================================================================

struct HumanBlindCase {
    category: &'static str,
    memory: Vec<String>,
    query: String,
    expected: bool,
}

fn gen_synth_phrases(n: usize, prefix: &str) -> Vec<String> {
    let a = ["咕噜", "咔嚓", "星核", "雾影", "澜羽", "穹鳞", "赤晶", "玄砂", "荧环", "凛珀", "灼棱", "曜絮"];
    let b = ["兽群", "族群", "晶体", "能量", "风暴", "信号", "脉络", "星域", "孢子", "光晕", "外壳", "核心"];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(format!("{}{}{}", prefix, a[i % a.len()], b[(i / a.len() + i * 3) % b.len()]));
    }
    out
}

fn build_suite1_base_and_noise_90() -> Vec<HumanBlindCase> {
    let real = [
        ("松树", "常绿植物"), ("老鹰", "猛禽"), ("连续暴雨", "河水暴涨"), ("蓝鲸", "哺乳动物"),
        ("长期干旱", "农作物减产"), ("火山爆发", "空气充满烟尘"), ("严重缺氧", "人体窒息"),
        ("寒潮来袭", "湖面结冰"), ("超速行驶", "交通事故"), ("赤铁矿", "金属矿物"),
        ("剧烈摩擦", "表面生热"), ("电路过载", "空气开关跳闸"), ("海底地震", "沿海海啸"),
        ("大熊猫", "珍稀动物"), ("蓄电池", "储能装置"),
    ];
    let synth = gen_synth_phrases(60, "异");
    let chatter_pre = ["其实据观察，", "众所周知，", "说白了，", "在大多数情况下，", "从经验来看，"];
    let mut out = Vec::with_capacity(90);

    for i in 0..90 {
        let noisy = i >= 30 && i < 60;
        let is_syn = i >= 60;
        let (x, y) = if !is_syn {
            let p = real[i % real.len()];
            (p.0.to_string(), p.1.to_string())
        } else {
            let k = (i - 60) * 2 % synth.len();
            (synth[k].clone(), synth[(k + 1) % synth.len()].clone())
        };
        let d1 = synth[(i * 5 + 1) % synth.len()].clone();
        let d2 = synth[(i * 5 + 2) % synth.len()].clone();
        let pre = if noisy { chatter_pre[i % chatter_pre.len()] } else { "" };
        let mid_noise = if noisy { "往往" } else { "" };
        let end_p = if noisy { "！" } else { "。" };

        let fact_pos = match i % 3 {
            0 => format!("{}所有的{}都是{}{}", pre, x, y, end_p),
            1 => format!("{}只要{}，{}就会{}{}", pre, x, mid_noise, y, end_p),
            _ => format!("{}一旦{}，{}就会{}{}", pre, x, mid_noise, y, end_p),
        };
        let memory = vec![
            format!("所有的{}都是{}。", d1, d2),
            fact_pos,
            format!("{}并不是{}。", d2, x),
        ];

        match i % 3 {
            0 => {
                // Positive True (cross-frame equivalent query!)
                let q = if i % 2 == 0 {
                    format!("只要{}，就会{}。", x, y)
                } else {
                    format!("所有的{}都是{}。", x, y)
                };
                out.push(HumanBlindCase {
                    category: if noisy { "S1_Noisy_Pos_OK" } else if is_syn { "S1_Synth_Pos_OK" } else { "S1_Real_Pos_OK" },
                    memory,
                    query: q,
                    expected: true,
                });
            }
            1 => {
                // Converse Fallacy Trap (FALSE!)
                out.push(HumanBlindCase {
                    category: if noisy { "S1_Noisy_Converse_Trap" } else { "S1_Converse_Trap" },
                    memory,
                    query: format!("只要{}，就会{}。", y, x),
                    expected: false,
                });
            }
            _ => {
                // Direct Negation Contradiction (FALSE!)
                let q = if i % 2 == 0 {
                    format!("{}并不是{}。", x, y)
                } else {
                    format!("只要{}，就不会{}。", x, y)
                };
                out.push(HumanBlindCase {
                    category: if noisy { "S1_Noisy_Contra_Trap" } else { "S1_Contra_Trap" },
                    memory,
                    query: q,
                    expected: false,
                });
            }
        }
    }
    out
}

fn build_suite2_inverted_necessary_90() -> Vec<HumanBlindCase> {
    let synth = gen_synth_phrases(120, "逆");
    let chatter = ["", "其实，", "严格来说，", "按规定，"];
    let mut out = Vec::with_capacity(90);

    for i in 0..90 {
        let x = synth[(i * 2) % synth.len()].clone();
        let y = synth[(i * 2 + 1) % synth.len()].clone();
        let d1 = synth[(i * 2 + 3) % synth.len()].clone();
        let d2 = synth[(i * 2 + 5) % synth.len()].clone();
        let pre = chatter[i % chatter.len()];

        // Alternating between `只有[X]，才能[Y]` and `除非[X]，否则不会[Y]` — BOTH mean Y => X!
        let fact = if i % 2 == 0 {
            format!("{}只有{}，才能{}。", pre, x, y)
        } else {
            format!("{}除非{}，否则不会{}。", pre, x, y)
        };
        let memory = vec![
            format!("只要{}，就会{}。", d1, d2),
            fact,
        ];

        match i % 3 {
            0 => {
                // Valid Reversed Entailment: `只有X才能Y` => `只要Y就会X` (TRUE!)
                out.push(HumanBlindCase {
                    category: "S2_Inv_To_Forward_OK",
                    memory,
                    query: format!("只要{}，就会{}。", y, x),
                    expected: true,
                });
            }
            1 => {
                // Classic Chinese Exam Trap: `只有X才能Y` =/=> `只要X就会Y` (FALSE!)
                out.push(HumanBlindCase {
                    category: "S2_Inv_WrongDir_Trap",
                    memory,
                    query: format!("只要{}，就会{}。", x, y),
                    expected: false,
                });
            }
            _ => {
                // Cross-Frame Inverted Equivalence: `只有X才能Y` <=> `除非X否则不会Y` (TRUE!)
                let q = if i % 2 == 0 {
                    format!("除非{}，否则不会{}。", x, y)
                } else {
                    format!("只有{}，才能{}。", x, y)
                };
                out.push(HumanBlindCase {
                    category: "S2_Inv_CrossFrame_OK",
                    memory,
                    query: q,
                    expected: true,
                });
            }
        }
    }
    out
}

fn build_suite3_symmetric_substitution_90() -> Vec<HumanBlindCase> {
    let synth = gen_synth_phrases(140, "等");
    let mut out = Vec::with_capacity(90);

    for i in 0..90 {
        let a = synth[(i * 3) % synth.len()].clone();
        let b = synth[(i * 3 + 1) % synth.len()].clone();
        let c = synth[(i * 3 + 2) % synth.len()].clone();
        let d = synth[(i * 3 + 4) % synth.len()].clone();

        match i % 3 {
            0 => {
                // Direct Symmetric Reversal: `A和B是一回事` => `B和A是一回事` (TRUE! Opposite of L1!)
                let memory = vec![
                    format!("其实，{}和{}是一回事。", a, b),
                    format!("所有的{}都是{}。", c, d),
                ];
                out.push(HumanBlindCase {
                    category: "S3_Symmetric_Rev_OK",
                    memory,
                    query: format!("{}和{}是一回事。", b, a),
                    expected: true,
                });
            }
            1 => {
                // Object-Word Substitution (Positive): `A和B是一回事` + `所有的A都是C` => `所有的B都是C` (TRUE!)
                let memory = vec![
                    format!("{}和{}是一回事。", a, b),
                    format!("所有的{}都是{}。", a, c),
                    format!("只要{}，就会{}。", d, c),
                ];
                out.push(HumanBlindCase {
                    category: "S3_Obj_Subst_Pos_OK",
                    memory,
                    query: format!("所有的{}都是{}。", b, c),
                    expected: true,
                });
            }
            _ => {
                // Object-Word Substitution (Negative): `A和B是一回事` + `A并不是C` => `B并不是C` (TRUE!)
                let memory = vec![
                    format!("{}和{}是一回事。", a, b),
                    format!("{}并不是{}。", a, c),
                    format!("所有的{}都是{}。", d, c),
                ];
                out.push(HumanBlindCase {
                    category: "S3_Obj_Subst_Neg_OK",
                    memory,
                    query: format!("{}并不是{}。", b, c),
                    expected: true,
                });
            }
        }
    }
    out
}

fn build_suite4_mixed_multihop_90() -> Vec<HumanBlindCase> {
    let synth = gen_synth_phrases(240, "混");
    let mut out = Vec::with_capacity(90);

    for i in 0..90 {
        let base = (i * 6) % (synth.len() - 6);
        let a = synth[base].clone();
        let b = synth[base + 1].clone();
        let c = synth[base + 2].clone();
        let d = synth[base + 3].clone();
        let x = synth[base + 4].clone();
        let y = synth[base + 5].clone();

        match i % 5 {
            0 => {
                // Mixed Forward + Inverted Necessary Condition 2-Hop!
                // `只要A就会B` (A->B) + `只有C才能B` (B->C) => `只要A就会C` (TRUE!)
                let memory = vec![
                    format!("只要{}，就会{}。", x, y),
                    format!("其实，只要{}，就会{}。", a, b),
                    format!("严格来说，只有{}，才能{}。", c, b),
                ];
                out.push(HumanBlindCase {
                    category: "S4_Fwd_Plus_Inv_OK",
                    memory,
                    query: format!("只要{}，就会{}。", a, c),
                    expected: true,
                });
            }
            1 => {
                // Mixed 3-Hop across 3 DIFFERENT human speech frames!
                // `A和B是一回事` (A<->B) + `只要B就会C` (B->C) + `除非D否则不会C` (C->D) => `只要A就会D` (TRUE!)
                let memory = vec![
                    format!("{}和{}是一回事。", a, b),
                    format!("一旦{}，往往就会{}！", b, c),
                    format!("除非{}，否则不会{}。", d, c),
                    format!("{}并不是{}。", x, y),
                ];
                out.push(HumanBlindCase {
                    category: "S4_3Hop_CrossFrame_OK",
                    memory,
                    query: format!("只要{}，就会{}。", a, d),
                    expected: true,
                });
            }
            2 => {
                // Mixed Contrapositive Camestres in Natural Chinese!
                // `所有的A都是B` (A->B) + `C并不是B` (C->~B) => `A并不是C` (TRUE!)
                let memory = vec![
                    format!("众所周知，所有的{}都是{}。", a, b),
                    format!("实际上，{}并不是{}。", c, b),
                    format!("所有的{}都是{}。", x, y),
                ];
                out.push(HumanBlindCase {
                    category: "S4_Human_Contra_OK",
                    memory,
                    query: format!("{}并不是{}。", a, c),
                    expected: true,
                });
            }
            3 => {
                // Mixed Broken Negative Chain Trap!
                // `A并不是B` (A->~B) + `所有的B都是C` (B->C) =/=> `所有的A都是C` (FALSE!)
                let memory = vec![
                    format!("{}并不是{}。", a, b),
                    format!("所有的{}都是{}。", b, c),
                    format!("只要{}，就会{}。", x, y),
                ];
                out.push(HumanBlindCase {
                    category: "S4_Broken_Neg_Trap",
                    memory,
                    query: format!("所有的{}都是{}。", a, c),
                    expected: false,
                });
            }
            _ => {
                // Inverted Direction Trap in Multi-Hop!
                // `只要A就会B` (A->B) + `只有B才能C` (C->B!) => Undistributed Middle (A->B & C->B) =/=> `只要A就会C` (FALSE!)
                let memory = vec![
                    format!("只要{}，就会{}。", a, b),
                    format!("只有{}，才能{}。", b, c),
                    format!("只要{}，就会{}。", x, y),
                ];
                out.push(HumanBlindCase {
                    category: "S4_Inv_Mid_Trap",
                    memory,
                    query: format!("只要{}，就会{}。", a, c),
                    expected: false,
                });
            }
        }
    }
    out
}

fn eval_human_suite(
    brain: &HumanOnionBrain,
    title: &str,
    cases: &[HumanBlindCase],
    canonical_pos: [f64; 3],
    max_hops: usize,
    show_spoken_demos: usize,
) -> (usize, usize) {
    let mut ok = 0usize;
    let mut steps_sum = 0usize;
    let mut by_cat: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut shown = 0usize;

    for c in cases {
        let (pred, steps, reply) = brain.answer_human_query(&c.memory, &c.query, canonical_pos, max_hops, 40);
        steps_sum += steps;
        let hit = pred == c.expected;
        if hit {
            ok += 1;
        }
        let e = by_cat.entry(c.category).or_insert((0, 0));
        if hit {
            e.0 += 1;
        }
        e.1 += 1;

        if shown < show_spoken_demos && c.expected {
            println!("    [模型说人话] 问：{}", c.query);
            println!("                 答：{}", reply);
            shown += 1;
        }
    }
    println!(
        "  >> {:<42} : {:>3}/{:<3} = {:6.2}% (avg {:.1} steps/q)",
        title,
        ok,
        cases.len(),
        100.0 * (ok as f64) / (cases.len().max(1) as f64),
        (steps_sum as f64) / (cases.len().max(1) as f64),
    );
    for (cat, (cc, nn)) in by_cat {
        println!(
            "       - {:<28} : {:>3}/{:<3} = {:6.2}%",
            cat,
            cc,
            nn,
            100.0 * (cc as f64) / (nn.max(1) as f64),
        );
    }
    (ok, cases.len())
}

// ============================================================================
// 7. Public Entrypoint: `hermitcrab_rs test-human-onion`
// ============================================================================

pub fn run_human_onion_verification() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    println!("========================================================================================");
    println!(" HermitCrab Direction B: Memorize Human Speech -> Peel Relations -> Onion 3x9 + Top64");
    println!(" (ZERO hardcoded Chinese words/stopwords | Continuous Raw Chinese | 360 Blind Items)");
    println!("========================================================================================");

    let mut brain = HumanOnionBrain::new(20261208);

    // ========================================================================
    // STAGE 0: Verbatim Human Speech Memorization (28 raw continuous Chinese sentences, shuffled!)
    // "先让它死记硬背人话，自己从连续汉字里剥出人话关系壳子！"
    // ========================================================================
    println!("\n[Stage 0] Verbatim Speech Memorization (28 raw continuous Chinese sentences, ZERO spaces/dict)");
    let raw_speech_corpus = [
        "所有的猫都是哺乳动物。",
        "只要持续熬夜，就会精神疲惫。",
        "鲸鱼并不是鱼类。",
        "只要戴好头盔，就不会头部受伤。",
        "只有拿到钥匙，才能打开大门。",
        "除非及时降温，否则不会停止过热。",
        "番茄和西红柿是一回事。",
        "所有的老鹰都是鸟类。",
        "只要下大暴雨，就会路面湿滑。",
        "苹果并不是蔬菜。",
        "只要做好备份，就不会数据丢失。",
        "只有通过考试，才能获得证书。",
        "除非修好漏洞，否则不会恢复安全。",
        "马铃薯和土豆是一回事。",
        "所有的松树都是植物。",
        "只要温度升高，就会水分蒸发。",
        "蝙蝠并不是鸟类。",
        "只要按时吃药，就不会病情恶化。",
        "只有坚持训练，才能赢得比赛。",
        "除非补充燃料，否则不会继续飞行。",
        "计算机和电脑是一回事。",
        "所有的鲨鱼都是鱼类。",
        "只要道路拥堵，就会通勤迟到。",
        "蜘蛛并不是昆虫。",
        "只要系安全带，就不会甩出车外。",
        "只有持续充电，才能正常开机。",
        "除非获得批准，否则不会启动施工。",
        "自行车和脚踏车是一回事。",
    ];
    let discovered = brain.memorize_and_induce_frames(&raw_speech_corpus);
    println!(
        "  Memorized {} verbatim sentences -> Auto-Peeled {} Human Speech Frames (ZERO hardcoding!):",
        brain.memorized_sentences.len(),
        discovered.len()
    );
    for f in &brain.frames {
        println!(
            "    - Frame #{}: {:<24} | anchors={:?} | examples={}",
            f.frame_id,
            f.display_pattern(),
            f.anchors,
            f.examples.len()
        );
    }

    // Locate each induced frame strictly by parsing one of its own teaching examples (no string lookup!)
    let fid_all = brain.parse_human("所有的猫都是哺乳动物。").unwrap().frame_id;
    let fid_if = brain.parse_human("只要持续熬夜，就会精神疲惫。").unwrap().frame_id;
    let fid_not = brain.parse_human("鲸鱼并不是鱼类。").unwrap().frame_id;
    let fid_ifnot = brain.parse_human("只要戴好头盔，就不会头部受伤。").unwrap().frame_id;
    let fid_only = brain.parse_human("只有拿到钥匙，才能打开大门。").unwrap().frame_id;
    let fid_unless = brain.parse_human("除非及时降温，否则不会停止过热。").unwrap().frame_id;
    let fid_eq = brain.parse_human("番茄和西红柿是一回事。").unwrap().frame_id;

    // Demo "学舌说人话" right after Stage 0 memorization!
    println!(
        "  [Stage 0 学舌造句测试] 用陌生词「星核兽 / 穹鳞族」套壳说话：{}",
        brain.frames[fid_all].speak("星核兽", "穹鳞族")
    );

    // ========================================================================
    // STAGE 1: Understand Forward & Negated Human Speech Meaning (12 Q&A pairs)
    // ========================================================================
    println!("\n[Stage 1] Teaching Level 1: Forward & Negated Human Speech Meaning");
    brain.frames[fid_all].frozen_vec = true;
    for _ in 0..80 {
        brain.align_frame_meaning(fid_all, fid_if, 1.0, 0.18);
        brain.align_frame_meaning(fid_all, fid_not, -1.0, 0.18);
        brain.align_frame_meaning(fid_all, fid_ifnot, -1.0, 0.18);
    }
    brain.frames[fid_if].frozen_vec = true;
    brain.frames[fid_not].frozen_vec = true;
    brain.frames[fid_ifnot].frozen_vec = true;
    let v_pos = unit3(brain.frames[fid_all].vec3);
    let v_neg = unit3(brain.frames[fid_not].vec3);
    println!(
        "  Learned 3D Meaning: cos(所有都是, 只要就会)={:+.4} | cos(所有都是, 并不是)={:+.4} | cos(所有都是, 只要就不会)={:+.4}",
        dot3(v_pos, unit3(brain.frames[fid_if].vec3)),
        dot3(v_pos, v_neg),
        dot3(v_pos, unit3(brain.frames[fid_ifnot].vec3)),
    );

    let p_all = brain.parse_human("所有的猫都是哺乳动物。").unwrap();
    let p_all_rev = brain.parse_human("所有的哺乳动物都是猫。").unwrap();
    let p_if = brain.parse_human("只要猫，就会哺乳动物。").unwrap();
    let p_not = brain.parse_human("猫并不是哺乳动物。").unwrap();
    let p_ifnot = brain.parse_human("只要猫，就不会哺乳动物。").unwrap();
    let p_not_rev = brain.parse_human("哺乳动物并不是猫。").unwrap();

    let l1_train = vec![
        (brain.build_direct_9d(&p_all, &p_all), 1),
        (brain.build_direct_9d(&p_all, &p_if), 1),
        (brain.build_direct_9d(&p_not, &p_not), 1),
        (brain.build_direct_9d(&p_not, &p_ifnot), 1),
        (brain.build_direct_9d(&p_all, &p_all_rev), 0), // converse FALSE
        (brain.build_direct_9d(&p_all, &p_not), 0),     // contradiction FALSE
        (brain.build_direct_9d(&p_all, &p_ifnot), 0),   // contradiction FALSE
        (brain.build_direct_9d(&p_not, &p_all), 0),     // contradiction FALSE
        (brain.build_direct_9d(&p_not, &p_not_rev), 1), // negation is symmetric (`猫不是鱼 => 鱼不是猫`)!
    ];
    let l1_probes: Vec<MasteryProbe> = l1_train.iter().map(|&(x9, t)| MasteryProbe { x9, target_class: t }).collect();
    brain.learn_level_with_mitosis("L1-Human-FwdNeg", &l1_train, l1_probes.clone(), 450);

    // Control 1B: Memorize & learn compatible new speech pattern `一旦[X]，就会[Y]` (4 sentences -> should NOT split!)
    println!("\n[Stage 1B — Control] Memorizing Compatible Pattern `一旦[X]，就会[Y]` (4 sentences)");
    let extra_sents = [
        "一旦发生漏电，就会自动断电。",
        "一旦缺水严重，就会禾苗枯萎。",
        "一旦压力过大，就会管道破裂。",
        "一旦信号中断，就会画面卡顿。",
    ];
    brain.memorize_and_induce_frames(&extra_sents);
    let fid_once = brain.parse_human("一旦发生漏电，就会自动断电。").unwrap().frame_id;
    for _ in 0..80 {
        brain.align_frame_meaning(fid_all, fid_once, 1.0, 0.18);
    }
    brain.frames[fid_once].frozen_vec = true;
    let p_once = brain.parse_human("一旦猫，就会哺乳动物。").unwrap();
    let p_once_rev = brain.parse_human("一旦哺乳动物，就会猫。").unwrap();
    let l1b_train = vec![
        (brain.build_direct_9d(&p_once, &p_if), 1),
        (brain.build_direct_9d(&p_once, &p_once_rev), 0),
    ];
    let l1b_probes: Vec<MasteryProbe> = l1b_train.iter().map(|&(x9, t)| MasteryProbe { x9, target_class: t }).collect();
    brain.learn_level_with_mitosis("L1B-Once-Compat", &l1b_train, l1b_probes, 120);

    // ========================================================================
    // STAGE 2: Understand INVERTED Necessary Conditions (`只有…才能…` & `除非…否则不会…`)!
    // ========================================================================
    println!("\n[Stage 2] Teaching Level 2: Reversed Necessary Conditions (`只有…才能…` / `除非…否则不会…`)");
    // Align `只有…才能…` ORTHOGONAL to forward positive (`cos = 0.0`), and align `除非…否则不会…` with `只有…才能…`!
    for _ in 0..80 {
        brain.align_frame_meaning(fid_all, fid_only, 0.0, 0.18);
    }
    brain.frames[fid_only].frozen_vec = true;
    for _ in 0..80 {
        brain.align_frame_meaning(fid_only, fid_unless, 1.0, 0.18);
    }
    brain.frames[fid_unless].frozen_vec = true;
    println!(
        "  Learned 3D Meaning: cos(所有都是, 只有才能)={:+.4} (orthogonal!) | cos(只有才能, 除非否则不会)={:+.4}",
        dot3(v_pos, unit3(brain.frames[fid_only].vec3)),
        dot3(unit3(brain.frames[fid_only].vec3), unit3(brain.frames[fid_unless].vec3)),
    );

    let p_only = brain.parse_human("只有钥匙，才能开门。").unwrap();
    let p_unless = brain.parse_human("除非钥匙，否则不会开门。").unwrap();
    let p_if_rev_ok = brain.parse_human("只要开门，就会钥匙。").unwrap();    // TRUE: Y => X!
    let p_if_fwd_bad = brain.parse_human("只要钥匙，就会开门。").unwrap();   // FALSE: X =/=> Y!
    let p_only_rev_bad = brain.parse_human("只有开门，才能钥匙。").unwrap(); // FALSE!

    let l2_train = vec![
        (brain.build_direct_9d(&p_only, &p_if_rev_ok), 1),
        (brain.build_direct_9d(&p_unless, &p_if_rev_ok), 1),
        (brain.build_direct_9d(&p_only, &p_unless), 1),
        (brain.build_direct_9d(&p_unless, &p_only), 1),
        (brain.build_direct_9d(&p_only, &p_only), 1),
        (brain.build_direct_9d(&p_only, &p_if_fwd_bad), 0),
        (brain.build_direct_9d(&p_unless, &p_if_fwd_bad), 0),
        (brain.build_direct_9d(&p_only, &p_only_rev_bad), 0),
    ];
    let l2_probes: Vec<MasteryProbe> = l2_train.iter().map(|&(x9, t)| MasteryProbe { x9, target_class: t }).collect();
    brain.learn_level_with_mitosis("L2-Inverted-Nec", &l2_train, l2_probes.clone(), 500);

    // ========================================================================
    // STAGE 3: Understand SYMMETRIC Equivalence (`[X]和[Y]是一回事`)!
    // ========================================================================
    println!("\n[Stage 3] Teaching Level 3: Symmetric Equivalence (`[X]和[Y]是一回事`) — Conflicts with Asymmetric L1/L2!");
    // Orthogonal to both `fid_all` (Axis 1) and `fid_only` (Axis 2) -> carves Axis 3 in 3D!
    let e3 = unit3(cross3(unit3(brain.frames[fid_all].vec3), unit3(brain.frames[fid_only].vec3)));
    brain.frames[fid_eq].vec3 = unit3(add3(unit3(brain.frames[fid_eq].vec3), scale3(e3, 0.25)));
    for _ in 0..100 {
        brain.align_frame_meaning(fid_all, fid_eq, 0.0, 0.18);
        brain.align_frame_meaning(fid_only, fid_eq, 0.0, 0.18);
    }
    brain.frames[fid_eq].frozen_vec = true;
    println!(
        "  Learned 3D Tri-Orthogonal Meaning Space: cos(正向, 是一回事)={:+.4} | cos(倒装, 是一回事)={:+.4}",
        dot3(v_pos, unit3(brain.frames[fid_eq].vec3)),
        dot3(unit3(brain.frames[fid_only].vec3), unit3(brain.frames[fid_eq].vec3)),
    );

    let p_eq = brain.parse_human("番茄和西红柿是一回事。").unwrap();
    let p_eq_rev = brain.parse_human("西红柿和番茄是一回事。").unwrap();
    let p_eq_fwd = brain.parse_human("只要番茄，就会西红柿。").unwrap();
    let p_eq_bwd = brain.parse_human("只要西红柿，就会番茄。").unwrap();
    let p_eq_not = brain.parse_human("番茄并不是西红柿。").unwrap();

    let l3_train = vec![
        (brain.build_direct_9d(&p_eq, &p_eq), 1),
        (brain.build_direct_9d(&p_eq, &p_eq_rev), 1), // Bidirectional TRUE!
        (brain.build_direct_9d(&p_eq, &p_eq_fwd), 1), // Implies X->Y
        (brain.build_direct_9d(&p_eq, &p_eq_bwd), 1), // AND Y->X!
        (brain.build_direct_9d(&p_eq, &p_eq_not), 0), // Contradiction FALSE
    ];
    let l3_probes: Vec<MasteryProbe> = l3_train.iter().map(|&(x9, t)| MasteryProbe { x9, target_class: t }).collect();
    brain.learn_level_with_mitosis("L3-Symmetric-Eq", &l3_train, l3_probes.clone(), 500);

    // ========================================================================
    // STAGE 4: Multi-Hop + Contrapositive + Polarity Blocking Composition (12 patterns)
    // ========================================================================
    println!("\n[Stage 4] Teaching Level 4: Multi-Hop & Contrapositive Composition (12 patterns)");
    let l4_train = vec![
        // Positive 2-hop: A->B + B->C => COMPOSE_POS (1)
        (brain.build_compose_9d("甲", v_pos, "乙", "乙", v_pos, "丙"), 1),
        (brain.build_compose_9d("乙", v_pos, "丙", "甲", v_pos, "乙"), 1),
        // Undistributed middle & Shared head => BLOCK (0)
        (brain.build_compose_9d("甲", v_pos, "乙", "丙", v_pos, "乙"), 0),
        (brain.build_compose_9d("乙", v_pos, "甲", "乙", v_pos, "丙"), 0),
        // Contrapositive Camestres: A->B + C->~B => COMPOSE_NEG (2)
        (brain.build_compose_9d("甲", v_pos, "乙", "丙", v_neg, "乙"), 2),
        (brain.build_compose_9d("丙", v_neg, "乙", "甲", v_pos, "乙"), 2),
        // Celarent: A->B + B->~C => COMPOSE_NEG (2)
        (brain.build_compose_9d("甲", v_pos, "乙", "乙", v_neg, "丙"), 2),
        (brain.build_compose_9d("乙", v_neg, "丙", "甲", v_pos, "乙"), 2),
        // Broken negative chain: A->~B + B->C => BLOCK (0)!
        (brain.build_compose_9d("甲", v_neg, "乙", "乙", v_pos, "丙"), 0),
        (brain.build_compose_9d("乙", v_pos, "丙", "甲", v_neg, "乙"), 0),
        // Double negative chain & shared-head neg => BLOCK (0)!
        (brain.build_compose_9d("甲", v_neg, "乙", "乙", v_neg, "丙"), 0),
        (brain.build_compose_9d("乙", v_pos, "甲", "乙", v_neg, "丙"), 0),
    ];
    let l4_probes: Vec<MasteryProbe> = l4_train.iter().map(|&(x9, t)| MasteryProbe { x9, target_class: t }).collect();
    brain.learn_level_with_mitosis("L4-MultiHop-Contra", &l4_train, l4_probes.clone(), 600);

    // ========================================================================
    // FINAL 360-ITEM STRICT NATURAL CHINESE BLIND EVALUATION + SPEAK HUMAN DEMO
    // ========================================================================
    println!("\n========================================================================================");
    println!(" FINAL 360-ITEM NATURAL CHINESE BLIND TEST + SPEAK-HUMAN & ZERO-FORGETTING AUDIT");
    println!("========================================================================================");
    let s1 = build_suite1_base_and_noise_90();
    let s2 = build_suite2_inverted_necessary_90();
    let s3 = build_suite3_symmetric_substitution_90();
    let s4 = build_suite4_mixed_multihop_90();

    let (ok1, n1) = eval_human_suite(&brain, "Suite 1: Base + Noisy + Synthetic (90)", &s1, v_pos, 1, 1);
    let (ok2, n2) = eval_human_suite(&brain, "Suite 2: Inverted `只有/除非` Traps (90)", &s2, v_pos, 1, 2);
    let (ok3, n3) = eval_human_suite(&brain, "Suite 3: Symmetric `是一回事` Subst (90)", &s3, v_pos, 2, 2);
    let (ok4, n4) = eval_human_suite(&brain, "Suite 4: Mixed Multi-Hop & Contra (90)", &s4, v_pos, 3, 3);

    let tot_ok = ok1 + ok2 + ok3 + ok4;
    let tot_n = n1 + n2 + n3 + n4;
    let max_drift = brain.frozen_layers.iter().map(|fl| fl.max_weight_drift()).fold(0.0_f64, f64::max);

    println!("\n----------------------------------------------------------------------------------------");
    println!(
        " OVERALL 360-ITEM NATURAL CHINESE BLIND ACCURACY : {}/{} = {:.2}%",
        tot_ok,
        tot_n,
        100.0 * (tot_ok as f64) / (tot_n as f64),
    );
    println!(
        " DYNAMIC ONION DEPTH                             : {} Frozen 3x9 Layers + 1 Live Top-64x64 (Depth = {})",
        brain.frozen_layers.len(),
        brain.frozen_layers.len() + 1,
    );
    for fl in &brain.frozen_layers {
        println!(
            "   - Layer {} [FROZEN 3x9, 5x(3x3)] {:<18} | router_keys={:<2} | max_bit_drift = {:.10}",
            fl.layer_id,
            fl.name,
            fl.router_keys.len(),
            fl.max_weight_drift(),
        );
    }
    println!(
        "   - Layer {} [LIVE 3x9 + Top 64x64] {:<18} | auto_frames={} | memorized_sents={}",
        brain.active_3x9.layer,
        brain.active_3x9.name,
        brain.frames.len(),
        brain.memorized_sentences.len(),
    );
    println!(
        " MASTERED PROBE RETENTION (L1 / L2 / L3 / L4)    : {:.1}% / {:.1}% / {:.1}% / {:.1}%",
        brain.eval_probes_onion(&l1_probes) * 100.0,
        brain.eval_probes_onion(&l2_probes) * 100.0,
        brain.eval_probes_onion(&l3_probes) * 100.0,
        brain.eval_probes_onion(&l4_probes) * 100.0,
    );
    println!(" MAX FROZEN WEIGHT DRIFT                         : {:.10}", max_drift);
    println!(" TOTAL WALL TIME                                 : {:.3}s (Pure CPU Rust)", t0.elapsed().as_secs_f64());
    println!("========================================================================================");

    Ok(())
}
