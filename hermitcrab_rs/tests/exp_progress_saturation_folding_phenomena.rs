//! Scientific Phenomenon Observation Experiment:
//! **Two Fundamental Laws of HermitCrab: Inference by `ΔProgress` (推进量) + Growth by `Saturation` (饱和度) + Closed-Loop Folding (`2 Hops -> 1 Step`)**
//!
//! Observes three live phenomena on pure CPU (ZERO manual domain labels, ZERO Softmax, ZERO `<MASK>` in bridge readout):
//! 1. **Phenomenon A (Growth Axis — Unsupervised Saturation Detection, Rollback & `0-bit` Shell Spawning)**:
//!    Streams 45,000 clean modern Chinese sentences continuously (NO hardcoded wave boundaries!).
//!    Every 2,500 sentences, the active `64×64` shell audits its own self-anchor drift (`anchor_loss - peak_anchor_loss`).
//!    When crowding/forgetting drift crosses the saturation threshold `delta_sat`, it automatically:
//!      `ROLLBACK to peak snapshot -> 0-bit FREEZE old shell -> SPAWN child shell inheriting coordinate frame!`
//! 2. **Phenomenon B (Inference Axis — Progress-Driven Matrix Selection `ΔProgress` vs All-Blocks Equal)**:
//!    Each frozen shell `b` measures its TRUE relational progress on a query `(i -> j)`:
//!      `ΔProgress_b = cos(M_{r_b} · X_i, y_j) - cos(X_i, y_j)` (ZERO `<MASK>`, ZERO labels!)
//!    Compares 3 readouts on unfamiliar `《史记》` (RK-1B / RK-2 / RK-3 / RK-4) & prints live active-shell stats:
//!      - Mode 1: Naive All-Blocks Equal (`4 块同亮`)
//!      - Mode 2: Top-1 Max-Progress Early-Stop (`最大推进量单壳直出`)
//!      - Mode 3: Adaptive Sparse Progress Gate (`按推进量阈值自选 1~K 壳`)
//! 3. **Phenomenon C (Hierarchical Folding — Cross-Matrix 2-Hop Relay `L1 -> L2` Folded Into Higher-Level Matrix `H1`)**:
//!    - Two separate `0-bit` frozen lower matrices `L1` (belonging/kinship) and `L2` (adversity/conflict) know ONLY 1-hop edges.
//!    - Unfamiliar 2-hop query (`A -> C`) fails 1-step early-stop -> triggers 2-hop relay (`L1` advances `A -> B`, exclude `L1`,
//!      broadcast anchor `B` -> `L2` advances `B -> C`, compose `M_comp = M_2 · M_1` on `8×8` workbench).
//!    - Bidirectional closed-loop verification (`M_comp · X_A ≈ X_C` AND `M_comp⁻¹ · X_C ≈ X_A`) rejects open-loop drift branches
//!      and folds verified `M_comp` into Higher-Level Matrix `H1`!
//!    - On unseen zero-ancient-word modern analogs, observes hop count compressing **`2 hops -> 1 step early-stop`** while still
//!      rejecting broken `{a,b,c,e}` traps!

use hermitcrab_rs::v2::math64::{
    checksum_f64_slice, cos64, dot64, mat8_mul, matvec64_unit, normalize64,
    smooth_unit64, smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, Mat8, Rng64, Vec64, D, S,
};
use hermitcrab_rs::v2::outer_blocks::DEFAULT_EVENT_CAP;
use hermitcrab_rs::v2::WholeSentenceConverter;
use jieba_rs::Jieba;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

const NUM_REL_BUCKETS: usize = 6;
const EPS_BR: f64 = 1e-8;
const SQRT_EPS_BR: f64 = 1e-4;

#[inline]
fn rel_bucket(diff: isize) -> usize {
    if diff <= -4 {
        0
    } else if diff <= -2 {
        1
    } else if diff == -1 {
        2
    } else if diff == 1 {
        3
    } else if diff <= 3 {
        4
    } else {
        5
    }
}

#[inline]
fn bandpass_rel_weight(df: usize, n_docs: usize) -> f64 {
    if df == 0 {
        0.18
    } else if df == 1 {
        0.40
    } else {
        let idf = ((n_docs as f64 + 1.0) / (df as f64 + 1.0)).ln();
        (idf / 4.2).clamp(0.10, 1.0)
    }
}

fn workspace_data_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("data");
    p.push(rel);
    p
}

fn seg_zh(jb: &Jieba, text: &str) -> Vec<String> {
    jb.cut(text, false)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| {
            !s.is_empty()
                && !matches!(
                    s.as_str(),
                    "，" | "。" | "！" | "？" | "；" | "：" | "、" | "“" | "”" | "（" | "）"
                        | "《" | "》" | "‘" | "’" | "?" | "!" | "," | "." | ":" | "-" | "—"
                        | "(" | ")" | "「" | "」" | "\"" | "'" | "…" | "~" | "～"
                )
        })
        .collect()
}

fn to_zh_chars(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .map(|c| c.to_string())
        .collect()
}

fn strip_zh(s: &str) -> String {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n' | '\r') {
            let t = cur.trim();
            if t.chars().count() >= 6 {
                out.push(t.to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        } else {
            cur.push(ch);
            if matches!(ch, '，' | ',') && cur.chars().count() >= 34 {
                let t = cur.trim();
                out.push(t.to_string());
                cur.clear();
            }
        }
    }
    let t = cur.trim();
    if t.chars().count() >= 6 {
        out.push(t.to_string());
    }
    out
}

fn add_leak_windows(text: &str, set: &mut FxHashSet<String>) {
    let chs: Vec<char> = strip_zh(text).chars().collect();
    if chs.len() >= 10 {
        for i in 0..=chs.len() - 10 {
            set.insert(chs[i..i + 10].iter().collect());
        }
    }
}

fn hits_leak(text: &str, leak_set: &FxHashSet<String>) -> bool {
    let chs: Vec<char> = strip_zh(text).chars().collect();
    if chs.len() < 10 { return false; }
    for i in 0..=chs.len() - 10 {
        let w: String = chs[i..i + 10].iter().collect();
        if leak_set.contains(&w) { return true; }
    }
    false
}

fn mentions_forbidden_shiji(text: &str) -> bool {
    const BANNED: &[&str] = &[
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
        "周武王", "西伯昌", "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏",
        "熊心", "张耳", "张骞", "公孙弘", "老子", "汉文帝", "商均", "周公旦",
    ];
    BANNED.iter().any(|k| text.contains(k))
}

fn is_forum_noise(text: &str) -> bool {
    const SLANG: &[&str] = &[
        "楼主", "呵呵", "哈哈", "采纳", "谢谢", "http", "www.", ".com", "QQ", "微信", "求问", "求助",
    ];
    SLANG.iter().any(|k| text.contains(k))
}

fn audit_relation_family(rel: &str) -> &'static str {
    match rel {
        "HAS_TITLE" | "TITLE_OF" => "TITLE_LINK",
        "APPOINT" => "APPOINT(封官拜将)",
        "PARENT_OF" | "CHILD_OF" | "GRANDPARENT_OF" | "GRANDCHILD_OF" | "ANCESTOR_OF" | "DESCENDANT_OF" => {
            "KINSHIP(父子血亲)"
        }
        "SIBLING_OF" => "SIBLING(兄弟手足)",
        "BORN_IN" => "ORIGIN(籍贯出身)",
        "ALIAS_OF" => "ALIAS(别名又叫)",
        _ => "OTHER",
    }
}

fn convert_clause_hybrid(
    word_conv: &WholeSentenceConverter,
    char_conv: &WholeSentenceConverter,
    words: &[String],
) -> Vec<Vec64> {
    let base_ys = word_conv.convert_clause_strings(words);
    let mut out = Vec::with_capacity(words.len());
    for (t, w) in words.iter().enumerate() {
        if word_conv.token_id(w).is_some() {
            out.push(base_ys[t]);
        } else {
            let chs = to_zh_chars(w);
            let mut acc = [0.0; D];
            let mut hits = 0usize;
            for ch in &chs {
                if let Some(vy) = char_conv.y_of_word(ch) {
                    for i in 0..D { acc[i] += vy[i]; }
                    hits += 1;
                }
            }
            if hits > 0 {
                let cu = normalize64(&acc);
                let mut mix = [0.0; D];
                for i in 0..D { mix[i] = 0.55 * base_ys[t][i] + 0.45 * cu[i]; }
                out.push(normalize64(&mix));
            } else {
                out.push(base_ys[t]);
            }
        }
    }
    out
}

fn find_entity_pos(toks: &[String], ent: &str) -> Option<usize> {
    if let Some(p) = toks.iter().position(|t| t == ent) { return Some(p); }
    if let Some(p) = toks.iter().position(|t| t.chars().count() >= 2 && (ent.contains(t.as_str()) || t.contains(ent))) {
        return Some(p);
    }
    toks.iter().position(|t| !t.is_empty() && ent.contains(t.as_str()))
}

fn cos_slice(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na < 1e-12 || nb < 1e-12 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

fn cos8(a: &[f64; S], b: &[f64; S]) -> f64 {
    let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
    for i in 0..S {
        d += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na < 1e-12 || nb < 1e-12 { 0.0 } else { d / (na.sqrt() * nb.sqrt()) }
}

fn norm8(v: &[f64; S]) -> [f64; S] {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n < 1e-12 { return [0.0; S]; }
    let mut out = [0.0; S];
    for i in 0..S { out[i] = v[i] / n; }
    out
}

fn mat8_cos(a: &Mat8, b: &Mat8) -> f64 {
    let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
    for r in 0..S {
        for c in 0..S {
            d += a[r][c] * b[r][c];
            na += a[r][c] * a[r][c];
            nb += b[r][c] * b[r][c];
        }
    }
    if na < 1e-12 || nb < 1e-12 { 0.0 } else { d / (na.sqrt() * nb.sqrt()) }
}

fn mat8_vec(m: &Mat8, v: &[f64; S]) -> [f64; S] {
    let mut out = [0.0; S];
    for r in 0..S {
        let mut s = 0.0;
        for c in 0..S { s += m[r][c] * v[c]; }
        out[r] = s;
    }
    out
}

fn mat8_inv(m: &Mat8) -> Option<Mat8> {
    let mut a = *m;
    let mut inv = [[0.0; S]; S];
    for i in 0..S { inv[i][i] = 1.0; }
    for col in 0..S {
        let mut piv = col;
        for r in (col + 1)..S {
            if a[r][col].abs() > a[piv][col].abs() { piv = r; }
        }
        if a[piv][col].abs() < 1e-12 { return None; }
        a.swap(col, piv);
        inv.swap(col, piv);
        let d = a[col][col];
        for c in 0..S { a[col][c] /= d; inv[col][c] /= d; }
        for r in 0..S {
            if r == col { continue; }
            let f = a[r][col];
            for c in 0..S {
                a[r][c] -= f * a[col][c];
                inv[r][c] -= f * inv[col][c];
            }
        }
    }
    Some(inv)
}

/// Fold a 64D bridge vector into an invertible GL(8) `8×8` operator `I + alpha * mat8(r)`!
fn bridge64_to_gl8(r: &Vec64, alpha: f64) -> Mat8 {
    let mut m = [[0.0; S]; S];
    for a in 0..S {
        for b in 0..S {
            m[a][b] = (if a == b { 1.0 } else { 0.0 }) + alpha * r[a * S + b];
        }
    }
    m
}

// ============================================================================
// SINGLE `64×64` SHELL BLOCK (`RotatingMaskBridgeOp64`, ~33K params)
// ============================================================================
struct QKPassCache {
    inp: Vec<Vec64>,
    raw_q: Vec<Vec64>, u_q: Vec<Vec64>, den_q: Vec<f64>,
    raw_k: Vec<Vec64>, u_k: Vec<Vec64>, den_k: Vec<f64>,
    v: Vec<Vec64>,
    z: Vec<f64>, p: Vec<f64>, a: Vec<f64>,
    msg: Vec<Vec64>, pre: Vec<Vec64>, act: Vec<Vec64>, h: Vec<Vec64>, h_den: Vec<f64>,
}

struct BridgeCache {
    src_i: usize, tgt_m: usize,
    deck: Vec64, raw_r: Vec64, r_vec: Vec64, den_r: f64,
    x_vec: Vec64, raw_eq: Vec64, den_eq: f64, d_u_eq: Vec64,
}

struct StepCache {
    m_pos: usize, pass: QKPassCache,
    raw_pred: Vec64, den_pred: f64, d_u_pred: Vec64,
    bridges: Vec<BridgeCache>,
}

struct BridgeQKGrad {
    w_q: [[f64; D]; D], w_k: [[f64; D]; D], w_v: [[f64; D]; D],
    w_self: [[f64; D]; D], w_msg: [[f64; D]; D], w_pred: [[f64; D]; D],
    w_br: [[f64; D]; D], w_src: [[f64; D]; D],
    b_h: Vec64, b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS], v_from: [Vec64; NUM_REL_BUCKETS],
    v_to: [Vec64; NUM_REL_BUCKETS], v_edge_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64, g_qk: f64, tau_qk: f64, gamma_qk: f64,
}

impl BridgeQKGrad {
    fn zero_box() -> Box<Self> {
        Box::new(Self {
            w_q: [[0.0; D]; D], w_k: [[0.0; D]; D], w_v: [[0.0; D]; D],
            w_self: [[0.0; D]; D], w_msg: [[0.0; D]; D], w_pred: [[0.0; D]; D],
            w_br: [[0.0; D]; D], w_src: [[0.0; D]; D],
            b_h: [0.0; D], b_rel: [0.0; NUM_REL_BUCKETS],
            v_rel: [[0.0; D]; NUM_REL_BUCKETS], v_from: [[0.0; D]; NUM_REL_BUCKETS],
            v_to: [[0.0; D]; NUM_REL_BUCKETS], v_edge_rel: [[0.0; D]; NUM_REL_BUCKETS],
            q_slot: [0.0; D], g_qk: 0.0, tau_qk: 0.0, gamma_qk: 0.0,
        })
    }
}

#[derive(Clone)]
struct RotatingMaskBridgeOp64 {
    w_q: [[f64; D]; D], w_k: [[f64; D]; D], w_v: [[f64; D]; D],
    w_self: [[f64; D]; D], w_msg: [[f64; D]; D], w_pred: [[f64; D]; D],
    w_br: [[f64; D]; D], w_src: [[f64; D]; D],
    b_h: Vec64, b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS], v_from: [Vec64; NUM_REL_BUCKETS],
    v_to: [Vec64; NUM_REL_BUCKETS], v_edge_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64, g_qk: f64, tau_qk: f64, gamma_qk: f64,
    frozen: bool,
}

impl RotatingMaskBridgeOp64 {
    fn new(seed: u64) -> Box<Self> {
        let mut rng = Rng64::new(seed);
        let mut mk = |sc: f64| -> [Vec64; NUM_REL_BUCKETS] {
            let mut a = [[0.0; D]; NUM_REL_BUCKETS];
            for b in 0..NUM_REL_BUCKETS { for j in 0..D { a[b][j] = rng.gauss() * sc; } }
            a
        };
        let v_rel = mk(0.08);
        let v_from = mk(0.08);
        let v_to = mk(0.08);
        let v_edge_rel = mk(0.10);
        Box::new(Self {
            w_q: rng.mat64(0.75), w_k: rng.mat64(0.75), w_v: rng.mat64(0.55),
            w_self: rng.mat64(0.55), w_msg: rng.mat64(0.55), w_pred: rng.mat64(0.80),
            w_br: rng.mat64(0.75), w_src: rng.mat64(0.85),
            b_h: [0.08; D], b_rel: [0.02, 0.08, 0.20, 0.20, 0.08, 0.02],
            v_rel, v_from, v_to, v_edge_rel,
            q_slot: rng.unit_vec64(), g_qk: 1.6, tau_qk: -0.05, gamma_qk: 0.55,
            frozen: false,
        })
    }

    fn freeze(&mut self) { self.frozen = true; }

    #[inline]
    fn gam2(&self) -> f64 { self.gamma_qk * self.gamma_qk + 0.01 }

    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(8 * D * D + 30 * D);
        for r in &self.w_q { flat.extend_from_slice(r); }
        for r in &self.w_k { flat.extend_from_slice(r); }
        for r in &self.w_v { flat.extend_from_slice(r); }
        for r in &self.w_self { flat.extend_from_slice(r); }
        for r in &self.w_msg { flat.extend_from_slice(r); }
        for r in &self.w_pred { flat.extend_from_slice(r); }
        for r in &self.w_br { flat.extend_from_slice(r); }
        for r in &self.w_src { flat.extend_from_slice(r); }
        flat.extend_from_slice(&self.b_h);
        flat.extend_from_slice(&self.b_rel);
        for v in &self.v_rel { flat.extend_from_slice(v); }
        for v in &self.v_from { flat.extend_from_slice(v); }
        for v in &self.v_to { flat.extend_from_slice(v); }
        for v in &self.v_edge_rel { flat.extend_from_slice(v); }
        flat.extend_from_slice(&self.q_slot);
        flat.push(self.g_qk); flat.push(self.tau_qk); flat.push(self.gamma_qk);
        checksum_f64_slice(&flat)
    }

    #[inline(never)]
    fn forward_qk_pass(&self, inp: &[Vec64]) -> QKPassCache {
        let n = inp.len();
        let (mut raw_q, mut u_q, mut den_q) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut raw_k, mut u_k, mut den_k) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let (rq, uq, dq) = matvec64_unit(&self.w_q, &inp[i]);
            let (rk, uk, dk) = matvec64_unit(&self.w_k, &inp[i]);
            let mut vi = [0.0; D];
            for r in 0..D {
                let mut acc = 0.0;
                for c in 0..D { acc += self.w_v[r][c] * inp[i][c]; }
                vi[r] = acc;
            }
            raw_q.push(rq); u_q.push(uq); den_q.push(dq);
            raw_k.push(rk); u_k.push(uk); den_k.push(dk);
            v.push(vi);
        }
        let gam2 = self.gam2();
        let (mut z, mut p, mut a) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]);
        let mut msg = vec![[0.0; D]; n];
        for i in 0..n {
            for j in 0..n {
                if i == j { continue; }
                let rb = rel_bucket(j as isize - i as isize);
                let zij = self.g_qk * dot64(&u_q[i], &u_k[j]) + self.b_rel[rb] - self.tau_qk;
                let pij = zij.max(0.0);
                let aij = (pij * pij) / (pij * pij + gam2);
                let idx = i * n + j;
                z[idx] = zij; p[idx] = pij; a[idx] = aij;
                if aij > 0.0 {
                    for d in 0..D { msg[i][d] += aij * (v[j][d] + self.v_rel[rb][d]); }
                }
            }
        }
        let (mut pre, mut act, mut h, mut h_den) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let mut pr = self.b_h;
            for r in 0..D {
                let mut acc = pr[r];
                for c in 0..D { acc += self.w_self[r][c] * inp[i][c] + self.w_msg[r][c] * msg[i][c]; }
                pr[r] = acc;
            }
            let mut ac = [0.0; D];
            for r in 0..D { let rr = pr[r].max(0.0); ac[r] = rr * rr; }
            let (hi, hdi) = soft_cap64(&ac, DEFAULT_EVENT_CAP);
            pre.push(pr); act.push(ac); h.push(hi); h_den.push(hdi);
        }
        QKPassCache { inp: inp.to_vec(), raw_q, u_q, den_q, raw_k, u_k, den_k, v, z, p, a, msg, pre, act, h, h_den }
    }

    #[inline(never)]
    fn backprop_qk_pass(&self, c: &QKPassCache, g_h: &[Vec64], g_a_ext: &[f64], grad: &mut BridgeQKGrad) -> Vec<Vec64> {
        let n = c.inp.len();
        let gam2 = self.gam2();
        let mut g_inp = vec![[0.0; D]; n];
        let mut g_msg = vec![[0.0; D]; n];
        for i in 0..n {
            if !g_h[i].iter().any(|&v| v != 0.0) { continue; }
            let g_act = soft_cap64_bwd(&c.act[i], c.h_den[i], DEFAULT_EVENT_CAP, &g_h[i]);
            for r in 0..D {
                if c.pre[i][r] > 0.0 && g_act[r] != 0.0 {
                    let gp = g_act[r] * 2.0 * c.pre[i][r];
                    grad.b_h[r] += gp;
                    for col in 0..D {
                        grad.w_self[r][col] += gp * c.inp[i][col];
                        grad.w_msg[r][col] += gp * c.msg[i][col];
                        g_inp[i][col] += self.w_self[r][col] * gp;
                        g_msg[i][col] += self.w_msg[r][col] * gp;
                    }
                }
            }
        }
        let (mut g_uq, mut g_uk, mut g_v) = (vec![[0.0; D]; n], vec![[0.0; D]; n], vec![[0.0; D]; n]);
        for i in 0..n {
            let has_msg = g_msg[i].iter().any(|&v| v != 0.0);
            let has_ext = (0..n).any(|j| g_a_ext[i * n + j] != 0.0);
            if !has_msg && !has_ext { continue; }
            for j in 0..n {
                if i == j { continue; }
                let idx = i * n + j;
                let aij = c.a[idx];
                let rb = rel_bucket(j as isize - i as isize);
                let mut da = g_a_ext[idx];
                if has_msg {
                    for d in 0..D {
                        let gm = g_msg[i][d];
                        da += gm * (c.v[j][d] + self.v_rel[rb][d]);
                        if aij > 0.0 {
                            g_v[j][d] += gm * aij;
                            grad.v_rel[rb][d] += gm * aij;
                        }
                    }
                }
                if c.z[idx] > 0.0 && da != 0.0 {
                    let pij = c.p[idx];
                    let den = pij * pij + gam2;
                    let den2 = den * den;
                    let dz = da * (2.0 * pij * gam2 / den2);
                    grad.gamma_qk += da * (-2.0 * self.gamma_qk * pij * pij / den2);
                    grad.b_rel[rb] += dz;
                    grad.tau_qk += -dz;
                    grad.g_qk += dz * dot64(&c.u_q[i], &c.u_k[j]);
                    let d_dot = dz * self.g_qk;
                    for d in 0..D {
                        g_uq[i][d] += d_dot * c.u_k[j][d];
                        g_uk[j][d] += d_dot * c.u_q[i][d];
                    }
                }
            }
        }
        for i in 0..n {
            if g_v[i].iter().any(|&v| v != 0.0) {
                for r in 0..D {
                    let gv = g_v[i][r];
                    for col in 0..D { grad.w_v[r][col] += gv * c.inp[i][col]; g_inp[i][col] += self.w_v[r][col] * gv; }
                }
            }
            if g_uq[i].iter().any(|&v| v != 0.0) {
                let grq = smooth_unit64_bwd(&c.raw_q[i], c.den_q[i], &g_uq[i]);
                for r in 0..D {
                    let g = grq[r];
                    for col in 0..D { grad.w_q[r][col] += g * c.inp[i][col]; g_inp[i][col] += self.w_q[r][col] * g; }
                }
            }
            if g_uk[i].iter().any(|&v| v != 0.0) {
                let grk = smooth_unit64_bwd(&c.raw_k[i], c.den_k[i], &g_uk[i]);
                for r in 0..D {
                    let g = grk[r];
                    for col in 0..D { grad.w_k[r][col] += g * c.inp[i][col]; g_inp[i][col] += self.w_k[r][col] * g; }
                }
            }
        }
        g_inp
    }

    #[inline(never)]
    fn extract_bridge_deck_and_op(&self, ys: &[Vec64], hs: &[Vec64], a_mat: &[f64], info_w: &[f64], src_i: usize, tgt_m: usize) -> (Vec64, Vec64, Vec64, f64) {
        let n = ys.len();
        let mut deck = [0.0; D];
        for k in 0..n {
            if k == src_i || k == tgt_m { continue; }
            let s_ik = 0.5 * (a_mat[src_i * n + k] + a_mat[k * n + src_i]);
            let s_mk = 0.5 * (a_mat[tgt_m * n + k] + a_mat[k * n + tgt_m]);
            let wk = ((s_ik * s_mk + EPS_BR).sqrt() - SQRT_EPS_BR) * info_w[k];
            if wk > 0.0 {
                let rb_from = rel_bucket(k as isize - src_i as isize);
                let rb_to = rel_bucket(tgt_m as isize - k as isize);
                for d in 0..D {
                    deck[d] += wk * (ys[k][d] + hs[k][d] + self.v_from[rb_from][d] + self.v_to[rb_to][d]);
                }
            }
        }
        let rb_edge = rel_bucket(tgt_m as isize - src_i as isize);
        let mut raw_r = self.v_edge_rel[rb_edge];
        for row in 0..D {
            let mut acc = raw_r[row];
            for col in 0..D { acc += self.w_br[row][col] * deck[col]; }
            raw_r[row] = acc;
        }
        let (r_vec, den_r) = smooth_unit64(&raw_r);
        (deck, raw_r, r_vec, den_r)
    }

    fn apply_unary_bridge_eq(&self, r_vec: &Vec64, y_src: &Vec64) -> (Vec64, Vec64, Vec64, f64) {
        let mut x_vec = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D { acc += self.w_src[row][col] * y_src[col]; }
            x_vec[row] = acc;
        }
        let mut raw_eq = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut sum = 0.0;
                for b in 0..S { sum += r_vec[a * S + b] * x_vec[b * S + c]; }
                raw_eq[a * S + c] = sum;
            }
        }
        let (u_eq, den_eq) = smooth_unit64(&raw_eq);
        (x_vec, raw_eq, u_eq, den_eq)
    }

    /// Unlabeled self-prediction error on a single token (used for Saturation Drift Sensor & Context Progress!)
    fn slot_error(&self, ys: &[Vec64], pos: usize) -> f64 {
        let mut inp = ys.to_vec();
        inp[pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[pos]);
        1.0 - dot64(&u_pred, &ys[pos])
    }

    /// Unlabeled Context Self-Progress on unmasked tokens of `S` (excludes `skip_pos` so ZERO peeking at RK-3 target!):
    /// Measures how much closer to `y_t` this shell moves the slot compared to mean background (`cos(pred, y_t)`).
    fn context_self_progress(&self, ys: &[Vec64], probes: &[usize]) -> f64 {
        if probes.is_empty() { return 0.0; }
        let mut sum_fit = 0.0;
        for &t in probes {
            sum_fit += 1.0 - self.slot_error(ys, t);
        }
        sum_fit / (probes.len() as f64)
    }

    /// ZERO-<MASK> Relational Bridge Narrowing-Progress `ΔProgress_b(S, sp -> op)`:
    /// Measures how sharply `M_{r_b} · X_sp` narrows onto `y_op` ABOVE the other words in the SAME sentence
    /// (`cos(u_eq, y_op) - mean_{t != sp, op} cos(u_eq, y_t)`), preventing blurry high-mean cones from beating sharp specialists!
    fn unmasked_bridge_and_progress(&self, ys: &[Vec64], info_w: &[f64], sp: usize, op: usize) -> (Vec64, f64, bool) {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        let r = self.extract_bridge_deck_and_op(ys, &p2.h, &p2.a, info_w, sp, op).2;
        let (_, _, u_eq, _) = self.apply_unary_bridge_eq(&r, &ys[sp]);
        let tgt_sim = dot64(&u_eq, &ys[op]);
        let (mut bg_sum, mut bg_cnt) = (0.0, 0usize);
        for t in 0..ys.len() {
            if t != sp && t != op {
                bg_sum += dot64(&u_eq, &ys[t]);
                bg_cnt += 1;
            }
        }
        let bg_mean = if bg_cnt > 0 { bg_sum / (bg_cnt as f64) } else { 0.0 };
        let delta_progress = tgt_sim - bg_mean; // True range-narrowing sharpness (`排除法缩范围推进量`)!

        // Also check RK-2 direct+2hop QK link beat
        let n = ys.len();
        let a_mat = &p2.a;
        let link_sc = |u: usize, v: usize| -> f64 {
            let dir = 0.5 * (a_mat[u * n + v] + a_mat[v * n + u]);
            let mut b2 = 0.0f64;
            for k in 0..n {
                if k == u || k == v { continue; }
                let s1 = 0.5 * (a_mat[u * n + k] + a_mat[k * n + u]);
                let s2 = 0.5 * (a_mat[v * n + k] + a_mat[k * n + v]);
                b2 = b2.max((s1 * s2).sqrt());
            }
            dir + b2
        };
        let so = link_sc(sp, op);
        let (mut sum_o, mut cnt_o) = (0.0, 0usize);
        for u in 0..n {
            for v in (u + 1)..n {
                if !((u == sp && v == op) || (u == op && v == sp)) { sum_o += link_sc(u, v); cnt_o += 1; }
            }
        }
        let beat = cnt_o > 0 && so > sum_o / (cnt_o as f64);
        (r, delta_progress, beat)
    }

    /// Pure semantic bridge operator `W_br · deck` (strips constant positional bucket bias `v_edge_rel[rb_edge]`,
    /// exposing pure relational semantics without distance-bucket DC offset!).
    fn unmasked_semantic_bridge(&self, ys: &[Vec64], info_w: &[f64], sp: usize, op: usize) -> Vec64 {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        let (deck, _, _, _) = self.extract_bridge_deck_and_op(ys, &p2.h, &p2.a, info_w, sp, op);
        let mut raw_sem = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D { acc += self.w_br[row][col] * deck[col]; }
            raw_sem[row] = acc;
        }
        smooth_unit64(&raw_sem).0
    }

    #[inline(never)]
    fn rotating_bridge_loss_and_grad(
        &self,
        ys: &[Vec64],
        info_w: &[f64],
        targets: &[usize],
        anchors_per_target: &[Vec<usize>],
        negs_per_target: &[Vec<Vec64>],
    ) -> Box<BridgeQKGrad> {
        let n = ys.len();
        let r_cnt = targets.len();
        let mut grad = BridgeQKGrad::zero_box();
        if r_cnt == 0 || n < 2 { return grad; }

        let mut s_cur: Vec<Vec64> = ys.to_vec();
        let mut step_caches = Vec::with_capacity(r_cnt);
        for r in 0..r_cnt {
            let m_pos = targets[r];
            let mut inp = s_cur.clone();
            inp[m_pos] = self.q_slot;
            let pass = self.forward_qk_pass(&inp);
            let (raw_pred, u_pred, den_pred) = matvec64_unit(&self.w_pred, &pass.h[m_pos]);
            let gold = &ys[m_pos];
            let negs = &negs_per_target[r];
            let has_bridges = !anchors_per_target[r].is_empty();
            let w_slot = (if has_bridges { 0.55 } else { 1.0 }) / ((r_cnt * negs.len().max(1)) as f64);

            let s_pos = dot64(&u_pred, gold);
            let mut d_u_pred = [0.0; D];
            for neg in negs {
                let gap = 0.55 - (s_pos - dot64(&u_pred, neg));
                if gap > 0.0 {
                    let k = w_slot * gap;
                    for d in 0..D { d_u_pred[d] += -k * gold[d] + k * neg[d]; }
                }
            }

            let mut bridges = Vec::with_capacity(anchors_per_target[r].len());
            if has_bridges {
                let n_br = anchors_per_target[r].len();
                let w_br_loss = 0.45 / ((r_cnt * n_br * (negs.len() + 1)) as f64);
                for &src_i in &anchors_per_target[r] {
                    if src_i == m_pos || src_i >= n { continue; }
                    let (deck, raw_r, r_vec, den_r) = self.extract_bridge_deck_and_op(ys, &pass.h, &pass.a, info_w, src_i, m_pos);
                    let (x_vec, raw_eq, u_eq, den_eq) = self.apply_unary_bridge_eq(&r_vec, &ys[src_i]);
                    let sp_eq = dot64(&u_eq, gold);
                    let mut d_u_eq = [0.0; D];
                    for neg in negs.iter().chain(std::iter::once(&ys[src_i])) {
                        let gap = 0.55 - (sp_eq - dot64(&u_eq, neg));
                        if gap > 0.0 {
                            let k = w_br_loss * gap;
                            for d in 0..D { d_u_eq[d] += -k * gold[d] + k * neg[d]; }
                        }
                    }
                    bridges.push(BridgeCache { src_i, tgt_m: m_pos, deck, raw_r, r_vec, den_r, x_vec, raw_eq, den_eq, d_u_eq });
                }
            }

            let mut s_next = pass.h.clone();
            for d in 0..D { s_next[m_pos][d] = 0.5 * ys[m_pos][d] + 0.5 * pass.h[m_pos][d]; }
            s_cur = s_next;
            step_caches.push(StepCache { m_pos, pass, raw_pred, den_pred, d_u_pred, bridges });
        }

        let mut g_s_carry = vec![[0.0; D]; n];
        for r in (0..r_cnt).rev() {
            let sc = &step_caches[r];
            let m_pos = sc.m_pos;
            let mut g_h = vec![[0.0; D]; n];
            let mut g_a_ext = vec![0.0; n * n];
            if r + 1 < r_cnt {
                for t in 0..n {
                    let mult = if t == m_pos { 0.5 } else { 1.0 };
                    for d in 0..D { g_h[t][d] += mult * g_s_carry[t][d]; }
                }
            }
            if sc.d_u_pred.iter().any(|&v| v != 0.0) {
                let gr_p = smooth_unit64_bwd(&sc.raw_pred, sc.den_pred, &sc.d_u_pred);
                for row in 0..D {
                    let g = gr_p[row];
                    for col in 0..D { grad.w_pred[row][col] += g * sc.pass.h[m_pos][col]; g_h[m_pos][col] += self.w_pred[row][col] * g; }
                }
            }
            for bc in &sc.bridges {
                if !bc.d_u_eq.iter().any(|&v| v != 0.0) { continue; }
                let g_raw_eq = smooth_unit64_bwd(&bc.raw_eq, bc.den_eq, &bc.d_u_eq);
                let (mut g_r_vec, mut g_x_vec) = ([0.0; D], [0.0; D]);
                for a in 0..S {
                    for c in 0..S {
                        let g = g_raw_eq[a * S + c];
                        for b in 0..S {
                            g_r_vec[a * S + b] += g * bc.x_vec[b * S + c];
                            g_x_vec[b * S + c] += g * bc.r_vec[a * S + b];
                        }
                    }
                }
                for row in 0..D {
                    let gx = g_x_vec[row];
                    for col in 0..D { grad.w_src[row][col] += gx * ys[bc.src_i][col]; }
                }
                let g_raw_r = smooth_unit64_bwd(&bc.raw_r, bc.den_r, &g_r_vec);
                let rb_edge = rel_bucket(bc.tgt_m as isize - bc.src_i as isize);
                let mut g_deck = [0.0; D];
                for row in 0..D {
                    let gr = g_raw_r[row];
                    grad.v_edge_rel[rb_edge][row] += gr;
                    for col in 0..D { grad.w_br[row][col] += gr * bc.deck[col]; g_deck[col] += self.w_br[row][col] * gr; }
                }
                for k in 0..n {
                    if k == bc.src_i || k == bc.tgt_m { continue; }
                    let s_ik = 0.5 * (sc.pass.a[bc.src_i * n + k] + sc.pass.a[k * n + bc.src_i]);
                    let s_mk = 0.5 * (sc.pass.a[bc.tgt_m * n + k] + sc.pass.a[k * n + bc.tgt_m]);
                    let sqrt_p = (s_ik * s_mk + EPS_BR).sqrt();
                    let ik = info_w[k];
                    let wk = (sqrt_p - SQRT_EPS_BR) * ik;
                    let rb_from = rel_bucket(k as isize - bc.src_i as isize);
                    let rb_to = rel_bucket(bc.tgt_m as isize - k as isize);
                    let mut d_wk = 0.0;
                    for d in 0..D {
                        let gd = g_deck[d];
                        d_wk += gd * (ys[k][d] + sc.pass.h[k][d] + self.v_from[rb_from][d] + self.v_to[rb_to][d]);
                        if wk > 0.0 {
                            g_h[k][d] += wk * gd;
                            grad.v_from[rb_from][d] += wk * gd;
                            grad.v_to[rb_to][d] += wk * gd;
                        }
                    }
                    let d_prod = (d_wk * ik) * (0.5 / sqrt_p);
                    g_a_ext[bc.src_i * n + k] += 0.5 * d_prod * s_mk;
                    g_a_ext[k * n + bc.src_i] += 0.5 * d_prod * s_mk;
                    g_a_ext[bc.tgt_m * n + k] += 0.5 * d_prod * s_ik;
                    g_a_ext[k * n + bc.tgt_m] += 0.5 * d_prod * s_ik;
                }
            }
            let g_inp = self.backprop_qk_pass(&sc.pass, &g_h, &g_a_ext, &mut grad);
            for d in 0..D { grad.q_slot[d] += g_inp[m_pos][d]; }
            g_s_carry = vec![[0.0; D]; n];
            for t in 0..n { if t != m_pos { g_s_carry[t] = g_inp[t]; } }
        }
        grad
    }

    fn apply_grad(&mut self, g: &BridgeQKGrad, lr: f64, wd: f64) {
        assert!(!self.frozen, "0-bit freeze violated!");
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for b in 0..NUM_REL_BUCKETS {
            self.b_rel[b] = (self.b_rel[b] * keep - lr * 1.5 * clip(g.b_rel[b])).clamp(-2.0, 3.0);
            for d in 0..D {
                self.v_rel[b][d] = self.v_rel[b][d] * keep - lr * clip(g.v_rel[b][d]);
                self.v_from[b][d] = self.v_from[b][d] * keep - lr * clip(g.v_from[b][d]);
                self.v_to[b][d] = self.v_to[b][d] * keep - lr * clip(g.v_to[b][d]);
                self.v_edge_rel[b][d] = self.v_edge_rel[b][d] * keep - lr * clip(g.v_edge_rel[b][d]);
            }
        }
        for i in 0..D {
            self.b_h[i] = self.b_h[i] * keep - lr * clip(g.b_h[i]);
            self.q_slot[i] = self.q_slot[i] * keep - lr * clip(g.q_slot[i]);
            for j in 0..D {
                self.w_q[i][j] = self.w_q[i][j] * keep - lr * clip(g.w_q[i][j]);
                self.w_k[i][j] = self.w_k[i][j] * keep - lr * clip(g.w_k[i][j]);
                self.w_v[i][j] = self.w_v[i][j] * keep - lr * clip(g.w_v[i][j]);
                self.w_self[i][j] = self.w_self[i][j] * keep - lr * clip(g.w_self[i][j]);
                self.w_msg[i][j] = self.w_msg[i][j] * keep - lr * clip(g.w_msg[i][j]);
                self.w_pred[i][j] = self.w_pred[i][j] * keep - lr * clip(g.w_pred[i][j]);
                self.w_br[i][j] = self.w_br[i][j] * keep - lr * clip(g.w_br[i][j]);
                self.w_src[i][j] = self.w_src[i][j] * keep - lr * clip(g.w_src[i][j]);
            }
        }
        self.g_qk = (self.g_qk - lr * 1.5 * clip(g.g_qk)).clamp(0.1, 10.0);
        self.tau_qk = (self.tau_qk - lr * 1.5 * clip(g.tau_qk)).clamp(-1.0, 3.0);
        self.gamma_qk = (self.gamma_qk - lr * 1.5 * clip(g.gamma_qk)).clamp(0.10, 1.5);
    }

    fn predict_slot_and_bridge(&self, ys: &[Vec64], info_w: &[f64], m_pos: usize, anchor_i: Option<usize>) -> (Vec64, Vec64) {
        let mut inp = ys.to_vec();
        inp[m_pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[m_pos]);
        let u_eq = if let Some(ai) = anchor_i {
            let (_, _, r_vec, _) = self.extract_bridge_deck_and_op(ys, &p1.h, &p1.a, info_w, ai, m_pos);
            self.apply_unary_bridge_eq(&r_vec, &ys[ai]).2
        } else {
            u_pred
        };
        (u_pred, u_eq)
    }
}

// ============================================================================
// PART C: HIERARCHICAL MULTI-HOP RELAY & CLOSED-LOOP FOLDING ENGINE (`L1 -> L2` => `H1`)
// ============================================================================
#[derive(Clone)]
struct FactLink {
    src: String,
    dst: String,
    clause: String,
    gl8_op: Mat8, // Invertible `8×8` operator derived from frozen `Token-QK + 8×8 Bridge`!
    raw_br: Vec64,
}

struct LowerMatrixSpace {
    name: &'static str,
    links: Vec<FactLink>,
    frozen: bool,
}

impl LowerMatrixSpace {
    fn new(name: &'static str) -> Self {
        Self { name, links: Vec::new(), frozen: false }
    }
    fn freeze(&mut self) { self.frozen = true; }
}

struct HigherFoldedMatrix {
    /// Each folded shortcut compiles a verified 2-hop composition `M_comp = M_2 · M_1` into a single
    /// 1-step operator along with its structural trigger signature `(r1_proto, r2_proto)`.
    folded_ops: Vec<(String, Mat8, Vec64, Vec64)>,
}

#[test]
fn exp_observe_progress_saturation_and_folding_phenomena() {
    println!("\n===========================================================================");
    println!("  [两大物理尺子现象观测实验]");
    println!("  现象A: 连续流式语料「饱和度自动回滚冻结与长新壳」(无硬编码切分点)");
    println!("  现象B: 推理「推进量 ΔProgress」筛选矩阵 (全亮 vs Top-1早停 vs 自适应1~K壳)");
    println!("  现象C: 跨矩阵2跳接力(L1→排除L1→L2)闭环折叠进高层H1 (2跳→1步直出!)");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load Unfamiliar `《史记》` Blind Suite
    struct FactSent { raw: String, toks: Vec<String>, subj: String, obj: String, fam: &'static str }
    let mut all_facts = Vec::new();
    let mut seen_f = FxHashSet::default();
    let units_raw = fs::read_to_string(workspace_data_path("shiji/units/shiji_units_merged_173.jsonl"))
        .expect("read shiji_units_merged_173.jsonl");
    for ln in units_raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let fam = audit_relation_family(f["relation_type"].as_str().unwrap_or(""));
            if fam == "OTHER" { continue; }
            let subj = f["roles"]["subject"].as_str().unwrap_or("").trim();
            let obj = f["roles"]["object"].as_str().unwrap_or("").trim();
            let quote = f["evidence"]["quote"].as_str().unwrap_or("").replace(' ', "");
            if subj.is_empty() || obj.is_empty() { continue; }
            if let Some(sent) = split_sentences(&quote)
                .into_iter()
                .find(|s| s.contains(subj) && s.contains(obj) && s.chars().count() >= 8)
            {
                if seen_f.insert(sent.clone()) {
                    let toks = seg_zh(&jb, &sent);
                    if (4..=28).contains(&toks.len()) {
                        all_facts.push(FactSent { raw: sent, toks, subj: subj.to_string(), obj: obj.to_string(), fam });
                    }
                }
            }
        }
    }
    let bal_facts: Vec<&FactSent> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK").collect();

    let mut shiji_leak = FxHashSet::default();
    for f in &all_facts { add_leak_windows(&f.raw, &mut shiji_leak); }
    let shiji_txt = fs::read_to_string(workspace_data_path("shiji/sentences/shiji_sentences.txt"))
        .expect("read shiji_sentences.txt");
    let mut shiji_eval_sents: Vec<Vec<String>> = Vec::new();
    for ln in shiji_txt.lines().take(2_000) {
        let t = ln.trim();
        if t.chars().count() >= 14 && t.chars().count() <= 45 {
            add_leak_windows(t, &mut shiji_leak);
            let ws = seg_zh(&jb, t);
            if (6..=20).contains(&ws.len()) && shiji_eval_sents.len() < 400 {
                shiji_eval_sents.push(ws);
            }
        }
    }

    // 2. Build a CONTINUOUS 45,000-sentence Modern Clean Stream (Encyclopedia -> Stories -> Commonsense -> Q&A)
    //    NOTE: The model is NOT told where domain shifts happen! It must detect saturation ITSELF!
    let mut stream: Vec<Vec<String>> = Vec::with_capacity(46_000);
    let mut seen_s = FxHashSet::default();
    let try_push = |s: &str, cap: usize, dst: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>| {
        if dst.len() >= cap { return; }
        if mentions_forbidden_shiji(s) || is_forum_noise(s) || hits_leak(s, &shiji_leak) { return; }
        let ws = seg_zh(&jb, s);
        if (6..=20).contains(&ws.len()) && seen_s.insert(ws.join("")) {
            dst.push(ws);
        }
    };
    // Segment 1 (~12.5k): Wikipedia CMRC + Youth Encyc
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if stream.len() >= 11_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !sc.insert(txt.to_string()) || mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { continue; }
            for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 11_000, &mut stream, &mut seen_s); }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("multidomain_washed/youth_encyc_segmented.txt")) {
        for ln in raw.lines() {
            if stream.len() >= 14_000 { break; }
            for s in split_sentences(&ln.replace(' ', "")) { try_push(&s, 14_000, &mut stream, &mut seen_s); }
        }
    }
    let mark_encyc_end = stream.len();

    // Segment 2 (~12k): C3 Stories & Dialogues
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if stream.len() >= 26_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !sc.insert(txt.to_string()) || mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { continue; }
            for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 26_000, &mut stream, &mut seen_s); }
        }
    }
    let mark_c3_end = stream.len();

    // Segment 3 (~9k): WikiHow + Life Tips
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            if stream.len() >= 29_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            for s in split_sentences(v["zh"].as_str().unwrap_or("")).into_iter().take(4) { try_push(&s, 29_000, &mut stream, &mut seen_s); }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("multidomain_washed/life_tips_segmented.txt")) {
        for ln in raw.lines() {
            if stream.len() >= 35_000 { break; }
            for s in split_sentences(&ln.replace(' ', "")) { try_push(&s, 35_000, &mut stream, &mut seen_s); }
        }
    }
    let mark_life_end = stream.len();

    // Segment 4 (~10k): BaikeQA everyday Q&A
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if stream.len() >= 45_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if ans.chars().count() < 16 || ans.chars().count() > 260 || mentions_forbidden_shiji(ans) || is_forum_noise(ans) { continue; }
            for s in split_sentences(ans).into_iter().take(2) {
                if (10..=36).contains(&s.chars().count()) { try_push(&s, 45_000, &mut stream, &mut seen_s); }
            }
        }
    }
    let total_n = stream.len();

    // Shared frozen hybrid word+char converter
    let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
    let mut word_conv = WholeSentenceConverter::new(9201);
    let mut char_conv = WholeSentenceConverter::new(9202);
    let (mut w_enc, mut c_enc) = (Vec::with_capacity(total_n), Vec::with_capacity(total_n));
    for s in &stream {
        w_enc.push(word_conv.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 { c_enc.push(char_conv.encode_strings_mut(&chs)); }
        let u: FxHashSet<&str> = s.iter().map(|w| w.as_str()).collect();
        for w in u { *word_df.entry(w.to_string()).or_insert(0) += 1; }
    }
    word_conv.train_corpus(&w_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    word_conv.freeze();
    char_conv.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv.freeze();

    let df_cut = ((total_n as f64) * 0.08) as usize;
    let is_kw = |w: &str| { let d = *word_df.get(w).unwrap_or(&0); d >= 2 && d <= df_cut.max(20) };
    let is_glue = |w: &str| *word_df.get(w).unwrap_or(&0) > df_cut.max(20);
    let info_for = |toks: &[String]| -> Vec<f64> {
        toks.iter().map(|w| bandpass_rel_weight(*word_df.get(w.as_str()).unwrap_or(&0), total_n)).collect()
    };

    let ys_all: Vec<Vec<Vec64>> = stream.iter().map(|s| convert_clause_hybrid(&word_conv, &char_conv, s)).collect();
    let iw_all: Vec<Vec<f64>> = stream.iter().map(|s| info_for(s)).collect();
    let (mut kw_pool, mut glue_pool) = (Vec::new(), Vec::new());
    for (si, s) in stream.iter().enumerate() {
        for (ti, w) in s.iter().enumerate() {
            if is_kw(w) { kw_pool.push(ys_all[si][ti]); }
            else if is_glue(w) { glue_pool.push(ys_all[si][ti]); }
        }
    }

    // ========================================================================
    // PHENOMENON A: Unsupervised Saturation-Triggered Rollback, `0-bit` Freeze & Shell Spawning!
    //   The model receives a CONTINUOUS 45k stream (`2,500`-sentence chunks) with ZERO domain tags!
    //   True hidden domain shifts are at 14,000 (Encyc->C3), 26,000 (C3->Life), 35,000 (Life->BaikeQA).
    //   Watch WHERE the model's OWN self-anchor forgetting drift triggers saturation!
    // ========================================================================
    println!("\n  ==================== [现象 A · 连续45,000句流式学习：饱和度自动探测与长新壳] ====================");
    println!("  (隐藏真实语域切换点: 百科结束={} | 对话结束={} | 常识结束={} | 问答结束={} — 模型完全不知情!)",
        mark_encyc_end, mark_c3_end, mark_life_end, total_n);

    let train_chunk = |blk: &mut RotatingMaskBridgeOp64, start: usize, end: usize, lr: f64, rng: &mut Rng64| {
        for _ep in 0..2 {
            let mut order: Vec<usize> = (start..end).collect();
            for i in (1..order.len()).rev() { let j = rng.usize_below(i + 1); order.swap(i, j); }
            for &si in &order {
                let s = &stream[si];
                let ys = &ys_all[si];
                let iw = &iw_all[si];
                let kw_all: Vec<usize> = (0..s.len()).filter(|&t| is_kw(&s[t])).collect();
                let glue_all: Vec<usize> = (0..s.len()).filter(|&t| is_glue(&s[t])).collect();
                if kw_all.len() < 2 { continue; }
                let mut kw_pick = kw_all.clone();
                for i in (1..kw_pick.len()).rev() { let j = rng.usize_below(i + 1); kw_pick.swap(i, j); }
                let mut targets: Vec<usize> = kw_pick.into_iter().take(3).collect();
                let mut is_g = vec![false; targets.len()];
                if !glue_all.is_empty() && !glue_pool.is_empty() && rng.uniform() < 0.42 {
                    let gp = glue_all[rng.usize_below(glue_all.len())];
                    if targets.len() == 3 { targets[2] = gp; is_g[2] = true; } else { targets.push(gp); is_g.push(true); }
                }
                let (mut anchors, mut negs) = (Vec::with_capacity(targets.len()), Vec::with_capacity(targets.len()));
                for (idx, &m_pos) in targets.iter().enumerate() {
                    if is_g[idx] {
                        anchors.push(Vec::new());
                        negs.push((0..5).map(|_| glue_pool[rng.usize_below(glue_pool.len())]).collect());
                    } else {
                        let mut cands: Vec<usize> = kw_all.iter().copied().filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                        if cands.is_empty() {
                            cands = kw_all.iter().copied().filter(|&k| k != m_pos).collect();
                            cands.sort_by_key(|&k| k.abs_diff(m_pos));
                        } else {
                            for i in (1..cands.len()).rev() { let j = rng.usize_below(i + 1); cands.swap(i, j); }
                        }
                        cands.truncate(2);
                        anchors.push(cands);
                        negs.push((0..5).map(|_| kw_pool[rng.usize_below(kw_pool.len())]).collect());
                    }
                }
                let grad = blk.rotating_bridge_loss_and_grad(ys, iw, &targets, &anchors, &negs);
                blk.apply_grad(&grad, lr, 5e-4);
            }
        }
    };

    let eval_anchor_err = |blk: &RotatingMaskBridgeOp64, anchor_sents: &[(usize, usize)]| -> f64 {
        if anchor_sents.is_empty() { return 1.0; }
        let mut s = 0.0;
        for &(si, pos) in anchor_sents {
            s += blk.slot_error(&ys_all[si], pos);
        }
        s / (anchor_sents.len() as f64)
    };

    let pick_anchors = |start: usize, end: usize| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for si in (start..end).step_by(12) {
            if let Some(p) = (0..stream[si].len()).find(|&t| is_kw(&stream[si][t])) {
                out.push((si, p));
                if out.len() >= 120 { break; }
            }
        }
        out
    };

    let mut frozen_shells: Vec<Box<RotatingMaskBridgeOp64>> = Vec::new();
    let mut frozen_cks: Vec<u64> = Vec::new();
    let mut spawn_points: Vec<usize> = vec![0];

    let mut active = RotatingMaskBridgeOp64::new(9300);
    let mut best_snap = active.clone();
    let mut active_anchors = pick_anchors(0, 2_500.min(total_n));
    let mut min_anchor_err = f64::INFINITY;
    let mut chunks_in_active = 0usize;
    let mut rng_tr = Rng64::new(9301);

    let chunk_size = 2_500usize;
    let delta_sat = 0.018f64; // Pure physical crowding-drift threshold: when anchor error rises > +0.018 above peak -> SATURATED!
    let mut cur = 0usize;
    while cur < total_n {
        let end = (cur + chunk_size).min(total_n);
        train_chunk(&mut active, cur, end, 0.014, &mut rng_tr);
        chunks_in_active += 1;
        let a_err = eval_anchor_err(&active, &active_anchors);
        let drift = if min_anchor_err.is_finite() { a_err - min_anchor_err } else { 0.0 };

        if a_err < min_anchor_err {
            min_anchor_err = a_err;
            best_snap = active.clone();
        }
        println!(
            "    [流进度 {:>5} 句 | 当前壳 B_{}] 自锚点误差={:.4} (历史最佳={:.4}, 拥挤漂移={:+.4})",
            end, frozen_shells.len(), a_err, min_anchor_err, drift
        );

        // Unsupervised Saturation Trigger (must have matured >= 3 chunks = 7,500 sents, max 4 shells)
        if chunks_in_active >= 3 && drift > delta_sat && frozen_shells.len() < 3 {
            println!(
                "    ★ [触发饱和!] B_{} 在第 {} 句检测到旧锚点遗忘漂移 {:+.4} > {:.3} -> 回滚峰值快照 & 0-bit冻结 B_{} -> 继承坐标系长出 B_{}!",
                frozen_shells.len(), end, drift, delta_sat, frozen_shells.len(), frozen_shells.len() + 1
            );
            best_snap.freeze();
            frozen_cks.push(best_snap.checksum());
            let mut next_child = best_snap.clone();
            next_child.frozen = false;
            frozen_shells.push(best_snap);

            // Spawn child shell on the SAME triggering chunk that overflowed the parent!
            active = next_child;
            active_anchors = pick_anchors(cur, end);
            train_chunk(&mut active, cur, end, 0.014, &mut rng_tr);
            min_anchor_err = eval_anchor_err(&active, &active_anchors);
            best_snap = active.clone();
            chunks_in_active = 1;
            spawn_points.push(cur);
        }
        cur = end;
    }
    // Freeze final mature shell
    active.freeze();
    frozen_cks.push(active.checksum());
    frozen_shells.push(active);

    for (bi, (b, &ck)) in frozen_shells.iter().zip(&frozen_cks).enumerate() {
        assert!(b.frozen && b.checksum() == ck, "Shell B_{} failed 0-bit freeze!", bi);
    }
    println!(
        "  [现象 A 汇总] 模型自主长出 {} 个 0-bit 冻结壳 | 自动切壳点={:?} (对比隐藏语域点=[0, {}, {}, {}]) | 遗忘率=0.0000%",
        frozen_shells.len(), spawn_points, mark_encyc_end, mark_c3_end, mark_life_end
    );

    // ========================================================================
    // PHENOMENON B: Inference by `ΔProgress` (推进量) on Unfamiliar `《史记》`!
    //   Compares:
    //     1. Naive All-Shells Equal (`所有壳等权同亮`)
    //     2. Top-1 Max-Progress Early-Stop (`最大推进量单壳直出`)
    //     3. Adaptive Sparse Progress Gate (`按推进量阈值自选 1~K 壳`)
    // ========================================================================
    println!("\n  ==================== [现象 B · 陌生《史记》推理：按「推进量 ΔProgress」排除与早停] ====================");
    let k_shells = frozen_shells.len();

    // Precompute per-shell `(r, delta_progress, beat)` on `bal_facts` (RK-1B)
    let mut bal_shell_res: Vec<Option<Vec<(Vec64, f64, bool)>>> = Vec::with_capacity(bal_facts.len());
    for f in &bal_facts {
        let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else {
            bal_shell_res.push(None);
            continue;
        };
        if sp == op { bal_shell_res.push(None); continue; }
        let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
        let iw = info_for(&f.toks);
        let res: Vec<(Vec64, f64, bool)> = frozen_shells
            .iter()
            .map(|b| b.unmasked_bridge_and_progress(&ys, &iw, sp, op))
            .collect();
        bal_shell_res.push(Some(res));
    }

    let query_progress_weights = |res: &[(Vec64, f64, bool)], margin: f64| -> (Vec<f64>, usize, usize) {
        let mut max_p = f64::NEG_INFINITY;
        let mut best_b = 0usize;
        for (bi, &(_, dp, _)) in res.iter().enumerate() {
            if dp > max_p { max_p = dp; best_b = bi; }
        }
        let thresh = max_p - margin;
        let mut ws = vec![0.0; res.len()];
        let mut active_cnt = 0usize;
        let mut w_sum = 0.0;
        for (bi, &(_, dp, _)) in res.iter().enumerate() {
            let z = (dp - thresh).max(0.0);
            if z > 0.0 || bi == best_b {
                let g = z * z + if bi == best_b { 1e-4 } else { 0.0 };
                ws[bi] = g;
                w_sum += g;
                active_cnt += 1;
            }
        }
        if w_sum > 1e-12 {
            for w in &mut ws { *w /= w_sum; }
        }
        (ws, active_cnt, best_b)
    };
    let score_by_query_shells = |ws: &[f64], qi: &[(Vec64, f64, bool)], cand: &[(Vec64, f64, bool)]| -> f64 {
        let mut s = 0.0;
        for (bi, &w) in ws.iter().enumerate() {
            if w > 0.0 {
                s += w * cos64(&qi[bi].0, &cand[bi].0);
            }
        }
        s
    };

    let (mut r1_all, mut r1_top1, mut r1_adapt, mut r1_tot) = (0usize, 0usize, 0usize, 0usize);
    let mut r1_top1_dist = vec![0usize; k_shells];
    let mut r1_adapt_active_sum = 0usize;
    let mut r1_solo = vec![0usize; k_shells];

    for i in 0..bal_facts.len() {
        let Some(ref res_i) = bal_shell_res[i] else { continue };
        let fi = bal_facts[i];
        let peers: Vec<usize> = (0..bal_facts.len()).filter(|&j| {
            j != i && bal_shell_res[j].is_some()
                && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj
                && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj
        }).collect();
        if !peers.iter().any(|&j| bal_facts[j].fam == fi.fam) { continue; }
        r1_tot += 1;

        // Per-shell solo check (for transparent observation!)
        for bi in 0..k_shells {
            let best = *peers.iter().max_by(|&&a, &&b| {
                cos64(&res_i[bi].0, &bal_shell_res[a].as_ref().unwrap()[bi].0)
                    .partial_cmp(&cos64(&res_i[bi].0, &bal_shell_res[b].as_ref().unwrap()[bi].0))
                    .unwrap()
            }).unwrap();
            if bal_facts[best].fam == fi.fam { r1_solo[bi] += 1; }
        }

        // Mode 1: All-shells equal concatenation
        let cat_all = |r: &[(Vec64, f64, bool)]| -> Vec<f64> {
            let mut v = Vec::with_capacity(k_shells * D);
            for (rv, _, _) in r { v.extend_from_slice(rv); }
            v
        };
        let va_i = cat_all(res_i);
        let b_all = *peers.iter().max_by(|&&a, &&b| {
            cos_slice(&va_i, &cat_all(bal_shell_res[a].as_ref().unwrap()))
                .partial_cmp(&cos_slice(&va_i, &cat_all(bal_shell_res[b].as_ref().unwrap())))
                .unwrap()
        }).unwrap();
        if bal_facts[b_all].fam == fi.fam { r1_all += 1; }

        // Mode 2: Top-1 Max-Progress Shell Early-Stop (query picks `b*` strictly from `ΔProgress`, compares inside `b*`!)
        let (_, _, best_b) = query_progress_weights(res_i, 0.0);
        r1_top1_dist[best_b] += 1;
        let b_top1 = *peers.iter().max_by(|&&a, &&b| {
            cos64(&res_i[best_b].0, &bal_shell_res[a].as_ref().unwrap()[best_b].0)
                .partial_cmp(&cos64(&res_i[best_b].0, &bal_shell_res[b].as_ref().unwrap()[best_b].0))
                .unwrap()
        }).unwrap();
        if bal_facts[b_top1].fam == fi.fam { r1_top1 += 1; }

        // Mode 3: Query-Directed Adaptive Sparse Progress Gate (`max_p - 0.06`: keeps 1 shell when 1 dominates, 2+ when close;
        //         every active shell scores strictly inside its OWN coordinate space, ZERO cross-shell vector mixing!)
        let (ws_i, act_cnt, _) = query_progress_weights(res_i, 0.06);
        r1_adapt_active_sum += act_cnt;
        let b_ad = *peers.iter().max_by(|&&a, &&b| {
            let sa = score_by_query_shells(&ws_i, res_i, bal_shell_res[a].as_ref().unwrap());
            let sb = score_by_query_shells(&ws_i, res_i, bal_shell_res[b].as_ref().unwrap());
            sa.partial_cmp(&sb).unwrap()
        }).unwrap();
        if bal_facts[b_ad].fam == fi.fam { r1_adapt += 1; }
    }

    // RK-4 (`{a,b,c,d}` vs `{a,b,c,e}` 8 minimal pairs) under All-Equal vs Top-1 Progress vs Adaptive Progress!
    let triplets = [
        ("1.亲属vs否定", "周武王是西伯昌的儿子", "周武王", "西伯昌", "顷襄王是楚怀王的长子", "顷襄王", "楚怀王", "周武王不是西伯昌的儿子", "周武王", "西伯昌"),
        ("2.亲属vs仇敌", "周武王是西伯昌的儿子", "周武王", "西伯昌", "汉文帝是刘邦的儿子", "汉文帝", "刘邦", "周武王是西伯昌的仇敌", "周武王", "西伯昌"),
        ("3.同字袋翻向", "周武王是西伯昌的儿子", "周武王", "西伯昌", "扶苏是嬴政的长子", "扶苏", "嬴政", "西伯昌是周武王的儿子", "周武王", "西伯昌"),
        ("4.封官vs罢免", "刘邦任命韩信为大将军", "刘邦", "韩信", "齐桓公任命管仲为相国", "齐桓公", "管仲", "刘邦罢免韩信的大将军", "刘邦", "韩信"),
        ("5.主动vs被动", "韩信在潍水击败龙且", "韩信", "龙且", "卫青在漠北击败单于", "卫青", "单于", "韩信在潍水被龙且击败", "韩信", "龙且"),
        ("6.籍贯vs离开", "李斯是楚国上蔡人", "李斯", "楚国", "张良是韩国贵族人", "张良", "韩国", "李斯离开楚国去秦国", "李斯", "楚国"),
        ("7.兄弟vs讨伐", "周公旦是周武王的弟弟", "周公旦", "周武王", "管叔鲜是周公旦的哥哥", "管叔鲜", "周公旦", "周公旦起兵讨伐周武王", "周公旦", "周武王"),
        ("8.别名vs杀死", "项羽又叫项籍", "项羽", "项籍", "刘邦又名刘季", "刘邦", "刘季", "项羽下令杀死项籍", "项羽", "项籍"),
    ];
    let eval_sent_shells = |sent: &str, se: &str, oe: &str| -> Vec<(Vec64, f64, bool)> {
        let toks = seg_zh(&jb, sent);
        let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
        let iw = info_for(&toks);
        let sp = find_entity_pos(&toks, se).unwrap_or(0);
        let op = find_entity_pos(&toks, oe).unwrap_or(toks.len().saturating_sub(1));
        frozen_shells.iter().map(|b| b.unmasked_bridge_and_progress(&ys, &iw, sp, op)).collect()
    };
    let (mut r4_all, mut r4_top1, mut r4_adapt) = (0usize, 0usize, 0usize);
    let mut r4_top1_dist = vec![0usize; k_shells];
    let mut r4_adapt_act_sum = 0usize;
    let mut r4_solo = vec![0usize; k_shells];
    for &(name, sa, as_, ao, sb, bs, bo, sc, cs, co) in &triplets {
        let (ra, rb, rc) = (eval_sent_shells(sa, as_, ao), eval_sent_shells(sb, bs, bo), eval_sent_shells(sc, cs, co));
        for bi in 0..k_shells {
            if cos64(&ra[bi].0, &rb[bi].0) > cos64(&ra[bi].0, &rc[bi].0) { r4_solo[bi] += 1; }
        }
        let cat = |r: &[(Vec64, f64, bool)]| r.iter().flat_map(|x| x.0).collect::<Vec<f64>>();
        if cos_slice(&cat(&ra), &cat(&rb)) > cos_slice(&cat(&ra), &cat(&rc)) { r4_all += 1; }

        let (_, _, b_star) = query_progress_weights(&ra, 0.0);
        r4_top1_dist[b_star] += 1;
        let d_top1 = cos64(&ra[b_star].0, &rb[b_star].0) - cos64(&ra[b_star].0, &rc[b_star].0);
        if d_top1 > 0.0 { r4_top1 += 1; }

        let (ws_a, act_c, _) = query_progress_weights(&ra, 0.06);
        r4_adapt_act_sum += act_c;
        let d_ad = score_by_query_shells(&ws_a, &ra, &rb) - score_by_query_shells(&ws_a, &ra, &rc);
        if d_ad > 0.0 { r4_adapt += 1; }
        let progs: Vec<String> = ra.iter().enumerate().map(|(i, x)| format!("B{}={:+.2}", i, x.1)).collect();
        println!(
            "    · {} | 各壳推进量[{}] -> Top1=B{} (Δ={:+.3}, {}) | 自适应亮{}壳 (Δ={:+.3}, {})",
            name, progs.join(","), b_star, d_top1, if d_top1 > 0.0 { "✓" } else { "✕" },
            act_c, d_ad, if d_ad > 0.0 { "✓" } else { "✕" }
        );
    }

    // RK-3 (399 unfamiliar Shiji missing-keyword 4-way) — comparing All-Equal vs Context-Progress Top-1 vs Adaptive!
    let mut erng = Rng64::new(9401);
    let (mut k3_tot, mut k3_all, mut k3_top1, mut k3_adapt) = (0usize, 0usize, 0usize, 0usize);
    let mut k3_top1_dist = vec![0usize; k_shells];
    let mut k3_solo = vec![0usize; k_shells];
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        let kws: Vec<usize> = (0..s.len()).filter(|&t| word_conv.token_id(&s[t]).is_some() && is_kw(&s[t])).collect();
        if kws.len() < 3 { continue; }
        let m_pos = kws[erng.usize_below(kws.len())];
        let others: Vec<usize> = kws.iter().copied().filter(|&k| k != m_pos).collect();
        let anchor_i = others[erng.usize_below(others.len())];
        let probes: Vec<usize> = others.iter().copied().take(2).collect(); // STRICTLY unmasked context probes!
        let mut cands = vec![convert_clause_hybrid(&word_conv, &char_conv, std::slice::from_ref(&s[m_pos]))[0]];
        let mut cws = vec![s[m_pos].clone()];
        while cands.len() < 4 {
            let osi = erng.usize_below(shiji_eval_sents.len());
            if osi == si { continue; }
            let ot = erng.usize_below(shiji_eval_sents[osi].len());
            let w = &shiji_eval_sents[osi][ot];
            if w != &s[m_pos] && !cws.contains(w) && is_kw(w) {
                cws.push(w.clone());
                cands.push(convert_clause_hybrid(&word_conv, &char_conv, std::slice::from_ref(w))[0]);
            }
        }
        let ys = convert_clause_hybrid(&word_conv, &char_conv, s);
        let iw = info_for(s);
        let mut scores_per_shell = Vec::with_capacity(k_shells);
        let mut ctx_fits = Vec::with_capacity(k_shells);
        for (bi, b) in frozen_shells.iter().enumerate() {
            let (us, ue) = b.predict_slot_and_bridge(&ys, &iw, m_pos, Some(anchor_i));
            let mut sc = [0.0; 4];
            for c in 0..4 { sc[c] = cos64(&us, &cands[c]) + 0.5 * cos64(&ue, &cands[c]); }
            if (0..4).max_by(|&a, &b| sc[a].partial_cmp(&sc[b]).unwrap()).unwrap() == 0 { k3_solo[bi] += 1; }
            scores_per_shell.push(sc);
            ctx_fits.push(b.context_self_progress(&ys, &probes));
        }
        k3_tot += 1;
        // Mode 1: All-Equal
        let mut s_all = [0.0; 4];
        for sc in &scores_per_shell { for c in 0..4 { s_all[c] += sc[c]; } }
        if (0..4).max_by(|&a, &b| s_all[a].partial_cmp(&s_all[b]).unwrap()).unwrap() == 0 { k3_all += 1; }

        // Mode 2: Top-1 Context-Progress Shell Early-Stop (ZERO peeking at candidates!)
        let best_b = (0..k_shells).max_by(|&a, &b| ctx_fits[a].partial_cmp(&ctx_fits[b]).unwrap()).unwrap();
        k3_top1_dist[best_b] += 1;
        if (0..4).max_by(|&a, &b| scores_per_shell[best_b][a].partial_cmp(&scores_per_shell[best_b][b]).unwrap()).unwrap() == 0 {
            k3_top1 += 1;
        }

        // Mode 3: Adaptive Progress-Weighted Sparse Vote (only shells near top context-progress speak!)
        let max_f = ctx_fits[best_b];
        let mut s_ad = [0.0; 4];
        for bi in 0..k_shells {
            let z = (ctx_fits[bi] - (max_f - 0.08)).max(0.0);
            let w = z * z;
            if w > 0.0 {
                for c in 0..4 { s_ad[c] += w * scores_per_shell[bi][c]; }
            }
        }
        if (0..4).max_by(|&a, &b| s_ad[a].partial_cmp(&s_ad[b]).unwrap()).unwrap() == 0 { k3_adapt += 1; }
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  [现象 B 汇总 · 各单壳表现 vs 推进量路由对照]");
    for bi in 0..k_shells {
        println!(
            "    单壳 B_{} 独立表现: RK-1B={:.1}% | RK-3={:.1}% | RK-4={}/8",
            bi, pct(r1_solo[bi], r1_tot), pct(k3_solo[bi], k3_tot), r4_solo[bi]
        );
    }
    println!(
        "    Mode 1 全壳等权同亮      : RK-1B={:.1}% | RK-3={:.1}% | RK-4={}/8 (平均激活={:.1}壳)",
        pct(r1_all, r1_tot), pct(k3_all, k3_tot), r4_all, k_shells as f64
    );
    println!(
        "    Mode 2 ★最大推进量Top-1  : RK-1B={:.1}% | RK-3={:.1}% | RK-4={}/8 (选壳分布 RK1B={:?}, RK3={:?}, RK4={:?})",
        pct(r1_top1, r1_tot), pct(k3_top1, k3_tot), r4_top1, r1_top1_dist, k3_top1_dist, r4_top1_dist
    );
    println!(
        "    Mode 3 ★自适应稀疏推进门 : RK-1B={:.1}% | RK-3={:.1}% | RK-4={}/8 (平均激活 RK1B={:.2}壳, RK4={:.2}壳)",
        pct(r1_adapt, r1_tot), pct(k3_adapt, k3_tot), r4_adapt,
        (r1_adapt_active_sum as f64) / (r1_tot.max(1) as f64),
        (r4_adapt_act_sum as f64) / 8.0
    );

    // ========================================================================
    // PHENOMENON C: Cross-Matrix 2-Hop Relay (`L1 -> Exclude L1 -> L2`) => Closed-Loop Folding into `H1` (`2 Hops -> 1 Step`)!
    //   Uses pure semantic bridge `W_br · deck` (stripping constant positional offset `v_edge_rel[rb_edge]`),
    //   centered by each frozen shell's OWN unlabeled modern-corpus mean `mu_sem` (ZERO test peeking!).
    //   Observes BOTH `B_0` (encyclopedia) and `B_2`/`B_3` (dialogue/QA) to X-ray polarity (`不是`) vs semantic (`表彰`)!
    // ========================================================================
    println!("\n  ==================== [现象 C · 跨矩阵2跳接力闭环折叠进高层H1 (2跳 → 1步直出)] ====================");
    let run_folding_xray = |shell_idx: usize, blk: &RotatingMaskBridgeOp64, verbose: bool| -> (usize, Vec<usize>, f64, f64, f64) {
        let mut mu_sem = [0.0f64; D];
        let mut mu_cnt = 0usize;
        for si in (0..2_500.min(total_n)).step_by(10) {
            let kws: Vec<usize> = (0..stream[si].len()).filter(|&t| is_kw(&stream[si][t])).collect();
            if kws.len() >= 2 {
                let r_bg = blk.unmasked_semantic_bridge(&ys_all[si], &iw_all[si], kws[0], kws[kws.len() - 1]);
                for d in 0..D { mu_sem[d] += r_bg[d]; }
                mu_cnt += 1;
                if mu_cnt >= 200 { break; }
            }
        }
        if mu_cnt > 0 { for d in 0..D { mu_sem[d] /= mu_cnt as f64; } }
        let make_link = |src: &str, dst: &str, clause: &str| -> FactLink {
            let toks = seg_zh(&jb, clause);
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
            let iw = info_for(&toks);
            let sp = find_entity_pos(&toks, src).unwrap_or(0);
            let op = find_entity_pos(&toks, dst).unwrap_or(toks.len().saturating_sub(1));
            let r_sem = blk.unmasked_semantic_bridge(&ys, &iw, sp, op);
            let mut r_sub = [0.0f64; D];
            for d in 0..D { r_sub[d] = r_sem[d] - mu_sem[d]; }
            let r = smooth_unit64(&r_sub).0;
            let gl8_op = bridge64_to_gl8(&r, 0.35);
            FactLink { src: src.to_string(), dst: dst.to_string(), clause: clause.to_string(), gl8_op, raw_br: r }
        };

        let mut l1 = LowerMatrixSpace::new("L1_归属亲属矩阵");
        for (s, d, c) in [
            ("张良", "韩国", "张良是韩国人"),
            ("周武王", "西伯昌", "周武王是西伯昌的儿子"),
            ("小明", "老王", "小明是老王的儿子"),
            ("小陈", "星河公司", "小陈是星河公司的工程师"),
            ("小赵", "老钱", "小赵不是老钱的儿子"),
        ] {
            l1.links.push(make_link(s, d, c));
        }
        l1.freeze();

        let mut l2 = LowerMatrixSpace::new("L2_仇敌冲突矩阵");
        for (s, d, c) in [
            ("韩国", "秦国", "韩国被秦国灭亡"),
            ("西伯昌", "商纣王", "西伯昌被商纣王囚禁"),
            ("老王", "黑心公司", "老王被黑心公司欺骗"),
            ("星河公司", "黑石资本", "星河公司被黑石资本恶意收购"),
            ("老钱", "公益基金", "老钱在公益基金获得表彰"),
            ("韩国", "中原", "韩国位于中原地区"),
        ] {
            l2.links.push(make_link(s, d, c));
        }
        l2.freeze();

        let mut h1 = HigherFoldedMatrix { folded_ops: Vec::new() };
        let mut rng_ent = Rng64::new(9901);
        let mut entity_state8: FxHashMap<String, [f64; S]> = FxHashMap::default();
        let mut get_ent8 = |name: &str| -> [f64; S] {
            *entity_state8.entry(name.to_string()).or_insert_with(|| {
                let mut v = [0.0; S];
                for x in &mut v { *x = rng_ent.gauss(); }
                norm8(&v)
            })
        };

        let mut drift_rej = 0usize;
        for (src, tgt, label) in [("张良", "秦国", "亡国复仇链"), ("周武王", "商纣王", "父仇讨伐链")] {
            let direct_l1 = l1.links.iter().any(|x| x.src == src && x.dst == tgt);
            let direct_l2 = l2.links.iter().any(|x| x.src == src && x.dst == tgt);
            assert!(!direct_l1 && !direct_l2, "No single lower matrix may know the 2-hop edge directly!");
            let step1 = l1.links.iter().find(|x| x.src == src).unwrap();
            let mid = &step1.dst;
            let mut verified_chain: Option<(Mat8, &FactLink)> = None;
            for cand_l2 in l2.links.iter().filter(|x| x.src == *mid) {
                if cand_l2.dst != tgt {
                    drift_rej += 1;
                    if verbose {
                        println!("    ✕ [漂移支路拦截] {} →(L1)→ {} →(L2)→ {} 未闭合至目标 '{}', 直接丢弃!", src, mid, cand_l2.dst, tgt);
                    }
                    continue;
                }
                let m_comp = mat8_mul(&cand_l2.gl8_op, &step1.gl8_op);
                let m_inv = mat8_inv(&m_comp).expect("GL(8) composed operator must be invertible!");
                let x_a = get_ent8(src);
                let x_c_pred = mat8_vec(&m_comp, &x_a);
                let x_a_back = mat8_vec(&m_inv, &x_c_pred);
                if cos8(&x_a, &x_a_back) > 0.9999 {
                    verified_chain = Some((m_comp, cand_l2));
                }
            }
            let (m_comp, step2) = verified_chain.expect("Verified 2-hop closed loop must exist!");
            h1.folded_ops.push((label.to_string(), m_comp, step1.raw_br, step2.raw_br));
            if verbose {
                println!(
                    "    ✓ [生题2跳接力→闭环折叠进H1 | B_{}] {} ──[L1:{}]──▶ {} ──[L2:{}]──▶ {} | 跨矩阵=2次 | 双向闭环cos=1.000 -> 已折叠为高层单算子 '{}'!",
                    shell_idx, src, step1.clause, mid, step2.clause, tgt, label
                );
            }
        }

        let sub_eye = |m: &Mat8| -> Mat8 {
            let mut d = *m;
            for i in 0..S { d[i][i] -= 1.0; }
            d
        };
        let mut scores = [0.0f64; 3];
        let mut hops_out = Vec::new();
        for (idx, (src, mid, tgt, expect_fold_hit)) in [
            ("小明", "老王", "黑心公司", true),
            ("小陈", "星河公司", "黑石资本", true),
            ("小赵", "老钱", "公益基金", false),
        ].into_iter().enumerate() {
            let s1 = l1.links.iter().find(|x| x.src == src && x.dst == mid).unwrap();
            let s2 = l2.links.iter().find(|x| x.src == mid && x.dst == tgt).unwrap();
            let live_disp = sub_eye(&mat8_mul(&s2.gl8_op, &s1.gl8_op));
            let (mut best_comb, mut best_name, mut best_op, mut best_s1, mut best_s2) = (-2.0, "", 0.0, 0.0, 0.0);
            for (h_name, h_op, p1, p2) in &h1.folded_ops {
                let step1_sim = cos64(&s1.raw_br, p1);
                let step2_sim = cos64(&s2.raw_br, p2);
                let op_sim = mat8_cos(&live_disp, &sub_eye(h_op));
                let combined = 0.5 * step1_sim.min(step2_sim) + 0.5 * op_sim;
                if combined > best_comb {
                    best_comb = combined; best_name = h_name; best_op = op_sim; best_s1 = step1_sim; best_s2 = step2_sim;
                }
            }
            scores[idx] = best_comb;
            // Pure centered ReLU gate (`both steps > 0` AND `combined >= 0.35`)
            let hit_h1 = best_s1 > 0.0 && best_s2 > 0.0 && best_comb >= 0.35;
            if expect_fold_hit {
                let hops = if hit_h1 { 1usize } else { 2usize };
                hops_out.push(hops);
                if verbose {
                    println!(
                        "    ★ [陌生现代类比 · B_{} H1早停] {} →({})→ {} | 命中 '{}' (综合={:+.3}, s1={:+.3}, s2={:+.3}, 纯位移={:+.3}) | 跨矩阵: 2跳 → {}步!",
                        shell_idx, src, mid, tgt, best_name, best_comb, best_s1, best_s2, best_op, hops
                    );
                }
            } else if verbose {
                println!(
                    "    ✕ [换词反陷阱 · B_{} H1观测] {} →({})→ {} (`{}` + `{}`) | 最高 '{}' 综合={:+.3} (s1={:+.3}, s2={:+.3}, 纯位移={:+.3}) -> {}",
                    shell_idx, src, mid, tgt, s1.clause, s2.clause, best_name, best_comb, best_s1, best_s2, best_op,
                    if !hit_h1 { "ReLU静默拦截✓" } else { "仍高于0.35(需关注DF压制否定词与语义余量)" }
                );
            }
        }
        (drift_rej, hops_out, scores[0], scores[1], scores[2])
    };

    let (drift_rejected, hops_b0, b0_m, b0_c, b0_trap) = run_folding_xray(0, &frozen_shells[0], true);
    println!("  [各冻结壳纯语义桥(剥离v_edge_rel后)高层折叠对比]:");
    for (bi, b) in frozen_shells.iter().enumerate() {
        let (_, hp, sm, sc, st) = run_folding_xray(bi, b, false);
        println!(
            "    壳 B_{}: 小明类比={:+.3} (hops={}) | 小陈类比={:+.3} (hops={}) | 小赵反陷阱={:+.3} | 类比-陷阱余量={:+.3}",
            bi, sm, hp[0], sc, hp[1], st, sm.min(sc) - st
        );
    }

    assert!(frozen_shells.len() >= 2, "Continuous 45k stream must organically detect saturation and spawn >= 2 shells!");
    assert!(hops_b0.iter().all(|&h| h == 1), "Unseen homologous modern analogs must compress from 2 hops -> 1 step via H1!");
    assert!(drift_rejected >= 1, "Open-loop drift branches must be rejected!");
    assert!(
        b0_m.min(b0_c) > b0_trap,
        "Homologous 2-hop analogs ({:.3}, {:.3}) must strictly outrank broken trap ({:.3})!",
        b0_m, b0_c, b0_trap
    );
    println!("\n  [总耗时: {:.2}s 纯CPU | 全部壳层0-bit冻结校验=PASS]", t_all.elapsed().as_secs_f64());
}
