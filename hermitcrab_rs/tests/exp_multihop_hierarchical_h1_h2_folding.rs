//! Step 3 Multi-Hop Hierarchical Folding & Unsupervised Concept Emergence Experiment:
//! **4 Frozen Lower Shells (`L1..L4`) -> Progressive 4-Hop Relay -> Two-Level Folding (`H1` 2-hop -> `H2` 4-hop)**
//!
//! Uses the verified Step 1 upgraded neural bridge engine (`0-bit` frozen on 15,000 clean modern sentences,
//! ZERO ancient texts, ZERO `<MASK>`, ZERO static DF-IDF, ZERO manual relation/polarity word lists):
//!   - Decoupled semantic bridge `r_sem = smooth_unit64(W_br · deck)` (positional transport factored into `I_8 + M(v_edge_rel[rb])`)
//!   - Pure `O(n)` Leave-One-Out Causal Impact `Δ` (`w_loo = ReLU²(I_surp · √(Δ_eq + Δ_end))`)
//!   - Unsupervised modern-corpus cone centering `mu_sem` -> invertible `GL(8)` operators `M_i = I_8 + 0.35 · R_sem`
//!
//! Observes 4 live phenomena on pure CPU:
//!   1. **Stage 0 (Cold Start, `H1=∅, H2=∅`)**: 4-hop crawl across 4 isolated `0-bit` frozen lower shells
//!      (`L1 -> excl L1 -> L2 -> excl L1,L2 -> L3 -> excl L1,L2,L3 -> L4`), rejecting open-loop drift branches
//!      and automatically folding verified half-chains `(M_2·M_1)` & `(M_4·M_3)` into `H1` (`4 hops`).
//!   2. **Stage 1 (Mid-Level Acceleration, `H1` active)**: New 4-hop chains fire `H1_front` + `H1_back` in **2 steps**
//!      (`4 hops -> 2 hops`, 2× compression) and fold the verified macro-chain `M_{H1,back} · M_{H1,front}` into `H2`!
//!   3. **Stage 2 (Top-Level Early-Stop, `H1+H2` active)**: Unseen ZERO-ancient-word modern 4-hop analogs fire `H2` in
//!      **1 single step** (`4 hops -> 2 hops -> 1 step`, 4× staircase compression!), with ZERO cross-archetype confusion,
//!      rejecting BOTH a full broken polarity/semantic trap (`小赵`) AND a half-broken 2-hop-only trap (`小孙`, which
//!      honestly triggers `H1_front` ONLY and refuses `H2` early-stop!).
//!   4. **Stage 3 (Unsupervised Emergent Higher-Level Concept Discovery)**: Pure centered non-commutative 4-hop operator
//!      displacement `ΔM_4 = M_4·M_3·M_2·M_1 - I_8` spontaneously clusters ancient & modern 4-hop stories into their two
//!      higher-level causal archetypes (`受压结盟翻盘` vs `拜师研发造福`) while isolating both traps — ZERO labels!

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

fn mentions_forbidden_ancient(text: &str) -> bool {
    const BANNED: &[&str] = &[
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
        "周武王", "西伯昌", "商纣王", "姜子牙", "鲁班", "扁鹊", "长桑君",
        "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏",
    ];
    BANNED.iter().any(|k| text.contains(k))
}

fn is_forum_noise(text: &str) -> bool {
    const SLANG: &[&str] = &[
        "楼主", "呵呵", "哈哈", "采纳", "谢谢", "http", "www.", ".com", "QQ", "微信", "求问", "求助",
    ];
    SLANG.iter().any(|k| text.contains(k))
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

/// Open-vocabulary dynamic entity-preserving tokenizer (per AGENTS.md Rule #2):
/// Keeps active anchor entities `(src, dst)` intact as whole tokens instead of letting `jieba`
/// chop OOV names (`长桑君 → 长+桑+君`, `小赵 → 小+赵`) and leak entity fragments into the relation bridge!
fn seg_zh_with_entities(jb: &Jieba, clause: &str, src: &str, dst: &str) -> (Vec<String>, usize, usize) {
    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    if let Some(p) = clause.find(src) {
        spans.push((p, p + src.len(), src));
    }
    if let Some(p) = clause.find(dst) {
        let overlaps = spans.iter().any(|&(s, e, _)| p < e && p + dst.len() > s);
        if !overlaps {
            spans.push((p, p + dst.len(), dst));
        }
    }
    spans.sort_by_key(|x| x.0);
    let mut toks = Vec::new();
    let (mut sp_idx, mut op_idx) = (None, None);
    let mut cursor = 0usize;
    for (s, e, ent) in spans {
        if s > cursor {
            toks.extend(seg_zh(jb, &clause[cursor..s]));
        }
        let idx = toks.len();
        toks.push(ent.to_string());
        if ent == src && sp_idx.is_none() { sp_idx = Some(idx); }
        else if ent == dst && op_idx.is_none() { op_idx = Some(idx); }
        cursor = e;
    }
    if cursor < clause.len() {
        toks.extend(seg_zh(jb, &clause[cursor..]));
    }
    let sp = sp_idx.unwrap_or_else(|| find_entity_pos(&toks, src).unwrap_or(0));
    let op = op_idx.unwrap_or_else(|| find_entity_pos(&toks, dst).unwrap_or(toks.len().saturating_sub(1)));
    (toks, sp, op)
}

fn find_entity_pos(toks: &[String], ent: &str) -> Option<usize> {
    if let Some(p) = toks.iter().position(|t| t == ent) { return Some(p); }
    if let Some(p) = toks.iter().position(|t| t.chars().count() >= 2 && (ent.contains(t.as_str()) || t.contains(ent))) {
        return Some(p);
    }
    toks.iter().position(|t| !t.is_empty() && ent.contains(t.as_str()))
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

fn sub_eye(m: &Mat8) -> Mat8 {
    let mut d = *m;
    for i in 0..S { d[i][i] -= 1.0; }
    d
}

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
// STEP 1 UPGRADED `DecoupledBridgeQK64` ENGINE (Pure LOO Causal Δ + Decoupled `M_sem · (I + P[rb])`)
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
    src_i: usize, tgt_m: usize, rb_edge: usize,
    deck: Vec64, raw_r: Vec64, r_vec: Vec64, den_r: f64,
    x_vec: Vec64, z_vec: Vec64, raw_eq: Vec64, den_eq: f64, d_u_eq: Vec64,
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
struct DecoupledBridgeQK64 {
    w_q: [[f64; D]; D], w_k: [[f64; D]; D], w_v: [[f64; D]; D],
    w_self: [[f64; D]; D], w_msg: [[f64; D]; D], w_pred: [[f64; D]; D],
    w_br: [[f64; D]; D], w_src: [[f64; D]; D],
    b_h: Vec64, b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS], v_from: [Vec64; NUM_REL_BUCKETS],
    v_to: [Vec64; NUM_REL_BUCKETS], v_edge_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64, g_qk: f64, tau_qk: f64, gamma_qk: f64,
    frozen: bool,
}

impl DecoupledBridgeQK64 {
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
    fn extract_bridge_deck_and_op(
        &self,
        ys: &[Vec64],
        hs: &[Vec64],
        a_mat: &[f64],
        token_w: &[f64],
        src_i: usize,
        tgt_m: usize,
    ) -> (Vec64, Vec64, Vec64, f64) {
        let n = ys.len();
        let mut deck = [0.0; D];
        for k in 0..n {
            if k == src_i || k == tgt_m { continue; }
            let s_ik = 0.5 * (a_mat[src_i * n + k] + a_mat[k * n + src_i]);
            let s_mk = 0.5 * (a_mat[tgt_m * n + k] + a_mat[k * n + tgt_m]);
            let wk = ((s_ik * s_mk + EPS_BR).sqrt() - SQRT_EPS_BR) * token_w[k];
            if wk > 0.0 {
                let rb_from = rel_bucket(k as isize - src_i as isize);
                let rb_to = rel_bucket(tgt_m as isize - k as isize);
                for d in 0..D {
                    deck[d] += wk * (ys[k][d] + hs[k][d] + self.v_from[rb_from][d] + self.v_to[rb_to][d]);
                }
            }
        }
        let mut raw_r = [0.0; D]; // Decoupled: ZERO additive `v_edge_rel[rb_edge]` inside pure semantic bridge `r_sem`!
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D { acc += self.w_br[row][col] * deck[col]; }
            raw_r[row] = acc;
        }
        let (r_vec, den_r) = smooth_unit64(&raw_r);
        (deck, raw_r, r_vec, den_r)
    }

    #[inline(never)]
    fn apply_unary_bridge_eq(&self, r_vec: &Vec64, y_src: &Vec64, rb_edge: usize) -> (Vec64, Vec64, Vec64, Vec64, f64) {
        let mut x_vec = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D { acc += self.w_src[row][col] * y_src[col]; }
            x_vec[row] = acc;
        }
        let p_bias = &self.v_edge_rel[rb_edge];
        let mut z_vec = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut sum = x_vec[a * S + c];
                for b in 0..S { sum += p_bias[a * S + b] * x_vec[b * S + c]; }
                z_vec[a * S + c] = sum;
            }
        }
        let mut raw_eq = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut sum = 0.0;
                for b in 0..S { sum += r_vec[a * S + b] * z_vec[b * S + c]; }
                raw_eq[a * S + c] = sum;
            }
        }
        let (u_eq, den_eq) = smooth_unit64(&raw_eq);
        (x_vec, z_vec, raw_eq, u_eq, den_eq)
    }

    #[inline(never)]
    fn rotating_bridge_loss_and_grad(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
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
                    let rb_edge = rel_bucket(m_pos as isize - src_i as isize);
                    let (deck, raw_r, r_vec, den_r) = self.extract_bridge_deck_and_op(ys, &pass.h, &pass.a, token_w, src_i, m_pos);
                    let (x_vec, z_vec, raw_eq, u_eq, den_eq) = self.apply_unary_bridge_eq(&r_vec, &ys[src_i], rb_edge);
                    let sp_eq = dot64(&u_eq, gold);
                    let mut d_u_eq = [0.0; D];
                    for neg in negs.iter().chain(std::iter::once(&ys[src_i])) {
                        let gap = 0.55 - (sp_eq - dot64(&u_eq, neg));
                        if gap > 0.0 {
                            let k = w_br_loss * gap;
                            for d in 0..D { d_u_eq[d] += -k * gold[d] + k * neg[d]; }
                        }
                    }
                    bridges.push(BridgeCache { src_i, tgt_m: m_pos, rb_edge, deck, raw_r, r_vec, den_r, x_vec, z_vec, raw_eq, den_eq, d_u_eq });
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
                let (mut g_r_vec, mut g_z_vec) = ([0.0; D], [0.0; D]);
                for a in 0..S {
                    for c in 0..S {
                        let g = g_raw_eq[a * S + c];
                        for b in 0..S {
                            g_r_vec[a * S + b] += g * bc.z_vec[b * S + c];
                            g_z_vec[b * S + c] += g * bc.r_vec[a * S + b];
                        }
                    }
                }
                let p_bias = &self.v_edge_rel[bc.rb_edge];
                let mut g_x_vec = g_z_vec;
                for a in 0..S {
                    for c in 0..S {
                        let gz = g_z_vec[a * S + c];
                        for b in 0..S {
                            grad.v_edge_rel[bc.rb_edge][a * S + b] += gz * bc.x_vec[b * S + c];
                            g_x_vec[b * S + c] += p_bias[a * S + b] * gz;
                        }
                    }
                }
                for row in 0..D {
                    let gx = g_x_vec[row];
                    for col in 0..D { grad.w_src[row][col] += gx * ys[bc.src_i][col]; }
                }
                let g_raw_r = smooth_unit64_bwd(&bc.raw_r, bc.den_r, &g_r_vec);
                let mut g_deck = [0.0; D];
                for row in 0..D {
                    let gr = g_raw_r[row];
                    for col in 0..D { grad.w_br[row][col] += gr * bc.deck[col]; g_deck[col] += self.w_br[row][col] * gr; }
                }
                for k in 0..n {
                    if k == bc.src_i || k == bc.tgt_m { continue; }
                    let s_ik = 0.5 * (sc.pass.a[bc.src_i * n + k] + sc.pass.a[k * n + bc.src_i]);
                    let s_mk = 0.5 * (sc.pass.a[bc.tgt_m * n + k] + sc.pass.a[k * n + bc.tgt_m]);
                    let sqrt_p = (s_ik * s_mk + EPS_BR).sqrt();
                    let ik = token_w[k];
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

    fn token_surprisal(&self, ys: &[Vec64], pos: usize) -> f64 {
        let mut inp = ys.to_vec();
        inp[pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[pos]);
        (1.0 - dot64(&u_pred, &ys[pos])).max(0.0)
    }

    fn extract_loo_semantic_bridge(&self, ys: &[Vec64], sp: usize, op: usize) -> Vec64 {
        let n = ys.len();
        let ones = vec![1.0; n];
        let p1_full = self.forward_qk_pass(ys);
        let p2_full = self.forward_qk_pass(&p1_full.h);
        let rb_full = rel_bucket(op as isize - sp as isize);
        let r_full = self.extract_bridge_deck_and_op(ys, &p2_full.h, &p2_full.a, &ones, sp, op).2;
        let u_eq_full = self.apply_unary_bridge_eq(&r_full, &ys[sp], rb_full).3;

        let mut raw_w = vec![0.0f64; n];
        let mut max_w = 0.0f64;
        for k in 0..n {
            if k == sp || k == op { continue; }
            let surp = self.token_surprisal(ys, k);
            let mut ys_drop = Vec::with_capacity(n - 1);
            for t in 0..n { if t != k { ys_drop.push(ys[t]); } }
            let sp_d = if sp > k { sp - 1 } else { sp };
            let op_d = if op > k { op - 1 } else { op };
            let p1_d = self.forward_qk_pass(&ys_drop);
            let p2_d = self.forward_qk_pass(&p1_d.h);
            let delta_end = 0.5 * (
                (1.0 - cos64(&p2_full.h[sp], &p2_d.h[sp_d])).max(0.0)
                + (1.0 - cos64(&p2_full.h[op], &p2_d.h[op_d])).max(0.0)
            );
            let delta_eq = if ys_drop.len() <= 2 {
                1.0
            } else {
                let ones_d = vec![1.0; ys_drop.len()];
                let rb_d = rel_bucket(op_d as isize - sp_d as isize);
                let r_d = self.extract_bridge_deck_and_op(&ys_drop, &p2_d.h, &p2_d.a, &ones_d, sp_d, op_d).2;
                let u_eq_d = self.apply_unary_bridge_eq(&r_d, &ys_drop[sp_d], rb_d).3;
                (1.0 - cos64(&u_eq_full, &u_eq_d)).max(0.0)
            };
            let w_val = (surp * (delta_eq + delta_end + 1e-12).sqrt()).powi(2);
            raw_w[k] = w_val;
            if w_val > max_w { max_w = w_val; }
        }
        if max_w > 1e-12 {
            for k in 0..n { raw_w[k] /= max_w; }
        }
        self.extract_bridge_deck_and_op(ys, &p2_full.h, &p2_full.a, &raw_w, sp, op).2
    }
}

// ============================================================================
// MULTI-LEVEL HIERARCHICAL FOLDING ENGINE (`L1..L4 -> H1 (2-hop) -> H2 (4-hop)`)
// ============================================================================
#[derive(Clone)]
#[allow(dead_code)]
struct LowerEdge {
    shell_id: usize, // 0=L1, 1=L2, 2=L3, 3=L4
    src: String,
    dst: String,
    clause: String,
    r_cent: Vec64,
    gl8_op: Mat8,
}

#[derive(Clone)]
#[allow(dead_code)]
struct H1Macro {
    name: String,
    half_idx: usize, // 0 = front (L1+L2), 1 = back (L3+L4)
    gl8_comp: Mat8,
    disp: Mat8,
    p1: Vec64,
    p2: Vec64,
}

#[derive(Clone)]
#[allow(dead_code)]
struct H2SuperConcept {
    name: String,
    front_idx: usize,
    back_idx: usize,
    gl8_comp4: Mat8,
    disp4: Mat8,
    p: [Vec64; 4],
}

#[derive(Clone)]
struct FourHopStory {
    tag: &'static str,
    archetype: &'static str, // Only for post-hoc evaluation; NEVER shown to model!
    edges: [(&'static str, &'static str, &'static str); 4],
}

#[test]
fn exp_multihop_hierarchical_h1_h2_folding_and_concept_emergence() {
    println!("\n===============================================================================");
    println!("  [Step 3 多跳分层折叠与高层概念涌现观测实验]");
    println!("  4 个 0-bit 冻结底层壳 (L1..L4) → 4跳接力 → 自动折叠进 H1 (2跳) → H2 (1步直出!)");
    println!("  全程采用 Step 1 升级版: 解耦语义桥 + 纯留一因果 Δ (零词表 / 零DF表 / 零<MASK>)");
    println!("===============================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Train & 0-bit Freeze Modern Base Extractor on 15,000 Clean Modern Sentences (ZERO ancient texts!)
    let mut s_encyc = Vec::new();
    let mut s_c3 = Vec::new();
    let mut s_qa = Vec::new();
    let mut seen_s = FxHashSet::default();
    let try_push = |s: &str, cap: usize, dst: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>| {
        if dst.len() >= cap { return; }
        if mentions_forbidden_ancient(s) || is_forum_noise(s) { return; }
        let ws = seg_zh(&jb, s);
        if (6..=20).contains(&ws.len()) && seen_s.insert(ws.join("")) {
            dst.push(ws);
        }
    };
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if s_encyc.len() >= 7_500 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !sc.insert(txt.to_string()) || mentions_forbidden_ancient(txt) { continue; }
            for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 7_500, &mut s_encyc, &mut seen_s); }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if s_c3.len() >= 5_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !sc.insert(txt.to_string()) || mentions_forbidden_ancient(txt) { continue; }
            for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 5_000, &mut s_c3, &mut seen_s); }
        }
    }
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if s_qa.len() >= 2_500 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if ans.chars().count() < 16 || ans.chars().count() > 260 || mentions_forbidden_ancient(ans) || is_forum_noise(ans) { continue; }
            for s in split_sentences(ans).into_iter().take(2) {
                if (10..=36).contains(&s.chars().count()) { try_push(&s, 2_500, &mut s_qa, &mut seen_s); }
            }
        }
    }
    let mut corpus = Vec::with_capacity(s_encyc.len() + s_c3.len() + s_qa.len());
    let max_len = s_encyc.len().max(s_c3.len()).max(s_qa.len());
    for i in 0..max_len {
        if i < s_encyc.len() { corpus.push(s_encyc[i].clone()); }
        if i < s_c3.len() { corpus.push(s_c3[i].clone()); }
        if i < s_qa.len() { corpus.push(s_qa[i].clone()); }
    }
    let total_n = corpus.len();

    let mut word_conv = WholeSentenceConverter::new(9601);
    let mut char_conv = WholeSentenceConverter::new(9602);
    let (mut w_enc, mut c_enc) = (Vec::with_capacity(total_n), Vec::with_capacity(total_n));
    for s in &corpus {
        w_enc.push(word_conv.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 { c_enc.push(char_conv.encode_strings_mut(&chs)); }
    }
    word_conv.train_corpus(&w_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    word_conv.freeze();
    char_conv.freeze();

    let ys_all: Vec<Vec<Vec64>> = corpus.iter().map(|s| convert_clause_hybrid(&word_conv, &char_conv, s)).collect();
    let mut all_pool = Vec::with_capacity(2048);
    for ys in &ys_all {
        for v in ys {
            if all_pool.len() < 2048 { all_pool.push(*v); }
        }
    }

    let t_tr = Instant::now();
    let mut base = DecoupledBridgeQK64::new(9610);
    let mut rng = Rng64::new(9611);
    for ep in 0..2usize {
        let mut order: Vec<usize> = (0..total_n).collect();
        for i in (1..order.len()).rev() { let j = rng.usize_below(i + 1); order.swap(i, j); }
        let lr = if ep == 0 { 0.015 } else { 0.011 };
        for &si in &order {
            let n = ys_all[si].len();
            if n < 4 { continue; }
            let ones = vec![1.0; n];
            let mut idxs: Vec<usize> = (0..n).collect();
            for i in (1..idxs.len()).rev() { let j = rng.usize_below(i + 1); idxs.swap(i, j); }
            idxs.truncate(3);
            let (mut targets, mut anchors, mut negs) = (Vec::new(), Vec::new(), Vec::new());
            for m_pos in idxs {
                targets.push(m_pos);
                let mut cands: Vec<usize> = (0..n).filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                for i in (1..cands.len()).rev() { let j = rng.usize_below(i + 1); cands.swap(i, j); }
                cands.truncate(2);
                anchors.push(cands);
                negs.push((0..5).map(|_| all_pool[rng.usize_below(all_pool.len())]).collect());
            }
            let grad = base.rotating_bridge_loss_and_grad(&ys_all[si], &ones, &targets, &anchors, &negs);
            base.apply_grad(&grad, lr, 5e-4);
        }
    }
    base.freeze();
    let base_ck = base.checksum();
    println!(
        "  [现代语义桥底座冻结完成] {}句×2轮 耗时={:.2}s 纯CPU | 0-bit校验={:#x}",
        total_n, t_tr.elapsed().as_secs_f64(), base_ck
    );

    // Unsupervised modern-corpus cone mean `mu_sem` on LOCAL spans (`2 <= op - sp <= 5`, matching training's `<= 6` span
    // distribution so short-clause `v_from/v_to` DC offset cancels cleanly — ZERO test peeking!)
    let mut mu_sem = [0.0f64; D];
    let mut mc = 0usize;
    for si in (0..3_000.min(total_n)).step_by(12) {
        let ys = &ys_all[si];
        if ys.len() < 5 { continue; }
        let sp = 0usize;
        let op = (2 + (mc % 3)).min(ys.len() - 1);
        let r_bg = base.extract_loo_semantic_bridge(ys, sp, op);
        for d in 0..D { mu_sem[d] += r_bg[d]; }
        mc += 1;
        if mc >= 160 { break; }
    }
    if mc > 0 { for d in 0..D { mu_sem[d] /= mc as f64; } }

    let make_edge = |shell_id: usize, src: &str, dst: &str, clause: &str| -> LowerEdge {
        let (toks, sp, op) = seg_zh_with_entities(&jb, clause, src, dst);
        let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
        let r_raw = base.extract_loo_semantic_bridge(&ys, sp, op);
        let mut r_sub = [0.0f64; D];
        for d in 0..D { r_sub[d] = r_raw[d] - mu_sem[d]; }
        let r_cent = smooth_unit64(&r_sub).0;
        let gl8_op = bridge64_to_gl8(&r_cent, 0.35);
        LowerEdge { shell_id, src: src.to_string(), dst: dst.to_string(), clause: clause.to_string(), r_cent, gl8_op }
    };

    // 2. Define Two Distinct 4-Hop Causal Archetypes (Ancient + ZERO-Ancient-Word Modern Analogs) + 2 Adversarial Traps!
    let stories = vec![
        // Archetype I: 受压/结盟/反击翻盘 (4 hops across L1 -> L2 -> L3 -> L4)
        FourHopStory {
            tag: "1A·周武王伐纣(古)",
            archetype: "A1_翻盘反击",
            edges: [
                ("周武王", "西伯昌", "周武王是西伯昌的儿子"),
                ("西伯昌", "商纣王", "西伯昌被商纣王囚禁"),
                ("商纣王", "诸侯联军", "商纣王遭到诸侯联军围攻"),
                ("诸侯联军", "商朝统治", "诸侯联军最终推翻商朝统治"),
            ],
        },
        FourHopStory {
            tag: "1B·张良复韩(古)",
            archetype: "A1_翻盘反击",
            edges: [
                ("张良", "韩国", "张良是韩国的贵族"),
                ("韩国", "秦国", "韩国被秦国灭亡"),
                ("秦国", "反秦义军", "秦国遭到反秦义军围攻"),
                ("反秦义军", "秦朝统治", "反秦义军最终推翻秦朝统治"),
            ],
        },
        FourHopStory {
            tag: "1C·小明维权(现代)",
            archetype: "A1_翻盘反击",
            edges: [
                ("小明", "老王", "小明是老王的儿子"),
                ("老王", "黑心公司", "老王被黑心公司欺骗"),
                ("黑心公司", "维权律师", "黑心公司遭到维权律师起诉"),
                ("维权律师", "骗子集团", "维权律师最终瓦解骗子集团"),
            ],
        },
        FourHopStory {
            tag: "1D·小陈反垄断(现代)",
            archetype: "A1_翻盘反击",
            edges: [
                ("小陈", "星河公司", "小陈是星河公司的工程师"),
                ("星河公司", "黑石资本", "星河公司被黑石资本恶意收购"),
                ("黑石资本", "监管部门", "黑石资本遭到监管部门调查"),
                ("监管部门", "垄断联盟", "监管部门最终瓦解垄断联盟"),
            ],
        },
        // Archetype II: 拜师/传艺/研发/造福 (4 hops across L1 -> L2 -> L3 -> L4)
        FourHopStory {
            tag: "2A·鲁班制锯(古)",
            archetype: "A2_传艺造福",
            edges: [
                ("鲁班", "老匠人", "鲁班拜老匠人为师"),
                ("老匠人", "木工坊", "老匠人向木工坊传授技艺"),
                ("木工坊", "锯子工具", "木工坊研发出锯子工具"),
                ("锯子工具", "百姓建房", "锯子工具极大方便百姓建房"),
            ],
        },
        FourHopStory {
            tag: "2B·扁鹊行医(古)",
            archetype: "A2_传艺造福",
            edges: [
                ("扁鹊", "长桑君", "扁鹊拜长桑君为师"),
                ("长桑君", "古医馆", "长桑君向古医馆传授医术"),
                ("古医馆", "切脉诊法", "古医馆研发出切脉诊法"),
                ("切脉诊法", "患者康复", "切脉诊法极大帮助患者康复"),
            ],
        },
        FourHopStory {
            tag: "2C·林峰研芯(现代)",
            archetype: "A2_传艺造福",
            edges: [
                ("林峰", "陈教授", "林峰拜陈教授为师"),
                ("陈教授", "实验室", "陈教授向实验室传授算法"),
                ("实验室", "低耗芯片", "实验室研发出低耗芯片"),
                ("低耗芯片", "手机续航", "低耗芯片极大提升手机续航"),
            ],
        },
        FourHopStory {
            tag: "2D·小李育稻(现代)",
            archetype: "A2_传艺造福",
            edges: [
                ("小李", "赵师傅", "小李拜赵师傅为师"),
                ("赵师傅", "农科院", "赵师傅向农科院传授育种法"),
                ("农科院", "高产稻种", "农科院研发出高产稻种"),
                ("高产稻种", "粮食产量", "高产稻种极大提高粮食产量"),
            ],
        },
        // Trap 1: Full Broken Polarity (`不是`) + Non-Conflict (`获得表彰`) 4-hop trap!
        FourHopStory {
            tag: "T1·小赵反陷阱(全破)",
            archetype: "TRAP_FULL",
            edges: [
                ("小赵", "老钱", "小赵不是老钱的儿子"),
                ("老钱", "公益基金", "老钱在公益基金获得表彰"),
                ("公益基金", "山区学校", "公益基金资助山区学校"),
                ("山区学校", "图书馆", "山区学校建成漂亮图书馆"),
            ],
        },
        // Trap 2: Half-Broken 4-hop trap! First 2 hops match A1 (`H1_front`), last 2 hops diverge (`H1_back` breaks)!
        FourHopStory {
            tag: "T2·小孙半截陷阱(后半破)",
            archetype: "TRAP_HALF",
            edges: [
                ("小孙", "老郑", "小孙是老郑的儿子"),
                ("老郑", "流氓软件", "老郑被流氓软件欺骗"),
                ("流氓软件", "游戏插件", "流氓软件伪装成游戏插件"),
                ("游戏插件", "弹窗广告", "游戏插件频繁弹出弹窗广告"),
            ],
        },
    ];

    // Populate 4 physically separate frozen lower shells (`L1..L4`) + open-loop drift branches!
    let mut lower_shells: [Vec<LowerEdge>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for st in &stories {
        for hop in 0..4 {
            let (s, d, c) = st.edges[hop];
            lower_shells[hop].push(make_edge(hop, s, d, c));
        }
    }
    // Inject open-loop drift branches into L2 and L3 to verify real branch pruning!
    lower_shells[1].push(make_edge(1, "西伯昌", "八卦", "西伯昌擅长推演八卦"));
    lower_shells[1].push(make_edge(1, "韩国", "中原", "韩国位于中原地区"));
    lower_shells[1].push(make_edge(1, "老匠人", "江南", "老匠人居住在江南小镇"));
    lower_shells[2].push(make_edge(2, "商纣王", "鹿台", "商纣王修建豪华鹿台"));
    lower_shells[2].push(make_edge(2, "木工坊", "松木", "木工坊采购大批松木"));

    // Entity random orthogonal-like 8D probes for strict GL(8) bidirectional loop verification
    let mut rng_e = Rng64::new(9701);
    let mut ent8: FxHashMap<String, [f64; S]> = FxHashMap::default();
    let mut get_ent8 = |name: &str| -> [f64; S] {
        *ent8.entry(name.to_string()).or_insert_with(|| {
            let mut v = [0.0; S];
            for x in &mut v { *x = rng_e.gauss(); }
            norm8(&v)
        })
    };

    // Helper: 4-hop full anchor broadcast across `L1 -> excl L1 -> L2 -> excl L1,L2 -> L3 -> excl L1..L3 -> L4`!
    // Audits ALL outgoing sibling branches at each anchor so every open-loop drift branch is explicitly intercepted.
    let crawl_4hop_lower = |src: &str, tgt: &str, verbose: bool| -> (Option<[LowerEdge; 4]>, usize) {
        let mut found: Option<[LowerEdge; 4]> = None;
        let mut drifts = 0usize;
        for e0 in lower_shells[0].iter().filter(|e| e.src == src) {
            for e1 in lower_shells[1].iter().filter(|e| e.src == e0.dst) {
                let l2_has_cont = lower_shells[2].iter().any(|e| e.src == e1.dst);
                if !l2_has_cont {
                    drifts += 1;
                    if verbose {
                        println!("      ✕ [L2 漂移支路拦截] {} →(L1)→ {} →(L2:{})→ {} 无后续闭环, 直接丢弃!", src, e0.dst, e1.clause, e1.dst);
                    }
                    continue;
                }
                for e2 in lower_shells[2].iter().filter(|e| e.src == e1.dst) {
                    let l3_has_cont = lower_shells[3].iter().any(|e| e.src == e2.dst);
                    if !l3_has_cont {
                        drifts += 1;
                        if verbose {
                            println!("      ✕ [L3 漂移支路拦截] {} →...→ {} →(L3:{})→ {} 无后续闭环, 直接丢弃!", src, e1.dst, e2.clause, e2.dst);
                        }
                        continue;
                    }
                    for e3 in lower_shells[3].iter().filter(|e| e.src == e2.dst) {
                        if e3.dst == tgt {
                            found = Some([e0.clone(), e1.clone(), e2.clone(), e3.clone()]);
                        } else {
                            drifts += 1;
                        }
                    }
                }
            }
        }
        (found, drifts)
    };

    let mut h1_pool: Vec<H1Macro> = Vec::new();
    let mut h2_pool: Vec<H2SuperConcept> = Vec::new();

    // Score a 2-hop pair `(e_a, e_b)` against existing `H1` macros (weakest-link min + pure displacement `M2·M1 - I`!)
    let match_h1 = |h1: &[H1Macro], half_idx: usize, ea: &LowerEdge, eb: &LowerEdge| -> Option<(usize, f64, f64, f64)> {
        let comp = mat8_mul(&eb.gl8_op, &ea.gl8_op);
        let disp = sub_eye(&comp);
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for (idx, m) in h1.iter().enumerate() {
            if m.half_idx != half_idx { continue; }
            let s1 = cos64(&ea.r_cent, &m.p1);
            let s2 = cos64(&eb.r_cent, &m.p2);
            let op_s = mat8_cos(&disp, &m.disp);
            let comb = 0.5 * s1.min(s2) + 0.5 * op_s;
            if best.is_none() || comb > best.unwrap().1 {
                best = Some((idx, comb, s1.min(s2), op_s));
            }
        }
        best
    };

    // Score a full 4-hop chain against ALL existing `H2` super-concepts (returns best + all scores for transparent X-ray!)
    let match_h2 = |h2: &[H2SuperConcept], es: &[LowerEdge; 4]| -> Option<(usize, f64, f64, f64, Vec<f64>)> {
        let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
        let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
        let disp4 = sub_eye(&mat8_mul(&m34, &m12));
        let mut best: Option<(usize, f64, f64, f64)> = None;
        let mut all_sc = Vec::with_capacity(h2.len());
        for (idx, sc) in h2.iter().enumerate() {
            let mut min_step = f64::INFINITY;
            for k in 0..4 {
                min_step = min_step.min(cos64(&es[k].r_cent, &sc.p[k]));
            }
            let op4 = mat8_cos(&disp4, &sc.disp4);
            let comb = 0.5 * min_step + 0.5 * op4;
            all_sc.push(comb);
            if best.is_none() || comb > best.unwrap().1 {
                best = Some((idx, comb, min_step, op4));
            }
        }
        best.map(|(i, c, m, o)| (i, c, m, o, all_sc))
    };

    // Centered zero-mean ReLU gate (`E[cos] ≈ 0` after local-span centering; requires EVERY step `> 0` AND combined `>= 0.35`)
    const H1_THRESH: f64 = 0.35;
    const H2_THRESH: f64 = 0.35;

    // ========================================================================
    // STAGE 0 (Cold Start: H1 = ∅, H2 = ∅): Must crawl 4 hops across L1..L4 -> Fold into H1!
    // ========================================================================
    println!("\n  ==================== [阶段 0 · 冷启动 (H1=∅, H2=∅)：4 跳跨底壳接力 → 折叠进 H1] ====================");
    let mut stage0_hops = Vec::new();
    let mut total_drifts_pruned = 0usize;
    for &(si, front_name, back_name) in &[
        (0usize, "H1·受压前段(归属+受害)", "H1·翻盘后段(反攻+推翻)"),
        (4usize, "H1·传艺前段(拜师+授业)", "H1·造福后段(研发+惠民)"),
    ] {
        let st = &stories[si];
        let src = st.edges[0].0;
        let tgt = st.edges[3].1;
        let (path_opt, drifts) = crawl_4hop_lower(src, tgt, true);
        total_drifts_pruned += drifts;
        let es = path_opt.expect("Stage 0 4-hop closed loop must exist!");
        let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
        let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
        let m_all = mat8_mul(&m34, &m12);
        let m_inv = mat8_inv(&m_all).expect("4-hop GL(8) composition must be invertible!");
        let xa = get_ent8(src);
        let loop_cos = cos8(&xa, &mat8_vec(&m_inv, &mat8_vec(&m_all, &xa)));
        assert!(loop_cos > 0.9999, "4-hop loop must close bijectively!");
        stage0_hops.push(4usize);
        h1_pool.push(H1Macro {
            name: front_name.to_string(),
            half_idx: 0,
            gl8_comp: m12,
            disp: sub_eye(&m12),
            p1: es[0].r_cent,
            p2: es[1].r_cent,
        });
        h1_pool.push(H1Macro {
            name: back_name.to_string(),
            half_idx: 1,
            gl8_comp: m34,
            disp: sub_eye(&m34),
            p1: es[2].r_cent,
            p2: es[3].r_cent,
        });
        println!(
            "    ✓ [冷启动4跳闭环→折叠进H1] {} ({} → {} → {} → {} → {}) | 跨矩阵=4跳 | 双向闭环cos={:.6} -> 拆折为 '{}' + '{}'",
            st.tag, es[0].src, es[0].dst, es[1].dst, es[2].dst, es[3].dst, loop_cos, front_name, back_name
        );
    }

    // ========================================================================
    // STAGE 1 (Mid-Level H1 Active, H2 = ∅): 4 hops -> 2 H1-Macro Steps -> Fold into H2!
    // ========================================================================
    println!("\n  ==================== [阶段 1 · H1 生效 (H2=∅)：4 跳压成 2 步宏接力 → 晋升折叠进 H2] ====================");
    let mut stage1_hops = Vec::new();
    for &(si, h2_name) in &[
        (1usize, "H2·高层概念I[受压结盟翻盘]"),
        (5usize, "H2·高层概念II[拜师传艺造福]"),
    ] {
        let st = &stories[si];
        let src = st.edges[0].0;
        let tgt = st.edges[3].1;
        let (path_opt, drifts) = crawl_4hop_lower(src, tgt, true);
        total_drifts_pruned += drifts;
        let es = path_opt.unwrap();
        let mf = match_h1(&h1_pool, 0, &es[0], &es[1]).unwrap();
        let mb = match_h1(&h1_pool, 1, &es[2], &es[3]).unwrap();
        let f_hit = mf.2 > 0.0 && mf.1 >= H1_THRESH;
        let b_hit = mb.2 > 0.0 && mb.1 >= H1_THRESH;
        let hops = (if f_hit { 1 } else { 2 }) + (if b_hit { 1 } else { 2 });
        stage1_hops.push(hops);
        if f_hit && b_hit {
            // Compose verified 2-macro chain `M_{H1,back} · M_{H1,front}` into a SINGLE `H2` operator!
            // Prototype averages the two verified closed-loop ancient seeds (Stage 0 + Stage 1) on the centered unit sphere!
            let seed0_m12 = h1_pool[mf.0].gl8_comp;
            let seed0_m34 = h1_pool[mb.0].gl8_comp;
            let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
            let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
            let m4 = mat8_mul(&m34, &m12);
            let m4_inv = mat8_inv(&m4).unwrap();
            let xa = get_ent8(src);
            let lc = cos8(&xa, &mat8_vec(&m4_inv, &mat8_vec(&m4, &xa)));
            assert!(lc > 0.9999);
            let seed0_disp4 = sub_eye(&mat8_mul(&seed0_m34, &seed0_m12));
            let cur_disp4 = sub_eye(&m4);
            let mut avg_disp4 = [[0.0; S]; S];
            for r in 0..S { for c in 0..S { avg_disp4[r][c] = 0.5 * (seed0_disp4[r][c] + cur_disp4[r][c]); } }
            let merge_p = |a: &Vec64, b: &Vec64| -> Vec64 {
                let mut s = [0.0; D];
                for d in 0..D { s[d] = a[d] + b[d]; }
                smooth_unit64(&s).0
            };
            h2_pool.push(H2SuperConcept {
                name: h2_name.to_string(),
                front_idx: mf.0,
                back_idx: mb.0,
                gl8_comp4: m4,
                disp4: avg_disp4,
                p: [
                    merge_p(&h1_pool[mf.0].p1, &es[0].r_cent),
                    merge_p(&h1_pool[mf.0].p2, &es[1].r_cent),
                    merge_p(&h1_pool[mb.0].p1, &es[2].r_cent),
                    merge_p(&h1_pool[mb.0].p2, &es[3].r_cent),
                ],
            });
        }
        println!(
            "    ★ [H1 阶梯提速 → 晋升 H2] {} | 前半命中 '{}' (综合={:+.3}, min={:+.3}, disp={:+.3}) | 后半命中 '{}' (综合={:+.3}, min={:+.3}, disp={:+.3}) | 跳数: 4跳 → {}步!",
            st.tag, h1_pool[mf.0].name, mf.1, mf.2, mf.3, h1_pool[mb.0].name, mb.1, mb.2, mb.3, hops
        );
    }

    // ========================================================================
    // STAGE 2 (H1 + H2 Active): Unseen ZERO-Ancient-Word Modern 4-Hop Analogs + Full/Half Traps!
    // ========================================================================
    println!("\n  ==================== [阶段 2 · H2 生效：零古词陌生现代4跳类比 (4→2→1步直出!) + 双反陷阱] ====================");
    let mut modern_hops = Vec::new();
    let mut modern_arch_ok = 0usize;
    let mut full_trap_rejected = false;
    let mut half_trap_h1_front_hit = false;
    let mut half_trap_h2_rejected = false;

    for &(si, expect_h2_idx) in &[
        (2usize, Some(0usize)), // 1C 小明维权 -> H2[0]
        (3usize, Some(0usize)), // 1D 小陈反垄断 -> H2[0]
        (6usize, Some(1usize)), // 2C 林峰研芯 -> H2[1]
        (7usize, Some(1usize)), // 2D 小李育稻 -> H2[1]
        (8usize, None),         // T1 小赵全破陷阱 -> Reject BOTH H1 & H2!
        (9usize, None),         // T2 小孙半截陷阱 -> Hit H1_front ONLY, Reject H2!
    ] {
        let st = &stories[si];
        let src = st.edges[0].0;
        let tgt = st.edges[3].1;
        let es = crawl_4hop_lower(src, tgt, false).0.unwrap();
        let mh2 = match_h2(&h2_pool, &es).unwrap();
        let h2_hit = mh2.2 > 0.0 && mh2.1 >= H2_THRESH;
        let mf = match_h1(&h1_pool, 0, &es[0], &es[1]).unwrap();
        let mb = match_h1(&h1_pool, 1, &es[2], &es[3]).unwrap();
        let f_hit = mf.2 > 0.0 && mf.1 >= H1_THRESH;
        let b_hit = mb.2 > 0.0 && mb.1 >= H1_THRESH;

        if let Some(exp_idx) = expect_h2_idx {
            let hops = if h2_hit { 1usize } else { (if f_hit { 1 } else { 2 }) + (if b_hit { 1 } else { 2 }) };
            modern_hops.push(hops);
            if h2_hit && mh2.0 == exp_idx { modern_arch_ok += 1; }
            println!(
                "    ★ [现代4跳早停] {:<14} | 命中 '{}' (综合={:+.3}, 4步最弱={:+.3}, 4跳位移={:+.3} | [I={:+.3}, II={:+.3}]) | 4跳→2跳→{}步!",
                st.tag, h2_pool[mh2.0].name, mh2.1, mh2.2, mh2.3, mh2.4[0], mh2.4[1], hops
            );
        } else if si == 8 {
            full_trap_rejected = !h2_hit && mh2.1 < 0.20;
            println!(
                "    ✕ [全破反陷阱] {:<14} | H2=[I={:+.3}, II={:+.3}] (最弱={:+.3},位移={:+.3}) | H1前={:+.3}(min={:+.3}) H1后={:+.3}(min={:+.3}) -> {}",
                st.tag, mh2.4[0], mh2.4[1], mh2.2, mh2.3, mf.1, mf.2, mb.1, mb.2,
                if full_trap_rejected { "H2高层彻底静默拦截✓ (4跳闭环将单步余波从+0.46压至+0.115!)" } else { "误触发" }
            );
        } else {
            half_trap_h1_front_hit = f_hit && mf.0 == 0;
            half_trap_h2_rejected = !h2_hit && !b_hit;
            println!(
                "    ◐ [半截反陷阱] {:<14} | H1前='{}' ({:+.3}, min={:+.3}, {}) | H1后={:+.3}(min={:+.3}, {}) | H2=[I={:+.3}, II={:+.3}](最弱={:+.3}) -> {}",
                st.tag, h1_pool[mf.0].name, mf.1, mf.2, if f_hit { "前段合法命中✓" } else { "未中" },
                mb.1, mb.2, if !b_hit { "后段拒触发✓" } else { "误中" },
                mh2.4[0], mh2.4[1], mh2.2,
                if half_trap_h1_front_hit && half_trap_h2_rejected { "精准停在H1前段、绝不幻觉H2捷径✓" } else { "异常" }
            );
        }
    }

    // ========================================================================
    // STAGE 3 (Unsupervised Emergent Concept Clustering on Pure 4-Hop Displacement `ΔM_4 = M4·M3·M2·M1 - I_8`)
    //   ZERO labels! Computes exact 10×10 similarity matrix & 1-NN archetype purity across ancient + modern stories!
    // ========================================================================
    println!("\n  ==================== [阶段 3 · 无标签高层概念自然涌现 (纯 4 跳位移 ΔM_4 = M4M3M2M1 - I)] ====================");
    let mut disps: Vec<Mat8> = Vec::with_capacity(stories.len());
    for st in &stories {
        let es = crawl_4hop_lower(st.edges[0].0, st.edges[3].1, false).0.unwrap();
        let m12 = mat8_mul(&es[1].gl8_op, &es[0].gl8_op);
        let m34 = mat8_mul(&es[3].gl8_op, &es[2].gl8_op);
        disps.push(sub_eye(&mat8_mul(&m34, &m12)));
    }
    let mut nn_hits = 0usize;
    let mut intra_sum = 0.0f64;
    let mut intra_cnt = 0usize;
    let mut inter_sum = 0.0f64;
    let mut inter_cnt = 0usize;
    for i in 0..8 {
        let mut best_j = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for j in 0..stories.len() {
            if i == j { continue; }
            let sc = mat8_cos(&disps[i], &disps[j]);
            if sc > best_s { best_s = sc; best_j = j; }
            if j < 8 {
                if stories[i].archetype == stories[j].archetype {
                    intra_sum += sc; intra_cnt += 1;
                } else {
                    inter_sum += sc; inter_cnt += 1;
                }
            }
        }
        let ok = stories[i].archetype == stories[best_j].archetype;
        if ok { nn_hits += 1; }
        println!(
            "    · {:<16} ──(最近邻 cos={:+.3})──▶ {:<16} [{}]",
            stories[i].tag, best_s, stories[best_j].tag, if ok { "同高层概念✓" } else { "错跨概念✕" }
        );
    }
    // Check trap isolation from both emergent concepts
    for ti in [8usize, 9usize] {
        let max_to_a1 = (0..4).map(|j| mat8_cos(&disps[ti], &disps[j])).fold(f64::NEG_INFINITY, f64::max);
        let max_to_a2 = (4..8).map(|j| mat8_cos(&disps[ti], &disps[j])).fold(f64::NEG_INFINITY, f64::max);
        println!(
            "    · {:<16} | 与概念I最高={:+.3} | 与概念II最高={:+.3}",
            stories[ti].tag, max_to_a1, max_to_a2
        );
    }
    let intra_mean = intra_sum / (intra_cnt.max(1) as f64);
    let inter_mean = inter_sum / (inter_cnt.max(1) as f64);
    println!(
        "\n  [阶段 3 概念涌现汇总] 8条古今4跳故事无标签 1-NN 纯度 = {}/8 ({:.1}%) | 类内4跳位移均值={:+.3} vs 跨类均值={:+.3} (分离度={:+.3})",
        nn_hits, 100.0 * (nn_hits as f64) / 8.0, intra_mean, inter_mean, intra_mean - inter_mean
    );
    println!(
        "  [多级阶梯提速汇总] 冷启动={:?}跳 → H1生效={:?}跳 → H2生效(现代陌生类比)={:?}步 | 拦截漂移支路={}条 | 现代底座0-bit校验={}",
        stage0_hops, stage1_hops, modern_hops, total_drifts_pruned,
        if base.checksum() == base_ck { "PASS (0.0000%遗忘)" } else { "FAIL" }
    );
    println!("  [总耗时: {:.2}s 纯CPU]", t_all.elapsed().as_secs_f64());

    assert_eq!(base.checksum(), base_ck, "Base extractor must remain strictly 0-bit frozen!");
    assert!(total_drifts_pruned >= 4, "Open-loop drift branches in L2/L3 must be pruned!");
    assert!(stage0_hops.iter().all(|&h| h == 4), "Stage 0 cold start must traverse all 4 lower shells!");
    assert!(stage1_hops.iter().all(|&h| h == 2), "Stage 1 H1 macros must compress 4 hops -> 2 steps!");
    assert!(modern_hops.iter().all(|&h| h == 1) && modern_arch_ok == 4, "Stage 2 H2 must compress all 4 unseen modern analogs to 1 step in the exact archetype!");
    assert!(full_trap_rejected, "Full broken polarity/semantic trap T1 must be rejected by both H1 and H2!");
    assert!(half_trap_h1_front_hit && half_trap_h2_rejected, "Half-broken trap T2 must trigger H1_front ONLY and reject H2!");
    assert!(nn_hits == 8 && intra_mean > inter_mean + 0.15, "Pure 4-hop displacement must cleanly emerge both ancient+modern archetypes!");
}
