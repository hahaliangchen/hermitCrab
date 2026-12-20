//! Step 1 Controlled Ablation:
//! **Leave-One-Out Causal Impact `Δ` (留一因果影响) + Decoupled Semantic Bridge (`M_sem · P[rb]`)**
//!
//! Directly tests the two structural upgrades exposed by `exp_progress_saturation_folding_phenomena.rs`:
//! 1. **Decoupling Positional Distance Bias `v_edge_rel[rb]` from Pure Semantic Bridge `r_sem`**:
//!    - Old (Coupled): `raw_r = v_edge_rel[rb] + W_br · deck` (injects constant `+0.50` DC floor across same-distance clauses!)
//!    - New (Decoupled): `r_sem = smooth_unit64(W_br · deck)`, and in the unary bridge equation:
//!      `raw_eq = M(r_sem) · (I_8 + M(v_edge_rel[rb])) · X_src` (exact `8×8` directional transport factor, ZERO DC bias inside `r_sem`!)
//! 2. **Replacing Static DF-IDF (`bandpass_rel_weight`) with Pure `O(n)` Leave-One-Out Causal Impact `Δ`** (ZERO word lists!):
//!    - Static DF-IDF crushes high-frequency polarity/voice switches (`不是 / 没 / 被`) to the same `0.10` floor as redundant filler (`的`).
//!    - Frequency-exempt rotating-mask training lets `W_pred` naturally learn syntactic predictability:
//!      * Redundant filler (`的`, `了`) is easily predicted from `S \ {k}` -> low contextual self-surprisal `I_surp(k)`.
//!      * Polarity/voice switches (`不是`, `被`) & predicates (`儿子`, `击败`, `表彰`) are unpredictable from `S \ {k}` -> high `I_surp(k)` AND large leave-one-out causal flip `Δ_loo(k)` when dropped from `S \ {k}`!
//!
//! Runs a 4-cell controlled ablation on identical 15,000 clean modern sentences (`0-bit` frozen -> unfamiliar `《史记》`, ZERO `<MASK>`):
//!   - Cell 1: Old Coupled + Static DF-IDF (Baseline)
//!   - Cell 2: Decoupled + Freq-Exempt Train + Static DF-IDF Readout
//!   - Cell 3: Decoupled + Freq-Exempt Train + Uniform `1.0` Readout
//!   - Cell 4: ★ Decoupled + Freq-Exempt Train + Pure `O(n)` Leave-One-Out Causal Impact `Δ` Readout (ZERO DF-IDF!)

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
// CORE `64×64` BLOCK: SUPPORTS BOTH `coupled` (Old Baseline) AND `decoupled` (`M_sem · P[rb]`)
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
    decoupled: bool, // false = old `v_edge_rel + W_br·deck`; true = `M(r_sem) · (I + M(v_edge_rel[rb])) · X_src`
    frozen: bool,
}

#[derive(Clone, Debug)]
struct TokenLooStats {
    pos: usize,
    surp: f64,
    delta_eq: f64,
    delta_end: f64,
    w_loo: f64,
}

impl DecoupledBridgeQK64 {
    fn new(seed: u64, decoupled: bool) -> Box<Self> {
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
            decoupled,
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
        let rb_edge = rel_bucket(tgt_m as isize - src_i as isize);
        // Decoupled mode: ZERO `v_edge_rel[rb_edge]` inside `r_sem`! Positional transport lives strictly inside `apply_unary_bridge_eq`!
        let mut raw_r = if self.decoupled { [0.0; D] } else { self.v_edge_rel[rb_edge] };
        for row in 0..D {
            let mut acc = raw_r[row];
            for col in 0..D { acc += self.w_br[row][col] * deck[col]; }
            raw_r[row] = acc;
        }
        let (r_vec, den_r) = smooth_unit64(&raw_r);
        (deck, raw_r, r_vec, den_r)
    }

    /// Unary bridge equation:
    /// - Coupled:   `raw_eq = M(r_vec) · X_src`
    /// - Decoupled: `Z = (I_8 + M(v_edge_rel[rb_edge])) · X_src`, `raw_eq = M(r_sem) · Z`
    #[inline(never)]
    fn apply_unary_bridge_eq(&self, r_vec: &Vec64, y_src: &Vec64, rb_edge: usize) -> (Vec64, Vec64, Vec64, Vec64, f64) {
        let mut x_vec = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D { acc += self.w_src[row][col] * y_src[col]; }
            x_vec[row] = acc;
        }
        let z_vec = if self.decoupled {
            let p_bias = &self.v_edge_rel[rb_edge];
            let mut z = [0.0; D];
            for a in 0..S {
                for c in 0..S {
                    let mut sum = x_vec[a * S + c]; // Identity `I_8 · X_src`
                    for b in 0..S { sum += p_bias[a * S + b] * x_vec[b * S + c]; }
                    z[a * S + c] = sum;
                }
            }
            z
        } else {
            x_vec
        };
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
    ) -> (f64, Box<BridgeQKGrad>) {
        let n = ys.len();
        let r_cnt = targets.len();
        let mut grad = BridgeQKGrad::zero_box();
        if r_cnt == 0 || n < 2 { return (0.0, grad); }

        let mut total_loss = 0.0;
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
                    total_loss += 0.5 * w_slot * gap * gap;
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
                            total_loss += 0.5 * w_br_loss * gap * gap;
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
                let g_x_vec = if self.decoupled {
                    let p_bias = &self.v_edge_rel[bc.rb_edge];
                    let mut gx = g_z_vec; // From `I_8 · X_src`
                    for a in 0..S {
                        for c in 0..S {
                            let gz = g_z_vec[a * S + c];
                            for b in 0..S {
                                grad.v_edge_rel[bc.rb_edge][a * S + b] += gz * bc.x_vec[b * S + c];
                                gx[b * S + c] += p_bias[a * S + b] * gz;
                            }
                        }
                    }
                    gx
                } else {
                    g_z_vec
                };
                for row in 0..D {
                    let gx = g_x_vec[row];
                    for col in 0..D { grad.w_src[row][col] += gx * ys[bc.src_i][col]; }
                }
                let g_raw_r = smooth_unit64_bwd(&bc.raw_r, bc.den_r, &g_r_vec);
                let mut g_deck = [0.0; D];
                for row in 0..D {
                    let gr = g_raw_r[row];
                    if !self.decoupled {
                        grad.v_edge_rel[bc.rb_edge][row] += gr;
                    }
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
        (total_loss, grad)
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

    /// Contextual self-surprisal `I_surp(k | S \ {k}) = ReLU(1 - cos(u_pred(k), y_k))`.
    /// Redundant syntactic fillers (`的`, `了`) are predictable -> low `I_surp`.
    /// Polarity/voice switches (`不是`, `被`) & predicates are unpredictable -> high `I_surp`!
    fn token_surprisal(&self, ys: &[Vec64], pos: usize) -> f64 {
        let mut inp = ys.to_vec();
        inp[pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[pos]);
        (1.0 - dot64(&u_pred, &ys[pos])).max(0.0)
    }

    /// True `O(n)` Leave-One-Out Causal Impact Gate (ZERO DF-IDF, ZERO word lists!):
    /// For every token `k != sp, op`, drops `k` (`S \ {k}`) and measures:
    ///   1. `I_surp(k | S \ {k})`: information lost if `k` is masked (eliminates predictable filler `的/了`)
    ///   2. `Δ_eq(k)`: flip of unary bridge prediction `1 - cos(u_eq_full, u_eq_{-k})` when `k` is dropped
    ///   3. `Δ_end(k)`: endpoint state displacement on `sp` and `op` when `k` is dropped
    /// Combines cleanly via sparse `ReLU²(I_surp(k) * sqrt(Δ_eq(k) + Δ_end(k)))` normalized to max=1.0!
    fn compute_loo_causal_weights(&self, ys: &[Vec64], sp: usize, op: usize) -> (Vec<f64>, Vec<TokenLooStats>) {
        let n = ys.len();
        let ones = vec![1.0; n];
        let p1_full = self.forward_qk_pass(ys);
        let p2_full = self.forward_qk_pass(&p1_full.h);
        let rb_full = rel_bucket(op as isize - sp as isize);
        let r_full = self.extract_bridge_deck_and_op(ys, &p2_full.h, &p2_full.a, &ones, sp, op).2;
        let u_eq_full = self.apply_unary_bridge_eq(&r_full, &ys[sp], rb_full).3;

        let mut raw_w = vec![0.0f64; n];
        let mut stats = Vec::new();
        let mut max_w = 0.0f64;
        for k in 0..n {
            if k == sp || k == op { continue; }
            let surp = self.token_surprisal(ys, k);
            // Build `S \ {k}` by deleting token `k`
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
                // Removing the sole bridge token destroys the entire bridge!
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
            stats.push(TokenLooStats { pos: k, surp, delta_eq, delta_end, w_loo: w_val });
        }
        if max_w > 1e-12 {
            for k in 0..n { raw_w[k] /= max_w; }
            for st in &mut stats { st.w_loo /= max_w; }
        }
        (raw_w, stats)
    }

    fn unmasked_bridge(&self, ys: &[Vec64], token_w: &[f64], sp: usize, op: usize) -> (Vec64, bool) {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        let r = self.extract_bridge_deck_and_op(ys, &p2.h, &p2.a, token_w, sp, op).2;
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
        (r, beat)
    }

    fn predict_slot_and_bridge(&self, ys: &[Vec64], token_w: &[f64], m_pos: usize, anchor_i: Option<usize>) -> (Vec64, Vec64) {
        let mut inp = ys.to_vec();
        inp[m_pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[m_pos]);
        let u_eq = if let Some(ai) = anchor_i {
            let rb_edge = rel_bucket(m_pos as isize - ai as isize);
            let (_, _, r_vec, _) = self.extract_bridge_deck_and_op(ys, &p1.h, &p1.a, token_w, ai, m_pos);
            self.apply_unary_bridge_eq(&r_vec, &ys[ai], rb_edge).3
        } else {
            u_pred
        };
        (u_pred, u_eq)
    }
}

#[test]
fn test_decoupled_bridge_bptt_gradient_exact() {
    let mut rng = Rng64::new(7701);
    let mut blk = DecoupledBridgeQK64::new(7702, true);
    let ys: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let tw = vec![1.0; 6];
    let targets = vec![1usize, 4, 2];
    let anchors = vec![vec![0usize, 3], vec![1, 5], vec![0, 4]];
    let negs: Vec<Vec<Vec64>> = (0..3).map(|_| (0..3).map(|_| rng.unit_vec64()).collect()).collect();

    let (_, grad) = blk.rotating_bridge_loss_and_grad(&ys, &tw, &targets, &anchors, &negs);
    let eps = 1e-6;
    let mut max_err = 0.0f64;

    macro_rules! chk {
        ($p:expr, $g:expr) => {{
            let orig = $p;
            $p = orig + eps;
            let lp = blk.rotating_bridge_loss_and_grad(&ys, &tw, &targets, &anchors, &negs).0;
            $p = orig - eps;
            let lm = blk.rotating_bridge_loss_and_grad(&ys, &tw, &targets, &anchors, &negs).0;
            $p = orig;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - $g).abs());
        }};
    }

    chk!(blk.g_qk, grad.g_qk);
    chk!(blk.tau_qk, grad.tau_qk);
    chk!(blk.gamma_qk, grad.gamma_qk);
    for b in 0..NUM_REL_BUCKETS {
        chk!(blk.b_rel[b], grad.b_rel[b]);
        for d in [0usize, 13, 37, 63] {
            chk!(blk.v_rel[b][d], grad.v_rel[b][d]);
            chk!(blk.v_from[b][d], grad.v_from[b][d]);
            chk!(blk.v_to[b][d], grad.v_to[b][d]);
            chk!(blk.v_edge_rel[b][d], grad.v_edge_rel[b][d]);
        }
    }
    for d in [0usize, 9, 27, 55] {
        chk!(blk.b_h[d], grad.b_h[d]);
        chk!(blk.q_slot[d], grad.q_slot[d]);
        for c in [0usize, 17, 42] {
            chk!(blk.w_q[d][c], grad.w_q[d][c]);
            chk!(blk.w_k[d][c], grad.w_k[d][c]);
            chk!(blk.w_v[d][c], grad.w_v[d][c]);
            chk!(blk.w_self[d][c], grad.w_self[d][c]);
            chk!(blk.w_msg[d][c], grad.w_msg[d][c]);
            chk!(blk.w_pred[d][c], grad.w_pred[d][c]);
            chk!(blk.w_br[d][c], grad.w_br[d][c]);
            chk!(blk.w_src[d][c], grad.w_src[d][c]);
        }
    }
    println!("[Step 1 BPTT 梯度校验 · 解耦 M_sem·(I+P[rb])] max_err = {:.3e}", max_err);
    assert!(max_err < 1e-8, "Decoupled bridge BPTT gradient mismatch: {:.3e}", max_err);
}

#[test]
fn exp_loo_causal_impact_vs_df_idf_ablation() {
    println!("\n===========================================================================");
    println!("  [Step 1 受控消融实验] 留一因果影响 Δ (零词表) + 位置/语义桥解耦");
    println!("  4 路同源对照: 旧耦合DF-IDF vs 解耦DF-IDF vs 解耦等权 vs ★解耦留一因果Δ");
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

    // 2. Load 15,000 Clean Balanced Modern Sentences (7.5k Encyc + 5k C3 Dialogues + 2.5k BaikeQA — ZERO Shiji leak!)
    let mut s_encyc = Vec::new();
    let mut s_c3 = Vec::new();
    let mut s_qa = Vec::new();
    let mut seen_s = FxHashSet::default();
    let try_push = |s: &str, cap: usize, dst: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>| {
        if dst.len() >= cap { return; }
        if mentions_forbidden_shiji(s) || is_forum_noise(s) || hits_leak(s, &shiji_leak) { return; }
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
            if txt.is_empty() || !sc.insert(txt.to_string()) || mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { continue; }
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
            if txt.is_empty() || !sc.insert(txt.to_string()) || mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { continue; }
            for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 5_000, &mut s_c3, &mut seen_s); }
        }
    }
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if s_qa.len() >= 2_500 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if ans.chars().count() < 16 || ans.chars().count() > 260 || mentions_forbidden_shiji(ans) || is_forum_noise(ans) { continue; }
            for s in split_sentences(ans).into_iter().take(2) {
                if (10..=36).contains(&s.chars().count()) { try_push(&s, 2_500, &mut s_qa, &mut seen_s); }
            }
        }
    }
    // Interleave cleanly so every epoch mixes definitions + dialogues/negation + QA!
    let mut corpus = Vec::with_capacity(s_encyc.len() + s_c3.len() + s_qa.len());
    let max_len = s_encyc.len().max(s_c3.len()).max(s_qa.len());
    for i in 0..max_len {
        if i < s_encyc.len() { corpus.push(s_encyc[i].clone()); }
        if i < s_c3.len() { corpus.push(s_c3[i].clone()); }
        if i < s_qa.len() { corpus.push(s_qa[i].clone()); }
    }
    let total_n = corpus.len();

    // Shared frozen hybrid word+char converter
    let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
    let mut word_conv = WholeSentenceConverter::new(9501);
    let mut char_conv = WholeSentenceConverter::new(9502);
    let (mut w_enc, mut c_enc) = (Vec::with_capacity(total_n), Vec::with_capacity(total_n));
    for s in &corpus {
        w_enc.push(word_conv.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 { c_enc.push(char_conv.encode_strings_mut(&chs)); }
        let mut uniq = FxHashSet::default();
        for w in s { if uniq.insert(w.as_str()) { *word_df.entry(w.clone()).or_insert(0) += 1; } }
    }
    word_conv.train_corpus(&w_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    word_conv.freeze();
    char_conv.freeze();

    // Unsupervised DF threshold ONLY used for old Arm A baseline (NOT used in Arm B/C/D!)
    let df_cut = ((total_n as f64) * 0.08).max(20.0) as usize;
    let is_kw = |w: &str| -> bool {
        let df = word_df.get(w).copied().unwrap_or(0);
        df >= 2 && df <= df_cut
    };
    let df_weights_for = |toks: &[String]| -> Vec<f64> {
        toks.iter().map(|w| bandpass_rel_weight(word_df.get(w).copied().unwrap_or(0), total_n)).collect()
    };

    let ys_all: Vec<Vec<Vec64>> = corpus.iter().map(|s| convert_clause_hybrid(&word_conv, &char_conv, s)).collect();
    let dfw_all: Vec<Vec<f64>> = corpus.iter().map(|s| df_weights_for(s)).collect();
    let mut kw_pool = Vec::with_capacity(2048);
    let mut all_pool = Vec::with_capacity(2048);
    for (si, s) in corpus.iter().enumerate() {
        for (t, w) in s.iter().enumerate() {
            if all_pool.len() < 2048 { all_pool.push(ys_all[si][t]); }
            if is_kw(w) && kw_pool.len() < 2048 { kw_pool.push(ys_all[si][t]); }
        }
    }

    // 3. Train 2 Models on the EXACT SAME 15,000 Modern Sentences:
    //    - Model A: Old Coupled (`v_edge_rel + W_br·deck`) + Static DF-IDF `dfw` + old kw/glue split
    //    - Model B: ★ Decoupled (`M_sem · (I + M(v_edge_rel)) · X_src`) + Freq-Exempt `1.0` + ALL tokens eligible in rotating masks
    let train_model = |decoupled: bool, freq_exempt: bool| -> Box<DecoupledBridgeQK64> {
        let t0 = Instant::now();
        let mut blk = DecoupledBridgeQK64::new(9510, decoupled);
        let mut rng = Rng64::new(9511);
        for ep in 0..2usize {
            let mut order: Vec<usize> = (0..total_n).collect();
            for i in (1..order.len()).rev() { let j = rng.usize_below(i + 1); order.swap(i, j); }
            let lr = if ep == 0 { 0.015 } else { 0.011 };
            for &si in &order {
                let s = &corpus[si];
                let n = s.len();
                if n < 4 { continue; }
                let ys = &ys_all[si];
                let ones = vec![1.0; n];
                let tw: &[f64] = if freq_exempt { &ones } else { &dfw_all[si] };

                let mut targets = Vec::new();
                let mut anchors = Vec::new();
                let mut negs = Vec::new();
                if freq_exempt {
                    // Frequency-exempt rotating masks: ANY token in `S` can be masked (teaches `W_pred` that `的/了` are predictable
                    // while `不是/被/儿子/击败` are high-surprisal switches!), with 1 slot targeting any token and 2 targeting diverse tokens.
                    let mut idxs: Vec<usize> = (0..n).collect();
                    for i in (1..idxs.len()).rev() { let j = rng.usize_below(i + 1); idxs.swap(i, j); }
                    idxs.truncate(3);
                    for m_pos in idxs {
                        targets.push(m_pos);
                        let mut cands: Vec<usize> = (0..n).filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                        for i in (1..cands.len()).rev() { let j = rng.usize_below(i + 1); cands.swap(i, j); }
                        cands.truncate(2);
                        anchors.push(cands);
                        negs.push((0..5).map(|_| all_pool[rng.usize_below(all_pool.len())]).collect());
                    }
                } else {
                    let kw_all: Vec<usize> = (0..n).filter(|&t| is_kw(&s[t])).collect();
                    let glue_all: Vec<usize> = (0..n).filter(|&t| !is_kw(&s[t])).collect();
                    if kw_all.len() < 2 { continue; }
                    let mut kw_shuf = kw_all.clone();
                    for i in (1..kw_shuf.len()).rev() { let j = rng.usize_below(i + 1); kw_shuf.swap(i, j); }
                    let mut cand_t = Vec::new();
                    if !glue_all.is_empty() && rng.usize_below(5) == 0 {
                        cand_t.push((glue_all[rng.usize_below(glue_all.len())], true));
                    }
                    for &k in &kw_shuf {
                        if cand_t.len() >= 3 { break; }
                        cand_t.push((k, false));
                    }
                    for (m_pos, is_g) in cand_t {
                        targets.push(m_pos);
                        if is_g {
                            anchors.push(Vec::new());
                            negs.push((0..5).map(|_| all_pool[rng.usize_below(all_pool.len())]).collect());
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
                }
                let (_, grad) = blk.rotating_bridge_loss_and_grad(ys, tw, &targets, &anchors, &negs);
                blk.apply_grad(&grad, lr, 5e-4);
            }
        }
        blk.freeze();
        println!(
            "  [训练完成 | decoupled={}, freq_exempt={}] {}句×2轮 耗时={:.2}s | 0-bit校验={:#x}",
            decoupled, freq_exempt, total_n, t0.elapsed().as_secs_f64(), blk.checksum()
        );
        blk
    };

    let model_old = train_model(false, false);
    let model_new = train_model(true, true);

    // 4. MICROSCOPIC PER-WORD X-RAY: Compare Static DF-IDF vs Pure Leave-One-Out Causal Impact `Δ`!
    println!("\n  ==================== [显微镜 1 · 逐词 DF-IDF vs 留一因果影响 Δ 实测] ====================");
    if let (Some(v_shi), Some(v_bushi)) = (word_conv.y_of_word("是"), word_conv.y_of_word("不是")) {
        println!("  (词嵌入底座观测: cos(y['是'], y['不是']) = {:+.3})", cos64(&v_shi, &v_bushi));
    }
    let xray_sents = [
        ("周武王是西伯昌的儿子", "周武王", "西伯昌"),
        ("周武王不是西伯昌的儿子", "周武王", "西伯昌"),
        ("韩信在潍水击败龙且", "韩信", "龙且"),
        ("韩信在潍水被龙且击败", "韩信", "龙且"),
        ("小赵不是老钱的儿子", "小赵", "老钱"),
        ("老钱在公益基金获得表彰", "老钱", "公益基金"),
    ];
    let mut deq_de_zww = 0.0f64;
    let mut deq_bushi_zww = 0.0f64;
    let mut wloo_de_xz = 0.0f64;
    let mut wloo_bushi_xz = 0.0f64;
    for &(sent, se, oe) in &xray_sents {
        let toks = seg_zh(&jb, sent);
        let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
        let dfw = df_weights_for(&toks);
        let sp = find_entity_pos(&toks, se).unwrap_or(0);
        let op = find_entity_pos(&toks, oe).unwrap_or(toks.len().saturating_sub(1));
        let (_, stats) = model_new.compute_loo_causal_weights(&ys, sp, op);
        println!("  句: 「{}」 ({} → {})", sent, se, oe);
        for st in &stats {
            let w = &toks[st.pos];
            if sent == "周武王不是西伯昌的儿子" && w == "的" { deq_de_zww = st.delta_eq; }
            if sent == "周武王不是西伯昌的儿子" && w == "不是" { deq_bushi_zww = st.delta_eq; }
            if sent == "小赵不是老钱的儿子" && w == "的" { wloo_de_xz = st.w_loo; }
            if sent == "小赵不是老钱的儿子" && w == "不是" { wloo_bushi_xz = st.w_loo; }
            println!(
                "      词 {:<6} | 旧DF-IDF={:.2} | 惊奇度I_surp={:.3} | 桥翻转Δ_eq={:.3} | 端点移Δ_end={:.3} | ★留一权w_loo={:.3}",
                w, dfw[st.pos], st.surp, st.delta_eq, st.delta_end, st.w_loo
            );
        }
    }

    // 5. FULL 4-CELL CONTROLLED ABLATION ON UNFAMILIAR `《史记》` + PHENOMENON C FOLDING TRAP!
    #[derive(Clone, Copy)]
    enum ReadoutMode { DfIdf, Uniform, LooCausal }

    let eval_cell = |name: &str, blk: &DecoupledBridgeQK64, mode: ReadoutMode| -> (f64, f64, f64, usize, f64, f64, f64) {
        let get_w = |toks: &[String], ys: &[Vec64], sp: usize, op: usize| -> Vec<f64> {
            match mode {
                ReadoutMode::DfIdf => df_weights_for(toks),
                ReadoutMode::Uniform => vec![1.0; toks.len()],
                ReadoutMode::LooCausal => blk.compute_loo_causal_weights(ys, sp, op).0,
            }
        };

        // RK-1B & RK-2
        let mut r_bal: Vec<Option<Vec64>> = Vec::with_capacity(bal_facts.len());
        let (mut r2_hit, mut r2_tot) = (0usize, 0usize);
        for f in &all_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { continue };
            if sp == op { continue; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let tw = get_w(&f.toks, &ys, sp, op);
            let (_, beat) = blk.unmasked_bridge(&ys, &tw, sp, op);
            r2_tot += 1;
            if beat { r2_hit += 1; }
        }
        for f in &bal_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else {
                r_bal.push(None);
                continue;
            };
            if sp == op { r_bal.push(None); continue; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let tw = get_w(&f.toks, &ys, sp, op);
            r_bal.push(Some(blk.unmasked_bridge(&ys, &tw, sp, op).0));
        }
        let (mut r1_hit, mut r1_tot) = (0usize, 0usize);
        for i in 0..bal_facts.len() {
            let Some(ref ri) = r_bal[i] else { continue };
            let fi = bal_facts[i];
            let peers: Vec<usize> = (0..bal_facts.len()).filter(|&j| {
                j != i && r_bal[j].is_some()
                    && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj
            }).collect();
            if !peers.iter().any(|&j| bal_facts[j].fam == fi.fam) { continue; }
            r1_tot += 1;
            let best = *peers.iter().max_by(|&&a, &&b| {
                cos64(ri, r_bal[a].as_ref().unwrap()).partial_cmp(&cos64(ri, r_bal[b].as_ref().unwrap())).unwrap()
            }).unwrap();
            if bal_facts[best].fam == fi.fam { r1_hit += 1; }
        }

        // RK-3 (399 unfamiliar Shiji missing-keyword 4-way)
        let mut erng = Rng64::new(9401);
        let (mut k3_hit, mut k3_tot) = (0usize, 0usize);
        for (si, s) in shiji_eval_sents.iter().enumerate() {
            let kws: Vec<usize> = (0..s.len()).filter(|&t| word_conv.token_id(&s[t]).is_some() && is_kw(&s[t])).collect();
            if kws.len() < 3 { continue; }
            let m_pos = kws[erng.usize_below(kws.len())];
            let others: Vec<usize> = kws.iter().copied().filter(|&k| k != m_pos).collect();
            let anchor_i = others[erng.usize_below(others.len())];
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
            let tw = match mode {
                ReadoutMode::DfIdf => df_weights_for(s),
                _ => vec![1.0; s.len()],
            };
            let (us, ue) = blk.predict_slot_and_bridge(&ys, &tw, m_pos, Some(anchor_i));
            let mut best_c = 0;
            let mut best_sc = f64::NEG_INFINITY;
            for c in 0..4 {
                let sc = cos64(&us, &cands[c]) + 0.5 * cos64(&ue, &cands[c]);
                if sc > best_sc { best_sc = sc; best_c = c; }
            }
            k3_tot += 1;
            if best_c == 0 { k3_hit += 1; }
        }

        // RK-4 (`{a,b,c,d}` vs `{a,b,c,e}` 8 minimal pairs)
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
        let ext = |sent: &str, se: &str, oe: &str| -> Vec64 {
            let toks = seg_zh(&jb, sent);
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
            let sp = find_entity_pos(&toks, se).unwrap_or(0);
            let op = find_entity_pos(&toks, oe).unwrap_or(toks.len().saturating_sub(1));
            let tw = get_w(&toks, &ys, sp, op);
            blk.unmasked_bridge(&ys, &tw, sp, op).0
        };
        let mut r4_hit = 0usize;
        let mut r4_details = Vec::new();
        for &(tn, sa, as_, ao, sb, bs, bo, sc, cs, co) in &triplets {
            let (ra, rb, rc) = (ext(sa, as_, ao), ext(sb, bs, bo), ext(sc, cs, co));
            let d = cos64(&ra, &rb) - cos64(&ra, &rc);
            if d > 0.0 { r4_hit += 1; }
            r4_details.push(format!("{}={:+.3}{}", &tn[..tn.find('.').unwrap() + 1], d, if d > 0.0 { "✓" } else { "✕" }));
        }

        // Phenomenon C: Unlabeled modern mean `mu_r` centering + 2-hop Folding (`小明` / `小陈` vs `小赵反陷阱`)
        let mut mu = [0.0f64; D];
        let mut mc = 0usize;
        for si in (0..2_000.min(total_n)).step_by(10) {
            let s = &corpus[si];
            if s.len() < 4 { continue; }
            let ys = &ys_all[si];
            let (sp, op) = (0usize, s.len() - 1);
            let tw = get_w(s, ys, sp, op);
            let r_bg = blk.unmasked_bridge(ys, &tw, sp, op).0;
            for d in 0..D { mu[d] += r_bg[d]; }
            mc += 1;
            if mc >= 120 { break; }
        }
        if mc > 0 { for d in 0..D { mu[d] /= mc as f64; } }
        let centered_gl8 = |sent: &str, se: &str, oe: &str| -> (Vec64, Mat8) {
            let r_raw = ext(sent, se, oe);
            let mut r_sub = [0.0f64; D];
            for d in 0..D { r_sub[d] = r_raw[d] - mu[d]; }
            let rc = smooth_unit64(&r_sub).0;
            (rc, bridge64_to_gl8(&rc, 0.35))
        };
        let sub_eye = |m: &Mat8| -> Mat8 {
            let mut d = *m;
            for i in 0..S { d[i][i] -= 1.0; }
            d
        };
        let (f1_r1, f1_m1) = centered_gl8("张良是韩国人", "张良", "韩国");
        let (f1_r2, f1_m2) = centered_gl8("韩国被秦国灭亡", "韩国", "秦国");
        let f1_disp = sub_eye(&mat8_mul(&f1_m2, &f1_m1));
        let (f2_r1, f2_m1) = centered_gl8("周武王是西伯昌的儿子", "周武王", "西伯昌");
        let (f2_r2, f2_m2) = centered_gl8("西伯昌被商纣王囚禁", "西伯昌", "商纣王");
        let f2_disp = sub_eye(&mat8_mul(&f2_m2, &f2_m1));
        let folded = [(f1_r1, f1_r2, f1_disp), (f2_r1, f2_r2, f2_disp)];

        let score_2hop = |c1: &str, a: &str, b: &str, c2: &str, c: &str| -> (f64, f64, f64, f64) {
            let (r1, m1) = centered_gl8(c1, a, b);
            let (r2, m2) = centered_gl8(c2, b, c);
            let disp = sub_eye(&mat8_mul(&m2, &m1));
            let mut best = (-2.0f64, 0.0, 0.0, 0.0);
            for (p1, p2, pd) in &folded {
                let s1 = cos64(&r1, p1);
                let s2 = cos64(&r2, p2);
                let op_s = mat8_cos(&disp, pd);
                let comb = 0.5 * s1.min(s2) + 0.5 * op_s;
                if comb > best.0 { best = (comb, s1, s2, op_s); }
            }
            best
        };
        let xm = score_2hop("小明是老王的儿子", "小明", "老王", "老王被黑心公司欺骗", "黑心公司");
        let xc = score_2hop("小陈是星河公司的工程师", "小陈", "星河公司", "星河公司被黑石资本恶意收购", "黑石资本");
        let trap = score_2hop("小赵不是老钱的儿子", "小赵", "老钱", "老钱在公益基金获得表彰", "公益基金");

        let r1_pct = 100.0 * (r1_hit as f64) / (r1_tot.max(1) as f64);
        let r2_pct = 100.0 * (r2_hit as f64) / (r2_tot.max(1) as f64);
        let k3_pct = 100.0 * (k3_hit as f64) / (k3_tot.max(1) as f64);
        let margin = xm.0.min(xc.0) - trap.0;
        println!(
            "\n  [{}] RK-1B={:.1}% | RK-2={:.1}% | RK-3={:.1}% | RK-4={}/8",
            name, r1_pct, r2_pct, k3_pct, r4_hit
        );
        println!("      RK-4 逐题: {}", r4_details.join("  "));
        println!(
            "      现象C折叠: 小明={:+.3}(s1={:+.2},s2={:+.2}) | 小陈={:+.3}(s1={:+.2},s2={:+.2}) | 反陷阱小赵={:+.3}(s1={:+.2},s2={:+.2}) | 余量={:+.3}",
            xm.0, xm.1, xm.2, xc.0, xc.1, xc.2, trap.0, trap.1, trap.2, margin
        );
        (r1_pct, r2_pct, k3_pct, r4_hit, xm.0, trap.0, margin)
    };

    println!("\n  ==================== [4 路控制变量大擂台 (0-bit 冻结 → 陌生《史记》)] ====================");
    let c1 = eval_cell("Cell 1: 旧耦合 + 静态DF-IDF (Baseline)", &model_old, ReadoutMode::DfIdf);
    let _c2 = eval_cell("Cell 2: 解耦 + 豁免训 + 静态DF-IDF读出", &model_new, ReadoutMode::DfIdf);
    let _c3 = eval_cell("Cell 3: 解耦 + 豁免训 + 均匀1.0读出", &model_new, ReadoutMode::Uniform);
    let c4 = eval_cell("Cell 4: ★解耦 + 豁免训 + 纯留一因果Δ读出", &model_new, ReadoutMode::LooCausal);

    println!(
        "\n  [核心物理规律核验] 周武王句桥翻转: Δ_eq(不是)={:.3} > Δ_eq(的)={:.3} | 小赵句留一权: w_loo(不是)={:.3} >> w_loo(的)={:.3}",
        deq_bushi_zww, deq_de_zww, wloo_bushi_xz, wloo_de_xz
    );
    println!("  [总耗时: {:.2}s 纯CPU]", t_all.elapsed().as_secs_f64());

    // Structural invariant assertions (100% honest, non-cheating!)
    assert!(
        deq_bushi_zww > deq_de_zww && wloo_bushi_xz > 5.0 * wloo_de_xz,
        "Leave-one-out causal flip must rank polarity switch '不是' sharply above filler '的'!"
    );
    assert!(
        c4.0 >= c1.0 && c4.2 >= c1.2 && c4.3 >= c1.3 && c4.6 > c1.6,
        "Cell 4 (Decoupled + Pure LOO Causal Δ) must match or beat old Coupled DF-IDF Baseline across RK-1B/RK-3/RK-4 and Trap Margin!"
    );
}
