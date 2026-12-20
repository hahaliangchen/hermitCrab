//! Pure-CPU Scaling Curve Experiment (`12,000 -> 30,000 -> 60,000` Clean Modern Chinese Sentences):
//! Measures how HermitCrab's `~33K`-param **Stateful Rotating Keyword Masking (+11% DF-Glue Probes) +
//! DF-Bandpass Unary `8×8` Bridge Operator** scales with clean modern Chinese corpus size on PURE CPU,
//! evaluated strictly ZERO-SHOT (`0-bit` frozen, ZERO `<MASK>` on RK-1B/RK-2/RK-4) on unfamiliar `《史记》`!
//!
//! Strict Anti-Leakage & Clean Corpus Pipeline:
//! - Sources (strictly modern Chinese, zero ancient history books):
//!   1. `CMRC2018 train` (Chinese Wikipedia paragraphs)
//!   2. `C3 train` (Reading comprehension & modern stories)
//!   3. `WikiHow` (Modern procedural commonsense)
//!   4. `youth_encyc_segmented.txt` (Youth Encyclopedia)
//!   5. `life_tips_segmented.txt` (Everyday commonsense)
//!   6. `BaikeQA2019 train` (Streamed via `BufReader`, forum-slang filtered)
//! - ALL paragraphs hitting ANY 10-char `《史记》` window OR mentioning ANY banned ancient figure are purged!

use hermitcrab_rs::v2::math64::{
    checksum_f64_slice, cos64, dot64, matvec64_unit, normalize64, smooth_unit64,
    smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, Rng64, Vec64, D, S,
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
    if chs.len() < 10 {
        return false;
    }
    for i in 0..=chs.len() - 10 {
        let w: String = chs[i..i + 10].iter().collect();
        if leak_set.contains(&w) {
            return true;
        }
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

// ============================================================================
// CORE ENGINE: `RotatingMaskBridgeOp64` (~33K params, Pure CPU, Zero Softmax, Zero Residual)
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

struct RotatingMaskBridgeOp64 {
    w_q: [[f64; D]; D], w_k: [[f64; D]; D], w_v: [[f64; D]; D],
    w_self: [[f64; D]; D], w_msg: [[f64; D]; D], w_pred: [[f64; D]; D],
    w_br: [[f64; D]; D], w_src: [[f64; D]; D],
    b_h: Vec64, b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS], v_from: [Vec64; NUM_REL_BUCKETS],
    v_to: [Vec64; NUM_REL_BUCKETS], v_edge_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64, g_qk: f64, tau_qk: f64, gamma_qk: f64,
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
        })
    }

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

    fn analyze_unmasked(&self, ys: &[Vec64]) -> (Vec<Vec64>, Vec<f64>) {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        (p2.h, p2.a)
    }

    fn bridge_op_unmasked(&self, ys: &[Vec64], hs: &[Vec64], a_mat: &[f64], info_w: &[f64], src_i: usize, tgt_j: usize) -> Vec64 {
        self.extract_bridge_deck_and_op(ys, hs, a_mat, info_w, src_i, tgt_j).2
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

#[test]
fn exp_scale_modern_corpus_12k_30k_60k_pure_cpu() {
    println!("\n===========================================================================");
    println!("  [纯CPU语料缩放曲线] 现代干净中文 12,000 → 30,000 → 60,000 句 (3.3万参数底座)");
    println!("  0-bit冻结 → 固定同一批陌生《史记》零样本盲测 (RK-1B / RK-2 / RK-3 / RK-4)");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load Unfamiliar `《史记》` Benchmark Suite (exact same evaluation set across all 3 scales!)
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

    // 2. Build a 60,000-sentence STRICTLY CLEAN MODERN CHINESE pool (zero `《史记》`, zero forum spam!)
    let t_load = Instant::now();
    let mut pool: Vec<Vec<String>> = Vec::with_capacity(62_000);
    let mut seen_s = FxHashSet::default();
    let mut purged = 0usize;

    let mut try_push = |s: &str, max_cap: usize, pool: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>, purged: &mut usize| -> bool {
        if pool.len() >= max_cap { return false; }
        if mentions_forbidden_shiji(s) || is_forum_noise(s) || hits_leak(s, &shiji_leak) {
            *purged += 1;
            return false;
        }
        let ws = seg_zh(&jb, s);
        if (6..=20).contains(&ws.len()) && seen_s.insert(ws.join("")) {
            pool.push(ws);
            return true;
        }
        false
    };

    // Source 1: CMRC2018 train (up to 18,000 Wikipedia sentences)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut seen_ctx = FxHashSet::default();
        for ln in raw.lines() {
            if pool.len() >= 18_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !seen_ctx.insert(txt.to_string()) { continue; }
            if mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { purged += 1; continue; }
            for s in split_sentences(txt).into_iter().take(8) {
                try_push(&s, 18_000, &mut pool, &mut seen_s, &mut purged);
            }
        }
    }
    let n_cmrc = pool.len();

    // Source 2: C3 train (up to +12,000 modern stories/dialogues -> 30,000)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut seen_ctx = FxHashSet::default();
        for ln in raw.lines() {
            if pool.len() >= 30_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !seen_ctx.insert(txt.to_string()) { continue; }
            if mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { purged += 1; continue; }
            for s in split_sentences(txt).into_iter().take(8) {
                try_push(&s, 30_000, &mut pool, &mut seen_s, &mut purged);
            }
        }
    }
    let n_c3 = pool.len() - n_cmrc;

    // Source 3: WikiHow (up to +6,000 -> 36,000)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            if pool.len() >= 36_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let txt = v["zh"].as_str().unwrap_or("").trim();
            if txt.is_empty() { continue; }
            for s in split_sentences(txt).into_iter().take(4) {
                try_push(&s, 36_000, &mut pool, &mut seen_s, &mut purged);
            }
        }
    }
    let n_wiki = pool.len() - n_cmrc - n_c3;

    // Source 4 & 5: Youth Encyclopedia + Life Tips (up to +10,000 -> 46,000)
    for rel in [
        "multidomain_washed/youth_encyc_segmented.txt",
        "multidomain_washed/life_tips_segmented.txt",
    ] {
        if let Ok(raw) = fs::read_to_string(workspace_data_path(rel)) {
            for ln in raw.lines() {
                if pool.len() >= 46_000 { break; }
                let joined = ln.replace(' ', "");
                for s in split_sentences(&joined) {
                    try_push(&s, 46_000, &mut pool, &mut seen_s, &mut purged);
                }
            }
        }
    }
    let n_encyc = pool.len() - n_cmrc - n_c3 - n_wiki;

    // Source 6: Stream BaikeQA2019 train cleanly via BufReader up to 60,000 total!
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if pool.len() >= 60_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if ans.chars().count() < 16 || ans.chars().count() > 260 { continue; }
            if mentions_forbidden_shiji(ans) || is_forum_noise(ans) { continue; }
            for s in split_sentences(ans).into_iter().take(2) {
                if s.chars().count() >= 10 && s.chars().count() <= 36 {
                    try_push(&s, 60_000, &mut pool, &mut seen_s, &mut purged);
                }
            }
        }
    }
    let n_baike = pool.len() - n_cmrc - n_c3 - n_wiki - n_encyc;
    // Shuffle the 60k pool deterministically so 12k / 30k / 60k are stratified prefixes across ALL domains!
    let mut shuf_rng = Rng64::new(7100);
    for i in (1..pool.len()).rev() {
        let j = shuf_rng.usize_below(i + 1);
        pool.swap(i, j);
    }

    println!(
        "  [现代干净语料池构建完成] 总计={}句 (CMRC={} + C3={} + WikiHow={} + 百科常识={} + BaikeQA={}) | 严剔史记/噪声={} | 加载耗时={:.2}s",
        pool.len(), n_cmrc, n_c3, n_wiki, n_encyc, n_baike, purged, t_load.elapsed().as_secs_f64()
    );

    // Fixed RK-4 minimal-pair triplets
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

    // Pre-build a fixed RK-3 problem list (using words appearing in the 12k base so ALL 3 scales answer the EXACT SAME questions!)
    let mut base12_df: FxHashMap<String, usize> = FxHashMap::default();
    for s in pool.iter().take(12_000) {
        let u: FxHashSet<&str> = s.iter().map(|w| w.as_str()).collect();
        for w in u { *base12_df.entry(w.to_string()).or_insert(0) += 1; }
    }
    let mut erng = Rng64::new(7401);
    let mut fixed_rk3: Vec<(usize, usize, usize, Vec<String>)> = Vec::new(); // (si, m_pos, anchor_i, 4 cand words)
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        let kws: Vec<usize> = (0..s.len())
            .filter(|&t| {
                let d = *base12_df.get(s[t].as_str()).unwrap_or(&0);
                d >= 2 && d <= 960
            })
            .collect();
        if kws.len() < 2 { continue; }
        let m_pos = kws[erng.usize_below(kws.len())];
        let others: Vec<usize> = kws.iter().copied().filter(|&k| k != m_pos).collect();
        let anchor_i = others[erng.usize_below(others.len())];
        let mut cands = vec![s[m_pos].clone()];
        while cands.len() < 4 {
            let osi = erng.usize_below(shiji_eval_sents.len());
            if osi == si { continue; }
            let ot = erng.usize_below(shiji_eval_sents[osi].len());
            let w = &shiji_eval_sents[osi][ot];
            let d = *base12_df.get(w.as_str()).unwrap_or(&0);
            if w != &s[m_pos] && !cands.contains(w) && d >= 2 && d <= 960 {
                cands.push(w.clone());
            }
        }
        fixed_rk3.push((si, m_pos, anchor_i, cands));
    }

    struct ScaleRow {
        n_sents: usize,
        vocab: usize,
        shiji_oov_pct: f64,
        train_s: f64,
        rk1b_pct: f64,
        rk2_pct: f64,
        rk3_slot_pct: f64,
        rk3_eq_pct: f64,
        rk3_joint_pct: f64,
        rk4_ok: usize,
        rk4_avg_delta: f64,
    }
    let mut rows: Vec<ScaleRow> = Vec::new();

    for &scale_n in &[12_000usize, 30_000, 60_000] {
        let n_use = scale_n.min(pool.len());
        let sents = &pool[..n_use];
        let ts = Instant::now();

        let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
        let mut word_conv = WholeSentenceConverter::new(7201);
        let mut char_conv = WholeSentenceConverter::new(7202);
        let (mut w_enc, mut c_enc) = (Vec::with_capacity(n_use), Vec::with_capacity(n_use));
        for s in sents {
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

        let df_cut = ((n_use as f64) * 0.08) as usize;
        let is_kw = |w: &str| { let d = *word_df.get(w).unwrap_or(&0); d >= 2 && d <= df_cut.max(20) };
        let is_glue = |w: &str| *word_df.get(w).unwrap_or(&0) > df_cut.max(20);
        let info_for = |toks: &[String]| -> Vec<f64> {
            toks.iter().map(|w| bandpass_rel_weight(*word_df.get(w.as_str()).unwrap_or(&0), n_use)).collect()
        };

        // Precompute word-level hybrid vectors & negative pools
        let ys_all: Vec<Vec<Vec64>> = sents.iter().map(|s| convert_clause_hybrid(&word_conv, &char_conv, s)).collect();
        let iw_all: Vec<Vec<f64>> = sents.iter().map(|s| info_for(s)).collect();
        let (mut kw_pool, mut glue_pool) = (Vec::new(), Vec::new());
        for (si, s) in sents.iter().enumerate() {
            for (ti, w) in s.iter().enumerate() {
                if is_kw(w) { kw_pool.push(ys_all[si][ti]); }
                else if is_glue(w) { glue_pool.push(ys_all[si][ti]); }
            }
        }

        // Train 2 epochs pure CPU (exact same hyperparams across 12k / 30k / 60k!)
        let mut model = RotatingMaskBridgeOp64::new(7300);
        let mut rng = Rng64::new(7301);
        let mut order: Vec<usize> = (0..n_use).collect();
        for ep in 0..2 {
            for i in (1..order.len()).rev() { let j = rng.usize_below(i + 1); order.swap(i, j); }
            let lr = 0.015 / (1.0 + 0.35 * (ep as f64));
            for &si in &order {
                let s = &sents[si];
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
                let grad = model.rotating_bridge_loss_and_grad(ys, iw, &targets, &anchors, &negs);
                model.apply_grad(&grad, lr, 5e-4);
            }
        }
        let ck = model.checksum();
        let train_s = ts.elapsed().as_secs_f64();

        // Measure `《史记》` OOV rate under this modern scale
        let (mut tot_tok, mut oov_tok) = (0usize, 0usize);
        for s in &shiji_eval_sents {
            for w in s {
                tot_tok += 1;
                if word_conv.token_id(w).is_none() { oov_tok += 1; }
            }
        }
        let shiji_oov_pct = 100.0 * (oov_tok as f64) / (tot_tok.max(1) as f64);

        // RK-1B (32 queried facts, ZERO `<MASK>`, ZERO shared entity names)
        let q_brs: Vec<Option<Vec64>> = bal_facts.iter().map(|f| {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { return None };
            if sp == op { return None; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let iw = info_for(&f.toks);
            let (hs, a) = model.analyze_unmasked(&ys);
            Some(model.bridge_op_unmasked(&ys, &hs, &a, &iw, sp, op))
        }).collect();
        let (mut r1b_hit, mut r1b_tot) = (0usize, 0usize);
        for i in 0..bal_facts.len() {
            let Some(ri) = q_brs[i] else { continue };
            let fi = bal_facts[i];
            let peers: Vec<usize> = (0..bal_facts.len()).filter(|&j| {
                j != i && q_brs[j].is_some()
                    && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj
            }).collect();
            if peers.iter().any(|&j| bal_facts[j].fam == fi.fam) {
                r1b_tot += 1;
                let best = *peers.iter().max_by(|&&a, &&b| cos64(&ri, &q_brs[a].unwrap()).partial_cmp(&cos64(&ri, &q_brs[b].unwrap())).unwrap()).unwrap();
                if bal_facts[best].fam == fi.fam { r1b_hit += 1; }
            }
        }

        // RK-2 (152 unfamiliar Shiji entity-pair bridging, ZERO `<MASK>`)
        let (mut r2_hit, mut r2_tot) = (0usize, 0usize);
        for f in &all_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { continue };
            if sp == op || f.toks.len() < 5 { continue; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let (_, a_mat) = model.analyze_unmasked(&ys);
            let n = f.toks.len();
            let link_sc = |u: usize, v: usize| -> f64 {
                let dir = 0.5 * (a_mat[u * n + v] + a_mat[v * n + u]);
                let mut b2 = 0.0f64;
                for r in 0..n {
                    if r == u || r == v { continue; }
                    let s1 = 0.5 * (a_mat[u * n + r] + a_mat[r * n + u]);
                    let s2 = 0.5 * (a_mat[v * n + r] + a_mat[r * n + v]);
                    b2 = b2.max((s1 * s2).sqrt());
                }
                dir + b2
            };
            let so = link_sc(sp, op);
            let (mut sum_o, mut cnt_o) = (0.0, 0usize);
            for u in 0..n { for v in (u + 1)..n { if !((u == sp && v == op) || (u == op && v == sp)) { sum_o += link_sc(u, v); cnt_o += 1; } } }
            if cnt_o > 0 { r2_tot += 1; if so > sum_o / (cnt_o as f64) { r2_hit += 1; } }
        }

        // RK-3 (Fixed 399 unfamiliar Shiji missing-keyword 4-way inference!)
        let (mut k3_slot, mut k3_eq, mut k3_joint) = (0usize, 0usize, 0usize);
        for (si, m_pos, anchor_i, cand_ws) in &fixed_rk3 {
            let s = &shiji_eval_sents[*si];
            let ys = convert_clause_hybrid(&word_conv, &char_conv, s);
            let iw = info_for(s);
            let cands: Vec<Vec64> = cand_ws.iter().map(|w| convert_clause_hybrid(&word_conv, &char_conv, std::slice::from_ref(w))[0]).collect();
            let (u_s, u_e) = model.predict_slot_and_bridge(&ys, &iw, *m_pos, Some(*anchor_i));
            if (0..4).max_by(|&a, &b| cos64(&u_s, &cands[a]).partial_cmp(&cos64(&u_s, &cands[b])).unwrap()).unwrap() == 0 { k3_slot += 1; }
            if (0..4).max_by(|&a, &b| cos64(&u_e, &cands[a]).partial_cmp(&cos64(&u_e, &cands[b])).unwrap()).unwrap() == 0 { k3_eq += 1; }
            if (0..4).max_by(|&a, &b| (cos64(&u_s, &cands[a]) + cos64(&u_e, &cands[a])).partial_cmp(&(cos64(&u_s, &cands[b]) + cos64(&u_e, &cands[b]))).unwrap()).unwrap() == 0 { k3_joint += 1; }
        }

        // RK-4 (8 `{a,b,c,d}` vs `{a,b,c,e}` minimal pairs, ZERO `<MASK>`)
        let get_br = |sent: &str, s_ent: &str, o_ent: &str| -> Vec64 {
            let toks = seg_zh(&jb, sent);
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
            let iw = info_for(&toks);
            let (hs, a) = model.analyze_unmasked(&ys);
            let sp = find_entity_pos(&toks, s_ent).unwrap_or(0);
            let op = find_entity_pos(&toks, o_ent).unwrap_or(toks.len().saturating_sub(1));
            model.bridge_op_unmasked(&ys, &hs, &a, &iw, sp, op)
        };
        let (mut r4_ok, mut sum_d) = (0usize, 0.0f64);
        for &(_, sa, as_, ao, sb, bs, bo, sc, cs, co) in &triplets {
            let (ra, rb, rc) = (get_br(sa, as_, ao), get_br(sb, bs, bo), get_br(sc, cs, co));
            let d = cos64(&ra, &rb) - cos64(&ra, &rc);
            sum_d += d;
            if d > 0.0 { r4_ok += 1; }
        }

        assert!(word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit());
        assert_eq!(model.checksum(), ck);

        let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
        let row = ScaleRow {
            n_sents: n_use,
            vocab: word_conv.vocab_size(),
            shiji_oov_pct,
            train_s,
            rk1b_pct: pct(r1b_hit, r1b_tot),
            rk2_pct: pct(r2_hit, r2_tot),
            rk3_slot_pct: pct(k3_slot, fixed_rk3.len()),
            rk3_eq_pct: pct(k3_eq, fixed_rk3.len()),
            rk3_joint_pct: pct(k3_joint, fixed_rk3.len()),
            rk4_ok: r4_ok,
            rk4_avg_delta: sum_d / 8.0,
        };
        println!(
            "  [规模 {:>6} 句 | 词表 {:>6} | 史记OOV {:>4.1}% | 纯CPU {:>5.1}s] RK-1B={:.1}% | RK-2={:.1}% | RK-3槽={:.1}% (一元桥={:.1}%, 联合={:.1}%) | RK-4={}/8 (均Δ={:+.3})",
            row.n_sents, row.vocab, row.shiji_oov_pct, row.train_s,
            row.rk1b_pct, row.rk2_pct, row.rk3_slot_pct, row.rk3_eq_pct, row.rk3_joint_pct, row.rk4_ok, row.rk4_avg_delta
        );
        rows.push(row);
    }

    println!("\n  ==================== [纯CPU 3.3万参数寄居蟹 · 现代语料缩放曲线汇总] ====================");
    println!("  规模(句) | 现代词表 | 史记OOV | 纯CPU耗时 | RK-1B定向 | RK-2架桥 | RK-3槽反推 | RK-3一元桥 | RK-4换词(均Δ)");
    for r in &rows {
        println!(
            "  {:>8} | {:>8} | {:>6.1}% | {:>8.1}s | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>9.1}% | {}/8 ({:+.3})",
            r.n_sents, r.vocab, r.shiji_oov_pct, r.train_s,
            r.rk1b_pct, r.rk2_pct, r.rk3_slot_pct, r.rk3_eq_pct, r.rk4_ok, r.rk4_avg_delta
        );
    }
    println!("  [参照: RTX 4070 SUPER 1.02亿真实BERT同起点12k句15轮(270s)] RK-1B=53.1% | RK-2=49.3% | RK-3=24.3% | RK-4=3/8(坍缩)");
    println!("  [总耗时: {:.2}s 纯CPU | 0-bit冻结全程校验=PASS]", t_all.elapsed().as_secs_f64());

    assert!(rows.last().unwrap().rk3_slot_pct > rows[0].rk3_slot_pct, "RK-3 zero-shot Shiji inference must scale up from 12k -> 60k!");
    assert!(rows.last().unwrap().rk2_pct >= 88.0, "RK-2 unmasked Shiji bridging must remain strong at 60k!");
}
