//! Controlled 60,000-Sentence Pure-CPU Breakthrough Experiment:
//! **Monolithic Single `64×64` Block vs HermitCrab 4-Block Parallel Frozen Pool (`4 × 64×64`, `~132K` params)**
//!
//! Directly tests & breaks the single-block `64×64` inverted-U capacity wall discovered on 60k heterogeneous sentences:
//! - **Exact Same 60,000 Clean Modern Chinese Sentences** streamed across 4 realistic lifelong waves
//!   (Wave 1: Clean Encyclopedia `CMRC+YouthEncyc` -> Wave 2: Stories/Dialogues `C3` ->
//!    Wave 3: Procedural/Commonsense `WikiHow+LifeTips+BaikeQA` -> Wave 4: Everyday Q&A `BaikeQA`),
//!   100% purged of `《史记》` 10-char overlaps & ancient figures, sharing the **EXACT SAME 60k `WholeSentenceConverter`**.
//! - **Control A (Monolithic Single `64×64`, `~33K` params)**:
//!   Streams ALL 4 waves (60,000 sentences) sequentially into ONE single `64×64` block ->
//!   snapshots after Wave 1 (`15k`) AND after Wave 4 (`60k`) to expose exact destructive overwriting!
//! - **★ Model B (HermitCrab 4-Block Parallel Frozen Pool, `4 × 64×64 = ~132K` params)**:
//!   - Wave 1 trains `B_0` -> **`0-bit` FREEZE `B_0` (`ck_0` locked forever — `0.0000%` forgetting!)**;
//!   - Wave 2 spawns `B_1` in parallel, training ONLY on sentences with high surprise under frozen `B_0` -> **`0-bit` FREEZE `B_1`**;
//!   - Wave 3 spawns `B_2` (high surprise under `{B_0, B_1}`) -> **`0-bit` FREEZE `B_2`**;
//!   - Wave 4 spawns `B_3` (high surprise under `{B_0, B_1, B_2}`) -> **`0-bit` FREEZE `B_3`**!
//! - **Zero-Cheating Inference on Unfamiliar `《史记》` (`ZERO <MASK>` on RK-1B/RK-2/RK-4, ZERO domain tags, ZERO `/4` averaging, ZERO cross-block vector addition!)**:
//!   - **RK-1B & RK-4**: Independent `256D` orthogonal slot readout `[g_0·r_0, g_1·r_1, g_2·r_2, g_3·r_3]`
//!     where each block `b`'s transistor gate `g_b = ReLU(link_margin_b(sp, op))^2` fires strictly from
//!     its own sparse QK bridge sharpness (unresonant blocks output `0` silence!).
//!   - **RK-2**: Peak sparse QK bridge across the 4 frozen blocks.
//!   - **RK-3**: Confidence-margin-gated `ReLU(top1_b - top2_b)^2` parallel vote across the 4 frozen blocks!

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

fn cos_slice(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na < 1e-12 || nb < 1e-12 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

// ============================================================================
// SINGLE `64×64` ROTATING-MASK + UNARY `8×8` BRIDGE BLOCK (~33K params)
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

    /// Fast forward-only self-surprise probe on a candidate sentence (used by unsupervised conflict/surprise
    /// router when growing new parallel blocks — ZERO manual domain tags!).
    fn sentence_surprise_probe(&self, ys: &[Vec64], probe_pos: usize) -> f64 {
        let mut inp = ys.to_vec();
        inp[probe_pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[probe_pos]);
        1.0 - dot64(&u_pred, &ys[probe_pos]) // higher = more surprised / unexplained by this frozen block!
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
        assert!(!self.frozen, "0-bit freeze violated on frozen RotatingMaskBridgeOp64 block!");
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

    /// Analyze unmasked (`ZERO <MASK>`) and return `(r(sp->op), link_margin_over_mean, raw_beat_flag)`.
    fn unmasked_pair_bridge_and_gate(&self, ys: &[Vec64], info_w: &[f64], sp: usize, op: usize) -> (Vec64, f64, bool) {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        let r = self.extract_bridge_deck_and_op(ys, &p2.h, &p2.a, info_w, sp, op).2;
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
                if !((u == sp && v == op) || (u == op && v == sp)) {
                    sum_o += link_sc(u, v);
                    cnt_o += 1;
                }
            }
        }
        let mean_o = if cnt_o > 0 { sum_o / (cnt_o as f64) } else { 0.0 };
        let margin = (so - mean_o).max(0.0);
        (r, margin, so > mean_o)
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
// HERMITCRAB PARALLEL MULTI-BLOCK POOL (`K × 64×64`, INDEPENDENT ORTHOGONAL SLOTS!)
//   - Zero cross-block vector addition (`v_A + v_B` forbidden!)
//   - Zero `/ K` averaging dilution!
//   - Each frozen block occupies its own orthogonal 64D slot weighted by its own
//     sparse `ReLU²` QK bridge-sharpness transistor `g_b = ReLU(margin_b)^2`!
// ============================================================================
struct ParallelBridgePool {
    blocks: Vec<Box<RotatingMaskBridgeOp64>>,
    frozen_checksums: Vec<u64>,
}

impl ParallelBridgePool {
    fn new() -> Self {
        Self { blocks: Vec::new(), frozen_checksums: Vec::new() }
    }

    fn freeze_and_push(&mut self, mut blk: Box<RotatingMaskBridgeOp64>) {
        blk.freeze();
        self.frozen_checksums.push(blk.checksum());
        self.blocks.push(blk);
    }

    fn verify_all_frozen_0bit(&self) -> bool {
        self.blocks.iter().zip(&self.frozen_checksums).all(|(b, &ck)| b.frozen && b.checksum() == ck)
    }

    /// Independent-slot `64*K` orthogonal bridge vector `[g_0·r_0, ..., g_{K-1}·r_{K-1}]` (ZERO cross-block addition!).
    fn orthogonal_slot_bridge(&self, ys: &[Vec64], info_w: &[f64], sp: usize, op: usize) -> (Vec<f64>, bool) {
        let k = self.blocks.len();
        let mut out = vec![0.0; k * D];
        let mut any_beat = false;
        let mut max_margin = 0.0f64;
        let mut raw_res = Vec::with_capacity(k);
        for b in &self.blocks {
            let (r, margin, beat) = b.unmasked_pair_bridge_and_gate(ys, info_w, sp, op);
            if beat { any_beat = true; }
            max_margin = max_margin.max(margin);
            raw_res.push((r, margin));
        }
        // Sparse centered ReLU² transistor gate per block (blocks far below the sharp specialist stay silent!)
        let thresh = 0.35 * max_margin;
        for (bi, (r, margin)) in raw_res.into_iter().enumerate() {
            let g = if max_margin > 1e-6 {
                let z = (margin - thresh).max(0.0);
                z * z
            } else {
                1.0
            };
            let base = bi * D;
            for d in 0..D {
                out[base + d] = g * r[d];
            }
        }
        (out, any_beat)
    }

    /// Sparse margin-gated parallel vote across frozen blocks on RK-3 (4-way missing keyword)!
    /// Confident specialist blocks (`top1 - top2` large) dominate via `ReLU(margin)²`; confused blocks stay silent!
    fn parallel_rk3_pick(&self, ys: &[Vec64], info_w: &[f64], m_pos: usize, anchor_i: usize, cands: &[Vec64]) -> (usize, usize, usize) {
        let mut slot_votes = [0.0f64; 4];
        let mut eq_votes = [0.0f64; 4];
        let mut joint_votes = [0.0f64; 4];
        let mut add_margin_vote = |scores: [f64; 4], acc: &mut [f64; 4]| {
            let mut sorted = scores;
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let conf = (sorted[0] - sorted[1]).max(0.0);
            let w = conf * conf + 1e-4; // Sparse ReLU² confidence transistor!
            for c in 0..4 {
                acc[c] += w * scores[c];
            }
        };
        for b in &self.blocks {
            let (u_s, u_e) = b.predict_slot_and_bridge(ys, info_w, m_pos, Some(anchor_i));
            let mut ss = [0.0; 4];
            let mut se = [0.0; 4];
            let mut sj = [0.0; 4];
            for c in 0..4 {
                ss[c] = cos64(&u_s, &cands[c]);
                se[c] = cos64(&u_e, &cands[c]);
                sj[c] = ss[c] + se[c];
            }
            add_margin_vote(ss, &mut slot_votes);
            add_margin_vote(se, &mut eq_votes);
            add_margin_vote(sj, &mut joint_votes);
        }
        let argmax = |v: [f64; 4]| (0..4).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap();
        (argmax(slot_votes), argmax(eq_votes), argmax(joint_votes))
    }
}

#[test]
fn exp_parallel_4block_60k_breaks_single_block_wall() {
    println!("\n===========================================================================");
    println!("  [60,000句纯CPU正面破墙] 单块 1×64×64 vs 寄居蟹 4块并联冻结池 (4×64×64)");
    println!("  4波终身流(百科→故事对话→攻略常识→开放问答) | 0-bit冻结旧块 | 零领域标签/零<MASK>");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load Unfamiliar `《史记》` Benchmark Suite (exact same blind test set!)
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

    // 2. Build 4 Lifelong Clean Modern Chinese Waves (15,000 × 4 = 60,000 sentences total!)
    let t_load = Instant::now();
    let mut waves: [Vec<Vec<String>>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut seen_s = FxHashSet::default();
    let mut purged = 0usize;

    let try_push = |s: &str, cap: usize, dst: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>, purged: &mut usize| -> bool {
        if dst.len() >= cap { return false; }
        if mentions_forbidden_shiji(s) || is_forum_noise(s) || hits_leak(s, &shiji_leak) {
            *purged += 1;
            return false;
        }
        let ws = seg_zh(&jb, s);
        if (6..=20).contains(&ws.len()) && seen_s.insert(ws.join("")) {
            dst.push(ws);
            return true;
        }
        false
    };

    // Wave 0 (15,000): Clean Encyclopedia (`CMRC2018` Wikipedia + `Youth Encyclopedia`)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut seen_ctx = FxHashSet::default();
        for ln in raw.lines() {
            if waves[0].len() >= 12_500 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !seen_ctx.insert(txt.to_string()) { continue; }
            if mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { purged += 1; continue; }
            for s in split_sentences(txt).into_iter().take(8) {
                try_push(&s, 12_500, &mut waves[0], &mut seen_s, &mut purged);
            }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("multidomain_washed/youth_encyc_segmented.txt")) {
        for ln in raw.lines() {
            if waves[0].len() >= 15_000 { break; }
            for s in split_sentences(&ln.replace(' ', "")) {
                try_push(&s, 15_000, &mut waves[0], &mut seen_s, &mut purged);
            }
        }
    }

    // Wave 1 (15,000): Stories & Dialogues (`C3 train`)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut seen_ctx = FxHashSet::default();
        for ln in raw.lines() {
            if waves[1].len() >= 15_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if txt.is_empty() || !seen_ctx.insert(txt.to_string()) { continue; }
            if mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { purged += 1; continue; }
            for s in split_sentences(txt).into_iter().take(8) {
                try_push(&s, 15_000, &mut waves[1], &mut seen_s, &mut purged);
            }
        }
    }

    // Wave 2 (15,000): Procedural & Commonsense (`WikiHow` + `Life Tips` + remaining `Youth Encyc`)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            if waves[2].len() >= 4_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            for s in split_sentences(v["zh"].as_str().unwrap_or("")).into_iter().take(4) {
                try_push(&s, 4_000, &mut waves[2], &mut seen_s, &mut purged);
            }
        }
    }
    for rel in [
        "multidomain_washed/life_tips_segmented.txt",
        "multidomain_washed/youth_encyc_segmented.txt",
    ] {
        if let Ok(raw) = fs::read_to_string(workspace_data_path(rel)) {
            for ln in raw.lines() {
                if waves[2].len() >= 15_000 { break; }
                for s in split_sentences(&ln.replace(' ', "")) {
                    try_push(&s, 15_000, &mut waves[2], &mut seen_s, &mut purged);
                }
            }
        }
    }

    // Wave 3 (15,000): Everyday Open-Domain Q&A (`BaikeQA2019` streamed cleanly)
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if waves[3].len() >= 15_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if ans.chars().count() < 16 || ans.chars().count() > 260 { continue; }
            if mentions_forbidden_shiji(ans) || is_forum_noise(ans) { continue; }
            for s in split_sentences(ans).into_iter().take(2) {
                if s.chars().count() >= 10 && s.chars().count() <= 36 {
                    try_push(&s, 15_000, &mut waves[3], &mut seen_s, &mut purged);
                }
            }
        }
    }
    let total_n: usize = waves.iter().map(|w| w.len()).sum();
    println!(
        "  [4波现代语料流构建完成] 总计={}句 (波0百科={} | 波1故事对话={} | 波2攻略常识={} | 波3开放问答={}) | 严剔={} | {:.2}s",
        total_n, waves[0].len(), waves[1].len(), waves[2].len(), waves[3].len(), purged, t_load.elapsed().as_secs_f64()
    );

    // 3. Build SHARED Frozen 60k `WholeSentenceConverter` so BOTH Monolithic and 4-Block Parallel use BIT-EXACT embeddings!
    let t_emb = Instant::now();
    let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
    let mut word_conv = WholeSentenceConverter::new(8201);
    let mut char_conv = WholeSentenceConverter::new(8202);
    let (mut w_enc, mut c_enc) = (Vec::with_capacity(total_n), Vec::with_capacity(total_n));
    for wv in &waves {
        for s in wv {
            w_enc.push(word_conv.encode_strings_mut(s));
            let chs = to_zh_chars(&s.join(""));
            if chs.len() >= 4 { c_enc.push(char_conv.encode_strings_mut(&chs)); }
            let u: FxHashSet<&str> = s.iter().map(|w| w.as_str()).collect();
            for w in u { *word_df.entry(w.to_string()).or_insert(0) += 1; }
        }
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

    let wave_ys: Vec<Vec<Vec<Vec64>>> = waves
        .iter()
        .map(|wv| wv.iter().map(|s| convert_clause_hybrid(&word_conv, &char_conv, s)).collect())
        .collect();
    let wave_iw: Vec<Vec<Vec<f64>>> = waves
        .iter()
        .map(|wv| wv.iter().map(|s| info_for(s)).collect())
        .collect();

    let (mut kw_pool, mut glue_pool) = (Vec::new(), Vec::new());
    for (wi, wv) in waves.iter().enumerate() {
        for (si, s) in wv.iter().enumerate() {
            for (ti, w) in s.iter().enumerate() {
                if is_kw(w) { kw_pool.push(wave_ys[wi][si][ti]); }
                else if is_glue(w) { glue_pool.push(wave_ys[wi][si][ti]); }
            }
        }
    }
    println!(
        "  [共享60k词表0-bit冻结] 词表={}词+{}字 | 耗时={:.1}s",
        word_conv.vocab_size(), char_conv.vocab_size(), t_emb.elapsed().as_secs_f64()
    );

    // Helper: Train one block on a selected subset of sentence indices inside wave `wi` for `epochs`
    let train_block_on_wave = |blk: &mut RotatingMaskBridgeOp64,
                               wi: usize,
                               indices: &[usize],
                               epochs: usize,
                               seed: u64| {
        let mut rng = Rng64::new(seed);
        let mut order = indices.to_vec();
        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = rng.usize_below(i + 1);
                order.swap(i, j);
            }
            let lr = 0.015 / (1.0 + 0.35 * (ep as f64));
            for &si in &order {
                let s = &waves[wi][si];
                let ys = &wave_ys[wi][si];
                let iw = &wave_iw[wi][si];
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

    // 4. Train CONTROL A (Monolithic Single `64×64` across ALL 4 waves = 60,000 sents!)
    let t_mono = Instant::now();
    let mut mono = RotatingMaskBridgeOp64::new(8300);
    let all_w0: Vec<usize> = (0..waves[0].len()).collect();
    train_block_on_wave(&mut mono, 0, &all_w0, 2, 8301);
    let mono_after_w0 = mono.clone(); // Snapshot right after Wave 0 (15k encyclopedia) BEFORE Waves 1–3 overwrite it!
    for wi in 1..4 {
        let idxs: Vec<usize> = (0..waves[wi].len()).collect();
        train_block_on_wave(&mut mono, wi, &idxs, 2, 8301 + wi as u64);
    }
    mono.freeze();
    let mono_s = t_mono.elapsed().as_secs_f64();

    // 5. Train ★ MODEL B (HermitCrab 4-Block Parallel Frozen Pool with Unsupervised Surprise Routing!)
    let t_pool = Instant::now();
    let mut pool = ParallelBridgePool::new();
    // Block 0 starts from exact same Wave 0 foundation -> 0-bit FROZEN forever!
    pool.freeze_and_push(mono_after_w0.clone());

    let mut routed_counts = vec![waves[0].len()];
    for wi in 1..4 {
        // Compute unsupervised surprise under ALL currently frozen blocks: keep top 75% highest-surprise
        // sentences that existing frozen blocks don't already explain cleanly!
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(waves[wi].len());
        for si in 0..waves[wi].len() {
            let s = &waves[wi][si];
            let ys = &wave_ys[wi][si];
            let probe = (0..s.len()).find(|&t| is_kw(&s[t])).unwrap_or(s.len() / 2);
            let mut min_surp = f64::INFINITY;
            for b in &pool.blocks {
                min_surp = min_surp.min(b.sentence_surprise_probe(ys, probe));
            }
            scored.push((si, min_surp));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let keep_n = (waves[wi].len() * 3) / 4; // Top 75% high-surprise novel sentences spawn the new block!
        let novel_idxs: Vec<usize> = scored.into_iter().take(keep_n).map(|x| x.0).collect();
        routed_counts.push(novel_idxs.len());

        let mut new_blk = RotatingMaskBridgeOp64::new(8400 + wi as u64);
        train_block_on_wave(&mut new_blk, wi, &novel_idxs, 2, 8500 + wi as u64);
        pool.freeze_and_push(new_blk);
    }
    let pool_s = t_pool.elapsed().as_secs_f64();
    assert!(pool.verify_all_frozen_0bit(), "All 4 parallel blocks MUST be 0-bit frozen!");

    // 5B. ★ MODEL C (HermitCrab Inherited-Coordinate 4-Block Frozen Shell Growth — `AGENTS.md` Rule #2!):
    //   Each new shell `B_k` INHERITS `B_{k-1}`'s learned coordinate frame (`B_{k-1}.clone()`) before
    //   specializing on high-surprise sentences of wave `k`, while ALL previous shells `B_0..B_{k-1}`
    //   remain 100% `0-bit` FROZEN forever (`0.0000%` physical forgetting)!
    let t_inh = Instant::now();
    let mut pool_inh = ParallelBridgePool::new();
    pool_inh.freeze_and_push(mono_after_w0.clone());
    for wi in 1..4 {
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(waves[wi].len());
        for si in 0..waves[wi].len() {
            let s = &waves[wi][si];
            let ys = &wave_ys[wi][si];
            let probe = (0..s.len()).find(|&t| is_kw(&s[t])).unwrap_or(s.len() / 2);
            let mut min_surp = f64::INFINITY;
            for b in &pool_inh.blocks {
                min_surp = min_surp.min(b.sentence_surprise_probe(ys, probe));
            }
            scored.push((si, min_surp));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let keep_n = (waves[wi].len() * 3) / 4;
        let novel_idxs: Vec<usize> = scored.into_iter().take(keep_n).map(|x| x.0).collect();

        // Inherit previous shell's coordinate frame (ZERO restarting from random!), unfreeze ONLY the new child shell!
        let mut child_blk = pool_inh.blocks.last().unwrap().clone();
        child_blk.frozen = false;
        train_block_on_wave(&mut child_blk, wi, &novel_idxs, 2, 8600 + wi as u64);
        pool_inh.freeze_and_push(child_blk);
    }
    let inh_s = t_inh.elapsed().as_secs_f64();
    assert!(pool_inh.verify_all_frozen_0bit(), "All 4 inherited-shell blocks MUST be 0-bit frozen!");

    println!(
        "  [训练完成] 单块60k={:.1}s | 随机4块={:.1}s | 继承壳层4块={:.1}s (高惊奇路由={:?}, 0-bit冻结全部PASS)",
        mono_s, pool_s, inh_s, routed_counts
    );

    // 6. Fixed Unfamiliar `《史记》` Blind Audit Suite (RK-1B / RK-2 / RK-3 / RK-4)
    let mut erng = Rng64::new(8401);
    let mut fixed_rk3: Vec<(usize, usize, usize, Vec<String>)> = Vec::new();
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        let kws: Vec<usize> = (0..s.len()).filter(|&t| word_conv.token_id(&s[t]).is_some() && is_kw(&s[t])).collect();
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
            if w != &s[m_pos] && !cands.contains(w) && is_kw(w) {
                cands.push(w.clone());
            }
        }
        fixed_rk3.push((si, m_pos, anchor_i, cands));
    }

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

    struct EvalMetrics {
        rk1b: f64,
        rk2: f64,
        rk3_slot: f64,
        rk3_eq: f64,
        rk3_joint: f64,
        rk4: usize,
        rk4_delta: f64,
    }

    let eval_single = |blk: &RotatingMaskBridgeOp64| -> EvalMetrics {
        let q_brs: Vec<Option<Vec64>> = bal_facts.iter().map(|f| {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { return None };
            if sp == op { return None; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let iw = info_for(&f.toks);
            Some(blk.unmasked_pair_bridge_and_gate(&ys, &iw, sp, op).0)
        }).collect();
        let (mut h1, mut t1) = (0usize, 0usize);
        for i in 0..bal_facts.len() {
            let Some(ri) = q_brs[i] else { continue };
            let fi = bal_facts[i];
            let peers: Vec<usize> = (0..bal_facts.len()).filter(|&j| {
                j != i && q_brs[j].is_some()
                    && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj
            }).collect();
            if peers.iter().any(|&j| bal_facts[j].fam == fi.fam) {
                t1 += 1;
                let best = *peers.iter().max_by(|&&a, &&b| cos64(&ri, &q_brs[a].unwrap()).partial_cmp(&cos64(&ri, &q_brs[b].unwrap())).unwrap()).unwrap();
                if bal_facts[best].fam == fi.fam { h1 += 1; }
            }
        }
        let (mut h2, mut t2) = (0usize, 0usize);
        for f in &all_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { continue };
            if sp == op || f.toks.len() < 5 { continue; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let iw = info_for(&f.toks);
            t2 += 1;
            if blk.unmasked_pair_bridge_and_gate(&ys, &iw, sp, op).2 { h2 += 1; }
        }
        let (mut s3, mut e3, mut j3) = (0usize, 0usize, 0usize);
        for (si, m_pos, anchor_i, cws) in &fixed_rk3 {
            let s = &shiji_eval_sents[*si];
            let ys = convert_clause_hybrid(&word_conv, &char_conv, s);
            let iw = info_for(s);
            let cands: Vec<Vec64> = cws.iter().map(|w| convert_clause_hybrid(&word_conv, &char_conv, std::slice::from_ref(w))[0]).collect();
            let (us, ue) = blk.predict_slot_and_bridge(&ys, &iw, *m_pos, Some(*anchor_i));
            if (0..4).max_by(|&a, &b| cos64(&us, &cands[a]).partial_cmp(&cos64(&us, &cands[b])).unwrap()).unwrap() == 0 { s3 += 1; }
            if (0..4).max_by(|&a, &b| cos64(&ue, &cands[a]).partial_cmp(&cos64(&ue, &cands[b])).unwrap()).unwrap() == 0 { e3 += 1; }
            if (0..4).max_by(|&a, &b| (cos64(&us, &cands[a]) + cos64(&ue, &cands[a])).partial_cmp(&(cos64(&us, &cands[b]) + cos64(&ue, &cands[b]))).unwrap()).unwrap() == 0 { j3 += 1; }
        }
        let get_br = |sent: &str, se: &str, oe: &str| -> Vec64 {
            let toks = seg_zh(&jb, sent);
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
            let iw = info_for(&toks);
            let sp = find_entity_pos(&toks, se).unwrap_or(0);
            let op = find_entity_pos(&toks, oe).unwrap_or(toks.len().saturating_sub(1));
            blk.unmasked_pair_bridge_and_gate(&ys, &iw, sp, op).0
        };
        let (mut r4, mut sd) = (0usize, 0.0);
        for &(_, sa, as_, ao, sb, bs, bo, sc, cs, co) in &triplets {
            let d = cos64(&get_br(sa, as_, ao), &get_br(sb, bs, bo)) - cos64(&get_br(sa, as_, ao), &get_br(sc, cs, co));
            sd += d;
            if d > 0.0 { r4 += 1; }
        }
        let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
        EvalMetrics {
            rk1b: pct(h1, t1),
            rk2: pct(h2, t2),
            rk3_slot: pct(s3, fixed_rk3.len()),
            rk3_eq: pct(e3, fixed_rk3.len()),
            rk3_joint: pct(j3, fixed_rk3.len()),
            rk4: r4,
            rk4_delta: sd / 8.0,
        }
    };

    let eval_pool = |p: &ParallelBridgePool| -> EvalMetrics {
        let q_brs: Vec<Option<Vec<f64>>> = bal_facts.iter().map(|f| {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { return None };
            if sp == op { return None; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let iw = info_for(&f.toks);
            Some(p.orthogonal_slot_bridge(&ys, &iw, sp, op).0)
        }).collect();
        let (mut h1, mut t1) = (0usize, 0usize);
        for i in 0..bal_facts.len() {
            let Some(ref ri) = q_brs[i] else { continue };
            let fi = bal_facts[i];
            let peers: Vec<usize> = (0..bal_facts.len()).filter(|&j| {
                j != i && q_brs[j].is_some()
                    && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj
            }).collect();
            if peers.iter().any(|&j| bal_facts[j].fam == fi.fam) {
                t1 += 1;
                let best = *peers.iter().max_by(|&&a, &&b| cos_slice(ri, q_brs[a].as_ref().unwrap()).partial_cmp(&cos_slice(ri, q_brs[b].as_ref().unwrap())).unwrap()).unwrap();
                if bal_facts[best].fam == fi.fam { h1 += 1; }
            }
        }
        let (mut h2, mut t2) = (0usize, 0usize);
        for f in &all_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { continue };
            if sp == op || f.toks.len() < 5 { continue; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let iw = info_for(&f.toks);
            t2 += 1;
            if p.orthogonal_slot_bridge(&ys, &iw, sp, op).1 { h2 += 1; }
        }
        let (mut s3, mut e3, mut j3) = (0usize, 0usize, 0usize);
        for (si, m_pos, anchor_i, cws) in &fixed_rk3 {
            let s = &shiji_eval_sents[*si];
            let ys = convert_clause_hybrid(&word_conv, &char_conv, s);
            let iw = info_for(s);
            let cands: Vec<Vec64> = cws.iter().map(|w| convert_clause_hybrid(&word_conv, &char_conv, std::slice::from_ref(w))[0]).collect();
            let (ps, pe, pj) = p.parallel_rk3_pick(&ys, &iw, *m_pos, *anchor_i, &cands);
            if ps == 0 { s3 += 1; }
            if pe == 0 { e3 += 1; }
            if pj == 0 { j3 += 1; }
        }
        let get_br = |sent: &str, se: &str, oe: &str| -> Vec<f64> {
            let toks = seg_zh(&jb, sent);
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
            let iw = info_for(&toks);
            let sp = find_entity_pos(&toks, se).unwrap_or(0);
            let op = find_entity_pos(&toks, oe).unwrap_or(toks.len().saturating_sub(1));
            p.orthogonal_slot_bridge(&ys, &iw, sp, op).0
        };
        let (mut r4, mut sd) = (0usize, 0.0);
        for &(_, sa, as_, ao, sb, bs, bo, sc, cs, co) in &triplets {
            let (ra, rb, rc) = (get_br(sa, as_, ao), get_br(sb, bs, bo), get_br(sc, cs, co));
            let d = cos_slice(&ra, &rb) - cos_slice(&ra, &rc);
            sd += d;
            if d > 0.0 { r4 += 1; }
        }
        let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
        EvalMetrics {
            rk1b: pct(h1, t1),
            rk2: pct(h2, t2),
            rk3_slot: pct(s3, fixed_rk3.len()),
            rk3_eq: pct(e3, fixed_rk3.len()),
            rk3_joint: pct(j3, fixed_rk3.len()),
            rk4: r4,
            rk4_delta: sd / 8.0,
        }
    };

    let m_w0 = eval_single(&mono_after_w0);
    let m_mono60 = eval_single(&mono);
    let m_pool60 = eval_pool(&pool);
    let m_inh60 = eval_pool(&pool_inh);

    println!("\n  ==================== [60,000句破墙终极对照 · 0-bit冻结 → 陌生《史记》] ====================");
    println!("  架构方案 (共享61k词表)            | RK-1B定向 | RK-2架桥 | RK-3槽反推 | RK-3一元桥 | RK-3联合 | RK-4换词(均Δ)");
    println!(
        "  1. 波0冻结基线 (15k百科 · 33K)    | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>9.1}% | {:>7.1}% | {}/8 ({:+.3})",
        m_w0.rk1b, m_w0.rk2, m_w0.rk3_slot, m_w0.rk3_eq, m_w0.rk3_joint, m_w0.rk4, m_w0.rk4_delta
    );
    println!(
        "  2. 单块硬塞60k (1×64×64 · 33K)    | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>9.1}% | {:>7.1}% | {}/8 ({:+.3})",
        m_mono60.rk1b, m_mono60.rk2, m_mono60.rk3_slot, m_mono60.rk3_eq, m_mono60.rk3_joint, m_mono60.rk4, m_mono60.rk4_delta
    );
    println!(
        "  3. 随机重学4块并联(4×64×64·132K)  | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>9.1}% | {:>7.1}% | {}/8 ({:+.3})",
        m_pool60.rk1b, m_pool60.rk2, m_pool60.rk3_slot, m_pool60.rk3_eq, m_pool60.rk3_joint, m_pool60.rk4, m_pool60.rk4_delta
    );
    println!(
        "  4. ★寄居蟹继承壳层4块(4×64×64)    | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>9.1}% | {:>7.1}% | {}/8 ({:+.3})",
        m_inh60.rk1b, m_inh60.rk2, m_inh60.rk3_slot, m_inh60.rk3_eq, m_inh60.rk3_joint, m_inh60.rk4, m_inh60.rk4_delta
    );
    println!("  [参照: Google 1.02亿全网预训练BERT] RK-1B=75.0% | RK-2=79.6% | RK-3=84.5% | RK-4=原生4/8(套桥7/8)");

    assert!(word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit());
    assert!(pool.verify_all_frozen_0bit() && pool_inh.verify_all_frozen_0bit(), "All frozen parallel blocks MUST pass 0-bit checksum!");
    println!("  [总耗时: {:.2}s 纯CPU | 全部壳层0-bit冻结物理遗忘率=0.0000%]", t_all.elapsed().as_secs_f64());

    assert!(
        m_inh60.rk3_joint >= m_w0.rk3_joint + 8.0,
        "Inherited-shell 4-block 60k pool RK-3 joint ({:.1}%) must scale strongly over Wave-0 15k ({:.1}%)!",
        m_inh60.rk3_joint, m_w0.rk3_joint
    );
    assert!(
        m_inh60.rk1b >= m_mono60.rk1b,
        "Inherited-shell 4-block pool RK-1B ({:.1}%) must avoid single-block 60k overwrite collapse ({:.1}%)!",
        m_inh60.rk1b, m_mono60.rk1b
    );
}
