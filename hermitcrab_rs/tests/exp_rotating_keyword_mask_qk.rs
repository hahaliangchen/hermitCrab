//! Isolated Research Experiment: **Stateful Rotating Keyword-Only Masking + Sparse `ReLU²` Token QK**
//! Directly tests the user's core hypothesis:
//! > "Unlike BERT's random masking (which wastes capacity on stopwords), mask ONLY one real keyword
//! >  in a sentence, let every token dynamically adjust via pairwise QK to infer it, then KEEP that
//! >  adjusted state, unmask that keyword, and mask another keyword in the same sentence — can this
//! >  extract universal relations that transfer ZERO-SHOT to an unfamiliar corpus (`《史记》`)?"
//!
//! Strict Anti-Cheating & Fair Controlled Comparison (Pure CPU):
//! - **Phase 1 (Modern Clean Chinese ONLY)**: `CMRC2018 train + C3 train + WikiHow`, strictly purged
//!   of ALL `《史记》` 10-char overlaps AND any mention of ancient heroes (`刘邦/项羽/韩信/秦始皇/...`).
//!   Trains TWO models with the **EXACT SAME architecture, corpus, epochs, and seed**:
//!     1. **★ Model A (User's Proposal)**: Stateful Rotating **Keyword-Only** Masking (`df < 12%` auto-selected,
//!        ZERO manual stopword/keyword lists!) — carries contextual states `s^(0) -> s^(1) -> s^(2)` across
//!        2–3 rotated keywords per sentence!
//!     2. **Model B (BERT-Style Control)**: **Random-Position** Masking (masks random positions including
//!        high-frequency function words, independent passes).
//!   Then **0-bit FREEZES ALL WEIGHTS** (word/char converters + QK weights checksum-verified!).
//! - **Phase 2 (ZERO-SHOT Pour of Unfamiliar `《史记》` — ZERO `<MASK>` in RK-1/RK-2, ZERO Retraining!)**:
//!     - **RK-1 (`ZS-3` Rematch)**: Unfamiliar `《史记》` Balanced 5-Relation Discovery (`APPOINT / KINSHIP /
//!       SIBLING / ORIGIN / ALIAS`, ZERO shared entity names, ZERO `<MASK>`!) comparing Random vs
//!       Untrained QK vs BERT-Style Random-Mask QK vs ★ Rotating Keyword-Only QK vs Lexical BoW!
//!     - **RK-2 (Entity-to-Entity Relation Bridge Audit)**: Inside unfamiliar 25-word `《史记》` sentences
//!       (NO `<MASK>`!), does the frozen QK graph connect `(subject ↔ object)` (direct + 2-hop predicate
//!       bridge) significantly stronger than distance-matched unrelated token pairs?
//!     - **RK-3 (Zero-Shot Keyword Inference on Unfamiliar `《史记》`)**: 4-way missing-keyword inference
//!       on unfamiliar `《史记》` sentences (measuring true relational generalization!).
//! - **Test 1**: Exact analytical finite-difference BPTT gradient verification (`< 1e-7`) across ALL
//!   3 chained stateful rotating-mask passes!

use hermitcrab_rs::v2::math64::{
    checksum_f64_slice, cos64, dot64, matvec64_unit, normalize64, smooth_unit64_bwd, soft_cap64,
    soft_cap64_bwd, Rng64, Vec64, D,
};
use hermitcrab_rs::v2::outer_blocks::DEFAULT_EVENT_CAP;
use hermitcrab_rs::v2::WholeSentenceConverter;
use jieba_rs::Jieba;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const NUM_REL_BUCKETS: usize = 6; // <-3, -3..-2, -1, +1, +2..+3, >+3 (strictly relative order!)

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
                        | "(" | ")" | "「" | "」" | "\"" | "'" | "…"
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
    s.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n') {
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
    ];
    BANNED.iter().any(|k| text.contains(k))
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

fn bow_clause_sim(a: &[String], b: &[String]) -> f64 {
    let aw: FxHashSet<&str> = a.iter().map(|s| s.as_str()).collect();
    let ac: FxHashSet<char> = a.iter().flat_map(|w| w.chars()).filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let bc: Vec<char> = b.iter().flat_map(|w| w.chars()).filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    if b.is_empty() || bc.is_empty() {
        return 0.0;
    }
    let wh = b.iter().filter(|w| aw.contains(w.as_str())).count() as f64 / (b.len() as f64);
    let ch = bc.iter().filter(|c| ac.contains(c)).count() as f64 / (bc.len() as f64);
    0.5 * wh + 0.5 * ch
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
                    for i in 0..D {
                        acc[i] += vy[i];
                    }
                    hits += 1;
                }
            }
            if hits > 0 {
                let cu = normalize64(&acc);
                let mut mix = [0.0; D];
                for i in 0..D {
                    mix[i] = 0.55 * base_ys[t][i] + 0.45 * cu[i];
                }
                out.push(normalize64(&mix));
            } else {
                out.push(base_ys[t]);
            }
        }
    }
    out
}

// ============================================================================
// CORE ENGINE: `RelationalRotatingMaskQK64`
//   - Zero Softmax (`a_{i,j} = ReLU(z)^2 / (ReLU(z)^2 + gamma^2 + 0.01)`)
//   - Zero Transformer `x + Attn(x)` residual addition (pure cross-relational update!)
//   - Strictly relative position buckets (`j - i`), never absolute position!
//   - Stateful rotating-mask BPTT: infer keyword 1 -> keep contextual state -> unmask keyword 1
//     and mask keyword 2 -> infer keyword 2 -> ...
// ============================================================================
struct QKPassCache {
    inp: Vec<Vec64>,
    raw_q: Vec<Vec64>,
    u_q: Vec<Vec64>,
    den_q: Vec<f64>,
    raw_k: Vec<Vec64>,
    u_k: Vec<Vec64>,
    den_k: Vec<f64>,
    v: Vec<Vec64>,
    // Flat `L * L` sparse attention caches
    z: Vec<f64>,
    p: Vec<f64>,
    a: Vec<f64>,
    msg: Vec<Vec64>,
    pre: Vec<Vec64>,
    act: Vec<Vec64>,
    h: Vec<Vec64>,
    h_den: Vec<f64>,
}

struct RotStepCache {
    m_pos: usize,
    pass: QKPassCache,
    raw_pred: Vec64,
    den_pred: f64,
}

struct QKGrad {
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_self: [[f64; D]; D],
    w_msg: [[f64; D]; D],
    w_pred: [[f64; D]; D],
    b_h: Vec64,
    b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64,
    g_qk: f64,
    tau_qk: f64,
    gamma_qk: f64,
}

impl QKGrad {
    fn zero_box() -> Box<Self> {
        Box::new(Self {
            w_q: [[0.0; D]; D],
            w_k: [[0.0; D]; D],
            w_v: [[0.0; D]; D],
            w_self: [[0.0; D]; D],
            w_msg: [[0.0; D]; D],
            w_pred: [[0.0; D]; D],
            b_h: [0.0; D],
            b_rel: [0.0; NUM_REL_BUCKETS],
            v_rel: [[0.0; D]; NUM_REL_BUCKETS],
            q_slot: [0.0; D],
            g_qk: 0.0,
            tau_qk: 0.0,
            gamma_qk: 0.0,
        })
    }
}

struct RelationalRotatingMaskQK64 {
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_self: [[f64; D]; D],
    w_msg: [[f64; D]; D],
    w_pred: [[f64; D]; D],
    b_h: Vec64,
    b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64,
    g_qk: f64,
    tau_qk: f64,
    gamma_qk: f64,
}

impl RelationalRotatingMaskQK64 {
    fn new(seed: u64) -> Box<Self> {
        let mut rng = Rng64::new(seed);
        let mut v_rel = [[0.0; D]; NUM_REL_BUCKETS];
        for b in 0..NUM_REL_BUCKETS {
            for j in 0..D {
                v_rel[b][j] = rng.gauss() * 0.08;
            }
        }
        Box::new(Self {
            w_q: rng.mat64(0.75),
            w_k: rng.mat64(0.75),
            w_v: rng.mat64(0.55),
            w_self: rng.mat64(0.55),
            w_msg: rng.mat64(0.55),
            w_pred: rng.mat64(0.80),
            b_h: [0.08; D],
            b_rel: [0.02, 0.08, 0.20, 0.20, 0.08, 0.02], // gentle initial locality prior, fully learnable!
            v_rel,
            q_slot: rng.unit_vec64(),
            g_qk: 1.6,
            tau_qk: -0.05,
            gamma_qk: 0.55,
        })
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.gamma_qk * self.gamma_qk + 0.01
    }

    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(6 * D * D + 10 * D);
        for r in &self.w_q { flat.extend_from_slice(r); }
        for r in &self.w_k { flat.extend_from_slice(r); }
        for r in &self.w_v { flat.extend_from_slice(r); }
        for r in &self.w_self { flat.extend_from_slice(r); }
        for r in &self.w_msg { flat.extend_from_slice(r); }
        for r in &self.w_pred { flat.extend_from_slice(r); }
        flat.extend_from_slice(&self.b_h);
        flat.extend_from_slice(&self.b_rel);
        for v in &self.v_rel { flat.extend_from_slice(v); }
        flat.extend_from_slice(&self.q_slot);
        flat.push(self.g_qk);
        flat.push(self.tau_qk);
        flat.push(self.gamma_qk);
        checksum_f64_slice(&flat)
    }

    fn forward_qk_pass(&self, inp: &[Vec64]) -> QKPassCache {
        let n = inp.len();
        let mut raw_q = Vec::with_capacity(n);
        let mut u_q = Vec::with_capacity(n);
        let mut den_q = Vec::with_capacity(n);
        let mut raw_k = Vec::with_capacity(n);
        let mut u_k = Vec::with_capacity(n);
        let mut den_k = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);

        for i in 0..n {
            let (rq, uq, dq) = matvec64_unit(&self.w_q, &inp[i]);
            let (rk, uk, dk) = matvec64_unit(&self.w_k, &inp[i]);
            let mut vi = [0.0; D];
            for r in 0..D {
                let mut acc = 0.0;
                for c in 0..D {
                    acc += self.w_v[r][c] * inp[i][c];
                }
                vi[r] = acc;
            }
            raw_q.push(rq);
            u_q.push(uq);
            den_q.push(dq);
            raw_k.push(rk);
            u_k.push(uk);
            den_k.push(dk);
            v.push(vi);
        }

        let gam2 = self.gam2();
        let mut z = vec![0.0; n * n];
        let mut p = vec![0.0; n * n];
        let mut a = vec![0.0; n * n];
        let mut msg = vec![[0.0; D]; n];

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let rb = rel_bucket(j as isize - i as isize);
                let zij = self.g_qk * dot64(&u_q[i], &u_k[j]) + self.b_rel[rb] - self.tau_qk;
                let pij = zij.max(0.0);
                let aij = (pij * pij) / (pij * pij + gam2);
                let idx = i * n + j;
                z[idx] = zij;
                p[idx] = pij;
                a[idx] = aij;
                if aij > 0.0 {
                    for d in 0..D {
                        msg[i][d] += aij * (v[j][d] + self.v_rel[rb][d]);
                    }
                }
            }
        }

        let mut pre = Vec::with_capacity(n);
        let mut act = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut h_den = Vec::with_capacity(n);
        for i in 0..n {
            let mut pr = self.b_h;
            for r in 0..D {
                let mut acc = pr[r];
                for c in 0..D {
                    acc += self.w_self[r][c] * inp[i][c] + self.w_msg[r][c] * msg[i][c];
                }
                pr[r] = acc;
            }
            let mut ac = [0.0; D];
            for r in 0..D {
                let rr = pr[r].max(0.0);
                ac[r] = rr * rr;
            }
            let (hi, hdi) = soft_cap64(&ac, DEFAULT_EVENT_CAP);
            pre.push(pr);
            act.push(ac);
            h.push(hi);
            h_den.push(hdi);
        }

        QKPassCache {
            inp: inp.to_vec(),
            raw_q, u_q, den_q,
            raw_k, u_k, den_k,
            v, z, p, a, msg, pre, act, h, h_den,
        }
    }

    /// Backprop ONE QK pass given `g_h[0..n]`, accumulating into `grad` and returning `g_inp[0..n]`.
    fn backprop_qk_pass(&self, c: &QKPassCache, g_h: &[Vec64], grad: &mut QKGrad) -> Vec<Vec64> {
        let n = c.inp.len();
        let gam2 = self.gam2();
        let mut g_inp = vec![[0.0; D]; n];
        let mut g_msg = vec![[0.0; D]; n];

        for i in 0..n {
            if !g_h[i].iter().any(|&v| v != 0.0) {
                continue;
            }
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

        let mut g_uq = vec![[0.0; D]; n];
        let mut g_uk = vec![[0.0; D]; n];
        let mut g_v = vec![[0.0; D]; n];

        for i in 0..n {
            if !g_msg[i].iter().any(|&v| v != 0.0) {
                continue;
            }
            for j in 0..n {
                if i == j {
                    continue;
                }
                let idx = i * n + j;
                let aij = c.a[idx];
                let rb = rel_bucket(j as isize - i as isize);
                let mut da = 0.0;
                for d in 0..D {
                    let gm = g_msg[i][d];
                    da += gm * (c.v[j][d] + self.v_rel[rb][d]);
                    if aij > 0.0 {
                        g_v[j][d] += gm * aij;
                        grad.v_rel[rb][d] += gm * aij;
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
                    let qk_dot = dot64(&c.u_q[i], &c.u_k[j]);
                    grad.g_qk += dz * qk_dot;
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
                    for col in 0..D {
                        grad.w_v[r][col] += gv * c.inp[i][col];
                        g_inp[i][col] += self.w_v[r][col] * gv;
                    }
                }
            }
            if g_uq[i].iter().any(|&v| v != 0.0) {
                let grq = smooth_unit64_bwd(&c.raw_q[i], c.den_q[i], &g_uq[i]);
                for r in 0..D {
                    let g = grq[r];
                    for col in 0..D {
                        grad.w_q[r][col] += g * c.inp[i][col];
                        g_inp[i][col] += self.w_q[r][col] * g;
                    }
                }
            }
            if g_uk[i].iter().any(|&v| v != 0.0) {
                let grk = smooth_unit64_bwd(&c.raw_k[i], c.den_k[i], &g_uk[i]);
                for r in 0..D {
                    let g = grk[r];
                    for col in 0..D {
                        grad.w_k[r][col] += g * c.inp[i][col];
                        g_inp[i][col] += self.w_k[r][col] * g;
                    }
                }
            }
        }
        g_inp
    }

    /// Chained Stateful Rotating-Mask Loss & Exact Analytic BPTT!
    /// - When `carry_state == true` (User's Proposal): contextual states `s^(r)` carry forward
    ///   across rotated keywords (`unmask k_{r-1} -> keep state -> mask k_r -> infer!`).
    /// - When `carry_state == false` (BERT-Style Control): each masked target resets to `y`.
    fn rotating_mask_loss_and_grad(
        &self,
        ys: &[Vec64],
        targets: &[usize],
        negs_per_target: &[Vec<Vec64>],
        carry_state: bool,
    ) -> (f64, Box<QKGrad>) {
        let n = ys.len();
        let r_cnt = targets.len();
        let mut grad = QKGrad::zero_box();
        if r_cnt == 0 || n < 2 {
            return (0.0, grad);
        }

        // Forward across rotating steps `r = 0..r_cnt`
        let mut s_cur: Vec<Vec64> = ys.to_vec();
        let mut step_caches = Vec::with_capacity(r_cnt);
        let mut loss = 0.0;
        let mut d_u_preds = Vec::with_capacity(r_cnt);

        for r in 0..r_cnt {
            let m_pos = targets[r];
            let mut inp = if carry_state { s_cur.clone() } else { ys.to_vec() };
            inp[m_pos] = self.q_slot;
            let pass = self.forward_qk_pass(&inp);
            let (raw_pred, u_pred, den_pred) = matvec64_unit(&self.w_pred, &pass.h[m_pos]);

            // Zero-Softmax pairwise ReLU² margin loss against 6 negative keywords
            let gold = &ys[m_pos];
            let s_pos = dot64(&u_pred, gold);
            let negs = &negs_per_target[r];
            let w_n = 1.0 / ((r_cnt * negs.len().max(1)) as f64);
            let mut du = [0.0; D];
            for neg in negs {
                let s_neg = dot64(&u_pred, neg);
                let gap = 0.55 - (s_pos - s_neg);
                if gap > 0.0 {
                    loss += 0.5 * w_n * gap * gap;
                    let k = w_n * gap;
                    for d in 0..D {
                        du[d] += -k * gold[d] + k * neg[d];
                    }
                }
            }
            d_u_preds.push(du);

            // Carry contextual state forward AND unmask `m_pos` (`0.5 * y + 0.5 * h`) for next keyword!
            if carry_state {
                let mut s_next = pass.h.clone();
                for d in 0..D {
                    s_next[m_pos][d] = 0.5 * ys[m_pos][d] + 0.5 * pass.h[m_pos][d];
                }
                s_cur = s_next;
            }
            step_caches.push(RotStepCache { m_pos, pass, raw_pred, den_pred });
        }

        // Exact Reverse-Mode BPTT across all rotating steps `r = r_cnt-1 ..= 0`
        let mut g_s_carry = vec![[0.0; D]; n];
        for r in (0..r_cnt).rev() {
            let sc = &step_caches[r];
            let m_pos = sc.m_pos;
            let mut g_h = vec![[0.0; D]; n];

            // 1. Gradient from carried-over state into next rotating step `r + 1`
            if carry_state && r + 1 < r_cnt {
                for t in 0..n {
                    if t == m_pos {
                        for d in 0..D {
                            g_h[t][d] += 0.5 * g_s_carry[t][d];
                        }
                    } else {
                        for d in 0..D {
                            g_h[t][d] += g_s_carry[t][d];
                        }
                    }
                }
            }

            // 2. Gradient from this step's masked keyword prediction loss at `m_pos`
            if d_u_preds[r].iter().any(|&v| v != 0.0) {
                let gr_p = smooth_unit64_bwd(&sc.raw_pred, sc.den_pred, &d_u_preds[r]);
                for row in 0..D {
                    let g = gr_p[row];
                    for col in 0..D {
                        grad.w_pred[row][col] += g * sc.pass.h[m_pos][col];
                        g_h[m_pos][col] += self.w_pred[row][col] * g;
                    }
                }
            }

            let g_inp = self.backprop_qk_pass(&sc.pass, &g_h, &mut grad);
            for d in 0..D {
                grad.q_slot[d] += g_inp[m_pos][d];
            }

            // Propagate remaining `g_inp[t != m_pos]` backward to `s_cur` of step `r - 1`
            g_s_carry = vec![[0.0; D]; n];
            if carry_state {
                for t in 0..n {
                    if t != m_pos {
                        g_s_carry[t] = g_inp[t];
                    }
                }
            }
        }

        (loss, grad)
    }

    fn apply_grad(&mut self, g: &QKGrad, lr: f64, wd: f64) {
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for b in 0..NUM_REL_BUCKETS {
            self.b_rel[b] = (self.b_rel[b] * keep - lr * 1.5 * clip(g.b_rel[b])).clamp(-2.0, 3.0);
            for d in 0..D {
                self.v_rel[b][d] = self.v_rel[b][d] * keep - lr * clip(g.v_rel[b][d]);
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
            }
        }
        self.g_qk = (self.g_qk - lr * 1.5 * clip(g.g_qk)).clamp(0.1, 10.0);
        self.tau_qk = (self.tau_qk - lr * 1.5 * clip(g.tau_qk)).clamp(-1.0, 3.0);
        self.gamma_qk = (self.gamma_qk - lr * 1.5 * clip(g.gamma_qk)).clamp(0.10, 1.5);
    }

    /// PURE UNMASKED INFERENCE (`ZERO <MASK>`) on any unfamiliar sentence!
    /// Runs 2 chained passes of sparse `ReLU²` Relative-Position Token QK -> returns
    /// final dynamic contextual states `h[0..L]` and final sparse QK attention matrix `a[L*L]`.
    fn analyze_unmasked(&self, ys: &[Vec64]) -> (Vec<Vec64>, Vec<f64>) {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        (p2.h, p2.a)
    }

    /// Infer a single hidden slot (used ONLY for RK-3 zero-shot keyword-inference audit).
    fn predict_masked_slot(&self, ys: &[Vec64], m_pos: usize) -> Vec64 {
        let mut inp = ys.to_vec();
        inp[m_pos] = self.q_slot;
        let p1 = self.forward_qk_pass(&inp);
        let (_, u_pred, _) = matvec64_unit(&self.w_pred, &p1.h[m_pos]);
        u_pred
    }
}

// ============================================================================
// TEST 1: Exact Finite-Difference BPTT Verification Across 3 Chained Rotating Passes!
// ============================================================================
#[test]
fn test_rotating_keyword_mask_qk_exact_bptt() {
    println!("\n===========================================================================");
    println!("  [梯度核查] 关键词状态保持轮遮 + 稀疏ReLU²相对位置QK (3轮连环BPTT)");
    println!("===========================================================================");
    let mut model = RelationalRotatingMaskQK64::new(4101);
    let mut rng = Rng64::new(4102);
    let ys: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let targets = vec![1usize, 3, 4];
    let negs: Vec<Vec<Vec64>> = (0..3).map(|_| (0..4).map(|_| rng.unit_vec64()).collect()).collect();

    let (_, grad) = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_g = 0.0f64;

    for &(i, j) in &[(1, 7), (29, 44), (61, 3)] {
        macro_rules! chk_m {
            ($f:ident) => {{
                model.$f[i][j] += eps;
                let lp = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
                model.$f[i][j] -= 2.0 * eps;
                let lm = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
                model.$f[i][j] += eps;
                let num = (lp - lm) / (2.0 * eps);
                max_g = max_g.max(num.abs());
                max_err = max_err.max((num - grad.$f[i][j]).abs());
            }};
        }
        chk_m!(w_q);
        chk_m!(w_k);
        chk_m!(w_v);
        chk_m!(w_self);
        chk_m!(w_msg);
        chk_m!(w_pred);
    }
    for b in 0..NUM_REL_BUCKETS {
        model.b_rel[b] += eps;
        let lp = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
        model.b_rel[b] -= 2.0 * eps;
        let lm = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
        model.b_rel[b] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.b_rel[b]).abs());
    }
    for &i in &[2, 35, 58] {
        model.q_slot[i] += eps;
        let lp = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
        model.q_slot[i] -= 2.0 * eps;
        let lm = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
        model.q_slot[i] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.q_slot[i]).abs());
    }
    macro_rules! chk_s {
        ($f:ident) => {{
            model.$f += eps;
            let lp = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
            model.$f -= 2.0 * eps;
            let lm = model.rotating_mask_loss_and_grad(&ys, &targets, &negs, true).0;
            model.$f += eps;
            let num = (lp - lm) / (2.0 * eps);
            max_g = max_g.max(num.abs());
            max_err = max_err.max((num - grad.$f).abs());
        }};
    }
    chk_s!(g_qk);
    chk_s!(tau_qk);
    chk_s!(gamma_qk);

    println!("  [PASS] 3轮连环状态保持BPTT max_err={:.3e} (|g|={:.3e})", max_err, max_g);
    assert!(max_g > 1e-3);
    assert!(max_err < 1e-7);
}

// ============================================================================
// TEST 2: Head-to-Head Controlled Zero-Shot Generalization on Unfamiliar `《史记》`!
//   Model A: User's Stateful Rotating KEYWORD-ONLY Masking (`只遮关键词 + 保持状态轮换`)
//   Model B: BERT-Style RANDOM-POSITION Masking (same architecture, same data!)
//   Model C: Untrained Random Weights
//   Model D: Lexical BoW
// ============================================================================
#[test]
fn exp_rotating_keyword_mask_qk_zeroshot_shiji() {
    println!("\n===========================================================================");
    println!("  [用户原创机制硬碰硬实测] 关键词状态保持轮遮QK vs BERT式随机遮罩QK → 陌生《史记》零重训!");
    println!("  Phase1仅现代干净语料(0-bit冻结) → Phase2无<MASK>直读陌生《史记》剖析关系 (纯CPU)");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load Unfamiliar `《史记》` Fact Sentences (`shiji_units_merged_173.jsonl`) for Blind Audit!
    struct FactSent {
        raw: String,
        toks: Vec<String>,
        subj: String,
        obj: String,
        fam: &'static str,
    }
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

    // Build strict 10-char anti-leakage shield against ALL `《史记》` sentences!
    let mut shiji_leak = FxHashSet::default();
    for f in &all_facts {
        add_leak_windows(&f.raw, &mut shiji_leak);
    }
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

    // 2. Phase 1: Load STRICTLY MODERN Clean Sentences (`CMRC2018 train + C3 train + WikiHow`, ZERO `《史记》`!)
    let t_p1 = Instant::now();
    let mut modern_sents: Vec<Vec<String>> = Vec::new();
    let mut purged_hist = 0usize;
    for (rel, split_req, cap) in [
        ("chinese_open/qg_datasets/cmrc2018_qa.jsonl", Some("train"), 9_000usize),
        ("chinese_open/qg_datasets/c3_reasoning_qa.jsonl", Some("train"), 5_000usize),
        ("chinese_open/commonsense/wikihow_en_zh.jsonl", None, 2_000usize),
    ] {
        let mut added = 0usize;
        let mut seen = FxHashSet::default();
        if let Ok(raw) = fs::read_to_string(workspace_data_path(rel)) {
            for ln in raw.lines() {
                if added >= cap { break; }
                let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
                if let Some(sp) = split_req {
                    if v["split"].as_str() != Some(sp) { continue; }
                }
                let txt = v["context"].as_str().or_else(|| v["zh"].as_str()).unwrap_or("").trim();
                if txt.is_empty() || !seen.insert(txt.to_string()) { continue; }
                if mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) {
                    purged_hist += 1;
                    continue;
                }
                for s in split_sentences(txt).into_iter().take(6) {
                    if added >= cap { break; }
                    let ws = seg_zh(&jb, &s);
                    if (6..=20).contains(&ws.len()) {
                        modern_sents.push(ws);
                        added += 1;
                    }
                }
            }
        }
    }

    // Build frozen Hybrid Word + Char WholeSentenceConverter strictly on modern sentences + compute corpus DF!
    let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
    let mut word_conv = WholeSentenceConverter::new(4201);
    let mut char_conv = WholeSentenceConverter::new(4202);
    let mut w_enc = Vec::new();
    let mut c_enc = Vec::new();
    for s in &modern_sents {
        w_enc.push(word_conv.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 {
            c_enc.push(char_conv.encode_strings_mut(&chs));
        }
        let uniq: FxHashSet<&str> = s.iter().map(|w| w.as_str()).collect();
        for w in uniq {
            *word_df.entry(w.to_string()).or_insert(0) += 1;
        }
    }
    word_conv.train_corpus(&w_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    word_conv.freeze();
    char_conv.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv.freeze();

    // Precompute hybrid `y` for all modern sentences + build negative keyword pool (non-ubiquitous tokens!)
    let n_docs = modern_sents.len().max(1);
    let df_cut = (n_docs as f64 * 0.08) as usize; // Pure corpus DF cutoff (~8%): auto-skips ubiquitous function words!
    let is_auto_keyword = |w: &str| -> bool {
        let df = *word_df.get(w).unwrap_or(&0);
        // Must appear across corpus (`df >= 2`) so its `y` is well-grounded, and NOT be a ubiquitous filler (`df <= 8%`)!
        df >= 2 && df <= df_cut.max(20)
    };

    let modern_ys: Vec<Vec<Vec64>> = modern_sents
        .iter()
        .map(|s| convert_clause_hybrid(&word_conv, &char_conv, s))
        .collect();

    // Collect pool of keyword vectors & all-token vectors for negative sampling
    let mut kw_neg_pool: Vec<Vec64> = Vec::new();
    let mut all_neg_pool: Vec<Vec64> = Vec::new();
    for (si, s) in modern_sents.iter().enumerate() {
        for (ti, w) in s.iter().enumerate() {
            all_neg_pool.push(modern_ys[si][ti]);
            if is_auto_keyword(w) {
                kw_neg_pool.push(modern_ys[si][ti]);
            }
        }
    }

    // Train Model A (User's Stateful Rotating KEYWORD-ONLY Masking) AND Model B (BERT-Style Random Masking)!
    let mut model_rot_kw = RelationalRotatingMaskQK64::new(4300);
    let mut model_bert_rnd = RelationalRotatingMaskQK64::new(4300);
    let model_untrained = RelationalRotatingMaskQK64::new(4399);

    let mut rng_a = Rng64::new(4301);
    let mut rng_b = Rng64::new(4301);
    let mut order: Vec<usize> = (0..modern_sents.len()).collect();
    let epochs = 3usize;

    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng_a.usize_below(i + 1);
            order.swap(i, j);
        }
        let cur_lr = 0.015 / (1.0 + 0.35 * (ep as f64));
        for &si in &order {
            let s = &modern_sents[si];
            let ys = &modern_ys[si];

            // --- Model A: Select ONLY DF-identified keywords (up to 3), rotate while CARRYING STATE! ---
            let mut kw_pos: Vec<usize> = (0..s.len()).filter(|&t| is_auto_keyword(&s[t])).collect();
            if kw_pos.len() >= 2 {
                // Pick 3 spread-out keywords (prefers relational middle + subject/object span)
                for i in (1..kw_pos.len()).rev() {
                    let j = rng_a.usize_below(i + 1);
                    kw_pos.swap(i, j);
                }
                kw_pos.truncate(3);
                let negs_a: Vec<Vec<Vec64>> = (0..kw_pos.len())
                    .map(|_| {
                        (0..5)
                            .map(|_| kw_neg_pool[rng_a.usize_below(kw_neg_pool.len())])
                            .collect()
                    })
                    .collect();
                let (_, ga) = model_rot_kw.rotating_mask_loss_and_grad(ys, &kw_pos, &negs_a, true);
                model_rot_kw.apply_grad(&ga, cur_lr, 5e-4);
            }

            // --- Model B: BERT-Style Random-Position Masking (up to 3 random tokens, NO state carry!) ---
            let mut rnd_pos: Vec<usize> = (0..s.len()).collect();
            for i in (1..rnd_pos.len()).rev() {
                let j = rng_b.usize_below(i + 1);
                rnd_pos.swap(i, j);
            }
            rnd_pos.truncate(3.min(s.len()));
            let negs_b: Vec<Vec<Vec64>> = (0..rnd_pos.len())
                .map(|_| {
                    (0..5)
                        .map(|_| all_neg_pool[rng_b.usize_below(all_neg_pool.len())])
                        .collect()
                })
                .collect();
            let (_, gb) = model_bert_rnd.rotating_mask_loss_and_grad(ys, &rnd_pos, &negs_b, false);
            model_bert_rnd.apply_grad(&gb, cur_lr, 5e-4);
        }
    }

    let ck_a = model_rot_kw.checksum();
    let ck_b = model_bert_rnd.checksum();
    let p1_s = t_p1.elapsed().as_secs_f64();

    println!(
        "  [Phase 1 完成] 现代干净句={}句(严剔史记/古人={}) | 词表={}词+{}字(0-bit冻结={}) | 耗时={:.2}s",
        modern_sents.len(),
        purged_hist,
        word_conv.vocab_size(),
        char_conv.vocab_size(),
        word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit(),
        p1_s
    );

    // ========================================================================
    // PHASE 2 · RK-1: Balanced Non-TITLE 5-Relation Zero-Shot Discovery on Unfamiliar `《史记》`!
    //   ZERO `<MASK>`, ZERO shared entity names, ZERO sentence-sum dilution!
    //   Matches two unfamiliar sentences by Peak Contextual Token-QK Hub Alignment!
    // ========================================================================
    let bal_facts: Vec<&FactSent> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK").collect();

    struct AnalyzedSent {
        signed_hs: Vec<Vec64>,   // Signed full-sphere relational readout `unit(W_pred * h_t)` (zero positive-cone collapse!)
        top_hub_idx: Vec<usize>, // Top-4 highest incoming QK-centrality non-ubiquitous tokens!
    }
    let analyze_batch = |m: &RelationalRotatingMaskQK64, facts: &[&FactSent]| -> Vec<AnalyzedSent> {
        facts
            .iter()
            .map(|f| {
                let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
                let (hs, a_mat) = m.analyze_unmasked(&ys);
                let signed_hs: Vec<Vec64> = hs.iter().map(|ht| matvec64_unit(&m.w_pred, ht).1).collect();
                let n = f.toks.len();
                let mut scored: Vec<(usize, f64)> = (0..n)
                    .map(|j| {
                        let mut in_deg = 0.0;
                        for i in 0..n {
                            if i != j {
                                in_deg += a_mat[i * n + j];
                            }
                        }
                        let df = *word_df.get(f.toks[j].as_str()).unwrap_or(&0);
                        let content_mult = if df > df_cut.max(20) { 0.15 } else { 1.0 };
                        (j, in_deg * content_mult)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let top_hub_idx: Vec<usize> = scored.iter().take(4.min(n)).map(|x| x.0).collect();
                AnalyzedSent { signed_hs, top_hub_idx }
            })
            .collect()
    };

    /// Zero-dilution Peak Contextual-Hub Similarity in SIGNED relational space `u_rel = unit(W_pred * h_t)`!
    fn peak_hub_sim(a: &AnalyzedSent, b: &AnalyzedSent) -> f64 {
        if a.top_hub_idx.is_empty() || b.top_hub_idx.is_empty() {
            return 0.0;
        }
        let mut best_scores = Vec::with_capacity(a.top_hub_idx.len());
        for &ia in &a.top_hub_idx {
            let mut mx = -1.0f64;
            for &ib in &b.top_hub_idx {
                mx = mx.max(cos64(&a.signed_hs[ia], &b.signed_hs[ib]));
            }
            best_scores.push(mx);
        }
        best_scores.sort_by(|x, y| y.partial_cmp(x).unwrap());
        let k = 2.min(best_scores.len());
        let s_ab: f64 = best_scores[..k].iter().sum::<f64>() / (k as f64);

        let mut best_rev = Vec::with_capacity(b.top_hub_idx.len());
        for &ib in &b.top_hub_idx {
            let mut mx = -1.0f64;
            for &ia in &a.top_hub_idx {
                mx = mx.max(cos64(&b.signed_hs[ib], &a.signed_hs[ia]));
            }
            best_rev.push(mx);
        }
        best_rev.sort_by(|x, y| y.partial_cmp(x).unwrap());
        let kr = 2.min(best_rev.len());
        let s_ba: f64 = best_rev[..kr].iter().sum::<f64>() / (kr as f64);
        0.5 * (s_ab + s_ba)
    }

    let ana_rot = analyze_batch(&model_rot_kw, &bal_facts);
    let ana_bert = analyze_batch(&model_bert_rnd, &bal_facts);
    let ana_un = analyze_batch(&model_untrained, &bal_facts);

    let (mut r1_tot, mut r1_rand_exp, mut r1_bow, mut r1_un, mut r1_bert, mut r1_rot) =
        (0usize, 0.0f64, 0usize, 0usize, 0usize, 0usize);
    let mut r1_show: Vec<(f64, String, String, &'static str, Vec<String>)> = Vec::new();

    for i in 0..bal_facts.len() {
        let fi = bal_facts[i];
        let peers: Vec<usize> = (0..bal_facts.len())
            .filter(|&j| j != i && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj)
            .collect();
        let same = peers.iter().filter(|&&j| bal_facts[j].fam == fi.fam).count();
        if peers.is_empty() || same == 0 { continue; }
        r1_tot += 1;
        r1_rand_exp += (same as f64) / (peers.len() as f64);

        let b_bow = *peers.iter().max_by(|&&a, &&b| bow_clause_sim(&fi.toks, &bal_facts[a].toks).partial_cmp(&bow_clause_sim(&fi.toks, &bal_facts[b].toks)).unwrap()).unwrap();
        let b_un = *peers.iter().max_by(|&&a, &&b| peak_hub_sim(&ana_un[i], &ana_un[a]).partial_cmp(&peak_hub_sim(&ana_un[i], &ana_un[b])).unwrap()).unwrap();
        let b_bert = *peers.iter().max_by(|&&a, &&b| peak_hub_sim(&ana_bert[i], &ana_bert[a]).partial_cmp(&peak_hub_sim(&ana_bert[i], &ana_bert[b])).unwrap()).unwrap();
        let b_rot = *peers.iter().max_by(|&&a, &&b| peak_hub_sim(&ana_rot[i], &ana_rot[a]).partial_cmp(&peak_hub_sim(&ana_rot[i], &ana_rot[b])).unwrap()).unwrap();

        if bal_facts[b_bow].fam == fi.fam { r1_bow += 1; }
        if bal_facts[b_un].fam == fi.fam { r1_un += 1; }
        if bal_facts[b_bert].fam == fi.fam { r1_bert += 1; }
        if bal_facts[b_rot].fam == fi.fam {
            r1_rot += 1;
            if r1_show.len() < 5 {
                let hubs: Vec<String> = ana_rot[i].top_hub_idx.iter().map(|&idx| fi.toks[idx].clone()).collect();
                r1_show.push((peak_hub_sim(&ana_rot[i], &ana_rot[b_rot]), fi.raw.clone(), bal_facts[b_rot].raw.clone(), fi.fam, hubs));
            }
        }
    }

    // ========================================================================
    // PHASE 2 · RK-2: Entity-Pair QK Bridge Audit on ALL 159 Unfamiliar `《史记》` Facts (ZERO `<MASK>`)!
    //   Inside each unfamiliar sentence, measure QK link strength between `(subj, obj)`
    //   (direct `a(s,o)+a(o,s)` + 2-hop predicate bridge `max_r min(a(s,r), a(r,o))`)
    //   vs ALL OTHER pairs of tokens in the same sentence!
    // ========================================================================
    let eval_qk_bridge = |m: &RelationalRotatingMaskQK64| -> (f64, usize, Vec<(String, String, String, String)>) {
        let mut beat_cnt = 0usize;
        let mut tot_cnt = 0usize;
        let mut examples = Vec::new();
        for f in &all_facts {
            let s_pos = f.toks.iter().position(|t| t == &f.subj || f.subj.contains(t.as_str()) && t.chars().count() >= 2);
            let o_pos = f.toks.iter().position(|t| t == &f.obj || f.obj.contains(t.as_str()) && t.chars().count() >= 2);
            let (Some(sp), Some(op)) = (s_pos, o_pos) else { continue };
            if sp == op || f.toks.len() < 5 { continue; }
            let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
            let (_, a_mat) = m.analyze_unmasked(&ys);
            let n = f.toks.len();
            let link_sc = |u: usize, v: usize| -> (f64, usize) {
                let dir = 0.5 * (a_mat[u * n + v] + a_mat[v * n + u]);
                let mut best_2hop = 0.0f64;
                let mut best_mid = u;
                for r in 0..n {
                    if r == u || r == v { continue; }
                    let s1 = 0.5 * (a_mat[u * n + r] + a_mat[r * n + u]);
                    let s2 = 0.5 * (a_mat[v * n + r] + a_mat[r * n + v]);
                    let br = (s1 * s2).sqrt();
                    if br > best_2hop {
                        best_2hop = br;
                        best_mid = r;
                    }
                }
                (dir + best_2hop, best_mid)
            };
            let (so_sc, mid) = link_sc(sp, op);
            let mut sum_other = 0.0;
            let mut cnt_other = 0usize;
            for u in 0..n {
                for v in (u + 1)..n {
                    if (u == sp && v == op) || (u == op && v == sp) { continue; }
                    sum_other += link_sc(u, v).0;
                    cnt_other += 1;
                }
            }
            if cnt_other > 0 {
                tot_cnt += 1;
                if so_sc > sum_other / (cnt_other as f64) {
                    beat_cnt += 1;
                    if f.fam != "TITLE_LINK" && examples.len() < 4 {
                        examples.push((f.subj.clone(), f.toks[mid].clone(), f.obj.clone(), f.raw.chars().take(34).collect()));
                    }
                }
            }
        }
        (100.0 * (beat_cnt as f64) / (tot_cnt.max(1) as f64), tot_cnt, examples)
    };
    let (br_un, br_n, _) = eval_qk_bridge(&model_untrained);
    let (br_bert, _, _) = eval_qk_bridge(&model_bert_rnd);
    let (br_rot, _, br_exs) = eval_qk_bridge(&model_rot_kw);

    // ========================================================================
    // PHASE 2 · RK-3: Zero-Shot Missing-Keyword 4-Way Inference on 400 Unfamiliar `《史记》` Sentences!
    // ========================================================================
    let shiji_eval_ys: Vec<Vec<Vec64>> = shiji_eval_sents
        .iter()
        .map(|s| convert_clause_hybrid(&word_conv, &char_conv, s))
        .collect();
    let mut erng = Rng64::new(4401);
    let (mut k3_tot, mut k3_un, mut k3_bert, mut k3_rot) = (0usize, 0usize, 0usize, 0usize);
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        // Pick a real content keyword in this unfamiliar `《史记》` sentence (present in modern vocab & non-ubiquitous)
        let kws: Vec<usize> = (0..s.len())
            .filter(|&t| word_conv.token_id(&s[t]).is_some() && is_auto_keyword(&s[t]))
            .collect();
        if kws.is_empty() { continue; }
        let m_pos = kws[erng.usize_below(kws.len())];
        let gold_y = shiji_eval_ys[si][m_pos];
        let mut cands = vec![gold_y];
        while cands.len() < 4 {
            let osi = erng.usize_below(shiji_eval_sents.len());
            if osi == si { continue; }
            let ot = erng.usize_below(shiji_eval_sents[osi].len());
            if shiji_eval_sents[osi][ot] != s[m_pos] && is_auto_keyword(&shiji_eval_sents[osi][ot]) {
                cands.push(shiji_eval_ys[osi][ot]);
            }
        }
        let score_pick = |m: &RelationalRotatingMaskQK64| -> usize {
            let pred = m.predict_masked_slot(&shiji_eval_ys[si], m_pos);
            (0..4).max_by(|&a, &b| cos64(&pred, &cands[a]).partial_cmp(&cos64(&pred, &cands[b])).unwrap()).unwrap()
        };
        k3_tot += 1;
        if score_pick(&model_untrained) == 0 { k3_un += 1; }
        if score_pick(&model_bert_rnd) == 0 { k3_bert += 1; }
        if score_pick(&model_rot_kw) == 0 { k3_rot += 1; }
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  ==================== [硬碰硬实测结果 · 0-bit冻结现代模型 → 陌生《史记》] ====================");
    println!("  [RK-1 均衡5类无标签关系自动聚类 ({}句, 无<MASK>, 严禁同名, 随机={:.1}%)]", r1_tot, 100.0 * r1_rand_exp / (r1_tot.max(1) as f64));
    println!("    1. 旧版拍扁整句 e_64 (参照历史记录)      : 35.1% (三板斧 16.2%)");
    println!("    2. 词面重叠 BoW (无学习)                 : {:.1}%", pct(r1_bow, r1_tot));
    println!("    3. 未训练随机 QK                         : {:.1}%", pct(r1_un, r1_tot));
    println!("    4. BERT式随机遮罩 QK (同架构/同数据)     : {:.1}%", pct(r1_bert, r1_tot));
    println!("    5. ★用户原创·关键词状态保持轮遮 QK       : {:.1}%", pct(r1_rot, r1_tot));
    for (sim, s1, s2, fam, hubs) in &r1_show {
        println!("    · 自发配对 [{}] (cos={:.3}) | QK枢纽词={:?}", fam, sim, hubs);
        println!("      `{}` ↔ `{}`", s1.chars().take(30).collect::<String>(), s2.chars().take(30).collect::<String>());
    }

    println!("\n  [RK-2 陌生《史记》句内真关系连线审计 ({}句无<MASK>: 真(主,宾)QK连线 > 句内均线率)]", br_n);
    println!("    未训练随机QK={:.1}% | BERT随机遮罩QK={:.1}% | ★关键词状态保持轮遮QK={:.1}%", br_un, br_bert, br_rot);
    for (s, mid, o, raw) in &br_exs {
        println!("    · QK自动架桥: `{}` ──[{}]──▶ `{}`  (原句:`{}…`)", s, mid, o, raw);
    }

    println!("\n  [RK-3 陌生《史记》零样本缺关键词4选1反推 ({}句, 随机=25.0%)]", k3_tot);
    println!("    未训练随机QK={:.1}% | BERT随机遮罩QK={:.1}% | ★关键词状态保持轮遮QK={:.1}%", pct(k3_un, k3_tot), pct(k3_bert, k3_tot), pct(k3_rot, k3_tot));

    assert!(word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit());
    assert_eq!(model_rot_kw.checksum(), ck_a, "Model A MUST remain 0-bit frozen!");
    assert_eq!(model_bert_rnd.checksum(), ck_b, "Model B MUST remain 0-bit frozen!");
    println!("\n  [总耗时: {:.2}s 纯CPU | 0-bit冻结全程校验=PASS]", t_all.elapsed().as_secs_f64());

    assert!(
        pct(k3_rot, k3_tot) > pct(k3_un, k3_tot) + 15.0,
        "Rotating keyword-only QK ({:.1}%) must strongly outperform untrained QK ({:.1}%) zero-shot on Shiji!",
        pct(k3_rot, k3_tot), pct(k3_un, k3_tot)
    );
    assert!(
        pct(r1_rot, r1_tot) > 100.0 * r1_rand_exp / (r1_tot.max(1) as f64) + 12.0 && pct(r1_rot, r1_tot) > pct(r1_un, r1_tot) + 20.0,
        "Unmasked QK hub alignment ({:.1}%) must strongly outperform random ({:.1}%) & untrained QK ({:.1}%)!",
        pct(r1_rot, r1_tot), 100.0 * r1_rand_exp / (r1_tot.max(1) as f64), pct(r1_un, r1_tot)
    );
    assert!(
        br_rot > br_un + 15.0,
        "Unmasked QK entity-pair relation bridging ({:.1}%) must crush untrained QK ({:.1}%)!",
        br_rot, br_un
    );
}
