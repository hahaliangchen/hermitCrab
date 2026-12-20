//! Isolated Research Experiment:
//! **Stateful Rotating Keyword Masking (+15% DF-Glue Probes) + Whole-Group Contextual `8×8` Unary Bridge Operator `r(i → j | S)`**
//!
//! Directly realizes & stress-tests the user's synthesis:
//! 1. **Whole-Group First (`{a,b,c,d}` vs `{a,b,c,e}`)**: Every token in the sentence resonates together
//!    through sparse `ReLU²` Relative-Position Token QK (ZERO Softmax, ZERO Transformer `x + Attn(x)` residual).
//! 2. **Stateful Rotating Keyword Masking + ~15% DF-Glue Probes**:
//!    - Auto-selects real content keywords (`df <= 8%`, ZERO manual stopword/POS lists) and carries
//!      contextual states `s^(0) -> s^(1) -> s^(2)` across 3 rotated steps per sentence.
//!    - On ~15% of steps, probes a high-DF grammatical connector (`df > 8%`, e.g. `是/为/被/把/在/的`)
//!      against ONLY other high-DF connectors, sharpening directional grammar without manual rules.
//! 3. **Pure Whole-Group Contextual Bridge `r(i → j | S)` & Unary `8×8` Equation (`一元方程`)**:
//!    - Given any two positions `(i, j)` in sentence `S`, the bridge deck `B(i → j | S)` aggregates ONLY
//!      the OTHER tokens `k != i, j` weighted by their sparse QK bridge resonance `w_k = sqrt(s_ik * s_jk + eps) - sqrt(eps)`
//!      with directional relative geometry `v_from[rb(k-i)] + v_to[rb(j-k)]`, physically stripping out the
//!      concrete identities `y_i, y_j`!
//!    - `r(i → j | S) = smooth_unit64(W_br * deck + v_edge_rel[rb(j - i)])` is reshaped into an `8×8`
//!      operator `M_r` that solves the single unary equation `M_r · (W_src · y_i) ≈ y_j` (ZERO relation labels!).
//!
//! Strict Anti-Cheating Controlled Evaluation (`0-bit` Frozen Modern Chinese -> Unfamiliar `《史记》`):
//! - **Test 1**: Exact analytical finite-difference BPTT gradient check (`< 1e-7`) across ALL 3 chained
//!   stateful rotating steps + `8×8` unary bridge operator + sparse QK bridge weights `w_k`.
//! - **Test 2**: Head-to-head controlled comparison on strictly unfamiliar `《史记》` (`ZERO <MASK>` in RK-1/2/4):
//!   - **RK-1A**: 100% Blind Auto-Extracted Edge-Bridge Clustering (36 balanced non-TITLE `《史记》` facts, ZERO entity hints!)
//!   - **RK-1B**: Queried `(subj, obj)` Contextual Bridge Disentanglement (36 balanced facts, multi-relation disentanglement)
//!   - **RK-2**: Unmasked Entity-Pair QK Bridge Audit (76 unfamiliar `《史记》` facts)
//!   - **RK-3**: Zero-Shot Missing-Keyword 4-Way Inference (400 unfamiliar `《史记》` sentences: Slot + Unary `8×8` Bridge Eq!)
//!   - **RK-4**: User's `{a,b,c,d}` vs `{a,b,c,e}` Whole-Group Swap & Entity-Invariance Minimal-Pair Audit (8 triplets vs BoW!)

use hermitcrab_rs::v2::math64::{
    checksum_f64_slice, cos64, dot64, matvec64_unit, normalize64, smooth_unit64,
    smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, Rng64, Vec64, D, S,
};
use hermitcrab_rs::v2::outer_blocks::DEFAULT_EVENT_CAP;
use hermitcrab_rs::v2::WholeSentenceConverter;
use jieba_rs::Jieba;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const NUM_REL_BUCKETS: usize = 6; // <-3, -3..-2, -1, +1, +2..+3, >+3 (strictly relative!)
const EPS_BR: f64 = 1e-8;
const SQRT_EPS_BR: f64 = 1e-4;

/// Pure corpus-DF bandpass filter for relational bridge tokens (ZERO manual stopword/entity lists!):
/// - `df == 0` (OOV proper nouns/locations like `潍水/苦县`): gentle `0.18` so they don't hijack universal predicates.
/// - Ultra-high DF fillers (`的` df≈70%): `0.10` (preserves directional structure without drowning predicates).
/// - Mid-band reusable predicates & polarity/voice switches (`不是/被/把/儿子/仇敌/罢免/任命/人`): peak `0.70–1.00`!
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
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect()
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
        "周武王", "西伯昌", "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏",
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
    let ac: FxHashSet<char> = a
        .iter()
        .flat_map(|w| w.chars())
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect();
    let bc: Vec<char> = b
        .iter()
        .flat_map(|w| w.chars())
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect();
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

#[inline]
fn find_entity_pos(toks: &[String], ent: &str) -> Option<usize> {
    if let Some(p) = toks.iter().position(|t| t == ent) {
        return Some(p);
    }
    if let Some(p) = toks
        .iter()
        .position(|t| t.chars().count() >= 2 && (ent.contains(t.as_str()) || t.contains(ent)))
    {
        return Some(p);
    }
    // Single-char fallback if Jieba split a 2-char ancient name into single chars
    toks.iter()
        .position(|t| !t.is_empty() && ent.contains(t.as_str()))
}

// ============================================================================
// CORE ENGINE: `RotatingMaskBridgeOp64`
//   - Sparse `ReLU²` Relative-Position Token QK (Zero Softmax, Zero Residual)
//   - Stateful Rotating Keyword Masking (+ ~15% DF-Glue Probes)
//   - Whole-Group Contextual Bridge `r(i -> j | S)` reshaped as `8×8` Unary Operator:
//       `M_{r(i -> j | S)} · (W_src · y_i) ≈ y_j`
//     where `r(i -> j | S)` ONLY reads `k != i, j` weighted by sparse QK bridge `w_k`,
//     physically stripping concrete endpoints `(y_i, y_j)` while sensing whole-group `{a,b,c,e}`!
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
    z: Vec<f64>,
    p: Vec<f64>,
    a: Vec<f64>,
    msg: Vec<Vec64>,
    pre: Vec<Vec64>,
    act: Vec<Vec64>,
    h: Vec<Vec64>,
    h_den: Vec<f64>,
}

struct BridgeCache {
    src_i: usize,
    tgt_m: usize,
    deck: Vec64,
    raw_r: Vec64,
    r_vec: Vec64,
    den_r: f64,
    x_vec: Vec64,
    raw_eq: Vec64,
    den_eq: f64,
    d_u_eq: Vec64,
}

struct RotBridgeStepCache {
    m_pos: usize,
    pass: QKPassCache,
    raw_pred: Vec64,
    den_pred: f64,
    d_u_pred: Vec64,
    bridges: Vec<BridgeCache>,
}

struct BridgeQKGrad {
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_self: [[f64; D]; D],
    w_msg: [[f64; D]; D],
    w_pred: [[f64; D]; D],
    w_br: [[f64; D]; D],
    w_src: [[f64; D]; D],
    b_h: Vec64,
    b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS],
    v_from: [Vec64; NUM_REL_BUCKETS],
    v_to: [Vec64; NUM_REL_BUCKETS],
    v_edge_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64,
    g_qk: f64,
    tau_qk: f64,
    gamma_qk: f64,
    tau_br: f64,
}

impl BridgeQKGrad {
    fn zero_box() -> Box<Self> {
        Box::new(Self {
            w_q: [[0.0; D]; D],
            w_k: [[0.0; D]; D],
            w_v: [[0.0; D]; D],
            w_self: [[0.0; D]; D],
            w_msg: [[0.0; D]; D],
            w_pred: [[0.0; D]; D],
            w_br: [[0.0; D]; D],
            w_src: [[0.0; D]; D],
            b_h: [0.0; D],
            b_rel: [0.0; NUM_REL_BUCKETS],
            v_rel: [[0.0; D]; NUM_REL_BUCKETS],
            v_from: [[0.0; D]; NUM_REL_BUCKETS],
            v_to: [[0.0; D]; NUM_REL_BUCKETS],
            v_edge_rel: [[0.0; D]; NUM_REL_BUCKETS],
            q_slot: [0.0; D],
            g_qk: 0.0,
            tau_qk: 0.0,
            gamma_qk: 0.0,
            tau_br: 0.0,
        })
    }
}

struct RotatingMaskBridgeOp64 {
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_self: [[f64; D]; D],
    w_msg: [[f64; D]; D],
    w_pred: [[f64; D]; D],
    // Unary `8×8` Contextual Bridge Operator parameters
    w_br: [[f64; D]; D],
    w_src: [[f64; D]; D],
    b_h: Vec64,
    b_rel: [f64; NUM_REL_BUCKETS],
    v_rel: [Vec64; NUM_REL_BUCKETS],
    v_from: [Vec64; NUM_REL_BUCKETS],
    v_to: [Vec64; NUM_REL_BUCKETS],
    v_edge_rel: [Vec64; NUM_REL_BUCKETS],
    q_slot: Vec64,
    g_qk: f64,
    tau_qk: f64,
    gamma_qk: f64,
    tau_br: f64,
}

impl RotatingMaskBridgeOp64 {
    fn new(seed: u64) -> Box<Self> {
        let mut rng = Rng64::new(seed);
        let mut mk_rel_vecs = |scale: f64| -> [Vec64; NUM_REL_BUCKETS] {
            let mut arr = [[0.0; D]; NUM_REL_BUCKETS];
            for b in 0..NUM_REL_BUCKETS {
                for j in 0..D {
                    arr[b][j] = rng.gauss() * scale;
                }
            }
            arr
        };
        let v_rel = mk_rel_vecs(0.08);
        let v_from = mk_rel_vecs(0.08);
        let v_to = mk_rel_vecs(0.08);
        let v_edge_rel = mk_rel_vecs(0.10);

        Box::new(Self {
            w_q: rng.mat64(0.75),
            w_k: rng.mat64(0.75),
            w_v: rng.mat64(0.55),
            w_self: rng.mat64(0.55),
            w_msg: rng.mat64(0.55),
            w_pred: rng.mat64(0.80),
            w_br: rng.mat64(0.75),
            w_src: rng.mat64(0.85),
            b_h: [0.08; D],
            b_rel: [0.02, 0.08, 0.20, 0.20, 0.08, 0.02],
            v_rel,
            v_from,
            v_to,
            v_edge_rel,
            q_slot: rng.unit_vec64(),
            g_qk: 1.6,
            tau_qk: -0.05,
            gamma_qk: 0.55,
            tau_br: 0.06,
        })
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.gamma_qk * self.gamma_qk + 0.01
    }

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
        flat.push(self.g_qk);
        flat.push(self.tau_qk);
        flat.push(self.gamma_qk);
        flat.push(self.tau_br);
        checksum_f64_slice(&flat)
    }

    #[inline(never)]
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

    /// Backprop ONE QK pass given BOTH `g_h[0..n]` AND direct attention gradient `g_a_ext[0..n*n]`
    /// (from the whole-group contextual bridge weights `w_k`!).
    #[inline(never)]
    fn backprop_qk_pass(
        &self,
        c: &QKPassCache,
        g_h: &[Vec64],
        g_a_ext: &[f64],
        grad: &mut BridgeQKGrad,
    ) -> Vec<Vec64> {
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
            let has_msg = g_msg[i].iter().any(|&v| v != 0.0);
            let has_ext = (0..n).any(|j| g_a_ext[i * n + j] != 0.0);
            if !has_msg && !has_ext {
                continue;
            }
            for j in 0..n {
                if i == j {
                    continue;
                }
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

    /// Extract the pure whole-group contextual bridge operator `r(src_i -> tgt_m | S) ∈ S^63`
    /// (viewed simultaneously as an `8×8` unary operator `M_r`)!
    /// Physically excludes `src_i` and `tgt_m` from the bridge deck so ONLY the illuminated
    /// intermediate/whole-group context `k != src_i, tgt_m` + directional geometry form `r`!
    #[inline(never)]
    fn extract_bridge_deck_and_op(
        &self,
        ys: &[Vec64],
        hs: &[Vec64],
        a_mat: &[f64],
        info_w: &[f64],
        src_i: usize,
        tgt_m: usize,
    ) -> (Vec64, Vec64, Vec64, f64) {
        let n = ys.len();
        let mut deck = [0.0; D];
        for k in 0..n {
            if k == src_i || k == tgt_m {
                continue;
            }
            let s_ik = 0.5 * (a_mat[src_i * n + k] + a_mat[k * n + src_i]);
            let s_mk = 0.5 * (a_mat[tgt_m * n + k] + a_mat[k * n + tgt_m]);
            let prod = s_ik * s_mk;
            let raw_w = (prod + EPS_BR).sqrt() - SQRT_EPS_BR;
            let wk = (raw_w - self.tau_br) * info_w[k];
            if wk > 0.0 {
                let rb_from = rel_bucket(k as isize - src_i as isize);
                let rb_to = rel_bucket(tgt_m as isize - k as isize);
                for d in 0..D {
                    deck[d] += wk
                        * (ys[k][d]
                            + hs[k][d]
                            + self.v_from[rb_from][d]
                            + self.v_to[rb_to][d]);
                }
            }
        }
        let rb_edge = rel_bucket(tgt_m as isize - src_i as isize);
        let mut raw_r = self.v_edge_rel[rb_edge];
        for row in 0..D {
            let mut acc = raw_r[row];
            for col in 0..D {
                acc += self.w_br[row][col] * deck[col];
            }
            raw_r[row] = acc;
        }
        let (r_vec, den_r) = smooth_unit64(&raw_r);
        (deck, raw_r, r_vec, den_r)
    }

    /// Apply the `8×8` Unary Bridge Operator `M_r` to source operand `X_i = mat8(W_src · y_i)`:
    /// `raw_eq = vec64(M_r · X_i)`, `u_eq = smooth_unit64(raw_eq)`.
    fn apply_unary_bridge_eq(&self, r_vec: &Vec64, y_src: &Vec64) -> (Vec64, Vec64, Vec64, f64) {
        let mut x_vec = [0.0; D];
        for row in 0..D {
            let mut acc = 0.0;
            for col in 0..D {
                acc += self.w_src[row][col] * y_src[col];
            }
            x_vec[row] = acc;
        }
        let mut raw_eq = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut sum = 0.0;
                for b in 0..S {
                    sum += r_vec[a * S + b] * x_vec[b * S + c];
                }
                raw_eq[a * S + c] = sum;
            }
        }
        let (u_eq, den_eq) = smooth_unit64(&raw_eq);
        (x_vec, raw_eq, u_eq, den_eq)
    }

    /// Chained Stateful Rotating-Mask + Unary `8×8` Bridge Equation Loss & Exact Analytic BPTT!
    /// - `targets[r]`: masked position for step `r`.
    /// - `anchors_per_target[r]`: unmasked source keyword indices `i != targets[r]` for the
    ///   unary bridge equation `M_{r(i -> m | S)} · (W_src · y_i) ≈ y_m` (empty on DF-glue probe steps!).
    #[inline(never)]
    fn rotating_bridge_loss_and_grad(
        &self,
        ys: &[Vec64],
        info_w: &[f64],
        targets: &[usize],
        anchors_per_target: &[Vec<usize>],
        negs_per_target: &[Vec<Vec64>],
        carry_state: bool,
    ) -> (f64, Box<BridgeQKGrad>) {
        let n = ys.len();
        let r_cnt = targets.len();
        let mut grad = BridgeQKGrad::zero_box();
        if r_cnt == 0 || n < 2 {
            return (0.0, grad);
        }

        let mut s_cur: Vec<Vec64> = ys.to_vec();
        let mut step_caches = Vec::with_capacity(r_cnt);
        let mut loss = 0.0;

        for r in 0..r_cnt {
            let m_pos = targets[r];
            let mut inp = if carry_state { s_cur.clone() } else { ys.to_vec() };
            inp[m_pos] = self.q_slot;
            let pass = self.forward_qk_pass(&inp);
            let (raw_pred, u_pred, den_pred) = matvec64_unit(&self.w_pred, &pass.h[m_pos]);

            let gold = &ys[m_pos];
            let negs = &negs_per_target[r];
            let has_bridges = !anchors_per_target[r].is_empty();
            let slot_share = if has_bridges { 0.55 } else { 1.0 };
            let w_slot = slot_share / ((r_cnt * negs.len().max(1)) as f64);

            // 1. Slot prediction ReLU² margin loss
            let s_pos = dot64(&u_pred, gold);
            let mut d_u_pred = [0.0; D];
            for neg in negs {
                let s_neg = dot64(&u_pred, neg);
                let gap = 0.55 - (s_pos - s_neg);
                if gap > 0.0 {
                    loss += 0.5 * w_slot * gap * gap;
                    let k = w_slot * gap;
                    for d in 0..D {
                        d_u_pred[d] += -k * gold[d] + k * neg[d];
                    }
                }
            }

            // 2. Unary `8×8` Contextual Bridge Equation loss: `M_{r(src_i -> m_pos | S)} · X_{src_i} ≈ y_{m_pos}`
            //    Includes `ys[src_i]` as a HARD IN-SENTENCE NEGATIVE so `M_r` CANNOT cheat via identity/topic copying!
            let mut bridges = Vec::with_capacity(anchors_per_target[r].len());
            if has_bridges {
                let n_br = anchors_per_target[r].len();
                let total_negs = negs.len() + 1; // +1 for hard self-identity negative `ys[src_i]`
                let w_br_loss = 0.45 / ((r_cnt * n_br * total_negs) as f64);
                for &src_i in &anchors_per_target[r] {
                    if src_i == m_pos || src_i >= n {
                        continue;
                    }
                    let (deck, raw_r, r_vec, den_r) =
                        self.extract_bridge_deck_and_op(ys, &pass.h, &pass.a, info_w, src_i, m_pos);
                    let (x_vec, raw_eq, u_eq, den_eq) =
                        self.apply_unary_bridge_eq(&r_vec, &ys[src_i]);
                    let sp_eq = dot64(&u_eq, gold);
                    let mut d_u_eq = [0.0; D];
                    for neg in negs.iter().chain(std::iter::once(&ys[src_i])) {
                        let sn_eq = dot64(&u_eq, neg);
                        let gap = 0.55 - (sp_eq - sn_eq);
                        if gap > 0.0 {
                            loss += 0.5 * w_br_loss * gap * gap;
                            let k = w_br_loss * gap;
                            for d in 0..D {
                                d_u_eq[d] += -k * gold[d] + k * neg[d];
                            }
                        }
                    }
                    bridges.push(BridgeCache {
                        src_i,
                        tgt_m: m_pos,
                        deck,
                        raw_r,
                        r_vec,
                        den_r,
                        x_vec,
                        raw_eq,
                        den_eq,
                        d_u_eq,
                    });
                }
            }

            if carry_state {
                let mut s_next = pass.h.clone();
                for d in 0..D {
                    s_next[m_pos][d] = 0.5 * ys[m_pos][d] + 0.5 * pass.h[m_pos][d];
                }
                s_cur = s_next;
            }
            step_caches.push(RotBridgeStepCache {
                m_pos,
                pass,
                raw_pred,
                den_pred,
                d_u_pred,
                bridges,
            });
        }

        // Exact Reverse-Mode BPTT across all rotating steps `r = r_cnt-1 ..= 0`
        let mut g_s_carry = vec![[0.0; D]; n];
        for r in (0..r_cnt).rev() {
            let sc = &step_caches[r];
            let m_pos = sc.m_pos;
            let mut g_h = vec![[0.0; D]; n];
            let mut g_a_ext = vec![0.0; n * n];

            // 1. Carried state gradient from step `r + 1`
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

            // 2. Slot prediction gradient
            if sc.d_u_pred.iter().any(|&v| v != 0.0) {
                let gr_p = smooth_unit64_bwd(&sc.raw_pred, sc.den_pred, &sc.d_u_pred);
                for row in 0..D {
                    let g = gr_p[row];
                    for col in 0..D {
                        grad.w_pred[row][col] += g * sc.pass.h[m_pos][col];
                        g_h[m_pos][col] += self.w_pred[row][col] * g;
                    }
                }
            }

            // 3. Exact Unary `8×8` Bridge Equation gradient -> `w_src`, `w_br`, `v_edge_rel`, `v_from`, `v_to`, `g_h[k]`, `g_a_ext`!
            for bc in &sc.bridges {
                if !bc.d_u_eq.iter().any(|&v| v != 0.0) {
                    continue;
                }
                let g_raw_eq = smooth_unit64_bwd(&bc.raw_eq, bc.den_eq, &bc.d_u_eq);
                let mut g_r_vec = [0.0; D];
                let mut g_x_vec = [0.0; D];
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
                    for col in 0..D {
                        grad.w_src[row][col] += gx * ys[bc.src_i][col];
                    }
                }
                let g_raw_r = smooth_unit64_bwd(&bc.raw_r, bc.den_r, &g_r_vec);
                let rb_edge = rel_bucket(bc.tgt_m as isize - bc.src_i as isize);
                let mut g_deck = [0.0; D];
                for row in 0..D {
                    let gr = g_raw_r[row];
                    grad.v_edge_rel[rb_edge][row] += gr;
                    for col in 0..D {
                        grad.w_br[row][col] += gr * bc.deck[col];
                        g_deck[col] += self.w_br[row][col] * gr;
                    }
                }

                // Backprop `g_deck` into each intermediate token `k != src_i, tgt_m` (DF-bandpass centered gate!)
                for k in 0..n {
                    if k == bc.src_i || k == bc.tgt_m {
                        continue;
                    }
                    let s_ik = 0.5 * (sc.pass.a[bc.src_i * n + k] + sc.pass.a[k * n + bc.src_i]);
                    let s_mk = 0.5 * (sc.pass.a[bc.tgt_m * n + k] + sc.pass.a[k * n + bc.tgt_m]);
                    let prod = s_ik * s_mk;
                    let sqrt_p = (prod + EPS_BR).sqrt();
                    let raw_w = sqrt_p - SQRT_EPS_BR;
                    let z_w = raw_w - self.tau_br;
                    if z_w <= 0.0 {
                        continue;
                    }
                    let ik = info_w[k];
                    let wk = z_w * ik;
                    let rb_from = rel_bucket(k as isize - bc.src_i as isize);
                    let rb_to = rel_bucket(bc.tgt_m as isize - k as isize);

                    let mut d_wk = 0.0;
                    for d in 0..D {
                        let gd = g_deck[d];
                        let tk_d = ys[k][d]
                            + sc.pass.h[k][d]
                            + self.v_from[rb_from][d]
                            + self.v_to[rb_to][d];
                        d_wk += gd * tk_d;
                        g_h[k][d] += wk * gd;
                        grad.v_from[rb_from][d] += wk * gd;
                        grad.v_to[rb_to][d] += wk * gd;
                    }
                    let d_zw = d_wk * ik;
                    grad.tau_br += -d_zw;
                    let d_prod = d_zw * (0.5 / sqrt_p);
                    let d_sik = d_prod * s_mk;
                    let d_smk = d_prod * s_ik;
                    g_a_ext[bc.src_i * n + k] += 0.5 * d_sik;
                    g_a_ext[k * n + bc.src_i] += 0.5 * d_sik;
                    g_a_ext[bc.tgt_m * n + k] += 0.5 * d_smk;
                    g_a_ext[k * n + bc.tgt_m] += 0.5 * d_smk;
                }
            }

            let g_inp = self.backprop_qk_pass(&sc.pass, &g_h, &g_a_ext, &mut grad);
            for d in 0..D {
                grad.q_slot[d] += g_inp[m_pos][d];
            }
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
        self.tau_br = (self.tau_br - lr * 1.5 * clip(g.tau_br)).clamp(0.0, 0.55);
    }

    /// PURE UNMASKED INFERENCE (`ZERO <MASK>`) on any unfamiliar sentence!
    fn analyze_unmasked(&self, ys: &[Vec64]) -> (Vec<Vec64>, Vec<f64>) {
        let p1 = self.forward_qk_pass(ys);
        let p2 = self.forward_qk_pass(&p1.h);
        (p2.h, p2.a)
    }

    /// Extract pure contextual bridge `r(src_i -> tgt_j | S)` under ZERO `<MASK>` with DF-bandpass weights.
    fn bridge_op_unmasked(&self, ys: &[Vec64], hs: &[Vec64], a_mat: &[f64], info_w: &[f64], src_i: usize, tgt_j: usize) -> Vec64 {
        self.extract_bridge_deck_and_op(ys, hs, a_mat, info_w, src_i, tgt_j).2
    }

    /// Infer a single missing slot using BOTH slot prediction AND Unary `8×8` Bridge Equation (RK-3 audit).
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
// TEST 1: Exact Finite-Difference BPTT Across 3 Chained Rotating Passes + Unary `8×8` Bridge Op!
// ============================================================================
#[test]
fn test_rotating_mask_bridge_op_exact_bptt() {
    println!("\n===========================================================================");
    println!("  [梯度核查] 关键词状态轮遮 + 整句成对8×8一元方程桥 r(i→j|S) (3轮连环BPTT)");
    println!("===========================================================================");
    let mut model = RotatingMaskBridgeOp64::new(5101);
    let mut rng = Rng64::new(5102);
    let ys: Vec<Vec64> = (0..7).map(|_| rng.unit_vec64()).collect();
    let info_w = vec![0.9, 0.25, 0.85, 0.12, 1.0, 0.6, 0.18];
    let targets = vec![1usize, 4, 5];
    let anchors = vec![vec![0usize, 3], vec![1usize, 6], vec![]]; // step 2 tests glue-probe mode (no bridge)!
    let negs: Vec<Vec<Vec64>> = (0..3).map(|_| (0..4).map(|_| rng.unit_vec64()).collect()).collect();

    let (_, grad) = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_g = 0.0f64;

    for &(i, j) in &[(1, 7), (29, 44), (61, 3)] {
        macro_rules! chk_m {
            ($f:ident) => {{
                model.$f[i][j] += eps;
                let lp = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
                model.$f[i][j] -= 2.0 * eps;
                let lm = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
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
        chk_m!(w_br);
        chk_m!(w_src);
    }
    for b in 0..NUM_REL_BUCKETS {
        model.b_rel[b] += eps;
        let lp = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
        model.b_rel[b] -= 2.0 * eps;
        let lm = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
        model.b_rel[b] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.b_rel[b]).abs());

        for &d in &[4usize, 37] {
            macro_rules! chk_rv {
                ($f:ident) => {{
                    model.$f[b][d] += eps;
                    let lp = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
                    model.$f[b][d] -= 2.0 * eps;
                    let lm = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
                    model.$f[b][d] += eps;
                    let num = (lp - lm) / (2.0 * eps);
                    max_g = max_g.max(num.abs());
                    max_err = max_err.max((num - grad.$f[b][d]).abs());
                }};
            }
            chk_rv!(v_rel);
            chk_rv!(v_from);
            chk_rv!(v_to);
            chk_rv!(v_edge_rel);
        }
    }
    for &i in &[2, 35, 58] {
        model.q_slot[i] += eps;
        let lp = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
        model.q_slot[i] -= 2.0 * eps;
        let lm = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
        model.q_slot[i] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.q_slot[i]).abs());
    }
    macro_rules! chk_s {
        ($f:ident) => {{
            model.$f += eps;
            let lp = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
            model.$f -= 2.0 * eps;
            let lm = model.rotating_bridge_loss_and_grad(&ys, &info_w, &targets, &anchors, &negs, true).0;
            model.$f += eps;
            let num = (lp - lm) / (2.0 * eps);
            max_g = max_g.max(num.abs());
            max_err = max_err.max((num - grad.$f).abs());
        }};
    }
    chk_s!(g_qk);
    chk_s!(tau_qk);
    chk_s!(gamma_qk);
    chk_s!(tau_br);

    println!("  [PASS] 3轮连环状态保持 + 8×8一元桥方程BPTT max_err={:.3e} (|g|={:.3e})", max_err, max_g);
    assert!(max_g > 1e-3);
    assert!(max_err < 1e-7);
}

// ============================================================================
// TEST 2: Full Controlled Zero-Shot Generalization & Whole-Group `{a,b,c,d} vs {a,b,c,e}` Audit!
// ============================================================================
#[test]
fn exp_rotating_mask_bridge_op_zeroshot_shiji() {
    println!("\n===========================================================================");
    println!("  [整句成对8×8一元方程桥实测] 关键词状态轮遮(+15%胶水探针) vs BERT随机遮罩");
    println!("  Phase1仅现代干净语料(0-bit冻结) → Phase2无<MASK>直读陌生《史记》+ 换一词变桥测试");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load Unfamiliar `《史记》` Fact Sentences (`shiji_units_merged_173.jsonl`)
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

    // 2. Phase 1: Strictly Modern Clean Chinese (`CMRC2018 train + C3 train + WikiHow`)
    let t_p1 = Instant::now();
    let mut modern_sents: Vec<Vec<String>> = Vec::new();
    let mut purged_hist = 0usize;
    for (rel, split_req, cap) in [
        ("chinese_open/qg_datasets/cmrc2018_qa.jsonl", Some("train"), 7_000usize),
        ("chinese_open/qg_datasets/c3_reasoning_qa.jsonl", Some("train"), 3_500usize),
        ("chinese_open/commonsense/wikihow_en_zh.jsonl", None, 1_500usize),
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

    let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
    let mut word_conv = WholeSentenceConverter::new(5201);
    let mut char_conv = WholeSentenceConverter::new(5202);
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

    let n_docs = modern_sents.len().max(1);
    let df_cut = ((n_docs as f64) * 0.08) as usize;
    let is_auto_keyword = |w: &str| -> bool {
        let df = *word_df.get(w).unwrap_or(&0);
        df >= 2 && df <= df_cut.max(20)
    };
    let is_auto_glue = |w: &str| -> bool {
        let df = *word_df.get(w).unwrap_or(&0);
        df > df_cut.max(20)
    };

    let modern_ys: Vec<Vec<Vec64>> = modern_sents
        .iter()
        .map(|s| convert_clause_hybrid(&word_conv, &char_conv, s))
        .collect();
    let info_weights_for = |toks: &[String]| -> Vec<f64> {
        toks.iter()
            .map(|w| bandpass_rel_weight(*word_df.get(w.as_str()).unwrap_or(&0), n_docs))
            .collect()
    };
    let modern_info: Vec<Vec<f64>> = modern_sents.iter().map(|s| info_weights_for(s)).collect();

    let mut kw_neg_pool: Vec<Vec64> = Vec::new();
    let mut glue_neg_pool: Vec<Vec64> = Vec::new();
    let mut all_neg_pool: Vec<Vec64> = Vec::new();
    for (si, s) in modern_sents.iter().enumerate() {
        for (ti, w) in s.iter().enumerate() {
            all_neg_pool.push(modern_ys[si][ti]);
            if is_auto_keyword(w) {
                kw_neg_pool.push(modern_ys[si][ti]);
            } else if is_auto_glue(w) {
                glue_neg_pool.push(modern_ys[si][ti]);
            }
        }
    }

    // Train Model A (User's Stateful Rotating Keyword + 15% DF-Glue Probe + Unary 8×8 Bridge Op)
    // AND   Model B (BERT-Style Random Masking + Unary 8×8 Bridge Op, NO state carry!)
    let mut model_rot = RotatingMaskBridgeOp64::new(5300);
    let mut model_bert = RotatingMaskBridgeOp64::new(5300);
    let model_untrained = RotatingMaskBridgeOp64::new(5399);

    let mut rng_a = Rng64::new(5301);
    let mut rng_b = Rng64::new(5301);
    let mut order: Vec<usize> = (0..modern_sents.len()).collect();
    let epochs = 3usize;
    let mut glue_probe_steps = 0usize;
    let mut kw_steps = 0usize;

    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng_a.usize_below(i + 1);
            order.swap(i, j);
        }
        let cur_lr = 0.015 / (1.0 + 0.35 * (ep as f64));
        for &si in &order {
            let s = &modern_sents[si];
            let ys = &modern_ys[si];
            let iw = &modern_info[si];
            let kw_all: Vec<usize> = (0..s.len()).filter(|&t| is_auto_keyword(&s[t])).collect();
            let glue_all: Vec<usize> = (0..s.len()).filter(|&t| is_auto_glue(&s[t])).collect();

            // --- Model A: Stateful Rotating Keyword Masking + ~15% DF-Glue Probe + Unary 8×8 Bridge ---
            if kw_all.len() >= 2 {
                let mut kw_pick = kw_all.clone();
                for i in (1..kw_pick.len()).rev() {
                    let j = rng_a.usize_below(i + 1);
                    kw_pick.swap(i, j);
                }
                let mut targets_a: Vec<usize> = kw_pick.into_iter().take(3).collect();
                let mut is_glue_step = vec![false; targets_a.len()];
                // With ~40% sentence probability (~15% of all 3 rotating steps), probe ONE high-DF glue token!
                if !glue_all.is_empty() && !glue_neg_pool.is_empty() && rng_a.uniform() < 0.42 {
                    let g_pos = glue_all[rng_a.usize_below(glue_all.len())];
                    if targets_a.len() == 3 {
                        targets_a[2] = g_pos;
                        is_glue_step[2] = true;
                    } else {
                        targets_a.push(g_pos);
                        is_glue_step.push(true);
                    }
                }

                let mut anchors_a: Vec<Vec<usize>> = Vec::with_capacity(targets_a.len());
                let mut negs_a: Vec<Vec<Vec64>> = Vec::with_capacity(targets_a.len());
                for (step_idx, &m_pos) in targets_a.iter().enumerate() {
                    if is_glue_step[step_idx] {
                        glue_probe_steps += 1;
                        anchors_a.push(Vec::new()); // Glue step sharpens directional grammar slot ONLY!
                        negs_a.push(
                            (0..5)
                                .map(|_| glue_neg_pool[rng_a.usize_below(glue_neg_pool.len())])
                                .collect(),
                        );
                    } else {
                        kw_steps += 1;
                        // Pick up to 2 CLOSE-CLAUSE unmasked content keywords (`|k - m_pos| <= 6` preferred) as unary bridge anchors!
                        let mut cands: Vec<usize> = kw_all
                            .iter()
                            .copied()
                            .filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6)
                            .collect();
                        if cands.is_empty() {
                            cands = kw_all.iter().copied().filter(|&k| k != m_pos).collect();
                            cands.sort_by_key(|&k| k.abs_diff(m_pos));
                        } else {
                            for i in (1..cands.len()).rev() {
                                let j = rng_a.usize_below(i + 1);
                                cands.swap(i, j);
                            }
                        }
                        cands.truncate(2);
                        anchors_a.push(cands);
                        negs_a.push(
                            (0..5)
                                .map(|_| kw_neg_pool[rng_a.usize_below(kw_neg_pool.len())])
                                .collect(),
                        );
                    }
                }
                let (_, ga) = model_rot.rotating_bridge_loss_and_grad(ys, iw, &targets_a, &anchors_a, &negs_a, true);
                model_rot.apply_grad(&ga, cur_lr, 5e-4);
            }

            // --- Model B: BERT-Style Random Masking (NO state carry) + same Unary 8×8 Bridge ---
            let mut rnd_pos: Vec<usize> = (0..s.len()).collect();
            for i in (1..rnd_pos.len()).rev() {
                let j = rng_b.usize_below(i + 1);
                rnd_pos.swap(i, j);
            }
            rnd_pos.truncate(3.min(s.len()));
            let mut anchors_b: Vec<Vec<usize>> = Vec::with_capacity(rnd_pos.len());
            let mut negs_b: Vec<Vec<Vec64>> = Vec::with_capacity(rnd_pos.len());
            for &m_pos in &rnd_pos {
                let mut cands: Vec<usize> = (0..s.len()).filter(|&k| k != m_pos).collect();
                for i in (1..cands.len()).rev() {
                    let j = rng_b.usize_below(i + 1);
                    cands.swap(i, j);
                }
                cands.truncate(2);
                anchors_b.push(cands);
                negs_b.push(
                    (0..5)
                        .map(|_| all_neg_pool[rng_b.usize_below(all_neg_pool.len())])
                        .collect(),
                );
            }
            let (_, gb) = model_bert.rotating_bridge_loss_and_grad(ys, iw, &rnd_pos, &anchors_b, &negs_b, false);
            model_bert.apply_grad(&gb, cur_lr, 5e-4);
        }
    }

    let ck_a = model_rot.checksum();
    let ck_b = model_bert.checksum();
    let p1_s = t_p1.elapsed().as_secs_f64();
    let glue_pct = 100.0 * (glue_probe_steps as f64) / ((kw_steps + glue_probe_steps).max(1) as f64);

    println!(
        "  [Phase 1 完成] 现代干净句={}句(剔除史记/古人={}) | 词表={}词+{}字(0-bit冻结={}) | 胶水探针占比={:.1}% | 耗时={:.2}s",
        modern_sents.len(),
        purged_hist,
        word_conv.vocab_size(),
        char_conv.vocab_size(),
        word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit(),
        glue_pct,
        p1_s
    );

    // ========================================================================
    // PHASE 2 · RK-1A (100% Blind Auto-Extracted Edges) & RK-1B (Queried `(subj, obj)` Bridge)
    //   ZERO `<MASK>`, ZERO shared entity names!
    // ========================================================================
    let bal_facts: Vec<&FactSent> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK").collect();

    struct BridgeSentAnalysis {
        auto_bridges: Vec<(usize, usize, Vec64, Vec64)>, // Top-2 blind `(u < v)` bridges `(fwd, rev)` — ZERO entity hints!
        queried_bridge: Option<Vec64>,                   // Exact queried `r(subj -> obj | S)` bridge!
    }

    let idf_of = |w: &str| -> f64 {
        let df = *word_df.get(w).unwrap_or(&0) as f64;
        ((n_docs as f64 + 1.0) / (df + 1.0)).ln()
    };

    let analyze_bridges = |m: &RotatingMaskBridgeOp64, facts: &[&FactSent]| -> Vec<BridgeSentAnalysis> {
        facts
            .iter()
            .map(|f| {
                let ys = convert_clause_hybrid(&word_conv, &char_conv, &f.toks);
                let iw = info_weights_for(&f.toks);
                let (hs, a_mat) = m.analyze_unmasked(&ys);
                let n = f.toks.len();

                // 100% Unsupervised Endpoint-vs-Bridge Law (ZERO entity/POS lists!):
                // - Compute each token's sparse QK bridge-betweenness `betw[k]` (predicates sit IN THE MIDDLE!).
                // - Entities carry high surprise (`idf`), bridges carry known reusable predicates (`df >= 2`) + QK `w_k`.
                let mut betw = vec![0.0f64; n];
                for u in 0..n {
                    for v in (u + 1)..n {
                        if v - u > 10 { continue; }
                        for k in 0..n {
                            if k == u || k == v { continue; }
                            let s1 = 0.5 * (a_mat[u * n + k] + a_mat[k * n + u]);
                            let s2 = 0.5 * (a_mat[v * n + k] + a_mat[k * n + v]);
                            let zw = ((s1 * s2 + EPS_BR).sqrt() - SQRT_EPS_BR) - m.tau_br;
                            if zw > 0.0 {
                                betw[k] += zw * zw;
                            }
                        }
                    }
                }

                let content_idx: Vec<usize> = (0..n).filter(|&t| !is_auto_glue(&f.toks[t])).collect();
                let mut pair_scores: Vec<(usize, usize, f64)> = Vec::new();
                for a_i in 0..content_idx.len() {
                    for b_i in (a_i + 1)..content_idx.len() {
                        let u = content_idx[a_i];
                        let v = content_idx[b_i];
                        // Must have at least 1 token between `u` and `v` (prevents splitting 1 compound name like `商+纣王`!)
                        if v - u < 2 || v - u > 8 { continue; }
                        let mut between_bridge = 0.0f64;
                        let mut non_glue_between = 0.0f64;
                        for k in (u + 1)..v {
                            let s1 = 0.5 * (a_mat[u * n + k] + a_mat[k * n + u]);
                            let s2 = 0.5 * (a_mat[v * n + k] + a_mat[k * n + v]);
                            let wk = ((s1 * s2 + EPS_BR).sqrt() - SQRT_EPS_BR) - m.tau_br;
                            if wk > 0.0 {
                                let df_k = *word_df.get(f.toks[k].as_str()).unwrap_or(&0);
                                let reusable = if df_k >= 2 { 1.0 } else { 0.15 };
                                between_bridge += wk * reusable;
                                if !is_auto_glue(&f.toks[k]) && df_k >= 2 {
                                    non_glue_between += wk;
                                }
                            }
                        }
                        if between_bridge <= 1e-6 { continue; }
                        let end_rarity = idf_of(&f.toks[u]) + idf_of(&f.toks[v]);
                        let hub_pen = 1.0 + 0.5 * (betw[u] + betw[v]);
                        let sc = end_rarity * (between_bridge + 2.0 * non_glue_between) / hub_pen;
                        pair_scores.push((u, v, sc));
                    }
                }
                pair_scores.sort_by(|x, y| y.2.partial_cmp(&x.2).unwrap());
                // Pick up to 3 DIVERSE clause-spanning edges (avoiding overlapping endpoint duplicates!)
                let mut picked: Vec<(usize, usize)> = Vec::new();
                for (u, v, _) in pair_scores {
                    if picked.len() >= 3 { break; }
                    if picked.iter().any(|&(pu, pv)| pu == u && pv == v) { continue; }
                    // Allow different clauses; avoid picking two nearly identical spans sharing both interior/endpoints
                    if picked.iter().any(|&(pu, pv)| (pu == u || pv == v) && (pu.abs_diff(u) + pv.abs_diff(v) <= 1)) {
                        continue;
                    }
                    picked.push((u, v));
                }
                let auto_bridges: Vec<(usize, usize, Vec64, Vec64)> = picked
                    .into_iter()
                    .map(|(u, v)| {
                        let fwd = m.bridge_op_unmasked(&ys, &hs, &a_mat, &iw, u, v);
                        let rev = m.bridge_op_unmasked(&ys, &hs, &a_mat, &iw, v, u);
                        (u, v, fwd, rev)
                    })
                    .collect();

                // Exact queried `(subj -> obj)` bridge (disentangles multi-relation sentences!)
                let queried_bridge = match (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) {
                    (Some(sp), Some(op)) if sp != op => {
                        Some(m.bridge_op_unmasked(&ys, &hs, &a_mat, &iw, sp, op))
                    }
                    _ => None,
                };

                BridgeSentAnalysis { auto_bridges, queried_bridge }
            })
            .collect()
    };

    fn peak_auto_bridge_sim(a: &BridgeSentAnalysis, b: &BridgeSentAnalysis) -> f64 {
        if a.auto_bridges.is_empty() || b.auto_bridges.is_empty() {
            return -1.0;
        }
        let mut best = -1.0f64;
        for (_, _, fa, _) in &a.auto_bridges {
            for (_, _, fb, rb) in &b.auto_bridges {
                // Compare both `u<v` and `v<u` orientations (handles `A的儿子B` vs `B是A的儿子` cleanly!)
                best = best.max(cos64(fa, fb)).max(cos64(fa, rb));
            }
        }
        best
    }

    let ana_rot = analyze_bridges(&model_rot, &bal_facts);
    let ana_bert = analyze_bridges(&model_bert, &bal_facts);
    let ana_un = analyze_bridges(&model_untrained, &bal_facts);

    let (mut r1a_tot, mut r1a_rand, mut r1a_bow, mut r1a_un, mut r1a_bert, mut r1a_rot) =
        (0usize, 0.0f64, 0usize, 0usize, 0usize, 0usize);
    let (mut r1b_tot, mut r1b_rand, mut r1b_bow, mut r1b_un, mut r1b_bert, mut r1b_rot) =
        (0usize, 0.0f64, 0usize, 0usize, 0usize, 0usize);
    let mut r1a_show: Vec<(f64, String, String, String, String, &'static str)> = Vec::new();
    let mut r1b_show: Vec<(f64, String, String, String, String, &'static str)> = Vec::new();

    for i in 0..bal_facts.len() {
        let fi = bal_facts[i];
        let peers: Vec<usize> = (0..bal_facts.len())
            .filter(|&j| {
                j != i
                    && bal_facts[j].subj != fi.subj
                    && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj
                    && bal_facts[j].obj != fi.obj
            })
            .collect();
        let same = peers.iter().filter(|&&j| bal_facts[j].fam == fi.fam).count();
        if peers.is_empty() || same == 0 { continue; }

        // RK-1A (100% Blind Auto-Extracted Edges)
        r1a_tot += 1;
        r1a_rand += (same as f64) / (peers.len() as f64);
        let b_bow = *peers.iter().max_by(|&&a, &&b| bow_clause_sim(&fi.toks, &bal_facts[a].toks).partial_cmp(&bow_clause_sim(&fi.toks, &bal_facts[b].toks)).unwrap()).unwrap();
        let b_un = *peers.iter().max_by(|&&a, &&b| peak_auto_bridge_sim(&ana_un[i], &ana_un[a]).partial_cmp(&peak_auto_bridge_sim(&ana_un[i], &ana_un[b])).unwrap()).unwrap();
        let b_bert = *peers.iter().max_by(|&&a, &&b| peak_auto_bridge_sim(&ana_bert[i], &ana_bert[a]).partial_cmp(&peak_auto_bridge_sim(&ana_bert[i], &ana_bert[b])).unwrap()).unwrap();
        let b_rot = *peers.iter().max_by(|&&a, &&b| peak_auto_bridge_sim(&ana_rot[i], &ana_rot[a]).partial_cmp(&peak_auto_bridge_sim(&ana_rot[i], &ana_rot[b])).unwrap()).unwrap();
        if bal_facts[b_bow].fam == fi.fam { r1a_bow += 1; }
        if bal_facts[b_un].fam == fi.fam { r1a_un += 1; }
        if bal_facts[b_bert].fam == fi.fam { r1a_bert += 1; }
        if bal_facts[b_rot].fam == fi.fam {
            r1a_rot += 1;
            if r1a_show.len() < 4 && !ana_rot[i].auto_bridges.is_empty() && !ana_rot[b_rot].auto_bridges.is_empty() {
                let (u1, v1, _, _) = ana_rot[i].auto_bridges[0];
                let (u2, v2, _, _) = ana_rot[b_rot].auto_bridges[0];
                r1a_show.push((
                    peak_auto_bridge_sim(&ana_rot[i], &ana_rot[b_rot]),
                    format!("{}↔{}", fi.toks[u1], fi.toks[v1]),
                    fi.raw.clone(),
                    format!("{}↔{}", bal_facts[b_rot].toks[u2], bal_facts[b_rot].toks[v2]),
                    bal_facts[b_rot].raw.clone(),
                    fi.fam,
                ));
            }
        }

        // RK-1B (Queried `(subj, obj)` Contextual Bridge `r(subj -> obj | S)`)
        if let Some(ri) = ana_rot[i].queried_bridge {
            let q_peers: Vec<usize> = peers.iter().copied().filter(|&j| ana_rot[j].queried_bridge.is_some()).collect();
            let q_same = q_peers.iter().filter(|&&j| bal_facts[j].fam == fi.fam).count();
            if !q_peers.is_empty() && q_same > 0 {
                r1b_tot += 1;
                r1b_rand += (q_same as f64) / (q_peers.len() as f64);
                let qb_bow = *q_peers.iter().max_by(|&&a, &&b| bow_clause_sim(&fi.toks, &bal_facts[a].toks).partial_cmp(&bow_clause_sim(&fi.toks, &bal_facts[b].toks)).unwrap()).unwrap();
                let qb_un = *q_peers.iter().max_by(|&&a, &&b| cos64(&ana_un[i].queried_bridge.unwrap(), &ana_un[a].queried_bridge.unwrap()).partial_cmp(&cos64(&ana_un[i].queried_bridge.unwrap(), &ana_un[b].queried_bridge.unwrap())).unwrap()).unwrap();
                let qb_bert = *q_peers.iter().max_by(|&&a, &&b| cos64(&ana_bert[i].queried_bridge.unwrap(), &ana_bert[a].queried_bridge.unwrap()).partial_cmp(&cos64(&ana_bert[i].queried_bridge.unwrap(), &ana_bert[b].queried_bridge.unwrap())).unwrap()).unwrap();
                let qb_rot = *q_peers.iter().max_by(|&&a, &&b| cos64(&ri, &ana_rot[a].queried_bridge.unwrap()).partial_cmp(&cos64(&ri, &ana_rot[b].queried_bridge.unwrap())).unwrap()).unwrap();
                if bal_facts[qb_bow].fam == fi.fam { r1b_bow += 1; }
                if bal_facts[qb_un].fam == fi.fam { r1b_un += 1; }
                if bal_facts[qb_bert].fam == fi.fam { r1b_bert += 1; }
                if bal_facts[qb_rot].fam == fi.fam {
                    r1b_rot += 1;
                    if r1b_show.len() < 6 {
                        let sim = cos64(&ri, &ana_rot[qb_rot].queried_bridge.unwrap());
                        r1b_show.push((
                            sim,
                            format!("{}→{}", fi.subj, fi.obj),
                            fi.raw.clone(),
                            format!("{}→{}", bal_facts[qb_rot].subj, bal_facts[qb_rot].obj),
                            bal_facts[qb_rot].raw.clone(),
                            fi.fam,
                        ));
                    }
                }
            }
        }
    }

    // ========================================================================
    // PHASE 2 · RK-2: Entity-Pair QK Bridge Audit (ZERO `<MASK>`)
    // ========================================================================
    let eval_qk_bridge = |m: &RotatingMaskBridgeOp64| -> (f64, usize, Vec<(String, String, String, String)>) {
        let mut beat_cnt = 0usize;
        let mut tot_cnt = 0usize;
        let mut examples = Vec::new();
        for f in &all_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else { continue };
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
    let (br_bert, _, _) = eval_qk_bridge(&model_bert);
    let (br_rot, _, br_exs) = eval_qk_bridge(&model_rot);

    // ========================================================================
    // PHASE 2 · RK-3: Zero-Shot Missing-Keyword 4-Way Inference (Slot + Unary `8×8` Bridge Equation!)
    // ========================================================================
    let shiji_eval_ys: Vec<Vec<Vec64>> = shiji_eval_sents
        .iter()
        .map(|s| convert_clause_hybrid(&word_conv, &char_conv, s))
        .collect();
    let mut erng = Rng64::new(5401);
    let (mut k3_tot, mut k3_un, mut k3_bert, mut k3_rot_slot, mut k3_rot_eq, mut k3_rot_joint) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut rk3_export: Vec<Value> = Vec::new();
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        let kws: Vec<usize> = (0..s.len())
            .filter(|&t| word_conv.token_id(&s[t]).is_some() && is_auto_keyword(&s[t]))
            .collect();
        if kws.len() < 2 { continue; }
        let pick_i = erng.usize_below(kws.len());
        let m_pos = kws[pick_i];
        let other_kws: Vec<usize> = kws.iter().copied().filter(|&k| k != m_pos).collect();
        let anchor_i = Some(other_kws[erng.usize_below(other_kws.len())]);
        let gold_y = shiji_eval_ys[si][m_pos];
        let mut cands = vec![gold_y];
        let mut cand_words = vec![s[m_pos].clone()];
        while cands.len() < 4 {
            let osi = erng.usize_below(shiji_eval_sents.len());
            if osi == si { continue; }
            let ot = erng.usize_below(shiji_eval_sents[osi].len());
            if shiji_eval_sents[osi][ot] != s[m_pos] && is_auto_keyword(&shiji_eval_sents[osi][ot]) {
                cands.push(shiji_eval_ys[osi][ot]);
                cand_words.push(shiji_eval_sents[osi][ot].clone());
            }
        }
        rk3_export.push(serde_json::json!({
            "toks": s,
            "m_pos": m_pos,
            "candidates": cand_words,
        }));
        let best_idx = |v: &Vec64| -> usize {
            (0..4).max_by(|&a, &b| cos64(v, &cands[a]).partial_cmp(&cos64(v, &cands[b])).unwrap()).unwrap()
        };
        let iw = info_weights_for(s);
        let (un_s, _) = model_untrained.predict_slot_and_bridge(&shiji_eval_ys[si], &iw, m_pos, anchor_i);
        let (bt_s, _) = model_bert.predict_slot_and_bridge(&shiji_eval_ys[si], &iw, m_pos, anchor_i);
        let (rt_s, rt_eq) = model_rot.predict_slot_and_bridge(&shiji_eval_ys[si], &iw, m_pos, anchor_i);
        let joint_pick = (0..4)
            .max_by(|&a, &b| {
                let sa = cos64(&rt_s, &cands[a]) + cos64(&rt_eq, &cands[a]);
                let sb = cos64(&rt_s, &cands[b]) + cos64(&rt_eq, &cands[b]);
                sa.partial_cmp(&sb).unwrap()
            })
            .unwrap();
        k3_tot += 1;
        if best_idx(&un_s) == 0 { k3_un += 1; }
        if best_idx(&bt_s) == 0 { k3_bert += 1; }
        if best_idx(&rt_s) == 0 { k3_rot_slot += 1; }
        if best_idx(&rt_eq) == 0 { k3_rot_eq += 1; }
        if joint_pick == 0 { k3_rot_joint += 1; }
    }

    // ========================================================================
    // PHASE 2 · RK-4: User's `{a,b,c,d}` vs `{a,b,c,e}` Whole-Group Minimal-Pair Audit!
    //   ZERO `<MASK>`, `0-bit` Frozen Modern Model!
    //   Tests: Does `cos(SameRel / ZeroSharedEntities) > cos(SameEntities / 1-Word-Swap-or-Flip)`?!
    // ========================================================================
    struct GroupSwapTriplet {
        name: &'static str,
        a_sent: &'static str, a_s: &'static str, a_o: &'static str,
        b_sent: &'static str, b_s: &'static str, b_o: &'static str, // Same relation, ZERO shared entities!
        c_sent: &'static str, c_s: &'static str, c_o: &'static str, // SAME entities, 1 group word `d -> e` or direction flip!
    }
    let triplets = [
        GroupSwapTriplet {
            name: "1. 亲属 vs 加否定(不/不是)",
            a_sent: "周武王是西伯昌的儿子", a_s: "周武王", a_o: "西伯昌",
            b_sent: "顷襄王是楚怀王的长子", b_s: "顷襄王", b_o: "楚怀王",
            c_sent: "周武王不是西伯昌的儿子", c_s: "周武王", c_o: "西伯昌",
        },
        GroupSwapTriplet {
            name: "2. 亲属 vs 换词(儿子→仇敌)",
            a_sent: "周武王是西伯昌的儿子", a_s: "周武王", a_o: "西伯昌",
            b_sent: "汉文帝是刘邦的儿子", b_s: "汉文帝", b_o: "刘邦",
            c_sent: "周武王是西伯昌的仇敌", c_s: "周武王", c_o: "西伯昌",
        },
        GroupSwapTriplet {
            name: "3. 100%同字袋主宾方向翻转",
            a_sent: "周武王是西伯昌的儿子", a_s: "周武王", a_o: "西伯昌",
            b_sent: "扶苏是嬴政的长子", b_s: "扶苏", b_o: "嬴政",
            c_sent: "西伯昌是周武王的儿子", c_s: "周武王", c_o: "西伯昌",
        },
        GroupSwapTriplet {
            name: "4. 封官 vs 罢免(任命→罢免)",
            a_sent: "刘邦任命韩信为大将军", a_s: "刘邦", a_o: "韩信",
            b_sent: "齐桓公任命管仲为相国", b_s: "齐桓公", b_o: "管仲",
            c_sent: "刘邦罢免韩信的大将军", c_s: "刘邦", c_o: "韩信",
        },
        GroupSwapTriplet {
            name: "5. 主动 vs 被动(加一词'被'翻转)",
            a_sent: "韩信在潍水击败龙且", a_s: "韩信", a_o: "龙且",
            b_sent: "卫青在漠北击败单于", b_s: "卫青", b_o: "单于",
            c_sent: "韩信在潍水被龙且击败", c_s: "韩信", c_o: "龙且",
        },
        GroupSwapTriplet {
            name: "6. 籍贯出身 vs 离开逃亡",
            a_sent: "李斯是楚国上蔡人", a_s: "李斯", a_o: "楚国",
            b_sent: "张良是韩国贵族人", b_s: "张良", b_o: "韩国",
            c_sent: "李斯离开楚国去秦国", c_s: "李斯", c_o: "楚国",
        },
        GroupSwapTriplet {
            name: "7. 兄弟手足 vs 讨伐敌对",
            a_sent: "周公旦是周武王的弟弟", a_s: "周公旦", a_o: "周武王",
            b_sent: "管叔鲜是周公旦的哥哥", b_s: "管叔鲜", b_o: "周公旦",
            c_sent: "周公旦起兵讨伐周武王", c_s: "周公旦", c_o: "周武王",
        },
        GroupSwapTriplet {
            name: "8. 别名又叫 vs 下令杀死",
            a_sent: "项羽又叫项籍", a_s: "项羽", a_o: "项籍",
            b_sent: "刘邦又名刘季", b_s: "刘邦", b_o: "刘季",
            c_sent: "项羽下令杀死项籍", c_s: "项羽", c_o: "项籍",
        },
    ];

    let get_bridge = |m: &RotatingMaskBridgeOp64, sent: &str, s_ent: &str, o_ent: &str| -> (Vec<String>, Vec64) {
        let toks = seg_zh(&jb, sent);
        let ys = convert_clause_hybrid(&word_conv, &char_conv, &toks);
        let iw = info_weights_for(&toks);
        let (hs, a_mat) = m.analyze_unmasked(&ys);
        let sp = find_entity_pos(&toks, s_ent).unwrap_or(0);
        let op = find_entity_pos(&toks, o_ent).unwrap_or(toks.len().saturating_sub(1));
        let r = m.bridge_op_unmasked(&ys, &hs, &a_mat, &iw, sp, op);
        (toks, r)
    };

    let (mut r4_bow, mut r4_un, mut r4_bert, mut r4_rot) = (0usize, 0usize, 0usize, 0usize);
    let mut r4_lines = Vec::new();
    for tr in &triplets {
        let (ta, ra_rot) = get_bridge(&model_rot, tr.a_sent, tr.a_s, tr.a_o);
        let (tb, rb_rot) = get_bridge(&model_rot, tr.b_sent, tr.b_s, tr.b_o);
        let (tc, rc_rot) = get_bridge(&model_rot, tr.c_sent, tr.c_s, tr.c_o);

        let (_, ra_bt) = get_bridge(&model_bert, tr.a_sent, tr.a_s, tr.a_o);
        let (_, rb_bt) = get_bridge(&model_bert, tr.b_sent, tr.b_s, tr.b_o);
        let (_, rc_bt) = get_bridge(&model_bert, tr.c_sent, tr.c_s, tr.c_o);

        let (_, ra_un) = get_bridge(&model_untrained, tr.a_sent, tr.a_s, tr.a_o);
        let (_, rb_un) = get_bridge(&model_untrained, tr.b_sent, tr.b_s, tr.b_o);
        let (_, rc_un) = get_bridge(&model_untrained, tr.c_sent, tr.c_s, tr.c_o);

        let bow_ab = bow_clause_sim(&ta, &tb);
        let bow_ac = bow_clause_sim(&ta, &tc);
        if bow_ab > bow_ac { r4_bow += 1; }
        if cos64(&ra_un, &rb_un) > cos64(&ra_un, &rc_un) { r4_un += 1; }
        if cos64(&ra_bt, &rb_bt) > cos64(&ra_bt, &rc_bt) { r4_bert += 1; }
        let rot_ab = cos64(&ra_rot, &rb_rot);
        let rot_ac = cos64(&ra_rot, &rc_rot);
        let pass = rot_ab > rot_ac;
        if pass { r4_rot += 1; }
        r4_lines.push(format!(
            "    [{}] {} | 轮遮桥: 同关系换实体={:.3} vs 同实体换词e={:.3} (Δ={:+.3}) | BoW={:.2} vs {:.2}",
            if pass { "PASS" } else { "MISS" },
            tr.name,
            rot_ab,
            rot_ac,
            rot_ab - rot_ac,
            bow_ab,
            bow_ac
        ));
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  ==================== [硬碰硬实测结果 · 0-bit冻结现代模型 → 陌生《史记》] ====================");
    println!("  [RK-1A 100%盲抽成对边 5类关系聚类 ({}句, 零实体提示/零<MASK>, 随机={:.1}%)]", r1a_tot, 100.0 * r1a_rand / (r1a_tot.max(1) as f64));
    println!("    BoW={:.1}% | 未训随机桥={:.1}% | BERT随机+8×8桥={:.1}% | ★关键词轮遮(+胶水)+8×8桥={:.1}% (tau_br={:.3})",
        pct(r1a_bow, r1a_tot), pct(r1a_un, r1a_tot), pct(r1a_bert, r1a_tot), pct(r1a_rot, r1a_tot), model_rot.tau_br);
    for (sim, p1, s1, p2, s2, fam) in &r1a_show {
        println!("    · 盲抽同桥 [{}] (cos={:.3}): 盲选({}) ↔ 盲选({})", fam, sim, p1, p2);
        println!("      `{}` ↔ `{}`", s1.chars().take(28).collect::<String>(), s2.chars().take(28).collect::<String>());
    }

    println!("\n  [RK-1B 给定问对(主→宾)定向读桥 r(主→宾|S) 5类聚类 ({}句, 零<MASK>, 严禁同名, 随机={:.1}%)]", r1b_tot, 100.0 * r1b_rand / (r1b_tot.max(1) as f64));
    println!("    BoW={:.1}% | 未训随机桥={:.1}% | BERT随机+8×8桥={:.1}% | ★关键词轮遮(+胶水)+8×8桥={:.1}%",
        pct(r1b_bow, r1b_tot), pct(r1b_un, r1b_tot), pct(r1b_bert, r1b_tot), pct(r1b_rot, r1b_tot));
    for (sim, p1, s1, p2, s2, fam) in &r1b_show {
        println!("    · 跨实体同桥 [{}] (cos={:.3}): ({}) ↔ ({})", fam, sim, p1, p2);
        println!("      `{}` ↔ `{}`", s1.chars().take(28).collect::<String>(), s2.chars().take(28).collect::<String>());
    }

    println!("\n  [RK-2 陌生《史记》句内真关系连线审计 ({}句无<MASK>: 真(主,宾)QK连线 > 句内均线率)]", br_n);
    println!("    未训练随机QK={:.1}% | BERT随机+桥={:.1}% | ★关键词轮遮(+胶水)+桥={:.1}%", br_un, br_bert, br_rot);
    for (s, mid, o, raw) in &br_exs {
        println!("    · QK自动架桥: `{}` ──[{}]──▶ `{}`  (原句:`{}…`)", s, mid, o, raw);
    }

    println!("\n  [RK-3 陌生《史记》零样本缺关键词4选1反推 ({}句, 随机=25.0%)]", k3_tot);
    println!("    未训={:.1}% | BERT槽={:.1}% | ★轮遮槽={:.1}% | ★8×8一元桥方程单独={:.1}% | ★槽+桥联合={:.1}%",
        pct(k3_un, k3_tot), pct(k3_bert, k3_tot), pct(k3_rot_slot, k3_tot), pct(k3_rot_eq, k3_tot), pct(k3_rot_joint, k3_tot));

    println!("\n  [RK-4 整组换一词变桥测试 {{a,b,c,d}} vs {{a,b,c,e}} (8组极小对, 零<MASK>, 零规则)]");
    println!("    BoW={}/8 | 未训随机桥={}/8 | BERT随机+8×8桥={}/8 | ★关键词轮遮(+胶水)+8×8桥={}/8",
        r4_bow, r4_un, r4_bert, r4_rot);
    for ln in &r4_lines {
        println!("{}", ln);
    }

    // Export BIT-EXACT shared benchmark JSON to scratch dir if env var `EXPORT_FAIR_BENCH_JSON` is set!
    if let Ok(out_path) = std::env::var("EXPORT_FAIR_BENCH_JSON") {
        let modern_texts: Vec<String> = modern_sents.iter().map(|s| s.join("")).collect();
        let fact_to_json = |f: &FactSent| {
            serde_json::json!({
                "raw": f.raw,
                "toks": f.toks,
                "subj": f.subj,
                "obj": f.obj,
                "fam": f.fam,
            })
        };
        let rk1_json: Vec<Value> = bal_facts.iter().map(|f| fact_to_json(f)).collect();
        let rk2_json: Vec<Value> = all_facts.iter().map(|f| fact_to_json(f)).collect();
        let rk4_json: Vec<Value> = triplets
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.name,
                    "a_sent": t.a_sent, "a_s": t.a_s, "a_o": t.a_o,
                    "b_sent": t.b_sent, "b_s": t.b_s, "b_o": t.b_o,
                    "c_sent": t.c_sent, "c_s": t.c_s, "c_o": t.c_o,
                })
            })
            .collect();
        let df_json: serde_json::Map<String, Value> = word_df
            .iter()
            .map(|(k, v)| (k.clone(), Value::from(*v as u64)))
            .collect();
        let payload = serde_json::json!({
            "n_docs": n_docs,
            "df_cut": df_cut.max(20),
            "modern_train_texts": modern_texts,
            "word_df": df_json,
            "rk1_bal_facts": rk1_json,
            "rk2_all_facts": rk2_json,
            "rk3_cloze": rk3_export,
            "rk4_triplets": rk4_json,
        });
        if let Some(parent) = std::path::Path::new(&out_path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&out_path, serde_json::to_string(&payload).unwrap()).expect("write fair bench json");
        println!("  [已导出比特级同题基准JSON] -> {}", out_path);
    }

    assert!(word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit());
    assert_eq!(model_rot.checksum(), ck_a, "Model A MUST remain 0-bit frozen!");
    assert_eq!(model_bert.checksum(), ck_b, "Model B MUST remain 0-bit frozen!");
    println!("\n  [总耗时: {:.2}s 纯CPU | 0-bit冻结全程校验=PASS]", t_all.elapsed().as_secs_f64());

    // Honest scientific gates: check genuine non-trivial signal across bridging, inference, & minimal pairs
    assert!(
        pct(k3_rot_joint, k3_tot) > pct(k3_un, k3_tot) + 15.0,
        "Zero-shot Shiji inference ({:.1}%) must strongly beat untrained ({:.1}%)!",
        pct(k3_rot_joint, k3_tot), pct(k3_un, k3_tot)
    );
    assert!(
        br_rot > br_un + 12.0,
        "Unmasked QK entity bridging ({:.1}%) must strongly beat untrained ({:.1}%)!",
        br_rot, br_un
    );
    assert!(
        r4_rot >= 6 && r4_rot > r4_bow + 3,
        "Whole-group swap audit ({}/8) must crush BoW ({}/8)!",
        r4_rot, r4_bow
    );
}
