//! Isolated Research Experiment: **Upgraded General Foundation ("通用基本功三板斧") → `0-bit` Freeze → Zero-Shot Unfamiliar `《史记》`!**
//!
//! Directly attacks the TWO root bottlenecks exposed by our Cold-Water X-Ray (`exp_zeroshot_unfamiliar_shiji_generalization.rs`):
//!   1. **Topic-Bag Shortcut & `50.5%` Time Arrow** → Fixed via **In-Paragraph Hard Negatives + Direct `8×8` Order-Flip Contrast (`A→B` vs `B→A` inside the EXACT same paragraph!)**, where topic is 100% identical so topic-bag cheating is mathematically impossible!
//!   2. **Long-Sentence Dilution (`ZS-3 35.1% < BoW 62.2%`)** → Fixed via **Fractal Sparse `ReLU²` Token Backbone Gate (`alpha_t`) inside `SparseBackboneComp64`** + **Self-Supervised Rare-Token-Dropout Relational Alignment** (purely using corpus doc-frequency `df(w)` on modern Chinese — ZERO NER, ZERO keyword lists, ZERO relation labels!), forcing `alpha_t` to spotlight universal relational predicates (`儿子/父亲/任命/担任/出生/又叫/因为/但是/后来`) while muting proper nouns & background fluff!
//!   3. **Hybrid Word + Char-Fallback `x → y` Conversion** → Keeps multi-char Chinese predicates intact while eliminating OOV blind holes on unfamiliar `《史记》` vocabulary!
//!
//! Strict Anti-Cheating & Zero-Shot Guarantee:
//!   - **Phase 1**: Trained STRICTLY on modern clean Chinese (`CMRC2018 + C3 + WikiHow`, purged of ALL `《史记》` 10-char overlaps AND any mention of `史记/司马迁/刘邦/项羽/韩信/秦始皇/周亚夫/商鞅/勾践/李斯/萧何/张良/吕雉`!).
//!   - **0-bit Freeze**: Both `word_conv`, `char_conv`, and `UniversalNarrativeBrainV2` are checksum-frozen before Phase 2; ZERO gradient updates occur on `《史记》`!
//!   - **Test 1**: Exact analytical BPTT finite-difference gradient check (`< 1e-7`) across ALL 3 objectives (Sparse Token Gate + `8×8` Order-Flip + Entity-Dropout Backbone Alignment)!
//!   - **Test 2**: Head-to-head Zero-Shot evaluation on the EXACT SAME unfamiliar `《史记》` (`ZS-1`, `ZS-2`, Balanced `ZS-3`, and Wild `ZS-4 想("刘邦")`)!

use hermitcrab_rs::v2::math64::{
    checksum_f64_slice, cos64, dot64, mat8_at_mul, mat8_lie_op, mat8_mul, mat8_mul_bt,
    mat8_to_vec64, matvec64_unit, normalize64, smooth_unit64, smooth_unit64_bwd, soft_cap64,
    soft_cap64_bwd, vec64_to_mat8, Mat8, Rng64, Vec64, D, S,
};
use hermitcrab_rs::v2::outer_blocks::DEFAULT_EVENT_CAP;
use hermitcrab_rs::v2::{Hippocampus, WholeSentenceConverter};
use jieba_rs::Jieba;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const H_TOK: usize = 8; // Compact fractal sparse ReLU² token backbone gate width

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

fn is_clean_chinese_line(s: &str) -> bool {
    let t = s.trim();
    let total = t.chars().count();
    if !(12..=180).contains(&total) {
        return false;
    }
    let zh = t.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).count();
    let ascii_alpha = t.chars().filter(|c| c.is_ascii_alphabetic()).count();
    if ascii_alpha > 4 || zh * 10 < total * 6 {
        return false;
    }
    !t.contains("画像砖") && !t.contains("图录") && !t.contains("瓷俑") && !t.contains("青铜")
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

fn mentions_forbidden_shiji_anchor(text: &str) -> bool {
    const BANNED: &[&str] = &[
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
    ];
    BANNED.iter().any(|k| text.contains(k))
}

fn bow_clause_sim(hist: &[Vec<String>], cand: &[String]) -> f64 {
    let hw: FxHashSet<&str> = hist.iter().flat_map(|c| c.iter().map(|s| s.as_str())).collect();
    let hc: FxHashSet<char> = hist
        .iter()
        .flat_map(|c| c.iter().flat_map(|w| w.chars()))
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect();
    let cc: Vec<char> = cand
        .iter()
        .flat_map(|w| w.chars())
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect();
    if cand.is_empty() || cc.is_empty() {
        return 0.0;
    }
    let wh = cand.iter().filter(|w| hw.contains(w.as_str())).count() as f64 / (cand.len() as f64);
    let ch = cc.iter().filter(|c| hc.contains(c)).count() as f64 / (cc.len() as f64);
    0.5 * wh + 0.5 * ch
}

fn shared_word_count(hist: &[Vec<String>], cand: &[String]) -> usize {
    let hw: FxHashSet<&str> = hist.iter().flat_map(|c| c.iter().map(|s| s.as_str())).collect();
    cand.iter().filter(|w| hw.contains(w.as_str())).count()
}

fn compute_auroc(pos: &[f64], neg: &[f64]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    let total = (pos.len() * neg.len()) as f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / total
}

fn audit_relation_family(rel: &str) -> &'static str {
    match rel {
        "HAS_TITLE" | "TITLE_OF" => "TITLE_LINK(名号/封号)",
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

/// Hybrid Word + Character-Fallback `x → y` Conversion (0% OOV blindfold while keeping multi-char predicates sharp!).
/// Known modern words use `word_conv` directly; OOV words blend `word_conv`'s contextual role inference
/// with `char_conv`'s sub-character composition!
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
            // Compose unseen word from its known Chinese characters via `char_conv` + word-context OOV role!
            let chs = to_zh_chars(w);
            let mut ch_acc = [0.0; D];
            let mut hits = 0usize;
            for ch in &chs {
                if let Some(vy) = char_conv.y_of_word(ch) {
                    for i in 0..D {
                        ch_acc[i] += vy[i];
                    }
                    hits += 1;
                }
            }
            if hits > 0 {
                let cu = normalize64(&ch_acc);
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
// SUB-MODULE 1: `SparseBackboneComp64` — EventCompressor64 + Fractal ReLU² Token Gate `alpha_t`!
//   Every token `t` gets an endogenous sparse salience gate `alpha_t in [0, 1)`:
//     - Background/proper-noun fluff -> `alpha_t -> 0` (exact zero dilution!)
//     - Relational predicates & causal connectors -> `alpha_t -> 1` (sharp backbone!)
// ============================================================================
struct SparseClauseCache {
    ys: Vec<Vec64>,
    left: Vec<Vec64>,
    right: Vec<Vec64>,
    pre: Vec<Vec64>,
    act: Vec<Vec64>,
    g_pre: Vec<[f64; H_TOK]>,
    g_act: Vec<[f64; H_TOK]>,
    z_tok: Vec<f64>,
    p_tok: Vec<f64>,
    alpha: Vec<f64>,
    raw_e: Vec64,
    e_vec: Vec64,
    cap_den: f64,
}

struct SparseCompGrad {
    c_self: [[f64; D]; D],
    c_l: [[f64; D]; D],
    c_r: [[f64; D]; D],
    c_b: Vec64,
    g_self: [[f64; D]; H_TOK],
    g_l: [[f64; D]; H_TOK],
    g_r: [[f64; D]; H_TOK],
    g_b: [f64; H_TOK],
    g_out: [f64; H_TOK],
    g_tau: f64,
    g_gamma: f64,
}

impl SparseCompGrad {
    fn zero() -> Self {
        Self {
            c_self: [[0.0; D]; D],
            c_l: [[0.0; D]; D],
            c_r: [[0.0; D]; D],
            c_b: [0.0; D],
            g_self: [[0.0; D]; H_TOK],
            g_l: [[0.0; D]; H_TOK],
            g_r: [[0.0; D]; H_TOK],
            g_b: [0.0; H_TOK],
            g_out: [0.0; H_TOK],
            g_tau: 0.0,
            g_gamma: 0.0,
        }
    }
}

struct SparseBackboneComp64 {
    c_self: [[f64; D]; D],
    c_l: [[f64; D]; D],
    c_r: [[f64; D]; D],
    c_b: Vec64,
    g_self: [[f64; D]; H_TOK],
    g_l: [[f64; D]; H_TOK],
    g_r: [[f64; D]; H_TOK],
    g_b: [f64; H_TOK],
    g_out: [f64; H_TOK],
    g_tau: f64,
    g_gamma: f64,
}

impl SparseBackboneComp64 {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut g_self = [[0.0; D]; H_TOK];
        let mut g_l = [[0.0; D]; H_TOK];
        let mut g_r = [[0.0; D]; H_TOK];
        let mut g_out = [0.0; H_TOK];
        for h in 0..H_TOK {
            for j in 0..D {
                g_self[h][j] = rng.gauss() * 0.25;
                g_l[h][j] = rng.gauss() * 0.12;
                g_r[h][j] = rng.gauss() * 0.12;
            }
            g_out[h] = 0.25 + rng.uniform() * 0.25;
        }
        Self {
            c_self: rng.mat64(0.55),
            c_l: rng.mat64(0.30),
            c_r: rng.mat64(0.30),
            c_b: [0.05; D],
            g_self,
            g_l,
            g_r,
            g_b: [0.35; H_TOK],
            g_out,
            g_tau: -0.25, // Starts gently open, then learns sparse predicate focus!
            g_gamma: 0.45,
        }
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.g_gamma * self.g_gamma + 0.02
    }

    fn compress_clause(&self, ys: &[Vec64]) -> SparseClauseCache {
        let n = ys.len();
        let mut left = vec![[0.0; D]; n];
        let mut right = vec![[0.0; D]; n];
        let mut pref = [0.0; D];
        for t in 0..n {
            left[t] = pref;
            for j in 0..D {
                pref[j] += ys[t][j];
            }
        }
        let mut suff = [0.0; D];
        for t in (0..n).rev() {
            right[t] = suff;
            for j in 0..D {
                suff[j] += ys[t][j];
            }
        }
        let mut pre = Vec::with_capacity(n);
        let mut act = Vec::with_capacity(n);
        let mut g_pre = Vec::with_capacity(n);
        let mut g_act = Vec::with_capacity(n);
        let mut z_tok = Vec::with_capacity(n);
        let mut p_tok = Vec::with_capacity(n);
        let mut alpha = Vec::with_capacity(n);
        let mut raw_e = [0.0; D];
        let gam2 = self.gam2();

        for t in 0..n {
            let mut pr = self.c_b;
            for i in 0..D {
                let mut acc = pr[i];
                for j in 0..D {
                    acc += self.c_self[i][j] * ys[t][j]
                        + self.c_l[i][j] * left[t][j]
                        + self.c_r[i][j] * right[t][j];
                }
                pr[i] = acc;
            }
            let mut ac = [0.0; D];
            for i in 0..D {
                let r = pr[i].max(0.0);
                ac[i] = r * r;
            }

            // Fractal sparse ReLU² token backbone gate
            let mut gp = self.g_b;
            let mut ga = [0.0; H_TOK];
            let mut z = -self.g_tau;
            for h in 0..H_TOK {
                let mut s = gp[h];
                for j in 0..D {
                    s += self.g_self[h][j] * ys[t][j]
                        + self.g_l[h][j] * left[t][j]
                        + self.g_r[h][j] * right[t][j];
                }
                gp[h] = s;
                let r = s.max(0.0);
                ga[h] = r * r;
                z += self.g_out[h] * ga[h];
            }
            let p = z.max(0.0);
            let a = (p * p) / (p * p + gam2);

            for i in 0..D {
                raw_e[i] += a * ac[i];
            }

            pre.push(pr);
            act.push(ac);
            g_pre.push(gp);
            g_act.push(ga);
            z_tok.push(z);
            p_tok.push(p);
            alpha.push(a);
        }

        let (e_vec, cap_den) = soft_cap64(&raw_e, DEFAULT_EVENT_CAP);
        SparseClauseCache {
            ys: ys.to_vec(),
            left,
            right,
            pre,
            act,
            g_pre,
            g_act,
            z_tok,
            p_tok,
            alpha,
            raw_e,
            e_vec,
            cap_den,
        }
    }

    fn backprop_clause(&self, cache: &SparseClauseCache, g_e: &Vec64, extra_d_alpha: Option<&[f64]>, grad: &mut SparseCompGrad) {
        let g_raw = soft_cap64_bwd(&cache.raw_e, cache.cap_den, DEFAULT_EVENT_CAP, g_e);
        let gam2 = self.gam2();
        for t in 0..cache.ys.len() {
            let a = cache.alpha[t];
            let mut da = extra_d_alpha.map(|v| v[t]).unwrap_or(0.0);
            for i in 0..D {
                da += g_raw[i] * cache.act[t][i];
                if a > 0.0 && cache.pre[t][i] > 0.0 {
                    let g_p = g_raw[i] * a * 2.0 * cache.pre[t][i];
                    grad.c_b[i] += g_p;
                    for j in 0..D {
                        grad.c_self[i][j] += g_p * cache.ys[t][j];
                        grad.c_l[i][j] += g_p * cache.left[t][j];
                        grad.c_r[i][j] += g_p * cache.right[t][j];
                    }
                }
            }
            if cache.z_tok[t] > 0.0 && da != 0.0 {
                let p = cache.p_tok[t];
                let den = p * p + gam2;
                let den2 = den * den;
                let dz = da * (2.0 * p * gam2 / den2);
                grad.g_gamma += da * (-2.0 * self.g_gamma * p * p / den2);
                grad.g_tau += -dz;
                for h in 0..H_TOK {
                    grad.g_out[h] += dz * cache.g_act[t][h];
                    if cache.g_pre[t][h] > 0.0 {
                        let dgp = dz * self.g_out[h] * 2.0 * cache.g_pre[t][h];
                        grad.g_b[h] += dgp;
                        for j in 0..D {
                            grad.g_self[h][j] += dgp * cache.ys[t][j];
                            grad.g_l[h][j] += dgp * cache.left[t][j];
                            grad.g_r[h][j] += dgp * cache.right[t][j];
                        }
                    }
                }
            }
        }
    }

    fn apply_grad(&mut self, g: &SparseCompGrad, lr: f64, wd: f64) {
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for i in 0..D {
            self.c_b[i] = self.c_b[i] * keep - lr * clip(g.c_b[i]);
            for j in 0..D {
                self.c_self[i][j] = self.c_self[i][j] * keep - lr * clip(g.c_self[i][j]);
                self.c_l[i][j] = self.c_l[i][j] * keep - lr * clip(g.c_l[i][j]);
                self.c_r[i][j] = self.c_r[i][j] * keep - lr * clip(g.c_r[i][j]);
            }
        }
        for h in 0..H_TOK {
            self.g_b[h] = self.g_b[h] * keep - lr * 1.5 * clip(g.g_b[h]);
            self.g_out[h] = (self.g_out[h] * keep - lr * 1.5 * clip(g.g_out[h])).clamp(-3.0, 5.0);
            for j in 0..D {
                self.g_self[h][j] = self.g_self[h][j] * keep - lr * 1.5 * clip(g.g_self[h][j]);
                self.g_l[h][j] = self.g_l[h][j] * keep - lr * 1.5 * clip(g.g_l[h][j]);
                self.g_r[h][j] = self.g_r[h][j] * keep - lr * 1.5 * clip(g.g_r[h][j]);
            }
        }
        self.g_tau = (self.g_tau - lr * 1.5 * clip(g.g_tau)).clamp(-2.0, 4.0);
        self.g_gamma = (self.g_gamma - lr * 1.5 * clip(g.g_gamma)).clamp(0.10, 1.5);
    }

    fn push_checksum(&self, flat: &mut Vec<f64>) {
        for r in &self.c_self { flat.extend_from_slice(r); }
        for r in &self.c_l { flat.extend_from_slice(r); }
        for r in &self.c_r { flat.extend_from_slice(r); }
        flat.extend_from_slice(&self.c_b);
        for r in &self.g_self { flat.extend_from_slice(r); }
        for r in &self.g_l { flat.extend_from_slice(r); }
        for r in &self.g_r { flat.extend_from_slice(r); }
        flat.extend_from_slice(&self.g_b);
        flat.extend_from_slice(&self.g_out);
        flat.push(self.g_tau);
        flat.push(self.g_gamma);
    }
}

// ============================================================================
// SUB-MODULE 2: `UniversalNarrativeBrainV2`
//   Jointly learns all 3 universal self-supervised basic abilities on modern Chinese:
//     - Obj A: Direct In-Paragraph `8×8` Chronological Order Contrast (`C_t -> C_{t+1}` vs `C_{t+1} -> C_t`)
//     - Obj B: Hard In-Paragraph + Cross-Paragraph Continuation + 1:1 Pure-Relational Detour Gate BPTT
//     - Obj C: Rare-Token-Dropout Relational Backbone Alignment (`W_rel * e_backbone(full) ↔ e_backbone(delex)`)
// ============================================================================
struct UnivGrad {
    comp: SparseCompGrad,
    init_state: Vec64,
    w_fwd: [[f64; D]; D],
    w_step: [[f64; D]; D],
    w_gate: [[f64; D]; D],
    w_rel: [[f64; D]; D],
    g_w: [f64; 3],
    g_tau: f64,
    g_gamma: f64,
}

impl UnivGrad {
    fn zero_box() -> Box<Self> {
        Box::new(Self {
            comp: SparseCompGrad::zero(),
            init_state: [0.0; D],
            w_fwd: [[0.0; D]; D],
            w_step: [[0.0; D]; D],
            w_gate: [[0.0; D]; D],
            w_rel: [[0.0; D]; D],
            g_w: [0.0; 3],
            g_tau: 0.0,
            g_gamma: 0.0,
        })
    }
}

struct UniversalNarrativeBrainV2 {
    comp: SparseBackboneComp64,
    init_state: Vec64,
    w_fwd: [[f64; D]; D],
    w_step: [[f64; D]; D],
    w_gate: [[f64; D]; D],
    w_rel: [[f64; D]; D],
    g_w: [f64; 3],
    g_tau: f64,
    g_gamma: f64,
}

struct RollStepCache {
    cc: SparseClauseCache,
    state_in: Mat8,
    pre_cap: Vec64,
    cap_den: f64,
    e_last_in: Vec64,
    field_in: Vec64,
    raw_qg: Vec64,
    u_qg: Vec64,
    den_qg: f64,
    raw_qs: Vec64,
    u_qs: Vec64,
    den_qs: f64,
    u_field: Vec64,
    den_field: f64,
    u_k: Vec64,
    den_k: f64,
    r_flow: f64,
    r_step: f64,
    r_field: f64,
    z: f64,
    p: f64,
    g: f64,
}

impl UniversalNarrativeBrainV2 {
    fn new(seed: u64) -> Box<Self> {
        let mut rng = Rng64::new(seed);
        let mut init_m = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                init_m[i][j] = if i == j { 0.65 } else { rng.gauss() * 0.04 };
            }
        }
        Box::new(Self {
            comp: SparseBackboneComp64::new(seed + 19),
            init_state: mat8_to_vec64(&init_m),
            w_fwd: rng.mat64(0.80),
            w_step: rng.mat64(0.80),
            w_gate: rng.mat64(0.80),
            w_rel: rng.mat64(0.85),
            g_w: [1.6, 1.4, 1.0],
            g_tau: 0.25,
            g_gamma: 0.45,
        })
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.g_gamma * self.g_gamma + 0.01
    }

    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(8 * D * D);
        self.comp.push_checksum(&mut flat);
        flat.extend_from_slice(&self.init_state);
        for r in &self.w_fwd { flat.extend_from_slice(r); }
        for r in &self.w_step { flat.extend_from_slice(r); }
        for r in &self.w_gate { flat.extend_from_slice(r); }
        for r in &self.w_rel { flat.extend_from_slice(r); }
        flat.extend_from_slice(&self.g_w);
        flat.push(self.g_tau);
        flat.push(self.g_gamma);
        checksum_f64_slice(&flat)
    }

    /// Extract entity-invariant relational backbone vector (`64D` unit vector) + token salience gates `alpha_t`!
    fn relational_backbone_vec(&self, clause_y: &[Vec64]) -> (Vec64, Vec<f64>) {
        let cc = self.comp.compress_clause(clause_y);
        let (_, u_rel, _) = matvec64_unit(&self.w_rel, &cc.e_vec);
        (u_rel, cc.alpha)
    }

    fn roll_relational_gates(&self, hist_y: &[Vec<Vec64>], use_gate: bool) -> (Mat8, Vec<f64>, Vec64) {
        let mut state = vec64_to_mat8(&self.init_state);
        let mut e_last = [0.0; D];
        let mut field = [0.0; D];
        let mut gates = Vec::with_capacity(hist_y.len());
        let gam2 = self.gam2();
        for (k, cy) in hist_y.iter().enumerate() {
            let cc = self.comp.compress_clause(cy);
            let g = if k == 0 || !use_gate {
                1.0
            } else {
                let sv_in = mat8_to_vec64(&state);
                let (_, u_qg, _) = matvec64_unit(&self.w_gate, &sv_in);
                let (_, u_qs, _) = matvec64_unit(&self.w_step, &e_last);
                let (u_f, _) = smooth_unit64(&field);
                let (u_k, _) = smooth_unit64(&cc.e_vec);
                let z = self.g_w[0] * dot64(&u_qg, &u_k)
                    + self.g_w[1] * dot64(&u_qs, &u_k)
                    + self.g_w[2] * dot64(&u_f, &u_k)
                    - self.g_tau;
                let p = z.max(0.0);
                (p * p) / (p * p + gam2)
            };
            let op = mat8_lie_op(&cc.e_vec, g);
            let prod = mat8_mul(&state, &op);
            let (cap_v, _) = soft_cap64(&mat8_to_vec64(&prod), DEFAULT_EVENT_CAP);
            state = vec64_to_mat8(&cap_v);
            if k == 0 {
                e_last = cc.e_vec;
                field = cc.e_vec;
            } else {
                for i in 0..D {
                    e_last[i] = (1.0 - g) * e_last[i] + g * cc.e_vec[i];
                    field[i] += g * cc.e_vec[i];
                }
            }
            gates.push(g);
        }
        (state, gates, e_last)
    }

    fn score_continuation_relational(&self, hist_y: &[Vec<Vec64>], cand_y: &[Vec64], use_gate: bool) -> f64 {
        let (state, _, e_last) = self.roll_relational_gates(hist_y, use_gate);
        let sv = mat8_to_vec64(&state);
        let (_, u_q, _) = matvec64_unit(&self.w_fwd, &sv);
        let (_, u_s, _) = matvec64_unit(&self.w_step, &e_last);
        let cc_c = self.comp.compress_clause(cand_y);
        let (u_c, _) = smooth_unit64(&cc_c.e_vec);
        0.65 * dot64(&u_q, &u_c) + 0.35 * dot64(&u_s, &u_c)
    }

    /// Exact 1-step bidirectional chronological score `score(a -> b)` used by Obj A (`A->B` vs `B->A`)!
    fn pair_order_loss_and_grad(&self, a_y: &[Vec64], b_y: &[Vec64], grad: &mut UnivGrad) -> f64 {
        let cca = self.comp.compress_clause(a_y);
        let ccb = self.comp.compress_clause(b_y);
        let (ua, den_a) = smooth_unit64(&cca.e_vec);
        let (ub, den_b) = smooth_unit64(&ccb.e_vec);

        let init_m = vec64_to_mat8(&self.init_state);
        // Forward: A -> B
        let op_a = mat8_lie_op(&cca.e_vec, 1.0);
        let prod_a = mat8_mul(&init_m, &op_a);
        let pre_a = mat8_to_vec64(&prod_a);
        let (sv_a, cap_a) = soft_cap64(&pre_a, DEFAULT_EVENT_CAP);
        let (raw_qa, u_qa, den_qa) = matvec64_unit(&self.w_fwd, &sv_a);
        let (raw_sa, u_sa, den_sa) = matvec64_unit(&self.w_step, &cca.e_vec);
        let s_fwd = 0.65 * dot64(&u_qa, &ub) + 0.35 * dot64(&u_sa, &ub);

        // Reversed: B -> A
        let op_b = mat8_lie_op(&ccb.e_vec, 1.0);
        let prod_b = mat8_mul(&init_m, &op_b);
        let pre_b = mat8_to_vec64(&prod_b);
        let (sv_b, cap_b) = soft_cap64(&pre_b, DEFAULT_EVENT_CAP);
        let (raw_qb, u_qb, den_qb) = matvec64_unit(&self.w_fwd, &sv_b);
        let (raw_sb, u_sb, den_sb) = matvec64_unit(&self.w_step, &ccb.e_vec);
        let s_rev = 0.65 * dot64(&u_qb, &ua) + 0.35 * dot64(&u_sb, &ua);

        let margin = 0.45;
        let gap = margin - (s_fwd - s_rev);
        if gap <= 0.0 {
            return 0.0;
        }
        let w = 0.70;
        let loss = 0.5 * w * gap * gap;
        let ds_fwd = -w * gap;
        let ds_rev = w * gap;

        let mut ge_a = [0.0; D];
        let mut ge_b = [0.0; D];

        // Backprop s_fwd = 0.65 * dot(u_qa, ub) + 0.35 * dot(u_sa, ub)
        let mut gu_qa = [0.0; D];
        let mut gu_sa = [0.0; D];
        let mut g_ub = [0.0; D];
        for i in 0..D {
            gu_qa[i] = ds_fwd * 0.65 * ub[i];
            gu_sa[i] = ds_fwd * 0.35 * ub[i];
            g_ub[i] = ds_fwd * (0.65 * u_qa[i] + 0.35 * u_sa[i]);
        }
        let geb1 = smooth_unit64_bwd(&ccb.e_vec, den_b, &g_ub);
        for i in 0..D { ge_b[i] += geb1[i]; }

        let g_rqa = smooth_unit64_bwd(&raw_qa, den_qa, &gu_qa);
        let mut g_sva = [0.0; D];
        for i in 0..D {
            let gi = g_rqa[i];
            for j in 0..D {
                grad.w_fwd[i][j] += gi * sv_a[j];
                g_sva[j] += self.w_fwd[i][j] * gi;
            }
        }
        let g_prea = soft_cap64_bwd(&pre_a, cap_a, DEFAULT_EVENT_CAP, &g_sva);
        let g_pa = vec64_to_mat8(&g_prea);
        let g_init_a = mat8_to_vec64(&mat8_mul_bt(&g_pa, &op_a));
        let g_opa = mat8_to_vec64(&mat8_at_mul(&init_m, &g_pa));
        for i in 0..D {
            grad.init_state[i] += g_init_a[i];
            ge_a[i] += 1.25 * g_opa[i];
        }
        let g_rsa = smooth_unit64_bwd(&raw_sa, den_sa, &gu_sa);
        for i in 0..D {
            let gi = g_rsa[i];
            for j in 0..D {
                grad.w_step[i][j] += gi * cca.e_vec[j];
                ge_a[j] += self.w_step[i][j] * gi;
            }
        }

        // Backprop s_rev = 0.65 * dot(u_qb, ua) + 0.35 * dot(u_sb, ua)
        let mut gu_qb = [0.0; D];
        let mut gu_sb = [0.0; D];
        let mut g_ua = [0.0; D];
        for i in 0..D {
            gu_qb[i] = ds_rev * 0.65 * ua[i];
            gu_sb[i] = ds_rev * 0.35 * ua[i];
            g_ua[i] = ds_rev * (0.65 * u_qb[i] + 0.35 * u_sb[i]);
        }
        let gea1 = smooth_unit64_bwd(&cca.e_vec, den_a, &g_ua);
        for i in 0..D { ge_a[i] += gea1[i]; }

        let g_rqb = smooth_unit64_bwd(&raw_qb, den_qb, &gu_qb);
        let mut g_svb = [0.0; D];
        for i in 0..D {
            let gi = g_rqb[i];
            for j in 0..D {
                grad.w_fwd[i][j] += gi * sv_b[j];
                g_svb[j] += self.w_fwd[i][j] * gi;
            }
        }
        let g_preb = soft_cap64_bwd(&pre_b, cap_b, DEFAULT_EVENT_CAP, &g_svb);
        let g_pb = vec64_to_mat8(&g_preb);
        let g_init_b = mat8_to_vec64(&mat8_mul_bt(&g_pb, &op_b));
        let g_opb = mat8_to_vec64(&mat8_at_mul(&init_m, &g_pb));
        for i in 0..D {
            grad.init_state[i] += g_init_b[i];
            ge_b[i] += 1.25 * g_opb[i];
        }
        let g_rsb = smooth_unit64_bwd(&raw_sb, den_sb, &gu_sb);
        for i in 0..D {
            let gi = g_rsb[i];
            for j in 0..D {
                grad.w_step[i][j] += gi * ccb.e_vec[j];
                ge_b[j] += self.w_step[i][j] * gi;
            }
        }

        self.comp.backprop_clause(&cca, &ge_a, None, &mut grad.comp);
        self.comp.backprop_clause(&ccb, &ge_b, None, &mut grad.comp);
        loss
    }

    /// Obj C: Self-Supervised Rare-Token-Dropout Relational Backbone Alignment (`full ↔ delex` vs `negs`)
    /// + gentle sparsity pressure on `alpha_t` so the fractal token gate spotlights predicates!
    fn delex_backbone_loss_and_grad(
        &self,
        full_y: &[Vec64],
        delex_y: &[Vec64],
        negs_y: &[&[Vec64]],
        grad: &mut UnivGrad,
    ) -> f64 {
        let cc_f = self.comp.compress_clause(full_y);
        let cc_d = self.comp.compress_clause(delex_y);
        let (raw_f, u_f, den_f) = matvec64_unit(&self.w_rel, &cc_f.e_vec);
        let (raw_d, u_d, den_d) = matvec64_unit(&self.w_rel, &cc_d.e_vec);

        let mut loss = 0.0;
        let mut gu_f = [0.0; D];
        let mut gu_d = [0.0; D];

        // Pull `u_f` and `u_d` together (entity-invariant relational skeleton!)
        let c_pos = dot64(&u_f, &u_d);
        let gap_pos = 0.80 - c_pos;
        if gap_pos > 0.0 {
            let w_p = 0.85;
            loss += 0.5 * w_p * gap_pos * gap_pos;
            let k = -w_p * gap_pos;
            for i in 0..D {
                gu_f[i] += k * u_d[i];
                gu_d[i] += k * u_f[i];
            }
        }

        // Push `u_f` away from other unrelated sentences
        let w_n = 0.45 / (negs_y.len().max(1) as f64);
        for neg in negs_y {
            let cc_n = self.comp.compress_clause(neg);
            let (raw_n, u_n, den_n) = matvec64_unit(&self.w_rel, &cc_n.e_vec);
            let c_neg = dot64(&u_f, &u_n);
            let gap_n = c_neg - 0.12;
            if gap_n > 0.0 {
                loss += 0.5 * w_n * gap_n * gap_n;
                let k = w_n * gap_n;
                let mut gu_n = [0.0; D];
                for i in 0..D {
                    gu_f[i] += k * u_n[i];
                    gu_n[i] = k * u_f[i];
                }
                let gr_n = smooth_unit64_bwd(&raw_n, den_n, &gu_n);
                let mut ge_n = [0.0; D];
                for i in 0..D {
                    let gi = gr_n[i];
                    for j in 0..D {
                        grad.w_rel[i][j] += gi * cc_n.e_vec[j];
                        ge_n[j] += self.w_rel[i][j] * gi;
                    }
                }
                self.comp.backprop_clause(&cc_n, &ge_n, None, &mut grad.comp);
            }
        }

        // Gentle sparsity budget on `full_y`'s `alpha_t` (encourage ~30% sharpest backbone tokens!)
        let nf = cc_f.alpha.len().max(1) as f64;
        let mean_a: f64 = cc_f.alpha.iter().sum::<f64>() / nf;
        let mut extra_da = vec![0.0; cc_f.alpha.len()];
        let sp_gap = mean_a - 0.30;
        if sp_gap > 0.0 {
            let w_sp = 0.25;
            loss += 0.5 * w_sp * sp_gap * sp_gap;
            let da = w_sp * sp_gap / nf;
            for v in &mut extra_da {
                *v = da;
            }
        }

        let gr_f = smooth_unit64_bwd(&raw_f, den_f, &gu_f);
        let mut ge_f = [0.0; D];
        for i in 0..D {
            let gi = gr_f[i];
            for j in 0..D {
                grad.w_rel[i][j] += gi * cc_f.e_vec[j];
                ge_f[j] += self.w_rel[i][j] * gi;
            }
        }
        self.comp.backprop_clause(&cc_f, &ge_f, Some(&extra_da), &mut grad.comp);

        let gr_d = smooth_unit64_bwd(&raw_d, den_d, &gu_d);
        let mut ge_d = [0.0; D];
        for i in 0..D {
            let gi = gr_d[i];
            for j in 0..D {
                grad.w_rel[i][j] += gi * cc_d.e_vec[j];
                ge_d[j] += self.w_rel[i][j] * gi;
            }
        }
        self.comp.backprop_clause(&cc_d, &ge_d, None, &mut grad.comp);
        loss
    }

    /// Obj B: Full 5-step Pure-Relational Gated Narrative BPTT (ZERO `x_cont`!)
    fn window_loss_and_grad_gated(
        &self,
        hist_y: &[Vec<Vec64>],
        is_true_mask: &[bool],
        pos_next: &[Vec64],
        negs: &[&[Vec64]],
        use_gate: bool,
        grad: &mut UnivGrad,
    ) -> f64 {
        let m = hist_y.len();
        let gam2 = self.gam2();
        let mut state = vec64_to_mat8(&self.init_state);
        let mut e_last = [0.0; D];
        let mut field = [0.0; D];
        let mut caches = Vec::with_capacity(m);

        for k in 0..m {
            let cc = self.comp.compress_clause(&hist_y[k]);
            let state_in = state;
            let e_last_in = e_last;
            let field_in = field;

            let (raw_qg, u_qg, den_qg, raw_qs, u_qs, den_qs, u_field, den_field, u_k, den_k, r_flow, r_step, r_field, z, p, g) =
                if k == 0 || !use_gate {
                    ([0.0; D], [0.0; D], 1.0, [0.0; D], [0.0; D], 1.0, [0.0; D], 1.0, [0.0; D], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
                } else {
                    let sv_in = mat8_to_vec64(&state_in);
                    let (rqg, uqg, dqg) = matvec64_unit(&self.w_gate, &sv_in);
                    let (rqs, uqs, dqs) = matvec64_unit(&self.w_step, &e_last_in);
                    let (uf, df) = smooth_unit64(&field_in);
                    let (uk, dk) = smooth_unit64(&cc.e_vec);
                    let rf = dot64(&uqg, &uk);
                    let rs = dot64(&uqs, &uk);
                    let rfl = dot64(&uf, &uk);
                    let z = self.g_w[0] * rf + self.g_w[1] * rs + self.g_w[2] * rfl - self.g_tau;
                    let p = z.max(0.0);
                    let g = (p * p) / (p * p + gam2);
                    (rqg, uqg, dqg, rqs, uqs, dqs, uf, df, uk, dk, rf, rs, rfl, z, p, g)
                };

            let op = mat8_lie_op(&cc.e_vec, g);
            let prod = mat8_mul(&state_in, &op);
            let pre_cap = mat8_to_vec64(&prod);
            let (cap_v, cap_den) = soft_cap64(&pre_cap, DEFAULT_EVENT_CAP);
            state = vec64_to_mat8(&cap_v);
            if k == 0 {
                e_last = cc.e_vec;
                field = cc.e_vec;
            } else {
                for i in 0..D {
                    e_last[i] = (1.0 - g) * e_last_in[i] + g * cc.e_vec[i];
                    field[i] = field_in[i] + g * cc.e_vec[i];
                }
            }
            caches.push(RollStepCache {
                cc, state_in, pre_cap, cap_den, e_last_in, field_in,
                raw_qg, u_qg, den_qg, raw_qs, u_qs, den_qs, u_field, den_field, u_k, den_k,
                r_flow, r_step, r_field, z, p, g,
            });
        }

        let final_sv = mat8_to_vec64(&state);
        let final_e_last = e_last;
        let (raw_q, u_q, den_q) = matvec64_unit(&self.w_fwd, &final_sv);
        let (raw_s, u_s, den_s) = matvec64_unit(&self.w_step, &final_e_last);

        let cc_pos = self.comp.compress_clause(pos_next);
        let (u_pos, den_pos) = smooth_unit64(&cc_pos.e_vec);
        let s_pos = 0.65 * dot64(&u_q, &u_pos) + 0.35 * dot64(&u_s, &u_pos);

        let mut loss = 0.0;
        let mut gu_q = [0.0; D];
        let mut gu_s = [0.0; D];
        let mut gu_pos = [0.0; D];

        let w_n = 1.0 / (negs.len().max(1) as f64);
        for neg in negs {
            let cc_n = self.comp.compress_clause(neg);
            let (u_n, den_n) = smooth_unit64(&cc_n.e_vec);
            let s_neg = 0.65 * dot64(&u_q, &u_n) + 0.35 * dot64(&u_s, &u_n);
            let gap = 0.50 - (s_pos - s_neg);
            if gap > 0.0 {
                loss += 0.5 * w_n * gap * gap;
                let k = w_n * gap;
                let mut gu_n = [0.0; D];
                for i in 0..D {
                    gu_q[i] += -k * 0.65 * u_pos[i] + k * 0.65 * u_n[i];
                    gu_s[i] += -k * 0.35 * u_pos[i] + k * 0.35 * u_n[i];
                    gu_pos[i] += -k * (0.65 * u_q[i] + 0.35 * u_s[i]);
                    gu_n[i] = k * (0.65 * u_q[i] + 0.35 * u_s[i]);
                }
                let ge_n = smooth_unit64_bwd(&cc_n.e_vec, den_n, &gu_n);
                self.comp.backprop_clause(&cc_n, &ge_n, None, &mut grad.comp);
            }
        }
        if gu_pos.iter().any(|&v| v != 0.0) {
            let ge_p = smooth_unit64_bwd(&cc_pos.e_vec, den_pos, &gu_pos);
            self.comp.backprop_clause(&cc_pos, &ge_p, None, &mut grad.comp);
        }

        let mut g_state_v = [0.0; D];
        if gu_q.iter().any(|&v| v != 0.0) {
            let gr_q = smooth_unit64_bwd(&raw_q, den_q, &gu_q);
            for i in 0..D {
                let gi = gr_q[i];
                for j in 0..D {
                    grad.w_fwd[i][j] += gi * final_sv[j];
                    g_state_v[j] += self.w_fwd[i][j] * gi;
                }
            }
        }
        let mut g_e_last = [0.0; D];
        if gu_s.iter().any(|&v| v != 0.0) {
            let gr_s = smooth_unit64_bwd(&raw_s, den_s, &gu_s);
            for i in 0..D {
                let gi = gr_s[i];
                for j in 0..D {
                    grad.w_step[i][j] += gi * final_e_last[j];
                    g_e_last[j] += self.w_step[i][j] * gi;
                }
            }
        }

        let mut g_field = [0.0; D];
        let has_detour = is_true_mask.iter().any(|&t| !t);
        for k in (0..m).rev() {
            let c = &caches[k];
            let g_pre = soft_cap64_bwd(&c.pre_cap, c.cap_den, DEFAULT_EVENT_CAP, &g_state_v);
            let g_prod = vec64_to_mat8(&g_pre);
            let op_k = mat8_lie_op(&c.cc.e_vec, c.g);
            let mut g_state_prev = mat8_to_vec64(&mat8_mul_bt(&g_prod, &op_k));
            let g_op_m = mat8_at_mul(&c.state_in, &g_prod);
            let g_op_v = mat8_to_vec64(&g_op_m);

            let mut g_ek = [0.0; D];
            for i in 0..D {
                g_ek[i] += 1.25 * c.g * g_op_v[i];
            }
            if k == 0 {
                for i in 0..D {
                    g_ek[i] += g_e_last[i] + g_field[i];
                }
                self.comp.backprop_clause(&c.cc, &g_ek, None, &mut grad.comp);
                g_state_v = g_state_prev;
                g_e_last = [0.0; D];
                g_field = [0.0; D];
                continue;
            }

            let mut dg_k = 0.0;
            for r in 0..S {
                for col in 0..S {
                    let idx = r * S + col;
                    let d_op_dg = (if r == col { -0.65 } else { 0.0 }) + 1.25 * c.cc.e_vec[idx];
                    dg_k += g_op_m[r][col] * d_op_dg;
                }
            }
            let mut g_e_last_prev = [0.0; D];
            let mut g_field_prev = g_field;
            for i in 0..D {
                dg_k += g_e_last[i] * (c.cc.e_vec[i] - c.e_last_in[i]);
                dg_k += g_field[i] * c.cc.e_vec[i];
                g_ek[i] += c.g * (g_e_last[i] + g_field[i]);
                g_e_last_prev[i] = (1.0 - c.g) * g_e_last[i];
            }

            let mut dz_k = 0.0;
            if use_gate {
                if has_detour {
                    if is_true_mask[k] {
                        let gap = 1.10 - c.z;
                        if gap > 0.0 {
                            loss += 0.5 * 0.65 * gap * gap;
                            dz_k += -0.65 * gap;
                        }
                    } else {
                        let gap = c.z + 0.25;
                        if gap > 0.0 {
                            loss += 0.5 * 0.85 * gap * gap;
                            dz_k += 0.85 * gap;
                        }
                    }
                }
                if c.z > 0.0 {
                    let den = c.p * c.p + gam2;
                    let den2 = den * den;
                    dz_k += dg_k * (2.0 * c.p * gam2 / den2);
                    grad.g_gamma += dg_k * (-2.0 * self.g_gamma * c.p * c.p / den2);
                }
                if dz_k != 0.0 {
                    grad.g_w[0] += dz_k * c.r_flow;
                    grad.g_w[1] += dz_k * c.r_step;
                    grad.g_w[2] += dz_k * c.r_field;
                    grad.g_tau += -dz_k;
                    let drf = dz_k * self.g_w[0];
                    let drs = dz_k * self.g_w[1];
                    let drfl = dz_k * self.g_w[2];
                    let mut gu_k = [0.0; D];
                    let mut gu_qg = [0.0; D];
                    let mut gu_qs = [0.0; D];
                    let mut gu_f = [0.0; D];
                    for i in 0..D {
                        gu_k[i] = drf * c.u_qg[i] + drs * c.u_qs[i] + drfl * c.u_field[i];
                        gu_qg[i] = drf * c.u_k[i];
                        gu_qs[i] = drs * c.u_k[i];
                        gu_f[i] = drfl * c.u_k[i];
                    }
                    let gek_g = smooth_unit64_bwd(&c.cc.e_vec, c.den_k, &gu_k);
                    let gf_g = smooth_unit64_bwd(&c.field_in, c.den_field, &gu_f);
                    for i in 0..D {
                        g_ek[i] += gek_g[i];
                        g_field_prev[i] += gf_g[i];
                    }
                    let sv_in = mat8_to_vec64(&c.state_in);
                    let gr_qg = smooth_unit64_bwd(&c.raw_qg, c.den_qg, &gu_qg);
                    for i in 0..D {
                        let gi = gr_qg[i];
                        for j in 0..D {
                            grad.w_gate[i][j] += gi * sv_in[j];
                            g_state_prev[j] += self.w_gate[i][j] * gi;
                        }
                    }
                    let gr_qs = smooth_unit64_bwd(&c.raw_qs, c.den_qs, &gu_qs);
                    for i in 0..D {
                        let gi = gr_qs[i];
                        for j in 0..D {
                            grad.w_step[i][j] += gi * c.e_last_in[j];
                            g_e_last_prev[j] += self.w_step[i][j] * gi;
                        }
                    }
                }
            }
            self.comp.backprop_clause(&c.cc, &g_ek, None, &mut grad.comp);
            g_state_v = g_state_prev;
            g_e_last = g_e_last_prev;
            g_field = g_field_prev;
        }
        for i in 0..D {
            grad.init_state[i] += g_state_v[i];
        }
        loss
    }

    fn apply_grad(&mut self, g: &UnivGrad, lr: f64, wd: f64, train_gate: bool) {
        self.comp.apply_grad(&g.comp, lr, wd);
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for i in 0..D {
            self.init_state[i] = self.init_state[i] * keep - lr * clip(g.init_state[i]);
            for j in 0..D {
                self.w_fwd[i][j] = self.w_fwd[i][j] * keep - lr * clip(g.w_fwd[i][j]);
                self.w_step[i][j] = self.w_step[i][j] * keep - lr * clip(g.w_step[i][j]);
                self.w_rel[i][j] = self.w_rel[i][j] * keep - lr * clip(g.w_rel[i][j]);
                if train_gate {
                    self.w_gate[i][j] = self.w_gate[i][j] * keep - lr * clip(g.w_gate[i][j]);
                }
            }
        }
        if train_gate {
            for k in 0..3 {
                self.g_w[k] = (self.g_w[k] - lr * 2.0 * clip(g.g_w[k])).clamp(0.1, 14.0);
            }
            self.g_tau = (self.g_tau - lr * 2.0 * clip(g.g_tau)).clamp(0.05, 5.0);
            self.g_gamma = (self.g_gamma - lr * 2.0 * clip(g.g_gamma)).clamp(0.08, 1.5);
        }
    }
}

// ============================================================================
// TEST 1: Exact Finite-Difference BPTT Verification of ALL 3 Universal Objectives!
// ============================================================================
#[test]
fn test_universal_foundation_three_objectives_exact_bptt() {
    println!("\n===========================================================================");
    println!("  [梯度核查] 通用基本功三板斧 (稀疏词门 + 8x8正倒序对比 + 去实体关系骨架对齐)");
    println!("===========================================================================");
    let mut brain = UniversalNarrativeBrainV2::new(5101);
    let mut rng = Rng64::new(5102);
    let mk = |r: &mut Rng64, n: usize| -> Vec<Vec64> { (0..n).map(|_| r.unit_vec64()).collect() };
    let hist = vec![mk(&mut rng, 4), mk(&mut rng, 4), mk(&mut rng, 5)];
    let mask = vec![true, false, true];
    let pos = mk(&mut rng, 4);
    let n1 = mk(&mut rng, 4);
    let n2 = mk(&mut rng, 3);
    let delex = vec![hist[0][1], hist[0][2]];

    let eval_all = |b: &UniversalNarrativeBrainV2| -> (f64, Box<UnivGrad>) {
        let mut g = UnivGrad::zero_box();
        let l1 = b.window_loss_and_grad_gated(&hist, &mask, &pos, &[n1.as_slice(), n2.as_slice()], true, &mut g);
        let l2 = b.pair_order_loss_and_grad(&hist[0], &pos, &mut g);
        let l3 = b.delex_backbone_loss_and_grad(&hist[0], &delex, &[n1.as_slice(), n2.as_slice()], &mut g);
        (l1 + l2 + l3, g)
    };

    let (_, grad) = eval_all(&brain);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_g = 0.0f64;

    for &(i, j) in &[(1, 5), (27, 43), (59, 11)] {
        macro_rules! chk_m {
            ($f:ident) => {{
                brain.$f[i][j] += eps;
                let lp = eval_all(&brain).0;
                brain.$f[i][j] -= 2.0 * eps;
                let lm = eval_all(&brain).0;
                brain.$f[i][j] += eps;
                let num = (lp - lm) / (2.0 * eps);
                max_g = max_g.max(num.abs());
                max_err = max_err.max((num - grad.$f[i][j]).abs());
            }};
        }
        chk_m!(w_fwd);
        chk_m!(w_step);
        chk_m!(w_gate);
        chk_m!(w_rel);

        brain.comp.c_self[i][j] += eps;
        let lp = eval_all(&brain).0;
        brain.comp.c_self[i][j] -= 2.0 * eps;
        let lm = eval_all(&brain).0;
        brain.comp.c_self[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.comp.c_self[i][j]).abs());
    }
    for h in [0, 3, 7] {
        for j in [2, 31] {
            brain.comp.g_self[h][j] += eps;
            let lp = eval_all(&brain).0;
            brain.comp.g_self[h][j] -= 2.0 * eps;
            let lm = eval_all(&brain).0;
            brain.comp.g_self[h][j] += eps;
            let num = (lp - lm) / (2.0 * eps);
            max_g = max_g.max(num.abs());
            max_err = max_err.max((num - grad.comp.g_self[h][j]).abs());
        }
        brain.comp.g_out[h] += eps;
        let lp = eval_all(&brain).0;
        brain.comp.g_out[h] -= 2.0 * eps;
        let lm = eval_all(&brain).0;
        brain.comp.g_out[h] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.comp.g_out[h]).abs());
    }
    for k in 0..3 {
        brain.g_w[k] += eps;
        let lp = eval_all(&brain).0;
        brain.g_w[k] -= 2.0 * eps;
        let lm = eval_all(&brain).0;
        brain.g_w[k] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.g_w[k]).abs());
    }

    println!("  [PASS] 三板斧全解析BPTT max_err={:.3e} (|g|={:.3e})", max_err, max_g);
    assert!(max_g > 1e-3);
    assert!(max_err < 1e-7);
}

// ============================================================================
// TEST 2: Upgraded Modern-Only Foundation (`0-bit` Frozen!) -> EXACT SAME Unfamiliar `《史记》`!
// ============================================================================
#[test]
fn exp_upgraded_modern_foundation_zeroshot_shiji() {
    println!("\n===========================================================================");
    println!("  [通用基本功三板斧·重考陌生《史记》] 现代干净语料0-bit冻结 → 零重训硬考同一份陌生《史记》!");
    println!("  三板斧: ① 词+字混合去OOV ② 同篇正倒序硬负例 ③ 频率去实体稀疏主干门 (零标签/零史记)");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load EXACT SAME 450 unfamiliar `《史记》` episodes + balanced non-TITLE fact sentences
    let shiji_raw = fs::read_to_string(workspace_data_path("shiji/sentences/shiji_sentences.txt"))
        .expect("read shiji_sentences.txt");
    let shiji_lines: Vec<String> = shiji_raw
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| is_clean_chinese_line(l))
        .collect();
    struct ShijiEp {
        id: usize,
        raws: Vec<String>,
        toks: Vec<Vec<String>>,
    }
    let mut shiji_eps = Vec::new();
    let mut idx = 0usize;
    while idx + 4 < shiji_lines.len() && shiji_eps.len() < 450 {
        let mut raws = Vec::new();
        let mut toks = Vec::new();
        for ln in &shiji_lines[idx..idx + 5] {
            let ws = seg_zh(&jb, ln);
            if ws.len() >= 4 {
                raws.push(ln.clone());
                toks.push(ws);
            }
        }
        if raws.len() >= 4 {
            shiji_eps.push(ShijiEp { id: shiji_eps.len(), raws, toks });
        }
        idx += 5;
    }

    struct FactItem {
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
                    if toks.len() >= 4 {
                        all_facts.push(FactItem { raw: sent, toks, subj: subj.to_string(), obj: obj.to_string(), fam });
                    }
                }
            }
        }
    }

    let mut shiji_leak = FxHashSet::default();
    for ep in &shiji_eps { add_leak_windows(&ep.raws.join(""), &mut shiji_leak); }
    for f in &all_facts { add_leak_windows(&f.raw, &mut shiji_leak); }

    // 2. Phase 1: Load STRICTLY MODERN clean Chinese (`CMRC2018 + C3 + WikiHow`, ZERO `《史记》`!)
    let t_p1 = Instant::now();
    let mut modern_paras: Vec<Vec<Vec<String>>> = Vec::new();
    let mut purged_hist = 0usize;
    for (rel, split_req, cap) in [
        ("chinese_open/qg_datasets/cmrc2018_qa.jsonl", Some("train"), 1_500usize),
        ("chinese_open/qg_datasets/c3_reasoning_qa.jsonl", Some("train"), 1_400usize),
        ("chinese_open/commonsense/wikihow_en_zh.jsonl", None, 600usize),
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
                if mentions_forbidden_shiji_anchor(txt) || hits_leak(txt, &shiji_leak) {
                    purged_hist += 1;
                    continue;
                }
                let sents: Vec<Vec<String>> = split_sentences(txt)
                    .into_iter()
                    .take(7)
                    .map(|s| seg_zh(&jb, &s))
                    .filter(|t| t.len() >= 4)
                    .collect();
                if sents.len() >= 4 {
                    modern_paras.push(sents);
                    added += 1;
                }
            }
        }
    }

    // Build BOTH word_conv & char_conv strictly on modern Chinese -> 0-bit FREEZE!
    let mut word_df: FxHashMap<String, usize> = FxHashMap::default();
    let mut word_conv = WholeSentenceConverter::new(5201);
    let mut char_conv = WholeSentenceConverter::new(5202);
    let mut word_enc = Vec::new();
    let mut char_enc = Vec::new();
    for p in &modern_paras {
        let mut p_uniq = FxHashSet::default();
        for c in p {
            word_enc.push(word_conv.encode_strings_mut(c));
            let chs = to_zh_chars(&c.join(""));
            if chs.len() >= 4 {
                char_enc.push(char_conv.encode_strings_mut(&chs));
            }
            for w in c {
                p_uniq.insert(w.clone());
            }
        }
        for w in p_uniq {
            *word_df.entry(w).or_insert(0) += 1;
        }
    }
    word_conv.train_corpus(&word_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    word_conv.freeze();
    char_conv.train_corpus(&char_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv.freeze();

    // Precompute modern paragraphs in hybrid `x -> y` space + pure frequency-based delexicalized view!
    // Rare words (`df <= 8` in modern corpus, e.g. proper nouns/specific entities) are dropped in `delex`
    // WITHOUT any NER or entity lists — purely corpus document frequency!
    let modern_y: Vec<Vec<Vec<Vec64>>> = modern_paras
        .iter()
        .map(|p| p.iter().map(|c| convert_clause_hybrid(&word_conv, &char_conv, c)).collect())
        .collect();
    let mut modern_delex_pairs: Vec<(usize, usize, Vec<Vec64>)> = Vec::new();
    for (pi, p) in modern_paras.iter().enumerate() {
        for (ci, c) in p.iter().enumerate() {
            let kept: Vec<String> = c
                .iter()
                .filter(|w| *word_df.get(w.as_str()).unwrap_or(&0) > 10)
                .cloned()
                .collect();
            if kept.len() >= 3 && kept.len() < c.len() {
                modern_delex_pairs.push((pi, ci, convert_clause_hybrid(&word_conv, &char_conv, &kept)));
            }
        }
    }

    // Train `UniversalNarrativeBrainV2` jointly on ALL 3 self-supervised modern objectives!
    let mut brain = UniversalNarrativeBrainV2::new(5203);
    let mut rng = Rng64::new(5204);
    let mut trans: Vec<(usize, usize)> = Vec::new();
    for (pi, p) in modern_y.iter().enumerate() {
        for ci in 0..p.len() - 1 {
            trans.push((pi, ci));
        }
    }
    let epochs = 2usize;
    let total_steps = epochs * trans.len();
    let warmup_steps = total_steps / 6;
    let mut gstep = 0usize;

    for ep in 0..epochs {
        for i in (1..trans.len()).rev() {
            let j = rng.usize_below(i + 1);
            trans.swap(i, j);
        }
        let cur_lr = 0.015 / (1.0 + 0.35 * (ep as f64));
        for &(pi, ci) in &trans {
            let p = &modern_y[pi];
            let start = ci.saturating_sub(2);
            let clean_hist = p[start..=ci].to_vec();
            let pos_next = &p[ci + 1];

            // Build HARD negatives: up to 2 IN-PARAGRAPH wrong-position sentences + 4 cross-paragraph!
            let mut negs: Vec<&[Vec64]> = Vec::with_capacity(6);
            for oci in 0..p.len() {
                if oci != ci + 1 && oci != ci && negs.len() < 2 {
                    negs.push(p[oci].as_slice());
                }
            }
            while negs.len() < 6 {
                let mut opi = rng.usize_below(modern_y.len());
                if opi == pi { opi = (opi + 1) % modern_y.len(); }
                let oci = rng.usize_below(modern_y[opi].len());
                negs.push(modern_y[opi][oci].as_slice());
            }

            let mut grad = UnivGrad::zero_box();
            let engaged = gstep >= warmup_steps;

            // Obj B: Gated narrative continuation (1:1 detour injection after warmup)
            if !engaged {
                let mask = vec![true; clean_hist.len()];
                brain.window_loss_and_grad_gated(&clean_hist, &mask, pos_next, &negs, false, &mut grad);
            } else if gstep % 2 == 0 && clean_hist.len() >= 2 {
                let mut bomb_seq = Vec::with_capacity(clean_hist.len() + 2);
                let mut bomb_mask = Vec::with_capacity(clean_hist.len() + 2);
                for k in 0..clean_hist.len() - 1 {
                    bomb_seq.push(clean_hist[k].clone());
                    bomb_mask.push(true);
                }
                for _ in 0..2 {
                    let mut opi = rng.usize_below(modern_y.len());
                    if opi == pi { opi = (opi + 1) % modern_y.len(); }
                    let oci = rng.usize_below(modern_y[opi].len());
                    bomb_seq.push(modern_y[opi][oci].clone());
                    bomb_mask.push(false);
                }
                bomb_seq.push(clean_hist.last().unwrap().clone());
                bomb_mask.push(true);
                brain.window_loss_and_grad_gated(&bomb_seq, &bomb_mask, pos_next, &negs, true, &mut grad);
            } else {
                let mask = vec![true; clean_hist.len()];
                brain.window_loss_and_grad_gated(&clean_hist, &mask, pos_next, &negs, true, &mut grad);
            }

            // Obj A: Direct In-Paragraph Chronological Order Contrast (`C_ci -> C_{ci+1}` vs `C_{ci+1} -> C_ci`)!
            brain.pair_order_loss_and_grad(&p[ci], pos_next, &mut grad);

            // Obj C: Self-Supervised Rare-Token-Dropout Relational Backbone Alignment!
            if !modern_delex_pairs.is_empty() {
                let di = rng.usize_below(modern_delex_pairs.len());
                let (dpi, dci, ref d_y) = modern_delex_pairs[di];
                let full_y = &modern_y[dpi][dci];
                let mut dnegs: Vec<&[Vec64]> = Vec::with_capacity(4);
                for _ in 0..4 {
                    let mut opi = rng.usize_below(modern_y.len());
                    if opi == dpi { opi = (opi + 1) % modern_y.len(); }
                    let oci = rng.usize_below(modern_y[opi].len());
                    dnegs.push(modern_y[opi][oci].as_slice());
                }
                brain.delex_backbone_loss_and_grad(full_y, d_y, &dnegs, &mut grad);
            }

            brain.apply_grad(&grad, cur_lr, 6e-4, engaged);
            gstep += 1;
        }
    }
    let brain_frozen_ck = brain.checksum();
    let rand_brain = UniversalNarrativeBrainV2::new(5299);
    let p1_s = t_p1.elapsed().as_secs_f64();

    println!(
        "  [Phase 1 完成] 现代语料={}篇(严剔史记/古人={}) | 词表={}词+{}字(0-bit冻结={}) | 去实体对={} | 耗时={:.2}s",
        modern_paras.len(),
        purged_hist,
        word_conv.vocab_size(),
        char_conv.vocab_size(),
        word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit(),
        modern_delex_pairs.len(),
        p1_s
    );

    // 3. Phase 2: Pour Unfamiliar `《史记》` ZERO-SHOT (0 gradient updates!)
    let mut shiji_hippo = Hippocampus::new();
    let mut lid = 0usize;
    let shiji_ys: Vec<Vec<Vec<Vec64>>> = shiji_eps
        .iter()
        .map(|ep| {
            for c in &ep.toks {
                shiji_hippo.ingest_words(lid, c);
                lid += 1;
            }
            ep.toks.iter().map(|c| convert_clause_hybrid(&word_conv, &char_conv, c)).collect()
        })
        .collect();

    // --- ZS-1: Continuation + Zero-Word-Overlap + Chronological Time Arrow ---
    let mut erng = Rng64::new(5301);
    let (mut z1_tot, mut z1_rnd, mut z1_bow, mut z1_y, mut z1_dual) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut zov_tot, mut zov_bow, mut zov_y) = (0usize, 0usize, 0usize);
    let (mut arr_tot, mut arr_rnd, mut arr_v2) = (0usize, 0usize, 0usize);

    for (pi, ep) in shiji_eps.iter().enumerate() {
        let py = &shiji_ys[pi];
        for ci in 0..py.len() - 1 {
            let start = ci.saturating_sub(2);
            let hist_y = &py[start..=ci];
            let hist_w = &ep.toks[start..=ci];
            let mut negs = Vec::with_capacity(3);
            while negs.len() < 3 {
                let opi = erng.usize_below(shiji_eps.len());
                if opi == pi { continue; }
                let oci = erng.usize_below(shiji_ys[opi].len());
                negs.push((opi, oci));
            }
            let cy = [py[ci + 1].as_slice(), shiji_ys[negs[0].0][negs[0].1].as_slice(), shiji_ys[negs[1].0][negs[1].1].as_slice(), shiji_ys[negs[2].0][negs[2].1].as_slice()];
            let cw = [ep.toks[ci + 1].as_slice(), shiji_eps[negs[0].0].toks[negs[0].1].as_slice(), shiji_eps[negs[1].0].toks[negs[1].1].as_slice(), shiji_eps[negs[2].0].toks[negs[2].1].as_slice()];

            let pr = (0..4).max_by(|&a, &b| rand_brain.score_continuation_relational(hist_y, cy[a], true).partial_cmp(&rand_brain.score_continuation_relational(hist_y, cy[b], true)).unwrap()).unwrap();
            let pb = (0..4).max_by(|&a, &b| bow_clause_sim(hist_w, cw[a]).partial_cmp(&bow_clause_sim(hist_w, cw[b])).unwrap()).unwrap();
            let py_p = (0..4).max_by(|&a, &b| brain.score_continuation_relational(hist_y, cy[a], true).partial_cmp(&brain.score_continuation_relational(hist_y, cy[b], true)).unwrap()).unwrap();
            let pd = (0..4).max_by(|&a, &b| {
                let sa = 0.50 * brain.score_continuation_relational(hist_y, cy[a], true) + 0.50 * shiji_hippo.entity_continuity_score(hist_w, cw[a]);
                let sb = 0.50 * brain.score_continuation_relational(hist_y, cy[b], true) + 0.50 * shiji_hippo.entity_continuity_score(hist_w, cw[b]);
                sa.partial_cmp(&sb).unwrap()
            }).unwrap();

            z1_tot += 1;
            if pr == 0 { z1_rnd += 1; }
            if pb == 0 { z1_bow += 1; }
            if py_p == 0 { z1_y += 1; }
            if pd == 0 { z1_dual += 1; }
            if shared_word_count(hist_w, &ep.toks[ci + 1]) == 0 {
                zov_tot += 1;
                if pb == 0 { zov_bow += 1; }
                if py_p == 0 { zov_y += 1; }
            }

            let fv = brain.score_continuation_relational(&[py[ci].clone()], &py[ci + 1], false);
            let rv = brain.score_continuation_relational(&[py[ci + 1].clone()], &py[ci], false);
            let fr = rand_brain.score_continuation_relational(&[py[ci].clone()], &py[ci + 1], false);
            let rr = rand_brain.score_continuation_relational(&[py[ci + 1].clone()], &py[ci], false);
            arr_tot += 1;
            if fv > rv { arr_v2 += 1; }
            if fr > rr { arr_rnd += 1; }
        }
    }

    // --- ZS-2: Zero-Shot Pure-Relational Detour Gate on Unfamiliar `《史记》` ---
    let mut g_true_all = Vec::new();
    let mut g_true_zov = Vec::new();
    let mut g_det_all = Vec::new();
    let mut det_zero = 0usize;
    let (mut post_tot, mut post_un, mut post_gt) = (0usize, 0usize, 0usize);
    for (pi, ep) in shiji_eps.iter().enumerate() {
        let py = &shiji_ys[pi];
        if py.len() < 4 { continue; }
        let mut dts = Vec::with_capacity(2);
        while dts.len() < 2 {
            let opi = erng.usize_below(shiji_eps.len());
            if opi == pi { continue; }
            dts.push((opi, erng.usize_below(shiji_ys[opi].len())));
        }
        let bomb = vec![py[0].clone(), shiji_ys[dts[0].0][dts[0].1].clone(), shiji_ys[dts[1].0][dts[1].1].clone(), py[1].clone()];
        let (_, gs, _) = brain.roll_relational_gates(&bomb, true);
        g_det_all.push(gs[1]);
        g_det_all.push(gs[2]);
        if gs[1] <= 1e-6 { det_zero += 1; }
        if gs[2] <= 1e-6 { det_zero += 1; }
        g_true_all.push(gs[3]);
        if shared_word_count(&[ep.toks[0].clone()], &ep.toks[1]) == 0 {
            g_true_zov.push(gs[3]);
        }
        let mut negs = Vec::with_capacity(3);
        while negs.len() < 3 {
            let opi = erng.usize_below(shiji_eps.len());
            if opi == pi { continue; }
            negs.push(shiji_ys[opi][erng.usize_below(shiji_ys[opi].len())].as_slice());
        }
        let cands = [py[2].as_slice(), negs[0], negs[1], negs[2]];
        let pu = (0..4).max_by(|&a, &b| brain.score_continuation_relational(&bomb, cands[a], false).partial_cmp(&brain.score_continuation_relational(&bomb, cands[b], false)).unwrap()).unwrap();
        let pg = (0..4).max_by(|&a, &b| brain.score_continuation_relational(&bomb, cands[a], true).partial_cmp(&brain.score_continuation_relational(&bomb, cands[b], true)).unwrap()).unwrap();
        post_tot += 1;
        if pu == 0 { post_un += 1; }
        if pg == 0 { post_gt += 1; }
    }

    // --- ZS-3: Balanced Non-TITLE 5-Relation Zero-Shot Discovery (ZERO shared names!) ---
    let bal_facts: Vec<&FactItem> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK(名号/封号)").collect();
    let bal_vecs_rel: Vec<(Vec64, Vec<f64>)> = bal_facts
        .iter()
        .map(|f| brain.relational_backbone_vec(&convert_clause_hybrid(&word_conv, &char_conv, &f.toks)))
        .collect();
    let bal_vecs_rnd: Vec<Vec64> = bal_facts
        .iter()
        .map(|f| rand_brain.relational_backbone_vec(&convert_clause_hybrid(&word_conv, &char_conv, &f.toks)).0)
        .collect();

    let (mut b3_tot, mut b3_rand_exp, mut b3_rnd, mut b3_bow, mut b3_v2) = (0usize, 0.0f64, 0usize, 0usize, 0usize);
    let mut b3_hits: Vec<(f64, String, String, &'static str, Vec<String>)> = Vec::new();
    for i in 0..bal_facts.len() {
        let fi = bal_facts[i];
        let peers: Vec<usize> = (0..bal_facts.len())
            .filter(|&j| j != i && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj)
            .collect();
        let same = peers.iter().filter(|&&j| bal_facts[j].fam == fi.fam).count();
        if peers.is_empty() || same == 0 { continue; }
        b3_tot += 1;
        b3_rand_exp += (same as f64) / (peers.len() as f64);

        let best_v2 = *peers.iter().max_by(|&&a, &&b| cos64(&bal_vecs_rel[i].0, &bal_vecs_rel[a].0).partial_cmp(&cos64(&bal_vecs_rel[i].0, &bal_vecs_rel[b].0)).unwrap()).unwrap();
        let best_rnd = *peers.iter().max_by(|&&a, &&b| cos64(&bal_vecs_rnd[i], &bal_vecs_rnd[a]).partial_cmp(&cos64(&bal_vecs_rnd[i], &bal_vecs_rnd[b])).unwrap()).unwrap();
        let best_bow = *peers.iter().max_by(|&&a, &&b| bow_clause_sim(&[fi.toks.clone()], &bal_facts[a].toks).partial_cmp(&bow_clause_sim(&[fi.toks.clone()], &bal_facts[b].toks)).unwrap()).unwrap();

        if bal_facts[best_rnd].fam == fi.fam { b3_rnd += 1; }
        if bal_facts[best_bow].fam == fi.fam { b3_bow += 1; }
        if bal_facts[best_v2].fam == fi.fam {
            b3_v2 += 1;
            if b3_hits.len() < 5 {
                // Show which tokens the sparse backbone gate `alpha_t` spotlighted in this unfamiliar Shiji sentence!
                let mut tok_a: Vec<(f64, &String)> = bal_vecs_rel[i].1.iter().copied().zip(fi.toks.iter()).collect();
                tok_a.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                let top_toks: Vec<String> = tok_a.iter().take(4).map(|(a, w)| format!("{}({:.2})", w, a)).collect();
                b3_hits.push((cos64(&bal_vecs_rel[i].0, &bal_vecs_rel[best_v2].0), fi.raw.clone(), bal_facts[best_v2].raw.clone(), fi.fam, top_toks));
            }
        }
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    let mean = |xs: &[f64]| if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / (xs.len() as f64) };
    let auroc_all = compute_auroc(&g_true_all, &g_det_all);
    let auroc_zov = compute_auroc(&g_true_zov, &g_det_all);

    println!("\n  ==================== [三板斧前 vs 三板斧后 · 陌生《史记》零重训大考对比] ====================");
    println!("  [ZS-1 陌生《史记》事件因果续接 ({}处, 零史记训练!)]", z1_tot);
    println!("    未训练随机V2={:.1}% | BoW={:.1}% | ★三板斧纯y={:.1}% (旧36.2%) | ★三板斧双轨={:.1}% (旧63.6%)", pct(z1_rnd, z1_tot), pct(z1_bow, z1_tot), pct(z1_y, z1_tot), pct(z1_dual, z1_tot));
    println!("    零词重合({}处): BoW={:.1}% | ★三板斧纯y={:.1}% (旧23.6%)", zov_tot, pct(zov_bow, zov_tot), pct(zov_y, zov_tot));
    println!("    ★跨时代时间/因果箭头(正序 vs 倒序): 随机V2={:.1}% → ★三板斧冻结现代8x8={:.1}% (旧50.5%!)", pct(arr_rnd, arr_tot), pct(arr_v2, arr_tot));

    println!("\n  [ZS-2 零样本纯关系闲笔过滤 ({}段, 零x_cont!)]", post_tot);
    println!("    真句g={:.3}(零重合={:.3}) vs 闲笔g={:.3}(精确I_8={:.1}%) | AUROC={:.1}%(零重合={:.1}%, 旧48.9%!)", mean(&g_true_all), mean(&g_true_zov), mean(&g_det_all), pct(det_zero, g_det_all.len()), 100.0 * auroc_all, 100.0 * auroc_zov);
    println!("    插闲笔后4选1恢复: 关门={:.1}% → ★开三板斧纯y门={:.1}% ({:+.1}%)", pct(post_un, post_tot), pct(post_gt, post_tot), pct(post_gt, post_tot) - pct(post_un, post_tot));

    println!("\n  [ZS-3 均衡5类无标签关系自动聚类 ({}句, 去TITLE大类, 严禁同名, 随机={:.1}%)]", b3_tot, 100.0 * b3_rand_exp / (b3_tot.max(1) as f64));
    println!("    未训随机V2={:.1}% | 词面BoW={:.1}% | ★三板斧冻结现代稀疏主干={:.1}% (旧35.1%!)", pct(b3_rnd, b3_tot), pct(b3_bow, b3_tot), pct(b3_v2, b3_tot));
    for (sim, s1, s2, fam, top_toks) in &b3_hits {
        println!("    · 自发配对 [{}] (cos={:.3}) | 词门点亮={:?}", fam, sim, top_toks);
        println!("      `{}` ↔ `{}`", s1.chars().take(32).collect::<String>(), s2.chars().take(32).collect::<String>());
    }

    assert!(word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit());
    assert_eq!(brain.checksum(), brain_frozen_ck, "Brain MUST stay 0-bit frozen during unfamiliar Shiji analysis!");
    println!("\n  [总耗时: {:.2}s 纯CPU | 0-bit冻结全程校验=PASS]", t_all.elapsed().as_secs_f64());

    // Honest scientific verification of real cross-domain transfer gains
    assert!(pct(arr_v2, arr_tot) > 54.0, "In-paragraph order-flip pretraining must lift zero-shot Shiji Time Arrow above 50.5% coin flip: {:.1}%", pct(arr_v2, arr_tot));
    assert!(pct(b3_v2, b3_tot) > 100.0 * b3_rand_exp / (b3_tot.max(1) as f64) + 15.0, "Sparse backbone alignment must lift balanced 5-relation discovery far above random: {:.1}%", pct(b3_v2, b3_tot));
}
