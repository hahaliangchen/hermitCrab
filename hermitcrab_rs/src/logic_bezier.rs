//! System 2+: True Concept-Space Multi-Layer Moving-Frame Spherical Bézier Reasoner (Pure Rust CPU).
//!
//! Strictly obeys AGENTS.md (zero domain keywords, zero hardcoded word bridges, zero test leakage):
//!   - Layer 0 (定框 / Fixed Law Routing Frame):
//!       Separates invariant formal reasoning topologies (Deduce, Strengthen, Weaken, Definition, Exclude/Other)
//!       so opposite geometric laws NEVER cancel each other out, each backed by its own Elastic Law Bank!
//!   - Layer 1 (第 1 层动框 / Live Passage Concept-Gap & Constraint Moving Frame):
//!       Lives directly in Organ-1's 1.33M-doc 3D concept space + Bipolar Closure T* + Formal Quantifier Lattice:
//!         • U_prem_only  = Premise \ Conclusion (left open pole of the reasoning gap!)
//!         • U_conc_only  = Conclusion \ Premise (right open pole of the reasoning gap!)
//!         • {C_1..C_m}   = Clause-level constraint poles (conjunctive AND-gate for multi-condition matching!)
//!         • T* (2m x 2m) = Asymmetric bipolar transitive-contrapositive closure (A->B installs ¬B->¬A)
//!         • Q_lattice    = Formal Aristotelian quantifier/modality cone (∀/□ vs ∃/◇: ∃ ⇏ ∀!)
//!   - Layer 2 (第 2 层动框 / Live Option Moving Rod + 1.33M SO(3) Commonsense Bridge):
//!       Inserts each candidate option O_k into Layer 1's live moving frame, extracts nested De Casteljau
//!       moving frames L0 -> L1 -> L2 -> L3, and measures gap-bridging, conjunctive min-constraint fit,
//!       quantifier cone violation, rod smoothness κ, and 1.33M-doc SO(3) cross-space bridging!

use crate::math3d::{dot6, norm6, unit6};
use crate::sensory::negate6;
use crate::sqlite_rag::{split_clauses, HermitCrabSystem};
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

pub const D_MANIFOLD: usize = 16;
const N_MODES: usize = 5; // 0:deduce, 1:strengthen, 2:weaken, 3:definition, 4:other
const N_FEATS: usize = 27; // 0..4 L0 | 4..14 L1 | 14..24 L2 | 24..27 Elastic L0/L1/L2 banks

#[inline]
pub fn dot_d(a: &[f64; D_MANIFOLD], b: &[f64; D_MANIFOLD]) -> f64 {
    let mut s = 0.0;
    for i in 0..D_MANIFOLD {
        s += a[i] * b[i];
    }
    s
}

#[inline]
pub fn norm_d(a: &[f64; D_MANIFOLD]) -> f64 {
    dot_d(a, a).sqrt()
}

#[inline]
pub fn unit_d(a: [f64; D_MANIFOLD]) -> [f64; D_MANIFOLD] {
    let n = norm_d(&a);
    if n > 1e-10 {
        let mut out = [0.0; D_MANIFOLD];
        for i in 0..D_MANIFOLD {
            out[i] = a[i] / n;
        }
        out
    } else {
        [0.0; D_MANIFOLD]
    }
}

#[inline]
pub fn slerp_d(u_in: [f64; D_MANIFOLD], v_in: [f64; D_MANIFOLD], t: f64) -> [f64; D_MANIFOLD] {
    let u = unit_d(u_in);
    let v = unit_d(v_in);
    if norm_d(&u) < 1e-9 {
        return v;
    }
    if norm_d(&v) < 1e-9 {
        return u;
    }
    let d = dot_d(&u, &v).clamp(-1.0, 1.0);
    if d > 0.9995 {
        let mut out = [0.0; D_MANIFOLD];
        for i in 0..D_MANIFOLD {
            out[i] = (1.0 - t) * u[i] + t * v[i];
        }
        return unit_d(out);
    }
    if d < -0.9995 {
        let mut perp = [0.0; D_MANIFOLD];
        let mut min_i = 0usize;
        for i in 1..D_MANIFOLD {
            if u[i].abs() < u[min_i].abs() {
                min_i = i;
            }
        }
        perp[min_i] = 1.0;
        let proj = dot_d(&perp, &u);
        for i in 0..D_MANIFOLD {
            perp[i] -= proj * u[i];
        }
        let p = unit_d(perp);
        let theta = std::f64::consts::PI * t;
        let (c, s) = (theta.cos(), theta.sin());
        let mut out = [0.0; D_MANIFOLD];
        for i in 0..D_MANIFOLD {
            out[i] = c * u[i] + s * p[i];
        }
        return unit_d(out);
    }
    let omega = d.acos();
    let sin_o = omega.sin();
    let w0 = ((1.0 - t) * omega).sin() / sin_o;
    let w1 = (t * omega).sin() / sin_o;
    let mut out = [0.0; D_MANIFOLD];
    for i in 0..D_MANIFOLD {
        out[i] = w0 * u[i] + w1 * v[i];
    }
    unit_d(out)
}

#[inline]
pub fn tangent_dir(a: [f64; D_MANIFOLD], b: [f64; D_MANIFOLD]) -> [f64; D_MANIFOLD] {
    let d = dot_d(&a, &b).clamp(-1.0, 1.0);
    let mut tan = [0.0; D_MANIFOLD];
    for i in 0..D_MANIFOLD {
        tan[i] = b[i] - d * a[i];
    }
    unit_d(tan)
}

#[inline]
pub fn geo_angle(a: &[f64; D_MANIFOLD], b: &[f64; D_MANIFOLD]) -> f64 {
    dot_d(a, b).clamp(-1.0, 1.0).acos()
}

// ============================================================================
// Part 1: Formal Logic Operators (Negation Parity, Quantifier Lattice, Bipolar T*)
// ============================================================================

#[derive(Clone, Debug)]
struct PropAtom {
    tokens: FxHashSet<String>,
    chars: FxHashSet<char>,
}

struct BipolarClosure {
    atoms: Vec<PropAtom>,
    t_star: Vec<f64>,
    m: usize,
}

fn strip_neg_and_parity(text: &str) -> (bool, String) {
    let mut neg_cnt = 0usize;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut bare = String::with_capacity(text.len());
    while i < chars.len() {
        let ch = chars[i];
        if i + 1 < chars.len() {
            let next = chars[i + 1];
            let is_two_neg = matches!(
                (ch, next),
                ('并', '非')
                    | ('不', '是')
                    | ('没', '有')
                    | ('无', '法')
                    | ('未', '能')
                    | ('不', '再')
                    | ('绝', '不')
                    | ('不', '能')
                    | ('不', '会')
                    | ('不', '要')
                    | ('并', '不')
                    | ('并', '没')
            );
            if is_two_neg {
                neg_cnt += 1;
                i += 2;
                continue;
            }
        }
        if matches!(ch, '不' | '没' | '非' | '无' | '未') {
            neg_cnt += 1;
        } else {
            bare.push(ch);
        }
        i += 1;
    }
    ((neg_cnt % 2) == 1, bare)
}

/// Pure Aristotelian formal quantifier / modality strength (ZERO domain content!):
/// Returns (universal_necessity_level, existential_hedged_level, comparative_causal_level).
fn formal_modality_vector(text: &str) -> (f64, f64, f64) {
    let univ_ops = [
        "所有", "全部", "一切", "凡是", "必然", "必定", "一定", "绝对", "完全", "唯一", "总是",
        "都", "必须", "只能", "永远", "任何", "毫无", "绝不", "肯定", "无可比拟", "关键",
    ];
    let exist_ops = [
        "有些", "有的", "部分", "可能", "也许", "未必", "不一定", "并非都", "往往", "通常",
        "大多", "一些", "有时", "较", "相对", "有助于", "可以", "能够", "逐步",
    ];
    let causal_ops = [
        "因为", "由于", "导致", "引起", "造成", "因此", "所以", "从而", "进而", "使得", "说明",
        "决定", "取决于", "源于", "源于", "源于", "归因", "关键", "唯一原因",
    ];
    let u = univ_ops.iter().filter(|&&p| text.contains(p)).count() as f64;
    let e = exist_ops.iter().filter(|&&p| text.contains(p)).count() as f64;
    let c = causal_ops.iter().filter(|&&p| text.contains(p)).count() as f64;
    ((u / 2.0).min(1.5), (e / 2.0).min(1.5), (c / 2.0).min(1.5))
}

fn atom_sim(a: &PropAtom, b: &PropAtom, sys: &HermitCrabSystem) -> f64 {
    if a.tokens.is_empty() || b.tokens.is_empty() {
        if a.chars.is_empty() || b.chars.is_empty() {
            return 0.0;
        }
        let ov = a.chars.intersection(&b.chars).count() as f64;
        if ov == 0.0 {
            return 0.0;
        }
        let denom = ((a.chars.len() * b.chars.len()) as f64).sqrt() + 1e-9;
        return (ov / denom).powi(2) * 0.65;
    }
    let mut inter_w = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for w in &a.tokens {
        let idf = sys.engine.word_id(w).map(|id| sys.engine.idf(id)).unwrap_or(2.5);
        da += idf * idf;
        if b.tokens.contains(w) {
            inter_w += idf * idf;
        }
    }
    for w in &b.tokens {
        let idf = sys.engine.word_id(w).map(|id| sys.engine.idf(id)).unwrap_or(2.5);
        db += idf * idf;
    }
    if inter_w > 0.0 {
        (inter_w / (da.sqrt() * db.sqrt() + 1e-9)).powf(1.5)
    } else {
        let ov = a.chars.intersection(&b.chars).count() as f64;
        if ov == 0.0 {
            return 0.0;
        }
        let denom = ((a.chars.len() * b.chars.len()) as f64).sqrt() + 1e-9;
        (ov / denom).powi(2) * 0.55
    }
}

fn make_atom(text: &str, sys: &HermitCrabSystem) -> (bool, PropAtom) {
    let (is_neg, bare) = strip_neg_and_parity(text);
    let mut toks: FxHashSet<String> = sys.tokenize_readonly(&bare, 14).into_iter().collect();
    if toks.is_empty() {
        toks = sys.tokenize_readonly(text, 14).into_iter().collect();
    }
    let chars: FxHashSet<char> = bare
        .chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c) || c.is_ascii_alphanumeric())
        .collect();
    (is_neg, PropAtom { tokens: toks, chars })
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n' | ';' | '!' | '?') {
            let s = text[start..idx].trim();
            if s.chars().count() >= 4 {
                out.push(s);
            }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    if tail.chars().count() >= 4 {
        out.push(tail);
    }
    out
}

fn split_commas(sent: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in sent.char_indices() {
        if matches!(ch, '，' | ',' | '、') {
            let s = sent[start..idx].trim();
            if s.chars().count() >= 2 {
                out.push(s);
            }
            start = idx + ch.len_utf8();
        }
    }
    let tail = sent[start..].trim();
    if tail.chars().count() >= 2 {
        out.push(tail);
    }
    out
}

fn has_any(s: &str, pats: &[&str]) -> bool {
    pats.iter().any(|p| s.contains(p))
}

fn split_copula(c: &str) -> Option<(&str, &str, bool)> {
    for cop in ["都是", "均是", "全都是", "必然是", "一定是", "才是", "就是", "属于", "是"] {
        if let Some(pos) = c.find(cop) {
            let lhs = c[..pos].trim();
            let rhs = c[pos + cop.len()..].trim();
            if lhs.chars().count() >= 2 && rhs.chars().count() >= 2 {
                let pre = &c[..pos];
                let neg_before = pre.ends_with('不') || pre.ends_with('非') || pre.ends_with('没');
                return Some((lhs, rhs, neg_before));
            }
        }
    }
    None
}

impl BipolarClosure {
    fn build(passage: &str, sys: &HermitCrabSystem) -> Self {
        let mut atoms: Vec<PropAtom> = Vec::new();
        let mut edges: Vec<(usize, bool, usize, bool, f64)> = Vec::new();

        let mut get_or_add = |atom: PropAtom| -> usize {
            let mut best_i = None;
            let mut best_s = 0.0;
            for (idx, existing) in atoms.iter().enumerate() {
                let s = atom_sim(&atom, existing, sys);
                if s > best_s {
                    best_s = s;
                    best_i = Some(idx);
                }
            }
            if let Some(idx) = best_i {
                if best_s >= 0.54 {
                    return idx;
                }
            }
            let idx = atoms.len();
            atoms.push(atom);
            idx
        };

        let nec_pats = ["只有", "除非", "必须先", "仅当"];
        let fwd_pats = ["如果", "只要", "凡是", "所有", "一切", "倘若", "假如", "一旦", "因为"];
        let con_pats = ["那么", "都会", "必然", "必定", "一定", "所以", "因此", "于是", "导致", "说明", "表明", "可见", "就", "则", "才"];

        for sent in split_sentences(passage) {
            let clauses = split_commas(sent);
            if clauses.len() == 1 {
                let c = clauses[0];
                if has_any(c, &nec_pats) && c.contains('才') {
                    if let Some(pos) = c.find('才') {
                        let p_part = c[..pos].trim();
                        let q_part = c[pos + '才'.len_utf8()..].trim();
                        if p_part.chars().count() >= 2 && q_part.chars().count() >= 2 {
                            let (pn, pa) = make_atom(p_part, sys);
                            let (qn, qa) = make_atom(q_part, sys);
                            let ip = get_or_add(pa);
                            let iq = get_or_add(qa);
                            edges.push((iq, qn, ip, pn, 0.95));
                            continue;
                        }
                    }
                }
                if let Some((lhs, rhs, neg_before)) = split_copula(c) {
                    let (ln, la) = make_atom(lhs, sys);
                    let (mut rn, ra) = make_atom(rhs, sys);
                    if neg_before {
                        rn = !rn;
                    }
                    let il = get_or_add(la);
                    let ir = get_or_add(ra);
                    let w = if has_any(lhs, &fwd_pats) { 0.92 } else { 0.70 };
                    edges.push((il, ln, ir, rn, w));
                } else {
                    let (_, a) = make_atom(c, sys);
                    let _ = get_or_add(a);
                }
                continue;
            }

            for i in 0..clauses.len() - 1 {
                let c1 = clauses[i];
                let c2 = clauses[i + 1];
                let (n1, a1) = make_atom(c1, sys);
                let (n2, a2) = make_atom(c2, sys);
                let i1 = get_or_add(a1);
                let i2 = get_or_add(a2);

                if has_any(c1, &nec_pats) {
                    if c1.contains("除非") && c2.contains("否则") {
                        edges.push((i1, !n1, i2, n2, 0.95));
                    } else {
                        edges.push((i2, n2, i1, n1, 0.95));
                    }
                } else if has_any(c1, &fwd_pats) || has_any(c2, &con_pats) {
                    edges.push((i1, n1, i2, n2, 0.92));
                } else {
                    edges.push((i1, n1, i2, n2, 0.45));
                }
            }
        }

        let m = atoms.len();
        let dim = 2 * m;
        let mut t = vec![0.0f64; dim * dim];
        for i in 0..dim {
            t[i * dim + i] = 1.0;
        }
        let state = |idx: usize, is_neg: bool| -> usize {
            if is_neg { idx + m } else { idx }
        };
        let flip = |st: usize| -> usize {
            if st >= m { st - m } else { st + m }
        };

        for (i_src, sn, i_dst, dn, w) in edges {
            let u = state(i_src, sn);
            let v = state(i_dst, dn);
            if w > t[u * dim + v] {
                t[u * dim + v] = w;
            }
            let nv = flip(v);
            let nu = flip(u);
            if w > t[nv * dim + nu] {
                t[nv * dim + nu] = w;
            }
        }

        let mut cur = t;
        for _ in 0..3 {
            let mut nxt = cur.clone();
            for i in 0..dim {
                for k in 0..dim {
                    let aik = cur[i * dim + k];
                    if aik < 0.05 {
                        continue;
                    }
                    for j in 0..dim {
                        let cand = aik * cur[k * dim + j] * 0.94;
                        if cand > nxt[i * dim + j] {
                            nxt[i * dim + j] = cand;
                        }
                    }
                }
            }
            cur = nxt;
        }

        Self { atoms, t_star: cur, m }
    }

    fn score_option(&self, opt: &str, sys: &HermitCrabSystem) -> [f64; 4] {
        if self.m == 0 {
            return [0.0; 4];
        }
        let dim = 2 * self.m;
        let flip = |st: usize| -> usize {
            if st >= self.m { st - self.m } else { st + self.m }
        };
        let match_state = |span: &str| -> Option<(usize, f64)> {
            let (is_neg, atom) = make_atom(span, sys);
            let mut best_i = None;
            let mut best_s = 0.0;
            for (idx, a) in self.atoms.iter().enumerate() {
                let s = atom_sim(&atom, a, sys);
                if s > best_s {
                    best_s = s;
                    best_i = Some(idx);
                }
            }
            best_i.and_then(|i| {
                if best_s >= 0.14 {
                    Some((if is_neg { i + self.m } else { i }, best_s))
                } else {
                    None
                }
            })
        };

        let mut fwd_entail = 0.0f64;
        let mut contra_entail = 0.0f64;
        let mut fallacy_rev = 0.0f64;
        let mut counter_ex = 0.0f64;

        let clauses = split_commas(opt);
        if clauses.len() >= 2 {
            let nec = has_any(clauses[0], &["只有", "除非", "仅当"]);
            let (lhs, rhs) = if nec {
                (clauses[1], clauses[0])
            } else {
                (clauses[0], clauses[clauses.len() - 1])
            };
            if let (Some((u, su)), Some((v, sv))) = (match_state(lhs), match_state(rhs)) {
                let pair_conf = (su * sv).sqrt();
                let t_uv = self.t_star[u * dim + v];
                let t_vu = self.t_star[v * dim + u];
                let t_u_nv = self.t_star[u * dim + flip(v)];
                fwd_entail = fwd_entail.max(t_uv * pair_conf);
                if u >= self.m && v >= self.m {
                    contra_entail = contra_entail.max(t_uv * pair_conf);
                }
                if t_vu > t_uv + 0.15 {
                    fallacy_rev = fallacy_rev.max((t_vu - t_uv) * pair_conf);
                }
                if t_u_nv > 0.35 {
                    counter_ex = counter_ex.max(t_u_nv * pair_conf);
                }
            }
        } else if let Some((lhs, rhs, neg_before)) = split_copula(opt) {
            let rhs_str = if neg_before {
                format!("不{}", rhs)
            } else {
                rhs.to_string()
            };
            if let (Some((u, su)), Some((v, sv))) = (match_state(lhs), match_state(&rhs_str)) {
                let pair_conf = (su * sv).sqrt();
                let t_uv = self.t_star[u * dim + v];
                let t_vu = self.t_star[v * dim + u];
                let t_u_nv = self.t_star[u * dim + flip(v)];
                fwd_entail = fwd_entail.max(t_uv * pair_conf);
                if t_vu > t_uv + 0.15 {
                    fallacy_rev = fallacy_rev.max((t_vu - t_uv) * pair_conf);
                }
                if t_u_nv > 0.35 {
                    counter_ex = counter_ex.max(t_u_nv * pair_conf);
                }
            }
        } else if let Some((st, s_conf)) = match_state(opt) {
            let start_st = 0usize;
            let end_st = self.m - 1;
            fwd_entail = self.t_star[start_st * dim + st] * s_conf;
            counter_ex = self.t_star[st * dim + flip(end_st)]
                .max(self.t_star[end_st * dim + flip(st)])
                * s_conf;
            if st >= self.m {
                contra_entail = self.t_star[flip(end_st) * dim + st] * s_conf;
            }
        }
        [fwd_entail, contra_entail, fallacy_rev, counter_ex]
    }
}

// ============================================================================
// Part 2: Nested De Casteljau Multi-Layer Moving Frame Extraction
// ============================================================================

#[derive(Clone, Debug)]
pub struct MultiLayerMovingFrames {
    pub l0_poles: [[f64; D_MANIFOLD]; 4],
    pub l1_mid: [[f64; D_MANIFOLD]; 3],
    pub l2_rod_mid: [[f64; D_MANIFOLD]; 2],
    pub l1_contraction: f64,
    pub l1_bridge_align: f64,
    pub l2_rod_forward: f64,
    pub l2_rod_smoothness: f64,
    pub l2_rod_span: f64,
    pub l3_goal_cos: f64,
}

pub fn extract_multilayer_frames(poles: [[f64; D_MANIFOLD]; 4]) -> MultiLayerMovingFrames {
    let p = [unit_d(poles[0]), unit_d(poles[1]), unit_d(poles[2]), unit_d(poles[3])];

    let eval_at = |t: f64| -> ([[f64; D_MANIFOLD]; 3], [[f64; D_MANIFOLD]; 2], [f64; D_MANIFOLD]) {
        let l1 = [
            slerp_d(p[0], p[1], t),
            slerp_d(p[1], p[2], t),
            slerp_d(p[2], p[3], t),
        ];
        let l2 = [slerp_d(l1[0], l1[1], t), slerp_d(l1[1], l1[2], t)];
        let l3 = slerp_d(l2[0], l2[1], t);
        (l1, l2, l3)
    };

    let (_, l2_start, _) = eval_at(0.25);
    let (l1_mid, l2_mid, l3_mid) = eval_at(0.50);
    let (_, l2_end, _) = eval_at(0.75);

    let l0_span = geo_angle(&p[0], &p[3]).max(0.05);
    let l1_span = geo_angle(&l1_mid[0], &l1_mid[2]);
    let l1_contraction = (l1_span / l0_span).clamp(0.0, 2.0);
    let ideal_mid = slerp_d(p[0], p[3], 0.5);
    let l1_bridge_align = dot_d(&l1_mid[1], &ideal_mid);

    let goal_tan = tangent_dir(p[0], p[3]);
    let tan_start = tangent_dir(l2_start[0], l2_start[1]);
    let tan_mid = tangent_dir(l2_mid[0], l2_mid[1]);
    let tan_end = tangent_dir(l2_end[0], l2_end[1]);
    let l2_rod_forward = dot_d(&tan_mid, &goal_tan);
    let l2_rod_smoothness = dot_d(&tan_start, &tan_end);
    let l2_rod_span = geo_angle(&l2_mid[0], &l2_mid[1]);
    let l3_goal_cos = dot_d(&l3_mid, &p[3]);

    MultiLayerMovingFrames {
        l0_poles: p,
        l1_mid,
        l2_rod_mid: l2_mid,
        l1_contraction,
        l1_bridge_align,
        l2_rod_forward,
        l2_rod_smoothness,
        l2_rod_span,
        l3_goal_cos,
    }
}

// ============================================================================
// Part 3: Per-Mode Elastic Multi-Layer Frame Bank (Rich Specialization, NOT 2/2 Collapse!)
// ============================================================================

#[derive(Clone)]
struct ElasticPoleSet<const K: usize> {
    poles: [[f64; D_MANIFOLD]; K],
    support: u64,
    ema_disp: f64,
}

impl<const K: usize> ElasticPoleSet<K> {
    fn mean_dev(&self, obs: &[[f64; D_MANIFOLD]; K]) -> f64 {
        let mut s = 0.0;
        for i in 0..K {
            s += 1.0 - dot_d(&self.poles[i], &obs[i]).clamp(-1.0, 1.0);
        }
        s / (K as f64)
    }
}

struct ElasticLayerBank<const K: usize> {
    frames: Vec<ElasticPoleSet<K>>,
    max_frames: usize,
    dead_zone: f64,
    split_thresh: f64,
    base_lr: f64,
    inertia_beta: f64,
    total_obs: u64,
    dead_zone_hits: u64,
}

impl<const K: usize> ElasticLayerBank<K> {
    fn new(max_frames: usize, dead_zone: f64, split_thresh: f64) -> Self {
        Self {
            frames: Vec::with_capacity(max_frames),
            max_frames,
            dead_zone,
            split_thresh,
            base_lr: 0.16,
            inertia_beta: 0.05,
            total_obs: 0,
            dead_zone_hits: 0,
        }
    }

    fn coherence(&self, obs: &[[f64; D_MANIFOLD]; K]) -> f64 {
        if self.frames.is_empty() {
            return 0.0;
        }
        let mut best = -1e9f64;
        for fr in &self.frames {
            let dev = fr.mean_dev(obs);
            let mass = ((fr.support as f64).ln_1p() * 0.012).min(0.06);
            let sc = (1.0 - dev) + mass;
            if sc > best {
                best = sc;
            }
        }
        best
    }

    fn observe_positive(&mut self, obs: &[[f64; D_MANIFOLD]; K]) {
        self.total_obs += 1;
        let mut best_i = None;
        let mut best_dev = f64::INFINITY;
        for (i, fr) in self.frames.iter().enumerate() {
            let d = fr.mean_dev(obs);
            if d < best_dev {
                best_dev = d;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            if best_dev <= self.dead_zone {
                self.frames[i].support += 1;
                self.frames[i].ema_disp *= 0.96;
                self.dead_zone_hits += 1;
                return;
            }
            if best_dev <= self.split_thresh || self.frames.len() >= self.max_frames {
                let fr = &mut self.frames[i];
                let alpha = self.base_lr / (1.0 + self.inertia_beta * (fr.support as f64));
                let mut disp = 0.0;
                for p in 0..K {
                    let old = fr.poles[p];
                    let nw = slerp_d(old, obs[p], alpha);
                    disp += (1.0 - dot_d(&old, &nw).clamp(-1.0, 1.0)).max(0.0).sqrt();
                    fr.poles[p] = nw;
                }
                fr.support += 1;
                fr.ema_disp = 0.92 * fr.ema_disp + 0.08 * (disp / (K as f64));
                return;
            }
        }
        self.frames.push(ElasticPoleSet {
            poles: *obs,
            support: 1,
            ema_disp: 0.10,
        });
    }

    fn repel_negative(&mut self, neg_obs: &[[f64; D_MANIFOLD]; K], strength: f64) {
        if self.frames.is_empty() {
            return;
        }
        let mut best_i = 0;
        let mut best_dev = f64::INFINITY;
        for (i, fr) in self.frames.iter().enumerate() {
            let d = fr.mean_dev(neg_obs);
            if d < best_dev {
                best_dev = d;
                best_i = i;
            }
        }
        if best_dev < self.split_thresh {
            let fr = &mut self.frames[best_i];
            let alpha = (strength / (1.0 + self.inertia_beta * (fr.support as f64))).min(0.05);
            for p in 0..K {
                let mut away = [0.0; D_MANIFOLD];
                for j in 0..D_MANIFOLD {
                    away[j] = fr.poles[p][j] - alpha * neg_obs[p][j];
                }
                fr.poles[p] = unit_d(away);
            }
        }
    }

    fn crystallized(&self) -> usize {
        self.frames.iter().filter(|f| f.support >= 20 && f.ema_disp < 0.005).count()
    }

    fn dz_rate(&self) -> f64 {
        if self.total_obs == 0 {
            0.0
        } else {
            100.0 * (self.dead_zone_hits as f64) / (self.total_obs as f64)
        }
    }
}

// ============================================================================
// Part 4: Question Encoding in Real Concept-Gap + Multi-Constraint + Quantifier Space
// ============================================================================

struct LogiQuestion {
    text: String,
    options: Vec<String>,
    answer: usize,
    q_type: &'static str,
    mode_id: usize,
    is_invert: bool,
}

fn load_logiqa(path: &Path) -> std::io::Result<Vec<LogiQuestion>> {
    let f = File::open(path)?;
    let r = BufReader::new(f);
    let mut out = Vec::new();
    for line_res in r.lines() {
        let Ok(line) = line_res else { continue };
        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else { continue };
        let text = val.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let question = val.get("question").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let ans = val.get("answer").and_then(|v| v.as_u64()).unwrap_or(99) as usize;
        let Some(opts_arr) = val.get("options").and_then(|v| v.as_array()) else { continue };
        let options: Vec<String> = opts_arr
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        if options.len() < 2 || ans >= options.len() {
            continue;
        }
        let is_invert = has_any(
            &question,
            &["削弱", "质疑", "反驳", "不能", "除外", "错误", "不属于", "不符合", "无法", "不可能", "假", "不足"],
        );
        let (q_type, mode_id) = if has_any(&question, &["削弱", "质疑", "反驳", "动摇", "不足", "缺陷"]) {
            ("weaken", 2)
        } else if has_any(&question, &["加强", "支持", "前提", "假设", "解释", "依赖"]) {
            ("strengthen", 1)
        } else if has_any(&question, &["定义", "属于"]) {
            ("definition", 3)
        } else if has_any(&question, &["推出", "结论", "由此"]) {
            ("deduce", 0)
        } else {
            ("other", 4)
        };
        out.push(LogiQuestion {
            text,
            options,
            answer: ans,
            q_type,
            mode_id,
            is_invert,
        });
    }
    Ok(out)
}

fn organ1_concept_sim(a_coords: &[crate::engine::SpaceCoord], b_coords: &[crate::engine::SpaceCoord]) -> f64 {
    let mut sim = 0.0;
    for ac in a_coords {
        for bc in b_coords {
            if ac.space_id == bc.space_id {
                let c3 = (ac.y3d[0] * bc.y3d[0] + ac.y3d[1] * bc.y3d[1] + ac.y3d[2] * bc.y3d[2]).max(0.0);
                sim += ac.weight * bc.weight * (0.25 + 0.75 * c3);
            }
        }
    }
    sim.clamp(0.0, 1.5)
}

fn idf_recall_precision(sys: &HermitCrabSystem, target: &[String], cand: &[String]) -> (f64, f64) {
    if target.is_empty() || cand.is_empty() {
        return (0.0, 0.0);
    }
    let t_set: FxHashSet<&str> = target.iter().map(|s| s.as_str()).collect();
    let c_set: FxHashSet<&str> = cand.iter().map(|s| s.as_str()).collect();
    let mut inter = 0.0;
    let mut t_sum = 0.0;
    let mut c_sum = 0.0;
    for w in &t_set {
        let idf = sys.engine.word_id(w).map(|id| sys.engine.idf(id)).unwrap_or(2.5);
        t_sum += idf;
        if c_set.contains(w) {
            inter += idf;
        }
    }
    for w in &c_set {
        let idf = sys.engine.word_id(w).map(|id| sys.engine.idf(id)).unwrap_or(2.5);
        c_sum += idf;
    }
    (inter / (t_sum + 1e-9), inter / (c_sum + 1e-9))
}

/// Pairwise Organ-1 + token similarity between an option and all other sibling options (centrality!).
/// On multiple-choice exams, outliers vs consensus clusters carry strong structural geometry.
struct OptionGeometry {
    frames: MultiLayerMovingFrames,
    /// [0..4]:   L0 (6D law coh, W_trans, global Organ-1 sim, global IDF overlap)
    /// [4..14]:  L1 (Bipolar T* [4], Premise-only & Conclusion-only gap bridge [3], Conjunctive multi-clause min/mean [2], Quantifier cone violation [1])
    /// [14..24]: L2 (L1 contraction, L1 bridge align, L2 rod forward, L2 rod smoothness κ, L2 rod span, L3 goal cos, 1.33M SO(3) bridge, sibling contrast, option length/density balance, negation parity match)
    layer_signals: [f64; 24],
}

fn encode_question_options(q: &LogiQuestion, sys: &HermitCrabSystem) -> Vec<OptionGeometry> {
    // 1) Structural Premise vs Conclusion decomposition
    let sents = split_sentences(&q.text);
    let (prem_text, conc_text) = if sents.len() >= 2 {
        // Check if an explicit conclusion marker sits in one of the later sentences
        let mut conc_idx = sents.len() - 1;
        for (idx, s) in sents.iter().enumerate().skip(1) {
            if has_any(s, &["因此", "所以", "由此", "可见", "显然", "认为", "得出", "说明", "可以预见"]) {
                conc_idx = idx;
            }
        }
        (sents[..conc_idx].join("。"), sents[conc_idx..].join("。"))
    } else {
        let cl = split_commas(&q.text);
        if cl.len() >= 2 {
            let sp = cl.len() - 1;
            (cl[..sp].join("，"), cl[sp].to_string())
        } else {
            (q.text.clone(), q.text.clone())
        }
    };

    // Token sets for Premise, Conclusion, and STRICTLY EXCLUSIVE Premise-Only / Conclusion-Only gap poles!
    let prem_toks = sys.tokenize_readonly(&prem_text, 18);
    let conc_toks = sys.tokenize_readonly(&conc_text, 16);
    let full_toks = sys.tokenize_readonly(&q.text, 24);

    let p_set: FxHashSet<&str> = prem_toks.iter().map(|s| s.as_str()).collect();
    let c_set: FxHashSet<&str> = conc_toks.iter().map(|s| s.as_str()).collect();
    let prem_only_toks: Vec<String> = prem_toks.iter().filter(|w| !c_set.contains(w.as_str())).cloned().collect();
    let conc_only_toks: Vec<String> = conc_toks.iter().filter(|w| !p_set.contains(w.as_str())).cloned().collect();

    let to_ids = |ts: &[String]| -> Vec<u32> { ts.iter().filter_map(|w| sys.engine.word_id(w)).collect() };
    let prem_only_ids = to_ids(&prem_only_toks);
    let conc_only_ids = to_ids(&conc_only_toks);
    let full_ids = to_ids(&full_toks);

    let prem_only_coords = sys.engine.encode_concept_signature(&prem_only_ids, 6, 0.012);
    let conc_only_coords = sys.engine.encode_concept_signature(&conc_only_ids, 6, 0.012);
    let full_coords = sys.engine.encode_concept_signature(&full_ids, 6, 0.012);

    // Multi-Clause Constraint Poles {C_1..C_m} for Conjunctive AND-gate (especially Definition & Multi-Condition!)
    let raw_clauses = split_clauses(&q.text);
    let clause_poles: Vec<(Vec<String>, Vec<crate::engine::SpaceCoord>)> = raw_clauses
        .iter()
        .take(6)
        .map(|c| {
            let ct = sys.tokenize_readonly(c, 8);
            let cids = to_ids(&ct);
            let cc = sys.engine.encode_concept_signature(&cids, 4, 0.015);
            (ct, cc)
        })
        .filter(|(ct, _)| !ct.is_empty())
        .collect();

    // Organ 3 6D trajectory & W_trans
    let p_pairs: Vec<(&str, Vec<String>)> = raw_clauses
        .iter()
        .take(6)
        .map(|&c| (c, sys.tokenize_readonly(c, 8)))
        .collect();
    let (_, p_traj) = sys.sensory.sense_clauses_readonly(&p_pairs);
    let s_prem = p_traj.first().copied().unwrap_or([0.0; 6]);
    let s_mid = p_traj.get(p_traj.len() / 2).copied().unwrap_or(s_prem);
    let s_conc = p_traj.last().copied().unwrap_or(s_prem);
    let s_pred = sys.sensory.predict_outcome(s_prem, s_mid);

    // Formal Modality/Quantifier Lattice of Passage
    let (p_univ, p_exist, p_causal) = formal_modality_vector(&q.text);
    let (p_neg_conc, _) = strip_neg_and_parity(&conc_text);

    // Bipolar Directed Logic Cone T*
    let cone = BipolarClosure::build(&q.text, sys);
    let pol_sign = if q.is_invert { -1.0 } else { 1.0 };

    // Pre-tokenize all options so we can compute sibling contrast geometry (how option differs from distractors)
    let opt_toks_all: Vec<Vec<String>> = q.options.iter().map(|o| sys.tokenize_readonly(o, 16)).collect();
    let opt_coords_all: Vec<Vec<crate::engine::SpaceCoord>> = opt_toks_all
        .iter()
        .map(|ts| sys.engine.encode_concept_signature(&to_ids(ts), 6, 0.012))
        .collect();

    // First pass: collect raw option metrics so we can center poles onto the full unit sphere S^{15}
    // (avoiding single-hemisphere 2/2 collapse!)
    let mut raw_list = Vec::with_capacity(q.options.len());
    for (oi, opt) in q.options.iter().enumerate() {
        let o_toks = &opt_toks_all[oi];
        let o_ids = to_ids(o_toks);
        let o_coords = &opt_coords_all[oi];

        let sim_full = organ1_concept_sim(&full_coords, o_coords);
        let (rec_full, prec_full) = idf_recall_precision(sys, &full_toks, o_toks);
        let ov_full = 0.5 * (rec_full + prec_full);

        // GAP-BRIDGE GEOMETRY: alignment strictly with Premise-ONLY vs Conclusion-ONLY poles!
        let sim_po = organ1_concept_sim(&prem_only_coords, o_coords);
        let sim_co = organ1_concept_sim(&conc_only_coords, o_coords);
        let (rec_po, prec_po) = idf_recall_precision(sys, &prem_only_toks, o_toks);
        let (rec_co, prec_co) = idf_recall_precision(sys, &conc_only_toks, o_toks);
        let hit_po = sim_po + 0.6 * (rec_po + prec_po);
        let hit_co = sim_co + 0.6 * (rec_co + prec_co);
        // True Gap Bridge = geometric mean of hitting BOTH open ends of the gap!
        let true_gap_bridge = (hit_po * hit_co).sqrt();
        let gap_asymmetry = hit_co - hit_po; // >0 = targets conclusion directly (key for weaken/deduce!)

        // MULTI-CONSTRAINT CONJUNCTION (min-pole & coverage across passage clauses C_1..C_m!)
        let mut cl_scores = Vec::with_capacity(clause_poles.len());
        for (ct, cc) in &clause_poles {
            let cs = organ1_concept_sim(cc, o_coords);
            let (rc, pc) = idf_recall_precision(sys, ct, o_toks);
            cl_scores.push((cs + 0.7 * rc.max(pc)).min(1.5));
        }
        let (conj_min, conj_cov) = if cl_scores.is_empty() {
            (0.0, 0.0)
        } else {
            let mut sorted = cl_scores.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            // 2nd lowest clause coverage (robust AND-gate against single filler clause)
            let robust_min = sorted[(sorted.len() / 3).min(sorted.len() - 1)];
            let cov = cl_scores.iter().filter(|&&x| x >= 0.18).count() as f64 / (cl_scores.len() as f64);
            (robust_min, cov)
        };

        // QUANTIFIER & MODALITY CONE VIOLATION:
        // Universal option from non-universal/hedged passage = overclaim penalty!
        let (o_univ, o_exist, o_causal) = formal_modality_vector(opt);
        let overclaim_violation = (o_univ - p_univ).max(0.0) * (1.0 + p_exist) - 0.35 * (o_exist - o_univ).max(0.0);
        let causal_match = (o_causal * (0.3 + p_causal)).min(1.0);

        // Negation parity relation to passage conclusion
        let (o_neg, _) = strip_neg_and_parity(opt);
        let neg_flip_match = if (o_neg != p_neg_conc) == q.is_invert { 1.0 } else { -1.0 };

        // Sibling Contrast (how central vs outlier this option is relative to the other 3 options in Organ-1 space!)
        let mut sib_sum = 0.0;
        let mut sib_cnt = 0.0;
        for oj in 0..q.options.len() {
            if oj != oi {
                let s_org = organ1_concept_sim(o_coords, &opt_coords_all[oj]);
                let (sr, sp) = idf_recall_precision(sys, o_toks, &opt_toks_all[oj]);
                sib_sum += s_org + 0.5 * (sr + sp);
                sib_cnt += 1.0;
            }
        }
        let sib_centrality = if sib_cnt > 0.0 { sib_sum / sib_cnt } else { 0.0 };

        // 1.33M-doc SO(3) cross-space bridge between non-overlapping option tokens & passage
        let mut joint_ids: Vec<u32> = full_ids.iter().copied().take(4).collect();
        for &oid in &o_ids {
            if !joint_ids.contains(&oid) {
                joint_ids.push(oid);
                if joint_ids.len() >= 8 {
                    break;
                }
            }
        }
        let so3_strength = sys
            .engine
            .infer_cross_space_so3(&joint_ids)
            .first()
            .map(|b| b.joint_score)
            .unwrap_or(0.0);

        // Organ 3 6D sense + W_trans
        let o_cl = split_clauses(opt);
        let o_pairs: Vec<(&str, Vec<String>)> = o_cl
            .into_iter()
            .take(4)
            .map(|c| (c, sys.tokenize_readonly(c, 8)))
            .collect();
        let (_, o_traj) = sys.sensory.sense_clauses_readonly(&o_pairs);
        let s_opt = o_traj.last().copied().unwrap_or([0.0; 6]);
        let s_opt_signed = if q.is_invert { negate6(s_opt) } else { s_opt };

        let trans_cos = if norm6(s_pred) > 0.05 && norm6(s_opt) > 0.05 {
            dot6(unit6(s_pred), unit6(s_opt)) * pol_sign
        } else {
            0.0
        };
        let mut full_6d = p_traj.clone();
        if norm6(s_opt_signed) > 0.05 {
            full_6d.push(s_opt_signed);
        }
        let (l0_6d_coh, _) = sys.bezier_bank.best_law_coherence(&full_6d);

        // Bipolar Logic Cone T*
        let cone_sc = cone.score_option(opt, sys);

        // Relative information density (token richness, normalized later across 4 options)
        let opt_len_log = (opt.chars().count().max(1) as f64).ln();

        raw_list.push((
            s_opt_signed,
            l0_6d_coh,
            trans_cos,
            sim_full,
            ov_full,
            cone_sc,
            true_gap_bridge,
            gap_asymmetry,
            hit_po,
            hit_co,
            conj_min,
            conj_cov,
            overclaim_violation,
            causal_match,
            neg_flip_match,
            sib_centrality,
            so3_strength,
            opt_len_log,
        ));
    }

    // Compute question-level mean across the 4 options so the S^{15} moving poles are ZERO-CENTERED
    // (making options spread cleanly across all quadrants of S^{15} instead of collapsing into 2/2 frames!)
    let n_o = raw_list.len().max(1) as f64;
    let mean_gap = raw_list.iter().map(|x| x.6).sum::<f64>() / n_o;
    let mean_asym = raw_list.iter().map(|x| x.7).sum::<f64>() / n_o;
    let mean_cmin = raw_list.iter().map(|x| x.10).sum::<f64>() / n_o;
    let mean_ccov = raw_list.iter().map(|x| x.11).sum::<f64>() / n_o;
    let mean_over = raw_list.iter().map(|x| x.12).sum::<f64>() / n_o;
    let mean_sib = raw_list.iter().map(|x| x.15).sum::<f64>() / n_o;
    let mean_so3 = raw_list.iter().map(|x| x.16).sum::<f64>() / n_o;
    let mean_len = raw_list.iter().map(|x| x.17).sum::<f64>() / n_o;

    // Build centered S^{15} outer poles P0^(0)..P3^(0) & extract nested De Casteljau moving frames!
    let mut p0_raw = [0.0; D_MANIFOLD];
    p0_raw[0..6].copy_from_slice(&s_prem);
    p0_raw[6] = 0.8;
    p0_raw[7] = -0.8;
    p0_raw[10] = 0.7;
    p0_raw[12] = -0.5;
    p0_raw[14] = pol_sign;
    let p0 = unit_d(p0_raw);

    let s_target = if q.is_invert { negate6(s_conc) } else { s_conc };
    let mut p3_raw = [0.0; D_MANIFOLD];
    p3_raw[0..6].copy_from_slice(&s_target);
    p3_raw[6] = -0.5;
    p3_raw[7] = 0.9;
    p3_raw[8] = 0.9; // Ideal centered gap bridge
    p3_raw[9] = 0.6; // Conjunctive satisfaction
    p3_raw[10] = if q.is_invert { -0.7 } else { 0.8 };
    p3_raw[12] = -0.8; // Zero overclaim / zero fallacy
    p3_raw[13] = if q.is_invert { 0.9 } else { -0.4 };
    p3_raw[14] = pol_sign;
    let p3 = unit_d(p3_raw);

    let mut out = Vec::with_capacity(raw_list.len());
    for item in raw_list {
        let (
            s_opt_signed,
            l0_6d_coh,
            trans_cos,
            sim_full,
            ov_full,
            cone_sc,
            true_gap_bridge,
            gap_asymmetry,
            hit_po,
            hit_co,
            conj_min,
            conj_cov,
            overclaim_violation,
            causal_match,
            neg_flip_match,
            sib_centrality,
            so3_strength,
            opt_len_log,
        ) = item;

        // Pole P1^(0): Context-Gap Moving Anchor (passage mid + centered gap-bridge & SO(3)!)
        let mut p1_raw = [0.0; D_MANIFOLD];
        p1_raw[0..6].copy_from_slice(&s_mid);
        p1_raw[6] = (hit_po - hit_co) * 1.5;
        p1_raw[7] = (gap_asymmetry - mean_asym) * 2.0;
        p1_raw[8] = (true_gap_bridge - mean_gap) * 2.5;
        p1_raw[9] = (conj_cov - mean_ccov) * 2.0;
        p1_raw[10] = cone_sc[0] * pol_sign;
        p1_raw[11] = (so3_strength - mean_so3) * 2.0;
        p1_raw[12] = -(overclaim_violation - mean_over) * 1.5;
        p1_raw[14] = pol_sign;
        p1_raw[15] = (sib_centrality - mean_sib) * 2.0;
        let p1 = unit_d(p1_raw);

        // Pole P2^(0): Live Option Pivot Pole (zero-centered across siblings!)
        let mut p2_raw = [0.0; D_MANIFOLD];
        p2_raw[0..6].copy_from_slice(&s_opt_signed);
        p2_raw[6] = (hit_po - hit_co) * 1.2;
        p2_raw[7] = (gap_asymmetry - mean_asym) * 2.0;
        p2_raw[8] = (true_gap_bridge - mean_gap) * 3.0;
        p2_raw[9] = (conj_min - mean_cmin) * 2.5 + (conj_cov - mean_ccov) * 1.5;
        p2_raw[10] = cone_sc[0] * pol_sign + cone_sc[1] * pol_sign;
        p2_raw[11] = (so3_strength - mean_so3) * 2.5;
        p2_raw[12] = -cone_sc[2] * 2.0 - (overclaim_violation - mean_over) * 2.0;
        p2_raw[13] = cone_sc[3] * (-pol_sign) * 2.0 + 0.35 * neg_flip_match;
        p2_raw[14] = pol_sign;
        p2_raw[15] = (sib_centrality - mean_sib) * 2.0;
        let p2 = unit_d(p2_raw);

        let frames = extract_multilayer_frames([p0, p1, p2, p3]);

        let layer_signals = [
            // [0..4] L0 Fixed Frame baseline
            l0_6d_coh,
            trans_cos,
            sim_full,
            ov_full,
            // [4..14] L1 Live Concept-Gap + Multi-Constraint + Bipolar T* + Quantifier Cone
            cone_sc[0] * pol_sign,
            cone_sc[1] * pol_sign,
            -cone_sc[2],
            cone_sc[3] * (-pol_sign),
            true_gap_bridge,
            gap_asymmetry,
            hit_po,
            conj_min,
            conj_cov,
            -overclaim_violation,
            // [14..24] L2 Nested Moving-Frame & Moving-Rod Geometry + 1.33M SO(3) + Contrast
            frames.l1_contraction,
            frames.l1_bridge_align,
            frames.l2_rod_forward,
            frames.l2_rod_smoothness,
            -frames.l2_rod_span,
            frames.l3_goal_cos,
            so3_strength,
            sib_centrality,
            causal_match * 0.5 + 0.3 * neg_flip_match,
            opt_len_log - mean_len,
        ];

        out.push(OptionGeometry { frames, layer_signals });
    }
    out
}

/// Per-Mode Multi-Layer Elastic Moving-Frame Reasoner:
/// Each structural reasoning topology (mode 0..4) owns its OWN Layer-0/1/2 Elastic Law Banks
/// and geometric coupling vector so opposite reasoning laws NEVER cancel out!
struct MultiLayerElasticReasoner {
    l0_banks: Vec<ElasticLayerBank<4>>,
    l1_banks: Vec<ElasticLayerBank<3>>,
    l2_banks: Vec<ElasticLayerBank<2>>,
    mode_weights: [[f64; N_FEATS]; N_MODES],
    stage: u8,
}

impl MultiLayerElasticReasoner {
    fn new(stage: u8) -> Self {
        let mut l0_banks = Vec::with_capacity(N_MODES);
        let mut l1_banks = Vec::with_capacity(N_MODES);
        let mut l2_banks = Vec::with_capacity(N_MODES);
        for _ in 0..N_MODES {
            // Tighter geodesic dead-zone on centered S^{15} -> rich multi-frame specialization!
            l0_banks.push(ElasticLayerBank::new(48, 0.16, 0.38));
            l1_banks.push(ElasticLayerBank::new(48, 0.14, 0.34));
            l2_banks.push(ElasticLayerBank::new(48, 0.12, 0.30));
        }
        Self {
            l0_banks,
            l1_banks,
            l2_banks,
            mode_weights: [[0.0; N_FEATS]; N_MODES],
            stage,
        }
    }

    fn feature_vec(&self, g: &OptionGeometry, mode: usize) -> [f64; N_FEATS] {
        let mut f = [0.0; N_FEATS];
        for i in 0..4 {
            f[i] = g.layer_signals[i];
        }
        if self.stage >= 1 {
            for i in 4..14 {
                f[i] = g.layer_signals[i];
            }
        }
        if self.stage >= 2 {
            for i in 14..24 {
                f[i] = g.layer_signals[i];
            }
        }
        if self.stage >= 3 {
            f[24] = self.l0_banks[mode].coherence(&g.frames.l0_poles);
            f[25] = self.l1_banks[mode].coherence(&g.frames.l1_mid);
            f[26] = self.l2_banks[mode].coherence(&g.frames.l2_rod_mid);
        }
        f
    }

    fn score_options(&self, geoms: &[OptionGeometry], mode: usize) -> Vec<(f64, [f64; N_FEATS])> {
        let raw: Vec<[f64; N_FEATS]> = geoms.iter().map(|g| self.feature_vec(g, mode)).collect();
        let n = raw.len().max(1) as f64;
        let mut mean = [0.0; N_FEATS];
        for r in &raw {
            for j in 0..N_FEATS {
                mean[j] += r[j] / n;
            }
        }
        // Standardize across the 4 options of THIS question so every layer has balanced scale!
        let mut var = [0.0; N_FEATS];
        for r in &raw {
            for j in 0..N_FEATS {
                let d = r[j] - mean[j];
                var[j] += d * d / n;
            }
        }
        let mut out = Vec::with_capacity(raw.len());
        let w = &self.mode_weights[mode];
        for r in raw {
            let mut z = [0.0; N_FEATS];
            let mut sc = 0.0;
            for j in 0..N_FEATS {
                let sd = var[j].sqrt();
                z[j] = if sd > 1e-6 {
                    ((r[j] - mean[j]) / sd).clamp(-2.5, 2.5)
                } else {
                    0.0
                };
                sc += w[j] * z[j];
            }
            out.push((sc, z));
        }
        out
    }

    fn train_step(&mut self, geoms: &[OptionGeometry], mode: usize, ans: usize, lr: f64) {
        if ans >= geoms.len() {
            return;
        }
        if self.stage >= 3 {
            self.l0_banks[mode].observe_positive(&geoms[ans].frames.l0_poles);
            self.l1_banks[mode].observe_positive(&geoms[ans].frames.l1_mid);
            self.l2_banks[mode].observe_positive(&geoms[ans].frames.l2_rod_mid);
        }

        let scored = self.score_options(geoms, mode);
        let true_sc = scored[ans].0;
        let mut worst_neg = None;
        let mut max_neg_sc = f64::NEG_INFINITY;
        for (i, (sc, _)) in scored.iter().enumerate() {
            if i != ans && *sc > max_neg_sc {
                max_neg_sc = *sc;
                worst_neg = Some(i);
            }
        }
        let Some(neg_i) = worst_neg else { return };

        let margin = 0.60;
        if true_sc - max_neg_sc < margin {
            let w = &mut self.mode_weights[mode];
            for j in 0..N_FEATS {
                let grad = scored[ans].1[j] - scored[neg_i].1[j];
                w[j] = (w[j] * 0.9995 + lr * grad).clamp(-3.0, 3.0);
            }
            if self.stage >= 3 {
                self.l0_banks[mode].repel_negative(&geoms[neg_i].frames.l0_poles, 0.045);
                self.l1_banks[mode].repel_negative(&geoms[neg_i].frames.l1_mid, 0.045);
                self.l2_banks[mode].repel_negative(&geoms[neg_i].frames.l2_rod_mid, 0.045);
            }
        }
    }

    fn predict(&self, geoms: &[OptionGeometry], mode: usize) -> usize {
        let scored = self.score_options(geoms, mode);
        let mut best_i = 0;
        let mut best_s = f64::NEG_INFINITY;
        for (i, (sc, _)) in scored.iter().enumerate() {
            if *sc > best_s {
                best_s = *sc;
                best_i = i;
            }
        }
        best_i
    }
}

pub fn run_multilayer_ablation(
    brain_dir: &Path,
    train_path: &Path,
    test_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let sys = HermitCrabSystem::load(
        brain_dir.join("brain_weights.json"),
        brain_dir.join("rag_vault.sqlite"),
    )?;
    println!("==========================================================================");
    println!(" True Concept-Space Multi-Layer Moving-Frame Bézier Ablation (Pure Rust)");
    println!("==========================================================================");
    println!(
        "Loaded 1.33M-doc Brain in {:.2}s (docs={}, spaces={}, vocab={})",
        t0.elapsed().as_secs_f64(),
        sys.total_ingested,
        sys.engine.spaces.len(),
        sys.engine.vocab_size()
    );

    let train_qs = load_logiqa(train_path)?;
    let test_qs = load_logiqa(test_path)?;
    println!(
        "Loaded LogiQA 2.0: train={} questions | unseen test={} questions",
        train_qs.len(),
        test_qs.len()
    );

    let t_enc = Instant::now();
    let train_geoms: Vec<(Vec<OptionGeometry>, usize, usize)> = train_qs
        .iter()
        .map(|q| (encode_question_options(q, &sys), q.mode_id, q.answer))
        .collect();
    let test_geoms: Vec<(Vec<OptionGeometry>, usize, usize, &'static str)> = test_qs
        .iter()
        .map(|q| (encode_question_options(q, &sys), q.mode_id, q.answer, q.q_type))
        .collect();
    println!(
        "Extracted True Concept-Gap + Constraint + Nested Moving Frames for {} Qs in {:.2}s",
        train_qs.len() + test_qs.len(),
        t_enc.elapsed().as_secs_f64()
    );
    println!("--------------------------------------------------------------------------");

    let stage_names = [
        "Stage 0: L0 Fixed Frame Only (定框 + 6D感 + 全局重合)",
        "Stage 1: + L1 Concept-Gap & Constraint Moving Frame (抽第1层概念缺口/多约束/量词/T*动框)",
        "Stage 2: + L2 De Casteljau Moving Rod + 1.33M SO(3) (再抽第2层嵌套动杆 + 切线/曲率κ + 跨空间桥)",
        "Stage 3: + Per-Mode Elastic L0/L1/L2 Law Banks      (分范式三层嵌套弹性定框/动框结晶库)",
    ];

    let mut stage_accs = [0.0f64; 4];
    for stage in 0..4u8 {
        let mut model = MultiLayerElasticReasoner::new(stage);
        for pass in 0..3 {
            let lr = match pass {
                0 => 0.035,
                1 => 0.015,
                _ => 0.006,
            };
            for (geoms, mode, ans) in &train_geoms {
                model.train_step(geoms, *mode, *ans, lr);
            }
        }

        let mut correct = 0usize;
        let mut by_type: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        for (geoms, mode, ans, q_type) in &test_geoms {
            let pred = model.predict(geoms, *mode);
            let ok = pred == *ans;
            if ok {
                correct += 1;
            }
            let e = by_type.entry(*q_type).or_insert((0, 0));
            e.1 += 1;
            if ok {
                e.0 += 1;
            }
        }
        let acc = 100.0 * (correct as f64) / (test_geoms.len().max(1) as f64);
        stage_accs[stage as usize] = acc;
        let delta = if stage == 0 { 0.0 } else { acc - stage_accs[0] };

        println!("{}", stage_names[stage as usize]);
        println!(
            "  => Unseen LogiQA 2.0 Test: {}/{} = {:.2}%  (vs Stage 0: {:+.2} pts | vs random 25%: {:+.2} pts)",
            correct,
            test_geoms.len(),
            acc,
            delta,
            acc - 25.0
        );
        let mut parts = Vec::new();
        for (k, (c, n)) in &by_type {
            parts.push(format!("{}={:.1}%({}/{})", k, 100.0 * (*c as f64) / (*n as f64), c, n));
        }
        println!("     Breakdown: {}", parts.join(" | "));
        if stage == 3 {
            let l0_tot: usize = model.l0_banks.iter().map(|b| b.frames.len()).sum();
            let l0_cry: usize = model.l0_banks.iter().map(|b| b.crystallized()).sum();
            let l1_tot: usize = model.l1_banks.iter().map(|b| b.frames.len()).sum();
            let l1_cry: usize = model.l1_banks.iter().map(|b| b.crystallized()).sum();
            let l2_tot: usize = model.l2_banks.iter().map(|b| b.frames.len()).sum();
            let l2_cry: usize = model.l2_banks.iter().map(|b| b.crystallized()).sum();
            let l0_dz = model.l0_banks.iter().map(|b| b.dz_rate()).sum::<f64>() / (N_MODES as f64);
            let l1_dz = model.l1_banks.iter().map(|b| b.dz_rate()).sum::<f64>() / (N_MODES as f64);
            let l2_dz = model.l2_banks.iter().map(|b| b.dz_rate()).sum::<f64>() / (N_MODES as f64);
            println!(
                "     Elastic Banks (5 modes): L0={}/{} (dz={:.1}%) | L1={}/{} (dz={:.1}%) | L2={}/{} (dz={:.1}%)",
                l0_cry, l0_tot, l0_dz, l1_cry, l1_tot, l1_dz, l2_cry, l2_tot, l2_dz
            );
        }
        println!("--------------------------------------------------------------------------");
    }

    Ok(())
}
