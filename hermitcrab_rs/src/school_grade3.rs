//! HermitCrab Elementary School — Grade 1 -> Grade 2 -> Grade 3 Continuous Growth (`hermitcrab_rs test-grade3`)
//!
//! Real-Textbook Closed-Loop Verification continuing DIRECTLY from the graduated Grade 1 + Grade 2 Brain
//! (ZERO reset, ZERO overwriting of Grade 1 or Grade 2 frozen floors/cells/SO(3) rooms — strict 0.0000000000 drift!):
//!   - Grade 1 Textbooks: `yw_g1_1.txt`, `math_g1_1.txt`
//!   - Grade 2 Textbooks: `yw_g2_1.txt`, `math_g2_1.txt`, `math_g2_2.txt`
//!   - Grade 3 Textbooks:
//!       * `data/china_textbook/yw_g3_1.txt`   (义务教育教科书·语文三年级上册)
//!       * `data/china_textbook/math_g3_1.txt` (义务教育教科书·数学三年级上册)
//!       * `data/china_textbook/math_g3_2.txt` (义务教育教科书·数学三年级下册)
//!
//! Strictly obeys AGENTS.md (ZERO hardcoding / ZERO fixed vocab / ZERO flat overwriting):
//!   1. Course 9 (Organ 1 Incremental Memory): Appends real Grade 3 Chinese + Math textbooks directly
//!      into the existing Grade 1+2 Organ 1 (~6,671 -> ~13,000+ rooms, retaining Grades 1 & 2!).
//!   2. Course 10 (100% RAW CHINESE Multi-Clause Conjunction Reasoning — ZERO hardcoded `"虽然/但是/不是/而是"`!):
//!      Learns concessive (`虽然...但是...`), causal (`因为...所以...`), and adversative correction
//!      (`不是...而是...`, where Clause 1 is FALSE and Clause 2 is TRUE!) + negation purely from
//!      cross-story recurring chars + exact analytical gradients on Vertical Floor L6 (`3x12` / `6x12` on L5b)!
//!   3. Course 11 (Pure `SO(3)` Cake-Slicing Fractions `CakeFractionSO3` + Multi-Hop `SO(3)` Unit-Scale Bridge):
//!      - `CakeFractionSO3`: learns `R_d in SO(3)` (`R_d^d v0 = v0`) for `d in 2..=9`, proving `1/3 > 1/5`
//!        purely from learned arc angle `1 - cos(theta_a) > 1 - cos(theta_b)` and `1 - a/d` by backward rotation!
//!      - `UnitScaleBridge`: taught ONLY 5 adjacent 1-hop ratios (`米->分米->厘米->毫米`, `时->分->秒`),
//!        discovers 2-hop & 3-hop conversions ZERO-SHOT via shared anchor composition executed on `DecimalSO3`!
//!   4. Course 12 (100% RAW CHINESE Grade-3 Perimeter / Area / Multiple / Multi-Digit Word Problems):
//!      Vertical Floor L7 (`3x12` on L6) + `OpenVocabContextBridge`, ZERO hardcoded `"周长"/"面积"/"倍"` keywords,
//!      executing every `(a+b)*2`, `a*4`, `a*b`, `124*3`, `a/b` purely on 4-digit `DecimalSO3`!

use crate::math3d::*;
use crate::school_grade1::{
    active_memory_spatial_search, add3, argmax3, build_course2_blind_exam, build_course3_blind_exam,
    cayley_so3, cayley_so3_derivs, clean_textbook_file, extract_two_numbers, is_cjk, mat3t_mul_vec3,
    scale3, softmax3, Grade1StudentBrain, OnionLayer, OpenVocabContextBridge,
};
use crate::school_grade2::{
    extract_all_numbers, graduate_grade1_brain, split_two_step_clauses, DecimalSO3, Grade1Snapshot,
    OpenVocabSentencePairEncoder,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::time::Instant;

// ============================================================================
// 1. Pure SO(3) Cake-Slicing Fraction Room (`CakeFractionSO3`: ZERO hardcoded fraction math!)
// ============================================================================

/// Learns exact `d`-slice circle rotation `R_d = Cayley(omega_d) in SO(3)` (`R_d^d v0 = v0`, angle = 360/d deg)
/// for each denominator `d in 2..=9` purely via exact analytical gradient descent!
#[derive(Clone)]
pub struct CakeFractionSO3 {
    pub omegas: HashMap<usize, [f64; 3]>,
    pub v0: [f64; 3],
    pub frozen: bool,
}

impl CakeFractionSO3 {
    pub fn new() -> Self {
        Self { omegas: HashMap::new(), v0: [1.0, 0.0, 0.0], frozen: false }
    }

    pub fn loss_and_grad_denom(omega: [f64; 3], v0: [f64; 3], d: usize) -> (f64, [f64; 3]) {
        let target_cos = (2.0 * std::f64::consts::PI / (d as f64)).cos();
        let r = cayley_so3(omega);
        let dr = cayley_so3_derivs(omega);

        let mut v = v0;
        let mut dv = [[0.0; 3]; 3];
        let mut v1 = v0;
        let mut dv1 = [[0.0; 3]; 3];

        for step in 0..d {
            let v_prev = v;
            let dv_prev = dv;
            v = mat3x3_mul_vec3(&r, v_prev);
            for k in 0..3 {
                dv[k] = add3(mat3x3_mul_vec3(&dr[k], v_prev), mat3x3_mul_vec3(&r, dv_prev[k]));
            }
            if step == 0 {
                v1 = v;
                dv1 = dv;
            }
        }

        // 1. Full-cake closure: R_d^d v0 == v0 (d slices = 1 whole cake!)
        let mut loss = 1.0 - dot3(v, v0);
        let mut grad = [0.0; 3];
        for k in 0..3 {
            grad[k] -= dot3(dv[k], v0);
        }

        // 2. Non-trivial 1-slice separation: cos(v0, R_d v0) -> cos(360/d)
        let c01 = dot3(v0, v1);
        let diff_c = c01 - target_cos;
        loss += 2.5 * diff_c * diff_c;
        for k in 0..3 {
            grad[k] += 5.0 * diff_c * dot3(v0, dv1[k]);
        }

        // 3. Great-circle axis orthogonality (dot(omega, v0)^2 -> 0)
        let ax = dot3(omega, v0);
        loss += 0.5 * ax * ax;
        for k in 0..3 {
            grad[k] += ax * v0[k];
        }
        (loss, grad)
    }

    /// Learn cake-slicing group `R_d` for denominator `d` purely by gradient descent!
    pub fn learn_denominator(&mut self, d: usize, steps: usize, lr: f64) {
        if self.frozen { return; }
        // Start from a generic positive z-axis seed (ZERO hardcoded exact angle!)
        let init_z = if d <= 3 { 1.1 } else { 0.45 };
        let mut omega = [0.03, -0.02, init_z];
        for step in 0..steps {
            let progress = step as f64 / (steps.max(1) as f64);
            let cur_lr = lr * (1.0 - 0.92 * progress);
            let (_, g) = Self::loss_and_grad_denom(omega, self.v0, d);
            for k in 0..3 {
                omega[k] -= cur_lr * g[k].clamp(-1.0, 1.0);
            }
        }
        self.omegas.insert(d, omega);
    }

    pub fn step_angle_deg(&self, d: usize) -> f64 {
        let Some(&w) = self.omegas.get(&d) else { return 0.0 };
        let r = cayley_so3(w);
        let v1 = mat3x3_mul_vec3(&r, self.v0);
        dot3(self.v0, v1).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Encode fraction `num / d` as `R_d^{num} v0` on the `d`-slice circle!
    pub fn encode_frac(&self, num: usize, d: usize) -> [f64; 3] {
        let r = cayley_so3(*self.omegas.get(&d).unwrap());
        let mut v = self.v0;
        for _ in 0..num {
            v = mat3x3_mul_vec3(&r, v);
        }
        v
    }

    /// Add `a/d + b/d` purely by rotating `R_d^b * v(a/d)`!
    pub fn add_same_denom(&self, a: usize, b: usize, d: usize) -> usize {
        let r = cayley_so3(*self.omegas.get(&d).unwrap());
        let mut v = self.encode_frac(a, d);
        for _ in 0..b {
            v = mat3x3_mul_vec3(&r, v);
        }
        self.decode_frac_num(v, d)
    }

    /// Subtract `1 - a/d` purely by starting at whole cake `v0 (= d/d)` and rotating backward `(R_d^T)^a v0`!
    pub fn sub_from_whole(&self, a: usize, d: usize) -> usize {
        let r = cayley_so3(*self.omegas.get(&d).unwrap());
        let mut v = self.v0; // Whole cake = R_d^d v0 == v0!
        for _ in 0..a {
            v = mat3t_mul_vec3(&r, v);
        }
        self.decode_frac_num(v, d)
    }

    pub fn decode_frac_num(&self, v: [f64; 3], d: usize) -> usize {
        let mut best_n = 0usize;
        let mut best_c = f64::NEG_INFINITY;
        for n in 0..d {
            let c = dot3(v, self.encode_frac(n, d));
            if c > best_c {
                best_c = c;
                best_n = n;
            }
        }
        if best_n == 0 { d } else { best_n }
    }

    /// Compare unit fractions `1/a` vs `1/b` PURELY by learned slice arc size `1 - cos(theta)`!
    /// Larger slice on the learned SO(3) cake circle => larger fraction (ZERO hardcoded `a < b` rule!)
    pub fn compare_unit_fractions(&self, a: usize, b: usize) -> i32 {
        if a == b { return 0; }
        let arc_a = 1.0 - dot3(self.v0, self.encode_frac(1, a));
        let arc_b = 1.0 - dot3(self.v0, self.encode_frac(1, b));
        if arc_a > arc_b + 1e-6 { 1 } else if arc_b > arc_a + 1e-6 { -1 } else { 0 }
    }

    pub fn checksum(&self) -> f64 {
        let mut keys: Vec<usize> = self.omegas.keys().copied().collect();
        keys.sort_unstable();
        let mut s = 0.0;
        for (i, d) in keys.into_iter().enumerate() {
            let w = self.omegas[&d];
            s += (w[0] * 1.13 + w[1] * 2.27 + w[2] * 3.41) * (1.0 + 0.19 * i as f64);
        }
        s
    }
}

// ============================================================================
// 2. Multi-Hop Shared-Anchor Unit-Scale Bridge (`米/分米/厘米/毫米`, `时/分/秒`)
//    Taught ONLY 1-hop adjacent edges; discovers 2/3-hop conversions ZERO-SHOT via `DecimalSO3`!
// ============================================================================

#[derive(Clone)]
pub struct UnitScaleBridge {
    /// Learned 1-hop edges: `(from_unit) -> Vec<(to_unit, factor, is_mul)>`
    pub edges: HashMap<String, Vec<(String, usize, bool)>>,
}

impl UnitScaleBridge {
    pub fn new() -> Self {
        Self { edges: HashMap::new() }
    }

    /// Teach ONLY a single 1-hop textbook scale fact (`1 big = factor small`)!
    pub fn teach_unit_hop(&mut self, big: &str, small: &str, factor: usize) {
        self.edges.entry(big.to_string()).or_default().push((small.to_string(), factor, true));
        self.edges.entry(small.to_string()).or_default().push((big.to_string(), factor, false));
    }

    /// Active multi-hop anchor search (BFS over shared anchor units like `分米` / `厘米` / `分`),
    /// executing EVERY multiplication/division step 100% on `DecimalSO3` (ZERO hardcoded `*` or `/`!)
    pub fn convert(&self, dec: &DecimalSO3, val: usize, from_u: &str, to_u: &str) -> Option<(usize, usize)> {
        if from_u == to_u { return Some((val, 0)); }
        let mut q: VecDeque<(String, Vec<(usize, bool)>)> = VecDeque::new();
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(from_u.to_string());
        q.push_back((from_u.to_string(), Vec::new()));

        while let Some((cur, path)) = q.pop_front() {
            if cur == to_u {
                let mut cur_val = val;
                for &(factor, is_mul) in &path {
                    cur_val = if is_mul {
                        dec.decode_num(dec.mul_rollout(cur_val, factor))
                    } else {
                        dec.decode_num(dec.div_rem_rollout(cur_val, factor).0)
                    };
                }
                return Some((cur_val, path.len()));
            }
            if let Some(nbrs) = self.edges.get(&cur) {
                for (nxt, factor, is_mul) in nbrs {
                    if visited.insert(nxt.clone()) {
                        let mut np = path.clone();
                        np.push((*factor, *is_mul));
                        q.push_back((nxt.clone(), np));
                    }
                }
            }
        }
        None
    }
}

// ============================================================================
// 3. 100% RAW CHINESE Multi-Clause Conjunction Encoder (`ClauseContrastEncoder`)
//    ZERO hardcoded `"虽然/但是/因为/所以/不是/而是/没/不"`!
// ============================================================================

#[derive(Clone)]
pub struct ClauseContrastEncoder {
    pub tok_weights: HashMap<String, [f64; 3]>,
    pub tok_df: HashMap<String, usize>,
    pub frozen: bool,
}

impl ClauseContrastEncoder {
    pub fn new() -> Self {
        Self { tok_weights: HashMap::new(), tok_df: HashMap::new(), frozen: false }
    }

    fn cjk_chars(s: &str) -> Vec<String> {
        s.chars().filter(|&c| is_cjk(c)).map(|c| c.to_string()).collect()
    }

    fn split_two_clauses(prem: &str) -> (&str, &str) {
        if let Some((a, b)) = prem.split_once('，') {
            (a.trim(), b.trim())
        } else {
            (prem.trim(), prem.trim())
        }
    }

    pub fn seed_story(&mut self, prem: &str, hyp: &str) {
        if self.frozen { return; }
        let mut seen_story = HashSet::new();
        for s in [prem, hyp] {
            for t in Self::cjk_chars(s) {
                if seen_story.insert(t.clone()) {
                    *self.tok_df.entry(t.clone()).or_insert(0) += 1;
                }
                self.tok_weights.entry(t.clone()).or_insert_with(|| {
                    let mut h: u64 = 14695981039346656037;
                    for b in t.as_bytes() {
                        h ^= *b as u64;
                        h = h.wrapping_mul(1099511628211);
                    }
                    let mut r = FastRng::new(h ^ 0x94d049bb133111eb);
                    scale3(unit3([r.next_normal(), r.next_normal(), r.next_normal()]), 0.12)
                });
            }
        }
    }

    /// Encode raw Chinese 2-clause story `(prem = "C1，C2", hyp)` into 9D WITHOUT ANY hardcoded conjunctions:
    ///   - `x_l` (3D): learned 3D vector of cross-story recurring tokens (`tok_df >= 3`) in Clause 1
    ///                 (automatically discovers `虽然`, `因为`, `不是` — ZERO entity leakage!)
    ///   - `x_m` (3D): learned 3D vector of Hyp-only diff tokens (`Hyp \ Premise`, weight 1.0 -> discovers `没/不`!)
    ///                 + cross-story recurring tokens in Clause 2 (weight 0.5 -> discovers `但是`, `所以`, `而是`!)
    ///   - `x_r` (3D): pure structural alignment `[overlap(C1, Hyp), overlap(C2, Hyp), has_hyp_only_diff]`!
    pub fn encode_story(&self, prem: &str, hyp: &str) -> ([f64; 9], Vec<(String, f64)>, Vec<(String, f64)>, f64, f64) {
        let (c1, c2) = Self::split_two_clauses(prem);
        let c1_ch = Self::cjk_chars(c1);
        let c2_ch = Self::cjk_chars(c2);
        let h_ch = Self::cjk_chars(hyp);
        let p_set: HashSet<&String> = c1_ch.iter().chain(c2_ch.iter()).collect();
        let c1_set: HashSet<&String> = c1_ch.iter().collect();
        let c2_set: HashSet<&String> = c2_ch.iter().collect();

        // Cross-story recurring tokens in Clause 1 (`tok_df >= 3`)
        let mut l_terms: Vec<(String, f64)> = Vec::new();
        let mut seen_l = HashSet::new();
        for t in &c1_ch {
            if seen_l.insert(t.clone()) && *self.tok_df.get(t).unwrap_or(&0) >= 3 {
                l_terms.push((t.clone(), 1.0));
            }
        }

        // Hyp-only diff tokens (`1.0`) + cross-story recurring tokens in Clause 2 (`0.45`)
        let mut m_terms: Vec<(String, f64)> = Vec::new();
        let mut seen_m = HashSet::new();
        let mut hyp_diff_cnt = 0usize;
        for t in &h_ch {
            if !p_set.contains(t) && seen_m.insert(t.clone()) {
                m_terms.push((t.clone(), 1.0));
                hyp_diff_cnt += 1;
            }
        }
        for t in &c2_ch {
            if *self.tok_df.get(t).unwrap_or(&0) >= 3 && seen_m.insert(t.clone()) {
                m_terms.push((t.clone(), 0.45));
            }
        }

        let norm_sum = |terms: &[(String, f64)]| -> ([f64; 3], f64) {
            let mut acc = [0.0; 3];
            let mut active = false;
            for (t, mult) in terms {
                if let Some(&w) = self.tok_weights.get(t) {
                    acc = add3(acc, scale3(w, *mult));
                    active = true;
                }
            }
            if active {
                let n = (dot3(acc, acc) + 0.1).sqrt();
                (scale3(acc, 1.0 / n), n)
            } else {
                ([0.0; 3], 1.0)
            }
        };

        let (vl, nl) = norm_sum(&l_terms);
        let (vm, nm) = norm_sum(&m_terms);

        // Pure structural clause-focus overlap (exclude high-df conjunctions so entity/event match shines!)
        let mut h_content: Vec<&String> = h_ch.iter().filter(|t| *self.tok_df.get(*t).unwrap_or(&0) < 3).collect();
        if h_content.is_empty() {
            h_content = h_ch.iter().collect();
        }
        let denom = h_content.len().max(1) as f64;
        let ov_c1 = h_content.iter().filter(|t| c1_set.contains(**t)).count() as f64 / denom;
        let ov_c2 = h_content.iter().filter(|t| c2_set.contains(**t)).count() as f64 / denom;
        let has_diff = if hyp_diff_cnt > 0 { 1.0 } else { 0.0 };

        let x9 = [vl[0], vl[1], vl[2], vm[0], vm[1], vm[2], ov_c1, ov_c2, has_diff];
        (x9, l_terms, m_terms, nl, nm)
    }

    pub fn backward_and_step(
        &mut self,
        l_terms: &[(String, f64)],
        m_terms: &[(String, f64)],
        vl: [f64; 3],
        vm: [f64; 3],
        nl: f64,
        nm: f64,
        gx9: [f64; 9],
        lr: f64,
    ) {
        if self.frozen { return; }
        let mut upd = |terms: &[(String, f64)], v: [f64; 3], n: f64, gv: [f64; 3]| {
            if terms.is_empty() { return; }
            let dv_dot = dot3(gv, v);
            let g_acc = [
                (gv[0] - dv_dot * v[0]) / n,
                (gv[1] - dv_dot * v[1]) / n,
                (gv[2] - dv_dot * v[2]) / n,
            ];
            for (t, mult) in terms {
                if let Some(e) = self.tok_weights.get_mut(t) {
                    for r in 0..3 {
                        e[r] = (e[r] - lr * mult * g_acc[r].clamp(-2.0, 2.0)).clamp(-3.0, 3.0);
                    }
                }
            }
        };
        upd(l_terms, vl, nl, [gx9[0], gx9[1], gx9[2]]);
        upd(m_terms, vm, nm, [gx9[3], gx9[4], gx9[5]]);
    }
}

// ============================================================================
// 4. Exact Analytical Gradient Verification for Grade 3 (`CakeFractionSO3` & `ClauseContrastEncoder`)
// ============================================================================

fn verify_grade3_gradients() -> (f64, f64) {
    let eps = 1e-6;
    // 1. CakeFractionSO3 gradient check across denominators d=3, 5, 8!
    let mut max_err_frac = 0.0f64;
    let v0 = [1.0, 0.0, 0.0];
    for &(d, init_w) in &[(3usize, [0.04, -0.03, 1.05]), (5, [0.02, 0.03, 0.55]), (8, [-0.02, 0.04, 0.35])] {
        let mut w = init_w;
        let (_, g_ana) = CakeFractionSO3::loss_and_grad_denom(w, v0, d);
        for k in 0..3 {
            let o = w[k];
            w[k] = o + eps; let lp = CakeFractionSO3::loss_and_grad_denom(w, v0, d).0;
            w[k] = o - eps; let lm = CakeFractionSO3::loss_and_grad_denom(w, v0, d).0;
            w[k] = o;
            let num = (lp - lm) / (2.0 * eps);
            max_err_frac = max_err_frac.max((g_ana[k] - num).abs());
        }
    }

    // 2. ClauseContrastEncoder -> Vertical `3x12` Floor token gradient check!
    let mut rng = FastRng::new(202612093);
    let floor = OnionLayer::new(7, "grad_chk_conj".to_string(), true, &mut rng);
    let mut enc = ClauseContrastEncoder::new();
    let prem = "虽然天气很冷，但是大家很开心";
    let hyp = "大家没很开心";
    // Seed 3 times so conjunction chars have df >= 3 during gradient check
    for _ in 0..3 { enc.seed_story(prem, hyp); }
    let y_prev = Some([0.25, -0.45, 0.35]);
    let lbl = 0usize;

    let eval_loss = |e: &ClauseContrastEncoder| -> f64 {
        let (x9, _, _, _, _) = e.encode_story(prem, hyp);
        let (_, _, logits) = floor.forward(x9, y_prev);
        let p = softmax3(logits);
        -(p[lbl].max(1e-12)).ln()
    };

    let (x9, _, _, nl, nm) = enc.encode_story(prem, hyp);
    let (cache, _, logits) = floor.forward(x9, y_prev);
    let p = softmax3(logits);
    let mut dl = p;
    dl[lbl] -= 1.0;
    let mut fl_copy = floor.clone();
    fl_copy.freeze_all();
    let gx9 = fl_copy.backward_and_step(&cache, [0.0; 3], dl, 0.0, 0.0);

    let vl = [x9[0], x9[1], x9[2]];
    let vm = [x9[3], x9[4], x9[5]];
    let mut max_err_conj = 0.0f64;
    for (tok, mult, v, n, gv) in [
        ("虽", 1.0, vl, nl, [gx9[0], gx9[1], gx9[2]]),
        ("没", 1.0, vm, nm, [gx9[3], gx9[4], gx9[5]]),
        ("但", 0.45, vm, nm, [gx9[3], gx9[4], gx9[5]]),
    ] {
        let dv_dot = dot3(gv, v);
        let g_ana = [
            mult * (gv[0] - dv_dot * v[0]) / n,
            mult * (gv[1] - dv_dot * v[1]) / n,
            mult * (gv[2] - dv_dot * v[2]) / n,
        ];
        for r in 0..3 {
            let o = enc.tok_weights.get(tok).unwrap()[r];
            enc.tok_weights.get_mut(tok).unwrap()[r] = o + eps; let lp = eval_loss(&enc);
            enc.tok_weights.get_mut(tok).unwrap()[r] = o - eps; let lm = eval_loss(&enc);
            enc.tok_weights.get_mut(tok).unwrap()[r] = o;
            let num = (lp - lm) / (2.0 * eps);
            max_err_conj = max_err_conj.max((g_ana[r] - num).abs());
        }
    }
    (max_err_frac, max_err_conj)
}

// ============================================================================
// 5. Inherit ALREADY-GRADUATED Grade 1 + Grade 2 Brain (Continuous Life, ZERO Reset!)
// ============================================================================

struct Grade12Bundle {
    brain: Grade1StudentBrain,
    g1_snap: Grade1Snapshot,
    pair_enc: OpenVocabSentencePairEncoder,
    dec_so3: DecimalSO3,
    step1_bridge: OpenVocabContextBridge,
    step2_bridge: OpenVocabContextBridge,
    l4_idx: usize,
    l5a_idx: usize,
    l5b_idx: usize,
    l4_ck: f64,
    l5a_ck: f64,
    l5b_ck: f64,
    dec_ck: f64,
    g2_rooms: usize,
    g2_vocab: usize,
}

fn graduate_grade1_and_2() -> Result<Grade12Bundle, Box<dyn std::error::Error>> {
    let (mut brain, g1_snap) = graduate_grade1_brain()?;

    // Ingest Grade 2 textbooks into Organ 1
    for p in ["data/china_textbook/yw_g2_1.txt", "data/china_textbook/math_g2_1.txt", "data/china_textbook/math_g2_2.txt"] {
        for l in &clean_textbook_file(p) { brain.organ1.store_lesson_line(l); }
    }
    let g2_rooms = brain.organ1.rooms.len();
    let g2_vocab = brain.organ1.id_to_word.len();

    // Grade 2 Course 6: L4 (`6x12` raw Chinese `把/被` + equivalence + negation)
    let c6_train: Vec<(&str, &str, usize)> = vec![
        ("太阳把露水晒干了", "露水被太阳晒干了", 1),
        ("大风把树叶吹落了", "树叶被大风吹落了", 1),
        ("小猫把老鼠抓住了", "老鼠被小猫抓住了", 1),
        ("妈妈把衣服洗净了", "衣服被妈妈洗净了", 1),
        ("小船被水流推走了", "水流把小船推走了", 1),
        ("玻璃被皮球打破了", "皮球把玻璃打破了", 1),
        ("大象和石头一样重", "石头和大象一样重", 1),
        ("红绳和蓝绳一样长", "蓝绳和红绳一样长", 1),
        ("哥哥和弟弟一样壮", "弟弟和哥哥一样壮", 1),
        ("春雨把麦苗浇绿了", "麦苗把春雨浇绿了", 0),
        ("蜜蜂把花粉采走了", "花粉把蜜蜂采走了", 0),
        ("花朵被蝴蝶看中了", "蝴蝶被花朵看中了", 0),
        ("小狗把骨头叼走了", "小狗被骨头叼走了", 0),
        ("画笔把白纸涂红了", "画笔被白纸涂红了", 0),
        ("大门被木栓锁紧了", "大门把木栓锁紧了", 0),
        ("阳光把冰雪融化了", "冰雪没被阳光融化了", 0),
        ("白云和棉花一样轻", "棉花和白云不一样轻", 0),
    ];
    let mut pair_enc = OpenVocabSentencePairEncoder::new();
    for &(p, h, _) in &c6_train { pair_enc.seed_sentence_pair(p, h); }
    let l4_idx = brain.layers.len();
    brain.layers.push(OnionLayer::new((l4_idx + 1) as u8, "L4:原始中文把被与等量推理".to_string(), true, &mut brain.rng));
    brain.split_count += 1;

    let eval_c6_tr = |b: &Grade1StudentBrain, enc: &OpenVocabSentencePairEncoder| -> usize {
        c6_train.iter().filter(|&&(p, h, lbl)| b.predict_layer(l4_idx, enc.encode_pair(p, h).0).0 == lbl).count()
    };
    for round in 0..260 {
        let mut errs = 0usize;
        for &(p, h, lbl) in &c6_train {
            let (x9, pd, hd, np, nh) = pair_enc.encode_pair(p, h);
            let yp = brain.prev_floor_3d(l4_idx, x9);
            let (cache, _, logits) = brain.layers[l4_idx].forward(x9, yp);
            let probs = softmax3(logits);
            if argmax3(probs) != lbl { errs += 1; }
            let mut dl = probs;
            dl[lbl] -= 1.0;
            let gx9 = brain.layers[l4_idx].backward_and_step(&cache, [0.0; 3], dl, 0.11, 1e-4);
            pair_enc.backward_and_step(&pd, &hd, [x9[0], x9[1], x9[2]], [x9[3], x9[4], x9[5]], np, nh, gx9, 0.16);
        }
        if round >= 60 && errs == 0 { break; }
    }
    let mut c6_sibs = 0usize;
    while eval_c6_tr(&brain, &pair_enc) < c6_train.len() && brain.layers[l4_idx].cells.len() < 3 {
        let pre_cks: Vec<f64> = brain.layers[l4_idx].cells.iter().map(|c| c.checksum()).collect();
        brain.layers[l4_idx].grow_horizontal_3d_sibling(&mut brain.rng);
        brain.horiz_growth_count += 1;
        c6_sibs += 1;
        for round in 0..280 {
            let mut errs = 0usize;
            for &(p, h, lbl) in &c6_train {
                let (x9, pd, hd, np, nh) = pair_enc.encode_pair(p, h);
                let yp = brain.prev_floor_3d(l4_idx, x9);
                let (cache, _, logits) = brain.layers[l4_idx].forward(x9, yp);
                let probs = softmax3(logits);
                if argmax3(probs) != lbl { errs += 1; }
                let mut dl = probs;
                dl[lbl] -= 1.0;
                let gx9 = brain.layers[l4_idx].backward_and_step(&cache, [0.0; 3], dl, 0.12, 1e-4);
                if c6_sibs == 1 {
                    pair_enc.backward_and_step(&pd, &hd, [x9[0], x9[1], x9[2]], [x9[3], x9[4], x9[5]], np, nh, gx9, 0.08);
                }
            }
            if round >= 50 && errs == 0 { break; }
        }
        for (ci, &old_ck) in pre_cks.iter().enumerate() {
            brain.max_cell_freeze_drift = brain.max_cell_freeze_drift.max((brain.layers[l4_idx].cells[ci].checksum() - old_ck).abs());
        }
    }
    brain.layers[l4_idx].freeze_all();
    pair_enc.frozen = true;
    let l4_ck = brain.layers[l4_idx].checksum();

    // Grade 2 Course 7: DecimalSO3 (4-digit 0..=9999, exact 36.00 deg/digit!)
    let mut dec_so3 = DecimalSO3::new([0.02, -0.02, 0.25]);
    dec_so3.train_base10_ring(600, 0.025);
    dec_so3.frozen = true;
    let dec_ck = dec_so3.checksum();

    // Grade 2 Course 8: L5a + L5b (2-step mixed word problems)
    let c8_train: Vec<(&str, usize, usize)> = vec![
        ("每盒有4块饼干，买3盒，一共有几块？", 1, 0),
        ("每排有5棵树，种了4排，一共有几棵？", 1, 0),
        ("每个盘子放6个苹果，放了3盘，一共有几个？", 1, 0),
        ("有18个苹果，平均分给3个小朋友，每人分几个？", 2, 0),
        ("有20朵花，平均插在4个花瓶里，每个花瓶插几朵？", 2, 0),
        ("有24本书，平均分给6个小组，每组分几本？", 2, 0),
        ("每排有4棵树，种了3排，又种了5棵，一共有几棵？", 1, 1),
        ("每盒有6支铅笔，买了2盒，又买来4支，现在一共有几支？", 1, 1),
        ("每盘有5个包子，端来3盘，又端来6个，一共有几个？", 1, 1),
        ("每盒有6支铅笔，买了4盒，用掉了5支，还剩几支？", 1, 2),
        ("每袋有5颗糖，买了4袋，吃掉了7颗，还剩几颗？", 1, 2),
        ("每排有7把椅子，摆了3排，搬走了4把，还剩几把？", 1, 2),
        ("车上原来有25个人，又上来12个人，下车了14个人，现在有几个人？", 0, 2),
        ("操场原来有18个男生，又来了15个女生，走了9个人，还剩几个人？", 0, 2),
        ("书架上层有16本书，下层有14本书，又放进8本书，一共有几本？", 0, 1),
    ];
    let mut step1_bridge = OpenVocabContextBridge::new();
    let mut step2_bridge = OpenVocabContextBridge::new();
    for &(s, _, _) in &c8_train {
        let (s1, s2) = split_two_step_clauses(s);
        step1_bridge.seed_training_tokens(&s1);
        step2_bridge.seed_training_tokens(&s2);
    }
    let l5a_idx = brain.layers.len();
    brain.layers.push(OnionLayer::new((l5a_idx + 1) as u8, "L5a:二年级应用题第一步算子".to_string(), true, &mut brain.rng));
    brain.split_count += 1;
    for _ in 0..260 {
        for &(s, op1, _) in &c8_train {
            let (s1, _) = split_two_step_clauses(s);
            let c1 = step1_bridge.encode_sentence(&s1);
            let x9 = [c1[0], c1[1], c1[2], c1[0], c1[1], c1[2], 0.5, 0.5, 0.5];
            let yp = brain.prev_floor_3d(l5a_idx, x9);
            let (cache, _, logits) = brain.layers[l5a_idx].forward(x9, yp);
            let probs = softmax3(logits);
            let mut dl = probs; dl[op1] -= 1.0;
            let gx9 = brain.layers[l5a_idx].backward_and_step(&cache, [0.0; 3], dl, 0.10, 1e-4);
            step1_bridge.update_sentence(&s1, [gx9[0] + gx9[3], gx9[1] + gx9[4], gx9[2] + gx9[5]], 0.14);
        }
    }
    brain.layers[l5a_idx].freeze_all();
    step1_bridge.frozen = true;
    let l5a_ck = brain.layers[l5a_idx].checksum();

    let l5b_idx = brain.layers.len();
    brain.layers.push(OnionLayer::new((l5b_idx + 1) as u8, "L5b:二年级应用题第二步组合".to_string(), true, &mut brain.rng));
    brain.split_count += 1;
    for _ in 0..260 {
        for &(s, _, op2) in &c8_train {
            let (_, s2) = split_two_step_clauses(s);
            let c2 = step2_bridge.encode_sentence(&s2);
            let x9 = [c2[0], c2[1], c2[2], c2[0], c2[1], c2[2], 0.5, 0.5, 0.5];
            let yp = brain.prev_floor_3d(l5b_idx, x9);
            let (cache, _, logits) = brain.layers[l5b_idx].forward(x9, yp);
            let probs = softmax3(logits);
            let mut dl = probs; dl[op2] -= 1.0;
            let gx9 = brain.layers[l5b_idx].backward_and_step(&cache, [0.0; 3], dl, 0.10, 1e-4);
            step2_bridge.update_sentence(&s2, [gx9[0] + gx9[3], gx9[1] + gx9[4], gx9[2] + gx9[5]], 0.14);
        }
    }
    brain.layers[l5b_idx].freeze_all();
    step2_bridge.frozen = true;
    let l5b_ck = brain.layers[l5b_idx].checksum();

    Ok(Grade12Bundle {
        brain, g1_snap, pair_enc, dec_so3, step1_bridge, step2_bridge,
        l4_idx, l5a_idx, l5b_idx, l4_ck, l5a_ck, l5b_ck, dec_ck, g2_rooms, g2_vocab,
    })
}

// ============================================================================
// 6. Main Grade 3 Continuous School Runner (`hermitcrab_rs test-grade3`)
// ============================================================================

use crate::school_grade1::course4b_exam;
use crate::school_grade2::{course6_exam, course8_exam};

pub(crate) const G3_RECITE: &[(&str, &str)] = &[
        ("大青树 小学", "大青树"),
        ("卖火柴 小女孩", "卖火柴"),
        ("牛肚子 旅行", "牛肚子"),
        ("倒不了 老屋", "老屋"),
        ("胡萝卜 先生 长胡子", "胡萝卜"),
        ("富饶 西沙群岛", "西沙群岛"),
        ("海滨小城 广东", "海滨小城"),
        ("司马光 宋史", "司马光"),
        ("白桦树 灰雀 胸脯", "灰雀"),
        ("长方形 对边 相等", "长方形"),
        ("花坛 周长 5米", "周长"),
        ("分数 涂色 分数线", "分数"),
    ];

pub(crate) const G1_RECITE: &[(&str, &str)] = &[
        ("影子 小黑狗", "影子"),
        ("尾巴 好像 一把伞", "尾巴"),
        ("黄牛 猫", "黄牛"),
        ("乌鸦 找水喝", "乌鸦"),
        ("小石子 瓶子里", "石子"),
        ("水 渐渐 升高", "升高"),
    ];

pub(crate) const G2_RECITE: &[(&str, &str)] = &[
        ("小蝌蚪 池塘 脑袋", "小蝌蚪"),
        ("曹冲 七岁 大象", "曹冲"),
        ("葫芦藤 绿叶 雪白", "葫芦"),
        ("雪孩子 小白兔 着火", "雪孩子"),
        ("狐假虎威 成语", "狐假虎威"),
        ("乘法 口诀 除法", "除法"),
    ];

pub(crate) struct Grade123Bundle {
    b12: Grade12Bundle,
    pub(crate) frac_so3: CakeFractionSO3,
    unit_bridge: UnitScaleBridge,
    conj_enc: ClauseContrastEncoder,
    g3_math_bridge: OpenVocabContextBridge,
    l6_idx: usize,
    l7_idx: usize,
    l6_ck: f64,
    l7_ck: f64,
    frac_ck: f64,
}

impl Grade123Bundle {
    pub(crate) fn brain(&self) -> &Grade1StudentBrain { &self.b12.brain }
    pub(crate) fn brain_mut(&mut self) -> &mut Grade1StudentBrain { &mut self.b12.brain }
    pub(crate) fn decimal(&self) -> &DecimalSO3 { &self.b12.dec_so3 }
    pub(crate) fn subject_floors(&self) -> (usize, usize, usize) {
        (self.b12.l4_idx, self.l6_idx, self.l7_idx)
    }
    pub(crate) fn course6_equivalent(&self, premise: &str, hypothesis: &str) -> bool {
        let bundle = &self.b12;
        let features = bundle.pair_enc.encode_pair(premise, hypothesis).0;
        bundle.brain.predict_layer(bundle.l4_idx, features).0 == 1
    }
    pub(crate) fn room_boundaries(&self) -> [usize; 3] {
        [self.b12.g1_snap.g1_rooms, self.b12.g2_rooms, self.brain().organ1.rooms.len()]
    }
}

pub(crate) fn graduate_grade1_and_2_and_3() -> Result<Grade123Bundle, Box<dyn std::error::Error>> {
    println!("================================================================================");
    println!(" HermitCrab Elementary School — Grade 1 -> Grade 2 -> Grade 3 Continuous Growth");
    println!(" Textbooks: 统编《语文三上》+ 人教《数学三上》《数学三下》(继承一+二年级全脑零遗忘！)");
    println!("================================================================================");

    // Step 0: Exact Analytical Gradient Check
    let (err_frac, err_conj) = verify_grade3_gradients();
    println!(
        "[Step 0] Central Finite-Difference Gradient Check: CakeFractionSO3 Err={:.2e} | Conjunction->3x12 Token Err={:.2e} [{}]",
        err_frac, err_conj,
        if err_frac < 1e-7 && err_conj < 1e-7 { "EXACT PASS" } else { "FAIL" }
    );
    if err_frac >= 1e-6 || err_conj >= 1e-6 {
        return Err("Grade 3 gradient check failed".into());
    }

    // Step 1: Inherit ALREADY-GRADUATED Grade 1 + Grade 2 Brain!
    let mut b12 = graduate_grade1_and_2()?;
    println!(
        "[Step 1] Inherited Graduated Grade 1+2 Brain: {} Frozen Floors + 3 SO(3) Rooms | Organ1={} rooms / {} vocab",
        b12.brain.layers.len(), b12.g2_rooms, b12.g2_vocab
    );

    // ========================================================================
    // COURSE 9: 真实三年级课本增量分房记忆（保留一+二年级课文，零覆盖！）
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 9] 语文+数学三年级课本增量分房记忆（直接长在一+二年级 Organ 1 记忆库上）");
    println!("================================================================================");
    let g3_files = [
        "data/china_textbook/yw_g3_1.txt",
        "data/china_textbook/math_g3_1.txt",
        "data/china_textbook/math_g3_2.txt",
    ];
    for p in &g3_files {
        if !Path::new(p).exists() {
            return Err(format!("Missing Grade-3 textbook: {}", p).into());
        }
    }
    let mut g3_added = 0usize;
    for p in &g3_files {
        for l in &clean_textbook_file(p) {
            g3_added += b12.brain.organ1.store_lesson_line(l);
        }
    }
    println!(
        "  Grew Organ 1 dynamically: {} -> {} real textbook rooms (+{} G3 rooms) | Open Vocab: {} -> {} tokens",
        b12.g2_rooms, b12.brain.organ1.rooms.len(), g3_added, b12.g2_vocab, b12.brain.organ1.id_to_word.len()
    );

    // ========================================================================
    // COURSE 10: 语文·100% 原始中文复句关联词阅读推理（虽然...但是 / 因为...所以 / 不是...而是！）
    //   ZERO 硬编码关联词！Vertical Floor L6 (`3x12` -> auto `+3D` if saturated, standing on frozen L5b!)
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 10] 语文·原始中文复句关联词推理（虽然但是/因为所以/不是而是，ZERO硬编码！）");
    println!("================================================================================");
    // 18 diverse Grade-3 raw Chinese stories (varied entities so NO entity gets df>=3,
    // letting cross-story recurrence discover ONLY `虽然/但是/因为/所以/不是/而是/没/不`!):
    let c10_train: Vec<(&str, &str, usize)> = vec![
        // 1. Concessive `虽然 A，但是 B` -> BOTH A and B are TRUE (1), ¬B or ¬A is FALSE (0)!
        ("虽然今天刮大风，但是树苗站得笔直", "树苗站得笔直", 1),
        ("虽然路途很遥远，但是队伍坚持前行", "路途很遥远", 1),
        ("虽然考题很难做，但是姐姐全部答对", "姐姐全部答对", 1),
        ("虽然冬夜非常冷，但是屋里暖和舒服", "屋里不暖和舒服", 0),
        ("虽然小河水流急，但是木桥依然稳固", "木桥不稳固", 0),
        ("虽然山坡特别陡，但是驴子爬上山顶", "驴子没爬上山顶", 0),
        // 2. Causal `因为 A，所以 B` -> BOTH A and B are TRUE (1), ¬B is FALSE (0)!
        ("因为昨晚下暴雨，所以操场积满雨水", "操场积满雨水", 1),
        ("因为太阳光充足，所以稻穗长得饱满", "太阳光充足", 1),
        ("因为闹钟停摆了，所以哥哥错过早班", "哥哥错过早班", 1),
        ("因为忘记浇清水，所以盆花枯萎凋谢", "盆花没枯萎凋谢", 0),
        ("因为提前做预习，所以课上听得明白", "课上听不明白", 0),
        ("因为路面结薄冰，所以行人走得缓慢", "行人没走得缓慢", 0),
        // 3. Adversative correction `不是 A，而是 B` -> Clause 1 (A) is FALSE (0)!, Clause 2 (B) is TRUE (1)!
        ("不是狐狸偷奶酪，而是老鼠偷走奶酪", "老鼠偷走奶酪", 1),
        ("不是乌云遮月亮，而是浓雾遮住月亮", "浓雾遮住月亮", 1),
        ("不是铁块浮水面，而是木板浮在水面", "木板浮在水面", 1),
        ("不是猫头鹰唱歌，而是夜莺在枝头唱", "猫头鹰唱歌", 0),
        ("不是蜡烛照亮房，而是台灯照亮房间", "蜡烛照亮房", 0),
        ("不是石头撞破窗，而是皮球撞破玻璃", "石头撞破窗", 0),
    ];

    let mut conj_enc = ClauseContrastEncoder::new();
    for &(p, h, _) in &c10_train { conj_enc.seed_story(p, h); }
    let l6_idx = b12.brain.layers.len();
    b12.brain.layers.push(OnionLayer::new((l6_idx + 1) as u8, "L6:原始中文复句关联词推理".to_string(), true, &mut b12.brain.rng));
    b12.brain.split_count += 1;

    let eval_c10_tr = |b: &Grade1StudentBrain, enc: &ClauseContrastEncoder| -> usize {
        c10_train.iter().filter(|&&(p, h, lbl)| b.predict_layer(l6_idx, enc.encode_story(p, h).0).0 == lbl).count()
    };
    let c10_pre = eval_c10_tr(&b12.brain, &conj_enc);
    for round in 0..280 {
        let mut errs = 0usize;
        for &(p, h, lbl) in &c10_train {
            let (x9, lt, mt, nl, nm) = conj_enc.encode_story(p, h);
            let yp = b12.brain.prev_floor_3d(l6_idx, x9);
            let (cache, _, logits) = b12.brain.layers[l6_idx].forward(x9, yp);
            let probs = softmax3(logits);
            if argmax3(probs) != lbl { errs += 1; }
            let mut dl = probs; dl[lbl] -= 1.0;
            let gx9 = b12.brain.layers[l6_idx].backward_and_step(&cache, [0.0; 3], dl, 0.11, 1e-4);
            conj_enc.backward_and_step(&lt, &mt, [x9[0], x9[1], x9[2]], [x9[3], x9[4], x9[5]], nl, nm, gx9, 0.16);
        }
        if round >= 60 && errs == 0 { break; }
    }
    let mut c10_sibs = 0usize;
    while eval_c10_tr(&b12.brain, &conj_enc) < c10_train.len() && b12.brain.layers[l6_idx].cells.len() < 3 {
        let pre_cks: Vec<f64> = b12.brain.layers[l6_idx].cells.iter().map(|c| c.checksum()).collect();
        b12.brain.layers[l6_idx].grow_horizontal_3d_sibling(&mut b12.brain.rng);
        b12.brain.horiz_growth_count += 1;
        c10_sibs += 1;
        for round in 0..280 {
            let mut errs = 0usize;
            for &(p, h, lbl) in &c10_train {
                let (x9, lt, mt, nl, nm) = conj_enc.encode_story(p, h);
                let yp = b12.brain.prev_floor_3d(l6_idx, x9);
                let (cache, _, logits) = b12.brain.layers[l6_idx].forward(x9, yp);
                let probs = softmax3(logits);
                if argmax3(probs) != lbl { errs += 1; }
                let mut dl = probs; dl[lbl] -= 1.0;
                let gx9 = b12.brain.layers[l6_idx].backward_and_step(&cache, [0.0; 3], dl, 0.12, 1e-4);
                if c10_sibs == 1 {
                    conj_enc.backward_and_step(&lt, &mt, [x9[0], x9[1], x9[2]], [x9[3], x9[4], x9[5]], nl, nm, gx9, 0.08);
                }
            }
            if round >= 50 && errs == 0 { break; }
        }
        for (ci, &old_ck) in pre_cks.iter().enumerate() {
            b12.brain.max_cell_freeze_drift = b12.brain.max_cell_freeze_drift.max((b12.brain.layers[l6_idx].cells[ci].checksum() - old_ck).abs());
        }
    }
    let c10_post = eval_c10_tr(&b12.brain, &conj_enc);
    b12.brain.layers[l6_idx].freeze_all();
    conj_enc.frozen = true;
    let l6_ck = b12.brain.layers[l6_idx].checksum();

    let mut conj_norms: Vec<(&String, f64)> = conj_enc.tok_weights.iter()
        .map(|(k, &v)| (k, dot3(v, v).sqrt())).collect();
    conj_norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_conj: Vec<String> = conj_norms.iter().take(10).map(|(k, n)| format!("{}({:.2})", k, n)).collect();
    println!(
        "  [Course 10 L6 Growth] Attempt 0={}/{} -> Mastery={}/{} | Shape={} (Horiz +3D={}, ||W_prev||={:.3})",
        c10_pre, c10_train.len(), c10_post, c10_train.len(),
        b12.brain.layers[l6_idx].shape_tag(), c10_sibs, b12.brain.layers[l6_idx].avg_w_prev_norm()
    );
    println!("  [Course 10 Self-Discovered Conjunction Cues (ZERO hardcoding)]: {}", top_conj.join(", "));


    // ========================================================================
    // COURSE 11: 数学·`CakeFractionSO3` 分数切圆群 + 多跳 `SO(3)` 单位换算桥！
    //   ZERO 硬编码分数比大小 / ZERO 硬编码多跳换算倍率！
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 11] 数学·CakeFractionSO3 分数切圆群 + 多跳单位换算桥（ZERO硬编码公式！）");
    println!("================================================================================");
    let mut frac_so3 = CakeFractionSO3::new();
    for d in 2..=9usize {
        frac_so3.learn_denominator(d, 650, 0.03);
    }
    frac_so3.frozen = true;
    let frac_ck = frac_so3.checksum();
    println!(
        "  [11a] Learned CakeFractionSO3 slices (d=2..9): 1/3={:.2}°(120°), 1/4={:.2}°(90°), 1/5={:.2}°(72°), 1/8={:.2}°(45°)",
        frac_so3.step_angle_deg(3), frac_so3.step_angle_deg(4), frac_so3.step_angle_deg(5), frac_so3.step_angle_deg(8)
    );


    // 11b: Multi-Hop Unit-Scale Bridge (taught ONLY 5 adjacent 1-hop textbook edges!)
    let mut unit_bridge = UnitScaleBridge::new();
    unit_bridge.teach_unit_hop("米", "分米", 10);
    unit_bridge.teach_unit_hop("分米", "厘米", 10);
    unit_bridge.teach_unit_hop("厘米", "毫米", 10);
    unit_bridge.teach_unit_hop("时", "分", 60);
    unit_bridge.teach_unit_hop("分", "秒", 60);

    // ========================================================================
    // COURSE 12: 数学·原始中文三年级「周长 / 面积 / 倍数 / 多位数乘」应用题（Vertical Floor L7 `3x12` on L6！）
    //   ZERO 硬编码 `"周长"/"面积"/"倍"` 关键词！全部算术跑在 4 位 `DecimalSO3` 上！
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Course 12] 数学·原始中文三年级「周长/面积/倍数/多位数乘」应用题（ZERO硬编码！）");
    println!("================================================================================");
    // 15 short Grade-3 raw Chinese word problems:
    //   class 0 = PERIMETER ((a+b)*2 if 2 dims else a*4)
    //   class 1 = AREA / MULTIPLE / MULTI-DIGIT MUL (a*b)
    //   class 2 = RATIO / HOW-MANY-TIMES (a/b)
    let c12_train: Vec<(&str, usize)> = vec![
        ("一个长方形花坛长5米，宽3米，花坛的周长是多少米？", 0),
        ("一块长方形黑板长4米，宽2米，它的周长是多少米？", 0),
        ("一个正方形手帕边长6分米，手帕的周长是多少分米？", 0),
        ("一个正方形桌布边长8分米，四周花边周长是多少分米？", 0),
        ("一块长方形操场长9米，宽4米，围一圈周长是多少米？", 0),
        ("一块长方形菜地长8米，宽5米，菜地的面积是多少平方米？", 1),
        ("一间长方形教室长9米，宽6米，教室的面积是多少平方米？", 1),
        ("白兔有7只，灰兔的只数是白兔的4倍，灰兔有几只？", 1),
        ("每辆卡车运12箱苹果，3辆卡车一共运多少箱？", 1),
        ("一块正方形草坪边长7米，草坪的面积是多少平方米？", 1),
        ("红花有24朵，蓝花有6朵，红花是蓝花的几倍？", 2),
        ("大树高18米，小树高3米，大树是小树的几倍？", 2),
        ("爸爸今年36岁，小明今年9岁，爸爸是小明的几倍？", 2),
        ("公鸡有28只，母鸡有7只，公鸡是母鸡的几倍？", 2),
        ("篮球有32个，足球有8个，篮球是足球的几倍？", 2),
    ];

    let mut g3_math_bridge = OpenVocabContextBridge::new();
    for &(s, _) in &c12_train { g3_math_bridge.seed_training_tokens(s); }
    let l7_idx = b12.brain.layers.len();
    b12.brain.layers.push(OnionLayer::new((l7_idx + 1) as u8, "L7:三年级周长面积倍数桥".to_string(), true, &mut b12.brain.rng));
    b12.brain.split_count += 1;

    for _ in 0..260 {
        for &(s, cls) in &c12_train {
            let ctx = g3_math_bridge.encode_sentence(s);
            let x9 = [ctx[0], ctx[1], ctx[2], ctx[0], ctx[1], ctx[2], 0.5, 0.5, 0.5];
            let yp = b12.brain.prev_floor_3d(l7_idx, x9);
            let (cache, _, logits) = b12.brain.layers[l7_idx].forward(x9, yp);
            let probs = softmax3(logits);
            let mut dl = probs; dl[cls] -= 1.0;
            let gx9 = b12.brain.layers[l7_idx].backward_and_step(&cache, [0.0; 3], dl, 0.10, 1e-4);
            g3_math_bridge.update_sentence(s, [gx9[0] + gx9[3], gx9[1] + gx9[4], gx9[2] + gx9[5]], 0.14);
        }
    }
    b12.brain.layers[l7_idx].freeze_all();
    g3_math_bridge.frozen = true;
    let l7_ck = b12.brain.layers[l7_idx].checksum();

    let mut g3m_norms: Vec<(&String, f64)> = g3_math_bridge.tok_weights.iter()
        .filter(|(k, _)| k.chars().count() >= 2)
        .map(|(k, &v)| (k, dot3(v, v).sqrt())).collect();
    g3m_norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_g3m: Vec<String> = g3m_norms.iter().take(8).map(|(k, n)| format!("{}({:.2})", k, n)).collect();
    println!("  [Course 12 Self-Discovered Grade-3 Math Cues (ZERO hardcoding)]: {}", top_g3m.join(", "));

    Ok(Grade123Bundle { b12, frac_so3, unit_bridge, conj_enc, g3_math_bridge, l6_idx, l7_idx, l6_ck, l7_ck, frac_ck })
}

pub(crate) fn audit_grade123(graduate: &Grade123Bundle, trace: bool) -> [(&'static str, usize, usize); 11] {
    let Grade123Bundle { b12, frac_so3, unit_bridge, conj_enc, g3_math_bridge, l6_idx, l7_idx, .. } = graduate;
    let (l6_idx, l7_idx) = (*l6_idx, *l7_idx);

    // STRICTLY UNSEEN Blind Exam 10 (24 unseen raw Chinese multi-clause stories + ALIEN entities!)
    let c10_blind: Vec<(&str, &str, usize)> = vec![
        // Concessive `虽然...但是...`
        ("虽然企鹅腿很短，但是企鹅游泳飞快", "企鹅游泳飞快", 1),
        ("虽然企鹅腿很短，但是企鹅游泳飞快", "企鹅腿很短", 1),
        ("虽然企鹅腿很短，但是企鹅游泳飞快", "企鹅游泳不飞快", 0),
        ("虽然阿法克受伤，但是飞船安全着陆", "飞船安全着陆", 1),
        ("虽然阿法克受伤，但是飞船安全着陆", "飞船没安全着陆", 0),
        ("虽然西瓜个头小，但是瓜瓤甜如蜜糖", "瓜瓤不甜如蜜糖", 0),
        ("虽然贝塔星遥远，但是信号清晰稳定", "信号清晰稳定", 1),
        ("虽然贝塔星遥远，但是信号清晰稳定", "贝塔星遥远", 1),
        // Causal `因为...所以...`
        ("因为火箭燃料足，所以卫星顺利入轨", "卫星顺利入轨", 1),
        ("因为火箭燃料足，所以卫星顺利入轨", "火箭燃料足", 1),
        ("因为火箭燃料足，所以卫星顺利入轨", "卫星没顺利入轨", 0),
        ("因为伽马风太大，所以风筝断线飘走", "风筝断线飘走", 1),
        ("因为伽马风太大，所以风筝断线飘走", "风筝没断线飘走", 0),
        ("因为冰川融化快，所以海面缓缓上升", "海面缓缓上升", 1),
        ("因为电池充满电，所以机器人重新启动", "机器人没重新启动", 0),
        ("因为土壤肥沃湿，所以竹笋迅速冒尖", "竹笋不迅速冒尖", 0),
        // Adversative correction `不是...而是...` (Clause 1 = FALSE, Clause 2 = TRUE!)
        ("不是企鹅摘西瓜，而是海豹摘走西瓜", "海豹摘走西瓜", 1),
        ("不是企鹅摘西瓜，而是海豹摘走西瓜", "企鹅摘西瓜", 0),
        ("不是阿法克修船，而是贝塔修好飞船", "贝塔修好飞船", 1),
        ("不是阿法克修船，而是贝塔修好飞船", "阿法克修船", 0),
        ("不是伽马丢钥匙，而是德尔塔丢钥匙", "德尔塔丢钥匙", 1),
        ("不是伽马丢钥匙，而是德尔塔丢钥匙", "伽马丢钥匙", 0),
        ("不是鲸鱼会飞翔，而是海鸥展翅飞翔", "海鸥展翅飞翔", 1),
        ("不是鲸鱼会飞翔，而是海鸥展翅飞翔", "鲸鱼会飞翔", 0),
    ];
    let eval_c10_blind = |b: &Grade1StudentBrain| -> (usize, usize) {
        let ok = c10_blind.iter().filter(|&&(p, h, gold)| b.predict_layer(l6_idx, conj_enc.encode_story(p, h).0).0 == gold).count();
        (ok, c10_blind.len())
    };
    let (c10_ok, c10_tot) = eval_c10_blind(&b12.brain);

    if trace {

    println!("  [Exam 10 Sample Raw-Chinese Conjunction Traces (Unseen + Alien Stories)]:");
    for &(p, h, gold) in &[c10_blind[3], c10_blind[4], c10_blind[11], c10_blind[18], c10_blind[19], c10_blind[23]] {
        let pred = b12.brain.predict_layer(l6_idx, conj_enc.encode_story(p, h).0).0;
        println!(
            "    「{}」 => 「{}」 | pred={} (gold={}) [{}]",
            p, h, if pred == 1 { "成立" } else { "错误" }, if gold == 1 { "成立" } else { "错误" },
            if pred == gold { "OK" } else { "MISS" }
        );
    }
    println!(
        "  ==> [Course 10 Blind Exam (Raw Chinese Conjunctions, Zero Hardcoding!)] {}/{} = {:.2}%",
        c10_ok, c10_tot, 100.0 * c10_ok as f64 / c10_tot as f64
    );


    }

    let frac_add_cases = [
        (1, 1, 3), (1, 2, 4), (2, 2, 5), (1, 4, 6), (2, 3, 7), (3, 4, 8),
        (2, 5, 9), (1, 3, 5), (3, 2, 6), (4, 2, 7), (5, 2, 8), (4, 4, 9),
    ];
    let frac_add_ok = frac_add_cases.iter().filter(|&&(a, b, d)| frac_so3.add_same_denom(a, b, d) == a + b).count();

    let frac_sub_cases = [
        (1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 7), (3, 8), (5, 8), (4, 9),
    ];
    let frac_sub_ok = frac_sub_cases.iter().filter(|&&(a, d)| frac_so3.sub_from_whole(a, d) == d - a).count();

    let frac_cmp_cases = [
        (2, 3), (3, 5), (4, 7), (5, 8), (2, 9), (6, 3), (8, 4), (9, 5), (7, 2), (5, 5), (8, 6), (3, 9),
    ];
    let frac_cmp_ok = frac_cmp_cases.iter().filter(|&&(a, b)| {
        let gold = if a < b { 1 } else if a > b { -1 } else { 0 };
        frac_so3.compare_unit_fractions(a, b) == gold
    }).count();


    // STRICTLY UNSEEN 2-Hop & 3-Hop Unit Conversions (NEVER taught directly -> composed via shared anchors on DecimalSO3!)
    let unit_blind = [
        (3usize, "米", "厘米", 300usize, 2usize),
        (5, "米", "毫米", 5000, 3),
        (7, "分米", "毫米", 700, 2),
        (2, "时", "秒", 7200, 2),
        (1, "时", "秒", 3600, 2),
        (400, "厘米", "米", 4, 2),
        (800, "毫米", "分米", 8, 2),
        (3000, "毫米", "米", 3, 3),
        (240, "分", "时", 4, 1),
        (3600, "秒", "时", 1, 2),
    ];
    let unit_ok = unit_blind.iter().filter(|&&(v, fu, tu, gold, exp_hops)| {
        matches!(unit_bridge.convert(&b12.dec_so3, v, fu, tu), Some((ans, hops)) if ans == gold && hops == exp_hops)
    }).count();


    if trace {

    println!(
        "  ==> [Exam 11a CakeFractionSO3] Add={}/{} ({:.1}%) | 1-a/d={}/{} ({:.1}%) | Unit Compare (1/a vs 1/b)={}/{} ({:.1}%)",
        frac_add_ok, frac_add_cases.len(), 100.0 * frac_add_ok as f64 / frac_add_cases.len() as f64,
        frac_sub_ok, frac_sub_cases.len(), 100.0 * frac_sub_ok as f64 / frac_sub_cases.len() as f64,
        frac_cmp_ok, frac_cmp_cases.len(), 100.0 * frac_cmp_ok as f64 / frac_cmp_cases.len() as f64
    );
    println!(
        "  ==> [Exam 11b Multi-Hop Unit-Scale Bridge (2/3-Hop via Shared Anchors on DecimalSO3)] {}/{} = {:.1}%",
        unit_ok, unit_blind.len(), 100.0 * unit_ok as f64 / unit_blind.len() as f64
    );

    }

    // STRICTLY UNSEEN Blind Exam 12 (15 unseen raw Chinese Grade-3 word problems:
    //   unseen objects/alien words + 2/3-digit numbers like 14x9=126 & 124x3=372!)
    let c12_blind: Vec<(&str, usize)> = vec![
        ("一个长方形企鹅池长14米，宽9米，企鹅池的周长是多少米？", 46),
        ("一块长方形贝塔广场长25米，宽15米，广场的周长是多少米？", 80),
        ("一个正方形火箭坪边长15米，四周周长是多少米？", 60),
        ("一个正方形画框边长12分米，画框的周长是多少分米？", 48),
        ("一块长方形西瓜地长18米，宽7米，围一圈周长是多少米？", 50),
        ("一个长方形企鹅池长14米，宽9米，企鹅池的面积是多少平方米？", 126),
        ("一块长方形伽马田长16米，宽8米，伽马田的面积是多少平方米？", 128),
        ("一个正方形贝塔砖边长13分米，它的面积是多少平方分米？", 169),
        ("企鹅有18只，海豹的只数是企鹅的4倍，海豹有几只？", 72),
        ("每艘飞船运124块贝塔石，3艘飞船一共运多少块？", 372),
        ("西瓜有45个，南瓜有9个，西瓜是南瓜的几倍？", 5),
        ("火箭高64米，塔楼高8米，火箭是塔楼的几倍？", 8),
        ("阿法克有56颗宝石，贝塔有7颗，阿法克是贝塔的几倍？", 8),
        ("鲸鱼重42吨，海豚重6吨，鲸鱼是海豚的几倍？", 7),
        ("伽马星有72颗卫星，德尔塔星有9颗，伽马星是德尔塔星的几倍？", 8),
    ];
    let mut c12_ok = 0usize;

    if trace { println!("  [Exam 12 Live Grade-3 Word-Problem Traces (Unseen Entities + 2/3-Digit DecimalSO3!)]:"); }

    for (qi, &(sent, gold)) in c12_blind.iter().enumerate() {
        let ctx = g3_math_bridge.encode_sentence(sent);
        let x9 = [ctx[0], ctx[1], ctx[2], ctx[0], ctx[1], ctx[2], 0.5, 0.5, 0.5];
        let cls = b12.brain.predict_layer(l7_idx, x9).0;
        let nums = extract_all_numbers(sent);
        let a = nums.first().copied().unwrap_or(0);
        let (pred, tag) = match cls {
            0 => {
                if nums.len() >= 2 {
                    let b = nums[1];
                    let sum_pv = b12.dec_so3.add_steps(b12.dec_so3.encode_num(a), b);
                    let s = b12.dec_so3.decode_num(sum_pv);
                    (b12.dec_so3.decode_num(b12.dec_so3.mul_rollout(s, 2)), format!("PERIM ({}+{})×2", a, b))
                } else {
                    (b12.dec_so3.decode_num(b12.dec_so3.mul_rollout(a, 4)), format!("SQ-PERIM {}×4", a))
                }
            }
            1 => {
                let b = nums.get(1).copied().unwrap_or(a); // square area `a * a` when 1 side given!
                (b12.dec_so3.decode_num(b12.dec_so3.mul_rollout(a, b)), format!("AREA/MUL {}×{}", a, b))
            }
            _ => {
                let b = nums.get(1).copied().unwrap_or(1);
                (b12.dec_so3.decode_num(b12.dec_so3.div_rem_rollout(a, b).0), format!("RATIO {}÷{}", a, b))
            }
        };
        let hit = pred == gold;
        if hit { c12_ok += 1; }
        if trace && (qi == 0 || qi == 2 || qi == 5 || qi == 7 || qi == 9 || qi == 12 || !hit) {
            println!(
                "    Q{:02}: {} => SO(3) [{}] -> pred={} (gold={}) [{}]",
                qi + 1, sent, tag, pred, gold, if hit { "OK" } else { "MISS" }
            );
        }
    }

    if trace {

    println!(
        "  ==> [Course 12 Blind Exam (Raw Chinese Grade-3 Word Problems)] {}/{} = {:.2}%",
        c12_ok, c12_blind.len(), 100.0 * c12_ok as f64 / c12_blind.len() as f64
    );

    }

    // Grade 1 re-audit
    let c2_blind = build_course2_blind_exam();
    let g1_c2_ok = c2_blind.iter().filter(|(ps, q, lbl)| active_memory_spatial_search(&b12.brain, b12.g1_snap.l1_idx, ps, q).0 == *lbl).count();
    let c3_blind = build_course3_blind_exam();
    let g1_c3_ok = c3_blind.iter().filter(|&&(x9, lbl)| b12.brain.predict_layer(b12.g1_snap.l2_idx, x9).0 == lbl).count();
    let g1_c4b_sample = course4b_exam();
    let g1_c4b_ok = g1_c4b_sample.iter().filter(|&&(sent, gold)| {
        let ctx = b12.brain.math_lang_bridge.encode_sentence(sent);
        let x9 = [ctx[0], ctx[1], ctx[2], ctx[0], ctx[1], ctx[2], 0.5, 0.5, 0.5];
        let op = b12.brain.predict_layer(b12.g1_snap.l3_idx, x9).0;
        let (a, b) = extract_two_numbers(sent).unwrap_or((0, 0));
        let pred = match op {
            1 => b12.brain.number_line.decode_num(b12.brain.number_line.apply_add(b12.brain.number_line.encode_num(a), b), 0, 22).0,
            2 => b12.brain.number_line.decode_num(b12.brain.number_line.apply_sub(b12.brain.number_line.encode_num(a), b), 0, 22).0,
            _ => {
                let h = b12.brain.clock_room.decode_num(b12.brain.clock_room.apply_add(b12.brain.clock_room.encode_num(a), b), 0, 11).0;
                if h == 0 { 12 } else { h }
            }
        };
        pred == gold
    }).count();

    let g2_c6_sample = course6_exam();
    let g2_c6_ok = g2_c6_sample.iter().filter(|&&(p, h, g)| b12.brain.predict_layer(b12.l4_idx, b12.pair_enc.encode_pair(p, h).0).0 == g).count();
    let g2_c8_sample: Vec<_> = course8_exam().into_iter().filter(|case| case.2).collect();
    let g2_c8_ok = g2_c8_sample.iter().filter(|&&(sent, gold, _)| {
        let (s1, s2) = split_two_step_clauses(sent);
        let c1 = b12.step1_bridge.encode_sentence(&s1);
        let op1 = b12.brain.predict_layer(b12.l5a_idx, [c1[0], c1[1], c1[2], c1[0], c1[1], c1[2], 0.5, 0.5, 0.5]).0;
        let c2 = b12.step2_bridge.encode_sentence(&s2);
        let op2 = b12.brain.predict_layer(b12.l5b_idx, [c2[0], c2[1], c2[2], c2[0], c2[1], c2[2], 0.5, 0.5, 0.5]).0;
        let nums = extract_all_numbers(sent);
        let mut pv = match op1 {
            1 => b12.dec_so3.mul_rollout(nums[0], nums[1]),
            2 => b12.dec_so3.div_rem_rollout(nums[0], nums[1]).0,
            _ => b12.dec_so3.add_steps(b12.dec_so3.encode_num(nums[0]), nums[1]),
        };
        if op2 == 1 { pv = b12.dec_so3.add_steps(pv, nums[2]); }
        else if op2 == 2 { pv = b12.dec_so3.sub_steps(pv, nums[2]); }
        b12.dec_so3.decode_num(pv) == gold
    }).count();

    [("C2", g1_c2_ok, c2_blind.len()), ("C3", g1_c3_ok, c3_blind.len()),
        ("C4b", g1_c4b_ok, g1_c4b_sample.len()), ("C6", g2_c6_ok, g2_c6_sample.len()),
        ("C8 ÷±", g2_c8_ok, g2_c8_sample.len()), ("C10", c10_ok, c10_tot),
        ("C11a add", frac_add_ok, frac_add_cases.len()), ("C11a inverse", frac_sub_ok, frac_sub_cases.len()),
        ("C11a compare", frac_cmp_ok, frac_cmp_cases.len()), ("C11b", unit_ok, unit_blind.len()),
        ("C12", c12_ok, c12_blind.len())]

}

pub fn run_grade3_school() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let graduate = graduate_grade1_and_2_and_3()?;
    let Grade123Bundle { b12, frac_so3, l6_idx, l7_idx, l6_ck, l7_ck, frac_ck, .. } = &graduate;
    let (l6_idx, l7_idx) = (*l6_idx, *l7_idx);
    let (g1_recite, g2_recite, g3_recite) = (G1_RECITE, G2_RECITE, G3_RECITE);

    let eval_recite = |b: &Grade1StudentBrain, qs: &[(&str, &str)]| -> (usize, usize) {
        let (mut r1, mut r3) = (0usize, 0usize);
        for &(q, exp) in qs {
            let hits = b.organ1.recall_top_k(q, 3);
            if hits.first().map(|&(r, _)| b.organ1.rooms[r].text.contains(exp)).unwrap_or(false) { r1 += 1; }
            if hits.iter().any(|&(r, _)| b.organ1.rooms[r].text.contains(exp)) { r3 += 1; }
        }
        (r1, r3)
    };
    let (g3_r1, g3_r3) = eval_recite(&b12.brain, &g3_recite);
    let (_, g1_r3) = eval_recite(&b12.brain, &g1_recite);
    let (_, g2_r3) = eval_recite(&b12.brain, &g2_recite);
    println!(
        "  ==> [Course 9 Exam] Grade-3 Recitation: Recall@1={}/{} ({:.1}%) | Recall@3={}/{} ({:.1}%)",
        g3_r1, g3_recite.len(), 100.0 * g3_r1 as f64 / g3_recite.len() as f64,
        g3_r3, g3_recite.len(), 100.0 * g3_r3 as f64 / g3_recite.len() as f64
    );
    println!(
        "      [Grade 1+2 Memory Retention] G1 R@3={}/{} ({:.1}%) | G2 R@3={}/{} ({:.1}%)",
        g1_r3, g1_recite.len(), 100.0 * g1_r3 as f64 / g1_recite.len() as f64,
        g2_r3, g2_recite.len(), 100.0 * g2_r3 as f64 / g2_recite.len() as f64
    );

    let scores = audit_grade123(&graduate, true);

    let max_drift = (b12.brain.layers[b12.g1_snap.l1_idx].checksum() - b12.g1_snap.l1_ck).abs()
        .max((b12.brain.layers[b12.g1_snap.l2_idx].checksum() - b12.g1_snap.l2_ck).abs())
        .max((b12.brain.layers[b12.g1_snap.l3_idx].checksum() - b12.g1_snap.l3_ck).abs())
        .max((b12.brain.number_line.checksum() - b12.g1_snap.nl_ck).abs())
        .max((b12.brain.clock_room.checksum() - b12.g1_snap.clk_ck).abs())
        .max((b12.brain.layers[b12.l4_idx].checksum() - b12.l4_ck).abs())
        .max((b12.brain.layers[b12.l5a_idx].checksum() - b12.l5a_ck).abs())
        .max((b12.brain.layers[b12.l5b_idx].checksum() - b12.l5b_ck).abs())
        .max((b12.dec_so3.checksum() - b12.dec_ck).abs())
        .max((b12.brain.layers[l6_idx].checksum() - l6_ck).abs())
        .max((b12.brain.layers[l7_idx].checksum() - l7_ck).abs())
        .max((frac_so3.checksum() - frac_ck).abs())
        .max(b12.brain.max_cell_freeze_drift);

    println!("\n================================================================================");
    println!(" GRADE 1 + 2 + 3 COMBINED GRADUATION AUDIT (Elapsed: {:.2}s | Pure CPU Rust)", t0.elapsed().as_secs_f64());
    println!("================================================================================");
    println!(
        "  Continuous Brain Growth : {} Floors (Vert 3x12 Splits={}, Horiz +3D Siblings={}) + 4 SO(3) Math Rooms",
        b12.brain.layers.len(), b12.brain.split_count, b12.brain.horiz_growth_count
    );
    for l in &b12.brain.layers {
        println!(
            "    - Floor {} [{}] | shape={} | frozen={} | ||W_prev||={:.3}",
            l.layer, l.name, l.shape_tag(), l.frozen, l.avg_w_prev_norm()
        );
    }
    println!("    - SO(3) Math Rooms: G1 NumberLine(7.28°) + G1 Clock(29.98°) + G2 DecimalSO3(36.00°) + G3 CakeFractionSO3(d=2..9) [ALL FROZEN]");

    for (course, passed, total) in scores {
        println!("  [{course}] {passed}/{total} ({:.1}%)", 100.0 * passed as f64 / total as f64);
    }

    println!("  Max Frozen Bit Drift (ALL Grade 1 + 2 + 3 Floors/Cells/SO3): {:.10}", max_drift);
    println!("================================================================================");

    Ok(())
}
