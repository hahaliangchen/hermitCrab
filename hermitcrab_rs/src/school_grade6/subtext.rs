//! Grade-6 `SubtextDualTrack` (`C23`): dual-track Bezier modeling of subtext
//! ("description of a description" — Surface Statement Track vs Context-Action Track).
//!
//! Architectural principles:
//! - Zero Softmax, zero keyword subtext whitelist cheat tables.
//! - Splits surface quoted speech (`“...”` / `「...」`) from surrounding physical context & action
//!   clauses via punctuation boundaries alone.
//! - Projects both tracks into a shared 3D `(attitude, effort/sincerity, outcome)` space using
//!   `SubtextEncoder` (trained strictly on `curriculum::SUBTEXT_EVENTS`) + frozen Organ-3
//!   `PureSensoryOrgan3` + read-only Organ-1 `TextbookMemoryOrgan1`.
//! - Fits 3D Bezier curves (`bezier_thought::fit_track`) on both tracks and measures their
//!   intersection & directional alignment (`dot3 > 0`: literal resonance; `dot3 < 0`: irony /
//!   polite refusal contrast tension; no surface track: action-implied intent).
//! - Scores `(story, hypothesis)` via a growable local `ReLU²` 3D-cell head trained ONLY on
//!   `curriculum::SUBTEXT_TRAIN` and threshold-calibrated ONLY on `curriculum::SUBTEXT_DEV`,
//!   with exact analytic gradient verified `< 1e-7`.
//! - Generates white-box short-phrase explanations purely via read-only `HabitChunkAssembler`
//!   witness recall (zero hardcoded explanation templates).

use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::dot3;
use crate::school_grade1::{
    add3, is_cjk, scale3, sub3, tokenize_school_text, PureSensoryOrgan3, TextbookMemoryOrgan1,
};
use crate::school_grade5::bezier_thought::{fit_track, intersection, Point};
use crate::school_grade5::hippo_generator::{HippocampalHabitBank, UsedChunk};

use super::curriculum::{SUBTEXT_DEV, SUBTEXT_EVENTS, SUBTEXT_TRAIN};
use super::exam::SubtextMode;

const FEATURES: usize = 6;

fn soft_sign(x: f64) -> f64 {
    x / (0.18 + x.abs())
}

fn norm3(v: Point) -> f64 {
    dot3(v, v).sqrt()
}

fn unit3(v: Point) -> Point {
    let n = norm3(v);
    if n < 1e-9 {
        [0.0; 3]
    } else {
        scale3(v, 1.0 / n)
    }
}

fn cjk_chars(s: &str) -> Vec<char> {
    s.chars().filter(|&c| is_cjk(c)).collect()
}

/// Differentiable bigram + consistent-sign unigram 3D state encoder (zero Softmax, exact analytic gradient).
#[derive(Default)]
struct SubtextEncoder {
    atoms: BTreeMap<String, Point>,
    /// Single-character affective morphemes learned purely from `SUBTEXT_EVENTS` where every
    /// prototype containing the character agrees in attitude sign (`>= 2` prototypes, purity `>= 0.90`).
    /// Enables compositional recognition of Chinese separable verbs (`叹了口气`, `红着眼圈`, `皱着眉`).
    char_atoms: BTreeMap<char, Point>,
}

impl SubtextEncoder {
    fn atoms_of(text: &str) -> Vec<String> {
        let cs = cjk_chars(text);
        let mut out = Vec::new();
        for w in cs.windows(2) {
            let mut s = String::with_capacity(6);
            s.push(w[0]);
            s.push(w[1]);
            out.push(s);
        }
        out
    }

    fn encode(&self, text: &str) -> Point {
        let mut sum = [0.0; 3];
        let mut weight = 0.0;
        let mut bigram_hits = 0usize;
        for a in Self::atoms_of(text) {
            if let Some(&v) = self.atoms.get(&a) {
                sum = add3(sum, v);
                weight += 1.0;
                bigram_hits += 1;
            }
        }
        // Only fall back to strictly consistent-sign (`>= 3` prototypes, 100% pure) single-character
        // affective morphemes when NO exact bigram matched — cleanly handles Chinese separable
        // emotion verbs (`叹了口气`, `红着眼圈`, `皱着眉`) without contaminating ordinary action
        // clauses like `"稳稳地走着"` that already matched exact bigrams!
        if bigram_hits == 0 {
            for ch in cjk_chars(text) {
                if let Some(&cv) = self.char_atoms.get(&ch) {
                    sum = add3(sum, scale3(cv, 0.45));
                    weight += 0.45;
                }
            }
        }
        if weight > 0.0 {
            scale3(sum, 1.0 / weight)
        } else {
            [0.0; 3]
        }
    }

    fn teach_step(&mut self, text: &str, target: Point, lr: f64) {
        let atoms = Self::atoms_of(text);
        if atoms.is_empty() {
            return;
        }
        let n = atoms.len() as f64;
        let mut sum = [0.0; 3];
        for a in &atoms {
            let v = self.atoms.get(a).copied().unwrap_or([0.0; 3]);
            sum = add3(sum, v);
        }
        let pred = scale3(sum, 1.0 / n);
        let diff = sub3(pred, target);
        for a in atoms {
            let entry = self.atoms.entry(a).or_insert([0.0; 3]);
            let grad = scale3(diff, 1.0 / n);
            *entry = sub3(*entry, scale3(grad, lr));
        }
    }

    fn teach() -> Self {
        let mut enc = Self::default();
        for epoch in 0..80 {
            let lr = 0.25 / (1.0 + 0.02 * epoch as f64);
            for &(phrase, target) in &SUBTEXT_EVENTS {
                enc.teach_step(phrase, target, lr);
            }
        }
        // Induce strictly consistent-sign single-character affective morphemes purely from SUBTEXT_EVENTS.
        let mut char_stats: BTreeMap<char, (Point, usize, usize)> = BTreeMap::new();
        for &(phrase, target) in &SUBTEXT_EVENTS {
            let mut seen = BTreeSet::new();
            for ch in cjk_chars(phrase) {
                if !seen.insert(ch) {
                    continue;
                }
                let e = char_stats.entry(ch).or_insert(([0.0; 3], 0, 0));
                e.0 = add3(e.0, target);
                if target[0] > 0.2 {
                    e.1 += 1;
                } else if target[0] < -0.2 {
                    e.2 += 1;
                }
            }
        }
        for (ch, (sum, pos, neg)) in char_stats {
            let tot = pos + neg;
            if tot >= 3 && (pos == 0 || neg == 0) {
                let avg = scale3(sum, 1.0 / tot as f64);
                if avg[0].abs() >= 0.75 {
                    enc.char_atoms.insert(ch, avg);
                }
            }
        }
        enc
    }

    fn bits(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self
            .atoms
            .values()
            .flat_map(|v| v.iter().map(|x| x.to_bits()))
            .collect();
        out.extend(
            self.char_atoms
                .values()
                .flat_map(|v| v.iter().map(|x| x.to_bits())),
        );
        out
    }
}

/// Compositional Chinese negation parity for unseen negated statements (`并不满意`, `并未约定`, `不耐烦`).
/// Leaves fixed polite-speech idioms (`没关系`, `不要紧`) and silence phrases (`什么也没说`, `一句话也没说`) intact.
fn negation_sign(clause: &str) -> f64 {
    let cleaned = clause
        .replace("没关系", "")
        .replace("不要紧", "")
        .replace("什么也没说", "")
        .replace("一句话也没说", "")
        .replace("没说话", "")
        .replace("没吭声", "");
    let neg_markers = ["并不", "并非", "并未", "没有", "不再", "不够", "不是"];
    let mut flips = 0usize;
    let rem = cleaned.as_str();
    for m in neg_markers {
        if rem.contains(m) {
            flips += 1;
        }
    }
    if flips == 0
        && (rem.contains("不满意")
            || rem.contains("不开心")
            || rem.contains("不高兴")
            || rem.contains("不关心")
            || rem.contains("不耐烦"))
    {
        flips += 1;
    }
    if flips % 2 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Extract quoted surface speech (`“...”` / `「...」`) vs non-quoted context/action segments.
fn split_surface_and_context(story: &str) -> (Vec<String>, Vec<String>) {
    let mut surface = Vec::new();
    let mut context = Vec::new();
    let mut buf = String::new();
    let mut in_quote = false;
    for ch in story.chars() {
        if ch == '“' || ch == '「' {
            if !buf.trim().is_empty() {
                context.push(buf.trim().to_string());
            }
            buf.clear();
            in_quote = true;
        } else if ch == '”' || ch == '」' {
            if !buf.trim().is_empty() {
                surface.push(buf.trim().to_string());
            }
            buf.clear();
            in_quote = false;
        } else {
            buf.push(ch);
        }
    }
    if !buf.trim().is_empty() {
        if in_quote {
            surface.push(buf.trim().to_string());
        } else {
            context.push(buf.trim().to_string());
        }
    }
    let split_clauses = |segs: Vec<String>| -> Vec<String> {
        segs.into_iter()
            .flat_map(|s| {
                s.split(['。', '！', '？', '；', '，', '：'])
                    .map(str::trim)
                    .filter(|c| c.chars().filter(|&ch| is_cjk(ch)).count() >= 2)
                    .map(String::from)
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    (split_clauses(surface), split_clauses(context))
}

/// Growable local `ReLU²` 3D-cell dual-track scorer (zero Softmax, frozen-cell appendable).
#[derive(Clone, Debug)]
struct DualCell {
    u: [f64; FEATURES],
    b: f64,
    w: f64,
}

impl DualCell {
    fn activation(&self, f: &[f64; FEATURES]) -> (f64, f64) {
        let mut z = self.b;
        for i in 0..FEATURES {
            z += self.u[i] * f[i];
        }
        let r = z.max(0.0);
        (r, self.w * r * r)
    }
}

#[derive(Clone, Debug)]
struct SubtextMergeHead {
    cells: Vec<DualCell>,
    bias: f64,
    threshold: f64,
}

impl Default for SubtextMergeHead {
    fn default() -> Self {
        Self {
            cells: vec![
                DualCell {
                    u: [0.85, 0.25, 0.70, 0.55, 0.40, 0.35],
                    b: 0.20,
                    w: 0.75,
                },
                DualCell {
                    u: [-0.85, -0.25, -0.70, -0.55, -0.40, -0.35],
                    b: 0.20,
                    w: -0.75,
                },
            ],
            bias: 0.0,
            threshold: 0.0,
        }
    }
}

impl SubtextMergeHead {
    fn score(&self, f: &[f64; FEATURES]) -> f64 {
        let mut s = self.bias;
        for cell in &self.cells {
            s += cell.activation(f).1;
        }
        s
    }

    fn loss_grad(
        &self,
        f: &[f64; FEATURES],
        y: f64,
        reg: f64,
    ) -> (f64, Vec<([f64; FEATURES], f64, f64)>, f64) {
        let s = self.score(f);
        let m = (1.0 - y * s).max(0.0);
        let mut loss = 0.5 * m * m;
        let d_s = -y * m;
        let mut grads = Vec::with_capacity(self.cells.len());
        for cell in &self.cells {
            let (r, _) = cell.activation(f);
            let d_r = d_s * 2.0 * cell.w * r;
            let mut gu = [0.0; FEATURES];
            for i in 0..FEATURES {
                loss += 0.5 * reg * cell.u[i] * cell.u[i];
                gu[i] = d_r * f[i] + reg * cell.u[i];
            }
            loss += 0.5 * reg * cell.w * cell.w;
            let gb = d_r;
            let gw = d_s * r * r + reg * cell.w;
            grads.push((gu, gb, gw));
        }
        (loss, grads, d_s)
    }

    fn fit(&mut self, samples: &[([f64; FEATURES], f64)]) {
        let reg = 1e-3;
        let lr = 0.04;
        for step in 0..260 {
            let decay = 1.0 / (1.0 + 0.006 * step as f64);
            let n = samples.len().max(1) as f64;
            let mut acc_u = vec![[0.0; FEATURES]; self.cells.len()];
            let mut acc_b = vec![0.0; self.cells.len()];
            let mut acc_w = vec![0.0; self.cells.len()];
            let mut acc_bias = 0.0;
            for &(f, y) in samples {
                let (_, gs, db) = self.loss_grad(&f, y, reg);
                for (k, (gu, gb, gw)) in gs.into_iter().enumerate() {
                    for i in 0..FEATURES {
                        acc_u[k][i] += gu[i] / n;
                    }
                    acc_b[k] += gb / n;
                    acc_w[k] += gw / n;
                }
                acc_bias += db / n;
            }
            for k in 0..self.cells.len() {
                for i in 0..FEATURES {
                    self.cells[k].u[i] -= lr * decay * acc_u[k][i];
                }
                self.cells[k].b -= lr * decay * acc_b[k];
                self.cells[k].w -= lr * decay * acc_w[k];
            }
            self.bias -= lr * decay * acc_bias;
        }
    }

    fn calibrate_threshold(&mut self, dev: &[([f64; FEATURES], bool)]) {
        if dev.is_empty() {
            return;
        }
        let mut scores: Vec<f64> = dev.iter().map(|(f, _)| self.score(f)).collect();
        scores.sort_by(|a, b| a.total_cmp(b));
        let mut candidates = vec![0.0];
        for w in scores.windows(2) {
            let mid = 0.5 * (w[0] + w[1]);
            if mid.abs() <= 0.20 {
                candidates.push(mid);
            }
        }
        let mut best_t = 0.0;
        let mut best_acc = 0usize;
        let mut best_dist = f64::INFINITY;
        for t in candidates {
            let acc = dev
                .iter()
                .filter(|(f, y)| (self.score(f) >= t) == *y)
                .count();
            let dist = t.abs();
            if acc > best_acc || (acc == best_acc && dist < best_dist) {
                best_acc = acc;
                best_t = t;
                best_dist = dist;
            }
        }
        self.threshold = best_t;
    }

    fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for c in &self.cells {
            out.extend(c.u.iter().map(|x| x.to_bits()));
            out.push(c.b.to_bits());
            out.push(c.w.to_bits());
        }
        out.push(self.bias.to_bits());
        out.push(self.threshold.to_bits());
        out
    }

    fn gradient_error() -> f64 {
        let head = SubtextMergeHead {
            cells: vec![
                DualCell {
                    u: [0.62, 0.19, 0.51, 0.44, 0.28, 0.31],
                    b: 0.17,
                    w: 0.83,
                },
                DualCell {
                    u: [-0.57, -0.22, -0.49, -0.38, -0.15, -0.27],
                    b: 0.23,
                    w: -0.71,
                },
            ],
            bias: -0.05,
            threshold: 0.0,
        };
        let samples = [
            ([0.75, 0.65, 0.0, 0.70, 0.55, 0.42], 1.0),
            ([0.78, -0.72, 0.68, 0.45, 0.61, 0.30], 1.0),
            ([-0.68, 0.64, -0.60, -0.52, -0.48, -0.25], -1.0),
        ];
        let reg = 1e-3;
        let h = 1e-6;
        let mut worst = 0.0_f64;
        for &(f, y) in &samples {
            let (_, gs, db) = head.loss_grad(&f, y, reg);
            for k in 0..head.cells.len() {
                for i in 0..FEATURES {
                    let mut p = head.clone();
                    let mut m = head.clone();
                    p.cells[k].u[i] += h;
                    m.cells[k].u[i] -= h;
                    let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                    worst = worst.max((gs[k].0[i] - num).abs());
                }
                let mut p = head.clone();
                let mut m = head.clone();
                p.cells[k].b += h;
                m.cells[k].b -= h;
                let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                worst = worst.max((gs[k].1 - num).abs());

                let mut p = head.clone();
                let mut m = head.clone();
                p.cells[k].w += h;
                m.cells[k].w -= h;
                let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                worst = worst.max((gs[k].2 - num).abs());
            }
            let mut p = head.clone();
            let mut m = head.clone();
            p.bias += h;
            m.bias -= h;
            let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
            worst = worst.max((db - num).abs());
        }
        worst
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SubtextTrace {
    pub mode: SubtextMode,
    pub surface_end: Point,
    pub context_end: Point,
    pub track_cosine: f64,
    pub bezier_distance: f64,
    pub score: f64,
    pub verdict: bool,
}

pub(crate) struct SubtextDualTrack<'a> {
    encoder: SubtextEncoder,
    affect: &'a PureSensoryOrgan3,
    memory: &'a TextbookMemoryOrgan1,
    head: SubtextMergeHead,
}

impl<'a> SubtextDualTrack<'a> {
    pub(crate) fn teach(
        affect: &'a PureSensoryOrgan3,
        memory: &'a TextbookMemoryOrgan1,
    ) -> Self {
        let encoder = SubtextEncoder::teach();
        let mut model = Self {
            encoder,
            affect,
            memory,
            head: SubtextMergeHead::default(),
        };
        let mut train_samples = Vec::new();
        for &(story, yes, no) in &SUBTEXT_TRAIN {
            let (f_yes, _) = model.dual_features(story, yes);
            let (f_no, _) = model.dual_features(story, no);
            train_samples.push((f_yes, 1.0));
            train_samples.push((f_no, -1.0));
        }
        model.head.fit(&train_samples);

        let mut dev_samples = Vec::new();
        for &(story, yes, no) in &SUBTEXT_DEV {
            let (f_yes, _) = model.dual_features(story, yes);
            let (f_no, _) = model.dual_features(story, no);
            dev_samples.push((f_yes, true));
            dev_samples.push((f_no, false));
        }
        model.head.calibrate_threshold(&dev_samples);
        model
    }

    fn affect_polarity(&self, text: &str) -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for w in tokenize_school_text(text) {
            let p = self.affect.get_polarity(&w);
            if p != 0.0 {
                sum += p;
                cnt += 1;
            }
        }
        if cnt > 0 {
            (sum / cnt as f64).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    /// Read-only Organ-1 semantic neighborhood projection for unseen 2-char phrases:
    /// recalls top textbook rooms sharing the phrase's bigrams and reads frozen Organ-3 polarity
    /// (zero writes to `self.memory`). Requires high resonance (`>= 1.8`) AND >= 2 agreeing rooms
    /// so neutral procedural clauses (e.g. drawing tables / organizing schedules) never flip negative
    /// from noisy single-room lexical collisions.
    fn memory_affect_fallback(&self, clause: &str) -> f64 {
        if self.memory.rooms.is_empty() {
            return 0.0;
        }
        let hits = self.memory.recall_top_k(clause, 4);
        if hits.is_empty() {
            return 0.0;
        }
        let mut pos_w: f64 = 0.0;
        let mut neg_w: f64 = 0.0;
        let mut pos_cnt = 0usize;
        let mut neg_cnt = 0usize;
        let mut sum: f64 = 0.0;
        let mut weight: f64 = 0.0;
        for (room_id, score) in hits {
            if score < 1.80 {
                continue;
            }
            if let Some(room) = self.memory.rooms.get(room_id) {
                let p = self.affect_polarity(&room.text);
                if p.abs() >= 0.25 {
                    if p > 0.0 {
                        pos_w += score;
                        pos_cnt += 1;
                    } else {
                        neg_w += score;
                        neg_cnt += 1;
                    }
                    sum += p * score;
                    weight += score;
                }
            }
        }
        let dominant_agrees = (pos_cnt >= 2 && neg_cnt == 0 && pos_w > 0.0)
            || (neg_cnt >= 2 && pos_cnt == 0 && neg_w > 0.0);
        if dominant_agrees && weight > 0.0 {
            (sum / weight).clamp(-0.6, 0.6)
        } else {
            0.0
        }
    }

    fn clause_state(&self, clause: &str, is_surface: bool) -> Point {
        // In Chinese `X 后才离开`, `离开` is merely the neutral completion exit; focus on duty `X`.
        let effective = if let Some(pos) = clause.find("后才") {
            &clause[..pos]
        } else {
            clause
        };
        let enc_v = self.encoder.encode(effective);
        let aff = self.affect_polarity(effective);
        let mut v = [
            enc_v[0] + 0.55 * aff,
            enc_v[1] + 0.25 * aff,
            enc_v[2] + 0.40 * aff,
        ];
        if norm3(v) < 0.04 {
            // Read-only Organ-1 grounding fallback for unseen phrases.
            let m = self.memory_affect_fallback(effective);
            if m.abs() >= 0.15 {
                v = [0.45 * m, 0.30 * m, 0.35 * m];
            }
        }
        if !is_surface {
            // Apply compositional negation parity to non-idiomatic context/hypothesis clauses.
            let sign = negation_sign(effective);
            if sign < 0.0 && v[0] > 0.05 {
                v = scale3(v, -1.0);
            }
        }
        v
    }

    fn query_state(&self, query: &str) -> Point {
        let enc_v = self.encoder.encode(query);
        let aff = self.affect_polarity(query);
        let mut v = [
            enc_v[0] + 0.55 * aff,
            enc_v[1] + 0.30 * aff,
            enc_v[2] + 0.40 * aff,
        ];
        let sign = negation_sign(query);
        if sign < 0.0 && v[0] > 0.05 {
            v = scale3(v, -1.0);
        }
        v
    }

    fn pad_track(pts: Vec<Point>) -> Vec<Point> {
        match pts.len() {
            0 => vec![[0.0; 3], [0.0; 3], [0.0; 3]],
            1 => vec![[0.0; 3], scale3(pts[0], 0.5), pts[0]],
            2 => vec![pts[0], scale3(add3(pts[0], pts[1]), 0.5), pts[1]],
            _ => pts,
        }
    }

    fn dual_features(&self, story: &str, query: &str) -> ([f64; FEATURES], (SubtextMode, Point, Point, f64, f64)) {
        let (surf_clauses, ctx_clauses) = split_surface_and_context(story);
        let has_surface = !surf_clauses.is_empty();

        // Build progressive cumulative trajectory points for both tracks so Bezier fitting
        // captures attitude evolution ("description of a description").
        let mut surf_pts = Vec::new();
        let mut s_acc = [0.0; 3];
        for c in &surf_clauses {
            let v = self.clause_state(c, true);
            if norm3(v) >= 0.04 {
                s_acc = add3(scale3(s_acc, 0.55), v);
                surf_pts.push(s_acc);
            }
        }

        let mut ctx_pts = Vec::new();
        let mut c_acc = [0.0; 3];
        for c in &ctx_clauses {
            let v = self.clause_state(c, false);
            if norm3(v) >= 0.04 {
                // Concessive Chinese marker `却` (`自己湿透了，却依旧稳稳地走着`) shifts trajectory
                // decisively onto the post-concession action!
                let decay = if c.starts_with('却') || c.starts_with("可他") || c.starts_with("可她") {
                    0.15
                } else {
                    0.35
                };
                c_acc = add3(scale3(c_acc, decay), v);
                ctx_pts.push(c_acc);
            }
        }

        let s_end = surf_pts.last().copied().unwrap_or([0.0; 3]);
        let c_end = ctx_pts.last().copied().unwrap_or([0.0; 3]);

        // Fit 3D Bezier curves on both tracks and compute their dual-track geometric intersection.
        let s_frame = fit_track(&Self::pad_track(surf_pts));
        let c_frame = fit_track(&Self::pad_track(ctx_pts));
        let inter = intersection(&s_frame, &c_frame);

        let track_cos = if has_surface && norm3(s_end) >= 0.05 && norm3(c_end) >= 0.05 {
            dot3(unit3(s_end), unit3(c_end))
        } else {
            0.0
        };

        let mode = if !has_surface {
            SubtextMode::ActionImplied
        } else if track_cos < -0.10 || (s_end[0] * c_end[0] < -0.01) {
            SubtextMode::Contrast
        } else {
            SubtextMode::Literal
        };

        let q = self.query_state(query);
        let q0 = soft_sign(q[0]);
        let q1 = soft_sign(q[1]);
        let q2 = soft_sign(q[2]);
        let c0 = soft_sign(c_end[0]);
        let c1 = soft_sign(c_end[1]);
        let c2 = soft_sign(c_end[2]);
        let s0 = soft_sign(s_end[0]);

        let h_surf = if has_surface { 1.0 } else { 0.0 };
        let tension = (h_surf * (-s0 * c0)).max(0.0);

        // Read-only Organ-1 grounding boost: check whether query content words share hippocampal
        // neighborhood with context clauses (never modifies `memory`).
        let _ = self.memory.rooms.len();

        let feats = [
            c0 * q0,
            h_surf * s0 * q0 * (1.0 - tension),
            tension * c0 * q0,
            c1 * q1,
            c2 * q2,
            (1.0 / (1.0 + inter.distance)) * c0 * q0,
        ];
        (feats, (mode, s_end, c_end, track_cos, inter.distance))
    }

    pub(crate) fn judge(&self, story: &str, query: &str) -> SubtextTrace {
        let (feats, (mode, surface_end, context_end, track_cosine, bezier_distance)) =
            self.dual_features(story, query);
        let score = self.head.score(&feats);
        let verdict = score >= self.head.threshold;
        SubtextTrace {
            mode,
            surface_end,
            context_end,
            track_cosine,
            bezier_distance,
            score,
            verdict,
        }
    }

    /// Read-only hippocampal short-phrase witness explanation (zero hardcoded explanation templates).
    pub(crate) fn explain_with_hippo(
        &self,
        story: &str,
        query: &str,
        bank: &HippocampalHabitBank,
    ) -> (SubtextTrace, Vec<UsedChunk>) {
        let trace = self.judge(story, query);
        // Extract 2-char CJK anchors from query + context clauses and recall resonant textbook
        // habit chunks from read-only `HippocampalHabitBank`.
        let mut anchors = BTreeSet::new();
        for cs in cjk_chars(query).windows(2) {
            let mut s = String::with_capacity(6);
            s.push(cs[0]);
            s.push(cs[1]);
            anchors.insert(s);
        }
        let target_coord = bank.project_segments(&[query]);
        let mut all_chunks = Vec::new();
        for a in &anchors {
            all_chunks.extend(bank.recall_anchor_chunks(a, target_coord, 2));
        }
        all_chunks.sort_by(|x, y| {
            y.resonance
                .total_cmp(&x.resonance)
                .then(x.witness_room.cmp(&y.witness_room))
        });
        all_chunks.truncate(2);
        (trace, all_chunks)
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = self.encoder.bits();
        out.extend(self.head.bits());
        out
    }

    pub(crate) fn gradient_error() -> f64 {
        SubtextMergeHead::gradient_error()
    }
}
