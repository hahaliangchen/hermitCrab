//! Organ 3: Trainable Standalone「感」Matrix Organ + O(6) Geometric Logic + Homeostatic Plasticity Gate.
//! ONLY 14 biological single-char origins (喜痛急静胜败进退开合升降先后) + {"不","没"} + {"但是"}.

use crate::math3d::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

const NEG_DIAG: [f64; 6] = [-1.0, 1.0, -1.0, -1.0, -1.0, -1.0]; // Exact involution N^2 = I_6!

#[derive(Clone, Debug)]
pub struct SensorySignal {
    pub emo_3d: [f64; 3],
    pub space_3d: [f64; 3],
    pub time_1d: f64,
    pub intensity: f64,
    pub surprise: f64,
    pub plasticity: f64,
    pub should_sculpt: bool,
    pub mood_label: &'static str,
}

#[derive(Serialize, Deserialize)]
pub struct DynamicSensoryOrgan {
    pub word_emo: FxHashMap<String, [f64; 3]>,
    pub word_space: FxHashMap<String, [f64; 3]>,
    pub word_time: FxHashMap<String, f64>,
    pub word_hits: FxHashMap<String, u32>,
    pub w_sense: [[f64; 6]; 6],
    pub w_trans: [[f64; 12]; 6],
    pub b_trans: [f64; 6],
    pub w_contra: [[f64; 12]; 6],
    pub b_contra: [f64; 6],
    pub w_gate: [f64; 3],
    pub target_plasticity_rate: f64,
    pub ema_sculpt_rate: f64,
    pub ema_surprise: f64,
    pub stream_updates: u64,
    pub matrix_updates: u64,
    pub early_surprise_sum: f64,
    pub early_surprise_cnt: u64,
    pub late_surprise_ema: f64,
}

#[inline]
fn innate_emo(ch: char) -> Option<[f64; 3]> {
    match ch {
        '喜' => Some([1.0, 0.3, 0.2]),
        '痛' => Some([-1.0, 0.3, -0.3]),
        '急' => Some([0.0, 1.0, 0.0]),
        '静' => Some([0.1, -1.0, 0.1]),
        '胜' => Some([0.6, 0.4, 1.0]),
        '败' => Some([-0.6, 0.2, -1.0]),
        _ => None,
    }
}

#[inline]
fn innate_space(ch: char) -> Option<[f64; 3]> {
    match ch {
        '进' => Some([1.0, 0.0, 0.0]),
        '退' => Some([-1.0, 0.0, 0.0]),
        '开' => Some([0.0, 1.0, 0.0]),
        '合' => Some([0.0, -1.0, 0.0]),
        '升' => Some([0.0, 0.0, 1.0]),
        '降' => Some([0.0, 0.0, -1.0]),
        _ => None,
    }
}

#[inline]
fn innate_time(ch: char) -> Option<f64> {
    match ch {
        '先' => Some(-1.0),
        '后' => Some(1.0),
        _ => None,
    }
}

#[inline]
pub fn negate6(v: [f64; 6]) -> [f64; 6] {
    [
        v[0] * NEG_DIAG[0],
        v[1] * NEG_DIAG[1],
        v[2] * NEG_DIAG[2],
        v[3] * NEG_DIAG[3],
        v[4] * NEG_DIAG[4],
        v[5] * NEG_DIAG[5],
    ]
}

fn norm_weighted_mean3(vecs: &[[f64; 3]]) -> [f64; 3] {
    if vecs.is_empty() {
        return [0.0; 3];
    }
    if vecs.len() == 1 {
        return vecs[0];
    }
    let mut acc = [0.0; 3];
    let mut wsum = 0.0;
    for &v in vecs {
        let w = dot3(v, v) + 1e-4;
        acc[0] += v[0] * w;
        acc[1] += v[1] * w;
        acc[2] += v[2] * w;
        wsum += w;
    }
    [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
}

fn norm_weighted_mean6(vecs: &[[f64; 6]]) -> [f64; 6] {
    if vecs.is_empty() {
        return [0.0; 6];
    }
    let mut acc = [0.0; 6];
    let mut wsum = 0.0;
    for &v in vecs {
        let w = dot6(v, v) + 1e-4;
        for i in 0..6 {
            acc[i] += v[i] * w;
        }
        wsum += w;
    }
    for i in 0..6 {
        acc[i] /= wsum;
    }
    acc
}

impl DynamicSensoryOrgan {
    pub fn new(target_plasticity_rate: f64, seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let mut w_sense = [[0.0; 6]; 6];
        let mut w_trans = [[0.0; 12]; 6];
        let mut w_contra = [[0.0; 12]; 6];
        for i in 0..6 {
            for j in 0..6 {
                w_sense[i][j] = (if i == j { 1.0 } else { 0.0 }) + 0.01 * rng.next_normal();
                w_trans[i][j] = (if i == j { 0.35 } else { 0.0 }) + 0.02 * rng.next_normal();
                w_trans[i][j + 6] = (if i == j { 0.55 } else { 0.0 }) + 0.02 * rng.next_normal();
                w_contra[i][j] = (if i == j { 0.20 } else { 0.0 }) + 0.02 * rng.next_normal();
                w_contra[i][j + 6] = (if i == j { 0.65 } else { 0.0 }) + 0.02 * rng.next_normal();
            }
        }
        Self {
            word_emo: FxHashMap::default(),
            word_space: FxHashMap::default(),
            word_time: FxHashMap::default(),
            word_hits: FxHashMap::default(),
            w_sense,
            w_trans,
            b_trans: [0.0; 6],
            w_contra,
            b_contra: [0.0; 6],
            w_gate: [2.2, 2.8, -1.5],
            target_plasticity_rate,
            ema_sculpt_rate: target_plasticity_rate,
            ema_surprise: 0.0,
            stream_updates: 0,
            matrix_updates: 0,
            early_surprise_sum: 0.0,
            early_surprise_cnt: 0,
            late_surprise_ema: 0.0,
        }
    }

    fn lookup_emo(&self, tok: &str) -> Option<[f64; 3]> {
        if let Some(&v) = self.word_emo.get(tok) {
            return Some(v);
        }
        let mut acc = [0.0; 3];
        let mut cnt = 0;
        for ch in tok.chars() {
            if let Some(v) = innate_emo(ch) {
                acc[0] += v[0];
                acc[1] += v[1];
                acc[2] += v[2];
                cnt += 1;
            }
        }
        if cnt > 0 {
            let f = cnt as f64;
            Some([acc[0] / f, acc[1] / f, acc[2] / f])
        } else {
            None
        }
    }

    fn lookup_space(&self, tok: &str) -> Option<[f64; 3]> {
        if let Some(&v) = self.word_space.get(tok) {
            return Some(v);
        }
        let mut acc = [0.0; 3];
        let mut cnt = 0;
        for ch in tok.chars() {
            if let Some(v) = innate_space(ch) {
                acc[0] += v[0];
                acc[1] += v[1];
                acc[2] += v[2];
                cnt += 1;
            }
        }
        if cnt > 0 {
            let f = cnt as f64;
            Some([acc[0] / f, acc[1] / f, acc[2] / f])
        } else {
            None
        }
    }

    fn apply_w_sense(&self, raw: [f64; 6]) -> [f64; 6] {
        if norm6(raw) < 1e-8 {
            return raw;
        }
        let mut out = [0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                s += self.w_sense[i][j] * raw[j];
            }
            out[i] = s.tanh();
        }
        out
    }

    fn update_word_6d(&mut self, tok: &str, target: [f64; 6], lr_scale: f64) {
        if tok.chars().count() < 2 {
            return;
        }
        let cnt = *self.word_hits.get(tok).unwrap_or(&0);
        let eta = lr_scale / (1.0 + 0.12 * (cnt as f64)).sqrt();

        let te = [target[0].clamp(-1.0, 1.0), target[1].clamp(-1.0, 1.0), target[2].clamp(-1.0, 1.0)];
        if norm3(te) > 0.05 {
            let updated = if let Some(&prev) = self.word_emo.get(tok) {
                [
                    ((1.0 - eta) * prev[0] + eta * te[0]).clamp(-1.0, 1.0),
                    ((1.0 - eta) * prev[1] + eta * te[1]).clamp(-1.0, 1.0),
                    ((1.0 - eta) * prev[2] + eta * te[2]).clamp(-1.0, 1.0),
                ]
            } else {
                [te[0] * 0.55, te[1] * 0.55, te[2] * 0.55]
            };
            self.word_emo.insert(tok.to_string(), updated);
        }

        let ts = [target[3].clamp(-1.0, 1.0), target[4].clamp(-1.0, 1.0), target[5].clamp(-1.0, 1.0)];
        if norm3(ts) > 0.05 {
            let updated = if let Some(&prev) = self.word_space.get(tok) {
                [
                    ((1.0 - eta) * prev[0] + eta * ts[0]).clamp(-1.0, 1.0),
                    ((1.0 - eta) * prev[1] + eta * ts[1]).clamp(-1.0, 1.0),
                    ((1.0 - eta) * prev[2] + eta * ts[2]).clamp(-1.0, 1.0),
                ]
            } else {
                [ts[0] * 0.55, ts[1] * 0.55, ts[2] * 0.55]
            };
            self.word_space.insert(tok.to_string(), updated);
        }
        self.word_hits.insert(tok.to_string(), cnt + 1);
    }

    fn clause_raw_6d(&self, clause: &str, toks: &[String]) -> ([f64; 6], bool) {
        // Odd count of innate negation origins {"不","没"} applies exact O(6) involution N (N^2 = I)!
        let neg_cnt = clause.chars().filter(|&c| c == '不' || c == '没').count();
        let is_neg = (neg_cnt % 2) == 1;

        let mut emos = Vec::with_capacity(toks.len() + 2);
        let mut sps = Vec::with_capacity(toks.len() + 2);
        for t in toks {
            if let Some(e) = self.lookup_emo(t) {
                emos.push(e);
            }
            if let Some(s) = self.lookup_space(t) {
                sps.push(s);
            }
        }
        for ch in clause.chars() {
            if let Some(e) = innate_emo(ch) {
                emos.push(e);
            }
            if let Some(s) = innate_space(ch) {
                sps.push(s);
            }
        }
        let e = norm_weighted_mean3(&emos);
        let s = norm_weighted_mean3(&sps);
        let raw = [e[0], e[1], e[2], s[0], s[1], s[2]];
        (if is_neg { negate6(raw) } else { raw }, is_neg)
    }

    /// Full online trainable step (TD outcome backprop + contrastive pivot + W_trans/W_contra + w_gate!).
    /// Returns (SensorySignal, mapped 6D clause trajectory on R^6 for System-2 Spherical Bézier Law Bank).
    pub fn train_step_clauses(&mut self, clauses: &[(&str, Vec<String>)]) -> (SensorySignal, Vec<[f64; 6]>) {
        if clauses.is_empty() {
            return (
                SensorySignal {
                    emo_3d: [0.0; 3],
                    space_3d: [0.0; 3],
                    time_1d: 0.0,
                    intensity: 0.0,
                    surprise: 0.0,
                    plasticity: 0.0,
                    should_sculpt: false,
                    mood_label: "平和自然",
                },
                Vec::new(),
            );
        }

        let mut raw_vecs = Vec::with_capacity(clauses.len());
        let mut mapped_vecs = Vec::with_capacity(clauses.len());
        let mut neg_flags = Vec::with_capacity(clauses.len());
        for (c, ts) in clauses {
            let (rv, is_n) = self.clause_raw_6d(c, ts);
            raw_vecs.push(rv);
            mapped_vecs.push(self.apply_w_sense(rv));
            neg_flags.push(is_n);
        }

        let lr_word = 0.18;
        let lr_mat = 0.035;
        let td_gamma = 0.72;

        // Pathway A + B: Logic-aware TD backprop & Contrastive Pivot ("但是")
        for i in 0..clauses.len() {
            let vi = mapped_vecs[i];
            let ni = norm6(vi);
            if ni > 0.12 {
                let adj = if neg_flags[i] { negate6(vi) } else { vi };
                for t in &clauses[i].1 {
                    self.update_word_6d(t, adj, lr_word * 0.50);
                }
            }
            if i + 1 < clauses.len() {
                let vj = mapped_vecs[i + 1];
                let nj = norm6(vj);
                let is_contrast = clauses[i + 1].0.contains("但是");
                if is_contrast {
                    if nj > 0.14 {
                        let opp = negate6(vj);
                        let adj = if neg_flags[i] { negate6(opp) } else { opp };
                        let sc = [adj[0] * 0.75, adj[1] * 0.75, adj[2] * 0.75, adj[3] * 0.75, adj[4] * 0.75, adj[5] * 0.75];
                        for t in &clauses[i].1 {
                            self.update_word_6d(t, sc, lr_word * 0.80);
                        }
                    }
                } else if nj > 0.14 {
                    let td = [vj[0] * td_gamma, vj[1] * td_gamma, vj[2] * td_gamma, vj[3] * td_gamma, vj[4] * td_gamma, vj[5] * td_gamma];
                    let adj = if neg_flags[i] { negate6(td) } else { td };
                    for t in &clauses[i].1 {
                        self.update_word_6d(t, adj, lr_word * 0.75);
                    }
                }
            }
        }

        // Pathway C: Forward W_trans (Modus Ponens) + Backward W_contra (Modus Tollens)
        let n_c = clauses.len();
        let (s0, s1, s2) = if n_c >= 3 {
            (mapped_vecs[0], norm_weighted_mean6(&mapped_vecs[1..n_c - 1]), mapped_vecs[n_c - 1])
        } else if n_c == 2 {
            (mapped_vecs[0], mapped_vecs[0], mapped_vecs[1])
        } else {
            (mapped_vecs[0], mapped_vecs[0], mapped_vecs[0])
        };

        let mut x12 = [0.0; 12];
        x12[0..6].copy_from_slice(&s0);
        x12[6..12].copy_from_slice(&s1);

        let mut pred_end = [0.0; 6];
        for i in 0..6 {
            let mut z = self.b_trans[i];
            for j in 0..12 {
                z += self.w_trans[i][j] * x12[j];
            }
            pred_end[i] = z.tanh();
        }
        let mut delta = [0.0; 6];
        for i in 0..6 {
            delta[i] = s2[i] - pred_end[i];
        }

        let s2_norm = norm6(s2);
        let x_norm = x12.iter().map(|v| v * v).sum::<f64>().sqrt();
        let surprise = if n_c >= 2 && s2_norm > 0.10 { norm6(delta) } else { 0.0 };

        if n_c >= 2 && s2_norm > 0.10 && x_norm > 0.08 {
            let mut dz = [0.0; 6];
            for i in 0..6 {
                dz[i] = delta[i] * (1.0 - pred_end[i] * pred_end[i]);
                self.b_trans[i] = (self.b_trans[i] + lr_mat * 0.5 * dz[i]).clamp(-1.0, 1.0);
                for j in 0..12 {
                    self.w_trans[i][j] = (self.w_trans[i][j] + lr_mat * dz[i] * x12[j]).clamp(-2.5, 2.5);
                }
            }
            // Contrapositive Dual W_contra: (s0, N(s2)) -> N(s1)
            if norm6(s1) > 0.10 {
                let not_s2 = negate6(s2);
                let not_s1 = negate6(s1);
                let mut xc12 = [0.0; 12];
                xc12[0..6].copy_from_slice(&s0);
                xc12[6..12].copy_from_slice(&not_s2);
                for i in 0..6 {
                    let mut zc = self.b_contra[i];
                    for j in 0..12 {
                        zc += self.w_contra[i][j] * xc12[j];
                    }
                    let pc = zc.tanh();
                    let dc = (not_s1[i] - pc) * (1.0 - pc * pc);
                    self.b_contra[i] = (self.b_contra[i] + lr_mat * 0.5 * dc).clamp(-1.0, 1.0);
                    for j in 0..12 {
                        self.w_contra[i][j] = (self.w_contra[i][j] + lr_mat * dc * xc12[j]).clamp(-2.5, 2.5);
                    }
                }
            }
            // Gentle W_sense coupling update
            let raw_end = raw_vecs[n_c - 1];
            if norm6(raw_end) > 0.10 {
                for i in 0..6 {
                    for j in 0..6 {
                        let eye = if i == j { 1.0 } else { 0.0 };
                        self.w_sense[i][j] = (self.w_sense[i][j]
                            + (lr_mat * 0.25) * dz[i] * raw_end[j]
                            - 0.002 * (self.w_sense[i][j] - eye))
                            .clamp(-2.0, 2.0);
                    }
                }
            }
            self.matrix_updates += 1;
            if self.early_surprise_cnt < 500 {
                self.early_surprise_sum += surprise;
                self.early_surprise_cnt += 1;
            }
            self.ema_surprise = if self.matrix_updates == 1 {
                surprise
            } else {
                0.96 * self.ema_surprise + 0.04 * surprise
            };
            self.late_surprise_ema = if self.matrix_updates == 1 {
                surprise
            } else {
                0.995 * self.late_surprise_ema + 0.005 * surprise
            };
        }

        // Aggregate document 6D sense + fire homeostatic plasticity gate!
        let doc6 = norm_weighted_mean6(&mapped_vecs);
        let emo = [doc6[0], doc6[1], doc6[2]];
        let space = [doc6[3], doc6[4], doc6[5]];
        let mut t_sum = 0.0;
        let mut t_w = 0.0;
        for (c, _) in clauses {
            for ch in c.chars() {
                if let Some(tv) = innate_time(ch) {
                    let w = tv.abs() + 1e-3;
                    t_sum += tv * w;
                    t_w += w;
                }
            }
        }
        let time_1d = if t_w > 0.0 { t_sum / t_w } else { 0.0 };

        let mag = norm3(emo) + 0.4 * norm3(space);
        let peak_mag = mapped_vecs.iter().map(|v| norm6(*v)).fold(0.0f64, f64::max);
        let intensity = 0.55 * peak_mag + 0.45 * mag;
        let logit = (self.w_gate[0] * intensity + self.w_gate[1] * surprise + self.w_gate[2]).clamp(-15.0, 15.0);
        let plasticity = 1.0 / (1.0 + (-logit).exp());
        let should_sculpt = plasticity >= 0.50;

        self.ema_sculpt_rate = 0.97 * self.ema_sculpt_rate + 0.03 * (if should_sculpt { 1.0 } else { 0.0 });
        self.w_gate[2] = (self.w_gate[2] + 0.08 * (self.target_plasticity_rate - self.ema_sculpt_rate)).clamp(-6.0, 2.0);
        self.stream_updates += 1;

        let mood_label = Self::mood_label(emo, mag);
        (
            SensorySignal {
                emo_3d: emo,
                space_3d: space,
                time_1d,
                intensity,
                surprise,
                plasticity,
                should_sculpt,
                mood_label,
            },
            mapped_vecs,
        )
    }

    /// Read-only sensory evaluation for queries (does NOT mutate trainable matrices).
    pub fn sense_clauses_readonly(&self, clauses: &[(&str, Vec<String>)]) -> (SensorySignal, Vec<[f64; 6]>) {
        if clauses.is_empty() {
            return (
                SensorySignal {
                    emo_3d: [0.0; 3],
                    space_3d: [0.0; 3],
                    time_1d: 0.0,
                    intensity: 0.0,
                    surprise: 0.0,
                    plasticity: 0.0,
                    should_sculpt: false,
                    mood_label: "平和自然",
                },
                Vec::new(),
            );
        }
        let mut mapped_vecs = Vec::with_capacity(clauses.len());
        for (c, ts) in clauses {
            let (rv, _) = self.clause_raw_6d(c, ts);
            mapped_vecs.push(self.apply_w_sense(rv));
        }
        let doc6 = norm_weighted_mean6(&mapped_vecs);
        let emo = [doc6[0], doc6[1], doc6[2]];
        let space = [doc6[3], doc6[4], doc6[5]];
        let mut t_sum = 0.0;
        let mut t_w = 0.0;
        for (c, _) in clauses {
            for ch in c.chars() {
                if let Some(tv) = innate_time(ch) {
                    let w = tv.abs() + 1e-3;
                    t_sum += tv * w;
                    t_w += w;
                }
            }
        }
        let time_1d = if t_w > 0.0 { t_sum / t_w } else { 0.0 };
        let mag = norm3(emo) + 0.4 * norm3(space);
        let peak_mag = mapped_vecs.iter().map(|v| norm6(*v)).fold(0.0f64, f64::max);
        let intensity = 0.55 * peak_mag + 0.45 * mag;
        (
            SensorySignal {
                emo_3d: emo,
                space_3d: space,
                time_1d,
                intensity,
                surprise: 0.0,
                plasticity: 0.0,
                should_sculpt: false,
                mood_label: Self::mood_label(emo, mag),
            },
            mapped_vecs,
        )
    }

    /// Predict expected outcome 6D vector via learned W_trans(s0, s1).
    pub fn predict_outcome(&self, s0: [f64; 6], s1: [f64; 6]) -> [f64; 6] {
        let mut x12 = [0.0; 12];
        x12[0..6].copy_from_slice(&s0);
        x12[6..12].copy_from_slice(&s1);
        let mut out = [0.0; 6];
        for i in 0..6 {
            let mut z = self.b_trans[i];
            for j in 0..12 {
                z += self.w_trans[i][j] * x12[j];
            }
            out[i] = z.tanh();
        }
        out
    }

    pub fn mood_label(emo: [f64; 3], mag: f64) -> &'static str {
        let (v, a, d) = (emo[0], emo[1], emo[2]);
        if mag < 0.12 {
            "平和自然"
        } else if v >= 0.25 && a >= 0.25 {
            "昂扬明快"
        } else if v >= 0.20 {
            "温和舒朗"
        } else if v <= -0.25 && a >= 0.25 && d >= 0.15 {
            "剑拔弩张"
        } else if v <= -0.25 && d <= -0.15 {
            "低沉紧迫"
        } else if v <= -0.20 {
            "沉郁叹惋"
        } else if a >= 0.30 {
            "紧凑急切"
        } else {
            "平稳叙事"
        }
    }
}
