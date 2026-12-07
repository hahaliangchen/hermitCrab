//! System 2: Pure-Rust Spherical Bézier Rotating-Rod Reasoner + Variable-Order Elastic Frame Bank.
//! Implements the exact user-inspired law-crystallization physics on S^5:
//!   - "能不动就不动" (Dead-Zone Immunity): if curve deviation E <= dead_zone, frame does NOT move!
//!   - "兜不住才动" (Elastic Pull): only when E > dead_zone does the frame budge, with mass inertia 1/(1 + beta*support).
//!   - "框架数量可变" (Variable Frame Count): frames spawn dynamically with K in [3, 6] control poles.
//!   - "几乎不动 = 最顶层客观定律出现" (Law Crystallization): high support + near-zero ema_disp!

use crate::math3d::{dot6, norm6, unit6};
use serde::{Deserialize, Serialize};

/// Exact geodesic Slerp on the unit 6D hypersphere S^5.
#[inline]
pub fn slerp6(u_in: [f64; 6], v_in: [f64; 6], t: f64) -> [f64; 6] {
    let u = unit6(u_in);
    let v = unit6(v_in);
    if norm6(u) < 1e-10 {
        return v;
    }
    if norm6(v) < 1e-10 {
        return u;
    }
    let d = dot6(u, v).clamp(-1.0, 1.0);
    if d > 0.9995 {
        let mut out = [0.0; 6];
        for i in 0..6 {
            out[i] = (1.0 - t) * u[i] + t * v[i];
        }
        return unit6(out);
    }
    if d < -0.9995 {
        // Near-antipodal: pick stable orthogonal detent
        let mut perp = [0.0; 6];
        let mut min_i = 0usize;
        for i in 1..6 {
            if u[i].abs() < u[min_i].abs() {
                min_i = i;
            }
        }
        perp[min_i] = 1.0;
        let proj = dot6(perp, u);
        for i in 0..6 {
            perp[i] -= proj * u[i];
        }
        let p = unit6(perp);
        let theta = std::f64::consts::PI * t;
        let (c, s) = (theta.cos(), theta.sin());
        let mut out = [0.0; 6];
        for i in 0..6 {
            out[i] = c * u[i] + s * p[i];
        }
        return unit6(out);
    }
    let omega = d.acos();
    let sin_o = omega.sin();
    let w0 = ((1.0 - t) * omega).sin() / sin_o;
    let w1 = (t * omega).sin() / sin_o;
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = w0 * u[i] + w1 * v[i];
    }
    unit6(out)
}

/// De Casteljau rotating-rod evaluation on S^5 for variable-order control poles (K in 2..=6).
pub fn eval_spherical_bezier(poles: &[[f64; 6]], t: f64) -> [f64; 6] {
    let k = poles.len();
    if k == 0 {
        return [0.0; 6];
    }
    if k == 1 {
        return unit6(poles[0]);
    }
    let mut pts: [[f64; 6]; 6] = [[0.0; 6]; 6];
    let n = k.min(6);
    for i in 0..n {
        pts[i] = unit6(poles[i]);
    }
    for level in (1..n).rev() {
        for i in 0..level {
            pts[i] = slerp6(pts[i], pts[i + 1], t);
        }
    }
    pts[0]
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ElasticLawFrame {
    pub frame_id: u32,
    pub poles: Vec<[f64; 6]>, // Variable K in [3, 6]
    pub support: u64,
    pub ema_disp: f64,
    pub total_updates: u64,
    pub sample_title: String,
    pub anchor_tokens: Vec<String>,
}

impl ElasticLawFrame {
    /// Fast 3-pole cosine proxy for O(1) candidate frame screening before exact Slerp De Casteljau!
    #[inline]
    pub fn quick_proxy_sim(&self, traj: &[[f64; 6]]) -> f64 {
        let k = self.poles.len();
        let m = traj.len();
        if k == 0 || m == 0 {
            return -1.0;
        }
        let s0 = dot6(self.poles[0], traj[0]);
        let sm = dot6(self.poles[k / 2], traj[m / 2]);
        let s1 = dot6(self.poles[k - 1], traj[m - 1]);
        (s0 + sm + s1) * (1.0 / 3.0)
    }

    /// Mean geodesic deviation (1 - cos) between an observed trajectory and this frame's Bézier curve.
    pub fn trajectory_deviation(&self, traj: &[[f64; 6]]) -> f64 {
        let m = traj.len();
        if m == 0 {
            return 1.0;
        }
        let mut err_sum = 0.0;
        for (idx, &pt) in traj.iter().enumerate() {
            let t = if m == 1 {
                0.5
            } else {
                (idx as f64) / ((m - 1) as f64)
            };
            let curve_pt = eval_spherical_bezier(&self.poles, t);
            let cos_sim = dot6(curve_pt, unit6(pt)).clamp(-1.0, 1.0);
            err_sum += 1.0 - cos_sim; // in [0, 2]
        }
        err_sum / (m as f64)
    }

    pub fn is_crystallized(&self) -> bool {
        self.support >= 50 && self.ema_disp < 0.002
    }
}

#[derive(Serialize, Deserialize)]
pub struct ElasticBezierFrameBank {
    pub frames: Vec<ElasticLawFrame>,
    pub max_frames: usize,
    pub dead_zone: f64,
    pub split_threshold: f64,
    pub base_lr: f64,
    pub inertia_beta: f64,
    pub total_trajectories: u64,
    pub dead_zone_untouched: u64,
    pub elastic_nudges: u64,
    pub frames_spawned: u64,
}

impl ElasticBezierFrameBank {
    pub fn new(max_frames: usize) -> Self {
        Self {
            frames: Vec::with_capacity(max_frames.min(512)),
            max_frames,
            dead_zone: 0.22,
            split_threshold: 0.52,
            base_lr: 0.14,
            inertia_beta: 0.08,
            total_trajectories: 0,
            dead_zone_untouched: 0,
            elastic_nudges: 0,
            frames_spawned: 0,
        }
    }

    /// Fit an observed multi-clause S^5 trajectory through the variable-order elastic frame bank.
    /// Returns (best_frame_id, deviation, action_code: 0=dead_zone, 1=elastic_nudge, 2=spawned).
    pub fn observe_trajectory(
        &mut self,
        raw_traj: &[[f64; 6]],
        title: &str,
        tokens: &[String],
    ) -> Option<(u32, f64, u8)> {
        // Filter out zero/flat points; need >= 3 active points to form a genuine curve
        let mut traj: Vec<[f64; 6]> = Vec::with_capacity(raw_traj.len());
        for &p in raw_traj {
            if norm6(p) > 0.12 {
                traj.push(unit6(p));
            }
        }
        if traj.len() < 3 {
            return None;
        }
        self.total_trajectories += 1;

        // Fast 3-pole screening -> evaluate exact Slerp De Casteljau only on top-8 candidate frames!
        let mut best_idx: Option<usize> = None;
        let mut best_err = f64::INFINITY;
        if self.frames.len() <= 10 {
            for (idx, fr) in self.frames.iter().enumerate() {
                let e = fr.trajectory_deviation(&traj);
                if e < best_err {
                    best_err = e;
                    best_idx = Some(idx);
                }
            }
        } else {
            let mut top8: [(f64, usize); 8] = [(-2.0, 0); 8];
            let mut n_top = 0usize;
            for (idx, fr) in self.frames.iter().enumerate() {
                let p = fr.quick_proxy_sim(&traj);
                if n_top < 8 {
                    top8[n_top] = (p, idx);
                    n_top += 1;
                } else {
                    let mut min_pos = 0;
                    for j in 1..8 {
                        if top8[j].0 < top8[min_pos].0 {
                            min_pos = j;
                        }
                    }
                    if p > top8[min_pos].0 {
                        top8[min_pos] = (p, idx);
                    }
                }
            }
            for &(_, idx) in &top8[..n_top] {
                let e = self.frames[idx].trajectory_deviation(&traj);
                if e < best_err {
                    best_err = e;
                    best_idx = Some(idx);
                }
            }
        }

        // Case 1: Dead Zone ("能不动就不动") — curve covers trajectory cleanly, ZERO weight mutation!
        if let Some(idx) = best_idx {
            if best_err <= self.dead_zone {
                let fr = &mut self.frames[idx];
                fr.support += 1;
                fr.ema_disp *= 0.96; // 0 displacement decays ema_disp toward 0!
                self.dead_zone_untouched += 1;
                return Some((fr.frame_id, best_err, 0));
            }
            // Case 2: Elastic Pull ("兜不住才动") OR Bank Full -> nudge frame with mass inertia!
            if best_err <= self.split_threshold || self.frames.len() >= self.max_frames {
                let fr = &mut self.frames[idx];
                let alpha = self.base_lr / (1.0 + self.inertia_beta * (fr.support as f64));
                let k = fr.poles.len();
                let m = traj.len();
                let mut disp_acc = 0.0;
                for p_idx in 0..k {
                    let frac = (p_idx as f64) / ((k - 1).max(1) as f64);
                    let t_idx = ((frac * ((m - 1) as f64)).round() as usize).min(m - 1);
                    let old_p = fr.poles[p_idx];
                    let new_p = slerp6(old_p, traj[t_idx], alpha);
                    let d = (1.0 - dot6(old_p, new_p).clamp(-1.0, 1.0)).max(0.0).sqrt();
                    disp_acc += d;
                    fr.poles[p_idx] = new_p;
                }
                let mean_disp = disp_acc / (k as f64);
                fr.support += 1;
                fr.total_updates += 1;
                fr.ema_disp = 0.92 * fr.ema_disp + 0.08 * mean_disp;
                self.elastic_nudges += 1;
                return Some((fr.frame_id, best_err, 1));
            }
        }

        // Case 3: Spawn brand-new variable-order frame (K in [3, 6] matched to trajectory complexity!)
        let k = traj.len().clamp(3, 6);
        let mut poles = Vec::with_capacity(k);
        let m = traj.len();
        for p_idx in 0..k {
            let frac = (p_idx as f64) / ((k - 1) as f64);
            let t_idx = ((frac * ((m - 1) as f64)).round() as usize).min(m - 1);
            poles.push(traj[t_idx]);
        }
        let fid = self.frames.len() as u32;
        self.frames.push(ElasticLawFrame {
            frame_id: fid,
            poles,
            support: 1,
            ema_disp: 0.10,
            total_updates: 0,
            sample_title: title.chars().take(40).collect(),
            anchor_tokens: tokens.iter().take(5).cloned().collect(),
        });
        self.frames_spawned += 1;
        Some((fid, 0.0, 2))
    }

    /// Score a candidate trajectory against the entire crystallized law bank (lower deviation = higher law coherence!).
    pub fn best_law_coherence(&self, raw_traj: &[[f64; 6]]) -> (f64, u32) {
        let mut traj: Vec<[f64; 6]> = Vec::with_capacity(raw_traj.len());
        for &p in raw_traj {
            if norm6(p) > 0.10 {
                traj.push(unit6(p));
            }
        }
        if traj.len() < 2 || self.frames.is_empty() {
            return (0.0, 0);
        }
        let mut best_score = -1e9f64;
        let mut best_fid = 0u32;
        let mut top12: [(f64, usize); 12] = [(-2.0, 0); 12];
        let mut n_top = 0usize;
        for (idx, fr) in self.frames.iter().enumerate() {
            let p = fr.quick_proxy_sim(&traj);
            if n_top < 12 {
                top12[n_top] = (p, idx);
                n_top += 1;
            } else {
                let mut min_pos = 0;
                for j in 1..12 {
                    if top12[j].0 < top12[min_pos].0 {
                        min_pos = j;
                    }
                }
                if p > top12[min_pos].0 {
                    top12[min_pos] = (p, idx);
                }
            }
        }
        for &(_, idx) in &top12[..n_top] {
            let fr = &self.frames[idx];
            let dev = fr.trajectory_deviation(&traj);
            let mass_bonus = ((fr.support as f64).ln_1p() * 0.015).min(0.08);
            let sc = (1.0 - dev) + mass_bonus;
            if sc > best_score {
                best_score = sc;
                best_fid = fr.frame_id;
            }
        }
        (best_score, best_fid)
    }

    pub fn crystallized_count(&self) -> usize {
        self.frames.iter().filter(|f| f.is_crystallized()).count()
    }

    pub fn dead_zone_rate(&self) -> f64 {
        if self.total_trajectories == 0 {
            0.0
        } else {
            (self.dead_zone_untouched as f64) / (self.total_trajectories as f64)
        }
    }

    pub fn top_crystallized(&self, top_n: usize) -> Vec<&ElasticLawFrame> {
        let mut v: Vec<&ElasticLawFrame> = self.frames.iter().collect();
        v.sort_by(|a, b| b.support.cmp(&a.support));
        v.truncate(top_n);
        v
    }
}
