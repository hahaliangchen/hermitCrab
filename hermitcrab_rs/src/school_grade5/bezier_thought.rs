//! Append-only 3D trajectory rooms. Endpoints are fixed constraints during fitting.
use crate::math3d::dot3;
use crate::school_grade1::{add3, scale3, sub3};

pub(super) type Point = [f64; 3];
const FIT: f64 = 0.055;
const COMPATIBLE: f64 = 0.19;

fn weights(degree: usize, t: f64) -> Vec<f64> {
    let mut b = vec![1.; degree + 1];
    for n in 1..=degree {
        b[n] = b[n - 1] * t;
        for j in (1..n).rev() {
            b[j] = b[j] * (1. - t) + b[j - 1] * t;
        }
        b[0] *= 1. - t;
    }
    b
}

fn at(q: &[Point], b: &[f64]) -> Point {
    q.iter()
        .zip(b)
        .fold([0.; 3], |sum, (&p, &w)| add3(sum, scale3(p, w)))
}

fn loss(q: &[Point], points: &[Point]) -> (f64, Vec<Point>) {
    let mut grad = vec![[0.; 3]; q.len()];
    let mut value = 0.;
    for (i, &p) in points.iter().enumerate() {
        let b = weights(q.len() - 1, i as f64 / (points.len() - 1) as f64);
        let e = sub3(at(q, &b), p);
        value += 0.5 * dot3(e, e) / points.len() as f64;
        for (g, w) in grad.iter_mut().zip(b) {
            *g = add3(*g, scale3(e, w / points.len() as f64));
        }
    }
    (value, grad)
}

#[derive(Debug)]
struct BezierLawFrame {
    class: usize,
    control: Vec<Point>,
    residual: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Trace {
    pub error: f64,
    pub closure: f64,
    pub step: usize,
    pub peak: f64,
}

impl BezierLawFrame {
    fn fit(class: usize, p: &[Point], n: usize) -> Self {
        let a = p[0];
        let z = p[p.len() - 1];
        let mut q = (0..=n)
            .map(|i| add3(a, scale3(sub3(z, a), i as f64 / n as f64)))
            .collect::<Vec<_>>();
        let interior = 1..n;
        for _ in 0..1800 {
            let (_, g) = loss(&q, p);
            if g[interior.clone()].iter().all(|&v| dot3(v, v) < 1e-16) {
                break;
            }
            for i in interior.clone() {
                q[i] = sub3(q[i], scale3(g[i], 2.));
            }
        }
        let residual = (2. * loss(&q, p).0).sqrt();
        Self {
            class,
            control: q,
            residual,
        }
    }

    fn trace(&self, p: &[Point]) -> Trace {
        let last = p.len() - 1;
        let sampled: Vec<_> = (0..=last)
            .map(|i| {
                at(
                    &self.control,
                    &weights(self.control.len() - 1, i as f64 / last as f64),
                )
            })
            .collect();
        let sq = |v| dot3(v, v);
        let delta: Vec<_> = p
            .iter()
            .zip(sampled)
            .map(|(&obs, expected)| sub3(obs, expected))
            .collect();
        let closure = (sq(delta[0]) + sq(delta[last])).sqrt();
        let mut peak = 0.;
        let mut step = 1;
        let mut total = 0.;
        for (i, &e) in delta.iter().enumerate() {
            let offset = sq(e);
            let bend = if i > 0 && i < last {
                sq(sub3(add3(delta[i - 1], delta[i + 1]), scale3(e, 2.)))
            } else {
                0.
            };
            let anomaly = offset + 0.12 * bend;
            total += anomaly;
            if anomaly > peak {
                peak = anomaly;
                step = i + 1;
            }
        }
        Trace {
            error: (total / p.len() as f64).sqrt(),
            closure,
            step,
            peak: peak.sqrt(),
        }
    }
}

#[derive(Default)]
pub(super) struct DynamicBezierChain {
    frames: Vec<BezierLawFrame>,
    pub raised: Vec<(usize, usize)>,
    pub splits: usize,
}

impl DynamicBezierChain {
    pub fn observe(&mut self, class: usize, trajectory: &[Point]) {
        assert!((3..=5).contains(&trajectory.len()));
        assert!(trajectory.iter().flatten().all(|c| c.is_finite()));
        if self.frames.iter().filter(|f| f.class == class).any(|f| {
            let trace = f.trace(trajectory);
            trace.error <= COMPATIBLE && trace.closure <= COMPATIBLE
        }) {
            return;
        }
        if self.frames.iter().any(|f| f.class == class) {
            self.splits += 1;
        }
        let mut n = 2;
        // Publish every rung; a higher-degree frame does not erase its ancestor.
        loop {
            let frame = BezierLawFrame::fit(class, trajectory, n);
            let done = frame.residual <= FIT || n + 1 >= trajectory.len();
            self.frames.push(frame);
            if done {
                break;
            }
            self.raised.push((n, n + 1));
            n += 1;
        }
    }

    pub fn nearest(&self, trajectory: &[Point]) -> Option<(usize, Trace)> {
        if trajectory.len() < 3 || !trajectory.iter().flatten().all(|p| p.is_finite()) {
            return None;
        }
        self.frames
            .iter()
            .map(|f| (f.class, f.trace(trajectory)))
            .min_by(|(_, a), (_, b)| {
                (a.error + 0.25 * a.closure).total_cmp(&(b.error + 0.25 * b.closure))
            })
    }

    pub fn bits(&self) -> Vec<Vec<u64>> {
        self.frames
            .iter()
            .map(|f| {
                std::iter::once(f.class as u64)
                    .chain([f.residual.to_bits()])
                    .chain(f.control.iter().flatten().map(|c| c.to_bits()))
                    .collect()
            })
            .collect()
    }
}

pub(super) fn gradient_error() -> f64 {
    let mut worst = 0.0_f64;
    for n in 2..=4 {
        let q = (0..=n)
            .map(|i| [i as f64 * 0.2, 0.1, -0.2])
            .collect::<Vec<_>>();
        let p = [
            [0.1, 0.3, 0.2],
            [0.5, 0.8, -0.1],
            [0.7, 0.4, 0.6],
            [0.8, 0.1, 0.],
        ];
        let (_, g) = loss(&q, &p);
        for (i, row) in g.iter().enumerate() {
            for (j, &a) in row.iter().enumerate() {
                let (mut plus, mut minus) = (q.clone(), q.clone());
                plus[i][j] += 1e-6;
                minus[i][j] -= 1e-6;
                let d = (loss(&plus, &p).0 - loss(&minus, &p).0) / 2e-6;
                worst = worst.max((a - d).abs());
            }
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_without_rewriting_previous_frames() {
        let mut b = DynamicBezierChain::default();
        let simple = [[0.; 3], [0.5; 3], [1.; 3]];
        b.observe(0, &simple);
        let prefix = b.bits();
        let turns = [[0.; 3], [0.9; 3], [-0.6; 3], [0.9; 3], [1.; 3]];
        b.observe(0, &turns);
        assert_eq!(b.raised, [(2, 3), (3, 4)]);
        assert!(b.bits().starts_with(&prefix));
        assert_eq!(b.splits, 1);
        assert!(gradient_error() < 1e-7);
    }

    #[test]
    fn anomalous_step_and_open_end_are_reported() {
        let mut b = DynamicBezierChain::default();
        let mut track = [[0.; 3], [0.33; 3], [0.67; 3], [1.; 3]];
        b.observe(0, &track);
        track[2] = [-1.; 3];
        assert_eq!(b.nearest(&track).unwrap().1.step, 3);
        track[3] = [0.; 3];
        assert!(b.nearest(&track).unwrap().1.closure > 1.);
    }
}
