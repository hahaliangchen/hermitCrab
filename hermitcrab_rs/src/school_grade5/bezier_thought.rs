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

/// Coordinates relative to the initial state and a robust typical step length.
/// Keep the direction in the learned semantic basis: aligning the chord to +X
/// would hide a trajectory played backwards.
struct MovingFrame {
    displacement: Vec<Point>,
    lengths: Vec<f64>,
    unit: Vec<Point>,
}

fn norm(v: Point) -> f64 {
    dot3(v, v).sqrt()
}

impl MovingFrame {
    fn new(points: &[Point]) -> Self {
        let steps: Vec<_> = points.windows(2).map(|w| sub3(w[1], w[0])).collect();
        let mut scale: Vec<_> = steps
            .iter()
            .map(|&v| norm(v))
            .filter(|&n| n > 1e-10)
            .collect();
        scale.sort_by(f64::total_cmp);
        let typical = scale.get(scale.len() / 2).copied().unwrap_or(1.);
        let inv = 1. / (typical * steps.len().max(1) as f64);
        Self {
            displacement: points
                .iter()
                .map(|&p| scale3(sub3(p, points[0]), inv))
                .collect(),
            lengths: steps.iter().map(|&v| inv * norm(v)).collect(),
            unit: steps
                .iter()
                .map(|&v| {
                    let n = norm(v);
                    if n > 1e-10 {
                        scale3(v, n.recip())
                    } else {
                        [0.; 3]
                    }
                })
                .collect(),
        }
    }
}

#[derive(Debug)]
struct BezierLawFrame {
    class: usize,
    control: Vec<Point>,
    residual: f64,
    crystallized: bool,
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
            crystallized: residual <= FIT,
        }
    }

    fn relative_trace(&self, frame: &MovingFrame, axis: Point) -> Trace {
        let p = &frame.displacement;
        let last = p.len() - 1;
        let expected: Vec<_> = (0..=last)
            .map(|i| {
                at(
                    &self.control,
                    &weights(self.control.len() - 1, i as f64 / last as f64),
                )
            })
            .collect();
        let closure = norm(sub3(p[last], expected[last]));
        let mut highest = -1.0;
        let mut total = 0.;
        let mut step = 1;
        let bend = |x: &[Point], i| sub3(add3(x[i - 1], x[i + 1]), scale3(x[i], 2.));
        for i in 1..=last {
            let reference = sub3(expected[i], expected[i - 1]);
            let len = norm(reference);
            let prev = frame.unit[i - 1];
            let direction = dot3(prev, axis);
            let turning = if i < last {
                dot3(prev, frame.unit[i])
            } else {
                1.
            };
            let local_bend = if i < last {
                norm(sub3(bend(p, i), bend(&expected, i)))
            } else {
                0.
            };
            // Give the anomalous vertex credit for both legs of an isolated detour.
            // Endpoint closure has a separate gate; it must not swamp this localization.
            let reverse = (-direction).max(0.) * frame.lengths[i - 1];
            let turn = (-turning).max(0.) * local_bend;
            let jump = (frame.lengths[i - 1] - 1.65 * len).max(0.);
            let distance = norm(sub3(p[i], expected[i]));
            let cost =
                0.30 * distance + 0.40 * local_bend + 0.35 * reverse + 0.20 * turn + 0.25 * jump;
            total += cost * cost;
            if cost > highest {
                highest = cost;
                step = i + 1;
            }
        }
        Trace {
            error: (total / last as f64).sqrt(),
            closure,
            step,
            peak: highest,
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
    axis: Option<Point>,
    pub raised: Vec<(usize, usize)>,
    pub splits: usize,
}

impl DynamicBezierChain {
    pub fn relative(axis: Point) -> Self {
        let n = norm(axis);
        assert!(n.is_finite() && n > 1e-10);
        Self {
            axis: Some(scale3(axis, n.recip())),
            ..Self::default()
        }
    }

    fn trace(
        &self,
        law: &BezierLawFrame,
        trajectory: &[Point],
        frame: Option<&MovingFrame>,
    ) -> Trace {
        match (self.axis, frame) {
            (Some(axis), Some(frame)) => law.relative_trace(frame, axis),
            _ => law.trace(trajectory),
        }
    }

    pub fn class_costs<const N: usize>(&self, trajectory: &[Point]) -> [f64; N] {
        let frame = self.axis.map(|_| MovingFrame::new(trajectory));
        let mut costs = [f64::INFINITY; N];
        for law in self.frames.iter().filter(|f| f.crystallized && f.class < N) {
            let t = self.trace(law, trajectory, frame.as_ref());
            costs[law.class] = costs[law.class].min(t.error + 0.25 * t.closure);
        }
        costs
    }

    pub fn crystallized_count(&self) -> usize {
        self.frames.iter().filter(|f| f.crystallized).count()
    }

    pub fn observe(&mut self, class: usize, trajectory: &[Point]) {
        assert!((3..=16).contains(&trajectory.len()));
        assert!(trajectory.iter().flatten().all(|c| c.is_finite()));
        let frame = self.axis.map(|_| MovingFrame::new(trajectory));
        if self
            .frames
            .iter()
            .filter(|f| f.class == class && f.crystallized)
            .any(|f| {
                let trace = self.trace(f, trajectory, frame.as_ref());
                trace.error <= COMPATIBLE && trace.closure <= COMPATIBLE
            })
        {
            return;
        }
        if self.frames.iter().any(|f| f.class == class) {
            self.splits += 1;
        }
        let mut n = 2;
        // Publish every rung; a higher-degree frame does not erase its ancestor.
        loop {
            let points = frame.as_ref().map_or(trajectory, |f| &f.displacement);
            let frame = BezierLawFrame::fit(class, points, n);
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
        let frame = self.axis.map(|_| MovingFrame::new(trajectory));
        self.frames
            .iter()
            .filter(|f| f.crystallized)
            .map(|f| (f.class, self.trace(f, trajectory, frame.as_ref())))
            .min_by(|(_, a), (_, b)| {
                (a.error + 0.25 * a.closure).total_cmp(&(b.error + 0.25 * b.closure))
            })
    }

    pub fn bits(&self) -> Vec<Vec<u64>> {
        self.frames
            .iter()
            .map(|f| {
                std::iter::once(f.class as u64)
                    .chain([f.residual.to_bits(), u64::from(f.crystallized)])
                    .chain(f.control.iter().flatten().map(|c| c.to_bits()))
                    .collect()
            })
            .collect()
    }
}

/// Local candidate trajectory penalty. Fit a provisional 3D law without publishing it.
pub(super) fn path_bend(points: &[Point]) -> f64 {
    if points.len() < 3 {
        return 0.;
    }
    let frame = MovingFrame::new(points);
    BezierLawFrame::fit(0, &frame.displacement, 2).residual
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
    fn moving_frame_is_translation_and_scale_invariant_and_locates_detours() {
        let clean = [
            [0., 0., 0.],
            [0.25, 0., 0.],
            [0.5, 0., 0.],
            [0.75, 0., 0.],
            [1., 0., 0.],
        ];
        let mut chain = DynamicBezierChain::relative([1., 0., 0.]);
        chain.observe(0, &clean);
        let sealed = chain.bits();
        let translated = clean.map(|p| add3(scale3(p, 3.5), [2., -4., 1.]));
        let (_, t) = chain.nearest(&translated).unwrap();
        assert!(t.error < 1e-8 && t.closure < 1e-8);
        for k in 1..clean.len() - 1 {
            let mut detour = clean;
            detour[k][0] = clean[k - 1][0] - 0.6;
            let (_, t) = chain.nearest(&detour).unwrap();
            assert_eq!(t.step, k + 1, "{t:?}");
            assert!(t.peak > 0.4);
        }
        let mut swapped = clean;
        swapped.swap(1, 2);
        let (_, t) = chain.nearest(&swapped).unwrap();
        // A swap has two corrupted positions; either side of the reversed leg is valid.
        assert!([2, 3].contains(&t.step) && t.peak > 0.2, "{t:?}");
        assert_eq!(chain.bits(), sealed);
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
