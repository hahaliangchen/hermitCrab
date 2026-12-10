//! Append-only 3D trajectory rooms. Endpoints are fixed constraints during fitting.
use crate::math3d::dot3;
use crate::school_grade1::{add3, scale3, sub3};

pub(super) type Point = [f64; 3];
const FIT: f64 = 0.055;
const COMPATIBLE: f64 = 0.19;

pub(super) fn weights(degree: usize, t: f64) -> Vec<f64> {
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

pub(super) fn at(q: &[Point], b: &[f64]) -> Point {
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

#[derive(Clone, Debug)]
pub(super) struct BezierLawFrame {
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
            let ordered = dot3(reference, axis) > 0.;
            let opposing = if ordered && len > 1e-10 {
                (-dot3(prev, scale3(reference, len.recip()))).max(0.) * frame.lengths[i - 1]
            } else {
                0.
            };
            let turn = (-turning).max(0.) * local_bend;
            let jump = (frame.lengths[i - 1] - 1.65 * len).max(0.);
            let distance = norm(sub3(p[i], expected[i]));
            let cost = 0.30 * distance
                + 0.40 * local_bend
                + 0.35 * reverse
                + 0.20 * turn
                + 0.25 * jump
                + 0.12 * opposing;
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

const GRID: usize = 32;
const OVERLAP: f64 = 0.12;
const FULL: (usize, usize) = (0, GRID);

#[derive(Debug)]
pub(super) struct Intersection {
    pub t: f64,
    pub s: f64,
    pub distance: f64,
    pub point: Point,
}

/// The closest sampled pair need not occur at the same phase.
pub(super) fn intersection(a: &BezierLawFrame, b: &BezierLawFrame) -> Intersection {
    let sample = |f: &BezierLawFrame| {
        (0..=GRID)
            .map(|i| f.sample(i as f64 / GRID as f64))
            .collect::<Vec<_>>()
    };
    let (a, b) = (sample(a), sample(b));
    let mut best = Intersection {
        t: 0.,
        s: 0.,
        distance: f64::INFINITY,
        point: [0.; 3],
    };
    for (i, &p) in a.iter().enumerate() {
        for (j, &q) in b.iter().enumerate() {
            let d = norm(sub3(p, q));
            if d < best.distance {
                best = Intersection {
                    t: i as f64 / GRID as f64,
                    s: j as f64 / GRID as f64,
                    distance: d,
                    point: scale3(add3(p, q), 0.5),
                };
            }
        }
    }
    best
}

impl BezierLawFrame {
    fn sample(&self, t: f64) -> Point {
        at(&self.control, &weights(self.control.len() - 1, t))
    }

    fn tangent(&self, t: f64) -> Point {
        let n = self.control.len() - 1;
        let d = self
            .control
            .windows(2)
            .map(|w| scale3(sub3(w[1], w[0]), n as f64))
            .collect::<Vec<_>>();
        at(&d, &weights(n - 1, t))
    }
}

pub(super) fn fit_track(points: &[Point]) -> BezierLawFrame {
    assert!(points.len() >= 3);
    BezierLawFrame::fit(0, points, 3.min(points.len() - 1))
}

pub(super) struct Validation {
    pub class: usize,
    pub valid: bool,
    pub points: Vec<Point>,
}

#[derive(Clone)]
struct WorkingFrame {
    law: BezierLawFrame,
    origins: Vec<usize>,
    span: (usize, usize),
    parents: Option<[usize; 2]>,
    id: usize,
}

/// Private type: the round evaluator is the only place that issues this witness.
struct Verified<'a>(&'a WorkingFrame);

type Metric = (usize, f64);
pub(super) type Gate = fn(Trace) -> bool;

fn distill_overlap(a: Verified<'_>, b: Verified<'_>, id: usize) -> Option<WorkingFrame> {
    let (a, b) = (a.0, b.0);
    if a.law.class != b.law.class || a.origins.iter().any(|i| b.origins.contains(i)) {
        return None;
    }
    let phase = |f: &WorkingFrame, i| (i - f.span.0) as f64 / (f.span.1 - f.span.0) as f64;
    let mut start = None;
    let mut best = (0, 0);
    for i in a.span.0.max(b.span.0)..=a.span.1.min(b.span.1) {
        let (t, s) = (phase(a, i), phase(b, i));
        let (u, v) = (a.law.tangent(t), b.law.tangent(s));
        let aligned = dot3(u, v) > 0.85 * norm(u) * norm(v);
        if aligned && norm(sub3(a.law.sample(t), b.law.sample(s))) <= OVERLAP {
            let first = *start.get_or_insert(i);
            if i - first > best.1 - best.0 {
                best = (first, i);
            }
        } else {
            start = None;
        }
    }
    if best.1 - best.0 < GRID / 2 {
        return None;
    }
    let middle = (best.0..=best.1)
        .map(|i| {
            scale3(
                add3(a.law.sample(phase(a, i)), b.law.sample(phase(b, i))),
                0.5,
            )
        })
        .collect::<Vec<_>>();
    let mut law = BezierLawFrame::fit(a.law.class, &middle, 2);
    if !law.crystallized {
        law = BezierLawFrame::fit(a.law.class, &middle, 3);
    }
    law.crystallized.then(|| {
        let mut origins = a.origins.clone();
        origins.extend(&b.origins);
        origins.sort_unstable();
        WorkingFrame {
            law,
            origins,
            span: best,
            parents: Some([a.id, b.id]),
            id,
        }
    })
}

#[derive(Default)]
pub(super) struct DistilledBeam {
    active: Vec<WorkingFrame>,
    axis: Option<Point>,
}

fn cropped(points: &[Point], span: (usize, usize)) -> Vec<Point> {
    let n = points.len() - 1;
    (0..points.len())
        .map(|i| {
            let phase =
                (span.0 as f64 + (span.1 - span.0) as f64 * i as f64 / n as f64) / GRID as f64;
            let pos = phase * n as f64;
            let lo = (pos.floor() as usize).min(n);
            let hi = (lo + 1).min(n);
            add3(
                points[lo],
                scale3(sub3(points[hi], points[lo]), pos - lo as f64),
            )
        })
        .collect()
}

impl DistilledBeam {
    fn trace(&self, f: &WorkingFrame, points: &[Point]) -> Trace {
        if let Some(axis) = self.axis {
            let frame = MovingFrame::new(points);
            if f.span == FULL {
                return f.law.relative_trace(&frame, axis);
            }
            // A local segment is an auxiliary match only, not proof of global closure.
            return f.law.trace(&cropped(&frame.displacement, f.span));
        }
        if f.span == FULL {
            f.law.trace(points)
        } else {
            f.law.trace(&cropped(points, f.span))
        }
    }

    fn stats(&self, f: &WorkingFrame, rows: &[Validation], gate: Gate) -> (usize, usize, f64, f64) {
        let (mut hits, mut total, mut error, mut closure) = (0, 0, 0., 0.);
        for row in rows.iter().filter(|r| r.class == f.law.class) {
            let t = self.trace(f, &row.points);
            hits += usize::from(gate(t) == row.valid);
            total += 1;
            error += t.error;
            closure += t.closure;
        }
        (
            hits,
            total,
            error / total.max(1) as f64,
            closure / total.max(1) as f64,
        )
    }

    fn verified<'a>(
        &self,
        f: &'a WorkingFrame,
        rows: &[Validation],
        gate: Gate,
    ) -> Option<Verified<'a>> {
        let (good, n, _, _) = self.stats(f, rows, gate);
        let mut valid = rows
            .iter()
            .filter(|r| r.class == f.law.class)
            .map(|r| r.valid);
        (f.law.crystallized && good == n && valid.clone().any(|v| v) && valid.any(|v| !v))
            .then_some(Verified(f))
    }

    fn score_without(&self, rows: &[Validation], gate: Gate, omitted: Option<usize>) -> Metric {
        let mut hits = 0;
        let mut err = 0.;
        for row in rows {
            let best = self
                .active
                .iter()
                .filter(|f| f.law.class == row.class && f.span == FULL && Some(f.id) != omitted)
                .map(|f| self.trace(f, &row.points))
                .min_by(|a, b| {
                    (a.error + 0.25 * a.closure).total_cmp(&(b.error + 0.25 * b.closure))
                });
            hits += usize::from(best.is_some_and(gate) == row.valid);
            err += best.map_or(2., |t| t.error);
        }
        (hits, err / rows.len().max(1) as f64)
    }

    pub fn match_class(&self, class: usize, points: &[Point]) -> Option<Trace> {
        self.active
            .iter()
            .filter(|f| f.span == FULL && f.law.class == class)
            .map(|f| self.trace(f, points))
            .min_by(|a, b| (a.error + 0.25 * a.closure).total_cmp(&(b.error + 0.25 * b.closure)))
    }

    pub fn support(&self, class: usize, points: &[Point]) -> f64 {
        self.active
            .iter()
            .filter(|f| f.parents.is_some() && f.law.class == class)
            .map(|f| {
                let t = self.trace(f, points);
                1. / (1. + t.error + t.closure)
            })
            .fold(0., f64::max)
    }

    pub fn bits(&self) -> Vec<Vec<u64>> {
        self.active
            .iter()
            .map(|f| {
                let mut bits = vec![
                    f.id as u64,
                    f.law.class as u64,
                    f.span.0 as u64,
                    f.span.1 as u64,
                    f.law.residual.to_bits(),
                    u64::from(f.law.crystallized),
                ];
                bits.extend(f.parents.into_iter().flatten().map(|x| x as u64));
                bits.extend(f.origins.iter().map(|&x| x as u64));
                bits.extend(f.law.control.iter().flatten().map(|x| x.to_bits()));
                bits
            })
            .collect()
    }

    fn round(
        &mut self,
        label: &str,
        k: usize,
        rows: &[Validation],
        gate: Gate,
        emitted: &mut std::collections::BTreeSet<Vec<usize>>,
        next: &mut usize,
    ) -> (usize, usize) {
        let before = self.active.len();
        let mut add = Vec::new();
        let mut weak = std::collections::BTreeSet::new();
        let verified=self.active.iter().filter_map(|f| {
            let (hits,n,err,closure)=self.stats(f,rows,gate);
            let v=self.verified(f,rows,gate);
            println!("[G5 Distill Frame {label} R{k}] id={} class={} correct={hits}/{n} error={err:.4} closure={closure:.4} verified={}",f.id,f.law.class,v.is_some());
            if v.is_none() { weak.insert(f.id); }
            v
        }).collect::<Vec<_>>();
        for (i, a) in verified.iter().enumerate() {
            for b in &verified[i + 1..] {
                if let Some(core) = distill_overlap(Verified(a.0), Verified(b.0), *next) {
                    if self.verified(&core, rows, gate).is_some()
                        && emitted.insert(core.origins.clone())
                    {
                        println!("[G5 Distill Core {label} R{k}] id={} parents={:?} span={:?}/{GRID} fit={:.6}",core.id,core.parents,core.span,core.law.residual);
                        add.push(core);
                        *next += 1;
                    }
                }
            }
        }
        let mut preserve = std::collections::BTreeSet::new();
        if label == "narrative" {
            // Protect distinct validated positive subpatterns, not merely the best mean residual.
            // A retained specialist cannot vote for any negative development case.
            for row in rows.iter().filter(|r| r.valid) {
                let fits = |f: &WorkingFrame| {
                    f.law.class == row.class
                        && f.span == FULL
                        && f.law.crystallized
                        && gate(self.trace(f, &row.points))
                        && rows
                            .iter()
                            .filter(|r| r.class == row.class && !r.valid)
                            .all(|r| !gate(self.trace(f, &r.points)))
                };
                let mut ranked = self
                    .active
                    .iter()
                    .chain(&add)
                    .filter(|f| fits(f))
                    .collect::<Vec<_>>();
                ranked.sort_by(|a, b| {
                    self.trace(a, &row.points)
                        .error
                        .total_cmp(&self.trace(b, &row.points).error)
                        .then(a.id.cmp(&b.id))
                });
                let Some(best) = ranked.first() else {
                    continue;
                };
                preserve.insert(best.id);
                if let Some(other) = ranked.iter().find(|other| {
                    other.origins.iter().all(|id| !best.origins.contains(id))
                        && (1..4).any(|phase| {
                            norm(sub3(
                                best.law.sample(phase as f64 / 4.),
                                other.law.sample(phase as f64 / 4.),
                            )) > 0.025
                        })
                }) {
                    preserve.insert(other.id);
                }
            }
            println!("[G5 diversity R{k}] protected={:?}", preserve);
        }
        let removed = weak.difference(&preserve).count();
        self.active
            .retain(|f| !weak.contains(&f.id) || preserve.contains(&f.id));
        let added = add.len();
        self.active.extend(add);
        let mut pruned = removed;
        // Only new cores with full-phase coverage can replace full original laws.
        let covers = self
            .active
            .iter()
            .filter(|f| f.span == FULL && f.parents.is_some())
            .flat_map(|f| f.parents.into_iter().flatten())
            .collect::<std::collections::BTreeSet<_>>();
        for id in covers {
            if preserve.contains(&id) || !self.active.iter().any(|f| f.id == id) {
                continue;
            }
            let base = self.score_without(rows, gate, None);
            let tested = self.score_without(rows, gate, Some(id));
            if tested.0 >= base.0 && tested.1 <= base.1 + 1e-9 {
                self.active.retain(|f| f.id != id);
                pruned += 1;
            }
        }
        let (correct, mean) = self.score_without(rows, gate, None);
        println!("[G5 Distill Round {k}] {label} {before} -> distilled=+{added}, pruned=-{pruned} -> {} | val_acc={correct}/{} mean_err={mean:.6}",self.active.len(),rows.len());
        (added, pruned)
    }
}

impl DynamicBezierChain {
    pub(super) fn distill_rounds(
        &self,
        label: &str,
        rows: &[Validation],
        gate: Gate,
        proposals: &[(usize, Vec<Point>)],
    ) -> DistilledBeam {
        let old = self.bits();
        let mut beam = DistilledBeam {
            active: Vec::new(),
            axis: self.axis,
        };
        let proposals = proposals.iter().map(|(class, p)| {
            let frame = self.axis.map(|_| MovingFrame::new(p));
            BezierLawFrame::fit(
                *class,
                frame.as_ref().map_or(p, |f| &f.displacement),
                3.min(p.len() - 1),
            )
        });
        for (id, law) in self.frames.iter().cloned().chain(proposals).enumerate() {
            beam.active.push(WorkingFrame {
                law,
                origins: vec![id],
                span: FULL,
                parents: None,
                id,
            });
        }
        let mut emitted = std::collections::BTreeSet::new();
        let mut next = beam.active.len();
        for k in 1..=32 {
            if beam.round(label, k, rows, gate, &mut emitted, &mut next) == (0, 0) {
                println!(
                    "[G5 Distill CONVERGED] {label} round={k} active={}",
                    beam.active.len()
                );
                let snapshot = beam.bits();
                assert_eq!(
                    beam.round(label, k + 1, rows, gate, &mut emitted, &mut next),
                    (0, 0)
                );
                assert_eq!(snapshot, beam.bits());
                assert_eq!(old, self.bits());
                println!("[G5 Distill Stress] {label} writes=0 pruned=0 bit_flips=0");
                return beam;
            }
        }
        panic!("distillation did not converge: {label}");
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

    fn linear(a: Point, b: Point) -> Vec<Point> {
        (0..5)
            .map(|i| add3(a, scale3(sub3(b, a), i as f64 / 4.)))
            .collect()
    }

    fn validation_gate(t: Trace) -> bool {
        t.error < 0.10 && t.closure < 0.20
    }

    #[test]
    fn intersections_and_overlap_require_verified_curves() {
        let a = fit_track(&linear([0., 0., 0.], [1., 0., 0.]));
        let cross = fit_track(&linear([0.25, -1., 0.], [0.25, 1., 0.]));
        let hit = intersection(&a, &cross);
        assert!(hit.distance < 1e-8 && norm(sub3(hit.point, [0.25, 0., 0.])) < 1e-8);
        assert_eq!((hit.t, hit.s), (0.25, 0.5));
        let frame = |id, law| WorkingFrame {
            law,
            id,
            span: FULL,
            origins: vec![id],
            parents: None,
        };
        let x = frame(0, a);
        let y = frame(1, fit_track(&linear([0., 0.04, 0.], [1., 0.04, 0.])));
        let bad = frame(2, fit_track(&linear([1., 0., 0.], [0., 0., 0.])));
        let rows = [
            Validation {
                class: 0,
                valid: true,
                points: linear([0., 0.02, 0.], [1., 0.02, 0.]),
            },
            Validation {
                class: 0,
                valid: false,
                points: linear([1., 0.02, 0.], [0., 0.02, 0.]),
            },
        ];
        let beam = DistilledBeam::default();
        assert!(beam.verified(&bad, &rows, validation_gate).is_none());
        let core = distill_overlap(
            beam.verified(&x, &rows, validation_gate).unwrap(),
            beam.verified(&y, &rows, validation_gate).unwrap(),
            3,
        )
        .unwrap();
        assert_eq!(core.parents, Some([0, 1]));
        assert_eq!(core.span, FULL);
        assert!(core.law.residual < 1e-7 && gradient_error() < 1e-7);
    }

    #[test]
    fn a_local_core_cannot_replace_an_entire_parent_law() {
        let a = fit_track(&linear([0., 0., 0.], [1., 0., 0.]));
        let b = fit_track(&linear([0., 0.04, 0.], [1., 0.04, 0.]));
        let frame = |id, law, span| WorkingFrame {
            law,
            id,
            span,
            origins: vec![id],
            parents: None,
        };
        let x = frame(0, a, FULL);
        // Parameterize the second witness on a strict interior interval.
        let interior = fit_track(&linear([0.125, 0.04, 0.], [0.875, 0.04, 0.]));
        let y = frame(1, interior, (4, 28));
        let rows = [
            Validation {
                class: 0,
                valid: true,
                points: linear([0., 0.02, 0.], [1., 0.02, 0.]),
            },
            Validation {
                class: 0,
                valid: false,
                points: linear([1., 0.02, 0.], [0., 0.02, 0.]),
            },
        ];
        let beam = DistilledBeam::default();
        let core = distill_overlap(
            beam.verified(&x, &rows, validation_gate).unwrap(),
            beam.verified(&y, &rows, validation_gate).unwrap(),
            2,
        )
        .unwrap();
        assert_eq!(core.span, (4, 28));
        let beam = DistilledBeam {
            axis: None,
            active: vec![core],
        };
        assert!(beam.match_class(0, &rows[0].points).is_none());
        assert!(beam.support(0, &rows[0].points) > 0.);
        assert!(b.residual < 1e-7);
    }

    #[test]
    fn rounds_prune_only_the_working_beam_and_repeat_without_writes() {
        let mut b = DynamicBezierChain::default();
        let good = linear([0., 0., 0.], [1., 0., 0.]);
        let bad = linear([1., 0., 0.], [0., 0., 0.]);
        b.observe(0, &good);
        let sealed = b.bits();
        let proposals = [(0, good.clone()), (0, bad.clone())];
        let rows = [
            Validation {
                class: 0,
                valid: true,
                points: good,
            },
            Validation {
                class: 0,
                valid: false,
                points: bad,
            },
        ];
        let beam = b.distill_rounds("test", &rows, validation_gate, &proposals);
        assert_eq!(beam.active.len(), 1);
        assert_eq!(beam.active[0].parents, Some([0, 1]));
        assert_eq!(beam.score_without(&rows, validation_gate, None).0, 2);
        assert_eq!(b.bits(), sealed);
    }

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
