use super::homework::{Frame, HomeworkGenerator};
use crate::math3d::{dot3, norm3, unit3};
use crate::school_grade1::{add3, scale3, sub3};
use crate::school_grade4::room_rotation::Vec3;

const MARGIN: f64 = 0.02;

fn loss_gradient(w: Vec3, x: Vec3, y: f64) -> (f64, Vec3) {
    let z = y * dot3(w, x);
    (
        (-z).max(0.) + (-z.abs()).exp().ln_1p(),
        scale3(x, -y / (1. + z.exp())),
    )
}

pub fn gradient_error() -> f64 {
    let (w, x) = ([0.3, -0.4, 0.1], [0.08, 0.7, -0.5]);
    [-1., 1.]
        .into_iter()
        .flat_map(|y| {
            (0..3).map(move |i| {
                let mut p = w;
                let mut m = w;
                p[i] += 1e-6;
                m[i] -= 1e-6;
                ((loss_gradient(p, x, y).0 - loss_gradient(m, x, y).0) / 2e-6
                    - loss_gradient(w, x, y).1[i])
                    .abs()
            })
        })
        .fold(0., |a, e| {
            a.max(if e.is_finite() { e } else { f64::INFINITY })
        })
}

pub struct VConflictSplitRoom {
    pub frame: Frame,
    pub source: usize,
    pub context: (String, String),
    pub peers: Vec<String>,
    axis: Vec3,
}

impl VConflictSplitRoom {
    pub fn fit(
        domains: &HomeworkGenerator<'_>,
        frame: Frame,
        source: usize,
        context: (String, String),
        candidate: &str,
        peers: &[String],
    ) -> Option<Self> {
        let pos = |word| {
            domains.controller.rooms[source].position(domains.graph, domains.graph.id(word)?)
        };
        let negative = pos(candidate)?;
        let positives = peers
            .iter()
            .filter_map(|w| Some((w.clone(), pos(w)?)))
            .collect::<Vec<_>>();
        if positives.is_empty() {
            return None;
        }
        let center = scale3(
            positives.iter().map(|p| p.1).fold([0.; 3], add3),
            1. / positives.len() as f64,
        );
        let d = sub3(center, negative);
        if norm3(d) < 1e-8 {
            return None;
        }
        let mut w = unit3(d);
        for _ in 0..128 {
            let gradient = positives
                .iter()
                .map(|p| loss_gradient(w, p.1, 1.).1)
                .fold([0.; 3], add3);
            let gradient = add3(
                scale3(gradient, 1. / positives.len() as f64),
                loss_gradient(w, negative, -1.).1,
            );
            w = sub3(w, scale3(gradient, 0.20));
        }
        if dot3(w, negative) > -MARGIN || positives.iter().any(|p| dot3(w, p.1) < MARGIN) {
            return None;
        }
        Some(Self {
            frame,
            source,
            context,
            peers: positives.into_iter().map(|p| p.0).collect(),
            axis: w,
        })
    }

    pub fn score(&self, domains: &HomeworkGenerator<'_>, frame: &Frame, word: &str) -> Option<f64> {
        if frame != &self.frame {
            return None;
        }
        let pos = domains.controller.rooms[self.source]
            .position(domains.graph, domains.graph.id(word)?)?;
        Some(dot3(self.axis, pos))
    }

    pub fn bits(&self) -> [u64; 3] {
        self.axis.map(f64::to_bits)
    }
    pub fn margin() -> f64 {
        MARGIN
    }
}
