use std::collections::BTreeSet;

use crate::math3d::{dot3, mat3x3_mul_vec3};
use crate::school_grade4::room_rotation::Mat3;

use super::cohesion::{DomainRoom, Graph};

pub(super) const BOUNDARY: f64 = 0.55;

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Classification {
    SameDomain,
    CrossDomainBridge,
}

pub(crate) struct Distance {
    pub delta: f64,
    pub raw_left: Vec<usize>,
    pub raw_right: Vec<usize>,
    pub left: Vec<usize>,
    pub right: Vec<usize>,
}

fn neighbors(
    g: &Graph<'_>,
    room: &DomainRoom,
    center: usize,
    drop: &BTreeSet<usize>,
) -> Vec<usize> {
    let mut row = room
        .members
        .iter()
        .copied()
        .filter(|id| !drop.contains(id))
        .collect::<Vec<_>>();
    row.sort_by(|&a, &b| {
        g.affinity(center, b)
            .total_cmp(&g.affinity(center, a))
            .then(a.cmp(&b))
    });
    row.truncate(6);
    row
}

pub(super) fn distance(
    g: &Graph<'_>,
    a: (&DomainRoom, usize),
    b: (&DomainRoom, usize),
    anchors: &[usize],
    rotation: Option<&Mat3>,
) -> Option<Distance> {
    let (first, u) = a;
    let (second, v) = b;
    let mut drop = BTreeSet::from([u, v]);
    let raw_left = neighbors(g, first, u, &drop);
    let raw_right = neighbors(g, second, v, &drop);
    drop.extend(anchors);
    let left = neighbors(g, first, u, &drop);
    let right = neighbors(g, second, v, &drop);
    if left.is_empty() || right.is_empty() {
        return None;
    }
    let affinity = |p, q| g.affinity(p, q);
    let best_avg = |x: &[usize], y: &[usize]| {
        x.iter()
            .map(|&p| y.iter().map(|&q| affinity(p, q)).fold(0., f64::max))
            .sum::<f64>()
            / x.len() as f64
    };
    let direct = 0.5 * (best_avg(&left, &right) + best_avg(&right, &left));
    let geometric = left
        .iter()
        .flat_map(|&p| right.iter().map(move |&q| (p, q)))
        .map(|(p, q)| {
            let a = first.position(g, p).unwrap();
            let b = second.position(g, q).unwrap();
            let projected = rotation.map_or(a, |r| mat3x3_mul_vec3(r, a));
            // A learned rotation can make unrelated axes coincide. Require independent,
            // bridge-excluded corpus affinity to give alignment semantic weight.
            affinity(p, q) * dot3(projected, b).max(0.0)
        })
        .fold(0.0, f64::max);
    let delta = (1.0 - 0.85 * direct - 0.15 * geometric).clamp(0.0, 1.0);
    Some(Distance {
        delta,
        raw_left,
        raw_right,
        left,
        right,
    })
}

pub(crate) fn classify(d: &Distance) -> Classification {
    if d.delta < BOUNDARY {
        Classification::SameDomain
    } else {
        Classification::CrossDomainBridge
    }
}

pub(crate) fn share_attribute(class: &Classification, attribute: f64) -> f64 {
    match class {
        Classification::SameDomain => attribute,
        Classification::CrossDomainBridge => 0.0,
    }
}
