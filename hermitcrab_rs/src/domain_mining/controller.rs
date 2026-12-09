use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::{dot3, mat3x3_mul_mat3x3, mat3x3_mul_vec3, mat3x3_transpose, norm3};
use crate::school_grade1::sub3;
use crate::school_grade4::room_rotation::{orthogonality, Mat3, RotationFit, Vec3};

use super::cohesion::{DomainRoom, Graph};
use super::cross_domain::{self, Classification, Distance};

#[derive(Clone)]
struct Link {
    to: usize,
    rotation: Mat3,
    anchors: Vec<usize>,
    rms: f64,
}

pub(crate) struct Controller {
    pub rooms: Vec<DomainRoom>,
    membership: Vec<Vec<usize>>,
    links: Vec<Vec<Link>>,
}

#[derive(Debug)]
pub(crate) enum Outcome {
    Local,
    Closed,
    RejectedOpenLoop,
    Unreachable,
}

pub(crate) struct Evidence {
    pub outcome: Outcome,
    pub rooms: Vec<usize>,
    pub anchors: Vec<usize>,
    pub attention: f64,
    pub return_error: f64,
    pub rotation: Option<Mat3>,
    pub distance: Option<Distance>,
}

fn empty(outcome: Outcome) -> Evidence {
    Evidence {
        outcome,
        rooms: Vec::new(),
        anchors: Vec::new(),
        attention: 0.,
        return_error: 0.,
        rotation: None,
        distance: None,
    }
}

impl Controller {
    pub fn new(g: &Graph<'_>, rooms: Vec<DomainRoom>) -> Self {
        assert!(rooms.iter().all(|r| r.frozen));
        let mut membership = vec![Vec::new(); g.neighbors.len()];
        for (idx, r) in rooms.iter().enumerate() {
            for &id in &r.members {
                membership[id].push(idx);
            }
        }
        let mut candidates = BTreeMap::<(usize, usize), Vec<usize>>::new();
        for (id, row) in membership.iter().enumerate() {
            for (i, &to) in row.iter().enumerate() {
                for &from in &row[..i] {
                    candidates.entry((from, to)).or_default().push(id);
                }
            }
        }
        let mut links = vec![Vec::new(); rooms.len()];
        for ((a, b), anchors) in candidates {
            if anchors.len() < 2 {
                continue;
            }
            let pairs = anchors
                .iter()
                .map(|&id| {
                    (
                        rooms[a].position(g, id).unwrap(),
                        rooms[b].position(g, id).unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            let Some(fit) = RotationFit::fit(&pairs) else {
                continue;
            };
            if fit.rms > 0.18 || fit.worst > 0.25 || orthogonality(&fit.matrix) >= 1e-12 {
                continue;
            }
            links[a].push(Link {
                to: b,
                rotation: fit.matrix,
                anchors: anchors.clone(),
                rms: fit.rms,
            });
            links[b].push(Link {
                to: a,
                rotation: mat3x3_transpose(&fit.matrix),
                anchors,
                rms: fit.rms,
            });
        }
        for row in &mut links {
            row.sort_by(|a, b| a.rms.total_cmp(&b.rms).then(a.to.cmp(&b.to)));
        }
        Self {
            rooms,
            membership,
            links,
        }
    }

    pub fn rotation_error(&self) -> f64 {
        self.links
            .iter()
            .flatten()
            .map(|link| orthogonality(&link.rotation))
            .fold(0.0, f64::max)
    }

    pub fn link_count(&self) -> usize {
        self.links.iter().map(Vec::len).sum::<usize>() / 2
    }

    /// One-hop location for a previously unseen spelling, using only supplied context.
    pub fn probe_with_context(
        &self,
        g: &Graph<'_>,
        query: &str,
        target: usize,
        context: &[&str],
    ) -> Evidence {
        if let Some(id) = g.id(query) {
            let known = self.probe(g, id, target);
            if !matches!(known.outcome, Outcome::Unreachable) {
                return known;
            }
        }
        let context = context
            .iter()
            .filter_map(|s| g.id(s))
            .filter(|&id| id != target)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| (id, g.affinity(id, target)))
            .collect::<Vec<_>>();
        for &r in &self.membership[target] {
            if let Some(x) = self.rooms[r].locate(g, &context) {
                if dot3(x, self.rooms[r].position(g, target).unwrap()) >= 0.85 {
                    let mut hit = empty(Outcome::Local);
                    hit.rooms.push(r);
                    return hit;
                }
            }
        }
        empty(Outcome::Unreachable)
    }

    /// Corroborate a role substitution in the macro graph, excluding bridge anchors.
    pub(crate) fn role_distance(&self, g: &Graph<'_>, u: usize, v: usize) -> Option<f64> {
        let d = self.probe(g, u, v);
        if let Some(distance) = d.distance {
            return Some(distance.delta);
        }
        // Same-room membership still requires a nonempty independent neighborhood.
        self.membership[u]
            .iter()
            .filter(|&r| self.membership[v].contains(r))
            .filter_map(|&r| {
                let room = &self.rooms[r];
                cross_domain::distance(g, (room, u), (room, v), &[], None).map(|d| d.delta)
            })
            .min_by(f64::total_cmp)
    }

    pub fn probe(&self, g: &Graph<'_>, u: usize, v: usize) -> Evidence {
        for &a in &self.membership[u] {
            if let Some(y) = self.rooms[a].position(g, v) {
                let x = self.rooms[a].position(g, u).unwrap();
                if dot3(x, y) >= 0.85 && g.affinity(u, v) >= 0.27 {
                    let mut e = empty(Outcome::Local);
                    e.rooms.push(a);
                    return e;
                }
            }
        }
        let mut roots = self.membership[u]
            .iter()
            .map(|&i| (i, self.rooms[i].position(g, u).unwrap()))
            .collect::<Vec<_>>();
        if roots.is_empty() {
            for (i, room) in self.rooms.iter().enumerate() {
                if let Some(x) = room.locate(g, &g.neighbors[u]) {
                    if let Some(y) = room.position(g, v) {
                        if dot3(x, y) >= 0.85 && g.affinity(u, v) > 0.0 {
                            let mut e = empty(Outcome::Local);
                            e.rooms.push(i);
                            return e;
                        }
                    }
                    roots.push((i, x));
                }
            }
        }
        let mut best = None::<Evidence>;
        let mut rejected = false;
        for (a, x) in roots {
            let r = &self.rooms[a];
            for l in &self.links[a] {
                for next in std::iter::once(None)
                    .chain(self.links[l.to].iter().filter(|n| n.to != a).map(Some))
                {
                    let b = next.map_or(l.to, |n| n.to);
                    if !self.membership[v].contains(&b) {
                        continue;
                    }
                    let target = &self.rooms[b];
                    let y = target.position(g, v).unwrap();
                    let rho =
                        next.map_or(l.rotation, |n| mat3x3_mul_mat3x3(&n.rotation, &l.rotation));
                    let last = next.unwrap_or(l);
                    let support = |root: usize, goal: usize| {
                        l.anchors
                            .iter()
                            .flat_map(|&p| last.anchors.iter().map(move |&q| (p, q)))
                            .filter(|&(p, q)| p != u && p != v && q != u && q != v)
                            .map(|(p, q)| {
                                g.affinity(root, p)
                                    .min(g.affinity(goal, q))
                                    .min(g.affinity(p, q))
                            })
                            .fold(0.0, f64::max)
                    };
                    let forward = support(u, v);
                    // A return must activate a real nonshared neighbor of the root, not just traverse R^T.
                    let back = r
                        .members
                        .iter()
                        .filter(|id| !l.anchors.contains(id) && **id != u && **id != v)
                        .map(|&member| g.affinity(u, member).min(support(member, v)))
                        .fold(0.0, f64::max);
                    let (attention, return_error) = loop_quality(&rho, x, y, forward, back);
                    if attention == 0.0 {
                        rejected = true;
                        continue;
                    }
                    let mut anchors = l
                        .anchors
                        .iter()
                        .chain(&last.anchors)
                        .copied()
                        .collect::<Vec<_>>();
                    anchors.sort_unstable();
                    anchors.dedup();
                    let Some(distance) =
                        cross_domain::distance(g, (r, u), (target, v), &anchors, Some(&rho))
                    else {
                        rejected = true;
                        continue;
                    };
                    if best.as_ref().is_none_or(|old| {
                        let hops = if next.is_some() { 3 } else { 2 };
                        hops < old.rooms.len()
                            || (hops == old.rooms.len() && attention > old.attention)
                    }) {
                        let rooms = if next.is_some() {
                            vec![a, l.to, b]
                        } else {
                            vec![a, b]
                        };
                        best = Some(Evidence {
                            outcome: Outcome::Closed,
                            rooms,
                            anchors,
                            attention,
                            return_error,
                            rotation: Some(rho),
                            distance: Some(distance),
                        });
                    }
                }
            }
        }
        best.unwrap_or_else(|| {
            empty(if rejected {
                Outcome::RejectedOpenLoop
            } else {
                Outcome::Unreachable
            })
        })
    }

    pub fn examples(&self, g: &Graph<'_>) -> Vec<(usize, usize)> {
        let mut set = BTreeSet::new();
        for (i, room) in self.rooms.iter().enumerate() {
            let ids = room.members.iter().copied().take(4).collect::<Vec<_>>();
            if ids.len() > 1 {
                set.insert((ids[0], ids[1]));
            }
            for l in self.links[i].iter().filter(|l| i < l.to).take(4) {
                let left = ids.iter().copied().find(|a| !l.anchors.contains(a));
                let right = self.rooms[l.to]
                    .members
                    .iter()
                    .copied()
                    .find(|b| !l.anchors.contains(b));
                if let (Some(a), Some(b)) = (left, right) {
                    set.insert((a, b));
                }
                // Include an actual two-bridge candidate, not just a relabelled direct edge.
                if let Some(n) = self.links[l.to]
                    .iter()
                    .find(|n| n.to != i && !self.links[i].iter().any(|old| old.to == n.to))
                {
                    if let (Some(a), Some(b)) = (
                        left,
                        self.rooms[n.to]
                            .members
                            .iter()
                            .copied()
                            .find(|&b| !room.members.contains(&b)),
                    ) {
                        set.insert((a, b));
                    }
                }
            }
        }
        set.into_iter()
            .filter(|&(a, b)| a != b && !g.name(a).is_empty())
            .collect()
    }

    /// A candidate location is inferred from frozen textbook neighbors, not a word alias.
    pub fn context_fit(
        &self,
        g: &Graph<'_>,
        missing: &str,
        known: &[(String, Vec3)],
    ) -> Option<(Vec3, String)> {
        let query = g.id(missing)?;
        let mut best = None::<(f64, Vec3, String)>;
        for &idx in &self.membership[query] {
            let domain = &self.rooms[idx];
            let mut anchors = Vec::new();
            for (name, target) in known {
                let Some(id) = g.id(name) else {
                    continue;
                };
                if g.affinity(query, id) > 0.0 {
                    if let Some(coord) = domain.position(g, id) {
                        anchors.push((id, coord, *target));
                    }
                }
            }
            // Leave at least one independently observed physical vector out of each fit.
            if anchors.len() < 3 {
                continue;
            }
            let query_vec = domain.position(g, query)?;
            let mut valid = true;
            let mut err: f64 = 0.0;
            for k in 0..anchors.len() {
                let pairs = anchors
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != k)
                    .map(|(_, (_, x, y))| (*x, *y))
                    .collect::<Vec<_>>();
                let Some(fit) = RotationFit::fit(&pairs) else {
                    valid = false;
                    break;
                };
                let y = crate::math3d::unit3(anchors[k].2);
                let (q, r) = loop_quality(
                    &fit.matrix,
                    query_vec,
                    anchors[k].1,
                    g.affinity(query, anchors[k].0),
                    g.affinity(anchors[k].0, query),
                );
                let held = norm3(sub3(mat3x3_mul_vec3(&fit.matrix, anchors[k].1), y));
                if q == 0.0 || r >= 1e-12 || held > 0.20 {
                    valid = false;
                    break;
                }
                err = err.max(held);
            }
            if !valid {
                continue;
            }
            let pairs = anchors.iter().map(|(_, x, y)| (*x, *y)).collect::<Vec<_>>();
            let Some(fit) = RotationFit::fit(&pairs) else {
                continue;
            };
            if fit.worst > 0.20 || orthogonality(&fit.matrix) >= 1e-12 {
                continue;
            }
            let trace=format!("Domain #{idx} → physical room → Domain #{idx}; anchors={:?}, held-out error={err:.3e}, SO(3)={:.3e}",anchors.iter().map(|(id,_,_)|g.name(*id)).collect::<Vec<_>>(),orthogonality(&fit.matrix));
            if best.as_ref().is_none_or(|(old, _, _)| err < *old) {
                best = Some((err, mat3x3_mul_vec3(&fit.matrix, query_vec), trace));
            }
        }
        best.map(|(_, x, trace)| (x, trace))
    }
}

pub(super) fn loop_quality(r: &Mat3, x: Vec3, y: Vec3, forward: f64, backward: f64) -> (f64, f64) {
    let sent = mat3x3_mul_vec3(r, x);
    let restored = mat3x3_mul_vec3(&mat3x3_transpose(r), sent);
    let error = norm3(sub3(restored, x));
    if orthogonality(r) >= 1e-12 || error >= 1e-12 || forward < 0.27 || backward < 0.27 {
        return (0.0, error);
    }
    let gate = dot3(sent, y).max(0.0).powi(2);
    if gate < 0.36 {
        (0.0, error)
    } else {
        (gate * forward * backward, error)
    }
}

pub(super) fn report(g: &Graph<'_>, e: &Evidence) -> String {
    let list = |ids: &[usize]| {
        ids.iter()
            .map(|&id| g.name(id))
            .collect::<Vec<_>>()
            .join("/")
    };
    let detail = e.distance.as_ref().map_or_else(String::new, |d| {
        let class = cross_domain::classify(d);
        let attr = cross_domain::share_attribute(&class, 1.0);
        let forbidden = class == Classification::CrossDomainBridge;
        format!(
            " Δ={:.3} {class:?} attr_gate={attr:.1} no_merge={forbidden} [{}|{}] → [{}|{}]",
            d.delta,
            list(&d.raw_left),
            list(&d.raw_right),
            list(&d.left),
            list(&d.right)
        )
    });
    format!(
        "{:?} {:?} anchors={} attention={:.3} loop={:.3e} SO(3)={:.3e}{detail}",
        e.outcome,
        e.rooms,
        list(&e.anchors),
        e.attention,
        e.return_error,
        e.rotation.as_ref().map_or(0.0, orthogonality)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::school_grade1::cayley_so3;

    #[test]
    fn exact_geometry_is_not_sufficient_for_semantic_closure() {
        let r = cayley_so3([0.3, -0.1, 0.4]);
        let x = [1.0, 0.0, 0.0];
        let y = mat3x3_mul_vec3(&r, x);
        assert_eq!(loop_quality(&r, x, y, 0.9, 0.0).0, 0.0);
        assert!(loop_quality(&r, x, y, 0.9, 0.8).0 > 0.0);
        assert!(orthogonality(&r) < 1e-12);
    }
}
