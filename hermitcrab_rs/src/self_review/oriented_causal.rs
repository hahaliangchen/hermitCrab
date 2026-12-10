//! Append-only review rooms with a proper, room-local role frame (A, V, B).
use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::{cross3, dot3, mat3x3_mul_vec3, mat3x3_transpose, norm3};
use crate::school_grade1::{cayley_so3, scale3, sub3};
use crate::school_grade4::{
    causal_rooms::RoleFrame,
    room_rotation::{orthogonality, Mat3, RotationFit, Vec3},
};

use super::homework::{reverse, Triple};

const CAPACITY: usize = 8;
const RETAIN: f64 = 0.95;
const HEMI: f64 = 0.45;
const LAMBDA: f64 = 0.42;
const CONE: f64 = 0.94;

type SlotMaps = [BTreeMap<String, Vec3>; 3];

fn signed([a, v, b]: [Vec3; 3]) -> f64 {
    dot3(cross3(a, b), v)
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn loss_gradient(axes: [Vec3; 3], vectors: [Vec3; 3]) -> (f64, [Vec3; 3]) {
    let [a, v, b] = vectors;
    let margin = 1.0 - signed(vectors);
    let ds = -1.0 / (1.0 + (-margin).exp());
    let mut g = [cross3(b, v), cross3(a, b), cross3(v, a)].map(|x| scale3(x, ds));
    let mut loss = softplus(margin);
    for i in 0..3 {
        let offset = HEMI - dot3(vectors[i], axes[i]);
        loss += LAMBDA * softplus(offset);
        g[i] = sub3(g[i], scale3(axes[i], LAMBDA / (1.0 + (-offset).exp())));
    }
    (loss, g)
}

pub(super) fn gradient_error() -> f64 {
    let frame = cayley_so3([0.3, -0.5, 0.2]);
    let axes = [frame[0], frame[2], frame[1]];
    let x = [[0.83, -0.1, 0.07], [0.2, 0.4, 0.75], [0.12, 0.67, -0.2]];
    let (_, g) = loss_gradient(axes, x);
    let mut error: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let mut p = x;
            let mut m = x;
            p[i][j] += 1e-6;
            m[i][j] -= 1e-6;
            let e = ((loss_gradient(axes, p).0 - loss_gradient(axes, m).0) / 2e-6 - g[i][j]).abs();
            error = error.max(if e.is_finite() { e } else { f64::INFINITY });
        }
    }
    error
}

#[derive(Clone)]
struct OrientedCausalRoom {
    axes: [Vec3; 3],
    slots: SlotMaps,
    facts: BTreeSet<Triple>,
}

fn names(t: &Triple) -> [&String; 3] {
    [&t.0, &t.1, &t.2]
}

impl OrientedCausalRoom {
    fn new(id: usize) -> Self {
        let phase = (id as f64 + 1.0) * 0.37;
        let local = cayley_so3([phase.sin(), 0.31 * phase.cos(), 0.27 * phase.sin()]);
        let [a, b, _] = local;
        Self {
            axes: [a, cross3(a, b), b],
            slots: Default::default(),
            facts: BTreeSet::new(),
        }
    }

    fn get(&self, t: &Triple) -> [Option<Vec3>; 3] {
        std::array::from_fn(|i| self.slots[i].get(names(t)[i]).copied())
    }

    fn fit(&self, t: &Triple) -> Option<Self> {
        if self.facts.len() == CAPACITY
            || t.0 == t.2
            || self.slots[0].contains_key(&t.2)
            || self.slots[2].contains_key(&t.0)
        {
            return None;
        }
        let mut candidate = self.clone();
        let ports = self.get(t);
        let mut x = std::array::from_fn(|i| ports[i].unwrap_or_else(|| scale3(self.axes[i], 0.32)));
        for _ in 0..160 {
            if signed(x) >= 1.0 && self.aligned(x) {
                break;
            }
            let (_, g) = loss_gradient(self.axes, x);
            for i in 0..3 {
                x[i] = sub3(x[i], scale3(g[i], 0.2));
                let norm = norm3(x[i]);
                if norm > 1.65 {
                    x[i] = scale3(x[i], 1.65 / norm);
                }
            }
        }
        if signed(x) < 1.0 || !self.aligned(x) {
            return None;
        }
        for (i, word) in names(t).into_iter().enumerate() {
            candidate.slots[i].insert(word.clone(), x[i]);
        }
        candidate.facts.insert(t.clone());
        candidate.valid().then_some(candidate)
    }

    fn aligned(&self, x: [Vec3; 3]) -> bool {
        x.into_iter().zip(self.axes).all(|(q, axis)| {
            let d = dot3(q, axis);
            d.is_finite() && d > HEMI && d >= CONE * norm3(q)
        })
    }

    fn valid(&self) -> bool {
        orthogonality(&[self.axes[0], self.axes[2], self.axes[1]]) < 1e-12
            && self.facts.iter().all(|t| {
                let x = self.get(t).map(Option::unwrap);
                self.aligned(x) && signed(x) >= RETAIN
            })
    }

    fn bits(&self) -> Vec<u64> {
        let mut bits: Vec<_> = self.axes.iter().flatten().map(|x| x.to_bits()).collect();
        for slot in &self.slots {
            bits.push(slot.len() as u64);
            for (word, x) in slot {
                bits.extend([word.len() as u64]);
                bits.extend(word.bytes().map(u64::from));
                bits.extend(x.map(f64::to_bits));
            }
        }
        bits.push(self.facts.len() as u64);
        for fact in &self.facts {
            for word in names(fact) {
                bits.push(word.len() as u64);
                bits.extend(word.bytes().map(u64::from));
            }
        }
        bits
    }
}

struct Link {
    from: usize,
    into: usize,
    rotation: Mat3,
    anchors: Vec<(usize, String)>,
    rms: f64,
}

#[derive(Default)]
pub(crate) struct OrientedRooms {
    rooms: Vec<OrientedCausalRoom>,
    links: Vec<Link>,
    seen: BTreeSet<Triple>,
    snapshots: Vec<Vec<u64>>,
    conflicts: usize,
}

#[derive(Debug)]
pub(crate) struct DirectionConflict;

pub(crate) struct Evidence {
    pub score: f64,
    pub bridge_error: Option<f64>,
    pub trace: String,
}

impl OrientedRooms {
    fn seal(&mut self, next: OrientedCausalRoom) {
        let into = self.rooms.len();
        for (from, source) in self.rooms.iter().enumerate() {
            let mut common = Vec::new();
            let mut anchors = Vec::new();
            for i in 0..3 {
                for (word, &y) in &next.slots[i] {
                    if let Some(&x) = source.slots[i].get(word) {
                        common.push((x, y));
                        anchors.push((i, word.clone()));
                    }
                }
            }
            if let Some(r) = RotationFit::fit(&common)
                .filter(|r| r.rms <= 0.20 && r.worst <= 0.30 && orthogonality(&r.matrix) < 1e-12)
            {
                self.links.push(Link {
                    from,
                    into,
                    rotation: r.matrix,
                    anchors,
                    rms: r.rms,
                });
            }
        }
        self.snapshots.push(next.bits());
        self.rooms.push(next);
    }

    pub fn taught(&self, t: &Triple) -> bool {
        self.seen.contains(t)
    }

    pub fn teach(&mut self, lesson: &[Triple]) -> Result<usize, String> {
        // Train a local draft one example at a time, never optimize over the full history.
        // Existing sealed rooms are never reopened, including between curriculum phases.
        let mut drafts: Vec<OrientedCausalRoom> = Vec::new();
        let mut wrote = 0;
        for t in lesson {
            if self.taught(t) {
                continue;
            }
            if t.0 == t.2 || self.taught(&reverse(t)) {
                return Err(format!(
                    "oriented curriculum has conflicting direction: {t:?}"
                ));
            }
            let index = drafts
                .iter()
                .enumerate()
                .filter_map(|(i, r)| {
                    let flags = r.get(t).map(|s| s.is_some());
                    flags
                        .iter()
                        .any(|&present| present)
                        .then_some((i, flags.into_iter().filter(|&f| f).count()))
                })
                .max_by_key(|&(i, count)| (count, std::cmp::Reverse(i)))
                .map(|x| x.0);
            if let Some(i) = index {
                if let Some(update) = drafts[i].fit(t) {
                    drafts[i] = update;
                    self.seen.insert(t.clone());
                    wrote += 1;
                    continue;
                }
                // Physically seal the rejected parent before later samples can reach it.
                let sealed = drafts.remove(i);
                if sealed.facts.len() < CAPACITY {
                    self.conflicts += 1;
                }
                self.seal(sealed);
            }
            let room = OrientedCausalRoom::new(self.rooms.len() + drafts.len())
                .fit(t)
                .ok_or_else(|| format!("failed to fit new oriented fact: {t:?}"))?;
            self.seen.insert(t.clone());
            drafts.push(room);
            wrote += 1;
        }
        for room in drafts {
            self.seal(room);
        }
        self.verify()?;
        Ok(wrote)
    }

    pub(crate) fn bindings(&self) -> impl Iterator<Item = (usize, &Triple, [Vec3; 3])> {
        self.rooms.iter().enumerate().flat_map(|(id, room)| {
            room.facts
                .iter()
                .map(move |t| (id, t, room.get(t).map(Option::unwrap)))
        })
    }

    pub fn role_frames(&self) -> impl Iterator<Item = RoleFrame<'_>> + Clone {
        self.rooms
            .iter()
            .enumerate()
            .map(|(id, room)| RoleFrame::from_oriented(id, &room.slots, &room.facts))
    }

    pub fn evidence(
        &self,
        a: &str,
        v: &str,
        b: &str,
    ) -> Result<Option<Evidence>, DirectionConflict> {
        if a == b {
            return Ok(None);
        }
        let mut best: Option<(usize, Evidence)> = None;
        for (a0, b0) in [(a.min(b), a.max(b)), (a.max(b), a.min(b))] {
            let t = (a0.into(), v.into(), b0.into());
            let sign = if a0 == a { 1.0 } else { -1.0 };
            let add = |best: &mut Option<(usize, Evidence)>,
                       x: [Vec3; 3],
                       i: usize,
                       link: Option<&Link>| {
                if !self.rooms[i].aligned(x) {
                    return true;
                }
                let mut support = [false; 2];
                let mut role_anchors = [None; 3];
                let mut proof = Vec::new();
                let facts = self.rooms[i]
                    .facts
                    .iter()
                    .chain(link.into_iter().flat_map(|l| {
                        self.rooms[if l.from == i { l.into } else { l.from }]
                            .facts
                            .iter()
                    }));
                let mut exact = false;
                for fact in facts {
                    if fact == &t {
                        exact = true;
                    }
                    let flags: [bool; 3] = std::array::from_fn(|k| names(&t)[k] == names(fact)[k]);
                    support[0] |= flags[0] && flags[1];
                    support[1] |= flags[1] && flags[2];
                    for (role, present) in flags.into_iter().enumerate() {
                        if present {
                            role_anchors[role].get_or_insert(fact);
                        }
                    }
                    if flags[1] && (flags[0] || flags[2]) && !proof.contains(&fact) {
                        proof.push(fact);
                    }
                }
                let rank = match support {
                    [true, true] if exact => 3,
                    [true, true] => 2,
                    [true, false] | [false, true] => {
                        let other = if support[0] { 2 } else { 0 };
                        let Some(anchor) = role_anchors[other] else {
                            return true;
                        };
                        proof.push(anchor);
                        1
                    }
                    [false, false] => return true,
                };
                let s = signed(x);
                if s < 0.1 || !s.is_finite() {
                    return true;
                }
                assert!((s + signed([x[2], x[1], x[0]])).abs() < 1e-12);
                if best.as_ref().is_some_and(|(_, e)| e.score.signum() != sign) {
                    return false;
                }
                if best
                    .as_ref()
                    .is_none_or(|(r, e)| (rank, s) > (*r, e.score.abs()))
                {
                    let geometry = link.map_or_else(
                        || format!("定向房#{i}"),
                        |l| {
                            format!(
                                "定向房#{}↔#{} 锚点={:?} RMS={:.3e}",
                                l.from, l.into, l.anchors, l.rms
                            )
                        },
                    );
                    *best = Some((
                        rank,
                        Evidence {
                            score: sign * s,
                            bridge_error: link.map(|l| orthogonality(&l.rotation)),
                            trace: format!("Rank {rank} {geometry}；见证 {proof:?}"),
                        },
                    ));
                }
                true
            };
            for (i, room) in self.rooms.iter().enumerate() {
                if let [Some(a), Some(v), Some(b)] = room.get(&t) {
                    if !add(&mut best, [a, v, b], i, None) {
                        return Err(DirectionConflict);
                    }
                }
            }
            for l in &self.links {
                for (i, j, r) in [
                    (l.into, l.from, l.rotation),
                    (l.from, l.into, mat3x3_transpose(&l.rotation)),
                ] {
                    let local = self.rooms[i].get(&t);
                    if local.iter().flatten().count() != 2 {
                        continue;
                    }
                    let foreign = self.rooms[j].get(&t);
                    let x = std::array::from_fn(|k| {
                        local[k].or_else(|| foreign[k].map(|e| mat3x3_mul_vec3(&r, e)))
                    });
                    if let [Some(a), Some(v), Some(b)] = x {
                        if !add(&mut best, [a, v, b], i, Some(l)) {
                            return Err(DirectionConflict);
                        }
                    }
                }
            }
        }
        Ok(best.map(|(_, e)| e))
    }

    pub fn counts(&self) -> (usize, usize) {
        (self.rooms.len(), self.links.len())
    }
    pub fn conflict_count(&self) -> usize {
        self.conflicts
    }
    pub fn bridge_error(&self) -> f64 {
        self.links
            .iter()
            .map(|l| orthogonality(&l.rotation))
            .fold(0.0, f64::max)
    }

    fn verify(&self) -> Result<(), String> {
        if self.snapshots.len() != self.rooms.len()
            || self
                .rooms
                .iter()
                .zip(&self.snapshots)
                .any(|(r, s)| !r.valid() || r.bits() != *s)
            || self.bridge_error() >= 1e-12
        {
            Err("sealed oriented room/bridge drifted or lost margin".into())
        } else {
            Ok(())
        }
    }

    pub fn bits(&self) -> Vec<u64> {
        let mut bits = vec![
            self.conflicts as u64,
            self.rooms.len() as u64,
            self.links.len() as u64,
        ];
        bits.extend(self.rooms.iter().flat_map(OrientedCausalRoom::bits));
        for l in &self.links {
            bits.extend([
                l.from as u64,
                l.into as u64,
                l.rms.to_bits(),
                l.anchors.len() as u64,
            ]);
            for (i, word) in &l.anchors {
                bits.extend([*i as u64, word.len() as u64]);
                bits.extend(word.bytes().map(u64::from));
            }
            bits.extend(l.rotation.iter().flatten().map(|x| x.to_bits()));
        }
        bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn t(a: &str, v: &str, b: &str) -> Triple {
        (a.into(), v.into(), b.into())
    }

    #[test]
    fn analytic_hemisphere_gradient_and_rotation_equivariance() {
        assert!(gradient_error() < 1e-7);
        let x = [[0.4, 0.2, 0.1], [0.3, 0.1, 0.9], [0.1, 0.5, 0.2]];
        let axes = OrientedCausalRoom::new(3).axes;
        let r = cayley_so3([0.2, 0.1, -0.7]);
        let rotate = |v| mat3x3_mul_vec3(&r, v);
        let (l, g) = loss_gradient(axes, x);
        let (l2, g2) = loss_gradient(axes.map(rotate), x.map(rotate));
        assert!((l - l2).abs() < 1e-12);
        assert!(g
            .into_iter()
            .zip(g2)
            .all(|(p, q)| norm3(sub3(rotate(p), q)) < 1e-12));
    }

    #[test]
    fn shared_entities_raise_single_witness_rank_but_unrelated_actions_stay_unknown() {
        let mut rooms = OrientedRooms::default();
        // Put all three words of each negative in a room using role overlaps,
        // without ever observing the queried verb with either queried participant.
        rooms
            .teach(&[
                t("火炉", "烘干", "毛巾"),
                t("台灯", "照亮", "毛巾"),
                t("台灯", "照亮", "书页"),
                t("水滴", "打湿", "毛巾"),
                t("阵风", "吹干", "毛巾"),
                t("阵风", "吹散", "砂粒"),
                t("火炉", "烘干", "衣服"),
                t("石块", "压住", "报纸"),
            ])
            .unwrap();
        assert!(rooms.rooms.iter().any(|r| r
            .get(&t("火炉", "吹散", "衣服"))
            .iter()
            .all(Option::is_some)));
        assert!(rooms.rooms.iter().any(|r| r
            .get(&t("水滴", "烘干", "书页"))
            .iter()
            .all(Option::is_some)));
        for (a, v, b) in [
            ("玻璃", "凝结", "月光"),
            ("火炉", "吹散", "衣服"),
            ("水滴", "烘干", "书页"),
        ] {
            for (x, y) in [(a, b), (b, a)] {
                let proof = rooms.evidence(x, v, y).unwrap();
                assert!(proof.is_none());
                assert_eq!(proof.map_or(0.0, |p| p.score).to_bits(), 0);
            }
        }
        let forward = rooms.evidence("火炉", "烘干", "书页").unwrap().unwrap();
        assert!(forward.trace.starts_with("Rank 1"));
        assert_eq!(
            (-forward.score).to_bits(),
            rooms
                .evidence("书页", "烘干", "火炉")
                .unwrap()
                .unwrap()
                .score
                .to_bits()
        );
        let exact = rooms.evidence("火炉", "烘干", "毛巾").unwrap().unwrap();
        assert!(exact.trace.starts_with("Rank 3"));
    }

    #[test]
    fn conflicting_room_directions_do_not_choose_the_higher_score() {
        let pos = t("甲", "推开", "乙");
        let neg = reverse(&pos);
        let mut rooms = OrientedRooms::default();
        rooms.seal(OrientedCausalRoom::new(0).fit(&pos).unwrap());
        rooms.seal(OrientedCausalRoom::new(1).fit(&neg).unwrap());
        assert!(rooms.evidence("甲", "推开", "乙").is_err());
        assert!(rooms.evidence("乙", "推开", "甲").is_err());
    }

    #[test]
    fn holds_sign_for_unseen_crosses_and_keeps_sealed_room_on_role_conflict() {
        let (mut rooms, v) = (OrientedRooms::default(), "推动");
        let train = [t("甲", v, "丁"), t("乙", v, "丙"), t("甲", v, "戊")];
        assert_eq!(rooms.teach(&train).unwrap(), 3);
        let s = rooms.evidence("甲", v, "丙").unwrap().unwrap().score;
        assert!(s > 0.1);
        assert_eq!(
            (-s).to_bits(),
            rooms
                .evidence("丙", v, "甲")
                .unwrap()
                .unwrap()
                .score
                .to_bits()
        );
        let sealed = rooms.rooms[0].bits();
        let other = [t("甲", v, "己"), t("己", v, "戊"), t("乙", v, "丁")];
        assert_eq!(rooms.teach(&other).unwrap(), 3);
        assert!(rooms.conflict_count() > 0);
        assert_eq!(rooms.rooms[0].bits(), sealed);
        assert!(rooms.bridge_error() < 1e-12);
        assert!(rooms.evidence("辛", v, "丙").unwrap().is_none());
    }
}
