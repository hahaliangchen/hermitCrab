//! Online, margin-protected three-dimensional action rooms and read-only SO(3) links.
use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::{cross3, dot3, mat3x3_mul_vec3, mat3x3_transpose, norm3, unit3, FastRng};
use crate::school_grade1::{cayley_so3, scale3, sub3};

use super::room_rotation::{orthogonality, Mat3, Pair, RotationFit, Vec3};
use super::sensory_textbooks::Triple;

const CAPACITY: usize = 8;
const NEW_MARGIN: f64 = 1.0;
const RETAIN_MARGIN: f64 = 0.95;

#[derive(Clone, Default)]
struct ActionCell {
    entities: BTreeMap<String, Vec3>,
    verbs: BTreeMap<String, Vec3>,
    facts: BTreeSet<Triple>,
    frozen: bool,
}

impl ActionCell {
    fn related(&self, a: &str, v: &str, b: &str) -> usize {
        usize::from(self.entities.contains_key(a))
            + usize::from(self.entities.contains_key(b))
            + usize::from(self.verbs.contains_key(v))
    }

    fn snapshot(&self) -> Vec<u64> {
        let mut bits = vec![
            u64::from(self.frozen),
            self.entities.len() as u64,
            self.verbs.len() as u64,
        ];
        for (word, vector) in self.entities.iter().chain(&self.verbs) {
            bits.extend(std::iter::once(word.len() as u64).chain(word.bytes().map(u64::from)));
            bits.extend(vector.map(f64::to_bits));
        }
        for (a, v, b) in &self.facts {
            for word in [a, v, b] {
                bits.extend(std::iter::once(word.len() as u64).chain(word.bytes().map(u64::from)));
            }
        }
        bits
    }

    fn try_write(&self, triple: &Triple) -> Option<Self> {
        assert!(!self.frozen);
        let (a, v, b) = triple;
        if a == b || self.facts.len() >= CAPACITY {
            return None;
        }
        let mut candidate = self.clone();
        candidate.ensure(a, v, b);
        for _ in 0..160 {
            if candidate.score(a, v, b) >= NEW_MARGIN {
                break;
            }
            let (_, ga, gv, gb) = candidate.loss_and_grad(a, v, b, true);
            let update = |slot: &mut Vec3, gradient| {
                *slot = sub3(*slot, scale3(gradient, 0.16));
                let norm = norm3(*slot);
                if norm > 2.0 {
                    *slot = scale3(*slot, 2.0 / norm);
                }
            };
            update(candidate.entities.get_mut(a).unwrap(), ga);
            update(candidate.verbs.get_mut(v).unwrap(), gv);
            update(candidate.entities.get_mut(b).unwrap(), gb);
        }
        if candidate.score(a, v, b) < NEW_MARGIN
            || self.facts.iter().any(|(a, v, b)| {
                // Preserve the teaching margin, and never accept a cumulative fall below it.
                candidate.score(a, v, b) < RETAIN_MARGIN
            })
        {
            return None;
        }
        candidate.facts.insert(triple.clone());
        Some(candidate)
    }

    fn try_pinned(&self, triple: &Triple, pinned: [bool; 3]) -> Option<Self> {
        if self.frozen || self.facts.len() >= CAPACITY || triple.0 == triple.2 {
            return None;
        }
        let (a, v, b) = triple;
        let mut next = self.clone();
        next.ensure(a, v, b);
        for _ in 0..160 {
            if next.score(a, v, b) >= NEW_MARGIN {
                break;
            }
            let (_, ga, gv, gb) = next.loss_and_grad(a, v, b, true);
            let update = |x: &mut Vec3, g: Vec3| {
                *x = sub3(*x, scale3(g, 0.16));
                let n = norm3(*x);
                if n > 2.0 {
                    *x = scale3(*x, 2.0 / n);
                }
            };
            if !pinned[0] {
                update(next.entities.get_mut(a)?, ga);
            }
            if !pinned[1] {
                update(next.verbs.get_mut(v)?, gv);
            }
            if !pinned[2] {
                update(next.entities.get_mut(b)?, gb);
            }
        }
        if next.score(a, v, b) < NEW_MARGIN
            || self
                .facts
                .iter()
                .any(|(x, p, y)| next.score(x, p, y) < RETAIN_MARGIN)
        {
            return None;
        }
        next.facts.insert(triple.clone());
        Some(next)
    }

    fn seed_from(&mut self, source: &Self, triple: &Triple, frame: &Mat3) {
        let (a, v, b) = triple;
        for key in [a, b] {
            if let Some(&vector) = source.entities.get(key) {
                self.entities
                    .insert(key.clone(), mat3x3_mul_vec3(frame, vector));
            }
        }
        if let Some(&vector) = source.verbs.get(v) {
            self.verbs.insert(v.clone(), mat3x3_mul_vec3(frame, vector));
        }
    }
}

struct Link {
    from: usize,
    to: usize,
    transform: Mat3,
    anchors: usize,
    rms: f64,
}

type ScoreFallback<'a> = dyn Fn(&str, &str, &str) -> f64 + 'a;

#[derive(Default)]
pub(crate) struct MultiCausal3DRooms<'a> {
    overlay: Option<(&'a MultiCausal3DRooms<'a>, &'a ScoreFallback<'a>)>,
    review_inputs: Option<&'a BTreeSet<Triple>>,
    overlap_hit: Option<&'a std::cell::RefCell<Option<Triple>>>,
    cells: Vec<ActionCell>,
    snapshots: Vec<Vec<u64>>,
    links: Vec<Link>,
    seen: BTreeSet<Triple>,
}

impl<'a> MultiCausal3DRooms<'a> {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn seal(&mut self, mut cell: ActionCell) {
        cell.frozen = true;
        self.snapshots.push(cell.snapshot());
        self.cells.push(cell);
    }

    pub(super) fn train(&mut self, examples: &[Triple]) -> Result<(), String> {
        assert!(self.cells.is_empty());
        let mut current = ActionCell::default();
        let mut rng = FastRng::new(0x43415553414c);
        let mut rejected_writes = 0;
        for triple in ELEMENTARY_PHYSICS
            .iter()
            .map(|&(a, v, b)| (a.into(), v.into(), b.into()))
            .chain(examples.iter().cloned())
        {
            if self.seen.contains(&triple) {
                continue;
            }
            let (a, v, b) = &triple;
            if current.facts.is_empty() || current.related(a, v, b) > 0 {
                if let Some(next) = current.try_write(&triple) {
                    current = next;
                    self.seen.insert(triple);
                    continue;
                }
                rejected_writes += usize::from(!current.facts.is_empty());
            }
            if !current.facts.is_empty() {
                self.seal(std::mem::take(&mut current));
            }
            if let Some(source) = self
                .cells
                .iter()
                .filter(|r| r.related(a, v, b) > 0)
                .max_by_key(|r| r.related(a, v, b))
            {
                let frame = cayley_so3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
                current.seed_from(source, &triple, &frame);
            }
            current = current
                .try_write(&triple)
                .or_else(|| ActionCell::default().try_write(&triple))
                .ok_or_else(|| format!("cannot learn direction {triple:?} in a fresh room"))?;
            self.seen.insert(triple);
        }
        if !current.facts.is_empty() {
            self.seal(current);
        }
        self.build_links();
        self.verify()?;
        let retained = self
            .cells
            .iter()
            .map(|r| {
                r.facts
                    .iter()
                    .filter(|(a, v, b)| r.score(a, v, b) >= RETAIN_MARGIN)
                    .count()
            })
            .sum::<usize>();
        let routed = self
            .seen
            .iter()
            .filter(|(a, v, b)| self.score(a, v, b) > 0.0)
            .count();
        let max_orth = self
            .links
            .iter()
            .map(|link| orthogonality(&link.transform))
            .fold(0.0, f64::max);
        println!("[MultiCausal] {} rooms, {} write conflicts/capacity splits, {} trusted links (max SO(3) error {max_orth:.3e}); margin retained {retained}/{}, routed {routed}/{}", self.cells.len(), rejected_writes, self.links.len(), self.seen.len(), self.seen.len());
        Ok(())
    }

    fn build_links(&mut self) {
        for (to, destination) in self.cells.iter().enumerate() {
            for (from, source) in self.cells[..to].iter().enumerate() {
                let pairs = Self::common(source, destination);
                let Some(fit) = RotationFit::fit(&pairs) else {
                    continue;
                };
                if fit.rms > 0.20 || fit.worst > 0.30 {
                    continue;
                }
                self.links.push(Link {
                    from,
                    to,
                    transform: fit.matrix,
                    anchors: pairs.len(),
                    rms: fit.rms,
                });
            }
        }
    }

    fn common(a: &ActionCell, b: &ActionCell) -> Vec<Pair> {
        a.entities
            .iter()
            .filter_map(|(word, &v)| Some((v, *b.entities.get(word)?)))
            .chain(
                a.verbs
                    .iter()
                    .filter_map(|(word, &v)| Some((v, *b.verbs.get(word)?))),
            )
            .collect()
    }

    pub(super) fn with_fallback<'b>(
        &'b self,
        fallback: &'b ScoreFallback<'b>,
    ) -> MultiCausal3DRooms<'b> {
        MultiCausal3DRooms {
            overlay: Some((self, fallback)),
            ..MultiCausal3DRooms::default()
        }
    }

    pub(super) fn for_review_exam<'b>(
        &'b self,
        inputs: &'b BTreeSet<Triple>,
        score: &'b ScoreFallback<'b>,
    ) -> MultiCausal3DRooms<'b> {
        let mut probe = self.with_fallback(score);
        probe.review_inputs = Some(inputs);
        probe
    }

    pub(super) fn capture_review_overlap(&mut self, hit: &'a std::cell::RefCell<Option<Triple>>) {
        self.overlap_hit = Some(hit);
    }

    pub(super) fn room_count(&self) -> usize {
        self.cells.len()
    }

    /// A disposable inference overlay, never an insertion into a sealed action cell.
    pub(super) fn context_score(
        &self,
        a: &str,
        v: &str,
        b: &str,
        locate: &impl Fn(&str, &[(String, Vec3)]) -> Option<(Vec3, String)>,
    ) -> Option<(f64, String)> {
        if a == b {
            return None;
        }
        let (a, b, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
        let mut accepted: Option<(f64, String)> = None;
        for (i, cell) in self
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.related(a, v, b) == 2)
        {
            let lookup = |word: &str, map: &BTreeMap<String, Vec3>| {
                map.get(word).map(|&x| (x, None)).or_else(|| {
                    let observed = map.iter().map(|(k, v)| (k.clone(), *v)).collect::<Vec<_>>();
                    locate(word, &observed).map(|(x, trace)| (x, Some(trace)))
                })
            };
            let (Some((x, xt)), Some((y, yt)), Some((z, zt))) = (
                lookup(a, &cell.entities),
                lookup(v, &cell.verbs),
                lookup(b, &cell.entities),
            ) else {
                continue;
            };
            let s = dot3(cross3(x, z), y) * sign;
            if s.abs() <= 0.1 || !s.is_finite() {
                continue;
            }
            let trace = format!("physical room #{i}; {}", xt.or(yt).or(zt)?);
            if accepted
                .as_ref()
                .is_some_and(|(previous, _)| previous.signum() != s.signum())
            {
                return None;
            }
            if accepted
                .as_ref()
                .is_none_or(|(previous, _)| previous.abs() < s.abs())
            {
                accepted = Some((s, trace));
            }
        }
        accepted
    }

    pub(super) fn score(&self, a: &str, v: &str, b: &str) -> f64 {
        if let Some((original, fallback)) = self.overlay {
            if self.review_inputs.is_some() {
                return fallback(a, v, b);
            }
            let s = original.score(a, v, b);
            return if s == 0.0 { fallback(a, v, b) } else { s };
        }
        self.resolve(a, v, b).map_or(0.0, |(s, _)| s)
    }

    fn resolve(&self, a: &str, v: &str, b: &str) -> Option<(f64, bool)> {
        if a == b {
            return None;
        }
        // Canonicalize before routing so the same rooms and transports are used in both directions.
        let (a, b, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
        let known = |r: &ActionCell| {
            r.facts
                .iter()
                .any(|(x, p, y)| p == v && ((x == a && y == b) || (x == b && y == a)))
        };
        if let Some(room) = self
            .cells
            .iter()
            .filter(|r| r.related(a, v, b) == 3)
            .max_by_key(|r| {
                let related = r
                    .facts
                    .iter()
                    .filter(|(x, p, y)| p == v && (x == a || x == b || y == a || y == b))
                    .count();
                (known(r), related)
            })
        {
            return Some((sign * room.score(a, v, b), false));
        }

        let mut best: Option<((usize, usize, f64), f64)> = None;
        for link in &self.links {
            for (destination, source, transform) in [
                (&self.cells[link.to], &self.cells[link.from], link.transform),
                (
                    &self.cells[link.from],
                    &self.cells[link.to],
                    mat3x3_transpose(&link.transform),
                ),
            ] {
                let local = destination.related(a, v, b);
                if local == 0 {
                    continue;
                }
                let project =
                    |left: &BTreeMap<String, Vec3>, right: &BTreeMap<String, Vec3>, word: &str| {
                        left.get(word)
                            .copied()
                            .or_else(|| right.get(word).map(|&x| mat3x3_mul_vec3(&transform, x)))
                    };
                let (Some(ea), Some(ev), Some(eb)) = (
                    project(&destination.entities, &source.entities, a),
                    project(&destination.verbs, &source.verbs, v),
                    project(&destination.entities, &source.entities, b),
                ) else {
                    continue;
                };
                let rank = (local, link.anchors, -link.rms);
                if best.as_ref().is_none_or(|(old, _)| rank > *old) {
                    best = Some((rank, sign * dot3(cross3(ea, eb), ev)));
                }
            }
        }
        best.map(|(_, score)| (score, true))
    }

    pub(super) fn saw(&self, a: &str, v: &str, b: &str) -> bool {
        if let Some((original, _)) = self.overlay {
            if original.saw(a, v, b) {
                return true;
            }
            if self
                .review_inputs
                .is_some_and(|rows| rows.contains(&(a.into(), v.into(), b.into())))
            {
                if let Some(hit) = self.overlap_hit {
                    *hit.borrow_mut() = Some((a.into(), v.into(), b.into()));
                }
                return true;
            }
            return false;
        }
        self.seen.contains(&(a.into(), v.into(), b.into()))
    }

    pub(super) fn room_for_verb(&self, verb: &str) -> Option<usize> {
        self.cells
            .iter()
            .position(|room| room.verbs.contains_key(verb))
    }

    pub(super) fn bridge_used(&self, a: &str, v: &str, b: &str) -> bool {
        self.resolve(a, v, b).is_some_and(|(_, bridge)| bridge)
    }

    pub(super) fn verify(&self) -> Result<(), &'static str> {
        if self.snapshots.len() != self.cells.len()
            || self
                .cells
                .iter()
                .zip(&self.snapshots)
                .any(|(r, s)| !r.frozen || r.snapshot() != *s)
        {
            return Err("sealed causal cell changed after split");
        }
        if self
            .links
            .iter()
            .any(|link| orthogonality(&link.transform) > 1e-10)
        {
            return Err("causal bridge left SO(3)");
        }
        Ok(())
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        let mut bits = vec![self.cells.len() as u64, self.links.len() as u64];
        for cell in &self.cells {
            bits.extend(cell.snapshot());
        }
        for link in &self.links {
            bits.extend([
                link.from as u64,
                link.to as u64,
                link.anchors as u64,
                link.rms.to_bits(),
            ]);
            bits.extend(link.transform.iter().flatten().map(|x| x.to_bits()));
        }
        bits
    }

    pub(super) fn check_gradient() -> f64 {
        ActionCell::check_gradient()
    }
}

pub(crate) struct RoleFrame<'a> {
    pub id: usize,
    cell: Option<&'a ActionCell>,
    oriented: Option<(&'a [BTreeMap<String, Vec3>; 3], &'a BTreeSet<Triple>)>,
}

impl<'a> RoleFrame<'a> {
    pub(crate) fn from_oriented(
        id: usize,
        maps: &'a [BTreeMap<String, Vec3>; 3],
        facts: &'a BTreeSet<Triple>,
    ) -> Self {
        Self {
            id,
            cell: None,
            oriented: Some((maps, facts)),
        }
    }
    pub(crate) fn roles(&self, slot: usize) -> BTreeMap<&'a str, (Vec3, &'a Triple)> {
        let (map, facts) = if let Some((maps, facts)) = self.oriented {
            (&maps[slot], facts)
        } else {
            let c = self.cell.unwrap();
            (if slot == 1 { &c.verbs } else { &c.entities }, &c.facts)
        };
        let mut result = BTreeMap::new();
        for t in facts {
            let word = [&t.0, &t.1, &t.2][slot];
            result.entry(word.as_str()).or_insert((map[word], t));
        }
        result
    }
}

/// Append-only review overlay. It does not participate in the original school's routing.
pub(crate) struct ReviewPhysics<'a> {
    base: &'a MultiCausal3DRooms<'static>,
    rooms: MultiCausal3DRooms<'static>,
}

impl<'a> ReviewPhysics<'a> {
    pub(crate) fn new(base: &'a MultiCausal3DRooms<'static>) -> Self {
        Self {
            base,
            rooms: MultiCausal3DRooms::new(),
        }
    }

    pub(crate) fn taught(&self, (a, v, b): &Triple) -> bool {
        self.base.saw(a, v, b) || self.rooms.saw(a, v, b)
    }

    fn cell(&self, id: usize) -> &ActionCell {
        let n = self.base.cells.len();
        if id < n {
            &self.base.cells[id]
        } else {
            &self.rooms.cells[id - n]
        }
    }

    fn seal(&mut self, cell: ActionCell) {
        let id = self.base.cells.len() + self.rooms.cells.len();
        let links = (0..id)
            .filter_map(|from| {
                let evidence = MultiCausal3DRooms::common(self.cell(from), &cell);
                let fit = RotationFit::fit(&evidence)?;
                (fit.rms <= 0.20 && fit.worst <= 0.30 && orthogonality(&fit.matrix) < 1e-12)
                    .then_some(Link {
                        from,
                        to: id,
                        transform: fit.matrix,
                        anchors: evidence.len(),
                        rms: fit.rms,
                    })
            })
            .collect::<Vec<_>>();
        self.rooms.seal(cell);
        self.rooms.links.extend(links);
    }

    pub(crate) fn teach(&mut self, lesson: &[Triple]) -> Result<usize, String> {
        let donor = self
            .base
            .cells
            .iter()
            .chain(&self.rooms.cells)
            .max_by_key(|r| {
                lesson
                    .iter()
                    .map(|(a, v, b)| r.related(a, v, b))
                    .sum::<usize>()
            })
            .cloned();
        let angle = (self.rooms.room_count() as f64 + 1.) * 0.21;
        let frame = cayley_so3([angle, -0.37 * angle, 0.23 * angle]);
        let attempt = |current: &ActionCell, triple: &Triple| -> Option<ActionCell> {
            let (a, v, b) = triple;
            let mut seeded = current.clone();
            let mut pinned = [false; 3];
            if let Some(source) = &donor {
                for (i, key) in [a, b].into_iter().enumerate() {
                    if let Some(&x) = source.entities.get(key) {
                        seeded
                            .entities
                            .entry(key.clone())
                            .or_insert_with(|| mat3x3_mul_vec3(&frame, x));
                        pinned[2 * i] = true;
                    }
                }
                if let Some(&x) = source.verbs.get(v) {
                    seeded
                        .verbs
                        .entry(v.clone())
                        .or_insert_with(|| mat3x3_mul_vec3(&frame, x));
                    pinned[1] = true;
                }
            }
            seeded
                .try_pinned(triple, pinned)
                .or_else(|| current.try_write(triple))
        };

        let mut current = ActionCell::default();
        let mut writes = 0;
        for triple in lesson {
            if self.taught(triple) {
                continue;
            }
            let (a, v, b) = triple;
            if self.taught(&(b.clone(), v.clone(), a.clone())) {
                return Err(format!(
                    "opposite directions in teacher evidence: {triple:?}"
                ));
            }
            if !current.facts.is_empty() && current.related(a, v, b) > 0 {
                if let Some(update) = attempt(&current, triple) {
                    current = update;
                    self.rooms.seen.insert(triple.clone());
                    writes += 1;
                    continue;
                }
            }
            if !current.facts.is_empty() {
                self.seal(std::mem::take(&mut current));
            }
            current = attempt(&current, triple)
                .ok_or_else(|| format!("review causal room cannot fit {triple:?}"))?;
            self.rooms.seen.insert(triple.clone());
            writes += 1;
        }
        if !current.facts.is_empty() {
            self.seal(current);
        }
        self.rooms.verify()?;
        Ok(writes)
    }

    /// Return the new evidence only where the old brain does not have a confident direction.
    pub(crate) fn evidence(&self, a: &str, v: &str, b: &str) -> (f64, Option<f64>) {
        let baseline = self.base.resolve(a, v, b).unwrap_or((0., false));
        if a == b {
            return (0., None);
        }
        if baseline.0.abs() >= 0.1 {
            let err = baseline.1.then(|| {
                self.base
                    .links
                    .iter()
                    .map(|l| orthogonality(&l.transform))
                    .fold(0., f64::max)
            });
            return (baseline.0, err);
        }
        let (a, b, sign) = if a < b { (a, b, 1.) } else { (b, a, -1.) };
        let explicit = |r: &ActionCell| {
            r.facts
                .iter()
                .any(|(x, p, y)| p == v && ((x == a && y == b) || (x == b && y == a)))
        };
        if let Some(room) = self.rooms.cells.iter().find(|r| explicit(r)) {
            return (sign * room.score(a, v, b), None);
        }
        // A direction score can extrapolate the sign only when both roles have
        // positive evidence for this verb. A coincidental orientation is not knowledge.
        let role_evidence = |a: &str, b: &str| {
            let mut agent = false;
            let mut patient = false;
            for (x, _, y) in self
                .base
                .seen
                .iter()
                .chain(&self.rooms.seen)
                .filter(|(_, p, _)| p == v)
            {
                agent |= x == a;
                patient |= y == b;
            }
            agent && patient
        };
        let mut accepted: Option<(f64, Option<f64>)> = None;
        let mut add = |s: f64, e: Option<f64>| {
            if !s.is_finite() || s.abs() < 0.1 {
                return true;
            }
            if !if s * sign > 0. {
                role_evidence(a, b)
            } else {
                role_evidence(b, a)
            } {
                return true;
            }
            if accepted.is_some_and(|prev| prev.0.signum() != s.signum()) {
                return false;
            }
            if accepted.is_none_or(|prev| prev.0.abs() < s.abs()) {
                accepted = Some((s, e));
            }
            true
        };
        for r in &self.rooms.cells {
            if r.related(a, v, b) == 3 && !add(sign * r.score(a, v, b), None) {
                return (0., None);
            }
        }
        for l in &self.rooms.links {
            let dest = self.cell(l.to);
            let from = self.cell(l.from);
            for (x, y, r) in [
                (dest, from, l.transform),
                (from, dest, mat3x3_transpose(&l.transform)),
            ] {
                if x.related(a, v, b) != 2 {
                    continue;
                }
                let slot = |id, dst: &BTreeMap<String, Vec3>, src: &BTreeMap<String, Vec3>| {
                    dst.get(id)
                        .copied()
                        .or_else(|| src.get(id).map(|&e| mat3x3_mul_vec3(&r, e)))
                };
                let (Some(ea), Some(ev), Some(eb)) = (
                    slot(a, &x.entities, &y.entities),
                    slot(v, &x.verbs, &y.verbs),
                    slot(b, &x.entities, &y.entities),
                ) else {
                    continue;
                };
                if !add(sign * dot3(cross3(ea, eb), ev), Some(orthogonality(&r))) {
                    return (0., None);
                }
            }
        }
        accepted.unwrap_or((0., None))
    }

    #[cfg(test)]
    pub(crate) fn projection_fixture(&mut self, rows: &[(&str, &str, &str, Vec3)]) {
        let mut cell = ActionCell::default();
        for &(a, v, b, x) in rows {
            cell.entities.insert(a.into(), x);
            cell.entities.insert(b.into(), [0., 1., 0.]);
            cell.verbs.insert(v.into(), [0., 0., 1.]);
            cell.facts.insert((a.into(), v.into(), b.into()));
        }
        self.rooms.seal(cell);
    }

    pub(crate) fn role_frames(&self) -> impl Iterator<Item = RoleFrame<'_>> + Clone {
        self.base
            .cells
            .iter()
            .chain(&self.rooms.cells)
            .enumerate()
            .map(|(id, cell)| RoleFrame {
                id,
                cell: Some(cell),
                oriented: None,
            })
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.rooms.room_count(), self.rooms.links.len())
    }
    pub(crate) fn bits(&self) -> Vec<u64> {
        self.rooms.bits()
    }
    pub(crate) fn bridge_error(&self) -> f64 {
        self.rooms
            .links
            .iter()
            .map(|link| orthogonality(&link.transform))
            .fold(0., f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_exam_rejects_both_directions_before_scoring() {
        use std::cell::RefCell;
        let base = MultiCausal3DRooms::new();
        let empty = BTreeSet::new();
        let first_pair = RefCell::new(Vec::new());
        let visit = |a: &str, v: &str, b: &str| {
            if first_pair.borrow().len() < 2 {
                first_pair
                    .borrow_mut()
                    .push((a.to_owned(), v.to_owned(), b.to_owned()));
            }
            0.0
        };
        super::super::causal_exam::evaluate(&base.for_review_exam(&empty, &visit)).unwrap();
        let items = first_pair.into_inner();
        assert_eq!(items.len(), 2);
        assert_eq!(
            items[0],
            (items[1].2.clone(), items[1].1.clone(), items[1].0.clone())
        );
        for item in items {
            let forbidden = BTreeSet::from([item.clone()]);
            let fail_if_scored =
                |_: &str, _: &str, _: &str| panic!("overlap was not checked first");
            let hit = RefCell::new(None);
            let mut guarded = base.for_review_exam(&forbidden, &fail_if_scored);
            guarded.capture_review_overlap(&hit);
            let err = super::super::causal_exam::evaluate(&guarded).unwrap_err();
            assert_eq!(*hit.borrow(), Some(item));
            assert!(err.starts_with("causal blind overlap:"));
        }
    }

    #[test]
    fn review_bridge_is_antisymmetric_and_duplicate_lessons_are_bit_stable() {
        let base = MultiCausal3DRooms::new();
        let mut rooms = ReviewPhysics::new(&base);
        let triple = |a: &str, b: &str| (a.to_owned(), "烘干".to_owned(), b.to_owned());
        let left = [
            triple("火炉", "毛巾"),
            triple("火炉", "手套"),
            triple("热风", "手套"),
        ];
        let right = [
            triple("热风", "纸张"),
            triple("火炉", "纸张"),
            triple("暖气", "毛巾"),
        ];
        assert_eq!(rooms.teach(&left).unwrap(), left.len());
        assert_eq!(rooms.teach(&right).unwrap(), right.len());
        let (s, err) = rooms.evidence("暖气", "烘干", "手套");
        assert!(s > 0.1 && err.is_some_and(|e| e < 1e-12));
        assert_eq!(
            (-s).to_bits(),
            rooms.evidence("手套", "烘干", "暖气").0.to_bits()
        );
        assert_eq!(rooms.evidence("手套", "烘干", "琉璃").0.to_bits(), 0);
        let snapshot = rooms.bits();
        assert_eq!(rooms.teach(&left).unwrap(), 0);
        assert_eq!(rooms.teach(&right).unwrap(), 0);
        assert_eq!(rooms.bits(), snapshot);
        assert!(base.cells.is_empty());
    }

    #[test]
    fn conflicting_writes_freeze_old_cell_and_preserve_its_margin() {
        let old = ("甲".into(), "搬".into(), "乙".into());
        let opposite = ("乙".into(), "搬".into(), "甲".into());
        let mut room = MultiCausal3DRooms::new();
        room.train(&[old.clone(), opposite]).unwrap();
        assert_eq!(
            room.cells.iter().filter(|r| r.facts.contains(&old)).count(),
            1
        );
        assert!(room.cells.iter().all(|r| r
            .facts
            .iter()
            .all(|(a, v, b)| r.score(a, v, b) >= RETAIN_MARGIN)));
        assert!(room.verify().is_ok());
    }

    #[test]
    fn query_transports_missing_slots_over_verified_bridge() {
        let mut first = ActionCell::default();
        first.entities.extend([
            ("甲".into(), [1.0, 0.0, 0.0]),
            ("锚".into(), [0.0, 1.0, 0.0]),
        ]);
        first.verbs.insert("动".into(), [0.0, 0.0, 1.0]);
        let mut second = ActionCell::default();
        let rotation = cayley_so3([0.2, 0.1, -0.3]);
        second
            .entities
            .insert("锚".into(), mat3x3_mul_vec3(&rotation, [0.0, 1.0, 0.0]));
        second
            .entities
            .insert("乙".into(), mat3x3_mul_vec3(&rotation, [0.0, 1.0, 0.0]));
        second
            .verbs
            .insert("动".into(), mat3x3_mul_vec3(&rotation, [0.0, 0.0, 1.0]));
        let mut room = MultiCausal3DRooms::new();
        room.seal(first);
        room.seal(second);
        room.build_links();
        assert!(room.bridge_used("甲", "动", "乙"));
        assert!((room.score("甲", "动", "乙") - 1.0).abs() < 1e-12);
        assert_eq!(room.score("甲", "动", "乙"), -room.score("乙", "动", "甲"));
        assert!(room.verify().is_ok());
    }
}

pub(super) const ELEMENTARY_PHYSICS: &[(&str, &str, &str)] = &[
    // Heat/Dry/Melt family (shared anchors connect 太阳/阳光/火焰/热风 -> 衣服/湿布/积雪/冰块/露珠!)
    ("太阳", "晒干", "衣服"),
    ("太阳", "晒干", "湿布"),
    ("阳光", "晒干", "湿布"),
    ("阳光", "烤干", "衣服"),
    ("太阳", "融化", "积雪"),
    ("火焰", "融化", "冰块"),
    ("火焰", "融化", "积雪"),
    ("火焰", "烤干", "湿布"),
    ("热风", "吹干", "露珠"),
    ("热风", "晒干", "露珠"),
    ("阳光", "吹干", "露珠"),
    // Weather / Nature family
    ("清水", "扑灭", "火焰"),
    ("雨水", "打湿", "泥土"),
    ("雨水", "打湿", "树叶"),
    ("大风", "吹落", "树叶"),
    ("大风", "吹散", "浓雾"),
    ("小猫", "抓住", "老鼠"),
    ("太阳", "照亮", "大地"),
];

impl ActionCell {
    fn seed_3d(key: &str, salt: u64) -> [f64; 3] {
        let mut h = 0xcbf29ce484222325_u64 ^ salt;
        for b in key.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        let mut rng = FastRng::new(h);
        scale3(
            unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
            0.35,
        )
    }

    fn ensure(&mut self, a: &str, v: &str, b: &str) {
        self.entities
            .entry(a.to_string())
            .or_insert_with(|| Self::seed_3d(a, 0x1111));
        self.entities
            .entry(b.to_string())
            .or_insert_with(|| Self::seed_3d(b, 0x1111));
        self.verbs
            .entry(v.to_string())
            .or_insert_with(|| Self::seed_3d(v, 0x2222));
    }

    /// Antisymmetric 3D scalar triple product: `s(A, V, B) = (e_A × e_B) · e_V`.
    pub(super) fn score(&self, a: &str, v: &str, b: &str) -> f64 {
        let (Some(&ea), Some(&ev), Some(&eb)) = (
            self.entities.get(a),
            self.verbs.get(v),
            self.entities.get(b),
        ) else {
            return 0.0;
        };
        dot3(cross3(ea, eb), ev)
    }

    /// Differentiable logistic loss + exact analytical gradients `(loss, g_ea, g_ev, g_eb)`.
    /// Trains BOTH positive `(A, V, B) -> +1` and reversed `(B, V, A) -> -1` (naturally identical gradient!).
    pub(super) fn loss_and_grad(
        &self,
        a: &str,
        v: &str,
        b: &str,
        label_pos: bool,
    ) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
        let ea = self.entities[a];
        let ev = self.verbs[v];
        let eb = self.entities[b];
        let s = dot3(cross3(ea, eb), ev);
        let y = if label_pos { 1.0 } else { -1.0 };
        let z = y * s;
        let loss = (-z).max(0.0) + (-z.abs()).exp().ln_1p();
        let ds = -y / (1.0 + z.exp());
        // d((ea x eb) . ev) / d(ea) = eb x ev
        // d((ea x eb) . ev) / d(eb) = ev x ea
        // d((ea x eb) . ev) / d(ev) = ea x eb
        let g_ea = scale3(cross3(eb, ev), ds);
        let g_eb = scale3(cross3(ev, ea), ds);
        let g_ev = scale3(cross3(ea, eb), ds);
        (loss, g_ea, g_ev, g_eb)
    }

    /// Exact central finite-difference gradient check (< 1e-7).
    pub(super) fn check_gradient() -> f64 {
        let mut room = Self::default();
        room.ensure("太阳", "晒干", "衣服");
        let (_, g_a, g_v, g_b) = room.loss_and_grad("太阳", "晒干", "衣服", true);
        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for (is_verb, key, ana) in [
            (false, "太阳", g_a),
            (true, "晒干", g_v),
            (false, "衣服", g_b),
        ] {
            for k in 0..3 {
                let map = if is_verb {
                    &mut room.verbs
                } else {
                    &mut room.entities
                };
                let base = map[key][k];
                map.get_mut(key).unwrap()[k] = base + eps;
                let lp = room.loss_and_grad("太阳", "晒干", "衣服", true).0;
                let map = if is_verb {
                    &mut room.verbs
                } else {
                    &mut room.entities
                };
                map.get_mut(key).unwrap()[k] = base - eps;
                let lm = room.loss_and_grad("太阳", "晒干", "衣服", true).0;
                let map = if is_verb {
                    &mut room.verbs
                } else {
                    &mut room.entities
                };
                map.get_mut(key).unwrap()[k] = base;
                let num = (lp - lm) / (2.0 * eps);
                let error = (num - ana[k]).abs();
                max_err = max_err.max(if error.is_finite() {
                    error
                } else {
                    f64::INFINITY
                });
            }
        }
        max_err
    }
}
