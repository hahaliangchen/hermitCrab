use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::math3d::{dot3, mat3x3_mul_vec3, norm3, unit3};
use crate::school_grade1::{add3, scale3, sub3, TextbookMemoryOrgan1};
use crate::school_grade4::room_rotation::{Mat3, Vec3};

use super::lexicon::TokenView;

pub(super) const MAX_ROOM: usize = 18;
const MAX_MACRO_ROOM: usize = 28;
const EDGE: f64 = 0.27;
const MAX_RESIDUAL: f64 = 0.24;
const IDENTITY: Mat3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

pub(crate) struct Graph<'a> {
    pub room_count: usize,
    pub names: &'a [String],
    pub df: Vec<u32>,
    word_to_id: &'a HashMap<String, u32>,
    pub neighbors: Vec<Vec<(usize, f64)>>,
    pub hubs: Vec<usize>,
    pub eligible: usize,
    pub edges: usize,
    /// Strong edges: syntagmatic only, paradigmatic only, or both.
    pub edge_sources: [usize; 3],
    max_room: usize,
    mass: HashMap<(usize, usize), f64>,
}

fn covered_substring(a: &str, b: &str, df: [u32; 2], support: u32) -> bool {
    (b.len() > a.len() && b.contains(a) && support == df[0])
        || (a.len() > b.len() && a.contains(b) && support == df[1])
}

fn key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

impl<'a> Graph<'a> {
    pub fn build(memory: &'a TextbookMemoryOrgan1) -> Self {
        let rows = memory
            .postings
            .iter()
            .map(|p| p.iter().map(|&(doc, _)| doc).collect())
            .collect::<Vec<_>>();
        Self::from_index(
            memory,
            &memory.id_to_word,
            &memory.word_to_id,
            &rows,
            true,
            None,
        )
    }

    pub fn segmented(memory: &TextbookMemoryOrgan1, view: &'a TokenView) -> Self {
        Self::from_index(memory, &view.names, &view.ids, &view.postings, false, None)
    }

    pub fn macro_graph(
        memory: &TextbookMemoryOrgan1,
        view: &'a TokenView,
        paradigms: &[(usize, usize, f64)],
    ) -> Self {
        Self::from_index(
            memory,
            &view.names,
            &view.ids,
            &view.postings,
            false,
            Some(paradigms),
        )
    }

    fn from_index(
        memory: &TextbookMemoryOrgan1,
        names: &'a [String],
        word_to_id: &'a HashMap<String, u32>,
        rows: &[Vec<u32>],
        legacy: bool,
        paradigms: Option<&[(usize, usize, f64)]>,
    ) -> Self {
        let df: Vec<_> = rows.iter().map(|p| p.len() as u32).collect();
        let n = memory.rooms.len() as f64;
        let ceiling = (3.0 / n.sqrt().max(1.0)).clamp(0.055, 0.90);
        let mut postings = vec![Vec::new(); memory.rooms.len()];
        let mut hubs = Vec::new();
        let mut eligible = 0;
        let mut redundant = vec![false; rows.len()];
        for (long, postings) in rows.iter().enumerate().filter(|_| legacy) {
            if postings.len() < 2 {
                continue;
            }
            let label = &names[long];
            if label.chars().count() != 2 {
                continue;
            }
            for c in label.chars() {
                if let Some(&short) = word_to_id.get(&c.to_string()) {
                    if &rows[short as usize] == postings {
                        redundant[short as usize] = true;
                    }
                }
            }
        }
        for (word, docs) in rows.iter().enumerate() {
            if docs.len() < 2 {
                continue;
            }
            if docs.len() as f64 > ceiling * n {
                hubs.push(word);
                continue;
            }
            if redundant[word] {
                continue;
            }
            eligible += 1;
            for (offset, &i) in docs.iter().enumerate() {
                let p = legacy.then(|| memory.postings[word][offset].1);
                postings[i as usize].push((word, p));
            }
        }
        hubs.sort_by_key(|&i| (std::cmp::Reverse(df[i]), i));
        let mut counts = HashMap::<_, (u32, f64)>::new();
        for doc in postings {
            for (i, &(a, x)) in doc.iter().enumerate() {
                for &(b, y) in &doc[..i] {
                    let entry = counts.entry((b, a)).or_default();
                    entry.0 += 1;
                    entry.1 += x
                        .zip(y)
                        .map_or(1.0, |(x, y)| 0.8 + 0.2 * dot3(x, y).max(0.0).powi(2));
                }
            }
        }
        let mut mass = HashMap::new();
        for ((a, b), (support, weighted)) in counts {
            if support < 2 {
                continue;
            }
            if !legacy && covered_substring(&names[a], &names[b], [df[a], df[b]], support) {
                continue;
            }
            let da = f64::from(df[a]);
            let db = f64::from(df[b]);
            let expected = da * db / n;
            // Keep recurring observations dominant; shrink by the independence baseline.
            let affinity = (weighted - 0.35 * expected).max(0.0) / (da * db).sqrt();
            if affinity > 0.0 {
                mass.insert((a, b), affinity);
            }
        }
        let mut sources = HashMap::new();
        if let Some(pairs) = paradigms {
            let allowed = |id: usize| (df[id] >= 2) && (f64::from(df[id]) <= ceiling * n);
            for &(a, b, fit) in pairs {
                // Same DF filter as co-occurrence; never connect nested surfaces.
                let w = 0.90 * fit;
                if a == b
                    || !allowed(a)
                    || !allowed(b)
                    || w < EDGE
                    || names[a].contains(&names[b])
                    || names[b].contains(&names[a])
                {
                    continue;
                }
                let pair = key(a, b);
                let syn = mass.entry(pair).or_default();
                sources.entry(pair).or_insert(1 + usize::from(*syn >= EDGE));
                *syn = syn.max(w);
            }
        }
        let mut edge_sources = [0; 3];
        let mut neighbors = vec![Vec::new(); names.len()];
        let mut edges = 0;
        for (&(a, b), &w) in &mass {
            if w >= EDGE {
                neighbors[a].push((b, w));
                neighbors[b].push((a, w));
                edges += 1;
                edge_sources[sources.get(&(a, b)).copied().unwrap_or(0)] += 1;
            }
        }
        for row in &mut neighbors {
            row.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        Self {
            room_count: memory.rooms.len(),
            names,
            word_to_id,
            df,
            neighbors,
            hubs,
            eligible,
            edges,
            edge_sources,
            max_room: if paradigms.is_some() {
                MAX_MACRO_ROOM
            } else {
                MAX_ROOM
            },
            mass,
        }
    }

    pub fn name(&self, id: usize) -> &str {
        &self.names[id]
    }
    pub fn id(&self, word: &str) -> Option<usize> {
        self.word_to_id.get(word).map(|&i| i as usize)
    }
    pub fn affinity(&self, a: usize, b: usize) -> f64 {
        if a == b {
            1.0
        } else {
            self.mass.get(&key(a, b)).copied().unwrap_or(0.0)
        }
    }

    fn motif(&self, seed: usize, neighbor: usize) -> Vec<usize> {
        let mut group = vec![seed, neighbor];
        for &(id, _) in self.neighbors[seed]
            .iter()
            .chain(&self.neighbors[neighbor])
            .take(48)
        {
            if group.len() >= 10 {
                break;
            }
            if group.contains(&id) {
                continue;
            }
            if group
                .iter()
                .all(|&member| self.affinity(id, member) >= EDGE)
            {
                group.push(id);
            }
        }
        // Add secondary contextual senses without requiring them to touch every
        // surface form of the core. The complete proposed room is still validated.
        let core = group.clone();
        let mut candidates = BTreeSet::new();
        for &id in &core {
            candidates.extend(self.neighbors[id].iter().map(|&(n, _)| n));
        }
        let mut extras = candidates
            .into_iter()
            .filter(|n| !core.contains(n))
            .filter_map(|n| {
                let score =
                    core.iter().map(|&w| self.affinity(n, w)).sum::<f64>() / core.len() as f64;
                let count = core
                    .iter()
                    .filter(|&&w| self.affinity(n, w) >= EDGE)
                    .count();
                (count * 2 >= core.len() && score >= EDGE).then_some((n, score))
            })
            .collect::<Vec<_>>();
        extras.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        group.extend(extras.into_iter().take(5).map(|(n, _)| n));
        group
    }
}

#[derive(Clone)]
pub(crate) struct DomainRoom {
    pub coords: BTreeMap<String, Vec3>,
    pub members: BTreeSet<usize>,
    pub mapping: Mat3,
    pub frozen: bool,
    landmarks: [usize; 3],
    pub residual: f64,
}

fn signature(g: &Graph<'_>, landmarks: [usize; 3], word: usize) -> Vec3 {
    let [a, b, c] = landmarks.map(|i| g.affinity(word, i));
    [0.35 + (a + b + c) / 3.0, 0.64 * (b - a), 0.64 * (c - a)]
}

fn pair_grad(map: &Mat3, a: Vec3, b: Vec3, target: f64) -> (f64, Mat3) {
    let x = mat3x3_mul_vec3(map, a);
    let y = mat3x3_mul_vec3(map, b);
    let (nx, ny) = (norm3(x).max(1e-12), norm3(y).max(1e-12));
    let (x, y) = (scale3(x, 1.0 / nx), scale3(y, 1.0 / ny));
    let c = dot3(x, y);
    let e = c - target;
    let dx = scale3(sub3(y, scale3(x, c)), e / nx);
    let dy = scale3(sub3(x, scale3(y, c)), e / ny);
    let grad = std::array::from_fn(|i| std::array::from_fn(|j| dx[i] * a[j] + dy[i] * b[j]));
    (0.5 * e * e, grad)
}

pub(super) fn check_gradient() -> f64 {
    let mat = [[1.1, 0.1, 0.0], [0.0, 0.9, 0.05], [0.02, 0.0, 1.2]];
    let (a, b) = ([0.4, 0.2, -0.1], [0.6, -0.3, 0.2]);
    let cases = [0.0, 0.95];
    let mut error: f64 = 0.0;
    for target in cases {
        let (_, grad) = pair_grad(&mat, a, b, target);
        for (i, row) in grad.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let mut p = mat;
                let mut m = mat;
                p[i][j] += 1e-6;
                m[i][j] -= 1e-6;
                let e = ((pair_grad(&p, a, b, target).0 - pair_grad(&m, a, b, target).0) / 2e-6
                    - v)
                    .abs();
                error = error.max(if e.is_finite() { e } else { f64::INFINITY });
            }
        }
    }
    error
}

impl DomainRoom {
    #[cfg(test)]
    pub(crate) fn projection_fixture(g: &Graph<'_>, ids: [usize; 4]) -> Self {
        Self {
            coords: ids
                .into_iter()
                .map(|i| (g.name(i).into(), [1., 0., 0.]))
                .collect(),
            members: ids.into_iter().collect(),
            mapping: IDENTITY,
            frozen: true,
            landmarks: [ids[0], ids[1], ids[2]],
            residual: 0.,
        }
    }

    fn seed(g: &Graph<'_>, group: &[usize]) -> Option<Self> {
        let landmarks = [group[0], group[1], *group.get(2).unwrap_or(&group[1])];
        let empty = Self {
            coords: BTreeMap::new(),
            members: BTreeSet::new(),
            mapping: IDENTITY,
            landmarks,
            residual: 0.,
            frozen: false,
        };
        empty.try_group(g, group)
    }

    fn try_group(&self, g: &Graph<'_>, group: &[usize]) -> Option<Self> {
        if self.frozen {
            return None;
        }
        let mut next = self.clone();
        next.members.extend(group);
        if next.members.len() > g.max_room {
            return None;
        }
        let ids: Vec<_> = next.members.iter().copied().collect();
        for &a in &ids {
            let links = ids
                .iter()
                .filter(|&&b| a != b && g.affinity(a, b) >= EDGE)
                .count();
            if links * 2 < ids.len() - 1 {
                return None;
            }
        }
        let x = |id| signature(g, next.landmarks, id);
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        for (i, &a) in ids.iter().enumerate() {
            for &b in &ids[..i] {
                if g.affinity(a, b) >= EDGE {
                    positive.push((x(a), x(b)));
                } else {
                    negative.push((x(a), x(b)));
                }
            }
        }
        if positive.is_empty() {
            return None;
        }
        // Local near-misses serve as negatives; never update any other room or Organ 1.
        for &a in &ids {
            if let Some(b) = g.neighbors[a].iter().find_map(|&(b, _)| {
                (!next.members.contains(&b)
                    && ids.iter().filter(|&&w| g.affinity(b, w) >= EDGE).count() == 1)
                    .then_some(b)
            }) {
                negative.push((x(a), x(b)));
            }
        }
        let loss = |matrix: &Mat3| {
            let mut grad = [[0.0; 3]; 3];
            let mut value = 0.0;
            for (samples, target, total_weight) in [(&positive, 0.96, 1.0), (&negative, 0.0, 0.18)]
            {
                let weight = total_weight / samples.len().max(1) as f64;
                for &(a, b) in samples {
                    let (l, d) = pair_grad(matrix, a, b, target);
                    value += weight * l;
                    for i in 0..3 {
                        for j in 0..3 {
                            grad[i][j] += weight * d[i][j];
                        }
                    }
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    let d = matrix[i][j] - IDENTITY[i][j];
                    value += 0.025 * d * d;
                    grad[i][j] += 0.05 * d;
                }
            }
            (value, grad)
        };
        let mut map = self.mapping;
        for _ in 0..18 {
            let (value, grad) = loss(&map);
            let Some(updated) = [0.25, 0.08]
                .into_iter()
                .map(|step| {
                    std::array::from_fn(|i| std::array::from_fn(|j| map[i][j] - step * grad[i][j]))
                })
                .find(|m| loss(m).0 < value)
            else {
                break;
            };
            map = updated;
        }
        let coordinates = |map: &Mat3| -> BTreeMap<String, Vec3> {
            ids.iter()
                .map(|&id| (g.name(id).into(), unit3(mat3x3_mul_vec3(map, x(id)))))
                .collect()
        };
        let preserves = |coords: &BTreeMap<String, Vec3>| {
            self.members.iter().all(|&a| {
                self.members.range(..a).all(|&b| {
                    g.affinity(a, b) < EDGE
                        || dot3(coords[g.name(a)], coords[g.name(b)]) + 1e-10
                            >= dot3(self.coords[g.name(a)], self.coords[g.name(b)])
                })
            })
        };
        let mut coords = coordinates(&map);
        if !preserves(&coords) {
            // No projection update is preferable to a destructive write.
            map = self.mapping;
            coords = coordinates(&map);
        }
        let residual = (positive
            .iter()
            .map(|&(a, b)| 2.0 * pair_grad(&map, a, b, 0.96).0)
            .sum::<f64>()
            / positive.len() as f64)
            .sqrt();
        if !residual.is_finite() || residual > MAX_RESIDUAL || !preserves(&coords) {
            return None;
        }
        next.mapping = map;
        next.coords = coords;
        next.residual = residual;
        Some(next)
    }

    pub fn position(&self, g: &Graph<'_>, id: usize) -> Option<Vec3> {
        self.coords.get(g.name(id)).copied()
    }

    /// Least squares query location: argmin_x sum_i w_i ||x - p_i||^2, then unit projection.
    pub fn locate(&self, g: &Graph<'_>, context: &[(usize, f64)]) -> Option<Vec3> {
        let mut sum = [0.0; 3];
        let mut count = 0;
        for &(id, w) in context {
            if w <= 0.0 {
                continue;
            }
            if let Some(v) = self.position(g, id) {
                sum = add3(sum, scale3(v, w));
                count += 1;
            }
        }
        (count >= 2 && norm3(sum) > 1e-10).then(|| unit3(sum))
    }

    pub fn central(&self, g: &Graph<'_>, id: usize) -> f64 {
        self.members
            .iter()
            .filter(|&&x| x != id)
            .map(|&x| g.affinity(x, id))
            .sum::<f64>()
            / (self.members.len() - 1).max(1) as f64
    }

    pub fn purity_counts(&self, g: &Graph<'_>) -> (usize, usize) {
        let mut pure = 0;
        let mut total = 0;
        for &a in &self.members {
            for &b in self.members.range(..a) {
                let common_han = g
                    .name(a)
                    .chars()
                    .filter(|&c| crate::school_grade1::is_cjk(c))
                    .any(|c| g.name(b).contains(c));
                pure += usize::from(!common_han);
                total += 1;
            }
        }
        (pure, total)
    }

    pub fn cohesion(&self, g: &Graph<'_>) -> f64 {
        let mut total = 0.0;
        let mut count = 0;
        for &a in &self.members {
            for &b in self.members.range(..a) {
                total += dot3(self.coords[g.name(a)], self.coords[g.name(b)]);
                count += 1;
            }
        }
        total / count.max(1) as f64
    }
}

pub(crate) fn mine(g: &Graph<'_>) -> (Vec<DomainRoom>, usize) {
    let mut rooms: Vec<DomainRoom> = Vec::new();
    let mut memberships = vec![Vec::<usize>::new(); g.neighbors.len()];
    let mut splits = 0;
    // Feed each recurring word's strongest local neighborhoods in corpus first-seen order.
    for seed in 0..g.neighbors.len() {
        for &(neighbor, _) in g.neighbors[seed].iter().take(4) {
            let group = g.motif(seed, neighbor);
            if group.len() < 3 {
                continue;
            }
            let choices: BTreeSet<_> = group
                .iter()
                .flat_map(|&id| memberships[id].iter().copied())
                .collect();
            let best = choices
                .into_iter()
                .map(|i| {
                    (
                        group
                            .iter()
                            .filter(|id| rooms[i].members.contains(id))
                            .count(),
                        i,
                    )
                })
                .max();
            if best.is_some_and(|(overlap, _)| overlap == group.len()) {
                continue;
            }
            if let Some((overlap, i)) = best.filter(|(n, _)| *n >= 2) {
                if let Some(updated) = rooms[i].try_group(g, &group) {
                    for &id in updated.members.difference(&rooms[i].members) {
                        memberships[id].push(i);
                    }
                    rooms[i] = updated;
                    continue;
                }
                if overlap >= 3 && !rooms[i].frozen {
                    rooms[i].frozen = true;
                    splits += 1;
                }
            }
            if let Some(room) = DomainRoom::seed(g, &group) {
                for &id in &room.members {
                    memberships[id].push(rooms.len());
                }
                rooms.push(room);
            }
        }
    }
    for room in &mut rooms {
        room.frozen = true;
    }
    (rooms, splits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn substring_requires_an_independent_observation_to_contribute_an_edge() {
        assert!(covered_substring("白", "白鹭", [2, 3], 2));
        assert!(covered_substring("白鹭", "白", [3, 2], 2));
        assert!(!covered_substring("白", "白鹭", [3, 3], 2));
        assert!(!covered_substring("晚霞", "白鹭", [2, 2], 2));
    }

    #[test]
    fn local_mapping_gradient() {
        assert!(check_gradient() < 1e-7);
    }

    #[test]
    fn incompatible_motif_cannot_write_existing_room() {
        let mut m = TextbookMemoryOrgan1::new(4);
        for line in [
            "甲 乙 丙 丁 东",
            "甲 乙 丙 丁 西",
            "甲 乙 戊 己 南",
            "甲 乙 戊 己 北",
            "庚 辛 壬 癸 前",
            "庚 辛 壬 癸 后",
        ] {
            m.store_lesson_line(line);
        }
        let g = Graph::build(&m);
        let ids = |words: &[&str]| words.iter().map(|x| g.id(x).unwrap()).collect::<Vec<_>>();
        let original = DomainRoom::seed(&g, &ids(&["甲", "丙", "丁"])).unwrap();
        let before = original.mapping.map(|r| r.map(f64::to_bits));
        assert!(original.try_group(&g, &ids(&["庚", "辛", "壬"])).is_none());
        assert_eq!(before, original.mapping.map(|r| r.map(f64::to_bits)));
        assert!(mine(&g).0.len() >= 2);
    }
}
