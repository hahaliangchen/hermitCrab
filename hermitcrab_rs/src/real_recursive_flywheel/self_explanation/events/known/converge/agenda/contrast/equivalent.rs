//! Induce transferable 3D relation words from naturally reordered inputs.
//! Membership comes from the fit partition. There is no surface trigger at
//! inference and no inference-time access to the two original examples.
use super::*;
pub(in super::super) mod third;

type Group = BTreeSet<usize>;

#[derive(Default)]
struct Discovery {
    twins: Vec<(usize, usize)>,
    groups: Vec<Group>,
}

// Each changing anchor proposes a partition of the lower readouts by
// how their relative ordering changes. Require actual identity-preserving
// reversals. A filler substitution cannot count as a reversal.
fn discover_twins(samples: &[Observation], rows: &[Example]) -> Discovery {
    let mut out = Discovery::default();
    let mut traces = BTreeMap::<&str, BTreeMap<usize, BTreeSet<std::cmp::Ordering>>>::new();
    for (i, (x, fx)) in samples.iter().enumerate() {
        for (j, (y, fy)) in samples[..i].iter().enumerate() {
            if fx != fy {
                continue;
            }
            let delta = compare(x, y);
            if !forced_reorder(x, y, &delta) {
                continue;
            }
            out.twins.push((i, j));
            for (s, t, words, other, extra) in
                [(i, j, x, y, &delta.left), (j, i, y, x, &delta.right)]
            {
                for &(d, ref name) in fx {
                    let Some(name) = name else {
                        continue;
                    };
                    if words.iter().filter(|w| *w == name).count() != 1
                        || other.iter().filter(|w| *w == name).count() != 1
                    {
                        continue;
                    }
                    for &(e, ref peer) in fx {
                        let Some(peer) = peer else {
                            continue;
                        };
                        if d == e
                            || words.iter().filter(|w| *w == peer).count() != 1
                            || other.iter().filter(|w| *w == peer).count() != 1
                        {
                            continue;
                        }
                        let a = rows[s].truth[d].unwrap();
                        let b = rows[s].truth[e].unwrap();
                        let order = a.cmp(&b);
                        if order != rows[t].truth[e].cmp(&rows[t].truth[d]) || a == b {
                            continue;
                        }
                        for &k in extra {
                            if a.min(b) < k && k < a.max(b) && !other.contains(&words[k]) {
                                traces
                                    .entry(&words[k])
                                    .or_default()
                                    .entry(d)
                                    .or_default()
                                    .insert(order);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut unique = BTreeSet::new();
    for trace in traces.values() {
        let mut classes = BTreeMap::<_, Group>::new();
        for (&d, orders) in trace {
            if orders.len() == 1 {
                classes
                    .entry(*orders.first().unwrap())
                    .or_default()
                    .insert(d);
            }
        }
        for group in classes.into_values() {
            // Readouts that actually coexist are not interchangeable.
            if group.len() >= 2
                && rows
                    .iter()
                    .all(|r| group.iter().filter(|&&d| r.truth[d].is_some()).count() < 2)
            {
                unique.insert(group);
            }
        }
    }
    // A second witness covering only a subset corroborates the same
    // proposal. Only partially overlapping maximal proposals conflict.
    let maximal: Vec<_> = unique
        .iter()
        .filter(|g| !unique.iter().any(|h| g.len() < h.len() && g.is_subset(h)))
        .cloned()
        .collect();
    out.groups = maximal
        .iter()
        .filter(|g| maximal.iter().all(|h| *g == h || g.is_disjoint(h)))
        .cloned()
        .collect();
    out
}

fn membership(groups: &[Group]) -> BTreeMap<usize, usize> {
    groups
        .iter()
        .enumerate()
        .flat_map(|(i, g)| g.iter().map(move |&d| (d, i)))
        .collect()
}

// Reuse the original local 3D learner. The query is now shared across
// different readouts and the keys cannot see the source readout id.
fn pool(
    base: &Verifier,
    ids: &BTreeMap<usize, usize>,
    rows: &[Example],
    omit: Option<usize>,
    seed: u64,
) -> Verifier {
    let evidence = base
        .evidence
        .iter()
        .filter_map(|p| {
            if omit.is_some_and(|d| rows[p.sample].truth[d].is_some()) {
                return None;
            }
            let field = *ids.get(&p.field)?;
            Some(Pair { field, ..p.clone() })
        })
        .collect();
    Verifier::learn(evidence, base.split, seed, base.view)
}

#[derive(Default)]
struct Test {
    all: usize,
    hit: usize,
    reversed: usize,
    zero: usize,
}

// No gold candidate list. Score every occurrence against every other
// occurrence and abstain on a tie. The encoder supplies no old pointers.
fn locate(model: &Verifier, head: Vector, t: &[Token]) -> Option<usize> {
    let mut score = vec![0.; t.len()];
    for i in 0..t.len() {
        for j in 0..i {
            let z = model.score(head, &contrast(t, j, i, model.view));
            score[j] += z;
            score[i] -= z;
        }
    }
    let best = (0..t.len()).max_by(|&i, &j| score[i].total_cmp(&score[j]))?;
    (score[best] > 0. && (0..t.len()).all(|i| i == best || score[best] - score[i] > 1e-8))
        .then_some(best)
}

fn measure(m: &mut Test, model: &Verifier, id: usize, t: &[Token], expected: usize) {
    m.all += 1;
    let Some(&word) = model.q.get(&id) else {
        return;
    };
    m.hit += usize::from(locate(model, word, t) == Some(expected));
    m.zero += usize::from(locate(model, [0.; 3], t).is_some());
    if let Some((_, &wrong)) = model.q.iter().find(|(k, _)| **k != id) {
        m.reversed += usize::from(locate(model, wrong, t) == Some(expected));
    }
}

// Require both perspectives to recover the same verified objects. The
// held-out check is evaluated before any route is made available.
fn closes(
    model: &Verifier,
    id: usize,
    d: usize,
    rows: &[Example],
    lower: &Lower,
    twins: &[(usize, usize)],
) -> bool {
    let Some(&head) = model.q.get(&id) else {
        return false;
    };
    let mut counts = [0; 2];
    for (i, r) in rows.iter().enumerate() {
        let Some(at) = r.truth[d] else {
            continue;
        };
        if i < model.split && !twins.iter().any(|&(l, r)| l == i || r == i) {
            continue;
        }
        let t = lower.encoder.surface(r.event, false);
        for (other, &pos) in r.truth.iter().enumerate() {
            let Some(b) = pos else {
                continue;
            };
            if at == b || !matches!(lower.fields[other].kind, Continuation::Span(..)) {
                continue;
            }
            let score = model.score(head, &contrast(&t, at, b, model.view));
            if !score.is_finite() || score.abs() < 1e-8 || (score > 0.) != (at < b) {
                return false;
            }
            counts[usize::from(i >= model.split)] += 1;
        }
    }
    counts[0] >= 2 && counts[1] > 0
}

pub(super) struct Bank {
    model: Verifier,
    routes: BTreeMap<usize, (usize, Vector, Matrix)>,
}

impl Bank {
    // A diagnostic only. Never sends another candidate into the agenda.
    pub(super) fn audit(
        &self,
        base: &Verifier,
        t: &[Token],
        d: usize,
    ) -> Option<[Option<usize>; 3]> {
        let &(id, axis, ref bridge) = self.routes.get(&d)?;
        let head = mat3x3_mul_vec3(bridge, axis);
        let other = self
            .model
            .q
            .iter()
            .find(|(k, _)| **k != id)
            .map(|(_, w)| *w);
        Some([
            locate(&self.model, head, t),
            other.and_then(|w| locate(&self.model, w, t)),
            base.q.get(&d).and_then(|&w| locate(base, w, t)),
        ])
    }
    pub(super) fn predict(&self, t: &[Token], d: usize, a: usize, b: usize) -> Option<Decision> {
        let &(id, axis, ref bridge) = self.routes.get(&d)?;
        let head = mat3x3_mul_vec3(bridge, axis);
        let proposal = self
            .model
            .reduce(head, contrast(t, a, b, self.model.view), id, a, b, true)
            .ok()?;
        self.model.certify(id, a.min(b), proposal).ok()
    }

    pub(super) fn fit(
        lower: &Lower,
        rows: &[Example],
        base: &Verifier,
        seed: u64,
        verbose: bool,
    ) -> Self {
        let train = &rows[..base.split];
        let discovery = discover_twins(&surfaces(lower, train), train);
        let ids = membership(&discovery.groups);
        let model = pool(base, &ids, rows, None, seed);
        let mut routes = BTreeMap::new();
        let mut transfer = Test::default();
        let mut full = Test::default();
        for (id, group) in discovery.groups.iter().enumerate() {
            let Some(&word) = model.q.get(&id) else {
                continue;
            };
            let mut certified = Vec::new();
            for &d in group {
                // Hide all observations of this task, including its
                // siblings, from parameter learning. Keep only membership.
                let masked = pool(base, &ids, rows, Some(d), seed);
                for r in &rows[base.split..] {
                    if let Some(at) = r.truth[d] {
                        let t = lower.encoder.surface(r.event, false);
                        measure(&mut transfer, &masked, id, &t, at);
                        measure(&mut full, &model, id, &t, at);
                    }
                }
                if !closes(&model, id, d, rows, lower, &discovery.twins) {
                    continue;
                }
                let axis = unit3(lower.fields[d].key_bias);
                let rot = align_so3_single(axis, word);
                let projected = mat3x3_mul_vec3(&rot, axis);
                if norm3(sub3(projected, word)) < 1e-6
                    && norm3(sub3(
                        mat3x3_mul_vec3(&mat3x3_transpose(&rot), projected),
                        axis,
                    )) < 1e-6
                {
                    certified.push((d, (id, axis, rot)));
                }
            }
            if verbose {
                println!(
                    "  R{id} {word:.4?} 候选 {:?} 闭环 {:?}",
                    group.iter().map(|&d| lower.name(d)).collect::<Vec<_>>(),
                    certified
                        .iter()
                        .map(|(d, _)| lower.name(*d))
                        .collect::<Vec<_>>()
                );
            }
            if certified.len() == group.len() && certified.len() >= 2 {
                routes.extend(certified);
            }
        }
        let active = routes.values().map(|v| v.0).collect::<Group>().len();
        println!("seed {seed} 跨表述 发现对 {} 候选 {} 通过 {} 通路 {} 复核定位 {}/{} 遮一类 {}/{} 换词 {} 清零输出 {}",discovery.twins.len(),discovery.groups.len(),active,routes.len(),full.hit,full.all,transfer.hit,transfer.all,transfer.reversed,transfer.zero);
        Self { model, routes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_consequences_must_bind_the_same_occurrences() {
        let mut obs = vec![];
        let mut rows = vec![];
        for first in [0, 2, 4] {
            let names = [format!("a{first}"), format!("b{first}")];
            for flip in [false, true] {
                let mut words = names.to_vec();
                let mut truth = vec![None; 6];
                if flip {
                    words.reverse();
                    words.insert(1, "z".into());
                    if first != 4 {
                        words.insert(1, "x".into());
                    }
                }
                let mut effects = vec![];
                for (i, name) in names.iter().enumerate() {
                    truth[first + i] = words.iter().position(|w| w == name);
                    effects.push((first + i, Some(name.clone())));
                }
                rows.push(Example {
                    event: "",
                    truth,
                    raw: vec![],
                    anon: vec![],
                });
                obs.push((words, effects));
            }
        }
        let found = discover_twins(&obs, &rows);
        assert_eq!(found.twins.len(), 3);
        assert_eq!(
            found.groups,
            vec![Group::from([0, 2, 4]), Group::from([1, 3, 5])]
        );
        for i in (1..obs.len()).step_by(2) {
            let (_, fx) = &mut obs[i];
            let (a, b) = fx.split_at_mut(1);
            std::mem::swap(&mut a[0].1, &mut b[0].1);
        }
        let changed = discover_twins(&obs, &rows);
        assert!(changed.twins.is_empty() && changed.groups.is_empty());
    }

    #[test]
    fn include_only_verified_routes_and_keep_masked_tasks_out_of_learning() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut s = Student::new(&memory, &brain, 31, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            s.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&s).unwrap();
        let rows = observations(&lower);
        let base = Verifier::fit(&lower, &rows, 31, View::Offset);
        let fit = &rows[..base.split];
        let found = discover_twins(&surfaces(&lower, fit), fit);
        let ids = membership(&found.groups);
        let bank = Bank::fit(&lower, &rows, &base, 31, false);
        assert!(!bank.routes.is_empty());
        for (&d, &(id, axis, ref bridge)) in &bank.routes {
            assert_eq!(ids[&d], id);
            assert!(norm3(sub3(mat3x3_mul_vec3(bridge, axis), bank.model.q[&id])) < 1e-6);
            let masked = pool(&base, &ids, &rows, Some(d), 31);
            assert!(masked
                .evidence
                .iter()
                .all(|p| rows[p.sample].truth[d].is_none()));
            assert!(masked.q.contains_key(&id));
        }
        let mut empty = rows.clone();
        for r in &mut empty[base.split..] {
            r.truth.fill(None);
        }
        let stripped = Verifier::fit(&lower, &empty, 31, View::Offset);
        let other = Bank::fit(&lower, &empty, &stripped, 31, false);
        assert_eq!(bank.model.q, other.model.q);
        assert_eq!(bank.model.k, other.model.k);
        assert!(other.routes.is_empty());
    }
}
