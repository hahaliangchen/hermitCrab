//! Find shared consequences of distinct H words. Neither the trigger
//! nor the decoder is given a word index or the target at inference.
use super::*;

struct Concept {
    atoms: Atoms,
    bias: f64,
    // Membership and transfer counts are for audits only.
    origins: Vec<usize>,
    unseen: usize,
}

impl Concept {
    fn responds(&self, h: Vector) -> bool {
        norm3(h) > 1e-10 && relu2(dot3(self.atoms.base, h) + self.bias) > 0.25
    }
    fn learn(words: &[Word], origins: &[usize], exclude: Option<usize>) -> Self {
        let mut c = Self {
            atoms: Atoms::new([0.; 3]),
            bias: 0.,
            origins: origins.to_vec(),
            unseen: 0,
        };
        for _ in 0..1200 {
            let mut changed = false;
            for (i, w) in words.iter().enumerate() {
                if Some(i) == exclude {
                    continue;
                }
                let delta = dot3(c.atoms.base, w.atoms.base) + c.bias;
                let err = if origins.contains(&i) {
                    (delta - 0.8).min(0.)
                } else {
                    (delta - 0.2).max(0.)
                };
                if err.abs() < 1e-5 {
                    continue;
                }
                changed = true;
                c.atoms.base = sub3(c.atoms.base, scale3(w.atoms.base, 0.1 * err));
                c.bias -= 0.1 * err;
            }
            if !changed {
                break;
            }
        }
        c
    }

    fn held_out_hits(words: &[Word], origins: &[usize]) -> usize {
        origins
            .iter()
            .filter(|&&i| {
                let gate = Self::learn(words, origins, Some(i));
                gate.responds(words[i].atoms.base)
                    && words
                        .iter()
                        .enumerate()
                        .all(|(j, w)| origins.contains(&j) || !gate.responds(w.atoms.base))
            })
            .count()
    }
}

pub(super) struct Level {
    concepts: Vec<Concept>,
    read: Decoder,
}

// Verified H inputs and external output coordinates. Never text labels.
pub(super) type Edges = Vec<(Vec<usize>, Vec<usize>)>;
impl Level {
    pub(super) fn fit(
        words: &[Word],
        axes: &[Vector],
        train: &[Example],
        check: &[Example],
    ) -> Self {
        let edges = Self::discover(words, axes.len(), train, check, None);
        Self::train(words, axes, &edges, None)
    }

    pub(super) fn discover(
        words: &[Word],
        n: usize,
        train: &[Example],
        check: &[Example],
        skip: Option<usize>,
    ) -> Edges {
        let mut classes = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        for (i, w) in words.iter().enumerate() {
            if Some(i) == skip {
                continue;
            }
            // Every possible member must support the same outgoing edge.
            // No member of any H is allowed back as a target here.
            let outgoing: Vec<_> = (0..n)
                .filter(|d| !words.iter().any(|other| other.members.contains(d)))
                .filter(|&d| w.members.iter().all(|&b| guaranteed(train, b, d)))
                .collect();
            if !outgoing.is_empty() {
                classes.entry(outgoing).or_default().push(i);
            }
        }
        let mut edges = vec![];
        for (consequences, origins) in classes {
            if origins.len() < 2 || origins.len() + usize::from(skip.is_some()) == words.len() {
                continue;
            }
            // Require distinct observed alternatives, not two names for
            // the same firing signature. Each must also occur alone in check.
            let witnessed = origins.iter().all(|&i| {
                [train, check].into_iter().all(|rows| {
                    rows.iter().any(|r| {
                        origins
                            .iter()
                            .all(|&j| r.raw[words[j].members[0]].is_some() == (j == i))
                    })
                })
            });
            if witnessed
                && check.iter().all(|r| {
                    !origins
                        .iter()
                        .any(|&i| r.raw[words[i].members[0]].is_some())
                        || consequences.iter().all(|&d| r.truth[d].is_some())
                })
            {
                edges.push((origins, consequences));
            }
        }
        edges
    }

    pub(super) fn train(
        words: &[Word],
        axes: &[Vector],
        edges: &Edges,
        skip: Option<usize>,
    ) -> Self {
        let mut read = Decoder::new(axes.to_vec());
        let mut candidates = vec![];
        for (origins, consequences) in edges {
            let mut concept = Concept::learn(words, origins, skip);
            if words.iter().enumerate().any(|(i, w)| {
                Some(i) != skip && concept.responds(w.atoms.base) != origins.contains(&i)
            }) {
                continue;
            }
            // Leave a complete lower *family* out of this level. This
            // diagnostic never accepts/rejects concepts or tunes parameters.
            if skip.is_none() {
                concept.unseen = Concept::held_out_hits(words, origins);
            }
            candidates.push((concept, consequences));
        }
        // Learn outgoing projections from the 3D word alone. Freeze the
        // already fitted input direction while learning the output blocks.
        for _ in 0..1200 {
            let mut changed = false;
            for (c, targets) in &candidates {
                for d in 0..axes.len() {
                    let mut v = unit3(c.atoms.base);
                    changed |= read.step(&mut v, d, targets.contains(&d));
                }
            }
            if !changed {
                break;
            }
        }
        let concepts = candidates
            .into_iter()
            .filter_map(|(c, targets)| {
                for d in 0..axes.len() {
                    if read.fires(unit3(c.atoms.base), d) != targets.contains(&d) {
                        return None;
                    }
                }
                Some(c)
            })
            .collect();
        Self { concepts, read }
    }

    pub(super) fn bank(&self, id: usize) -> &Atoms {
        &self.concepts[id].atoms
    }
    pub(super) fn extend(&mut self, id: usize, values: &[Vector]) {
        self.concepts[id].atoms.extra.extend_from_slice(values);
    }
    pub(super) fn replace_extra(&mut self, id: usize, values: Vec<Vector>) {
        assert_eq!(self.concepts[id].atoms.extra.len(), values.len());
        self.concepts[id].atoms.extra = values;
    }
    pub(super) fn verified(&self) -> Edges {
        self.concepts
            .iter()
            .map(|c| {
                let targets = (0..self.read.axes.len())
                    .filter(|&d| self.read.fires(unit3(c.atoms.base), d))
                    .collect();
                (c.origins.clone(), targets)
            })
            .collect()
    }

    // Gradient of squared margin shortfall w.r.t. H, in H's own input
    // coordinates. The normalized output word of G lives downstream.
    pub(super) fn descent(&self, i: usize, h: Vector) -> Vector {
        let mut delta = [0.; 3];
        for c in &self.concepts {
            if c.origins.contains(&i) {
                let gap = (1. - (dot3(c.atoms.base, h) + c.bias)).max(0.);
                delta = add3(delta, scale3(c.atoms.base, gap));
            }
        }
        delta
    }

    pub(super) fn fires(&self, h: Vector, d: usize) -> bool {
        self.concepts
            .iter()
            .any(|c| c.responds(h) && self.read.fires(unit3(c.atoms.base), d))
    }

    pub(super) fn activation(&self, i: usize, h: Vector) -> Option<f64> {
        let c = &self.concepts[i];
        c.responds(h).then(|| relu2(dot3(c.atoms.base, h) + c.bias))
    }

    pub(super) fn read_base(&self, i: usize, d: usize) -> bool {
        self.read.fires(unit3(self.bank(i).base), d)
    }
    pub(super) fn support(&self, h: Vector) -> f64 {
        self.concepts
            .iter()
            .filter(|c| c.responds(h))
            .map(|c| relu2(dot3(c.atoms.base, h) + c.bias).min(1.))
            .fold(0., f64::max)
    }

    pub(super) fn report(&self, lower: &Lower) {
        for (i, c) in self.concepts.iter().enumerate() {
            let outputs = (0..lower.fields.len())
                .filter(|&d| self.read.fires(unit3(c.atoms.base), d))
                .map(|d| lower.name(d))
                .collect::<Vec<_>>();
            println!(
                "  G{i} {:.4?} 来源 H{:?} 共同结论 {outputs:?} 留一类 {}/{}",
                unit3(c.atoms.base),
                c.origins,
                c.unseen,
                c.origins.len()
            );
        }
    }
    pub(super) fn stats(&self) -> (usize, usize, usize) {
        (
            self.concepts.len(),
            self.concepts.iter().map(|c| c.unseen).sum(),
            self.concepts.iter().map(|c| c.origins.len()).sum(),
        )
    }

    // Evaluation only. Keep class sizes and embeddings fixed, and move
    // membership around the vocabulary. Never install these gates.
    pub(super) fn placebo(&self, words: &[Word]) -> (usize, usize) {
        let mut hits = 0;
        let mut total = 0;
        for c in &self.concepts {
            let mut seen = BTreeSet::new();
            for shift in 1..words.len() {
                let mut other: Vec<_> = c
                    .origins
                    .iter()
                    .map(|i| (i + shift) % words.len())
                    .collect();
                other.sort_unstable();
                if other != c.origins && seen.insert(other.clone()) {
                    hits += Concept::held_out_hits(words, &other);
                    total += other.len();
                }
            }
        }
        (hits, total)
    }
}
