//! Local search after the alternatives have all been refuted.
//! The search has no access to the target continuation.
use super::*;
pub(super) mod cycle;

pub(super) type Pattern = BTreeSet<Probe>;

pub(super) fn pattern(p: &Output) -> Pattern {
    p.iter().map(|(&d, &i)| (d, i)).collect()
}

pub(super) struct Local {
    pub(super) decoder: Decoder,
    pub(super) keys: Vec<Probe>,
    pub(super) codes: Vec<Vector>,
    pub(super) examples: Vec<Pattern>,
}

impl Local {
    pub(super) fn fit(lower: &Lower, visible: &Corpus, q: &Question, rng: &mut FastRng) -> Self {
        Self::fit_for(lower, visible, q.profiles.keys(), rng)
    }

    fn fit_for<'a>(
        lower: &Lower,
        visible: &Corpus,
        profiles: impl Iterator<Item = &'a Output>,
        rng: &mut FastRng,
    ) -> Self {
        // Restrict to the occurrence layouts seen in the failed contrasts.
        // No manually defined roles, word list, or target bindings.
        let layout = |p: &Output| {
            p.iter()
                .filter_map(|(&d, &i)| open(lower, d).then_some(i))
                .collect::<Group>()
        };
        let layouts: BTreeSet<_> = profiles.map(layout).collect();
        let mut examples: Vec<_> = visible
            .events
            .iter()
            .filter(|o| layouts.contains(&layout(&o.bindings)))
            .map(|o| pattern(&o.bindings))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let key = |&(d, i): &Probe| (lower.name(d), i);
        let mut keys: Vec<_> = examples
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        keys.sort_by_key(key);
        examples.sort_by_cached_key(|p| p.iter().map(key).collect::<BTreeSet<_>>());
        let mut decoder = Decoder::new(keys.iter().map(|_| rand_unit3(rng)).collect());
        let mut codes: Vec<_> = examples.iter().map(|_| rand_unit3(rng)).collect();
        let mut tasks: Vec<_> = (0..examples.len())
            .flat_map(|i| (0..keys.len()).map(move |d| (i, d)))
            .collect();
        for _ in 0..1200 {
            let mut changed = false;
            for i in (1..tasks.len()).rev() {
                let j = rng.next_u64() as usize % (i + 1);
                tasks.swap(i, j);
            }
            for &(i, d) in &tasks {
                changed |= decoder.step(&mut codes[i], d, examples[i].contains(&keys[d]));
            }
            if !changed {
                break;
            }
        }
        Self {
            decoder,
            keys,
            codes,
            examples,
        }
    }
    pub(super) fn decode(&self, v: Vector) -> Pattern {
        self.keys
            .iter()
            .enumerate()
            .filter_map(|(d, &k)| self.decoder.fires(v, d).then_some(k))
            .collect()
    }
    #[cfg(test)]
    pub(super) fn revise(&mut self, mut v: Vector, feedback: &[(Probe, bool)]) -> Vector {
        // The existing step updates one block and one vector. Keep only
        // the vector update. No teacher bit can rewrite the fitted memory.
        for _ in 0..1200 {
            let mut changed = false;
            for (k, y) in feedback {
                let d = self.keys.iter().position(|x| x == k).unwrap();
                let old = self.decoder.block(d);
                changed |= self.decoder.step(&mut v, d, *y);
                let page = &mut self.decoder.pages[d / MAX_SLOTS];
                for a in 0..3 {
                    page.weights[3 * (d % MAX_SLOTS) + a][..3].copy_from_slice(&old[a]);
                }
            }
            if !changed {
                break;
            }
        }
        v
    }
}

// For a hypothetical pattern only. Each fired output requires a_i . x > 0.5 and the others
// require a_i . x <= 0.5. Orient all as a_i . x >= b_i. For any nonnegative
// multipliers a feasible unit x must satisfy sum(lambda*b) <= |sum(lambda*a)|.
// Search for a violation; return 0 if inconclusive. Never supplies a proposal.
pub(super) fn infeasibility_margin(normals: &BTreeMap<Probe, Vector>, desired: &Pattern) -> f64 {
    let rows: Vec<_> = normals
        .iter()
        .map(|(k, a)| {
            let sign = if desired.contains(k) { 1. } else { -1. };
            (a.map(|u| u * sign), 0.5 * sign)
        })
        .collect();
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut weights = vec![0.; rows.len()];
    let mut v = [0.; 3];
    for _ in 0..128 {
        for (w, &(a, b)) in weights.iter_mut().zip(&rows) {
            let next = (*w + (b - dot(a, v)) / dot(a, a).max(1e-12)).max(0.);
            for j in 0..3 {
                v[j] += (next - *w) * a[j];
            }
            *w = next;
        }
    }
    let sum = weights.iter().sum::<f64>().max(1e-12);
    let mut b_sum = 0.;
    v = [0.; 3];
    for (w, (a, b)) in weights.into_iter().zip(rows) {
        for j in 0..3 {
            v[j] += w / sum * a[j];
        }
        b_sum += w / sum * b;
    }
    (b_sum - dot(v, v).sqrt()).max(0.)
}

// A difference observed twice in disjoint pairs of original events.
// Neither the exam nor the teacher's example is part of this index.
#[derive(Default)]
struct Witnesses {
    pairs: BTreeSet<(usize, usize)>,
}
impl Witnesses {
    fn independent(&self) -> Option<[(usize, usize); 2]> {
        self.pairs.iter().find_map(|&(a, b)| {
            self.pairs
                .iter()
                .find(|&&(c, d)| a != c && a != d && b != c && b != d)
                .map(|&pair| [(a, b), pair])
        })
    }
}

// Align observed occurrences through their shared continuation templates.
// Bindings which cannot be transported unambiguously are not transferable.
fn transport(lower: &Lower, base: &Output, from: &Observation, to: &Observation) -> Option<Output> {
    if !from.bindings.keys().eq(base.keys()) {
        return None;
    }
    let mut align = BTreeMap::new();
    for (&d, &old) in &from.bindings {
        if open(lower, d) && align.insert(old, base[&d]).is_some_and(|x| x != base[&d]) {
            return None;
        }
    }
    if align.values().copied().collect::<Group>().len() != align.len() {
        return None;
    }
    to.bindings
        .iter()
        .map(|(&d, &at)| Some((d, if open(lower, d) { *align.get(&at)? } else { at })))
        .collect()
}

fn contrasts(lower: &Lower, visible: &Corpus, base: &Output) -> BTreeMap<Output, Witnesses> {
    contrasts_where(lower, visible, base, |_, _| true)
}

fn contrasts_where(
    lower: &Lower,
    visible: &Corpus,
    base: &Output,
    allows: impl Fn(usize, usize) -> bool,
) -> BTreeMap<Output, Witnesses> {
    let mut variants = BTreeMap::<Output, Witnesses>::new();
    for a in &visible.events {
        if !a.bindings.keys().eq(base.keys()) {
            continue;
        }
        for b in &visible.events {
            if !allows(a.line, b.line)
                || a.words.len() != b.words.len()
                || a.copied != b.copied
                || a.bindings == b.bindings
                || a.words.iter().zip(&b.words).filter(|(x, y)| x != y).count() != 1
            {
                continue;
            }
            let Some(alt) = transport(lower, base, a, b) else {
                continue;
            };
            if alt == *base || !base.iter().any(|(d, at)| alt.get(d) == Some(at)) {
                continue;
            }
            variants
                .entry(alt)
                .or_default()
                .pairs
                .insert((a.line, b.line));
        }
    }
    variants.retain(|_, x| x.independent().is_some());
    variants
}

// Diagnostic upper bound only. Give the existing contrast miner *all*
// training originals, even the ones normally hidden by the masking exercise.
#[cfg(test)]
impl Corpus {
    pub(in super::super) fn inspect_contrasts(&self, lower: &Lower) {
        let bases: BTreeSet<_> = self.events.iter().map(|o| &o.bindings).collect();
        let n: usize = bases.iter().map(|b| contrasts(lower, self, b).len()).sum();
        println!(
            "分房核查 全训练集读出模式 {} 有独立证据的有向对照 {}",
            bases.len(),
            n
        );
    }
}

impl Local {
    pub(super) fn normals(&self) -> BTreeMap<Probe, Vector> {
        self.keys
            .iter()
            .enumerate()
            .map(|(i, &key)| {
                let m = self.decoder.block(i);
                (
                    key,
                    std::array::from_fn(|a| {
                        (0..3).map(|b| self.decoder.axes[i][b] * m[b][a]).sum()
                    }),
                )
            })
            .collect()
    }
    pub(super) fn directions() -> impl Iterator<Item = Vector> {
        (0..8192).map(|i| {
            let z = 1. - 2. * (i as f64 + 0.5) / 8192.;
            let r = (1. - z * z).sqrt();
            let a = std::f64::consts::PI * (3. - 5f64.sqrt()) * i as f64;
            [a.cos() * r, a.sin() * r, z]
        })
    }
    // A witness of feasibility is sufficient. Missing the sampled directions
    // is never a reason to open a room.
    fn find_single(&self, p: &Pattern) -> Option<Vector> {
        Self::directions().find(|&v| {
            self.keys
                .iter()
                .enumerate()
                .all(|(d, k)| self.decoder.fires(v, d) == p.contains(k))
        })
    }
}

// The extra atom participates only on the conflicting readouts. Resolve
// each readout through exactly one room; never sum unaligned coordinates.
struct Trial {
    room: grow::ConflictRoom,
    keys: Vec<Probe>,
    base: usize,
    witness: [(usize, usize); 2],
    bound: f64,
}
impl Trial {
    fn read(&self, model: &Local, cell: usize) -> Option<Output> {
        let mut p = model.decode(model.codes[self.base]);
        for (k, yes) in self.keys.iter().zip(self.room.read_cell(cell)?) {
            if yes {
                p.insert(*k);
            } else {
                p.remove(k);
            }
        }
        let out: Output = p.iter().copied().collect();
        (out.len() == p.len()).then_some(out)
    }
}

#[derive(Default)]
struct Search {
    local: Option<Local>,
    roots: BTreeSet<Output>,
    single: BTreeSet<Output>,
    vectors: BTreeMap<Output, Vector>,
    trials: Vec<Trial>,
    proposals: BTreeSet<Output>,
    blocked: usize,
}
impl Search {
    fn choices(&self, growth: bool) -> BTreeSet<Output> {
        let mut out = self.single.clone();
        if let Some(m) = &self.local {
            if growth {
                for t in &self.trials {
                    if let Some(p) = t.read(m, 1) {
                        out.insert(p);
                    }
                }
            }
        }
        out
    }
}

enum Resolution {
    Fits(Vector),
    Inconclusive,
    Blocked(Option<Trial>),
}

// Shared geometric test for teacher-initiated and review-initiated exploration.
// The base must already decode correctly. A failed search is not a certificate.
fn resolve(
    lower: &Lower,
    visible: &Corpus,
    model: &Local,
    normals: &BTreeMap<Probe, Vector>,
    id: usize,
    base: &Output,
    other: &Output,
    witness: [(usize, usize); 2],
    rng: &mut FastRng,
) -> Resolution {
    let v = model.codes[id];
    let p = pattern(base);
    let h = pattern(other);
    if model.decode(v) != p || !h.iter().all(|k| normals.contains_key(k)) {
        return Resolution::Inconclusive;
    }
    let bound = infeasibility_margin(normals, &h);
    if bound < 1e-5 {
        return model
            .find_single(&h)
            .map_or(Resolution::Inconclusive, Resolution::Fits);
    }
    let Some(common) = model.keys.iter().find(|k| p.contains(k) && h.contains(k)) else {
        return Resolution::Blocked(None);
    };
    let changed: Vec<_> = model
        .keys
        .iter()
        .enumerate()
        .filter(|(_, k)| p.contains(k) != h.contains(k))
        .collect();
    let axes = changed
        .iter()
        .map(|&(i, _)| model.decoder.axes[i])
        .collect();
    let keys: Vec<_> = changed.iter().map(|&(_, k)| *k).collect();
    // Train only on the two sides of an observed contrast.
    // The query and the teacher bits never enter this loss.

    let side = |line| visible.events.iter().find(|o| o.line == line).unwrap();
    let observed = |(a, b)| {
        [side(a), side(b)].map(|o| {
            let aligned = transport(lower, base, side(a), o).unwrap();
            keys.iter().map(|&k| holds(&aligned, k)).collect()
        })
    };
    let rows = observed(witness[0]);
    let Some(room) = grow::ConflictRoom::fit(v, normals[common], axes, &rows, rng) else {
        return Resolution::Blocked(None);
    };
    if observed(witness[1])
        .iter()
        .enumerate()
        .any(|(i, x)| room.read_cell(i).as_ref() != Some(x))
    {
        return Resolution::Blocked(None);
    }
    let trial = Trial {
        room,
        keys,
        base: id,
        witness,
        bound,
    };
    if trial.read(model, 0).as_ref() != Some(base) || trial.read(model, 1).as_ref() != Some(other) {
        return Resolution::Blocked(None);
    }

    Resolution::Blocked(Some(trial))
}

fn search(
    lower: &Lower,
    visible: &Corpus,
    words: &[String],
    q: &Question,
    replies: &[(Probe, bool)],
    seed: u64,
) -> Search {
    let mut s = Search::default();
    let fits = |o: &Output| replies.iter().all(|&(k, v)| holds(o, k) == v);
    if q.profiles.is_empty()
        || q.profiles.keys().any(fits)
        || replies.iter().any(|&(k, b)| replies.contains(&(k, !b)))
    {
        return s;
    }
    let Some(focus) = q.focus else { return s };
    // Reopen the search beyond the examples that originally motivated
    // the question. Match the requested frame, leaving its pivot free.
    let mut frame = q.clone();
    frame.slots.insert(focus);
    for o in &visible.events {
        if frame.matches(words, &o.words) && fits(&o.bindings) {
            s.roots.insert(o.bindings.clone());
        }
    }
    if s.roots.is_empty() {
        return s;
    }
    let mut rng = FastRng::new(seed);
    let model = Local::fit(lower, visible, q, &mut rng);
    #[cfg(test)]
    let frozen = (model.codes.clone(), model.normals());
    let normals = model.normals();
    let mut tested = BTreeSet::new();
    for base in &s.roots {
        let p = pattern(base);
        let Some(id) = model.examples.iter().position(|x| x == &p) else {
            continue;
        };
        let v = model.codes[id];
        if model.decode(v) != p {
            continue;
        }
        s.single.insert(base.clone());
        s.vectors.insert(base.clone(), v);
        for (other, witnesses) in contrasts(lower, visible, base) {
            if !fits(&other) || s.roots.contains(&other) || !tested.insert(other.clone()) {
                continue;
            }
            let h = pattern(&other);
            if !h.iter().all(|k| normals.contains_key(k)) {
                continue;
            }
            s.proposals.insert(other.clone());
            match resolve(
                lower,
                visible,
                &model,
                &normals,
                id,
                base,
                &other,
                witnesses.independent().unwrap(),
                &mut rng,
            ) {
                Resolution::Fits(value) => {
                    s.vectors.insert(other.clone(), value);
                    s.single.insert(other);
                }
                Resolution::Inconclusive => {}
                Resolution::Blocked(trial) => {
                    s.blocked += 1;
                    s.trials.extend(trial);
                }
            }
        }
    }
    #[cfg(test)]
    assert_eq!(frozen, (model.codes.clone(), model.normals()));
    s.local = Some(model);
    s
}

// Questions are chosen before receiving each new bit. The teacher sees
// probes or a submitted profile on the other story, never target labels.
pub(super) struct Attempt {
    state: Search,
    questions: Vec<(Probe, bool)>,
    remaining: BTreeSet<Output>,
    accepted: Option<Output>,
}

pub(super) fn reopen(
    lower: &Lower,
    visible: &Corpus,
    words: &[String],
    q: &Question,
    replies: &[(Probe, bool)],
    seed: u64,
    mut teacher: impl FnMut(&Question) -> bool,
    grade: impl FnOnce(&Output) -> bool,
) -> Attempt {
    let state = search(lower, visible, words, q, replies, seed);
    let mut remaining = state.choices(true);
    let mut questions = vec![];
    while remaining.len() > 1 {
        let profiles: Profiles = remaining
            .iter()
            .cloned()
            .map(|p| (p, Group::new()))
            .collect();
        let eligible = remaining.iter().flat_map(|p| p.keys().copied()).collect();
        let Some(check) =
            Question::select(lower, q.focus, q.slots.clone(), profiles, &eligible, None)
        else {
            break;
        };
        let bit = teacher(&check);
        let previous = remaining.len();
        remaining.retain(|p| holds(p, check.probe) == bit);
        assert!(remaining.len() < previous);
        questions.push((check.probe, bit));
    }
    // Elimination alone never validates the survivor. Reject or abstain
    // without trying another candidate against the whole-answer oracle.
    let accepted = if remaining.len() == 1 {
        let candidate = remaining.first().unwrap();
        grade(candidate).then(|| candidate.clone())
    } else {
        None
    };
    Attempt {
        state,
        questions,
        remaining,
        accepted,
    }
}

#[derive(Default)]
pub(super) struct Report {
    cases: usize,
    proposed: usize,
    blocked: usize,
    grown: usize,
    preserved: usize,
    single_hits: usize,
    symbolic_hits: usize,
    hits: usize,
    new_hits: usize,
    asked: usize,
    solved: usize,
    wrong: usize,
    old: usize,
    grades: usize,
    transferred: usize,
    failed: usize,
}
impl Report {
    // This is the only part of the conflict path which sees the target.
    pub(super) fn score(
        &mut self,
        lower: &Lower,
        visible: &Corpus,
        target: &Observation,
        q: &Question,
        result: &Attempt,
    ) {
        let Attempt {
            state: s,
            questions,
            remaining: left,
            accepted,
        } = result;
        let before = s.choices(false);
        let choices = s.choices(true);
        let gold = &target.bindings;
        let seen = visible.events.iter().any(|o| &o.bindings == gold);
        self.cases += 1;
        self.proposed += s.proposals.len();
        self.symbolic_hits += usize::from(s.roots.contains(gold) || s.proposals.contains(gold));
        self.blocked += s.blocked;
        self.grown += s.trials.len();
        self.old += before.len();
        self.preserved += before.intersection(&choices).count();
        self.single_hits += usize::from(before.contains(gold));
        self.hits += usize::from(choices.contains(gold));
        self.new_hits += usize::from(!seen && choices.contains(gold) && !before.contains(gold));
        self.asked += questions.len();
        self.solved += usize::from(left.len() == 1 && left.contains(gold));
        self.wrong += usize::from(left.len() == 1 && !left.contains(gold));
        self.grades += usize::from(left.len() == 1);
        let hit = accepted.as_ref() == Some(gold);
        self.transferred += usize::from(hit);
        self.failed += usize::from(accepted.is_some() && !hit);
        let display = |p: &Output| {
            p.iter()
                .map(|(&d, &at)| rendered(lower, &target.words, d, at))
                .collect::<Answer>()
        };
        let ask: Vec<_> = questions
            .iter()
            .map(|&((d, at), yes)| (rendered(lower, &q.pattern(&target.words), d, at), yes))
            .collect();
        println!("  冲突 目标行 {} 旧池 {} 对照 {} 约束冲突 {} 开房 {} 命中 {}/{} 再问 {:?} 余 {} 另例通过 {} 迁移正确 {}",target.line,before.len(),s.proposals.len(),s.blocked,s.trials.len(),before.contains(gold),choices.contains(gold),ask,left.len(),accepted.is_some(),hit);
        for t in &s.trials {
            let m = s.local.as_ref().unwrap();
            println!(
                "    临时房 原文 {:?} 界 {:.6} 原读出 {:?} 切换 {:?}",
                t.witness,
                t.bound,
                display(&t.read(m, 0).unwrap()),
                display(&t.read(m, 1).unwrap())
            );
        }
    }
    pub(super) fn print(&self, seed: u64) {
        println!("seed {seed} 只看原文对照 候选覆盖 {}", self.symbolic_hits);
        println!("seed {seed} 冲突重探 触发 {} 对照 {} 不可行 {} 新房 {} 旧候选保留 {}/{} 单元命中 {} 扩容命中 {} 新组合新增命中 {} 再问 {} 唯一正确 {} 唯一错误 {} 另例整组核查 {} 迁移正确 {} 迁移错误 {}",self.cases,self.proposed,self.blocked,self.grown,self.preserved,self.old,self.single_hits,self.hits,self.new_hits,self.asked,self.solved,self.wrong,self.grades,self.transferred,self.failed);
    }
}
#[cfg(test)]
pub(super) fn check_trial(incomplete: Attempt, denied: Attempt, run: Attempt, gold: &Output) {
    assert!(incomplete.state.trials.is_empty() && incomplete.questions.is_empty());
    assert!(denied.accepted.is_none());
    assert_eq!(denied.questions, run.questions);
    assert_eq!(denied.state.choices(true), run.state.choices(true));
    let old = run.state.choices(false);
    let grown = run.state.choices(true);
    assert!(old.is_subset(&grown));
    assert!(!old.contains(gold));
    assert!(grown.contains(gold));
    assert_eq!(run.accepted.as_ref(), Some(gold));
    assert_eq!(run.state.choices(false), old);
    assert!(!run.questions.is_empty());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certificate_distinguishes_joint_conflict_from_search_failure() {
        let normals = BTreeMap::from([((0, 0), [1., 0., 0.]), ((1, 0), [-1., 0., 0.])]);
        let either = Pattern::from([(0, 0)]);
        let both = Pattern::from([(0, 0), (1, 0)]);
        assert_eq!(infeasibility_margin(&normals, &either), 0.);
        assert!(infeasibility_margin(&normals, &both) > 0.4);
    }

    #[test]
    fn overlapping_sources_do_not_count_as_independent() {
        let mut w = Witnesses::default();
        w.pairs.extend([(1, 2), (2, 1), (1, 3)]);
        assert!(w.independent().is_none());
        w.pairs.insert((3, 4));
        assert!(w.independent().is_some());
    }
}
