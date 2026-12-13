//! Contrast hypotheses between already proposed occurrences. The verifier
//! never receives either route's scores or the answer key for an event.
use super::*;
mod equivalent;
use equivalent::third;
pub(crate) use third::experience::Classroom;
pub(in super::super) use third::experience::Tutor;

// Match the kth occurrence, not a set of types. Both coordinates survive
// cancellation. In particular identical multisets can still invert order.
#[derive(Debug, PartialEq)]
struct Difference {
    common: Vec<(usize, usize)>,
    left: Vec<usize>,
    right: Vec<usize>,
    inversions: usize,
}
fn compare<T: Eq>(a: &[T], b: &[T]) -> Difference {
    let mut used = vec![false; b.len()];
    let mut common = Vec::new();
    let mut left = Vec::new();
    let mut inversions = 0;
    for (i, x) in a.iter().enumerate() {
        if let Some(j) = b
            .iter()
            .enumerate()
            .find_map(|(j, y)| (!used[j] && x == y).then_some(j))
        {
            inversions += common.iter().filter(|&&(_, k)| k > j).count();
            common.push((i, j));
            used[j] = true;
        } else {
            left.push(i);
        }
    }
    let right = (0..b.len()).filter(|&j| !used[j]).collect();
    Difference {
        common,
        left,
        right,
        inversions,
    }
}
fn omit<T: Clone>(items: &[T], i: usize) -> Vec<T> {
    let mut copy = items.to_vec();
    copy.remove(i);
    copy
}
fn exchange<T: Clone>(items: &[T], a: usize, b: usize) -> Vec<T> {
    let mut copy = items.to_vec();
    copy.swap(a, b);
    copy
}

// Compare two positions, never their names or their route scores. A
// shared relation cancels only for the same occurrence. The second view
// can thus keep a word which is on the same side but at a different offset.
#[derive(Clone, Copy, Debug)]
enum View {
    Order,
    Offset,
}

type Key = (String, isize);
#[derive(Debug, Clone, PartialEq, Eq)]
struct Edge {
    key: Key,
    left: bool,
}
impl Edge {
    fn sign(&self) -> f64 {
        if self.left {
            1.
        } else {
            -1.
        }
    }
}

fn contrast(t: &[Token], a: usize, b: usize, view: View) -> Vec<Edge> {
    let edges = |at: usize| {
        (0..t.len())
            .filter(|&k| k != a && k != b)
            .map(|k| {
                let z = k as isize - at as isize;
                (
                    k,
                    match view {
                        View::Order => z.signum(),
                        View::Offset => z,
                    },
                )
            })
            .collect::<Vec<_>>()
    };
    let first = edges(a.min(b));
    let second = edges(a.max(b));
    let delta = compare(&first, &second);
    let mut out = Vec::new();
    for (indices, items, left) in [(delta.left, first, true), (delta.right, second, false)] {
        for i in indices {
            let (k, z) = items[i];
            out.push(Edge {
                key: (t[k].text.clone(), z),
                left,
            });
        }
    }
    out
}

#[derive(Clone)]
struct Pair {
    sample: usize,
    field: usize,
    anchors: Vec<Edge>,
    earlier: bool,
}

impl Pair {
    fn matches(&self, words: &[Edge]) -> bool {
        let mut available = self.anchors.iter();
        words.iter().all(|w| available.any(|k| k == w))
    }
}

fn pairs(lower: &Lower, rows: &[Example], view: View) -> Vec<Pair> {
    let mut out = vec![];
    for (sample, r) in rows.iter().enumerate() {
        let t = lower.encoder.surface(r.event, false);
        for (field, &p) in r.truth.iter().enumerate() {
            let Some(at) = p else {
                continue;
            };
            if !matches!(lower.fields[field].kind, Continuation::Span(..)) {
                continue;
            }
            for rival in 0..t.len() {
                let delta = contrast(&t, at, rival, view);
                if !delta.is_empty() {
                    out.push(Pair {
                        sample,
                        field,
                        anchors: delta,
                        earlier: at < rival,
                    });
                }
            }
        }
    }
    out
}

// Each observed word can grow 3D keys for observed relative positions. These are
// in one new, shared local basis with the learned field queries. Gradients
// are accumulated per parameter; only scalar attentions are combined.
struct Verifier {
    view: View,
    q: BTreeMap<usize, Vector>,
    k: BTreeMap<Key, Vector>,
    evidence: Vec<Pair>,
    split: usize,
}

impl Verifier {
    fn fit(lower: &Lower, rows: &[Example], seed: u64, view: View) -> Self {
        let split = rows.len() * 3 / 4;
        let evidence = pairs(lower, rows, view);
        Self::learn(evidence, split, seed, view)
    }

    fn learn(evidence: Vec<Pair>, split: usize, seed: u64, view: View) -> Self {
        let mut q = BTreeMap::new();
        let mut k = BTreeMap::new();
        let mut rng = FastRng::new(seed);
        let mut schedule = vec![];
        for (i, p) in evidence
            .iter()
            .enumerate()
            .filter(|(_, p)| p.sample < split)
        {
            q.entry(p.field).or_insert_with(|| rand_unit3(&mut rng));
            for w in &p.anchors {
                k.entry(w.key.clone()).or_insert([0.; 3]);
            }
            schedule.push(i);
        }
        let mut model = Self {
            view,
            q,
            k,
            evidence,
            split,
        };
        for _ in 0..100 {
            for i in (1..schedule.len()).rev() {
                let j = rng.next_u64() as usize % (i + 1);
                schedule.swap(i, j);
            }
            let mut changed = false;
            for &idx in &schedule {
                let p = &model.evidence[idx];
                let head = model.q[&p.field];
                let sign = if p.earlier { 1. } else { -1. };
                let gap = 0.6 - sign * model.margin(p.field, &p.anchors);
                if gap <= 1e-5 {
                    continue;
                }
                changed = true;
                let rate = 0.04 * gap.min(1.) * sign / p.anchors.len() as f64;
                let mut dq = [0.; 3];
                let mut updates = BTreeMap::new();
                for word in &p.anchors {
                    let key = model.k[&word.key];
                    let step = rate * word.sign() * 2. * (0.5 + dot3(head, key)).max(0.);
                    dq = add3(dq, scale3(key, step));
                    *updates.entry(&word.key).or_insert(0.) += step;
                }
                for (id, step) in updates {
                    let key = model.k.get_mut(id).unwrap();
                    *key = add3(*key, scale3(head, step));
                }
                model.q.insert(p.field, unit3(add3(head, dq)));
            }
            if !changed {
                break;
            }
        }
        model
    }

    fn margin(&self, d: usize, words: &[Edge]) -> f64 {
        let Some(&head) = self.q.get(&d) else {
            return 0.;
        };
        self.score(head, words)
    }
    fn score(&self, head: Vector, words: &[Edge]) -> f64 {
        words
            .iter()
            .filter_map(|w| Some(w.sign() * (relu2(0.5 + dot3(head, *self.k.get(&w.key)?)) - 0.25)))
            .sum()
    }

    // Certification always uses real events. A single contrary witness
    // vetoes the hypothesis; repeated rivals in one event count only once.
    fn support(&self, d: usize, words: &[Edge], earlier: bool) -> Result<[usize; 2], Rejected> {
        if words.is_empty() {
            return Err(Rejected::Empty);
        }
        let mut observed = [BTreeSet::new(), BTreeSet::new()];
        for p in self.evidence.iter().filter(|p| p.field == d) {
            if !p.matches(words) {
                continue;
            }
            if p.earlier != earlier {
                return Err(Rejected::Contrary);
            }
            observed[usize::from(p.sample >= self.split)].insert(p.sample);
        }
        let counts = observed.map(|s| s.len());
        (counts[0] >= 2 && counts[1] > 0)
            .then_some(counts)
            .ok_or(Rejected::Sparse)
    }

    fn propose(
        &self,
        t: &[Token],
        d: usize,
        a: usize,
        b: usize,
        protect: bool,
    ) -> Result<(usize, Vec<Edge>), Rejected> {
        let head = *self.q.get(&d).ok_or(Rejected::Weak)?;
        self.reduce(head, contrast(t, a, b, self.view), d, a, b, protect)
    }

    fn reduce(
        &self,
        head: Vector,
        mut edges: Vec<Edge>,
        d: usize,
        a: usize,
        b: usize,
        protect: bool,
    ) -> Result<(usize, Vec<Edge>), Rejected> {
        if a == b {
            return Err(Rejected::Empty);
        }
        if edges.is_empty() {
            return Err(Rejected::Empty);
        }
        let margin = self.score(head, &edges);
        if !margin.is_finite() || margin.abs() < 0.5 {
            return Err(Rejected::Weak);
        }
        let earlier = margin > 0.;
        // A score-preserving deletion can destroy a distinction already
        // learned. Only the fit partition can veto a deletion here. Once
        // a contrary subsequence matches, further deletions cannot fix it.
        loop {
            let before = edges.len();
            for i in (0..edges.len()).rev() {
                let trial = omit(&edges, i);
                let z = self.score(head, &trial);
                if z.abs() >= 0.5 && (z > 0.) == earlier {
                    if protect
                        && self.evidence.iter().any(|p| {
                            p.sample < self.split
                                && p.field == d
                                && p.earlier != earlier
                                && p.matches(&trial)
                        })
                    {
                        continue;
                    }
                    edges = trial;
                }
            }
            if edges.len() == before {
                break;
            }
        }
        Ok((if earlier { a.min(b) } else { a.max(b) }, edges))
    }

    fn certify(
        &self,
        d: usize,
        first: usize,
        (at, edges): (usize, Vec<Edge>),
    ) -> Result<Decision, Rejected> {
        let support = self.support(d, &edges, at == first)?;
        Ok(Decision { at, edges, support })
    }
}
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Rejected {
    Empty,
    Weak,
    Contrary,
    Sparse,
}

#[derive(Debug)]
struct Decision {
    at: usize,
    edges: Vec<Edge>,
    support: [usize; 2],
}

fn agree(votes: &[Result<Decision, Rejected>]) -> Option<usize> {
    let mut accepted = votes.iter().filter_map(|x| x.as_ref().ok().map(|v| v.at));
    let at = accepted.next()?;
    accepted.all(|v| v == at).then_some(at)
}

#[derive(Default, Debug)]
struct Effect {
    trials: usize,
    changes: usize,
}
impl Effect {
    fn see(&mut self, changed: bool) {
        self.trials += 1;
        self.changes += usize::from(changed);
    }
}
#[derive(Default)]
struct Experiments {
    words: Effect,
    swapped: Effect,
    rooms: Effect,
    fields: Effect,
    slots: Effect,
    priorities: Effect,
    common: usize,
    only: usize,
}

impl Event<'_> {
    fn rebuild(&self, words: &[String]) -> Event<'_> {
        let t = self.lower.encoder.occurrences(words, false);
        let anon = self.lower.encoder.occurrences(words, true);
        let asked = dispatch(self.lower, &t);
        Event {
            lower: self.lower,
            lex: self.lex,
            probes: self.probes,
            t,
            anon,
            asked,
        }
    }
}

// These interventions only measure sensitivity. They never create a
// positive example and their outputs cannot vote in the decision.
fn intervene(e: &Event, d: usize, a: &Claim, b: &Claim, budget: usize, stats: &mut Experiments) {
    let left: Vec<_> = a.via.iter().copied().collect();
    let right: Vec<_> = b.via.iter().copied().collect();
    let delta = compare(&left, &right);
    stats.common += delta.common.len();
    stats.only += delta.left.len() + delta.right.len();
    let mut blocked = a.via.clone();
    blocked.insert(Cell::Field(d));
    let probe = |ev: &Event, off: Path| {
        ev.search(off, Policy::Explore, budget)
            .known
            .get(&d)
            .map(|p| p.at)
    };
    for (keyset, claim) in [(Path::new(), a), (blocked, b)] {
        for &key in &claim.via {
            let mut off = keyset.clone();
            off.insert(key);
            let stat = if matches!(key, Cell::Field(_)) {
                &mut stats.fields
            } else {
                &mut stats.slots
            };
            stat.see(probe(e, off) != Some(claim.at));
        }
    }
    for &i in &delta.left {
        for &j in &delta.right {
            let replay = e.replay(
                Path::new(),
                Policy::Explore,
                budget,
                Some((left[i], right[j])),
            );
            if replay.swapped {
                stats
                    .priorities
                    .see(replay.known.get(&d).map(|x| x.at) != Some(a.at));
            }
        }
    }
    let words: Vec<_> = e.t.iter().map(|t| t.text.clone()).collect();
    let rooms: BTreeSet<_> =
        e.t.iter()
            .flat_map(|t| {
                t.prior
                    .iter()
                    .map(|p| p.0)
                    .chain(t.inferred.iter().map(|p| p.0))
            })
            .collect();
    for room in rooms {
        let mut trial = e.rebuild(&words);
        for t in trial.t.iter_mut().chain(&mut trial.anon) {
            t.prior.retain(|p| p.0 != room);
            t.inferred.retain(|p| p.0 != room);
        }
        trial.asked = dispatch(trial.lower, &trial.t);
        stats.rooms.see(probe(&trial, Path::new()) != Some(a.at));
    }
    for i in 0..words.len() {
        if i == a.at || i == b.at {
            continue;
        }
        let trial = e.rebuild(&omit(&words, i));
        let at = probe(&trial, Path::new()).map(|p| p + usize::from(p >= i));
        stats.words.see(at != Some(a.at));
    }
    let trial = e.rebuild(&exchange(&words, a.at, b.at));
    // Compare occurrence identities after undoing the swap.
    stats.swapped.see(probe(&trial, Path::new()) != Some(b.at));
}

#[derive(Default)]
struct Scores {
    before: usize,
    after: usize,
    retained: usize,
    disputes: usize,
    solved: usize,
    switched: usize,
    gained: usize,
    loss: usize,
    neither: usize,
    correct: usize,
    wrong: usize,
    base_hits: usize,
    base_extra: usize,
    hits: usize,
    extra: usize,
    passed: Vec<usize>,
    possible: usize,
}
fn evaluate(
    models: &[Verifier; 2],
    mut archive: Option<&mut third::experience::Archive>,
    higher: Option<&equivalent::Bank>,
    lessons: Option<&[Example]>,
    lower: &Lower,
    lex: &Lexicon,
    probes: &Probes,
    raw: &str,
    name: &str,
    seed: u64,
    verbose: bool,
) {
    let mut m = Scores::default();
    let mut retry = third::Report::default();
    let mut rejected = [[0usize; 4]; 2];
    let mut accepted = [0usize; 2];
    let mut ungated = [[0usize; 3]; 2];
    let mut score_only = [0usize; 3];
    let mut added = [0usize; 3];
    let mut masked = [0usize; 4];
    let mut disagree = 0;
    let mut stats = Experiments::default();
    let budget = capacity(lower, lex);
    for (index, case) in stories(raw).into_iter().enumerate() {
        let e = Event::new(lower, lex, probes, case.event);
        let log = e.search(Path::new(), Policy::Explore, budget);
        let mut original = Answer::new();
        let mut output = Answer::new();
        let mut choices = vec![];
        let mut draft = third::Draft::default();
        let mut audit = vec![];
        for (&d, a) in &log.known {
            if let Some(results) = higher.and_then(|bank| bank.audit(&models[1], &e.t, d)) {
                audit.push((d, results));
            }
            let mut chosen = a.at;
            let mut verified = false;
            let mut other = None;
            if let Some(b) = e.alternative(d, a, budget).known.get(&d) {
                other = Some(b.clone());
                if a.at == b.at {
                    verified = true;
                    m.retained += 1;
                } else {
                    m.disputes += 1;
                    if raw != STORIES {
                        intervene(&e, d, a, b, budget, &mut stats);
                    }
                    let mut raw_choices = [None; 2];
                    let votes = [0, 1].map(|i| {
                        let proposal = models[i].propose(&e.t, d, a.at, b.at, true)?;
                        raw_choices[i] = Some(proposal.0);
                        models[i].certify(d, a.at.min(b.at), proposal)
                    });
                    for (i, vote) in votes.iter().enumerate() {
                        match vote {
                            Ok(_) => accepted[i] += 1,
                            Err(reason) => rejected[i][*reason as usize] += 1,
                        }
                    }
                    let prior = agree(&votes);
                    // No arbitration of incompatible verified votes. Only
                    // try a new abstraction if both older views abstained.
                    let extra = higher
                        .filter(|_| votes.iter().all(Result::is_err))
                        .and_then(|bank| bank.predict(&e.t, d, a.at, b.at));
                    let verdict = prior.or_else(|| extra.as_ref().map(|v| v.at));
                    if let Some(at) = verdict {
                        verified = true;
                        chosen = at;
                        m.solved += 1;
                        m.switched += usize::from(chosen == b.at);
                    } else if votes.iter().any(Result::is_ok) {
                        disagree += 1;
                    }
                    if verbose {
                        if let Some(v) = &extra {
                            println!("    高层复用 {v:?}");
                        }
                        let evidence = votes
                            .each_ref()
                            .map(|x| x.as_ref().map(|v| (v.at, &v.edges, v.support)));
                        println!(
                            "  题{} {}@{} / {}@{} 证据 {evidence:?} 最终 {}",
                            index + 1,
                            lower.render(d, &e.t, a.at),
                            a.at,
                            lower.render(d, &e.t, b.at),
                            b.at,
                            lower.render(d, &e.t, chosen)
                        );
                        for (model, vote) in models.iter().zip(&votes) {
                            if let Ok(v) = vote {
                                let removed: Vec<_> = (0..v.edges.len())
                                    .map(|i| model.margin(d, &omit(&v.edges, i)))
                                    .collect();
                                println!(
                                    "    {:?} 保留项得分 {:.3} 逐项去除后 {:.3?}",
                                    model.view,
                                    model.margin(d, &v.edges),
                                    removed
                                );
                            }
                        }
                    }
                    let control = models.each_ref().map(|model| {
                        let p = model.propose(&e.t, d, a.at, b.at, false)?;
                        model.certify(d, a.at.min(b.at), p)
                    });
                    choices.push((
                        d,
                        a.at,
                        b.at,
                        chosen,
                        verdict.is_some(),
                        raw_choices,
                        agree(&control),
                        extra.is_some(),
                    ));
                }
            }
            original.insert(lower.render(d, &e.t, a.at));
            output.insert(lower.render(d, &e.t, chosen));
            if lessons.is_some() || archive.is_some() {
                draft.record(d, a, other, chosen, verified);
            }
        }
        // No access to evaluation continuations until every choice is sealed.
        let gold: Answer = case.rest.iter().map(|s| s.to_string()).collect();
        if let Some(book) = archive.as_deref_mut() {
            book.capture(&e, &log, &draft, &gold, raw);
        }
        if let (Some(rows), Some(bank)) = (lessons, higher) {
            retry.grade(&e, bank, rows, draft, &gold, index + 1);
        }
        for (d, results) in audit {
            masked[0] += 1;
            for (i, at) in results.into_iter().enumerate() {
                masked[i + 1] +=
                    usize::from(at.is_some_and(|p| gold.contains(&lower.render(d, &e.t, p))));
            }
        }
        for (d, a, b, at, accepted, raw_choices, control, reused) in choices {
            let yes = |at| gold.contains(&lower.render(d, &e.t, at));
            if reused {
                added[0] += 1;
                added[1] += usize::from(!yes(a) && yes(at));
                added[2] += usize::from(yes(a) && !yes(at));
            }
            if let Some(k) = control {
                score_only[0] += 1;
                score_only[1] += usize::from(!yes(a) && yes(k));
                score_only[2] += usize::from(yes(a) && !yes(k));
            }
            for (counts, raw_choice) in ungated.iter_mut().zip(raw_choices) {
                if let Some(k) = raw_choice {
                    counts[0] += 1;
                    counts[1] += usize::from(!yes(a) && yes(k));
                    counts[2] += usize::from(yes(a) && !yes(k));
                }
            }
            m.possible += usize::from(!yes(a) && yes(b));
            m.neither += usize::from(!yes(a) && !yes(b));
            if accepted {
                m.gained += usize::from(!yes(a) && yes(at));
                m.loss += usize::from(yes(a) && !yes(at));
                m.correct += usize::from(yes(at));
                m.wrong += usize::from(!yes(at));
            }
        }
        m.before += usize::from(original == gold);
        m.after += usize::from(output == gold);
        m.base_hits += original.intersection(&gold).count();
        m.base_extra += original.difference(&gold).count();
        m.hits += output.intersection(&gold).count();
        m.extra += output.difference(&gold).count();
        if output == gold {
            m.passed.push(index + 1);
        }
    }
    println!("seed {seed} {name}裁决 整题 {} {} 命中 {} {} 多报 {} {} 同位 {} 分歧 {} 可纠正 {} 都错 {} 有证据 {} 改选 {} 纠正 {} 误改 {} 证据对 {} 错 {}",m.before,m.after,m.base_hits,m.hits,m.base_extra,m.extra,m.retained,m.disputes,m.possible,m.neither,m.solved,m.switched,m.gained,m.loss,m.correct,m.wrong);
    if raw == COMPOSITION {
        println!("  对比通过 {:?}", m.passed);
    }
    if higher.is_some() {
        println!("seed {seed} {name}遮词位 总数/高层/换词/原定位 {masked:?}");
        println!("seed {seed} {name}复用 新裁决/纠正/误改 {added:?}");
    }
    if lessons.is_some() {
        retry.print(seed, name);
    }
    if raw != STORIES {
        println!("seed {seed} {name}对照 各路通过 {accepted:?} 空/弱/矛盾/不足 {rejected:?} 互斥 {disagree} 未复核的选择/纠正/误改 {ungated:?} 仅按分数删后复核 {score_only:?}");
        println!("seed {seed} {name}干预 变化/次数 去词 {}/{} 换位 {}/{} 去房 {}/{} 去读出 {}/{} 去高层 {}/{} 交换路径调度 {}/{} 路径共有 {} 独有 {}",stats.words.changes,stats.words.trials,stats.swapped.changes,stats.swapped.trials,stats.rooms.changes,stats.rooms.trials,stats.fields.changes,stats.fields.trials,stats.slots.changes,stats.slots.trials,stats.priorities.changes,stats.priorities.trials,stats.common,stats.only);
    }
}

// A repeated word can have more than one possible counterpart. Only
// report order changes that no equally complete alignment can avoid.
fn forced_reorder<T: Eq>(x: &[T], y: &[T], delta: &Difference) -> bool {
    if delta.inversions == 0 {
        return false;
    }
    let mut lengths = vec![0; y.len() + 1];
    for a in x {
        let mut previous = 0;
        for (i, b) in y.iter().enumerate() {
            let old = lengths[i + 1];
            lengths[i + 1] = if a == b {
                previous + 1
            } else {
                old.max(lengths[i])
            };
            previous = old;
        }
    }
    lengths[y.len()] < delta.common.len()
}

type Observation = (Vec<String>, Vec<(usize, Option<String>)>);
fn surfaces(lower: &Lower, rows: &[Example]) -> Vec<Observation> {
    let samples: Vec<_> = rows
        .iter()
        .map(|r| {
            let words: Vec<_> = lower
                .encoder
                .surface(r.event, false)
                .into_iter()
                .map(|t| t.text)
                .collect();
            let effects: Vec<_> = r
                .truth
                .iter()
                .enumerate()
                .filter_map(|(d, p)| {
                    let at = (*p)?;
                    let word = matches!(lower.fields[d].kind, Continuation::Span(..))
                        .then(|| words[at].clone());
                    Some((d, word))
                })
                .collect();
            (words, effects)
        })
        .collect();
    samples
}

fn inspect_pairs(lower: &Lower, rows: &[Example], seed: u64, verbose: bool) {
    let samples = surfaces(lower, rows);
    let mut reorder = Effect::default();
    let mut substitute = Effect::default();
    let mut joint = Effect::default();
    let mut best = None;
    for (i, (x, fx)) in samples.iter().enumerate() {
        for (j, (y, fy)) in samples[..i].iter().enumerate() {
            let delta = compare(x, y);
            let result = compare(fx, fy);
            let changed = !result.left.is_empty() || !result.right.is_empty();
            if forced_reorder(x, y, &delta) {
                if delta.left.is_empty() && delta.right.is_empty() {
                    reorder.see(changed);
                } else {
                    joint.see(changed);
                }
                let rank = (
                    !changed,
                    delta.common.len(),
                    std::cmp::Reverse(delta.left.len() + delta.right.len()),
                );
                if best.is_none_or(|(prior, _, _, _)| rank > prior) {
                    best = Some((rank, i, j, result.common.len()));
                }
            } else if x.len() == y.len() && x.iter().zip(y).filter(|(a, b)| a != b).count() == 1 {
                substitute.see(changed);
            }
        }
    }
    println!(
        "seed {seed} 自然对照 后文变化/事件对 纯换序 {}/{} 单词替换 {}/{} 换序伴增删 {}/{}",
        reorder.changes,
        reorder.trials,
        substitute.changes,
        substitute.trials,
        joint.changes,
        joint.trials
    );
    if let Some(((_, n, _), i, j, m)) = best.filter(|_| verbose) {
        println!(
            "  共有词位 {n} 有逆序 共有后文 {m} {} / {}",
            rows[i].event, rows[j].event
        );
    }
}

pub(super) fn run(
    lower: &Lower,
    lex: &Lexicon,
    rows: &[Example],
    probes: &Probes,
    seed: u64,
    verbose: bool,
    mode: Mode,
) {
    inspect_pairs(lower, rows, seed, verbose);
    let models = [View::Order, View::Offset].map(|view| {
        let model = Verifier::fit(lower, rows, seed, view);
        println!(
            "seed {seed} 对比学习{view:?} 关系 {} 锚点 {} 对比次数 {}",
            model.q.len(),
            model.k.len(),
            model.evidence.len()
        );
        model
    });
    let higher = (mode != Mode::Contrast)
        .then(|| equivalent::Bank::fit(lower, rows, &models[1], seed, verbose));
    let mut archive = matches!(
        mode,
        Mode::Experience | Mode::Uncertainty | Mode::Ask | Mode::Cycle
    )
    .then(third::experience::Archive::default);
    for (name, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
        evaluate(
            &models,
            archive.as_mut(),
            higher.as_ref(),
            matches!(mode, Mode::Third | Mode::Experience).then_some(rows),
            lower,
            lex,
            probes,
            raw,
            name,
            seed,
            raw == COMPOSITION,
        );
    }
    if let (Some(book), Some(bank)) = (archive, higher.as_ref()) {
        book.run(
            lower,
            lex,
            &probes,
            bank,
            rows,
            seed,
            matches!(mode, Mode::Uncertainty | Mode::Ask | Mode::Cycle)
                .then_some((&models[1], mode)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_keeps_repetitions_and_reversals() {
        let original = [1, 2, 1, 3];
        let d = compare(&original, &[1, 1, 2, 4]);
        assert_eq!(d.common, [(0, 0), (1, 2), (2, 1)]);
        assert_eq!(d.inversions, 1);
        assert!(forced_reorder(&original, &[1, 1, 2, 4], &d));
        assert!(!forced_reorder(
            &[1, 2, 3],
            &[3, 2, 3],
            &compare(&[1, 2, 3], &[3, 2, 3])
        ));
        assert_eq!(d.left, [3]);
        assert_eq!(d.right, [3]);
        assert_eq!(compare(&[1, 1], &[1]).left, [1]);
        assert_eq!(omit(&original, 1), [1, 1, 3]);
        assert_eq!(exchange(&original, 1, 2), [1, 1, 2, 3]);
        assert_eq!(original, [1, 2, 1, 3]);
    }

    #[test]
    fn evidence_counts_events_and_vetoes_conflicts() {
        let edges = vec![Edge {
            key: ("x".into(), 1),
            left: true,
        }];
        let pair = |sample, earlier| Pair {
            sample,
            field: 0,
            anchors: edges.clone(),
            earlier,
        };
        let mut model = Verifier {
            view: View::Order,
            q: BTreeMap::new(),
            k: BTreeMap::new(),
            evidence: vec![pair(0, true), pair(0, true), pair(2, true)],
            split: 2,
        };
        assert_eq!(model.support(0, &edges, true), Err(Rejected::Sparse));
        model.evidence.push(pair(1, true));
        assert_eq!(model.support(0, &edges, true), Ok([2, 1]));
        assert_eq!(model.support(1, &edges, true), Err(Rejected::Sparse));
        model.evidence.push(pair(3, false));
        assert_eq!(model.support(0, &edges, true), Err(Rejected::Contrary));
        let vote = |at| {
            Ok(Decision {
                at,
                edges: edges.clone(),
                support: [2, 1],
            })
        };
        assert_eq!(agree(&[vote(0), vote(1)]), None);
        assert_eq!(agree(&[Err(Rejected::Weak), vote(1)]), Some(1));
        assert_eq!(agree(&[Err(Rejected::Empty)]), None);
    }

    #[test]
    fn verification_rows_do_not_train_keys_and_candidates_have_no_privileged_order() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut s = Student::new(&memory, &brain, 31, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            s.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&s).unwrap();
        let rows = observations(&lower);
        let words = ["x", "y", "x", "z"].map(String::from);
        let t = lower.encoder.occurrences(&words, false);
        assert!(contrast(&t, 0, 1, View::Order).is_empty());
        assert_eq!(contrast(&t, 0, 2, View::Order).len(), 2);
        assert_eq!(contrast(&t, 0, 2, View::Offset).len(), 4);
        for view in [View::Order, View::Offset] {
            let model = Verifier::fit(&lower, &rows, 31, view);
            let mut stripped = rows.clone();
            for r in &mut stripped[model.split..] {
                r.truth.fill(None);
            }
            let other = Verifier::fit(&lower, &stripped, 31, view);
            assert_eq!(model.q, other.q);
            assert_eq!(model.k, other.k);
            let mut verified = 0;
            for r in &rows[model.split..] {
                let t = lower.encoder.surface(r.event, false);
                for (&d, _) in &model.q {
                    let Some(at) = r.truth[d] else {
                        continue;
                    };
                    for b in 0..t.len() {
                        let decision = model.propose(&t, d, at, b, true);
                        assert_eq!(decision, other.propose(&t, d, at, b, true));
                        assert_eq!(decision, model.propose(&t, d, b, at, true));
                        assert_eq!(
                            decision,
                            model.propose(&exchange(&t, at, b), d, at, b, true)
                        );
                        let Ok(p) = decision else {
                            continue;
                        };
                        assert!(other.certify(d, at.min(b), p.clone()).is_err());
                        if let Ok(v) = model.certify(d, at.min(b), p) {
                            assert_eq!(v.at, at);
                            verified += 1;
                        }
                    }
                }
            }
            assert!(verified > 0);
        }
    }
}
