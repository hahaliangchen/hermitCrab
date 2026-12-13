//! Event-local recursion. Only teacher-validated submissions and literal
//! training events can teach the input gate. Hold the query and its answer
//! outside the gate until the next decisions are complete.
use super::*;
mod feedback;
pub(crate) use feedback::Feedback;

#[derive(Default)]
pub(in super::super) struct Journal {
    excluded: Group,
    episodes: BTreeMap<usize, Episode>,
}
struct Episode {
    words: Vec<String>,
    free: Group,
    rejected: BTreeSet<Output>,
    attempt: Attempt,
}
impl Journal {
    pub(in super::super) fn exclude(&mut self, line: usize) {
        self.excluded.insert(line);
    }
    pub(in super::super) fn record(
        &mut self,
        line: usize,
        words: &[String],
        question: &Question,
        initial: [(Probe, bool); 2],
        attempt: Attempt,
    ) {
        self.exclude(line);
        // A missing answer, rejection of a whole story, or an attempted
        // edit cannot be interpreted as a positive label for some other path.
        let rejected = question
            .profiles
            .keys()
            .cloned()
            .chain(attempt.state.choices(true))
            .filter(|p| {
                initial
                    .iter()
                    .chain(&attempt.questions)
                    .any(|&(k, y)| holds(p, k) != y)
            })
            .collect();
        self.episodes.entry(line).or_insert_with(|| Episode {
            words: words.to_vec(),
            free: question.slots.clone(),
            rejected,
            attempt,
        });
    }
}

// Re-read a choice via the actual room. If the old room was sufficient,
// use the existing single-vector path, including its original 3D readout.
enum Route<'a> {
    Split(&'a Local, &'a Trial),
    Single(&'a Local, [Vector; 2]),
}
impl Route<'_> {
    fn read(&self, i: usize) -> Option<Output> {
        match self {
            Self::Split(m, t) => t.read(m, i),
            Self::Single(m, v) => {
                let p = m.decode(*v.get(i)?);
                let out: Output = p.iter().copied().collect();
                (p.len() == out.len()).then_some(out)
            }
        }
    }
}
fn fields(o: &Output) -> Group {
    o.keys().copied().collect()
}

impl Episode {
    fn route(&self) -> Option<Route<'_>> {
        let keep = self.attempt.accepted.as_ref()?;
        let s = &self.attempt.state;
        let model = s.local.as_ref()?;
        let witnessed = |a: &Output, b: &Output| {
            fields(a) != fields(b)
                && ((a == keep && self.rejected.contains(b))
                    || (b == keep && self.rejected.contains(a)))
        };
        for t in &s.trials {
            if witnessed(&t.read(model, 0)?, &t.read(model, 1)?) {
                return Some(Route::Split(model, t));
            }
        }
        let mut routes = Vec::new();
        for a in &s.roots {
            for b in &s.proposals {
                if witnessed(a, b) {
                    if let (Some(v), Some(w)) = (s.vectors.get(a), s.vectors.get(b)) {
                        routes.push(Route::Single(model, [*v, *w]));
                    }
                }
            }
        }
        routes.into_iter().min_by_key(Route::changes)
    }
}
impl Route<'_> {
    fn changes(&self) -> usize {
        let [a, b] = [0, 1].map(|i| self.read(i).unwrap());
        pattern(&a).symmetric_difference(&pattern(&b)).count()
    }
}

struct Sample<'a> {
    line: usize,
    words: &'a [String],
    choice: usize,
    output: &'a Output,
    free: Option<&'a Group>,
}

// Carry a validated contrast back into the same 81x81 learner. Keep
// the occurrence and all its original atoms intact. No branch label
// is returned to the final readout, only a learned 3D recall operand.
struct Contrast {
    codes: BTreeMap<String, Vector>,
    decoder: Decoder,
}
impl Contrast {
    fn fit(enc: &Encoder, audit: &Audit, seed: u64) -> Option<Self> {
        let mut labels = BTreeMap::new();
        for (a, b, i) in audit.sources.keys() {
            for (w, y) in [(a, *i), (b, 1 - *i)] {
                if labels.insert(w.clone(), y).is_some_and(|v| v != y) {
                    return None;
                }
            }
        }
        if labels.is_empty() {
            return None;
        }
        let mut rng = FastRng::new(seed);
        let mut decoder = Decoder::new((0..2).map(|_| rand_unit3(&mut rng)).collect());
        let mut codes: BTreeMap<_, _> = labels
            .keys()
            .map(|w| {
                (
                    w.clone(),
                    enc.occurrences(std::slice::from_ref(w), false)[0].raw,
                )
            })
            .collect();
        for _ in 0..1200 {
            let mut changed = false;
            for (w, v) in &mut codes {
                for d in 0..2 {
                    changed |= decoder.step(v, d, d == labels[w]);
                }
            }
            if !changed {
                break;
            }
        }
        if codes
            .iter()
            .any(|(w, &v)| (0..2).any(|i| decoder.fires(v, i) != (i == labels[w])))
        {
            return None;
        }
        Some(Self { codes, decoder })
    }
    fn view(this: Option<&Self>, enc: &Encoder, words: &[String], anon: bool) -> Vec<Token> {
        let mut tokens = enc.occurrences(words, anon);
        if let Some(c) = this {
            for t in &mut tokens {
                if let Some(&v) = c.codes.get(&t.text) {
                    for i in 0..2 {
                        if c.decoder.fires(v, i) {
                            t.feedback.push(Unit::Recall(enc.frozen.len(), i));
                        }
                    }
                }
            }
        }
        tokens
    }
}
struct Gate {
    full: Vec<(Field, usize)>,
    focus: Vec<(Field, usize)>,
    condition: Option<Contrast>,
}
impl Gate {
    fn fit(enc: &Encoder, rows: &[Sample], seed: u64, condition: Option<Contrast>) -> Option<Self> {
        if !(0..2).all(|i| rows.iter().any(|r| r.choice == i)) {
            return None;
        }
        let text: Vec<_> = rows.iter().map(|r| r.words.concat()).collect();
        let empty: Vec<_> = text
            .iter()
            .map(|s| Story {
                event: s,
                rest: vec![],
            })
            .collect();
        let views: Vec<_> = rows
            .iter()
            .zip(&empty)
            .map(|(r, s)| {
                (
                    Contrast::view(condition.as_ref(), enc, r.words, false),
                    Contrast::view(condition.as_ref(), enc, r.words, true),
                    s,
                )
            })
            .collect();
        let mut rng = FastRng::new(seed);
        let gates = (0..2)
            .map(|i| {
                let bits: Vec<_> = rows.iter().map(|r| r.choice == i).collect();
                (independent::switch(&views, enc, &bits, rng.next_u64()), i)
            })
            .collect();
        // Replay the active operands in isolation through a second
        // local switch. Never train on the result of an edited sentence.
        let reduced: Vec<_> = views
            .iter()
            .zip(rows)
            .filter_map(|((raw, anon, s), r)| {
                let project = |v: &[Token]| {
                    v.iter()
                        .filter(|t| !t.feedback.is_empty())
                        .cloned()
                        .collect::<Vec<_>>()
                };
                let x = project(raw);
                (!x.is_empty()).then(|| ((x, project(anon), *s), r.choice))
            })
            .collect();
        let mut focus = Vec::new();
        if (0..2).all(|i| reduced.iter().any(|(_, j)| *j == i)) {
            let (x, y): (Vec<_>, Vec<_>) = reduced.into_iter().unzip();
            for i in 0..2 {
                let bits: Vec<_> = y.iter().map(|&j| i == j).collect();
                focus.push((independent::switch(&x, enc, &bits, rng.next_u64()), i));
            }
        }
        Some(Self {
            full: gates,
            focus,
            condition,
        })
    }
    fn choose(&self, enc: &Encoder, words: &[String]) -> Option<usize> {
        if words.is_empty() {
            return None;
        }
        let view = |anon| {
            let t = Contrast::view(self.condition.as_ref(), enc, words, anon);
            let hidden = anon.then_some(&enc.referents);
            let first = grow::select_gate(&self.full, &t, hidden);
            let reduced: Vec<_> = t.into_iter().filter(|t| !t.feedback.is_empty()).collect();
            if reduced.is_empty() || self.focus.is_empty() {
                return first.map(|p| p.0);
            }
            grow::select_gate(&self.focus, &reduced, hidden).map(|p| p.0)
        };
        let i = view(false)?;
        (view(true) == Some(i)).then_some(i)
    }
}

// Read the winning field set through the learned atom. Bind its pointers
// anew on this input; never use a position or name from the teacher.
fn emit(
    route: &Route,
    binder: &binding::Binding,
    lower: &Lower,
    words: &[String],
    i: usize,
) -> Option<Output> {
    let t = lower.encoder.occurrences(words, false);
    let positions = (0..words.len()).collect();
    route
        .read(i)?
        .into_keys()
        .map(|d| {
            let at = if open(lower, d) {
                binder.locate(&t, &lower.fields[d].kind, &positions)?
            } else {
                0
            };
            Some((d, at))
        })
        .collect()
}

// A reversible edit is a test, not a new training event. A pivot must
// lose the original decision upon deletion AND switch on substitution.
// Alternatives must actually occur in opposite, aligned real examples.
fn pivots(gate: &Gate, enc: &Encoder, row: &Sample, rows: &[Sample]) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    if gate.choose(enc, row.words) != Some(row.choice) {
        return out;
    }
    for (j, word) in row.words.iter().enumerate() {
        let Some(free) = row.free else { continue };
        if free.contains(&j) {
            continue;
        }
        if gate.choose(enc, &intervene(row.words, &Edit::Drop(j)).0) == Some(row.choice) {
            continue;
        }
        for other in rows
            .iter()
            .filter(|b| b.choice != row.choice && b.words.len() == row.words.len())
        {
            if other.words[j] == *word
                || other
                    .words
                    .iter()
                    .zip(row.words)
                    .enumerate()
                    .any(|(k, (x, y))| k != j && !free.contains(&k) && x != y)
            {
                continue;
            }
            let edit = Edit::Substitute(j, other.words[j].clone());
            if gate.choose(enc, &intervene(row.words, &edit).0) == Some(other.choice) {
                out.insert((word.clone(), other.words[j].clone()));
            }
        }
    }
    out
}

// A learned change of direction is transferable only if the same
// ablation held on two distinct teacher-confirmed sources. A raw gate
// prediction by itself can never supply the expected direction.
#[derive(Default)]
struct Audit {
    sources: BTreeMap<(String, String, usize), Group>,
}
impl Audit {
    fn corroborated(mut self) -> Self {
        self.sources.retain(|_, lines| lines.len() >= 2);
        self
    }
    fn fit(g: &Gate, enc: &Encoder, old: &[Sample], lessons: &[Sample]) -> Self {
        let mut audit = Self::default();
        for r in lessons {
            for (a, b) in pivots(g, enc, r, old) {
                audit
                    .sources
                    .entry((a, b, r.choice))
                    .or_default()
                    .insert(r.line);
            }
        }
        audit.corroborated()
    }
}

#[derive(Default)]
struct Score {
    n: usize,
    answered: usize,
    gate: usize,
    whole: usize,
}
impl Score {
    fn record(
        &mut self,
        side: Option<usize>,
        expected: Option<usize>,
        p: Option<&Output>,
        truth: &Output,
    ) {
        self.n += 1;
        self.answered += usize::from(side.is_some());
        self.gate += usize::from(side.is_some() && side == expected);
        if let Some(p) = p {
            self.whole += usize::from(p == truth);
        }
    }
    fn summary(&self) -> [usize; 4] {
        [self.n, self.answered, self.gate, self.whole]
    }
}

// Keep the actual accepted room, not a copy of its answer. Re-read the
// room and bind its positions on each future prompt, including unseen text.
pub(in super::super) struct Rule {
    episode: Episode,
    gate: Gate,
    binder: binding::Binding,
    common: Group,
    domain: Group,
}
impl Rule {
    pub(in super::super) fn apply(&self, lower: &Lower, r: &mut Replay) {
        let active = fields(&r.original);
        if !self.common.is_subset(&active) {
            r.skipped[0] += 1;
            return;
        }
        if !active.is_subset(&self.domain) {
            r.skipped[1] += 1;
            return;
        }
        let proposal = self
            .gate
            .choose(lower.encoder, &r.words)
            .and_then(|i| emit(&self.episode.route()?, &self.binder, lower, &r.words, i));
        if let Some(new) = proposal {
            r.propose(new, &self.common)
        } else {
            r.skipped[2] += 1
        }
    }
}

impl Journal {
    pub(in super::super) fn finish(
        self,
        lower: &Lower,
        visible: &Corpus,
        all: &Corpus,
        ids: &Group,
        seed: u64,
        rules: &mut Vec<Rule>,
    ) {
        if self.episodes.is_empty() {
            return;
        }
        let accepted = self
            .episodes
            .values()
            .filter(|e| e.attempt.accepted.is_some())
            .count();
        let errors: usize = self.episodes.values().map(|e| e.rejected.len()).sum();
        // Prefer the physically expanded room when it exists. The route
        // and the training partition are sealed before any test labels.
        let route = self
            .episodes
            .iter()
            .filter_map(|(&id, e)| Some((id, e.route()?)))
            .min_by_key(|(_, r)| (matches!(r, Route::Single(..)), r.changes()));
        let Some((source, route)) = route else {
            println!(
                "  闭环暂存 经历 {} 已确认 {accepted} 排除 {errors} 无可验证分支",
                self.episodes.len()
            );
            return;
        };
        let enc = lower.encoder;
        let sides = [0, 1].map(|i| fields(&route.read(i).unwrap()));
        let classify = |o: &Output| sides.iter().position(|s| *s == fields(o));
        let mut old = vec![];
        let mut check = vec![];
        for o in &visible.events {
            if let Some(choice) = classify(&o.bindings) {
                let r = Sample {
                    line: o.line,
                    words: &o.words,
                    choice,
                    output: &o.bindings,
                    free: None,
                };
                if o.check {
                    check.push(r)
                } else {
                    old.push(r)
                }
            }
        }
        let lessons: Vec<_> = self
            .episodes
            .iter()
            .filter_map(|(&line, e)| {
                let output = e.attempt.accepted.as_ref()?;
                // The wrong branch has to have failed an actual question.
                let choice = classify(output)?;
                if !e
                    .rejected
                    .iter()
                    .any(|wrong| classify(wrong) == Some(1 - choice))
                {
                    return None;
                }
                Some(Sample {
                    line,
                    words: &e.words,
                    choice,
                    output,
                    free: Some(&e.free),
                })
            })
            .collect();
        if lessons.is_empty() {
            return;
        }
        let Some(cold) = Gate::fit(enc, &old, seed, None) else {
            return;
        };
        let n = old.len();
        let mut rows = old;
        rows.extend(lessons);
        let Some(warm) = Gate::fit(enc, &rows, seed, None) else {
            return;
        };
        let (old, lessons) = rows.split_at(n);
        let audit = Audit::fit(&warm, enc, old, lessons);
        let mistakes = |g: &Gate, s: &[Sample]| {
            s.iter()
                .filter(|r| g.choose(enc, r.words) != Some(r.choice))
                .count()
        };
        let valid = |g: &Gate| {
            old.iter()
                .chain(&check)
                .filter(|r| cold.choose(enc, r.words) == Some(r.choice))
                .all(|r| g.choose(enc, r.words) == Some(r.choice))
                && mistakes(g, &rows) == 0
                && mistakes(g, &check) == 0
                && (0..2).all(|i| check.iter().any(|r| r.choice == i))
        };
        let revised =
            Contrast::fit(enc, &audit, seed).and_then(|f| Gate::fit(enc, &rows, seed, Some(f)));
        let last = revised.as_ref().unwrap_or(&warm);
        let (gate, stage) = if revised.is_some() && valid(last) {
            (last, 2)
        } else if valid(&warm) {
            (&warm, 1)
        } else {
            (&cold, 0)
        };
        let rebind = |new: &[Sample]| {
            let mut examples = Vec::new();
            for (w, p) in visible
                .events
                .iter()
                .filter(|o| !o.check)
                .map(|o| (o.words.as_slice(), &o.bindings))
                .chain(new.iter().map(|r| (r.words, r.output)))
            {
                for (&d, &at) in p {
                    if open(lower, d) {
                        examples.push((enc.occurrences(w, false), &lower.fields[d].kind, at));
                    }
                }
            }
            binding::Binding::from_observations(examples, seed)
        };
        let prior = rebind(&[]);
        let updated = rebind(lessons);
        let bind_ok = |binder: &binding::Binding, r: &Sample| {
            emit(&route, binder, lower, r.words, r.choice).as_ref() == Some(r.output)
        };
        let safe = old
            .iter()
            .chain(&check)
            .filter(|r| bind_ok(&prior, r))
            .all(|r| bind_ok(&updated, r))
            && lessons.iter().all(|r| bind_ok(&updated, r));
        let live_binder = if safe { &updated } else { &prior };
        // Reuse the learnt switch on the original exam. Its input is
        // the sentence. Other heads must establish the shared context
        // before calling it; locked outputs cannot be displaced.
        let common: Group = sides[0].intersection(&sides[1]).copied().collect();
        let domain: Group = sides[0].union(&sides[1]).copied().collect();
        let defects = |g: &Gate| [mistakes(g, old), mistakes(g, &check), mistakes(g, lessons)];
        println!("  闭环学门 新房 {} 排除 {errors} 另例 {:?} 可见 {n} 复核 {} 各轮错 {:?}/{:?}/{:?} 启用 {stage} 指代通过 {safe} 去成分 {:?}",matches!(route,Route::Split(..)),
          lessons.iter().map(|r|r.line).collect::<Vec<_>>(),check.len(),
          defects(&cold),defects(&warm),defects(last),audit.sources);
        let mut scores: [Score; 4] = Default::default();
        let mut hold = Vec::new();
        for &id in ids {
            let o = &all.events[id];
            if self.excluded.contains(&o.line) {
                continue;
            }
            assert!(!visible.events.iter().any(|x| x.words == o.words));
            assert!(!self.episodes.values().any(|e| e.words == o.words));
            let sides = [&cold, &warm, last, gate].map(|g| g.choose(enc, &o.words));
            let predictions: [Option<Output>; 4] = std::array::from_fn(|j| {
                let binder = [&prior, &updated, &updated, live_binder][j];
                emit(&route, binder, lower, &o.words, sides[j]?)
            });
            hold.push((id, sides, predictions));
        }
        // Only the evaluator opens the held-out continuations.
        for (id, chosen, predictions) in hold {
            let o = &all.events[id];
            for ((s, p), side) in scores.iter_mut().zip(&predictions).zip(chosen) {
                s.record(side, classify(&o.bindings), p.as_ref(), &o.bindings);
            }
            let view = |p: &Option<Output>| {
                p.as_ref().map(|x| {
                    x.iter()
                        .map(|(&d, &i)| rendered(lower, &o.words, d, i))
                        .collect::<Answer>()
                })
            };
            println!(
                "    无师复试 行 {} {} 选路 {:?} 原门 {:?} 启用 {:?} 整组正确 {}",
                o.line,
                o.words.concat(),
                chosen,
                view(&predictions[0]),
                view(&predictions[3]),
                predictions[3].as_ref() == Some(&o.bindings)
            );
        }
        println!(
            "seed {seed} 选房 冷/热/去成分/启用 {:?}",
            scores.each_ref().map(Score::summary)
        );
        if stage > 0 && !common.is_empty() {
            rules.push(Rule {
                episode: self
                    .episodes
                    .into_iter()
                    .find(|(k, _)| *k == source)
                    .unwrap()
                    .1,
                gate: if stage == 2 { revised.unwrap() } else { warm },
                binder: if safe { updated } else { prior },
                common,
                domain,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejecting_both_does_not_certify_a_survivor() {
        let a = Output::from([(1, 0)]);
        let b = Output::from([(2, 0)]);
        let c = Output::from([(3, 0)]);
        let q = Question {
            focus: None,
            slots: Group::new(),
            profiles: Profiles::from([(a.clone(), Group::new()), (b.clone(), Group::new())]),
            probe: (1, 0),
        };
        let mut j = Journal::default();
        j.exclude(1);
        for _ in 0..2 {
            let mut state = Search::default();
            state.single.insert(c.clone());
            let attempt = Attempt {
                state,
                questions: vec![],
                remaining: BTreeSet::from([c.clone()]),
                accepted: None,
            };
            j.record(2, &[], &q, [(q.probe, false), ((2, 0), false)], attempt);
        }
        assert_eq!(j.excluded, Group::from([1, 2]));
        assert_eq!(j.episodes.len(), 1);
        let e = &j.episodes[&2];
        assert_eq!(e.rejected, BTreeSet::from([a, b]));
        assert!(e.attempt.accepted.is_none() && e.route().is_none());
    }

    #[test]
    fn ablation_needs_two_distinct_sources_for_the_same_direction() {
        let mut audit = Audit::default();
        let pair = ("a".to_owned(), "b".to_owned(), 1);
        audit.sources.insert(pair.clone(), Group::from([4, 5]));
        audit
            .sources
            .insert(("a".into(), "b".into(), 0), Group::from([4, 4]));
        assert_eq!(
            audit.corroborated().sources,
            BTreeMap::from([(pair, Group::from([4, 5]))])
        );
    }

    #[test]
    fn replay_keeps_shared_pointers_protected_answers_and_abstains_on_conflict() {
        let mut r = Replay {
            words: vec![],
            original: Output::from([(0, 2), (1, 1), (2, 0)]),
            protected: Output::from([(1, 1)]),
            options: BTreeSet::new(),
            skipped: [0; 4],
        };
        let common = Group::from([0]);
        r.propose(Output::from([(0, 1), (1, 0)]), &common);
        assert!(r.options.is_empty());
        let updated = Output::from([(0, 1), (1, 1), (3, 0)]);
        r.propose(updated.clone(), &common);
        r.propose(updated, &common);
        assert_eq!(r.picked(), &Output::from([(0, 2), (1, 1), (3, 0)]));
        r.propose(Output::from([(1, 1), (4, 0)]), &common);
        assert_eq!(r.picked(), &r.original);
    }
}
