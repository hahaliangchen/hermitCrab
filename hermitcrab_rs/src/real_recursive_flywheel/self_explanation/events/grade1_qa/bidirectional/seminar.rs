//! Whole-answer practice. Only the examiner has access to the teaching key.
//! Routes are interventions on the real frozen workbenches. No text category,
//! expected answer size or sentence index enters their selection.
use super::*;
mod cascade;
// Distinguish an unresolved relation from a surface coincidence. Withdraw
// one operand, leaving every position and all other 3D frames in place.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Dependency {
    Word(String),
    Readout(usize),
}
type Effects = BTreeMap<Dependency, BTreeSet<usize>>;
fn changed(a: &[bool], b: &[bool]) -> BTreeSet<usize> {
    a.iter()
        .zip(b)
        .enumerate()
        .filter_map(|(i, (x, y))| (x != y).then_some(i))
        .collect()
}

fn dependencies(
    g: &Graph,
    rows: &[Vec<Token>],
    upper: &Field,
    paths: &Paths,
    flow: &mut cascade::Flow,
) -> Effects {
    let mut active = Effects::new();
    let base: Bits = rows
        .iter()
        .map(|row| upper.predict(row).is_some())
        .collect();
    for (path, without) in paths {
        if let Route::Hide(w) = path {
            let flipped = changed(&base, without);
            if !flipped.is_empty() {
                active.insert(Dependency::Word(w.clone()), flipped);
            }
        }
    }
    if let Some(r) = &g.reading {
        flow.reopened += r.reopened;
        for (_, frame, _) in &r.tags {
            let d = frame / 2;
            if !rows
                .iter()
                .flatten()
                .any(|t| t.prior.iter().any(|p| p.0 == *frame))
            {
                continue;
            }
            flow.tags += 1;
            if r.settled.contains(&d) {
                flow.settled += 1;
                continue;
            }
            if frame % 2 == 1 {
                flow.confirmed += 1;
                continue;
            }
            flow.unresolved += 1;
            let without: Bits = rows
                .iter()
                .map(|row| {
                    let mut local = row.clone();
                    for w in &mut local {
                        w.prior.retain(|p| p.0 != *frame);
                    }
                    upper.predict(&local).is_some()
                })
                .collect();
            let flipped = changed(&base, &without);
            if !flipped.is_empty() {
                flow.effective += 1;
                active.insert(Dependency::Readout(d), flipped);
            }
        }
    }
    active
}

// A dependency must matter to the actual disagreement in both examples.
fn disputed(routes: &Paths) -> BTreeSet<usize> {
    let Some(first) = routes.values().next() else {
        return BTreeSet::new();
    };
    routes.values().flat_map(|b| changed(first, b)).collect()
}

type Bits = Vec<bool>;
type Paths = BTreeMap<Route, Bits>;
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Route {
    Lower,
    Middle,
    Detached,
    NoCross,
    NoPrior,
    NoMemory,
    Reopen,
    Hide(String),
}

fn render(text: &[String], bits: &[bool]) -> String {
    text.iter()
        .zip(bits)
        .filter_map(|(s, &b)| b.then_some(s.as_str()))
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
struct Verdict {
    whole: bool,
    // No indication of whether an unsubmitted sentence is missing.
    submitted: BTreeMap<usize, bool>,
}

mod examiner {
    use super::*;
    pub(super) struct Teacher {
        reserve: usize,
        keys: Vec<Bits>,
        rounds: Vec<usize>,
        consulted: BTreeSet<usize>,
    }
    impl Teacher {
        pub(super) fn new(read: &Lessons, train: &[[String; 3]]) -> Result<Self> {
            Ok(Self {
                reserve: 0,
                keys: train
                    .iter()
                    .map(|[title, _, a]| labels(&read[title], a))
                    .collect::<Result<_>>()?,
                rounds: vec![0; train.len()],
                consulted: BTreeSet::new(),
            })
        }
        pub(super) fn with_bank(
            read: &Lessons,
            train: &[[String; 3]],
            bank: &[[String; 3]],
        ) -> Result<Self> {
            let mut t = Self::new(read, &[bank, train].concat())?;
            t.reserve = bank.len();
            Ok(t)
        }
        pub(super) fn mark(&mut self, id: usize, bits: &[bool]) -> Verdict {
            let id = id + self.reserve;
            assert!(self.rounds[id] < 2);
            self.rounds[id] += 1;
            let key = &self.keys[id];
            assert_eq!(bits.len(), key.len());
            Verdict {
                whole: bits == key,
                submitted: bits
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &b)| b.then_some((i, key[i])))
                    .collect(),
            }
        }
        // Only a separate reserve example or a previous exercise. A whole hypothesis,
        // one bit, at most once per source, with no access to a pending key.
        pub(super) fn check_other(&mut self, now: usize, old: usize, bits: &[bool]) -> bool {
            assert!(
                old < now + self.reserve
                    && (old < self.reserve || self.rounds[old] > 0)
                    && self.consulted.insert(old)
            );
            self.keys[old] == bits
        }
    }
}

struct Trace {
    graph: Graph,
    active: Effects,
    prompt: String,
    text: Vec<String>,
    words: BTreeSet<String>,
    initial: Bits,
    coarse: Bits,
    paths: Paths,
}
// The input keeps its question boundary. A shared delimiter is not
// lexical evidence linking two exercises.
fn anchors(lex: &crate::domain_mining::lexicon::SelfMinedLexicon, q: &str) -> BTreeSet<String> {
    SlimHippocampus::segment_with(lex, q)
        .into_iter()
        .filter(|s| s.is_word())
        .map(|s| s.as_str().to_owned())
        .collect()
}
impl Trace {
    fn observe(
        r: &Reader,
        text: &[String],
        q: &str,
        (initial, coarse): (Bits, Bits),
        student: &Student,
        flow: &mut cascade::Flow,
    ) -> Result<Self> {
        let c = r.cycle.as_ref().unwrap();
        let class = student.state.as_ref();
        let (upper, mid, lower) = student
            .layers
            .as_ref()
            .map_or((&c.upper, c.middle.as_ref(), &r.switch), |s| {
                (&s.fields[0], Some(&s.fields[1]), &s.fields[2])
            });
        let opening = r.open(text);
        let mut g = Graph::with_class(r, text, q, opening.as_ref(), class)?;
        g.apply_abstract(&c.abstract_bank, r.encoder.book.as_deref());
        let lex = opening
            .as_ref()
            .map_or(&r.memory.lexicon, |v| v.lexicon(&r.memory.lexicon));
        let words = anchors(lex, q);
        let mut paths = Paths::new();
        let low = g.lower(lower);
        paths.insert(Route::Lower, low.iter().map(|&v| v > 0.5).collect());
        if let Some(mid) = mid {
            paths.insert(
                Route::Middle,
                (0..text.len())
                    .map(|i| mid.predict(&g.enrich(&low, i)).is_some())
                    .collect(),
            );
        }
        paths.insert(
            Route::Detached,
            g.rows
                .iter()
                .map(|row| upper.predict(row).is_some())
                .collect(),
        );
        // Preserve addresses and positions. Withdraw one learned lexical
        // operand in the top decision, never a supplied word list.
        let rows: Vec<_> = (0..text.len())
            .map(|i| g.enrich(&g.incoming(&low, mid, i), i))
            .collect();
        if r.cross {
            paths.insert(
                Route::NoCross,
                rows.iter()
                    .map(|row| {
                        independent::score_without_cross(upper, row).is_some_and(|s| s > 0.5)
                    })
                    .collect(),
            );
        }
        for w in &words {
            let hide = BTreeSet::from([w.clone()]);
            paths.insert(
                Route::Hide(w.clone()),
                rows.iter()
                    .map(|row| upper.predict_view(row, Some(&hide)).is_some())
                    .collect(),
            );
        }
        if r.reread && c.dual.is_some() && c.detail.is_some() {
            let (query, sentences) = c.pack(r, &g, &rows);
            let base = rows.iter().map(|row| score(upper, row)).collect::<Vec<_>>();
            let main = (base, query, sentences);
            let evidence = reread::Detail::discover(
                r,
                text,
                q,
                &g,
                &c.abstract_bank,
                &vec![true; text.len()],
                &mut reread::Stats::default(),
                class,
            )?;
            let (_, verified) = c.reconsider(&main, &coarse, &evidence, c.before.is_some())?;
            paths.insert(Route::Reopen, verified);
        }
        let saved: Vec<_> = g
            .rows
            .iter_mut()
            .flatten()
            .map(|t| t.memory.take())
            .collect();
        paths.insert(Route::NoMemory, g.dense(lower, mid, upper));
        let mut priors = Vec::new();
        for (token, mem) in g.rows.iter_mut().flatten().zip(saved) {
            token.memory = mem;
            priors.push(std::mem::take(&mut token.prior));
        }
        paths.insert(Route::NoPrior, g.dense(lower, mid, upper));
        for (t, p) in g.rows.iter_mut().flatten().zip(priors) {
            t.prior = p;
        }
        let active = dependencies(&g, &rows, upper, &paths, flow);
        Ok(Self {
            coarse,
            graph: g,
            active,
            prompt: q.into(),
            text: text.to_vec(),
            words,
            initial,
            paths,
        })
    }
}
struct Episode {
    trace: Trace,
    first: Bits,
    marks: Verdict,
    retry: Option<(Bits, Verdict)>,
}
impl Episode {
    fn accepted(&self) -> Option<&Bits> {
        if self.marks.whole {
            Some(&self.first)
        } else {
            self.retry.as_ref().filter(|(_, m)| m.whole).map(|(b, _)| b)
        }
    }
    fn permits(&self, bits: &Bits) -> bool {
        if let Some(yes) = self.accepted() {
            return yes == bits;
        }
        std::iter::once((&self.first, &self.marks))
            .chain(self.retry.as_ref().map(|(b, m)| (b, m)))
            .all(|(no, m)| no != bits && m.submitted.iter().all(|(&i, &ok)| bits[i] == ok))
    }
}

#[derive(Default)]
pub(in super::super) struct Student {
    bank: Vec<Trace>,
    // Local copy only. A failed replay drops the trial without changing
    // any of the course's original weights or positions.
    layers: Option<cascade::Layers>,
    pub(in super::super) state: Option<known::Classroom>,
    history: Vec<Episode>,
    // Unanswered contrasts are private requests, not evidence.
    pending: BTreeMap<String, (BTreeSet<usize>, Vec<Dependency>)>,
    asked: BTreeSet<usize>,
    // A word is only a retrieval address. The associated intervention
    // must itself regenerate the entire answer on every matching old case.
    rules: BTreeMap<Dependency, BTreeSet<Route>>,
}

impl Student {
    fn remember(&mut self, episode: Episode) {
        if let Some(yes) = episode.accepted().filter(|b| *b != &episode.trace.initial) {
            for (path, b) in &episode.trace.paths {
                if b != yes {
                    continue;
                }
                for (word, impact) in &episode.trace.active {
                    if impact.is_disjoint(&changed(yes, &episode.trace.initial)) {
                        continue;
                    }
                    self.rules
                        .entry(word.clone())
                        .or_default()
                        .insert(path.clone());
                }
            }
        }
        self.history.push(episode);
        // Veto on a single counterexample. An untried route cannot
        // override a previously approved decision either.
        self.rules.retain(|word, paths| {
            paths.retain(|path| {
                self.history
                    .iter()
                    .filter(|e| e.trace.active.contains_key(word))
                    .all(|e| e.trace.paths.get(path).is_some_and(|b| e.permits(b)))
            });
            !paths.is_empty()
        });
    }
    fn replay(&self, t: &Trace) -> Bits {
        let mut proposals = BTreeSet::new();
        let trial;
        if let Some(local) = self
            .layers
            .as_ref()
            .filter(|l| l.changed || self.state.as_ref().is_some_and(|c| c.fresh > 0))
        {
            trial = local.at(&t.graph, 0);
            if self
                .history
                .iter()
                .all(|e| e.trace.prompt != t.prompt && e.trace.text != t.text)
                && t.coarse != trial
                && t.paths
                    .iter()
                    .any(|(k, p)| !matches!(k, Route::Hide(_)) && p == &trial)
                && trial.contains(&true)
            {
                proposals.insert(&trial);
            }
        }
        for (w, impact) in &t.active {
            for path in self.rules.get(w).into_iter().flatten() {
                let Some(bits) = t.paths.get(path) else {
                    continue;
                };
                if impact.is_disjoint(&changed(bits, &t.initial)) {
                    continue;
                }
                // No own-example replay, no multiple votes from the same
                // exercise. Only a verified change on another text counts.
                if self.history.iter().any(|e| {
                    e.trace.prompt != t.prompt
                        && e.trace.text != t.text
                        && e.trace.active.contains_key(w)
                        && e.accepted().is_some_and(|b| {
                            b != &e.trace.initial && e.trace.paths.get(path) == Some(b)
                        })
                }) {
                    proposals.insert(bits);
                }
            }
        }
        if proposals.len() == 1 {
            proposals.pop_first().unwrap().clone()
        } else {
            t.initial.clone()
        }
    }
    pub(in super::super) fn apply(
        &self,
        r: &Reader,
        text: &[String],
        q: &str,
        bits: (Bits, Bits),
    ) -> Result<String> {
        if self.rules.is_empty() && self.layers.is_none() {
            return Ok(render(text, &bits.0));
        }
        let trace = Trace::observe(r, text, q, bits, self, &mut cascade::Flow::default())?;
        Ok(render(text, &self.replay(&trace)))
    }
}

fn protect(mut bits: Bits, marks: &Verdict) -> Bits {
    for (&i, &ok) in &marks.submitted {
        bits[i] = ok;
    }
    bits
}

// A student question must separate distinct *whole* current revisions.
// The teacher has no part in the search. Ties are deterministic.
struct Question {
    old: usize,
    proposal: Bits,
    separation: usize,
    shared: Vec<Dependency>,
}
impl Student {
    fn ask(&self, t: &Trace, candidates: &Paths) -> Option<Question> {
        let mut best = None;
        let here_diff = disputed(candidates);
        for (old, (trace, graded)) in self
            .bank
            .iter()
            .map(|t| (t, None))
            .chain(self.history.iter().map(|e| (&e.trace, Some(e))))
            .enumerate()
        {
            if self.asked.contains(&old) || t.text == trace.text || t.prompt == trace.prompt {
                continue;
            }
            let other_paths: Paths = candidates
                .keys()
                .filter_map(|k| trace.paths.get(k).map(|v| (k.clone(), v.clone())))
                .collect();
            let other_diff = disputed(&other_paths);
            let shared: Vec<_> = t
                .active
                .iter()
                .filter(|(d, impact)| {
                    !impact.is_disjoint(&here_diff)
                        && trace
                            .active
                            .get(*d)
                            .is_some_and(|p| !p.is_disjoint(&other_diff))
                })
                .map(|(d, _)| d.clone())
                .collect();
            if shared.is_empty() {
                continue;
            }
            let mut groups = BTreeMap::<&Bits, BTreeSet<&Bits>>::new();
            for (path, current) in candidates {
                if let Some(other) = trace.paths.get(path) {
                    groups.entry(other).or_default().insert(current);
                }
            }
            for (&b, here) in &groups {
                if !b.contains(&true)
                    || graded.is_some_and(|e| {
                        !e.permits(b)
                            || b == &e.first
                            || e.retry.as_ref().is_some_and(|(r, _)| r == b)
                    })
                {
                    continue;
                }
                let rest: BTreeSet<_> = groups
                    .iter()
                    .filter(|(k, _)| **k != b)
                    .flat_map(|(_, a)| a.iter().copied())
                    .collect();
                let separation = here.difference(&rest).count() * rest.difference(here).count();
                if separation > 0
                    && best
                        .as_ref()
                        .is_none_or(|x: &Question| separation > x.separation)
                {
                    best = Some(Question {
                        old,
                        proposal: b.clone(),
                        separation,
                        shared: shared.clone(),
                    });
                }
            }
        }
        best
    }
}

#[derive(Default)]
struct Stats {
    flow: cascade::Flow,
    prune: usize,
    novel: usize,
    base: usize,
    first: usize,
    final_ok: usize,
    improved: usize,
    regressed: usize,
    same: usize,
    unanswered: usize,
    asked: usize,
    yes: usize,
    changed: usize,
    repaired: usize,
    failed: usize,
    ambiguity: usize,
    question_effect: usize,
}

fn distinct(paths: &Paths) -> BTreeSet<&Bits> {
    paths.values().collect()
}

impl Student {
    fn practice(
        &mut self,
        t: Trace,
        r: &Reader,
        check: bool,
        teacher: &mut examiner::Teacher,
        stats: &mut Stats,
        may_ask: bool,
        verbose: bool,
    ) -> Result<()> {
        let id = self.history.len();
        let first = self.replay(&t);
        let marks = teacher.mark(id, &first);
        stats.first += usize::from(marks.whole);
        // This outcome is scored separately after practice. Never feed
        // the unsubmitted counterfactual draft to the student.
        let mut retry = None;
        let mut routes = Paths::new();
        for (route, b) in &t.paths {
            if b == &first {
                stats.same += 1;
                continue;
            }
            if marks.whole {
                continue;
            }
            let next = protect(b.clone(), &marks);
            if next != first && next.contains(&true) {
                routes.insert(route.clone(), next);
            }
        }
        if verbose {
            println!(
                "课堂提交\t{}\t{}\t整题 {} 已交 {:?}\t异路 {:?}",
                t.prompt,
                render(&t.text, &first),
                marks.whole,
                marks.submitted,
                t.paths
            );
        }
        if !marks.whole {
            // The teacher never says whether removing the rejected
            // sentences suffices. With no supported alternative abstain.
            let keep = protect(first.clone(), &marks);
            if distinct(&routes).len() > 1 {
                stats.ambiguity += 1;
                // Re-read the independent examples using today's memory
                // before asking, without counting the replay as evidence.
                if may_ask
                    && !t.active.is_empty()
                    && self.state.as_ref().is_some_and(|c| {
                        c.fresh > 0 || self.layers.as_ref().is_some_and(|l| l.changed)
                    })
                {
                    let mut updated = vec![];
                    for b in &self.bank {
                        updated.push(Trace::observe(
                            r,
                            &b.text,
                            &b.prompt,
                            (b.initial.clone(), b.coarse.clone()),
                            self,
                            &mut cascade::Flow::default(),
                        )?);
                    }
                    self.bank = updated;
                }
                if let Some(question) = may_ask.then(|| self.ask(&t, &routes)).flatten() {
                    let old = question.old;
                    self.asked.insert(old);
                    let other = self
                        .bank
                        .get(old)
                        .unwrap_or_else(|| &self.history[old - self.bank.len()].trace);
                    let yes = teacher.check_other(id, old, &question.proposal);
                    stats.asked += 1;
                    stats.yes += usize::from(yes);
                    if verbose {
                        println!(
                            "课堂追问\t{}\t另例「{}」的整答「{}」成立吗？\t{} 区分 {} 有效依赖 {:?} 共词 {:?}",
                            t.prompt,
                            other.prompt,
                            render(&other.text, &question.proposal),
                            yes,
                            question.separation,question.shared,
                            t.words.intersection(&other.words).collect::<Vec<_>>()
                        );
                    }
                    let before = distinct(&routes).len();
                    routes.retain(|path, _| {
                        other
                            .paths
                            .get(path)
                            .is_none_or(|b| (b == &question.proposal) == yes)
                    });
                    stats.question_effect += usize::from(distinct(&routes).len() < before);
                } else {
                    stats.unanswered += 1;
                    if may_ask {
                        let differences = disputed(&routes);
                        let relevant: Vec<_> = t
                            .active
                            .iter()
                            .filter(|(_, v)| !v.is_disjoint(&differences))
                            .map(|(key, _)| key.clone())
                            .collect();
                        if verbose {
                            println!(
                                "课堂待查 {} 分歧原句 {:?} 待验证 {:?} 尚无独立另例",
                                t.prompt,
                                differences.iter().map(|&i| &t.text[i]).collect::<Vec<_>>(),
                                relevant
                            );
                        }
                        self.pending
                            .insert(t.prompt.clone(), (differences, relevant));
                    }
                }
            }
            let options = distinct(&routes);
            let next = if options.len() == 1 {
                (*options.first().unwrap()).clone()
            } else {
                keep
            };
            if next != first && next.contains(&true) {
                let second = teacher.mark(id, &next);
                stats.changed += 1;
                stats.repaired += usize::from(second.whole);
                if verbose {
                    println!(
                        "课堂修订\t{}\t{}\t整题 {} 已交 {:?}",
                        t.prompt,
                        render(&t.text, &next),
                        second.whole,
                        second.submitted
                    );
                }
                retry = Some((next, second));
            } else if verbose {
                println!("课堂暂存\t{}\t候选 {}", t.prompt, options.len());
            }
        }
        let episode = Episode {
            trace: t,
            first,
            marks,
            retry,
        };
        stats.final_ok += usize::from(episode.accepted().is_some());
        stats.failed += usize::from(episode.accepted().is_none());
        self.descend(r, &episode, check, stats, verbose)?;
        if episode.accepted().is_some() {
            self.pending.remove(&episode.trace.prompt);
        }
        self.remember(episode);
        Ok(())
    }
}

pub(in super::super) fn teach(
    r: &mut Reader,
    read: &Lessons,
    train: &[[String; 3]],
    bank: &[[String; 3]],
    verbose: bool,
) -> Result<()> {
    if !bank.is_empty() {
        let (silent, stats) = session(r, read, train, &[], false, false)?;
        println!(
            "静默课堂 总题 {} 前题经验 {} 修订后 {}",
            train.len(),
            stats.first,
            stats.final_ok
        );
        r.silent = Some(silent);
    }
    let snapshot = HippocampusPrefix::capture(&r.memory);
    let (student, _) = session(r, read, train, bank, true, verbose)?;
    if let Some(state) = &student.state {
        r.memory.shortcuts = state.shortcuts.clone();
    }
    snapshot.verify(&r.memory)?;
    r.student = Some(student);
    Ok(())
}

fn session(
    r: &Reader,
    read: &Lessons,
    train: &[[String; 3]],
    bank: &[[String; 3]],
    may_ask: bool,
    verbose: bool,
) -> Result<(Student, Stats)> {
    let mut teacher = examiner::Teacher::with_bank(read, train, bank)?;
    let mut student = Student::default();
    let mut stats = Stats::default();
    if r.cycle.as_ref().unwrap().feedback {
        let state = r.course.as_ref().unwrap().classroom();
        stats.flow.was = state.shortcuts.count();
        student.state = Some(state);
        student.layers = Some(cascade::Layers::new(r));
    }
    let mut cost = Cost {
        capture: true,
        ..Default::default()
    };
    let mut seen = BTreeSet::new();
    // Partition by passage before seeing results. Repetitions and
    // corrections of one observation can never move it to the check side.
    let mut split = BTreeMap::new();
    for [title, _, _] in train {
        let n = split.len();
        split.entry(title).or_insert(n % 4 == 3);
    }
    for [title, q, _] in bank.iter().chain(train) {
        if !seen.insert(q) {
            return Err("duplicate classroom prompt".into());
        }
        let text = &read[title];
        r.cycle.as_ref().unwrap().answer(r, text, q, &mut cost)?;
        let trace = Trace::observe(
            r,
            text,
            q,
            cost.draft.take().unwrap(),
            &student,
            &mut stats.flow,
        )?;
        if student.bank.len() < bank.len() {
            student.bank.push(trace);
            continue;
        }
        if verbose {
            if let Some(rd) = &trace.graph.reading {
                let grouped = |kind: usize| {
                    rd.tags
                        .iter()
                        .filter_map(|(s, f, _)| {
                            let slot = if rd.settled.contains(&(f / 2)) {
                                0
                            } else if f % 2 == 1 {
                                1
                            } else {
                                2
                            };
                            (slot == kind
                                && trace
                                    .graph
                                    .rows
                                    .iter()
                                    .flatten()
                                    .any(|t| t.prior.iter().any(|p| p.0 == *f)))
                            .then_some((f / 2, s))
                        })
                        .collect::<Vec<_>>()
                };
                println!(
                    "课堂判别 {} 熟练 {:?} 已确认 {:?} 待证 {:?} 影响 {:?}",
                    q,
                    grouped(0),
                    grouped(1),
                    grouped(2),
                    trace.active
                );
            }
        }
        student.practice(
            trace,
            r,
            split[title],
            &mut teacher,
            &mut stats,
            may_ask,
            verbose,
        )?;
    }
    if let Some(state) = &mut student.state {
        r.course.as_ref().unwrap().finish_class(state);
    }
    // Read keys for paired reporting only after the last submission.
    stats.base = 0;
    for (e, [_, _, gold]) in student.history.iter().zip(train) {
        let base = render(&e.trace.text, &e.trace.initial) == *gold;
        let prune = protect(e.first.clone(), &e.marks);
        stats.prune += usize::from(render(&e.trace.text, &prune) == *gold);
        stats.novel += usize::from(e.accepted().is_some_and(|b| b != &prune));
        stats.base += usize::from(base);
        stats.improved += usize::from(!base && e.marks.whole);
        stats.regressed += usize::from(base && !e.marks.whole);
    }
    if !may_ask {
        return Ok((student, stats));
    }
    println!("整题课堂 总题 {} 原答 {} 前题经验 {} 修订后 {} 迁移改对 {} 改错 {} 异路同答 {} 分歧 {} 追问 {} 肯定 {} 缩小 {} 缺另例 {} 复交 {} 修正 {} 未解 {} 可用条件 {}",
        train.len(),stats.base,stats.first,stats.final_ok,stats.improved,stats.regressed,stats.same,stats.ambiguity,
        stats.asked,stats.yes,stats.question_effect,stats.unanswered,stats.changed,stats.repaired,stats.failed,student.rules.len());
    println!(
        "课堂核验 只删错句 {} 补选正确 {} 工作台试调 {} 验收 {} 回退 {}",
        stats.prune,
        stats.novel,
        stats.flow.trials[0],
        stats.flow.changes[0],
        stats.flow.trials[0] - stats.flow.changes[0]
    );
    if let Some(c) = &student.state {
        let f = &stats.flow;
        println!(
            "课堂覆盖 原句可表示位置 {} 无既有读出题 {} 未解分歧 {} 其中无有效依赖 {}",
            c.representable,
            c.unrepresented,
            student.pending.len(),
            student
                .pending
                .values()
                .filter(|(_, v)| v.is_empty())
                .count()
        );
        if verbose {
            c.shortcuts.audit(|d| format!("关系#{d}"));
        }
        println!(
            "课堂逐层 上中底正选 {:?} 其中纠错 {:?} 试调 {:?} 通过 {:?} 整题到关系 {} 其中纠错 {}",
            f.passed, f.corrected, f.trials, f.changes, f.closed, f.fixed
        );
        println!("课堂关系 新来源 {} 旧题 {} 提名 {} 定位 {} 支持稀疏冲突缺条件 {:?} 独立 {} 双视图 {} 海马体 {} 到 {} 否决 {}",c.fresh,c.repeated,c.submitted,c.matched,c.reviewed,c.independent,c.witnessed,f.was,c.shortcuts.count(),c.vetoes);
        println!(
            "课堂探寻 挂接 {} 熟练 {} 已确认 {} 待证 {} 影响选句 {} 重开 {}",
            f.tags, f.settled, f.confirmed, f.unresolved, f.effective, f.reopened
        );
    }
    Ok((student, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example(name: &str) -> Trace {
        Trace {
            prompt: name.into(),
            text: vec![format!("{name}1"), format!("{name}2")],
            words: BTreeSet::from(["x".to_owned()]),
            initial: vec![true, false],
            graph: Graph::default(),
            coarse: vec![true, false],
            active: Effects::from([(Dependency::Word("x".to_owned()), BTreeSet::from([0, 1]))]),
            paths: Paths::from([
                (Route::Lower, vec![false, true]),
                (Route::Middle, vec![true, false]),
            ]),
        }
    }
    fn mark(whole: bool, positions: &[(usize, bool)]) -> Verdict {
        Verdict {
            whole,
            submitted: positions.iter().copied().collect(),
        }
    }
    fn correction() -> Episode {
        Episode {
            trace: example("A"),
            first: vec![true, false],
            marks: mark(false, &[(0, false)]),
            retry: Some((vec![false, true], mark(true, &[(1, true)]))),
        }
    }
    #[test]
    fn classroom_is_disjoint_before_mining() {
        for prefix in ["", "primer/"] {
            let read = lessons(&format!("{prefix}read")).unwrap();
            let train = load(&format!("{prefix}train")).unwrap();
            let (book, base, practice, _) = classroom(&read, &train, true, false);
            assert_eq!(base.len() + practice.len(), train.len());
            assert_eq!(practice.len() * 4, train.len());
            for [title, q, _] in &practice {
                assert!(!book.contains_key(title));
                assert!(base.iter().all(|[t, p, _]| p != q && t != title));
            }
        }
    }
    #[test]
    fn reserve_examples_are_disjoint_and_do_not_change_marks() {
        for prefix in ["", "primer/"] {
            let read = lessons(&format!("{prefix}read")).unwrap();
            let train = load(&format!("{prefix}train")).unwrap();
            let (book, base, drills, bank) = classroom(&read, &train, true, true);
            assert_eq!(base.len() * 2, train.len());
            assert_eq!(drills.len(), bank.len());
            for [title, q, _] in &bank {
                assert!(!book.contains_key(title));
                assert!(drills.iter().all(|[t, p, _]| p != q && t != title));
            }
            let mut normal = examiner::Teacher::new(&read, &drills).unwrap();
            let mut probing = examiner::Teacher::with_bank(&read, &drills, &bank).unwrap();
            for (idx, [title, _, a]) in drills.iter().enumerate() {
                let draft = labels(&read[title], a).unwrap();
                assert_eq!(normal.mark(idx, &draft), probing.mark(idx, &draft));
            }
        }
    }
    #[test]
    #[should_panic]
    fn reserve_example_cannot_be_queried_twice() {
        let read = Lessons::from([
            ("p".into(), vec!["a".into(), "b".into()]),
            ("s".into(), vec!["c".into()]),
        ]);
        let mut t = examiner::Teacher::with_bank(
            &read,
            &[["s", "q", "c"].map(String::from)],
            &[["p", "x", "a"].map(String::from)],
        )
        .unwrap();
        t.check_other(0, 0, &[true, false]);
        t.check_other(0, 0, &[false, true]);
    }
    #[test]
    fn a_shared_boundary_cannot_license_retrieval() {
        let mem = SlimHippocampus::from_corpus(std::iter::empty(), 31);
        assert!(anchors(&mem.lexicon, "甲？").is_disjoint(&anchors(&mem.lexicon, "乙？")));
        assert!(!anchors(&mem.lexicon, "甲乙？").is_disjoint(&anchors(&mem.lexicon, "乙？")));
    }
    #[test]
    fn partial_marks_do_not_disclose_misses() {
        let read = Lessons::from([("t".into(), vec!["a".into(), "b".into(), "c".into()])]);
        let mut teacher =
            examiner::Teacher::new(&read, &[["t", "q", "ac"].map(String::from)]).unwrap();
        assert_eq!(teacher.mark(0, &[false; 3]), mark(false, &[]));
        let m = teacher.mark(0, &[true, true, false]);
        assert_eq!(m, mark(false, &[(0, true), (1, false)]));
        assert_eq!(
            protect(vec![false, true, true], &m),
            vec![true, false, true]
        );
    }
    #[test]
    #[should_panic]
    fn no_query_on_current_key() {
        let read = Lessons::from([("t".into(), vec!["a".into()])]);
        let mut teacher =
            examiner::Teacher::new(&read, &[["t", "q", "a"].map(String::from)]).unwrap();
        teacher.mark(0, &[false]);
        teacher.check_other(0, 0, &[true]);
    }
    #[test]
    fn corrected_route_recomputes_on_another_passage_and_obeys_veto() {
        let mut student = Student::default();
        student.remember(correction());
        let mut new = example("B");
        assert_eq!(student.replay(&example("A")), vec![true, false]);
        new.paths.insert(Route::Lower, vec![true, true]);
        assert_eq!(student.replay(&new), vec![true, true]);
        student.remember(Episode {
            trace: example("C"),
            first: vec![true, false],
            marks: mark(true, &[(0, true)]),
            retry: None,
        });
        assert_eq!(student.replay(&new), new.initial);
        assert_eq!(student.history.len(), 2);
    }
    #[test]
    fn ask_only_about_unknown_discriminating_alternatives() {
        let mut s = Student::default();
        let b = example("B");
        s.remember(correction());
        assert!(s.ask(&b, &b.paths).is_none());
        let verified = s.rules.clone();
        assert!(!verified.is_empty());
        s.remember(Episode {
            trace: example("C"),
            first: vec![false, false],
            marks: mark(false, &[]),
            retry: None,
        });
        assert!(s
            .ask(
                &b,
                &Paths::from([
                    (Route::Lower, vec![true, true]),
                    (Route::Middle, vec![true, true])
                ])
            )
            .is_none());
        let q = s.ask(&b, &b.paths).unwrap();
        assert_eq!(q.old, 1);
        assert_eq!(q.separation, 1);
        s.asked.insert(q.old);
        assert!(s.ask(&b, &b.paths).is_none());
        assert_eq!(s.rules, verified);
    }

    #[test]
    fn a_common_form_cannot_replace_a_shared_effect_on_the_disagreement() {
        let mut s = Student::default();
        let mut old = example("A");
        let mut now = example("B");
        s.bank.push(old);
        now.active.clear();
        assert!(s.ask(&now, &now.paths).is_none());
        let d = Dependency::Readout(5);
        now.active.insert(d.clone(), BTreeSet::from([0]));
        assert!(s.ask(&now, &now.paths).is_none());
        old = s.bank.pop().unwrap();
        old.words.clear();
        old.active = Effects::from([(d.clone(), BTreeSet::from([1]))]);
        s.bank.push(old);
        assert_eq!(s.ask(&now, &now.paths).unwrap().shared, vec![d]);
        let differ_only_at_second = Paths::from([
            (Route::Lower, vec![true, false]),
            (Route::Middle, vec![true, true]),
        ]);
        assert!(s.ask(&now, &differ_only_at_second).is_none());
    }

    #[test]
    fn classroom_feedback_reaches_memory_but_not_the_control_or_exam() -> Result<()> {
        let read = lessons("primer/read")?;
        let train = load("primer/train")?;
        let (intro, first, drills, bank) = classroom(&read, &train, true, true);
        let mut r = Reader::learn(&intro, &first, 31, false, None, 2, true, true, true, None)?;
        let baseline = r.memory.shortcuts.clone();
        let initial = baseline.count();
        teach(&mut r, &read, &drills, &bank, false)?;
        let s = r.student.as_ref().unwrap();
        let state = s.state.as_ref().unwrap();
        let other = r.silent.as_ref().unwrap().state.as_ref().unwrap();
        assert!(
            state.fresh > 0
                && state.fresh <= s.history.iter().filter(|e| e.accepted().is_some()).count()
        );
        assert_eq!(state.repeated, 0);
        assert!(state.matched > 0 && state.witnessed > 0);
        assert!(Arc::ptr_eq(&r.memory.shortcuts, &state.shortcuts));
        assert!(!Arc::ptr_eq(&state.shortcuts, &other.shortcuts));
        assert_eq!(baseline.count(), initial);
        let n = state.shortcuts.count();
        let q = &drills[0];
        let _ = s.apply(
            &r,
            &read[&q[0]],
            &q[1],
            (
                s.history[0].trace.initial.clone(),
                s.history[0].trace.coarse.clone(),
            ),
        )?;
        assert_eq!(state.shortcuts.count(), n);
        assert_eq!(s.history.len(), drills.len());
        Ok(())
    }

    #[test]
    fn rejected_alternatives_are_not_promoted() {
        let mut s = Student::default();
        let mut failed = correction();
        failed.retry.as_mut().unwrap().1.whole = false;
        s.remember(failed);
        let next = example("next");
        assert_eq!(s.replay(&next), next.initial);
        assert!(s.rules.is_empty());
        assert!(s.history[0].accepted().is_none());
    }
}
