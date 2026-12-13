//! Whole-answer practice. Only the examiner has access to the teaching key.
//! Routes are interventions on the real frozen workbenches. No text category,
//! expected answer size or sentence index enters their selection.
use super::*;

type Bits = Vec<bool>;
type Paths = BTreeMap<Route, Bits>;
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Route {
    Lower,
    Middle,
    Detached,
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
    rows: Vec<Vec<Token>>,
    prompt: String,
    text: Vec<String>,
    words: BTreeSet<String>,
    initial: Bits,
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
    fn observe(r: &Reader, text: &[String], q: &str, initial: Bits) -> Result<Self> {
        let c = r.cycle.as_ref().unwrap();
        let mut g = Graph::new(r, text, q)?;
        let opening = r.open(text);
        let lex = opening
            .as_ref()
            .map_or(&r.memory.lexicon, |v| &v.memory.lexicon);
        let words = anchors(lex, q);
        let mut paths = Paths::new();
        let low = g.lower(&r.switch);
        paths.insert(Route::Lower, low.iter().map(|&v| v > 0.5).collect());
        if let Some(mid) = &c.middle {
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
                .map(|row| c.upper.predict(row).is_some())
                .collect(),
        );
        // Preserve addresses and positions. Withdraw one learned lexical
        // operand in the top decision, never a supplied word list.
        let rows: Vec<_> = (0..text.len())
            .map(|i| g.enrich(&g.incoming(&low, c.middle.as_ref(), i), i))
            .collect();
        for w in &words {
            let hide = BTreeSet::from([w.clone()]);
            paths.insert(
                Route::Hide(w.clone()),
                rows.iter()
                    .map(|row| c.upper.predict_view(row, Some(&hide)).is_some())
                    .collect(),
            );
        }
        if let Some(detail) = c.detail.as_ref().filter(|_| r.reread) {
            let mut next = initial.clone();
            detail.resolve(
                r,
                text,
                q,
                &vec![true; text.len()],
                &mut next,
                &mut reread::Stats::default(),
                None,
            )?;
            paths.insert(Route::Reopen, next);
        }
        let saved: Vec<_> = g
            .rows
            .iter_mut()
            .flatten()
            .map(|t| t.memory.take())
            .collect();
        paths.insert(
            Route::NoMemory,
            g.dense(&r.switch, c.middle.as_ref(), &c.upper),
        );
        for (token, mem) in g.rows.iter_mut().flatten().zip(saved) {
            token.memory = mem;
            token.prior.clear();
        }
        paths.insert(
            Route::NoPrior,
            g.dense(&r.switch, c.middle.as_ref(), &c.upper),
        );
        Ok(Self {
            rows,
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
    learned: Option<Field>,
    history: Vec<Episode>,
    asked: BTreeSet<usize>,
    // A word is only a retrieval address. The associated intervention
    // must itself regenerate the entire answer on every matching old case.
    rules: BTreeMap<String, BTreeSet<Route>>,
}

impl Student {
    fn remember(&mut self, episode: Episode) {
        if let Some(yes) = episode.accepted().filter(|b| *b != &episode.trace.initial) {
            for (path, b) in &episode.trace.paths {
                if b != yes {
                    continue;
                }
                for word in &episode.trace.words {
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
                    .filter(|e| e.trace.words.contains(word))
                    .all(|e| e.trace.paths.get(path).is_some_and(|b| e.permits(b)))
            });
            !paths.is_empty()
        });
    }
    fn replay(&self, t: &Trace) -> Bits {
        let mut proposals = BTreeSet::new();
        let trial;
        if let Some(local) = &self.learned {
            trial = prediction(local, t);
            if self
                .history
                .iter()
                .all(|e| e.trace.prompt != t.prompt && e.trace.text != t.text)
                && t.paths.values().any(|p| p == &trial)
                && trial.contains(&true)
            {
                proposals.insert(&trial);
            }
        }
        for w in &t.words {
            for path in self.rules.get(w).into_iter().flatten() {
                let Some(bits) = t.paths.get(path) else {
                    continue;
                };
                // No own-example replay, no multiple votes from the same
                // exercise. Only a verified change on another text counts.
                if self.history.iter().any(|e| {
                    e.trace.prompt != t.prompt
                        && e.trace.text != t.text
                        && e.trace.words.contains(w)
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
        bits: Bits,
    ) -> Result<String> {
        if self.rules.is_empty() && self.learned.is_none() {
            return Ok(render(text, &bits));
        }
        let trace = Trace::observe(r, text, q, bits)?;
        Ok(render(text, &self.replay(&trace)))
    }
}

fn prediction(f: &Field, t: &Trace) -> Bits {
    t.rows.iter().map(|r| f.predict(r).is_some()).collect()
}

// Update only the private output row on **actually graded** positions.
// Neither omitted positions nor internal counterfactuals supply labels.
// The accepted whole answer is used solely as a veto on the result.
fn adapt(old: &Field, e: &Episode, past: &[Episode]) -> Option<Field> {
    let yes = e.accepted()?;
    let mut evidence = e.marks.submitted.clone();
    evidence.extend(e.retry.as_ref()?.1.submitted.iter().map(|(&i, &y)| (i, y)));
    if prediction(old, &e.trace) == *yes {
        return None;
    }
    let mut local = old.clone();
    let assess = |f: &Field, mut grad: Option<&mut [f64]>| -> Option<Check> {
        let mut c = Check {
            lower: vec![],
            upper: vec![],
            loss: 0.,
        };
        for (&i, &b) in &evidence {
            let row = &e.trace.rows[i];
            let z = score(f, row);
            let residual = f64::from(b) - z;
            c.upper.push((z > 0.5) == b);
            c.loss += residual * residual;
            if let Some(dx) = grad.as_deref_mut() {
                let (_, g) = independent::row_gradient(f, row, None, 0)?;
                for (d, v) in dx.iter_mut().zip(g) {
                    *d += residual * v;
                }
            }
        }
        Some(c)
    };
    for _ in 0..3 {
        let mut dx = vec![0.; local.blocks[0].len() * 9];
        let before = assess(&local, Some(&mut dx))?;
        let norm = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() || norm < 1e-12 {
            return None;
        }
        for x in &mut dx {
            *x /= norm.max(1.);
        }
        let step = known::backtrack(|rate| {
            let mut trial = local.clone();
            known::adjust(&mut trial.blocks[0], &dx, rate);
            if !assess(&trial, None).is_some_and(|c| c.preserves(&before)) {
                return false;
            }
            local = trial;
            true
        });
        if step == 0. {
            return None;
        }
        if prediction(&local, &e.trace) == *yes {
            // Protect old complete solutions and every previously sound
            // partial judgment. Do not use trial outputs as observations.
            for prev in past {
                let after = prediction(&local, &prev.trace);
                if let Some(ok) = prev.accepted() {
                    if &after != ok {
                        return None;
                    }
                } else {
                    let before = prediction(old, &prev.trace);
                    for (&i, &ok) in prev
                        .marks
                        .submitted
                        .iter()
                        .chain(prev.retry.iter().flat_map(|(_, m)| m.submitted.iter()))
                    {
                        if before[i] == ok && after[i] != ok {
                            return None;
                        }
                    }
                }
            }
            return Some(local);
        }
    }
    None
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
}
impl Student {
    fn ask(&self, t: &Trace, candidates: &Paths) -> Option<Question> {
        let mut best = None;
        for (old, (trace, graded)) in self
            .bank
            .iter()
            .map(|t| (t, None))
            .chain(self.history.iter().map(|e| (&e.trace, Some(e))))
            .enumerate()
        {
            if self.asked.contains(&old)
                || t.text == trace.text
                || t.prompt == trace.prompt
                || t.words.is_disjoint(&trace.words)
            {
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
                    });
                }
            }
        }
        best
    }
}

#[derive(Default)]
struct Stats {
    prune: usize,
    novel: usize,
    tried: usize,
    committed: usize,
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
        upper: &Field,
        teacher: &mut examiner::Teacher,
        stats: &mut Stats,
        may_ask: bool,
        verbose: bool,
    ) {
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
                            "课堂追问\t{}\t另例「{}」的整答「{}」成立吗？\t{} 区分 {} 共词 {:?}",
                            t.prompt,
                            other.prompt,
                            render(&other.text, &question.proposal),
                            yes,
                            question.separation,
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
        if !episode.marks.whole && episode.accepted().is_some() {
            stats.tried += 1;
            if let Some(local) = adapt(
                self.learned.as_ref().unwrap_or(upper),
                &episode,
                &self.history,
            ) {
                self.learned = Some(local);
                stats.committed += 1;
            }
        }
        self.remember(episode);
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
    let (student, _) = session(r, read, train, bank, true, verbose)?;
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
    let mut cost = Cost {
        capture: true,
        ..Default::default()
    };
    let mut seen = BTreeSet::new();
    for [title, q, _] in bank.iter().chain(train) {
        if !seen.insert(q) {
            return Err("duplicate classroom prompt".into());
        }
        let text = &read[title];
        r.cycle.as_ref().unwrap().answer(r, text, q, &mut cost)?;
        let trace = Trace::observe(r, text, q, cost.draft.take().unwrap())?;
        if student.bank.len() < bank.len() {
            student.bank.push(trace);
            continue;
        }
        student.practice(
            trace,
            &r.cycle.as_ref().unwrap().upper,
            &mut teacher,
            &mut stats,
            may_ask,
            verbose,
        );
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
        stats.tried,
        stats.committed,
        stats.tried - stats.committed
    );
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
            rows: vec![],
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
