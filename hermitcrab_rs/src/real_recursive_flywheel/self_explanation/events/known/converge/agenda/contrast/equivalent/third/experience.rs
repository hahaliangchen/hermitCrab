//! Event-local failure records and leave-one-event-out evaluation.
//! Teachers grade submitted texts. Only the evaluator owns expected text.
use super::*;
mod uncertainty;
pub(crate) use uncertainty::{Classroom, Tutor};
type Output = BTreeMap<usize, usize>;

#[derive(Clone, Debug)]
struct Trace {
    words: Vec<String>,
    draft: Draft,
    schedule: Vec<Cell>,
    parked: Path,
}

impl Trace {
    fn path(&self, d: usize) -> Path {
        let Some(s) = self.draft.0.get(&d) else {
            return Path::new();
        };
        if s.chosen == s.first.at {
            s.first.via.clone()
        } else {
            s.second.as_ref().unwrap().via.clone()
        }
    }
    fn from_event(e: &Event, log: &Ledger, draft: &Draft) -> Self {
        Self {
            words: e.t.iter().map(|t| t.text.clone()).collect(),
            draft: draft.clone(),
            schedule: log.order.clone(),
            parked: log.parked.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Marks {
    whole: bool,
    submitted: BTreeMap<usize, bool>,
}
fn rendered(lower: &Lower, words: &[String], d: usize, at: usize) -> String {
    lower.fields[d].kind.render(&words[at])
}
fn mark(lower: &Lower, words: &[String], answer: &Output, expected: &Answer) -> Marks {
    let mut texts = Answer::new();
    let submitted = answer
        .iter()
        .map(|(&d, &at)| {
            let text = rendered(lower, words, d, at);
            let yes = expected.contains(&text);
            texts.insert(text);
            (d, yes)
        })
        .collect();
    Marks {
        whole: texts == *expected,
        submitted,
    }
}

#[derive(Default)]
pub(in super::super::super) struct Archive {
    success: Vec<Trace>,
    exam: Vec<(Trace, Answer)>,
    control: Vec<(Trace, Answer)>,
}
impl Archive {
    pub(in super::super::super) fn capture(
        &mut self,
        e: &Event,
        log: &Ledger,
        draft: &Draft,
        gold: &Answer,
        raw: &str,
    ) {
        let t = Trace::from_event(e, log, draft);
        if raw == STORIES {
            if mark(e.lower, &t.words, &draft.answers(), gold).whole {
                self.success.push(t);
            }
        } else if raw == COMPOSITION {
            self.exam.push((t, gold.clone()));
        } else {
            self.control.push((t, gold.clone()));
        }
    }
}

fn open(lower: &Lower, d: usize) -> bool {
    matches!(lower.fields[d].kind, Continuation::Span(..))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Edit {
    Block(Cell),
    Drop(usize),
    Substitute(usize, String),
}

#[derive(Debug, Clone)]
struct Attempt {
    edit: Edit,
    output: Output,
    proof: BTreeMap<usize, Path>,
    past: Vec<usize>,
}

// Extract only interventions suggested by naturally occurring traces.
// The new token remains in the original event. A replay is disposable.
fn interventions(t: &Trace, history: &[Trace], lower: &Lower) -> BTreeSet<Edit> {
    let mut edits = BTreeSet::new();
    for &d in t.draft.0.keys() {
        edits.extend(t.path(d).into_iter().map(Edit::Block));
    }
    for k in 0..t.words.len() {
        edits.insert(Edit::Drop(k));
    }
    for h in history {
        if h.words.len() != t.words.len() {
            continue;
        }
        let bound = h
            .draft
            .0
            .iter()
            .filter_map(|(&d, s)| open(lower, d).then_some(s.chosen))
            .collect::<Group>();
        let anchors: Vec<_> = h
            .words
            .iter()
            .enumerate()
            .filter(|(i, _)| !bound.contains(i))
            .collect();
        if !anchors.iter().any(|&(i, w)| *w == t.words[i]) {
            continue;
        }
        for (i, w) in anchors {
            if *w != t.words[i] {
                edits.insert(Edit::Substitute(i, w.clone()));
            }
        }
    }
    edits
}

fn intervene(words: &[String], edit: &Edit) -> (Vec<String>, Path) {
    let mut words = words.to_vec();
    let mut blocked = Path::new();
    match edit {
        Edit::Drop(i) => {
            words.remove(*i);
        }
        Edit::Substitute(i, w) => words[*i] = w.clone(),
        Edit::Block(cell) => {
            blocked.insert(*cell);
        }
    }
    (words, blocked)
}

// Never map a pointer to an inserted token. Every reported occurrence
// must have existed in the unmodified question.
fn replay(e: &Event, edit: &Edit, t: &Trace, history: &[Trace]) -> Option<Attempt> {
    let (words, blocked) = intervene(&t.words, edit);
    let v = e.rebuild(&words);
    let log = v.search(blocked, Policy::Explore, capacity(e.lower, e.lex));
    let mut output = Output::new();
    let mut proof = BTreeMap::new();
    for (&d, c) in &log.known {
        let pos = if open(e.lower, d) {
            match edit {
                Edit::Drop(k) => c.at + usize::from(c.at >= *k),
                Edit::Substitute(k, _) if c.at == *k => return None,
                _ => c.at,
            }
        } else {
            0
        };
        output.insert(d, pos);
        proof.insert(d, c.via.clone());
    }
    if output.is_empty() {
        return None;
    }
    // A whole pattern of readouts and ordered pointers must have been
    // observed together in real successful runs of the same width.
    let past = history
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            (h.words.len() == words.len()
                && h.draft.0.len() == log.known.len()
                && log.known.iter().all(|(&d, c)| {
                    h.draft
                        .0
                        .get(&d)
                        .is_some_and(|s| !open(e.lower, d) || s.chosen == c.at)
                })
                && match edit {
                    Edit::Substitute(k, w) => h.words[*k] == *w,
                    _ => true,
                })
            .then_some(i)
        })
        .collect::<Vec<_>>();
    if past.is_empty() {
        return None;
    }
    Some(Attempt {
        edit: edit.clone(),
        output,
        proof,
        past,
    })
}

// Align only already verified relation words. A changed view may change
// the kind of event. Copy the pointing operation, never its new outcome.
fn roles(e: &Event, bank: &Bank, rows: &[Example]) -> BTreeMap<usize, usize> {
    let mut ids = BTreeMap::new();
    let known: Group = bank.routes.values().map(|r| r.0).collect();
    for d in 0..e.lower.fields.len() {
        if !open(e.lower, d) {
            continue;
        }
        if let Some(r) = bank.routes.get(&d) {
            ids.insert(d, r.0);
            continue;
        }
        let candidates = known
            .iter()
            .copied()
            .filter(|id| transfer(e, rows, &bank.model, d, bank.model.q[id]).is_some())
            .collect::<Vec<_>>();
        if candidates.len() == 1 {
            ids.insert(d, candidates[0]);
        }
    }
    ids
}

// Open occurrences are compared by their order and equality, so that
// a new proper name or different spacing cannot create a new class.
type Shape = Vec<(usize, Option<usize>)>;
fn shape(l: &Lower, out: &Output) -> Shape {
    let positions = out
        .iter()
        .filter_map(|(&d, &at)| open(l, d).then_some(at))
        .collect::<Group>();
    out.iter()
        .map(|(&d, &at)| (d, open(l, d).then(|| positions.range(..at).count())))
        .collect()
}

struct Lab<'a> {
    lower: &'a Lower<'a>,
    history: &'a [Trace],
    ids: BTreeMap<usize, usize>,
    forms: BTreeMap<Shape, Vec<usize>>,
    split: usize,
}
impl<'a> Lab<'a> {
    fn new(e: &'a Event<'a>, bank: &Bank, rows: &[Example], history: &'a [Trace]) -> Self {
        let mut forms = BTreeMap::<_, Vec<_>>::new();
        for (i, h) in history.iter().enumerate() {
            forms
                .entry(shape(e.lower, &h.draft.answers()))
                .or_default()
                .push(i);
        }
        Self {
            lower: e.lower,
            history,
            ids: roles(e, bank, rows),
            forms,
            split: history.len() * 3 / 4,
        }
    }

    fn project(&self, a: &Attempt, fields: &Group) -> Option<Output> {
        if fields == &a.output.keys().copied().collect::<Group>() || fields.is_empty() {
            return Some(a.output.clone());
        }
        let mut out = Output::new();
        for &d in fields {
            let at = if open(self.lower, d) {
                let key = self.ids.get(&d)?;
                let mut mapped = a
                    .output
                    .iter()
                    .filter_map(|(p, &pos)| (self.ids.get(p) == Some(key)).then_some(pos));
                let k = mapped.next()?;
                if mapped.next().is_some() {
                    return None;
                }
                k
            } else {
                0
            };
            out.insert(d, at);
        }
        Some(out)
    }

    // Positive claims determine common consequences, never answer positions.
    fn implied_fields(&self, locks: &Group) -> Group {
        if locks.is_empty() {
            return Group::new();
        }
        let mut donors = self
            .history
            .iter()
            .filter(|h| locks.iter().all(|d| h.draft.0.contains_key(d)));
        let Some(first) = donors.next() else {
            return Group::new();
        };
        let mut shared = first.draft.0.keys().copied().collect::<Group>();
        for h in donors {
            shared.retain(|d| h.draft.0.contains_key(d));
        }
        shared
    }

    // Relative offset zero is also evidence. Veto a substitution if
    // the proposed occurrence appears in both partitions for this
    // readout and every one of those past decisions pointed elsewhere.
    fn contradicted(&self, t: &Trace, out: &Output) -> bool {
        out.iter().any(|(&d, &at)| {
            if !open(self.lower, d) {
                return false;
            }
            let mut seen = [0; 2];
            for (i, h) in self.history.iter().enumerate() {
                let Some(step) = h.draft.0.get(&d) else {
                    continue;
                };
                if h.words[step.chosen] == t.words[at] {
                    return false;
                }
                if h.words.contains(&t.words[at]) {
                    seen[usize::from(i >= self.split)] += 1;
                }
            }
            seen[0] >= 2 && seen[1] > 0
        })
    }

    // Only the submitted claims receive a mark. No omitted field or
    // alternative position is named by the teacher.
    fn propose(
        &self,
        t: &Trace,
        trials: &[Attempt],
        marks: Option<&Marks>,
    ) -> BTreeMap<Output, Vec<usize>> {
        let locks = t
            .draft
            .0
            .iter()
            .filter_map(|(&d, s)| marks.map_or(s.verified, |m| m.submitted[&d]).then_some(d))
            .collect::<Group>();
        let mut fields = self.implied_fields(&locks);
        fields.extend(t.draft.0.keys().copied());
        let old = t.draft.answers();
        let mut options = BTreeMap::<Output, Vec<usize>>::new();
        for (i, a) in trials.iter().enumerate() {
            let Some(out) = self.project(a, &fields) else {
                continue;
            };
            if out == old
                || locks.iter().any(|d| out.get(d) != old.get(d))
                || self.contradicted(t, &out)
            {
                continue;
            }
            if let Some(m) = marks {
                if m.submitted.iter().any(|(&d, &ok)| {
                    !ok && out.get(&d).is_none_or(|&at| {
                        rendered(self.lower, &t.words, d, at)
                            == rendered(self.lower, &t.words, d, old[&d])
                    })
                }) {
                    continue;
                }
            }
            let Some(support) = self.forms.get(&shape(self.lower, &out)) else {
                continue;
            };
            if support.iter().filter(|&&i| i < self.split).count() < 2
                || !support.iter().any(|&i| i >= self.split)
            {
                continue;
            }
            options.entry(out).or_default().push(i);
        }
        options
    }
}

// Only a witness set and a changed dependency survive the transition.
// No rendered continuation, candidate position or replacement word is
// supplied by this record to the new event.
#[derive(Debug, Clone)]
struct Transition {
    past: Group,
    changed: Path,
}
#[derive(Debug)]
struct Episode {
    before: Trace,
    marks: Marks,
    probes: Vec<Attempt>,
    revision: Option<Output>,
    checked: Option<Marks>,
    lessons: Vec<Transition>,
}

fn other_lessons<'a>(episodes: &'a [Episode], target: &Trace) -> Vec<&'a Transition> {
    episodes
        .iter()
        .filter(|ep| {
            ep.before.words != target.words
                && !ep.marks.whole
                && ep.checked.as_ref().is_some_and(|m| m.whole)
        })
        .flat_map(|ep| &ep.lessons)
        .collect()
}

fn changed_paths(t: &Trace, a: &Attempt, submitted: &Output) -> Path {
    let mut changed = Path::new();
    for (&d, &at) in &a.output {
        // A probe can yield extra, unsubmitted consequences. A correct
        // revision does not certify those or an unrelated rescheduling.
        if submitted.get(&d) == Some(&at) && t.draft.0.get(&d).is_none_or(|s| s.chosen != at) {
            changed.extend(&a.proof[&d]);
        }
    }
    changed
}

impl Lab<'_> {
    fn trials(&self, base: &Event, t: &Trace) -> Vec<Attempt> {
        let e = base.rebuild(&t.words);
        interventions(t, self.history, self.lower)
            .into_iter()
            .filter_map(|x| replay(&e, &x, t, self.history))
            .collect()
    }

    // Compare actual proof cells, not just the final text. The fit and
    // check partitions come from the original fixed shuffle.
    fn diagnose(&self, t: &Trace, a: &Attempt) {
        let active = t
            .schedule
            .iter()
            .copied()
            .filter(|k| !t.parked.contains(k))
            .collect::<Path>();
        let after: Path = a.proof.values().flatten().copied().collect();
        let common: Path = after.intersection(&active).copied().collect();
        let fresh: Path = after.difference(&active).copied().collect();
        println!(
            "      {:?} 历史 {:?} 保留单元 {common:?} 新启用 {fresh:?}",
            a.edit, a.past
        );
        for (&d, &at) in &a.output {
            if t.draft.0.get(&d).is_some_and(|s| s.chosen == at) {
                continue;
            }
            let old = t.path(d);
            let historical: Path = a
                .past
                .iter()
                .flat_map(|&i| self.history[i].path(d))
                .collect();
            let delta = compare(
                &old.iter().copied().collect::<Vec<_>>(),
                &historical.iter().copied().collect::<Vec<_>>(),
            );
            println!("        {} 词位 {:?} → {} 原依赖 {old:?} 成功依赖 {historical:?} 共有 {} 试算依赖 {:?}",self.lower.name(d),t.draft.0.get(&d).map(|s|s.chosen),at,delta.common.len(),a.proof[&d]);
        }
    }

    // One first submission and at most one revision. The teacher sees
    // no intervened inputs. All trial generation and selection are blind
    // to the score of the revision.
    fn study(
        &self,
        base: &Event,
        t: &Trace,
        marks: Marks,
        grade: impl FnOnce(&Output) -> Marks,
        verbose: bool,
    ) -> Episode {
        let mut ep = Episode {
            before: t.clone(),
            marks,
            probes: vec![],
            revision: None,
            checked: None,
            lessons: vec![],
        };
        if ep.marks.whole {
            return ep;
        }
        ep.probes = self.trials(base, t);
        let options = self.propose(t, &ep.probes, Some(&ep.marks));
        if verbose {
            println!(
                "  复盘 {:?} 初答 {:?} 对错 {:?} 形态历史 {} 可行方案 {}",
                t.words,
                t.draft.answers(),
                ep.marks.submitted,
                self.forms
                    .get(&shape(self.lower, &t.draft.answers()))
                    .map_or(0, Vec::len),
                options.len()
            );
            println!("    调度 {:?} 暂停 {:?}", t.schedule, t.parked);
            for (&d, s) in &t.draft.0 {
                println!(
                    "    提交 {} {} 首路 {:?} 隔离 {:?}",
                    rendered(self.lower, &t.words, d, s.chosen),
                    ep.marks.submitted[&d],
                    s.first,
                    s.second
                );
            }
        }
        if options.len() != 1 {
            return ep;
        }
        let (rev, ids) = options.into_iter().next().unwrap();
        let check = grade(&rev);
        for i in ids {
            let a = &ep.probes[i];
            if verbose {
                self.diagnose(t, a);
            }
            if !check.whole {
                continue;
            }
            let changed = changed_paths(t, a, &rev);
            if changed.is_empty() {
                continue;
            }
            // A replayed dependency must itself have appeared in the
            // corresponding successful decision. Do not promote arbitrary
            // changes elsewhere in the search queue.
            let past = a
                .past
                .iter()
                .copied()
                .filter(|&i| {
                    a.proof.iter().any(|(&d, p)| {
                        rev.get(&d) == a.output.get(&d)
                            && p.intersection(&changed)
                                .any(|k| self.history[i].path(d).contains(k))
                    })
                })
                .collect::<Group>();
            if past.len() >= 2 {
                ep.lessons.push(Transition { past, changed });
            }
        }
        if verbose {
            println!(
                "    复答 {:?} 整题 {} 可复用变化 {:?}",
                rev, check.whole, ep.lessons
            );
        }
        ep.revision = Some(rev);
        ep.checked = Some(check);
        ep
    }

    // A held-out event gets no marks at all. Only a newly computed
    // proposal can be selected. Replaying a source answer is impossible.
    fn apply(
        &self,
        base: &Event,
        t: &Trace,
        lessons: &[&Transition],
        variant: Recall,
        verbose: bool,
    ) -> Option<Output> {
        let old = t.draft.answers();
        if self.forms.contains_key(&shape(self.lower, &old)) {
            return None;
        }
        let trials = self.trials(base, t);
        let options = self.propose(t, &trials, None);
        // A single old-history solution needs no inter-event hint.
        // All ablations share this baseline. Only ambiguous proposals
        // can be disambiguated by a prior correction.
        if variant == Recall::HistoryOnly || options.len() <= 1 {
            return (options.len() == 1).then(|| options.into_keys().next().unwrap());
        }
        let competing = options.len();
        let mut picked = BTreeSet::new();
        for (out, indices) in options {
            for i in indices {
                let a = &trials[i];
                let changed = changed_paths(t, a, &out);
                for lesson in lessons {
                    if (variant != Recall::WitnessOnly && lesson.changed.is_disjoint(&changed))
                        || (variant != Recall::CellsOnly
                            && a.past.iter().filter(|k| lesson.past.contains(k)).count() < 2)
                    {
                        continue;
                    }
                    if verbose {
                        println!("    盲迁移 {:?} 竞争方案 {competing} 试算 {:?} 旧证据 {:?} 新证据 {:?}",t.words,a.edit,lesson.past,a.past);
                    }
                    picked.insert(out.clone());
                }
            }
        }
        (picked.len() == 1).then(|| picked.pop_first().unwrap())
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Recall {
    HistoryOnly,
    CellsOnly,
    WitnessOnly,
    Both,
}

#[derive(Default)]
struct Score {
    whole: usize,
    hits: usize,
    extra: usize,
    better: usize,
    worse: usize,
    passed: Vec<usize>,
}
impl Score {
    fn add(&mut self, l: &Lower, t: &Trace, out: &Output, gold: &Answer, i: usize) {
        let texts = |a: &Output| {
            a.iter()
                .map(|(&d, &at)| rendered(l, &t.words, d, at))
                .collect::<Answer>()
        };
        let before = texts(&t.draft.answers());
        let after = texts(out);
        self.hits += after.intersection(gold).count();
        self.extra += after.difference(gold).count();
        self.better += usize::from(before != *gold && after == *gold);
        self.worse += usize::from(before == *gold && after != *gold);
        if after == *gold {
            self.whole += 1;
            self.passed.push(i + 1);
        }
    }
    fn print(&self, seed: u64, name: &str) {
        println!(
            "seed {seed} {name} 整题 {} 后文 {} 多报 {} 纠正 {} 误改 {}",
            self.whole, self.hits, self.extra, self.better, self.worse
        );
        if self.passed.len() <= 6 {
            println!("  {name}通过 {:?}", self.passed);
        }
    }
}
impl Archive {
    pub(in super::super::super) fn run(
        self,
        lower: &Lower,
        lex: &Lexicon,
        probes: &Probes,
        bank: &Bank,
        rows: &[Example],
        seed: u64,
        review: Option<(&Verifier, Mode)>,
    ) {
        let base = Event::new(lower, lex, probes, rows[0].event);
        let history = rows
            .iter()
            .filter_map(|r| {
                self.success
                    .iter()
                    .find(|s| s.words.concat() == r.event)
                    .cloned()
            })
            .collect::<Vec<_>>();
        if history.len() != rows.len() {
            println!("seed {seed} 经验实验缺少完整的已验证训练记录，跳过迁移");
            return;
        }
        let lab = Lab::new(&base, bank, rows, &history);
        if let Some((verifier, mode)) = review {
            uncertainty::run(
                &lab,
                &base,
                verifier,
                rows,
                &self.exam,
                &self.control,
                seed,
                mode,
            );
            return;
        }
        println!(
            "seed {seed} 历史 {} 形态 {} 方向 {}",
            history.len(),
            lab.forms.len(),
            lab.ids.len()
        );
        let mut raw = Score::default();
        let mut direct = Score::default();
        let mut held = Score::default();
        let mut ablations: [Score; 3] = Default::default();
        let mut online = Score::default();
        let mut isolated = Score::default();
        let mut control = Score::default();
        let mut combined = Score::default();
        let memory: Vec<_> = self
            .exam
            .iter()
            .map(|(t, gold)| {
                let teacher = |a: &Output| mark(lower, &t.words, a, gold);
                lab.study(&base, t, teacher(&t.draft.answers()), teacher, true)
            })
            .collect();
        for (i, (t, gold)) in self.exam.iter().enumerate() {
            let prior = t.draft.answers();
            let lessons = other_lessons(&memory, t);
            let blind = lab.apply(&base, t, &lessons, Recall::Both, true);
            let preceding = other_lessons(&memory[..i], t);
            let forward = lab.apply(&base, t, &preceding, Recall::Both, false);
            online.add(lower, t, forward.as_ref().unwrap_or(&prior), gold, i);
            // Remove each individual source episode before reapplying
            // the lesson. All decisions precede scoring the target.
            if !lessons.is_empty() {
                for (j, src) in memory.iter().enumerate() {
                    if src.before.words == t.words || src.lessons.is_empty() {
                        continue;
                    }
                    let without: Vec<_> = memory
                        .iter()
                        .filter(|ep| {
                            ep.before.words != src.before.words && ep.before.words != t.words
                        })
                        .flat_map(|ep| &ep.lessons)
                        .collect();
                    if lab.apply(&base, t, &without, Recall::Both, false) != blind {
                        println!("    撤掉题{}纠错后题{}选择改变", j + 1, i + 1);
                    }
                }
            }
            let solo = lab.apply(&base, t, &[], Recall::Both, false);
            isolated.add(lower, t, solo.as_ref().unwrap_or(&prior), gold, i);
            for (score, mode) in ablations.iter_mut().zip([
                Recall::HistoryOnly,
                Recall::CellsOnly,
                Recall::WitnessOnly,
            ]) {
                let pred = lab.apply(&base, t, &lessons, mode, false);
                score.add(lower, t, pred.as_ref().unwrap_or(&prior), gold, i);
            }
            let rev = memory[i].revision.as_ref();
            raw.add(lower, t, &prior, gold, i);
            direct.add(lower, t, rev.unwrap_or(&prior), gold, i);
            held.add(lower, t, blind.as_ref().unwrap_or(&prior), gold, i);
            let assisted = if memory[i].marks.whole {
                &prior
            } else {
                rev.or(forward.as_ref()).unwrap_or(&prior)
            };
            combined.add(lower, t, assisted, gold, i);
            if !memory[i].marks.whole || blind.is_some() {
                let show = |out: &Output| {
                    out.iter()
                        .map(|(&d, &at)| rendered(lower, &t.words, d, at))
                        .collect::<Answer>()
                };
                println!(
                    "  第{}题 初答 {:?} 自改 {:?} 留出 {:?}",
                    i + 1,
                    show(&prior),
                    rev.map(show),
                    blind.as_ref().map(show)
                );
            }
            // Score only. Opposing natural outcomes are never passed
            // to a teacher, a hypothesis selector or the memory.
            if blind.is_some() {
                for (other, reference) in &self.control {
                    if other.words.len() == t.words.len()
                        && other
                            .words
                            .iter()
                            .zip(&t.words)
                            .filter(|(x, y)| x != y)
                            .count()
                            == 1
                    {
                        println!(
                            "    单词差异对照 {} 后文相同 {}",
                            other.words.concat(),
                            reference == gold
                        );
                    }
                }
            }
        }
        for (i, (t, gold)) in self.control.iter().enumerate() {
            let lessons = other_lessons(&memory, t);
            let out = lab
                .apply(&base, t, &lessons, Recall::Both, false)
                .unwrap_or_else(|| t.draft.answers());
            control.add(lower, t, &out, gold, i);
        }
        let [none, cells, witness] = ablations;
        assert_eq!(isolated.passed, none.passed);
        for (name, score) in [
            ("经验前", raw),
            ("原题复盘", direct),
            ("仅旧成功史", none),
            ("仅变化单元", cells),
            ("仅共同案例", witness),
            ("留一题", held),
            ("仅前题", online),
            ("复盘和迁移", combined),
            ("常规迁移", control),
        ] {
            score.print(seed, name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank(word: &str) -> Trace {
        Trace {
            words: vec![word.to_owned()],
            draft: Draft::default(),
            schedule: vec![],
            parked: Path::new(),
        }
    }

    #[test]
    fn duplicates_and_unverified_attempts_cannot_teach() {
        let marks = |whole| Marks {
            whole,
            submitted: BTreeMap::new(),
        };
        let ep = |word: &str, before, after| Episode {
            before: blank(word),
            marks: marks(before),
            probes: vec![],
            revision: None,
            checked: Some(marks(after)),
            lessons: vec![Transition {
                past: Group::from([0, 1]),
                changed: Path::from([Cell::Field(0)]),
            }],
        };
        let book = vec![
            ep("x", false, true),
            ep("x", false, true),
            ep("y", false, false),
            ep("z", true, true),
        ];
        assert!(other_lessons(&book, &blank("x")).is_empty());
        assert_eq!(other_lessons(&book, &blank("q")).len(), 2);
    }

    #[test]
    fn unsubmitted_probe_outputs_do_not_become_corrections() {
        let t = blank("x");
        let a = Attempt {
            edit: Edit::Drop(0),
            output: Output::from([(0, 1), (2, 1)]),
            proof: BTreeMap::from([
                (0, Path::from([Cell::Field(0)])),
                (2, Path::from([Cell::Field(2)])),
            ]),
            past: vec![0, 1],
        };
        assert!(changed_paths(&t, &a, &Output::new()).is_empty());
        assert_eq!(
            changed_paths(&t, &a, &Output::from([(0, 1), (2, 0)])),
            Path::from([Cell::Field(0)])
        );
    }

    fn submit(e: &Event) -> Trace {
        let l = e.search(Path::new(), Policy::Explore, capacity(e.lower, e.lex));
        let mut draft = Draft::default();
        for (&d, a) in &l.known {
            draft.record(d, a, None, a.at, false);
        }
        Trace::from_event(e, &l, &draft)
    }

    #[test]
    fn replay_retains_original_paths_and_only_transfers_confirmed_changes() {
        let seed = 31;
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let brain = build(&memory, seed, false).unwrap();
        let mut s = Student::new(&memory, &brain, seed, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            s.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&s).unwrap();
        let rows = observations(&lower);
        let mut lex = Lexicon::fit(&lower, &rows, seed);
        grow::install(&mut lex, &lower, &rows, seed);
        for _ in 0..3 {
            grow::refine(&mut lex, &lower, &rows[..rows.len() * 3 / 4]);
            grow::adjust_gates(&mut lex, &lower, &rows);
        }
        let probes = Probes::fit(&lower, &rows);
        let v = Verifier::fit(&lower, &rows, seed, View::Offset);
        let bank = Bank::fit(&lower, &rows, &v, seed, false);
        let event = |x| Event::new(&lower, &lex, &probes, x);
        let history = rows
            .iter()
            .map(|r| submit(&event(r.event)))
            .collect::<Vec<_>>();
        let base = event(rows[0].event);
        let lab = Lab::new(&base, &bank, &rows, &history);
        let queries = stories(COMPOSITION);
        let source = &queries[4];
        let t = submit(&event(source.event));
        let original = t.draft.answers();
        let gold: Answer = source.rest.iter().map(|s| s.to_string()).collect();
        let grade = |out: &Output| mark(&lower, &t.words, out, &gold);
        let mut calls = 0;
        let ep = lab.study(
            &base,
            &t,
            grade(&original),
            |out| {
                calls += 1;
                grade(out)
            },
            false,
        );
        assert_eq!(calls, 1);
        assert_eq!(ep.before.draft.answers(), original);
        assert!(!ep.lessons.is_empty());
        let revised = ep.revision.as_ref().unwrap();
        for (&d, &yes) in &ep.marks.submitted {
            if yes {
                assert_eq!(revised[&d], original[&d]);
            }
        }
        let denied = lab.study(
            &base,
            &t,
            grade(&original),
            |_| Marks {
                whole: false,
                submitted: BTreeMap::new(),
            },
            false,
        );
        assert!(denied.lessons.is_empty());
        let target = submit(&event(queries[5].event));
        let book = [ep];
        let learned = other_lessons(&book, &target);
        assert!(other_lessons(&book, &t).is_empty());
        let guess = lab
            .apply(&base, &target, &learned, Recall::Both, false)
            .unwrap();
        assert!(lab
            .apply(&base, &target, &[], Recall::Both, false)
            .is_none());
        // Only inspect the withheld answer after search is complete.
        let reference = queries[5].rest.iter().map(|s| s.to_string()).collect();
        assert!(mark(&lower, &target.words, &guess, &reference).whole);
        uncertainty::check_transfer(&lower, &rows, &v, &t, &target, &guess);
        assert_eq!(t.draft.answers(), original);
    }
}
