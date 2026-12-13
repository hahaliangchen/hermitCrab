//! A one-shot critique can reopen a failed step. Search is local to one
//! event. Neither the teacher nor the held-out continuations enter fit().
use super::*;

type Id = (usize, usize); // frozen layer and local field
type Facts = BTreeMap<Id, usize>;
type Answer = BTreeSet<String>;

struct Trace {
    asked: BTreeSet<Id>,
    fired: Facts,
    bypass: Facts,
}

fn field(s: &Student, id: Id) -> &Field {
    &s.encoder.frozen[id.0].fields[id.1]
}

fn render(s: &Student, t: &[Token], id: Id, at: usize) -> String {
    field(s, id).kind.render(&t[at].text)
}

fn answer(s: &Student, t: &[Token], facts: &Facts) -> Answer {
    facts
        .iter()
        .map(|(&id, &at)| render(s, t, id, at))
        .collect()
}

// Run each frozen readout on the exact prefix of messages it saw during
// training. Shadow queries never send unverified edges to the next layer.
fn trace(s: &Student, mut t: Vec<Token>, probe: bool) -> Trace {
    let mut log = Trace {
        asked: BTreeSet::new(),
        fired: Facts::new(),
        bypass: Facts::new(),
    };
    for (depth, l) in s.encoder.frozen.iter().enumerate() {
        if probe {
            let asked = l.routes.as_ref().unwrap().queried(&t);
            for (i, f) in l.fields.iter().enumerate() {
                if asked.contains(&i) {
                    log.asked.insert((depth, i));
                } else if let Some((at, _)) = f.predict(&t) {
                    log.bypass.insert((depth, i), at);
                }
            }
        }
        for (id, at) in l.annotate(&mut t, depth, None) {
            log.fired.insert((depth, id), at);
        }
    }
    log
}

// A diagnostic query temporarily leaves one occurrence outside its local
// window. Restore pointers to original positions; never re-segment joined text.
pub(super) fn window(enc: &Encoder, t: &[Token], skip: usize) -> Vec<Token> {
    let words = t
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != skip)
        .map(|(_, tok)| tok.text.clone())
        .collect::<Vec<_>>();
    let mut local = enc.occurrences(&words, false);
    // Rebuild length-dependent tags, but inherit room evidence from the
    // original occurrences, including any diagnostic room interventions.
    for (i, item) in local.iter_mut().enumerate() {
        let old = &t[i + usize::from(i >= skip)];
        item.prior.clone_from(&old.prior);
        item.inferred.clone_from(&old.inferred);
    }
    local
}

fn subquery(s: &Student, t: &[Token], skip: usize) -> Facts {
    let mut f = trace(s, window(&s.encoder, t, skip), false).fired;
    for (&id, pos) in &mut f {
        if matches!(field(s, id).kind, Continuation::Span(..)) && *pos >= skip {
            *pos += 1;
        }
    }
    f
}

#[derive(Clone, Debug, Ord, PartialOrd, Eq, PartialEq)]
pub(super) enum Anchor {
    Word(String),
    Projection(usize, String),
}
pub(super) fn anchors(t: &Token) -> impl Iterator<Item = Anchor> + '_ {
    std::iter::once(Anchor::Word(t.text.clone())).chain(
        t.inferred
            .iter()
            .map(|(room, v)| Anchor::Projection(*room, v.clone())),
    )
}

#[derive(Default)]
struct Evidence {
    support: BTreeSet<usize>,
    contradicted: bool,
}

#[derive(Default)]
struct Search {
    // Support indices are training events, not manually authored relations.
    active: BTreeMap<Id, BTreeSet<usize>>,
    called: BTreeMap<Id, BTreeSet<usize>>,
    stable: BTreeMap<(Anchor, Id), Evidence>,
}

impl Search {
    fn fit(s: &Student) -> Result<Self, Box<dyn Error>> {
        if !s.pending.is_empty() {
            return Err("uncertified readouts remain".into());
        }
        let mut search = Self::default();
        let mut seen = BTreeSet::new();
        for (i, story) in stories(STORIES).into_iter().enumerate() {
            if !seen.insert(story.event) {
                continue;
            }
            let t = s.encoder.surface(story.event, false);
            let log = trace(s, t.clone(), true);
            for id in log.asked {
                search.called.entry(id).or_default().insert(i);
            }
            let facts = log.fired;
            for &id in facts.keys() {
                search.active.entry(id).or_default().insert(i);
            }
            // The full verified event is the reference. Subqueries never
            // become labeled examples or modify the existing workbenches.
            for (skip, tok) in t.iter().enumerate() {
                for (id, at) in subquery(s, &t, skip) {
                    for anchor in anchors(tok) {
                        let e = search.stable.entry((anchor, id)).or_default();
                        if facts.get(&id) == Some(&at) {
                            e.support.insert(i);
                        } else {
                            e.contradicted = true;
                        }
                    }
                }
            }
        }
        Ok(search)
    }

    fn supported(&self, t: &Token, id: Id) -> Option<Anchor> {
        anchors(t).find(|a| {
            self.stable
                .get(&(a.clone(), id))
                .is_some_and(|e| !e.contradicted && e.support.len() >= 2)
        })
    }

    // Learn which latent readouts never occurred apart in the relevant
    // direction. This can open a query but cannot select a word position.
    fn implies(&self, from: Id, to: Id) -> bool {
        from != to
            && self.active[&from].len() >= 2
            && self.active[&from].is_subset(&self.active[&to])
    }

    // Ask which other readouts have always accompanied a dispatch.
    // Never emit from this index. A fresh 81x81 or binding prediction
    // on the student's input is required as independent evidence.
    fn anticipate(&self, log: &Trace) -> BTreeMap<Id, Id> {
        let mut expected = BTreeMap::new();
        for &trigger in &log.asked {
            let Some(rows) = self.called.get(&trigger) else {
                continue;
            };
            if rows.len() < 2 {
                continue;
            }
            for (&id, observed) in &self.active {
                if trigger != id && rows.is_subset(observed) {
                    expected.entry(id).or_insert(trigger);
                }
            }
        }
        expected
    }
}

// Only marks on the student's own phrases and a gap count cross this boundary.
#[derive(Default)]
struct Critique {
    wrong: Answer,
    missing: usize,
}
fn mark(submitted: &Answer, expected: &Answer) -> Critique {
    Critique {
        wrong: submitted.difference(expected).cloned().collect(),
        missing: expected.difference(submitted).count(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Path {
    Direct(Id),
    Window(usize, Anchor),
    Joint(usize, Id),
    Related(Id),
}

#[derive(Clone, Copy)]
enum Disable<'a> {
    None,
    Single(&'a Path),
    Local,
    Binding,
    Joint,
}
impl Disable<'_> {
    fn blocks(self, path: &Path) -> bool {
        match self {
            Self::None => false,
            Self::Single(p) => p == path,
            Self::Local => matches!(path, Path::Window(..) | Path::Joint(..)),
            Self::Binding => matches!(path, Path::Related(..)),
            Self::Joint => matches!(path, Path::Joint(..)),
        }
    }
}

struct Trial {
    steps: Vec<Facts>,
    // Keep rejected hypotheses separate from supported alternatives.
    paths: BTreeMap<(Id, usize), BTreeSet<Path>>,
    unsupported: BTreeSet<Id>,
    blocked: BTreeSet<Id>,
}

impl Trial {
    fn current(&self) -> &Facts {
        self.steps.last().unwrap()
    }
    fn propose(&mut self, s: &Student, t: &[Token], fb: &Critique, id: Id, at: usize, path: Path) {
        if self.current().contains_key(&id) {
            return;
        }
        if fb.wrong.contains(&render(s, t, id, at)) {
            self.blocked.insert(id);
            return;
        }
        self.paths.entry((id, at)).or_default().insert(path);
    }

    // A weaker retrieval cue must not veto a separately validated view.
    // For unresolved position conflicts require an independent binder vote.
    fn commit(&mut self) {
        let mut next = self.current().clone();
        let mut choices = BTreeMap::<Id, BTreeSet<usize>>::new();
        let mut stable = BTreeMap::<Id, BTreeSet<usize>>::new();
        let mut bindings = BTreeMap::<Id, BTreeSet<usize>>::new();
        for (&(id, at), paths) in &self.paths {
            choices.entry(id).or_default().insert(at);
            for p in paths {
                match p {
                    Path::Window(..) => {
                        stable.entry(id).or_default().insert(at);
                    }
                    Path::Related(..) => {
                        bindings.entry(id).or_default().insert(at);
                    }
                    _ => {}
                }
            }
        }
        for (id, all) in choices {
            let options = stable.get(&id).unwrap_or(&all);
            if options.len() == 1 {
                next.entry(id).or_insert(*options.first().unwrap());
            } else if let Some(votes) = bindings.get(&id) {
                let mut matches = votes.intersection(options);
                if let (Some(&at), None) = (matches.next(), matches.next()) {
                    next.entry(id).or_insert(at);
                }
            }
        }
        self.steps.push(next);
    }
}

impl Search {
    fn explore(
        &self,
        s: &Student,
        t: &[Token],
        log: &Trace,
        fb: &Critique,
        off: Disable<'_>,
    ) -> Trial {
        let mut kept = log.fired.clone();
        kept.retain(|&id, at| !fb.wrong.contains(&render(s, t, id, *at)));
        let mut expected = self.anticipate(log);
        for &from in kept.keys() {
            for &to in self.active.keys() {
                if self.implies(from, to) {
                    expected.entry(to).or_insert(from);
                }
            }
        }
        // Lack of joint support in this small corpus warrants abstention
        // for this hypothesis. It does not invalidate any earlier step.
        let compatible = |id: Id| {
            expected
                .keys()
                .chain(kept.keys())
                .all(|other| !self.active[&id].is_disjoint(&self.active[other]))
        };
        let mut trial = Trial {
            steps: vec![kept.clone()],
            paths: BTreeMap::new(),
            unsupported: BTreeSet::new(),
            blocked: BTreeSet::new(),
        };
        // No use of the size of the gap to rank, truncate or select hypotheses.
        if fb.missing == 0 {
            trial.steps.resize(4, trial.steps[0].clone());
            return trial;
        }
        for (&id, &pos) in &log.bypass {
            if !expected.contains_key(&id) || !compatible(id) {
                trial.unsupported.insert(id);
                continue;
            }
            let path = Path::Direct(id);
            if !off.blocks(&path) {
                trial.propose(s, t, fb, id, pos, path);
            }
        }
        trial.commit();
        for (skip, tok) in t.iter().enumerate() {
            for (id, pos) in subquery(s, t, skip) {
                if trial.current().contains_key(&id) {
                    continue;
                }
                if !compatible(id) {
                    trial.unsupported.insert(id);
                    continue;
                }
                let path = if let Some(anchor) = self.supported(tok, id) {
                    Path::Window(skip, anchor)
                } else if let Some(&source) = expected.get(&id) {
                    Path::Joint(skip, source)
                } else {
                    trial.unsupported.insert(id);
                    continue;
                };
                if !off.blocks(&path) {
                    trial.propose(s, t, fb, id, pos, path);
                }
            }
        }
        trial.commit();
        // A validated dependency can reopen an unused pointer readout.
        // The learned 3D binder may now inspect every original occurrence,
        // including positions no other readout had selected.
        let roots: Vec<_> = trial.current().keys().copied().collect();
        for from in roots {
            let path = Path::Related(from);
            if off.blocks(&path) {
                continue;
            }
            for &id in self.active.keys() {
                if trial.current().contains_key(&id) || !self.implies(from, id) || !compatible(id) {
                    continue;
                }
                let all = (0..t.len())
                    .filter(|&i| !fb.wrong.contains(&render(s, t, id, i)))
                    .collect();
                let layer = &s.encoder.frozen[id.0];
                if let Some(pos) = layer
                    .binding
                    .as_ref()
                    .and_then(|b| b.locate(t, &field(s, id).kind, &all))
                {
                    trial.propose(s, t, fb, id, pos, path.clone());
                }
            }
        }
        trial.commit();
        trial
    }
}

fn describe(s: &Student, id: Id) -> String {
    field(s, id).kind.render("□")
}
fn list(s: &Student, ids: impl IntoIterator<Item = Id>) -> String {
    ids.into_iter()
        .map(|id| describe(s, id))
        .collect::<Vec<_>>()
        .join("、")
}

fn diagnose(
    s: &Student,
    search: &Search,
    t: &[Token],
    log: &Trace,
    fb: &Critique,
    trial: &Trial,
    verbose: bool,
) -> (usize, usize) {
    let final_out = answer(s, t, trial.current());
    let paths: BTreeSet<_> = trial.paths.values().flatten().collect();
    let mut effect = 0;
    if verbose {
        println!(
            "  原答 {:?} 否定 {:?} 漏答 {}",
            answer(s, t, &log.fired),
            fb.wrong,
            fb.missing
        );
        println!(
            "  未调 {}，已调未出 {}",
            list(
                s,
                search
                    .active
                    .keys()
                    .copied()
                    .filter(|id| !log.asked.contains(id))
            ),
            list(
                s,
                log.asked
                    .iter()
                    .copied()
                    .filter(|id| !log.fired.contains_key(id))
            )
        );
        println!(
            "  扩查 {:?} 局部 {:?} 关联 {:?}",
            answer(s, t, &trial.steps[1]),
            answer(s, t, &trial.steps[2]),
            final_out
        );
        println!(
            "  局部有预测但无稳定依据 {}，重复错句被拒 {}",
            list(
                s,
                trial
                    .unsupported
                    .iter()
                    .copied()
                    .filter(|id| !trial.current().contains_key(id))
            ),
            list(s, trial.blocked.iter().copied())
        );
    }
    for &path in &paths {
        let off = search.explore(s, t, log, fb, Disable::Single(path));
        let changed = answer(s, t, off.current()) != final_out;
        effect += usize::from(changed);
        if verbose {
            let label = match path {
                Path::Related(id) => format!("关联 {}", describe(s, *id)),
                Path::Direct(id) => format!("扩查 {}", describe(s, *id)),
                Path::Window(i, a) => format!("局部 {}@{} {:?}", t[*i].text, i, a),
                Path::Joint(i, id) => format!("联查 {}@{} 经 {}", t[*i].text, i, describe(s, *id)),
            };
            println!("  {label} 单独撤掉后改变 {changed}");
        }
    }
    {
        let rooms: BTreeSet<_> = t
            .iter()
            .flat_map(|tok| tok.prior.iter().map(|x| x.0))
            .collect();
        let mut changed = Vec::new();
        let mut all_changed = false;
        for room in rooms.iter().copied().map(Some).chain([None]) {
            let mut bare = t.to_vec();
            for token in &mut bare {
                token.prior.retain(|x| room.is_some_and(|r| x.0 != r));
                token.inferred.retain(|x| room.is_some_and(|r| x.0 != r));
            }
            // Keep the original feedback fixed. No fresh teacher calls.
            let new_log = trace(s, bare.clone(), true);
            let off = search.explore(s, &bare, &new_log, fb, Disable::None);
            let alternative = answer(s, &bare, off.current());
            if alternative != final_out {
                println!("  旧房干预 {room:?} 前 {final_out:?} 后 {alternative:?}");
                if let Some(r) = room {
                    changed.push(r);
                } else {
                    all_changed = true;
                }
            }
        }
        println!("  输入旧房 {rooms:?} 单房撤掉改变结果 {changed:?} 全撤改变 {all_changed}");
    }
    (paths.len(), effect)
}

fn evaluate(s: &Student, search: &Search, seed: u64) {
    let mut exact = [0usize; 6];
    let mut controls = [0usize; 3];
    let mut raw_hits = 0;
    let mut raw_count = 0;
    let mut recovered = [0usize; 3];
    let prompt = Critique {
        missing: 1,
        ..Default::default()
    };
    // Control: what happens if we request a review on every regular
    // event, without inspecting its answer or giving any negative marks?
    let mut regular = [0usize; 2];
    for story in stories(HOLDOUT) {
        let t = s.encoder.surface(story.event, false);
        let log = trace(s, t.clone(), true);
        let probe = search.explore(s, &t, &log, &prompt, Disable::None);
        let expected: Answer = story.rest.iter().map(|v| v.to_string()).collect();
        regular[0] += usize::from(answer(s, &t, &log.fired) == expected);
        regular[1] += usize::from(answer(s, &t, probe.current()) == expected);
    }
    println!("seed {seed} 常规原答和无批改探索 {regular:?}");
    for (i, story) in stories(COMPOSITION).iter().enumerate() {
        let t = s.encoder.surface(story.event, false);
        let log = trace(s, t.clone(), i >= 2);
        let initial = answer(s, &t, &log.fired);
        let expected: Answer = story.rest.iter().map(|x| x.to_string()).collect();
        // Two previously solved questions are protected, untouched controls.
        if i < 2 {
            println!("seed {seed} 题{} 原样 {}", i + 1, initial == expected);
            continue;
        }
        let feedback = mark(&initial, &expected);
        let trial = search.explore(s, &t, &log, &feedback, Disable::None);
        let raw = answer(s, &t, &log.bypass);
        raw_count += raw.len();
        raw_hits += raw.intersection(&expected).count();
        for (&id, &at) in trial.current() {
            if !expected.contains(&render(s, &t, id, at)) || trial.steps[0].contains_key(&id) {
                continue;
            }
            let group = if log.fired.contains_key(&id) {
                2
            } else if log.asked.contains(&id) {
                1
            } else {
                0
            };
            recovered[group] += 1;
        }
        for (j, off) in [Disable::Local, Disable::Binding, Disable::Joint]
            .into_iter()
            .enumerate()
        {
            let without = search.explore(s, &t, &log, &feedback, off);
            controls[j] += usize::from(answer(s, &t, without.current()) == expected);
        }
        // Same exploration trigger, without negative feedback. No missing
        // target names, positions or scores are available in either run.
        let blind = search.explore(s, &t, &log, &prompt, Disable::None);
        let mut results = vec![initial, answer(s, &t, blind.current())];
        results.extend(trial.steps.iter().map(|f| answer(s, &t, f)));
        let hits = results
            .iter()
            .map(|out| out.intersection(&expected).count())
            .collect::<Vec<_>>();
        let extras = results
            .iter()
            .map(|out| out.difference(&expected).count())
            .collect::<Vec<_>>();
        for (j, out) in results.iter().enumerate() {
            exact[j] += usize::from(*out == expected);
        }
        let (paths, effect) = diagnose(s, search, &t, &log, &feedback, &trial, seed == 31);
        if extras[5] > 0 {
            println!(
                "  探索后多报 {:?}",
                results[5].difference(&expected).collect::<Vec<_>>()
            );
        }
        println!("seed {seed} 题{} {} 命中 {hits:?} 多报 {extras:?} 已调 {} 出答 {} 扩查触发 {} 路径 {paths} 改变 {effect}",i+1,story.event,log.asked.len(),log.fired.len(),log.bypass.len());
    }
    println!("seed {seed} 四题整题 {exact:?}");
    println!("seed {seed} 撤局部、撤关联、撤联查 {controls:?} 未调直接补查正确 {raw_hits}/{raw_count} 追回来源 {recovered:?}");
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let seeds = match args {
        [] => vec![31, 57, 101, 2048, 20261213],
        [s] => vec![s.parse::<u64>()?],
        _ => return Err("usage: test-event-attention --recursive --teacher [seed]".into()),
    };
    for seed in seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        let mut s = Student::new(&memory, &brain, seed, true)?;
        let epochs = (9600 / stories(STORIES).len().max(1)).max(3);
        for _ in 0..3 {
            s.advance(0..epochs, epochs);
        }
        let search = Search::fit(&s)?;
        evaluate(&s, &search, seed);
        snapshot.verify(&memory)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teacher_cannot_name_a_missing_clause() {
        let submitted = Answer::from(["a".to_string(), "b".to_string()]);
        let first = mark(
            &submitted,
            &Answer::from(["b".to_string(), "x".to_string()]),
        );
        let second = mark(
            &submitted,
            &Answer::from(["b".to_string(), "y".to_string()]),
        );
        assert_eq!(first.missing, 1);
        assert_eq!(first.wrong, Answer::from(["a".to_string()]));
        assert_eq!(first.wrong, second.wrong);
        assert_eq!(first.missing, second.missing);
    }

    #[test]
    fn exploration_is_local_and_respects_one_shot_feedback() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut s = Student::new(&memory, &brain, 31, true).unwrap();
        s.advance(0..100, 100);
        let search = Search::fit(&s).unwrap();
        let mut added = false;
        for sample in stories(COMPOSITION) {
            let t = s.encoder.surface(sample.event, false);
            let before = s.answer(sample.event, Relay::Both, false);
            let log = trace(&s, t.clone(), true);
            assert_eq!(before, answer(&s, &t, &log.fired));
            assert!(log.fired.keys().all(|id| log.asked.contains(id)));
            assert!(log.bypass.keys().all(|id| !log.asked.contains(id)));
            let expected: Answer = sample.rest.iter().map(|v| v.to_string()).collect();
            let mut fb = mark(&before, &expected);
            let trial = search.explore(&s, &t, &log, &fb, Disable::None);
            let out = answer(&s, &t, trial.current());
            assert!(out.is_disjoint(&fb.wrong));
            assert!(before
                .intersection(&expected)
                .all(|item| out.contains(item)));
            if fb.missing > 0 {
                fb.missing += 7;
                assert_eq!(
                    trial.steps,
                    search.explore(&s, &t, &log, &fb, Disable::None).steps
                );
            } else {
                assert_eq!(out, before);
            }
            added |= trial.current().len() > trial.steps[0].len();
            for (&id, &at) in trial.current() {
                assert!(at < t.len());
                assert!(log.fired.get(&id) == Some(&at) || trial.paths.contains_key(&(id, at)));
            }
            assert_eq!(before, s.answer(sample.event, Relay::Both, false));
        }
        assert!(added);
    }
}
