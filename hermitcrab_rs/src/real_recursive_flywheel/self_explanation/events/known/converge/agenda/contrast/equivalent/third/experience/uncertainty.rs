//! A hypothesis may select what to look up. Only literal event texts
//! can populate the evidence index. Neither a predicted position, a
//! teacher bit nor the output of an intervention is an observation.
use super::*;
mod ask;
mod tutor;
pub(crate) use tutor::{Classroom, Tutor};

#[derive(Debug, Clone)]
struct Observation {
    prompt: String,
    line: usize,
    check: bool,
    words: Vec<String>,
    consequences: Answer,
    // Bound positions are extracted by literal equality with the source
    // continuation, not by asking the frozen model for a prediction.
    bindings: Output,
    copied: Group,
}

struct Corpus {
    events: Vec<Observation>,
    postings: BTreeMap<String, Group>,
    copied_vocab: BTreeSet<String>,
}

impl Corpus {
    fn read(lower: &Lower, rows: &[Example], split: usize) -> Self {
        Self::from_examples(lower, rows, split, &stories(STORIES))
    }
    fn from_examples(lower: &Lower, rows: &[Example], split: usize, raw: &[Story]) -> Self {
        let discovery: BTreeSet<_> = rows[..split].iter().map(|r| r.event).collect();
        let mut events = Vec::new();
        let mut seen = BTreeSet::new();
        for (i, s) in raw.iter().enumerate() {
            if !seen.insert(s.event) {
                continue;
            }
            let words: Vec<_> = lower
                .encoder
                .surface(s.event, false)
                .into_iter()
                .map(|t| t.text)
                .collect();
            let consequences: Answer = s.rest.iter().copied().map(str::to_owned).collect();
            let mut bindings = Output::new();
            let mut copied = Group::new();
            for (d, f) in lower.fields.iter().enumerate() {
                if open(lower, d) {
                    let mut matches = words
                        .iter()
                        .enumerate()
                        .filter(|(_, w)| consequences.contains(&f.kind.render(w)));
                    if let Some((at, _)) = matches.next() {
                        if matches.next().is_none() {
                            bindings.insert(d, at);
                            copied.insert(at);
                        }
                    }
                } else if consequences.contains(&f.kind.render("")) {
                    bindings.insert(d, 0);
                }
            }
            events.push(Observation {
                prompt: s.event.to_owned(),
                line: i + 1,
                check: !discovery.contains(s.event),
                words,
                consequences,
                bindings,
                copied,
            });
        }
        Self::index(events)
    }

    fn index(events: Vec<Observation>) -> Self {
        let mut postings = BTreeMap::<String, Group>::new();
        for (i, o) in events.iter().enumerate() {
            for w in &o.words {
                postings.entry(w.clone()).or_default().insert(i);
            }
        }
        let copied_vocab = events
            .iter()
            .flat_map(|o| o.copied.iter().map(|&i| o.words[i].clone()))
            .collect();
        Self {
            events,
            postings,
            copied_vocab,
        }
    }
}

// None asks about the presence of a whole clause. Signed offsets are
// relative to a proposed object and never contain the object's identity.
type Cue = (String, Option<isize>);
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Evidence {
    support: [Group; 2],
    contrary: [Group; 2],
}
impl Evidence {
    fn record(&mut self, obs: &Observation, yes: bool) {
        let bucket = if yes {
            &mut self.support
        } else {
            &mut self.contrary
        };
        bucket[usize::from(obs.check)].insert(obs.line);
    }
    fn passes_fit(&self) -> bool {
        self.support[0].len() >= 2 && self.contrary[0].is_empty()
    }
    fn verified(&self) -> bool {
        self.passes_fit() && !self.support[1].is_empty() && self.contrary[1].is_empty()
    }
    fn conflicts(&self) -> bool {
        self.contrary.iter().any(|g| !g.is_empty())
    }
}

impl Corpus {
    fn find(&self, lower: &Lower, d: usize, cues: &[Cue], check: bool, ev: &mut Evidence) {
        let Some(set) = cues
            .iter()
            .filter_map(|c| self.postings.get(&c.0))
            .min_by_key(|g| g.len())
        else {
            return;
        };
        for &i in set {
            let obs = &self.events[i];
            if obs.check != check {
                continue;
            }
            let mut matched = false;
            let mut yes = true;
            for (p, w) in obs.words.iter().enumerate() {
                if !open(lower, d) && p != 0 {
                    break;
                }
                let applies = cues.iter().all(|(key, offset)| match offset {
                    None => obs.words.contains(key),
                    Some(k) => p.checked_add_signed(*k).and_then(|j| obs.words.get(j)) == Some(key),
                });
                if !applies {
                    continue;
                }
                matched = true;
                // If duplicate surfaces make the pointer ambiguous, the
                // original text cannot certify that occurrence.
                yes &= obs.bindings.get(&d) == Some(&p)
                    && obs.consequences.contains(&lower.fields[d].kind.render(w));
            }
            if matched {
                ev.record(obs, yes);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Inquiry {
    first: Vec<Cue>,
    initial: Evidence,
    selected: Vec<Cue>,
    evidence: Evidence,
    queries: usize,
}

// Resolve conflicts by looking for an additional condition. Select on
// discovery data alone. Check data can veto but cannot choose a condition.
fn investigate(
    corpus: &Corpus,
    lower: &Lower,
    model: &Verifier,
    words: &[String],
    d: usize,
    at: usize,
) -> Inquiry {
    let span = open(lower, d);
    let mut seen = BTreeSet::new();
    let mut cues: Vec<Cue> = words
        .iter()
        .enumerate()
        .filter(|(i, w)| (!span || *i != at) && corpus.postings.contains_key(*w))
        .map(|(i, w)| (w.clone(), span.then_some(i as isize - at as isize)))
        .filter(|cue| seen.insert(cue.clone()))
        .collect();
    let salience = |c: &Cue| {
        if let Some(z) = c.1 {
            model.margin(
                d,
                &[Edge {
                    key: (c.0.clone(), z),
                    left: true,
                }],
            )
        } else {
            0.
        }
    };
    cues.sort_by(|a, b| salience(b).total_cmp(&salience(a)));
    let mut selected = Vec::new();
    let mut evidence = Evidence::default();
    let mut queries = 0;
    let mut first = vec![];
    let mut initial = Evidence::default();
    let mut disputed = Vec::new();
    for (i, c) in cues.iter().enumerate() {
        let mut ev = Evidence::default();
        corpus.find(lower, d, std::slice::from_ref(c), false, &mut ev);
        queries += 1;
        if i == 0 {
            first = vec![c.clone()];
            initial = ev.clone();
        }
        if ev.conflicts() && ev.support[0].len() >= 2 {
            disputed.push(i);
        }
        if ev.passes_fit() || ev.support[0].len() > evidence.support[0].len() || selected.is_empty()
        {
            selected = vec![c.clone()];
            evidence = ev;
        }
        if evidence.passes_fit() {
            break;
        }
    }
    if !evidence.passes_fit() {
        'search: for (n, &i) in disputed.iter().enumerate() {
            for &j in &disputed[..n] {
                let pair = vec![cues[j].clone(), cues[i].clone()];
                let mut ev = Evidence::default();
                corpus.find(lower, d, &pair, false, &mut ev);
                queries += 1;
                if ev.passes_fit() {
                    selected = pair;
                    evidence = ev;
                    break 'search;
                }
            }
        }
    }
    corpus.find(lower, d, &selected, true, &mut evidence);
    if selected == first {
        initial = evidence.clone();
    } else {
        corpus.find(lower, d, &first, true, &mut initial);
    }
    Inquiry {
        first,
        initial,
        selected,
        evidence,
        queries,
    }
}

// Minimal contrasts in the original stories. Blank only the variable
// positions literally copied into their continuations. Unlike a synthetic
// substitution, each branch has its own observed consequent and source.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Gap {
    slot: usize,
    variants: BTreeMap<String, Group>,
    varying: Group,
    invariant: Output,
}
impl Corpus {
    fn gaps(&self, words: &[String]) -> Vec<Gap> {
        let mut gaps = Vec::new();
        for (slot, word) in words.iter().enumerate() {
            if self.postings.contains_key(word) {
                continue;
            }
            let mut contexts = BTreeMap::<Vec<Option<&str>>, Vec<&Observation>>::new();
            for obs in &self.events {
                if obs.words.len() != words.len() || obs.copied.contains(&slot) {
                    continue;
                }
                let mut overlap = false;
                let mut key = vec![];
                for (j, w) in obs.words.iter().enumerate() {
                    // A known token never copied by any observed continuation
                    // cannot be silently hidden in a variable position.
                    if obs.copied.contains(&j)
                        && self.postings.contains_key(&words[j])
                        && !self.copied_vocab.contains(&words[j])
                    {
                        break;
                    }
                    if j == slot || obs.copied.contains(&j) {
                        key.push(None);
                        continue;
                    }
                    if self.postings.contains_key(&words[j]) && words[j] != *w {
                        break;
                    }
                    overlap |= words[j] == *w;
                    key.push(Some(w.as_str()));
                }
                if key.len() == words.len() && overlap {
                    contexts.entry(key).or_default().push(obs);
                }
            }
            let mut variants = BTreeMap::<String, Group>::new();
            let mut varying = Group::new();
            let mut common = None::<Output>;
            for cases in contexts.values() {
                for (i, a) in cases.iter().enumerate() {
                    for b in &cases[..i] {
                        if a.words[slot] == b.words[slot] || a.bindings == b.bindings {
                            continue;
                        }
                        for o in [*a, *b] {
                            variants
                                .entry(o.words[slot].clone())
                                .or_default()
                                .insert(o.line);
                            common
                                .get_or_insert_with(|| o.bindings.clone())
                                .retain(|d, p| o.bindings.get(d) == Some(p));
                        }
                        for d in a.bindings.keys().chain(b.bindings.keys()) {
                            if a.bindings.get(d) != b.bindings.get(d) {
                                varying.insert(*d);
                            }
                        }
                    }
                }
            }
            if !variants.is_empty() {
                gaps.push(Gap {
                    slot,
                    variants,
                    varying,
                    invariant: common.unwrap_or_default(),
                });
            }
        }
        gaps
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum State {
    Supported,
    MissingCondition,
    Conflict,
    Sparse,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Review {
    gaps: Vec<Gap>,
    claims: BTreeMap<usize, (State, Inquiry)>,
    confirmed: Output,
}
impl Review {
    fn search(corpus: &Corpus, lower: &Lower, model: &Verifier, t: &Trace, out: &Output) -> Self {
        Self::finish(
            corpus,
            lower,
            model,
            t,
            out,
            corpus.gaps(&t.words),
            BTreeMap::new(),
        )
    }
    fn finish(
        corpus: &Corpus,
        lower: &Lower,
        model: &Verifier,
        t: &Trace,
        out: &Output,
        gaps: Vec<Gap>,
        mut checked: BTreeMap<(usize, usize), Inquiry>,
    ) -> Self {
        let mut claims = BTreeMap::new();
        let mut confirmed = Output::new();
        for (&d, &at) in out {
            let investigation = checked
                .remove(&(d, at))
                .unwrap_or_else(|| investigate(corpus, lower, model, &t.words, d, at));
            let state = if gaps.iter().any(|g| g.varying.contains(&d)) {
                State::MissingCondition
            } else if investigation.evidence.verified() {
                confirmed.insert(d, at);
                State::Supported
            } else if investigation.evidence.conflicts() {
                State::Conflict
            } else {
                State::Sparse
            };
            claims.insert(d, (state, investigation));
        }
        Self {
            gaps,
            claims,
            confirmed,
        }
    }
    // Revisit the same claims, retaining the original source sets. Even
    // deliberate repetition must not create an independent observation.
    fn revisit(&mut self, corpus: &Corpus, lower: &Lower) {
        for (&d, (_, q)) in &mut self.claims {
            for check in [false, true] {
                corpus.find(lower, d, &q.selected, check, &mut q.evidence);
            }
        }
    }
}

pub(super) fn run(
    lab: &Lab,
    base: &Event,
    model: &Verifier,
    rows: &[Example],
    exam: &[(Trace, Answer)],
    control: &[(Trace, Answer)],
    seed: u64,
    mode: Mode,
) {
    let asking = matches!(mode, Mode::Ask | Mode::Cycle);
    let corpus = Corpus::read(lab.lower, rows, lab.split);
    println!(
        "seed {seed} 原文核查 发现 {} 复核 {}",
        lab.split,
        corpus.events.len() - lab.split
    );
    let mut past = Vec::new();
    let mut retest = Vec::new();
    let mut raw = Score::default();
    let mut gated = Score::default();
    let mut counts = [0usize; 4];
    let mut search = [0usize; 4];
    let mut gaps = 0;
    let mut veto = 0;
    let mut repeats = 0;
    let mut inbox = ask::Teacher::default();
    for (index, (t, gold)) in exam.iter().enumerate() {
        let lessons = other_lessons(&past, t);
        let prior = t.draft.answers();
        let out = lab
            .apply(base, t, &lessons, Recall::Both, false)
            .unwrap_or_else(|| prior.clone());
        let review = Review::search(&corpus, lab.lower, model, t, &out);
        let confirmed = &review.confirmed;
        let mut replay = review.clone();
        for _ in 0..10 {
            replay.revisit(&corpus, lab.lower);
            assert_eq!(replay, review);
            repeats += review.claims.len();
        }
        println!(
            "  核查题{} {} 提议 {} 支持 {} 未确认 {}",
            index + 1,
            t.words.concat(),
            out.len(),
            confirmed.len(),
            out.len() - confirmed.len()
        );
        gaps += review.gaps.len();
        for gap in &review.gaps {
            let term = &t.words[gap.slot];
            let other = LESSONS.lines().filter(|l| l.contains(term)).count();
            println!(
                "    待查 {term}@{} 原事件 0 其他文本提及 {other} 对照 {:?} 变化 {:?} 共有 {:?}",
                gap.slot,
                gap.variants,
                gap.varying
                    .iter()
                    .map(|&d| lab.lower.name(d))
                    .collect::<Vec<_>>(),
                gap.invariant
                    .keys()
                    .map(|&d| lab.lower.name(d))
                    .collect::<Vec<_>>()
            );
        }
        for (&d, (state, q)) in &review.claims {
            counts[*state as usize] += 1;
            search[0] += q.queries;
            search[1] += usize::from(q.first != q.selected);
            search[2] += usize::from(q.selected.len() > 1);
            search[3] += usize::from(!q.initial.verified() && *state == State::Supported);
            veto += usize::from(q.evidence.passes_fit() && !q.evidence.verified());
            println!(
                "    {} {:?} 首查 {:?} 发现集支持{} 未复现{} 复核 {:?} 原文支持 {:?} 未复现 {:?}",
                rendered(lab.lower, &t.words, d, out[&d]),
                state,
                q.first,
                q.initial.support[0].len(),
                q.initial.contrary[0].len(),
                q.selected,
                q.evidence.support,
                q.evidence.contrary
            );
        }
        if asking {
            if mode == Mode::Cycle {
                retest.push((t.words.clone(), out.clone(), confirmed.clone()));
            }
            let question = ask::plan(&corpus, lab.lower, &t.words, &out, &review);
            inbox.receive(index + 1, lab.lower, &t.words, question, &corpus);
            assert_eq!(review, Review::search(&corpus, lab.lower, model, t, &out));
        }
        // No answer key or current feedback was accessible to search.
        raw.add(lab.lower, t, &out, gold, index);
        gated.add(lab.lower, t, confirmed, gold, index);
        let teacher = |a: &Output| mark(lab.lower, &t.words, a, gold);
        past.push(lab.study(base, t, teacher(&prior), teacher, false));
    }
    println!("seed {seed} 证据 原事件 {} 待查词位 {} 支持/缺条件/冲突/稀疏 {counts:?} 检索/改查/联合/新增支持 {search:?}",corpus.events.len(),gaps);
    println!("seed {seed} 对照 发现通过但复核不足 {veto} 重查 {repeats} 证据变化 0");
    raw.print(seed, "核查前");
    println!(
        "seed {seed} 仅支持项 整题 {} 后文 {} 多报 {} 暂存正确 {} 暂存错误 {}",
        gated.whole,
        gated.hits,
        gated.extra,
        raw.hits - gated.hits,
        raw.extra - gated.extra
    );
    println!("  仅支持项通过 {:?}", gated.passed);
    if asking {
        inbox.report(seed);
        if mode == Mode::Cycle {
            retest.extend(
                control
                    .iter()
                    .map(|(t, _)| (t.words.clone(), t.draft.answers(), Output::new())),
            );
        }
        let held = ask::masked_control(lab.lower, &corpus, seed, retest);
        if mode == Mode::Cycle {
            for (name, examples, start) in [("组合", exam, 0), ("常规", control, exam.len())] {
                let mut tally = [0usize; 6];
                for (i, (_, truth)) in examples.iter().enumerate() {
                    let scores = held[start + i].score(lab.lower, truth);
                    for (n, v) in tally.iter_mut().zip(scores) {
                        *n += v;
                    }
                }
                println!("seed {seed} 回放{name} 总数/参与/原对/新对/纠正/退步 {tally:?}");
            }
        }
    }
}

#[cfg(test)]
pub(super) fn check_transfer(
    lower: &Lower,
    rows: &[Example],
    model: &Verifier,
    source: &Trace,
    target: &Trace,
    guess: &Output,
) {
    let corpus = Corpus::read(lower, rows, model.split);
    assert_eq!(corpus.events.len(), rows.len());
    assert_eq!(
        corpus.events.iter().filter(|o| !o.check).count(),
        model.split
    );
    assert!(corpus
        .events
        .iter()
        .all(|o| o.words != source.words && o.words != target.words));
    let source_gaps = corpus.gaps(&source.words);
    assert_eq!(source_gaps.len(), 1);
    assert!(!source_gaps[0].invariant.is_empty());
    assert!(!source_gaps[0].varying.is_empty());
    // The parent test has already shown this transferred guess to be
    // correct. Neither submitting it nor repeating it can verify its cause.
    let empty = Review::search(&corpus, lower, model, target, &Output::new());
    let full = Review::search(&corpus, lower, model, target, guess);
    assert_eq!(empty.gaps.len(), 1);
    assert_eq!(empty.gaps, full.gaps);
    assert!(!full.claims.is_empty());
    assert!(full
        .claims
        .values()
        .all(|(s, _)| *s == State::MissingCondition));
    assert!(full.confirmed.is_empty());
    let without_guess = ask::plan(&corpus, lower, &target.words, &Output::new(), &empty);
    let with_guess = ask::plan(&corpus, lower, &target.words, guess, &full);
    assert_eq!(without_guess, with_guess);
    ask::check_request(&corpus, lower, &target.words, with_guess.unwrap());
    let no_need = Review {
        gaps: vec![],
        claims: BTreeMap::new(),
        confirmed: guess.clone(),
    };
    assert!(ask::plan(&corpus, lower, &target.words, guess, &no_need).is_none());
    let mut replay = full.clone();
    replay.revisit(&corpus, lower);
    assert_eq!(replay, full);
}

#[test]
fn repetition_cannot_replace_a_distinct_source_or_overrule_a_counterexample() {
    let obs = |line, check| Observation {
        prompt: String::new(),
        line,
        check,
        words: vec![],
        consequences: Answer::new(),
        bindings: Output::new(),
        copied: Group::new(),
    };
    let mut ev = Evidence::default();
    for _ in 0..100 {
        ev.record(&obs(1, false), true);
    }
    assert!(!ev.passes_fit());
    ev.record(&obs(2, false), true);
    assert!(ev.passes_fit());
    assert!(!ev.verified());
    ev.record(&obs(3, true), true);
    assert!(ev.verified());
    ev.record(&obs(4, true), false);
    ev.record(&obs(3, true), true);
    assert!(!ev.verified());
    assert!(ev.conflicts());
}
