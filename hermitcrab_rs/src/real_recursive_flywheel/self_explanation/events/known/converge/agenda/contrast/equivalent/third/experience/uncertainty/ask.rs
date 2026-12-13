//! Ask for a discriminating observation in a different example. The question
//! planner has no answer key and no way to add an observation to the corpus.
use super::*;

mod conflict;
pub(super) use conflict::cycle::Feedback;
#[cfg(test)]
mod recovery;

type Probe = (usize, usize); // continuation and input position
type Profiles = BTreeMap<Output, Group>; // distinct outcomes -> original lines

fn holds(p: &Output, (d, at): Probe) -> bool {
    p.get(&d) == Some(&at)
}

// Each distinct explanation gets one vote, regardless of how many times
// it occurred. A yes/no observation separates exactly yes * no pairs.
fn split(profiles: &Profiles, probe: Probe) -> usize {
    let yes = profiles.keys().filter(|p| holds(p, probe)).count();
    yes * (profiles.len() - yes)
}

fn probes(profiles: &Profiles) -> BTreeSet<Probe> {
    profiles
        .keys()
        .flat_map(|p| p.iter().map(|(&d, &at)| (d, at)))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Question {
    focus: Option<usize>,
    slots: Group,
    profiles: Profiles,
    probe: Probe,
}

impl Question {
    fn separation(&self) -> usize {
        split(&self.profiles, self.probe)
    }

    fn select(
        lower: &Lower,
        focus: Option<usize>,
        slots: Group,
        profiles: Profiles,
        eligible: &Group,
        fallback: Option<Probe>,
    ) -> Option<Self> {
        let probe = probes(&profiles)
            .into_iter()
            .filter(|&(d, at)| eligible.contains(&d) && (!open(lower, d) || slots.contains(&at)))
            .filter(|&p| split(&profiles, p) > 0)
            // Break equal splits by fewer variable bindings, then stable
            // surface order. Field IDs can change with the random seed.
            .min_by_key(|&(d, at)| {
                (
                    std::cmp::Reverse(split(&profiles, (d, at))),
                    open(lower, d),
                    lower.name(d),
                    at,
                )
            })
            .or(fallback)?;
        Some(Self {
            focus,
            slots,
            profiles,
            probe,
        })
    }

    fn pattern(&self, words: &[String]) -> Vec<String> {
        let mut pattern = words.to_vec();
        for (i, &at) in self.slots.iter().enumerate() {
            pattern[at] = match i {
                0..=25 => ((b'A' + i as u8) as char).to_string(),
                _ => format!("[{}]", i + 1),
            };
        }
        pattern
    }

    pub(super) fn text(&self, lower: &Lower, words: &[String]) -> String {
        let pattern = self.pattern(words);
        let term = self
            .focus
            .map(|j| format!("含「{}」的", words[j]))
            .unwrap_or_default();
        let (d, at) = self.probe;
        let observation = rendered(lower, &pattern, d, at);
        format!(
            "老师，能给我另一个{term}例子，沿用「{}」的句式，让我看出「{observation}」是否成立吗？",
            pattern.concat()
        )
    }

    // A single survivor is still a conjecture. Ask for another positive
    // prediction of that profile, favouring consequences absent from the
    // discarded alternatives. This never reads the teacher's story.
    fn follow_up(&self, lower: &Lower, remaining: &[&Output]) -> Option<Probe> {
        let [last] = remaining else { return None };
        last.iter()
            .map(|(&d, &at)| (d, at))
            .filter(|&p| p != self.probe && (!open(lower, p.0) || self.slots.contains(&p.1)))
            .min_by_key(|&(d, at)| {
                (
                    std::cmp::Reverse(split(&self.profiles, (d, at))),
                    open(lower, d),
                    lower.name(d),
                    at,
                )
            })
    }

    // Only the input is consulted when looking for another matching story.
    fn matches(&self, words: &[String], other: &[String]) -> bool {
        words.len() == other.len()
            && words != other
            && words
                .iter()
                .zip(other)
                .enumerate()
                .all(|(j, (a, b))| self.slots.contains(&j) || a == b)
    }
}

// A request may leave one more position free if each outcome has
// witnesses for that substitution and none of the corresponding pairs
// changes the outcome. Never turn the unknown itself into a wildcard.
fn broaden(q: &mut Question, corpus: &Corpus, words: &[String]) {
    let Some(focus) = q.focus else { return };
    let mut best = None;
    for j in 0..words.len() {
        if j == focus || q.slots.contains(&j) {
            continue;
        }
        let mut witnessed = BTreeSet::new();
        let mut variants = BTreeSet::new();
        let mut veto = false;
        for first in corpus
            .events
            .iter()
            .filter(|o| q.profiles.values().any(|g| g.contains(&o.line)))
        {
            for other in &corpus.events {
                if other.copied != first.copied
                    || other.words.len() != first.words.len()
                    || other.words[j] == first.words[j]
                {
                    continue;
                }
                if first
                    .words
                    .iter()
                    .zip(&other.words)
                    .enumerate()
                    .any(|(k, (a, b))| k != j && !q.slots.contains(&k) && a != b)
                {
                    continue;
                }
                if first.bindings != other.bindings {
                    veto = true;
                    break;
                }
                witnessed.insert(&first.bindings);
                variants.insert(&first.words[j]);
                variants.insert(&other.words[j]);
            }
            if veto {
                break;
            }
        }
        if !veto && witnessed.len() == q.profiles.len() {
            best = best.max(Some((variants.len(), j)));
        }
    }
    if let Some((_, j)) = best {
        q.slots.insert(j);
    }
}

fn from_gap(corpus: &Corpus, lower: &Lower, gap: &Gap) -> Option<Question> {
    let mut profiles = Profiles::new();
    let mut slots = None::<Group>;
    let lines: Group = gap.variants.values().flatten().copied().collect();
    for o in corpus.events.iter().filter(|o| lines.contains(&o.line)) {
        slots
            .get_or_insert_with(|| o.copied.clone())
            .retain(|j| o.copied.contains(j));
        profiles
            .entry(o.bindings.clone())
            .or_default()
            .insert(o.line);
    }
    Question::select(lower, Some(gap.slot), slots?, profiles, &gap.varying, None)
}

// Recover the alternatives from the actual stories that disagreed with
// the selected condition. Align by the cue, never by a guessed answer.
fn from_claim(
    corpus: &Corpus,
    lower: &Lower,
    words: &[String],
    out: &Output,
    d: usize,
    inquiry: &Inquiry,
) -> Option<Question> {
    let at = out[&d];
    let slots: Group = out
        .iter()
        .filter_map(|(&field, &p)| open(lower, field).then_some(p))
        .collect();
    let ev = &inquiry.evidence;
    let lines: Group = ev
        .support
        .iter()
        .chain(&ev.contrary)
        .flatten()
        .copied()
        .collect();
    let mut profiles = Profiles::new();
    for o in corpus.events.iter().filter(|o| lines.contains(&o.line)) {
        let mut p = Output::new();
        if let Some(&bound) = o.bindings.get(&d) {
            let pos = if open(lower, d) {
                let mut anchors = (0..o.words.len()).filter(|&j| {
                    inquiry.selected.iter().all(|(w, k)| {
                        k.is_some_and(|delta| {
                            j.checked_add_signed(delta).and_then(|x| o.words.get(x)) == Some(w)
                        })
                    })
                });
                let Some(anchor) = anchors.next() else {
                    continue;
                };
                if anchors.next().is_some() {
                    continue;
                }
                let Some(x) = at.checked_add_signed(bound as isize - anchor as isize) else {
                    continue;
                };
                if !slots.contains(&x) || x >= words.len() {
                    continue;
                }
                x
            } else {
                0
            };
            p.insert(d, pos);
        }
        profiles.entry(p).or_default().insert(o.line);
    }
    // No partition is possible with just one observed outcome. Request
    // replication explicitly, without inventing a second observation.
    Question::select(
        lower,
        None,
        slots,
        profiles,
        &Group::from([d]),
        Some((d, at)),
    )
}

pub(super) fn plan(
    corpus: &Corpus,
    lower: &Lower,
    words: &[String],
    out: &Output,
    review: &Review,
) -> Option<Question> {
    // One request per turn. A missing condition can affect even fields
    // that did not fire, so these contrasts do not depend on the draft.
    let best = |q: &Question| {
        let (d, at) = q.probe;
        (
            std::cmp::Reverse(q.separation()),
            open(lower, d),
            lower.name(d),
            at,
        )
    };
    let mut question = review
        .gaps
        .iter()
        .filter_map(|gap| from_gap(corpus, lower, gap))
        .min_by_key(best)
        .or_else(|| {
            review
                .claims
                .iter()
                .filter(|(_, (s, _))| *s != State::Supported)
                .filter_map(|(&d, (_, q))| from_claim(corpus, lower, words, out, d, q))
                .min_by_key(best)
        })?;
    broaden(&mut question, corpus, words);
    Some(question)
}

// The teacher can use only a different story unseen by the questioner.
// No matching story is different from a negative answer.
fn answer(q: &Question, words: &[String], read: &Group, pool: &Corpus) -> Option<(usize, bool)> {
    pool.events
        .iter()
        .find(|o| !read.contains(&o.line) && q.matches(words, &o.words))
        .map(|o| (o.line, holds(&o.bindings, q.probe)))
}

#[derive(Default)]
pub(super) struct Teacher {
    pending: Vec<(usize, String)>,
    splits: usize,
    skipped: usize,
}

impl Teacher {
    pub(super) fn receive(
        &mut self,
        i: usize,
        lower: &Lower,
        words: &[String],
        question: Option<Question>,
        read: &Corpus,
    ) {
        let Some(q) = question else {
            self.skipped += 1;
            println!("  师生题{i} {} 本轮不问", words.concat());
            return;
        };
        let text = q.text(lower, words);
        let gain = q.separation();
        let action = if gain > 0 { "区分" } else { "求复现" };
        self.splits += usize::from(gain > 0);
        let lines: Group = read.events.iter().map(|o| o.line).collect();
        // The six-question run has already read the whole permitted pool.
        assert!(answer(&q, words, &lines, read).is_none());
        println!(
            "  师生题{i} {} {action} 后文模式 {} 可分对数 {} 来源 {:?}",
            words.concat(),
            q.profiles.len(),
            gain,
            q.profiles.values().collect::<Vec<_>>()
        );
        println!("    学生 {text}");
        println!("    老师 没有未读的独立例子，保留问题。");
        self.pending.push((i, text));
    }
    pub(super) fn report(&self, seed: u64) {
        println!(
            "seed {seed} 提问 区分 {} 求复现 {} 不问 {} 待答 {}",
            self.splits,
            self.pending.len() - self.splits,
            self.skipped,
            self.pending.len()
        );
    }
}

// The input is a draft saved before the current teacher's verdict.
pub(super) struct Replay {
    words: Vec<String>,
    original: Output,
    protected: Output,
    options: BTreeSet<Output>,
    skipped: [usize; 4],
}
impl Replay {
    fn propose(&mut self, mut new: Output, common: &Group) {
        for &d in common {
            new.insert(d, self.original[&d]);
        }
        if self.protected.iter().all(|(d, at)| new.get(d) == Some(at)) {
            self.options.insert(new);
        } else {
            self.skipped[3] += 1;
        }
    }
    pub(super) fn picked(&self) -> &Output {
        match self.options.first() {
            Some(p) if self.options.len() == 1 => p,
            _ => &self.original,
        }
    }
    pub(super) fn score(&self, l: &Lower, truth: &Answer) -> [usize; 6] {
        let old = mark(l, &self.words, &self.original, truth).whole;
        let new = mark(l, &self.words, self.picked(), truth).whole;
        if !old {
            println!(
                "    回放错题 {} 候选 {} 跳过[缺共同项,域外项,未读出,受保护] {:?} 重答正确 {new}",
                self.words.concat(),
                self.options.len(),
                self.skipped
            );
        }
        [
            1,
            usize::from(!self.options.is_empty()),
            old as usize,
            new as usize,
            (!old && new) as usize,
            (old && !new) as usize,
        ]
    }
}
// Remove every occurrence of one surface from the question index.
// Only a different removed event can serve as a teacher example.
pub(super) fn masked_control(
    lower: &Lower,
    all: &Corpus,
    seed: u64,
    retest: Vec<(Vec<String>, Output, Output)>,
) -> Vec<Replay> {
    let cycle = !retest.is_empty();
    let rules = Rules::learn(lower, all, seed, cycle);
    retest
        .into_iter()
        .map(|(words, original, protected)| rules.replay(lower, words, original, protected))
        .collect()
}

pub(super) struct Rules(Vec<conflict::cycle::Rule>);
impl Rules {
    pub(super) fn replay(
        &self,
        lower: &Lower,
        words: Vec<String>,
        original: Output,
        protected: Output,
    ) -> Replay {
        let mut r = Replay {
            words,
            original,
            protected,
            options: BTreeSet::new(),
            skipped: [0; 4],
        };
        for rule in &self.0 {
            rule.apply(lower, &mut r);
        }
        r
    }
    pub(super) fn learn(lower: &Lower, all: &Corpus, seed: u64, cycle: bool) -> Self {
        let mut rules = Vec::new();
        let mut trials = 0;
        let mut asked = 0;
        let mut strict = 0;
        let mut answered = 0;
        let mut covered = 0;
        let mut kept = 0;
        let mut unique = 0;
        let mut random = 0.;
        let mut followups = 0;
        let mut rejected = 0;
        let mut false_rejections = 0;
        let mut conflicts = conflict::Report::default();
        for (word, ids) in &all.postings {
            if all.copied_vocab.contains(word) {
                continue;
            }
            let masked = Corpus::index(
                all.events
                    .iter()
                    .filter(|o| !o.words.contains(word))
                    .cloned()
                    .collect(),
            );
            let read: Group = masked.events.iter().map(|o| o.line).collect();
            let mut journal = conflict::cycle::Journal::default();
            for &id in ids {
                let target = &all.events[id];
                let words = &target.words;
                trials += 1;
                let Some(mut q) = masked
                    .gaps(words)
                    .iter()
                    .filter(|g| &words[g.slot] == word)
                    .filter_map(|g| from_gap(&masked, lower, g))
                    .max_by_key(Question::separation)
                else {
                    continue;
                };
                asked += 1;
                journal.exclude(target.line);
                strict += usize::from(answer(&q, words, &read, all).is_some());
                broaden(&mut q, &masked, words);
                let Some((line, bit)) = answer(&q, words, &read, all) else {
                    continue;
                };
                assert_ne!(target.line, line);
                assert!(!read.contains(&line));
                let survivors: Vec<_> = q
                    .profiles
                    .keys()
                    .filter(|p| holds(p, q.probe) == bit)
                    .collect();
                answered += 1;
                journal.exclude(line);
                // Ask about the same independent example. A second clause
                // is never counted as a second source of evidence.
                let follow = q.follow_up(lower, &survivors);
                let mut ruled_out = false;
                if let Some(probe) = follow {
                    let mut next = q.clone();
                    next.probe = probe;
                    let (source, yes) = answer(&next, words, &read, all).unwrap();
                    assert_eq!(line, source);
                    followups += 1;
                    ruled_out = !yes;
                    if ruled_out {
                        let attempt = conflict::reopen(
                            lower,
                            &masked,
                            words,
                            &q,
                            &[(q.probe, bit), (probe, yes)],
                            seed,
                            |check| {
                                let (source, reply) = answer(check, words, &read, all).unwrap();
                                assert_eq!(source, line);
                                reply
                            },
                            |submitted| {
                                let other = all.events.iter().find(|o| o.line == line).unwrap();
                                mark(lower, &other.words, submitted, &other.consequences).whole
                            },
                        );
                        conflicts.score(lower, &masked, target, &q, &attempt);
                        if cycle {
                            let other = all.events.iter().find(|o| o.line == line).unwrap();
                            journal.record(
                                line,
                                &other.words,
                                &q,
                                [(q.probe, bit), (probe, yes)],
                                attempt,
                            );
                        }
                    }
                }
                // Only now reveal the target continuation for scoring. The
                // observed profiles may not even contain the right explanation.
                let known = q.profiles.contains_key(&target.bindings);
                covered += usize::from(known);
                let correct = survivors.contains(&&target.bindings);
                kept += usize::from(correct);
                unique += usize::from(correct && survivors.len() == 1);
                rejected += usize::from(ruled_out && !correct);
                false_rejections += usize::from(ruled_out && correct);
                let choices = probes(&q.profiles);
                let other = all.events.iter().find(|o| o.line == line).unwrap();
                let wins = choices
                    .iter()
                    .filter(|&&p| {
                        let y = holds(&other.bindings, p);
                        known
                            && holds(&target.bindings, p) == y
                            && q.profiles.keys().filter(|x| holds(x, p) == y).count() == 1
                    })
                    .count();
                random += wins as f64 / choices.len() as f64;
                println!(
                    "  遮词抽查 目标行 {} 另例行 {} 模式 {} 剩余 {} 覆盖目标 {} 保留目标 {} 反馈 {bit} {}",
                    target.line,
                    other.line,
                    q.profiles.len(),
                    survivors.len(),
                    known,
                    correct,
                    q.text(lower, words)
                );
                if let Some((d, at)) = follow {
                    let text = rendered(lower, &q.pattern(words), d, at);
                    println!("    追问 老师，刚才那个例子的后文也支持「{text}」吗？ 反馈 {} 候选清空 {ruled_out}",!ruled_out);
                }
            }
            if cycle {
                journal.finish(lower, &masked, all, ids, seed, &mut rules);
            }
        }
        println!("seed {seed} 遮词 试次 {trials} 提问 {asked} 严格匹配 {strict} 有另例 {answered} 候选覆盖 {covered} 保留正确 {kept} 唯一且正确 {unique} 均匀选问期望 {random:.2}");
        println!(
            "seed {seed} 追问 同一另例 {followups} 排除错误 {rejected} 误排正确 {false_rejections}"
        );
        conflicts.print(seed);
        println!("seed {seed} 已验证分支门 {}", rules.len());
        Self(rules)
    }
}

#[cfg(test)]
pub(super) fn check_request(corpus: &Corpus, lower: &Lower, words: &[String], q: Question) {
    assert!(q.separation() > 0);
    let focus = q.focus.unwrap();
    assert!(!corpus.postings.contains_key(&words[focus]));
    assert!(q.text(lower, words).contains(&words[focus]));
    assert!(probes(&q.profiles)
        .iter()
        .all(|&p| split(&q.profiles, p) <= q.separation()));
    assert!(!q.matches(words, words));
    assert!(answer(&q, words, &Group::new(), corpus).is_none());
    assert_eq!(q.follow_up(lower, &[]), None);
    let many = q.profiles.keys().collect::<Vec<_>>();
    assert_eq!(q.follow_up(lower, &many), None);
    for profile in many {
        let next = q.follow_up(lower, &[profile]).unwrap();
        assert_ne!(q.probe, next);
        assert!(holds(profile, next));
    }
    // Removing the source contrasts must remove the question even if
    // the old transferred hypothesis is still available to the caller.
    let remaining = Corpus::index(
        corpus
            .events
            .iter()
            .filter(|o| !q.profiles.values().any(|g| g.contains(&o.line)))
            .cloned()
            .collect(),
    );
    assert!(!remaining.gaps(words).iter().any(|g| g.slot == focus));
}

#[test]
fn split_ignores_frequency_and_constant_outcomes() {
    let mut profiles = Profiles::new();
    for i in 0..4 {
        let mut p = Output::from([(0, 0), (1, i / 2)]);
        if i == 0 {
            p.insert(2, 0);
        }
        p.insert(3, i);
        profiles.insert(p, Group::from([i]));
    }
    assert_eq!(split(&profiles, (0, 0)), 0);
    assert_eq!(split(&profiles, (1, 0)), 4);
    assert_eq!(split(&profiles, (2, 0)), 3);
    profiles.values_mut().next().unwrap().extend(5..500);
    assert_eq!(split(&profiles, (1, 0)), 4);
}
