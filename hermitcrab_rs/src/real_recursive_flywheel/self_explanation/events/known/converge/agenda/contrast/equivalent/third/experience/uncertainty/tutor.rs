//! Frozen question-time reader. Review, inquiry and history use training
//! sources only. No request for an assessment can update the student's memory.
use super::*;

pub(crate) struct Tutor {
    credits: BTreeMap<(String, usize), String>,
    corpus: Corpus,
    models: [Verifier; 2],
    bank: Bank,
    history: Vec<Trace>,
    forms: BTreeMap<Shape, Vec<usize>>,
    ids: BTreeMap<usize, usize>,
    split: usize,
    corrections: Vec<Episode>,
    rules: ask::Rules,
    feedback: ask::Feedback,
    seed: u64,
}

struct Preflight<'a> {
    memory: &'a Shortcuts,
    corpus: &'a Corpus,
    words: &'a [String],
    gaps: &'a [Gap],
    checked: &'a mut BTreeMap<(usize, usize), Inquiry>,
}

fn trace(
    e: &Event,
    models: &[Verifier; 2],
    bank: &Bank,
    audit: bool,
    mut preflight: Option<Preflight<'_>>,
    reused: &mut Output,
    reopened: &mut usize,
) -> (Trace, usize, usize, usize) {
    let budget = capacity(e.lower, e.lex);
    let log = e.search(Path::new(), Policy::Explore, budget);
    let mut visited = 0;
    let mut dense = 0;
    let mut check = |pass: &Ledger| {
        visited += pass.order.len();
        if audit {
            let full = e.search(pass.blocked.clone(), Policy::Dense, budget);
            assert_eq!(pass.known, full.known, "sparse search changed a proof");
            dense += full.order.len();
        }
    };
    check(&log);
    let mut draft = Draft::default();
    let mut alternatives = 0;
    let words: Vec<_> = e.t.iter().map(|t| (t.text.clone(), t.raw)).collect();
    for (&d, a) in &log.known {
        // A shortcut can retire a redundant second search, never supply
        // the first claim or change which position the current input binds.
        if let Some(p) = preflight
            .as_mut()
            .filter(|p| p.memory.recognizes(d, a.at, e.lex.decoder.axes[d], &words))
        {
            let direct = !a.local && a.via.contains(&Cell::Field(d));
            let agrees = |t: &[Token]| e.lower.bind(d, t).is_none_or(|at| at == a.at);
            if direct
                && agrees(&e.t)
                && agrees(&e.anon)
                && log.conflicts == 0
                && !p.gaps.iter().any(|g| g.varying.contains(&d))
                && p.checked
                    .entry((d, a.at))
                    .or_insert_with(|| investigate(p.corpus, e.lower, &models[1], p.words, d, a.at))
                    .evidence
                    .verified()
            {
                reused.insert(d, a.at);
                draft.record(d, a, None, a.at, false);
                continue;
            }
            *reopened += 1;
        }
        let mut alternative = e.alternative(d, a, budget);
        check(&alternative);
        let other = alternative.known.remove(&d);
        let chosen = other.as_ref().and_then(|b| {
            alternatives += 1;
            if a.at == b.at {
                return Some(a.at);
            }
            let votes = models.each_ref().map(|m| {
                let proposal = m.propose(&e.t, d, a.at, b.at, true)?;
                m.certify(d, a.at.min(b.at), proposal)
            });
            agree(&votes).or_else(|| {
                votes
                    .iter()
                    .all(Result::is_err)
                    .then(|| bank.predict(&e.t, d, a.at, b.at))?
                    .map(|v| v.at)
            })
        });
        draft.record(d, a, other, chosen.unwrap_or(a.at), chosen.is_some());
    }
    (
        Trace::from_event(e, &log, &draft),
        alternatives,
        visited,
        dense,
    )
}

impl Tutor {
    // Replay the exact discovery slice used by descend, without writing
    // shortcuts or treating an absent continuation as teacher rejection.
    #[cfg(test)]
    pub(crate) fn inspect_conflicts(&self, lower: &Lower) {
        let mut groups = BTreeMap::new();
        let mut fields = BTreeSet::new();
        let mut prompts = 0;
        let mut total = 0;
        let mut both = 0;
        for t in &self.history[..self.split] {
            let out = t.draft.answers();
            let review = Review::search(&self.corpus, lower, &self.models[1], t, &out);
            let before = total;
            for (d, (state, inquiry)) in review.claims {
                if state != State::Conflict {
                    continue;
                }
                total += 1;
                fields.insert(d);
                let ev = inquiry.evidence;
                let yes: usize = ev.support.iter().map(Group::len).sum();
                let no: usize = ev.contrary.iter().map(Group::len).sum();
                assert!(no > 0);
                both += usize::from(yes > 0);
                let mut cues = inquiry.selected;
                cues.sort();
                let g = groups.entry((d, cues)).or_insert((0usize, yes, no));
                assert_eq!((g.1, g.2), (yes, no));
                g.0 += 1;
            }
            prompts += usize::from(total > before);
        }
        println!("分房核查 发现集问句 {} 涉及 {} 冲突读出 {total} 两侧均有记录 {both} 字段 {} 条件与字段去重 {}",
            self.split, prompts, fields.len(), groups.len());
        let mut cases: Vec<_> = groups.into_iter().collect();
        cases.sort_by_key(|(_, (n, yes, no))| std::cmp::Reverse((*n, *yes, *no)));
        for ((d, cues), (n, yes, no)) in cases.iter().take(5) {
            println!(
                "分房核查 条件 {cues:?} 读出 {:?} 重复 {n} 支持 {yes} 不符 {no}",
                lower.name(*d)
            );
        }
        self.corpus.inspect_contrasts(lower);
    }

    // Upper level only nominates conditions found on the discovery side.
    // A confirmed draft is still not a witness. Re-read the literal
    // discovery/check sources and require a separate, unassisted lower proof.
    fn transmit(
        lower: &Lower,
        lex: &Lexicon,
        credits: Option<&BTreeMap<(String, usize), String>>,
        sink: &mut Shortcuts,
        by_line: &BTreeMap<usize, &Observation>,
        d: usize,
        cues: Vec<Cue>,
        inquiry: &Inquiry,
        counts: &mut [usize; 4],
    ) {
        counts[0] += 1;
        let receiver = lex.decoder.axes[d];
        for (partition, lines) in inquiry.evidence.support.iter().enumerate() {
            for line in lines {
                let obs = by_line[line];
                // The surface may omit punctuation. Keep the original credit key.
                let prompt = obs.prompt.clone();
                let Some(&position) = obs.bindings.get(&d) else {
                    continue;
                };
                let raw = lower.encoder.surface(&prompt, false);
                let anon = lower.encoder.surface(&prompt, true);
                let Some(anchor) = raw.iter().find(|v| v.text == cues[0].0) else {
                    continue;
                };
                let source = match credits {
                    None => &prompt,
                    Some(accepted) => match accepted.get(&(prompt.clone(), d)) {
                        Some(sentence) => sentence,
                        None => continue,
                    },
                };
                counts[1] += 1;
                let present = lower.independent(&raw, false)[d] == Some(position);
                counts[2] += usize::from(present);
                let passed = present && lower.independent(&anon, true)[d] == Some(position);
                counts[3] += usize::from(passed);
                sink.observe(
                    d,
                    &cues,
                    anchor.raw,
                    receiver,
                    source,
                    partition == 1,
                    passed,
                );
            }
        }
    }
    pub(crate) fn descend(
        &mut self,
        lower: &Lower,
        lex: &Lexicon,
        credits: Option<&BTreeMap<(String, usize), String>>,
        sink: &mut Shortcuts,
    ) {
        let mut candidates = BTreeSet::new();
        let mut counts = [0; 4];
        let mut reviewed = [0; 4];
        let mut feedback = ask::Feedback::default();
        let by_line: BTreeMap<_, _> = self.corpus.events.iter().map(|o| (o.line, o)).collect();
        for t in &self.history[..self.split] {
            let out = t.draft.answers();
            let review = Review::search(&self.corpus, lower, &self.models[1], t, &out);
            for (&d, (state, inquiry)) in &review.claims {
                reviewed[match state {
                    State::Supported => 0,
                    State::Sparse => 1,
                    State::Conflict => {
                        feedback.record(d, inquiry);
                        2
                    }
                    State::MissingCondition => 3,
                }] += 1;
            }
            for &d in review.confirmed.keys() {
                let inquiry = &review.claims[&d].1;
                let mut cues = inquiry.selected.clone();
                cues.sort();
                if cues.is_empty() || !candidates.insert((d, cues.clone())) {
                    continue;
                }
                Self::transmit(
                    lower,
                    lex,
                    credits,
                    sink,
                    &by_line,
                    d,
                    cues,
                    inquiry,
                    &mut counts,
                );
            }
        }
        println!(
            "逐层反哺 发现集读出 通过 {} 稀疏 {} 冲突 {} 缺条件 {}",
            reviewed[0], reviewed[1], reviewed[2], reviewed[3]
        );
        feedback.learn(lower, &self.corpus, credits, self.seed);
        self.credits = credits.cloned().unwrap_or_default();
        self.feedback = feedback;
        println!(
            "逐层反哺 条件 {} 原文提交 {} 独立读出 {} 双视图 {} 海马体闭环 {}",
            counts[0],
            counts[1],
            counts[2],
            counts[3],
            sink.count()
        );
    }
    pub(crate) fn fit(
        lower: &Lower,
        lex: &Lexicon,
        probes: &Probes,
        rows: &[Example],
        raw: &[Story],
        seed: u64,
    ) -> Self {
        let models = [View::Order, View::Offset].map(|v| Verifier::fit(lower, rows, seed, v));
        let bank = Bank::fit(lower, rows, &models[1], seed, false);
        let corpus = Corpus::from_examples(lower, rows, models[1].split, raw);
        let base = Event::new(lower, lex, probes, rows[0].event);
        let mut history = vec![];
        let mut rejected = vec![];
        let mut split = 0;
        let sources: BTreeMap<_, _> = raw.iter().map(|s| (s.event, &s.rest)).collect();
        for (i, r) in rows.iter().enumerate() {
            let e = Event::new(lower, lex, probes, r.event);
            let (t, ..) = trace(&e, &models, &bank, false, None, &mut Output::new(), &mut 0);
            // Only literal training text may grade a submitted path.
            // Scope this exercise to outputs the frozen vocabulary can express.
            let expected: Answer = lower
                .fields
                .iter()
                .flat_map(|f| e.t.iter().map(|tok| f.kind.render(&tok.text)))
                .filter(|s| sources[r.event].contains(&s.as_str()))
                .collect();
            let marks = mark(lower, &t.words, &t.draft.answers(), &expected);
            if marks.whole {
                split += usize::from(i < models[1].split);
                history.push(t);
            } else {
                rejected.push((t, marks, expected));
            }
        }
        let mut lab = Lab::new(&base, &bank, rows, &history);
        lab.split = split;
        let corrections: Vec<_> = rejected
            .into_iter()
            .map(|(t, m, expected)| {
                lab.study(
                    &base,
                    &t,
                    m,
                    |out| mark(lower, &t.words, out, &expected),
                    false,
                )
            })
            .collect();
        println!(
            "seed {seed} 路径回放 通过 {} 初错 {} 修正经验 {}",
            history.len(),
            corrections.len(),
            corrections.iter().map(|e| e.lessons.len()).sum::<usize>()
        );
        let Lab { forms, ids, .. } = lab;
        let rules = ask::Rules::learn(lower, &corpus, seed, true);
        Self {
            rules,
            seed,
            credits: Default::default(),
            feedback: Default::default(),
            corpus,
            models,
            bank,
            history,
            forms,
            ids,
            split,
            corrections,
        }
    }
    pub(crate) fn read(
        &self,
        lower: &Lower,
        lex: &Lexicon,
        probes: &Probes,
        prompt: &str,
        audit: bool,
        memory: Option<&Shortcuts>,
        class: Option<&Classroom>,
    ) -> Reading {
        let corpus = class.map_or(&self.corpus, |c| &c.corpus);
        let e = Event::new(lower, lex, probes, prompt);
        let mut reused = Output::new();
        let mut reopened = 0;
        // Reuse the ordinary review. Evidence is a function of the input,
        // field and position, independent of the competing drafts.
        let words: Vec<_> = e.t.iter().map(|t| t.text.clone()).collect();
        let gaps = corpus.gaps(&words);
        let mut checked = BTreeMap::new();
        let (t, alternatives, visited, dense) = trace(
            &e,
            &self.models,
            &self.bank,
            audit,
            memory.map(|memory| Preflight {
                memory,
                corpus,
                words: &words,
                gaps: &gaps,
                checked: &mut checked,
            }),
            &mut reused,
            &mut reopened,
        );
        let mut out = t.draft.answers();
        // Lab::propose can only return a form with independent support
        // in both partitions. Skip all interventions if none qualify.
        if self.forms.values().any(|ids| {
            ids.iter().filter(|&&i| i < self.split).count() >= 2
                && ids.iter().any(|&i| i >= self.split)
        }) {
            let lab = Lab {
                lower,
                history: &self.history,
                forms: self.forms.clone(),
                ids: self.ids.clone(),
                split: self.split,
            };
            if let Some(revised) = lab.apply(
                &e,
                &t,
                &other_lessons(&self.corrections, &t),
                Recall::Both,
                false,
            ) {
                out = revised;
            }
        }
        let review = Review::finish(corpus, lower, &self.models[1], &t, &out, gaps, checked);
        if reused
            .iter()
            .any(|(d, at)| review.confirmed.get(d) != Some(at))
        {
            let mut full = self.read(lower, lex, probes, prompt, audit, None, class);
            full.visited += visited;
            full.dense += dense;
            full.reopened += reopened + reused.len();
            return full;
        }
        let question =
            ask::plan(corpus, lower, &t.words, &out, &review).map(|q| q.text(lower, &t.words));
        let mut replay = self
            .rules
            .replay(lower, t.words.clone(), out, review.confirmed.clone());
        let (branch_proposed, branch_changed) = class
            .and_then(|c| c.feedback.as_ref())
            .unwrap_or(&self.feedback)
            .replay(lower, &mut replay);
        let out = replay.picked();
        let mut tags = vec![];
        for (&d, &at) in out {
            let text = lower.render(d, &e.t, at);
            // A tentative readout is a separate hypothesis operand.
            // It is never indexed as a premise in Corpus.
            let frame = 2 * d + usize::from(review.confirmed.contains_key(&d));
            tags.push((text, frame, lex.decoder.axes[d]));
        }
        Reading {
            positions: out.clone(),
            settled: reused.keys().copied().collect(),
            branch_proposed,
            branch_changed,
            tags,
            visited,
            dense,
            alternatives,
            confirmed: review.confirmed.len(),
            question,
            reused: reused.len(),
            reopened,
            recall_asked: e.asked.len(),
            recall_eligible: probes.eligible(&e.t, &e.asked, &Path::new()).len(),
            recall_predicted: t.draft.answers().len(),
        }
    }
}

// Session-local evidence. The ungraded control, silent classroom and
// interactive classroom must never share a mutable witness or a route.
pub(crate) struct Classroom {
    corpus: Corpus,
    credits: BTreeMap<(String, usize), String>,
    nominations: BTreeMap<(String, usize), usize>,
    feedback: Option<ask::Feedback>,
    pub(crate) shortcuts: Arc<Shortcuts>,
    pub(crate) fresh: usize,
    pub(crate) repeated: usize,
    pub(crate) reviewed: [usize; 4],
    pub(crate) submitted: usize,
    pub(crate) matched: usize,
    pub(crate) representable: usize,
    pub(crate) unrepresented: usize,
    pub(crate) independent: usize,
    pub(crate) witnessed: usize,
    pub(crate) vetoes: usize,
}
impl Tutor {
    pub(crate) fn classroom(&self, shortcuts: Arc<Shortcuts>) -> Classroom {
        Classroom {
            corpus: Corpus::index(self.corpus.events.clone()),
            credits: self.credits.clone(),
            nominations: Default::default(),
            feedback: None,
            shortcuts,
            fresh: 0,
            repeated: 0,
            reviewed: [0; 4],
            submitted: 0,
            matched: 0,
            representable: 0,
            unrepresented: 0,
            independent: 0,
            witnessed: 0,
            vetoes: 0,
        }
    }
    // Only a teacher-approved whole answer, reconstructed from the actual
    // selected originals, may extend the observations. Route ids, trial
    // outputs and rejected submissions can never create a binding here.
    pub(crate) fn relay(
        &self,
        lower: &Lower,
        lex: &Lexicon,
        state: &mut Classroom,
        story: &Story,
        claims: Vec<(usize, usize, String)>,
        check: bool,
    ) {
        let mut obs = Corpus::from_examples(lower, &[], 0, std::slice::from_ref(story))
            .events
            .pop()
            .unwrap();
        let before = state.fresh;
        if let Some(old) = state.corpus.events.iter().find(|o| o.prompt == story.event) {
            state.repeated += 1;
            if old.consequences != obs.consequences {
                return;
            }
            obs = old.clone();
        } else {
            obs.line = state
                .corpus
                .events
                .iter()
                .map(|o| o.line)
                .max()
                .unwrap_or_default()
                + 1;
            obs.check = check;
            let mut events = std::mem::take(&mut state.corpus.events);
            events.push(obs.clone());
            state.corpus = Corpus::index(events);
            state.fresh += 1;
            // A newly closed example can disprove an old shortcut even
            // when the old field wasn't emitted on this particular input.
            let mut failures = vec![];
            for (d, cues) in state.shortcuts.conditions() {
                let mut ev = Evidence::default();
                state.corpus.find(lower, d, &cues, check, &mut ev);
                if ev.contrary[usize::from(check)].contains(&obs.line) {
                    failures.push((d, cues));
                }
            }
            for (d, cues) in failures {
                Arc::make_mut(&mut state.shortcuts).veto(d, &cues, story.event);
                state.vetoes += 1;
            }
        }
        // A literal match on an existing field is not a nomination. Count
        // representation gaps separately from failed retrievals.
        state.representable += obs.bindings.len();
        state.unrepresented += usize::from(obs.bindings.is_empty());
        for (d, at, source) in claims {
            state.submitted += 1;
            if obs.bindings.get(&d) != Some(&at) {
                continue;
            }
            state.matched += 1;
            let key = (obs.prompt.clone(), d);
            state.credits.entry(key.clone()).or_insert(source);
            state.nominations.insert(key, at);
        }
        // Re-check earlier nominations when a new independent source
        // arrives. Replays may not turn one source into several.
        if state.fresh != before {
            self.review_class(lower, lex, state, None);
        }
    }
    fn review_class(
        &self,
        lower: &Lower,
        lex: &Lexicon,
        state: &mut Classroom,
        mut conflicts: Option<&mut ask::Feedback>,
    ) {
        state.reviewed = [0; 4];
        state.independent = 0;
        let by_line: BTreeMap<_, _> = state.corpus.events.iter().map(|o| (o.line, o)).collect();
        let mut candidates = BTreeSet::new();
        let mut counts = [0; 4];
        for obs in &state.corpus.events {
            let mut out = Output::new();
            for (&d, &at) in &obs.bindings {
                if state.nominations.get(&(obs.prompt.clone(), d)) == Some(&at) {
                    out.insert(d, at);
                }
            }
            if out.is_empty() {
                continue;
            }
            let gaps = state.corpus.gaps(&obs.words);
            for (d, at) in out {
                let inquiry = investigate(&state.corpus, lower, &self.models[1], &obs.words, d, at);
                if gaps.iter().any(|g| g.varying.contains(&d)) {
                    state.reviewed[3] += 1;
                    continue;
                }
                if !inquiry.evidence.verified() {
                    if inquiry.evidence.conflicts() {
                        state.reviewed[2] += 1;
                        if !obs.check {
                            if let Some(f) = conflicts.as_deref_mut() {
                                f.record(d, &inquiry);
                            }
                        }
                    } else {
                        state.reviewed[1] += 1;
                    }
                    continue;
                }
                state.reviewed[0] += 1;
                // A check-only occurrence cannot nominate its own route.
                if obs.check {
                    continue;
                }
                let mut cues = inquiry.selected.clone();
                cues.sort();
                if cues.is_empty() || !candidates.insert((d, cues.clone())) {
                    continue;
                }
                Self::transmit(
                    lower,
                    lex,
                    Some(&state.credits),
                    Arc::make_mut(&mut state.shortcuts),
                    &by_line,
                    d,
                    cues,
                    &inquiry,
                    &mut counts,
                );
            }
        }
        state.independent = counts[2];
        state.witnessed = counts[3];
    }
    pub(crate) fn finish_class(&self, lower: &Lower, lex: &Lexicon, state: &mut Classroom) {
        if state.fresh == 0 && state.nominations.is_empty() {
            return;
        }
        let mut feedback = ask::Feedback::default();
        let by_line: BTreeMap<_, _> = state.corpus.events.iter().map(|o| (o.line, o)).collect();
        let mut checked = BTreeSet::new();
        for t in &self.history[..self.split] {
            let review =
                Review::search(&state.corpus, lower, &self.models[1], t, &t.draft.answers());
            for (&d, (status, inq)) in &review.claims {
                if matches!(status, State::Conflict) {
                    feedback.record(d, inq);
                }
                // A new check example can complete an earlier discovery.
                // It cannot choose its own cues or turn into a new discovery.
                if state.fresh > 0 && matches!(status, State::Supported) {
                    let mut cues = inq.selected.clone();
                    cues.sort();
                    if !cues.is_empty()
                        && checked.insert((d, cues.clone()))
                        && inq
                            .evidence
                            .support
                            .iter()
                            .flatten()
                            .any(|line| *line > self.corpus.events.len())
                    {
                        Self::transmit(
                            lower,
                            lex,
                            Some(&state.credits),
                            Arc::make_mut(&mut state.shortcuts),
                            &by_line,
                            d,
                            cues,
                            inq,
                            &mut [0; 4],
                        );
                    }
                }
            }
        }
        self.review_class(lower, lex, state, Some(&mut feedback));
        feedback.learn(lower, &state.corpus, Some(&state.credits), self.seed);
        state.feedback = Some(feedback);
    }
}
