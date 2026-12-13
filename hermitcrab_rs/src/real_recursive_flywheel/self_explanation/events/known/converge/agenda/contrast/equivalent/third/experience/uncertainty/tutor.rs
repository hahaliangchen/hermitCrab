//! Frozen question-time reader. Review, inquiry and history use training
//! sources only. No request for an assessment can update the student's memory.
use super::*;

pub(crate) struct Tutor {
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
        }
        println!(
            "逐层反哺 发现集读出 通过 {} 稀疏 {} 冲突 {} 缺条件 {}",
            reviewed[0], reviewed[1], reviewed[2], reviewed[3]
        );
        feedback.learn(lower, &self.corpus, credits, self.seed);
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
    ) -> Reading {
        let e = Event::new(lower, lex, probes, prompt);
        let mut reused = Output::new();
        let mut reopened = 0;
        // Reuse the ordinary review. Evidence is a function of the input,
        // field and position, independent of the competing drafts.
        let words: Vec<_> = e.t.iter().map(|t| t.text.clone()).collect();
        let gaps = self.corpus.gaps(&words);
        let mut checked = BTreeMap::new();
        let (t, alternatives, visited, dense) = trace(
            &e,
            &self.models,
            &self.bank,
            audit,
            memory.map(|memory| Preflight {
                memory,
                corpus: &self.corpus,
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
        let review = Review::finish(
            &self.corpus,
            lower,
            &self.models[1],
            &t,
            &out,
            gaps,
            checked,
        );
        if reused
            .iter()
            .any(|(d, at)| review.confirmed.get(d) != Some(at))
        {
            let mut full = self.read(lower, lex, probes, prompt, audit, None);
            full.visited += visited;
            full.dense += dense;
            full.reopened += reopened + reused.len();
            return full;
        }
        let question = ask::plan(&self.corpus, lower, &t.words, &out, &review)
            .map(|q| q.text(lower, &t.words));
        let mut replay = self
            .rules
            .replay(lower, t.words.clone(), out, review.confirmed.clone());
        let (branch_proposed, branch_changed) = self.feedback.replay(lower, &mut replay);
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
        }
    }
}
