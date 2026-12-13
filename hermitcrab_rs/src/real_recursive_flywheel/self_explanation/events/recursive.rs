//! Only the old surface inputs are replayed. No evaluation text, teacher
//! decision or previous prediction is used as a target of the workbench.
use super::*;

#[derive(Clone)]
pub(super) struct Layer {
    pub(super) fields: Vec<Field>,
    pub(super) binding: Option<binding::Binding>,
    pub(super) routes: Option<words::Routes>,
}

impl Layer {
    pub(super) fn annotate(
        &self,
        tokens: &mut [Token],
        depth: usize,
        hidden: Option<&BTreeSet<String>>,
    ) -> Vec<(usize, usize)> {
        if let Some(routes) = &self.routes {
            return routes.annotate(tokens, depth, hidden, &self.fields, self.binding.as_ref());
        }
        let emitted = assignments(&self.fields, tokens, hidden, self.binding.as_ref());
        for &(id, at) in &emitted {
            tokens[at].feedback.push(Unit::Recall(depth, id));
        }
        emitted
    }

    // A training consistency check, not a claim of semantic correctness.
    // Reject the entire head on a false positive, a missing response or a
    // wrong pointer. Both views must reconstruct the observed story.
    fn freeze(exp: Experiment, relative: bool) -> Vec<Self> {
        Self::extract(exp, relative, false)
    }

    pub(super) fn extract(exp: Experiment, relative: bool, lexical: bool) -> Vec<Self> {
        let Experiment {
            mut encoder,
            fields,
            ..
        } = exp;
        let layer = Self::validate(&encoder, fields, relative, lexical);
        encoder.frozen.push(layer);
        encoder.frozen
    }

    pub(super) fn validate(
        encoder: &Encoder,
        fields: Vec<Field>,
        relative: bool,
        lexical: bool,
    ) -> Self {
        Self::validate_on(encoder, fields, relative, lexical, &stories(STORIES))
    }
    pub(super) fn validate_on(
        encoder: &Encoder,
        fields: Vec<Field>,
        relative: bool,
        lexical: bool,
        raw: &[Story],
    ) -> Self {
        let views: Vec<_> = raw
            .iter()
            .map(|s| {
                (
                    s,
                    encoder.encode(s.event, false),
                    encoder.encode(s.event, true),
                )
            })
            .collect();
        let fields: Vec<_> = fields
            .into_iter()
            .filter(|field| {
                let mut support = BTreeSet::new();
                for (s, normal, anon) in &views {
                    let expected: BTreeSet<_> = normal
                        .iter()
                        .map(|t| field.kind.render(&t.text))
                        .filter(|c| s.rest.contains(&c.as_str()))
                        .collect();
                    if !expected.is_empty() {
                        support.insert(s.event);
                    }
                    for (tokens, hidden) in [(normal, None), (anon, Some(&encoder.referents))] {
                        let actual: BTreeSet<_> = field
                            .predict_view(tokens, hidden)
                            .into_iter()
                            .map(|(at, _)| field.kind.render(&tokens[at].text))
                            .collect();
                        if actual != expected {
                            return false;
                        }
                    }
                }
                support.len() > 1
            })
            .collect();
        let binding =
            relative.then(|| binding::Binding::fit_on(encoder, &fields, encoder.seed, raw));
        // Do not propagate a compression that breaks a validated training link.
        let binding = binding.filter(|b| {
            views.iter().all(|(_, normal, anon)| {
                [(normal, None), (anon, Some(&encoder.referents))]
                    .into_iter()
                    .all(|(t, h)| {
                        assignments(&fields, t, h, None) == assignments(&fields, t, h, Some(b))
                    })
            })
        });
        let routes = lexical
            .then(|| words::Routes::learn(&fields, views.iter().map(|(_, t, _)| t.as_slice())));
        Self {
            fields,
            binding,
            routes,
        }
    }
}

fn assignments(
    fields: &[Field],
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
    prior: Option<&binding::Binding>,
) -> Vec<(usize, usize)> {
    let mut emitted: Vec<_> = fields
        .iter()
        .enumerate()
        .filter_map(|(id, f)| Some((id, f.predict_view(tokens, hidden)?.0)))
        .collect();
    reassign(&mut emitted, fields, tokens, prior);
    emitted
}

pub(super) fn reassign(
    emitted: &mut [(usize, usize)],
    fields: &[Field],
    tokens: &[Token],
    prior: Option<&binding::Binding>,
) {
    if let Some(b) = prior {
        let candidates = emitted
            .iter()
            .filter_map(|(id, i)| matches!(fields[*id].kind, Continuation::Span(..)).then_some(*i))
            .chain(
                tokens
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| t.referenced.then_some(i)),
            )
            .collect();
        for (id, at) in emitted {
            if let Some(i) = b.locate(tokens, &fields[*id].kind, &candidates) {
                *at = i;
            }
        }
    }
}

fn audit_round(exp: &Experiment, name: &str, seed: u64, round: usize, verbose: bool) {
    let mut summary = Vec::new();
    let prior = exp.encoder.frozen.last().and_then(|l| l.binding.as_ref());
    for (set, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
        let mut hits = 0;
        let mut n = 0;
        let mut phrases = 0;
        let mut extras = 0;
        let mut passed = Vec::new();
        let mut dropped = 0;
        for test in stories(raw) {
            let tokens = exp.encoder.encode(test.event, false);
            let expected: BTreeSet<_> = test.rest.into_iter().map(str::to_owned).collect();
            let actual = exp.read(&tokens, false).0;
            if raw == COMPOSITION {
                let mut plain = tokens.clone();
                for t in &mut plain {
                    t.feedback.clear();
                }
                dropped += usize::from(exp.read(&plain, false).0 == expected);
            }
            if actual == expected {
                passed.push(n + 1);
            }
            hits += usize::from(actual == expected);
            n += 1;
            phrases += actual.intersection(&expected).count();
            extras += actual.difference(&expected).count();
            if verbose && raw == COMPOSITION {
                println!(
                    "  {} {} [{}词, {}引用] → {}",
                    if actual == expected { "✓" } else { "×" },
                    test.event,
                    tokens.len(),
                    tokens.iter().map(|t| t.feedback.len()).sum::<usize>(),
                    actual.into_iter().collect::<Vec<_>>().join("，")
                );
            }
        }
        summary.push(format!("{set} {hits}/{n}"));
        if raw == COMPOSITION {
            summary.push(format!(
                "通过 {passed:?} 命中 {phrases} 多报 {extras} 去引用 {dropped}/{n}"
            ));
        }
    }
    let frozen: Vec<_> = exp.encoder.frozen.iter().map(|l| l.fields.len()).collect();
    println!(
        "seed {seed} 第{round}轮 {name} | {} | 冻结 {frozen:?}",
        summary.join(" | ")
    );
    if let Some(b) = prior {
        let mut direct = exp.encoder.clone();
        for layer in &mut direct.frozen {
            layer.binding = None;
        }
        let mut unbound = Vec::new();
        let mut passed = Vec::new();
        let mut ctrl = Vec::new();
        for (i, s) in stories(COMPOSITION).into_iter().enumerate() {
            let t = exp.encoder.encode(s.event, false);
            let expected: BTreeSet<_> = s.rest.into_iter().map(str::to_string).collect();
            if exp.read(&direct.encode(s.event, false), false).0 == expected {
                unbound.push(i + 1);
            }
            for (fields, result) in [
                (&exp.fields, &mut passed),
                (&exp.encoder.frozen[0].fields, &mut ctrl),
            ] {
                let out: BTreeSet<_> = assignments(fields, &t, None, Some(b))
                    .iter()
                    .map(|(id, at)| fields[*id].kind.render(&t[*at].text))
                    .collect();
                if out == expected {
                    result.push(i + 1);
                }
            }
        }
        println!(
            "  诊断  去相对指向 {unbound:?}，仅重排首轮输出 {ctrl:?}，重排本轮输出 {passed:?}"
        );
    }
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.first().is_some_and(|s| s == "--replay") {
        return words::run(&args[1..]);
    }
    if !args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "--legacy" | "--mixed"))
    {
        return known::run(args);
    }
    if !args.first().is_some_and(|s| s == "--legacy") {
        return words::run(args);
    }
    let args = &args[1..];
    let seeds = match args {
        [] => vec![31, 57, 101, 2048, 20261213],
        [seed] => vec![seed.parse::<u64>()?],
        _ => return Err("usage: test-event-attention --recursive --legacy [seed]".into()),
    };
    for seed in seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        let mut exp = Experiment::legacy(&memory, &brain, STORIES, seed)?;
        let mut relative = exp.clone();
        let mut tied = exp.clone();
        audit_round(&exp, "基线", seed, 1, seed == 31);
        for round in 2..=3 {
            let work_seed = seed
                .checked_add((round as u64 - 1) * 10000)
                .ok_or("seed overflow")?;
            let control =
                Experiment::legacy_round(&memory, &brain, STORIES, seed, work_seed, vec![], false)?;
            audit_round(&control, "重置", seed, round, false);
            let layers = Layer::freeze(exp, false);
            exp =
                Experiment::legacy_round(&memory, &brain, STORIES, seed, work_seed, layers, false)?;
            audit_round(&exp, "直接递归", seed, round, seed == 31 && round == 3);
            let layers = Layer::freeze(relative, true);
            relative =
                Experiment::legacy_round(&memory, &brain, STORIES, seed, work_seed, layers, false)?;
            audit_round(&relative, "相对递归", seed, round, seed == 31);
            let ctrl =
                Experiment::legacy_round(&memory, &brain, STORIES, seed, work_seed, vec![], true)?;
            audit_round(&ctrl, "共享重置", seed, round, false);
            let layers = Layer::freeze(tied, true);
            tied =
                Experiment::legacy_round(&memory, &brain, STORIES, seed, work_seed, layers, true)?;
            audit_round(&tied, "共享递归", seed, round, seed == 31);
        }
        snapshot.verify(&memory)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_pointer_cannot_be_replayed() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut exp = Experiment::legacy(&memory, &brain, STORIES, 31).unwrap();
        let head = exp
            .fields
            .iter_mut()
            .find(|f| matches!(f.kind, Continuation::Span(..)))
            .unwrap();
        let damaged = head.kind.clone();
        head.blocks.clear();
        let layers = Layer::freeze(exp, true);
        assert!(!layers[0].fields.is_empty());
        assert!(layers[0].fields.iter().all(|f| f.kind != damaged));
        assert!(layers[0].binding.is_some());
    }

    #[test]
    fn recursion_preserves_occurrences_and_uses_only_training_links() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, 31, false).unwrap();
        let training = stories(STORIES);
        for case in stories(COMPOSITION) {
            assert!(!training.iter().any(|s| s.event == case.event));
            assert!(!LESSONS.contains(case.event));
        }
        let first = Experiment::legacy(&memory, &brain, STORIES, 31).unwrap();
        let mut exp = first.clone();
        for depth in 1..=2 {
            let layers = Layer::freeze(exp, true);
            assert_eq!(layers.len(), depth);
            assert!(layers.iter().all(|l| l.binding.is_some()));
            exp = Experiment::legacy_round(
                &memory,
                &brain,
                STORIES,
                31,
                31 + 10000 * depth as u64,
                layers,
                true,
            )
            .unwrap();
            for s in &training {
                let tokens = exp.encoder.encode(s.event, false);
                assert_eq!(
                    tokens.iter().map(|t| t.text.as_str()).collect::<String>(),
                    s.event
                );
                for t in &tokens {
                    for u in &t.feedback {
                        let Unit::Recall(d, id) = u else {
                            panic!("unexpected feedback")
                        };
                        let text = exp.encoder.frozen[*d].fields[*id].kind.render(&t.text);
                        assert!(s.rest.contains(&text.as_str()));
                    }
                }
            }
            let [hits, _, _, n, _] = audit(&exp, HOLDOUT, false);
            assert_eq!(hits, n);
        }
        // Verify the trained workbench actually reads the previous links,
        // without requiring a particular answer for any challenge question.
        assert!(stories(COMPOSITION).iter().any(|s| {
            let mut t = exp.encoder.encode(s.event, false);
            let with = exp.read(&t, false).0;
            for token in &mut t {
                token.feedback.clear();
            }
            with != exp.read(&t, false).0
        }));
        snapshot.verify(&memory).unwrap();
    }
}
