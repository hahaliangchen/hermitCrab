//! A relation is entered through an occurrence of an ordinary input word.
//! Only the sparse dispatcher knows which frozen readout to consult. The
//! next workbench receives directed links between its own 3D word slots.
use super::*;
use crate::math3d::{align_so3_single, norm3};

#[derive(Clone)]
pub(super) struct Edge {
    pub(super) frame: independent::Frame,
    pub(super) depth: usize,
    pub(super) source: usize,
    pub(super) rotation: Matrix,
    pub(super) gain: f64,
}

// Synchronous within a layer. No read-after-write across two links at the
// same depth. The reverse pass is the exact transpose, in reverse order.
pub(super) fn propagate(slots: &[Slot], x: &mut [Vector], backward: bool) {
    let Some(last) = slots
        .iter()
        .filter_map(|s| s.incoming.last().map(|e| e.depth))
        .max()
    else {
        return;
    };
    for step in 0..=last {
        let depth = if backward { last - step } else { step };
        let before = x.to_vec();
        for (dst, slot) in slots.iter().enumerate() {
            for e in slot.incoming.iter().filter(|e| e.depth == depth) {
                let (i, j, r) = if backward {
                    (dst, e.source, mat3x3_transpose(&e.rotation))
                } else {
                    (e.source, dst, e.rotation)
                };
                x[j] = add3(x[j], scale3(mat3x3_mul_vec3(&r, before[i]), e.gain));
            }
        }
    }
}

#[derive(Clone)]
struct Posting {
    field: usize,
    rotation: Matrix,
    priority: f64,
}

#[derive(Clone, Default)]
pub(super) struct Routes {
    preserve_pointers: bool,
    pub(super) direct: bool,
    pub(super) fusion: fusion::Mode,
    index: BTreeMap<String, Vec<Posting>>,
    extensions: BTreeMap<String, BTreeSet<String>>,
}

impl Routes {
    // Greedy cover by centered word-incidence columns. Rank each word by
    // the least-squares improvement of its nonnegative coefficient on
    // uncovered activations: <word-mean,residual>_+² / ||word-mean||².
    // Already covered stories need no further index entries for that response.
    pub(super) fn learn<'a>(fields: &[Field], views: impl Iterator<Item = &'a [Token]>) -> Self {
        let mut docs = BTreeMap::<&str, BTreeSet<usize>>::new();
        let rows: Vec<_> = views.collect();
        for (i, row) in rows.iter().enumerate() {
            for t in *row {
                docs.entry(&t.text).or_default().insert(i);
            }
        }
        let mut routes = Self::default();
        for (field, f) in fields.iter().enumerate() {
            let mut remaining: BTreeSet<_> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, t)| f.predict(t).map(|_| i))
                .collect();
            loop {
                let best = docs
                    .iter()
                    .filter_map(|(&w, hits)| {
                        let n = hits.intersection(&remaining).count();
                        if n < 2 || hits.len() == rows.len() {
                            return None;
                        }
                        let mean = hits.len() as f64 / rows.len() as f64;
                        let score = relu2(n as f64 - mean * remaining.len() as f64)
                            / (hits.len() as f64 * (1.0 - mean));
                        if score <= 0.0 {
                            return None;
                        }
                        Some((w, hits, score))
                    })
                    .max_by(|a, b| a.2.total_cmp(&b.2));
                let Some((word, hits, priority)) = best else {
                    break;
                };
                remaining.retain(|id| !hits.contains(id));
                let address = rows[*hits.first().unwrap()]
                    .iter()
                    .find(|t| t.text == word)
                    .unwrap()
                    .raw;
                let learned = f.weights[f.index[&Unit::Lexeme(word.to_owned())]];
                if norm3(learned) > 1e-10 {
                    routes
                        .index
                        .entry(word.to_owned())
                        .or_default()
                        .push(Posting {
                            field,
                            rotation: align_so3_single(address, learned),
                            priority,
                        });
                }
            }
        }
        routes.extensions = routes.contrasts(fields, &rows);
        routes
    }

    // A primary posting can itself be masked in the anonymized view.
    // Cover gaps from observed, visible word occurrences. A backup only
    // dispatches a query; the verified readout must still fire on its own.
    pub(super) fn complete(
        &mut self,
        fields: &[Field],
        rows: &[&[Token]],
        hidden: &BTreeSet<String>,
    ) {
        self.preserve_pointers = true;
        let mut docs = BTreeMap::<&str, BTreeSet<usize>>::new();
        for (i, row) in rows.iter().enumerate() {
            for t in row.iter().filter(|t| !hidden.contains(&t.text)) {
                docs.entry(&t.text).or_default().insert(i);
            }
        }
        for (field, f) in fields.iter().enumerate() {
            let mut missing: BTreeSet<_> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    (f.predict_view(row, Some(hidden)).is_some()
                        && !self.candidates(row, Some(hidden)).contains_key(&field))
                    .then_some(i)
                })
                .collect();
            while !missing.is_empty() {
                let best = docs
                    .iter()
                    .filter_map(|(&word, hits)| {
                        let n = missing.intersection(hits).count();
                        if n == 0 || hits.len() < 2 {
                            return None;
                        }
                        Some((word, hits, (n as f64).powi(2) / hits.len() as f64))
                    })
                    .max_by(|a, b| a.2.total_cmp(&b.2));
                let Some((word, hits, score)) = best else {
                    break;
                };
                missing.retain(|id| !hits.contains(id));
                let source = rows[*hits.first().unwrap()]
                    .iter()
                    .find(|t| t.text == word)
                    .unwrap();
                let learned = f.weights[f.index[&Unit::Lexeme(word.to_owned())]];
                if norm3(learned) > 1e-10 {
                    self.index
                        .entry(word.to_owned())
                        .or_default()
                        .push(Posting {
                            field,
                            rotation: align_so3_single(source.raw, learned),
                            priority: -1. / score,
                        });
                }
            }
        }
    }

    // Compare only attested short/long forms. A copied span is an open
    // position. A further position may vary only if a second story differs
    // there alone and retains exactly the same verified responses.
    fn contrasts(&self, fields: &[Field], rows: &[&[Token]]) -> BTreeMap<String, BTreeSet<String>> {
        let mut frames = Vec::new();
        for &row in rows {
            let selected = self.candidates(row, None);
            let mut sources = BTreeSet::new();
            let mut signature = BTreeSet::new();
            let mut frame: Vec<_> = row.iter().map(|t| Some(t.text.as_str())).collect();
            for (id, entries) in selected {
                if let Some((at, _)) = fields[id].predict(row) {
                    signature.insert(id);
                    if matches!(fields[id].kind, Continuation::Span(..)) {
                        frame[at] = None;
                        sources.extend(entries.iter().map(|(i, _)| *i));
                    }
                }
            }
            if sources.len() == 1 {
                let i = *sources.first().unwrap();
                if frame[i].is_some() {
                    frames.push((frame, i, signature));
                }
            }
        }
        let mut patterns = frames.clone();
        for (a, (form, i, sig)) in frames.iter().enumerate() {
            for (other, j, other_sig) in &frames {
                if i != j || form.len() != other.len() || sig != other_sig || form[*i] != other[*j]
                {
                    continue;
                }
                let mut changed = form
                    .iter()
                    .zip(other)
                    .enumerate()
                    .filter(|(_, (u, v))| u != v);
                if let Some((p, (Some(_), Some(_)))) = changed.next() {
                    if changed.next().is_none() {
                        patterns[a].0[p] = None;
                    }
                }
            }
        }
        let mut evidence = BTreeMap::<(&str, &str), BTreeSet<usize>>::new();
        for (k, (long, i, sig)) in patterns.iter().enumerate() {
            for (short, j, base_sig) in &patterns {
                if short.len() + 1 != long.len() || sig == base_sig {
                    continue;
                }
                let pos = *j + usize::from(*j >= *i);
                let parent = short[*j].unwrap();
                if frames[k].0[pos] != Some(parent) {
                    continue;
                }
                if short.iter().enumerate().all(|(p, v)| {
                    let other = long[p + usize::from(p >= *i)];
                    v.is_none() || other.is_none() || *v == other
                }) {
                    evidence
                        .entry((long[*i].unwrap(), parent))
                        .or_default()
                        .insert(k);
                }
            }
        }
        let mut extensions = BTreeMap::<String, BTreeSet<String>>::new();
        for ((word, base), examples) in evidence {
            if examples.len() >= 2 {
                extensions
                    .entry(word.to_owned())
                    .or_default()
                    .insert(base.to_owned());
            }
        }
        extensions
    }

    // Posting lists are keyed only by observed words, never by sentence
    // length, a grammatical category, or a hand-authored inventory.
    pub(super) fn queried(&self, tokens: &[Token]) -> BTreeSet<usize> {
        self.queried_view(tokens, None)
    }
    pub(super) fn queried_view(
        &self,
        tokens: &[Token],
        hidden: Option<&BTreeSet<String>>,
    ) -> BTreeSet<usize> {
        self.candidates(tokens, hidden).into_keys().collect()
    }

    fn candidates<'a>(
        &'a self,
        tokens: &[Token],
        hidden: Option<&BTreeSet<String>>,
    ) -> BTreeMap<usize, Vec<(usize, &'a Posting)>> {
        let mut selected = BTreeMap::<usize, Vec<(usize, &Posting)>>::new();
        for (i, t) in tokens.iter().enumerate() {
            if hidden.is_some_and(|h| h.contains(&t.text)) {
                continue;
            }
            for p in self.index.get(&t.text).into_iter().flatten() {
                let entries = selected.entry(p.field).or_default();
                if entries
                    .first()
                    .is_some_and(|(_, old)| old.priority > p.priority)
                {
                    continue;
                }
                if entries
                    .first()
                    .is_some_and(|(_, old)| old.priority < p.priority)
                {
                    entries.clear();
                }
                entries.push((i, p));
            }
        }
        selected
    }

    fn activate<'a>(
        &'a self,
        tokens: &[Token],
        hidden: Option<&BTreeSet<String>>,
        fields: &[Field],
        binding: Option<&binding::Binding>,
    ) -> (
        BTreeMap<usize, Vec<(usize, &'a Posting)>>,
        Vec<(usize, usize)>,
    ) {
        let selected = self.candidates(tokens, hidden);
        let mut emitted: Vec<_> = selected
            .keys()
            .filter_map(|&i| Some((i, fields[i].predict_view(tokens, hidden)?.0)))
            .collect();
        recursive::reassign(&mut emitted, fields, tokens, binding);
        (selected, emitted)
    }

    pub(super) fn recall(&self, tokens: &[Token], layer: &recursive::Layer) -> Vec<(usize, usize)> {
        self.activate(tokens, None, &layer.fields, layer.binding.as_ref())
            .1
    }

    pub(super) fn annotate(
        &self,
        tokens: &mut [Token],
        depth: usize,
        hidden: Option<&BTreeSet<String>>,
        fields: &[Field],
        binding: Option<&binding::Binding>,
    ) -> Vec<(usize, usize)> {
        let (selected, emitted) = self.activate(tokens, hidden, fields, binding);
        let mut edges = Vec::new();
        let mut outgoing = vec![[0; 2]; tokens.len()];
        let mut incoming = vec![[0; 2]; tokens.len()];
        for &(id, at) in &emitted {
            if self.preserve_pointers && matches!(fields[id].kind, Continuation::Span(..)) {
                tokens[at].referenced = true;
            }
            for &(source, p) in &selected[&id] {
                let mut matches = tokens.iter().enumerate().filter(|(_, t)| {
                    self.extensions
                        .get(&tokens[source].text)
                        .is_some_and(|s| s.contains(&t.text))
                        && !hidden.is_some_and(|h| h.contains(&t.text))
                });
                let base = match (matches.next(), matches.next()) {
                    (Some((i, _)), None) => i,
                    _ => source,
                };
                let (src, dst, phase, r) = match fields[id].kind {
                    Continuation::Span(..) => {
                        let r = if let Some(q) = binding.and_then(|b| b.direction(&fields[id].kind))
                        {
                            align_so3_single(tokens[base].raw, q)
                        } else if base == source {
                            p.rotation
                        } else {
                            let key = Unit::Lexeme(tokens[base].text.clone());
                            let f = &fields[id];
                            align_so3_single(tokens[base].raw, f.weights[f.index[&key]])
                        };
                        (base, at, 1, r)
                    }
                    Continuation::Sentence(_) => (source, base, 0, p.rotation),
                };
                let frame = if phase == 1
                    && binding
                        .and_then(|b| b.direction(&fields[id].kind))
                        .is_some()
                {
                    independent::Frame::Binding(depth)
                } else {
                    independent::Frame::Field(depth, id)
                };
                edges.push((src, dst, phase, r, frame));
                outgoing[src][phase] += 1;
                incoming[dst][phase] += 1;
            }
        }
        edges.sort_by_key(|e| e.2);
        for (source, dst, phase, rotation, frame) in edges {
            let gain = 1.0 / ((outgoing[source][phase] * incoming[dst][phase]) as f64).sqrt();
            tokens[dst].incoming.push(Edge {
                depth: depth * 2 + phase,
                frame,
                source,
                rotation,
                gain,
            });
        }
        emitted
    }
}

fn evaluate(exp: &Experiment, seed: u64, round: usize, name: &str, verbose: bool) {
    let mut totals = Vec::new();
    let mut passed = Vec::new();
    let mut without = 0;
    let mut calls = 0;
    let mut possible = 0;
    let mut retrieved = Vec::new();
    let mut changed = 0;
    let mut intermediate = Vec::new();
    // Evaluation only. Infer which target texts copy a word from the
    // already discovered continuations, without looking for role keywords.
    let mut matches = [0usize; 2];
    let mut available = [0usize; 2];
    let mut extra = 0;
    let mut bare_hits = 0;
    let mut per_case = Vec::new();
    let mut recalled = 0;
    let mut outranked = 0;
    let mut weak = 0;
    let mut retained = 0;
    let frozen = exp.encoder.frozen.first().filter(|l| l.routes.is_some());
    for (set, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
        let mut hits = 0;
        let mut correct = 0;
        let tests = stories(raw);
        for (i, t) in tests.iter().enumerate() {
            let mut tokens = exp.encoder.encode(t.event, false);
            let expected: BTreeSet<_> = t.rest.iter().map(|s| s.to_string()).collect();
            let out = exp.read(&tokens, false).0;
            // Probe the first layer alone. It originally saw no recurrent
            // links. Diagnostic output is never fed back into a model.
            if let Some(first) = frozen {
                let mut bare = tokens.clone();
                for t in &mut bare {
                    t.incoming.clear();
                }
                let pointers = first.routes.as_ref().unwrap().recall(&bare, first);
                let phrases: BTreeSet<_> = pointers
                    .iter()
                    .map(|&(id, pos)| first.fields[id].kind.render(&bare[pos].text))
                    .collect();
                correct += usize::from(phrases == expected);
                if raw == COMPOSITION {
                    if phrases == expected {
                        retrieved.push(i + 1);
                        // Post-hoc only. For an already exact sparse recall,
                        // did the next model lose the position or confidence?
                        for &(id, at) in &pointers {
                            let kind = &first.fields[id].kind;
                            if !matches!(kind, Continuation::Span(..)) {
                                continue;
                            }
                            let f = exp.fields.iter().find(|f| &f.kind == kind).unwrap();
                            let Some(scores) = f.terms(&tokens, None) else {
                                continue;
                            };
                            let target = scores[at].0 + scores[at].1;
                            let best_other = scores
                                .iter()
                                .enumerate()
                                .filter(|(j, _)| tokens[*j].text != tokens[at].text)
                                .map(|(_, (a, b))| a + b)
                                .fold(f64::NEG_INFINITY, f64::max);
                            recalled += 1;
                            if out.contains(&kind.render(&tokens[at].text)) {
                                retained += 1;
                            } else if best_other > target {
                                outranked += 1;
                            } else if relu2(target) <= 0.25 {
                                weak += 1;
                            }
                            if verbose {
                                println!(
                                    "    {} 本轮 {:.3} 其他词最高 {:.3}",
                                    kind.render(&tokens[at].text),
                                    target,
                                    best_other
                                );
                            }
                        }
                    }
                    if verbose {
                        println!(
                            "  原词召回 {}",
                            phrases.into_iter().collect::<Vec<_>>().join("，")
                        );
                    }
                }
            }
            hits += usize::from(out == expected);
            if raw == COMPOSITION {
                if out == expected {
                    passed.push(i + 1);
                }
                if verbose {
                    println!(
                        "  {} {} → {}",
                        i + 1,
                        t.event,
                        out.iter().cloned().collect::<Vec<_>>().join("，")
                    );
                    trace(&tokens);
                }
                for layer in &exp.encoder.frozen {
                    if let Some(routes) = &layer.routes {
                        calls += routes.candidates(&tokens, None).len();
                    } else {
                        calls += layer.fields.len();
                    }
                    possible += layer.fields.len();
                }
                for token in &mut tokens {
                    token.incoming.clear();
                    token.feedback.clear();
                }
                let bare = exp.read(&tokens, false).0;
                for clause in &expected {
                    let copied = exp.fields.iter().any(|f| {
                        matches!(f.kind, Continuation::Span(..))
                            && tokens.iter().any(|t| f.kind.render(&t.text) == *clause)
                    });
                    available[copied as usize] += 1;
                    matches[copied as usize] += usize::from(out.contains(clause));
                }
                extra += out.difference(&expected).count();
                bare_hits += bare.intersection(&expected).count();
                per_case.push(out.intersection(&expected).count());
                changed += usize::from(bare != out);
                without += usize::from(bare == expected);
            }
        }
        totals.push(format!("{set} {hits}/{}", tests.len()));
        intermediate.push(format!("{correct}/{}", tests.len()));
    }
    println!("seed {seed} 第{round}轮 {name} | {} | 通过 {passed:?} 去引用 {without} 改变 {changed} 旧读出 {calls}/{possible}",totals.join(" | "));
    println!(
        "  组合后文 {per_case:?} 整句 {}/{} 复制 {}/{} 多报 {extra} 去引用命中 {bare_hits}",
        matches[0], available[0], matches[1], available[1]
    );
    if frozen.is_some() {
        println!("  首层整题正确时的指向 {recalled} 保留 {retained} 排名落后 {outranked} 领先或并列但低于门槛 {weak}");
        println!(
            "  首层词召回 {} 通过 {retrieved:?}",
            intermediate.join(" | ")
        );
    }
}

fn trace(tokens: &[Token]) {
    let mut links = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        for edge in &t.incoming {
            let j = edge.source;
            let v = mat3x3_mul_vec3(&edge.rotation, tokens[j].raw);
            links.push(format!(
                "L{} {}@{j}→{}@{i} [{:.2},{:.2},{:.2}]",
                edge.depth + 1,
                tokens[j].text,
                t.text,
                v[0],
                v[1],
                v[2]
            ));
        }
    }
    if !links.is_empty() {
        println!("    {}", links.join("  "));
    }
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let legacy = args.first().is_some_and(|s| s == "--mixed");
    let args = &args[usize::from(legacy)..];
    let seeds = match args.first() {
        None => vec![31, 57, 101, 2048, 20261213],
        Some(s) => vec![s.parse::<u64>()?],
    };
    for seed in seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        if !legacy {
            let mut exp = Experiment::train(&memory, &brain, STORIES, seed)?;
            evaluate(&exp, seed, 1, "独立", seed == 31);
            for round in 2..=3 {
                let init = seed
                    .checked_add((round as u64 - 1) * 10000)
                    .ok_or("seed overflow")?;
                let layers = recursive::Layer::extract(exp, true, true);
                let last = layers.last().unwrap();
                println!(
                    "  冻结 {}/{} 相对指向 {}",
                    last.fields.len(),
                    discover(&stories(STORIES)).len(),
                    last.binding.is_some()
                );
                let reset = Experiment::relearn(
                    &memory,
                    &brain,
                    STORIES,
                    seed,
                    init,
                    vec![],
                    Training::Independent,
                )?;
                evaluate(&reset, seed, round, "重置", false);
                exp = Experiment::relearn(
                    &memory,
                    &brain,
                    STORIES,
                    seed,
                    init,
                    layers,
                    Training::Independent,
                )?;
                evaluate(&exp, seed, round, "独立", seed == 31);
            }
            for s in args.iter().skip(1) {
                trace(&exp.encoder.encode(s, false));
                exp.predict(s);
            }
            snapshot.verify(&memory)?;
            continue;
        }
        let mut exp = Experiment::legacy(&memory, &brain, STORIES, seed)?;
        let mut control = exp.clone();
        let mut direct = exp.clone();
        evaluate(&exp, seed, 1, "基线", false);
        for round in 2..=3 {
            let init = seed
                .checked_add((round as u64 - 1) * 10000)
                .ok_or("seed overflow")?;
            control = Experiment::legacy_round(
                &memory,
                &brain,
                STORIES,
                seed,
                init,
                recursive::Layer::extract(control, true, false),
                true,
            )?;
            evaluate(&control, seed, round, "编号", false);
            let mut layers = recursive::Layer::extract(direct, true, true);
            layers.last_mut().unwrap().routes.as_mut().unwrap().direct = true;
            direct = Experiment::legacy_round(&memory, &brain, STORIES, seed, init, layers, true)?;
            evaluate(&direct, seed, round, "词直连", false);
            exp = Experiment::legacy_round(
                &memory,
                &brain,
                STORIES,
                seed,
                init,
                recursive::Layer::extract(exp, true, true),
                true,
            )?;
            evaluate(&exp, seed, round, "词", seed == 31);
        }
        for s in args.iter().skip(1) {
            let tokens = exp.encoder.encode(s, false);
            trace(&tokens);
            exp.predict(s);
        }
        snapshot.verify(&memory)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_word_transport_has_an_exact_adjoint() {
        let mut rng = FastRng::new(73);
        let mut slots: Vec<_> = (0..4)
            .map(|_| Slot {
                ids: vec![],
                fixed: [0.; 3],
                raw: rand_unit3(&mut rng),
                lexical: None,
                incoming: vec![],
            })
            .collect();
        for (source, dst, depth) in [(0, 1, 0), (1, 2, 1), (1, 3, 1), (2, 2, 2), (3, 0, 3)] {
            let rotation = align_so3_single(slots[source].raw, slots[dst].raw);
            slots[dst].incoming.push(Edge {
                frame: independent::Frame::Raw,
                source,
                depth,
                rotation,
                gain: 0.7,
            });
        }
        let x: Vec<_> = slots.iter().map(|s| s.raw).collect();
        let y: Vec<_> = slots.iter().map(|_| rand_unit3(&mut rng)).collect();
        let mut forward = x.clone();
        let mut reverse = y.clone();
        propagate(&slots, &mut forward, false);
        propagate(&slots, &mut reverse, true);
        assert_ne!(forward, x);
        let dot =
            |a: &[Vector], b: &[Vector]| a.iter().zip(b).map(|(&v, &w)| dot3(v, w)).sum::<f64>();
        assert!((dot(&forward, &y) - dot(&x, &reverse)).abs() < 1e-10);
    }

    #[test]
    fn ordinary_words_relay_local_relations_without_anonymous_units() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let first = Experiment::legacy(&memory, &brain, STORIES, 31).unwrap();
        let layers = recursive::Layer::extract(first, true, true);
        let exp =
            Experiment::legacy_round(&memory, &brain, STORIES, 31, 10031, layers, true).unwrap();
        let layer = &exp.encoder.frozen[0];
        let routes = layer.routes.as_ref().unwrap();
        assert!(exp
            .fields
            .iter()
            .all(|f| f.index.keys().all(|u| !matches!(u, Unit::Recall(..)))));
        let mut chain = false;
        let mut sparse = false;
        for s in stories(STORIES) {
            let t = exp.encoder.encode(s.event, false);
            assert_eq!(
                t.iter().map(|w| w.text.as_str()).collect::<String>(),
                s.event
            );
            assert!(t.iter().all(|w| w.feedback.is_empty()));
            let candidates = routes.candidates(&t, None);
            sparse |= !candidates.is_empty() && candidates.len() < layer.fields.len();
            for (&field, entries) in &candidates {
                for &(i, _) in entries {
                    assert!(layer.fields[field]
                        .index
                        .contains_key(&Unit::Lexeme(t[i].text.clone())));
                }
            }
            for (i, w) in t.iter().enumerate() {
                for edge in &w.incoming {
                    let src = &t[edge.source];
                    assert!(
                        (norm3(mat3x3_mul_vec3(&edge.rotation, src.raw)) - norm3(src.raw)).abs()
                            < 1e-8
                    );
                    chain |= i != edge.source
                        && src
                            .incoming
                            .iter()
                            .any(|p| p.source != edge.source && p.depth < edge.depth);
                }
            }
        }
        assert!(chain && sparse);
        assert!(exp
            .fields
            .iter()
            .any(|f| f.transport.iter().flatten().any(|v| v.abs() > 1e-6)));
        let [hits, _, _, total, _] = audit(&exp, HOLDOUT, false);
        assert_eq!(hits, total);
    }
}
