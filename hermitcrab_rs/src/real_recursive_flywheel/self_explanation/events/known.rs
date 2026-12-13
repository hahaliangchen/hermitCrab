//! Incremental event learner. Each continuation has exactly one owner:
//! either one frozen stage or a still trainable workbench. A prediction
//! on a new event is local to that event and is never a training target.
use super::*;

mod converge;
pub(super) use converge::{adjust, backtrack, Classroom, Course, Reading};
mod explore;

struct Pending {
    field: Field,
    practice: independent::Practice,
}

struct Student {
    encoder: Encoder,
    pending: Vec<Pending>,
    trained_depth: usize,
}

type Fact<'a> = (&'a Continuation, usize, Option<usize>);

#[derive(Clone, Copy)]
enum Relay {
    Both,
    Vectors,
    Positions,
    Off,
}

impl Student {
    fn new(
        memory: &SlimHippocampus,
        brain: &Brain,
        seed: u64,
        relay: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let raw = stories(STORIES);
        Self::from_examples(memory, brain, seed, relay, &raw, discover(&raw), None)
    }

    fn from_examples(
        memory: &SlimHippocampus,
        brain: &Brain,
        seed: u64,
        relay: bool,
        raw: &[Story],
        families: BTreeMap<Continuation, BTreeSet<String>>,
        index: Option<Arc<LocalIndex>>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut encoder = Encoder::learn(memory, brain, raw, &families, seed);
        encoder.memory = index;
        encoder.relay = relay;
        let examples = examples(&encoder, raw);
        if examples.iter().any(|(t, _, _)| t.len() > MAX_SLOTS) {
            return Err("training window too long".into());
        }
        let pending = families
            .into_keys()
            .enumerate()
            .map(|(i, kind)| {
                let (field, rng) = Field::initialize(kind, &examples, &encoder, seed + i as u64);
                Pending {
                    field,
                    practice: independent::Practice::new(&examples, rng),
                }
            })
            .collect();
        Ok(Self {
            encoder,
            pending,
            trained_depth: 0,
        })
    }

    // Only the unresolved readouts have optimizers. Older layers are
    // immutable and run in sequence on the two original training views.
    fn advance(&mut self, span: std::ops::Range<usize>, epochs: usize) -> usize {
        self.advance_on(&stories(STORIES), span, epochs)
    }

    fn advance_on(&mut self, raw: &[Story], span: std::ops::Range<usize>, epochs: usize) -> usize {
        if self.pending.is_empty() {
            return 0;
        }
        let batch = examples(&self.encoder, raw);
        let anonymous: Vec<_> = batch.iter().map(|(_, anon, _)| anon.as_slice()).collect();
        self.trained_depth = self.encoder.frozen.len();
        self.pending.par_iter_mut().for_each(|p| {
            independent::practice(
                &mut p.field,
                &batch,
                &self.encoder,
                &mut p.practice,
                span.clone(),
                epochs,
            );
        });
        let mut fields = self.pending.iter().map(|p| p.field.clone()).collect();
        // A correct dense readout may lose its evidence after sparse
        // dispatch or rebinding. Certify the actual path on both views.
        loop {
            let mut layer = recursive::Layer::validate_on(&self.encoder, fields, true, true, raw);
            if layer.fields.is_empty() {
                return 0;
            }
            layer.routes.as_mut().unwrap().complete(
                &layer.fields,
                &anonymous,
                &self.encoder.referents,
            );
            let mut rejected = BTreeSet::new();
            for (normal, anon, _) in &batch {
                for (tokens, hidden) in [(normal, None), (anon, Some(&self.encoder.referents))] {
                    let mut input = tokens.clone();
                    let selected: BTreeMap<_, _> = layer
                        .annotate(&mut input, self.encoder.frozen.len(), hidden)
                        .into_iter()
                        .collect();
                    for (id, f) in layer.fields.iter().enumerate() {
                        // Compare positions, not just equal strings.
                        if selected.get(&id).copied() != f.predict_view(tokens, hidden).map(|x| x.0)
                        {
                            rejected.insert(id);
                        }
                    }
                }
            }
            if rejected.is_empty() {
                let n = layer.fields.len();
                self.pending
                    .retain(|p| !layer.fields.iter().any(|f| f.kind == p.field.kind));
                self.encoder.frozen.push(layer);
                return n;
            }
            // Recompute the dispatcher and binder after removing an
            // unreliable path. The original optimizer remains alive.
            fields = std::mem::take(&mut layer.fields)
                .into_iter()
                .enumerate()
                .filter_map(|(id, f)| (!rejected.contains(&id)).then_some(f))
                .collect();
            if fields.is_empty() {
                return 0;
            }
        }
    }

    fn infer(&self, event: &str, relay: Relay) -> (Vec<Token>, Vec<Fact<'_>>) {
        let relay = if self.encoder.relay {
            relay
        } else {
            Relay::Off
        };
        let mut tokens = self.encoder.surface(event, false);
        let mut facts = Vec::new();
        for (depth, layer) in self.encoder.frozen.iter().enumerate() {
            // One activation supplies both the occurrence pointer and its
            // independent 3D messages. No later stage recomputes this step.
            let active = layer.annotate(&mut tokens, depth, None);
            for (id, at) in active {
                facts.push((&layer.fields[id].kind, at, Some(depth)));
            }
            for t in &mut tokens {
                if matches!(relay, Relay::Off | Relay::Positions) {
                    t.incoming.clear();
                }
                if matches!(relay, Relay::Off | Relay::Vectors) {
                    t.referenced = false;
                }
            }
        }
        // A newly frozen sibling first becomes input on the next advance.
        // Avoid scoring it with an untrained initialization at this checkpoint.
        if !self.pending.is_empty() && self.trained_depth < self.encoder.frozen.len() {
            for t in &mut tokens {
                t.incoming.retain(|e| e.depth / 2 < self.trained_depth);
            }
        }
        for p in &self.pending {
            if let Some((at, _)) = p.field.predict(&tokens) {
                facts.push((&p.field.kind, at, None));
            }
        }
        (tokens, facts)
    }

    fn answer(&self, event: &str, relay: Relay, verbose: bool) -> BTreeSet<String> {
        let (tokens, facts) = self.infer(event, relay);
        let mut out = BTreeSet::new();
        if verbose {
            print!("  {event} →");
        }
        for (kind, at, depth) in facts {
            let clause = kind.render(&tokens[at].text);
            if verbose {
                let origin = depth
                    .map(|d| format!("L{}", d + 1))
                    .unwrap_or_else(|| "待验".to_string());
                print!(" [{origin}]{clause}");
            }
            out.insert(clause);
        }
        if verbose {
            println!();
        }
        out
    }
}

fn examples<'a>(
    encoder: &Encoder,
    raw: &'a [Story<'a>],
) -> Vec<(Vec<Token>, Vec<Token>, &'a Story<'a>)> {
    raw.iter()
        .map(|s| {
            (
                encoder.encode(s.event, false),
                encoder.encode(s.event, true),
                s,
            )
        })
        .collect()
}

// This is the only part of this module that reads evaluation continuations.
fn evaluate(student: &Student, seed: u64, name: &str, round: usize, trained: usize, added: usize) {
    let mut totals = Vec::new();
    let mut passed = Vec::new();
    let mut copies = 0;
    let mut whole = 0;
    let mut extra = 0;
    let mut changed = 0;
    let mut ablated = 0;
    let mut ablated_hits = 0;
    let mut vectors = 0;
    let mut positions = 0;
    let mut by_case = Vec::new();
    for (set, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
        let cases = stories(raw);
        let mut exact = 0;
        for (i, story) in cases.iter().enumerate() {
            let actual = student.answer(
                story.event,
                Relay::Both,
                seed == 31 && raw == COMPOSITION && name != "隔离",
            );
            let expected: BTreeSet<_> = story.rest.iter().map(|s| s.to_string()).collect();
            exact += usize::from(actual == expected);
            if raw == COMPOSITION {
                if actual == expected {
                    passed.push(i + 1);
                }
                let bare = student.answer(story.event, Relay::Off, false);
                vectors +=
                    usize::from(student.answer(story.event, Relay::Vectors, false) == expected);
                positions +=
                    usize::from(student.answer(story.event, Relay::Positions, false) == expected);
                if seed == 31 && name == "分段" && round == 3 && bare != actual {
                    println!(
                        "  {} 切断后→ {}",
                        story.event,
                        bare.iter().cloned().collect::<Vec<_>>().join("，")
                    );
                }
                changed += usize::from(actual != bare);
                ablated += usize::from(bare == expected);
                ablated_hits += bare.intersection(&expected).count();
                extra += actual.difference(&expected).count();
                by_case.push(actual.intersection(&expected).count());
                let (tokens, facts) = student.infer(story.event, Relay::Both);
                for (kind, at, _) in facts {
                    if expected.contains(&kind.render(&tokens[at].text)) {
                        match kind {
                            Continuation::Span(..) => copies += 1,
                            Continuation::Sentence(_) => whole += 1,
                        }
                    }
                }
            }
        }
        totals.push(format!("{set} {exact}/{}", cases.len()));
    }
    println!("seed {seed} 第{round}轮 {name} | {} | 通过 {passed:?} 训练头 {trained} 新冻结 {added} 待验 {} 层数 {}",totals.join(" | "),student.pending.len(),student.encoder.frozen.len());
    println!("  命中 {by_case:?} 整句 {whole} 复制 {copies} 多报 {extra} 切断传递整题 {ablated} 正确短句 {ablated_hits} 改变 {changed}");
    println!("  仅向量 {vectors} 仅词位 {positions}");
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.first().is_some_and(|s| s == "--abstract") {
        return converge::run(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "--teacher") {
        return explore::run(&args[1..]);
    }
    let seeds = match args.first() {
        None => vec![31, 57, 101, 2048, 20261213],
        Some(s) => vec![s.parse::<u64>()?],
    };
    for seed in seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        let epochs = (9600 / stories(STORIES).len().max(1)).max(3);
        // Full first pass matches the previous single-round budget.
        // Staging and its no-message control split one budget in thirds.
        for (name, staged, relay) in [
            ("整轮", false, true),
            ("隔离", true, false),
            ("分段", true, true),
        ] {
            let mut student = Student::new(&memory, &brain, seed, relay)?;
            for round in 1..=3 {
                let span = if staged {
                    (round - 1) * epochs / 3..round * epochs / 3
                } else {
                    0..epochs
                };
                let trained = student.pending.len();
                let added = student.advance(span, epochs);
                evaluate(&student, seed, name, round, trained, added);
            }
            if relay {
                for event in args.iter().skip(1) {
                    student.answer(event, Relay::Both, true);
                }
            }
        }
        snapshot.verify(&memory)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefix(student: &Student, event: &str, layers: usize) -> BTreeSet<(Continuation, usize)> {
        student
            .infer(event, Relay::Both)
            .1
            .into_iter()
            .filter(|(_, _, depth)| depth.is_some_and(|d| d < layers))
            .map(|(kind, pos, _)| (kind.clone(), pos))
            .collect()
    }

    #[test]
    fn pending_steps_cannot_overwrite_frozen_occurrences() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut student = Student::new(&memory, &brain, 31, true).unwrap();
        let total = student.pending.len();
        let accepted = student.advance(0..33, 100);
        assert!(accepted > 0 && accepted < total);
        let events: Vec<_> = stories(STORIES)
            .into_iter()
            .chain(stories(HOLDOUT))
            .chain(stories(COMPOSITION))
            .map(|s| s.event)
            .collect();
        let first: Vec<_> = events.iter().map(|s| prefix(&student, s, 1)).collect();
        assert!(first.iter().any(|f| !f.is_empty()));
        // Newly frozen siblings cannot feed the untrained projections of
        // pending fields in this same pass.
        for s in &events {
            assert_eq!(
                student.answer(s, Relay::Both, false),
                student.answer(s, Relay::Off, false)
            );
        }
        for span in [33..66, 66..100] {
            let before = student.pending.len();
            let added = student.advance(span, 100);
            assert_eq!(before - added, student.pending.len());
            let mut owners = BTreeSet::new();
            for layer in &student.encoder.frozen {
                for f in &layer.fields {
                    assert!(owners.insert(&f.kind));
                }
            }
            for p in &student.pending {
                assert!(owners.insert(&p.field.kind));
            }
            assert_eq!(owners.len(), total);
            for (s, expected) in events.iter().zip(&first) {
                assert_eq!(&prefix(&student, s, 1), expected);
            }
        }
        assert!(student.encoder.frozen.len() > 1);
        assert!(student.pending.is_empty());
        let depth = student.encoder.frozen.len();
        assert_eq!(student.advance(0..100, 100), 0);
        assert_eq!(student.encoder.frozen.len(), depth);
        assert!(
            events
                .iter()
                .any(|s| student.answer(s, Relay::Both, false)
                    != student.answer(s, Relay::Off, false))
        );
        for s in stories(STORIES) {
            let mut anon = student.encoder.surface(s.event, true);
            let mut answers = BTreeSet::new();
            for (depth, layer) in student.encoder.frozen.iter().enumerate() {
                for (id, at) in layer.annotate(&mut anon, depth, Some(&student.encoder.referents)) {
                    answers.insert(layer.fields[id].kind.render(&anon[at].text));
                }
            }
            assert_eq!(answers, s.rest.iter().map(|t| t.to_string()).collect());
            let (t, facts) = student.infer(s.event, Relay::Both);
            for (kind, at, depth) in facts {
                if depth.is_some() {
                    assert!(s.rest.contains(&kind.render(&t[at].text).as_str()));
                }
            }
        }
    }

    #[test]
    fn splitting_practice_without_new_messages_preserves_learning_state() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut student = Student::new(&memory, &brain, 31, true).unwrap();
        let raw = stories(STORIES);
        let batch = examples(&student.encoder, &raw);
        let p = &mut student.pending[0];
        let (mut continuous, rng) =
            Field::initialize(p.field.kind.clone(), &batch, &student.encoder, 31);
        let mut state = independent::Practice::new(&batch, rng);
        independent::practice(
            &mut continuous,
            &batch,
            &student.encoder,
            &mut state,
            0..6,
            100,
        );
        for span in [0..2, 2..6] {
            independent::practice(
                &mut p.field,
                &batch,
                &student.encoder,
                &mut p.practice,
                span,
                100,
            );
        }
        assert_eq!(continuous.blocks, p.field.blocks);
        assert_eq!(continuous.weights, p.field.weights);
        assert_eq!(continuous.key_bias, p.field.key_bias);
        for (t, _, _) in batch {
            assert_eq!(continuous.terms(&t, None), p.field.terms(&t, None));
        }
    }
}
