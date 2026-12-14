//! Self-supervised continuation prediction. One slot per surface occurrence.
//! A continuation with an open span trains a pointer to the original input.
//! All other recurring continuations train sentence-level readouts.
use super::super::{rand_unit3, relu2, MAX_SLOTS};
use super::{build, reusable_spans, Brain, LESSONS};
use crate::hippocampus::consolidation::{LocalIndex, Shortcuts};
use crate::hippocampus::{HippocampusPrefix, SlimHippocampus};
use crate::math3d::{dot3, mat3x3_mul_vec3, mat3x3_transpose, FastRng};
use crate::matrix81_learning_sim::Matrix81Workbench;
use crate::school_grade1::{add3, scale3, sub3};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

mod binding;
mod blocks;
mod chunks;
mod fusion;
pub(crate) mod grade1_qa;
mod independent;
mod known;
mod recursive;
mod words;

const STORIES: &str = include_str!("../../../../data/event_stories.txt");
const TRANSFERS: &str = include_str!("../../../../data/transfer_stories.txt");
const TRANSFER_HOLDOUT: &str = include_str!("../../../../data/transfer_holdout.txt");
type Vector = [f64; 3];
type Matrix = [[f64; 3]; 3];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Continuation {
    Span(String, String),
    Sentence(String),
}

impl Continuation {
    fn render(&self, word: &str) -> String {
        match self {
            Self::Span(left, right) => format!("{left}{word}{right}"),
            Self::Sentence(s) => s.clone(),
        }
    }
}

struct Story<'a> {
    event: &'a str,
    rest: Vec<&'a str>,
}

fn stories(raw: &str) -> Vec<Story<'_>> {
    raw.lines()
        .filter_map(|line| {
            let mut clauses = line.trim_end_matches('。').split('。');
            let event = clauses.next()?;
            let rest: Vec<_> = clauses.collect();
            (!rest.is_empty()).then_some(Story { event, rest })
        })
        .collect()
}

// Induce holes from varied continuations whose missing span is also
// present in that story's event. No positional or lexical role assignment.
fn discover(stories: &[Story]) -> BTreeMap<Continuation, BTreeSet<String>> {
    let mut variants = BTreeMap::<Continuation, BTreeSet<String>>::new();
    let mut repeated = BTreeMap::<String, BTreeSet<&str>>::new();
    for story in stories {
        for &s in &story.rest {
            repeated
                .entry(s.to_owned())
                .or_default()
                .insert(story.event);
            let cuts: Vec<_> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
            for (i, &start) in cuts.iter().enumerate() {
                for &end in cuts.iter().skip(i + 2) {
                    if end - start == s.len() || !story.event.contains(&s[start..end]) {
                        continue;
                    }
                    let pattern = Continuation::Span(s[..start].to_owned(), s[end..].to_owned());
                    variants
                        .entry(pattern)
                        .or_default()
                        .insert(s[start..end].to_owned());
                }
            }
        }
    }
    variants.retain(|_, values| {
        let starts: BTreeSet<_> = values.iter().filter_map(|v| v.chars().next()).collect();
        let ends: BTreeSet<_> = values.iter().filter_map(|v| v.chars().last()).collect();
        starts.len() > 1 && ends.len() > 1
    });
    for (s, contexts) in repeated {
        if contexts.len() >= 2
            && !variants
                .iter()
                .any(|(key, values)| values.iter().any(|v| key.render(v) == s))
        {
            variants.insert(Continuation::Sentence(s), BTreeSet::new());
        }
    }
    variants
}

#[derive(Clone)]
struct Token {
    text: String,
    grounded: Vec<(usize, Vector)>,
    memory: Option<(Vector, Option<usize>)>,
    // An independent address and a variable number of frozen 3D tags.
    raw: Vector,
    prior: Vec<(usize, Vector)>,
    inferred: Vec<(usize, String)>,
    tags: Vec<usize>,
    postings: Vec<usize>,
    feedback: Vec<Unit>,
    incoming: Vec<words::Edge>,
    // A verified open continuation in this event copied this occurrence.
    // Only used to extend the set of candidates for later binding.
    referenced: bool,
}

#[derive(Clone)]
struct Encoder {
    book: Option<Arc<blocks::Book>>,
    memory: Option<Arc<LocalIndex>>,
    vocab: BTreeSet<String>,
    contexts: BTreeMap<(usize, usize, isize, String), usize>,
    referents: BTreeSet<String>,
    singletons: BTreeSet<String>,
    prior: BTreeMap<String, Vec<(usize, Vector)>>,
    inferred: BTreeMap<String, Vec<(usize, String)>>,
    seed: u64,
    frozen: Vec<recursive::Layer>,
    // Ablation: freeze the same way but withhold messages during learning.
    relay: bool,
}

fn segment(vocab: &BTreeSet<String>, mut text: &str) -> Vec<String> {
    let mut words = Vec::new();
    while let Some(c) = text.chars().next() {
        let len = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .filter(|&i| vocab.contains(&text[..i]))
            .max()
            .unwrap_or(c.len_utf8());
        words.push(text[..len].to_owned());
        text = &text[len..];
    }
    words
}

fn neighbors(words: &[String], i: usize) -> (String, String) {
    (
        i.checked_sub(1)
            .map(|j| words[j].clone())
            .unwrap_or_default(),
        words.get(i + 1).cloned().unwrap_or_default(),
    )
}

impl Encoder {
    fn learn(
        memory: &SlimHippocampus,
        brain: &Brain,
        stories: &[Story],
        families: &BTreeMap<Continuation, BTreeSet<String>>,
        seed: u64,
    ) -> Self {
        let book = memory
            .shared_blocks
            .then(|| Arc::new(blocks::Book::new(memory, brain, seed)));
        let copied: BTreeSet<_> = families.values().flatten().cloned().collect();
        let vocab = if book.is_some() {
            memory.id_to_word.iter().cloned().collect()
        } else {
            let events = SlimHippocampus::from_corpus(stories.iter().map(|s| s.event), seed);
            let mut vocab: BTreeSet<_> = reusable_spans(&events).into_keys().collect();
            vocab.retain(|w| {
                !copied.iter().any(|x| w.contains(x))
                    && !stories.iter().any(|s| {
                        s.event.match_indices(w).any(|(i, _)| {
                            copied.iter().any(|x| {
                                s.event
                                    .match_indices(x)
                                    .any(|(j, _)| i < j + x.len() && j < i + w.len())
                            })
                        })
                    })
            });
            let all = vocab.clone();
            vocab.retain(|w| !all.iter().any(|v| w.len() > v.len() && w.contains(v)));
            vocab.extend(copied.iter().cloned());
            let mut tails = BTreeMap::<String, usize>::new();
            for s in stories {
                let parts = segment(&vocab, s.event);
                let tail = parts
                    .iter()
                    .rev()
                    .take_while(|w| !vocab.contains(*w))
                    .collect::<Vec<_>>();
                if tail.len() >= 2 {
                    let word = tail
                        .into_iter()
                        .rev()
                        .map(String::as_str)
                        .collect::<String>();
                    *tails.entry(word).or_default() += 1;
                }
            }
            for (tail, count) in &tails {
                if *count > 1
                    && !tails
                        .keys()
                        .any(|inner| tail != inner && tail.ends_with(inner))
                {
                    vocab.insert(tail.clone());
                }
            }
            vocab.extend(
                reusable_spans(memory)
                    .into_keys()
                    .filter(|w| !stories.iter().any(|s| s.event.contains(w))),
            );
            vocab
        };
        let mut inferred = BTreeMap::<String, Vec<(usize, String)>>::new();
        let mut prior = BTreeMap::<String, Vec<(usize, Vector)>>::new();
        for (slot, room) in brain.rooms.iter().enumerate() {
            for (w, v) in &room.vectors {
                prior.entry(w.clone()).or_default().push((slot, *v));
                for &(src, dst) in brain.paths.keys() {
                    if src == slot {
                        if let Some((tag, _)) = brain.project(src, dst, w) {
                            prior
                                .entry(w.clone())
                                .or_default()
                                .push((dst, brain.rooms[dst].vectors[&tag]));
                            inferred.entry(w.clone()).or_default().push((dst, tag));
                        }
                    }
                }
            }
        }
        // Mine overlapping substitution sets from both sides independently.
        // An unseen neighbor cannot suppress the evidence on the other side.
        let mut candidates = BTreeMap::<_, BTreeSet<_>>::new();
        let mut singletons = BTreeSet::new();
        let mut referents = copied;
        // Previously grounded words also get an anonymous view. This
        // makes transferred tags usable without memorizing a local name.
        referents.extend(inferred.keys().cloned());
        for s in stories {
            let words = if let Some(b) = &book {
                blocks::words(&b.lex, s.event)
            } else {
                segment(&vocab, s.event)
            };
            for (i, w) in words.iter().enumerate() {
                if w.chars().count() == 1 {
                    singletons.insert(w.clone());
                }
                if words[..i].contains(w) {
                    referents.insert(w.clone());
                }
                let (left, right) = neighbors(&words, i);
                for (side, word) in [(-1, left), (1, right)] {
                    candidates
                        .entry((words.len(), i, side, word))
                        .or_default()
                        .insert(w.clone());
                }
            }
        }
        let mut contexts = BTreeMap::new();
        let mut groups = BTreeMap::<BTreeSet<String>, usize>::new();
        for (context, words) in candidates {
            if words.len() < 2 {
                continue;
            }
            let next = groups.len();
            let id = *groups.entry(words).or_insert(next);
            contexts.insert(context, id);
        }
        Self {
            book,
            memory: None,
            vocab,
            contexts,
            prior,
            seed,
            referents,
            singletons,
            inferred,
            frozen: Vec::new(),
            relay: true,
        }
    }
    fn encode(&self, event: &str, anonymize: bool) -> Vec<Token> {
        let mut tokens = self.surface(event, anonymize);
        if !self.relay {
            return tokens;
        }
        for (depth, layer) in self.frozen.iter().enumerate() {
            layer.annotate(&mut tokens, depth, anonymize.then_some(&self.referents));
        }
        tokens
    }

    fn surface(&self, event: &str, anonymize: bool) -> Vec<Token> {
        if let Some(b) = &self.book {
            return self.occurrences(&blocks::words(&b.lex, event), anonymize);
        }
        // Admit unseen contiguous spans locally, keeping their actual text.
        let mut words = Vec::<String>::new();
        let mut unknown = false;
        for w in segment(&self.vocab, event.trim_end_matches('。')) {
            let new_piece = w.chars().count() == 1 && !self.singletons.contains(&w);
            if unknown && new_piece {
                words.last_mut().unwrap().push_str(&w);
            } else {
                words.push(w);
            }
            unknown = new_piece;
        }
        self.occurrences(&words, anonymize)
    }

    #[cfg(test)]
    fn opened(&self, text: &str, anon: bool, view: Option<&blocks::Opening>) -> Vec<Token> {
        let Some(view) = view else {
            return self.surface(text, anon);
        };
        let fallback = &self.book.as_ref().unwrap().lex;
        let mut t = self.occurrences(&blocks::words(view.lexicon(fallback), text), anon);
        view.apply_event(&mut t);
        t
    }

    fn occurrences(&self, words: &[String], anonymize: bool) -> Vec<Token> {
        let mut postings = BTreeMap::<_, Vec<usize>>::new();
        for (i, w) in words.iter().enumerate() {
            postings.entry(w).or_default().push(i);
        }
        words
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let (left, right) = neighbors(words, i);
                let mut tags = BTreeSet::new();
                for (side, word) in [(-1, left), (1, right)] {
                    if anonymize && self.referents.contains(&word) {
                        continue;
                    }
                    if let Some(&id) = self.contexts.get(&(words.len(), i, side, word)) {
                        tags.insert(id);
                    }
                }
                let mut hash = rustc_hash::FxHasher::default();
                w.hash(&mut hash);
                let raw = rand_unit3(&mut FastRng::new(hash.finish() ^ self.seed));
                Token {
                    grounded: Vec::new(),
                    text: w.clone(),
                    memory: self.memory.as_ref().and_then(|h| h.lookup(words, i)),
                    raw,
                    inferred: self.inferred.get(w).cloned().unwrap_or_default(),
                    prior: self.prior.get(w).cloned().unwrap_or_default(),
                    tags: tags.into_iter().collect(),
                    postings: postings[w].iter().copied().filter(|&j| j != i).collect(),
                    feedback: Vec::new(),
                    incoming: Vec::new(),
                    referenced: false,
                }
            })
            .collect()
    }
}

// These ids are learned from interchangeable contexts. An id indexes a
// parameter, never a semantic class. The original word is the pointer value.
#[derive(Clone, Ord, PartialOrd, Eq, PartialEq)]
enum Unit {
    Lexeme(String),
    Tag(usize),
    Source(usize),
    Inferred(usize, String),
    Recall(usize, usize),
}

impl Token {
    fn units(&self) -> impl Iterator<Item = Unit> + '_ {
        std::iter::once(Unit::Lexeme(self.text.clone()))
            .chain(self.tags.iter().copied().map(Unit::Tag))
            .chain(self.postings.iter().copied().map(Unit::Source))
            .chain(
                self.inferred
                    .iter()
                    .map(|(room, value)| Unit::Inferred(*room, value.clone())),
            )
            .chain(self.feedback.iter().cloned())
    }
}

struct Slot {
    ids: Vec<usize>,
    fixed: Vector,
    lexical: Option<usize>,
    raw: Vector,
    incoming: Vec<words::Edge>,
}

#[derive(Clone)]
struct Field {
    independent: Option<independent::Projections>,
    kind: Continuation,
    index: BTreeMap<Unit, usize>,
    weights: Vec<Vector>,
    key_bias: Vector,
    local: Vector,
    transport: Matrix,
    probe: Option<fusion::Probe>,
    blocks: Vec<Vec<Matrix>>,
}

impl Field {
    fn targets(&self, tokens: &[Token], story: &Story) -> Vec<f64> {
        match &self.kind {
            Continuation::Span(_, _) => tokens
                .iter()
                .map(|token| {
                    f64::from(story.rest.contains(&self.kind.render(&token.text).as_str()))
                })
                .collect(),
            Continuation::Sentence(s) => vec![f64::from(story.rest.contains(&s.as_str()))],
        }
    }

    // Historical ablations only. Independent training and scoring bypass Slot entirely.
    fn slots(&self, tokens: &[Token], hidden: Option<&BTreeSet<String>>) -> Vec<Slot> {
        tokens
            .iter()
            .map(|t| {
                let ids = t
                    .units()
                    .filter(|unit| match unit {
                        Unit::Lexeme(w) => !hidden.is_some_and(|set| set.contains(w)),
                        _ => true,
                    })
                    .filter_map(|unit| self.index.get(&unit).copied())
                    .collect();
                Slot {
                    ids,
                    fixed: t.prior.iter().map(|&(_, v)| v).fold(t.raw, add3),
                    raw: t.raw,
                    lexical: if hidden.is_some_and(|h| h.contains(&t.text)) {
                        None
                    } else {
                        self.index.get(&Unit::Lexeme(t.text.clone())).copied()
                    },
                    incoming: t.incoming.clone(),
                }
            })
            .collect()
    }

    fn encode(&self, slots: &[Slot]) -> (Vec<Vector>, Vec<Vector>) {
        let mut states: Vec<_> = slots
            .iter()
            .map(|s| {
                let added = s
                    .ids
                    .iter()
                    .fold([0.0; 3], |v, &id| add3(v, self.weights[id]));
                add3(added, scale3(s.fixed, 0.05))
            })
            .collect();
        if self.probe.is_none() && slots.iter().any(|s| !s.incoming.is_empty()) {
            // A link transports the same lexical parameter as the source
            // occurrence. Do not re-broadcast its absolute position tags.
            let base: Vec<_> = slots
                .iter()
                .map(|s| {
                    add3(
                        s.raw,
                        s.lexical.map(|i| self.weights[i]).unwrap_or_default(),
                    )
                })
                .collect();
            let mut linked = base.clone();
            words::propagate(slots, &mut linked, false);
            for (i, x) in states.iter_mut().enumerate() {
                linked[i] = sub3(linked[i], base[i]);
                *x = add3(*x, mat3x3_mul_vec3(&self.transport, linked[i]));
            }
            return (states, linked);
        }
        (states, Vec::new())
    }

    fn initialize(
        kind: Continuation,
        examples: &[(Vec<Token>, Vec<Token>, &Story)],
        encoder: &Encoder,
        seed: u64,
    ) -> (Self, FastRng) {
        let mut rng = FastRng::new(seed);
        let mut index = BTreeMap::new();
        let mut weights = Vec::new();
        for (tokens, _, _) in examples {
            for t in tokens {
                for unit in t.units() {
                    index.entry(unit).or_insert_with_key(|unit| {
                        // Keep the same lexical initialization and shuffle in the
                        // matched control. Newly recalled edges start at zero.
                        weights.push(if matches!(unit, Unit::Recall(..)) {
                            [0.0; 3]
                        } else {
                            scale3(rand_unit3(&mut rng), 0.12)
                        });
                        weights.len() - 1
                    });
                }
            }
        }
        let route = encoder.frozen.last().and_then(|l| l.routes.as_ref());
        let fixed = route.is_some_and(|r| r.direct);
        let fusion_mode = route.map(|r| r.fusion).unwrap_or_default();
        let field = Self {
            independent: None,
            kind,
            index,
            weights,
            key_bias: [0.0; 3],
            local: [0.0; 3],
            probe: fusion::Probe::new(fusion_mode, seed),
            transport: if fixed {
                [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            } else {
                [[0.; 3]; 3]
            },
            blocks: Vec::new(),
        };
        (field, rng)
    }

    fn learn(
        kind: Continuation,
        examples: &[(Vec<Token>, Vec<Token>, &Story)],
        encoder: &Encoder,
        seed: u64,
        mode: Training,
    ) -> Self {
        let (mut field, mut rng) = Self::initialize(kind, examples, encoder, seed);
        let Training::Legacy { shared } = mode else {
            independent::fit(&mut field, examples, encoder, &mut rng);
            return field;
        };
        let route = encoder.frozen.last().and_then(|l| l.routes.as_ref());
        let fixed = route.is_some_and(|r| r.direct);
        let fusion_mode = route.map(|r| r.fusion).unwrap_or_default();
        let mut training: Vec<_> = examples
            .iter()
            .map(|(tokens, anonymous, story)| {
                let y = field.targets(tokens, story);
                // Simulate a new filler by hiding only its learned lookup and
                // the tags keyed on that lookup. Its occurrence, address,
                // prior vectors, and other references remain in the frame.
                let masked = field.slots(anonymous, Some(&encoder.referents));
                let views = [field.slots(tokens, None), masked].map(|slots| {
                    let paths = fusion::paths(&slots, fusion_mode);
                    (slots, paths)
                });
                (views, y)
            })
            .collect();
        let width = training
            .iter()
            .map(|(slots, _)| slots[0].0.len())
            .max()
            .unwrap_or(0);
        let rows = training.iter().map(|(_, y)| y.len()).max().unwrap_or(0);
        let mut wb = Matrix81Workbench::new(width);
        // Each row is the learned question at a specific occurrence, each
        // column a source occurrence. Include diagonal blocks for copying.
        // Give rare local contrast sets enough updates to learn interactions,
        // stopping once both views can reconstruct every observed clause.
        let mut prior_fit = false;
        for epoch in 0..(9600 / training.len().max(1)).max(2) {
            let mut worst = 0.0_f64;
            for i in (1..training.len()).rev() {
                let j = rng.next_u64() as usize % (i + 1);
                training.swap(i, j);
            }
            for (views, targets) in &training {
                let (slots, paths) = &views[epoch % 2];
                let (x, messages) = field.encode(slots);
                let extra = field
                    .probe
                    .as_ref()
                    .map(|probe| probe.forward(paths, slots, &x, &field.weights, targets.len()));
                let mut dx = vec![[0.0; 3]; slots.len()];
                let mut errors = [0.; MAX_SLOTS];
                let mut db = [0.0; 3];
                let mut dl = [0.0; 3];
                for (i, &target) in targets.iter().enumerate() {
                    let mut q = [0.0; 3];
                    for (j, &key) in x.iter().enumerate() {
                        q = add3(q, mat3x3_mul_vec3(&wb.slice_3x3(i, j), key));
                    }
                    let key = add3(field.key_bias, x[i]);
                    // Regression before ReLU² keeps a gradient for cold slots.
                    let late = extra.as_ref().map_or(0., |e| e.scores[i]);
                    let error =
                        (dot3(q, key) + dot3(field.local, x[i]) + late - target).clamp(-1.0, 1.0);
                    errors[i] = error;
                    if shared {
                        // Same local readout at every position, in parallel
                        // with the original position-specific 3x3 blocks.
                        dl = add3(dl, scale3(x[i], error));
                        dx[i] = add3(dx[i], scale3(field.local, error));
                    }
                    worst = worst.max(error.abs());
                    let dq = scale3(key, error);
                    db = add3(db, scale3(q, error));
                    dx[i] = add3(dx[i], scale3(q, error));
                    for (j, &input) in x.iter().enumerate() {
                        let w = wb.slice_3x3(i, j);
                        dx[j] = add3(dx[j], mat3x3_mul_vec3(&mat3x3_transpose(&w), dq));
                        for a in 0..3 {
                            for b in 0..3 {
                                wb.weights[3 * i + a][3 * j + b] -= 0.045 * dq[a] * input[b];
                            }
                        }
                    }
                }
                field.key_bias = sub3(field.key_bias, scale3(db, 0.025));
                field.local = sub3(field.local, scale3(dl, 0.025));
                if let (Some(probe), Some(pass)) = (&mut field.probe, extra) {
                    probe.backward(pass, slots, &x, &errors, &mut dx, &mut field.weights);
                }
                if !messages.is_empty() {
                    let adjoint = mat3x3_transpose(&field.transport);
                    let dm: Vec<_> = dx.iter().map(|&d| mat3x3_mul_vec3(&adjoint, d)).collect();
                    let mut linked = dm.clone();
                    words::propagate(slots, &mut linked, true);
                    for (i, t) in slots.iter().enumerate() {
                        if let Some(id) = t.lexical {
                            field.weights[id] =
                                sub3(field.weights[id], scale3(sub3(linked[i], dm[i]), 0.025));
                        }
                        if !fixed {
                            for a in 0..3 {
                                for b in 0..3 {
                                    field.transport[a][b] -= 0.025 * dx[i][a] * messages[i][b];
                                }
                            }
                        }
                    }
                }
                for (slot, d) in slots.iter().zip(dx) {
                    for &id in &slot.ids {
                        field.weights[id] = sub3(field.weights[id], scale3(d, 0.025));
                    }
                }
            }
            if worst < 0.05 && prior_fit {
                break;
            }
            prior_fit = worst < 0.05;
        }
        field.blocks = (0..rows)
            .map(|i| (0..width).map(|j| wb.slice_3x3(i, j)).collect())
            .collect();
        field
    }

    fn predict(&self, tokens: &[Token]) -> Option<(usize, f64)> {
        self.predict_view(tokens, None)
    }

    fn predict_view(
        &self,
        tokens: &[Token],
        hidden: Option<&BTreeSet<String>>,
    ) -> Option<(usize, f64)> {
        self.terms(tokens, hidden)?
            .into_iter()
            .enumerate()
            .map(|(i, (base, late))| (i, relu2(base + late)))
            .filter(|(_, score)| *score > 0.25)
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn terms(
        &self,
        tokens: &[Token],
        hidden: Option<&BTreeSet<String>>,
    ) -> Option<Vec<(f64, f64)>> {
        if let Some(p) = &self.independent {
            return independent::terms(self, p, tokens, hidden);
        }
        let slots = self.slots(tokens, hidden);
        if self.blocks.first()?.len() < tokens.len() {
            return None;
        }
        let (x, _) = self.encode(&slots);
        let extra = self.probe.as_ref().map(|p| {
            p.forward(
                &fusion::paths(&slots, p.mode),
                &slots,
                &x,
                &self.weights,
                self.blocks.len(),
            )
            .scores
        });
        let mut answers = Vec::new();
        for (i, row) in self.blocks.iter().take(tokens.len()).enumerate() {
            let q = row
                .iter()
                .zip(&x)
                .fold([0.0; 3], |q, (w, &v)| add3(q, mat3x3_mul_vec3(w, v)));
            let late = extra.as_ref().map_or(0., |scores| scores[i]);
            answers.push((
                dot3(q, add3(self.key_bias, x[i])) + dot3(self.local, x[i]),
                late,
            ));
        }
        Some(answers)
    }
}

#[derive(Clone, Copy)]
enum Training {
    Independent,
    Legacy { shared: bool },
}

#[derive(Clone)]
struct Experiment {
    encoder: Encoder,
    fields: Vec<Field>,
    witnesses: Vec<(BTreeSet<usize>, usize)>,
}
impl Experiment {
    fn legacy(
        memory: &SlimHippocampus,
        brain: &Brain,
        raw: &str,
        seed: u64,
    ) -> Result<Self, Box<dyn Error>> {
        Self::legacy_round(memory, brain, raw, seed, seed, vec![], false)
    }

    fn legacy_round(
        memory: &SlimHippocampus,
        brain: &Brain,
        raw: &str,
        seed: u64,
        work_seed: u64,
        frozen: Vec<recursive::Layer>,
        shared: bool,
    ) -> Result<Self, Box<dyn Error>> {
        Self::relearn(
            memory,
            brain,
            raw,
            seed,
            work_seed,
            frozen,
            Training::Legacy { shared },
        )
    }

    fn train(
        memory: &SlimHippocampus,
        brain: &Brain,
        raw: &str,
        seed: u64,
    ) -> Result<Self, Box<dyn Error>> {
        Self::relearn(
            memory,
            brain,
            raw,
            seed,
            seed,
            Vec::new(),
            Training::Independent,
        )
    }

    fn relearn(
        memory: &SlimHippocampus,
        brain: &Brain,
        raw: &str,
        seed: u64,
        work_seed: u64,
        frozen: Vec<recursive::Layer>,
        mode: Training,
    ) -> Result<Self, Box<dyn Error>> {
        let stories = stories(raw);
        let families = discover(&stories);
        let mut encoder = Encoder::learn(memory, brain, &stories, &families, seed);
        encoder.frozen = frozen;
        let training: Vec<_> = stories
            .iter()
            .map(|s| {
                (
                    encoder.encode(s.event, false),
                    encoder.encode(s.event, true),
                    s,
                )
            })
            .collect();
        if training.iter().any(|(t, _, _)| t.len() > MAX_SLOTS) {
            return Err("training window too long".into());
        }
        let fields: Vec<_> = families
            .into_keys()
            .collect::<Vec<_>>()
            .into_par_iter()
            .enumerate()
            .map(|(i, kind)| Field::learn(kind, &training, &encoder, work_seed + i as u64, mode))
            .collect();
        // After-the-fact provenance only. Do not change any predictions
        // or scores based on a matching narrative.
        let mut witnesses = Vec::new();
        for (tokens, _, story) in &training {
            let mut ids = BTreeSet::new();
            let mut fillers = BTreeSet::new();
            for (idx, field) in fields.iter().enumerate() {
                for t in tokens {
                    if story.rest.contains(&field.kind.render(&t.text).as_str()) {
                        ids.insert(idx);
                        if matches!(field.kind, Continuation::Span(..)) {
                            fillers.insert(&t.text);
                        }
                    }
                }
            }
            witnesses.push((ids, fillers.len()));
        }
        Ok(Self {
            encoder,
            fields,
            witnesses,
        })
    }

    fn read(&self, tokens: &[Token], verbose: bool) -> (BTreeSet<String>, usize) {
        let mut out = BTreeSet::new();
        let mut ids = BTreeSet::new();
        let mut fillers = BTreeSet::new();
        for (i, f) in self.fields.iter().enumerate() {
            if let Some((pos, score)) = f.predict(tokens) {
                let phrase = f.kind.render(&tokens[pos].text);
                ids.insert(i);
                if matches!(f.kind, Continuation::Span(..)) {
                    fillers.insert(&tokens[pos].text);
                }
                if verbose {
                    println!(" R#{i} {phrase}  ReLU²={score:.2}");
                }
                out.insert(phrase);
            }
        }
        let support = self
            .witnesses
            .iter()
            .filter(|(pattern, count)| ids == *pattern && fillers.len() == *count)
            .count();
        (out, support)
    }
    fn predict(&self, s: &str) {
        let tokens = self.encoder.encode(s, false);
        println!(
            "{s}  {}",
            tokens
                .iter()
                .enumerate()
                .map(|(i, t)| format!(
                    "{}@{}{:?}{}",
                    t.text,
                    i,
                    t.tags,
                    t.inferred
                        .iter()
                        .map(|(r, v)| format!("(R#{r} {v})"))
                        .collect::<String>()
                ))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let (_, support) = self.read(&tokens, true);
        if support == 0 {
            println!("未闭环：没有支持整组预测及其指代人数的训练故事。");
        } else {
            println!("支持相同后续句式组合及指代人数的故事：{support} 段");
        }
    }
}

// Scoring is downstream of training, including discovery of the target texts.
const HOLDOUT: &str = include_str!("../../../../data/event_holdout.txt");
const COMPOSITION: &str = include_str!("../../../../data/event_composition.txt");

pub(super) fn inspect(
    memory: &SlimHippocampus,
    brain: &Brain,
    event: &str,
) -> Result<(), Box<dyn Error>> {
    println!("\n事件后续预测（遮住观察结果）");
    Experiment::train(memory, brain, STORIES, 31)?.predict(event);
    Ok(())
}

fn audit(exp: &Experiment, holdout: &str, verbose: bool) -> [usize; 5] {
    let mut counts = [0; 5];
    for test in stories(holdout) {
        let mut tokens = exp.encoder.encode(test.event, false);
        let expected: BTreeSet<_> = test.rest.into_iter().map(str::to_owned).collect();
        let (actual, support) = exp.read(&tokens, false);
        counts[0] += usize::from(actual == expected);
        if verbose {
            println!(
                "{} {} → {}（同组合故事 {support}）",
                if actual == expected { "✓" } else { "×" },
                test.event,
                actual.into_iter().collect::<Vec<_>>().join("，")
            );
        }
        let mut missing = tokens.clone();
        for t in &mut missing {
            t.tags.clear();
        }
        counts[1] += usize::from(exp.read(&missing, false).0 == expected);
        let mut missing = tokens.clone();
        for t in &mut missing {
            t.prior.clear();
            t.inferred.clear();
        }
        counts[4] += usize::from(exp.read(&missing, false).0 == expected);
        for t in &mut tokens {
            t.postings.clear();
        }
        counts[2] += usize::from(exp.read(&tokens, false).0 == expected);
        counts[3] += 1;
    }
    counts
}

pub(crate) fn train_school(args: &[String]) -> Result<(), Box<dyn Error>> {
    match args.split_first() {
        Some((name, options)) if name == "grade1" => grade1_qa::run(options),
        Some((name, options)) if name == "hanxin" => train_events(options),
        _ => Err("usage: train-school <hanxin|grade1> [options] [seed]".into()),
    }
}

// Same frozen reader as the school exercises. Preserve the older
// intervention experiments separately for diagnostics.
fn train_events(options: &[String]) -> Result<(), Box<dyn Error>> {
    let mut seeds = options
        .iter()
        .filter(|s| *s != "--show" && *s != "--audit" && *s != "--no-feedback")
        .map(|s| s.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()?;
    if seeds.is_empty() {
        seeds = vec![31, 57, 101, 2048, 20261213];
    }
    let raw = stories(STORIES);
    for seed in seeds {
        let mut memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let mut course = known::Course::fit(&memory, &raw, seed)?
            .audited(options.iter().any(|s| s == "--audit"));
        if !options.iter().any(|s| s == "--no-feedback") {
            course.consolidate(&mut memory, None);
        }
        for (label, data) in [("常规", HOLDOUT), ("组合", COMPOSITION)] {
            let cases = stories(data);
            let predictions = cases
                .iter()
                .map(|s| course.read(s.event))
                .collect::<Result<Vec<_>, _>>()?;
            let mut whole = 0;
            println!(
                "seed {seed} {label} 复核分支 提议题数 {} 改读出题数 {}",
                predictions.iter().filter(|r| r.branch_proposed).count(),
                predictions.iter().filter(|r| r.branch_changed).count()
            );
            println!(
                "seed {seed} {label} 关系复用 {} 重开 {} 访问 {}",
                predictions.iter().map(|r| r.reused).sum::<usize>(),
                predictions.iter().map(|r| r.reopened).sum::<usize>(),
                predictions.iter().map(|r| r.visited).sum::<usize>()
            );
            let mut hits = 0;
            let mut extras = 0;
            for (s, r) in cases.iter().zip(&predictions) {
                let actual: BTreeSet<_> = r.tags.iter().map(|v| v.0.as_str()).collect();
                let expected: BTreeSet<_> = s.rest.iter().copied().collect();
                whole += usize::from(actual == expected);
                hits += actual.intersection(&expected).count();
                extras += actual.difference(&expected).count();
                if options.iter().any(|s| s == "--show") {
                    println!(
                        "  {} 提交 {actual:?} 已确认 {} 异路 {} 提问 {:?}",
                        s.event, r.confirmed, r.alternatives, r.question
                    );
                }
            }
            println!(
                "seed {seed} {label} 整题 {whole}/{} 命中 {hits} 多报 {extras}",
                cases.len()
            );
        }
        snapshot.verify(&memory)?;
    }
    Ok(())
}

pub(crate) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.first().is_some_and(|a| a == "--fusion") {
        return fusion::run(&args[1..]);
    }
    if args.first().is_some_and(|a| a == "--recursive") {
        return recursive::run(&args[1..]);
    }
    let custom = !args.is_empty();
    let seeds = [31, 57, 101, 2048, 20261213];
    for &seed in &seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        if custom {
            let transfer = args[0] == "--transfer";
            let exp = Experiment::train(
                &memory,
                &brain,
                if transfer { TRANSFERS } else { STORIES },
                seed,
            )?;
            for case in &args[usize::from(transfer)..] {
                exp.predict(case);
            }
            snapshot.verify(&memory)?;
            return Ok(());
        }
        for (name, raw, holdout, challenge) in [
            ("事件", STORIES, HOLDOUT, Some(COMPOSITION)),
            ("职级", TRANSFERS, TRANSFER_HOLDOUT, None),
        ] {
            let exp = Experiment::train(&memory, &brain, raw, seed)?;
            let [passed, no_tags, no_post, total, no_prior] = audit(&exp, holdout, seed == 31);
            println!("{name} seed {seed} | 完整 {passed}/{total} | 去上下文标签 {no_tags}/{total} | 去旧房标签 {no_prior}/{total} | 去同词引用 {no_post}/{total}");
            if let Some(extra) = challenge {
                let [hits, _, _, n, _] = audit(&exp, extra, seed == 31);
                println!("新组合与新措辞 seed {seed} | 完整 {hits}/{n}");
            }
        }
        snapshot.verify(&memory)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_roles_and_progress_survive_voice_and_name_swaps() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let exp = Experiment::train(&memory, &brain, STORIES, 31).unwrap();
        let [full, without_context, without_references, total, _] = audit(&exp, HOLDOUT, false);
        assert_eq!(full, total);
        assert!(without_context < full);
        assert!(without_references < full);
        let training = stories(STORIES);
        for case in stories(HOLDOUT) {
            assert!(!training.iter().any(|s| s.event == case.event));
            let tokens = exp.encoder.encode(case.event, false);
            let restored = tokens.iter().map(|t| t.text.as_str()).collect::<String>();
            assert_eq!(restored, case.event);
            assert!(exp.read(&tokens, false).1 > 0);
        }
    }

    #[test]
    fn pointers_follow_the_continuations_even_when_the_story_is_reversed() {
        // Intervention on training prose only. Keep the input sentences and
        // order of all clauses, exchange the two copied spans in each ending.
        let training = stories(STORIES);
        let families = discover(&training);
        let mut reversed = String::new();
        for story in &training {
            let mut copies = BTreeMap::new();
            for (kind, values) in &families {
                for v in values {
                    let clause = kind.render(v);
                    if story.rest.contains(&clause.as_str()) {
                        copies.insert(clause, (kind, v));
                    }
                }
            }
            let pair: Vec<_> = copies.values().map(|(_, v)| *v).collect();
            assert_eq!(pair.len(), 2);
            reversed.push_str(story.event);
            for &s in &story.rest {
                reversed.push('。');
                if let Some((kind, v)) = copies.get(s) {
                    let other = if *v == pair[0] { pair[1] } else { pair[0] };
                    reversed.push_str(&kind.render(other));
                } else {
                    reversed.push_str(s);
                }
            }
            reversed.push_str("。\n");
        }
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let exp = Experiment::train(&memory, &brain, &reversed, 31).unwrap();
        // The first four cases are active/passive minimal pairs, followed
        // by the same two sentences with their referents exchanged.
        let cases = stories(HOLDOUT);
        for i in 0..2 {
            let tokens = exp.encoder.encode(cases[i].event, false);
            let expected = cases[i + 2].rest.iter().map(|s| s.to_string()).collect();
            assert_eq!(exp.read(&tokens, false).0, expected);
        }
    }

    #[test]
    fn frozen_relations_transfer_to_unseen_appointments() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let exp = Experiment::train(&memory, &brain, TRANSFERS, 31).unwrap();
        let [full, _, _, total, without_prior] = audit(&exp, TRANSFER_HOLDOUT, false);
        assert_eq!(full, total);
        assert!(without_prior < full);
    }
}
