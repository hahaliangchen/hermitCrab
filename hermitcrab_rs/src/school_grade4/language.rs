//! Online 3D token pools and local, zero-softmax QK attention over punctuation-delimited views.
use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::{dot3, norm3, unit3, FastRng};
use crate::school_grade1::{
    add3, scale3, sub3, tokenize_school_text, Grade1StudentBrain, OnionLayer, ProbeSample,
};

pub(super) const GRAD_LIMIT: f64 = 1e-7;
const MIN_DOCUMENTS: usize = 3;

pub(super) fn relu_square(x: f64) -> f64 {
    x.max(0.0).powi(2)
}

#[derive(Clone)]
pub(super) struct TextInput {
    views: [BTreeSet<String>; 3],
    query: BTreeSet<String>,
    shared: [f64; 3],
}

fn tokens(text: &str) -> BTreeSet<String> {
    tokenize_school_text(text)
        .into_iter()
        .filter(|t| !t.bytes().all(|c| c.is_ascii_digit()))
        .collect()
}

fn split<'a>(text: &'a str, delimiters: &[char]) -> Vec<&'a str> {
    text.split(delimiters)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

impl TextInput {
    fn new(views: [String; 3], query: &str) -> Self {
        let views = views.map(|v| tokens(&v));
        let query = tokens(query);
        // Sparse dot product over the local token coordinates; novel shared tokens need no trained ID.
        let shared = views.each_ref().map(|v| {
            let cosine = (v.len() as f64 * query.len() as f64).sqrt().max(1.0);
            v.intersection(&query).count() as f64 / cosine
        });
        Self {
            views,
            query,
            shared,
        }
    }

    pub(super) fn reading(story: &str, hypothesis: &str) -> Self {
        let sentences = split(story, &['。', '！', '？', '；', '!', '?', ';']);
        let first = sentences.first().copied().unwrap_or_default();
        let second = sentences.get(1).copied().unwrap_or_default();
        let rest = sentences.get(2..).unwrap_or_default().join("。");
        Self::new([first.into(), second.into(), rest], hypothesis)
    }

    pub(super) fn problem(problem: &str) -> Self {
        let clauses = split(problem, &['，', ',', '；', ';', '。', '？', '?']);
        let (last, setup) = clauses.split_last().map_or(("", &[][..]), |(l, s)| (*l, s));
        let (first, middle) = setup.split_first().map_or(("", &[][..]), |(f, m)| (*f, m));
        Self::new([first.into(), middle.join("，"), last.into()], last)
    }

    pub(super) fn first_operation(problem: &str) -> Self {
        let clauses = split(problem, &['，', ',', '；', ';', '。', '？', '?']);
        let mut literals = 0;
        for (i, clause) in clauses.iter().enumerate() {
            let count = super::number_literals(clause).len();
            if literals == 2 && count != 0 {
                return Self::problem(&format!(
                    "{}，{}",
                    clauses[..i].join("，"),
                    clauses.last().unwrap_or(&"")
                ));
            }
            literals += count;
        }
        Self::problem(problem)
    }

    fn terms(&self) -> impl Iterator<Item = &str> {
        self.views
            .iter()
            .flat_map(|view| view.iter())
            .chain(self.query.iter())
            .map(String::as_str)
    }
}

#[derive(Default)]
struct Token {
    documents: usize,
    weight: [f64; 3],
}

#[derive(Default)]
pub(super) struct Encoder {
    bank: BTreeMap<String, Token>,
    frozen: bool,
}

fn seed(term: &str) -> [f64; 3] {
    let h = term.bytes().fold(0xcbf29ce484222325_u64, |h, byte| {
        (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    let mut rng = FastRng::new(h);
    scale3(
        unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
        0.12,
    )
}

struct Pool<'a> {
    terms: Vec<&'a str>,
    vector: [f64; 3],
    denominator: f64,
}

impl<'a> Pool<'a> {
    fn scatter(&self, upstream: [f64; 3], out: &mut BTreeMap<&'a str, [f64; 3]>) {
        let delta = scale3(
            sub3(upstream, scale3(self.vector, dot3(upstream, self.vector))),
            1.0 / self.denominator,
        );
        for &term in &self.terms {
            let gradient = out.entry(term).or_default();
            *gradient = add3(*gradient, delta);
        }
    }
}

struct Encoded<'a> {
    x: [f64; 9],
    keys: [Pool<'a>; 3],
    query: Pool<'a>,
    alignment: [f64; 3],
}

impl Encoder {
    fn observe(&mut self, input: &TextInput) {
        assert!(!self.frozen);
        for t in input.terms().collect::<BTreeSet<_>>() {
            let entry = self.bank.entry(t.into()).or_default();
            entry.documents += 1;
            if entry.documents == MIN_DOCUMENTS {
                entry.weight = seed(t);
            }
        }
    }

    fn pool<'a>(&self, words: &'a BTreeSet<String>) -> Pool<'a> {
        let mut terms = Vec::new();
        let mut sum = [0.0; 3];
        for word in words {
            if let Some(t) = self.bank.get(word).filter(|t| t.documents >= MIN_DOCUMENTS) {
                sum = add3(sum, t.weight);
                terms.push(word.as_str());
            }
        }
        let denominator = (0.1 + dot3(sum, sum)).sqrt();
        Pool {
            terms,
            vector: scale3(sum, 1.0 / denominator),
            denominator,
        }
    }

    fn forward<'a>(&self, input: &'a TextInput) -> Encoded<'a> {
        let query = self.pool(&input.query);
        let keys = input.views.each_ref().map(|v| self.pool(v));
        let alignment =
            std::array::from_fn(|i| input.shared[i] + dot3(query.vector, keys[i].vector));
        let mut x = [0.0; 9];
        for (i, key) in keys.iter().enumerate() {
            let value = scale3(key.vector, 1.0 + relu_square(alignment[i]));
            x[i * 3..][..3].copy_from_slice(&value);
        }
        Encoded {
            x,
            keys,
            query,
            alignment,
        }
    }

    pub(super) fn features(&self, input: &TextInput) -> [f64; 9] {
        self.forward(input).x
    }

    fn gradients<'a>(cache: &Encoded<'a>, dx: [f64; 9]) -> BTreeMap<&'a str, [f64; 3]> {
        let mut out = BTreeMap::new();
        let mut dq = [0.0; 3];
        for (i, key) in cache.keys.iter().enumerate() {
            let upstream = [dx[3 * i], dx[3 * i + 1], dx[3 * i + 2]];
            let a = cache.alignment[i];
            let da = 2.0 * a.max(0.0) * dot3(upstream, key.vector);
            let dk = add3(
                scale3(upstream, 1.0 + relu_square(a)),
                scale3(cache.query.vector, da),
            );
            key.scatter(dk, &mut out);
            dq = add3(dq, scale3(key.vector, da));
        }
        cache.query.scatter(dq, &mut out);
        out
    }

    pub(super) fn cues(&self) -> String {
        let mut terms: Vec<_> = self
            .bank
            .iter()
            .filter(|(_, t)| t.documents >= MIN_DOCUMENTS)
            .collect();
        terms.sort_by(|a, b| {
            norm3(b.1.weight)
                .total_cmp(&norm3(a.1.weight))
                .then(a.0.cmp(b.0))
        });
        terms
            .iter()
            .take(10)
            .map(|(w, t)| format!("{w}({:.2})", norm3(t.weight)))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        self.bank
            .values()
            .flat_map(|t| t.weight.map(f64::to_bits))
            .chain([self.frozen.into()])
            .collect()
    }
}

pub(super) fn check_gradient(brain: &mut Grade1StudentBrain, input: &TextInput) -> f64 {
    let mut encoder = Encoder::default();
    // Synthetic coverage: activate the coordinates exercised by this finite-difference probe.
    for _ in 0..MIN_DOCUMENTS {
        encoder.observe(input);
    }
    let mut rng = FastRng::new(0x404);
    let idx = brain.layers.len();
    brain.layers.push(OnionLayer::new(
        (idx + 1) as u8,
        "gradient probe".into(),
        true,
        &mut rng,
    ));
    let cache = encoder.forward(input);
    let dx = brain.train_text_floor(idx, cache.x, 1, 0.0);
    let analytic = Encoder::gradients(&cache, dx);
    let loss = |enc: &Encoder| -brain.predict_layer(idx, enc.features(input)).1[1].ln();
    let eps = 1e-6;
    let mut max_error: f64 = 0.0;
    for (term, gradients) in analytic {
        for (axis, derivative) in gradients.into_iter().enumerate() {
            let base = encoder.bank[term].weight[axis];
            encoder.bank.get_mut(term).unwrap().weight[axis] = base + eps;
            let plus = loss(&encoder);
            encoder.bank.get_mut(term).unwrap().weight[axis] = base - eps;
            let minus = loss(&encoder);
            encoder.bank.get_mut(term).unwrap().weight[axis] = base;
            let err = ((plus - minus) / (2.0 * eps) - derivative).abs();
            max_error = max_error.max(if err.is_finite() { err } else { f64::INFINITY });
        }
    }
    brain.layers.pop();
    max_error
}

pub(super) fn teach(
    brain: &mut Grade1StudentBrain,
    name: &str,
    lessons: &[(TextInput, usize)],
    freeze_log: &mut super::audit::FreezeAudit,
) -> Result<(usize, Encoder), &'static str> {
    let mut encoder = Encoder::default();
    let idx = brain.layers.len();
    // Isolate the incoming course on its own floor; use the inherited 64x64 fuse to check old probes.
    let fuse: Vec<_> = (0..idx).map(|i| brain.eval_probes_on_layer(i)).collect();
    brain.layers.push(OnionLayer::new(
        (idx + 1) as u8,
        name.into(),
        true,
        &mut brain.rng,
    ));
    brain.split_count += 1;
    let mut documents = BTreeMap::new();
    for (input, _) in lessons {
        // Count repeated context once, retaining all questions about that same passage.
        documents
            .entry(input.views.clone())
            .or_insert_with(|| input.clone())
            .query
            .extend(input.query.clone());
    }
    for input in documents.values() {
        encoder.observe(input);
    }
    let pending = |brain: &Grade1StudentBrain, encoder: &Encoder| {
        lessons
            .iter()
            .enumerate()
            .filter_map(|(i, (input, label))| {
                (brain.predict_layer(idx, encoder.features(input)).0 != *label).then_some(i)
            })
            .collect::<Vec<_>>()
    };
    let pre = lessons.len() - pending(brain, &encoder).len();
    let mut misses: Vec<_> = (0..lessons.len()).collect();
    for sibling in 0..3 {
        for round in 0..240 {
            // Single-example updates; only the local floor/active token coordinates step.
            // Periodically rehearse the local lesson, not earlier grades or the exam.
            let attempts: Vec<_> = if round % 4 == 0 {
                (0..lessons.len()).collect()
            } else {
                std::mem::take(&mut misses)
            };
            for i in attempts {
                let (input, label) = &lessons[i];
                let cache = encoder.forward(input);
                let dx = brain.train_text_floor(idx, cache.x, *label, 0.09);
                if !encoder.frozen {
                    for (term, gradient) in Encoder::gradients(&cache, dx) {
                        let t = encoder.bank.get_mut(term).unwrap();
                        t.weight = sub3(t.weight, scale3(gradient, 0.12));
                    }
                }
            }
            misses = pending(brain, &encoder);
            if misses.is_empty() && round >= 24 {
                break;
            }
        }
        if misses.is_empty() || sibling == 2 {
            break;
        }
        brain.layers[idx].grow_horizontal_3d_sibling(&mut brain.rng);
        brain.horiz_growth_count += 1;
        encoder.frozen = true;
        freeze_log.record_frozen_cells(brain, idx);
    }
    encoder.frozen = true;
    brain.layers[idx].freeze_all();
    freeze_log.record_floor(brain, idx);
    if fuse
        .iter()
        .enumerate()
        .any(|(i, before)| before - brain.eval_probes_on_layer(i) > 0.05)
    {
        return Err("64x64 retention fuse tripped despite isolating the new floor");
    }
    for (input, label) in lessons {
        brain.mastered_probes.push(ProbeSample {
            x9: encoder.features(input),
            label: *label,
            course_layer: idx,
        });
    }
    println!(
        "[Training {name}] {pre}/{} -> {}/{} | {} | cues: {}",
        lessons.len(),
        lessons.len() - misses.len(),
        lessons.len(),
        brain.layers[idx].shape_tag(),
        encoder.cues()
    );
    Ok((idx, encoder))
}
