//! Online 3D token pools and local, zero-softmax QK attention over punctuation-delimited views.
use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::{dot3, norm3, unit3, FastRng};
use crate::school_grade1::{
    add3, scale3, sub3, tokenize_school_text, Grade1StudentBrain, OnionLayer, ProbeSample,
    PureSensoryOrgan3,
};

use super::sensory_textbooks::DocumentFrequency;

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
    sensory: [f64; 3],
    query_sensory: f64,
    reading: bool,
    rarity: BTreeMap<String, f64>,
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
            sensory: [0.0; 3],
            query_sensory: 0.0,
            reading: false,
            rarity: BTreeMap::new(),
        }
    }

    pub(super) fn reading(story: &str, hypothesis: &str) -> Self {
        let sentences = split(story, &['。', '！', '？', '；', '!', '?', ';']);
        let first = sentences.first().copied().unwrap_or_default();
        let second = sentences.get(1).copied().unwrap_or_default();
        let rest = sentences.get(2..).unwrap_or_default().join("。");
        let mut input = Self::new([first.into(), second.into(), rest], hypothesis);
        input.reading = true;
        input.update_reading_overlap();
        input
    }

    fn update_reading_overlap(&mut self) {
        self.shared = std::array::from_fn(|i| {
            let hits = self
                .query
                .intersection(&self.views[i])
                .map(|token| {
                    // Shared background among the local sentences carries less binding evidence.
                    let frequency = self
                        .views
                        .iter()
                        .filter(|v| v.contains(token.as_str()))
                        .count();
                    let rarity = self.rarity.get(token).copied().unwrap_or(1.0);
                    rarity * token.chars().count() as f64 / frequency as f64
                })
                .sum::<f64>();
            hits / self.query.len().max(1) as f64
        });
    }

    pub(super) fn with_document_frequency(mut self, frequency: &DocumentFrequency) -> Self {
        self.rarity = self
            .terms()
            .map(|term| (term.to_owned(), frequency.weight(term)))
            .collect();
        self.update_reading_overlap();
        self
    }

    pub(super) fn reading_with_sensory(
        story: &str,
        hypothesis: &str,
        organ3: &PureSensoryOrgan3,
    ) -> Self {
        let sentences = split(story, &['。', '！', '？', '；', '!', '?', ';']);
        let first = sentences.first().copied().unwrap_or_default();
        let second = sentences.get(1).copied().unwrap_or_default();
        let rest = sentences.get(2..).unwrap_or_default().join("。");
        let mut input = Self::reading(story, hypothesis);
        input.sensory = [
            super::sensory_commonsense::sentence_sensory_polarity(organ3, first),
            super::sensory_commonsense::sentence_sensory_polarity(organ3, second),
            super::sensory_commonsense::sentence_sensory_polarity(organ3, &rest),
        ];
        input.query_sensory =
            super::sensory_commonsense::sentence_sensory_polarity(organ3, hypothesis);
        input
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
    terms: Vec<(&'a str, f64)>,
    vector: [f64; 3],
    denominator: f64,
}

impl<'a> Pool<'a> {
    fn scatter(&self, upstream: [f64; 3], out: &mut BTreeMap<&'a str, [f64; 3]>) {
        let delta = scale3(
            sub3(upstream, scale3(self.vector, dot3(upstream, self.vector))),
            1.0 / self.denominator,
        );
        for &(term, rarity) in &self.terms {
            let gradient = out.entry(term).or_default();
            *gradient = add3(*gradient, scale3(delta, rarity));
        }
    }
}

struct Encoded<'a> {
    x: [f64; 9],
    keys: [Pool<'a>; 3],
    query: Pool<'a>,
    alignment: [f64; 3],
    focus: Option<[f64; 2]>,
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

    fn pool<'a>(
        &self,
        words: &'a BTreeSet<String>,
        rarity: Option<&BTreeMap<String, f64>>,
    ) -> Pool<'a> {
        let mut terms = Vec::new();
        let mut sum = [0.0; 3];
        for word in words {
            if let Some(t) = self.bank.get(word).filter(|t| t.documents >= MIN_DOCUMENTS) {
                let w = rarity
                    .and_then(|weights| weights.get(word))
                    .copied()
                    .unwrap_or(1.0);
                sum = add3(sum, scale3(t.weight, w));
                terms.push((word.as_str(), w));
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
        let rarity = input.reading.then_some(&input.rarity);
        let query = self.pool(&input.query, rarity);
        let keys = input.views.each_ref().map(|v| self.pool(v, rarity));
        if input.reading {
            // Sparse QK acts before the dense semantic pools. Squared positive mass puts the
            // hypothesis-linked side in slot L and its contrast in slot M regardless of order.
            let mass = [relu_square(input.shared[0]), relu_square(input.shared[1])];
            let focus = if mass[0] + mass[1] > 0.0 {
                mass.map(|w| w / (mass[0] + mass[1]))
            } else {
                [0.5; 2]
            };
            let mix =
                |w: [f64; 2]| add3(scale3(keys[0].vector, w[0]), scale3(keys[1].vector, w[1]));
            let matched = mix(focus);
            let contrast = sub3(mix([focus[1], focus[0]]), keys[2].vector);
            // Decoupled Organ 3 sensory polarity routed by the exact same ReLU^2 hero focus!
            // When Organ 3 is empty (all 0.0), this reduces identically to `input.shared`.
            let pol_matched = focus[0] * input.sensory[0] + focus[1] * input.sensory[1];
            let pol_contrast = focus[1] * input.sensory[0] + focus[0] * input.sensory[1];
            let pol_outcome = input.sensory[2];
            let residual = [
                input.shared[0] + 0.85 * pol_matched,
                input.shared[1] + 0.85 * pol_contrast,
                input.shared[2]
                    + 0.85 * (pol_outcome * input.query_sensory)
                    + 0.45 * (pol_matched * input.query_sensory),
            ];
            let x = [matched, contrast, residual].concat().try_into().unwrap();
            return Encoded {
                x,
                keys,
                query,
                alignment: [0.0; 3],
                focus: Some(focus),
            };
        }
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
            focus: None,
        }
    }

    pub(super) fn features(&self, input: &TextInput) -> [f64; 9] {
        self.forward(input).x
    }

    fn gradients<'a>(cache: &Encoded<'a>, dx: [f64; 9]) -> BTreeMap<&'a str, [f64; 3]> {
        let mut out = BTreeMap::new();
        if let Some([a, b]) = cache.focus {
            let left = [dx[0], dx[1], dx[2]];
            let mid = [dx[3], dx[4], dx[5]];
            // Routing depends only on discrete sparse tokens, not on any learned weights.
            cache.keys[0].scatter(add3(scale3(left, a), scale3(mid, b)), &mut out);
            cache.keys[1].scatter(add3(scale3(left, b), scale3(mid, a)), &mut out);
            cache.keys[2].scatter(scale3(mid, -1.0), &mut out);
            return out;
        }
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

/// Operand roles use number-free clause text. Comparing two scores from the same
/// 3D readout makes the model equivariant to swapping the candidate clauses.
#[derive(Clone)]
pub(super) struct RoleInput([BTreeSet<String>; 2]);

impl RoleInput {
    pub(super) fn from_problem(raw: &str) -> Option<Self> {
        let mut windows = Vec::new();
        for clause in split(raw, &['，', ',', '；', ';', '。', '？', '?', '！', '!']) {
            let quantities = super::number_spans(clause);
            let mut start = 0;
            for (i, literal) in quantities.iter().enumerate() {
                let end = quantities.get(i + 1).map_or(clause.len(), |next| {
                    // When several quantities share a clause, split the intervening context
                    // at a UTF-8 boundary instead of giving both the same bag of words.
                    let gap_start = literal.end;
                    let gap_end = next.start;
                    let middle = clause[gap_start..gap_end].chars().count().div_ceil(2);
                    gap_start
                        + clause[gap_start..gap_end]
                            .chars()
                            .take(middle)
                            .map(char::len_utf8)
                            .sum::<usize>()
                });
                windows.push(tokens(&clause[start..end]));
                start = end;
            }
        }
        let mut windows = windows.into_iter();
        Some(Self([windows.next()?, windows.next()?]))
    }
}

pub(super) struct QuantityRoles {
    encoder: Encoder,
    axis: [f64; 3],
}

impl QuantityRoles {
    fn new() -> Self {
        Self {
            encoder: Encoder::default(),
            axis: [0.18, -0.11, 0.24],
        }
    }

    fn observe(&mut self, input: &RoleInput) {
        assert!(!self.encoder.frozen);
        for term in input.0[0].union(&input.0[1]) {
            let entry = self.encoder.bank.entry(term.clone()).or_default();
            entry.documents += 1;
            if entry.documents == MIN_DOCUMENTS {
                entry.weight = seed(term);
            }
        }
    }

    fn difference<'a>(&self, input: &'a RoleInput) -> ([Pool<'a>; 2], [f64; 3]) {
        let pools = input.0.each_ref().map(|v| self.encoder.pool(v, None));
        let d = sub3(pools[0].vector, pools[1].vector);
        (pools, d)
    }

    fn loss_gradient<'a>(
        &self,
        input: &'a RoleInput,
        dividend: usize,
    ) -> (f64, [f64; 3], BTreeMap<&'a str, [f64; 3]>) {
        let (pools, d) = self.difference(input);
        let sign = if dividend == 0 { 1.0 } else { -1.0 };
        let margin = sign * dot3(self.axis, d);
        let loss = (-margin).max(0.0) + (-margin.abs()).exp().ln_1p();
        let dm = -sign / (1.0 + margin.exp());
        let mut words = BTreeMap::new();
        pools[0].scatter(scale3(self.axis, dm), &mut words);
        pools[1].scatter(scale3(self.axis, -dm), &mut words);
        (loss, scale3(d, dm), words)
    }

    pub(super) fn dividend(&self, input: &RoleInput) -> Option<usize> {
        let margin = dot3(self.axis, self.difference(input).1);
        (margin.is_finite() && margin.abs() > 1e-12).then_some(usize::from(margin < 0.0))
    }

    pub(super) fn teach(lessons: &[(&str, usize)]) -> Result<Self, &'static str> {
        let mut model = Self::new();
        let lessons = lessons
            .iter()
            .map(|&(raw, label)| {
                Ok((
                    RoleInput::from_problem(raw).ok_or("missing quantity in role lesson")?,
                    label,
                ))
            })
            .collect::<Result<Vec<_>, &str>>()?;
        for (input, _) in &lessons {
            model.observe(input);
        }
        for _ in 0..160 {
            for (input, label) in &lessons {
                let (_, axis, words) = model.loss_gradient(input, *label);
                model.axis = sub3(model.axis, scale3(axis, 0.10));
                for (term, g) in words {
                    let w = &mut model.encoder.bank.get_mut(term).unwrap().weight;
                    *w = sub3(*w, scale3(g, 0.10));
                }
            }
        }
        let mastered = lessons
            .iter()
            .filter(|(i, label)| model.dividend(i) == Some(*label))
            .count();
        println!(
            "[Training C16 quantity roles] {mastered}/{} | cues: {}",
            lessons.len(),
            model.encoder.cues()
        );
        model.encoder.frozen = true;
        Ok(model)
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        self.axis
            .into_iter()
            .map(f64::to_bits)
            .chain(self.encoder.bits())
            .collect()
    }

    pub(super) fn check_gradient() -> f64 {
        let mut model = Self::new();
        let input = RoleInput::from_problem("采购18枝蜡笔，合计54元，每枝多少钱？").unwrap();
        for _ in 0..MIN_DOCUMENTS {
            model.observe(&input);
        }
        let eps = 1e-6;
        let check = |eval: &mut dyn FnMut(f64) -> f64, derivative: f64| {
            let err: f64 = ((eval(eps) - eval(-eps)) / (2.0 * eps) - derivative).abs();
            eval(0.0);
            if err.is_finite() {
                err
            } else {
                f64::INFINITY
            }
        };
        let mut max: f64 = 0.0;
        for label in 0..2 {
            let (_, axis, words) = model.loss_gradient(&input, label);
            for (i, derivative) in axis.into_iter().enumerate() {
                let base = model.axis[i];
                max = max.max(check(
                    &mut |h| {
                        model.axis[i] = base + h;
                        model.loss_gradient(&input, label).0
                    },
                    derivative,
                ));
            }
            for (term, axes) in words {
                for (i, derivative) in axes.into_iter().enumerate() {
                    let base = model.encoder.bank[term].weight[i];
                    max = max.max(check(
                        &mut |h| {
                            model.encoder.bank.get_mut(term).unwrap().weight[i] = base + h;
                            model.loss_gradient(&input, label).0
                        },
                        derivative,
                    ));
                }
            }
        }
        max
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
    parent: usize,
    peer: Option<usize>,
    lessons: &[(TextInput, usize)],
    freeze_log: &mut super::audit::FreezeAudit,
) -> Result<(usize, Encoder), &'static str> {
    let mut encoder = Encoder::default();
    let idx = brain.layers.len();
    assert!(parent < idx && brain.layers[parent].frozen);
    assert!(peer.is_none_or(|i| i < idx && brain.layers[i].frozen));
    // Isolate the incoming course on its own floor; use the inherited 64x64 fuse to check old probes.
    let fuse: Vec<_> = (0..idx).map(|i| brain.eval_probes_on_layer(i)).collect();
    brain.layers.push(OnionLayer::with_edges(
        idx,
        name.into(),
        Some(parent),
        peer,
        &mut brain.rng,
    ));
    // Mitosis in one subject must not advance another subject's initialization stream.
    let mut sibling_rng = FastRng::new(brain.rng.clone().next_u64());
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
        brain.layers[idx].grow_horizontal_3d_sibling(&mut sibling_rng);
        brain.horiz_growth_count += 1;
        encoder.frozen = true;
        freeze_log.record_frozen_cells(brain, idx);
    }
    encoder.frozen = true;
    brain.layers[idx].freeze_all();
    freeze_log.record_floor(brain, idx);
    if peer.is_some() {
        let open = lessons
            .iter()
            .filter(|(x, _)| brain.cross_gate_on(idx, encoder.features(x)))
            .count();
        let max_weight = brain.layers[idx]
            .cells
            .iter()
            .flat_map(|cell| cell.w_cross.iter().flatten().map(|w| w.abs()))
            .fold(0.0, f64::max);
        println!(
            "[Floor cross {name}] open={open}/{} | max |W_cross|={max_weight:.6}",
            lessons.len()
        );
    }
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
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unseen_entities_retain_sentence_binding_without_any_learned_values() {
        let enc = Encoder::default();
        let story = "辛夭在山脚歇息。冉禾朝洞口张望。随后有人打开窗。";
        let a = enc.features(&TextInput::reading(story, "辛夭是否停留"));
        let b = enc.features(&TextInput::reading(story, "冉禾是否停留"));
        assert_eq!(&a[..6], &[0.0; 6]);
        assert_eq!(&b[..6], &[0.0; 6]);
        assert!(a[6] > a[7]);
        assert!(b[7] > b[6]);
    }

    #[test]
    fn dividend_follows_context_when_clauses_or_magnitudes_are_swapped() {
        assert!(QuantityRoles::check_gradient() < GRAD_LIMIT);
        let roles = QuantityRoles::teach(super::super::curriculum::DIVISION_ROLES).unwrap();
        let select = |raw| roles.dividend(&RoleInput::from_problem(raw).unwrap());
        assert_eq!(select("买了15包糖，共花了255元，每包多少元？"), Some(1));
        assert_eq!(select("共花了255元，买了15包糖，每包多少元？"), Some(0));
        assert_eq!(select("买了255包糖，共花了15元，每包多少元？"), Some(1));
        assert_eq!(select("一处有5株，一处有7株，各有多少株？"), None);
    }
}
