//! Diagnostic: can a relative, shared 3D representation recover the
//! pointers of validated heads? It cannot add or remove continuations.
use super::*;

fn product(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] * b[i])
}

#[derive(Clone)]
pub(super) struct Binding {
    // Per-word key and messages to occurrences on either side.
    words: BTreeMap<String, [Vector; 3]>,
    bias: Vector,
    legacy: bool,
    readouts: BTreeMap<Continuation, Vector>,
}

impl Binding {
    pub(super) fn direction(&self, kind: &Continuation) -> Option<Vector> {
        self.readouts.get(kind).copied()
    }
    fn messages(&self, tokens: &[Token]) -> Vec<[Vector; 3]> {
        tokens
            .iter()
            .map(|t| {
                let [k, l, r] = self.words.get(&t.text).copied().unwrap_or_default();
                if self.legacy {
                    [add3(add3(self.bias, k), scale3(t.raw, 0.02)), l, r]
                } else {
                    [k, l, r]
                }
            })
            .collect()
    }

    // The binder has its own learned basis. Read each occurrence separately.
    fn score(&self, m: &[[Vector; 3]], at: usize, head: Vector) -> f64 {
        let mut s = 0.;
        for (j, v) in m.iter().enumerate() {
            if j == at {
                continue;
            }
            let side = v[if j < at { 1 } else { 2 }];
            s += dot3(head, product(side, m[at][0]));
            if !self.legacy {
                s += dot3(head, product(side, self.bias));
            }
        }
        s
    }

    pub(super) fn fit_on(enc: &Encoder, verified: &[Field], seed: u64, raw: &[Story]) -> Self {
        let mut rng = FastRng::new(seed);
        let mut model = Self {
            words: BTreeMap::new(),
            bias: rand_unit3(&mut rng),
            legacy: verified.iter().all(|f| f.independent.is_none()),
            readouts: BTreeMap::new(),
        };
        let mut examples = Vec::new();
        let mut copied = BTreeSet::new();
        for s in raw {
            let tokens = enc.encode(s.event, false);
            for field in verified {
                if let Continuation::Span(..) = field.kind {
                    if let Some((i, _)) = field.predict(&tokens) {
                        // Both views of every retained pointer already matched
                        // observed text. No output strings enter the inputs.
                        model
                            .readouts
                            .entry(field.kind.clone())
                            .or_insert_with(|| rand_unit3(&mut rng));
                        copied.insert(tokens[i].text.clone());
                        examples.push((tokens.clone(), &field.kind, i));
                    }
                }
            }
        }
        Self::train(model, examples, copied, rng)
    }

    // Use only caller-supplied literal bindings. Replaying a masked
    // experiment must not call the ordinary fit() on the full stories.
    pub(super) fn from_observations(
        examples: Vec<(Vec<Token>, &Continuation, usize)>,
        seed: u64,
    ) -> Self {
        let mut rng = FastRng::new(seed);
        let mut model = Self {
            words: BTreeMap::new(),
            bias: rand_unit3(&mut rng),
            legacy: false,
            readouts: BTreeMap::new(),
        };
        let mut copied = BTreeSet::new();
        for (tokens, kind, i) in &examples {
            model
                .readouts
                .entry((*kind).clone())
                .or_insert_with(|| rand_unit3(&mut rng));
            copied.insert(tokens[*i].text.clone());
        }
        Self::train(model, examples, copied, rng)
    }

    fn train(
        mut model: Self,
        mut examples: Vec<(Vec<Token>, &Continuation, usize)>,
        copied: BTreeSet<String>,
        mut rng: FastRng,
    ) -> Self {
        let rate = 0.025;
        for _ in 0..100 {
            let mut worst = 0.0_f64;
            for i in (1..examples.len()).rev() {
                let j = rng.next_u64() as usize % (i + 1);
                examples.swap(i, j);
            }
            for (tokens, kind, target) in &examples {
                let m = model.messages(tokens);
                let head = model.readouts[*kind];
                let mut dh = [0.0; 3];
                let mut gradient = vec![[[0.0; 3]; 3]; m.len()];
                for (i, row) in m.iter().enumerate() {
                    let error = model.score(&m, i, head) - f64::from(i == *target);
                    worst = worst.max(error.abs());
                    let delta = rate * error.clamp(-1.0, 1.0);
                    for (j, v) in m.iter().enumerate() {
                        if j == i {
                            continue;
                        }
                        let side = if j < i { 1 } else { 2 };
                        gradient[i][0] =
                            add3(gradient[i][0], scale3(product(head, v[side]), delta));
                        for key in
                            std::iter::once(row[0]).chain((!model.legacy).then_some(model.bias))
                        {
                            dh = add3(dh, scale3(product(v[side], key), delta));
                            gradient[j][side] =
                                add3(gradient[j][side], scale3(product(head, key), delta));
                        }
                    }
                }
                *model.readouts.get_mut(*kind).unwrap() = sub3(head, dh);
                for (t, g) in tokens.iter().zip(gradient) {
                    model.bias = sub3(model.bias, g[0]);
                    // Prevent memorizing individual fillers. Keep the same
                    // position and shared key as for a new word.
                    if copied.contains(&t.text) {
                        continue;
                    }
                    let w = model.words.entry(t.text.clone()).or_default();
                    for j in 0..3 {
                        w[j] = sub3(w[j], g[j]);
                    }
                }
            }
            if worst < 0.05 {
                break;
            }
        }
        model
    }

    pub(super) fn locate(
        &self,
        tokens: &[Token],
        kind: &Continuation,
        candidates: &BTreeSet<usize>,
    ) -> Option<usize> {
        let head = *self.readouts.get(kind)?;
        let m = self.messages(tokens);
        let (i, score) = m
            .iter()
            .enumerate()
            .filter(|(i, _)| candidates.contains(i))
            .map(|(i, _)| (i, relu2(self.score(&m, i, head))))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        (score > 0.25).then_some(i)
    }
}
