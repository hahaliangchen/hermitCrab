//! Each occurrence owns a variable-length list of 3D operands. Reuse the
//! same positional 3x3 block for every pair in that cell of the 81x81.
//! The nonlinearity is inside the pair loop. No pooled token states.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Frame {
    Raw,
    Memory,
    Peer(usize),
    // A different sentence at this exact lexical address, modulated by
    // its own question-conditioned activation.
    Reading,
    Room(usize),
    Ground(usize),
    Binding(usize),
    Field(usize, usize),
}

#[derive(Clone, Default)]
pub(super) struct Projections {
    index: BTreeMap<Frame, usize>,
    maps: Vec<Matrix>,
    // Shared part of every position block, also learned by the short
    // examples. Positions with no observations have no private correction.
    shared: Matrix,
}

// A frame selects a linear change of coordinates only. No bias or embedding
// for a frame id. A zero message cannot signal which readout emitted it.
fn initial(frame: Frame) -> Matrix {
    let scale = match frame {
        Frame::Raw | Frame::Ground(_) | Frame::Room(_) | Frame::Memory | Frame::Peer(_) => 0.05,
        _ => 0.18,
    };
    [[scale, 0., 0.], [0., scale, 0.], [0., 0., scale]]
}

#[derive(Clone, Copy, Debug)]
enum Atom {
    Query,
    Learned(usize),
    External(Frame, Vector),
}

struct Bundle {
    atoms: Vec<Atom>,
    ranges: Vec<std::ops::Range<usize>>,
}

impl Bundle {
    fn new(field: &Field, tokens: &[Token], hidden: Option<&BTreeSet<String>>) -> Self {
        let mut atoms = Vec::new();
        let mut ranges = Vec::new();
        for token in tokens {
            let start = atoms.len();
            atoms.push(Atom::Query);
            atoms.push(Atom::External(Frame::Raw, token.raw));
            for &(room, v) in &token.prior {
                atoms.push(Atom::External(Frame::Room(room), v));
            }
            for &(slot, v) in &token.grounded {
                atoms.push(Atom::External(Frame::Ground(slot), v));
            }
            if let Some((v, peer)) = token.memory {
                atoms.push(Atom::External(Frame::Memory, v));
                if let Some(id) = peer {
                    atoms.push(Atom::External(Frame::Peer(id), v));
                }
            }
            for u in token.units() {
                if matches!(&u, Unit::Lexeme(w) if hidden.is_some_and(|s| s.contains(w))) {
                    continue;
                }
                if let Some(&id) = field.index.get(&u) {
                    atoms.push(Atom::Learned(id));
                }
            }
            for edge in &token.incoming {
                // Only this source direction was used to fit this rotation.
                // Never rotate an earlier message or a lexical residual.
                let v = mat3x3_mul_vec3(&edge.rotation, tokens[edge.source].raw);
                atoms.push(Atom::External(edge.frame, scale3(v, edge.gain)));
            }
            ranges.push(start..atoms.len());
        }
        Self { atoms, ranges }
    }

    fn values(&self, field: &Field, p: &Projections) -> Vec<Vector> {
        self.atoms
            .iter()
            .map(|&a| match a {
                Atom::Query => field.key_bias,
                Atom::Learned(id) => field.weights[id],
                Atom::External(frame, v) => {
                    let map = p
                        .index
                        .get(&frame)
                        .map(|&i| p.maps[i])
                        .unwrap_or_else(|| initial(frame));
                    mat3x3_mul_vec3(&map, v)
                }
            })
            .collect()
    }
}

// Center ReLU² so a zero operand contributes exactly zero while preserving
// the derivative at a cold (zero) block. Outer threshold remains unchanged.
const OFFSET: f64 = 0.5;
#[inline]
fn cell(w: &Matrix, keys: &[Vector], sources: &[Vector]) -> f64 {
    let mut score = 0.;
    for &v in sources {
        let q = mat3x3_mul_vec3(w, v);
        for &k in keys {
            score += relu2(OFFSET + dot3(k, q)) - OFFSET * OFFSET;
        }
    }
    score
}

// A reading switch uses only the question's first key row. Extra operands
// occur strictly AFTER the question. The contribution of one such operand
// with gain g is a sum of centered ReLU² terms with arguments OFFSET + g*z.
// Keeping the individual z values gives both exact derivatives and bounds.
pub(super) struct Response(Vec<f64>);

impl Response {
    pub(super) fn value(&self, gain: f64) -> f64 {
        self.0
            .iter()
            .map(|&z| relu2(OFFSET + gain * z) - OFFSET * OFFSET)
            .sum()
    }
    pub(super) fn derivative(&self, gain: f64) -> f64 {
        self.0
            .iter()
            .map(|&z| 2. * z * (OFFSET + gain * z).max(0.))
            .sum()
    }
    pub(super) fn bounds(&self) -> (f64, f64) {
        // Each term is monotone on [0,1], though their sum need not be.
        self.0.iter().fold((0., 0.), |(lo, hi), &z| {
            let end = relu2(OFFSET + z) - OFFSET * OFFSET;
            (lo + end.min(0.), hi + end.max(0.))
        })
    }
}

pub(super) fn reading_response(field: &Field, tokens: &[Token], at: usize) -> Response {
    assert!(at > 0 && tokens[at].incoming.is_empty());
    let p = field.independent.as_ref().unwrap();
    let first = Bundle::new(field, &tokens[..1], None);
    let keys = first.values(field, p);
    let map = p
        .index
        .get(&Frame::Reading)
        .map(|&i| p.maps[i])
        .unwrap_or_else(|| initial(Frame::Reading));
    let w = field.blocks[0].get(at).unwrap_or(&p.shared);
    let q = mat3x3_mul_vec3(w, mat3x3_mul_vec3(&map, tokens[at].raw));
    Response(keys.into_iter().map(|k| dot3(k, q)).collect())
}

fn block(mut private: Matrix, shared: &Matrix) -> Matrix {
    for a in 0..3 {
        for b in 0..3 {
            private[a][b] += shared[a][b];
        }
    }
    private
}

fn outer(w: &mut Matrix, a: Vector, b: Vector) {
    for i in 0..3 {
        for j in 0..3 {
            w[i][j] += a[i] * b[j];
        }
    }
}

fn inputs(r: &std::ops::Range<usize>) -> std::ops::Range<usize> {
    // The readout's learned query is a separate key, never a source word.
    r.start + 1..r.end
}

// Exact differential of one pre-threshold score with respect to just
// the active private row. The shared fallback and the operand spaces
// remain unchanged. Flatten only parameters of the same workbench row.
pub(super) fn row_gradient(
    field: &Field,
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
    at: usize,
) -> Option<(f64, Vec<f64>)> {
    let p = field.independent.as_ref()?;
    let blocks = field.blocks.get(at)?;
    let bundle = Bundle::new(field, tokens, hidden);
    if bundle.ranges.len() > blocks.len() {
        return None;
    }
    let x = bundle.values(field, p);
    let keys = &x[bundle.ranges.get(at)?.clone()];
    let mut grad = vec![0.; blocks.len() * 9];
    let mut score = 0.;
    for (j, r) in bundle.ranges.iter().enumerate() {
        let w = &blocks[j];
        let mut dw = [[0.; 3]; 3];
        for &v in &x[inputs(r)] {
            let q = mat3x3_mul_vec3(w, v);
            for &k in keys {
                let z = OFFSET + dot3(k, q);
                score += relu2(z) - OFFSET * OFFSET;
                outer(&mut dw, scale3(k, 2. * z.max(0.)), v);
            }
        }
        for (dst, g) in grad[j * 9..].iter_mut().zip(dw.into_iter().flatten()) {
            *dst = g;
        }
    }
    Some((score, grad))
}

fn step(
    field: &mut Field,
    p: &mut Projections,
    wb: &mut Matrix81Workbench,
    bundle: &Bundle,
    y: &[f64],
    rate: f64,
) -> f64 {
    let x = bundle.values(field, p);
    let mut dx = vec![[0.; 3]; x.len()];
    let mut ds = [[0.; 3]; 3];
    let mut worst = 0.0_f64;
    for (i, &target) in y.iter().enumerate() {
        let keys = bundle.ranges[i].clone();
        let mut score = 0.;
        for (j, r) in bundle.ranges.iter().enumerate() {
            score += cell(
                &block(wb.slice_3x3(i, j), &p.shared),
                &x[keys.clone()],
                &x[inputs(r)],
            );
        }
        let error = score - target;
        worst = worst.max(error.abs());
        let delta = rate * error.clamp(-1., 1.);
        for (j, r) in bundle.ranges.iter().enumerate() {
            let w = block(wb.slice_3x3(i, j), &p.shared);
            let wt = mat3x3_transpose(&w);
            let mut dw = [[0.; 3]; 3];
            for b in inputs(r) {
                let q = mat3x3_mul_vec3(&w, x[b]);
                let mut dq = [0.; 3];
                for a in keys.clone() {
                    let d = delta * 2. * (OFFSET + dot3(x[a], q)).max(0.);
                    dx[a] = add3(dx[a], scale3(q, d));
                    dq = add3(dq, scale3(x[a], d));
                }
                dx[b] = add3(dx[b], mat3x3_mul_vec3(&wt, dq));
                outer(&mut dw, dq, x[b]);
            }
            for a in 0..3 {
                for b in 0..3 {
                    wb.weights[3 * i + a][3 * j + b] -= 0.045 * dw[a][b];
                    ds[a][b] += dw[a][b];
                }
            }
        }
    }
    // All accumulations below are derivatives of the same parameter.
    for a in 0..3 {
        for b in 0..3 {
            p.shared[a][b] -= 0.045 * ds[a][b] / (y.len() * bundle.ranges.len()) as f64;
        }
    }
    for (&atom, d) in bundle.atoms.iter().zip(dx) {
        match atom {
            Atom::Query => field.key_bias = sub3(field.key_bias, scale3(d, 0.025)),
            Atom::Learned(id) => field.weights[id] = sub3(field.weights[id], scale3(d, 0.025)),
            Atom::External(frame, v) => {
                let rate = if matches!(
                    frame,
                    Frame::Raw | Frame::Ground(_) | Frame::Room(_) | Frame::Memory | Frame::Peer(_)
                ) {
                    0.0005
                } else {
                    0.01
                };
                outer(&mut p.maps[p.index[&frame]], scale3(d, -rate), v);
            }
        }
    }
    worst
}

// Keep the private 81x81 blocks, shuffled example order and PRNG across
// checkpoints. The inference snapshot in field.blocks already includes S.
pub(super) struct Practice {
    wb: Matrix81Workbench,
    order: Vec<usize>,
    rng: FastRng,
    previous: bool,
}

impl Practice {
    pub(super) fn new(examples: &[(Vec<Token>, Vec<Token>, &Story)], rng: FastRng) -> Self {
        Self {
            wb: Matrix81Workbench::new(examples.iter().map(|e| e.0.len()).max().unwrap_or(0)),
            order: (0..examples.len()).collect(),
            rng,
            previous: false,
        }
    }
}

pub(super) fn fit(
    field: &mut Field,
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    rng: &mut FastRng,
) {
    let mut state = Practice::new(examples, rng.clone());
    let epochs = (9600 / examples.len().max(1)).max(2);
    practice(field, examples, enc, &mut state, 0..epochs, epochs);
    *rng = state.rng;
}

pub(super) fn practice(
    field: &mut Field,
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    state: &mut Practice,
    span: std::ops::Range<usize>,
    epochs: usize,
) {
    train(field, examples, enc, state, span, epochs, None)
}

// A latent switch gets a scalar activation from the observed split,
// without manufacturing a continuation or consulting a story's text.
pub(super) fn switch(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
) -> Field {
    switch_for_epochs(examples, enc, labels, seed, switch_epochs(examples.len()))
}

pub(super) fn switch_epochs(size: usize) -> usize {
    (9600 / size.max(1)).max(2)
}

pub(super) fn switch_for_epochs(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
) -> Field {
    continue_switch(examples, enc, labels, seed, epochs, None)
}

// Start a new local workbench from an immutable earlier reader. Frame ids
// for rooms, peers and inferred tags are local to each course.
pub(super) fn continue_switch(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
    earlier: Option<&Field>,
) -> Field {
    assert!(epochs > 0);
    assert_eq!(examples.len(), labels.len());
    let (mut field, rng) =
        Field::initialize(Continuation::Sentence(String::new()), examples, enc, seed);
    let mut state = Practice::new(examples, rng);
    if let Some(old) = earlier {
        let previous = old
            .independent
            .as_ref()
            .expect("independent reading switch");
        let mut p = Projections {
            shared: previous.shared,
            ..Default::default()
        };
        for (&frame, &id) in &previous.index {
            if matches!(frame, Frame::Raw | Frame::Memory | Frame::Reading) {
                p.index.insert(frame, p.maps.len());
                p.maps.push(previous.maps[id]);
            }
        }
        field.key_bias = old.key_bias;
        let mut common = 0;
        for (unit, &id) in &field.index {
            if let Unit::Lexeme(_) | Unit::Source(_) = unit {
                if let Some(&from) = old.index.get(unit) {
                    field.weights[id] = old.weights[from];
                    common += usize::from(matches!(unit, Unit::Lexeme(_)));
                }
            }
        }
        // Inference blocks already include the shared correction.
        let width = state.wb.active_slots.min(old.blocks[0].len());
        for (j, w) in old.blocks[0][..width].iter().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    state.wb.weights[a][3 * j + b] = w[a][b] - p.shared[a][b];
                }
            }
        }
        println!(
            "启蒙继承 共同词形 {common} 位置块 {width} 共用投影 {}",
            p.maps.len()
        );
        field.independent = Some(p);
    }
    train(
        &mut field,
        examples,
        enc,
        &mut state,
        0..epochs,
        epochs,
        Some(labels),
    );
    field
}

fn train(
    field: &mut Field,
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    state: &mut Practice,
    span: std::ops::Range<usize>,
    epochs: usize,
    labels: Option<&[bool]>,
) {
    let mut p = field.independent.take().unwrap_or_default();
    let mut data = Vec::new();
    let mut width = 0;
    let mut rows = 0;
    for (tokens, anon, story) in examples {
        let views = [
            Bundle::new(field, tokens, None),
            Bundle::new(field, anon, Some(&enc.referents)),
        ];
        for view in &views {
            for &a in &view.atoms {
                if let Atom::External(frame, _) = a {
                    p.index.entry(frame).or_insert_with(|| {
                        p.maps.push(initial(frame));
                        p.maps.len() - 1
                    });
                }
            }
        }
        let y = match labels {
            Some(bits) => vec![f64::from(bits[data.len()])],
            None => field.targets(tokens, story),
        };
        width = width.max(tokens.len());
        rows = rows.max(y.len());
        data.push((views, y));
    }
    let Practice {
        wb,
        order,
        rng,
        previous,
    } = state;
    assert_eq!(width, wb.active_slots);
    assert_eq!(order.len(), data.len());
    for epoch in span {
        let rate = (2.0 * (epochs - epoch) as f64 / epochs as f64).min(1.);
        for i in (1..data.len()).rev() {
            let j = rng.next_u64() as usize % (i + 1);
            order.swap(i, j);
        }
        let mut worst = 0.0_f64;
        for &i in order.iter() {
            let (views, y) = &data[i];
            worst = worst.max(step(field, &mut p, wb, &views[epoch % 2], y, rate));
        }
        if *previous && worst < 0.05 {
            break;
        }
        *previous = worst < 0.05;
    }
    field.blocks = (0..rows)
        .map(|i| {
            (0..width)
                .map(|j| block(wb.slice_3x3(i, j), &p.shared))
                .collect()
        })
        .collect();
    field.independent = Some(p);
}

pub(super) fn terms(
    field: &Field,
    p: &Projections,
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
) -> Option<Vec<(f64, f64)>> {
    if tokens.len() > MAX_SLOTS || field.blocks.is_empty() {
        return None;
    }
    let bundle = Bundle::new(field, tokens, hidden);
    let x = bundle.values(field, p);
    Some(
        bundle
            .ranges
            .iter()
            .enumerate()
            .take(if matches!(field.kind, Continuation::Span(..)) {
                tokens.len()
            } else {
                1
            })
            .map(|(i, keys)| {
                let score = bundle
                    .ranges
                    .iter()
                    .enumerate()
                    .map(|(j, r)| {
                        let w = field
                            .blocks
                            .get(i)
                            .and_then(|row| row.get(j))
                            .unwrap_or(&p.shared);
                        cell(w, &x[keys.clone()], &x[inputs(r)])
                    })
                    .sum();
                (score, 0.)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

    #[test]
    fn primer_reuses_shared_parameters_without_copying_local_frame_ids() {
        let memory = SlimHippocampus::from_corpus(std::iter::empty(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let enc = Encoder::learn(&memory, &brain, &[], &BTreeMap::new(), 31);
        let mut words = enc.surface("甲乙", false);
        words[0].prior.push((0, [1., 0., 0.]));
        let story = Story {
            event: "甲乙",
            rest: vec![],
        };
        let rows = [(words.clone(), words, &story)];
        let train = |earlier| continue_switch(&rows, &enc, &[true], 31, 3, earlier);
        let first = train(None);
        let mut unrelated = first.clone();
        let original = first.blocks.clone();
        let next = train(Some(&first));
        assert_ne!(original, next.blocks);
        assert_eq!(first.blocks, original);
        let p = unrelated.independent.as_mut().unwrap();
        p.maps[p.index[&Frame::Room(0)]] = [[42.; 3]; 3];
        assert_eq!(train(Some(&unrelated)).blocks, next.blocks);
    }

    #[test]
    fn opposing_rooms_do_not_cancel_before_attention() {
        let a = [1., 0., 0.];
        let b = [-1., 0., 0.];
        let separate = cell(&I, &[a], &[a, b]);
        assert!(separate.abs() > 1e-6);
        assert_eq!(separate, cell(&I, &[a], &[b, a]));
        assert_eq!(separate, cell(&I, &[a], &[a]) + cell(&I, &[a], &[b]));
        assert_eq!(cell(&I, &[a], &[[0.; 3]]), 0.);
    }

    #[test]
    fn paired_attention_gradient_includes_both_sides_of_a_repeated_atom() {
        let mut field = Field {
            kind: Continuation::Sentence(String::new()),
            independent: None,
            weights: vec![[0.15, -0.05, 0.1]],
            index: BTreeMap::new(),
            key_bias: [0.2, 0., 0.1],
            local: [0.; 3],
            transport: [[0.; 3]; 3],
            probe: None,
            blocks: vec![],
        };
        let frame = Frame::Room(3);
        let mut p = Projections {
            index: BTreeMap::from([(frame, 0)]),
            maps: vec![initial(frame)],
            shared: I,
        };
        let bundle = Bundle {
            atoms: vec![
                Atom::Query,
                Atom::Learned(0),
                Atom::External(frame, [0.6, 0.8, 0.]),
                Atom::Query,
                Atom::Learned(0),
            ],
            ranges: vec![0..3, 3..5],
        };
        let loss = |v: f64, m: f64, w: f64| {
            let mut f = field.clone();
            let mut maps = p.clone();
            f.weights[0][0] += v;
            maps.maps[0][0][1] += m;
            let x = bundle.values(&f, &maps);
            let mut first = maps.shared;
            first[0][1] += w;
            let score = cell(&first, &x[..3], &x[1..3]) + cell(&maps.shared, &x[..3], &x[4..]);
            0.5 * (score - 0.4).powi(2)
        };
        let e = 1e-6;
        let dv = (loss(e, 0., 0.) - loss(-e, 0., 0.)) / (2. * e);
        let dm = (loss(0., e, 0.) - loss(0., -e, 0.)) / (2. * e);
        let dw = (loss(0., 0., e) - loss(0., 0., -e)) / (2. * e);
        let mut wb = Matrix81Workbench::new(2);
        step(&mut field, &mut p, &mut wb, &bundle, &[0.4], 1.);
        assert!(((0.15 - field.weights[0][0]) / 0.025 - dv).abs() < 1e-8);
        assert!((-p.maps[0][0][1] / 0.0005 - dm).abs() < 1e-8);
        assert!((-wb.weights[0][1] / 0.045 - dw).abs() < 1e-8);
    }

    #[test]
    fn replay_preserves_each_occurrence_and_room_even_beyond_training_width() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let first = Experiment::train(&memory, &brain, STORIES, 31).unwrap();
        let layers = recursive::Layer::extract(first, true, true);
        assert!(!layers[0].fields.is_empty());
        let next = Experiment::relearn(
            &memory,
            &brain,
            STORIES,
            31,
            10031,
            layers,
            Training::Independent,
        )
        .unwrap();
        let field = next
            .fields
            .iter()
            .find(|f| matches!(f.kind, Continuation::Span(..)))
            .unwrap();
        let p = field.independent.as_ref().unwrap();
        let mut edges = 0;
        let mut rooms = BTreeSet::new();
        let mut used = false;
        for s in stories(STORIES) {
            let mut t = next.encoder.encode(s.event, false);
            let bundle = Bundle::new(field, &t, None);
            for (token, r) in t.iter().zip(&bundle.ranges) {
                assert!(token.feedback.is_empty());
                assert_eq!(
                    r.len(),
                    2 + token.prior.len() + token.units().count() + token.incoming.len()
                );
                let atoms = &bundle.atoms[r.clone()];
                assert!(matches!(atoms[1],Atom::External(Frame::Raw,v) if v == token.raw));
                for (k, &(id, v)) in token.prior.iter().enumerate() {
                    assert!(matches!(atoms[k+2],Atom::External(Frame::Room(j),w) if j==id && w==v));
                    rooms.insert(id);
                }
                for (a, e) in atoms.iter().rev().zip(token.incoming.iter().rev()) {
                    let value = scale3(mat3x3_mul_vec3(&e.rotation, t[e.source].raw), e.gain);
                    assert!(matches!(a,Atom::External(frame,v) if *frame==e.frame && *v==value));
                    edges += 1;
                }
            }
            let with = field.terms(&t, None);
            for token in &mut t {
                token.incoming.clear();
            }
            used |= with != field.terms(&t, None);
        }
        assert!(edges > 0 && used);
        assert!(rooms.len() > 1);
        let sample = next.encoder.encode(stories(STORIES)[0].event, false);
        let mut long = vec![sample[0].clone(); MAX_SLOTS];
        for t in &mut long {
            t.incoming.clear();
        }
        assert!(field.blocks.len() < long.len());
        let all = terms(field, p, &long, None).unwrap();
        assert_eq!(all.len(), MAX_SLOTS);
        long.last_mut().unwrap().raw = [0.; 3];
        assert_ne!(all[0], terms(field, p, &long, None).unwrap()[0]);
        long.push(sample[0].clone());
        assert!(terms(field, p, &long, None).is_none());
    }
}
