//! Controlled comparison of where cross-room information gets combined.
//! The original token frame and the old path rotations are kept unchanged.
use super::*;
use crate::math3d::mat3x3_mul_mat3x3;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    #[default]
    Early,
    Pooled,
    Separate,
    Skip,
    Joint,
}

#[derive(Clone, Copy)]
pub(super) struct Path {
    source: usize,
    dst: usize,
    map: Matrix,
}

// Expand exactly the non-identity terms in the old ordered product of
// (I + E_depth). Branches do not exchange values. Thus the experiments
// receive the same direct and multi-hop paths, including their gains.
pub(super) fn paths(slots: &[Slot], mode: Mode) -> Vec<Path> {
    let mut out = Vec::<Path>::new();
    if mode == Mode::Early {
        return out;
    }
    let Some(last) = slots
        .iter()
        .filter_map(|s| s.incoming.last().map(|e| e.depth))
        .max()
    else {
        return out;
    };
    for depth in 0..=last {
        let end = out.len();
        for (dst, s) in slots.iter().enumerate() {
            for e in s.incoming.iter().filter(|e| e.depth == depth) {
                let map = e.rotation.map(|row| scale3(row, e.gain));
                out.push(Path {
                    source: e.source,
                    dst,
                    map,
                });
                for i in 0..end {
                    let p = out[i];
                    if p.dst == e.source {
                        out.push(Path {
                            source: p.source,
                            dst,
                            map: mat3x3_mul_mat3x3(&map, &p.map),
                        });
                    }
                }
            }
        }
    }
    out.sort_by_key(|p| p.dst);
    out
}

#[derive(Clone)]
pub(super) struct Probe {
    pub(super) mode: Mode,
    word: Matrix,
    relation: Matrix,
    read: Vector,
}

struct Record {
    dst: usize,
    output: usize,
    message: Vector,
    pre: Vector,
    start: usize,
    end: usize,
}

pub(super) struct Pass<'a> {
    pub(super) scores: [f64; MAX_SLOTS],
    paths: &'a [Path],
    cache: Vec<Record>,
}

fn accumulate(m: &mut Matrix, delta: Vector, x: Vector) {
    for (row, d) in m.iter_mut().zip(delta) {
        *row = add3(*row, scale3(x, d));
    }
}

impl Probe {
    pub(super) fn new(mode: Mode, seed: u64) -> Option<Self> {
        if mode == Mode::Early {
            return None;
        }
        // Independent RNG: keep the lexical initialization and story order
        // identical. The additional branch starts with zero output.
        let mut rng = FastRng::new(seed ^ 0x6b185a83);
        let word = if mode == Mode::Skip {
            [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        } else {
            [[0.; 3]; 3]
        };
        Some(Self {
            mode,
            word,
            relation: rng.rand_orthonormal_3x3(),
            read: [0.; 3],
        })
    }

    pub(super) fn forward<'a>(
        &self,
        paths: &'a [Path],
        slots: &[Slot],
        x: &[Vector],
        weights: &[Vector],
        rows: usize,
    ) -> Pass<'a> {
        let mut pass = Pass {
            scores: [0.; MAX_SLOTS],
            paths,
            cache: Vec::with_capacity(paths.len()),
        };
        let mut start = 0;
        while start < paths.len() {
            let dst = paths[start].dst;
            let mut end = start + 1;
            if self.mode == Mode::Pooled {
                while end < paths.len() && paths[end].dst == dst {
                    end += 1;
                }
            }
            let mut message = [0.; 3];
            for p in &paths[start..end] {
                let source = &slots[p.source];
                let v = add3(
                    source.raw,
                    source.lexical.map(|i| weights[i]).unwrap_or_default(),
                );
                message = add3(message, mat3x3_mul_vec3(&p.map, v));
            }
            // The two blocks form a 3x6 map acting on [word; path].
            // A is fixed to identity for Skip, learned for Joint, else zero.
            let pre = add3(
                mat3x3_mul_vec3(&self.word, x[dst]),
                mat3x3_mul_vec3(&self.relation, message),
            );
            let output = if rows == 1 { 0 } else { dst };
            pass.scores[output] += dot3(self.read, pre.map(relu2));
            pass.cache.push(Record {
                dst,
                output,
                message,
                pre,
                start,
                end,
            });
            start = end;
        }
        pass
    }

    pub(super) fn backward(
        &mut self,
        pass: Pass,
        slots: &[Slot],
        x: &[Vector],
        errors: &[f64; MAX_SLOTS],
        dx: &mut [Vector],
        weights: &mut [Vector],
    ) {
        let mut dw = [[0.; 3]; 3];
        let mut dr = [[0.; 3]; 3];
        let mut du = [0.; 3];
        let rate = 0.025;
        for r in pass.cache {
            let e = errors[r.output];
            du = add3(du, scale3(r.pre.map(relu2), e));
            let delta = std::array::from_fn(|i| 2. * e * r.pre[i].max(0.) * self.read[i]);
            if self.mode == Mode::Joint {
                accumulate(&mut dw, delta, x[r.dst]);
            }
            if matches!(self.mode, Mode::Joint | Mode::Skip) {
                dx[r.dst] = add3(
                    dx[r.dst],
                    mat3x3_mul_vec3(&mat3x3_transpose(&self.word), delta),
                );
            }
            accumulate(&mut dr, delta, r.message);
            let dm = mat3x3_mul_vec3(&mat3x3_transpose(&self.relation), delta);
            for p in &pass.paths[r.start..r.end] {
                if let Some(id) = slots[p.source].lexical {
                    let dv = mat3x3_mul_vec3(&mat3x3_transpose(&p.map), dm);
                    weights[id] = sub3(weights[id], scale3(dv, rate));
                }
            }
        }
        self.read = sub3(self.read, scale3(du, rate));
        for i in 0..3 {
            self.relation[i] = sub3(self.relation[i], scale3(dr[i], rate));
            self.word[i] = sub3(self.word[i], scale3(dw[i], rate));
        }
    }
}

#[derive(Default)]
struct Attribution {
    eligible: usize,
    preferred: usize,
    reversed: usize,
    wrong_emitted: usize,
}

// Score only after prediction. Condition on an entirely correct first
// retrieval, then compare paired positions, without forcing an answer.
fn inspect(
    exp: &Experiment,
    tokens: &[Token],
    expected: &BTreeSet<String>,
    stats: &mut Attribution,
    verbose: bool,
) {
    let first = &exp.encoder.frozen[0];
    let mut plain = tokens.to_vec();
    for t in &mut plain {
        t.incoming.clear();
    }
    let pointers = first.routes.as_ref().unwrap().recall(&plain, first);
    let retrieved: BTreeSet<_> = pointers
        .iter()
        .map(|&(id, i)| first.fields[id].kind.render(&tokens[i].text))
        .collect();
    let selected: BTreeSet<_> = pointers
        .iter()
        .filter_map(|&(f, i)| matches!(first.fields[f].kind, Continuation::Span(..)).then_some(i))
        .collect();
    for (id, at) in pointers {
        let kind = &first.fields[id].kind;
        if !matches!(kind, Continuation::Span(..)) {
            continue;
        }
        let f = exp.fields.iter().find(|f| &f.kind == kind).unwrap();
        let Some(parts) = f.terms(tokens, None) else {
            continue;
        };
        if retrieved == *expected && selected.len() == 2 {
            let other = *selected.iter().find(|&&i| i != at).unwrap();
            let (a, b) = parts[at];
            let (c, d) = parts[other];
            stats.eligible += 1;
            if b > d {
                stats.preferred += 1;
                if a + b < c + d {
                    stats.reversed += 1;
                    if f.predict(tokens).is_some_and(|(i, _)| i == other) {
                        stats.wrong_emitted += 1;
                    }
                }
            }
        }
        if !verbose {
            continue;
        }
        let terms = selected
            .iter()
            .map(|&i| {
                let (base, relation) = parts[i];
                format!("{}@{i} {base:+.3} {relation:+.3}", tokens[i].text)
            })
            .collect::<Vec<_>>();
        println!(
            "    首层 {} | {}",
            kind.render(&tokens[at].text),
            terms.join(" | ")
        );
    }
}

fn evaluate(exp: &Experiment, seed: u64, round: usize, mode: Mode) {
    let mut counts = Vec::new();
    let mut passed = Vec::new();
    let mut correct = 0;
    let mut extra = 0;
    let mut disabled = 0;
    let mut changed = 0;
    let mut stats = Attribution::default();
    for corpus in [STORIES, HOLDOUT, COMPOSITION] {
        let mut hits = 0;
        for (i, s) in stories(corpus).into_iter().enumerate() {
            let mut tokens = exp.encoder.encode(s.event, false);
            let expected: BTreeSet<_> = s.rest.into_iter().map(str::to_string).collect();
            let actual = exp.read(&tokens, false).0;
            hits += usize::from(expected == actual);
            if corpus == COMPOSITION {
                correct += actual.intersection(&expected).count();
                extra += actual.difference(&expected).count();
                if actual == expected {
                    passed.push(i + 1);
                }
                if seed == 31 {
                    println!(
                        "  {} {} → {}",
                        i + 1,
                        s.event,
                        actual.iter().cloned().collect::<Vec<_>>().join("，")
                    );
                }
                if mode != Mode::Early {
                    inspect(exp, &tokens, &expected, &mut stats, seed == 31);
                }
                for token in &mut tokens {
                    token.incoming.clear();
                }
                let bare = exp.read(&tokens, false).0;
                disabled += usize::from(bare == expected);
                changed += usize::from(bare != actual);
            }
        }
        counts.push(hits);
    }
    println!("seed {seed} round {round} {mode:?} train {} regular {} test {} hits {correct} extra {extra} disabled {disabled} changed {changed} cases {passed:?}",counts[0],counts[1],counts[2]);
    if mode != Mode::Early {
        println!(
            "  directions {} preferred {} reversed {} wrong_emitted {}",
            stats.eligible, stats.preferred, stats.reversed, stats.wrong_emitted
        );
    }
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let seeds = match args {
        [] => vec![31, 57, 101, 2048, 20261213],
        [s] => vec![s.parse::<u64>()?],
        _ => return Err("usage: test-event-attention --fusion [seed]".into()),
    };
    for seed in seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        let base = Experiment::legacy(&memory, &brain, STORIES, seed)?;
        let first = recursive::Layer::extract(base, true, true);
        for mode in [
            Mode::Early,
            Mode::Pooled,
            Mode::Separate,
            Mode::Skip,
            Mode::Joint,
        ] {
            let mut layers = first.clone();
            for round in 2..=3 {
                let init = seed
                    .checked_add((round as u64 - 1) * 10000)
                    .ok_or("seed overflow")?;
                layers.last_mut().unwrap().routes.as_mut().unwrap().fusion = mode;
                let exp = Experiment::legacy_round(
                    &memory,
                    &brain,
                    STORIES,
                    seed,
                    init,
                    std::mem::take(&mut layers),
                    true,
                )?;
                evaluate(&exp, seed, round, mode);
                if round == 2 {
                    layers = recursive::Layer::extract(exp, true, true);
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
    use crate::math3d::norm3;

    fn fixture() -> Vec<Slot> {
        let mut rng = FastRng::new(345);
        let mut slots: Vec<_> = (0..4)
            .map(|i| Slot {
                ids: vec![i],
                fixed: [0.; 3],
                lexical: Some(i),
                raw: rand_unit3(&mut rng),
                incoming: vec![],
            })
            .collect();
        for (source, dst, depth) in [
            (0, 1, 0),
            (1, 2, 0),
            (1, 2, 1),
            (3, 2, 1),
            (2, 2, 2),
            (2, 0, 3),
        ] {
            slots[dst].incoming.push(words::Edge {
                frame: independent::Frame::Raw,
                depth,
                source,
                rotation: rng.rand_orthonormal_3x3(),
                gain: 0.6,
            });
        }
        slots
    }

    #[test]
    fn expanded_paths_reconstruct_early_messages() {
        let slots = fixture();
        let input: Vec<_> = slots.iter().map(|s| s.raw).collect();
        let mut old = input.clone();
        words::propagate(&slots, &mut old, false);
        let mut rebuilt = input.clone();
        let ps = paths(&slots, Mode::Separate);
        assert!(ps.len() > 6);
        for p in &ps {
            rebuilt[p.dst] = add3(rebuilt[p.dst], mat3x3_mul_vec3(&p.map, input[p.source]));
        }
        for (a, b) in old.into_iter().zip(rebuilt) {
            assert!(norm3(sub3(a, b)) < 1e-10);
        }
    }

    #[test]
    fn opposite_edges_remain_visible_before_scalar_readout() {
        let mut slots = fixture();
        slots[0].raw = [1., 0., 0.];
        slots[1].raw = [-1., 0., 0.];
        let matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let ps = [0, 1].map(|source| Path {
            source,
            dst: 2,
            map: matrix,
        });
        let mut probe = Probe::new(Mode::Pooled, 1).unwrap();
        probe.relation = matrix;
        probe.read = [1., 0., 0.];
        let z = [[0.; 3]; 4];
        assert_eq!(probe.forward(&ps, &slots, &z, &z, 4).scores[2], 0.);
        probe.mode = Mode::Separate;
        assert_eq!(probe.forward(&ps, &slots, &z, &z, 4).scores[2], 1.);
    }

    #[test]
    fn joint_projection_and_source_gradients_match_finite_differences() {
        let slots = fixture();
        let ps = paths(&slots, Mode::Joint);
        let mut rng = FastRng::new(83);
        let x = [0; 4].map(|_| rand_unit3(&mut rng));
        let w = [0; 4].map(|_| rand_unit3(&mut rng));
        let mut original = Probe::new(Mode::Joint, 27).unwrap();
        original.word = rng.rand_orthonormal_3x3();
        original.read = rand_unit3(&mut rng);
        let mut errors = [0.; MAX_SLOTS];
        errors[..4].copy_from_slice(&[0.3, -0.4, 0.7, -0.2]);
        let loss = |model: &Probe, input: &[Vector], weights: &[Vector]| -> f64 {
            model
                .forward(&ps, &slots, input, weights, 4)
                .scores
                .iter()
                .zip(errors)
                .map(|(s, e)| s * e)
                .sum()
        };
        let mut updated = original.clone();
        let mut dw = w;
        let mut dx = [[0.; 3]; 4];
        let pass = original.forward(&ps, &slots, &x, &w, 4);
        updated.backward(pass, &slots, &x, &errors, &mut dx, &mut dw);
        let check = |gradient: f64, f: &dyn Fn(f64) -> f64| {
            let approx = (f(1e-6) - f(-1e-6)) / 2e-6;
            assert!((gradient - approx).abs() < 1e-6, "{gradient} vs {approx}");
        };
        for i in 0..4 {
            for j in 0..3 {
                check(dx[i][j], &|d| {
                    let mut input = x;
                    input[i][j] += d;
                    loss(&original, &input, &w)
                });
                check((w[i][j] - dw[i][j]) / 0.025, &|d| {
                    let mut weights = w;
                    weights[i][j] += d;
                    loss(&original, &x, &weights)
                });
                if i < 3 {
                    check((original.word[i][j] - updated.word[i][j]) / 0.025, &|d| {
                        let mut probe = original.clone();
                        probe.word[i][j] += d;
                        loss(&probe, &x, &w)
                    });
                    check(
                        (original.relation[i][j] - updated.relation[i][j]) / 0.025,
                        &|d| {
                            let mut probe = original.clone();
                            probe.relation[i][j] += d;
                            loss(&probe, &x, &w)
                        },
                    );
                }
            }
        }
    }
}
