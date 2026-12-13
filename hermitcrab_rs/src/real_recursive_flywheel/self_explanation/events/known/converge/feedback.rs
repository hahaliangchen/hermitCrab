//! Bidirectional learning on already certified relationships.
//! G can revise H, and a completed path back to an occurrence can
//! revise its local attention blocks. Test sentences are never replayed.
use super::*;
use next::Level;

const ROUNDS: usize = 3;

// Retain the original H decoder. Reject a step at a decision boundary,
// including any changed negative readout or failed round-trip bridge.
fn revise(
    words: &mut Vec<Word>,
    decoder: &Decoder,
    level: &mut Level,
    skip: Option<usize>,
    evidence: Option<&[f64]>,
) -> f64 {
    let edges = level.verified();
    for attempt in 0..10 {
        let mut candidate = words.clone();
        let mut movement = 0.;
        let mut valid = true;
        for (i, w) in candidate.iter_mut().enumerate() {
            if Some(i) == skip {
                continue;
            }
            let h = w.atoms.base;
            let grad = scale3(level.descent(i, h), evidence.map_or(1., |v| v[i]));
            // The component parallel to h cannot move a unit word.
            let tangent = sub3(grad, scale3(h, dot3(h, grad)));
            if norm3(tangent) < 1e-10 {
                continue;
            }
            w.atoms.base = unit3(add3(h, scale3(tangent, 0.5_f64.powi(attempt + 1))));
            movement += norm3(sub3(h, w.atoms.base));
            for &b in &w.members {
                let rot = align_so3_single(decoder.axes[b], w.atoms.base);
                let projected = mat3x3_mul_vec3(&rot, decoder.axes[b]);
                valid &= norm3(sub3(projected, w.atoms.base)) < 1e-6
                    && (0..decoder.axes.len())
                        .all(|d| d == b || decoder.fires(projected, d) == w.members.contains(&d));
            }
        }
        if !valid {
            continue;
        }
        if movement < 1e-10 {
            return 0.;
        }
        let higher = Level::train(&candidate, &decoder.axes, &edges, skip);
        if higher.verified() == edges
            && candidate.iter().enumerate().all(|(i, w)| {
                Some(i) == skip
                    || w.members.iter().all(|&src| {
                        let axis = decoder.axes[src];
                        let v = mat3x3_mul_vec3(&align_so3_single(axis, w.atoms.base), axis);
                        (0..decoder.axes.len())
                            .all(|d| higher.fires(v, d) == level.fires(words[i].atoms.base, d))
                    })
            })
        {
            *words = candidate;
            *level = higher;
            return movement;
        }
    }
    0.
}

// Exclude the whole source family BEFORE discovering G, including its
// validation events. Only the pre-existing H vocabulary is shared.
fn fold<'a>(words: &[Word], n: usize, rows: &[Example<'a>], held: usize) -> next::Edges {
    let (a, b) = rows.split_at(rows.len() * 3 / 4);
    let clean = |part: &[Example<'a>]| {
        part.iter()
            .filter(|r| {
                words[held]
                    .members
                    .iter()
                    .all(|&i| r.raw[i].is_none() && r.anon[i].is_none() && r.truth[i].is_none())
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    Level::discover(words, n, &clean(a), &clean(b), Some(held))
}

#[derive(Default)]
struct Transfer {
    hits: [usize; ROUNDS + 1],
    trials: usize,
    unavailable: usize,
}

fn transfer(lex: &Lexicon, rows: &[Example]) -> [Transfer; 2] {
    let mut result = [Transfer::default(), Transfer::default()];
    let n = lex.words.len();
    for held in 0..n {
        let edges = fold(&lex.words, lex.decoder.axes.len(), rows, held);
        // Rotate only the association of the observed families with H
        // vectors. The unseen input rotates too and is never a negative.
        let mut controls = BTreeSet::new();
        for shift in 0..n {
            let skip = (held + shift) % n;
            let mut spec = edges.clone();
            for (origins, _) in &mut spec {
                for i in origins.iter_mut() {
                    *i = (*i + shift) % n;
                }
                origins.sort_unstable();
            }
            if !controls.insert(spec.clone()) {
                continue;
            }
            let mut words = lex.words.clone();
            let mut g = Level::train(&words, &lex.decoder.axes, &spec, Some(skip));
            let mut predictions = vec![];
            for round in 0..=ROUNDS {
                if round > 0 {
                    // Isolate the gate with a unit H. No lower student or
                    // feedback on the complete corpus participates here.
                    revise(&mut words, &lex.decoder, &mut g, Some(skip), None);
                }
                let v = words[skip].atoms.base;
                predictions.push(
                    (0..lex.decoder.axes.len())
                        .filter(|&d| g.fires(v, d))
                        .collect::<Vec<_>>(),
                );
            }
            // Only now inspect the consequences observed for the held H.
            let gold: Vec<_> = (0..lex.decoder.axes.len())
                .filter(|d| !lex.routes.contains_key(d))
                .filter(|&d| {
                    lex.words[held]
                        .members
                        .iter()
                        .all(|&b| guaranteed(rows, b, d))
                })
                .collect();
            if gold.is_empty() {
                continue;
            }
            let t = &mut result[usize::from(shift != 0)];
            t.trials += 1;
            if g.stats().0 == 0 {
                t.unavailable += 1;
            }
            for (hits, out) in t.hits.iter_mut().zip(predictions) {
                *hits += usize::from(out == gold);
            }
        }
    }
    result
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Default)]
pub(super) struct Update {
    protected: Vec<Vec<f64>>,
    // Verified independent predictions and their pre-threshold scores.
    pub(super) samples: Vec<(Vec<f64>, f64, f64)>,
}

fn project(x: &mut [f64], basis: &[Vec<f64>]) {
    for v in basis {
        let d = dot(x, v);
        for (a, b) in x.iter_mut().zip(v) {
            *a -= d * b;
        }
    }
}

impl Update {
    pub(super) fn protect(&mut self, mut gradient: Vec<f64>) {
        project(&mut gradient, &self.protected);
        let length = dot(&gradient, &gradient).sqrt();
        if length > 1e-8 {
            for g in &mut gradient {
                *g /= length;
            }
            self.protected.push(gradient);
        }
    }
    pub(super) fn direction(&self) -> Option<Vec<f64>> {
        let mut delta = vec![0.; self.samples.first()?.0.len()];
        // Sequential normalized steps in the tangent null space of
        // older positives without a verified explanation in this round.
        for (g, score, strength) in &self.samples {
            let gap = (1. - score - dot(g, &delta)).max(0.);
            let mut v = g.clone();
            project(&mut v, &self.protected);
            let norm_sq = dot(&v, &v);
            if norm_sq < 1e-12 || gap == 0. {
                continue;
            }
            for (a, b) in delta.iter_mut().zip(v) {
                *a += strength * gap * b / norm_sq;
            }
        }
        let length = dot(&delta, &delta).sqrt();
        if !length.is_finite() || length < 1e-10 {
            return None;
        }
        Some(delta)
    }
}

// No self-support. An independent other source must reach a certified G,
// reconstruct d and bind exactly the old occurrence. Max over paths avoids
// counting several co-firing branches as independent votes.
fn confidence(
    lex: &Lexicon,
    lower: &Lower,
    t: &[Token],
    row: &Example,
    d: usize,
    at: usize,
) -> f64 {
    let mut weight = 0.0_f64;
    for src in lex.context_paths(t, &row.raw, d, Signal::Learned) {
        let (i, rotation) = &lex.routes[&src];
        let h = mat3x3_mul_vec3(rotation, lex.decoder.axes[src]);
        weight = weight.max(lex.higher.support(h));
        // The new subspace only supports its own consequence. Co-active
        // siblings may still use the original (unconditional) G above.
        weight = weight.max(lex.conditional_support(*i, t, d));
    }
    if weight > 0. && lower.bind(d, t) == Some(at) {
        weight
    } else {
        0.
    }
}

type Directions = BTreeMap<(usize, usize), Vec<f64>>;

fn plan(lower: &Lower, lex: &Lexicon, train: &[Example]) -> Directions {
    let mut updates = BTreeMap::<(usize, usize), Update>::new();
    for r in train {
        let normal = lower.encoder.surface(r.event, false);
        let anon = lower.encoder.surface(r.event, true);
        for (id, &position) in r.truth.iter().enumerate() {
            let Some(at) = position else {
                continue;
            };
            let weight = confidence(lex, lower, &normal, r, id, at);
            for (tokens, hidden, old) in [
                (&normal, None, r.raw[id]),
                (&anon, Some(&lower.encoder.referents), r.anon[id]),
            ] {
                if old != Some(at) {
                    continue;
                }
                let Some((score, g)) =
                    independent::row_gradient(lower.fields[id], tokens, hidden, at)
                else {
                    continue;
                };
                let u = updates.entry((id, at)).or_default();
                if weight > 0. {
                    u.samples.push((g, score, weight));
                } else {
                    u.protect(g);
                }
            }
        }
    }
    updates
        .into_iter()
        .filter_map(|(k, u)| Some((k, u.direction()?)))
        .collect()
}

pub(in super::super::super) fn adjust(blocks: &mut [Matrix], dx: &[f64], rate: f64) {
    assert_eq!(dx.len(), blocks.len() * 9);
    for (w, d) in blocks.iter_mut().flatten().flatten().zip(dx) {
        *w += rate * d;
    }
}

// Shared by event and QA feedback. Only the caller knows which historical
// observations must survive a trial and which loss must decrease.
pub(in super::super::super) fn backtrack(mut accept: impl FnMut(f64) -> bool) -> f64 {
    for power in 0..10 {
        let rate = 0.5_f64.powi(power);
        if accept(rate) {
            return rate;
        }
    }
    0.
}

fn apply(student: &mut Student, delta: &Directions, rate: f64) {
    for (id, f) in student
        .encoder
        .frozen
        .iter_mut()
        .flat_map(|l| &mut l.fields)
        .enumerate()
    {
        for (at, blocks) in f.blocks.iter_mut().enumerate() {
            if let Some(dx) = delta.get(&(id, at)) {
                adjust(blocks, dx, rate);
            }
        }
    }
}

// Replay preserves full-layer pointers as well as pre-binding observations
// on both views. The Jacobian alone cannot guarantee nonlinear invariance.
fn replay(student: &Student, original: &[Example]) -> bool {
    let Ok(lower) = Lower::new(student) else {
        return false;
    };
    original.iter().all(|r| {
        [false, true].into_iter().all(|anon| {
            let t = lower.encoder.surface(r.event, anon);
            let expected = if anon { &r.anon } else { &r.raw };
            &lower.independent(&t, anon) == expected && lower.verified(t, anon) == r.truth
        })
    })
}

// Measure on the discovery partition only. Confidence is a scalar, so
// no lower vector is pooled across frames. Re-read after each accepted
// block change: the weakest witness bounds the next H gradient.
fn measure(lower: &Lower, lex: &Lexicon, train: &[Example]) -> (Vec<f64>, f64) {
    let mut evidence = vec![1.0_f64; lex.words.len()];
    let mut loss = 0.;
    for r in train {
        for anon in [false, true] {
            let t = lower.encoder.surface(r.event, anon);
            for (d, &p) in r.truth.iter().enumerate() {
                let Some(pos) = p else {
                    continue;
                };
                let Some((at, score)) =
                    lower.fields[d].predict_view(&t, anon.then_some(&lower.encoder.referents))
                else {
                    continue;
                };
                if at != pos {
                    continue;
                }
                loss += (1. - score.sqrt()).max(0.).powi(2);
                if let Some(&(i, _)) = lex.routes.get(&d) {
                    evidence[i] = evidence[i].min(score);
                }
            }
        }
    }
    (evidence, loss)
}

pub(super) fn copy_certified(student: &Student) -> Student {
    assert!(student.pending.is_empty());
    Student {
        encoder: student.encoder.clone(),
        pending: vec![],
        trained_depth: student.trained_depth,
    }
}

fn commit(
    student: &mut Student,
    lex: &Lexicon,
    delta: &Directions,
    rows: &[Example],
    old_loss: f64,
) -> f64 {
    if delta.is_empty() {
        return 0.;
    }
    backtrack(|rate| {
        let mut trial = copy_certified(student);
        apply(&mut trial, delta, rate);
        if replay(&trial, rows)
            && measure(
                &Lower::new(&trial).unwrap(),
                lex,
                &rows[..rows.len() * 3 / 4],
            )
            .1 < old_loss
        {
            student.encoder = trial.encoder;
            return true;
        }
        false
    })
}

// Rehearse only the closed paths after selecting a subspace. Keep
// the already certified H/G base directions and bridges bit-identical.
pub(super) fn rehearse(
    student: &mut Student,
    lex: &Lexicon,
    rows: &[Example],
) -> Result<(usize, f64, Vec<f64>), Box<dyn Error>> {
    let lower = Lower::new(student)?;
    let train = &rows[..rows.len() * 3 / 4];
    let (_, old) = measure(&lower, lex, train);
    let delta = plan(&lower, lex, train);
    let step = commit(student, lex, &delta, rows, old);
    let (evidence, _) = measure(&Lower::new(student)?, lex, train);
    Ok((delta.len(), step, evidence))
}

pub(super) fn run(
    student: &mut Student,
    lex: &mut Lexicon,
    rows: &[Example],
    seed: u64,
) -> Result<(), Box<dyn Error>> {
    if !replay(student, rows) {
        return Err("initial replay mismatch".into());
    }
    let [real, control] = transfer(lex, rows);
    for (name, t) in [("留类", real), ("错组", control)] {
        println!(
            "seed {seed} {name} 各轮命中 {:?} 总数 {} 无可用G {}",
            t.hits, t.trials, t.unavailable
        );
    }
    let train = &rows[..rows.len() * 3 / 4];
    // Matched rehearsal: retain the original G as a fixed source of
    // evidence, never refit H or G, make the same local block proposals.
    let original = copy_certified(student);
    let mut fixed = copy_certified(student);
    for _ in 0..ROUNDS {
        let view = Lower::new(&fixed)?;
        let (_, old) = measure(&view, lex, train);
        let proposal = plan(&view, lex, train);
        commit(&mut fixed, lex, &proposal, rows, old);
    }
    for (name, raw) in [("固定常规", HOLDOUT), ("固定组合", COMPOSITION)] {
        evaluate(&fixed, &Lower::new(&fixed)?, lex, raw, seed, name, false);
    }
    let (mut evidence, mut loss) = measure(&Lower::new(student)?, lex, train);
    for round in 1..=ROUNDS {
        let movement = revise(
            &mut lex.words,
            &lex.decoder,
            &mut lex.higher,
            None,
            Some(&evidence),
        );
        for (&src, (id, rot)) in &mut lex.routes {
            *rot = align_so3_single(lex.decoder.axes[src], lex.words[*id].atoms.base);
        }
        let delta = plan(&Lower::new(student)?, lex, train);
        let rate = commit(student, lex, &delta, rows, loss);
        let magnitude = rate * delta.values().map(|v| dot(v, v)).sum::<f64>().sqrt();
        println!("seed {seed} 反馈{round} H位移 {movement:.6} 提议行数 {} 步长 {rate} 矩阵位移 {magnitude:.6}",delta.len());
        let lower = Lower::new(student)?;
        let before = loss;
        (evidence, loss) = measure(&lower, lex, train);
        println!("  正例分数缺口平方和 {before:.7} -> {loss:.7} 组内最低置信度 {evidence:.4?}");
        for (name, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
            evaluate(
                student,
                &lower,
                lex,
                raw,
                seed,
                &format!("反馈{round}{name}"),
                name == "组合" && round == ROUNDS,
            );
        }
    }
    // Compare the actual independent answers, not just aggregate counts.
    for case in stories(HOLDOUT).into_iter().chain(stories(COMPOSITION)) {
        let output = [&original, &fixed, student].map(|s| s.answer(case.event, Relay::Both, false));
        if output[0] != output[1] || output[0] != output[2] {
            println!("  原答变化 {} 单向/固定/双向 {output:?}", case.event);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_projection_preserves_protected_directions() {
        let mut u = Update::default();
        u.protect(vec![1., 1., 0.]);
        u.protect(vec![0., 1., 1.]);
        u.samples.push((vec![1., 0., 0.], 0.75, 1.));
        let dx = u.direction().unwrap();
        assert!(u.protected.iter().all(|v| dot(&dx, v).abs() < 1e-10));
        assert!((dx[0] - 0.25).abs() < 1e-10);
        u.protect(vec![1., 0., 0.]);
        assert!(u.direction().is_none());
    }

    #[test]
    fn feedback_is_local_reversible_and_keeps_the_held_word_out() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut student = Student::new(&memory, &brain, 31, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            student.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&student).unwrap();
        let rows = observations(&lower);
        let mut lex = Lexicon::fit(&lower, &rows, 31);
        let n = lower.fields.len();
        let held = lex.higher.verified()[0].0[0];
        let spec = fold(&lex.words, n, &rows, held);
        assert!(!spec.is_empty());
        let member = lex.words[held].members[0];
        let mut changed = rows.clone();
        for r in &mut changed {
            if r.raw[member].is_some() {
                r.truth.fill(None);
            }
        }
        assert_eq!(spec, fold(&lex.words, n, &changed, held));
        let mut level = Level::train(&lex.words, &lex.decoder.axes, &spec, Some(held));
        assert!(!level.verified().is_empty());
        let mut words = lex.words.clone();
        assert!(revise(&mut words, &lex.decoder, &mut level, Some(held), None) > 0.);
        assert_eq!(words[held].atoms.base, lex.words[held].atoms.base);
        assert_eq!(level.verified(), spec);

        let train = &rows[..rows.len() * 3 / 4];
        let (evidence, loss) = measure(&lower, &lex, train);
        let delta = plan(&lower, &lex, train);
        assert!(!delta.is_empty());
        // Finite difference the actual independent attention at a revised row.
        let (&(id, at), dx) = delta.first_key_value().unwrap();
        let r = train.iter().find(|r| r.raw[id] == Some(at)).unwrap();
        let t = lower.encoder.surface(r.event, false);
        let f = lower.fields[id];
        let (_, g) = independent::row_gradient(f, &t, None, at).unwrap();
        let sample = |scale: f64| {
            let mut tmp = f.clone();
            for (w, d) in tmp.blocks[at].iter_mut().flatten().flatten().zip(dx) {
                *w += scale * d;
            }
            tmp.terms(&t, None).unwrap()[at].0
        };
        assert!(((sample(1e-5) - sample(-1e-5)) / 2e-5 - dot(&g, dx)).abs() < 1e-6);
        let old: Vec<_> = lower.fields.iter().map(|f| f.blocks.clone()).collect();
        // Cut all verified high-level edges: no lower update is allowed.
        let g = std::mem::replace(
            &mut lex.higher,
            Level::train(&lex.words, &lex.decoder.axes, &vec![], None),
        );
        assert!(plan(&lower, &lex, train).is_empty());
        lex.higher = g;
        // An inconsistent replay target must roll back even if loss improves.
        assert_eq!(commit(&mut student, &lex, &delta, &changed, loss), 0.);
        assert!(Lower::new(&student)
            .unwrap()
            .fields
            .iter()
            .zip(&old)
            .all(|(f, b)| f.blocks == *b));
        assert!(commit(&mut student, &lex, &delta, &rows, loss) > 0.);
        assert!(replay(&student, &rows));
        let after = Lower::new(&student).unwrap();
        let (new_evidence, new_loss) = measure(&after, &lex, train);
        assert_ne!(new_evidence, evidence);
        assert!(new_loss < loss);
        for (id, f) in after.fields.iter().enumerate() {
            for (at, b) in f.blocks.iter().enumerate() {
                if !delta.contains_key(&(id, at)) {
                    assert_eq!(*b, old[id][at]);
                }
            }
        }
    }
}
