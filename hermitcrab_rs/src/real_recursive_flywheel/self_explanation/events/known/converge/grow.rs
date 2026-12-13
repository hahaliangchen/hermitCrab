//! Conditional +3D growth. No rendered continuation or test data enters
//! induction. An existing G consequence anchors the new local frame.
use super::*;
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct Branch {
    pub(super) gates: Vec<(Field, usize)>,
    pub(super) concept: usize,
    alternatives: Vec<usize>,
    rotation: Matrix,
    read: Arc<Decoder>,
}

impl Branch {
    // A gate only selects a local H unit. No d, answer or position is
    // visible here. Ambiguous or silent activations have no fallback.
    fn select(&self, t: &[Token], hidden: Option<&BTreeSet<String>>) -> Option<(usize, f64)> {
        select_gate(&self.gates, t, hidden)
    }

    fn relay(&self, h: Vector, g: &Atoms) -> Option<(usize, Vector)> {
        self.relay_available(h, g, |_| true)
    }
    pub(super) fn relay_available(
        &self,
        h: Vector,
        g: &Atoms,
        allow: impl Fn(usize) -> bool,
    ) -> Option<(usize, Vector)> {
        relay(&self.rotation, h, g, &self.alternatives, allow)
    }

    pub(super) fn outputs(&self, v: Vector) -> Vec<usize> {
        (0..self.read.axes.len())
            .filter(|&d| self.read.fires(v, d))
            .collect()
    }
}

pub(super) fn select_gate(
    gates: &[(Field, usize)],
    t: &[Token],
    hidden: Option<&BTreeSet<String>>,
) -> Option<(usize, f64)> {
    winner(
        gates
            .iter()
            .filter_map(|(gate, i)| gate.terms(t, hidden).map(|x| (*i, relu2(x[0].0)))),
    )
}

fn relay(
    rotation: &Matrix,
    h: Vector,
    g: &Atoms,
    alternatives: &[usize],
    allow: impl Fn(usize) -> bool,
) -> Option<(usize, Vector)> {
    let q = mat3x3_mul_vec3(rotation, h);
    let (id, _) = winner(
        alternatives
            .iter()
            .filter(|&&i| allow(i))
            .map(|&i| (i, relu2(dot3(q, unit3(g.at(i)))))),
    )?;
    Some((id, unit3(g.at(id))))
}

// A provisional +3D branch for a conflict witnessed in other events.
// Only the varying readouts have weights here. The old local word and
// its decoder are never trained on a hypothesised combination.
pub(super) struct ConflictRoom {
    local: Atoms,
    remote: Atoms,
    rotation: Matrix,
    read: Decoder,
}

impl ConflictRoom {
    pub(super) fn fit(
        base: Vector,
        anchor: Vector,
        axes: Vec<Vector>,
        examples: &[Vec<bool>; 2],
        rng: &mut FastRng,
    ) -> Option<Self> {
        if axes.is_empty()
            || examples.iter().any(|x| x.len() != axes.len())
            || examples[0].iter().zip(&examples[1]).any(|(a, b)| a == b)
            || norm3(anchor) < 1e-8
        {
            return None;
        }
        let mut local = Atoms::new(base);
        let mut remote = Atoms::new(unit3(anchor));
        let extra = remote.append(rand_unit3(rng));
        let mut read = Decoder::new(axes);
        for _ in 0..1200 {
            let mut changed = false;
            for (i, row) in examples.iter().enumerate() {
                let mut v = remote.at(i);
                for (d, &yes) in row.iter().enumerate() {
                    if i == 0 {
                        v = remote.base;
                    }
                    changed |= read.step(&mut v, d, yes);
                }
                if i == extra {
                    remote.extra[extra - 1] = v;
                }
            }
            if !changed {
                break;
            }
        }
        let rotation = align_so3_single(base, remote.base);
        local.append(mat3x3_mul_vec3(
            &mat3x3_transpose(&rotation),
            remote.at(extra),
        ));
        let room = Self {
            local,
            remote,
            rotation,
            read,
        };
        for (i, observed) in examples.iter().enumerate() {
            if room.read_cell(i)? != *observed {
                return None;
            }
        }
        Some(room)
    }

    // Explore a different cell without suppressing or modifying the
    // original one. Silence or a tie is an abstention.
    pub(super) fn read_cell(&self, slot: usize) -> Option<Vec<bool>> {
        if slot > self.local.extra.len() {
            return None;
        }
        let (id, v) = relay(
            &self.rotation,
            self.local.at(slot),
            &self.remote,
            &[0, 1],
            |_| true,
        )?;
        if id != slot {
            return None;
        }
        Some(
            (0..self.read.axes.len())
                .map(|d| self.read.fires(v, d))
                .collect(),
        )
    }
}

fn winner(scores: impl Iterator<Item = (usize, f64)>) -> Option<(usize, f64)> {
    let mut best = (0, 0.);
    let mut runner = 0.0_f64;
    for (i, z) in scores {
        if z > best.1 {
            runner = best.1;
            best = (i, z);
        } else {
            runner = runner.max(z);
        }
    }
    (best.1 > 0.25 && best.1 - runner > 1e-8).then_some((best.0, best.1.min(1.)))
}

// Contradictory external consequences of one stable H are evidence for
// splitting only when observed independently by every member of H.
fn signature(r: &Example, lex: &Lexicon) -> Vec<usize> {
    r.truth
        .iter()
        .enumerate()
        .filter_map(|(d, p)| (p.is_some() && !lex.routes.contains_key(&d)).then_some(d))
        .collect()
}

fn propose(
    lex: &Lexicon,
    i: usize,
    lower: &Lower,
    rows: &[Example],
    seed: u64,
) -> Option<(Word, Vec<Vector>)> {
    let mut w = lex.words[i].clone();
    let (train, check) = rows.split_at(rows.len() * 3 / 4);
    let active = |r: &&Example| {
        w.members.iter().all(|&src| {
            r.raw[src].is_some() && r.raw[src] == r.anon[src] && r.raw[src] == r.truth[src]
        })
    };
    let observed: Vec<_> = train.iter().filter(active).collect();
    let mut counts = BTreeMap::new();
    for r in &observed {
        *counts.entry(signature(r, lex)).or_insert(0usize) += 1;
    }
    if counts.len() < 2 || counts.iter().any(|(s, &n)| s.is_empty() || n < 2) {
        return None;
    }
    let mut patterns: Vec<_> = counts.into_keys().collect();
    // A unique common consequence anchors the old word. Do not silently
    // choose between several possible Gs or invent an ungrounded bridge.
    let mut anchors = lex
        .higher
        .verified()
        .into_iter()
        .enumerate()
        .filter_map(|(id, (_, out))| patterns.iter().position(|s| s == &out).map(|p| (id, p)));
    let (concept, anchor) = anchors.next()?;
    if anchors.next().is_some() {
        return None;
    }
    drop(anchors);
    patterns.swap(0, anchor);
    let enc = lower.encoder;
    let events: Vec<_> = observed
        .iter()
        .map(|r| Story {
            event: r.event,
            rest: vec![],
        })
        .collect();
    let samples: Vec<_> = events
        .iter()
        .map(|s| (enc.surface(s.event, false), enc.surface(s.event, true), s))
        .collect();
    let mut g = lex.higher.bank(concept).clone();
    let old = g.extra.len();
    let mut rng = FastRng::new(seed);
    let mut gates = vec![];
    let mut alternatives = vec![0];
    // A later split can append new cells to the same word. Do not
    // relearn old selectors or reorder their learned coordinates.
    if let Some(prior) = w.branch.take() {
        if prior.concept != concept || patterns.len() <= prior.gates.len() {
            return None;
        }
        for (k, &id) in prior.alternatives.iter().enumerate() {
            let old_pattern = prior.outputs(unit3(g.at(id)));
            let j = patterns.iter().position(|p| p == &old_pattern)?;
            if j < k {
                return None;
            }
            patterns.swap(k, j);
        }
        gates = prior.gates;
        alternatives = prior.alternatives;
    }
    let retained = gates.len();
    for (p, pattern) in patterns.iter().enumerate().skip(retained) {
        let bits: Vec<_> = observed
            .iter()
            .map(|r| signature(r, lex) == *pattern)
            .collect();
        let gate = independent::switch(&samples, enc, &bits, rng.next_u64());
        let local = w.atoms.append(unit3(gate.key_bias));
        gates.push((gate, local));
        if p > 0 {
            alternatives.push(g.append(rand_unit3(&mut rng)));
        }
    }
    // Only a shared projection of the active G unit decodes the output.
    // The original G direction stays pinned; learn only appended units.
    let mut read = Decoder::new(lex.decoder.axes.clone());
    for _ in 0..1200 {
        let mut changed = false;
        for (pat, &unit) in patterns.iter().zip(&alternatives) {
            for d in 0..read.axes.len() {
                let mut v = unit3(g.at(unit));
                changed |= read.step(&mut v, d, pat.contains(&d));
                if unit > old {
                    g.extra[unit - 1] = v;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let rotation = align_so3_single(w.atoms.at(gates[0].1), unit3(g.base));
    // Back-project into the selected H coordinates only. A shared SO(3)
    // map is the sole path to G. No answer index crosses it.
    for ((_, slot), &unit) in gates.iter().zip(&alternatives).skip(retained.max(1)) {
        w.atoms.extra[*slot - 1] = mat3x3_mul_vec3(&mat3x3_transpose(&rotation), unit3(g.at(unit)));
    }
    let b = Branch {
        gates,
        concept,
        alternatives,
        rotation,
        read: Arc::new(read),
    };
    let mut witnessed = BTreeSet::new();
    let mut errors = [0usize; 2];
    for (part, split) in [train, check].into_iter().enumerate() {
        for r in split.iter().filter(active) {
            let want = signature(r, lex);
            if part == 1 {
                witnessed.insert(want.clone());
            }
            for anon in [false, true] {
                let t = enc.surface(r.event, anon);
                let got = b
                    .select(&t, anon.then_some(&enc.referents))
                    .and_then(|(idx, _)| b.relay(w.atoms.at(idx), &g))
                    .map(|(_, v)| b.outputs(v));
                errors[part] += usize::from(got.as_ref() != Some(&want));
                if got.as_ref() != Some(&want) && errors[part] <= 4 {
                    println!(
                        "  误差 {:?} {:?} {:?}",
                        anon,
                        t.iter().map(|x| &x.text).collect::<Vec<_>>(),
                        b.gates
                            .iter()
                            .map(|(f, _)| f.terms(&t, anon.then_some(&enc.referents)).unwrap()[0].0)
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }
    println!(
        "  H{i} 候选 {} 发现及复核错误 {errors:?} 复核覆盖 {}",
        patterns.len(),
        witnessed.len()
    );
    if errors != [0, 0] || !patterns.iter().all(|p| witnessed.contains(p)) {
        return None;
    }
    w.branch = Some(b);
    Some((w, g.extra[old..].to_vec()))
}

pub(super) fn install(lex: &mut Lexicon, lower: &Lower, rows: &[Example], seed: u64) {
    for i in 0..lex.words.len() {
        if let Some((word, extra)) = propose(lex, i, lower, rows, seed.wrapping_add(i as u64)) {
            let id = word.branch.as_ref().unwrap().concept;
            lex.higher.extend(id, &extra);
            lex.words[i] = word;
        }
    }
}

impl Lexicon {
    pub(super) fn conditional_support(&self, i: usize, t: &[Token], d: usize) -> f64 {
        if self.routes.contains_key(&d) {
            return 0.;
        }
        let Some(b) = &self.words[i].branch else {
            return 0.;
        };
        self.conditional(i, t, Signal::Learned)
            .filter(|(_, _, v, _)| b.read.fires(*v, d))
            .map_or(0., |(_, _, _, score)| score)
    }
    pub(super) fn conditional(
        &self,
        i: usize,
        t: &[Token],
        mode: Signal,
    ) -> Option<(usize, usize, Vector, f64)> {
        let w = &self.words[i];
        let b = w.branch.as_ref()?;
        if !matches!(mode, Signal::Learned | Signal::Permuted) {
            return None;
        }
        let (mut slot, confidence) = b.select(t, None)?;
        if matches!(mode, Signal::Permuted) {
            let j = b.gates.iter().position(|(_, s)| *s == slot)?;
            slot = b.gates[(j + 1) % b.gates.len()].1;
        }
        let (high, v) = b.relay(w.atoms.at(slot), self.higher.bank(b.concept))?;
        Some((slot, high, v, confidence))
    }

    pub(super) fn context_paths(
        &self,
        t: &[Token],
        raw: &Row,
        d: usize,
        mode: Signal,
    ) -> Vec<usize> {
        let mut out = self.paths(raw, d, mode);
        if self.routes.contains_key(&d) {
            return out;
        }
        for (i, w) in self.words.iter().enumerate() {
            let Some(b) = &w.branch else {
                continue;
            };
            if !w.members.iter().any(|&src| raw[src].is_some()) {
                continue;
            }
            let Some((_, _, v, _)) = self.conditional(i, t, mode) else {
                continue;
            };
            if b.read.fires(v, d) {
                for &src in &w.members {
                    if raw[src].is_some() && !out.contains(&src) {
                        out.push(src);
                    }
                }
            }
        }
        out
    }
}

// Backpropagate only along a selected and independently verified pair.
// All previously certified readouts must survive the actual relay.
pub(super) fn refine(lex: &mut Lexicon, lower: &Lower, train: &[Example]) -> f64 {
    let mut movement = 0.;
    for i in 0..lex.words.len() {
        let w = &lex.words[i];
        let Some(b) = &w.branch else {
            continue;
        };
        let mut seen = BTreeSet::new();
        let mut updates = vec![];
        for r in train {
            if !w.members.iter().any(|&d| r.raw[d].is_some()) {
                continue;
            }
            let t = lower.encoder.surface(r.event, false);
            let Some((slot, id, v, confidence)) = lex.conditional(i, &t, Signal::Learned) else {
                continue;
            };
            if id == 0 || !seen.insert(id) {
                continue;
            }
            let want = signature(r, lex);
            if b.outputs(v) != want {
                continue;
            }
            let mut grad = [0.; 3];
            for &d in &want {
                let adjoint = mat3x3_transpose(&b.read.block(d));
                let dv = mat3x3_mul_vec3(&adjoint, b.read.axes[d]);
                grad = add3(grad, scale3(dv, (1. - b.read.score(v, d)).max(0.)));
            }
            let next = unit3(add3(v, scale3(grad, 0.1 * confidence)));
            if b.outputs(next) != want
                || want
                    .iter()
                    .any(|&d| b.read.score(next, d) < b.read.score(v, d))
            {
                continue;
            }
            updates.push((slot, id, next));
        }
        let mut g = lex.higher.bank(b.concept).clone();
        let mut h = w.atoms.clone();
        let mut moved = 0.;
        for (slot, id, next) in updates {
            moved += norm3(sub3(g.at(id), next));
            g.extra[id - 1] = next;
            h.extra[slot - 1] = mat3x3_mul_vec3(&mat3x3_transpose(&b.rotation), next);
        }
        if moved > 0.
            && b.gates.iter().all(|(_, slot)| {
                let old = b.relay(w.atoms.at(*slot), lex.higher.bank(b.concept));
                let new = b.relay(h.at(*slot), &g);
                matches!((old,new),(Some((a,x)),Some((c,y))) if a==c && b.outputs(x)==b.outputs(y))
            })
        {
            lex.higher.replace_extra(b.concept, g.extra);
            lex.words[i].atoms = h;
            movement += moved;
        }
    }
    movement
}

// A completed readout trains only its winning switch's local 81x81 row.
// During that example all other switch rows are protected, never labelled
// with the winner's outcome. Keep lower memory and old readouts immutable.
pub(super) fn adjust_gates(lex: &mut Lexicon, lower: &Lower, rows: &[Example]) -> usize {
    let mut accepted = 0;
    for i in 0..lex.words.len() {
        let w = &lex.words[i];
        let Some(branch) = &w.branch else {
            continue;
        };
        let mut work: Vec<_> = branch
            .gates
            .iter()
            .map(|_| feedback::Update::default())
            .collect();
        let mut replay = Vec::new();
        for (j, r) in rows.iter().enumerate() {
            if !w.members.iter().any(|&d| r.raw[d].is_some()) {
                continue;
            }
            for anon in [false, true] {
                let t = lower.encoder.surface(r.event, anon);
                let hidden = anon.then_some(&lower.encoder.referents);
                let Some((selected, _)) = branch.select(&t, hidden) else {
                    continue;
                };
                if j < rows.len() * 3 / 4 {
                    let Some((_, v)) =
                        branch.relay(w.atoms.at(selected), lex.higher.bank(branch.concept))
                    else {
                        continue;
                    };
                    let targets = branch.outputs(v);
                    if targets != signature(r, lex) {
                        continue;
                    }
                    let strength = targets
                        .iter()
                        .map(|&d| relu2(branch.read.score(v, d)))
                        .fold(1., f64::min);
                    for ((gate, slot), update) in branch.gates.iter().zip(&mut work) {
                        let Some((score, g)) = independent::row_gradient(gate, &t, hidden, 0)
                        else {
                            continue;
                        };
                        if *slot == selected {
                            update.samples.push((g, score, strength));
                        } else {
                            update.protect(g);
                        }
                    }
                }
                replay.push((t, hidden, selected));
            }
        }
        let mut trial = branch.clone();
        let mut changed = 0;
        for ((gate, _), update) in trial.gates.iter_mut().zip(work) {
            if let Some(dx) = update.direction() {
                for (v, d) in gate.blocks[0].iter_mut().flatten().flatten().zip(dx) {
                    *v += d;
                }
                changed += 1;
            }
        }
        if changed > 0
            && replay
                .iter()
                .all(|(t, hidden, id)| trial.select(t, *hidden).map(|s| s.0) == Some(*id))
        {
            lex.words[i].branch = Some(trial);
            accepted += changed;
        }
    }
    accepted
}

// Keep old activations and all lower parameters identical while
// disabling the appended units or swapping just the switch positions.
fn audit(lower: &Lower, lex: &Lexicon, raw: &str, seed: u64, name: &str) {
    let mut hits = [0; 3];
    let mut errors = [0; 3];
    let mut whole = [0; 3];
    for (case_id, s) in stories(raw).iter().enumerate() {
        let t = lower.encoder.surface(s.event, false);
        let row = lower.independent(&t, false);
        let mut outputs = [Answer::new(), Answer::new(), Answer::new()];
        let mut trace = vec![];
        for d in 0..lower.fields.len() {
            if !lex.paths(&row, d, Signal::Learned).is_empty() {
                if let Some(at) = lower.bind(d, &t) {
                    for bag in &mut outputs {
                        bag.insert(lower.render(d, &t, at));
                    }
                }
            }
        }
        for (i, w) in lex.words.iter().enumerate() {
            let Some(b) = &w.branch else {
                continue;
            };
            if !w.members.iter().any(|&src| row[src].is_some()) {
                continue;
            }
            for (mode, idx) in [(Signal::Learned, 1), (Signal::Permuted, 2)] {
                if let Some((h, g, v, _)) = lex.conditional(i, &t, mode) {
                    for d in b.outputs(v) {
                        if let Some(at) = lower.bind(d, &t) {
                            let clause = lower.render(d, &t, at);
                            if idx == 1 {
                                trace.push(format!("H{i}[{h}] → G{}[{g}] → {clause}", b.concept));
                            }
                            outputs[idx].insert(clause);
                        }
                    }
                }
            }
        }
        let gold: Answer = s.rest.iter().map(|p| p.to_string()).collect();
        for (i, out) in outputs.iter().enumerate() {
            hits[i] += out.intersection(&gold).count();
            errors[i] += out.difference(&gold).count();
            whole[i] += usize::from(*out == gold);
        }
        if raw == COMPOSITION && !trace.is_empty() {
            println!("  题{} {trace:?}", case_id + 1);
        }
    }
    println!("seed {seed} {name}消融 关闭/启用/换位 命中 {hits:?} 多报 {errors:?} 整题 {whole:?}");
}

pub(super) fn run(
    student: &Student,
    lex: &mut Lexicon,
    rows: &[Example],
    seed: u64,
) -> Result<(), Box<dyn Error>> {
    let lower = Lower::new(student)?;
    let mut shared = feedback::copy_certified(student);
    install(lex, &lower, rows, seed);
    for round in 1..=3 {
        let moved = refine(lex, &lower, &rows[..rows.len() * 3 / 4]);
        let gates = adjust_gates(lex, &lower, rows);
        let (n, step, _) = feedback::rehearse(&mut shared, lex, rows)?;
        println!(
            "  第{round}轮 新单元位移 {moved:.6} 更新开关 {gates} 共享对照行数 {n} 步长 {step}"
        );
    }
    for (i, w) in lex.words.iter().enumerate() {
        if let Some(b) = &w.branch {
            let g = lex.higher.bank(b.concept);
            println!(
                "  H{i} 单元 {} G{} 单元 {}",
                w.atoms.extra.len() + 1,
                b.concept,
                g.extra.len() + 1
            );
            for (_, slot) in &b.gates {
                if let Some((j, v)) = b.relay(w.atoms.at(*slot), g) {
                    let out = b
                        .outputs(v)
                        .into_iter()
                        .map(|d| lower.name(d))
                        .collect::<Vec<_>>();
                    println!("    H{i}[{slot}] → G{}[{j}] → {out:?}", b.concept);
                }
            }
        }
    }
    for (name, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
        audit(&lower, lex, raw, seed, name);
        evaluate(
            &shared,
            &Lower::new(&shared)?,
            lex,
            raw,
            seed,
            &format!("共享{name}"),
            false,
        );
        for r in stories(raw) {
            let original = student.answer(r.event, Relay::Both, false);
            let changed = shared.answer(r.event, Relay::Both, false);
            if original != changed {
                println!("  共享对照变化 {} {original:?} → {changed:?}", r.event);
            }
        }
        evaluate(
            student,
            &lower,
            lex,
            raw,
            seed,
            &format!("增长{name}"),
            name == "组合",
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn silent_or_tied_switch_does_not_select_a_cell() {
        assert!(winner([(1, 0.), (2, 0.25)].into_iter()).is_none());
        assert!(winner([(1, 0.9), (2, 0.9)].into_iter()).is_none());
        assert_eq!(winner([(1, 0.4), (2, 0.9)].into_iter()), Some((2, 0.9)));
    }
    #[test]
    fn growth_is_local_masked_and_rejects_counterexamples() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut s = Student::new(&memory, &brain, 31, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            s.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&s).unwrap();
        let rows = observations(&lower);
        let mut lex = Lexicon::fit(&lower, &rows, 31);
        let old_h = lex.words.iter().map(|w| w.atoms.base).collect::<Vec<_>>();
        let old_g = lex.higher.verified();
        let old_axes = (0..old_g.len())
            .map(|i| lex.higher.bank(i).base)
            .collect::<Vec<_>>();
        let mut bad = rows.clone();
        let start = rows.len() * 3 / 4;
        // Destroy the external evidence only in the check partition.
        for r in &mut bad[start..] {
            for (d, p) in r.truth.iter_mut().enumerate() {
                if !lex.routes.contains_key(&d) {
                    *p = None;
                }
            }
        }
        install(&mut lex, &lower, &bad, 31);
        assert!(lex
            .words
            .iter()
            .all(|w| w.atoms.extra.is_empty() && w.branch.is_none()));
        assert!((0..old_g.len()).all(|i| lex.higher.bank(i).extra.is_empty()));
        install(&mut lex, &lower, &rows, 31);
        let i = lex.words.iter().position(|w| w.branch.is_some()).unwrap();
        let n = lex.words[i].atoms.extra.len();
        assert!(n >= 2);
        install(&mut lex, &lower, &rows, 31);
        assert_eq!(lex.words[i].atoms.extra.len(), n);
        refine(&mut lex, &lower, &rows[..start]);
        adjust_gates(&mut lex, &lower, &rows);
        assert_eq!(lex.higher.verified(), old_g);
        assert!((0..old_g.len()).all(|j| lex.higher.bank(j).base == old_axes[j]));
        for (w, old) in lex.words.iter().zip(old_h) {
            assert_eq!(w.atoms.base, old);
            if w.branch.is_none() {
                assert!(w.atoms.extra.is_empty());
            }
        }
        let w = &lex.words[i];
        let b = w.branch.as_ref().unwrap();
        let mut visited = BTreeSet::new();
        for r in rows.iter().filter(|r| r.raw[w.members[0]].is_some()) {
            let t = lower.encoder.surface(r.event, false);
            let (slot, id, v, _) = lex.conditional(i, &t, Signal::Learned).unwrap();
            let anon = lower.encoder.surface(r.event, true);
            assert_eq!(
                b.select(&anon, Some(&lower.encoder.referents)).unwrap().0,
                slot
            );
            let mut inactive = w.atoms.clone();
            for (j, a) in inactive.extra.iter_mut().enumerate() {
                if j + 1 != slot {
                    *a = [0.; 3];
                }
            }
            assert_eq!(
                b.relay(inactive.at(slot), lex.higher.bank(b.concept)),
                Some((id, v))
            );
            visited.insert((slot, id));
            assert_eq!(b.outputs(v), signature(r, &lex));
            assert!(b.relay([0.; 3], lex.higher.bank(b.concept)).is_none());
            let mut erased = lex.higher.bank(b.concept).clone();
            if id == 0 {
                erased.base = [0.; 3];
            } else {
                erased.extra[id - 1] = [0.; 3];
            }
            assert_ne!(b.relay(w.atoms.at(slot), &erased).map(|p| p.0), Some(id));
            for &src in &w.members {
                assert_eq!(lex.conditional_support(i, &t, src), 0.);
                for d in signature(r, &lex) {
                    assert!(lex.conditional_support(i, &t, d) > 0.);
                    assert_eq!(
                        lex.context_paths(&t, &hold_only(&r.raw, &[src]), d, Signal::Learned),
                        vec![src]
                    );
                    assert!(lex
                        .context_paths(&t, &hold_only(&r.raw, &[d]), d, Signal::Learned)
                        .is_empty());
                    assert!(lex
                        .context_paths(&t, &r.raw, d, Signal::NoHigher)
                        .is_empty());
                }
            }
        }
        assert_eq!(visited.len(), n);
    }
}
