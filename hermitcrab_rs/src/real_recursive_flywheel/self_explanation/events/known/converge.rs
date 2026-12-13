//! Discover reusable relation words by masked prediction on frozen
//! readouts. Training operates on occurrence indices, never rendered labels.
use super::*;
mod agenda;
mod course;
pub(in super::super) use course::{Classroom, Course, Reading};
mod feedback;
pub(in super::super) use feedback::{adjust, backtrack};
mod grow;
mod next;
use crate::math3d::{align_so3_single, norm3, unit3};

type Row = Vec<Option<usize>>;
type Answer = BTreeSet<String>;

struct Lower<'a> {
    input: Option<(&'a [String], Option<&'a blocks::Opening>)>,
    fields: Vec<&'a Field>,
    layers: Vec<&'a recursive::Layer>,
    encoder: &'a Encoder,
}

impl<'a> Lower<'a> {
    fn new(student: &'a Student) -> Result<Self, Box<dyn Error>> {
        if !student.pending.is_empty() {
            return Err("uncertified lower readouts".into());
        }
        Ok(Self::frozen(student))
    }
    fn frozen(student: &'a Student) -> Self {
        let mut fields = vec![];
        let mut layers = vec![];
        for layer in &student.encoder.frozen {
            for f in &layer.fields {
                fields.push(f);
                layers.push(layer);
            }
        }
        Self {
            fields,
            layers,
            encoder: &student.encoder,
            input: None,
        }
    }
    // Strictly upstream of rebinding and message propagation. In particular
    // B's input never contains D's answer, candidate position or message.
    fn independent(&self, t: &[Token], anon: bool) -> Row {
        self.dispatch(t, anon).0
    }
    fn dispatch(&self, t: &[Token], anon: bool) -> (Row, Vec<usize>) {
        let hidden = anon.then_some(&self.encoder.referents);
        let mut result = vec![];
        let mut skipped = vec![];
        for l in &self.encoder.frozen {
            let asked = l.routes.as_ref().unwrap().queried_view(t, hidden);
            for (i, f) in l.fields.iter().enumerate() {
                result.push(if asked.contains(&i) {
                    f.predict_view(t, hidden).map(|p| p.0)
                } else {
                    skipped.push(result.len());
                    None
                });
            }
        }
        (result, skipped)
    }
    fn verified(&self, mut t: Vec<Token>, anon: bool) -> Row {
        let mut result = vec![];
        for (depth, l) in self.encoder.frozen.iter().enumerate() {
            let mut part = vec![None; l.fields.len()];
            for (id, position) in l.annotate(&mut t, depth, anon.then_some(&self.encoder.referents))
            {
                part[id] = Some(position);
            }
            result.extend(part);
        }
        result
    }
    fn render(&self, id: usize, t: &[Token], pos: usize) -> String {
        self.fields[id].kind.render(&t[pos].text)
    }
    fn name(&self, id: usize) -> String {
        self.fields[id].kind.render("□")
    }
    // D is allowed to bind its own word on the original input, never
    // to run its original presence detector or borrow a candidate from it.
    fn bind(&self, id: usize, t: &[Token]) -> Option<usize> {
        match &self.fields[id].kind {
            Continuation::Sentence(_) => Some(0),
            kind => self.layers[id]
                .binding
                .as_ref()?
                .locate(t, kind, &(0..t.len()).collect()),
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
struct Example<'a> {
    event: &'a str,
    truth: Row,
    raw: Row,
    anon: Row,
}

#[cfg(test)]
fn observations(lower: &Lower) -> Vec<Example<'static>> {
    observe(lower, &stories(STORIES))
}
fn observe<'a>(lower: &Lower, raw: &[Story<'a>]) -> Vec<Example<'a>> {
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for story in raw {
        if !seen.insert(story.event) {
            continue;
        }
        let t = lower.encoder.surface(story.event, false);
        let a = lower.encoder.surface(story.event, true);
        let raw = lower.independent(&t, false);
        let anon = lower.independent(&a, true);
        let truth = lower.verified(t, false);
        rows.push(Example {
            event: story.event,
            truth,
            raw,
            anon,
        });
    }
    // A reproducible split only for the upper layer. The lower workbenches
    // already saw all these events. No split is chosen by its answers.
    let mut rng = FastRng::new(1);
    for i in (1..rows.len()).rev() {
        let j = rng.next_u64() as usize % (i + 1);
        rows.swap(i, j);
    }
    rows
}

// Classes are candidates only. A group needs repeated shared support,
// negative examples, and an independent prediction test below.
fn discover(rows: &[Example], n: usize) -> Vec<Vec<usize>> {
    let mut classes = BTreeMap::<Vec<bool>, Vec<usize>>::new();
    for id in 0..n {
        if rows
            .iter()
            .any(|r| r.raw[id] != r.truth[id] || r.anon[id] != r.truth[id])
        {
            continue;
        }
        let sig: Vec<_> = rows.iter().map(|r| r.raw[id].is_some()).collect();
        let hits = sig.iter().filter(|&&x| x).count();
        if hits >= 2 && hits + 2 <= rows.len() {
            classes.entry(sig).or_default().push(id);
        }
    }
    classes.into_values().filter(|c| c.len() >= 2).collect()
}

// All higher words share the same 3D input slot. The decoder gets no
// member id, group index, or prior prediction. Page readouts in batches
// of 27 without assigning any semantic region to a matrix coordinate.
struct Decoder {
    pages: Vec<Matrix81Workbench>,
    axes: Vec<Vector>,
}

impl Decoder {
    fn new(axes: Vec<Vector>) -> Self {
        let pages = axes
            .chunks(MAX_SLOTS)
            .map(|x| Matrix81Workbench::new(x.len()))
            .collect();
        Self { pages, axes }
    }
    fn block(&self, d: usize) -> Matrix {
        self.pages[d / MAX_SLOTS].slice_3x3(d % MAX_SLOTS, 0)
    }
    fn score(&self, word: Vector, d: usize) -> f64 {
        dot3(self.axes[d], mat3x3_mul_vec3(&self.block(d), word))
    }
    fn fires(&self, word: Vector, d: usize) -> bool {
        relu2(self.score(word, d)) > 0.25
    }

    // Hinge loss with a margin around the existing inference threshold.
    // Backprop into the shared word, not the frozen lower space.
    fn step(&mut self, word: &mut Vector, d: usize, positive: bool) -> bool {
        let z = self.score(*word, d);
        let err = if positive {
            (z - 0.8).min(0.)
        } else {
            (z - 0.2).max(0.)
        };
        if err.abs() < 1e-5 {
            return false;
        }
        let delta = scale3(self.axes[d], 0.08 * err);
        let grad = mat3x3_mul_vec3(&mat3x3_transpose(&self.block(d)), delta);
        let page = &mut self.pages[d / MAX_SLOTS];
        for a in 0..3 {
            for b in 0..3 {
                page.weights[3 * (d % MAX_SLOTS) + a][b] -= delta[a] * word[b];
            }
        }
        *word = unit3(sub3(*word, grad));
        true
    }
}

#[derive(Clone)]
struct Atoms {
    base: Vector,
    extra: Vec<Vector>,
}
impl Atoms {
    fn new(base: Vector) -> Self {
        Self {
            base,
            extra: vec![],
        }
    }
    fn at(&self, i: usize) -> Vector {
        if i == 0 {
            self.base
        } else {
            self.extra[i - 1]
        }
    }
    fn append(&mut self, v: Vector) -> usize {
        self.extra.push(v);
        self.extra.len()
    }
}
#[derive(Clone)]
struct Word {
    atoms: Atoms,
    branch: Option<grow::Branch>,
    members: Vec<usize>,
    fit_count: usize,
    check_count: usize,
}

struct Lexicon {
    words: Vec<Word>,
    decoder: Decoder,
    higher: next::Level,
    // Provenance is kept outside the learned 3D word. Each bridge maps
    // only its own learned readout direction, never a sum of directions.
    routes: BTreeMap<usize, (usize, Matrix)>,
}

fn guaranteed(rows: &[Example], from: usize, to: usize) -> bool {
    let mut hits = 0;
    for r in rows.iter().filter(|r| r.raw[from].is_some()) {
        if r.truth[to].is_none() {
            return false;
        }
        hits += 1;
    }
    hits >= 2
}

impl Lexicon {
    fn fit(lower: &Lower, rows: &[Example], seed: u64) -> Self {
        let (train, check) = rows.split_at(rows.len() * 3 / 4);
        let axes: Vec<_> = lower.fields.iter().map(|f| unit3(f.key_bias)).collect();
        let mut decoder = Decoder::new(axes);
        let mut rng = FastRng::new(seed);
        let mut words = Vec::new();
        let mut tasks = vec![];
        for members in discover(train, lower.fields.len()) {
            if members.iter().any(|&i| norm3(decoder.axes[i]) < 0.99) {
                continue;
            }
            let id = words.len();
            for &source in &members {
                for d in 0..lower.fields.len() {
                    if source != d {
                        // External consequences are deliberately withheld
                        // from H. Only the next level can learn those.
                        tasks.push((id, d, members.contains(&d)));
                    }
                }
            }
            words.push(Word {
                atoms: Atoms::new(rand_unit3(&mut rng)),
                branch: None,
                members,
                fit_count: 0,
                check_count: 0,
            });
        }
        for _ in 0..1200 {
            let mut changed = false;
            for i in (1..tasks.len()).rev() {
                let j = rng.next_u64() as usize % (i + 1);
                tasks.swap(i, j);
            }
            for &(id, d, positive) in &tasks {
                changed |= decoder.step(&mut words[id].atoms.base, d, positive);
            }
            if !changed {
                break;
            }
        }
        // No additional optimization or threshold adjustment on check.
        words.retain_mut(|word| {
            let first = word.members[0];
            word.fit_count = train.iter().filter(|r| r.raw[first].is_some()).count();
            word.check_count = check.iter().filter(|r| r.raw[first].is_some()).count();
            if word.check_count == 0 || word.check_count == check.len() {
                return false;
            }
            for &src in &word.members {
                if check.iter().any(|r| {
                    r.raw[src] != r.truth[src]
                        || r.anon[src] != r.truth[src]
                        || r.raw[first].is_some() != r.raw[src].is_some()
                }) {
                    return false;
                }
                let bridge = align_so3_single(decoder.axes[src], word.atoms.base);
                let x = mat3x3_mul_vec3(&bridge, decoder.axes[src]);
                if norm3(sub3(x, word.atoms.base)) > 1e-6 {
                    return false;
                }
                for d in 0..lower.fields.len() {
                    if d == src {
                        continue;
                    }
                    if decoder.fires(x, d) != word.members.contains(&d) {
                        return false;
                    }
                    if decoder.fires(x, d)
                        && check
                            .iter()
                            .any(|r| r.raw[src].is_some() && r.truth[d].is_none())
                    {
                        return false;
                    }
                }
            }
            true
        });
        let mut routes = BTreeMap::new();
        for (i, word) in words.iter().enumerate() {
            for &src in &word.members {
                let rot = align_so3_single(decoder.axes[src], word.atoms.base);
                routes.insert(src, (i, rot));
            }
        }
        let higher = next::Level::fit(&words, &decoder.axes, train, check);
        Self {
            words,
            decoder,
            routes,
            higher,
        }
    }
}

#[derive(Clone, Copy)]
enum Signal {
    Learned,
    Zero,
    Permuted,
    NoHigher,
}

impl Lexicon {
    // Only a vector crosses the bottleneck. Position and branch identity
    // remain in the provenance record alongside, not inside, that vector.
    fn through(&self, source: usize, d: usize, signal: Signal) -> bool {
        if d == source {
            return false;
        }
        let Some(&(idx, ref rotation)) = self.routes.get(&source) else {
            return false;
        };
        let v = match signal {
            Signal::Learned | Signal::NoHigher => {
                mat3x3_mul_vec3(rotation, self.decoder.axes[source])
            }
            Signal::Zero => [0.; 3],
            Signal::Permuted => self.words[(idx + 1) % self.words.len()].atoms.base,
        };
        self.decoder.fires(v, d) || (!matches!(signal, Signal::NoHigher) && self.higher.fires(v, d))
    }
    // No access to the original D readout when reconstructing D.
    fn paths(&self, raw: &Row, d: usize, signal: Signal) -> Vec<usize> {
        self.routes
            .keys()
            .copied()
            .filter(|&i| i != d && raw[i].is_some() && self.through(i, d, signal))
            .collect()
    }
    fn recover(
        &self,
        lower: &Lower,
        t: &[Token],
        raw: &Row,
        d: usize,
        signal: Signal,
    ) -> Option<usize> {
        if self.context_paths(t, raw, d, signal).is_empty() {
            return None;
        }
        lower.bind(d, t)
    }
    fn report(&self, lower: &Lower) {
        for (index, w) in self.words.iter().enumerate() {
            let members = w
                .members
                .iter()
                .map(|&id| lower.name(id))
                .collect::<Vec<_>>();
            println!(
                "  H{index} {:.4?} 发现 {} 复核 {} 成员 {members:?}",
                w.atoms.base, w.fit_count, w.check_count
            );
        }
        self.higher.report(lower);
    }
}

fn hold_only(raw: &Row, keep: &[usize]) -> Row {
    let mut masked = vec![None; raw.len()];
    for &id in keep {
        masked[id] = raw[id];
    }
    masked
}

#[derive(Default)]
struct Counts {
    base: usize,
    filled: usize,
    hits: usize,
    extra: usize,
    dual: usize,
    lost: usize,
    independent: usize,
    additions: usize,
    false_additions: usize,
    shuffled: usize,
    zero: usize,
    expected: usize,
    dual_events: usize,
    wrong_dual: usize,
    without_g: usize,
    g_hits: usize,
    g_wrong: usize,
    distinct: usize,
    new_dual: usize,
    skipped: usize,
    forced_hits: usize,
    forced_wrong: usize,
    downstream_hits: usize,
    downstream_wrong: usize,
}

fn evaluate(
    student: &Student,
    lower: &Lower,
    lex: &Lexicon,
    raw: &str,
    seed: u64,
    name: &str,
    verbose: bool,
) {
    let mut count = Counts::default();
    let mut passed = vec![];
    for (i, case) in stories(raw).iter().enumerate() {
        let t = lower.encoder.surface(case.event, false);
        let (branches, skipped) = lower.dispatch(&t, false);
        let baseline = student.answer(case.event, Relay::Both, false);
        let present = lower.verified(t.clone(), false);
        let mut augmented = baseline.clone();
        let mut just_h = baseline.clone();
        let mut conclusions = Answer::new();
        let mut dual = Answer::new();
        let mut via_g = Answer::new();
        let mut removed = Answer::new();
        let mut cross = Answer::new();
        let mut shuffled = Answer::new();
        let mut zero = Answer::new();
        let mut trace = vec![];
        // Diagnostic only. Query each previously skipped workbench on
        // the same surface and keep these outputs off the main path.
        let mut forced = Answer::new();
        let mut downstream = Answer::new();
        if raw == COMPOSITION {
            count.skipped += skipped.len();
            let mut probe = vec![None; branches.len()];
            for id in skipped {
                if let Some((p, _)) = lower.fields[id].predict_view(&t, None) {
                    probe[id] = Some(p);
                    forced.insert(lower.render(id, &t, p));
                }
            }
            for d in 0..probe.len() {
                if let Some(p) = lex.recover(lower, &t, &probe, d, Signal::Learned) {
                    downstream.insert(lower.render(d, &t, p));
                }
            }
            if verbose {
                println!("  补查 {forced:?} 经高层 {downstream:?}");
            }
        }
        for d in 0..lower.fields.len() {
            for (signal, bag) in [(Signal::Permuted, &mut shuffled), (Signal::Zero, &mut zero)] {
                if let Some(p) = lex.recover(lower, &t, &branches, d, signal) {
                    bag.insert(lower.render(d, &t, p));
                }
            }
            let Some(pos) = lex.recover(lower, &t, &branches, d, Signal::Learned) else {
                continue;
            };
            let phrase = lower.render(d, &t, pos);
            conclusions.insert(phrase.clone());
            if present[d].is_none() {
                augmented.insert(phrase.clone());
            }
            if lex.paths(&branches, d, Signal::NoHigher).is_empty() {
                via_g.insert(phrase.clone());
                if verbose {
                    trace.push(format!("G → {phrase}"));
                }
            } else if present[d].is_none() {
                just_h.insert(phrase.clone());
            }
            let paths = lex.context_paths(&t, &branches, d, Signal::Learned);
            let mut verified = false;
            let mut lost = false;
            let mut distinct = false;
            for (j, &b) in paths.iter().enumerate() {
                for &c in paths.iter().skip(j + 1) {
                    let run = |keep: &[usize]| {
                        lex.recover(lower, &t, &hold_only(&branches, keep), d, Signal::Learned)
                    };
                    if run(&[b]) != Some(pos)
                        || run(&[c]) != Some(pos)
                        || run(&[b, c]) != Some(pos)
                        || run(&[]).is_some()
                    {
                        continue;
                    }
                    let mut rest = branches.clone();
                    rest[b] = None;
                    rest[c] = None;
                    lost |= lex.recover(lower, &t, &rest, d, Signal::Learned).is_none();
                    distinct |= lex.routes[&b].0 != lex.routes[&c].0;
                    if !verified && verbose {
                        trace.push(format!("{} / {} → {phrase}", lower.name(b), lower.name(c)));
                    }
                    verified = true;
                }
            }
            if verified {
                dual.insert(phrase.clone());
            }
            if lost {
                removed.insert(phrase.clone());
            }
            if distinct {
                cross.insert(phrase);
            }
        }
        // The answer key is first accessed after all interventions.
        let expected: Answer = case.rest.iter().map(|c| c.to_string()).collect();
        count.forced_hits += forced.intersection(&expected).count();
        count.forced_wrong += forced.difference(&expected).count();
        for p in downstream.difference(&conclusions) {
            if expected.contains(p) {
                count.downstream_hits += 1;
            } else {
                count.downstream_wrong += 1;
            }
        }
        count.g_hits += via_g.intersection(&expected).count();
        count.g_wrong += via_g.difference(&expected).count();
        count.lost += removed.intersection(&expected).count();
        count.distinct += cross.intersection(&expected).count();
        count.base += usize::from(baseline == expected);
        count.filled += usize::from(augmented == expected);
        count.without_g += usize::from(just_h == expected);
        if augmented == expected {
            passed.push(i + 1);
        }
        count.expected += expected.len();
        count.independent += usize::from(conclusions == expected);
        count.hits += conclusions.intersection(&expected).count();
        count.extra += conclusions.difference(&expected).count();
        count.shuffled += shuffled.intersection(&expected).count();
        count.zero += zero.len();
        count.dual += dual.intersection(&expected).count();
        count.dual_events += usize::from(!dual.is_disjoint(&expected));
        count.wrong_dual += dual.difference(&expected).count();
        for p in augmented.difference(&baseline) {
            if expected.contains(p) {
                count.additions += 1;
                count.new_dual += usize::from(dual.contains(p));
            } else {
                count.false_additions += 1;
            }
        }
        if verbose {
            println!(
                "  {} {} 原答 {baseline:?} 补全 {augmented:?}",
                i + 1,
                case.event
            );
            println!("    遮目标 {conclusions:?} 双路 {trace:?}");
        }
    }
    println!("seed {seed} {name} 原答 {} 补全 {} 遮目标整题 {} 后文 {}/{} 多报 {} 双路正确 {} 双路错误 {} 双路覆盖 {} 双关消失 {} 新增 {} 新错 {} 置换命中 {} 清零输出 {}",
        count.base,count.filled,count.independent,count.hits,count.expected,count.extra,count.dual,count.wrong_dual,count.dual_events,count.lost,count.additions,count.false_additions,count.shuffled,count.zero);
    println!(
        "  关闭G整题 {} G独有遮挡命中 {} G误报 {} 跨H双路 {} 新增中双路 {}",
        count.without_g, count.g_hits, count.g_wrong, count.distinct, count.new_dual
    );
    if raw == COMPOSITION {
        println!(
            "seed {seed} {name}补查 未调 {} 直接正确 {} 错误 {} 高层额外正确 {} 错误 {}",
            count.skipped,
            count.forced_hits,
            count.forced_wrong,
            count.downstream_hits,
            count.downstream_wrong
        );
        println!("  补全通过 {passed:?}");
    }
}

pub(super) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let dynamic = args.first().is_some_and(|a| a == "--grow");
    let search = match args.first().map(String::as_str) {
        Some("--explore") => Some(agenda::Mode::Explore),
        Some("--contrast") => Some(agenda::Mode::Contrast),
        Some("--equivalent") => Some(agenda::Mode::Equivalent),
        Some("--third") => Some(agenda::Mode::Third),
        Some("--experience") => Some(agenda::Mode::Experience),
        Some("--uncertainty") => Some(agenda::Mode::Uncertainty),
        Some("--ask") => Some(agenda::Mode::Ask),
        Some("--cycle") => Some(agenda::Mode::Cycle),
        _ => None,
    };
    let bidirectional = args.first().is_some_and(|a| a == "--feedback");
    let args = if dynamic || bidirectional || search.is_some() {
        &args[1..]
    } else {
        args
    };
    let seeds = match args {
        [] => vec![31, 57, 101, 2048, 20261213],
        [s] => vec![s.parse::<u64>()?],
        _ => {
            return Err(
                "usage: test-event-attention --recursive --abstract [--feedback|--grow|--explore|--contrast|--equivalent|--third|--experience|--uncertainty|--ask|--cycle] [seed]"
                    .into(),
            )
        }
    };
    for seed in seeds {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let snapshot = HippocampusPrefix::capture(&memory);
        let brain = build(&memory, seed, false)?;
        let raw = stories(STORIES);
        let (mut student, rows, mut lex) = course::study(&memory, &brain, seed, &raw, None)?;
        let lower = Lower::new(&student)?;
        let (n, held, total) = lex.higher.stats();
        let (hits, trials) = lex.higher.placebo(&lex.words);
        println!("seed {seed} 高层 {n} 留一类 {held}/{total} 错组对照 {hits}/{trials}");
        println!(
            "seed {seed} 低层 {} 候选 {} 验证 {} 成员 {}",
            lower.fields.len(),
            discover(&rows[..rows.len() * 3 / 4], lower.fields.len()).len(),
            lex.words.len(),
            lex.routes.len()
        );
        if seed == 31 || !args.is_empty() {
            lex.report(&lower);
        }
        for (name, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
            evaluate(
                &student,
                &lower,
                &lex,
                raw,
                seed,
                name,
                name == "组合" && (seed == 31 || !args.is_empty()),
            );
        }
        if dynamic {
            grow::run(&student, &mut lex, &rows, seed)?;
        }
        if let Some(mode) = search {
            agenda::run(
                &lower,
                &mut lex,
                &rows,
                seed,
                seed == 31 || !args.is_empty(),
                mode,
            );
        }
        if bidirectional {
            feedback::run(&mut student, &mut lex, &rows, seed)?;
        }
        snapshot.verify(&memory)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certified_words_need_two_branches_and_reject_a_check_counterexample() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let mut student = Student::new(&memory, &brain, 31, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            student.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&student).unwrap();
        let mut rows = observations(&lower);
        let lex = Lexicon::fit(&lower, &rows, 31);
        assert!(!lex.words.is_empty());
        let empty = vec![None; lower.fields.len()];
        let mut alternatives = 0;
        for w in &lex.words {
            assert!(w.members.len() >= 2 && w.fit_count >= 2 && w.check_count > 0);
            for &d in &w.members {
                let others: Vec<_> = w.members.iter().copied().filter(|i| *i != d).collect();
                assert!(lex.paths(&empty, d, Signal::Learned).is_empty());
                let mut target_only = empty.clone();
                target_only[d] = Some(0);
                assert!(lex.paths(&target_only, d, Signal::Learned).is_empty());
                for &src in &others {
                    let mut raw = empty.clone();
                    raw[src] = Some(0);
                    assert_eq!(lex.paths(&raw, d, Signal::Learned), vec![src]);
                    assert!(lex.paths(&raw, d, Signal::Zero).is_empty());
                    raw[d] = Some(1);
                    assert_eq!(lex.paths(&raw, d, Signal::Learned), vec![src]);
                }
                alternatives += usize::from(others.len() >= 2);
            }
        }
        assert!(alternatives > 0);
        // A shared external consequence must survive either H in isolation,
        // but not a broken H -> G link. Don't name any continuation.
        let mut found = false;
        for d in 0..lower.fields.len() {
            if lex.routes.contains_key(&d) {
                continue;
            }
            let mut origins = BTreeSet::new();
            for (&src, &(idx, _)) in &lex.routes {
                let mut raw = empty.clone();
                raw[src] = Some(0);
                if !lex.paths(&raw, d, Signal::Learned).is_empty() {
                    assert!(lex.paths(&raw, d, Signal::NoHigher).is_empty());
                    assert!(lex.paths(&raw, d, Signal::Zero).is_empty());
                    origins.insert(idx);
                }
            }
            if origins.len() >= 2 {
                found = true;
                let mut counter = observations(&lower);
                let start = counter.len() * 3 / 4;
                let src = lex.words[*origins.first().unwrap()].members[0];
                counter[start..]
                    .iter_mut()
                    .find(|r| r.raw[src].is_some())
                    .unwrap()
                    .truth[d] = None;
                let rejected = Lexicon::fit(&lower, &counter, 31);
                assert!(!rejected.through(src, d, Signal::Learned));
            }
        }
        assert!(found);
        assert!(lex.higher.placebo(&lex.words).1 > 0);
        // Keep the discovery rows fixed. One disagreement in the held
        // out activations must prevent certification of the affected word.
        let id = lex.words[0].members[0];
        let start = rows.len() * 3 / 4;
        let row = rows[start..]
            .iter_mut()
            .find(|r| r.raw[id].is_some())
            .unwrap();
        row.raw[id] = None;
        let invalid = Lexicon::fit(&lower, &rows, 31);
        assert!(!invalid.routes.contains_key(&id));
    }
}
