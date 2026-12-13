//! A contradiction is a request to look for contrasting observations.
//! It supplies neither a negative teacher label nor an extra coordinate.
use super::*;

type Address = (usize, Vec<Cue>);
type Credits = BTreeMap<(String, usize), String>;

#[derive(Default)]
pub(crate) struct Feedback {
    // Keep unresolved sources for inspection. Only installed gates may vote.
    pending: BTreeMap<Address, Evidence>,
    routes: Vec<Branch>,
    submitted: usize,
}

#[derive(Default)]
struct Report {
    unilateral: usize,
    unmatched: usize,
    pairs: usize,
    tested: usize,
    feasible: usize,
    blocked: usize,
    trials: usize,
    split: usize,
}

enum Cell {
    Single([Vector; 2]),
    Split(Trial),
}

struct Branch {
    model: Local,
    cell: Cell,
    gate: Gate,
    binder: binding::Binding,
    common: Group,
    domain: Group,
    cues: Vec<Cue>,
    field: usize,
}

fn matches(cues: &[Cue], words: &[String], at: Option<&usize>) -> bool {
    if cues.is_empty() {
        return false;
    }
    if cues.iter().all(|c| c.1.is_none()) {
        return cues.iter().all(|c| words.contains(&c.0));
    }
    let mut positions = (0..words.len()).filter(|i| {
        cues.iter().all(|(word, offset)| match offset {
            None => words.contains(word),
            Some(k) => i.checked_add_signed(*k).and_then(|j| words.get(j)) == Some(word),
        })
    });
    positions.next().is_some_and(|i| at.is_none_or(|p| *p == i)) && positions.next().is_none()
}

impl Feedback {
    pub(crate) fn record(&mut self, d: usize, inquiry: &Inquiry) {
        let mut cues = inquiry.selected.clone();
        cues.sort();
        let ev = self.pending.entry((d, cues)).or_default();
        for i in 0..2 {
            ev.support[i].extend(&inquiry.evidence.support[i]);
            ev.contrary[i].extend(&inquiry.evidence.contrary[i]);
        }
        self.submitted += 1;
    }

    pub(crate) fn learn(
        &mut self,
        lower: &Lower,
        corpus: &Corpus,
        credits: Option<&Credits>,
        seed: u64,
    ) {
        let discovery = Corpus::index(corpus.events.iter().filter(|o| !o.check).cloned().collect());
        let mut report = Report::default();
        let mut solved = Vec::new();
        for ((d, cues), ev) in &self.pending {
            let yes = &ev.support[0];
            let no = &ev.contrary[0];
            if yes.is_empty() || no.is_empty() {
                report.unilateral += 1;
                continue;
            }
            // Never use the check partition to nominate the changed fields.
            // Require two disjoint pairs *inside* the selected condition.
            let bases: BTreeSet<_> = discovery
                .events
                .iter()
                .filter(|o| yes.contains(&o.line))
                .map(|o| &o.bindings)
                .collect();
            let before = report.pairs;
            let installed = self.routes.len();
            let mut domains = BTreeSet::new();
            for base in bases {
                for (other, witnesses) in contrasts_where(lower, &discovery, base, |a, b| {
                    yes.contains(&a) && no.contains(&b)
                }) {
                    // A missing consequence alone is not evidence for a branch.
                    if other.contains_key(d) || !other.keys().any(|k| !base.contains_key(k)) {
                        continue;
                    }
                    report.pairs += 1;
                    let witness = witnesses.independent().unwrap();
                    let mut rng = FastRng::new(seed);
                    let model = Local::fit_for(lower, &discovery, std::iter::once(base), &mut rng);
                    let Some(id) = model.examples.iter().position(|p| *p == pattern(base)) else {
                        continue;
                    };
                    let normals = model.normals();
                    if model.decode(model.codes[id]) != pattern(base)
                        || !pattern(&other).iter().all(|k| normals.contains_key(k))
                    {
                        continue;
                    }
                    report.tested += 1;
                    let cell = match resolve(
                        lower, &discovery, &model, &normals, id, base, &other, witness, &mut rng,
                    ) {
                        Resolution::Inconclusive => continue,
                        Resolution::Fits(v) => {
                            report.feasible += 1;
                            Cell::Single([model.codes[id], v])
                        }
                        Resolution::Blocked(trial) => {
                            report.blocked += 1;
                            let Some(t) = trial else { continue };
                            report.trials += 1;
                            Cell::Split(t)
                        }
                    };
                    // A numerical capacity certificate alone cannot install a rule.
                    // Position variants of the same two sets of fields use
                    // the same gate and rebind on the current input.
                    let signature = (fields(base), fields(&other));
                    if domains.contains(&signature) {
                        continue;
                    }
                    let Some(branch) =
                        Branch::validate(model, cell, *d, cues, lower, corpus, credits, seed)
                    else {
                        continue;
                    };
                    report.split += usize::from(matches!(branch.cell, Cell::Split(_)));
                    domains.insert(signature);
                    self.routes.push(branch);
                }
            }
            if report.pairs == before {
                report.unmatched += 1;
            }
            if self.routes.len() > installed {
                solved.push((*d, cues.clone()));
            }
        }
        let grouped = self.pending.len();
        for key in solved {
            self.pending.remove(&key);
        }
        println!(
            "复核冲突 送达 {} 去重 {} 发现集缺一侧 {} 无独立对照 {} 待探索 {}",
            self.submitted,
            grouped,
            report.unilateral,
            report.unmatched,
            self.pending.len()
        );
        println!(
            "复核分房 对照 {} 几何检查 {} 原空间可解 {} 不可行 {} 试房 {} 通过门控 {} 启用新房 {}",
            report.pairs,
            report.tested,
            report.feasible,
            report.blocked,
            report.trials,
            self.routes.len(),
            report.split
        );
    }

    pub(crate) fn replay(&self, lower: &Lower, r: &mut Replay) -> (bool, bool) {
        if self.routes.is_empty() {
            return (false, false);
        }
        let before = r.picked().clone();
        let mut proposed = false;
        for branch in &self.routes {
            if let Some(next) = branch.propose(lower, &r.words, &r.original) {
                proposed = true;
                r.propose(next, &branch.common);
            }
        }
        (proposed, &before != r.picked())
    }
}

impl Cell {
    fn route<'a>(&'a self, model: &'a Local) -> Route<'a> {
        match self {
            Self::Single(v) => Route::Single(model, *v),
            Self::Split(t) => Route::Split(model, t),
        }
    }
}

impl Branch {
    fn validate(
        model: Local,
        cell: Cell,
        field: usize,
        cues: &[Cue],
        lower: &Lower,
        corpus: &Corpus,
        credits: Option<&Credits>,
        seed: u64,
    ) -> Option<Self> {
        let route = cell.route(&model);
        let sides = [fields(&route.read(0)?), fields(&route.read(1)?)];
        let common: Group = sides[0].intersection(&sides[1]).copied().collect();
        let domain: Group = sides[0].union(&sides[1]).copied().collect();
        if common.is_empty() || sides[0] == sides[1] {
            return None;
        }
        let mut train = vec![];
        let mut check = vec![];
        let mut used = BTreeSet::new();
        // A second question on the same approved sentence is not a new source.
        for o in &corpus.events {
            let active = fields(&o.bindings);
            if !matches(cues, &o.words, o.bindings.get(&field))
                || !common.is_subset(&active)
                || !active.is_subset(&domain)
            {
                continue;
            }
            let choice = sides.iter().position(|s| *s == active)?;
            if let Some(credits) = credits {
                let text = o.prompt.clone();
                let sources: BTreeSet<_> = active
                    .difference(&common)
                    .map(|&d| credits.get(&(text.clone(), d)))
                    .collect::<Option<_>>()?;
                if sources.is_empty() || sources.iter().any(|s| used.contains(*s)) {
                    return None;
                }
                used.extend(sources);
            }
            let sample = Sample {
                line: o.line,
                words: &o.words,
                choice,
                output: &o.bindings,
                free: None,
            };
            if o.check {
                check.push(sample)
            } else {
                train.push(sample)
            }
        }
        if !(0..2).all(|i| {
            train.iter().filter(|r| r.choice == i).count() >= 2
                && check.iter().any(|r| r.choice == i)
        }) {
            return None;
        }
        let gate = Gate::fit(lower.encoder, &train, seed, None)?;
        let mut examples = vec![];
        for r in &train {
            for (&d, &at) in r.output {
                if open(lower, d) {
                    examples.push((
                        lower.encoder.occurrences(r.words, false),
                        &lower.fields[d].kind,
                        at,
                    ));
                }
            }
        }
        let binder = binding::Binding::from_observations(examples, seed);
        // Re-read both coordinates and rebind all actors on previously unseen
        // examples before exposing this frozen gate to the ordinary reader.
        for r in train.iter().chain(&check) {
            let i = gate.choose(lower.encoder, r.words)?;
            if i != r.choice || emit(&route, &binder, lower, r.words, i)?.ne(r.output) {
                return None;
            }
        }
        Some(Self {
            model,
            cell,
            gate,
            binder,
            common,
            domain,
            cues: cues.to_vec(),
            field,
        })
    }

    fn propose(&self, lower: &Lower, words: &[String], original: &Output) -> Option<Output> {
        let active = fields(original);
        if !self.common.is_subset(&active)
            || !active.is_subset(&self.domain)
            || !matches(&self.cues, words, original.get(&self.field))
        {
            return None;
        }
        let i = self.gate.choose(lower.encoder, words)?;
        let next = emit(&self.cell.route(&self.model), &self.binder, lower, words, i)?;
        matches(&self.cues, words, next.get(&self.field)).then_some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Geometric fixtures only. No course or evaluation files are changed.
    fn fixture(run: impl FnOnce(&Lower, &Corpus, &Inquiry)) {
        let memory = SlimHippocampus::from_corpus(std::iter::empty(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let encoder = Encoder::learn(&memory, &brain, &[], &BTreeMap::new(), 31);
        let fields = ["c", "a", "b"]
            .map(|s| Field::initialize(Continuation::Sentence(s.into()), &[], &encoder, 31).0);
        let lower = Lower {
            input: None,
            encoder: &encoder,
            fields: fields.iter().collect(),
            layers: vec![],
        };
        let mut events = vec![];
        for i in 0..4 {
            for j in 0..2 {
                let bindings = Output::from([(0, 0), (1 + j, 0)]);
                events.push(Observation {
                    prompt: format!("xu{j}n{i}"),
                    line: events.len() + 1,
                    check: i == 3,
                    words: vec!["x".into(), format!("u{j}"), format!("n{i}")],
                    consequences: bindings.keys().map(|&d| lower.name(d)).collect(),
                    copied: Group::new(),
                    bindings,
                });
            }
        }
        let corpus = Corpus::index(events);
        let cues = vec![("x".to_string(), None)];
        let mut evidence = Evidence::default();
        for check in [false, true] {
            corpus.find(&lower, 1, &cues, check, &mut evidence);
        }
        let q = Inquiry {
            selected: cues,
            evidence,
            first: vec![],
            initial: Evidence::default(),
            queries: 1,
        };
        run(&lower, &corpus, &q)
    }

    #[test]
    fn signed_cue_requires_a_unique_matching_occurrence() {
        let cues = vec![("a".to_string(), Some(-1))];
        let words = ["a", "x", "a", "y"].map(str::to_owned);
        assert!(matches(&cues, &words[..2], Some(&1)));
        assert!(!matches(&cues, &words[..2], Some(&0)));
        assert!(!matches(&cues, &words, None));
    }

    #[test]
    fn repeated_conflicts_cannot_supply_a_second_pair_or_a_holdout() {
        fixture(|lower, corpus, q| {
            let mut queue = Feedback::default();
            let mut sparse = q.clone();
            sparse.evidence.support[0] = Group::from([1]);
            for _ in 0..5 {
                queue.record(1, &sparse);
            }
            assert_eq!(queue.pending.len(), 1);
            queue.learn(lower, corpus, None, 31);
            assert_eq!(queue.pending.len(), 1);
            assert!(queue.routes.is_empty());
            let mut other = Feedback::default();
            other.record(1, q);
            let discovery =
                Corpus::index(corpus.events.iter().filter(|o| !o.check).cloned().collect());
            other.learn(lower, &discovery, None, 31);
            assert!(other.routes.is_empty());
            assert_eq!(other.pending.len(), 1);
        });
    }

    #[test]
    fn reusable_3d_branch_and_conflict_room_both_rebind_and_protect_old_predictions() {
        fixture(|lower, corpus, q| {
            let mut queue = Feedback::default();
            queue.record(1, q);
            queue.learn(lower, corpus, None, 31);
            assert_eq!(queue.routes.len(), 1);
            assert!(matches!(queue.routes[0].cell, Cell::Single(_)));
            let old = &corpus.events[0].bindings;
            let other = &corpus.events[1].bindings;
            let mut decoder = Decoder::new(vec![[1., 0., 0.]; 3]);
            // Common readout and the alternative require opposite signs
            // on the same coordinate. No unit vector can activate both.
            for (i, x) in [1., 1., -1.].into_iter().enumerate() {
                decoder.pages[0].weights[i * 3][0] = x;
            }
            let model = Local {
                decoder,
                keys: vec![(0, 0), (1, 0), (2, 0)],
                codes: vec![[1., 0., 0.]],
                examples: vec![pattern(old)],
            };
            let normals = model.normals();
            let result = resolve(
                lower,
                corpus,
                &model,
                &normals,
                0,
                old,
                other,
                [(1, 2), (3, 4)],
                &mut FastRng::new(31),
            );
            let Resolution::Blocked(Some(trial)) = result else {
                panic!("no certified room")
            };
            assert_eq!(normals, model.normals());
            assert_eq!(model.decode(model.codes[0]), pattern(old));
            let branch = Branch::validate(
                model,
                Cell::Split(trial),
                1,
                &q.selected,
                lower,
                corpus,
                None,
                31,
            )
            .unwrap();
            queue.routes.push(branch);
            for route in &queue.routes {
                assert_eq!(
                    route.propose(lower, &corpus.events[7].words, old).as_ref(),
                    Some(other)
                );
                assert!(route.propose(lower, &["z".into()], old).is_none());
            }
            let mut replay = Replay {
                words: corpus.events[7].words.clone(),
                original: old.clone(),
                protected: old.clone(),
                options: BTreeSet::new(),
                skipped: [0; 4],
            };
            assert_eq!(queue.replay(lower, &mut replay), (true, false));
            assert_eq!(replay.picked(), old);
            replay.protected.clear();
            assert_eq!(queue.replay(lower, &mut replay), (true, true));
            assert_eq!(replay.picked(), other);
        });
    }
}
