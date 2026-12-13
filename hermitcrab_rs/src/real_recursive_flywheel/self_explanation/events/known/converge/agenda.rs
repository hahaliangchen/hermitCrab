//! Event-local search on top of the grown lexicon. Training learns
//! which local probes were reliable. No answer key enters a search.
use super::super::explore::{anchors, window, Anchor};
use super::*;
mod contrast;
pub(crate) use contrast::Classroom;
pub(super) use contrast::Tutor;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Cell {
    Field(usize),
    H(usize, usize),
    G(usize, usize),
}
type Path = BTreeSet<Cell>;

#[derive(Default)]
struct Support {
    observed: usize,
    contradicted: bool,
}

// This index stores only the reliability of a query, not its answer.
// Recompute one independent field without relaying any sibling messages.
#[derive(Default)]
pub(super) struct Probes {
    stable: BTreeMap<(Anchor, usize), Support>,
    calls: BTreeMap<usize, BTreeSet<usize>>,
    hits: BTreeMap<usize, BTreeSet<usize>>,
    local: BTreeMap<Anchor, BTreeSet<usize>>,
    implied: BTreeMap<usize, BTreeSet<usize>>,
}

fn local_prediction(f: &Field, local: &[Token], skip: usize) -> Option<usize> {
    let (pos, _) = f.predict(local)?;
    Some(pos + usize::from(pos >= skip && matches!(f.kind, Continuation::Span(..))))
}

impl Probes {
    fn fit(lower: &Lower, rows: &[Example]) -> Self {
        let mut book = Self::default();
        for (idx, r) in rows.iter().enumerate() {
            let t = lower.encoder.surface(r.event, false);
            for d in dispatch(lower, &t) {
                book.calls.entry(d).or_default().insert(idx);
            }
            for (d, p) in r.truth.iter().enumerate() {
                if p.is_some() {
                    book.hits.entry(d).or_default().insert(idx);
                }
            }
            let mut seen = BTreeSet::new();
            for (skip, tok) in t.iter().enumerate() {
                let local = window(lower.encoder, &t, skip);
                for (d, f) in lower.fields.iter().enumerate() {
                    let Some(p) = local_prediction(f, &local, skip) else {
                        continue;
                    };
                    for a in anchors(tok) {
                        let key = (a, d);
                        let first = seen.insert(key.clone());
                        let entry = book.stable.entry(key).or_default();
                        if r.truth[d] != Some(p) {
                            entry.contradicted = true;
                        } else if first {
                            entry.observed += 1;
                        }
                    }
                }
            }
        }
        for ((a, d), s) in &book.stable {
            if s.observed >= 2 && !s.contradicted {
                book.local.entry(a.clone()).or_default().insert(*d);
            }
        }
        for (&k, calls) in &book.calls {
            if calls.len() < 2 {
                continue;
            }
            for (&d, hits) in &book.hits {
                if d != k && calls.is_subset(hits) {
                    book.implied.entry(k).or_default().insert(d);
                }
            }
        }
        book
    }
    // Exactly the admission conditions for a cold field in replay:
    // either a stable local probe or an unblocked triggering readout.
    // H/G bids remain free to derive any field, even one omitted here.
    fn eligible(&self, t: &[Token], asked: &BTreeSet<usize>, blocked: &Path) -> BTreeSet<usize> {
        let mut ids = asked.clone();
        for a in t.iter().flat_map(anchors) {
            if let Some(local) = self.local.get(&a) {
                ids.extend(local);
            }
        }
        for k in asked {
            if !blocked.contains(&Cell::Field(*k)) {
                if let Some(implied) = self.implied.get(k) {
                    ids.extend(implied);
                }
            }
        }
        ids
    }

    fn trigger(&self, d: usize, asked: &BTreeSet<usize>, blocked: &Path) -> Option<usize> {
        asked.iter().copied().find(|&k| {
            !blocked.contains(&Cell::Field(k))
                && self.implied.get(&k).is_some_and(|ids| ids.contains(&d))
        })
    }
    fn compatible(&self, d: usize, other: usize) -> bool {
        self.hits
            .get(&d)
            .zip(self.hits.get(&other))
            .is_some_and(|(a, b)| !a.is_disjoint(b))
    }
    fn probe(
        &self,
        lower: &Lower,
        t: &[Token],
        d: usize,
        anticipated: bool,
    ) -> Option<(usize, bool)> {
        let mut positions = BTreeSet::new();
        let mut supported = BTreeSet::new();
        for (skip, tok) in t.iter().enumerate() {
            let stable = anchors(tok).any(|a| {
                self.stable
                    .get(&(a, d))
                    .is_some_and(|s| s.observed >= 2 && !s.contradicted)
            });
            if !stable && !anticipated {
                continue;
            }
            let local = window(lower.encoder, t, skip);
            if let Some(p) = local_prediction(lower.fields[d], &local, skip) {
                positions.insert(p);
                if stable {
                    supported.insert(p);
                }
            }
        }
        let joint = supported.is_empty();
        let candidates = if joint { positions } else { supported };
        let at = match candidates.len() {
            0 => return None,
            1 => *candidates.first()?,
            _ => lower.layers[d]
                .binding
                .as_ref()?
                .locate(t, &lower.fields[d].kind, &candidates)?,
        };
        Some((at, joint))
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Claim {
    at: usize,
    via: Path,
    local: bool,
}

#[derive(Clone)]
struct Bid {
    score: f64,
    via: Path,
    // Source for the observed SO(3) bridge, or the H branch delivering G.
    parent: Option<usize>,
    local: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Dense,
    Repeat,
    Retire,
    Explore,
}

#[derive(Default)]
struct Ledger {
    queue: BTreeMap<Cell, Bid>,
    retired: Path,
    parked: Path,
    swapped: bool,
    blocked: Path,
    known: BTreeMap<usize, Claim>,
    order: Vec<Cell>,
    repeated: usize,
    cold: usize,
    windows: usize,
    weak_slots: usize,
    conflicts: usize,
}

impl Ledger {
    fn available(&self, key: Cell) -> bool {
        !self.blocked.contains(&key) && !self.retired.contains(&key) && !self.parked.contains(&key)
    }
    fn offer(&mut self, key: Cell, bid: Bid) {
        if !self.available(key) || bid.via.contains(&key) || !self.blocked.is_disjoint(&bid.via) {
            return;
        }
        if self.queue.get(&key).is_none_or(|old| old.score < bid.score) {
            self.queue.insert(key, bid);
        }
    }
    fn take(&mut self) -> Option<(Cell, Bid)> {
        // Finish the initial direct readouts before filling absent facts.
        // A strong parent must not let its binder preempt an original pointer.
        let direct = |k: &Cell, b: &Bid| matches!(k, Cell::Field(_)) && b.score > 0.;
        let key = *self
            .queue
            .iter()
            .max_by(|(ka, a), (kb, b)| {
                direct(ka, a)
                    .cmp(&direct(kb, b))
                    .then_with(|| a.score.total_cmp(&b.score))
                    .then_with(|| kb.cmp(ka))
            })?
            .0;
        let bid = self.queue.remove(&key)?;
        self.order.push(key);
        Some((key, bid))
    }
    fn remember(&mut self, d: usize, claim: Claim) {
        if let Some(old) = self.known.get(&d) {
            self.conflicts += usize::from(old.at != claim.at);
        } else {
            self.known.insert(d, claim);
        }
    }
}

// Every pass owns its own queue, masks and proof history. Only the
// frozen student and the original surface are common to two solutions.
struct Event<'a> {
    lower: &'a Lower<'a>,
    lex: &'a Lexicon,
    probes: &'a Probes,
    t: Vec<Token>,
    anon: Vec<Token>,
    asked: BTreeSet<usize>,
}

fn dispatch(lower: &Lower, t: &[Token]) -> BTreeSet<usize> {
    let mut asked = BTreeSet::new();
    let mut offset = 0;
    for layer in &lower.encoder.frozen {
        let ids = layer.routes.as_ref().unwrap().queried(t);
        asked.extend(ids.into_iter().map(|i| i + offset));
        offset += layer.fields.len();
    }
    asked
}
impl<'a> Event<'a> {
    fn new(lower: &'a Lower<'a>, lex: &'a Lexicon, probes: &'a Probes, event: &str) -> Self {
        let encode = |anon| {
            if let Some((words, view)) = lower.input {
                let mut t = lower.encoder.occurrences(words, anon);
                if let Some(view) = view {
                    view.apply_event(&mut t);
                }
                t
            } else {
                lower.encoder.surface(event, anon)
            }
        };
        let t = encode(false);
        let anon = encode(true);
        let asked = dispatch(lower, &t);
        Self {
            lower,
            lex,
            probes,
            t,
            anon,
            asked,
        }
    }

    fn search(&self, blocked: Path, policy: Policy, budget: usize) -> Ledger {
        self.replay(blocked, policy, budget, None)
    }

    fn replay(
        &self,
        blocked: Path,
        policy: Policy,
        budget: usize,
        mut exchange: Option<(Cell, Cell)>,
    ) -> Ledger {
        let mut log = Ledger {
            blocked,
            ..Default::default()
        };
        let mut predictions = BTreeMap::new();
        let available = if policy == Policy::Explore {
            self.probes.eligible(&self.t, &self.asked, &log.blocked)
        } else {
            (0..self.lower.fields.len()).collect()
        };
        for d in available {
            let f = self.lower.fields[d];
            let key = Cell::Field(d);
            if !log.available(key) || (policy == Policy::Retire && !self.asked.contains(&d)) {
                continue;
            }
            let score = if self.asked.contains(&d) {
                let p = f.predict(&self.t);
                predictions.insert(d, p);
                p.map_or(0., |v| v.1)
            } else {
                0.
            };
            log.offer(
                key,
                Bid {
                    score,
                    via: Path::new(),
                    parent: None,
                    local: false,
                },
            );
        }
        // Reuse the student's learned binding step on the visible direct
        // fields only. Record every contributing pointer as a dependency
        // of a role claim. H only consumes the source's presence, never
        // this joint pointer. A fresh masked pass recomputes both.
        let mut pointers = BTreeMap::new();
        let mut offset = 0;
        for layer in &self.lower.encoder.frozen {
            let mut visible: Vec<_> = (0..layer.fields.len())
                .filter_map(|j| {
                    let (p, _) = predictions.get(&(offset + j)).copied().flatten()?;
                    Some((j, p))
                })
                .collect();
            let deps: Path = visible
                .iter()
                .filter_map(|&(j, _)| {
                    matches!(layer.fields[j].kind, Continuation::Span(..))
                        .then_some(Cell::Field(offset + j))
                })
                .collect();
            recursive::reassign(&mut visible, &layer.fields, &self.t, layer.binding.as_ref());
            for (j, at) in visible {
                if layer.binding.is_some() && deps.contains(&Cell::Field(offset + j)) {
                    pointers.insert(offset + j, (at, deps.clone()));
                }
            }
            offset += layer.fields.len();
        }
        for _ in 0..budget {
            // Intervene only when both candidates are actually available.
            // Exchange priorities, never add or copy their 3D coordinates.
            let Some((mut key, mut bid)) = log.take() else {
                break;
            };
            if let Some((a, b)) = exchange {
                if key == a || key == b {
                    let other = if key == a { b } else { a };
                    if let Some(other_bid) = log.queue.remove(&other) {
                        log.queue.insert(key, bid);
                        bid = other_bid;
                        key = other;
                        *log.order.last_mut().unwrap() = key;
                        log.swapped = true;
                        exchange = None;
                    }
                }
            }
            let mut path = bid.via.clone();
            path.insert(key);
            let mut valid = false;
            match key {
                Cell::Field(d) => {
                    let f = self.lower.fields[d];
                    let raw = match predictions.get(&d) {
                        Some(x) => *x,
                        None if policy != Policy::Retire => {
                            log.cold += 1;
                            f.predict(&self.t)
                        }
                        None => None,
                    };
                    let matched = raw.filter(|&(at, _)| {
                        f.predict_view(&self.anon, Some(&self.lower.encoder.referents))
                            .is_some_and(|v| v.0 == at)
                    });
                    let cue = self.probes.trigger(d, &self.asked, &log.blocked);
                    let allowed = log
                        .known
                        .keys()
                        .all(|&other| self.probes.compatible(d, other));
                    let proof = if let Some((at, score)) =
                        matched.filter(|_| self.asked.contains(&d) || (cue.is_some() && allowed))
                    {
                        if !self.asked.contains(&d) {
                            path.insert(Cell::Field(cue.unwrap()));
                        }
                        Some((at, score))
                    } else if policy != Policy::Retire {
                        log.windows += 1;
                        bid.local = true;
                        self.probes
                            .probe(self.lower, &self.t, d, cue.is_some())
                            .filter(|_| allowed)
                            .map(|(p, joint)| {
                                if joint {
                                    path.insert(Cell::Field(cue.unwrap()));
                                }
                                (p, 0.)
                            })
                    } else {
                        None
                    };
                    if let Some((at, score)) = proof {
                        valid = true;
                        let mut via = path.clone();
                        let mut position = at;
                        if !bid.local {
                            if let Some((bound, deps)) = pointers.get(&d) {
                                position = *bound;
                                via.extend(deps);
                            }
                        }
                        log.remember(
                            d,
                            Claim {
                                at: position,
                                via,
                                local: bid.local,
                            },
                        );
                        // Inherited steps publish downstream bids once. They
                        // never require running the retired source again.
                        if let Some(&(i, _)) = self.lex.routes.get(&d) {
                            let parent = Bid {
                                score,
                                via: path.clone(),
                                parent: Some(d),
                                local: bid.local,
                            };
                            log.offer(Cell::H(i, 0), parent.clone());
                            if let Some(b) = &self.lex.words[i].branch {
                                for (gate, slot) in &b.gates {
                                    let h = Cell::H(i, *slot);
                                    if !log.available(h) {
                                        continue;
                                    }
                                    let strength = gate.predict(&self.t).map_or(0., |p| p.1);
                                    log.offer(
                                        h,
                                        Bid {
                                            score: strength,
                                            ..parent.clone()
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                Cell::H(_, 0) => {
                    let src = bid.parent.unwrap();
                    let h = mat3x3_mul_vec3(&self.lex.routes[&src].1, self.lex.decoder.axes[src]);
                    for d in 0..self.lower.fields.len() {
                        if !self.lex.decoder.fires(h, d) {
                            continue;
                        }
                        valid |= self.derive(&mut log, d, &path, bid.local);
                    }
                    for id in 0..self.lex.higher.stats().0 {
                        if !log.available(Cell::G(id, 0)) {
                            continue;
                        }
                        let Some(score) = self.lex.higher.activation(id, h) else {
                            continue;
                        };
                        log.offer(
                            Cell::G(id, 0),
                            Bid {
                                score,
                                via: path.clone(),
                                parent: None,
                                local: bid.local,
                            },
                        );
                        valid = true;
                    }
                }
                Cell::H(i, slot) => {
                    let w = &self.lex.words[i];
                    let b = w.branch.as_ref().unwrap();
                    // Even a suppressed switch gets a trial. Removing the
                    // winner does not certify a conflicting alternative.
                    let relay =
                        b.relay_available(w.atoms.at(slot), self.lex.higher.bank(b.concept), |j| {
                            log.available(Cell::G(b.concept, j))
                        });
                    let (gate, _) = b.gates.iter().find(|(_, k)| *k == slot).unwrap();
                    // Do not even read a blocked sibling to verify this slot.
                    let anon = gate.predict_view(&self.anon, Some(&self.lower.encoder.referents));
                    if bid.score > 0.25 && anon.is_some() {
                        if let Some((id, _)) = relay {
                            log.offer(
                                Cell::G(b.concept, id),
                                Bid {
                                    score: bid.score,
                                    via: path.clone(),
                                    parent: Some(i),
                                    local: bid.local,
                                },
                            );
                            valid = true;
                        }
                    } else {
                        log.weak_slots += 1;
                    }
                }
                Cell::G(id, slot) => {
                    let outputs = if let Some(i) = bid.parent {
                        let b = self.lex.words[i].branch.as_ref().unwrap();
                        b.outputs(unit3(self.lex.higher.bank(id).at(slot)))
                    } else {
                        (0..self.lower.fields.len())
                            .filter(|&d| self.lex.higher.read_base(id, d))
                            .collect()
                    };
                    for d in outputs {
                        valid |= self.derive(&mut log, d, &path, bid.local);
                    }
                }
            }
            if valid {
                if policy == Policy::Repeat {
                    if log.retired.contains(&key) {
                        log.repeated += 1;
                    }
                    log.queue.insert(key, bid);
                }
                log.retired.insert(key);
            } else {
                log.parked.insert(key);
            }
        }
        log
    }

    fn derive(&self, log: &mut Ledger, d: usize, path: &Path, local: bool) -> bool {
        if path.contains(&Cell::Field(d))
            || log
                .known
                .keys()
                .any(|&other| !self.probes.compatible(d, other))
        {
            return false;
        }
        let Some(at) = self.lower.bind(d, &self.t) else {
            return false;
        };
        if self.lower.bind(d, &self.anon) != Some(at) {
            return false;
        }
        log.remember(
            d,
            Claim {
                at,
                via: path.clone(),
                local,
            },
        );
        true
    }

    fn alternative(&self, d: usize, first: &Claim, budget: usize) -> Ledger {
        let mut blocked = first.via.clone();
        blocked.insert(Cell::Field(d));
        self.search(blocked, Policy::Explore, budget)
    }
}

#[derive(Default)]
struct Metrics {
    hits: usize,
    extra: usize,
    whole: usize,
    seen: usize,
    repeats: usize,
    cold: usize,
    windows: usize,
    weak: usize,
    inherited: usize,
    local: usize,
    conflicts: usize,
    trials: usize,
    agreed: usize,
    correct: usize,
    disagree: usize,
    alt_only: usize,
    passed: Vec<usize>,
}

fn capacity(lower: &Lower, lex: &Lexicon) -> usize {
    lower.fields.len()
        + lex
            .words
            .iter()
            .map(|w| 1 + w.atoms.extra.len())
            .sum::<usize>()
        + (0..lex.higher.stats().0)
            .map(|i| 1 + lex.higher.bank(i).extra.len())
            .sum::<usize>()
}

fn evaluate_search(
    lower: &Lower,
    lex: &Lexicon,
    probes: &Probes,
    seed: u64,
    name: &str,
    raw: &str,
    verbose: bool,
) {
    let mut totals: [Metrics; 3] = Default::default();
    // One turn per physical source/slot, even with zero response. This
    // upper bound is identical across policies and never depends on gold.
    let budget = capacity(lower, lex);
    for (index, case) in stories(raw).into_iter().enumerate() {
        let e = Event::new(lower, lex, probes, case.event);
        let logs = [Policy::Repeat, Policy::Retire, Policy::Explore]
            .map(|p| e.search(Path::new(), p, budget));
        let last = &logs[2];
        let mut alternatives = BTreeMap::new();
        for (&d, c) in &last.known {
            let other = e.alternative(d, c, budget);
            if let Some(step) = other.known.get(&d) {
                assert!(step.via.is_disjoint(&c.via) && !step.via.contains(&Cell::Field(d)));
                alternatives.insert(d, step.clone());
            }
        }
        // All predictions and independent reruns precede scoring.
        let expected: Answer = case.rest.iter().map(|s| s.to_string()).collect();
        if verbose {
            println!(
                "  题{} {} 退出 {:?} 暂停 {:?}",
                index + 1,
                case.event,
                last.retired,
                last.parked
            );
        }
        for (mode, (m, log)) in totals.iter_mut().zip(&logs).enumerate() {
            m.seen += log.order.iter().copied().collect::<Path>().len();
            m.repeats += log.repeated;
            m.cold += log.cold;
            m.windows += log.windows;
            m.weak += log.weak_slots;
            m.conflicts += log.conflicts;
            let mut out = Answer::new();
            for (&d, c) in &log.known {
                let phrase = lower.render(d, &e.t, c.at);
                if expected.contains(&phrase) {
                    m.local += usize::from(c.local);
                    m.inherited += usize::from(c.via.iter().any(|k| !matches!(k, Cell::Field(_))));
                }
                if mode == 2 {
                    m.trials += 1;
                    if let Some(alt) = alternatives.get(&d) {
                        if c.at == alt.at {
                            m.agreed += 1;
                            m.correct += usize::from(expected.contains(&phrase));
                        } else {
                            m.disagree += 1;
                            m.alt_only += usize::from(
                                !expected.contains(&phrase)
                                    && expected.contains(&lower.render(d, &e.t, alt.at)),
                            );
                        }
                    }
                    if verbose {
                        let second = alternatives
                            .get(&d)
                            .map(|p| (lower.render(d, &e.t, p.at), &p.via));
                        println!("    {phrase} {:?} 窗口 {} 隔离 {second:?}", c.via, c.local);
                    }
                }
                out.insert(phrase);
            }
            m.hits += out.intersection(&expected).count();
            m.extra += out.difference(&expected).count();
            m.whole += usize::from(out == expected);
            if out == expected {
                m.passed.push(index + 1);
            }
        }
    }
    for (mode, m) in ["重复", "退出", "探索"].into_iter().zip(totals) {
        println!("seed {seed} {name}{mode} 整题 {} 命中 {} 多报 {} 不同单元 {} 重选 {} 冷查 {} 窗口 {} 弱槽 {} 继承命中 {} 窗口命中 {} 冲突 {}",m.whole,m.hits,m.extra,m.seen,m.repeats,m.cold,m.windows,m.weak,m.inherited,m.local,m.conflicts);
        if m.trials > 0 {
            if raw == COMPOSITION {
                println!("  探索通过 {:?}", m.passed);
            }
            println!(
                "seed {seed} {name}隔离 已答 {} 同位 {} 同位正确 {} 异位 {} 异位纠正候选 {}",
                m.trials, m.agreed, m.correct, m.disagree, m.alt_only
            );
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Explore,
    Contrast,
    Equivalent,
    Third,
    Experience,
    Uncertainty,
    Ask,
    Cycle,
}

pub(super) fn develop(lower: &Lower, lex: &mut Lexicon, rows: &[Example], seed: u64) -> Probes {
    grow::install(lex, lower, rows, seed);
    for _ in 0..3 {
        grow::refine(lex, lower, &rows[..rows.len() * 3 / 4]);
        grow::adjust_gates(lex, lower, rows);
    }
    Probes::fit(lower, rows)
}

pub(super) fn run(
    lower: &Lower,
    lex: &mut Lexicon,
    rows: &[Example],
    seed: u64,
    verbose: bool,
    mode: Mode,
) {
    let probes = develop(lower, lex, rows, seed);
    if mode != Mode::Explore {
        contrast::run(lower, lex, rows, &probes, seed, verbose, mode);
        return;
    }
    for (name, raw) in [("训练", STORIES), ("常规", HOLDOUT), ("组合", COMPOSITION)] {
        evaluate_search(
            lower,
            lex,
            &probes,
            seed,
            name,
            raw,
            verbose && raw == COMPOSITION,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bid(score: f64) -> Bid {
        Bid {
            score,
            via: Path::new(),
            parent: None,
            local: false,
        }
    }

    #[test]
    fn retiring_one_slot_never_silences_its_siblings_or_changes_a_fact() {
        let mut log = Ledger::default();
        let a = Cell::H(0, 1);
        let b = Cell::H(0, 2);
        log.offer(a, bid(10.));
        log.offer(b, bid(0.));
        assert_eq!(log.take().unwrap().0, a);
        log.retired.insert(a);
        log.offer(a, bid(20.));
        assert_eq!(log.take().unwrap().0, b);
        assert!(log.take().is_none());
        for (at, key) in [(1, a), (2, b)] {
            log.remember(
                0,
                Claim {
                    at,
                    via: Path::from([key]),
                    local: false,
                },
            );
        }
        assert_eq!(log.known[&0].at, 1);
        assert_eq!(log.conflicts, 1);
        let mut fresh = Ledger::default();
        fresh.offer(a, bid(10.));
        assert_eq!(fresh.take().unwrap().0, a);
    }

    #[test]
    fn alternative_cannot_consult_the_target_or_previous_solution() {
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
        grow::install(&mut lex, &lower, &rows, 31);
        let probes = Probes::fit(&lower, &rows);
        let mut paired = false;
        let mut inherited = false;
        for r in &rows {
            let e = Event::new(&lower, &lex, &probes, r.event);
            let log = e.search(Path::new(), Policy::Explore, 128);
            assert_eq!(
                log.order.len(),
                log.order.iter().copied().collect::<Path>().len()
            );
            assert!(log.queue.is_empty());
            let dense = e.search(Path::new(), Policy::Dense, 128);
            assert_eq!(dense.cold + e.asked.len(), lower.fields.len());
            assert_eq!(log.known, dense.known);
            assert!(log.cold <= dense.cold);
            assert!(log.retired.is_disjoint(&log.parked));
            for (&d, c) in &log.known {
                assert_eq!(r.truth[d], Some(c.at));
                let alt = e.alternative(d, c, 128);
                assert_eq!(
                    alt.known,
                    e.search(alt.blocked.clone(), Policy::Dense, 128).known
                );
                assert!(alt.order.iter().all(|k| !alt.blocked.contains(k)));
                assert!(alt.known.values().all(|p| p.via.is_disjoint(&alt.blocked)));
                if let Some(p) = alt.known.get(&d) {
                    paired |= p.at == c.at;
                    inherited |= p.via.iter().any(|x| matches!(x, Cell::G(..)));
                    assert!(!p.via.contains(&Cell::Field(d)));
                }
            }
            assert_eq!(log.known.len(), r.truth.iter().flatten().count());
            if paired && inherited {
                break;
            }
        }
        assert!(paired && inherited);
    }
}
