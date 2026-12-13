//! One negative message per rejected pair. No corrections or missing
//! clauses are returned. The student never receives the evaluation text.
use super::*;
pub(in super::super::super) mod experience;

#[derive(Clone, Debug)]
struct Step {
    first: Claim,
    second: Option<Claim>,
    chosen: usize,
    verified: bool,
}
#[derive(Default, Clone, Debug)]
pub(in super::super) struct Draft(BTreeMap<usize, Step>);
impl Draft {
    pub(in super::super) fn record(
        &mut self,
        d: usize,
        a: &Claim,
        b: Option<Claim>,
        chosen: usize,
        verified: bool,
    ) {
        self.0.insert(
            d,
            Step {
                first: a.clone(),
                second: b,
                chosen,
                verified,
            },
        );
    }
    fn answers(&self) -> BTreeMap<usize, usize> {
        self.0.iter().map(|(&d, s)| (d, s.chosen)).collect()
    }
}

// The teacher can only reject both submitted strings together. Silence
// never certifies a step. All submissions are sealed before any feedback.
struct Teacher<'a>(&'a Answer);
impl Teacher<'_> {
    fn reject_both(&self, a: &str, b: &str) -> bool {
        !self.0.contains(a) && !self.0.contains(b)
    }
}

#[derive(Default)]
pub(in super::super) struct Report {
    pairs: usize,
    rejected: usize,
    locked: usize,
    attempted: usize,
    correct: usize,
    wrong: usize,
    direct_hits: usize,
    direct_whole: usize,
    propagated: usize,
    gained: usize,
    lost: usize,
    before: usize,
    after: usize,
    hits: usize,
    extra: usize,
    passed: Vec<usize>,
}
impl Report {
    pub(in super::super) fn grade(
        &mut self,
        e: &Event,
        bank: &Bank,
        rows: &[Example],
        draft: Draft,
        gold: &Answer,
        index: usize,
    ) {
        let phrase = |d, at| e.lower.render(d, &e.t, at);
        let teacher = Teacher(gold);
        let mut rejected = Group::new();
        for (&d, s) in &draft.0 {
            let Some(b) = &s.second else {
                continue;
            };
            self.pairs += 1;
            if teacher.reject_both(&phrase(d, s.first.at), &phrase(d, b.at)) {
                rejected.insert(d);
            }
        }
        let before = draft.answers();
        let (direct, result) = if rejected.is_empty() {
            (before.clone(), before.clone())
        } else {
            println!(
                "  题{index} {}",
                e.t.iter().map(|t| t.text.as_str()).collect::<String>()
            );
            rethink(e, bank, rows, &draft, &rejected)
        };
        // From here on, only score the sealed answers.
        for &d in &rejected {
            self.rejected += 1;
            if let Some(&at) = result.get(&d) {
                self.attempted += 1;
                if gold.contains(&phrase(d, at)) {
                    self.correct += 1;
                } else {
                    self.wrong += 1;
                }
            }
        }
        for (&d, s) in &draft.0 {
            if direct.get(&d) != result.get(&d) {
                assert!(!s.verified && !rejected.contains(&d));
                self.propagated += 1;
                let yes = |at| gold.contains(&phrase(d, at));
                self.gained += usize::from(!yes(direct[&d]) && yes(result[&d]));
                self.lost += usize::from(yes(direct[&d]) && !yes(result[&d]));
            }
            if !rejected.is_empty() && !rejected.contains(&d) && s.verified {
                self.locked += 1;
                assert_eq!(result.get(&d), Some(&s.chosen));
            }
        }
        let render = |a: &BTreeMap<usize, usize>| {
            a.iter().map(|(&d, &at)| phrase(d, at)).collect::<Answer>()
        };
        let answers = render(&result);
        let first = render(&direct);
        self.direct_hits += first.intersection(gold).count();
        self.direct_whole += usize::from(first == *gold);
        self.before += usize::from(render(&before) == *gold);
        self.after += usize::from(answers == *gold);
        self.hits += answers.intersection(gold).count();
        self.extra += answers.difference(gold).count();
        if answers == *gold {
            self.passed.push(index);
        }
    }
    pub(in super::super) fn print(&self, seed: u64, name: &str) {
        println!(
            "seed {seed} {name}递推 仅第三路整题 {} 后文 {} 复查改答 {} 纠正 {} 误改 {}",
            self.direct_whole, self.direct_hits, self.propagated, self.gained, self.lost
        );
        println!("seed {seed} {name}双错 配对 {} 否定 {} 锁定 {} 另答 {} 对 {} 错 {} 整题 {} {} 后文 {} 多报 {}",self.pairs,self.rejected,self.locked,self.attempted,self.correct,self.wrong,self.before,self.after,self.hits,self.extra);
        if name == "组合" {
            println!("  探索后通过 {:?}", self.passed);
        }
    }
}

// Test an unused high-level query on earlier verified lessons. Its 3D
// parameters are frozen. Check all observed competing bindings and
// require distinct events in both partitions, without a single reversal.
fn transfer(
    e: &Event,
    rows: &[Example],
    model: &Verifier,
    d: usize,
    word: Vector,
) -> Option<[usize; 2]> {
    let mut count = [0; 2];
    for (i, r) in rows.iter().enumerate() {
        let Some(a) = r.truth[d] else {
            continue;
        };
        let t = e.lower.encoder.surface(r.event, false);
        let mut compared = false;
        for (peer, &at) in r.truth.iter().enumerate() {
            let Some(b) = at else {
                continue;
            };
            if a == b || !matches!(e.lower.fields[peer].kind, Continuation::Span(..)) {
                continue;
            }
            let z = model.score(word, &contrast(&t, a, b, model.view));
            if !z.is_finite() || z.abs() < 1e-8 || (z > 0.) != (a < b) {
                return None;
            }
            compared = true;
        }
        if compared {
            count[usize::from(i >= model.split)] += 1;
        }
    }
    (count[0] >= 2 && count[1] > 0).then_some(count)
}

// Verify a relative-position claim on the original events of the
// transferred word. Duplicate occurrences cannot provide extra votes.
fn witnesses(e: &Event, bank: &Bank, rows: &[Example], id: usize, key: &Key) -> Option<[usize; 2]> {
    let mut count = [0; 2];
    for (i, r) in rows.iter().enumerate() {
        let Some(at) = bank
            .routes
            .iter()
            .find_map(|(&d, (g, _, _))| if *g == id { r.truth[d] } else { None })
        else {
            continue;
        };
        let t = e.lower.encoder.surface(r.event, false);
        let mut seen = false;
        for (j, w) in t.iter().enumerate() {
            if w.text != key.0 {
                continue;
            }
            let Some(target) = j.checked_add_signed(-key.1).filter(|&k| k < t.len()) else {
                continue;
            };
            if target != at {
                return None;
            }
            seen = true;
        }
        if seen {
            count[usize::from(i >= bank.model.split)] += 1;
        }
    }
    (count[0] >= 2 && count[1] > 0).then_some(count)
}

struct Found {
    id: usize,
    at: usize,
    keys: Vec<Key>,
}

// Protect the object-independent facts already established by the
// student. They must support the existence of the requested readout,
// not supply the missing position.
fn implied(rows: &[Example], split: usize, conditions: &Group, d: usize) -> Option<[usize; 2]> {
    if conditions.is_empty() {
        return None;
    }
    let mut counts = [0; 2];
    for (i, r) in rows.iter().enumerate() {
        if conditions.iter().all(|&k| r.truth[k].is_some()) {
            r.truth[d]?;
            counts[usize::from(i >= split)] += 1;
        }
    }
    (counts[0] >= 2 && counts[1] > 0).then_some(counts)
}

fn explore(
    e: &Event,
    bank: &Bank,
    rows: &[Example],
    d: usize,
    a: &Claim,
    b: &Claim,
) -> Option<Found> {
    let mut off = a.via.union(&b.via).copied().collect::<Path>();
    off.insert(Cell::Field(d));
    let retry = e.search(off.clone(), Policy::Explore, capacity(e.lower, e.lex));
    assert!(retry.known.values().all(|c| c.via.is_disjoint(&off)));
    println!("    屏蔽 {off:?} 仅重放 {:?}", retry.known.get(&d));
    if !matches!(e.lower.fields[d].kind, Continuation::Span(..)) {
        return None;
    }
    let mut options = Vec::new();
    let ids = bank.routes.values().map(|x| x.0).collect::<Group>();
    for id in ids {
        // A donor is new only if none of its member readouts occur in
        // either proof. The target is also blocked, even for indirect bids.
        let donors = bank
            .routes
            .iter()
            .filter_map(|(&k, v)| (v.0 == id).then_some(Cell::Field(k)))
            .collect::<Path>();
        if !donors.is_disjoint(&off) {
            continue;
        }
        let word = bank.model.q[&id];
        let check = transfer(e, rows, &bank.model, d, word);
        println!("    试算 R{id} 成员 {donors:?} 迁移复核 {check:?}");
        if check.is_none() {
            continue;
        }
        let best = locate(&bank.model, word, &e.t);
        println!("    R{id} 全词位首选 {best:?}");
        for (at, tok) in e.t.iter().enumerate() {
            if tok.text == e.t[a.at].text || tok.text == e.t[b.at].text {
                continue;
            }
            let mut proofs = Vec::new();
            for (k, w) in e.t.iter().enumerate() {
                if k == at {
                    continue;
                }
                let edge = Edge {
                    key: (w.text.clone(), k as isize - at as isize),
                    left: true,
                };
                let z = bank.model.score(word, std::slice::from_ref(&edge));
                if !z.is_finite() || z <= 0. {
                    continue;
                }
                if let Some(n) = witnesses(e, bank, rows, id, &edge.key) {
                    proofs.push((edge.key, z, n));
                }
            }
            println!("      {}@{at} 证据 {proofs:?}", tok.text);
            if !proofs.is_empty() && best == Some(at) {
                options.push(Found {
                    id,
                    at,
                    keys: proofs.into_iter().map(|x| x.0).collect(),
                });
            }
        }
    }
    (options.len() == 1).then(|| options.pop().unwrap())
}

// Learn the ordering between two separate relation words conditional on
// a witnessed edge of the first. No rule forces different objects.
fn relative(
    e: &Event,
    bank: &Bank,
    rows: &[Example],
    root: &Found,
    id: usize,
    key: &Key,
) -> Option<(std::cmp::Ordering, [usize; 2])> {
    let mut order = None;
    let mut n = [0; 2];
    for (i, r) in rows.iter().enumerate() {
        let position = |g: usize| {
            bank.routes
                .iter()
                .find_map(|(&d, (k, _, _))| if *k == g { r.truth[d] } else { None })
        };
        let (Some(a), Some(b)) = (position(root.id), position(id)) else {
            continue;
        };
        let t = e.lower.encoder.surface(r.event, false);
        if !a
            .checked_add_signed(key.1)
            .and_then(|j| t.get(j))
            .is_some_and(|w| w.text == key.0)
        {
            continue;
        }
        let direction = b.cmp(&a);
        if order.is_some_and(|x| x != direction) {
            return None;
        }
        order = Some(direction);
        n[usize::from(i >= bank.model.split)] += 1;
    }
    (n[0] >= 2 && n[1] > 0).then_some((order?, n))
}

// Only reconsider a previously *unsettled* pair. The new relation
// has to discriminate between its existing alternatives, and a separate
// query trained on other events must agree with the direction.
fn follow(
    e: &Event,
    bank: &Bank,
    rows: &[Example],
    root: &Found,
    d: usize,
    s: &Step,
) -> Option<usize> {
    let (a, b) = (s.first.at, s.second.as_ref()?.at);
    if a == b || !matches!(e.lower.fields[d].kind, Continuation::Span(..)) {
        return None;
    }
    let mut votes = Group::new();
    for id in bank.routes.values().map(|v| v.0).collect::<Group>() {
        if id == root.id {
            continue;
        }
        let q = bank.model.q[&id];
        let Some(n) = transfer(e, rows, &bank.model, d, q) else {
            continue;
        };
        let z = bank.model.score(q, &contrast(&e.t, a, b, bank.model.view));
        println!("    复查 {} R{id} 迁移 {n:?} 分差 {z:.4}", e.lower.name(d));
        if !z.is_finite() || z.abs() < 1e-8 {
            continue;
        }
        let best = if z > 0. { a.min(b) } else { a.max(b) };
        for key in &root.keys {
            let Some((order, count)) = relative(e, bank, rows, root, id, key) else {
                continue;
            };
            println!("    R{id} 相对 R{} 方向 {order:?} 支持 {count:?}", root.id);
            let mut valid = [a, b].into_iter().filter(|k| k.cmp(&root.at) == order);
            let Some(at) = valid.next() else {
                continue;
            };
            if valid.next().is_some() {
                continue;
            }
            if at != best {
                println!(
                    "    方向支持 {}，独立打分支持 {}，保留分歧",
                    e.t[at].text, e.t[best].text
                );
                return None;
            }
            votes.insert(at);
        }
    }
    (votes.len() == 1).then(|| *votes.first().unwrap())
}

fn rethink(
    e: &Event,
    bank: &Bank,
    rows: &[Example],
    draft: &Draft,
    rejected: &Group,
) -> (BTreeMap<usize, usize>, BTreeMap<usize, usize>) {
    let mut output = draft.answers();
    let mut locked = Group::new();
    let mut found = Vec::new();
    for (&d, s) in &draft.0 {
        if s.verified && !rejected.contains(&d) {
            locked.insert(d);
            println!("    锁定 {}", e.lower.render(d, &e.t, s.chosen));
        }
    }
    for &d in rejected {
        let s = &draft.0[&d];
        let b = s.second.as_ref().unwrap();
        println!(
            "    双错 {} / {}",
            e.lower.render(d, &e.t, s.first.at),
            e.lower.render(d, &e.t, b.at)
        );
        output.remove(&d);
        let Some(support) = implied(rows, bank.model.split, &locked, d) else {
            continue;
        };
        println!("    锁定条件支持该后文 {support:?}");
        if let Some(root) = explore(e, bank, rows, d, &s.first, b) {
            println!("    第三路 {}", e.lower.render(d, &e.t, root.at));
            output.insert(d, root.at);
            found.push((d, root));
        }
    }
    let direct = output.clone();
    for (&d, s) in &draft.0 {
        if rejected.contains(&d) || s.verified || s.second.is_none() {
            continue;
        }
        let mut votes = Group::new();
        for (source, root) in &found {
            let mut facts = locked.clone();
            facts.insert(*source);
            if implied(rows, bank.model.split, &facts, d).is_none() {
                continue;
            }
            if let Some(at) = follow(e, bank, rows, root, d, s) {
                votes.insert(at);
            }
        }
        if votes.len() == 1 {
            let at = *votes.first().unwrap();
            println!("    复查后 {}", e.lower.render(d, &e.t, at));
            output.insert(d, at);
        }
    }
    (direct, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_has_no_polarity_and_rejection_cannot_name_a_third_answer() {
        let a = "x";
        let b = "y";
        for valid in [vec![a], vec![b], vec![a, b]] {
            let gold: Answer = valid.into_iter().map(String::from).collect();
            assert!(!Teacher(&gold).reject_both(a, b));
            assert!(!Teacher(&gold).reject_both(b, a));
        }
        for gold in [Answer::new(), Answer::from(["z".to_string()])] {
            assert!(Teacher(&gold).reject_both(a, b));
            assert!(Teacher(&gold).reject_both(b, a));
        }
    }

    #[test]
    fn implied_readout_requires_observed_conditions_and_no_counterexample() {
        let sample = |answer| Example {
            event: "",
            raw: vec![],
            anon: vec![],
            truth: vec![Some(0), answer],
        };
        let mut rows = vec![sample(Some(1)); 3];
        let locked = Group::from([0]);
        assert_eq!(implied(&rows, 2, &locked, 1), Some([2, 1]));
        assert_eq!(implied(&rows, 2, &Group::new(), 1), None);
        assert_eq!(implied(&rows, 3, &locked, 1), None);
        rows.push(sample(None));
        assert_eq!(implied(&rows, 2, &locked, 1), None);
    }

    #[test]
    fn third_path_needs_new_evidence_and_keeps_agreements() {
        // Replay the original regression case. No word, readout id,
        // correct position or relation assignment is supplied to rethink.
        let seed = 57;
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let brain = build(&memory, seed, false).unwrap();
        let mut s = Student::new(&memory, &brain, seed, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            s.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&s).unwrap();
        let rows = observations(&lower);
        let mut lex = Lexicon::fit(&lower, &rows, seed);
        grow::install(&mut lex, &lower, &rows, seed);
        for _ in 0..3 {
            grow::refine(&mut lex, &lower, &rows[..rows.len() * 3 / 4]);
            grow::adjust_gates(&mut lex, &lower, &rows);
        }
        let probes = Probes::fit(&lower, &rows);
        let base = Verifier::fit(&lower, &rows, seed, View::Offset);
        let mut bank = Bank::fit(&lower, &rows, &base, seed, false);
        let budget = capacity(&lower, &lex);
        let mut exercised = false;
        for case in stories(COMPOSITION) {
            let e = Event::new(&lower, &lex, &probes, case.event);
            let log = e.search(Path::new(), Policy::Explore, budget);
            let gold: Answer = case.rest.iter().map(|w| w.to_string()).collect();
            let mut draft = Draft::default();
            let mut rejected = Group::new();
            for (&d, a) in &log.known {
                let alt = e.alternative(d, a, budget);
                let Some(b) = alt.known.get(&d) else {
                    continue;
                };
                if Teacher(&gold)
                    .reject_both(&lower.render(d, &e.t, a.at), &lower.render(d, &e.t, b.at))
                {
                    rejected.insert(d);
                }
                draft.record(d, a, Some(b.clone()), a.at, a.at == b.at);
            }
            if rejected.is_empty() {
                continue;
            }
            let before = bank.model.q.clone();
            let (direct, final_answers) = rethink(&e, &bank, &rows, &draft, &rejected);
            assert_eq!(bank.model.q, before);
            assert!(draft.0.values().any(|s| s.verified));
            for (&d, s) in &draft.0 {
                if s.verified {
                    assert_eq!(final_answers.get(&d), Some(&s.chosen));
                }
                if !rejected.contains(&d) {
                    continue;
                }
                let at = direct[&d];
                assert_ne!(at, s.first.at);
                assert_ne!(at, s.second.as_ref().unwrap().at);
                assert!(gold.contains(&lower.render(d, &e.t, at)));
            }
            // Change only the order of the two submissions.
            for &d in &rejected {
                let s = draft.0.get_mut(&d).unwrap();
                std::mem::swap(&mut s.first, s.second.as_mut().unwrap());
            }
            assert_eq!(direct, rethink(&e, &bank, &rows, &draft, &rejected).0);
            let mut no_check = rows.clone();
            for r in &mut no_check[bank.model.split..] {
                r.truth.fill(None);
            }
            let abstains = |b: &Bank, r: &[Example], draft: &Draft| {
                let out = rethink(&e, b, r, draft, &rejected).1;
                rejected.iter().all(|k| !out.contains_key(k))
            };
            assert!(abstains(&bank, &no_check, &draft));
            for q in bank.model.q.values_mut() {
                *q = [0.; 3];
            }
            assert!(abstains(&bank, &rows, &draft));
            bank.model.q = before;
            for s in draft.0.values_mut() {
                s.verified = false;
            }
            assert!(abstains(&bank, &rows, &draft));
            exercised = true;
        }
        assert!(exercised);
    }
}
