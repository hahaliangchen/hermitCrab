//! A scoped, test-only observer of the actual grade-1 dual training stream.
//! No late recomputation using the fitted model. Only matrices reach evaluation.
use super::*;
use independent::DualDynamicAttn;
use std::cell::RefCell;

thread_local! {
    static ACTIVE: RefCell<Option<Stream>> = const { RefCell::new(None) };
}

pub(super) fn capture<T>(fit: impl FnOnce() -> T) -> (T, Stream) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with(|s| *s.borrow_mut() = None);
        }
    }
    ACTIVE.with(|s| {
        assert!(s.borrow().is_none());
        *s.borrow_mut() = Some(Stream::default());
    });
    let _reset = Reset;
    let model = fit();
    (model, ACTIVE.with(|s| s.borrow_mut().take().unwrap()))
}

struct Observation {
    view: View,
    scores: Vec<f64>,
}

impl Observation {
    fn new(model: &DualDynamicAttn, item: &TrainingPassage, masked: bool) -> Self {
        let (bf, bm, q, ss, _) = item;
        let base = if masked { bm } else { bf };
        let scores = model.forward_passage(base, q, ss).3;
        let (q, ss) = reread::Evidence::default().extend(q, ss);
        let view = View::freeze(&model.with_relation_ports(), base, q, ss);
        let replay = view.score(&Direction::default());
        assert_eq!(chosen(&scores), chosen(&replay));
        assert!(scores
            .iter()
            .zip(&replay)
            .all(|(a, b)| (a - b).abs() < 1e-9));
        Self {
            view,
            scores: replay,
        }
    }
}

#[derive(Default)]
pub(in super::super) struct Stream {
    step: usize,
    // First visit to each question, before EITHER update on it.
    visits: Vec<Observation>,
    initial: Option<DualDynamicAttn>,
    alternatives: Vec<Vec<f64>>,
    sources: BTreeMap<&'static str, Sources>,
}

#[derive(Default)]
struct Sources {
    first: BTreeMap<(usize, bool), usize>,
    ranking: bool,
    paired: BTreeSet<usize>,
    proposals: Vec<Proposal>,
    events: Vec<Value>,
}

struct Proposal {
    event: usize,
    source: Observation,
    delta: Direction,
    index: usize,
    start: usize,
}

// For an actual ordering error, contrast just the strongest distractor
// and weakest target. Scores, loss, and old decisions are never relabelled.
fn inverted(scores: &[f64], truth: &[bool]) -> Option<(usize, usize)> {
    let ids = 0..scores.len();
    let cmp = |&i: &usize, &j: &usize| scores[i].total_cmp(&scores[j]);
    let good = ids.clone().filter(|&i| truth[i]).min_by(cmp)?;
    let bad = ids.filter(|&i| !truth[i]).max_by(cmp)?;
    (scores[bad] > scores[good]).then_some((good, bad))
}

fn paired(bits: &[bool], truth: &[bool]) -> bool {
    bits.iter().zip(truth).any(|(&p, &t)| p && !t) && bits.iter().zip(truth).any(|(&p, &t)| !p && t)
}

pub(in super::super) fn observe(
    model: &DualDynamicAttn,
    i: usize,
    item: &TrainingPassage,
    masked: bool,
) {
    ACTIVE.with(|slot| {
        if let Some(stream) = slot.borrow_mut().as_mut() {
            stream.observe(model, i, item, masked);
        }
    });
}

// The existing dual training mask only removes D#. Observe the B18
// counterfactual without private positions separately, never as a real step.
pub(in super::super) fn alternative(upper: &Field, rows: &[Vec<Token>]) {
    ACTIVE.with(|slot| {
        if let Some(stream) = slot.borrow_mut().as_mut() {
            stream.alternatives.push(
                rows.iter()
                    .map(|row| {
                        independent::score_without_shortcuts(upper, row)
                            .expect("B18 auxiliary view")
                    })
                    .collect(),
            );
        }
    });
}

impl Stream {
    fn observe(&mut self, model: &DualDynamicAttn, i: usize, item: &TrainingPassage, masked: bool) {
        self.step += 1;
        if masked && i == self.visits.len() {
            self.visits.push(Observation::new(model, item, false));
            // This is the exact state used by eval_suite before the first update.
            // Reveal each baseline error only on that question's turn.
            let initial = self.initial.get_or_insert_with(|| model.clone());
            let mut alt = item.clone();
            alt.0 = self.alternatives[i].clone();
            for (key, m, row, mask, step) in [
                ("initial", &*initial, item, false, 0),
                ("ranking", &*initial, item, false, 0),
                ("initial_masked", &*initial, item, true, 0),
                ("incoming", model, item, false, self.step),
                ("auxiliary", model, &alt, false, self.step),
            ] {
                self.sources
                    .entry(key)
                    .or_insert_with(|| Sources {
                        ranking: key == "ranking",
                        ..Sources::default()
                    })
                    .record(m, i, row, mask, step, i + 1);
            }
        }
        self.sources.entry("live").or_default().record(
            model,
            i,
            item,
            masked,
            self.step,
            self.visits.len(),
        );
    }

    pub(super) fn finish(
        self,
        cases: &[(Frames, Vec<bool>)],
        train: &[[String; 3]],
        path: &Path,
    ) -> Result<Vec<(String, Direction)>> {
        assert_eq!(self.visits.len(), train.len());
        assert_eq!(cases.len(), train.len());
        let mut doc = json!({"steps":self.step});
        let mut out = vec![];
        for (key, sources) in self.sources {
            let (models, log) = sources.evaluate(cases, train, &self.visits);
            doc[key] = log;
            for (name, d) in models {
                println!("早期方向 {key} {name} 块 {}", d.len());
                out.push((format!("{key}_{name}"), d));
            }
        }
        std::fs::write(path, serde_json::to_vec_pretty(&doc)?)?;
        Ok(out)
    }
}

impl Sources {
    fn record(
        &mut self,
        model: &DualDynamicAttn,
        i: usize,
        item: &TrainingPassage,
        masked: bool,
        step: usize,
        start: usize,
    ) {
        if self.paired.contains(&i) && self.first.contains_key(&(i, masked)) {
            return;
        }
        let (bf, bm, q, ss, t) = item;
        let bits = chosen(&model.forward_passage(if masked { bm } else { bf }, q, ss).3);
        if bits == *t {
            return;
        }
        let first = *self.first.entry((i, masked)).or_insert(step) == step;
        let both = paired(&bits, t) && self.paired.insert(i);
        if !first && !both {
            return;
        }
        let source = Observation::new(model, item, masked);
        let rank = if self.ranking {
            inverted(&source.scores, t)
        } else {
            None
        };
        let mut contrast_bits = bits.clone();
        if let Some((good, bad)) = rank {
            contrast_bits.clone_from(t);
            contrast_bits[good] = false;
            contrast_bits[bad] = true;
        }
        let diff = source.view.contrast(&contrast_bits, t, true);
        let mut event = json!({"index":i,"masked":masked,"step":step,"first":first,
            "rank":rank,"paired":both,"pred":bits,"truth":t,"matches":diff.matches,"remaining":diff.remaining,
            "before":source.scores});
        let eligible = if self.ranking { rank.is_some() } else { both };
        if eligible && !diff.remaining.contains(&0) {
            let contrast = diff.direction(1., -1.);
            let (_, after, rate) = pick_step(&source.view, t, &source.scores, &contrast);
            event["rate"] = json!(rate);
            event["after"] = json!(after);
            if rate > 0. {
                self.proposals.push(Proposal {
                    event: self.events.len(),
                    source,
                    delta: Direction::default().advance(&contrast, rate),
                    index: i,
                    start,
                });
            }
        }
        self.events.push(event);
    }
}

fn independent_later(train: &[[String; 3]], source: usize, start: usize, j: usize) -> bool {
    // No repeat visits, another question on the source passage, or a passage
    // already in the dual stream when the candidate was derived.
    j >= start
        && train[source][1] != train[j][1]
        && !train[..start].iter().any(|x| x[0] == train[j][0])
}

fn improves(before: &[f64], after: &[f64], truth: &[bool]) -> bool {
    loss(after, truth) + 1e-12 < loss(before, truth)
        && maintains(&chosen(before), &chosen(after), truth)
}

fn repairs(before: &[f64], after: &[f64], truth: &[bool]) -> bool {
    improves(before, after, truth) && chosen(before) != chosen(after)
}

impl Sources {
    fn evaluate(
        mut self,
        cases: &[(Frames, Vec<bool>)],
        train: &[[String; 3]],
        visits: &[Observation],
    ) -> (Vec<(&'static str, Direction)>, Value) {
        let mut models = vec![
            ("source", Direction::default()),
            ("supported", Direction::default()),
            ("verified", Direction::default()),
        ];
        let mut retained: [Vec<usize>; 3] = Default::default();
        for p in self.proposals {
            let event = &mut self.events[p.event];
            let truth = &cases[p.index].1;
            let later: Vec<_> = (p.start..train.len())
                .filter(|&j| independent_later(train, p.index, p.start, j))
                .collect();
            event["later"] = json!(later);
            for (k, (name, d)) in models.iter_mut().enumerate() {
                let next = d.advance(&p.delta, 1.);
                let before = p.source.view.score(d);
                let after = p.source.view.score(&next);
                let source_ok = improves(&before, &after, truth);
                let mut witnesses = vec![];
                let mut damaged = vec![];
                let mut change = 0.;
                let mut checked = 0;
                for &j in &later {
                    let t = &cases[j].1;
                    let view = &visits[j];
                    let a = view.view.score(d);
                    let b = view.view.score(&next);
                    change += loss(&b, t) - loss(&a, t);
                    if !maintains(&chosen(&a), &chosen(&b), t) {
                        damaged.push(j);
                    }
                    if chosen(&view.scores) != *t {
                        checked += 1;
                        if repairs(&a, &b, t) && repairs(&view.scores, &b, t) {
                            witnesses.push(j);
                        }
                    }
                }
                let train_ok = cases
                    .iter()
                    .all(|(f, t)| chosen(&f.normal.score(&next)) == *t);
                // The ablation ignores later evidence. Supported requires an actual
                // repair. Verified additionally forbids collateral regressions.
                let accept = source_ok
                    && train_ok
                    && (k == 0 || !witnesses.is_empty())
                    && (k != 2 || (damaged.is_empty() && change < -1e-12));
                event[*name] = json!({"source_ok":source_ok,"train_ok":train_ok,"checked":checked,
                    "witnesses":witnesses,"damaged":damaged,"loss_delta":change,"accepted":accept});
                if accept {
                    retained[k].push(p.index);
                    *d = next;
                }
            }
        }
        for (_, d) in &models {
            assert!(cases.iter().all(|(f, t)| chosen(&f.normal.score(d)) == *t));
        }
        let doc = json!({"first":self.first.len(),"paired":self.paired.len(),
            "retained":retained,"events":self.events});
        (models, doc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inversion_requires_an_actual_rank_error_and_two_classes() {
        assert_eq!(
            inverted(&[0.7, 0.6, 0.8, 0.4], &[true, true, false, false]),
            Some((1, 2))
        );
        assert_eq!(inverted(&[0.3, 0.4], &[true, false]), Some((0, 1)));
        assert_eq!(inverted(&[0.4, 0.4], &[true, false]), None);
        assert_eq!(inverted(&[0.4, 0.3], &[true, false]), None);
        assert_eq!(inverted(&[0.3], &[true]), None);
    }

    #[test]
    fn require_fresh_passage_and_different_question() {
        let train = [("A", "a"), ("A", "b"), ("B", "b"), ("C", "a"), ("A", "c")]
            .map(|(a, b)| [a.to_string(), b.to_string(), String::new()]);
        assert!(!independent_later(&train, 0, 1, 1));
        assert!(independent_later(&train, 0, 1, 2));
        assert!(!independent_later(&train, 0, 1, 3));
        assert!(!independent_later(&train, 0, 1, 4));
        assert!(!independent_later(&train, 0, train.len(), 2));
    }

    #[test]
    fn loss_alone_cannot_confirm_a_direction() {
        let t = [false, true, false];
        let a = [0.8, 0.1, 0.49];
        assert!(paired(&chosen(&a), &t));
        assert!(!paired(&[false, false, false], &t));
        assert!(!repairs(&a, &[0.6, 0.4, 0.4], &t));
        assert!(!repairs(&a, &[0.1, 0.9, 0.51], &t));
        assert!(repairs(&a, &[0.4, 0.2, 0.4], &t));
    }

    #[test]
    fn observer_is_scoped_to_the_one_fit() {
        let (_, s) = capture(|| ACTIVE.with(|s| s.borrow_mut().as_mut().unwrap().step = 7));
        assert_eq!(s.step, 7);
        assert!(ACTIVE.with(|s| s.borrow().is_none()));
        assert_eq!(capture(|| ()).1.step, 0);
    }
}
