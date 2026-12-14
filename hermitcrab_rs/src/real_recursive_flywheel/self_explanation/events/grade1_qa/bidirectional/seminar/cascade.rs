//! Each accepted step is checked in the receiving layer's own coordinates.
//! No reverse flow from test questions or hypothetical interventions.
use super::*;

#[derive(Clone)]
pub(super) struct Layers {
    pub(super) fields: [Field; 3], // last decision, cross-sentence decision, original reader
    pub changed: bool,
}

#[derive(Default)]
pub(super) struct Flow {
    pub passed: [usize; 3],
    pub corrected: [usize; 3],
    pub changes: [usize; 3],
    pub trials: [usize; 3],
    pub closed: usize,
    pub fixed: usize,
    pub tags: usize,
    pub settled: usize,
    pub confirmed: usize,
    pub unresolved: usize,
    pub effective: usize,
    pub reopened: usize,
    pub was: usize,
}
impl Layers {
    pub fn new(r: &Reader) -> Self {
        let c = r.cycle.as_ref().unwrap();
        Self {
            fields: [
                c.upper.clone(),
                c.middle.as_ref().expect("two-hop classroom").clone(),
                r.switch.clone(),
            ],
            changed: false,
        }
    }
    fn input(&self, g: &Graph, stage: usize) -> Vec<Vec<Token>> {
        if stage == 2 {
            return g.lower_rows().to_vec();
        }
        let raw = g.lower(&self.fields[2]);
        (0..raw.len())
            .map(|i| {
                if stage == 1 {
                    g.enrich(&raw, i)
                } else {
                    g.enrich(&g.incoming(&raw, Some(&self.fields[1]), i), i)
                }
            })
            .collect()
    }
    pub fn at(&self, g: &Graph, stage: usize) -> Bits {
        match stage {
            0 => g.dense(&self.fields[2], Some(&self.fields[1]), &self.fields[0]),
            1 => g.dense(&self.fields[2], None, &self.fields[1]),
            _ => g
                .lower_rows()
                .iter()
                .map(|r| self.fields[2].predict(r).is_some())
                .collect(),
        }
    }
    // Recompute all affected upstream inputs after every proposed change.
    // Old approved decisions serve as vetoes only, never as extra examples.
    fn protects(&self, old: &Self, g: &Graph, stage: usize, known: &BTreeMap<usize, bool>) -> bool {
        (0..=stage).all(|j| {
            let before = old.at(g, j);
            let after = self.at(g, j);
            known
                .iter()
                .all(|(&i, &ok)| before[i] != ok || after[i] == ok)
        })
    }
    fn adjust(
        &self,
        stage: usize,
        e: &Episode,
        past: &[Episode],
        guards: &[Lesson],
        targets: &BTreeMap<usize, bool>,
    ) -> Option<Self> {
        let g = &e.trace.graph;
        let rows = self.input(g, stage);
        let mut next = self.clone();
        let f = &mut next.fields[stage];
        let assess = |f: &Field, mut grad: Option<&mut [f64]>| -> Option<Check> {
            let mut c = Check {
                lower: vec![],
                upper: vec![],
                loss: 0.,
            };
            for (&i, &b) in targets {
                let row = &rows[i];
                let z = score(f, row);
                let residual = f64::from(b) - z;
                c.upper.push((z > 0.5) == b);
                c.loss += residual * residual;
                if let Some(dx) = grad.as_deref_mut() {
                    let (_, g) = independent::all_rows_gradient(f, row, None)?;
                    for (d, v) in dx.iter_mut().zip(g) {
                        *d += residual * v;
                    }
                }
            }
            Some(c)
        };
        let total_params = f.blocks.len() * f.blocks.first().map_or(0, Vec::len) * 9;
        if total_params == 0 {
            return None;
        }
        for _ in 0..6 {
            let mut dx = vec![0.; total_params];
            let before = assess(f, Some(&mut dx))?;
            let norm = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !norm.is_finite() || norm < 1e-12 {
                return None;
            }
            for x in &mut dx {
                *x /= norm.max(1.);
            }
            let step = known::backtrack(|rate| {
                let mut trial = f.clone();
                independent::adjust_all_rows(&mut trial, &dx, rate);
                if !assess(&trial, None).is_some_and(|c| c.preserves(&before)) {
                    return false;
                }
                *f = trial;
                true
            });
            if step == 0. {
                return None;
            }
            if targets
                .iter()
                .all(|(&i, &b)| f.predict(&rows[i]).is_some() == b)
            {
                break;
            }
        }
        if !targets
            .iter()
            .all(|(&i, &b)| f.predict(&rows[i]).is_some() == b)
        {
            return None;
        }
        let truth = e.accepted()?;
        if next.at(g, 0) != *truth || !next.protects(self, g, stage, &e.graded()) {
            return None;
        }
        for prev in past {
            // A whole verdict may veto extra predictions on old inputs.
            // Never use absent positions as gradient targets.
            let protected = prev
                .accepted()
                .map(|b| b.iter().copied().enumerate().collect())
                .unwrap_or_else(|| prev.graded());
            if !next.protects(self, &prev.trace.graph, stage, &protected) {
                return None;
            }
        }
        for prior in guards {
            let checks = prior.truth.iter().copied().enumerate().collect();
            if !next.protects(self, &prior.graph, stage, &checks) {
                return None;
            }
        }
        next.changed = true;
        Some(next)
    }
}

impl Episode {
    fn graded(&self) -> BTreeMap<usize, bool> {
        let mut bits = self.marks.submitted.clone();
        if let Some((_, m)) = &self.retry {
            bits.extend(m.submitted.iter().map(|(&i, &ok)| (i, ok)));
        }
        bits
    }
}

// The next layer receives only positions the previous one can reproduce.
// A rejected utterance can teach a local veto, never a positive witness.
impl Student {
    pub(super) fn descend(
        &mut self,
        r: &Reader,
        e: &Episode,
        check: bool,
        stats: &mut Stats,
        verbose: bool,
    ) -> Result<()> {
        let Some(yes) = e.accepted() else {
            return Ok(());
        };
        let revised = !e.marks.whole;
        let Some(layers) = &mut self.layers else {
            return Ok(());
        };
        let guards = &r.cycle.as_ref().unwrap().guards;
        let g = &e.trace.graph;
        let flow = &mut stats.flow;
        let mut eligible = e.graded();
        let mut pass = [0; 3];
        for stage in 0..3 {
            if eligible.is_empty() {
                break;
            }
            let mut pred = layers.at(g, stage);
            if revised && eligible.iter().any(|(&i, &b)| pred[i] != b) {
                flow.trials[stage] += 1;
                if let Some(updated) = layers.adjust(stage, e, &self.history, guards, &eligible) {
                    *layers = updated;
                    flow.changes[stage] += 1;
                    pred = layers.at(g, stage);
                }
            }
            filter_verified(&mut eligible, &pred);
            pass[stage] = eligible.values().filter(|&&b| b).count();
            flow.passed[stage] += pass[stage];
            if revised {
                flow.corrected[stage] += pass[stage];
            }
        }
        if verbose && revised {
            println!(
                "纠错下传 {} 正选 {} 上中底 {:?}",
                e.trace.prompt,
                yes.iter().filter(|&&x| x).count(),
                pass
            );
        }
        // A partial answer must not supply negative evidence for its
        // unobserved parts. Retain the episode locally until it closes.
        if !yes
            .iter()
            .enumerate()
            .all(|(i, b)| !*b || eligible.get(&i) == Some(&true))
        {
            return Ok(());
        }
        let Some(state) = &mut self.state else {
            return Ok(());
        };
        let Some(reading) = &g.reading else {
            return Ok(());
        };
        flow.closed += 1;
        flow.fixed += usize::from(revised);
        let mut claims = Vec::new();
        let mut emitted = BTreeSet::new();
        for (&i, &ok) in &eligible {
            if !ok {
                continue;
            }
            let sentence = &e.trace.text[i];
            for (fragment, frame, _) in &reading.tags {
                let d = frame / 2;
                let Some(&at) = reading.positions.get(&d) else {
                    continue;
                };
                if sentence.contains(fragment)
                    && g.rows[i]
                        .iter()
                        .any(|w| w.prior.iter().any(|p| p.0 == *frame))
                    && emitted.insert(d)
                {
                    claims.push((d, at, sentence.clone()));
                }
            }
        }
        // Recover only the original selected sentences. Never read the key.
        let selected = [[
            String::new(),
            e.trace.prompt.clone(),
            render(&e.trace.text, yes),
        ]];
        let stories = curriculum(&selected, &r.memory)?;
        r.course
            .as_ref()
            .unwrap()
            .relay(state, &stories[0], claims, check);
        Ok(())
    }
}

fn filter_verified(eligible: &mut BTreeMap<usize, bool>, pred: &[bool]) {
    eligible.retain(|&i, b| pred[i] == *b);
}

#[test]
fn downstream_agreement_never_restores_an_upstream_veto() {
    let mut allowed = BTreeMap::from([(0, true), (1, true), (2, false)]);
    filter_verified(&mut allowed, &[true, false, false]);
    filter_verified(&mut allowed, &[true, true, true]);
    filter_verified(&mut allowed, &[true, true, false]);
    assert_eq!(allowed, BTreeMap::from([(0, true)]));
}
