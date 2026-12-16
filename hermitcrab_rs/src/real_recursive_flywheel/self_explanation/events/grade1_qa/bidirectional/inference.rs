//! A query-to-target relation is proposed only via the *same* middle
//! occurrence and room, never by joining two sentence-level scores.
use super::*;
use crate::math3d::unit3;
use independent::{mistakes::Hop, ActiveDVec, DualDynamicAttn};
use serde::Serialize;

pub(in super::super) mod consolidate;
pub(in super::super) mod explore;
pub(in super::super) mod workbench;

#[derive(Clone, Copy, Debug, Serialize)]
pub(in super::super) struct Atom {
    pub(in super::super) row: Option<usize>,
    pub(in super::super) at: usize,
    pub(in super::super) slot: usize,
    pub(in super::super) channel: usize,
    pub(in super::super) vector: Vector,
}
impl Atom {
    fn input(self) -> (usize, Vector) {
        (self.channel, self.vector)
    }
}

#[derive(Serialize)]
struct Proposal {
    root: Atom,
    via: Atom,
    target: Atom,
    first: f64,
    relay: f64,
    gate: f64,
    direction: Vector,
}

#[derive(Serialize, Default)]
pub(super) struct Report {
    operands: usize,
    first_checks: usize,
    relay_checks: usize,
    proposals: Vec<Proposal>,
    // Indices of the unique messages actually reinjected. Preserve all
    // their target occurrences in proposals, including repeated words.
    messages: Vec<usize>,
    pub(super) before: Vec<f64>,
    pub(super) after: Vec<f64>,
    pub(super) strength: f64,
    pub(super) joint_review: bool,
}
impl Report {
    pub(super) fn count(&self) -> usize {
        self.proposals.len()
    }
    pub(super) fn changed(&self) -> bool {
        self.before
            .iter()
            .zip(&self.after)
            .any(|(a, b)| (a - b).abs() > 1e-12)
    }
    // Same-polarity candidates still have to pass the original SO(3),
    // inverse and root checks. They can prioritize a binding, never invent one.
    pub(super) fn support(&self, root: usize, row: usize, at: usize) -> f64 {
        self.proposals
            .iter()
            .filter(|p| p.root.at == root && p.target.row == Some(row) && p.target.at == at)
            .map(|p| p.first * p.relay * p.gate)
            .fold(0., f64::max)
    }
}

fn propose(dual: &DualDynamicAttn, query: &ActiveDVec, atoms: &[Atom]) -> Report {
    let mut report = Report {
        operands: atoms.len(),
        ..Report::default()
    };
    let intent = dual.intent(query);
    let mut best = BTreeMap::new();
    for via in atoms.iter().filter(|a| a.row.is_some()) {
        let mut strongest = None;
        for root in atoms.iter().filter(|a| a.row.is_none()) {
            report.first_checks += 1;
            if let Some((first, _)) = dual.interaction(Hop::First, root.input(), via.input()) {
                if strongest.is_none_or(|(_, v)| first > v) {
                    strongest = Some((*root, first));
                }
            }
        }
        let Some((root, first)) = strongest else {
            continue;
        };
        for (i, target) in atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.row.is_some() && a.row != via.row)
        {
            let forward = via.row < target.row;
            let gate = intent[usize::from(!forward)];
            report.relay_checks += 1;
            let Some((relay, d)) =
                dual.interaction(Hop::relay(forward), via.input(), target.input())
            else {
                continue;
            };
            // A sparse winner per destination atom. Compete by learned
            // centered attention, never by token text or sentence position.
            let weight = first * gate * relay;
            if !weight.is_finite() || weight <= 0. {
                continue;
            }
            if best.get(&i).is_none_or(|(prev, _)| weight > *prev) {
                best.insert(
                    i,
                    (
                        weight,
                        Proposal {
                            root,
                            via: *via,
                            target: *target,
                            first,
                            relay,
                            gate,
                            direction: unit3(d),
                        },
                    ),
                );
            }
        }
    }
    report.proposals = best.into_values().map(|(_, p)| p).collect();
    let mut seen = BTreeSet::new();
    for (i, p) in report.proposals.iter().enumerate() {
        let origin = |a: Atom| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits));
        // The projection depends on the via atom and target basis, not
        // how many words in that same room validate the same projection.
        // Do not merge distinct rooms even when their channel aliases.
        if seen.insert((
            origin(p.root),
            origin(p.via),
            p.target.row,
            p.target.slot,
            p.target.channel,
        )) {
            report.messages.push(i);
        }
    }
    report
}

fn extend(
    query: &ActiveDVec,
    rows: &[ActiveDVec],
    report: &Report,
    strength: f64,
) -> (ActiveDVec, Vec<ActiveDVec>) {
    // Even channels are an exact copy. Only odd channels can learn.
    let (q, mut ss) = reread::Evidence::default().extend(query, rows);
    for &index in &report.messages {
        let p = &report.proposals[index];
        let row = p.target.row.unwrap();
        ss[row].push(
            2 * p.target.channel + 1,
            scale3(p.direction, p.gate * strength),
        );
    }
    (q, ss)
}

pub(in super::super) struct Model {
    ports: DualDynamicAttn,
    pub(super) joint: Option<DualDynamicAttn>,
    pub(super) strength: f64,
    pub(super) consolidated: consolidate::ConsolidatedBank,
}

// Shared old channels stay at 2c (including error memory). Split evidence
// and newly inferred directions occupy 4c+1 and 4c+3 respectively.
fn address(ch: usize, new_direction: bool) -> usize {
    if ch % 2 == 0 {
        ch
    } else {
        4 * (ch / 2) + 1 + 2 * usize::from(new_direction)
    }
}

fn combine(feedback: &DualDynamicAttn, inference: &DualDynamicAttn) -> DualDynamicAttn {
    let mut joint = feedback.clone();
    for (dest, extra) in [
        (&mut joint.m1, &inference.m1),
        (&mut joint.m2, &inference.m2),
        (&mut joint.m2_bwd, &inference.m2_bwd),
    ] {
        *dest = std::mem::take(dest)
            .into_iter()
            .map(|((r, c), w)| ((address(r, false), address(c, false)), w))
            .collect();
        for (&(r, c), w) in extra {
            if (r | c) & 1 == 1 {
                dest.insert((address(r, true), address(c, true)), *w);
            } else {
                debug_assert_eq!(dest.get(&(r, c)), Some(w));
            }
        }
    }
    joint.channels = 2 * joint.channels.max(inference.channels);
    joint
}

pub(super) fn bind_review(q: &mut ActiveDVec, ss: &mut [ActiveDVec], report: &mut Report) {
    for v in std::iter::once(q).chain(ss.iter_mut()) {
        v.channels = std::mem::take(&mut v.channels)
            .into_iter()
            .map(|(ch, xs)| (address(ch, false), xs))
            .collect();
        v.max_channel = v.channels.keys().next_back().map_or(0, |k| k + 1);
    }
    for &i in &report.messages {
        let p = &report.proposals[i];
        ss[p.target.row.unwrap()].push(
            address(2 * p.target.channel + 1, true),
            scale3(p.direction, p.gate * report.strength),
        );
    }
    report.joint_review = true;
}

struct Example<'a> {
    base: Vec<f64>,
    transfer: Vec<f64>,
    q: ActiveDVec,
    ss: Vec<ActiveDVec>,
    truth: &'a [bool],
}

fn loss(y: &[f64], truth: &[bool]) -> f64 {
    y.iter()
        .zip(truth)
        .map(|(s, &b)| 0.5 * (s - f64::from(b)).powi(2))
        .sum()
}

impl Loop {
    pub(super) fn pack_atoms(
        &self,
        reader: &Reader,
        graph: &Graph,
        enriched: &[Vec<Token>],
    ) -> (ActiveDVec, Vec<ActiveDVec>, Vec<Atom>) {
        let mut atoms = vec![];
        let (q, ss) =
            self.pack_with_origins(reader, graph, enriched, |row, at, slot, channel, vector| {
                // B58: Keep `A#` (`30_000..40_000`) in `(q, ss)` for soft `DualDynamicAttn`
                // scoring, but exclude abstract role-class tags from the concrete verification
                // workbench `atoms` so they neither bloat O(N^2) proposals nor forge duplicate
                // convergent branches across `A#0..A#3`.
                if chunks::is_abstract_slot(slot) {
                    return;
                }
                atoms.push(Atom {
                    row,
                    at,
                    slot,
                    channel,
                    vector,
                });
            });
        (q, ss, atoms)
    }

    pub(super) fn pack_inference(
        &self,
        reader: &Reader,
        graph: &Graph,
        enriched: &[Vec<Token>],
    ) -> (ActiveDVec, Vec<ActiveDVec>, Report) {
        let (q, ss, atoms) = self.pack_atoms(reader, graph, enriched);
        let report = propose(self.dual.as_ref().unwrap(), &q, &atoms);
        (q, ss, report)
    }
}

impl Model {
    pub(in super::super) fn fit(reader: &Reader) -> Result<Self> {
        let cycle = reader.cycle.as_ref().ok_or("need a joint reader")?;
        let dual = cycle.dual.as_ref().ok_or("need dynamic attention")?;
        let mut ports = dual.with_relation_ports();
        let mut examples = Vec::new();
        for lesson in &cycle.guards {
            let graph = &lesson.graph;
            let raw = graph.lower(&reader.switch);
            let rows: Vec<_> = (0..raw.len())
                .map(|i| graph.enrich(&graph.incoming(&raw, cycle.middle.as_ref(), i), i))
                .collect();
            let (q, ss, report) = cycle.pack_inference(reader, graph, &rows);
            if report.proposals.is_empty() {
                continue;
            }
            let base: Vec<_> = rows.iter().map(|row| score(&cycle.upper, row)).collect();
            let transfer = rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    independent::score_without_shortcuts(&cycle.upper, row).unwrap_or(base[i])
                })
                .collect();
            let (q, ss) = extend(&q, &ss, &report, 1.);
            examples.push(Example {
                base,
                transfer,
                q,
                ss,
                truth: &lesson.truth,
            });
        }
        // One local update per training item at most. Guard previously
        // correct decisions on the full view, including earlier lessons.
        let mut accepted = 0;
        let mut protected: Vec<Vec<_>> = examples
            .iter()
            .map(|ex| {
                ports
                    .forward_passage(&ex.base, &ex.q, &ex.ss)
                    .3
                    .iter()
                    .zip(ex.truth)
                    .map(|(&v, &b)| (v > 0.5) == b)
                    .collect()
            })
            .collect();
        for ex in &examples {
            let y = ports.forward_passage(&ex.transfer, &ex.q, &ex.ss).3;
            if y.iter().zip(ex.truth).all(|(&v, &b)| (v > 0.5) == b) {
                continue;
            }
            let previous = loss(&y, ex.truth);
            known::backtrack(|rate| {
                let mut trial = ports.clone();
                trial.step_relations(&ex.transfer, &ex.q, &ex.ss, ex.truth, rate);
                let next = loss(
                    &trial.forward_passage(&ex.transfer, &ex.q, &ex.ss).3,
                    ex.truth,
                );
                if !next.is_finite() || next >= previous {
                    return false;
                }
                let mut checked = vec![];
                for (other, guard) in examples.iter().zip(&protected) {
                    let y = trial.forward_passage(&other.base, &other.q, &other.ss).3;
                    let good: Vec<_> = y
                        .iter()
                        .zip(other.truth)
                        .map(|(&v, &b)| (v > 0.5) == b)
                        .collect();
                    if y.iter().any(|x| !x.is_finite())
                        || guard.iter().zip(&good).any(|(&old, &new)| old && !new)
                    {
                        return false;
                    }
                    checked.push(good);
                }
                protected = checked;
                ports = trial;
                accepted += 1;
                true
            });
        }
        println!(
            "矩阵推新关系 课堂有候选 {} 局部更新 {accepted}",
            examples.len()
        );
        let joint = cycle
            .detail
            .as_ref()
            .and_then(|d| d.relations.as_ref())
            .map(|feedback| combine(feedback, &ports));
        Ok(Self {
            joint,
            ports,
            strength: 1.,
            consolidated: consolidate::ConsolidatedBank::default(),
        })
    }

    /// B30 + P3 authorized classroom fitting for `--directed-reread`:
    /// 1. Filters direction-reversed conflict candidates and guards both full-view
    ///    whole-question loss non-inflation and 0.5 positive-retention preservation.
    /// 2. Runs authorized post-solution exploration on teacher-verified correct
    ///    training lessons ONLY, harvests strictly verified `HigherRelation`s, and
    ///    promotes cross-passage verified patterns (>= 2 distinct passages +
    ///    non-tautological cross-passage alignment) into `ConsolidatedBank`.
    pub(in super::super) fn fit_directed(
        reader: &Reader,
        read: &Lessons,
        train: &[[String; 3]],
    ) -> Result<Self> {
        let cycle = reader.cycle.as_ref().ok_or("need a joint reader")?;
        let dual = cycle.dual.as_ref().ok_or("need dynamic attention")?;
        let mut ports = dual.with_relation_ports();
        let mut examples = Vec::new();
        for lesson in &cycle.guards {
            let graph = &lesson.graph;
            let raw = graph.lower(&reader.switch);
            let rows: Vec<_> = (0..raw.len())
                .map(|i| graph.enrich(&graph.incoming(&raw, cycle.middle.as_ref(), i), i))
                .collect();
            let (q, ss, mut report) = cycle.pack_inference(reader, graph, &rows);
            // Filter out direction-reversed candidates before classroom learning.
            report
                .proposals
                .retain(|p| dot3(unit3(p.direction), unit3(p.target.vector)) > -0.25);
            report.messages.clear();
            let mut seen = BTreeSet::new();
            for (i, p) in report.proposals.iter().enumerate() {
                let origin = |a: Atom| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits));
                if seen.insert((
                    origin(p.root),
                    origin(p.via),
                    p.target.row,
                    p.target.slot,
                    p.target.channel,
                )) {
                    report.messages.push(i);
                }
            }
            if report.proposals.is_empty() {
                continue;
            }
            let base: Vec<_> = rows.iter().map(|row| score(&cycle.upper, row)).collect();
            let transfer = rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    independent::score_without_shortcuts(&cycle.upper, row).unwrap_or(base[i])
                })
                .collect();
            let (q_half, ss_half) = extend(&q, &ss, &report, 0.5);
            let (q_full, ss_full) = extend(&q, &ss, &report, 1.);
            examples.push((
                Example {
                    base,
                    transfer,
                    q: q_full,
                    ss: ss_full,
                    truth: &lesson.truth,
                },
                q_half,
                ss_half,
            ));
        }
        let mut accepted = 0;
        let eval_full = |m: &DualDynamicAttn| -> (Vec<Vec<bool>>, f64) {
            let mut good_all = Vec::with_capacity(examples.len());
            let mut total_loss = 0.;
            for (ex, _, _) in &examples {
                let y = m.forward_passage(&ex.base, &ex.q, &ex.ss).3;
                total_loss += loss(&y, ex.truth);
                good_all.push(
                    y.iter()
                        .zip(ex.truth)
                        .map(|(&v, &b)| (v > 0.5) == b)
                        .collect(),
                );
            }
            (good_all, total_loss)
        };
        let (mut protected, mut full_loss) = eval_full(&ports);
        let initial_full_loss = full_loss;
        for (ex, _, _) in &examples {
            let y = ports.forward_passage(&ex.transfer, &ex.q, &ex.ss).3;
            if y.iter().zip(ex.truth).all(|(&v, &b)| (v > 0.5) == b) {
                continue;
            }
            let previous = loss(&y, ex.truth);
            known::backtrack(|rate| {
                let mut trial = ports.clone();
                trial.step_relations(&ex.transfer, &ex.q, &ex.ss, ex.truth, rate);
                let next = loss(
                    &trial.forward_passage(&ex.transfer, &ex.q, &ex.ss).3,
                    ex.truth,
                );
                if !next.is_finite() || next >= previous {
                    return false;
                }
                let (checked, trial_full_loss) = eval_full(&trial);
                if !trial_full_loss.is_finite() || trial_full_loss > full_loss + 1e-6 {
                    return false;
                }
                for (guard, good) in protected.iter().zip(&checked) {
                    if guard.iter().zip(good).any(|(&old, &new)| old && !new) {
                        return false;
                    }
                }
                // Also guard 0.5 positive-retention view.
                for ((other, qh, ssh), guard) in examples.iter().zip(&protected) {
                    let yh = trial.forward_passage(&other.base, qh, ssh).3;
                    if yh.iter().any(|x| !x.is_finite())
                        || guard
                            .iter()
                            .zip(yh.iter().zip(other.truth))
                            .any(|(&old, (&v, &b))| old && ((v > 0.5) != b))
                    {
                        return false;
                    }
                }
                protected = checked;
                full_loss = trial_full_loss;
                ports = trial;
                accepted += 1;
                true
            });
        }
        println!(
            "定向重读矩阵 课堂有候选 {} 局部更新 {accepted} 全视图损失 {:.6} -> {:.6}",
            examples.len(),
            initial_full_loss,
            full_loss
        );
        let joint = cycle
            .detail
            .as_ref()
            .and_then(|d| d.relations.as_ref())
            .map(|feedback| combine(feedback, &ports));

        let mut model = Self {
            joint,
            ports,
            strength: 1.,
            consolidated: consolidate::ConsolidatedBank::default(),
        };

        // P3 Authorized post-solution learning & cross-passage consolidation:
        // Explore eliminated relations on teacher-verified correct training lessons
        // and consolidate ONLY patterns independently verified across >= 2 passages.
        let mut witnesses = Vec::new();
        let empty_bank = consolidate::ConsolidatedBank::default();
        let mut stats = reread::Stats::default();
        for (lesson, [title, q, _]) in cycle.guards.iter().zip(train) {
            let Some(passage) = read.get(title) else {
                continue;
            };
            let graph = &lesson.graph;
            let raw = graph.lower(&reader.switch);
            let rows: Vec<_> = (0..raw.len())
                .map(|i| graph.enrich(&graph.incoming(&raw, cycle.middle.as_ref(), i), i))
                .collect();
            let base: Vec<_> = rows.iter().map(|row| score(&cycle.upper, row)).collect();
            let (q_vec, s_vecs, atoms) = cycle.pack_atoms(reader, graph, &rows);
            let (_, _, _, y2) = dual.forward_passage(&base, &q_vec, &s_vecs);
            let initial_bits: Vec<bool> = y2.iter().map(|&v| v > 0.5).collect();
            // Only consolidate from lessons whose primary answer is verified correct by teacher key.
            if initial_bits != lesson.truth {
                continue;
            }
            let opening = reader.open(passage);
            let no_dispute = vec![false; passage.len()];
            let (_, exp, _) = explore::run_exploration_with_policy(
                cycle,
                reader,
                passage,
                q,
                graph,
                opening.as_ref(),
                &base,
                &q_vec,
                &s_vecs,
                &y2,
                &atoms,
                &no_dispute,
                &model,
                &empty_bank,
                explore::DEFAULT_MAX_EXPLORE_ROUNDS,
                explore::ExplorationPolicy::learning(),
                false,
                &mut stats,
            )?;
            for hr in &exp.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title,
                    hr,
                    &exp.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let fresh = consolidate::ConsolidatedBank::consolidate(&witnesses);
        // B67: Keep current-stage witness harvesting isolated (`&empty_bank` above) to avoid
        // circularity, then carry forward frozen prior-stage consolidated entries read-only
        // (matching `DualDynamicAttn`, `Book`, `Field`, and `SlimHippocampus` inheritance).
        let inherited = reader
            .primer
            .as_ref()
            .and_then(|p| p.inference.as_ref())
            .map(|m| &m.consolidated);
        let (consolidated, inh_n, new_n) = if let Some(inh) = inherited {
            consolidate::ConsolidatedBank::merge_inherited(inh, &fresh)
        } else {
            let n = fresh.len();
            (fresh, 0, n)
        };
        if inh_n > 0 {
            println!(
                "高层关系沉淀 课堂复核样本 {} 跨篇沉淀 {} 个 (继承 {} 新增 {})",
                witnesses.len(),
                consolidated.len(),
                inh_n,
                new_n
            );
        } else {
            println!(
                "高层关系沉淀 课堂复核样本 {} 跨篇沉淀 {} 个",
                witnesses.len(),
                consolidated.len()
            );
        }
        model.consolidated = consolidated;
        Ok(model)
    }

    pub(super) fn consume(
        &self,
        base: &[f64],
        q: &ActiveDVec,
        ss: &[ActiveDVec],
        before: &[f64],
        report: &mut Report,
        audit: bool,
    ) -> Result<Vec<bool>> {
        report.strength = self.strength;
        report.before = before.to_vec();
        if report.proposals.is_empty() {
            report.after = before.to_vec();
        } else {
            let (q, ss) = extend(q, ss, report, self.strength);
            report.after = self.ports.forward_passage(base, &q, &ss).3;
            if !report.after.iter().all(|v| v.is_finite()) {
                return Err("non-finite inference score".into());
            }
            if audit && self.ports.predict_passage_folded(base, &q, &ss) != bits(&report.after) {
                return Err("inference folded/dense disagreement".into());
            }
        }
        Ok(bits(&report.after))
    }
}

fn bits(values: &[f64]) -> Vec<bool> {
    values.iter().map(|&v| v > 0.5).collect()
}

#[cfg(test)]
mod tests;
