//! Multi-round matrix-driven exploration (P0–P3 perfected closed-loop implementation):
//! - P0: Pre-pairing exclusion of verified relations + edge-level exclusion of falsified /
//!       suspended / duplicate `(root, via, target)` bindings (so falsifying `甲->乙->丁`
//!       NEVER bans `甲->丙->丁`). Strict separation of `Verified` vs `MaterialOnly` vs
//!       `Insufficient`, zero literal text-equality shortcuts, span-bound split checks.
//! - P1: True counterfactual re-inference ablation ("真·去成分找不同"): physically strips
//!       Branch A's unique atoms, Branch B's unique atoms, and the shared root atom from
//!       counterfactual `ActiveDVec` views and re-runs `dual.forward_passage` (zero weight
//!       mutation) to verify mutual independence and shared-root causality.
//! - P2: Non-tautological SO(3) cross-end prediction + concrete graph token recovery + real
//!       role-swap (`via <-> target`) negative control (NO `dot(p, -d) < 0` tautology).
//! - P3: Dual-space `HigherRelation` preserving BOTH branches' independent `target_channel`s,
//!       dedicated `HIGHER_GROUND_BASE + id` slot (never re-injecting Branch A's slot under
//!       a new ID), and exact accounting of `consolidation_recall_checks` vs total checks.
use super::consolidate::{
    bound_proof_geom_sig, tokens_share_entity_binding, ConsolidatedBank, ConsolidatedHit,
    RecallCursor, DEFAULT_RECALL_CHECK_BUDGET,
};
pub(in super::super) use super::workbench::{
    is_valid_so3, BoundProofNode, ConsolidatedNodeProof, DagReplay, DescentLink, EdgeKey,
    RecursiveDescentTrace, RelationLifecycle, RelationNode, RelationSource, RelationWorkbench,
    SubGoalStatus, WorkbenchSnapshot, DERIVED_GROUND_BASE, DESCENT_ALIGN_MIN, HIGHER_GROUND_BASE,
};
use super::*;
use crate::math3d::{align_so3_single, mat3x3_mul_mat3x3, norm3, unit3};
use reread::{
    ConflictScope, DirectedCandidate, Evidence, EvidenceSource, SplitCache, Verdict,
    VerifiedSignature, VisitRecord,
};
use serde::Serialize;

fn norm_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

fn norm_vec_bits(v: Vector) -> [u64; 3] {
    [norm_f64_bits(v[0]), norm_f64_bits(v[1]), norm_f64_bits(v[2])]
}

#[derive(Clone, Debug)]
pub(in super::super) struct HigherAtom {
    pub(in super::super) higher_id: usize,
    pub(in super::super) atom: Atom,
    /// Constituent slots from the two merged branches; forbidden from re-entering as
    /// a circular self-relay wearing a new ID.
    pub(in super::super) constituent_slots: BTreeSet<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct IndexedProposal {
    pub(in super::super) root_id: usize,
    pub(in super::super) via_id: usize,
    pub(in super::super) via_port_index: Option<usize>,
    pub(in super::super) via_port_child_id: Option<usize>,
    pub(in super::super) target_id: usize,
    pub(in super::super) root: Atom,
    pub(in super::super) via: Atom,
    pub(in super::super) target: Atom,
    pub(in super::super) first: f64,
    pub(in super::super) relay: f64,
    pub(in super::super) gate: f64,
    pub(in super::super) direction: Vector,
    pub(in super::super) uses_higher: bool,
    pub(in super::super) via_is_verified_premise: bool,
}

impl IndexedProposal {
    pub(in super::super) fn weight(&self) -> f64 {
        self.first * self.relay * self.gate
    }
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct DirectHit {
    pub(in super::super) root_id: usize,
    pub(in super::super) relation_id: usize,
    pub(in super::super) root: Atom,
    pub(in super::super) target: Atom,
    pub(in super::super) first: f64,
    pub(in super::super) direction: Vector,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct RoundProposal {
    pub(in super::super) entered_relation_ids: Vec<usize>,
    pub(in super::super) first_checks: usize,
    pub(in super::super) relay_checks: usize,
    pub(in super::super) direct_hits: Vec<DirectHit>,
    pub(in super::super) proposals: Vec<IndexedProposal>,
    pub(in super::super) higher_reused: usize,
}

/// Pre-pairing exclusion:
/// - Verified relations are absent from `eligible_passage_ids` BEFORE any loop runs
///   (0 slots, 0 M1 pairings, 0 M2 pairings).
/// - Falsified / suspended / duplicate directed bindings in `excluded_edges` are skipped
///   at edge granularity BEFORE calling `dual.interaction`, keeping the target atom open
///   to alternative intermediate relations.
/// - Higher-level atoms carry a dedicated `HIGHER_GROUND_BASE + id` slot and cannot pair
///   back into their own constituent branch slots.
pub(in super::super) fn propose_round(
    dual: &DualDynamicAttn,
    query: &ActiveDVec,
    atoms: &[Atom],
    eligible_passage_ids: &BTreeSet<usize>,
    excluded_edges: &BTreeSet<(usize, usize, usize)>,
    higher_atoms: &[HigherAtom],
) -> RoundProposal {
    let roots: Vec<(usize, Atom)> = atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.row.is_none())
        .map(|(i, &a)| (i, a))
        .collect();
    let base_len = atoms.len();
    let mut active_passage: Vec<(usize, Atom, Option<&HigherAtom>)> = Vec::new();
    for &id in eligible_passage_ids {
        if let Some(&atom) = atoms.get(id) {
            if atom.row.is_some() {
                active_passage.push((id, atom, None));
            }
        }
    }
    for ha in higher_atoms {
        if ha.atom.row.is_some() {
            active_passage.push((base_len + ha.higher_id, ha.atom, Some(ha)));
        }
    }
    let entered_relation_ids: Vec<usize> = active_passage.iter().map(|(id, _, _)| *id).collect();
    let intent = dual.intent(query);

    let mut first_checks = 0usize;
    let mut relay_checks = 0usize;
    let mut direct_hits = Vec::new();
    let mut best_per_pair: BTreeMap<(usize, usize, usize, usize), IndexedProposal> =
        BTreeMap::new();
    let mut higher_reused = 0usize;

    for &(via_id, via, via_higher) in &active_passage {
        // Collect ALL positive Hop-1 root activations for this `via` BEFORE checking
        // edge exclusions, so a falsified strong root NEVER suppresses a weaker valid root!
        let mut active_roots: Vec<(usize, Atom, f64, Vector)> = Vec::new();
        for &(root_id, root) in &roots {
            first_checks += 1;
            if let Some((first, dir)) = dual.interaction(Hop::First, root.input(), via.input()) {
                active_roots.push((root_id, root, first, unit3(dir)));
            }
        }
        if active_roots.is_empty() {
            continue;
        }
        active_roots.sort_by(|a, b| b.2.total_cmp(&a.2));

        if via_higher.is_none() {
            if let Some(&(root_id, root, first, dir1)) = active_roots
                .iter()
                .find(|&&(rid, _, _, _)| !excluded_edges.contains(&(rid, via_id, via_id)))
            {
                direct_hits.push(DirectHit {
                    root_id,
                    relation_id: via_id,
                    root,
                    target: via,
                    first,
                    direction: dir1,
                });
            }
        }
        for &(target_id, target, target_higher) in &active_passage {
            if target.row == via.row {
                continue;
            }
            // Prevent a higher-level atom from pairing back with its own constituent slots.
            if let Some(ha) = via_higher {
                if ha.constituent_slots.contains(&target.slot) {
                    continue;
                }
            }
            if let Some(ha) = target_higher {
                if ha.constituent_slots.contains(&via.slot) {
                    continue;
                }
            }
            // Pick the strongest root whose directed edge `(root_id, via_id, target_id)`
            // has NOT been excluded — NEVER let an excluded strong root hide a valid weaker root!
            let Some(&(root_id, root, first, _)) = active_roots
                .iter()
                .find(|&&(rid, _, _, _)| !excluded_edges.contains(&(rid, via_id, target_id)))
            else {
                continue;
            };
            let forward = via.row < target.row;
            let gate = intent[usize::from(!forward)];
            relay_checks += 1;
            let Some((relay, d)) =
                dual.interaction(Hop::relay(forward), via.input(), target.input())
            else {
                continue;
            };
            let weight = first * gate * relay;
            if !weight.is_finite() || weight <= 0. {
                continue;
            }
            let uses_higher = via_higher.is_some() || target_higher.is_some();
            if uses_higher {
                higher_reused += 1;
            }
            let key = (via.row.unwrap(), via.slot, via.channel, target_id);
            let candidate = IndexedProposal {
                root_id,
                via_id,
                via_port_index: None,
                via_port_child_id: None,
                target_id,
                root,
                via,
                target,
                first,
                relay,
                gate,
                direction: unit3(d),
                uses_higher,
                via_is_verified_premise: via_higher.is_some(),
            };
            if best_per_pair
                .get(&key)
                .is_none_or(|prev| candidate.weight() > prev.weight())
            {
                best_per_pair.insert(key, candidate);
            }
        }
    }

    direct_hits.sort_by(|a, b| b.first.total_cmp(&a.first));
    let mut proposals: Vec<IndexedProposal> = best_per_pair.into_values().collect();
    proposals.sort_by(|a, b| b.weight().total_cmp(&a.weight()));

    RoundProposal {
        entered_relation_ids,
        first_checks,
        relay_checks,
        direct_hits,
        proposals,
        higher_reused,
    }
}

/// Unified workbench-driven round proposal:
/// - Phase A (Competing relations): ONLY `can_compete == true` nodes (remaining original atoms
///   + newly injected `RereadSplit` atoms) enter M1 competition (`entered_relation_ids`).
///   Verified / Consolidated nodes pay ZERO M1 checks and never re-compete!
/// - Phase B (Verified Premises -> Competing Targets): Nodes with `can_serve_as_premise == true`
///   and `can_compete == false` (derived relations `C / E / G1`, higher relations `K`, consolidated
///   relations) act as known premises to unlock NEW still-competing targets (`D / F / L`) via
///   sparse existing M2 blocks ONLY (zero M2 checks when no block exists; strict anti-circularity
///   via `ancestor_ids` and `constituent_slots`!).
pub(in super::super) fn propose_from_workbench(
    dual: &DualDynamicAttn,
    query: &ActiveDVec,
    wb: &RelationWorkbench,
    excluded_edges: &BTreeSet<EdgeKey>,
) -> RoundProposal {
    let roots = wb.root_nodes();
    let competing: Vec<&RelationNode> = wb
        .nodes
        .iter()
        .filter(|n| n.can_compete && n.atom.row.is_some())
        .collect();
    let entered_relation_ids: Vec<usize> = competing.iter().map(|n| n.id).collect();
    let intent = dual.intent(query);

    let mut first_checks = 0usize;
    let mut relay_checks = 0usize;
    let mut direct_hits = Vec::new();
    // Include `(via_ordinal, via_port_child_id)` so distinct occurrences or distinct ports
    // sharing the same channel NEVER collide!
    type PairKey = (usize, usize, usize, usize, Option<usize>, usize);
    let mut best_per_pair: BTreeMap<PairKey, IndexedProposal> = BTreeMap::new();
    // Phase B tie-break mirror: keeps `(node_id, port_index)` for Phase B winners so exact
    // weight ties across shared `Consolidated` port classes preserve `wb.nodes` order.
    let mut best_phase_b_origin: BTreeMap<PairKey, (usize, Option<usize>)> = BTreeMap::new();
    let mut higher_reused = 0usize;

    // Phase A: Competing nodes (original + reread-split) compete in M1 & M2.
    for &via_node in &competing {
        let via_id = via_node.id;
        let via = via_node.atom;
        let mut active_roots: Vec<(usize, Atom, f64, Vector)> = Vec::new();
        for &(root_id, root) in &roots {
            first_checks += 1;
            if let Some((first, dir)) = dual.interaction(Hop::First, root.input(), via.input()) {
                active_roots.push((root_id, root, first, unit3(dir)));
            }
        }
        if active_roots.is_empty() {
            continue;
        }
        active_roots.sort_by(|a, b| b.2.total_cmp(&a.2));

        if let Some(&(root_id, root, first, dir1)) = active_roots
            .iter()
            .find(|&&(rid, _, _, _)| !excluded_edges.contains(&(rid, via_id, None, via_id)))
        {
            direct_hits.push(DirectHit {
                root_id,
                relation_id: via_id,
                root,
                target: via,
                first,
                direction: dir1,
            });
        }

        for &target_node in &competing {
            let target_id = target_node.id;
            let target = target_node.atom;
            if target.row == via.row || target_id == via_id {
                continue;
            }
            if via_node.ancestor_ids.contains(&target_id)
                || target_node.ancestor_ids.contains(&via_id)
            {
                continue;
            }
            let Some(&(root_id, root, first, _)) = active_roots
                .iter()
                .find(|&&(rid, _, _, _)| !excluded_edges.contains(&(rid, via_id, None, target_id)))
            else {
                continue;
            };
            let forward = via.row < target.row;
            let gate = intent[usize::from(!forward)];
            relay_checks += 1;
            let Some((relay, d)) =
                dual.interaction(Hop::relay(forward), via.input(), target.input())
            else {
                continue;
            };
            let weight = first * gate * relay;
            if !weight.is_finite() || weight <= 0. {
                continue;
            }
            let key = (
                via.row.unwrap(),
                via.slot,
                via.channel,
                via_node.ordinal,
                None,
                target_id,
            );
            let candidate = IndexedProposal {
                root_id,
                via_id,
                via_port_index: None,
                via_port_child_id: None,
                target_id,
                root,
                via,
                target,
                first,
                relay,
                gate,
                direction: unit3(d),
                uses_higher: false,
                via_is_verified_premise: false,
            };
            if best_per_pair
                .get(&key)
                .is_none_or(|prev| candidate.weight() > prev.weight())
            {
                best_per_pair.insert(key, candidate);
            }
        }
    }

    // Phase B: Already-verified premises (`C, E, G1, K, Consolidated`) drive sparse M2 relays
    // into still-competing unknown targets (`D, F, L`) — ZERO M1 re-checking, ZERO wasted M2
    // checks when no learned block connects `(premise.channel, target.channel)`, strict DAG!
    // B61 ("关系共享，证明独立"): keep all active `Consolidated` proof nodes intact in `wb.nodes`
    // for independent coverage/revocation, while grouping identical descended ports by exact
    // `(row, slot, channel, ordinal, port_child_id, descended_vec_bits)` so downstream M2 relay
    // is evaluated once per `(PortClass, target)` using the highest-weight eligible proof node.
    let mut insert_phase_b =
        |key: PairKey, candidate: IndexedProposal, origin: (usize, Option<usize>)| {
            let replace = match best_per_pair.get(&key) {
                None => true,
                Some(prev) => {
                    let cw = candidate.weight();
                    let pw = prev.weight();
                    cw > pw
                        || (cw == pw
                            && best_phase_b_origin
                                .get(&key)
                                .is_some_and(|&prev_origin| origin < prev_origin))
                }
            };
            if replace {
                best_per_pair.insert(key, candidate);
                best_phase_b_origin.insert(key, origin);
            }
        };
    let premise_ports = wb.active_premise_ports();
    type PortClassKey = (usize, usize, usize, usize, Option<usize>, [u64; 3]);
    let mut cons_classes: BTreeMap<PortClassKey, Vec<(&workbench::PremisePort, &RelationNode)>> =
        BTreeMap::new();
    for port in &premise_ports {
        let Some(port_node) = wb.nodes.get(port.node_id) else {
            continue;
        };
        if port_node.source == RelationSource::Consolidated {
            let Some(class_row) = port.atom.row else {
                continue;
            };
            let class_key = (
                class_row,
                port.atom.slot,
                port.atom.channel,
                port_node.ordinal,
                port.port_child_id,
                norm_vec_bits(port.atom.vector),
            );
            cons_classes
                .entry(class_key)
                .or_default()
                .push((port, port_node));
            continue;
        }
        let via_is_higher = matches!(port_node.source, RelationSource::ConvergentHigher);
        for &target_node in &competing {
            let target_id = target_node.id;
            let target = target_node.atom;
            if target.row == port.atom.row || target_id == port.node_id {
                continue;
            }
            if port_node.ancestor_ids.contains(&target_id)
                || target_node.ancestor_ids.contains(&port.node_id)
                || port_node.constituent_slots.contains(&target.slot)
            {
                continue;
            }
            if excluded_edges.contains(&(port.root_id, port.node_id, port.port_child_id, target_id)) {
                continue;
            }
            let forward = port.atom.row < target.row;
            let m2_map = if forward { &dual.m2 } else { &dual.m2_bwd };
            if !m2_map.contains_key(&(port.atom.channel, target.channel)) {
                continue;
            }
            let gate = intent[usize::from(!forward)];
            relay_checks += 1;
            let Some((relay, d)) =
                dual.interaction(Hop::relay(forward), port.atom.input(), target.input())
            else {
                continue;
            };
            let weight = port.premise_weight * gate * relay;
            if !weight.is_finite() || weight <= 0. {
                continue;
            }
            if via_is_higher {
                higher_reused += 1;
            }
            let key = (
                port.atom.row.unwrap(),
                port.atom.slot,
                port.atom.channel,
                port_node.ordinal,
                port.port_child_id,
                target_id,
            );
            let candidate = IndexedProposal {
                root_id: port.root_id,
                via_id: port.node_id,
                via_port_index: port.port_index,
                via_port_child_id: port.port_child_id,
                target_id,
                root: port.root,
                via: port.atom,
                target,
                first: port.premise_weight,
                relay,
                gate,
                direction: unit3(d),
                uses_higher: via_is_higher,
                via_is_verified_premise: true,
            };
            insert_phase_b(key, candidate, (port.node_id, port.port_index));
        }
    }
    for ((class_row, class_slot, class_ch, class_ord, class_child_id, _), mut members) in
        cons_classes
    {
        members.sort_by(|(a, _), (b, _)| {
            b.premise_weight
                .is_finite()
                .cmp(&a.premise_weight.is_finite())
                .then_with(|| b.premise_weight.total_cmp(&a.premise_weight))
                .then_with(|| a.node_id.cmp(&b.node_id))
                .then_with(|| a.port_index.cmp(&b.port_index))
        });
        let Some(&(rep_port, _)) = members.first() else {
            continue;
        };
        let rep_input = rep_port.atom.input();
        for &target_node in &competing {
            let target_id = target_node.id;
            let target = target_node.atom;
            if target.row == Some(class_row) {
                continue;
            }
            let forward = Some(class_row) < target.row;
            let m2_map = if forward { &dual.m2 } else { &dual.m2_bwd };
            if !m2_map.contains_key(&(class_ch, target.channel)) {
                continue;
            }
            let is_eligible = |port: &workbench::PremisePort, port_node: &RelationNode| {
                target_id != port.node_id
                    && !port_node.ancestor_ids.contains(&target_id)
                    && !target_node.ancestor_ids.contains(&port.node_id)
                    && !port_node.constituent_slots.contains(&target.slot)
                    && !excluded_edges.contains(&(
                        port.root_id,
                        port.node_id,
                        port.port_child_id,
                        target_id,
                    ))
            };
            let Some((first_idx, &(first_port, _))) = members
                .iter()
                .enumerate()
                .find(|(_, &(p, pn))| is_eligible(p, pn))
            else {
                continue;
            };
            let gate = intent[usize::from(!forward)];
            relay_checks += 1;
            let Some((relay, d)) =
                dual.interaction(Hop::relay(forward), rep_input, target.input())
            else {
                continue;
            };
            let first_weight = first_port.premise_weight * gate * relay;
            let chosen = if first_weight.is_finite() && first_weight > 0. {
                Some(first_port)
            } else if !first_weight.is_finite() {
                members[first_idx + 1..].iter().find_map(|&(p, pn)| {
                    if !is_eligible(p, pn) {
                        return None;
                    }
                    let w = p.premise_weight * gate * relay;
                    (w.is_finite() && w > 0.).then_some(p)
                })
            } else {
                None
            };
            let Some(port) = chosen else {
                continue;
            };
            higher_reused += 1;
            let key = (
                class_row,
                class_slot,
                class_ch,
                class_ord,
                class_child_id,
                target_id,
            );
            let candidate = IndexedProposal {
                root_id: port.root_id,
                via_id: port.node_id,
                via_port_index: port.port_index,
                via_port_child_id: port.port_child_id,
                target_id,
                root: port.root,
                via: port.atom,
                target,
                first: port.premise_weight,
                relay,
                gate,
                direction: unit3(d),
                uses_higher: true,
                via_is_verified_premise: true,
            };
            insert_phase_b(key, candidate, (port.node_id, port.port_index));
        }
    }

    direct_hits.sort_by(|a, b| b.first.total_cmp(&a.first));
    let mut proposals: Vec<IndexedProposal> = best_per_pair.into_values().collect();
    proposals.sort_by(|a, b| b.weight().total_cmp(&a.weight()));

    RoundProposal {
        entered_relation_ids,
        first_checks,
        relay_checks,
        direct_hits,
        proposals,
        higher_reused,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super::super) enum TerminationReason {
    PoolExhausted,
    ZeroSignal,
    AllFalsified,
    RedundantOnly,
    InsufficientEvidence,
    MaterialUnverifiedOnly,
    FixedPointNoProgress,
    /// Answer mode: every initially selected row (`before_scores > 0.5`) is backed by an active
    /// verified 2-hop path or active consolidated hit with zero authoritative conflicts, and the
    /// current round uncovered no new verified target row (no further mining needed to answer).
    VerifiedAnswerReady,
    /// Residual-driven stop: all remaining candidates fell below the depth-aware salience floor,
    /// or masking already-verified/covered atoms left negligible counterfactual relay drive
    /// `max_s |z2_cf[s]|` (including signed centered-ReLU² responses) after stalling.
    LowResidualStopped,
    BudgetReached,
}

/// Depth-aware salience & counterfactual-masking early-stop policy (spec §0.2, 2026-12-16).
/// `Exhaustive` keeps the legacy full-budget loop for backward-compatible unit probes and A/B.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in super::super) struct ExplorationPolicy {
    pub(in super::super) answer_early_stop: bool,
    pub(in super::super) salience_gate: bool,
    /// Minimum consecutive rounds without a newly verified target row before checking whether
    /// counterfactual-masked residual `max_s |z2_cf[s]|` has dropped to the low-residual floor.
    pub(in super::super) residual_stop_stale_rounds: Option<usize>,
}

impl ExplorationPolicy {
    #[allow(dead_code)]
    pub(in super::super) const fn exhaustive() -> Self {
        Self {
            answer_early_stop: false,
            salience_gate: false,
            residual_stop_stale_rounds: None,
        }
    }

    pub(in super::super) const fn answer() -> Self {
        Self {
            answer_early_stop: true,
            salience_gate: true,
            residual_stop_stale_rounds: Some(1),
        }
    }

    pub(in super::super) const fn learning() -> Self {
        Self {
            answer_early_stop: false,
            salience_gate: true,
            residual_stop_stale_rounds: Some(2),
        }
    }
}

/// Grounded in `seed 31` read-only residual audit: all 9/9 primer consolidated entries (74/88
/// witnesses) and 5/5 grade-1 witnesses have `min_w / r1_max_w >= 0.01`, while `40k`/`60k`
/// multi-hop products drop ~1e-3 per hop and therefore use single-hop `relay * gate` salience.
const SALIENCE_WEIGHT_RATIO: f64 = 0.01;
const SALIENCE_RELAY_RATIO: f64 = 0.01;
const LOW_RESIDUAL_Z2_RATIO: f64 = 0.10;
const LOW_RESIDUAL_Z2_ABS: f64 = 1e-3;

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct VerifiedPath {
    pub(in super::super) round: usize,
    pub(in super::super) root_id: usize,
    pub(in super::super) via_id: usize,
    pub(in super::super) target_id: usize,
    pub(in super::super) root: Atom,
    pub(in super::super) via: Atom,
    pub(in super::super) target: Atom,
    pub(in super::super) root_word: String,
    pub(in super::super) via_word: String,
    pub(in super::super) target_word: String,
    pub(in super::super) direction: Vector,
    pub(in super::super) gate: f64,
    pub(in super::super) weight: f64,
    pub(in super::super) relation_ids: Vec<usize>,
    pub(in super::super) root_via_evidence: EvidenceSource,
    pub(in super::super) via_target_evidence: EvidenceSource,
    pub(in super::super) dir_align: f64,
    pub(in super::super) atoms_added_on_binding: usize,
    pub(in super::super) is_direct_hop: bool,
    /// Unified workbench node ID representing this verified derivation (used for recursive
    /// chaining, ancestor disjointness checks, and multi-level descent!).
    pub(in super::super) workbench_node_id: Option<usize>,
    /// Exact port child node ID when `via` is a multi-port `ConvergentHigher` / `Consolidated` node.
    pub(in super::super) via_port_child_id: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct BranchBinding {
    pub(in super::super) path_index: usize,
    pub(in super::super) round: usize,
    pub(in super::super) root_at: usize,
    pub(in super::super) root_channel: usize,
    pub(in super::super) root_word: String,
    pub(in super::super) via_row: usize,
    pub(in super::super) via_at: usize,
    pub(in super::super) via_slot: usize,
    pub(in super::super) via_channel: usize,
    pub(in super::super) via_word: String,
    pub(in super::super) target_at: usize,
    pub(in super::super) target_slot: usize,
    /// Independent target channel of THIS branch (preserved for dual-space descent!).
    pub(in super::super) target_channel: usize,
    pub(in super::super) target_word: String,
    pub(in super::super) target_vector: Vector,
    pub(in super::super) direction: Vector,
    /// Rigid SO(3) rotation mapping THIS branch's local frame into the shared higher-level frame.
    pub(in super::super) rotation_to_common: Matrix,
    pub(in super::super) unique_slots: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super::super) enum HigherStatus {
    Verified,
    CandidateOnly,
    Revoked,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct DescentVerification {
    /// Non-tautological cross-end prediction: SO(3) fitted strictly from target vectors
    /// predicts Branch B's independent M2 relay direction into Branch A's M2 relay direction.
    pub(in super::super) cross_direction_align: f64,
    /// Marginal drop in full-passage 2-layer `dual.forward_passage` `z2[target_row]` when Branch A's
    /// unique intermediate atom is stripped (strictly 2-layer full-passage delta; NEVER overwritten
    /// with deep isolated DAG activation!).
    pub(in super::super) marginal_a: f64,
    /// Marginal drop in full-passage 2-layer `dual.forward_passage` `z2[target_row]` when Branch B's
    /// unique intermediate atom is stripped.
    pub(in super::super) marginal_b: f64,
    /// Isolated branch causal activation (`z2_only_a` for depth-1, `evaluate_dag_node().causal_activation`
    /// for deep recursive DAG branches — transparently separated from `marginal_a`!).
    pub(in super::super) isolated_dag_a: f64,
    pub(in super::super) isolated_dag_b: f64,
    pub(in super::super) branch_a_is_deep_dag: bool,
    pub(in super::super) branch_b_is_deep_dag: bool,
    /// True when replayed raw bilinear `nomination_weight` (`M1 * gate * M2`) matches the recorded
    /// forward `premise_weight` within tight floating-point tolerance (`1e-6`).
    pub(in super::super) nomination_matches_forward_a: bool,
    pub(in super::super) nomination_matches_forward_b: bool,
    /// Remaining background `z2[target_row]` when BOTH Branch A and Branch B are stripped (e.g., third path C).
    pub(in super::super) background_z2: f64,
    /// True isolated & above-background causal independence:
    /// Isolated Branch B (`shared_root + B` ONLY, zero Path C) recovers positive target relay, AND
    /// stripping A leaves Branch B contributing strictly above background (`z2_no_a - z2_bg > 0`).
    pub(in super::super) without_a_survives: bool,
    /// True isolated & above-background causal independence:
    /// Isolated Branch A (`shared_root + A` ONLY, zero Path C) recovers positive target relay, AND
    /// stripping B leaves Branch A contributing strictly above background (`z2_no_b - z2_bg > 0`).
    pub(in super::super) without_b_survives: bool,
    /// Removing the shared root anchor causally degrades BOTH Isolated A AND Isolated B individually
    /// (prevents an unrelated third path C from faking shared-root causality).
    pub(in super::super) shared_root_causal: bool,
    /// Transparent separation between local relation recovery and crossing the 0.5 answer threshold.
    pub(in super::super) isolated_a_reaches_answer: bool,
    pub(in super::super) isolated_b_reaches_answer: bool,
    /// Concrete local token/room re-verification on the actual graph & QK/prior/split evidence.
    pub(in super::super) concrete_recovery_both: bool,
    /// Real role-swap negative control (swapping via <-> target in M2 / QK room, NOT `dot(p, -d) < 0`).
    pub(in super::super) role_swap_rejected: bool,
    /// Pre-acceptance chained top-down recursive descent re-verification across EVERY layer
    /// down to grounded leaves (`R ∈ SO(3)`, top-down recovered direction alignment, frozen M2
    /// derivation re-checks, and concrete leaf token existence).
    pub(in super::super) recursive_descent_verified: bool,
}

impl DescentVerification {
    pub(in super::super) fn causal_independent(&self) -> bool {
        let a_ok = if self.branch_a_is_deep_dag {
            self.isolated_dag_a > 1e-9
                && self.nomination_matches_forward_a
                && self.without_b_survives
        } else {
            self.marginal_a > 1e-9 && self.isolated_dag_a > 1e-9 && self.without_b_survives
        };
        let b_ok = if self.branch_b_is_deep_dag {
            self.isolated_dag_b > 1e-9
                && self.nomination_matches_forward_b
                && self.without_a_survives
        } else {
            self.marginal_b > 1e-9 && self.isolated_dag_b > 1e-9 && self.without_a_survives
        };
        a_ok && b_ok && self.shared_root_causal
    }

    pub(in super::super) fn passed(&self) -> bool {
        self.cross_direction_align >= 0.45
            && self.causal_independent()
            && self.concrete_recovery_both
            && self.role_swap_rejected
            && self.recursive_descent_verified
    }
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super::super) struct HigherRelation {
    pub(in super::super) id: usize,
    /// Unified workbench node ID for this higher-level relation (enables `K + L -> M` and `H1 + H2 -> H3`).
    pub(in super::super) workbench_node_id: Option<usize>,
    /// Dedicated higher-level slot (`HIGHER_GROUND_BASE + id`), strictly disjoint from branch slots.
    pub(in super::super) dedicated_slot: usize,
    pub(in super::super) formed_round: usize,
    pub(in super::super::super) status: HigherStatus,
    pub(in super::super) shared_root_word: String,
    pub(in super::super) shared_target_row: usize,
    pub(in super::super) shared_target_word: String,
    /// Common unit 3D axis in the aligned higher-level constraint space (derived from the
    /// aligned cross-branch relay invariant, NOT blindly copying Branch A's raw slot).
    pub(in super::super) common_axis: Vector,
    pub(in super::super) shared_slots: Vec<usize>,
    /// Both branches keep their independent `target_channel`, `target_slot`, and `SO(3)` transform.
    pub(in super::super) branches: Vec<BranchBinding>,
    pub(in super::super) verification: DescentVerification,
}

/// Remove a specific set of atom occurrences from counterfactual copies of `q_vec` and `s_vecs`
/// WITHOUT touching any learned weights or permanent memory.
fn strip_atoms_counterfactual(
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    remove: &[Atom],
) -> (ActiveDVec, Vec<ActiveDVec>) {
    let mut q_out = q_vec.clone();
    let mut ss_out = s_vecs.to_vec();
    let strip_one = |dvec: &mut ActiveDVec, ch: usize, vec: Vector| {
        if let Some(list) = dvec.channels.get_mut(&ch) {
            if let Some(pos) = list
                .iter()
                .position(|v| v.map(f64::to_bits) == vec.map(f64::to_bits))
            {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                dvec.channels.remove(&ch);
            }
        }
    };
    for a in remove {
        match a.row {
            None => strip_one(&mut q_out, a.channel, a.vector),
            Some(r) => {
                if let Some(sv) = ss_out.get_mut(r) {
                    strip_one(sv, a.channel, a.vector);
                }
            }
        }
    }
    (q_out, ss_out)
}

/// Build an isolated passage view containing ONLY one branch's `(root, via, target)`
/// atoms (keeping `q_lex_seq` solely for the question-intent gate) so no third path C
/// can ever masquerade as this branch's signal.
fn build_isolated_branch_passage(
    num_rows: usize,
    q_lex_seq: &[Vector],
    root: Option<Atom>,
    via: Atom,
    target: Atom,
) -> (ActiveDVec, Vec<ActiveDVec>) {
    let mut q_iso = ActiveDVec::default();
    q_iso.lex_seq = q_lex_seq.to_vec();
    if let Some(r) = root {
        q_iso.push(r.channel, r.vector);
    }
    let mut ss_iso = vec![ActiveDVec::default(); num_rows];
    if let Some(vr) = via.row {
        if let Some(sv) = ss_iso.get_mut(vr) {
            sv.push(via.channel, via.vector);
        }
    }
    if let Some(tr) = target.row {
        if let Some(sv) = ss_iso.get_mut(tr) {
            sv.push(target.channel, target.vector);
        }
    }
    (q_iso, ss_iso)
}

/// Concrete local token/room re-verification (never returns `true` blindly!),
/// also returning exact physical QK room reads performed.
fn verify_concrete_branch_recovery(
    p: &VerifiedPath,
    graph: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
) -> (bool, usize) {
    let mut qk_reads = 0usize;
    let Some(via_row) = p.via.row else {
        return (false, qk_reads);
    };
    let Some(target_row) = p.target.row else {
        return (false, qk_reads);
    };
    match p.via_target_evidence {
        EvidenceSource::DirectedQkRoom => {
            let mut slots = vec![p.target.slot, p.via.slot];
            if let Some(first) = graph.rows.first() {
                if let Some(q_end) = first.iter().position(|t| t.text == "？") {
                    if let Some(vt) = graph.rows.get(via_row).and_then(|r| r.get(q_end + 1 + p.via.at)) {
                        for &(s, _) in &vt.grounded {
                            if !slots.contains(&s) {
                                slots.push(s);
                            }
                        }
                    }
                    if let Some(tt) = graph.rows.get(target_row).and_then(|r| r.get(q_end + 1 + p.target.at)) {
                        for &(s, _) in &tt.grounded {
                            if !slots.contains(&s) {
                                slots.push(s);
                            }
                        }
                    }
                }
            }
            for slot in slots {
                if chunks::is_abstract_slot(slot) {
                    continue;
                }
                if let Some(&(meta, room)) = qk_index.get(&slot) {
                    if !meta.label.starts_with("P#") && !meta.label.starts_with("PV#") {
                        continue;
                    }
                    qk_reads += 1;
                    if let (Some(qp), Some(kp)) =
                        (room.query_pos(&p.via_word), room.key_pos(&p.target_word))
                    {
                        if dot3(qp, kp) >= 0.45 && norm3(sub3(qp, kp)) <= 1.05 {
                            return (true, qk_reads);
                        }
                    }
                }
            }
            (false, qk_reads)
        }
        EvidenceSource::SharedPriorBinding => {
            let Some(first) = graph.rows.first() else {
                return (false, qk_reads);
            };
            let Some(q_end) = first.iter().position(|t| t.text == "？") else {
                return (false, qk_reads);
            };
            let Some(vt) = graph.rows.get(via_row).and_then(|r| r.get(q_end + 1 + p.via.at)) else {
                return (false, qk_reads);
            };
            let Some(tt) = graph
                .rows
                .get(target_row)
                .and_then(|r| r.get(q_end + 1 + p.target.at))
            else {
                return (false, qk_reads);
            };
            let prior_match = vt.prior.iter().any(|&(fa, va)| {
                tt.prior
                    .iter()
                    .any(|&(fb, vb)| fb == fa && dot3(unit3(va), unit3(vb)) >= 0.55)
            });
            let room_match = vt.grounded.iter().any(|&(sa, va)| {
                !chunks::is_abstract_slot(sa)
                    && tt
                        .grounded
                        .iter()
                        .any(|&(sb, vb)| sb == sa && dot3(unit3(va), unit3(vb)) >= 0.55)
            });
            (prior_match || room_match, qk_reads)
        }
        EvidenceSource::SplitSharedRoom => (p.atoms_added_on_binding > 0 && p.dir_align >= 0.35, qk_reads),
        EvidenceSource::VerifiedPremiseChain => (false, qk_reads),
    }
}

/// P1 + P2 Non-tautological verification of a candidate convergent pair `(old_p, new_p)`.
/// Wrapper defaulting `workbench = None` for direct unit-test calls.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn verify_convergent_higher(
    id: usize,
    round: usize,
    old_idx: usize,
    old_p: &VerifiedPath,
    new_idx: usize,
    new_p: &VerifiedPath,
    dual: &DualDynamicAttn,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    graph: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
) -> Option<(HigherRelation, usize, usize)> {
    verify_convergent_higher_with_wb(
        id,
        round,
        old_idx,
        old_p,
        new_idx,
        new_p,
        dual,
        base_scores,
        q_vec,
        s_vecs,
        graph,
        qk_index,
        None,
        None,
    )
    .map(|(hr, checks, qk, _)| (hr, checks, qk))
}

/// P1 + P2 Non-tautological verification supporting BOTH depth-1 and arbitrary recursive
/// depth-k workbench chains (`A+B->C -> C+D->E -> E+F->G1` converging with `H+I->G2`):
/// 1. Requires strictly disjoint transitive ancestor sets (when `workbench` is provided) and
///    disjoint relation IDs, distinct intermediate paths, geometric root & target bindings.
/// 2. Fits rigid SO(3) `R_new_to_old` strictly from `(target_new -> target_old)` and tests it
///    on independent M2 relay directions (`dot3(R * dir_new, dir_old) >= 0.45`).
/// 3. Runs TRUE isolated + marginal + background-subtracted counterfactual ablations (ZERO
///    weight mutation; completely immune to third-path C hijacking at ANY recursion depth!).
/// 4. Re-verifies concrete local token recovery and real `via <-> target` role-swap rejection.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn verify_convergent_higher_with_wb(
    id: usize,
    round: usize,
    old_idx: usize,
    old_p: &VerifiedPath,
    new_idx: usize,
    new_p: &VerifiedPath,
    dual: &DualDynamicAttn,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    graph: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
    workbench: Option<&RelationWorkbench>,
    split_evidence: Option<&Evidence>,
) -> Option<(HigherRelation, usize, usize, usize)> {
    if old_p.is_direct_hop || new_p.is_direct_hop {
        return None;
    }
    let target_row = new_p.target.row?;
    if old_p.target.row != Some(target_row) {
        return None;
    }
    // C1: Strictly disjoint relation instances, transitive ancestor closures, & distinct via.
    if let (Some(wb), Some(na), Some(nb)) =
        (workbench, old_p.workbench_node_id, new_p.workbench_node_id)
    {
        if !wb.strictly_disjoint_provenance(na, nb) {
            return None;
        }
    }
    let new_set: BTreeSet<usize> = new_p.relation_ids.iter().copied().collect();
    if old_p.relation_ids.iter().any(|rid| new_set.contains(rid)) {
        return None;
    }
    if !super::consolidate::branches_have_independent_vias(&old_p.via, &new_p.via, false, false) {
        return None;
    }
    // C2: Strictly geometric root & target entity alignment (NO literal string equality shortcut!).
    let target_aligned =
        tokens_share_entity_binding(graph, Some(target_row), old_p.target.at, new_p.target.at);
    let root_aligned = tokens_share_entity_binding(graph, None, old_p.root.at, new_p.root.at);
    if !target_aligned || !root_aligned {
        return None;
    }

    // Component stripping: identify shared vs branch-specific slots.
    let slots_old: BTreeSet<usize> = [old_p.root.slot, old_p.via.slot, old_p.target.slot]
        .into_iter()
        .collect();
    let slots_new: BTreeSet<usize> = [new_p.root.slot, new_p.via.slot, new_p.target.slot]
        .into_iter()
        .collect();
    let shared_slots: Vec<usize> = slots_old.intersection(&slots_new).copied().collect();
    let unique_old: Vec<usize> = slots_old.difference(&slots_new).copied().collect();
    let unique_new: Vec<usize> = slots_new.difference(&slots_old).copied().collect();
    if unique_old.is_empty() && unique_new.is_empty() && old_p.via.row == new_p.via.row {
        return None;
    }

    // P2.1: Fit rigid SO(3) STRICTLY on target vectors, test on INDEPENDENT M2 relay directions!
    let t_old = unit3(old_p.target.vector);
    let t_new = unit3(new_p.target.vector);
    // P2.1: Non-tautological SO(3) cross-end prediction:
    // Fit rigid SO(3) rotation STRICTLY from target vectors (t_new -> t_old), then test
    // whether that SAME rotation predicts the INDEPENDENT M2 relay direction (new -> old).
    let rot_new_to_old = align_so3_single(t_new, t_old);
    let aligned_relay_new = unit3(mat3x3_mul_vec3(&rot_new_to_old, unit3(new_p.direction)));
    let cross_direction_align = dot3(aligned_relay_new, unit3(old_p.direction));

    // Build a genuine canonical higher-level 3D coordinate system (NEITHER branch is privileged):
    // Both Branch A and Branch B rotate via rigid SO(3) (`rot_a_to_common`, `rot_b_to_common`)
    // so both target axes map to canonical +X, and the shared higher-level invariant axis is the
    // symmetric S^2 geodesic midpoint of the two already-aligned unit relay directions inside
    // that single canonical frame.
    let canonical_target_axis = [1.0, 0.0, 0.0];
    let rot_a_to_common = align_so3_single(t_old, canonical_target_axis);
    let rot_b_to_common = mat3x3_mul_mat3x3(&rot_a_to_common, &rot_new_to_old);
    let relay_a_common = unit3(mat3x3_mul_vec3(&rot_a_to_common, unit3(old_p.direction)));
    let relay_b_common = unit3(mat3x3_mul_vec3(&rot_b_to_common, unit3(new_p.direction)));
    let mid_sum = [
        relay_a_common[0] + relay_b_common[0],
        relay_a_common[1] + relay_b_common[1],
        relay_a_common[2] + relay_b_common[2],
    ];
    let common_axis = if norm3(mid_sum) > 1e-9 {
        unit3(mid_sum)
    } else {
        relay_a_common
    };

    // P1: True isolated + marginal + background-subtracted counterfactual ablations
    // via topological DAG replay (ZERO weight mutation, ZERO flattening back to original leaf
    // vectors, ZERO `premises[0]` collapse, completely immune to third-path C at ANY depth!).
    let mut verification_checks = 0usize;
    let mut verification_forward_upper = 0usize;
    let mut verification_qk_reads = 0usize;

    let is_depth1_a = match (workbench, old_p.workbench_node_id) {
        (Some(wb), Some(na)) => wb.nodes.get(na).is_none_or(|n| n.tier <= 1),
        _ => true,
    };
    let is_depth1_b = match (workbench, new_p.workbench_node_id) {
        (Some(wb), Some(nb)) => wb.nodes.get(nb).is_none_or(|n| n.tier <= 1),
        _ => true,
    };

    // Always measure honest 2-layer full-passage marginals (`z2_full - z2_no_branch`) when at
    // least one branch is depth-1 (and set deep branches' `marginal` strictly to 0.0 instead of
    // masquerading isolated multi-hop DAG activation as a 2-layer full-passage difference!).
    let (z2_full, z2_no_a, z2_no_b, background_z2) = {
        let (_, _, zf, _, cf) = dual.forward_passage_counted(base_scores, q_vec, s_vecs);
        verification_checks += cf.actual();
        verification_forward_upper += cf.theoretical_upper_bound;
        let a_unique_atoms: Vec<Atom> = workbench
            .zip(old_p.workbench_node_id)
            .map(|(wb, na)| wb.unique_intermediate_atoms(na))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![old_p.via]);
        let b_unique_atoms: Vec<Atom> = workbench
            .zip(new_p.workbench_node_id)
            .map(|(wb, nb)| wb.unique_intermediate_atoms(nb))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![new_p.via]);
        let mut ab_unique_atoms = a_unique_atoms.clone();
        ab_unique_atoms.extend_from_slice(&b_unique_atoms);

        let (qa, ssa) = strip_atoms_counterfactual(q_vec, s_vecs, &a_unique_atoms);
        let (_, _, zna, _, ca) = dual.forward_passage_counted(base_scores, &qa, &ssa);
        verification_checks += ca.actual();
        verification_forward_upper += ca.theoretical_upper_bound;

        let (qb, ssb) = strip_atoms_counterfactual(q_vec, s_vecs, &b_unique_atoms);
        let (_, _, znb, _, cb) = dual.forward_passage_counted(base_scores, &qb, &ssb);
        verification_checks += cb.actual();
        verification_forward_upper += cb.theoretical_upper_bound;

        let (q_bg, ss_bg) = strip_atoms_counterfactual(q_vec, s_vecs, &ab_unique_atoms);
        let (_, _, zbg, _, cbg) = dual.forward_passage_counted(base_scores, &q_bg, &ss_bg);
        verification_checks += cbg.actual();
        verification_forward_upper += cbg.theoretical_upper_bound;
        (zf, zna, znb, zbg[target_row])
    };
    let marginal_a = z2_full[target_row] - z2_no_a[target_row];
    let marginal_b = z2_full[target_row] - z2_no_b[target_row];

    let empty_ablated = BTreeSet::new();
    let provenance_of = |wb: &RelationWorkbench, nid: usize| -> BTreeSet<usize> {
        let mut s = wb
            .nodes
            .get(nid)
            .map(|n| n.ancestor_ids.clone())
            .unwrap_or_default();
        s.insert(nid);
        s
    };

    // Isolated Branch A evaluation (`shared_root + Branch A DAG` ONLY, zero Path B, zero Path C!)
    let (z_iso_a, z_iso_a_nr, isolated_a_reaches_answer, without_b_survives, nom_match_a) =
        if is_depth1_a {
            let (q_only_a, ss_only_a) = build_isolated_branch_passage(
                s_vecs.len(),
                &q_vec.lex_seq,
                Some(old_p.root),
                old_p.via,
                old_p.target,
            );
            let (_, _, z2_only_a, y2_only_a, c_only_a) =
                dual.forward_passage_counted(base_scores, &q_only_a, &ss_only_a);
            verification_checks += c_only_a.actual();
            verification_forward_upper += c_only_a.theoretical_upper_bound;
            let (q_only_a_nr, ss_only_a_nr) = build_isolated_branch_passage(
                s_vecs.len(),
                &q_vec.lex_seq,
                None,
                old_p.via,
                old_p.target,
            );
            let (_, _, z2_only_a_nr, _, c_only_a_nr) =
                dual.forward_passage_counted(base_scores, &q_only_a_nr, &ss_only_a_nr);
            verification_checks += c_only_a_nr.actual();
            verification_forward_upper += c_only_a_nr.theoretical_upper_bound;
            let surv_a =
                z2_only_a[target_row] > 1e-9 && (z2_no_b[target_row] - background_z2) > 1e-9;
            (
                z2_only_a[target_row],
                z2_only_a_nr[target_row],
                y2_only_a[target_row] > 0.5,
                surv_a,
                true,
            )
        } else if let (Some(wb), Some(na)) = (workbench, old_p.workbench_node_id) {
            let rep_a: DagReplay = wb.evaluate_dag_node(
                na,
                dual,
                base_scores,
                &q_vec.lex_seq,
                Some(old_p.root),
                &empty_ablated,
            );
            let rep_a_nr: DagReplay = wb.evaluate_dag_node(
                na,
                dual,
                base_scores,
                &q_vec.lex_seq,
                None,
                &empty_ablated,
            );
            let b_prov = new_p
                .workbench_node_id
                .map(|nb| provenance_of(wb, nb))
                .unwrap_or_default();
            let rep_a_nb: DagReplay = wb.evaluate_dag_node(
                na,
                dual,
                base_scores,
                &q_vec.lex_seq,
                Some(old_p.root),
                &b_prov,
            );
            verification_checks += rep_a.checks + rep_a_nr.checks + rep_a_nb.checks;
            let dir_ok = rep_a
                .direction
                .is_some_and(|d| dot3(d, unit3(old_p.direction)) >= DESCENT_ALIGN_MIN);
            let za = if dir_ok { rep_a.causal_activation } else { 0.0 };
            let base_t = base_scores.get(target_row).copied().unwrap_or(0.0);
            (
                za,
                rep_a_nr.causal_activation,
                (base_t + za) > 0.5,
                za > 1e-9 && rep_a_nb.causal_activation > 1e-9 && rep_a_nr.nomination_weight == 0.0,
                rep_a.nomination_matches_forward,
            )
        } else {
            (0.0, 0.0, false, false, false)
        };

    // Isolated Branch B evaluation (`shared_root + Branch B DAG` ONLY, zero Path A, zero Path C!)
    let (z_iso_b, z_iso_b_nr, isolated_b_reaches_answer, without_a_survives, nom_match_b) =
        if is_depth1_b {
            let (q_only_b, ss_only_b) = build_isolated_branch_passage(
                s_vecs.len(),
                &q_vec.lex_seq,
                Some(new_p.root),
                new_p.via,
                new_p.target,
            );
            let (_, _, z2_only_b, y2_only_b, c_only_b) =
                dual.forward_passage_counted(base_scores, &q_only_b, &ss_only_b);
            verification_checks += c_only_b.actual();
            verification_forward_upper += c_only_b.theoretical_upper_bound;
            let (q_only_b_nr, ss_only_b_nr) = build_isolated_branch_passage(
                s_vecs.len(),
                &q_vec.lex_seq,
                None,
                new_p.via,
                new_p.target,
            );
            let (_, _, z2_only_b_nr, _, c_only_b_nr) =
                dual.forward_passage_counted(base_scores, &q_only_b_nr, &ss_only_b_nr);
            verification_checks += c_only_b_nr.actual();
            verification_forward_upper += c_only_b_nr.theoretical_upper_bound;
            let surv_b =
                z2_only_b[target_row] > 1e-9 && (z2_no_a[target_row] - background_z2) > 1e-9;
            (
                z2_only_b[target_row],
                z2_only_b_nr[target_row],
                y2_only_b[target_row] > 0.5,
                surv_b,
                true,
            )
        } else if let (Some(wb), Some(nb)) = (workbench, new_p.workbench_node_id) {
            let rep_b: DagReplay = wb.evaluate_dag_node(
                nb,
                dual,
                base_scores,
                &q_vec.lex_seq,
                Some(new_p.root),
                &empty_ablated,
            );
            let rep_b_nr: DagReplay = wb.evaluate_dag_node(
                nb,
                dual,
                base_scores,
                &q_vec.lex_seq,
                None,
                &empty_ablated,
            );
            let a_prov = old_p
                .workbench_node_id
                .map(|na| provenance_of(wb, na))
                .unwrap_or_default();
            let rep_b_na: DagReplay = wb.evaluate_dag_node(
                nb,
                dual,
                base_scores,
                &q_vec.lex_seq,
                Some(new_p.root),
                &a_prov,
            );
            verification_checks += rep_b.checks + rep_b_nr.checks + rep_b_na.checks;
            let dir_ok = rep_b
                .direction
                .is_some_and(|d| dot3(d, unit3(new_p.direction)) >= DESCENT_ALIGN_MIN);
            let zb = if dir_ok { rep_b.causal_activation } else { 0.0 };
            let base_t = base_scores.get(target_row).copied().unwrap_or(0.0);
            (
                zb,
                rep_b_nr.causal_activation,
                (base_t + zb) > 0.5,
                zb > 1e-9 && rep_b_na.causal_activation > 1e-9 && rep_b_nr.nomination_weight == 0.0,
                rep_b.nomination_matches_forward,
            )
        } else {
            (0.0, 0.0, false, false, false)
        };

    let shared_root_causal =
        (z_iso_a - z_iso_a_nr) > 1e-9 && (z_iso_b - z_iso_b_nr) > 1e-9;

    // P2.2: Concrete local token/room recovery on BOTH branches (counting QK reads).
    let (rec_a, qk_rec_a) = verify_concrete_branch_recovery(old_p, graph, qk_index);
    let (rec_b, qk_rec_b) = verify_concrete_branch_recovery(new_p, graph, qk_index);
    verification_qk_reads += qk_rec_a + qk_rec_b;
    let concrete_recovery_both = rec_a && rec_b;

    // P2.3: Real role-swap negative control (swapping via <-> target in M2 / QK room).
    // NEVER uses `dot(p, -d) < 0`!
    let mut check_branch_swap = |p: &VerifiedPath| -> bool {
        let forward = p.via.row < p.target.row;
        verification_checks += 2;
        let orig_relay = dual
            .interaction(Hop::relay(forward), p.via.input(), p.target.input())
            .map_or(0.0, |(v, _)| v);
        let swapped_relay = dual
            .interaction(Hop::relay(!forward), p.target.input(), p.via.input())
            .map_or(0.0, |(v, _)| v);
        let m2_asymmetric = orig_relay > 0.0 && swapped_relay < orig_relay - 1e-9;
        let mut qk_conflict_on_swap = false;
        if p.via_word != p.target_word {
            for slot in [p.target.slot, p.via.slot] {
                if let Some(&(meta, room)) = qk_index.get(&slot) {
                    if meta.label.starts_with("P#") {
                        verification_qk_reads += 1;
                        if let (Some(qf), Some(kf), Some(qr), Some(kr)) = (
                            room.query_pos(&p.via_word),
                            room.key_pos(&p.target_word),
                            room.query_pos(&p.target_word),
                            room.key_pos(&p.via_word),
                        ) {
                            if dot3(qr, kr) < dot3(qf, kf) - 0.05 {
                                qk_conflict_on_swap = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        m2_asymmetric || qk_conflict_on_swap
    };
    let role_swap_rejected = check_branch_swap(old_p) && check_branch_swap(new_p);

    // P2.4: Pre-acceptance chained top-down recursive descent re-verification gate!
    // Must pass BEFORE marking `HigherStatus::Verified` or superseding lower branches.
    let (recursive_descent_verified, desc_checks) =
        match (workbench, old_p.workbench_node_id, new_p.workbench_node_id) {
            (Some(wb), Some(na), Some(nb)) => wb.verify_tentative_higher_descent(
                common_axis,
                na,
                rot_a_to_common,
                old_p.direction,
                nb,
                rot_b_to_common,
                new_p.direction,
                dual,
                graph,
                split_evidence,
            ),
            _ => {
                let so3_ok = is_valid_so3(&rot_a_to_common) && is_valid_so3(&rot_b_to_common);
                let inv_a = crate::math3d::mat3x3_transpose(&rot_a_to_common);
                let inv_b = crate::math3d::mat3x3_transpose(&rot_b_to_common);
                let align_a = dot3(
                    unit3(mat3x3_mul_vec3(&inv_a, common_axis)),
                    unit3(old_p.direction),
                );
                let align_b = dot3(
                    unit3(mat3x3_mul_vec3(&inv_b, common_axis)),
                    unit3(new_p.direction),
                );
                (
                    so3_ok && align_a >= DESCENT_ALIGN_MIN && align_b >= DESCENT_ALIGN_MIN,
                    0,
                )
            }
        };
    verification_checks += desc_checks;

    let verification = DescentVerification {
        cross_direction_align,
        marginal_a,
        marginal_b,
        isolated_dag_a: z_iso_a,
        isolated_dag_b: z_iso_b,
        branch_a_is_deep_dag: !is_depth1_a,
        branch_b_is_deep_dag: !is_depth1_b,
        nomination_matches_forward_a: nom_match_a,
        nomination_matches_forward_b: nom_match_b,
        background_z2,
        without_a_survives,
        without_b_survives,
        shared_root_causal,
        isolated_a_reaches_answer,
        isolated_b_reaches_answer,
        concrete_recovery_both,
        role_swap_rejected,
        recursive_descent_verified,
    };
    let status = if verification.passed() {
        HigherStatus::Verified
    } else {
        HigherStatus::CandidateOnly
    };

    let b_old = BranchBinding {
        path_index: old_idx,
        round: old_p.round,
        root_at: old_p.root.at,
        root_channel: old_p.root.channel,
        root_word: old_p.root_word.clone(),
        via_row: old_p.via.row.unwrap(),
        via_at: old_p.via.at,
        via_slot: old_p.via.slot,
        via_channel: old_p.via.channel,
        via_word: old_p.via_word.clone(),
        target_at: old_p.target.at,
        target_slot: old_p.target.slot,
        target_channel: old_p.target.channel,
        target_word: old_p.target_word.clone(),
        target_vector: t_old,
        direction: unit3(old_p.direction),
        rotation_to_common: rot_a_to_common,
        unique_slots: unique_old,
    };
    let b_new = BranchBinding {
        path_index: new_idx,
        round: new_p.round,
        root_at: new_p.root.at,
        root_channel: new_p.root.channel,
        root_word: new_p.root_word.clone(),
        via_row: new_p.via.row.unwrap(),
        via_at: new_p.via.at,
        via_slot: new_p.via.slot,
        via_channel: new_p.via.channel,
        via_word: new_p.via_word.clone(),
        target_at: new_p.target.at,
        target_slot: new_p.target.slot,
        target_channel: new_p.target.channel,
        target_word: new_p.target_word.clone(),
        target_vector: t_new,
        direction: unit3(new_p.direction),
        rotation_to_common: rot_b_to_common,
        unique_slots: unique_new,
    };

    Some((
        HigherRelation {
            id,
            workbench_node_id: None,
            dedicated_slot: HIGHER_GROUND_BASE + id,
            formed_round: round,
            status,
            shared_root_word: old_p.root_word.clone(),
            shared_target_row: target_row,
            shared_target_word: old_p.target_word.clone(),
            common_axis,
            shared_slots,
            branches: vec![b_old, b_new],
            verification,
        },
        verification_checks,
        verification_qk_reads,
        verification_forward_upper,
    ))
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super::super) struct RoundLog {
    pub(in super::super) round: usize,
    pub(in super::super) entered_relation_ids: Vec<usize>,
    pub(in super::super) excluded_verified: usize,
    pub(in super::super) excluded_falsified_edges: usize,
    pub(in super::super) excluded_suspended_edges: usize,
    pub(in super::super) first_checks: usize,
    pub(in super::super) relay_checks: usize,
    pub(in super::super::super) proposed: usize,
    pub(in super::super::super) evaluated: usize,
    pub(in super::super) verified_added: usize,
    pub(in super::super) material_only: usize,
    pub(in super::super) conflicts: usize,
    pub(in super::super) duplicates: usize,
    pub(in super::super) insufficient: usize,
    pub(in super::super) higher_reused: usize,
    pub(in super::super) physical_qk_reads: usize,
    pub(in super::super) visits: Vec<VisitRecord>,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super::super) struct ExplorationReport {
    pub(in super::super::super) rounds: Vec<RoundLog>,
    pub(in super::super) first_visited_room: Option<usize>,
    pub(in super::super) first_visited_position: Option<(usize, usize)>,
    pub(in super::super) physical_qk_reads_total: usize,
    pub(in super::super) physical_visits_total: usize,
    /// Currently active (unrevoked) verified paths participating in final decision and scoring.
    pub(in super::super) verified_paths: Vec<VerifiedPath>,
    /// Full append-only historical audit trail of verified paths (including any later revoked via
    /// dependency invalidation); preserved for inspection only and NEVER eligible for acceptance.
    pub(in super::super) historical_verified_paths: Vec<VerifiedPath>,
    pub(in super::super::super) higher_candidates_count: usize,
    pub(in super::super::super) higher_relations: Vec<HigherRelation>,
    pub(in super::super::super) higher_reused_total: usize,
    pub(in super::super::super) descent_verified_total: usize,
    pub(in super::super) consolidated_hits: Vec<ConsolidatedHit>,
    /// True when the read-only consolidated recall check budget ran out before exhausting all
    /// entries (means "not yet verified", NEVER "no evidence exists in this passage").
    pub(in super::super) recall_budget_exhausted: bool,
    pub(in super::super) incomplete_recall_entry_ids: Vec<usize>,
    /// Exact count of `dual.interaction` calls executed inside `ConsolidatedBank::recall_on_passage`.
    pub(in super::super) consolidation_recall_checks: usize,
    /// Exact count of actually executed counterfactual forward-pass `gated_cell` atom-pair
    /// evaluations (via `forward_passage_counted`, respecting `alpha1[sp] <= 0.0` row skips and
    /// absent sparse `(r, c)` blocks), DAG replay checks, role-swap checks, and conflict checks.
    pub(in super::super) verification_checks: usize,
    /// Dense cross-row theoretical pairing upper bound for `forward_passage_counted` calls inside
    /// verification & conflict checks (reported separately; NOT added to `total_actual_checks`).
    pub(in super::super) verification_forward_checks_upper_bound: usize,
    /// Matrix re-checks performed while building final-report `recursive_descents` traces.
    pub(in super::super) report_descent_checks: usize,
    /// Theoretical estimate of lower-level pairings bypassed by consolidated hits (reported
    /// separately from actual total checks so net cost is never obscured).
    pub(in super::super) estimated_lower_pairings_bypassed: usize,
    /// Actual total checks = `consolidation_recall_checks + total_first_checks + total_relay_checks + verification_checks + report_descent_checks`.
    pub(in super::super) total_actual_checks: usize,
    pub(in super::super) material_only_count: usize,
    pub(in super::super) falsified_edges_count: usize,
    pub(in super::super) suspended_edges_count: usize,
    pub(in super::super) duplicate_edges_count: usize,
    pub(in super::super::super) termination: TerminationReason,
    pub(in super::super) total_first_checks: usize,
    pub(in super::super) total_relay_checks: usize,
    pub(in super::super) before: Vec<f64>,
    pub(in super::super) half: Vec<f64>,
    pub(in super::super) after: Vec<f64>,
    pub(in super::super) accepted_flips: usize,
    pub(in super::super) vetoed_flips: usize,
    pub(in super::super) directed_atoms_added: usize,
    /// Stratified convergence & independence counters (never conflating distinct rigor tiers!):
    /// 1. Distinct verified derivation paths discovered.
    pub(in super::super) distinct_verified_paths_count: usize,
    /// 2. Node-disjoint verified path pairs converging on the same aligned root & target entity.
    pub(in super::super) convergent_target_pairs_count: usize,
    /// 3. Convergent pairs that passed TRUE isolated + marginal counterfactual causal ablation.
    pub(in super::super) causal_independent_pairs_count: usize,
    /// 4. Subset of causal-independent pairs that stayed `CandidateOnly` (failed descent/SO(3)/swap).
    pub(in super::super) candidate_causal_only_count: usize,
    /// True ONLY when at least one `HigherRelation` passed FULL `HigherStatus::Verified`
    /// (including `recursive_descent_verified` — NEVER triggered by `CandidateOnly`!).
    pub(in super::super::super) gained_independent_path: bool,
    pub(in super::super::super) unchanged_nonempty_with_new_path: bool,
    /// Unified recursive workbench snapshot (all tiers, active premises, sub-goals, wakeups,
    /// and any preserved unfinished state if stopped by compute budget).
    pub(in super::super) workbench: WorkbenchSnapshot,
    /// Verified acyclic recursive descent traces from highest-tier derived/higher nodes back to leaves.
    pub(in super::super) recursive_descents: Vec<RecursiveDescentTrace>,
}

fn token_offset_for_byte_start(graph: &Graph, row: Option<usize>, byte_start: usize) -> usize {
    let Some(first) = graph.rows.first() else {
        return 0;
    };
    let Some(q_end) = first.iter().position(|t| t.text == "？") else {
        return 0;
    };
    let slice = match row {
        None => &first[..q_end],
        Some(r) => match graph.rows.get(r) {
            Some(tokens) if tokens.len() > q_end + 1 => &tokens[q_end + 1..],
            _ => return 0,
        },
    };
    let mut cursor = 0usize;
    for (idx, tok) in slice.iter().enumerate() {
        let end = cursor + tok.text.len();
        if byte_start >= cursor && byte_start < end {
            return idx;
        }
        cursor = end;
    }
    0
}

fn token_word(graph: &Graph, row: Option<usize>, at: usize) -> String {
    let Some(first) = graph.rows.first() else {
        return String::new();
    };
    let Some(q_end) = first.iter().position(|t| t.text == "？") else {
        return String::new();
    };
    match row {
        None => first.get(at).map(|t| t.text.clone()).unwrap_or_default(),
        Some(r) => graph
            .rows
            .get(r)
            .and_then(|tokens| tokens.get(q_end + 1 + at))
            .map(|t| t.text.clone())
            .unwrap_or_default(),
    }
}

pub(in super::super) fn verified_report(paths: &[VerifiedPath], before: &[f64]) -> Report {
    let mut report = Report {
        before: before.to_vec(),
        after: before.to_vec(),
        ..Report::default()
    };
    for p in paths {
        if p.is_direct_hop {
            continue;
        }
        report.proposals.push(Proposal {
            root: p.root,
            via: p.via,
            target: p.target,
            first: p.weight.max(1e-9),
            relay: 1.0,
            gate: p.gate,
            direction: p.direction,
        });
    }
    let mut seen = BTreeSet::new();
    for (i, p) in report.proposals.iter().enumerate() {
        let origin = |a: Atom| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits));
        if seen.insert((
            origin(p.root),
            origin(p.via),
            p.target.row,
            p.target.at,
            p.target.slot,
            p.target.channel,
        )) {
            report.messages.push(i);
        }
    }
    report
}

/// Positive-retention component stripping & selective acceptance (B32 / B36).
/// Backward-compatible wrapper (no `Graph` -> query splits do not unlock unrelated rows).
pub(in super::super) fn selective_accept(
    before: &[f64],
    half: &[f64],
    after: &[f64],
    verified_paths: &[VerifiedPath],
    conflict_rows: &BTreeSet<usize>,
    falsified_edges: &BTreeSet<(usize, usize, usize)>,
    evidence: &Evidence,
) -> (Vec<bool>, usize, usize) {
    let keyed: BTreeSet<EdgeKey> = falsified_edges
        .iter()
        .map(|&(r, v, t)| (r, v, None, t))
        .collect();
    selective_accept_scoped(
        before,
        half,
        after,
        verified_paths,
        conflict_rows,
        &keyed,
        evidence,
        None,
    )
}

/// Strictly scoped selective acceptance (B32 / B36):
/// - A query-side split NEVER gives blanket permission to flip unrelated passage sentences; it
///   only puts row `s` in scope if row `s` contains a grounded token sharing a slot with a query
///   split atom!
/// - Edge-level conflict discipline: an unrelated falsified edge hitting sentence `s` NEVER vetoes
///   an independently verified path supporting sentence `s`.
/// - When an initially selected row `s` has an UNREBUTTED hard conflict (`has_conflict && !has_verified_target`)
///   and a NEW row is strictly accepted via verified evidence (or `s`'s score drops monotonically
///   below 0.5), `s` is dropped so a wrong non-empty initial choice can be revised!
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn selective_accept_scoped(
    before: &[f64],
    half: &[f64],
    after: &[f64],
    verified_paths: &[VerifiedPath],
    conflict_rows: &BTreeSet<usize>,
    falsified_edges: &BTreeSet<EdgeKey>,
    evidence: &Evidence,
    graph: Option<&Graph>,
) -> (Vec<bool>, usize, usize) {
    let before_bits = bits(before);
    let after_bits = bits(after);
    let mut final_bits = before_bits.clone();
    let mut accepted_flips = 0usize;
    let mut vetoed_flips = 0usize;

    let verified_rows: BTreeSet<usize> = verified_paths
        .iter()
        .filter(|p| {
            !falsified_edges.contains(&(p.root_id, p.via_id, p.via_port_child_id, p.target_id))
        })
        .filter_map(|p| p.target.row)
        .collect();
    let evidence_rows = evidence.rows_touched();
    let q_split_slots = evidence.query_split_slots();
    let query_bound_rows: BTreeSet<usize> = if q_split_slots.is_empty() {
        BTreeSet::new()
    } else if let Some(g) = graph {
        let q_end = g
            .rows
            .first()
            .and_then(|r| r.iter().position(|t| t.text == "？"))
            .unwrap_or(0);
        g.rows
            .iter()
            .enumerate()
            .filter_map(|(r_idx, tokens)| {
                let bound = tokens.len() > q_end + 1
                    && tokens[q_end + 1..].iter().any(|tok| {
                        tok.grounded
                            .iter()
                            .chain(tok.prior.iter())
                            .any(|&(slot, _)| q_split_slots.contains(&slot))
                    });
                bound.then_some(r_idx)
            })
            .collect()
    } else {
        BTreeSet::new()
    };

    let mut newly_verified_on = false;
    for s in 0..before.len() {
        if after_bits[s] == before_bits[s] {
            continue;
        }
        let has_verified_target = verified_rows.contains(&s);
        let has_row_split = evidence_rows.contains(&Some(s));
        let has_query_split_binding = query_bound_rows.contains(&s);
        let has_conflict = conflict_rows.contains(&s);
        let unrebutted_conflict = has_conflict && !has_verified_target;
        let in_scope =
            has_verified_target || has_row_split || has_query_split_binding || has_conflict;

        let flip_ok = if !in_scope {
            false
        } else if after_bits[s] {
            !unrebutted_conflict
                && (has_verified_target || has_row_split || has_query_split_binding)
                && half[s] > before[s] + 1e-9
                && after[s] > before[s] + 1e-9
                && (has_row_split || has_query_split_binding || after[s] >= half[s] - 1e-9)
        } else {
            (has_conflict || has_row_split || has_query_split_binding || has_verified_target)
                && half[s] < before[s] - 1e-9
                && after[s] < before[s] - 1e-9
                && (has_row_split || has_query_split_binding || after[s] <= half[s] + 1e-9)
        };

        if flip_ok {
            final_bits[s] = after_bits[s];
            accepted_flips += 1;
            if after_bits[s] && has_verified_target {
                newly_verified_on = true;
            }
        } else {
            vetoed_flips += 1;
        }
    }

    // If a newly verified sentence was accepted above, also drop any initially selected sentence
    // that carries an unrebutted hard conflict (and received zero verified support), even if the
    // additive extension pass did not decrease its score below 0.5!
    if newly_verified_on {
        for s in 0..before.len() {
            if before_bits[s]
                && final_bits[s]
                && conflict_rows.contains(&s)
                && !verified_rows.contains(&s)
            {
                final_bits[s] = false;
                accepted_flips += 1;
            }
        }
    }

    if before_bits.contains(&true) && !final_bits.contains(&true) {
        let all_unrebutted_conflicted = before_bits
            .iter()
            .enumerate()
            .filter(|(_, &b)| b)
            .all(|(s, _)| conflict_rows.contains(&s) && !verified_rows.contains(&s));
        if !all_unrebutted_conflicted {
            vetoed_flips += accepted_flips;
            accepted_flips = 0;
            final_bits = before_bits;
        }
    }

    (final_bits, accepted_flips, vetoed_flips)
}

/// Strictly geometric 1-hop verification using the pre-built `qk_index` (ZERO full scan,
/// ZERO literal text-equality shortcut `rt.text == tt.text`!).
/// ALWAYS returns the exact physical QK reads executed — even on verification failure!
fn verify_direct_hit(
    hit: &DirectHit,
    graph: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
) -> (Option<EvidenceSource>, usize) {
    let mut qk_reads = 0usize;
    let Some(target_row) = hit.target.row else {
        return (None, qk_reads);
    };
    let root_word = token_word(graph, None, hit.root.at);
    let target_word = token_word(graph, Some(target_row), hit.target.at);
    if dot3(unit3(hit.direction), unit3(hit.target.vector)) < 0.35 {
        return (None, qk_reads);
    }
    let Some(first) = graph.rows.first() else {
        return (None, qk_reads);
    };
    let Some(q_end) = first.iter().position(|t| t.text == "？") else {
        return (None, qk_reads);
    };
    let Some(rt) = first.get(hit.root.at) else {
        return (None, qk_reads);
    };
    let Some(tt) = graph.rows.get(target_row).and_then(|r| r.get(q_end + 1 + hit.target.at)) else {
        return (None, qk_reads);
    };

    // Check ONLY PV# rooms attached to rt or tt (no full scan over opening.qk_rooms!).
    let mut checked = BTreeSet::new();
    for &(slot, _) in rt.grounded.iter().chain(tt.grounded.iter()) {
        if !checked.insert(slot) {
            continue;
        }
        if let Some(&(meta, room)) = qk_index.get(&slot) {
            if meta.label.starts_with("PV#") {
                qk_reads += 1;
                if let (Some(qp), Some(kp)) =
                    (room.query_pos(&root_word), room.key_pos(&target_word))
                {
                    if dot3(qp, kp) <= -0.5 {
                        return (None, qk_reads);
                    }
                }
            }
        }
    }
    // Check the bound slot directly for directed QK agreement.
    if let Some(&(meta, room)) = qk_index.get(&hit.target.slot) {
        if meta.label.starts_with("P#") || meta.label.starts_with("PV#") {
            qk_reads += 1;
            if let (Some(qp), Some(kp)) = (room.query_pos(&root_word), room.key_pos(&target_word)) {
                if dot3(qp, kp) >= 0.45 && norm3(sub3(qp, kp)) <= 1.05 {
                    return (Some(EvidenceSource::DirectedQkRoom), qk_reads);
                }
            }
        }
    }
    // Check shared prior frame or shared grounded room slot (strictly geometric, NO text equality!).
    let shared_prior = rt.prior.iter().any(|&(fa, va)| {
        tt.prior
            .iter()
            .any(|&(fb, vb)| fb == fa && dot3(unit3(va), unit3(vb)) >= 0.55)
    });
    let shared_room = rt.grounded.iter().any(|&(sa, va)| {
        !chunks::is_abstract_slot(sa)
            && tt
                .grounded
                .iter()
                .any(|&(sb, vb)| sb == sa && dot3(unit3(va), unit3(vb)) >= 0.55)
    });
    if shared_prior || shared_room {
        return (Some(EvidenceSource::SharedPriorBinding), qk_reads);
    }
    (None, qk_reads)
}

pub(in super::super) const DEFAULT_MAX_EXPLORE_ROUNDS: usize = 8;
const MAX_CANDIDATES_PER_ROUND: usize = 16;

/// Explicit outcome of `run_exploration_outcome_with_budget` separating natural termination from
/// a compute-budget pause (`TerminationReason::BudgetReached`, B41 / R6) with preserved state.
pub(in super::super) enum ExplorationOutcome {
    Completed {
        accepted_bits: Vec<bool>,
        report: ExplorationReport,
        verified_report: Report,
    },
    Paused {
        partial_bits: Vec<bool>,
        report: ExplorationReport,
        verified_report: Report,
        state: Box<ExplorationState>,
    },
}

impl ExplorationOutcome {
    pub(in super::super) fn into_parts(self) -> (Vec<bool>, ExplorationReport, Report) {
        match self {
            Self::Completed {
                accepted_bits,
                report,
                verified_report,
            } => (accepted_bits, report, verified_report),
            Self::Paused {
                partial_bits,
                report,
                verified_report,
                ..
            } => (partial_bits, report, verified_report),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run_exploration(
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<(Vec<bool>, ExplorationReport, Report)> {
    run_exploration_with_bank(
        loop_ctx,
        reader,
        text,
        q,
        graph,
        opening,
        base_scores,
        q_vec,
        s_vecs,
        before_scores,
        atoms,
        disputed,
        model,
        &model.consolidated,
        audit,
        stats,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(in super::super) fn run_exploration_with_bank(
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    consolidated: &ConsolidatedBank,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<(Vec<bool>, ExplorationReport, Report)> {
    run_exploration_with_policy(
        loop_ctx,
        reader,
        text,
        q,
        graph,
        opening,
        base_scores,
        q_vec,
        s_vecs,
        before_scores,
        atoms,
        disputed,
        model,
        consolidated,
        DEFAULT_MAX_EXPLORE_ROUNDS,
        ExplorationPolicy::exhaustive(),
        audit,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run_exploration_with_policy(
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    consolidated: &ConsolidatedBank,
    max_rounds: usize,
    policy: ExplorationPolicy,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<(Vec<bool>, ExplorationReport, Report)> {
    Ok(run_exploration_outcome_with_policy(
        loop_ctx,
        reader,
        text,
        q,
        graph,
        opening,
        base_scores,
        q_vec,
        s_vecs,
        before_scores,
        atoms,
        disputed,
        model,
        consolidated,
        max_rounds,
        policy,
        audit,
        stats,
    )?
    .into_parts())
}

/// Full resumable exploration state unifying the recursive workbench, edge-level exclusions,
/// working counterfactual vectors, accumulated split evidence, verified paths, higher relations,
/// and exact check counters. Supports budget pause (`BudgetReached`) and bit-exact resumption!
#[derive(Clone, Debug)]
pub(in super::super) struct ExplorationState {
    pub(in super::super) wb: RelationWorkbench,
    pub(in super::super) q_work: ActiveDVec,
    pub(in super::super) ss_work: Vec<ActiveDVec>,
    pub(in super::super) verified_ids: BTreeSet<usize>,
    /// Port-aware edge-level exclusion `(root_id, via_id, via_port_child_id, target_id)`:
    /// falsifying or suspending one bad edge NEVER bans `target_id` from being reached via
    /// another eliminated `via` or another port of the same `ConvergentHigher` node!
    pub(in super::super) falsified_edges: BTreeSet<EdgeKey>,
    pub(in super::super) suspended_edges: BTreeMap<EdgeKey, (usize, String)>,
    pub(in super::super) duplicate_edges: BTreeSet<EdgeKey>,
    /// Blocking `verified_paths` index for each currently active duplicate edge so revoking that
    /// proof releases the exact blocked edge (and its `evaluated_edges` entry) for re-verification!
    pub(in super::super) duplicate_edge_origins: BTreeMap<EdgeKey, usize>,
    pub(in super::super) evaluated_edges: BTreeSet<EdgeKey>,
    /// Edge-level failed 1-hop direct checks `(root_id, relation_id, None, relation_id)`: a failed
    /// strong root NEVER suppresses a weaker valid root on the same `relation_id`!
    pub(in super::super) tried_direct_edges: BTreeSet<EdgeKey>,
    /// Token pairs `(root_at, via_row, via_at)` that already suffered a `PV#`/`P#` `RootVia`
    /// conflict; independent of the chosen `target` and preserved across pause/resume (B57).
    conflicted_hop1_pairs: BTreeSet<(usize, usize, usize)>,
    /// `(root_at, target_row, target_at) -> (refutes_target, conflict_rooms)` for `RootTarget`
    /// conflicts; checked against the proposal's bound slots so alternate slots on the same token
    /// do not re-trigger the same `PV#` conflict (B57/B62).
    conflicted_root_target_pairs: BTreeMap<(usize, usize, usize), (bool, BTreeSet<usize>)>,
    /// `(via_row, via_at, target_row, target_at) -> (via_verified, conflict_rooms)` for
    /// `ViaTarget` conflicts; independent of `root` once `via_verified` holds and checked against
    /// the proposal's bound slots (B57/B62).
    conflicted_via_target_pairs: BTreeMap<(usize, usize, usize, usize), (bool, BTreeSet<usize>)>,
    /// Token pairs `(root_at, via_row, via_at)` whose unverified hop-1 failed without
    /// `weak_direction_alignment`; invalidated per split row or when work reopens (B57/B62).
    failed_hop1_pairs: BTreeSet<(usize, usize, usize)>,
    /// Token pairs `(via_row, via_at, target_row, target_at)` whose hop-2 failed without
    /// `weak_direction_alignment`; invalidated per split row or when work reopens (B57/B62).
    failed_hop2_pairs: BTreeSet<(usize, usize, usize, usize)>,
    /// Token triples `(root_at, via_row, via_at, target_row, target_at) -> via_verified` that
    /// already returned `Insufficient`/`MaterialOnly` without `weak_direction_alignment` (B62).
    /// Blocks cross-slot retries of the identical 3-token triple unless a proposal introduces an
    /// ungrounded `qk_index` room linking a hop or new split evidence arrives on its rows.
    failed_token_triples: BTreeMap<(usize, usize, usize, usize, usize), bool>,
    /// Directed hop-2 token pairs `(via_row, via_at, target_row, target_at)` already evaluated in
    /// prior rounds, used strictly to demote reverse `B -> A` ping-pong behind fresh pairs (B62).
    visited_hop2_pairs: BTreeSet<(usize, usize, usize, usize)>,
    /// Persistent sentence-local split-graph cache across rounds (B60, bit-exact across pause/resume).
    split_cache: SplitCache,
    /// Subgoal gap keys `(needed_row, needed_at, anchor_row, anchor_at, hop1_verified)` already
    /// probed so co-located atoms do not trigger duplicate subgoal probe storms (B60).
    probed_subgoal_keys: BTreeSet<(usize, usize, Option<usize>, usize, bool)>,
    pub(in super::super) conflict_rows: BTreeSet<usize>,
    /// Binding-scoped conflict records `(via_id, via_row, target_row, target_at, target_slot, scope, via_verified)`
    /// so `finalize_exploration` never collapses a secondary-token conflict into whole-row refutation.
    pub(in super::super) conflicted_bindings:
        BTreeSet<(usize, usize, usize, usize, usize, ConflictScope, bool)>,
    pub(in super::super) verified_paths: Vec<VerifiedPath>,
    /// Currently active cross-round deduplication signatures (kept strictly in sync with
    /// `verified_sig_origins` filtered by `is_verified_path_active`).
    pub(in super::super) verified_sigs: Vec<VerifiedSignature>,
    /// Append-only provenance `(verified_path_index, signature)` tying every deduplication
    /// signature to the exact proof that produced it.
    pub(in super::super) verified_sig_origins: Vec<(usize, VerifiedSignature)>,
    pub(in super::super) higher_relations: Vec<HigherRelation>,
    pub(in super::super) higher_candidates_count: usize,
    pub(in super::super) combined_evidence: Evidence,
    pub(in super::super) r1_evidence: Evidence,
    pub(in super::super) all_split_evidence: Evidence,
    pub(in super::super) r1_verified_count: usize,
    pub(in super::super) r1_visited_rows: BTreeSet<usize>,
    pub(in super::super) r1_conflict_rows: BTreeSet<usize>,
    pub(in super::super) consolidated_hits: Vec<ConsolidatedHit>,
    /// Bound directed edges keyed by active `Consolidated` workbench node ID so `finalize_exploration`
    /// emits equivalent feedback messages only while the node remains active (B51).
    pub(in super::super) consolidated_node_edges:
        BTreeMap<usize, Vec<super::consolidate::BoundDerivedEdge>>,
    /// Whether active `Consolidated` nodes created during `start_exploration` were checked against
    /// `opening`'s `PV#`/`P#` QK rooms (B52).
    checked_hits_against_opening: bool,
    pub(in super::super) recall_cursor: RecallCursor,
    recall_bank: ConsolidatedBank,
    initial_atoms: Vec<Atom>,
    recall_chunk_budget: usize,
    pub(in super::super) recall_budget_exhausted: bool,
    pub(in super::super) incomplete_recall_entry_ids: Vec<usize>,
    pub(in super::super) consolidation_recall_checks: usize,
    pub(in super::super) estimated_lower_pairings_bypassed: usize,
    pub(in super::super) rounds: Vec<RoundLog>,
    pub(in super::super) completed_rounds: usize,
    pub(in super::super) first_visited_room: Option<usize>,
    pub(in super::super) first_visited_position: Option<(usize, usize)>,
    pub(in super::super) physical_qk_reads_total: usize,
    pub(in super::super) physical_visits_total: usize,
    pub(in super::super) total_first_checks: usize,
    pub(in super::super) total_relay_checks: usize,
    pub(in super::super) total_verification_checks: usize,
    pub(in super::super) total_verification_forward_checks_upper_bound: usize,
    pub(in super::super) higher_reused_total: usize,
    pub(in super::super) material_only_count: usize,
    pub(in super::super) termination: TerminationReason,
    policy: ExplorationPolicy,
    initial_selected_rows: BTreeSet<usize>,
    seen_verified_target_rows: BTreeSet<usize>,
    stale_new_row_rounds: usize,
    r1_max_phase_a_weight: f64,
    r1_max_relay_gate: f64,
    r1_cf_z2: f64,
}

impl ExplorationState {
    fn unprune_edge(&mut self, (r_id, v_id, _, t_id): EdgeKey) {
        if let Some(vn) = self.wb.nodes.get(v_id) {
            if let Some(vr) = vn.atom.row {
                if let Some(rn) = self.wb.nodes.get(r_id) {
                    self.failed_hop1_pairs.remove(&(rn.atom.at, vr, vn.atom.at));
                    if let Some(tn) = self.wb.nodes.get(t_id) {
                        if let Some(tr) = tn.atom.row {
                            self.failed_token_triples
                                .remove(&(rn.atom.at, vr, vn.atom.at, tr, tn.atom.at));
                        }
                    }
                }
                if let Some(tn) = self.wb.nodes.get(t_id) {
                    if let Some(tr) = tn.atom.row {
                        self.failed_hop2_pairs
                            .remove(&(vr, vn.atom.at, tr, tn.atom.at));
                    }
                }
            }
        }
    }

    fn invalidate_failed_for_split_rows(&mut self, rows: &BTreeSet<Option<usize>>) {
        if rows.is_empty() {
            return;
        }
        let has_q = rows.contains(&None);
        if has_q {
            self.failed_hop1_pairs.clear();
            self.failed_token_triples
                .retain(|&(_, vr, _, tr, _), &mut vv| {
                    vv && !rows.contains(&Some(vr)) && !rows.contains(&Some(tr))
                });
        } else {
            self.failed_hop1_pairs
                .retain(|&(_, vr, _)| !rows.contains(&Some(vr)));
            self.failed_token_triples
                .retain(|&(_, vr, _, tr, _), _| {
                    !rows.contains(&Some(vr)) && !rows.contains(&Some(tr))
                });
        }
        self.failed_hop2_pairs
            .retain(|&(vr, _, tr, _)| !rows.contains(&Some(vr)) && !rows.contains(&Some(tr)));
    }

    #[cfg(test)]
    pub(in super::super) fn pruning_state_eq(&self, other: &Self) -> bool {
        self.conflicted_hop1_pairs == other.conflicted_hop1_pairs
            && self.conflicted_root_target_pairs == other.conflicted_root_target_pairs
            && self.conflicted_via_target_pairs == other.conflicted_via_target_pairs
            && self.failed_hop1_pairs == other.failed_hop1_pairs
            && self.failed_hop2_pairs == other.failed_hop2_pairs
            && self.failed_token_triples == other.failed_token_triples
            && self.probed_subgoal_keys == other.probed_subgoal_keys
            && self.visited_hop2_pairs == other.visited_hop2_pairs
            && self.policy == other.policy
            && self.initial_selected_rows == other.initial_selected_rows
            && self.seen_verified_target_rows == other.seen_verified_target_rows
            && self.stale_new_row_rounds == other.stale_new_row_rounds
            && norm_f64_bits(self.r1_max_phase_a_weight)
                == norm_f64_bits(other.r1_max_phase_a_weight)
            && norm_f64_bits(self.r1_max_relay_gate) == norm_f64_bits(other.r1_max_relay_gate)
            && norm_f64_bits(self.r1_cf_z2) == norm_f64_bits(other.r1_cf_z2)
    }

    fn active_supported_target_rows(&self) -> BTreeSet<usize> {
        let mut rows = BTreeSet::new();
        for vp in &self.verified_paths {
            if !vp.is_direct_hop && self.is_verified_path_active(vp) {
                if let Some(tr) = vp.target.row {
                    rows.insert(tr);
                }
            }
        }
        for n in &self.wb.nodes {
            if n.source == RelationSource::Consolidated
                && n.status == RelationLifecycle::Consolidated
                && self.wb.is_node_currently_active(n.id)
            {
                if let Some(tr) = n.atom.row {
                    rows.insert(tr);
                }
            }
        }
        rows
    }

    fn has_authoritative_conflict_on_row(&self, row: usize, active_paths: &[VerifiedPath]) -> bool {
        self.conflicted_bindings
            .iter()
            .any(|&(via_id, _, t_row, _, _, scope, via_verified)| {
                if t_row != row {
                    return false;
                }
                match scope {
                    ConflictScope::RootTarget => true,
                    ConflictScope::ViaTarget => {
                        self.wb.is_node_currently_active(via_id)
                            && (via_verified
                                || active_paths.iter().any(|p| {
                                    !p.is_direct_hop
                                        && p.via_id == via_id
                                        && p.target_id != via_id
                                }))
                    }
                    ConflictScope::RootVia | ConflictScope::EdgeDirection => false,
                }
            })
    }

    pub(in super::super) fn has_authoritative_conflict_on_bits(&self, bits: &[bool]) -> bool {
        let active = self.active_verified_paths();
        bits.iter()
            .enumerate()
            .any(|(r, &on)| on && self.has_authoritative_conflict_on_row(r, &active))
    }

    fn all_excluded_edges(&self) -> BTreeSet<EdgeKey> {
        let mut excluded = BTreeSet::new();
        excluded.extend(self.falsified_edges.iter().copied());
        excluded.extend(self.suspended_edges.keys().copied());
        excluded.extend(self.duplicate_edges.iter().copied());
        excluded.extend(self.tried_direct_edges.iter().copied());
        excluded
    }

    /// Single authoritative predicate separating historical `verified_paths` from paths currently
    /// eligible to participate in reporting, convergence, conflict support, and final acceptance.
    pub(in super::super) fn is_verified_path_active(&self, vp: &VerifiedPath) -> bool {
        if self.falsified_edges.contains(&(
            vp.root_id,
            vp.via_id,
            vp.via_port_child_id,
            vp.target_id,
        )) {
            return false;
        }
        if !vp.is_direct_hop && !self.wb.is_node_currently_active(vp.via_id) {
            return false;
        }
        if let Some(nid) = vp.workbench_node_id {
            if !self.wb.is_node_currently_active(nid) {
                return false;
            }
            if !vp.is_direct_hop
                && self
                    .wb
                    .nodes
                    .get(nid)
                    .is_some_and(|n| n.status == RelationLifecycle::Falsified)
            {
                return false;
            }
        }
        true
    }

    pub(in super::super) fn active_verified_paths(&self) -> Vec<VerifiedPath> {
        self.verified_paths
            .iter()
            .filter(|vp| self.is_verified_path_active(vp))
            .cloned()
            .collect()
    }

    /// Combine active newly-derived `VerifiedPath`s with equivalent bound branch paths materialized
    /// from currently active `Consolidated` workbench nodes (B51). Revoked consolidated nodes and
    /// falsified edges are excluded immediately; identical bound edges emitted by sibling active
    /// `Consolidated` nodes are materialized once (B61), so revoking one leaves siblings emitting
    /// and revoking all drops it.
    pub(in super::super) fn active_report_paths(
        &self,
        active_paths: &[VerifiedPath],
        dual: &DualDynamicAttn,
        q_vec: &ActiveDVec,
        graph: &Graph,
    ) -> Vec<VerifiedPath> {
        let mut out = active_paths.to_vec();
        let intent = dual.intent(q_vec);
        let mut seen_edge = BTreeSet::new();
        for (&node_id, edges) in &self.consolidated_node_edges {
            let is_active = self.wb.nodes.get(node_id).is_some_and(|n| {
                n.source == RelationSource::Consolidated
                    && n.status == RelationLifecycle::Consolidated
                    && self.wb.is_node_currently_active(node_id)
            });
            if !is_active {
                continue;
            }
            for e in edges {
                if self
                    .falsified_edges
                    .contains(&(e.root_id, e.via_id, None, e.target_id))
                {
                    continue;
                }
                let gate = intent[usize::from(!e.forward)];
                let weight = (e.first * gate * e.relay).max(1e-9);
                if !seen_edge.insert((
                    e.root_id,
                    e.via_id,
                    e.via_channel,
                    norm_vec_bits(e.via_vec),
                    e.target_id,
                    e.forward,
                    norm_vec_bits(e.direction),
                    norm_f64_bits(weight),
                )) {
                    continue;
                }
                let (Some(&root), Some(&via_base), Some(&target)) = (
                    self.initial_atoms.get(e.root_id),
                    self.initial_atoms.get(e.via_id),
                    self.initial_atoms.get(e.target_id),
                ) else {
                    continue;
                };
                let (Some(via_row), Some(target_row)) = (via_base.row, target.row) else {
                    continue;
                };
                let mut via = via_base;
                via.channel = e.via_channel;
                via.vector = e.via_vec;
                out.push(VerifiedPath {
                    round: 0,
                    root_id: e.root_id,
                    via_id: e.via_id,
                    target_id: e.target_id,
                    root,
                    via,
                    target,
                    root_word: token_word(graph, None, root.at),
                    via_word: token_word(graph, Some(via_row), via.at),
                    target_word: token_word(graph, Some(target_row), target.at),
                    direction: e.direction,
                    gate,
                    weight,
                    relation_ids: vec![e.via_id, e.target_id],
                    root_via_evidence: EvidenceSource::VerifiedPremiseChain,
                    via_target_evidence: EvidenceSource::SharedPriorBinding,
                    dir_align: dot3(unit3(e.direction), unit3(target.vector)),
                    atoms_added_on_binding: 0,
                    is_direct_hop: false,
                    workbench_node_id: Some(node_id),
                    via_port_child_id: None,
                });
            }
        }
        out
    }

    pub(in super::super) fn is_higher_relation_active(&self, hr: &HigherRelation) -> bool {
        if hr.status != HigherStatus::Verified {
            return false;
        }
        if let Some(nid) = hr.workbench_node_id {
            if !self.wb.is_node_currently_active(nid) {
                return false;
            }
        }
        hr.branches.iter().all(|b| {
            self.verified_paths
                .get(b.path_index)
                .is_some_and(|vp| self.is_verified_path_active(vp))
        })
    }

    /// Return currently active cross-round deduplication signatures paired with their originating
    /// `verified_paths` indices (revoked proofs NEVER block alternative proofs!).
    pub(in super::super) fn active_verified_sigs(&self) -> (Vec<VerifiedSignature>, Vec<usize>) {
        let mut sigs = Vec::new();
        let mut path_indices = Vec::new();
        for (p_idx, sig) in &self.verified_sig_origins {
            if self
                .verified_paths
                .get(*p_idx)
                .is_some_and(|vp| self.is_verified_path_active(vp))
            {
                sigs.push(sig.clone());
                path_indices.push(*p_idx);
            }
        }
        (sigs, path_indices)
    }

    /// Configure the exploration policy and capture initial unmasked residual scale (`r1_cf_z2`)
    /// plus `before_scores > 0.5` row indices prior to the first `resume_exploration` call.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn configure_policy(
        &mut self,
        policy: ExplorationPolicy,
        dual: &DualDynamicAttn,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
        before_scores: &[f64],
    ) {
        self.policy = policy;
        self.initial_selected_rows = before_scores
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v > 0.5).then_some(i))
            .collect();
        self.seen_verified_target_rows = self.active_supported_target_rows();
        self.stale_new_row_rounds = 0;
        if policy.residual_stop_stale_rounds.is_some() {
            let (_, _, z2, _, c) = dual.forward_passage_counted(base_scores, q_vec, s_vecs);
            self.r1_cf_z2 = z2.iter().map(|x| x.abs()).fold(0.0, f64::max);
            self.total_verification_checks += c.actual();
            self.total_verification_forward_checks_upper_bound += c.theoretical_upper_bound;
        }
    }

    /// Mask all verified / consolidated-covered atoms (retaining `can_compete` atoms and `lex_seq`)
    /// and measure remaining relay drive `max_s |z2_cf[s]|` through the exact learned `DualDynamicAttn`
    /// (preserving both positive and negative centered-ReLU² responses without cross-room inner products).
    fn counterfactual_residual_z2(&mut self, dual: &DualDynamicAttn, base_scores: &[f64]) -> f64 {
        let mut s_cf = vec![ActiveDVec::default(); self.ss_work.len()];
        for (i, sv) in self.ss_work.iter().enumerate() {
            s_cf[i].lex_seq = sv.lex_seq.clone();
            s_cf[i].max_channel = sv.max_channel;
        }
        for n in &self.wb.nodes {
            if n.can_compete {
                if let Some(ri) = n.atom.row {
                    if let Some(dst) = s_cf.get_mut(ri) {
                        dst.push(n.atom.channel, n.atom.vector);
                    }
                }
            }
        }
        let (_, _, z2_cf, _, c_cf) = dual.forward_passage_counted(base_scores, &self.q_work, &s_cf);
        self.total_verification_checks += c_cf.actual();
        self.total_verification_forward_checks_upper_bound += c_cf.theoretical_upper_bound;
        z2_cf.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }

    /// True when recall or an active premise sub-goal still has unfinished scheduled work.
    pub(in super::super) fn has_pending_work(&self) -> bool {
        self.recall_budget_exhausted || self.wb.has_unprobed_pending_subgoal()
    }

    /// Re-open scheduling after external new evidence is injected into an idle exploration state.
    pub(in super::super) fn reactivate_for_new_evidence(&mut self) {
        self.stale_new_row_rounds = 0;
        self.termination = TerminationReason::BudgetReached;
    }

    /// Synchronize cascaded dependent revocations, `verified_ids`, active `verified_sigs`,
    /// `duplicate_edges` blocked by revoked proofs, and `higher_relations`. When any revocation
    /// releases work or invalidates a signature on a naturally stopped state, re-arms
    /// `termination = TerminationReason::BudgetReached` so `resume_exploration` will execute it!
    pub(in super::super) fn sync_revoked_state(&mut self) {
        let prev_verified_ids = self.verified_ids.len();
        let prev_sigs = self.verified_sigs.len();
        let restored = self.wb.sync_active_dependents();
        for &rid in &restored {
            self.verified_ids.remove(&rid);
        }
        self.verified_ids
            .retain(|&id| self.wb.nodes.get(id).is_some_and(|n| !n.can_compete));
        let (active_sigs, _) = self.active_verified_sigs();
        self.verified_sigs = active_sigs;
        let released_dups: Vec<EdgeKey> = self
            .duplicate_edge_origins
            .iter()
            .filter_map(|(&ek, &blocking_idx)| {
                let still_active = self
                    .verified_paths
                    .get(blocking_idx)
                    .is_some_and(|vp| self.is_verified_path_active(vp));
                (!still_active).then_some(ek)
            })
            .collect();
        let released_any_dup = !released_dups.is_empty();
        for ek in released_dups {
            self.duplicate_edge_origins.remove(&ek);
            self.duplicate_edges.remove(&ek);
            self.evaluated_edges.remove(&ek);
        }
        let mut to_revoke = Vec::new();
        for (i, hr) in self.higher_relations.iter().enumerate() {
            if hr.status == HigherStatus::Verified && !self.is_higher_relation_active(hr) {
                to_revoke.push(i);
            }
        }
        let revoked_any_hr = !to_revoke.is_empty();
        for i in to_revoke {
            self.higher_relations[i].status = HigherStatus::Revoked;
        }
        let reopened_work = !restored.is_empty()
            || self.verified_ids.len() != prev_verified_ids
            || self.verified_sigs.len() != prev_sigs
            || released_any_dup
            || revoked_any_hr;
        if reopened_work {
            self.failed_hop1_pairs.clear();
            self.failed_hop2_pairs.clear();
            self.failed_token_triples.clear();
            self.probed_subgoal_keys.clear();
            self.seen_verified_target_rows = self.active_supported_target_rows();
            self.stale_new_row_rounds = 0;
            if self.termination != TerminationReason::BudgetReached {
                self.termination = TerminationReason::BudgetReached;
            }
        }
    }

    /// Authoritative revocation entry point for callers holding an `ExplorationState`.
    ///
    /// Revokes a single active `Consolidated` workbench node, cascades dependent invalidation, and —
    /// when an identical-geometry sibling leaf exists in `initial_atoms` — marks ONLY that exact
    /// `(entry_id, rid_a, rid_b, target_row, target_at_a, target_at_b, geom_sig)` binding for
    /// zero-recheck warm-cache recovery while excluding its revoked cover-set.
    ///
    /// Note: calling `RelationWorkbench::revoke_consolidated_node` directly is workbench-only and
    /// does **not** reopen `recall_cursor` for identical-geometry sibling leaves.
    pub(in super::super) fn revoke_consolidated(&mut self, node_id: usize) -> Vec<usize> {
        let terminal_at = |mut node: &BoundProofNode, fallback: usize| -> usize {
            loop {
                match node {
                    BoundProofNode::Leaf { atom_id, .. } => {
                        return self.initial_atoms.get(*atom_id).map_or(fallback, |a| a.at);
                    }
                    BoundProofNode::Derived { target, .. } => node = target,
                    BoundProofNode::Convergent { branch_a, .. } => node = branch_a,
                }
            }
        };
        let info = self.wb.nodes.get(node_id).and_then(|n| {
            (n.source == RelationSource::Consolidated && self.wb.is_node_currently_active(node_id))
                .then(|| {
                    let entry_id = n.atom.slot.saturating_sub(HIGHER_GROUND_BASE);
                    let covered: BTreeSet<usize> = n.premises.iter().copied().collect();
                    let t_row = n.atom.row.unwrap_or(0);
                    let (root_tuple, at_a, at_b, geom_sig) =
                        if let Some(p) = &n.consolidated_proof {
                            let (ta, tb) = match &p.tree {
                                BoundProofNode::Convergent {
                                    branch_a, branch_b, ..
                                } => (
                                    terminal_at(branch_a, n.atom.at),
                                    terminal_at(branch_b, n.atom.at),
                                ),
                                other => {
                                    let t = terminal_at(other, n.atom.at);
                                    (t, t)
                                }
                            };
                            let rt = if !p.root_tuple.is_empty() {
                                p.root_tuple.clone()
                            } else {
                                vec![p.root_id_a, p.root_id_b]
                            };
                            (
                                rt,
                                ta,
                                tb,
                                Some(bound_proof_geom_sig(&p.tree, &self.initial_atoms)),
                            )
                        } else {
                            let r = n.premise_root_id.unwrap_or(0);
                            (vec![r, r], n.atom.at, n.atom.at, None)
                        };
                    (entry_id, root_tuple, t_row, at_a, at_b, covered, geom_sig)
                })
        });
        let Some((entry_id, root_tuple, t_row, at_a, at_b, covered, geom_sig)) = info else {
            return Vec::new();
        };
        let has_same_geom_sibling = covered.iter().any(|&cid| {
            let Some(a) = self.initial_atoms.get(cid) else {
                return false;
            };
            let av = norm_vec_bits(a.vector);
            self.initial_atoms.iter().enumerate().any(|(j, b)| {
                j != cid
                    && !covered.contains(&j)
                    && b.row == a.row
                    && b.at == a.at
                    && b.channel == a.channel
                    && norm_vec_bits(b.vector) == av
            })
        });
        let restored = self.wb.revoke_consolidated_node(node_id);
        for &rid in &restored {
            self.verified_ids.remove(&rid);
        }
        if has_same_geom_sibling && self.recall_bank.entries.iter().any(|e| e.id == entry_id) {
            self.recall_cursor.revoke_witness(
                entry_id,
                &root_tuple,
                t_row,
                at_a,
                at_b,
                covered,
                geom_sig.as_ref(),
            );
            self.recall_budget_exhausted = true;
            if !self.incomplete_recall_entry_ids.contains(&entry_id) {
                self.incomplete_recall_entry_ids.push(entry_id);
            }
        }
        self.sync_revoked_state();
        if !restored.is_empty() || self.has_pending_work() {
            self.termination = TerminationReason::BudgetReached;
        }
        restored
    }
}

type EdgeEvidenceKey = (usize, usize, bool, usize, [u64; 3]);

pub(in super::super) fn verify_edges_current_evidence(
    edges: &[super::consolidate::BoundDerivedEdge],
    graph: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
    atoms: &[Atom],
    falsified_edges: Option<&BTreeSet<EdgeKey>>,
    cache: Option<&mut BTreeMap<EdgeEvidenceKey, bool>>,
) -> (bool, usize) {
    if edges.is_empty() {
        return (false, 0);
    }
    let mut cache = cache;
    let mut total_reads = 0usize;
    for e in edges {
        if falsified_edges.is_some_and(|fe| fe.contains(&(e.root_id, e.via_id, None, e.target_id)))
        {
            return (false, total_reads);
        }
        let cache_key = (
            e.root_id,
            e.via_id,
            e.via_is_compound,
            e.target_id,
            norm_vec_bits(e.direction),
        );
        if let Some(&cached_ok) = cache.as_ref().and_then(|c| c.get(&cache_key)) {
            if !cached_ok {
                return (false, total_reads);
            }
            continue;
        }
        let (Some(root), Some(via), Some(target)) = (
            atoms.get(e.root_id),
            atoms.get(e.via_id),
            atoms.get(e.target_id),
        ) else {
            return (false, total_reads);
        };
        let (Some(via_row), Some(target_row)) = (via.row, target.row) else {
            return (false, total_reads);
        };
        let via_slot = if e.via_is_compound {
            super::workbench::DERIVED_GROUND_BASE + e.via_id
        } else {
            via.slot
        };
        let (ok, reads) = reread::verify_bound_edge_no_split(
            graph,
            qk_index,
            root.at,
            root.slot,
            via_row,
            via.at,
            via_slot,
            e.via_is_compound,
            target_row,
            target.at,
            target.slot,
            e.direction,
            target.vector,
        );
        total_reads += reads;
        if let Some(c) = cache.as_deref_mut() {
            c.insert(cache_key, ok);
        }
        if !ok {
            return (false, total_reads);
        }
    }
    (true, total_reads)
}

#[allow(clippy::too_many_arguments)]
fn apply_consolidated_hits(
    wb: &mut RelationWorkbench,
    verified_ids: &mut BTreeSet<usize>,
    consolidated_hits: &mut Vec<ConsolidatedHit>,
    consolidated_node_edges: &mut BTreeMap<usize, Vec<super::consolidate::BoundDerivedEdge>>,
    consolidation_recall_checks: &mut usize,
    physical_qk_reads_total: &mut usize,
    estimated_lower_pairings_bypassed: &mut usize,
    raw_hits: Vec<ConsolidatedHit>,
    consolidated: &ConsolidatedBank,
    dual: &DualDynamicAttn,
    graph: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    atoms: &[Atom],
    falsified_edges: Option<&BTreeSet<EdgeKey>>,
) -> Vec<usize> {
    if raw_hits.is_empty() {
        return Vec::new();
    }
    let roots_count = wb.root_nodes().len();
    let before_n = wb.competing_node_ids().len();
    let mut created_ids = Vec::new();
    let mut edge_cache: BTreeMap<EdgeEvidenceKey, bool> = BTreeMap::new();
    for hit in raw_hits {
        let Some(entry) = consolidated.entries.get(hit.consolidated_id) else {
            continue;
        };
        let Some(bound_tree) = hit.bound_proof.clone() else {
            continue;
        };
        let (root_id_a, root_id_b) = (hit.root_ids[0], hit.root_ids[1]);
        let (Some(&root_a), Some(&root_b)) = (atoms.get(root_id_a), atoms.get(root_id_b)) else {
            continue;
        };
        let root_tuple = if !hit.bound_root_tuple.is_empty() {
            hit.bound_root_tuple.clone()
        } else {
            vec![root_id_a, root_id_b]
        };
        let mut root_map = BTreeMap::new();
        root_map.insert(root_id_a, root_a);
        root_map.insert(root_id_b, root_b);
        let mut all_roots_present = true;
        for &rid in &root_tuple {
            if let Some(&r) = atoms.get(rid) {
                root_map.entry(rid).or_insert(r);
            } else {
                all_roots_present = false;
                break;
            }
        }
        if !all_roots_present {
            continue;
        }
        let proof = ConsolidatedNodeProof {
            root_id_a,
            root_a,
            root_id_b,
            root_b,
            bound_roots: root_map.into_iter().collect(),
            root_tuple,
            tree: bound_tree,
        };
        // B47: Evaluate with current-passage `base_scores` and require BOTH positive nomination
        // weight AND positive all-branch causal activation before superseding lower nodes!
        let (premise_weight, causal_activation, computed_axis, w_checks) =
            wb.compute_consolidated_weight(&proof, dual, base_scores, &q_vec.lex_seq);
        *consolidation_recall_checks += w_checks;
        if premise_weight <= 0.0 || causal_activation <= 0.0 {
            continue;
        }
        // B52 / B51: Verify every required bound directed edge against current-passage QK rooms
        // (`PV#` conflicts / `P#` support) and shared bindings BEFORE taking over and retiring
        // competing lower nodes; also fail closed when `derived_edges` is empty so we never mask
        // original paths without equivalent feedback evidence.
        let (ev_ok, qk_reads) = verify_edges_current_evidence(
            &hit.derived_edges,
            graph,
            qk_index,
            atoms,
            falsified_edges,
            Some(&mut edge_cache),
        );
        *physical_qk_reads_total += qk_reads;
        if !ev_ok {
            continue;
        }
        for &rid in &hit.covered_relation_ids {
            verified_ids.insert(rid);
        }
        let common_axis = computed_axis.unwrap_or(hit.common_axis);
        let descent_links: Vec<DescentLink> = hit
            .branch_targets
            .iter()
            .zip(entry.branches.iter())
            .enumerate()
            .map(|(i, (bt, branch))| {
                let (br_id, br_atom) = if i == 0 {
                    (root_id_a, root_a)
                } else {
                    (root_id_b, root_b)
                };
                DescentLink {
                    child_node_id: bt.target_id,
                    local_slot: bt.slot,
                    local_channel: bt.channel,
                    rotation_to_parent: branch.rotation_to_common,
                    local_axis: hit.branch_axes[i],
                    branch_root_id: Some(br_id),
                    branch_root: Some(br_atom),
                }
            })
            .collect();
        let new_id = wb.record_consolidated_hit(
            entry.id,
            hit.proof_tier,
            root_id_a,
            root_a,
            hit.target_row,
            hit.branch_targets[0].at,
            common_axis,
            premise_weight,
            &hit.covered_relation_ids,
            descent_links,
            Some(proof),
        );
        created_ids.push(new_id);
        consolidated_node_edges.insert(new_id, hit.derived_edges.clone());
        consolidated_hits.push(hit);
    }
    let after_n = wb.competing_node_ids().len();
    let removed = before_n.saturating_sub(after_n);
    *estimated_lower_pairings_bypassed +=
        removed * roots_count + removed * before_n.saturating_sub(1);
    created_ids
}

/// Initialize a fresh resumable `ExplorationState` from initial atoms, current-passage
/// `base_scores` (required for B47 causal takeover gating), and read-only consolidated bank.
pub(in super::super) fn start_exploration(
    dual: &DualDynamicAttn,
    graph: &Graph,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    atoms: &[Atom],
    consolidated: &ConsolidatedBank,
) -> ExplorationState {
    start_exploration_with_recall_budget(
        dual,
        graph,
        base_scores,
        q_vec,
        s_vecs,
        atoms,
        consolidated,
        DEFAULT_RECALL_CHECK_BUDGET,
    )
}

/// Initialize a fresh resumable `ExplorationState` with an explicit per-round consolidated recall
/// check budget; any unfinished recall cursor is persisted and resumed automatically inside
/// `resume_exploration`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn start_exploration_with_recall_budget(
    dual: &DualDynamicAttn,
    graph: &Graph,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    atoms: &[Atom],
    consolidated: &ConsolidatedBank,
    recall_chunk_budget: usize,
) -> ExplorationState {
    start_exploration_internal(
        dual,
        graph,
        None,
        base_scores,
        q_vec,
        s_vecs,
        atoms,
        consolidated,
        recall_chunk_budget,
    )
}

#[allow(clippy::too_many_arguments)]
fn start_exploration_internal(
    dual: &DualDynamicAttn,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    atoms: &[Atom],
    consolidated: &ConsolidatedBank,
    recall_chunk_budget: usize,
) -> ExplorationState {
    let mut wb = RelationWorkbench::from_initial_atoms(atoms);
    let q_work = q_vec.clone();
    let ss_work = s_vecs.to_vec();
    let mut verified_ids = BTreeSet::<usize>::new();

    // P3 Read-only consolidated recall with concrete graph entity-binding verification,
    // fully memoized resumable check budget (zero premature leaf truncation), and exact accounting.
    let initial_competing = wb.competing_node_ids();
    let mut recall_cursor = RecallCursor::default();
    let chunk_budget = recall_chunk_budget.max(1);
    let (raw_hits, recall_status) = consolidated.recall_on_passage_with_budget(
        dual,
        graph,
        atoms,
        &initial_competing,
        chunk_budget,
        &mut recall_cursor,
    );
    let qk_index = reread::Detail::index_qk_rooms(opening);
    let mut consolidation_recall_checks = recall_status.checks;
    let mut physical_qk_reads_total = 0usize;
    let mut consolidated_hits = Vec::new();
    let mut consolidated_node_edges = BTreeMap::new();
    let mut estimated_lower_pairings_bypassed = 0usize;
    let _ = apply_consolidated_hits(
        &mut wb,
        &mut verified_ids,
        &mut consolidated_hits,
        &mut consolidated_node_edges,
        &mut consolidation_recall_checks,
        &mut physical_qk_reads_total,
        &mut estimated_lower_pairings_bypassed,
        raw_hits,
        consolidated,
        dual,
        graph,
        &qk_index,
        base_scores,
        q_vec,
        atoms,
        None,
    );

    ExplorationState {
        wb,
        q_work,
        ss_work,
        verified_ids,
        falsified_edges: BTreeSet::new(),
        suspended_edges: BTreeMap::new(),
        duplicate_edges: BTreeSet::new(),
        duplicate_edge_origins: BTreeMap::new(),
        evaluated_edges: BTreeSet::new(),
        tried_direct_edges: BTreeSet::new(),
        conflicted_hop1_pairs: BTreeSet::new(),
        conflicted_root_target_pairs: BTreeMap::new(),
        conflicted_via_target_pairs: BTreeMap::new(),
        failed_hop1_pairs: BTreeSet::new(),
        failed_hop2_pairs: BTreeSet::new(),
        failed_token_triples: BTreeMap::new(),
        visited_hop2_pairs: BTreeSet::new(),
        split_cache: SplitCache::default(),
        probed_subgoal_keys: BTreeSet::new(),
        conflict_rows: BTreeSet::new(),
        conflicted_bindings: BTreeSet::new(),
        verified_paths: Vec::new(),
        verified_sigs: Vec::new(),
        verified_sig_origins: Vec::new(),
        higher_relations: Vec::new(),
        higher_candidates_count: 0,
        combined_evidence: Evidence::default(),
        r1_evidence: Evidence::default(),
        all_split_evidence: Evidence::default(),
        r1_verified_count: 0,
        r1_visited_rows: BTreeSet::new(),
        r1_conflict_rows: BTreeSet::new(),
        consolidated_hits,
        consolidated_node_edges,
        checked_hits_against_opening: opening.is_some(),
        recall_cursor,
        recall_bank: consolidated.clone(),
        initial_atoms: atoms.to_vec(),
        recall_chunk_budget: chunk_budget,
        recall_budget_exhausted: recall_status.budget_exhausted,
        incomplete_recall_entry_ids: recall_status.incomplete_entry_ids,
        consolidation_recall_checks,
        estimated_lower_pairings_bypassed,
        rounds: Vec::new(),
        completed_rounds: 0,
        first_visited_room: None,
        first_visited_position: None,
        physical_qk_reads_total,
        physical_visits_total: 0,
        total_first_checks: 0,
        total_relay_checks: 0,
        total_verification_checks: 0,
        total_verification_forward_checks_upper_bound: 0,
        higher_reused_total: 0,
        material_only_count: 0,
        termination: TerminationReason::BudgetReached,
        policy: ExplorationPolicy::exhaustive(),
        initial_selected_rows: BTreeSet::new(),
        seen_verified_target_rows: BTreeSet::new(),
        stale_new_row_rounds: 0,
        r1_max_phase_a_weight: 0.0,
        r1_max_relay_gate: 0.0,
        r1_cf_z2: 0.0,
    }
}

/// Active premise sub-goal solver (pure geometry & local anchor context, ZERO hardcoded words):
/// When an unprobed `Pending` `PremiseSubGoal` exists, actively generates directed reread probes
/// pairing the verified anchor's sentence/room context with the missing gap row/token, injects
/// newly uncovered `RereadSplit` atoms straight into `RelationWorkbench`, and transitions matching
/// sub-goals to `Woken` so the waiting edge re-enters the matrix and can complete verification!
#[allow(clippy::too_many_arguments)]
fn run_active_subgoal_probes(
    state: &mut ExplorationState,
    round: usize,
    loop_ctx: &Loop,
    reader: &Reader,
    dual: &DualDynamicAttn,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
    stats: &mut reread::Stats,
) -> Result<(Vec<usize>, usize, usize)> {
    let Some(first_row) = graph.rows.first() else {
        return Ok((vec![], 0, 0));
    };
    let Some(q_end) = first_row.iter().position(|t| t.text == "？") else {
        return Ok((vec![], 0, 0));
    };
    let mut pending_indices: Vec<usize> = state
        .wb
        .subgoals
        .iter()
        .enumerate()
        .filter(|(_, sg)| sg.status == SubGoalStatus::Pending && sg.active_probe_attempts == 0)
        .map(|(i, _)| i)
        .collect();
    if pending_indices.is_empty() {
        return Ok((vec![], 0, 0));
    }
    // B60: Prefer `hop1_verified` subgoals (only missing hop-2) before unverified hop-1 gaps.
    pending_indices.sort_by_key(|&i| (!state.wb.subgoals[i].hop1_verified, i));

    let mut probe_cands: Vec<DirectedCandidate> = Vec::new();
    let mut seen_probe = BTreeSet::<(usize, String, usize, usize)>::new();

    for sg_idx in pending_indices {
        let sg = {
            let sg_mut = &mut state.wb.subgoals[sg_idx];
            sg_mut.active_probe_attempts += 1;
            sg_mut.clone()
        };
        let gap_key = (
            sg.needed_row,
            sg.needed_at,
            sg.anchor_row,
            sg.anchor_at,
            sg.hop1_verified,
        );
        if !state.probed_subgoal_keys.insert(gap_key) {
            continue;
        }
        if probe_cands.len() >= MAX_CANDIDATES_PER_ROUND {
            continue;
        }
        state.wb.active_subgoal_probes += 1;

        let (w_root, w_via, _w_port, w_tgt) = sg.waiting_edge;
        let anchor_id = if sg.hop1_verified { w_via } else { w_root };
        let missing_id = if sg.hop1_verified { w_tgt } else { w_via };
        let (Some(root_node), Some(anchor_node), Some(missing_node)) = (
            state.wb.nodes.get(w_root),
            state.wb.nodes.get(anchor_id),
            state.wb.nodes.get(missing_id),
        ) else {
            continue;
        };
        let root_word = token_word(graph, None, root_node.atom.at);
        let missing_word = token_word(graph, Some(sg.needed_row), sg.needed_at);
        if missing_word.is_empty() {
            continue;
        }
        let anchor_tok = match sg.anchor_row {
            None => first_row.get(sg.anchor_at),
            Some(ar) => graph.rows.get(ar).and_then(|r| r.get(q_end + 1 + sg.anchor_at)),
        };

        let mut added_for_sg = 0usize;
        // Source 1: Co-occurring tokens on the verified anchor sentence (pure sentence-local context).
        if let Some(ar) = sg.anchor_row {
            if ar != sg.needed_row {
                if let Some(tokens) = graph.rows.get(ar) {
                    if tokens.len() > q_end + 1 {
                        for (idx, tok) in tokens[q_end + 1..].iter().enumerate() {
                            if idx == sg.anchor_at || tok.text.is_empty() {
                                continue;
                            }
                            if tok.grounded.is_empty() && tok.prior.is_empty() {
                                continue;
                            }
                            let key = (ar, tok.text.clone(), sg.needed_row, sg.needed_at);
                            if !seen_probe.insert(key) {
                                continue;
                            }
                            let (slot, vec) = tok
                                .grounded
                                .first()
                                .copied()
                                .unwrap_or((anchor_node.atom.slot, anchor_node.atom.vector));
                            probe_cands.push(DirectedCandidate {
                                root_at: root_node.atom.at,
                                root_slot: root_node.atom.slot,
                                root_ordinal: root_node.ordinal,
                                root_word: root_word.clone(),
                                via_row: ar,
                                via_at: idx,
                                via_slot: slot,
                                via_ordinal: 0,
                                via_word: tok.text.clone(),
                                via_vector: vec,
                                target_row: sg.needed_row,
                                target_at: sg.needed_at,
                                target_slot: sg.needed_slot,
                                target_ordinal: missing_node.ordinal,
                                target_word: missing_word.clone(),
                                target_vector: missing_node.atom.vector,
                                direction: unit3(missing_node.atom.vector),
                                weight: 0.5,
                                relation_ids: Vec::new(),
                                via_is_verified_premise: sg.hop1_verified,
                            });
                            added_for_sg += 1;
                            if added_for_sg >= 2 || probe_cands.len() >= MAX_CANDIDATES_PER_ROUND {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Source 2: Other workbench nodes sharing a concrete grounded room with the anchor OR
        // (only if no concrete shared-room probe exists) having a sparse frozen M2/M2_bwd block.
        if added_for_sg < 2 && probe_cands.len() < MAX_CANDIDATES_PER_ROUND {
            let mut m2_only_fallback: Vec<DirectedCandidate> = Vec::new();
            for u in &state.wb.nodes {
                let Some(ur) = u.atom.row else { continue };
                if ur == sg.needed_row || u.id == anchor_id || u.id == missing_id {
                    continue;
                }
                let u_word = token_word(graph, Some(ur), u.atom.at);
                if u_word.is_empty() {
                    continue;
                }
                let shares_room = anchor_tok.is_some_and(|at| {
                    graph
                        .rows
                        .get(ur)
                        .and_then(|r| r.get(q_end + 1 + u.atom.at))
                        .is_some_and(|ut| {
                            at.grounded.iter().any(|&(sa, va)| {
                                !chunks::is_abstract_slot(sa)
                                    && ut.grounded.iter().any(|&(sb, vb)| {
                                        sa == sb && dot3(unit3(va), unit3(vb)) >= 0.45
                                    })
                            })
                        })
                });
                let forward = ur < sg.needed_row;
                let has_m2_block = if forward { &dual.m2 } else { &dual.m2_bwd }
                    .contains_key(&(u.atom.channel, missing_node.atom.channel));
                if !shares_room && !has_m2_block {
                    continue;
                }
                let key = (ur, u_word.clone(), sg.needed_row, sg.needed_at);
                if !seen_probe.insert(key) {
                    continue;
                }
                let cand = DirectedCandidate {
                    root_at: root_node.atom.at,
                    root_slot: root_node.atom.slot,
                    root_ordinal: root_node.ordinal,
                    root_word: root_word.clone(),
                    via_row: ur,
                    via_at: u.atom.at,
                    via_slot: u.atom.slot,
                    via_ordinal: u.ordinal,
                    via_word: u_word,
                    via_vector: u.atom.vector,
                    target_row: sg.needed_row,
                    target_at: sg.needed_at,
                    target_slot: sg.needed_slot,
                    target_ordinal: missing_node.ordinal,
                    target_word: missing_word.clone(),
                    target_vector: missing_node.atom.vector,
                    direction: unit3(missing_node.atom.vector),
                    weight: 0.5,
                    relation_ids: Vec::new(),
                    via_is_verified_premise: sg.hop1_verified,
                };
                if shares_room {
                    probe_cands.push(cand);
                    added_for_sg += 1;
                    if added_for_sg >= 2 || probe_cands.len() >= MAX_CANDIDATES_PER_ROUND {
                        break;
                    }
                } else if m2_only_fallback.len() < 2 {
                    m2_only_fallback.push(cand);
                }
            }
            for cand in m2_only_fallback {
                if added_for_sg >= 2 || probe_cands.len() >= MAX_CANDIDATES_PER_ROUND {
                    break;
                }
                probe_cands.push(cand);
                added_for_sg += 1;
            }
        }
    }

    if probe_cands.is_empty() {
        return Ok((vec![], 0, 0));
    }

    let (probe_active_sigs, _) = state.active_verified_sigs();
    let probe_outcome = {
        let prior_ev_ref =
            (!state.all_split_evidence.is_empty()).then_some(&state.all_split_evidence);
        reread::Detail::discover_directed_with_cache(
            reader,
            text,
            q,
            graph,
            opening,
            qk_index,
            &loop_ctx.abstract_bank,
            &probe_cands,
            &probe_active_sigs,
            prior_ev_ref,
            &mut state.split_cache,
            stats,
            None,
        )?
    };
    state.physical_qk_reads_total += probe_outcome.physical_qk_reads;
    state.physical_visits_total += probe_outcome.physical_visits_total;

    let mut new_nodes = Vec::new();
    let mut probe_split_rows = BTreeSet::<Option<usize>>::new();
    for (row, start, end, slot, ordinal, ch, vec) in probe_outcome.evidence.newly_uncovered_atoms() {
        if chunks::is_abstract_slot(slot) {
            continue;
        }
        probe_split_rows.insert(row);
        let at = token_offset_for_byte_start(graph, row, start);
        if let Some(nid) = state
            .wb
            .inject_reread_split_atom(round, row, start, end, at, slot, ordinal, ch, vec)
        {
            new_nodes.push(nid);
            match row {
                None => state.q_work.push(ch, vec),
                Some(r) => {
                    if let Some(sv) = state.ss_work.get_mut(r) {
                        sv.push(ch, vec);
                    }
                }
            }
        }
    }
    let probe_split_before = state.all_split_evidence.len();
    state
        .all_split_evidence
        .merge_from(probe_outcome.evidence.clone());
    if state.all_split_evidence.len() > probe_split_before {
        state.invalidate_failed_for_split_rows(&probe_split_rows);
    }
    state.combined_evidence.merge_from(probe_outcome.evidence);

    let mut woken_count = 0usize;
    if !new_nodes.is_empty() && !state.suspended_edges.is_empty() {
        for woken in state.wb.wake_subgoals_on_new_nodes(round, &new_nodes) {
            if state.suspended_edges.remove(&woken).is_some() {
                state.evaluated_edges.remove(&woken);
                state.unprune_edge(woken);
                woken_count += 1;
            }
        }
    }
    Ok((new_nodes, woken_count, probe_outcome.physical_qk_reads))
}

/// Execute up to `extra_rounds` additional exploration rounds starting from a saved
/// `ExplorationState` (seamless resumption after `BudgetReached`, zero duplicate work!).
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn resume_exploration(
    state: &mut ExplorationState,
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    extra_rounds: usize,
    stats: &mut reread::Stats,
) -> Result<()> {
    if extra_rounds == 0 {
        return Ok(());
    }
    state.sync_revoked_state();
    let early_stopped = matches!(
        state.termination,
        TerminationReason::VerifiedAnswerReady | TerminationReason::LowResidualStopped
    );
    if (early_stopped && !state.recall_budget_exhausted)
        || (state.termination != TerminationReason::BudgetReached && !state.has_pending_work())
    {
        return Ok(());
    }
    state.termination = TerminationReason::BudgetReached;
    let dual = loop_ctx.dual.as_ref().ok_or("need dynamic attention")?;
    let qk_index = reread::Detail::index_qk_rooms(opening);

    // B52: If `start_exploration` was called without `opening`, re-verify any active recalled
    // `Consolidated` shortcuts against `opening`'s `PV#`/`P#` rooms before nomination so conflicts
    // release lower nodes to run normal directed reread instead of taking over blindly.
    if !state.checked_hits_against_opening && opening.is_some() {
        let active_cons_ids: Vec<usize> = state
            .wb
            .nodes
            .iter()
            .filter_map(|n| {
                (n.source == RelationSource::Consolidated
                    && n.status == RelationLifecycle::Consolidated
                    && state.wb.is_node_currently_active(n.id))
                .then_some(n.id)
            })
            .collect();
        let mut recheck_cache: BTreeMap<EdgeEvidenceKey, bool> = BTreeMap::new();
        for cid in active_cons_ids {
            let edges = state
                .consolidated_node_edges
                .get(&cid)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let (ok, reads) = verify_edges_current_evidence(
                edges,
                graph,
                &qk_index,
                &state.initial_atoms,
                Some(&state.falsified_edges),
                Some(&mut recheck_cache),
            );
            state.physical_qk_reads_total += reads;
            if !ok {
                let _ = state.revoke_consolidated(cid);
            }
        }
        state.checked_hits_against_opening = true;
    }

    let start_round = state.completed_rounds + 1;
    let end_round = state.completed_rounds + extra_rounds;

    for round in start_round..=end_round {
        // Resume any unfinished budgeted consolidated recall BEFORE matrix nomination so newly
        // discovered shortcuts enter THIS round's workbench without dropping the saved cursor!
        if state.recall_budget_exhausted && !state.recall_bank.entries.is_empty() {
            let recall_eligible: BTreeSet<usize> = (0..state.initial_atoms.len())
                .filter(|&i| state.initial_atoms[i].row.is_some())
                .collect();
            let (more_hits, more_status) = state.recall_bank.recall_on_passage_with_budget(
                dual,
                graph,
                &state.initial_atoms,
                &recall_eligible,
                state.recall_chunk_budget.max(1),
                &mut state.recall_cursor,
            );
            state.consolidation_recall_checks += more_status.checks;
            state.recall_budget_exhausted = more_status.budget_exhausted;
            state.incomplete_recall_entry_ids = more_status.incomplete_entry_ids;
            if !more_hits.is_empty() {
                let bank_ref = &state.recall_bank;
                let atoms_ref = &state.initial_atoms;
                let q_ref = &state.q_work;
                let created = apply_consolidated_hits(
                    &mut state.wb,
                    &mut state.verified_ids,
                    &mut state.consolidated_hits,
                    &mut state.consolidated_node_edges,
                    &mut state.consolidation_recall_checks,
                    &mut state.physical_qk_reads_total,
                    &mut state.estimated_lower_pairings_bypassed,
                    more_hits,
                    bank_ref,
                    dual,
                    graph,
                    &qk_index,
                    base_scores,
                    q_ref,
                    atoms_ref,
                    Some(&state.falsified_edges),
                );
                for cid in created {
                    if let Some(n) = state.wb.nodes.get_mut(cid) {
                        n.born_round = round;
                    }
                }
            }
        }

        // Priority #4: If any unprobed `Pending` `PremiseSubGoal` exists from a prior round,
        // run active sub-goal probing BEFORE matrix nomination so uncovered bridges wake waiting
        // edges and newly uncovered `RereadSplit` atoms enter THIS round's matrix immediately!
        let (probe_new_nodes, probe_wakeups, probe_qk_reads) = if state.wb.has_unprobed_pending_subgoal() {
            run_active_subgoal_probes(
                state, round, loop_ctx, reader, dual, text, q, graph, opening, &qk_index, stats,
            )?
        } else {
            (Vec::new(), 0, 0)
        };
        let probe_added_any = !probe_new_nodes.is_empty();

        let competing_now = state.wb.competing_node_ids();
        if competing_now.is_empty() {
            if state.recall_budget_exhausted {
                state.completed_rounds = round;
                continue;
            }
            state.termination = TerminationReason::PoolExhausted;
            break;
        }
        state.completed_rounds = round;
        let excluded_verified = state.verified_ids.len();
        let excluded_falsified_edges = state.falsified_edges.len();
        let excluded_suspended_edges = state.suspended_edges.len();
        let excluded_edges = state.all_excluded_edges();

        let prev_conflict_rows = state.conflict_rows.clone();
        let rp = propose_from_workbench(dual, &state.q_work, &state.wb, &excluded_edges);
        state.total_first_checks += rp.first_checks;
        state.total_relay_checks += rp.relay_checks;
        state.higher_reused_total += rp.higher_reused;
        if state.policy.salience_gate && !rp.proposals.is_empty() {
            if state.r1_max_phase_a_weight == 0.0 {
                let max_a = rp
                    .proposals
                    .iter()
                    .filter(|p| !p.via_is_verified_premise)
                    .map(IndexedProposal::weight)
                    .fold(0.0, f64::max);
                state.r1_max_phase_a_weight = if max_a > 0.0 {
                    max_a
                } else {
                    rp.proposals
                        .iter()
                        .map(IndexedProposal::weight)
                        .fold(0.0, f64::max)
                };
            }
            if state.r1_max_relay_gate == 0.0 {
                state.r1_max_relay_gate = rp
                    .proposals
                    .iter()
                    .map(|p| p.relay * p.gate)
                    .fold(0.0, f64::max);
            }
        }

        let q_end_opt = graph.rows.first().and_then(|r| r.iter().position(|t| t.text == "？"));
        let token_at = |row: Option<usize>, at: usize| -> Option<&Token> {
            let q_end = q_end_opt?;
            match row {
                None => graph.rows.first().and_then(|r| r.get(..q_end)?.get(at)),
                Some(ri) => graph.rows.get(ri).and_then(|r| r.get(q_end + 1 + at)),
            }
        };
        let extra_could_aid_hop = |a_row: Option<usize>,
                                   a_at: usize,
                                   a_slot: usize,
                                   b_row: Option<usize>,
                                   b_at: usize,
                                   b_slot: usize,
                                   ex_row: Option<usize>,
                                   ex_at: usize,
                                   ex_slot: usize|
         -> bool {
            let (Some(ta), Some(tb), Some(te)) = (
                token_at(a_row, a_at),
                token_at(b_row, b_at),
                token_at(ex_row, ex_at),
            ) else {
                return false;
            };
            if te.text != ta.text
                && te.text != tb.text
                && (ta.text.chars().count() >= 2 || tb.text.chars().count() >= 2)
                && te
                    .text
                    .chars()
                    .any(|c| ta.text.contains(c) || tb.text.contains(c))
            {
                return true;
            }
            let in_ab = |s: usize| {
                ta.grounded.iter().any(|&(g, _)| g == s)
                    || tb.grounded.iter().any(|&(g, _)| g == s)
            };
            let room_links_ab = |s: usize| {
                !in_ab(s)
                    && qk_index.get(&s).is_some_and(|&(_, room)| {
                        room.query_pos(&ta.text).is_some() && room.key_pos(&tb.text).is_some()
                    })
            };
            room_links_ab(a_slot)
                || room_links_ab(b_slot)
                || room_links_ab(ex_slot)
                || te.grounded.iter().any(|&(s, _)| room_links_ab(s))
        };
        let bound_slots_hit_any = |p: &IndexedProposal, rooms: &BTreeSet<usize>| -> bool {
            rooms.contains(&p.root.slot)
                || rooms.contains(&p.via.slot)
                || rooms.contains(&p.target.slot)
                || token_at(None, p.root.at)
                    .is_some_and(|t| t.grounded.iter().any(|&(s, _)| rooms.contains(&s)))
                || token_at(p.via.row, p.via.at)
                    .is_some_and(|t| t.grounded.iter().any(|&(s, _)| rooms.contains(&s)))
                || token_at(p.target.row, p.target.at)
                    .is_some_and(|t| t.grounded.iter().any(|&(s, _)| rooms.contains(&s)))
        };
        let has_ungrounded_qk_link = |p: &IndexedProposal, via_row: usize, target_row: usize| -> bool {
            let (Some(tr), Some(tv), Some(tt)) = (
                token_at(None, p.root.at),
                token_at(Some(via_row), p.via.at),
                token_at(Some(target_row), p.target.at),
            ) else {
                return false;
            };
            let is_grounded = |s: usize| {
                tr.grounded.iter().any(|&(g, _)| g == s)
                    || tv.grounded.iter().any(|&(g, _)| g == s)
                    || tt.grounded.iter().any(|&(g, _)| g == s)
            };
            [p.root.slot, p.via.slot, p.target.slot]
                .into_iter()
                .any(|s| {
                    !is_grounded(s)
                        && qk_index.get(&s).is_some_and(|&(_, room)| {
                            (room.query_pos(&tr.text).is_some() && room.key_pos(&tv.text).is_some())
                                || (room.query_pos(&tv.text).is_some()
                                    && room.key_pos(&tt.text).is_some())
                        })
                })
        };
        let node_ord = |st: &ExplorationState, id: usize| -> usize {
            st.wb.nodes.get(id).map_or(0, |n| n.ordinal)
        };
        let build_verified_sets = |st: &ExplorationState| {
            let mut triples = BTreeSet::<(usize, usize, usize, usize, usize)>::new();
            let mut ord_ch =
                BTreeSet::<(usize, usize, usize, usize, usize, usize, usize, usize, usize)>::new();
            for vp in st.active_verified_paths() {
                if vp.is_direct_hop {
                    continue;
                }
                if let (Some(vr), Some(tr)) = (vp.via.row, vp.target.row) {
                    triples.insert((vp.root.at, vr, vp.via.at, tr, vp.target.at));
                    ord_ch.insert((
                        vp.root_id,
                        node_ord(st, vp.root_id),
                        vr,
                        vp.via.at,
                        node_ord(st, vp.via_id),
                        tr,
                        vp.target.at,
                        node_ord(st, vp.target_id),
                        vp.target.channel,
                    ));
                }
            }
            (triples, ord_ch)
        };
        let (verified_triples, verified_ord_ch) = build_verified_sets(state);
        let is_pruned =
            |p: &IndexedProposal,
             st: &ExplorationState,
             ver_ord_ch: &BTreeSet<(usize, usize, usize, usize, usize, usize, usize, usize, usize)>|
             -> bool {
                let (Some(via_row), Some(target_row)) = (p.via.row, p.target.row) else {
                    return false;
                };
                if let Some((_, rooms)) =
                    st.conflicted_root_target_pairs
                        .get(&(p.root.at, target_row, p.target.at))
                {
                    if bound_slots_hit_any(p, rooms) {
                        return true;
                    }
                }
                let via_verified = p.via_is_verified_premise || st.wb.is_verified_premise(p.via_id);
                if let Some((recorded_verified, rooms)) = st.conflicted_via_target_pairs.get(&(
                    via_row,
                    p.via.at,
                    target_row,
                    p.target.at,
                )) {
                    if (!via_verified || *recorded_verified) && bound_slots_hit_any(p, rooms) {
                        return true;
                    }
                }
                if !p.uses_higher
                    && p.via.slot < DERIVED_GROUND_BASE
                    && ver_ord_ch.contains(&(
                        p.root_id,
                        node_ord(st, p.root_id),
                        via_row,
                        p.via.at,
                        node_ord(st, p.via_id),
                        target_row,
                        p.target.at,
                        node_ord(st, p.target_id),
                        p.target.channel,
                    ))
                {
                    return true;
                }
                if !via_verified {
                    let h1 = (p.root.at, via_row, p.via.at);
                    if st.conflicted_hop1_pairs.contains(&h1) {
                        return true;
                    }
                    if st.failed_hop1_pairs.contains(&h1)
                        && !extra_could_aid_hop(
                            None,
                            p.root.at,
                            p.root.slot,
                            Some(via_row),
                            p.via.at,
                            p.via.slot,
                            Some(target_row),
                            p.target.at,
                            p.target.slot,
                        )
                    {
                        return true;
                    }
                }
                let h2 = (via_row, p.via.at, target_row, p.target.at);
                if st.failed_hop2_pairs.contains(&h2)
                    && !extra_could_aid_hop(
                        Some(via_row),
                        p.via.at,
                        p.via.slot,
                        Some(target_row),
                        p.target.at,
                        p.target.slot,
                        None,
                        p.root.at,
                        p.root.slot,
                    )
                {
                    return true;
                }
                if let Some(&recorded_verified) = st.failed_token_triples.get(&(
                    p.root.at,
                    via_row,
                    p.via.at,
                    target_row,
                    p.target.at,
                )) {
                    if (!via_verified || recorded_verified)
                        && !has_ungrounded_qk_link(p, via_row, target_row)
                    {
                        return true;
                    }
                }
                false
            };

        let mut pruned_conflict_bindings = Vec::new();
        let active_proposals: Vec<&IndexedProposal> = rp
            .proposals
            .iter()
            .filter(|p| {
                if state
                    .evaluated_edges
                    .contains(&(p.root_id, p.via_id, p.via_port_child_id, p.target_id))
                {
                    return false;
                }
                if let (Some(via_row), Some(target_row)) = (p.via.row, p.target.row) {
                    if let Some(&(refutes, ref rooms)) = state
                        .conflicted_root_target_pairs
                        .get(&(p.root.at, target_row, p.target.at))
                    {
                        if bound_slots_hit_any(p, rooms) {
                            if refutes
                                && dot3(unit3(p.direction), unit3(p.target.vector)) > -0.25
                            {
                                pruned_conflict_bindings.push((
                                    p.via_id,
                                    via_row,
                                    target_row,
                                    p.target.at,
                                    p.target.slot,
                                    ConflictScope::RootTarget,
                                    true,
                                ));
                            }
                            return false;
                        }
                    }
                    let via_verified =
                        p.via_is_verified_premise || state.wb.is_verified_premise(p.via_id);
                    if let Some(&(rec_v, ref rooms)) = state.conflicted_via_target_pairs.get(&(
                        via_row,
                        p.via.at,
                        target_row,
                        p.target.at,
                    )) {
                        if (!via_verified || rec_v) && bound_slots_hit_any(p, rooms) {
                            if via_verified
                                && rec_v
                                && !state
                                    .conflicted_hop1_pairs
                                    .contains(&(p.root.at, via_row, p.via.at))
                                && dot3(unit3(p.direction), unit3(p.target.vector)) > -0.25
                            {
                                pruned_conflict_bindings.push((
                                    p.via_id,
                                    via_row,
                                    target_row,
                                    p.target.at,
                                    p.target.slot,
                                    ConflictScope::ViaTarget,
                                    true,
                                ));
                            }
                            return false;
                        }
                    }
                }
                !is_pruned(p, state, &verified_ord_ch)
            })
            .collect();
        state.conflicted_bindings.extend(pruned_conflict_bindings);
        let woken_edges = state.wb.woken_subgoal_edges();
        let mut salience_dropped = 0usize;
        let active_proposals: Vec<&IndexedProposal> = if state.policy.salience_gate
            && !state.active_supported_target_rows().is_empty()
        {
            let w_floor = SALIENCE_WEIGHT_RATIO * state.r1_max_phase_a_weight;
            let rg_floor = SALIENCE_RELAY_RATIO * state.r1_max_relay_gate;
            let before_len = active_proposals.len();
            let kept: Vec<&IndexedProposal> = active_proposals
                .into_iter()
                .filter(|p| {
                    if woken_edges
                        .contains(&(p.root_id, p.via_id, p.via_port_child_id, p.target_id))
                    {
                        return true;
                    }
                    if p.via_is_verified_premise {
                        state.r1_max_relay_gate <= 0.0 || p.relay * p.gate >= rg_floor
                    } else {
                        state.r1_max_phase_a_weight <= 0.0 || p.weight() >= w_floor
                    }
                })
                .collect();
            salience_dropped = before_len - kept.len();
            kept
        } else {
            active_proposals
        };
        let mut direct_verified_this_round = 0usize;
        let mut direct_failed_this_round = 0usize;
        let mut round_direct_qk_reads = 0usize;
        // B55: Never compare 1-hop `hit.first` directly against 2-hop `first * gate * relay` or
        // abort a whole round after verifying a single 1-hop hit. Evaluate 1-hop `direct_hits`
        // (batched up to `MAX_CANDIDATES_PER_ROUND`) only when no active 2-hop proposals remain.
        if active_proposals.is_empty() && salience_dropped == 0 {
            for hit in &rp.direct_hits {
                let direct_key: EdgeKey = (hit.root_id, hit.relation_id, None, hit.relation_id);
                let hop1_conflicted = hit
                    .target
                    .row
                    .is_some_and(|r| state.conflicted_hop1_pairs.contains(&(hit.root.at, r, hit.target.at)));
                if state.verified_ids.contains(&hit.relation_id)
                    || state.tried_direct_edges.contains(&direct_key)
                    || hop1_conflicted
                {
                    continue;
                }
                let (ev_opt, qk_reads) = verify_direct_hit(hit, graph, &qk_index);
                round_direct_qk_reads += qk_reads;
                state.physical_qk_reads_total += qk_reads;
                if let Some(ev_src) = ev_opt {
                    let t_row = hit.target.row.unwrap();
                    state.wb.mark_verified_direct(
                        hit.relation_id,
                        hit.root_id,
                        hit.root,
                        hit.first,
                        hit.direction,
                    );
                    let vp = VerifiedPath {
                        round,
                        root_id: hit.root_id,
                        via_id: hit.relation_id,
                        target_id: hit.relation_id,
                        root: hit.root,
                        via: hit.target,
                        target: hit.target,
                        root_word: token_word(graph, None, hit.root.at),
                        via_word: token_word(graph, Some(t_row), hit.target.at),
                        target_word: token_word(graph, Some(t_row), hit.target.at),
                        direction: hit.direction,
                        gate: 1.0,
                        weight: hit.first,
                        relation_ids: vec![hit.relation_id],
                        root_via_evidence: ev_src,
                        via_target_evidence: ev_src,
                        dir_align: dot3(unit3(hit.direction), unit3(hit.target.vector)),
                        atoms_added_on_binding: 0,
                        is_direct_hop: true,
                        workbench_node_id: Some(hit.relation_id),
                        via_port_child_id: None,
                    };
                    state.verified_ids.insert(hit.relation_id);
                    state.verified_paths.push(vp);
                    for woken in state.wb.wake_subgoals_on_new_nodes(round, &[hit.relation_id]) {
                        state.suspended_edges.remove(&woken);
                        state.evaluated_edges.remove(&woken);
                        state.unprune_edge(woken);
                    }
                    if round == 1 {
                        state.r1_verified_count = state.verified_paths.len();
                        state.r1_visited_rows.insert(t_row);
                    }
                    direct_verified_this_round += 1;
                    if direct_verified_this_round >= MAX_CANDIDATES_PER_ROUND {
                        break;
                    }
                } else {
                    state.tried_direct_edges.insert(direct_key);
                    direct_failed_this_round += 1;
                }
            }
            if direct_verified_this_round > 0 {
                state.rounds.push(RoundLog {
                    round,
                    entered_relation_ids: rp.entered_relation_ids.clone(),
                    excluded_verified,
                    excluded_falsified_edges,
                    excluded_suspended_edges,
                    first_checks: rp.first_checks,
                    relay_checks: rp.relay_checks,
                    proposed: rp.proposals.len() + direct_verified_this_round,
                    evaluated: direct_verified_this_round,
                    verified_added: direct_verified_this_round,
                    material_only: 0,
                    conflicts: 0,
                    duplicates: 0,
                    insufficient: 0,
                    higher_reused: rp.higher_reused,
                    physical_qk_reads: round_direct_qk_reads + probe_qk_reads,
                    visits: vec![],
                });
                continue;
            }
        }

        if rp.proposals.is_empty() {
            state.rounds.push(RoundLog {
                round,
                entered_relation_ids: rp.entered_relation_ids,
                excluded_verified,
                excluded_falsified_edges,
                excluded_suspended_edges,
                first_checks: rp.first_checks,
                relay_checks: rp.relay_checks,
                proposed: 0,
                evaluated: 0,
                verified_added: 0,
                material_only: 0,
                conflicts: 0,
                duplicates: 0,
                insufficient: 0,
                higher_reused: rp.higher_reused,
                physical_qk_reads: round_direct_qk_reads + probe_qk_reads,
                visits: vec![],
            });
            // If a failed direct-hit root just freed a weaker valid direct-hit root, continue!
            if direct_failed_this_round > 0 {
                let next_excl = state.all_excluded_edges();
                let peek = propose_from_workbench(dual, &state.q_work, &state.wb, &next_excl);
                state.total_first_checks += peek.first_checks;
                state.total_relay_checks += peek.relay_checks;
                if !peek.direct_hits.is_empty() || !peek.proposals.is_empty() {
                    continue;
                }
            }
            if state.recall_budget_exhausted {
                continue;
            }
            state.termination = if !state.suspended_edges.is_empty() && state.falsified_edges.is_empty() {
                if state
                    .suspended_edges
                    .values()
                    .all(|(_, reason)| reason.starts_with("material_only:"))
                {
                    TerminationReason::MaterialUnverifiedOnly
                } else {
                    TerminationReason::InsufficientEvidence
                }
            } else if !state.falsified_edges.is_empty() && state.suspended_edges.is_empty() {
                TerminationReason::AllFalsified
            } else {
                TerminationReason::ZeroSignal
            };
            break;
        }

        // B62: Prioritize strictly the exact edges woken by new evidence (NOT whole `Pending`
        // rows), then prefer fresh (not-yet-verified) token triples and non-reverse (`B -> A`)
        // pairs before falling back to matrix weight.
        let mut prioritized: Vec<&IndexedProposal> = active_proposals;
        prioritized.sort_by(|a, b| {
            let rank = |p: &IndexedProposal| -> (bool, bool, bool) {
                let is_woken = woken_edges
                    .contains(&(p.root_id, p.via_id, p.via_port_child_id, p.target_id));
                let is_fresh_triple = match (p.via.row, p.target.row) {
                    (Some(vr), Some(tr)) => {
                        !verified_triples.contains(&(p.root.at, vr, p.via.at, tr, p.target.at))
                    }
                    _ => true,
                };
                let is_not_reverse = match (p.via.row, p.target.row) {
                    (Some(vr), Some(tr)) => !state
                        .visited_hop2_pairs
                        .contains(&(tr, p.target.at, vr, p.via.at)),
                    _ => true,
                };
                (is_woken, is_fresh_triple, is_not_reverse)
            };
            rank(b)
                .cmp(&rank(a))
                .then_with(|| b.weight().total_cmp(&a.weight()))
        });

        // B57: Two-pass selection gives each distinct unverified `(root.at, via.row, via.at)` at
        // most one slot first so one failing hop-1 cannot monopolize the round across N targets,
        // while still filling remaining slots (and allowing full fan-out for verified premises).
        let mut selected_props = Vec::new();
        let mut deferred_props = Vec::new();
        let mut seen_msg = BTreeSet::new();
        let mut seen_unverified_hop1 = BTreeSet::new();
        let mut seen_token_triple = BTreeSet::new();
        let mut seen_hop2_this_round = BTreeSet::new();
        for p in prioritized {
            let root_ord = state.wb.nodes.get(p.root_id).map_or(0, |n| n.ordinal);
            let via_ord = state.wb.nodes.get(p.via_id).map_or(0, |n| n.ordinal);
            let target_ord = state.wb.nodes.get(p.target_id).map_or(0, |n| n.ordinal);
            let origin = |a: Atom, ord: usize| {
                (a.row, a.at, a.slot, ord, a.channel, a.vector.map(f64::to_bits))
            };
            if seen_msg.insert((
                origin(p.root, root_ord),
                origin(p.via, via_ord),
                p.via_port_child_id,
                p.target.row,
                p.target.at,
                p.target.slot,
                target_ord,
                p.target.channel,
                p.target_id,
            )) {
                let via_verified =
                    p.via_is_verified_premise || state.wb.is_verified_premise(p.via_id);
                let unique_h1 = via_verified
                    || p.via
                        .row
                        .is_none_or(|vr| seen_unverified_hop1.insert((p.root.at, vr, p.via.at)));
                let unique_triple = seen_token_triple.insert((
                    p.root.at,
                    p.via.row,
                    p.via.at,
                    p.target.row,
                    p.target.at,
                ));
                let not_same_round_reverse = match (p.via.row, p.target.row) {
                    (Some(vr), Some(tr)) => {
                        !seen_hop2_this_round.contains(&(tr, p.target.at, vr, p.via.at))
                    }
                    _ => true,
                };
                if unique_h1 && unique_triple && not_same_round_reverse {
                    if let (Some(vr), Some(tr)) = (p.via.row, p.target.row) {
                        seen_hop2_this_round.insert((vr, p.via.at, tr, p.target.at));
                    }
                    selected_props.push(p.clone());
                    if selected_props.len() >= MAX_CANDIDATES_PER_ROUND {
                        break;
                    }
                } else if deferred_props.len() < MAX_CANDIDATES_PER_ROUND {
                    deferred_props.push(p.clone());
                }
            }
        }
        if selected_props.len() < MAX_CANDIDATES_PER_ROUND {
            let need = MAX_CANDIDATES_PER_ROUND - selected_props.len();
            selected_props.extend(deferred_props.into_iter().take(need));
        }

        if selected_props.is_empty() {
            state.rounds.push(RoundLog {
                round,
                entered_relation_ids: rp.entered_relation_ids,
                excluded_verified,
                excluded_falsified_edges,
                excluded_suspended_edges,
                first_checks: rp.first_checks,
                relay_checks: rp.relay_checks,
                proposed: rp.proposals.len(),
                evaluated: 0,
                verified_added: 0,
                material_only: 0,
                conflicts: 0,
                duplicates: 0,
                insufficient: 0,
                higher_reused: rp.higher_reused,
                physical_qk_reads: round_direct_qk_reads + probe_qk_reads,
                visits: vec![],
            });
            if direct_failed_this_round > 0 {
                let next_excl = state.all_excluded_edges();
                let peek = propose_from_workbench(dual, &state.q_work, &state.wb, &next_excl);
                state.total_first_checks += peek.first_checks;
                state.total_relay_checks += peek.relay_checks;
                let has_unseen_direct = peek.direct_hits.iter().any(|h| {
                    !state.verified_ids.contains(&h.relation_id)
                        && !state.tried_direct_edges.contains(&(
                            h.root_id,
                            h.relation_id,
                            None,
                            h.relation_id,
                        ))
                        && h.target.row.is_none_or(|r| {
                            !state
                                .conflicted_hop1_pairs
                                .contains(&(h.root.at, r, h.target.at))
                        })
                });
                if has_unseen_direct {
                    continue;
                }
            }
            if state.recall_budget_exhausted {
                continue;
            }
            state.termination = if salience_dropped > 0 {
                TerminationReason::LowResidualStopped
            } else if !state.suspended_edges.is_empty() && state.falsified_edges.is_empty() {
                if state
                    .suspended_edges
                    .values()
                    .all(|(_, reason)| reason.starts_with("material_only:"))
                {
                    TerminationReason::MaterialUnverifiedOnly
                } else {
                    TerminationReason::InsufficientEvidence
                }
            } else {
                TerminationReason::FixedPointNoProgress
            };
            break;
        }

        for p in &selected_props {
            state
                .evaluated_edges
                .insert((p.root_id, p.via_id, p.via_port_child_id, p.target_id));
            if let (Some(vr), Some(tr)) = (p.via.row, p.target.row) {
                state
                    .visited_hop2_pairs
                    .insert((vr, p.via.at, tr, p.target.at));
            }
        }

        let candidates: Vec<DirectedCandidate> = selected_props
            .iter()
            .map(|p| {
                let via_row = p.via.row.unwrap();
                let target_row = p.target.row.unwrap();
                let mut rel_ids = Vec::new();
                if p.via_id < state.wb.nodes.len() && state.wb.nodes[p.via_id].can_compete {
                    rel_ids.push(p.via_id);
                }
                if p.target_id < state.wb.nodes.len() && state.wb.nodes[p.target_id].can_compete {
                    rel_ids.push(p.target_id);
                }
                DirectedCandidate {
                    root_at: p.root.at,
                    root_slot: p.root.slot,
                    root_ordinal: state.wb.nodes.get(p.root_id).map_or(0, |n| n.ordinal),
                    root_word: token_word(graph, None, p.root.at),
                    via_row,
                    via_at: p.via.at,
                    via_slot: p.via.slot,
                    via_ordinal: state.wb.nodes.get(p.via_id).map_or(0, |n| n.ordinal),
                    via_word: token_word(graph, Some(via_row), p.via.at),
                    via_vector: p.via.vector,
                    target_row,
                    target_at: p.target.at,
                    target_slot: p.target.slot,
                    target_ordinal: state.wb.nodes.get(p.target_id).map_or(0, |n| n.ordinal),
                    target_word: token_word(graph, Some(target_row), p.target.at),
                    target_vector: p.target.vector,
                    direction: p.direction,
                    weight: p.weight(),
                    relation_ids: rel_ids,
                    via_is_verified_premise: p.via_is_verified_premise
                        || state.wb.is_verified_premise(p.via_id),
                }
            })
            .collect();

        let (active_sigs, active_sig_path_indices) = state.active_verified_sigs();
        let outcome = {
            let prior_ev_ref =
                (!state.all_split_evidence.is_empty()).then_some(&state.all_split_evidence);
            reread::Detail::discover_directed_with_cache(
                reader,
                text,
                q,
                graph,
                opening,
                &qk_index,
                &loop_ctx.abstract_bank,
                &candidates,
                &active_sigs,
                prior_ev_ref,
                &mut state.split_cache,
                stats,
                None,
            )?
        };

        if state.first_visited_room.is_none() {
            state.first_visited_room = outcome.first_visited_room;
            state.first_visited_position = outcome.first_visited_position;
        }
        state.physical_qk_reads_total += outcome.physical_qk_reads;
        state.physical_visits_total += outcome.physical_visits_total;
        if round == 1 {
            for v in &outcome.visits {
                state.r1_visited_rows.insert(v.visited_row);
            }
        }

        // Priority #1: Inject newly uncovered RereadSplit 3D atoms straight into `RelationWorkbench`
        // AND into local working vectors `(q_work, ss_work)`.
        let mut round_new_nodes: Vec<usize> = probe_new_nodes;
        let mut outcome_split_node_ids: Vec<usize> = Vec::new();
        let mut outcome_split_rows = BTreeSet::<Option<usize>>::new();
        for (row, start, end, slot, ordinal, ch, vec) in outcome.evidence.newly_uncovered_atoms() {
            if chunks::is_abstract_slot(slot) {
                continue;
            }
            outcome_split_rows.insert(row);
            let at = token_offset_for_byte_start(graph, row, start);
            if let Some(nid) = state
                .wb
                .inject_reread_split_atom(round, row, start, end, at, slot, ordinal, ch, vec)
            {
                round_new_nodes.push(nid);
                outcome_split_node_ids.push(nid);
                match row {
                    None => state.q_work.push(ch, vec),
                    Some(r) => {
                        if let Some(sv) = state.ss_work.get_mut(r) {
                            sv.push(ch, vec);
                        }
                    }
                }
            }
        }

        let atoms_before_merge = state.combined_evidence.len();
        let all_split_before = state.all_split_evidence.len();
        state.all_split_evidence.merge_from(outcome.evidence.clone());
        let split_evidence_grew = state.all_split_evidence.len() > all_split_before;
        if round == 1 {
            state.r1_evidence.merge_from(outcome.evidence);
        } else {
            state.combined_evidence.merge_from(outcome.evidence);
        }
        let round_atoms_added = if round == 1 {
            state.r1_evidence.len()
        } else {
            state.combined_evidence.len() - atoms_before_merge
        };

        let mut verified_added = 0usize;
        let mut material_only = 0usize;
        let mut conflicts = 0usize;
        let mut duplicates = 0usize;
        let mut insufficient = 0usize;
        let mut newly_verified_indices = Vec::new();

        // Two-pass batch writeback so within-batch ordering (`Z` before `W` vs `W` before `Z`)
        // can NEVER leak a `Verified` derivation from a parent revoked in the same batch!
        // Pass 1: apply `Conflict` (including genuine premise revocation), `MaterialOnly`,
        // `Duplicate`, and `Insufficient`.
        for (visit, (prop, cand)) in outcome
            .visits
            .iter()
            .zip(selected_props.iter().zip(&candidates))
        {
            let edge_key: EdgeKey = (prop.root_id, prop.via_id, prop.via_port_child_id, prop.target_id);
            match &visit.verdict {
                Verdict::Verified { .. } => continue,
                Verdict::MaterialOnly { missing_link, .. } => {
                    material_only += 1;
                    state.material_only_count += 1;
                    state.wb.mark_material_only(prop.target_id);
                    // B38: Register a wakeable PremiseSubGoal & suspend `edge_key` instead of
                    // leaving it stranded permanently in `evaluated_edges` without a wake path!
                    let hop1_verified = missing_link == "missing_via_target_binding"
                        || missing_link == "weak_direction_alignment";
                    let (needed_row, needed_slot, needed_at, anchor_row, anchor_slot, anchor_at) =
                        if hop1_verified {
                            (
                                cand.target_row,
                                cand.target_slot,
                                cand.target_at,
                                Some(cand.via_row),
                                cand.via_slot,
                                cand.via_at,
                            )
                        } else {
                            (
                                cand.via_row,
                                cand.via_slot,
                                cand.via_at,
                                None,
                                cand.root_slot,
                                cand.root_at,
                            )
                        };
                    if missing_link != "weak_direction_alignment" {
                        state.wb.register_subgoal(
                            round,
                            edge_key,
                            needed_row,
                            needed_slot,
                            needed_at,
                            anchor_row,
                            anchor_slot,
                            anchor_at,
                            hop1_verified,
                        );
                        if visit.added_atoms > 0 && selected_props.len() == 1 {
                            state
                                .wb
                                .seed_subgoal_tried_triggers(edge_key, &outcome_split_node_ids);
                        }
                    }
                    state.suspended_edges.insert(
                        edge_key,
                        (needed_row, format!("material_only:{missing_link}")),
                    );
                    let affects_h1 = outcome_split_rows.contains(&None)
                        || outcome_split_rows.contains(&Some(cand.via_row));
                    let affects_h2 = outcome_split_rows.contains(&Some(cand.via_row))
                        || outcome_split_rows.contains(&Some(cand.target_row));
                    if !affects_h1
                        && (missing_link == "missing_root_via_binding"
                            || missing_link == "split_unlinked_to_binding")
                    {
                        state
                            .failed_hop1_pairs
                            .insert((cand.root_at, cand.via_row, cand.via_at));
                    }
                    if !affects_h2
                        && (missing_link == "missing_via_target_binding"
                            || missing_link == "split_unlinked_to_binding")
                    {
                        state.failed_hop2_pairs.insert((
                            cand.via_row,
                            cand.via_at,
                            cand.target_row,
                            cand.target_at,
                        ));
                    }
                    if !affects_h1 && !affects_h2 && missing_link != "weak_direction_alignment" {
                        let entry = state
                            .failed_token_triples
                            .entry((
                                cand.root_at,
                                cand.via_row,
                                cand.via_at,
                                cand.target_row,
                                cand.target_at,
                            ))
                            .or_insert(false);
                        *entry |= hop1_verified || cand.via_is_verified_premise;
                    }
                }
                Verdict::Conflict {
                    room,
                    scope,
                    refutes_target,
                    via_verified,
                    ..
                } => {
                    conflicts += 1;
                    // Retain the exact conflict binding `(via, target_row, target_at, target_slot,
                    // scope, via_verified)` rather than collapsing immediately to a whole row!
                    // Only `RootTarget` or `ViaTarget` from an already-verified `via` populates
                    // `state.conflict_rows` eagerly; `finalize_exploration` re-verifies binding
                    // coverage against actual initial-support atoms before revoking any row.
                    if *refutes_target {
                        state.conflicted_bindings.insert((
                            prop.via_id,
                            cand.via_row,
                            cand.target_row,
                            cand.target_at,
                            cand.target_slot,
                            *scope,
                            *via_verified,
                        ));
                        if *scope == ConflictScope::RootTarget || *via_verified {
                            state.conflict_rows.insert(cand.target_row);
                        }
                    }
                    state.falsified_edges.insert(edge_key);
                    match scope {
                        ConflictScope::RootVia => {
                            state.wb.mark_edge_falsified(prop.via_id);
                            state
                                .conflicted_hop1_pairs
                                .insert((cand.root_at, cand.via_row, cand.via_at));
                        }
                        ConflictScope::RootTarget => {
                            state.wb.mark_edge_falsified(prop.target_id);
                            let entry = state
                                .conflicted_root_target_pairs
                                .entry((cand.root_at, cand.target_row, cand.target_at))
                                .or_insert_with(|| (false, BTreeSet::new()));
                            entry.0 |= *refutes_target;
                            entry.1.insert(*room);
                        }
                        ConflictScope::ViaTarget => {
                            state.wb.mark_edge_falsified(prop.target_id);
                            let entry = state
                                .conflicted_via_target_pairs
                                .entry((
                                    cand.via_row,
                                    cand.via_at,
                                    cand.target_row,
                                    cand.target_at,
                                ))
                                .or_insert_with(|| (false, BTreeSet::new()));
                            entry.0 |= *via_verified;
                            entry.1.insert(*room);
                        }
                        ConflictScope::EdgeDirection => {
                            state.wb.mark_edge_falsified(prop.target_id)
                        }
                    }
                    // A downstream `RootTarget` or `ViaTarget` conflict falsifies ONLY the edge
                    // `via -> target`, NEVER an intact consolidated premise `via` itself!
                    // Revoke a `Consolidated` `via` ONLY when `RootVia` directly contradicts it or
                    // re-running `verify_recursive_descent(via)` shows its own proof failed.
                    if state.wb.nodes.get(prop.via_id).is_some_and(|n| {
                        n.source == RelationSource::Consolidated
                            && state.wb.is_node_currently_active(prop.via_id)
                    }) {
                        let split_ev_ref = (!state.all_split_evidence.is_empty())
                            .then_some(&state.all_split_evidence);
                        let descent_trace = state.wb.verify_recursive_descent(
                            prop.via_id,
                            dual,
                            graph,
                            split_ev_ref,
                        );
                        state.total_verification_checks += descent_trace.reverification_checks;
                        if matches!(scope, ConflictScope::RootVia) || !descent_trace.verified {
                            let _ = state.revoke_consolidated(prop.via_id);
                        }
                    }
                }
                Verdict::Duplicate { verified_index } => {
                    duplicates += 1;
                    state.duplicate_edges.insert(edge_key);
                    if let Some(&blocking_idx) = active_sig_path_indices.get(*verified_index) {
                        state.duplicate_edge_origins.insert(edge_key, blocking_idx);
                    }
                }
                Verdict::Insufficient {
                    hop1_verified,
                    missing_premise,
                } => {
                    insufficient += 1;
                    state.wb.mark_edge_suspended(prop.target_id);
                    let (needed_row, needed_slot, needed_at, anchor_row, anchor_slot, anchor_at) =
                        if *hop1_verified {
                            (
                                cand.target_row,
                                cand.target_slot,
                                cand.target_at,
                                Some(cand.via_row),
                                cand.via_slot,
                                cand.via_at,
                            )
                        } else {
                            (
                                cand.via_row,
                                cand.via_slot,
                                cand.via_at,
                                None,
                                cand.root_slot,
                                cand.root_at,
                            )
                        };
                    if !missing_premise.starts_with("weak_direction_alignment:") {
                        state.wb.register_subgoal(
                            round,
                            edge_key,
                            needed_row,
                            needed_slot,
                            needed_at,
                            anchor_row,
                            anchor_slot,
                            anchor_at,
                            *hop1_verified,
                        );
                    }
                    state
                        .suspended_edges
                        .insert(edge_key, (needed_row, missing_premise.clone()));
                    let affects_h1 = outcome_split_rows.contains(&None)
                        || outcome_split_rows.contains(&Some(cand.via_row));
                    let affects_h2 = outcome_split_rows.contains(&Some(cand.via_row))
                        || outcome_split_rows.contains(&Some(cand.target_row));
                    if !affects_h1
                        && (missing_premise.starts_with("missing_root_via:")
                            || missing_premise.starts_with("missing_both_hops:"))
                    {
                        state
                            .failed_hop1_pairs
                            .insert((cand.root_at, cand.via_row, cand.via_at));
                    }
                    if !affects_h2
                        && (missing_premise.starts_with("missing_via_target:")
                            || missing_premise.starts_with("missing_both_hops:"))
                    {
                        state.failed_hop2_pairs.insert((
                            cand.via_row,
                            cand.via_at,
                            cand.target_row,
                            cand.target_at,
                        ));
                    }
                    if !affects_h1
                        && !affects_h2
                        && !missing_premise.starts_with("weak_direction_alignment:")
                    {
                        let entry = state
                            .failed_token_triples
                            .entry((
                                cand.root_at,
                                cand.via_row,
                                cand.via_at,
                                cand.target_row,
                                cand.target_at,
                            ))
                            .or_insert(false);
                        *entry |= *hop1_verified || cand.via_is_verified_premise;
                    }
                }
            }
        }

        if split_evidence_grew {
            state.invalidate_failed_for_split_rows(&outcome_split_rows);
        }
        // Pass 2: write back `Verdict::Verified` ONLY when `prop.via_id` is still currently active
        // (and `edge_key` was not falsified) after all conflicts/revocations in Pass 1!
        for (visit, (prop, cand)) in outcome
            .visits
            .iter()
            .zip(selected_props.iter().zip(&candidates))
        {
            let Verdict::Verified {
                root_via_evidence,
                via_target_evidence,
                atoms_added_on_binding,
                ..
            } = &visit.verdict
            else {
                continue;
            };
            let edge_key: EdgeKey = (prop.root_id, prop.via_id, prop.via_port_child_id, prop.target_id);
            if state.falsified_edges.contains(&edge_key)
                || !state.wb.is_node_currently_active(prop.via_id)
            {
                continue;
            }
            let forward = prop.via.row < prop.target.row;
            let derived_node_id = state.wb.record_verified_derivation(
                round,
                prop.root_id,
                prop.root,
                prop.via_id,
                prop.via_port_index,
                prop.via_port_child_id,
                prop.via,
                prop.target_id,
                prop.target,
                forward,
                prop.direction,
                prop.weight(),
                format!(
                    "{}(S{}@{})->{}(S{}@{})",
                    cand.via_word,
                    cand.via_row + 1,
                    cand.via_at,
                    cand.target_word,
                    cand.target_row + 1,
                    cand.target_at
                ),
            );
            if state
                .wb
                .promote_via_premise(prop.via_id, prop.root_id, prop.root, prop.first)
            {
                round_new_nodes.push(prop.via_id);
            }
            // ONLY NOW (after actual verification passes!) mark any waiting sub-goal Satisfied!
            state
                .wb
                .mark_subgoal_satisfied(round, edge_key, derived_node_id);
            round_new_nodes.push(derived_node_id);
            let vp = VerifiedPath {
                round,
                root_id: prop.root_id,
                via_id: prop.via_id,
                target_id: prop.target_id,
                root: prop.root,
                via: prop.via,
                target: prop.target,
                root_word: cand.root_word.clone(),
                via_word: cand.via_word.clone(),
                target_word: cand.target_word.clone(),
                direction: prop.direction,
                gate: prop.gate,
                weight: prop.weight(),
                relation_ids: cand.relation_ids.clone(),
                root_via_evidence: *root_via_evidence,
                via_target_evidence: *via_target_evidence,
                dir_align: visit.dir_align,
                atoms_added_on_binding: *atoms_added_on_binding,
                is_direct_hop: false,
                workbench_node_id: Some(derived_node_id),
                via_port_child_id: prop.via_port_child_id,
            };
            let idx = state.verified_paths.len();
            let sig = VerifiedSignature {
                root_at: cand.root_at,
                root_ordinal: cand.root_ordinal,
                via_row: cand.via_row,
                via_at: cand.via_at,
                via_slot: cand.via_slot,
                via_ordinal: cand.via_ordinal,
                target_row: cand.target_row,
                target_at: cand.target_at,
                target_slot: cand.target_slot,
                target_ordinal: cand.target_ordinal,
            };
            state.verified_sig_origins.push((idx, sig.clone()));
            state.verified_sigs.push(sig);
            for &rid in &cand.relation_ids {
                state.verified_ids.insert(rid);
            }
            state.verified_paths.push(vp);
            newly_verified_indices.push(idx);
            verified_added += 1;
        }
        state.sync_revoked_state();
        round_new_nodes.retain(|&nid| state.wb.is_node_currently_active(nid));
        newly_verified_indices.retain(|&idx| {
            state
                .verified_paths
                .get(idx)
                .is_some_and(|vp| state.is_verified_path_active(vp))
        });

        // Priority #4: Wake up Pending sub-goals whose gap matches newly arrived nodes
        // (transitions Pending -> Woken, NEVER falsely marks Satisfied!).
        let mut round_wakeups = probe_wakeups;
        if !round_new_nodes.is_empty() && !state.suspended_edges.is_empty() {
            for woken in state.wb.wake_subgoals_on_new_nodes(round, &round_new_nodes) {
                if state.suspended_edges.remove(&woken).is_some() {
                    state.evaluated_edges.remove(&woken);
                    state.unprune_edge(woken);
                    round_wakeups += 1;
                }
            }
        }
        if round == 1 {
            state.r1_verified_count = state.active_verified_paths().len();
            state.r1_conflict_rows = state.conflict_rows.clone();
        }

        // P1 + P2: Unified DAG topological replay ablation + non-tautological SO(3) +
        // real role-swap rejection + pre-acceptance chained recursive descent re-verification!
        let mut higher_verified_this_round = 0usize;
        let mut round_verif_qk_reads = 0usize;
        for &new_idx in &newly_verified_indices {
            let new_p = state.verified_paths[new_idx].clone();
            if !state.is_verified_path_active(&new_p) {
                continue;
            }
            for old_idx in 0..new_idx {
                let old_p = state.verified_paths[old_idx].clone();
                if !state.is_verified_path_active(&old_p) {
                    continue;
                }
                let already_grouped = state.higher_relations.iter().any(|h| {
                    h.branches.iter().any(|b| b.path_index == old_idx)
                        && h.branches.iter().any(|b| b.path_index == new_idx)
                });
                if already_grouped {
                    continue;
                }
                if let Some((mut hr, v_checks, v_qk_reads, v_fwd_upper)) =
                    verify_convergent_higher_with_wb(
                    state.higher_relations.len(),
                    round,
                    old_idx,
                    &old_p,
                    new_idx,
                    &new_p,
                    dual,
                    base_scores,
                    &state.q_work,
                    &state.ss_work,
                    graph,
                    &qk_index,
                    Some(&state.wb),
                    (!state.all_split_evidence.is_empty()).then_some(&state.all_split_evidence),
                ) {
                    state.total_verification_checks += v_checks;
                    state.total_verification_forward_checks_upper_bound += v_fwd_upper;
                    round_verif_qk_reads += v_qk_reads;
                    state.physical_qk_reads_total += v_qk_reads;
                    state.higher_candidates_count += 1;
                    let verified_now = hr.status == HigherStatus::Verified;
                    if verified_now {
                        if let (Some(node_a), Some(node_b)) =
                            (old_p.workbench_node_id, new_p.workbench_node_id)
                        {
                            let h_node_id = state.wb.record_convergent_higher(
                                round,
                                hr.id,
                                old_p.root_id,
                                old_p.root,
                                new_p.root_id,
                                new_p.root,
                                node_a,
                                node_b,
                                hr.shared_target_row,
                                old_p.target.at,
                                hr.common_axis,
                                hr.branches[0].rotation_to_common,
                                hr.branches[1].rotation_to_common,
                                hr.branches[0].direction,
                                hr.branches[1].direction,
                                old_p.weight.max(new_p.weight),
                            );
                            hr.workbench_node_id = Some(h_node_id);
                        }
                        higher_verified_this_round += 1;
                    }
                    state.higher_relations.push(hr);
                    if verified_now {
                        break;
                    }
                }
            }
        }

        state.rounds.push(RoundLog {
            round,
            entered_relation_ids: rp.entered_relation_ids,
            excluded_verified,
            excluded_falsified_edges,
            excluded_suspended_edges,
            first_checks: rp.first_checks,
            relay_checks: rp.relay_checks,
            proposed: rp.proposals.len(),
            evaluated: candidates.len(),
            verified_added,
            material_only,
            conflicts,
            duplicates,
            insufficient,
            higher_reused: rp.higher_reused,
            physical_qk_reads: outcome.physical_qk_reads
                + round_direct_qk_reads
                + round_verif_qk_reads
                + probe_qk_reads,
            visits: outcome.visits,
        });

        // Natural termination check: NEVER stop prematurely if:
        // - new verified nodes, split atoms, higher relations, or wakeups occurred;
        // - an unprobed `Pending` `PremiseSubGoal` is awaiting active solving; OR
        // - excluding a falsified/duplicate/failed edge just unshadowed a weaker valid candidate!
        if verified_added == 0
            && round_atoms_added == 0
            && round_new_nodes.is_empty()
            && higher_verified_this_round == 0
            && round_wakeups == 0
        {
            // B63: Include `insufficient` and `material_only` in the post-round peek so
            // exhausting a round of 16 weak/unverified candidates without creating a new pending
            // subgoal never drops remaining unselected proposals or unshadowed weaker roots.
            // Also fall through to the §0.2 early-stop check below instead of blindly skipping it
            // via `continue` on zero-progress rounds (in `exhaustive` mode it still continues).
            let mut keep_exploring =
                state.wb.has_unprobed_pending_subgoal() || state.recall_budget_exhausted;
            if !keep_exploring
                && (conflicts > 0
                    || duplicates > 0
                    || direct_failed_this_round > 0
                    || insufficient > 0
                    || material_only > 0)
            {
                let next_excl = state.all_excluded_edges();
                let peek = propose_from_workbench(dual, &state.q_work, &state.wb, &next_excl);
                state.total_first_checks += peek.first_checks;
                state.total_relay_checks += peek.relay_checks;
                let (_, post_ver_ord_ch) = build_verified_sets(state);
                let has_unseen_prop = peek.proposals.iter().any(|p| {
                    !state.evaluated_edges.contains(&(
                        p.root_id,
                        p.via_id,
                        p.via_port_child_id,
                        p.target_id,
                    )) && !is_pruned(p, state, &post_ver_ord_ch)
                });
                let has_unseen_direct = peek.direct_hits.iter().any(|h| {
                    !state.verified_ids.contains(&h.relation_id)
                        && !state.tried_direct_edges.contains(&(
                            h.root_id,
                            h.relation_id,
                            None,
                            h.relation_id,
                        ))
                        && h.target.row.is_none_or(|r| {
                            !state
                                .conflicted_hop1_pairs
                                .contains(&(h.root.at, r, h.target.at))
                        })
                });
                if has_unseen_prop || has_unseen_direct {
                    keep_exploring = true;
                }
            }
            if !keep_exploring {
                state.termination = if conflicts > 0
                    && duplicates == 0
                    && insufficient == 0
                    && material_only == 0
                {
                    TerminationReason::AllFalsified
                } else if duplicates > 0
                    && conflicts == 0
                    && insufficient == 0
                    && material_only == 0
                {
                    TerminationReason::RedundantOnly
                } else if material_only > 0 && conflicts == 0 && insufficient == 0 {
                    TerminationReason::MaterialUnverifiedOnly
                } else if insufficient > 0 || !state.suspended_edges.is_empty() {
                    if insufficient == 0
                        && !state.suspended_edges.is_empty()
                        && state
                            .suspended_edges
                            .values()
                            .all(|(_, reason)| reason.starts_with("material_only:"))
                    {
                        TerminationReason::MaterialUnverifiedOnly
                    } else {
                        TerminationReason::InsufficientEvidence
                    }
                } else {
                    TerminationReason::FixedPointNoProgress
                };
                break;
            }
        }

        // Track newly covered verified/consolidated target rows so advancing multi-hop chains
        // (`stale_new_row_rounds == 0`) are never interrupted by early stopping.
        let supported_rows = state.active_supported_target_rows();
        let new_target_row = supported_rows
            .iter()
            .any(|r| !state.seen_verified_target_rows.contains(r));
        state.seen_verified_target_rows.extend(supported_rows.iter().copied());
        if new_target_row {
            state.stale_new_row_rounds = 0;
        } else {
            state.stale_new_row_rounds += 1;
        }

        // Check `!recall_budget_exhausted` (NOT `!has_unprobed_pending_subgoal()`): active subgoal
        // probes run at the start of the NEXT round, so any `insufficient` distractor edge just
        // added in THIS round is still unprobed at round-end and would otherwise block early stop
        // on 97% of stalled traces; `!probe_added_any && round_atoms_added == 0 && round_wakeups == 0`
        // already ensures we never stop on a round where probing uncovered new evidence.
        if !state.recall_budget_exhausted
            && !probe_added_any
            && round_wakeups == 0
            && round_atoms_added == 0
            && !supported_rows.is_empty()
        {
            if state.policy.answer_early_stop
                && state.stale_new_row_rounds >= 1
                && !state.initial_selected_rows.is_empty()
                && state
                    .initial_selected_rows
                    .iter()
                    .all(|r| supported_rows.contains(r))
            {
                let active_now = state.active_verified_paths();
                let init_conflicted = state.initial_selected_rows.iter().any(|&r| {
                    (!prev_conflict_rows.contains(&r) && state.conflict_rows.contains(&r))
                        || state.has_authoritative_conflict_on_row(r, &active_now)
                });
                if !init_conflicted {
                    state.termination = TerminationReason::VerifiedAnswerReady;
                    break;
                }
            }
            if let Some(min_stale) = state.policy.residual_stop_stale_rounds {
                if state.stale_new_row_rounds >= min_stale
                    && higher_verified_this_round == 0
                    && conflicts == 0
                    && state.r1_cf_z2 > LOW_RESIDUAL_Z2_ABS
                {
                    let cf_z2 = state.counterfactual_residual_z2(dual, base_scores);
                    if cf_z2 <= LOW_RESIDUAL_Z2_RATIO * state.r1_cf_z2
                        || cf_z2 <= LOW_RESIDUAL_Z2_ABS
                    {
                        state.termination = TerminationReason::LowResidualStopped;
                        break;
                    }
                }
            }
        }
    }

    if state.termination == TerminationReason::BudgetReached
        && state.wb.competing_node_ids().is_empty()
        && !state.recall_budget_exhausted
    {
        state.termination = TerminationReason::PoolExhausted;
    }
    Ok(())
}

/// Pure read-only finalizer producing `(accepted_bits, ExplorationReport, Report)` from any
/// `ExplorationState` (can be called mid-run at `BudgetReached` without mutating `state`!).
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn finalize_exploration(
    state: &ExplorationState,
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<(Vec<bool>, ExplorationReport, Report)> {
    let dual = loop_ctx.dual.as_ref().ok_or("need dynamic attention")?;

    let has_dispute = disputed.contains(&true);
    let mut full_ev = Evidence::default();
    full_ev.merge_from(state.r1_evidence.clone());
    full_ev.merge_from(state.combined_evidence.clone());

    if has_dispute {
        let mut visited_rows = state.r1_visited_rows.clone();
        for r in &state.rounds {
            for v in &r.visits {
                visited_rows.insert(v.visited_row);
            }
        }
        let missing_disputed: Vec<bool> = disputed
            .iter()
            .enumerate()
            .map(|(i, &d)| d && !visited_rows.contains(&i))
            .collect();
        if missing_disputed.contains(&true) {
            let extra = reread::Detail::discover(
                reader,
                text,
                q,
                graph,
                &loop_ctx.abstract_bank,
                &missing_disputed,
                stats,
                None,
            )?;
            full_ev.merge_from(extra);
        }
    }

    let eval_view = |paths_rep: &Report, ev: &Evidence, strength: f64| -> Result<Vec<f64>> {
        let has_mistakes = loop_ctx
            .detail
            .as_ref()
            .and_then(|d| d.relations.as_ref())
            .is_some_and(|m| !m.mistakes.is_empty());
        if paths_rep.proposals.is_empty() && ev.is_empty() && !has_mistakes {
            return Ok(before_scores.to_vec());
        }
        let (mut q_ext, mut ss_ext) = ev.extend(q_vec, s_vecs);
        let active_model = if !paths_rep.proposals.is_empty() {
            if let Some(joint) = &model.joint {
                let mut tmp = Report {
                    proposals: paths_rep
                        .proposals
                        .iter()
                        .map(|p| Proposal {
                            root: p.root,
                            via: p.via,
                            target: p.target,
                            first: p.first,
                            relay: p.relay,
                            gate: p.gate,
                            direction: p.direction,
                        })
                        .collect(),
                    messages: paths_rep.messages.clone(),
                    strength,
                    ..Report::default()
                };
                bind_review(&mut q_ext, &mut ss_ext, &mut tmp);
                joint
            } else {
                let (q2, ss2) = extend(q_vec, s_vecs, paths_rep, strength);
                q_ext = q2;
                ss_ext = ss2;
                &model.ports
            }
        } else if let Some(det) = loop_ctx.detail.as_ref().and_then(|d| d.relations.as_ref()) {
            det
        } else {
            &model.ports
        };
        let scores = active_model.forward_passage(base_scores, &q_ext, &ss_ext).3;
        if !scores.iter().all(|s| s.is_finite()) {
            return Err("non-finite directed exploration score".into());
        }
        if audit {
            let folded = active_model.predict_passage_folded(base_scores, &q_ext, &ss_ext);
            if folded != bits(&scores) {
                return Err("directed exploration folded/dense disagreement".into());
            }
        }
        Ok(scores)
    };

    let before_bits = bits(before_scores);
    // Filter historical `state.verified_paths` and `state.higher_relations` through the single
    // active-proof predicate so revoked derivations (including direct `wb.revoke_consolidated_node`
    // calls prior to finalization) NEVER enter reporting, conflict authority, scoring, or acceptance!
    let active_paths = state.active_verified_paths();
    let active_higher_relations: Vec<HigherRelation> = state
        .higher_relations
        .iter()
        .cloned()
        .map(|mut hr| {
            if hr.status == HigherStatus::Verified && !state.is_higher_relation_active(&hr) {
                hr.status = HigherStatus::Revoked;
            }
            hr
        })
        .collect();
    let mut conflict_check_extra = 0usize;
    let mut conflict_check_upper_extra = 0usize;
    let mut effective_conflict_rows = BTreeSet::<usize>::new();
    if !state.conflicted_bindings.is_empty() {
        let (_, _, _, init_y2, c_init) = dual.forward_passage_counted(base_scores, q_vec, s_vecs);
        conflict_check_extra += c_init.actual();
        conflict_check_upper_extra += c_init.theoretical_upper_bound;
        for s in 0..before_bits.len() {
            let auth_bindings: BTreeSet<(usize, usize)> = state
                .conflicted_bindings
                .iter()
                .filter_map(|&(via_id, _, t_row, t_at, t_slot, scope, via_verified)| {
                    if t_row != s {
                        return None;
                    }
                    let via_is_authoritative = match scope {
                        ConflictScope::RootTarget => true,
                        ConflictScope::ViaTarget => {
                            state.wb.is_node_currently_active(via_id)
                                && (via_verified
                                    || active_paths.iter().any(|p| {
                                        !p.is_direct_hop
                                            && p.via_id == via_id
                                            && p.target_id != via_id
                                    }))
                        }
                        ConflictScope::RootVia | ConflictScope::EdgeDirection => false,
                    };
                    via_is_authoritative.then_some((t_at, t_slot))
                })
                .collect();
            if auth_bindings.is_empty() {
                continue;
            }
            if !before_bits[s] {
                effective_conflict_rows.insert(s);
                continue;
            }
            let row_atoms: Vec<&Atom> = atoms.iter().filter(|a| a.row == Some(s)).collect();
            if row_atoms.is_empty() {
                continue;
            }
            let base_s = base_scores.get(s).copied().unwrap_or(0.0);
            let orig_s = init_y2.get(s).copied().unwrap_or(base_s);
            let mut m1_supporters = Vec::new();
            for a in &row_atoms {
                for q_a in atoms.iter().filter(|q| q.row.is_none()) {
                    conflict_check_extra += 1;
                    if dual
                        .interaction(Hop::First, q_a.input(), a.input())
                        .is_some_and(|(v, _)| v > 0.0)
                    {
                        m1_supporters.push((a.at, a.slot));
                        break;
                    }
                }
            }
            let all_covered = if base_s <= 0.5 && !m1_supporters.is_empty() {
                if !m1_supporters.iter().all(|k| auth_bindings.contains(k)) {
                    false
                } else if orig_s > base_s + 1e-9 {
                    if let Some(sv) = s_vecs.get(s) {
                        let mut sv_cf = sv.clone();
                        for a in &row_atoms {
                            if auth_bindings.contains(&(a.at, a.slot)) {
                                if let Some(vs) = sv_cf.channels.get_mut(&a.channel) {
                                    if let Some(pos) = vs.iter().position(|v| {
                                        (v[0] - a.vector[0]).abs() <= 1e-9
                                            && (v[1] - a.vector[1]).abs() <= 1e-9
                                            && (v[2] - a.vector[2]).abs() <= 1e-9
                                    }) {
                                        vs.remove(pos);
                                    }
                                }
                            }
                        }
                        let mut ss_cf = s_vecs.to_vec();
                        ss_cf[s] = sv_cf;
                        let (_, _, _, cf_y2, c_cf) =
                            dual.forward_passage_counted(base_scores, q_vec, &ss_cf);
                        let cf_s = cf_y2.get(s).copied().unwrap_or(base_s);
                        conflict_check_extra += c_cf.actual();
                        conflict_check_upper_extra += c_cf.theoretical_upper_bound;
                        cf_s <= 0.5
                    } else {
                        false
                    }
                } else {
                    true
                }
            } else {
                row_atoms
                    .iter()
                    .all(|a| auth_bindings.contains(&(a.at, a.slot)))
            };
            if all_covered {
                effective_conflict_rows.insert(s);
            }
        }
    }
    let report_paths = state.active_report_paths(&active_paths, dual, q_vec, graph);
    let mut v_report = verified_report(&report_paths, before_scores);
    // B36 / R1 / R4: Unified round-invariant review gate.
    // Every currently-active verified derivation (`v_report.proposals`), split evidence atom
    // (`full_ev`, whether uncovered in round 1 or later rounds), and unrebutted binding-verified
    // conflict on an initially selected row enters `eval_view` + `selective_accept_scoped` under
    // the exact same criterion regardless of its discovery round. Round-1 evidence is NEVER gated
    // behind another unrelated path reaching `round >= 2` or forming a `HigherRelation`.
    // `disputed` continues to control only missing-row legacy reread above (plus mistake-only
    // rescoring when `detail.relations.mistakes` is non-empty).
    let has_unrebutted_conflict = before_bits.iter().enumerate().any(|(s, &b)| {
        b && effective_conflict_rows.contains(&s)
            && !report_paths.iter().any(|p| p.target.row == Some(s))
    });
    let has_review_input = has_dispute
        || !v_report.proposals.is_empty()
        || !full_ev.is_empty()
        || has_unrebutted_conflict;
    let (final_half, final_after, accepted_bits, accepted_flips, vetoed_flips) =
        if !has_review_input {
            (
                before_scores.to_vec(),
                before_scores.to_vec(),
                before_bits.clone(),
                0,
                0,
            )
        } else {
            let half = eval_view(&v_report, &full_ev, 0.5 * model.strength)?;
            let after = eval_view(&v_report, &full_ev, model.strength)?;
            let (acc, af, vf) = selective_accept_scoped(
                before_scores,
                &half,
                &after,
                &report_paths,
                &effective_conflict_rows,
                &state.falsified_edges,
                &full_ev,
                Some(graph),
            );
            (half, after, acc, af, vf)
        };

    v_report.after = final_after.clone();
    v_report.strength = model.strength;
    v_report.first_checks = state.total_first_checks;
    v_report.relay_checks = state.total_relay_checks;
    v_report.operands = atoms.len();
    v_report.joint_review = has_review_input && !full_ev.is_empty();

    let descent_verified_total = active_higher_relations
        .iter()
        .filter(|h| h.status == HigherStatus::Verified)
        .count();
    let causal_independent_pairs_count = active_higher_relations
        .iter()
        .filter(|h| h.status != HigherStatus::Revoked && h.verification.causal_independent())
        .count();
    let candidate_causal_only_count = active_higher_relations
        .iter()
        .filter(|h| h.status == HigherStatus::CandidateOnly && h.verification.causal_independent())
        .count();
    let distinct_verified_paths_count = active_paths.len();
    let mut convergent_target_pairs_count = 0usize;
    for (i, a) in active_paths.iter().enumerate() {
        let set_a: BTreeSet<usize> = a.relation_ids.iter().copied().collect();
        for b in &active_paths[i + 1..] {
            if let Some(tr) = a.target.row {
                if b.target.row == Some(tr)
                    && tokens_share_entity_binding(graph, Some(tr), a.target.at, b.target.at)
                    && tokens_share_entity_binding(graph, None, a.root.at, b.root.at)
                    && b.relation_ids.iter().all(|id| !set_a.contains(id))
                {
                    convergent_target_pairs_count += 1;
                }
            }
        }
    }
    // B40: Strictly `HigherStatus::Verified` only — NEVER triggered by `CandidateOnly` or `Revoked`!
    let gained_independent_path = descent_verified_total > 0;
    let unchanged_nonempty_with_new_path =
        before_bits == accepted_bits && before_bits.contains(&true) && gained_independent_path;

    // Chained top-down matrix- & graph-reverified recursive descent traces for every tier >= 2 node!
    let split_ev_ref = (!state.all_split_evidence.is_empty()).then_some(&state.all_split_evidence);
    let recursive_descents: Vec<RecursiveDescentTrace> = state
        .wb
        .nodes
        .iter()
        .filter(|n| n.tier >= 2)
        .map(|n| state.wb.verify_recursive_descent(n.id, dual, graph, split_ev_ref))
        .collect();
    let report_descent_checks: usize = recursive_descents
        .iter()
        .map(|t| t.reverification_checks)
        .sum();
    let verification_checks = state.total_verification_checks + conflict_check_extra;
    let verification_forward_checks_upper_bound =
        state.total_verification_forward_checks_upper_bound + conflict_check_upper_extra;
    let total_actual_checks = state.consolidation_recall_checks
        + state.total_first_checks
        + state.total_relay_checks
        + verification_checks
        + report_descent_checks;
    let workbench_snapshot = state.wb.snapshot(state.suspended_edges.len());

    let report = ExplorationReport {
        rounds: state.rounds.clone(),
        first_visited_room: state.first_visited_room,
        first_visited_position: state.first_visited_position,
        physical_qk_reads_total: state.physical_qk_reads_total,
        physical_visits_total: state.physical_visits_total,
        verified_paths: active_paths,
        historical_verified_paths: state.verified_paths.clone(),
        higher_candidates_count: state.higher_candidates_count,
        higher_relations: active_higher_relations,
        higher_reused_total: state.higher_reused_total,
        descent_verified_total,
        consolidated_hits: state.consolidated_hits.clone(),
        recall_budget_exhausted: state.recall_budget_exhausted,
        incomplete_recall_entry_ids: state.incomplete_recall_entry_ids.clone(),
        consolidation_recall_checks: state.consolidation_recall_checks,
        verification_checks,
        verification_forward_checks_upper_bound,
        report_descent_checks,
        estimated_lower_pairings_bypassed: state.estimated_lower_pairings_bypassed,
        total_actual_checks,
        material_only_count: state.material_only_count,
        falsified_edges_count: state.falsified_edges.len(),
        suspended_edges_count: state.suspended_edges.len(),
        duplicate_edges_count: state.duplicate_edges.len(),
        termination: state.termination,
        total_first_checks: state.total_first_checks,
        total_relay_checks: state.total_relay_checks,
        before: before_scores.to_vec(),
        half: final_half,
        after: final_after,
        accepted_flips,
        vetoed_flips,
        directed_atoms_added: full_ev.len(),
        distinct_verified_paths_count,
        convergent_target_pairs_count,
        causal_independent_pairs_count,
        candidate_causal_only_count,
        gained_independent_path,
        unchanged_nonempty_with_new_path,
        workbench: workbench_snapshot,
        recursive_descents,
    };

    Ok((accepted_bits, report, v_report))
}

/// Run directed exploration for up to `max_rounds` and preserve `ExplorationState` when pausing
/// at `TerminationReason::BudgetReached` (B41 / R6).
#[allow(dead_code, clippy::too_many_arguments)]
pub(in super::super) fn run_exploration_outcome_with_budget(
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    consolidated: &ConsolidatedBank,
    max_rounds: usize,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<ExplorationOutcome> {
    run_exploration_outcome_with_policy(
        loop_ctx,
        reader,
        text,
        q,
        graph,
        opening,
        base_scores,
        q_vec,
        s_vecs,
        before_scores,
        atoms,
        disputed,
        model,
        consolidated,
        max_rounds,
        ExplorationPolicy::exhaustive(),
        audit,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run_exploration_outcome_with_policy(
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    consolidated: &ConsolidatedBank,
    max_rounds: usize,
    policy: ExplorationPolicy,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<ExplorationOutcome> {
    let dual = loop_ctx.dual.as_ref().ok_or("need dynamic attention")?;
    let mut state = start_exploration_internal(
        dual,
        graph,
        opening,
        base_scores,
        q_vec,
        s_vecs,
        atoms,
        consolidated,
        DEFAULT_RECALL_CHECK_BUDGET,
    );
    state.configure_policy(policy, dual, base_scores, q_vec, s_vecs, before_scores);
    resume_exploration(
        &mut state,
        loop_ctx,
        reader,
        text,
        q,
        graph,
        opening,
        base_scores,
        max_rounds.max(1),
        stats,
    )?;
    let (bits, report, verified_report) = finalize_exploration(
        &state,
        loop_ctx,
        reader,
        text,
        q,
        graph,
        base_scores,
        q_vec,
        s_vecs,
        before_scores,
        atoms,
        disputed,
        model,
        audit,
        stats,
    )?;
    if state.termination == TerminationReason::BudgetReached {
        Ok(ExplorationOutcome::Paused {
            partial_bits: bits,
            report,
            verified_report,
            state: Box::new(state),
        })
    } else {
        Ok(ExplorationOutcome::Completed {
            accepted_bits: bits,
            report,
            verified_report,
        })
    }
}

/// Legacy 3-tuple convenience wrapper around `run_exploration_outcome_with_budget`.
/// Note: discards the paused `ExplorationState` when `termination == BudgetReached`; callers that
/// need to resume paused runs must use `run_exploration_outcome_with_budget` directly.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run_exploration_with_budget(
    loop_ctx: &Loop,
    reader: &Reader,
    text: &[String],
    q: &str,
    graph: &Graph,
    opening: Option<&blocks::Opening>,
    base_scores: &[f64],
    q_vec: &ActiveDVec,
    s_vecs: &[ActiveDVec],
    before_scores: &[f64],
    atoms: &[Atom],
    disputed: &[bool],
    model: &Model,
    consolidated: &ConsolidatedBank,
    max_rounds: usize,
    audit: bool,
    stats: &mut reread::Stats,
) -> Result<(Vec<bool>, ExplorationReport, Report)> {
    Ok(run_exploration_outcome_with_budget(
        loop_ctx,
        reader,
        text,
        q,
        graph,
        opening,
        base_scores,
        q_vec,
        s_vecs,
        before_scores,
        atoms,
        disputed,
        model,
        consolidated,
        max_rounds,
        audit,
        stats,
    )?
    .into_parts())
}
