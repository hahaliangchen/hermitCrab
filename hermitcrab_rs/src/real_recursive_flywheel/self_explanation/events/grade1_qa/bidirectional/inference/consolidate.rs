//! P3: Authorized cross-passage verification and append-only recursive consolidation
//! of verified higher-level relations — preserving BOTH:
//! 1. **Compressed Fast-Path Interface**: common higher-level constraint axis + dual independent
//!    local branch ports (`root_channel, via_channel, target_channel, target_axis, relay_axis,
//!    SO(3) rotation_to_common`) for low-cost recall without re-deriving every step; AND
//! 2. **Expandable Recursive Proof Tree (`ConsolidatedProofNode`)**: full multi-tier derivation
//!    provenance (every intermediate tier, local channel, relay direction, active port, and rigid
//!    `SO(3)` transform down to leaf channels) so deep recursive knowledge can be verified across
//!    passages and expanded on demand whenever conflict or uncertainty occurs!
//!
//! Strict boundaries:
//! - During exam / inference (`Loop::answer`), `ConsolidatedBank` is strictly READ-ONLY.
//! - Every `dual.interaction` executed during recall or on-demand proof expansion is counted.
//! - Zero hardcoded words, zero lesson IDs as features, zero mutation of frozen memory.
use super::explore::{HigherRelation, HigherStatus};
use super::workbench::{
    atom_grounded_on_graph, is_valid_so3, BoundProofNode, RelationNode, RelationSource,
    DESCENT_ALIGN_MIN,
};
use super::*;
use crate::math3d::{mat3x3_mul_vec3, mat3x3_transpose, unit3};
use serde::Serialize;
use std::ops::ControlFlow;

pub(in super::super) type BranchSig = (usize, usize, usize);
pub(in super::super) type DualBranchSig = (BranchSig, BranchSig);
pub(in super::super) type ProofSig = Vec<(usize, usize, Option<bool>, Option<usize>, usize)>;

/// Default `dual.interaction` check budget per `recall_on_passage` call.
/// When exhausted, recall reports `budget_exhausted = true` and `incomplete_entry_ids`
/// rather than silently claiming no evidence exists in the passage!
pub(in super::super) const DEFAULT_RECALL_CHECK_BUDGET: usize = 4096;

#[derive(Clone, Debug, Default, Serialize)]
pub(in super::super) struct RecallStatus {
    pub(in super::super) checks: usize,
    pub(in super::super) budget_exhausted: bool,
    pub(in super::super) incomplete_entry_ids: Vec<usize>,
}

/// Slot- and atom-ID-independent geometric proof signature distinguishing distinct intermediate
/// witnesses (different rows, token positions, channels, vectors, or branch rotations) while
/// staying invariant under arbitrary consistent slot renumbering and atom-array permutations!
pub(in super::super) type ProofGeomSig = Vec<(u8, Option<usize>, usize, usize, [u64; 3])>;

fn push_bound_proof_geom_sig(node: &BoundProofNode, atoms: &[Atom], out: &mut ProofGeomSig) {
    match node {
        BoundProofNode::Leaf { atom_id } => {
            if let Some(a) = atoms.get(*atom_id) {
                out.push((0, a.row, a.at, a.channel, vec_bits(a.vector)));
            } else {
                out.push((0, None, usize::MAX, usize::MAX, [0; 3]));
            }
        }
        BoundProofNode::Derived {
            via,
            via_port_rotation,
            via_channel,
            target,
            target_channel,
            forward,
        } => {
            out.push((
                1,
                None,
                *via_channel,
                *target_channel,
                [
                    u64::from(*forward),
                    u64::from(via_port_rotation.is_some()),
                    0,
                ],
            ));
            if let Some(rot) = via_port_rotation {
                for row in quantize_matrix(rot) {
                    out.push((
                        3,
                        None,
                        0,
                        0,
                        [row[0] as u64, row[1] as u64, row[2] as u64],
                    ));
                }
            }
            push_bound_proof_geom_sig(via, atoms, out);
            push_bound_proof_geom_sig(target, atoms, out);
        }
        BoundProofNode::Convergent {
            branch_a,
            rot_a,
            branch_b,
            rot_b,
        } => {
            out.push((2, None, 0, 0, [0; 3]));
            for rot in [rot_a, rot_b] {
                for row in quantize_matrix(rot) {
                    out.push((
                        3,
                        None,
                        0,
                        0,
                        [row[0] as u64, row[1] as u64, row[2] as u64],
                    ));
                }
            }
            push_bound_proof_geom_sig(branch_a, atoms, out);
            push_bound_proof_geom_sig(branch_b, atoms, out);
        }
    }
}

pub(in super::super) fn bound_proof_geom_sig(
    node: &BoundProofNode,
    atoms: &[Atom],
) -> ProofGeomSig {
    let mut out = Vec::new();
    push_bound_proof_geom_sig(node, atoms, &mut out);
    out
}

/// Resumable recall cursor memoizing BOTH positive and negative `M1` / `M2` interaction outcomes,
/// completed entries, completed root pairs, and emitted
/// `(entry, root_a, root_b, row, at_a, at_b, proof_geom_sig)` proof bindings across incremental
/// budgeted calls so pausing and resuming makes strict 1-check progress without repeating any
/// `dual.interaction` call, while retaining distinct intermediate witnesses regardless of slot IDs!
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct RecallCursor {
    pub(in super::super) completed_entries: BTreeSet<usize>,
    pub(in super::super) completed_root_pairs: BTreeSet<(usize, usize, usize)>,
    pub(in super::super) matched_targets:
        BTreeSet<(usize, usize, usize, usize, usize, usize, ProofGeomSig)>,
    /// Root-pair-scoped revoked witness cover-sets `(entry_id, rid_a, rid_b, covered_ids)` so
    /// revoking one root pair's witness NEVER blocks or re-opens any other root pair!
    pub(in super::super) revoked_cover_sets: BTreeSet<(usize, usize, usize, BTreeSet<usize>)>,
    m1_cache: BTreeMap<(usize, usize, usize, usize, [u64; 3], [u64; 3]), bool>,
    m2_raw_cache: BTreeMap<(bool, usize, usize, usize, usize, [u64; 3], [u64; 3]), Option<(u64, [u64; 3])>>,
}

impl RecallCursor {
    /// Mark a revoked concrete witness cover-set for ONE exact `(entry_id, rid_a, rid_b,
    /// target_row, target_at_a, target_at_b, geom_sig)` binding so resuming recall skips it and
    /// can recover an alternative identical-geometry sibling witness for THAT root pair alone
    /// using warm `M1`/`M2` caches — leaving all other root pairs and witnesses untouched!
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn revoke_witness(
        &mut self,
        entry_id: usize,
        rid_a: usize,
        rid_b: usize,
        target_row: usize,
        target_at_a: usize,
        target_at_b: usize,
        covered: BTreeSet<usize>,
        geom_sig: Option<&ProofGeomSig>,
    ) {
        self.revoked_cover_sets
            .insert((entry_id, rid_a, rid_b, covered));
        self.completed_entries.remove(&entry_id);
        self.completed_root_pairs.remove(&(entry_id, rid_a, rid_b));
        if let Some(sig) = geom_sig {
            self.matched_targets.remove(&(
                entry_id,
                rid_a,
                rid_b,
                target_row,
                target_at_a,
                target_at_b,
                sig.clone(),
            ));
        }
    }
}

fn norm_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

fn vec_bits(v: Vector) -> [u64; 3] {
    [norm_f64_bits(v[0]), norm_f64_bits(v[1]), norm_f64_bits(v[2])]
}

/// Geometry-first canonical ordering: `(row, at, channel, vec_bits)` precede storage `slot` and
/// atom index `id` so consistent slot renumbering never changes witness traversal order!
fn atom_canon_key(a: &Atom, id: usize) -> (Option<usize>, usize, usize, [u64; 3], usize, usize) {
    (a.row, a.at, a.channel, vec_bits(a.vector), a.slot, id)
}

fn cached_m1(
    dual: &DualDynamicAttn,
    rid: usize,
    root: &Atom,
    leaf_id: usize,
    leaf: &Atom,
    budget: &mut WitnessBudget,
    cursor: &mut RecallCursor,
) -> Option<bool> {
    let key = (
        rid,
        leaf_id,
        root.channel,
        leaf.channel,
        vec_bits(root.vector),
        vec_bits(leaf.vector),
    );
    if let Some(&ok) = cursor.m1_cache.get(&key) {
        return Some(ok);
    }
    if !budget.try_charge(1) {
        return None;
    }
    let ok = dual
        .interaction(Hop::First, root.input(), leaf.input())
        .is_some_and(|(f, _)| f > 0.0);
    cursor.m1_cache.insert(key, ok);
    Some(ok)
}

#[allow(clippy::too_many_arguments)]
fn cached_m2_raw(
    dual: &DualDynamicAttn,
    forward: bool,
    src_ch: usize,
    src_id: usize,
    src_vec: Vector,
    dst_ch: usize,
    dst_id: usize,
    dst_vec: Vector,
    budget: &mut WitnessBudget,
    cursor: &mut RecallCursor,
) -> Option<Option<(f64, Vector)>> {
    let key = (
        forward,
        src_ch,
        dst_ch,
        src_id,
        dst_id,
        vec_bits(src_vec),
        vec_bits(dst_vec),
    );
    if let Some(&cached) = cursor.m2_raw_cache.get(&key) {
        return Some(cached.map(|(r, d)| (f64::from_bits(r), d.map(f64::from_bits))));
    }
    if !budget.try_charge(1) {
        return None;
    }
    let res = dual.interaction(Hop::relay(forward), (src_ch, src_vec), (dst_ch, dst_vec));
    cursor
        .m2_raw_cache
        .insert(key, res.map(|(r, d)| (norm_f64_bits(r), vec_bits(d))));
    Some(res)
}

struct WitnessBudget {
    limit: usize,
    used: usize,
    exhausted: bool,
}

impl WitnessBudget {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            used: 0,
            exhausted: false,
        }
    }

    fn try_charge(&mut self, n: usize) -> bool {
        if self.used.saturating_add(n) > self.limit {
            self.exhausted = true;
            false
        } else {
            self.used += n;
            true
        }
    }
}

fn quantize_matrix(m: &Matrix) -> [[i64; 3]; 3] {
    let mut out = [[0i64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = (m[r][c] * 1_000_000.0).round() as i64;
        }
    }
    out
}

fn mat_diff_max(a: &Matrix, b: &Matrix) -> f64 {
    let mut m = 0.0f64;
    for r in 0..3 {
        for c in 0..3 {
            m = m.max((a[r][c] - b[r][c]).abs());
        }
    }
    m
}

/// One child step inside an expandable consolidated recursive proof tree.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct ConsolidatedProofStep {
    pub(in super::super) channel: usize,
    pub(in super::super) axis: Vector,
    pub(in super::super) rotation_to_parent: Matrix,
    pub(in super::super) child: ConsolidatedProofNode,
}

/// Concrete continuous entity-bound witness inside the CURRENT passage matching a stored
/// `ConsolidatedProofNode` (ZERO archived-axis fallback, ZERO skipped M1, ZERO disconnected stitching!).
#[derive(Clone, Debug)]
struct ProofWitness {
    terminal_id: usize,
    via_id: usize,
    direction: Vector,
    used_ids: BTreeSet<usize>,
    bound: BoundProofNode,
}
/// Expandable recursive proof-dependency node stored alongside a consolidated higher relation.
/// Normal recall uses the compressed dual-branch interface; conflict or deep tier (>= 3) recall
/// expands this tree against the CURRENT passage to verify a single continuous entity-bound chain.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct ConsolidatedProofNode {
    pub(in super::super) tier: usize,
    pub(in super::super) source: RelationSource,
    pub(in super::super) channel: usize,
    pub(in super::super) direction: Vector,
    pub(in super::super) forward: Option<bool>,
    pub(in super::super) active_port_index: Option<usize>,
    pub(in super::super) condition: String,
    pub(in super::super) children: Vec<ConsolidatedProofStep>,
}

impl ConsolidatedProofNode {
    /// Recursively snapshot a verified workbench node's complete provenance DAG into a
    /// self-contained, order-canonicalized proof tree (zero live node-ID dependencies!).
    pub(in super::super) fn from_workbench_node(
        nodes: &[RelationNode],
        node_id: usize,
    ) -> Option<Self> {
        let mut stack = BTreeSet::new();
        Self::build_rec(nodes, node_id, &mut stack)
    }

    fn build_rec(
        nodes: &[RelationNode],
        node_id: usize,
        stack: &mut BTreeSet<usize>,
    ) -> Option<Self> {
        if !stack.insert(node_id) {
            return None;
        }
        let node = nodes.get(node_id)?;
        let forward = node.derivation.as_ref().map(|op| op.forward);
        let mut children = Vec::new();
        for link in &node.descent_links {
            if let Some(child_tree) = Self::build_rec(nodes, link.child_node_id, stack) {
                children.push(ConsolidatedProofStep {
                    channel: link.local_channel,
                    axis: unit3(link.local_axis),
                    rotation_to_parent: link.rotation_to_parent,
                    child: child_tree,
                });
            }
        }
        // Order-canonicalize symmetric ConvergentHigher branches by `(channel, quantized SO(3),
        // structural_signature)` so swapping branch order — even for same-channel distinct-rotation
        // branches! — yields a unique canonical layout across passages.
        if node.source == RelationSource::ConvergentHigher {
            children.sort_by(|a, b| {
                (
                    a.channel,
                    quantize_matrix(&a.rotation_to_parent),
                    a.child.structural_signature(),
                )
                    .cmp(&(
                        b.channel,
                        quantize_matrix(&b.rotation_to_parent),
                        b.child.structural_signature(),
                    ))
            });
        }
        // Compute canonical POST-SORT `active_port_index` for `DerivedRelation` nodes whose
        // `via` is a multi-port `ConvergentHigher` / `Consolidated` node (never uses stale
        // pre-sort indices and never collapses same-channel distinct-rotation ports!).
        let active_port_index = if let Some(op) = &node.derivation {
            let via_node = nodes.get(op.via_node_id);
            let via_step_children = children.first().map(|s| s.child.children.as_slice());
            match (via_node, via_step_children) {
                (Some(vn), Some(sorted_ports))
                    if matches!(
                        vn.source,
                        RelationSource::ConvergentHigher | RelationSource::Consolidated
                    ) =>
                {
                    let chosen_link = op
                        .via_port_child_id
                        .and_then(|cid| vn.descent_links.iter().find(|l| l.child_node_id == cid))
                        .or_else(|| {
                            op.via_port_index
                                .and_then(|idx| vn.descent_links.get(idx))
                        });
                    chosen_link.and_then(|lk| {
                        let mut tmp_stack = BTreeSet::new();
                        let target_sig =
                            Self::build_rec(nodes, lk.child_node_id, &mut tmp_stack)
                                .map(|t| t.structural_signature());
                        sorted_ports.iter().position(|sp| {
                            sp.channel == lk.local_channel
                                && mat_diff_max(&sp.rotation_to_parent, &lk.rotation_to_parent)
                                    < 1e-4
                                && target_sig
                                    .as_ref()
                                    .is_none_or(|sig| sp.child.structural_signature() == *sig)
                        })
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        stack.remove(&node_id);
        Some(Self {
            tier: node.tier,
            source: node.source,
            channel: node.atom.channel,
            direction: unit3(node.direction),
            forward,
            active_port_index,
            condition: node.condition.clone(),
            children,
        })
    }

    /// Build a minimal 2-tier proof tree directly from a `HigherRelation` when no workbench
    /// snapshot is attached (preserves full backward compatibility with standalone witnesses).
    pub(in super::super) fn from_higher_only(hr: &HigherRelation) -> Self {
        let mut children: Vec<ConsolidatedProofStep> = hr
            .branches
            .iter()
            .map(|b| ConsolidatedProofStep {
                channel: b.target_channel,
                axis: unit3(b.direction),
                rotation_to_parent: b.rotation_to_common,
                child: ConsolidatedProofNode {
                    tier: 1,
                    source: RelationSource::DerivedRelation,
                    channel: b.target_channel,
                    direction: unit3(b.direction),
                    forward: Some(b.via_row < hr.shared_target_row),
                    active_port_index: None,
                    condition: format!("ch{}->ch{}", b.via_channel, b.target_channel),
                    children: vec![
                        ConsolidatedProofStep {
                            channel: b.via_channel,
                            axis: unit3(b.direction),
                            rotation_to_parent: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                            child: ConsolidatedProofNode {
                                tier: 0,
                                source: RelationSource::Original,
                                channel: b.via_channel,
                                direction: unit3(b.direction),
                                forward: None,
                                active_port_index: None,
                                condition: "via_leaf".to_owned(),
                                children: Vec::new(),
                            },
                        },
                        ConsolidatedProofStep {
                            channel: b.target_channel,
                            axis: unit3(b.target_vector),
                            rotation_to_parent: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                            child: ConsolidatedProofNode {
                                tier: 0,
                                source: RelationSource::Original,
                                channel: b.target_channel,
                                direction: unit3(b.target_vector),
                                forward: None,
                                active_port_index: None,
                                condition: "target_leaf".to_owned(),
                                children: Vec::new(),
                            },
                        },
                    ],
                },
            })
            .collect();
        children.sort_by(|a, b| {
            (
                a.channel,
                quantize_matrix(&a.rotation_to_parent),
                a.child.structural_signature(),
            )
                .cmp(&(
                    b.channel,
                    quantize_matrix(&b.rotation_to_parent),
                    b.child.structural_signature(),
                ))
        });
        Self {
            tier: 2,
            source: RelationSource::ConvergentHigher,
            channel: children.first().map_or(0, |c| c.channel),
            direction: unit3(hr.common_axis),
            forward: None,
            active_port_index: None,
            condition: format!("convergent_higher#{}", hr.id),
            children,
        }
    }

    pub(in super::super) fn max_tier(&self) -> usize {
        self.children
            .iter()
            .map(|c| c.child.max_tier())
            .fold(self.tier, usize::max)
    }

    /// Canonical structural signature `(tier, channel, forward, active_port_index, child_count)`
    /// across the tree for cross-passage recursive proof compatibility checks.
    pub(in super::super) fn structural_signature(&self) -> ProofSig {
        let mut out = vec![(
            self.tier,
            self.channel,
            self.forward,
            self.active_port_index,
            self.children.len(),
        )];
        for step in &self.children {
            out.extend(step.child.structural_signature());
        }
        out
    }

    /// Collect all leaf channels reachable by expanding this proof tree.
    pub(in super::super) fn leaf_channels(&self) -> Vec<usize> {
        if self.children.is_empty() {
            return vec![self.channel];
        }
        let mut out = Vec::new();
        for step in &self.children {
            out.extend(step.child.leaf_channels());
        }
        out
    }

    /// Top-down chained geometric integrity verification of the entire stored proof tree:
    /// validates true `SO(3)` (`R^T R = I` AND `det(R) = 1`) and propagates recovered directions
    /// top-down through every `ConvergentHigher` split.
    pub(in super::super) fn verify_descent_tree(&self) -> (bool, usize, usize) {
        self.verify_descent_rec(unit3(self.direction), 0)
    }

    fn verify_descent_rec(&self, incoming_dir: Vector, depth: usize) -> (bool, usize, usize) {
        if self.children.is_empty() {
            let align = dot3(unit3(incoming_dir), unit3(self.direction));
            return (align >= DESCENT_ALIGN_MIN, depth, 1);
        }
        let mut all_ok = true;
        let mut max_depth = depth;
        let mut leaves = 0usize;
        for step in &self.children {
            if !is_valid_so3(&step.rotation_to_parent) {
                return (false, max_depth, leaves);
            }
            let next_dir = if matches!(
                self.source,
                RelationSource::ConvergentHigher | RelationSource::Consolidated
            ) {
                let inv_rot = mat3x3_transpose(&step.rotation_to_parent);
                let recovered = unit3(mat3x3_mul_vec3(&inv_rot, unit3(incoming_dir)));
                if dot3(recovered, unit3(step.axis)) < DESCENT_ALIGN_MIN {
                    all_ok = false;
                }
                recovered
            } else {
                unit3(step.axis)
            };
            let (c_ok, c_depth, c_leaves) = step.child.verify_descent_rec(next_dir, depth + 1);
            all_ok &= c_ok;
            max_depth = max_depth.max(c_depth);
            leaves += c_leaves;
        }
        (all_ok && leaves > 0, max_depth, leaves)
    }

    /// On-demand strict continuous-chain verification against frozen `DualDynamicAttn` and the
    /// CURRENT passage's grounded atoms:
    /// - NEVER skips `M1(root, origin_leaf) > 0`;
    /// - NEVER falls back to archived `step.axis` when current-passage pairing fails;
    /// - Requires `atom_grounded_on_graph` on every leaf and disjoint continuous `M2` chaining
    ///   using the current passage's actual derived directions (plus real role-swap rejection).
    pub(in super::super) fn verify_conditions_on_passage(
        &self,
        dual: &DualDynamicAttn,
        graph: &Graph,
        root: &Atom,
        atoms: &[Atom],
        eligible: &BTreeSet<usize>,
    ) -> (bool, usize) {
        if !atom_grounded_on_graph(graph, root) {
            return (false, 0);
        }
        let mut budget = WitnessBudget::new(DEFAULT_RECALL_CHECK_BUDGET);
        let mut cursor = RecallCursor::default();
        let mut found = false;
        let _ = self.visit_proof_witnesses(
            usize::MAX,
            1,
            0,
            root,
            0,
            root,
            false,
            dual,
            graph,
            atoms,
            eligible,
            &mut budget,
            &mut cursor,
            &mut |_, _, _| {
                found = true;
                ControlFlow::Break(())
            },
        );
        (found, budget.used)
    }

    /// Streaming, zero-truncation backtracking witness search with explicit resumable check
    /// budget: NEVER drops a valid leaf behind 16+ failing distractors before parent-edge
    /// verification, and NEVER falls back to channel-only port lookup!
    #[allow(clippy::too_many_arguments)]
    fn visit_proof_witnesses(
        &self,
        entry_id: usize,
        path_hash: u64,
        rid_a: usize,
        root_a: &Atom,
        rid_b: usize,
        root_b: &Atom,
        require_m1: bool,
        dual: &DualDynamicAttn,
        graph: &Graph,
        atoms: &[Atom],
        eligible: &BTreeSet<usize>,
        budget: &mut WitnessBudget,
        cursor: &mut RecallCursor,
        on_witness: &mut dyn FnMut(ProofWitness, &mut WitnessBudget, &mut RecallCursor) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if budget.exhausted {
            return ControlFlow::Break(());
        }
        if self.children.is_empty() {
            let mut leaf_ids: Vec<(usize, &Atom)> = eligible
                .iter()
                .filter_map(|&id| {
                    let a = atoms.get(id)?;
                    (a.row.is_some()
                        && a.channel == self.channel
                        && atom_grounded_on_graph(graph, a))
                    .then_some((id, a))
                })
                .collect();
            leaf_ids.sort_by_key(|&(id, a)| atom_canon_key(a, id));
            for (id, a) in leaf_ids {
                if budget.exhausted {
                    return ControlFlow::Break(());
                }
                if require_m1 {
                    let Some(m1_ok) = cached_m1(dual, rid_a, root_a, id, a, budget, cursor) else {
                        return ControlFlow::Break(());
                    };
                    if !m1_ok {
                        continue;
                    }
                }
                let mut used = BTreeSet::new();
                used.insert(id);
                on_witness(
                    ProofWitness {
                        terminal_id: id,
                        via_id: id,
                        direction: unit3(a.vector),
                        used_ids: used,
                        bound: BoundProofNode::Leaf { atom_id: id },
                    },
                    budget,
                    cursor,
                )?;
            }
            return ControlFlow::Continue(());
        }
        if self.source == RelationSource::DerivedRelation && self.children.len() == 2 {
            let via_step = &self.children[0];
            let tgt_step = &self.children[1];
            let forward = self.forward.unwrap_or(true);
            let m2_map = if forward { &dual.m2 } else { &dual.m2_bwd };
            if !m2_map.contains_key(&(via_step.channel, tgt_step.channel)) {
                return ControlFlow::Continue(());
            }
            // Resolve exact canonical post-sort port rotation when `via` is a multi-port node.
            let via_port_rot = if matches!(
                via_step.child.source,
                RelationSource::ConvergentHigher | RelationSource::Consolidated
            ) {
                let port_step = if let Some(idx) = self.active_port_index {
                    via_step.child.children.get(idx)
                } else {
                    let mut matches = via_step
                        .child
                        .children
                        .iter()
                        .filter(|s| s.channel == via_step.channel);
                    let first = matches.next();
                    if matches.next().is_some() {
                        // Ambiguous same-channel multi-port with no canonical index -> fail closed!
                        None
                    } else {
                        first
                    }
                };
                let Some(ps) = port_step else {
                    return ControlFlow::Continue(());
                };
                if !is_valid_so3(&ps.rotation_to_parent) {
                    return ControlFlow::Continue(());
                }
                Some(ps.rotation_to_parent)
            } else {
                None
            };
            let via_is_leaf = via_step.child.children.is_empty();
            let via_hash = path_hash.wrapping_mul(131).wrapping_add(1);
            let tgt_hash = path_hash.wrapping_mul(131).wrapping_add(2);
            return via_step.child.visit_proof_witnesses(
                entry_id,
                via_hash,
                rid_a,
                root_a,
                rid_b,
                root_b,
                via_is_leaf,
                dual,
                graph,
                atoms,
                eligible,
                budget,
                cursor,
                &mut |vw, budget, cursor| {
                    let via_vec = if let Some(rot) = via_port_rot {
                        let inv = mat3x3_transpose(&rot);
                        unit3(mat3x3_mul_vec3(&inv, vw.direction))
                    } else {
                        vw.direction
                    };
                    let Some(va) = atoms.get(vw.terminal_id) else {
                        return ControlFlow::Continue(());
                    };
                    tgt_step.child.visit_proof_witnesses(
                        entry_id,
                        tgt_hash,
                        rid_a,
                        root_a,
                        rid_b,
                        root_b,
                        false,
                        dual,
                        graph,
                        atoms,
                        eligible,
                        budget,
                        cursor,
                        &mut |tw, budget, cursor| {
                            if !vw.used_ids.is_disjoint(&tw.used_ids) {
                                return ControlFlow::Continue(());
                            }
                            let Some(ta) = atoms.get(tw.terminal_id) else {
                                return ControlFlow::Continue(());
                            };
                            if va.row == ta.row || (va.row < ta.row) != forward {
                                return ControlFlow::Continue(());
                            }
                            let Some(fwd_res) = cached_m2_raw(
                                dual,
                                forward,
                                via_step.channel,
                                vw.terminal_id,
                                via_vec,
                                tgt_step.channel,
                                tw.terminal_id,
                                tw.direction,
                                budget,
                                cursor,
                            ) else {
                                return ControlFlow::Break(());
                            };
                            let Some((rel, out_dir)) = fwd_res else {
                                return ControlFlow::Continue(());
                            };
                            if rel <= 0.0 {
                                return ControlFlow::Continue(());
                            }
                            let Some(rev_res) = cached_m2_raw(
                                dual,
                                !forward,
                                tgt_step.channel,
                                tw.terminal_id,
                                tw.direction,
                                via_step.channel,
                                vw.terminal_id,
                                via_vec,
                                budget,
                                cursor,
                            ) else {
                                return ControlFlow::Break(());
                            };
                            let swapped = rev_res.map_or(0.0, |(v, _)| v);
                            if !(swapped < rel - 1e-9) {
                                return ControlFlow::Continue(());
                            }
                            let mut used = vw.used_ids.clone();
                            used.extend(tw.used_ids.iter().copied());
                            let bound = BoundProofNode::Derived {
                                via: Box::new(vw.bound.clone()),
                                via_port_rotation: via_port_rot,
                                via_channel: via_step.channel,
                                target: Box::new(tw.bound),
                                target_channel: tgt_step.channel,
                                forward,
                            };
                            on_witness(
                                ProofWitness {
                                    terminal_id: tw.terminal_id,
                                    via_id: vw.terminal_id,
                                    direction: unit3(out_dir),
                                    used_ids: used,
                                    bound,
                                },
                                budget,
                                cursor,
                            )
                        },
                    )
                },
            );
        }
        if matches!(
            self.source,
            RelationSource::ConvergentHigher | RelationSource::Consolidated
        ) && self.children.len() >= 2
        {
            let s0 = &self.children[0];
            let s1 = &self.children[1];
            if !is_valid_so3(&s0.rotation_to_parent) || !is_valid_so3(&s1.rotation_to_parent) {
                return ControlFlow::Continue(());
            }
            let h0 = path_hash.wrapping_mul(131).wrapping_add(1);
            let h1 = path_hash.wrapping_mul(131).wrapping_add(2);
            return s0.child.visit_proof_witnesses(
                entry_id,
                h0,
                rid_a,
                root_a,
                rid_a,
                root_a,
                false,
                dual,
                graph,
                atoms,
                eligible,
                budget,
                cursor,
                &mut |w0, budget, cursor| {
                    let Some(a0) = atoms.get(w0.terminal_id) else {
                        return ControlFlow::Continue(());
                    };
                    let Some(tr) = a0.row else {
                        return ControlFlow::Continue(());
                    };
                    let c0 = unit3(mat3x3_mul_vec3(&s0.rotation_to_parent, w0.direction));
                    s1.child.visit_proof_witnesses(
                        entry_id,
                        h1,
                        rid_b,
                        root_b,
                        rid_b,
                        root_b,
                        false,
                        dual,
                        graph,
                        atoms,
                        eligible,
                        budget,
                        cursor,
                        &mut |w1, budget, cursor| {
                            if !w0.used_ids.is_disjoint(&w1.used_ids) {
                                return ControlFlow::Continue(());
                            }
                            let Some(a1) = atoms.get(w1.terminal_id) else {
                                return ControlFlow::Continue(());
                            };
                            if a1.row != Some(tr)
                                || !tokens_share_entity_binding(graph, Some(tr), a0.at, a1.at)
                            {
                                return ControlFlow::Continue(());
                            }
                            let c1 = unit3(mat3x3_mul_vec3(&s1.rotation_to_parent, w1.direction));
                            if dot3(c0, c1) < DESCENT_ALIGN_MIN {
                                return ControlFlow::Continue(());
                            }
                            let common = unit3([c0[0] + c1[0], c0[1] + c1[1], c0[2] + c1[2]]);
                            if dot3(common, unit3(self.direction)) < DESCENT_ALIGN_MIN {
                                return ControlFlow::Continue(());
                            }
                            let mut used = w0.used_ids.clone();
                            used.extend(w1.used_ids.iter().copied());
                            let bound = BoundProofNode::Convergent {
                                branch_a: Box::new(w0.bound.clone()),
                                rot_a: s0.rotation_to_parent,
                                branch_b: Box::new(w1.bound),
                                rot_b: s1.rotation_to_parent,
                            };
                            on_witness(
                                ProofWitness {
                                    terminal_id: w0.terminal_id,
                                    via_id: w0.via_id,
                                    direction: common,
                                    used_ids: used,
                                    bound,
                                },
                                budget,
                                cursor,
                            )
                        },
                    )
                },
            );
        }
        ControlFlow::Continue(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct ConsolidatedBranch {
    pub(in super::super) root_channel: usize,
    pub(in super::super) via_channel: usize,
    pub(in super::super) target_channel: usize,
    pub(in super::super) target_axis: Vector,
    pub(in super::super) relay_axis: Vector,
    pub(in super::super) rotation_to_common: Matrix,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct ConsolidatedRelation {
    pub(in super::super) id: usize,
    /// Dual-branch structural signature preserving BOTH branches' independent target channels.
    pub(in super::super) signature: DualBranchSig,
    /// Compressed interface: common unit 3D constraint axis in the higher-level aligned space.
    pub(in super::super) common_axis: Vector,
    /// Compressed interface: both branches keep their own local root/via/target channels & SO(3) transforms.
    pub(in super::super) branches: [ConsolidatedBranch; 2],
    /// Maximum recursion tier captured in the expandable proof tree (2 for flat, >= 3 for deep).
    pub(in super::super) max_proof_tier: usize,
    /// Expandable recursive proof-dependency tree (compressed fast path + on-demand deep check!).
    pub(in super::super) proof_tree: Option<ConsolidatedProofNode>,
    /// Distinct passage titles that independently verified this structure (provenance only).
    pub(in super::super) independent_passages: Vec<String>,
    /// Number of independent cross-passage verifications that passed non-tautological checks.
    pub(in super::super) cross_passage_checks: usize,
}

impl ConsolidatedRelation {
    /// Expand and geometrically re-verify this consolidated relation's full recursive proof tree.
    pub(in super::super) fn expand_proof_descent(&self) -> (bool, usize, usize) {
        match &self.proof_tree {
            Some(tree) => tree.verify_descent_tree(),
            None => (false, 0, 0),
        }
    }

    /// On-demand strict verification of EVERY intermediate prerequisite inside this consolidated
    /// relation's recursive proof tree against a target passage's ACTUAL grounded atoms and root.
    pub(in super::super) fn verify_proof_conditions_on_passage(
        &self,
        dual: &DualDynamicAttn,
        graph: &Graph,
        root: &Atom,
        atoms: &[Atom],
        eligible: &BTreeSet<usize>,
    ) -> (bool, usize) {
        match &self.proof_tree {
            Some(tree) => {
                let (geom_ok, _, _) = tree.verify_descent_tree();
                if !geom_ok {
                    return (false, 0);
                }
                tree.verify_conditions_on_passage(dual, graph, root, atoms, eligible)
            }
            None => (false, 0),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct DescendedBranchTarget {
    pub(in super::super) row: usize,
    pub(in super::super) at: usize,
    pub(in super::super) slot: usize,
    pub(in super::super) channel: usize,
    pub(in super::super) via_id: usize,
    pub(in super::super) target_id: usize,
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct ConsolidatedHit {
    pub(in super::super) consolidated_id: usize,
    /// Exact matched query root atom IDs `[root_id_a, root_id_b]` (NEVER re-guessed by channel!).
    pub(in super::super) root_ids: [usize; 2],
    pub(in super::super) target_row: usize,
    /// Independent local targets recovered in BOTH branches' respective local spaces.
    pub(in super::super) branch_targets: [DescendedBranchTarget; 2],
    pub(in super::super) covered_relation_ids: Vec<usize>,
    /// Actual current-passage common unit axis derived by rotating the matched branch witnesses.
    pub(in super::super) common_axis: Vector,
    /// Actual current-passage branch relay axes `[dir_a, dir_b]`.
    pub(in super::super) branch_axes: [Vector; 2],
    /// Concrete bound proof-tree witness for post-recall counterfactual ablation & root checks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in super::super) bound_proof: Option<BoundProofNode>,
    pub(in super::super) cross_align: f64,
    pub(in super::super) role_swap_rejected: bool,
    pub(in super::super) proof_tier: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(in super::super) struct ConsolidatedBank {
    pub(in super::super) entries: Vec<ConsolidatedRelation>,
}

/// Witness collected during authorized training exploration (one per strictly verified HigherRelation).
pub(in super::super) struct LearningWitness {
    pub(in super::super) passage_title: String,
    pub(in super::super) signature: DualBranchSig,
    pub(in super::super) common_axis: Vector,
    pub(in super::super) branches: [ConsolidatedBranch; 2],
    pub(in super::super) role_swap_rejected: bool,
    pub(in super::super) proof_tree: Option<ConsolidatedProofNode>,
}

impl LearningWitness {
    pub(in super::super) fn from_higher(title: &str, hr: &HigherRelation) -> Option<Self> {
        if hr.status != HigherStatus::Verified || hr.branches.len() < 2 {
            return None;
        }
        let a = &hr.branches[0];
        let b = &hr.branches[1];
        let ba = ConsolidatedBranch {
            root_channel: a.root_channel,
            via_channel: a.via_channel,
            target_channel: a.target_channel,
            target_axis: unit3(a.target_vector),
            relay_axis: unit3(a.direction),
            rotation_to_common: a.rotation_to_common,
        };
        let bb = ConsolidatedBranch {
            root_channel: b.root_channel,
            via_channel: b.via_channel,
            target_channel: b.target_channel,
            target_axis: unit3(b.target_vector),
            relay_axis: unit3(b.direction),
            rotation_to_common: b.rotation_to_common,
        };
        let sig_a = (ba.root_channel, ba.via_channel, ba.target_channel);
        let sig_b = (bb.root_channel, bb.via_channel, bb.target_channel);
        let tie_a = (sig_a, quantize_matrix(&ba.rotation_to_common));
        let tie_b = (sig_b, quantize_matrix(&bb.rotation_to_common));
        let (signature, branches) = if tie_a <= tie_b {
            ((sig_a, sig_b), [ba, bb])
        } else {
            ((sig_b, sig_a), [bb, ba])
        };
        let proof_tree = Some(ConsolidatedProofNode::from_higher_only(hr));
        Some(Self {
            passage_title: title.to_owned(),
            signature,
            common_axis: hr.common_axis,
            branches,
            role_swap_rejected: hr.verification.role_swap_rejected,
            proof_tree,
        })
    }

    /// Build a witness preserving the FULL multi-tier recursive proof DAG from `workbench_nodes`!
    pub(in super::super) fn from_higher_with_workbench(
        title: &str,
        hr: &HigherRelation,
        workbench_nodes: &[RelationNode],
    ) -> Option<Self> {
        let mut w = Self::from_higher(title, hr)?;
        if let Some(nid) = hr.workbench_node_id {
            if let Some(tree) = ConsolidatedProofNode::from_workbench_node(workbench_nodes, nid) {
                w.proof_tree = Some(tree);
            }
        }
        Some(w)
    }
}

/// Strictly geometric entity equivalence between two token offsets on the same sentence
/// (or on the query when `row == None`).
/// - Same offset (`at_a == at_b`): exact same token occurrence (always equivalent).
/// - Different offsets (`at_a != at_b`): NEVER treats literal text equality OR shared
///   sentence/clause co-occurrence rooms (`t.prior` / `D#` / `P#` / `PV#` / `PS#` / `K#` / `A#`)
///   as entity equivalence! Requires an exclusive pairwise geometric entity-equivalence room
///   binding ONLY `{at_a, at_b}` on that row with tight vector coincidence (`dot3 >= 0.95`).
pub(in super::super) fn tokens_share_entity_binding(
    graph: &Graph,
    row: Option<usize>,
    at_a: usize,
    at_b: usize,
) -> bool {
    let Some(first) = graph.rows.first() else {
        return false;
    };
    let Some(q_end) = first.iter().position(|t| t.text == "？") else {
        return false;
    };
    let slice = match row {
        None => &first[..q_end],
        Some(r) => {
            let Some(tokens) = graph.rows.get(r) else {
                return false;
            };
            if tokens.len() <= q_end + 1 {
                return false;
            }
            &tokens[q_end + 1..]
        }
    };
    let (Some(ta), Some(tb)) = (slice.get(at_a), slice.get(at_b)) else {
        return false;
    };
    if at_a == at_b {
        return true;
    }
    let is_clause_or_sentence_room = |slot: usize| -> bool {
        graph.local_meta.get(&slot).is_some_and(|m| {
            m.label.starts_with("D#")
                || m.label.starts_with("P#")
                || m.label.starts_with("PV#")
                || m.label.starts_with("PS#")
                || m.label.starts_with("K#")
                || m.label.starts_with("A#")
        })
    };
    for &(sa, va) in &ta.grounded {
        if is_clause_or_sentence_room(sa) {
            continue;
        }
        let occupants = slice
            .iter()
            .filter(|tok| tok.grounded.iter().any(|&(s, _)| s == sa))
            .count();
        if occupants != 2 {
            continue;
        }
        if tb.grounded.iter().any(|&(sb, vb)| {
            sb == sa
                && dot3(unit3(va), unit3(vb)) >= 0.95
                && crate::math3d::norm3(sub3(unit3(va), unit3(vb))) <= 0.32
        }) {
            return true;
        }
    }
    false
}

impl ConsolidatedBank {
    pub(in super::super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(in super::super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Promote ONLY higher-level relations independently witnessed across >= 2 distinct
    /// passages where:
    /// 1. Rigid `SO(3)` rotations fitted on passage 1 predict BOTH target-axis alignment AND
    ///    independent M2 relay-axis alignment on independent passage 2;
    /// 2. Both passages passed real role-swap rejection;
    /// 3. Both passages' recursive proof trees pass top-down `SO(3)` descent integrity checks
    ///    and share compatible recursive proof structure.
    pub(in super::super) fn consolidate(witnesses: &[LearningWitness]) -> Self {
        let mut by_sig: BTreeMap<DualBranchSig, Vec<&LearningWitness>> = BTreeMap::new();
        for w in witnesses {
            if !w.role_swap_rejected {
                continue;
            }
            if let Some(tree) = &w.proof_tree {
                if !tree.verify_descent_tree().0 {
                    continue;
                }
            }
            by_sig.entry(w.signature).or_default().push(w);
        }

        let mut entries = Vec::new();
        for (signature, group) in by_sig {
            let mut distinct: Vec<&LearningWitness> = Vec::new();
            let mut seen_titles = BTreeSet::new();
            for &w in &group {
                if seen_titles.insert(w.passage_title.as_str()) {
                    distinct.push(w);
                }
            }
            if distinct.len() < 2 {
                continue;
            }
            let anchor = distinct[0];
            let rot_a = anchor.branches[0].rotation_to_common;
            let rot_b = anchor.branches[1].rotation_to_common;
            if !is_valid_so3(&rot_a) || !is_valid_so3(&rot_b) {
                continue;
            }
            let anchor_tree_sig = anchor
                .proof_tree
                .as_ref()
                .map(ConsolidatedProofNode::structural_signature);
            let mut verified_titles = vec![anchor.passage_title.clone()];
            let mut cross_checks = 0usize;
            for &other in &distinct[1..] {
                let pred_relay_a =
                    unit3(mat3x3_mul_vec3(&rot_a, other.branches[0].relay_axis));
                let pred_relay_b =
                    unit3(mat3x3_mul_vec3(&rot_b, other.branches[1].relay_axis));
                let pred_tgt_a =
                    unit3(mat3x3_mul_vec3(&rot_a, other.branches[0].target_axis));
                let pred_tgt_b =
                    unit3(mat3x3_mul_vec3(&rot_b, other.branches[1].target_axis));
                let relay_align = dot3(pred_relay_a, pred_relay_b);
                let target_align = dot3(pred_tgt_a, pred_tgt_b);
                let axis_a_align = dot3(pred_relay_a, anchor.common_axis);
                let axis_b_align = dot3(pred_relay_b, anchor.common_axis);
                // When both witnesses carry deep recursive proof trees (tier >= 3), also verify
                // cross-passage recursive proof structure compatibility.
                let tree_compat = match (&anchor_tree_sig, &other.proof_tree) {
                    (Some(a_sig), Some(o_tree))
                        if anchor.proof_tree.as_ref().is_some_and(|t| t.max_tier() >= 3)
                            || o_tree.max_tier() >= 3 =>
                    {
                        *a_sig == o_tree.structural_signature()
                    }
                    _ => true,
                };
                if relay_align >= 0.45
                    && target_align >= 0.45
                    && axis_a_align >= 0.45
                    && axis_b_align >= 0.45
                    && other.role_swap_rejected
                    && tree_compat
                {
                    cross_checks += 1;
                    verified_titles.push(other.passage_title.clone());
                }
            }
            if cross_checks >= 1 {
                let max_proof_tier = anchor
                    .proof_tree
                    .as_ref()
                    .map_or(2, ConsolidatedProofNode::max_tier);
                entries.push(ConsolidatedRelation {
                    id: entries.len(),
                    signature,
                    common_axis: anchor.common_axis,
                    branches: anchor.branches.clone(),
                    max_proof_tier,
                    proof_tree: anchor.proof_tree.clone(),
                    independent_passages: verified_titles,
                    cross_passage_checks: cross_checks,
                });
            }
        }
        Self { entries }
    }

    /// Read-only fast-path recall during inference on a new passage.
    /// Uses the compressed dual-branch interface (`branches[0..2]`) without redundantly
    /// re-deriving every intermediate tier, while verifying concrete graph entity equivalence,
    /// `SO(3)` alignment, real role-swap rejection, and stored proof-tree geometric integrity.
    pub(in super::super) fn recall_on_passage(
        &self,
        dual: &DualDynamicAttn,
        graph: &Graph,
        atoms: &[Atom],
        eligible: &BTreeSet<usize>,
    ) -> (Vec<ConsolidatedHit>, usize) {
        let mut cursor = RecallCursor::default();
        let (hits, status) = self.recall_on_passage_with_budget(
            dual,
            graph,
            atoms,
            eligible,
            DEFAULT_RECALL_CHECK_BUDGET,
            &mut cursor,
        );
        (hits, status.checks)
    }

    /// Resumable, budget-bounded read-only recall on the current passage.
    /// NEVER truncates leaf candidates before parent-edge verification; when `check_budget`
    /// runs out, returns `budget_exhausted = true` and `incomplete_entry_ids` so callers can
    /// resume with `cursor` instead of mistaking exhaustion for absent evidence!
    pub(in super::super) fn recall_on_passage_with_budget(
        &self,
        dual: &DualDynamicAttn,
        graph: &Graph,
        atoms: &[Atom],
        eligible: &BTreeSet<usize>,
        check_budget: usize,
        cursor: &mut RecallCursor,
    ) -> (Vec<ConsolidatedHit>, RecallStatus) {
        if self.entries.is_empty() {
            return (vec![], RecallStatus::default());
        }
        let roots: Vec<(usize, &Atom)> = atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.row.is_none() && atom_grounded_on_graph(graph, a))
            .collect();
        let mut hits = Vec::new();
        let mut budget = WitnessBudget::new(check_budget);
        let mut incomplete_entry_ids = Vec::new();

        for entry in &self.entries {
            if cursor.completed_entries.contains(&entry.id) {
                continue;
            }
            if budget.exhausted {
                incomplete_entry_ids.push(entry.id);
                continue;
            }
            if let Some(tree) = &entry.proof_tree {
                if !tree.verify_descent_tree().0 {
                    cursor.completed_entries.insert(entry.id);
                    continue;
                }
            }
            let [ba, bb] = &entry.branches;
            let roots_a: Vec<(usize, &Atom)> = roots
                .iter()
                .copied()
                .filter(|(_, r)| r.channel == ba.root_channel)
                .collect();
            let roots_b: Vec<(usize, &Atom)> = roots
                .iter()
                .copied()
                .filter(|(_, r)| r.channel == bb.root_channel)
                .collect();
            if roots_a.is_empty() || roots_b.is_empty() {
                cursor.completed_entries.insert(entry.id);
                continue;
            }
            let mut root_pairs = Vec::new();
            for &(rid_a, ra) in &roots_a {
                for &(rid_b, rb) in &roots_b {
                    if tokens_share_entity_binding(graph, None, ra.at, rb.at) {
                        root_pairs.push(((rid_a, ra), (rid_b, rb)));
                    }
                }
            }
            if root_pairs.is_empty() {
                cursor.completed_entries.insert(entry.id);
                continue;
            }
            root_pairs.sort_by_key(|&((rid_a, ra), (rid_b, rb))| {
                (atom_canon_key(ra, rid_a), atom_canon_key(rb, rid_b))
            });

            if entry.max_proof_tier >= 3 {
                let Some(tree) = &entry.proof_tree else {
                    cursor.completed_entries.insert(entry.id);
                    continue;
                };
                if tree.children.len() < 2 {
                    cursor.completed_entries.insert(entry.id);
                    continue;
                }
                let pair_cost = |s: &ConsolidatedProofStep, b: &ConsolidatedBranch| -> Option<f64> {
                    if s.channel != b.target_channel {
                        return None;
                    }
                    let rot_err = mat_diff_max(&s.rotation_to_parent, &b.rotation_to_common);
                    let axis_err = (1.0 - dot3(unit3(s.axis), unit3(b.relay_axis))).max(0.0);
                    Some(rot_err + axis_err)
                };
                let direct_cost = pair_cost(&tree.children[0], ba)
                    .zip(pair_cost(&tree.children[1], bb))
                    .map(|(a, b)| a + b);
                let swapped_cost = pair_cost(&tree.children[1], ba)
                    .zip(pair_cost(&tree.children[0], bb))
                    .map(|(a, b)| a + b);
                let (step_a, step_b, ha_seed, hb_seed) = match (direct_cost, swapped_cost) {
                    (Some(dc), Some(sc)) if sc < dc => {
                        (&tree.children[1], &tree.children[0], 3u64, 2u64)
                    }
                    (Some(_), _) => (&tree.children[0], &tree.children[1], 2u64, 3u64),
                    (None, Some(_)) => (&tree.children[1], &tree.children[0], 3u64, 2u64),
                    (None, None) => {
                        cursor.completed_entries.insert(entry.id);
                        continue;
                    }
                };
                if !is_valid_so3(&step_a.rotation_to_parent)
                    || !is_valid_so3(&step_b.rotation_to_parent)
                {
                    cursor.completed_entries.insert(entry.id);
                    continue;
                }
                for &((rid_a, ra), (rid_b, rb)) in &root_pairs {
                    if budget.exhausted {
                        break;
                    }
                    if cursor
                        .completed_root_pairs
                        .contains(&(entry.id, rid_a, rid_b))
                    {
                        continue;
                    }
                    let _ = step_a.child.visit_proof_witnesses(
                        entry.id,
                        ha_seed,
                        rid_a,
                        ra,
                        rid_a,
                        ra,
                        false,
                        dual,
                        graph,
                        atoms,
                        eligible,
                        &mut budget,
                        cursor,
                        &mut |wa, budget, cursor| {
                            let (Some(tgt_a), Some(t_row)) = (
                                atoms.get(wa.terminal_id),
                                atoms.get(wa.terminal_id).and_then(|a| a.row),
                            ) else {
                                return ControlFlow::Continue(());
                            };
                            if dot3(unit3(tgt_a.vector), ba.target_axis) < DESCENT_ALIGN_MIN {
                                return ControlFlow::Continue(());
                            }
                            let common_a =
                                unit3(mat3x3_mul_vec3(&step_a.rotation_to_parent, wa.direction));
                            let axis_a_align = dot3(common_a, entry.common_axis);
                            if axis_a_align < DESCENT_ALIGN_MIN {
                                return ControlFlow::Continue(());
                            }
                            let _ = step_b.child.visit_proof_witnesses(
                                entry.id,
                                hb_seed,
                                rid_b,
                                rb,
                                rid_b,
                                rb,
                                false,
                                dual,
                                graph,
                                atoms,
                                eligible,
                                budget,
                                cursor,
                                &mut |wb_w, _budget, cursor| {
                                    if !wa.used_ids.is_disjoint(&wb_w.used_ids) {
                                        return ControlFlow::Continue(());
                                    }
                                    let Some(tgt_b) = atoms.get(wb_w.terminal_id) else {
                                        return ControlFlow::Continue(());
                                    };
                                    if tgt_b.row != Some(t_row)
                                        || !tokens_share_entity_binding(
                                            graph,
                                            Some(t_row),
                                            tgt_a.at,
                                            tgt_b.at,
                                        )
                                        || dot3(unit3(tgt_b.vector), bb.target_axis)
                                            < DESCENT_ALIGN_MIN
                                    {
                                        return ControlFlow::Continue(());
                                    }
                                    let common_b = unit3(mat3x3_mul_vec3(
                                        &step_b.rotation_to_parent,
                                        wb_w.direction,
                                    ));
                                    let cross_align = dot3(common_a, common_b);
                                    let axis_b_align = dot3(common_b, entry.common_axis);
                                    if cross_align >= DESCENT_ALIGN_MIN
                                        && axis_b_align >= DESCENT_ALIGN_MIN
                                    {
                                        let mut covered_set = wa.used_ids.clone();
                                        covered_set.extend(wb_w.used_ids.iter().copied());
                                        if cursor.revoked_cover_sets.contains(&(
                                            entry.id,
                                            rid_a,
                                            rid_b,
                                            covered_set.clone(),
                                        )) {
                                            return ControlFlow::Continue(());
                                        }
                                        let bound = BoundProofNode::Convergent {
                                            branch_a: Box::new(wa.bound.clone()),
                                            rot_a: step_a.rotation_to_parent,
                                            branch_b: Box::new(wb_w.bound),
                                            rot_b: step_b.rotation_to_parent,
                                        };
                                        let geom_sig = bound_proof_geom_sig(&bound, atoms);
                                        if !cursor.matched_targets.insert((
                                            entry.id,
                                            rid_a,
                                            rid_b,
                                            t_row,
                                            tgt_a.at,
                                            tgt_b.at,
                                            geom_sig,
                                        )) {
                                            return ControlFlow::Continue(());
                                        }
                                        let common_axis = unit3([
                                            common_a[0] + common_b[0],
                                            common_a[1] + common_b[1],
                                            common_a[2] + common_b[2],
                                        ]);
                                        hits.push(ConsolidatedHit {
                                            consolidated_id: entry.id,
                                            root_ids: [rid_a, rid_b],
                                            target_row: t_row,
                                            branch_targets: [
                                                DescendedBranchTarget {
                                                    row: t_row,
                                                    at: tgt_a.at,
                                                    slot: tgt_a.slot,
                                                    channel: tgt_a.channel,
                                                    via_id: wa.via_id,
                                                    target_id: wa.terminal_id,
                                                },
                                                DescendedBranchTarget {
                                                    row: t_row,
                                                    at: tgt_b.at,
                                                    slot: tgt_b.slot,
                                                    channel: tgt_b.channel,
                                                    via_id: wb_w.via_id,
                                                    target_id: wb_w.terminal_id,
                                                },
                                            ],
                                            covered_relation_ids: covered_set
                                                .into_iter()
                                                .collect(),
                                            common_axis,
                                            branch_axes: [wa.direction, wb_w.direction],
                                            bound_proof: Some(bound),
                                            cross_align,
                                            role_swap_rejected: true,
                                            proof_tier: entry.max_proof_tier,
                                        });
                                        return ControlFlow::Continue(());
                                    }
                                    ControlFlow::Continue(())
                                },
                            );
                            if budget.exhausted {
                                ControlFlow::Break(())
                            } else {
                                ControlFlow::Continue(())
                            }
                        },
                    );
                    if !budget.exhausted {
                        cursor.completed_root_pairs.insert((entry.id, rid_a, rid_b));
                    }
                }
                if budget.exhausted {
                    incomplete_entry_ids.push(entry.id);
                } else {
                    cursor.completed_entries.insert(entry.id);
                }
                continue;
            }

            let mut targets_a: Vec<(usize, &Atom)> = Vec::new();
            let mut targets_b: Vec<(usize, &Atom)> = Vec::new();
            for &id in eligible {
                let Some(a) = atoms.get(id) else { continue };
                if a.row.is_none() || !atom_grounded_on_graph(graph, a) {
                    continue;
                }
                if a.channel == ba.target_channel
                    && dot3(unit3(a.vector), ba.target_axis) >= 0.45
                {
                    targets_a.push((id, a));
                }
                if a.channel == bb.target_channel
                    && dot3(unit3(a.vector), bb.target_axis) >= 0.45
                {
                    targets_b.push((id, a));
                }
            }

            targets_a.sort_by_key(|&(id, a)| atom_canon_key(a, id));
            targets_b.sort_by_key(|&(id, a)| atom_canon_key(a, id));
            let mut eligible_sorted: Vec<(usize, &Atom)> = eligible
                .iter()
                .filter_map(|&id| atoms.get(id).map(|a| (id, a)))
                .collect();
            eligible_sorted.sort_by_key(|&(id, a)| atom_canon_key(a, id));

            'outer: for &(tid_a, tgt_a) in &targets_a {
                if budget.exhausted {
                    break;
                }
                let Some(t_row) = tgt_a.row else { continue };
                for &(tid_b, tgt_b) in &targets_b {
                    if budget.exhausted {
                        break 'outer;
                    }
                    if tgt_b.row != Some(t_row) {
                        continue;
                    }
                    if !tokens_share_entity_binding(graph, Some(t_row), tgt_a.at, tgt_b.at) {
                        continue;
                    }
                    if ba.target_channel != bb.target_channel && tid_a == tid_b {
                        continue;
                    }
                    let find_all_vias =
                        |rid: usize,
                         root: &Atom,
                         via_ch: usize,
                         tid: usize,
                         tgt: &Atom,
                         budget: &mut WitnessBudget,
                         cursor: &mut RecallCursor|
                         -> Vec<(usize, &Atom, f64, Vector, bool)> {
                            let mut found = Vec::new();
                            for &(vid, via) in &eligible_sorted {
                                if budget.exhausted {
                                    break;
                                }
                                if vid == tid {
                                    continue;
                                }
                                if via.row.is_none()
                                    || via.row == tgt.row
                                    || via.channel != via_ch
                                    || !atom_grounded_on_graph(graph, via)
                                {
                                    continue;
                                }
                                let Some(m1_ok) =
                                    cached_m1(dual, rid, root, vid, via, budget, cursor)
                                else {
                                    break;
                                };
                                if !m1_ok {
                                    continue;
                                }
                                let forward = via.row < tgt.row;
                                let Some(fwd_res) = cached_m2_raw(
                                    dual,
                                    forward,
                                    via.channel,
                                    vid,
                                    via.vector,
                                    tgt.channel,
                                    tid,
                                    tgt.vector,
                                    budget,
                                    cursor,
                                ) else {
                                    break;
                                };
                                let Some((r, dir)) = fwd_res else {
                                    continue;
                                };
                                if r > 0. {
                                    let Some(rev_res) = cached_m2_raw(
                                        dual,
                                        !forward,
                                        tgt.channel,
                                        tid,
                                        tgt.vector,
                                        via.channel,
                                        vid,
                                        via.vector,
                                        budget,
                                        cursor,
                                    ) else {
                                        break;
                                    };
                                    let swapped = rev_res.map_or(0.0, |(v, _)| v);
                                    let swap_rejected = swapped < r - 1e-9;
                                    found.push((vid, via, r, unit3(dir), swap_rejected));
                                }
                            }
                            found
                        };

                    for &((rid_a, root_a), (rid_b, root_b)) in &root_pairs {
                        if budget.exhausted {
                            break 'outer;
                        }
                        let vias_a = find_all_vias(
                            rid_a,
                            root_a,
                            ba.via_channel,
                            tid_a,
                            tgt_a,
                            &mut budget,
                            cursor,
                        );
                        if vias_a.is_empty() || budget.exhausted {
                            continue;
                        }
                        let vias_b = find_all_vias(
                            rid_b,
                            root_b,
                            bb.via_channel,
                            tid_b,
                            tgt_b,
                            &mut budget,
                            cursor,
                        );
                        if vias_b.is_empty() || budget.exhausted {
                            continue;
                        }
                        for &(vid_a, via_a, _, dir_a, swap_a) in &vias_a {
                            for &(vid_b, via_b, _, dir_b, swap_b) in &vias_b {
                                if vid_a == vid_b {
                                    continue;
                                }
                                let common_a =
                                    unit3(mat3x3_mul_vec3(&ba.rotation_to_common, dir_a));
                                let common_b =
                                    unit3(mat3x3_mul_vec3(&bb.rotation_to_common, dir_b));
                                let cross_align = dot3(common_a, common_b);
                                let axis_a_align = dot3(common_a, entry.common_axis);
                                let axis_b_align = dot3(common_b, entry.common_axis);
                                let role_swap_rejected = swap_a && swap_b;
                                if cross_align >= 0.45
                                    && axis_a_align >= 0.45
                                    && axis_b_align >= 0.45
                                    && role_swap_rejected
                                {
                                    let mut covered_set = BTreeSet::from([vid_a, vid_b, tid_a]);
                                    covered_set.insert(tid_b);
                                    if cursor.revoked_cover_sets.contains(&(
                                        entry.id,
                                        rid_a,
                                        rid_b,
                                        covered_set.clone(),
                                    )) {
                                        continue;
                                    }
                                    let bound = BoundProofNode::Convergent {
                                        branch_a: Box::new(BoundProofNode::Derived {
                                            via: Box::new(BoundProofNode::Leaf { atom_id: vid_a }),
                                            via_port_rotation: None,
                                            via_channel: ba.via_channel,
                                            target: Box::new(BoundProofNode::Leaf {
                                                atom_id: tid_a,
                                            }),
                                            target_channel: ba.target_channel,
                                            forward: via_a.row < tgt_a.row,
                                        }),
                                        rot_a: ba.rotation_to_common,
                                        branch_b: Box::new(BoundProofNode::Derived {
                                            via: Box::new(BoundProofNode::Leaf { atom_id: vid_b }),
                                            via_port_rotation: None,
                                            via_channel: bb.via_channel,
                                            target: Box::new(BoundProofNode::Leaf {
                                                atom_id: tid_b,
                                            }),
                                            target_channel: bb.target_channel,
                                            forward: via_b.row < tgt_b.row,
                                        }),
                                        rot_b: bb.rotation_to_common,
                                    };
                                    let geom_sig = bound_proof_geom_sig(&bound, atoms);
                                    if !cursor.matched_targets.insert((
                                        entry.id,
                                        rid_a,
                                        rid_b,
                                        t_row,
                                        tgt_a.at,
                                        tgt_b.at,
                                        geom_sig,
                                    )) {
                                        continue;
                                    }
                                    let common_axis = unit3([
                                        common_a[0] + common_b[0],
                                        common_a[1] + common_b[1],
                                        common_a[2] + common_b[2],
                                    ]);
                                    hits.push(ConsolidatedHit {
                                        consolidated_id: entry.id,
                                        root_ids: [rid_a, rid_b],
                                        target_row: t_row,
                                        branch_targets: [
                                            DescendedBranchTarget {
                                                row: t_row,
                                                at: tgt_a.at,
                                                slot: tgt_a.slot,
                                                channel: tgt_a.channel,
                                                via_id: vid_a,
                                                target_id: tid_a,
                                            },
                                            DescendedBranchTarget {
                                                row: t_row,
                                                at: tgt_b.at,
                                                slot: tgt_b.slot,
                                                channel: tgt_b.channel,
                                                via_id: vid_b,
                                                target_id: tid_b,
                                            },
                                        ],
                                        covered_relation_ids: covered_set.into_iter().collect(),
                                        common_axis,
                                        branch_axes: [dir_a, dir_b],
                                        bound_proof: Some(bound),
                                        cross_align,
                                        role_swap_rejected,
                                        proof_tier: entry.max_proof_tier,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            if budget.exhausted {
                incomplete_entry_ids.push(entry.id);
            } else {
                cursor.completed_entries.insert(entry.id);
            }
        }
        hits.sort_by_key(|h| {
            let ra_k = atoms
                .get(h.root_ids[0])
                .map(|a| (a.row, a.at, a.channel, vec_bits(a.vector)));
            let rb_k = atoms
                .get(h.root_ids[1])
                .map(|a| (a.row, a.at, a.channel, vec_bits(a.vector)));
            let sig = h
                .bound_proof
                .as_ref()
                .map(|p| bound_proof_geom_sig(p, atoms));
            let ra_s = atoms.get(h.root_ids[0]).map(|a| a.slot);
            let rb_s = atoms.get(h.root_ids[1]).map(|a| a.slot);
            (
                (
                    h.consolidated_id,
                    h.target_row,
                    h.branch_targets[0].at,
                    h.branch_targets[1].at,
                    h.branch_targets[0].channel,
                    h.branch_targets[1].channel,
                    ra_k,
                    rb_k,
                    sig,
                ),
                (
                    ra_s,
                    rb_s,
                    h.branch_targets[0].slot,
                    h.branch_targets[1].slot,
                    h.root_ids,
                ),
            )
        });
        (
            hits,
            RecallStatus {
                checks: budget.used,
                budget_exhausted: !incomplete_entry_ids.is_empty(),
                incomplete_entry_ids,
            },
        )
    }
}
