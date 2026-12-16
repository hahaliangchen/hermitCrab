//! Unified Recursive Relation Workbench (`RelationWorkbench` / `RelationNode`).
//!
//! Unifies ALL relation tiers AND ALL six cognitive operations under ONE shared provenance DAG:
//! - Forward inference (`propose_from_workbench`)
//! - Counterfactual causal ablation (`evaluate_dag_node` — topological DAG replay!)
//! - Pre-acceptance chained recursive descent re-verification (`verify_recursive_descent`)
//! - Active premise sub-goal solving (`Pending -> Woken -> Satisfied`)
//! - Budget pause & exact resumption (`ExplorationState`)
//! - Recursive long-term consolidation (compressed interface + expandable proof tree)
//!
//! Structural invariants enforced here:
//! 1. **Orthogonal Competition vs Premise Eligibility**:
//!    - Verified / Consolidated relations set `can_compete = false` (exit duplicate competition)
//!      while keeping `can_serve_as_premise = true` (available as known premises to unlock NEW
//!      unknown competing targets via sparse existing M2 blocks — zero M1 re-checking!).
//! 2. **Exact Derivation Provenance (Zero Inference/Verification Split)**:
//!    - Every `DerivedRelation` stores its exact `DerivationOp` (upstream `via_node_id`, exact
//!      local `via_port_index` / `via_port_child_id` when coming from a multi-port higher node,
//!      actual 3D `via_input` / `target_input`, `forward`, and `output_direction`).
//!    - Counterfactual ablation replays this exact DAG topologically rather than flattening back
//!      to original leaf vectors or collapsing `ConvergentHigher` to `premises[0]`.
//! 3. **Pre-Acceptance Chained Recursive Descent Re-Verification**:
//!    - Checks true `SO(3)` (`||R^T R - I||_inf <= 1e-5` AND `|det(R) - 1| <= 1e-5`), propagates
//!      recovered directions strictly top-down (never peeking at stored child directions),
//!      re-verifies every `DerivedRelation` step against frozen `DualDynamicAttn`, checks every
//!      `local_axis_align >= 0.45`, and verifies concrete leaf `(slot, ordinal, vector)` binding
//!      on `Graph` (and `Evidence` for `RereadSplit` leaves) — NOT bare index existence!
//! 4. **Strict Anti-Circularity & Zero Confidence Inflation**:
//!    - Every node maintains its full transitive closure `ancestor_ids` and `constituent_slots`.
//!    - Convergent higher nodes supersede their two branches' premise duties symmetrically.
//! 5. **Strict 3-Stage Premise Sub-Goals (`Pending -> Woken -> Satisfied`)**:
//!    - Waking on new candidate material sets `Woken`, NEVER `Satisfied`; `Satisfied` is set
//!      ONLY after the waiting edge actually passes verification (`Verified`), otherwise it
//!      reverts cleanly to `Pending` while remembering tried triggers.
use super::*;
use crate::math3d::{mat3x3_mul_mat3x3, mat3x3_mul_vec3, mat3x3_transpose, norm3, unit3};
use serde::Serialize;

/// Unified port-aware directed edge key: `(root_id, via_id, via_port_child_id, target_id)`.
/// Keeps two distinct ports of a multi-port `ConvergentHigher` / `Consolidated` node separate
/// even when they share the same local channel!
pub(in super::super) type EdgeKey = (usize, usize, Option<usize>, usize);

/// Dedicated slot base for newly formed derived relations (`A + B -> C`, `K + L -> M`, etc.),
/// disjoint from passage (`10_000` `P#`/`PV#`/`PS#`), chunk (`20_000` `K#`), abstract (`30_000` `A#`),
/// higher (`40_000`), and visualization `Frame::Room` (`50_000`) slots (B56).
pub(in super::super) const DERIVED_GROUND_BASE: usize = 60_000;
/// Dedicated slot base for convergent higher-level relations (`G1 + G2 -> K`, `H1 + H2 -> H3`).
pub(in super::super) const HIGHER_GROUND_BASE: usize = 40_000;
/// Minimum cosine alignment required during chained top-down recursive descent re-verification.
pub(in super::super) const DESCENT_ALIGN_MIN: f64 = 0.45;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super::super) enum RelationSource {
    Original,
    Consolidated,
    RereadSplit,
    DerivedRelation,
    ConvergentHigher,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super::super) enum RelationLifecycle {
    Pending,
    MaterialOnly,
    Verified,
    Consolidated,
    Suspended,
    Falsified,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super::super) enum SubGoalStatus {
    Pending,
    Woken,
    Satisfied,
}

/// Exact recorded derivation step that created a `DerivedRelation` node.
/// Shared directly by forward chaining, topological DAG counterfactual ablation,
/// pre-acceptance recursive descent re-verification, and recursive consolidation.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct DerivationOp {
    pub(in super::super) via_node_id: usize,
    /// When `via_node` is a multi-port `ConvergentHigher` or `Consolidated` node,
    /// records the EXACT `descent_links` index & child node ID that drove this M2 step.
    pub(in super::super) via_port_index: Option<usize>,
    pub(in super::super) via_port_child_id: Option<usize>,
    /// Exact local 3D operand used on the `via` side during forward M2 relay.
    pub(in super::super) via_input: Atom,
    pub(in super::super) target_node_id: usize,
    /// Exact local 3D operand used on the `target` side during forward M2 relay.
    pub(in super::super) target_input: Atom,
    /// Relay direction (`via.row < target.row`).
    pub(in super::super) forward: bool,
    /// Derived unit 3D output direction produced by `dual.interaction(Hop::relay(forward), ...)`.
    pub(in super::super) output_direction: Vector,
}

/// Concrete bound proof-tree witness captured when a `Consolidated` shortcut is recalled on
/// the current passage. Normal inference reuses the compressed node at O(1) cost; counterfactual
/// replay (`evaluate_dag_node`) and conflict/root/ablation checks re-evaluate this exact bound
/// witness against frozen `DualDynamicAttn` and `ablated_nodes` (fail-closed if absent!).
#[derive(Clone, Debug, Serialize)]
pub(in super::super) enum BoundProofNode {
    Leaf {
        atom_id: usize,
        /// Exact bound query root atom ID for origin leaves (`require_m1 = true`); `None` for
        /// target leaves. Preserves arbitrary nested multi-root bindings (B48).
        #[serde(skip_serializing_if = "Option::is_none")]
        root_id: Option<usize>,
    },
    Derived {
        via: Box<BoundProofNode>,
        via_port_rotation: Option<Matrix>,
        via_channel: usize,
        target: Box<BoundProofNode>,
        target_channel: usize,
        forward: bool,
    },
    Convergent {
        branch_a: Box<BoundProofNode>,
        rot_a: Matrix,
        branch_b: Box<BoundProofNode>,
        rot_b: Matrix,
    },
}

/// Shared rigid `SO(3)` lift from a multi-port child's local axis back into the parent node's
/// common coordinate frame (used identically by workbench descent and consolidated proof trees, B48).
pub(in super::super) fn lift_port_axis_to_parent(
    rot_to_parent: &Matrix,
    local_axis: Vector,
) -> Vector {
    unit3(mat3x3_mul_vec3(rot_to_parent, unit3(local_axis)))
}

/// Root-bound concrete proof snapshot stored on a `RelationSource::Consolidated` node.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct ConsolidatedNodeProof {
    pub(in super::super) root_id_a: usize,
    pub(in super::super) root_a: Atom,
    pub(in super::super) root_id_b: usize,
    pub(in super::super) root_b: Atom,
    /// All distinct `(root_id, root_atom)` bindings referenced by origin leaves inside `tree`
    /// (supports arbitrary nested multi-root proof trees, B48).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in super::super) bound_roots: Vec<(usize, Atom)>,
    /// Canonical ordered root-ID tuple across origin leaves (scopes `RecallCursor` deduplication
    /// and witness revocation precisely without collapsing distinct nested root bindings).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in super::super) root_tuple: Vec<usize>,
    pub(in super::super) tree: BoundProofNode,
}

impl ConsolidatedNodeProof {
    pub(in super::super) fn all_roots(&self) -> BTreeMap<usize, Atom> {
        let mut out = BTreeMap::new();
        out.insert(self.root_id_a, self.root_a);
        out.insert(self.root_id_b, self.root_b);
        for &(rid, r) in &self.bound_roots {
            out.entry(rid).or_insert(r);
        }
        out
    }
}

/// One branch link for recursive descent back into a child relation's own local 3D space.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct DescentLink {
    pub(in super::super) child_node_id: usize,
    pub(in super::super) local_slot: usize,
    pub(in super::super) local_channel: usize,
    /// Rigid SO(3) rotation from the child's local space into this node's coordinate frame.
    pub(in super::super) rotation_to_parent: Matrix,
    /// Unit axis in the child's own local 3D space.
    pub(in super::super) local_axis: Vector,
    /// Exact originating query root binding for THIS branch (preserved across multi-root
    /// convergence and recursive replay so Branch B never inherits Branch A's root!).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in super::super) branch_root_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in super::super) branch_root: Option<Atom>,
}

/// A local 3D premise port exposed by a verified/higher node for sparse M2 chaining.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct PremisePort {
    pub(in super::super) node_id: usize,
    pub(in super::super) port_index: Option<usize>,
    pub(in super::super) port_child_id: Option<usize>,
    pub(in super::super) root_id: usize,
    pub(in super::super) root: Atom,
    pub(in super::super) premise_weight: f64,
    pub(in super::super) atom: Atom,
}

/// Unified relation node participating in the dynamic recursive workbench.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct RelationNode {
    pub(in super::super) id: usize,
    pub(in super::super) tier: usize,
    pub(in super::super) born_round: usize,
    pub(in super::super) source: RelationSource,
    pub(in super::super) status: RelationLifecycle,
    pub(in super::super) atom: Atom,
    /// Same-token, same-room occurrence index (prevents collapsing duplicate occurrences in one room).
    pub(in super::super) ordinal: usize,
    /// Exact UTF-8 byte span `(start, end)` on the sentence/query for `RereadSplit` atoms.
    pub(in super::super) split_span: Option<(usize, usize)>,
    pub(in super::super) direction: Vector,
    /// Orthogonal eligibility #1: still needs discovery/verification in competition.
    pub(in super::super) can_compete: bool,
    /// Orthogonal eligibility #2: can serve as a known premise (`via`) to unlock NEW targets.
    pub(in super::super) can_serve_as_premise: bool,
    /// Verified root anchor + weight backing this node when it serves as a known premise.
    pub(in super::super) premise_root_id: Option<usize>,
    pub(in super::super) premise_root: Option<Atom>,
    pub(in super::super) premise_weight: f64,
    /// Direct prerequisite relation node IDs (unbounded recursion depth).
    pub(in super::super) premises: Vec<usize>,
    /// Exact derivation operation for `DerivedRelation` nodes (shared by inference & verification).
    pub(in super::super) derivation: Option<DerivationOp>,
    /// Exact bound current-passage proof witness for `Consolidated` nodes (used for counterfactual
    /// ablation, root checks, and recursive descent — never treated as unconditionally true!).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in super::super) consolidated_proof: Option<ConsolidatedNodeProof>,
    /// Recursive descent links back into each constituent branch's local 3D space.
    pub(in super::super) descent_links: Vec<DescentLink>,
    /// Transitive closure of all passage ancestor node IDs (prevents cycles & double counting).
    pub(in super::super) ancestor_ids: BTreeSet<usize>,
    /// Transitive closure of constituent local slots (prevents self-slot re-entry).
    pub(in super::super) constituent_slots: BTreeSet<usize>,
    pub(in super::super) condition: String,
}

/// Active exploration sub-goal generated whenever a candidate fails with `Insufficient`.
/// Enforces a strict 3-stage lifecycle: `Pending -> Woken(trigger) -> Satisfied(verified_node)`.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct PremiseSubGoal {
    pub(in super::super) id: usize,
    pub(in super::super) waiting_edge: EdgeKey,
    pub(in super::super) needed_row: usize,
    pub(in super::super) needed_slot: usize,
    pub(in super::super) needed_at: usize,
    pub(in super::super) anchor_row: Option<usize>,
    pub(in super::super) anchor_slot: usize,
    pub(in super::super) anchor_at: usize,
    pub(in super::super) hop1_verified: bool,
    pub(in super::super) status: SubGoalStatus,
    pub(in super::super) created_round: usize,
    pub(in super::super) woken_by_node: Option<usize>,
    pub(in super::super) woken_round: Option<usize>,
    pub(in super::super) satisfied_by_node: Option<usize>,
    pub(in super::super) satisfied_round: Option<usize>,
    pub(in super::super) active_probe_attempts: usize,
    #[serde(skip)]
    pub(in super::super) tried_triggers: BTreeSet<usize>,
}

/// One verified step recorded during chained top-down recursive descent re-verification.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct RecursiveDescentStep {
    pub(in super::super) parent_node_id: usize,
    pub(in super::super) parent_tier: usize,
    pub(in super::super) child_node_id: usize,
    pub(in super::super) child_tier: usize,
    pub(in super::super) child_channel: usize,
    pub(in super::super) child_slot: usize,
    pub(in super::super) rotation_det: f64,
    pub(in super::super) orthogonality_err: f64,
    pub(in super::super) local_axis_align: f64,
    pub(in super::super) step_verified: bool,
}

/// Complete chained top-down recursive descent re-verification trace from ANY tier down to leaves.
#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct RecursiveDescentTrace {
    pub(in super::super) start_node_id: usize,
    pub(in super::super) start_tier: usize,
    pub(in super::super) max_depth_reached: usize,
    pub(in super::super) steps: Vec<RecursiveDescentStep>,
    pub(in super::super) leaf_node_ids: Vec<usize>,
    pub(in super::super) acyclic: bool,
    pub(in super::super) all_so3_valid: bool,
    pub(in super::super) all_axes_aligned: bool,
    pub(in super::super) all_derivations_reverified: bool,
    pub(in super::super) all_leaves_grounded: bool,
    /// True iff `start_node_id` and every required ancestor derivation in the workbench are
    /// currently active (unrevoked). Kept alongside `verified` so callers can tell a revoked
    /// historical trace apart from a geometrically corrupted one; `verified` requires this!
    pub(in super::super) currently_active: bool,
    pub(in super::super) verified: bool,
    pub(in super::super) reverification_checks: usize,
}

/// Snapshot summary of the dynamic workbench attached to `ExplorationReport`.
#[derive(Clone, Debug, Default, Serialize)]
pub(in super::super) struct WorkbenchSnapshot {
    pub(in super::super) total_nodes: usize,
    pub(in super::super) original_nodes: usize,
    pub(in super::super) reread_split_nodes: usize,
    pub(in super::super) derived_nodes: usize,
    pub(in super::super) higher_nodes: usize,
    pub(in super::super) consolidated_nodes: usize,
    pub(in super::super) max_tier: usize,
    pub(in super::super) active_premises_count: usize,
    pub(in super::super) subgoals_created: usize,
    pub(in super::super) subgoals_woken: usize,
    pub(in super::super) subgoals_satisfied: usize,
    pub(in super::super) wakeups_triggered: usize,
    pub(in super::super) active_subgoal_probes: usize,
    /// Preserved unfinished state when stopped by budget (zero on natural exhaustion).
    pub(in super::super) unfinished_competing_count: usize,
    pub(in super::super) unfinished_suspended_count: usize,
    pub(in super::super) unfinished_subgoals_count: usize,
    pub(in super::super) nodes: Vec<RelationNode>,
    pub(in super::super) subgoals: Vec<PremiseSubGoal>,
}

/// Dynamic recursive relation workbench governing the entire exploration loop.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct RelationWorkbench {
    pub(in super::super) nodes: Vec<RelationNode>,
    pub(in super::super) subgoals: Vec<PremiseSubGoal>,
    pub(in super::super) wakeups_triggered: usize,
    pub(in super::super) active_subgoal_probes: usize,
    /// Deduplicates newly injected reread-split atoms by `(row, start, end, slot, ordinal, channel)`.
    seen_split_keys: BTreeSet<(Option<usize>, usize, usize, usize, usize, usize)>,
    /// Prevents duplicate derived nodes for the exact same `(via_node_id, via_port_child_id, target_node_id)`.
    derived_edges: BTreeMap<(usize, Option<usize>, usize), usize>,
    /// Active consolidated coverers per lower-level node (`covered_id -> set of active consolidated node_ids`).
    /// A covered lower node returns to `Pending` (`can_compete = true`) ONLY when its LAST active coverer is revoked!
    active_coverers: BTreeMap<usize, BTreeSet<usize>>,
}

/// Transparently separated result of topological DAG replay (`evaluate_dag_node`):
/// - `nomination_weight`: raw bilinear relay product (`M1 * gate * M2`, chained verbatim via
///   `prev_nom * gate * M2`), matching `propose_from_workbench` without conflating `ReLU²` gating.
/// - `causal_activation`: `DualDynamicAttn`-gated L1->L2 response starting from
///   `ReLU²(base[row] + M1 - tau1)` and chained via `prev_act * gate * M2`.
/// - `nomination_matches_forward`: true iff unablated replayed `nomination_weight` matches the
///   node's recorded `premise_weight` within tight floating-point tolerance (`1e-6`).
/// - `currently_active`: true iff the node and all required ancestor derivations are currently
///   unrevoked in the workbench (separates historical operator replay from current eligibility!).
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct DagReplay {
    pub(in super::super) nomination_weight: f64,
    pub(in super::super) causal_activation: f64,
    pub(in super::super) direction: Option<Vector>,
    pub(in super::super) nomination_matches_forward: bool,
    pub(in super::super) currently_active: bool,
    pub(in super::super) checks: usize,
}

pub(in super::super) fn mat3x3_det(m: &Matrix) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Infinity-norm deviation `max_{i,j} |(R^T R - I)_{i,j}|`.
pub(in super::super) fn so3_orthogonality_err(m: &Matrix) -> f64 {
    let mt = mat3x3_transpose(m);
    let prod = mat3x3_mul_mat3x3(&mt, m);
    let mut max_err = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (prod[i][j] - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

/// True rigid `SO(3)` validation: BOTH `R^T R = I` AND `det(R) = +1`.
pub(in super::super) fn is_valid_so3(m: &Matrix) -> bool {
    let det = mat3x3_det(m);
    let orth = so3_orthogonality_err(m);
    det.is_finite() && orth.is_finite() && (det - 1.0).abs() <= 1e-5 && orth <= 1e-5
}

fn identity_mat() -> Matrix {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn relu2_scalar(x: f64) -> f64 {
    if x > 0.0 {
        x * x
    } else {
        0.0
    }
}

impl RelationWorkbench {
    /// Initialize the workbench with the initial passage/question atoms (all `tier = 0`).
    /// Original query atoms (`row == None`) serve as root anchors; original passage atoms
    /// start in `Pending` state with `can_compete = true, can_serve_as_premise = false`.
    pub(in super::super) fn from_initial_atoms(atoms: &[Atom]) -> Self {
        let mut nodes = Vec::with_capacity(atoms.len());
        for (id, &atom) in atoms.iter().enumerate() {
            let is_passage = atom.row.is_some();
            let ordinal = atoms[..id]
                .iter()
                .filter(|a| a.row == atom.row && a.at == atom.at && a.slot == atom.slot)
                .count();
            nodes.push(RelationNode {
                id,
                tier: 0,
                born_round: 0,
                source: RelationSource::Original,
                status: if is_passage {
                    RelationLifecycle::Pending
                } else {
                    RelationLifecycle::Verified
                },
                atom,
                ordinal,
                split_span: None,
                direction: unit3(atom.vector),
                can_compete: is_passage,
                can_serve_as_premise: false,
                premise_root_id: None,
                premise_root: None,
                premise_weight: 0.0,
                premises: Vec::new(),
                derivation: None,
                consolidated_proof: None,
                descent_links: Vec::new(),
                ancestor_ids: BTreeSet::new(),
                constituent_slots: BTreeSet::from([atom.slot]),
                condition: if is_passage {
                    "original_passage".to_owned()
                } else {
                    "query_root".to_owned()
                },
            });
        }
        Self {
            nodes,
            subgoals: Vec::new(),
            wakeups_triggered: 0,
            active_subgoal_probes: 0,
            seen_split_keys: BTreeSet::new(),
            derived_edges: BTreeMap::new(),
            active_coverers: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(in super::super) fn internal_indices_eq(&self, other: &Self) -> bool {
        self.seen_split_keys == other.seen_split_keys
            && self.derived_edges == other.derived_edges
            && self.active_coverers == other.active_coverers
            && self.wakeups_triggered == other.wakeups_triggered
            && self.active_subgoal_probes == other.active_subgoal_probes
    }

    pub(in super::super) fn root_nodes(&self) -> Vec<(usize, Atom)> {
        self.nodes
            .iter()
            .filter(|n| n.atom.row.is_none())
            .map(|n| (n.id, n.atom))
            .collect()
    }

    pub(in super::super) fn competing_node_ids(&self) -> BTreeSet<usize> {
        self.nodes
            .iter()
            .filter(|n| n.can_compete && n.atom.row.is_some())
            .map(|n| n.id)
            .collect()
    }

    /// Single authoritative active-proof predicate separating historical derivations from currently
    /// valid justifications: returns `true` iff `node_id` is unrevoked AND every required ancestor
    /// derivation (`via_node_id` / `target_node_id` / `descent_links`) is also currently active.
    pub(in super::super) fn is_node_currently_active(&self, node_id: usize) -> bool {
        let mut visiting = BTreeSet::new();
        self.is_node_active_rec(node_id, &mut visiting)
    }

    fn is_node_active_rec(&self, node_id: usize, visiting: &mut BTreeSet<usize>) -> bool {
        let Some(n) = self.nodes.get(node_id) else {
            return false;
        };
        if !visiting.insert(node_id) {
            return false;
        }
        let ok = match n.source {
            // Original / split leaf atoms remain usable by alternative edges even if one incoming
            // edge was previously marked via `mark_edge_falsified` (edge-level exclusion governs).
            RelationSource::Original | RelationSource::RereadSplit => true,
            RelationSource::Consolidated => {
                n.status == RelationLifecycle::Consolidated
                    && n.can_serve_as_premise
                    && n.consolidated_proof.is_some()
            }
            RelationSource::DerivedRelation => {
                n.status != RelationLifecycle::Falsified
                    && n.derivation.as_ref().is_some_and(|op| {
                        self.is_node_active_rec(op.via_node_id, visiting)
                            && self.is_node_active_rec(op.target_node_id, visiting)
                    })
            }
            RelationSource::ConvergentHigher => {
                n.status != RelationLifecycle::Falsified
                    && !n.descent_links.is_empty()
                    && n.descent_links
                        .iter()
                        .all(|l| self.is_node_active_rec(l.child_node_id, visiting))
            }
        };
        visiting.remove(&node_id);
        ok
    }

    /// Expose all local 3D premise ports for every node currently eligible to serve as a
    /// verified premise (`can_serve_as_premise && !can_compete && is_node_currently_active`).
    /// - Derived / 1-hop verified nodes expose their own local channel & derived direction.
    /// - ConvergentHigher / Consolidated nodes descend symmetrically via `R_b^T * common_axis`
    ///   into EACH branch's own independent local channel, preserving exact `(port_index, port_child_id)`.
    pub(in super::super) fn active_premise_ports(&self) -> Vec<PremisePort> {
        let mut ports = Vec::new();
        for node in &self.nodes {
            if !node.can_serve_as_premise
                || node.can_compete
                || node.atom.row.is_none()
                || !self.is_node_currently_active(node.id)
            {
                continue;
            }
            let (Some(root_id), Some(root)) = (node.premise_root_id, node.premise_root) else {
                continue;
            };
            if node.premise_weight <= 0.0 {
                continue;
            }
            match node.source {
                RelationSource::ConvergentHigher | RelationSource::Consolidated => {
                    // Expose EVERY distinct `(child_node_id, local_channel)` port — NEVER collapse
                    // two branches sharing the same channel with different rotated directions!
                    let mut seen_port = BTreeSet::new();
                    for (p_idx, link) in node.descent_links.iter().enumerate() {
                        if !seen_port.insert((link.child_node_id, link.local_channel)) {
                            continue;
                        }
                        if !is_valid_so3(&link.rotation_to_parent) {
                            continue;
                        }
                        let inv_rot = mat3x3_transpose(&link.rotation_to_parent);
                        let descended = unit3(mat3x3_mul_vec3(&inv_rot, node.direction));
                        if norm3(descended) <= 1e-9 {
                            continue;
                        }
                        let child_at = self
                            .nodes
                            .get(link.child_node_id)
                            .map_or(node.atom.at, |c| c.atom.at);
                        let (port_root_id, port_root) = link
                            .branch_root_id
                            .zip(link.branch_root)
                            .or_else(|| {
                                self.nodes
                                    .get(link.child_node_id)
                                    .and_then(|c| c.premise_root_id.zip(c.premise_root))
                            })
                            .unwrap_or((root_id, root));
                        ports.push(PremisePort {
                            node_id: node.id,
                            port_index: Some(p_idx),
                            port_child_id: Some(link.child_node_id),
                            root_id: port_root_id,
                            root: port_root,
                            premise_weight: node.premise_weight,
                            atom: Atom {
                                row: node.atom.row,
                                at: child_at,
                                slot: node.atom.slot,
                                channel: link.local_channel,
                                vector: descended,
                            },
                        });
                    }
                }
                _ => {
                    ports.push(PremisePort {
                        node_id: node.id,
                        port_index: None,
                        port_child_id: None,
                        root_id,
                        root,
                        premise_weight: node.premise_weight,
                        atom: Atom {
                            row: node.atom.row,
                            at: node.atom.at,
                            slot: node.atom.slot,
                            channel: node.atom.channel,
                            vector: node.direction,
                        },
                    });
                }
            }
        }
        ports
    }

    /// Check whether `node_id` is an already-verified premise (so Hop 1 `root -> via` is backed
    /// by a verified premise chain rather than needing a redundant flat 1-hop room match).
    pub(in super::super) fn is_verified_premise(&self, node_id: usize) -> bool {
        self.nodes.get(node_id).is_some_and(|n| {
            n.can_serve_as_premise
                && matches!(
                    n.status,
                    RelationLifecycle::Verified | RelationLifecycle::Consolidated
                )
        })
    }

    /// Retire a competing node from duplicate competition after 1-hop verification while
    /// promoting it to a verified premise.
    pub(in super::super) fn mark_verified_direct(
        &mut self,
        node_id: usize,
        root_id: usize,
        root: Atom,
        weight: f64,
        direction: Vector,
    ) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            n.status = RelationLifecycle::Verified;
            n.can_compete = false;
            n.can_serve_as_premise = true;
            n.premise_root_id = Some(root_id);
            n.premise_root = Some(root);
            n.premise_weight = weight;
            n.direction = unit3(direction);
            n.condition = "verified_1hop".to_owned();
        }
    }

    /// Retire constituent competing operands after a verified 2-hop / chained derivation and
    /// insert the newly verified `DerivedRelation` node storing its exact `DerivationOp`
    /// (`can_compete = false`, `can_serve_as_premise = true`).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn record_verified_derivation(
        &mut self,
        round: usize,
        root_id: usize,
        root: Atom,
        via_node_id: usize,
        via_port_index: Option<usize>,
        via_port_child_id: Option<usize>,
        via_input: Atom,
        target_node_id: usize,
        target_input: Atom,
        forward: bool,
        direction: Vector,
        weight: f64,
        condition: String,
    ) -> usize {
        let edge_key = (via_node_id, via_port_child_id, target_node_id);
        if let Some(&existing) = self.derived_edges.get(&edge_key) {
            return existing;
        }
        // Exit duplicate competition on the just-verified competing operands.
        if let Some(v) = self.nodes.get_mut(via_node_id) {
            if v.can_compete {
                v.can_compete = false;
                v.status = RelationLifecycle::Verified;
            }
        }
        if let Some(t) = self.nodes.get_mut(target_node_id) {
            t.can_compete = false;
            t.status = RelationLifecycle::Verified;
        }

        let via_node = self.nodes[via_node_id].clone();
        let target_node = self.nodes[target_node_id].clone();
        let id = self.nodes.len();
        let tier = 1 + via_node.tier.max(target_node.tier);

        let mut ancestor_ids = BTreeSet::new();
        ancestor_ids.insert(via_node_id);
        ancestor_ids.insert(target_node_id);
        ancestor_ids.extend(via_node.ancestor_ids.iter().copied());
        ancestor_ids.extend(target_node.ancestor_ids.iter().copied());

        let mut constituent_slots = BTreeSet::new();
        constituent_slots.insert(via_node.atom.slot);
        constituent_slots.insert(target_node.atom.slot);
        constituent_slots.extend(via_node.constituent_slots.iter().copied());
        constituent_slots.extend(target_node.constituent_slots.iter().copied());

        let dir_u = unit3(direction);
        let derived_slot = DERIVED_GROUND_BASE + id;
        let descent_links = vec![
            DescentLink {
                child_node_id: via_node_id,
                local_slot: via_input.slot,
                local_channel: via_input.channel,
                rotation_to_parent: identity_mat(),
                local_axis: unit3(via_input.vector),
                branch_root_id: Some(root_id),
                branch_root: Some(root),
            },
            DescentLink {
                child_node_id: target_node_id,
                local_slot: target_input.slot,
                local_channel: target_input.channel,
                rotation_to_parent: identity_mat(),
                local_axis: unit3(target_input.vector),
                branch_root_id: None,
                branch_root: None,
            },
        ];

        self.nodes.push(RelationNode {
            id,
            tier,
            born_round: round,
            source: RelationSource::DerivedRelation,
            status: RelationLifecycle::Verified,
            atom: Atom {
                row: target_node.atom.row,
                at: target_node.atom.at,
                slot: derived_slot,
                channel: target_node.atom.channel,
                vector: dir_u,
            },
            ordinal: 0,
            split_span: None,
            direction: dir_u,
            can_compete: false,
            can_serve_as_premise: true,
            premise_root_id: Some(root_id),
            premise_root: Some(root),
            premise_weight: weight,
            premises: vec![via_node_id, target_node_id],
            derivation: Some(DerivationOp {
                via_node_id,
                via_port_index,
                via_port_child_id,
                via_input,
                target_node_id,
                target_input,
                forward,
                output_direction: dir_u,
            }),
            consolidated_proof: None,
            descent_links,
            ancestor_ids,
            constituent_slots,
            condition,
        });
        self.derived_edges.insert(edge_key, id);
        id
    }

    /// Promote a just-retired original/split `via` node whose Hop-1 (`root -> via`) was verified
    /// into a reusable premise (keeping `can_compete = false`) so deferred targets on the same
    /// `via` (e.g., extra same-token occurrences past `MAX_CANDIDATES_PER_ROUND`) are never stranded.
    pub(in super::super) fn promote_via_premise(
        &mut self,
        via_node_id: usize,
        root_id: usize,
        root: Atom,
        first_weight: f64,
    ) -> bool {
        if first_weight <= 0.0 {
            return false;
        }
        if let Some(v) = self.nodes.get_mut(via_node_id) {
            if matches!(v.source, RelationSource::Original | RelationSource::RereadSplit)
                && !v.can_serve_as_premise
                && !v.can_compete
            {
                v.can_serve_as_premise = true;
                v.premise_root_id = Some(root_id);
                v.premise_root = Some(root);
                v.premise_weight = first_weight;
                return true;
            }
        }
        false
    }

    /// Inject a newly uncovered reread-split 3D atom directly into the dynamic workbench so it
    /// becomes a first-class competing operand in Round `k + 1`.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn inject_reread_split_atom(
        &mut self,
        round: usize,
        row: Option<usize>,
        start: usize,
        end: usize,
        at: usize,
        slot: usize,
        ordinal: usize,
        channel: usize,
        vector: Vector,
    ) -> Option<usize> {
        let key = (row, start, end, slot, ordinal, channel);
        if !self.seen_split_keys.insert(key) {
            return None;
        }
        let id = self.nodes.len();
        let is_passage = row.is_some();
        let atom = Atom {
            row,
            at,
            slot,
            channel,
            vector,
        };
        self.nodes.push(RelationNode {
            id,
            tier: 0,
            born_round: round,
            source: RelationSource::RereadSplit,
            status: if is_passage {
                RelationLifecycle::Pending
            } else {
                RelationLifecycle::Verified
            },
            atom,
            ordinal,
            split_span: Some((start, end)),
            direction: unit3(vector),
            can_compete: is_passage,
            can_serve_as_premise: false,
            premise_root_id: None,
            premise_root: None,
            premise_weight: 0.0,
            premises: Vec::new(),
            derivation: None,
            consolidated_proof: None,
            descent_links: Vec::new(),
            ancestor_ids: BTreeSet::new(),
            constituent_slots: BTreeSet::from([slot]),
            condition: format!("reread_split@r{round}"),
        });
        Some(id)
    }

    /// Insert a strictly verified convergent higher-level relation (`G1 + G2 -> K`, `M + M2 -> N`)
    /// as a uniform `RelationNode` with unbounded recursion tier and permanent premise eligibility.
    /// Both constituent branches are stored symmetrically and superseded from duplicate premise duty.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn record_convergent_higher(
        &mut self,
        round: usize,
        higher_id: usize,
        root_id_a: usize,
        root_a: Atom,
        root_id_b: usize,
        root_b: Atom,
        branch_a_node_id: usize,
        branch_b_node_id: usize,
        target_row: usize,
        target_at: usize,
        common_axis: Vector,
        rot_a_to_common: Matrix,
        rot_b_to_common: Matrix,
        local_axis_a: Vector,
        local_axis_b: Vector,
        weight: f64,
    ) -> usize {
        let a_node = self.nodes[branch_a_node_id].clone();
        let b_node = self.nodes[branch_b_node_id].clone();
        // Supersede the two constituent branches' individual premise duty so the higher-level
        // synthesis cleanly takes over both descended local ports without duplicate voting!
        if let Some(na) = self.nodes.get_mut(branch_a_node_id) {
            na.can_serve_as_premise = false;
        }
        if let Some(nb) = self.nodes.get_mut(branch_b_node_id) {
            nb.can_serve_as_premise = false;
        }
        let id = self.nodes.len();
        let tier = 1 + a_node.tier.max(b_node.tier);

        let mut ancestor_ids = BTreeSet::new();
        ancestor_ids.insert(branch_a_node_id);
        ancestor_ids.insert(branch_b_node_id);
        ancestor_ids.extend(a_node.ancestor_ids.iter().copied());
        ancestor_ids.extend(b_node.ancestor_ids.iter().copied());

        let mut constituent_slots = BTreeSet::new();
        constituent_slots.insert(a_node.atom.slot);
        constituent_slots.insert(b_node.atom.slot);
        constituent_slots.extend(a_node.constituent_slots.iter().copied());
        constituent_slots.extend(b_node.constituent_slots.iter().copied());

        let (eff_rid_a, eff_root_a) = a_node
            .premise_root_id
            .zip(a_node.premise_root)
            .unwrap_or((root_id_a, root_a));
        let (eff_rid_b, eff_root_b) = b_node
            .premise_root_id
            .zip(b_node.premise_root)
            .unwrap_or((root_id_b, root_b));
        let dedicated_slot = HIGHER_GROUND_BASE + higher_id;
        let descent_links = vec![
            DescentLink {
                child_node_id: branch_a_node_id,
                local_slot: a_node.atom.slot,
                local_channel: a_node.atom.channel,
                rotation_to_parent: rot_a_to_common,
                local_axis: unit3(local_axis_a),
                branch_root_id: Some(eff_rid_a),
                branch_root: Some(eff_root_a),
            },
            DescentLink {
                child_node_id: branch_b_node_id,
                local_slot: b_node.atom.slot,
                local_channel: b_node.atom.channel,
                rotation_to_parent: rot_b_to_common,
                local_axis: unit3(local_axis_b),
                branch_root_id: Some(eff_rid_b),
                branch_root: Some(eff_root_b),
            },
        ];

        self.nodes.push(RelationNode {
            id,
            tier,
            born_round: round,
            source: RelationSource::ConvergentHigher,
            status: RelationLifecycle::Verified,
            atom: Atom {
                row: Some(target_row),
                at: target_at,
                slot: dedicated_slot,
                channel: a_node.atom.channel,
                vector: unit3(common_axis),
            },
            ordinal: 0,
            split_span: None,
            direction: unit3(common_axis),
            can_compete: false,
            can_serve_as_premise: true,
            premise_root_id: Some(eff_rid_a),
            premise_root: Some(eff_root_a),
            premise_weight: weight,
            premises: vec![branch_a_node_id, branch_b_node_id],
            derivation: None,
            consolidated_proof: None,
            descent_links,
            ancestor_ids,
            constituent_slots,
            condition: format!("convergent_higher#{higher_id}"),
        });
        id
    }

    /// Compute the exact current-passage `(nomination_weight, causal_activation, common_axis, checks)`
    /// of a recalled consolidated proof witness using the SAME `eval_bound_proof` helper and
    /// `base_scores` as counterfactual replay (B47: separates nomination strength from whether all
    /// required branches are causally active on the current passage before permitting takeover!).
    pub(in super::super) fn compute_consolidated_weight(
        &self,
        proof: &ConsolidatedNodeProof,
        dual: &DualDynamicAttn,
        base_scores: &[f64],
        q_lex_seq: &[Vector],
    ) -> (f64, f64, Option<Vector>, usize) {
        if !matches!(proof.tree, BoundProofNode::Convergent { .. }) {
            return (0.0, 0.0, None, 0);
        }
        let mut q_gate = ActiveDVec::default();
        q_gate.lex_seq = q_lex_seq.to_vec();
        let gates = dual.intent(&q_gate);
        let empty = BTreeSet::new();
        let resolved_roots: BTreeMap<usize, Option<Atom>> = proof
            .all_roots()
            .into_iter()
            .map(|(rid, r)| (rid, Some(r)))
            .collect();
        let mut checks = 0usize;
        match self.eval_bound_proof(
            &proof.tree,
            dual,
            base_scores,
            gates,
            &resolved_roots,
            false,
            &empty,
            &mut checks,
        ) {
            Some((nom, act, dir)) => (nom, act, Some(dir), checks),
            None => (0.0, 0.0, None, checks),
        }
    }

    /// Insert a read-only consolidated hit from `ConsolidatedBank`, preserving its true
    /// recursive tier, exact bound proof witness, and actual current-passage `premise_weight`
    /// while retiring covered lower nodes from duplicate competition.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn record_consolidated_hit(
        &mut self,
        consolidated_id: usize,
        proof_tier: usize,
        root_id: usize,
        root: Atom,
        target_row: usize,
        target_at: usize,
        common_axis: Vector,
        premise_weight: f64,
        covered_ids: &[usize],
        descent_links: Vec<DescentLink>,
        consolidated_proof: Option<ConsolidatedNodeProof>,
    ) -> usize {
        let id = self.nodes.len();
        let mut ancestor_ids = BTreeSet::new();
        let mut constituent_slots = BTreeSet::new();
        for &cid in covered_ids {
            ancestor_ids.insert(cid);
            if let Some(n) = self.nodes.get_mut(cid) {
                n.can_compete = false;
                if n.status != RelationLifecycle::Verified {
                    n.status = RelationLifecycle::Consolidated;
                    self.active_coverers.entry(cid).or_default().insert(id);
                }
                constituent_slots.insert(n.atom.slot);
                constituent_slots.extend(n.constituent_slots.iter().copied());
            }
        }
        let primary_ch = descent_links.first().map_or(0, |l| l.local_channel);
        self.nodes.push(RelationNode {
            id,
            tier: proof_tier.max(2),
            born_round: 0,
            source: RelationSource::Consolidated,
            status: RelationLifecycle::Consolidated,
            atom: Atom {
                row: Some(target_row),
                at: target_at,
                slot: HIGHER_GROUND_BASE + consolidated_id,
                channel: primary_ch,
                vector: unit3(common_axis),
            },
            ordinal: 0,
            split_span: None,
            direction: unit3(common_axis),
            can_compete: false,
            can_serve_as_premise: premise_weight > 0.0 && consolidated_proof.is_some(),
            premise_root_id: Some(root_id),
            premise_root: Some(root),
            premise_weight,
            premises: covered_ids.to_vec(),
            derivation: None,
            consolidated_proof,
            descent_links,
            ancestor_ids,
            constituent_slots,
            condition: format!("consolidated#{consolidated_id}"),
        });
        id
    }

    /// Cascade `Falsified` to any `DerivedRelation` or `ConvergentHigher` whose required ancestor
    /// is no longer currently active, and restore each affected `Original` / `RereadSplit` passage
    /// leaf to `Pending` (`can_compete = true`) ONLY when NO remaining active proof justifies it!
    pub(in super::super) fn sync_active_dependents(&mut self) -> Vec<usize> {
        let mut newly_revoked = Vec::new();
        let mut candidate_leaves = BTreeSet::new();
        loop {
            let mut changed = false;
            for idx in 0..self.nodes.len() {
                let is_compound = matches!(
                    self.nodes[idx].source,
                    RelationSource::DerivedRelation | RelationSource::ConvergentHigher
                );
                if is_compound
                    && self.nodes[idx].status != RelationLifecycle::Falsified
                    && !self.is_node_currently_active(idx)
                {
                    if let Some(op) = &self.nodes[idx].derivation {
                        candidate_leaves.insert(op.target_node_id);
                    }
                    self.nodes[idx].can_serve_as_premise = false;
                    self.nodes[idx].status = RelationLifecycle::Falsified;
                    newly_revoked.push(idx);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let _ = newly_revoked;
        self.restore_orphaned_leaves(&candidate_leaves)
    }

    fn restore_orphaned_leaves(&mut self, candidate_leaves: &BTreeSet<usize>) -> Vec<usize> {
        let mut restored = Vec::new();
        for &cid in candidate_leaves {
            if self.active_coverers.contains_key(&cid) {
                continue;
            }
            let Some(child) = self.nodes.get(cid) else {
                continue;
            };
            if child.atom.row.is_none()
                || !matches!(
                    child.source,
                    RelationSource::Original | RelationSource::RereadSplit
                )
                || child.condition == "verified_1hop"
            {
                continue;
            }
            if !matches!(
                child.status,
                RelationLifecycle::Verified | RelationLifecycle::Consolidated
            ) {
                continue;
            }
            let justified_by_active_derived = (0..self.nodes.len()).any(|idx| {
                let n = &self.nodes[idx];
                n.source == RelationSource::DerivedRelation
                    && n.status != RelationLifecycle::Falsified
                    && n.derivation
                        .as_ref()
                        .is_some_and(|op| op.target_node_id == cid || op.via_node_id == cid)
                    && self.is_node_currently_active(idx)
            });
            if !justified_by_active_derived {
                let child_mut = &mut self.nodes[cid];
                child_mut.status = RelationLifecycle::Pending;
                child_mut.can_compete = true;
                child_mut.can_serve_as_premise = false;
                restored.push(cid);
            }
        }
        restored
    }

    /// **Workbench-only** revocation of a consolidated shortcut (e.g. upon invalidated premise).
    ///
    /// Cascades `Falsified` to any downstream `DerivedRelation` or `ConvergentHigher` that depended
    /// on `node_id`, and restores each affected lower-level leaf node to active competition
    /// (`can_compete = true`) ONLY when NO other active `Consolidated` or `DerivedRelation` proof
    /// still covers/justifies it.
    ///
    /// # Contract
    /// This method mutates **only** `RelationWorkbench`. It does **not** update
    /// `ExplorationState::recall_cursor`, `recall_budget_exhausted`,
    /// `incomplete_recall_entry_ids`, `verified_ids`, or `termination`, so it does **not**
    /// reopen warm-cache recall for identical-geometry sibling leaves. Callers holding an
    /// `ExplorationState` MUST call `ExplorationState::revoke_consolidated` instead; visibility is
    /// restricted to `pub(super)` (`inference` internals and workbench unit tests).
    pub(super) fn revoke_consolidated_node(&mut self, node_id: usize) -> Vec<usize> {
        let covered = match self.nodes.get_mut(node_id) {
            Some(n)
                if n.source == RelationSource::Consolidated
                    && n.status == RelationLifecycle::Consolidated =>
            {
                n.can_serve_as_premise = false;
                n.status = RelationLifecycle::Falsified;
                n.premises.clone()
            }
            _ => return Vec::new(),
        };
        let mut candidate_leaves: BTreeSet<usize> = BTreeSet::new();
        for cid in covered {
            let still_covered = if let Some(coverers) = self.active_coverers.get_mut(&cid) {
                coverers.remove(&node_id);
                if coverers.is_empty() {
                    self.active_coverers.remove(&cid);
                    false
                } else {
                    true
                }
            } else {
                false
            };
            if !still_covered {
                candidate_leaves.insert(cid);
            }
        }
        let mut restored = self.sync_active_dependents();
        let restored_set: BTreeSet<usize> = restored.iter().copied().collect();
        for cid in self.restore_orphaned_leaves(&candidate_leaves) {
            if !restored_set.contains(&cid) {
                restored.push(cid);
            }
        }
        restored.sort_unstable();
        restored
    }

    /// Track non-final lifecycle states cleanly without disabling competition on alternative edges.
    pub(in super::super) fn mark_material_only(&mut self, node_id: usize) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            if n.status == RelationLifecycle::Pending {
                n.status = RelationLifecycle::MaterialOnly;
            }
        }
    }

    pub(in super::super) fn mark_edge_suspended(&mut self, node_id: usize) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            if n.status == RelationLifecycle::Pending {
                n.status = RelationLifecycle::Suspended;
            }
        }
    }

    pub(in super::super) fn mark_edge_falsified(&mut self, node_id: usize) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            if n.status == RelationLifecycle::Pending {
                n.status = RelationLifecycle::Falsified;
            }
        }
    }

    /// Register an active premise sub-goal when a candidate edge fails with `Insufficient`.
    /// If the edge was previously `Woken` and still failed, cleanly reverts it to `Pending`!
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn register_subgoal(
        &mut self,
        round: usize,
        waiting_edge: EdgeKey,
        needed_row: usize,
        needed_slot: usize,
        needed_at: usize,
        anchor_row: Option<usize>,
        anchor_slot: usize,
        anchor_at: usize,
        hop1_verified: bool,
    ) -> bool {
        if let Some(existing) = self
            .subgoals
            .iter_mut()
            .find(|sg| sg.waiting_edge == waiting_edge && sg.status != SubGoalStatus::Satisfied)
        {
            // Woken re-evaluation failed again -> revert cleanly to Pending (never mark Satisfied!).
            existing.status = SubGoalStatus::Pending;
            existing.needed_row = needed_row;
            existing.needed_slot = needed_slot;
            existing.needed_at = needed_at;
            existing.anchor_row = anchor_row;
            existing.anchor_slot = anchor_slot;
            existing.anchor_at = anchor_at;
            existing.hop1_verified = hop1_verified;
            return false;
        }
        let id = self.subgoals.len();
        self.subgoals.push(PremiseSubGoal {
            id,
            waiting_edge,
            needed_row,
            needed_slot,
            needed_at,
            anchor_row,
            anchor_slot,
            anchor_at,
            hop1_verified,
            status: SubGoalStatus::Pending,
            created_round: round,
            woken_by_node: None,
            woken_round: None,
            satisfied_by_node: None,
            satisfied_round: None,
            active_probe_attempts: 0,
            tried_triggers: BTreeSet::new(),
        });
        true
    }

    /// Mark a waiting sub-goal as truly `Satisfied` ONLY AFTER its waiting edge passes verification!
    pub(in super::super) fn mark_subgoal_satisfied(
        &mut self,
        round: usize,
        waiting_edge: EdgeKey,
        verified_node_id: usize,
    ) {
        for sg in &mut self.subgoals {
            if sg.waiting_edge == waiting_edge && sg.status != SubGoalStatus::Satisfied {
                sg.status = SubGoalStatus::Satisfied;
                sg.satisfied_by_node = Some(verified_node_id);
                sg.satisfied_round = Some(round);
            }
        }
    }

    /// Seed already-seen trigger node IDs on a sub-goal (e.g., an edge's own unlinked split
    /// during `MaterialOnly`) so it won't self-wake redundantly while staying open for any NEW
    /// genuinely distinct evidence arriving later!
    pub(in super::super) fn seed_subgoal_tried_triggers(
        &mut self,
        waiting_edge: EdgeKey,
        node_ids: &[usize],
    ) {
        for sg in &mut self.subgoals {
            if sg.waiting_edge == waiting_edge && sg.status != SubGoalStatus::Satisfied {
                sg.tried_triggers.extend(node_ids.iter().copied());
            }
        }
    }

    pub(in super::super) fn has_unprobed_pending_subgoal(&self) -> bool {
        self.subgoals
            .iter()
            .any(|sg| sg.status == SubGoalStatus::Pending && sg.active_probe_attempts == 0)
    }

    /// Exact waiting edges whose `PremiseSubGoal` is currently `Woken` (B62: never hoist an
    /// entire row just because a `Pending` dead edge targets that row).
    pub(in super::super) fn woken_subgoal_edges(&self) -> BTreeSet<EdgeKey> {
        self.subgoals
            .iter()
            .filter(|sg| sg.status == SubGoalStatus::Woken)
            .map(|sg| sg.waiting_edge)
            .collect()
    }

    /// Check newly arrived workbench nodes against all `Pending` `PremiseSubGoal`s, transitioning
    /// matches to `Woken` (NOT `Satisfied`!) and returning every suspended edge to re-evaluate.
    /// B62: Only wake a sub-goal when the node can actually alter its missing guard:
    /// 1) a `RereadSplit` atom on `(sg.needed_row, sg.needed_at)` or `(sg.anchor_row, sg.anchor_at)`
    ///    (matching `spans_overlap` in `reread::relations`, including question `anchor_at` when
    ///    `!hop1_verified`), or
    /// 2) `w_via` itself becoming a verified premise for `w_root` while `!sg.hop1_verified`.
    /// Unrelated `DerivedRelation` / `ConvergentHigher` nodes never wake an existing waiting edge.
    pub(in super::super) fn wake_subgoals_on_new_nodes(
        &mut self,
        round: usize,
        new_node_ids: &[usize],
    ) -> Vec<EdgeKey> {
        let mut woken_edges = Vec::new();
        for &nid in new_node_ids {
            let (n_row_opt, n_at, n_source, n_is_verified_premise, n_premise_root_id) = {
                let Some(node) = self.nodes.get(nid) else {
                    continue;
                };
                (
                    node.atom.row,
                    node.atom.at,
                    node.source,
                    self.is_verified_premise(nid),
                    node.premise_root_id,
                )
            };
            for sg in &mut self.subgoals {
                if sg.status != SubGoalStatus::Pending || sg.tried_triggers.contains(&nid) {
                    continue;
                }
                let (w_root, w_via, _w_port, _w_tgt) = sg.waiting_edge;
                if nid == w_root {
                    continue;
                }
                let is_split_on_gap = n_source == RelationSource::RereadSplit
                    && match n_row_opt {
                        Some(n_row) => {
                            (n_row == sg.needed_row && n_at == sg.needed_at)
                                || (sg.anchor_row == Some(n_row) && n_at == sg.anchor_at)
                        }
                        None => {
                            !sg.hop1_verified && sg.anchor_row.is_none() && n_at == sg.anchor_at
                        }
                    };
                let via_just_verified = !sg.hop1_verified
                    && nid == w_via
                    && n_is_verified_premise
                    && n_premise_root_id == Some(w_root);
                if is_split_on_gap || via_just_verified {
                    sg.status = SubGoalStatus::Woken;
                    sg.woken_by_node = Some(nid);
                    sg.woken_round = Some(round);
                    sg.tried_triggers.insert(nid);
                    self.wakeups_triggered += 1;
                    woken_edges.push(sg.waiting_edge);
                }
            }
        }
        woken_edges
    }

    /// True if two workbench nodes have strictly disjoint passage provenance
    /// (neither is in the other's transitive ancestor closure, and their ancestor sets don't overlap).
    pub(in super::super) fn strictly_disjoint_provenance(&self, a_id: usize, b_id: usize) -> bool {
        if a_id == b_id {
            return false;
        }
        let (Some(a), Some(b)) = (self.nodes.get(a_id), self.nodes.get(b_id)) else {
            return false;
        };
        let mut set_a = a.ancestor_ids.clone();
        set_a.insert(a_id);
        let mut set_b = b.ancestor_ids.clone();
        set_b.insert(b_id);
        set_a.is_disjoint(&set_b)
    }

    /// Collect all leaf (`Original` / `RereadSplit`) passage atoms strictly preceding `node_id`
    /// (excluding `node_id`'s own target atom when `node_id` is a `DerivedRelation`), used for
    /// full-passage background-subtracted counterfactual checks on depth-1 branches.
    pub(in super::super) fn unique_intermediate_atoms(&self, node_id: usize) -> Vec<Atom> {
        let mut out = Vec::new();
        let mut visited = BTreeSet::new();
        if let Some(node) = self.nodes.get(node_id) {
            if let Some(op) = &node.derivation {
                self.collect_leaf_atoms_rec(op.via_node_id, &mut visited, &mut out);
            }
        }
        out
    }

    fn collect_leaf_atoms_rec(
        &self,
        node_id: usize,
        visited: &mut BTreeSet<usize>,
        out: &mut Vec<Atom>,
    ) {
        if !visited.insert(node_id) {
            return;
        }
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        match node.source {
            RelationSource::DerivedRelation => {
                for &p in &node.premises {
                    self.collect_leaf_atoms_rec(p, visited, out);
                }
            }
            RelationSource::ConvergentHigher => {
                for link in &node.descent_links {
                    self.collect_leaf_atoms_rec(link.child_node_id, visited, out);
                }
            }
            _ => {
                if node.atom.row.is_some() {
                    out.push(node.atom);
                }
            }
        }
    }

    /// Topological DAG replay of the EXACT derivation sequence producing `node_id` under
    /// frozen `DualDynamicAttn` weights (ZERO weight mutation, ZERO flattening back to leaf
    /// vectors, ZERO `premises[0]` collapse on `ConvergentHigher`!).
    ///
    /// - Replays `C = M2(A, B)` producing its REAL derived direction `vec_C'`, then feeds
    ///   `(C.channel, vec_C')` into `E = M2(C, D)`!
    /// - Replays BOTH branches of any `ConvergentHigher` node symmetrically (`u_K' = unit(R_0 v_0' + R_1 v_1')`)
    ///   and descends via the EXACT `via_port_child_id` rotation `R_p^T u_K'` when `K` drives `K + L -> M`!
    /// - Returns `DagReplay` separating raw `nomination_weight` (`M1 * gate * M2`, matching
    ///   `propose_from_workbench` verbatim) from `DualDynamicAttn`-gated `causal_activation`
    ///   (`ReLU²(base + M1 - tau1)` chained via `gate * M2`).
    pub(in super::super) fn evaluate_dag_node(
        &self,
        node_id: usize,
        dual: &DualDynamicAttn,
        base_scores: &[f64],
        q_lex_seq: &[Vector],
        active_root: Option<Atom>,
        ablated_nodes: &BTreeSet<usize>,
    ) -> DagReplay {
        self.evaluate_dag_node_with_root_overrides(
            node_id,
            dual,
            base_scores,
            q_lex_seq,
            active_root,
            &BTreeMap::new(),
            ablated_nodes,
        )
    }

    fn collect_subgraph_roots(
        &self,
        node_id: usize,
        seen: &mut BTreeSet<usize>,
        out: &mut BTreeMap<usize, Atom>,
    ) {
        if !seen.insert(node_id) {
            return;
        }
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        if let Some((rid, r)) = node.premise_root_id.zip(node.premise_root) {
            out.entry(rid).or_insert(r);
        }
        match node.source {
            RelationSource::DerivedRelation => {
                if let Some(op) = &node.derivation {
                    self.collect_subgraph_roots(op.via_node_id, seen, out);
                    if self.nodes.get(op.target_node_id).is_some_and(|t| {
                        matches!(
                            t.source,
                            RelationSource::DerivedRelation
                                | RelationSource::ConvergentHigher
                                | RelationSource::Consolidated
                        )
                    }) {
                        self.collect_subgraph_roots(op.target_node_id, seen, out);
                    }
                }
            }
            RelationSource::ConvergentHigher => {
                for link in &node.descent_links {
                    if let Some((rid, r)) = link.branch_root_id.zip(link.branch_root) {
                        out.entry(rid).or_insert(r);
                    }
                    self.collect_subgraph_roots(link.child_node_id, seen, out);
                }
            }
            RelationSource::Consolidated => {
                if let Some(proof) = &node.consolidated_proof {
                    for (rid, r) in proof.all_roots() {
                        out.entry(rid).or_insert(r);
                    }
                }
            }
            RelationSource::Original | RelationSource::RereadSplit => {}
        }
    }

    /// Replay a DAG node with optional per-root-ID overrides (`root_id -> Some(atom)` replaces
    /// that exact root binding; `root_id -> None` explicitly removes that root binding, collapsing
    /// any branch requiring it even if `base_scores > tau1`). Channel is a compute space, NEVER
    /// entity identity — overriding one root NEVER overwrites another same-channel root!
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn evaluate_dag_node_with_root_overrides(
        &self,
        node_id: usize,
        dual: &DualDynamicAttn,
        base_scores: &[f64],
        q_lex_seq: &[Vector],
        active_root: Option<Atom>,
        root_overrides: &BTreeMap<usize, Option<Atom>>,
        ablated_nodes: &BTreeSet<usize>,
    ) -> DagReplay {
        let mut q_gate = ActiveDVec::default();
        q_gate.lex_seq = q_lex_seq.to_vec();
        let gates = dual.intent(&q_gate);
        let mut seen_roots = BTreeSet::new();
        let mut bound_roots = BTreeMap::new();
        self.collect_subgraph_roots(node_id, &mut seen_roots, &mut bound_roots);
        let matched_rid = if root_overrides.is_empty() && !bound_roots.is_empty() {
            active_root.and_then(|r| {
                let same_atom = |a: Atom, b: Atom| -> bool {
                    a.row == b.row
                        && a.at == b.at
                        && a.slot == b.slot
                        && a.channel == b.channel
                        && dot3(unit3(a.vector), unit3(b.vector)) >= 1.0 - 1e-6
                        && norm3([
                            a.vector[0] - b.vector[0],
                            a.vector[1] - b.vector[1],
                            a.vector[2] - b.vector[2],
                        ]) <= 1e-6
                };
                if let Some((&rid, _)) = bound_roots.iter().find(|&(_, &a)| same_atom(r, a)) {
                    Some(rid)
                } else {
                    let by_slot: Vec<usize> = bound_roots
                        .iter()
                        .filter_map(|(&rid, &a)| {
                            (r.row == a.row && r.at == a.at && r.slot == a.slot).then_some(rid)
                        })
                        .collect();
                    (by_slot.len() == 1).then(|| by_slot[0])
                }
            })
        } else {
            None
        };
        let mut memo: BTreeMap<
            (usize, Option<(usize, usize, [u64; 3])>),
            Option<(f64, f64, Vector)>,
        > = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let mut checks = 0usize;
        let top_root = self
            .nodes
            .get(node_id)
            .and_then(|n| n.premise_root_id.zip(n.premise_root));
        let res = self.eval_dag_rec(
            node_id,
            dual,
            base_scores,
            gates,
            top_root,
            active_root,
            root_overrides,
            matched_rid,
            ablated_nodes,
            &mut visiting,
            &mut memo,
            &mut checks,
        );
        let currently_active = self.is_node_currently_active(node_id);
        match res {
            Some((nom, act, dir)) => {
                let recorded = self.nodes.get(node_id).map_or(0.0, |n| n.premise_weight);
                let nomination_matches_forward = active_root.is_some()
                    && root_overrides.is_empty()
                    && ablated_nodes.is_empty()
                    && recorded > 0.0
                    && (nom - recorded).abs() <= 1e-6 * recorded.max(1.0);
                DagReplay {
                    nomination_weight: nom,
                    causal_activation: act,
                    direction: Some(dir),
                    nomination_matches_forward,
                    currently_active,
                    checks,
                }
            }
            None => DagReplay {
                nomination_weight: 0.0,
                causal_activation: 0.0,
                direction: None,
                nomination_matches_forward: false,
                currently_active,
                checks,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_branch_root(
        branch_root: Option<(usize, Atom)>,
        active_root: Option<Atom>,
        root_overrides: &BTreeMap<usize, Option<Atom>>,
        matched_rid: Option<usize>,
        ablated_nodes: &BTreeSet<usize>,
    ) -> std::result::Result<Option<Atom>, ()> {
        let rid = branch_root.map(|(id, _)| id);
        let recorded = branch_root.map(|(_, a)| a);
        if let Some(id) = rid {
            if ablated_nodes.contains(&id) {
                return Err(());
            }
            if let Some(ov) = root_overrides.get(&id) {
                return match ov {
                    Some(a) => Ok(Some(*a)),
                    None => Err(()),
                };
            }
        }
        if !root_overrides.is_empty() {
            return Ok(recorded);
        }
        let Some(r) = active_root else {
            return Ok(None);
        };
        // B49: An explicit `active_root` MUST uniquely match a bound root identity in the subgraph;
        // an unbound foreign root (even one projecting onto both branches, e.g. `unit([1,1,0])`)
        // is rejected fail-closed. Per-root interventions must use `root_overrides` keyed by ID.
        match (rid, matched_rid) {
            (Some(id), Some(m)) if id == m => Ok(Some(r)),
            (Some(_), Some(_)) => Ok(recorded),
            (Some(_), None) => Err(()),
            (None, _) => Ok(Some(r)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_dag_rec(
        &self,
        node_id: usize,
        dual: &DualDynamicAttn,
        base_scores: &[f64],
        gates: [f64; 2],
        branch_root: Option<(usize, Atom)>,
        active_root: Option<Atom>,
        root_overrides: &BTreeMap<usize, Option<Atom>>,
        matched_rid: Option<usize>,
        ablated_nodes: &BTreeSet<usize>,
        visiting: &mut BTreeSet<usize>,
        memo: &mut BTreeMap<
            (usize, Option<(usize, usize, [u64; 3])>),
            Option<(f64, f64, Vector)>,
        >,
        checks: &mut usize,
    ) -> Option<(f64, f64, Vector)> {
        if ablated_nodes.contains(&node_id) {
            return None;
        }
        let memo_key = (
            node_id,
            branch_root.map(|(id, a)| (id, a.slot, a.vector.map(f64::to_bits))),
        );
        if let Some(cached) = memo.get(&memo_key) {
            return *cached;
        }
        if !visiting.insert(node_id) {
            return None;
        }
        let result = (|| -> Option<(f64, f64, Vector)> {
            let node = self.nodes.get(node_id)?;
            match node.source {
                RelationSource::Original | RelationSource::RereadSplit => {
                    let row = node.atom.row?;
                    let leaf_root = branch_root.or_else(|| node.premise_root_id.zip(node.premise_root));
                    let eff_root = Self::resolve_branch_root(
                        leaf_root,
                        active_root,
                        root_overrides,
                        matched_rid,
                        ablated_nodes,
                    )
                    .ok()?;
                    let (z1, dir1) = if let Some(root) = eff_root {
                        *checks += 1;
                        let hit = dual
                            .interaction(Hop::First, root.input(), node.atom.input())
                            .unwrap_or((0.0, node.atom.vector));
                        // When an explicit root is active (including reversed/swapped root overrides),
                        // require strictly positive M1 support regardless of `base_scores`.
                        if hit.0 <= 0.0 {
                            return None;
                        }
                        hit
                    } else {
                        (0.0, node.atom.vector)
                    };
                    let nom = if z1 > 0.0 { z1 } else { 0.0 };
                    let act = relu2_scalar(base_scores.get(row).copied().unwrap_or(0.0) + z1 - dual.tau1);
                    if nom <= 0.0 && act <= 0.0 {
                        return None;
                    }
                    let out_dir = if node.condition == "verified_1hop" && z1 > 0.0 {
                        unit3(dir1)
                    } else {
                        unit3(node.atom.vector)
                    };
                    Some((nom, act, out_dir))
                }
                RelationSource::DerivedRelation => {
                    let op = node.derivation.as_ref()?;
                    if ablated_nodes.contains(&op.target_node_id) {
                        return None;
                    }
                    let via_node = self.nodes.get(op.via_node_id)?;
                    let via_root = match via_node.source {
                        RelationSource::Original | RelationSource::RereadSplit => node
                            .premise_root_id
                            .zip(node.premise_root)
                            .or_else(|| via_node.premise_root_id.zip(via_node.premise_root))
                            .or(branch_root),
                        _ => via_node
                            .premise_root_id
                            .zip(via_node.premise_root)
                            .or_else(|| node.premise_root_id.zip(node.premise_root))
                            .or(branch_root),
                    };
                    let (via_nom, via_act, via_ch, via_vec) = match via_node.source {
                        RelationSource::ConvergentHigher | RelationSource::Consolidated => {
                            let (h_nom, h_act, h_dir) = self.eval_dag_rec(
                                op.via_node_id,
                                dual,
                                base_scores,
                                gates,
                                via_root,
                                active_root,
                                root_overrides,
                                matched_rid,
                                ablated_nodes,
                                visiting,
                                memo,
                                checks,
                            )?;
                            let link = op
                                .via_port_child_id
                                .and_then(|cid| {
                                    via_node
                                        .descent_links
                                        .iter()
                                        .find(|l| l.child_node_id == cid)
                                })
                                .or_else(|| {
                                    op.via_port_index
                                        .and_then(|idx| via_node.descent_links.get(idx))
                                })?;
                            if !is_valid_so3(&link.rotation_to_parent) {
                                return None;
                            }
                            let inv_rot = mat3x3_transpose(&link.rotation_to_parent);
                            let descended_vec = unit3(mat3x3_mul_vec3(&inv_rot, h_dir));
                            if norm3(descended_vec) <= 1e-9 {
                                return None;
                            }
                            (h_nom, h_act, link.local_channel, descended_vec)
                        }
                        _ => {
                            let (v_nom, v_act, v_dir) = self.eval_dag_rec(
                                op.via_node_id,
                                dual,
                                base_scores,
                                gates,
                                via_root,
                                active_root,
                                root_overrides,
                                matched_rid,
                                ablated_nodes,
                                visiting,
                                memo,
                                checks,
                            )?;
                            (v_nom, v_act, via_node.atom.channel, v_dir)
                        }
                    };

                    let target_node = self.nodes.get(op.target_node_id)?;
                    let (tgt_ch, tgt_vec) = match target_node.source {
                        RelationSource::DerivedRelation
                        | RelationSource::ConvergentHigher
                        | RelationSource::Consolidated => {
                            let tgt_root = target_node
                                .premise_root_id
                                .zip(target_node.premise_root)
                                .or(branch_root);
                            let (_, _, t_dir) = self.eval_dag_rec(
                                op.target_node_id,
                                dual,
                                base_scores,
                                gates,
                                tgt_root,
                                active_root,
                                root_overrides,
                                matched_rid,
                                ablated_nodes,
                                visiting,
                                memo,
                                checks,
                            )?;
                            (target_node.atom.channel, t_dir)
                        }
                        _ => (target_node.atom.channel, unit3(target_node.atom.vector)),
                    };

                    let gate = gates[usize::from(!op.forward)];
                    *checks += 1;
                    let (rel, out_dir) = dual.interaction(
                        Hop::relay(op.forward),
                        (via_ch, via_vec),
                        (tgt_ch, tgt_vec),
                    )?;
                    let out_nom = gate * via_nom * rel;
                    let out_act = gate * via_act * rel;
                    if !out_nom.is_finite() || !out_act.is_finite() || (out_nom <= 0.0 && out_act <= 0.0) {
                        return None;
                    }
                    Some((out_nom, out_act, unit3(out_dir)))
                }
                RelationSource::ConvergentHigher => {
                    if node.descent_links.is_empty() {
                        return None;
                    }
                    let mut sum_common = [0.0; 3];
                    let mut max_nom = 0.0f64;
                    let mut max_act = 0.0f64;
                    let mut all_survived = true;
                    let mut all_active = true;
                    for link in &node.descent_links {
                        if !is_valid_so3(&link.rotation_to_parent) {
                            return None;
                        }
                        let child_root = link
                            .branch_root_id
                            .zip(link.branch_root)
                            .or_else(|| {
                                self.nodes
                                    .get(link.child_node_id)
                                    .and_then(|c| c.premise_root_id.zip(c.premise_root))
                            })
                            .or_else(|| node.premise_root_id.zip(node.premise_root))
                            .or(branch_root);
                        let Some((c_nom, c_act, c_dir)) = self.eval_dag_rec(
                            link.child_node_id,
                            dual,
                            base_scores,
                            gates,
                            child_root,
                            active_root,
                            root_overrides,
                            matched_rid,
                            ablated_nodes,
                            visiting,
                            memo,
                            checks,
                        ) else {
                            all_survived = false;
                            continue;
                        };
                        let common_i = unit3(mat3x3_mul_vec3(&link.rotation_to_parent, c_dir));
                        sum_common[0] += common_i[0];
                        sum_common[1] += common_i[1];
                        sum_common[2] += common_i[2];
                        if c_nom > max_nom {
                            max_nom = c_nom;
                        }
                        if c_act <= 0.0 {
                            all_active = false;
                        } else if c_act > max_act {
                            max_act = c_act;
                        }
                    }
                    // B47: Keep `nomination_weight` independent of `base_scores`, while requiring
                    // EVERY convergent branch to be causally active (`c_act > 0.0`) so an inactive
                    // branch can never borrow a stronger sibling branch's activation.
                    let out_act = if all_active { max_act } else { 0.0 };
                    if !all_survived
                        || (max_nom <= 0.0 && out_act <= 0.0)
                        || norm3(sum_common) <= 1e-9
                    {
                        return None;
                    }
                    Some((max_nom, out_act, unit3(sum_common)))
                }
                RelationSource::Consolidated => {
                    // Fail-closed causal replay: re-evaluate the EXACT bound current-passage
                    // proof witness against `active_root`, `root_overrides`, `ablated_nodes`, and
                    // frozen `dual` using the SAME per-root-ID resolution as `ConvergentHigher`!
                    let proof = node.consolidated_proof.as_ref()?;
                    if !matches!(proof.tree, BoundProofNode::Convergent { .. }) {
                        return None;
                    }
                    let mut resolved_roots = BTreeMap::new();
                    for (rid, r) in proof.all_roots() {
                        let eff = Self::resolve_branch_root(
                            Some((rid, r)),
                            active_root,
                            root_overrides,
                            matched_rid,
                            ablated_nodes,
                        )
                        .ok()?;
                        resolved_roots.insert(rid, eff);
                    }
                    self.eval_bound_proof(
                        &proof.tree,
                        dual,
                        base_scores,
                        gates,
                        &resolved_roots,
                        false,
                        ablated_nodes,
                        checks,
                    )
                }
            }
        })();
        visiting.remove(&node_id);
        memo.insert(memo_key, result);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bound_proof(
        &self,
        proof: &BoundProofNode,
        dual: &DualDynamicAttn,
        base_scores: &[f64],
        gates: [f64; 2],
        resolved_roots: &BTreeMap<usize, Option<Atom>>,
        require_m1: bool,
        ablated_nodes: &BTreeSet<usize>,
        checks: &mut usize,
    ) -> Option<(f64, f64, Vector)> {
        match proof {
            BoundProofNode::Leaf { atom_id, root_id } => {
                if ablated_nodes.contains(atom_id) {
                    return None;
                }
                let node = self.nodes.get(*atom_id)?;
                // B50: A bound leaf MUST reference an Original or RereadSplit leaf node.
                if !matches!(
                    node.source,
                    RelationSource::Original | RelationSource::RereadSplit
                ) {
                    return None;
                }
                let row = node.atom.row?;
                if !require_m1 {
                    return Some((1.0, 1.0, unit3(node.atom.vector)));
                }
                let rid = (*root_id)?;
                if ablated_nodes.contains(&rid) {
                    return None;
                }
                let eff_root = *resolved_roots.get(&rid)?;
                let (z1, dir1) = if let Some(r) = eff_root {
                    *checks += 1;
                    dual.interaction(Hop::First, r.input(), node.atom.input())
                        .unwrap_or((0.0, node.atom.vector))
                } else {
                    (0.0, node.atom.vector)
                };
                // When an active root IS supplied (e.g., reversed/wrong root probe), require
                // strictly positive M1 support regardless of `base_scores`.
                if eff_root.is_some() && z1 <= 0.0 {
                    return None;
                }
                let nom = if z1 > 0.0 { z1 } else { 0.0 };
                let act = relu2_scalar(
                    base_scores.get(row).copied().unwrap_or(0.0) + z1 - dual.tau1,
                );
                if nom <= 0.0 && act <= 0.0 {
                    return None;
                }
                let out_dir = if z1 > 0.0 && node.condition == "verified_1hop" {
                    unit3(dir1)
                } else {
                    unit3(node.atom.vector)
                };
                Some((nom, act, out_dir))
            }
            BoundProofNode::Derived {
                via,
                via_port_rotation,
                via_channel,
                target,
                target_channel,
                forward,
            } => {
                let via_is_leaf = matches!(via.as_ref(), BoundProofNode::Leaf { .. });
                let (v_nom, v_act, v_dir) = self.eval_bound_proof(
                    via,
                    dual,
                    base_scores,
                    gates,
                    resolved_roots,
                    via_is_leaf,
                    ablated_nodes,
                    checks,
                )?;
                let via_vec = if let Some(rot) = via_port_rotation {
                    if !is_valid_so3(rot) {
                        return None;
                    }
                    let inv = mat3x3_transpose(rot);
                    let d = unit3(mat3x3_mul_vec3(&inv, v_dir));
                    if norm3(d) <= 1e-9 {
                        return None;
                    }
                    d
                } else {
                    v_dir
                };
                let (_, _, t_dir) = self.eval_bound_proof(
                    target,
                    dual,
                    base_scores,
                    gates,
                    resolved_roots,
                    false,
                    ablated_nodes,
                    checks,
                )?;
                let gate = gates[usize::from(!*forward)];
                *checks += 1;
                let (rel, out_dir) = dual.interaction(
                    Hop::relay(*forward),
                    (*via_channel, via_vec),
                    (*target_channel, t_dir),
                )?;
                let out_nom = gate * v_nom * rel;
                let out_act = gate * v_act * rel;
                if !out_nom.is_finite()
                    || !out_act.is_finite()
                    || (out_nom <= 0.0 && out_act <= 0.0)
                {
                    return None;
                }
                Some((out_nom, out_act, unit3(out_dir)))
            }
            BoundProofNode::Convergent {
                branch_a,
                rot_a,
                branch_b,
                rot_b,
            } => {
                // B50: A convergence branch MUST be a derived or nested convergent proof, never a raw leaf!
                if matches!(branch_a.as_ref(), BoundProofNode::Leaf { .. })
                    || matches!(branch_b.as_ref(), BoundProofNode::Leaf { .. })
                {
                    return None;
                }
                if !is_valid_so3(rot_a) || !is_valid_so3(rot_b) {
                    return None;
                }
                let (nom_a, act_a, dir_a) = self.eval_bound_proof(
                    branch_a,
                    dual,
                    base_scores,
                    gates,
                    resolved_roots,
                    false,
                    ablated_nodes,
                    checks,
                )?;
                let (nom_b, act_b, dir_b) = self.eval_bound_proof(
                    branch_b,
                    dual,
                    base_scores,
                    gates,
                    resolved_roots,
                    false,
                    ablated_nodes,
                    checks,
                )?;
                let ca = unit3(mat3x3_mul_vec3(rot_a, dir_a));
                let cb = unit3(mat3x3_mul_vec3(rot_b, dir_b));
                if dot3(ca, cb) < DESCENT_ALIGN_MIN {
                    return None;
                }
                let common = unit3([ca[0] + cb[0], ca[1] + cb[1], ca[2] + cb[2]]);
                if norm3(common) <= 1e-9 {
                    return None;
                }
                let max_nom = nom_a.max(nom_b);
                // B47: Require BOTH branches causally active; an inactive branch cannot borrow the other's activation.
                let out_act = if act_a > 0.0 && act_b > 0.0 {
                    act_a.max(act_b)
                } else {
                    0.0
                };
                if max_nom <= 0.0 && out_act <= 0.0 {
                    return None;
                }
                Some((max_nom, out_act, common))
            }
        }
    }

    /// Pre-acceptance chained top-down recursive descent re-verification for a candidate
    /// `ConvergentHigher` BEFORE it is marked `Verified` or allowed to supersede branches!
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn verify_tentative_higher_descent(
        &self,
        common_axis: Vector,
        branch_a_node_id: usize,
        rot_a_to_common: Matrix,
        local_axis_a: Vector,
        branch_b_node_id: usize,
        rot_b_to_common: Matrix,
        local_axis_b: Vector,
        dual: &DualDynamicAttn,
        graph: &Graph,
        split_evidence: Option<&reread::Evidence>,
    ) -> (bool, usize) {
        let mut checks = 0usize;
        let mut ok = true;
        let common_u = unit3(common_axis);
        for (child_id, rot, expected_axis) in [
            (branch_a_node_id, rot_a_to_common, local_axis_a),
            (branch_b_node_id, rot_b_to_common, local_axis_b),
        ] {
            if !is_valid_so3(&rot) {
                return (false, checks);
            }
            let inv_rot = mat3x3_transpose(&rot);
            let recovered_dir = unit3(mat3x3_mul_vec3(&inv_rot, common_u));
            if dot3(recovered_dir, unit3(expected_axis)) < DESCENT_ALIGN_MIN {
                return (false, checks);
            }
            let mut path_stack = BTreeSet::new();
            let mut steps = Vec::new();
            let mut leaves = BTreeSet::new();
            let mut max_depth = 0usize;
            let mut acyclic = true;
            let mut all_so3_valid = true;
            let mut all_axes_aligned = true;
            let mut all_derivations_reverified = true;
            let mut all_leaves_grounded = true;
            self.verify_descent_rec(
                child_id,
                recovered_dir,
                1,
                dual,
                graph,
                split_evidence,
                &mut path_stack,
                &mut steps,
                &mut leaves,
                &mut max_depth,
                &mut acyclic,
                &mut all_so3_valid,
                &mut all_axes_aligned,
                &mut all_derivations_reverified,
                &mut all_leaves_grounded,
                &mut checks,
            );
            if !(acyclic
                && all_so3_valid
                && all_axes_aligned
                && all_derivations_reverified
                && all_leaves_grounded
                && !leaves.is_empty())
            {
                ok = false;
                break;
            }
        }
        (ok, checks)
    }

    /// Complete chained top-down recursive descent re-verification from ANY workbench node
    /// (`M -> K -> (G1, G2) -> ... -> leaves`):
    /// 1. Verifies strict DAG acyclicity.
    /// 2. Verifies true `SO(3)` (`||R^T R - I||_inf <= 1e-5` AND `|det(R) - 1| <= 1e-5`).
    /// 3. Propagates recovered directions strictly top-down (`R^T * incoming_dir`) — NEVER
    ///    resets to stored `child.direction`!
    /// 4. Re-verifies every `DerivedRelation` step through frozen `DualDynamicAttn` and checks
    ///    `dot3(recomputed_dir, incoming_dir) >= DESCENT_ALIGN_MIN`.
    /// 5. Verifies concrete leaf token existence and local direction alignment on `Graph`.
    pub(in super::super) fn verify_recursive_descent(
        &self,
        start_node_id: usize,
        dual: &DualDynamicAttn,
        graph: &Graph,
        split_evidence: Option<&reread::Evidence>,
    ) -> RecursiveDescentTrace {
        let Some(start) = self.nodes.get(start_node_id) else {
            return RecursiveDescentTrace {
                start_node_id,
                start_tier: 0,
                max_depth_reached: 0,
                steps: Vec::new(),
                leaf_node_ids: Vec::new(),
                acyclic: false,
                all_so3_valid: false,
                all_axes_aligned: false,
                all_derivations_reverified: false,
                all_leaves_grounded: false,
                currently_active: false,
                verified: false,
                reverification_checks: 0,
            };
        };
        let mut steps = Vec::new();
        let mut leaves = BTreeSet::new();
        let mut path_stack = BTreeSet::new();
        let mut max_depth = 0usize;
        let mut acyclic = true;
        let mut all_so3_valid = true;
        let mut all_axes_aligned = true;
        let mut all_derivations_reverified = true;
        let mut all_leaves_grounded = true;
        let mut checks = 0usize;

        self.verify_descent_rec(
            start_node_id,
            unit3(start.direction),
            0,
            dual,
            graph,
            split_evidence,
            &mut path_stack,
            &mut steps,
            &mut leaves,
            &mut max_depth,
            &mut acyclic,
            &mut all_so3_valid,
            &mut all_axes_aligned,
            &mut all_derivations_reverified,
            &mut all_leaves_grounded,
            &mut checks,
        );

        let currently_active = self.is_node_currently_active(start_node_id);
        let verified = acyclic
            && all_so3_valid
            && all_axes_aligned
            && all_derivations_reverified
            && all_leaves_grounded
            && !leaves.is_empty()
            && currently_active;

        RecursiveDescentTrace {
            start_node_id,
            start_tier: start.tier,
            max_depth_reached: max_depth,
            steps,
            leaf_node_ids: leaves.into_iter().collect(),
            acyclic,
            all_so3_valid,
            all_axes_aligned,
            all_derivations_reverified,
            all_leaves_grounded,
            currently_active,
            verified,
            reverification_checks: checks,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_descent_rec(
        &self,
        node_id: usize,
        incoming_dir: Vector,
        depth: usize,
        dual: &DualDynamicAttn,
        graph: &Graph,
        split_evidence: Option<&reread::Evidence>,
        path_stack: &mut BTreeSet<usize>,
        steps: &mut Vec<RecursiveDescentStep>,
        leaves: &mut BTreeSet<usize>,
        max_depth: &mut usize,
        acyclic: &mut bool,
        all_so3_valid: &mut bool,
        all_axes_aligned: &mut bool,
        all_derivations_reverified: &mut bool,
        all_leaves_grounded: &mut bool,
        checks: &mut usize,
    ) {
        if !path_stack.insert(node_id) {
            *acyclic = false;
            return;
        }
        *max_depth = (*max_depth).max(depth);
        let Some(node) = self.nodes.get(node_id) else {
            *all_leaves_grounded = false;
            path_stack.remove(&node_id);
            return;
        };

        let in_u = unit3(incoming_dir);
        match node.source {
            RelationSource::Original | RelationSource::RereadSplit => {
                // Concrete leaf check: incoming recovered direction must align with the leaf's
                // local vector (or verified 1-hop direction) AND token must exist on `graph`.
                let align_atom = dot3(in_u, unit3(node.atom.vector));
                let align_dir = dot3(in_u, unit3(node.direction));
                if align_atom.max(align_dir) < DESCENT_ALIGN_MIN {
                    *all_axes_aligned = false;
                }
                let grounded_ok = verify_leaf_graph_binding(graph, node, split_evidence);
                if !grounded_ok {
                    *all_leaves_grounded = false;
                }
                leaves.insert(node_id);
            }
            RelationSource::ConvergentHigher | RelationSource::Consolidated => {
                if node.descent_links.is_empty() {
                    *all_leaves_grounded = false;
                }
                if node.source == RelationSource::Consolidated {
                    match &node.consolidated_proof {
                        None => {
                            *all_derivations_reverified = false;
                            *all_leaves_grounded = false;
                        }
                        Some(proof) => {
                            // Structural/geometric & M1/M2 proof re-verification (current-passage
                            // `base_scores` causal gating is enforced in `compute_consolidated_weight`
                            // and `evaluate_dag_node`).
                            let empty = BTreeSet::new();
                            let gates = [0.5, 0.5];
                            let resolved_roots: BTreeMap<usize, Option<Atom>> = proof
                                .all_roots()
                                .into_iter()
                                .map(|(rid, r)| (rid, Some(r)))
                                .collect();
                            let ok = matches!(proof.tree, BoundProofNode::Convergent { .. })
                                && self
                                    .eval_bound_proof(
                                        &proof.tree,
                                        dual,
                                        &[],
                                        gates,
                                        &resolved_roots,
                                        false,
                                        &empty,
                                        checks,
                                    )
                                    .is_some_and(|(nom, _, dir)| {
                                        nom > 0.0 && dot3(unit3(dir), in_u) >= DESCENT_ALIGN_MIN
                                    });
                            if !ok {
                                *all_derivations_reverified = false;
                            }
                            for &cid in &node.premises {
                                if let Some(cn) = self.nodes.get(cid) {
                                    if matches!(
                                        cn.source,
                                        RelationSource::Original | RelationSource::RereadSplit
                                    ) {
                                        if !verify_leaf_graph_binding(graph, cn, split_evidence) {
                                            *all_leaves_grounded = false;
                                        }
                                        leaves.insert(cid);
                                    }
                                } else {
                                    *all_leaves_grounded = false;
                                }
                            }
                        }
                    }
                }
                for link in &node.descent_links {
                    let det = mat3x3_det(&link.rotation_to_parent);
                    let orth = so3_orthogonality_err(&link.rotation_to_parent);
                    let so3_ok = is_valid_so3(&link.rotation_to_parent);
                    if !so3_ok {
                        *all_so3_valid = false;
                    }
                    let inv_rot = mat3x3_transpose(&link.rotation_to_parent);
                    // Propagate `in_u` from parent strictly top-down (NEVER read child.direction!).
                    let recovered = unit3(mat3x3_mul_vec3(&inv_rot, in_u));
                    let local_axis_align = dot3(recovered, unit3(link.local_axis));
                    let align_ok = local_axis_align >= DESCENT_ALIGN_MIN;
                    if !align_ok {
                        *all_axes_aligned = false;
                    }
                    let child_tier = self.nodes.get(link.child_node_id).map_or(0, |c| c.tier);
                    steps.push(RecursiveDescentStep {
                        parent_node_id: node_id,
                        parent_tier: node.tier,
                        child_node_id: link.child_node_id,
                        child_tier,
                        child_channel: link.local_channel,
                        child_slot: link.local_slot,
                        rotation_det: det,
                        orthogonality_err: orth,
                        local_axis_align,
                        step_verified: so3_ok && align_ok,
                    });
                    self.verify_descent_rec(
                        link.child_node_id,
                        recovered,
                        depth + 1,
                        dual,
                        graph,
                        split_evidence,
                        path_stack,
                        steps,
                        leaves,
                        max_depth,
                        acyclic,
                        all_so3_valid,
                        all_axes_aligned,
                        all_derivations_reverified,
                        all_leaves_grounded,
                        checks,
                    );
                }
            }
            RelationSource::DerivedRelation => {
                let Some(op) = &node.derivation else {
                    *all_derivations_reverified = false;
                    path_stack.remove(&node_id);
                    return;
                };
                // Re-execute the frozen M2 relay for THIS derived node and check that its
                // actual recomputed direction agrees with `in_u` propagated from above!
                *checks += 1;
                let deriv_ok = match dual.interaction(
                    Hop::relay(op.forward),
                    op.via_input.input(),
                    op.target_input.input(),
                ) {
                    Some((rel, recomputed_dir)) => {
                        rel > 0.0 && dot3(unit3(recomputed_dir), in_u) >= DESCENT_ALIGN_MIN
                    }
                    None => false,
                };
                if !deriv_ok {
                    *all_derivations_reverified = false;
                }

                // Step 1: Descend into `op.via_node_id` using the EXACT input direction used
                // during derivation (lifting back through `R_p` when `via_node` is multi-port!).
                let via_child = self.nodes.get(op.via_node_id);
                let (via_incoming_for_child, via_step_rot, via_expected_axis) =
                    if let Some(vn) = via_child {
                        if matches!(
                            vn.source,
                            RelationSource::ConvergentHigher | RelationSource::Consolidated
                        ) {
                            if let Some(port_link) = op
                                .via_port_child_id
                                .and_then(|cid| {
                                    vn.descent_links.iter().find(|l| l.child_node_id == cid)
                                })
                                .or_else(|| {
                                    op.via_port_index.and_then(|idx| vn.descent_links.get(idx))
                                })
                            {
                                let lifted = lift_port_axis_to_parent(
                                    &port_link.rotation_to_parent,
                                    op.via_input.vector,
                                );
                                (lifted, port_link.rotation_to_parent, vn.direction)
                            } else {
                                *all_derivations_reverified = false;
                                (unit3(op.via_input.vector), identity_mat(), vn.direction)
                            }
                        } else {
                            (unit3(op.via_input.vector), identity_mat(), vn.direction)
                        }
                    } else {
                        *all_leaves_grounded = false;
                        (unit3(op.via_input.vector), identity_mat(), unit3(op.via_input.vector))
                    };
                let via_det = mat3x3_det(&via_step_rot);
                let via_orth = so3_orthogonality_err(&via_step_rot);
                let via_so3_ok = is_valid_so3(&via_step_rot);
                if !via_so3_ok {
                    *all_so3_valid = false;
                }
                let via_align = dot3(via_incoming_for_child, unit3(via_expected_axis));
                let via_align_ok = via_align >= DESCENT_ALIGN_MIN;
                if !via_align_ok {
                    *all_axes_aligned = false;
                }
                steps.push(RecursiveDescentStep {
                    parent_node_id: node_id,
                    parent_tier: node.tier,
                    child_node_id: op.via_node_id,
                    child_tier: via_child.map_or(0, |c| c.tier),
                    child_channel: op.via_input.channel,
                    child_slot: op.via_input.slot,
                    rotation_det: via_det,
                    orthogonality_err: via_orth,
                    local_axis_align: via_align,
                    step_verified: deriv_ok && via_so3_ok && via_align_ok,
                });
                self.verify_descent_rec(
                    op.via_node_id,
                    via_incoming_for_child,
                    depth + 1,
                    dual,
                    graph,
                    split_evidence,
                    path_stack,
                    steps,
                    leaves,
                    max_depth,
                    acyclic,
                    all_so3_valid,
                    all_axes_aligned,
                    all_derivations_reverified,
                    all_leaves_grounded,
                    checks,
                );

                // Step 2: Descend into `op.target_node_id`.
                let tgt_child = self.nodes.get(op.target_node_id);
                let tgt_in = unit3(op.target_input.vector);
                let tgt_align = tgt_child.map_or(0.0, |c| dot3(tgt_in, unit3(c.atom.vector)));
                let tgt_align_ok = tgt_align >= DESCENT_ALIGN_MIN;
                if !tgt_align_ok {
                    *all_axes_aligned = false;
                }
                steps.push(RecursiveDescentStep {
                    parent_node_id: node_id,
                    parent_tier: node.tier,
                    child_node_id: op.target_node_id,
                    child_tier: tgt_child.map_or(0, |c| c.tier),
                    child_channel: op.target_input.channel,
                    child_slot: op.target_input.slot,
                    rotation_det: 1.0,
                    orthogonality_err: 0.0,
                    local_axis_align: tgt_align,
                    step_verified: deriv_ok && tgt_align_ok,
                });
                self.verify_descent_rec(
                    op.target_node_id,
                    tgt_in,
                    depth + 1,
                    dual,
                    graph,
                    split_evidence,
                    path_stack,
                    steps,
                    leaves,
                    max_depth,
                    acyclic,
                    all_so3_valid,
                    all_axes_aligned,
                    all_derivations_reverified,
                    all_leaves_grounded,
                    checks,
                );
            }
        }
        path_stack.remove(&node_id);
    }

    pub(in super::super) fn snapshot(&self, suspended_count: usize) -> WorkbenchSnapshot {
        let mut original_nodes = 0usize;
        let mut reread_split_nodes = 0usize;
        let mut derived_nodes = 0usize;
        let mut higher_nodes = 0usize;
        let mut consolidated_nodes = 0usize;
        let mut max_tier = 0usize;
        let mut active_premises_count = 0usize;
        let mut unfinished_competing_count = 0usize;
        for n in &self.nodes {
            match n.source {
                RelationSource::Original => original_nodes += 1,
                RelationSource::RereadSplit => reread_split_nodes += 1,
                RelationSource::DerivedRelation => derived_nodes += 1,
                RelationSource::ConvergentHigher => higher_nodes += 1,
                RelationSource::Consolidated => consolidated_nodes += 1,
            }
            max_tier = max_tier.max(n.tier);
            if n.can_serve_as_premise && !n.can_compete {
                active_premises_count += 1;
            }
            if n.can_compete && n.atom.row.is_some() {
                unfinished_competing_count += 1;
            }
        }
        let subgoals_woken = self
            .subgoals
            .iter()
            .filter(|sg| sg.woken_round.is_some())
            .count();
        let subgoals_satisfied = self
            .subgoals
            .iter()
            .filter(|sg| sg.status == SubGoalStatus::Satisfied)
            .count();
        let unfinished_subgoals_count = self.subgoals.len().saturating_sub(subgoals_satisfied);
        WorkbenchSnapshot {
            total_nodes: self.nodes.len(),
            original_nodes,
            reread_split_nodes,
            derived_nodes,
            higher_nodes,
            consolidated_nodes,
            max_tier,
            active_premises_count,
            subgoals_created: self.subgoals.len(),
            subgoals_woken,
            subgoals_satisfied,
            wakeups_triggered: self.wakeups_triggered,
            active_subgoal_probes: self.active_subgoal_probes,
            unfinished_competing_count,
            unfinished_suspended_count: suspended_count,
            unfinished_subgoals_count,
            nodes: self.nodes.clone(),
            subgoals: self.subgoals.clone(),
        }
    }
}

/// Verify that `atom`'s concrete `(slot, vector)` is genuinely grounded on `graph` at
/// `(atom.row, atom.at)` (checking `tok.grounded`, or `tok.prior` if the slot is a prior frame)
/// — NEVER accepts bare token-offset self-comparison (`at == at`)!
pub(in super::super) fn atom_grounded_on_graph(graph: &Graph, atom: &Atom) -> bool {
    let Some(first) = graph.rows.first() else {
        return false;
    };
    let Some(q_end) = first.iter().position(|t| t.text == "？") else {
        return false;
    };
    let slice = match atom.row {
        None => &first[..q_end],
        Some(r) => match graph.rows.get(r) {
            Some(tokens) if tokens.len() > q_end + 1 => &tokens[q_end + 1..],
            _ => return false,
        },
    };
    let Some(tok) = slice.get(atom.at) else {
        return false;
    };
    let vu = unit3(atom.vector);
    if norm3(vu) <= 1e-9 {
        return false;
    }
    tok.grounded
        .iter()
        .chain(tok.prior.iter())
        .any(|&(s, v)| s == atom.slot && dot3(unit3(v), vu) >= 0.95)
}

/// Concrete leaf binding verification on `Graph` (and `Evidence` for `RereadSplit`):
/// - `Original`: verifies the exact `node.ordinal`-th occurrence of `node.atom.slot` on
///   `tok.grounded` (or `tok.prior`) exists AND its stored 3D vector aligns (`dot3 >= 0.95`).
/// - `RereadSplit`: verifies `node.split_span` overlaps `tok`'s UTF-8 byte span AND the exact
///   `(row, start, end, slot, ordinal, vector)` exists inside `split_evidence`.
pub(in super::super) fn verify_leaf_graph_binding(
    graph: &Graph,
    node: &RelationNode,
    split_evidence: Option<&reread::Evidence>,
) -> bool {
    let Some(first) = graph.rows.first() else {
        return false;
    };
    let Some(q_end) = first.iter().position(|t| t.text == "？") else {
        return false;
    };
    let slice = match node.atom.row {
        None => &first[..q_end],
        Some(r) => match graph.rows.get(r) {
            Some(tokens) if tokens.len() > q_end + 1 => &tokens[q_end + 1..],
            _ => return false,
        },
    };
    let Some(tok) = slice.get(node.atom.at) else {
        return false;
    };
    match node.source {
        RelationSource::Original => {
            let vu = unit3(node.atom.vector);
            if norm3(vu) <= 1e-9 {
                return false;
            }
            let grounded_matches: Vec<Vector> = tok
                .grounded
                .iter()
                .filter(|&&(s, _)| s == node.atom.slot)
                .map(|&(_, v)| v)
                .collect();
            let candidates = if !grounded_matches.is_empty() {
                grounded_matches
            } else {
                tok.prior
                    .iter()
                    .filter(|&&(s, _)| s == node.atom.slot)
                    .map(|&(_, v)| v)
                    .collect()
            };
            candidates
                .get(node.ordinal)
                .is_some_and(|&v| dot3(unit3(v), vu) >= 0.95)
        }
        RelationSource::RereadSplit => {
            let Some((start, end)) = node.split_span else {
                return false;
            };
            if start >= end {
                return false;
            }
            let mut cursor = 0usize;
            let mut tok_span = None;
            for (idx, t) in slice.iter().enumerate() {
                let t_end = cursor + t.text.len();
                if idx == node.atom.at {
                    tok_span = Some((cursor, t_end));
                    break;
                }
                cursor = t_end;
            }
            let Some((ts, te)) = tok_span else {
                return false;
            };
            if !(start < te && ts < end) {
                return false;
            }
            split_evidence.is_some_and(|ev| {
                ev.contains_address(
                    node.atom.row,
                    start,
                    end,
                    node.atom.slot,
                    node.ordinal,
                    node.atom.vector,
                )
            })
        }
        _ => false,
    }
}
