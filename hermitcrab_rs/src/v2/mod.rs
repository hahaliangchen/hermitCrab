//! HermitCrab V2: Whole-Sentence `x -> y` Conversion + Inner/Outer Two-Layer Reasoning Architecture.
//!
//! Architecture overview (see `docs/HERMITCRAB_V2_TWO_LAYER_DESIGN.md`):
//! - [`hippocampus`]: Base Hippocampus (open vocab segmentation, exact `1× == 10,000×` dedup,
//!   concrete entity `x` & timeline store, dual-track entity continuity, natural-language verbalizer).
//! - [`converter`]: Entry Whole-Sentence `x -> y` Converter (zero pair chopping, 1-shot OOV assimilation,
//!   `0-bit` freeze).
//! - [`outer_blocks`]: Outer `64×64` Multi-Block Pool (`O(L)` event compression, QK block routing,
//!   real off-diagonal crowding auto-freeze, nonlinear `ReLU²` multi-cause judgment).
//! - [`inner_algebra`]: Inner `8×8` Self-Organizing Matrix Engine (non-commutative chaining,
//!   dynamic context stars, unified 3-family pure algebraic reverse, Gödel `min` spotlight).
//! - [`causal_engine`]: Two-Layer Causal Engine & Dual-Track Dirty-Paragraph Narrative Tracker.
//! - [`bridge_qk`]: Decoupled Semantic Bridge (`M_sem · (I + P[rb])`), Pure `O(n)` Leave-One-Out
//!   Causal Impact `Δ`, Saturation Auto-Shelling Pool (`SaturationShellPool`), and `ΔProgress`
//!   Query-Directed Shell Routing.
//! - [`hierarchical_folding`]: Multi-Level Closed-Loop Folding (`L1..L4 -> H1 -> H2`),
//!   Anchor-Broadcast Drift Pruning, and Unsupervised 4-Hop Displacement Concept Emergence.
//! - [`projector_logic`]: Differentiable `8×8` Subspace Projector Logic Rooms ($\Pi = I - (I+BB^T)^{-1}$),
//!   Zero-Shot Contrapositive Self-Negation ($I - \Pi$), Pure Matrix-Subtraction Counterexamples,
//!   Zero-Dilution `SparsePolarityGate`, and Unsupervised Concept/Causal-Edge Extraction.
//! - [`scratchpad`]: Ephemeral Dynamic `(8K)×(8K)` Block-Orthogonal Working-Memory Scratchpad ->
//!   Optimal `8×8` Shortcut Distillation -> Immediate Release + `beam=3` Hypothesis-First Fast/Slow Solver.
//! - [`persistence`]: Bit-Exact Versioned `HCV2` Binary Serialization & `0-bit` Checksum Audit.

pub mod bridge_qk;
pub mod causal_engine;
pub mod converter;
pub mod hierarchical_folding;
pub mod hippocampus;
pub mod inner_algebra;
pub mod math64;
pub mod outer_blocks;
pub mod persistence;
pub mod projector_logic;
pub mod scratchpad;

pub use bridge_qk::{
    BridgeQKGrad, BridgeReadout, DecoupledBridgeQK64, SaturationShellPool, ShellAuditReport,
    TokenLooStats, BRIDGE_REL_BUCKETS,
};
pub use causal_engine::{DualTrackNarrativeTracker, TwoLayerCausalEngine};
pub use converter::WholeSentenceConverter;
pub use hierarchical_folding::{
    H1Macro, H2SuperConcept, HierarchicalFoldingEngine, HierarchicalInferReport, LayerMatch,
    LowerEdge,
};
pub use hippocampus::{EpisodicClause, Hippocampus, IngestOutcome, TimelineFact};
pub use inner_algebra::{InnerAlgebra8, InverseFamily, Spotlight64};
pub use math64::{Mat8, Rng64, Vec64, D, S};
pub use outer_blocks::{EventCompressor64, MultiCauseJudge64, OuterBlockPool, StreamIngestReport};
pub use persistence::{
    CheckpointIntegrityAudit, V2FormalCheckpoint, HCV2_FORMAT_VERSION, HCV2_MAGIC,
};
pub use projector_logic::{
    build_projector, compatible_volume, convert_clause_hybrid_v2, crystallize_proj,
    implies_violation, inclusion_ratio, intersect_proj, negate_proj, projector_bwd,
    segment_preserving_spans, union_proj, ClausePolarityFeatures, ExtractedCausalEdge,
    ProjectorLogicRoom, SparsePolarityGate, SparsePolarityGrad, UnsupervisedCausalExtractor,
};
pub use scratchpad::{
    CandidateSolution, DistilledShortcut8x8, DualSpeedAlgebraicSolver, DualSpeedSolveOutcome,
    EphemeralBlockScratchpad, MultiRoomProblem, ScratchEdge, SlowSearchReport,
};

/// Unified top-level HermitCrab V2 system container bundling the Base Hippocampus,
/// Entry Whole-Sentence Converter, Outer `64×64` Frozen Specialist Pool, Decoupled Bridge Shell Pool,
/// Inner `8×8` Algebra, Multi-Level Hierarchical Folding Engine (`L -> H1 -> H2`),
/// Independent `8×8` Subspace Projector Logic Rooms, Zero-Dilution `SparsePolarityGate`,
/// and Fast/Slow Ephemeral `(8K)×(8K)` Scratchpad Solver (`beam=3`).
pub struct HermitCrabV2 {
    pub hippo: Hippocampus,
    pub converter: WholeSentenceConverter,
    pub outer_pool: OuterBlockPool,
    pub bridge_pool: SaturationShellPool,
    pub inner_algebra: InnerAlgebra8,
    pub folding: HierarchicalFoldingEngine,
    pub logic_rooms: Vec<(String, ProjectorLogicRoom)>,
    pub polarity_gate: SparsePolarityGate,
    pub dual_speed_solver: DualSpeedAlgebraicSolver,
    pub spotlight: Spotlight64,
}

impl HermitCrabV2 {
    pub fn new(rel_names: &[&str], self_name: &str, seed: u64) -> Self {
        Self {
            hippo: Hippocampus::new(),
            converter: WholeSentenceConverter::new(seed),
            outer_pool: OuterBlockPool::new(0.22, 0.95, 0.25, seed + 1000),
            bridge_pool: SaturationShellPool::new(seed + 1500, 0.018, 3, 4),
            inner_algebra: InnerAlgebra8::new(rel_names, self_name, seed + 2000),
            folding: HierarchicalFoldingEngine::new(0.35, 0.35, 0.35),
            logic_rooms: Vec::new(),
            polarity_gate: SparsePolarityGate::new(seed + 2500),
            dual_speed_solver: DualSpeedAlgebraicSolver::new(),
            spotlight: Spotlight64::new(),
        }
    }

    /// Grow and register a new `0-bit`-frozen independent `8×8` Subspace Projector Logic Room.
    pub fn add_projector_logic_room(
        &mut self,
        room_name: &str,
        edges: &[(String, String)],
        seed: u64,
    ) -> usize {
        let room = ProjectorLogicRoom::from_extracted_edges(edges, seed);
        let idx = self.logic_rooms.len();
        self.logic_rooms.push((room_name.to_string(), room));
        idx
    }

    /// Ingest raw whole sentences through Hippocampus deduplication (`1× == 10,000×`):
    /// returns ONLY newly seen clauses encoded for unsupervised `WholeSentenceConverter` updates.
    pub fn ingest_paragraph_for_converter(&mut self, paragraph_id: usize, raw_paragraph: &str) -> Vec<Vec<usize>> {
        let mut new_encoded = Vec::new();
        for clause in Hippocampus::split_natural_clauses(raw_paragraph) {
            let words = self.hippo.segment_clause(&clause, true);
            if words.len() < 2 {
                continue;
            }
            let outcome = self.hippo.ingest_words(paragraph_id, &words);
            if outcome.is_new_for_reasoning {
                new_encoded.push(self.converter.encode_strings_mut(&outcome.words));
            }
        }
        new_encoded
    }

    /// Audit all `0-bit` freeze invariants across the converter, outer block pool,
    /// decoupled bridge shell pool, and projector logic rooms.
    pub fn audit_0bit_integrity(&self) -> (bool, usize, usize) {
        let conv_ok = !self.converter.is_frozen() || self.converter.verify_frozen_0bit();
        let (blocks_ok, blocks_frozen) = self.outer_pool.verify_all_frozen_0bit();
        let (shells_ok, shells_frozen) = self.bridge_pool.verify_all_frozen_0bit();
        let rooms_frozen = self.logic_rooms.iter().filter(|(_, r)| r.is_frozen()).count();
        let rooms_ok = self
            .logic_rooms
            .iter()
            .filter(|(_, r)| r.is_frozen() && r.verify_frozen_0bit())
            .count();
        (
            conv_ok
                && blocks_ok == blocks_frozen
                && shells_ok == shells_frozen
                && rooms_ok == rooms_frozen,
            blocks_ok + shells_ok + rooms_ok,
            blocks_frozen + shells_frozen + rooms_frozen,
        )
    }
}
