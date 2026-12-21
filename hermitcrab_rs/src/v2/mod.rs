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
//! - [`clamped_relay`]: Ephemeral `64×64` (4,096D) Bilateral Clamped Relay + 2-Beam Gram-Schmidt
//!   In-Table Orthogonal Spotlight + `DecoupledBridgeQK64` Dual-Anchor Fusion + `8×8` `GL(8)` Tree Crystallizer.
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
pub mod clamped_relay;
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
pub use crate::hippocampus_v2::{
    episodic::{EpisodicOrderConflict, RealizeRequest, RealizeResult, RealizeSource},
    function_gate::WordRoleClass,
    HippocampusV2, HippocampusV2Config, MaterialBriefing, MaterialRecallSource, ReadOutput,
};
pub use causal_engine::{DualTrackNarrativeTracker, TwoLayerCausalEngine};
pub use clamped_relay::{
    ClampedBridgeReadout, ClampedRelay4096, ClampedRelayConfig, ClampedRelayGrad,
    ClampedTableCache, FrozenZ0Table, GapRecoveryReadout,
};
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

/// Verified verbatim material returned by `HermitCrabV2::recall_and_verify_qa`:
/// strictly preserves the Hippocampus's original verbatim text without ever rewriting it,
/// while attaching Mini-BERT order-conflict and reasoning audit diagnostics.
#[derive(Clone, Debug)]
pub struct VerifiedMaterialHit {
    pub entry_id: usize,
    pub verbatim_text: String,
    pub recall_source: MaterialRecallSource,
    pub matched_cues: usize,
    pub verbatim_idf: f64,
    pub surface_sim: f64,
    pub exact_order_match: bool,
    pub order_conflict_detected: bool,
    pub order_conflicts: Vec<EpisodicOrderConflict>,
    pub query_fluency_energy: f64,
}

/// Verified backward logic-gap recovery delivered through Mini-BERT Hippocampus:
/// includes the verbatim recovered episode, logical closure violation, and natural-language
/// realization produced strictly by `HippocampusV2::realize_sentence` (ZERO hardcoded templates!).
#[derive(Clone, Debug)]
pub struct VerifiedGapRecovery {
    pub episode_id: usize,
    pub paragraph_id: usize,
    pub concept_name: String,
    pub verbatim_evidence: String,
    pub score: f64,
    pub logic_violation: f64,
    pub realized: RealizeResult,
}

/// Unified top-level HermitCrab V2 system container bundling the Mini-BERT Base Hippocampus
/// (`hippo_bert`), Legacy Timeline Ledger (`hippo`), Entry Whole-Sentence Converter,
/// Outer `64×64` Frozen Specialist Pool, Decoupled Bridge Shell Pool, Ephemeral 4,096D
/// Clamped Relay (`clamped_relay`), Inner `8×8` Algebra, Multi-Level Hierarchical Folding Engine,
/// Independent `8×8` Subspace Projector Logic Rooms, Zero-Dilution `SparsePolarityGate`,
/// and Fast/Slow Ephemeral `(8K)×(8K)` Scratchpad Solver (`beam=3`).
pub struct HermitCrabV2 {
    pub hippo: Hippocampus,
    pub hippo_bert: HippocampusV2,
    pub converter: WholeSentenceConverter,
    pub outer_pool: OuterBlockPool,
    pub bridge_pool: SaturationShellPool,
    pub clamped_relay: ClampedRelay4096,
    pub inner_algebra: InnerAlgebra8,
    pub folding: HierarchicalFoldingEngine,
    pub logic_rooms: Vec<(String, ProjectorLogicRoom)>,
    pub polarity_gate: SparsePolarityGate,
    pub dual_speed_solver: DualSpeedAlgebraicSolver,
    pub spotlight: Spotlight64,
}

impl HermitCrabV2 {
    pub fn new(rel_names: &[&str], self_name: &str, seed: u64) -> Self {
        let mut hb_cfg = HippocampusV2Config::default();
        hb_cfg.encoder_cfg.seed = seed.wrapping_add(500);
        Self {
            hippo: Hippocampus::new(),
            hippo_bert: HippocampusV2::new(hb_cfg),
            converter: WholeSentenceConverter::new(seed),
            outer_pool: OuterBlockPool::new(0.22, 0.95, 0.25, seed + 1000),
            bridge_pool: SaturationShellPool::new(seed + 1500, 0.018, 3, 4),
            clamped_relay: ClampedRelay4096::default_fused(seed + 1750),
            inner_algebra: InnerAlgebra8::new(rel_names, self_name, seed + 2000),
            folding: HierarchicalFoldingEngine::new(0.35, 0.35, 0.35),
            logic_rooms: Vec::new(),
            polarity_gate: SparsePolarityGate::new(seed + 2500),
            dual_speed_solver: DualSpeedAlgebraicSolver::new(),
            spotlight: Spotlight64::new(),
        }
    }

    /// Memorize a verbatim text episode into the Mini-BERT Hippocampus (`hippo_bert`, 0% forgetting,
    /// exact inverted index + private surface semantic key + LCS skeletons) AND admit its tokens
    /// into the reasoning converter & timeline ledger.
    pub fn memorize_verbatim_episode(
        &mut self,
        paragraph_id: usize,
        raw_text: &str,
    ) -> (usize, Vec<usize>) {
        let ep_id = self.hippo_bert.memorize_new_sentence(raw_text);
        let words = self
            .hippo_bert
            .episodic
            .entry(ep_id)
            .map(|e| e.tokens.clone())
            .unwrap_or_default();
        let outcome = self.hippo.ingest_words(paragraph_id, &words);
        let enc = if outcome.is_new_for_reasoning {
            self.converter.encode_strings_mut(&outcome.words)
        } else {
            Vec::new()
        };
        (ep_id, enc)
    }

    /// Hippocampus-first QA retrieval & reasoning verification:
    /// 1. Mini-BERT Hippocampus (`hippo_bert`) retrieves verbatim source materials via BOTH exact
    ///    un-diluted sparse IDF AND private Mini-BERT surface semantics (catches zero-overlap queries
    ///    without any hardcoded `y + 0.85 * x_raw` patch!).
    /// 2. Preserves every verbatim source text intact (NEVER distorts or overwrites original facts!).
    /// 3. Attaches Mini-BERT order-conflict (`EpisodicOrderConflict`) and fluency (`SwapHead`) flags
    ///    so role-reversals (`韩信封刘邦` vs `刘邦封韩信`) are explicitly caught!
    /// 4. Returns empty (`∅`) when neither exact cues nor Mini-BERT surface recall clear the null floor.
    pub fn recall_and_verify_qa(&self, query: &str, top_k: usize) -> Vec<VerifiedMaterialHit> {
        let read = self.hippo_bert.read_sentence(query);
        let materials = self.hippo_bert.recall_materials(query, top_k);
        materials
            .into_iter()
            .map(|m| {
                let conflict_flag = !m.order_conflicts.is_empty();
                VerifiedMaterialHit {
                    entry_id: m.entry_id,
                    verbatim_text: m.raw_text,
                    recall_source: m.recall_source,
                    matched_cues: m.matched_cues,
                    verbatim_idf: m.verbatim_idf,
                    surface_sim: m.surface_sim,
                    exact_order_match: m.exact_order_match,
                    order_conflict_detected: conflict_flag,
                    order_conflicts: m.order_conflicts,
                    query_fluency_energy: read.fluency_energy,
                }
            })
            .collect()
    }

    /// Distance-agnostic backward logic-gap recovery driven by Mini-BERT [`HippocampusV2`]:
    /// 1. Computes unexplained `8×8` subspace residual `Π_gap -> q_gap` inside `logic_rooms[room_idx]`.
    /// 2. Uses `hippo_bert`'s learned `FunctionWordGate` (`Content/Switch => 1.0, Glue => 0.0`) to drive
    ///    `ClampedRelay4096::score_bilateral_episode_presence_gated` — **ZERO physical-distance decay**
    ///    across intervening glue/filler tokens!
    /// 3. Verifies strict logical closure `implies_violation < 0.05` and verbalizes strictly via
    ///    `hippo_bert.realize_sentence` (`EpisodicVerbatim` / `SkeletonRealized`, ZERO hardcoded templates!).
    pub fn recover_logic_gap_via_hippo_bert(
        &self,
        room_idx: usize,
        obs_concept: &str,
        ruled_out: &[&str],
        current_paragraph_id: usize,
    ) -> Option<VerifiedGapRecovery> {
        let (_, room) = self.logic_rooms.get(room_idx)?;
        let (pi_gap, q_gap, _) =
            room.build_unexplained_gap_query(&self.converter, obs_concept, ruled_out)?;

        let mut hits: Vec<(usize, usize, f64, String, String)> = Vec::new();
        for (ep_idx, ep) in self.hippo.episodes().iter().enumerate() {
            let raw_text: String = ep.words.concat();
            let read = self.hippo_bert.read_sentence(&raw_text);
            let token_w: Vec<f64> = ep
                .words
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    match read.token_roles.get(i).copied().unwrap_or(WordRoleClass::Content) {
                        WordRoleClass::Glue => 0.0,
                        WordRoleClass::Content | WordRoleClass::Switch => 1.0,
                    }
                })
                .collect();
            let ys = self.converter.convert_clause_strings(&ep.words);
            let (sc, tok_idx) = self
                .clamped_relay
                .score_bilateral_episode_presence_gated(&ys, &token_w, &q_gap);
            if sc > 1e-4 {
                let tok = ep.words[tok_idx].clone();
                if ep.paragraph_id == current_paragraph_id {
                    if let Some(pf) = room.proj(&tok) {
                        let viol = implies_violation(&pf, &pi_gap);
                        if viol < 0.05 {
                            let (seg_keys, _) = self.hippo_bert.segment_text(&tok);
                            let req = RealizeRequest {
                                key_words: if seg_keys.is_empty() {
                                    vec![tok.clone()]
                                } else {
                                    seg_keys
                                },
                                forbidden_words: ruled_out.iter().map(|s| (*s).to_string()).collect(),
                                directed_hints: Vec::new(),
                                frame_hint: None,
                            };
                            let realized = self.hippo_bert.realize_sentence(&req);
                            return Some(VerifiedGapRecovery {
                                episode_id: ep_idx,
                                paragraph_id: ep.paragraph_id,
                                concept_name: tok,
                                verbatim_evidence: raw_text,
                                score: sc,
                                logic_violation: viol,
                                realized,
                            });
                        }
                    }
                } else {
                    hits.push((ep_idx, ep.paragraph_id, sc, tok, raw_text));
                }
            }
        }
        hits.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (ep_idx, pid, sc, tok, raw_text) in hits {
            if let Some(pf) = room.proj(&tok) {
                let viol = implies_violation(&pf, &pi_gap);
                if viol < 0.05 {
                    let (seg_keys, _) = self.hippo_bert.segment_text(&tok);
                    let req = RealizeRequest {
                        key_words: if seg_keys.is_empty() {
                            vec![tok.clone()]
                        } else {
                            seg_keys
                        },
                        forbidden_words: ruled_out.iter().map(|s| (*s).to_string()).collect(),
                        directed_hints: Vec::new(),
                        frame_hint: None,
                    };
                    let realized = self.hippo_bert.realize_sentence(&req);
                    return Some(VerifiedGapRecovery {
                        episode_id: ep_idx,
                        paragraph_id: pid,
                        concept_name: tok,
                        verbatim_evidence: raw_text,
                        score: sc,
                        logic_violation: viol,
                        realized,
                    });
                }
            }
        }
        None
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

    /// Run the fused two-stage relation extraction pipeline:
    /// Stage 1 ([`DecoupledBridgeQK64`]) computes the LOO semantic bridge and dual-anchor sparse QK
    /// token weights `√(s_ik · s_mk)`; Stage 2 ([`ClampedRelay4096`]) runs the ephemeral 4,096D
    /// bilateral clamped relay and crystallizes into an invertible `8×8` `GL(8)` operator (`0` live
    /// 4,096D floats retained).
    pub fn extract_fused_bridge(
        &self,
        shell: &DecoupledBridgeQK64,
        ys: &[Vec64],
        sp: usize,
        op: usize,
        mask_tgt: bool,
        gl8_alpha: f64,
    ) -> (BridgeReadout, ClampedBridgeReadout) {
        let ro_main = shell.extract_loo_semantic_bridge_and_progress(ys, sp, op);
        let token_w = ClampedRelay4096::dual_anchor_qk_weights(shell, ys, sp, op, mask_tgt);
        let ro_clamp = self
            .clamped_relay
            .extract_gated_bridge_and_crystallize(ys, &token_w, sp, op, gl8_alpha);
        (ro_main, ro_clamp)
    }

    /// Closed-loop backward logic-gap recovery (`Π_gap -> q_gap -> Z_0 Bilateral Spotlight -> Hippocampus`):
    /// 1. Computes the unexplained `8×8` subspace residual `Π_gap = Π_obs ∧ ¬Π_ruled_1 ∧ ...` in `logic_rooms[room_idx]`
    ///    and encodes it into a 64D query `q_gap` (zero keyword rules!).
    /// 2. Probes `current_paragraph_id` first; if silent (foreshadowing missing from current paragraph),
    ///    escalates `q_gap` back across all earlier [`Hippocampus`] episodic paragraphs using true bilateral
    ///    `Z_0` presence scoring (catching start, middle, and final-position clues equally).
    /// 3. Verifies strict logical closure `implies_violation(Π_found, Π_gap) < 0.05` before returning
    ///    `Some((paragraph_id, concept_name, score, violation))`, or returns honest `None` (`∅`) when absent!
    pub fn recover_logic_gap_from_hippocampus(
        &self,
        room_idx: usize,
        obs_concept: &str,
        ruled_out: &[&str],
        current_paragraph_id: usize,
    ) -> Option<(usize, String, f64, f64)> {
        let (_, room) = self.logic_rooms.get(room_idx)?;
        let (pi_gap, q_gap, _) = room.build_unexplained_gap_query(&self.converter, obs_concept, ruled_out)?;

        // Probe current paragraph first, then escalate to earlier Hippocampus episodes if silent
        let mut hits: Vec<(usize, f64, String)> = Vec::new();
        for ep in self.hippo.episodes() {
            let ys = self.converter.convert_clause_strings(&ep.words);
            let (sc, tok_idx) = self.clamped_relay.score_bilateral_episode_presence(&ys, &q_gap);
            if sc > 1e-4 {
                if ep.paragraph_id == current_paragraph_id {
                    if let Some(pf) = room.proj(&ep.words[tok_idx]) {
                        let viol = implies_violation(&pf, &pi_gap);
                        if viol < 0.05 {
                            return Some((ep.paragraph_id, ep.words[tok_idx].clone(), sc, viol));
                        }
                    }
                } else {
                    hits.push((ep.paragraph_id, sc, ep.words[tok_idx].clone()));
                }
            }
        }
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (pid, sc, tok) in hits {
            if let Some(pf) = room.proj(&tok) {
                let viol = implies_violation(&pf, &pi_gap);
                if viol < 0.05 {
                    return Some((pid, tok, sc, viol));
                }
            }
        }
        None
    }

    /// Audit all `0-bit` freeze invariants across the converter, Mini-BERT Hippocampus surface recall,
    /// outer block pool, decoupled bridge shell pool, clamped relay organ, and projector logic rooms.
    pub fn audit_0bit_integrity(&self) -> (bool, usize, usize) {
        let conv_ok = !self.converter.is_frozen() || self.converter.verify_frozen_0bit();
        let hb_surf_frozen = usize::from(self.hippo_bert.is_surface_recall_frozen());
        let hb_surf_ok = usize::from(
            self.hippo_bert.is_surface_recall_frozen()
                && self.hippo_bert.verify_surface_recall_frozen_0bit(),
        );
        let relay_frozen = usize::from(self.clamped_relay.is_frozen());
        let relay_ok = usize::from(
            self.clamped_relay.is_frozen() && self.clamped_relay.verify_frozen_0bit(),
        );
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
                && hb_surf_ok == hb_surf_frozen
                && relay_ok == relay_frozen
                && blocks_ok == blocks_frozen
                && shells_ok == shells_frozen
                && rooms_ok == rooms_frozen,
            blocks_ok + shells_ok + rooms_ok + relay_ok + hb_surf_ok,
            blocks_frozen + shells_frozen + rooms_frozen + relay_frozen + hb_surf_frozen,
        )
    }
}
