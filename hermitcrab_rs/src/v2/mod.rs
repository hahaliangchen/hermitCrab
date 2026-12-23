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
    bert512::Hippocampus512,
    episodic::{EpisodicOrderConflict, RealizeRequest, RealizeResult, RealizeSource},
    function_gate::WordRoleClass,
    math_hippo::{MathHippocampus512, MathSolveOutcome},
    math_kernel::{audit_math_numbers_in_chinese, audit_math_numbers_strict},
    HippocampusPort, HippocampusV2, HippocampusV2Config, MaterialBriefing, MaterialRecallSource,
    ReadOutput,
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
    CheckpointIntegrityAudit, V2FormalCheckpoint, HCV2_FORMAT_VERSION, HCV2_FORMAT_VERSION_V1,
    HCV2_MAGIC,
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

/// Summary returned by [`HermitCrabV2::learn_paragraph`] during online streaming learning.
#[derive(Clone, Debug)]
pub struct LearnParagraphReport {
    pub paragraph_id: usize,
    pub clauses_seen: usize,
    pub new_clauses_memorized: usize,
    pub duplicate_clauses_skipped: usize,
    pub extracted_causal_edges: Vec<(String, String)>,
    pub created_logic_room: Option<(String, Vec<String>)>,
}

/// Honest resolution category for [`HermitCrabV2::answer_question`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QaResolutionKind {
    /// Mini-BERT Hippocampus caught a same-bag reversed-order conflict (`A封B` vs `B封A`).
    OrderConflictRejected,
    /// Verified by an `8×8` Subspace Projector Logic Room (implies / contrapositive / fallacy / contradiction).
    LogicMultiHopVerified,
    /// Missing premise recovered via backward `Π_gap -> q_gap` on distance-agnostic `Z_0` into Hippocampus.
    GapRecoveredFromHippocampus,
    /// Verbatim source material recalled directly by Hippocampus (exact sparse IDF and/or private surface key).
    HippocampusVerbatim,
    /// No organ cleared the verification floor — honest abstention (`∅`).
    AbstainedEmpty,
}

/// Per-organ diagnostic trace attached to every [`UnifiedQaOutcome`] so real-world failures expose
/// exactly which organ fired, abstained, or hit its capacity ceiling.
#[derive(Clone, Debug)]
pub struct QaDiagnosticTrace {
    pub tokens: Vec<String>,
    pub token_roles: Vec<WordRoleClass>,
    pub query_fluency_energy: f64,
    pub hippo_hits: usize,
    pub hippo_top_source: Option<MaterialRecallSource>,
    pub hippo_top_idf: f64,
    pub hippo_top_surface_sim: f64,
    pub hippo_null_floor: f64,
    pub order_conflict_count: usize,
    pub matched_logic_room: Option<String>,
    pub matched_concepts: Vec<(String, bool)>,
    pub logic_violation: Option<f64>,
    pub logic_compat_vol: Option<f64>,
    pub logic_counterexamples: Vec<String>,
    pub gap_recovery_score: Option<f64>,
    pub latency_us: u128,
}

/// Unified end-to-end QA result from [`HermitCrabV2::answer_question`].
#[derive(Clone, Debug)]
pub struct UnifiedQaOutcome {
    pub kind: QaResolutionKind,
    /// Primary natural-language response (verbatim evidence, realized recovery, logic verdict, or `∅`).
    pub answer: String,
    /// Supporting verbatim source hits from Hippocampus (never overwritten).
    pub material_hits: Vec<VerifiedMaterialHit>,
    /// Optional backward gap-recovery record when `GapRecoveredFromHippocampus` triggered.
    pub gap_recovery: Option<VerifiedGapRecovery>,
    /// Detailed per-organ diagnostic trace.
    pub trace: QaDiagnosticTrace,
}

/// Unified top-level HermitCrab V2 system container bundling the Mini-BERT Base Hippocampus
/// (`hippo_bert`), Legacy Timeline Ledger (`hippo`), Entry Whole-Sentence Converters (`converter` +
/// `char_converter`), Outer `64×64` Frozen Specialist Pool, Decoupled Bridge Shell Pool, Ephemeral
/// 4,096D Clamped Relay (`clamped_relay`), Inner `8×8` Algebra, Multi-Level Hierarchical Folding
/// Engine, Independent `8×8` Subspace Projector Logic Rooms, Identity-Anchored Polarity Bridge +
/// Zero-Dilution `SparsePolarityGate`, and Fast/Slow Ephemeral `(8K)×(8K)` Scratchpad Solver (`beam=3`).
pub struct HermitCrabV2 {
    pub hippo: Hippocampus,
    pub hippo_bert: HippocampusV2,
    /// Optional GPU-trained 512D × 4-Layer Standard Transformer Hippocampus (`HCB5`, `0-bit` frozen).
    /// When attached, takes priority over the lightweight 64D `hippo_bert` for all read/recall/seg ops.
    pub hippo_512: Option<Hippocampus512>,
    /// Optional independent Elementary Math Hippocampus #2 (`HippocampusPort`, `0-bit` frozen):
    /// performs multi-step tool-calling (`math_kernel.rs`) & Grade 1-6 math concept recall,
    /// then hands verified step outlines across the Symbolic Bus to Chinese Hippocampus #1!
    pub math_hippo: Option<MathHippocampus512>,
    pub converter: WholeSentenceConverter,
    pub char_converter: WholeSentenceConverter,
    pub outer_pool: OuterBlockPool,
    pub bridge_pool: SaturationShellPool,
    pub role_shell_mu: Vec<Vec64>,
    pub pol_bridge: Option<Box<DecoupledBridgeQK64>>,
    pub r_imp_proto: Vec64,
    pub r_bg_proto: Vec64,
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
            hippo_512: None,
            math_hippo: None,
            converter: WholeSentenceConverter::new(seed),
            char_converter: WholeSentenceConverter::new(seed.wrapping_add(1)),
            outer_pool: OuterBlockPool::new(0.22, 0.95, 0.25, seed + 1000),
            bridge_pool: SaturationShellPool::new(seed + 1500, 0.018, 3, 4),
            role_shell_mu: Vec::new(),
            pol_bridge: None,
            r_imp_proto: [0.0; D],
            r_bg_proto: [0.0; D],
            clamped_relay: ClampedRelay4096::default_fused(seed + 1750),
            inner_algebra: InnerAlgebra8::new(rel_names, self_name, seed + 2000),
            folding: HierarchicalFoldingEngine::new(0.35, 0.35, 0.35),
            logic_rooms: Vec::new(),
            polarity_gate: SparsePolarityGate::new(seed + 2500),
            dual_speed_solver: DualSpeedAlgebraicSolver::new(),
            spotlight: Spotlight64::new(),
        }
    }

    /// Boot a live [`HermitCrabV2`] engine directly from a cold-loaded [`V2FormalCheckpoint`]
    /// (supports both `HCV2 v1` and `HCV2 v2` files, keeping every frozen organ `0-bit` intact).
    pub fn from_checkpoint(ckpt: V2FormalCheckpoint) -> Self {
        let seed = ckpt.seed;
        let mut engine = Self::new(&["己", "引发", "排除"], "己", seed);
        engine.converter = ckpt.word_conv_role;
        engine.char_converter = ckpt.char_conv_role;
        engine.bridge_pool.frozen_shells = ckpt.role_shells;
        engine.role_shell_mu = ckpt.role_shell_mu;
        engine.pol_bridge = Some(ckpt.pol_bridge);
        engine.polarity_gate = ckpt.pol_gate;
        engine.r_imp_proto = ckpt.r_imp_proto;
        engine.r_bg_proto = ckpt.r_bg_proto;
        engine.logic_rooms = ckpt.logic_rooms;
        engine.dual_speed_solver.shortcuts = ckpt.shortcuts;
        if let Some(cr) = ckpt.clamped_relay {
            engine.clamped_relay = cr;
        }
        if let Some(hb) = ckpt.hippo_bert {
            // Mirror memorized verbatim entries into the lightweight episode ledger (paragraph 0)
            for (idx, e) in hb.episodic.entries().iter().enumerate() {
                let _ = engine.hippo.ingest_words(idx, &e.tokens);
            }
            engine.hippo_bert = hb;
        }
        engine
    }

    /// Snapshot the current live [`HermitCrabV2`] engine into a bit-exact `HCV2 v2` checkpoint.
    /// Requires at least one frozen bridge shell and a calibrated polarity bridge.
    pub fn to_checkpoint(
        &self,
        run_id: &str,
        profile: &str,
        seed: u64,
        total_sentences_trained: usize,
        wave_boundaries: Vec<(String, usize)>,
    ) -> Result<V2FormalCheckpoint, String> {
        let pol_bridge = self
            .pol_bridge
            .as_ref()
            .cloned()
            .ok_or_else(|| "Cannot export V2FormalCheckpoint without pol_bridge".to_string())?;
        Ok(V2FormalCheckpoint {
            version: HCV2_FORMAT_VERSION,
            run_id: run_id.to_string(),
            profile: profile.to_string(),
            seed,
            total_sentences_trained,
            wave_boundaries,
            word_conv_role: self.converter.clone(),
            char_conv_role: self.char_converter.clone(),
            role_shells: self.bridge_pool.frozen_shells.clone(),
            role_shell_mu: self.role_shell_mu.clone(),
            pol_bridge,
            pol_gate: self.polarity_gate.clone(),
            r_imp_proto: self.r_imp_proto,
            r_bg_proto: self.r_bg_proto,
            logic_rooms: self.logic_rooms.clone(),
            shortcuts: self.dual_speed_solver.shortcuts.clone(),
            clamped_relay: Some(self.clamped_relay.clone()),
            hippo_bert: Some(self.hippo_bert.clone()),
        })
    }

    /// Attach a GPU-trained 512D × 4-Layer Transformer Hippocampus (`HCB5`) to this live engine.
    pub fn attach_hippo_512(&mut self, hb512: Hippocampus512) {
        self.hippo_512 = Some(hb512);
    }

    /// Cold-load and attach a `HCB5` 512D Hippocampus binary file directly from disk.
    pub fn load_hippo_512<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let hb512 = Hippocampus512::load_hcb5(path)?;
        self.hippo_512 = Some(hb512);
        Ok(())
    }

    /// Mount a GPU-trained `HCR3` Prefix-Causal Speaking Organ inside the 512D Hippocampus.
    pub fn load_realizer_hcr3<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let Some(ref mut h5) = self.hippo_512 else {
            return Err("挂载 HCR3 说话嘴之前必须先通过 --hippo-512 挂载 512D 海马体".to_string());
        };
        h5.load_realizer_hcr3(path)
    }

    /// Segment a Chinese clause using the active Hippocampus (`Hippocampus512` if attached, else
    /// 64D `HippocampusV2`) open vocabulary (strips pure punctuation tokens; ZERO `jieba`!).
    pub fn segment_open_words(&self, text: &str) -> Vec<String> {
        let (toks, _) = if let Some(ref h5) = self.hippo_512 {
            h5.segment_text(text.trim())
        } else {
            self.hippo_bert.segment_text(text.trim())
        };
        toks.into_iter()
            .filter(|t| {
                !t.is_empty()
                    && !t.chars().all(|c| {
                        crate::hippocampus_v2::bootstrap_seg::is_boundary_punct(c)
                    })
            })
            .collect()
    }

    /// Load an external knowledge file (`.tsv/.tsv.gz/.jsonl/.jsonl.gz/.txt/.md`) into the mounted
    /// 512D Hippocampus Vector-RAG bank (strictly preserves module separation: Hippocampus owns
    /// episodic/RAG memory, Reasoning Layer weights stay 0-bit untouched!).
    pub fn load_rag_knowledge_file(
        &mut self,
        path: &std::path::Path,
        max_entries: usize,
    ) -> Result<(usize, usize), String> {
        let Some(ref mut h5) = self.hippo_512 else {
            return Err("未挂载 512D 海马体（请传入 --hippo-512 <hippo_512d.hcb> 后再加载向量化 RAG 资料库）".to_string());
        };
        if path.extension().and_then(|s| s.to_str()) == Some("hrag") {
            h5.load_rag_index(path)
        } else {
            h5.ingest_rag_file(path, max_entries)
        }
    }

    /// Persist the mounted 512D Hippocampus's pre-encoded Vector-RAG bank to a binary `.hrag` index.
    pub fn save_rag_index_file(&self, path: &std::path::Path) -> Result<usize, String> {
        let Some(ref h5) = self.hippo_512 else {
            return Err("未挂载 512D 海马体".to_string());
        };
        h5.save_rag_index(path)
    }

    /// Look up the optional Vector-RAG source label for a recalled Hippocampus entry id.
    pub fn rag_source_of(&self, entry_id: usize) -> Option<&str> {
        self.hippo_512
            .as_ref()
            .and_then(|h5| h5.source_of_entry(entry_id))
    }

    /// Format a verified [`UnifiedQaOutcome`] into a natural, grounded Chinese conversational &
    /// logic-debate response: combines Reasoning Layer's verified inner-meaning proof (deduction,
    /// contrapositive, fallacy rebuttal + counterexamples, contradiction, or `q_gap` recovery)
    /// with Hippocampus's verbatim / Vector-RAG source evidence — NEVER fabricating beyond proof!
    pub fn format_debate_response(&self, out: &UnifiedQaOutcome) -> String {
        let tr = &out.trace;
        let top_rag_cite = out.material_hits.first().map(|h| {
            if let Some(src) = self.rag_source_of(h.entry_id) {
                format!("「{}」（来源：{}）", h.verbatim_text, src)
            } else {
                format!("「{}」", h.verbatim_text)
            }
        });

        match out.kind {
            QaResolutionKind::OrderConflictRejected => {
                format!(
                    "这里存在明显的主宾/角色颠倒，我不能认同。{}\n  · 核验依据：海马体原话记忆与当前陈述的语序直接冲突，已拦截以防张冠李戴。",
                    out.answer
                )
            }
            QaResolutionKind::LogicMultiHopVerified => {
                let rname = tr.matched_logic_room.as_deref().unwrap_or("逻辑房");
                let viol = tr.logic_violation.unwrap_or(1.0);
                let compat = tr.logic_compat_vol.unwrap_or(1.0);
                let pair_info = if tr.matched_concepts.len() >= 2 {
                    let (ref ca, pa) = tr.matched_concepts[0];
                    let (ref cb, pb) = tr.matched_concepts[tr.matched_concepts.len() - 1];
                    Some((ca.as_str(), pa, cb.as_str(), pb))
                } else {
                    None
                };

                let mut body = if let Some((ca, pa, cb, pb)) = pair_info {
                    if viol < 0.08 {
                        if !pa && !pb {
                            format!(
                                "成立（逆否律推演通过）。既然已经排除了「{}」，由逻辑房「{}」中的因果链逆否反推，必然可以断定没有发生「{}」（逻辑违背度 viol={:.4}）。",
                                ca, rname, cb, viol
                            )
                        } else {
                            format!(
                                "成立（多跳因果推演通过）。在逻辑房「{}」的因果结构中，一旦「{}」成立，就会沿因果链必然推导出「{}」（逻辑违背度 viol={:.4}）。",
                                rname, ca, cb, viol
                            )
                        }
                    } else if out.answer.starts_with("无因果关联") {
                        format!(
                            "这两件事属于彼此独立的因果支路，不能由「{}」推出「{}」。在逻辑房「{}」中，二者分属不同连通支路、没有因果传导关系（违背度 viol={:.4}）。",
                            ca, cb, rname, viol
                        )
                    } else if compat < 0.08 {
                        let sa = if pa { format!("存在「{}」", ca) } else { format!("不存在「{}」", ca) };
                        let sb = if pb { format!("存在「{}」", cb) } else { format!("不存在「{}」", cb) };
                        format!(
                            "这两个陈述自相矛盾，无法同时成立。根据逻辑房「{}」，{} 与 {} 的相容空间几乎为零（compat={:.4}），二者必有一假。",
                            rname, sa, sb, compat
                        )
                    } else if !tr.logic_counterexamples.is_empty() {
                        format!(
                            "这个推论不必然成立（存在反例）。即使出现了「{}」，也不能倒推出一定是「{}」（违背度 viol={:.4}）——在逻辑房「{}」中，还存在其他同样能引发该结果的独立成因：{}。",
                            ca,
                            cb,
                            viol,
                            rname,
                            tr.logic_counterexamples.join("、")
                        )
                    } else {
                        format!(
                            "两者可以相容共存，但没有必然推导关系。{}",
                            out.answer
                        )
                    }
                } else {
                    out.answer.clone()
                };

                if let Some(cite) = top_rag_cite {
                    body.push_str(&format!("\n  · 相关记忆/资料佐证：{}", cite));
                }
                body
            }
            QaResolutionKind::GapRecoveredFromHippocampus => {
                if let Some(ref rec) = out.gap_recovery {
                    format!(
                        "结合你已排除的条件，我从早前记忆中反向回捞到了关键伏笔「{}」：\n  · 原文线索：「{}」\n  · 关联推理：{}（闭环违背度 viol={:.4}，恰好补齐当前未解释的因果缺口）。",
                        rec.concept_name, rec.verbatim_evidence, rec.realized.sentence, rec.logic_violation
                    )
                } else {
                    out.answer.clone()
                }
            }
            QaResolutionKind::HippocampusVerbatim => {
                if let Some(hit) = out.material_hits.first() {
                    if let Some(src) = self.rag_source_of(hit.entry_id) {
                        format!(
                            "根据知识库记忆（来源：{}）：\n  「{}」（向量语义={:.3}, 关键词覆盖={:.2}）",
                            src, hit.verbatim_text, hit.surface_sim, hit.verbatim_idf
                        )
                    } else {
                        format!(
                            "根据已记住的原话事实：\n  「{}」（向量语义={:.3}, 关键词覆盖={:.2}）",
                            hit.verbatim_text, hit.surface_sim, hit.verbatim_idf
                        )
                    }
                } else {
                    out.answer.clone()
                }
            }
            QaResolutionKind::AbstainedEmpty => {
                "我目前没有查到足够可靠的事实资料或逻辑闭环证据，拒绝编造答案（∅）。你可以用 `/learn` 告诉我背景规则，或用 `/rag` 挂载相关资料库后再继续讨论。".to_string()
            }
        }
    }

    /// **Expression Closed-Loop Verification ("思考 -> 开口 -> 海马体+推理层回听自检 -> 闭环放行/开环拦截")**:
    ///
    /// 1. Converts the Reasoning Layer's verified [`UnifiedQaOutcome`] into a compact symbolic
    ///    `[答辩]` / `[常识]` prompt + exact entity & polarity expectations.
    /// 2. Lets the Hippocampus's Prefix-Causal Speaking Organ (`ChineseRealizer512V3`) articulate it
    ///    into fluent natural Chinese on pure CPU.
    /// 3. **Closed-loop re-read audit**: feeds the generated text back through Hippocampus + Reasoning
    ///    Layer rules to verify:
    ///    - Every required entity/fact/counterexample/evidence span is preserved verbatim (blocking
    ///      "刘邦封韩信 -> 韩世嘉封" hallucinations);
    ///    - Negation/polarity/swap intent (`Switch` role & order) is preserved without flipping.
    /// 4. Returns `(final_reply, audit_note)`: passes fluent neural Chinese if verified, or cleanly
    ///    intercepts open-loop drift and falls back to grounded deterministic verbalization.
    pub fn speak_and_verify_debate(&self, query: &str, out: &UnifiedQaOutcome) -> (String, String) {
        let Some(ref h5) = self.hippo_512 else {
            return (self.format_debate_response(out), "未挂载512D海马体(模板忠实直出)".to_string());
        };
        if h5.realizer.is_none() {
            return (self.format_debate_response(out), "未挂载HCR3说话嘴(模板忠实直出)".to_string());
        }

        let tr = &out.trace;
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ExpectedIntent {
            PositiveDeduction,
            ContrapositiveNeg,
            FallacyNotNec,
            Contradiction,
            SwapRejected,
            GapRecovered,
            VerbatimFact,
            Abstain,
        }

        let clean_q = query
            .trim()
            .trim_end_matches(&['？', '?', '吗', '嘛', '么', '。', '！', '!'][..])
            .trim();

        let (prompt, req_entities, intent): (String, Vec<String>, ExpectedIntent) = match out.kind {
            QaResolutionKind::OrderConflictRejected => {
                let fact = out
                    .material_hits
                    .first()
                    .map(|h| h.verbatim_text.trim_end_matches('。').to_string())
                    .unwrap_or_else(|| out.answer.clone());
                let wrong = clean_q.to_string();
                (
                    format!("[答辩] 结论:换位冲突 | 事实:{} | 错误:{}", fact, wrong),
                    vec![fact, wrong],
                    ExpectedIntent::SwapRejected,
                )
            }
            QaResolutionKind::LogicMultiHopVerified => {
                let viol = tr.logic_violation.unwrap_or(1.0);
                let compat = tr.logic_compat_vol.unwrap_or(1.0);
                if tr.matched_concepts.len() >= 2 {
                    let (ref ca, pa) = tr.matched_concepts[0];
                    let (ref cb, pb) = tr.matched_concepts[tr.matched_concepts.len() - 1];
                    if viol < 0.08 {
                        if !pa && !pb {
                            (
                                format!("[答辩] 结论:成立 | 方式:逆否 | 排除:{} | 推出:没有{}", ca, cb),
                                vec![ca.clone(), cb.clone()],
                                ExpectedIntent::ContrapositiveNeg,
                            )
                        } else {
                            (
                                format!("[答辩] 结论:成立 | 方式:正推 | 前提:{} | 推出:{}", ca, cb),
                                vec![ca.clone(), cb.clone()],
                                ExpectedIntent::PositiveDeduction,
                            )
                        }
                    } else if out.answer.starts_with("无因果关联") {
                        return (
                            self.format_debate_response(out),
                            "独立支路隔离(忠实直出)".to_string(),
                        );
                    } else if compat < 0.08 {
                        let c1 = if pa { ca.clone() } else { format!("没有{}", ca) };
                        let c2 = if pb { cb.clone() } else { format!("没有{}", cb) };
                        (
                            format!("[答辩] 结论:矛盾 | 条件1:{} | 条件2:{}", c1, c2),
                            vec![ca.clone(), cb.clone()],
                            ExpectedIntent::Contradiction,
                        )
                    } else if !tr.logic_counterexamples.is_empty() {
                        let ce_str = tr.logic_counterexamples.join("、");
                        let (obs_c, guess_c) = if !pa && !pb {
                            (cb.clone(), ca.clone())
                        } else {
                            (ca.clone(), cb.clone())
                        };
                        let mut ents = vec![obs_c.clone(), guess_c.clone()];
                        for ce in &tr.logic_counterexamples {
                            ents.push(ce.clone());
                        }
                        (
                            format!(
                                "[答辩] 结论:不必然 | 观测:{} | 猜测:{} | 反例:{}",
                                obs_c, guess_c, ce_str
                            ),
                            ents,
                            ExpectedIntent::FallacyNotNec,
                        )
                    } else {
                        return (
                            self.format_debate_response(out),
                            "相容无必推(模板直出)".to_string(),
                        );
                    }
                } else {
                    return (self.format_debate_response(out), "概念不足(模板直出)".to_string());
                }
            }
            QaResolutionKind::GapRecoveredFromHippocampus => {
                if let Some(ref rec) = out.gap_recovery {
                    let ev = rec.verbatim_evidence.trim_end_matches('。').to_string();
                    (
                        format!("[答辩] 结论:回捞伏笔 | 线索:{} | 证据:{}", rec.concept_name, ev),
                        vec![rec.concept_name.clone(), ev],
                        ExpectedIntent::GapRecovered,
                    )
                } else {
                    return (self.format_debate_response(out), "无回捞记录(模板直出)".to_string());
                }
            }
            QaResolutionKind::HippocampusVerbatim => {
                if let Some(hit) = out.material_hits.first() {
                    let ev = hit.verbatim_text.clone();
                    (
                        format!("[常识]{} | 资料:{}", query.trim(), ev),
                        vec![ev.trim_end_matches('。').to_string()],
                        ExpectedIntent::VerbatimFact,
                    )
                } else {
                    return (self.format_debate_response(out), "无原话命中(模板直出)".to_string());
                }
            }
            QaResolutionKind::AbstainedEmpty => (
                "[答辩] 结论:拒答 | 依据:无".to_string(),
                Vec::new(),
                ExpectedIntent::Abstain,
            ),
        };

        let t_sp = std::time::Instant::now();
        let spoken = match h5.speak_prompt(&prompt, 112) {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => {
                return (
                    self.format_debate_response(out),
                    "闭环拦截: 生成为空 -> 降级忠实表达".to_string(),
                );
            }
        };
        let speak_ms = t_sp.elapsed().as_millis();

        // --- Closed-Loop Self-Check ("海马体 + 推理层回听自检") ---
        let mut missing_ents = Vec::new();
        for ent in &req_entities {
            if !ent.is_empty() && !spoken.contains(ent.as_str()) {
                missing_ents.push(ent.clone());
            }
        }

        let reread = h5.read_sentence(&spoken);
        let has_switch = reread
            .token_roles
            .iter()
            .any(|&r| r == WordRoleClass::Switch)
            || spoken.contains('不')
            || spoken.contains('没')
            || spoken.contains('未')
            || spoken.contains("并非")
            || spoken.contains("排除");

        let polarity_ok = match intent {
            ExpectedIntent::PositiveDeduction => {
                !spoken.contains("不必然") && !spoken.contains("矛盾") && !spoken.contains("拒答")
            }
            ExpectedIntent::ContrapositiveNeg => has_switch,
            ExpectedIntent::FallacyNotNec => {
                has_switch
                    && (spoken.contains("不必然")
                        || spoken.contains("不一定")
                        || spoken.contains("未必")
                        || spoken.contains("不能")
                        || spoken.contains("反例"))
            }
            ExpectedIntent::Contradiction => {
                spoken.contains("矛盾") || spoken.contains("冲突") || spoken.contains("无法同时") || spoken.contains("不可能")
            }
            ExpectedIntent::SwapRejected => {
                let pos_fact = req_entities.first().and_then(|e| spoken.find(e.as_str()));
                let pos_wrong = req_entities.get(1).and_then(|e| spoken.find(e.as_str()));
                has_switch && matches!((pos_fact, pos_wrong), (Some(pf), Some(pw)) if pf < pw)
            }
            ExpectedIntent::GapRecovered => true,
            ExpectedIntent::VerbatimFact => true,
            ExpectedIntent::Abstain => {
                spoken.contains("没有") || spoken.contains("拒答") || spoken.contains("不能") || spoken.contains("无法")
            }
        };

        if missing_ents.is_empty() && polarity_ok {
            let mut final_reply = spoken;
            if let Some(hit) = out.material_hits.first() {
                if let Some(src) = self.rag_source_of(hit.entry_id) {
                    if intent == ExpectedIntent::VerbatimFact {
                        final_reply.push_str(&format!("（来源：{}）", src));
                    }
                }
            }
            let note = format!(
                "闭环回检=PASS (实体 {}/{} | 极性/语序一致 | 说话={}ms)",
                req_entities.len(),
                req_entities.len(),
                speak_ms
            );
            (final_reply, note)
        } else {
            let reason = if !missing_ents.is_empty() {
                format!("实体丢失/窜改={:?}", missing_ents)
            } else {
                "极性/逻辑方向不一致".to_string()
            };
            let note = format!(
                "闭环回检=拦截 ({} | 原始草稿=「{}」 | 说话={}ms -> 降级忠实表达)",
                reason, spoken, speak_ms
            );
            (self.format_debate_response(out), note)
        }
    }

    /// **Reasoning-Layer Anchored Essay Composition Closed Loop ("推理层定主题提纲防跑题 -> 海马体执笔成文 -> 回听闭环校验")**:
    ///
    /// Strictly obeys module separation (`AGENTS.md` §3):
    /// - **Reasoning Layer / Planner** owns the root theme gravity field (`theme`) and ordered outline
    ///   beats (`beats`), optionally drawing supporting facts from Hippocampus memory if `beats` is empty;
    /// - **Hippocampus Speaking Organ (`HCR3`)** faithfully articulates the planned beats into fluent,
    ///   non-repetitive native Chinese (`no_repeat_ngram=5`);
    /// - **Anti-Drift Closed-Loop Audit** verifies that the root theme anchor did NOT drift and that
    ///   planned beats are covered (retrying with stricter guard if drift is detected!).
    pub fn compose_essay_closed_loop(&self, theme: &str, beats: &[String]) -> (String, String) {
        let Some(ref h5) = self.hippo_512 else {
            return (String::new(), "未挂载 512D 海马体".to_string());
        };
        if h5.realizer.is_none() {
            return (String::new(), "未挂载 HCR3 说话嘴".to_string());
        }

        let clean_theme = theme.trim();
        let mut active_beats: Vec<String> = beats
            .iter()
            .map(|b| b.trim().to_string())
            .filter(|b| !b.is_empty())
            .collect();

        // If no explicit beats were passed, let Hippocampus recall relevant grounded memories for the theme
        if active_beats.is_empty() {
            let hits = self.recall_and_verify_qa(clean_theme, 3);
            for h in hits {
                active_beats.push(h.verbatim_text.trim_end_matches('。').to_string());
            }
            if active_beats.is_empty() {
                active_beats.push(format!("围绕{}展开描写", clean_theme));
            }
        }

        let outline = active_beats.join(" → ");
        let prompt = format!("[提纲成文] 主题:{} | 提纲:{}", clean_theme, outline);

        // Extract non-Glue content anchors from theme + beats via Hippocampus open segmentation (0 hardcoded lists!)
        let theme_read = h5.read_sentence(clean_theme);
        let theme_anchors: Vec<String> = theme_read
            .tokens
            .iter()
            .zip(theme_read.token_roles.iter())
            .filter(|(t, r)| **r != WordRoleClass::Glue && t.chars().count() >= 1 && !t.chars().all(|c| c.is_ascii_punctuation() || "，。！？；：、“”‘’（）《》、".contains(c)))
            .map(|(t, _)| t.clone())
            .collect();

        let beat_anchors: Vec<Vec<String>> = active_beats
            .iter()
            .map(|b| {
                let rd = h5.read_sentence(b);
                rd.tokens
                    .iter()
                    .zip(rd.token_roles.iter())
                    .filter(|(t, r)| **r != WordRoleClass::Glue && t.chars().count() >= 2)
                    .map(|(t, _)| t.clone())
                    .collect()
            })
            .collect();

        let eval_draft = |txt: &str| -> (bool, usize, usize) {
            let theme_ok = txt.contains(clean_theme)
                || (!theme_anchors.is_empty()
                    && theme_anchors.iter().filter(|a| txt.contains(a.as_str())).count() * 2 >= theme_anchors.len());
            let mut beat_cov = 0usize;
            for anc in &beat_anchors {
                if anc.is_empty() || anc.iter().any(|a| txt.contains(a.as_str())) {
                    beat_cov += 1;
                }
            }
            (theme_ok, beat_cov, beat_anchors.len())
        };

        let t0 = std::time::Instant::now();
        let draft1 = h5
            .speak_prompt_guarded(&prompt, 210, 1.05, 8)
            .unwrap_or_default();
        let (ok1, cov1, tot_b) = eval_draft(&draft1);
        if ok1 && (tot_b == 0 || cov1 * 10 >= tot_b * 7) {
            return (
                draft1,
                format!(
                    "防跑题闭环=PASS (根主题「{}」稳固 | 提纲覆盖 {}/{} | 耗时={}ms)",
                    clean_theme,
                    cov1,
                    tot_b,
                    t0.elapsed().as_millis()
                ),
            );
        }

        // Retry with stricter anti-drift guard
        let draft2 = h5
            .speak_prompt_guarded(&prompt, 210, 1.10, 6)
            .unwrap_or_default();
        let (ok2, cov2, _) = eval_draft(&draft2);
        if ok2 && cov2 >= cov1 {
            (
                draft2,
                format!(
                    "防跑题闭环=重审PASS (根主题「{}」稳固 | 提纲覆盖 {}/{} | 耗时={}ms)",
                    clean_theme,
                    cov2,
                    tot_b,
                    t0.elapsed().as_millis()
                ),
            )
        } else {
            let chosen = if cov2 > cov1 { draft2 } else { draft1 };
            (
                chosen,
                format!(
                    "防跑题闭环=预警 (根主题命中={} | 提纲覆盖 {}/{} | 耗时={}ms)",
                    ok1 || ok2,
                    cov1.max(cov2),
                    tot_b,
                    t0.elapsed().as_millis()
                ),
            )
        }
    }

    /// **Unified Brain-Hippocampus Conversational Entrypoint ("用户输入 -> 推理层统一分析与谋篇规划 -> 海马体忠实造句 -> 闭环自检")**:
    ///
    /// Handles ALL everyday natural-language requests seamlessly without slash-command crutches:
    /// 1. **Swap Conflict / Multi-Hop 8×8 Logic Room Proof / `q_gap` Recovery**: routes directly through
    ///    `speak_and_verify_debate` (`[答辩]` + closed-loop entity & polarity self-check).
    /// 2. **Single-Concept Causal-Web Explanation / Writing** (e.g. `"导致呼吸困难的原因有哪些？"`):
    ///    Reasoning Layer automatically extracts the topological causal outline from the frozen `8×8`
    ///    `ProjectorLogicRoom` and calls `compose_essay_closed_loop` -> fluent, anti-drift explanation!
    /// 3. **Passage-Grounded Reading Comprehension / Summarization / Chronological Narrative Writing**:
    ///    When Hippocampus recalls a memorized paragraph/RAG chunk, Reasoning Layer assembles the full
    ///    chronological sibling sentences of that source and dispatches:
    ///    - Summary request -> `[总结]` whole-passage main idea;
    ///    - Writing / retelling request -> Reasoning Layer chronological auto-outline + `compose_essay_closed_loop`;
    ///    - Specific detail question (including same-entity unanswerable traps!) -> `[阅读问答]` grounded QA + hard abstention!
    /// 4. **Zero verified support**: honest abstention (`∅`).
    /// Attach independent Elementary Math Hippocampus #2 (`HCR3` + Grade 1-6 textbook knowledge bank)
    /// via the `HippocampusPort` socket — strictly `0-bit` isolated from Chinese Hippocampus #1 & Reasoning Layer!
    pub fn load_math_hippo_hcr3<P: AsRef<std::path::Path>>(
        &mut self,
        hcr_path: P,
        kb_jsonl: Option<&std::path::Path>,
    ) -> Result<usize, String> {
        let h5 = self
            .hippo_512
            .as_ref()
            .ok_or_else(|| "请先加载 512D 中文海马体底座 (HCB5) 以共享只读字表".to_string())?;
        let mut mh = MathHippocampus512::load(
            hcr_path,
            h5.char_to_id.clone(),
            h5.id_to_char.clone(),
        )?;
        let kb_cnt = if let Some(kp) = kb_jsonl {
            mh.load_knowledge_jsonl(kp)?
        } else {
            0
        };
        self.math_hippo = Some(mh);
        Ok(kb_cnt)
    }

    /// **Dual-Hippocampus Symbolic Bus (`海马体#2 数学精确求解/定理 ↔ 冻结海马体#1 语文流畅转述 + 数字闭环回检`)**:
    /// Handles BOTH:
    /// - **Path M1 (Math Concept Explanation)**: Math Hippocampus #2 recalls the Grade 1-6 textbook law
    ///   + runs a deterministic live worked demo via `math_kernel`, then hands the verified outline to
    ///   FROZEN Chinese Hippocampus #1 (`v4.6`) to explain in fluent elementary-friendly Chinese!
    /// - **Path M2 (Multi-Step Problem Solving)**: Math Hippocampus #2 runs interactive `[CALL:...]` ->
    ///   Rust `math_kernel` -> `[RET:...]` -> `[CALL:check(...)]`, then hands verified step beats to
    ///   FROZEN Chinese Hippocampus #1 (`v4.6`) for natural narration + strict numerical self-audit!
    pub fn solve_and_narrate_math_dual_hippo(
        &self,
        query: &str,
    ) -> Option<(&'static str, String, String, Option<MathSolveOutcome>)> {
        let mh = self.math_hippo.as_ref()?;
        let h5 = self.hippo_512.as_ref()?;
        let trimmed = query.trim();

        // Path M1: Math Concept / Formula Explanation -> Textbook Recall + Live Demo + Chinese Hippocampus #1 Narration!
        if MathHippocampus512::is_math_concept_explanation_query(trimmed) {
            let hits = mh.recall_math_concepts(trimmed, 2);
            if let Some((_, _, src, rule_txt)) = hits.first() {
                let mut beats: Vec<String> = Vec::new();
                beats.push(rule_txt.trim_end_matches('。').to_string());
                let mut req_nums: Vec<String> = Vec::new();
                if let Some((demo_beat, nums)) = mh.live_concept_demo(trimmed, rule_txt) {
                    beats.push(demo_beat);
                    req_nums.extend(nums);
                } else if let Some((_, _, _, extra_txt)) = hits.get(1) {
                    beats.push(extra_txt.trim_end_matches('。').to_string());
                }
                // Pick grounded concept theme from query
                let theme = src
                    .rsplit('·')
                    .next()
                    .unwrap_or("小学数学概念")
                    .to_string();
                let (essay, audit_essay) = self.compose_essay_closed_loop(&theme, &beats);
                let (num_ok, miss_nums) = audit_math_numbers_in_chinese(&essay, &req_nums);
                if num_ok && !essay.trim().is_empty() {
                    let note = format!(
                        "双海马体协同(数学教材「{}」+现算验真 -> 语文海马体v4.6讲解 | 数字保真=PASS | {})",
                        src, audit_essay
                    );
                    return Some(("双海马体·语文讲数学", essay, note, None));
                } else {
                    let fallback = format!("{}。", beats.join("。"));
                    let note = format!(
                        "双海马体协同(语文草稿漏数字{:?} -> 降级忠实讲解 | 来源={})",
                        miss_nums, src
                    );
                    return Some(("双海马体·语文讲数学", fallback, note, None));
                }
            }
        }

        // Path M2: Interactive Multi-Step Tool-Calling Math Problem Solving + Chinese Narration + Numerical Audit!
        let sol = mh.solve_math_problem(trimmed);
        if sol.missing_condition {
            let note = format!(
                "数学海马体缺条件拒答∅ (耗时={}ms | 工具调用={}次)",
                sol.latency_ms,
                sol.tool_calls.len()
            );
            return Some((
                "数学海马体·缺条件拒答∅",
                sol.final_conclusion.clone(),
                note,
                Some(sol),
            ));
        }

        let check_tag = match sol.verified_check {
            Some(true) => "验算=PASS",
            Some(false) => "验算=FAIL(已捕捉错算)",
            None => "精确工具执行=OK",
        };

        // Hand verified step beats across the Symbolic Bus to FROZEN Chinese Hippocampus #1 (`v4.6`)!
        // Uses strict **bidirectional** numerical audit (ZERO missing numbers AND ZERO hallucinated numbers!)
        // so Chinese Hippocampus #1 narrates fluently ONLY when 100% mathematically faithful!
        let allowed_ctx = format!("{} {}", trimmed, sol.raw_trace);
        let faithful_steps = if sol.step_beats.is_empty() {
            sol.final_conclusion.clone()
        } else {
            format!("{}。", sol.step_beats.join("；"))
        };
        let is_err_check_q =
            trimmed.contains("对吗") || trimmed.contains("对不对") || trimmed.contains("判断对错");
        if sol.verified_check == Some(false) && !is_err_check_q {
            let warn_reply = format!("{}（注：数学海马体反算验真未通过，请复核列式）", faithful_steps);
            let note = format!(
                "数学海马体反算预警=FAIL ({}次工具调用 | 耗时={}ms)",
                sol.tool_calls.len(),
                sol.latency_ms
            );
            return Some(("数学海马体·验算预警", warn_reply, note, Some(sol)));
        }

        let mut spoken_opt: Option<(String, String)> = None;
        if h5.realizer.is_some() && sol.step_beats.len() >= 2 {
            let prompt = format!(
                "[提纲成文] 主题:算题步骤 | 提纲:{}",
                sol.step_beats.join(" → ")
            );
            if let Some(draft) = h5.speak_prompt_guarded(&prompt, 150, 1.05, 8) {
                let (num_ok, miss, hallu) =
                    audit_math_numbers_strict(&draft, &sol.critical_numbers, &allowed_ctx);
                // Operator consistency check: if steps use `÷` (or `^2`), draft MUST NOT drop/flip it!
                let op_div_ok = !faithful_steps.contains('÷') || draft.contains('÷');
                let op_pow_ok = !faithful_steps.contains("^2") || draft.contains("^2");
                // Anti-rambling / anti-repetition check: forbid duplicating conclusion or bloating past 1.5x steps!
                let dup_conc = draft.matches("最终结论").count() > 1;
                let too_long = draft.chars().count() > faithful_steps.chars().count() + 28;
                let has_drift = draft.contains("方法论")
                    || draft.contains("连锁因果")
                    || draft.contains("随机化学")
                    || draft.contains("随机算法")
                    || draft.contains("真理")
                    || draft.contains("平方公里")
                    || draft.contains("坠余");
                if num_ok && op_div_ok && op_pow_ok && !dup_conc && !too_long && !has_drift && !draft.trim().is_empty() {
                    let note = format!(
                        "双海马体闭环=PASS (数学海马体{}次工具调用, {} | 语文海马体v4.6自然转述, 双向数字+算符审计{}/{}保真·0幻觉数 | 数学{}ms)",
                        sol.tool_calls.len(),
                        check_tag,
                        sol.critical_numbers.len(),
                        sol.critical_numbers.len(),
                        sol.latency_ms
                    );
                    spoken_opt = Some((draft, note));
                } else {
                    let reason = if !op_div_ok || !op_pow_ok {
                        "算符翻错"
                    } else if dup_conc || too_long || has_drift {
                        "复读/漂移"
                    } else {
                        "数字偏差"
                    };
                    let note = format!(
                        "双海马体闭环=拦截保真 (数学海马体{}次工具调用, {} | 语文草稿{}[漏={:?},编造={:?}] -> 降级忠实步进 | 数学{}ms)",
                        sol.tool_calls.len(),
                        check_tag,
                        reason,
                        miss,
                        hallu,
                        sol.latency_ms
                    );
                    spoken_opt = Some((faithful_steps.clone(), note));
                }
            }
        }

        let (reply, note) = spoken_opt.unwrap_or_else(|| {
            let note = format!(
                "数学海马体精确求解 ({}次工具调用, {} | 耗时={}ms)",
                sol.tool_calls.len(),
                check_tag,
                sol.latency_ms
            );
            (faithful_steps, note)
        });

        Some(("双海马体·数学求解+语文讲解", reply, note, Some(sol)))
    }

    pub fn plan_and_speak_unified(
        &self,
        query: &str,
        out: &UnifiedQaOutcome,
    ) -> (&'static str, String, String) {
        let trimmed = query.trim();

        // 1. Direct Proof / Swap / Backward q_gap Recovery always take highest priority!
        match out.kind {
            QaResolutionKind::OrderConflictRejected => {
                let (reply, note) = self.speak_and_verify_debate(trimmed, out);
                return ("换位冲突拦截", reply, note);
            }
            QaResolutionKind::LogicMultiHopVerified => {
                let (reply, note) = self.speak_and_verify_debate(trimmed, out);
                return ("8×8逻辑房验真", reply, note);
            }
            QaResolutionKind::GapRecoveredFromHippocampus => {
                let (reply, note) = self.speak_and_verify_debate(trimmed, out);
                return ("q_gap反向伏笔回捞", reply, note);
            }
            _ => {}
        }

        // 1.5 Dual-Hippocampus Symbolic Bus: route elementary math problems & math concept explanations
        //     to Math Hippocampus #2 (exact Rust math_kernel) -> narrate via FROZEN Chinese Hippocampus #1!
        if self.math_hippo.is_some()
            && out.kind == QaResolutionKind::AbstainedEmpty
            && MathHippocampus512::is_math_query(trimmed)
        {
            if let Some((tag, reply, note, _)) = self.solve_and_narrate_math_dual_hippo(trimmed) {
                return (tag, reply, note);
            }
        }
        // Also allow explicit math expressions / math concept explanations even if a partial surface RAG hit existed
        if self.math_hippo.is_some()
            && (MathHippocampus512::is_math_concept_explanation_query(trimmed)
                || (MathHippocampus512::is_math_query(trimmed)
                    && (trimmed.contains('=')
                        || trimmed.contains('×')
                        || trimmed.contains('÷')
                        || trimmed.contains("解方程")
                        || trimmed.contains("脱式计算")
                        || trimmed.contains("分数计算")
                        || trimmed.contains("单位换算")
                        || trimmed.contains("一共花了")
                        || trimmed.contains("够不够")
                        || trimmed.contains("还剩多少")
                        || trimmed.contains("鸡和兔")
                        || trimmed.contains("相向")
                        || trimmed.contains("合作需要"))))
        {
            if let Some((tag, reply, note, _)) = self.solve_and_narrate_math_dual_hippo(trimmed) {
                return (tag, reply, note);
            }
        }

        let Some(ref h5) = self.hippo_512 else {
            let (reply, note) = self.speak_and_verify_debate(trimmed, out);
            let tag = if out.kind == QaResolutionKind::AbstainedEmpty {
                "诚实拒答∅"
            } else {
                "海马体向量RAG召回"
            };
            return (tag, reply, note);
        };
        if h5.realizer.is_none() {
            let (reply, note) = self.speak_and_verify_debate(trimmed, out);
            let tag = if out.kind == QaResolutionKind::AbstainedEmpty {
                "诚实拒答∅"
            } else {
                "海马体向量RAG召回"
            };
            return (tag, reply, note);
        }

        let asks_summary = trimmed.contains("总结")
            || trimmed.contains("概括")
            || trimmed.contains("主旨")
            || trimmed.contains("主要讲");
        let asks_writing = trimmed.contains("写一段")
            || trimmed.contains("写一篇")
            || trimmed.contains("作文")
            || trimmed.contains("介绍一下")
            || trimmed.contains("说说")
            || trimmed.contains("讲述")
            || trimmed.contains("经过")
            || trimmed.contains("原因有哪些")
            || trimmed.contains("有哪些原因")
            || trimmed.contains("怎么引起");

        // 2. Reasoning-Layer Auto-Planning over a Frozen 8×8 Logic Room (Causal Web Explanation!)
        //    When query targets a single concept `C` in a logic room with >=2 causal edges:
        if asks_writing || asks_summary || trimmed.contains("原因") || trimmed.contains("成因") {
            for (rname, room) in &self.logic_rooms {
                let matched = Self::match_room_concepts_in_query(room, trimmed);
                if matched.len() == 1 && room.edges.len() >= 2 {
                    let target = &matched[0].1;
                    // Build topological causal beats touching `target` (upstream chains + direct causes)
                    let mut beats: Vec<String> = Vec::new();
                    let mut direct_causes: Vec<usize> = Vec::new();
                    if let Some(&t_idx) = room.id_map.get(target) {
                        for &(u, v) in &room.edges {
                            if v == t_idx {
                                direct_causes.push(u);
                            }
                        }
                        // Include upstream edges `w -> u -> target` first (causal chain order!)
                        for &u in &direct_causes {
                            for &(w, v2) in &room.edges {
                                if v2 == u {
                                    let b = format!("{}会引发{}", room.concepts[w], room.concepts[u]);
                                    if !beats.contains(&b) {
                                        beats.push(b);
                                    }
                                }
                            }
                            let b = if beats.is_empty() {
                                format!("{}会导致{}", room.concepts[u], target)
                            } else {
                                format!("{}同样会导致{}", room.concepts[u], target)
                            };
                            if !beats.contains(&b) {
                                beats.push(b);
                            }
                        }
                    }
                    if beats.len() >= 2 {
                        let (essay, audit) = self.compose_essay_closed_loop(target, &beats);
                        let plan_note = format!(
                            "推理层自动谋篇(逻辑房「{}」拓扑{}步) | {}",
                            rname,
                            beats.len(),
                            audit
                        );
                        return ("推理层因果谋篇写作", essay, plan_note);
                    }
                }
            }
        }

        // 3. Passage-Grounded Reading Comprehension, Summary, & Chronological Auto-Outline Writing
        if out.kind == QaResolutionKind::HippocampusVerbatim {
            if let Some(top_hit) = out.material_hits.first() {
                let clauses = h5.same_source_passage_clauses(top_hit.entry_id, 5);
                let passage: String = clauses
                    .iter()
                    .map(|c| {
                        let t = c.trim();
                        if t.ends_with('。') || t.ends_with('！') || t.ends_with('？') {
                            t.to_string()
                        } else {
                            format!("{}。", t)
                        }
                    })
                    .collect();

                if asks_summary && clauses.len() >= 2 {
                    let t0 = std::time::Instant::now();
                    let prompt = format!("[总结]请用一句话概括下面短文的主旨：{}", passage);
                    if let Some(ans) = h5.speak_prompt_guarded(&prompt, 96, 1.05, 8) {
                        let note = format!(
                            "推理层归集同源段落({}句) -> 海马体主旨概括 | 耗时={}ms",
                            clauses.len(),
                            t0.elapsed().as_millis()
                        );
                        return ("阅读理解·主旨概括", ans, note);
                    }
                }

                if asks_writing && clauses.len() >= 2 {
                    // Grounded root theme anchor: pick query Content tokens that ACTUALLY appear in the
                    // recalled passage (zero hardcoded instruction stopwords — automatically picks `老周`/`红隼`, never `一段`!)
                    let q_rd = h5.read_sentence(trimmed);
                    let theme = q_rd
                        .tokens
                        .iter()
                        .zip(q_rd.token_roles.iter())
                        .filter(|(t, r)| **r != WordRoleClass::Glue && t.chars().count() >= 2 && passage.contains(t.as_str()))
                        .max_by_key(|(t, _)| t.chars().count())
                        .map(|(t, _)| t.clone())
                        .unwrap_or_else(|| {
                            top_hit
                                .verbatim_text
                                .chars()
                                .take(4)
                                .collect::<String>()
                        });
                    let beats: Vec<String> = clauses
                        .iter()
                        .take(5)
                        .map(|c| c.trim().trim_end_matches(&['。', '！', '？'][..]).to_string())
                        .collect();
                    let (essay, audit) = self.compose_essay_closed_loop(&theme, &beats);
                    let plan_note = format!(
                        "推理层自动谋篇(时间轴{}步) | {}",
                        beats.len(),
                        audit
                    );
                    return ("推理层自动谋篇写作", essay, plan_note);
                }

                // Default: Grounded Reading Comprehension QA (handles BOTH multi-sentence detail
                // extraction AND HARD same-entity unanswerable abstention automatically!)
                let t0 = std::time::Instant::now();
                let prompt = format!("[阅读问答] 短文:{} | 问题:{}", passage, trimmed);
                if let Some(ans) = h5.speak_prompt_guarded(&prompt, 130, 1.05, 8) {
                    let is_abstain = ans.contains("没有提到")
                        || ans.contains("未提及")
                        || ans.contains("没有说明")
                        || ans.contains("无法从原文")
                        || ans.contains("诚实拒答");
                    let tag = if is_abstain {
                        "阅读理解·同实体硬拒答∅"
                    } else {
                        "阅读理解·原文摘答"
                    };
                    let note = format!(
                        "推理层归集同源段落({}句) -> 海马体阅读摘答 | 说话={}ms",
                        clauses.len(),
                        t0.elapsed().as_millis()
                    );
                    return (tag, ans, note);
                }
            }
        }

        // 4. Fallback / Honest Abstention
        let (reply, note) = self.speak_and_verify_debate(trimmed, out);
        let tag = if out.kind == QaResolutionKind::AbstainedEmpty {
            "诚实拒答∅"
        } else {
            "海马体向量RAG召回"
        };
        (tag, reply, note)
    }
    /// 1. Splits natural clauses and memorizes each verbatim into `hippo_bert` (`0%` forgetting)
    ///    and the deduplicated timeline ledger `hippo` (`1× == 10,000×`).
    /// 2. If a frozen bridge shell + causal prototypes are available and the paragraph has `>= 2`
    ///    clauses (or an explicit `room_name`), runs zero-concept-list [`UnsupervisedCausalExtractor`]
    ///    using `hippo_bert` open segmentation and grows a new `0-bit`-frozen `8×8`
    ///    [`ProjectorLogicRoom`] whenever valid causal edges emerge (never touching older rooms!).
    pub fn learn_paragraph(
        &mut self,
        paragraph_id: usize,
        raw_text: &str,
        room_name: Option<&str>,
    ) -> LearnParagraphReport {
        // Memorize intact full sentences (split ONLY on sentence-ending `。！？`, NOT on `，`)
        // into the 512D Hippocampus so multi-clause narrative sentences stay whole for Reading QA & Auto-Outline!
        let full_sentences: Vec<String> = raw_text
            .split_inclusive(&['。', '！', '？'][..])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let src_lbl = room_name
            .map(|rn| format!("段落#{}@{}", paragraph_id, rn))
            .unwrap_or_else(|| format!("段落#{}", paragraph_id));
        if let Some(ref mut h5) = self.hippo_512 {
            if full_sentences.is_empty() {
                let t = raw_text.trim();
                if !t.is_empty() {
                    h5.memorize_rag_entry(&src_lbl, t);
                }
            } else {
                for fs in &full_sentences {
                    h5.memorize_rag_entry(&src_lbl, fs);
                }
            }
        }

        let clauses = Hippocampus::split_natural_clauses(raw_text);
        let mut new_cnt = 0usize;
        let mut dup_cnt = 0usize;
        let mut clean_clauses = Vec::new();

        for clause in clauses {
            let trimmed = clause.trim();
            if trimmed.is_empty() {
                continue;
            }
            clean_clauses.push(trimmed.to_string());
            let words: Vec<String> = if let Some(ref h5) = self.hippo_512 {
                h5.read_sentence(trimmed)
                    .tokens
                    .into_iter()
                    .filter(|t| !t.chars().all(|c| "，。！？；：、“”‘’（）《》、".contains(c)))
                    .collect()
            } else {
                let ep_id = self.hippo_bert.memorize_new_sentence(trimmed);
                self.hippo_bert
                    .episodic
                    .entry(ep_id)
                    .map(|e| e.content_tokens.clone())
                    .unwrap_or_else(|| self.segment_open_words(trimmed))
            };
            let outcome = self.hippo.ingest_words(paragraph_id, &words);
            if outcome.is_new_for_reasoning {
                new_cnt += 1;
                if !self.converter.is_frozen() {
                    let _ = self.converter.encode_strings_mut(&outcome.words);
                }
            } else {
                dup_cnt += 1;
            }
        }

        let mut extracted_causal_edges = Vec::new();
        let mut created_logic_room = None;
        let imp_norm2: f64 = self.r_imp_proto.iter().map(|v| v * v).sum();
        if !self.bridge_pool.frozen_shells.is_empty()
            && !self.role_shell_mu.is_empty()
            && imp_norm2 > 1e-6
            && (clean_clauses.len() >= 2 || room_name.is_some())
        {
            let extractor = UnsupervisedCausalExtractor {
                word_conv_role: &self.converter,
                char_conv: &self.char_converter,
                bridge_role: &self.bridge_pool.frozen_shells[0],
                mu_sem: self.role_shell_mu[0],
                r_imp_proto: self.r_imp_proto,
                r_bg_proto: self.r_bg_proto,
            };
            let refs: Vec<&str> = clean_clauses.iter().map(|s| s.as_str()).collect();
            let (_cands, reps) =
                extractor.extract_edges_from_raw_sentences(&refs, |t| self.segment_open_words(t));
            for rep in reps {
                if rep.accepted {
                    extracted_causal_edges.push((rep.src, rep.dst));
                }
            }
            if !extracted_causal_edges.is_empty() {
                let rname = room_name
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("auto_room_p{}_{}", paragraph_id, self.logic_rooms.len()));
                let seed = 0x51A7_0000u64 ^ ((self.logic_rooms.len() as u64 + 1) * 0x9E37_79B9);
                let idx = self.add_projector_logic_room(&rname, &extracted_causal_edges, seed);
                let concepts = self.logic_rooms[idx].1.concepts.clone();
                created_logic_room = Some((rname, concepts));
            }
        }

        LearnParagraphReport {
            paragraph_id,
            clauses_seen: clean_clauses.len(),
            new_clauses_memorized: new_cnt,
            duplicate_clauses_skipped: dup_cnt,
            extracted_causal_edges,
            created_logic_room,
        }
    }

    /// Evaluate the learned polarity of `concept` within its local syntactic scope inside `text`
    /// using `SparsePolarityGate` (ZERO hardcoded negation words!). When multiple matched concepts
    /// share a single comma-less sub-clause (e.g. `既有A又没有B成立吗？`), each concept evaluates strictly
    /// within its own pre-concept window `[prev_end .. concept_end]` so a negation before `B` NEVER
    /// leaks backwards onto `A`, while tightly coordinated siblings (`<= 1` connecting token, e.g.
    /// `排除了X和Y`) cleanly inherit their shared group prefix!
    fn judge_concept_polarity_in_text(
        &self,
        text: &str,
        concept: &str,
        all_concepts: &[(usize, String)],
    ) -> bool {
        let Some(ref pb) = self.pol_bridge else {
            return true;
        };
        // Locate `concept` inside `sub_clause` (exact contiguous match OR split-predicate `prefix + gap + suffix`)
        let split_concept_pieces = |s: &str, c: &str| -> Option<(usize, usize, Vec<String>)> {
            if let Some(p) = s.find(c) {
                return Some((p, p + c.len(), vec![c.to_string()]));
            }
            let chars: Vec<(usize, char)> = c.char_indices().collect();
            if chars.len() < 4 {
                return None;
            }
            for split_i in 2..=(chars.len() - 2) {
                let b = chars[split_i].0;
                let pref = &c[..b];
                let suff = &c[b..];
                if let Some(p1) = s.find(pref) {
                    let after = p1 + pref.len();
                    if let Some(rel) = s[after..].find(suff) {
                        let gap_chars = s[after..after + rel].chars().count();
                        if (1..=4).contains(&gap_chars) {
                            let end = after + rel + suff.len();
                            return Some((p1, end, vec![pref.to_string(), suff.to_string()]));
                        }
                    }
                }
            }
            None
        };

        let sub_clause = Hippocampus::split_natural_clauses(text)
            .into_iter()
            .find(|c| split_concept_pieces(c, concept).is_some())
            .unwrap_or_else(|| text.to_string());
        let word_pol = self.converter.build_identity_anchored_view(0.85);
        let char_pol = self.char_converter.build_identity_anchored_view(0.85);

        let eval_slice = |slice: &str| -> bool {
            let pieces: Vec<String> = split_concept_pieces(slice, concept)
                .map(|(_, _, ps)| ps)
                .unwrap_or_else(|| vec![concept.to_string()]);
            let piece_refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
            let (toks, pos) = segment_preserving_spans(slice, &piece_refs, |t| {
                self.segment_open_words(t)
            });
            // Filter out ALL matched concept piece tokens while keeping intervening modifiers (`没有`/`排除`) visible!
            let mask_set: Vec<usize> = pos.into_iter().flatten().collect();
            if mask_set.is_empty() {
                return true;
            }
            if mask_set.len() == 1 {
                let cp = mask_set[0];
                if cp >= toks.len() {
                    return true;
                }
                let feats =
                    SparsePolarityGate::extract_features(&word_pol, &char_pol, pb, &toks, Some(cp));
                return self.polarity_gate.negation_energy(&feats).2 < 0.08;
            }
            // Multi-piece split concept (e.g. `企业[没有]虚增收入`): strip the entity pieces so
            // SparsePolarityGate inspects every surrounding & intervening modifier cleanly!
            let filtered_toks: Vec<String> = toks
                .iter()
                .enumerate()
                .filter(|(i, _)| !mask_set.contains(i))
                .map(|(_, t)| t.clone())
                .collect();
            if filtered_toks.is_empty() {
                return true;
            }
            let feats =
                SparsePolarityGate::extract_features(&word_pol, &char_pol, pb, &filtered_toks, None);
            self.polarity_gate.negation_energy(&feats).2 < 0.08
        };

        // Locate all matched concepts that fall inside this same `sub_clause`
        let mut local_hits: Vec<(usize, usize, &str)> = all_concepts
            .iter()
            .filter_map(|(_, c)| split_concept_pieces(&sub_clause, c.as_str()).map(|(p, e, _)| (p, e, c.as_str())))
            .collect();
        local_hits.sort_by_key(|x| x.0);
        if local_hits.len() <= 1 {
            return eval_slice(&sub_clause);
        }
        let Some(k) = local_hits.iter().position(|&(_, _, c)| c == concept) else {
            return eval_slice(&sub_clause);
        };
        let (pk, ek, _) = local_hits[k];
        if k == 0 {
            return eval_slice(&sub_clause[..ek]);
        }
        let prev_end = local_hits[k - 1].1;
        let local_slice = if prev_end <= pk {
            &sub_clause[prev_end..ek]
        } else {
            &sub_clause[..ek]
        };
        // If local pre-concept window already has negation, return negative immediately
        if !eval_slice(local_slice) {
            return false;
        }
        // Tight coordination inheritance (ZERO hardcoded conjunctions): if `c_{k-1}` and `c_k` are
        // separated by at most 1 token (e.g. `排除了X和Y` / `排除了X、Y`), inherit the shared group prefix!
        if prev_end <= pk {
            let between_toks = self.segment_open_words(&sub_clause[prev_end..pk]);
            if between_toks.len() <= 1 {
                // Walk back to the start of the coordinated group
                let mut g = k - 1;
                while g > 0 {
                    let pe = local_hits[g - 1].1;
                    let pg = local_hits[g].0;
                    if pe <= pg && self.segment_open_words(&sub_clause[pe..pg]).len() <= 1 {
                        g -= 1;
                    } else {
                        break;
                    }
                }
                let grp_start = if g == 0 { 0 } else { local_hits[g - 1].1 };
                let grp_prefix = &sub_clause[grp_start..local_hits[g].0];
                let synthetic = format!("{}{}", grp_prefix, concept);
                return eval_slice(&synthetic);
            }
        }
        true
    }

    /// Find non-overlapping concept occurrences from `room.concepts` inside `query`, ordered by byte
    /// offset (Phase 1: exact longest match first; Phase 2: pure structural split-predicate fallback
    /// for `>= 4`-char concepts split by a short 1..=4 char modifier in Chinese, e.g. `企业[没有]虚增收入`,
    /// zero hardcoded words!).
    fn match_room_concepts_in_query(room: &ProjectorLogicRoom, query: &str) -> Vec<(usize, String)> {
        let mut ordered: Vec<&String> = room.concepts.iter().collect();
        ordered.sort_by(|a, b| b.len().cmp(&a.len()));
        let mut occupied = vec![false; query.len()];
        let mut hits: Vec<(usize, String)> = Vec::new();
        let mut matched_names: Vec<&str> = Vec::new();
        // Phase 1: Exact contiguous match
        for c in &ordered {
            if c.is_empty() {
                continue;
            }
            if let Some(pos) = query.find(c.as_str()) {
                let end = pos + c.len();
                if !occupied[pos..end].iter().any(|&b| b) {
                    for b in &mut occupied[pos..end] {
                        *b = true;
                    }
                    hits.push((pos, (*c).clone()));
                    matched_names.push(c.as_str());
                }
            }
        }
        // Phase 2: Pure structural split-predicate fallback (e.g. `企业[一定]虚增收入`, `企业[没有]虚增收入`)
        for c in &ordered {
            if matched_names.contains(&c.as_str()) {
                continue;
            }
            let chars: Vec<(usize, char)> = c.char_indices().collect();
            if chars.len() < 4 {
                continue;
            }
            'split_loop: for split_i in 2..=(chars.len() - 2) {
                let b = chars[split_i].0;
                let pref = &c[..b];
                let suff = &c[b..];
                if let Some(p1) = query.find(pref) {
                    let after = p1 + pref.len();
                    if let Some(rel) = query[after..].find(suff) {
                        let gap = &query[after..after + rel];
                        let gap_chars = gap.chars().count();
                        let crosses_punct = gap.chars().any(|ch| "，。！？；：、".contains(ch));
                        if (1..=4).contains(&gap_chars) && !crosses_punct {
                            let end = after + rel + suff.len();
                            if !occupied[p1..after].iter().any(|&x| x)
                                && !occupied[after + rel..end].iter().any(|&x| x)
                            {
                                for x in &mut occupied[p1..end] {
                                    *x = true;
                                }
                                hits.push((p1, (*c).clone()));
                                matched_names.push(c.as_str());
                                break 'split_loop;
                            }
                        }
                    }
                }
            }
        }
        hits.sort_by_key(|x| x.0);
        hits
    }

    /// Unified end-to-end closed-loop QA entrypoint coordinating Hippocampus + Logic Rooms +
    /// Distance-Agnostic Backward `q_gap` Recovery:
    /// 1. Reads query via `hippo_bert` and retrieves verbatim/surface materials (`recall_and_verify_qa`).
    /// 2. **Role-reversal trap defense**: if Hippocampus detects a same-bag order conflict (`A封B` vs
    ///    `B封A`) without an exact-order match, immediately flags `OrderConflictRejected`.
    /// 3. **Logic room & backward `q_gap` recovery**: scans registered `8×8` `ProjectorLogicRoom`s:
    ///    - If 1 positive observation + `>=1` ruled-out negative concept(s) (via `SparsePolarityGate`):
    ///      triggers `recover_logic_gap_via_hippo_bert` (`Π_gap -> q_gap -> distance-agnostic Z_0`)!
    ///    - If `>=2` concepts in the same room: verifies `Π_a -> Π_b` (including zero-shot contrapositive
    ///      `I - Π`), checks contradiction `compatible_volume`, and extracts pure matrix-subtraction
    ///      counterexamples when implication fails.
    /// 4. **Verbatim Hippocampus fast path**: if Hippocampus cleared its null floor, returns the
    ///    intact verbatim memory (`HippocampusVerbatim`).
    /// 5. Otherwise abstains honestly (`AbstainedEmpty`, `∅`).
    pub fn answer_question(&self, query: &str, top_k: usize) -> UnifiedQaOutcome {
        let t0 = std::time::Instant::now();
        let trimmed = query.trim();
        let read = if let Some(ref h5) = self.hippo_512 {
            h5.read_sentence(trimmed)
        } else {
            self.hippo_bert.read_sentence(trimmed)
        };
        let material_hits = self.recall_and_verify_qa(trimmed, top_k.max(1));

        let top_hit = material_hits.first();
        let order_conflict_count: usize = material_hits
            .iter()
            .map(|h| h.order_conflicts.len())
            .sum();

        let mut trace = QaDiagnosticTrace {
            tokens: read.tokens.clone(),
            token_roles: read.token_roles.clone(),
            query_fluency_energy: read.fluency_energy,
            hippo_hits: material_hits.len(),
            hippo_top_source: top_hit.map(|h| h.recall_source),
            hippo_top_idf: top_hit.map(|h| h.verbatim_idf).unwrap_or(0.0),
            hippo_top_surface_sim: top_hit.map(|h| h.surface_sim).unwrap_or(0.0),
            hippo_null_floor: self
                .hippo_512
                .as_ref()
                .map(|h5| h5.surface_null_floor)
                .unwrap_or_else(|| self.hippo_bert.surface_null_floor()),
            order_conflict_count,
            matched_logic_room: None,
            matched_concepts: Vec::new(),
            logic_violation: None,
            logic_compat_vol: None,
            logic_counterexamples: Vec::new(),
            gap_recovery_score: None,
            latency_us: 0,
        };

        // 1. Order-reversal conflict defense (e.g. `韩信封刘邦` vs memorized `刘邦封韩信为齐王`)
        if let Some(hit) = top_hit {
            if hit.order_conflict_detected && !hit.exact_order_match {
                let conflict_desc = hit
                    .order_conflicts
                    .first()
                    .map(|c| {
                        format!(
                            "角色换位冲突（{}/{} 顺序与已记事实相反）：「{}」",
                            c.reversed_pair.0, c.reversed_pair.1, c.memory_text
                        )
                    })
                    .unwrap_or_else(|| format!("顺序冲突：「{}」", hit.verbatim_text));
                trace.latency_us = t0.elapsed().as_micros();
                return UnifiedQaOutcome {
                    kind: QaResolutionKind::OrderConflictRejected,
                    answer: conflict_desc,
                    material_hits,
                    gap_recovery: None,
                    trace,
                };
            }
        }

        // 2. Logic Room Multi-Hop / Contrapositive / Counterexample / Backward `q_gap` Recovery
        let mut best_room_match: Option<(usize, Vec<(usize, String)>)> = None;
        for (ri, (_, room)) in self.logic_rooms.iter().enumerate() {
            let hits = Self::match_room_concepts_in_query(room, trimmed);
            if hits.len() >= 2
                && best_room_match
                    .as_ref()
                    .map(|(_, prev)| hits.len() > prev.len())
                    .unwrap_or(true)
            {
                best_room_match = Some((ri, hits));
            }
        }

        if let Some((ri, matched)) = best_room_match {
            let (ref rname, ref room) = self.logic_rooms[ri];
            trace.matched_logic_room = Some(rname.clone());
            let mut polar_matched: Vec<(String, bool)> = Vec::with_capacity(matched.len());
            for (_, cname) in &matched {
                let is_pos = self.judge_concept_polarity_in_text(trimmed, cname, &matched);
                polar_matched.push((cname.clone(), is_pos));
            }
            trace.matched_concepts = polar_matched.clone();

            // 2A. Observation + Ruled-out cause(s) -> Backward `q_gap` recovery from Hippocampus!
            let pos_concepts: Vec<&str> = polar_matched
                .iter()
                .filter(|(_, p)| *p)
                .map(|(c, _)| c.as_str())
                .collect();
            let neg_concepts: Vec<&str> = polar_matched
                .iter()
                .filter(|(_, p)| !*p)
                .map(|(c, _)| c.as_str())
                .collect();

            if pos_concepts.len() == 1 && !neg_concepts.is_empty() {
                let obs = pos_concepts[0];
                let current_pid = self
                    .hippo
                    .episodes()
                    .last()
                    .map(|e| e.paragraph_id)
                    .unwrap_or(0);
                if let Some(rec) =
                    self.recover_logic_gap_via_hippo_bert(ri, obs, &neg_concepts, current_pid)
                {
                    trace.logic_violation = Some(rec.logic_violation);
                    trace.gap_recovery_score = Some(rec.score);
                    trace.latency_us = t0.elapsed().as_micros();
                    let answer = format!(
                        "{}（回捞证据：{} | 概念={} | viol={:.4}）",
                        rec.realized.sentence, rec.verbatim_evidence, rec.concept_name, rec.logic_violation
                    );
                    return UnifiedQaOutcome {
                        kind: QaResolutionKind::GapRecoveredFromHippocampus,
                        answer,
                        material_hits,
                        gap_recovery: Some(rec),
                        trace,
                    };
                }
            }

            // 2B. Direct 2-concept Projector Logic Room verification (`Π_a -> Π_b`, contrapositive, counterexample)
            let (ref ca, pa) = polar_matched[0];
            let (ref cb, pb) = polar_matched[polar_matched.len() - 1];
            if let (Some(raw_a), Some(raw_b)) = (room.proj(ca), room.proj(cb)) {
                let pi_a = if pa { raw_a } else { negate_proj(&raw_a) };
                let pi_b = if pb { raw_b } else { negate_proj(&raw_b) };
                let viol = implies_violation(&pi_a, &pi_b);
                let compat = compatible_volume(&pi_a, &pi_b);
                trace.logic_violation = Some(viol);
                trace.logic_compat_vol = Some(compat);
                let ces: Vec<String> = if pa && pb && viol >= 0.08 {
                    room.find_counterexamples(ca, cb)
                        .into_iter()
                        .map(|(name, _)| name)
                        .collect()
                } else if !pa && !pb && viol >= 0.08 {
                    // Exact orthogonal-complement duality for Denying the Antecedent (`¬A ⇏ ¬B`):
                    // `(I - Π_A) \ (I - Π_B) = Π_B \ Π_A` -> alternative causes of `B` outside `A`!
                    room.find_counterexamples(cb, ca)
                        .into_iter()
                        .map(|(name, _)| name)
                        .collect()
                } else {
                    Vec::new()
                };
                trace.logic_counterexamples = ces.clone();

                let lbl = |c: &str, p: bool| {
                    if p {
                        c.to_string()
                    } else {
                        format!("¬{}", c)
                    }
                };
                let same_comp = room.in_same_component(ca, cb);
                let verdict = if viol < 0.08 {
                    format!(
                        "成立：{} ⇒ {}（逻辑房「{}」，viol={:.4}）",
                        lbl(ca, pa),
                        lbl(cb, pb),
                        rname,
                        viol
                    )
                } else if !same_comp {
                    format!(
                        "无因果关联（独立支路）：{} 与 {} 互不连通，无推导关系（逻辑房「{}」，viol={:.4}）",
                        lbl(ca, pa),
                        lbl(cb, pb),
                        rname,
                        viol
                    )
                } else if compat < 0.08 {
                    format!(
                        "矛盾：{} 与 {} 不可共存（逻辑房「{}」，compat={:.4}）",
                        lbl(ca, pa),
                        lbl(cb, pb),
                        rname,
                        compat
                    )
                } else if !ces.is_empty() {
                    format!(
                        "不必然成立：{} ⇏ {}（viol={:.4}，矩阵反例：{}）",
                        lbl(ca, pa),
                        lbl(cb, pb),
                        viol,
                        ces.join("、")
                    )
                } else {
                    format!(
                        "相容但无必然蕴含：{} 与 {}（viol={:.4}, compat={:.4}）",
                        lbl(ca, pa),
                        lbl(cb, pb),
                        viol,
                        compat
                    )
                };
                trace.latency_us = t0.elapsed().as_micros();
                return UnifiedQaOutcome {
                    kind: QaResolutionKind::LogicMultiHopVerified,
                    answer: verdict,
                    material_hits,
                    gap_recovery: None,
                    trace,
                };
            }
        }

        // 3. Verbatim / Surface Hippocampus Recall (never distorts memorized source text!)
        if let Some(hit) = top_hit {
            trace.latency_us = t0.elapsed().as_micros();
            return UnifiedQaOutcome {
                kind: QaResolutionKind::HippocampusVerbatim,
                answer: hit.verbatim_text.clone(),
                material_hits,
                gap_recovery: None,
                trace,
            };
        }

        // 4. Honest Abstention (`∅`)
        trace.latency_us = t0.elapsed().as_micros();
        UnifiedQaOutcome {
            kind: QaResolutionKind::AbstainedEmpty,
            answer: "∅（未在海马体或逻辑房中查到充分闭环证据，拒绝编造）".to_string(),
            material_hits,
            gap_recovery: None,
            trace,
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
        let (ep_id, words) = if let Some(ref mut h5) = self.hippo_512 {
            let id = h5.memorize_new_sentence(raw_text);
            let ws = h5
                .episodic
                .entry(id)
                .map(|e| e.tokens.clone())
                .unwrap_or_default();
            (id, ws)
        } else {
            let id = self.hippo_bert.memorize_new_sentence(raw_text);
            let ws = self
                .hippo_bert
                .episodic
                .entry(id)
                .map(|e| e.tokens.clone())
                .unwrap_or_default();
            (id, ws)
        };
        let outcome = self.hippo.ingest_words(paragraph_id, &words);
        let enc = if outcome.is_new_for_reasoning {
            self.converter.encode_strings_mut(&outcome.words)
        } else {
            Vec::new()
        };
        (ep_id, enc)
    }

    pub fn recall_and_verify_qa(&self, query: &str, top_k: usize) -> Vec<VerifiedMaterialHit> {
        let (read, materials) = if let Some(ref h5) = self.hippo_512 {
            (h5.read_sentence(query), h5.recall_materials(query, top_k))
        } else {
            (
                self.hippo_bert.read_sentence(query),
                self.hippo_bert.recall_materials(query, top_k),
            )
        };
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
        let use_hybrid = self.char_converter.vocab_size() > 0;
        let (pi_gap, q_gap, _) = if use_hybrid {
            room.build_unexplained_gap_query_hybrid(
                &self.converter,
                &self.char_converter,
                obs_concept,
                ruled_out,
            )?
        } else {
            room.build_unexplained_gap_query(&self.converter, obs_concept, ruled_out)?
        };

        let room_concept_refs: Vec<&str> = room.concepts.iter().map(|s| s.as_str()).collect();
        let mut hits: Vec<(usize, usize, f64, String, String)> = Vec::new();
        for (ep_idx, ep) in self.hippo.episodes().iter().enumerate() {
            let raw_text: String = ep.words.concat();
            // A conditional rule defining `cause -> obs_concept` mentions `obs_concept` itself and
            // is NEVER an independent episodic observation that `cause` actually occurred!
            if raw_text.contains(obs_concept) {
                continue;
            }
            let read = if let Some(ref h5) = self.hippo_512 {
                h5.read_sentence(&raw_text)
            } else {
                self.hippo_bert.read_sentence(&raw_text)
            };
            // Preserve multi-token room concepts inside `raw_text` (e.g. `海拔缺氧` split by
            // `hippo_512` into `海拔` + `缺氧`) without breaking single-token episodes.
            let has_exact_concept = ep.words.iter().any(|w| room.proj(w).is_some());
            let ep_toks: Vec<String> = if has_exact_concept
                || !room_concept_refs.iter().any(|c| raw_text.contains(c))
            {
                ep.words.clone()
            } else {
                segment_preserving_spans(&raw_text, &room_concept_refs, |t| {
                    self.segment_open_words(t)
                })
                .0
            };
            let token_w: Vec<f64> = ep_toks
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    if room.proj(w).is_some() {
                        1.0
                    } else {
                        match read.token_roles.get(i).copied().unwrap_or(WordRoleClass::Content) {
                            WordRoleClass::Glue => 0.0,
                            WordRoleClass::Content | WordRoleClass::Switch => 1.0,
                        }
                    }
                })
                .collect();
            let ys = if use_hybrid {
                convert_clause_hybrid_v2(&self.converter, &self.char_converter, &ep_toks)
            } else {
                self.converter.convert_clause_strings(&ep_toks)
            };
            let (sc, tok_idx) = self
                .clamped_relay
                .score_bilateral_episode_presence_gated(&ys, &token_w, &q_gap);
            if sc > 1e-4 && tok_idx < ep_toks.len() {
                let tok = ep_toks[tok_idx].clone();
                if ep.paragraph_id == current_paragraph_id {
                    if let Some(pf) = room.proj(&tok) {
                        let viol = implies_violation(&pf, &pi_gap);
                        if viol < 0.05 {
                            let seg_keys = self.segment_open_words(&tok);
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
                            let realized = if let Some(ref h5) = self.hippo_512 {
                                h5.realize_sentence(&req)
                            } else {
                                self.hippo_bert.realize_sentence(&req)
                            };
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
                    let seg_keys = self.segment_open_words(&tok);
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
                    let realized = if let Some(ref h5) = self.hippo_512 {
                        h5.realize_sentence(&req)
                    } else {
                        self.hippo_bert.realize_sentence(&req)
                    };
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
        let h5_frozen = usize::from(self.hippo_512.is_some());
        let h5_ok = usize::from(
            self.hippo_512
                .as_ref()
                .map(|h| h.verify_frozen_0bit())
                .unwrap_or(false),
        );
        let mh_frozen = usize::from(self.math_hippo.is_some());
        let mh_ok = usize::from(
            self.math_hippo
                .as_ref()
                .map(|m| m.verify_frozen_0bit())
                .unwrap_or(false),
        );
        (
            conv_ok
                && hb_surf_ok == hb_surf_frozen
                && h5_ok == h5_frozen
                && mh_ok == mh_frozen
                && relay_ok == relay_frozen
                && blocks_ok == blocks_frozen
                && shells_ok == shells_frozen
                && rooms_ok == rooms_frozen,
            blocks_ok + shells_ok + rooms_ok + relay_ok + hb_surf_ok + h5_ok + mh_ok,
            blocks_frozen + shells_frozen + rooms_frozen + relay_frozen + hb_surf_frozen + h5_frozen + mh_frozen,
        )
    }
}
