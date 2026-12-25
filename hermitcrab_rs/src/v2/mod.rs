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
    math_kernel::{
        audit_math_numbers_in_chinese, audit_math_numbers_strict, exec_math_call,
        extract_numeric_tokens,
    },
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

/// One recorded turn in [`DialogueContext`] multi-turn working memory.
#[derive(Clone, Debug)]
pub struct DialogueTurn {
    pub user_text: String,
    pub assistant_reply: String,
    pub tag: String,
}

/// Ephemeral multi-turn conversational working memory attached to [`HermitCrabV2`].
/// Strictly `0-bit` separated from all frozen neural organs (Chinese Hippocampus #1,
/// Math Hippocampus #2, and Reasoning Layer): tracks active entities, the active memorized
/// passage for anaphora/summary follow-ups, and the latest math problem/outcome for interactive
/// what-if parameter edits and chained calculations.
#[derive(Clone, Debug)]
pub struct DialogueContext {
    pub turns: Vec<DialogueTurn>,
    pub active_entities: Vec<String>,
    pub active_passage_entry_id: Option<usize>,
    pub active_passage_text: Option<String>,
    /// Standalone base math word problem (preserved across short chained arithmetic turns).
    pub base_math_question: Option<String>,
    /// Most recent math problem text (base or rewritten).
    pub last_math_question: Option<String>,
    /// Most recent verified math outcome (holds exact numeric values for chained ops).
    pub last_math_outcome: Option<MathSolveOutcome>,
    /// Monotonic paragraph ID for seamless online declarative intake without `/learn`.
    pub next_paragraph_id: usize,
}

impl Default for DialogueContext {
    fn default() -> Self {
        Self {
            turns: Vec::new(),
            active_entities: Vec::new(),
            active_passage_entry_id: None,
            active_passage_text: None,
            base_math_question: None,
            last_math_question: None,
            last_math_outcome: None,
            next_paragraph_id: 1,
        }
    }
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
    /// Optional read-only FP16 `HNLI v1` Cross-Encoder Semantic Eye (`[p; SEP; h]` -> Neutral/Entail/Contradict,
    /// trained on 430k real `cn_nli_train` pairs, `0-bit` frozen, ZERO Softmax readout).
    pub nli_cross: Option<crate::hippocampus_v2::nli_cross::NliCrossEncoder512>,
    /// Optional dedicated writing realizer (`HCR3`, decoupled from `h5.realizer` short-answer/abstain mouth).
    /// When mounted, `compose_essay_dual_mouth` routes factual distillation & gap queries to `h5.realizer`
    /// and smooth outline-to-prose realization to `writing_realizer` — zero cross-training interference!
    pub writing_realizer: Option<crate::hippocampus_v2::realizer::ChineseRealizer512V3>,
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
    /// Optional learned entity-agnostic question verification direction head (`keep` vs `flip`).
    pub qdir_head: Option<projector_logic::QDirHead>,
    /// Optional learned compact non-commutative `GL(8)` analogy transition head.
    pub gl8_head: Option<hierarchical_folding::CompactGl8AnalogyHead>,
    pub polarity_gate: SparsePolarityGate,
    pub dual_speed_solver: DualSpeedAlgebraicSolver,
    pub spotlight: Spotlight64,
    /// Multi-turn conversational working memory (`0-bit` decoupled from frozen weights).
    pub dialogue: DialogueContext,
}

/// Explicit Reasoning-Layer evidence verdict (reclaims refusal authority from the speaking organ!).
/// The speaking organ (`512D` realizer) ONLY realizes the verdict issued here — it must not
/// unilaterally decide whether to answer, reason across hops, or abstain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvidenceVerdict {
    /// Locked evidence directly supports answering from `focused_passage`.
    Answer {
        focused_passage: String,
        matched_slots: usize,
        total_slots: usize,
    },
    /// Partial evidence exists, but a required bridge/switch relation is missing — suitable for
    /// retrieval/follow-up question or self-iteration gap filling rather than blind guessing.
    NeedBridge {
        focused_passage: String,
        missing_cues: Vec<String>,
    },
    /// Evidence lacks key target relation/attribute slots (honest abstention issued by Reasoning Layer).
    Abstain {
        missing_cues: Vec<String>,
        reason: String,
    },
}

/// Objective structural or semantic gap detected by the Reasoning Layer / Semantic Eye during
/// dual-mouth essay orchestration (ZERO hardcoded Chinese rule triggers!).
#[derive(Clone, Debug)]
pub enum EssayGapKind {
    ChainBreak {
        from_beat: String,
        to_beat: String,
    },
    MissingBeat {
        beat_index: usize,
        beat: String,
        anchors: Vec<String>,
    },
    UnsupportedClaim {
        sentence: String,
        nli_scores: [f32; 3],
    },
    Contradiction {
        sentence: String,
        conflict_with: String,
        nli_scores: [f32; 3],
    },
}

/// Full inspectable trace returned by [`HermitCrabV2::compose_essay_dual_mouth`].
#[derive(Clone, Debug)]
pub struct DualMouthEssayTrace {
    pub theme: String,
    pub initial_beats: Vec<String>,
    pub short_mouth_facts: Vec<String>,
    pub gaps_found: Vec<EssayGapKind>,
    pub draft: String,
    pub writer_used: &'static str,
    pub audit_note: String,
    pub passed: bool,
    pub contradictions_after: usize,
    pub beat_cov: usize,
    pub beat_total: usize,
}

impl DualMouthEssayTrace {
    fn empty(theme: &str, beats: &[String], note: &str) -> Self {
        Self {
            theme: theme.to_string(),
            initial_beats: beats.to_vec(),
            short_mouth_facts: Vec::new(),
            gaps_found: Vec::new(),
            draft: String::new(),
            writer_used: "none",
            audit_note: note.to_string(),
            passed: false,
            contradictions_after: 0,
            beat_cov: 0,
            beat_total: beats.len(),
        }
    }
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
            nli_cross: None,
            writing_realizer: None,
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
            qdir_head: None,
            gl8_head: None,
            polarity_gate: SparsePolarityGate::new(seed + 2500),
            dual_speed_solver: DualSpeedAlgebraicSolver::new(),
            spotlight: Spotlight64::new(),
            dialogue: DialogueContext::default(),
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
        engine.dialogue.next_paragraph_id = engine.hippo.episodes().len() + 1;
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

    /// Pure information-theoretic sentence evidence locker (zero hardcoded stopwords, zero averaging!):
    /// splits `passage` into real sentences, segments with Hippocampus's own open-vocab tokenizer,
    /// and retains the highest IDF-weighted matched sentence(s) (`>= 0.72 * best_score`) so the
    /// `512D` speaking organ answers strictly from the question-relevant evidence sentence(s)
    /// without recency or first-sentence copy bias.
    pub fn select_evidence_passage(&self, passage: &str, query: &str) -> String {
        let mut sents: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in passage.chars() {
            cur.push(ch);
            if matches!(ch, '。' | '！' | '？' | '；') {
                let t = cur.trim();
                if t.chars().count() >= 4 {
                    sents.push(t.to_string());
                }
                cur.clear();
            }
        }
        let rem = cur.trim();
        if rem.chars().count() >= 4 {
            sents.push(rem.to_string());
        }
        if sents.len() <= 1 {
            return passage.to_string();
        }
        // Tokenize query & sentences with open-vocab segmenter (pure content tokens, ignoring punct)
        let is_punct = |t: &str| {
            t.chars()
                .all(|c| !c.is_alphanumeric() && !('\u{4E00}'..='\u{9FFF}').contains(&c))
        };
        let q_toks: Vec<String> = self
            .segment_open_words(query)
            .into_iter()
            .filter(|t| !is_punct(t) && t.chars().count() >= 1)
            .collect();
        let mut q_uniq: Vec<String> = Vec::new();
        for t in q_toks {
            if !q_uniq.contains(&t) {
                q_uniq.push(t);
            }
        }
        if q_uniq.is_empty() {
            return passage.to_string();
        }
        let s_toks: Vec<Vec<String>> = sents
            .iter()
            .map(|s| {
                self.segment_open_words(s)
                    .into_iter()
                    .filter(|t| !is_punct(t))
                    .collect()
            })
            .collect();
        let n_s = sents.len() as f64;
        // Pure Shannon sentence-discriminating self-information: `ln(N / df)`.
        // Any token appearing in ALL sentences (`df == N`) yields strictly `0.0` bits so shared
        // entities or ubiquitous particles never inflate a wrong sentence's ratio above threshold
        // (zero hardcoded stopwords, zero averaging!).
        let mut scores = vec![0.0f64; sents.len()];
        let mut max_disc_chars = 0usize;
        for qt in &q_uniq {
            let qlen = qt.chars().count();
            // For multi-char words, measure presence via substring so tokenizer boundary splits
            // (e.g. `塞`+`利姆` vs `塞利姆`) never create a phantom df=1 signal on the wrong sentence!
            let hits: Vec<bool> = if qlen >= 2 {
                sents.iter().map(|s| s.contains(qt.as_str())).collect()
            } else {
                s_toks
                    .iter()
                    .map(|st| st.iter().any(|x| x == qt))
                    .collect()
            };
            let df = hits.iter().filter(|&&h| h).count();
            if df == 0 || df >= sents.len() {
                continue;
            }
            // Each discriminating word contributes 1 self-info unit (length-invariant for ≥2 chars),
            // so a multi-char transliterated name cannot drown out a unique predicate word.
            let idf = (n_s / (df as f64)).ln();
            let char_boost = if qlen >= 2 {
                max_disc_chars = max_disc_chars.max(qlen);
                1.0
            } else {
                0.35
            };
            for (i, &h) in hits.iter().enumerate() {
                if h {
                    scores[i] += idf * char_boost;
                }
            }
        }
        // Do not discard sentences on pure 1-char coreference/function-word overlap (e.g. "他后来把它怎么样了？")
        if max_disc_chars < 2 {
            return passage.to_string();
        }
        let best = scores.iter().copied().fold(0.0f64, f64::max);
        if best <= 1e-9 {
            return passage.to_string();
        }
        let keep_thr = best * 0.72;
        let kept: Vec<&str> = sents
            .iter()
            .enumerate()
            .filter(|(i, _)| scores[*i] >= keep_thr)
            .map(|(_, s)| s.as_str())
            .collect();
        if kept.is_empty() {
            passage.to_string()
        } else {
            kept.join("")
        }
    }

    /// Reasoning-Layer explicit evidence sufficiency verdict (ZERO hardcoded Chinese keyword lists!).
    /// Computes which substantive `≥2`-char query content slots are grounded in the locked passage
    /// versus missing — so refusal/bridge decisions belong strictly to the Reasoning Layer rather
    /// than being silently delegated to the `512D` speaking organ.
    pub fn judge_evidence_verdict(&self, passage: &str, query: &str) -> EvidenceVerdict {
        let focused = self.select_evidence_passage(passage, query);
        if focused.trim().is_empty() {
            return EvidenceVerdict::Abstain {
                missing_cues: Vec::new(),
                reason: "空证据".to_string(),
            };
        }
        let is_punct = |t: &str| {
            t.chars()
                .all(|c| !c.is_alphanumeric() && !('\u{4E00}'..='\u{9FFF}').contains(&c))
        };
        let q_slots: Vec<String> = self
            .segment_open_words(query)
            .into_iter()
            .filter(|t| !is_punct(t) && t.chars().count() >= 2)
            .collect();
        let mut uniq_slots: Vec<String> = Vec::new();
        for s in q_slots {
            if !uniq_slots.contains(&s) {
                uniq_slots.push(s);
            }
        }
        // Pure 1-char / zero-overlap follow-up (e.g. "他后来把它怎么样了？"): leave active passage intact
        if uniq_slots.is_empty() {
            return EvidenceVerdict::Answer {
                focused_passage: focused,
                matched_slots: 0,
                total_slots: 0,
            };
        }
        let mut matched = 0usize;
        let mut missing: Vec<String> = Vec::new();
        for slot in &uniq_slots {
            if focused.contains(slot.as_str()) {
                matched += 1;
            } else {
                missing.push(slot.clone());
            }
        }
        let total = uniq_slots.len();
        if matched == 0 {
            EvidenceVerdict::Abstain {
                missing_cues: missing,
                reason: "证据中无匹配的目标关系/概念槽位".to_string(),
            }
        } else if missing.is_empty() || matched * 2 >= total {
            EvidenceVerdict::Answer {
                focused_passage: focused,
                matched_slots: matched,
                total_slots: total,
            }
        } else {
            EvidenceVerdict::NeedBridge {
                focused_passage: focused,
                missing_cues: missing,
            }
        }
    }

    /// Cold-load optional entity-agnostic `QDirHead` sidecar (`keep` vs `flip`, zero hardcoded rules).
    pub fn load_qdir_head<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let head = projector_logic::QDirHead::load_from_json(path)?;
        self.qdir_head = Some(head);
        Ok(())
    }

    /// Cold-load optional compact non-commutative `GL(8)` analogy transition head sidecar.
    pub fn load_gl8_head<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let head = hierarchical_folding::CompactGl8AnalogyHead::load_from_json(path)?;
        self.gl8_head = Some(head);
        Ok(())
    }

    /// Encode a multi-clause sentence using the loaded `GL(8)` analogy transition head (if any).
    pub fn encode_analogy_gl8(&self, text: &str) -> Option<Vec64> {
        let head = self.gl8_head.as_ref()?;
        let br = self.bridge_pool.frozen_shells.first()?;
        let mut cls = Vec::new();
        for rc in Hippocampus::split_natural_clauses(text) {
            let ts = self.segment_open_words(&rc);
            if ts.len() >= 2 {
                let ys = convert_clause_hybrid_v2(&self.converter, &self.char_converter, &ts);
                let p1 = br.forward_qk_pass(&ys);
                let p2 = br.forward_qk_pass(&p1.h);
                cls.push((ys, p2.h));
            }
        }
        if cls.is_empty() {
            let ts = self.segment_open_words(text);
            if !ts.is_empty() {
                let ys = convert_clause_hybrid_v2(&self.converter, &self.char_converter, &ts);
                let p1 = br.forward_qk_pass(&ys);
                let p2 = br.forward_qk_pass(&p1.h);
                cls.push((ys, p2.h));
            }
        }
        Some(head.encode_clauses(&cls))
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

    /// Mount an optional read-only FP16 `HNLI v1` cross-encoder semantic eye (`0-bit` frozen).
    pub fn load_nli_cross_512<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let enc = crate::hippocampus_v2::nli_cross::NliCrossEncoder512::load_hnli(path)?;
        self.nli_cross = Some(enc);
        Ok(())
    }

    /// Mount an optional independent `HCR3` writing organ (decoupled from `h5.realizer` short-answer mouth).
    pub fn load_writing_realizer_hcr3<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let model = crate::hippocampus_v2::realizer::ChineseRealizer512V3::load_hcr3(path)?;
        self.writing_realizer = Some(model);
        Ok(())
    }

    /// Evaluate `(premise, hypothesis)` via the mounted `512D` cross-encoder semantic eye.
    pub fn score_nli_pair(
        &self,
        premise: &str,
        hypothesis: &str,
    ) -> Option<(crate::hippocampus_v2::nli_cross::NliVerdict, [f32; 3])> {
        self.nli_cross.as_ref().map(|e| e.score_pair(premise, hypothesis))
    }

    /// Extract a quoted claim (`“...”` or `「...」`) from a reading-verification question
    /// purely by punctuation delimiters (ZERO hardcoded Chinese trigger words!).
    pub fn extract_quoted_claim(question: &str) -> Option<String> {
        for (open, close) in [('“', '”'), ('「', '」'), ('"', '"')] {
            if let Some(s) = question.find(open) {
                let rest = &question[s + open.len_utf8()..];
                if let Some(e) = rest.find(close) {
                    let inner = rest[..e].trim();
                    if inner.chars().count() >= 4 {
                        return Some(inner.to_string());
                    }
                }
            }
        }
        None
    }

    /// Eye-decides, Mouth-speaks: verify a quoted claim strictly via the mounted `512D`
    /// `nli_cross` semantic eye against `passage` (never lets a small speaking organ guess truth!).
    pub fn verify_claim_against_passage(
        &self,
        passage: &str,
        claim: &str,
    ) -> Option<(crate::hippocampus_v2::nli_cross::NliVerdict, [f32; 3], String)> {
        use crate::hippocampus_v2::nli_cross::NliVerdict;
        let (v, sc) = self.score_nli_pair(passage, claim)?;
        let reply = match v {
            NliVerdict::Entail => format!("符合原文。依据：{}", passage),
            NliVerdict::Contradict => format!("不符合原文，存在矛盾。原文表述为：{}", passage),
            NliVerdict::Neutral => format!("原文未明确证实该说法，不能直接判定。原文表述为：{}", passage),
        };
        Some((v, sc, reply))
    }

    /// Generate a summary via the mounted `HCR3` realizer guarded by `nli_cross_512d`:
    /// if the draft contradicts `passage` (e.g. flipping `基本恢复通行` -> `未能通行`),
    /// retries with a stricter guard, and if still contradictory falls back to the highest-entailment
    /// source sentence (`fell_back = true`) — NEVER emits a hallucinated contradiction!
    pub fn summarize_with_nli_guard(
        &self,
        passage: &str,
        max_tokens: usize,
    ) -> Option<(String, crate::hippocampus_v2::nli_cross::NliVerdict, [f32; 3], bool)> {
        use crate::hippocampus_v2::nli_cross::NliVerdict;
        let h5 = self.hippo_512.as_ref()?;
        let rz = h5.realizer.as_ref()?;
        let nli = self.nli_cross.as_ref()?;
        let prompt = format!("[总结]基于给定的文本，生成一个短文本摘要。\n{}", passage);
        let d1 = rz.generate(&prompt, &h5.char_to_id, &h5.id_to_char, max_tokens, 1.08);
        let (v1, s1) = nli.score_pair(passage, &d1);
        if v1 != NliVerdict::Contradict {
            return Some((d1, v1, s1, false));
        }
        // Retry once with tighter repetition/n-gram guard
        let d2 = rz.generate_with_guard(&prompt, &h5.char_to_id, &h5.id_to_char, max_tokens, 1.15, 4);
        let (v2, s2) = nli.score_pair(passage, &d2);
        if v2 != NliVerdict::Contradict {
            return Some((d2, v2, s2, false));
        }
        // Honest extractive fallback: pick the source clause with highest `entail - contradict`
        let cands: Vec<&str> = passage
            .split(&['。', '！', '？', '；', '，'][..])
            .map(|s| s.trim())
            .filter(|s| s.chars().count() >= 8)
            .collect();
        let mut best: Option<(f32, String, NliVerdict, [f32; 3])> = None;
        for c in cands {
            let (vc, sc) = nli.score_pair(passage, c);
            let m = sc[1] - sc[2];
            if best.as_ref().map(|b| m > b.0).unwrap_or(true) {
                best = Some((m, format!("{}。", c), vc, sc));
            }
        }
        if let Some((_, txt, vf, sf)) = best {
            Some((txt, vf, sf, true))
        } else {
            Some((d1, v1, s1, true))
        }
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
    /// Dual-mouth, gap-driven closed-loop essay composer:
    /// - **Reasoning Layer** checks root-theme anchoring, outline coverage, and adjacent-beat continuity;
    /// - **Short-Answer Mouth** (`h5.realizer`) supplies crisp atomic facts & fills `ChainBreak` / `MissingBeat` gaps;
    /// - **Writing Mouth** (`self.writing_realizer`, or `h5.realizer` fallback) drafts fluent prose candidates;
    /// - **Semantic Eye** (`self.nli_cross`, optional) hard-gates contradictions & flags unsupported (`Neutral`) claims.
    /// Zero hardcoded Chinese keyword lists, zero Softmax, zero averaging dilution, zero cross-space residual addition.
    pub fn compose_essay_dual_mouth(&self, theme: &str, beats: &[String]) -> DualMouthEssayTrace {
        use crate::hippocampus_v2::nli_cross::NliVerdict;
        let t0 = std::time::Instant::now();
        let clean_theme = theme.trim().to_string();
        let Some(ref h5) = self.hippo_512 else {
            return DualMouthEssayTrace::empty(&clean_theme, beats, "未挂载 512D 海马体");
        };
        let Some(ref short_rz) = h5.realizer else {
            return DualMouthEssayTrace::empty(&clean_theme, beats, "未挂载 HCR3 短答嘴");
        };
        let (writer_rz, writer_used) = if let Some(ref wr) = self.writing_realizer {
            (wr, "independent_writer")
        } else {
            (short_rz, "fallback_short_mouth")
        };

        let extract_anchors = |txt: &str, min_len: usize| -> Vec<String> {
            let rd = h5.read_sentence(txt);
            rd.tokens
                .iter()
                .zip(rd.token_roles.iter())
                .filter(|(t, r)| {
                    **r != WordRoleClass::Glue
                        && t.chars().count() >= min_len
                        && !t.chars().all(|c| {
                            c.is_ascii_punctuation() || "，。！？；：、“”‘’（）《》、".contains(c)
                        })
                })
                .map(|(t, _)| t.clone())
                .collect()
        };

        let split_sents = |txt: &str| -> Vec<String> {
            txt.split(&['。', '！', '？', '；', '\n'][..])
                .map(|s| s.trim().to_string())
                .filter(|s| s.chars().count() >= 6)
                .collect()
        };

        let count_repeat_4grams = |txt: &str| -> usize {
            let cs: Vec<char> = txt.chars().filter(|c| !c.is_whitespace()).collect();
            if cs.len() < 8 {
                return 0;
            }
            let mut seen = std::collections::HashSet::new();
            let mut rep = 0usize;
            for w in cs.windows(4) {
                let g: String = w.iter().collect();
                if !seen.insert(g) {
                    rep += 1;
                }
            }
            rep
        };

        // 1. Seed initial outline from caller or Hippocampus verbatim recall.
        let mut initial_beats: Vec<String> = beats
            .iter()
            .map(|b| b.trim().trim_end_matches(&['。', '！', '？'][..]).to_string())
            .filter(|b| !b.is_empty())
            .collect();
        if initial_beats.is_empty() {
            for h in self.recall_and_verify_qa(&clean_theme, 3) {
                let s = h.verbatim_text.trim().trim_end_matches(&['。', '！', '？'][..]).to_string();
                if !s.is_empty() {
                    initial_beats.push(s);
                }
            }
            if initial_beats.is_empty() {
                initial_beats.push(format!("围绕{}展开描写", clean_theme));
            }
        }

        let mut gaps_found: Vec<EssayGapKind> = Vec::new();
        let mut short_mouth_facts: Vec<String> = Vec::new();

        // 2. Short-answer mouth distills overly long raw beats into atomic, NLI-verified facts,
        //    and checks adjacent beats for `ChainBreak` (zero shared anchors + low NLI link).
        let distill_fact = |raw: &str| -> String {
            if raw.chars().count() <= 34 {
                return raw.to_string();
            }
            if let Some((sum, v, _, _)) = self.summarize_with_nli_guard(raw, 72) {
                let cleaned = sum.trim().trim_end_matches(&['。', '！', '？'][..]).to_string();
                if !cleaned.is_empty() && v != NliVerdict::Contradict {
                    return cleaned;
                }
            }
            raw.to_string()
        };

        let theme_anchors = extract_anchors(&clean_theme, 1);
        let theme_anchors_2: std::collections::HashSet<String> = extract_anchors(&clean_theme, 2).into_iter().collect();
        let distinctive_anchors = |txt: &str| -> Vec<String> {
            let full = extract_anchors(txt, 2);
            let dist: Vec<String> = full
                .iter()
                .filter(|a| !theme_anchors_2.contains(a.as_str()) && !clean_theme.contains(a.as_str()))
                .cloned()
                .collect();
            if dist.is_empty() { full } else { dist }
        };

        for (i, b) in initial_beats.iter().enumerate() {
            short_mouth_facts.push(distill_fact(b));
            if i + 1 < initial_beats.len() {
                let b_next = &initial_beats[i + 1];
                let a1 = distinctive_anchors(b);
                let a2 = distinctive_anchors(b_next);
                let shared = a1.iter().any(|x| a2.contains(x));
                let nli_linked = if let Some((v, sc)) = self.score_nli_pair(b, b_next) {
                    v == NliVerdict::Entail || sc[1] >= 0.0
                } else {
                    false
                };
                if !shared && !nli_linked {
                    gaps_found.push(EssayGapKind::ChainBreak {
                        from_beat: b.clone(),
                        to_beat: b_next.clone(),
                    });
                    // Ask Hippocampus + short-answer mouth for a verified bridging fact (never hallucinate!).
                    let bridge_q = format!("{} {}", b, b_next);
                    for hit in self.recall_and_verify_qa(&bridge_q, 2) {
                        let cand = hit.verbatim_text.trim().trim_end_matches(&['。', '！', '？'][..]);
                        if cand.is_empty()
                            || initial_beats.iter().any(|x| x == cand)
                            || short_mouth_facts.iter().any(|x| x == cand)
                        {
                            continue;
                        }
                        let ac = distinctive_anchors(cand);
                        let links_l = ac.iter().any(|x| a1.contains(x));
                        let links_r = ac.iter().any(|x| a2.contains(x));
                        if links_l || links_r {
                            let bridge_fact = distill_fact(cand);
                            short_mouth_facts.push(bridge_fact);
                            break;
                        }
                    }
                }
            }
        }

        let beat_anchors: Vec<Vec<String>> = initial_beats
            .iter()
            .map(|b| distinctive_anchors(b))
            .collect();

        // Hard-gate evaluation (NO averaging dilution; distinctive beat anchors prevent shared-subject spoofing!).
        let evaluate = |draft: &str| -> (bool, usize, usize, usize, usize, Vec<EssayGapKind>) {
            let theme_ok = draft.contains(&clean_theme)
                || (!theme_anchors.is_empty()
                    && theme_anchors.iter().filter(|a| draft.contains(a.as_str())).count() * 2
                        >= theme_anchors.len());
            let mut local_gaps = Vec::new();
            let mut beat_cov = 0usize;
            for (idx, anc) in beat_anchors.iter().enumerate() {
                let hits = anc.iter().filter(|a| draft.contains(a.as_str())).count();
                // Require at least half of distinctive anchors (prevents single word like `曹仁` spoofing all beats!)
                let covered = anc.is_empty() || hits * 2 >= anc.len();
                if covered {
                    beat_cov += 1;
                } else {
                    local_gaps.push(EssayGapKind::MissingBeat {
                        beat_index: idx,
                        beat: initial_beats[idx].clone(),
                        anchors: anc.clone(),
                    });
                }
            }
            let sents = split_sents(draft);
            let mut contradictions = 0usize;
            let mut unsupported = 0usize;
            if self.nli_cross.is_some() {
                for w in sents.windows(2) {
                    if let Some((v, sc)) = self.score_nli_pair(&w[0], &w[1]) {
                        if v == NliVerdict::Contradict && sc[2] > 0.35 {
                            contradictions += 1;
                            local_gaps.push(EssayGapKind::Contradiction {
                                sentence: w[1].clone(),
                                conflict_with: w[0].clone(),
                                nli_scores: sc,
                            });
                        }
                    }
                }
                if sents.len() >= 3 {
                    if let Some((v, sc)) = self.score_nli_pair(&sents[0], sents.last().unwrap()) {
                        if v == NliVerdict::Contradict && sc[2] > 0.35 {
                            contradictions += 1;
                            local_gaps.push(EssayGapKind::Contradiction {
                                sentence: sents.last().unwrap().clone(),
                                conflict_with: sents[0].clone(),
                                nli_scores: sc,
                            });
                        }
                    }
                }
                for s in &sents {
                    let mut best_ent = f32::NEG_INFINITY;
                    let mut best_sc = [0.0f32; 3];
                    let mut fact_contra: Option<(String, [f32; 3])> = None;
                    for fact in &short_mouth_facts {
                        if let Some((v, sc)) = self.score_nli_pair(fact, s) {
                            if sc[1] > best_ent {
                                best_ent = sc[1];
                                best_sc = sc;
                            }
                            if v == NliVerdict::Contradict && sc[2] > 0.50 {
                                fact_contra = Some((fact.clone(), sc));
                            }
                        }
                    }
                    if let Some((cf, sc)) = fact_contra {
                        contradictions += 1;
                        local_gaps.push(EssayGapKind::Contradiction {
                            sentence: s.clone(),
                            conflict_with: cf,
                            nli_scores: sc,
                        });
                    } else if best_ent < -0.25 && !short_mouth_facts.is_empty() {
                        unsupported += 1;
                        local_gaps.push(EssayGapKind::UnsupportedClaim {
                            sentence: s.clone(),
                            nli_scores: best_sc,
                        });
                    }
                }
            }
            let rep4 = count_repeat_4grams(draft);
            (theme_ok, beat_cov, contradictions, unsupported, rep4, local_gaps)
        };

        let is_better = |a: &(bool, usize, usize, usize, usize),
                         b: &(bool, usize, usize, usize, usize)|
         -> bool {
            // Strict lexicographic priority: root theme > zero contradiction > beat coverage > fewer unsupported > fewer repeats
            (a.0, std::cmp::Reverse(a.2), a.1, std::cmp::Reverse(a.3), std::cmp::Reverse(a.4))
                > (b.0, std::cmp::Reverse(b.2), b.1, std::cmp::Reverse(b.3), std::cmp::Reverse(b.4))
        };

        // 3. Writing mouth generates 3 deterministic guarded candidates from the distilled outline.
        let outline = short_mouth_facts.join(" → ");
        let prompt = format!("[提纲成文] 主题:{} | 提纲:{}", clean_theme, outline);
        let configs = [(1.05f32, 8usize), (1.10, 6), (1.16, 4)];
        let mut best_txt = String::new();
        let mut best_score = (false, 0usize, usize::MAX, usize::MAX, usize::MAX);
        let mut best_gaps: Vec<EssayGapKind> = Vec::new();
        let mut candidates_run = 0usize;

        for (rep_p, ng) in configs {
            let cand = writer_rz.generate_with_guard(
                &prompt,
                &h5.char_to_id,
                &h5.id_to_char,
                210,
                rep_p,
                ng,
            );
            candidates_run += 1;
            let (ok, cov, con, uns, rep4, lgaps) = evaluate(&cand);
            let sc = (ok, cov, con, uns, rep4);
            if best_txt.is_empty() || is_better(&sc, &best_score) {
                best_txt = cand;
                best_score = sc;
                best_gaps = lgaps;
            }
            // Early exit when clean on all hard gates!
            if ok && con == 0 && cov == initial_beats.len() && uns == 0 {
                break;
            }
        }

        // 4. Targeted repair pass (NO full restart):
        //    - If a sentence contradicts grounded facts, replace it with its matching grounded fact (deduped);
        //    - If a beat is missing (or unsupported hallucination crept in), replace/splice via short-answer mouth.
        let mut repaired = false;
        let mut repaired_txt = best_txt.clone();
        if (best_score.2 > 0 || best_score.3 > 0) && self.nli_cross.is_some() {
            let sents = split_sents(&repaired_txt);
            let mut kept: Vec<String> = Vec::new();
            for s in sents {
                let contra_fact = short_mouth_facts.iter().find(|fact| {
                    matches!(self.score_nli_pair(fact, &s), Some((NliVerdict::Contradict, sc)) if sc[2] > 0.50)
                });
                let self_contra = kept.last().map(|prev| {
                    matches!(self.score_nli_pair(prev, &s), Some((NliVerdict::Contradict, sc)) if sc[2] > 0.35)
                }).unwrap_or(false);
                if let Some(fact) = contra_fact {
                    if !kept.iter().any(|k| k.contains(fact.as_str()) || fact.contains(k.as_str())) {
                        kept.push(fact.clone());
                    }
                    repaired = true;
                } else if self_contra {
                    repaired = true;
                } else {
                    // Check if this sentence is strictly unsupported (`Neutral` with very negative entailment)
                    let best_ent = short_mouth_facts
                        .iter()
                        .filter_map(|fact| self.score_nli_pair(fact, &s).map(|(_, sc)| sc[1]))
                        .fold(f32::NEG_INFINITY, f32::max);
                    if best_ent < -1.0 {
                        // Drop pure hallucination sentence (`曹仁宽、太子率水军三千` / `减少浪量` / `但得免于灭城`);
                        // matching missing beat will be restored cleanly below from grounded facts!
                        repaired = true;
                    } else {
                        kept.push(s);
                    }
                }
            }
            if repaired {
                repaired_txt = if kept.is_empty() {
                    String::new()
                } else {
                    format!("{}。", kept.join("。"))
                };
            }
        }

        // Re-evaluate missing beats on `repaired_txt` (after dropping any contradicted/hallucinated sentences)
        let missing_indices: Vec<usize> = beat_anchors
            .iter()
            .enumerate()
            .filter_map(|(idx, anc)| {
                let hits = anc.iter().filter(|a| repaired_txt.contains(a.as_str())).count();
                if anc.is_empty() || hits * 2 >= anc.len() {
                    None
                } else {
                    Some(idx)
                }
            })
            .collect();
        if !missing_indices.is_empty() {
            let mut addon: Vec<String> = Vec::new();
            for idx in missing_indices {
                let beat = &initial_beats[idx];
                let q_prompt = format!("[阅读问答] 短文:{} | 问题:请简要说明「{}」。", beat, clean_theme);
                let realized = short_rz.generate_with_guard(
                    &q_prompt,
                    &h5.char_to_id,
                    &h5.id_to_char,
                    60,
                    1.08,
                    4,
                );
                let r_clean = realized.trim().trim_end_matches(&['。', '！', '？'][..]).to_string();
                let r_hits = beat_anchors[idx]
                    .iter()
                    .filter(|a| r_clean.contains(a.as_str()))
                    .count();
                let use_short = !r_clean.is_empty()
                    && (beat_anchors[idx].is_empty() || r_hits * 2 >= beat_anchors[idx].len())
                    && !matches!(self.score_nli_pair(beat, &r_clean), Some((NliVerdict::Contradict, _)));
                let piece = if use_short { r_clean } else { beat.clone() };
                if !repaired_txt.contains(&piece) && !addon.contains(&piece) {
                    addon.push(piece);
                }
            }
            if !addon.is_empty() {
                let sep = if repaired_txt.is_empty()
                    || repaired_txt.ends_with('。')
                    || repaired_txt.ends_with('！')
                    || repaired_txt.ends_with('？')
                {
                    ""
                } else {
                    "。"
                };
                repaired_txt = format!("{}{}{}。", repaired_txt, sep, addon.join("。"));
                repaired = true;
            }
        }

        // Keep repaired draft strictly if it improves or preserves hard gates.
        let mut final_txt = best_txt;
        let mut final_score = best_score;
        let mut final_gaps = best_gaps;
        if repaired {
            let (ok, cov, con, uns, rep4, lgaps) = evaluate(&repaired_txt);
            let rsc = (ok, cov, con, uns, rep4);
            if is_better(&rsc, &final_score) {
                final_txt = repaired_txt;
                final_score = rsc;
                final_gaps = lgaps;
            }
        }

        for g in final_gaps {
            gaps_found.push(g);
        }

        let tot_b = initial_beats.len();
        let all_clean = final_score.0
            && final_score.2 == 0
            && final_score.3 == 0
            && (tot_b == 0 || final_score.1 * 10 >= tot_b * 7);
        let passed = all_clean;
        let status = if all_clean && !repaired && candidates_run == 1 {
            "PASS"
        } else if all_clean {
            "重审PASS"
        } else if final_score.0 && final_score.2 == 0 && final_score.3 > 0 {
            "待补证"
        } else {
            "预警"
        };
        let nli_tag = if self.nli_cross.is_some() { "语义眼=ON" } else { "语义眼=OFF" };
        let audit_note = format!(
            "防跑题闭环={} (根主题「{}」命中={} | 提纲覆盖 {}/{} | 矛盾={} | 无依据={} | 嘴={} | {} | 候选={} | 定点修补={} | 耗时={}ms)",
            status,
            clean_theme,
            final_score.0,
            final_score.1,
            tot_b,
            final_score.2,
            final_score.3,
            writer_used,
            nli_tag,
            candidates_run,
            repaired,
            t0.elapsed().as_millis()
        );

        DualMouthEssayTrace {
            theme: clean_theme,
            initial_beats,
            short_mouth_facts,
            gaps_found,
            draft: final_txt,
            writer_used,
            audit_note,
            passed,
            contradictions_after: final_score.2,
            beat_cov: final_score.1,
            beat_total: tot_b,
        }
    }

    pub fn compose_essay_closed_loop(&self, theme: &str, beats: &[String]) -> (String, String) {
        let trace = self.compose_essay_dual_mouth(theme, beats);
        (trace.draft, trace.audit_note)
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
        let mut sol = mh.solve_math_problem(trimmed);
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

        // Symbolic-Bus verbatim entity reconciliation (ZERO hardcoded item names!):
        // If the user's question contains `<digits><classifier><unseen_noun>` (e.g. `4块手工皂`) and
        // Math Hippocampus #2 substituted a corrupted noun right after `<digits><classifier>` (e.g.
        // `4块手枪`/`4块手路`), restore the user's exact verbatim noun on the Symbolic Bus!
        let mut bus_source_nouns: Vec<String> = Vec::new();
        {
            let is_zh = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
            let is_stop_noun_ch = |c: char| {
                matches!(
                    c,
                    '的' | '一' | '共' | '总' | '每' | '去' | '来' | '有' | '是' | '在' | '和' | '与' | '还' | '需' | '要' | '花' | '用' | '元' | '钱'
                )
            };
            let is_unit_ch = |c: char| {
                matches!(
                    c,
                    '块' | '个' | '本' | '支' | '只' | '件' | '套' | '瓶' | '盒' | '袋' | '箱' | '张' | '把' | '双' | '条' | '颗' | '辆' | '台' | '架' | '棵' | '朵' | '份' | '包' | '斤' | '克' | '米'
                )
            };
            let extract_num_unit_nouns = |s: &str| -> Vec<(String, String)> {
                let mut pairs = Vec::new();
                let chars: Vec<char> = s.chars().collect();
                let mut i = 0usize;
                while i < chars.len() {
                    if chars[i].is_ascii_digit() {
                        let start = i;
                        while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                            i += 1;
                        }
                        if i < chars.len() && is_unit_ch(chars[i]) {
                            let num_unit: String = chars[start..=i].iter().collect();
                            let mut j = i + 1;
                            let mut noun = String::new();
                            while j < chars.len()
                                && is_zh(chars[j])
                                && !is_stop_noun_ch(chars[j])
                                && noun.chars().count() < 6
                            {
                                noun.push(chars[j]);
                                j += 1;
                            }
                            if noun.chars().count() >= 2 {
                                pairs.push((num_unit, noun));
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
                pairs
            };
            let src_pairs = extract_num_unit_nouns(trimmed);
            for (num_unit, src_noun) in &src_pairs {
                if !bus_source_nouns.contains(src_noun) {
                    bus_source_nouns.push(src_noun.clone());
                }
                for beat in &mut sol.step_beats {
                    let beat_pairs = extract_num_unit_nouns(beat);
                    for (b_nu, b_noun) in beat_pairs {
                        if b_nu == *num_unit
                            && b_noun != *src_noun
                            && !trimmed.contains(b_noun.as_str())
                        {
                            let bad = format!("{}{}", b_nu, b_noun);
                            let good = format!("{}{}", num_unit, src_noun);
                            *beat = beat.replace(&bad, &good);
                        }
                    }
                }
            }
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
            let warn_reply = sol.final_conclusion.clone();
            let note = format!(
                "数学海马体硬闭环拦截=FAIL ({}次工具调用 | 拒绝输出未验真结论 | 耗时={}ms)",
                sol.tool_calls.len(),
                sol.latency_ms
            );
            return Some(("数学海马体·验算拦截∅", warn_reply, note, Some(sol)));
        }
        if is_err_check_q && sol.verified_check.is_some() {
            let note = format!(
                "数学海马体精确判错闭环 ({}次工具调用 | {} | 耗时={}ms)",
                sol.tool_calls.len(),
                check_tag,
                sol.latency_ms
            );
            return Some(("数学海马体·精确验错", sol.final_conclusion.clone(), note, Some(sol)));
        }

        let mut spoken_opt: Option<(String, String)> = None;
        if h5.realizer.is_some() && sol.step_beats.len() >= 2 {
            // Collect non-glue content entities (>=2 chars) shared by the problem statement and
            // Math Hippocampus's verified step beats so Chinese Hippocampus #1 NEVER substitutes
            // unseen nouns (e.g. `手工皂 -> 手枪/手路`)!
            let q_read = h5.read_sentence(trimmed);
            let mut req_content_ents: Vec<String> = Vec::new();
            for (tok, role) in q_read.tokens.iter().zip(q_read.token_roles.iter()) {
                if *role != WordRoleClass::Glue
                    && tok.chars().count() >= 2
                    && !tok.chars().all(|c| c.is_ascii_digit() || c.is_ascii_punctuation())
                    && faithful_steps.contains(tok.as_str())
                    && !req_content_ents.contains(tok)
                {
                    req_content_ents.push(tok.clone());
                }
            }
            for sn in &bus_source_nouns {
                if faithful_steps.contains(sn.as_str()) && !req_content_ents.contains(sn) {
                    req_content_ents.push(sn.clone());
                }
            }
            let prompt = format!(
                "[提纲成文] 主题:算题步骤 | 提纲:{}",
                sol.step_beats.join(" → ")
            );
            if let Some(draft) = h5.speak_prompt_guarded(&prompt, 150, 1.05, 8) {
                let (num_ok, miss, hallu) =
                    audit_math_numbers_strict(&draft, &sol.critical_numbers, &allowed_ctx);
                let miss_ents: Vec<String> = req_content_ents
                    .iter()
                    .filter(|e| !draft.contains(e.as_str()))
                    .cloned()
                    .collect();
                let ent_ok = miss_ents.is_empty();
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
                if num_ok && ent_ok && op_div_ok && op_pow_ok && !dup_conc && !too_long && !has_drift && !draft.trim().is_empty() {
                    let note = format!(
                        "双海马体闭环=PASS (数学海马体{}次工具调用, {} | 语文海马体v4.6自然转述, 双向数字+实体+算符审计{}/{}保真·0幻觉数 | 数学{}ms)",
                        sol.tool_calls.len(),
                        check_tag,
                        sol.critical_numbers.len(),
                        sol.critical_numbers.len(),
                        sol.latency_ms
                    );
                    spoken_opt = Some((draft, note));
                } else {
                    let reason = if !ent_ok {
                        format!("实体窜改{:?}", miss_ents)
                    } else if !op_div_ok || !op_pow_ok {
                        "算符翻错".to_string()
                    } else if dup_conc || too_long || has_drift {
                        "复读/漂移".to_string()
                    } else {
                        "数字偏差".to_string()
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
        let (tag, reply, note, _) = self.plan_and_speak_unified_with_math(query, out);
        (tag, reply, note)
    }

    pub fn plan_and_speak_unified_with_math(
        &self,
        query: &str,
        out: &UnifiedQaOutcome,
    ) -> (&'static str, String, String, Option<MathSolveOutcome>) {
        let trimmed = query.trim();

        // 1. Direct Proof / Swap / Backward q_gap Recovery always take highest priority!
        match out.kind {
            QaResolutionKind::OrderConflictRejected => {
                let (reply, note) = self.speak_and_verify_debate(trimmed, out);
                return ("换位冲突拦截", reply, note, None);
            }
            QaResolutionKind::LogicMultiHopVerified => {
                let (reply, note) = self.speak_and_verify_debate(trimmed, out);
                return ("8×8逻辑房验真", reply, note, None);
            }
            QaResolutionKind::GapRecoveredFromHippocampus => {
                let (reply, note) = self.speak_and_verify_debate(trimmed, out);
                return ("q_gap反向伏笔回捞", reply, note, None);
            }
            _ => {}
        }

        // 1.5 Dual-Hippocampus Symbolic Bus: route elementary math problems & math concept explanations
        //     to Math Hippocampus #2 (exact Rust math_kernel) -> narrate via FROZEN Chinese Hippocampus #1!
        if self.math_hippo.is_some()
            && out.kind == QaResolutionKind::AbstainedEmpty
            && MathHippocampus512::is_math_query(trimmed)
        {
            if let Some((tag, reply, note, sol)) = self.solve_and_narrate_math_dual_hippo(trimmed) {
                return (tag, reply, note, sol);
            }
        }
        // Also allow explicit math expressions, multi-number quantitative calculation problems
        // (e.g. `已知声音每秒340米，3秒后听到雷声，离我们大约多少米？`), or math concept explanations
        // even when `.hrag` returned a surface encyclopedic hit!
        let num_tok_cnt = extract_numeric_tokens(trimmed).len();
        if self.math_hippo.is_some()
            && (MathHippocampus512::is_math_concept_explanation_query(trimmed)
                || (MathHippocampus512::is_math_query(trimmed)
                    && (num_tok_cnt >= 2
                        || trimmed.contains('=')
                        || trimmed.contains('×')
                        || trimmed.contains('÷')
                        || trimmed.contains('*')
                        || trimmed.contains('+')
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
            if let Some((tag, reply, note, sol)) = self.solve_and_narrate_math_dual_hippo(trimmed) {
                return (tag, reply, note, sol);
            }
        }

        let Some(ref h5) = self.hippo_512 else {
            let (reply, note) = self.speak_and_verify_debate(trimmed, out);
            let tag = if out.kind == QaResolutionKind::AbstainedEmpty {
                "诚实拒答∅"
            } else {
                "海马体向量RAG召回"
            };
            return (tag, reply, note, None);
        };
        if h5.realizer.is_none() {
            let (reply, note) = self.speak_and_verify_debate(trimmed, out);
            let tag = if out.kind == QaResolutionKind::AbstainedEmpty {
                "诚实拒答∅"
            } else {
                "海马体向量RAG召回"
            };
            return (tag, reply, note, None);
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
                        return ("推理层因果谋篇写作", essay, plan_note, None);
                    }
                }
            }
        }

        // 3. Passage-Grounded Reading Comprehension, Summary, & Chronological Auto-Outline Writing
        if out.kind == QaResolutionKind::HippocampusVerbatim {
            if let Some(top_hit) = out.material_hits.first() {
                let mut clauses = h5.same_source_passage_clauses(top_hit.entry_id, 5);
                let mut passage: String = clauses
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
                // Pure set-cover multi-document evidence aggregation (zero hardcoded rules):
                // if a lower-ranked recalled passage covers a ≥2-char query token missing from
                // `top_hit` and has solid relevance, append it so cross-document facts stay visible!
                if out.material_hits.len() >= 2 && !asks_summary && !asks_writing {
                    let q_multi: Vec<String> = self
                        .segment_open_words(trimmed)
                        .into_iter()
                        .filter(|t| {
                            t.chars().count() >= 2
                                && t.chars()
                                    .any(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(&c))
                        })
                        .collect();
                    let mut appended = 0usize;
                    for sec in out.material_hits.iter().skip(1).take(3) {
                        if appended >= 2 || sec.surface_sim < 0.45 {
                            continue;
                        }
                        let st = sec.verbatim_text.trim();
                        if st.is_empty() || passage.contains(st) {
                            continue;
                        }
                        let adds_new = q_multi
                            .iter()
                            .any(|qt| !passage.contains(qt.as_str()) && st.contains(qt.as_str()));
                        let strong_dual = sec.recall_source == MaterialRecallSource::DualConfirmed
                            && sec.surface_sim >= top_hit.surface_sim * 0.92;
                        if adds_new || strong_dual {
                            let s_norm = if st.ends_with('。') || st.ends_with('！') || st.ends_with('？') {
                                st.to_string()
                            } else {
                                format!("{}。", st)
                            };
                            passage.push_str(&s_norm);
                            clauses.push(st.to_string());
                            appended += 1;
                        }
                    }
                }

                if asks_summary && clauses.len() >= 2 {
                    let t0 = std::time::Instant::now();
                    if self.nli_cross.is_some() {
                        if let Some((ans, v, sc, fell_back)) = self.summarize_with_nli_guard(&passage, 96) {
                            let tag = if fell_back { "语义眼兜底" } else { "语义眼PASS" };
                            let note = format!(
                                "推理层归集同源段落({}句) -> 海马体摘要+{} [{} E={:+.2} C={:+.2}] | 耗时={}ms",
                                clauses.len(),
                                tag,
                                v.as_zh(),
                                sc[1],
                                sc[2],
                                t0.elapsed().as_millis()
                            );
                            return ("阅读理解·主旨概括", ans, note, None);
                        }
                    }
                    let prompt = format!("[总结]请用一句话概括下面短文的主旨：{}", passage);
                    if let Some(ans) = h5.speak_prompt_guarded(&prompt, 96, 1.05, 8) {
                        let note = format!(
                            "推理层归集同源段落({}句) -> 海马体主旨概括 | 耗时={}ms",
                            clauses.len(),
                            t0.elapsed().as_millis()
                        );
                        return ("阅读理解·主旨概括", ans, note, None);
                    }
                }

                if asks_writing && clauses.len() >= 2 {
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
                    return ("推理层自动谋篇写作", essay, plan_note, None);
                }

                // Default: Quoted-claim semantic-eye verification, then Reasoning-Layer EvidenceVerdict!
                let t0 = std::time::Instant::now();
                if let Some(claim) = Self::extract_quoted_claim(trimmed) {
                    if let Some((v, sc, reply)) = self.verify_claim_against_passage(&passage, &claim) {
                        let note = format!(
                            "推理层归集同源段落({}句) -> 语义眼直判 [{} N={:+.2} E={:+.2} C={:+.2}] | 耗时={}ms",
                            clauses.len(),
                            v.as_zh(),
                            sc[0],
                            sc[1],
                            sc[2],
                            t0.elapsed().as_millis()
                        );
                        return ("阅读理解·语义眼真伪核验", reply, note, None);
                    }
                }
                let verdict = self.judge_evidence_verdict(&passage, trimmed);
                let (focused_passage, verdict_note) = match verdict {
                    EvidenceVerdict::Abstain { missing_cues, reason } => {
                        let note = format!(
                            "推理层归集同源段落({}句) -> 推理层裁决=Abstain(原因={} | 缺失={:?})",
                            clauses.len(),
                            reason,
                            missing_cues
                        );
                        return (
                            "阅读理解·推理层拒答∅",
                            "当前检索到的证据中没有匹配的目标关系或概念槽位，推理层判定证据不足并直接拒答。".to_string(),
                            note,
                            None,
                        );
                    }
                    EvidenceVerdict::Answer { focused_passage, matched_slots, total_slots } => (
                        focused_passage,
                        format!("裁决=Answer({}/{})", matched_slots, total_slots),
                    ),
                    EvidenceVerdict::NeedBridge { focused_passage, missing_cues } => (
                        focused_passage,
                        format!("裁决=NeedBridge(缺={:?})", missing_cues),
                    ),
                };
                let prompt = format!("[阅读问答] 短文:{} | 问题:{}", focused_passage, trimmed);
                if let Some(ans) = h5.speak_prompt_guarded(&prompt, 130, 1.05, 8) {
                    let norm_s = |s: &str| -> String {
                        s.chars()
                            .filter(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(c))
                            .collect()
                    };
                    let echo_blocked = {
                        let na = norm_s(&ans);
                        let nq = norm_s(trimmed);
                        !na.is_empty() && !nq.is_empty() && na == nq
                    };
                    if echo_blocked {
                        let fallback = if !focused_passage.trim().is_empty() {
                            focused_passage.clone()
                        } else {
                            passage.clone()
                        };
                        let note = format!(
                            "推理层归集同源段落({}句) -> {} -> 拦截复读问句，直出证据句 | 说话={}ms",
                            clauses.len(),
                            verdict_note,
                            t0.elapsed().as_millis()
                        );
                        return ("阅读理解·证据直出", fallback, note, None);
                    }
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
                        "推理层归集同源段落({}句) -> {} -> 海马体阅读摘答 | 说话={}ms",
                        clauses.len(),
                        verdict_note,
                        t0.elapsed().as_millis()
                    );
                    return (tag, ans, note, None);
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
        (tag, reply, note, None)
    }

    /// Clear ephemeral multi-turn conversational working memory (`turns`, `active_entities`,
    /// `active_passage_*`, `last_math_*`) while preserving all memorized Hippocampus facts,
    /// `8×8` logic rooms, and `0-bit` frozen weights!
    pub fn reset_dialogue_context(&mut self) {
        let next_pid = self.dialogue.next_paragraph_id;
        self.dialogue = DialogueContext {
            next_paragraph_id: next_pid,
            ..DialogueContext::default()
        };
    }

    fn empty_diagnostic_outcome(&self, trimmed: &str, kind: QaResolutionKind, answer: String) -> UnifiedQaOutcome {
        UnifiedQaOutcome {
            kind,
            answer,
            material_hits: Vec::new(),
            gap_recovery: None,
            trace: QaDiagnosticTrace {
                tokens: self.segment_open_words(trimmed),
                token_roles: Vec::new(),
                query_fluency_energy: 0.0,
                hippo_hits: 0,
                hippo_top_source: None,
                hippo_top_idf: 0.0,
                hippo_top_surface_sim: 0.0,
                hippo_null_floor: self
                    .hippo_512
                    .as_ref()
                    .map(|h5| h5.surface_null_floor)
                    .unwrap_or_else(|| self.hippo_bert.surface_null_floor()),
                order_conflict_count: 0,
                matched_logic_room: None,
                matched_concepts: Vec::new(),
                logic_violation: None,
                logic_compat_vol: None,
                logic_counterexamples: Vec::new(),
                gap_recovery_score: None,
                latency_us: 0,
            },
        }
    }

    /// Everyday social greeting, thanks, farewell, or honest self-capability inquiry.
    fn try_social_greeting_or_intro(&self, trimmed: &str) -> Option<(&'static str, String, String)> {
        let stripped = trimmed.trim_matches(|c: char| {
            c.is_whitespace() || matches!(c, '！' | '!' | '。' | '？' | '?' | '，' | ',' | '~' | '～')
        });
        let n_chars = stripped.chars().count();
        if n_chars == 0 {
            return None;
        }
        // Self-introduction / capability honesty
        let asks_intro = (n_chars <= 24)
            && (stripped.contains("你是谁")
                || stripped.contains("你叫什么")
                || stripped.contains("介绍一下你自己")
                || stripped.contains("自我介绍")
                || stripped.contains("你能做什么")
                || stripped.contains("你会做什么")
                || stripped.contains("你有什么能力")
                || stripped.contains("你会干什么"));
        if asks_intro {
            let rag_cnt = self
                .hippo_512
                .as_ref()
                .map(|h| h.episodic.len())
                .unwrap_or_else(|| self.hippo_bert.episodic.len());
            let has_math = self.math_hippo.is_some();
            let math_clause = if has_math {
                "、精确小学数学解题与算理讲解"
            } else {
                ""
            };
            let reply = format!(
                "我是寄居蟹（HermitCrab），一个运行在纯 CPU 上的零遗忘对话与推理引擎。你直接告诉我背景故事、个人信息或因果规则，我会当场记住并自动分析逻辑；目前我可以和你做日常问答、阅读理解与总结、8×8 逻辑房正推/逆否/反例答辩{}（当前已挂载 {} 条海马体知识记忆、{} 座逻辑房）。遇到没学过或条件不足的问题，我会诚实拒答，不会胡乱编造。",
                math_clause,
                rag_cnt,
                self.logic_rooms.len()
            );
            return Some(("日常对话·诚实自述", reply, "多轮会话层(基于实时挂载器官如实自述)".to_string()));
        }

        // Pure short greeting / thanks / farewell
        if n_chars <= 14 && !stripped.chars().any(|c| c.is_ascii_digit()) {
            if matches!(
                stripped,
                "你好" | "您好" | "你好呀" | "你好啊" | "嗨" | "哈喽" | "hello" | "hi" | "Hello" | "Hi"
                    | "早上好" | "早安" | "上午好" | "中午好" | "下午好" | "晚上好" | "晚安" | "在吗" | "在不在"
            ) || stripped.starts_with("你好，")
                || stripped.starts_with("你好,")
                || stripped.starts_with("您好，")
            {
                if n_chars <= 14
                    && !stripped.contains("什么")
                    && !stripped.contains("怎么")
                    && !stripped.contains("吗")
                    || stripped == "在吗"
                {
                    let reply = "你好！我是寄居蟹，很高兴和你聊天。你可以直接告诉我任何信息、故事或因果规则，也可以问我常识、阅读理解、逻辑推理或数学题。".to_string();
                    return Some(("日常对话·问候", reply, "多轮会话层(日常礼貌问候)".to_string()));
                }
            }
            if stripped.contains("谢谢") || stripped.contains("多谢") || stripped.contains("感谢") || stripped.contains("辛苦了") {
                return Some((
                    "日常对话·礼貌回应",
                    "不客气！随时可以继续提问，或者告诉我新的资料和想法。".to_string(),
                    "多轮会话层(礼貌回应)".to_string(),
                ));
            }
            if stripped == "再见" || stripped == "拜拜" || stripped == "回见" || stripped == "下次见" {
                return Some((
                    "日常对话·告别",
                    "再见！今天记住的内容都稳妥保存在记忆里，随时欢迎回来继续聊。".to_string(),
                    "多轮会话层(告别)".to_string(),
                ));
            }
        }
        None
    }

    /// Structural classifier for whether a natural user utterance is a **declarative fact, narrative,
    /// or causal rule** that should be seamlessly learned online (ZERO `/learn` slash-command needed).
    fn is_declarative_statement(trimmed: &str) -> bool {
        let n_chars = trimmed.chars().count();
        if n_chars < 6 {
            return false;
        }
        if trimmed.ends_with('？') || trimmed.ends_with('?') {
            return false;
        }
        if trimmed.contains('=') || trimmed.contains('×') || trimmed.contains('÷') {
            return false;
        }
        let non_decl_cues = [
            "吗", "么", "呢", "什么", "哪里", "哪个", "哪些", "哪儿", "谁", "几", "多少",
            "为何", "为什么", "怎么", "怎样", "如何", "是否", "能否", "可否", "能不能",
            "会不会", "是不是", "够不够", "对不对", "对吗", "成立", "说明", "推出", "一定是",
            "必然", "总结", "概括", "主旨", "写一段", "写一篇", "作文", "介绍一下", "讲讲",
            "讲解", "解释", "计算", "解方程", "算一下", "算下", "请帮", "请问", "告诉我",
            "你知道", "帮我",
        ];
        if non_decl_cues.iter().any(|c| trimmed.contains(c)) {
            return false;
        }
        true
    }

    /// Extract the last non-`check` numeric value string from a [`MathSolveOutcome`].
    fn extract_last_math_numeric_value(sol: &MathSolveOutcome) -> Option<String> {
        for tc in sol.tool_calls.iter().rev() {
            if tc.tool != "check" && !tc.value_str.is_empty() {
                // Keep clean numeric / fraction result
                if tc.value_str.chars().any(|c| c.is_ascii_digit()) && !tc.value_str.contains('余') {
                    return Some(tc.value_str.clone());
                }
            }
        }
        sol.critical_numbers.last().cloned()
    }

    /// General structural multi-turn math follow-up handler:
    /// 1. **Chained arithmetic** (`把刚才剩下的钱再乘以4是多少？` / `再加上20呢？`):
    ///    reads exact previous result from `dialogue.last_math_outcome`, executes exact `i128`
    ///    `math_kernel::exec_math_call`, and updates `last_math_outcome` (keeping `base_math_question`).
    /// 2. **What-if parameter slot rewrite** (`那如果改成买 5 块呢？` / `如果每块涨到 40 块，买 4 块够不够？`):
    ///    structurally matches `(role, unit)` slots between the follow-up and `base_math_question`,
    ///    constructs a clean self-contained problem, and lets **Math Hippocampus #2** genuinely solve
    ///    it from scratch via `[CALL:...]` -> Rust `math_kernel`!
    fn try_math_followup(
        &mut self,
        trimmed: &str,
    ) -> Option<(&'static str, String, String, Option<MathSolveOutcome>)> {
        if self.math_hippo.is_none() {
            return None;
        }
        let base_q = self.dialogue.base_math_question.clone()?;
        let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();

        // --- Sub-path A: Chained arithmetic referencing previous answer ---
        let has_prev_ref = compact.contains("刚才")
            || compact.contains("刚刚")
            || compact.contains("上面")
            || compact.contains("那个")
            || compact.contains("剩下")
            || compact.contains("结果")
            || compact.contains("答案")
            || compact.starts_with("再")
            || compact.starts_with("那再")
            || compact.starts_with("接着");
        let chained_op: Option<(&str, &str, &str)> = if compact.contains("乘以") {
            Some(("乘以", "*", "×"))
        } else if compact.contains("乘") && !compact.contains("乘法") {
            Some(("乘", "*", "×"))
        } else if compact.contains('×') {
            Some(("×", "*", "×"))
        } else if compact.contains("除以") {
            Some(("除以", "/", "÷"))
        } else if compact.contains('÷') {
            Some(("÷", "/", "÷"))
        } else if compact.contains("加上") {
            Some(("加上", "+", "+"))
        } else if compact.contains("减去") {
            Some(("减去", "-", "-"))
        } else {
            None
        };

        if has_prev_ref {
            if let (Some((kw, k_op, disp_op)), Some(prev_sol)) =
                (chained_op, self.dialogue.last_math_outcome.as_ref())
            {
                if let Some(prev_val) = Self::extract_last_math_numeric_value(prev_sol) {
                    if let Some(pos) = compact.find(kw) {
                        let after = &compact[pos + kw.len()..];
                        // Parse first numeric token right after the operator
                        let rhs: String = after
                            .chars()
                            .skip_while(|c| !c.is_ascii_digit())
                            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '/')
                            .collect();
                        if !rhs.is_empty() {
                            let t0 = std::time::Instant::now();
                            let expr = format!("calc({}{}{})", prev_val, k_op, rhs);
                            if let Ok(res) = exec_math_call(&expr) {
                                let chk = exec_math_call(&format!(
                                    "check({}{}{}=={})",
                                    prev_val, k_op, rhs, res.value_str
                                ))
                                .ok()
                                .and_then(|c| c.passed_check);
                                let reply = format!(
                                    "承接上一轮算出的结果 {}，再做运算：{}{}{}={}。最终结论：{}。",
                                    prev_val, prev_val, disp_op, rhs, res.value_str, res.value_str
                                );
                                let sol = MathSolveOutcome {
                                    question: trimmed.to_string(),
                                    raw_trace: format!("[CALL:{}][RET:{}]", expr, res.value_str),
                                    tool_calls: vec![res.clone()],
                                    step_beats: vec![
                                        format!("承接上一轮结果{}，计算{}{}{}={}", prev_val, prev_val, disp_op, rhs, res.value_str),
                                        format!("最终结论：{}", res.value_str),
                                    ],
                                    verified_check: chk,
                                    missing_condition: false,
                                    final_conclusion: format!("最终结论：{}", res.value_str),
                                    critical_numbers: vec![prev_val, rhs, res.value_str],
                                    latency_ms: t0.elapsed().as_millis(),
                                };
                                let note = format!(
                                    "多轮数学追问·承接连算 (math_kernel精确执行={} | 验算={:?} | {}ms)",
                                    expr, chk, sol.latency_ms
                                );
                                return Some(("多轮数学·承接连算", reply, note, Some(sol)));
                            }
                        }
                    }
                }
            }
        }

        // --- Sub-path B: What-if parameter slot substitution on `base_math_question` ---
        let is_what_if = (compact.contains("如果")
            || compact.contains("要是")
            || compact.contains("改成")
            || compact.contains("换成")
            || compact.contains("改为")
            || compact.contains("涨到")
            || compact.contains("降到")
            || compact.contains("变成")
            || compact.starts_with("那买")
            || compact.starts_with("那如果")
            || compact.starts_with("那要是"))
            && compact.chars().any(|c| c.is_ascii_digit())
            && compact.chars().count() < base_q.chars().count() + 6;
        if !is_what_if {
            return None;
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum SlotRole {
            UnitPrice,
            Quantity,
            Budget,
            Generic,
        }
        #[derive(Clone, Debug)]
        struct NumSlot {
            byte_start: usize,
            byte_end: usize,
            num: String,
            unit: Option<char>,
            role: SlotRole,
        }

        let scan_slots = |s: &str| -> Vec<NumSlot> {
            let mut out = Vec::new();
            let bytes = s.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if bytes[i].is_ascii_digit() {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                        i += 1;
                    }
                    let end = i;
                    let num = s[start..end].to_string();
                    let unit = s[end..].chars().next().filter(|c| !c.is_ascii_punctuation() && !"，。！？；：、".contains(*c));
                    // Look at up to 5 Chinese/ASCII chars immediately before `start`
                    let prefix: String = s[..start]
                        .chars()
                        .rev()
                        .take(5)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    let role = if prefix.contains('每')
                        || prefix.contains("单价")
                        || prefix.contains("涨到")
                        || prefix.contains("降到")
                        || prefix.contains("售价")
                        || prefix.contains("定价")
                    {
                        SlotRole::UnitPrice
                    } else if prefix.contains("带了")
                        || prefix.contains("共有")
                        || prefix.contains("原有")
                        || prefix.contains("一共带")
                        || prefix.contains("给了")
                        || prefix.contains("预算")
                    {
                        SlotRole::Budget
                    } else if prefix.contains('买')
                        || prefix.contains("购")
                        || prefix.contains("要")
                        || prefix.contains("拿")
                        || prefix.contains("分给")
                    {
                        SlotRole::Quantity
                    } else {
                        SlotRole::Generic
                    };
                    out.push(NumSlot {
                        byte_start: start,
                        byte_end: end,
                        num,
                        unit,
                        role,
                    });
                } else {
                    let ch = s[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                }
            }
            out
        };

        let base_slots = scan_slots(&base_q);
        let upd_slots = scan_slots(&compact);
        if base_slots.is_empty() || upd_slots.is_empty() {
            return None;
        }

        // Map each update slot to a target slot index in `base_slots`
        let mut replacements: Vec<(usize, String)> = Vec::new();
        for u in &upd_slots {
            let target_idx = if u.role != SlotRole::Generic {
                base_slots.iter().position(|b| b.role == u.role)
            } else {
                None
            }
            .or_else(|| {
                u.unit.and_then(|uc| {
                    // Colloquial `块` for money when `UnitPrice` or matching `元`
                    base_slots.iter().position(|b| {
                        b.unit == Some(uc) && !replacements.iter().any(|(idx, _)| *idx == 0 && b.role == SlotRole::Budget && uc == '块')
                    })
                })
            });
            if let Some(ti) = target_idx {
                if let Some(existing) = replacements.iter_mut().find(|(idx, _)| *idx == ti) {
                    existing.1 = u.num.clone();
                } else {
                    replacements.push((ti, u.num.clone()));
                }
            }
        }
        if replacements.is_empty() {
            return None;
        }

        // Apply byte-range replacements from right to left so offsets stay exact!
        replacements.sort_by(|a, b| b.0.cmp(&a.0));
        let mut rewritten = base_q.clone();
        for (ti, new_num) in replacements {
            let sl = &base_slots[ti];
            rewritten.replace_range(sl.byte_start..sl.byte_end, &new_num);
        }

        // Optional trailing question-intent override (`够不够？` / `一共要花多少元？` / `还剩多少元？`)
        let new_ask = if compact.contains("够不够") || compact.contains("够吗") || compact.contains("够买") {
            Some("够不够？")
        } else if compact.contains("一共花了") || compact.contains("一共要花") || compact.contains("总价") {
            Some("一共要花多少元？")
        } else if compact.contains("还剩") || compact.contains("找回") {
            Some("还剩多少元？")
        } else {
            None
        };
        if let Some(ask_tail) = new_ask {
            if let Some(last_comma) = rewritten.rfind('，') {
                rewritten.truncate(last_comma + '，'.len_utf8());
                rewritten.push_str(ask_tail);
            }
        }

        // Hand the cleanly rewritten self-contained problem to Math Hippocampus #2 for genuine solving!
        let (tag, reply, note, sol) = self.solve_and_narrate_math_dual_hippo(&rewritten)?;
        let full_note = format!("多轮数学改参重算(改写=「{}」) | {}", rewritten, note);
        Some((tag, reply, full_note, sol))
    }

    /// Active-passage multi-turn summary & anaphora (`他/她/它/刚才/我`) resolution grounded
    /// strictly against the active memorized passage via frozen `v4.6` Reading Comprehension.
    fn try_active_passage_followup(
        &self,
        trimmed: &str,
        out: &UnifiedQaOutcome,
    ) -> Option<(&'static str, String, String)> {
        let h5 = self.hippo_512.as_ref()?;
        h5.realizer.as_ref()?;
        let active_eid = self.dialogue.active_passage_entry_id?;
        let clauses = h5.same_source_passage_clauses(active_eid, 6);
        if clauses.is_empty() {
            return None;
        }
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

        // 1. Explicit summary / retelling of the active passage ("用一句话总结刚才那段事")
        let refs_recent_passage = trimmed.contains("刚才")
            || trimmed.contains("刚刚")
            || trimmed.contains("上面")
            || trimmed.contains("这段")
            || trimmed.contains("那段")
            || trimmed.contains("那件事")
            || trimmed.contains("这件事")
            || trimmed.contains("这个故事");
        let asks_summary = trimmed.contains("总结")
            || trimmed.contains("概括")
            || trimmed.contains("主旨")
            || trimmed.contains("主要讲");
        if refs_recent_passage && asks_summary {
            let t0 = std::time::Instant::now();
            // Extract top recurring >=2-char non-glue entities in `passage` for closed-loop self-check
            let mut ent_counts: rustc_hash::FxHashMap<String, usize> = rustc_hash::FxHashMap::default();
            for cl in &clauses {
                let rd = h5.read_sentence(cl);
                let mut seen_in_cl = rustc_hash::FxHashSet::default();
                for (tok, role) in rd.tokens.iter().zip(rd.token_roles.iter()) {
                    if *role != WordRoleClass::Glue
                        && tok.chars().count() >= 2
                        && !tok.chars().all(|c| "，。！？；：、“”‘’（）《》、".contains(c))
                        && seen_in_cl.insert(tok.clone())
                    {
                        *ent_counts.entry(tok.clone()).or_insert(0) += 1;
                    }
                }
            }
            let mut top_ents: Vec<(String, usize)> = ent_counts
                .into_iter()
                .filter(|(_, cnt)| *cnt >= 2)
                .collect();
            top_ents.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.len().cmp(&a.0.len())));
            top_ents.truncate(2);

            let prompt = format!("[总结]请用一句话概括下面短文的主旨：{}", passage);
            if let Some(ans1) = h5.speak_prompt_guarded(&prompt, 110, 1.05, 8) {
                let missing_core = top_ents
                    .iter()
                    .any(|(e, _)| !ans1.contains(e.as_str()));
                if !missing_core {
                    let note = format!(
                        "多轮活跃段落承接({}句) -> 海马体主旨概括(核心实体回检PASS) | 耗时={}ms",
                        clauses.len(),
                        t0.elapsed().as_millis()
                    );
                    return Some(("多轮对话·活跃段落总结", ans1, note));
                }
                // Closed-loop retry: strip short leading adverbial prefix before first `，` when
                // the main clause after `，` holds the recurring protagonist/subject!
                let stripped_passage: String = clauses
                    .iter()
                    .map(|c| {
                        let t = c.trim();
                        let cleaned = if let Some((pref, rest)) = t.split_once('，') {
                            let pref_chars = pref.chars().count();
                            let pref_has_ent = top_ents.iter().any(|(e, _)| pref.contains(e.as_str()));
                            let rest_has_ent = top_ents.iter().any(|(e, _)| rest.contains(e.as_str()));
                            if pref_chars <= 8 && !pref_has_ent && rest_has_ent {
                                rest.trim()
                            } else {
                                t
                            }
                        } else {
                            t
                        };
                        if cleaned.ends_with('。') || cleaned.ends_with('！') || cleaned.ends_with('？') {
                            cleaned.to_string()
                        } else {
                            format!("{}。", cleaned)
                        }
                    })
                    .collect();
                let prompt2 = format!("[总结]请用一句话概括下面短文的主旨：{}", stripped_passage);
                let final_ans = h5
                    .speak_prompt_guarded(&prompt2, 128, 1.05, 8)
                    .filter(|a2| top_ents.iter().all(|(e, _)| a2.contains(e.as_str())))
                    .unwrap_or(ans1);
                let note = format!(
                    "多轮活跃段落承接({}句) -> 海马体主旨概括(去状语闭环重检PASS) | 耗时={}ms",
                    clauses.len(),
                    t0.elapsed().as_millis()
                );
                return Some(("多轮对话·活跃段落总结", final_ans, note));
            }
        }

        // 2. Unresolved anaphora / 1st-person self-reference grounded on active passage
        let has_3p_anaphora = trimmed.contains('他')
            || trimmed.contains('她')
            || trimmed.contains('它')
            || trimmed.contains("这只")
            || trimmed.contains("那只")
            || trimmed.contains("这位")
            || trimmed.contains("那位")
            || trimmed.contains("后来")
            || refs_recent_passage;
        let has_1p_user_ref = (trimmed.contains('我') || trimmed.contains("我家"))
            && (passage.contains('我') || passage.contains("我家"));

        if !has_3p_anaphora && !has_1p_user_ref {
            return None;
        }
        // Do NOT hijack if `out` ALREADY directly matched the active passage or a strong Logic Room/Swap!
        if matches!(
            out.kind,
            QaResolutionKind::OrderConflictRejected
                | QaResolutionKind::LogicMultiHopVerified
                | QaResolutionKind::GapRecoveredFromHippocampus
        ) {
            return None;
        }
        // If `out` already hit a different high-IDF unrelated topic (e.g. user said "我听说闪电和雷声..."),
        // only override when `out` abstained OR its top hit is weak/different from the active passage.
        let already_active = out
            .material_hits
            .first()
            .map(|h| h5.source_of_entry(h.entry_id) == h5.source_of_entry(active_eid))
            .unwrap_or(false);
        if already_active {
            return None;
        }
        let external_strong = out
            .material_hits
            .first()
            .map(|h| h.verbatim_idf >= 0.85 && h.surface_sim >= 0.82)
            .unwrap_or(false);
        if external_strong && !has_3p_anaphora {
            return None;
        }

        let t0 = std::time::Instant::now();
        let verdict = self.judge_evidence_verdict(&passage, trimmed);
        let (focused_passage, verdict_note) = match verdict {
            EvidenceVerdict::Abstain { missing_cues, reason } => {
                // Only abstain directly if this wasn't a pure anaphora follow-up
                if !has_3p_anaphora && !has_1p_user_ref {
                    let note = format!(
                        "多轮指代消解 -> 推理层裁决=Abstain(原因={} | 缺失={:?})",
                        reason, missing_cues
                    );
                    return Some((
                        "多轮对话·推理层拒答∅",
                        "当前活跃段落中没有匹配的目标关系或概念槽位，推理层直接拒答。".to_string(),
                        note,
                    ));
                }
                (
                    passage.clone(),
                    "裁决=Answer(指代保留全文)".to_string(),
                )
            }
            EvidenceVerdict::Answer { focused_passage, matched_slots, total_slots } => (
                focused_passage,
                format!("裁决=Answer({}/{})", matched_slots, total_slots),
            ),
            EvidenceVerdict::NeedBridge { focused_passage, missing_cues } => (
                focused_passage,
                format!("裁决=NeedBridge(缺={:?})", missing_cues),
            ),
        };
        let prompt = format!("[阅读问答] 短文:{} | 问题:{}", focused_passage, trimmed);
        if let Some(ans) = h5.speak_prompt_guarded(&prompt, 130, 1.05, 8) {
            let is_abstain = ans.contains("没有提到")
                || ans.contains("未提及")
                || ans.contains("没有说明")
                || ans.contains("无法从原文")
                || ans.contains("诚实拒答");
            let tag = if is_abstain {
                "多轮对话·同实体硬拒答∅"
            } else {
                "多轮对话·指代承接摘答"
            };
            let note = format!(
                "多轮指代消解 -> 锚定活跃段落({}句) -> {} -> 海马体阅读摘答 | 说话={}ms",
                clauses.len(),
                verdict_note,
                t0.elapsed().as_millis()
            );
            return Some((tag, ans, note));
        }
        None
    }

    fn record_dialogue_turn(&mut self, user_text: &str, reply: &str, tag: &str) {
        self.dialogue.turns.push(DialogueTurn {
            user_text: user_text.to_string(),
            assistant_reply: reply.to_string(),
            tag: tag.to_string(),
        });
        if self.dialogue.turns.len() > 12 {
            let excess = self.dialogue.turns.len() - 12;
            self.dialogue.turns.drain(0..excess);
        }
    }

    /// **Full Multi-Turn Everyday Conversation Entrypoint (`converse_turn`)**:
    /// Unifies social greetings, automatic zero-slash-command online declarative learning
    /// (memorization + causal `8×8` logic room growth, guarded by swap-conflict defense),
    /// multi-turn math follow-ups (chained arithmetic + structural what-if parameter rewrites),
    /// multi-turn active-passage anaphora & summarization, commonsense `.hrag` QA, and formal
    /// `8×8` logic debate — strictly preserving `0-bit` frozen weights across every organ!
    pub fn converse_turn(&mut self, raw_input: &str) -> (&'static str, String, String, UnifiedQaOutcome) {
        let trimmed = raw_input.trim();
        if trimmed.is_empty() {
            let out = self.empty_diagnostic_outcome("", QaResolutionKind::AbstainedEmpty, String::new());
            return ("提示", "请直接输入你想聊的内容或问题。".to_string(), "空输入".to_string(), out);
        }

        // Stage 0: Social greetings, politeness, and honest capability self-introduction
        if let Some((tag, reply, note)) = self.try_social_greeting_or_intro(trimmed) {
            self.record_dialogue_turn(trimmed, &reply, tag);
            let out = self.empty_diagnostic_outcome(trimmed, QaResolutionKind::HippocampusVerbatim, reply.clone());
            return (tag, reply, note, out);
        }

        // Stage 1: Multi-turn interactive math follow-ups (chained ops & what-if parameter edits)
        if let Some((tag, reply, note, sol_opt)) = self.try_math_followup(trimmed) {
            if let Some(sol) = sol_opt {
                self.dialogue.last_math_question = Some(trimmed.to_string());
                self.dialogue.last_math_outcome = Some(sol);
            }
            self.record_dialogue_turn(trimmed, &reply, tag);
            let out = self.empty_diagnostic_outcome(trimmed, QaResolutionKind::HippocampusVerbatim, reply.clone());
            return (tag, reply, note, out);
        }

        // Stage 2: Automatic online declarative intake (NO `/learn` needed!) with Swap-Defense first!
        if Self::is_declarative_statement(trimmed) {
            let pre_out = self.answer_question(trimmed, 5);
            if pre_out.kind == QaResolutionKind::OrderConflictRejected {
                let (tag, reply, note) = self.plan_and_speak_unified(trimmed, &pre_out);
                self.record_dialogue_turn(trimmed, &reply, tag);
                return (tag, reply, note, pre_out);
            }
            if pre_out.kind == QaResolutionKind::LogicMultiHopVerified && pre_out.answer.starts_with("矛盾") {
                let (tag, reply, note) = self.plan_and_speak_unified(trimmed, &pre_out);
                self.record_dialogue_turn(trimmed, &reply, tag);
                return (tag, reply, note, pre_out);
            }

            let pid = self.dialogue.next_paragraph_id;
            self.dialogue.next_paragraph_id += 1;
            let rep = self.learn_paragraph(pid, trimmed, None);
            if let Some(ref h5) = self.hippo_512 {
                if h5.episodic.len() > 0 {
                    self.dialogue.active_passage_entry_id = Some(h5.episodic.len() - 1);
                }
                let rd = h5.read_sentence(trimmed);
                let mut ents: Vec<String> = rd
                    .tokens
                    .into_iter()
                    .zip(rd.token_roles.into_iter())
                    .filter(|(t, r)| *r != WordRoleClass::Glue && t.chars().count() >= 2)
                    .map(|(t, _)| t)
                    .collect();
                ents.truncate(12);
                self.dialogue.active_entities = ents;
            }
            self.dialogue.active_passage_text = Some(trimmed.to_string());

            let (tag, reply, note) = if let Some((ref rname, ref concepts)) = rep.created_logic_room {
                (
                    "在线自动学习·记忆+建逻辑房",
                    format!(
                        "好的，我记住了这段因果规则，并已自动构建 0-bit 冻结的 8×8 逻辑房「{}」（抽取 {} 条因果边，涵盖概念：{}）。你可以直接问我正推、逆否或反例检验问题。",
                        rname,
                        rep.extracted_causal_edges.len(),
                        concepts.join("、")
                    ),
                    format!(
                        "对话自动录入(段落#{} | 切出={}句 | 因果边={}条 | 新建逻辑房={})",
                        rep.paragraph_id,
                        rep.clauses_seen,
                        rep.extracted_causal_edges.len(),
                        rname
                    ),
                )
            } else {
                (
                    "在线自动学习·零遗忘记忆",
                    format!(
                        "好的，我记住了（已零遗忘存入段落#{}，共 {} 个信息片段）。你可以直接针对刚才的内容向我提问或让我总结。",
                        rep.paragraph_id, rep.clauses_seen
                    ),
                    format!(
                        "对话自动录入(段落#{} | 切出={}句 | 新记={}句 | 去重={}句)",
                        rep.paragraph_id,
                        rep.clauses_seen,
                        rep.new_clauses_memorized,
                        rep.duplicate_clauses_skipped
                    ),
                )
            };
            self.record_dialogue_turn(trimmed, &reply, tag);
            let out = self.empty_diagnostic_outcome(trimmed, QaResolutionKind::HippocampusVerbatim, reply.clone());
            return (tag, reply, note, out);
        }

        // Stage 3: Standard QA probe + Active-Passage Anaphora/Summary Resolution + Unified Pipeline
        let out = self.answer_question(trimmed, 5);
        if let Some((tag, reply, note)) = self.try_active_passage_followup(trimmed, &out) {
            self.record_dialogue_turn(trimmed, &reply, tag);
            return (tag, reply, note, out);
        }

        let (tag, reply, note, math_sol) = self.plan_and_speak_unified_with_math(trimmed, &out);
        if let Some(sol) = math_sol {
            self.dialogue.base_math_question = Some(trimmed.to_string());
            self.dialogue.last_math_question = Some(trimmed.to_string());
            self.dialogue.last_math_outcome = Some(sol);
        } else if out.kind == QaResolutionKind::HippocampusVerbatim {
            if let Some(top_hit) = out.material_hits.first() {
                if let Some(src) = self.rag_source_of(top_hit.entry_id) {
                    if src.starts_with("段落#") {
                        self.dialogue.active_passage_entry_id = Some(top_hit.entry_id);
                    }
                }
            }
        }
        self.record_dialogue_turn(trimmed, &reply, tag);
        (tag, reply, note, out)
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
            // Feed intact full sentences (preserving comma-joined conditionals like `如果A，就会B。`)
            // AND comma-split sub-clauses (preserving discourse-prefixed rules like `此外，C也会导致B。`)
            // to `UnsupervisedCausalExtractor`, merging unique accepted edges cleanly!
            let full_refs: Vec<&str> = if !full_sentences.is_empty() {
                full_sentences.iter().map(|s| s.as_str()).collect()
            } else {
                clean_clauses.iter().map(|s| s.as_str()).collect()
            };
            let (_cands, reps) =
                extractor.extract_edges_from_raw_sentences(&full_refs, |t| self.segment_open_words(t));
            for rep in reps {
                if rep.accepted {
                    let pair = (rep.src, rep.dst);
                    if !extracted_causal_edges.contains(&pair) {
                        extracted_causal_edges.push(pair);
                    }
                }
            }
            if clean_clauses.len() > full_sentences.len() {
                let clause_refs: Vec<&str> = clean_clauses.iter().map(|s| s.as_str()).collect();
                let (_c2, reps2) = extractor
                    .extract_edges_from_raw_sentences(&clause_refs, |t| self.segment_open_words(t));
                for rep in reps2 {
                    if rep.accepted {
                        let pair = (rep.src, rep.dst);
                        if !extracted_causal_edges.contains(&pair) {
                            extracted_causal_edges.push(pair);
                        }
                    }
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
            let overall_neg = if mask_set.len() == 1 {
                let cp = mask_set[0];
                if cp >= toks.len() {
                    return true;
                }
                let feats =
                    SparsePolarityGate::extract_features(&word_pol, &char_pol, pb, &toks, Some(cp));
                self.polarity_gate.negation_energy(&feats).2 >= 0.08
            } else {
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
                self.polarity_gate.negation_energy(&feats).2 >= 0.08
            };
            if !overall_neg {
                return true;
            }
            // Algebraic negation parity (`M_neg · M_neg = I`) via in-distribution whole-token
            // `[mod_tok, concept]` probe on the frozen `SparsePolarityGate` (ZERO hardcoded
            // interrogative or negation word lists!). Uses `e_tok` (index 0) instead of raw
            // char-substring `e_chr` so interrogative compounds are not hijacked by a shared char.
            let mut parity: i32 = 1;
            let mut fired = 0usize;
            for (ti, tok) in toks.iter().enumerate() {
                if mask_set.contains(&ti) {
                    continue;
                }
                let pair = vec![tok.clone(), concept.to_string()];
                let f1 = SparsePolarityGate::extract_features(&word_pol, &char_pol, pb, &pair, Some(1));
                if self.polarity_gate.negation_energy(&f1).0 >= 0.14 {
                    parity = -parity;
                    fired += 1;
                }
            }
            if fired >= 2 {
                parity > 0
            } else {
                false
            }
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

            let lbl = |c: &str, p: bool| {
                if p {
                    c.to_string()
                } else {
                    format!("¬{}", c)
                }
            };

            // 2B-Multi: Conjunction / Contrastive Multi-Concept Verification (`N >= 3`, e.g.
            // `不是温度升高，而是雾气聚集引发了空气湿润吗？` -> `¬A ∧ D ⇒ C` & joint compatibility!)
            if polar_matched.len() >= 3 {
                let mut projs = Vec::with_capacity(polar_matched.len());
                for (cname, is_pos) in &polar_matched {
                    if let Some(raw_p) = room.proj(cname) {
                        projs.push(if *is_pos { raw_p } else { negate_proj(&raw_p) });
                    }
                }
                if projs.len() == polar_matched.len() {
                    let mut prem = projs[0];
                    let mut prem_compat = 1.0f64;
                    for p in &projs[1..projs.len() - 1] {
                        prem_compat = prem_compat.min(compatible_volume(&prem, p));
                        prem = intersect_proj(&prem, p);
                    }
                    let conc = projs[projs.len() - 1];
                    let joint_compat = prem_compat.min(compatible_volume(&prem, &conc));
                    let viol = implies_violation(&prem, &conc);
                    trace.logic_violation = Some(viol);
                    trace.logic_compat_vol = Some(joint_compat);
                    let prem_lbl: Vec<String> = polar_matched[..polar_matched.len() - 1]
                        .iter()
                        .map(|(c, p)| lbl(c, *p))
                        .collect();
                    let (ref last_c, last_p) = polar_matched[polar_matched.len() - 1];
                    let verdict = if joint_compat < 0.08 {
                        format!(
                            "矛盾：{} 与 {} 不可共存（逻辑房「{}」，compat={:.4}）",
                            prem_lbl.join(" ∧ "),
                            lbl(last_c, last_p),
                            rname,
                            joint_compat
                        )
                    } else if viol < 0.08 {
                        format!(
                            "成立（联合相容且推演通过）：{} ⇒ {}（逻辑房「{}」，viol={:.4}, compat={:.4}）",
                            prem_lbl.join(" ∧ "),
                            lbl(last_c, last_p),
                            rname,
                            viol,
                            joint_compat
                        )
                    } else {
                        format!(
                            "相容但无必然蕴含：{} 与 {} 可共存（逻辑房「{}」，viol={:.4}, compat={:.4}）",
                            prem_lbl.join(" ∧ "),
                            lbl(last_c, last_p),
                            rname,
                            viol,
                            joint_compat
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

            // 2B. Direct 2-concept Projector Logic Room verification (`Π_a -> Π_b`):
            //     direction is inferred strictly by learned entity-agnostic `QDirHead` (when loaded)
            //     or fallback learned bidirectional `BridgeQK64` geometry — ZERO hardcoded cue words!
            let (ref c_first, p_first) = polar_matched[0];
            let (ref c_last, p_last) = polar_matched[polar_matched.len() - 1];
            let flip_dir = if p_first && p_last && !self.bridge_pool.frozen_shells.is_empty() {
                if let Some(ref qh) = self.qdir_head {
                    qh.should_flip(
                        &self.converter,
                        &self.char_converter,
                        &self.bridge_pool.frozen_shells[0],
                        trimmed,
                        c_first,
                        c_last,
                        |t| self.segment_open_words(t),
                    )
                    .0
                } else {
                    let ext = UnsupervisedCausalExtractor {
                        word_conv_role: &self.converter,
                        char_conv: &self.char_converter,
                        bridge_role: &self.bridge_pool.frozen_shells[0],
                        mu_sem: self.role_shell_mu[0],
                        r_imp_proto: self.r_imp_proto,
                        r_bg_proto: self.r_bg_proto,
                    };
                    let (_, s_imp_ba, _, _, asym_ab, asym_ba) =
                        ext.score_directional_pair(trimmed, c_first, c_last, &mut |t| {
                            self.segment_open_words(t)
                        });
                    asym_ba > asym_ab && s_imp_ba > 0.15 && asym_ba > 0.15
                }
            } else {
                false
            };
            let ((ca, pa), (cb, pb)) = if flip_dir {
                ((c_last.clone(), p_last), (c_first.clone(), p_first))
            } else {
                ((c_first.clone(), p_first), (c_last.clone(), p_last))
            };
            if flip_dir {
                trace.matched_concepts = vec![(ca.clone(), pa), (cb.clone(), pb)];
            }

            if let (Some(raw_a), Some(raw_b)) = (room.proj(&ca), room.proj(&cb)) {

                let pi_a = if pa { raw_a } else { negate_proj(&raw_a) };
                let pi_b = if pb { raw_b } else { negate_proj(&raw_b) };
                let viol = implies_violation(&pi_a, &pi_b);
                let compat = compatible_volume(&pi_a, &pi_b);
                trace.logic_violation = Some(viol);
                trace.logic_compat_vol = Some(compat);
                let ces: Vec<String> = if pa && pb && viol >= 0.08 {
                    room.find_counterexamples(&ca, &cb)
                        .into_iter()
                        .map(|(name, _)| name)
                        .collect()
                } else if !pa && !pb && viol >= 0.08 {
                    // Exact orthogonal-complement duality for Denying the Antecedent (`¬A ⇏ ¬B`):
                    // `(I - Π_A) \ (I - Π_B) = Π_B \ Π_A` -> alternative causes of `B` outside `A`!
                    room.find_counterexamples(&cb, &ca)
                        .into_iter()
                        .map(|(name, _)| name)
                        .collect()
                } else {
                    Vec::new()
                };
                trace.logic_counterexamples = ces.clone();

                let same_comp = room.in_same_component(&ca, &cb);
                let verdict = if viol < 0.08 {
                    format!(
                        "成立：{} ⇒ {}（逻辑房「{}」，viol={:.4}）",
                        lbl(&ca, pa),
                        lbl(&cb, pb),
                        rname,
                        viol
                    )
                } else if !same_comp {
                    format!(
                        "无因果关联（独立支路）：{} 与 {} 互不连通，无推导关系（逻辑房「{}」，viol={:.4}）",
                        lbl(&ca, pa),
                        lbl(&cb, pb),
                        rname,
                        viol
                    )
                } else if compat < 0.08 {
                    format!(
                        "矛盾：{} 与 {} 不可共存（逻辑房「{}」，compat={:.4}）",
                        lbl(&ca, pa),
                        lbl(&cb, pb),
                        rname,
                        compat
                    )
                } else if !ces.is_empty() {
                    format!(
                        "不必然成立：{} ⇏ {}（viol={:.4}，矩阵反例：{}）",
                        lbl(&ca, pa),
                        lbl(&cb, pb),
                        viol,
                        ces.join("、")
                    )
                } else {
                    format!(
                        "相容但无必然蕴含：{} 与 {}（viol={:.4}, compat={:.4}）",
                        lbl(&ca, pa),
                        lbl(&cb, pb),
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
        let nli_frozen = usize::from(self.nli_cross.is_some());
        let nli_ok = usize::from(
            self.nli_cross
                .as_ref()
                .map(|n| n.verify_frozen_0bit())
                .unwrap_or(false),
        );
        (
            conv_ok
                && hb_surf_ok == hb_surf_frozen
                && h5_ok == h5_frozen
                && mh_ok == mh_frozen
                && nli_ok == nli_frozen
                && relay_ok == relay_frozen
                && blocks_ok == blocks_frozen
                && shells_ok == shells_frozen
                && rooms_ok == rooms_frozen,
            blocks_ok + shells_ok + rooms_ok + relay_ok + hb_surf_ok + h5_ok + mh_ok + nli_ok,
            blocks_frozen + shells_frozen + rooms_frozen + relay_frozen + hb_surf_frozen + h5_frozen + mh_frozen + nli_frozen,
        )
    }
}
