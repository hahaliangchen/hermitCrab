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

pub mod causal_engine;
pub mod converter;
pub mod hippocampus;
pub mod inner_algebra;
pub mod math64;
pub mod outer_blocks;

pub use causal_engine::{DualTrackNarrativeTracker, TwoLayerCausalEngine};
pub use converter::WholeSentenceConverter;
pub use hippocampus::{EpisodicClause, Hippocampus, IngestOutcome, TimelineFact};
pub use inner_algebra::{InnerAlgebra8, InverseFamily, Spotlight64};
pub use math64::{Mat8, Rng64, Vec64, D, S};
pub use outer_blocks::{EventCompressor64, MultiCauseJudge64, OuterBlockPool, StreamIngestReport};

/// Unified top-level HermitCrab V2 system container bundling the Base Hippocampus,
/// Entry Whole-Sentence Converter, Outer `64×64` Frozen Specialist Pool, and Inner `8×8` Algebra.
pub struct HermitCrabV2 {
    pub hippo: Hippocampus,
    pub converter: WholeSentenceConverter,
    pub outer_pool: OuterBlockPool,
    pub inner_algebra: InnerAlgebra8,
    pub spotlight: Spotlight64,
}

impl HermitCrabV2 {
    pub fn new(rel_names: &[&str], self_name: &str, seed: u64) -> Self {
        Self {
            hippo: Hippocampus::new(),
            converter: WholeSentenceConverter::new(seed),
            outer_pool: OuterBlockPool::new(0.22, 0.95, 0.25, seed + 1000),
            inner_algebra: InnerAlgebra8::new(rel_names, self_name, seed + 2000),
            spotlight: Spotlight64::new(),
        }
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

    /// Audit all `0-bit` freeze invariants across the converter and outer specialist block pool.
    pub fn audit_0bit_integrity(&self) -> (bool, usize, usize) {
        let conv_ok = !self.converter.is_frozen() || self.converter.verify_frozen_0bit();
        let (blocks_ok, blocks_frozen) = self.outer_pool.verify_all_frozen_0bit();
        (conv_ok && blocks_ok == blocks_frozen, blocks_ok, blocks_frozen)
    }
}
