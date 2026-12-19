//! Isolated Research Prototype: Hippocampus (Exact Memory + Fork Enumerator + Self-Tokenizer)
//! + Pure-Vector 64x64 Reasoning Core (Two-Layer ReLU² + Bidirectional O(n) Sentence Field
//! + Unsupervised 64D Relation Words + Layer-2 Feedback Index).
//!
//! Strict Design Discipline:
//! - ZERO `感` / ZERO human-seeded +1/-1 emotion priors: everything derived purely from vectors.
//! - ZERO hardcoded synonym maps, stopword lists, or `(L, OP, R)` slot templates.
//! - ZERO Softmax, ZERO averaging dilution (`/ n`, `/ K`), ZERO residual mixing.
//! - Completely isolated in `tests/`: does not modify `src/`, weights, or formal benchmarks.

use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

const D: usize = 64;
const RADIAL_CAP: f64 = 8.0;
const B1_CEIL: f64 = -0.05; // Physical transistor floor: zero input strictly yields ReLU² = 0.
const Y_L2_REG: f64 = 0.015; // Fix 2: Minimum-norm y_hat regularizer eliminates random orthogonal drift.

// ============================================================================
// Deterministic PRNG (SplitMix64) — 100% reproducible across runs
// ============================================================================
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [-1.0, 1.0]
    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
    fn unit_vec(&mut self, scale: f64) -> [f64; D] {
        let mut v = [0.0; D];
        let mut norm2 = 0.0;
        for x in &mut v {
            *x = self.next_signed();
            norm2 += *x * *x;
        }
        let inv = scale / norm2.sqrt().max(1e-12);
        for x in &mut v {
            *x *= inv;
        }
        v
    }
    fn matrix(&mut self, scale: f64) -> [[f64; D]; D] {
        let mut m = [[0.0; D]; D];
        for row in &mut m {
            for cell in row {
                *cell = self.next_signed() * scale;
            }
        }
        m
    }
}

fn dot(a: &[f64; D], b: &[f64; D]) -> f64 {
    let mut s = 0.0;
    for i in 0..D {
        s += a[i] * b[i];
    }
    s
}

fn norm(a: &[f64; D]) -> f64 {
    dot(a, a).sqrt()
}

fn cosine(a: &[f64; D], b: &[f64; D]) -> f64 {
    let na = norm(a);
    let nb = norm(b);
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    dot(a, b) / (na * nb)
}

fn normalize(a: &[f64; D]) -> [f64; D] {
    let n = norm(a);
    if n < 1e-12 {
        return [0.0; D];
    }
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = a[i] / n;
    }
    out
}

// ============================================================================
// Organ 1: Hippocampus64
//   - Open dynamic vocabulary + raw-text self-segmentation (fixes `oov_pair &&`)
//   - Exact episodic deduplication gate (`1x == 10,000x`)
//   - Generation transition graph + automatic Fork Detector & Contrast Enumerator
//   - Layer-2 Relation-Word Index written back by Reasoner64
// ============================================================================

#[derive(Clone, Debug)]
struct Episode {
    #[allow(dead_code)]
    id: usize,
    tokens: Vec<usize>,
    seen_count: usize,
    /// Layer-2 index: (relation_id, cosine_strength) written back by Reasoner64.
    relation_tags: Vec<(usize, f64)>,
}

#[derive(Debug)]
enum IngestStatus {
    NewEpisode { ep_id: usize },
    DuplicateIntercepted {
        #[allow(dead_code)]
        ep_id: usize,
        #[allow(dead_code)]
        seen_count: usize,
    },
}

#[derive(Debug)]
enum ForkResult {
    /// Unique continuation with no ambiguity -> Hippocampus answers directly (0 compute in Reasoner64).
    DirectRecall {
        cue: Vec<usize>,
        answer: usize,
        ep_ids: Vec<usize>,
    },
    /// Multiple distinct outcomes branch off this cue -> enumerates ALL contrasting episodes!
    ForkDetected {
        cue: Vec<usize>,
        /// candidate_token -> episode IDs leading to that candidate
        branches: Vec<(usize, Vec<usize>)>,
    },
    /// No local transition cue found -> must rely on Reasoner64 + Layer-2 relation index.
    NoLocalCue,
}

struct Hippocampus64 {
    word_to_id: FxHashMap<String, usize>,
    id_to_word: Vec<String>,
    /// Raw-text self-tokenizer statistics (char unigram + 2-4 char span counts)
    raw_char_counts: FxHashMap<char, usize>,
    raw_span_counts: FxHashMap<String, usize>,
    raw_total_chars: usize,
    learned_lexicon: FxHashSet<String>,

    /// Exact episodic memory + strict deduplication gate
    episodes: Vec<Episode>,
    exact_dedup: FxHashMap<Vec<usize>, usize>,
    /// Word -> Episode inverted index
    word_to_eps: FxHashMap<usize, Vec<usize>>,
    /// Generation transition graph: cue_tokens (len 1..=4) -> (next_token -> Vec<ep_id>)
    transitions: FxHashMap<Vec<usize>, FxHashMap<usize, Vec<usize>>>,
    /// Layer-2 Relation Index: relation_id -> Vec<ep_id> (written back by Reasoner64)
    rel_to_eps: FxHashMap<usize, Vec<usize>>,
}

impl Hippocampus64 {
    fn new() -> Self {
        Self {
            word_to_id: FxHashMap::default(),
            id_to_word: Vec::new(),
            raw_char_counts: FxHashMap::default(),
            raw_span_counts: FxHashMap::default(),
            raw_total_chars: 0,
            learned_lexicon: FxHashSet::default(),
            episodes: Vec::new(),
            exact_dedup: FxHashMap::default(),
            word_to_eps: FxHashMap::default(),
            transitions: FxHashMap::default(),
            rel_to_eps: FxHashMap::default(),
        }
    }

    fn intern_word(&mut self, w: &str) -> usize {
        if let Some(&id) = self.word_to_id.get(w) {
            return id;
        }
        let id = self.id_to_word.len();
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        self.learned_lexicon.insert(w.to_string());
        id
    }

    fn lookup_word(&self, w: &str) -> Option<usize> {
        self.word_to_id.get(w).copied()
    }

    fn word_str(&self, id: usize) -> &str {
        self.id_to_word.get(id).map(|s| s.as_str()).unwrap_or("<OOV>")
    }

    fn fmt_tokens(&self, toks: &[usize]) -> String {
        toks.iter()
            .map(|&id| self.word_str(id))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Observe raw Chinese text to absorb multi-char words purely by statistical cohesion
    /// (minimum-split PMI + boundary fork check), explicitly WITHOUT the old `oov_pair &&` bug
    /// so compound words made of already-known characters (like "提拔") are still absorbed!
    fn observe_raw_text(&mut self, text: &str) {
        let chars: Vec<char> = text
            .chars()
            .filter(|c| !c.is_whitespace() && !matches!(c, '，' | '。' | '？' | '！' | ',' | '.' | '?' | '!'))
            .collect();
        self.raw_total_chars += chars.len();
        for &c in &chars {
            *self.raw_char_counts.entry(c).or_insert(0) += 1;
        }
        for len in 1..=4 {
            if chars.len() < len {
                continue;
            }
            for i in 0..=(chars.len() - len) {
                let span: String = chars[i..i + len].iter().collect();
                *self.raw_span_counts.entry(span).or_insert(0) += 1;
            }
        }
        // Promote cohesive spans using minimum binary-split PMI (avoids length bias!).
        let total = self.raw_total_chars.max(1) as f64;
        let mut scored: Vec<(String, f64, usize)> = Vec::new();
        for (span, &cnt) in &self.raw_span_counts {
            let cs: Vec<char> = span.chars().collect();
            if cs.len() < 2 || cnt < 2 {
                continue;
            }
            let p_span = cnt as f64 / total;
            let mut min_split_pmi = f64::INFINITY;
            for split in 1..cs.len() {
                let left: String = cs[..split].iter().collect();
                let right: String = cs[split..].iter().collect();
                let cl = *self.raw_span_counts.get(&left).unwrap_or(&1) as f64;
                let cr = *self.raw_span_counts.get(&right).unwrap_or(&1) as f64;
                let pmi = (p_span / ((cl / total) * (cr / total)).max(1e-12)).ln();
                if pmi < min_split_pmi {
                    min_split_pmi = pmi;
                }
            }
            if min_split_pmi > 2.0 {
                scored.push((span.clone(), min_split_pmi, cnt));
            }
        }
        // Suppress superstrings whose internal split boundary is weaker than its shorter cohesive parts
        let score_map: FxHashMap<String, f64> = scored
            .iter()
            .map(|(s, pmi, _)| (s.clone(), *pmi))
            .collect();
        for (span, pmi, _) in scored {
            let cs: Vec<char> = span.chars().collect();
            let mut dominated_by_parts = false;
            for split in 1..cs.len() {
                let left: String = cs[..split].iter().collect();
                let right: String = cs[split..].iter().collect();
                let lp = score_map.get(&left).copied().unwrap_or(0.0);
                let rp = score_map.get(&right).copied().unwrap_or(0.0);
                // If an existing cohesive word sits cleanly on one side and adding extra chars lowers cohesion:
                if (lp > pmi + 0.15) || (rp > pmi + 0.15) {
                    dominated_by_parts = true;
                    break;
                }
            }
            if !dominated_by_parts {
                self.learned_lexicon.insert(span);
            }
        }
    }

    /// Greedy longest-match self-segmentation over Hippocampus learned lexicon (no hardcoded dict).
    fn segment_raw_text(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text
            .chars()
            .filter(|c| !c.is_whitespace() && !matches!(c, '，' | '。' | '？' | '！' | ',' | '.' | '?' | '!'))
            .collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut matched = None;
            let max_len = 4.min(chars.len() - i);
            for len in (2..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if self.learned_lexicon.contains(&cand) {
                    matched = Some((cand, len));
                    break;
                }
            }
            if let Some((word, len)) = matched {
                out.push(word);
                i += len;
            } else {
                out.push(chars[i].to_string());
                i += 1;
            }
        }
        out
    }

    /// Ingest a tokenized episode into Hippocampus with strict deduplication (`1x == 10,000x`).
    fn ingest_tokens(&mut self, words: &[&str]) -> IngestStatus {
        let tokens: Vec<usize> = words.iter().map(|w| self.intern_word(w)).collect();
        if let Some(&ep_id) = self.exact_dedup.get(&tokens) {
            self.episodes[ep_id].seen_count += 1;
            return IngestStatus::DuplicateIntercepted {
                ep_id,
                seen_count: self.episodes[ep_id].seen_count,
            };
        }

        let ep_id = self.episodes.len();
        self.exact_dedup.insert(tokens.clone(), ep_id);
        for &tok in &tokens {
            let entry = self.word_to_eps.entry(tok).or_default();
            if entry.last().copied() != Some(ep_id) {
                entry.push(ep_id);
            }
        }
        // Register suffix transition paths for generation & fork detection
        // Every prefix cue of length 1..=4 ending at position k predicts token[k]
        for k in 1..tokens.len() {
            let target = tokens[k];
            for win in 1..=4.min(k) {
                let cue = tokens[k - win..k].to_vec();
                let next_map = self.transitions.entry(cue).or_default();
                let eps = next_map.entry(target).or_default();
                if eps.last().copied() != Some(ep_id) {
                    eps.push(ep_id);
                }
            }
        }

        self.episodes.push(Episode {
            id: ep_id,
            tokens,
            seen_count: 1,
            relation_tags: Vec::new(),
        });
        IngestStatus::NewEpisode { ep_id }
    }

    /// Generation Fork Detector: tries longest matching local suffix cue (4 -> 1) ending at prompt tail.
    /// If the longest matching cue leads to a single unique continuation AND no exact full-prompt fork
    /// contradicts it -> DirectRecall; if multiple distinct outcomes branch off -> ForkDetected!
    fn probe_generation_fork(&self, prompt: &[usize]) -> ForkResult {
        if prompt.is_empty() {
            return ForkResult::NoLocalCue;
        }
        // Check from longest cue (min(4, len)) down to 2 (or 1 if prompt len == 1).
        // Prefer cues that actually capture branching at the end of the prompt.
        let min_win = if prompt.len() >= 2 { 2 } else { 1 };
        for win in (min_win..=4.min(prompt.len())).rev() {
            let cue = prompt[prompt.len() - win..].to_vec();
            if let Some(next_map) = self.transitions.get(&cue) {
                let mut branches: Vec<(usize, Vec<usize>)> = next_map
                    .iter()
                    .map(|(&cand, eps)| (cand, eps.clone()))
                    .collect();
                branches.sort_by_key(|(cand, _)| *cand);

                // Special check: if prompt is longer than `win`, verify whether the full prompt
                // itself is an exact memorized prefix of a single episode OR if a fork exists at `cue`.
                if branches.len() == 1 {
                    let (ans, eps) = branches.remove(0);
                    // Only claim DirectRecall if at least one episode actually contains the FULL prompt
                    // as a prefix (otherwise an unseen context like "赵云 被 刘备 封为" shouldn't falsely
                    // claim verbatim memorization just because "被 刘备 封为" wasn't seen!).
                    let exact_prefix_match = eps.iter().any(|&eid| {
                        let toks = &self.episodes[eid].tokens;
                        toks.len() > prompt.len() && toks[..prompt.len()] == *prompt
                    });
                    if exact_prefix_match {
                        return ForkResult::DirectRecall {
                            cue,
                            answer: ans,
                            ep_ids: eps,
                        };
                    }
                }
                if branches.len() > 1 {
                    return ForkResult::ForkDetected { cue, branches };
                }
            }
        }
        ForkResult::NoLocalCue
    }

    /// Collect all unique `(prompt -> Pos_targets)` supervision groups from deduplicated episodes.
    /// Notice: because `episodes` is strictly deduplicated (`exact_dedup`), repeating an episode
    /// 10,000 times adds ZERO extra entries and ZERO extra weight!
    /// We generate:
    ///   (a) full-prefix -> final target token (tail prediction), AND
    ///   (b) interior clause targets (prefix[..k] -> token[k] for k >= 2) when multi-step chains exist
    ///       so shared intermediate anchors (like `掌柜` in `升为 掌柜 -> 很高兴` and `提拔 为 -> 掌柜`)
    ///       naturally align purely via vectors!
    fn build_dedup_training_groups(
        &self,
        ep_ids: &[usize],
        include_interior: bool,
    ) -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut prefix_to_targets: FxHashMap<Vec<usize>, Vec<usize>> = FxHashMap::default();
        for &eid in ep_ids {
            let toks = &self.episodes[eid].tokens;
            if toks.len() < 2 {
                continue;
            }
            // Tail prediction: full prefix -> last token
            let tail_prefix = toks[..toks.len() - 1].to_vec();
            let tail_target = toks[toks.len() - 1];
            let entry = prefix_to_targets.entry(tail_prefix).or_default();
            if !entry.contains(&tail_target) {
                entry.push(tail_target);
            }

            if include_interior && toks.len() >= 4 {
                // Predict clause-pivot interior targets (e.g. `升为 -> 掌柜` before `很高兴`),
                // skipping purely structural glue tokens that sit mid-clause with multiple distinct
                // continuations (zero hardcoded stopwords!).
                for k in 3..(toks.len() - 1) {
                    let sub_target = toks[k];
                    let is_mid_glue = k + 2 < toks.len()
                        && self
                            .transitions
                            .get(&vec![sub_target])
                            .map(|m| m.len() >= 2)
                            .unwrap_or(false);
                    if is_mid_glue {
                        continue;
                    }
                    let sub_prefix = toks[..k].to_vec();
                    let e = prefix_to_targets.entry(sub_prefix).or_default();
                    if !e.contains(&sub_target) {
                        e.push(sub_target);
                    }
                }
            }
        }
        let mut groups: Vec<(Vec<usize>, Vec<usize>)> = prefix_to_targets.into_iter().collect();
        groups.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, targets) in &mut groups {
            targets.sort_unstable();
        }
        groups
    }

    /// Fix 1B (ZERO hardcoded stopword list!):
    /// Automatically discovers cross-outcome ambiguous tokens purely by information theory:
    /// a token `w` is cross-outcome ambiguous if it appears in prompts whose target sets `Pos`
    /// have disjoint pairs (so `w` alone cannot determine a unique outcome).
    /// Any skeleton made SOLELY of such ambiguous tokens extracted from real prompts (and NOT itself
    /// a complete memorized prompt in `groups`) gets an empty positive set `Pos = []` (silence constraint).
    fn build_auto_ambiguity_silence_groups(
        &self,
        groups: &[(Vec<usize>, Vec<usize>)],
    ) -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut tok_targets: FxHashMap<usize, Vec<Vec<usize>>> = FxHashMap::default();
        let mut exact_prompts: FxHashSet<Vec<usize>> = FxHashSet::default();
        for (prompt, pos) in groups {
            exact_prompts.insert(prompt.clone());
            for &tok in prompt {
                tok_targets.entry(tok).or_default().push(pos.clone());
            }
        }
        // A token is ambiguous iff it appears across >= 2 prompts with strictly disjoint Pos sets.
        let mut ambiguous: FxHashSet<usize> = FxHashSet::default();
        for (tok, target_sets) in &tok_targets {
            let mut has_disjoint = false;
            'outer: for i in 0..target_sets.len() {
                for j in (i + 1)..target_sets.len() {
                    let disjoint = target_sets[i]
                        .iter()
                        .all(|t| !target_sets[j].contains(t));
                    if disjoint {
                        has_disjoint = true;
                        break 'outer;
                    }
                }
            }
            if has_disjoint {
                ambiguous.insert(*tok);
            }
        }

        // Extract ambiguous-only sub-skeletons (individual ambiguous tokens + in-order skeletons of prompts)
        let mut silence_set: FxHashSet<Vec<usize>> = FxHashSet::default();
        for &tok in &ambiguous {
            let single = vec![tok];
            if !exact_prompts.contains(&single) {
                silence_set.insert(single);
            }
        }
        for (prompt, _) in groups {
            let skel: Vec<usize> = prompt
                .iter()
                .copied()
                .filter(|t| ambiguous.contains(t))
                .collect();
            if !skel.is_empty() && !exact_prompts.contains(&skel) {
                silence_set.insert(skel);
            }
            // Also extract every ordered pair of ambiguous tokens that co-occur in real prompts
            let amb_in_prompt: Vec<usize> = prompt
                .iter()
                .copied()
                .filter(|t| ambiguous.contains(t))
                .collect();
            for i in 0..amb_in_prompt.len() {
                for j in (i + 1)..amb_in_prompt.len() {
                    let pair = vec![amb_in_prompt[i], amb_in_prompt[j]];
                    if !exact_prompts.contains(&pair) {
                        silence_set.insert(pair);
                    }
                }
            }
        }
        let mut out: Vec<(Vec<usize>, Vec<usize>)> = silence_set
            .into_iter()
            .map(|p| (p, Vec::new()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Mirror of `build_auto_ambiguity_silence_groups` (ZERO hardcoded words!):
    /// Uses Hippocampus's OWN global generation fork graph (`self.transitions`):
    /// A token `tok` is a safe standalone decisive anchor ONLY if:
    ///   1. Inside this block's groups it points exclusively to ONE unique positive target set, AND
    ///   2. Across GLOBAL Hippocampus episodes, `tok` is NOT a multi-way branching glue token
    ///      (i.e. `transitions[tok].len() <= 1`, so `被/为/从` and Exp H's dual-outcome `掌柜`
    ///       are ALL automatically excluded without hardcoding a single word!).
    fn build_auto_decisive_anchor_groups(
        &self,
        groups: &[(Vec<usize>, Vec<usize>)],
    ) -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut tok_targets: FxHashMap<usize, Vec<Vec<usize>>> = FxHashMap::default();
        let mut exact_prompts: FxHashSet<Vec<usize>> = FxHashSet::default();
        for (prompt, pos) in groups {
            if pos.is_empty() {
                continue;
            }
            exact_prompts.insert(prompt.clone());
            for &tok in prompt {
                tok_targets.entry(tok).or_default().push(pos.clone());
            }
        }
        let mut out = Vec::new();
        for (tok, target_sets) in tok_targets {
            let global_forks = self
                .transitions
                .get(&vec![tok])
                .map(|m| m.len())
                .unwrap_or(0);
            if global_forks >= 2 {
                continue;
            }
            let first = &target_sets[0];
            let all_same = target_sets.iter().all(|ts| ts == first);
            if all_same && !exact_prompts.contains(&vec![tok]) {
                out.push((vec![tok], first.clone()));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Write back a Layer-2 Relation tag from Reasoner64 onto an episode.
    fn tag_episode_relation(&mut self, ep_id: usize, rel_id: usize, strength: f64) {
        let ep = &mut self.episodes[ep_id];
        if let Some(slot) = ep.relation_tags.iter_mut().find(|(r, _)| *r == rel_id) {
            slot.1 = strength;
        } else {
            ep.relation_tags.push((rel_id, strength));
        }
        let list = self.rel_to_eps.entry(rel_id).or_default();
        if !list.contains(&ep_id) {
            list.push(ep_id);
        }
    }

    fn episodes_by_relation(&self, rel_id: usize) -> Vec<usize> {
        self.rel_to_eps.get(&rel_id).cloned().unwrap_or_default()
    }
}

// ============================================================================
// Organ 2: Reasoner64 — Pure 64D Vector Reasoning Core
//   - Single 64D coordinate space for BOTH objective words and Relation Words `@R_k`
//   - O(n) exact relative-order Left/Self/Right fields (ZERO O(n²) Softmax, ZERO averaging)
//   - Two-layer nonlinear `64x64 -> ReLU² -> RadialCap -> 64x64` (NO residual mush)
//   - Exact analytical backprop (verified < 1e-6 by finite difference)
//   - Unsupervised 64D Relation-Word crystallization + Leave-One-Out attribution probe
// ============================================================================

#[derive(Clone)]
struct ForwardCache {
    tokens: Vec<Option<usize>>,
    xs: Vec<[f64; D]>,
    ls: Vec<[f64; D]>,
    rs: Vec<[f64; D]>,
    zs: Vec<[f64; D]>,
    h: [f64; D],
    r_h: f64,
    s_h: f64,
    h_s: [f64; D],
    y_hat: [f64; D],
}

#[derive(Clone)]
struct RelationWord64 {
    id: usize,
    proto_y: [f64; D], // unit vector in 64D output/relation space
    count: usize,
    member_eps: Vec<usize>,
}

#[derive(Clone)]
struct Reasoner64 {
    embeddings: Vec<[f64; D]>,
    w_self: [[f64; D]; D],
    w_l: [[f64; D]; D],
    w_r: [[f64; D]; D],
    b_1: [f64; D],
    m_2: [[f64; D]; D],
    relations: Vec<RelationWord64>,
    rng_seed: u64,
}

struct GradAccum {
    d_emb: FxHashMap<usize, [f64; D]>,
    d_w_self: [[f64; D]; D],
    d_w_l: [[f64; D]; D],
    d_w_r: [[f64; D]; D],
    d_b_1: [f64; D],
    d_m_2: [[f64; D]; D],
}

impl GradAccum {
    fn zero() -> Self {
        Self {
            d_emb: FxHashMap::default(),
            d_w_self: [[0.0; D]; D],
            d_w_l: [[0.0; D]; D],
            d_w_r: [[0.0; D]; D],
            d_b_1: [0.0; D],
            d_m_2: [[0.0; D]; D],
        }
    }
}

impl Reasoner64 {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        // Since ||x|| ~= 0.85 (unit-ball normalized), Var(W*x) = Var(W_ij) * ||x||^2.
        // Scale ~= 0.45 gives std(z_t) ~= 0.35, cleanly activating ~40% of ReLU² gates at init
        // while keeping zero-input OOV strictly dead at b_1 = -0.08 < 0.
        let scale_l1 = 0.45;
        let scale_l2 = 0.25;
        Self {
            embeddings: Vec::new(),
            w_self: rng.matrix(scale_l1),
            w_l: rng.matrix(scale_l1 * 0.7),
            w_r: rng.matrix(scale_l1 * 0.7),
            b_1: [-0.08; D],
            m_2: rng.matrix(scale_l2),
            relations: Vec::new(),
            rng_seed: seed ^ 0xA5A5_5A5A_1234_5678,
        }
    }

    fn ensure_vocab(&mut self, vocab_size: usize) {
        let mut rng = Rng64::new(self.rng_seed.wrapping_add((self.embeddings.len() as u64) * 7919));
        while self.embeddings.len() < vocab_size {
            self.embeddings.push(rng.unit_vec(0.85));
        }
        self.rng_seed = rng.next_u64();
    }

    /// Forward pass accepting optional token IDs (None = unseen OOV -> strict 0 vector)
    /// OR raw 64D vectors directly (used for Hop-2 recursive reasoning in the SAME 64D space!).
    fn forward_vecs(&self, tokens: Vec<Option<usize>>, xs: Vec<[f64; D]>) -> ForwardCache {
        let n = xs.len();
        let mut ls = vec![[0.0; D]; n];
        let mut rs = vec![[0.0; D]; n];

        for t in 1..n {
            for j in 0..D {
                ls[t][j] = ls[t - 1][j] + xs[t - 1][j];
            }
        }
        if n >= 2 {
            for t in (0..n - 1).rev() {
                for j in 0..D {
                    rs[t][j] = rs[t + 1][j] + xs[t + 1][j];
                }
            }
        }

        let mut zs = vec![[0.0; D]; n];
        let mut h = [0.0; D];
        for t in 0..n {
            // Fix 1A: Skip unseen OOV zero-vector slots so empty slots CANNOT act as
            // ghost amplifiers multiplying neighboring function words' L_t / R_t fields!
            if tokens[t].is_none() {
                continue;
            }
            for i in 0..D {
                let mut acc = self.b_1[i];
                for j in 0..D {
                    acc += self.w_self[i][j] * xs[t][j]
                        + self.w_l[i][j] * ls[t][j]
                        + self.w_r[i][j] * rs[t][j];
                }
                zs[t][i] = acc;
                if acc > 0.0 {
                    h[i] += acc * acc; // Sparse ReLU² (zero averaging!)
                }
            }
        }

        let r_h = norm(&h);
        let (s_h, h_s) = if r_h > 1e-12 {
            let s = 1.0 / (1.0 + r_h / RADIAL_CAP);
            let mut out = [0.0; D];
            for i in 0..D {
                out[i] = s * h[i];
            }
            (s, out)
        } else {
            (1.0, [0.0; D])
        };

        let mut y_hat = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.m_2[i][j] * h_s[j];
            }
            y_hat[i] = acc;
        }

        ForwardCache {
            tokens,
            xs,
            ls,
            rs,
            zs,
            h,
            r_h,
            s_h,
            h_s,
            y_hat,
        }
    }

    fn forward_tokens(&self, toks: &[Option<usize>]) -> ForwardCache {
        let mut xs = Vec::with_capacity(toks.len());
        for &opt in toks {
            if let Some(id) = opt {
                if id < self.embeddings.len() {
                    xs.push(self.embeddings[id]);
                } else {
                    xs.push([0.0; D]);
                }
            } else {
                xs.push([0.0; D]);
            }
        }
        self.forward_vecs(toks.to_vec(), xs)
    }

    fn score_word(&self, y_hat: &[f64; D], word_id: usize) -> f64 {
        if word_id >= self.embeddings.len() {
            return 0.0;
        }
        dot(y_hat, &self.embeddings[word_id])
    }

    fn top_k_words(&self, y_hat: &[f64; D], k: usize, pool: Option<&[usize]>) -> Vec<(usize, f64)> {
        let mut scored: Vec<(usize, f64)> = if let Some(cands) = pool {
            cands.iter().map(|&id| (id, self.score_word(y_hat, id))).collect()
        } else {
            (0..self.embeddings.len())
                .map(|id| (id, self.score_word(y_hat, id)))
                .collect()
        };
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }

    /// Compute loss + exact analytical gradient for one deduplicated `(prompt -> pos_targets)` group.
    /// Zero Softmax, zero averaging dilution:
    ///   L = sum_{p in Pos} 0.5 * (score(p) - 1)^2
    ///     + sum_{q in Neg} 0.5 * max(0, score(q))^2
    ///     + 0.5 * Y_L2_REG * ||y_hat||^2   (Fix 2: minimum-norm parsimony in 64D!)
    fn group_loss_and_grad(
        &self,
        prompt: &[usize],
        pos_targets: &[usize],
        neg_pool: &[usize],
        grads: &mut GradAccum,
    ) -> f64 {
        let opt_toks: Vec<Option<usize>> = prompt.iter().map(|&id| Some(id)).collect();
        let cache = self.forward_tokens(&opt_toks);

        let mut loss = 0.0;
        let mut d_y_hat = [0.0; D];

        for &p in pos_targets {
            let sc = dot(&cache.y_hat, &self.embeddings[p]);
            let err = sc - 1.0;
            loss += 0.5 * err * err;
            let ep = &self.embeddings[p];
            let de = grads.d_emb.entry(p).or_insert([0.0; D]);
            for i in 0..D {
                d_y_hat[i] += err * ep[i];
                de[i] += err * cache.y_hat[i];
            }
        }

        for &q in neg_pool {
            if pos_targets.contains(&q) {
                continue;
            }
            let sc = dot(&cache.y_hat, &self.embeddings[q]);
            if sc > 0.0 {
                loss += 0.5 * sc * sc;
                let eq = &self.embeddings[q];
                let de = grads.d_emb.entry(q).or_insert([0.0; D]);
                for i in 0..D {
                    d_y_hat[i] += sc * eq[i];
                    de[i] += sc * cache.y_hat[i];
                }
            }
        }

        // Fix 2: Minimum-norm regularization on y_hat suppresses drift in orthogonal 63 dims
        if Y_L2_REG > 0.0 {
            loss += 0.5 * Y_L2_REG * dot(&cache.y_hat, &cache.y_hat);
            for i in 0..D {
                d_y_hat[i] += Y_L2_REG * cache.y_hat[i];
            }
        }

        // Backprop Layer 2: y_hat = M_2 * h_s
        let mut d_h_s = [0.0; D];
        for i in 0..D {
            let dy = d_y_hat[i];
            if dy == 0.0 {
                continue;
            }
            for j in 0..D {
                grads.d_m_2[i][j] += dy * cache.h_s[j];
                d_h_s[j] += self.m_2[i][j] * dy;
            }
        }

        // Backprop smooth radial cap: h_s = s_h * h, s_h = 1 / (1 + r_h / C)
        let mut d_h = [0.0; D];
        if cache.r_h > 1e-12 {
            let dot_gh = dot(&d_h_s, &cache.h);
            let coeff = (cache.s_h * cache.s_h * dot_gh) / (RADIAL_CAP * cache.r_h);
            for i in 0..D {
                d_h[i] = cache.s_h * d_h_s[i] - coeff * cache.h[i];
            }
        }

        // Backprop ReLU² & Layer 1
        let n = cache.xs.len();
        let mut d_x = vec![[0.0; D]; n];
        let mut d_l = vec![[0.0; D]; n];
        let mut d_r = vec![[0.0; D]; n];

        for t in 0..n {
            if cache.tokens[t].is_none() {
                continue;
            }
            let mut d_z = [0.0; D];
            for i in 0..D {
                if cache.zs[t][i] > 0.0 {
                    d_z[i] = 2.0 * cache.zs[t][i] * d_h[i];
                    grads.d_b_1[i] += d_z[i];
                }
            }
            for i in 0..D {
                let dz = d_z[i];
                if dz == 0.0 {
                    continue;
                }
                for j in 0..D {
                    grads.d_w_self[i][j] += dz * cache.xs[t][j];
                    grads.d_w_l[i][j] += dz * cache.ls[t][j];
                    grads.d_w_r[i][j] += dz * cache.rs[t][j];
                    d_x[t][j] += self.w_self[i][j] * dz;
                    d_l[t][j] += self.w_l[i][j] * dz;
                    d_r[t][j] += self.w_r[i][j] * dz;
                }
            }
        }

        // Exact O(n) backprop through prefix sum L_t and suffix sum R_t
        let mut suffix_dl = vec![[0.0; D]; n];
        if n >= 2 {
            for k in (0..n - 1).rev() {
                for j in 0..D {
                    suffix_dl[k][j] = suffix_dl[k + 1][j] + d_l[k + 1][j];
                }
            }
        }
        let mut prefix_dr = vec![[0.0; D]; n];
        for k in 1..n {
            for j in 0..D {
                prefix_dr[k][j] = prefix_dr[k - 1][j] + d_r[k - 1][j];
            }
        }

        for k in 0..n {
            if let Some(tok_id) = cache.tokens[k] {
                let de = grads.d_emb.entry(tok_id).or_insert([0.0; D]);
                for j in 0..D {
                    de[j] += d_x[k][j] + suffix_dl[k][j] + prefix_dr[k][j];
                }
            }
        }

        loss
    }

    /// Apply SGD step with gradient norm safety clipping, unit-ball embedding cap, and transistor floor on b_1.
    fn apply_grads(&mut self, grads: &GradAccum, lr: f64, weight_decay: f64) {
        let mut gnorm2 = 0.0;
        for row in &grads.d_w_self {
            for &v in row {
                gnorm2 += v * v;
            }
        }
        for row in &grads.d_w_l {
            for &v in row {
                gnorm2 += v * v;
            }
        }
        for row in &grads.d_w_r {
            for &v in row {
                gnorm2 += v * v;
            }
        }
        for row in &grads.d_m_2 {
            for &v in row {
                gnorm2 += v * v;
            }
        }
        for &v in &grads.d_b_1 {
            gnorm2 += v * v;
        }
        for v in grads.d_emb.values() {
            gnorm2 += dot(v, v);
        }
        let gnorm = gnorm2.sqrt();
        let clip_scale = if gnorm > 5.0 { 5.0 / gnorm } else { 1.0 };
        let step = lr * clip_scale;

        for i in 0..D {
            self.b_1[i] = (self.b_1[i] - step * grads.d_b_1[i]).min(B1_CEIL);
            for j in 0..D {
                self.w_self[i][j] -= step * grads.d_w_self[i][j] + lr * weight_decay * self.w_self[i][j];
                self.w_l[i][j] -= step * grads.d_w_l[i][j] + lr * weight_decay * self.w_l[i][j];
                self.w_r[i][j] -= step * grads.d_w_r[i][j] + lr * weight_decay * self.w_r[i][j];
                self.m_2[i][j] -= step * grads.d_m_2[i][j] + lr * weight_decay * self.m_2[i][j];
            }
        }
        for (&tok_id, g) in &grads.d_emb {
            let e = &mut self.embeddings[tok_id];
            for j in 0..D {
                e[j] -= step * g[j] + lr * weight_decay * e[j];
            }
            let en = norm(e);
            if en > 1.0 {
                for j in 0..D {
                    e[j] /= en;
                }
            }
        }
    }

    /// Train on a set of deduplicated contrast groups until convergence or `max_steps`.
    /// Empty-positive silence groups use `silence_weight` (e.g. 0.25) so numerous auto-mined
    /// ambiguity skeletons suppress noise without drowning out positive decisive content words.
    fn train_groups_weighted(
        &mut self,
        groups: &[(Vec<usize>, Vec<usize>)],
        neg_pool: &[usize],
        max_steps: usize,
        lr: f64,
        tol: f64,
        silence_weight: f64,
    ) -> (usize, f64) {
        let mut last_loss = f64::MAX;
        for step in 1..=max_steps {
            let mut grads = GradAccum::zero();
            let mut total_loss = 0.0;
            for (prompt, pos) in groups {
                if pos.is_empty() && (silence_weight - 1.0).abs() > 1e-12 {
                    let mut sg = GradAccum::zero();
                    let l = self.group_loss_and_grad(prompt, pos, neg_pool, &mut sg);
                    total_loss += silence_weight * l;
                    for i in 0..D {
                        grads.d_b_1[i] += silence_weight * sg.d_b_1[i];
                        for j in 0..D {
                            grads.d_w_self[i][j] += silence_weight * sg.d_w_self[i][j];
                            grads.d_w_l[i][j] += silence_weight * sg.d_w_l[i][j];
                            grads.d_w_r[i][j] += silence_weight * sg.d_w_r[i][j];
                            grads.d_m_2[i][j] += silence_weight * sg.d_m_2[i][j];
                        }
                    }
                    for (tid, gv) in sg.d_emb {
                        let e = grads.d_emb.entry(tid).or_insert([0.0; D]);
                        for j in 0..D {
                            e[j] += silence_weight * gv[j];
                        }
                    }
                } else {
                    total_loss += self.group_loss_and_grad(prompt, pos, neg_pool, &mut grads);
                }
            }
            self.apply_grads(&grads, lr, 1e-4);
            last_loss = total_loss;
            if total_loss < tol {
                return (step, total_loss);
            }
        }
        (max_steps, last_loss)
    }

    fn train_groups(
        &mut self,
        groups: &[(Vec<usize>, Vec<usize>)],
        neg_pool: &[usize],
        max_steps: usize,
        lr: f64,
        tol: f64,
    ) -> (usize, f64) {
        self.train_groups_weighted(groups, neg_pool, max_steps, lr, tol, 0.25)
    }

    /// Exact FNV-1a 64-bit bit-level checksum of ALL parameters (matrices, bias, embeddings)
    /// to verify strict 0-bit immutability of frozen 64x64 blocks!
    fn bit_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: f64| {
            h ^= v.to_bits();
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        };
        for row in &self.w_self {
            for &v in row {
                mix(v);
            }
        }
        for row in &self.w_l {
            for &v in row {
                mix(v);
            }
        }
        for row in &self.w_r {
            for &v in row {
                mix(v);
            }
        }
        for &v in &self.b_1 {
            mix(v);
        }
        for row in &self.m_2 {
            for &v in row {
                mix(v);
            }
        }
        for emb in &self.embeddings {
            for &v in emb {
                mix(v);
            }
        }
        h
    }

    /// Spawn a new 64x64 block: optionally warm-start its word embeddings by COPYING the
    /// frozen parent's `E_1` (mutable in the child, leaving frozen parent strictly 0-bit intact!).
    fn spawn_child(&self, seed: u64, warm_start_from_parent: bool) -> Self {
        let mut child = Self::new(seed);
        if warm_start_from_parent {
            child.embeddings = self.embeddings.clone();
        } else {
            child.ensure_vocab(self.embeddings.len());
        }
        child
    }

    /// Zero-training 1-shot OOV grounding: places a newly encountered unknown word directly at
    /// the normalized 64D prediction vector produced by its surrounding context!
    fn ground_oov_word_from_context(
        &mut self,
        new_word_id: usize,
        context_prefix: &[Option<usize>],
    ) -> [f64; D] {
        self.ensure_vocab(new_word_id + 1);
        let cache = self.forward_tokens(context_prefix);
        let placed = normalize(&cache.y_hat);
        let mut scaled = [0.0; D];
        for i in 0..D {
            scaled[i] = placed[i] * 0.85;
        }
        self.embeddings[new_word_id] = scaled;
        scaled
    }

    /// Leave-One-Out Attribution Probe ("去成分找不同"):
    /// Drops each position `t` one at a time and measures how sharply `score(target)` falls.
    fn leave_one_out_probe(
        &self,
        prompt: &[Option<usize>],
        target_id: usize,
    ) -> Vec<(usize, Option<usize>, f64)> {
        let base_cache = self.forward_tokens(prompt);
        let base_score = self.score_word(&base_cache.y_hat, target_id);
        let mut drops = Vec::with_capacity(prompt.len());
        for t in 0..prompt.len() {
            let mut ablated = Vec::with_capacity(prompt.len() - 1);
            for (i, &tok) in prompt.iter().enumerate() {
                if i != t {
                    ablated.push(tok);
                }
            }
            let sc = if ablated.is_empty() {
                0.0
            } else {
                let c = self.forward_tokens(&ablated);
                self.score_word(&c.y_hat, target_id)
            };
            drops.push((t, prompt[t], base_score - sc));
        }
        drops.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        drops
    }

    /// Unsupervised 64D Relation-Word crystallization (ZERO human labels / ZERO `感`!).
    /// Clusters episode `y_hat` directions purely by geometry and writes tags back to Hippocampus.
    fn crystallize_relations(&mut self, hippo: &mut Hippocampus64, cos_threshold: f64) {
        self.relations.clear();
        hippo.rel_to_eps.clear();
        for ep in &mut hippo.episodes {
            ep.relation_tags.clear();
        }

        let ep_count = hippo.episodes.len();
        for eid in 0..ep_count {
            let toks = hippo.episodes[eid].tokens.clone();
            if toks.len() < 2 {
                continue;
            }
            let prompt: Vec<Option<usize>> = toks[..toks.len() - 1].iter().map(|&t| Some(t)).collect();
            let cache = self.forward_tokens(&prompt);
            let y_norm = normalize(&cache.y_hat);
            if norm(&y_norm) < 1e-6 {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for rel in &self.relations {
                let c = dot(&y_norm, &rel.proto_y);
                if c >= cos_threshold && best.map_or(true, |(_, bc)| c > bc) {
                    best = Some((rel.id, c));
                }
            }
            let (rel_id, strength) = if let Some((rid, c)) = best {
                let rel = &mut self.relations[rid];
                let n_old = rel.count as f64;
                let mut sum = [0.0; D];
                for i in 0..D {
                    sum[i] = rel.proto_y[i] * n_old + y_norm[i];
                }
                rel.proto_y = normalize(&sum);
                rel.count += 1;
                rel.member_eps.push(eid);
                (rid, c)
            } else {
                let rid = self.relations.len();
                self.relations.push(RelationWord64 {
                    id: rid,
                    proto_y: y_norm,
                    count: 1,
                    member_eps: vec![eid],
                });
                (rid, 1.0)
            };
            hippo.tag_episode_relation(eid, rel_id, strength);
        }
    }

    fn top_k_relations(&self, y_hat: &[f64; D], k: usize) -> Vec<(usize, f64)> {
        let yn = normalize(y_hat);
        if norm(&yn) < 1e-6 {
            return Vec::new();
        }
        let mut res: Vec<(usize, f64)> = self
            .relations
            .iter()
            .map(|r| (r.id, dot(&yn, &r.proto_y)))
            .filter(|(_, c)| *c > 0.2)
            .collect();
        res.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        res.truncate(k);
        res
    }
}

// ============================================================================
// Transparent 3-Stage Diagnostic Query Printer ([1-Hippo] -> [2-Reason64] -> [3-Feedback])
// ============================================================================
fn run_diagnostic_query(
    label: &str,
    hippo: &Hippocampus64,
    reasoner: &Reasoner64,
    prompt_words: &[&str],
    enable_hop2: bool,
) -> (Option<String>, f64, Option<String>, f64) {
    println!("\n================ [查询: {}] ================", label);
    let opt_ids: Vec<Option<usize>> = prompt_words.iter().map(|w| hippo.lookup_word(w)).collect();
    let known_ids: Vec<usize> = opt_ids.iter().filter_map(|&x| x).collect();
    let oov_words: Vec<&str> = prompt_words
        .iter()
        .zip(opt_ids.iter())
        .filter_map(|(&w, opt)| if opt.is_none() { Some(w) } else { None })
        .collect();

    // [1-Hippo]
    println!(
        "[1-Hippo] 输入词={:?} | OOV生词={:?}",
        prompt_words, oov_words
    );
    let mut fork_cands: Option<Vec<usize>> = None;
    if oov_words.is_empty() {
        match hippo.probe_generation_fork(&known_ids) {
            ForkResult::DirectRecall { cue, answer, ep_ids } => {
                println!(
                    "[1-Hippo] -> 熟题无分叉直答! cue=[{}] -> {} (原句={:?}, 0算力惊动64x64)",
                    hippo.fmt_tokens(&cue),
                    hippo.word_str(answer),
                    ep_ids
                );
                return (Some(hippo.word_str(answer).to_string()), 1.0, None, 0.0);
            }
            ForkResult::ForkDetected { cue, branches } => {
                println!(
                    "[1-Hippo] -> 撞见造句分叉口! cue=[{}], 自动枚举 {} 条岔路对比句:",
                    hippo.fmt_tokens(&cue),
                    branches.len()
                );
                let mut cands = Vec::new();
                for (cand, eps) in &branches {
                    cands.push(*cand);
                    let ep_texts: Vec<String> = eps
                        .iter()
                        .map(|&eid| format!("#{}[{}]", eid, hippo.fmt_tokens(&hippo.episodes[eid].tokens)))
                        .collect();
                    println!("            岔路 -> {} : {}", hippo.word_str(*cand), ep_texts.join(" ; "));
                }
                fork_cands = Some(cands);
            }
            ForkResult::NoLocalCue => {
                println!("[1-Hippo] -> 无局部字面分叉，直接交由 64x64 向量空间 + 二层关系索引推演");
            }
        }
    } else {
        println!("[1-Hippo] -> 含新实体/生词，跳过精确字面直答，交由 64x64 向量空间推演");
    }

    // [2-Reason64] Hop-1
    let cache1 = reasoner.forward_tokens(&opt_ids);
    let y_norm1 = norm(&cache1.y_hat);
    let active_dims1 = cache1.h.iter().filter(|&&v| v > 1e-6).count();
    let top_all1 = reasoner.top_k_words(&cache1.y_hat, 5, None);
    let top_str1: Vec<String> = top_all1
        .iter()
        .map(|&(id, sc)| format!("{}({:.4})", hippo.word_str(id), sc))
        .collect();
    println!(
        "[2-Reason64 | Hop-1] 激活维度={}/64 | ||y_hat||={:.4} | 全库Top5={}",
        active_dims1,
        y_norm1,
        top_str1.join(", ")
    );
    if let Some(ref cands) = fork_cands {
        let fork_scores: Vec<String> = cands
            .iter()
            .map(|&id| format!("{}({:.6})", hippo.word_str(id), reasoner.score_word(&cache1.y_hat, id)))
            .collect();
        println!("[2-Reason64 | Hop-1] 分叉候选精确得分: {}", fork_scores.join(" | "));
    }

    let hop1_best = top_all1.first().copied();
    if let Some((best_id, best_sc)) = hop1_best {
        if best_sc > 0.15 {
            let loo = reasoner.leave_one_out_probe(&opt_ids, best_id);
            let loo_str: Vec<String> = loo
                .iter()
                .map(|&(pos, opt, delta)| {
                    let w = opt.map(|id| hippo.word_str(id)).unwrap_or(prompt_words[pos]);
                    format!("{}({:+.3})", w, delta)
                })
                .collect();
            println!(
                "[2-Reason64 | 留一去成分(对{})] 决定词贡献排名: {}",
                hippo.word_str(best_id),
                loo_str.join(" > ")
            );
        }
    }

    let rels1 = reasoner.top_k_relations(&cache1.y_hat, 3);
    let rel_str1: Vec<String> = rels1
        .iter()
        .map(|&(rid, c)| format!("@R{}(cos={:.3})", rid, c))
        .collect();
    println!("[2-Reason64 | 关系词] Hop-1亮起关系词: {:?}", rel_str1);

    // Optional Hop-2 (Fix 3: Algebraic Bracket-Simplification Relay!):
    // Instead of naively appending `mid_id` onto the old sentence (which causes the already-spent
    // Hop-1 trigger span to keep shouting over Hop-2), use Leave-One-Out attribution to identify
    // the exact spent bracket positions, replace that spent bracket in-place with `mid_id`, and
    // KEEP all unspent outside context tokens intact!
    let mut hop2_res: (Option<String>, f64) = (None, 0.0);
    if enable_hop2 {
        if let Some((mid_id, mid_sc)) = hop1_best {
            if mid_sc > 0.10 {
                let loo = reasoner.leave_one_out_probe(&opt_ids, mid_id);
                let max_delta = loo.first().map(|x| x.2).unwrap_or(0.0);
                let spent_thresh = (0.20 * max_delta).max(0.05);
                let spent_positions: FxHashSet<usize> = loo
                    .iter()
                    .filter(|&&(_, opt, delta)| opt.is_some() && delta >= spent_thresh)
                    .map(|&(pos, _, _)| pos)
                    .collect();

                let mut hop2_ids: Vec<Option<usize>> = Vec::new();
                let mut hop2_labels: Vec<String> = Vec::new();
                let mut spent_words: Vec<String> = Vec::new();
                let mut inserted_mid = false;
                for (pos, &tok_opt) in opt_ids.iter().enumerate() {
                    if spent_positions.contains(&pos) {
                        spent_words.push(
                            tok_opt
                                .map(|id| hippo.word_str(id).to_string())
                                .unwrap_or_else(|| prompt_words[pos].to_string()),
                        );
                        if !inserted_mid {
                            hop2_ids.push(Some(mid_id));
                            hop2_labels.push(format!("[=>{}]", hippo.word_str(mid_id)));
                            inserted_mid = true;
                        }
                    } else {
                        hop2_ids.push(tok_opt);
                        hop2_labels.push(
                            tok_opt
                                .map(|id| hippo.word_str(id).to_string())
                                .unwrap_or_else(|| format!("{}(OOV)", prompt_words[pos])),
                        );
                    }
                }
                if !inserted_mid {
                    hop2_ids.push(Some(mid_id));
                    hop2_labels.push(format!("[=>{}]", hippo.word_str(mid_id)));
                }

                let cache2 = reasoner.forward_tokens(&hop2_ids);
                let top2 = reasoner.top_k_words(&cache2.y_hat, 5, None);
                let top_str2: Vec<String> = top2
                    .iter()
                    .map(|&(id, sc)| format!("{}({:.4})", hippo.word_str(id), sc))
                    .collect();
                let rels2 = reasoner.top_k_relations(&cache2.y_hat, 3);
                let rel_str2: Vec<String> = rels2
                    .iter()
                    .map(|&(rid, c)| format!("@R{}(cos={:.3})", rid, c))
                    .collect();
                println!(
                    "[2-Reason64 | Hop-2括号化简] 消费已算片段={:?} -> 化简输入={:?}",
                    spent_words, hop2_labels
                );
                println!(
                    "[2-Reason64 | Hop-2输出] Top5={} | 亮起关系词={:?}",
                    top_str2.join(", "),
                    rel_str2
                );
                if let Some(&(b2_id, b2_sc)) = top2.first() {
                    hop2_res = (Some(hippo.word_str(b2_id).to_string()), b2_sc);
                }
                if let Some(&(top_rel, _)) = rels2.first() {
                    let cross_eps = hippo.episodes_by_relation(top_rel);
                    let samples: Vec<String> = cross_eps
                        .iter()
                        .take(4)
                        .map(|&eid| format!("#{}[{}]", eid, hippo.fmt_tokens(&hippo.episodes[eid].tokens)))
                        .collect();
                    println!(
                        "[3-Feedback | 二层索引跨领域枚举(@R{})] {}",
                        top_rel,
                        samples.join(" ; ")
                    );
                }
            }
        }
    } else if let Some(&(top_rel, _)) = rels1.first() {
        let cross_eps = hippo.episodes_by_relation(top_rel);
        let samples: Vec<String> = cross_eps
            .iter()
            .take(4)
            .map(|&eid| format!("#{}[{}]", eid, hippo.fmt_tokens(&hippo.episodes[eid].tokens)))
            .collect();
        println!(
            "[3-Feedback | 二层索引跨领域枚举(@R{})] {}",
            top_rel,
            samples.join(" ; ")
        );
    }

    let (h1_word, h1_sc) = match hop1_best {
        Some((id, sc)) if sc > 0.15 => (Some(hippo.word_str(id).to_string()), sc),
        Some((_, sc)) => (None, sc),
        None => (None, 0.0),
    };
    (h1_word, h1_sc, hop2_res.0, hop2_res.1)
}

// ============================================================================
// Experiment 0: Analytical Gradient Verification via Central Finite Differences
// ============================================================================
#[test]
fn exp0_analytical_gradient_finite_difference_check() {
    let mut r = Reasoner64::new(20261219);
    r.ensure_vocab(8);
    let prompt = vec![0, 1, 2, 3];
    let pos = vec![4, 5];
    let neg_pool: Vec<usize> = (0..8).collect();

    let mut grads = GradAccum::zero();
    let base_loss = r.group_loss_and_grad(&prompt, &pos, &neg_pool, &mut grads);
    let cache_chk = r.forward_tokens(&prompt.iter().map(|&t| Some(t)).collect::<Vec<_>>());
    let active_h = cache_chk.h.iter().filter(|&&v| v > 1e-6).count();
    let mut gnorm2 = 0.0;
    for row in &grads.d_w_self {
        for &v in row {
            gnorm2 += v * v;
        }
    }
    for row in &grads.d_m_2 {
        for &v in row {
            gnorm2 += v * v;
        }
    }
    let gnorm = gnorm2.sqrt();
    println!(
        "[Exp-0 预检] base_loss={:.4} active_ReLU2={}/64 ||h||={:.4} grad_norm={:.4}",
        base_loss,
        active_h,
        norm(&cache_chk.h),
        gnorm
    );
    assert!(base_loss > 0.0, "base loss should be positive at init");
    assert!(active_h >= 10, "ReLU² gates must be alive at init (got {})", active_h);
    assert!(gnorm > 0.05, "gradients must be non-trivial (got {})", gnorm);

    let eps = 1e-6;
    let mut max_err = 0.0f64;

    // Helper closure to evaluate pure loss without touching grads
    let eval_loss = |model: &Reasoner64| -> f64 {
        let mut dummy = GradAccum::zero();
        model.group_loss_and_grad(&prompt, &pos, &neg_pool, &mut dummy)
    };

    // Check sampled entries across all 6 parameter tensors
    for &(i, j) in &[(0, 0), (7, 13), (31, 45), (63, 62)] {
        // W_self
        let orig = r.w_self[i][j];
        r.w_self[i][j] = orig + eps;
        let lp = eval_loss(&r);
        r.w_self[i][j] = orig - eps;
        let lm = eval_loss(&r);
        r.w_self[i][j] = orig;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grads.d_w_self[i][j]).abs());

        // W_L
        let orig = r.w_l[i][j];
        r.w_l[i][j] = orig + eps;
        let lp = eval_loss(&r);
        r.w_l[i][j] = orig - eps;
        let lm = eval_loss(&r);
        r.w_l[i][j] = orig;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grads.d_w_l[i][j]).abs());

        // W_R
        let orig = r.w_r[i][j];
        r.w_r[i][j] = orig + eps;
        let lp = eval_loss(&r);
        r.w_r[i][j] = orig - eps;
        let lm = eval_loss(&r);
        r.w_r[i][j] = orig;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grads.d_w_r[i][j]).abs());

        // M_2
        let orig = r.m_2[i][j];
        r.m_2[i][j] = orig + eps;
        let lp = eval_loss(&r);
        r.m_2[i][j] = orig - eps;
        let lm = eval_loss(&r);
        r.m_2[i][j] = orig;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grads.d_m_2[i][j]).abs());
    }

    for &i in &[0, 17, 42, 63] {
        let orig = r.b_1[i];
        r.b_1[i] = orig + eps;
        let lp = eval_loss(&r);
        r.b_1[i] = orig - eps;
        let lm = eval_loss(&r);
        r.b_1[i] = orig;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grads.d_b_1[i]).abs());
    }

    // Embeddings (both input token 1 and target token 4 & negative token 6)
    for &tok in &[1usize, 3, 4, 6] {
        for &j in &[0usize, 19, 55] {
            let orig = r.embeddings[tok][j];
            r.embeddings[tok][j] = orig + eps;
            let lp = eval_loss(&r);
            r.embeddings[tok][j] = orig - eps;
            let lm = eval_loss(&r);
            r.embeddings[tok][j] = orig;
            let ana = grads.d_emb.get(&tok).map(|v| v[j]).unwrap_or(0.0);
            max_err = max_err.max(((lp - lm) / (2.0 * eps) - ana).abs());
        }
    }

    println!("[Exp-0] 有限差分梯度校验最大绝对误差 = {:.3e}", max_err);
    assert!(max_err < 1e-6, "analytical gradient mismatch: {}", max_err);
}

// ============================================================================
// Full Diagnostic Suite: Self-Tokenizer + Experiments A, B, C, D, E
// ============================================================================
#[test]
fn exp_all_pure_vector_64d_diagnostic_suite() {
    println!("\n####################################################################");
    println!("#  极简 64x64 纯向量原型全链路诊断 (零「感」种子 / 零作弊词表)    #");
    println!("####################################################################");

    // ------------------------------------------------------------------------
    // Pre-check: Hippocampus raw-text self-segmentation (verifying `提拔` fix)
    // ------------------------------------------------------------------------
    println!("\n--- [预检] 海马体自主分词: 已见单字组成的新词 `提拔` / `大将军` ---");
    let mut seg_hippo = Hippocampus64::new();
    for raw in &[
        "老王提起宝剑",
        "士兵拔刀相助",
        "韩信被刘邦封为齐王",
        "韩信被刘邦封为楚王",
        "韩信被刘邦封为大将军",
        "赵云被刘备封为大将军",
        "老赵被公司提拔为掌柜",
        "陈五被公司提拔为经理",
        "老板提拔了小王",
        "小张从项目经理被裁员",
        "小李从主管被裁员",
    ] {
        seg_hippo.observe_raw_text(raw);
    }
    let seg_tiba = seg_hippo.segment_raw_text("老赵被提拔为掌柜");
    let seg_dajiangjun = seg_hippo.segment_raw_text("韩信被刘邦封为大将军");
    println!("[1-Hippo 自主切词] `老赵被提拔为掌柜` => {:?}", seg_tiba);
    println!("[1-Hippo 自主切词] `韩信被刘邦封为大将军` => {:?}", seg_dajiangjun);
    assert!(
        seg_tiba.iter().any(|w| w == "提拔"),
        "Hippocampus must absorb `提拔` even though `提` and `拔` were already seen!"
    );
    assert!(
        seg_dajiangjun.iter().any(|w| w == "大将军"),
        "Hippocampus must absorb `大将军`!"
    );

    // ------------------------------------------------------------------------
    // Experiment A & B: 1x == 10,000x + Fork Enumeration + Long-Range + Order Flip + Stopwords
    // ------------------------------------------------------------------------
    println!("\n--- [实验 A + B] 抗频次霸权 (1次 vs 10,000次) + 远距消歧 + 词序翻转 + 虚词留一 ---");
    let mut hippo_ab = Hippocampus64::new();
    let mut r_ab = Reasoner64::new(20261219);

    // Feed S1 once, S2 10,000 times!
    hippo_ab.ingest_tokens(&["韩信", "被", "刘邦", "封为", "齐王"]);
    let mut intercepted = 0usize;
    for _ in 0..10_000 {
        if let IngestStatus::DuplicateIntercepted { .. } =
            hippo_ab.ingest_tokens(&["韩信", "被", "刘邦", "封为", "楚王"])
        {
            intercepted += 1;
        }
    }
    println!(
        "[1-Hippo 去重门] 楚王喂10,000次 -> 拦截重复={}次, 原句库实际条目={}",
        intercepted,
        hippo_ab.episodes.len()
    );
    assert_eq!(intercepted, 9_999);
    assert_eq!(hippo_ab.episodes.len(), 2);

    // Phase A1: train ONLY on bare S1 (1x) + S2 (10,000x)
    r_ab.ensure_vocab(hippo_ab.id_to_word.len());
    let neg_pool_a: Vec<usize> = (0..hippo_ab.id_to_word.len()).collect();
    let groups_a = hippo_ab.build_dedup_training_groups(&[0, 1], false);
    let (steps_a, loss_a) = r_ab.train_groups(&groups_a, &neg_pool_a, 2000, 0.08, 1e-12);
    println!("[2-Reason64 | 实验A训练] steps={} final_loss={:.3e}", steps_a, loss_a);

    let bare_prompt: Vec<Option<usize>> = ["韩信", "被", "刘邦", "封为"]
        .iter()
        .map(|w| hippo_ab.lookup_word(w))
        .collect();
    let bare_y = r_ab.forward_tokens(&bare_prompt).y_hat;
    let sc_qi = r_ab.score_word(&bare_y, hippo_ab.lookup_word("齐王").unwrap());
    let sc_chu = r_ab.score_word(&bare_y, hippo_ab.lookup_word("楚王").unwrap());
    println!(
        "[实验A验收] 齐王(1次)={:.7} vs 楚王(10,000次)={:.7} | 差值={:.3e}",
        sc_qi,
        sc_chu,
        (sc_qi - sc_chu).abs()
    );
    assert!((sc_qi - sc_chu).abs() < 1e-4, "1x vs 10,000x equipotentiality broken!");

    // Phase B: add long-range S3, reversed-role S4, swapped-actors S5, verbatim fact S6, plus filler variants
    hippo_ab.ingest_tokens(&["韩信", "攻打", "齐国", "后", "被", "刘邦", "封为", "齐王"]);
    hippo_ab.ingest_tokens(&["韩信", "被", "刘邦", "从", "齐王", "封为", "楚王"]);
    hippo_ab.ingest_tokens(&["刘邦", "被", "韩信", "封为", "汉王"]);
    hippo_ab.ingest_tokens(&["刘邦", "建立", "汉朝"]);
    // Add noisy filler-word sentences ("的", "了") appearing across conflicting outcomes
    hippo_ab.ingest_tokens(&["韩信", "的", "攻打", "齐国", "后", "被", "刘邦", "封为", "了", "齐王"]);
    hippo_ab.ingest_tokens(&["韩信", "的", "被", "刘邦", "从", "齐王", "封为", "了", "楚王"]);

    r_ab.ensure_vocab(hippo_ab.id_to_word.len());
    let all_ids_b: Vec<usize> = (0..hippo_ab.episodes.len()).collect();
    let neg_pool_b: Vec<usize> = (0..hippo_ab.id_to_word.len()).collect();
    let mut groups_b = hippo_ab.build_dedup_training_groups(&all_ids_b, false);
    let silence_b = hippo_ab.build_auto_ambiguity_silence_groups(&groups_b);
    let silence_b_n = silence_b.len();
    groups_b.extend(silence_b);
    let (steps_b, loss_b) = r_ab.train_groups(&groups_b, &neg_pool_b, 900, 0.06, 1e-10);
    r_ab.crystallize_relations(&mut hippo_ab, 0.65);
    println!(
        "[2-Reason64 | 实验B训练] groups={} (含自动歧义静默约束={}) steps={} final_loss={:.3e} 涌现关系词数={}",
        groups_b.len(),
        silence_b_n,
        steps_b,
        loss_b,
        r_ab.relations.len()
    );

    // Check cosine similarity between sentence WITH fillers vs WITHOUT fillers
    let s_clean: Vec<Option<usize>> = ["韩信", "攻打", "齐国", "后", "被", "刘邦", "封为"]
        .iter()
        .map(|w| hippo_ab.lookup_word(w))
        .collect();
    let s_noisy: Vec<Option<usize>> = ["韩信", "的", "攻打", "齐国", "后", "被", "刘邦", "封为", "了"]
        .iter()
        .map(|w| hippo_ab.lookup_word(w))
        .collect();
    let cos_filler = cosine(
        &r_ab.forward_tokens(&s_clean).y_hat,
        &r_ab.forward_tokens(&s_noisy).y_hat,
    );
    let s_swap_a: Vec<Option<usize>> = ["韩信", "被", "刘邦", "封为"]
        .iter()
        .map(|w| hippo_ab.lookup_word(w))
        .collect();
    let s_swap_b: Vec<Option<usize>> = ["刘邦", "被", "韩信", "封为"]
        .iter()
        .map(|w| hippo_ab.lookup_word(w))
        .collect();
    let cos_order_flip = cosine(
        &r_ab.forward_tokens(&s_swap_a).y_hat,
        &r_ab.forward_tokens(&s_swap_b).y_hat,
    );
    println!(
        "[几何诊断] 有/无虚词(`的/了`)句向量余弦 = {:.4} | 词序翻转(`韩信被刘邦` vs `刘邦被韩信`)余弦 = {:.4}",
        cos_filler, cos_order_flip
    );

    run_diagnostic_query("B1-熟题直答(无分叉)", &hippo_ab, &r_ab, &["刘邦", "建立"], false);
    run_diagnostic_query("B2-裸分叉(必须等权)", &hippo_ab, &r_ab, &["韩信", "被", "刘邦", "封为"], false);
    let (ans_b3, _, _, _) = run_diagnostic_query(
        "B3-远距消歧(隔3词)",
        &hippo_ab,
        &r_ab,
        &["韩信", "攻打", "齐国", "后", "被", "刘邦", "封为"],
        false,
    );
    let (ans_b4, _, _, _) = run_diagnostic_query(
        "B4-同词异位反向拉拽",
        &hippo_ab,
        &r_ab,
        &["韩信", "被", "刘邦", "从", "齐王", "封为"],
        false,
    );
    let (ans_b5, _, _, _) = run_diagnostic_query(
        "B5-主客颠倒",
        &hippo_ab,
        &r_ab,
        &["刘邦", "被", "韩信", "封为"],
        false,
    );
    let (ans_b6, _, _, _) = run_diagnostic_query(
        "B6-带虚词留一探针",
        &hippo_ab,
        &r_ab,
        &["韩信", "的", "攻打", "齐国", "后", "被", "刘邦", "封为", "了"],
        false,
    );
    assert_eq!(ans_b3.as_deref(), Some("齐王"));
    assert_eq!(ans_b4.as_deref(), Some("楚王"));
    assert_eq!(ans_b5.as_deref(), Some("汉王"));
    assert_eq!(ans_b6.as_deref(), Some("齐王"));

    // ------------------------------------------------------------------------
    // Experiment C: ZERO `感`, PURE Vector Cross-Domain Transfer & 2-Hop Recursive Reasoning!
    // ------------------------------------------------------------------------
    println!("\n\n--- [实验 C] 零「感」纯向量跨领域推演 & 两跳递归盲测 ---");
    let mut hippo_c = Hippocampus64::new();
    let mut r_c = Reasoner64::new(20261220);

    // Pure training corpus: ZERO +1/-1 labels, ZERO synonym tables!
    // Notice S4 (`老赵 被 提拔 为 掌柜`) has NO `很高兴` at all!
    // Notice S6 (`老孙 被 贬职 为 专员`) has NO `很沮丧` at all!
    let corpus_c: &[&[&str]] = &[
        &["韩信", "被", "刘邦", "封为", "大将军", "很高兴"],
        &["小张", "从", "项目经理", "被", "裁员", "很沮丧"],
        &["小王", "从", "学徒", "升为", "掌柜", "很高兴"],
        &["小李", "从", "主管", "降职", "为", "专员", "很沮丧"],
        &["老赵", "被", "提拔", "为", "掌柜"],
        &["老孙", "被", "贬职", "为", "专员"],
        // Minimal second examples of 大将军 / 裁员 / 掌柜 / 专员 to see natural vector binding
        &["彭越", "被", "汉王", "封为", "大将军", "很高兴"],
        &["老周", "从", "组长", "被", "裁员", "很沮丧"],
    ];
    for sent in corpus_c {
        hippo_c.ingest_tokens(sent);
    }

    r_c.ensure_vocab(hippo_c.id_to_word.len());
    let ep_ids_c: Vec<usize> = (0..hippo_c.episodes.len()).collect();
    let neg_pool_c: Vec<usize> = (0..hippo_c.id_to_word.len()).collect();
    // Enable interior prefix supervision (`include_interior = true`) so `升为 -> 掌柜` and `提拔 为 -> 掌柜`
    // BOTH pull their representations in the same 64D space, PLUS auto-mined ambiguity silence constraints
    // (ZERO hardcoded stopword list!).
    let mut groups_c = hippo_c.build_dedup_training_groups(&ep_ids_c, true);
    let silence_c = hippo_c.build_auto_ambiguity_silence_groups(&groups_c);
    let silence_c_n = silence_c.len();
    groups_c.extend(silence_c);
    let (steps_c, loss_c) = r_c.train_groups(&groups_c, &neg_pool_c, 1400, 0.05, 1e-9);
    r_c.crystallize_relations(&mut hippo_c, 0.65);

    println!(
        "[2-Reason64 | 实验C训练] 训练组数={} (含自动歧义静默约束={}) steps={} final_loss={:.3e} 涌现关系词={}",
        groups_c.len(),
        silence_c_n,
        steps_c,
        loss_c,
        r_c.relations.len()
    );
    for rel in &r_c.relations {
        let ep_list: Vec<String> = rel
            .member_eps
            .iter()
            .map(|&eid| format!("#{}[{}]", eid, hippo_c.fmt_tokens(&hippo_c.episodes[eid].tokens)))
            .collect();
        println!("  [涌现关系词 @R{}] 成员数={} : {}", rel.id, rel.count, ep_list.join(" ; "));
    }

    // Blind test C1: brand-new unseen people (赵云/刘备, 钱七/老板), unseen phrasing
    run_diagnostic_query("C1a-换人盲测(大将军)", &hippo_c, &r_c, &["赵云", "被", "刘备", "封为", "大将军"], false);
    run_diagnostic_query("C1b-换人盲测(裁员)", &hippo_c, &r_c, &["钱七", "被", "老板", "裁员"], false);

    // Blind test C2: TRUE 2-HOP ZERO-EMOTION-WORD TRANSFER!
    // `陈五 被 提拔 为 经理` -> neither `掌柜` nor `很高兴` appears in the prompt!
    // `吴八 被 贬职 为 实习生` -> neither `专员` nor `很沮丧` appears in the prompt!
    run_diagnostic_query("C2a-两跳盲测(提拔->掌柜->很高兴)", &hippo_c, &r_c, &["陈五", "被", "提拔", "为", "经理"], true);
    run_diagnostic_query("C2b-两跳盲测(贬职->专员->很沮丧)", &hippo_c, &r_c, &["吴八", "被", "贬职", "为", "实习生"], true);

    // Blind test C3: Pure anti-cheating control!
    // Only shared function words `被` + `为`, all content words unseen OOV!
    run_diagnostic_query("C3-反作弊对照(仅含`被/为`+全未知词)", &hippo_c, &r_c, &["张三", "被", "甲乙", "为", "丙丁"], true);

    // Blind test C4: Hard Zero-Bridge Limit Check (honestly reveal what pure vectors CANNOT link!)
    // Feed two totally isolated synonyms (`欢喜`, `开心`) with ZERO shared words anywhere -> should expose honest break!
    println!("\n--- [实验 C4 边界诚实探针] 零共享词 + 零共享结果词的真实断路 ---");
    let mut hippo_c4 = hippo_c.clone_minimal();
    hippo_c4.ingest_tokens(&["张三", "中状元", "欢喜"]);
    hippo_c4.ingest_tokens(&["李四", "买新房", "开心"]);
    let mut r_c4 = r_c.clone();
    r_c4.ensure_vocab(hippo_c4.id_to_word.len());
    let g_c4 = hippo_c4.build_dedup_training_groups(
        &(0..hippo_c4.episodes.len()).collect::<Vec<_>>(),
        true,
    );
    let neg_c4: Vec<usize> = (0..hippo_c4.id_to_word.len()).collect();
    r_c4.train_groups(&g_c4, &neg_c4, 600, 0.05, 1e-8);
    let y_zh = r_c4.forward_tokens(&[hippo_c4.lookup_word("张三"), hippo_c4.lookup_word("中状元")]).y_hat;
    let y_mf = r_c4.forward_tokens(&[hippo_c4.lookup_word("李四"), hippo_c4.lookup_word("买新房")]).y_hat;
    let y_hx = r_c4.forward_tokens(&[hippo_c4.lookup_word("韩信"), hippo_c4.lookup_word("被"), hippo_c4.lookup_word("刘邦"), hippo_c4.lookup_word("封为"), hippo_c4.lookup_word("大将军")]).y_hat;
    println!(
        "[C4诚实断路探针] cos(中状元->欢喜, 买新房->开心) = {:.4} | cos(中状元->欢喜, 封大将军->很高兴) = {:.4}",
        cosine(&y_zh, &y_mf),
        cosine(&y_zh, &y_hx)
    );
    println!("  (说明: 没有任何共现桥梁时，纯向量不会瞎扯关联，真实暴露信息论断路!)");

    // ------------------------------------------------------------------------
    // Experiment E: Completely Unknown Garbage Sentence Abstention
    // ------------------------------------------------------------------------
    println!("\n\n--- [实验 E] 全陌生胡编句静默拒答测试 ---");
    let (ans_e1, sc_e1, _, _) = run_diagnostic_query(
        "E1-全未知词胡编句",
        &hippo_ab,
        &r_ab,
        &["火星人", "驾驶", "飞船", "降落", "陨石坑"],
        false,
    );
    let (ans_e2, sc_e2, _, _) = run_diagnostic_query(
        "E2-夹带虚词`被/了`的陌生胡编句",
        &hippo_ab,
        &r_ab,
        &["火星人", "被", "飞船", "降落", "了"],
        false,
    );
    println!(
        "[实验E结论] 全未知词最大得分={:.6} (ans={:?}) | 夹带`被/了`最大得分={:.6} (ans={:?})",
        sc_e1, ans_e1, sc_e2, ans_e2
    );
    assert_eq!(sc_e1, 0.0, "All-OOV query must produce exact 0.0 activation!");

    // ------------------------------------------------------------------------
    // Experiment D: Capacity & Forgetting Frontier (Single 64x64 Block: No-Replay vs Hippo Local Replay)
    // ------------------------------------------------------------------------
    println!("\n\n--- [实验 D] 单块 64x64 容量与防遗忘红线实测 (连续流式灌入 100 组无关分叉 = 200 条新规则) ---");
    run_capacity_forgetting_frontier();
}

impl Hippocampus64 {
    fn clone_minimal(&self) -> Self {
        Self {
            word_to_id: self.word_to_id.clone(),
            id_to_word: self.id_to_word.clone(),
            raw_char_counts: self.raw_char_counts.clone(),
            raw_span_counts: self.raw_span_counts.clone(),
            raw_total_chars: self.raw_total_chars,
            learned_lexicon: self.learned_lexicon.clone(),
            episodes: self.episodes.clone(),
            exact_dedup: self.exact_dedup.clone(),
            word_to_eps: self.word_to_eps.clone(),
            transitions: self.transitions.clone(),
            rel_to_eps: self.rel_to_eps.clone(),
        }
    }
}

fn eval_group_accuracy(
    model: &Reasoner64,
    groups: &[(Vec<usize>, Vec<usize>)],
    neg_pool: &[usize],
) -> (usize, usize, f64) {
    let mut ok = 0usize;
    let mut total_loss = 0.0;
    let mut dummy = GradAccum::zero();
    for (prompt, pos) in groups {
        let opt: Vec<Option<usize>> = prompt.iter().map(|&t| Some(t)).collect();
        let y = model.forward_tokens(&opt).y_hat;
        let top = model.top_k_words(&y, pos.len(), None);
        let hit = top.len() == pos.len()
            && top.iter().all(|(id, sc)| pos.contains(id) && *sc > 0.35);
        if hit {
            ok += 1;
        }
        total_loss += model.group_loss_and_grad(prompt, pos, neg_pool, &mut dummy);
    }
    (ok, groups.len(), total_loss / groups.len().max(1) as f64)
}

fn run_capacity_forgetting_frontier() {
    // Build a shared base (core Han Xin / Liu Bang 4 disambiguation rules) + 100 unrelated 2-way forks.
    let mut hippo = Hippocampus64::new();
    hippo.ingest_tokens(&["韩信", "攻打", "齐国", "后", "被", "刘邦", "封为", "齐王"]);
    hippo.ingest_tokens(&["韩信", "被", "刘邦", "从", "齐王", "封为", "楚王"]);
    hippo.ingest_tokens(&["刘邦", "被", "韩信", "封为", "汉王"]);
    hippo.ingest_tokens(&["韩信", "被", "刘邦", "封为", "齐王"]);
    hippo.ingest_tokens(&["韩信", "被", "刘邦", "封为", "楚王"]);
    let core_ep_ids: Vec<usize> = (0..hippo.episodes.len()).collect();

    let total_stream_groups = 100usize;
    let mut stream_ep_pairs: Vec<[usize; 2]> = Vec::with_capacity(total_stream_groups);
    for g in 0..total_stream_groups {
        let subj = format!("主体{}", g);
        let cond_a = format!("条件A{}", g);
        let cond_b = format!("条件B{}", g);
        let verb = format!("动作{}", g);
        let res_a = format!("结果A{}", g);
        let res_b = format!("结果B{}", g);
        let e1 = match hippo.ingest_tokens(&[&subj, &cond_a, &verb, &res_a]) {
            IngestStatus::NewEpisode { ep_id } => ep_id,
            _ => unreachable!(),
        };
        let e2 = match hippo.ingest_tokens(&[&subj, &cond_b, &verb, &res_b]) {
            IngestStatus::NewEpisode { ep_id } => ep_id,
            _ => unreachable!(),
        };
        stream_ep_pairs.push([e1, e2]);
    }

    let core_groups = hippo.build_dedup_training_groups(&core_ep_ids, false);
    let mut all_stream_groups: Vec<Vec<(Vec<usize>, Vec<usize>)>> = Vec::with_capacity(total_stream_groups);
    for pair in &stream_ep_pairs {
        all_stream_groups.push(hippo.build_dedup_training_groups(pair, false));
    }

    let mut r_noreplay = Reasoner64::new(20261221);
    let mut r_replay = Reasoner64::new(20261221);
    r_noreplay.ensure_vocab(hippo.id_to_word.len());
    r_replay.ensure_vocab(hippo.id_to_word.len());

    // Initial training on core Han Xin/Liu Bang groups
    let core_vocab: Vec<usize> = core_groups
        .iter()
        .flat_map(|(p, t)| p.iter().chain(t.iter()).copied())
        .collect::<FxHashSet<_>>()
        .into_iter()
        .collect();
    r_noreplay.train_groups(&core_groups, &core_vocab, 400, 0.06, 1e-8);
    r_replay = r_noreplay.clone();

    let mut seen_groups: Vec<(Vec<usize>, Vec<usize>)> = core_groups.clone();
    let mut seen_vocab_set: FxHashSet<usize> = core_vocab.iter().copied().collect();
    let mut replay_cursor = 0usize;

    let checkpoints = [10usize, 20, 40, 60, 80, 100];
    println!(
        "{:>6} | {:^24} | {:^24} | {:>10}",
        "新增组",
        "无重放 (核心 / 全旧 / 新)",
        "海马体局部重放(6条)(核/全/新)",
        "单组耗时ms"
    );
    println!("{}", "-".repeat(78));

    let mut total_ms_replay = 0.0f64;
    for g in 0..total_stream_groups {
        let new_grps = &all_stream_groups[g];
        for (p, t) in new_grps {
            for &id in p.iter().chain(t.iter()) {
                seen_vocab_set.insert(id);
            }
        }
        let active_neg_pool: Vec<usize> = {
            let mut v: Vec<usize> = seen_vocab_set.iter().copied().collect();
            v.sort_unstable();
            v
        };

        // Run 1: No replay — train ONLY on the newly arrived 2-way fork
        r_noreplay.train_groups(new_grps, &active_neg_pool, 60, 0.06, 1e-4);

        // Run 2: Hippocampus Local Anchor Replay — pair the new group with ONLY 6 old anchor groups
        // (constant O(1) replay budget, NEVER re-scanning full corpus!).
        let t0 = Instant::now();
        let mut batch: Vec<(Vec<usize>, Vec<usize>)> = new_grps.clone();
        let budget = 6usize.min(seen_groups.len());
        for _ in 0..budget {
            batch.push(seen_groups[replay_cursor % seen_groups.len()].clone());
            replay_cursor += 1;
        }
        // Negative pool for local replay = union of targets/tokens in this local batch + 16 strided old targets
        let mut local_neg_set: FxHashSet<usize> = batch
            .iter()
            .flat_map(|(p, t)| p.iter().chain(t.iter()).copied())
            .collect();
        for k in 0..16.min(active_neg_pool.len()) {
            let idx = (g * 7 + k * 13) % active_neg_pool.len();
            local_neg_set.insert(active_neg_pool[idx]);
        }
        let local_neg: Vec<usize> = local_neg_set.into_iter().collect();
        r_replay.train_groups(&batch, &local_neg, 80, 0.06, 1e-4);
        total_ms_replay += t0.elapsed().as_secs_f64() * 1000.0;

        seen_groups.extend(new_grps.iter().cloned());

        let count = g + 1;
        if checkpoints.contains(&count) {
            let (nr_core_ok, nr_core_n, _) = eval_group_accuracy(&r_noreplay, &core_groups, &active_neg_pool);
            let (nr_all_ok, nr_all_n, _) = eval_group_accuracy(&r_noreplay, &seen_groups, &active_neg_pool);
            let (nr_new_ok, nr_new_n, _) = eval_group_accuracy(&r_noreplay, new_grps, &active_neg_pool);

            let (rp_core_ok, rp_core_n, _) = eval_group_accuracy(&r_replay, &core_groups, &active_neg_pool);
            let (rp_all_ok, rp_all_n, _) = eval_group_accuracy(&r_replay, &seen_groups, &active_neg_pool);
            let (rp_new_ok, rp_new_n, _) = eval_group_accuracy(&r_replay, new_grps, &active_neg_pool);

            println!(
                "{:>6} | {:>2}/{} | {:>5.1}% | {:>2}/{}   | {:>2}/{} | {:>5.1}% | {:>2}/{}         | {:>8.2}ms",
                count,
                nr_core_ok,
                nr_core_n,
                100.0 * nr_all_ok as f64 / nr_all_n as f64,
                nr_new_ok,
                nr_new_n,
                rp_core_ok,
                rp_core_n,
                100.0 * rp_all_ok as f64 / rp_all_n as f64,
                rp_new_ok,
                rp_new_n,
                total_ms_replay / count as f64,
            );
        }
    }
}


// ============================================================================
// Multi-Block 64x64 Architecture: Automatic Saturation Rollback, 0-Bit Freeze,
// Warm-Start Child Spawn, Sparse Block Wakeup, and Cross-Block Bracket Relay!
// ============================================================================

struct ReasonerBlock64 {
    id: usize,
    model: Reasoner64,
    frozen: bool,
    freeze_checksum: u64,
    owned_groups: Vec<(Vec<usize>, Vec<usize>)>,
    owned_words: FxHashSet<usize>,
    replay_cursor: usize,
}

impl ReasonerBlock64 {
    fn new(id: usize, model: Reasoner64) -> Self {
        Self {
            id,
            model,
            frozen: false,
            freeze_checksum: 0,
            owned_groups: Vec::new(),
            owned_words: FxHashSet::default(),
            replay_cursor: 0,
        }
    }

    fn freeze(&mut self) {
        self.frozen = true;
        self.freeze_checksum = self.model.bit_checksum();
    }

    fn verify_frozen_zero_bit(&self) -> bool {
        !self.frozen || self.model.bit_checksum() == self.freeze_checksum
    }

    /// Filter prompt tokens to words actually learned by this block (unlearned words = strict OOV None).
    fn mask_for_block(&self, prompt: &[Option<usize>]) -> Vec<Option<usize>> {
        prompt
            .iter()
            .map(|&opt| match opt {
                Some(id) if self.owned_words.contains(&id) => Some(id),
                _ => None,
            })
            .collect()
    }

    fn forward_for_block(&self, prompt: &[Option<usize>]) -> ForwardCache {
        let masked = self.mask_for_block(prompt);
        self.model.forward_tokens(&masked)
    }

    fn record_owned(&mut self, groups: &[(Vec<usize>, Vec<usize>)]) {
        for (p, t) in groups {
            if !self.owned_groups.iter().any(|(ep, _)| ep == p) {
                self.owned_groups.push((p.clone(), t.clone()));
            }
            for &id in p.iter().chain(t.iter()) {
                self.owned_words.insert(id);
            }
        }
    }
}

struct MultiBlockReasoner64 {
    blocks: Vec<ReasonerBlock64>,
    warm_start_children: bool,
    base_seed: u64,
}

impl MultiBlockReasoner64 {
    fn new(seed: u64, warm_start_children: bool) -> Self {
        Self {
            blocks: vec![ReasonerBlock64::new(0, Reasoner64::new(seed))],
            warm_start_children,
            base_seed: seed,
        }
    }

    /// Stream a new group into the active block with 6-anchor local Hippocampus replay.
    /// If saturation or V-conflict causes retention to dip below `min_retention` (e.g. 0.95)
    /// OR new groups fail, rollback the active block, 0-bit freeze it, and spawn Block #(k+1)!
    fn stream_learn_group(
        &mut self,
        new_grps: &[(Vec<usize>, Vec<usize>)],
        vocab_size: usize,
        min_retention: f64,
    ) -> (usize, bool) {
        let active_idx = self.blocks.len() - 1;
        {
            let active = &mut self.blocks[active_idx];
            active.model.ensure_vocab(vocab_size);
        }

        // First group in an empty block: train directly without freeze check
        if self.blocks[active_idx].owned_groups.is_empty() {
            let active = &mut self.blocks[active_idx];
            let mut neg_set: FxHashSet<usize> = new_grps
                .iter()
                .flat_map(|(p, t)| p.iter().chain(t.iter()).copied())
                .collect();
            for &w in &active.owned_words {
                neg_set.insert(w);
            }
            let neg_pool: Vec<usize> = neg_set.into_iter().collect();
            active.model.train_groups(new_grps, &neg_pool, 300, 0.06, 1e-6);
            active.record_owned(new_grps);
            return (active.id, false);
        }

        // Snapshot before trying to absorb `new_grps`
        let backup_model = self.blocks[active_idx].model.clone();
        let backup_cursor = self.blocks[active_idx].replay_cursor;

        // Build local replay batch: new_grps + up to 6 old anchors from this block
        let mut batch: Vec<(Vec<usize>, Vec<usize>)> = new_grps.to_vec();
        {
            let active = &mut self.blocks[active_idx];
            let budget = 6usize.min(active.owned_groups.len());
            for _ in 0..budget {
                let idx = active.replay_cursor % active.owned_groups.len();
                batch.push(active.owned_groups[idx].clone());
                active.replay_cursor += 1;
            }
            let mut neg_set: FxHashSet<usize> = batch
                .iter()
                .flat_map(|(p, t)| p.iter().chain(t.iter()).copied())
                .collect();
            // Add strided negatives from this block's own vocabulary
            let owned_vec: Vec<usize> = active.owned_words.iter().copied().collect();
            for k in 0..16.min(owned_vec.len()) {
                let idx = (active.replay_cursor * 7 + k * 13) % owned_vec.len();
                neg_set.insert(owned_vec[idx]);
            }
            let neg_pool: Vec<usize> = neg_set.into_iter().collect();
            active.model.train_groups(&batch, &neg_pool, 90, 0.06, 1e-4);
        }

        // Audit retention on ALL owned groups in the active block + accuracy on new_grps
        let (old_ok, old_n, new_ok, new_n) = {
            let active = &self.blocks[active_idx];
            let neg_pool: Vec<usize> = active.owned_words.iter().copied().collect();
            let (oo, on, _) = eval_group_accuracy(&active.model, &active.owned_groups, &neg_pool);
            let (no, nn, _) = eval_group_accuracy(&active.model, new_grps, &neg_pool);
            (oo, on, no, nn)
        };
        let retention = old_ok as f64 / old_n.max(1) as f64;

        if new_ok == new_n && retention >= min_retention {
            self.blocks[active_idx].record_owned(new_grps);
            (self.blocks[active_idx].id, false)
        } else {
            // Saturation or conflict hit -> ROLLBACK, 0-bit FREEZE, SPAWN new 64x64 block!
            let new_id = self.blocks.len();
            let child_seed = self.base_seed.wrapping_add((new_id as u64) * 104_729);
            let warm_start = self.warm_start_children;
            let mut child_model = {
                let active = &mut self.blocks[active_idx];
                active.model = backup_model;
                active.replay_cursor = backup_cursor;
                active.freeze();
                active.model.spawn_child(child_seed, warm_start)
            };
            child_model.ensure_vocab(vocab_size);
            let neg_pool: Vec<usize> = new_grps
                .iter()
                .flat_map(|(p, t)| p.iter().chain(t.iter()).copied())
                .collect::<FxHashSet<_>>()
                .into_iter()
                .collect();
            child_model.train_groups(new_grps, &neg_pool, 260, 0.06, 1e-5);

            let mut child_block = ReasonerBlock64::new(new_id, child_model);
            child_block.record_owned(new_grps);
            self.blocks.push(child_block);
            (new_id, true)
        }
    }

    /// Sparse wakeup across blocks: only wake blocks sharing >= 1 known word with `prompt`.
    /// Pick winning block by strongest sparse ReLU² target resonance (zero averaging, zero Softmax!).
    fn query_blocks(
        &self,
        prompt: &[Option<usize>],
        exclude_block: Option<usize>,
    ) -> Option<(usize, usize, f64, ForwardCache)> {
        let mut best: Option<(usize, usize, f64, ForwardCache)> = None;
        for blk in &self.blocks {
            if exclude_block == Some(blk.id) {
                continue;
            }
            let has_overlap = prompt
                .iter()
                .any(|opt| opt.map(|id| blk.owned_words.contains(&id)).unwrap_or(false));
            if !has_overlap {
                continue;
            }
            let cache = blk.forward_for_block(prompt);
            // Restrict candidate scoring to words owned by this block so untouched embeddings don't leak
            let owned_pool: Vec<usize> = blk.owned_words.iter().copied().collect();
            let top = blk.model.top_k_words(&cache.y_hat, 1, Some(&owned_pool));
            if let Some(&(cand_id, sc)) = top.first() {
                if best.as_ref().map_or(true, |b| sc > b.2) {
                    best = Some((blk.id, cand_id, sc, cache));
                }
            }
        }
        best
    }

    /// Evaluate accuracy across ALL seen groups using sparse multi-block routing.
    fn eval_all_groups(&self, groups: &[(Vec<usize>, Vec<usize>)]) -> (usize, usize) {
        let mut ok = 0usize;
        for (prompt, pos) in groups {
            let opt: Vec<Option<usize>> = prompt.iter().map(|&t| Some(t)).collect();
            if let Some((blk_id, _, _, cache)) = self.query_blocks(&opt, None) {
                let blk = &self.blocks[blk_id];
                let owned_pool: Vec<usize> = blk.owned_words.iter().copied().collect();
                let top = blk.model.top_k_words(&cache.y_hat, pos.len(), Some(&owned_pool));
                let hit = top.len() == pos.len()
                    && top.iter().all(|(id, sc)| pos.contains(id) && *sc > 0.35);
                if hit {
                    ok += 1;
                }
            }
        }
        (ok, groups.len())
    }
}

// ============================================================================
// Experiment F: Multi-Block 64x64 Auto-Freeze Expansion Across 120 Groups (240 Rules)
// ============================================================================
#[test]
fn exp_f_multiblock_auto_freeze_and_expansion() {
    println!("\n####################################################################");
    println!("#  [实验 F] 多块 64x64 撞红线自动冻结扩容 (120 组 = 240 条分叉规则) #");
    println!("####################################################################");

    let mut hippo = Hippocampus64::new();
    hippo.ingest_tokens(&["韩信", "攻打", "齐国", "后", "被", "刘邦", "封为", "齐王"]);
    hippo.ingest_tokens(&["韩信", "被", "刘邦", "从", "齐王", "封为", "楚王"]);
    hippo.ingest_tokens(&["刘邦", "被", "韩信", "封为", "汉王"]);
    hippo.ingest_tokens(&["韩信", "被", "刘邦", "封为", "齐王"]);
    hippo.ingest_tokens(&["韩信", "被", "刘邦", "封为", "楚王"]);
    let core_ep_ids: Vec<usize> = (0..hippo.episodes.len()).collect();

    let total_groups = 120usize;
    let mut stream_pairs = Vec::with_capacity(total_groups);
    for g in 0..total_groups {
        let subj = format!("主体{}", g);
        let ca = format!("条件A{}", g);
        let cb = format!("条件B{}", g);
        let verb = format!("动作{}", g);
        let ra = format!("结果A{}", g);
        let rb = format!("结果B{}", g);
        let e1 = match hippo.ingest_tokens(&[&subj, &ca, &verb, &ra]) {
            IngestStatus::NewEpisode { ep_id } => ep_id,
            _ => unreachable!(),
        };
        let e2 = match hippo.ingest_tokens(&[&subj, &cb, &verb, &rb]) {
            IngestStatus::NewEpisode { ep_id } => ep_id,
            _ => unreachable!(),
        };
        stream_pairs.push([e1, e2]);
    }

    let core_groups = hippo.build_dedup_training_groups(&core_ep_ids, false);
    let mut mb = MultiBlockReasoner64::new(20261230, true);
    let vocab_n = hippo.id_to_word.len();

    // Teach core Han Xin / Liu Bang rules into Block #0 first
    mb.stream_learn_group(&core_groups, vocab_n, 1.0);
    let mut all_seen = core_groups.clone();

    let t_start = Instant::now();
    for (g, pair) in stream_pairs.iter().enumerate() {
        let new_grps = hippo.build_dedup_training_groups(pair, false);
        // Strict zero-degradation trigger (1.0): the moment ANY existing rule in the active block
        // degrades, rollback and 0-bit freeze immediately before spawning the next 64x64 block!
        let (blk_id, spawned) = mb.stream_learn_group(&new_grps, vocab_n, 1.0);
        if spawned {
            let prev = &mb.blocks[blk_id - 1];
            println!(
                "  [触发冻结扩容 @ 第 {:>3} 组] 块#{} 满载 ({} 条规则) -> 回滚并 0-bit 冻结 (checksum={:#018x}) -> 诞生 块#{}",
                g + 1,
                prev.id,
                prev.owned_groups.len(),
                prev.freeze_checksum,
                blk_id
            );
        }
        all_seen.extend(new_grps);
    }
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // Verify 0-bit immutability of every frozen block
    let mut frozen_count = 0usize;
    for blk in &mb.blocks {
        assert!(
            blk.verify_frozen_zero_bit(),
            "Frozen block #{} mutated!",
            blk.id
        );
        if blk.frozen {
            frozen_count += 1;
        }
    }

    let (core_ok, core_n) = mb.eval_all_groups(&core_groups);
    let (all_ok, all_n) = mb.eval_all_groups(&all_seen);
    println!(
        "\n[实验 F 总结] 120 组(240条新规则 + 4核心) 仅长出 {} 块 64x64 (其中 {} 块 0-bit 冻结完好) | 总耗时={:.1}ms ({:.2}ms/组)",
        mb.blocks.len(),
        frozen_count,
        elapsed_ms,
        elapsed_ms / total_groups as f64
    );
    for blk in &mb.blocks {
        println!(
            "  - Block #{} | 状态={} | 掌握规则数={} | 词数={} | 0-bit校验={}",
            blk.id,
            if blk.frozen { "FROZEN" } else { "ACTIVE" },
            blk.owned_groups.len(),
            blk.owned_words.len(),
            if blk.verify_frozen_zero_bit() { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "[实验 F 验收] 核心题={}/{} | 全库总保留率={}/{} ({:.1}%)",
        core_ok,
        core_n,
        all_ok,
        all_n,
        100.0 * all_ok as f64 / all_n as f64
    );
    assert_eq!(core_ok, core_n, "Core Han Xin/Liu Bang rules must remain 100% intact!");
    assert!(
        (all_ok as f64 / all_n as f64) >= 0.95,
        "Multi-block 64x64 must keep >= 95% overall retention across 244 rules!"
    );
}

// ============================================================================
// Experiment G: Warm-Start E1 Copy vs Random Init Ablation + Cross-Block 2-Hop Bracket Relay!
// ============================================================================
#[test]
fn exp_g_warm_start_ablation_and_cross_block_relay() {
    println!("\n####################################################################");
    println!("#  [实验 G] E1热启动 vs 随机初始化对照 + 跨块括号化简两跳接力      #");
    println!("####################################################################");

    let mut hippo = Hippocampus64::new();
    // Block #0 lessons (frozen domain knowledge)
    let b0_sents: &[&[&str]] = &[
        &["韩信", "被", "刘邦", "封为", "大将军", "很高兴"],
        &["彭越", "被", "汉王", "封为", "大将军", "很高兴"],
        &["小王", "从", "学徒", "升为", "掌柜", "很高兴"],
        &["小张", "从", "项目经理", "被", "裁员", "很沮丧"],
        &["老周", "从", "组长", "被", "裁员", "很沮丧"],
        &["小李", "从", "主管", "降职", "为", "专员", "很沮丧"],
    ];
    let mut b0_eps = Vec::new();
    for s in b0_sents {
        if let IngestStatus::NewEpisode { ep_id } = hippo.ingest_tokens(s) {
            b0_eps.push(ep_id);
        }
    }

    // Block #1 lessons (brand-new bridging facts learned AFTER Block #0 is 0-bit frozen!)
    let b1_sents: &[&[&str]] = &[
        &["老赵", "被", "提拔", "为", "掌柜"],
        &["老孙", "被", "贬职", "为", "专员"],
        &["小周", "被", "破格", "晋升", "为", "大将军"],
        &["小吴", "遭遇", "末位淘汰", "等于", "裁员"],
    ];
    let mut b1_eps = Vec::new();
    for s in b1_sents {
        if let IngestStatus::NewEpisode { ep_id } = hippo.ingest_tokens(s) {
            b1_eps.push(ep_id);
        }
    }

    let vocab_n = hippo.id_to_word.len();

    // Train & 0-bit FREEZE Block #0
    let mut blk0_model = Reasoner64::new(20261231);
    blk0_model.ensure_vocab(vocab_n);
    let base_b0_groups = hippo.build_dedup_training_groups(&b0_eps, false);
    let mut b0_groups = base_b0_groups.clone();
    // Mirror laws (ZERO hardcoded words): unambiguous decisive anchors stand on their own,
    // cross-outcome ambiguous glue tokens stay silent alone!
    b0_groups.extend(hippo.build_auto_decisive_anchor_groups(&base_b0_groups));
    b0_groups.extend(hippo.build_auto_ambiguity_silence_groups(&base_b0_groups));
    let b0_words: FxHashSet<usize> = b0_eps
        .iter()
        .flat_map(|&eid| hippo.episodes[eid].tokens.iter().copied())
        .collect();
    let b0_neg: Vec<usize> = b0_words.iter().copied().collect();
    blk0_model.train_groups(&b0_groups, &b0_neg, 1200, 0.06, 1e-8);

    let mut blk0 = ReasonerBlock64::new(0, blk0_model);
    blk0.record_owned(&hippo.build_dedup_training_groups(&b0_eps, false));
    blk0.freeze();
    println!(
        "[Block #0] 已学习 6 条基础领域句并 0-bit 冻结 (checksum={:#018x})",
        blk0.freeze_checksum
    );

    // Prepare Block #1 training groups (including auto-decisive anchors & auto-ambiguity silence)
    let base_b1_groups = hippo.build_dedup_training_groups(&b1_eps, false);
    let mut b1_groups = base_b1_groups.clone();
    b1_groups.extend(hippo.build_auto_decisive_anchor_groups(&base_b1_groups));
    b1_groups.extend(hippo.build_auto_ambiguity_silence_groups(&base_b1_groups));
    let b1_words: FxHashSet<usize> = b1_eps
        .iter()
        .flat_map(|&eid| hippo.episodes[eid].tokens.iter().copied())
        .collect();
    let b1_neg: Vec<usize> = b1_words.iter().copied().collect();

    // ---- Controlled Ablation G1: Warm-Start E1 Copy vs Pure Random Init ----
    let mut blk1_warm = blk0.model.spawn_child(20261232, true);
    let mut blk1_rand = blk0.model.spawn_child(20261232, false);

    // Measure convergence at fixed checkpoints (50, 150, 300, 600 steps)
    println!("\n--- [G1 对照] 块#1 用 E1复制热启动 vs 纯随机初始化 收敛对比 ---");
    for &steps in &[50usize, 100, 150, 300] {
        let (_, lw) = blk1_warm.train_groups(&b1_groups, &b1_neg, steps, 0.06, 1e-9);
        let (_, lr) = blk1_rand.train_groups(&b1_groups, &b1_neg, steps, 0.06, 1e-9);
        let mut cos_sum = 0.0;
        let shared = ["掌柜", "专员", "大将军", "裁员"];
        for w in &shared {
            let id = hippo.lookup_word(w).unwrap();
            cos_sum += cosine(&blk1_warm.embeddings[id], &blk0.model.embeddings[id]);
        }
        println!(
            "  +{}步 | 热启动Loss={:.5} | 随机初始化Loss={:.5} | 共享词与冻结块#0平均余弦={:.4}",
            steps,
            lw,
            lr,
            cos_sum / shared.len() as f64
        );
    }

    let mut blk1 = ReasonerBlock64::new(1, blk1_warm);
    blk1.record_owned(&hippo.build_dedup_training_groups(&b1_eps, false));

    let mb = MultiBlockReasoner64 {
        blocks: vec![blk0, blk1],
        warm_start_children: true,
        base_seed: 20261231,
    };

    // ---- Hard Test G2: Cross-Block Bracket-Simplification 2-Hop Relay (Block #1 -> Frozen Block #0!) ----
    println!("\n--- [G2 硬测] 跨块两跳接力 (新块#1 -> 括号化简 -> 0-bit冻结旧块#0, 零SO(3)桥!) ---");
    let relay_cases: &[(&str, &[&str], &str, &str)] = &[
        ("G2a-提拔跨块", &["陈五", "被", "提拔", "为", "经理"], "掌柜", "很高兴"),
        ("G2b-贬职跨块", &["吴八", "被", "贬职", "为", "实习生"], "专员", "很沮丧"),
        ("G2c-破格晋升跨块", &["赵云", "被", "破格", "晋升", "为", "统帅"], "大将军", "很高兴"),
        ("G2d-末位淘汰跨块", &["钱七", "遭遇", "末位淘汰", "等于", "待岗"], "裁员", "很沮丧"),
    ];

    let mut hop1_ok = 0usize;
    let mut hop2_ok = 0usize;
    for &(name, prompt_words, exp_h1, exp_h2) in relay_cases {
        let opt_ids: Vec<Option<usize>> = prompt_words.iter().map(|w| hippo.lookup_word(w)).collect();
        // Hop-1 across all blocks
        let (b1_id, h1_tok, h1_sc, _) = mb
            .query_blocks(&opt_ids, None)
            .expect("Hop-1 must wake a block");
        let h1_word = hippo.word_str(h1_tok);
        if h1_word == exp_h1 {
            hop1_ok += 1;
        }

        // Leave-One-Out inside winning block to compute spent bracket
        let win_blk = &mb.blocks[b1_id];
        let masked_h1 = win_blk.mask_for_block(&opt_ids);
        let loo = win_blk.model.leave_one_out_probe(&masked_h1, h1_tok);
        let max_d = loo.first().map(|x| x.2).unwrap_or(0.0);
        let thresh = (0.20 * max_d).max(0.04);
        let spent: FxHashSet<usize> = loo
            .iter()
            .filter(|&&(_, opt, d)| opt.is_some() && d >= thresh)
            .map(|&(pos, _, _)| pos)
            .collect();

        // Bracket reduction: consume spent trigger span, replace with deduced anchor `h1_tok`
        let mut hop2_ids: Vec<Option<usize>> = Vec::new();
        let mut hop2_fmt: Vec<String> = Vec::new();
        let mut inserted = false;
        for (pos, &tok) in opt_ids.iter().enumerate() {
            if spent.contains(&pos) {
                if !inserted {
                    hop2_ids.push(Some(h1_tok));
                    hop2_fmt.push(format!("[=>{}]", h1_word));
                    inserted = true;
                }
            } else {
                hop2_ids.push(tok);
                hop2_fmt.push(
                    tok.map(|id| hippo.word_str(id).to_string())
                        .unwrap_or_else(|| format!("{}(OOV)", prompt_words[pos])),
                );
            }
        }
        if !inserted {
            hop2_ids.push(Some(h1_tok));
            hop2_fmt.push(format!("[=>{}]", h1_word));
        }

        // Hop-2 wakes across blocks (including Frozen Block #0!)
        let hop2_hit = mb.query_blocks(&hop2_ids, Some(b1_id));
        let (b2_id, h2_word, h2_sc) = match hop2_hit {
            Some((bid, tid, sc, _)) => (bid, hippo.word_str(tid), sc),
            None => (999, "<NONE>", 0.0),
        };
        if h2_word == exp_h2 && h2_sc > 0.05 {
            hop2_ok += 1;
        }
        println!(
            "  [{}] Hop-1(块#{}) -> {}({:.3}) | 括号化简={:?} | Hop-2(冻结块#{}) -> {}({:.3}) [期望: {}->{}]",
            name, b1_id, h1_word, h1_sc, hop2_fmt, b2_id, h2_word, h2_sc, exp_h1, exp_h2
        );
    }

    assert!(
        mb.blocks[0].verify_frozen_zero_bit(),
        "Frozen Block #0 must stay 0-bit untouched!"
    );
    println!(
        "[实验 G 验收] Hop-1={}/{} | 跨块Hop-2={}/{} | 冻结块#0 0-bit校验=PASS",
        hop1_ok,
        relay_cases.len(),
        hop2_ok,
        relay_cases.len()
    );
    assert_eq!(hop1_ok, relay_cases.len());
    assert_eq!(hop2_ok, relay_cases.len());
}

// ============================================================================
// Experiment H: Hard Anti-Amnesia Bracket Test ("比残差高级，也绝不丢外层条件!")
//   BOTH sentences land on the EXACT SAME intermediate word `掌柜`,
//   but the UNSPENT outside context (`从 学徒` vs `从 东家`) flips the final outcome!
// ============================================================================
#[test]
fn exp_h_anti_amnesia_bracket_simplification() {
    println!("\n####################################################################");
    println!("#  [实验 H] 防失忆硬考题: 同落`掌柜`，括号外前提(`学徒`vs`东家`)翻转结局 #");
    println!("####################################################################");

    let mut hippo = Hippocampus64::new();
    let sents: &[&[&str]] = &[
        // Notice: BOTH end at `掌柜` before emotion!
        &["小王", "从", "学徒", "升为", "掌柜", "很高兴"],
        &["老张", "从", "东家", "贬为", "掌柜", "很沮丧"],
        &["小刘", "从", "学徒", "当上", "掌柜", "很高兴"],
        &["老李", "从", "东家", "落为", "掌柜", "很沮丧"],
        // Bridging Hop-1 verbs (NEVER mention emotion!)
        &["老赵", "被", "提拔", "为", "掌柜"],
        &["老钱", "被", "降格", "为", "掌柜"],
    ];
    for s in sents {
        hippo.ingest_tokens(s);
    }

    let mut r = Reasoner64::new(20261233);
    r.ensure_vocab(hippo.id_to_word.len());
    let ep_ids: Vec<usize> = (0..hippo.episodes.len()).collect();
    let neg_pool: Vec<usize> = (0..hippo.id_to_word.len()).collect();
    let base_groups_h = hippo.build_dedup_training_groups(&ep_ids, true);
    let mut groups = base_groups_h.clone();
    groups.extend(hippo.build_auto_decisive_anchor_groups(&base_groups_h));
    groups.extend(hippo.build_auto_ambiguity_silence_groups(&base_groups_h));
    let (steps, loss) = r.train_groups(&groups, &neg_pool, 1500, 0.05, 1e-8);
    println!("[实验 H 训练] groups={} steps={} final_loss={:.4e}", groups.len(), steps, loss);

    // Blind Test H1 & H2: BOTH pass through Hop-1 = `掌柜`!
    let cases: &[(&str, &[&str], &str)] = &[
        ("H1-学徒提拔", &["陈五", "从", "学徒", "被", "提拔", "为", "经理"], "很高兴"),
        ("H2-东家降格", &["周六", "从", "东家", "被", "降格", "为", "顾问"], "很沮丧"),
    ];

    let mut bracket_ok = 0usize;
    for &(label, prompt_words, exp_emo) in cases {
        let opt_ids: Vec<Option<usize>> = prompt_words.iter().map(|w| hippo.lookup_word(w)).collect();
        let c1 = r.forward_tokens(&opt_ids);
        let top1 = r.top_k_words(&c1.y_hat, 3, None);
        let (mid_id, mid_sc) = top1[0];
        let mid_word = hippo.word_str(mid_id);

        // Clean Bracket Boundary: ask Hippocampus's OWN transition graph for the longest contiguous
        // sub-span `prompt[a..=b]` (len 4 -> 1) that directly predicts `mid_id` (e.g. `[被 提拔 为] -> 掌柜`),
        // falling back to Reasoner64's contiguous scoring span only if no memorized cue exists!
        // ZERO hardcoded words — purely Hippocampus + Reasoner64 working together!
        let n_tok = opt_ids.len();
        let mut found_span: Option<(usize, usize)> = None;
        'hippo_cue: for len in (1..=4.min(n_tok)).rev() {
            for a in (0..=(n_tok - len)).rev() {
                let b = a + len - 1;
                let mut cue = Vec::with_capacity(len);
                let mut all_known = true;
                for &opt in &opt_ids[a..=b] {
                    if let Some(id) = opt {
                        cue.push(id);
                    } else {
                        all_known = false;
                        break;
                    }
                }
                if !all_known {
                    continue;
                }
                if let Some(next_map) = hippo.transitions.get(&cue) {
                    if next_map.contains_key(&mid_id) {
                        found_span = Some((a, b));
                        break 'hippo_cue;
                    }
                }
            }
        }
        let (span_a, span_b) = found_span.unwrap_or_else(|| {
            let mut best = (n_tok - 1, n_tok - 1, -1e9f64);
            for len in 1..=3.min(n_tok) {
                for a in 0..=(n_tok - len) {
                    let b = a + len - 1;
                    if opt_ids[a].is_none() || opt_ids[b].is_none() {
                        continue;
                    }
                    let sc = r.score_word(&r.forward_tokens(&opt_ids[a..=b]).y_hat, mid_id);
                    if sc > best.2 {
                        best = (a, b, sc);
                    }
                }
            }
            (best.0, best.1)
        });

        let mut bracket_ids = Vec::new();
        let mut bracket_fmt = Vec::new();
        let mut spent_fmt = Vec::new();
        for pos in 0..n_tok {
            if pos >= span_a && pos <= span_b {
                spent_fmt.push(prompt_words[pos]);
                if pos == span_a {
                    bracket_ids.push(Some(mid_id));
                    bracket_fmt.push(format!("[=>{}]", mid_word));
                }
            } else {
                bracket_ids.push(opt_ids[pos]);
                bracket_fmt.push(prompt_words[pos].to_string());
            }
        }

        // Compare 3 Hop-2 strategies side-by-side:
        // (1) Bracket-Simplification (ours: consume spent span, keep outside `从 学徒`/`从 东家`!)
        let c2_bracket = r.forward_tokens(&bracket_ids);
        let id_happy = hippo.lookup_word("很高兴").unwrap();
        let id_sad = hippo.lookup_word("很沮丧").unwrap();
        let br_h = r.score_word(&c2_bracket.y_hat, id_happy);
        let br_s = r.score_word(&c2_bracket.y_hat, id_sad);
        let br_top = r.top_k_words(&c2_bracket.y_hat, 1, None)[0];

        // (2) Naive Drop-All (throw away everything except `[掌柜]` -> amnesia!)
        let c2_drop = r.forward_tokens(&[Some(mid_id)]);
        let dr_h = r.score_word(&c2_drop.y_hat, id_happy);
        let dr_s = r.score_word(&c2_drop.y_hat, id_sad);

        // (3) Naive Append (drag old spent span `[被 提拔 为]` along -> shouting!)
        let mut app_ids = opt_ids.clone();
        app_ids.push(Some(mid_id));
        let c2_app = r.forward_tokens(&app_ids);
        let ap_top = r.top_k_words(&c2_app.y_hat, 1, None)[0];
        let ap_h = r.score_word(&c2_app.y_hat, id_happy);
        let ap_s = r.score_word(&c2_app.y_hat, id_sad);

        let br_win = if br_h > br_s { "很高兴" } else { "很沮丧" };
        if br_win == exp_emo && hippo.word_str(br_top.0) == exp_emo {
            bracket_ok += 1;
        }
        println!("\n  [{}] 原句={:?}", label, prompt_words);
        println!("    Hop-1 -> {}({:.3}) | 消费括号={:?} -> 化简输入={:?}", mid_word, mid_sc, spent_fmt, bracket_fmt);
        println!(
            "    (1) 括号化简(留外层): Top1={}({:.3}) | 高兴={:.3} vs 沮丧={:.3}",
            hippo.word_str(br_top.0), br_top.1, br_h, br_s
        );
        println!(
            "    (2) 全扔光只留[掌柜]: 高兴={:.3} vs 沮丧={:.3}  (失忆对照!)",
            dr_h, dr_s
        );
        println!(
            "    (3) 硬拼原句尾巴:     Top1={}({:.3}) | 高兴={:.3} vs 沮丧={:.3}",
            hippo.word_str(ap_top.0), ap_top.1, ap_h, ap_s
        );
    }
    println!("\n[实验 H 验收] 括号化简防失忆通过 = {}/{}", bracket_ok, cases.len());
    assert_eq!(bracket_ok, cases.len(), "Bracket simplification must preserve outside premise and flip outcome!");
}

// ============================================================================
// Experiment I: Zero-Training 1-Shot Open-Vocab OOV Grounding (`总监` / `杂役`)
// ============================================================================
#[test]
fn exp_i_one_shot_oov_grounding() {
    println!("\n####################################################################");
    println!("#  [实验 I] 动态开放词表: 零训练1步生词落位 (`总监` / `杂役`)      #");
    println!("####################################################################");

    let mut hippo = Hippocampus64::new();
    let sents: &[&[&str]] = &[
        &["小王", "从", "学徒", "升为", "掌柜", "很高兴"],
        &["韩信", "被", "刘邦", "封为", "大将军", "很高兴"],
        &["小李", "从", "主管", "降职", "为", "专员", "很沮丧"],
        &["小张", "从", "项目经理", "被", "裁员", "很沮丧"],
        &["老赵", "被", "提拔", "为", "掌柜"],
        &["老孙", "被", "贬职", "为", "专员"],
    ];
    for s in sents {
        hippo.ingest_tokens(s);
    }

    let mut r = Reasoner64::new(20261234);
    r.ensure_vocab(hippo.id_to_word.len());
    let ep_ids: Vec<usize> = (0..hippo.episodes.len()).collect();
    let neg_pool: Vec<usize> = (0..hippo.id_to_word.len()).collect();
    let base_groups_i = hippo.build_dedup_training_groups(&ep_ids, true);
    let mut groups = base_groups_i.clone();
    groups.extend(hippo.build_auto_decisive_anchor_groups(&base_groups_i));
    groups.extend(hippo.build_auto_ambiguity_silence_groups(&base_groups_i));
    r.train_groups(&groups, &neg_pool, 1400, 0.05, 1e-8);

    // Freeze ALL matrices (`W_self, W_L, W_R, b_1, M_2`) — record checksum of matrices before OOV grounding!
    let orig_m2 = r.m_2;
    let orig_ws = r.w_self;

    // 1. Dynamically add brand-new OOV word `总监` seen ONLY in `陈五 被 提拔 为 总监` (ZERO backprop!)
    let id_zongjian = hippo.intern_word("总监");
    let ctx_pos: Vec<Option<usize>> = ["陈五", "被", "提拔", "为"]
        .iter()
        .map(|w| hippo.lookup_word(w))
        .collect();
    r.ground_oov_word_from_context(id_zongjian, &ctx_pos);

    // 2. Dynamically add brand-new OOV word `杂役` seen ONLY in `吴八 被 贬职 为 杂役` (ZERO backprop!)
    let id_zayi = hippo.intern_word("杂役");
    let ctx_neg: Vec<Option<usize>> = ["吴八", "被", "贬职", "为"]
        .iter()
        .map(|w| hippo.lookup_word(w))
        .collect();
    r.ground_oov_word_from_context(id_zayi, &ctx_neg);

    assert_eq!(r.m_2, orig_m2, "1-shot OOV grounding must NOT modify matrices!");
    assert_eq!(r.w_self, orig_ws, "1-shot OOV grounding must NOT modify matrices!");

    let id_zhanggui = hippo.lookup_word("掌柜").unwrap();
    let id_zhuanyuan = hippo.lookup_word("专员").unwrap();
    let cos_zj_zg = cosine(&r.embeddings[id_zongjian], &r.embeddings[id_zhanggui]);
    let cos_zy_zy = cosine(&r.embeddings[id_zayi], &r.embeddings[id_zhuanyuan]);
    println!(
        "[零训练落位几何] cos(新词`总监`, `掌柜`) = {:.4} | cos(新词`杂役`, `专员`) = {:.4}",
        cos_zj_zg, cos_zy_zy
    );

    // Immediately query brand-new sentences using `总监` and `杂役` (WITHOUT `提拔`/`贬职`/`掌柜`/`专员`!)
    let q_pos: Vec<Option<usize>> = ["小王", "从", "学徒", "升为", "总监"]
        .iter()
        .map(|w| hippo.lookup_word(w))
        .collect();
    let q_neg: Vec<Option<usize>> = ["小李", "从", "主管", "降职", "为", "杂役"]
        .iter()
        .map(|w| hippo.lookup_word(w))
        .collect();
    let q_pos_lone: Vec<Option<usize>> = ["小刘", "当上", "总监"]
        .iter()
        .map(|w| hippo.lookup_word(w))
        .collect();
    let q_neg_lone: Vec<Option<usize>> = ["小周", "沦为", "杂役"]
        .iter()
        .map(|w| hippo.lookup_word(w))
        .collect();

    let id_happy = hippo.lookup_word("很高兴").unwrap();
    let id_sad = hippo.lookup_word("很沮丧").unwrap();

    for (name, q, exp) in &[
        ("I1-新词代入句(学徒升为总监)", &q_pos, "很高兴"),
        ("I2-新词代入句(主管降职为杂役)", &q_neg, "很沮丧"),
        ("I3-全OOV新句仅凭新词(小刘当上总监)", &q_pos_lone, "很高兴"),
        ("I4-全OOV新句仅凭新词(小周沦为杂役)", &q_neg_lone, "很沮丧"),
    ] {
        let c = r.forward_tokens(q);
        let sh = r.score_word(&c.y_hat, id_happy);
        let ss = r.score_word(&c.y_hat, id_sad);
        let top = r.top_k_words(&c.y_hat, 3, None);
        let top_s: Vec<String> = top
            .iter()
            .map(|&(id, sc)| format!("{}({:.3})", hippo.word_str(id), sc))
            .collect();
        println!(
            "  [{}] Top3={} | 高兴={:.3} vs 沮丧={:.3} [期望:{}]",
            name,
            top_s.join(", "),
            sh,
            ss,
            exp
        );
    }

    assert!(cos_zj_zg > 0.45, "OOV `总监` should land near `掌柜` (got {})!", cos_zj_zg);
    assert!(cos_zy_zy > 0.45, "OOV `杂役` should land near `专员` (got {})!", cos_zy_zy);
    let c_p = r.forward_tokens(&q_pos);
    let c_n = r.forward_tokens(&q_neg);
    let c_pl = r.forward_tokens(&q_pos_lone);
    let c_nl = r.forward_tokens(&q_neg_lone);
    assert!(r.score_word(&c_p.y_hat, id_happy) > r.score_word(&c_p.y_hat, id_sad));
    assert!(r.score_word(&c_n.y_hat, id_sad) > r.score_word(&c_n.y_hat, id_happy));
    assert_eq!(hippo.word_str(r.top_k_words(&c_pl.y_hat, 1, None)[0].0), "很高兴");
    assert_eq!(hippo.word_str(r.top_k_words(&c_nl.y_hat, 1, None)[0].0), "很沮丧");
}
