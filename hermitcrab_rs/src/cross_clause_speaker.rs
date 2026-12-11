//! Zero-Template Cross-Room Clause Recombination Speaker ("用自己的话重组开口")
//!
//! Moves beyond whole-sentence retrieval into genuine novel Chinese sentence generation
//! WITHOUT hardcoded templates, WITHOUT hardcoded stopword/bridge lists, WITHOUT `jieba`,
//! and WITHOUT the `81x81` learning matrix:
//! 1. **Hippocampus Topic Specificity (Pure Information Theory + Graph Concentration)**:
//!    - Distinguishes genuine topic hubs (e.g., `地球/太阳/植物/温度/妈妈/孩子/学习`) from
//!      scattered generic glue words purely by measuring how tightly each word's Hippocampus
//!      rooms share recurring companion words (`conc(w) * idf(w)`).
//! 2. **Cross-Room Clause Bank & Distributional Comma-Junction Grammar**:
//!    - Mines clean leading clauses (pre-comma) and concluding clauses (post-comma ending in
//!      `。`/`！`), empirical comma-junction transitions `(end_tok_A, start_tok_B)`, clause-starter
//!      pairings `(start_tok_A, start_tok_B)`, and distributional `trail_only_ratio` /
//!      `lead_only_ratio` directly from the 17,589 frozen Hippocampus rooms.
//! 3. **Mutual Clause Cohesion (`A <-> B` Empirical Hippocampus PMI) + Dual-Half Root Gravity**:
//!    - Composes `[房#A 前半句] + ， + [房#B 后半句]` with strictly `room_a != room_b` and
//!      `!corpus_set.contains(&composed)` (100% novel, 0% verbatim).
//!    - Requires BOTH halves to remain anchored in the root-topic gravity well AND requires
//!      Clause A and Clause B to have genuine mutual Hippocampus cohesion (shared high-specificity
//!      pivot word OR `cooccur >= 2` empirical PMI), rejecting random Frankenstein splices!
//!    - Uses `81x81`-carved `3x3` highways for zero-Softmax relation consistency & bridging.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::time::Instant;

use crate::math3d::{dot3, unit3};
use crate::real_speech_pipeline::{
    build_purified_speech_brain, encode_real_sentence_81d, score_sentence_by_carved_highways,
    PurifiedSpeechBrain, RootTopicResidual,
};
use crate::school_grade1::{add3, is_cjk};

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[derive(Clone, Debug)]
struct ClausePiece {
    room_id: usize,
    text: String,
    start_tok: String,
    end_tok: String,
    word_set: HashSet<String>,
}

/// Purely statistical cross-room clause bank + Hippocampus co-occurrence graph (zero templates!).
struct CrossClauseBank {
    n_rooms: usize,
    leading: Vec<ClausePiece>,
    trailing: Vec<ClausePiece>,
    word_to_leading: HashMap<String, Vec<usize>>,
    word_to_trailing: HashMap<String, Vec<usize>>,
    /// Sorted unique Hippocampus room IDs containing each clean word (for fast exact PMI).
    word_rooms: HashMap<String, Vec<usize>>,
    /// Purely unsupervised topic specificity `conc(w) * idf(w)` (no stopword list!).
    word_specificity: HashMap<String, f64>,
    junction_bigram: HashMap<(String, String), usize>,
    starter_bigram: HashMap<(String, String), usize>,
    lead_start_freq: HashMap<String, usize>,
    trail_start_freq: HashMap<String, usize>,
    lead_end_freq: HashMap<String, usize>,
    corpus_set: HashSet<String>,
}

fn is_clean_clause_text(s: &str, min_chars: usize, max_chars: usize) -> bool {
    let n = s.chars().count();
    if n < min_chars || n > max_chars {
        return false;
    }
    // Reject dangling quotes, dashes, colons, spaces (OCR splits), lists, or numeric labels
    for bad in [
        '“', '”', '‘', '’', '"', '：', ':', '（', '）', '(', ')', '《', '》', '？', '?', '—', '…',
        ' ', '　', '；', ';', '/', '\\', '\t', '·', '•',
    ] {
        if s.contains(bad) {
            return false;
        }
    }
    if s.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    // Reject mechanical OCR 2-char stutters like `应该应该`
    let chars: Vec<char> = s.chars().collect();
    if chars.len() >= 4 {
        for i in 0..=(chars.len() - 4) {
            if chars[i] == chars[i + 2]
                && chars[i + 1] == chars[i + 3]
                && chars[i] != chars[i + 1]
                && is_cjk(chars[i])
            {
                return false;
            }
        }
    }
    let cjk = chars.iter().filter(|&&c| is_cjk(c)).count();
    cjk >= 5 && (cjk as f64 / n as f64) >= 0.85
}

/// Exact intersection size of two sorted `usize` room-ID slices in O(|a| + |b|).
fn sorted_intersect_count(a: &[usize], b: &[usize]) -> usize {
    let (mut i, mut j, mut cnt) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            cnt += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    cnt
}

impl CrossClauseBank {
    fn build(brain: &PurifiedSpeechBrain) -> Self {
        let mut leading = Vec::new();
        let mut trailing = Vec::new();
        let mut word_to_leading: HashMap<String, Vec<usize>> = HashMap::new();
        let mut word_to_trailing: HashMap<String, Vec<usize>> = HashMap::new();
        let mut word_rooms: HashMap<String, Vec<usize>> = HashMap::new();
        let mut room_words: Vec<Vec<String>> = Vec::new();
        let mut junction_bigram: HashMap<(String, String), usize> = HashMap::new();
        let mut starter_bigram: HashMap<(String, String), usize> = HashMap::new();
        let mut lead_start_freq: HashMap<String, usize> = HashMap::new();
        let mut trail_start_freq: HashMap<String, usize> = HashMap::new();
        let mut lead_end_freq: HashMap<String, usize> = HashMap::new();
        let mut corpus_set = HashSet::new();

        let mut seen_lead = HashSet::new();
        let mut seen_trail = HashSet::new();

        let n_rooms = brain.hippo.stats().0;
        room_words.resize_with(n_rooms, Vec::new);

        for rid in 0..n_rooms {
            let Some(txt) = brain.hippo.room_text(rid) else {
                continue;
            };
            corpus_set.insert(txt.to_string());

            // Index room-level clean words (for exact Hippocampus PMI & topic specificity)
            let mut r_seen = HashSet::new();
            for t in brain.hippo.segment_surface(txt) {
                if t.is_word() && brain.entropy_clean_words.contains(t.as_str()) {
                    let w = t.as_str().to_string();
                    if r_seen.insert(w.clone()) {
                        word_rooms.entry(w.clone()).or_default().push(rid);
                        room_words[rid].push(w);
                    }
                }
            }

            let parts: Vec<&str> = txt.split('，').collect();
            if parts.len() < 2 {
                continue;
            }

            let part_toks: Vec<Vec<String>> = parts
                .iter()
                .map(|p| {
                    brain
                        .hippo
                        .segment_surface(p)
                        .into_iter()
                        .filter(|t| t.is_word())
                        .map(|t| t.as_str().to_string())
                        .collect()
                })
                .collect();

            // Mine empirical comma-junction transitions AND paired clause-starter distributions!
            for i in 0..(part_toks.len() - 1) {
                if let (Some(ls), Some(le), Some(ts)) = (
                    part_toks[i].first(),
                    part_toks[i].last(),
                    part_toks[i + 1].first(),
                ) {
                    *lead_start_freq.entry(ls.clone()).or_default() += 1;
                    *lead_end_freq.entry(le.clone()).or_default() += 1;
                    *trail_start_freq.entry(ts.clone()).or_default() += 1;
                    *junction_bigram
                        .entry((le.clone(), ts.clone()))
                        .or_default() += 1;
                    *starter_bigram
                        .entry((ls.clone(), ts.clone()))
                        .or_default() += 1;
                }
            }

            // Leading clause (first pre-comma segment)
            let first = parts[0].trim();
            if is_clean_clause_text(first, 6, 20) && seen_lead.insert(first.to_string()) {
                let toks = &part_toks[0];
                if let (Some(st), Some(en)) = (toks.first(), toks.last()) {
                    let clean_words: Vec<String> = toks
                        .iter()
                        .filter(|w| brain.entropy_clean_words.contains(w.as_str()))
                        .cloned()
                        .collect();
                    if !clean_words.is_empty() {
                        let word_set: HashSet<String> = clean_words.iter().cloned().collect();
                        let idx = leading.len();
                        for w in &word_set {
                            word_to_leading.entry(w.clone()).or_default().push(idx);
                        }
                        leading.push(ClausePiece {
                            room_id: rid,
                            text: first.to_string(),
                            start_tok: st.clone(),
                            end_tok: en.clone(),
                            word_set,
                        });
                    }
                }
            }

            // Trailing concluding clause (last post-comma segment ending in `。` or `！`)
            let last = parts[parts.len() - 1].trim();
            if (last.ends_with('。') || last.ends_with('！'))
                && is_clean_clause_text(last, 7, 22)
                && seen_trail.insert(last.to_string())
            {
                let toks = &part_toks[parts.len() - 1];
                if let (Some(st), Some(en)) = (toks.first(), toks.last()) {
                    let clean_words: Vec<String> = toks
                        .iter()
                        .filter(|w| brain.entropy_clean_words.contains(w.as_str()))
                        .cloned()
                        .collect();
                    if !clean_words.is_empty() {
                        let word_set: HashSet<String> = clean_words.iter().cloned().collect();
                        let idx = trailing.len();
                        for w in &word_set {
                            word_to_trailing.entry(w.clone()).or_default().push(idx);
                        }
                        trailing.push(ClausePiece {
                            room_id: rid,
                            text: last.to_string(),
                            start_tok: st.clone(),
                            end_tok: en.clone(),
                            word_set,
                        });
                    }
                }
            }
        }

        // Compute purely unsupervised Topic Specificity = idf(w) * room_neighborhood_concentration(w)!
        // Real domain entities (`地球/太阳/植物/发芽/温度/妈妈/孩子/学习`) live in tight, coherent
        // Hippocampus room neighborhoods; scattered glue words (`都很/每天/非常/来了`) do NOT!
        let mut word_specificity: HashMap<String, f64> = HashMap::new();
        for (w, rids) in &word_rooms {
            let df = rids.len();
            if df < 3 {
                continue;
            }
            let idf = ((n_rooms as f64) / (df as f64 + 5.0)).ln().clamp(0.2, 6.0);
            let step = (df / 40).max(1);
            let mut sampled = 0usize;
            let mut nbr_cnt: HashMap<&str, usize> = HashMap::new();
            for &rid in rids.iter().step_by(step).take(40) {
                sampled += 1;
                for nw in &room_words[rid] {
                    if nw != w {
                        *nbr_cnt.entry(nw.as_str()).or_default() += 1;
                    }
                }
            }
            let mut top_counts: Vec<usize> = nbr_cnt.into_values().collect();
            top_counts.sort_unstable_by(|a, b| b.cmp(a));
            let top5_sum: usize = top_counts.into_iter().take(5).sum();
            let concentration = (top5_sum as f64) / (5.0 * (sampled as f64 + 5.0));
            let spec = idf * (0.08 + 2.6 * concentration);
            word_specificity.insert(w.clone(), spec);
        }

        Self {
            n_rooms,
            leading,
            trailing,
            word_to_leading,
            word_to_trailing,
            word_rooms,
            word_specificity,
            junction_bigram,
            starter_bigram,
            lead_start_freq,
            trail_start_freq,
            lead_end_freq,
            corpus_set,
        }
    }

    fn specificity(&self, w: &str) -> f64 {
        self.word_specificity.get(w).copied().unwrap_or(0.0)
    }

    /// Extract specificity-ranked topic anchors directly from a sentence (zero stopword lists!).
    fn extract_topic_anchors(&self, brain: &PurifiedSpeechBrain, text: &str) -> Vec<(String, f64)> {
        let mut seen = HashSet::new();
        let mut scored: Vec<(String, f64)> = Vec::new();
        for t in brain.hippo.segment_surface(text) {
            if !t.is_word() || !brain.entropy_clean_words.contains(t.as_str()) {
                continue;
            }
            let w = t.as_str().to_string();
            if seen.insert(w.clone()) {
                let sp = self.specificity(&w);
                if sp > 0.0 {
                    scored.push((w, sp));
                }
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
    }

    /// Pairwise empirical Hippocampus affinity between two words `u` and `v` ∈ [0, 1].
    fn word_pair_affinity(&self, u: &str, v: &str) -> f64 {
        let su = self.specificity(u);
        let sv = self.specificity(v);
        if su <= 0.1 || sv <= 0.1 {
            return 0.0;
        }
        if u == v {
            return (su / 2.2).clamp(0.0, 1.0);
        }
        let (Some(ru), Some(rv)) = (self.word_rooms.get(u), self.word_rooms.get(v)) else {
            return 0.0;
        };
        let co = sorted_intersect_count(ru, rv);
        if co < 2 {
            return 0.0;
        }
        let dice = (co as f64) / ((ru.len() as f64 * rv.len() as f64).sqrt() + 4.0);
        let pmi_boost = ((co as f64 * self.n_rooms as f64)
            / ((ru.len() as f64) * (rv.len() as f64) + 1.0))
            .ln()
            .clamp(0.0, 5.0)
            / 5.0;
        let spec_gate = (su.min(sv) / 1.8).clamp(0.15, 1.0);
        ((dice * 3.5 + 0.35 * pmi_boost) * spec_gate).clamp(0.0, 1.0)
    }

    /// Compute mutual semantic cohesion between Clause A (`lead`) and Clause B (`trail`) purely
    /// via frozen Hippocampus co-occurrence & shared high-specificity pivots!
    /// Uses VERTEX-DISJOINT multi-anchor triangulation (`u2 != u1 && v2 != v1`) so a single
    /// polysemous word like `发育` or `来了` cannot spoof two independent domain links!
    fn clause_cohesion(&self, lead: &ClausePiece, trail: &ClausePiece) -> (f64, f64, f64, String) {
        let mut links: Vec<(f64, &str, &str, String)> = Vec::new();
        for u in &lead.word_set {
            for v in &trail.word_set {
                let aff = self.word_pair_affinity(u, v);
                if aff > 0.08 {
                    let note = if u == v {
                        format!("共享核心锚({u})")
                    } else {
                        format!("海马体共现({u}↔{v})")
                    };
                    links.push((aff, u.as_str(), v.as_str(), note));
                }
            }
        }
        if links.is_empty() {
            return (0.0, 0.0, 0.0, "无共现".to_string());
        }
        links.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (top1, u1, v1, ref note1) = links[0];
        let second = links.iter().skip(1).find(|x| x.1 != u1 && x.2 != v1);
        let top2 = second.map(|x| x.0).unwrap_or(0.0);
        let score = ((top1 + 0.85 * top2) / 1.85).clamp(0.0, 1.0);
        let note = match second {
            Some(s) if s.0 >= 0.10 => format!("{} + {}", note1, s.3),
            _ => note1.clone(),
        };
        (score, top1, top2, note)
    }

    /// Specificity-weighted gravity of a single clause toward the seed's topic anchors ∈ [0, 1].
    /// Uses top-2 strongest root-anchor matches so 4-anchor topics don't dilute focused sub-angles.
    fn clause_root_gravity(&self, clause: &ClausePiece, root_anchors: &[(String, f64)]) -> f64 {
        if root_anchors.is_empty() || clause.word_set.is_empty() {
            return 0.0;
        }
        let mut per_anchor: Vec<(f64, f64)> = root_anchors
            .iter()
            .take(6)
            .map(|(ra, rsp)| {
                let best_to_ra = clause
                    .word_set
                    .iter()
                    .map(|cw| self.word_pair_affinity(cw, ra))
                    .fold(0.0_f64, f64::max);
                (best_to_ra, *rsp)
            })
            .collect();
        per_anchor.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut w_sum = 0.0;
        let mut hit_sum = 0.0;
        for (aff, rsp) in per_anchor.into_iter().take(2) {
            w_sum += rsp;
            hit_sum += rsp * aff;
        }
        if w_sum <= 1e-8 {
            0.0
        } else {
            (hit_sum / w_sum).clamp(0.0, 1.0)
        }
    }

    /// Distributional syntax compatibility check (zero hardcoded Chinese conjunction lists!):
    /// Rejects orphan dependent starters (`trail_only_ratio > 0.72` or `lead_only_ratio > 0.78`)
    /// unless empirically backed by corpus `(end_A, start_B)` or `(start_A, start_B)` transitions.
    fn distributional_syntax_ok(&self, lead: &ClausePiece, trail: &ClausePiece) -> bool {
        let bi_junc = self
            .junction_bigram
            .get(&(lead.end_tok.clone(), trail.start_tok.clone()))
            .copied()
            .unwrap_or(0);
        let bi_start = self
            .starter_bigram
            .get(&(lead.start_tok.clone(), trail.start_tok.clone()))
            .copied()
            .unwrap_or(0);

        let ts_trail = self.trail_start_freq.get(&trail.start_tok).copied().unwrap_or(0) as f64;
        let ts_lead = self.lead_start_freq.get(&trail.start_tok).copied().unwrap_or(0) as f64;
        let trail_only_ratio = ts_trail / (ts_trail + ts_lead + 3.0);
        if trail_only_ratio > 0.72 && bi_junc == 0 && bi_start < 2 {
            return false;
        }

        let ls_lead = self.lead_start_freq.get(&lead.start_tok).copied().unwrap_or(0) as f64;
        let ls_trail = self.trail_start_freq.get(&lead.start_tok).copied().unwrap_or(0) as f64;
        let lead_only_ratio = ls_lead / (ls_lead + ls_trail + 3.0);
        if lead_only_ratio > 0.78 && bi_junc == 0 && bi_start == 0 {
            return false;
        }
        true
    }

    /// Purely statistical comma-junction & starter-pairing fluency score ∈ [0, 1].
    fn junction_fluency(&self, lead: &ClausePiece, trail: &ClausePiece) -> f64 {
        let bi_junc = self
            .junction_bigram
            .get(&(lead.end_tok.clone(), trail.start_tok.clone()))
            .copied()
            .unwrap_or(0) as f64;
        let bi_start = self
            .starter_bigram
            .get(&(lead.start_tok.clone(), trail.start_tok.clone()))
            .copied()
            .unwrap_or(0) as f64;
        let lf = self.lead_end_freq.get(&lead.end_tok).copied().unwrap_or(0) as f64;
        let tf = self.trail_start_freq.get(&trail.start_tok).copied().unwrap_or(0) as f64;

        let junc_term = (bi_junc.ln_1p() / 2.8).min(1.0);
        let start_term = (bi_start.ln_1p() / 2.8).min(1.0);
        let marg_term = ((lf.ln_1p() * tf.ln_1p()).sqrt() / 5.5).min(1.0);
        0.40 * junc_term + 0.30 * start_term + 0.30 * marg_term
    }
}

#[derive(Clone, Debug)]
pub struct ComposedSentence {
    pub text: String,
    pub room_a: usize,
    pub room_b: usize,
    pub clause_a: String,
    pub clause_b: String,
    pub verbatim_in_corpus: bool,
    pub drift_residual: f64,
    pub clause_cohesion: f64,
    pub junction_fluency: f64,
    pub highway_consistency: f64,
    pub bridge_note: String,
}

fn word_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

/// Compose a brand-new, never-seen-verbatim Chinese sentence by recombining a clean leading clause
/// from `room_a` and a clean concluding clause from a DIFFERENT `room_b != room_a`, anchored by:
/// - Specificity-ranked Root Topic Anchors (dual-half gravity, no generic glue hijack!)
/// - Pairwise Empirical Hippocampus Cohesion (`A <-> B` mutual coherence!)
/// - Distributional Syntax Compatibility + Comma-Junction Fluency + Carved `3x3` Highways!
fn compose_novel_cross_room_sentence(
    brain: &PurifiedSpeechBrain,
    bank: &CrossClauseBank,
    root: &RootTopicResidual,
    root_anchors: &[(String, f64)],
    current_utterance: &str,
    used_lead_rooms: &mut HashSet<usize>,
    used_trail_rooms: &mut HashSet<usize>,
    used_texts: &mut HashSet<String>,
    used_words_history: &mut HashSet<String>,
) -> Option<ComposedSentence> {
    // 1. Collect candidate leading clauses ROUND-ROBIN across ALL top-4 specificity-ranked anchors!
    let mut lead_ids: Vec<usize> = Vec::new();
    let mut seen_lead_ids = HashSet::new();
    let top_anchors: Vec<&String> = root_anchors.iter().take(6).map(|(w, _)| w).collect();
    for rank_idx in 0..45 {
        for ra in &top_anchors {
            if let Some(list) = bank.word_to_leading.get(*ra) {
                if let Some(&li) = list.get(rank_idx) {
                    if !used_lead_rooms.contains(&bank.leading[li].room_id)
                        && seen_lead_ids.insert(li)
                    {
                        lead_ids.push(li);
                    }
                }
            }
        }
        if lead_ids.len() >= 120 {
            break;
        }
    }
    if lead_ids.is_empty() {
        return None;
    }

    // Pre-rank leading clauses by root-topic gravity so every top anchor gets strong candidates!
    lead_ids.sort_by(|&a, &b| {
        let ga = bank.clause_root_gravity(&bank.leading[a], root_anchors);
        let gb = bank.clause_root_gravity(&bank.leading[b], root_anchors);
        gb.total_cmp(&ga)
    });
    lead_ids.truncate(60);

    // 2. Fire carved 3x3 highways from residual-blended state to predict relation-aligned trail words
    let (h_cur, _) = encode_real_sentence_81d(
        &brain.hippo,
        &brain.zone,
        &brain.r1_nodes,
        &brain.r1_rooms,
        current_utterance,
    );
    let mut predicted_words: Vec<(String, String)> = Vec::new();
    for s in 0..brain.r1_rooms.len() {
        let v_src = [
            0.6 * root.root_h81[s * 3] + 0.4 * h_cur[s * 3],
            0.6 * root.root_h81[s * 3 + 1] + 0.4 * h_cur[s * 3 + 1],
            0.6 * root.root_h81[s * 3 + 2] + 0.4 * h_cur[s * 3 + 2],
        ];
        if norm3(v_src) < 0.05 {
            continue;
        }
        for (&(dst, src), hw) in &brain.carved_all {
            if src != s {
                continue;
            }
            let dv_dst = hw.apply(v_src);
            if norm3(dv_dst) < 0.05 {
                continue;
            }
            let dec_dst = brain.zone.nodes[brain.r1_nodes[dst]].decoder.unwrap();
            let q = unit3(add3(unit3(dec_dst.c), unit3(dv_dst)));
            let ranked = brain.zone.rooms[brain.r1_rooms[dst]].match_relu2(q, 0.35, None);
            if let Some(&(nid, sc, _)) = ranked.first() {
                if sc > 0.01 {
                    let w = brain.zone.nodes[nid].surface.clone();
                    if brain.entropy_clean_words.contains(&w) {
                        predicted_words.push((w.clone(), format!("3x3(R1#{src}->R1#{dst})=>{w}")));
                    }
                }
            }
        }
    }

    // 3. Collect candidate trailing clauses ROUND-ROBIN across top-4 specificity anchors + 3x3 cues
    let mut trail_cands: Vec<(usize, Option<String>)> = Vec::new();
    let mut seen_trail_ids = HashSet::new();
    for rank_idx in 0..40 {
        for ra in &top_anchors {
            if let Some(list) = bank.word_to_trailing.get(*ra) {
                if let Some(&ti) = list.get(rank_idx) {
                    if !used_trail_rooms.contains(&bank.trailing[ti].room_id)
                        && seen_trail_ids.insert(ti)
                    {
                        trail_cands.push((ti, None));
                    }
                }
            }
        }
        if trail_cands.len() >= 150 {
            break;
        }
    }
    for (pw, tag) in predicted_words.iter().take(4) {
        if let Some(list) = bank.word_to_trailing.get(pw) {
            for &ti in list.iter().take(15) {
                if !used_trail_rooms.contains(&bank.trailing[ti].room_id)
                    && seen_trail_ids.insert(ti)
                {
                    trail_cands.push((ti, Some(tag.clone())));
                }
            }
        }
    }
    trail_cands.sort_by(|a, b| {
        let ga = bank.clause_root_gravity(&bank.trailing[a.0], root_anchors);
        let gb = bank.clause_root_gravity(&bank.trailing[b.0], root_anchors);
        gb.total_cmp(&ga)
    });
    trail_cands.truncate(100);

    // 4. Score cross-room pairs `(lead ∈ room_a, trail ∈ room_b)` with strict cohesion & dual-half gravity!
    let mut best: Option<(f64, ComposedSentence)> = None;
    for &li in &lead_ids {
        let lead = &bank.leading[li];
        let lead_grav = bank.clause_root_gravity(lead, root_anchors);
        if lead_grav < 0.26 {
            continue;
        }

        // Also pull trailing clauses sharing a high-specificity word with `lead` (direct pivot bridge!)
        let mut local_trails: Vec<(usize, Option<String>)> = Vec::new();
        let mut lead_pivots: Vec<(&String, f64)> = lead
            .word_set
            .iter()
            .map(|w| (w, bank.specificity(w)))
            .filter(|(_, sp)| *sp >= 0.8)
            .collect();
        lead_pivots.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (pw, _) in lead_pivots.into_iter().take(2) {
            if let Some(list) = bank.word_to_trailing.get(pw) {
                for &ti in list.iter().take(12) {
                    if !used_trail_rooms.contains(&bank.trailing[ti].room_id)
                        && !seen_trail_ids.contains(&ti)
                    {
                        local_trails.push((ti, None));
                    }
                }
            }
        }

        for (ti, hw_tag) in trail_cands.iter().chain(local_trails.iter()) {
            let trail = &bank.trailing[*ti];
            // MUST come from TWO DISTINCT Hippocampus rooms!
            if lead.room_id == trail.room_id {
                continue;
            }
            // BOTH halves must live inside the root-topic gravity well!
            let trail_grav = bank.clause_root_gravity(trail, root_anchors);
            if trail_grav < 0.28 {
                continue;
            }
            // Anti-redundancy: two halves must NOT repeat the same clause
            let overlap = word_jaccard(&lead.word_set, &trail.word_set);
            if overlap > 0.35 {
                continue;
            }
            // Distributional syntax guard (no orphan conjunctions / mismatched clauses)
            if !bank.distributional_syntax_ok(lead, trail) {
                continue;
            }
            let j_fluency = bank.junction_fluency(lead, trail);
            if j_fluency < 0.10 {
                continue;
            }
            // HARD GATE: Vertex-Disjoint Multi-Anchor Cohesion (blocks single-word polysemy splices!)
            let (cohesion, top1, top2, coh_note) = bank.clause_cohesion(lead, trail);
            let triangulated = top2 >= 0.12 || (top1 >= 0.55 && j_fluency >= 0.22);
            if cohesion < 0.22 || !triangulated {
                continue;
            }

            let composed_text = format!("{}，{}", lead.text, trail.text);
            let char_len = composed_text.chars().count();
            if !(15..=40).contains(&char_len) {
                continue;
            }
            // HARD PROOF OF NOVELTY: must NEVER exist verbatim in the 17,589-sentence corpus!
            if bank.corpus_set.contains(&composed_text) || used_texts.contains(&composed_text) {
                continue;
            }

            let r_drift_whole = root.drift_residual(
                &brain.hippo,
                &brain.zone,
                &brain.r1_nodes,
                &brain.r1_rooms,
                &brain.entropy_clean_words,
                &composed_text,
            );
            // Combined honest drift residual blending specificity-weighted dual-half gravity & root residual
            let dual_grav = 0.5 * (lead_grav + trail_grav);
            let honest_drift = (0.55 * (1.0 - dual_grav) + 0.45 * r_drift_whole).clamp(0.0, 1.0);
            if honest_drift > 0.52 {
                continue;
            }

            let (hw_sc, hw_links) = score_sentence_by_carved_highways(
                &brain.hippo,
                &brain.zone,
                &brain.r1_nodes,
                &brain.r1_rooms,
                &brain.carved_all,
                &composed_text,
            );
            let hw_term = if hw_links > 0 {
                hw_sc.max(0.0) * 0.14
            } else {
                0.0
            };

            // Small turn-to-turn freshness bonus so turns 1/2/3 explore fresh sub-angles!
            let total_w = (lead.word_set.len() + trail.word_set.len()).max(1) as f64;
            let fresh_w = lead
                .word_set
                .iter()
                .chain(trail.word_set.iter())
                .filter(|w| !used_words_history.contains(*w))
                .count() as f64;
            let freshness = fresh_w / total_w;

            let score = 0.34 * cohesion
                + 0.28 * dual_grav
                + 0.20 * j_fluency
                + 0.10 * (1.0 - overlap)
                + 0.08 * freshness
                + hw_term;

            let bridge_note = match hw_tag {
                Some(t) => format!("{coh_note} + {t}"),
                None => coh_note,
            };

            let is_better = best.as_ref().map(|b| score > b.0).unwrap_or(true);
            if is_better {
                best = Some((
                    score,
                    ComposedSentence {
                        text: composed_text,
                        room_a: lead.room_id,
                        room_b: trail.room_id,
                        clause_a: lead.text.clone(),
                        clause_b: trail.text.clone(),
                        verbatim_in_corpus: false,
                        drift_residual: honest_drift,
                        clause_cohesion: cohesion,
                        junction_fluency: j_fluency,
                        highway_consistency: hw_sc,
                        bridge_note,
                    },
                ));
            }
        }
    }

    if let Some((_, comp)) = best {
        used_lead_rooms.insert(comp.room_a);
        used_trail_rooms.insert(comp.room_b);
        used_texts.insert(comp.text.clone());
        for t in brain.hippo.segment_surface(&comp.text) {
            if t.is_word() && brain.entropy_clean_words.contains(t.as_str()) {
                used_words_history.insert(t.as_str().to_string());
            }
        }
        Some(comp)
    } else {
        None
    }
}

#[allow(dead_code)]
#[derive(Debug)]
pub struct CrossClauseReport {
    pub leading_clause_count: usize,
    pub trailing_clause_count: usize,
    pub junction_bigram_count: usize,
    pub topics_tested: usize,
    pub total_composed_turns: usize,
    pub verbatim_leak_count: usize,
    pub max_drift_residual: f64,
    pub min_clause_cohesion: f64,
    pub sample_compositions: Vec<(String, Vec<(String, f64)>, Vec<ComposedSentence>)>,
}

/// Runs the zero-template cross-room clause recombination verification on 5 real 6th-grade topics!
pub fn run_cross_clause_speaking_verification(
    verbose: bool,
) -> Result<CrossClauseReport, Box<dyn Error>> {
    let t0 = Instant::now();
    let brain = build_purified_speech_brain()?;
    let bank = CrossClauseBank::build(&brain);

    let topics = [
        "地球围绕太阳不停地转动。",
        "春天来了，植物开始发芽生长。",
        "大家看到这个好消息都非常高兴。",
        "空气上升时，温度会慢慢下降。",
        "妈妈每天都很关心孩子的学习。",
    ];

    let mut total_composed = 0usize;
    let mut verbatim_leaks = 0usize;
    let mut max_drift = 0.0_f64;
    let mut min_cohesion = 1.0_f64;
    let mut all_samples = Vec::new();

    for seed in topics {
        let root = RootTopicResidual::capture(
            &brain.hippo,
            &brain.zone,
            &brain.r1_nodes,
            &brain.r1_rooms,
            &brain.entropy_clean_words,
            seed,
        );
        let root_anchors = bank.extract_topic_anchors(&brain, seed);
        let mut used_lead_rooms = HashSet::new();
        let mut used_trail_rooms = HashSet::new();
        let mut used_texts = HashSet::new();
        let mut used_words_history = HashSet::new();
        used_texts.insert(seed.to_string());

        let mut cur = seed.to_string();
        let mut composed_turns = Vec::new();
        for _ in 0..3 {
            if let Some(comp) = compose_novel_cross_room_sentence(
                &brain,
                &bank,
                &root,
                &root_anchors,
                &cur,
                &mut used_lead_rooms,
                &mut used_trail_rooms,
                &mut used_texts,
                &mut used_words_history,
            ) {
                total_composed += 1;
                if comp.verbatim_in_corpus || bank.corpus_set.contains(&comp.text) {
                    verbatim_leaks += 1;
                }
                max_drift = max_drift.max(comp.drift_residual);
                min_cohesion = min_cohesion.min(comp.clause_cohesion);
                cur = comp.text.clone();
                composed_turns.push(comp);
            } else {
                break;
            }
        }
        all_samples.push((seed.to_string(), root_anchors, composed_turns));
    }

    if verbose {
        println!("================================================================================");
        println!("  HermitCrab 零模板「跨房半句重组开口」实测（100% 新造句 + 双向海马体共现内聚）");
        println!("================================================================================");
        println!(
            "[海马体半句积木库] 前半句={} | 后半句={} | 真实逗号衔接转移={} 种 | 语料总句={}",
            bank.leading.len(),
            bank.trailing.len(),
            bank.junction_bigram.len(),
            bank.corpus_set.len()
        );
        println!(
            "[硬核验真] 共重组新句={} 句 | 语料原句照抄数={} (严格为0!) | 最低跨句内聚={:.2} | 最大漂移残差={:.3}\n",
            total_composed, verbatim_leaks, min_cohesion, max_drift
        );

        for (seed, anchors, turns) in &all_samples {
            let anchor_str: Vec<String> = anchors
                .iter()
                .take(6)
                .map(|(w, sp)| format!("{}({:.2})", w, sp))
                .collect();
            println!("【话题开场】「{}」", seed);
            println!("  无监督话题特异度锚点: [{}]", anchor_str.join(", "));
            for (i, c) in turns.iter().enumerate() {
                println!("  第{}轮新造句: 「{}」", i + 1, c.text);
                println!(
                    "    ├─ 积木来源: 房#{}「{}」 + 房#{}「{}」 (原句照抄={})",
                    c.room_a, c.clause_a, c.room_b, c.clause_b, c.verbatim_in_corpus
                );
                println!(
                    "    └─ 指标校验: 前后内聚={:.2} | 漂移残差={:.2} | 接口流畅度={:.2} | 3x3一致性={:.2} | 桥接={}",
                    c.clause_cohesion,
                    c.drift_residual,
                    c.junction_fluency,
                    c.highway_consistency,
                    c.bridge_note
                );
            }
            println!();
        }
        println!(
            "总耗时（纯 CPU，含 17.6k 句建脑 + 半句索引 + 5 话题 × 3 轮全新重组造句）= {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        println!("================================================================================");
    }

    Ok(CrossClauseReport {
        leading_clause_count: bank.leading.len(),
        trailing_clause_count: bank.trailing.len(),
        junction_bigram_count: bank.junction_bigram.len(),
        topics_tested: topics.len(),
        total_composed_turns: total_composed,
        verbatim_leak_count: verbatim_leaks,
        max_drift_residual: max_drift,
        min_clause_cohesion: min_cohesion,
        sample_compositions: all_samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_room_clause_composer_generates_100pct_novel_on_topic_chinese() {
        let rep = run_cross_clause_speaking_verification(false)
            .expect("cross-clause composition must succeed");
        assert!(rep.leading_clause_count >= 1000);
        assert!(rep.trailing_clause_count >= 1000);
        assert_eq!(
            rep.verbatim_leak_count, 0,
            "EVERY composed sentence must be 100% novel (never verbatim in corpus)"
        );
        assert_eq!(rep.total_composed_turns, 15, "5 topics x 3 novel turns");
        assert!(rep.max_drift_residual <= 0.52);
        assert!(rep.min_clause_cohesion >= 0.20);
        for (_, _, turns) in &rep.sample_compositions {
            assert_eq!(turns.len(), 3);
            for c in turns {
                assert_ne!(c.room_a, c.room_b, "two halves must come from DISTINCT rooms");
                assert!(!c.verbatim_in_corpus);
            }
        }
    }
}
