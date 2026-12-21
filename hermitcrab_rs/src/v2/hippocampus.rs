//! Base Organ: Hippocampus (`海马体底盘`) for HermitCrab V2.
//!
//! Responsibilities strictly separated from the reasoning core:
//! 1. Dynamic open vocabulary + greedy longest-match segmentation on raw Chinese text
//!    (never fixed vocab, never `<UNK>` collapse, never chopping clauses into `(E1, E2)` pairs!).
//! 2. Exact `1× == 10,000×` deduplication so repeated exposure never distorts reasoning weights.
//! 3. Concrete entity `x` & timeline episode ledger (supports temporal slicing `t <= T` for
//!    same-domain ally -> enemy shifts, and contrast-sentence retrieval).
//! 4. Dual-track entity continuity `x` scoring (complements reasoning core's abstract event `y`
//!    for mid-paragraph detour filtering and multi-clause narrative tracking).
//! 5. Natural-language verbalization output: binds reasoning conclusions back to concrete `x`.

use rustc_hash::{FxHashMap, FxHashSet};

/// A concrete episodic clause anchored in Hippocampus memory with its timestamp.
#[derive(Clone, Debug)]
pub struct EpisodicClause {
    pub episode_id: usize,
    pub timestamp: u64,
    pub paragraph_id: usize,
    pub words: Vec<String>,
    pub raw_key: String,
}

/// A concrete timestamped relational/event fact anchored to specific entities `x`.
#[derive(Clone, Debug)]
pub struct TimelineFact {
    pub timestamp: u64,
    pub subject_x: String,
    pub object_x: String,
    pub event_tag: String,
    pub source_clause: String,
}

/// Result of ingesting a whole clause into the Hippocampus.
#[derive(Clone, Debug)]
pub struct IngestOutcome {
    pub is_new_for_reasoning: bool,
    pub episode_id: usize,
    pub duplicate_count: usize,
    pub words: Vec<String>,
}

/// Base Hippocampus organ storing concrete identities `x`, deduplicated episodes,
/// timeline slices, and natural-language verbalization templates.
#[derive(Clone, Debug)]
pub struct Hippocampus {
    vocab: FxHashSet<String>,
    max_word_chars: usize,
    seen_clause_keys: FxHashMap<String, usize>, // raw_key -> episode_id
    duplicate_counts: Vec<usize>,
    episodes: Vec<EpisodicClause>,
    entity_to_episodes: FxHashMap<String, Vec<usize>>,
    timeline_facts: Vec<TimelineFact>,
    next_timestamp: u64,
}

impl Default for Hippocampus {
    fn default() -> Self {
        Self::new()
    }
}

impl Hippocampus {
    pub fn new() -> Self {
        Self {
            vocab: FxHashSet::default(),
            max_word_chars: 1,
            seen_clause_keys: FxHashMap::default(),
            duplicate_counts: Vec::new(),
            episodes: Vec::new(),
            entity_to_episodes: FxHashMap::default(),
            timeline_facts: Vec::new(),
            next_timestamp: 1,
        }
    }

    /// Dynamically admit a new word/entity into the open Hippocampus lexicon at any time.
    pub fn intern_word(&mut self, word: &str) -> bool {
        let w = word.trim();
        if w.is_empty() {
            return false;
        }
        let len = w.chars().count();
        if len > self.max_word_chars {
            self.max_word_chars = len;
        }
        self.vocab.insert(w.to_string())
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn contains_word(&self, word: &str) -> bool {
        self.vocab.contains(word)
    }

    pub fn unique_episode_count(&self) -> usize {
        self.episodes.len()
    }

    pub fn episodes(&self) -> &[EpisodicClause] {
        &self.episodes
    }

    /// Split a raw Chinese paragraph strictly along natural sentence/clause punctuation (`。！？；，`)
    /// into intact whole clauses — NEVER chops clauses into `(E1, E2)` fragments!
    pub fn split_natural_clauses(paragraph: &str) -> Vec<String> {
        paragraph
            .split(|c| matches!(c, '。' | '！' | '？' | '；' | '，' | '\n'))
            .map(|seg| {
                seg.chars()
                    .filter(|c| !matches!(*c, '“' | '”' | '：' | '、' | '（' | '）' | '‘' | '’' | '《' | '》'))
                    .collect::<String>()
                    .trim()
                    .to_string()
            })
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Segment a clause into open-vocab words:
    /// - If whitespace-delimited tokens are already present, uses them directly and interns new ones;
    /// - Otherwise runs greedy longest-match against the open lexicon, falling back to single chars
    ///   (never emitting `<UNK>`!).
    pub fn segment_clause(&mut self, clause: &str, admit_new_tokens: bool) -> Vec<String> {
        let trimmed = clause.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        if trimmed.contains(char::is_whitespace) {
            let toks: Vec<String> = trimmed
                .split_whitespace()
                .filter(|t| {
                    !matches!(
                        *t,
                        "“" | "”" | "：" | "、" | "（" | "）" | "‘" | "’" | "《" | "》"
                    )
                })
                .map(|s| s.to_string())
                .collect();
            if admit_new_tokens {
                for t in &toks {
                    self.intern_word(t);
                }
            }
            return toks;
        }

        let chars: Vec<char> = trimmed.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let max_try = self.max_word_chars.min(n - i);
            let mut matched: Option<usize> = None;
            for l in (2..=max_try).rev() {
                let cand: String = chars[i..i + l].iter().collect();
                if self.vocab.contains(&cand) {
                    matched = Some(l);
                    out.push(cand);
                    break;
                }
            }
            if let Some(l) = matched {
                i += l;
            } else {
                let ch_s = chars[i].to_string();
                if admit_new_tokens {
                    self.intern_word(&ch_s);
                }
                out.push(ch_s);
                i += 1;
            }
        }
        out
    }

    /// Open-vocabulary entity-preserving clause segmentation:
    /// Keeps active anchor spans (`anchors`) intact as whole tokens (and dynamically interns them if requested),
    /// preventing OOV names (`长桑君`, `小赵`, `黑心公司`) from being chopped and leaking fragments into relation bridges.
    pub fn segment_clause_preserving_anchors(
        &mut self,
        clause: &str,
        anchors: &[&str],
        admit_new_tokens: bool,
    ) -> (Vec<String>, Vec<Option<usize>>) {
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        for (ai, &ent) in anchors.iter().enumerate() {
            if ent.is_empty() {
                continue;
            }
            if admit_new_tokens {
                self.intern_word(ent);
            }
            if let Some(p) = clause.find(ent) {
                let end = p + ent.len();
                let overlaps = spans.iter().any(|&(s, e, _)| p < e && end > s);
                if !overlaps {
                    spans.push((p, end, ai));
                }
            }
        }
        spans.sort_by_key(|x| x.0);

        let mut toks = Vec::new();
        let mut anchor_positions = vec![None; anchors.len()];
        let mut cursor = 0usize;
        for (s, e, ai) in spans {
            if s > cursor {
                let sub = self.segment_clause(&clause[cursor..s], admit_new_tokens);
                toks.extend(sub);
            }
            let idx = toks.len();
            toks.push(anchors[ai].to_string());
            anchor_positions[ai] = Some(idx);
            cursor = e;
        }
        if cursor < clause.len() {
            let sub = self.segment_clause(&clause[cursor..], admit_new_tokens);
            toks.extend(sub);
        }
        (toks, anchor_positions)
    }

    /// Ingest a whole tokenized clause with exact `1× == 10,000×` deduplication.
    /// Identical clauses return `is_new_for_reasoning = false` so the reasoning core
    /// NEVER overweights repeated exposure!
    pub fn ingest_words(&mut self, paragraph_id: usize, words: &[String]) -> IngestOutcome {
        for w in words {
            self.intern_word(w);
        }
        let raw_key = words.join(" ");
        if let Some(&ep_id) = self.seen_clause_keys.get(&raw_key) {
            self.duplicate_counts[ep_id] += 1;
            return IngestOutcome {
                is_new_for_reasoning: false,
                episode_id: ep_id,
                duplicate_count: self.duplicate_counts[ep_id],
                words: self.episodes[ep_id].words.clone(),
            };
        }

        let ep_id = self.episodes.len();
        let ts = self.next_timestamp;
        self.next_timestamp += 1;
        let ep = EpisodicClause {
            episode_id: ep_id,
            timestamp: ts,
            paragraph_id,
            words: words.to_vec(),
            raw_key: raw_key.clone(),
        };
        for w in words {
            self.entity_to_episodes.entry(w.clone()).or_default().push(ep_id);
        }
        self.seen_clause_keys.insert(raw_key, ep_id);
        self.duplicate_counts.push(1);
        self.episodes.push(ep);

        IngestOutcome {
            is_new_for_reasoning: true,
            episode_id: ep_id,
            duplicate_count: 1,
            words: words.to_vec(),
        }
    }

    /// Record a timestamped concrete event binding `(subject_x, object_x, event_tag)` on the timeline.
    pub fn record_timeline_fact(
        &mut self,
        timestamp: u64,
        subject_x: &str,
        object_x: &str,
        event_tag: &str,
        source_clause: &str,
    ) {
        self.intern_word(subject_x);
        self.intern_word(object_x);
        self.timeline_facts.push(TimelineFact {
            timestamp,
            subject_x: subject_x.to_string(),
            object_x: object_x.to_string(),
            event_tag: event_tag.to_string(),
            source_clause: source_clause.to_string(),
        });
    }

    /// Retrieve all chronological events between `entity_a` and `entity_b` strictly up to `max_t`
    /// (enables exact same-domain temporal state evolution: `t=1 盟友 -> t=2 反目 -> 敌手`).
    pub fn timeline_slice_until(&self, entity_a: &str, entity_b: &str, max_t: u64) -> Vec<&TimelineFact> {
        let mut hits: Vec<&TimelineFact> = self
            .timeline_facts
            .iter()
            .filter(|f| {
                f.timestamp <= max_t
                    && ((f.subject_x == entity_a && f.object_x == entity_b)
                        || (f.subject_x == entity_b && f.object_x == entity_a))
            })
            .collect();
        hits.sort_by_key(|f| f.timestamp);
        hits
    }

    /// Dual-Track Entity Continuity Score (`x`-track):
    /// Measures whether `candidate` shares concrete identities/entities `x` with narrative history `hist`.
    /// Pure un-diluted sparse IDF sum with smooth saturation (ZERO `/ candidate.len()` averaging dilution,
    /// ZERO hardcoded stopword lists, ZERO hardcoded char-length magic weights!).
    pub fn entity_continuity_score(&self, hist_clauses: &[Vec<String>], candidate: &[String]) -> f64 {
        if hist_clauses.is_empty() || candidate.is_empty() {
            return 0.0;
        }
        let mut hist_set: FxHashSet<&str> = FxHashSet::default();
        for c in hist_clauses {
            for w in c {
                hist_set.insert(w.as_str());
            }
        }
        let total_eps = (self.episodes.len().max(1)) as f64;
        let mut seen_cand: FxHashSet<&str> = FxHashSet::default();
        let mut score = 0.0;
        for w in candidate {
            if hist_set.contains(w.as_str()) && seen_cand.insert(w.as_str()) {
                let df = self
                    .entity_to_episodes
                    .get(w)
                    .map(|v| v.len().max(1) as f64)
                    .unwrap_or(1.0);
                let rarity = (1.0 + total_eps / df).ln();
                score += rarity;
            }
        }
        // Un-diluted smooth saturation into [0, 1) (never divides by `candidate.len()`!)
        score / (score + 2.5)
    }

    /// Automatically surface contrast sentence pairs sharing at least one anchor token while
    /// differing in other tokens (supports unsupervised whole-sentence `去成分找不同`).
    pub fn find_contrast_pairs(&self, max_pairs: usize) -> Vec<(usize, usize, String)> {
        let mut out = Vec::new();
        let mut seen_pair: FxHashSet<(usize, usize)> = FxHashSet::default();
        for (anchor, ep_ids) in &self.entity_to_episodes {
            if ep_ids.len() < 2 || ep_ids.len() > 24 {
                continue;
            }
            for i in 0..ep_ids.len() {
                for j in (i + 1)..ep_ids.len() {
                    let a = ep_ids[i].min(ep_ids[j]);
                    let b = ep_ids[i].max(ep_ids[j]);
                    if self.episodes[a].words.len() == self.episodes[b].words.len()
                        && seen_pair.insert((a, b))
                    {
                        out.push((a, b, anchor.clone()));
                        if out.len() >= max_pairs {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    /// Natural-language verbalizer: binds a reasoning-core causal verdict back onto concrete `x`.
    /// (Reasoning core NEVER generates text; only Hippocampus formats natural Chinese output!)
    pub fn verbalize_causal_verdict(
        &self,
        protagonists_x: &[&str],
        effect_label: &str,
        confidence: f64,
        evidence_clauses: &[&str],
    ) -> String {
        let who = if protagonists_x.is_empty() {
            "当事人".to_string()
        } else {
            protagonists_x.join("与")
        };
        let trace = if evidence_clauses.is_empty() {
            String::new()
        } else {
            format!("（依据：{}）", evidence_clauses.join(" → "))
        };
        format!(
            "就{}而言，沿着当前事件因果链推演，结果指向「{}」（置信度 {:.2}）。{}",
            who, effect_label, confidence, trace
        )
    }

    /// Natural-language verbalizer for multi-hop relation/spotlight conclusions.
    pub fn verbalize_relation_answer(
        &self,
        entity_a: &str,
        entity_b: &str,
        rel_name: &str,
        confidence: f64,
    ) -> String {
        format!(
            "{}与{}之间的关系推演结果为「{}」（置信度 {:.2}）。",
            entity_a, entity_b, rel_name, confidence
        )
    }

    /// Natural-language verbalizer for Gödel `min` spotlight entity narrowing (including honest `∅` abstention).
    pub fn verbalize_spotlight(&self, matched_entities: &[(String, f64)]) -> String {
        if matched_entities.is_empty() {
            return "现有线索存在矛盾或信息不足，无法锁定唯一对象（诚实拒答：∅）。".to_string();
        }
        let listed: Vec<String> = matched_entities
            .iter()
            .map(|(name, score)| format!("{}({:.2})", name, score))
            .collect();
        format!("经多线索交集收窄，命中候选：{}。", listed.join("、"))
    }
}
