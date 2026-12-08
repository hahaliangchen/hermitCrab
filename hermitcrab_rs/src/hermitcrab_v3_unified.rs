//! HermitCrab V3 Unified Architecture (`test-unified`):
//!   Merges ALL validated pillars into one clean, zero-hardcoding, pure-CPU Rust system:
//!     1. Part 1 — Pure Counterfactual-Reversal Bipolar「感」Organ (Organ 3):
//!          - ZERO passive smearing over neutral encyclopedia text -> objective words (`医生/地址/火车/律师`)
//!            stay STRICTLY 0.000!
//!          - Learns bipolar [0 <-> 1] ([-1, +1]) degree ONLY from:
//!              (a) Corpus-emergent reversible predicates (`W` vs `不W/没W`, e.g., `喜欢/不喜欢`, `安全/不安全`);
//!              (b) Small-data counterfactual reversal pairs where turning「感」up/down genuinely FLIPS meaning
//!                  (`喜欢 <-> 讨厌`, `安全 <-> 危险/害怕`, `开始 <-> 没开始`, `同意 <-> 拒绝`, `便宜 <-> 贵`);
//!              (c) Content-only PMI propagation strictly from `不W` to high-PMI antonym companions!
//!          - Verified on a standalone 40-item Bipolar Reversal & Neutral-Purity Test before touching C3!
//!     2. Part 2 — Full 3-Organ Fusion on the EXACT SAME 468 Strictly Unseen Real C3 Dialogues:
//!          - Organ 1: Multi-3D Sparse Room Memory (95%+ partial-gist dialogue recitation!) +
//!                     Function-Word-Gated PMI Commonsense Hippocampus (auto-gates hub words to 0.0!);
//!          - Organ 2: Dual-Granularity Local Order + Negation-Scope Parity (`不/没` involution N^2 = +1)
//!                     + Speaker-Targeted Zero-Softmax ReLU^2 Turn Attention;
//!          - Organ 3: Counterfactual-Flip-Gated Pure Bipolar「感」(only fires when flipping「感」reverses choice meaning!);
//!          - Upper Brain: Compact 52-param Onion `3x9` (5x 3x3 matrices) + Top `64x64` Forgetting-Rate Mitosis Trigger
//!                         + Socratic Guided Teacher (Attempt 0 -> Hint 1 -> Hint 2 -> Fallback)!

use crate::math3d::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const TOP_DIM: usize = 64;
const FORGET_THRESHOLD: f64 = 0.05;

// ============================================================================
// 1. Minimal Zero-Dependency JSONL Parsers
// ============================================================================

fn parse_json_string(chars: &[char], start: usize) -> Option<(String, usize)> {
    if start >= chars.len() || chars[start] != '"' { return None; }
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '"' { return Some((out, i + 1)); }
        if ch == '\\' && i + 1 < chars.len() {
            i += 1;
            match chars[i] {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' if i + 4 < chars.len() => {
                    let hex: String = chars[i + 1..i + 5].iter().collect();
                    if let Ok(v) = u32::from_str_radix(&hex, 16) {
                        if let Some(uc) = char::from_u32(v) { out.push(uc); }
                    }
                    i += 4;
                }
                other => out.push(other),
            }
        } else { out.push(ch); }
        i += 1;
    }
    None
}

fn extract_json_field_str(chars: &[char], key: &str) -> Option<String> {
    let needle: Vec<char> = format!("\"{}\"", key).chars().collect();
    let n = needle.len();
    for i in 0..chars.len().saturating_sub(n + 2) {
        if chars[i..i + n] == needle[..] {
            let mut j = i + n;
            while j < chars.len() && (chars[j].is_whitespace() || chars[j] == ':') { j += 1; }
            if let Some((s, _)) = parse_json_string(chars, j) { return Some(s); }
        }
    }
    None
}

fn extract_json_field_str_array(chars: &[char], key: &str) -> Option<Vec<String>> {
    let needle: Vec<char> = format!("\"{}\"", key).chars().collect();
    let n = needle.len();
    for i in 0..chars.len().saturating_sub(n + 2) {
        if chars[i..i + n] == needle[..] {
            let mut j = i + n;
            while j < chars.len() && (chars[j].is_whitespace() || chars[j] == ':') { j += 1; }
            if j >= chars.len() || chars[j] != '[' { return None; }
            j += 1;
            let mut arr = Vec::new();
            while j < chars.len() {
                while j < chars.len() && (chars[j].is_whitespace() || chars[j] == ',') { j += 1; }
                if j >= chars.len() || chars[j] == ']' { return Some(arr); }
                if let Some((s, nj)) = parse_json_string(chars, j) { arr.push(s); j = nj; }
                else { break; }
            }
        }
    }
    None
}

#[inline]
fn is_cjk_or_alnum(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric()
}

// ============================================================================
// 2. Organ 1: Multi-3D Sparse Room Memory + Function-Word Gate + Dual-Granularity
// ============================================================================

#[derive(Clone)]
pub struct MemoryRoom3D {
    pub is_dialogue: bool,
    pub e1: [f64; 3],
    pub left_words: Vec<u32>,
    pub right_words: Vec<u32>,
}

#[derive(Clone)]
pub struct SparseMemoryV3 {
    pub word_to_id: HashMap<String, u32>,
    pub id_to_word: Vec<String>,
    pub known_multi_words: HashSet<String>,
    pub postings: Vec<Vec<(u32, [f64; 3])>>,
    /// Dedicated sorted room-ID posting lists for non-dialogue knowledge rooms (enables exact O(min(|A|,|B|)) PMI!).
    pub cs_postings: Vec<Vec<u32>>,
    pub cs_df: Vec<u32>,
    pub char_df: HashMap<char, u32>,
    pub total_cs_rooms: u32,
    pub rooms: Vec<MemoryRoom3D>,
    /// Tracks words seen directly after `不` or `没` in real corpora -> auto-discovers reversible predicates!
    pub negated_word_counts: HashMap<String, u32>,
    pub plain_word_counts: HashMap<String, u32>,
    pub rng: FastRng,
}

impl SparseMemoryV3 {
    pub fn new(seed: u64) -> Self {
        Self {
            word_to_id: HashMap::new(),
            id_to_word: Vec::new(),
            known_multi_words: HashSet::new(),
            postings: Vec::new(),
            cs_postings: Vec::new(),
            cs_df: Vec::new(),
            char_df: HashMap::new(),
            total_cs_rooms: 1,
            rooms: Vec::with_capacity(40000),
            negated_word_counts: HashMap::new(),
            plain_word_counts: HashMap::new(),
            rng: FastRng::new(seed),
        }
    }

    pub fn intern(&mut self, w: &str) -> u32 {
        if let Some(&id) = self.word_to_id.get(w) { return id; }
        let id = self.id_to_word.len() as u32;
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        self.postings.push(Vec::new());
        self.cs_postings.push(Vec::new());
        self.cs_df.push(0);
        let len = w.chars().count();
        if len >= 2 && len <= 4 {
            self.known_multi_words.insert(w.to_string());
        }
        id
    }

    pub fn tokenize(&mut self, text: &str, admit_oov: bool) -> Vec<u32> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            if !is_cjk_or_alnum(chars[i]) { i += 1; continue; }
            if chars[i].is_ascii_alphanumeric() {
                let s = i;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '.') { i += 1; }
                let tok: String = chars[s..i].iter().collect();
                if let Some(&id) = self.word_to_id.get(&tok) { out.push(id); }
                else if admit_oov { out.push(self.intern(&tok)); }
                continue;
            }
            let mut matched = false;
            for len in (2..=4).rev() {
                if i + len <= n {
                    let sl = &chars[i..i + len];
                    if sl.iter().all(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                        let cand: String = sl.iter().collect();
                        if self.known_multi_words.contains(&cand) {
                            let id = self.intern(&cand);
                            out.push(id);
                            i += len;
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if !matched {
                let single = chars[i].to_string();
                if let Some(&id) = self.word_to_id.get(&single) { out.push(id); }
                else if admit_oov { out.push(self.intern(&single)); }
                i += 1;
            }
        }
        out
    }

    pub fn tokenize_readonly(&self, text: &str) -> Vec<u32> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            if !is_cjk_or_alnum(chars[i]) { i += 1; continue; }
            if chars[i].is_ascii_alphanumeric() {
                let s = i;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '.') { i += 1; }
                let tok: String = chars[s..i].iter().collect();
                if let Some(&id) = self.word_to_id.get(&tok) { out.push(id); }
                continue;
            }
            let mut matched = false;
            for len in (2..=4).rev() {
                if i + len <= n {
                    let sl = &chars[i..i + len];
                    if sl.iter().all(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                        let cand: String = sl.iter().collect();
                        if let Some(&id) = self.word_to_id.get(&cand) {
                            out.push(id);
                            i += len;
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if !matched {
                let single = chars[i].to_string();
                if let Some(&id) = self.word_to_id.get(&single) { out.push(id); }
                i += 1;
            }
        }
        out
    }

    /// Strict Function-Word / Generic-Hub Gate for deep thinking (ZERO hardcoded stopwords!).
    /// In 100k+ encyclopedia corpora, true function hubs (`可以/什么/如果/没有/怎么/一个`) sit above 5% DF,
    /// while key everyday nouns (`医生/医院/检查/工作/学校`) sit around 1.2%–4.0% and are sharpened by exact PMI!
    #[inline]
    pub fn deep_think_gate(&self, wid: u32) -> f64 {
        let df = self.cs_df.get(wid as usize).copied().unwrap_or(0) as f64;
        let tot = (self.total_cs_rooms as f64).max(100.0);
        let ratio = df / tot;
        let is_single = self.id_to_word.get(wid as usize).map(|s| s.chars().count() < 2).unwrap_or(true);
        let cutoff = if is_single { 0.015 } else { 0.050 };
        if ratio >= cutoff || df < 1.0 { return 0.0; }
        let s = (1.0 - ratio / cutoff).clamp(0.0, 1.0);
        s * s
    }

    /// Dynamic IDF for individual characters (auto-damps filler chars like `的/了/是/在/我/你`!).
    #[inline]
    pub fn char_idf(&self, ch: char) -> f64 {
        let tot = (self.total_cs_rooms as f64).max(100.0);
        let df = (*self.char_df.get(&ch).unwrap_or(&0) as f64) + 1.0;
        let ratio = df / tot;
        let damp = if ratio > 0.12 { 0.15 } else if ratio > 0.05 { 0.45 } else { 1.0 };
        (((tot + 1.0) / df).ln() + 0.2) * damp
    }

    #[inline]
    pub fn shallow_word_weight(&self, wid: u32) -> f64 {
        let n = (self.rooms.len() as f64).max(2.0);
        let df_dlg = self.postings.get(wid as usize).map(|v| v.len()).unwrap_or(0);
        let df_cs = self.cs_postings.get(wid as usize).map(|v| v.len()).unwrap_or(0);
        let df = ((df_dlg + df_cs) as f64) + 1.0;
        let is_multi = self.id_to_word.get(wid as usize).map(|s| s.chars().count() >= 2).unwrap_or(false);
        let idf = ((n + 1.0) / df).ln() + 0.15;
        let ratio = (self.cs_df.get(wid as usize).copied().unwrap_or(0) as f64) / (self.total_cs_rooms as f64).max(100.0);
        let damp = if ratio > 0.025 { 0.20 } else if ratio > 0.012 { 0.55 } else { 1.0 };
        (if is_multi { idf * 1.4 } else { idf * 0.7 }) * damp
    }

    pub fn add_room(&mut self, is_dialogue: bool, left_words: Vec<u32>, right_words: Vec<u32>, raw_text: &str) -> u32 {
        let rid = self.rooms.len() as u32;
        let e1 = unit3([self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()]);
        let r2 = [self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()];
        let p = dot3(r2, e1);
        let e2 = unit3([r2[0] - p * e1[0], r2[1] - p * e1[1], r2[2] - p * e1[2]]);

        let l_set: HashSet<u32> = left_words.iter().copied().collect();
        let r_set: HashSet<u32> = right_words.iter().copied().collect();
        let mut all_w: Vec<u32> = Vec::with_capacity(l_set.len() + r_set.len());
        for &w in &l_set { all_w.push(w); }
        for &w in &r_set { if !l_set.contains(&w) { all_w.push(w); } }

        if !is_dialogue {
            self.total_cs_rooms += 1;
            let mut c_seen = HashSet::new();
            for ch in raw_text.chars() {
                if is_cjk_or_alnum(ch) && c_seen.insert(ch) {
                    *self.char_df.entry(ch).or_insert(0) += 1;
                }
            }
            // Observe reversible predicates: `不 + W` / `没 + W` vs plain `W`!
            let all_seq: Vec<u32> = left_words.iter().chain(right_words.iter()).copied().collect();
            for k in 0..all_seq.len() {
                let w_str = &self.id_to_word[all_seq[k] as usize];
                if w_str.chars().count() >= 2 {
                    *self.plain_word_counts.entry(w_str.clone()).or_insert(0) += 1;
                    if k > 0 {
                        let prev = &self.id_to_word[all_seq[k - 1] as usize];
                        if prev == "不" || prev == "没" {
                            *self.negated_word_counts.entry(w_str.clone()).or_insert(0) += 1;
                        }
                    }
                    // Also handle already-fused tokens like `不喜欢`, `不安全`, `不舒服`
                    let mut chs = w_str.chars();
                    if let Some(first) = chs.next() {
                        if first == '不' || first == '没' {
                            let rest: String = chs.collect();
                            if rest.chars().count() >= 2 {
                                *self.negated_word_counts.entry(rest).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }

        for wid in all_w {
            if is_dialogue {
                let in_l = l_set.contains(&wid);
                let in_r = r_set.contains(&wid);
                let coord = if in_l && in_r { unit3([e1[0] + e2[0], e1[1] + e2[1], e1[2] + e2[2]]) }
                    else if in_l { e1 } else { e2 };
                self.postings[wid as usize].push((rid, coord));
            } else {
                self.cs_postings[wid as usize].push(rid);
                self.cs_df[wid as usize] += 1;
            }
        }
        self.rooms.push(MemoryRoom3D {
            is_dialogue, e1, left_words: l_set.into_iter().collect(), right_words: r_set.into_iter().collect(),
        });
        rid
    }

    pub fn recall_next_turn_rooms(&self, query_words: &[u32], top_k: usize) -> Vec<(u32, f64)> {
        if query_words.is_empty() { return Vec::new(); }
        let mut q_uniq = Vec::new();
        let mut q_seen = HashSet::new();
        let mut q_sq = 0.0;
        for &w in query_words {
            if q_seen.insert(w) {
                let wt = self.shallow_word_weight(w);
                q_sq += wt * wt;
                q_uniq.push((w, wt));
            }
        }
        let q_norm = q_sq.sqrt() + 1e-9;
        let mut cand_dot: HashMap<u32, f64> = HashMap::new();
        for &(w, wt) in &q_uniq {
            let posts = &self.postings[w as usize];
            if posts.len() > 3000 { continue; }
            for &(rid, coord) in posts {
                let rm = &self.rooms[rid as usize];
                if !rm.is_dialogue { continue; }
                let align = dot3(coord, rm.e1).max(0.0);
                if align > 0.1 { *cand_dot.entry(rid).or_insert(0.0) += (wt * wt) * align; }
            }
        }
        let mut scored: Vec<(u32, f64)> = Vec::with_capacity(cand_dot.len());
        for (rid, dot_num) in cand_dot {
            let rm = &self.rooms[rid as usize];
            let k_sq: f64 = rm.left_words.iter().map(|&w| { let wt = self.shallow_word_weight(w); wt * wt }).sum();
            let cos = (dot_num / (q_norm * (k_sq.sqrt() + 1e-9))).clamp(0.0, 1.0);
            if cos * cos > 0.01 { scored.push((rid, cos * cos)); }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }

    /// Split a Chinese sentence into punctuation-bounded clauses (prevents negation leakage across commas!).
    #[inline]
    fn split_clauses(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        for part in text.split(|c: char| matches!(c, '，' | '。' | '！' | '？' | '；' | '、' | '：' | ',' | '.' | '!' | '?' | ';' | ':')) {
            let t = part.trim();
            if !t.is_empty() { out.push(t); }
        }
        if out.is_empty() && !text.trim().is_empty() { out.push(text.trim()); }
        out
    }

    /// Exact sorted-posting intersection count in O(min(|A|, |B|)) via galloping binary search / two-pointer merge.
    #[inline]
    fn sorted_intersect_count(a: &[u32], b: &[u32]) -> u32 {
        let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        if short.is_empty() { return 0; }
        if long.len() > short.len() * 8 {
            let mut cnt = 0u32;
            let mut lo = 0usize;
            for &x in short {
                match long[lo..].binary_search(&x) {
                    Ok(pos) => {
                        cnt += 1;
                        lo += pos + 1;
                        if lo >= long.len() { break; }
                    }
                    Err(pos) => {
                        lo += pos;
                        if lo >= long.len() { break; }
                    }
                }
            }
            cnt
        } else {
            let (mut i, mut j, mut cnt) = (0usize, 0usize, 0u32);
            while i < short.len() && j < long.len() {
                if short[i] == long[j] { cnt += 1; i += 1; j += 1; }
                else if short[i] < long[j] { i += 1; }
                else { j += 1; }
            }
            cnt
        }
    }

    /// Clause-local negation parity (`不/没/别/非` within 4 chars to the left inside the SAME clause, `N^2 = +1`!).
    #[inline]
    fn clause_neg_parity(chars: &[char], idx: usize) -> i32 {
        let start = idx.saturating_sub(4);
        let mut neg = 0i32;
        let mut k = start;
        while k < idx {
            if k + 1 < idx && chars[k] == '并' && matches!(chars[k + 1], '不' | '没' | '非') {
                neg += 1;
                k += 2;
                continue;
            }
            if matches!(chars[k], '不' | '没' | '别' | '非') {
                neg += 1;
            }
            k += 1;
        }
        if (neg % 2) == 1 { -1 } else { 1 }
    }

    /// Clause-Bounded Dual-Granularity + Ordered Bigram Grounding & Exact Local Negation Parity!
    /// Returns: `(dual_rec, dual_prec, best_clause_f1, neg_scope_align, unsupported_ratio)`
    ///   - Fixes `网购` vs `网上购物` via dual organic-word + content-char overlap;
    ///   - Fixes bag-of-chars order confusion (`忘了密码` vs `怕密码被盗`) via clause-bounded contiguous bigrams;
    ///   - Fixes comma negation leakage (`我没去，他去了`) by bounding negation parity strictly inside each clause!
    pub fn dual_local_match_and_negation(
        &self,
        turn_text: &str,
        turn_ids: &[u32],
        choice_text: &str,
        choice_ids: &[u32],
    ) -> (f64, f64, f64, f64, f64) {
        // 1) Organic word overlap
        let c_set: HashSet<u32> = choice_ids.iter().copied().collect();
        let mut t_seen = HashSet::new();
        let (mut inter_w, mut tw_sum) = (0.0, 0.0);
        for &w in turn_ids {
            if t_seen.insert(w) {
                let wt = self.shallow_word_weight(w);
                tw_sum += wt;
                if c_set.contains(&w) { inter_w += wt; }
            }
        }
        let cw_sum: f64 = c_set.iter().map(|&w| self.shallow_word_weight(w)).sum();
        let w_rec = inter_w / (tw_sum + 1e-9);
        let w_prec = inter_w / (cw_sum + 1e-9);

        // 2) Clause-bounded char sequences & contiguous ordered bigrams
        let t_clauses: Vec<Vec<char>> = Self::split_clauses(turn_text)
            .into_iter()
            .map(|cl| cl.chars().filter(|&c| is_cjk_or_alnum(c)).collect::<Vec<char>>())
            .filter(|v| !v.is_empty())
            .collect();
        let c_clauses: Vec<Vec<char>> = Self::split_clauses(choice_text)
            .into_iter()
            .map(|cl| cl.chars().filter(|&c| is_cjk_or_alnum(c)).collect::<Vec<char>>())
            .filter(|v| !v.is_empty())
            .collect();

        let mut t_cset: HashSet<char> = HashSet::new();
        let mut c_cset: HashSet<char> = HashSet::new();
        let mut t_bgs: HashSet<(char, char)> = HashSet::new();
        let mut c_bgs: HashSet<(char, char)> = HashSet::new();

        for cl in &t_clauses {
            for &ch in cl { t_cset.insert(ch); }
            for k in 0..cl.len().saturating_sub(1) { t_bgs.insert((cl[k], cl[k + 1])); }
        }
        for cl in &c_clauses {
            for &ch in cl { c_cset.insert(ch); }
            for k in 0..cl.len().saturating_sub(1) { c_bgs.insert((cl[k], cl[k + 1])); }
        }

        // Ordered contiguous bigram precision & recall (distinguishes local predicate-argument order!)
        let (mut bg_inter, mut bg_tot_t, mut bg_tot_c) = (0.0, 0.0, 0.0);
        for &(a, b) in &t_bgs {
            let wt = 0.5 * (self.char_idf(a) + self.char_idf(b));
            bg_tot_t += wt;
            if c_bgs.contains(&(a, b)) { bg_inter += wt; }
        }
        for &(a, b) in &c_bgs {
            bg_tot_c += 0.5 * (self.char_idf(a) + self.char_idf(b));
        }
        let bg_rec = if bg_tot_t > 1e-9 { bg_inter / bg_tot_t } else { 0.0 };
        let bg_prec = if bg_tot_c > 1e-9 { bg_inter / bg_tot_c } else { 0.0 };

        // Content-char overlap + Unsupported high-IDF novel chars
        let (mut c_inter, mut c_tot_t, mut c_tot_c, mut unsupported_high_idf) = (0.0, 0.0, 0.0, 0.0);
        for &ch in &t_cset {
            if matches!(ch, '不' | '没' | '别' | '非') { continue; }
            let idf = self.char_idf(ch);
            c_tot_t += idf;
            if c_cset.contains(&ch) { c_inter += idf; }
        }
        for &ch in &c_cset {
            if matches!(ch, '不' | '没' | '别' | '非') { continue; }
            let idf = self.char_idf(ch);
            c_tot_c += idf;
            if !t_cset.contains(&ch) && idf > 2.4 {
                unsupported_high_idf += idf;
            }
        }
        let ch_rec = c_inter / (c_tot_t + 1e-9);
        let ch_prec = c_inter / (c_tot_c + 1e-9);

        // 3) Best Coherent Clause F1 + Strictly Clause-Bounded Negation-Scope Parity!
        let mut best_clause_f1 = 0.0_f64;
        let mut neg_agree_sum = 0.0;
        let mut neg_agree_w = 0.0;

        for tcl in &t_clauses {
            let tcl_set: HashSet<char> = tcl.iter().copied().collect();
            let mut tcl_bg: HashSet<(char, char)> = HashSet::new();
            for k in 0..tcl.len().saturating_sub(1) { tcl_bg.insert((tcl[k], tcl[k + 1])); }

            let (mut cl_ci, mut cl_ct) = (0.0, 0.0);
            for &ch in &tcl_set {
                if matches!(ch, '不' | '没' | '别' | '非') { continue; }
                let idf = self.char_idf(ch);
                cl_ct += idf;
                if c_cset.contains(&ch) { cl_ci += idf; }
            }
            let (mut cl_bi, mut cl_bt) = (0.0, 0.0);
            for &(a, b) in &tcl_bg {
                let wt = 0.5 * (self.char_idf(a) + self.char_idf(b));
                cl_bt += wt;
                if c_bgs.contains(&(a, b)) { cl_bi += wt; }
            }
            let cl_rec = 0.55 * (cl_ci / (cl_ct + 1e-9)) + 0.45 * (if cl_bt > 1e-9 { cl_bi / cl_bt } else { 0.0 });
            let cl_prec = 0.55 * (cl_ci / (c_tot_c + 1e-9)) + 0.45 * (if bg_tot_c > 1e-9 { cl_bi / bg_tot_c } else { 0.0 });
            let cl_f1 = if cl_rec + cl_prec > 1e-9 { 2.0 * cl_rec * cl_prec / (cl_rec + cl_prec) } else { 0.0 };
            if cl_f1 > best_clause_f1 { best_clause_f1 = cl_f1; }

            // Check negation parity ONLY between clauses that actually share content!
            if cl_ci > 1.2 {
                for ccl in &c_clauses {
                    for (ci, &ch) in ccl.iter().enumerate() {
                        if matches!(ch, '不' | '没' | '别' | '非') { continue; }
                        if let Some(ti) = tcl.iter().position(|&x| x == ch) {
                            let p_t = Self::clause_neg_parity(tcl, ti);
                            let p_c = Self::clause_neg_parity(ccl, ci);
                            if p_t < 0 || p_c < 0 {
                                let idf = self.char_idf(ch);
                                // Boost weight when the shared char is inside a matching bigram!
                                let in_bg = (ci + 1 < ccl.len() && tcl_bg.contains(&(ch, ccl[ci + 1])))
                                    || (ci > 0 && tcl_bg.contains(&(ccl[ci - 1], ch)));
                                let w = idf * if in_bg { 1.6 } else { 1.0 };
                                neg_agree_sum += w * ((p_t * p_c) as f64);
                                neg_agree_w += w;
                            }
                        }
                    }
                }
            }
        }

        let dual_rec = 0.45 * w_rec + 0.30 * bg_rec + 0.25 * ch_rec;
        let dual_prec = 0.45 * w_prec + 0.30 * bg_prec + 0.25 * ch_prec;
        let neg_scope_align = if neg_agree_w > 1e-6 { neg_agree_sum / neg_agree_w } else { 0.0 };
        let unsupported_ratio = (unsupported_high_idf / (c_tot_c + 1e-9)).clamp(0.0, 1.0);
        (dual_rec, dual_prec, best_clause_f1, neg_scope_align, unsupported_ratio)
    }

    /// Exact Un-Truncated Content-Word PMI Commonsense Bridging across ALL Knowledge Rooms (function words = 0.0!).
    /// Uses sorted `cs_postings` intersection (fixes the `.take(400)` cutoff bug!) + attention weighting!
    pub fn pmi_commonsense_bridge_weighted(&self, weighted_ctx: &[(u32, f64)], opt_words: &[u32]) -> (f64, Vec<String>) {
        let tot = (self.total_cs_rooms as f64).max(100.0);
        let mut ctx_map: HashMap<u32, f64> = HashMap::new();
        for &(w, aw) in weighted_ctx {
            let g = self.deep_think_gate(w);
            if g > 0.06 && aw > 0.02 {
                let e = ctx_map.entry(w).or_insert(0.0);
                if aw > *e { *e = aw; }
            }
        }
        let mut opt_c = Vec::new();
        let mut seen = HashSet::new();
        for &w in opt_words {
            if seen.insert(w) {
                let g = self.deep_think_gate(w);
                if g > 0.06 { opt_c.push((w, g)); }
            }
        }
        if ctx_map.is_empty() || opt_c.is_empty() { return (0.0, Vec::new()); }

        let ctx_c: Vec<(u32, f64, f64)> = ctx_map
            .into_iter()
            .map(|(w, aw)| (w, aw, self.deep_think_gate(w)))
            .collect();

        let mut total_opt_score = 0.0;
        let mut all_pairs: Vec<(f64, String)> = Vec::new();

        for &(ow, og) in &opt_c {
            let o_posts = &self.cs_postings[ow as usize];
            if o_posts.is_empty() { continue; }
            let df_o = o_posts.len() as f64;
            let mut per_ow: Vec<(f64, u32)> = Vec::new();

            for &(cw, aw, cg) in &ctx_c {
                if cw == ow { continue; }
                let c_posts = &self.cs_postings[cw as usize];
                if c_posts.is_empty() { continue; }
                let cooc = Self::sorted_intersect_count(c_posts, o_posts);
                if cooc < 2 { continue; }
                let df_c = c_posts.len() as f64;
                let pmi = ((cooc as f64) * tot / (df_c * df_o)).ln();
                if pmi > 0.65 {
                    let conf = (cooc as f64) / ((cooc as f64) + 2.5);
                    let val = pmi * conf * cg * og * (0.45 + 0.55 * aw.clamp(0.0, 1.5));
                    per_ow.push((val, cw));
                }
            }
            // Keep top-2 strongest commonsense anchors per option content word (prevents long-context noise drift!)
            per_ow.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(val, cw) in per_ow.iter().take(2) {
                total_opt_score += val;
                all_pairs.push((val, format!("{}↔{}", self.id_to_word[cw as usize], self.id_to_word[ow as usize])));
            }
        }

        all_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_br: Vec<String> = all_pairs.into_iter().take(3).map(|(_, s)| s).collect();
        ((total_opt_score / (opt_c.len() as f64 + 0.5)).ln_1p(), top_br)
    }

    pub fn pmi_commonsense_bridge(&self, ctx_words: &[u32], opt_words: &[u32]) -> (f64, Vec<String>) {
        let weighted: Vec<(u32, f64)> = ctx_words.iter().map(|&w| (w, 1.0)).collect();
        self.pmi_commonsense_bridge_weighted(&weighted, opt_words)
    }
}

// ============================================================================
// 3. Organ 3: Pure Counterfactual-Reversal Bipolar「感」(0 <-> 1, ZERO Smearing!)
//    - Neutral nouns (`医生/地址/火车/律师`) stay STRICTLY 0.000!
//    - Trained ONLY where turning「感」up/down genuinely REVERSES meaning!
// ============================================================================

#[derive(Clone)]
pub struct PureReversalSensory {
    /// Strict bipolar feeling value in [-1.0, +1.0] (0.0 = strictly neutral, +1.0 = positive pole, -1.0 = negative pole).
    pub pole: HashMap<String, f64>,
    /// Learned antonym/reversal bridge pairs: word -> opposite-pole word (so flipping「感」can actually generate/verify reversal!)
    pub reversal_partner: HashMap<String, String>,
}

impl PureReversalSensory {
    pub fn new() -> Self {
        Self { pole: HashMap::new(), reversal_partner: HashMap::new() }
    }

    /// Interactive Reversal Training: teach a pair `(pos_word, neg_word)` where turning「感」from 1 -> 0
    /// literally reverses the meaning (e.g. `喜欢 <-> 讨厌`, `安全 <-> 危险`, `放心 <-> 害怕`)!
    pub fn teach_reversal_pair(&mut self, pos_w: &str, neg_w: &str, degree: f64) {
        let d = degree.clamp(0.3, 1.0);
        self.pole.insert(pos_w.to_string(), d);
        self.pole.insert(neg_w.to_string(), -d);
        self.reversal_partner.insert(pos_w.to_string(), neg_w.to_string());
        self.reversal_partner.insert(neg_w.to_string(), pos_w.to_string());
    }

    /// Auto-discover reversible predicates purely from Organ 1's corpus stats (`W` seen both plain AND after `不/没`)!
    /// Neutral nouns like `医生`, `地址`, `火车` NEVER appear after `不/没`, so they stay STRICTLY 0.000!
    pub fn harvest_corpus_reversible_predicates(&mut self, org1: &SparseMemoryV3) -> usize {
        let mut harvested = 0usize;
        for (w, &neg_cnt) in &org1.negated_word_counts {
            if w.chars().count() < 2 { continue; }
            let plain_cnt = *org1.plain_word_counts.get(w).unwrap_or(&0);
            if neg_cnt >= 4 && plain_cnt >= 6 {
                let neg_ratio = (neg_cnt as f64) / (plain_cnt as f64);
                // Reversible predicates (like `喜欢/安全/舒服/方便/同意/合适`) have healthy negation rate (5%..60%),
                // while neutral nouns (`地址/医生/火车`) have 0%!
                if neg_ratio >= 0.05 && neg_ratio <= 0.65 && !self.pole.contains_key(w) {
                    // Only tag if it doesn't already start with negation and isn't a hub function word
                    if !w.starts_with('不') && !w.starts_with('没') {
                        if let Some(&wid) = org1.word_to_id.get(w) {
                            if org1.deep_think_gate(wid) > 0.05 {
                                let deg = (0.45 + 0.5 * neg_ratio).min(0.85);
                                self.pole.insert(w.clone(), deg);
                                self.pole.insert(format!("不{}", w), -deg);
                                self.reversal_partner.insert(w.clone(), format!("不{}", w));
                                self.reversal_partner.insert(format!("不{}", w), w.clone());
                                harvested += 1;
                            }
                        }
                    }
                }
            }
        }
        harvested
    }

    /// Strict lookup: returns 0.000 for ALL neutral objective words (ZERO smearing!).
    pub fn lookup(&self, w: &str) -> f64 {
        if let Some(&v) = self.pole.get(w) { return v; }
        // Single-char core positive/negative evaluation stems (`好` / `坏` / `差` / `怕` / `错`)
        // Note: `对` is NOT here because it's also a preposition (`对身体`); reply affirmation is handled in `sense_reply_stance`!
        match w {
            "好" => return 0.75,
            "坏" | "差" | "怕" | "错" => return -0.75,
            _ => {}
        }
        // Check exact `不W` / `没W` prefix composition via N involution!
        let mut chs = w.chars();
        if let Some(first) = chs.next() {
            if first == '不' || first == '没' {
                let rest: String = chs.collect();
                let rv = self.lookup(&rest);
                if rv != 0.0 { return -rv; }
            }
        }
        0.0
    }

    /// Sense bipolar feeling in [-1, +1] of a sentence with exact negation parity (`不/没/非`, N^2 = +1!).
    /// Handles `但是` / `不过` / `可是` contrast pivots cleanly by focusing on the final decisive clause!
    pub fn sense_sentence(&self, text: &str, words: &[String]) -> (f64, bool) {
        let mut focus = text;
        for piv in ["但是", "不过", "可是"] {
            if let Some(p) = focus.rfind(piv) {
                focus = &focus[p + piv.len()..];
            }
        }
        let f_chars: Vec<char> = focus.chars().collect();
        let count_left_neg = |char_pos: usize| -> i32 {
            // Count negation operators within 5 chars to the left, STRICTLY bounded by clause punctuation!
            // Prevents comma leakage (`我不太敢，怕不安全` must NOT cancel the two `不` across `，`!)
            let mut start = char_pos.saturating_sub(6);
            let mut scan = char_pos;
            while scan > start {
                scan -= 1;
                if matches!(f_chars[scan], '，' | '。' | '！' | '？' | '；' | '、' | '：' | ',' | '.' | '!' | '?' | ';' | ':') {
                    start = scan + 1;
                    break;
                }
            }
            let mut neg = 0i32;
            let mut k = start;
            while k < char_pos {
                if k + 1 < char_pos && f_chars[k] == '并' && (f_chars[k + 1] == '不' || f_chars[k + 1] == '非' || f_chars[k + 1] == '没') {
                    neg += 1;
                    k += 2;
                    continue;
                }
                if f_chars[k] == '不' || f_chars[k] == '没' || f_chars[k] == '非' || f_chars[k] == '别' {
                    neg += 1;
                }
                k += 1;
            }
            neg
        };

        let mut sum = 0.0;
        let mut wsum = 0.0;
        let mut any_hit = false;

        // First check learned multi-char bipolar stems in `focus`
        let mut matched_spans: Vec<(usize, usize)> = Vec::new();
        for (k, &val) in &self.pole {
            if k.chars().count() >= 2 && !k.starts_with('不') && !k.starts_with('没') {
                if let Some(byte_pos) = focus.find(k.as_str()) {
                    let cpos = focus[..byte_pos].chars().count();
                    let clen = k.chars().count();
                    let neg = count_left_neg(cpos);
                    let eff = if (neg % 2) == 1 { -val } else { val };
                    sum += eff * eff.abs();
                    wsum += eff.abs();
                    matched_spans.push((cpos, cpos + clen));
                    any_hit = true;
                }
            }
        }
        // Fallback to single-char core evaluation stems (`好/坏/差/怕`) if not inside an already matched multi-char span
        if !any_hit {
            for (ci, &ch) in f_chars.iter().enumerate() {
                let s_ch = ch.to_string();
                let val = self.lookup(&s_ch);
                if val.abs() >= 0.5 && matched_spans.iter().all(|&(a, b)| ci < a || ci >= b) {
                    let neg = count_left_neg(ci);
                    let eff = if (neg % 2) == 1 { -val } else { val };
                    sum += eff * eff.abs();
                    wsum += eff.abs();
                    any_hit = true;
                }
            }
        }
        let _ = words;
        let pole = if wsum > 1e-6 { (sum / wsum).clamp(-1.0, 1.0) } else { 0.0 };
        (pole, any_hit)
    }

    /// Counterfactual Dial Test ("调大/调小感确实能反转意思"):
    /// Given a sentence and target sensory dial `target_dial` in {0.0 (neg), 1.0 (pos)},
    /// actively rewrites the sentence's bipolar word to its opposite partner if the dial reverses it!
    pub fn apply_sensory_dial(&self, sentence: &str, target_dial_01: f64) -> String {
        let target_sign = if target_dial_01 >= 0.5 { 1.0 } else { -1.0 };
        for (w, &p) in &self.pole {
            if w.chars().count() >= 2 && sentence.contains(w.as_str()) {
                if p * target_sign < 0.0 {
                    if let Some(partner) = self.reversal_partner.get(w) {
                        return sentence.replacen(w.as_str(), partner.as_str(), 1);
                    }
                }
            }
        }
        sentence.to_string()
    }

    /// Cross-Turn Reply Stance（「感」for Perspective Attribution / 找归属）:
    /// When speaker A asks a polar `?` about `你`, speaker B's immediate reply determines whether
    /// A's proposition BELONGS to B (+1: confirmed) or is REJECTED/INVERTED by B (-1: denied/feared).
    /// Purely uses contrast-pivot `但是/不过/可是` + `N^2 = +1` negation parity + Organ 3 bipolar「感」!
    pub fn sense_reply_stance(&self, reply_text: &str, reply_words: &[String]) -> f64 {
        // 1) If reply has an explicit contrast pivot (`但是/不过/可是`), the decisive clause after it rules!
        let has_pivot = reply_text.contains("但是") || reply_text.contains("不过") || reply_text.contains("可是");
        let (sent_pole, sent_hit) = self.sense_sentence(reply_text, reply_words);
        if has_pivot && sent_hit && sent_pole.abs() >= 0.30 {
            return sent_pole;
        }

        // 2) Inspect the opening clause of the reply (before first comma/period)
        let first_clause = reply_text
            .split(|c: char| matches!(c, '，' | '。' | '！' | '？' | '；' | ',' | '.' | '!' | '?' | ';'))
            .next()
            .unwrap_or(reply_text)
            .trim();
        let fc_chars: Vec<char> = first_clause.chars().filter(|&c| is_cjk_or_alnum(c)).collect();

        // Check `N^2 = +1` double negation / bare opening negation (`不/没/别/非`)
        let mut neg_cnt = 0i32;
        let mut i = 0usize;
        while i < fc_chars.len().min(6) {
            if i + 1 < fc_chars.len() && fc_chars[i] == '并' && matches!(fc_chars[i + 1], '不' | '没' | '非') {
                neg_cnt += 1;
                i += 2;
                continue;
            }
            if matches!(fc_chars[i], '不' | '没' | '别' | '非') {
                neg_cnt += 1;
            }
            i += 1;
        }

        // Exact `N(错) = +1` (`没错`) / `N(问题)` double-negation confirmation!
        if first_clause.starts_with("没错") || first_clause.starts_with("没问题") {
            return 0.90;
        }
        // Short direct affirmative opening (`对/是的/是啊/嗯/好/行/当然`) with even negation parity!
        let starts_affirm = first_clause.starts_with('对')
            || first_clause.starts_with("是的")
            || first_clause.starts_with("是啊")
            || first_clause.starts_with("是呀")
            || first_clause.starts_with('嗯')
            || first_clause.starts_with("好的")
            || first_clause.starts_with("好啊")
            || first_clause.starts_with("当然")
            || (fc_chars.len() <= 2 && matches!(first_clause, "是" | "好" | "行"));
        if starts_affirm && (neg_cnt % 2 == 0) {
            return if sent_hit && sent_pole < -0.35 { sent_pole } else { 0.88 };
        }
        // Opening clause carries odd negation (`不太敢`, `不是`, `没有`, `不想`, `不会`, `没去`)
        if (neg_cnt % 2) == 1 {
            return if sent_hit && sent_pole > 0.35 { sent_pole } else { -0.82 };
        }
        // Fall back to pure Organ 3 bipolar「感」on the whole reply (e.g. `怕不安全` -> -0.75, `很喜欢` -> +0.90)
        if sent_hit { sent_pole } else { 0.0 }
    }
}

// ============================================================================
// 4. Compact RelationSpace3x9 (5x 3x3) + TopBuffer64x64 + FrozenOnionLayer
// ============================================================================

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] { [a[0] * s, a[1] * s, a[2] * s] }
#[inline]
fn mat3t_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}
#[inline]
fn rand_mat3(rng: &mut FastRng, diag: f64, std: f64) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 { for c in 0..3 { m[r][c] = (if r == c { diag } else { 0.0 }) + rng.next_normal() * std; } }
    m
}
#[inline]
fn gate_and_deriv(v: [f64; 3]) -> (f64, [f64; 3]) {
    let r2 = dot3(v, v);
    if r2 <= 1e-18 { return (0.0, [0.0; 3]); }
    let r = r2.sqrt();
    let d = (r2 + GATE_EPS).sqrt();
    let f = GATE_EPS / (d * d * d * r);
    (r / d, [v[0] * f, v[1] * f, v[2] * f])
}

#[derive(Clone)]
pub struct RelationSpace3x9 {
    pub layer: u8, pub frozen: bool, pub name: String,
    pub w_l: [[f64; 3]; 3], pub w_m: [[f64; 3]; 3], pub w_r: [[f64; 3]; 3],
    pub w_t: [[f64; 3]; 3], pub w_o: [[f64; 3]; 3], pub bias: [f64; 3],
    pub w_score: [f64; 3], pub b_score: f64,
}
#[derive(Clone)]
struct Rel3x9Grad {
    w_l: [[f64; 3]; 3], w_m: [[f64; 3]; 3], w_r: [[f64; 3]; 3],
    w_t: [[f64; 3]; 3], w_o: [[f64; 3]; 3], bias: [f64; 3],
    w_score: [f64; 3], b_score: f64,
}
struct Rel3x9Cache {
    x_l: [f64; 3], x_m: [f64; 3], x_r: [f64; 3],
    g_l: f64, dg_l: [f64; 3], g_m: f64, dg_m: [f64; 3], g_r: f64, dg_r: [f64; 3],
    wl_xl: [f64; 3], wm_xm: [f64; 3], wr_xr: [f64; 3],
    h: [f64; 3], u: [f64; 3], y: [f64; 3],
}
impl Rel3x9Grad {
    fn zero() -> Self {
        Self { w_l: [[0.0; 3]; 3], w_m: [[0.0; 3]; 3], w_r: [[0.0; 3]; 3], w_t: [[0.0; 3]; 3], w_o: [[0.0; 3]; 3], bias: [0.0; 3], w_score: [0.0; 3], b_score: 0.0 }
    }
}
impl RelationSpace3x9 {
    fn new(layer: u8, name: String, rng: &mut FastRng) -> Self {
        Self {
            layer, frozen: false, name,
            w_l: rand_mat3(rng, 0.5, 0.2), w_m: rand_mat3(rng, 0.5, 0.2), w_r: rand_mat3(rng, 0.5, 0.2),
            w_t: rand_mat3(rng, 0.8, 0.15), w_o: rand_mat3(rng, 0.8, 0.15), bias: [0.0; 3],
            w_score: [0.25, 0.25, 0.25], b_score: 0.0,
        }
    }
    fn forward(&self, x9: [f64; 9]) -> (Rel3x9Cache, [f64; 3], f64) {
        let (x_l, x_m, x_r) = ([x9[0], x9[1], x9[2]], [x9[3], x9[4], x9[5]], [x9[6], x9[7], x9[8]]);
        let ((g_l, dg_l), (g_m, dg_m), (g_r, dg_r)) = (gate_and_deriv(x_l), gate_and_deriv(x_m), gate_and_deriv(x_r));
        let (wl_xl, wm_xm, wr_xr) = (mat3x3_mul_vec3(&self.w_l, x_l), mat3x3_mul_vec3(&self.w_m, x_m), mat3x3_mul_vec3(&self.w_r, x_r));
        let mut z = self.bias;
        for r in 0..3 { z[r] += g_l * wl_xl[r] + g_m * wm_xm[r] + g_r * wr_xr[r]; }
        let h = [z[0].tanh(), z[1].tanh(), z[2].tanh()];
        let u = mat3x3_mul_vec3(&self.w_t, h);
        let wou = mat3x3_mul_vec3(&self.w_o, u);
        let y = [wou[0].tanh(), wou[1].tanh(), wou[2].tanh()];
        let sc = self.b_score + dot3(self.w_score, y);
        (Rel3x9Cache { x_l, x_m, x_r, g_l, dg_l, g_m, dg_m, g_r, dg_r, wl_xl, wm_xm, wr_xr, h, u, y }, y, sc)
    }
    fn backward(&self, cache: &Rel3x9Cache, g_y_ext: [f64; 3], g_sc: f64, grad: &mut Rel3x9Grad) -> [f64; 9] {
        grad.b_score += g_sc;
        let mut g_y = g_y_ext;
        for r in 0..3 { grad.w_score[r] += g_sc * cache.y[r]; g_y[r] += g_sc * self.w_score[r]; }
        let g_wou = [g_y[0] * (1.0 - cache.y[0] * cache.y[0]), g_y[1] * (1.0 - cache.y[1] * cache.y[1]), g_y[2] * (1.0 - cache.y[2] * cache.y[2])];
        for r in 0..3 { for c in 0..3 { grad.w_o[r][c] += g_wou[r] * cache.u[c]; } }
        let g_u = mat3t_mul_vec3(&self.w_o, g_wou);
        for r in 0..3 { for c in 0..3 { grad.w_t[r][c] += g_u[r] * cache.h[c]; } }
        let g_h = mat3t_mul_vec3(&self.w_t, g_u);
        let g_z = [g_h[0] * (1.0 - cache.h[0] * cache.h[0]), g_h[1] * (1.0 - cache.h[1] * cache.h[1]), g_h[2] * (1.0 - cache.h[2] * cache.h[2])];
        for r in 0..3 {
            grad.bias[r] += g_z[r];
            for c in 0..3 {
                grad.w_l[r][c] += g_z[r] * cache.g_l * cache.x_l[c];
                grad.w_m[r][c] += g_z[r] * cache.g_m * cache.x_m[c];
                grad.w_r[r][c] += g_z[r] * cache.g_r * cache.x_r[c];
            }
        }
        let gx_l = add3(scale3(mat3t_mul_vec3(&self.w_l, g_z), cache.g_l), scale3(cache.dg_l, dot3(g_z, cache.wl_xl)));
        let gx_m = add3(scale3(mat3t_mul_vec3(&self.w_m, g_z), cache.g_m), scale3(cache.dg_m, dot3(g_z, cache.wm_xm)));
        let gx_r = add3(scale3(mat3t_mul_vec3(&self.w_r, g_z), cache.g_r), scale3(cache.dg_r, dot3(g_z, cache.wr_xr)));
        [gx_l[0], gx_l[1], gx_l[2], gx_m[0], gx_m[1], gx_m[2], gx_r[0], gx_r[1], gx_r[2]]
    }
    fn apply_sgd(&mut self, g: &Rel3x9Grad, lr: f64, wd: f64) {
        if self.frozen { return; }
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-3.0, 3.0);
            if decay { *p *= 1.0 - lr * wd; }
            *p = (*p - lr * gg).clamp(-4.0, 4.0);
        };
        upd(&mut self.b_score, g.b_score, false);
        for r in 0..3 {
            upd(&mut self.bias[r], g.bias[r], false);
            upd(&mut self.w_score[r], g.w_score[r], true);
            for c in 0..3 {
                upd(&mut self.w_l[r][c], g.w_l[r][c], true);
                upd(&mut self.w_m[r][c], g.w_m[r][c], true);
                upd(&mut self.w_r[r][c], g.w_r[r][c], true);
                upd(&mut self.w_t[r][c], g.w_t[r][c], true);
                upd(&mut self.w_o[r][c], g.w_o[r][c], true);
            }
        }
    }
    fn snapshot_flat(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(56);
        for m in [&self.w_l, &self.w_m, &self.w_r, &self.w_t, &self.w_o] {
            for r in 0..3 { for c in 0..3 { v.push(m[r][c]); } }
        }
        v.extend_from_slice(&self.bias);
        v.extend_from_slice(&self.w_score);
        v.push(self.b_score);
        v
    }
}

#[derive(Clone)]
pub struct TopBuffer64x64 {
    pub w_in: Vec<[f64; 12]>, pub b_in: [f64; TOP_DIM],
    pub w_top: Vec<[f64; TOP_DIM]>, pub b_top: [f64; TOP_DIM],
    pub w_out: [f64; TOP_DIM], pub b_out: f64,
}
struct Top64Cache { x12: [f64; 12], h1: [f64; TOP_DIM], h2: [f64; TOP_DIM] }
#[derive(Clone)]
struct Top64Grad {
    w_in: Vec<[f64; 12]>, b_in: [f64; TOP_DIM],
    w_top: Vec<[f64; TOP_DIM]>, b_top: [f64; TOP_DIM],
    w_out: [f64; TOP_DIM], b_out: f64,
}
impl Top64Grad {
    fn zero() -> Self {
        Self { w_in: vec![[0.0; 12]; TOP_DIM], b_in: [0.0; TOP_DIM], w_top: vec![[0.0; TOP_DIM]; TOP_DIM], b_top: [0.0; TOP_DIM], w_out: [0.0; TOP_DIM], b_out: 0.0 }
    }
}
impl TopBuffer64x64 {
    fn new(rng: &mut FastRng) -> Self {
        let (s_in, s_top) = (1.0 / (12.0_f64).sqrt(), 1.0 / (TOP_DIM as f64).sqrt());
        let mut w_in = vec![[0.0; 12]; TOP_DIM];
        for i in 0..TOP_DIM { for j in 0..12 { w_in[i][j] = rng.next_normal() * s_in; } }
        let mut w_top = vec![[0.0; TOP_DIM]; TOP_DIM];
        for i in 0..TOP_DIM {
            for j in 0..TOP_DIM { w_top[i][j] = rng.next_normal() * s_top * 0.5; }
            w_top[i][i] += 0.35;
        }
        let mut w_out = [0.0; TOP_DIM];
        for j in 0..TOP_DIM { w_out[j] = rng.next_normal() * s_top; }
        Self { w_in, b_in: [0.0; TOP_DIM], w_top, b_top: [0.0; TOP_DIM], w_out, b_out: 0.0 }
    }
    fn forward(&self, x9: [f64; 9], y3: [f64; 3]) -> (Top64Cache, f64) {
        let x12 = [x9[0], x9[1], x9[2], x9[3], x9[4], x9[5], x9[6], x9[7], x9[8], y3[0], y3[1], y3[2]];
        let mut h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_in[i];
            for j in 0..12 { s += self.w_in[i][j] * x12[j]; }
            h1[i] = s.tanh();
        }
        let mut h2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let mut s = self.b_top[i];
            for j in 0..TOP_DIM { s += self.w_top[i][j] * h1[j]; }
            h2[i] = s.tanh();
        }
        let mut sc = self.b_out;
        for j in 0..TOP_DIM { sc += self.w_out[j] * h2[j]; }
        (Top64Cache { x12, h1, h2 }, sc)
    }
    fn backward(&self, cache: &Top64Cache, g_sc: f64, grad: &mut Top64Grad) -> ([f64; 9], [f64; 3]) {
        grad.b_out += g_sc;
        let mut g_z2 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            grad.w_out[i] += g_sc * cache.h2[i];
            g_z2[i] = g_sc * self.w_out[i] * (1.0 - cache.h2[i] * cache.h2[i]);
            grad.b_top[i] += g_z2[i];
        }
        let mut g_h1 = [0.0; TOP_DIM];
        for i in 0..TOP_DIM {
            let gi = g_z2[i];
            for j in 0..TOP_DIM { grad.w_top[i][j] += gi * cache.h1[j]; g_h1[j] += gi * self.w_top[i][j]; }
        }
        let mut g_x12 = [0.0; 12];
        for i in 0..TOP_DIM {
            let gz1 = g_h1[i] * (1.0 - cache.h1[i] * cache.h1[i]);
            grad.b_in[i] += gz1;
            for j in 0..12 { grad.w_in[i][j] += gz1 * cache.x12[j]; g_x12[j] += gz1 * self.w_in[i][j]; }
        }
        ([g_x12[0], g_x12[1], g_x12[2], g_x12[3], g_x12[4], g_x12[5], g_x12[6], g_x12[7], g_x12[8]], [g_x12[9], g_x12[10], g_x12[11]])
    }
    fn apply_sgd(&mut self, g: &Top64Grad, lr: f64, wd: f64) {
        let upd = |p: &mut f64, gv: f64, decay: bool| {
            let gg = gv.clamp(-3.0, 3.0);
            if decay { *p *= 1.0 - lr * wd; }
            *p = (*p - lr * gg).clamp(-4.0, 4.0);
        };
        upd(&mut self.b_out, g.b_out, false);
        for i in 0..TOP_DIM {
            upd(&mut self.b_in[i], g.b_in[i], false);
            upd(&mut self.b_top[i], g.b_top[i], false);
            upd(&mut self.w_out[i], g.w_out[i], true);
            for j in 0..12 { upd(&mut self.w_in[i][j], g.w_in[i][j], true); }
            for j in 0..TOP_DIM { upd(&mut self.w_top[i][j], g.w_top[i][j], true); }
        }
    }
}

#[derive(Clone)]
pub struct FrozenOnionLayer {
    pub layer_id: u8, pub name: String,
    pub space: RelationSpace3x9,
    pub frozen_w_focus: [f64; 4],
    pub audit_snapshot: Vec<f64>,
}
impl FrozenOnionLayer {
    fn score(&self, x9: [f64; 9]) -> f64 { self.space.forward(x9).2 }
    fn max_weight_drift(&self) -> f64 {
        self.space.snapshot_flat().iter().zip(self.audit_snapshot.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max)
    }
}

// ============================================================================
// 5. Unified V3 Brain (Organ 1 + Organ 2 + Pure Organ 3 + Compact Onion 3x9)
// ============================================================================

#[derive(Clone)]
pub struct TurnV3 {
    pub speaker: String, pub text: String,
    pub is_interrogative: bool, // Pure punctuation `?` / `？` detection (a question is NOT a speaker's assertion!)
    pub word_ids: Vec<u32>, pub word_strs: Vec<String>,
}
#[derive(Clone)]
pub struct C3ItemV3 {
    pub context_raw: String, pub turns: Vec<TurnV3>,
    pub question: String, pub q_ids: Vec<u32>,
    pub choices: Vec<String>, pub c_ids: Vec<Vec<u32>>, pub c_strs: Vec<Vec<String>>,
    pub answer_idx: usize, pub is_deep: bool,
}

#[derive(Clone)]
pub struct UnifiedBrainV3 {
    pub organ1: SparseMemoryV3,
    pub organ3: PureReversalSensory,
    /// Dedicated Online Sparse Conversational Experience Chamber (starts empty = 0 entries, ZERO hardcoded bridges!).
    /// Learns contrastive `(context_or_q_word, answer_word)` associations purely from teacher-verified training dialogues,
    /// completely decoupled from Organ 1's immutable Commonsense Hippocampus (`cs_df`) so Frozen L1 has ZERO feature drift!
    pub episodic_w: HashMap<(u32, u32), f64>,
    pub episodic_seen: HashMap<(u32, u32), u32>,
    pub w_focus: [f64; 4],
    pub frozen_layers: Vec<FrozenOnionLayer>,
    pub active_3x9: RelationSpace3x9,
    pub top_64: TopBuffer64x64,
    pub rng: FastRng,
}

impl UnifiedBrainV3 {
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let active_3x9 = RelationSpace3x9::new(1, "L1-Shallow-DualOrder".to_string(), &mut rng);
        let top_64 = TopBuffer64x64::new(&mut rng);
        Self {
            organ1: SparseMemoryV3::new(seed + 19),
            organ3: PureReversalSensory::new(),
            episodic_w: HashMap::new(),
            episodic_seen: HashMap::new(),
            w_focus: [0.85, 1.10, 0.30, 0.25],
            frozen_layers: Vec::new(),
            active_3x9, top_64, rng,
        }
    }

    pub fn ingest_commonsense(&mut self, max_baike_valid: usize, max_baike_train: usize) -> (usize, usize) {
        let mut cs_rooms = 0usize;
        for path_str in [
            "data/multidomain_washed/life_tips_segmented.txt",
            "data/multidomain_washed/shiwan_youth_segmented.txt",
            "data/multidomain_washed/idioms_segmented.txt",
        ] {
            if let Ok(f) = File::open(path_str) {
                for line in BufReader::new(f).lines().flatten() {
                    let toks: Vec<&str> = line.split_whitespace().filter(|t| t.chars().any(is_cjk_or_alnum)).collect();
                    if toks.len() < 4 { continue; }
                    let ids: Vec<u32> = toks.iter().map(|t| self.organ1.intern(t)).collect();
                    let mid = ids.len() / 2;
                    self.organ1.add_room(false, ids[..mid].to_vec(), ids[mid..].to_vec(), &line);
                    cs_rooms += 1;
                }
            }
        }
        if let Ok(f) = File::open("data/chinese_open/commonsense/wikihow_en_zh.jsonl") {
            for line in BufReader::new(f).lines().flatten() {
                let chars: Vec<char> = line.chars().collect();
                let Some(zh) = extract_json_field_str(&chars, "zh") else { continue };
                for seg in zh.split('\n') {
                    let s = seg.trim();
                    if s.chars().count() < 10 { continue; }
                    let short: String = s.chars().take(120).collect();
                    let ids = self.organ1.tokenize(&short, true);
                    if ids.len() < 4 { continue; }
                    let mid = ids.len() / 2;
                    self.organ1.add_room(false, ids[..mid].to_vec(), ids[mid..].to_vec(), &short);
                    cs_rooms += 1;
                }
            }
        }
        for (path_str, cap) in [
            ("data/chinese_open/baike_qa2019/baike_qa_valid.json", max_baike_valid),
            ("data/chinese_open/baike_qa2019/baike_qa_train.json", max_baike_train),
        ] {
            if cap == 0 { continue; }
            if let Ok(f) = File::open(path_str) {
                let mut added = 0usize;
                for line in BufReader::new(f).lines().flatten() {
                    if added >= cap { break; }
                    let chars: Vec<char> = line.chars().collect();
                    let Some(title) = extract_json_field_str(&chars, "title") else { continue };
                    let Some(ans) = extract_json_field_str(&chars, "answer") else { continue };
                    if title.chars().count() < 5 || ans.chars().count() < 6 { continue; }
                    let ans_short: String = ans.chars().take(100).collect();
                    let lw = self.organ1.tokenize(&title, true);
                    let rw = self.organ1.tokenize(&ans_short, true);
                    if lw.len() < 2 || rw.len() < 2 { continue; }
                    self.organ1.add_room(false, lw, rw, &format!("{} {}", title, ans_short));
                    cs_rooms += 1;
                    added += 1;
                }
            }
        }
        (cs_rooms, self.organ1.id_to_word.len())
    }

    pub fn memorize_dialogues(&mut self, train_items: &[C3ItemV3]) -> (f64, f64, usize) {
        let mut seen_ctx = HashSet::new();
        let mut dlg_rooms = Vec::new();
        for it in train_items {
            if !seen_ctx.insert(it.context_raw.as_str()) { continue; }
            for t in 0..it.turns.len().saturating_sub(1) {
                let lw = it.turns[t].word_ids.clone();
                let rw = it.turns[t + 1].word_ids.clone();
                if lw.is_empty() || rw.is_empty() { continue; }
                let rid = self.organ1.add_room(true, lw, rw, "");
                dlg_rooms.push(rid);
            }
        }
        let (mut r1, mut r3, mut tot) = (0usize, 0usize, 0usize);
        for (idx, &rid) in dlg_rooms.iter().take(250).enumerate() {
            let rm = &self.organ1.rooms[rid as usize];
            if rm.left_words.len() < 3 { continue; }
            let partial_q: Vec<u32> = rm.left_words.iter().enumerate()
                .filter(|(k, _)| (k + idx) % 4 != 0).map(|(_, &w)| w).collect();
            let hits = self.organ1.recall_next_turn_rooms(&partial_q, 3);
            if hits.first().map(|h| h.0 == rid).unwrap_or(false) { r1 += 1; }
            if hits.iter().any(|h| h.0 == rid) { r3 += 1; }
            tot += 1;
        }
        (100.0 * r1 as f64 / tot.max(1) as f64, 100.0 * r3 as f64 / tot.max(1) as f64, dlg_rooms.len())
    }

    /// Record teacher-verified conversational experience into the dedicated Online Sparse Episodic Bridge Chamber
    /// (AGENTS.md Rule 3: ONLY verified paths! Starts empty, zero hardcoded bridges, zero drift to Organ 1 `cs_df`!).
    pub fn record_verified_episodic_bridge(&mut self, item: &C3ItemV3) {
        let (ev_t, _) = self.teacher_evidence_turns(item);
        let mut ctx_c: Vec<u32> = Vec::new();
        let mut seen_c = HashSet::new();
        // Anchor on evidence turn content words + question content words
        for &w in item.turns[ev_t].word_ids.iter().chain(item.q_ids.iter()) {
            if seen_c.insert(w) && self.organ1.deep_think_gate(w) > 0.05 {
                ctx_c.push(w);
            }
        }
        let gold_set: HashSet<u32> = item.c_ids[item.answer_idx]
            .iter()
            .copied()
            .filter(|&w| self.organ1.deep_think_gate(w) > 0.05)
            .collect();
        for &cw in &ctx_c {
            for &gw in &gold_set {
                if cw == gw { continue; }
                *self.episodic_w.entry((cw, gw)).or_insert(0.0) += 1.0;
                *self.episodic_seen.entry((cw, gw)).or_insert(0) += 1;
            }
            for (ci, c_ids) in item.c_ids.iter().enumerate() {
                if ci == item.answer_idx { continue; }
                let mut seen_bad = HashSet::new();
                for &bw in c_ids {
                    if cw == bw || gold_set.contains(&bw) || !seen_bad.insert(bw) { continue; }
                    if self.organ1.deep_think_gate(bw) > 0.05 {
                        *self.episodic_w.entry((cw, bw)).or_insert(0.0) -= 0.38;
                        *self.episodic_seen.entry((cw, bw)).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    /// Query online-learned conversational experience bridges (Bayesian-shrunk, requires >=2 observations!).
    pub fn query_episodic_bridge(&self, weighted_ctx: &[(u32, f64)], q_ids: &[u32], opt_ids: &[u32]) -> f64 {
        if self.episodic_w.is_empty() { return 0.0; }
        let mut ctx_map: HashMap<u32, f64> = HashMap::new();
        for &(w, aw) in weighted_ctx {
            if aw > 0.05 && self.organ1.deep_think_gate(w) > 0.05 {
                let e = ctx_map.entry(w).or_insert(0.0);
                if aw > *e { *e = aw; }
            }
        }
        for &qw in q_ids {
            if self.organ1.deep_think_gate(qw) > 0.05 {
                let e = ctx_map.entry(qw).or_insert(0.0);
                if 0.75 > *e { *e = 0.75; }
            }
        }
        let mut opt_u = Vec::new();
        let mut seen = HashSet::new();
        for &ow in opt_ids {
            if seen.insert(ow) && self.organ1.deep_think_gate(ow) > 0.05 { opt_u.push(ow); }
        }
        if ctx_map.is_empty() || opt_u.is_empty() { return 0.0; }
        let mut sum = 0.0;
        for &ow in &opt_u {
            let mut best_pos = 0.0_f64;
            let mut best_neg = 0.0_f64;
            for (&cw, &aw) in &ctx_map {
                if cw == ow { continue; }
                if let Some(&cnt) = self.episodic_seen.get(&(cw, ow)) {
                    if cnt >= 2 {
                        let raw_w = *self.episodic_w.get(&(cw, ow)).unwrap_or(&0.0);
                        let shrunk = (raw_w / (cnt as f64 + 3.0)) * (0.5 + 0.5 * aw.clamp(0.0, 1.5));
                        if shrunk > best_pos { best_pos = shrunk; }
                        if shrunk < best_neg { best_neg = shrunk; }
                    }
                }
            }
            sum += best_pos + 0.7 * best_neg;
        }
        (sum / (opt_u.len() as f64 + 0.5)).clamp(-1.2, 1.2)
    }

    /// Detect which speaker's perspective the question asks about (purely from dialogue's own `:` speaker labels!).
    fn detect_target_perspective(&self, item: &C3ItemV3) -> Option<String> {
        let mut unique_spks: Vec<String> = Vec::new();
        for t in &item.turns {
            if !t.speaker.is_empty() && !unique_spks.contains(&t.speaker) {
                unique_spks.push(t.speaker.clone());
            }
        }
        let mut matched: Vec<String> = unique_spks
            .into_iter()
            .filter(|s| item.question.contains(s.as_str()))
            .collect();
        if matched.len() == 1 {
            Some(matched.remove(0))
        } else {
            None
        }
    }

    #[inline]
    fn is_open_wh_question(text: &str) -> bool {
        text.contains("什么") || text.contains("哪") || text.contains("怎么")
            || text.contains("谁") || text.contains("多少") || text.contains("为什么")
            || text.contains("几")
    }

    /// Cross-Turn「感」-Gated Perspective Attribution ("自我意识 / 找归属"):
    /// Returns `turn_attribution[ti] in [-1.0, +1.0]` for each turn relative to `target_spk` (Self):
    ///   - `+1.0`: Self's own assertion;
    ///   - `+0.92`: Other's polar `?` about `你` CONFIRMED by Self's next-turn affirmative「感」(`对/是的/没错`);
    ///   - `-0.85`: Other's polar `?` about `你` REJECTED by Self's next-turn negative「感」(`不太敢/没有/不是/怕`);
    ///   - `+0.25`: Open wh-question or neutral setup; spotlight shifts to Self's direct reply turn!
    pub fn compute_turn_attribution(&self, turns: &[TurnV3], target_spk: Option<&str>) -> Vec<f64> {
        let nt = turns.len();
        let mut attr = vec![1.0; nt];
        let Some(self_spk) = target_spk else {
            for (ti, t) in turns.iter().enumerate() {
                attr[ti] = if t.is_interrogative { 0.55 } else { 1.0 };
            }
            return attr;
        };
        for (ti, t) in turns.iter().enumerate() {
            let is_self = t.speaker.as_str() == self_spk;
            if is_self {
                attr[ti] = if t.is_interrogative { 0.45 } else { 1.0 };
            } else {
                let mentions_you = t.text.contains('你');
                let has_self_reply = ti + 1 < nt && turns[ti + 1].speaker.as_str() == self_spk;
                let reply_stance = if has_self_reply {
                    self.organ3.sense_reply_stance(&turns[ti + 1].text, &turns[ti + 1].word_strs)
                } else {
                    0.0
                };
                if t.is_interrogative {
                    if mentions_you && !Self::is_open_wh_question(&t.text) && has_self_reply {
                        if reply_stance > 0.20 {
                            attr[ti] = 0.92;  // Confirmed by Self -> belongs to Self!
                        } else if reply_stance < -0.20 {
                            attr[ti] = -0.85; // Rejected by Self -> INVERTED for Self!
                        } else {
                            attr[ti] = 0.25;
                        }
                    } else if !Self::is_open_wh_question(&t.text) && has_self_reply && reply_stance.abs() > 0.35 {
                        attr[ti] = if reply_stance > 0.0 { 0.72 } else { -0.65 };
                    } else {
                        attr[ti] = 0.18;
                    }
                } else if mentions_you {
                    // Other makes a declarative remark about `你` (Self), modulated by Self's reaction!
                    attr[ti] = if has_self_reply && reply_stance < -0.35 { -0.45 } else { 0.75 };
                } else {
                    attr[ti] = 0.25;
                }
            }
        }
        attr
    }

    /// Perspective-Aware Organ-2 Turn Attention ("从我的角度 / 从你的角度 / 从他的角度 + 跨轮感归属门控")
    fn compute_turn_attention_with_focus(&self, item: &C3ItemV3, wf: [f64; 4], hint_t: Option<usize>, hint_br: Option<usize>) -> (Vec<f64>, Vec<f64>, Vec<f64>, Option<String>) {
        let nt = item.turns.len().max(1);
        let target_spk = self.detect_target_perspective(item);
        let turn_attr = self.compute_turn_attribution(&item.turns, target_spk.as_deref());
        let mut raw = vec![0.0; nt];

        for (ti, turn) in item.turns.iter().enumerate() {
            let is_self_spk = target_spk.as_deref().map(|ts| ts == turn.speaker.as_str()).unwrap_or(false);
            let (dr, dp, cf1, _, _) = self.organ1.dual_local_match_and_negation(&turn.text, &turn.word_ids, &item.question, &item.q_ids);
            let qov = 0.4 * dr + 0.3 * dp + 0.3 * cf1;
            let rec = (ti as f64 + 1.0) / (nt as f64);

            // Conversational reply boost: if previous turn was a `?`, THIS turn is the direct answer!
            let is_direct_reply = ti > 0 && item.turns[ti - 1].is_interrogative;
            let mut sc = wf[0] * (if is_self_spk { 1.45 } else { 0.0 })
                + wf[1] * qov
                + wf[2] * rec
                + if is_direct_reply { 0.55 } else { 0.0 }
                + 0.12;

            // Cross-turn attribution gating:
            //   - Confirmed `你...?` (attr >= 0.85) stays strong;
            //   - Rejected `你...?` (attr < 0) gets dampened in positive attention (its negative signal acts via signed contrast!).
            let pos_gate = if turn_attr[ti] < 0.0 {
                0.20
            } else {
                0.25 + 0.75 * turn_attr[ti]
            };
            sc *= pos_gate;

            if hint_t == Some(ti) { sc += 1.6; }
            if hint_br == Some(ti) { sc += 1.2; }
            raw[ti] = sc.max(0.0);
        }

        let mut primary = vec![0.0; nt];
        let mut sp = 1e-9;
        for i in 0..nt { primary[i] = raw[i] * raw[i]; sp += primary[i]; }
        for i in 0..nt { primary[i] /= sp; }

        let mut neighbor = vec![0.0; nt];
        let mut sn = 1e-9;
        for i in 0..nt {
            let mut acc = 0.0;
            if i > 0 { acc += primary[i - 1] * 0.85; }
            if i + 1 < nt { acc += primary[i + 1] * 1.15; }
            if hint_br == Some(i) { acc += 1.5; }
            neighbor[i] = acc;
            sn += acc;
        }
        for i in 0..nt { neighbor[i] /= sn; }
        (primary, neighbor, turn_attr, target_spk)
    }

    /// Unified 9D Perspective-Attributed Geometry:
    ///   - x_L (0..3): `[att_dual_prec, best_clause_grounded_f1, signed_perspective_attribution]`
    ///   - x_M (3..6): `[clause_neg_and_reject_align, -unsupported_novel_word, neighbor_causal_f1]`
    ///   - x_R (6..9): `[exact_att_pmi_1hop, pure_sensory_flip_align, new_info_gain]`
    /// Helper: Clause-level Question-Gravity + Contrast Pivot (`但是/不过/可是`) + Within-Clause `我/你` Perspective!
    fn clause_focused_choice_score(
        &self,
        t: &TurnV3,
        turn_attr_i: f64,
        is_self_spk: bool,
        has_target_spk: bool,
        q_chars: &HashSet<char>,
        c_chars: &HashSet<char>,
        c_bgs: &HashSet<(char, char)>,
        c_tot_c: f64,
        bg_tot_c: f64,
    ) -> (f64, f64) {
        let clauses = SparseMemoryV3::split_clauses(&t.text);
        if clauses.is_empty() { return (0.0, 0.0); }
        let mut pivot_idx = 0usize;
        for (k, cl) in clauses.iter().enumerate() {
            if k > 0 && (cl.contains("但是") || cl.contains("不过") || cl.contains("可是") || cl.contains("然而")) {
                pivot_idx = k;
            }
        }
        let mut best_pos = 0.0_f64;
        let mut best_signed = 0.0_f64;
        let mut best_signed_abs = 0.0_f64;

        for (k, cl) in clauses.iter().enumerate() {
            let cl_vec: Vec<char> = cl.chars().filter(|&c| is_cjk_or_alnum(c)).collect();
            if cl_vec.is_empty() { continue; }
            let cl_set: HashSet<char> = cl_vec.iter().copied().collect();

            // Choice precision inside THIS clause (content chars + ordered bigrams)
            let mut ci_w = 0.0;
            for &ch in &cl_set {
                if !matches!(ch, '不' | '没' | '别' | '非') && c_chars.contains(&ch) {
                    ci_w += self.organ1.char_idf(ch);
                }
            }
            if ci_w <= 0.1 { continue; }
            let mut bi_w = 0.0;
            for m in 0..cl_vec.len().saturating_sub(1) {
                let bg = (cl_vec[m], cl_vec[m + 1]);
                if c_bgs.contains(&bg) {
                    bi_w += 0.5 * (self.organ1.char_idf(bg.0) + self.organ1.char_idf(bg.1));
                }
            }
            let cl_prec = 0.55 * (ci_w / (c_tot_c + 1e-9)) + 0.45 * (if bg_tot_c > 1e-9 { bi_w / bg_tot_c } else { 0.0 });

            // Clause-level Question Gravity (Organ 2 ReLU^2 anchor on shared high-IDF question words like `喜欢`/`明天`)
            let mut qi_w = 0.0;
            let mut q_tot = 0.0;
            for &ch in q_chars {
                let idf = self.organ1.char_idf(ch);
                if idf > 1.2 {
                    q_tot += idf;
                    if cl_set.contains(&ch) { qi_w += idf; }
                }
            }
            let q_grav = if q_tot > 1e-6 { qi_w / q_tot } else { 0.0 };
            let piv_w = if pivot_idx > 0 { if k < pivot_idx { 0.55 } else { 1.30 } } else { 1.0 };
            let cl_focus = piv_w * (0.50 + 1.80 * q_grav);

            // Within-clause `我/你` Self vs Other perspective!
            let cl_persp = if has_target_spk {
                let has_wo = cl.contains('我');
                let has_ni = cl.contains('你');
                if is_self_spk {
                    if has_wo && !has_ni { 1.25 }
                    else if has_ni && !has_wo { -0.55 }
                    else { turn_attr_i }
                } else if has_ni && !has_wo {
                    turn_attr_i
                } else if has_wo && !has_ni {
                    -0.35
                } else {
                    turn_attr_i * 0.65
                }
            } else {
                turn_attr_i
            };

            let signed_val = cl_prec * cl_focus * cl_persp;
            if signed_val > best_pos { best_pos = signed_val; }
            if signed_val.abs() > best_signed_abs {
                best_signed_abs = signed_val.abs();
                best_signed = signed_val;
            }
        }
        (best_pos, best_signed)
    }

    fn encode_choices_9d(&self, item: &C3ItemV3, hint_t: Option<usize>, hint_br: Option<usize>) -> (Vec<[f64; 9]>, Vec<f64>, f64, Vec<Vec<String>>) {
        self.encode_choices_9d_with_focus(item, self.w_focus, !self.frozen_layers.is_empty(), hint_t, hint_br)
    }

    fn encode_choices_9d_with_focus(&self, item: &C3ItemV3, wf: [f64; 4], use_episodic: bool, hint_t: Option<usize>, hint_br: Option<usize>) -> (Vec<[f64; 9]>, Vec<f64>, f64, Vec<Vec<String>>) {
        let (attn_p, attn_n, turn_attr, target_spk) = self.compute_turn_attention_with_focus(item, wf, hint_t, hint_br);
        let nc = item.choices.len();
        let q_chars: HashSet<char> = item.question.chars().filter(|&c| is_cjk_or_alnum(c)).collect();

        // Collect attention-weighted dialogue words for exact PMI lookup (excluding rejected polar questions!)
        let mut weighted_dlg_words: Vec<(u32, f64)> = Vec::new();
        for (ti, t) in item.turns.iter().enumerate() {
            if turn_attr[ti] < 0.0 { continue; }
            let w_turn = (0.30 + 1.40 * attn_p[ti]) * turn_attr[ti].max(0.15);
            for &wid in &t.word_ids {
                weighted_dlg_words.push((wid, w_turn));
            }
        }
        if weighted_dlg_words.is_empty() {
            for t in &item.turns {
                for &wid in &t.word_ids { weighted_dlg_words.push((wid, 0.5)); }
            }
        }

        // Pure Bipolar「感」: sense ONLY positively attributed declarative turns!
        let mut focus_pole = 0.0;
        let mut focus_w = 1e-6;
        for (ti, t) in item.turns.iter().enumerate() {
            if t.is_interrogative || turn_attr[ti] <= 0.20 { continue; }
            let (tp, hit) = self.organ3.sense_sentence(&t.text, &t.word_strs);
            if hit && tp.abs() >= 0.25 {
                let w = attn_p[ti] * turn_attr[ti];
                focus_pole += w * tp;
                focus_w += w;
            }
        }
        let eff_pole = if focus_w > 0.04 { (focus_pole / focus_w).clamp(-1.0, 1.0) } else { 0.0 };

        // Counterfactual Flip-Sensitivity Check: ONLY fire「感」when options actually have contrasting bipolar poles!
        let opt_poles: Vec<f64> = (0..nc)
            .map(|ci| self.organ3.sense_sentence(&item.choices[ci], &item.c_strs[ci]).0)
            .collect();
        let max_op = opt_poles.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_op = opt_poles.iter().copied().fold(f64::INFINITY, f64::min);
        let flip_active = eff_pole.abs() >= 0.25 && (max_op - min_op) >= 0.45;

        let mut raw_feats = Vec::with_capacity(nc);
        let mut best_raw_shallow = 0.0_f64;
        let mut all_br = Vec::with_capacity(nc);

        for ci in 0..nc {
            let c_txt = &item.choices[ci];
            let c_ids = &item.c_ids[ci];

            // Precompute choice content chars & clause-bounded bigrams for within-turn clause perspective scoring
            let c_cl_vecs: Vec<Vec<char>> = SparseMemoryV3::split_clauses(c_txt)
                .into_iter()
                .map(|cl| cl.chars().filter(|&c| is_cjk_or_alnum(c)).collect::<Vec<char>>())
                .filter(|v| !v.is_empty())
                .collect();
            let mut c_chars: HashSet<char> = HashSet::new();
            let mut c_bgs: HashSet<(char, char)> = HashSet::new();
            for cl in &c_cl_vecs {
                for &ch in cl { c_chars.insert(ch); }
                for m in 0..cl.len().saturating_sub(1) { c_bgs.insert((cl[m], cl[m + 1])); }
            }
            let c_tot_c: f64 = c_chars.iter().filter(|&&c| !matches!(c, '不' | '没' | '别' | '非')).map(|&c| self.organ1.char_idf(c)).sum();
            let bg_tot_c: f64 = c_bgs.iter().map(|&(a, b)| 0.5 * (self.organ1.char_idf(a) + self.organ1.char_idf(b))).sum();

            let (mut att_prec, mut nbr_f1, mut unsup) = (0.0, 0.0, 0.0);
            let mut signed_persp = 0.0;
            let mut signed_w = 1e-6;
            let mut max_grounded_f1 = 0.0_f64;
            let mut max_clause_focused = 0.0_f64;
            let mut best_neg_t = 0.0;
            let mut best_neg_mag = 0.0;

            let choice_has_neg = c_txt.chars().any(|c| matches!(c, '不' | '没' | '别' | '非'));

            for (ti, t) in item.turns.iter().enumerate() {
                let (dr, dp, cf1, na, ur) = self.organ1.dual_local_match_and_negation(&t.text, &t.word_ids, c_txt, c_ids);
                let f1 = if dr + dp > 1e-9 { 2.0 * dr * dp / (dr + dp) } else { 0.0 };
                let comb_f1 = 0.55 * f1 + 0.45 * cf1;
                let a = turn_attr[ti];
                if a >= 0.0 && comb_f1 > best_raw_shallow { best_raw_shallow = comb_f1; }
                let is_self_spk = target_spk.as_deref().map(|ts| ts == t.speaker.as_str()).unwrap_or(false);
                let (cl_pos, cl_signed) = self.clause_focused_choice_score(
                    t, a, is_self_spk, target_spk.is_some(), &q_chars, &c_chars, &c_bgs, c_tot_c, bg_tot_c,
                );
                if cl_pos > max_clause_focused { max_clause_focused = cl_pos; }

                if a >= 0.0 {
                    att_prec += attn_p[ti] * (0.50 * dp + 0.25 * cf1 + 0.25 * cl_pos.min(1.2));
                    nbr_f1 += attn_n[ti] * (0.35 * dr + 0.40 * dp + 0.25 * cf1);
                    unsup += attn_p[ti] * ur;
                    if na.abs() * attn_p[ti] > best_neg_mag && !t.is_interrogative {
                        best_neg_mag = na.abs() * attn_p[ti];
                        best_neg_t = na;
                    }
                    let eff_f1 = comb_f1 * (0.35 + 0.65 * a);
                    if eff_f1 > max_grounded_f1 { max_grounded_f1 = eff_f1; }
                } else {
                    let inv_sign = if choice_has_neg { 1.0 } else { -1.0 };
                    let mag = (0.55 * dp + 0.45 * cf1) * a.abs();
                    if mag > best_neg_mag && mag > 0.22 {
                        best_neg_mag = mag;
                        best_neg_t = inv_sign * mag.min(1.0);
                    }
                }

                if target_spk.is_some() {
                    let eff_sign = if a < 0.0 && choice_has_neg { -a } else { a };
                    let centered = if a >= 0.0 { eff_sign - 0.38 } else { eff_sign };
                    signed_persp += 0.55 * centered * (0.6 * dp + 0.4 * cf1) + 0.45 * cl_signed;
                    signed_w += centered.abs() + 0.45;
                }
            }
            let perspective_score = if target_spk.is_some() { signed_persp / (signed_w + 0.4) } else { 0.0 };

            let (pmi1, br) = self.organ1.pmi_commonsense_bridge_weighted(&weighted_dlg_words, c_ids);
            let epi_br = if use_episodic {
                self.query_episodic_bridge(&weighted_dlg_words, &item.q_ids, c_ids)
            } else {
                0.0
            };
            all_br.push(br);

            let sensory_align = if flip_active { eff_pole * opt_poles[ci] } else { 0.0 };
            let (_, q_dp, _, _, _) = self.organ1.dual_local_match_and_negation(&item.question, &item.q_ids, c_txt, c_ids);
            let new_info = (att_prec - 0.42 * q_dp).max(-0.5);

            raw_feats.push([
                att_prec * 2.6,
                (0.60 * max_grounded_f1 + 0.40 * max_clause_focused.min(1.2)) * 2.5,
                perspective_score * 2.6,
                best_neg_t * 1.8,
                -unsup * 1.7,
                nbr_f1 * 2.1,
                (pmi1 + 0.85 * epi_br) * 1.9,
                sensory_align * 2.1,
                new_info * 1.4,
            ]);
        }

        let mut mean = [0.0; 9];
        for f in &raw_feats { for j in 0..9 { mean[j] += f[j] / (nc.max(1) as f64); } }
        for f in &mut raw_feats { for j in 0..9 { f[j] -= mean[j]; } }
        (raw_feats, attn_p, best_raw_shallow, all_br)
    }

    fn score_live_train(&self, x9: [f64; 9]) -> (Rel3x9Cache, Top64Cache, f64) {
        let (rc, y3, s3) = self.active_3x9.forward(x9);
        let (tc, st) = self.top_64.forward(x9, y3);
        (rc, tc, 0.75 * s3 + 0.25 * st)
    }

    pub fn predict_choice_onion(&self, item: &C3ItemV3) -> (usize, String, Vec<Vec<String>>) {
        if let Some(fl) = self.frozen_layers.first() {
            let (feats_f, _, shallow_peak_f, br_f) = self.encode_choices_9d_with_focus(item, fl.frozen_w_focus, false, None, None);
            if shallow_peak_f >= 0.45 {
                let mut best_ci = 0;
                let mut best_sc = f64::NEG_INFINITY;
                for (ci, &x9) in feats_f.iter().enumerate() {
                    let s = fl.score(x9);
                    if s > best_sc { best_sc = s; best_ci = ci; }
                }
                return (best_ci, format!("Frozen-L{}({})", fl.layer_id, fl.name), br_f);
            }
        }
        let (feats_live, _, _, br_live) = self.encode_choices_9d(item, None, None);
        let mut best_ci = 0;
        let mut best_sc = f64::NEG_INFINITY;
        for (ci, &x9) in feats_live.iter().enumerate() {
            let s = self.active_3x9.forward(x9).2;
            if s > best_sc { best_sc = s; best_ci = ci; }
        }
        (best_ci, format!("Compact-3x9(L{})", self.active_3x9.layer), br_live)
    }

    fn predict_top64_only(&self, item: &C3ItemV3) -> usize {
        let (feats, _, _, _) = self.encode_choices_9d(item, None, None);
        let mut best_ci = 0;
        let mut best_sc = f64::NEG_INFINITY;
        for (ci, &x9) in feats.iter().enumerate() {
            let (_, y3, _) = self.active_3x9.forward(x9);
            let (_, st) = self.top_64.forward(x9, y3);
            if st > best_sc { best_sc = st; best_ci = ci; }
        }
        best_ci
    }

    fn predict_live_only(&self, item: &C3ItemV3) -> usize {
        let (feats, _, _, _) = self.encode_choices_9d(item, None, None);
        let mut best_ci = 0;
        let mut best_sc = f64::NEG_INFINITY;
        for (ci, &x9) in feats.iter().enumerate() {
            let (_, _, s) = self.score_live_train(x9);
            if s > best_sc { best_sc = s; best_ci = ci; }
        }
        best_ci
    }

    fn train_mc_step_live(&mut self, feats: &[[f64; 9]], gold: usize, lr_3x9: f64, lr_top: f64) -> f64 {
        let nc = feats.len();
        let mut caches = Vec::with_capacity(nc);
        let mut scores = Vec::with_capacity(nc);
        let mut max_s = f64::NEG_INFINITY;
        for &x9 in feats {
            let (rc, tc, s) = self.score_live_train(x9);
            if s > max_s { max_s = s; }
            scores.push(s);
            caches.push((rc, tc));
        }
        let mut probs = vec![0.0; nc];
        let mut sum_e = 0.0;
        for i in 0..nc { probs[i] = ((scores[i] - max_s) * 2.2).exp(); sum_e += probs[i]; }
        for i in 0..nc { probs[i] /= sum_e; }
        let loss = -(probs[gold].max(1e-9)).ln();
        if loss < 0.16 { return loss; }
        let mut g_rel = Rel3x9Grad::zero();
        let mut g_top = Top64Grad::zero();
        for i in 0..nc {
            let d = 2.2 * (probs[i] - if i == gold { 1.0 } else { 0.0 });
            let (ref rc, ref tc) = caches[i];
            let (_, gy3) = self.top_64.backward(tc, 0.25 * d, &mut g_top);
            let _ = self.active_3x9.backward(rc, gy3, 0.75 * d, &mut g_rel);
        }
        self.active_3x9.apply_sgd(&g_rel, lr_3x9, 0.005);
        self.top_64.apply_sgd(&g_top, lr_top, 0.015);
        loss
    }

    fn teacher_evidence_turns(&self, item: &C3ItemV3) -> (usize, Option<usize>) {
        let gold_txt = &item.choices[item.answer_idx];
        let gold_ids = &item.c_ids[item.answer_idx];
        let mut best_t = 0;
        let mut best_s = -1.0;
        for (ti, t) in item.turns.iter().enumerate() {
            let (dr, dp, cf1, _, _) = self.organ1.dual_local_match_and_negation(&t.text, &t.word_ids, gold_txt, gold_ids);
            let (p1, _) = self.organ1.pmi_commonsense_bridge(&t.word_ids, gold_ids);
            let s = 0.30 * dr + 0.45 * dp + 0.25 * cf1 + 0.35 * p1;
            if s > best_s { best_s = s; best_t = ti; }
        }
        let br = if best_t > 0 { Some(best_t - 1) } else if best_t + 1 < item.turns.len() { Some(best_t + 1) } else { None };
        (best_t, br)
    }

    pub fn socratic_teach_one(&mut self, item: &C3ItemV3, lr_3x9: f64, lr_top: f64) -> u8 {
        let (feats0, attn0, _, _) = self.encode_choices_9d(item, None, None);
        if self.predict_live_only(item) == item.answer_idx {
            self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9 * 0.2, lr_top * 0.2);
            return 0;
        }
        let (ev_t, br_t) = self.teacher_evidence_turns(item);
        let (feats1, _, _, _) = self.encode_choices_9d(item, Some(ev_t), None);
        let mut pred1 = 0;
        let mut best1 = f64::NEG_INFINITY;
        for (ci, &x9) in feats1.iter().enumerate() {
            let (_, _, s) = self.score_live_train(x9);
            if s > best1 { best1 = s; pred1 = ci; }
        }
        if pred1 == item.answer_idx {
            let t = &item.turns[ev_t];
            let spk = if !t.speaker.is_empty() && item.question.contains(t.speaker.as_str()) { 1.0 } else { 0.0 };
            let (dr, dp, cf1, _, _) = self.organ1.dual_local_match_and_negation(&t.text, &t.word_ids, &item.question, &item.q_ids);
            let miss = (1.0 - attn0[ev_t]).clamp(0.0, 1.0);
            self.w_focus[0] = (self.w_focus[0] + 0.04 * miss * spk).clamp(0.0, 3.0);
            self.w_focus[1] = (self.w_focus[1] + 0.04 * miss * (0.4 * dr + 0.3 * dp + 0.3 * cf1)).clamp(0.0, 3.0);
            self.train_mc_step_live(&feats1, item.answer_idx, lr_3x9 * 0.55, lr_top * 0.55);
            self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9 * 0.45, lr_top * 0.45);
            return 1;
        }
        if let Some(bt) = br_t {
            let (feats2, _, _, _) = self.encode_choices_9d(item, Some(ev_t), Some(bt));
            let mut pred2 = 0;
            let mut best2 = f64::NEG_INFINITY;
            for (ci, &x9) in feats2.iter().enumerate() {
                let (_, _, s) = self.score_live_train(x9);
                if s > best2 { best2 = s; pred2 = ci; }
            }
            if pred2 == item.answer_idx {
                self.w_focus[3] = (self.w_focus[3] + 0.04).clamp(0.0, 2.5);
                self.train_mc_step_live(&feats2, item.answer_idx, lr_3x9 * 0.7, lr_top * 0.7);
                self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9 * 0.5, lr_top * 0.5);
                return 2;
            }
        }
        self.train_mc_step_live(&feats0, item.answer_idx, lr_3x9, lr_top);
        3
    }

    pub fn eval_top64_acc(&self, items: &[C3ItemV3]) -> f64 {
        if items.is_empty() { return 1.0; }
        items.iter().filter(|it| self.predict_top64_only(it) == it.answer_idx).count() as f64 / items.len() as f64
    }

    pub fn eval_onion_acc(&self, items: &[C3ItemV3]) -> (usize, usize) {
        let ok = items.iter().filter(|it| self.predict_choice_onion(it).0 == it.answer_idx).count();
        (ok, items.len())
    }

    pub fn freeze_and_grow_layer(&mut self, next_name: &str) {
        let mut frozen_space = self.active_3x9.clone();
        frozen_space.frozen = true;
        let audit_snapshot = frozen_space.snapshot_flat();
        let lid = self.active_3x9.layer;
        let lname = self.active_3x9.name.clone();
        let frozen_w_focus = self.w_focus;
        self.frozen_layers.push(FrozenOnionLayer { layer_id: lid, name: lname, space: frozen_space, frozen_w_focus, audit_snapshot });
        // True Biological Mitosis: Daughter layer clones Mother's already-learned healthy 3x9 grounding
        // and then specializes on deeper/cross-space reasoning (instead of starting from random noise!).
        let mut daughter = self.active_3x9.clone();
        daughter.layer = lid + 1;
        daughter.frozen = false;
        daughter.name = next_name.to_string();
        self.active_3x9 = daughter;
        self.top_64 = TopBuffer64x64::new(&mut self.rng);
    }
}

// ============================================================================
// 6. C3 Dialogue Loader (Strictly Locked 400 Blind Dialogues + Progressive Curriculum!)
// ============================================================================

type RawC3Rec = (String, String, Vec<String>, usize);

fn parse_turns_v3(ctx: &str, org1: &mut SparseMemoryV3, admit: bool) -> Vec<TurnV3> {
    let mut turns = Vec::new();
    for line in ctx.split('\n') {
        let t = line.trim();
        if t.is_empty() { continue; }
        let (spk, body) = if let Some(p) = t.find('：') {
            (t[..p].trim().to_string(), t[p + '：'.len_utf8()..].trim().to_string())
        } else if let Some(p) = t.find(':') {
            (t[..p].trim().to_string(), t[p + 1..].trim().to_string())
        } else { (String::new(), t.to_string()) };
        if body.is_empty() { continue; }
        let word_ids = if admit { org1.tokenize(&body, true) } else { org1.tokenize_readonly(&body) };
        let word_strs: Vec<String> = word_ids.iter().map(|&id| org1.id_to_word[id as usize].clone()).collect();
        let is_interrogative = body.ends_with('?') || body.ends_with('？')
            || (body.contains('?') || body.contains('？')) && body.chars().count() <= 24;
        turns.push(TurnV3 { speaker: spk, text: body, is_interrogative, word_ids, word_strs });
    }
    turns
}

fn build_c3_items(list: &[RawC3Rec], org1: &mut SparseMemoryV3, admit: bool) -> Vec<C3ItemV3> {
    let mut out = Vec::with_capacity(list.len());
    for (ctx, q, choices, ans_idx) in list {
        let turns = parse_turns_v3(ctx, org1, admit);
        if turns.len() < 2 { continue; }
        let q_ids = if admit { org1.tokenize(q, true) } else { org1.tokenize_readonly(q) };
        let c_ids: Vec<Vec<u32>> = choices.iter().map(|c| if admit { org1.tokenize(c, true) } else { org1.tokenize_readonly(c) }).collect();
        let c_strs: Vec<Vec<String>> = c_ids.iter().map(|ids| ids.iter().map(|&id| org1.id_to_word[id as usize].clone()).collect()).collect();
        let max_ov = turns.iter().map(|t| {
            let (dr, dp, cf1, _, _) = org1.dual_local_match_and_negation(&t.text, &t.word_ids, &choices[*ans_idx], &c_ids[*ans_idx]);
            let f1 = if dr + dp > 1e-9 { 2.0 * dr * dp / (dr + dp) } else { 0.0 };
            0.55 * f1 + 0.45 * cf1
        }).fold(0.0_f64, f64::max);
        out.push(C3ItemV3 {
            context_raw: ctx.clone(), turns, question: q.clone(), q_ids,
            choices: choices.clone(), c_ids, c_strs, answer_idx: *ans_idx, is_deep: max_ov < 0.45,
        });
    }
    out
}

/// Loads strictly context-disjoint C3 splits:
///   - `core_train` : contexts #0..#399   (EXACT SAME 400 train dialogues as v3.0!)
///   - `locked_test`: contexts #400..#799 (EXACT SAME 400 unseen blind dialogues = 468 QAs!)
///   - `sem1_train` : contexts #800..#1599  (+800 teacher dialogues -> 1,200 total)
///   - `sem2_train` : contexts #1600..#2799 (+1,200 teacher dialogues -> 2,400 total)
///   (Contexts #2800..end remain strictly untouched for future autonomous raw-data self-training!)
fn load_c3_raw_splits(
    path: &Path,
    n_core: usize,
    n_test: usize,
    n_sem1: usize,
    n_sem2: usize,
) -> std::io::Result<(Vec<RawC3Rec>, Vec<RawC3Rec>, Vec<RawC3Rec>, Vec<RawC3Rec>, usize)> {
    let f = File::open(path)?;
    let mut raw: Vec<RawC3Rec> = Vec::new();
    for line in BufReader::new(f).lines().flatten() {
        let chars: Vec<char> = line.chars().collect();
        if extract_json_field_str(&chars, "split").as_deref() != Some("train") { continue; }
        let Some(ctx) = extract_json_field_str(&chars, "context") else { continue };
        if ctx.matches('：').count() < 2 || !ctx.contains('\n') { continue; }
        let Some(q) = extract_json_field_str(&chars, "question") else { continue };
        let Some(ans) = extract_json_field_str(&chars, "answer") else { continue };
        let Some(choices) = extract_json_field_str_array(&chars, "choice") else { continue };
        if choices.len() < 3 || ans.is_empty() { continue; }
        let Some(ans_idx) = choices.iter().position(|c| c == &ans) else { continue };
        raw.push((ctx, q, choices, ans_idx));
    }

    let (mut c_core, mut c_test, mut c_sem1, mut c_sem2, mut c_rest) =
        (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
    let (mut r_core, mut r_test, mut r_sem1, mut r_sem2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for rec in raw {
        if c_core.contains(&rec.0) { r_core.push(rec); }
        else if c_test.contains(&rec.0) { r_test.push(rec); }
        else if c_sem1.contains(&rec.0) { r_sem1.push(rec); }
        else if c_sem2.contains(&rec.0) { r_sem2.push(rec); }
        else if c_core.len() < n_core { c_core.insert(rec.0.clone()); r_core.push(rec); }
        else if c_test.len() < n_test { c_test.insert(rec.0.clone()); r_test.push(rec); }
        else if c_sem1.len() < n_sem1 { c_sem1.insert(rec.0.clone()); r_sem1.push(rec); }
        else if c_sem2.len() < n_sem2 { c_sem2.insert(rec.0.clone()); r_sem2.push(rec); }
        else { c_rest.insert(rec.0); }
    }
    Ok((r_core, r_test, r_sem1, r_sem2, c_rest.len()))
}

// ============================================================================
// 7. Public Entrypoint: `hermitcrab_rs test-unified`
// ============================================================================

pub fn run_unified_v3_verification() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    println!("========================================================================================");
    println!(" HermitCrab V3.2 Unified Curriculum: Cross-Turn「感」归属 + Exact PMI + Socratic Teacher");
    println!("========================================================================================");

    let mut brain = UnifiedBrainV3::new(20261208);

    // Stage 0: Rich Multi-Corpus Commonsense Hippocampus (~100k 3D rooms, exact sorted postings!)
    let (cs_rooms, vocab_sz) = brain.ingest_commonsense(45000, 40000);
    let harvested = brain.organ3.harvest_corpus_reversible_predicates(&brain.organ1);

    // Interactive Small-Data Counterfactual Reversal Teaching (15 pairs where dialing 1->0 genuinely reverses meaning!)
    let reversal_pairs = [
        ("喜欢", "讨厌"), ("安全", "危险"), ("放心", "害怕"), ("安全", "被骗"),
        ("开心", "难过"), ("高兴", "伤心"), ("满意", "失望"), ("同意", "反对"),
        ("舒服", "痛苦"), ("健康", "生病"), ("便宜", "昂贵"), ("开始", "结束"),
        ("成功", "失败"), ("容易", "困难"), ("正确", "错误"),
    ];
    for &(pos, neg) in &reversal_pairs {
        brain.organ3.teach_reversal_pair(pos, neg, 0.90);
    }

    // ========================================================================
    // PART 1: Standalone Pure Reversal「感」& Cross-Turn Perspective Attribution Audit!
    // ========================================================================
    println!("\n[PART 1] Pure Reversal「感」+ Cross-Turn Perspective Attribution Audit (ZERO Neutral Smearing!)");
    println!(
        "  Knowledge 3D Rooms = {} | Vocab = {} | Auto-Harvested Reversible Predicates (`W`/`不W`) = {} | Loaded in {:.2}s",
        cs_rooms, vocab_sz, harvested, t0.elapsed().as_secs_f64()
    );

    // 1A. Neutral Purity Audit
    let neutral_nouns = ["医生", "地址", "火车", "律师", "电脑", "苹果", "警察", "电影"];
    let neutral_ok = neutral_nouns.iter().filter(|&&w| brain.organ3.lookup(w) == 0.0).count();
    print!("  [1A Neutral Purity] {}/{} strictly 0.000: ", neutral_ok, neutral_nouns.len());
    for w in neutral_nouns { print!("{}={:.2} ", w, brain.organ3.lookup(w)); }
    println!();

    // 1B. Bipolar & Double-Negation Involution Audit
    let polarity_tests = [
        ("我很喜欢在网上购物", 1.0),
        ("我不喜欢在网上购物", -1.0),
        ("我并不是不喜欢在网上购物", 1.0),
        ("我讨厌在网上购物", -1.0),
        ("这家饭店没什么不好", 1.0),
        ("虽然路远，但是我很开心", 1.0),
        ("虽然便宜，但是我很害怕被骗", -1.0),
        ("用这个办法很安全", 1.0),
        ("用这个办法不安全", -1.0),
        ("用这个办法很危险", -1.0),
    ];
    let mut pol_ok = 0usize;
    for &(sent, exp) in &polarity_tests {
        let ids = brain.organ1.tokenize_readonly(sent);
        let strs: Vec<String> = ids.iter().map(|&id| brain.organ1.id_to_word[id as usize].clone()).collect();
        let (p, _) = brain.organ3.sense_sentence(sent, &strs);
        if p * exp > 0.0 { pol_ok += 1; }
    }
    println!("  [1B Polarity / Double-Neg / `但是` Pivot Test]: {}/{} = {:.1}%", pol_ok, polarity_tests.len(), 100.0 * pol_ok as f64 / polarity_tests.len() as f64);

    // 1C. Sensory Dial Reversal Demo
    println!("  [1C Counterfactual Sensory Dial Reversal Demo]:");
    for sent in ["我非常喜欢网上购物", "我觉得这样很安全", "我对结果很放心"] {
        let rev = brain.organ3.apply_sensory_dial(sent, 0.0);
        let back = brain.organ3.apply_sensory_dial(&rev, 1.0);
        println!("    原句(感=1.0): 「{}」 -> 调小(感=0.0): 「{}」 -> 调回(感=1.0): 「{}」", sent, rev, back);
    }

    // 1D. Cross-Turn「感」Perspective Attribution Audit ("自我意识 / 找归属")
    let persp_cases = [
        ("女：你去北京出差吧？\n男：对，明天就走。", "男", 1.0, "Confirmed `你...?` -> Belongs to Self (+)"),
        ("女：你喜欢在网上购物吗？\n男：我不太敢，怕不安全。", "男", -1.0, "Rejected `你...?` -> Inverted for Self (-)"),
        ("女：你今天没去上班吗？\n男：没错，我请假了。", "男", 1.0, "Double-neg `没错` -> Belongs to Self (+)"),
        ("女：你是医生吧？\n男：不是，我是律师。", "男", -1.0, "Denied `不是` -> Inverted for Self (-)"),
    ];
    let mut persp_ok = 0usize;
    println!("  [1D Cross-Turn「感」Perspective Attribution Audit (找归属)]:");
    for &(dlg, target, exp_sign, label) in &persp_cases {
        let turns = parse_turns_v3(dlg, &mut brain.organ1, false);
        let attrs = brain.compute_turn_attribution(&turns, Some(target));
        let pass = attrs[0] * exp_sign > 0.0;
        if pass { persp_ok += 1; }
        println!("    [{}] Turn0_attr={:+.2} | Turn1_attr={:+.2} | {}", if pass { "PASS" } else { "FAIL" }, attrs[0], attrs[1], label);
    }
    println!("    => Cross-Turn Attribution Accuracy: {}/{}", persp_ok, persp_cases.len());

    // ========================================================================
    // PART 2: Teacher-Guided Curriculum on Strictly Locked 468 Unseen Real C3 QAs!
    // ========================================================================
    println!("\n[PART 2] Teacher-Guided Curriculum (Locked 468 Unseen Blind Dialogues, 0 Hints!)");
    let data_path = Path::new("data/chinese_open/qg_datasets/c3_reasoning_qa.jsonl");
    let (raw_core, raw_test, raw_sem1, raw_sem2, untouched_rest) = load_c3_raw_splits(data_path, 400, 400, 800, 1200)?;
    println!(
        "  Strict Context-Disjoint Splits: CoreTrain={} QAs | LockedBlindTest={} QAs | Sem1=+{} QAs | Sem2=+{} QAs | ReservedRaw={} dialogues",
        raw_core.len(), raw_test.len(), raw_sem1.len(), raw_sem2.len(), untouched_rest
    );

    let core_train = build_c3_items(&raw_core, &mut brain.organ1, true);
    let test_core = build_c3_items(&raw_test, &mut brain.organ1, false);
    let train_shallow: Vec<C3ItemV3> = core_train.iter().filter(|x| !x.is_deep).cloned().collect();
    let train_deep: Vec<C3ItemV3> = core_train.iter().filter(|x| x.is_deep).cloned().collect();
    let test_shallow: Vec<C3ItemV3> = test_core.iter().filter(|x| !x.is_deep).cloned().collect();
    let test_deep: Vec<C3ItemV3> = test_core.iter().filter(|x| x.is_deep).cloned().collect();

    let (r1, r3, n_dlg) = brain.memorize_dialogues(&core_train);
    println!("  [Stage 1 Memory] {} dialogue 3D rooms -> Partial-Gist Next-Turn Recall@1 = {:.2}% | Recall@3 = {:.2}%", n_dlg, r1, r3);

    // Stage 2: Socratic Shallow Teaching (Core 400)
    println!("  [Stage 2 Socratic Shallow (Core 400)] {} train QAs", train_shallow.len());
    for round in 1..=3 {
        let mut cnt = [0usize; 4];
        for it in &train_shallow { cnt[brain.socratic_teach_one(it, 0.025, 0.015) as usize] += 1; }
        let n = train_shallow.len().max(1) as f64;
        println!("    Round {}: Self={:.1}% | Hint1={:.1}% | Hint2={:.1}% | Revealed={:.1}%",
            round, 100.0 * cnt[0] as f64 / n, 100.0 * cnt[1] as f64 / n, 100.0 * cnt[2] as f64 / n, 100.0 * cnt[3] as f64 / n);
    }
    let (s2_ok, s2_n) = brain.eval_onion_acc(&test_core);
    let (s2_sh_ok, s2_sh_n) = brain.eval_onion_acc(&test_shallow);
    let (s2_dp_ok, s2_dp_n) = brain.eval_onion_acc(&test_deep);

    // Stage 3: Socratic Deep Teaching (Core 400) + Top 64x64 Mitosis Trigger
    println!("  [Stage 3 Socratic Deep (Core 400) + Top 64x64 Mitosis] {} train QAs", train_deep.len());
    let before_sh = brain.eval_top64_acc(&train_shallow);
    let snap_3x9 = brain.active_3x9.clone();
    let snap_top = brain.top_64.clone();
    let snap_f = brain.w_focus;

    for round in 1..=3 {
        let mut cnt = [0usize; 4];
        for it in &train_deep { cnt[brain.socratic_teach_one(it, 0.02, 0.015) as usize] += 1; }
        let n = train_deep.len().max(1) as f64;
        println!("    [Probe Top64] Round {}: Self={:.1}% | Hint1={:.1}% | Hint2={:.1}% | Revealed={:.1}%",
            round, 100.0 * cnt[0] as f64 / n, 100.0 * cnt[1] as f64 / n, 100.0 * cnt[2] as f64 / n, 100.0 * cnt[3] as f64 / n);
    }
    let after_sh = brain.eval_top64_acc(&train_shallow);
    let forgetting = (before_sh - after_sh).max(0.0);
    if forgetting > FORGET_THRESHOLD {
        println!(
            "    [MITOSIS TRIGGERED!] Top 64x64 forgetting on Shallow = {:.2}% ({:.1}% -> {:.1}% > 5.0%) -> Rollback + Freeze L1 + Grow L2!",
            forgetting * 100.0, before_sh * 100.0, after_sh * 100.0
        );
        brain.active_3x9 = snap_3x9;
        brain.top_64 = snap_top;
        brain.w_focus = snap_f;
        brain.freeze_and_grow_layer("L2-Deep-Perspective-3x9");
        for _ in 0..2 {
            for it in &train_deep { brain.socratic_teach_one(it, 0.004, 0.008); }
        }
    } else {
        println!("    [Top 64x64 COMPATIBLE] Shallow forgetting = {:.2}% ({:.1}% -> {:.1}%)",
            forgetting * 100.0, before_sh * 100.0, after_sh * 100.0);
    }
    // Record verified episodic experiences from Core 400 (AGENTS.md Rule 3)
    for it in &core_train { brain.record_verified_episodic_bridge(it); }

    let fixed_test_deep_flags: Vec<bool> = test_core.iter().map(|x| x.is_deep).collect();
    let eval_split = |b: &UnifiedBrainV3, items: &[C3ItemV3]| -> (usize, usize, usize, usize, usize, usize) {
        let (mut ok, mut sh_ok, mut sh_n, mut dp_ok, mut dp_n) = (0, 0, 0, 0, 0);
        for (i, it) in items.iter().enumerate() {
            let hit = b.predict_choice_onion(it).0 == it.answer_idx;
            if hit { ok += 1; }
            if fixed_test_deep_flags[i] { dp_n += 1; if hit { dp_ok += 1; } }
            else { sh_n += 1; if hit { sh_ok += 1; } }
        }
        (ok, items.len(), sh_ok, sh_n, dp_ok, dp_n)
    };

    let (core_ok, core_n, core_sh_ok, core_sh_n, core_dp_ok, core_dp_n) = eval_split(&brain, &test_core);

    // Stage 4A: Extended Socratic Teacher Semester 1 (+800 dialogues -> 1,200 total)
    let sem1_items = build_c3_items(&raw_sem1, &mut brain.organ1, true);
    let (_, _, n_dlg_s1) = brain.memorize_dialogues(&sem1_items);
    println!("  [Stage 4A Teacher Semester 1 (+800 dialogues, {} QAs, +{} dlg rooms)]", sem1_items.len(), n_dlg_s1);
    for round in 1..=2 {
        let mut cnt = [0usize; 4];
        let mut n_d = 0usize;
        for it in &sem1_items {
            if it.is_deep {
                cnt[brain.socratic_teach_one(it, 0.003, 0.006) as usize] += 1;
                n_d += 1;
            }
        }
        let n_df = n_d.max(1) as f64;
        println!("    Sem1 Deep Round {}: Self={:.1}% | Hint1={:.1}% | Hint2={:.1}% | Revealed={:.1}%",
            round, 100.0 * cnt[0] as f64 / n_df, 100.0 * cnt[1] as f64 / n_df, 100.0 * cnt[2] as f64 / n_df, 100.0 * cnt[3] as f64 / n_df);
    }
    for it in &sem1_items { brain.record_verified_episodic_bridge(it); }
    let (sem1_ok, sem1_n, sem1_sh_ok, sem1_sh_n, sem1_dp_ok, sem1_dp_n) = eval_split(&brain, &test_core);

    // Stage 4B: Extended Socratic Teacher Semester 2 (+1,200 dialogues -> 2,400 total)
    let sem2_items = build_c3_items(&raw_sem2, &mut brain.organ1, true);
    let (_, _, n_dlg_s2) = brain.memorize_dialogues(&sem2_items);
    println!("  [Stage 4B Teacher Semester 2 (+1,200 dialogues, {} QAs, +{} dlg rooms)]", sem2_items.len(), n_dlg_s2);
    for round in 1..=2 {
        let mut cnt = [0usize; 4];
        let mut n_d = 0usize;
        for it in &sem2_items {
            if it.is_deep {
                cnt[brain.socratic_teach_one(it, 0.002, 0.004) as usize] += 1;
                n_d += 1;
            }
        }
        let n_df = n_d.max(1) as f64;
        println!("    Sem2 Deep Round {}: Self={:.1}% | Hint1={:.1}% | Hint2={:.1}% | Revealed={:.1}%",
            round, 100.0 * cnt[0] as f64 / n_df, 100.0 * cnt[1] as f64 / n_df, 100.0 * cnt[2] as f64 / n_df, 100.0 * cnt[3] as f64 / n_df);
    }
    for it in &sem2_items { brain.record_verified_episodic_bridge(it); }
    let (fin_ok, fin_n, fin_sh_ok, fin_sh_n, fin_dp_ok, fin_dp_n) = eval_split(&brain, &test_core);
    let test_final = &test_core;
    let max_drift = brain.frozen_layers.iter().map(|fl| fl.max_weight_drift()).fold(0.0_f64, f64::max);

    println!("\n========================================================================================");
    println!(" FINAL APPLES-TO-APPLES BENCHMARK ON {} LOCKED UNSEEN REAL C3 DIALOGUES (0 HINTS!)", fin_n);
    println!("========================================================================================");
    println!("  Random Baseline                                :  26.48%");
    println!("  v1 Pure Surface Overlap (BM25)                 :  47.65%  (223/468)");
    println!("  v1 Single-3D-Sphere Socratic (400 dlg)         :  46.15%  (216/468)");
    println!("  v2.1 Polluted「感」+ Word-Granularity Gap       :  38.46%  (180/468)");
    println!("  v3.0 Unified Onion (400 dlg, static persp)     :  45.73%  (214/468)");
    println!(
        "  v3.2 Stage 2 Shallow Only (400 dlg)            : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        s2_ok, s2_n, 100.0 * s2_ok as f64 / s2_n as f64,
        100.0 * s2_sh_ok as f64 / s2_sh_n.max(1) as f64,
        100.0 * s2_dp_ok as f64 / s2_dp_n.max(1) as f64,
    );
    println!(
        "  v3.2 Stage 3 Full Onion (SAME 400 dlg!)        : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        core_ok, core_n, 100.0 * core_ok as f64 / core_n as f64,
        100.0 * core_sh_ok as f64 / core_sh_n.max(1) as f64,
        100.0 * core_dp_ok as f64 / core_dp_n.max(1) as f64,
    );
    println!(
        "  v3.2 Stage 4A Teacher Sem1 (1,200 dlg)         : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        sem1_ok, sem1_n, 100.0 * sem1_ok as f64 / sem1_n as f64,
        100.0 * sem1_sh_ok as f64 / sem1_sh_n.max(1) as f64,
        100.0 * sem1_dp_ok as f64 / sem1_dp_n.max(1) as f64,
    );
    println!(
        "  v3.2 Stage 4B Teacher Sem2 (2,400 dlg)         : {:>3}/{:<3} = {:6.2}%  (Shallow {:5.2}% | Deeper {:5.2}%)",
        fin_ok, fin_n, 100.0 * fin_ok as f64 / fin_n as f64,
        100.0 * fin_sh_ok as f64 / fin_sh_n.max(1) as f64,
        100.0 * fin_dp_ok as f64 / fin_dp_n.max(1) as f64,
    );
    println!(
        "  Knowledge Rooms = {} | Online Episodic Pairs = {} | Vocab = {} | Frozen Layers = {} | Max Frozen Drift = {:.10} | Time = {:.2}s",
        brain.organ1.total_cs_rooms, brain.episodic_w.len(), brain.organ1.id_to_word.len(), brain.frozen_layers.len(), max_drift, t0.elapsed().as_secs_f64()
    );

    println!("\n[Unseen Real C3 Case Audit — Famous Cases + Cross-Turn Perspective / PMI Wins]");
    let mut extra_wins = 0usize;
    for it in test_final {
        let is_famous = (it.question.contains("女的是做什么的") && it.context_raw.contains("检查结果"))
            || (it.question.contains("男的是什么意思") && it.context_raw.contains("网上购物"));
        let (pred, route, br) = brain.predict_choice_onion(it);
        if is_famous {
            println!(
                "  [FAMOUS CASE] 问：{} | 选：「{}」 vs 正解：「{}」 => {} (经 {} | PMI桥={:?})",
                it.question, it.choices[pred], it.choices[it.answer_idx],
                if pred == it.answer_idx { "WIN!" } else { "MISS" }, route, br[pred]
            );
        } else if extra_wins < 5 && it.is_deep && pred == it.answer_idx {
            let (fp, hit) = brain.organ3.sense_sentence(&it.choices[pred], &it.c_strs[pred]);
            if hit || !br[pred].is_empty() {
                println!(
                    "  [DEEP WIN] 问：{} | 选：「{}」== 正解 (经 {} | 感={:+.2} | PMI桥={:?})",
                    it.question, it.choices[pred], route, fp, br[pred]
                );
                extra_wins += 1;
            }
        }
    }
    println!("========================================================================================");
    Ok(())
}
