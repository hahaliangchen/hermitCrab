//! Streamlined Hippocampus (Part 1 of the Dual-Brain Architecture).
//!
//! Pure memory + mechanical structural substitution ONLY — ZERO reasoning/intelligence logic,
//! ZERO `jieba`, ZERO hardcoded Chinese keyword/stopword/template tables:
//! 1. **Direct Inheritance**: `SlimHippocampus::inherit_organ1` directly inherits all already-learned
//!    Grade 1–6 textbook rooms (`36,140` rooms) and mines the dictionary-free `SelfMinedLexicon`
//!    directly over them without touching a single bit of the frozen source memory.
//! 2. **Append-Only 3D Sparse Rooms & Enumeration (Vocab 1, 0-Drift)**: Every new sentence appends
//!    a fresh orthogonal 3D room (`e1 ⊥ e2`) behind earlier rooms (`max_flipped_bits == 0`), with
//!    `recall_top_k`, `rooms_with_word`, `cooccurring_rooms`, and `enumerate_slot_fillers`.
//! 3. **Cloze Recall**: Given any learned sentence with 1 or more words blanked out
//!    (`___` / `[MASK]` / `□`), recover the exact missing words from witness 3D rooms; abstain on
//!    unseen sentences.
//! 4. **Pure Structural Substitution & Simple Sentence Generation**: Two-sided outer-interface
//!    matching (`fit = sqrt(left_cos * right_cos)`) + direct same-frame enumeration over all
//!    inherited & appended rooms identifies substitutable slots vs structural skeleton and swaps
//!    words freely without judging semantic truth, plus template-free `speak_from_words`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::time::Instant;

use crate::domain_mining::lexicon::SelfMinedLexicon;
use crate::math3d::{dot3, unit3, FastRng};
use crate::school_grade1::{add3, is_cjk, scale3, sub3, TextbookMemoryOrgan1};
use crate::school_grade4::audit::MemoryPrefix;
use crate::school_grade4::graduate_grade1_to_4;
use crate::{school_grade5, school_grade6};

const MAX_CONTEXT_FEATURES: usize = 24;
const MAX_POSTING_NOMINATION: usize = 512;
const MIN_PARADIGM_FIT: f64 = 0.25;
const HUB_DF_RATIO: f64 = 0.25;
pub(crate) mod consolidation;
mod frames;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfaceToken {
    Word(String),
    Punct(String),
}

impl SurfaceToken {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Word(s) | Self::Punct(s) => s.as_str(),
        }
    }

    pub fn is_word(&self) -> bool {
        matches!(self, Self::Word(_))
    }
}

#[derive(Clone, Debug)]
pub struct SparseRoom3D {
    pub text: String,
    pub tokens: Vec<SurfaceToken>,
    pub e1: [f64; 3],
    pub e2: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct RoomPosting {
    pub room_id: u32,
    pub tok_pos: u16,
    pub vec3: [f64; 3],
}

/// Bit-exact prefix snapshot proving append-only learning never drifts old rooms or postings.
#[derive(Clone, Debug)]
pub struct HippocampusPrefix {
    room_count: usize,
    vocab_count: usize,
    room_texts: Vec<String>,
    room_axes_bits: Vec<[u64; 6]>,
    posting_prefix_lens: Vec<usize>,
    posting_prefix_bits: Vec<Vec<(u32, u16, [u64; 3])>>,
}

impl HippocampusPrefix {
    pub fn capture(h: &SlimHippocampus) -> Self {
        let room_texts = h.rooms.iter().map(|r| r.text.clone()).collect();
        let room_axes_bits = h
            .rooms
            .iter()
            .map(|r| {
                [
                    r.e1[0].to_bits(),
                    r.e1[1].to_bits(),
                    r.e1[2].to_bits(),
                    r.e2[0].to_bits(),
                    r.e2[1].to_bits(),
                    r.e2[2].to_bits(),
                ]
            })
            .collect();
        let posting_prefix_lens = h.postings.iter().map(Vec::len).collect();
        let posting_prefix_bits = h
            .postings
            .iter()
            .map(|ps| {
                ps.iter()
                    .map(|p| {
                        (
                            p.room_id,
                            p.tok_pos,
                            [
                                p.vec3[0].to_bits(),
                                p.vec3[1].to_bits(),
                                p.vec3[2].to_bits(),
                            ],
                        )
                    })
                    .collect()
            })
            .collect();
        Self {
            room_count: h.rooms.len(),
            vocab_count: h.id_to_word.len(),
            room_texts,
            room_axes_bits,
            posting_prefix_lens,
            posting_prefix_bits,
        }
    }

    /// Returns `Ok(0)` iff every earlier room and posting prefix is bit-identical (`max_flipped_bits == 0`).
    pub fn verify(&self, h: &SlimHippocampus) -> Result<u32, String> {
        if h.rooms.len() < self.room_count {
            return Err("hippocampus shrunk rooms".into());
        }
        if h.id_to_word.len() < self.vocab_count {
            return Err("hippocampus shrunk vocab".into());
        }
        let mut max_flipped = 0u32;
        for i in 0..self.room_count {
            if h.rooms[i].text != self.room_texts[i] {
                return Err(format!("room #{i} text mutated"));
            }
            let now = [
                h.rooms[i].e1[0].to_bits(),
                h.rooms[i].e1[1].to_bits(),
                h.rooms[i].e1[2].to_bits(),
                h.rooms[i].e2[0].to_bits(),
                h.rooms[i].e2[1].to_bits(),
                h.rooms[i].e2[2].to_bits(),
            ];
            for k in 0..6 {
                max_flipped = max_flipped.max((now[k] ^ self.room_axes_bits[i][k]).count_ones());
            }
        }
        for wid in 0..self.vocab_count {
            let need = self.posting_prefix_lens[wid];
            if h.postings[wid].len() < need {
                return Err(format!("vocab #{wid} postings shrunk"));
            }
            for j in 0..need {
                let p = h.postings[wid][j];
                let old = self.posting_prefix_bits[wid][j];
                if p.room_id != old.0 || p.tok_pos != old.1 {
                    return Err(format!("vocab #{wid} posting #{j} shifted"));
                }
                for k in 0..3 {
                    max_flipped = max_flipped.max((p.vec3[k].to_bits() ^ old.2[k]).count_ones());
                }
            }
        }
        if max_flipped > 0 {
            Err(format!(
                "frozen hippocampus drift: max_flipped_bits={max_flipped}"
            ))
        } else {
            Ok(0)
        }
    }
}

/// Result of blank-filling memory recall (`fill_cloze`).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ClozeResult {
    pub filled_slots: Vec<String>,
    pub reconstructed: String,
    pub witness_room: usize,
    pub witness_text: String,
    pub recall_score: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwapSource {
    DirectSameFrame,
    TwoSidedInterface,
}

#[derive(Clone, Debug)]
pub struct SwapCandidate {
    pub word: String,
    pub fit: f64,
    pub support: usize,
    pub source: SwapSource,
}

#[derive(Clone, Debug)]
pub enum TokenSlotRole {
    Punct(String),
    Skeleton {
        word: String,
        df: u32,
    },
    Substitutable {
        word: String,
        df: u32,
        candidates: Vec<SwapCandidate>,
    },
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct StructuralAnalysis {
    pub original: String,
    pub roles: Vec<TokenSlotRole>,
}

#[derive(Clone, Debug)]
pub struct GeneratedSentence {
    pub text: String,
    pub swaps: Vec<(String, String, f64, SwapSource)>,
    pub base_room: Option<usize>,
}

/// Purely mechanical structural equivalence set discovered by the hippocampus
/// (words interchangeable in the same multi-sided structural frame — ZERO semantic judgment).
#[derive(Clone, Debug)]
pub struct StructuralRelationSet {
    pub slot_word: String,
    pub frame_label: String,
    pub members: Vec<(String, f64)>,
}

/// One contrasting slot aligned between two clauses sharing a structural skeleton.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotContrast {
    /// Offsets into the two original word streams. Equal spellings may recur.
    pub starts: [usize; 2],
    pub skeleton_key: String,
    pub anchor_frame: (Option<String>, Option<String>),
    pub left_span: Vec<String>,
    pub right_span: Vec<String>,
}

/// Result of Door-1 hippocampal parallel clause comparison (same skeleton vs different slots).
#[derive(Clone, Debug)]
pub struct ParallelContrast {
    #[allow(dead_code)]
    pub skeleton: Vec<String>,
    pub slots: Vec<SlotContrast>,
}

/// Aggregated slot-attribute equivalence group discovered from parallel V-conflicts.
#[derive(Clone, Debug)]
pub struct SlotGroup {
    pub skeleton_key: String,
    pub anchor_frame: (Option<String>, Option<String>),
    pub members: BTreeSet<String>,
}

/// Door-1 passage-level comparison: which sentences have V-conflicts, which slot-attribute
/// groups emerge, and any boundary split hints from contrasting glued spans.
#[derive(Clone, Debug, Default)]
pub struct PassageComparison {
    pub contrasts: Vec<([usize; 2], Vec<SlotContrast>)>,
    pub conflicts: BTreeSet<(usize, usize)>,
    pub slot_groups: Vec<SlotGroup>,
    pub split_hints: Vec<(String, Vec<String>)>,
}

/// Normalized two-sided distributional interface feature key (strictly corpus-derived).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CtxKey {
    Edge,
    Tok(String),
    Tok2(String, String),
    Char(char),
}

/// Fast sparse inverted index for on-demand two-sided structural peer lookup (scales to 36k+ rooms in ms).
#[derive(Default)]
struct InterfaceIndex {
    profiles: Vec<[Vec<(CtxKey, f64)>; 2]>,
    inv: [HashMap<CtxKey, Vec<u32>>; 2],
}

fn cosine_sorted(a: &[(CtxKey, f64)], b: &[(CtxKey, f64)]) -> f64 {
    let mut i = 0;
    let mut j = 0;
    let mut sum = 0.0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                sum += a[i].1 * b[j].1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    sum.clamp(0.0, 1.0)
}

fn is_punct_char(c: char) -> bool {
    matches!(
        c,
        '，' | '。' | '！' | '？' | '；' | '：' | '、' | '“' | '”' | '‘' | '’' | '（' | '）'
            | ',' | '.' | '!' | '?' | ';' | ':' | '(' | ')'
    )
}

/// Streamlined Hippocampus (Vocab 1 + Append-Only 3D Sparse Rooms + Cloze + Structural Swap).
pub struct SlimHippocampus {
    pub(crate) shortcuts: std::sync::Arc<consolidation::Shortcuts>,
    pub(crate) lexicon: SelfMinedLexicon,
    pub(crate) shared_blocks: bool,
    pub(crate) frames: Option<frames::Frames>,
    pub word_to_id: HashMap<String, u32>,
    pub id_to_word: Vec<String>,
    pub df: Vec<u32>,
    pub postings: Vec<Vec<RoomPosting>>,
    pub rooms: Vec<SparseRoom3D>,
    rng: FastRng,
    interface: InterfaceIndex,
}

impl SlimHippocampus {
    /// Directly inherit an already-learned frozen `TextbookMemoryOrgan1` (e.g., all 36,140
    /// Grade 1–6 textbook rooms) without modifying a single bit of `base`!
    /// Reuses `base.rooms` & their exact `e1` room axes, and mines the dictionary-free
    /// `SelfMinedLexicon` directly over all inherited rooms.
    pub fn inherit_organ1(base: &TextbookMemoryOrgan1, seed: u64) -> Self {
        let lexicon = SelfMinedLexicon::mine(base.rooms.iter().map(|r| r.text.as_str()));
        let mut h = Self {
            shortcuts: Default::default(),
            lexicon,
            shared_blocks: false,
            frames: None,
            word_to_id: HashMap::new(),
            id_to_word: Vec::new(),
            df: Vec::new(),
            postings: Vec::new(),
            rooms: Vec::with_capacity(base.rooms.len()),
            rng: FastRng::new(seed),
            interface: InterfaceIndex::default(),
        };
        for r in &base.rooms {
            h.ingest_line_with_axis(&r.text, Some(r.e1));
        }
        h.rebuild_interface_index();
        h
    }

    /// Build a standalone hippocampus from raw Chinese sentences (used in small unit tests).
    pub fn from_corpus<'a>(lines: impl IntoIterator<Item = &'a str>, seed: u64) -> Self {
        Self::from_blocks(lines, seed, None, None)
    }

    pub(crate) fn from_blocks<'a>(
        lines: impl IntoIterator<Item = &'a str>,
        seed: u64,
        previous: Option<&Self>,
        blocks: Option<&BTreeSet<String>>,
    ) -> Self {
        let collected: Vec<&str> = lines
            .into_iter()
            .map(str::trim)
            .filter(|s| s.chars().filter(|&c| is_cjk(c)).count() >= 3)
            .collect();
        let mut lexicon = SelfMinedLexicon::mine(collected.iter().copied());
        if let Some(old) = previous {
            lexicon.inherit(&old.lexicon);
            for w in old.shortcuts.verified_words() {
                if old.word_to_id.contains_key(w) {
                    lexicon.confirm_block(w);
                }
            }
        }
        Self::rescue_frame_spans(&collected, &mut lexicon, None);
        if let Some(words) = blocks {
            for word in words {
                lexicon.confirm_block(word);
            }
        }
        let mut h = Self::with_lexicon(lexicon, seed, blocks.is_some());
        // Keep the old ID prefix, but no old postings or artificial frequencies.
        if let Some(old) = previous {
            h.frames.clone_from(&old.frames);
            for w in &old.id_to_word {
                h.intern(w);
            }
            h.match_stream(&collected);
        }
        for line in collected {
            h.ingest_line(line);
        }
        h.rebuild_interface_index();
        h
    }

    pub(crate) fn with_lexicon(
        lexicon: SelfMinedLexicon,
        seed: u64,
        shared: bool,
    ) -> Self {
        Self {
            shortcuts: Default::default(),
            lexicon,
            shared_blocks: shared,
            frames: shared.then(frames::Frames::default),
            word_to_id: HashMap::new(),
            id_to_word: Vec::new(),
            df: Vec::new(),
            postings: Vec::new(),
            rooms: Vec::new(),
            rng: FastRng::new(seed),
            interface: InterfaceIndex::default(),
        }
    }

    /// Dictionary-free frame-span admission for broken 1-char fragments sitting inside a recurring
    /// `(left_anchor, right_anchor)` frame (NEVER swallowing an already-known multi-char word or a
    /// high-DF inherited glue token!).
    fn rescue_frame_spans(
        lines: &[&str],
        lexicon: &mut SelfMinedLexicon,
        inherited_df: Option<(&HashMap<String, u32>, &[u32])>,
    ) {
        let is_inherited_hub = |w: &str| -> bool {
            let Some((w2id, dfs)) = inherited_df else {
                return false;
            };
            w2id.get(w).is_some_and(|&id| dfs[id as usize] >= 100)
        };
        let tokenize = |text: &str, lex: &SelfMinedLexicon| -> Vec<SurfaceToken> {
            let mut out = Vec::new();
            let mut buf = String::new();
            for ch in text.chars() {
                if is_cjk(ch) || ch.is_ascii_digit() {
                    buf.push(ch);
                } else {
                    if !buf.is_empty() {
                        for w in lex.segment(&buf) {
                            if !w.is_empty() {
                                out.push(SurfaceToken::Word(w.to_string()));
                            }
                        }
                        buf.clear();
                    }
                    if is_punct_char(ch) {
                        out.push(SurfaceToken::Punct(ch.to_string()));
                    }
                }
            }
            if !buf.is_empty() {
                for w in lex.segment(&buf) {
                    if !w.is_empty() {
                        out.push(SurfaceToken::Word(w.to_string()));
                    }
                }
            }
            out
        };

        for _ in 0..2 {
            let segs: Vec<Vec<SurfaceToken>> =
                lines.iter().map(|l| tokenize(l, lexicon)).collect();
            let mut tok_df: HashMap<String, usize> = HashMap::new();
            for s in &segs {
                let mut seen = HashSet::new();
                for t in s {
                    if seen.insert(t.as_str().to_string()) {
                        *tok_df.entry(t.as_str().to_string()).or_default() += 1;
                    }
                }
            }
            let mut frames: HashMap<(Option<String>, Option<String>), BTreeSet<String>> =
                HashMap::new();
            for s in &segs {
                for i in 0..s.len() {
                    let SurfaceToken::Word(first_w) = &s[i] else {
                        continue;
                    };
                    // Only rescue spans starting from a 1-char broken piece (never merge across an already-known multi-char word or high-DF hub!).
                    if first_w.chars().count() != 1 || is_inherited_hub(first_w) {
                        continue;
                    }
                    let left = if i == 0 {
                        None
                    } else {
                        let ls = s[i - 1].as_str();
                        if tok_df.get(ls).copied().unwrap_or(0) >= 2
                            || !s[i - 1].is_word()
                            || is_inherited_hub(ls)
                        {
                            Some(ls.to_string())
                        } else {
                            continue;
                        }
                    };
                    let mut span = String::new();
                    for j in i..(i + 3).min(s.len()) {
                        let SurfaceToken::Word(w) = &s[j] else {
                            break;
                        };
                        if w.chars().count() != 1 || is_inherited_hub(w) {
                            break;
                        }
                        span.push_str(w);
                        let char_len = span.chars().count();
                        if char_len > 3 {
                            break;
                        }
                        if char_len >= 2 && span.chars().all(is_cjk) {
                            let right = if j + 1 == s.len() {
                                None
                            } else {
                                let rs = s[j + 1].as_str();
                                if tok_df.get(rs).copied().unwrap_or(0) >= 2
                                    || !s[j + 1].is_word()
                                    || is_inherited_hub(rs)
                                {
                                    Some(rs.to_string())
                                } else {
                                    continue;
                                }
                            };
                            let has_word_anchor = left
                                .as_deref()
                                .is_some_and(|a| a.chars().any(is_cjk))
                                || right.as_deref().is_some_and(|a| a.chars().any(is_cjk));
                            if has_word_anchor {
                                frames
                                    .entry((left.clone(), right))
                                    .or_default()
                                    .insert(span.clone());
                            }
                        }
                    }
                }
            }
            let mut admitted = 0usize;
            for (_frame, fillers) in frames {
                if fillers.len() < 2 {
                    continue;
                }
                let list: Vec<&String> = fillers.iter().collect();
                let mut disjoint_ok = false;
                'pair: for a in 0..list.len() {
                    for b in (a + 1)..list.len() {
                        if !list[a].contains(list[b].as_str())
                            && !list[b].contains(list[a].as_str())
                        {
                            disjoint_ok = true;
                            break 'pair;
                        }
                    }
                }
                if !disjoint_ok {
                    continue;
                }
                for f in list {
                    if lexicon.insert_online(f) {
                        admitted += 1;
                    }
                }
            }
            if admitted == 0 {
                break;
            }
        }
    }

    /// Online dynamic vocabulary admission (zero `<UNK>`, zero mutation of existing rooms!).
    pub fn admit_online_word(&mut self, word: &str) -> bool {
        self.lexicon.insert_online(word)
    }

    /// Reverse feedback from the reasoning layer ("这个词该这样分"): split a glued composite
    /// block in the open lexicon without mutating a single bit of frozen past rooms.
    pub fn feedback_split_word(&mut self, word: &str, parts: &[&str]) -> bool {
        self.lexicon.confirm_split(word, parts)
    }

    /// Reverse feedback from the reasoning layer: confirm a verified multi-character block
    /// into the open lexicon without mutating frozen past rooms.
    #[allow(dead_code)]
    pub fn feedback_confirm_word(&mut self, word: &str) -> bool {
        let had = self.lexicon.segment(word).len() == 1;
        self.lexicon.confirm_block(word);
        !had
    }

    /// Door-1 mechanical multi-slot clause comparison (zero hardcoding):
    /// aligns two token sequences by LCS and detects whether they share a structural
    /// skeleton while differing in one or more aligned substitution slots (V-conflict).
    pub fn compare_token_sequences(a: &[String], b: &[String]) -> Option<ParallelContrast> {
        let a: Vec<&String> = a.iter().filter(|w| w.as_str() != "？").collect();
        let b: Vec<&String> = b.iter().filter(|w| w.as_str() != "？").collect();
        let na = a.len();
        let nb = b.len();
        if na < 2 || nb < 2 || a == b {
            return None;
        }
        let mut dp = vec![vec![0usize; nb + 1]; na + 1];
        for i in (0..na).rev() {
            for j in (0..nb).rev() {
                dp[i][j] = if a[i] == b[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let k = dp[0][0];
        if k == 0 {
            return None;
        }
        let mut anchors = Vec::with_capacity(k);
        let (mut i, mut j) = (0usize, 0usize);
        while i < na && j < nb {
            if a[i] == b[j] {
                anchors.push((i, j));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
        let skeleton_chars: usize = anchors.iter().map(|&(ia, _)| a[ia].chars().count()).sum();
        if skeleton_chars < 2 {
            return None;
        }

        let mut paired = Vec::<(usize, Vec<String>, Vec<String>)>::new();
        let mut indels = 0usize;
        let mut pattern_parts = Vec::<String>::new();
        let mut prev_a = 0usize;
        let mut prev_b = 0usize;
        let mut gap_idx = 0usize;

        for &(ia, ib) in &anchors {
            let ga = &a[prev_a..ia];
            let gb = &b[prev_b..ib];
            if !ga.is_empty() && !gb.is_empty() {
                if ga.len() > 3 || gb.len() > 3 {
                    return None;
                }
                let va: Vec<String> = ga.iter().map(|s| (*s).clone()).collect();
                let vb: Vec<String> = gb.iter().map(|s| (*s).clone()).collect();
                if va == vb {
                    return None;
                }
                paired.push((gap_idx, va, vb));
                pattern_parts.push(format!("[{gap_idx}]"));
                gap_idx += 1;
            } else if !ga.is_empty() || !gb.is_empty() {
                if ga.len().max(gb.len()) > 2 {
                    return None;
                }
                indels += 1;
            }
            pattern_parts.push(a[ia].clone());
            prev_a = ia + 1;
            prev_b = ib + 1;
        }
        // Trailing gap after the last anchor
        let ga = &a[prev_a..na];
        let gb = &b[prev_b..nb];
        if !ga.is_empty() && !gb.is_empty() {
            if ga.len() > 3 || gb.len() > 3 {
                return None;
            }
            let va: Vec<String> = ga.iter().map(|s| (*s).clone()).collect();
            let vb: Vec<String> = gb.iter().map(|s| (*s).clone()).collect();
            if va == vb {
                return None;
            }
            paired.push((gap_idx, va, vb));
            pattern_parts.push(format!("[{gap_idx}]"));
        } else if !ga.is_empty() || !gb.is_empty() {
            if ga.len().max(gb.len()) > 2 {
                return None;
            }
            indels += 1;
        }

        let max_len = na.max(nb) as f64;
        let skel_ratio = k as f64 / max_len;
        let is_multi_slot = paired.len() >= 2 && indels <= 1 && skel_ratio >= 0.25;
        let is_single_slot = paired.len() == 1
            && indels == 0
            && skeleton_chars >= 2
            && skel_ratio >= 0.50
            && paired[0].1.len() == 1
            && paired[0].2.len() == 1;
        if !is_multi_slot && !is_single_slot {
            return None;
        }

        let base_pattern = pattern_parts.concat();
        let skeleton: Vec<String> = anchors.iter().map(|&(ia, _)| a[ia].clone()).collect();
        let mut slots = Vec::with_capacity(paired.len());

        // Map each gap index back to its immediate left/right skeleton anchor tokens.
        let mut anchor_pos_for_gap = Vec::new();
        let mut pa = 0usize;
        let mut pb = 0usize;
        for (ai, &(ia, ib)) in anchors.iter().enumerate() {
            let ga = &a[pa..ia];
            let gb = &b[pb..ib];
            if !ga.is_empty() && !gb.is_empty() {
                let left = ai.checked_sub(1).map(|p| a[anchors[p].0].clone());
                let right = Some(a[ia].clone());
                anchor_pos_for_gap.push(([pa, pb], (left, right)));
            }
            pa = ia + 1;
            pb = ib + 1;
        }
        if prev_a < na && prev_b < nb {
            let left = anchors.last().map(|&(ia, _)| a[ia].clone());
            anchor_pos_for_gap.push(([prev_a, prev_b], (left, None)));
        }

        for ((g_idx, left_span, right_span), (starts, anchor_frame)) in
            paired.into_iter().zip(anchor_pos_for_gap.into_iter())
        {
            slots.push(SlotContrast {
                starts,
                skeleton_key: format!("{base_pattern}#{g_idx}"),
                anchor_frame,
                left_span,
                right_span,
            });
        }

        Some(ParallelContrast { skeleton, slots })
    }

    /// Door-1 passage-level structural comparison: splits sentences into clauses using the
    /// open lego lexicon, discovers all parallel V-conflicts, aggregates slot-attribute
    /// equivalence groups, and collects glued-block split hints when shared affixes appear
    /// standalone in the passage.
    pub(crate) fn compare_passage_with_lexicon(
        lexicon: &SelfMinedLexicon,
        sentences: &[String],
    ) -> PassageComparison {
        let mut clauses_by_sent = Vec::with_capacity(sentences.len());
        let mut standalone: HashSet<String> = HashSet::new();
        for s in sentences {
            let toks = Self::segment_with(lexicon, s);
            let mut clauses = Vec::new();
            let mut cur = Vec::new();
            for t in &toks {
                if t.is_word() {
                    let w = t.as_str().to_owned();
                    standalone.insert(w.clone());
                    cur.push(w);
                } else if !cur.is_empty() {
                    clauses.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                clauses.push(cur);
            }
            let mut offset = 0;
            let mut clauses: Vec<_> = clauses.into_iter().map(|clause| {
                let start = offset;
                offset += clause.len();
                (start, clause)
            }).collect();
            // Also keep the full sentence word sequence when a sentence has multiple clauses.
            let full: Vec<String> = toks
                .iter()
                .filter(|t| t.is_word())
                .map(|t| t.as_str().to_owned())
                .collect();
            if clauses.len() > 1 && full.len() >= 3 {
                clauses.push((0, full));
            }
            clauses_by_sent.push(clauses);
        }

        let mut conflicts = BTreeSet::new();
        let mut group_map: BTreeMap<String, SlotGroup> = BTreeMap::new();
        let mut contrasts = Vec::new();
        let mut split_seen: BTreeSet<String> = BTreeSet::new();
        let mut split_hints: Vec<(String, Vec<String>)> = Vec::new();

        for i in 0..sentences.len() {
            for j in (i + 1)..sentences.len() {
                let mut found_contrast = false;
                for (oa, ca) in &clauses_by_sent[i] {
                    for (ob, cb) in &clauses_by_sent[j] {
                        let Some(mut contrast) = Self::compare_token_sequences(ca, cb) else {
                            continue;
                        };
                        found_contrast = true;
                        for slot in &mut contrast.slots {
                            slot.starts[0] += oa;
                            slot.starts[1] += ob;
                            // Check glued-block split hints when two 1-token contrasting spans
                            // share a suffix/prefix that appears standalone or via lego children.
                            if slot.left_span.len() == 1 && slot.right_span.len() == 1 {
                                let wa = &slot.left_span[0];
                                let wb = &slot.right_span[0];
                                Self::collect_span_split_hints(
                                    lexicon,
                                    &standalone,
                                    wa,
                                    wb,
                                    &mut split_seen,
                                    &mut split_hints,
                                );
                            }
                            let entry = group_map
                                .entry(slot.skeleton_key.clone())
                                .or_insert_with(|| SlotGroup {
                                    skeleton_key: slot.skeleton_key.clone(),
                                    anchor_frame: slot.anchor_frame.clone(),
                                    members: BTreeSet::new(),
                                });
                            if slot.left_span.len() == 1 {
                                entry.members.insert(slot.left_span[0].clone());
                            } else {
                                entry.members.insert(slot.left_span.concat());
                            }
                            if slot.right_span.len() == 1 {
                                entry.members.insert(slot.right_span[0].clone());
                            } else {
                                entry.members.insert(slot.right_span.concat());
                            }
                        }
                        contrasts.push(([i, j], contrast.slots));
                    }
                }
                if found_contrast {
                    conflicts.insert((i, j));
                }
            }
        }

        let slot_groups = group_map
            .into_values()
            .filter(|g| g.members.len() >= 2)
            .collect();
        PassageComparison {
            contrasts,
            conflicts,
            slot_groups,
            split_hints,
        }
    }

    fn collect_span_split_hints(
        lexicon: &SelfMinedLexicon,
        standalone: &HashSet<String>,
        wa: &str,
        wb: &str,
        seen: &mut BTreeSet<String>,
        out: &mut Vec<(String, Vec<String>)>,
    ) {
        let ca: Vec<char> = wa.chars().collect();
        let cb: Vec<char> = wb.chars().collect();
        if ca.len() < 2 || cb.len() < 2 || wa == wb {
            return;
        }
        // Check shared suffix (e.g. "圆池" vs "方池" -> shared "池")
        let mut suf_len = 0usize;
        while suf_len + 1 < ca.len().min(cb.len())
            && ca[ca.len() - 1 - suf_len] == cb[cb.len() - 1 - suf_len]
        {
            suf_len += 1;
        }
        if suf_len >= 1 {
            let suf: String = ca[ca.len() - suf_len..].iter().collect();
            let ha: String = ca[..ca.len() - suf_len].iter().collect();
            let hb: String = cb[..cb.len() - suf_len].iter().collect();
            let lego_ok = lexicon.children(wa).len() >= 2 || lexicon.children(wb).len() >= 2;
            if !ha.is_empty()
                && !hb.is_empty()
                && (standalone.contains(&suf) || lego_ok)
            {
                if seen.insert(wa.to_owned()) {
                    out.push((wa.to_owned(), vec![ha, suf.clone()]));
                }
                if seen.insert(wb.to_owned()) {
                    out.push((wb.to_owned(), vec![hb, suf]));
                }
            }
        }
    }

    /// Segment raw Chinese text into surface tokens (words + punctuation) using the open lexicon.
    pub fn segment_surface(&self, text: &str) -> Vec<SurfaceToken> {
        Self::segment_with(&self.lexicon, text)
    }

    pub(crate) fn segment_with(lexicon: &SelfMinedLexicon, text: &str) -> Vec<SurfaceToken> {
        let mut out = Vec::new();
        let mut buf = String::new();
        let flush_buf = |buf: &mut String, out: &mut Vec<SurfaceToken>| {
            if buf.is_empty() {
                return;
            }
            for w in lexicon.segment(buf) {
                if !w.is_empty() {
                    out.push(SurfaceToken::Word(w.to_string()));
                }
            }
            buf.clear();
        };

        for ch in text.chars() {
            if is_cjk(ch) || ch.is_ascii_digit() {
                buf.push(ch);
            } else {
                flush_buf(&mut buf, &mut out);
                if is_punct_char(ch) {
                    out.push(SurfaceToken::Punct(ch.to_string()));
                }
            }
        }
        flush_buf(&mut buf, &mut out);
        out
    }

    fn intern(&mut self, w: &str) -> u32 {
        if let Some(&id) = self.word_to_id.get(w) {
            return id;
        }
        let id = self.id_to_word.len() as u32;
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        self.df.push(0);
        self.postings.push(Vec::new());
        id
    }

    fn ingest_line_with_axis(&mut self, text: &str, fixed_e1: Option<[f64; 3]>) -> Option<usize> {
        let clean = text.trim();
        let tokens = self.segment_surface(clean);
        let word_count = tokens.iter().filter(|t| t.is_word()).count();
        if word_count < 2 {
            return None;
        }

        let rid = self.rooms.len() as u32;
        let e1 = fixed_e1.unwrap_or_else(|| {
            unit3([
                self.rng.next_normal(),
                self.rng.next_normal(),
                self.rng.next_normal(),
            ])
        });
        let mut e2 = [
            self.rng.next_normal(),
            self.rng.next_normal(),
            self.rng.next_normal(),
        ];
        e2 = unit3(sub3(e2, scale3(e1, dot3(e2, e1))));

        let n = tokens.len().max(1) as f64;
        let mut seen_in_room = HashSet::new();
        for (pos, tok) in tokens.iter().enumerate() {
            let SurfaceToken::Word(w) = tok else {
                continue;
            };
            let wid = self.intern(w);
            if seen_in_room.insert(wid) {
                self.df[wid as usize] += 1;
            }
            let ang = 0.25 + 1.1 * (pos as f64 / n);
            let vec3 = unit3(add3(scale3(e1, ang.cos()), scale3(e2, ang.sin())));
            self.postings[wid as usize].push(RoomPosting {
                room_id: rid,
                tok_pos: pos as u16,
                vec3,
            });
        }

        self.rooms.push(SparseRoom3D {
            text: clean.to_string(),
            tokens,
            e1,
            e2,
        });
        if let Some(index) = &mut self.frames {
            index.observe(&self.rooms[rid as usize]);
        }
        Some(rid as usize)
    }

    /// Append one sentence into a brand-new orthogonal 3D sparse room (`0` bits touched on older rooms!).
    pub fn ingest_line(&mut self, text: &str) -> Option<usize> {
        self.ingest_line_with_axis(text, None)
    }

    fn match_stream(&mut self, lines: &[&str]) {
        let index = self.frames.get_or_insert_with(|| {
            let mut index = frames::Frames::default();
            for room in &self.rooms {
                index.observe(room);
            }
            index
        });
        for word in index.append(lines.iter().copied(), &self.word_to_id).keys() {
            self.lexicon.confirm_block(word);
        }
    }

    /// Append a batch of new sentences online: auto-rescues any recurring frame spans in the new
    /// batch into the open lexicon (touching 0 old rooms!) and refreshes the disposable interface index.
    pub fn ingest_stream<'a>(&mut self, lines: impl IntoIterator<Item = &'a str>) -> usize {
        let batch: Vec<&str> = lines.into_iter().map(str::trim).collect();
        if batch.is_empty() {
            return 0;
        }
        self.match_stream(&batch);
        Self::rescue_frame_spans(&batch, &mut self.lexicon, Some((&self.word_to_id, &self.df)));
        let mut added = 0;
        for line in batch {
            if self.ingest_line(line).is_some() {
                added += 1;
            }
        }
        if added > 0 {
            self.rebuild_interface_index();
        }
        added
    }

    /// Read-only sparse 3D recall (IDF-weighted + automatic hub damping + 3D room alignment).
    pub fn recall_top_k(&self, query: &str, k: usize) -> Vec<(usize, f64)> {
        let tokens = self.segment_surface(query);
        let n_rooms = self.rooms.len().max(1) as f64;
        let mut scores: HashMap<u32, f64> = HashMap::new();
        let mut seen_q = HashSet::new();

        let mut q_words: Vec<String> = tokens
            .iter()
            .filter_map(|t| match t {
                SurfaceToken::Word(w) => Some(w.clone()),
                SurfaceToken::Punct(_) => None,
            })
            .collect();
        let cjk: Vec<char> = query.chars().filter(|&c| is_cjk(c)).collect();
        for win in cjk.windows(2) {
            let bg: String = win.iter().collect();
            if self.word_to_id.contains_key(&bg) {
                q_words.push(bg);
            }
        }

        for w in q_words {
            let Some(&wid) = self.word_to_id.get(&w) else {
                continue;
            };
            if !seen_q.insert(wid) {
                continue;
            }
            let df = self.df[wid as usize].max(1) as f64;
            let df_ratio = df / n_rooms;
            let hub_damp = if n_rooms >= 40.0 && df_ratio > HUB_DF_RATIO {
                0.10
            } else {
                1.0
            };
            let idf = ((n_rooms + 1.0) / (df + 1.0)).ln().max(0.15);
            let len_mult = if w.chars().count() >= 2 { 1.8 } else { 0.85 };
            let mut hit_rooms = HashSet::new();
            for p in &self.postings[wid as usize] {
                if !hit_rooms.insert(p.room_id) {
                    continue;
                }
                let align = dot3(p.vec3, self.rooms[p.room_id as usize].e1)
                    .abs()
                    .max(0.25);
                *scores.entry(p.room_id).or_insert(0.0) += idf * len_mult * hub_damp * align;
            }
        }

        let mut ranked: Vec<(usize, f64)> = scores
            .into_iter()
            .map(|(rid, sc)| (rid as usize, sc))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked
    }

    /// Full read-only enumeration: all room IDs containing `word`.
    pub fn rooms_with_word(&self, word: &str) -> Vec<usize> {
        let Some(&wid) = self.word_to_id.get(word) else {
            return Vec::new();
        };
        let mut ids: Vec<usize> = self.postings[wid as usize]
            .iter()
            .map(|p| p.room_id as usize)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Full read-only enumeration: all room IDs containing EVERY word in `words`.
    pub fn cooccurring_rooms(&self, words: &[&str]) -> Vec<usize> {
        let mut iter = words.iter();
        let Some(&first) = iter.next() else {
            return Vec::new();
        };
        let mut acc: BTreeSet<usize> = self.rooms_with_word(first).into_iter().collect();
        for &w in iter {
            let next: BTreeSet<usize> = self.rooms_with_word(w).into_iter().collect();
            acc = acc.intersection(&next).copied().collect();
            if acc.is_empty() {
                break;
            }
        }
        acc.into_iter().collect()
    }

    /// Full read-only enumeration: every word across all rooms that ever sat directly between
    /// `left_ctx` (1–2 preceding tokens) and `right_tok` (`None` matches sentence start/end).
    pub fn enumerate_slot_fillers_ctx(
        &self,
        left2: Option<&str>,
        left1: Option<&str>,
        right_tok: Option<&str>,
    ) -> Vec<(String, usize, Vec<usize>)> {
        let mut counts: BTreeMap<String, (usize, Vec<usize>)> = BTreeMap::new();
        let mut anchors: Vec<&str> = Vec::new();
        if let Some(l2) = left2 {
            if self.word_to_id.contains_key(l2) {
                anchors.push(l2);
            }
        }
        if let Some(l1) = left1 {
            if self.word_to_id.contains_key(l1) {
                anchors.push(l1);
            }
        }
        if let Some(r) = right_tok {
            if self.word_to_id.contains_key(r) {
                anchors.push(r);
            }
        }
        let candidate_rooms: Vec<usize> = if anchors.is_empty() {
            (0..self.rooms.len()).collect()
        } else {
            self.cooccurring_rooms(&anchors)
        };

        for rid in candidate_rooms {
            let toks = &self.rooms[rid].tokens;
            for i in 0..toks.len() {
                let SurfaceToken::Word(w) = &toks[i] else {
                    continue;
                };
                let l1_ok = match left1 {
                    None => i == 0,
                    Some(l) => i > 0 && toks[i - 1].as_str() == l,
                };
                let l2_ok = match left2 {
                    None => true,
                    Some(l) => i >= 2 && toks[i - 2].as_str() == l,
                };
                let r_ok = match right_tok {
                    None => i + 1 == toks.len(),
                    Some(r) => i + 1 < toks.len() && toks[i + 1].as_str() == r,
                };
                if l1_ok && l2_ok && r_ok {
                    let ent = counts.entry(w.clone()).or_insert_with(|| (0, Vec::new()));
                    ent.0 += 1;
                    if !ent.1.contains(&rid) {
                        ent.1.push(rid);
                    }
                }
            }
        }

        let mut out: Vec<(String, usize, Vec<usize>)> = counts
            .into_iter()
            .map(|(w, (c, rs))| (w, c, rs))
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Convenience 1-token-left enumeration wrapper.
    #[allow(dead_code)]
    pub fn enumerate_slot_fillers(
        &self,
        left_tok: Option<&str>,
        right_tok: Option<&str>,
    ) -> Vec<(String, usize, Vec<usize>)> {
        self.enumerate_slot_fillers_ctx(None, left_tok, right_tok)
    }

    // -------------------------------------------------------------------------
    // Capability 1: Cloze Recall ("给它学过的一句话，抠下几个词它能填上")
    // -------------------------------------------------------------------------

    fn split_cloze_anchors(masked: &str) -> Vec<String> {
        let normalized = masked
            .replace("[MASK]", "\x00")
            .replace("____", "\x00")
            .replace("___", "\x00")
            .replace("__", "\x00")
            .replace('□', "\x00")
            .replace('_', "\x00");
        let mut collapsed = String::with_capacity(normalized.len());
        let mut prev_blank = false;
        for ch in normalized.chars() {
            if ch == '\x00' {
                if !prev_blank {
                    collapsed.push('\x00');
                }
                prev_blank = true;
            } else {
                collapsed.push(ch);
                prev_blank = false;
            }
        }
        collapsed.split('\x00').map(|s| s.to_string()).collect()
    }

    /// Recover 1 or more blanked-out words from a learned sentence via 3D sparse recall +
    /// sequential literal anchor alignment. Honestly returns `None` if no room witnesses it.
    pub fn fill_cloze(&self, masked_sentence: &str) -> Option<ClozeResult> {
        let anchors = Self::split_cloze_anchors(masked_sentence.trim());
        if anchors.len() < 2 {
            return None;
        }
        let visible_query: String = anchors.iter().cloned().collect();
        let visible_cjk = visible_query.chars().filter(|&c| is_cjk(c)).count();
        if visible_cjk < 2 {
            return None;
        }

        let candidates = self.recall_top_k(&visible_query, 96);
        let mut best: Option<ClozeResult> = None;

        for (rid, score) in candidates {
            let text = &self.rooms[rid].text;
            let Some(raw_filled) = Self::align_anchors_in_text(text, &anchors) else {
                continue;
            };
            let filled: Vec<String> = raw_filled
                .into_iter()
                .map(|s| s.trim().to_string())
                .collect();
            if filled.iter().any(|s| s.is_empty()) {
                continue;
            }
            let mut reconstructed = String::new();
            for i in 0..anchors.len() {
                reconstructed.push_str(&anchors[i]);
                if i < filled.len() {
                    reconstructed.push_str(&filled[i]);
                }
            }
            let len_penalty =
                (text.chars().count().abs_diff(reconstructed.chars().count())) as f64 * 0.15;
            let adjusted = score - len_penalty;
            let better = best
                .as_ref()
                .map(|b| adjusted > b.recall_score)
                .unwrap_or(true);
            if better {
                best = Some(ClozeResult {
                    filled_slots: filled,
                    reconstructed,
                    witness_room: rid,
                    witness_text: text.clone(),
                    recall_score: adjusted,
                });
            }
        }

        best
    }

    fn align_anchors_in_text(text: &str, anchors: &[String]) -> Option<Vec<String>> {
        let k = anchors.len();
        debug_assert!(k >= 2);
        let mut fills = Vec::with_capacity(k - 1);

        let mut cursor = if anchors[0].is_empty() {
            0
        } else {
            let pos = text.find(anchors[0].as_str())?;
            pos + anchors[0].len()
        };

        for idx in 1..k {
            let a = &anchors[idx];
            if a.is_empty() {
                let tail = text[cursor..].trim_end_matches(is_punct_char);
                if tail.is_empty() {
                    return None;
                }
                fills.push(tail.to_string());
                cursor = text.len();
            } else {
                let rel = text[cursor..].find(a.as_str())?;
                let span = &text[cursor..cursor + rel];
                if span.is_empty() {
                    return None;
                }
                fills.push(span.to_string());
                cursor += rel + a.len();
            }
        }
        Some(fills)
    }

    // -------------------------------------------------------------------------
    // Capability 2: Pure Two-Sided Structural Substitution ("知道哪些词可以换 + 简单造句")
    // -------------------------------------------------------------------------

    /// Build disposable two-sided outer-interface profiles + inverted index over ALL rooms.
    /// Linear in corpus size (`< 80ms` for 36,140 rooms); zero POS tags, zero hardcoded lists!
    pub fn rebuild_interface_index(&mut self) {
        let n_words = self.id_to_word.len();
        if n_words == 0 {
            self.interface = InterfaceIndex::default();
            return;
        }
        let mut raw_counts: Vec<[HashMap<CtxKey, usize>; 2]> =
            vec![[HashMap::new(), HashMap::new()]; n_words];

        for room in &self.rooms {
            let toks = &room.tokens;
            for i in 0..toks.len() {
                let SurfaceToken::Word(w) = &toks[i] else {
                    continue;
                };
                let Some(&wid) = self.word_to_id.get(w) else {
                    continue;
                };
                let row = &mut raw_counts[wid as usize];
                if i == 0 {
                    *row[0].entry(CtxKey::Edge).or_default() += 1;
                } else {
                    let l1 = toks[i - 1].as_str().to_string();
                    if let Some(ch) = l1.chars().last() {
                        *row[0].entry(CtxKey::Char(ch)).or_default() += 1;
                    }
                    *row[0].entry(CtxKey::Tok(l1.clone())).or_default() += 2;
                    if i >= 2 {
                        let l2 = toks[i - 2].as_str().to_string();
                        *row[0].entry(CtxKey::Tok2(l2, l1)).or_default() += 2;
                    }
                }
                if i + 1 == toks.len() {
                    *row[1].entry(CtxKey::Edge).or_default() += 1;
                } else {
                    let r1 = toks[i + 1].as_str().to_string();
                    if let Some(ch) = r1.chars().next() {
                        *row[1].entry(CtxKey::Char(ch)).or_default() += 1;
                    }
                    *row[1].entry(CtxKey::Tok(r1.clone())).or_default() += 2;
                    if i + 2 < toks.len() {
                        let r2 = toks[i + 2].as_str().to_string();
                        *row[1].entry(CtxKey::Tok2(r1, r2)).or_default() += 2;
                    }
                }
            }
        }

        let mut ctx_df: [HashMap<CtxKey, usize>; 2] = [HashMap::new(), HashMap::new()];
        for row in &raw_counts {
            for side in 0..2 {
                for key in row[side].keys() {
                    *ctx_df[side].entry(key.clone()).or_default() += 1;
                }
            }
        }

        let mut profiles: Vec<[Vec<(CtxKey, f64)>; 2]> = Vec::with_capacity(n_words);
        let mut inv: [HashMap<CtxKey, Vec<u32>>; 2] = [HashMap::new(), HashMap::new()];
        for (wid, row) in raw_counts.iter().enumerate() {
            let prof: [Vec<(CtxKey, f64)>; 2] = std::array::from_fn(|side| {
                let mut feats: Vec<(CtxKey, f64)> = row[side]
                    .iter()
                    .filter_map(|(k, &tf)| {
                        let df = ctx_df[side].get(k).copied().unwrap_or(1) as f64;
                        let idf = ((n_words + 1) as f64 / (df + 1.0)).ln().max(0.1);
                        let wt = (tf as f64).ln_1p() * idf;
                        (wt > 0.0).then(|| (k.clone(), wt))
                    })
                    .collect();
                feats.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                feats.truncate(MAX_CONTEXT_FEATURES);
                feats.sort_by(|a, b| a.0.cmp(&b.0));
                let norm = feats.iter().map(|(_, v)| v * v).sum::<f64>().sqrt();
                if norm > 1e-12 {
                    for (_, v) in &mut feats {
                        *v /= norm;
                    }
                }
                feats
            });
            for side in 0..2 {
                for (k, _) in &prof[side] {
                    inv[side].entry(k.clone()).or_default().push(wid as u32);
                }
            }
            profiles.push(prof);
        }

        self.interface = InterfaceIndex { profiles, inv };
    }

    /// Exact two-sided interface cosine geometric mean between two Vocab-1 word IDs.
    pub fn two_sided_fit(&self, a: usize, b: usize) -> f64 {
        let (Some(pa), Some(pb)) = (
            self.interface.profiles.get(a),
            self.interface.profiles.get(b),
        ) else {
            return 0.0;
        };
        let lc = cosine_sorted(&pa[0], &pb[0]);
        let rc = cosine_sorted(&pa[1], &pb[1]);
        (lc * rc).sqrt()
    }

    /// Extract pure structural relation sets from `sentence` (Step 1 Hippocampus -> Cortex handoff).
    /// Words that can substitute into the SAME structural frame (and across ALL occurrences of a
    /// repeated word in the sentence!) belong to the same structural relation equivalence set.
    /// Zero semantic judgment: antonyms (`高兴/伤心`, `大将军/小兵`) stay in the SAME set!
    pub fn extract_relation_sets(&self, sentence: &str) -> Vec<StructuralRelationSet> {
        let analysis = self.analyze_structure(sentence);
        let tokens: Vec<String> = analysis
            .roles
            .iter()
            .map(|r| match r {
                TokenSlotRole::Punct(s)
                | TokenSlotRole::Skeleton { word: s, .. }
                | TokenSlotRole::Substitutable { word: s, .. } => s.clone(),
            })
            .collect();

        // Group all substitutable positions by original word (preserving first-seen order).
        let mut order: Vec<String> = Vec::new();
        let mut by_word: HashMap<String, Vec<(String, BTreeMap<String, f64>)>> = HashMap::new();

        for (i, role) in analysis.roles.iter().enumerate() {
            let TokenSlotRole::Substitutable {
                word, candidates, ..
            } = role
            else {
                continue;
            };
            let left = if i > 0 { tokens[i - 1].as_str() } else { "#" };
            let right = if i + 1 < tokens.len() {
                tokens[i + 1].as_str()
            } else {
                "#"
            };
            let frame_lbl = format!("({left}, {right})");
            let mut map = BTreeMap::new();
            for c in candidates {
                map.insert(c.word.clone(), c.fit);
            }
            if !by_word.contains_key(word) {
                order.push(word.clone());
            }
            by_word.entry(word.clone()).or_default().push((frame_lbl, map));
        }

        let mut sets = Vec::new();
        for w in order {
            let occs = &by_word[&w];
            let frame_label = occs
                .iter()
                .map(|(lbl, _)| lbl.as_str())
                .collect::<Vec<_>>()
                .join(" ∩ ");

            // Intersect candidate sets across all occurrences of `w` in the sentence (falls back to
            // first occurrence if intersection is empty on sparse data).
            let mut merged: BTreeMap<String, f64> = occs[0].1.clone();
            if occs.len() >= 2 {
                let mut inter = BTreeMap::new();
                for (cand, sc0) in &occs[0].1 {
                    let mut sum = *sc0;
                    let mut ok = true;
                    for (_, m) in &occs[1..] {
                        if let Some(&sc) = m.get(cand) {
                            sum += sc;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        inter.insert(cand.clone(), sum / occs.len() as f64);
                    }
                }
                if !inter.is_empty() {
                    merged = inter;
                }
            }

            let mut members: Vec<(String, f64)> = vec![(w.clone(), 1.0)];
            let mut others: Vec<(String, f64)> = merged.into_iter().collect();
            others.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            members.extend(others);

            sets.push(StructuralRelationSet {
                slot_word: w,
                frame_label,
                members,
            });
        }

        sets
    }

    /// On-demand two-sided structural peers for `wid` (`fit = sqrt(left_cos * right_cos)`).
    fn peers_for_word(&self, wid: usize, limit: usize) -> Vec<(u32, f64)> {
        let Some(prof) = self.interface.profiles.get(wid) else {
            return Vec::new();
        };
        if prof[0].is_empty() || prof[1].is_empty() {
            return Vec::new();
        }
        let mut left_cands = HashSet::new();
        for (k, _) in &prof[0] {
            if let Some(list) = self.interface.inv[0].get(k) {
                if list.len() <= MAX_POSTING_NOMINATION {
                    left_cands.extend(list.iter().copied());
                }
            }
        }
        let mut right_cands = HashSet::new();
        for (k, _) in &prof[1] {
            if let Some(list) = self.interface.inv[1].get(k) {
                if list.len() <= MAX_POSTING_NOMINATION {
                    right_cands.extend(list.iter().copied());
                }
            }
        }
        let mut row = Vec::new();
        let w_self = &self.id_to_word[wid];
        for other in left_cands.intersection(&right_cands) {
            let oid = *other as usize;
            if oid == wid {
                continue;
            }
            let w_other = &self.id_to_word[oid];
            if w_self.contains(w_other.as_str()) || w_other.contains(w_self.as_str()) {
                continue;
            }
            let lc = cosine_sorted(&prof[0], &self.interface.profiles[oid][0]);
            let rc = cosine_sorted(&prof[1], &self.interface.profiles[oid][1]);
            let fit = (lc * rc).sqrt();
            if fit >= MIN_PARADIGM_FIT {
                row.push((*other, fit));
            }
        }
        row.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        row.truncate(limit);
        row
    }

    fn word_fits_local_side(&self, wid: usize, left: Option<&str>, right: Option<&str>) -> bool {
        let Some(prof) = self.interface.profiles.get(wid) else {
            return false;
        };
        let left_hit = match left {
            None => prof[0].iter().any(|(k, _)| *k == CtxKey::Edge),
            Some(l) => {
                let lc = l.chars().last();
                prof[0].iter().any(|(k, _)| match k {
                    CtxKey::Tok(t) => t == l,
                    CtxKey::Char(c) => Some(*c) == lc,
                    _ => false,
                })
            }
        };
        let right_hit = match right {
            None => prof[1].iter().any(|(k, _)| *k == CtxKey::Edge),
            Some(r) => {
                let rc = r.chars().next();
                prof[1].iter().any(|(k, _)| match k {
                    CtxKey::Tok(t) => t == r,
                    CtxKey::Char(c) => Some(*c) == rc,
                    _ => false,
                })
            }
        };
        left_hit || right_hit
    }

    /// Analyze any sentence into `Punct`, `Skeleton`, and `Substitutable` slots with ranked
    /// interchangeable candidates — 100% corpus-derived, zero POS/keyword hardcoding!
    pub fn analyze_structure(&self, sentence: &str) -> StructuralAnalysis {
        let tokens = self.segment_surface(sentence.trim());
        let n_rooms = self.rooms.len().max(1) as f64;
        let mut roles = Vec::with_capacity(tokens.len());

        for (i, tok) in tokens.iter().enumerate() {
            let SurfaceToken::Word(w) = tok else {
                roles.push(TokenSlotRole::Punct(tok.as_str().to_string()));
                continue;
            };
            let wid_opt = self.word_to_id.get(w).copied();
            let df = wid_opt.map(|id| self.df[id as usize]).unwrap_or(0);
            let left = if i > 0 {
                Some(tokens[i - 1].as_str())
            } else {
                None
            };
            let right = if i + 1 < tokens.len() {
                Some(tokens[i + 1].as_str())
            } else {
                None
            };

            let left2 = if i >= 2 {
                let l1_df = left
                    .and_then(|l| self.word_to_id.get(l))
                    .map(|&id| self.df[id as usize])
                    .unwrap_or(0);
                // When immediate left token is a high-DF 1-char word, also anchor 2 tokens left for cleaner frame matching.
                if left.is_some_and(|l| l.chars().count() == 1) && l1_df >= 100 {
                    Some(tokens[i - 2].as_str())
                } else {
                    None
                }
            } else {
                None
            };
            let w_is_cjk = w.chars().all(is_cjk);

            // 1) Direct same-frame fillers from hippocampus (`(left2) left [___] right`),
            //    scored by combining direct frame hit with global two-sided interface fit so
            //    incidental 1-frame collisions (e.g. conjunction before `被`) rank behind true peers!
            let mut merged: BTreeMap<String, SwapCandidate> = BTreeMap::new();
            for (filler, sup, _) in self.enumerate_slot_fillers_ctx(left2, left, right) {
                if filler == *w || filler.chars().all(is_cjk) != w_is_cjk {
                    continue;
                }
                let global_fit = match (wid_opt, self.word_to_id.get(&filler).copied()) {
                    (Some(a), Some(b)) => self.two_sided_fit(a as usize, b as usize),
                    _ => 0.0,
                };
                // Keep direct fillers that either have multiple occurrences OR genuine two-sided fit
                // (or when corpus is tiny, keep all direct fillers).
                let score = if n_rooms < 200.0 {
                    1.0
                } else {
                    0.45 + 0.55 * global_fit
                };
                if n_rooms >= 200.0 && global_fit < 0.12 && sup < 2 {
                    continue;
                }
                merged.insert(
                    filler.clone(),
                    SwapCandidate {
                        word: filler,
                        fit: score,
                        support: sup,
                        source: SwapSource::DirectSameFrame,
                    },
                );
            }

            // 2) Two-sided distributional paradigm peers (`fit = sqrt(left_cos * right_cos)`).
            //    Ultra-high-DF 1-char syntactic glue automatically stays fixed as Skeleton!
            let is_high_df_glue = (df as f64 / n_rooms) >= HUB_DF_RATIO
                || (w.chars().count() == 1 && n_rooms >= 1000.0 && (df as f64 / n_rooms) >= 0.02);
            if !is_high_df_glue {
                if let Some(wid) = wid_opt {
                    for (pid, fit) in self.peers_for_word(wid as usize, 16) {
                        let pw = &self.id_to_word[pid as usize];
                        if pw == w
                            || merged.contains_key(pw)
                            || pw.chars().all(is_cjk) != w_is_cjk
                        {
                            continue;
                        }
                        let p_df = self.df[pid as usize];
                        if (p_df as f64 / n_rooms) >= HUB_DF_RATIO
                            || (pw.chars().count() == 1
                                && n_rooms >= 1000.0
                                && (p_df as f64 / n_rooms) >= 0.02)
                        {
                            continue;
                        }
                        let local_ok =
                            fit >= 0.45 || self.word_fits_local_side(pid as usize, left, right);
                        if local_ok {
                            merged.insert(
                                pw.clone(),
                                SwapCandidate {
                                    word: pw.clone(),
                                    fit,
                                    support: p_df as usize,
                                    source: SwapSource::TwoSidedInterface,
                                },
                            );
                        }
                    }
                }
            }

            let mut candidates: Vec<SwapCandidate> = merged.into_values().collect();
            candidates.sort_by(|a, b| {
                b.fit
                    .total_cmp(&a.fit)
                    .then(b.support.cmp(&a.support))
                    .then(a.word.cmp(&b.word))
            });
            candidates.truncate(8);

            let direct_count = candidates
                .iter()
                .filter(|c| c.source == SwapSource::DirectSameFrame)
                .count();
            if candidates.is_empty() || (is_high_df_glue && direct_count < 2) {
                roles.push(TokenSlotRole::Skeleton {
                    word: w.clone(),
                    df,
                });
            } else {
                roles.push(TokenSlotRole::Substitutable {
                    word: w.clone(),
                    df,
                    candidates,
                });
            }
        }

        StructuralAnalysis {
            original: sentence.trim().to_string(),
            roles,
        }
    }

    /// Generate syntactically valid new sentences purely by structural substitution
    /// (ignoring semantic truth on purpose — pure hippocampus mechanical substitution!).
    pub fn generate_structural_variants(
        &self,
        sentence: &str,
        max_variants: usize,
        bind_repeated: bool,
    ) -> Vec<GeneratedSentence> {
        let analysis = self.analyze_structure(sentence);
        let base_tokens: Vec<String> = analysis
            .roles
            .iter()
            .map(|r| match r {
                TokenSlotRole::Punct(s)
                | TokenSlotRole::Skeleton { word: s, .. }
                | TokenSlotRole::Substitutable { word: s, .. } => s.clone(),
            })
            .collect();

        let mut slot_positions: Vec<(usize, String, Vec<SwapCandidate>)> = Vec::new();
        let mut seen_words = HashSet::new();
        for (idx, role) in analysis.roles.iter().enumerate() {
            if let TokenSlotRole::Substitutable {
                word, candidates, ..
            } = role
            {
                if bind_repeated && !seen_words.insert(word.clone()) {
                    continue;
                }
                slot_positions.push((idx, word.clone(), candidates.clone()));
            }
        }

        let mut out = Vec::new();
        let mut seen_texts = HashSet::new();
        seen_texts.insert(base_tokens.join(""));

        let render = |overrides: &[(usize, &str, &str)]| -> String {
            let mut toks = base_tokens.clone();
            for &(idx, old_w, new_w) in overrides {
                if bind_repeated {
                    for t in &mut toks {
                        if t == old_w {
                            *t = new_w.to_string();
                        }
                    }
                } else {
                    toks[idx] = new_w.to_string();
                }
            }
            toks.join("")
        };

        // 1) Single-slot substitutions
        for (idx, old_w, cands) in &slot_positions {
            for cand in cands.iter().take(2) {
                if out.len() >= max_variants {
                    return out;
                }
                let text = render(&[(*idx, old_w.as_str(), cand.word.as_str())]);
                if seen_texts.insert(text.clone()) {
                    out.push(GeneratedSentence {
                        text,
                        swaps: vec![(
                            old_w.clone(),
                            cand.word.clone(),
                            cand.fit,
                            cand.source.clone(),
                        )],
                        base_room: None,
                    });
                }
            }
        }

        // 2) Pairwise multi-slot substitutions
        for a in 0..slot_positions.len() {
            for b in (a + 1)..slot_positions.len() {
                if out.len() >= max_variants {
                    return out;
                }
                let (ia, ref wa, ref ca) = slot_positions[a];
                let (ib, ref wb, ref cb) = slot_positions[b];
                if let (Some(c1), Some(c2)) = (ca.first(), cb.first()) {
                    let text = render(&[
                        (ia, wa.as_str(), c1.word.as_str()),
                        (ib, wb.as_str(), c2.word.as_str()),
                    ]);
                    if seen_texts.insert(text.clone()) {
                        out.push(GeneratedSentence {
                            text,
                            swaps: vec![
                                (wa.clone(), c1.word.clone(), c1.fit, c1.source.clone()),
                                (wb.clone(), c2.word.clone(), c2.fit, c2.source.clone()),
                            ],
                            base_room: None,
                        });
                    }
                }
            }
        }

        out
    }

    /// Template-free `speak_from_words`: given a few cue words, recall the best matching
    /// hippocampal sentence shell and substitute missing requested words into compatible slots.
    pub fn speak_from_words(&self, cue_words: &[&str]) -> Option<GeneratedSentence> {
        if cue_words.is_empty() || self.rooms.is_empty() {
            return None;
        }
        let query = cue_words.join(" ");
        let mut cands = self.recall_top_k(&query, 16);
        let mut expanded_terms: Vec<String> = cue_words.iter().map(|s| s.to_string()).collect();
        for &cw in cue_words {
            if let Some(&wid) = self.word_to_id.get(cw) {
                for (pid, _) in self.peers_for_word(wid as usize, 4) {
                    expanded_terms.push(self.id_to_word[pid as usize].clone());
                }
            }
        }
        for (rid, sc) in self.recall_top_k(&expanded_terms.join(" "), 16) {
            if !cands.iter().any(|&(r, _)| r == rid) {
                cands.push((rid, sc * 0.85));
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let mut best: Option<(usize, f64, GeneratedSentence)> = None;
        for (rid, base_sc) in cands.into_iter().take(12) {
            let shell = &self.rooms[rid].text;
            let analysis = self.analyze_structure(shell);
            let mut toks: Vec<String> = analysis
                .roles
                .iter()
                .map(|r| match r {
                    TokenSlotRole::Punct(s)
                    | TokenSlotRole::Skeleton { word: s, .. }
                    | TokenSlotRole::Substitutable { word: s, .. } => s.clone(),
                })
                .collect();

            let mut swaps = Vec::new();
            let mut satisfied = 0usize;
            let mut used_slots = HashSet::new();

            for &cw in cue_words {
                if toks.iter().any(|t| t == cw) {
                    satisfied += 1;
                    continue;
                }
                let mut best_slot: Option<(usize, String, f64, SwapSource)> = None;
                for (idx, role) in analysis.roles.iter().enumerate() {
                    if used_slots.contains(&idx) {
                        continue;
                    }
                    let TokenSlotRole::Substitutable {
                        word, candidates, ..
                    } = role
                    else {
                        continue;
                    };
                    if let Some(c) = candidates.iter().find(|c| c.word == cw) {
                        let better = best_slot.as_ref().map(|b| c.fit > b.2).unwrap_or(true);
                        if better {
                            best_slot = Some((idx, word.clone(), c.fit, c.source.clone()));
                        }
                    }
                }
                if let Some((idx, old_w, fit, src)) = best_slot {
                    used_slots.insert(idx);
                    for t in &mut toks {
                        if *t == old_w {
                            *t = cw.to_string();
                        }
                    }
                    swaps.push((old_w, cw.to_string(), fit, src));
                    satisfied += 1;
                }
            }

            if satisfied == 0 {
                continue;
            }
            let text = toks.join("");
            let score = (satisfied as f64) * 10.0 + base_sc - (swaps.len() as f64) * 0.05;
            let better = best
                .as_ref()
                .map(|b| satisfied > b.0 || (satisfied == b.0 && score > b.1))
                .unwrap_or(true);
            if better {
                best = Some((
                    satisfied,
                    score,
                    GeneratedSentence {
                        text,
                        swaps,
                        base_room: Some(rid),
                    },
                ));
            }
        }

        best.map(|(_, _, g)| g)
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.rooms.len(), self.id_to_word.len())
    }

    /// Read-only access to Vocab-1 word table (for cortex unsupervised relation discovery).
    pub fn vocab_words(&self) -> &[String] {
        &self.id_to_word
    }

    /// Read-only access to the original text of room `room_id`.
    pub fn room_text(&self, room_id: usize) -> Option<&str> {
        self.rooms.get(room_id).map(|r| r.text.as_str())
    }

    /// Document frequency (number of distinct rooms containing `wid`).
    #[allow(dead_code)]
    pub fn word_df(&self, wid: usize) -> usize {
        let Some(ps) = self.postings.get(wid) else {
            return 0;
        };
        let mut prev = u32::MAX;
        let mut df = 0usize;
        for p in ps {
            if p.room_id != prev {
                df += 1;
                prev = p.room_id;
            }
        }
        df
    }
}

/// Directly inherit all 36,140 Grade 1–6 learned Organ-1 rooms (`G1..G4 -> G5 -> G6`)
/// without running any reasoning/exam modules, and verify the streamlined hippocampus!
pub fn run_hippocampus_verification() -> Result<(), Box<dyn Error>> {
    let t0 = Instant::now();
    println!("================================================================================");
    println!(" HermitCrab Streamlined Hippocampus (Inheriting Full Grade 1–6 Learned Memory)");
    println!(" Pure Memory + Structural Substitution ONLY | Zero Reasoning | Zero jieba");
    println!("================================================================================");

    // 1. Directly inherit ALL learned Grade 1–6 textbook rooms (36,140 rooms).
    let mut frozen = graduate_grade1_to_4(false)?;
    for book in school_grade5::BOOKS {
        let (lines, _, _) = school_grade5::chapters(book)?;
        frozen.append_grade5_lines(&lines);
    }
    for book in school_grade6::BOOKS {
        let (lines, _, _) = school_grade6::chapters(book)?;
        frozen.append_grade5_lines(&lines);
    }
    let organ1_snap = MemoryPrefix::capture(frozen.memory());
    let inherited_rooms = frozen.memory().rooms.len();

    let mut hippo = SlimHippocampus::inherit_organ1(frozen.memory(), 2026);
    organ1_snap.verify(frozen.memory())?;
    let (base_rooms, base_vocab) = hippo.stats();
    println!(
        "[Step 1 Direct Inheritance] Grade 1–6 Organ 1 ({inherited_rooms} rooms) -> SlimHippocampus rooms={base_rooms}, self-mined vocab={base_vocab} (elapsed {:.2}s)",
        t0.elapsed().as_secs_f64()
    );

    // Freeze inherited 36k-room prefix before streaming new historical sentences!
    let inherited_prefix = HippocampusPrefix::capture(&hippo);

    // 2. Append new historical sentences online (append-only, 0 drift on all inherited rooms!).
    for w in [
        "韩信",
        "刘邦",
        "项羽",
        "萧何",
        "张良",
        "彭越",
        "英布",
        "大将军",
        "留侯",
        "梁王",
        "张三",
        "李四",
        "技术总监",
        "实习生",
    ] {
        hippo.admit_online_word(w);
    }
    let new_stream = [
        "韩信被刘邦封为大将军，韩信很高兴。",
        "韩信由大将军变成小兵，韩信很伤心。",
        "韩信在项羽那始终是小兵，韩信很伤心。",
        "萧何被刘邦封为丞相，萧何很高兴。",
        "张良被刘邦封为留侯，张良很高兴。",
        "彭越被刘邦封为梁王，彭越很高兴。",
        "张三被李四封为技术总监，张三很高兴。",
        "大将军是军队中职位最高的统帅。",
        "小兵是军队中级别最低的士兵。",
        "职位越高，获得的利益就越多。",
    ];
    let added = hippo.ingest_stream(new_stream);
    let flipped = inherited_prefix.verify(&hippo)?;
    let (now_rooms, now_vocab) = hippo.stats();
    println!(
        "[Step 2 Append-Only Stream] +{added} new rooms -> total_rooms={now_rooms}, vocab={now_vocab} | inherited {base_rooms}-room max_flipped_bits={flipped}"
    );

    // 3. Cloze Memory Recall across BOTH inherited G1–G6 textbooks AND newly streamed lines!
    println!("\n[Step 3 Cloze Recall (Inherited Grade 1–6 Textbooks + Newly Streamed Memory)]");
    let cloze_tests: Vec<(&str, Vec<&str>, bool)> = vec![
        // Real inherited Grade 1–6 textbook sentences:
        ("老山羊把一车___送给___", vec!["白菜", "小灰兔"], true),
        ("奶奶把___抱起来", vec!["小女孩"], true),
        ("___打扫得十分___，甚至连一片落叶都没有", vec!["街道", "干净"], true),
        ("种子被___紧紧地___着", vec!["泥土", "包裹"], true),
        // Newly streamed historical lines:
        ("韩信被___封为___，韩信很高兴。", vec!["刘邦", "大将军"], true),
        ("韩信由___变成___，韩信很伤心。", vec!["大将军", "小兵"], true),
        ("职位越高，获得的___就越___。", vec!["利益", "多"], true),
        // Unlearned alien sentence -> MUST abstain!
        ("阿法克在___里发现了___。", vec![], false),
    ];
    let mut cloze_ok = 0usize;
    for (masked, exp, should_hit) in &cloze_tests {
        let got = hippo.fill_cloze(masked);
        let pass = match (&got, *should_hit) {
            (Some(res), true) => res.filled_slots == *exp,
            (None, false) => true,
            _ => false,
        };
        cloze_ok += usize::from(pass);
        match got {
            Some(res) => println!(
                "  [{}] 「{masked}」 -> filled={:?} (expected={exp:?}) | room=#{} | full=「{}」",
                if pass { "OK" } else { "MISS" },
                res.filled_slots,
                res.witness_room,
                res.reconstructed
            ),
            None => println!(
                "  [{}] 「{masked}」 -> ABSTAIN (expected_hit={should_hit})",
                if pass { "OK" } else { "MISS" },
            ),
        }
    }
    println!("[Cloze Summary] {cloze_ok}/{}", cloze_tests.len());

    // 4. Pure Structural Substitution over the FULL inherited 36k-room vocabulary!
    println!("\n[Step 4 Pure Structural Substitution (Using Full Inherited 36k-Room Vocab!)]");
    for target in [
        "韩信被刘邦封为大将军，韩信很高兴。",
        "奶奶把小女孩抱起来。",
    ] {
        let analysis = hippo.analyze_structure(target);
        println!("  Target: 「{target}」");
        for role in &analysis.roles {
            match role {
                TokenSlotRole::Punct(p) => println!("    [Punct]    {p}"),
                TokenSlotRole::Skeleton { word, df } => {
                    println!("    [Skeleton] {word} (df={df})")
                }
                TokenSlotRole::Substitutable {
                    word,
                    df,
                    candidates,
                } => {
                    let preview: Vec<String> = candidates
                        .iter()
                        .take(5)
                        .map(|c| format!("{}({:.2})", c.word, c.fit))
                        .collect();
                    println!("    [Slot]     {word} (df={df}) <-> [{}]", preview.join(", "));
                }
            }
        }
        let variants = hippo.generate_structural_variants(target, 6, true);
        for (i, v) in variants.iter().enumerate() {
            let sw: Vec<String> = v
                .swaps
                .iter()
                .map(|(a, b, f, _)| format!("{a}->{b}({f:.2})"))
                .collect();
            println!("    -> #{:02} 「{}」  [swaps: {}]", i + 1, v.text, sw.join(", "));
        }
    }

    // 5. Structural Relation Sets (Step 1 output: interchangeable words -> same structural relation set!)
    println!("\n[Step 5 Pure Structural Relation Sets (Zero Semantics — Antonyms Stay In Same Set!)]");
    let rel_sets = hippo.extract_relation_sets("韩信被刘邦封为大将军，韩信很高兴。");
    for (idx, rs) in rel_sets.iter().enumerate() {
        let ms: Vec<String> = rs
            .members
            .iter()
            .take(8)
            .map(|(w, f)| format!("{w}({f:.2})"))
            .collect();
        println!(
            "  Set #{:02} [slot=「{}」 frame={}] => {{{}}}",
            idx + 1,
            rs.slot_word,
            rs.frame_label,
            ms.join(", ")
        );
    }

    // 6. Template-free `speak_from_words`
    println!("\n[Step 6 Template-Free Speak From Cue Words]");
    for cues in [
        vec!["萧何", "小兵", "伤心"],
        vec!["张三", "大将军", "高兴"],
    ] {
        match hippo.speak_from_words(&cues) {
            Some(g) => println!(
                "  cues={cues:?} -> 「{}」 (shell_room={:?}, swaps={:?})",
                g.text,
                g.base_room,
                g.swaps
                    .iter()
                    .map(|(a, b, _, _)| format!("{a}->{b}"))
                    .collect::<Vec<_>>()
            ),
            None => println!("  cues={cues:?} -> (no matching shell)"),
        }
    }

    inherited_prefix.verify(&hippo)?;
    organ1_snap.verify(frozen.memory())?;
    println!(
        "\n[Hippocampus PASS] inherited {base_rooms} G1–6 rooms + streamed {added} rooms | max_flipped_bits=0 | {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_corpus() -> Vec<&'static str> {
        vec![
            "韩信被刘邦封为大将军，韩信很高兴。",
            "韩信由大将军变成小兵，韩信很伤心。",
            "萧何被刘邦封为丞相，萧何很高兴。",
            "张良被刘邦封为留侯，张良很高兴。",
            "彭越被刘邦封为梁王，彭越很高兴。",
            "英布由九江王变成小兵，英布很伤心。",
            "大将军是军队中职位最高的统帅。",
            "小兵是军队中级别最低的士兵。",
            "利益越多，人就越高兴。",
            "失去利益，人就越伤心。",
            "老山羊把一车白菜送给小灰兔。",
            "小灰兔把一车白菜拉回家里。",
        ]
    }

    #[test]
    fn slim_hippocampus_append_only_has_zero_bit_drift() {
        let mut h = SlimHippocampus::from_corpus(sample_corpus(), 77);
        let snap = HippocampusPrefix::capture(&h);
        assert!(h.admit_online_word("张三"));
        assert!(h.admit_online_word("李四"));
        assert!(h.admit_online_word("技术总监"));
        let added = h.ingest_stream([
            "张三被李四封为技术总监，张三很高兴。",
            "技术总监是公司中职位最高的管理者。",
        ]);
        assert_eq!(added, 2);
        assert_eq!(snap.verify(&h).expect("prefix must remain bit-identical"), 0);
    }

    #[test]
    fn slim_hippocampus_inherit_organ1_preserves_source_zero_drift() {
        let mut base = TextbookMemoryOrgan1::new(42);
        for line in sample_corpus() {
            base.store_lesson_line(line);
        }
        let base_snap = MemoryPrefix::capture(&base);
        let mut h = SlimHippocampus::inherit_organ1(&base, 42);
        base_snap
            .verify(&base)
            .expect("inheriting Organ 1 must be strictly read-only");
        assert_eq!(h.rooms.len(), base.rooms.len());
        let h_snap = HippocampusPrefix::capture(&h);
        h.admit_online_word("张三");
        h.ingest_stream(["张三被刘邦封为大将军，张三很高兴。"]);
        assert_eq!(
            h_snap.verify(&h).expect("inherited rooms must stay 0-drift"),
            0
        );
    }

    #[test]
    fn slim_hippocampus_cloze_recovers_multiple_blanks_and_abstains_on_unseen() {
        let h = SlimHippocampus::from_corpus(sample_corpus(), 77);

        let r1 = h
            .fill_cloze("韩信被___封为___，韩信很高兴。")
            .expect("must recover learned cloze");
        assert_eq!(r1.filled_slots, vec!["刘邦", "大将军"]);
        assert_eq!(r1.reconstructed, "韩信被刘邦封为大将军，韩信很高兴。");

        let r2 = h
            .fill_cloze("老山羊把一车___送给___。")
            .expect("must recover second cloze");
        assert_eq!(r2.filled_slots, vec!["白菜", "小灰兔"]);

        let alien = h.fill_cloze("阿法克把___送给了___。");
        assert!(alien.is_none(), "unseen alien cloze must abstain");
    }

    #[test]
    fn slim_hippocampus_discovers_substitutable_slots_and_generates_sentences() {
        let h = SlimHippocampus::from_corpus(sample_corpus(), 77);
        let target = "韩信被刘邦封为大将军，韩信很高兴。";
        let analysis = h.analyze_structure(target);

        let mut hanxin_peers = Vec::new();
        let mut dajiangjun_peers = Vec::new();
        for role in &analysis.roles {
            if let TokenSlotRole::Substitutable {
                word, candidates, ..
            } = role
            {
                if word == "韩信" {
                    hanxin_peers.extend(candidates.iter().map(|c| c.word.clone()));
                }
                if word == "大将军" {
                    dajiangjun_peers.extend(candidates.iter().map(|c| c.word.clone()));
                }
            }
        }
        assert!(
            hanxin_peers
                .iter()
                .any(|w| w == "萧何" || w == "张良" || w == "彭越"),
            "expected person peers for 韩信, got {hanxin_peers:?}"
        );
        assert!(
            dajiangjun_peers
                .iter()
                .any(|w| w == "丞相" || w == "留侯" || w == "梁王"),
            "expected title peers for 大将军, got {dajiangjun_peers:?}"
        );

        let variants = h.generate_structural_variants(target, 6, true);
        assert!(
            variants.len() >= 3,
            "expected multiple structurally valid variants, got {variants:?}"
        );
        for v in &variants {
            assert!(
                v.text.contains("被") && v.text.contains("封为") && v.text.contains("，"),
                "structural skeleton must stay intact in `{}`",
                v.text
            );
        }
    }

    #[test]
    fn slim_hippocampus_speaks_from_cue_words_without_templates() {
        let h = SlimHippocampus::from_corpus(sample_corpus(), 77);
        let g = h
            .speak_from_words(&["萧何", "小兵", "伤心"])
            .expect("must synthesize a sentence from hippocampal shell + swaps");
        assert!(
            g.text.contains("萧何") && g.text.contains("小兵") && g.text.contains("伤心"),
            "spoken sentence should realize all cues: {}",
            g.text
        );
    }

    #[test]
    fn slim_hippocampus_extracts_clean_structural_relation_sets() {
        let h = SlimHippocampus::from_corpus(sample_corpus(), 77);
        let sets = h.extract_relation_sets("韩信被刘邦封为大将军，韩信很高兴。");
        let find_set = |w: &str| {
            sets.iter()
                .find(|s| s.slot_word == w)
                .map(|s| s.members.iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        let s_person = find_set("韩信");
        assert!(
            s_person.contains(&"萧何") && s_person.contains(&"张良"),
            "person relation set missing peers: {s_person:?}"
        );
        let s_title = find_set("大将军");
        assert!(
            s_title.contains(&"丞相") && s_title.contains(&"留侯"),
            "title relation set missing peers: {s_title:?}"
        );
    }

    #[test]
    fn door1_parallel_comparison_splits_multi_slot_v_conflict_and_refines_glued_blocks() {
        let mut lex = SelfMinedLexicon::default();
        lex.confirm_block("小雀");
        lex.confirm_block("小燕");
        lex.confirm_block("圆池");
        lex.confirm_block("方池");
        let sentences = vec![
            "小雀在圆池边。".to_string(),
            "小燕在方池边。".to_string(),
            "这个池很深。".to_string(),
            "小雀在喝水。".to_string(),
        ];
        let cmp = SlimHippocampus::compare_passage_with_lexicon(&lex, &sentences);
        // Sentence 0 vs 1 must trigger V-conflict; sentence 0 vs 3 (elaboration) must NOT!
        assert!(cmp.conflicts.contains(&(0, 1)));
        assert!(!cmp.conflicts.contains(&(0, 3)));
        // Glued "圆池"/"方池" share standalone suffix "池" -> emit split hints!
        assert!(
            cmp.split_hints.iter().any(|(w, parts)| w == "圆池" && parts == &["圆", "池"]),
            "expected split hint for 圆池, got {:?}",
            cmp.split_hints
        );
        // Applying reverse feedback refines segmentation cleanly and discovers both slots!
        for (w, parts) in &cmp.split_hints {
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            lex.confirm_split(w, &refs);
        }
        let cmp2 = SlimHippocampus::compare_passage_with_lexicon(&lex, &sentences);
        assert!(cmp2.conflicts.contains(&(0, 1)));
        let has_actor_slot = cmp2
            .slot_groups
            .iter()
            .any(|g| g.members.contains("小雀") && g.members.contains("小燕"));
        let has_shape_slot = cmp2
            .slot_groups
            .iter()
            .any(|g| g.members.contains("圆") && g.members.contains("方"));
        assert!(has_actor_slot, "expected 小雀/小燕 slot group, got {:?}", cmp2.slot_groups);
        assert!(has_shape_slot, "expected 圆/方 slot group, got {:?}", cmp2.slot_groups);
    }

    #[test]
    fn reverse_feedback_into_hippocampus_preserves_zero_drift_on_frozen_rooms() {
        let mut h = SlimHippocampus::from_corpus(
            ["小雀在圆池边。", "小燕在方池边。", "这个池很深。"],
            31,
        );
        let snap = HippocampusPrefix::capture(&h);
        assert!(h.feedback_confirm_word("木头小船"));
        h.feedback_confirm_word("圆池");
        assert!(h.feedback_split_word("圆池", &["圆", "池"]));
        assert_eq!(snap.verify(&h), Ok(0));
        let toks: Vec<String> = h
            .segment_surface("木头小船在圆池边。")
            .into_iter()
            .filter(|t| t.is_word())
            .map(|t| t.as_str().to_owned())
            .collect();
        assert_eq!(toks, ["木头小船", "在", "圆", "池边"]);
    }
}
