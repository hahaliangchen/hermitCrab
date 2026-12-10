//! Hippocampal habit-chunk surface assembly (HIPPO-GEN-02).
//!
//! Strictly obeys AGENTS.md, docs/HIPPO_GEN01_SPEC.md, and docs/PHYS02_HIPPO_GEN02_SPEC.md:
//! - Zero hardcoded sentence templates or verb-to-template lookup tables.
//! - Mines AnchorChunks, 2-slot LeftHalfChunks / RightHalfChunks, full 3-slot VerbHabitFrames,
//!   and ClauseConnectors read-only from Organ 1 rooms with real `witness_room` provenance.
//! - Three-tier assembly priority:
//!   1) Direct 3-slot VerbHabitFrame (`mode=direct_frame`, `borrowed=false`)
//!   2) 2-slot Left+Right Half-Chunk Seam Stitch (`mode=half_stitch`, `borrowed=false`)
//!   3) Organ 1 3D geometric peer borrowing fallback (`mode=borrowed_3d`, `borrowed=true`)
//! - Cross-step same-patient discourse compression in multi-step closed-loop chains.
//! - Zero Softmax: local chunk competition and closed-loop verification use
//!   `ReLU^2` resonance and a 4D differentiable hinge scoring head (`< 1e-7` grad err).

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};
use rayon::prelude::*;

use super::bezier_thought::Point;
use crate::math3d::{dot3, norm3, unit3};
use crate::school_grade1::{add3, is_cjk, scale3, tokenize_school_text, TextbookMemoryOrgan1};

const TOP_K_CHUNKS_PER_ANCHOR: usize = 16;
const TOP_K_CANDIDATES: usize = 16;
const MAX_GLUE_CHARS: usize = 3;
const PEER_RESONANCE_MIN: f64 = 0.12;
const CLOSED_LOOP_MIN: f64 = 0.12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ChunkPos {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug)]
pub(crate) struct AnchorChunk {
    pub anchor: String,
    pub text: String,
    pub anchor_pos: ChunkPos,
    pub coord: Point,
    pub left_token: String,
    pub right_token: String,
    pub support: usize,
    pub sources: usize,
    pub witness_room: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SlotOrder {
    Avb,
    Abv,
    Bva,
}

impl SlotOrder {
    pub(crate) fn label(self) -> &'static str {
        match self {
            SlotOrder::Avb => "AVB",
            SlotOrder::Abv => "ABV",
            SlotOrder::Bva => "BVA",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RightOrder {
    /// Verb + optional inner glue + patient + optional suffix (e.g. "照亮了大地", "烘干衣服", "载着木箱").
    Vb,
    /// Disposal marker + patient + verb + optional suffix (e.g. "把衣服晒干了", "把水烤干").
    Bv,
    /// Passive marker + actor + verb + optional suffix (e.g. "被太阳照亮", "被泪水打湿").
    PassiveAv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AssemblyMode {
    DirectFrame,
    HalfStitch,
    Borrowed3d,
}

impl AssemblyMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            AssemblyMode::DirectFrame => "direct_frame",
            AssemblyMode::HalfStitch => "half_stitch",
            AssemblyMode::Borrowed3d => "borrowed_3d",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LeftHalfChunk {
    pub verb: String,
    pub pre_glue: String,
    pub actor_sample: String,
    pub coord: Point,
    pub support: usize,
    pub sources: usize,
    pub witness_room: usize,
    pub witness_text: String,
}

#[derive(Clone, Debug)]
pub(crate) struct RightHalfChunk {
    pub verb: String,
    pub order: RightOrder,
    pub mid: String,
    pub inner: String,
    pub suffix: String,
    pub coord: Point,
    pub support: usize,
    pub sources: usize,
    pub witness_room: usize,
    pub witness_text: String,
}

#[derive(Clone, Debug)]
pub(crate) struct VerbHabitFrame {
    pub verb: String,
    pub order: SlotOrder,
    pub prefix: String,
    pub mid: String,
    pub inner: String,
    pub suffix: String,
    pub coord: Point,
    pub support: usize,
    pub sources: usize,
    pub witness_room: usize,
    pub witness_text: String,
}

impl VerbHabitFrame {
    pub(crate) fn pattern_tag(&self) -> String {
        format!(
            "{}[{}|{}|{}|{}]",
            self.order.label(),
            self.prefix,
            self.mid,
            self.inner,
            self.suffix
        )
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ClauseConnector {
    pub text: String,
    pub interior: bool,
    pub support: usize,
    pub witness_room: usize,
}

/// Read-only mined hippocampal habit bank over Organ 1 rooms.
pub(crate) struct HippocampalHabitBank {
    pub scanned_rooms: usize,
    pub anchor_chunks: BTreeMap<String, Vec<AnchorChunk>>,
    pub left_halves: BTreeMap<String, Vec<LeftHalfChunk>>,
    pub right_halves: BTreeMap<String, Vec<RightHalfChunk>>,
    pub verb_frames: BTreeMap<String, Vec<VerbHabitFrame>>,
    pub same_subject_connectors: Vec<ClauseConnector>,
    pub shift_subject_connectors: Vec<ClauseConnector>,
    pub verb_coord_connectors: Vec<ClauseConnector>,
    word_coords: BTreeMap<String, Point>,
    word_rooms: BTreeMap<String, BTreeSet<usize>>,
    total_anchor_chunks: usize,
    total_left_halves: usize,
    total_right_halves: usize,
    total_verb_frames: usize,
}

#[derive(Clone)]
struct RawChunkObs {
    anchor: String,
    text: String,
    anchor_pos: ChunkPos,
    left_token: String,
    right_token: String,
    room: usize,
    source: usize,
}

#[derive(Clone)]
struct RawLeftHalfObs {
    verb: String,
    pre_glue: String,
    actor_sample: String,
    room: usize,
    source: usize,
    clause: String,
}

#[derive(Clone)]
struct RawRightHalfObs {
    verb: String,
    order: RightOrder,
    mid: String,
    inner: String,
    suffix: String,
    room: usize,
    source: usize,
    clause: String,
}

#[derive(Clone)]
struct RawFrameObs {
    verb: String,
    order: SlotOrder,
    prefix: String,
    mid: String,
    inner: String,
    suffix: String,
    room: usize,
    source: usize,
    clause: String,
}

#[derive(Clone)]
struct RawConnectorObs {
    text: String,
    interior: bool,
    kind: u8, // 0 = same_subject, 1 = shift_subject, 2 = verb_coord
    room: usize,
}

fn relu2(x: f64) -> f64 {
    let r = x.max(0.0);
    r * r
}

fn is_noun_tag(t: &Tag<'_>) -> bool {
    (t.tag.starts_with('n') || matches!(t.tag, "s" | "f")) && t.word.chars().all(is_cjk)
}

fn is_verb_tag(t: &Tag<'_>) -> bool {
    matches!(t.tag, "v" | "vi" | "vd")
        && t.word.chars().all(is_cjk)
        && !matches!(t.word, "把" | "被")
}

fn is_functional_glue_tag(t: &Tag<'_>) -> bool {
    (matches!(t.tag, "p" | "ul" | "uz" | "ug" | "y") || matches!(t.word, "把" | "被"))
        && t.word.chars().all(is_cjk)
        && !matches!(t.word, "吗" | "呢" | "吧" | "啊" | "呀" | "哦" | "嘛" | "呐")
}

fn is_nonasserted(t: &Tag<'_>) -> bool {
    matches!(
        t.word,
        "不" | "没"
            | "没有"
            | "未"
            | "别"
            | "不要"
            | "是否"
            | "吗"
            | "呢"
            | "什么"
            | "怎样"
            | "怎么"
            | "哪"
            | "谁"
            | "为什么"
    )
}

fn looks_like_compound_verb(word: &str, tagger: &Jieba) -> bool {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() != 2 || !chars.iter().all(|&c| is_cjk(c)) {
        return false;
    }
    let first = chars[0].to_string();
    tagger.tag(&first, false).iter().any(is_verb_tag)
}

fn is_pre_aspect_verb(tags: &[Tag<'_>], idx: usize, tagger: &Jieba) -> bool {
    let tok = &tags[idx];
    let has_aspect = tags
        .get(idx + 1)
        .is_some_and(|t| matches!(t.tag, "ul" | "uz" | "ug"));
    has_aspect
        && tok.word.chars().all(is_cjk)
        && (1..=4).contains(&tok.word.chars().count())
        && (tok.tag == "vn" || looks_like_compound_verb(tok.word, tagger))
}

/// Extract a clean nominal span from a contiguous slice of tags.
/// Returns `(byte_start, byte_end, text)` relative to `clause` using pointer offsets.
fn nominal_head_span(clause: &str, tags: &[Tag<'_>]) -> Option<(usize, usize, String)> {
    let base = clause.as_ptr() as usize;
    let mut slice = tags;
    if let Some(i) = slice.iter().rposition(|t| t.tag == "uj") {
        if !slice[..i]
            .iter()
            .all(|t| is_noun_tag(t) || t.tag == "r" || t.tag == "uj" || t.tag == "a")
        {
            return None;
        }
        slice = &slice[i + 1..];
    }
    let start = slice.iter().position(is_noun_tag)?;
    if !slice[..start]
        .iter()
        .all(|t| matches!(t.tag, "m" | "q" | "mq" | "r" | "a" | "d"))
    {
        return None;
    }
    let end = slice[start..]
        .iter()
        .take_while(|t| is_noun_tag(t))
        .count();
    if end == 0 || start + end != slice.len() {
        return None;
    }
    let first = slice[start].word;
    let last = slice[start + end - 1].word;
    let b0 = first.as_ptr() as usize - base;
    let b1 = last.as_ptr() as usize + last.len() - base;
    let text = clause.get(b0..b1)?;
    let chars = text.chars().count();
    ((1..=6).contains(&chars) && text.chars().all(is_cjk)).then(|| (b0, b1, text.to_owned()))
}

fn subject_span(clause: &str, tags: &[Tag<'_>]) -> Option<(usize, usize, String)> {
    let end = tags.iter().rposition(|t| !matches!(t.tag, "d" | "t"))? + 1;
    let slice = &tags[..end];
    if slice.last().is_some_and(|t| t.tag == "uv") {
        let cut = slice.len().checked_sub(2)?;
        return nominal_head_span(clause, &slice[..cut]);
    }
    nominal_head_span(clause, slice)
}

/// Collect a verb span starting at `tags[idx]`. Returns `(end_idx_exclusive, verb_text)`.
fn verb_span(clause: &str, tags: &[Tag<'_>], idx: usize) -> Option<(usize, String)> {
    let base = clause.as_ptr() as usize;
    let head = &tags[idx];
    if !is_verb_tag(head) {
        return None;
    }
    let mut end_idx = idx + 1;
    let head_chars = head.word.chars().count();
    // Fuse 1-char verb + 1-char resultative complement (a/v) or aspect marker (uz)
    // when it forms a standard 2-char predicate surface (e.g. 晒+干 -> 晒干, 载+着 -> 载着).
    if head_chars == 1 {
        if let Some(next) = tags.get(idx + 1) {
            let next_chars = next.word.chars().count();
            if next_chars == 1
                && next.word.chars().all(is_cjk)
                && (matches!(next.tag, "a" | "v" | "vi" | "vd" | "uz")
                    && !matches!(next.word, "一" | "不" | "没" | "把" | "被"))
            {
                end_idx = idx + 2;
            }
        }
    }
    let first = tags[idx].word;
    let last = tags[end_idx - 1].word;
    let b0 = first.as_ptr() as usize - base;
    let b1 = last.as_ptr() as usize + last.len() - base;
    let text = clause.get(b0..b1)?;
    let chars = text.chars().count();
    ((1..=4).contains(&chars) && text.chars().all(is_cjk)).then(|| (end_idx, text.to_owned()))
}

fn extract_glue(clause: &str, tags: &[Tag<'_>]) -> Option<String> {
    if tags.is_empty() {
        return Some(String::new());
    }
    if !tags.iter().all(is_functional_glue_tag) {
        return None;
    }
    let base = clause.as_ptr() as usize;
    let b0 = tags.first()?.word.as_ptr() as usize - base;
    let last = tags.last()?.word;
    let b1 = last.as_ptr() as usize + last.len() - base;
    let text = clause.get(b0..b1)?;
    let chars = text.chars().count();
    (chars <= MAX_GLUE_CHARS && text.chars().all(is_cjk)).then(|| text.to_owned())
}

fn mine_clause_frame(
    clause: &str,
    tags: &[Tag<'_>],
    tagger: &Jieba,
    room: usize,
    source: usize,
) -> Option<RawFrameObs> {
    if tags.len() < 3 || tags.iter().any(is_nonasserted) {
        return None;
    }
    // Check for prepositional voice/disposal structure: [NP0] [p] [NP1] [V] [tail]
    let p_positions: Vec<usize> = tags
        .iter()
        .enumerate()
        .filter_map(|(i, t)| matches!(t.word, "把" | "被").then_some(i))
        .collect();
    if p_positions.len() > 1 {
        return None;
    }
    if let [p_idx] = p_positions.as_slice() {
        let p_idx = *p_idx;
        if p_idx == 0 || p_idx + 2 >= tags.len() {
            return None;
        }
        let (_, _, np0) = subject_span(clause, &tags[..p_idx])?;
        let mid = extract_glue(clause, &tags[p_idx..=p_idx])?;
        if mid.is_empty() {
            return None;
        }
        let right = &tags[p_idx + 1..];
        let suffix_len = right
            .iter()
            .rev()
            .take_while(|t| is_functional_glue_tag(t))
            .count();
        let core_end = right.len().checked_sub(suffix_len)?;
        if core_end < 2 {
            return None;
        }
        let core = &right[..core_end];
        let (v_rel, v_end_rel, verb) = if let Some(v_rel) = core.iter().position(is_verb_tag) {
            if v_rel == 0 {
                return None;
            }
            let (v_end_rel, verb) = verb_span(clause, right, v_rel)?;
            (v_rel, v_end_rel, verb)
        } else {
            let last_idx = core_end - 1;
            let last_tok = &core[last_idx];
            let has_aspect_tail = right[core_end..]
                .first()
                .is_some_and(|t| matches!(t.tag, "ul" | "uz" | "ug"));
            if (has_aspect_tail || looks_like_compound_verb(last_tok.word, tagger))
                && last_tok.word.chars().all(is_cjk)
                && (1..=4).contains(&last_tok.word.chars().count())
            {
                (last_idx, core_end, last_tok.word.to_owned())
            } else {
                return None;
            }
        };
        let (_, _, np1) = nominal_head_span(clause, &right[..v_rel])?;
        if np0 == np1 {
            return None;
        }
        let suffix = extract_glue(clause, &right[v_end_rel..])?;
        let order = if tags[p_idx].word == "把" {
            SlotOrder::Abv
        } else {
            SlotOrder::Bva
        };
        return Some(RawFrameObs {
            verb,
            order,
            prefix: String::new(),
            mid,
            inner: String::new(),
            suffix,
            room,
            source,
            clause: clause.to_owned(),
        });
    }

    // Direct AVB structure: [NP_A] [optional glue] [V] [optional glue] [NP_B] [optional glue]
    let (v_idx, v_end, verb) = if let Some(v_idx) = tags.iter().position(is_verb_tag) {
        if v_idx == 0 {
            return None;
        }
        let (v_end, verb) = verb_span(clause, tags, v_idx)?;
        (v_idx, v_end, verb)
    } else if let Some(u_idx) = tags
        .iter()
        .position(|t| matches!(t.tag, "ul" | "uz" | "ug"))
        .filter(|&u| u >= 2 && u + 1 < tags.len())
    {
        let v_idx = u_idx - 1;
        let tok = &tags[v_idx];
        if !tok.word.chars().all(is_cjk) || !(1..=4).contains(&tok.word.chars().count()) {
            return None;
        }
        (v_idx, u_idx, tok.word.to_owned())
    } else {
        return None;
    };
    let (_, _, np_a) = subject_span(clause, &tags[..v_idx])?;
    if v_end >= tags.len() {
        return None;
    }
    let tail = &tags[v_end..];
    let inner_end = tail
        .iter()
        .take_while(|t| is_functional_glue_tag(t))
        .count();
    let inner = extract_glue(clause, &tail[..inner_end])?;
    let after_inner = &tail[inner_end..];
    if after_inner.is_empty() {
        return None;
    }
    let suffix_len = after_inner
        .iter()
        .rev()
        .take_while(|t| is_functional_glue_tag(t))
        .count();
    let obj_end = after_inner.len().checked_sub(suffix_len)?;
    if obj_end == 0 {
        return None;
    }
    let (_, _, np_b) = nominal_head_span(clause, &after_inner[..obj_end])?;
    if np_a == np_b {
        return None;
    }
    let suffix = extract_glue(clause, &after_inner[obj_end..])?;
    Some(RawFrameObs {
        verb,
        order: SlotOrder::Avb,
        prefix: String::new(),
        mid: String::new(),
        inner,
        suffix,
        room,
        source,
        clause: clause.to_owned(),
    })
}

/// Mine 2-slot LeftHalfChunks (`Actor + pre_glue + Verb`) without requiring an object slot.
fn mine_clause_left_halves(
    clause: &str,
    tags: &[Tag<'_>],
    tagger: &Jieba,
    room: usize,
    source: usize,
    out: &mut Vec<RawLeftHalfObs>,
) {
    if tags.len() < 2 || tags.iter().any(is_nonasserted) {
        return;
    }
    let mut i = 1usize;
    while i < tags.len() {
        let (v_end, verb) = if is_verb_tag(&tags[i]) {
            let Some((ve, v)) = verb_span(clause, tags, i) else {
                i += 1;
                continue;
            };
            (ve, v)
        } else if is_pre_aspect_verb(tags, i, tagger) {
            (i + 1, tags[i].word.to_owned())
        } else {
            i += 1;
            continue;
        };

        // Never bind across 把/被 to the left.
        let left_slice = &tags[..i];
        if left_slice
            .iter()
            .rev()
            .take(3)
            .any(|t| matches!(t.word, "把" | "被"))
        {
            i = v_end;
            continue;
        }
        // Optional short non-voice functional pre-glue (0..=1 token) immediately before V.
        let glue_len = left_slice
            .iter()
            .rev()
            .take(1)
            .take_while(|t| is_functional_glue_tag(t) && !matches!(t.word, "把" | "被"))
            .count();
        let actor_end = i - glue_len;
        if actor_end == 0 {
            i = v_end;
            continue;
        }
        let pre_glue = match extract_glue(clause, &tags[actor_end..i]) {
            Some(g) if g.chars().count() <= 2 => g,
            _ => {
                i = v_end;
                continue;
            }
        };
        let actor_tok = &tags[actor_end - 1];
        if !is_noun_tag(actor_tok) || !(2..=6).contains(&actor_tok.word.chars().count()) {
            i = v_end;
            continue;
        }
        let actor_sample = actor_tok.word.to_owned();
        out.push(RawLeftHalfObs {
            verb: verb.clone(),
            pre_glue: pre_glue.clone(),
            actor_sample: actor_sample.clone(),
            room,
            source,
            clause: clause.to_owned(),
        });
        // Also index head verb char for 2-char compound verbs (e.g. "太阳晒暖了院子" -> head "晒").
        if verb.chars().count() == 2 && is_verb_tag(&tags[i]) && tags[i].word.chars().count() == 1 {
            out.push(RawLeftHalfObs {
                verb: tags[i].word.to_owned(),
                pre_glue,
                actor_sample,
                room,
                source,
                clause: clause.to_owned(),
            });
        }
        i = v_end;
    }
}

/// Mine 2-slot RightHalfChunks (`把/被 + NP + V + suffix` or `V + inner + NP + suffix`)
/// without requiring a subject slot in the same clause.
fn mine_clause_right_halves(
    clause: &str,
    tags: &[Tag<'_>],
    tagger: &Jieba,
    room: usize,
    source: usize,
    out: &mut Vec<RawRightHalfObs>,
) {
    if tags.len() < 2 || tags.iter().any(is_nonasserted) {
        return;
    }

    // Pattern A: Disposal/Passive right half: [把|被] [NP] [V] [suffix?] (p_idx may be 0!)
    for (p_idx, t) in tags.iter().enumerate() {
        if !matches!(t.word, "把" | "被") {
            continue;
        }
        let Some(mid) = extract_glue(clause, &tags[p_idx..=p_idx]) else {
            continue;
        };
        if mid.is_empty() || p_idx + 2 >= tags.len() {
            continue;
        }
        let raw_right = &tags[p_idx + 1..];
        // Truncate relative-clause modifier tail at "的" (e.g. "被泪水打湿的枕巾" -> "被泪水打湿").
        let right_end = raw_right
            .iter()
            .position(|tok| tok.word == "的")
            .unwrap_or(raw_right.len());
        let right = &raw_right[..right_end];
        if right.len() < 2 {
            continue;
        }
        let suffix_len = right
            .iter()
            .rev()
            .take_while(|tok| is_functional_glue_tag(tok))
            .count();
        let core_end = right.len().saturating_sub(suffix_len);
        if core_end < 2 {
            continue;
        }
        let core = &right[..core_end];
        let parsed_v = if let Some(v_rel) = core.iter().position(is_verb_tag) {
            if v_rel == 0 {
                None
            } else {
                verb_span(clause, right, v_rel).map(|(ve, v)| (v_rel, ve, v))
            }
        } else {
            let last_idx = core_end - 1;
            let last_tok = &core[last_idx];
            let has_aspect_tail = right[core_end..]
                .first()
                .is_some_and(|tok| matches!(tok.tag, "ul" | "uz" | "ug"));
            if (has_aspect_tail
                || last_tok.tag == "vn"
                || looks_like_compound_verb(last_tok.word, tagger))
                && last_tok.word.chars().all(is_cjk)
                && (1..=4).contains(&last_tok.word.chars().count())
            {
                Some((last_idx, core_end, last_tok.word.to_owned()))
            } else {
                None
            }
        };
        let Some((v_rel, v_end_rel, verb)) = parsed_v else {
            continue;
        };
        if nominal_head_span(clause, &right[..v_rel]).is_none() {
            continue;
        }
        let Some(suffix) = extract_glue(clause, &right[v_end_rel..]) else {
            continue;
        };
        let order = if t.word == "把" {
            RightOrder::Bv
        } else {
            RightOrder::PassiveAv
        };
        out.push(RawRightHalfObs {
            verb: verb.clone(),
            order,
            mid: mid.clone(),
            inner: String::new(),
            suffix: suffix.clone(),
            room,
            source,
            clause: clause.to_owned(),
        });
        // Also index head verb char when verb is a 2-char compound with a verbal 1st char
        // (e.g. "把水烤干" -> head "烤", "把风吹散" -> head "吹", "把衣晒干" -> head "晒").
        if verb.chars().count() == 2 && (is_verb_tag(&right[v_rel]) && right[v_rel].word.chars().count() == 1 || looks_like_compound_verb(&verb, tagger)) {
            if let Some(head_ch) = verb.chars().next() {
                out.push(RawRightHalfObs {
                    verb: head_ch.to_string(),
                    order,
                    mid,
                    inner: String::new(),
                    suffix,
                    room,
                    source,
                    clause: clause.to_owned(),
                });
            }
        }
    }

    // Pattern B: Direct V + inner + NP + suffix right half (v_idx may be 0!)
    let mut i = 0usize;
    while i < tags.len() {
        let (v_end, verb) = if is_verb_tag(&tags[i]) {
            let Some((ve, v)) = verb_span(clause, tags, i) else {
                i += 1;
                continue;
            };
            (ve, v)
        } else if i + 2 < tags.len() && is_pre_aspect_verb(tags, i, tagger) {
            (i + 1, tags[i].word.to_owned())
        } else {
            i += 1;
            continue;
        };
        // Skip if governed by 把/被 immediately before.
        if tags[i.saturating_sub(4)..i]
            .iter()
            .any(|t| matches!(t.word, "把" | "被"))
        {
            i = v_end;
            continue;
        }
        if v_end >= tags.len() {
            break;
        }
        let tail = &tags[v_end..];
        let inner_end = tail
            .iter()
            .take_while(|t| is_functional_glue_tag(t) && !matches!(t.word, "把" | "被"))
            .count();
        let Some(inner) = extract_glue(clause, &tail[..inner_end]) else {
            i = v_end;
            continue;
        };
        let after_inner = &tail[inner_end..];
        if after_inner.is_empty() {
            i = v_end;
            continue;
        }
        // Take the immediate object phrase up to the next verb/preposition/clause boundary.
        let mut obj_lim = after_inner.len().min(6);
        for (k, tok) in after_inner.iter().take(obj_lim).enumerate() {
            if is_verb_tag(tok) || matches!(tok.word, "把" | "被") {
                obj_lim = k;
                break;
            }
        }
        let obj_slice = &after_inner[..obj_lim];
        let suffix_len = obj_slice
            .iter()
            .rev()
            .take_while(|t| is_functional_glue_tag(t) && !matches!(t.word, "把" | "被"))
            .count();
        let obj_end = obj_slice.len().saturating_sub(suffix_len);
        if obj_end == 0 {
            i = v_end;
            continue;
        }
        if nominal_head_span(clause, &obj_slice[..obj_end]).is_none() {
            i = v_end;
            continue;
        }
        let Some(suffix) = extract_glue(clause, &obj_slice[obj_end..]) else {
            i = v_end;
            continue;
        };
        out.push(RawRightHalfObs {
            verb: verb.clone(),
            order: RightOrder::Vb,
            mid: String::new(),
            inner: inner.clone(),
            suffix: suffix.clone(),
            room,
            source,
            clause: clause.to_owned(),
        });
        if verb.chars().count() == 2
            && is_verb_tag(&tags[i])
            && tags[i].word.chars().count() == 1
        {
            out.push(RawRightHalfObs {
                verb: tags[i].word.to_owned(),
                order: RightOrder::Vb,
                mid: String::new(),
                inner,
                suffix,
                room,
                source,
                clause: clause.to_owned(),
            });
        }
        i = v_end;
    }
}

fn mine_clause_chunks(
    clause: &str,
    tags: &[Tag<'_>],
    room: usize,
    source: usize,
    out: &mut Vec<RawChunkObs>,
) {
    if tags.len() < 2 || tags.iter().any(is_nonasserted) {
        return;
    }
    let base = clause.as_ptr() as usize;
    for (idx, tag) in tags.iter().enumerate() {
        if !(is_noun_tag(tag) || is_verb_tag(tag)) {
            continue;
        }
        let anchor_chars = tag.word.chars().count();
        if !(2..=6).contains(&anchor_chars) {
            continue;
        }
        let start = idx.saturating_sub(1);
        let mut end = (idx + 2).min(tags.len());
        if end - start < 2 {
            if start > 0 {
                // keep left
            } else if end < tags.len() {
                end += 1;
            } else {
                continue;
            }
        }
        let b0 = tags[start].word.as_ptr() as usize - base;
        let last_word = tags[end - 1].word;
        let b1 = last_word.as_ptr() as usize + last_word.len() - base;
        let Some(span) = clause.get(b0..b1) else {
            continue;
        };
        let char_len = span.chars().count();
        if !(2..=12).contains(&char_len) || !span.chars().all(is_cjk) {
            continue;
        }
        let anchor_pos = if idx == start {
            ChunkPos::Left
        } else if idx + 1 == end {
            ChunkPos::Right
        } else {
            ChunkPos::Center
        };
        out.push(RawChunkObs {
            anchor: tag.word.to_owned(),
            text: span.to_owned(),
            anchor_pos,
            left_token: tags[start].word.to_owned(),
            right_token: last_word.to_owned(),
            room,
            source,
        });
    }
}

fn mine_room_connectors(text: &str, room: usize, tagger: &Jieba, out: &mut Vec<RawConnectorObs>) {
    for sentence in text.split_inclusive(['。', '！', '；', '!', ';']) {
        let trimmed = sentence.trim();
        if trimmed.ends_with(['？', '?']) || trimmed.chars().filter(|&c| is_cjk(c)).count() < 6 {
            continue;
        }
        // Mine intra-clause verb coordination separators: [V1] [sep] [V2] (e.g. "、", "并", "又").
        let s_tags = tagger.tag(trimmed, false);
        for w in s_tags.windows(3) {
            let v0 = is_verb_tag(&w[0]) || looks_like_compound_verb(w[0].word, tagger);
            let v2 = is_verb_tag(&w[2]) || looks_like_compound_verb(w[2].word, tagger);
            if v0 && v2 && w[0].word != w[2].word {
                let sep = w[1].word;
                if sep == "、"
                    || (w[1].tag == "c"
                        && sep.chars().count() == 1
                        && sep.chars().all(is_cjk)
                        && !is_nonasserted(&w[1]))
                {
                    out.push(RawConnectorObs {
                        text: sep.to_owned(),
                        interior: true,
                        kind: 2,
                        room,
                    });
                }
            }
        }

        // Look for interior comma/semicolon clause boundaries.
        let mut iter = trimmed.split_inclusive(['，', '；', ',']).peekable();
        let mut prev_has_subject = false;
        let mut prev_punct: Option<char> = None;
        while let Some(part) = iter.next() {
            let Some(punct) = part.chars().last() else {
                continue;
            };
            let is_interior = iter.peek().is_some() && matches!(punct, '，' | '；');
            let body = part
                .trim_end_matches(['，', '；', '。', '！', '!', ';', ','])
                .trim();
            if body.chars().filter(|&c| is_cjk(c)).count() < 2 {
                prev_has_subject = false;
                prev_punct = None;
                continue;
            }
            let tags = tagger.tag(body, false);
            let has_verb = tags.iter().any(|t| {
                is_verb_tag(t)
                    || matches!(t.tag, "ul" | "uz" | "ug")
                    || matches!(t.word, "把" | "被")
            });
            let starts_with_noun = tags.first().is_some_and(is_noun_tag);
            if prev_has_subject && has_verb {
                if let Some(sep) = prev_punct {
                    if !starts_with_noun {
                        let lead = tags
                            .first()
                            .filter(|t| {
                                matches!(t.tag, "c" | "d")
                                    && t.word.chars().count() <= 2
                                    && t.word.chars().all(is_cjk)
                                    && !is_nonasserted(t)
                            })
                            .map(|t| t.word)
                            .unwrap_or("");
                        let conn_str = format!("{sep}{lead}");
                        if conn_str.chars().count() <= MAX_GLUE_CHARS {
                            out.push(RawConnectorObs {
                                text: conn_str,
                                interior: true,
                                kind: 0,
                                room,
                            });
                        }
                        if lead.is_empty() {
                            out.push(RawConnectorObs {
                                text: sep.to_string(),
                                interior: true,
                                kind: 0,
                                room,
                            });
                        }
                    } else {
                        out.push(RawConnectorObs {
                            text: sep.to_string(),
                            interior: true,
                            kind: 1,
                            room,
                        });
                    }
                }
            }
            if is_interior {
                prev_has_subject = starts_with_noun && has_verb;
                prev_punct = Some(punct);
            } else {
                if matches!(punct, '。' | '；') {
                    out.push(RawConnectorObs {
                        text: punct.to_string(),
                        interior: false,
                        kind: 1,
                        room,
                    });
                }
                prev_has_subject = false;
                prev_punct = None;
            }
        }
    }
}

impl HippocampalHabitBank {
    /// Strictly read-only mining over Organ 1 memory rooms. Modifies 0 bits of `memory`.
    pub(crate) fn mine(
        memory: &TextbookMemoryOrgan1,
        room_source: impl Fn(usize) -> usize + Sync,
    ) -> Self {
        let n_rooms = memory.rooms.len();
        let mut word_coords = BTreeMap::<String, Point>::new();
        for (wid, word) in memory.id_to_word.iter().enumerate() {
            let observed = memory.postings[wid]
                .iter()
                .map(|&(_, v)| v)
                .fold([0.0; 3], add3);
            if norm3(observed) > 1e-10 {
                word_coords.insert(word.clone(), unit3(observed));
            }
        }

        let tagger = Jieba::new();
        type RoomMined = (
            Vec<RawChunkObs>,
            Vec<RawLeftHalfObs>,
            Vec<RawRightHalfObs>,
            Vec<RawFrameObs>,
            Vec<RawConnectorObs>,
            Vec<String>,
        );
        let per_room: Vec<RoomMined> = (0..n_rooms)
            .into_par_iter()
            .map(|rid| {
                let text = memory.rooms[rid].text.as_str();
                let source = room_source(rid);
                let mut chunks = Vec::new();
                let mut left_halves = Vec::new();
                let mut right_halves = Vec::new();
                let mut frames = Vec::new();
                let mut connectors = Vec::new();
                let mut room_words = Vec::new();

                mine_room_connectors(text, rid, &tagger, &mut connectors);

                for sentence in text.split_inclusive(['。', '？', '?', '！', '!', '；', ';']) {
                    if sentence.trim_end().ends_with(['？', '?']) {
                        continue;
                    }
                    for group in
                        sentence.split(['：', ':', '、', '“', '”', '。', '！', '!', '；', ';', '\n'])
                    {
                        for clause in group
                            .split(['，', ','])
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            let cjk_count = clause.chars().filter(|&c| is_cjk(c)).count();
                            if !(3..=36).contains(&cjk_count) {
                                continue;
                            }
                            let tags = tagger.tag(clause, false);
                            for t in &tags {
                                if (is_noun_tag(t) || is_verb_tag(t))
                                    && t.word.chars().count() >= 2
                                {
                                    room_words.push(t.word.to_owned());
                                }
                            }
                            mine_clause_chunks(clause, &tags, rid, source, &mut chunks);
                            mine_clause_left_halves(
                                clause,
                                &tags,
                                &tagger,
                                rid,
                                source,
                                &mut left_halves,
                            );
                            mine_clause_right_halves(
                                clause,
                                &tags,
                                &tagger,
                                rid,
                                source,
                                &mut right_halves,
                            );
                            if let Some(frame) =
                                mine_clause_frame(clause, &tags, &tagger, rid, source)
                            {
                                frames.push(frame);
                            }
                        }
                    }
                }
                (
                    chunks,
                    left_halves,
                    right_halves,
                    frames,
                    connectors,
                    room_words,
                )
            })
            .collect();

        // Count glue recurrence across independent rooms (multi-witness filter for non-empty glue).
        let mut glue_rooms = BTreeMap::<(SlotOrder, u8, String), BTreeSet<usize>>::new();
        let mut left_pre_glue_rooms = BTreeMap::<String, BTreeSet<usize>>::new();
        let mut word_rooms = BTreeMap::<String, BTreeSet<usize>>::new();

        for (rid, (_, lhalves, rhalves, frames, _, rwords)) in per_room.iter().enumerate() {
            for w in rwords {
                word_rooms.entry(w.clone()).or_default().insert(rid);
            }
            for lh in lhalves {
                if !lh.pre_glue.is_empty() {
                    left_pre_glue_rooms
                        .entry(lh.pre_glue.clone())
                        .or_default()
                        .insert(lh.room);
                }
            }
            for rh in rhalves {
                let order = match rh.order {
                    RightOrder::Vb => SlotOrder::Avb,
                    RightOrder::Bv => SlotOrder::Abv,
                    RightOrder::PassiveAv => SlotOrder::Bva,
                };
                for (slot_id, g) in [(1u8, &rh.mid), (2u8, &rh.inner), (3u8, &rh.suffix)] {
                    if !g.is_empty() {
                        glue_rooms
                            .entry((order, slot_id, g.clone()))
                            .or_default()
                            .insert(rh.room);
                    }
                }
            }
            for f in frames {
                for (slot_id, g) in [
                    (0u8, &f.prefix),
                    (1u8, &f.mid),
                    (2u8, &f.inner),
                    (3u8, &f.suffix),
                ] {
                    if !g.is_empty() {
                        glue_rooms
                            .entry((f.order, slot_id, g.clone()))
                            .or_default()
                            .insert(f.room);
                    }
                }
            }
        }
        let min_glue_support = if n_rooms >= 2 { 2 } else { 1 };
        let glue_allowed = |order: SlotOrder, slot_id: u8, g: &str| -> bool {
            g.is_empty()
                || glue_rooms
                    .get(&(order, slot_id, g.to_owned()))
                    .is_some_and(|s| s.len() >= min_glue_support)
        };
        let pre_glue_allowed = |g: &str| -> bool {
            g.is_empty()
                || left_pre_glue_rooms
                    .get(g)
                    .is_some_and(|s| s.len() >= min_glue_support)
        };

        // Aggregate 3-slot VerbHabitFrames deterministically.
        type FrameKey = (String, SlotOrder, String, String, String, String);
        struct FrameAcc {
            rooms: BTreeSet<usize>,
            sources: BTreeSet<usize>,
            witness_room: usize,
            witness_text: String,
            coord_sum: Point,
        }
        let mut frame_acc = BTreeMap::<FrameKey, FrameAcc>::new();
        for (_, _, _, frames, _, _) in &per_room {
            for f in frames {
                if !glue_allowed(f.order, 0, &f.prefix)
                    || !glue_allowed(f.order, 1, &f.mid)
                    || !glue_allowed(f.order, 2, &f.inner)
                    || !glue_allowed(f.order, 3, &f.suffix)
                {
                    continue;
                }
                if matches!(f.order, SlotOrder::Abv | SlotOrder::Bva) && f.mid.is_empty() {
                    continue;
                }
                let key = (
                    f.verb.clone(),
                    f.order,
                    f.prefix.clone(),
                    f.mid.clone(),
                    f.inner.clone(),
                    f.suffix.clone(),
                );
                let c =
                    Self::phrase_coord_from_map(&word_coords, &f.clause, memory.rooms[f.room].e1);
                let entry = frame_acc.entry(key).or_insert_with(|| FrameAcc {
                    rooms: BTreeSet::new(),
                    sources: BTreeSet::new(),
                    witness_room: f.room,
                    witness_text: f.clause.clone(),
                    coord_sum: [0.0; 3],
                });
                if entry.rooms.insert(f.room) {
                    entry.coord_sum = add3(entry.coord_sum, c);
                }
                entry.sources.insert(f.source);
            }
        }
        let mut verb_frames = BTreeMap::<String, Vec<VerbHabitFrame>>::new();
        let mut total_verb_frames = 0usize;
        for ((verb, order, prefix, mid, inner, suffix), acc) in frame_acc {
            let coord = unit3(acc.coord_sum);
            if norm3(coord) <= 1e-10 {
                continue;
            }
            verb_frames
                .entry(verb.clone())
                .or_default()
                .push(VerbHabitFrame {
                    verb,
                    order,
                    prefix,
                    mid,
                    inner,
                    suffix,
                    coord,
                    support: acc.rooms.len(),
                    sources: acc.sources.len(),
                    witness_room: acc.witness_room,
                    witness_text: acc.witness_text,
                });
            total_verb_frames += 1;
        }
        for list in verb_frames.values_mut() {
            list.sort_by(|a, b| {
                b.support
                    .cmp(&a.support)
                    .then(b.sources.cmp(&a.sources))
                    .then(a.witness_room.cmp(&b.witness_room))
            });
            list.truncate(TOP_K_CANDIDATES);
        }

        // Aggregate 2-slot LeftHalfChunks deterministically.
        type LeftKey = (String, String, String); // (verb, pre_glue, actor_sample)
        let mut left_acc = BTreeMap::<LeftKey, FrameAcc>::new();
        for (_, lhalves, _, _, _, _) in &per_room {
            for lh in lhalves {
                if !pre_glue_allowed(&lh.pre_glue) {
                    continue;
                }
                let key = (
                    lh.verb.clone(),
                    lh.pre_glue.clone(),
                    lh.actor_sample.clone(),
                );
                let c =
                    Self::phrase_coord_from_map(&word_coords, &lh.clause, memory.rooms[lh.room].e1);
                let entry = left_acc.entry(key).or_insert_with(|| FrameAcc {
                    rooms: BTreeSet::new(),
                    sources: BTreeSet::new(),
                    witness_room: lh.room,
                    witness_text: lh.clause.clone(),
                    coord_sum: [0.0; 3],
                });
                if entry.rooms.insert(lh.room) {
                    entry.coord_sum = add3(entry.coord_sum, c);
                }
                entry.sources.insert(lh.source);
            }
        }
        let mut left_halves = BTreeMap::<String, Vec<LeftHalfChunk>>::new();
        for ((verb, pre_glue, actor_sample), acc) in left_acc {
            let coord = unit3(acc.coord_sum);
            if norm3(coord) <= 1e-10 {
                continue;
            }
            left_halves
                .entry(verb.clone())
                .or_default()
                .push(LeftHalfChunk {
                    verb,
                    pre_glue,
                    actor_sample,
                    coord,
                    support: acc.rooms.len(),
                    sources: acc.sources.len(),
                    witness_room: acc.witness_room,
                    witness_text: acc.witness_text,
                });
        }
        let mut total_left_halves = 0usize;
        for list in left_halves.values_mut() {
            list.sort_by(|a, b| {
                b.support
                    .cmp(&a.support)
                    .then(b.sources.cmp(&a.sources))
                    .then(a.witness_room.cmp(&b.witness_room))
            });
            list.truncate(TOP_K_CANDIDATES);
            total_left_halves += list.len();
        }

        // Aggregate 2-slot RightHalfChunks deterministically.
        type RightKey = (String, RightOrder, String, String, String);
        let mut right_acc = BTreeMap::<RightKey, FrameAcc>::new();
        for (_, _, rhalves, _, _, _) in &per_room {
            for rh in rhalves {
                let order_slot = match rh.order {
                    RightOrder::Vb => SlotOrder::Avb,
                    RightOrder::Bv => SlotOrder::Abv,
                    RightOrder::PassiveAv => SlotOrder::Bva,
                };
                if !glue_allowed(order_slot, 1, &rh.mid)
                    || !glue_allowed(order_slot, 2, &rh.inner)
                    || !glue_allowed(order_slot, 3, &rh.suffix)
                {
                    continue;
                }
                if matches!(rh.order, RightOrder::Bv | RightOrder::PassiveAv) && rh.mid.is_empty() {
                    continue;
                }
                let key = (
                    rh.verb.clone(),
                    rh.order,
                    rh.mid.clone(),
                    rh.inner.clone(),
                    rh.suffix.clone(),
                );
                let c =
                    Self::phrase_coord_from_map(&word_coords, &rh.clause, memory.rooms[rh.room].e1);
                let entry = right_acc.entry(key).or_insert_with(|| FrameAcc {
                    rooms: BTreeSet::new(),
                    sources: BTreeSet::new(),
                    witness_room: rh.room,
                    witness_text: rh.clause.clone(),
                    coord_sum: [0.0; 3],
                });
                if entry.rooms.insert(rh.room) {
                    entry.coord_sum = add3(entry.coord_sum, c);
                }
                entry.sources.insert(rh.source);
            }
        }
        let mut right_halves = BTreeMap::<String, Vec<RightHalfChunk>>::new();
        for ((verb, order, mid, inner, suffix), acc) in right_acc {
            let coord = unit3(acc.coord_sum);
            if norm3(coord) <= 1e-10 {
                continue;
            }
            right_halves
                .entry(verb.clone())
                .or_default()
                .push(RightHalfChunk {
                    verb,
                    order,
                    mid,
                    inner,
                    suffix,
                    coord,
                    support: acc.rooms.len(),
                    sources: acc.sources.len(),
                    witness_room: acc.witness_room,
                    witness_text: acc.witness_text,
                });
        }
        let mut total_right_halves = 0usize;
        for list in right_halves.values_mut() {
            list.sort_by(|a, b| {
                b.support
                    .cmp(&a.support)
                    .then(b.sources.cmp(&a.sources))
                    .then(a.witness_room.cmp(&b.witness_room))
            });
            list.truncate(TOP_K_CANDIDATES);
            total_right_halves += list.len();
        }

        // Aggregate AnchorChunks deterministically.
        struct ChunkAcc {
            anchor_pos: ChunkPos,
            left_token: String,
            right_token: String,
            rooms: BTreeSet<usize>,
            sources: BTreeSet<usize>,
            witness_room: usize,
            coord_sum: Point,
        }
        let mut chunk_acc = BTreeMap::<(String, String), ChunkAcc>::new();
        for (chunks, _, _, _, _, _) in &per_room {
            for c in chunks {
                let key = (c.anchor.clone(), c.text.clone());
                let vec =
                    Self::phrase_coord_from_map(&word_coords, &c.text, memory.rooms[c.room].e1);
                let entry = chunk_acc.entry(key).or_insert_with(|| ChunkAcc {
                    anchor_pos: c.anchor_pos,
                    left_token: c.left_token.clone(),
                    right_token: c.right_token.clone(),
                    rooms: BTreeSet::new(),
                    sources: BTreeSet::new(),
                    witness_room: c.room,
                    coord_sum: [0.0; 3],
                });
                if entry.rooms.insert(c.room) {
                    entry.coord_sum = add3(entry.coord_sum, vec);
                }
                entry.sources.insert(c.source);
            }
        }
        let mut anchor_chunks = BTreeMap::<String, Vec<AnchorChunk>>::new();
        for ((anchor, text), acc) in chunk_acc {
            let coord = unit3(acc.coord_sum);
            if norm3(coord) <= 1e-10 {
                continue;
            }
            anchor_chunks
                .entry(anchor.clone())
                .or_default()
                .push(AnchorChunk {
                    anchor,
                    text,
                    anchor_pos: acc.anchor_pos,
                    coord,
                    left_token: acc.left_token,
                    right_token: acc.right_token,
                    support: acc.rooms.len(),
                    sources: acc.sources.len(),
                    witness_room: acc.witness_room,
                });
        }
        let mut total_anchor_chunks = 0usize;
        for list in anchor_chunks.values_mut() {
            list.sort_by(|a, b| {
                b.support
                    .cmp(&a.support)
                    .then(b.sources.cmp(&a.sources))
                    .then(a.witness_room.cmp(&b.witness_room))
            });
            list.truncate(TOP_K_CHUNKS_PER_ANCHOR);
            total_anchor_chunks += list.len();
        }

        // Aggregate ClauseConnectors deterministically.
        let mut same_acc = BTreeMap::<(String, bool), (BTreeSet<usize>, usize)>::new();
        let mut shift_acc = BTreeMap::<(String, bool), (BTreeSet<usize>, usize)>::new();
        let mut coord_acc = BTreeMap::<(String, bool), (BTreeSet<usize>, usize)>::new();
        for (_, _, _, _, conns, _) in &per_room {
            for c in conns {
                let target = match c.kind {
                    0 => &mut same_acc,
                    2 => &mut coord_acc,
                    _ => &mut shift_acc,
                };
                let entry = target
                    .entry((c.text.clone(), c.interior))
                    .or_insert_with(|| (BTreeSet::new(), c.room));
                entry.0.insert(c.room);
            }
        }
        let finalize_conns = |map: BTreeMap<(String, bool), (BTreeSet<usize>, usize)>| {
            let mut v: Vec<ClauseConnector> = map
                .into_iter()
                .map(|((text, interior), (rooms, witness_room))| ClauseConnector {
                    text,
                    interior,
                    support: rooms.len(),
                    witness_room,
                })
                .collect();
            v.sort_by(|a, b| {
                b.interior
                    .cmp(&a.interior)
                    .then(b.support.cmp(&a.support))
                    .then(a.text.chars().count().cmp(&b.text.chars().count()))
                    .then(a.witness_room.cmp(&b.witness_room))
            });
            v
        };

        Self {
            scanned_rooms: n_rooms,
            anchor_chunks,
            left_halves,
            right_halves,
            verb_frames,
            same_subject_connectors: finalize_conns(same_acc),
            shift_subject_connectors: finalize_conns(shift_acc),
            verb_coord_connectors: finalize_conns(coord_acc),
            word_coords,
            word_rooms,
            total_anchor_chunks,
            total_left_halves,
            total_right_halves,
            total_verb_frames,
        }
    }

    pub(crate) fn anchor_chunk_count(&self) -> usize {
        self.total_anchor_chunks
    }

    pub(crate) fn left_half_count(&self) -> usize {
        self.total_left_halves
    }

    pub(crate) fn right_half_count(&self) -> usize {
        self.total_right_halves
    }

    pub(crate) fn verb_frame_count(&self) -> usize {
        self.total_verb_frames
    }

    fn phrase_coord_from_map(
        word_coords: &BTreeMap<String, Point>,
        text: &str,
        fallback_e1: Point,
    ) -> Point {
        let mut sum = [0.0; 3];
        let mut seen = BTreeSet::new();
        for tok in tokenize_school_text(text) {
            if !seen.insert(tok.clone()) {
                continue;
            }
            if let Some(&v) = word_coords.get(&tok) {
                let w = if tok.chars().count() >= 2 { 1.6 } else { 0.6 };
                sum = add3(sum, scale3(v, w));
            }
        }
        if norm3(sum) > 1e-10 {
            unit3(sum)
        } else {
            unit3(fallback_e1)
        }
    }

    /// Exact Organ 1 whole-word coordinate (returns None for unattested alien words).
    pub(crate) fn word_coord(&self, word: &str) -> Option<Point> {
        if let Some(&v) = self.word_coords.get(word) {
            return Some(v);
        }
        if word.chars().count() > 2 && self.word_rooms.contains_key(word) {
            let mut sum = [0.0; 3];
            let chars: Vec<char> = word.chars().collect();
            for win in chars.windows(2) {
                let bg: String = win.iter().collect();
                if let Some(&v) = self.word_coords.get(&bg) {
                    sum = add3(sum, v);
                }
            }
            if norm3(sum) > 1e-10 {
                return Some(unit3(sum));
            }
        }
        None
    }

    pub(crate) fn is_attested_word(&self, word: &str) -> bool {
        self.word_coords.contains_key(word)
            || self.word_rooms.contains_key(word)
            || self.anchor_chunks.contains_key(word)
            || self.verb_frames.contains_key(word)
            || self.left_halves.contains_key(word)
            || self.right_halves.contains_key(word)
    }

    /// Project a slice of boundary-clean text segments into Organ 1 3D space
    /// (prevents cross-slot bigram hallucinations like "热风"+"吹干" -> "风吹").
    pub(crate) fn project_segments(&self, segments: &[&str]) -> Point {
        let mut bigram_sum = [0.0; 3];
        let mut char_sum = [0.0; 3];
        let mut seen = BTreeSet::new();
        for &seg in segments {
            if seg.is_empty() {
                continue;
            }
            for tok in tokenize_school_text(seg) {
                if !seen.insert(tok.clone()) {
                    continue;
                }
                if let Some(&v) = self.word_coords.get(&tok) {
                    if tok.chars().count() >= 2 {
                        bigram_sum = add3(bigram_sum, v);
                    } else {
                        char_sum = add3(char_sum, v);
                    }
                }
            }
        }
        if norm3(bigram_sum) > 1e-10 {
            unit3(bigram_sum)
        } else {
            unit3(char_sum)
        }
    }

    /// Check whether two words ever co-occurred in the same hippocampal room.
    pub(crate) fn cooccur_in_room(&self, a: &str, b: &str) -> bool {
        match (self.word_rooms.get(a), self.word_rooms.get(b)) {
            (Some(ra), Some(rb)) => !ra.is_disjoint(rb),
            _ => false,
        }
    }

    /// Retrieve Top-K AnchorChunks for `anchor` ranked by ReLU^2 resonance with `target_coord`.
    pub(crate) fn recall_anchor_chunks(
        &self,
        anchor: &str,
        target_coord: Point,
        k: usize,
    ) -> Vec<UsedChunk> {
        let Some(list) = self.anchor_chunks.get(anchor) else {
            return Vec::new();
        };
        let t = unit3(target_coord);
        let mut scored: Vec<UsedChunk> = list
            .iter()
            .map(|c| {
                let res = if norm3(t) > 1e-10 {
                    relu2(dot3(c.coord, t))
                } else {
                    0.0
                };
                UsedChunk {
                    anchor: c.anchor.clone(),
                    text: c.text.clone(),
                    witness_room: c.witness_room,
                    resonance: res,
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.resonance
                .total_cmp(&a.resonance)
                .then(a.witness_room.cmp(&b.witness_room))
        });
        scored.truncate(k);
        scored
    }
}

/// Component 2: Zero-Softmax ReLU^2 differentiable 4D chunk scoring head.
#[derive(Clone, Debug)]
pub(crate) struct ChunkScoreHead {
    pub weights: [f64; 4],
}

impl ChunkScoreHead {
    const MARGIN: f64 = 1.0;
    const L2: f64 = 1e-3;

    pub(crate) fn score(&self, f: [f64; 4]) -> f64 {
        self.weights
            .iter()
            .zip(f)
            .map(|(w, x)| w * x)
            .sum()
    }

    /// Pairwise squared-hinge (ReLU^2) loss and exact analytical gradient (zero Softmax).
    fn pair_loss_grad(w: [f64; 4], f_pos: [f64; 4], f_neg: [f64; 4]) -> (f64, [f64; 4]) {
        let diff: [f64; 4] = std::array::from_fn(|i| f_pos[i] - f_neg[i]);
        let margin_val: f64 = w.iter().zip(diff).map(|(wi, di)| wi * di).sum();
        let miss = (Self::MARGIN - margin_val).max(0.0);
        let reg: f64 = 0.5 * Self::L2 * w.iter().map(|wi| wi * wi).sum::<f64>();
        let loss = 0.5 * miss * miss + reg;
        let grad = std::array::from_fn(|i| -miss * diff[i] + Self::L2 * w[i]);
        (loss, grad)
    }

    /// Train on strictly domain-agnostic synthetic geometric/habit contrast pairs (0 exam overlap).
    pub(crate) fn train() -> Self {
        let contrasts: [([f64; 4], [f64; 4]); 8] = [
            ([0.92, 1.00, 1.00, 0.85], [0.05, 1.00, 1.00, 0.85]),
            ([0.80, 1.00, 1.00, 0.60], [0.80, 0.15, 1.00, 0.60]),
            ([0.75, 0.90, 1.00, 0.50], [0.75, 0.90, 0.10, 0.50]),
            ([0.70, 0.90, 0.95, 0.90], [0.70, 0.90, 0.95, 0.10]),
            ([0.95, 0.95, 0.95, 0.70], [0.20, 0.30, 0.40, 0.90]),
            ([0.65, 1.00, 1.00, 0.45], [0.65, 0.40, 0.50, 0.80]),
            ([0.85, 0.85, 1.00, 0.55], [0.10, 0.85, 0.30, 0.55]),
            ([0.60, 0.95, 0.95, 0.75], [0.00, 0.20, 0.20, 0.20]),
        ];
        let mut w = [0.25, 0.25, 0.25, 0.25];
        for step in 0..240 {
            let lr = 0.12 / (1.0 + 0.01 * step as f64);
            let mut g_sum = [0.0; 4];
            for &(pos, neg) in &contrasts {
                let (_, g) = Self::pair_loss_grad(w, pos, neg);
                for i in 0..4 {
                    g_sum[i] += g[i] / contrasts.len() as f64;
                }
            }
            for i in 0..4 {
                w[i] -= lr * g_sum[i];
            }
        }
        Self { weights: w }
    }
}

/// Central finite-difference verification (`h = 1e-6`, required `< 1e-7`).
pub(crate) fn gradient_error() -> f64 {
    let h = 1e-6;
    let cases = [
        (
            [0.31, 0.47, 0.19, 0.28],
            [0.88, 0.95, 0.90, 0.72],
            [0.14, 0.25, 0.30, 0.40],
        ),
        (
            [0.82, 0.61, 0.73, 0.44],
            [0.65, 0.70, 0.55, 0.50],
            [0.50, 0.45, 0.40, 0.35],
        ),
        (
            [1.60, 1.20, 1.40, 0.90],
            [0.98, 1.00, 1.00, 0.95],
            [0.05, 0.10, 0.10, 0.10],
        ),
    ];
    let mut worst = 0.0_f64;
    for (w, pos, neg) in cases {
        let (_, g) = ChunkScoreHead::pair_loss_grad(w, pos, neg);
        for i in 0..4 {
            let mut wp = w;
            let mut wm = w;
            wp[i] += h;
            wm[i] -= h;
            let num = (ChunkScoreHead::pair_loss_grad(wp, pos, neg).0
                - ChunkScoreHead::pair_loss_grad(wm, pos, neg).0)
                / (2.0 * h);
            let err = (num - g[i]).abs();
            worst = worst.max(if err.is_finite() { err } else { f64::INFINITY });
        }
    }
    worst
}

#[derive(Clone, Debug)]
pub(crate) struct StepBinding<'a> {
    pub actor: &'a str,
    pub verb: &'a str,
    pub patient: &'a str,
    pub target_coord: Point,
    pub cross_domain_delta: f64,
    pub grounded: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct UsedFrame {
    pub verb: String,
    pub order: SlotOrder,
    pub pattern: String,
    pub mode: AssemblyMode,
    pub witness_room: usize,
    pub left_witness_room: Option<usize>,
    pub right_witness_room: Option<usize>,
    pub witness_text: String,
    pub support: usize,
    pub borrowed: bool,
    pub score: f64,
    pub frame: VerbHabitFrame,
}

#[derive(Clone, Debug)]
pub(crate) struct UsedChunk {
    pub anchor: String,
    pub text: String,
    pub witness_room: usize,
    pub resonance: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct AssembledUtterance {
    pub text: String,
    pub frames: Vec<UsedFrame>,
    pub chunks: Vec<UsedChunk>,
    pub witness_rooms: Vec<usize>,
    pub resonance_score: f64,
    pub closed_loop_ok: bool,
}

/// Stitch a mined functional glue piece after a content slot, trimming any duplicated seam chars.
fn append_glue_dedup(buf: &mut String, glue: &str) -> usize {
    if glue.is_empty() {
        return 0;
    }
    let left_chars: Vec<char> = buf.chars().collect();
    let right_chars: Vec<char> = glue.chars().collect();
    let max_k = left_chars.len().min(right_chars.len()).min(MAX_GLUE_CHARS);
    let mut overlap = 0usize;
    for k in (1..=max_k).rev() {
        if left_chars[left_chars.len() - k..] == right_chars[..k] {
            overlap = k;
            break;
        }
    }
    for &ch in &right_chars[overlap..] {
        buf.push(ch);
    }
    overlap
}

/// Render `(actor, verb, patient)` strictly through a mined `VerbHabitFrame` (zero hardcoded strings).
fn render_with_frame(
    frame: &VerbHabitFrame,
    actor: &str,
    verb: &str,
    patient: &str,
) -> (String, usize) {
    let [s0, s1, s2] = match frame.order {
        SlotOrder::Avb => [actor, verb, patient],
        SlotOrder::Abv => [actor, patient, verb],
        SlotOrder::Bva => [patient, actor, verb],
    };
    let mut out = String::new();
    let mut seam_overlaps = 0usize;
    out.push_str(&frame.prefix);
    out.push_str(s0);
    seam_overlaps += append_glue_dedup(&mut out, &frame.mid);
    out.push_str(s1);
    seam_overlaps += append_glue_dedup(&mut out, &frame.inner);
    out.push_str(s2);
    seam_overlaps += append_glue_dedup(&mut out, &frame.suffix);
    (out, seam_overlaps)
}

fn has_stutter_or_placeholder(text: &str, verb: &str) -> bool {
    if text.is_empty()
        || text
            .chars()
            .any(|c| matches!(c, '{' | '}' | '[' | ']' | '<' | '>'))
    {
        return true;
    }
    if !verb.is_empty() && text.contains(&format!("{verb}{verb}")) {
        return true;
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.windows(3).any(|w| w[0] == w[1] && w[1] == w[2]) {
        return true;
    }
    for len in 2..=4 {
        if chars.len() >= len * 2 {
            for i in 0..=chars.len() - len * 2 {
                if chars[i..i + len] == chars[i + len..i + len * 2] {
                    return true;
                }
            }
        }
    }
    if chars.len() >= 2 && chars[chars.len() - 1] == chars[chars.len() - 2] {
        return true;
    }
    false
}

/// Component 4: Closed-loop readback verification for a single assembled clause.
pub(crate) fn verify_closed_loop(
    text: &str,
    frame: &VerbHabitFrame,
    step: &StepBinding<'_>,
    bank: &HippocampalHabitBank,
    organ1_target: Point,
) -> Option<f64> {
    if has_stutter_or_placeholder(text, step.verb) {
        return None;
    }
    let segments: Vec<&str> = match frame.order {
        SlotOrder::Avb => {
            let a = text.find(step.actor)?;
            let a_end = a + step.actor.len();
            let rest = &text[a_end..];
            let v_rel = rest.find(step.verb)?;
            let v_start = a_end + v_rel;
            let v_end = v_start + step.verb.len();
            let after_v = &text[v_end..];
            let b_rel = after_v.find(step.patient)?;
            let b_start = v_end + b_rel;
            let b_end = b_start + step.patient.len();
            vec![
                &text[..a],
                step.actor,
                &text[a_end..v_start],
                step.verb,
                &text[v_end..b_start],
                step.patient,
                &text[b_end..],
            ]
        }
        SlotOrder::Abv => {
            if frame.mid.is_empty() {
                return None;
            }
            let a = text.find(step.actor)?;
            let a_end = a + step.actor.len();
            let rest = &text[a_end..];
            let m_rel = rest.find(&frame.mid)?;
            let m_end = a_end + m_rel + frame.mid.len();
            let after_m = &text[m_end..];
            let b_rel = after_m.find(step.patient)?;
            let b_start = m_end + b_rel;
            let b_end = b_start + step.patient.len();
            let after_b = &text[b_end..];
            let v_rel = after_b.find(step.verb)?;
            let v_start = b_end + v_rel;
            let v_end = v_start + step.verb.len();
            vec![
                &text[..a],
                step.actor,
                &text[a_end..b_start],
                step.patient,
                &text[b_end..v_start],
                step.verb,
                &text[v_end..],
            ]
        }
        SlotOrder::Bva => {
            if frame.mid.is_empty() || frame.support == 0 {
                return None;
            }
            let b = text.find(step.patient)?;
            let b_end = b + step.patient.len();
            let rest = &text[b_end..];
            let m_rel = rest.find(&frame.mid)?;
            let m_end = b_end + m_rel + frame.mid.len();
            let after_m = &text[m_end..];
            let a_rel = after_m.find(step.actor)?;
            let a_start = m_end + a_rel;
            let a_end = a_start + step.actor.len();
            let after_a = &text[a_end..];
            let v_rel = after_a.find(step.verb)?;
            let v_start = a_end + v_rel;
            let v_end = v_start + step.verb.len();
            vec![
                &text[..b],
                step.patient,
                &text[b_end..a_start],
                step.actor,
                &text[a_end..v_start],
                step.verb,
                &text[v_end..],
            ]
        }
    };

    let u_target = unit3(organ1_target);
    let u_proj = bank.project_segments(&segments);
    if norm3(u_target) <= 1e-10 || norm3(u_proj) <= 1e-10 {
        return None;
    }
    let attention = relu2(dot3(u_proj, u_target));
    (attention >= CLOSED_LOOP_MIN).then_some(attention)
}

#[derive(Clone)]
struct CandidateFrame {
    frame: VerbHabitFrame,
    mode: AssemblyMode,
    geom_res: f64,
    exact_verb: bool,
    left_witness_room: Option<usize>,
    right_witness_room: Option<usize>,
}

/// Component 3: Habit-chunk assembler supporting 3-tier assembly and multi-step compression.
pub(crate) struct HabitChunkAssembler<'a> {
    pub bank: &'a HippocampalHabitBank,
    pub head: ChunkScoreHead,
}

impl<'a> HabitChunkAssembler<'a> {
    pub(crate) fn new(bank: &'a HippocampalHabitBank) -> Self {
        Self {
            bank,
            head: ChunkScoreHead::train(),
        }
    }

    fn organ1_binding_target(&self, step: &StepBinding<'_>) -> Point {
        let mut sum = [0.0; 3];
        for w in [step.actor, step.verb, step.patient] {
            if let Some(v) = self.bank.word_coord(w) {
                sum = add3(sum, v);
            }
        }
        if norm3(sum) > 1e-10 {
            return unit3(sum);
        }
        if step.grounded {
            for w in [step.actor, step.verb, step.patient] {
                let p = self.bank.project_segments(&[w]);
                if norm3(p) > 1e-10 {
                    sum = add3(sum, p);
                }
            }
            if norm3(sum) > 1e-10 {
                return unit3(sum);
            }
            if norm3(step.target_coord) > 1e-10 {
                return unit3(step.target_coord);
            }
        }
        [0.0; 3]
    }

    fn query_verb_coord(&self, step: &StepBinding<'_>, organ1_target: Point) -> Point {
        if let Some(v) = self.bank.word_coord(step.verb) {
            return v;
        }
        if step.grounded {
            if let Some(head_ch) = step.verb.chars().next() {
                let head_str = head_ch.to_string();
                if self.bank.verb_frames.contains_key(&head_str)
                    || self.bank.right_halves.contains_key(&head_str)
                {
                    if let Some(v) = self.bank.word_coord(&head_str) {
                        return v;
                    }
                }
            }
            if norm3(organ1_target) > 1e-10 {
                return organ1_target;
            }
        }
        [0.0; 3]
    }

    /// Tier 2 (HIPPO-GEN-02): Stitch LeftHalfChunk (or AnchorChunk) + RightHalfChunk along verb seam.
    fn stitch_half_chunks(
        &self,
        step: &StepBinding<'_>,
        organ1_target: Point,
        v_coord: Point,
    ) -> Vec<CandidateFrame> {
        let head_str: Option<String> = if step.verb.chars().count() >= 2 {
            step.verb.chars().next().map(|c| c.to_string())
        } else {
            None
        };

        // Select best LeftHalfChunk witness (exact verb -> head verb -> actor anchor chunk).
        let pick_left = |verb_key: &str| -> Option<&LeftHalfChunk> {
            let list = self.bank.left_halves.get(verb_key)?;
            list.iter()
                .max_by(|a, b| {
                    let a_exact = usize::from(a.actor_sample == step.actor);
                    let b_exact = usize::from(b.actor_sample == step.actor);
                    a_exact
                        .cmp(&b_exact)
                        .then(a.pre_glue.is_empty().cmp(&b.pre_glue.is_empty()))
                        .then(
                            relu2(dot3(a.coord, organ1_target))
                                .total_cmp(&relu2(dot3(b.coord, organ1_target))),
                        )
                        .then(a.support.cmp(&b.support))
                        .then(b.witness_room.cmp(&a.witness_room))
                })
        };
        let left_half = pick_left(step.verb)
            .or_else(|| head_str.as_deref().and_then(pick_left));
        let actor_anchor = self
            .bank
            .anchor_chunks
            .get(step.actor)
            .and_then(|l| l.first());

        let mut right_pool: Vec<(&RightHalfChunk, bool)> = Vec::new();
        // Tier 2a: Exact verb 2-slot RightHalfChunks (highest priority).
        if let Some(exact_rhs) = self.bank.right_halves.get(step.verb) {
            for rh in exact_rhs.iter().take(TOP_K_CANDIDATES) {
                right_pool.push((rh, true));
            }
        }
        // Tier 2b: Same-head verb 2-slot RightHalfChunks (ONLY when grounded & no active exact right half).
        let has_active_exact = right_pool
            .iter()
            .any(|(rh, _)| matches!(rh.order, RightOrder::Bv | RightOrder::Vb));
        if step.grounded && !has_active_exact {
            if let Some(ref hs) = head_str {
                if let Some(head_rhs) = self.bank.right_halves.get(hs) {
                    for rh in head_rhs
                        .iter()
                        .filter(|rh| rh.support >= 2)
                        .take(TOP_K_CANDIDATES)
                    {
                        right_pool.push((rh, false));
                    }
                }
            }
        }

        let mut out = Vec::new();
        for (rh, exact_verb) in right_pool {
            let (order, mid, inner, suffix) = match rh.order {
                RightOrder::Vb => {
                    let pre = left_half
                        .map(|l| l.pre_glue.clone())
                        .unwrap_or_default();
                    (SlotOrder::Avb, pre, rh.inner.clone(), rh.suffix.clone())
                }
                RightOrder::Bv => {
                    if rh.mid.is_empty() {
                        continue;
                    }
                    (SlotOrder::Abv, rh.mid.clone(), String::new(), rh.suffix.clone())
                }
                RightOrder::PassiveAv => {
                    if rh.mid.is_empty() {
                        continue;
                    }
                    (SlotOrder::Bva, rh.mid.clone(), String::new(), rh.suffix.clone())
                }
            };
            let left_room = left_half
                .map(|l| l.witness_room)
                .or_else(|| actor_anchor.map(|c| c.witness_room));
            let left_text = left_half
                .map(|l| l.witness_text.as_str())
                .or_else(|| actor_anchor.map(|c| c.text.as_str()));
            let combined_coord = match left_half {
                Some(l) => unit3(add3(l.coord, rh.coord)),
                None => rh.coord,
            };
            let witness_text = match left_text {
                Some(lt) if lt != rh.witness_text => format!("{lt} + {}", rh.witness_text),
                _ => rh.witness_text.clone(),
            };
            let base_res = if norm3(v_coord) > 1e-10 {
                relu2(dot3(combined_coord, v_coord))
                    .max(relu2(dot3(combined_coord, organ1_target)))
            } else {
                relu2(dot3(combined_coord, organ1_target))
            };
            let geom_res = if exact_verb {
                base_res.max(0.55)
            } else {
                base_res.max(0.45)
            };
            let combined_support = rh.support
                + left_half.map_or(0, |l| {
                    let exact_bonus = usize::from(l.verb == step.verb);
                    l.support.min(4) + exact_bonus
                });
            out.push(CandidateFrame {
                frame: VerbHabitFrame {
                    verb: rh.verb.clone(),
                    order,
                    prefix: String::new(),
                    mid,
                    inner,
                    suffix,
                    coord: combined_coord,
                    support: combined_support,
                    sources: rh.sources,
                    witness_room: rh.witness_room,
                    witness_text,
                },
                mode: AssemblyMode::HalfStitch,
                geom_res,
                exact_verb,
                left_witness_room: left_room,
                right_witness_room: Some(rh.witness_room),
            });
        }
        out
    }

    fn candidate_frames(&self, step: &StepBinding<'_>, organ1_target: Point) -> Vec<CandidateFrame> {
        let v_coord = self.query_verb_coord(step, organ1_target);

        // Tier 1: Direct witnessed 3-slot frames for this exact verb.
        if let Some(direct) = self.bank.verb_frames.get(step.verb) {
            let mut out = Vec::new();
            for f in direct.iter().take(TOP_K_CANDIDATES) {
                let res = if norm3(v_coord) > 1e-10 {
                    relu2(dot3(f.coord, v_coord)).max(relu2(dot3(f.coord, organ1_target)))
                } else {
                    relu2(dot3(f.coord, organ1_target))
                };
                out.push(CandidateFrame {
                    frame: f.clone(),
                    mode: AssemblyMode::DirectFrame,
                    geom_res: res.max(0.55),
                    exact_verb: true,
                    left_witness_room: Some(f.witness_room),
                    right_witness_room: Some(f.witness_room),
                });
            }
            if !out.is_empty() {
                return out;
            }
        }

        // Tier 2 (HIPPO-GEN-02): Exact / same-head 2-slot Left+Right Half-Chunk Seam Stitch.
        let stitched = self.stitch_half_chunks(step, organ1_target, v_coord);
        if !stitched.is_empty() {
            return stitched;
        }

        // Tier 3 (fallback): Cold-start 3D geometric peer borrowing (ONLY for grounded bindings).
        let mut out = Vec::new();
        if !step.grounded || norm3(v_coord) <= 1e-10 {
            return out;
        }
        let target_len = step.verb.chars().count();
        let head_char = step.verb.chars().next();
        let mut peers: Vec<(&VerbHabitFrame, f64, bool)> = Vec::new();
        for frames in self.bank.verb_frames.values() {
            for f in frames {
                if f.support < 2 {
                    continue;
                }
                let res = relu2(dot3(f.coord, v_coord));
                if res < PEER_RESONANCE_MIN {
                    continue;
                }
                let same_len = f.verb.chars().count() == target_len;
                let same_head = head_char.is_some() && f.verb.chars().next() == head_char;
                let bonus = if same_head && same_len {
                    0.25
                } else if same_len {
                    0.15
                } else if same_head {
                    0.10
                } else {
                    0.0
                };
                peers.push((f, (res + bonus).min(1.0), same_len || same_head));
            }
        }
        if peers.iter().any(|p| p.2) {
            peers.retain(|p| p.2);
        }
        peers.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then(b.0.support.cmp(&a.0.support))
                .then(a.0.witness_room.cmp(&b.0.witness_room))
        });
        peers.truncate(TOP_K_CANDIDATES);
        for (f, res, _) in peers {
            out.push(CandidateFrame {
                frame: f.clone(),
                mode: AssemblyMode::Borrowed3d,
                geom_res: res,
                exact_verb: false,
                left_witness_room: None,
                right_witness_room: Some(f.witness_room),
            });
        }
        out
    }

    /// Single-step hippocampal habit-chunk surface assembly.
    pub(crate) fn assemble_single(&self, step: &StepBinding<'_>) -> Option<AssembledUtterance> {
        // Guard 1: Cross-domain barrier (delta >= 0.55 or non-finite strictly blocked)
        if !step.cross_domain_delta.is_finite() || step.cross_domain_delta >= 0.55 {
            return None;
        }
        if step.actor.is_empty()
            || step.verb.is_empty()
            || step.patient.is_empty()
            || step.actor == step.patient
            || ![step.actor, step.verb, step.patient]
                .iter()
                .all(|w| w.chars().all(is_cjk))
        {
            return None;
        }

        // Guard 2: Unwitnessed / alien / absurd abstention when not grounded by RelationRegister
        if !step.grounded {
            if !self.bank.is_attested_word(step.actor)
                || !self.bank.is_attested_word(step.verb)
                || !self.bank.is_attested_word(step.patient)
            {
                return None;
            }
            if !(self.bank.cooccur_in_room(step.actor, step.verb)
                && self.bank.cooccur_in_room(step.verb, step.patient))
            {
                return None;
            }
        }

        let organ1_target = self.organ1_binding_target(step);
        if norm3(organ1_target) <= 1e-10 {
            return None;
        }

        let candidates = self.candidate_frames(step, organ1_target);
        if candidates.is_empty() {
            return None;
        }

        let mut chunks = Vec::new();
        let mut actor_chunk_left = false;
        let mut patient_chunk_right = false;
        for (role_idx, anchor) in [(0usize, step.actor), (1, step.verb), (2, step.patient)] {
            if let Some(list) = self.bank.anchor_chunks.get(anchor) {
                for c in list.iter().take(4) {
                    if role_idx == 0
                        && (c.anchor_pos == ChunkPos::Left || c.left_token == step.actor)
                    {
                        actor_chunk_left = true;
                    }
                    if role_idx == 2
                        && (c.anchor_pos == ChunkPos::Right || c.right_token == step.patient)
                    {
                        patient_chunk_right = true;
                    }
                }
            }
            chunks.extend(self.bank.recall_anchor_chunks(anchor, organ1_target, 2));
        }

        // Score every candidate via zero-Softmax 4D ChunkScoreHead.
        let mut ranked: Vec<(f64, String, CandidateFrame)> = Vec::new();
        for cand in candidates {
            let (text, seam_overlaps) =
                render_with_frame(&cand.frame, step.actor, step.verb, step.patient);
            let f0 = cand.geom_res.clamp(0.0, 1.0);
            let base_f1 = match (cand.mode, cand.exact_verb, cand.frame.order) {
                (AssemblyMode::DirectFrame, _, SlotOrder::Avb | SlotOrder::Abv) => 0.96,
                (AssemblyMode::DirectFrame, _, SlotOrder::Bva) => 0.84,
                (AssemblyMode::HalfStitch, true, SlotOrder::Abv | SlotOrder::Avb) => 0.92,
                (AssemblyMode::HalfStitch, false, SlotOrder::Abv | SlotOrder::Avb) => 0.86,
                (AssemblyMode::HalfStitch, _, SlotOrder::Bva) => 0.74,
                (AssemblyMode::Borrowed3d, _, SlotOrder::Avb | SlotOrder::Abv) => 0.68,
                (AssemblyMode::Borrowed3d, _, SlotOrder::Bva) => 0.56,
            };
            let pos_bonus = match cand.frame.order {
                SlotOrder::Avb | SlotOrder::Abv => {
                    0.02 * f64::from(actor_chunk_left) + 0.02 * f64::from(patient_chunk_right)
                }
                SlotOrder::Bva => 0.02 * f64::from(patient_chunk_right),
            };
            let f1 = (base_f1 + pos_bonus).min(1.0);
            let f2 = if has_stutter_or_placeholder(&text, step.verb) {
                0.0
            } else {
                (1.0 - 0.25 * seam_overlaps as f64).max(0.2)
            };
            let f3 = ((1.0 + cand.frame.support as f64).ln() / (1.0 + 64.0_f64).ln()).min(1.0);
            let score = self.head.score([f0, f1, f2, f3]);
            ranked.push((score, text, cand));
        }

        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then(b.2.exact_verb.cmp(&a.2.exact_verb))
                .then(b.2.frame.support.cmp(&a.2.frame.support))
                .then(a.2.frame.witness_room.cmp(&b.2.frame.witness_room))
                .then(a.1.cmp(&b.1))
        });

        for (score, text, cand) in ranked {
            let Some(loop_attn) =
                verify_closed_loop(&text, &cand.frame, step, self.bank, organ1_target)
            else {
                continue;
            };
            let mut witness_rooms = Vec::new();
            if let Some(lr) = cand.left_witness_room {
                witness_rooms.push(lr);
            }
            if !witness_rooms.contains(&cand.frame.witness_room) {
                witness_rooms.push(cand.frame.witness_room);
            }
            for ch in &chunks {
                if !witness_rooms.contains(&ch.witness_room) {
                    witness_rooms.push(ch.witness_room);
                }
            }
            let borrowed = cand.mode == AssemblyMode::Borrowed3d;
            return Some(AssembledUtterance {
                text,
                frames: vec![UsedFrame {
                    verb: cand.frame.verb.clone(),
                    order: cand.frame.order,
                    pattern: cand.frame.pattern_tag(),
                    mode: cand.mode,
                    witness_room: cand.frame.witness_room,
                    left_witness_room: cand.left_witness_room,
                    right_witness_room: cand.right_witness_room,
                    witness_text: cand.frame.witness_text.clone(),
                    support: cand.frame.support,
                    borrowed,
                    score,
                    frame: cand.frame,
                }],
                chunks,
                witness_rooms,
                resonance_score: loop_attn,
                closed_loop_ok: true,
            });
        }
        None
    }

    /// Multi-step closed-loop thought-chain surface assembly with:
    /// - Cross-step same-patient discourse compression (HIPPO-GEN-02)
    /// - Shared-subject elision & hippocampus-mined natural clause connectors
    /// - Full closed-loop verification on compressed clauses and full chain.
    pub(crate) fn assemble_chain(
        &self,
        steps: &[StepBinding<'_>],
        root_coord: Point,
    ) -> Option<AssembledUtterance> {
        if steps.is_empty() {
            return None;
        }
        let mut assembled_steps = Vec::with_capacity(steps.len());
        let mut root_organ1 = [0.0; 3];
        for step in steps {
            let u = self.assemble_single(step)?;
            let t = self.organ1_binding_target(step);
            if norm3(t) > 1e-10 {
                root_organ1 = add3(root_organ1, t);
            }
            assembled_steps.push((step, u));
        }
        let chain_target = if norm3(root_organ1) > 1e-10 {
            unit3(root_organ1)
        } else {
            unit3(root_coord)
        };

        let same_conn = self
            .bank
            .same_subject_connectors
            .iter()
            .find(|c| c.interior && c.support >= 1)
            .or_else(|| self.bank.shift_subject_connectors.first());
        let shift_conn = self
            .bank
            .shift_subject_connectors
            .iter()
            .find(|c| c.interior && c.support >= 1)
            .or_else(|| self.bank.shift_subject_connectors.first());
        let verb_coord_conn = self
            .bank
            .verb_coord_connectors
            .iter()
            .find(|c| c.support >= 1)
            .or(same_conn);

        // Group same-(actor, patient) steps across the chain (preserving first-seen order)
        // so redundant patient repetitions like "热风/晒干/露珠" + "热风/吹干/露珠" compress cleanly.
        let mut groups: Vec<Vec<(&StepBinding<'_>, AssembledUtterance)>> = Vec::new();
        for (step, u) in assembled_steps {
            if let Some(grp) = groups
                .iter_mut()
                .find(|g| g[0].0.actor == step.actor && g[0].0.patient == step.patient)
            {
                if !grp.iter().any(|(s, _)| s.verb == step.verb) {
                    grp.push((step, u));
                }
            } else {
                groups.push(vec![(step, u)]);
            }
        }

        let mut text = String::new();
        let mut all_frames = Vec::new();
        let mut all_chunks = Vec::new();
        let mut witness_rooms = Vec::new();
        let mut prev_surface_subject: Option<&str> = None;
        let mut seen_clauses = BTreeSet::new();

        for grp in groups {
            let (clause_text, surface_subject, grp_frames, grp_chunks, grp_witnesses) =
                if grp.len() == 1 {
                    let (step, u) = grp.into_iter().next()?;
                    let frame = u.frames.first()?;
                    let subj = match frame.order {
                        SlotOrder::Avb | SlotOrder::Abv => step.actor,
                        SlotOrder::Bva => step.patient,
                    };
                    (u.text, subj, u.frames, u.chunks, u.witness_rooms)
                } else {
                    // Compress multiple verbs sharing the exact same (actor, patient).
                    let sep_conn = verb_coord_conn?;
                    let primary_idx = grp
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| {
                            a.1.resonance_score
                                .total_cmp(&b.1.resonance_score)
                                .then(a.1.frames[0].support.cmp(&b.1.frames[0].support))
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let primary_frame = grp[primary_idx].1.frames[0].frame.clone();
                    let actor = grp[0].0.actor;
                    let patient = grp[0].0.patient;
                    let verbs: Vec<&str> = grp.iter().map(|(s, _)| s.verb).collect();
                    let merged_verb = verbs.join(&sep_conn.text);
                    let (compressed_text, _) =
                        render_with_frame(&primary_frame, actor, &merged_verb, patient);

                    // Verify role-direction fidelity & closed-loop resonance on compressed clause!
                    let compressed_step = StepBinding {
                        actor,
                        verb: &merged_verb,
                        patient,
                        target_coord: grp[primary_idx].0.target_coord,
                        cross_domain_delta: 0.0,
                        grounded: true,
                    };
                    let mut grp_target = [0.0; 3];
                    for (s, _) in &grp {
                        let t = self.organ1_binding_target(s);
                        if norm3(t) > 1e-10 {
                            grp_target = add3(grp_target, t);
                        }
                    }
                    let grp_target = unit3(grp_target);
                    let valid_compressed = verify_closed_loop(
                        &compressed_text,
                        &primary_frame,
                        &compressed_step,
                        self.bank,
                        grp_target,
                    )
                    .is_some()
                        && compressed_text.matches(actor).count() == 1
                        && compressed_text.matches(patient).count() == 1
                        && verbs.iter().all(|v| compressed_text.contains(v));

                    let subj = match primary_frame.order {
                        SlotOrder::Avb | SlotOrder::Abv => actor,
                        SlotOrder::Bva => patient,
                    };
                    let mut g_frames = Vec::new();
                    let mut g_chunks = Vec::new();
                    let mut g_witnesses = vec![sep_conn.witness_room];
                    for (_, u) in &grp {
                        g_frames.extend(u.frames.iter().cloned());
                        g_chunks.extend(u.chunks.iter().cloned());
                        for &r in &u.witness_rooms {
                            if !g_witnesses.contains(&r) {
                                g_witnesses.push(r);
                            }
                        }
                    }
                    let final_clause = if valid_compressed {
                        compressed_text
                    } else {
                        // Safe fallback: retain highest-resonance single clause if seam fails.
                        grp[primary_idx].1.text.clone()
                    };
                    (final_clause, subj, g_frames, g_chunks, g_witnesses)
                };

            if !seen_clauses.insert(clause_text.clone()) {
                continue;
            }

            if text.is_empty() {
                text.push_str(&clause_text);
            } else if prev_surface_subject == Some(surface_subject)
                && clause_text.starts_with(surface_subject)
                && same_conn.is_some_and(|c| c.interior)
            {
                let conn = same_conn.unwrap();
                let tail = &clause_text[surface_subject.len()..];
                if !tail.is_empty() {
                    text.push_str(&conn.text);
                    text.push_str(tail);
                    if !witness_rooms.contains(&conn.witness_room) {
                        witness_rooms.push(conn.witness_room);
                    }
                } else {
                    continue;
                }
            } else {
                let conn = shift_conn?;
                text.push_str(&conn.text);
                text.push_str(&clause_text);
                if !witness_rooms.contains(&conn.witness_room) {
                    witness_rooms.push(conn.witness_room);
                }
            }

            prev_surface_subject = Some(surface_subject);
            for r in grp_witnesses {
                if !witness_rooms.contains(&r) {
                    witness_rooms.push(r);
                }
            }
            all_frames.extend(grp_frames);
            all_chunks.extend(grp_chunks);
        }

        if text.is_empty() || all_frames.is_empty() {
            return None;
        }
        if text
            .chars()
            .any(|c| matches!(c, '{' | '}' | '[' | ']' | '<' | '>'))
        {
            return None;
        }

        let chain_segs: Vec<&str> = text
            .split(['，', '；', '。', '！', '、', ',', ';'])
            .filter(|s| !s.is_empty())
            .collect();
        let u_chain = self.bank.project_segments(&chain_segs);
        if norm3(chain_target) <= 1e-10 || norm3(u_chain) <= 1e-10 {
            return None;
        }
        let root_attn = relu2(dot3(u_chain, chain_target));
        if root_attn < CLOSED_LOOP_MIN {
            return None;
        }

        Some(AssembledUtterance {
            text,
            frames: all_frames,
            chunks: all_chunks,
            witness_rooms,
            resonance_score: root_attn,
            closed_loop_ok: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::school_grade4::audit::MemoryPrefix;

    #[test]
    fn gradient_matches_finite_difference() {
        let err = gradient_error();
        assert!(
            err.is_finite() && err < 1e-7,
            "chunk score head finite-difference error too large: {err:.3e}"
        );
        let head = ChunkScoreHead::train();
        assert!(
            head.weights.iter().all(|&w| w > 0.0),
            "trained weights should all be positive: {:?}",
            head.weights
        );
    }

    #[test]
    fn natural_chunk_assembly_not_hardcoded_ba_template() {
        let mut memory = TextbookMemoryOrgan1::new(0x51a0);
        for line in [
            "货船载着木箱。",
            "木船载着青菜。",
            "热风把露珠晒干了。",
            "烈日把衣物晒干了。",
        ] {
            memory.store_lesson_line(line);
        }
        let snapshot = MemoryPrefix::capture(&memory);
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        assert!(
            snapshot.verify(&memory).is_ok(),
            "read-only habit mining must not modify Organ 1 bits"
        );
        let assembler = HabitChunkAssembler::new(&bank);

        let boat = assembler
            .assemble_single(&StepBinding {
                actor: "小舟",
                verb: "载着",
                patient: "渔网",
                target_coord: bank.word_coord("载着").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            })
            .expect("小舟/载着/渔网 should assemble naturally");
        assert_eq!(boat.text, "小舟载着渔网");
        assert_ne!(boat.text, "小舟把渔网载着了");
        assert!(boat.closed_loop_ok);
        assert!(boat.witness_rooms.iter().all(|&r| r < memory.rooms.len()));

        let sun = assembler
            .assemble_single(&StepBinding {
                actor: "太阳",
                verb: "晒干",
                patient: "湿布",
                target_coord: bank.word_coord("晒干").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            })
            .expect("太阳/晒干/湿布 should assemble from attested corpus frame");
        assert!(
            sun.text == "太阳把湿布晒干了" || sun.text == "太阳晒干了湿布",
            "unexpected natural assembly: {}",
            sun.text
        );
        assert!(sun.closed_loop_ok);
        assert!(
            !sun.witness_rooms.is_empty()
                && sun.witness_rooms.iter().all(|&r| r < memory.rooms.len())
        );
    }

    #[test]
    fn half_chunk_seam_stitch_without_3d_borrowing() {
        // Deliberately provide ONLY 2-slot half-chunks for "晒干" (NO full 3-slot A+晒干+B sentence!).
        let mut memory = TextbookMemoryOrgan1::new(0x51a4);
        for line in [
            "把衣物晒干了。",
            "把床单晒干了。",
            "太阳晒暖了院子。",
            "货船载着木箱。",
            "木船载着青菜。",
        ] {
            memory.store_lesson_line(line);
        }
        let snapshot = MemoryPrefix::capture(&memory);
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        assert!(snapshot.verify(&memory).is_ok());
        assert!(
            !bank.verb_frames.contains_key("晒干"),
            "test corpus must NOT contain a full 3-slot 晒干 frame"
        );
        assert!(
            bank.right_halves.contains_key("晒干"),
            "2-slot RightHalfChunk for 晒干 must be mined"
        );
        let assembler = HabitChunkAssembler::new(&bank);

        let stitched = assembler
            .assemble_single(&StepBinding {
                actor: "太阳",
                verb: "晒干",
                patient: "湿布",
                target_coord: bank.word_coord("晒干").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            })
            .expect("太阳/晒干/湿布 must stitch via 2-slot half-chunks without 3D borrowing");
        assert_eq!(stitched.text, "太阳把湿布晒干了");
        assert_eq!(stitched.frames[0].mode, AssemblyMode::HalfStitch);
        assert!(!stitched.frames[0].borrowed);
        assert!(stitched.frames[0].left_witness_room.is_some());
        assert!(stitched.frames[0].right_witness_room.is_some());
        assert!(stitched.closed_loop_ok);
        assert!(stitched
            .witness_rooms
            .iter()
            .all(|&r| r < memory.rooms.len()));

        let boat = assembler
            .assemble_single(&StepBinding {
                actor: "小舟",
                verb: "载着",
                patient: "渔网",
                target_coord: bank.word_coord("载着").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            })
            .expect("小舟/载着/渔网 should still assemble naturally");
        assert_eq!(boat.text, "小舟载着渔网");
        assert_eq!(boat.frames[0].mode, AssemblyMode::DirectFrame);
    }

    #[test]
    fn chain_same_patient_discourse_compression() {
        let mut memory = TextbookMemoryOrgan1::new(0x51a5);
        for line in [
            "热风把露珠晒干了，把树叶吹动了。",
            "热风把衣物晒干、吹干了。",
            "热风把手套烘干了，把纸张烤干了。",
            "热风把毛巾烘干了，把湿布吹干了。",
        ] {
            memory.store_lesson_line(line);
        }
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        let assembler = HabitChunkAssembler::new(&bank);

        let steps = [
            StepBinding {
                actor: "热风",
                verb: "晒干",
                patient: "露珠",
                target_coord: bank.word_coord("晒干").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            },
            StepBinding {
                actor: "热风",
                verb: "吹干",
                patient: "露珠",
                target_coord: bank.word_coord("吹干").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            },
            StepBinding {
                actor: "热风",
                verb: "烘干",
                patient: "手套",
                target_coord: bank.word_coord("烘干").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            },
        ];
        let root = bank.word_coord("晒干").unwrap();
        let chain = assembler
            .assemble_chain(&steps, root)
            .expect("same-patient chain should compress naturally");
        assert!(chain.closed_loop_ok);
        assert!(chain.resonance_score >= CLOSED_LOOP_MIN);
        assert_eq!(
            chain.text.matches("热风").count(),
            1,
            "actor 热风 must appear once: {}",
            chain.text
        );
        assert_eq!(
            chain.text.matches("露珠").count(),
            1,
            "shared patient 露珠 must not be mechanically repeated: {}",
            chain.text
        );
        assert!(
            chain.text.contains("晒干")
                && chain.text.contains("吹干")
                && chain.text.contains("烘干")
                && chain.text.contains("手套"),
            "compressed chain must preserve all steps without losing info: {}",
            chain.text
        );
        assert!(chain.witness_rooms.iter().all(|&r| r < memory.rooms.len()));
    }

    #[test]
    fn multistep_chain_chunk_stitching_and_dedup() {
        let mut memory = TextbookMemoryOrgan1::new(0x51a1);
        for line in [
            "热风把露珠晒干了，把树叶吹动了。",
            "烈日把衣物晒干了，把积雪融化了。",
            "火焰把冰块融化了，把湿布烤干了。",
            "阳光把湿布晒干了，微风把花瓣吹落了。",
        ] {
            memory.store_lesson_line(line);
        }
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        let assembler = HabitChunkAssembler::new(&bank);

        let steps = [
            StepBinding {
                actor: "太阳",
                verb: "晒干",
                patient: "湿布",
                target_coord: bank.word_coord("晒干").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            },
            StepBinding {
                actor: "太阳",
                verb: "融化",
                patient: "积雪",
                target_coord: bank.word_coord("融化").unwrap(),
                cross_domain_delta: 0.0,
                grounded: true,
            },
        ];
        let root = bank.word_coord("晒干").unwrap();
        let chain = assembler
            .assemble_chain(&steps, root)
            .expect("2-step closed chain should assemble smoothly");
        assert!(chain.closed_loop_ok);
        assert!(chain.resonance_score >= CLOSED_LOOP_MIN);
        assert_eq!(
            chain.text.matches("太阳").count(),
            1,
            "shared subject should be elided without stuttering: {}",
            chain.text
        );
        assert!(chain.text.contains("湿布") && chain.text.contains("晒干"));
        assert!(chain.text.contains("积雪") && chain.text.contains("融化"));
        assert!(chain.witness_rooms.iter().all(|&r| r < memory.rooms.len()));
    }

    #[test]
    fn cross_domain_blocking_and_alien_abstention() {
        let mut memory = TextbookMemoryOrgan1::new(0x51a2);
        for line in [
            "果园里的橘子可以剥皮吃，味道酸甜。",
            "桌上的橘子剥皮后味道酸甜。",
            "样品架上有苹果和华为的手机。",
            "火炉把毛巾烘干了。",
            "热风把手套烘干了。",
            "阵风把薄雾吹散了。",
            "大风把浓雾吹散了。",
            "雨水把衣服打湿了。",
            "水滴把围裙打湿了。",
            "台灯把书页照亮了。",
            "烛光把书页照亮了。",
        ] {
            memory.store_lesson_line(line);
        }
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        let assembler = HabitChunkAssembler::new(&bank);

        let blocked = assembler.assemble_single(&StepBinding {
            actor: "橘子",
            verb: "剥皮",
            patient: "手机",
            target_coord: [1.0, 0.0, 0.0],
            cross_domain_delta: 0.55,
            grounded: true,
        });
        assert!(blocked.is_none());
        let concrete_score: f64 = blocked.map_or(0.0, |u| u.resonance_score);
        assert_eq!(concrete_score.to_bits(), 0);

        for (a, v, b) in [
            ("琼玛", "菲索拉", "格涅鲁"),
            ("玻璃", "凝结", "月光"),
            ("火炉", "吹散", "衣服"),
            ("水滴", "烘干", "书页"),
        ] {
            let res = assembler.assemble_single(&StepBinding {
                actor: a,
                verb: v,
                patient: b,
                target_coord: [0.0; 3],
                cross_domain_delta: 0.0,
                grounded: false,
            });
            assert!(res.is_none(), "absurd/alien triple {a}/{v}/{b} must abstain");
        }
    }

    #[test]
    fn closed_loop_rejects_inverted_roles_and_stutter() {
        let mut memory = TextbookMemoryOrgan1::new(0x51a3);
        for line in ["热风把露珠晒干了。", "烈日把衣物晒干了。"] {
            memory.store_lesson_line(line);
        }
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        let frame = &bank.verb_frames["晒干"][0];
        let step = StepBinding {
            actor: "太阳",
            verb: "晒干",
            patient: "露珠",
            target_coord: bank.word_coord("晒干").unwrap(),
            cross_domain_delta: 0.0,
            grounded: true,
        };
        let target = bank.word_coord("晒干").unwrap();
        assert!(verify_closed_loop("露珠把太阳晒干了", frame, &step, &bank, target).is_none());
        assert!(verify_closed_loop("太阳把露珠晒干晒干了", frame, &step, &bank, target).is_none());
        assert!(verify_closed_loop("太阳把露珠晒干了", frame, &step, &bank, target).is_some());
    }
}
