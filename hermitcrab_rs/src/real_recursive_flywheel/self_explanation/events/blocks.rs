//! An exact substitution is evidence for a boundary, never a teacher label.
//! The frozen book contains training observations only. An opening belongs to
//! one passage and one question and cannot become evidence for another.
use super::super::{discover_pairs, spans_from};
use super::*;
use crate::domain_mining::lexicon::SelfMinedLexicon;
use crate::engine::Dynamic3x6Engine;
use crate::hippocampus::SlotGroup;
use crate::math3d::{align_so3_single, mat3x3_mul_vec3, unit3};

type Room = BTreeMap<String, Vector>;

/// Disjoint slot offset separating settled frozen Book rooms (`slot < FRONTIER_GROUND_BASE`)
/// from newly created passage-local frontier 3D rooms (`slot >= FRONTIER_GROUND_BASE`).
pub(super) const FRONTIER_GROUND_BASE: usize = 10_000;

#[derive(Clone, Debug)]
pub(super) struct RoomInfo {
    pub(super) slot: usize,
    pub(super) label: String,
    pub(super) dim: String,
    pub(super) members: Vec<String>,
}

/// Global slot-attribute room metadata for zero-hardcoding SO(3) cross-space role bridging.
#[derive(Clone, Debug)]
pub(super) struct SlotRoomMeta {
    pub(super) slot: usize,
    pub(super) label: String,
    pub(super) skeleton_key: String,
    pub(super) anchor_frame: (Option<String>, Option<String>),
    pub(super) members: BTreeSet<String>,
    pub(super) vectors: BTreeMap<String, Vector>,
}

/// One dynamically discovered SO(3) role bridge projecting an entity from a global slot
/// room into a passage-local slot room (or vice versa) via shared anchor frames or members.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(super) struct RoleBridge {
    pub(super) src_slot: usize,
    pub(super) dst_slot: usize,
    pub(super) src_label: String,
    pub(super) dst_label: String,
    pub(super) anchor: String,
    pub(super) rotation: [[f64; 3]; 3],
    pub(super) transferred: Vec<(String, Vector)>,
}

fn anchor_side_matches(a: Option<&str>, b: Option<&str>, is_left: bool) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            if x == y {
                return true;
            }
            if is_left {
                x.chars().last() == y.chars().last()
            } else {
                x.chars().next() == y.chars().next()
            }
        }
        _ => false,
    }
}

fn anchor_frames_match(
    a: &(Option<String>, Option<String>),
    b: &(Option<String>, Option<String>),
) -> bool {
    let has_anchor = a.0.is_some() || a.1.is_some();
    has_anchor
        && anchor_side_matches(a.0.as_deref(), b.0.as_deref(), true)
        && anchor_side_matches(a.1.as_deref(), b.1.as_deref(), false)
}

fn clause_words(lex: &SelfMinedLexicon, s: &str) -> Vec<Vec<String>> {
    let toks = SlimHippocampus::segment_with(lex, s);
    let mut clauses = Vec::new();
    let mut cur = Vec::new();
    for t in &toks {
        if t.is_word() {
            cur.push(t.as_str().to_owned());
        } else if !cur.is_empty() {
            clauses.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        clauses.push(cur);
    }
    let full: Vec<String> = toks
        .iter()
        .filter(|t| t.is_word())
        .map(|t| t.as_str().to_owned())
        .collect();
    if clauses.len() > 1 && full.len() >= 3 {
        clauses.push(full);
    }
    clauses
}

pub(super) fn memory<'a>(
    lines: impl Iterator<Item = &'a str>,
    seed: u64,
    old: Option<&SlimHippocampus>,
) -> SlimHippocampus {
    let lines: Vec<_> = lines.collect();
    let spans = spans_from(lines.iter().copied());
    let blocks = discover_pairs(&spans).into_iter().flatten().collect();
    SlimHippocampus::from_blocks(lines, seed, old, Some(&blocks))
}

type QkCacheKey = (u8, u64, String, Vec<Vec<String>>, Option<String>);

pub(super) struct Book {
    pub lex: SelfMinedLexicon,
    rooms: Vec<Room>,
    local_rooms: usize,
    pub known: BTreeMap<String, Vec<(usize, Vector)>>,
    pub meta: BTreeMap<usize, RoomInfo>,
    pub slot_rooms: Vec<SlotRoomMeta>,
    pub chunks: chunks::RelationChunkBank,
    /// Per-`Book` pure memo of fitted & axis-aligned `QkRoom3x6` rooms keyed by exact inputs
    /// `(kind, room_seed, label, clauses, anchor)`. Eliminates redundant `fit_composite` work
    /// across repeated `Book::open` calls with 0-bit semantic difference; cloned `Book` starts fresh.
    qk_cache: std::sync::Arc<std::sync::Mutex<BTreeMap<QkCacheKey, chunks::QkRoom3x6>>>,
}

impl Clone for Book {
    fn clone(&self) -> Self {
        Self {
            lex: self.lex.clone(),
            rooms: self.rooms.clone(),
            local_rooms: self.local_rooms,
            known: self.known.clone(),
            meta: self.meta.clone(),
            slot_rooms: self.slot_rooms.clone(),
            chunks: self.chunks.clone(),
            qk_cache: std::sync::Arc::new(std::sync::Mutex::new(BTreeMap::new())),
        }
    }
}

pub(super) struct Opening {
    pub contrasts: Vec<([usize; 2], Vec<crate::hippocampus::SlotContrast>)>,
    pub memory: Option<SlimHippocampus>,
    pub index: Option<LocalIndex>,
    pub lexicon: Option<SelfMinedLexicon>,
    pub coords: BTreeMap<String, Vec<(usize, Vector)>>,
    pub meta: BTreeMap<usize, RoomInfo>,
    #[allow(dead_code)]
    pub slot_groups: Vec<SlotGroup>,
    pub bridges: Vec<RoleBridge>,
    pub qk_rooms: Vec<(usize, chunks::QkRoom3x6)>,
    local_rooms: usize,
}

#[cfg(test)]
impl Opening {
    /// Strictly learning-free empty `Opening` shell for deterministic static-fixture probes.
    pub(super) fn empty_static() -> Self {
        Self {
            contrasts: Vec::new(),
            memory: None,
            index: None,
            lexicon: None,
            coords: BTreeMap::new(),
            meta: BTreeMap::new(),
            slot_groups: Vec::new(),
            bridges: Vec::new(),
            qk_rooms: Vec::new(),
            local_rooms: 0,
        }
    }
}

impl Book {
    pub fn new(h: &SlimHippocampus, brain: &Brain, seed: u64) -> Self {
        let mut known = BTreeMap::<String, Vec<_>>::new();
        let mut meta = BTreeMap::new();
        let mut rooms: Vec<Room> = brain
            .rooms
            .iter()
            .enumerate()
            .map(|(slot, r)| {
                let mut members = Vec::new();
                for (w, &v) in &r.vectors {
                    known.entry(w.clone()).or_default().push((slot, v));
                    members.push(w.clone());
                }
                meta.insert(
                    slot,
                    RoomInfo {
                        slot,
                        label: format!("R#{slot}"),
                        dim: "3D".into(),
                        members,
                    },
                );
                r.vectors.clone()
            })
            .collect();
        let local_rooms = rooms.len();
        // Organ 1 default-room ingestion guided by Door 1 (Hippocampus):
        // stream every training sentence into Dynamic3x6Engine so non-conflicting
        // sentences enter a shared 3x6 room by default and grow gated +3D when
        // crowded, while parallel skeleton V-conflicts split into separate fact
        // rooms and spin off independent 3x6 slot-attribute rooms.
        let mut engine = Dynamic3x6Engine::scratch(seed ^ 0x36a1);
        let mut space_clauses: Vec<Vec<Vec<String>>> = Vec::new();
        let mut slot_groups: BTreeMap<String, SlotGroup> = BTreeMap::new();
        let mut v_splits = 0usize;
        for (idx, room) in h.rooms.iter().enumerate() {
            let mut ids = Vec::new();
            for w in words(&h.lexicon, &room.text) {
                if w == "？" {
                    continue;
                }
                let (wid, _) = engine.get_or_intern_word(&w);
                if !ids.contains(&wid) {
                    ids.push(wid);
                }
            }
            if ids.len() < 2 {
                continue;
            }
            let incoming_clauses = clause_words(&h.lexicon, &room.text);
            let res = engine.learn_stream_item_checked(
                &ids,
                format!("D#{idx}"),
                room.text.clone(),
                0.22,
                3,
                15,
                |sid| {
                    let mut conflicted = false;
                    if let Some(existing) = space_clauses.get(sid as usize) {
                        for old_c in existing {
                            for new_c in &incoming_clauses {
                                if let Some(contrast) =
                                    SlimHippocampus::compare_token_sequences(old_c, new_c)
                                {
                                    // Always harvest slot-attribute groups for SO(3) role bridges.
                                    let is_multi_slot = contrast.slots.len() >= 2;
                                    for slot in contrast.slots {
                                        let entry = slot_groups
                                            .entry(slot.skeleton_key.clone())
                                            .or_insert_with(|| SlotGroup {
                                                skeleton_key: slot.skeleton_key.clone(),
                                                anchor_frame: slot.anchor_frame.clone(),
                                                members: BTreeSet::new(),
                                            });
                                        if slot.left_span.len() == 1 {
                                            entry.members.insert(slot.left_span[0].clone());
                                        }
                                        if slot.right_span.len() == 1 {
                                            entry.members.insert(slot.right_span[0].clone());
                                        }
                                    }
                                    // When Brain already built 1-slot replacement rooms (`local_rooms > 0`),
                                    // only split global fact rooms on multi-slot V-conflicts to avoid
                                    // shattering 1-slot drill templates into dozens of tiny rooms.
                                    if local_rooms == 0 || is_multi_slot {
                                        conflicted = true;
                                    }
                                }
                            }
                        }
                    }
                    if conflicted {
                        v_splits += 1;
                    }
                    conflicted
                },
            );
            let sid = res.space_id as usize;
            if sid >= space_clauses.len() {
                space_clauses.resize_with(sid + 1, Vec::new);
            }
            if space_clauses[sid].len() < 4 {
                space_clauses[sid].extend(incoming_clauses.into_iter().take(2));
            }
        }
        let fact_count = engine.spaces.len();
        let upgrades = engine.total_dim_upgrades;
        // Record fact-room fanout BEFORE adding slot-attribute rooms so slot rooms
        // never pollute fact-room IDF sparsity.
        let fact_df: Vec<usize> = engine.word_neurons.iter().map(Vec::len).collect();
        let max_fanout = (fact_count / 6).clamp(3, 6);
        for sp in &engine.spaces {
            let slot = rooms.len();
            let mut map = Room::new();
            let mut members = Vec::new();
            for &wid in &sp.members {
                if fact_df[wid as usize] > max_fanout {
                    continue;
                }
                if let Some(v) = engine.get_word_vec(wid, sp.space_id) {
                    let y = unit3(sp.project_local(v));
                    let w = engine.id_to_word[wid as usize].clone();
                    known.entry(w.clone()).or_default().push((slot, y));
                    map.insert(w.clone(), y);
                    members.push(w);
                }
            }
            meta.insert(
                slot,
                RoomInfo {
                    slot,
                    label: format!("D#{}", sp.space_id),
                    dim: sp.dim_label(),
                    members,
                },
            );
            rooms.push(map);
        }
        // Create 3x6 Slot-Attribute rooms (maximally separated 3D directions) from
        // Door-1 parallel V-conflict slot groups. Keep all groups in `slot_rooms`
        // for SO(3) role bridging, and attach to `known` only when non-redundant.
        let mut slot_rooms = Vec::new();
        let mut attached_slots = 0usize;
        for (s_idx, sg) in slot_groups.into_values().filter(|g| g.members.len() >= 2).enumerate() {
            let mut ids = Vec::new();
            for w in &sg.members {
                let (wid, _) = engine.get_or_intern_word(w);
                ids.push(wid);
            }
            let sid = engine.add_slot_space(
                format!("S#{s_idx}"),
                sg.skeleton_key.clone(),
                &ids,
            );
            let sp = &engine.spaces[sid as usize];
            let slot = rooms.len();
            let mut map = Room::new();
            let mut members = Vec::new();
            let attach_to_known = local_rooms == 0;
            for &wid in &sp.members {
                if let Some(v) = engine.get_word_vec(wid, sp.space_id) {
                    let y = unit3(sp.project_local(v));
                    let w = engine.id_to_word[wid as usize].clone();
                    if attach_to_known {
                        known.entry(w.clone()).or_default().push((slot, y));
                    }
                    map.insert(w.clone(), y);
                    members.push(w);
                }
            }
            let label = format!("S#{s_idx}");
            if attach_to_known {
                attached_slots += 1;
                meta.insert(
                    slot,
                    RoomInfo {
                        slot,
                        label: label.clone(),
                        dim: "3x6·槽".into(),
                        members,
                    },
                );
            }
            slot_rooms.push(SlotRoomMeta {
                slot,
                label,
                skeleton_key: sg.skeleton_key,
                anchor_frame: sg.anchor_frame,
                members: sg.members,
                vectors: map.clone(),
            });
            rooms.push(map);
        }
        // Crystallize recursive higher-level 3D relation words (L1 K#, L2 K2#)
        // strictly from combinations that are highly reused across distinct
        // sentences & realizations AND pass held-out SO(3) closed-loop verification.
        let train_sentences: Vec<Vec<String>> = h
            .rooms
            .iter()
            .map(|r| words(&h.lexicon, &r.text))
            .filter(|ws| ws.len() >= 2)
            .collect();
        let chunks = chunks::RelationChunkBank::crystallize(
            &train_sentences,
            &known,
            &meta,
            seed,
            2,
            3,
            2,
            12,
        );
        for (&slot, info) in &chunks.meta {
            meta.insert(slot, info.clone());
        }
        if !chunks.words.is_empty() {
            let l1 = chunks.words.iter().filter(|w| w.level == 1).count();
            let l2 = chunks.words.iter().filter(|w| w.level == 2).count();
            let preview: Vec<String> = chunks
                .words
                .iter()
                .take(4)
                .map(|w| {
                    format!(
                        "{}({};复用{}/例{})",
                        w.label,
                        w.constituent_labels.join("+"),
                        w.reuse_count,
                        w.realization_count
                    )
                })
                .collect();
            println!(
                "关系词结晶 L1(合) {l1} L2(合2) {l2} [{}]",
                preview.join(", ")
            );
        }
        if fact_count > 0 {
            println!(
                "器官1动态房 替换房 {local_rooms} 默认3x6流式房 {fact_count} (V冲突劈房 {v_splits}, 槽位属性房 {}/{}) 扩容+3D {upgrades}",
                attached_slots,
                slot_rooms.len()
            );
        }
        Self {
            lex: h.lexicon.clone(),
            local_rooms,
            rooms,
            known,
            meta,
            slot_rooms,
            chunks,
            qk_cache: std::sync::Arc::new(std::sync::Mutex::new(BTreeMap::new())),
        }
    }

    pub fn inherit(&mut self, old: &Self) {
        let offset = self.rooms.len();
        self.rooms.extend(old.rooms.iter().cloned());
        for (w, positions) in &old.known {
            self.known
                .entry(w.clone())
                .or_default()
                .extend(positions.iter().map(|(s, v)| (s + offset, *v)));
        }
        for (s, info) in &old.meta {
            if *s >= chunks::CHUNK_GROUND_BASE {
                continue;
            }
            let slot = s + offset;
            self.meta.insert(
                slot,
                RoomInfo {
                    slot,
                    label: format!("旧{}", info.label),
                    dim: info.dim.clone(),
                    members: info.members.clone(),
                },
            );
        }
        self.chunks.inherit(&old.chunks, offset);
        for (&slot, info) in &self.chunks.meta {
            self.meta.insert(slot, info.clone());
        }
        for sr in &old.slot_rooms {
            self.slot_rooms.push(SlotRoomMeta {
                slot: sr.slot + offset,
                label: format!("旧{}", sr.label),
                skeleton_key: sr.skeleton_key.clone(),
                anchor_frame: sr.anchor_frame.clone(),
                members: sr.members.clone(),
                vectors: sr.vectors.clone(),
            });
        }
        if let Ok(mut guard) = self.qk_cache.lock() {
            guard.clear();
        }
    }

    // Query only frames witnessed in the training corpus. Repeated examples
    // of a single frame cannot supply a second vote. Do not count the question
    // as an assertion or the model's own suggestions as anchors.
    // Also build ephemeral passage-local Dynamic3x6Engine rooms from the
    // visible passage sentences alone (strictly isolated per passage).
    pub fn open(&self, h: &SlimHippocampus, passage: &[String], seed: u64) -> Option<Opening> {
        if passage.is_empty() {
            return None;
        }
        let accepted = h
            .frames
            .as_ref()
            .map(|f| f.probe(passage.iter().map(String::as_str), &h.word_to_id))
            .unwrap_or_default();
        let mut coords = BTreeMap::<String, Vec<(usize, Vector)>>::new();
        let mut meta = BTreeMap::<usize, RoomInfo>::new();
        let (memory, index) = if accepted.is_empty() {
            (None, None)
        } else {
            let mut lex = self.lex.clone();
            for w in accepted.keys() {
                lex.confirm_block(w);
            }
            let mut mem = SlimHippocampus::with_lexicon(lex, seed, true);
            for s in passage {
                mem.ingest_line(s);
            }
            mem.rebuild_interface_index();
            let idx = LocalIndex::build(&mem);
            let mut pending = BTreeMap::<usize, Vec<(&String, Vec<&String>)>>::new();
            for (w, peers) in &accepted {
                if !mem.word_to_id.contains_key(w) {
                    continue;
                }
                let mut by_room = BTreeMap::<usize, Vec<_>>::new();
                for p in peers {
                    for &(slot, _) in self.known.get(p).into_iter().flatten() {
                        by_room.entry(slot).or_default().push(p);
                    }
                }
                for (slot, anchors) in by_room {
                    // A single anchor would just duplicate a known coordinate.
                    if anchors.len() >= 2 {
                        pending.entry(slot).or_default().push((w, anchors));
                    }
                }
            }
            if !pending.is_empty() {
                let mut engine = Dynamic3x6Engine::scratch(seed);
                for (slot, requests) in pending {
                    let sid = engine.import_room(self.rooms[slot].iter());
                    for (word, anchors) in requests {
                        // Refuse an undefined direction instead of using a random centre.
                        let direction = anchors
                            .iter()
                            .fold([0.; 3], |v, w| add3(v, self.rooms[slot][*w]));
                        if crate::math3d::norm3(direction) <= 1e-6 {
                            continue;
                        }
                        let ids: Vec<_> =
                            anchors.iter().map(|w| engine.word_id(w).unwrap()).collect();
                        let (id, _) = engine.get_or_intern_word(word);
                        if engine.admit_oov_word_into_space(id, &ids, sid, 3, usize::MAX) {
                            let v = engine.spaces[sid as usize]
                                .project_local(engine.get_word_vec(id, sid).unwrap());
                            coords
                                .entry(word.clone())
                                .or_insert_with(Vec::new)
                                .push((slot, v));
                        }
                    }
                }
            }
            (Some(mem), Some(idx))
        };
        // Door 1 (Hippocampus) ALWAYS examines the visible passage first:
        // compare sentences for same skeleton vs contrasting slots, refine glued
        // block boundaries if split hints fire, then guide Organ 1 to split
        // V-conflicts into isolated 3x6 fact rooms and spin off slot-attribute rooms.
        let base_lex = memory.as_ref().map_or(&self.lex, |m| &m.lexicon);
        let mut cmp = SlimHippocampus::compare_passage_with_lexicon(base_lex, passage);
        let refined_lex = if !cmp.split_hints.is_empty() {
            let mut lex_copy = base_lex.clone();
            let mut changed = false;
            for (w, parts) in &cmp.split_hints {
                let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
                if lex_copy.confirm_split(w, &refs) {
                    changed = true;
                }
            }
            if changed {
                cmp = SlimHippocampus::compare_passage_with_lexicon(&lex_copy, passage);
                Some(lex_copy)
            } else {
                None
            }
        } else {
            None
        };
        let lex = refined_lex.as_ref().unwrap_or(base_lex);
        // Composite-First QK 3x6 Relation Rooms (v15):
        // Do NOT pre-fragment a passage into tiny pairwise scraps (`P#` + `PV#` + 5x `PQ#`).
        // 1. Tokenize sentences and strip only passage-wide ubiquitous fillers (`df > max_fanout`)
        //    and V-conflict shared stems (`在/池/边`) from branch-merge keys.
        // 2. Group connected non-conflicting sentences (1-hop fact + 2-hop follow-up) into ONE
        //    coherent composite branch (`<= 3` clauses), splitting ONLY on genuine Door-1 V-conflicts.
        // 3. Fit ONE unified Composite QK 3x6 room (`P#k`, `3x6·合QK`) per branch, plus ONE
        //    Composite Contrast QK 3x6 room (`PV#k`, `3x6·斥QK`) per V-conflict branch pair covering
        //    both 1-hop AND 2-hop members!
        let mut sent_words: Vec<Vec<String>> = Vec::with_capacity(passage.len());
        let mut sent_df: BTreeMap<String, usize> = BTreeMap::new();
        for s in passage {
            let mut seq = Vec::new();
            for w in words(lex, s) {
                if w == "？" {
                    continue;
                }
                if !seq.contains(&w) {
                    seq.push(w);
                }
            }
            for w in &seq {
                *sent_df.entry(w.clone()).or_insert(0) += 1;
            }
            sent_words.push(seq);
        }
        let local_max_fanout = (passage.len() / 2).max(2);
        let is_distinctive = |w: &String| -> bool {
            !(passage.len() >= 3 && sent_df.get(w).copied().unwrap_or(0) > local_max_fanout)
        };

        // Track shared stem words between V-conflicting sentences so they never falsely glue
        // or cross-contaminate mutually exclusive branches.
        let mut conflict_sent_stems: Vec<BTreeSet<String>> = vec![BTreeSet::new(); passage.len()];
        let mut in_conflict: BTreeSet<usize> = BTreeSet::new();
        for &(i, j) in &cmp.conflicts {
            in_conflict.insert(i);
            in_conflict.insert(j);
            let si: BTreeSet<&String> = sent_words[i].iter().collect();
            for w in &sent_words[j] {
                if si.contains(w) {
                    conflict_sent_stems[i].insert(w.clone());
                    conflict_sent_stems[j].insert(w.clone());
                }
            }
        }

        let mut branches: Vec<Vec<usize>> = Vec::new();
        let mut sent_branch: Vec<Option<usize>> = vec![None; passage.len()];
        let mut branch_words: Vec<BTreeSet<String>> = Vec::new();

        // Phase A: seed V-conflict sentences first so mutually exclusive sentences strictly split.
        for &s_idx in &in_conflict {
            let dist: BTreeSet<String> = sent_words[s_idx]
                .iter()
                .filter(|w| is_distinctive(w) && !conflict_sent_stems[s_idx].contains(*w))
                .cloned()
                .collect();
            let mut best_b: Option<(usize, usize)> = None;
            for (b_idx, bs) in branches.iter().enumerate() {
                if bs.len() >= 3 {
                    continue;
                }
                let has_conflict = bs.iter().any(|&old| {
                    cmp.conflicts.contains(&(old.min(s_idx), old.max(s_idx)))
                });
                if has_conflict {
                    continue;
                }
                let ov = dist.intersection(&branch_words[b_idx]).count();
                if ov > 0 && best_b.map_or(true, |(_, bo)| ov > bo) {
                    best_b = Some((b_idx, ov));
                }
            }
            if let Some((b_idx, _)) = best_b {
                branches[b_idx].push(s_idx);
                branch_words[b_idx].extend(dist);
                sent_branch[s_idx] = Some(b_idx);
            } else {
                let b_idx = branches.len();
                branches.push(vec![s_idx]);
                branch_words.push(dist);
                sent_branch[s_idx] = Some(b_idx);
            }
        }

        // Identify which branches are mutually exclusive V-conflict rivals.
        let mut conflict_branch_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
        for &(i, j) in &cmp.conflicts {
            if let (Some(a), Some(b)) = (sent_branch[i], sent_branch[j]) {
                if a != b {
                    conflict_branch_pairs.insert((a.min(b), a.max(b)));
                }
            }
        }

        // Phase B: attach remaining sentences into their uniquely matching composite branch
        // (e.g. S2 `圆池边的踏板降了下去` joins Branch A `[S0]` via `圆`, S3 joins Branch B via `方`,
        // while neutral summary S4 shares 0 distinctive words with either and stays separate).
        for s_idx in 0..passage.len() {
            if sent_branch[s_idx].is_some() {
                continue;
            }
            let dist: BTreeSet<String> = sent_words[s_idx]
                .iter()
                .filter(|w| is_distinctive(w))
                .cloned()
                .collect();
            let overlaps: Vec<usize> = (0..branches.len())
                .map(|b_idx| {
                    if branches[b_idx].len() >= 3 {
                        0
                    } else {
                        dist.intersection(&branch_words[b_idx]).count()
                    }
                })
                .collect();
            let mut best_b: Option<(usize, usize)> = None;
            for (b_idx, &ov) in overlaps.iter().enumerate() {
                if ov == 0 {
                    continue;
                }
                // Guard against neutral sentences touching two conflicting branches equally.
                let rival_ties_or_beats = conflict_branch_pairs.iter().any(|&(a, b)| {
                    if a == b_idx {
                        overlaps.get(b).copied().unwrap_or(0) >= ov
                    } else if b == b_idx {
                        overlaps.get(a).copied().unwrap_or(0) >= ov
                    } else {
                        false
                    }
                });
                if rival_ties_or_beats {
                    continue;
                }
                if best_b.map_or(true, |(_, bo)| ov > bo) {
                    best_b = Some((b_idx, ov));
                }
            }
            if let Some((b_idx, _)) = best_b {
                branches[b_idx].push(s_idx);
                branch_words[b_idx].extend(dist);
                sent_branch[s_idx] = Some(b_idx);
            } else {
                let b_idx = branches.len();
                branches.push(vec![s_idx]);
                branch_words.push(dist);
                sent_branch[s_idx] = Some(b_idx);
            }
        }

        // Keep sentences in natural reading order inside every composite branch.
        for bs in &mut branches {
            bs.sort_unstable();
        }

        // Compute branch-level shared stems across V-conflicting branches.
        let mut excluded_in_branch: Vec<BTreeSet<String>> = vec![BTreeSet::new(); branches.len()];
        let mut rival_count: Vec<usize> = vec![0; branches.len()];
        let mut rival_word_hits: Vec<BTreeMap<String, usize>> =
            vec![BTreeMap::new(); branches.len()];
        for &(a, b) in &conflict_branch_pairs {
            rival_count[a] += 1;
            rival_count[b] += 1;
            let wa: BTreeSet<&String> = branches[a]
                .iter()
                .flat_map(|&si| sent_words[si].iter())
                .collect();
            let wb: BTreeSet<&String> = branches[b]
                .iter()
                .flat_map(|&si| sent_words[si].iter())
                .collect();
            for w in wa.intersection(&wb) {
                excluded_in_branch[a].insert((*w).clone());
                excluded_in_branch[b].insert((*w).clone());
                *rival_word_hits[a].entry((*w).clone()).or_insert(0) += 1;
                *rival_word_hits[b].entry((*w).clone()).or_insert(0) += 1;
            }
        }

        let base_slot = self.rooms.len() + FRONTIER_GROUND_BASE;
        let mut qk_rooms: Vec<(usize, chunks::QkRoom3x6)> = Vec::new();
        let mut branch_members: Vec<Vec<String>> = vec![Vec::new(); branches.len()];

        // Build ONE unified Composite QK 3x6 Room (`P#b`, `3x6·合QK`) per coherent branch!
        for (b_idx, bs) in branches.iter().enumerate() {
            let mut clauses: Vec<Vec<String>> = Vec::new();
            let mut members: Vec<String> = Vec::new();
            for &s_idx in bs {
                let mut seq = Vec::new();
                for w in &sent_words[s_idx] {
                    if !is_distinctive(w) || excluded_in_branch[b_idx].contains(w) {
                        continue;
                    }
                    if !seq.contains(w) {
                        seq.push(w.clone());
                    }
                    if !members.contains(w) {
                        members.push(w.clone());
                    }
                }
                if !seq.is_empty() {
                    clauses.push(seq);
                }
            }
            // B58: On factorial V-conflict grids (e.g. 2x2 person x action), a branch conflicts
            // along multiple axes so the union of pairwise overlaps wipes out every distinctive
            // word. Fall back to stripping only stems shared with ALL conflicting rivals.
            if members.len() < 2 && rival_count[b_idx] >= 2 {
                clauses.clear();
                members.clear();
                let rc = rival_count[b_idx];
                for &s_idx in bs {
                    let mut seq = Vec::new();
                    for w in &sent_words[s_idx] {
                        let shared_with_all =
                            rival_word_hits[b_idx].get(w).copied().unwrap_or(0) >= rc;
                        if !is_distinctive(w) || shared_with_all {
                            continue;
                        }
                        if !seq.contains(w) {
                            seq.push(w.clone());
                        }
                        if !members.contains(w) {
                            members.push(w.clone());
                        }
                    }
                    if !seq.is_empty() {
                        clauses.push(seq);
                    }
                }
            }
            if members.len() < 2 {
                continue;
            }
            let slot = base_slot + b_idx;
            let label = format!("P#{b_idx}");
            let room_seed =
                seed ^ 0x51a7_u64.wrapping_add((b_idx as u64 + 1).wrapping_mul(0x9e37_79b9));
            let anchor_opt = members.first().cloned();
            let cache_key: QkCacheKey =
                (0, room_seed, label.clone(), clauses.clone(), anchor_opt.clone());
            let cached = self
                .qk_cache
                .lock()
                .ok()
                .and_then(|g| g.get(&cache_key).cloned());
            let room = if let Some(r) = cached {
                r
            } else {
                let mut r = chunks::QkRoom3x6::new(label.clone(), room_seed);
                r.observe_composite_branch(&clauses);
                r.fit_composite(360);
                // Rigid SO(3) unified compass calibration (v17b): align each composite branch's
                // primary pole onto canonical +e_x = [1, 0, 0] (0-bit distortion of intra-room
                // dot/distance!) so cross-room D×D blocks (P# x PV#, P# x PS#, P# x A#) maintain
                // exact 0° / 180° cross-room geometry across every lesson and seed!
                if let Some(anchor) = &anchor_opt {
                    r.align_anchor_to_axis(anchor, [1.0, 0.0, 0.0]);
                }
                if let Ok(mut g) = self.qk_cache.lock() {
                    g.insert(cache_key, r.clone());
                }
                r
            };
            for w in &members {
                if let Some(kv) = room.key_pos(w) {
                    if crate::math3d::norm3(kv) > 1e-6 {
                        coords.entry(w.clone()).or_default().push((slot, unit3(kv)));
                    }
                }
            }
            meta.insert(
                slot,
                RoomInfo {
                    slot,
                    label,
                    dim: "3x6·合QK".into(),
                    members: members.clone(),
                },
            );
            branch_members[b_idx] = members;
            qk_rooms.push((slot, room));
        }

        // Build ONE Composite Antipodal Contrast QK 3x6 Room (`PV#k`, `3x6·斥QK`) per
        // V-conflict branch pair, spanning the FULL expanded 1-hop + 2-hop branches!
        let mut next_contrast_slot = base_slot + branches.len() + cmp.slot_groups.len() + 16;
        for (pv_idx, &(a, b)) in conflict_branch_pairs.iter().enumerate() {
            let set_a: BTreeSet<&String> = branch_members[a].iter().collect();
            let set_b: BTreeSet<&String> = branch_members[b].iter().collect();
            let only_a: Vec<String> = branch_members[a]
                .iter()
                .filter(|w| !set_b.contains(w))
                .cloned()
                .collect();
            let only_b: Vec<String> = branch_members[b]
                .iter()
                .filter(|w| !set_a.contains(w))
                .cloned()
                .collect();
            if only_a.is_empty() || only_b.is_empty() {
                continue;
            }
            let slot = next_contrast_slot;
            next_contrast_slot += 1;
            let label = format!("PV#{pv_idx}");
            let pv_seed =
                seed ^ 0x91a7_u64.wrapping_add((pv_idx as u64 + 1).wrapping_mul(0x517c_c1b7));
            let pv_anchor = only_a.first().cloned();
            let pv_key: QkCacheKey = (
                1,
                pv_seed,
                label.clone(),
                vec![only_a.clone(), only_b.clone()],
                pv_anchor.clone(),
            );
            let pv_cached = self
                .qk_cache
                .lock()
                .ok()
                .and_then(|g| g.get(&pv_key).cloned());
            let pv_room = if let Some(r) = pv_cached {
                r
            } else {
                let mut r = chunks::QkRoom3x6::new(label.clone(), pv_seed);
                r.observe_conflict_branches(&only_a, &only_b);
                r.fit_composite(360);
                // Rigid SO(3) unified compass calibration for PV#k: Branch A -> +e_x, Branch B -> -e_x.
                if let Some(anchor_a) = &pv_anchor {
                    r.align_anchor_to_axis(anchor_a, [1.0, 0.0, 0.0]);
                }
                if let Ok(mut g) = self.qk_cache.lock() {
                    g.insert(pv_key, r.clone());
                }
                r
            };
            let mut members = Vec::with_capacity(only_a.len() + only_b.len());
            for w in only_a.iter().chain(only_b.iter()) {
                if let Some(kv) = pv_room.key_pos(w) {
                    if crate::math3d::norm3(kv) > 1e-6 {
                        coords.entry(w.clone()).or_default().push((slot, unit3(kv)));
                    }
                }
                members.push(w.clone());
            }
            meta.insert(
                slot,
                RoomInfo {
                    slot,
                    label,
                    dim: "3x6·斥QK".into(),
                    members,
                },
            );
            qk_rooms.push((slot, pv_room));
        }

        // Build passage-local 3x6 Slot-Attribute rooms (`PS#k`) for mutually exclusive
        // fillers discovered by Door-1 parallel contrast, and attempt SO(3) role bridging
        // to global Slot rooms sharing an anchor frame or member.
        let mut slot_engine = Dynamic3x6Engine::scratch(seed ^ 0x51a7);
        let mut bridges = Vec::new();
        for (sg_idx, sg) in cmp.slot_groups.iter().enumerate() {
            let mut ids = Vec::new();
            for m in &sg.members {
                let seg = words(lex, m);
                if seg.len() == 1 {
                    let (wid, _) = slot_engine.get_or_intern_word(&seg[0]);
                    if !ids.contains(&wid) {
                        ids.push(wid);
                    }
                }
            }
            if ids.len() < 2 {
                continue;
            }
            let sid = slot_engine.add_slot_space(
                format!("PS#{sg_idx}"),
                sg.skeleton_key.clone(),
                &ids,
            );
            let sp = &slot_engine.spaces[sid as usize];
            let slot = base_slot + branches.len() + sp.space_id as usize;
            let mut members = Vec::new();
            let mut local_vecs = BTreeMap::new();
            let mut raw_vecs = Vec::new();
            for &wid in &sp.members {
                if let Some(v) = slot_engine.get_word_vec(wid, sp.space_id) {
                    let y = unit3(sp.project_local(v));
                    let w = slot_engine.id_to_word[wid as usize].clone();
                    raw_vecs.push((w, y));
                }
            }
            // Rigid SO(3) unified compass alignment for PS#k matching P# / PV# (+e_x / -e_x).
            let ps_rot = raw_vecs
                .iter()
                .find(|(w, _)| {
                    conflict_branch_pairs
                        .iter()
                        .any(|&(a, _)| branch_members[a].contains(w))
                })
                .or_else(|| raw_vecs.first())
                .map(|(_, y)| align_so3_single(*y, [1.0, 0.0, 0.0]))
                .unwrap_or([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
            for (w, raw_y) in raw_vecs {
                let y = unit3(mat3x3_mul_vec3(&ps_rot, raw_y));
                coords.entry(w.clone()).or_default().push((slot, y));
                local_vecs.insert(w.clone(), y);
                members.push(w);
            }
            if !members.is_empty() {
                let dst_label = format!("PS#{sg_idx}");
                meta.insert(
                    slot,
                    RoomInfo {
                        slot,
                        label: dst_label.clone(),
                        dim: "3x6·槽".into(),
                        members,
                    },
                );
                // Zero-hardcoding SO(3) Role Bridge: connect global slot rooms sharing
                // either a member word OR the exact same two-sided structural anchor frame.
                for global_sr in &self.slot_rooms {
                    let shared_word = global_sr
                        .members
                        .iter()
                        .find(|w| local_vecs.contains_key(*w))
                        .cloned();
                    let same_anchor = anchor_frames_match(&global_sr.anchor_frame, &sg.anchor_frame);
                    let (anchor_desc, u_anc, v_anc) = if let Some(aw) = shared_word {
                        let u = global_sr.vectors[&aw];
                        let v = local_vecs[&aw];
                        (format!("词锚:{aw}"), u, v)
                    } else if same_anchor {
                        let u = global_sr.vectors.values().next().copied().unwrap_or([1., 0., 0.]);
                        let v = local_vecs.values().next().copied().unwrap_or([1., 0., 0.]);
                        let desc = format!(
                            "架锚:({},{})",
                            sg.anchor_frame.0.as_deref().unwrap_or("#"),
                            sg.anchor_frame.1.as_deref().unwrap_or("#")
                        );
                        (desc, u, v)
                    } else {
                        continue;
                    };
                    let rot = align_so3_single(u_anc, v_anc);
                    let mut transferred = Vec::new();
                    for (gw, &gv) in &global_sr.vectors {
                        if !local_vecs.contains_key(gw) {
                            let projected = unit3(mat3x3_mul_vec3(&rot, gv));
                            transferred.push((gw.clone(), projected));
                        }
                    }
                    if !transferred.is_empty() {
                        bridges.push(RoleBridge {
                            src_slot: global_sr.slot,
                            dst_slot: slot,
                            src_label: global_sr.label.clone(),
                            dst_label: dst_label.clone(),
                            anchor: anchor_desc,
                            rotation: rot,
                            transferred,
                        });
                    }
                }
            }
        }

        Some(Opening {
            contrasts: cmp.contrasts,
            memory,
            index,
            lexicon: refined_lex,
            coords,
            meta,
            slot_groups: cmp.slot_groups,
            bridges,
            qk_rooms,
            local_rooms: self.local_rooms,
        })
    }
}

pub(super) fn words(lex: &SelfMinedLexicon, s: &str) -> Vec<String> {
    SlimHippocampus::segment_with(lex, s)
        .into_iter()
        .filter(|t| t.is_word() || t.as_str() == "？")
        .map(|t| t.as_str().to_owned())
        .collect()
}

impl Opening {
    /// Report both sides separately, using the production boundary comparison.
    #[cfg(test)]
    pub(super) fn anchor_evidence(
        global: &SlotRoomMeta,
        local: &SlotGroup,
    ) -> [bool; 3] {
        let a = &global.anchor_frame;
        let b = &local.anchor_frame;
        [
            anchor_side_matches(a.0.as_deref(), b.0.as_deref(), true),
            anchor_side_matches(a.1.as_deref(), b.1.as_deref(), false),
            anchor_frames_match(a, b),
        ]
    }

    /// Read-only audit of the same eligibility conditions used at opening.
    #[cfg(test)]
    pub(super) fn bridge_audit(&self, book: &Book) -> [usize; 6] {
        let mut rooms = 0;
        let mut pairs = 0;
        let mut anchored = 0;
        let mut transferable = 0;
        for (i, group) in self.slot_groups.iter().enumerate() {
            let label = format!("PS#{i}");
            let Some(local) = self.meta.values().find(|room| room.label == label) else {
                continue;
            };
            rooms += 1;
            for global in &book.slot_rooms {
                pairs += 1;
                if local.members.iter().any(|w| global.members.contains(w))
                    || anchor_frames_match(&global.anchor_frame, &group.anchor_frame)
                {
                    anchored += 1;
                    if global.vectors.keys().any(|w| !local.members.contains(w)) {
                        transferable += 1;
                    }
                }
            }
        }
        assert_eq!(self.bridges.len(), transferable);
        [self.slot_groups.len(), rooms, book.slot_rooms.len(), pairs, anchored, transferable]
    }

    pub fn lexicon<'a>(&'a self, fallback: &'a SelfMinedLexicon) -> &'a SelfMinedLexicon {
        self.lexicon
            .as_ref()
            .or_else(|| self.memory.as_ref().map(|m| &m.lexicon))
            .unwrap_or(fallback)
    }

    /// Cross-domain sentence transfer via verified SO(3) role bridges (zero hardcoding):
    /// if `entity` is geometrically bridged into a passage slot room `PS#k`, synthesize
    /// transferred passage sentences by substituting `entity` into that slot only.
    #[allow(dead_code)]
    pub fn synthesize_via_bridge(&self, passage: &[String], entity: &str) -> Vec<String> {
        let mut out = Vec::new();
        for bridge in &self.bridges {
            if !bridge.transferred.iter().any(|(w, _)| w == entity) {
                continue;
            }
            let Some(info) = self.meta.get(&bridge.dst_slot) else {
                continue;
            };
            for s in passage {
                for filler in &info.members {
                    if s.contains(filler.as_str()) {
                        let replaced = s.replacen(filler.as_str(), entity, 1);
                        if !out.contains(&replaced) {
                            out.push(replaced);
                        }
                    }
                }
            }
        }
        out
    }
    // Existing event fields were trained with Frame::Room. The selection
    // graph keeps those coordinates separate from its decoder readout IDs.
    pub fn apply_event(&self, tokens: &mut [Token]) {
        self.apply(tokens);
        for t in tokens {
            for (slot, v) in t.grounded.drain(..) {
                if slot < self.local_rooms {
                    t.prior.push((slot, v));
                }
            }
        }
    }
    pub fn apply(&self, tokens: &mut [Token]) {
        let words: Vec<_> = tokens.iter().map(|t| t.text.clone()).collect();
        let split = tokens
            .iter()
            .position(|t| t.text == "？")
            .map(|i| i + 1);
        for (i, t) in tokens.iter_mut().enumerate() {
            // Apply Composite QK 3x6 rooms (`P#k` & `PV#k`) FIRST during QA:
            // Question tokens carry the Q-face (`Q u_w`) and Candidate Sentence tokens carry
            // the K-face (`K u_w`) inside each composite room's 3D matching space!
            if let Some(sp) = split {
                for (slot, room) in &self.qk_rooms {
                    let proj = if i < sp {
                        room.query_pos(&t.text)
                    } else {
                        room.key_pos(&t.text)
                    };
                    if let Some(v) = proj {
                        if crate::math3d::norm3(v) > 1e-6
                            && !t.grounded.iter().any(|&(s, _)| s == *slot)
                        {
                            t.grounded.push((*slot, unit3(v)));
                        }
                    }
                }
            }
            if let Some(v) = self.coords.get(&t.text) {
                for &(slot, vec) in v {
                    if !t.grounded.iter().any(|&(s, _)| s == slot) {
                        t.grounded.push((slot, vec));
                    }
                }
            }
            for bridge in &self.bridges {
                for (gw, vec) in &bridge.transferred {
                    if *gw == t.text && !t.grounded.iter().any(|&(s, _)| s == bridge.dst_slot) {
                        t.grounded.push((bridge.dst_slot, *vec));
                    }
                }
            }
            // Peer IDs are index-local. Only a position in the normalized
            // sentence basis is portable, never a temporary peer number.
            if t.memory.is_none() {
                if let Some(index) = &self.index {
                    t.memory = index.lookup(&words, i).map(|(v, _)| (v, None));
                }
            }
        }
    }

    /// Direct reverse-mapping via cross-room QK 3x6 strict intersection (zero averaging):
    /// given clue words from a natural-language question, returns concrete words that
    /// pass every matching passage QK room's 3D dot-product + Euclidean distance gate.
    #[allow(dead_code)]
    pub fn query_qk_intersection(&self, clues: &[&str]) -> Vec<(String, f64, f64)> {
        let mut active: Vec<(&chunks::QkRoom3x6, &str)> = Vec::new();
        for &clue in clues {
            for (_, room) in &self.qk_rooms {
                if room.words.contains_key(clue) {
                    active.push((room, clue));
                }
            }
        }
        chunks::intersect_qk_auto_other(&active, 0.65, 0.85)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math3d::{norm3, unit3};

    #[test]
    fn stream_reuses_distinct_frames_and_keeps_the_original_prefix() {
        let mut h = memory(
            [
                "皮球放在柜子里。",
                "我拿走皮球。",
                "画笔放在柜子里。",
                "我拿走画笔。",
            ]
            .into_iter(),
            31,
            None,
        );
        let before = HippocampusPrefix::capture(&h);
        let word = "彩色积木小火车";
        let a = format!("{word}放在柜子里。");
        let b = format!("我拿走{word}。");
        h.ingest_stream([a.as_str(), a.as_str()]);
        assert!(!h.word_to_id.contains_key(word));
        h.ingest_stream([b.as_str()]);
        assert!(h.word_to_id.contains_key(word));
        assert_eq!(words(&h.lexicon, &a)[0], word);
        before.verify(&h).unwrap();
        let next = memory(["天气变暖了。"].into_iter(), 31, Some(&h));
        assert_eq!(next.word_to_id[word], h.word_to_id[word]);
        assert_eq!(words(&next.lexicon, &a)[0], word);
        assert!(next.rooms_with_word(word).is_empty());
    }

    #[test]
    fn equal_coverage_prefers_a_whole_and_can_reopen_it() {
        let mut lex = SelfMinedLexicon::default();
        for w in ["慢慢", "走开", "慢慢走开"] {
            lex.confirm_block(w);
        }
        assert_eq!(words(&lex, "慢慢走开"), ["慢慢走开"]);
        assert_eq!(lex.children("慢慢走开"), ["慢慢", "走开"]);
        assert_eq!(words(&lex, "慢慢，走开"), ["慢慢", "走开"]);
    }

    #[test]
    fn imported_basis_and_gated_growth_preserve_frozen_positions() {
        let mut engine = Dynamic3x6Engine::new(31);
        let map = Room::from([
            ("甲".to_owned(), [1., 0., 0.]),
            ("乙".to_owned(), [0., 1., 0.]),
        ]);
        let sid = engine.import_room(map.iter());
        let before = engine.snapshot_word_projections(sid);
        let anchors = [engine.word_id("甲").unwrap(), engine.word_id("乙").unwrap()];
        for (i, ratio) in [3, 0].into_iter().enumerate() {
            let (id, _) = engine.get_or_intern_word(&i.to_string());
            assert!(engine.admit_oov_word_into_space(id, &anchors, sid, ratio, 9));
            let v = engine.get_word_vec(id, sid).unwrap();
            assert_eq!(v.len(), 6 + i * 3);
            let projected = engine.spaces[sid as usize].project_local(v);
            assert!(norm3(sub3(projected, unit3([1., 1., 0.]))) < 1e-7);
            assert_eq!(engine.snapshot_word_projections(sid)[..2], before);
        }
    }

    #[test]
    fn door1_v_conflict_splits_fact_rooms_and_so3_role_bridge_transfers_hanxin_to_pool() {
        // Book 1 (Training corpus): only Han Xin / Liu Bang at camp — NEVER mentions 池 or 小雀!
        let mut train_h = SlimHippocampus::from_corpus(
            [
                "韩信在营中。",
                "刘邦在营中。",
                "韩信在帐里。",
                "刘邦在帐里。",
            ],
            31,
        );
        train_h.feedback_confirm_word("韩信");
        train_h.feedback_confirm_word("刘邦");
        let empty_brain = Brain {
            context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(
                &train_h,
            ),
            rooms: Vec::new(),
            links: Vec::new(),
            paths: BTreeMap::new(),
            biases: Vec::new(),
            changes: Vec::new(),
        };
        let mut book = Book::new(&train_h, &empty_brain, 31);
        book.lex.confirm_block("小雀");
        book.lex.confirm_block("小燕");
        assert!(
            book.slot_rooms
                .iter()
                .any(|sr| sr.members.contains("韩信") && sr.members.contains("刘邦")),
            "expected global actor slot room for 韩信/刘邦, got {:?}",
            book.slot_rooms
        );

        // Passage 2 (Unseen parallel sentences): 小雀在圆池边 / 小燕在方池边
        let passage = vec![
            "小雀在圆池边。".to_string(),
            "小燕在方池边。".to_string(),
        ];
        let opening = book
            .open(&train_h, &passage, 31)
            .expect("opening must build Door-1 rooms");

        // 1) V-conflict MUST split 小雀-圆池 and 小燕-方池 into TWO separate fact rooms!
        let fact_rooms: Vec<&RoomInfo> = opening
            .meta
            .values()
            .filter(|m| m.label.starts_with("P#"))
            .collect();
        assert_eq!(
            fact_rooms.len(),
            2,
            "expected 2 split fact rooms (not 1 merged room), got {:?}",
            fact_rooms
        );
        assert!(
            fact_rooms
                .iter()
                .any(|r| r.members.contains(&"小雀".to_string())
                    && r.members.contains(&"圆".to_string())
                    && !r.members.contains(&"小燕".to_string())),
            "Fact A must isolate 小雀+圆 without 小燕: {:?}",
            fact_rooms
        );
        assert!(
            fact_rooms
                .iter()
                .any(|r| r.members.contains(&"小燕".to_string())
                    && r.members.contains(&"方".to_string())
                    && !r.members.contains(&"小雀".to_string())),
            "Fact B must isolate 小燕+方 without 小雀: {:?}",
            fact_rooms
        );

        // 1b) Antipodal V-conflict contrast room PV#0 must align same-branch members (+1)
        //     and oppose rival-branch members (-1), and exclude shared stems like `在`/`池`/`边`.
        let pv = opening
            .meta
            .values()
            .find(|m| m.label == "PV#0")
            .expect("expected antipodal V-conflict contrast room PV#0");
        assert!(!pv.members.contains(&"在".to_string()));
        let pv_vec = |w: &str| {
            opening.coords[w]
                .iter()
                .find(|&&(s, _)| s == pv.slot)
                .unwrap()
                .1
        };
        assert!((dot3(pv_vec("小雀"), pv_vec("圆")) - 1.0).abs() < 1e-6);
        assert!((dot3(pv_vec("小雀"), pv_vec("小燕")) + 1.0).abs() < 1e-6);
        assert!((dot3(pv_vec("小雀"), pv_vec("方")) + 1.0).abs() < 1e-6);

        // 1c) Directed QK Dual-3x6 room PQ#0 built directly from natural passage reading order:
        //     querying `小雀` maps to `圆` (and rejects self `小雀` and rival `方`/`小燕`),
        //     and swapping 小雀<->小燕 flips `小雀` -> `方` automatically!
        assert!(
            !opening.qk_rooms.is_empty(),
            "expected passage-local PQ# directed QK 3x6 room"
        );
        let qk_que: Vec<String> = opening
            .query_qk_intersection(&["小雀"])
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert!(
            qk_que.contains(&"圆".to_string())
                && !qk_que.contains(&"小雀".to_string())
                && !qk_que.contains(&"方".to_string()),
            "PQ# QK 3x6 must map 小雀 -> 圆 without self/rival bleed, got {qk_que:?}"
        );
        let swapped = vec![
            "小燕在圆池边。".to_string(),
            "小雀在方池边。".to_string(),
        ];
        let open_swap = book.open(&train_h, &swapped, 31).unwrap();
        let qk_que_swap: Vec<String> = open_swap
            .query_qk_intersection(&["小雀"])
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert!(
            qk_que_swap.contains(&"方".to_string()) && !qk_que_swap.contains(&"圆".to_string()),
            "after swapping pools, PQ# QK 3x6 must flip 小雀 -> 方, got {qk_que_swap:?}"
        );

        // 2) Slot-attribute room PS# must place 小雀 and 小燕 antipodally (dot == -1.0)!
        let ps_actor = opening
            .meta
            .values()
            .find(|m| {
                m.label.starts_with("PS#")
                    && m.members.contains(&"小雀".to_string())
                    && m.members.contains(&"小燕".to_string())
            })
            .expect("expected passage slot-attribute room for 小雀/小燕");
        let v_que = opening.coords["小雀"]
            .iter()
            .find(|&&(s, _)| s == ps_actor.slot)
            .unwrap()
            .1;
        let v_yan = opening.coords["小燕"]
            .iter()
            .find(|&&(s, _)| s == ps_actor.slot)
            .unwrap()
            .1;
        assert!(
            (dot3(v_que, v_yan) + 1.0).abs() < 1e-6,
            "mutually exclusive slot fillers must be antipodal, got dot={}",
            dot3(v_que, v_yan)
        );

        // 3) Zero-hardcoding SO(3) Role Bridge connects {韩信, 刘邦} -> {小雀, 小燕} via (#, 在)!
        let bridge = opening
            .bridges
            .iter()
            .find(|b| {
                b.dst_slot == ps_actor.slot
                    && b.transferred.iter().any(|(w, _)| w == "韩信")
            })
            .expect("expected SO(3) role bridge transferring 韩信 into 小雀/小燕 slot");
        let (_, v_hx) = bridge.transferred.iter().find(|(w, _)| w == "韩信").unwrap();
        assert!((norm3(*v_hx) - 1.0).abs() < 1e-6);
        // Cross-slot rejection: 方/圆 belong to (在, 池), NOT (#, 在), so they must NOT bridge here!
        assert!(!bridge.transferred.iter().any(|(w, _)| w == "方" || w == "圆"));

        // 4) Closed-loop cross-domain sentence synthesis via SO(3) RoleBridge
        //    AND reverse-feedback lexicon refinement into Door 1 (Hippocampus)!
        let bridged_sentences = opening.synthesize_via_bridge(&passage, "韩信");
        assert!(
            bridged_sentences.contains(&"韩信在圆池边。".to_string()),
            "SO(3) role bridge must synthesize 「韩信在圆池边。」, got {:?}",
            bridged_sentences
        );
        assert!(
            opening.synthesize_via_bridge(&passage, "方").is_empty(),
            "cross-slot word 方 must not bridge into actor slot"
        );
        // Reverse feedback ("这个词该这样分") splits glued "在营中"/"在帐里" in Door 1,
        // letting Hippocampus's own template-free `speak_from_words` ALSO produce 「韩信在圆池边。」!
        let snap = HippocampusPrefix::capture(&train_h);
        train_h.feedback_split_word("在营中", &["在", "营中"]);
        train_h.feedback_split_word("在帐里", &["在", "帐里"]);
        train_h.feedback_confirm_word("小雀");
        train_h.feedback_confirm_word("小燕");
        assert_eq!(snap.verify(&train_h), Ok(0));
        train_h.ingest_stream(["韩信在营中。", "小雀在圆池边。", "小燕在方池边。"]);
        let generated = train_h
            .speak_from_words(&["韩信", "圆池边"])
            .expect("hippocampus must synthesize cross-domain sentence after split feedback");
        assert_eq!(
            generated.text, "韩信在圆池边。",
            "expected 「韩信在圆池边。」, got {}",
            generated.text
        );
    }

    /// Probe P8 (Composite-First QK 3x6):
    /// On a full 5-sentence parallel multi-hop passage (`换位`), Book::open must:
    /// 1) NOT shatter the passage into fragmented `PQ#0..PQ#4` scraps — build unified
    ///    Composite QK 3x6 branch rooms (`P#k`, `3x6·合QK`) + 1 Composite Contrast QK room (`PV#0`);
    /// 2) Bind BOTH 1-hop (`圆`) AND 2-hop (`踏板`/`降`) into `小雀`'s composite branch without
    ///    leaking rival branch (`小燕`/`方`/`水面`/`升高`) or neutral summary (`两只鸟`/`嘴`);
    /// 3) Repel rival 1-hop AND 2-hop words antipodally inside `PV#0` (`dot < -0.95`);
    /// 4) Automatically flip 1-hop AND 2-hop bindings when `小雀 <-> 小燕` swap pools!
    #[test]
    fn composite_first_qk_binds_multi_hop_branch_and_flips_cleanly_on_swap() {
        let mut h = memory(["韩信在营中。", "刘邦在营中。"].into_iter(), 31, None);
        for w in ["小雀", "小燕", "踏板", "水面"] {
            h.feedback_confirm_word(w);
        }
        let empty_brain = Brain {
            context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(
                &h,
            ),
            rooms: Vec::new(),
            links: Vec::new(),
            paths: BTreeMap::new(),
            biases: Vec::new(),
            changes: Vec::new(),
        };
        let book = Book::new(&h, &empty_brain, 31);

        let passage_a = vec![
            "小雀在圆池边。".to_string(),
            "小燕在方池边。".to_string(),
            "圆池边的踏板降了下去。".to_string(),
            "方池里的水面升高了。".to_string(),
            "两只鸟的嘴都碰到了水。".to_string(),
        ];
        let open_a = book.open(&h, &passage_a, 31).expect("open_a");

        // Zero fragmented PQ# scraps! Only clean composite P# (`3x6·合QK`) + PV# (`3x6·斥QK`).
        assert!(
            !open_a.meta.values().any(|m| m.label.starts_with("PQ#")),
            "composite-first v15 must not emit fragmented PQ# scraps: {:?}",
            open_a.meta.values().map(|m| (&m.label, &m.dim)).collect::<Vec<_>>()
        );
        let comp_p: Vec<&RoomInfo> = open_a
            .meta
            .values()
            .filter(|m| m.label.starts_with("P#"))
            .collect();
        assert!(
            comp_p.len() <= 3,
            "5-sentence passage must stay <= 3 composite branch rooms, got {:?}",
            comp_p
        );

        // Querying `小雀` across composite QK rooms must return BOTH 1-hop (`圆`) AND 2-hop (`踏板`)!
        let hits_a: Vec<String> = open_a
            .query_qk_intersection(&["小雀"])
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert!(
            hits_a.contains(&"圆".to_string())
                && hits_a.contains(&"踏板".to_string())
                && !hits_a.contains(&"方".to_string())
                && !hits_a.contains(&"水面".to_string())
                && !hits_a.contains(&"小燕".to_string()),
            "Composite QK must bind 小雀 -> 圆 + 踏板 (1-hop & 2-hop) with zero rival bleed, got {hits_a:?}"
        );

        // Composite Contrast QK room PV#0 must align 小雀 with 2-hop `踏板` (+1) and oppose 2-hop `水面` (-1)!
        let (_, pv_room) = open_a
            .qk_rooms
            .iter()
            .find(|(_, r)| r.label == "PV#0")
            .expect("expected composite contrast QK room PV#0");
        let q_que = unit3(pv_room.query_pos("小雀").expect("小雀 in PV#0"));
        let k_tb = unit3(pv_room.key_pos("踏板").expect("2-hop 踏板 in PV#0"));
        let k_sm = unit3(pv_room.key_pos("水面").expect("2-hop 水面 in PV#0"));
        assert!(
            dot3(q_que, k_tb) > 0.95 && dot3(q_que, k_sm) < -0.95,
            "PV#0 must align 小雀 with 2-hop 踏板 (+1) and oppose 2-hop 水面 (-1), got ({:.3}, {:.3})",
            dot3(q_que, k_tb),
            dot3(q_que, k_sm)
        );

        // Swap 小雀 <-> 小燕: composite 1-hop + 2-hop bindings must flip cleanly to `方` + `水面`!
        let passage_b = vec![
            "小燕在圆池边。".to_string(),
            "小雀在方池边。".to_string(),
            "圆池边的踏板降了下去。".to_string(),
            "方池里的水面升高了。".to_string(),
            "两只鸟的嘴都碰到了水。".to_string(),
        ];
        let open_b = book.open(&h, &passage_b, 31).expect("open_b");
        let hits_b: Vec<String> = open_b
            .query_qk_intersection(&["小雀"])
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert!(
            hits_b.contains(&"方".to_string())
                && hits_b.contains(&"水面".to_string())
                && !hits_b.contains(&"圆".to_string())
                && !hits_b.contains(&"踏板".to_string()),
            "After swap, Composite QK must flip 小雀 -> 方 + 水面, got {hits_b:?}"
        );
    }
}
