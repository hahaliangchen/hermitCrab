//! Bind new ground occurrences to their original spans. Addresses identify
//! evidence within one question only: no sentence, offset or word key is
//! retained in the learned 3x3 matrices.
use super::*;
use crate::math3d::{norm3, unit3};
use independent::{ActiveDVec, DualDynamicAttn};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Address {
    row: Option<usize>,
    start: usize,
    end: usize,
    slot: usize,
    ordinal: usize,
}

#[derive(Clone, Debug, Default)]
pub(in super::super) struct Evidence {
    seen: BTreeSet<Address>,
    overflow: BTreeMap<usize, usize>,
    // Keep separate occurrences even for the same channel and vector.
    atoms: Vec<(Address, usize, Vector)>,
}

impl Evidence {
    pub(in super::super) fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    pub(in super::super) fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Export newly uncovered split atoms `(row, start, end, slot, ordinal, channel, vector)`
    /// preserving the exact same-room occurrence `ordinal` so `RelationWorkbench` never merges
    /// distinct occurrences inside one room.
    pub(in super::super) fn newly_uncovered_atoms(
        &self,
    ) -> Vec<(Option<usize>, usize, usize, usize, usize, usize, Vector)> {
        self.atoms
            .iter()
            .map(|(a, ch, v)| (a.row, a.start, a.end, a.slot, a.ordinal, *ch, *v))
            .collect()
    }

    /// True when this evidence set holds the exact split-atom address and matching direction.
    pub(in super::super) fn contains_address(
        &self,
        row: Option<usize>,
        start: usize,
        end: usize,
        slot: usize,
        ordinal: usize,
        vector: Vector,
    ) -> bool {
        let vu = unit3(vector);
        self.atoms.iter().any(|(a, _, v)| {
            a.row == row
                && a.start == start
                && a.end == end
                && a.slot == slot
                && a.ordinal == ordinal
                && dot3(unit3(*v), vu) >= 0.95
        })
    }

    /// Distinct room slots introduced on the query side (`row == None`) by splitting.
    pub(in super::super) fn query_split_slots(&self) -> BTreeSet<usize> {
        self.atoms
            .iter()
            .filter(|(a, _, _)| a.row.is_none())
            .map(|(a, _, _)| a.slot)
            .collect()
    }

    pub(in super::super) fn rows_touched(&self) -> BTreeSet<Option<usize>> {
        self.atoms.iter().map(|(a, _, _)| a.row).collect()
    }

    pub(in super::super) fn merge_from(&mut self, other: Evidence) {
        for (addr, ch, v) in other.atoms {
            if self.seen.insert(addr) {
                self.atoms.push((addr, ch, v));
            }
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn push_static_for_test(
        &mut self,
        row: Option<usize>,
        start: usize,
        end: usize,
        slot: usize,
        ordinal: usize,
        channel: usize,
        vector: Vector,
    ) {
        let addr = Address {
            row,
            start,
            end,
            slot,
            ordinal,
        };
        if self.seen.insert(addr) {
            self.atoms.push((addr, channel, vector));
        }
    }

    fn observe<'a>(
        &mut self,
        row: Option<usize>,
        start: usize,
        word: &str,
        grounded: &[(usize, Vector)],
        info: impl Fn(usize) -> Option<&'a blocks::RoomInfo>,
        original: bool,
    ) {
        for (k, &(slot, vector)) in grounded.iter().enumerate() {
            let Some(ch) =
                independent::frontier_channel_for_room(slot, info(slot), &mut self.overflow)
            else {
                continue;
            };
            let ordinal = grounded[..k].iter().filter(|(s, _)| *s == slot).count();
            let address = Address {
                row,
                start,
                end: start + word.len(),
                slot,
                ordinal,
            };
            if crate::math3d::norm3(vector) > 1e-9 && self.seen.insert(address) && !original {
                self.atoms.push((address, ch, vector));
            }
        }
    }

    fn collect(
        &mut self,
        g: &Graph,
        r: &Reader,
        bank: &chunks::AbstractRelationBank,
        original: bool,
    ) {
        let all: Vec<usize> = (0..g.rows.len()).collect();
        self.collect_rows(g, r, bank, &all, true, original);
    }

    /// Sentence-local evidence collection: scans ONLY `allowed_rows` (and
    /// optionally the question) so unrelated sentences are never touched.
    fn collect_rows(
        &mut self,
        g: &Graph,
        r: &Reader,
        bank: &chunks::AbstractRelationBank,
        allowed_rows: &[usize],
        include_query: bool,
        original: bool,
    ) {
        let book = r.encoder.book.as_deref();
        let info = |id| {
            bank.room_meta
                .get(&id)
                .or_else(|| g.local_meta.get(&id))
                .or_else(|| book.and_then(|b| b.chunks.meta.get(&id)))
                .or_else(|| book.and_then(|b| b.meta.get(&id)))
        };
        let mut query_done = !include_query;
        for (i, row) in g.rows.iter().enumerate() {
            let row_allowed = allowed_rows.contains(&i);
            if !row_allowed && query_done {
                continue;
            }
            let Some(split) = row.iter().position(|t| t.text == "？") else {
                continue;
            };
            if !query_done {
                let mut start = 0;
                for t in &row[..split] {
                    self.observe(None, start, &t.text, &t.grounded, info, original);
                    start += t.text.len();
                }
                query_done = true;
            }
            if row_allowed {
                let mut start = 0;
                for t in &row[split + 1..] {
                    self.observe(Some(i), start, &t.text, &t.grounded, info, original);
                    start += t.text.len();
                }
            }
        }
    }

    pub(in super::super) fn extend(
        &self,
        query: &ActiveDVec,
        sentences: &[ActiveDVec],
    ) -> (ActiveDVec, Vec<ActiveDVec>) {
        let lift = |v: &ActiveDVec| ActiveDVec {
            channels: v
                .channels
                .iter()
                .map(|(&ch, xs)| (2 * ch, xs.clone()))
                .collect(),
            lex_seq: v.lex_seq.clone(),
            max_channel: (2 * v.max_channel).saturating_sub(1),
        };
        let mut q = lift(query);
        let mut ss: Vec<_> = sentences.iter().map(lift).collect();
        for &(addr, ch, v) in &self.atoms {
            let target = match addr.row {
                None => &mut q,
                Some(i) => &mut ss[i],
            };
            target.push(2 * ch + 1, v);
        }
        (q, ss)
    }

    // Same ordering as additions(): query, sentence, channel, occurrence.
    #[cfg(test)]
    pub(in super::super) fn origins(
        &self,
    ) -> Vec<(Option<usize>, usize, usize, usize, usize, usize, Vector)> {
        let mut origins: Vec<_> = self
            .atoms
            .iter()
            .map(|(a, ch, v)| (a.row, a.start, a.end, a.slot, a.ordinal, 2 * ch + 1, *v))
            .collect();
        origins.sort_by_key(|x| (x.0, x.5));
        origins
    }

    #[cfg(test)]
    pub(in super::super) fn additions(&self, n: usize) -> (ActiveDVec, Vec<ActiveDVec>) {
        self.extend(&ActiveDVec::default(), &vec![ActiveDVec::default(); n])
    }
}

/// Cross-round memoization cache for sentence-local split graphs in directed reread, keyed by
/// `(depth, nominated_rows, cut_keys, expand_q)` and stored inside `ExplorationState` so
/// pause/resume remains bit-exact (B60).
#[derive(Clone, Debug, Default)]
pub(in super::super) struct SplitCache(
    BTreeMap<(usize, Vec<usize>, Vec<String>, bool), Vec<(Address, usize, Vector)>>,
);

impl Detail {
    pub(in super::super) fn discover(
        r: &Reader,
        text: &[String],
        q: &str,
        g: &Graph,
        bank: &chunks::AbstractRelationBank,
        disputed: &[bool],
        stats: &mut Stats,
        class: Option<&known::Classroom>,
    ) -> Result<Evidence> {
        stats.requested += 1;
        let opening = r.open(text);
        let view = opening.as_ref();
        let lex = view.map_or(&r.memory.lexicon, |v| v.lexicon(&r.memory.lexicon));
        let mut layout = Layout::new(lex, text, q);
        let mut evidence = Evidence::default();
        let mut depth = 0;
        loop {
            let cuts = layout.differences(lex, disputed);
            if cuts.is_empty() {
                break;
            }
            let Some(next) = layout.expand(&cuts) else {
                stats.full += 1;
                break;
            };
            if depth == 0 {
                evidence.collect(g, r, bank, true);
                stats.opened += 1;
            }
            depth += 1;
            stats.passes += 1;
            stats.splits += cuts.len();
            layout = next;
            let mut graph = layout.graph(r, text, q, view, class)?;
            graph.apply_abstract(bank, r.encoder.book.as_deref());
            let before = evidence.atoms.len();
            evidence.collect(&graph, r, bank, false);
            let added = &evidence.atoms[before..];
            stats.atoms += added.len();
            if r.verbose {
                println!("关系重读 {q} 层 {depth} 拆分 {cuts:?} 新增 {}", added.len());
                for (a, ch, _) in added {
                    println!(
                        "  关系原子 {:?} 字节 {}..{} 房 {} 同房序号 {} 通道 {}",
                        a.row, a.start, a.end, a.slot, a.ordinal, ch
                    );
                }
            }
        }
        Ok(evidence)
    }

    /// Helper to build a direct `slot -> (RoomInfo, QkRoom3x6)` index ONCE per passage,
    /// avoiding repeated full scans over `open.qk_rooms` across rounds or hops.
    pub(in super::super) fn index_qk_rooms(
        opening: Option<&blocks::Opening>,
    ) -> BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)> {
        opening
            .map(|open| {
                open.qk_rooms
                    .iter()
                    .filter_map(|(slot, room)| open.meta.get(slot).map(|m| (*slot, (m, room))))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Matrix-driven directed evidence discovery (P0 strict physical & span-bound gate):
    /// 1. Uses a pre-built `qk_index` (no per-round scan over all rooms) and physically
    ///    queries ONLY the candidate's bound slots (`target_slot`, `via_slot`, `root_slot`,
    ///    and rooms attached to the 3 bound tokens).
    /// 2. Separates actual `physical_qk_reads` (real QK room reads) from non-QK slot probes.
    /// 3. Removes literal text-equality shortcuts (`rt.text == vt.text`): every hop requires
    ///    genuine geometric/room evidence (DirectedQkRoom, SharedPriorBinding, or SplitSharedRoom).
    /// 4. Binds split evidence strictly to the candidate tokens' exact UTF-8 byte spans, NOT
    ///    anywhere else in the sentence.
    /// 5. Clean boundary: `MaterialOnly` requires genuinely newly uncovered split atoms;
    ///    missing a hop with zero new material returns `Insufficient` (retaining `hop1_verified`
    ///    so callers suspend only the unestablished edge, not the target atom).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn discover_directed(
        r: &Reader,
        text: &[String],
        q: &str,
        g: &Graph,
        opening: Option<&blocks::Opening>,
        qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
        bank: &chunks::AbstractRelationBank,
        candidates: &[DirectedCandidate],
        verified: &[VerifiedSignature],
        stats: &mut Stats,
        class: Option<&known::Classroom>,
    ) -> Result<DirectedOutcome> {
        Self::discover_directed_with_prior(
            r, text, q, g, opening, qk_index, bank, candidates, verified, None, stats, class,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn discover_directed_with_prior(
        r: &Reader,
        text: &[String],
        q: &str,
        g: &Graph,
        opening: Option<&blocks::Opening>,
        qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
        bank: &chunks::AbstractRelationBank,
        candidates: &[DirectedCandidate],
        verified: &[VerifiedSignature],
        prior_evidence: Option<&Evidence>,
        stats: &mut Stats,
        class: Option<&known::Classroom>,
    ) -> Result<DirectedOutcome> {
        let mut local_cache = SplitCache::default();
        Self::discover_directed_with_cache(
            r,
            text,
            q,
            g,
            opening,
            qk_index,
            bank,
            candidates,
            verified,
            prior_evidence,
            &mut local_cache,
            stats,
            class,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn discover_directed_with_cache(
        r: &Reader,
        text: &[String],
        q: &str,
        g: &Graph,
        opening: Option<&blocks::Opening>,
        qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
        bank: &chunks::AbstractRelationBank,
        candidates: &[DirectedCandidate],
        verified: &[VerifiedSignature],
        prior_evidence: Option<&Evidence>,
        split_cache: &mut SplitCache,
        stats: &mut Stats,
        class: Option<&known::Classroom>,
    ) -> Result<DirectedOutcome> {
        stats.directed_requested += 1;
        let lex = opening.map_or(&r.memory.lexicon, |v| v.lexicon(&r.memory.lexicon));
        let mut base_evidence = Evidence::default();
        base_evidence.collect(g, r, bank, true);
        let mut evidence = base_evidence.clone();
        // Reuse persistent split-graph cache per `(depth, nominated_rows, cut_keys, expand_q)` so
        // graph building runs once while EVERY candidate still checks its own byte-span
        // bindings independently (100% candidate-order independent!).
        let split_cache = &mut split_cache.0;
        let mut visits = Vec::with_capacity(candidates.len());
        let mut all_physical_visits: Vec<PhysicalVisit> = Vec::new();
        let mut physical_qk_reads = 0usize;

        let lookup_token_and_span =
            |row: Option<usize>, at: usize| lookup_token_and_span_on(g, row, at);

        let spans_overlap = |a_start: usize, a_end: usize, b_start: usize, b_end: usize| -> bool {
            a_start < b_end && a_end > b_start
        };

        // Strictly geometric/room-bound shared prior or room check — NO literal string equality!
        let shared_prior_or_room = shared_prior_or_room_tok;

        for (candidate_index, cand) in candidates.iter().enumerate() {
            stats.directed_visits += 1;
            let mut cand_visits: Vec<PhysicalVisit> = Vec::new();
            let mut cand_qk_reads = 0usize;
            let mut log_visit = |slot: usize, row: usize, at: usize, kind: &'static str, is_qk: bool| {
                let pv = PhysicalVisit {
                    slot,
                    row,
                    at,
                    kind,
                    is_qk_room: is_qk,
                };
                if is_qk {
                    cand_qk_reads += 1;
                    physical_qk_reads += 1;
                }
                cand_visits.push(pv);
                all_physical_visits.push(pv);
            };

            // 1. Redundancy / pseudo-independence check against already verified paths.
            //    Includes exact `via_at`, `target_at`, AND same-room occurrence `ordinal` so
            //    two distinct occurrences inside the same room at the same token are NEVER
            //    silently merged as duplicates!
            if let Some(verified_index) = verified.iter().position(|v| {
                v.root_at == cand.root_at
                    && v.root_ordinal == cand.root_ordinal
                    && v.via_row == cand.via_row
                    && v.via_at == cand.via_at
                    && v.via_slot == cand.via_slot
                    && v.via_ordinal == cand.via_ordinal
                    && v.target_row == cand.target_row
                    && v.target_at == cand.target_at
                    && v.target_slot == cand.target_slot
                    && v.target_ordinal == cand.target_ordinal
            }) {
                visits.push(VisitRecord {
                    candidate_index,
                    visited_room: cand.target_slot,
                    visited_row: cand.target_row,
                    visited_at: cand.target_at,
                    via_room: cand.via_slot,
                    via_row: cand.via_row,
                    via_at: cand.via_at,
                    root_at: cand.root_at,
                    verdict: Verdict::Duplicate { verified_index },
                    dir_align: dot3(unit3(cand.direction), unit3(cand.target_vector)),
                    physical_qk_reads: cand_qk_reads,
                    physical_visits: cand_visits,
                    split_cuts: vec![],
                    added_atoms: 0,
                });
                continue;
            }

            let root_info = lookup_token_and_span(None, cand.root_at);
            let via_info = lookup_token_and_span(Some(cand.via_row), cand.via_at);
            let target_info = lookup_token_and_span(Some(cand.target_row), cand.target_at);
            let root_tok = root_info.map(|x| x.0);
            let via_tok = via_info.map(|x| x.0);
            let target_tok = target_info.map(|x| x.0);

            // 2. Build physically bound slot order strictly driven by this candidate.
            let mut bound_slots: Vec<(usize, usize, usize, &'static str)> = Vec::new();
            let mut push_slot = |slot: usize, row: usize, at: usize, kind: &'static str| {
                if !bound_slots.iter().any(|(s, _, _, _)| *s == slot) {
                    bound_slots.push((slot, row, at, kind));
                }
            };
            push_slot(cand.target_slot, cand.target_row, cand.target_at, "target_slot");
            push_slot(cand.via_slot, cand.via_row, cand.via_at, "via_slot");
            push_slot(cand.root_slot, cand.via_row, cand.root_at, "root_slot");
            if let Some(t) = target_tok {
                for &(s, _) in &t.grounded {
                    push_slot(s, cand.target_row, cand.target_at, "target_attached");
                }
            }
            if let Some(t) = via_tok {
                for &(s, _) in &t.grounded {
                    push_slot(s, cand.via_row, cand.via_at, "via_attached");
                }
            }
            if let Some(t) = root_tok {
                for &(s, _) in &t.grounded {
                    push_slot(s, cand.via_row, cand.root_at, "root_attached");
                }
            }

            // 3. Physically inspect ONLY bound slots for conflicts and directed QK support.
            //    Distinguish conflict scope precisely: Hop-1 (`RootVia`) and `EdgeDirection`
            //    falsify ONLY this directed edge and NEVER refute `target` itself!
            let dir_align = dot3(unit3(cand.direction), unit3(cand.target_vector));
            let mut root_target_conflict: Option<(&'static str, usize)> = None;
            let mut root_via_conflict: Option<(&'static str, usize)> = None;
            let mut via_target_conflict: Option<(&'static str, usize)> = None;
            let mut root_via_ev: Option<EvidenceSource> = None;
            let mut via_target_ev: Option<EvidenceSource> = None;

            if dir_align > -0.25 {
                for &(slot, row, at, kind) in &bound_slots {
                    let Some(&(meta, room)) = qk_index.get(&slot) else {
                        // Never record non-existent / non-QK slots as physical QK room visits.
                        continue;
                    };
                    log_visit(slot, row, at, kind, true);
                    if meta.label.starts_with("PV#") {
                        if let (Some(qp), Some(kp)) = (
                            room.query_pos(&cand.root_word),
                            room.key_pos(&cand.target_word),
                        ) {
                            if dot3(qp, kp) <= -0.5 {
                                root_target_conflict = Some(("pv_root_target_antipodal", slot));
                                break;
                            }
                        }
                        if let (Some(qp), Some(kp)) = (
                            room.query_pos(&cand.root_word),
                            room.key_pos(&cand.via_word),
                        ) {
                            if dot3(qp, kp) <= -0.5 {
                                root_via_conflict = Some(("pv_root_via_antipodal", slot));
                                break;
                            }
                            if dot3(qp, kp) >= 0.65 && root_via_ev.is_none() {
                                root_via_ev = Some(EvidenceSource::DirectedQkRoom);
                            }
                        }
                        if via_target_conflict.is_none() {
                            if let (Some(vk), Some(tk)) = (
                                room.key_pos(&cand.via_word),
                                room.key_pos(&cand.target_word),
                            ) {
                                if dot3(vk, tk) <= -0.5 {
                                    // Do NOT break yet: inspect remaining bound slots so any
                                    // Hop-1 `pv_root_via_antipodal` overrides Hop-2!
                                    via_target_conflict = Some(("pv_via_target_antipodal", slot));
                                }
                            }
                        }
                    } else if meta.label.starts_with("P#") {
                        if let (Some(qp), Some(kp)) = (
                            room.query_pos(&cand.root_word),
                            room.key_pos(&cand.via_word),
                        ) {
                            let d = dot3(qp, kp);
                            if d <= -0.35 && root_via_conflict.is_none() {
                                root_via_conflict = Some(("qk_root_via_conflict", slot));
                                break;
                            }
                            if d >= 0.45 && norm3(sub3(qp, kp)) <= 1.05 {
                                root_via_ev = Some(EvidenceSource::DirectedQkRoom);
                            }
                        }
                        if let (Some(qp), Some(kp)) = (
                            room.query_pos(&cand.via_word),
                            room.key_pos(&cand.target_word),
                        ) {
                            let d = dot3(qp, kp);
                            if d <= -0.35 && via_target_conflict.is_none() {
                                via_target_conflict = Some(("qk_via_target_conflict", slot));
                            }
                            if d >= 0.45 && norm3(sub3(qp, kp)) <= 1.05 {
                                via_target_ev = Some(EvidenceSource::DirectedQkRoom);
                            }
                        }
                    }
                }
            }

            let conflict: Option<(&'static str, usize, ConflictScope, bool, bool)> = if dir_align <= -0.25 {
                Some(("direction_reversed", cand.target_slot, ConflictScope::EdgeDirection, false, false))
            } else if let Some((reason, room)) = root_target_conflict {
                Some((reason, room, ConflictScope::RootTarget, true, true))
            } else if let Some((reason, room)) = root_via_conflict {
                // Hop-1 (`root -> via`) failed: does NOT refute `target` itself!
                Some((reason, room, ConflictScope::RootVia, false, false))
            } else if let Some((reason, room)) = via_target_conflict {
                // Hop-2 (`via -> target`) records whether `root -> via` was already verified
                // (`via_is_verified_premise` or `DirectedQkRoom`) separately from raw shared-room
                // co-occurrence so `finalize_exploration` can verify actual initial-support scope
                // before dropping any initially selected sentence!
                let via_verified = cand.via_is_verified_premise || root_via_ev.is_some();
                let root_via_supported = via_verified
                    || matches!((root_tok, via_tok), (Some(rt), Some(vt)) if shared_prior_or_room(rt, vt));
                Some((reason, room, ConflictScope::ViaTarget, root_via_supported, via_verified))
            } else {
                None
            };

            if let Some((reason, room, scope, refutes_target, via_verified)) = conflict {
                visits.push(VisitRecord {
                    candidate_index,
                    visited_room: cand.target_slot,
                    visited_row: cand.target_row,
                    visited_at: cand.target_at,
                    via_room: cand.via_slot,
                    via_row: cand.via_row,
                    via_at: cand.via_at,
                    root_at: cand.root_at,
                    verdict: Verdict::Conflict {
                        reason,
                        room,
                        scope,
                        refutes_target,
                        via_verified,
                    },
                    dir_align,
                    physical_qk_reads: cand_qk_reads,
                    physical_visits: cand_visits,
                    split_cuts: vec![],
                    added_atoms: 0,
                });
                continue;
            }

            // 4. Verified premise chain (for derived / higher / consolidated workbench premises)
            //    or shared prior / room binding check (strictly geometric, ZERO string-equality shortcut!).
            if root_via_ev.is_none() && cand.via_is_verified_premise {
                root_via_ev = Some(EvidenceSource::VerifiedPremiseChain);
            }
            if root_via_ev.is_none() {
                if let (Some(rt), Some(vt)) = (root_tok, via_tok) {
                    if shared_prior_or_room(rt, vt) {
                        root_via_ev = Some(EvidenceSource::SharedPriorBinding);
                    }
                }
            }
            if via_target_ev.is_none() {
                if let (Some(vt), Some(tt)) = (via_tok, target_tok) {
                    if shared_prior_or_room(vt, tt) {
                        via_target_ev = Some(EvidenceSource::SharedPriorBinding);
                    }
                }
            }

            // 4b. Check previously uncovered workbench split atoms (enables active wakeup of
            //     suspended edges after an earlier round uncovered the missing bridge!).
            if let Some(prev) = prior_evidence {
                if root_via_ev.is_none() {
                    if let (Some((_, rs, re)), Some((_, vs, ve))) = (root_info, via_info) {
                        let linked_rv = prev.atoms.iter().any(|(a_q, _, v_q)| {
                            a_q.row.is_none()
                                && !chunks::is_abstract_slot(a_q.slot)
                                && spans_overlap(a_q.start, a_q.end, rs, re)
                                && (prev.atoms.iter().any(|(a_v, _, v_v)| {
                                    a_v.row == Some(cand.via_row)
                                        && spans_overlap(a_v.start, a_v.end, vs, ve)
                                        && a_v.slot == a_q.slot
                                        && dot3(unit3(*v_q), unit3(*v_v)) >= 0.55
                                }) || via_tok.is_some_and(|vt| {
                                    vt.grounded.iter().any(|&(sv, vv)| {
                                        sv == a_q.slot && dot3(unit3(*v_q), unit3(vv)) >= 0.55
                                    })
                                }))
                        });
                        if linked_rv {
                            root_via_ev = Some(EvidenceSource::SplitSharedRoom);
                        }
                    }
                }
                if via_target_ev.is_none() {
                    if let (Some((_, vs, ve)), Some((_, ts, te))) = (via_info, target_info) {
                        let linked_vt = prev.atoms.iter().any(|(a_t, _, v_t)| {
                            a_t.row == Some(cand.target_row)
                                && !chunks::is_abstract_slot(a_t.slot)
                                && spans_overlap(a_t.start, a_t.end, ts, te)
                                && (prev.atoms.iter().any(|(a_v, _, v_v)| {
                                    a_v.row == Some(cand.via_row)
                                        && spans_overlap(a_v.start, a_v.end, vs, ve)
                                        && a_v.slot == a_t.slot
                                        && dot3(unit3(*v_v), unit3(*v_t)) >= 0.55
                                }) || via_tok.is_some_and(|vt| {
                                    vt.grounded.iter().any(|&(sv, vv)| {
                                        sv == a_t.slot && dot3(unit3(vv), unit3(*v_t)) >= 0.55
                                    })
                                }))
                        });
                        if linked_vt {
                            via_target_ev = Some(EvidenceSource::SplitSharedRoom);
                        }
                    }
                }
            }

            // 5. Sentence-local sub-word splitting ONLY when at least one hop still lacks evidence
            //    (B60), restricted to `[cand.via_row, cand.target_row]`, with SplitSharedRoom
            //    strictly bound to the candidate tokens' exact byte spans!
            let mut split_cuts = Vec::new();
            let mut cand_split_seen = BTreeSet::<Address>::new();
            let mut cand_split_atoms: Vec<(Address, usize, Vector)> = Vec::new();
            if root_via_ev.is_none() || via_target_ev.is_none() {
            let mut layout = Layout::new(lex, text, q);
            let mut nominated_rows = vec![cand.via_row];
            if cand.target_row != cand.via_row {
                nominated_rows.push(cand.target_row);
            }
            nominated_rows.sort_unstable();
            let focus = [
                cand.root_word.as_str(),
                cand.via_word.as_str(),
                cand.target_word.as_str(),
            ];
            let mut depth = 0usize;
            while depth < 3 {
                let cuts = layout.differences_targeted(lex, &nominated_rows, &focus);
                if cuts.is_empty() {
                    break;
                }
                let expand_q = layout.question.iter().any(|w| cuts.contains_key(w));
                let Some(next) = layout.expand_rows(&cuts, &nominated_rows, expand_q) else {
                    stats.full += 1;
                    break;
                };
                depth += 1;
                for parent in cuts.keys() {
                    split_cuts.push(parent.clone());
                }
                layout = next;
                let sig: Vec<String> = cuts.keys().cloned().collect();
                let cache_key = (depth, nominated_rows.clone(), sig, expand_q);
                let cached_atoms = if let Some(cached) = split_cache.get(&cache_key) {
                    cached
                } else {
                    stats.directed_splits += cuts.len();
                    let expanded_graph = layout.graph(r, text, q, opening, class)?;
                    let mut local_ev = base_evidence.clone();
                    local_ev.collect_rows(
                        &expanded_graph,
                        r,
                        bank,
                        &nominated_rows,
                        expand_q,
                        false,
                    );
                    let newly_found: Vec<(Address, usize, Vector)> = local_ev
                        .atoms
                        .into_iter()
                        .filter(|(addr, _, _)| !chunks::is_abstract_slot(addr.slot))
                        .collect();
                    split_cache.entry(cache_key).or_insert(newly_found)
                };
                for &(addr, ch, vec) in cached_atoms {
                    if prior_evidence.is_none_or(|pe| !pe.seen.contains(&addr))
                        && evidence.seen.insert(addr)
                    {
                        evidence.atoms.push((addr, ch, vec));
                        stats.directed_atoms += 1;
                    }
                    if cand_split_seen.insert(addr) {
                        cand_split_atoms.push((addr, ch, vec));
                    }
                }
                // Always verify THIS candidate's exact byte-span bindings against the cached
                // split atoms, completely independent of candidate evaluation order!
                if root_via_ev.is_none() {
                    if let (Some((_, rs, re)), Some((_, vs, ve))) = (root_info, via_info) {
                        let linked_rv = cand_split_atoms.iter().any(|(a_q, _, v_q)| {
                            a_q.row.is_none()
                                && !chunks::is_abstract_slot(a_q.slot)
                                && spans_overlap(a_q.start, a_q.end, rs, re)
                                && (cand_split_atoms.iter().any(|(a_v, _, v_v)| {
                                    a_v.row == Some(cand.via_row)
                                        && spans_overlap(a_v.start, a_v.end, vs, ve)
                                        && a_v.slot == a_q.slot
                                        && dot3(unit3(*v_q), unit3(*v_v)) >= 0.55
                                }) || via_tok.is_some_and(|vt| {
                                    vt.grounded.iter().any(|&(sv, vv)| {
                                        sv == a_q.slot && dot3(unit3(*v_q), unit3(vv)) >= 0.55
                                    })
                                }))
                        });
                        if linked_rv {
                            root_via_ev = Some(EvidenceSource::SplitSharedRoom);
                        }
                    }
                }
                if via_target_ev.is_none() {
                    if let (Some((_, vs, ve)), Some((_, ts, te))) = (via_info, target_info) {
                        let linked_vt = cand_split_atoms.iter().any(|(a_t, _, v_t)| {
                            a_t.row == Some(cand.target_row)
                                && !chunks::is_abstract_slot(a_t.slot)
                                && spans_overlap(a_t.start, a_t.end, ts, te)
                                && (cand_split_atoms.iter().any(|(a_v, _, v_v)| {
                                    a_v.row == Some(cand.via_row)
                                        && spans_overlap(a_v.start, a_v.end, vs, ve)
                                        && a_v.slot == a_t.slot
                                        && dot3(unit3(*v_v), unit3(*v_t)) >= 0.55
                                }) || via_tok.is_some_and(|vt| {
                                    vt.grounded.iter().any(|&(sv, vv)| {
                                        sv == a_t.slot && dot3(unit3(vv), unit3(*v_t)) >= 0.55
                                    })
                                }))
                        });
                        if linked_vt {
                            via_target_ev = Some(EvidenceSource::SplitSharedRoom);
                        }
                    }
                }
                if root_via_ev.is_some() && via_target_ev.is_some() {
                    break;
                }
            }
            }
            let added_atoms = cand_split_atoms
                .iter()
                .filter(|(a, _, _)| prior_evidence.is_none_or(|pe| !pe.seen.contains(a)))
                .count();
            let prior_on_target_span = prior_evidence
                .zip(target_info)
                .map_or(0, |(prev, (_, ts, te))| {
                    prev.atoms
                        .iter()
                        .filter(|(a, _, _)| {
                            a.row == Some(cand.target_row) && spans_overlap(a.start, a.end, ts, te)
                        })
                        .count()
                });
            let added_on_target_span = target_info.map_or(0, |(_, ts, te)| {
                cand_split_atoms
                    .iter()
                    .filter(|(a, _, _)| {
                        a.row == Some(cand.target_row) && spans_overlap(a.start, a.end, ts, te)
                    })
                    .count()
            }) + prior_on_target_span;

            // 6. Strict P0 verdict with clean MaterialOnly vs Insufficient boundary:
            //    - Verified: BOTH hops verified + dir_align >= 0.35 + zero conflict.
            //    - MaterialOnly: genuinely NEW split atoms were uncovered (added_atoms > 0),
            //      not yet proving both bound hops.
            //    - Insufficient: zero new split atoms and at least one hop lacks evidence
            //      (records `hop1_verified` so Hop 1 stays valid while ONLY this unestablished
            //      2-hop edge is suspended).
            let verdict = match (root_via_ev, via_target_ev) {
                (Some(rv), Some(vt)) if dir_align >= 0.35 => Verdict::Verified {
                    root_via_evidence: rv,
                    via_target_evidence: vt,
                    atoms_added_on_binding: added_on_target_span,
                    dir_align_milli: (dir_align * 1000.0).round() as i32,
                },
                (rv, vt) if added_atoms > 0 => {
                    let missing_link = if rv.is_none() && vt.is_none() {
                        "split_unlinked_to_binding"
                    } else if rv.is_none() {
                        "missing_root_via_binding"
                    } else if vt.is_none() {
                        "missing_via_target_binding"
                    } else {
                        "weak_direction_alignment"
                    };
                    Verdict::MaterialOnly {
                        atoms_added: added_atoms,
                        missing_link: missing_link.to_owned(),
                    }
                }
                (rv, vt) => {
                    let missing_hop = if rv.is_none() && vt.is_none() {
                        "missing_both_hops"
                    } else if rv.is_none() {
                        "missing_root_via"
                    } else if vt.is_none() {
                        "missing_via_target"
                    } else {
                        "weak_direction_alignment"
                    };
                    Verdict::Insufficient {
                        hop1_verified: rv.is_some(),
                        missing_premise: format!(
                            "{missing_hop}:{}(S{}@{})->{}(S{}@{})@slot{}",
                            cand.via_word,
                            cand.via_row + 1,
                            cand.via_at,
                            cand.target_word,
                            cand.target_row + 1,
                            cand.target_at,
                            cand.target_slot
                        ),
                    }
                }
            };

            visits.push(VisitRecord {
                candidate_index,
                visited_room: cand.target_slot,
                visited_row: cand.target_row,
                visited_at: cand.target_at,
                via_room: cand.via_slot,
                via_row: cand.via_row,
                via_at: cand.via_at,
                root_at: cand.root_at,
                verdict,
                dir_align,
                physical_qk_reads: cand_qk_reads,
                physical_visits: cand_visits,
                split_cuts,
                added_atoms,
            });
        }

        let first_real = all_physical_visits.first();
        let first_visited_room = first_real.map(|v| v.slot);
        let first_visited_position = first_real.map(|v| (v.row, v.at));

        Ok(DirectedOutcome {
            first_visited_room,
            first_visited_position,
            physical_qk_reads,
            physical_visits_total: all_physical_visits.len(),
            visits,
            evidence,
        })
    }

    pub(in super::super) fn fit_relations(
        &mut self,
        reader: &Reader,
        read: &Lessons,
        train: &[[String; 3]],
        lessons: &[Lesson],
        bank: &chunks::AbstractRelationBank,
        upper: &Field,
        middle: Option<&Field>,
        dual: &DualDynamicAttn,
        packed: &[TrainingPassage],
    ) -> Result<()> {
        let mut model = dual.with_relation_ports();
        let mut errors = Vec::new();
        let mut views = Vec::new();
        let mut stats = Stats::default();
        for (([title, q, _], lesson), (base, _, query, sentences, truth)) in
            train.iter().zip(lessons).zip(packed)
        {
            let g = &lesson.graph;
            let initial: Vec<_> = dual
                .forward_passage(base, query, sentences)
                .3
                .iter()
                .map(|&v| v > 0.5)
                .collect();
            let demands = g.compile(upper);
            let mut cost = Cost::default();
            let (_, bottom) = sparse_read(reader, g, middle, &demands, &mut cost);
            let disputed = disputed_rows(reader, g, &initial, &demands, &bottom, &mut cost);
            // Keep the exact exam view as a guard. Even a solved question
            // can teach another path when private positional shortcuts are
            // withdrawn. Never pass the key to discovery or the split policy.
            let all = vec![true; truth.len()];
            let live = disputed.contains(&true);
            let evidence = if live {
                Self::discover(
                    reader,
                    &read[title],
                    q,
                    g,
                    bank,
                    &disputed,
                    &mut stats,
                    None,
                )?
            } else {
                Evidence::default()
            };
            let actual = evidence.extend(query, sentences);
            if !evidence.is_empty() && disputed != all {
                views.push((base, actual.0.clone(), actual.1.clone(), truth, None, true));
            }
            let add = if disputed == all {
                evidence
            } else {
                Self::discover(reader, &read[title], q, g, bank, &all, &mut stats, None)?
            };
            let low = g.lower(&reader.switch);
            let alternative = (0..low.len())
                .map(|i| {
                    let row = g.enrich(&g.incoming(&low, middle, i), i);
                    independent::score_without_shortcuts(upper, &row).unwrap_or(base[i])
                })
                .collect::<Vec<_>>();
            errors.push(Trace {
                base,
                truth,
                live,
                actual,
                intact: Evidence::default().extend(query, sentences),
                alternate: alternative.clone(),
            });
            if !add.is_empty() {
                let (qv, ss) = add.extend(query, sentences);
                views.push((base, qv, ss, truth, Some(alternative), disputed == all));
            }
        }
        // The live route and the transfer exercise have different targets
        // for optimization. Never let an auxiliary view veto an improvement
        // on the real path, or undo a verified decision on it.
        for transfer in [false, true] {
            let check = |m: &DualDynamicAttn| {
                let mut result = Check {
                    lower: vec![],
                    upper: vec![],
                    loss: 0.,
                };
                for (base, q, ss, truth, alternative, live) in &views {
                    if *live {
                        let y = m.forward_passage(base, q, ss).3;
                        for (&s, &label) in y.iter().zip(truth.iter()) {
                            result.upper.push((s > 0.5) == label);
                            if !transfer {
                                result.loss += 0.5 * (s - f64::from(label)).powi(2);
                            }
                        }
                    }
                    if transfer {
                        if let Some(input) = alternative {
                            let y = m.forward_passage(input, q, ss).3;
                            for (&s, &label) in y.iter().zip(truth.iter()) {
                                result.loss += 0.5 * (s - f64::from(label)).powi(2);
                            }
                        }
                    }
                }
                result
            };
            let mut before = check(&model);
            let initial_loss = before.loss;
            let mut accepted = 0;
            for (base, q, ss, truth, alt, live) in &views {
                let input = if transfer {
                    let Some(a) = alt else { continue };
                    a.as_slice()
                } else if *live {
                    base.as_slice()
                } else {
                    continue;
                };
                // Process one question at a time. Stop on closure or
                // when no positive step reduces the whole-question loss.
                loop {
                    let y = model.forward_passage(input, q, ss).3;
                    if y.iter().zip(truth.iter()).all(|(&s, &t)| (s > 0.5) == t) {
                        break;
                    }
                    let loss = |scores: &[f64]| {
                        scores
                            .iter()
                            .zip(truth.iter())
                            .map(|(&s, &t)| 0.5 * (s - f64::from(t)).powi(2))
                            .sum::<f64>()
                    };
                    let local = loss(&y);
                    let step = known::backtrack(|rate| {
                        let mut trial = model.clone();
                        trial.step_relations(input, q, ss, truth, rate);
                        if loss(&trial.forward_passage(input, q, ss).3) >= local {
                            return false;
                        }
                        let after = check(&trial);
                        if !after.preserves(&before) {
                            return false;
                        }
                        before = after;
                        model = trial;
                        accepted += 1;
                        true
                    });
                    if step == 0. || transfer {
                        break;
                    }
                }
            }
            println!(
                "关系反哺 {} 训练视图 {} 新原子 {} 接受更新 {} 整题损失 {:.6} -> {:.6}",
                if transfer { "遮捷径" } else { "原题" },
                views
                    .iter()
                    .filter(|v| if transfer { v.4.is_some() } else { v.5 })
                    .count(),
                stats.atoms,
                accepted,
                initial_loss,
                before.loss
            );
        }
        learn_mistakes(&mut model, &errors);
        self.relations = Some(model);
        Ok(())
    }
}

// Temporary training-only views. The intact path exposes mistakes even
// if positive evidence already fixed them. Actual rereads guard the fix.
struct Trace<'a> {
    base: &'a [f64],
    truth: &'a [bool],
    live: bool,
    actual: (ActiveDVec, Vec<ActiveDVec>),
    intact: (ActiveDVec, Vec<ActiveDVec>),
    alternate: Vec<f64>,
}

fn squared_loss(y: &[f64], truth: &[bool]) -> f64 {
    y.iter()
        .zip(truth)
        .map(|(&v, &t)| 0.5 * (v - f64::from(t)).powi(2))
        .sum()
}

fn learn_mistakes(model: &mut DualDynamicAttn, traces: &[Trace<'_>]) {
    let verify = |m: &DualDynamicAttn| {
        let mut check = Check {
            lower: vec![],
            upper: vec![],
            loss: 0.,
        };
        for case in traces {
            if !case.live {
                continue;
            }
            let (q, ss) = &case.actual;
            let y = m.forward_passage(case.base, q, ss).3;
            check.loss += squared_loss(&y, case.truth);
            check
                .upper
                .extend(y.iter().zip(case.truth).map(|(&s, &t)| (s > 0.5) == t));
        }
        check
    };
    let mut guard = verify(model);
    let original = guard.loss;
    let mut promoted = [0usize; 2];
    let mut attempted = [0usize; 2];
    for alt in [false, true] {
        for case in traces {
            let (q, ss) = &case.intact;
            let input = if alt {
                case.alternate.as_slice()
            } else {
                case.base
            };
            let (_, mut alpha, _, mut y) = model.forward_passage(input, q, ss);
            for (i, &label) in case.truth.iter().enumerate() {
                if (y[i] > 0.5) == label {
                    continue;
                }
                attempted[label as usize] += 1;
                let Some(cause) = model.suspect(q, ss, &alpha, i, label) else {
                    continue;
                };
                let loss = squared_loss(&y, case.truth);
                let prior = cause.retained(&model.mistakes);
                known::backtrack(|rate| {
                    let mut trial = model.clone();
                    trial.mistakes.record(&cause, rate);
                    let keep = cause.retained(&trial.mistakes);
                    if !(0. < keep && keep < prior) {
                        return false;
                    }
                    let (_, next_alpha, _, next) = trial.forward_passage(input, q, ss);
                    let new_loss = squared_loss(&next, case.truth);
                    if !(new_loss < loss
                        && (next[i] - f64::from(label)).abs() < (y[i] - f64::from(label)).abs())
                        || y.iter()
                            .zip(&next)
                            .zip(case.truth)
                            .any(|((&old, &new), &t)| (old > 0.5) == t && (new > 0.5) != t)
                    {
                        return false;
                    }
                    let after = verify(&trial);
                    if !after.preserves(&guard) {
                        return false;
                    }
                    let (hop, r, c) = cause.key;
                    println!("错因验证 {} {} {:?} 关系 {}→{} 来源 {:?} 目标 {} 贡献 {:+.6} 保留 {:.6}→{:.6} 整题损失 {:.6}→{:.6}",
                        if alt {"遮捷径"}else{"原题"},if label {"漏选"}else{"多选"},
                        hop,r/2,c/2,cause.source,i,cause.contribution,prior,keep,loss,new_loss);
                    guard = after;
                    *model = trial;
                    alpha = next_alpha;
                    y = next;
                    promoted[label as usize] += 1;
                    true
                });
            }
        }
    }
    println!(
        "旧关系纠错 多选/漏选 观察 {:?} 验证 {:?} 矩阵 {} 原题复读损失 {:.6}→{:.6}",
        attempted,
        promoted,
        model.mistakes.len(),
        original,
        guard.loss
    );
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct DirectedCandidate {
    pub(in super::super) root_at: usize,
    pub(in super::super) root_slot: usize,
    pub(in super::super) root_ordinal: usize,
    pub(in super::super) root_word: String,
    pub(in super::super) via_row: usize,
    pub(in super::super) via_at: usize,
    pub(in super::super) via_slot: usize,
    pub(in super::super) via_ordinal: usize,
    pub(in super::super) via_word: String,
    pub(in super::super) via_vector: Vector,
    pub(in super::super) target_row: usize,
    pub(in super::super) target_at: usize,
    pub(in super::super) target_slot: usize,
    pub(in super::super) target_ordinal: usize,
    pub(in super::super) target_word: String,
    pub(in super::super) target_vector: Vector,
    pub(in super::super) direction: Vector,
    pub(in super::super) weight: f64,
    pub(in super::super) relation_ids: Vec<usize>,
    /// True ONLY when `via` is an already-verified workbench premise (derived/higher/consolidated),
    /// meaning Hop 1 (`root -> via`) is backed by a verified proof chain while Hop 2 still
    /// requires fresh geometric/QK/split evidence and full conflict checks.
    pub(in super::super) via_is_verified_premise: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct VerifiedSignature {
    pub(in super::super) root_at: usize,
    pub(in super::super) root_ordinal: usize,
    pub(in super::super) via_row: usize,
    pub(in super::super) via_at: usize,
    pub(in super::super) via_slot: usize,
    pub(in super::super) via_ordinal: usize,
    pub(in super::super) target_row: usize,
    pub(in super::super) target_at: usize,
    pub(in super::super) target_slot: usize,
    pub(in super::super) target_ordinal: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super) enum EvidenceSource {
    DirectedQkRoom,
    SharedPriorBinding,
    SplitSharedRoom,
    VerifiedPremiseChain,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub(in super::super) struct PhysicalVisit {
    pub(in super::super) slot: usize,
    pub(in super::super) row: usize,
    pub(in super::super) at: usize,
    pub(in super::super) kind: &'static str,
    pub(in super::super) is_qk_room: bool,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super) enum ConflictScope {
    RootTarget,
    RootVia,
    ViaTarget,
    EdgeDirection,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(in super::super) enum Verdict {
    Verified {
        root_via_evidence: EvidenceSource,
        via_target_evidence: EvidenceSource,
        atoms_added_on_binding: usize,
        dir_align_milli: i32,
    },
    MaterialOnly {
        atoms_added: usize,
        missing_link: String,
    },
    Conflict {
        reason: &'static str,
        room: usize,
        scope: ConflictScope,
        refutes_target: bool,
        via_verified: bool,
    },
    Duplicate {
        verified_index: usize,
    },
    Insufficient {
        hop1_verified: bool,
        missing_premise: String,
    },
}

#[derive(Clone, Debug, Serialize)]
pub(in super::super) struct VisitRecord {
    pub(in super::super) candidate_index: usize,
    pub(in super::super) visited_room: usize,
    pub(in super::super) visited_row: usize,
    pub(in super::super) visited_at: usize,
    pub(in super::super) via_room: usize,
    pub(in super::super) via_row: usize,
    pub(in super::super) via_at: usize,
    pub(in super::super) root_at: usize,
    pub(in super::super) verdict: Verdict,
    pub(in super::super) dir_align: f64,
    pub(in super::super) physical_qk_reads: usize,
    pub(in super::super) physical_visits: Vec<PhysicalVisit>,
    pub(in super::super) split_cuts: Vec<String>,
    pub(in super::super) added_atoms: usize,
}

pub(in super::super) struct DirectedOutcome {
    pub(in super::super) first_visited_room: Option<usize>,
    pub(in super::super) first_visited_position: Option<(usize, usize)>,
    pub(in super::super) physical_qk_reads: usize,
    pub(in super::super) physical_visits_total: usize,
    pub(in super::super) visits: Vec<VisitRecord>,
    pub(in super::super) evidence: Evidence,
}

fn lookup_token_and_span_on(g: &Graph, row: Option<usize>, at: usize) -> Option<(&Token, usize, usize)> {
    let first = g.rows.first()?;
    let q_end = first.iter().position(|t| t.text == "？")?;
    let slice = match row {
        None => &first[..q_end],
        Some(r_idx) => {
            let tokens = g.rows.get(r_idx)?;
            if tokens.len() <= q_end + 1 {
                return None;
            }
            &tokens[q_end + 1..]
        }
    };
    let tok = slice.get(at)?;
    let start: usize = slice[..at].iter().map(|t| t.text.len()).sum();
    Some((tok, start, start + tok.text.len()))
}

fn shared_prior_or_room_tok(src: &Token, dst: &Token) -> bool {
    for &(fa, va) in &src.prior {
        if dst
            .prior
            .iter()
            .any(|&(fb, vb)| fb == fa && dot3(unit3(va), unit3(vb)) >= 0.55)
        {
            return true;
        }
    }
    for &(sa, va) in &src.grounded {
        // B58: `A#` (`30_000..40_000`) is a coarse role-class bag, not a concrete entity/fact room.
        if chunks::is_abstract_slot(sa) {
            continue;
        }
        if dst
            .grounded
            .iter()
            .any(|&(sb, vb)| sb == sa && dot3(unit3(va), unit3(vb)) >= 0.55)
        {
            return true;
        }
    }
    false
}

/// Non-splitting current-passage physical evidence & conflict verification for a single bound
/// directed edge (mirrors `discover_directed_with_prior` QK conflict & shared-binding criteria,
/// B52). Returns `(verified_without_conflict, physical_qk_reads)`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn verify_bound_edge_no_split(
    g: &Graph,
    qk_index: &BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)>,
    root_at: usize,
    root_slot: usize,
    via_row: usize,
    via_at: usize,
    via_slot: usize,
    via_is_verified_premise: bool,
    target_row: usize,
    target_at: usize,
    target_slot: usize,
    direction: Vector,
    target_vector: Vector,
) -> (bool, usize) {
    let dir_align = dot3(unit3(direction), unit3(target_vector));
    if dir_align < 0.35 {
        return (false, 0);
    }
    let root_tok = lookup_token_and_span_on(g, None, root_at).map(|x| x.0);
    let via_tok = lookup_token_and_span_on(g, Some(via_row), via_at).map(|x| x.0);
    let target_tok = lookup_token_and_span_on(g, Some(target_row), target_at).map(|x| x.0);
    let (Some(rt), Some(vt), Some(tt)) = (root_tok, via_tok, target_tok) else {
        return (false, 0);
    };
    let mut bound_slots = Vec::new();
    let mut push_slot = |slot: usize| {
        if !bound_slots.contains(&slot) {
            bound_slots.push(slot);
        }
    };
    push_slot(target_slot);
    push_slot(via_slot);
    push_slot(root_slot);
    for &(s, _) in tt.grounded.iter().chain(vt.grounded.iter()).chain(rt.grounded.iter()) {
        push_slot(s);
    }
    let mut qk_reads = 0usize;
    let mut root_via_ok = via_is_verified_premise;
    let mut via_target_ok = false;
    for slot in bound_slots {
        let Some(&(meta, room)) = qk_index.get(&slot) else {
            continue;
        };
        qk_reads += 1;
        if meta.label.starts_with("PV#") {
            if let (Some(qp), Some(kp)) = (room.query_pos(&rt.text), room.key_pos(&tt.text)) {
                if dot3(qp, kp) <= -0.5 {
                    return (false, qk_reads);
                }
            }
            if let (Some(qp), Some(kp)) = (room.query_pos(&rt.text), room.key_pos(&vt.text)) {
                if dot3(qp, kp) <= -0.5 {
                    return (false, qk_reads);
                }
                if dot3(qp, kp) >= 0.65 {
                    root_via_ok = true;
                }
            }
            if let (Some(vk), Some(tk)) = (room.key_pos(&vt.text), room.key_pos(&tt.text)) {
                if dot3(vk, tk) <= -0.5 {
                    return (false, qk_reads);
                }
            }
        } else if meta.label.starts_with("P#") {
            if let (Some(qp), Some(kp)) = (room.query_pos(&rt.text), room.key_pos(&vt.text)) {
                let d = dot3(qp, kp);
                if d <= -0.35 {
                    return (false, qk_reads);
                }
                if d >= 0.45 && norm3(sub3(qp, kp)) <= 1.05 {
                    root_via_ok = true;
                }
            }
            if let (Some(qp), Some(kp)) = (room.query_pos(&vt.text), room.key_pos(&tt.text)) {
                let d = dot3(qp, kp);
                if d <= -0.35 {
                    return (false, qk_reads);
                }
                if d >= 0.45 && norm3(sub3(qp, kp)) <= 1.05 {
                    via_target_ok = true;
                }
            }
        }
    }
    if !root_via_ok && shared_prior_or_room_tok(rt, vt) {
        root_via_ok = true;
    }
    if !via_target_ok && shared_prior_or_room_tok(vt, tt) {
        via_target_ok = true;
    }
    (root_via_ok && via_target_ok, qk_reads)
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: Vector = [1., 0., 0.];
    const Y: Vector = [0., 1., 0.];

    fn synthetic<'a>(base: &'a [f64], truth: &'a [bool], direction: Vector) -> Trace<'a> {
        let mut q = ActiveDVec::default();
        q.push(2, X);
        let mut sentence = ActiveDVec::default();
        sentence.push(2, direction);
        let intact = (q, vec![sentence]);
        Trace {
            base,
            truth,
            live: true,
            actual: intact.clone(),
            intact,
            alternate: base.to_vec(),
        }
    }

    #[test]
    fn errors_teach_signed_attribution_without_rewriting_the_old_relation() {
        for (label, base, direction) in [(false, [0.497], X), (true, [0.502], [-1., 0., 0.])] {
            let truth = [label];
            let examples = [synthetic(&base, &truth, direction)];
            let mut m = DualDynamicAttn::new().with_relation_ports();
            let old = m.clone();
            let (q, ss) = &examples[0].actual;
            let first = m.forward_passage(&base, q, ss).3[0];
            assert_ne!(first > 0.5, label);
            learn_mistakes(&mut m, &examples);
            assert_eq!(m.mistakes.len(), 1);
            assert_eq!(m.m1, old.m1);
            let after = m.forward_passage(&base, q, ss).3[0];
            assert_eq!(after > 0.5, label);
            assert!((after - base[0]).abs() > 0.);
            assert!((after - base[0]).abs() < (first - base[0]).abs());
            // Orthogonal operands sharing the same two channels are untouched.
            let mut other = ActiveDVec::default();
            other.push(2, Y);
            let other_ss = [other.clone()];
            assert_eq!(
                old.forward_passage(&base, &other, &other_ss),
                m.forward_passage(&base, &other, &other_ss)
            );
        }
    }

    #[test]
    fn an_incompatible_verified_case_vetoes_the_shared_gate() {
        let mut m = DualDynamicAttn::new().with_relation_ports();
        let samples = [
            synthetic(&[0.497], &[false], X),
            synthetic(&[0.4961841], &[true], X),
        ];
        let (q, ss) = &samples[1].actual;
        assert!(m.forward_passage(samples[1].base, q, ss).3[0] > 0.5);
        learn_mistakes(&mut m, &samples);
        assert!(m.mistakes.is_empty());
    }

    #[test]
    fn repeated_occurrences_survive_but_rediscovery_never_votes_twice() {
        let mut e = Evidence::default();
        let slot = blocks::FRONTIER_GROUND_BASE;
        let ground = [(slot, X), (slot, Y), (1, X)];
        e.observe(None, 0, "甲乙", &ground, |_| None, true);
        // The same parent is unchanged. Settled slot 1 is never admitted.
        e.observe(None, 0, "甲乙", &ground, |_| None, false);
        assert!(e.is_empty());
        for _ in 0..2 {
            e.observe(None, 0, "甲", &ground, |_| None, false);
            e.observe(None, 3, "甲", &ground, |_| None, false);
            e.observe(Some(0), 0, "甲", &ground, |_| None, false);
        }
        assert_eq!(e.atoms.len(), 6);
        let (q, ss) = e.additions(1);
        assert_eq!(q.channels.len(), 1);
        assert_eq!(q.channels.values().next().unwrap(), &[X, Y, X, Y]);
        assert_eq!(ss[0].channels.values().next().unwrap(), &[X, Y]);
    }

    #[test]
    fn new_blocks_learn_without_moving_earlier_knowledge() {
        let base = [0.46, 0.1];
        let mut q = ActiveDVec::default();
        q.push(1, X);
        q.lex_seq.push(Y);
        let mut ss = vec![ActiveDVec::default(); 2];
        ss[0].push(1, Y);
        ss[1].push(2, Y);
        let primary = DualDynamicAttn::new();
        let original = primary.forward_passage(&base, &q, &ss);
        let mut m = primary.with_relation_ports();
        let before = m.clone();
        let mut evidence = Evidence::default();
        let (clean_q, clean_ss) = evidence.extend(&q, &ss);
        assert_eq!(original, m.forward_passage(&base, &clean_q, &clean_ss));
        evidence.observe(
            Some(0),
            0,
            "甲",
            &[(blocks::FRONTIER_GROUND_BASE, X)],
            |_| None,
            false,
        );
        let (new_q, new_ss) = evidence.extend(&q, &ss);
        assert_eq!(new_q.lex_seq, q.lex_seq);
        assert_eq!(new_ss[0].channels[&2], vec![Y]);
        assert_eq!(original, m.forward_passage(&base, &new_q, &new_ss));
        m.step_relations(&base, &new_q, &new_ss, &[true, false], 1.);
        for (old, new) in [
            (&before.m1, &m.m1),
            (&before.m2, &m.m2),
            (&before.m2_bwd, &m.m2_bwd),
        ] {
            for (key, w) in new {
                if (key.0 | key.1) & 1 == 0 {
                    assert_eq!(old.get(key), Some(w));
                }
            }
        }
        assert_eq!(m.rel_m1, before.rel_m1);
        assert_eq!(m.q_gate_fwd_w, before.q_gate_fwd_w);
        assert_eq!(m.q_gate_bwd_w, before.q_gate_bwd_w);
        assert_eq!(original, m.forward_passage(&base, &clean_q, &clean_ss));
        let y = m.forward_passage(&base, &new_q, &new_ss).3;
        assert!(y[0] > original.3[0]);
        assert_eq!(
            m.predict_passage_folded(&base, &new_q, &new_ss),
            y.iter().map(|s| *s > 0.5).collect::<Vec<_>>()
        );
    }
}
