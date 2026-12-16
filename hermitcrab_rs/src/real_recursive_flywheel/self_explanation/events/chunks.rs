//! Recursive 3D Relation-Word Crystallizer (关系积木结晶器).
//!
//! Zero hardcoding, zero semantic labels, zero Softmax:
//! When a combination of distinct lower-level 3D relation rooms (e.g. 2-way or 3-way
//! ordered rooms like [Slot A, Rel B, Slot C]) is:
//!   1. Highly reused across multiple distinct sentences AND distinct word realizations, and
//!   2. Verified via held-out closed-loop SO(3) geometric closure with 0 false fires,
//! it freezes all constituent rooms untouched and crystallizes ONE standalone higher-level
//! 3D relation word (`K#k` at L1, `K2#k` at L2, ...).
use super::*;
use crate::math3d::{align_so3_single, norm3, unit3};

/// Disjoint slot offset for crystallized higher-level 3D relation words (`K#`, `K2#`).
/// Strictly above `blocks::FRONTIER_GROUND_BASE` so crystallized relation words participate
/// directly in Tier-0 same-room & Tier-1 frontier 81x81 attention without O(N^2) old bloat.
pub(super) const CHUNK_GROUND_BASE: usize = 20_000;

/// Disjoint slot offset for higher-order abstract relation words (`A#k`, dim `3x6·抽`)
/// discovered via verified-route exclusion ("遮已验路 -> 殊途同归 -> 找不同去成分 -> 抽象新层").
pub(super) const ABSTRACT_GROUND_BASE: usize = 30_000;
/// Exclusive upper bound of the abstract role-class slot band (`A#k`).
pub(super) const ABSTRACT_GROUND_END: usize = 40_000;

/// True iff `slot` holds an abstract role-class projection (`A#k`), not a concrete
/// entity/fact/QK room binding.
#[inline]
pub(super) fn is_abstract_slot(slot: usize) -> bool {
    (ABSTRACT_GROUND_BASE..ABSTRACT_GROUND_END).contains(&slot)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum RoleClass {
    PassageFact,
    PassageContrast,
    PassageDirectedQk,
    PassageSlot,
    GlobalSlot,
    Chunk,
    RelayPrev,
    RelayNext,
}

impl RoleClass {
    pub(super) fn tag(self) -> &'static str {
        match self {
            Self::PassageFact => "复合QK(P#)",
            Self::PassageContrast => "冲突斥QK(PV#)",
            Self::PassageDirectedQk => "有向QK(PQ#)",
            Self::PassageSlot => "段落槽位(PS#)",
            Self::GlobalSlot => "全局槽位(S#)",
            Self::Chunk => "结晶关系(K#)",
            Self::RelayPrev => "前文接力(←)",
            Self::RelayNext => "后文接力(→)",
        }
    }

    pub(super) fn is_polar(self) -> bool {
        matches!(self, Self::PassageContrast | Self::PassageSlot)
    }

    pub(super) fn classify_room(info: &blocks::RoomInfo) -> Option<Self> {
        if info.label.starts_with("PV#") {
            Some(Self::PassageContrast)
        } else if info.label.starts_with("PQ#") {
            Some(Self::PassageDirectedQk)
        } else if info.label.starts_with("PS#") {
            Some(Self::PassageSlot)
        } else if info.label.starts_with("P#") {
            Some(Self::PassageFact)
        } else if info.label.starts_with("K#") || info.label.starts_with("K2#") {
            Some(Self::Chunk)
        } else if info.label.starts_with("S#") || info.label.starts_with("旧S#") {
            Some(Self::GlobalSlot)
        } else {
            None
        }
    }
}

#[inline]
fn dominant_sign(v: Vector) -> f64 {
    for c in v {
        if c.abs() > 1e-9 {
            return if c >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    1.0
}

#[derive(Clone, Debug)]
pub(super) struct AbstractRelation3D {
    pub(super) slot: usize,
    pub(super) label: String,
    pub(super) dim: String,
    pub(super) core_roles: Vec<RoleClass>,
    pub(super) role_axes: [Vector; 3],
    pub(super) passage_support: usize,
    pub(super) convergent_witnesses: usize,
}

#[derive(Clone, Debug, Default)]
pub(super) struct AbstractRelationBank {
    pub(super) words: Vec<AbstractRelation3D>,
    pub(super) room_meta: BTreeMap<usize, blocks::RoomInfo>,
    pub(super) convergent_rows: usize,
    pub(super) stripped_components: usize,
}

impl AbstractRelationBank {
    /// Discover a new higher-order abstract relation layer (`A#k`, `3x6·抽`) from
    /// convergent alternative-route witnesses ("遮已验路 -> 殊途同归 -> 找不同去成分"):
    /// each witness supplies `(passage_id, minimal_core_roles, stripped_count)`.
    pub(super) fn discover(
        witnesses: &[(String, Vec<RoleClass>, usize)],
        seed: u64,
        max_words: usize,
    ) -> Self {
        let mut bank = Self::default();
        bank.convergent_rows = witnesses.len();
        bank.stripped_components = witnesses.iter().map(|(_, _, s)| *s).sum();
        if witnesses.is_empty() || max_words == 0 {
            return bank;
        }
        // 1. Collect direct minimal cores AND cross-passage contrastive intersections
        //    ("找不同去成分": intersecting two different passages' cores drops lesson-specific extras).
        let mut support: BTreeMap<Vec<RoleClass>, (BTreeSet<String>, usize)> = BTreeMap::new();
        for (passage, core, _) in witnesses {
            if core.is_empty() || core.len() > 3 {
                continue;
            }
            let entry = support.entry(core.clone()).or_default();
            entry.0.insert(passage.clone());
            entry.1 += 1;
        }
        let unique_by_passage: Vec<(&String, &Vec<RoleClass>)> = witnesses
            .iter()
            .map(|(p, c, _)| (p, c))
            .collect();
        for i in 0..unique_by_passage.len() {
            let (pi, ci) = unique_by_passage[i];
            for &(pj, cj) in &unique_by_passage[..i] {
                if pi == pj || ci == cj {
                    continue;
                }
                let inter: Vec<RoleClass> = ci
                    .iter()
                    .copied()
                    .filter(|r| cj.contains(r))
                    .collect();
                if !inter.is_empty() && inter.len() <= 3 {
                    let entry = support.entry(inter).or_default();
                    entry.0.insert(pi.clone());
                    entry.0.insert(pj.clone());
                    entry.1 += 1;
                }
            }
        }
        let mut ranked: Vec<(Vec<RoleClass>, usize, usize)> = support
            .into_iter()
            .filter_map(|(core, (passages, hits))| {
                (passages.len() >= 2).then_some((core, passages.len(), hits))
            })
            .collect();
        // Prefer richer cross-passage verified cores (2-3 roles over 1), then broader passage support.
        ranked.sort_by(|a, b| {
            b.0.len()
                .cmp(&a.0.len())
                .then(b.1.cmp(&a.1))
                .then(b.2.cmp(&a.2))
                .then(a.0.cmp(&b.0))
        });

        let mut rng = FastRng::new(seed ^ 0xa857_c0de);
        for (core, passage_support, convergent_witnesses) in ranked {
            if bank.words.len() >= max_words {
                break;
            }
            // Skip redundant sub-core already strictly covered by a broader admitted core with equal support.
            if bank.words.iter().any(|w| {
                w.core_roles.len() > core.len()
                    && core.iter().all(|r| w.core_roles.contains(r))
                    && w.passage_support >= passage_support
            }) {
                continue;
            }
            let idx = bank.words.len();
            let slot = ABSTRACT_GROUND_BASE + idx;
            let label = format!("A#{idx}");
            let desc = core
                .iter()
                .map(|r| r.tag())
                .collect::<Vec<_>>()
                .join("+");
            let role_axes = rng.rand_orthonormal_3x3();
            let dim = "3x6·抽".to_owned();
            bank.room_meta.insert(
                slot,
                blocks::RoomInfo {
                    slot,
                    label: label.clone(),
                    dim: dim.clone(),
                    members: vec![format!("{label}({desc})")],
                },
            );
            bank.words.push(AbstractRelation3D {
                slot,
                label,
                dim,
                core_roles: core,
                role_axes,
                passage_support,
                convergent_witnesses,
            });
        }
        bank
    }

    pub(super) fn summary(&self) -> String {
        self.words
            .iter()
            .map(|w| {
                let parts: Vec<&str> = w.core_roles.iter().map(|r| r.tag()).collect();
                format!(
                    "{}[{}](篇{},证{}:{})",
                    w.label,
                    w.dim,
                    w.passage_support,
                    w.convergent_witnesses,
                    parts.join("+")
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Project abstracted higher-layer 3D relation words (`A#k`) onto tokens of a row.
    /// Preserves antipodal polarity (`dominant_sign`) for polar rooms (`PV#`, `PS#`).
    pub(super) fn apply<'a>(
        &self,
        tokens: &mut [Token],
        room_info: impl Fn(usize) -> Option<&'a blocks::RoomInfo>,
    ) {
        if self.words.is_empty() || tokens.is_empty() {
            return;
        }
        let split = tokens
            .iter()
            .position(|t| t.text == "？")
            .map(|i| i + 1)
            .unwrap_or(tokens.len());
        // Pre-collect per-token role activations with polarity signs.
        let tok_roles: Vec<Vec<(RoleClass, f64)>> = tokens
            .iter()
            .map(|t| {
                let mut rs = Vec::new();
                for &(slot, v) in &t.grounded {
                    if let Some(info) = room_info(slot) {
                        if let Some(rc) = RoleClass::classify_room(info) {
                            let sign = if rc.is_polar() { dominant_sign(v) } else { 1.0 };
                            rs.push((rc, sign));
                        }
                    }
                }
                for e in &t.incoming {
                    if e.gain > 0.05 {
                        match e.frame {
                            independent::Frame::ReadingPrev => rs.push((RoleClass::RelayPrev, 1.0)),
                            independent::Frame::ReadingNext => rs.push((RoleClass::RelayNext, 1.0)),
                            _ => {}
                        }
                    }
                }
                rs
            })
            .collect();

        for word in &self.words {
            let mut present_q = BTreeSet::new();
            let mut present_s = BTreeSet::new();
            for (ti, rs) in tok_roles.iter().enumerate() {
                for &(rc, _) in rs {
                    if word.core_roles.contains(&rc) {
                        if ti < split {
                            present_q.insert(rc);
                        } else {
                            present_s.insert(rc);
                        }
                    }
                }
            }
            let total_present: BTreeSet<_> = present_q.union(&present_s).copied().collect();
            let min_req = 2.min(word.core_roles.len());
            if total_present.len() < min_req || present_q.is_empty() || present_s.is_empty() {
                continue;
            }
            for (ti, rs) in tok_roles.iter().enumerate() {
                let mut acc = [0.0; 3];
                let mut hit = false;
                for (m, &role) in word.core_roles.iter().enumerate() {
                    let mut sum_sign = 0.0;
                    let mut cnt = 0usize;
                    for &(rc, sign) in rs {
                        if rc == role {
                            sum_sign += sign;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let s = if sum_sign >= 0.0 { 1.0 } else { -1.0 };
                        acc = add3(acc, scale3(word.role_axes[m], s));
                        hit = true;
                    }
                }
                if hit && norm3(acc) > 1e-9 {
                    tokens[ti].grounded.push((word.slot, unit3(acc)));
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct RelationWord3D {
    pub(super) chunk_slot: usize,
    pub(super) level: u8,
    pub(super) label: String,
    pub(super) dim: String,
    pub(super) constituents: Vec<usize>,
    pub(super) constituent_labels: Vec<String>,
    /// Orthonormal 3D role basis `(e_0, e_1, e_2)` inside this relation word:
    /// constituent `j` projects onto axis `role_axes[j]`, so BOTH full (`主+谓+宾`)
    /// and partial (`主+谓` / `谓+宾`) realizations belong to the SAME 3D relation word
    /// (`cos ≈ 0.816`) while `decode_constituents(y)` losslessly recovers the exact subset!
    pub(super) role_axes: [Vector; 3],
    pub(super) target_dir: Vector,
    pub(super) bridges: Vec<Matrix>,
    pub(super) cone_locked: Vec<bool>,
    pub(super) reuse_count: usize,
    pub(super) realization_count: usize,
    pub(super) check_verified: usize,
}

impl RelationWord3D {
    /// Compose any subset of present constituent 3D vectors (`>= 2` present) along their
    /// orthogonal role axes `role_axes[j]` into ONE 3D unit vector.
    pub(super) fn compose_partial(&self, present: &[Option<Vector>]) -> Option<Vector> {
        debug_assert_eq!(present.len(), self.constituents.len());
        let active_cnt = present.iter().filter(|v| v.is_some()).count();
        if active_cnt < 2.min(self.constituents.len()) {
            return None;
        }
        let mut acc = [0.0; 3];
        for (j, slot_v) in present.iter().enumerate() {
            let Some(v) = *slot_v else {
                continue;
            };
            if norm3(v) <= 1e-9 {
                continue;
            }
            let axis = self.role_axes[j];
            let mapped = mat3x3_mul_vec3(&self.bridges[j], unit3(v));
            // Anchor firmly along orthogonal role axis `e_j` + small realization nuance
            // (stays positive along `e_j` and near-zero along absent axes `e_k`).
            let nuance = if self.cone_locked[j] { 0.15 } else { 0.05 };
            let contrib = add3(axis, scale3(mapped, nuance));
            acc = add3(acc, contrib);
        }
        (norm3(acc) > 1e-9).then(|| unit3(acc))
    }

    /// Full composition shorthand when all constituents are present.
    pub(super) fn compose(&self, vecs: &[Vector]) -> Vector {
        let opts: Vec<Option<Vector>> = vecs.iter().copied().map(Some).collect();
        self.compose_partial(&opts).unwrap_or(self.target_dir)
    }

    /// Reverse inference ("反推到底是主谓还是主谓宾"): project `y` onto each constituent's
    /// orthogonal role axis `role_axes[j]` and return the exact active constituent slot IDs.
    #[allow(dead_code)]
    pub(super) fn decode_constituents(&self, y: Vector) -> Vec<usize> {
        let u = unit3(y);
        self.constituents
            .iter()
            .enumerate()
            .filter_map(|(j, &slot)| (dot3(u, self.role_axes[j]) > 0.35).then_some(slot))
            .collect()
    }

    /// Return which constituent slots are ABSENT in `y` (e.g. `主+谓` -> missing `[宾]`).
    #[allow(dead_code)]
    pub(super) fn missing_constituents(&self, y: Vector) -> Vec<usize> {
        let u = unit3(y);
        self.constituents
            .iter()
            .enumerate()
            .filter_map(|(j, &slot)| (dot3(u, self.role_axes[j]) <= 0.35).then_some(slot))
            .collect()
    }

    fn verify_realization(&self, vecs: &[Vector]) -> bool {
        if vecs.len() != self.constituents.len() {
            return false;
        }
        for (j, &v) in vecs.iter().enumerate() {
            if norm3(v) < 0.85 {
                return false;
            }
            if self.cone_locked[j] {
                let mapped = mat3x3_mul_vec3(&self.bridges[j], unit3(v));
                if dot3(mapped, self.role_axes[j]) < 0.65 {
                    return false;
                }
            }
        }
        let composed = self.compose(vecs);
        // Must align closely with full-diagonal target_dir AND reverse-decode ALL constituents!
        dot3(composed, self.target_dir) >= 0.85
            && self.decode_constituents(composed) == self.constituents
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct IntersectionStats {
    pub(super) checked: usize,
    pub(super) closed: usize,
    pub(super) recovered: usize,
    pub(super) vetoed: usize,
}

impl IntersectionStats {
    pub(super) fn add(&mut self, other: Self) {
        self.checked += other.checked;
        self.closed += other.closed;
        self.recovered += other.recovered;
        self.vetoed += other.vetoed;
    }
}

/// One underlying 3D relation component recovered from intersecting multiple interwoven
/// upper relation words (`x* = (A^T A + λI)^(-1) A^T Y`).
#[derive(Clone, Debug)]
pub(super) struct IntersectionComponent {
    pub(super) slot: usize,
    pub(super) vec3: Vector,
    pub(super) energy: f64,
}

/// Result of closed-form many-to-many function intersection over simultaneously active
/// upper relation words:
/// - `components`: solved 3D vectors & activation energies for each underlying slot
/// - `residual`: normalized `||A x* - Y|| / ||Y||` (`~0` = geometrically consistent closure,
///   large = contradictory upper combination / V-conflict)
#[derive(Clone, Debug)]
pub(super) struct IntersectionSolution {
    pub(super) components: Vec<IntersectionComponent>,
    pub(super) residual: f64,
}

impl IntersectionSolution {
    /// Direct 3D geometric proximity matching: checks that the solved 3D vector `x*`
    /// has a close direction (`cos >= cos_threshold`) AND small Euclidean distance
    /// (`||x* - v|| <= dist_threshold`), ranked by closest distance first.
    #[allow(dead_code)]
    pub(super) fn match_slot_near<'a>(
        &self,
        slot: usize,
        candidates: &'a [(String, Vector)],
        min_energy: f64,
        cos_threshold: f64,
        dist_threshold: f64,
    ) -> Vec<(&'a str, f64, f64)> {
        let Some(comp) = self.components.iter().find(|c| c.slot == slot) else {
            return Vec::new();
        };
        let nx = comp.energy;
        if nx < min_energy {
            return Vec::new();
        }
        let dir = scale3(comp.vec3, 1.0 / nx);
        let mut hits: Vec<(&'a str, f64, f64)> = candidates
            .iter()
            .filter_map(|(name, v)| {
                let nv = norm3(*v);
                if nv <= 1e-9 {
                    return None;
                }
                let cos = dot3(dir, scale3(*v, 1.0 / nv));
                let dist = norm3(sub3(comp.vec3, *v));
                (cos >= cos_threshold && dist <= dist_threshold)
                    .then_some((name.as_str(), cos, dist))
            })
            .collect();
        hits.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(b.0)));
        hits
    }
}

/// Solve symmetric positive-definite `H x = b` via exact Cholesky decomposition `H = L L^T`.
fn cholesky_solve(h: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || h.len() != n {
        return None;
    }
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = h[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= 1e-14 || !sum.is_finite() {
                    return None;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    // Forward substitution: L z = b
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * z[k];
        }
        z[i] = sum / l[i][i];
    }
    // Back substitution: L^T x = z
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = z[i];
        for k in (i + 1)..n {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    Some(x)
}

#[derive(Clone, Default, Debug)]
pub(super) struct RelationChunkBank {
    pub(super) words: Vec<RelationWord3D>,
    pub(super) meta: BTreeMap<usize, blocks::RoomInfo>,
}

impl RelationChunkBank {
    /// Recursively crystallize reused + held-out verified 3D relation combinations from
    /// level 1 up to `max_levels`, leaving all base rooms frozen and untouched.
    pub(super) fn crystallize(
        sentences: &[Vec<String>],
        base_known: &BTreeMap<String, Vec<(usize, Vector)>>,
        base_meta: &BTreeMap<usize, blocks::RoomInfo>,
        seed: u64,
        max_levels: u8,
        min_reuse: usize,
        min_realizations: usize,
        max_per_level: usize,
    ) -> Self {
        let mut bank = Self::default();
        if sentences.len() < min_reuse || max_levels == 0 {
            return bank;
        }
        let mut rng = FastRng::new(seed ^ 0xc4a1);
        let mut labels: BTreeMap<usize, String> = base_meta
            .iter()
            .map(|(&slot, info)| (slot, info.label.clone()))
            .collect();
        // Per-sentence active relation occurrences: Vec<(start_pos, end_pos, slot, vec3, surface_word)>
        let mut sent_occs: Vec<Vec<(usize, usize, usize, Vector, String)>> = sentences
            .iter()
            .map(|toks| {
                let mut occs = Vec::new();
                for (pos, w) in toks.iter().enumerate() {
                    if let Some(rooms) = base_known.get(w) {
                        for &(slot, v) in rooms {
                            occs.push((pos, pos, slot, v, w.clone()));
                        }
                    }
                }
                occs
            })
            .collect();

        let mut next_slot = CHUNK_GROUND_BASE;
        let mut prev_level_slots: BTreeSet<usize> = BTreeSet::new();

        for level in 1..=max_levels {
            let mut candidates: BTreeMap<
                Vec<usize>,
                (BTreeSet<usize>, BTreeMap<Vec<String>, Vec<Vector>>),
            > = BTreeMap::new();

            for (s_idx, occs) in sent_occs.iter().enumerate() {
                if occs.len() < 2 {
                    continue;
                }
                // Cap per-sentence active occurrences scanned to avoid pathological combinatorics.
                let capped = occs.len().min(32);
                let slice = &occs[..capped];
                let mut seen_in_sent: BTreeSet<Vec<usize>> = BTreeSet::new();

                for i in 0..slice.len() {
                    let (_, ei, si, vi, ref wi) = slice[i];
                    for j in 0..slice.len() {
                        let (sj_start, ej, sj, vj, ref wj) = slice[j];
                        // Strictly disjoint, strictly ordered spans (eliminates self-nesting!)
                        if sj_start <= ei || sj == si {
                            continue;
                        }
                        // At level >= 2, require at least one constituent from level - 1.
                        let ok2 = level == 1
                            || prev_level_slots.contains(&si)
                            || prev_level_slots.contains(&sj);
                        if ok2 {
                            let key = vec![si, sj];
                            if seen_in_sent.insert(key.clone()) {
                                let e = candidates.entry(key).or_default();
                                e.0.insert(s_idx);
                                e.1.entry(vec![wi.clone(), wj.clone()])
                                    .or_insert_with(|| vec![vi, vj]);
                            }
                        }
                        // Also mine 3-way ordered combinations (e.g. Subject + Verb + Object)
                        // when the sentence is compact enough.
                        if slice.len() <= 24 {
                            for k in 0..slice.len() {
                                let (sk_start, _, sk, vk, ref wk) = slice[k];
                                if sk_start <= ej || sk == si || sk == sj {
                                    continue;
                                }
                                let ok3 = level == 1
                                    || prev_level_slots.contains(&si)
                                    || prev_level_slots.contains(&sj)
                                    || prev_level_slots.contains(&sk);
                                if !ok3 {
                                    continue;
                                }
                                let key = vec![si, sj, sk];
                                if seen_in_sent.insert(key.clone()) {
                                    let e = candidates.entry(key).or_default();
                                    e.0.insert(s_idx);
                                    e.1.entry(vec![wi.clone(), wj.clone(), wk.clone()])
                                        .or_insert_with(|| vec![vi, vj, vk]);
                                }
                            }
                        }
                    }
                }
            }

            // Gate 1: High Reuse across distinct sentences AND distinct surface realizations.
            let mut ranked: Vec<(Vec<usize>, usize, Vec<(Vec<String>, Vec<Vector>)>)> = candidates
                .into_iter()
                .filter_map(|(key, (sents, reals))| {
                    if sents.len() >= min_reuse && reals.len() >= min_realizations {
                        Some((key, sents.len(), reals.into_iter().collect()))
                    } else {
                        None
                    }
                })
                .collect();

            // Prefer larger (3-way over 2-way) and more broadly reused patterns.
            ranked.sort_by(|a, b| {
                b.0.len()
                    .cmp(&a.0.len())
                    .then(b.2.len().cmp(&a.2.len()))
                    .then(b.1.cmp(&a.1))
                    .then(a.0.cmp(&b.0))
            });

            let mut admitted_this_level: Vec<RelationWord3D> = Vec::new();
            for (constituents, reuse_count, reals) in ranked {
                if admitted_this_level.len() >= max_per_level {
                    break;
                }
                // Skip redundant 2-way sub-tuples already subsumed by an admitted 3-way word
                // with comparable or stronger realization support.
                let subsumed = admitted_this_level.iter().any(|w| {
                    w.constituents.len() > constituents.len()
                        && constituents.iter().all(|c| w.constituents.contains(c))
                        && w.realization_count + 1 >= reals.len()
                });
                if subsumed {
                    continue;
                }

                // Gate 2: Held-out Closed-Loop SO(3) Geometric Verification.
                let split = (reals.len() * 3 / 4).max(1).min(reals.len() - 1);
                let (fit, check) = reals.split_at(split);
                let role_axes = rng.rand_orthonormal_3x3();
                let m = constituents.len();
                let target_dir = unit3(
                    (0..m).fold([0.0; 3], |acc, j| add3(acc, role_axes[j])),
                );
                let mut bridges = Vec::with_capacity(m);
                let mut cone_locked = Vec::with_capacity(m);
                let mut valid_geometry = true;
                for j in 0..m {
                    let axis = role_axes[j];
                    let sum = fit
                        .iter()
                        .fold([0.; 3], |acc, (_, vs)| add3(acc, unit3(vs[j])));
                    let mean_norm = norm3(sum);
                    if mean_norm > 0.6 * (fit.len() as f64) {
                        let u = unit3(sum);
                        let min_dot = fit
                            .iter()
                            .map(|(_, vs)| dot3(unit3(vs[j]), u))
                            .fold(1.0_f64, f64::min);
                        let locked = min_dot >= 0.70;
                        bridges.push(align_so3_single(u, axis));
                        cone_locked.push(locked);
                    } else if norm3(fit[0].1[j]) > 0.85 {
                        // Spread slot-attribute room (e.g. antipodal fillers): anchor on slot frame.
                        bridges.push(align_so3_single(unit3(fit[0].1[j]), axis));
                        cone_locked.push(false);
                    } else {
                        valid_geometry = false;
                        break;
                    }
                }
                if !valid_geometry {
                    continue;
                }
                let local_idx = admitted_this_level.len();
                let label = if level == 1 {
                    format!("K#{local_idx}")
                } else {
                    format!("K{level}#{local_idx}")
                };
                let dim = if level == 1 {
                    "3x6·合".to_owned()
                } else {
                    format!("3x6·合{level}")
                };
                let constituent_labels: Vec<String> = constituents
                    .iter()
                    .map(|c| labels.get(c).cloned().unwrap_or_else(|| format!("G#{c}")))
                    .collect();
                let word = RelationWord3D {
                    chunk_slot: next_slot,
                    level,
                    label,
                    dim,
                    constituents,
                    constituent_labels,
                    role_axes,
                    target_dir,
                    bridges,
                    cone_locked,
                    reuse_count,
                    realization_count: reals.len(),
                    check_verified: check.len(),
                };
                // Every held-out realization must close inside the composed 3D cone,
                // AND a corrupted incomplete tuple (missing one constituent) must NOT pass.
                let all_check_ok = check.iter().all(|(_, vs)| word.verify_realization(vs));
                let corrupted_rejected = !word.verify_realization(&check[0].1[..m - 1]);
                if !all_check_ok || !corrupted_rejected {
                    continue;
                }
                next_slot += 1;
                admitted_this_level.push(word);
            }

            if admitted_this_level.is_empty() {
                break;
            }
            prev_level_slots.clear();
            for word in admitted_this_level {
                let slot = word.chunk_slot;
                prev_level_slots.insert(slot);
                labels.insert(slot, word.label.clone());
                let desc = format!(
                    "{}({})",
                    word.label,
                    word.constituent_labels.join("+")
                );
                // Populate synthetic Level-`level` occurrences with exact [start_pos, end_pos]
                // spans onto sentences for strictly non-overlapping recursive L+1 mining.
                for occs in &mut sent_occs {
                    if let Some((start_pos, end_pos, vecs, surface)) =
                        match_ordered_occs(occs, &word.constituents)
                    {
                        let composed = word.compose(&vecs);
                        occs.push((start_pos, end_pos, slot, composed, surface));
                    }
                }
                bank.meta.insert(
                    slot,
                    blocks::RoomInfo {
                        slot,
                        label: word.label.clone(),
                        dim: word.dim.clone(),
                        members: vec![desc],
                    },
                );
                bank.words.push(word);
            }
        }
        bank
    }

    pub(super) fn inherit(&mut self, old: &Self, room_offset: usize) {
        let mut slot_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut next_slot = self
            .words
            .iter()
            .map(|w| w.chunk_slot + 1)
            .max()
            .unwrap_or(CHUNK_GROUND_BASE);
        for w in &old.words {
            let new_slot = next_slot;
            next_slot += 1;
            slot_map.insert(w.chunk_slot, new_slot);
            let constituents: Vec<usize> = w
                .constituents
                .iter()
                .map(|&c| {
                    if let Some(&mapped) = slot_map.get(&c) {
                        mapped
                    } else {
                        c + room_offset
                    }
                })
                .collect();
            let label = format!("旧{}", w.label);
            let constituent_labels: Vec<String> = w
                .constituent_labels
                .iter()
                .map(|l| format!("旧{l}"))
                .collect();
            let desc = format!("{label}({})", constituent_labels.join("+"));
            self.meta.insert(
                new_slot,
                blocks::RoomInfo {
                    slot: new_slot,
                    label: label.clone(),
                    dim: w.dim.clone(),
                    members: vec![desc],
                },
            );
            self.words.push(RelationWord3D {
                chunk_slot: new_slot,
                level: w.level,
                label,
                dim: w.dim.clone(),
                constituents,
                constituent_labels,
                role_axes: w.role_axes,
                target_dir: w.target_dir,
                bridges: w.bridges.clone(),
                cone_locked: w.cone_locked.clone(),
                reuse_count: w.reuse_count,
                realization_count: w.realization_count,
                check_verified: w.check_verified,
            });
        }
    }

    /// Fire crystallized composed 3D relation words (`K#`, `K2#`) independently on each
    /// side of a QA pair (question `0..split` and candidate sentence `split..len`).
    /// When 2+ interwoven upper words fire on a side, runs closed-form function intersection
    /// `solve_intersection` to verify geometric closure (vetoing contradictory upper firings
    /// and recovering strongly-implied missing lower relations).
    pub(super) fn apply(&self, tokens: &mut [Token]) -> IntersectionStats {
        let mut stats = IntersectionStats::default();
        if self.words.is_empty() || tokens.is_empty() {
            return stats;
        }
        let split = tokens
            .iter()
            .position(|t| t.text == "？")
            .map(|i| i + 1);
        match split {
            Some(s) if s > 0 && s < tokens.len() => {
                stats.add(self.apply_slice(&mut tokens[..s]));
                stats.add(self.apply_slice(&mut tokens[s..]));
            }
            _ => stats.add(self.apply_slice(tokens)),
        }
        stats
    }

    fn apply_slice(&self, tokens: &mut [Token]) -> IntersectionStats {
        let mut stats = IntersectionStats::default();
        // Track exact (start_pos, end_pos, slot, vec3) spans so L2 words match
        // strictly non-overlapping ordered spans, isomorphic to `crystallize`.
        let mut occs: Vec<(usize, usize, usize, Vector)> = Vec::new();
        let mut present_slots: BTreeSet<usize> = BTreeSet::new();
        for (pos, t) in tokens.iter().enumerate() {
            for &(s, v) in t.grounded.iter().chain(&t.prior) {
                occs.push((pos, pos, s, v));
                present_slots.insert(s);
            }
        }
        let mut fired: Vec<(usize, usize, Vector)> = Vec::new();
        for word in &self.words {
            if let Some((start_idx, end_idx, present)) =
                match_ordered_subset_occs(&occs, &word.constituents)
            {
                if let Some(y) = word.compose_partial(&present) {
                    let target = &mut tokens[end_idx];
                    if !target.grounded.iter().any(|&(s, _)| s == word.chunk_slot) {
                        target.grounded.push((word.chunk_slot, y));
                        fired.push((end_idx, word.chunk_slot, y));
                    }
                    occs.push((start_idx, end_idx, word.chunk_slot, y));
                }
            }
        }
        // Closed-form many-to-many function intersection check when 2+ upper words fire.
        if fired.len() >= 2 {
            let obs: Vec<(usize, Vector)> = fired.iter().map(|&(_, s, y)| (s, y)).collect();
            if let Some(sol) = self.solve_intersection(&obs, 1e-3) {
                stats.checked += 1;
                if sol.residual > 0.65 {
                    // Contradictory interwoven upper firings: veto from token bundle!
                    stats.vetoed += 1;
                    for &(end_idx, cslot, _) in &fired {
                        tokens[end_idx].grounded.retain(|&(s, _)| s != cslot);
                    }
                } else if sol.residual <= 0.35 {
                    stats.closed += 1;
                    // Recover strongly-implied missing lower relation slots via closed-loop intersection!
                    let anchor_idx = fired.last().map(|x| x.0).unwrap_or(0);
                    for comp in &sol.components {
                        if comp.energy >= 0.60
                            && !present_slots.contains(&comp.slot)
                            && !tokens[anchor_idx]
                                .grounded
                                .iter()
                                .any(|&(s, _)| s == comp.slot)
                        {
                            tokens[anchor_idx]
                                .grounded
                                .push((comp.slot, unit3(comp.vec3)));
                            present_slots.insert(comp.slot);
                            stats.recovered += 1;
                        }
                    }
                }
            }
        }
        stats
    }

    /// Closed-form many-to-many function intersection inverse solver:
    /// given simultaneously observed upper relation words `(chunk_slot, y_a)` whose forward
    /// interwoven equations are `y_a = sum_{j in K_a} R_{a,j} x_j`, solves the joint
    /// normal equations `x* = (A^T A + ridge * I)^(-1) A^T Y` in one analytical step
    /// and returns each underlying slot's recovered 3D vector + closed-loop residual `||Ax* - Y|| / ||Y||`.
    pub(super) fn solve_intersection(
        &self,
        observations: &[(usize, Vector)],
        ridge: f64,
    ) -> Option<IntersectionSolution> {
        let mut active_words: Vec<(&RelationWord3D, Vector)> = Vec::new();
        let mut slot_to_col: BTreeMap<usize, usize> = BTreeMap::new();
        let mut basis_slots: Vec<usize> = Vec::new();

        for &(chunk_slot, y) in observations {
            let Some(word) = self.words.iter().find(|w| w.chunk_slot == chunk_slot) else {
                continue;
            };
            for &c in &word.constituents {
                if !slot_to_col.contains_key(&c) {
                    let col = basis_slots.len();
                    slot_to_col.insert(c, col);
                    basis_slots.push(c);
                }
            }
            active_words.push((word, y));
        }
        if active_words.is_empty() || basis_slots.is_empty() {
            return None;
        }
        let m = basis_slots.len();
        let dim = 3 * m;
        let mut ata = vec![vec![0.0; dim]; dim];
        let mut aty = vec![0.0; dim];
        for i in 0..dim {
            ata[i][i] = ridge.max(1e-9);
        }

        // Accumulate A^T A and A^T Y directly from sparse 3x3 SO(3) bridge blocks!
        for (word, y) in &active_words {
            let entries: Vec<(usize, &Matrix)> = word
                .constituents
                .iter()
                .zip(&word.bridges)
                .map(|(&c, r)| (slot_to_col[&c], r))
                .collect();
            for &(ci, ri) in &entries {
                let ri_t = mat3x3_transpose(ri);
                let rhs = mat3x3_mul_vec3(&ri_t, *y);
                for a in 0..3 {
                    aty[3 * ci + a] += rhs[a];
                }
                for &(cj, rj) in &entries {
                    // Block (ci, cj) += R_i^T * R_j
                    for a in 0..3 {
                        for b in 0..3 {
                            let mut s = 0.0;
                            for k in 0..3 {
                                s += ri_t[a][k] * rj[k][b];
                            }
                            ata[3 * ci + a][3 * cj + b] += s;
                        }
                    }
                }
            }
        }

        let x_star = cholesky_solve(&ata, &aty)?;
        // Compute normalized closed-loop residual ||A x* - Y|| / ||Y||
        let mut err_sq = 0.0;
        let mut y_sq = 0.0;
        for (word, y) in &active_words {
            let mut pred = [0.0; 3];
            for (&c, r) in word.constituents.iter().zip(&word.bridges) {
                let ci = slot_to_col[&c];
                let xc = [x_star[3 * ci], x_star[3 * ci + 1], x_star[3 * ci + 2]];
                pred = add3(pred, mat3x3_mul_vec3(r, xc));
            }
            let diff = sub3(pred, *y);
            err_sq += dot3(diff, diff);
            y_sq += dot3(*y, *y);
        }
        let residual = if y_sq > 1e-12 {
            (err_sq / y_sq).sqrt()
        } else {
            err_sq.sqrt()
        };

        let components = basis_slots
            .into_iter()
            .enumerate()
            .map(|(ci, slot)| {
                let vec3 = [x_star[3 * ci], x_star[3 * ci + 1], x_star[3 * ci + 2]];
                IntersectionComponent {
                    slot,
                    vec3,
                    energy: norm3(vec3),
                }
            })
            .collect();

        Some(IntersectionSolution {
            components,
            residual,
        })
    }
}

/// Match full (`m/m`) or partial (`>= 2` ordered non-overlapping constituents, e.g. `主+谓`
/// inside `主+谓+宾`) so partial syntax variants still belong to the same abstract relation word!
fn match_ordered_subset_occs(
    occs: &[(usize, usize, usize, Vector)],
    constituents: &[usize],
) -> Option<(usize, usize, Vec<Option<Vector>>)> {
    // 1. Prefer full exact ordered match first.
    if let Some((st, en, full)) = match_ordered_span_occs(occs, constituents) {
        return Some((st, en, full.into_iter().map(Some).collect()));
    }
    // 2. For 3-constituent relation words (e.g. 主+谓+宾), allow any ordered 2-constituent
    //    sub-pattern (`主+谓`, `谓+宾`, `主+宾`) to softly activate the same syntax relation word!
    if constituents.len() == 3 {
        for &(i, j) in &[(0usize, 1usize), (1, 2), (0, 2)] {
            let pair = [constituents[i], constituents[j]];
            if let Some((st, en, vecs)) = match_ordered_span_occs(occs, &pair) {
                let mut present = vec![None; 3];
                present[i] = Some(vecs[0]);
                present[j] = Some(vecs[1]);
                return Some((st, en, present));
            }
        }
    }
    None
}

fn match_ordered_span_occs(
    occs: &[(usize, usize, usize, Vector)],
    constituents: &[usize],
) -> Option<(usize, usize, Vec<Vector>)> {
    let mut vecs = Vec::with_capacity(constituents.len());
    let mut min_start: Option<usize> = None;
    let mut first_start = 0usize;
    let mut last_end = 0usize;
    for (ci, &need) in constituents.iter().enumerate() {
        let found = occs
            .iter()
            .filter(|&&(st, _, s, _)| s == need && min_start.map_or(true, |ms| st > ms))
            .min_by_key(|&&(st, en, _, _)| (st, en))?;
        if ci == 0 {
            first_start = found.0;
        }
        min_start = Some(found.1);
        last_end = found.1;
        vecs.push(found.3);
    }
    Some((first_start, last_end, vecs))
}

fn match_ordered_occs(
    occs: &[(usize, usize, usize, Vector, String)],
    constituents: &[usize],
) -> Option<(usize, usize, Vec<Vector>, String)> {
    let mut vecs = Vec::with_capacity(constituents.len());
    let mut surf = Vec::with_capacity(constituents.len());
    let mut min_start: Option<usize> = None;
    let mut first_start = 0usize;
    let mut last_end = 0usize;
    for (ci, &need) in constituents.iter().enumerate() {
        let found = occs
            .iter()
            .filter(|&&(st, _, s, _, _)| s == need && min_start.map_or(true, |ms| st > ms))
            .min_by_key(|&&(st, en, _, _, _)| (st, en))?;
        if ci == 0 {
            first_start = found.0;
        }
        min_start = Some(found.1);
        last_end = found.1;
        vecs.push(found.3);
        surf.push(found.4.as_str());
    }
    Some((first_start, last_end, vecs, surf.join("·")))
}

/// Asymmetric QK Dual-3x6 Relation Space (`3×6` Query + `3×6` Key):
/// - Each word inside THIS room owns a native 6D unit vector `u_w ∈ R^6` (keeping 3D nullspace).
/// - `Q ∈ R^{3×6}` maps an active clue/source word `a` into a 3D target position `p = Q u_a ∈ R^3`.
/// - `K ∈ R^{3×6}` maps every candidate target word `b` into a 3D key `k_b = K u_b ∈ R^3`.
/// - Supports directed asymmetric relations (`刘邦 -> 韩信` ≠ `韩信 -> 刘邦`) and rejects self-aliasing
///   (`刘邦 -> 刘邦` pushed ≤ 0), using zero-Softmax centered ReLU² local updates (only 36 floats per room!).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq)]
pub(super) struct QkRoom3x6 {
    pub(super) label: String,
    pub(super) q: [[f64; 6]; 3],
    pub(super) k: [[f64; 6]; 3],
    pub(super) words: BTreeMap<String, [f64; 6]>,
    pub(super) pairs: BTreeSet<(String, String)>,
    /// Soft-aligned reverse links inside a composite branch (preserves forward > reverse
    /// asymmetry while allowing reverse natural-language QA inside the same composite room).
    pub(super) soft_pairs: BTreeSet<(String, String)>,
    /// Explicit V-conflict antipodal repulsion constraints (`dot(Q u_a, K u_b) -> -1.0`).
    pub(super) neg_pairs: BTreeSet<(String, String)>,
    seed: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum QkDirection {
    /// Forward directed query: `p = Q u_anchor`, match against candidate `K u_w`.
    Forward,
    /// Reverse directed query: `p = K u_anchor`, match against candidate `Q u_w`.
    Reverse,
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn mat3x6_mul_vec6(m: &[[f64; 6]; 3], v: &[f64; 6]) -> Vector {
    let mut out = [0.0; 3];
    for r in 0..3 {
        let mut s = 0.0;
        for c in 0..6 {
            s += m[r][c] * v[c];
        }
        out[r] = s;
    }
    out
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn unit6(mut v: [f64; 6]) -> [f64; 6] {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > 1e-12 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

#[inline]
fn unit_sphere_grad(v: Vector, fallback_u: &[f64; 6]) -> Vector {
    let n = norm3(v);
    let dir = if n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        let hi = [fallback_u[0], fallback_u[1], fallback_u[2]];
        let hn = norm3(hi);
        if hn > 1e-12 {
            [hi[0] / hn, hi[1] / hn, hi[2] / hn]
        } else {
            let lo = [fallback_u[3], fallback_u[4], fallback_u[5]];
            let ln = norm3(lo);
            if ln > 1e-12 {
                [lo[0] / ln, lo[1] / ln, lo[2] / ln]
            } else {
                [1.0, 0.0, 0.0]
            }
        }
    };
    // Exact gradient of 0.5 * (||v|| - 1)^2: matches 0.5 * (||v||^2 - 1) * v to
    // first order near ||v|| = 1, while retaining unit outward pull at ||v|| -> 0
    // so large or antipodal rooms cannot collapse into the origin saddle point (B65).
    sub3(v, dir)
}

#[cfg_attr(not(test), allow(dead_code))]
impl QkRoom3x6 {
    pub(super) fn new(label: impl Into<String>, seed: u64) -> Self {
        let mut rng = FastRng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
        let init_m = |rng: &mut FastRng| {
            let mut m = [[0.0; 6]; 3];
            for row in &mut m {
                for val in row.iter_mut() {
                    *val = (rng.next_f64() * 2.0 - 1.0) * 0.4;
                }
            }
            m
        };
        Self {
            label: label.into(),
            q: init_m(&mut rng),
            k: init_m(&mut rng),
            words: BTreeMap::new(),
            pairs: BTreeSet::new(),
            soft_pairs: BTreeSet::new(),
            neg_pairs: BTreeSet::new(),
            seed,
        }
    }

    fn ensure_word(&mut self, w: &str) {
        if self.words.contains_key(w) {
            return;
        }
        // Deterministic 6D unit vector local to THIS room only.
        let mut h = self.seed ^ 0x517c_c1b7_2722_0a95;
        for b in w.as_bytes() {
            h = h.wrapping_mul(1_099_511_628_211).wrapping_add(*b as u64);
        }
        let mut rng = FastRng::new(h);
        let mut v = [0.0; 6];
        for x in &mut v {
            *x = rng.next_f64() * 2.0 - 1.0;
        }
        self.words.insert(w.to_owned(), unit6(v));
    }

    /// Observe a directed relation pair `(src -> dst)` inside THIS room (e.g. `刘邦 -> 韩信`
    /// or `大将军 -> 韩信` or `人物 -> 韩信`).
    pub(super) fn observe_pair(&mut self, src: &str, dst: &str) {
        self.ensure_word(src);
        self.ensure_word(dst);
        self.pairs.insert((src.to_owned(), dst.to_owned()));
    }

    /// Observe a soft reverse relation `(src -> dst)` inside a composite branch room:
    /// keeps reverse QA readable (`dot -> +0.75`) while maintaining directional asymmetry (`Q != K`).
    pub(super) fn observe_soft_pair(&mut self, src: &str, dst: &str) {
        if self.pairs.contains(&(src.to_owned(), dst.to_owned())) {
            return;
        }
        self.ensure_word(src);
        self.ensure_word(dst);
        self.soft_pairs.insert((src.to_owned(), dst.to_owned()));
    }

    /// Observe an explicit V-conflict antipodal repulsion `(src -/- dst)`:
    /// pushes `Q u_src` and `K u_dst` to opposite poles (`dot -> -1.0`, `||q + k|| -> 0`).
    pub(super) fn observe_neg_pair(&mut self, src: &str, dst: &str) {
        self.ensure_word(src);
        self.ensure_word(dst);
        self.neg_pairs.insert((src.to_owned(), dst.to_owned()));
    }

    /// Observe an ENTIRE coherent multi-sentence composite branch (1-hop + 2-hop clauses)
    /// into THIS single QK 3×6 room without fragmenting into isolated micro-relations:
    /// - Same-clause & earlier-to-later cross-clause links (`pos(a) <= pos(b)`) align tightly (`+1.0`),
    /// - Later-to-earlier links inside the same composite branch stay soft-positive (`+0.75`),
    ///   preserving causal order (`Q != K`) while supporting reverse QA.
    pub(super) fn observe_composite_branch(&mut self, clauses: &[Vec<String>]) {
        for clause in clauses {
            for (i, a) in clause.iter().enumerate() {
                for (j, b) in clause.iter().enumerate() {
                    if i <= j {
                        self.observe_pair(a, b);
                    } else {
                        self.observe_soft_pair(a, b);
                    }
                }
            }
        }
        for c_i in 0..clauses.len() {
            for c_j in (c_i + 1)..clauses.len() {
                for a in &clauses[c_i] {
                    for b in &clauses[c_j] {
                        self.observe_pair(a, b);
                        self.observe_soft_pair(b, a);
                    }
                }
            }
        }
    }

    /// Observe a V-conflict pair of expanded composite branches into ONE antipodal QK 3×6 room:
    /// same-branch members align (`dot -> +1.0`), cross-branch rivals oppose (`dot -> -1.0`).
    pub(super) fn observe_conflict_branches(&mut self, branch_a: &[String], branch_b: &[String]) {
        for a1 in branch_a {
            for a2 in branch_a {
                self.observe_pair(a1, a2);
            }
        }
        for b1 in branch_b {
            for b2 in branch_b {
                self.observe_pair(b1, b2);
            }
        }
        for a in branch_a {
            for b in branch_b {
                self.observe_neg_pair(a, b);
                self.observe_neg_pair(b, a);
            }
        }
    }

    /// Fit a composite QK 3×6 room (whole event branch OR V-conflict antipodal branch pair)
    /// via zero-Softmax local updates with zero cross-room mutation and zero averaging.
    /// Returns the worst residual across positive (`+1`), soft-reverse (`+0.75`), and
    /// explicit conflict repulsion (`-1`) constraints.
    pub(super) fn fit_composite(&mut self, steps: usize) -> f64 {
        if self.pairs.is_empty() && self.neg_pairs.is_empty() {
            return 0.0;
        }
        let vocab: Vec<String> = self.words.keys().cloned().collect();
        let lr_m = 0.02;
        let lr_u = 0.02;
        let mut final_worst = 0.0_f64;
        let tol = if self.soft_pairs.is_empty() { 1e-6 } else { 0.02 };
        let bump_worst = |worst: &mut f64, err: f64| {
            if err.is_finite() {
                *worst = worst.max(err);
            } else {
                *worst = f64::INFINITY;
            }
        };
        for _ in 0..steps {
            let mut worst = 0.0_f64;
            for src in &vocab {
                let Some(&u_src) = self.words.get(src) else {
                    continue;
                };
                let qv = mat3x6_mul_vec6(&self.q, &u_src);
                let mut dq = [0.0; 3];
                let mut touched = false;
                for dst in &vocab {
                    let key = (src.clone(), dst.clone());
                    let is_pos = self.pairs.contains(&key);
                    let is_neg = !is_pos && self.neg_pairs.contains(&key);
                    let is_soft = !is_pos && !is_neg && self.soft_pairs.contains(&key);
                    if !is_pos && !is_neg && !is_soft {
                        continue;
                    }
                    touched = true;
                    let Some(&u_dst) = self.words.get(dst) else {
                        continue;
                    };
                    let kv = mat3x6_mul_vec6(&self.k, &u_dst);
                    let (dq_pair, mut dk) = if is_pos {
                        // Align Q u_src == K u_dst on the unit sphere (`dot -> +1.0`).
                        let diff = sub3(qv, kv);
                        let nq = norm3(qv);
                        let nk = norm3(kv);
                        bump_worst(&mut worst, norm3(diff));
                        bump_worst(&mut worst, (nq - 1.0).abs());
                        bump_worst(&mut worst, (nk - 1.0).abs());
                        (
                            add3(diff, unit_sphere_grad(qv, &u_src)),
                            add3(scale3(diff, -1.0), unit_sphere_grad(kv, &u_dst)),
                        )
                    } else if is_neg {
                        // Exact antipodal V-conflict repulsion: `Q u_src == -K u_dst` (`dot -> -1.0`).
                        let sum = add3(qv, kv);
                        let nq = norm3(qv);
                        let nk = norm3(kv);
                        bump_worst(&mut worst, norm3(sum));
                        bump_worst(&mut worst, (nq - 1.0).abs());
                        bump_worst(&mut worst, (nk - 1.0).abs());
                        (
                            add3(sum, unit_sphere_grad(qv, &u_src)),
                            add3(sum, unit_sphere_grad(kv, &u_dst)),
                        )
                    } else {
                        // One-sided soft reverse floor (`dot >= 0.75`): keeps reverse QA readable
                        // without fighting forward exact alignment (`+1.0`).
                        let deficit = 0.75 - dot3(qv, kv);
                        if !deficit.is_finite() {
                            worst = f64::INFINITY;
                            ([0.0; 3], [0.0; 3])
                        } else if deficit > 0.0 {
                            worst = worst.max(deficit);
                            let g = -0.8 * deficit;
                            (scale3(kv, g), scale3(qv, g))
                        } else {
                            ([0.0; 3], [0.0; 3])
                        }
                    };
                    let dk_norm = norm3(dk);
                    if dk_norm > 0.5 {
                        dk = scale3(dk, 0.5 / dk_norm);
                    }
                    dq = add3(dq, dq_pair);
                    let mut du_dst = [0.0; 6];
                    for r in 0..3 {
                        for c in 0..6 {
                            du_dst[c] += self.k[r][c] * dk[r];
                            self.k[r][c] -= lr_m * dk[r] * u_dst[c];
                        }
                    }
                    let mut next_u = u_dst;
                    for c in 0..6 {
                        next_u[c] -= lr_u * du_dst[c];
                    }
                    self.words.insert(dst.clone(), unit6(next_u));
                }
                if touched {
                    let dq_norm = norm3(dq);
                    if dq_norm > 0.5 {
                        dq = scale3(dq, 0.5 / dq_norm);
                    }
                    let mut du_src = [0.0; 6];
                    for r in 0..3 {
                        for c in 0..6 {
                            du_src[c] += self.q[r][c] * dq[r];
                            self.q[r][c] -= lr_m * dq[r] * u_src[c];
                        }
                    }
                    let mut next_u = u_src;
                    for c in 0..6 {
                        next_u[c] -= lr_u * du_src[c];
                    }
                    self.words.insert(src.clone(), unit6(next_u));
                }
            }
            final_worst = worst;
            if worst < tol {
                break;
            }
        }
        final_worst
    }

    /// Fit ONLY this room's asymmetric `(Q, K)` dual 3×6 matrices & local 6D vectors
    /// via zero-Softmax sparse ReLU² local updates (zero cross-room mutation, zero averaging).
    /// Returns the final worst residual so callers can freeze & split on 3D saturation/conflict.
    pub(super) fn fit_local(&mut self, steps: usize) -> f64 {
        if self.pairs.is_empty() {
            return 0.0;
        }
        let vocab: Vec<String> = self.words.keys().cloned().collect();
        let lr_m = 0.04;
        let lr_u = 0.03;
        let mut final_worst = 0.0_f64;
        for _ in 0..steps {
            let mut worst = 0.0_f64;
            for src in &vocab {
                let Some(&u_src) = self.words.get(src) else {
                    continue;
                };
                // Only update anchors that actually appear as sources in this room.
                if !self.pairs.iter().any(|(s, _)| s == src) {
                    continue;
                }
                let qv = mat3x6_mul_vec6(&self.q, &u_src);
                let mut dq = [0.0; 3];
                for dst in &vocab {
                    let Some(&u_dst) = self.words.get(dst) else {
                        continue;
                    };
                    let kv = mat3x6_mul_vec6(&self.k, &u_dst);
                    let is_pos = self.pairs.contains(&(src.clone(), dst.clone()));
                    if is_pos {
                        // Direct 3D proximity alignment: pull `Q u_src` and `K u_dst` together
                        // onto the unit 3D sphere (`||q - k|| -> 0`, `dot -> +1`).
                        let diff = sub3(qv, kv);
                        let err = norm3(diff);
                        worst = worst.max(err);
                        let mut dk = scale3(diff, -1.0);
                        let mut dq_pair = diff;
                        // Keep unit norm on both projected 3D endpoints so dot == +1 and dist == 0.
                        let nq2 = dot3(qv, qv);
                        let nk2 = dot3(kv, kv);
                        dq_pair = add3(dq_pair, scale3(qv, 0.5 * (nq2 - 1.0)));
                        dk = add3(dk, scale3(kv, 0.5 * (nk2 - 1.0)));
                        dq = add3(dq, dq_pair);
                        // Update K and u_dst locally.
                        let mut du_dst = [0.0; 6];
                        for r in 0..3 {
                            for c in 0..6 {
                                du_dst[c] += self.k[r][c] * dk[r];
                                self.k[r][c] -= lr_m * dk[r] * u_dst[c];
                            }
                        }
                        let mut next_u = u_dst;
                        for c in 0..6 {
                            next_u[c] -= lr_u * du_dst[c];
                        }
                        self.words.insert(dst.clone(), unit6(next_u));
                    } else {
                        // Zero-Softmax ReLU² negative repulsion (including self `a -> a`
                        // and unverified reverse `b -> a`!): push `dot(q, k) <= -0.15`.
                        let z = dot3(qv, kv) + 0.15;
                        if z > 0.0 {
                            worst = worst.max(z);
                            let g = 2.0 * z;
                            dq = add3(dq, scale3(kv, g));
                            let dk = scale3(qv, g);
                            let mut du_dst = [0.0; 6];
                            for r in 0..3 {
                                for c in 0..6 {
                                    du_dst[c] += self.k[r][c] * dk[r];
                                    self.k[r][c] -= lr_m * 0.5 * dk[r] * u_dst[c];
                                }
                            }
                            let mut next_u = u_dst;
                            for c in 0..6 {
                                next_u[c] -= lr_u * 0.5 * du_dst[c];
                            }
                            self.words.insert(dst.clone(), unit6(next_u));
                        }
                    }
                }
                let mut du_src = [0.0; 6];
                for r in 0..3 {
                    for c in 0..6 {
                        du_src[c] += self.q[r][c] * dq[r];
                        self.q[r][c] -= lr_m * dq[r] * u_src[c];
                    }
                }
                let mut next_u = u_src;
                for c in 0..6 {
                    next_u[c] -= lr_u * du_src[c];
                }
                self.words.insert(src.clone(), unit6(next_u));
            }
            final_worst = worst;
            if worst < 0.02 {
                break;
            }
        }
        final_worst
    }

    pub(super) fn query_pos(&self, w: &str) -> Option<Vector> {
        self.words.get(w).map(|u| mat3x6_mul_vec6(&self.q, u))
    }

    pub(super) fn key_pos(&self, w: &str) -> Option<Vector> {
        self.words.get(w).map(|u| mat3x6_mul_vec6(&self.k, u))
    }

    /// Rigid `SO(3)` compass alignment (`Q <- R·Q`, `K <- R·K`):
    /// Strictly preserves every intra-room dot product and Euclidean distance to machine
    /// precision while aligning the room's random initial orientation onto `target_axis`
    /// so cross-room blocks `(r, c)` in `D×D` transfer cleanly across unseen lessons!
    pub(super) fn rotate_so3(&mut self, rot: &Matrix) {
        let mul3x6 = |r: &Matrix, m: &[[f64; 6]; 3]| {
            let mut out = [[0.0; 6]; 3];
            for i in 0..3 {
                for j in 0..6 {
                    out[i][j] = r[i][0] * m[0][j] + r[i][1] * m[1][j] + r[i][2] * m[2][j];
                }
            }
            out
        };
        self.q = mul3x6(rot, &self.q);
        self.k = mul3x6(rot, &self.k);
    }

    /// Align the room's primary anchor word (`K u_anchor`) onto `target_axis` via rigid `SO(3)`.
    pub(super) fn align_anchor_to_axis(&mut self, anchor_word: &str, target_axis: Vector) -> bool {
        let Some(v) = self.key_pos(anchor_word) else {
            return false;
        };
        if norm3(v) <= 1e-6 {
            return false;
        }
        let rot = align_so3_single(unit3(v), unit3(target_axis));
        self.rotate_so3(&rot);
        true
    }

    /// Map `anchor` into a 3D target position `p_r ∈ R^3` inside THIS room, then directly
    /// score every candidate word `w` in THIS room via `dot3(p_r, v_w)` + 3D Euclidean distance.
    pub(super) fn query_candidates(
        &self,
        anchor: &str,
        dir: QkDirection,
        min_dot: f64,
        max_dist: f64,
    ) -> Vec<(String, f64, f64)> {
        let target = match dir {
            QkDirection::Forward => self.query_pos(anchor),
            QkDirection::Reverse => self.key_pos(anchor),
        };
        let Some(p) = target else {
            return Vec::new();
        };
        let mut hits = Vec::new();
        for (w, u) in &self.words {
            let v = match dir {
                QkDirection::Forward => mat3x6_mul_vec6(&self.k, u),
                QkDirection::Reverse => mat3x6_mul_vec6(&self.q, u),
            };
            let dot = dot3(p, v);
            let dist = norm3(sub3(p, v));
            if dot >= min_dot && dist <= max_dist {
                hits.push((w.clone(), dot, dist));
            }
        }
        hits.sort_by(|a, b| a.2.total_cmp(&b.2).then(b.1.total_cmp(&a.1)));
        hits
    }
}

/// Strict cross-room dot-product intersection (ZERO averaging, ZERO cross-space vector addition!):
/// Each room independently maps its clue into its own 3D target position `p_r` and filters
/// candidates by direct dot product + 3D distance. A word survives ONLY if it passes EVERY
/// active room (1-vote veto on any mismatch or contradiction).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn intersect_qk_queries(
    queries: &[(&QkRoom3x6, &str, QkDirection)],
    min_dot: f64,
    max_dist: f64,
) -> Vec<(String, f64, f64)> {
    if queries.is_empty() {
        return Vec::new();
    }
    let mut surviving: Option<BTreeMap<String, (f64, f64)>> = None;
    for &(room, anchor, dir) in queries {
        let hits: BTreeMap<String, (f64, f64)> = room
            .query_candidates(anchor, dir, min_dot, max_dist)
            .into_iter()
            .map(|(w, dot, dist)| (w, (dot, dist)))
            .collect();
        surviving = Some(match surviving {
            None => hits,
            Some(prev) => prev
                .into_iter()
                .filter_map(|(w, (min_d, max_e))| {
                    hits.get(&w)
                        .map(|&(d, e)| (w, (min_d.min(d), max_e.max(e))))
                })
                .collect(),
        });
    }
    let mut out: Vec<(String, f64, f64)> = surviving
        .unwrap_or_default()
        .into_iter()
        .map(|(w, (min_d, max_e))| (w, min_d, max_e))
        .collect();
    // Rank survivors by tightest worst-case dot/distance (NEVER average across rooms!).
    out.sort_by(|a, b| a.2.total_cmp(&b.2).then(b.1.total_cmp(&a.1)));
    out
}

/// Residual-gated QK 3×6 Space Bank:
/// Enforces HermitCrab's physical zero-forgetting boundary — whenever adding a directed
/// pair `(src -> dst)` saturates the active 3×6 cell (exceeds `max_pairs` OR causes a
/// reversal conflict / residual > `max_residual`), the old cell is FROZEN untouched
/// (0-bit drift!) and a fresh sibling `QkRoom3x6` cell is spawned.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, Default)]
pub(super) struct QkSpaceBank {
    pub(super) rooms: Vec<QkRoom3x6>,
    prefix: String,
    seed: u64,
    max_pairs_per_room: usize,
    max_residual: f64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl QkSpaceBank {
    pub(super) fn new(prefix: impl Into<String>, seed: u64, max_pairs_per_room: usize, max_residual: f64) -> Self {
        Self {
            rooms: Vec::new(),
            prefix: prefix.into(),
            seed,
            max_pairs_per_room: max_pairs_per_room.max(2),
            max_residual,
        }
    }

    /// Observe a directed pair `(src -> dst)` with automatic freeze-and-split on conflict
    /// (such as reverse pair `dst -> src` or 3D saturation). Never mutates frozen cells.
    pub(super) fn observe_directed(&mut self, src: &str, dst: &str, fit_steps: usize) -> usize {
        if src == dst {
            return 0;
        }
        // Check if already stored in any existing cell.
        for (idx, r) in self.rooms.iter().enumerate() {
            if r.pairs.contains(&(src.to_owned(), dst.to_owned())) {
                return idx;
            }
        }
        // Try admitting into the latest active cell ONLY if it is below capacity AND does
        // not contain a direct reversal conflict (`dst -> src`) AND stays within residual gate.
        if let Some(last) = self.rooms.last_mut() {
            let has_reverse = last.pairs.contains(&(dst.to_owned(), src.to_owned()));
            if !has_reverse && last.pairs.len() < self.max_pairs_per_room {
                let snapshot = last.clone();
                last.observe_pair(src, dst);
                let res = last.fit_local(fit_steps);
                if res <= self.max_residual {
                    return self.rooms.len() - 1;
                }
                // Roll back & freeze old cell untouched (0-bit forgetting!).
                *last = snapshot;
            }
        }
        // Spawn a fresh sibling QK 3×6 cell.
        let idx = self.rooms.len();
        let mut cell = QkRoom3x6::new(
            format!("{}#{idx}", self.prefix),
            self.seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9e37_79b9)),
        );
        cell.observe_pair(src, dst);
        cell.fit_local(fit_steps);
        self.rooms.push(cell);
        idx
    }

    /// Query across all sibling cells in this bank without collapsing rooms.
    pub(super) fn query_candidates(
        &self,
        anchor: &str,
        dir: QkDirection,
        min_dot: f64,
        max_dist: f64,
    ) -> Vec<(String, f64, f64)> {
        let mut best: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        for room in &self.rooms {
            for (w, dot, dist) in room.query_candidates(anchor, dir, min_dot, max_dist) {
                best.entry(w)
                    .and_modify(|e| {
                        if dist < e.1 {
                            *e = (dot, dist);
                        }
                    })
                    .or_insert((dot, dist));
            }
        }
        let mut out: Vec<(String, f64, f64)> = best
            .into_iter()
            .map(|(w, (dot, dist))| (w, dot, dist))
            .collect();
        out.sort_by(|a, b| a.2.total_cmp(&b.2).then(b.1.total_cmp(&a.1)));
        out
    }
}

/// Direction-free cross-room strict intersection excluding the clue words themselves
/// (for composite event rooms where `a -> a` anchor confirmation is positive inside QA
/// matching, while reverse entity lookup asks for OTHER words co-bound in the composite).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn intersect_qk_auto_other(
    queries: &[(&QkRoom3x6, &str)],
    min_dot: f64,
    max_dist: f64,
) -> Vec<(String, f64, f64)> {
    let clues: BTreeSet<&str> = queries.iter().map(|&(_, a)| a).collect();
    intersect_qk_auto(queries, min_dot, max_dist)
        .into_iter()
        .filter(|(w, _, _)| !clues.contains(w.as_str()))
        .collect()
}

/// Direction-free cross-room strict intersection (NO hardcoded `Forward`/`Reverse` rules!):
/// Each room tests both its Q->K (`Forward`) and K->Q (`Reverse`) projections on `clue`;
/// cross-room strict intersection automatically eliminates whichever direction fails to
/// intersect with the other active relation rooms!
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn intersect_qk_auto(
    queries: &[(&QkRoom3x6, &str)],
    min_dot: f64,
    max_dist: f64,
) -> Vec<(String, f64, f64)> {
    if queries.is_empty() {
        return Vec::new();
    }
    let mut surviving: Option<BTreeMap<String, (f64, f64)>> = None;
    for &(room, anchor) in queries {
        let mut hits: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        for dir in [QkDirection::Forward, QkDirection::Reverse] {
            for (w, dot, dist) in room.query_candidates(anchor, dir, min_dot, max_dist) {
                hits.entry(w)
                    .and_modify(|e| {
                        if dist < e.1 {
                            *e = (dot, dist);
                        }
                    })
                    .or_insert((dot, dist));
            }
        }
        surviving = Some(match surviving {
            None => hits,
            Some(prev) => prev
                .into_iter()
                .filter_map(|(w, (min_d, max_e))| {
                    hits.get(&w)
                        .map(|&(d, e)| (w, (min_d.min(d), max_e.max(e))))
                })
                .collect(),
        });
    }
    let mut out: Vec<(String, f64, f64)> = surviving
        .unwrap_or_default()
        .into_iter()
        .map(|(w, (min_d, max_e))| (w, min_d, max_e))
        .collect();
    out.sort_by(|a, b| a.2.total_cmp(&b.2).then(b.1.total_cmp(&a.1)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Dynamic3x6Engine;

    fn make_tok(text: &str, grounded: Vec<(usize, Vector)>) -> Token {
        Token {
            text: text.into(),
            grounded,
            memory: None,
            raw: [1., 0., 0.],
            prior: vec![],
            inferred: vec![],
            tags: vec![],
            postings: vec![],
            feedback: vec![],
            incoming: vec![],
            referenced: false,
        }
    }

    #[test]
    fn reused_and_verified_svo_combination_crystallizes_recursively_l1_and_l2() {
        // 3 base 3x6 slot rooms: Subject(0), Verb(1), Object(2) + Mood(3) for L2!
        let mut eng = Dynamic3x6Engine::scratch(31);
        let intern_all = |e: &mut Dynamic3x6Engine, ws: &[&str]| -> Vec<u32> {
            ws.iter().map(|w| e.get_or_intern_word(w).0).collect()
        };
        let sub_ids = intern_all(&mut eng, &["韩信", "刘邦", "小雀", "小燕"]);
        let verb_ids = intern_all(&mut eng, &["走进", "来到", "站在"]);
        let obj_ids = intern_all(&mut eng, &["圆池", "方池", "营中", "帐里"]);
        let mood_ids = intern_all(&mut eng, &["高兴", "伤心", "开心", "难过"]);

        let s_sub = eng.add_slot_space("S#0".into(), "sub".into(), &sub_ids) as usize;
        let s_verb = eng.add_slot_space("S#1".into(), "verb".into(), &verb_ids) as usize;
        let s_obj = eng.add_slot_space("S#2".into(), "obj".into(), &obj_ids) as usize;
        let s_mood = eng.add_slot_space("S#3".into(), "mood".into(), &mood_ids) as usize;

        let mut known = BTreeMap::<String, Vec<(usize, Vector)>>::new();
        let mut meta = BTreeMap::<usize, blocks::RoomInfo>::new();
        for sp in &eng.spaces {
            let slot = sp.space_id as usize;
            let mut members = Vec::new();
            for &wid in &sp.members {
                let y = unit3(sp.project_local(eng.get_word_vec(wid, sp.space_id).unwrap()));
                let w = eng.id_to_word[wid as usize].clone();
                known.entry(w.clone()).or_default().push((slot, y));
                members.push(w);
            }
            meta.insert(
                slot,
                blocks::RoomInfo {
                    slot,
                    label: sp.name.clone(),
                    dim: "3x6·槽".into(),
                    members,
                },
            );
        }

        // Snapshot frozen base coordinates before crystallization (must stay bit-identical!)
        let base_snapshot = known.clone();

        // 4 distinct training realizations of [Subject, Verb, Object, Mood]
        // (NEVER sees "韩信 站在 圆池" together!)
        let sentences: Vec<Vec<String>> = vec![
            vec!["韩信", "走进", "营中", "高兴"],
            vec!["刘邦", "来到", "帐里", "开心"],
            vec!["小雀", "站在", "圆池", "高兴"],
            vec!["小燕", "走进", "方池", "伤心"],
        ]
        .into_iter()
        .map(|v| v.into_iter().map(str::to_owned).collect())
        .collect();

        let bank = RelationChunkBank::crystallize(&sentences, &known, &meta, 31, 2, 3, 3, 16);
        assert_eq!(known, base_snapshot, "base rooms must remain frozen");

        // L1 must crystallize the 3-way [S#0, S#1, S#2] ("主+谓+宾") into ONE relation word!
        let svo = bank
            .words
            .iter()
            .find(|w| w.level == 1 && w.constituents == vec![s_sub, s_verb, s_obj])
            .expect("expected L1 crystallized SVO relation word K#");
        assert_eq!(svo.reuse_count, 4);
        assert_eq!(svo.realization_count, 4);
        assert!(svo.check_verified >= 1);

        // L2 must recursively crystallize [K#(SVO), S#3(Mood)] into a Level-2 relation word K2#!
        let l2 = bank
            .words
            .iter()
            .find(|w| w.level == 2 && w.constituents == vec![svo.chunk_slot, s_mood])
            .expect("expected recursive L2 crystallized relation word K2#");
        assert!(l2.check_verified >= 1);

        // Unseen cross-domain combination: 「韩信 站在 圆池 伤心」 must fire BOTH K#(L1) AND K2#(L2)!
        let mut unseen: Vec<Token> = ["韩信", "站在", "圆池", "伤心"]
            .into_iter()
            .map(|w| make_tok(w, known[w].clone()))
            .collect();
        bank.apply(&mut unseen);
        // Full unseen SVO (`韩信 站在 圆池`) fires K#0 AND reverse-decodes ALL 3 roles!
        let y_svo = unseen[2]
            .grounded
            .iter()
            .find(|&&(s, _)| s == svo.chunk_slot)
            .expect("unseen 「韩信 站在 圆池」 must fire L1 relation word K# as ONE 3D atom")
            .1;
        assert_eq!(svo.decode_constituents(y_svo), vec![s_sub, s_verb, s_obj]);
        assert!(svo.missing_constituents(y_svo).is_empty());
        assert!(
            unseen[3].grounded.iter().any(|&(s, _)| s == l2.chunk_slot),
            "unseen 「韩信 站在 圆池 伤心」 must recursively fire L2 relation word K2#"
        );

        // Partial syntax (`主+谓`: 「韩信 站在」) ALSO belongs to the SAME K#0 relation word,
        // aligns positively with full SVO (`cos > 0.70`), AND losslessly reverse-decodes
        // active=[主, 谓] & missing=[宾]!
        let mut sv_only: Vec<Token> = ["韩信", "站在"]
            .into_iter()
            .map(|w| make_tok(w, known[w].clone()))
            .collect();
        bank.apply(&mut sv_only);
        let y_sv = sv_only[1]
            .grounded
            .iter()
            .find(|&&(s, _)| s == svo.chunk_slot)
            .expect("partial SV 「韩信 站在」 must softly activate the SAME syntax word K#0")
            .1;
        assert!(
            dot3(y_sv, y_svo) > 0.70,
            "SV and SVO must belong to the same 3D family, got cos={}",
            dot3(y_sv, y_svo)
        );
        assert_eq!(svo.decode_constituents(y_sv), vec![s_sub, s_verb]);
        assert_eq!(svo.missing_constituents(y_sv), vec![s_obj]);

        // Partial VO (`谓+宾`: 「站在 圆池」) also activates K#0 and reverse-decodes active=[谓, 宾], missing=[主]!
        let mut vo_only: Vec<Token> = ["站在", "圆池"]
            .into_iter()
            .map(|w| make_tok(w, known[w].clone()))
            .collect();
        bank.apply(&mut vo_only);
        let y_vo = vo_only[1]
            .grounded
            .iter()
            .find(|&&(s, _)| s == svo.chunk_slot)
            .expect("partial VO 「站在 圆池」 must softly activate K#0")
            .1;
        assert_eq!(svo.decode_constituents(y_vo), vec![s_verb, s_obj]);
        assert_eq!(svo.missing_constituents(y_vo), vec![s_sub]);

        // Single isolated word (`韩信`, 1-of-3) must NOT falsely fire K#0!
        let mut single: Vec<Token> = vec![make_tok("韩信", known["韩信"].clone())];
        bank.apply(&mut single);
        assert!(
            !single[0].grounded.iter().any(|&(s, _)| s == svo.chunk_slot),
            "single isolated word must not fire a multi-constituent syntax relation word"
        );
    }

    #[test]
    fn interwoven_many_to_many_intersection_solves_underdetermined_and_matches_by_dot() {
        // 4 underlying 3D relation slots: r0, r1, r2 are ACTIVE; r3 is ABSENT (0)!
        let mut rng = FastRng::new(2026);
        let v0 = unit3([1.0, 0.2, -0.1]);
        let v1 = unit3([-0.2, 1.0, 0.3]);
        let v2 = unit3([0.1, -0.3, 1.0]);
        let v3_unused = unit3([0.6, 0.6, -0.5]);
        let true_x = [v0, v1, v2, [0.0; 3]];

        // Build 4 interwoven upper relation words sharing overlapping subsets of {r0, r1, r2, r3}.
        // Notice K0 alone weaves ALL 4 slots into 3D (underdetermined: 3 eqs for 12 unknowns!),
        // while intersecting K0 ∩ K1 ∩ K2 ∩ K3 uniquely recovers all 4 underlying 3D vectors!
        let make_word = |chunk_slot: usize, constituents: Vec<usize>, rng: &mut FastRng| {
            let bridges: Vec<Matrix> = (0..constituents.len())
                .map(|_| rng.rand_orthonormal_3x3())
                .collect();
            let role_axes = rng.rand_orthonormal_3x3();
            RelationWord3D {
                chunk_slot,
                level: 1,
                label: format!("K#{chunk_slot}"),
                dim: "3x6·合".into(),
                constituents: constituents.clone(),
                constituent_labels: constituents.iter().map(|c| format!("S#{c}")).collect(),
                role_axes,
                target_dir: role_axes[0],
                bridges,
                cone_locked: vec![true; constituents.len()],
                reuse_count: 4,
                realization_count: 4,
                check_verified: 1,
            }
        };
        let k0 = make_word(20_000, vec![0, 1, 2, 3], &mut rng);
        let k1 = make_word(20_001, vec![0, 1], &mut rng);
        let k2 = make_word(20_002, vec![1, 2, 3], &mut rng);
        let k3 = make_word(20_003, vec![0, 2], &mut rng);
        let k4 = make_word(20_004, vec![2, 3], &mut rng);

        let forward = |w: &RelationWord3D, xs: &[Vector; 4]| -> Vector {
            w.constituents
                .iter()
                .zip(&w.bridges)
                .fold([0.0; 3], |acc, (&c, r)| add3(acc, mat3x3_mul_vec3(r, xs[c])))
        };
        let y0 = forward(&k0, &true_x);
        let y1 = forward(&k1, &true_x);
        let y2 = forward(&k2, &true_x);
        let y3 = forward(&k3, &true_x);
        let y4 = forward(&k4, &true_x);

        let bank = RelationChunkBank {
            words: vec![k0, k1, k2, k3, k4],
            meta: BTreeMap::new(),
        };

        // 1) K0 alone is underdetermined: minimum-norm pseudoinverse spreads energy equally
        //    across all 4 slots (e0 == e1 == e2 == e3), unable to tell active from absent!
        let under = bank.solve_intersection(&[(20_000, y0)], 1e-4).unwrap();
        let e0_alone = under.components.iter().find(|c| c.slot == 0).unwrap().energy;
        let e3_alone = under.components.iter().find(|c| c.slot == 3).unwrap().energy;
        assert!(
            (e3_alone - e0_alone).abs() < 1e-4,
            "single 4-way word must be completely underdetermined (e0={e0_alone}, e3={e3_alone})"
        );

        // 2) Intersecting interwoven upper words K0..K4 with noisy observations (NOT exact equality!)
        //    still recovers exact active slots {0, 1, 2} and suppresses absent slot {3}!
        let noisy = |v: Vector, d: Vector| add3(v, scale3(d, 0.08));
        let sol = bank
            .solve_intersection(
                &[
                    (20_000, noisy(y0, [0.3, -0.5, 0.2])),
                    (20_001, noisy(y1, [-0.4, 0.2, 0.3])),
                    (20_002, noisy(y2, [0.2, 0.4, -0.3])),
                    (20_003, noisy(y3, [-0.2, -0.3, 0.4])),
                    (20_004, noisy(y4, [0.5, 0.1, -0.2])),
                ],
                1e-4,
            )
            .unwrap();
        assert!(
            sol.residual < 0.08,
            "consistent noisy intersection must stay closed-loop, got residual={}",
            sol.residual
        );
        let e_of = |slot: usize| sol.components.iter().find(|c| c.slot == slot).unwrap().energy;
        assert!(e_of(0) > 0.85 && e_of(1) > 0.85 && e_of(2) > 0.85);
        assert!(e_of(3) < 0.12, "absent slot 3 must vanish at intersection, got {}", e_of(3));

        // 3) Direct 3D proximity matching: close direction (cos >= 0.85) + close Euclidean
        //    distance (||x* - v|| <= 0.35), naturally rejecting mismatched-length distractors!
        let vocab_candidates = vec![
            ("主:韩信".to_string(), v0),
            ("同向过小模长".to_string(), scale3(v0, 0.25)),
            ("同向过大模长".to_string(), scale3(v0, 4.0)),
            ("谓:站在".to_string(), v1),
            ("宾:圆池".to_string(), v2),
            ("补:无关".to_string(), v3_unused),
        ];
        let hit0 = sol.match_slot_near(0, &vocab_candidates, 0.5, 0.85, 0.35);
        let hit1 = sol.match_slot_near(1, &vocab_candidates, 0.5, 0.85, 0.35);
        let hit2 = sol.match_slot_near(2, &vocab_candidates, 0.5, 0.85, 0.35);
        let hit3 = sol.match_slot_near(3, &vocab_candidates, 0.5, 0.85, 0.35);
        assert_eq!(hit0.len(), 1, "far-distance distractors must be rejected: {hit0:?}");
        assert_eq!(hit0[0].0, "主:韩信");
        assert!(hit0[0].2 <= 0.35, "3D Euclidean distance must be small");
        assert_eq!(hit1[0].0, "谓:站在");
        assert_eq!(hit2[0].0, "宾:圆池");
        assert!(hit3.is_empty(), "absent slot 3 must yield no match");

        // 4) Contradictory upper observations (flipping y1 to -y1) trigger high closed-loop residual!
        let conflict = bank
            .solve_intersection(
                &[
                    (20_000, y0),
                    (20_001, scale3(y1, -1.0)),
                    (20_002, y2),
                    (20_003, y3),
                    (20_004, y4),
                ],
                1e-4,
            )
            .unwrap();
        assert!(
            conflict.residual > 0.30,
            "contradictory upper relation words must raise high residual, got {}",
            conflict.residual
        );
    }

    #[test]
    fn abstract_relation_layer_strips_differences_and_preserves_antipodal_polarity() {
        // Two distinct lessons both converge ("殊途同归") with different extra roles:
        // Lesson 1 core = [PassageFact, PassageContrast, GlobalSlot]
        // Lesson 2 core = [PassageFact, PassageContrast, PassageSlot]
        // Contrastive stripping ("找不同去成分") must extract the invariant shared core
        // [PassageFact, PassageContrast] and crystallize A#0 (`3x6·抽`).
        let witnesses = vec![
            (
                "课甲".to_string(),
                vec![RoleClass::PassageFact, RoleClass::PassageContrast, RoleClass::GlobalSlot],
                3,
            ),
            (
                "课乙".to_string(),
                vec![RoleClass::PassageFact, RoleClass::PassageContrast, RoleClass::PassageSlot],
                2,
            ),
        ];
        let bank = AbstractRelationBank::discover(&witnesses, 31, 4);
        assert_eq!(bank.words.len(), 1);
        let a0 = &bank.words[0];
        assert_eq!(a0.label, "A#0");
        assert_eq!(a0.core_roles, vec![RoleClass::PassageFact, RoleClass::PassageContrast]);
        assert_eq!(a0.passage_support, 2);

        // Verify A#0 preserves antipodal polarity between branch A (+e) and branch B (-e)!
        let info_p0 = blocks::RoomInfo {
            slot: 10_000,
            label: "P#0".into(),
            dim: "3x6".into(),
            members: vec!["小雀".into()],
        };
        let info_pv0 = blocks::RoomInfo {
            slot: 10_020,
            label: "PV#0".into(),
            dim: "3x6·斥".into(),
            members: vec!["小雀".into(), "小燕".into()],
        };
        let mk = |text: &str, grounded: Vec<(usize, Vector)>| Token {
            text: text.into(),
            raw: [1., 0., 0.],
            inferred: vec![],
            tags: vec![],
            postings: vec![],
            feedback: vec![],
            referenced: false,
            memory: None,
            prior: vec![],
            grounded,
            incoming: vec![],
        };
        let mut toks = vec![
            mk("小雀", vec![(10_000, [1., 0., 0.]), (10_020, [1., 0., 0.])]),
            mk("？", vec![]),
            mk("圆", vec![(10_000, [0., 1., 0.]), (10_020, [1., 0., 0.])]),
            mk("方", vec![(10_020, [-1., 0., 0.])]),
        ];
        bank.apply(&mut toks, |id| match id {
            10_000 => Some(&info_p0),
            10_020 => Some(&info_pv0),
            _ => None,
        });
        let va_que = toks[0].grounded.iter().find(|&&(s, _)| s == a0.slot).unwrap().1;
        let va_yuan = toks[2].grounded.iter().find(|&&(s, _)| s == a0.slot).unwrap().1;
        let va_fang = toks[3].grounded.iter().find(|&&(s, _)| s == a0.slot).unwrap().1;
        assert!((dot3(va_que, va_yuan) - 1.0).abs() < 1e-6);
        assert!(dot3(va_que, va_fang) < -0.5, "antipodal branch must stay opposed in A#0");
    }

    #[test]
    fn qk_3x6_room_mapping_and_cross_room_intersection_resolves_hanxin() {
        // Probe P7 (Natural-language QA, NO <MASK> token!):
        // Question: "谁被刘邦封为大将军？" -> clues {人物, 刘邦->?, 大将军->?} -> 韩信
        // Reverse:  "谁封韩信为大将军？"   -> clues {人物, ?->韩信}           -> 刘邦
        // Three independent 3x6 QK relation spaces (never sharing one coordinate system!):
        //   1) Role room (`人物房`): knows all persons {韩信, 刘邦, 萧何, 项羽, 范增}
        //   2) Directed appointment room (`封赏房`): 刘邦->韩信, 刘邦->萧何, 项羽->范增
        //   3) Directed title room (`职位房`): 大将军->韩信, 丞相->萧何, 亚父->范增
        let mut role_room = QkRoom3x6::new("S#人物", 101);
        for person in ["韩信", "刘邦", "萧何", "项羽", "范增"] {
            role_room.observe_pair("人物", person);
        }
        role_room.fit_local(400);

        let mut appoint_room = QkRoom3x6::new("R#封赏", 202);
        appoint_room.observe_pair("刘邦", "韩信");
        appoint_room.observe_pair("刘邦", "萧何");
        appoint_room.observe_pair("项羽", "范增");
        appoint_room.fit_local(500);

        let mut title_room = QkRoom3x6::new("R#职位", 303);
        title_room.observe_pair("大将军", "韩信");
        title_room.observe_pair("丞相", "萧何");
        title_room.observe_pair("亚父", "范增");
        title_room.fit_local(500);

        // Snapshot frozen rooms before touching any new unrelated room!
        let frozen_appoint = appoint_room.clone();
        let frozen_title = title_room.clone();

        // 1) Role relation alone narrows down to persons (cannot guess which specific person).
        let role_hits: BTreeSet<String> = role_room
            .query_candidates("人物", QkDirection::Forward, 0.70, 0.75)
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert!(role_hits.contains("韩信") && role_hits.contains("萧何") && role_hits.contains("刘邦"));

        // 2) Directed QK 3x6 `封赏房` from 刘邦 -> finds {韩信, 萧何}, REJECTS self (`刘邦`) & `项羽`/`范增`!
        let liubang_targets: BTreeSet<String> = appoint_room
            .query_candidates("刘邦", QkDirection::Forward, 0.70, 0.75)
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert_eq!(
            liubang_targets,
            BTreeSet::from(["韩信".to_string(), "萧何".to_string()]),
            "QK 3x6 must preserve directionality and reject self-aliasing 刘邦->刘邦"
        );

        // 3) Strict cross-room dot-product intersection (ZERO averaging, ZERO cross-space sum):
        //    `人物房 ∩ (刘邦 -> ?) ∩ (大将军 -> ?)` uniquely locks onto `韩信`!
        let ans = intersect_qk_queries(
            &[
                (&role_room, "人物", QkDirection::Forward),
                (&appoint_room, "刘邦", QkDirection::Forward),
                (&title_room, "大将军", QkDirection::Forward),
            ],
            0.70,
            0.75,
        );
        assert_eq!(ans.len(), 1, "intersection must uniquely select 韩信: {ans:?}");
        assert_eq!(ans[0].0, "韩信");

        // 4) Reverse direction ("谁封韩信为大将军？"): K(韩信) -> Q(?) uniquely locks onto `刘邦`!
        let rev = intersect_qk_queries(
            &[
                (&role_room, "人物", QkDirection::Forward),
                (&appoint_room, "韩信", QkDirection::Reverse),
            ],
            0.70,
            0.75,
        );
        assert_eq!(rev.len(), 1, "reverse QK query must uniquely recover 刘邦: {rev:?}");
        assert_eq!(rev[0].0, "刘邦");

        // 5) Contradictory query (`刘邦` + `亚父`): strict intersection MUST be empty (veto, no guessing!).
        let conflict = intersect_qk_queries(
            &[
                (&role_room, "人物", QkDirection::Forward),
                (&appoint_room, "刘邦", QkDirection::Forward),
                (&title_room, "亚父", QkDirection::Forward),
            ],
            0.70,
            0.75,
        );
        assert!(
            conflict.is_empty(),
            "contradictory clues 刘邦 + 亚父 must produce empty intersection, got {conflict:?}"
        );

        // 6) Zero forgetting: adding an unrelated 3x6 room leaves old QK rooms 0-bit drifted!
        let mut pool_room = QkRoom3x6::new("P#水池", 404);
        pool_room.observe_pair("小雀", "圆池");
        pool_room.observe_pair("小燕", "方池");
        pool_room.fit_local(300);
        assert_eq!(appoint_room, frozen_appoint);
        assert_eq!(title_room, frozen_title);

        // 7) Direction-free cross-room intersection (NO hardcoded Forward/Reverse rule!):
        //    Just pass clues (人物, 刘邦, 大将军) -> auto-resolves 韩信;
        //    Pass (人物, 韩信) -> auto-resolves 刘邦!
        let auto_hx = intersect_qk_auto(
            &[(&role_room, "人物"), (&appoint_room, "刘邦"), (&title_room, "大将军")],
            0.70,
            0.75,
        );
        assert_eq!(auto_hx.len(), 1);
        assert_eq!(auto_hx[0].0, "韩信");
        let auto_lb = intersect_qk_auto(&[(&role_room, "人物"), (&appoint_room, "韩信")], 0.70, 0.75);
        assert_eq!(auto_lb.len(), 1);
        assert_eq!(auto_lb[0].0, "刘邦");

        // 8) Residual-gated QkSpaceBank: reversal conflict (`韩信->刘邦` after `刘邦->韩信`)
        //    must FREEZE cell 0 untouched (0-bit drift!) and spawn cell 1!
        let mut bank = QkSpaceBank::new("PQ", 777, 4, 0.15);
        assert_eq!(bank.observe_directed("刘邦", "韩信", 300), 0);
        let frozen_cell0 = bank.rooms[0].clone();
        assert_eq!(bank.observe_directed("韩信", "刘邦", 300), 1);
        assert_eq!(bank.rooms[0], frozen_cell0, "frozen QK cell 0 must stay 0-bit drifted on split");
        assert_eq!(bank.rooms.len(), 2);
        let bank_hits = bank.query_candidates("刘邦", QkDirection::Forward, 0.70, 0.75);
        assert!(bank_hits.iter().any(|(w, _, _)| w == "韩信"));
    }

    #[test]
    fn b65_fit_composite_avoids_zero_norm_saddle_and_preserves_all_words() {
        let check_unit_and_aligned = |room: &QkRoom3x6, words: &[String], tag: &str| {
            let mut min_n = f64::INFINITY;
            let mut max_n = 0.0_f64;
            for w in words {
                let qv = room.query_pos(w).expect("query word present");
                let kv = room.key_pos(w).expect("key word present");
                let nq = norm3(qv);
                let nk = norm3(kv);
                assert!(nq.is_finite() && nk.is_finite(), "{tag}: non-finite norm for {w}");
                min_n = min_n.min(nq).min(nk);
                max_n = max_n.max(nq).max(nk);
            }
            if !(min_n > 0.90 && max_n < 1.10) {
                eprintln!("FAIL {tag}: norms [{min_n:.4}, {max_n:.4}]");
            }
            min_n > 0.90 && max_n < 1.10
        };

        // 1. Exact seed-31 P# and PV# sizes that previously collapsed below 1e-6 (n=23, 22, 15)
        //    plus larger rooms (n=40) and small antipodal-prone rooms (n=2, 4) across seeds.
        let p_seeds = [
            31_u64 ^ 0x51a7_u64.wrapping_add(1_u64.wrapping_mul(0x9e37_79b9)),
            31_u64 ^ 0x51a7_u64.wrapping_add(2_u64.wrapping_mul(0x9e37_79b9)),
            31_u64 ^ 0x51a7_u64.wrapping_add(3_u64.wrapping_mul(0x9e37_79b9)),
            0,
            7,
            42,
            99,
            2026,
        ];
        let mut fails = 0usize;
        for &n in &[2_usize, 5, 12, 15, 23, 40] {
            let ws: Vec<String> = (0..n).map(|i| format!("词{i}")).collect();
            for &s in &p_seeds {
                let mut room = QkRoom3x6::new(format!("P#{n}"), s);
                room.observe_composite_branch(&[ws.clone()]);
                let worst = room.fit_composite(360);
                if !check_unit_and_aligned(&room, &ws, &format!("P# n={n} seed={s} w={worst:.4}")) {
                    fails += 1;
                    continue;
                }
                let anchor = ws[0].as_str();
                assert!(room.align_anchor_to_axis(anchor, [1.0, 0.0, 0.0]));
                let ka = room.key_pos(anchor).unwrap();
                for w in &ws {
                    let qv = room.query_pos(w).unwrap();
                    let kv = room.key_pos(w).unwrap();
                    if !(dot3(qv, ka) > 0.85 && dot3(kv, ka) > 0.85) {
                        eprintln!("FAIL ALIGN P# n={n} s={s} {w} qk=({:.3},{:.3})", dot3(qv, ka), dot3(kv, ka));
                        fails += 1;
                        break;
                    }
                }
                if worst < 0.02 {
                    for w in &ws {
                        assert!((norm3(room.query_pos(w).unwrap()) - 1.0).abs() <= 0.05);
                        assert!((norm3(room.key_pos(w).unwrap()) - 1.0).abs() <= 0.05);
                    }
                }
            }
        }

        // 2. PV# antipodal conflict rooms (including n=22 balanced & skewed, n=15, n=4, n=40).
        let pv_seeds = [
            31_u64 ^ 0x91a7_u64.wrapping_add(1_u64.wrapping_mul(0x517c_c1b7)),
            31_u64 ^ 0x91a7_u64.wrapping_add(4_u64.wrapping_mul(0x517c_c1b7)),
            0,
            19,
            101,
            777,
        ];
        for &(na, nb) in &[(2_usize, 2_usize), (7, 8), (11, 11), (3, 19), (20, 20)] {
            let a: Vec<String> = (0..na).map(|i| format!("甲{i}")).collect();
            let b: Vec<String> = (0..nb).map(|i| format!("乙{i}")).collect();
            let all: Vec<String> = a.iter().chain(b.iter()).cloned().collect();
            for &s in &pv_seeds {
                let mut room = QkRoom3x6::new(format!("PV#{na}+{nb}"), s);
                room.observe_conflict_branches(&a, &b);
                let w = room.fit_composite(360);
                if !check_unit_and_aligned(&room, &all, &format!("PV# {na}+{nb} seed={s} w={w:.4}")) {
                    fails += 1;
                    continue;
                }
                assert!(room.align_anchor_to_axis(&a[0], [1.0, 0.0, 0.0]));
                'pv_chk: for wa in &a {
                    for wb in &b {
                        let d_ab = dot3(room.query_pos(wa).unwrap(), room.key_pos(wb).unwrap());
                        let d_aa = dot3(room.query_pos(wa).unwrap(), room.key_pos(wa).unwrap());
                        if d_ab > -0.85 || d_aa < 0.85 {
                            eprintln!("FAIL ALIGN PV# {na}+{nb} s={s}: d_ab={d_ab:.3} d_aa={d_aa:.3}");
                            fails += 1;
                            break 'pv_chk;
                        }
                    }
                }
            }
        }

        // 3. Exact zero-matrix initialization must escape the saddle instead of returning early.
        let ws: Vec<String> = (0..10).map(|i| format!("零{i}")).collect();
        let mut z_p = QkRoom3x6::new("P#zero", 31);
        z_p.observe_composite_branch(&[ws.clone()]);
        z_p.q = [[0.0; 6]; 3];
        z_p.k = [[0.0; 6]; 3];
        let wp = z_p.fit_composite(180);
        if !check_unit_and_aligned(&z_p, &ws, &format!("P# exact-zero init w={wp:.4}")) { fails += 1; }

        let a: Vec<String> = (0..6).map(|i| format!("零甲{i}")).collect();
        let b: Vec<String> = (0..6).map(|i| format!("零乙{i}")).collect();
        let all: Vec<String> = a.iter().chain(b.iter()).cloned().collect();
        let mut z_pv = QkRoom3x6::new("PV#zero", 31);
        z_pv.observe_conflict_branches(&a, &b);
        z_pv.q = [[0.0; 6]; 3];
        z_pv.k = [[0.0; 6]; 3];
        let wpv = z_pv.fit_composite(360);
        assert!(check_unit_and_aligned(&z_pv, &all, &format!("PV# exact-zero init w={wpv:.4}")));
        assert!(dot3(z_pv.query_pos(&a[0]).unwrap(), z_pv.key_pos(&b[0]).unwrap()) <= -0.85);

        // 4. Tiny non-zero near-origin perturbation with 1 step must NOT falsely satisfy tol.
        let mut tiny = QkRoom3x6::new("PV#tiny", 31);
        tiny.observe_conflict_branches(&["左".into()], &["右".into()]);
        tiny.q = [[1e-9; 6]; 3];
        tiny.k = [[1e-9; 6]; 3];
        let r1 = tiny.fit_composite(1);
        assert!(r1 > 0.9, "near-origin PV# must report unit-sphere residual > 0.9, got {r1}");

        // 5. Post-convergence large P# (n=23) also stays on the unit sphere even at 120 steps,
        //    and small antipodal-prone n=2 converges cleanly across 32 seeds within 360 steps.
        let ws23: Vec<String> = (0..23).map(|i| format!("大{i}")).collect();
        let mut big = QkRoom3x6::new("P#1", p_seeds[1]);
        big.observe_composite_branch(&[ws23.clone()]);
        let _ = big.fit_composite(120);
        assert!(check_unit_and_aligned(&big, &ws23, "P# n=23 120-step"));
        let ws2 = vec!["词0".to_string(), "词1".to_string()];
        for s in 0..32_u64 {
            let mut r2 = QkRoom3x6::new("P#2", s);
            r2.observe_composite_branch(&[ws2.clone()]);
            let w2 = r2.fit_composite(360);
            assert!(
                check_unit_and_aligned(&r2, &ws2, &format!("P# n=2 seed={s} w={w2:.4}")),
                "n=2 seed={s} failed to converge within 360 steps (w={w2})"
            );
        }
        assert_eq!(fails, 0, "total failures: {fails}");
    }
}
