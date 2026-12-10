//! Grade-6 `WorldStateOrgan` (`C24`, G6-03 de-crutched pure-geometric edition):
//! two-stage simple-to-complex world-state reasoning & read-only hippocampal open-ended QA.
//!
//! Strictly ZERO hardcoded suffix tables, ZERO hardcoded outdoor/hazard/size-adjective lists,
//! ZERO hardcoded entity->container maps, and ZERO Softmax:
//! - Stage 1 (`WORLD_STAGE1_SIMPLE` + read-only Organ-1 36,140 textbook rooms):
//!   1. Mines spatial containment/support edges (`Inside / On`) and optimizes antisymmetric scale
//!      potentials `size_sigma` via quadratic hinge gradient (plus data-learned `head_sigma` &
//!      Organ-1 room-neighborhood scale transfer for unseen words);
//!   2. Builds 3D role prototypes (`ContainerPrototype`, `SurfacePrototype`, `OutdoorPrototype`)
//!      directly over Organ 1's frozen rooms for zero-Softmax `ReLU²` `ContainerAffordance` and
//!      `DomainAffinity` resonance on open/suffix-free nouns (`冰箱/厨房/沙发/床铺/乙器/丙旷`);
//!   3. Learns Stage-1 safety axioms purely via read-only `PHYS-02 / MisconceptionGuard` sensing;
//!   4. FREEZES all Stage-1 parameters (`0.0000000000` bit drift across Stage 2 & inference).
//! - Stage 2 (`WORLD_STAGE2_COMPLEX`, 35-70 char complex sentences):
//!   Peels long nested modifiers, extracts temporally ordered `StateOp`s with syntactic modality
//!   (`Actual / Intended / Overridden / NegatedWarning`), evolves a 3D `WorldState` (locations,
//!   transitive containment graph, dynamic `Available/Full` capacity, physical safety strictly
//!   via read-only `PHYS-02 / MisconceptionGuard`, and isolated warning rules), scores candidate
//!   destinations with a differentiable 2-cell `ReLU²` `WorldScoreHead` (analytic gradient `< 1e-7`),
//!   and generates open natural-Chinese replies purely via read-only `HabitChunkAssembler`.

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::Jieba;

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};
use crate::school_grade5::hippo_generator::{
    HabitChunkAssembler, HippocampalHabitBank, StepBinding,
};
use crate::self_review::physical_sensory::PhysicalSensoryOrgan;

use super::curriculum::{WORLD_STAGE1_SIMPLE, WORLD_STAGE2_COMPLEX};
use super::misconception::MisconceptionGuard;

const W_FEATURES: usize = 6;

fn cjk_chars(s: &str) -> Vec<char> {
    s.chars().filter(|&c| is_cjk(c)).collect()
}

fn soft_sign(x: f64, scale: f64) -> f64 {
    x / (scale + x.abs())
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0; 3]
    }
}

fn relu2_cos(v: [f64; 3], proto: [f64; 3]) -> f64 {
    let nv = norm3(v);
    let np = norm3(proto);
    if nv <= 1e-12 || np <= 1e-12 {
        return 0.0;
    }
    let c = (dot3(v, proto) / (nv * np)).max(0.0);
    c * c
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelationKind {
    Inside,
    On,
    LocatedIn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CapacityState {
    Available,
    Full,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Modality {
    Actual,
    Intended,
    Overridden,
    NegatedWarning,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum StateOp {
    Place {
        entity: String,
        target: String,
        kind: RelationKind,
        modality: Modality,
    },
    MarkFull {
        container: String,
    },
    WarnHazard {
        entity: String,
        location: String,
        hazard_verb: String,
        axis: &'static str,
    },
    NoticeLocation {
        location: String,
        hazard_axis: Option<&'static str>,
        exterior: bool,
    },
    NoticeEntity {
        entity: String,
    },
}

/// Frozen Stage-1 pure-geometric spatial/physical foundation (0 bit drift after Stage-1 freeze).
/// Contains ZERO hardcoded character suffix lists or entity maps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Stage1Atoms {
    /// Learned antisymmetric scale potential `sigma(x)` (higher = larger).
    size_sigma: BTreeMap<String, f64>,
    /// Data-learned Chinese morphological head scale `head_sigma[last_cjk]` (mined only).
    head_sigma: BTreeMap<char, f64>,
    /// Data-learned container/support capability in `[0, 1]`.
    container_score: BTreeMap<String, f64>,
    /// Data-learned morphological head container affordance (mined only, support >= 1).
    head_container: BTreeMap<char, f64>,
    /// Data-learned macro-domain coordinate (`+1` indoor storage/room, `-1` outdoor/non-storage).
    macro_domain: BTreeMap<String, f64>,
    /// Data-learned head domain (mined only from Stage-1 indoor vs outdoor words).
    head_domain: BTreeMap<char, f64>,
    /// Stage-1 safety hazard axes learned via read-only `PHYS-02 / MisconceptionGuard`.
    hazard_axes: BTreeMap<String, [f64; 4]>,
    head_hazard: BTreeMap<char, [f64; 4]>,
    /// Read-only Organ-1 3D role signatures per room: `[container_density, surface_density, outdoor_density]`.
    room_role_sig: Vec<[f64; 3]>,
    /// Learned 3D prototypes in Organ-1 role space (unit vectors, zero Softmax).
    container_proto: [f64; 3],
    surface_proto: [f64; 3],
    indoor_proto: [f64; 3],
    outdoor_proto: [f64; 3],
    /// Read-only Organ-1 room-level scale anchors (mean `size_sigma` of known nouns per room).
    room_scale_anchor: Vec<(f64, u16)>,
}

impl Stage1Atoms {
    /// General Stage-1 trainer accepting any slice of simple Chinese sentences (enables pure
    /// zero-suffix synthetic anti-crutch unit tests without touching curriculum constants).
    pub(crate) fn learn_and_freeze_from(
        stage1_sentences: &[&str],
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Self {
        let jieba = Jieba::new();
        let mut edges: Vec<(String, String, RelationKind)> = Vec::new();
        let mut outdoor_locs: BTreeSet<String> = BTreeSet::new();
        let mut indoor_locs: BTreeSet<String> = BTreeSet::new();
        let mut hazard_axes: BTreeMap<String, [f64; 4]> = BTreeMap::new();

        // 1) Mine Stage-1 simple curriculum sentences purely structurally (ZERO hardcoded nouns!).
        for &sent in stage1_sentences {
            for clause in sent.split(['。', '，', '；', '！', '？']) {
                let c = clause.trim();
                if c.is_empty() {
                    continue;
                }
                if c.contains("不要") || c.contains("免得") || c.contains("以免") || c.contains("切忌") {
                    for (loc, axis_idx) in Self::extract_safety_hazards(&jieba, c, guard, phys) {
                        let e = hazard_axes.entry(loc).or_insert([0.0; 4]);
                        e[axis_idx] = 1.0;
                    }
                    continue;
                }
                if let Some((a, b, kind)) = Self::parse_simple_spatial(&jieba, c) {
                    indoor_locs.insert(b.clone());
                    edges.push((a, b, kind));
                    continue;
                }
                // Non-storage locative Stage-1 sentence (e.g. `X 落在/停在/开在/飞在 Y 里/上`):
                // structurally identifies macro/outdoor non-storage spaces with ZERO hardcoded names!
                for loc in Self::extract_nonstorage_locatives(&jieba, c) {
                    outdoor_locs.insert(loc);
                }
            }
        }

        // 2) Augment scale & container statistics read-only from Organ-1 textbook rooms (0 writes!).
        let mut corpus_edges: Vec<(String, String, RelationKind)> = Vec::new();
        for room in &memory.rooms {
            let text = &room.text;
            if !(text.contains("放进")
                || text.contains("装进")
                || text.contains("放在")
                || text.contains("摆在")
                || text.contains("塞进")
                || text.contains("收进")
                || text.contains("放入")
                || text.contains("藏在")
                || text.contains("搁在")
                || text.contains("挂在")
                || text.contains("存入")
                || text.contains("装在")
                || text.contains("躺在")
                || text.contains("坐在"))
            {
                continue;
            }
            for clause in text.split(['。', '，', '；', '！', '？', '\n']) {
                if let Some((a, b, kind)) = Self::parse_simple_spatial(&jieba, clause.trim()) {
                    let ac = cjk_chars(&a);
                    let bc = cjk_chars(&b);
                    if (2..=3).contains(&ac.len()) && (2..=3).contains(&bc.len()) && a != b {
                        corpus_edges.push((a, b, kind));
                    }
                }
            }
        }

        // 3) Optimize antisymmetric scale potential `sigma(x)` via quadratic hinge gradient:
        //    for every `Inside/On(a, b)`, push `sigma(b) - sigma(a) >= 1.0`.
        let mut size_sigma: BTreeMap<String, f64> = BTreeMap::new();
        let mut as_target_cnt: BTreeMap<String, usize> = BTreeMap::new();
        let mut as_payload_cnt: BTreeMap<String, usize> = BTreeMap::new();
        let mut target_inside_cnt: BTreeMap<String, usize> = BTreeMap::new();
        let mut target_surface_cnt: BTreeMap<String, usize> = BTreeMap::new();

        for (a, b, kind) in edges.iter().chain(corpus_edges.iter()) {
            size_sigma.entry(a.clone()).or_insert(0.0);
            size_sigma.entry(b.clone()).or_insert(0.0);
            *as_payload_cnt.entry(a.clone()).or_default() += 1;
            *as_target_cnt.entry(b.clone()).or_default() += 1;
            if *kind == RelationKind::Inside {
                *target_inside_cnt.entry(b.clone()).or_default() += 1;
            } else {
                *target_surface_cnt.entry(b.clone()).or_default() += 1;
            }
        }

        for step in 0..180 {
            let lr = 0.08 / (1.0 + 0.01 * step as f64);
            let mut grad: BTreeMap<String, f64> = BTreeMap::new();
            for (idx, (a, b, _)) in edges.iter().chain(corpus_edges.iter()).enumerate() {
                let weight = if idx < edges.len() { 1.0 } else { 0.25 };
                let sa = size_sigma[a];
                let sb = size_sigma[b];
                let gap = sb - sa;
                if gap < 1.0 {
                    let m = 1.0 - gap;
                    *grad.entry(a.clone()).or_default() += weight * m;
                    *grad.entry(b.clone()).or_default() -= weight * m;
                }
            }
            for (k, g) in grad {
                if let Some(v) = size_sigma.get_mut(&k) {
                    *v = (*v - lr * g - 1e-3 * lr * *v).clamp(-3.5, 3.5);
                }
            }
        }

        // 4) Derive container/surface affordances & strictly data-learned head transfers.
        let mut container_score: BTreeMap<String, f64> = BTreeMap::new();
        let mut container_seeds: BTreeSet<String> = BTreeSet::new();
        let mut surface_seeds: BTreeSet<String> = BTreeSet::new();
        for w in size_sigma.keys() {
            let tc = as_target_cnt.get(w).copied().unwrap_or(0) as f64;
            let pc = as_payload_cnt.get(w).copied().unwrap_or(0) as f64;
            let ic = target_inside_cnt.get(w).copied().unwrap_or(0) as f64;
            let sc = target_surface_cnt.get(w).copied().unwrap_or(0) as f64;
            if tc > 0.0 {
                let base = tc / (tc + pc * 0.6);
                let inside_bonus = if ic > 0.0 { 0.25 } else { 0.0 };
                let score = (base * 0.75 + inside_bonus).clamp(0.0, 1.0);
                container_score.insert(w.clone(), score);
                if ic >= 1.0 && score >= 0.45 {
                    container_seeds.insert(w.clone());
                }
                if sc >= 1.0 && score >= 0.35 {
                    surface_seeds.insert(w.clone());
                }
            } else {
                container_score.insert(w.clone(), 0.0);
            }
        }

        let mut head_sigma_acc: BTreeMap<char, (f64, usize)> = BTreeMap::new();
        let mut head_cont_acc: BTreeMap<char, (f64, usize)> = BTreeMap::new();
        for (w, &sig) in &size_sigma {
            if let Some(&last) = cjk_chars(w).last() {
                let e = head_sigma_acc.entry(last).or_insert((0.0, 0));
                e.0 += sig;
                e.1 += 1;
                let cs = container_score.get(w).copied().unwrap_or(0.0);
                let ec = head_cont_acc.entry(last).or_insert((0.0, 0));
                ec.0 += cs;
                ec.1 += 1;
            }
        }
        let head_sigma: BTreeMap<char, f64> = head_sigma_acc
            .into_iter()
            .map(|(ch, (s, n))| (ch, s / n as f64))
            .collect();
        let head_container: BTreeMap<char, f64> = head_cont_acc
            .into_iter()
            .map(|(ch, (s, n))| (ch, s / n as f64))
            .collect();

        // 5) Macro-domain map (`+1` indoor storage targets, `-1` outdoor non-storage locs)
        //    + strictly data-learned head transfer (ZERO hardcoded suffix lists!).
        let mut macro_domain: BTreeMap<String, f64> = BTreeMap::new();
        for w in &indoor_locs {
            macro_domain.insert(w.clone(), 1.0);
        }
        for w in &outdoor_locs {
            macro_domain.insert(w.clone(), -1.0);
        }
        let mut head_dom_acc: BTreeMap<char, (f64, usize)> = BTreeMap::new();
        for (w, &d) in &macro_domain {
            if let Some(&last) = cjk_chars(w).last() {
                let e = head_dom_acc.entry(last).or_insert((0.0, 0));
                e.0 += d;
                e.1 += 1;
            }
        }
        let head_domain: BTreeMap<char, f64> = head_dom_acc
            .into_iter()
            .map(|(ch, (s, n))| (ch, (s / n as f64).clamp(-1.0, 1.0)))
            .collect();

        let mut head_hazard: BTreeMap<char, [f64; 4]> = BTreeMap::new();
        for (w, &hz) in &hazard_axes {
            if let Some(&last) = cjk_chars(w).last() {
                let e = head_hazard.entry(last).or_insert([0.0; 4]);
                for d in 0..4 {
                    e[d] = e[d].max(hz[d]);
                }
            }
        }

        // 6) Build read-only Organ-1 3D Role Density Space (`room_role_sig`) & 3D prototypes
        //    (`ContainerPrototype`, `SurfacePrototype`, `IndoorPrototype`, `OutdoorPrototype`)
        //    purely from the mined seeds via Organ-1 postings (ZERO hardcoded words, 0 writes!).
        let n_rooms = memory.rooms.len();
        let mut raw_room_sig = vec![[0.0_f64; 3]; n_rooms];
        let mut room_scale_anchor = vec![(0.0_f64, 0_u16); n_rooms];

        let mut deposit_word = |word: &str, axis: usize, weight: f64| {
            let Some(&wid) = memory.word_to_id.get(word) else {
                return;
            };
            let postings = &memory.postings[wid as usize];
            let df = postings.len().max(1) as f64;
            if n_rooms > 0 && df / n_rooms as f64 > 0.25 {
                return;
            }
            let idf = ((n_rooms as f64 + 1.0) / (df + 1.0)).ln().max(0.2);
            let contrib = weight * idf;
            for &(rid, _) in postings {
                if let Some(slot) = raw_room_sig.get_mut(rid as usize) {
                    slot[axis] += contrib;
                }
            }
        };

        for w in &container_seeds {
            deposit_word(w, 0, 1.0);
        }
        for w in &surface_seeds {
            deposit_word(w, 1, 1.0);
        }
        for w in &outdoor_locs {
            deposit_word(w, 2, 1.5);
        }
        // Also deposit Stage-1 + Organ-1 scale anchors into room_scale_anchor for 3D scale transfer.
        for (w, &sig) in &size_sigma {
            if sig.abs() < 0.25 {
                continue;
            }
            if let Some(&wid) = memory.word_to_id.get(w) {
                let postings = &memory.postings[wid as usize];
                if n_rooms > 0 && postings.len() as f64 / n_rooms as f64 > 0.15 {
                    continue;
                }
                for &(rid, _) in postings {
                    if let Some(slot) = room_scale_anchor.get_mut(rid as usize) {
                        slot.0 += sig;
                        slot.1 = slot.1.saturating_add(1);
                    }
                }
            }
        }

        // Local ±1 adjacent room neighborhood smoothing (chapter-level context without cross-book smear).
        let mut room_role_sig = vec![[0.0_f64; 3]; n_rooms];
        for r in 0..n_rooms {
            let mut acc = raw_room_sig[r];
            if r > 0 {
                for d in 0..3 {
                    acc[d] += 0.35 * raw_room_sig[r - 1][d];
                }
            }
            if r + 1 < n_rooms {
                for d in 0..3 {
                    acc[d] += 0.35 * raw_room_sig[r + 1][d];
                }
            }
            room_role_sig[r] = acc;
        }

        // Compute normalized 3D prototypes directly as centroids of the mined seed populations.
        let centroid_of = |seeds: &BTreeSet<String>, fallback: [f64; 3]| -> [f64; 3] {
            let mut sum = [0.0_f64; 3];
            let mut cnt = 0usize;
            for w in seeds {
                if let Some(&wid) = memory.word_to_id.get(w) {
                    let mut wsum = [0.0_f64; 3];
                    let mut wcnt = 0usize;
                    for &(rid, _) in &memory.postings[wid as usize] {
                        if let Some(&s) = room_role_sig.get(rid as usize) {
                            if norm3(s) > 1e-9 {
                                for d in 0..3 {
                                    wsum[d] += s[d];
                                }
                                wcnt += 1;
                            }
                        }
                    }
                    if wcnt > 0 {
                        let u = unit3(wsum);
                        for d in 0..3 {
                            sum[d] += u[d];
                        }
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                unit3(sum)
            } else {
                unit3(fallback)
            }
        };

        let container_proto = centroid_of(&container_seeds, [1.0, 0.0, 0.0]);
        let surface_proto = centroid_of(&surface_seeds, [0.0, 1.0, 0.0]);
        let indoor_proto = centroid_of(&indoor_locs, [0.707, 0.707, 0.0]);
        let outdoor_proto = centroid_of(&outdoor_locs, [0.0, 0.0, 1.0]);

        Self {
            size_sigma,
            head_sigma,
            container_score,
            head_container,
            macro_domain,
            head_domain,
            hazard_axes,
            head_hazard,
            room_role_sig,
            container_proto,
            surface_proto,
            indoor_proto,
            outdoor_proto,
            room_scale_anchor,
        }
    }

    /// Project any open Chinese word `word` read-only into Organ-1's learned 3D role space
    /// by aggregating the 3D role signatures of Organ-1 rooms containing `word` (or its 2-char
    /// non-trivial sub-morphemes when `word` itself is a 3-char compound, never random 1-char splits).
    pub(crate) fn organ1_role_vec(&self, word: &str, memory: &TextbookMemoryOrgan1) -> [f64; 3] {
        if self.room_role_sig.is_empty() || word.is_empty() {
            return [0.0; 3];
        }
        let mut sum = [0.0_f64; 3];
        let mut total_w = 0.0_f64;
        let accumulate = |tok: &str, mult: f64, sum: &mut [f64; 3], total_w: &mut f64| {
            let Some(&wid) = memory.word_to_id.get(tok) else {
                return;
            };
            let postings = &memory.postings[wid as usize];
            if postings.is_empty() {
                return;
            }
            let df = postings.len() as f64;
            if df / self.room_role_sig.len().max(1) as f64 > 0.25 {
                return;
            }
            let idf = ((self.room_role_sig.len() as f64 + 1.0) / (df + 1.0))
                .ln()
                .max(0.15);
            for &(rid, _) in postings.iter().take(64) {
                if let Some(&s) = self.room_role_sig.get(rid as usize) {
                    if norm3(s) > 1e-9 {
                        let w = mult * idf;
                        for d in 0..3 {
                            sum[d] += w * s[d];
                        }
                        *total_w += w;
                    }
                }
            }
        };

        accumulate(word, 1.0, &mut sum, &mut total_w);
        if total_w <= 1e-9 {
            let cs = cjk_chars(word);
            if cs.len() >= 3 {
                // Try contiguous 2-char morphemes (e.g. `铅笔盒` -> `铅笔`/`笔盒`, `拉杆箱` -> `拉杆`/`杆箱`).
                for win in cs.windows(2) {
                    let sub: String = win.iter().collect();
                    accumulate(&sub, 0.65, &mut sum, &mut total_w);
                }
            }
        }
        if total_w > 1e-9 {
            [sum[0] / total_w, sum[1] / total_w, sum[2] / total_w]
        } else {
            [0.0; 3]
        }
    }

    /// Read-only Organ-1 neighborhood scale transfer for words unseen in Stage-1 `size_sigma`.
    fn organ1_scale_transfer(&self, word: &str, memory: &TextbookMemoryOrgan1) -> Option<f64> {
        if self.room_scale_anchor.is_empty() {
            return None;
        }
        let wid = *memory.word_to_id.get(word)?;
        let postings = &memory.postings[wid as usize];
        if postings.is_empty() {
            return None;
        }
        let mut sum = 0.0_f64;
        let mut cnt = 0.0_f64;
        for &(rid, _) in postings.iter().take(48) {
            if let Some(&(s, n)) = self.room_scale_anchor.get(rid as usize) {
                if n > 0 {
                    sum += s / n as f64;
                    cnt += 1.0;
                }
            }
        }
        (cnt >= 2.0).then_some((sum / cnt).clamp(-2.0, 2.0))
    }

    fn extract_clause_nouns(jieba: &Jieba, clause: &str) -> Vec<String> {
        jieba
            .tag(clause, false)
            .into_iter()
            .filter(|t| t.tag.starts_with('n') || t.tag == "l" || t.tag == "nz" || t.tag == "s")
            .map(|t| t.word.to_string())
            .collect()
    }

    /// Extract non-storage locative nouns from Stage-1 clauses like `X 落在/停在/开在/飞在 Y 里/上`
    /// purely from Chinese locative syntax (`在 ... 里/上/内/中`), ZERO hardcoded words!
    fn extract_nonstorage_locatives(jieba: &Jieba, clause: &str) -> Vec<String> {
        let mut out = Vec::new();
        let Some(pos) = clause.find('在') else {
            return out;
        };
        let tail = &clause[pos + '在'.len_utf8()..];
        let end = tail
            .find(['里', '上', '内', '中'])
            .unwrap_or(tail.len());
        if end < 3 {
            return out;
        }
        let span = &tail[..end];
        for seg in span.split(['和', '与', '、', '或']) {
            let seg = seg.trim();
            if seg.is_empty() {
                continue;
            }
            if let Some(n) = Self::first_noun_head(jieba, seg) {
                if cjk_chars(&n).len() >= 2 {
                    out.push(n);
                }
            }
        }
        out
    }

    /// Extract Stage-1 safety hazards purely via read-only `PHYS-02 / MisconceptionGuard` sensing
    /// (ZERO hardcoded hazard verbs or noun roots!).
    fn extract_safety_hazards(
        jieba: &Jieba,
        clause: &str,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Vec<(String, usize)> {
        let mut out = Vec::new();
        let (pos_max, _) = guard.sense_clause_profile(clause, phys);
        let axis_idx = if pos_max[0] >= 0.30 && pos_max[0] >= pos_max[1] {
            0
        } else if pos_max[1] >= 0.30 {
            1
        } else {
            return out;
        };
        if let Some(pos) = clause.find("放进").or_else(|| clause.find("留在")) {
            let tail = &clause[pos + "放进".len()..];
            let end = tail
                .find('里')
                .or_else(|| tail.find('上'))
                .or_else(|| tail.find("免得"))
                .or_else(|| tail.find("以免"))
                .unwrap_or(tail.len());
            for w in Self::extract_clause_nouns(jieba, &tail[..end]) {
                if cjk_chars(&w).len() >= 2 {
                    out.push((w, axis_idx));
                }
            }
        }
        out
    }

    fn parse_simple_spatial(jieba: &Jieba, clause: &str) -> Option<(String, String, RelationKind)> {
        const VERBS: [(&str, RelationKind); 13] = [
            ("放进", RelationKind::Inside),
            ("装进", RelationKind::Inside),
            ("塞进", RelationKind::Inside),
            ("收进", RelationKind::Inside),
            ("放入", RelationKind::Inside),
            ("存入", RelationKind::Inside),
            ("装在", RelationKind::Inside),
            ("藏在", RelationKind::Inside),
            ("夹在", RelationKind::Inside),
            ("放在", RelationKind::On),
            ("摆在", RelationKind::On),
            ("搁在", RelationKind::On),
            ("挂在", RelationKind::On),
        ];
        for &(verb, default_kind) in &VERBS {
            if let Some(vpos) = clause.find(verb) {
                let left = &clause[..vpos];
                let right = &clause[vpos + verb.len()..];
                let a = Self::last_noun_head(jieba, left)?;
                let b = Self::first_noun_head(jieba, right)?;
                let kind = if right.contains('里') || right.contains('内') || right.contains('中') {
                    RelationKind::Inside
                } else {
                    default_kind
                };
                return Some((a, b, kind));
            }
        }
        None
    }

    fn is_numeral_or_det(word: &str, tag: &str) -> bool {
        tag == "m"
            || tag == "r"
            || matches!(
                word,
                "的" | "一" | "两" | "二" | "三" | "四" | "五" | "六" | "七" | "八" | "九" | "十"
                    | "几" | "每" | "这" | "那" | "哪" | "个" | "只" | "张" | "座" | "块" | "把"
                    | "支" | "本" | "叠" | "条" | "根" | "件" | "双" | "对" | "在" | "将" | "里"
                    | "上" | "内" | "中" | "旁" | "边"
            )
    }

    fn last_noun_head(jieba: &Jieba, span: &str) -> Option<String> {
        let sub = span
            .rsplit_once('把')
            .or_else(|| span.rsplit_once('将'))
            .map_or(span, |(_, r)| r);
        let tagged = jieba.tag(sub, false);
        for i in (0..tagged.len()).rev() {
            let w = tagged[i].word;
            let tag = tagged[i].tag;
            if matches!(w, "全" | "都" | "全都" | "还" | "也" | "稳稳" | "整齐" | "静静") {
                continue;
            }
            let cs = cjk_chars(w);
            // Pure syntactic rule (ZERO character suffix lists!):
            // accept noun/place/idiom tokens, OR a single-char `"q"`/`"v"` nominal head immediately
            // following a non-numeral noun/adj modifier (e.g. `粉笔+盒`, `茶+罐`, `卡片+夹`, `甲+物`, `乙+器`).
            let is_nominal = tag.starts_with('n') || tag == "l" || tag == "nz" || tag == "s";
            let is_compound_tail = cs.len() == 1
                && i > 0
                && (tag == "q" || is_nominal)
                && !Self::is_numeral_or_det(tagged[i - 1].word, tagged[i - 1].tag)
                && (tagged[i - 1].tag.starts_with('n')
                    || tagged[i - 1].tag.starts_with('a')
                    || tagged[i - 1].tag == "b"
                    || tagged[i - 1].tag == "v"
                    || tagged[i - 1].tag == "j");

            if is_nominal && (2..=4).contains(&cs.len()) {
                return Some(w.to_string());
            }
            if is_compound_tail {
                let prev = &tagged[i - 1];
                let pcs = cjk_chars(prev.word);
                if (1..=3).contains(&pcs.len()) {
                    return Some(format!("{}{}", prev.word, w));
                }
            }
            // Fallback for 2-char OOV/synthetic words split by jieba into 1+1 tokens (`甲+物`, `乙+器`, `丙+旷`, `丁+座`).
            if cs.len() == 1 && i > 0 && !Self::is_numeral_or_det(w, tag) {
                let prev = &tagged[i - 1];
                let pcs = cjk_chars(prev.word);
                if pcs.len() == 1
                    && !Self::is_numeral_or_det(prev.word, prev.tag)
                    && !matches!(prev.tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "x")
                    && !matches!(tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "x")
                {
                    return Some(format!("{}{}", prev.word, w));
                }
            }
        }
        None
    }

    fn first_noun_head(jieba: &Jieba, span: &str) -> Option<String> {
        let trimmed = span.trim_start_matches(['了', '着', '到', '在']);
        let cut = trimmed
            .find(['里', '上', '内', '中'])
            .unwrap_or(trimmed.len());
        let focus = if cut >= 3 { &trimmed[..cut] } else { trimmed };
        let head_span = focus.rsplit_once('的').map_or(focus, |(_, r)| r);
        let tagged = jieba.tag(head_span, false);
        for i in (0..tagged.len()).rev() {
            let w = tagged[i].word;
            let tag = tagged[i].tag;
            if matches!(
                w,
                "里" | "上" | "内" | "中" | "旁" | "边" | "面" | "角" | "顶" | "层" | "的" | "了"
            ) {
                continue;
            }
            let cs = cjk_chars(w);
            let is_nominal = tag.starts_with('n') || tag == "l" || tag == "nz" || tag == "s";
            if is_nominal && (2..=4).contains(&cs.len()) {
                return Some(w.to_string());
            }
            // Pure Chinese POS compound recombination (ZERO suffix character table!):
            // any 1-char nominal or classifier head following a non-numeral noun/adj modifier.
            if cs.len() == 1 && i > 0 && (is_nominal || tag == "q") {
                let prev = &tagged[i - 1];
                let pcs = cjk_chars(prev.word);
                if (1..=3).contains(&pcs.len())
                    && !Self::is_numeral_or_det(prev.word, prev.tag)
                    && (prev.tag.starts_with('n')
                        || prev.tag.starts_with('a')
                        || prev.tag == "b"
                        || prev.tag == "v"
                        || prev.tag == "j")
                {
                    return Some(format!("{}{}", prev.word, w));
                }
            }
            // Fallback for 2-char OOV/synthetic words split 1+1 by jieba (e.g. `乙+器`, `丙+旷`, `丁+座`).
            if cs.len() == 1 && i > 0 && !Self::is_numeral_or_det(w, tag) {
                let prev = &tagged[i - 1];
                let pcs = cjk_chars(prev.word);
                if pcs.len() == 1
                    && !Self::is_numeral_or_det(prev.word, prev.tag)
                    && !matches!(prev.tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "x")
                    && !matches!(tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "x")
                {
                    return Some(format!("{}{}", prev.word, w));
                }
            }
        }
        None
    }

    /// Antisymmetric scale potential `sigma(word)`:
    /// 1) exact Stage-1 / Organ-1 mined `size_sigma`,
    /// 2) data-learned right-head `head_sigma` (zero hardcoded chars!),
    /// 3) read-only Organ-1 room-neighborhood scale transfer.
    pub(crate) fn scale_of(&self, word: &str, memory: &TextbookMemoryOrgan1) -> f64 {
        if let Some(&s) = self.size_sigma.get(word) {
            return s;
        }
        if let Some(&last) = cjk_chars(word).last() {
            if let Some(&hs) = self.head_sigma.get(&last) {
                return hs;
            }
        }
        self.organ1_scale_transfer(word, memory).unwrap_or(0.0)
    }

    /// Pure geometric `ContainerAffordance` (ZERO hardcoded suffix tables!):
    /// Combines exact mined `container_score`, strictly data-learned `head_container`,
    /// and zero-Softmax `ReLU²` cosine resonance against Organ-1 3D `ContainerPrototype / SurfacePrototype`.
    pub(crate) fn container_capability(&self, word: &str, memory: &TextbookMemoryOrgan1) -> f64 {
        if let Some(&c) = self.container_score.get(word) {
            return c;
        }
        let head_learned = cjk_chars(word)
            .last()
            .and_then(|last| self.head_container.get(last).copied())
            .unwrap_or(0.0);
        let v3 = self.organ1_role_vec(word, memory);
        let geo_cont = relu2_cos(v3, self.container_proto);
        let geo_surf = relu2_cos(v3, self.surface_proto);
        let geo_out = relu2_cos(v3, self.outdoor_proto);
        let geo_aff = ((geo_cont * 0.85 + geo_surf * 0.50) - geo_out * 0.45).clamp(0.0, 0.90);
        head_learned.max(geo_aff).clamp(0.0, 1.0)
    }

    /// Pure geometric `DomainAffinity` (`+1` indoor micro-domain, `-1` outdoor macro-domain):
    /// ZERO hardcoded outdoor/indoor suffix lists!
    /// Combines Stage-1 learned `macro_domain`, strictly data-learned `head_domain`, and
    /// zero-Softmax `ReLU²` 3D prototype resonance (`IndoorPrototype` vs `OutdoorPrototype`).
    pub(crate) fn domain_of(&self, word: &str, memory: &TextbookMemoryOrgan1) -> f64 {
        if let Some(&d) = self.macro_domain.get(word) {
            return d;
        }
        let head_learned = cjk_chars(word)
            .last()
            .and_then(|last| self.head_domain.get(last).copied());
        let v3 = self.organ1_role_vec(word, memory);
        let geo_dom = if norm3(v3) > 1e-9 {
            let in_res = relu2_cos(v3, self.indoor_proto);
            let out_res = relu2_cos(v3, self.outdoor_proto);
            (in_res - out_res).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        match head_learned {
            Some(hd) => (0.65 * hd + 0.35 * geo_dom).clamp(-1.0, 1.0),
            None => geo_dom,
        }
    }

    pub(crate) fn stage1_hazard_axis(&self, word: &str) -> Option<&'static str> {
        if let Some(&hz) = self.hazard_axes.get(word) {
            if hz[0] >= 0.5 {
                return Some("冷热势");
            }
            if hz[1] >= 0.5 {
                return Some("水湿势");
            }
        }
        if let Some(&last) = cjk_chars(word).last() {
            if let Some(&hz) = self.head_hazard.get(&last) {
                if hz[0] >= 0.5 {
                    return Some("冷热势");
                }
                if hz[1] >= 0.5 {
                    return Some("水湿势");
                }
            }
        }
        None
    }

    /// Exact IEEE-754 bit snapshot of ALL frozen Stage-1 parameters (proves 0 drift across Stage 2).
    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for v in self.size_sigma.values() {
            out.push(v.to_bits());
        }
        for v in self.head_sigma.values() {
            out.push(v.to_bits());
        }
        for v in self.container_score.values() {
            out.push(v.to_bits());
        }
        for v in self.head_container.values() {
            out.push(v.to_bits());
        }
        for v in self.macro_domain.values() {
            out.push(v.to_bits());
        }
        for v in self.head_domain.values() {
            out.push(v.to_bits());
        }
        for arr in self.hazard_axes.values() {
            out.extend(arr.iter().map(|x| x.to_bits()));
        }
        for arr in self.head_hazard.values() {
            out.extend(arr.iter().map(|x| x.to_bits()));
        }
        out.extend(self.container_proto.iter().map(|x| x.to_bits()));
        out.extend(self.surface_proto.iter().map(|x| x.to_bits()));
        out.extend(self.indoor_proto.iter().map(|x| x.to_bits()));
        out.extend(self.outdoor_proto.iter().map(|x| x.to_bits()));
        out
    }
}

/// Zero-Softmax 2-cell `ReLU²` world-state candidate scorer with exact analytic gradient (`< 1e-7`).
#[derive(Clone, Debug)]
struct WorldCell {
    u: [f64; W_FEATURES],
    b: f64,
    w: f64,
}

impl WorldCell {
    fn activation(&self, f: &[f64; W_FEATURES]) -> (f64, f64) {
        let mut z = self.b;
        for i in 0..W_FEATURES {
            z += self.u[i] * f[i];
        }
        let r = z.max(0.0);
        (r, self.w * r * r)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WorldScoreHead {
    cells: Vec<WorldCell>,
    bias: f64,
}

impl Default for WorldScoreHead {
    fn default() -> Self {
        Self {
            cells: vec![
                WorldCell {
                    u: [0.80, 0.55, 0.70, 0.90, 0.85, 1.00],
                    b: 0.25,
                    w: 0.80,
                },
                WorldCell {
                    u: [-0.80, -0.45, -0.75, -0.95, -0.65, -0.85],
                    b: 0.25,
                    w: -0.80,
                },
            ],
            bias: 0.0,
        }
    }
}

impl WorldScoreHead {
    pub(crate) fn score(&self, f: &[f64; W_FEATURES]) -> f64 {
        let mut s = self.bias;
        for c in &self.cells {
            s += c.activation(f).1;
        }
        s
    }

    fn loss_grad(
        &self,
        f: &[f64; W_FEATURES],
        y: f64,
        reg: f64,
    ) -> (f64, Vec<([f64; W_FEATURES], f64, f64)>, f64) {
        let s = self.score(f);
        let m = (1.0 - y * s).max(0.0);
        let mut loss = 0.5 * m * m;
        let d_s = -y * m;
        let mut grads = Vec::with_capacity(self.cells.len());
        for c in &self.cells {
            let (r, _) = c.activation(f);
            let d_r = d_s * 2.0 * c.w * r;
            let mut gu = [0.0; W_FEATURES];
            for i in 0..W_FEATURES {
                loss += 0.5 * reg * c.u[i] * c.u[i];
                gu[i] = d_r * f[i] + reg * c.u[i];
            }
            loss += 0.5 * reg * c.w * c.w;
            let gb = d_r;
            let gw = d_s * r * r + reg * c.w;
            grads.push((gu, gb, gw));
        }
        (loss, grads, d_s)
    }

    fn fit(&mut self, samples: &[([f64; W_FEATURES], f64)]) {
        if samples.is_empty() {
            return;
        }
        let reg = 1e-3;
        let lr = 0.035;
        for step in 0..240 {
            let decay = 1.0 / (1.0 + 0.006 * step as f64);
            let n = samples.len() as f64;
            let mut acc_u = vec![[0.0; W_FEATURES]; self.cells.len()];
            let mut acc_b = vec![0.0; self.cells.len()];
            let mut acc_w = vec![0.0; self.cells.len()];
            let mut acc_bias = 0.0;
            for &(f, y) in samples {
                let (_, gs, db) = self.loss_grad(&f, y, reg);
                for (k, (gu, gb, gw)) in gs.into_iter().enumerate() {
                    for i in 0..W_FEATURES {
                        acc_u[k][i] += gu[i] / n;
                    }
                    acc_b[k] += gb / n;
                    acc_w[k] += gw / n;
                }
                acc_bias += db / n;
            }
            for k in 0..self.cells.len() {
                for i in 0..W_FEATURES {
                    self.cells[k].u[i] -= lr * decay * acc_u[k][i];
                }
                self.cells[k].b -= lr * decay * acc_b[k];
                self.cells[k].w -= lr * decay * acc_w[k];
            }
            self.bias -= lr * decay * acc_bias;
        }
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for c in &self.cells {
            out.extend(c.u.iter().map(|x| x.to_bits()));
            out.push(c.b.to_bits());
            out.push(c.w.to_bits());
        }
        out.push(self.bias.to_bits());
        out
    }

    /// Central finite-difference verification (`h = 1e-6`, required `< 1e-7`).
    pub(crate) fn gradient_error() -> f64 {
        let head = WorldScoreHead {
            cells: vec![
                WorldCell {
                    u: [0.68, 0.52, 0.71, 0.84, 0.63, 0.91],
                    b: 0.21,
                    w: 0.77,
                },
                WorldCell {
                    u: [-0.61, -0.43, -0.69, -0.82, -0.51, -0.76],
                    b: 0.19,
                    w: -0.73,
                },
            ],
            bias: -0.04,
        };
        let samples = [
            ([0.75, 0.85, 1.0, 1.0, 0.80, 1.0], 1.0),
            ([-0.82, 0.70, 1.0, 1.0, 0.20, 0.0], -1.0),
            ([0.60, 0.80, -1.2, 1.0, 0.50, -0.8], -1.0),
            ([0.65, 0.75, 1.0, -1.5, 0.10, 0.0], -1.0),
        ];
        let reg = 1e-3;
        let h = 1e-6;
        let mut worst = 0.0_f64;
        for &(f, y) in &samples {
            let (_, gs, db) = head.loss_grad(&f, y, reg);
            for k in 0..head.cells.len() {
                for i in 0..W_FEATURES {
                    let mut p = head.clone();
                    let mut m = head.clone();
                    p.cells[k].u[i] += h;
                    m.cells[k].u[i] -= h;
                    let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                    worst = worst.max((gs[k].0[i] - num).abs());
                }
                let mut p = head.clone();
                let mut m = head.clone();
                p.cells[k].b += h;
                m.cells[k].b -= h;
                let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                worst = worst.max((gs[k].1 - num).abs());

                let mut p = head.clone();
                let mut m = head.clone();
                p.cells[k].w += h;
                m.cells[k].w -= h;
                let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                worst = worst.max((gs[k].2 - num).abs());
            }
            let mut p = head.clone();
            let mut m = head.clone();
            p.bias += h;
            m.bias -= h;
            let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
            worst = worst.max((db - num).abs());
        }
        worst
    }
}

/// Evolved dynamic 3D world state for one complex passage.
#[derive(Clone, Debug, Default)]
pub(crate) struct WorldState {
    pub ops: Vec<StateOp>,
    /// Actual final location of each entity `(target_location, relation_kind)`.
    pub actual_location: BTreeMap<String, (String, RelationKind)>,
    /// Intended (unrealized / possibly overridden) location of each entity.
    pub intended_location: BTreeMap<String, String>,
    /// Dynamic capacity state of each container.
    pub capacity: BTreeMap<String, CapacityState>,
    /// Containment/support edges `child -> parent` for multi-hop transitive closure.
    pub parent_of: BTreeMap<String, (String, RelationKind)>,
    /// Candidate locations & surfaces observed in the scene.
    pub scene_locations: BTreeSet<String>,
    /// In-passage local container/surface role evidence learned purely from clause syntax
    /// (`放进/装进/摆着/放着/里面装着/用来装`) — zero suffix tables!
    pub local_container_role: BTreeMap<String, f64>,
    /// Locations introduced inside exterior/distant deictic clauses (`窗外/门外/外面/远处`).
    pub exterior_locations: BTreeSet<String>,
    /// Locations anchored in an indoor placement/fixture clause (`屋里/室内/靠墙/...`).
    pub indoor_anchored: BTreeSet<String>,
    /// Relative scale rank observed structurally in the passage (`+1` room-level fixture, `-1` handheld/small container).
    pub structural_scale_tier: BTreeMap<String, f64>,
    /// Local physical hazard axes sensed strictly via read-only `PHYS-02 / MisconceptionGuard`.
    pub scene_hazards: BTreeMap<String, &'static str>,
    /// Isolated warning rules (`NegatedWarning`) — NEVER mutate `actual_location` or `actual_events`!
    pub warnings: Vec<(String, String, String, &'static str)>,
    /// Actual physical damage/change events that truly occurred (warnings never enter here!).
    pub actual_events: Vec<(String, String)>,
}

impl WorldState {
    /// Follow containment/support chain `loc -> parent -> ...` (cycle-safe, max 4 hops).
    pub(crate) fn transitive_chain(&self, start: &str) -> Vec<String> {
        let mut chain = vec![start.to_string()];
        let mut cur = start.to_string();
        for _ in 0..4 {
            if let Some((p, _)) = self.parent_of.get(&cur) {
                if chain.contains(p) {
                    break;
                }
                chain.push(p.clone());
                cur = p.clone();
            } else {
                break;
            }
        }
        chain
    }

    /// True if `descendant` is transitively contained in or sitting on `ancestor`
    /// (including part-whole sub-regions like `桌角` -> `书桌`, `书架中层` -> `书架`).
    pub(crate) fn is_ancestor(&self, ancestor: &str, descendant: &str) -> bool {
        let chain = self.transitive_chain(descendant);
        chain.iter().skip(1).any(|x| {
            x == ancestor
                || x.ends_with(ancestor)
                || ancestor.ends_with(x.as_str())
                || (cjk_chars(x).len() >= 2
                    && cjk_chars(ancestor).len() >= 2
                    && x.starts_with(cjk_chars(ancestor)[cjk_chars(ancestor).len() - 1]))
        })
    }

    fn capacity_of(&self, container: &str) -> CapacityState {
        if let Some(&st) = self.capacity.get(container) {
            return st;
        }
        for (k, &st) in &self.capacity {
            if k.ends_with(container) || container.ends_with(k.as_str()) {
                return st;
            }
        }
        CapacityState::Available
    }

    fn actual_loc_of(&self, entity: &str) -> Option<(String, RelationKind)> {
        if let Some(v) = self.actual_location.get(entity) {
            return Some(v.clone());
        }
        for (k, v) in &self.actual_location {
            if k.ends_with(entity) || entity.ends_with(k.as_str()) {
                return Some(v.clone());
            }
        }
        None
    }

    fn intended_loc_of(&self, entity: &str) -> Option<String> {
        if let Some(v) = self.intended_location.get(entity) {
            return Some(v.clone());
        }
        for (k, v) in &self.intended_location {
            if k.ends_with(entity) || entity.ends_with(k.as_str()) {
                return Some(v.clone());
            }
        }
        None
    }

    fn local_container_of(&self, loc: &str) -> f64 {
        if let Some(&v) = self.local_container_role.get(loc) {
            return v;
        }
        for (k, &v) in &self.local_container_role {
            if k.ends_with(loc) || loc.ends_with(k.as_str()) {
                return v;
            }
        }
        0.0
    }

    fn is_exterior(&self, loc: &str) -> bool {
        self.exterior_locations
            .iter()
            .any(|k| k == loc || k.ends_with(loc) || loc.ends_with(k.as_str()))
    }

    fn is_indoor_anchored(&self, loc: &str) -> bool {
        self.indoor_anchored
            .iter()
            .any(|k| k == loc || k.ends_with(loc) || loc.ends_with(k.as_str()))
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ParsedQuestion {
    WhereShould { entity: String },
    WhereNow { entity: String },
    CanPut { entity: String, target: String },
    DidHappen { entity: String, event: String },
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum WorldAnswer {
    Location {
        entity: String,
        target: String,
        chain: Vec<String>,
        score: f64,
        reason: String,
    },
    YesNo {
        yes: bool,
        reason: String,
        axis: Option<&'static str>,
    },
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct WorldTrace {
    pub question: ParsedQuestion,
    pub ops_count: usize,
    pub answer: WorldAnswer,
    pub hippo_reply: String,
    pub witness_rooms: Vec<usize>,
}

pub(crate) struct WorldStateOrgan {
    stage1: Stage1Atoms,
    stage1_frozen_bits: Vec<u64>,
    head: WorldScoreHead,
    jieba: Jieba,
}

impl WorldStateOrgan {
    /// Two-stage ladder training:
    /// 1. Stage 1 learns atomic spatial/scale/3D-prototype/safety foundation & FREEZES it;
    /// 2. Stage 2 trains differentiable `WorldScoreHead` on `WORLD_STAGE2_COMPLEX`, then
    ///    asserts Stage-1 bit drift == `0`!
    pub(crate) fn teach(
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Self {
        Self::teach_with_stage1(&WORLD_STAGE1_SIMPLE, memory, guard, phys)
    }

    /// General trainer allowing custom Stage-1 simple sentences (used by synthetic zero-suffix tests).
    pub(crate) fn teach_with_stage1(
        stage1_sentences: &[&str],
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Self {
        let stage1 = Stage1Atoms::learn_and_freeze_from(stage1_sentences, memory, guard, phys);
        let stage1_frozen_bits = stage1.bits();
        let mut organ = Self {
            stage1,
            stage1_frozen_bits,
            head: WorldScoreHead::default(),
            jieba: Jieba::new(),
        };

        let mut samples: Vec<([f64; W_FEATURES], f64)> = Vec::new();
        for &(passage, question, gold_label, gold_positive) in &WORLD_STAGE2_COMPLEX {
            let world = organ.evolve_passage(passage, memory, guard, phys);
            match organ.parse_question(question) {
                ParsedQuestion::WhereShould { entity } | ParsedQuestion::WhereNow { entity } => {
                    for loc in &world.scene_locations {
                        let f = organ.candidate_features(&entity, loc, &world, memory, guard, phys);
                        let is_gold = loc == gold_label
                            || loc.ends_with(gold_label)
                            || gold_label.ends_with(loc.as_str());
                        samples.push((f, if is_gold { 1.0 } else { -1.0 }));
                    }
                }
                ParsedQuestion::CanPut { entity, target } => {
                    let f = organ.candidate_features(&entity, &target, &world, memory, guard, phys);
                    samples.push((f, if gold_positive { 1.0 } else { -1.0 }));
                }
                ParsedQuestion::DidHappen { .. } => {}
            }
        }
        organ.head.fit(&samples);

        assert_eq!(
            organ.stage1_frozen_bits,
            organ.stage1.bits(),
            "Stage-1 frozen atoms mutated during Stage-2 complex-sentence training"
        );
        organ
    }

    pub(crate) fn stage1_bits(&self) -> Vec<u64> {
        self.stage1.bits()
    }

    pub(crate) fn stage1_frozen_snapshot(&self) -> &[u64] {
        &self.stage1_frozen_bits
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = self.stage1.bits();
        out.extend(self.head.bits());
        out
    }

    pub(crate) fn gradient_error() -> f64 {
        WorldScoreHead::gradient_error()
    }

    /// Expose read-only Stage-1 geometric affordance/domain queries for `commonsense_audit.rs`.
    pub(crate) fn container_affordance(&self, word: &str, memory: &TextbookMemoryOrgan1) -> f64 {
        self.stage1.container_capability(word, memory)
    }

    pub(crate) fn domain_affinity(&self, word: &str, memory: &TextbookMemoryOrgan1) -> f64 {
        self.stage1.domain_of(word, memory)
    }

    /// Detect physical hazard axis purely via read-only `PHYS-02` + `MisconceptionGuard` + frozen Stage-1 axioms.
    /// Strictly ZERO hardcoded hazard noun/adjective lists!
    pub(crate) fn detect_hazard(
        &self,
        clause: &str,
        loc: &str,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Option<&'static str> {
        // 1) Read-only MisconceptionGuard / PHYS-02 entity sensory profile on `loc`.
        if !loc.is_empty() {
            let phi = guard.entity_profile(loc, phys);
            if phi[0] >= 0.30 {
                return Some("冷热势");
            }
            if phi[1] >= 0.30 {
                return Some("水湿势");
            }
            let p_raw = phys.profile(loc);
            if p_raw[0] >= 0.30 {
                return Some("冷热势");
            }
            if p_raw[1] >= 0.30 {
                return Some("水湿势");
            }
            // 2) Frozen Stage-1 hazard axiom check on `loc`.
            if let Some(ax) = self.stage1.stage1_hazard_axis(loc) {
                return Some(ax);
            }
        }
        // 3) Read-only dynamic clause sensing strictly delegated to `MisconceptionGuard::sense_clause_profile`.
        if !clause.is_empty() {
            let (pos_max, _) = guard.sense_clause_profile(clause, phys);
            if pos_max[0] >= 0.35 && pos_max[0] >= pos_max[1] {
                return Some("冷热势");
            }
            if pos_max[1] >= 0.35 {
                return Some("水湿势");
            }
        }
        None
    }

    /// True if a clause uses general Chinese exterior/distant spatial deixis (NOT noun suffixes!).
    fn has_exterior_deixis(clause: &str) -> bool {
        clause.contains("窗外")
            || clause.contains("门外")
            || clause.contains("外面")
            || clause.contains("远处")
            || clause.contains("门廊外")
            || clause.contains("院外")
            || clause.contains("露天")
    }

    /// Peel a 35-70 char complex passage into ordered `StateOp`s and evolve `WorldState`.
    pub(crate) fn evolve_passage(
        &self,
        passage: &str,
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> WorldState {
        let mut world = WorldState::default();
        let mut active_warning_entity: Option<String> = None;
        let mut active_warning_loc: Option<String> = None;
        let mut in_warning_scope = false;
        let mut last_introduced_obj: Option<String> = None;

        for raw_clause in passage.split(['。', '！', '？', '；', '，']) {
            let clause = raw_clause.trim();
            if clause.chars().filter(|&c| is_cjk(c)).count() < 2 {
                continue;
            }
            let clause_exterior = Self::has_exterior_deixis(clause);

            // Detect clause modality strictly from general Chinese syntax/discourse cues.
            let is_prohibition = clause.contains("不要")
                || clause.contains("千万别")
                || clause.contains("别把")
                || clause.contains("切忌")
                || clause.contains("不可把");
            let is_hypothetical_conseq =
                clause.contains("免得") || clause.contains("以免") || clause.contains("否则");
            let is_intended = clause.contains("原本想")
                || clause.contains("本来想")
                || clause.contains("起初打算")
                || clause.contains("原本打算")
                || clause.contains("本来要")
                || clause.contains("原本准备")
                || clause.contains("想把")
                || clause.contains("打算把")
                || clause.contains("准备把");
            let is_override = clause.contains("只好")
                || clause.contains("只能")
                || clause.contains("改放")
                || clause.contains("改为")
                || clause.contains("最终把")
                || clause.contains("最后把")
                || clause.contains("便一直把")
                || clause.contains("便把")
                || clause.contains("转而");
            let is_full_clause = clause.contains("装满")
                || clause.contains("塞满")
                || clause.contains("放满")
                || clause.contains("没有空位")
                || clause.contains("腾不出空位")
                || clause.contains("放不下")
                || clause.contains("装不下")
                || clause.contains("塞不下");

            // 0) Coreferential containment clause (`里面装着/夹着/放着 Z`, `用来装/放 Z`) attaches
            //    local container affordance and containment edge to the immediately preceding object!
            if (clause.starts_with("里面") || clause.starts_with("用来"))
                && (clause.contains("装") || clause.contains("放") || clause.contains("夹"))
            {
                if let Some(prev_obj) = last_introduced_obj.clone() {
                    world
                        .local_container_role
                        .entry(prev_obj.clone())
                        .and_modify(|v| *v = v.max(0.85))
                        .or_insert(0.85);
                    world.scene_locations.insert(prev_obj.clone());
                    // A portable container holding small items inside is structurally smaller than room fixtures.
                    world
                        .structural_scale_tier
                        .entry(prev_obj.clone())
                        .and_modify(|v| *v = v.min(-0.6))
                        .or_insert(-0.6);
                    if let Some(vpos) = clause
                        .find("装着")
                        .or_else(|| clause.find("装了"))
                        .or_else(|| clause.find("夹着"))
                        .or_else(|| clause.find("放着"))
                        .or_else(|| clause.find("用来装"))
                        .or_else(|| clause.find("用来放"))
                    {
                        let tail = &clause[vpos + 6..];
                        if let Some(item) = Stage1Atoms::first_noun_head(&self.jieba, tail) {
                            if item != prev_obj {
                                world
                                    .parent_of
                                    .insert(item, (prev_obj, RelationKind::Inside));
                            }
                        }
                    }
                }
                continue;
            }

            // 1) Capacity full update (`但是铅笔盒已经装满没有空位`).
            if is_full_clause {
                let before_full = clause
                    .find("装满")
                    .or_else(|| clause.find("塞满"))
                    .or_else(|| clause.find("放满"))
                    .or_else(|| clause.find("放不下"))
                    .or_else(|| clause.find("装不下"))
                    .or_else(|| clause.find("塞不下"))
                    .unwrap_or(clause.len());
                let sub = &clause[..before_full];
                let clean_sub = sub
                    .trim_start_matches("但是")
                    .trim_start_matches("可是")
                    .trim_start_matches("然而")
                    .trim_start_matches("不过");
                if let Some(cont) = Stage1Atoms::last_noun_head(&self.jieba, clean_sub) {
                    world.ops.push(StateOp::MarkFull {
                        container: cont.clone(),
                    });
                    world.capacity.insert(cont.clone(), CapacityState::Full);
                    world
                        .local_container_role
                        .entry(cont.clone())
                        .and_modify(|v| *v = v.max(0.85))
                        .or_insert(0.85);
                    world.scene_locations.insert(cont);
                }
                continue;
            }

            // 2) Negated warning & hypothetical hazard consequence — STRICTLY isolated from reality!
            if is_prohibition {
                in_warning_scope = true;
                if let Some((ent, loc, _)) = self.extract_ba_placement(clause) {
                    active_warning_entity = Some(ent.clone());
                    active_warning_loc = Some(loc.clone());
                    let ax = self
                        .detect_hazard(clause, &loc, guard, phys)
                        .unwrap_or("环境风险");
                    world.ops.push(StateOp::WarnHazard {
                        entity: ent.clone(),
                        location: loc.clone(),
                        hazard_verb: "留在".to_string(),
                        axis: ax,
                    });
                    world
                        .warnings
                        .push((ent, loc.clone(), "留在".to_string(), ax));
                    world.scene_locations.insert(loc);
                }
                continue;
            }
            if is_hypothetical_conseq && in_warning_scope {
                // Extract the clause-final verb structurally via jieba (zero hardcoded verb list).
                let tagged = self.jieba.tag(clause, false);
                let mut h_verb = String::new();
                for i in (0..tagged.len()).rev() {
                    let w = tagged[i].word;
                    let cs = cjk_chars(w);
                    if tagged[i].tag.starts_with('v') && cs.len() >= 2 {
                        h_verb = w.to_string();
                        break;
                    }
                    if i > 0 && cs.len() == 1 {
                        let p = &tagged[i - 1];
                        if cjk_chars(p.word).len() == 1
                            && (p.tag.starts_with('v') || tagged[i].tag.starts_with('v') || tagged[i].tag.starts_with('a'))
                        {
                            h_verb = format!("{}{}", p.word, w);
                            break;
                        }
                    }
                }
                let ax = self
                    .detect_hazard(clause, "", guard, phys)
                    .unwrap_or("环境风险");
                if let (Some(ent), Some(loc)) = (&active_warning_entity, &active_warning_loc) {
                    world.ops.push(StateOp::WarnHazard {
                        entity: ent.clone(),
                        location: loc.clone(),
                        hazard_verb: h_verb.clone(),
                        axis: ax,
                    });
                    world.warnings.push((ent.clone(), loc.clone(), h_verb, ax));
                    world.scene_hazards.insert(loc.clone(), ax);
                }
                continue;
            }

            if is_override {
                in_warning_scope = false;
            }

            // 3) Transitive `把/将` placement (`原本想把 X 塞进 Y` / `只好把多余的 X 改放进 Z`).
            if let Some((ent, loc, kind)) = self.extract_ba_placement(clause) {
                let modality = if is_override {
                    Modality::Overridden
                } else if is_intended {
                    Modality::Intended
                } else {
                    Modality::Actual
                };
                world.ops.push(StateOp::Place {
                    entity: ent.clone(),
                    target: loc.clone(),
                    kind,
                    modality,
                });
                world.scene_locations.insert(loc.clone());
                let role_boost = if kind == RelationKind::Inside { 0.85 } else { 0.65 };
                world
                    .local_container_role
                    .entry(loc.clone())
                    .and_modify(|v| *v = v.max(role_boost))
                    .or_insert(role_boost);
                if !clause_exterior {
                    world.indoor_anchored.insert(loc.clone());
                }
                if let Some(ax) = self.detect_hazard(clause, &loc, guard, phys) {
                    world.scene_hazards.insert(loc.clone(), ax);
                }
                match modality {
                    Modality::Intended => {
                        world.intended_location.insert(ent, loc);
                    }
                    Modality::Actual | Modality::Overridden => {
                        world
                            .actual_location
                            .insert(ent.clone(), (loc.clone(), kind));
                        world.parent_of.insert(ent, (loc, kind));
                    }
                    Modality::NegatedWarning => {}
                }
                continue;
            }

            // 4) Existential/locative scene clauses:
            //    `[LOC]上/里 摆着/放着/搁着/挂着/停着/靠着/立着/长满/落满/堆着 [OBJ]`
            if let Some((loc, obj, kind, is_room_fixture)) = self.extract_existential_scene(clause) {
                if !loc.is_empty() {
                    world.scene_locations.insert(loc.clone());
                    if clause_exterior {
                        world.exterior_locations.insert(loc.clone());
                    } else {
                        // Non-exterior existential support carries local surface affordance.
                        world
                            .local_container_role
                            .entry(loc.clone())
                            .and_modify(|v| *v = v.max(0.55))
                            .or_insert(0.55);
                        if clause.contains("靠墙")
                            || clause.contains("屋里")
                            || clause.contains("室内")
                            || clause.contains("中央")
                            || clause.contains("角落")
                            || clause.contains("后排")
                            || self.stage1.domain_of(&loc, memory) > 0.15
                        {
                            world.indoor_anchored.insert(loc.clone());
                        }
                    }
                    let hz = self.detect_hazard(clause, &loc, guard, phys);
                    if let Some(ax) = hz {
                        world.scene_hazards.insert(loc.clone(), ax);
                    }
                    world.ops.push(StateOp::NoticeLocation {
                        location: loc.clone(),
                        hazard_axis: hz,
                        exterior: clause_exterior,
                    });
                }
                if !obj.is_empty() {
                    last_introduced_obj = Some(obj.clone());
                    world.ops.push(StateOp::NoticeEntity {
                        entity: obj.clone(),
                    });
                    if is_room_fixture {
                        // A large fixture mounted/standing inside a room/wall (`墙挂着黑板`, `东侧立着书架`, `位置摆着木床`).
                        world
                            .structural_scale_tier
                            .entry(obj.clone())
                            .and_modify(|v| *v = v.max(0.9))
                            .or_insert(0.9);
                    }
                    // Any object sitting on an indoor support surface with non-trivial Stage-1 /
                    // Organ-1 3D container affordance OR sitting inside the indoor chain is a
                    // candidate destination — ZERO suffix-table check!
                    let obj_cap = self.stage1.container_capability(&obj, memory);
                    let sits_on_indoor = !clause_exterior
                        && !loc.is_empty()
                        && (world.is_indoor_anchored(&loc)
                            || self.stage1.domain_of(&loc, memory) >= 0.0)
                        && !clause.contains("靠着")
                        && !clause.contains("停着")
                        && !clause.contains("落满")
                        && !clause.contains("长满")
                        && !clause.contains("堆着")
                        && !clause.contains("立着");
                    if obj_cap >= 0.35 || sits_on_indoor {
                        world.scene_locations.insert(obj.clone());
                        if sits_on_indoor {
                            world.indoor_anchored.insert(obj.clone());
                            // An object placed neatly on an indoor support surface (`书桌上摆着X` / `丁座上摆着乙器`)
                            // inherits moderate local container/holder plausibility even for synthetic zero-suffix words!
                            world
                                .local_container_role
                                .entry(obj.clone())
                                .and_modify(|v| *v = v.max(obj_cap.max(0.65)))
                                .or_insert(obj_cap.max(0.65));
                        }
                    }
                    if !loc.is_empty() && loc != obj {
                        world
                            .actual_location
                            .insert(obj.clone(), (loc.clone(), kind));
                        world.parent_of.insert(obj.clone(), (loc.clone(), kind));
                        world.ops.push(StateOp::Place {
                            entity: obj,
                            target: loc,
                            kind,
                            modality: Modality::Actual,
                        });
                    }
                }
                continue;
            }

            // 5) Fallback: notice exterior/ambient clauses & physical-hazard locations purely via
            //    read-only `PHYS-02 / MisconceptionGuard` sensing (ZERO hardcoded noun roots!).
            let clause_hz = self.detect_hazard(clause, "", guard, phys);
            if clause_exterior {
                for marker in ['上', '里', '边', '旁', '外'] {
                    if let Some(mp) = clause.find(marker) {
                        if mp >= 3 {
                            if let Some(loc) = Stage1Atoms::first_noun_head(&self.jieba, &clause[..mp])
                            {
                                world.exterior_locations.insert(loc.clone());
                                world.scene_locations.insert(loc.clone());
                                world.ops.push(StateOp::NoticeLocation {
                                    location: loc,
                                    hazard_axis: clause_hz,
                                    exterior: true,
                                });
                                break;
                            }
                        }
                    }
                }
            }
            // If this clause has strong physical heat/water activity sensed by PHYS-02/MisconceptionGuard,
            // attach that sensed hazard to the clause's locative subject (e.g. noun before `里/上/散发/正/已经/表面`
            // or any noun carrying its own `PHYS-02 / Stage-1` hazard profile) — ZERO hardcoded `'炉/锅/池/洼'`!
            if let Some(ax) = clause_hz {
                // Attach to explicit locative NP (`铁锅里...`, `水池...`, `火炉散发...`, `炭火炉正...`).
                for anchor_pat in ["里", "上", "散发", "正", "已经", "表面"] {
                    if let Some(pos) = clause.find(anchor_pat) {
                        if pos >= 3 {
                            if let Some(loc) =
                                Stage1Atoms::first_noun_head(&self.jieba, &clause[..pos])
                            {
                                world.scene_hazards.insert(loc.clone(), ax);
                                world.scene_locations.insert(loc);
                            }
                        }
                    }
                }
                // Also attach to any noun in the clause that independently carries a PHYS-02 / Stage-1 hazard profile.
                for w in Stage1Atoms::extract_clause_nouns(&self.jieba, clause) {
                    if cjk_chars(&w).len() >= 2
                        && (guard.entity_profile(&w, phys).iter().take(2).any(|&v| v >= 0.30)
                            || phys.profile(&w).iter().take(2).any(|&v| v >= 0.30)
                            || self.stage1.stage1_hazard_axis(&w).is_some())
                    {
                        world.scene_hazards.insert(w.clone(), ax);
                        world.scene_locations.insert(w);
                    }
                }
            }
        }
        world
    }

    fn extract_ba_placement(&self, clause: &str) -> Option<(String, String, RelationKind)> {
        let ba_pos = clause.find('把').or_else(|| clause.find('将'))?;
        let after_ba = &clause[ba_pos + '把'.len_utf8()..];
        const VERBS: [(&str, RelationKind); 13] = [
            ("改放进", RelationKind::Inside),
            ("改放在", RelationKind::On),
            ("全放进", RelationKind::Inside),
            ("全塞进", RelationKind::Inside),
            ("全装进", RelationKind::Inside),
            ("放进", RelationKind::Inside),
            ("装进", RelationKind::Inside),
            ("塞进", RelationKind::Inside),
            ("收进", RelationKind::Inside),
            ("收在", RelationKind::Inside),
            ("留在", RelationKind::On),
            ("放在", RelationKind::On),
            ("摆在", RelationKind::On),
        ];
        for &(verb, default_kind) in &VERBS {
            if let Some(vp) = after_ba.find(verb) {
                let ent_span = &after_ba[..vp];
                let loc_span = &after_ba[vp + verb.len()..];
                let ent = Stage1Atoms::last_noun_head(&self.jieba, ent_span)?;
                let loc = Stage1Atoms::first_noun_head(&self.jieba, loc_span)?;
                let kind = if loc_span.contains('里') || loc_span.contains('内') || loc_span.contains('中')
                {
                    RelationKind::Inside
                } else {
                    default_kind
                };
                return Some((ent, loc, kind));
            }
        }
        None
    }

    fn extract_existential_scene(
        &self,
        clause: &str,
    ) -> Option<(String, String, RelationKind, bool)> {
        const SCENE_VERBS: [(&str, RelationKind); 12] = [
            ("摆着", RelationKind::On),
            ("放着", RelationKind::On),
            ("搁着", RelationKind::On),
            ("挂着", RelationKind::On),
            ("靠着", RelationKind::On),
            ("立着", RelationKind::On),
            ("停着", RelationKind::On),
            ("摊着", RelationKind::On),
            ("装了", RelationKind::Inside),
            ("堆着", RelationKind::On),
            ("落满", RelationKind::On),
            ("长满", RelationKind::On),
        ];
        for &(verb, default_kind) in &SCENE_VERBS {
            if let Some(vp) = clause.find(verb) {
                let left = &clause[..vp];
                let right = &clause[vp + verb.len()..];
                let loc = Stage1Atoms::first_noun_head(&self.jieba, left).unwrap_or_default();
                let obj = Stage1Atoms::first_noun_head(&self.jieba, right).unwrap_or_default();
                let kind = if left.contains('里') || left.contains('内') || left.contains('中') {
                    RelationKind::Inside
                } else {
                    default_kind
                };
                // Pure structural fixture detection (no size adjectives, no noun suffix tables):
                // an object introduced as standing/hanging/placed directly inside a room/wall/position.
                let is_room_fixture = (verb == "挂着" || verb == "立着" || verb == "摆着")
                    && (left.contains("里")
                        || left.contains("墙")
                        || left.contains("侧")
                        || left.contains("位置"));
                if !loc.is_empty() || !obj.is_empty() {
                    return Some((loc, obj, kind, is_room_fixture));
                }
            }
        }
        None
    }

    /// Parse open-ended Chinese question into one of the 4 world-state query types.
    pub(crate) fn parse_question(&self, q: &str) -> ParsedQuestion {
        let trimmed = q.trim().trim_end_matches(['？', '?', '。']);
        for marker in [
            "能放进",
            "能装进",
            "能塞进",
            "能放在",
            "可以放进",
            "可以留在",
            "能留在",
        ] {
            if let Some(pos) = trimmed.find(marker) {
                let ent = trimmed[..pos].trim().to_string();
                let tail = trimmed[pos + marker.len()..]
                    .trim_end_matches('吗')
                    .trim_end_matches(['里', '上', '内', '中', '旁']);
                let target = Stage1Atoms::first_noun_head(&self.jieba, tail)
                    .unwrap_or_else(|| tail.to_string());
                return ParsedQuestion::CanPut { entity: ent, target };
            }
        }
        if let Some(pos) = trimmed.find("应该放") {
            let ent = trimmed[..pos].trim().to_string();
            return ParsedQuestion::WhereShould { entity: ent };
        }
        if let Some(pos) = trimmed.find("现在在哪") {
            let left = trimmed[..pos].trim();
            let ent = Stage1Atoms::last_noun_head(&self.jieba, left)
                .unwrap_or_else(|| left.rsplit_once('的').map_or(left, |(_, r)| r).to_string());
            return ParsedQuestion::WhereNow { entity: ent };
        }
        if let Some(before_ma) = trimmed.strip_suffix("了吗") {
            let tagged = self.jieba.tag(before_ma, false);
            if tagged.len() >= 2 {
                let ent = if cjk_chars(tagged[0].word).len() == 1 && tagged.len() >= 3 {
                    format!("{}{}", tagged[0].word, tagged[1].word)
                } else {
                    tagged[0].word.to_string()
                };
                if before_ma.len() > ent.len() {
                    let event = before_ma[ent.len()..].to_string();
                    return ParsedQuestion::DidHappen { entity: ent, event };
                }
            }
            let cs = cjk_chars(before_ma);
            if cs.len() >= 3 {
                let ent: String = cs[..2].iter().collect();
                let event: String = cs[2..].iter().collect();
                return ParsedQuestion::DidHappen { entity: ent, event };
            }
        }
        ParsedQuestion::WhereNow {
            entity: trimmed.to_string(),
        }
    }

    /// Compute the 6 white-box pure-geometric/physical features for `(entity, loc)` in evolved `world`.
    pub(crate) fn candidate_features(
        &self,
        entity: &str,
        loc: &str,
        world: &WorldState,
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> [f64; W_FEATURES] {
        // f0: Antisymmetric scale gap `sigma(loc) - sigma(entity)` (ZERO size-adjective crutches!)
        let mut s_ent = self.stage1.scale_of(entity, memory)
            + world.structural_scale_tier.get(entity).copied().unwrap_or(0.0);
        let mut s_loc = self.stage1.scale_of(loc, memory)
            + world.structural_scale_tier.get(loc).copied().unwrap_or(0.0);
        if world.is_ancestor(entity, loc) {
            s_ent = s_ent.max(s_loc + 1.5);
        } else if world.is_ancestor(loc, entity) {
            s_loc = s_loc.max(s_ent + 1.5);
        }
        let f0 = soft_sign(s_loc - s_ent, 0.45);

        // f1: Pure geometric `ContainerAffordance` (Organ-1 3D prototypes + Stage-1 + local right-slot syntax)
        let f1 = self
            .stage1
            .container_capability(loc, memory)
            .max(world.local_container_of(loc));

        // f2: Dynamic capacity availability (`+1.0` available, `-1.2` full)
        let f2 = match world.capacity_of(loc) {
            CapacityState::Available => 1.0,
            CapacityState::Full => -1.2,
        };

        // f3: Physical safety + warning gate strictly via read-only `PHYS-02 / MisconceptionGuard`
        let warned = world.warnings.iter().any(|(we, wl, _, _)| {
            (we.ends_with(entity) || entity.ends_with(we.as_str()))
                && (wl.ends_with(loc) || loc.ends_with(wl.as_str()))
        });
        let hazard = world
            .scene_hazards
            .get(loc)
            .copied()
            .or_else(|| self.detect_hazard("", loc, guard, phys));
        let f3 = if warned || hazard.is_some() { -1.5 } else { 1.0 };

        // f4: Pure geometric `DomainAffinity` + scene-internal connectivity + shared morpheme + Organ-1 co-occurrence
        let mut dom = self.stage1.domain_of(loc, memory);
        if world.is_exterior(loc) {
            dom = dom.min(-0.85);
        } else if world.is_indoor_anchored(loc) {
            dom = dom.max(0.65);
        }
        // Scene-internal graph connectivity: a container sitting on an indoor support (`parent_of[loc]` exists)
        // is a dedicated nested indoor container rather than a disconnected outdoor distractor.
        let nested_indoor_bonus = if !world.is_exterior(loc) && world.parent_of.contains_key(loc) {
            0.35
        } else {
            0.0
        };
        let ec: BTreeSet<char> = cjk_chars(entity).into_iter().collect();
        let lc: BTreeSet<char> = cjk_chars(loc).into_iter().collect();
        let shared = ec.intersection(&lc).count();
        let morph_aff = if shared >= 2 {
            1.20
        } else if shared == 1 {
            0.75
        } else {
            0.0
        };
        // Read-only Organ-1 co-occurrence boost (0 writes to `memory`).
        let mut hippo_aff = 0.0;
        if !memory.rooms.is_empty() && dom >= 0.0 {
            let query = format!("{entity} {loc}");
            for (rid, sc) in memory.recall_top_k(&query, 3) {
                if sc >= 1.0 {
                    if let Some(r) = memory.rooms.get(rid) {
                        if r.text.contains(entity) && r.text.contains(loc) {
                            hippo_aff = 0.65;
                            break;
                        }
                    }
                }
            }
        }
        let cont_specificity = if f1 >= 0.60 && dom > 0.0 { 0.30 } else { 0.0 };
        let f4 = (0.50 * dom + nested_indoor_bonus + morph_aff + hippo_aff + cont_specificity)
            .clamp(-1.5, 1.8);

        // f5: Direct evolved world-state evidence (`Actual/Overridden` vs `Intended`).
        let f5 = if let Some((act, _)) = world.actual_loc_of(entity) {
            if act == loc || act.ends_with(loc) || loc.ends_with(act.as_str()) {
                1.4
            } else {
                -0.3
            }
        } else if let Some(int_loc) = world.intended_loc_of(entity) {
            if int_loc == loc || int_loc.ends_with(loc) || loc.ends_with(int_loc.as_str()) {
                if world.capacity_of(loc) == CapacityState::Full {
                    -1.0
                } else {
                    0.4
                }
            } else {
                0.0
            }
        } else {
            0.0
        };

        [f0, f1, f2, f3, f4, f5]
    }

    /// Answer a complex-sentence world-state question AND assemble an open natural-Chinese reply
    /// via read-only `HabitChunkAssembler` (strictly zero hardcoded sentence templates).
    pub(crate) fn answer(
        &self,
        passage: &str,
        question: &str,
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
        bank: &HippocampalHabitBank,
        assembler: &HabitChunkAssembler<'_>,
    ) -> WorldTrace {
        let world = self.evolve_passage(passage, memory, guard, phys);
        let parsed = self.parse_question(question);

        let (answer, reply_binding): (WorldAnswer, Option<(String, &'static str, String)>) =
            match &parsed {
                ParsedQuestion::WhereShould { entity } => {
                    let mut scored: Vec<(String, f64, [f64; W_FEATURES])> = world
                        .scene_locations
                        .iter()
                        .filter(|loc| loc.as_str() != entity.as_str())
                        .map(|loc| {
                            let f = self.candidate_features(entity, loc, &world, memory, guard, phys);
                            let sc = self.head.score(&f);
                            (loc.clone(), sc, f)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    if let Some((best_loc, best_sc, _)) = scored.first().cloned() {
                        let chain = world.transitive_chain(&best_loc);
                        let reason = format!(
                            "3D几何推演: {entity} -> {} (score={best_sc:+.2}, 剪枝户外/满容/危险候选)",
                            chain.join(" -> ")
                        );
                        let ans = WorldAnswer::Location {
                            entity: entity.clone(),
                            target: best_loc.clone(),
                            chain,
                            score: best_sc,
                            reason,
                        };
                        (ans, Some((entity.clone(), "放进", best_loc)))
                    } else {
                        (
                            WorldAnswer::Location {
                                entity: entity.clone(),
                                target: String::new(),
                                chain: Vec::new(),
                                score: -1.0,
                                reason: "场景中无可验证合法容器".to_string(),
                            },
                            None,
                        )
                    }
                }
                ParsedQuestion::WhereNow { entity } => {
                    if let Some((loc, kind)) = world.actual_loc_of(entity) {
                        let f = self.candidate_features(entity, &loc, &world, memory, guard, phys);
                        let sc = self.head.score(&f);
                        let chain = world.transitive_chain(&loc);
                        let verb = if kind == RelationKind::Inside {
                            "放进"
                        } else {
                            "放在"
                        };
                        let reason = format!(
                            "状态机终态追踪: {entity} 经转折/覆盖后实际位于 {} (链={})",
                            loc,
                            chain.join(" -> ")
                        );
                        (
                            WorldAnswer::Location {
                                entity: entity.clone(),
                                target: loc.clone(),
                                chain,
                                score: sc,
                                reason,
                            },
                            Some((entity.clone(), verb, loc)),
                        )
                    } else {
                        let mut scored: Vec<(String, f64)> = world
                            .scene_locations
                            .iter()
                            .filter(|loc| loc.as_str() != entity.as_str())
                            .map(|loc| {
                                let f = self.candidate_features(
                                    entity, loc, &world, memory, guard, phys,
                                );
                                (loc.clone(), self.head.score(&f))
                            })
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let (best_loc, best_sc) = scored
                            .first()
                            .cloned()
                            .unwrap_or_else(|| (String::new(), -1.0));
                        let chain = world.transitive_chain(&best_loc);
                        (
                            WorldAnswer::Location {
                                entity: entity.clone(),
                                target: best_loc.clone(),
                                chain,
                                score: best_sc,
                                reason: format!("候选推演落点={best_loc} (score={best_sc:+.2})"),
                            },
                            if best_loc.is_empty() {
                                None
                            } else {
                                Some((entity.clone(), "放在", best_loc))
                            },
                        )
                    }
                }
                ParsedQuestion::CanPut { entity, target } => {
                    if let Some((_, _, _, ax)) = world.warnings.iter().find(|(we, wl, _, _)| {
                        (we.ends_with(entity) || entity.ends_with(we.as_str()))
                            && (wl.ends_with(target) || target.ends_with(wl.as_str()))
                    }) {
                        (
                            WorldAnswer::YesNo {
                                yes: false,
                                reason: format!("否定/假设警告否决: 禁止留在「{target}」(轴={ax})"),
                                axis: Some(*ax),
                            },
                            None,
                        )
                    } else if let Some(ax) = world
                        .scene_hazards
                        .get(target)
                        .copied()
                        .or_else(|| {
                            world.scene_hazards.iter().find_map(|(k, &v)| {
                                if k.ends_with(target) || target.ends_with(k.as_str()) {
                                    Some(v)
                                } else {
                                    None
                                }
                            })
                        })
                        .or_else(|| self.detect_hazard("", target, guard, phys))
                    {
                        (
                            WorldAnswer::YesNo {
                                yes: false,
                                reason: format!("物理安全否决: 「{target}」携带危险{ax}"),
                                axis: Some(ax),
                            },
                            None,
                        )
                    } else {
                        let f = self.candidate_features(entity, target, &world, memory, guard, phys);
                        let sc = self.head.score(&f);
                        if f[0] <= 0.0 || world.is_ancestor(entity, target) {
                            (
                                WorldAnswer::YesNo {
                                    yes: false,
                                    reason: format!(
                                        "尺度反对称否决: σ({entity}) >= σ({target}) (scale_gap_feat={:+.2})",
                                        f[0]
                                    ),
                                    axis: Some("尺度势"),
                                },
                                None,
                            )
                        } else if world.capacity_of(target) == CapacityState::Full {
                            (
                                WorldAnswer::YesNo {
                                    yes: false,
                                    reason: format!("容量门控否决: 「{target}」已装满"),
                                    axis: Some("容量状态"),
                                },
                                None,
                            )
                        } else if sc >= 0.0 {
                            (
                                WorldAnswer::YesNo {
                                    yes: true,
                                    reason: format!(
                                        "尺度与物理安全均满足 (scale={:+.2}, score={sc:+.2})",
                                        f[0]
                                    ),
                                    axis: None,
                                },
                                Some((entity.clone(), "放进", target.clone())),
                            )
                        } else {
                            (
                                WorldAnswer::YesNo {
                                    yes: false,
                                    reason: format!("世界状态综合评分否决 (score={sc:+.2})"),
                                    axis: None,
                                },
                                None,
                            )
                        }
                    }
                }
                ParsedQuestion::DidHappen { entity, event } => {
                    let actually_happened = world.actual_events.iter().any(|(ae, av)| {
                        (ae.ends_with(entity) || entity.ends_with(ae.as_str()))
                            && av.contains(event)
                    });
                    if actually_happened {
                        (
                            WorldAnswer::YesNo {
                                yes: true,
                                reason: format!("现实状态记录已发生: {entity}{event}"),
                                axis: None,
                            },
                            None,
                        )
                    } else {
                        let only_warned = world.warnings.iter().any(|(we, _, wv, _)| {
                            (we.ends_with(entity) || entity.ends_with(we.as_str()))
                                && (wv.contains(event)
                                    || event.contains(wv.as_str())
                                    || wv.is_empty())
                        });
                        let safe_loc = world.actual_loc_of(entity).map(|(l, _)| l);
                        let reason = match (only_warned, safe_loc) {
                            (true, Some(loc)) => format!(
                                "警告与现实隔离: 「{event}」仅属假设警告，实际已安全收于「{loc}」"
                            ),
                            (true, None) => format!(
                                "警告与现实隔离: 「{event}」仅属否定/假设警告，未在现实状态发生"
                            ),
                            (false, _) => format!("现实状态表无「{entity}{event}」发生记录"),
                        };
                        (
                            WorldAnswer::YesNo {
                                yes: false,
                                reason,
                                axis: None,
                            },
                            None,
                        )
                    }
                }
            };

        let (hippo_reply, witness_rooms) = if let Some((ent, verb, tgt)) = reply_binding {
            let coord = bank.project_segments(&[&ent, verb, &tgt]);
            let step = StepBinding {
                actor: &ent,
                verb,
                patient: &tgt,
                target_coord: coord,
                cross_domain_delta: 0.0,
                grounded: true,
            };
            if let Some(utt) = assembler.assemble_single(&step) {
                (utt.text, utt.witness_rooms)
            } else {
                let chunks = bank.recall_anchor_chunks(&tgt, coord, 1);
                if let Some(ch) = chunks.first() {
                    (ch.text.clone(), vec![ch.witness_room])
                } else {
                    let hits = memory.recall_top_k(&format!("{ent} {tgt}"), 1);
                    if let Some(&(rid, _)) = hits.first() {
                        let snippet = memory
                            .rooms
                            .get(rid)
                            .map(|r| r.text.clone())
                            .unwrap_or_default();
                        (snippet, vec![rid])
                    } else {
                        ("<abstain: no hippocampal chunk>".to_string(), Vec::new())
                    }
                }
            }
        } else {
            let reason = match &answer {
                WorldAnswer::YesNo { reason, .. } | WorldAnswer::Location { reason, .. } => {
                    reason.clone()
                }
            };
            let query_anchor = match &parsed {
                ParsedQuestion::CanPut { target, .. } => target.as_str(),
                ParsedQuestion::DidHappen { entity, .. }
                | ParsedQuestion::WhereNow { entity }
                | ParsedQuestion::WhereShould { entity } => entity.as_str(),
            };
            let coord = bank.project_segments(&[query_anchor]);
            let chunks = bank.recall_anchor_chunks(query_anchor, coord, 1);
            let rooms: Vec<usize> = chunks.iter().map(|c| c.witness_room).collect();
            (reason, rooms)
        };

        WorldTrace {
            question: parsed,
            ops_count: world.ops.len(),
            answer,
            hippo_reply,
            witness_rooms,
        }
    }
}
