//! Each occurrence owns a variable-length list of 3D operands. Reuse the
//! same positional 3x3 block for every pair in that cell of the 81x81.
//! The nonlinearity is inside the pair loop. No pooled token states.
use super::*;
use serde::Serialize;
#[cfg(test)]
pub(super) mod attenuation;
#[cfg(test)]
pub(super) mod direction;
pub(super) mod mistakes;
use mistakes::{ErrorMemory, Hop};

#[derive(Serialize)]
pub(super) struct VizAtom {
    pub(super) kind: String,
    pub(super) room_id: Option<usize>,
    pub(super) group_key: String,
    pub(super) label: String,
    pub(super) dim: String,
    pub(super) vec3: [f64; 3],
    pub(super) status: String,
}

#[derive(Serialize)]
pub(super) struct VizToken {
    pub(super) index: usize,
    pub(super) side: &'static str,
    pub(super) text: String,
    pub(super) atoms: Vec<VizAtom>,
}

#[derive(Serialize)]
pub(super) struct VizStep {
    pub(super) order: usize,
    pub(super) kind: &'static str,
    pub(super) q_group: String,
    pub(super) s_group: String,
    pub(super) q_tokens: Vec<usize>,
    pub(super) s_tokens: Vec<usize>,
    pub(super) pairs: usize,
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) status: &'static str,
    pub(super) exact_delta: Option<f64>,
    pub(super) value_after: f64,
    pub(super) interval_lo: f64,
    pub(super) interval_hi: f64,
}

#[derive(Serialize)]
pub(super) struct VizRoomSummary {
    pub(super) slot: usize,
    pub(super) label: String,
    pub(super) dim: String,
    pub(super) members: Vec<String>,
    pub(super) in_question: bool,
    pub(super) in_passage: bool,
}

#[derive(Serialize)]
pub(super) struct VizRow {
    pub(super) sentence_idx: usize,
    pub(super) sentence: String,
    pub(super) gold: bool,
    pub(super) predicted: bool,
    pub(super) row0_score: f64,
    pub(super) final_score: f64,
    pub(super) early_stopped: bool,
    pub(super) same_room_total: usize,
    pub(super) same_room_hits: usize,
    pub(super) same_room_eliminated: usize,
    pub(super) pairs_total: usize,
    pub(super) pairs_evaluated: usize,
    pub(super) tokens: Vec<VizToken>,
    pub(super) steps: Vec<VizStep>,
    pub(super) eliminated_rooms: Vec<String>,
}

#[derive(Serialize)]
pub(super) struct VizQuestion {
    pub(super) split_name: String,
    pub(super) title: String,
    pub(super) question: String,
    pub(super) gold_answer: String,
    pub(super) pred_answer: String,
    pub(super) exact_match: bool,
    pub(super) rooms: Vec<VizRoomSummary>,
    pub(super) rows: Vec<VizRow>,
}

#[derive(Serialize)]
pub(super) struct VizReport {
    pub(super) seed: u64,
    pub(super) questions: Vec<VizQuestion>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Frame {
    Raw,
    Memory,
    Peer(usize),
    // A different sentence at this exact lexical address, modulated by
    // its own question-conditioned activation.
    #[allow(dead_code)]
    Reading,
    ReadingPrev,
    ReadingNext,
    Room(usize),
    Ground(usize),
    Binding(usize),
    Field(usize, usize),
}

#[derive(Clone, Default)]
pub(super) struct Projections {
    index: BTreeMap<Frame, usize>,
    maps: Vec<Matrix>,
    // Shared part of every position block, also learned by the short
    // examples. Positions with no observations have no private correction.
    shared: Matrix,
    // Cross-slot dynamic 3D interaction kernels (active for QA switches):
    // - same_room (Tier 0): native 3D x 3D within the SAME relation room across sides
    // - cross (Tier 1): frontier 81x81 attention where at least one side is a new/active 3D
    // - abstract_cross (Tier 2): higher-layer abstract old-room x old-room synthesis,
    //   initialized to zero and escalated ONLY when Tier 0 + Tier 1 cannot decide.
    cross: Matrix,
    abstract_cross: Matrix,
    same_room: Matrix,
    pub(super) use_cross: bool,
    pub(super) allow_abstract: bool,
    pub(super) multi_row: bool,
}

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct FoldStats {
    pub(super) rows: usize,
    pub(super) q_groups: usize,
    pub(super) s_groups: usize,
    pub(super) same_room_total: usize,
    pub(super) same_room_hits: usize,
    pub(super) same_room_eliminated: usize,
    pub(super) cross_groups_total: usize,
    pub(super) cross_groups_unfolded: usize,
    pub(super) cross_groups_pruned: usize,
    pub(super) pairs_total: usize,
    pub(super) pairs_evaluated: usize,
    pub(super) early_stops: usize,
    pub(super) t0_stops: usize,
    pub(super) t1_stops: usize,
    pub(super) t2_stops: usize,
    pub(super) t2_escalations: usize,
    pub(super) t2_pairs_evaluated: usize,
    pub(super) settled_pairs_skipped: usize,
}

fn split_boundary(tokens: &[Token]) -> Option<usize> {
    tokens
        .iter()
        .position(|t| t.text == "？")
        .map(|i| i + 1)
        .filter(|&s| s > 0 && s < tokens.len())
}

#[inline]
fn cross_scale(split: usize, total: usize) -> f64 {
    1.0 / ((split * (total - split)) as f64).sqrt()
}

/// Fixed constant per-pair scale for native same-room 3D x 3D attention (Tier 0).
/// NEVER divided by `total_pairs` or room count: adding new rooms (e.g. A#k) or
/// multiple actors (`人物a/b/c`) must never dilute an existing room's sharp signal.
const SAME_ROOM_SCALE: f64 = 0.03;

#[inline]
fn is_cross_operand(a: Atom) -> bool {
    !matches!(a, Atom::Query | Atom::External(Frame::Raw, _))
}

/// Settled frozen 3D rooms (long-term Book `D#`/`R#`/`S#` and frozen `Room` slots)
/// already hold established sparse connections; they skip blind `old x old` pairwise
/// re-attention in the lower layer and only escalate on demand in higher layers.
#[inline]
fn is_settled_room(a: Atom) -> bool {
    match a {
        Atom::External(Frame::Room(_), _) => true,
        Atom::External(Frame::Ground(id), _) => id < blocks::FRONTIER_GROUND_BASE,
        _ => false,
    }
}

#[inline]
fn is_settled_fold(k: FoldKey) -> bool {
    match k {
        FoldKey::Room(_) => true,
        FoldKey::Ground(id) => id < blocks::FRONTIER_GROUND_BASE,
        _ => false,
    }
}

#[inline]
fn same_room_key(a: Atom) -> Option<(u8, usize, Vector)> {
    match a {
        Atom::External(Frame::Ground(id), v) => Some((0, id, v)),
        Atom::External(Frame::Room(id), v) => Some((1, id, v)),
        _ => None,
    }
}

fn frobenius(w: &Matrix) -> f64 {
    w.iter()
        .flatten()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt()
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FoldKey {
    Learned,
    Memory,
    Peer(usize),
    Reading,
    ReadingPrev,
    ReadingNext,
    Room(usize),
    Ground(usize),
    Binding(usize),
    Field(usize, usize),
}

fn fold_key(a: Atom) -> Option<FoldKey> {
    match a {
        Atom::Learned(_) => Some(FoldKey::Learned),
        Atom::External(Frame::Memory, _) => Some(FoldKey::Memory),
        Atom::External(Frame::Peer(id), _) => Some(FoldKey::Peer(id)),
        Atom::External(Frame::Reading, _) => Some(FoldKey::Reading),
        Atom::External(Frame::ReadingPrev, _) => Some(FoldKey::ReadingPrev),
        Atom::External(Frame::ReadingNext, _) => Some(FoldKey::ReadingNext),
        Atom::External(Frame::Room(id), _) => Some(FoldKey::Room(id)),
        Atom::External(Frame::Ground(id), _) => Some(FoldKey::Ground(id)),
        Atom::External(Frame::Binding(id), _) => Some(FoldKey::Binding(id)),
        Atom::External(Frame::Field(a, b), _) => Some(FoldKey::Field(a, b)),
        Atom::Query | Atom::External(Frame::Raw, _) => None,
    }
}

struct BallGroup {
    center: Vector,
    radius: f64,
    vecs: Vec<Vector>,
}

impl BallGroup {
    fn from_vecs(vecs: Vec<Vector>) -> Self {
        let inv = 1.0 / vecs.len().max(1) as f64;
        let sum = vecs.iter().copied().fold([0.; 3], add3);
        let center = scale3(sum, inv);
        let radius = vecs
            .iter()
            .map(|&v| crate::math3d::norm3(sub3(v, center)))
            .fold(0.0_f64, f64::max);
        Self {
            center,
            radius,
            vecs,
        }
    }

    fn bounds(&self, other: &Self, w: &Matrix, wt: &Matrix, w_norm: f64, scale: f64) -> (f64, f64) {
        let p_c = mat3x3_mul_vec3(w, other.center);
        let q_c = mat3x3_mul_vec3(wt, self.center);
        let c_score = dot3(self.center, p_c);
        let delta = crate::math3d::norm3(q_c) * other.radius
            + crate::math3d::norm3(p_c) * self.radius
            + w_norm * self.radius * other.radius;
        let count = (self.vecs.len() * other.vecs.len()) as f64;
        let lo = scale * count * (relu2(OFFSET + c_score - delta) - OFFSET * OFFSET);
        let hi = scale * count * (relu2(OFFSET + c_score + delta) - OFFSET * OFFSET);
        (lo, hi)
    }
}

// A frame selects a linear change of coordinates only. No bias or embedding
// for a frame id. A zero message cannot signal which readout emitted it.
fn initial(frame: Frame) -> Matrix {
    let scale = match frame {
        Frame::Raw | Frame::Ground(_) | Frame::Room(_) | Frame::Memory | Frame::Peer(_) => 0.05,
        _ => 0.18,
    };
    [[scale, 0., 0.], [0., scale, 0.], [0., 0., scale]]
}

#[derive(Clone, Copy, Debug)]
enum Atom {
    Query,
    Learned(usize),
    External(Frame, Vector),
}

struct Bundle {
    atoms: Vec<Atom>,
    ranges: Vec<std::ops::Range<usize>>,
    split: Option<usize>,
}

impl Bundle {
    fn new(field: &Field, tokens: &[Token], hidden: Option<&BTreeSet<String>>) -> Self {
        let mut atoms = Vec::new();
        let mut ranges = Vec::new();
        let split = split_boundary(tokens);
        for token in tokens {
            let start = atoms.len();
            atoms.push(Atom::Query);
            atoms.push(Atom::External(Frame::Raw, token.raw));
            for &(room, v) in &token.prior {
                atoms.push(Atom::External(Frame::Room(room), v));
            }
            for &(slot, v) in &token.grounded {
                atoms.push(Atom::External(Frame::Ground(slot), v));
            }
            if let Some((v, peer)) = token.memory {
                atoms.push(Atom::External(Frame::Memory, v));
                if let Some(id) = peer {
                    atoms.push(Atom::External(Frame::Peer(id), v));
                }
            }
            for u in token.units() {
                if matches!(&u, Unit::Lexeme(w) if hidden.is_some_and(|s| s.contains(w))) {
                    continue;
                }
                if let Some(&id) = field.index.get(&u) {
                    atoms.push(Atom::Learned(id));
                }
            }
            for edge in &token.incoming {
                // Only this source direction was used to fit this rotation.
                // Never rotate an earlier message or a lexical residual.
                let v = mat3x3_mul_vec3(&edge.rotation, tokens[edge.source].raw);
                atoms.push(Atom::External(edge.frame, scale3(v, edge.gain)));
            }
            ranges.push(start..atoms.len());
        }
        Self {
            atoms,
            ranges,
            split,
        }
    }

    // Verified-route exclusion ("已被验证过的正确关系不参加计算"):
    // drop settled global memorized rooms (`Frame::Ground(id)` with `id < FRONTIER_GROUND_BASE`)
    // so the model must find an independent alternative route via passage-local
    // rooms (`P#/PV#/PS#`), crystallized/abstract chunks (`K#/A#`), relay (`←/→`), and 81x81.
    fn without_settled_ground(&self) -> Option<Self> {
        let mut atoms = Vec::with_capacity(self.atoms.len());
        let mut ranges = Vec::with_capacity(self.ranges.len());
        let mut dropped = 0usize;
        for r in &self.ranges {
            let start = atoms.len();
            for &a in &self.atoms[r.clone()] {
                if matches!(a, Atom::External(Frame::Ground(id), _) if id < blocks::FRONTIER_GROUND_BASE)
                {
                    dropped += 1;
                    continue;
                }
                atoms.push(a);
            }
            ranges.push(start..atoms.len());
        }
        (dropped > 0).then_some(Self {
            atoms,
            ranges,
            split: self.split,
        })
    }

    fn values(&self, field: &Field, p: &Projections) -> Vec<Vector> {
        self.atoms
            .iter()
            .map(|&a| match a {
                Atom::Query => field.key_bias,
                Atom::Learned(id) => field.weights[id],
                Atom::External(frame, v) => {
                    let map = p
                        .index
                        .get(&frame)
                        .map(|&i| p.maps[i])
                        .unwrap_or_else(|| initial(frame));
                    mat3x3_mul_vec3(&map, v)
                }
            })
            .collect()
    }
}

// Center ReLU² so a zero operand contributes exactly zero while preserving
// the derivative at a cold (zero) block. Outer threshold remains unchanged.
const OFFSET: f64 = 0.5;
#[inline]
fn cell(w: &Matrix, keys: &[Vector], sources: &[Vector]) -> f64 {
    let mut score = 0.;
    for &v in sources {
        let q = mat3x3_mul_vec3(w, v);
        for &k in keys {
            score += relu2(OFFSET + dot3(k, q)) - OFFSET * OFFSET;
        }
    }
    score
}

// A reading switch uses only the question's first key row plus optional
// cross-slot dynamic 3D terms. Extra operands occur strictly AFTER the
// question. The contribution of one such operand with gain g is a weighted
// sum of centered ReLU² terms with arguments OFFSET + g*z.
pub(super) struct Response(Vec<(f64, f64)>);

impl Response {
    pub(super) fn value(&self, gain: f64) -> f64 {
        self.0
            .iter()
            .map(|&(w, z)| w * (relu2(OFFSET + gain * z) - OFFSET * OFFSET))
            .sum()
    }
    pub(super) fn derivative(&self, gain: f64) -> f64 {
        self.0
            .iter()
            .map(|&(w, z)| w * 2. * z * (OFFSET + gain * z).max(0.))
            .sum()
    }
    pub(super) fn bounds(&self) -> (f64, f64) {
        // Each term is monotone on [0,1], though their sum need not be.
        self.0.iter().fold((0., 0.), |(lo, hi), &(w, z)| {
            let end = w * (relu2(OFFSET + z) - OFFSET * OFFSET);
            (lo + end.min(0.), hi + end.max(0.))
        })
    }
}

#[inline]
fn active_query_rows(p: &Projections, bundle: &Bundle) -> usize {
    if p.multi_row {
        bundle.split.unwrap_or(1).max(1)
    } else {
        1
    }
}

fn base_81_score(field: &Field, p: &Projections, bundle: &Bundle, x: &[Vector]) -> f64 {
    let q_rows = active_query_rows(p, bundle);
    let mut sum = 0.0;
    for qi in 0..q_rows {
        let keys = &x[bundle.ranges[qi].clone()];
        let row_blocks = field.blocks.get(qi);
        for (j, r) in bundle.ranges.iter().enumerate() {
            let w = row_blocks.and_then(|rb| rb.get(j)).unwrap_or(&p.shared);
            sum += cell(w, keys, &x[inputs(r)]);
        }
    }
    sum
}

pub(super) fn reading_response(
    field: &Field,
    tokens: &[Token],
    at: usize,
    frame: Frame,
) -> Response {
    assert!(at > 0 && tokens[at].incoming.is_empty());
    let p = field.independent.as_ref().unwrap();
    let map = p
        .index
        .get(&frame)
        .map(|&i| p.maps[i])
        .unwrap_or_else(|| initial(frame));
    let mapped = mat3x3_mul_vec3(&map, tokens[at].raw);
    let mut out = Vec::new();
    if p.use_cross || p.multi_row {
        if let Some(split) = split_boundary(tokens) {
            let bundle = Bundle::new(field, &tokens[..split], None);
            let x = bundle.values(field, p);
            let q_rows = if p.multi_row { split } else { 1 };
            for qi in 0..q_rows {
                let w = field
                    .blocks
                    .get(qi)
                    .and_then(|rb| rb.get(at))
                    .unwrap_or(&p.shared);
                let q_vec = mat3x3_mul_vec3(w, mapped);
                for &k in &x[bundle.ranges[qi].clone()] {
                    out.push((1.0, dot3(k, q_vec)));
                }
            }
            if p.use_cross && at >= split {
                let scale = cross_scale(split, tokens.len());
                let qc = mat3x3_mul_vec3(&p.cross, mapped);
                for (&atom, &k) in bundle.atoms.iter().zip(&x) {
                    if is_cross_operand(atom) {
                        out.push((scale, dot3(k, qc)));
                    }
                }
            }
            return Response(out);
        }
    }
    let w = field.blocks[0].get(at).unwrap_or(&p.shared);
    let q0 = mat3x3_mul_vec3(w, mapped);
    let first = Bundle::new(field, &tokens[..1], None);
    let keys = first.values(field, p);
    for k in keys {
        out.push((1.0, dot3(k, q0)));
    }
    Response(out)
}

fn block(mut private: Matrix, shared: &Matrix) -> Matrix {
    for a in 0..3 {
        for b in 0..3 {
            private[a][b] += shared[a][b];
        }
    }
    private
}

fn outer(w: &mut Matrix, a: Vector, b: Vector) {
    for i in 0..3 {
        for j in 0..3 {
            w[i][j] += a[i] * b[j];
        }
    }
}

fn inputs(r: &std::ops::Range<usize>) -> std::ops::Range<usize> {
    // The readout's learned query is a separate key, never a source word.
    r.start + 1..r.end
}

fn cross_score(bundle: &Bundle, x: &[Vector], p: &Projections) -> f64 {
    if !p.use_cross {
        return 0.;
    }
    let Some(split) = bundle.split else {
        return 0.;
    };
    let scale = cross_scale(split, bundle.ranges.len());
    let q_end = bundle.ranges[split - 1].end;
    let mut score = 0.;
    // 1. Tier-1 Frontier 81x81 (at least one side is a new/active 3D) and optional
    //    Tier-2 Higher-Layer Abstract Cross (settled old 3D x settled old 3D).
    let mut q_front = Vec::new();
    let mut q_old = Vec::new();
    for a in 0..q_end {
        let atom = bundle.atoms[a];
        if !is_cross_operand(atom) {
            continue;
        }
        if is_settled_room(atom) {
            q_old.push(x[a]);
        } else {
            q_front.push(x[a]);
        }
    }
    let mut s_front = Vec::new();
    let mut s_old = Vec::new();
    for b in q_end..bundle.atoms.len() {
        let atom = bundle.atoms[b];
        if !is_cross_operand(atom) {
            continue;
        }
        if is_settled_room(atom) {
            s_old.push(x[b]);
        } else {
            s_front.push(x[b]);
        }
    }
    if !q_front.is_empty() && !s_front.is_empty() {
        score += scale * cell(&p.cross, &q_front, &s_front);
    }
    if !q_front.is_empty() && !s_old.is_empty() {
        score += scale * cell(&p.cross, &q_front, &s_old);
    }
    if !q_old.is_empty() && !s_front.is_empty() {
        score += scale * cell(&p.cross, &q_old, &s_front);
    }
    if p.allow_abstract && !q_old.is_empty() && !s_old.is_empty() {
        score += scale * cell(&p.abstract_cross, &q_old, &s_old);
    }
    // 2. Same-room direct 3D x 3D in the room's native right-handed basis.
    let mut q_rooms = BTreeMap::<(u8, usize), Vec<Vector>>::new();
    for &atom in &bundle.atoms[..q_end] {
        if let Some((kind, id, v)) = same_room_key(atom) {
            q_rooms.entry((kind, id)).or_default().push(v);
        }
    }
    if !q_rooms.is_empty() {
        let mut s_rooms = BTreeMap::<(u8, usize), Vec<Vector>>::new();
        for &atom in &bundle.atoms[q_end..] {
            if let Some((kind, id, v)) = same_room_key(atom) {
                if q_rooms.contains_key(&(kind, id)) {
                    s_rooms.entry((kind, id)).or_default().push(v);
                }
            }
        }
        for (key, sv) in s_rooms {
            score += SAME_ROOM_SCALE * cell(&p.same_room, &q_rooms[&key], &sv);
        }
    }
    score
}

// Room-folded 3D ball-envelope demand evaluation. Provably identical to
// full dense evaluation while eliminating non-overlapping rooms and
// pruning low-impact folded room groups via exact [lo, hi] early stopping.
pub(super) fn predict_folded(
    field: &Field,
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
    stats: &mut FoldStats,
) -> Option<bool> {
    let p = field.independent.as_ref()?;
    if field.blocks.is_empty() {
        return None;
    }
    stats.rows += 1;
    let bundle = Bundle::new(field, tokens, hidden);
    let x = bundle.values(field, p);
    let mut value = base_81_score(field, p, &bundle, &x);
    if !p.use_cross {
        return Some(value > 0.5);
    }
    let Some(split) = bundle.split else {
        return Some(value > 0.5);
    };
    let scale = cross_scale(split, bundle.ranges.len());
    let q_end = bundle.ranges[split - 1].end;
    enum Pending {
        SameRoom(usize, f64, f64),
        FrontierCross(usize, usize, f64, f64),
        AbstractOldCross(usize, usize, f64, f64),
    }
    let mut pending = Vec::new();
    let (mut total_lo, mut total_hi) = (0.0_f64, 0.0_f64);
    // 1. Fold same-room atoms by room_id. Non-overlapping rooms eliminate in O(1).
    let mut q_room_map = BTreeMap::<(u8, usize), Vec<Vector>>::new();
    let mut s_room_map = BTreeMap::<(u8, usize), Vec<Vector>>::new();
    for &atom in &bundle.atoms[..q_end] {
        if let Some((kind, id, v)) = same_room_key(atom) {
            q_room_map.entry((kind, id)).or_default().push(v);
        }
    }
    for &atom in &bundle.atoms[q_end..] {
        if let Some((kind, id, v)) = same_room_key(atom) {
            s_room_map.entry((kind, id)).or_default().push(v);
        }
    }
    let all_rooms: BTreeSet<_> = q_room_map.keys().chain(s_room_map.keys()).copied().collect();
    stats.same_room_total += all_rooms.len();
    let mut matched_rooms = Vec::new();
    let mut total_sr_pairs = 0usize;
    for key in all_rooms {
        match (q_room_map.remove(&key), s_room_map.remove(&key)) {
            (Some(qv), Some(sv)) => {
                stats.same_room_hits += 1;
                let pair_cnt = qv.len() * sv.len();
                total_sr_pairs += pair_cnt;
                stats.pairs_total += pair_cnt;
                matched_rooms.push((qv, sv));
            }
            _ => {
                stats.same_room_eliminated += 1;
            }
        }
    }
    let sr_scale = SAME_ROOM_SCALE;
    let _ = total_sr_pairs;
    let mut same_pairs = Vec::new();
    let w_same_t = mat3x3_transpose(&p.same_room);
    let w_same_norm = frobenius(&p.same_room);
    for (qv, sv) in matched_rooms {
        let gq = BallGroup::from_vecs(qv);
        let gs = BallGroup::from_vecs(sv);
        let (lo, hi) = gq.bounds(&gs, &p.same_room, &w_same_t, w_same_norm, sr_scale);
        if hi - lo <= 1e-12 {
            value += lo;
            stats.cross_groups_pruned += 1;
        } else {
            let idx = same_pairs.len();
            same_pairs.push((gq, gs));
            total_lo += lo;
            total_hi += hi;
            pending.push(Pending::SameRoom(idx, lo, hi));
        }
    }
    // 2. Fold cross-relation dynamic 3D atoms by room/frame into 3D ball envelopes.
    let mut q_fold = BTreeMap::<FoldKey, Vec<Vector>>::new();
    let mut s_fold = BTreeMap::<FoldKey, Vec<Vector>>::new();
    for (idx, &atom) in bundle.atoms[..q_end].iter().enumerate() {
        if let Some(k) = fold_key(atom) {
            q_fold.entry(k).or_default().push(x[idx]);
        }
    }
    for (idx, &atom) in bundle.atoms[q_end..].iter().enumerate() {
        if let Some(k) = fold_key(atom) {
            s_fold.entry(k).or_default().push(x[q_end + idx]);
        }
    }
    let q_groups: Vec<(bool, BallGroup)> = q_fold
        .into_iter()
        .map(|(k, v)| (is_settled_fold(k), BallGroup::from_vecs(v)))
        .collect();
    let s_groups: Vec<(bool, BallGroup)> = s_fold
        .into_iter()
        .map(|(k, v)| (is_settled_fold(k), BallGroup::from_vecs(v)))
        .collect();
    stats.q_groups += q_groups.len();
    stats.s_groups += s_groups.len();
    let w_cross_t = mat3x3_transpose(&p.cross);
    let w_cross_norm = frobenius(&p.cross);
    let w_abs_t = mat3x3_transpose(&p.abstract_cross);
    let w_abs_norm = frobenius(&p.abstract_cross);
    for (qi, (q_old, gq)) in q_groups.iter().enumerate() {
        for (si, (s_old, gs)) in s_groups.iter().enumerate() {
            let pairs = gq.vecs.len() * gs.vecs.len();
            if *q_old && *s_old {
                if !p.allow_abstract {
                    stats.settled_pairs_skipped += pairs;
                    continue;
                }
                stats.cross_groups_total += 1;
                stats.pairs_total += pairs;
                let (lo, hi) = gq.bounds(gs, &p.abstract_cross, &w_abs_t, w_abs_norm, scale);
                if hi - lo <= 1e-12 {
                    value += lo;
                    stats.cross_groups_pruned += 1;
                } else {
                    total_lo += lo;
                    total_hi += hi;
                    pending.push(Pending::AbstractOldCross(qi, si, lo, hi));
                }
            } else {
                stats.cross_groups_total += 1;
                stats.pairs_total += pairs;
                let (lo, hi) = gq.bounds(gs, &p.cross, &w_cross_t, w_cross_norm, scale);
                if hi - lo <= 1e-12 {
                    value += lo;
                    stats.cross_groups_pruned += 1;
                } else {
                    total_lo += lo;
                    total_hi += hi;
                    pending.push(Pending::FrontierCross(qi, si, lo, hi));
                }
            }
        }
    }
    // 3. Strict 3-tier layered escalation:
    //    Tier 0: settled SameRoom direct links -> early-stop if already decided!
    //    Tier 1: Frontier 81x81 (new/active 3D) -> early-stop before touching old x old!
    //    Tier 2: Higher-layer Abstract (old x old) -> escalated ONLY when T0+T1 straddle 0.5!
    let tier = |item: &Pending| match *item {
        Pending::SameRoom(..) => 0u8,
        Pending::FrontierCross(..) => 1u8,
        Pending::AbstractOldCross(..) => 2u8,
    };
    let width = |item: &Pending| match *item {
        Pending::SameRoom(_, lo, hi)
        | Pending::FrontierCross(_, _, lo, hi)
        | Pending::AbstractOldCross(_, _, lo, hi) => hi - lo,
    };
    pending.sort_by(|a, b| tier(a).cmp(&tier(b)).then_with(|| width(b).total_cmp(&width(a))));
    let mut max_tier_used = 0u8;
    let mut escalated_t2 = false;
    for (pos, item) in pending.iter().enumerate() {
        let eps = 1e-10 * (1.0 + value.abs() + total_hi - total_lo);
        if value + total_lo > 0.5 + eps || value + total_hi < 0.5 - eps {
            stats.early_stops += 1;
            match max_tier_used {
                0 => stats.t0_stops += 1,
                1 => stats.t1_stops += 1,
                _ => stats.t2_stops += 1,
            }
            stats.cross_groups_pruned += pending.len() - pos;
            return Some(value + total_lo > 0.5 + eps);
        }
        stats.cross_groups_unfolded += 1;
        match *item {
            Pending::SameRoom(idx, lo, hi) => {
                let (gq, gs) = &same_pairs[idx];
                stats.pairs_evaluated += gq.vecs.len() * gs.vecs.len();
                value += sr_scale * cell(&p.same_room, &gq.vecs, &gs.vecs);
                total_lo -= lo;
                total_hi -= hi;
            }
            Pending::FrontierCross(qi, si, lo, hi) => {
                max_tier_used = max_tier_used.max(1);
                let gq = &q_groups[qi].1;
                let gs = &s_groups[si].1;
                stats.pairs_evaluated += gq.vecs.len() * gs.vecs.len();
                value += scale * cell(&p.cross, &gq.vecs, &gs.vecs);
                total_lo -= lo;
                total_hi -= hi;
            }
            Pending::AbstractOldCross(qi, si, lo, hi) => {
                max_tier_used = 2;
                if !escalated_t2 {
                    escalated_t2 = true;
                    stats.t2_escalations += 1;
                }
                let gq = &q_groups[qi].1;
                let gs = &s_groups[si].1;
                let pairs = gq.vecs.len() * gs.vecs.len();
                stats.pairs_evaluated += pairs;
                stats.t2_pairs_evaluated += pairs;
                value += scale * cell(&p.abstract_cross, &gq.vecs, &gs.vecs);
                total_lo -= lo;
                total_hi -= hi;
            }
        }
    }
    match max_tier_used {
        0 => stats.t0_stops += 1,
        1 => stats.t1_stops += 1,
        _ => stats.t2_stops += 1,
    }
    Some(value > 0.5)
}

fn fold_key_label(k: FoldKey, room_label: &impl Fn(usize) -> String) -> String {
    match k {
        FoldKey::Learned => "W(词形)".into(),
        FoldKey::Memory => "M(海马体)".into(),
        FoldKey::Peer(id) => format!("S#{id}"),
        FoldKey::Reading => "R(跨句)".into(),
        FoldKey::ReadingPrev => "←(前文)".into(),
        FoldKey::ReadingNext => "→(后文)".into(),
        FoldKey::Room(id) => format!("C#{id}"),
        FoldKey::Ground(id) => room_label(id),
        FoldKey::Binding(id) => format!("B#{id}"),
        FoldKey::Field(a, b) => format!("F#{a}.{b}"),
    }
}

pub(super) fn trace_folded<'a>(
    field: &Field,
    tokens: &[Token],
    sentence_idx: usize,
    sentence: &str,
    gold: bool,
    room_info: impl Fn(usize) -> Option<&'a blocks::RoomInfo>,
) -> Option<VizRow> {
    let p = field.independent.as_ref()?;
    if field.blocks.is_empty() {
        return None;
    }
    let room_label = |id: usize| {
        room_info(id)
            .map(|r| r.label.clone())
            .unwrap_or_else(|| format!("G#{id}"))
    };
    let room_dim = |id: usize| {
        room_info(id)
            .map(|r| r.dim.clone())
            .unwrap_or_else(|| "3D".into())
    };
    let bundle = Bundle::new(field, tokens, None);
    let x = bundle.values(field, p);
    let row0_score = base_81_score(field, p, &bundle, &x);
    let final_score = row0_score + cross_score(&bundle, &x, p);
    let split = bundle.split.unwrap_or(tokens.len());
    let mut value = row0_score;
    let mut early_stopped = false;
    let mut same_room_total = 0;
    let mut same_room_hits = 0;
    let mut same_room_eliminated = 0;
    let mut pairs_total = 0;
    let mut pairs_evaluated = 0;
    let mut steps = Vec::new();
    let mut eliminated_rooms = Vec::new();
    let mut active_q_keys = BTreeSet::<String>::new();
    let mut active_s_keys = BTreeSet::<String>::new();
    let mut elim_keys = BTreeSet::<String>::new();

    if p.use_cross && split > 0 && split < tokens.len() {
        let scale = cross_scale(split, bundle.ranges.len());
        let q_end = bundle.ranges[split - 1].end;
        let mut tok_of_atom = vec![0usize; bundle.atoms.len()];
        for (ti, r) in bundle.ranges.iter().enumerate() {
            for idx in r.clone() {
                tok_of_atom[idx] = ti;
            }
        }
        // Same-room folding
        let mut q_room_map = BTreeMap::<(u8, usize), (Vec<Vector>, BTreeSet<usize>)>::new();
        let mut s_room_map = BTreeMap::<(u8, usize), (Vec<Vector>, BTreeSet<usize>)>::new();
        for (idx, &atom) in bundle.atoms[..q_end].iter().enumerate() {
            if let Some((kind, id, v)) = same_room_key(atom) {
                let entry = q_room_map.entry((kind, id)).or_default();
                entry.0.push(v);
                entry.1.insert(tok_of_atom[idx]);
            }
        }
        for (idx, &atom) in bundle.atoms[q_end..].iter().enumerate() {
            if let Some((kind, id, v)) = same_room_key(atom) {
                let entry = s_room_map.entry((kind, id)).or_default();
                entry.0.push(v);
                entry.1.insert(tok_of_atom[q_end + idx]);
            }
        }
        let all_rooms: BTreeSet<_> = q_room_map
            .keys()
            .chain(s_room_map.keys())
            .copied()
            .collect();
        same_room_total = all_rooms.len();
        let mut matched_rooms = Vec::new();
        let mut total_sr_pairs = 0usize;
        for key in all_rooms {
            let lbl = if key.0 == 0 {
                room_label(key.1)
            } else {
                format!("C#{}", key.1)
            };
            match (q_room_map.remove(&key), s_room_map.remove(&key)) {
                (Some((qv, qt)), Some((sv, st))) => {
                    same_room_hits += 1;
                    let cnt = qv.len() * sv.len();
                    total_sr_pairs += cnt;
                    pairs_total += cnt;
                    matched_rooms.push((lbl, qv, qt, sv, st));
                }
                _ => {
                    same_room_eliminated += 1;
                    eliminated_rooms.push(lbl.clone());
                    elim_keys.insert(lbl);
                }
            }
        }
        let sr_scale = SAME_ROOM_SCALE;
        let _ = total_sr_pairs;
        enum Pending {
            SameRoom(usize, f64, f64),
            FrontierCross(usize, usize, f64, f64),
            AbstractOldCross(usize, usize, f64, f64),
        }
        let mut pending = Vec::new();
        let (mut total_lo, mut total_hi) = (0.0_f64, 0.0_f64);
        let mut same_pairs = Vec::new();
        let w_same_t = mat3x3_transpose(&p.same_room);
        let w_same_norm = frobenius(&p.same_room);
        for (lbl, qv, qt, sv, st) in matched_rooms {
            let gq = BallGroup::from_vecs(qv);
            let gs = BallGroup::from_vecs(sv);
            let (lo, hi) = gq.bounds(&gs, &p.same_room, &w_same_t, w_same_norm, sr_scale);
            let pairs = gq.vecs.len() * gs.vecs.len();
            if hi - lo <= 1e-12 {
                value += lo;
                steps.push(VizStep {
                    order: steps.len(),
                    kind: "same_room",
                    q_group: lbl.clone(),
                    s_group: lbl,
                    q_tokens: qt.into_iter().collect(),
                    s_tokens: st.into_iter().collect(),
                    pairs,
                    lo,
                    hi,
                    status: "pruned_dead",
                    exact_delta: Some(lo),
                    value_after: value,
                    interval_lo: value + total_lo,
                    interval_hi: value + total_hi,
                });
            } else {
                let idx = same_pairs.len();
                same_pairs.push((lbl, gq, qt, gs, st));
                total_lo += lo;
                total_hi += hi;
                pending.push(Pending::SameRoom(idx, lo, hi));
            }
        }
        // Cross-relation folding
        let mut q_fold = BTreeMap::<FoldKey, (Vec<Vector>, BTreeSet<usize>)>::new();
        let mut s_fold = BTreeMap::<FoldKey, (Vec<Vector>, BTreeSet<usize>)>::new();
        for (idx, &atom) in bundle.atoms[..q_end].iter().enumerate() {
            if let Some(k) = fold_key(atom) {
                let e = q_fold.entry(k).or_default();
                e.0.push(x[idx]);
                e.1.insert(tok_of_atom[idx]);
            }
        }
        for (idx, &atom) in bundle.atoms[q_end..].iter().enumerate() {
            if let Some(k) = fold_key(atom) {
                let e = s_fold.entry(k).or_default();
                e.0.push(x[q_end + idx]);
                e.1.insert(tok_of_atom[q_end + idx]);
            }
        }
        let q_groups: Vec<(bool, String, BallGroup, Vec<usize>)> = q_fold
            .into_iter()
            .map(|(k, (v, t))| {
                (
                    is_settled_fold(k),
                    fold_key_label(k, &room_label),
                    BallGroup::from_vecs(v),
                    t.into_iter().collect(),
                )
            })
            .collect();
        let s_groups: Vec<(bool, String, BallGroup, Vec<usize>)> = s_fold
            .into_iter()
            .map(|(k, (v, t))| {
                (
                    is_settled_fold(k),
                    fold_key_label(k, &room_label),
                    BallGroup::from_vecs(v),
                    t.into_iter().collect(),
                )
            })
            .collect();
        let w_cross_t = mat3x3_transpose(&p.cross);
        let w_cross_norm = frobenius(&p.cross);
        let w_abs_t = mat3x3_transpose(&p.abstract_cross);
        let w_abs_norm = frobenius(&p.abstract_cross);
        for (qi, (q_old, ql, gq, qt)) in q_groups.iter().enumerate() {
            for (si, (s_old, sl, gs, st)) in s_groups.iter().enumerate() {
                let pairs = gq.vecs.len() * gs.vecs.len();
                if *q_old && *s_old {
                    if !p.allow_abstract {
                        continue;
                    }
                    pairs_total += pairs;
                    let (lo, hi) = gq.bounds(gs, &p.abstract_cross, &w_abs_t, w_abs_norm, scale);
                    if hi - lo <= 1e-12 {
                        value += lo;
                        if steps.len() < 40 {
                            steps.push(VizStep {
                                order: steps.len(),
                                kind: "abstract_old",
                                q_group: ql.clone(),
                                s_group: sl.clone(),
                                q_tokens: qt.clone(),
                                s_tokens: st.clone(),
                                pairs,
                                lo,
                                hi,
                                status: "pruned_dead",
                                exact_delta: Some(lo),
                                value_after: value,
                                interval_lo: value + total_lo,
                                interval_hi: value + total_hi,
                            });
                        }
                    } else {
                        total_lo += lo;
                        total_hi += hi;
                        pending.push(Pending::AbstractOldCross(qi, si, lo, hi));
                    }
                } else {
                    pairs_total += pairs;
                    let (lo, hi) = gq.bounds(gs, &p.cross, &w_cross_t, w_cross_norm, scale);
                    if hi - lo <= 1e-12 {
                        value += lo;
                        if steps.len() < 40 {
                            steps.push(VizStep {
                                order: steps.len(),
                                kind: "cross",
                                q_group: ql.clone(),
                                s_group: sl.clone(),
                                q_tokens: qt.clone(),
                                s_tokens: st.clone(),
                                pairs,
                                lo,
                                hi,
                                status: "pruned_dead",
                                exact_delta: Some(lo),
                                value_after: value,
                                interval_lo: value + total_lo,
                                interval_hi: value + total_hi,
                            });
                        }
                    } else {
                        total_lo += lo;
                        total_hi += hi;
                        pending.push(Pending::FrontierCross(qi, si, lo, hi));
                    }
                }
            }
        }
        let tier = |item: &Pending| match *item {
            Pending::SameRoom(..) => 0u8,
            Pending::FrontierCross(..) => 1u8,
            Pending::AbstractOldCross(..) => 2u8,
        };
        let width = |item: &Pending| match *item {
            Pending::SameRoom(_, lo, hi)
            | Pending::FrontierCross(_, _, lo, hi)
            | Pending::AbstractOldCross(_, _, lo, hi) => hi - lo,
        };
        pending.sort_by(|a, b| tier(a).cmp(&tier(b)).then_with(|| width(b).total_cmp(&width(a))));
        for item in &pending {
            let eps = 1e-10 * (1.0 + value.abs() + total_hi - total_lo);
            if !early_stopped && (value + total_lo > 0.5 + eps || value + total_hi < 0.5 - eps) {
                early_stopped = true;
            }
            if early_stopped {
                if steps.len() < 40 {
                    match *item {
                        Pending::FrontierCross(qi, si, lo, hi) => {
                            let (_, ql, gq, qt) = &q_groups[qi];
                            let (_, sl, gs, st) = &s_groups[si];
                            steps.push(VizStep {
                                order: steps.len(),
                                kind: "cross",
                                q_group: ql.clone(),
                                s_group: sl.clone(),
                                q_tokens: qt.clone(),
                                s_tokens: st.clone(),
                                pairs: gq.vecs.len() * gs.vecs.len(),
                                lo,
                                hi,
                                status: "pruned_early_stop",
                                exact_delta: None,
                                value_after: value,
                                interval_lo: value + total_lo,
                                interval_hi: value + total_hi,
                            });
                        }
                        Pending::AbstractOldCross(qi, si, lo, hi) => {
                            let (_, ql, gq, qt) = &q_groups[qi];
                            let (_, sl, gs, st) = &s_groups[si];
                            steps.push(VizStep {
                                order: steps.len(),
                                kind: "abstract_old",
                                q_group: ql.clone(),
                                s_group: sl.clone(),
                                q_tokens: qt.clone(),
                                s_tokens: st.clone(),
                                pairs: gq.vecs.len() * gs.vecs.len(),
                                lo,
                                hi,
                                status: "pruned_early_stop",
                                exact_delta: None,
                                value_after: value,
                                interval_lo: value + total_lo,
                                interval_hi: value + total_hi,
                            });
                        }
                        Pending::SameRoom(idx, lo, hi) => {
                            let (lbl, gq, qt, gs, st) = &same_pairs[idx];
                            steps.push(VizStep {
                                order: steps.len(),
                                kind: "same_room",
                                q_group: lbl.clone(),
                                s_group: lbl.clone(),
                                q_tokens: qt.iter().copied().collect(),
                                s_tokens: st.iter().copied().collect(),
                                pairs: gq.vecs.len() * gs.vecs.len(),
                                lo,
                                hi,
                                status: "pruned_early_stop",
                                exact_delta: None,
                                value_after: value,
                                interval_lo: value + total_lo,
                                interval_hi: value + total_hi,
                            });
                        }
                    }
                }
                continue;
            }
            match *item {
                Pending::FrontierCross(qi, si, lo, hi) => {
                    let (_, ql, gq, qt) = &q_groups[qi];
                    let (_, sl, gs, st) = &s_groups[si];
                    let pairs = gq.vecs.len() * gs.vecs.len();
                    let delta = scale * cell(&p.cross, &gq.vecs, &gs.vecs);
                    pairs_evaluated += pairs;
                    value += delta;
                    total_lo -= lo;
                    total_hi -= hi;
                    active_q_keys.insert(ql.clone());
                    active_s_keys.insert(sl.clone());
                    steps.push(VizStep {
                        order: steps.len(),
                        kind: "cross",
                        q_group: ql.clone(),
                        s_group: sl.clone(),
                        q_tokens: qt.clone(),
                        s_tokens: st.clone(),
                        pairs,
                        lo,
                        hi,
                        status: "unfolded",
                        exact_delta: Some(delta),
                        value_after: value,
                        interval_lo: value + total_lo,
                        interval_hi: value + total_hi,
                    });
                }
                Pending::AbstractOldCross(qi, si, lo, hi) => {
                    let (_, ql, gq, qt) = &q_groups[qi];
                    let (_, sl, gs, st) = &s_groups[si];
                    let pairs = gq.vecs.len() * gs.vecs.len();
                    let delta = scale * cell(&p.abstract_cross, &gq.vecs, &gs.vecs);
                    pairs_evaluated += pairs;
                    value += delta;
                    total_lo -= lo;
                    total_hi -= hi;
                    active_q_keys.insert(ql.clone());
                    active_s_keys.insert(sl.clone());
                    steps.push(VizStep {
                        order: steps.len(),
                        kind: "abstract_old",
                        q_group: ql.clone(),
                        s_group: sl.clone(),
                        q_tokens: qt.clone(),
                        s_tokens: st.clone(),
                        pairs,
                        lo,
                        hi,
                        status: "unfolded",
                        exact_delta: Some(delta),
                        value_after: value,
                        interval_lo: value + total_lo,
                        interval_hi: value + total_hi,
                    });
                }
                Pending::SameRoom(idx, lo, hi) => {
                    let (lbl, gq, qt, gs, st) = &same_pairs[idx];
                    let pairs = gq.vecs.len() * gs.vecs.len();
                    let delta = sr_scale * cell(&p.same_room, &gq.vecs, &gs.vecs);
                    pairs_evaluated += pairs;
                    value += delta;
                    total_lo -= lo;
                    total_hi -= hi;
                    active_q_keys.insert(lbl.clone());
                    active_s_keys.insert(lbl.clone());
                    steps.push(VizStep {
                        order: steps.len(),
                        kind: "same_room",
                        q_group: lbl.clone(),
                        s_group: lbl.clone(),
                        q_tokens: qt.iter().copied().collect(),
                        s_tokens: st.iter().copied().collect(),
                        pairs,
                        lo,
                        hi,
                        status: "unfolded",
                        exact_delta: Some(delta),
                        value_after: value,
                        interval_lo: value + total_lo,
                        interval_hi: value + total_hi,
                    });
                }
            }
        }
    }

    let mut viz_tokens = Vec::with_capacity(tokens.len());
    for (ti, r) in bundle.ranges.iter().enumerate() {
        let side = if ti < split { "Q" } else { "S" };
        let active_set = if ti < split {
            &active_q_keys
        } else {
            &active_s_keys
        };
        let mut atoms = Vec::new();
        for idx in r.clone() {
            let a = bundle.atoms[idx];
            if matches!(a, Atom::Query) {
                continue;
            }
            let (kind, room_id, gkey, label, dim, vec3) = match a {
                Atom::External(Frame::Raw, v) => (
                    "Raw".into(),
                    None,
                    "Raw".into(),
                    "词".into(),
                    "3D".into(),
                    v,
                ),
                Atom::External(Frame::Ground(id), v) => {
                    let lbl = room_label(id);
                    (
                        "Ground".into(),
                        Some(id),
                        lbl.clone(),
                        lbl,
                        room_dim(id),
                        v,
                    )
                }
                Atom::External(Frame::Room(id), v) => {
                    let lbl = format!("C#{id}");
                    (
                        "Room".into(),
                        Some(id + 50_000),
                        lbl.clone(),
                        lbl,
                        "3D".into(),
                        v,
                    )
                }
                Atom::External(Frame::Memory, v) => (
                    "Memory".into(),
                    None,
                    "M(海马体)".into(),
                    "M".into(),
                    "3D".into(),
                    v,
                ),
                Atom::External(Frame::Peer(id), v) => (
                    "Peer".into(),
                    Some(id + 80_000),
                    format!("S#{id}"),
                    format!("S#{id}"),
                    "3D".into(),
                    v,
                ),
                Atom::External(Frame::ReadingPrev, v) => (
                    "ReadingPrev".into(),
                    None,
                    "←(前文)".into(),
                    "←".into(),
                    "3D".into(),
                    v,
                ),
                Atom::External(Frame::ReadingNext, v) => (
                    "ReadingNext".into(),
                    None,
                    "→(后文)".into(),
                    "→".into(),
                    "3D".into(),
                    v,
                ),
                Atom::External(Frame::Reading, v) => (
                    "Reading".into(),
                    None,
                    "R(跨句)".into(),
                    "R".into(),
                    "3D".into(),
                    v,
                ),
                Atom::Learned(_) => (
                    "Learned".into(),
                    None,
                    "W(词形)".into(),
                    "W".into(),
                    "3D".into(),
                    x[idx],
                ),
                _ => continue,
            };
            let status = if kind == "Raw" {
                if ti == 0 || (p.multi_row && ti < split) {
                    "base".into()
                } else {
                    "row0".into()
                }
            } else if active_set.contains(&gkey) {
                "active".into()
            } else if elim_keys.contains(&gkey) {
                "eliminated".into()
            } else {
                "pruned".into()
            };
            atoms.push(VizAtom {
                kind,
                room_id,
                group_key: gkey,
                label,
                dim,
                vec3,
                status,
            });
        }
        viz_tokens.push(VizToken {
            index: ti,
            side,
            text: tokens[ti].text.clone(),
            atoms,
        });
    }
    Some(VizRow {
        sentence_idx,
        sentence: sentence.to_owned(),
        gold,
        predicted: final_score > 0.5,
        row0_score,
        final_score,
        early_stopped,
        same_room_total,
        same_room_hits,
        same_room_eliminated,
        pairs_total,
        pairs_evaluated,
        tokens: viz_tokens,
        steps,
        eliminated_rooms,
    })
}

pub(super) fn score_without_cross(field: &Field, tokens: &[Token]) -> Option<f64> {
    let p = field.independent.as_ref()?;
    if field.blocks.is_empty() {
        return None;
    }
    let bundle = Bundle::new(field, tokens, None);
    let x = bundle.values(field, p);
    Some(base_81_score(field, p, &bundle, &x))
}

// Evaluate a row with already-verified settled global ground rooms (D#) masked out
// to test whether an independent transferable route reaches the same answer ("殊途同归").
pub(super) fn score_without_settled_ground(field: &Field, tokens: &[Token]) -> Option<f64> {
    let p = field.independent.as_ref()?;
    if field.blocks.is_empty() {
        return None;
    }
    let bundle = Bundle::new(field, tokens, None);
    let alt = bundle.without_settled_ground()?;
    let x = alt.values(field, p);
    Some(base_81_score(field, p, &alt, &x) + cross_score(&alt, &x, p))
}

/// Score masking BOTH settled old `D#` rooms AND private slot-position blocks `wb[qi][j]`
/// (using only position-invariant `shared` + transferable cross/same_room) so `DualDynamicAttn`
/// cannot rely on memorization shortcuts during training.
#[allow(dead_code)]
pub(super) fn score_without_shortcuts(field: &Field, tokens: &[Token]) -> Option<f64> {
    let p = field.independent.as_ref()?;
    if field.blocks.is_empty() {
        return None;
    }
    let bundle = Bundle::new(field, tokens, None);
    let alt = bundle.without_settled_ground().unwrap_or(bundle);
    let x = alt.values(field, p);
    let q_rows = if p.multi_row {
        alt.split.unwrap_or(1).min(field.blocks.len()).max(1)
    } else {
        1
    };
    let mut base = 0.0;
    for qi in 0..q_rows {
        let qk = x[alt.ranges[qi].start];
        for j in 0..alt.ranges.len() {
            let mut s = 0.0;
            for a in inputs(&alt.ranges[j]) {
                s += relu2(OFFSET + dot3(qk, mat3x3_mul_vec3(&p.shared, x[a]))) - OFFSET * OFFSET;
            }
            base += s;
        }
    }
    Some(base + cross_score(&alt, &x, p))
}

// Exact differential of one pre-threshold score with respect to just
// the active private row. The shared fallback and the operand spaces
// remain unchanged. Flatten only parameters of the same workbench row.
pub(super) fn row_gradient(
    field: &Field,
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
    at: usize,
) -> Option<(f64, Vec<f64>)> {
    let p = field.independent.as_ref()?;
    let blocks = field.blocks.get(at)?;
    let bundle = Bundle::new(field, tokens, hidden);
    if bundle.ranges.len() > blocks.len() {
        return None;
    }
    let x = bundle.values(field, p);
    let keys = &x[bundle.ranges.get(at)?.clone()];
    let mut grad = vec![0.; blocks.len() * 9];
    let multi = at == 0 && p.multi_row && bundle.split.is_some();
    let q_rows = if multi {
        bundle.split.unwrap().max(1)
    } else {
        1
    };
    let mut score = if at == 0 {
        cross_score(&bundle, &x, p)
    } else {
        0.
    };
    if multi {
        for qi in 1..q_rows {
            let qk = &x[bundle.ranges[qi].clone()];
            let row_blocks = field.blocks.get(qi);
            for (j, r) in bundle.ranges.iter().enumerate() {
                let w = row_blocks.and_then(|rb| rb.get(j)).unwrap_or(&p.shared);
                score += cell(w, qk, &x[inputs(r)]);
            }
        }
    }
    for (j, r) in bundle.ranges.iter().enumerate() {
        let w = &blocks[j];
        let mut dw = [[0.; 3]; 3];
        for &v in &x[inputs(r)] {
            let q = mat3x3_mul_vec3(w, v);
            for &k in keys {
                let z = OFFSET + dot3(k, q);
                score += relu2(z) - OFFSET * OFFSET;
                outer(&mut dw, scale3(k, 2. * z.max(0.)), v);
            }
        }
        for (dst, g) in grad[j * 9..].iter_mut().zip(dw.into_iter().flatten()) {
            *dst = g;
        }
    }
    Some((score, grad))
}

// Exact differential of the reading score with respect to ALL active
// query rows of `field.blocks` (full multi-row 81x81 live loss feedback).
pub(super) fn all_rows_gradient(
    field: &Field,
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
) -> Option<(f64, Vec<f64>)> {
    let p = field.independent.as_ref()?;
    if field.blocks.is_empty() {
        return None;
    }
    let width = field.blocks[0].len();
    let bundle = Bundle::new(field, tokens, hidden);
    if bundle.ranges.len() > width {
        return None;
    }
    let x = bundle.values(field, p);
    let q_rows = active_query_rows(p, &bundle);
    let mut grad = vec![0.; field.blocks.len() * width * 9];
    let mut score = cross_score(&bundle, &x, p);
    for qi in 0..q_rows {
        let keys = &x[bundle.ranges[qi].clone()];
        let row_blocks = field.blocks.get(qi);
        for (j, r) in bundle.ranges.iter().enumerate() {
            let w = row_blocks.and_then(|rb| rb.get(j)).unwrap_or(&p.shared);
            let mut dw = [[0.; 3]; 3];
            for &v in &x[inputs(r)] {
                let q = mat3x3_mul_vec3(w, v);
                for &k in keys {
                    let z = OFFSET + dot3(k, q);
                    score += relu2(z) - OFFSET * OFFSET;
                    if row_blocks.is_some() {
                        outer(&mut dw, scale3(k, 2. * z.max(0.)), v);
                    }
                }
            }
            if row_blocks.is_some() {
                let base = (qi * width + j) * 9;
                for (dst, g) in grad[base..base + 9]
                    .iter_mut()
                    .zip(dw.into_iter().flatten())
                {
                    *dst = g;
                }
            }
        }
    }
    Some((score, grad))
}

pub(super) fn adjust_all_rows(field: &mut Field, delta: &[f64], rate: f64) {
    if field.blocks.is_empty() {
        return;
    }
    let width = field.blocks[0].len();
    let stride = width * 9;
    for (qi, row) in field.blocks.iter_mut().enumerate() {
        let start = qi * stride;
        if start + stride <= delta.len() {
            known::adjust(row, &delta[start..start + stride], rate);
        }
    }
}

fn step(
    field: &mut Field,
    p: &mut Projections,
    wb: &mut DynamicWorkbench,
    bundle: &Bundle,
    y: &[f64],
    rate: f64,
    use_private_wb: bool,
) -> f64 {
    let x = bundle.values(field, p);
    let mut dx = vec![[0.; 3]; x.len()];
    let mut ds = [[0.; 3]; 3];
    let mut d_cross = [[0.; 3]; 3];
    let mut d_abstract_cross = [[0.; 3]; 3];
    let mut d_same_room = [[0.; 3]; 3];
    let mut cross_denom = 1.0_f64;
    let mut same_room_denom = 1.0_f64;
    let mut shared_rows = 0usize;
    let mut worst = 0.0_f64;
    for (i, &target) in y.iter().enumerate() {
        let multi = i == 0 && p.multi_row && bundle.split.is_some();
        let row_range = if multi {
            0..bundle.split.unwrap().max(1)
        } else {
            i..i + 1
        };
        shared_rows += row_range.len();
        let mut score = 0.;
        for qi in row_range.clone() {
            let keys = bundle.ranges[qi].clone();
            for (j, r) in bundle.ranges.iter().enumerate() {
                let w = if use_private_wb {
                    block(wb.slice_3x3(qi, j), &p.shared)
                } else {
                    p.shared
                };
                score += cell(&w, &x[keys.clone()], &x[inputs(r)]);
            }
        }
        let use_cross_here = i == 0 && p.use_cross && bundle.split.is_some();
        if use_cross_here {
            score += cross_score(bundle, &x, p);
        }
        let error = score - target;
        worst = worst.max(error.abs());
        let delta = rate * error.clamp(-1., 1.);
        for qi in row_range {
            let keys = bundle.ranges[qi].clone();
            for (j, r) in bundle.ranges.iter().enumerate() {
                let w = if use_private_wb {
                    block(wb.slice_3x3(qi, j), &p.shared)
                } else {
                    p.shared
                };
                let wt = mat3x3_transpose(&w);
                let mut dw = [[0.; 3]; 3];
                for b in inputs(r) {
                    let q = mat3x3_mul_vec3(&w, x[b]);
                    let mut dq = [0.; 3];
                    for a in keys.clone() {
                        let d = delta * 2. * (OFFSET + dot3(x[a], q)).max(0.);
                        dx[a] = add3(dx[a], scale3(q, d));
                        dq = add3(dq, scale3(x[a], d));
                    }
                    dx[b] = add3(dx[b], mat3x3_mul_vec3(&wt, dq));
                    outer(&mut dw, dq, x[b]);
                }
                for a in 0..3 {
                    for b in 0..3 {
                        if use_private_wb {
                            wb.weights[3 * qi + a][3 * j + b] -= 0.045 * dw[a][b];
                        }
                        ds[a][b] += dw[a][b];
                    }
                }
            }
        }
        if use_cross_here {
            let split = bundle.split.unwrap();
            let scale = cross_scale(split, bundle.ranges.len());
            let q_end = bundle.ranges[split - 1].end;
            let s_delta = delta * scale;
            cross_denom = ((split * (bundle.ranges.len() - split)) as f64).sqrt().max(1.);
            // 1. Backprop Tier-1 Frontier 81x81 (`!(old && old)`) and optional
            //    Tier-2 Higher-Layer Abstract Cross (`old && old`).
            let wc = p.cross;
            let wct = mat3x3_transpose(&wc);
            let wa = p.abstract_cross;
            let wat = mat3x3_transpose(&wa);
            let mut q_front_ids = Vec::new();
            let mut q_old_ids = Vec::new();
            for a in 0..q_end {
                let atom = bundle.atoms[a];
                if !is_cross_operand(atom) {
                    continue;
                }
                if is_settled_room(atom) {
                    q_old_ids.push(a);
                } else {
                    q_front_ids.push(a);
                }
            }
            for b in q_end..bundle.atoms.len() {
                let atom = bundle.atoms[b];
                if !is_cross_operand(atom) {
                    continue;
                }
                let b_old = is_settled_room(atom);
                // Tier 1: Frontier pairs (`!(a_old && b_old)`)
                let q = mat3x3_mul_vec3(&wc, x[b]);
                let mut dq = [0.; 3];
                for &a in &q_front_ids {
                    let d = s_delta * 2. * (OFFSET + dot3(x[a], q)).max(0.);
                    dx[a] = add3(dx[a], scale3(q, d));
                    dq = add3(dq, scale3(x[a], d));
                }
                if !b_old {
                    for &a in &q_old_ids {
                        let d = s_delta * 2. * (OFFSET + dot3(x[a], q)).max(0.);
                        dx[a] = add3(dx[a], scale3(q, d));
                        dq = add3(dq, scale3(x[a], d));
                    }
                }
                dx[b] = add3(dx[b], mat3x3_mul_vec3(&wct, dq));
                outer(&mut d_cross, dq, x[b]);

                // Tier 2: Higher-layer Abstract Old x Old (only when enabled)
                if b_old && p.allow_abstract && !q_old_ids.is_empty() {
                    let qa = mat3x3_mul_vec3(&wa, x[b]);
                    let mut dqa = [0.; 3];
                    for &a in &q_old_ids {
                        let d = s_delta * 2. * (OFFSET + dot3(x[a], qa)).max(0.);
                        dx[a] = add3(dx[a], scale3(qa, d));
                        dqa = add3(dqa, scale3(x[a], d));
                    }
                    dx[b] = add3(dx[b], mat3x3_mul_vec3(&wat, dqa));
                    outer(&mut d_abstract_cross, dqa, x[b]);
                }
            }
            // 2. Backprop same-room direct 3D x 3D.
            let mut q_rooms = BTreeMap::<(u8, usize), Vec<Vector>>::new();
            for &atom in &bundle.atoms[..q_end] {
                if let Some((kind, id, v)) = same_room_key(atom) {
                    q_rooms.entry((kind, id)).or_default().push(v);
                }
            }
            if !q_rooms.is_empty() {
                let mut s_rooms = BTreeMap::<(u8, usize), Vec<Vector>>::new();
                for &atom in &bundle.atoms[q_end..] {
                    if let Some((kind, id, v)) = same_room_key(atom) {
                        if q_rooms.contains_key(&(kind, id)) {
                            s_rooms.entry((kind, id)).or_default().push(v);
                        }
                    }
                }
                let total_pairs: usize = s_rooms
                    .iter()
                    .map(|(k, sv)| q_rooms[k].len() * sv.len())
                    .sum();
                if total_pairs > 0 {
                    let sr_delta = delta * SAME_ROOM_SCALE;
                    let ws = p.same_room;
                    for (key, sv) in s_rooms {
                        let qvs = &q_rooms[&key];
                        for v in sv {
                            let q = mat3x3_mul_vec3(&ws, v);
                            let mut dq = [0.; 3];
                            for &k in qvs {
                                let d = sr_delta * 2. * (OFFSET + dot3(k, q)).max(0.);
                                dq = add3(dq, scale3(k, d));
                            }
                            outer(&mut d_same_room, dq, v);
                        }
                    }
                    same_room_denom = (total_pairs as f64).max(1.0);
                }
            }
        }
    }
    // All accumulations below are derivatives of the same parameter.
    let shared_denom = (shared_rows.max(1) * bundle.ranges.len()) as f64;
    for a in 0..3 {
        for b in 0..3 {
            p.shared[a][b] -= 0.045 * ds[a][b] / shared_denom;
            if p.use_cross {
                p.cross[a][b] -= 0.045 * d_cross[a][b] / cross_denom;
                if p.allow_abstract {
                    p.abstract_cross[a][b] -= 0.045 * d_abstract_cross[a][b] / cross_denom;
                }
                p.same_room[a][b] -= 0.045 * d_same_room[a][b] / same_room_denom;
            }
        }
    }
    for (&atom, d) in bundle.atoms.iter().zip(dx) {
        match atom {
            Atom::Query => field.key_bias = sub3(field.key_bias, scale3(d, 0.025)),
            Atom::Learned(id) => field.weights[id] = sub3(field.weights[id], scale3(d, 0.025)),
            Atom::External(frame, v) => {
                let rate = if matches!(
                    frame,
                    Frame::Raw | Frame::Ground(_) | Frame::Room(_) | Frame::Memory | Frame::Peer(_)
                ) {
                    0.0005
                } else {
                    0.01
                };
                outer(&mut p.maps[p.index[&frame]], scale3(d, -rate), v);
            }
        }
    }
    worst
}

// Keep the private 81x81 blocks, shuffled example order and PRNG across
// checkpoints. The inference snapshot in field.blocks already includes S.
pub(super) struct Practice {
    wb: DynamicWorkbench,
    order: Vec<usize>,
    rng: FastRng,
    previous: bool,
}

impl Practice {
    pub(super) fn new(examples: &[(Vec<Token>, Vec<Token>, &Story)], rng: FastRng) -> Self {
        Self {
            wb: DynamicWorkbench::new(examples.iter().map(|e| e.0.len()).max().unwrap_or(0)),
            order: (0..examples.len()).collect(),
            rng,
            previous: false,
        }
    }
}

pub(super) fn fit(
    field: &mut Field,
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    rng: &mut FastRng,
) {
    let mut state = Practice::new(examples, rng.clone());
    let epochs = (9600 / examples.len().max(1)).max(2);
    practice(field, examples, enc, &mut state, 0..epochs, epochs);
    *rng = state.rng;
}

pub(super) fn practice(
    field: &mut Field,
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    state: &mut Practice,
    span: std::ops::Range<usize>,
    epochs: usize,
) {
    train(field, examples, enc, state, span, epochs, None)
}

// A latent switch gets a scalar activation from the observed split,
// without manufacturing a continuation or consulting a story's text.
pub(super) fn switch(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
) -> Field {
    switch_for_epochs(examples, enc, labels, seed, switch_epochs(examples.len()))
}

pub(super) fn switch_epochs(size: usize) -> usize {
    (9600 / size.max(1)).max(2)
}

pub(super) fn switch_for_epochs(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
) -> Field {
    continue_switch(examples, enc, labels, seed, epochs, None)
}

#[allow(dead_code)]
pub(super) fn switch_for_epochs_cross(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
    use_cross: bool,
) -> Field {
    continue_switch_layered(examples, enc, labels, seed, epochs, None, use_cross, false)
}

pub(super) fn switch_for_epochs_layered(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
    use_cross: bool,
    allow_abstract: bool,
) -> Field {
    continue_switch_layered(
        examples,
        enc,
        labels,
        seed,
        epochs,
        None,
        use_cross,
        allow_abstract,
    )
}

// Start a new local workbench from an immutable earlier reader. Frame ids
// for rooms, peers and inferred tags are local to each course.
pub(super) fn continue_switch(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
    earlier: Option<&Field>,
) -> Field {
    continue_switch_layered(examples, enc, labels, seed, epochs, earlier, false, false)
}

pub(super) fn continue_switch_cross(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
    earlier: Option<&Field>,
    use_cross: bool,
) -> Field {
    continue_switch_layered(examples, enc, labels, seed, epochs, earlier, use_cross, false)
}

pub(super) fn continue_switch_layered(
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    labels: &[bool],
    seed: u64,
    epochs: usize,
    earlier: Option<&Field>,
    use_cross: bool,
    allow_abstract: bool,
) -> Field {
    assert!(epochs > 0);
    assert_eq!(examples.len(), labels.len());
    let (mut field, rng) =
        Field::initialize(Continuation::Sentence(String::new()), examples, enc, seed);
    let mut state = Practice::new(examples, rng);
    let allow_abstract = use_cross && allow_abstract;
    if let Some(old) = earlier {
        let previous = old
            .independent
            .as_ref()
            .expect("independent reading switch");
        let mut p = Projections {
            shared: previous.shared,
            cross: if use_cross && previous.use_cross {
                previous.cross
            } else {
                [[0.; 3]; 3]
            },
            abstract_cross: if allow_abstract && previous.allow_abstract {
                previous.abstract_cross
            } else {
                [[0.; 3]; 3]
            },
            same_room: if use_cross && previous.use_cross {
                previous.same_room
            } else {
                [[0.; 3]; 3]
            },
            use_cross,
            allow_abstract,
            multi_row: use_cross,
            ..Default::default()
        };
        for (&frame, &id) in &previous.index {
            if matches!(
                frame,
                Frame::Raw
                    | Frame::Memory
                    | Frame::Reading
                    | Frame::ReadingPrev
                    | Frame::ReadingNext
            ) {
                p.index.insert(frame, p.maps.len());
                p.maps.push(previous.maps[id]);
            }
        }
        field.key_bias = old.key_bias;
        let mut common = 0;
        for (unit, &id) in &field.index {
            if let Unit::Lexeme(_) | Unit::Source(_) = unit {
                if let Some(&from) = old.index.get(unit) {
                    field.weights[id] = old.weights[from];
                    common += usize::from(matches!(unit, Unit::Lexeme(_)));
                }
            }
        }
        // Inference blocks already include the shared correction.
        let copy_rows = state.wb.active_slots.min(old.blocks.len());
        let width = state.wb.active_slots.min(old.blocks[0].len());
        for qi in 0..copy_rows {
            for (j, w) in old.blocks[qi][..width].iter().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        state.wb.weights[3 * qi + a][3 * j + b] = w[a][b] - p.shared[a][b];
                    }
                }
            }
        }
        println!(
            "启蒙继承 共同词形 {common} 位置块 {copy_rows}x{width} 共用投影 {}",
            p.maps.len()
        );
        field.independent = Some(p);
    } else if use_cross {
        field.independent = Some(Projections {
            use_cross: true,
            allow_abstract,
            multi_row: true,
            ..Default::default()
        });
    }
    train(
        &mut field,
        examples,
        enc,
        &mut state,
        0..epochs,
        epochs,
        Some(labels),
    );
    field
}

fn train(
    field: &mut Field,
    examples: &[(Vec<Token>, Vec<Token>, &Story)],
    enc: &Encoder,
    state: &mut Practice,
    span: std::ops::Range<usize>,
    epochs: usize,
    labels: Option<&[bool]>,
) {
    let mut p = field.independent.take().unwrap_or_default();
    let mut data = Vec::new();
    let mut width = 0;
    let mut rows = 0;
    for (tokens, anon, story) in examples {
        let views = [
            Bundle::new(field, tokens, None),
            Bundle::new(field, anon, Some(&enc.referents)),
        ];
        for view in &views {
            for &a in &view.atoms {
                if let Atom::External(frame, _) = a {
                    p.index.entry(frame).or_insert_with(|| {
                        p.maps.push(initial(frame));
                        p.maps.len() - 1
                    });
                }
            }
        }
        let y = match labels {
            Some(bits) => vec![f64::from(bits[data.len()])],
            None => field.targets(tokens, story),
        };
        width = width.max(tokens.len());
        rows = rows.max(y.len());
        if p.multi_row {
            if let Some(sp) = views[0].split {
                rows = rows.max(sp);
            }
        }
        let alt = if p.multi_row && p.use_cross && labels.is_some() {
            views[0].without_settled_ground()
        } else {
            None
        };
        data.push((views, alt, y));
    }
    let Practice {
        wb,
        order,
        rng,
        previous,
    } = state;
    assert_eq!(width, wb.active_slots);
    assert_eq!(order.len(), data.len());
    for epoch in span {
        let rate = (2.0 * (epochs - epoch) as f64 / epochs as f64).min(1.);
        for i in (1..data.len()).rev() {
            let j = rng.next_u64() as usize % (i + 1);
            order.swap(i, j);
        }
        let mut worst = 0.0_f64;
        for &i in order.iter() {
            let (views, alt, y) = &data[i];
            let err = step(field, &mut p, wb, &views[epoch % 2], y, rate, true);
            worst = worst.max(err);
            // Verified-route exclusion ("已被验证过的正确关系/位置捷径不参加计算"):
            // once the primary memorized route (D# + private slot blocks wb[qi][j])
            // already solves this example, mask out BOTH settled D# rooms AND private
            // slot-position blocks wb, forcing position-invariant 3D relation rooms
            // (P#/PV#/PS#/K#/A#), cross-sentence relay (←/→), and shared 81x81 to
            // independently reach the same answer ("殊途同归").
            if p.multi_row && p.use_cross && labels.is_some() && err < 0.35 {
                let masked = alt.as_ref().unwrap_or(&views[0]);
                let alt_err = step(field, &mut p, wb, masked, y, rate * 0.65, false);
                worst = worst.max(alt_err * 0.5);
            }
        }
        if *previous && worst < 0.05 {
            break;
        }
        *previous = worst < 0.05;
    }
    field.blocks = (0..rows)
        .map(|i| {
            (0..width)
                .map(|j| block(wb.slice_3x3(i, j), &p.shared))
                .collect()
        })
        .collect();
    field.independent = Some(p);
}

pub(super) fn terms(
    field: &Field,
    p: &Projections,
    tokens: &[Token],
    hidden: Option<&BTreeSet<String>>,
) -> Option<Vec<(f64, f64)>> {
    if field.blocks.is_empty() {
        return None;
    }
    let bundle = Bundle::new(field, tokens, hidden);
    let x = bundle.values(field, p);
    Some(
        bundle
            .ranges
            .iter()
            .enumerate()
            .take(if matches!(field.kind, Continuation::Span(..)) {
                tokens.len()
            } else {
                1
            })
            .map(|(i, keys)| {
                if i == 0 && p.multi_row && bundle.split.is_some() {
                    let score = base_81_score(field, p, &bundle, &x) + cross_score(&bundle, &x, p);
                    return (score, 0.);
                }
                let mut score: f64 = bundle
                    .ranges
                    .iter()
                    .enumerate()
                    .map(|(j, r)| {
                        let w = field
                            .blocks
                            .get(i)
                            .and_then(|row| row.get(j))
                            .unwrap_or(&p.shared);
                        cell(w, &x[keys.clone()], &x[inputs(r)])
                    })
                    .sum();
                if i == 0 {
                    score += cross_score(&bundle, &x, p);
                }
                (score, 0.)
            })
            .collect(),
    )
}

/// Fixed constant per-pair scales for Dynamic D×D dual-layer cross-relation blocks (M1 & M2).
/// Strictly constant (ZERO averaging over room/token counts) so adding new active rooms never
/// dilutes existing rooms' sharp signals. Layer 2 uses a larger constant because it is already
/// gated by sparse `alpha1 = ReLU²(y1 - tau1) ∈ [0, ~0.5]`.
const DUAL_SCALE_L1: f64 = 0.06;
const DUAL_SCALE_L2: f64 = 0.30;
const DUAL_BASE_CHANNELS: usize = 16;

/// Packed active-frontier D-dim representation (`D = 3 * num_channels`, missing dims padded with 0).
/// Settled old rooms (`D#`, slot < `FRONTIER_GROUND_BASE`) are STRICTLY EXCLUDED (never occupy
/// attention slots). Each active channel holds its own independent 3D vectors (multiple words in
/// the same room stay separate, never merged or averaged, zero cross-space vector addition).
#[derive(Clone, Debug, Default)]
pub(super) struct ActiveDVec {
    pub(super) channels: BTreeMap<usize, Vec<Vector>>,
    /// Ordered lexical 3D sequence for relative-position matching (`who comes before whom`,
    /// completely invariant to absolute sentence offset/length).
    pub(super) lex_seq: Vec<Vector>,
    pub(super) max_channel: usize,
}

impl ActiveDVec {
    pub(super) fn push(&mut self, ch: usize, v: Vector) {
        if crate::math3d::norm3(v) <= 1e-9 {
            return;
        }
        self.channels.entry(ch).or_default().push(v);
        if ch + 1 > self.max_channel {
            self.max_channel = ch + 1;
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn active_dim(&self) -> usize {
        self.max_channel.max(DUAL_BASE_CHANNELS) * 3
    }
}

/// Map an active/frontier room to its role-aligned 3D channel slot inside the dynamic D×D matrix.
/// Returns `None` for settled old `D#` rooms (Invariant 12: settled rooms DO NOT occupy attention!).
pub(super) fn frontier_channel_for_room(
    slot: usize,
    info: Option<&blocks::RoomInfo>,
    overflow: &mut BTreeMap<usize, usize>,
) -> Option<usize> {
    if let Some(meta) = info {
        let lbl = meta.label.as_str();
        if let Some(rest) = lbl.strip_prefix("P#") {
            let k = rest.parse::<usize>().unwrap_or(0);
            if k < 3 {
                return Some(1 + k);
            }
        } else if let Some(rest) = lbl.strip_prefix("PV#") {
            let k = rest.parse::<usize>().unwrap_or(0);
            return Some(4 + (k % 2));
        } else if let Some(rest) = lbl.strip_prefix("PS#") {
            let k = rest.parse::<usize>().unwrap_or(0);
            return Some(6 + (k % 2));
        } else if lbl.starts_with("S#") || lbl.starts_with("旧S#") {
            return Some(8);
        } else if lbl.starts_with("K#") || lbl.starts_with("K2#") {
            return Some(9);
        } else if let Some(rest) = lbl.strip_prefix("A#") {
            let k = rest.parse::<usize>().unwrap_or(0);
            if k < 4 {
                return Some(10 + k);
            }
        } else if slot < blocks::FRONTIER_GROUND_BASE {
            // Settled old global room (e.g. D# / R#): strictly excluded from attention!
            return None;
        }
    } else if slot < blocks::FRONTIER_GROUND_BASE {
        return None;
    }
    // Dynamic +3D overflow channel for extra active frontier rooms (expands D: 48 -> 81 -> 126...).
    let next_ch = DUAL_BASE_CHANNELS + overflow.len();
    Some(*overflow.entry(slot).or_insert(next_ch))
}

/// Pack Question (`0..split`) and Candidate Sentence (`split..`) tokens into dynamic D-dim
/// active-frontier channel vectors (`ActiveDVec`), excluding all settled old rooms (`D#`).
pub(super) fn pack_active_passage<'a>(
    rows: &[Vec<Token>],
    room_info: impl Fn(usize) -> Option<&'a blocks::RoomInfo>,
) -> (ActiveDVec, Vec<ActiveDVec>, usize) {
    pack_with_origins(rows, room_info, |_, _, _, _, _| {})
}

/// Report active operands at the point where their real (including overflow)
/// channel is assigned. The question is packed once, independent of row count.
pub(super) fn pack_with_origins<'a>(
    rows: &[Vec<Token>],
    room_info: impl Fn(usize) -> Option<&'a blocks::RoomInfo>,
    mut observe: impl FnMut(Option<usize>, usize, usize, usize, Vector),
) -> (ActiveDVec, Vec<ActiveDVec>, usize) {
    let mut overflow = BTreeMap::<usize, usize>::new();
    let mut q_vec = ActiveDVec::default();
    let mut s_vecs = Vec::with_capacity(rows.len());
    let mut q_packed = false;
    let mut max_ch = DUAL_BASE_CHANNELS;

    for (row_id, row) in rows.iter().enumerate() {
        let split = split_boundary(row).unwrap_or(0);
        if !q_packed && split > 0 {
            for (at, tok) in row[..split].iter().enumerate() {
                if tok.text == "？" {
                    continue;
                }
                q_vec.push(0, tok.raw);
                q_vec.lex_seq.push(tok.raw);
                for &(slot, v) in &tok.grounded {
                    if let Some(ch) = frontier_channel_for_room(slot, room_info(slot), &mut overflow)
                    {
                        q_vec.push(ch, v);
                        if crate::math3d::norm3(v) > 1e-9 {
                            observe(None, at, slot, ch, v);
                        }
                    }
                }
            }
            max_ch = max_ch.max(q_vec.max_channel);
            q_packed = true;
        }
        let mut sv = ActiveDVec::default();
        for (at, tok) in row[split..].iter().enumerate() {
            sv.push(0, tok.raw);
            sv.lex_seq.push(tok.raw);
            for &(slot, v) in &tok.grounded {
                if let Some(ch) = frontier_channel_for_room(slot, room_info(slot), &mut overflow) {
                    sv.push(ch, v);
                    if crate::math3d::norm3(v) > 1e-9 {
                        observe(Some(row_id), at, slot, ch, v);
                    }
                }
            }
            for e in &tok.incoming {
                if e.gain.abs() > 1e-6 {
                    let v = scale3(mat3x3_mul_vec3(&e.rotation, tok.raw), e.gain);
                    match e.frame {
                        Frame::ReadingPrev => sv.push(14, v),
                        Frame::ReadingNext => sv.push(15, v),
                        _ => {}
                    }
                }
            }
        }
        max_ch = max_ch.max(sv.max_channel);
        s_vecs.push(sv);
    }
    (q_vec, s_vecs, max_ch)
}

#[inline]
fn valid_dual_pair(r: usize, c: usize, allow_lex: bool) -> bool {
    // M1 allows lexical match (W x W) + FULL relation-to-relation D×D (r >= 1, c >= 1).
    // M2 (cross-sentence relay) is PURE 3D relation-to-relation D×D (r >= 1, c >= 1) so
    // shared filler characters in W never leak across unrelated sentences!
    (allow_lex && r == 0 && c == 0) || (r >= 1 && c >= 1)
}

fn eval_dual_matrix(
    blocks: &BTreeMap<(usize, usize), Matrix>,
    src: &ActiveDVec,
    dst: &ActiveDVec,
    scale: f64,
    allow_lex: bool,
) -> f64 {
    evaluate_pairs(blocks, src, dst, scale, allow_lex, None)
}

fn evaluate_pairs(
    blocks: &BTreeMap<(usize, usize), Matrix>,
    src: &ActiveDVec,
    dst: &ActiveDVec,
    scale: f64,
    allow_lex: bool,
    memory: Option<(&ErrorMemory, Hop)>,
) -> f64 {
    evaluate_pairs_counted(blocks, src, dst, scale, allow_lex, memory).0
}

fn evaluate_pairs_counted(
    blocks: &BTreeMap<(usize, usize), Matrix>,
    src: &ActiveDVec,
    dst: &ActiveDVec,
    scale: f64,
    allow_lex: bool,
    memory: Option<(&ErrorMemory, Hop)>,
) -> (f64, usize) {
    let mut total = 0.0;
    let mut checks = 0usize;
    for (&r, sv) in &src.channels {
        for (&c, dv) in &dst.channels {
            if !valid_dual_pair(r, c, allow_lex) {
                continue;
            }
            if let Some(w) = blocks.get(&(r, c)) {
                let gate = memory.and_then(|(m, h)| m.get(h, r, c));
                checks += sv.len() * dv.len();
                total += scale * mistakes::gated_cell(w, sv, dv, gate);
            }
        }
    }
    (total, checks)
}

fn accum_dual_grad(
    grads: &mut BTreeMap<(usize, usize), Matrix>,
    blocks: &BTreeMap<(usize, usize), Matrix>,
    src: &ActiveDVec,
    dst: &ActiveDVec,
    coeff: f64,
    layer_scale: f64,
    allow_lex: bool,
) {
    if coeff.abs() <= 1e-12 {
        return;
    }
    let scale = coeff * layer_scale;
    for (&r, sv) in &src.channels {
        for (&c, dv) in &dst.channels {
            if !valid_dual_pair(r, c, allow_lex) {
                continue;
            }
            let w = blocks.get(&(r, c)).copied().unwrap_or([[0.; 3]; 3]);
            let mut g_block = [[0.; 3]; 3];
            let mut active = false;
            for &v in dv {
                let wv = mat3x3_mul_vec3(&w, v);
                for &u in sv {
                    let z = OFFSET + dot3(u, wv);
                    if z > 0.0 {
                        active = true;
                        let g = 2.0 * z * scale;
                        for a in 0..3 {
                            for b in 0..3 {
                                g_block[a][b] += g * u[a] * v[b];
                            }
                        }
                    }
                }
            }
            if active {
                let entry = grads.entry((r, c)).or_insert([[0.; 3]; 3]);
                for a in 0..3 {
                    for b in 0..3 {
                        entry[a][b] += g_block[a][b];
                    }
                }
            }
        }
    }
}

fn apply_block_step(
    blocks: &mut BTreeMap<(usize, usize), Matrix>,
    grads: &BTreeMap<(usize, usize), Matrix>,
    lr: f64,
    decay: f64,
    max_block_norm: f64,
) {
    for (&key, g) in grads {
        let gn = frobenius(g);
        if gn <= 1e-12 {
            continue;
        }
        let clip = if gn > 1.0 { 1.0 / gn } else { 1.0 };
        let w = blocks.entry(key).or_insert([[0.; 3]; 3]);
        for a in 0..3 {
            for b in 0..3 {
                w[a][b] = w[a][b] * (1.0 - lr * decay) - lr * clip * g[a][b];
            }
        }
        let wn = frobenius(w);
        if wn > max_block_norm {
            let s = max_block_norm / wn;
            for a in 0..3 {
                for b in 0..3 {
                    w[a][b] *= s;
                }
            }
        }
    }
}

/// 5 relative-order buckets recording strictly WHO comes before/at/after WHOM:
/// `0: far_before (sj < qi - 1)`, `1: adj_before (sj == qi - 1)`, `2: aligned (sj == qi)`,
/// `3: adj_after (sj == qi + 1)`, `4: far_after (sj > qi + 1)`.
#[inline]
fn rel_order_bucket(qi: usize, sj: usize) -> usize {
    let diff = sj as isize - qi as isize;
    if diff <= -2 {
        0
    } else if diff == -1 {
        1
    } else if diff == 0 {
        2
    } else if diff == 1 {
        3
    } else {
        4
    }
}

fn eval_rel_order(rel: &[Matrix; 5], q_seq: &[Vector], s_seq: &[Vector], scale: f64) -> f64 {
    let mut total = 0.0;
    for (qi, &u) in q_seq.iter().enumerate() {
        for (sj, &v) in s_seq.iter().enumerate() {
            let b = rel_order_bucket(qi, sj);
            let wv = mat3x3_mul_vec3(&rel[b], v);
            total += scale * (relu2(OFFSET + dot3(u, wv)) - OFFSET * OFFSET);
        }
    }
    total
}

fn accum_rel_order_grad(
    g_rel: &mut [Matrix; 5],
    rel: &[Matrix; 5],
    q_seq: &[Vector],
    s_seq: &[Vector],
    coeff: f64,
    layer_scale: f64,
) {
    if coeff.abs() <= 1e-12 {
        return;
    }
    let scale = coeff * layer_scale;
    for (qi, &u) in q_seq.iter().enumerate() {
        for (sj, &v) in s_seq.iter().enumerate() {
            let b = rel_order_bucket(qi, sj);
            let wv = mat3x3_mul_vec3(&rel[b], v);
            let z = OFFSET + dot3(u, wv);
            if z > 0.0 {
                let g = 2.0 * z * scale;
                for r in 0..3 {
                    for c in 0..3 {
                        g_rel[b][r][c] += g * u[r] * v[c];
                    }
                }
            }
        }
    }
}

#[inline]
fn sigmoid_gate(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}

fn eval_q_gate(w: Vector, bias: f64, q_seq: &[Vector]) -> f64 {
    let mut h = bias;
    for &u in q_seq {
        h += dot3(w, u);
    }
    sigmoid_gate(h)
}

fn accum_q_gate_grad(
    g_w: &mut Vector,
    g_bias: &mut f64,
    _w: Vector,
    q_seq: &[Vector],
    d_gate: f64,
    gate_val: f64,
) {
    let d_h = d_gate * gate_val * (1.0 - gate_val);
    if d_h.abs() <= 1e-12 {
        return;
    }
    *g_bias += d_h;
    for &u in q_seq {
        for i in 0..3 {
            g_w[i] += d_h * u[i];
        }
    }
}

/// Dynamic D×D Zero-Padded Residual-Free Dual-Layer Cross-Relation Attention (`v17`, B11):
/// - Settled old `D#` rooms never occupy slots; `D = 3 * channels` grows dynamically as
///   active frontier 3D rooms grow (`48 -> 81 -> 126...`), padding missing dims with `0`.
/// - Layer 1 (`m1` + `rel_m1`): `SO(3)`-aligned cross-relation `D×D` blocks + 5 relative
///   word-order kernels (`before / aligned / after`) -> sparse 1-hop activation `alpha1[s]`.
/// - Layer 2 (`m2_fwd` for `s' < s` + `m2_bwd` for `s' > s`, ZERO residual `x + Attn(x)`):
///   direction-aware relative sentence-order relay gated by Question-intent gates
///   (`q_gate_fwd(Q)` / `q_gate_bwd(Q)`).
#[derive(Clone, Debug)]
pub(super) struct DualDynamicAttn {
    pub(super) mistakes: ErrorMemory,
    pub(super) channels: usize,
    pub(super) m1: BTreeMap<(usize, usize), Matrix>,
    /// Relative word-order 3×3 kernels (`far_before, adj_before, aligned, adj_after, far_after`).
    pub(super) rel_m1: [Matrix; 5],
    /// Forward relative-order Layer-2 D×D relay (`s' < s`: earlier evidence -> later effect).
    pub(super) m2: BTreeMap<(usize, usize), Matrix>,
    /// Backward relative-order Layer-2 D×D relay (`s' > s`: later evidence -> earlier cause).
    pub(super) m2_bwd: BTreeMap<(usize, usize), Matrix>,
    /// Learned Question-intent transistor gates opening/closing forward & backward multi-hop relay.
    pub(super) q_gate_fwd_w: Vector,
    pub(super) q_gate_fwd_bias: f64,
    pub(super) q_gate_bwd_w: Vector,
    pub(super) q_gate_bwd_bias: f64,
    pub(super) tau1: f64,
}

impl Default for DualDynamicAttn {
    fn default() -> Self {
        Self::new()
    }
}

/// Exact vs theoretical-upper-bound atom-pair counts recorded inside `forward_passage_counted` (B45).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct ForwardPassCounts {
    /// Actual M1 atom-pair evaluations where `(r, c)` is valid and present in `m1`.
    pub(super) m1_checks: usize,
    /// Actual M2 atom-pair evaluations where `alpha1[sp] > 0.0`, `sp != s`, and `(r, c)` is present.
    pub(super) m2_checks: usize,
    /// Dense cross-row theoretical upper bound (`|Q| * |S| + sum_i |S_i| * (|S| - |S_i|)`).
    pub(super) theoretical_upper_bound: usize,
}

impl ForwardPassCounts {
    pub(super) fn actual(&self) -> usize {
        self.m1_checks + self.m2_checks
    }
}

impl DualDynamicAttn {
    pub(super) fn new() -> Self {
        let mut m1 = BTreeMap::new();
        let mut m2 = BTreeMap::new();
        let mut m2_bwd = BTreeMap::new();
        let diag = |s: f64| [[s, 0., 0.], [0., s, 0.], [0., 0., s]];
        // Gentle diagonal seed on transferable active relation channels (P#, PV#, PS#, K#, A#).
        for ch in 1..14 {
            m1.insert((ch, ch), diag(0.06));
        }
        for ch in [1usize, 2, 3, 4, 5, 10, 11, 12, 13] {
            m2.insert((ch, ch), diag(0.08));
            m2_bwd.insert((ch, ch), diag(0.06));
        }
        Self {
            mistakes: ErrorMemory::default(),
            channels: DUAL_BASE_CHANNELS,
            m1,
            rel_m1: [[[0.; 3]; 3]; 5],
            m2,
            m2_bwd,
            q_gate_fwd_w: [0.05, 0.0, 0.0],
            q_gate_fwd_bias: 0.0,
            q_gate_bwd_w: [0.0, 0.05, 0.0],
            q_gate_bwd_bias: -0.2,
            tau1: 0.25,
        }
    }

    pub(super) fn active_dim(&self) -> usize {
        self.channels * 3
    }

    // Each old active channel keeps its basis and its exact blocks at
    // even addresses. Odd addresses are independent +3D observations
    // from deeper relationship paths. No lexical positions are added.
    pub(super) fn with_relation_ports(&self) -> Self {
        let mut model = self.clone();
        for blocks in [&mut model.m1, &mut model.m2, &mut model.m2_bwd] {
            *blocks = std::mem::take(blocks)
                .into_iter()
                .map(|((r, c), w)| ((2 * r, 2 * c), w))
                .collect();
        }
        model.channels *= 2;
        model
    }

    /// Positive evidence and its direction in the destination basis. Use
    /// the very same learned blocks, centering and inhibition as forward_passage.
    pub(super) fn interaction(
        &self,
        hop: Hop,
        (r, u): (usize, Vector),
        (c, v): (usize, Vector),
    ) -> Option<(f64, Vector)> {
        let (blocks, scale) = match hop {
            Hop::First => (&self.m1, DUAL_SCALE_L1),
            Hop::Forward => (&self.m2, DUAL_SCALE_L2),
            Hop::Backward => (&self.m2_bwd, DUAL_SCALE_L2),
        };
        let w = blocks.get(&(r, c))?;
        let value = scale * mistakes::gated_cell(w, &[u], &[v], self.mistakes.get(hop, r, c));
        (value.is_finite() && value > 0.).then(|| {
            (value, mat3x3_mul_vec3(&mat3x3_transpose(w), u))
        })
    }

    pub(super) fn intent(&self, q: &ActiveDVec) -> [f64; 2] {
        [
            eval_q_gate(self.q_gate_fwd_w, self.q_gate_fwd_bias, &q.lex_seq),
            eval_q_gate(self.q_gate_bwd_w, self.q_gate_bwd_bias, &q.lex_seq),
        ]
    }

    /// Exact dense forward pass returning `(y1, alpha1, z2, y2)` across all sentences of a passage.
    pub(super) fn forward_passage(
        &self,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (y1, alpha1, z2, y2, _) = self.forward_passage_counted(base_scores, q_vec, s_vecs);
        (y1, alpha1, z2, y2)
    }

    /// Exact forward pass returning `(y1, alpha1, z2, y2, counts)` where `counts` separates the
    /// actual `gated_cell` atom-pair evaluations executed (respecting `alpha1[sp] <= 0.0` row
    /// skips and absent sparse `(r, c)` blocks) from the dense cross-row theoretical upper bound.
    pub(super) fn forward_passage_counted(
        &self,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, ForwardPassCounts) {
        let n = base_scores.len();
        let mut y1 = Vec::with_capacity(n);
        let mut alpha1 = Vec::with_capacity(n);
        let mut m1_checks = 0usize;
        for s in 0..n {
            let (rel1, c1) = self.relation_score_counted(Hop::First, q_vec, &s_vecs[s]);
            m1_checks += c1;
            let z1 = rel1
                + eval_rel_order(&self.rel_m1, &q_vec.lex_seq, &s_vecs[s].lex_seq, DUAL_SCALE_L1 * 0.5);
            let v1 = base_scores[s] + z1;
            y1.push(v1);
            alpha1.push(relu2(v1 - self.tau1));
        }
        let [g_fwd, g_bwd] = self.intent(q_vec);
        let mut z2 = vec![0.0; n];
        let mut y2 = Vec::with_capacity(n);
        let mut m2_checks = 0usize;
        for s in 0..n {
            let mut relay = 0.0;
            for sp in 0..n {
                if sp == s || alpha1[sp] <= 0.0 {
                    continue;
                }
                if sp < s {
                    let (rel2, c2) =
                        self.relation_score_counted(Hop::Forward, &s_vecs[sp], &s_vecs[s]);
                    m2_checks += c2;
                    relay += g_fwd * alpha1[sp] * rel2;
                } else {
                    let (rel2, c2) =
                        self.relation_score_counted(Hop::Backward, &s_vecs[sp], &s_vecs[s]);
                    m2_checks += c2;
                    relay += g_bwd * alpha1[sp] * rel2;
                }
            }
            z2[s] = relay;
            y2.push(y1[s] + relay);
        }
        let q_atoms: usize = q_vec.channels.values().map(Vec::len).sum();
        let s_counts: Vec<usize> = s_vecs[..n]
            .iter()
            .map(|s| s.channels.values().map(Vec::len).sum())
            .collect();
        let total_s: usize = s_counts.iter().sum();
        let m1_upper = q_atoms * total_s;
        let m2_upper: usize = s_counts
            .iter()
            .map(|&c| c * total_s.saturating_sub(c))
            .sum();
        let counts = ForwardPassCounts {
            m1_checks,
            m2_checks,
            theoretical_upper_bound: m1_upper + m2_upper,
        };
        (y1, alpha1, z2, y2, counts)
    }

    /// Exact 3D ball-envelope folded decision pass for `--audit` verification:
    /// mathematically guaranteed to agree bit-for-bit with `forward_passage(y2 > 0.5)`!
    pub(super) fn predict_passage_folded(
        &self,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
    ) -> Vec<bool> {
        let (y1, alpha1, _, _) = self.forward_passage(base_scores, q_vec, s_vecs);
        let [g_fwd, g_bwd] = self.intent(q_vec);
        let n = base_scores.len();
        let mut out = Vec::with_capacity(n);
        for s in 0..n {
            let mut terms: Vec<(f64, f64, f64, usize, usize, usize, bool)> = Vec::new();
            let mut lo_sum = y1[s];
            let mut hi_sum = y1[s];
            for sp in 0..n {
                if sp == s || alpha1[sp] <= 0.0 {
                    continue;
                }
                let is_fwd = sp < s;
                let (m2_map, gate) = if is_fwd {
                    (&self.m2, g_fwd)
                } else {
                    (&self.m2_bwd, g_bwd)
                };
                let eff_scale = gate * alpha1[sp] * DUAL_SCALE_L2;
                for (&r, sv) in &s_vecs[sp].channels {
                    let g_src = BallGroup::from_vecs(sv.clone());
                    for (&c, dv) in &s_vecs[s].channels {
                        if !valid_dual_pair(r, c, false) {
                            continue;
                        }
                        let Some(w) = m2_map.get(&(r, c)) else {
                            continue;
                        };
                        let g_dst = BallGroup::from_vecs(dv.clone());
                        let wt = mat3x3_transpose(w);
                        let (lo, hi) = g_src.bounds(&g_dst, w, &wt, frobenius(w), eff_scale);
                        // The gate scales each signed contribution separately.
                        // An aggregate ungated ball may hide cancellation.
                        let (lo, hi) = if let Some(g) = self.mistakes.get(Hop::relay(is_fwd), r, c) {
                            let exact = eff_scale * mistakes::gated_cell(w, sv, dv, Some(g));
                            (exact, exact)
                        } else { (lo, hi) };
                        lo_sum += lo;
                        hi_sum += hi;
                        terms.push((hi - lo, lo, hi, sp, r, c, is_fwd));
                    }
                }
            }
            if lo_sum > 0.5 {
                out.push(true);
                continue;
            }
            if hi_sum <= 0.5 {
                out.push(false);
                continue;
            }
            terms.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut cur_lo = lo_sum;
            let mut cur_hi = hi_sum;
            let mut decided = None;
            for (_, lo, hi, sp, r, c, is_fwd) in terms {
                let (m2_map, gate) = if is_fwd {
                    (&self.m2, g_fwd)
                } else {
                    (&self.m2_bwd, g_bwd)
                };
                let w = &m2_map[&(r, c)];
                let exact = gate
                    * alpha1[sp]
                    * DUAL_SCALE_L2
                    * mistakes::gated_cell(
                        w, &s_vecs[sp].channels[&r], &s_vecs[s].channels[&c],
                        self.mistakes.get(Hop::relay(is_fwd), r, c),
                    );
                cur_lo += exact - lo;
                cur_hi += exact - hi;
                if cur_lo > 0.5 {
                    decided = Some(true);
                    break;
                }
                if cur_hi <= 0.5 {
                    decided = Some(false);
                    break;
                }
            }
            out.push(decided.unwrap_or(cur_lo > 0.5));
        }
        out
    }

    /// One exact analytical gradient step across `M2_fwd`, `M2_bwd`, Question-intent gates
    /// (`q_gate_fwd`/`q_gate_bwd`), `M1`, and relative word-order kernels `rel_m1`.
    pub(super) fn step_passage(
        &mut self,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
        truth: &[bool],
        lr: f64,
        decay: f64,
    ) -> f64 {
        self.step_blocks(base_scores, q_vec, s_vecs, truth, lr, decay, false)
    }

    pub(super) fn step_relations(
        &mut self,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
        truth: &[bool],
        lr: f64,
    ) -> f64 {
        self.step_blocks(base_scores, q_vec, s_vecs, truth, lr, 0., true)
    }

    fn step_blocks(
        &mut self,
        base_scores: &[f64],
        q_vec: &ActiveDVec,
        s_vecs: &[ActiveDVec],
        truth: &[bool],
        lr: f64,
        decay: f64,
        relations_only: bool,
    ) -> f64 {
        // Credit assignment to frozen old blocks is the last training phase.
        assert!(self.mistakes.is_empty(), "fit relation blocks before error memory");
        let max_ch = s_vecs
            .iter()
            .map(|v| v.max_channel)
            .fold(q_vec.max_channel.max(self.channels), usize::max);
        self.channels = max_ch;

        let n = base_scores.len();
        let (y1, alpha1, _, y2) = self.forward_passage(base_scores, q_vec, s_vecs);
        let [g_fwd, g_bwd] = self.intent(q_vec);
        let mut e2 = Vec::with_capacity(n);
        let mut loss = 0.0;
        for s in 0..n {
            let target = if truth[s] { 1.0 } else { 0.0 };
            let err = y2[s] - target;
            loss += 0.5 * err * err;
            e2.push(err);
        }

        let mut g_m2_fwd = BTreeMap::<(usize, usize), Matrix>::new();
        let mut g_m2_bwd = BTreeMap::<(usize, usize), Matrix>::new();
        let mut d_g_fwd = 0.0;
        let mut d_g_bwd = 0.0;
        let mut e1 = e2.clone();
        for sp in 0..n {
            let d_alpha = 2.0 * (y1[sp] - self.tau1).max(0.0);
            if alpha1[sp] <= 0.0 && d_alpha <= 0.0 {
                continue;
            }
            let mut relay_back = 0.0;
            for s in 0..n {
                if s == sp {
                    continue;
                }
                if sp < s {
                    let pair_val =
                        eval_dual_matrix(&self.m2, &s_vecs[sp], &s_vecs[s], DUAL_SCALE_L2, false);
                    if alpha1[sp] > 0.0 {
                        d_g_fwd += e2[s] * alpha1[sp] * pair_val;
                        accum_dual_grad(
                            &mut g_m2_fwd,
                            &self.m2,
                            &s_vecs[sp],
                            &s_vecs[s],
                            e2[s] * g_fwd * alpha1[sp],
                            DUAL_SCALE_L2,
                            false,
                        );
                    }
                    if d_alpha > 0.0 {
                        relay_back += e2[s] * g_fwd * pair_val;
                    }
                } else {
                    let pair_val = eval_dual_matrix(
                        &self.m2_bwd,
                        &s_vecs[sp],
                        &s_vecs[s],
                        DUAL_SCALE_L2,
                        false,
                    );
                    if alpha1[sp] > 0.0 {
                        d_g_bwd += e2[s] * alpha1[sp] * pair_val;
                        accum_dual_grad(
                            &mut g_m2_bwd,
                            &self.m2_bwd,
                            &s_vecs[sp],
                            &s_vecs[s],
                            e2[s] * g_bwd * alpha1[sp],
                            DUAL_SCALE_L2,
                            false,
                        );
                    }
                    if d_alpha > 0.0 {
                        relay_back += e2[s] * g_bwd * pair_val;
                    }
                }
            }
            e1[sp] += d_alpha * relay_back;
        }

        let mut g_m1 = BTreeMap::<(usize, usize), Matrix>::new();
        let mut g_rel = [[[0.; 3]; 3]; 5];
        for s in 0..n {
            accum_dual_grad(
                &mut g_m1,
                &self.m1,
                q_vec,
                &s_vecs[s],
                e1[s],
                DUAL_SCALE_L1,
                true,
            );
            accum_rel_order_grad(
                &mut g_rel,
                &self.rel_m1,
                &q_vec.lex_seq,
                &s_vecs[s].lex_seq,
                e1[s],
                DUAL_SCALE_L1 * 0.5,
            );
        }

        if relations_only {
            // A gradient is writable only if at least one operand was
            // discovered on reread. The old path and intent gates are frozen.
            let mut largest = 0.0_f64;
            for grad in [&mut g_m1, &mut g_m2_fwd, &mut g_m2_bwd] {
                grad.retain(|&(r, c), _| (r | c) & 1 == 1);
                for w in grad.values() {
                    largest = largest.max(frobenius(w));
                }
            }
            if largest > 1e-12 {
                // Use the existing block radius as the initial trust region.
                // The caller reduces this step against whole-question loss.
                let rate = lr * 0.75 / largest.min(1.);
                apply_block_step(&mut self.m1, &g_m1, rate, 0., 0.75);
                apply_block_step(&mut self.m2, &g_m2_fwd, rate, 0., 0.75);
                apply_block_step(&mut self.m2_bwd, &g_m2_bwd, rate, 0., 0.75);
            }
            return loss;
        }

        let mut g_fwd_w = [0.; 3];
        let mut g_fwd_b = 0.0;
        accum_q_gate_grad(
            &mut g_fwd_w,
            &mut g_fwd_b,
            self.q_gate_fwd_w,
            &q_vec.lex_seq,
            d_g_fwd,
            g_fwd,
        );
        let mut g_bwd_w = [0.; 3];
        let mut g_bwd_b = 0.0;
        accum_q_gate_grad(
            &mut g_bwd_w,
            &mut g_bwd_b,
            self.q_gate_bwd_w,
            &q_vec.lex_seq,
            d_g_bwd,
            g_bwd,
        );

        apply_block_step(&mut self.m2, &g_m2_fwd, lr, decay, 0.75);
        apply_block_step(&mut self.m2_bwd, &g_m2_bwd, lr, decay, 0.75);
        apply_block_step(&mut self.m1, &g_m1, lr, decay, 0.75);
        for b in 0..5 {
            let gn = frobenius(&g_rel[b]);
            if gn > 1e-12 {
                let clip = if gn > 1.0 { 1.0 / gn } else { 1.0 };
                for r in 0..3 {
                    for c in 0..3 {
                        self.rel_m1[b][r][c] =
                            self.rel_m1[b][r][c] * (1.0 - lr * decay) - lr * clip * g_rel[b][r][c];
                    }
                }
                let wn = frobenius(&self.rel_m1[b]);
                if wn > 0.60 {
                    let sc = 0.60 / wn;
                    for r in 0..3 {
                        for c in 0..3 {
                            self.rel_m1[b][r][c] *= sc;
                        }
                    }
                }
            }
        }
        let lr_gate = lr * 8.0;
        let step_vec = |w: &mut Vector, g: Vector, b: &mut f64, gb: f64| {
            let gn = crate::math3d::norm3(g);
            let clip = if gn > 1.0 { 1.0 / gn } else { 1.0 };
            for i in 0..3 {
                w[i] = (w[i] * (1.0 - lr * decay) - lr_gate * clip * g[i]).clamp(-2.5, 2.5);
            }
            *b = (*b * (1.0 - lr * decay) - lr_gate * gb.clamp(-1.0, 1.0)).clamp(-3.0, 3.0);
        };
        step_vec(&mut self.q_gate_fwd_w, g_fwd_w, &mut self.q_gate_fwd_bias, g_fwd_b);
        step_vec(&mut self.q_gate_bwd_w, g_bwd_w, &mut self.q_gate_bwd_bias, g_bwd_b);
        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

    #[test]
    fn primer_reuses_shared_parameters_without_copying_local_frame_ids() {
        let memory = SlimHippocampus::from_corpus(std::iter::empty(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let enc = Encoder::learn(&memory, &brain, &[], &BTreeMap::new(), 31);
        let mut words = enc.surface("甲乙", false);
        words[0].prior.push((0, [1., 0., 0.]));
        let story = Story {
            event: "甲乙",
            rest: vec![],
        };
        let rows = [(words.clone(), words, &story)];
        let train = |earlier| continue_switch(&rows, &enc, &[true], 31, 3, earlier);
        let first = train(None);
        let mut unrelated = first.clone();
        let original = first.blocks.clone();
        let next = train(Some(&first));
        assert_ne!(original, next.blocks);
        assert_eq!(first.blocks, original);
        let p = unrelated.independent.as_mut().unwrap();
        p.maps[p.index[&Frame::Room(0)]] = [[42.; 3]; 3];
        assert_eq!(train(Some(&unrelated)).blocks, next.blocks);
    }

    #[test]
    fn opposing_rooms_do_not_cancel_before_attention() {
        let a = [1., 0., 0.];
        let b = [-1., 0., 0.];
        let separate = cell(&I, &[a], &[a, b]);
        assert!(separate.abs() > 1e-6);
        assert_eq!(separate, cell(&I, &[a], &[b, a]));
        assert_eq!(separate, cell(&I, &[a], &[a]) + cell(&I, &[a], &[b]));
        assert_eq!(cell(&I, &[a], &[[0.; 3]]), 0.);
    }

    #[test]
    fn paired_attention_gradient_includes_both_sides_of_a_repeated_atom() {
        let mut field = Field {
            kind: Continuation::Sentence(String::new()),
            independent: None,
            weights: vec![[0.15, -0.05, 0.1]],
            index: BTreeMap::new(),
            key_bias: [0.2, 0., 0.1],
            local: [0.; 3],
            transport: [[0.; 3]; 3],
            probe: None,
            blocks: vec![],
        };
        let frame = Frame::Room(3);
        let mut p = Projections {
            index: BTreeMap::from([(frame, 0)]),
            maps: vec![initial(frame)],
            shared: I,
            ..Default::default()
        };
        let bundle = Bundle {
            atoms: vec![
                Atom::Query,
                Atom::Learned(0),
                Atom::External(frame, [0.6, 0.8, 0.]),
                Atom::Query,
                Atom::Learned(0),
            ],
            ranges: vec![0..3, 3..5],
            split: None,
        };
        let loss = |v: f64, m: f64, w: f64| {
            let mut f = field.clone();
            let mut maps = p.clone();
            f.weights[0][0] += v;
            maps.maps[0][0][1] += m;
            let x = bundle.values(&f, &maps);
            let mut first = maps.shared;
            first[0][1] += w;
            let score = cell(&first, &x[..3], &x[1..3]) + cell(&maps.shared, &x[..3], &x[4..]);
            0.5 * (score - 0.4).powi(2)
        };
        let e = 1e-6;
        let dv = (loss(e, 0., 0.) - loss(-e, 0., 0.)) / (2. * e);
        let dm = (loss(0., e, 0.) - loss(0., -e, 0.)) / (2. * e);
        let dw = (loss(0., 0., e) - loss(0., 0., -e)) / (2. * e);
        let mut wb = DynamicWorkbench::new(2);
        step(&mut field, &mut p, &mut wb, &bundle, &[0.4], 1., true);
        assert!(((0.15 - field.weights[0][0]) / 0.025 - dv).abs() < 1e-8);
        assert!((-p.maps[0][0][1] / 0.0005 - dm).abs() < 1e-8);
        assert!((-wb.weights[0][1] / 0.045 - dw).abs() < 1e-8);
    }

    #[test]
    fn replay_preserves_each_occurrence_and_room_even_beyond_training_width() {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
        let brain = build(&memory, 31, false).unwrap();
        let first = Experiment::train(&memory, &brain, STORIES, 31).unwrap();
        let layers = recursive::Layer::extract(first, true, true);
        assert!(!layers[0].fields.is_empty());
        let next = Experiment::relearn(
            &memory,
            &brain,
            STORIES,
            31,
            10031,
            layers,
            Training::Independent,
        )
        .unwrap();
        let field = next
            .fields
            .iter()
            .find(|f| matches!(f.kind, Continuation::Span(..)))
            .unwrap();
        let p = field.independent.as_ref().unwrap();
        let mut edges = 0;
        let mut rooms = BTreeSet::new();
        let mut used = false;
        for s in stories(STORIES) {
            let mut t = next.encoder.encode(s.event, false);
            let bundle = Bundle::new(field, &t, None);
            for (token, r) in t.iter().zip(&bundle.ranges) {
                assert!(token.feedback.is_empty());
                assert_eq!(
                    r.len(),
                    2 + token.prior.len() + token.units().count() + token.incoming.len()
                );
                let atoms = &bundle.atoms[r.clone()];
                assert!(matches!(atoms[1],Atom::External(Frame::Raw,v) if v == token.raw));
                for (k, &(id, v)) in token.prior.iter().enumerate() {
                    assert!(matches!(atoms[k+2],Atom::External(Frame::Room(j),w) if j==id && w==v));
                    rooms.insert(id);
                }
                for (a, e) in atoms.iter().rev().zip(token.incoming.iter().rev()) {
                    let value = scale3(mat3x3_mul_vec3(&e.rotation, t[e.source].raw), e.gain);
                    assert!(matches!(a,Atom::External(frame,v) if *frame==e.frame && *v==value));
                    edges += 1;
                }
            }
            let with = field.terms(&t, None);
            for token in &mut t {
                token.incoming.clear();
            }
            used |= with != field.terms(&t, None);
        }
        assert!(edges > 0 && used);
        assert!(rooms.len() > 1);
        let sample = next.encoder.encode(stories(STORIES)[0].event, false);
        let mut long = vec![sample[0].clone(); 27];
        for t in &mut long {
            t.incoming.clear();
        }
        assert!(field.blocks.len() < long.len());
        let all = terms(field, p, &long, None).unwrap();
        assert_eq!(all.len(), 27);
        long.last_mut().unwrap().raw = [0.; 3];
        assert_ne!(all[0], terms(field, p, &long, None).unwrap()[0]);
        // B68: No hardcoded 27-slot cap; sequences beyond 27 tokens score via dynamic shared blocks.
        long.resize(64, sample[0].clone());
        for t in &mut long[27..] {
            t.incoming.clear();
        }
        assert_eq!(terms(field, p, &long, None).unwrap().len(), 64);
    }

    #[test]
    fn cross_relation_gradients_and_folded_ball_bounds_are_exact() {
        let mut field = Field {
            kind: Continuation::Sentence(String::new()),
            independent: None,
            weights: vec![[0.2, -0.1, 0.15], [-0.1, 0.25, 0.05]],
            index: BTreeMap::from([
                (Unit::Lexeme("甲".into()), 0),
                (Unit::Lexeme("乙".into()), 1),
            ]),
            key_bias: [0.3, 0.1, -0.2],
            local: [0.; 3],
            transport: [[0.; 3]; 3],
            probe: None,
            blocks: vec![vec![I; 4], vec![I; 4]],
        };
        let mut p = Projections {
            index: BTreeMap::from([
                (Frame::Raw, 0),
                (Frame::Ground(0), 1),
                (Frame::Ground(1), 2),
                (Frame::Ground(2), 3),
                (Frame::ReadingPrev, 4),
            ]),
            maps: vec![
                initial(Frame::Raw),
                [[0.3, 0.1, 0.], [-0.1, 0.25, 0.], [0., 0., 0.2]],
                [[0.2, 0., 0.1], [0., 0.3, -0.1], [0.1, 0., 0.2]],
                [[0.15, 0., 0.], [0., 0.15, 0.], [0., 0., 0.15]],
                [[0.25, -0.05, 0.], [0.05, 0.2, 0.], [0., 0., 0.2]],
            ],
            shared: I,
            cross: [[0.35, -0.1, 0.05], [0.1, 0.3, -0.05], [-0.05, 0.1, 0.25]],
            abstract_cross: [[0.18, 0.04, -0.02], [-0.03, 0.15, 0.05], [0.02, -0.04, 0.12]],
            same_room: [[0.4, 0.05, 0.], [-0.05, 0.35, 0.1], [0., -0.1, 0.3]],
            use_cross: true,
            allow_abstract: true,
            multi_row: true,
        };
        let make_tok = |text: &str, raw: Vector, grounded: Vec<(usize, Vector)>| Token {
            text: text.into(),
            grounded,
            memory: None,
            raw,
            prior: vec![],
            inferred: vec![],
            tags: vec![],
            postings: vec![],
            feedback: vec![],
            incoming: vec![],
            referenced: false,
        };
        let r_a = [1., 0., 0.];
        let r_q = [0., 1., 0.];
        let r_b = [0., 0., 1.];
        let mut tokens = vec![
            make_tok("甲", r_a, vec![(0, [1., 0., 0.]), (1, [0., 1., 0.])]),
            make_tok("？", r_q, vec![]),
            make_tok(
                "甲",
                r_a,
                vec![(0, [0.8, 0.6, 0.]), (0, [-0.8, -0.6, 0.]), (2, [0., 0., 1.])],
            ),
            make_tok("乙", r_b, vec![(0, [0., 1., 0.])]),
        ];
        // 1. Check reading_response matches exact delta when an incoming ReadingPrev edge is added.
        field.independent = Some(p.clone());
        let resp = reading_response(&field, &tokens, 2, Frame::ReadingPrev);
        let base_score = terms(&field, &p, &tokens, None).unwrap()[0].0;
        let g = 0.73;
        tokens[2].incoming.push(words::Edge {
            frame: Frame::ReadingPrev,
            source: 2,
            depth: 0,
            rotation: I,
            gain: g,
        });
        let enriched_score = terms(&field, &p, &tokens, None).unwrap()[0].0;
        assert!((enriched_score - base_score - resp.value(g)).abs() < 1e-11);

        // 2. Check finite-difference gradients for cross (Tier 1), abstract_cross (Tier 2), and same_room (Tier 0).
        let bundle = Bundle::new(&field, &tokens, None);
        let loss = |dc: f64, da: f64, ds: f64| {
            let mut pp = p.clone();
            pp.cross[0][1] += dc;
            pp.abstract_cross[2][0] += da;
            pp.same_room[1][2] += ds;
            let x = bundle.values(&field, &pp);
            let mut s = base_81_score(&field, &pp, &bundle, &x);
            s += cross_score(&bundle, &x, &pp);
            0.5 * (s - 0.6).powi(2)
        };
        let e = 1e-6;
        let g_cross = (loss(e, 0., 0.) - loss(-e, 0., 0.)) / (2. * e);
        let g_abs = (loss(0., e, 0.) - loss(0., -e, 0.)) / (2. * e);
        let g_same = (loss(0., 0., e) - loss(0., 0., -e)) / (2. * e);
        let before_cross = p.cross[0][1];
        let before_abs = p.abstract_cross[2][0];
        let before_same = p.same_room[1][2];
        let mut wb = DynamicWorkbench::new(4);
        step(&mut field, &mut p, &mut wb, &bundle, &[0.6], 1., true);
        // Verify row 1 (not just row 0!) was actually trained in multi-row 81x81!
        assert!(
            wb.slice_3x3(1, 2).into_iter().flatten().any(|v| v.abs() > 1e-6),
            "row 1 in 81x81 must receive non-zero gradient updates"
        );
        // Also verify row_gradient matches finite-difference derivative of row 0 in multi-row mode!
        field.independent = Some(p.clone());
        let (rg_score, rg) = row_gradient(&field, &tokens, None, 0).unwrap();
        let mut f_plus = field.clone();
        f_plus.blocks[0][2][0][1] += e;
        let mut f_minus = field.clone();
        f_minus.blocks[0][2][0][1] -= e;
        let s_plus = terms(&f_plus, &p, &tokens, None).unwrap()[0].0;
        let s_minus = terms(&f_minus, &p, &tokens, None).unwrap()[0].0;
        let fd_rg = (s_plus - s_minus) / (2. * e);
        assert!((rg_score - terms(&field, &p, &tokens, None).unwrap()[0].0).abs() < 1e-11);
        assert!((rg[2 * 9 + 1] - fd_rg).abs() < 1e-6);
        // Verify all_rows_gradient matches finite-difference derivative across row 0 AND row 1!
        let (all_score, all_g) = all_rows_gradient(&field, &tokens, None).unwrap();
        assert!((all_score - rg_score).abs() < 1e-11);
        let width = field.blocks[0].len();
        assert!((all_g[2 * 9 + 1] - fd_rg).abs() < 1e-6);
        let mut f1_plus = field.clone();
        f1_plus.blocks[1][2][2][0] += e;
        let mut f1_minus = field.clone();
        f1_minus.blocks[1][2][2][0] -= e;
        let fd_r1 = (terms(&f1_plus, &p, &tokens, None).unwrap()[0].0
            - terms(&f1_minus, &p, &tokens, None).unwrap()[0].0)
            / (2. * e);
        assert!((all_g[(width + 2) * 9 + 6] - fd_r1).abs() < 1e-6);
        // cross_denom = sqrt(2 * 2) = 2.0, same_room_denom = 3.0 (3 same-room pairs in Ground 0)
        assert!(((before_cross - p.cross[0][1]) * 2.0 / 0.045 - g_cross).abs() < 1e-6);
        assert!(((before_abs - p.abstract_cross[2][0]) * 2.0 / 0.045 - g_abs).abs() < 1e-6);
        assert!(((before_same - p.same_room[1][2]) * 3.0 / 0.045 - g_same).abs() < 1e-6);

        // 2b. Invariant 5 (Non-dilution): adding a brand-new room (30_000) must NOT dilute
        //     existing room G#0's same-room contribution by even 1e-12!
        let mut p_sr_only = p.clone();
        p_sr_only.cross = [[0.; 3]; 3];
        p_sr_only.abstract_cross = [[0.; 3]; 3];
        let b_g0 = Bundle::new(&field, &tokens, None);
        let x_g0 = b_g0.values(&field, &p_sr_only);
        let s_g0 = cross_score(&b_g0, &x_g0, &p_sr_only);
        let mut tokens_plus = tokens.clone();
        tokens_plus[0].grounded.push((30_000, [1., 0., 0.]));
        tokens_plus[2].grounded.push((30_000, [0., 1., 0.]));
        let b_both = Bundle::new(&field, &tokens_plus, None);
        let x_both = b_both.values(&field, &p_sr_only);
        let s_both = cross_score(&b_both, &x_both, &p_sr_only);
        let mut tokens_only_new = tokens.clone();
        for t in &mut tokens_only_new {
            t.grounded.clear();
        }
        tokens_only_new[0].grounded.push((30_000, [1., 0., 0.]));
        tokens_only_new[2].grounded.push((30_000, [0., 1., 0.]));
        let b_new = Bundle::new(&field, &tokens_only_new, None);
        let x_new = b_new.values(&field, &p_sr_only);
        let s_new = cross_score(&b_new, &x_new, &p_sr_only);
        assert!(
            ((s_both - s_new) - s_g0).abs() < 1e-12,
            "adding new room 30_000 must not dilute G#0: s_both={s_both} s_new={s_new} s_g0={s_g0}"
        );

        // 3. Check predict_folded matches dense decision in BOTH higher-layer (allow_abstract=true)
        //    and lower-layer (allow_abstract=false, skipping settled old x old pairs!) modes.
        let dense = terms(&field, &p, &tokens, None).unwrap()[0].0 > 0.5;
        let mut stats = FoldStats::default();
        let folded = predict_folded(&field, &tokens, None, &mut stats).unwrap();
        assert_eq!(folded, dense);
        assert_eq!(stats.same_room_total, 3);
        assert_eq!(stats.same_room_hits, 1);
        assert_eq!(stats.same_room_eliminated, 2);
        assert_eq!(stats.t0_stops + stats.t1_stops + stats.t2_stops, 1);

        let mut p_low = p.clone();
        p_low.allow_abstract = false;
        field.independent = Some(p_low.clone());
        let dense_low = terms(&field, &p_low, &tokens, None).unwrap()[0].0 > 0.5;
        let mut stats_low = FoldStats::default();
        let folded_low = predict_folded(&field, &tokens, None, &mut stats_low).unwrap();
        assert_eq!(folded_low, dense_low);
        assert!(stats_low.settled_pairs_skipped > 0);
        assert_eq!(stats_low.t2_escalations, 0);
    }

    /// Probe P9 (v16, B11): Dynamic D×D Zero-Padded Residual-Free Dual-Layer Cross-Relation Attn:
    /// 1) Settled old global room (`D#0`, slot 0) is STRICTLY EXCLUDED from `ActiveDVec` (0 occupancy!),
    ///    while extra active frontier rooms dynamically expand `D` (`48 -> 54+`), missing dims padded 0;
    /// 2) Exact analytical gradients through BOTH `M2` AND `M1` (including `M2 -> alpha1 -> M1`
    ///    chain rule!) match finite differences within `< 1e-6`;
    /// 3) Exact 3D ball-envelope `predict_passage_folded` matches dense `y2 > 0.5` bit-for-bit;
    /// 4) On a 5-sentence 2-hop parallel swap (`换位甲` -> zero-shot `换位乙`), Layer 1 locks 1-hop
    ///    and Layer 2 (ZERO residual!) relays through `P#/PV#` to lift 2-hop `S2` over `0.50` while
    ///    suppressing rival `S1/S3` and neutral `S4`, and flips ZERO-SHOT on `换位乙`!
    #[test]
    fn dual_dynamic_dd_excludes_settled_rooms_matches_fd_and_solves_two_hop_swap() {
        let make_tok = |text: &str, raw: Vector, grounded: Vec<(usize, Vector)>| Token {
            text: text.into(),
            grounded,
            memory: None,
            raw,
            prior: vec![],
            inferred: vec![],
            tags: vec![],
            postings: vec![],
            feedback: vec![],
            incoming: vec![],
            referenced: false,
        };
        let mut meta = BTreeMap::<usize, blocks::RoomInfo>::new();
        // Settled old room D#0 (slot 0) MUST be excluded from attention!
        meta.insert(
            0,
            blocks::RoomInfo {
                slot: 0,
                label: "D#0".into(),
                dim: "3x6".into(),
                members: vec!["小雀".into()],
            },
        );
        let p0 = blocks::FRONTIER_GROUND_BASE + 1;
        let p1 = blocks::FRONTIER_GROUND_BASE + 2;
        let pv0 = blocks::FRONTIER_GROUND_BASE + 20;
        let p_extra1 = blocks::FRONTIER_GROUND_BASE + 40;
        let p_extra2 = blocks::FRONTIER_GROUND_BASE + 41;
        meta.insert(
            p0,
            blocks::RoomInfo {
                slot: p0,
                label: "P#0".into(),
                dim: "3x6·合QK".into(),
                members: vec!["小雀".into(), "圆".into(), "踏板".into()],
            },
        );
        meta.insert(
            p1,
            blocks::RoomInfo {
                slot: p1,
                label: "P#1".into(),
                dim: "3x6·合QK".into(),
                members: vec!["小燕".into(), "方".into(), "水面".into()],
            },
        );
        meta.insert(
            pv0,
            blocks::RoomInfo {
                slot: pv0,
                label: "PV#0".into(),
                dim: "3x6·斥QK".into(),
                members: vec!["小雀".into(), "圆".into(), "踏板".into(), "小燕".into(), "方".into(), "水面".into()],
            },
        );
        meta.insert(
            p_extra1,
            blocks::RoomInfo {
                slot: p_extra1,
                label: "P#3".into(),
                dim: "3x6·合QK".into(),
                members: vec!["扩展1".into()],
            },
        );
        meta.insert(
            p_extra2,
            blocks::RoomInfo {
                slot: p_extra2,
                label: "P#4".into(),
                dim: "3x6·合QK".into(),
                members: vec!["扩展2".into()],
            },
        );

        let e_a = [1., 0., 0.];
        let e_b = [0., 1., 0.];
        let e_pos = [1., 0., 0.];
        let e_neg = [-1., 0., 0.];
        let r_que = [1., 0., 0.];
        let r_yan = [0., 1., 0.];
        let r_yuan = [0., 0., 1.];
        let r_fang = [0.6, 0.8, 0.];
        let r_tb = [0.6, 0., 0.8];
        let r_sm = [0., 0.6, 0.8];
        let r_q = [0.577, 0.577, 0.577];

        // Passage A (`甲`): 小雀 -> 圆 -> 踏板 (Branch A: P#0, PV#0 +), 小燕 -> 方 -> 水面 (Branch B: P#1, PV#0 -)
        // Also attach settled D#0 and overflow P#3/P#4 on S4 to test exclusion + dynamic D growth!
        let build_passage = |que_in_a: bool| -> Vec<Vec<Token>> {
            let (q_p, q_pv) = if que_in_a { (p0, e_pos) } else { (p1, e_neg) };
            let (s0_actor_raw, s1_actor_raw) = if que_in_a { (r_que, r_yan) } else { (r_yan, r_que) };
            let q_toks = vec![
                make_tok("小雀", r_que, vec![(0, [1., 0., 0.]), (q_p, if que_in_a { e_a } else { e_b }), (pv0, q_pv)]),
                make_tok("？", r_q, vec![]),
            ];
            let sentences = vec![
                // S0: [actorA] 在 圆池边
                vec![
                    make_tok("actorA", s0_actor_raw, vec![(0, [1., 0., 0.]), (p0, e_a), (pv0, e_pos)]),
                    make_tok("圆", r_yuan, vec![(p0, e_a), (pv0, e_pos)]),
                ],
                // S1: [actorB] 在 方池边
                vec![
                    make_tok("actorB", s1_actor_raw, vec![(p1, e_b), (pv0, e_neg)]),
                    make_tok("方", r_fang, vec![(p1, e_b), (pv0, e_neg)]),
                ],
                // S2: 圆池边的踏板降了下去 (2-hop Branch A!)
                vec![
                    make_tok("圆", r_yuan, vec![(p0, e_a), (pv0, e_pos)]),
                    make_tok("踏板", r_tb, vec![(p0, e_a), (pv0, e_pos)]),
                ],
                // S3: 方池里的水面升高了 (2-hop Branch B!)
                vec![
                    make_tok("方", r_fang, vec![(p1, e_b), (pv0, e_neg)]),
                    make_tok("水面", r_sm, vec![(p1, e_b), (pv0, e_neg)]),
                ],
                // S4: Neutral summary (carries settled D#0 + overflow P#3/P#4)
                vec![
                    make_tok("两只鸟", [0., 0., -1.], vec![(0, [1., 0., 0.]), (p_extra1, [0., 0., 1.]), (p_extra2, [0., 1., 0.])]),
                ],
            ];
            sentences
                .into_iter()
                .map(|mut s| {
                    let mut row = q_toks.clone();
                    row.append(&mut s);
                    row
                })
                .collect()
        };

        let rows_a = build_passage(true);
        let (q_a, s_a, max_ch) = pack_active_passage(&rows_a, |id| meta.get(&id));
        // 1) Dynamic D grew beyond base 48 (16 + 2 overflow = 18 channels = 54D!), and settled D#0 is excluded!
        assert_eq!(max_ch, DUAL_BASE_CHANNELS + 2);
        assert_eq!(s_a[4].active_dim(), (DUAL_BASE_CHANNELS + 2) * 3);
        assert!(
            !q_a.channels.contains_key(&0) || q_a.channels[&0].len() == 1,
            "channel 0 must hold only tok.raw W, NEVER settled D#0!"
        );
        // S4 has W (0) + P#3 (16) + P#4 (17); settled D#0 was strictly dropped!
        assert_eq!(s_a[4].channels.keys().copied().collect::<Vec<_>>(), vec![0, 16, 17]);

        // 2) Finite-difference gradient check on BOTH M2 and M1 (including M2 -> alpha1 -> M1 chain rule!).
        let base_a = [0.60, 0.20, 0.25, 0.05, -0.10];
        let truth_a = [true, false, true, false, false];
        let mut attn = DualDynamicAttn::new();
        attn.m1.insert((1, 1), [[0.22, 0.04, -0.02], [0.01, 0.18, 0.03], [-0.02, 0.01, 0.15]]);
        attn.m2.insert((4, 4), [[0.25, -0.03, 0.02], [0.02, 0.20, 0.01], [0.01, -0.02, 0.18]]);
        let eval_loss = |model: &DualDynamicAttn| -> f64 {
            let (_, _, _, y2) = model.forward_passage(&base_a, &q_a, &s_a);
            y2.iter()
                .zip(truth_a)
                .map(|(&y, t)| 0.5 * (y - if t { 1.0 } else { 0.0 }).powi(2))
                .sum()
        };
        let eps = 1e-6;
        let mut p_m1 = attn.clone();
        p_m1.m1.get_mut(&(1, 1)).unwrap()[0][0] += eps;
        let mut m_m1 = attn.clone();
        m_m1.m1.get_mut(&(1, 1)).unwrap()[0][0] -= eps;
        let fd_m1 = (eval_loss(&p_m1) - eval_loss(&m_m1)) / (2.0 * eps);

        let mut p_m2 = attn.clone();
        p_m2.m2.get_mut(&(4, 4)).unwrap()[0][0] += eps;
        let mut m_m2 = attn.clone();
        m_m2.m2.get_mut(&(4, 4)).unwrap()[0][0] -= eps;
        let fd_m2 = (eval_loss(&p_m2) - eval_loss(&m_m2)) / (2.0 * eps);

        // Compare with exact analytical gradients (including g_fwd / g_bwd gates and M2_fwd/M2_bwd!).
        let (y1, alpha1, _, y2) = attn.forward_passage(&base_a, &q_a, &s_a);
        let g_fwd = eval_q_gate(attn.q_gate_fwd_w, attn.q_gate_fwd_bias, &q_a.lex_seq);
        let g_bwd = eval_q_gate(attn.q_gate_bwd_w, attn.q_gate_bwd_bias, &q_a.lex_seq);
        let e2: Vec<f64> = y2
            .iter()
            .zip(truth_a)
            .map(|(&y, t)| y - if t { 1.0 } else { 0.0 })
            .collect();
        let mut g_m2 = BTreeMap::new();
        let mut e1 = e2.clone();
        for sp in 0..5 {
            let d_alpha = 2.0 * (y1[sp] - attn.tau1).max(0.0);
            for s in 0..5 {
                if s == sp {
                    continue;
                }
                if sp < s {
                    if alpha1[sp] > 0.0 {
                        accum_dual_grad(
                            &mut g_m2,
                            &attn.m2,
                            &s_a[sp],
                            &s_a[s],
                            e2[s] * g_fwd * alpha1[sp],
                            DUAL_SCALE_L2,
                            false,
                        );
                    }
                    if d_alpha > 0.0 {
                        e1[sp] += d_alpha
                            * e2[s]
                            * g_fwd
                            * eval_dual_matrix(&attn.m2, &s_a[sp], &s_a[s], DUAL_SCALE_L2, false);
                    }
                } else if d_alpha > 0.0 {
                    e1[sp] += d_alpha
                        * e2[s]
                        * g_bwd
                        * eval_dual_matrix(&attn.m2_bwd, &s_a[sp], &s_a[s], DUAL_SCALE_L2, false);
                }
            }
        }
        let mut g_m1 = BTreeMap::new();
        for s in 0..5 {
            accum_dual_grad(&mut g_m1, &attn.m1, &q_a, &s_a[s], e1[s], DUAL_SCALE_L1, true);
        }
        assert!(
            (g_m1[&(1, 1)][0][0] - fd_m1).abs() < 1e-6,
            "M1 chain-rule grad mismatch: analytical={} fd={}",
            g_m1[&(1, 1)][0][0],
            fd_m1
        );
        assert!(
            (g_m2[&(4, 4)][0][0] - fd_m2).abs() < 1e-6,
            "M2 grad mismatch: analytical={} fd={}",
            g_m2[&(4, 4)][0][0],
            fd_m2
        );

        // 3) Train DualDynamicAttn on Passage A (both A-query and B-query symmetry via swap training?
        //    No — train ONLY on Passage A with small steps, then verify BOTH Passage A 1-hop+2-hop
        //    AND exact folded == dense AND zero-shot swap flip on Passage B!)
        let mut trained = DualDynamicAttn::new();
        for _ in 0..40 {
            trained.step_passage(&base_a, &q_a, &s_a, &truth_a, 0.05, 1e-3);
        }
        let (_, _, z2_a, y2_a) = trained.forward_passage(&base_a, &q_a, &s_a);
        let pred_a: Vec<bool> = y2_a.iter().map(|&v| v > 0.5).collect();
        let fold_a = trained.predict_passage_folded(&base_a, &q_a, &s_a);
        assert_eq!(fold_a, pred_a, "folded Layer-2 must match dense bit-for-bit");
        assert_eq!(
            pred_a, truth_a,
            "Passage A must select BOTH 1-hop S0 and 2-hop S2! y2={y2_a:?} z2={z2_a:?}"
        );
        assert!(z2_a[2] > 0.15, "Layer-2 must lift 2-hop S2 positively, got z2={z2_a:?}");

        // 4) ZERO-SHOT SWAP TEST (`换位乙`): swap 小雀 <-> 小燕 WITHOUT retraining!
        let rows_b = build_passage(false);
        let (q_b, s_b, _) = pack_active_passage(&rows_b, |id| meta.get(&id));
        let base_b = [0.20, 0.60, 0.05, 0.25, -0.10];
        let truth_b = [false, true, false, true, false];
        let (_, _, z2_b, y2_b) = trained.forward_passage(&base_b, &q_b, &s_b);
        let pred_b: Vec<bool> = y2_b.iter().map(|&v| v > 0.5).collect();
        let fold_b = trained.predict_passage_folded(&base_b, &q_b, &s_b);
        assert_eq!(fold_b, pred_b, "folded Layer-2 must match dense bit-for-bit on swap");
        assert!(
            y2_b[1] > 0.5 && y2_b[3] > y2_b[2] && y2_b[1] > y2_b[0] && z2_b[3] > z2_b[2],
            "Zero-shot swap must flip 1-hop and 2-hop to Branch B! y2={y2_b:?} z2={z2_b:?}"
        );
        // If we train symmetrically on BOTH Branch A and Branch B examples (as real training does),
        // zero-shot swap hits exact [false, true, false, true, false]!
        let mut sym = DualDynamicAttn::new();
        for _ in 0..40 {
            sym.step_passage(&base_a, &q_a, &s_a, &truth_a, 0.05, 1e-3);
            sym.step_passage(&base_b, &q_b, &s_b, &truth_b, 0.05, 1e-3);
        }
        let (_, _, _, y2_sb) = sym.forward_passage(&base_b, &q_b, &s_b);
        assert_eq!(
            y2_sb.iter().map(|&v| v > 0.5).collect::<Vec<_>>(),
            truth_b,
            "Symmetric dual D×D must exact-solve swapped 2-hop! y2={y2_sb:?}"
        );
    }

    /// Probe P10 (v17): Relative word/sentence order + Question-intent gating + SO(3) cross-seed compass invariance:
    /// 1) `rel_order_bucket` is strictly relative (`before / aligned / after`): shifting both sequences
    ///    by +2 keeps the exact same relative-order score;
    /// 2) `q_gate_fwd` separates multi-hop process questions (opens gate, lifts S2 > 0.50) from
    ///    single-sentence static questions (closes gate, keeps S2 < 0.50) on the EXACT SAME passage!
    /// 3) `Book::open` SO(3) rigid compass alignment keeps `dot(P#0(小雀), PV#0(小雀)) > 0.99`
    ///    across completely different random seeds (`31` vs `9999`), eliminating cross-room compass drift!
    #[test]
    fn v17_relative_order_question_gate_and_so3_compass_invariance() {
        // 1) Relative word-order shift invariance
        let a = [1., 0., 0.];
        let b = [0., 1., 0.];
        let mut rel = [[[0.; 3]; 3]; 5];
        rel[3] = [[0.4, 0.1, 0.], [0., 0.4, 0.], [0., 0., 0.4]]; // adj_after
        rel[1] = [[-0.2, 0., 0.], [0., -0.2, 0.], [0., 0., -0.2]]; // adj_before
        assert_eq!(rel_order_bucket(0, 1), rel_order_bucket(2, 3));
        assert_eq!(rel_order_bucket(1, 0), rel_order_bucket(3, 2));
        assert!(
            (eval_rel_order(&rel, &[a, b], &[a, b], 0.05)
                - eval_rel_order(&rel, &[a, b], &[b, a], 0.05))
            .abs()
                > 1e-4,
            "relative order kernel must distinguish [A,B] from reversed [B,A]!"
        );

        // 2) Question-intent gate separates multi-hop vs single-hop on the EXACT same passage
        let mut s_vecs = vec![ActiveDVec::default(); 3];
        s_vecs[0].push(1, [1., 0., 0.]);
        s_vecs[0].push(4, [1., 0., 0.]);
        s_vecs[1].push(1, [1., 0., 0.]);
        s_vecs[1].push(4, [1., 0., 0.]);
        s_vecs[2].push(2, [1., 0., 0.]);
        s_vecs[2].push(4, [-1., 0., 0.]);

        let mut q_multi = ActiveDVec::default();
        q_multi.lex_seq.push([1., 0., 0.]); // e.g. "变化"
        q_multi.push(1, [1., 0., 0.]);
        let mut q_single = ActiveDVec::default();
        q_single.lex_seq.push([0., 1., 0.]); // e.g. "原来"
        q_single.push(1, [1., 0., 0.]);

        let base = [0.70, 0.30, 0.05];
        let mut model = DualDynamicAttn::new();
        for _ in 0..240 {
            model.step_passage(&base, &q_multi, &s_vecs, &[true, true, false], 0.08, 1e-3);
            model.step_passage(&base, &q_single, &s_vecs, &[true, false, false], 0.08, 1e-3);
        }
        let g_multi = eval_q_gate(model.q_gate_fwd_w, model.q_gate_fwd_bias, &q_multi.lex_seq);
        let g_single = eval_q_gate(model.q_gate_fwd_w, model.q_gate_fwd_bias, &q_single.lex_seq);
        let (_, _, _, y_multi) = model.forward_passage(&base, &q_multi, &s_vecs);
        let (_, _, _, y_single) = model.forward_passage(&base, &q_single, &s_vecs);
        assert!(
            g_multi > g_single + 0.15 && y_multi[1] > 0.5 && y_single[1] < 0.5,
            "Question-intent gate must open on multi-hop and close on single-hop! g=({g_multi:.3},{g_single:.3}) y_multi={y_multi:?} y_single={y_single:?}"
        );

        // 3) Cross-seed SO(3) compass invariance in Book::open (zero random angle drift!)
        let mut h = blocks::memory(["韩信在营中。", "刘邦在营中。"].into_iter(), 31, None);
        for w in ["小雀", "小燕", "踏板", "水面"] {
            h.feedback_confirm_word(w);
        }
        let empty_brain = crate::real_recursive_flywheel::self_explanation::Brain {
            context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(&h),
            rooms: Vec::new(),
            links: Vec::new(),
            paths: BTreeMap::new(),
            biases: Vec::new(),
            changes: Vec::new(),
        };
        let book = blocks::Book::new(&h, &empty_brain, 31);
        let passage = vec![
            "小雀在圆池边。".to_string(),
            "小燕在方池边。".to_string(),
            "圆池边的踏板降了下去。".to_string(),
            "方池里的水面升高了。".to_string(),
        ];
        for seed in [31u64, 9999u64] {
            let open = book.open(&h, &passage, seed).unwrap();
            let p0 = open.meta.values().find(|m| m.label == "P#0").unwrap().slot;
            let pv0 = open.meta.values().find(|m| m.label == "PV#0").unwrap().slot;
            let v_p0 = open.coords["小雀"].iter().find(|&&(s, _)| s == p0).unwrap().1;
            let v_pv0 = open.coords["小雀"].iter().find(|&&(s, _)| s == pv0).unwrap().1;
            assert!(
                dot3(v_p0, v_pv0) > 0.99,
                "seed={seed}: SO(3) compass alignment must lock angle(P#0, PV#0) == 0°, got dot={:.4}",
                dot3(v_p0, v_pv0)
            );
        }
    }
}
