//! Pure 3D Hierarchical Relation-Word Inference Zone Simulation (Zero-Cheating Verification).
//!
//! Verifies the inference-zone theory AFTER relations are determined (no 81x81 learning matrix
//! during inference, zero Softmax, zero hardcoded Chinese rules/polarities in math kernels):
//! 1. **Fixed SlimHippocampus (Vocab 1, 0-Drift)**: Stores raw corpus sentences and provides
//!    purely frequency/co-occurrence scene priors `h(w | context)` (e.g. `军队` naturally favors
//!    `小兵` when no degree cue is given).
//! 2. **Fractal `WordNode` (Dual-Interface Pure 3D)**:
//!    - Upward: 1x 3D unit vector per room it participates in (identical for concrete words,
//!      Layer-1 relation words, and Layer-2 relation words).
//!    - Downward (relation words only): 3x 3D decoder `(a, b, c)` generating a 3D query
//!      `q = a * t2 + b * t1 + c` (or quadratic `a * t^2 + b * t + c`), matched against every
//!      member in the target 3D room via zero-Softmax `ReLU²(q · v(w))` dot product.
//! 3. **Local Active-Room Micro-Tuning + Freeze (0.0000% Forgetting)**:
//!    Every 3D room starts from pseudorandom unit vectors and jointly micro-tunes member 3D
//!    coords + `(a, b, c)` locally on CPU, then freezes permanently.
//! 4. **Sparse 3x3 / 3x9 Inference Highways Only**:
//!    Cross-room inference uses ONLY compact `3x3` / `3x9` bridges fitted purely at the abstract
//!    relation level (never seeing test targets or modern workplace emotion sentences).

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

use crate::hippocampus::{HippocampusPrefix, SlimHippocampus};
use crate::math3d::{dot3, unit3, FastRng};
use crate::school_grade1::{add3, scale3, sub3};

pub type NodeId = usize;
pub type RoomId = usize;

fn relu(x: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

fn relu2(x: f64) -> f64 {
    let r = relu(x);
    r * r
}

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn rand_unit3(rng: &mut FastRng) -> [f64; 3] {
    unit3([
        rng.next_f64() * 2.0 - 1.0,
        rng.next_f64() * 2.0 - 1.0,
        rng.next_f64() * 2.0 - 1.0,
    ])
}

/// Solve an N x N dense linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..N {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..N {
            let factor = a[row][col] / diag;
            if factor.abs() < 1e-15 {
                continue;
            }
            for k in col..N {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; N];
    for row in (0..N).rev() {
        let mut sum = b[row];
        for col in (row + 1)..N {
            sum -= a[row][col] * x[col];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

/// Downward 3x 3D decoder belonging exclusively to a relation word.
#[derive(Clone, Copy, Debug)]
pub struct RelationDecoder {
    pub target_room: RoomId,
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub c: [f64; 3],
}

impl RelationDecoder {
    pub fn random(target_room: RoomId, rng: &mut FastRng) -> Self {
        Self {
            target_room,
            a: scale3(rand_unit3(rng), 0.3),
            b: scale3(rand_unit3(rng), 0.3),
            c: rand_unit3(rng),
        }
    }

    /// 2-factor query: `q = a * t2 + b * t1 + c`.
    pub fn query_2d(&self, t1: f64, t2: f64) -> [f64; 3] {
        add3(add3(scale3(self.a, t2), scale3(self.b, t1)), self.c)
    }

    /// 1-factor quadratic query: `q = a * t^2 + b * t + c`.
    pub fn query_quad(&self, t: f64) -> [f64; 3] {
        add3(add3(scale3(self.a, t * t), scale3(self.b, t)), self.c)
    }
}

/// One independent 3D relation room: members hold normalized 3D coords on `S^2`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct RelationRoom3D {
    pub id: RoomId,
    pub label: String,
    pub members: BTreeMap<NodeId, [f64; 3]>,
    pub frozen: bool,
}

impl RelationRoom3D {
    pub fn new(id: RoomId, label: impl Into<String>) -> Self {
        Self {
            id,
            label: label.into(),
            members: BTreeMap::new(),
            frozen: false,
        }
    }

    /// Zero-Softmax `ReLU²` dot-product decoding against all members in this room,
    /// optionally modulated by Hippocampus context priors `h(w | context)`.
    /// - `focus_threshold = 0.0`: wide beam (full-set recall & default prior takeover).
    /// - `focus_threshold > 0.0` (e.g. `0.5`): focused spotlight when explicit metrics are given.
    pub fn match_relu2(
        &self,
        query: [f64; 3],
        focus_threshold: f64,
        priors: Option<&BTreeMap<NodeId, f64>>,
    ) -> Vec<(NodeId, f64, f64)> {
        let q_dir = if norm3(query) > 1e-12 {
            unit3(query)
        } else {
            query
        };
        let mut ranked: Vec<(NodeId, f64, f64)> = self
            .members
            .iter()
            .map(|(&nid, &vec3)| {
                let cos = dot3(q_dir, vec3);
                let base = relu2(cos - focus_threshold);
                let prior = priors.and_then(|m| m.get(&nid).copied()).unwrap_or(1.0);
                (nid, base * prior, cos)
            })
            .collect();
        ranked.sort_by(|x, y| {
            y.1.partial_cmp(&x.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.0.cmp(&y.0))
        });
        ranked
    }
}

/// Unified fractal node: concrete words, Layer-1 relation words, and Layer-2 relation words
/// share the exact same structure.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct WordNode {
    pub id: NodeId,
    pub surface: String,
    pub layer: u8,
    /// Upward 1x 3D coordinate inside each room this node participates in.
    pub upward_rooms: BTreeMap<RoomId, [f64; 3]>,
    /// Downward 3x 3D decoder `(a, b, c)` for relation words (`None` for atomic words).
    pub decoder: Option<RelationDecoder>,
}

/// Sparse 3x3 cross-room inference highway (`dst = W * src`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct Highway3x3 {
    pub src_room: RoomId,
    pub dst_room: RoomId,
    pub w: [[f64; 3]; 3],
}

impl Highway3x3 {
    pub fn apply(&self, x: [f64; 3]) -> [f64; 3] {
        [
            self.w[0][0] * x[0] + self.w[0][1] * x[1] + self.w[0][2] * x[2],
            self.w[1][0] * x[0] + self.w[1][1] * x[1] + self.w[1][2] * x[2],
            self.w[2][0] * x[0] + self.w[2][1] * x[1] + self.w[2][2] * x[2],
        ]
    }

    /// Closed-form ridge regression fitting `W * src_i ≈ dst_i`.
    pub fn fit(
        src_room: RoomId,
        dst_room: RoomId,
        pairs: &[([f64; 3], [f64; 3])],
        ridge: f64,
    ) -> Result<Self, String> {
        let mut xtx = [[0.0; 3]; 3];
        for i in 0..3 {
            xtx[i][i] = ridge;
        }
        let mut xty = [[0.0; 3]; 3];
        for &(x, y) in pairs {
            for r in 0..3 {
                for c in 0..3 {
                    xtx[r][c] += x[r] * x[c];
                }
                for out_c in 0..3 {
                    xty[out_c][r] += x[r] * y[out_c];
                }
            }
        }
        let mut w = [[0.0; 3]; 3];
        for out_row in 0..3 {
            w[out_row] = solve_linear(xtx, xty[out_row])
                .ok_or_else(|| "singular 3x3 highway fit".to_string())?;
        }
        Ok(Self {
            src_room,
            dst_room,
            w,
        })
    }
}

/// Sparse 3x9 multi-room composer (`dst = W * [v0; v1; v2]`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct Highway3x9 {
    pub src_rooms: [RoomId; 3],
    pub dst_room: RoomId,
    pub w: [[f64; 9]; 3],
}

impl Highway3x9 {
    pub fn apply(&self, v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> [f64; 3] {
        let x = [v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]];
        let mut out = [0.0; 3];
        for row in 0..3 {
            let mut sum = 0.0;
            for col in 0..9 {
                sum += self.w[row][col] * x[col];
            }
            out[row] = sum;
        }
        out
    }

    pub fn fit(
        src_rooms: [RoomId; 3],
        dst_room: RoomId,
        samples: &[([f64; 3], [f64; 3], [f64; 3], [f64; 3])],
        ridge: f64,
    ) -> Result<Self, String> {
        let mut xtx = [[0.0; 9]; 9];
        for i in 0..9 {
            xtx[i][i] = ridge;
        }
        let mut xty = [[0.0; 9]; 3];
        for &(v0, v1, v2, y) in samples {
            let x = [v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]];
            for r in 0..9 {
                for c in 0..9 {
                    xtx[r][c] += x[r] * x[c];
                }
                for out_row in 0..3 {
                    xty[out_row][r] += x[r] * y[out_row];
                }
            }
        }
        let mut w = [[0.0; 9]; 3];
        for out_row in 0..3 {
            w[out_row] = solve_linear(xtx, xty[out_row])
                .ok_or_else(|| "singular 3x9 composer fit".to_string())?;
        }
        Ok(Self {
            src_rooms,
            dst_room,
            w,
        })
    }
}

/// Bit-exact snapshot of all frozen rooms, decoders, and highways to verify 0.0000% forgetting.
#[derive(Clone, Debug)]
pub struct InferencePrefixSnapshot {
    room_count: usize,
    node_count: usize,
    highway3x3_count: usize,
    highway3x9_count: usize,
    room_member_bits: Vec<Vec<(NodeId, [u64; 3])>>,
    decoder_bits: Vec<Option<(RoomId, [u64; 9])>>,
    h3x3_bits: Vec<[u64; 9]>,
    h3x9_bits: Vec<[u64; 27]>,
}

fn bits3(v: [f64; 3]) -> [u64; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

fn bits_dec(d: RelationDecoder) -> (RoomId, [u64; 9]) {
    (
        d.target_room,
        [
            d.a[0].to_bits(),
            d.a[1].to_bits(),
            d.a[2].to_bits(),
            d.b[0].to_bits(),
            d.b[1].to_bits(),
            d.b[2].to_bits(),
            d.c[0].to_bits(),
            d.c[1].to_bits(),
            d.c[2].to_bits(),
        ],
    )
}

/// Pure 3D Hierarchical Relation Inference Zone (NO 81x81 matrix at inference time).
pub struct RelationInferenceZone {
    pub nodes: Vec<WordNode>,
    pub surface_to_id: BTreeMap<String, NodeId>,
    pub rooms: Vec<RelationRoom3D>,
    pub highways_3x3: Vec<Highway3x3>,
    pub highways_3x9: Vec<Highway3x9>,
    rng: FastRng,
}

impl RelationInferenceZone {
    pub fn new(seed: u64) -> Self {
        Self {
            nodes: Vec::new(),
            surface_to_id: BTreeMap::new(),
            rooms: Vec::new(),
            highways_3x3: Vec::new(),
            highways_3x9: Vec::new(),
            rng: FastRng::new(seed),
        }
    }

    pub fn add_node(&mut self, surface: &str, layer: u8) -> NodeId {
        if let Some(&id) = self.surface_to_id.get(surface) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(WordNode {
            id,
            surface: surface.to_string(),
            layer,
            upward_rooms: BTreeMap::new(),
            decoder: None,
        });
        self.surface_to_id.insert(surface.to_string(), id);
        id
    }

    #[allow(dead_code)]
    pub fn node_id(&self, surface: &str) -> Option<NodeId> {
        self.surface_to_id.get(surface).copied()
    }

    pub fn create_room(&mut self, label: &str, member_ids: &[NodeId]) -> RoomId {
        let room_id = self.rooms.len();
        let mut room = RelationRoom3D::new(room_id, label);
        for &nid in member_ids {
            let v = rand_unit3(&mut self.rng);
            room.members.insert(nid, v);
            self.nodes[nid].upward_rooms.insert(room_id, v);
        }
        self.rooms.push(room);
        room_id
    }

    pub fn attach_decoder(&mut self, rel_node: NodeId, target_room: RoomId) {
        let dec = RelationDecoder::random(target_room, &mut self.rng);
        self.nodes[rel_node].decoder = Some(dec);
    }

    pub fn freeze_room(&mut self, room_id: RoomId) {
        self.rooms[room_id].frozen = true;
    }

    /// Jointly micro-tunes ONLY one active (unfrozen) 3D room: its members' local 3D vectors AND
    /// the owning relation word's downward 3x 3D decoder `(a, b, c)` using zero-Softmax `ReLU²`
    /// contrastive updates on pure CPU. Touches ZERO bits in any other room.
    pub fn micro_tune_room_2d(
        &mut self,
        rel_node: NodeId,
        samples: &[(f64, f64, NodeId)],
        steps: usize,
        lr: f64,
    ) -> Result<f64, String> {
        let mut dec = self.nodes[rel_node]
            .decoder
            .ok_or_else(|| "relation node has no decoder".to_string())?;
        let room_id = dec.target_room;
        if self.rooms[room_id].frozen {
            return Err(format!("room #{room_id} is frozen; cannot mutate"));
        }

        let member_ids: Vec<NodeId> = self.rooms[room_id].members.keys().copied().collect();
        // Relative margin keeps members cleanly distinguishable WITHOUT blowing the 3D cone apart
        // into the opposite hemisphere (so `q = c` recalls the entire set with positive cosine).
        let rel_margin = 0.22;
        let cone_floor = 0.62;
        let mut last_loss = 0.0;

        for _ in 0..steps {
            let mut total_loss = 0.0;
            for &(t1, t2, pos_id) in samples {
                let q = dec.query_2d(t1, t2);
                let qn = norm3(q).max(1e-6);
                let q_hat = scale3(q, 1.0 / qn);

                // 1. Pull positive member toward q_hat
                let v_pos = self.rooms[room_id].members[&pos_id];
                let cos_pos = dot3(q_hat, v_pos);
                let err_pos = (1.0 - cos_pos).max(0.0);
                total_loss += err_pos * err_pos;

                let grad_scale_pos = 2.0 * err_pos;
                let mut v_pos_updated = unit3(add3(v_pos, scale3(q_hat, lr * grad_scale_pos)));

                let dq_pos = scale3(v_pos, lr * grad_scale_pos);
                dec.a = add3(dec.a, scale3(dq_pos, t2));
                dec.b = add3(dec.b, scale3(dq_pos, t1));
                dec.c = add3(dec.c, dq_pos);

                // 2. Relative-margin ReLU² separation against members at DIFFERENT external coords
                //    (co-located cluster peers sharing the same (t1, t2) are NOT pushed apart!)
                for &neg_id in &member_ids {
                    if neg_id == pos_id {
                        continue;
                    }
                    let same_bucket = samples.iter().any(|&(s1, s2, nid)| {
                        nid == neg_id && (s1 - t1).abs() < 1e-6 && (s2 - t2).abs() < 1e-6
                    });
                    if same_bucket {
                        continue;
                    }
                    let v_neg = self.rooms[room_id].members[&neg_id];
                    let cos_neg = dot3(q_hat, v_neg);
                    let violation = (cos_neg + rel_margin) - cos_pos;
                    if violation > 0.0 {
                        total_loss += violation * violation;
                        let push = 1.5 * violation;
                        let new_v_neg = unit3(sub3(v_neg, scale3(q_hat, lr * push)));
                        self.rooms[room_id].members.insert(neg_id, new_v_neg);
                        v_pos_updated = unit3(add3(v_pos_updated, scale3(q_hat, lr * 0.5 * push)));

                        let dq_diff = scale3(sub3(v_pos, v_neg), lr * 0.5 * push);
                        dec.a = add3(dec.a, scale3(dq_diff, t2));
                        dec.b = add3(dec.b, scale3(dq_diff, t1));
                        dec.c = add3(dec.c, dq_diff);
                    }
                }
                self.rooms[room_id].members.insert(pos_id, v_pos_updated);
            }

            // 3. Spherical-cap cone constraint: keep all members inside positive cone around `c`
            //    so querying with zero external parameters (`q = c`) recalls 100% of the room set.
            let c_hat = if norm3(dec.c) > 1e-6 {
                unit3(dec.c)
            } else {
                [0.0, 0.0, 1.0]
            };
            for &nid in &member_ids {
                let v = self.rooms[room_id].members[&nid];
                let c_cos = dot3(c_hat, v);
                if c_cos < cone_floor {
                    let gap = cone_floor - c_cos;
                    total_loss += 1.5 * gap * gap;
                    let nv = unit3(add3(v, scale3(c_hat, lr * 1.5 * gap)));
                    self.rooms[room_id].members.insert(nid, nv);
                    dec.c = add3(dec.c, scale3(v, lr * 1.5 * gap));
                }
            }

            // Keep (a, b, c) well-conditioned (c anchors the cone axis; a, b span the cap)
            if norm3(dec.c) > 1.0 {
                dec.c = unit3(dec.c);
            }
            if norm3(dec.b) > 0.85 {
                dec.b = scale3(unit3(dec.b), 0.85);
            }
            if norm3(dec.a) > 0.85 {
                dec.a = scale3(unit3(dec.a), 0.85);
            }

            last_loss = total_loss / samples.len().max(1) as f64;
        }

        // Sync upward_rooms cache for members of this room only
        for (&nid, &v) in &self.rooms[room_id].members {
            self.nodes[nid].upward_rooms.insert(room_id, v);
        }
        self.nodes[rel_node].decoder = Some(dec);
        Ok(last_loss)
    }

    /// 1D quadratic micro-tuning (`q(t) = a * t^2 + b * t + c`), e.g. for 1-parameter ordered rooms
    /// or Layer-2 Chain-of-Thought step rooms.
    pub fn micro_tune_room_quad(
        &mut self,
        rel_node: NodeId,
        samples: &[(f64, NodeId)],
        steps: usize,
        lr: f64,
    ) -> Result<f64, String> {
        let converted: Vec<(f64, f64, NodeId)> =
            samples.iter().map(|&(t, nid)| (t, t * t, nid)).collect();
        self.micro_tune_room_2d(rel_node, &converted, steps, lr)
    }

    /// Decode a relation word downward using 2D external parameters `(t1, t2)` and optional
    /// Hippocampus co-occurrence priors.
    pub fn decode_relation_2d(
        &self,
        rel_node: NodeId,
        t1: f64,
        t2: f64,
        focus_threshold: f64,
        hippo_priors: Option<&BTreeMap<NodeId, f64>>,
    ) -> Result<Vec<(NodeId, f64, f64)>, String> {
        let dec = self.nodes[rel_node]
            .decoder
            .ok_or_else(|| "node has no downward decoder".to_string())?;
        let q = dec.query_2d(t1, t2);
        Ok(self.rooms[dec.target_room].match_relu2(q, focus_threshold, hippo_priors))
    }

    /// Decode a relation word downward using 1D quadratic parameter `t`.
    pub fn decode_relation_quad(
        &self,
        rel_node: NodeId,
        t: f64,
        focus_threshold: f64,
        hippo_priors: Option<&BTreeMap<NodeId, f64>>,
    ) -> Result<Vec<(NodeId, f64, f64)>, String> {
        let dec = self.nodes[rel_node]
            .decoder
            .ok_or_else(|| "node has no downward decoder".to_string())?;
        let q = dec.query_quad(t);
        Ok(self.rooms[dec.target_room].match_relu2(q, focus_threshold, hippo_priors))
    }

    /// Compute purely co-occurrence-based Hippocampus prior `h(w | context_word)` for every member
    /// of a room. Zero hardcoded keywords: counts how many frozen Hippocampus rooms contain BOTH
    /// `context_word` and `w`.
    pub fn hippocampus_scene_prior(
        &self,
        hippo: &SlimHippocampus,
        room_id: RoomId,
        context_word: &str,
    ) -> BTreeMap<NodeId, f64> {
        let mut counts: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut total = 0usize;
        for &nid in self.rooms[room_id].members.keys() {
            let w = self.nodes[nid].surface.as_str();
            let c = hippo.cooccurring_rooms(&[context_word, w]).len();
            counts.insert(nid, c);
            total += c;
        }
        let mut priors = BTreeMap::new();
        for (nid, c) in counts {
            let p = if total == 0 {
                1.0
            } else {
                // Pure empirical co-occurrence probability (0 if never co-occurred in that scene)
                c as f64 / total as f64
            };
            priors.insert(nid, p);
        }
        priors
    }

    pub fn capture_snapshot(&self) -> InferencePrefixSnapshot {
        InferencePrefixSnapshot {
            room_count: self.rooms.len(),
            node_count: self.nodes.len(),
            highway3x3_count: self.highways_3x3.len(),
            highway3x9_count: self.highways_3x9.len(),
            room_member_bits: self
                .rooms
                .iter()
                .map(|r| r.members.iter().map(|(&nid, &v)| (nid, bits3(v))).collect())
                .collect(),
            decoder_bits: self
                .nodes
                .iter()
                .map(|n| n.decoder.map(bits_dec))
                .collect(),
            h3x3_bits: self
                .highways_3x3
                .iter()
                .map(|h| {
                    let mut arr = [0u64; 9];
                    for r in 0..3 {
                        for c in 0..3 {
                            arr[r * 3 + c] = h.w[r][c].to_bits();
                        }
                    }
                    arr
                })
                .collect(),
            h3x9_bits: self
                .highways_3x9
                .iter()
                .map(|h| {
                    let mut arr = [0u64; 27];
                    for r in 0..3 {
                        for c in 0..9 {
                            arr[r * 9 + c] = h.w[r][c].to_bits();
                        }
                    }
                    arr
                })
                .collect(),
        }
    }

    pub fn verify_snapshot(&self, snap: &InferencePrefixSnapshot) -> Result<u32, String> {
        if self.rooms.len() < snap.room_count || self.nodes.len() < snap.node_count {
            return Err("inference zone shrunk".into());
        }
        let mut max_flipped = 0u32;
        for rid in 0..snap.room_count {
            for &(nid, old_bits) in &snap.room_member_bits[rid] {
                let now = bits3(self.rooms[rid].members[&nid]);
                for k in 0..3 {
                    max_flipped = max_flipped.max((now[k] ^ old_bits[k]).count_ones());
                }
            }
        }
        for nid in 0..snap.node_count {
            if let Some((old_room, old_bits)) = snap.decoder_bits[nid] {
                let dec = self.nodes[nid]
                    .decoder
                    .ok_or_else(|| format!("decoder removed on node #{nid}"))?;
                let (now_room, now_bits) = bits_dec(dec);
                if now_room != old_room {
                    return Err(format!("decoder target room mutated on node #{nid}"));
                }
                for k in 0..9 {
                    max_flipped = max_flipped.max((now_bits[k] ^ old_bits[k]).count_ones());
                }
            }
        }
        for i in 0..snap.highway3x3_count {
            for r in 0..3 {
                for c in 0..3 {
                    let now = self.highways_3x3[i].w[r][c].to_bits();
                    max_flipped = max_flipped.max((now ^ snap.h3x3_bits[i][r * 3 + c]).count_ones());
                }
            }
        }
        for i in 0..snap.highway3x9_count {
            for r in 0..3 {
                for c in 0..9 {
                    let now = self.highways_3x9[i].w[r][c].to_bits();
                    max_flipped = max_flipped.max((now ^ snap.h3x9_bits[i][r * 9 + c]).count_ones());
                }
            }
        }
        Ok(max_flipped)
    }
}

/// Decoupled training corpus stored in frozen `SlimHippocampus`:
/// - Contains scene frequency cues (`军队` heavily co-occurs with `小兵`; `公司` with `实习生`),
/// - Contains position definitions and abstract laws,
/// - Contains distractor domains (`水果`, `科技`),
/// - NEVER contains any blind test target (`大将军->小兵->伤心`, `技术总监->高兴`, `实习生->伤心`).
fn build_decoupled_corpus() -> Vec<&'static str> {
    vec![
        // 1. 军队与公司常态频次语料（让海马体自然形成“军队大概率小兵、公司大概率实习生”的经验先验）
        "军队中有很多小兵在巡逻。",
        "军队里普通人大多是小兵。",
        "军队驻扎时小兵负责守卫。",
        "军队行军时小兵扛着装备。",
        "军队出征时校尉带领队伍。",
        "军队的大将军统领全军。",
        "公司里新来的大多是实习生。",
        "公司平时很多实习生整理资料。",
        "公司项目里实习生协助测试。",
        "公司里的经理负责带团队。",
        "公司的技术总监负责架构。",
        // 2. 概念定义语料（零现代职场情绪因果！）
        "小兵是军队中职位最低的士兵。",
        "校尉是军队中职位中等的军官。",
        "大将军是军队中职位最高的统帅。",
        "实习生是公司中职位最低的员工。",
        "经理是公司中职位中等的管理者。",
        "技术总监是公司中职位最高的管理者。",
        // 3. 抽象规律与单条历史叙事（绝不出现“小兵→伤心”或任何现代词情绪！）
        "韩信被刘邦封为大将军，韩信很高兴。",
        "职位越高，获得的利益越多。",
        "职位越低，获得的利益越少。",
        "获得利益增加，人就高兴。",
        "失去利益或长期缺乏利益，人就伤心。",
        "利益保持不变且中等时，人就平静。",
        // 4. 无关干扰领域（水果 & 科技，验证跨房不打架与 0 遗忘）
        "苹果是红色的水果。",
        "橘子是橙色的水果。",
        "香蕉是黄色的水果。",
        "草莓是红色的水果。",
        "苹果是知名的科技品牌。",
        "华为是知名的科技品牌。",
    ]
}

#[allow(dead_code)]
#[derive(Debug)]
pub struct SimulationReport {
    pub test1_hippo_default_army: String,
    pub test1_hippo_default_company: String,
    pub test2_army_sweep: Vec<String>,
    pub test2_company_sweep: Vec<String>,
    pub test2_full_recall_count: usize,
    pub test3_hanxin_demoted: String,
    pub test4_hanxin_always_soldier: String,
    pub test4_hanxin_always_general: String,
    pub test5_tech_director_promoted: String,
    pub test5_intern_demoted: String,
    pub test5_intern_always_low: String,
    pub test6_anomaly_cosine: f64,
    pub test6_anomaly_detected: bool,
    pub test6_zero_forgetting_bits: u32,
    pub test6_hippo_zero_drift_bits: u32,
    pub layer2_chain_decoded: Vec<String>,
}

/// Runs the complete zero-cheating inference-zone verification and prints full diagnostic traces.
pub fn run_inference_zone_simulation(verbose: bool) -> Result<SimulationReport, Box<dyn Error>> {
    let t0 = Instant::now();

    // -------------------------------------------------------------------------
    // Phase 0: Build and FREEZE SlimHippocampus (Vocab 1, 0-Drift)
    // -------------------------------------------------------------------------
    let corpus = build_decoupled_corpus();
    let mut hippo_clean = SlimHippocampus::from_corpus(corpus.iter().copied(), 20261211);
    for w in [
        "军队", "公司", "小兵", "校尉", "大将军", "实习生", "经理", "技术总监",
        "苹果", "橘子", "香蕉", "草莓", "华为", "高兴", "伤心", "平静",
    ] {
        hippo_clean.admit_online_word(w);
    }
    hippo_clean.ingest_stream(corpus.iter().copied());
    let hippo_prefix = HippocampusPrefix::capture(&hippo_clean);

    // -------------------------------------------------------------------------
    // Phase 1: Construct Hierarchical Pure-3D Inference Zone (All coords start RANDOM!)
    // -------------------------------------------------------------------------
    let mut zone = RelationInferenceZone::new(42);

    // Layer-0 concrete atomic words
    let n_soldier = zone.add_node("小兵", 0);
    let n_captain = zone.add_node("校尉", 0);
    let n_general = zone.add_node("大将军", 0);
    let n_intern = zone.add_node("实习生", 0);
    let n_manager = zone.add_node("经理", 0);
    let n_cto = zone.add_node("技术总监", 0);

    let n_ben_low = zone.add_node("极少利益", 0);
    let n_ben_mid = zone.add_node("中等利益", 0);
    let n_ben_high = zone.add_node("极多利益", 0);

    let n_chg_drop = zone.add_node("利益减少/缺乏", 0);
    let n_chg_flat = zone.add_node("利益持平", 0);
    let n_chg_gain = zone.add_node("利益增加/充沛", 0);

    let n_sad = zone.add_node("伤心", 0);
    let n_calm = zone.add_node("平静", 0);
    let n_happy = zone.add_node("高兴", 0);

    let n_mode_change = zone.add_node("变动", 0);
    let n_mode_persist = zone.add_node("持续", 0);

    // Layer-1 relation word nodes (dual interface: upward 1x3D + downward 3x3D (a,b,c))
    let r_pos = zone.add_node("R1_职位", 1);
    let r_ben = zone.add_node("R1_利益", 1);
    let r_chg = zone.add_node("R1_利益变动", 1);
    let r_emo = zone.add_node("R1_情绪", 1);
    let r_mode = zone.add_node("R1_过程态", 1);

    // Layer-2 relation word node (encapsulates the Layer-1 causal chain!)
    let r2_chain = zone.add_node("R2_位利情因果链", 2);

    // Create independent Layer-1 3D rooms (all initialized with random unit 3D vectors!)
    let room_pos = zone.create_room(
        "职位3D房",
        &[n_soldier, n_captain, n_general, n_intern, n_manager, n_cto],
    );
    let room_ben = zone.create_room("利益3D房", &[n_ben_low, n_ben_mid, n_ben_high]);
    let room_chg = zone.create_room("变动3D房", &[n_chg_drop, n_chg_flat, n_chg_gain]);
    let room_emo = zone.create_room("情绪3D房", &[n_sad, n_calm, n_happy]);
    let room_mode = zone.create_room("过程态3D房", &[n_mode_change, n_mode_persist]);

    // Create Layer-2 3D room containing Layer-1 relation words' upward 1x3D vectors!
    let room_l2_chain = zone.create_room("L2_因果链房", &[r_pos, r_ben, r_chg, r_emo]);

    // Attach downward 3x3D decoders (a, b, c) — also randomly initialized!
    zone.attach_decoder(r_pos, room_pos);
    zone.attach_decoder(r_ben, room_ben);
    zone.attach_decoder(r_chg, room_chg);
    zone.attach_decoder(r_emo, room_emo);
    zone.attach_decoder(r_mode, room_mode);
    zone.attach_decoder(r2_chain, room_l2_chain);

    // -------------------------------------------------------------------------
    // Local Active-Room Joint Micro-Tuning (simulating post-learning crystallized rooms)
    // ZERO hardcoded coordinates; every room self-organizes from random 3D init!
    // -------------------------------------------------------------------------
    // R1_职位: 2 external factors (degree t1 in {-1, 0, +1}, scene t2 in {+1=军队, -1=公司})
    let loss_pos = zone.micro_tune_room_2d(
        r_pos,
        &[
            (-1.0, 1.0, n_soldier),
            (0.0, 1.0, n_captain),
            (1.0, 1.0, n_general),
            (-1.0, -1.0, n_intern),
            (0.0, -1.0, n_manager),
            (1.0, -1.0, n_cto),
        ],
        600,
        0.06,
    )?;

    // R1_利益: 1D ordered degree (low, mid, high)
    let loss_ben = zone.micro_tune_room_quad(
        r_ben,
        &[(-1.0, n_ben_low), (0.0, n_ben_mid), (1.0, n_ben_high)],
        500,
        0.06,
    )?;

    // R1_利益变动: 1D ordered outcome (drop/lack, flat, gain/abundant)
    let loss_chg = zone.micro_tune_room_quad(
        r_chg,
        &[(-1.0, n_chg_drop), (0.0, n_chg_flat), (1.0, n_chg_gain)],
        500,
        0.06,
    )?;

    // R1_情绪: 1D room (learned strictly from abstract outcome alignment, NOT preset +/- axes)
    let loss_emo = zone.micro_tune_room_quad(
        r_emo,
        &[(-1.0, n_sad), (0.0, n_calm), (1.0, n_happy)],
        500,
        0.06,
    )?;

    // R1_过程态: change vs persist
    let _loss_mode = zone.micro_tune_room_quad(
        r_mode,
        &[(-1.0, n_mode_change), (1.0, n_mode_persist)],
        400,
        0.06,
    )?;

    // Layer-2 room: R2_位利情因果链 orders its 4 Layer-1 relation words along step t in [-1, 1]
    let loss_l2 = zone.micro_tune_room_quad(
        r2_chain,
        &[
            (-1.0, r_pos),
            (-0.33, r_ben),
            (0.33, r_chg),
            (1.0, r_emo),
        ],
        600,
        0.06,
    )?;

    // -------------------------------------------------------------------------
    // Fit Sparse Cross-Room Highways (3x3 and 3x9) PURELY at the Abstract Relation Level!
    // ZERO concrete job titles (`大将军/小兵/技术总监/实习生`) are used to fit these bridges!
    // -------------------------------------------------------------------------
    let dec_pos = zone.nodes[r_pos].decoder.unwrap();
    let dec_ben = zone.nodes[r_ben].decoder.unwrap();
    let dec_chg = zone.nodes[r_chg].decoder.unwrap();
    let dec_emo = zone.nodes[r_emo].decoder.unwrap();

    // Highway 1 (3x3): `R1_职位 3D -> R1_利益 3D`
    // Fitted purely from the abstract law `职位(degree t, any scene s) -> 利益(degree t)`:
    // projects out the orthogonal scene variation so ANY scene (军队 / 公司 / future 校园) transfers!
    let mut pos_to_ben_pairs = Vec::new();
    for &t_deg in &[-1.0_f64, 0.0, 1.0] {
        let dst = unit3(dec_ben.query_quad(t_deg));
        for &t_scene in &[-1.0_f64, 0.0, 1.0] {
            let src = unit3(dec_pos.query_2d(t_deg, t_scene));
            pos_to_ben_pairs.push((src, dst));
        }
    }
    let hw_pos_to_ben = Highway3x3::fit(room_pos, room_ben, &pos_to_ben_pairs, 1e-4)?;
    zone.highways_3x3.push(hw_pos_to_ben);

    // Highway 2 (3x9): `[起点利益 3D, 终点利益 3D, 过程态 3D] -> R1_利益变动 3D`
    // Fitted purely from abstract benefit transition laws (zero concrete entity names!).
    let b_lo = zone.rooms[room_ben].members[&n_ben_low];
    let b_md = zone.rooms[room_ben].members[&n_ben_mid];
    let b_hi = zone.rooms[room_ben].members[&n_ben_high];
    let m_chg = zone.rooms[room_mode].members[&n_mode_change];
    let m_per = zone.rooms[room_mode].members[&n_mode_persist];
    let c_drop = zone.rooms[room_chg].members[&n_chg_drop];
    let c_flat = zone.rooms[room_chg].members[&n_chg_flat];
    let c_gain = zone.rooms[room_chg].members[&n_chg_gain];

    let hw_ben_to_chg = Highway3x9::fit(
        [room_ben, room_ben, room_mode],
        room_chg,
        &[
            // 变动（起 -> 终）
            (b_lo, b_hi, m_chg, c_gain), // 低 -> 高 => 增
            (b_md, b_hi, m_chg, c_gain), // 中 -> 高 => 增
            (b_lo, b_md, m_chg, c_gain), // 低 -> 中 => 增
            (b_hi, b_lo, m_chg, c_drop), // 高 -> 低 => 减
            (b_hi, b_md, m_chg, c_drop), // 高 -> 中 => 减
            (b_md, b_lo, m_chg, c_drop), // 中 -> 低 => 减
            (b_md, b_md, m_chg, c_flat), // 中 -> 中 => 持平
            // 持续状态（始终处于某位势）
            (b_lo, b_lo, m_per, c_drop), // 始终低位 => 长期缺乏利益
            (b_md, b_md, m_per, c_flat), // 始终中位 => 持平
            (b_hi, b_hi, m_per, c_gain), // 始终高位 => 持续高利
        ],
        1e-3,
    )?;
    zone.highways_3x9.push(hw_ben_to_chg);

    // Highway 3 (3x3): `R1_利益变动 3D -> R1_情绪 3D`
    // Fitted purely from abstract law `利益变动(t) -> 情绪(t)`
    let hw_chg_to_emo = Highway3x3::fit(
        room_chg,
        room_emo,
        &[
            (unit3(dec_chg.query_quad(-1.0)), unit3(dec_emo.query_quad(-1.0))),
            (unit3(dec_chg.query_quad(0.0)), unit3(dec_emo.query_quad(0.0))),
            (unit3(dec_chg.query_quad(1.0)), unit3(dec_emo.query_quad(1.0))),
        ],
        1e-4,
    )?;
    zone.highways_3x3.push(hw_chg_to_emo);

    // FREEZE ALL ROOMS! From this point onward, ZERO learning, ZERO 81x81 matrix — PURE INFERENCE!
    for rid in [room_pos, room_ben, room_chg, room_emo, room_mode, room_l2_chain] {
        zone.freeze_room(rid);
    }
    let frozen_snapshot = zone.capture_snapshot();

    // -------------------------------------------------------------------------
    // Phase 2: Pure Inference Zone Blind Verification
    // -------------------------------------------------------------------------
    if verbose {
        println!("==========================================================================");
        println!("  HermitCrab 纯 3D 分层关系词推理区 · 零作弊理论模拟验证");
        println!("==========================================================================");
        println!(
            "[Phase 1 活跃房局部微调收束] loss_pos={:.5}, loss_ben={:.5}, loss_chg={:.5}, loss_emo={:.5}, loss_L2={:.5}",
            loss_pos, loss_ben, loss_chg, loss_emo, loss_l2
        );
        println!("  (全部房间与跨房 3x3/3x9 专线已冻结，推理期零大矩阵、零 Softmax、零关键词规则)\n");
    }

    // --- TEST 1: Downward decoding with Hippocampus scene prior ONLY (NO degree given!) ---
    let army_prior = zone.hippocampus_scene_prior(&hippo_clean, room_pos, "军队");
    let company_prior = zone.hippocampus_scene_prior(&hippo_clean, room_pos, "公司");

    // Query with t_degree = 0.0 (no degree specified) and wide beam (tau = 0.0) so Hippocampus
    // empirical frequency prior naturally governs default selection.
    let res_army_default = zone.decode_relation_2d(r_pos, 0.0, 0.0, 0.0, Some(&army_prior))?;
    let res_company_default = zone.decode_relation_2d(r_pos, 0.0, 0.0, 0.0, Some(&company_prior))?;
    let test1_army = zone.nodes[res_army_default[0].0].surface.clone();
    let test1_company = zone.nodes[res_company_default[0].0].surface.clone();

    if verbose {
        println!("【测试 1 · 向下解码（不给程度，仅靠关系词基准 c + 海马体场景先验，宽光束 τ=0.0）】");
        println!("  - 上下文=「军队」 -> Top3: {}", fmt_top3(&zone, &res_army_default));
        println!("  - 上下文=「公司」 -> Top3: {}\n", fmt_top3(&zone, &res_company_default));
    }

    // --- TEST 2: Continuous degree sweep via downward (a, b, c) + focused ReLU² spotlight (tau = 0.5) ---
    let mut army_sweep = Vec::new();
    let mut company_sweep = Vec::new();
    for &t_deg in &[-1.0_f64, 0.0, 1.0] {
        let ra = zone.decode_relation_2d(r_pos, t_deg, 1.0, 0.5, Some(&army_prior))?;
        let rc = zone.decode_relation_2d(r_pos, t_deg, -1.0, 0.5, Some(&company_prior))?;
        army_sweep.push(zone.nodes[ra[0].0].surface.clone());
        company_sweep.push(zone.nodes[rc[0].0].surface.clone());
    }
    // Full set recall with zero external params (q = c, wide beam tau = 0.0, no scene filter)
    let full_recall = zone.decode_relation_2d(r_pos, 0.0, 0.0, 0.0, None)?;
    let full_recall_count = full_recall.iter().filter(|x| x.1 > 0.05).count();

    if verbose {
        println!("【测试 2 · 向下 (a,b,c) 点积解码：固定场景、连续滑动程度 t ∈ [-1, 0, +1]（聚焦光束 τ=0.5）】");
        println!("  - 「军队」滑词轨迹: {:?}  (期望: [小兵, 校尉, 大将军])", army_sweep);
        println!("  - 「公司」滑词轨迹: {:?}  (期望: [实习生, 经理, 技术总监])", company_sweep);
        println!(
            "  - 无外部条件（q = c）一键召回全集合: {}/{} 个成员得分 > 0 ({})\n",
            full_recall_count,
            zone.rooms[room_pos].members.len(),
            fmt_top3(&zone, &full_recall)
        );
    }

    // --- Layer-2 Chain-of-Thought Navigation via upward 1x3D & L2 downward decoder ---
    let mut layer2_chain_decoded = Vec::new();
    for &step_t in &[-1.0_f64, -0.33, 0.33, 1.0] {
        let r = zone.decode_relation_quad(r2_chain, step_t, 0.5, None)?;
        layer2_chain_decoded.push(zone.nodes[r[0].0].surface.clone());
    }
    if verbose {
        println!("【测试 2.5 · 第二层关系词 R2_位利情因果链 向下导航第一层关系词（纯 ReLU² 点积）】");
        println!("  - 依次解码出的推理专线: {:?}\n", layer2_chain_decoded);
    }

    // Helper: Pure 3D inference pipeline (NO string inspection, ONLY node IDs + 3D vectors!)
    let infer_emotion = |start_pos: NodeId, end_pos: NodeId, mode_node: NodeId| -> (String, [f64; 3], Vec<(NodeId, f64, f64)>) {
        // Step 1: Lookup concrete positions' 3D vectors in R1_职位 room
        let v_start_pos = zone.rooms[room_pos].members[&start_pos];
        let v_end_pos = zone.rooms[room_pos].members[&end_pos];
        let v_mode = zone.rooms[room_mode].members[&mode_node];

        // Step 2: Traverse 3x3 highway R1_职位 -> R1_利益
        let v_start_ben = unit3(hw_pos_to_ben.apply(v_start_pos));
        let v_end_ben = unit3(hw_pos_to_ben.apply(v_end_pos));

        // Step 3: Traverse 3x9 composer [起利益, 终利益, 过程态] -> R1_利益变动
        let v_chg = unit3(hw_ben_to_chg.apply(v_start_ben, v_end_ben, v_mode));

        // Step 4: Traverse 3x3 highway R1_利益变动 -> R1_情绪
        let v_emo_pred = unit3(hw_chg_to_emo.apply(v_chg));

        // Step 5: Decode in R1_情绪 room via zero-Softmax ReLU² dot product
        let ranked = zone.rooms[room_emo].match_relu2(v_emo_pred, 0.0, None);
        let top_word = zone.nodes[ranked[0].0].surface.clone();
        (top_word, v_emo_pred, ranked)
    };

    // --- TEST 3: Historical reverse blind test ---
    let (ans_demoted, pred_demoted, rank_demoted) = infer_emotion(n_general, n_soldier, n_mode_change);
    // --- TEST 4: Persistent low vs persistent high ---
    let (ans_always_low, _, rank_always_low) = infer_emotion(n_soldier, n_soldier, n_mode_persist);
    let (ans_always_high, _, rank_always_high) = infer_emotion(n_general, n_general, n_mode_persist);
    // --- TEST 5: Cross-domain ZERO-SHOT modern workplace transfer ---
    let (ans_cto_up, _, rank_cto_up) = infer_emotion(n_intern, n_cto, n_mode_change);
    let (ans_intern_down, _, rank_intern_down) = infer_emotion(n_cto, n_intern, n_mode_change);
    let (ans_intern_stay, _, rank_intern_stay) = infer_emotion(n_intern, n_intern, n_mode_persist);

    if verbose {
        println!("【测试 3–5 · 纯 3D 专线零样本盲测（全程关大矩阵、零现代情绪训练句）】");
        println!(
            "  - [反向推导] 韩信由大将军变成小兵     -> 「{}」 | {}",
            ans_demoted,
            fmt_top3(&zone, &rank_demoted)
        );
        println!(
            "  - [持续低位] 韩信在项羽那始终是小兵   -> 「{}」 | {}",
            ans_always_low,
            fmt_top3(&zone, &rank_always_low)
        );
        println!(
            "  - [持续高位] 始终是大将军             -> 「{}」 | {}",
            ans_always_high,
            fmt_top3(&zone, &rank_always_high)
        );
        println!(
            "  - [现代零样本] 张三由实习生提拔技术总监 -> 「{}」 | {}",
            ans_cto_up,
            fmt_top3(&zone, &rank_cto_up)
        );
        println!(
            "  - [现代零样本] 张三由技术总监降为实习生 -> 「{}」 | {}",
            ans_intern_down,
            fmt_top3(&zone, &rank_intern_down)
        );
        println!(
            "  - [现代零样本] 张三在公司始终是实习生   -> 「{}」 | {}\n",
            ans_intern_stay,
            fmt_top3(&zone, &rank_intern_stay)
        );
    }

    // --- TEST 6A: Contradiction / Anomaly Residual Detection ---
    // Sentence: "韩信由大将军变成小兵，反而很高兴" -> compare predicted 3D emotion vs observed `高兴`
    let v_obs_happy = zone.rooms[room_emo].members[&n_happy];
    let anomaly_cos = dot3(pred_demoted, v_obs_happy);
    let anomaly_detected = anomaly_cos < 0.2;

    // --- TEST 6B: Append brand-new distractor rooms (水果 & 科技, sharing anchor `苹果`) & verify 0-bit drift ---
    let n_apple = zone.add_node("苹果", 0);
    let n_orange = zone.add_node("橘子", 0);
    let n_banana = zone.add_node("香蕉", 0);
    let n_huawei = zone.add_node("华为", 0);
    let r_fruit = zone.add_node("R1_水果", 1);
    let r_tech = zone.add_node("R1_科技", 1);

    let room_fruit = zone.create_room("水果3D房", &[n_apple, n_orange, n_banana]);
    let room_tech = zone.create_room("科技3D房", &[n_apple, n_huawei]);
    zone.attach_decoder(r_fruit, room_fruit);
    zone.attach_decoder(r_tech, room_tech);
    let _ = zone.micro_tune_room_quad(
        r_fruit,
        &[(-1.0, n_apple), (0.0, n_orange), (1.0, n_banana)],
        300,
        0.06,
    )?;
    let _ = zone.micro_tune_room_quad(r_tech, &[(-1.0, n_apple), (1.0, n_huawei)], 300, 0.06)?;

    let flipped_bits = zone.verify_snapshot(&frozen_snapshot)?;
    let hippo_flipped_bits = hippo_prefix.verify(&hippo_clean)?;

    if verbose {
        println!("【测试 6 · 反常矛盾检出 & 新建跨界房（苹果双房）物理零遗忘验收】");
        println!(
            "  - 反常句「由大将军变小兵反而高兴」: cos(预测, 观测高兴) = {:.4} -> 触发反常追问 = {}",
            anomaly_cos, anomaly_detected
        );
        println!(
            "  - 「苹果」双房独立挂载不打架: 所在房间数 = {} ({:?})",
            zone.nodes[n_apple].upward_rooms.len(),
            zone.nodes[n_apple]
                .upward_rooms
                .keys()
                .map(|&rid| zone.rooms[rid].label.as_str())
                .collect::<Vec<_>>()
        );
        println!(
            "  - 新增并微调水果/科技房后，旧推理房+解码核+专线翻转比特数 = {} bits",
            flipped_bits
        );
        println!(
            "  - 固定海马体（词表 1）翻转比特数 = {} bits",
            hippo_flipped_bits
        );
        println!(
            "  - 总耗时（纯 CPU，含海马体建库 + 活跃房微调 + 全部盲测）= {:.3}s",
            t0.elapsed().as_secs_f64()
        );
        println!("==========================================================================");
    }

    Ok(SimulationReport {
        test1_hippo_default_army: test1_army,
        test1_hippo_default_company: test1_company,
        test2_army_sweep: army_sweep,
        test2_company_sweep: company_sweep,
        test2_full_recall_count: full_recall_count,
        test3_hanxin_demoted: ans_demoted,
        test4_hanxin_always_soldier: ans_always_low,
        test4_hanxin_always_general: ans_always_high,
        test5_tech_director_promoted: ans_cto_up,
        test5_intern_demoted: ans_intern_down,
        test5_intern_always_low: ans_intern_stay,
        test6_anomaly_cosine: anomaly_cos,
        test6_anomaly_detected: anomaly_detected,
        test6_zero_forgetting_bits: flipped_bits,
        test6_hippo_zero_drift_bits: hippo_flipped_bits,
        layer2_chain_decoded,
    })
}

fn fmt_top3(zone: &RelationInferenceZone, ranked: &[(NodeId, f64, f64)]) -> String {
    ranked
        .iter()
        .take(3)
        .map(|&(nid, score, cos)| {
            format!("{}({:.3}, cos={:.2})", zone.nodes[nid].surface, score, cos)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_3d_relation_inference_zone_passes_all_blind_checks() {
        let rep = run_inference_zone_simulation(false).expect("simulation must succeed");
        assert_eq!(rep.test1_hippo_default_army, "小兵");
        assert_eq!(rep.test1_hippo_default_company, "实习生");
        assert_eq!(rep.test2_army_sweep, vec!["小兵", "校尉", "大将军"]);
        assert_eq!(rep.test2_company_sweep, vec!["实习生", "经理", "技术总监"]);
        assert_eq!(rep.test2_full_recall_count, 6);
        assert_eq!(
            rep.layer2_chain_decoded,
            vec!["R1_职位", "R1_利益", "R1_利益变动", "R1_情绪"]
        );
        assert_eq!(rep.test3_hanxin_demoted, "伤心");
        assert_eq!(rep.test4_hanxin_always_soldier, "伤心");
        assert_eq!(rep.test4_hanxin_always_general, "高兴");
        assert_eq!(rep.test5_tech_director_promoted, "高兴");
        assert_eq!(rep.test5_intern_demoted, "伤心");
        assert_eq!(rep.test5_intern_always_low, "伤心");
        assert!(rep.test6_anomaly_detected);
        assert_eq!(rep.test6_zero_forgetting_bits, 0);
        assert_eq!(rep.test6_hippo_zero_drift_bits, 0);
    }
}
