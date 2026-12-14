//! Organ 1 (Dynamic 3x6->3x9->3x15 Sparse Memory) + Organ 2 (Local ReLU^2 QK & SO(3) Bridges).
//! Pure Rust, zero PyTorch, integer word IDs, bit-exact 0.0000000000% forgetting.

use crate::math3d::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct MemorySpace {
    pub space_id: u32,
    pub name: String,
    pub provenance: String,
    pub m0: [[f64; 6]; 3],
    pub m0_pinv: [[f64; 3]; 6],
    pub center: [f64; 3],
    pub ext_blocks: Vec<[[f64; 3]; 3]>,
    pub ext_pinvs: Vec<[[f64; 3]; 3]>,
    pub members: Vec<u32>,
    pub member_set: FxHashSet<u32>,
    pub hit_count: u32,
}

impl MemorySpace {
    #[inline]
    pub fn in_dim(&self) -> usize {
        6 + 3 * self.ext_blocks.len()
    }

    #[inline]
    pub fn dim_label(&self) -> String {
        format!("3x{}", self.in_dim())
    }

    /// Exact gated nonlinear projection: y = M0 x[0..6] + sum_t g(||x_t||) * B_t x_t.
    #[inline]
    pub fn project_local(&self, v: &[f64]) -> [f64; 3] {
        let mut y = mat3x6_mul_vec6(&self.m0, v);
        for (idx, b) in self.ext_blocks.iter().enumerate() {
            let off = 6 + 3 * idx;
            if v.len() >= off + 3 {
                let seg = [v[off], v[off + 1], v[off + 2]];
                let sn = norm3(seg);
                if sn > 1e-12 {
                    let g = nonlinear_gate(sn);
                    let dy = mat3x3_mul_vec3(b, seg);
                    y[0] += g * dy[0];
                    y[1] += g * dy[1];
                    y[2] += g * dy[2];
                }
            }
        }
        y
    }

    #[inline]
    pub fn score_local(&self, v: &[f64]) -> f64 {
        let y = self.project_local(v);
        dot3(y, self.center).max(0.0)
    }

    pub fn weight_bytes_f32(&self) -> usize {
        (18 + 9 * self.ext_blocks.len()) * 4
    }
}

#[derive(Clone, Debug)]
pub struct SpaceCoord {
    pub space_id: u32,
    pub weight: f64,
    pub qk_share: f64,
    pub y3d: [f64; 3],
    pub source: &'static str,
}

#[derive(Clone, Debug)]
pub struct LearnResult {
    pub space_id: u32,
    pub merged: bool,
    pub upgraded: bool,
    pub new_words: usize,
}

#[derive(Clone, Debug)]
pub struct RecallHit {
    pub space_id: u32,
    pub score: f64,
    pub matched: usize,
}

#[derive(Clone, Debug)]
pub struct BridgeInference {
    pub target_space_id: u32,
    pub src_space_id: u32,
    pub missing_word: String,
    pub anchor_word: String,
    pub projected_3d: [f64; 3],
    pub joint_score: f64,
    pub bridge_desc: String,
}

#[derive(Serialize, Deserialize)]
pub struct Dynamic3x6Engine {
    pub spaces: Vec<MemorySpace>,
    pub word_to_id: FxHashMap<String, u32>,
    pub id_to_word: Vec<String>,
    /// Compact postings: word_id -> Vec<(space_id, local_vec)>
    pub word_neurons: Vec<Vec<(u32, Vec<f64>)>>,
    pub total_dim_upgrades: u64,
    #[serde(skip, default = "default_rng")]
    rng: FastRng,
}

fn default_rng() -> FastRng {
    FastRng::new(42)
}

impl Dynamic3x6Engine {
    pub fn new(seed: u64) -> Self {
        Self::with_capacity(seed, 4096, 32768)
    }

    pub(crate) fn scratch(seed: u64) -> Self {
        Self::with_capacity(seed, 0, 0)
    }

    fn with_capacity(seed: u64, rooms: usize, words: usize) -> Self {
        Self {
            spaces: Vec::with_capacity(rooms),
            word_to_id: FxHashMap::default(),
            id_to_word: Vec::with_capacity(words),
            word_neurons: Vec::with_capacity(words),
            total_dim_upgrades: 0,
            rng: FastRng::new(seed),
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_word.len()
    }

    pub fn get_or_intern_word(&mut self, w: &str) -> (u32, bool) {
        if let Some(&id) = self.word_to_id.get(w) {
            return (id, false);
        }
        let id = self.id_to_word.len() as u32;
        self.word_to_id.insert(w.to_string(), id);
        self.id_to_word.push(w.to_string());
        self.word_neurons.push(Vec::new());
        (id, true)
    }

    #[inline]
    pub fn word_id(&self, w: &str) -> Option<u32> {
        self.word_to_id.get(w).copied()
    }

    #[inline]
    pub fn idf(&self, wid: u32) -> f64 {
        let n = (self.spaces.len() as f64).max(1.0);
        let df = self.word_neurons.get(wid as usize).map(|v| v.len()).unwrap_or(0) as f64;
        ((n + 1.0) / (df + 1.0)).ln() + 1.0
    }

    #[inline]
    pub fn get_word_vec(&self, wid: u32, sid: u32) -> Option<&[f64]> {
        let postings = self.word_neurons.get(wid as usize)?;
        for (s, v) in postings {
            if *s == sid {
                return Some(v.as_slice());
            }
        }
        None
    }

    fn set_word_vec(&mut self, wid: u32, sid: u32, vec: Vec<f64>) {
        let postings = &mut self.word_neurons[wid as usize];
        for (s, v) in postings.iter_mut() {
            if *s == sid {
                *v = vec;
                return;
            }
        }
        postings.push((sid, vec));
    }

    /// Solve exact gated 3D segment x_seg such that g(||x_seg||) * B * x_seg == y_needed.
    fn solve_gated_3d_segment(b_pinv: &[[f64; 3]; 3], y_needed: [f64; 3]) -> [f64; 3] {
        let u = mat3x3_mul_vec3(b_pinv, y_needed);
        let un = norm3(u);
        if un <= 1e-12 {
            return [0.0; 3];
        }
        // Invert r^2 / sqrt(r^2 + eps) = un  =>  r^2 = (un^2 + sqrt(un^4 + 4*eps*un^2)) / 2
        let u2 = un * un;
        let r2 = 0.5 * (u2 + (u2 * u2 + 4.0 * GATE_EPS * u2).sqrt());
        let r = r2.sqrt();
        let scale = r / un;
        [u[0] * scale, u[1] * scale, u[2] * scale]
    }

    /// Freeze base 3x6 completely untouched and append a fresh gated +3D unit (3x6 -> 3x9 -> 3x12 -> 3x15)!
    pub fn grow_space_3d(&mut self, sid: u32) -> bool {
        let b = self.rng.rand_orthonormal_3x3();
        let b_pinv = mat3x3_transpose(&b); // exact inverse since B is orthonormal!
        let sp = &mut self.spaces[sid as usize];
        sp.ext_blocks.push(b);
        sp.ext_pinvs.push(b_pinv);
        self.total_dim_upgrades += 1;
        true
    }

    pub fn add_space(&mut self, name: String, provenance: String, token_ids: &[u32]) -> u32 {
        let sid = self.spaces.len() as u32;
        let m0 = self.rng.rand_orthonormal_3x6();
        let m0_pinv = pinv3x6(&m0);
        let center = unit3([self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()]);

        let mut sp = MemorySpace {
            space_id: sid,
            name,
            provenance,
            m0,
            m0_pinv,
            center,
            ext_blocks: Vec::new(),
            ext_pinvs: Vec::new(),
            members: Vec::with_capacity(token_ids.len()),
            member_set: FxHashSet::default(),
            hit_count: 1,
        };

        let n_t = token_ids.len().max(1);
        for (i, &wid) in token_ids.iter().enumerate() {
            if !sp.member_set.insert(wid) {
                continue;
            }
            sp.members.push(wid);
            // Tight cone around center (cos >= 0.90) with slight angular spread so tokens stay distinguishable!
            let jitter = [self.rng.next_normal(), self.rng.next_normal(), self.rng.next_normal()];
            let scale = if n_t > 1 { 0.16 } else { 0.0 };
            let y_dir = unit3([
                center[0] + scale * jitter[0] + 0.01 * (i as f64).sin(),
                center[1] + scale * jitter[1] + 0.01 * (i as f64).cos(),
                center[2] + scale * jitter[2],
            ]);
            let v6 = mat6x3_mul_vec3(&m0_pinv, y_dir);
            self.set_word_vec(wid, sid, v6.to_vec());
        }
        self.spaces.push(sp);
        sid
    }

    /// Create a 3x6 Slot-Attribute Space for mutually exclusive fillers of the same
    /// structural slot (e.g. `{小雀, 小燕}` or `{圆, 方}`): members are placed at maximally
    /// separated unit 3D directions (antipodal for 2, 120° for 3, tetrahedron for 4,
    /// Fibonacci sphere for 5+) so same-filler dot == +1 while contrasting fillers give < 0.
    pub fn add_slot_space(&mut self, name: String, provenance: String, token_ids: &[u32]) -> u32 {
        let sid = self.spaces.len() as u32;
        let m0 = self.rng.rand_orthonormal_3x6();
        let m0_pinv = pinv3x6(&m0);
        let rot = self.rng.rand_orthonormal_3x3();
        let center = unit3(rot[0]);

        let mut unique = Vec::with_capacity(token_ids.len());
        let mut seen = FxHashSet::default();
        for &wid in token_ids {
            if seen.insert(wid) {
                unique.push(wid);
            }
        }
        let k = unique.len();
        let base_dirs: Vec<[f64; 3]> = match k {
            0 => Vec::new(),
            1 => vec![[1.0, 0.0, 0.0]],
            2 => vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            3 => {
                let s = (3.0_f64).sqrt() * 0.5;
                vec![[1.0, 0.0, 0.0], [-0.5, s, 0.0], [-0.5, -s, 0.0]]
            }
            4 => vec![
                unit3([1.0, 1.0, 1.0]),
                unit3([1.0, -1.0, -1.0]),
                unit3([-1.0, 1.0, -1.0]),
                unit3([-1.0, -1.0, 1.0]),
            ],
            _ => {
                let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
                (0..k)
                    .map(|i| {
                        let y = 1.0 - (2.0 * (i as f64) + 1.0) / (k as f64);
                        let r = (1.0 - y * y).max(0.0).sqrt();
                        let theta = golden * (i as f64);
                        unit3([theta.cos() * r, y, theta.sin() * r])
                    })
                    .collect()
            }
        };

        let mut sp = MemorySpace {
            space_id: sid,
            name,
            provenance,
            m0,
            m0_pinv,
            center,
            ext_blocks: Vec::new(),
            ext_pinvs: Vec::new(),
            members: Vec::with_capacity(k),
            member_set: FxHashSet::default(),
            hit_count: 1,
        };
        for (&wid, local_dir) in unique.iter().zip(base_dirs.into_iter()) {
            let y_dir = unit3(mat3x3_mul_vec3(&rot, local_dir));
            let v6 = mat6x3_mul_vec3(&m0_pinv, y_dir);
            self.set_word_vec(wid, sid, v6.to_vec());
            sp.member_set.insert(wid);
            sp.members.push(wid);
        }
        self.spaces.push(sp);
        sid
    }

    /// Import frozen coordinates in their own basis. IDs belong to this engine.
    pub(crate) fn import_room<'a>(
        &mut self,
        anchors: impl Iterator<Item = (&'a String, &'a [f64; 3])>,
    ) -> u32 {
        let sid = self.add_space(String::new(), "frozen".into(), &[]);
        for (word, &direction) in anchors {
            let (id, _) = self.get_or_intern_word(word);
            let local = mat6x3_mul_vec3(&self.spaces[sid as usize].m0_pinv, direction);
            self.set_word_vec(id, sid, local.to_vec());
            let space = &mut self.spaces[sid as usize];
            if space.member_set.insert(id) {
                space.members.push(id);
            }
        }
        sid
    }

    /// Add word into an already-grown space via its latest gated +3D block (0.0000000000 drift on old words!).
    fn add_word_via_growth(&mut self, sid: u32, wid: u32, y_target: [f64; 3]) {
        let (in_dim, b_pinv) = {
            let sp = &self.spaces[sid as usize];
            let last_pinv = *sp.ext_pinvs.last().unwrap();
            (sp.in_dim(), last_pinv)
        };
        let mut vw = vec![0.0; in_dim];
        let seg = Self::solve_gated_3d_segment(&b_pinv, y_target);
        let off = in_dim - 3;
        vw[off] = seg[0];
        vw[off + 1] = seg[1];
        vw[off + 2] = seg[2];
        self.set_word_vec(wid, sid, vw);
        let sp = &mut self.spaces[sid as usize];
        if sp.member_set.insert(wid) {
            sp.members.push(wid);
        }
    }

    /// Fast sparse candidate recall (O(active_spaces), capped candidate pool for steady speed at 1M+ docs!).
    pub fn recall_candidates(&self, token_ids: &[u32], top_k: usize, min_conf: f64) -> Vec<RecallHit> {
        if token_ids.is_empty() || self.spaces.is_empty() {
            return Vec::new();
        }
        let mut idfs = Vec::with_capacity(token_ids.len());
        let mut total_idf = 0.0;
        for &wid in token_ids {
            let w_idf = self.idf(wid);
            idfs.push(w_idf);
            total_idf += w_idf;
        }
        total_idf += 1e-9;

        // Accumulate candidate overlap weights over postings.
        // Skip ultra-generic hub tokens (>260 postings) during candidate generation when rarer tokens exist,
        // keeping O(1) bounded throughput even at 1,000,000+ documents!
        let n_rare = token_ids
            .iter()
            .filter(|&&wid| self.word_neurons[wid as usize].len() <= 260)
            .count();
        let max_post = if n_rare >= 2 {
            260
        } else {
            (self.spaces.len() / 2).max(260)
        };
        let mut cand_w: FxHashMap<u32, f64> = FxHashMap::default();
        for (&wid, &w_idf) in token_ids.iter().zip(idfs.iter()) {
            let postings = &self.word_neurons[wid as usize];
            if postings.len() > max_post {
                continue;
            }
            for &(sid, _) in postings {
                *cand_w.entry(sid).or_insert(0.0) += w_idf;
            }
        }
        if cand_w.is_empty() {
            // Fallback: scan up to first 260 postings of rarest token
            if let Some((&rarest_wid, &r_idf)) = token_ids
                .iter()
                .zip(idfs.iter())
                .min_by_key(|(&wid, _)| self.word_neurons[wid as usize].len())
            {
                for &(sid, _) in self.word_neurons[rarest_wid as usize].iter().take(260) {
                    *cand_w.entry(sid).or_insert(0.0) += r_idf;
                }
            }
        }
        if cand_w.is_empty() {
            return Vec::new();
        }

        // Keep top-120 candidate spaces by IDF overlap
        let mut cands: Vec<(u32, f64)> = cand_w.into_iter().collect();
        if cands.len() > 120 {
            cands.select_nth_unstable_by(119, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(120);
        }

        let mut hits: Vec<RecallHit> = Vec::with_capacity(cands.len());
        for (sid, _) in cands {
            let sp = &self.spaces[sid as usize];
            let mut matched_idf = 0.0;
            let mut active_sum = 0.0;
            let mut matched_cnt = 0usize;
            for (&wid, &w_idf) in token_ids.iter().zip(idfs.iter()) {
                if let Some(vk) = self.get_word_vec(wid, sid) {
                    let s = sp.score_local(vk);
                    if s > 0.0 {
                        matched_idf += w_idf;
                        active_sum += s;
                        matched_cnt += 1;
                    }
                }
            }
            if matched_cnt == 0 {
                continue;
            }
            let cov = matched_idf / total_idf;
            let active_mean = active_sum / (matched_cnt as f64);
            let and_score = if matched_cnt == token_ids.len() {
                active_mean
            } else {
                active_mean * cov.powf(1.65)
            };
            let concise = 1.0 / (1.0 + 0.012 * (sp.members.len().saturating_sub(6) as f64));
            let final_s = and_score * concise;
            if final_s >= min_conf {
                hits.push(RecallHit {
                    space_id: sid,
                    score: final_s,
                    matched: matched_cnt,
                });
            }
        }
        hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_k);
        hits
    }

    /// Organ 2: Zero-Softmax Local ReLU^2 QK alignment between token IDs and a space.
    pub fn local_qk_alignment(&self, token_ids: &[u32], sid: u32) -> f64 {
        let sp = &self.spaces[sid as usize];
        let mut q_set: FxHashMap<u32, f64> = FxHashMap::default();
        let mut q_sq = 0.0;
        for &wid in token_ids {
            let idf = self.idf(wid);
            if q_set.insert(wid, idf).is_none() {
                q_sq += idf * idf;
            }
        }
        let q_norm = q_sq.sqrt() + 1e-12;
        let mut dot = 0.0;
        let mut k_sq = 0.0;
        for &w in &sp.members {
            if let Some(vk) = self.get_word_vec(w, sid) {
                let sc = sp.score_local(vk);
                if sc <= 0.0 {
                    continue;
                }
                let kw = sc * self.idf(w);
                k_sq += kw * kw;
                if let Some(&q_idf) = q_set.get(&w) {
                    dot += (q_idf / q_norm) * kw;
                }
            }
        }
        if k_sq <= 1e-12 || dot <= 0.0 {
            return 0.0;
        }
        let c = dot / k_sq.sqrt();
        c * c
    }

    /// Real-time streaming online learning (1 item at a time, auto-merge + gated 3x6->3x9->3x15 growth!).
    pub fn learn_stream_item(
        &mut self,
        token_ids: &[u32],
        name: String,
        provenance: String,
        merge_threshold: f64,
        crowding_ratio: usize,
        max_in_dim: usize,
    ) -> LearnResult {
        self.learn_stream_item_checked(
            token_ids,
            name,
            provenance,
            merge_threshold,
            crowding_ratio,
            max_in_dim,
            |_| false,
        )
    }

    /// Streaming online learning with Door-1 V-conflict splitting: skips any overlapping
    /// candidate space where `conflicts_with(space_id)` holds, splitting into a fresh 3x6
    /// fact room whenever all overlapping rooms conflict!
    pub fn learn_stream_item_checked(
        &mut self,
        token_ids: &[u32],
        name: String,
        provenance: String,
        merge_threshold: f64,
        crowding_ratio: usize,
        max_in_dim: usize,
        mut conflicts_with: impl FnMut(u32) -> bool,
    ) -> LearnResult {
        if token_ids.is_empty() {
            return LearnResult { space_id: 0, merged: false, upgraded: false, new_words: 0 };
        }
        if merge_threshold > 0.0 && !self.spaces.is_empty() {
            let hits = self.recall_candidates(token_ids, 6, merge_threshold);
            if let Some(h) = hits.into_iter().find(|h| !conflicts_with(h.space_id)) {
                let sid = h.space_id;
                let dim_before = self.spaces[sid as usize].in_dim();
                self.spaces[sid as usize].hit_count += 1;

                // Compute mean 3D direction of known tokens in this space
                let mut y_acc = [0.0; 3];
                let mut k_cnt = 0usize;
                for &wid in token_ids {
                    if let Some(vk) = self.get_word_vec(wid, sid) {
                        let y = self.spaces[sid as usize].project_local(vk);
                        y_acc[0] += y[0];
                        y_acc[1] += y[1];
                        y_acc[2] += y[2];
                        k_cnt += 1;
                    }
                }
                let y_target = if k_cnt > 0 && norm3(y_acc) > 1e-6 {
                    unit3(y_acc)
                } else {
                    self.spaces[sid as usize].center
                };

                let mut added = 0usize;
                for &wid in token_ids {
                    if self.spaces[sid as usize].member_set.contains(&wid) {
                        continue;
                    }
                    let (n_mem, cur_dim, has_ext) = {
                        let sp = &self.spaces[sid as usize];
                        (sp.members.len(), sp.in_dim(), !sp.ext_blocks.is_empty())
                    };
                    if n_mem >= crowding_ratio * cur_dim && cur_dim < max_in_dim {
                        self.grow_space_3d(sid);
                    }
                    if !self.spaces[sid as usize].ext_blocks.is_empty() || has_ext {
                        self.add_word_via_growth(sid, wid, y_target);
                    } else {
                        let v6 = mat6x3_mul_vec3(&self.spaces[sid as usize].m0_pinv, y_target);
                        self.set_word_vec(wid, sid, v6.to_vec());
                        let sp = &mut self.spaces[sid as usize];
                        if sp.member_set.insert(wid) {
                            sp.members.push(wid);
                        }
                    }
                    added += 1;
                }
                let upgraded = self.spaces[sid as usize].in_dim() > dim_before;
                return LearnResult { space_id: sid, merged: true, upgraded, new_words: added };
            }
        }

        let sid = self.add_space(name, provenance, token_ids);
        let dim_before = self.spaces[sid as usize].in_dim();
        if self.spaces[sid as usize].members.len() > crowding_ratio * dim_before && dim_before < max_in_dim {
            self.grow_space_3d(sid);
        }
        LearnResult {
            space_id: sid,
            merged: false,
            upgraded: self.spaces[sid as usize].in_dim() > dim_before,
            new_words: token_ids.len(),
        }
    }

    /// Encode any document/query into sparse multi-space 3D coordinates for SQLite RAG!
    pub fn encode_concept_signature(&self, token_ids: &[u32], top_k: usize, min_conf: f64) -> Vec<SpaceCoord> {
        let hits = self.recall_candidates(token_ids, (top_k * 2).max(10), min_conf);
        if hits.is_empty() {
            return Vec::new();
        }
        let mut raw: Vec<(u32, f64, f64, [f64; 3])> = Vec::with_capacity(hits.len());
        for h in hits {
            let sp = &self.spaces[h.space_id as usize];
            let mut y_acc = [0.0; 3];
            let mut w_acc = 0.0;
            for &wid in token_ids {
                if let Some(vk) = self.get_word_vec(wid, h.space_id) {
                    let sc = sp.score_local(vk);
                    if sc <= 0.0 {
                        continue;
                    }
                    let y = unit3(sp.project_local(vk));
                    let wt = sc * self.idf(wid);
                    y_acc[0] += y[0] * wt;
                    y_acc[1] += y[1] * wt;
                    y_acc[2] += y[2] * wt;
                    w_acc += wt;
                }
            }
            let y_unit = if w_acc > 1e-9 && norm3(y_acc) > 1e-6 {
                unit3(y_acc)
            } else {
                sp.center
            };
            let qk = self.local_qk_alignment(token_ids, h.space_id);
            let rw = h.score * (0.35 + 2.0 * qk);
            raw.push((h.space_id, rw, qk, y_unit));
        }
        raw.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        raw.truncate(top_k);
        let norm_w = raw.iter().map(|x| x.1 * x.1).sum::<f64>().sqrt() + 1e-12;
        raw.into_iter()
            .map(|(sid, rw, qk, y3d)| SpaceCoord {
                space_id: sid,
                weight: rw / norm_w,
                qk_share: qk,
                y3d,
                source: "direct",
            })
            .collect()
    }

    /// Zero-Hardcoding 1-Hop Shared-Anchor SO(3) Cross-Space Transfer!
    pub fn infer_cross_space_so3(&self, token_ids: &[u32]) -> Vec<BridgeInference> {
        if token_ids.len() < 2 {
            return Vec::new();
        }
        let mut cand_w: FxHashMap<u32, f64> = FxHashMap::default();
        for &wid in token_ids {
            let idf = self.idf(wid);
            for &(sid, _) in &self.word_neurons[wid as usize] {
                *cand_w.entry(sid).or_insert(0.0) += idf;
            }
        }
        let mut targets: Vec<(u32, f64)> = cand_w.into_iter().collect();
        targets.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        targets.truncate(50);

        let n_sp = self.spaces.len().max(1);
        let max_anc_df = (n_sp / 400).max(25);
        let mut out = Vec::new();

        for (dst_sid, _) in targets {
            let sp_dst = &self.spaces[dst_sid as usize];
            let mut present = Vec::new();
            let mut missing = Vec::new();
            for &wid in token_ids {
                if let Some(vk) = self.get_word_vec(wid, dst_sid) {
                    if sp_dst.score_local(vk) > 0.0 {
                        present.push(wid);
                        continue;
                    }
                }
                if !self.word_neurons[wid as usize].is_empty() {
                    missing.push(wid);
                }
            }
            if present.is_empty() || missing.is_empty() {
                continue;
            }
            let mw = missing[0];
            for &(src_sid, ref vk_mw) in self.word_neurons[mw as usize].iter().take(25) {
                if src_sid == dst_sid {
                    continue;
                }
                let sp_src = &self.spaces[src_sid as usize];
                let src_sc = sp_src.score_local(vk_mw);
                if src_sc <= 0.1 {
                    continue;
                }
                // Find highest-IDF shared anchor between src_sid and dst_sid
                let mut best_anc: Option<(u32, f64)> = None;
                for &aw in &sp_src.members {
                    if sp_dst.member_set.contains(&aw) && self.word_neurons[aw as usize].len() <= max_anc_df {
                        let aidf = self.idf(aw);
                        if best_anc.map(|(_, bi)| aidf > bi).unwrap_or(true) {
                            best_anc = Some((aw, aidf));
                        }
                    }
                }
                if let Some((anc_id, _)) = best_anc {
                    let u_anc = unit3(sp_src.project_local(self.get_word_vec(anc_id, src_sid).unwrap()));
                    let v_anc = unit3(sp_dst.project_local(self.get_word_vec(anc_id, dst_sid).unwrap()));
                    let r_mat = align_so3_single(u_anc, v_anc);
                    let u_mw = unit3(sp_src.project_local(vk_mw));
                    let y_hat = unit3(mat3x3_mul_vec3(&r_mat, u_mw));
                    let dst_cos = dot3(y_hat, sp_dst.center).max(0.0);
                    let joint = src_sc * dst_cos;
                    if joint >= 0.45 {
                        out.push(BridgeInference {
                            target_space_id: dst_sid,
                            src_space_id: src_sid,
                            missing_word: self.id_to_word[mw as usize].clone(),
                            anchor_word: self.id_to_word[anc_id as usize].clone(),
                            projected_3d: y_hat,
                            joint_score: joint,
                            bridge_desc: format!(
                                "{} --({})--> {}",
                                sp_src.name, self.id_to_word[anc_id as usize], sp_dst.name
                            ),
                        });
                    }
                }
            }
        }
        out.sort_unstable_by(|a, b| b.joint_score.total_cmp(&a.joint_score));
        out.truncate(3);
        out
    }

    pub fn total_weight_bytes_f32(&self) -> usize {
        self.spaces.iter().map(|s| s.weight_bytes_f32()).sum()
    }

    /// Admit an OOV word into an existing space via closed-form M^+ or gated +3D block (0.0000000000 drift on old words!).
    pub fn admit_oov_word_into_space(
        &mut self,
        wid: u32,
        known_ids: &[u32],
        sid: u32,
        crowding_ratio: usize,
        max_in_dim: usize,
    ) -> bool {
        if (sid as usize) >= self.spaces.len() || self.spaces[sid as usize].member_set.contains(&wid) {
            return false;
        }
        let mut y_acc = [0.0; 3];
        let mut cnt = 0usize;
        for &kw in known_ids {
            if let Some(vk) = self.get_word_vec(kw, sid) {
                let y = self.spaces[sid as usize].project_local(vk);
                y_acc[0] += y[0];
                y_acc[1] += y[1];
                y_acc[2] += y[2];
                cnt += 1;
            }
        }
        let y_target = if cnt > 0 && norm3(y_acc) > 1e-6 {
            unit3(y_acc)
        } else {
            self.spaces[sid as usize].center
        };
        let (n_mem, cur_dim) = {
            let sp = &self.spaces[sid as usize];
            (sp.members.len(), sp.in_dim())
        };
        if n_mem >= crowding_ratio * cur_dim && cur_dim < max_in_dim {
            self.grow_space_3d(sid);
        }
        if !self.spaces[sid as usize].ext_blocks.is_empty() {
            self.add_word_via_growth(sid, wid, y_target);
        } else {
            let v6 = mat6x3_mul_vec3(&self.spaces[sid as usize].m0_pinv, y_target);
            self.set_word_vec(wid, sid, v6.to_vec());
            let sp = &mut self.spaces[sid as usize];
            if sp.member_set.insert(wid) {
                sp.members.push(wid);
            }
        }
        true
    }

    /// Exact projection audit snapshot for bit-exact 0.0000000000 forgetting verification!
    pub fn snapshot_word_projections(&self, sid: u32) -> Vec<(u32, [f64; 3])> {
        let Some(sp) = self.spaces.get(sid as usize) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(sp.members.len());
        for &wid in &sp.members {
            if let Some(vk) = self.get_word_vec(wid, sid) {
                out.push((wid, sp.project_local(vk)));
            }
        }
        out
    }

    pub fn max_projection_drift(&self, sid: u32, snap: &[(u32, [f64; 3])]) -> f64 {
        let Some(sp) = self.spaces.get(sid as usize) else {
            return f64::INFINITY;
        };
        let mut max_d = 0.0f64;
        for &(wid, old_y) in snap {
            if let Some(vk) = self.get_word_vec(wid, sid) {
                let new_y = sp.project_local(vk);
                let d = ((new_y[0] - old_y[0]).powi(2)
                    + (new_y[1] - old_y[1]).powi(2)
                    + (new_y[2] - old_y[2]).powi(2))
                .sqrt();
                if d > max_d {
                    max_d = d;
                }
            } else {
                return f64::INFINITY;
            }
        }
        max_d
    }

    pub fn dim_histogram(&self) -> FxHashMap<String, usize> {
        let mut h = FxHashMap::default();
        for sp in &self.spaces {
            *h.entry(sp.dim_label()).or_insert(0) += 1;
        }
        h
    }
}
