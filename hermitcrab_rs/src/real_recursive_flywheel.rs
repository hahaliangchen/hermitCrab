//! Full-Scale 17.6k Real-Corpus Unsupervised Recursive Flywheel
//! ("零人工划房 + 零停用词表 + 积木 DP 分词 + 第1波剥虚词壳冻结 + 第2波无监督纯实义房 + 端到端 Loss 反传")
//!
//! Removes the VERY LAST scaffolding from the pure-3D architecture on 17,589 real Chinese
//! Grade 1–6 Chinese + Science + Baike QA + Everyday Commonsense sentences:
//! 1. **Large-Scale Dictionary-Free Block-Reuse DP Tokenizer (2-pass fast CPU)**:
//!    - Mines reusable 2–3 char CJK building blocks strictly by `(df >= 5) × internal PMI ×
//!      bidirectional Shannon boundary entropy (min_ent >= 1.25 bits)`, then runs global DP
//!      segmentation across all 17,589 sentences.
//!    - Eliminates broken fragments (`的学`, `们可`, `还可`, `的时`, `里都`, `来了解->来了`) at the root!
//! 2. **Wave-1 Shell Peeling (Automatic High-Frequency Syntactic Shell Discovery & Freeze)**:
//!    - Automatically clusters the highest-DF syntactic shell words (pronouns, connectors,
//!      modals, generic adverbs/verbs) by left-1/right-1 frame similarity into compact anonymous
//!      Wave-1 3D shell rooms (`W1#0..W1#K1`), trains them via end-to-end backprop, FREEZES them
//!      (bit-exact 0-drift snapshot!), and RESETS `81x81` to 0.0!
//! 3. **Wave-2 Unsupervised Pure-Content Room Discovery (Zero Hardcoded Word Lists!)**:
//!    - Excludes words absorbed by the Wave-1 shell, ranks remaining unknown words purely by
//!      Hippocampus room-neighborhood topic specificity (`conc(w) * idf(w)`), and clusters them
//!      unsupervised into up to 18 anonymous pure-content 3D rooms (`W2#0..W2#K2`)!
//! 4. **Wave-2 Joint End-to-End Backprop Loss on 52 KB `81x81` Workbench**:
//!    - Every Wave-2 word vector `v(w) ∈ S²` starts 100% RANDOM; Wave-1 frozen rooms act strictly
//!      as read-only scaffolds (`attn = 0.0`, 0 bits drifted!).
//!    - Transformer-style masked-room contrastive backprop jointly trains `W[dst, src]`, `b_dst`,
//!      and ALL Wave-2 word vectors `v(w)`, while Group-L1 naturally quiets noisy shell blocks and
//!      carves bright real-world cross-room `3x3` highways!
//!    - Destroys `81x81` and audits real 1–2 hop cross-room reasoning traces on elementary probes!

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::error::Error;
use std::time::Instant;

use crate::math3d::{
    align_so3_single, dot3, mat3x3_mul_mat3x3, mat3x3_mul_vec3, mat3x3_transpose, rodrigues_so3,
    unit3, FastRng,
};
use crate::real_speech_pipeline::load_pure_grade1_to_6_textbooks;
use crate::relation_inference_sim::Highway3x3;
use crate::school_grade1::{add3, is_cjk, scale3, sub3};

pub(crate) mod self_explanation;

/// Dynamically sized `(active_slots * 3) × (active_slots * 3)` learning workbench
/// (B68: replaces the legacy fixed `27`-slot / `81×81` matrix with zero hardcoded cap).
pub(self) struct DynamicWorkbench {
    pub(self) weights: Vec<Vec<f64>>,
    pub(self) active_slots: usize,
    pub(self) step: usize,
}

impl DynamicWorkbench {
    pub(self) fn new(active_slots: usize) -> Self {
        let dim = active_slots * 3;
        Self {
            weights: vec![vec![0.0; dim]; dim],
            active_slots,
            step: 0,
        }
    }

    pub(self) fn reset(&mut self) {
        for row in &mut self.weights {
            row.fill(0.0);
        }
        self.step = 0;
    }

    pub(self) fn slice_3x3(&self, dst_slot: usize, src_slot: usize) -> [[f64; 3]; 3] {
        let mut block = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                block[r][c] = self.weights[dst_slot * 3 + r][src_slot * 3 + c];
            }
        }
        block
    }

    pub(self) fn block_norm(&self, dst_slot: usize, src_slot: usize) -> f64 {
        let mut sum = 0.0;
        for r in 0..3 {
            for c in 0..3 {
                let v = self.weights[dst_slot * 3 + r][src_slot * 3 + c];
                sum += v * v;
            }
        }
        sum.sqrt()
    }

    fn predict_slot(&self, h: &[f64], dst_slot: usize) -> [f64; 3] {
        let mut out = [0.0; 3];
        for src in 0..self.active_slots {
            if src == dst_slot {
                continue;
            }
            let sx = h[src * 3];
            let sy = h[src * 3 + 1];
            let sz = h[src * 3 + 2];
            if sx == 0.0 && sy == 0.0 && sz == 0.0 {
                continue;
            }
            for r in 0..3 {
                let row = dst_slot * 3 + r;
                out[r] += self.weights[row][src * 3] * sx
                    + self.weights[row][src * 3 + 1] * sy
                    + self.weights[row][src * 3 + 2] * sz;
            }
        }
        out
    }

    pub(self) fn train_frame_with_attention(
        &mut self,
        h: &[f64],
        active: &[usize],
        slot_attention: &[f64],
        lr: f64,
        group_l1: f64,
        include_absent_targets: bool,
    ) {
        debug_assert_eq!(h.len(), self.active_slots * 3);
        if active.is_empty() {
            return;
        }
        let active_set: BTreeSet<usize> = active.iter().copied().collect();
        let targets: Vec<usize> = if include_absent_targets {
            (0..self.active_slots).collect()
        } else {
            active.to_vec()
        };
        for dst in targets {
            let attn = slot_attention.get(dst).copied().unwrap_or(1.0);
            if attn <= 1e-9 {
                continue;
            }
            let target = [h[dst * 3], h[dst * 3 + 1], h[dst * 3 + 2]];
            let pred = self.predict_slot(h, dst);
            if norm3(pred) < 1e-12 && !active_set.contains(&dst) {
                continue;
            }
            let err = sub3(pred, target);
            let eff_lr = attn
                * if active_set.contains(&dst) {
                    lr
                } else {
                    lr * 0.35
                };
            for &src in active {
                if src == dst {
                    continue;
                }
                let x = [h[src * 3], h[src * 3 + 1], h[src * 3 + 2]];
                for r in 0..3 {
                    let row = dst * 3 + r;
                    for c in 0..3 {
                        self.weights[row][src * 3 + c] -= eff_lr * err[r] * x[c];
                    }
                }
            }
        }
        if group_l1 > 0.0 {
            for dst in 0..self.active_slots {
                if slot_attention.get(dst).copied().unwrap_or(1.0) <= 1e-9 {
                    continue;
                }
                for src in 0..self.active_slots {
                    if dst == src {
                        continue;
                    }
                    let bn = self.block_norm(dst, src);
                    if bn <= group_l1 {
                        for r in 0..3 {
                            for c in 0..3 {
                                self.weights[dst * 3 + r][src * 3 + c] = 0.0;
                            }
                        }
                    } else {
                        let shrink = (bn - group_l1) / bn;
                        for r in 0..3 {
                            for c in 0..3 {
                                self.weights[dst * 3 + r][src * 3 + c] *= shrink;
                            }
                        }
                    }
                }
            }
        }
        self.step += 1;
    }

    pub(self) fn excavate_blocks(
        &self,
        norm_threshold: f64,
    ) -> (Vec<(usize, usize, f64, [[f64; 3]; 3])>, Vec<Vec<usize>>) {
        let mut edges = Vec::new();
        let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for dst in 0..self.active_slots {
            for src in 0..self.active_slots {
                if dst == src {
                    continue;
                }
                let bn = self.block_norm(dst, src);
                if bn >= norm_threshold {
                    edges.push((dst, src, bn, self.slice_3x3(dst, src)));
                    adj.entry(dst).or_default().insert(src);
                    adj.entry(src).or_default().insert(dst);
                }
            }
        }
        edges.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let mut visited = BTreeSet::new();
        let mut components = Vec::new();
        for &start in adj.keys() {
            if visited.contains(&start) {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            visited.insert(start);
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                comp.push(u);
                if let Some(nbrs) = adj.get(&u) {
                    for &v in nbrs {
                        if visited.insert(v) {
                            q.push_back(v);
                        }
                    }
                }
            }
            comp.sort();
            components.push(comp);
        }
        components.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        (edges, components)
    }
}

// One item per occurrence. Routing to a room does not merge values or
// discard other words. Positional rotations are orthogonal, so the inverse
// in the backward pass is the transpose.
struct Occurrence {
    word: String,
    tags: Vec<usize>,
    rotation: [[f64; 3]; 3],
}

impl Occurrence {
    fn isolated(word: &str, tag: usize) -> Self {
        Self {
            word: word.to_owned(),
            tags: vec![tag],
            rotation: rodrigues_so3([0.0, 0.0, 1.0], 0.0),
        }
    }
}

fn room_index(rooms: &[RealRoom3D]) -> HashMap<String, Vec<usize>> {
    let mut index = HashMap::<String, Vec<usize>>::new();
    for (id, room) in rooms.iter().enumerate() {
        for word in &room.members {
            index.entry(word.clone()).or_default().push(id);
        }
    }
    index
}

fn ordered_frame(
    words: &[String],
    index: &HashMap<String, Vec<usize>>,
    addresses: &HashMap<String, [f64; 3]>,
) -> Vec<Occurrence> {
    // Local causal QK over lexical addresses includes unclassified tokens.
    // Transport each learned tag into its occurrence's context independently.
    const LOCAL_CONTEXT_WINDOW: usize = 27;
    let mut frame = Vec::with_capacity(words.len());
    for (i, word) in words.iter().enumerate() {
        let q = addresses[word];
        let mut context = q;
        let start = (i + 1).saturating_sub(LOCAL_CONTEXT_WINDOW);
        for (j, other) in words[start..i].iter().enumerate() {
            let rotation = rodrigues_so3([0.0, 0.0, 1.0], (i - start - j) as f64);
            // Masked room words must never leak through the context of a later source.
            if index.contains_key(other) {
                continue;
            }
            let key = mat3x3_mul_vec3(&rotation, addresses[other]);
            context = add3(context, scale3(key, relu2(dot3(q, key))));
        }
        frame.push(Occurrence {
            word: word.clone(),
            tags: index.get(word).cloned().unwrap_or_default(),
            rotation: mat3x3_mul_mat3x3(
                &rodrigues_so3([0.0, 0.0, 1.0], i as f64 / LOCAL_CONTEXT_WINDOW as f64),
                &align_so3_single(q, context),
            ),
        });
    }
    frame
}

fn learning_frames(
    corpus: &[Vec<usize>],
    vocab: &[String],
    index: &HashMap<String, Vec<usize>>,
    addresses: &HashMap<String, [f64; 3]>,
    first_trainable: usize,
) -> Vec<Vec<Occurrence>> {
    corpus
        .iter()
        .filter_map(|ids| {
            let words: Vec<_> = ids.iter().map(|&id| vocab[id].clone()).collect();
            let frame = ordered_frame(&words, index, addresses);
            let mut slots = frame.iter().flat_map(|t| t.tags.iter().copied());
            let first = slots.next()?;
            let mut different = false;
            let mut trainable = first >= first_trainable;
            for slot in slots {
                different |= slot != first;
                trainable |= slot >= first_trainable;
            }
            (different && trainable).then_some(frame)
        })
        .collect()
}
fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn relu2(x: f64) -> f64 {
    let r = x.max(0.0);
    r * r
}

fn rand_unit3(rng: &mut FastRng) -> [f64; 3] {
    loop {
        let x = rng.next_f64() * 2.0 - 1.0;
        let y = rng.next_f64() * 2.0 - 1.0;
        let z = rng.next_f64() * 2.0 - 1.0;
        let n = (x * x + y * y + z * z).sqrt();
        if n > 0.15 {
            return [x / n, y / n, z / n];
        }
    }
}

fn shannon_entropy_chars(counts: &HashMap<char, usize>) -> f64 {
    let total: usize = counts.values().sum();
    if total == 0 {
        return 0.0;
    }
    let t = total as f64;
    let mut h = 0.0;
    for &c in counts.values() {
        let p = c as f64 / t;
        if p > 0.0 {
            h -= p * p.log2();
        }
    }
    h
}

/// Fast 2-pass dictionary-free Block-Reuse DP Tokenizer engineered for 17.6k+ real Chinese sentences.
pub struct LargeBlockReuseTokenizer {
    pub block_scores: HashMap<String, f64>,
    max_len: usize,
}

impl LargeBlockReuseTokenizer {
    pub fn learn_from_real_corpus(sentences: &[String]) -> Self {
        let mut char_tf: HashMap<char, usize> = HashMap::new();
        let mut gram_tf: HashMap<String, usize> = HashMap::new();
        let mut gram_df: HashMap<String, usize> = HashMap::new();
        let mut total_cjk = 0usize;

        // Pass 1: count 1-char tf and 2..=3 char tf & df
        for sent in sentences {
            let chars: Vec<char> = sent.chars().collect();
            let mut seen_sent: HashSet<String> = HashSet::new();
            for i in 0..chars.len() {
                if !is_cjk(chars[i]) {
                    continue;
                }
                total_cjk += 1;
                *char_tf.entry(chars[i]).or_default() += 1;
                if i + 2 <= chars.len() && is_cjk(chars[i + 1]) {
                    let g2: String = chars[i..(i + 2)].iter().collect();
                    *gram_tf.entry(g2.clone()).or_default() += 1;
                    if seen_sent.insert(g2.clone()) {
                        *gram_df.entry(g2).or_default() += 1;
                    }
                    if i + 3 <= chars.len() && is_cjk(chars[i + 2]) {
                        let g3: String = chars[i..(i + 3)].iter().collect();
                        *gram_tf.entry(g3.clone()).or_default() += 1;
                        if seen_sent.insert(g3.clone()) {
                            *gram_df.entry(g3).or_default() += 1;
                        }
                    }
                }
            }
        }

        // Pre-filter candidates by df >= 5 and strong internal PMI before measuring boundary entropy!
        let tot = (total_cjk.max(1)) as f64;
        let mut pmi_pass: HashMap<String, f64> = HashMap::new();
        for (g, &tf) in &gram_tf {
            let df = gram_df.get(g).copied().unwrap_or(0);
            if df < 5 || tf < 5 {
                continue;
            }
            let cs: Vec<char> = g.chars().collect();
            let p_g = (tf as f64) / tot;
            let min_pmi = if cs.len() == 2 {
                let pa = (char_tf.get(&cs[0]).copied().unwrap_or(1) as f64) / tot;
                let pb = (char_tf.get(&cs[1]).copied().unwrap_or(1) as f64) / tot;
                (p_g / (pa * pb)).ln()
            } else {
                // Min PMI across both binary splits `a+bc` and `ab+c`
                let g_ab: String = cs[0..2].iter().collect();
                let g_bc: String = cs[1..3].iter().collect();
                let pa = (char_tf.get(&cs[0]).copied().unwrap_or(1) as f64) / tot;
                let pc = (char_tf.get(&cs[2]).copied().unwrap_or(1) as f64) / tot;
                let pab = (gram_tf.get(&g_ab).copied().unwrap_or(1) as f64) / tot;
                let pbc = (gram_tf.get(&g_bc).copied().unwrap_or(1) as f64) / tot;
                let p1 = (p_g / (pa * pbc)).ln();
                let p2 = (p_g / (pab * pc)).ln();
                p1.min(p2)
            };
            if (cs.len() == 2 && min_pmi >= 1.65) || (cs.len() == 3 && min_pmi >= 2.65) {
                pmi_pass.insert(g.clone(), min_pmi);
            }
        }

        // Pass 2: collect left/right character branching entropy ONLY for PMI-passing candidates!
        let mut left_ctx: HashMap<String, HashMap<char, usize>> = HashMap::new();
        let mut right_ctx: HashMap<String, HashMap<char, usize>> = HashMap::new();
        for sent in sentences {
            let chars: Vec<char> = sent.chars().collect();
            for i in 0..chars.len() {
                if !is_cjk(chars[i]) {
                    continue;
                }
                let lch = if i > 0 { chars[i - 1] } else { '^' };
                for len in 2..=3 {
                    if i + len > chars.len() || !chars[i..(i + len)].iter().all(|&c| is_cjk(c)) {
                        break;
                    }
                    let g: String = chars[i..(i + len)].iter().collect();
                    if pmi_pass.contains_key(&g) {
                        let rch = if i + len < chars.len() {
                            chars[i + len]
                        } else {
                            '$'
                        };
                        *left_ctx.entry(g.clone()).or_default().entry(lch).or_default() += 1;
                        *right_ctx.entry(g).or_default().entry(rch).or_default() += 1;
                    }
                }
            }
        }

        let mut block_scores: HashMap<String, f64> = HashMap::new();
        for (g, min_pmi) in pmi_pass {
            let glen = g.chars().count();
            let hl = left_ctx.get(&g).map(shannon_entropy_chars).unwrap_or(0.0);
            let hr = right_ctx.get(&g).map(shannon_entropy_chars).unwrap_or(0.0);
            let min_ent = hl.min(hr);
            let ent_floor = if glen == 2 { 1.25 } else { 1.50 };
            if min_ent < ent_floor {
                continue;
            }
            let df = gram_df.get(&g).copied().unwrap_or(1) as f64;
            let len_scale = if glen == 2 { 1.0 } else { 2.05 };
            let score = df.ln_1p() * (0.4 + min_ent) * min_pmi.clamp(1.0, 5.5) * len_scale;
            block_scores.insert(g, score);
        }

        Self {
            block_scores,
            max_len: 3,
        }
    }

    pub fn segment(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if !is_cjk(chars[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() && is_cjk(chars[i]) {
                i += 1;
            }
            let span = &chars[start..i];
            let m = span.len();
            let mut dp = vec![f64::NEG_INFINITY; m + 1];
            let mut back = vec![1usize; m + 1];
            dp[0] = 0.0;
            for pos in 1..=m {
                dp[pos] = dp[pos - 1] + 0.05;
                back[pos] = 1;
                for len in 2..=self.max_len.min(pos) {
                    let sub: String = span[(pos - len)..pos].iter().collect();
                    if let Some(&sc) = self.block_scores.get(&sub) {
                        let cand = dp[pos - len] + sc;
                        if cand > dp[pos] {
                            dp[pos] = cand;
                            back[pos] = len;
                        }
                    }
                }
            }
            let mut segs = Vec::new();
            let mut cur = m;
            while cur > 0 {
                let len = back[cur];
                segs.push(span[(cur - len)..cur].iter().collect());
                cur -= len;
            }
            segs.reverse();
            out.extend(segs);
        }
        out
    }
}

fn normalize_map(m: &mut HashMap<usize, f64>) {
    let norm = m.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in m.values_mut() {
            *v /= norm;
        }
    }
}

fn cosine_map(a: &HashMap<usize, f64>, b: &HashMap<usize, f64>) -> f64 {
    if a.len() > b.len() {
        return cosine_map(b, a);
    }
    let mut sum = 0.0;
    for (k, va) in a {
        if let Some(vb) = b.get(k) {
            sum += va * vb;
        }
    }
    sum
}

/// Generic mutual-kNN unsupervised room clustering helper (ZERO hardcoded Chinese word lists!).
fn cluster_candidate_words(
    sent_ids: &[Vec<usize>],
    id_to_tok: &[String],
    df: &[usize],
    n_sents: usize,
    edge_id: usize,
    candidates: &[usize],
    frame_weight: f64,
    topic_weight: f64,
    sim_threshold: f64,
    max_rooms: usize,
    max_members: usize,
) -> Vec<Vec<String>> {
    let n = candidates.len();
    if n < 4 {
        return Vec::new();
    }
    let mut tid_to_ci: HashMap<usize, usize> = HashMap::new();
    for (ci, &tid) in candidates.iter().enumerate() {
        tid_to_ci.insert(tid, ci);
    }

    let mut left_prof: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    let mut right_prof: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    let mut topic_prof: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];

    for ids in sent_ids {
        let len = ids.len();
        for i in 0..len {
            let Some(&ci) = tid_to_ci.get(&ids[i]) else {
                continue;
            };
            let l1 = if i > 0 { ids[i - 1] } else { edge_id };
            let r1 = if i + 1 < len { ids[i + 1] } else { edge_id };
            *left_prof[ci].entry(l1).or_default() += 1.0;
            *right_prof[ci].entry(r1).or_default() += 1.0;
            for (j, &other) in ids.iter().enumerate() {
                if j == i || other == edge_id {
                    continue;
                }
                if df[other] >= 6 && df[other] <= (n_sents / 6) && id_to_tok[other].chars().count() >= 2 {
                    *topic_prof[ci].entry(other).or_default() += 1.0;
                }
            }
        }
    }

    for ci in 0..n {
        for (k, v) in left_prof[ci].iter_mut() {
            let idf = if *k == edge_id {
                1.0
            } else {
                ((n_sents as f64) / (df[*k] as f64 + 10.0)).ln().clamp(0.5, 4.0)
            };
            *v = v.ln_1p() * idf;
        }
        for (k, v) in right_prof[ci].iter_mut() {
            let idf = if *k == edge_id {
                1.0
            } else {
                ((n_sents as f64) / (df[*k] as f64 + 10.0)).ln().clamp(0.5, 4.0)
            };
            *v = v.ln_1p() * idf;
        }
        for (k, v) in topic_prof[ci].iter_mut() {
            let idf = ((n_sents as f64) / (df[*k] as f64 + 5.0)).ln().clamp(0.5, 5.5);
            *v = v.ln_1p() * idf;
        }
        normalize_map(&mut left_prof[ci]);
        normalize_map(&mut right_prof[ci]);
        normalize_map(&mut topic_prof[ci]);
    }

    let mut sim_mat: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    let mut top_peers: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            let sf = 0.5 * (cosine_map(&left_prof[i], &left_prof[j]) + cosine_map(&right_prof[i], &right_prof[j]));
            let st = cosine_map(&topic_prof[i], &topic_prof[j]);
            let s = frame_weight * sf + topic_weight * st;
            if s > 0.08 {
                sim_mat[i][j] = s;
                sim_mat[j][i] = s;
                top_peers[i].push((j, s));
                top_peers[j].push((i, s));
            }
        }
    }
    for ps in &mut top_peers {
        ps.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ps.truncate(18);
    }

    let mut mutual: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        for &(j, s) in &top_peers[i] {
            if top_peers[j].iter().any(|&(k, _)| k == i) {
                mutual[i].push((j, s));
            }
        }
    }

    let mut seeds: Vec<(usize, f64)> = mutual
        .iter()
        .enumerate()
        .filter(|(_, ps)| ps.len() >= 3)
        .map(|(i, ps)| (i, ps.iter().take(6).map(|(_, s)| *s).sum::<f64>()))
        .collect();
    seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    let mut used_cnt = vec![0usize; n];
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for (seed, _) in seeds {
        if clusters.len() >= max_rooms {
            break;
        }
        if used_cnt[seed] >= 1 {
            continue;
        }
        let mut grp = vec![seed];
        let mut cands = mutual[seed].clone();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (j, _) in cands {
            if grp.len() >= max_members {
                break;
            }
            if used_cnt[j] >= 1 {
                continue;
            }
            let avg_sim = grp.iter().map(|&m| sim_mat[m][j]).sum::<f64>() / (grp.len() as f64);
            if avg_sim >= sim_threshold {
                grp.push(j);
            }
        }
        if grp.len() >= 4 {
            for &idx in &grp {
                used_cnt[idx] += 1;
            }
            clusters.push(grp);
        }
    }

    clusters
        .into_iter()
        .map(|grp| {
            grp.into_iter()
                .map(|ci| id_to_tok[candidates[ci]].clone())
                .collect()
        })
        .collect()
}

/// Pure-3D room whose member vectors start 100% RANDOM and learn purely by end-to-end backprop.
#[derive(Clone, Debug)]
struct RealRoom3D {
    name: String,
    frozen: bool,
    members: Vec<String>,
    vectors: BTreeMap<String, [f64; 3]>,
}

impl RealRoom3D {
    fn new_random(name: String, words: Vec<String>, rng: &mut FastRng) -> Self {
        let mut vectors = BTreeMap::new();
        for w in &words {
            vectors.insert(w.clone(), rand_unit3(rng));
        }
        Self {
            name,
            frozen: false,
            members: words,
            vectors,
        }
    }

    fn snapshot_bits(&self) -> Vec<(String, [u64; 3])> {
        self.vectors
            .iter()
            .map(|(w, v)| (w.clone(), [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]))
            .collect()
    }

    fn diff_bits(&self, snap: &[(String, [u64; 3])]) -> u32 {
        let mut max_flips = 0u32;
        for (w, old) in snap {
            let now = self.vectors[w];
            for k in 0..3 {
                max_flips = max_flips.max((now[k].to_bits() ^ old[k]).count_ones());
            }
        }
        max_flips
    }

    fn rank_members(&self, q: [f64; 3]) -> Vec<(String, f64, f64)> {
        let qn = norm3(q);
        let q_dir = if qn > 1e-8 { scale3(q, 1.0 / qn) } else { [0.0; 3] };
        let mut out: Vec<(String, f64, f64)> = self
            .members
            .iter()
            .map(|w| {
                let cos = dot3(q_dir, self.vectors[w]);
                (w.clone(), relu2(cos + 0.15), cos)
            })
            .collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        out
    }

    fn nonlinear_readout(&self, q: [f64; 3]) -> [f64; 3] {
        let qn = norm3(q);
        if qn < 0.08 {
            return q;
        }
        let q_dir = scale3(q, 1.0 / qn);
        let mut acc = [0.0; 3];
        let mut wsum = 0.0;
        for w in &self.members {
            let v = self.vectors[w];
            let a = relu2(dot3(q_dir, v));
            if a > 1e-6 {
                acc = add3(acc, scale3(v, a));
                wsum += a;
            }
        }
        if wsum > 1e-6 && norm3(acc) > 1e-6 {
            unit3(add3(scale3(unit3(acc), 0.65), scale3(q_dir, 0.35)))
        } else {
            q_dir
        }
    }
}

/// One end-to-end masked-room contrastive backprop step on a real segmented sentence.
fn backprop_real_sentence(
    rooms: &mut [RealRoom3D],
    wb: &mut DynamicWorkbench,
    biases: &mut [[f64; 3]],
    tokens: &[Occurrence],
    slot_attention: &[f64],
    lr_w: f64,
    lr_v: f64,
    group_l1: f64,
) -> f64 {
    let mut targets = BTreeMap::<usize, Vec<&str>>::new();
    let mut sources = Vec::new();
    for token in tokens {
        for &src in &token.tags {
            targets.entry(src).or_default().push(&token.word);
            let x = mat3x3_mul_vec3(&token.rotation, rooms[src].vectors[&token.word]);
            sources.push((src, token, x));
        }
    }
    if targets.len() < 2 {
        return 0.0;
    }
    let mut total_loss = 0.0;
    let margin = 0.65;
    let mut grad_v: BTreeMap<(usize, String), [f64; 3]> = BTreeMap::new();
    let mut grad_b: Vec<(usize, [f64; 3])> = Vec::new();
    let mut grad_w: Vec<(usize, usize, [[f64; 3]; 3])> = Vec::new();

    for (dst, pos_words) in &targets {
        let attn = slot_attention.get(*dst).copied().unwrap_or(1.0);
        if attn <= 1e-9 || rooms[*dst].frozen {
            continue;
        }
        let mut q_pred = biases[*dst];
        for &(src, token, x) in &sources {
            if token.tags.contains(dst) {
                continue;
            }
            q_pred = add3(q_pred, mat3x3_mul_vec3(&wb.slice_3x3(*dst, src), x));
        }
        let pos_set: HashSet<&str> = pos_words.iter().copied().collect();
        let neg_words: Vec<&String> = rooms[*dst]
            .members
            .iter()
            .filter(|w| !pos_set.contains(w.as_str()))
            .collect();

        let mut g_q = [0.0; 3];
        let n_pos = pos_words.len().max(1) as f64;

        for &pw in pos_words {
            let vp = rooms[*dst].vectors[pw];
            let sp = dot3(q_pred, vp);
            let ep = sp - 1.0;
            total_loss += 0.5 * ep * ep / n_pos;
            let cp = (ep / n_pos) * attn;
            g_q = add3(g_q, scale3(vp, cp));
            let gv_p = grad_v.entry((*dst, pw.to_owned())).or_insert([0.0; 3]);
            *gv_p = add3(*gv_p, scale3(q_pred, cp));

            if !neg_words.is_empty() {
                let inv_n = 1.0 / (neg_words.len() as f64 * n_pos);
                for &nw in &neg_words {
                    let vn = rooms[*dst].vectors[nw];
                    let sn = dot3(q_pred, vn);
                    let viol = sn - sp + margin;
                    if viol > 0.0 {
                        total_loss += 0.5 * viol * viol * inv_n;
                        let cm = viol * inv_n * attn * 1.25;
                        g_q = add3(g_q, scale3(sub3(vn, vp), cm));
                        let gv_n = grad_v.entry((*dst, nw.clone())).or_insert([0.0; 3]);
                        *gv_n = add3(*gv_n, scale3(q_pred, cm));
                        let gv_p2 = grad_v.entry((*dst, pw.to_owned())).or_insert([0.0; 3]);
                        *gv_p2 = add3(*gv_p2, scale3(q_pred, -cm));
                    }
                }
            }
        }

        // Gentle L2 regularization on prediction vector
        g_q = add3(g_q, scale3(q_pred, 0.02 * attn));
        grad_b.push((*dst, g_q));

        for &(src, token, x_src) in &sources {
            if token.tags.contains(dst) {
                continue;
            }
            let mut dw = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    dw[r][c] = g_q[r] * x_src[c];
                }
            }
            grad_w.push((*dst, src, dw));
            if !rooms[src].frozen {
                let gx = mat3x3_mul_vec3(&mat3x3_transpose(&wb.slice_3x3(*dst, src)), g_q);
                let grad = mat3x3_mul_vec3(&mat3x3_transpose(&token.rotation), gx);
                let gv = grad_v.entry((src, token.word.clone())).or_insert([0.0; 3]);
                *gv = add3(*gv, grad);
            }
        }
    }
    for (dst, src, dw) in grad_w {
        for r in 0..3 {
            for c in 0..3 {
                wb.weights[dst * 3 + r][src * 3 + c] -= lr_w * dw[r][c];
            }
        }
    }
    for (dst, gb) in grad_b {
        biases[dst] = sub3(biases[dst], scale3(gb, lr_w * 0.6));
    }
    for ((slot, w), gv) in grad_v {
        if !rooms[slot].frozen {
            let old = rooms[slot].vectors[&w];
            rooms[slot]
                .vectors
                .insert(w, unit3(sub3(old, scale3(gv, lr_v))));
        }
    }

    if group_l1 > 0.0 {
        for dst in targets.keys() {
            if slot_attention.get(*dst).copied().unwrap_or(1.0) <= 1e-9 || rooms[*dst].frozen {
                continue;
            }
            for src in 0..wb.active_slots {
                if src == *dst {
                    continue;
                }
                let bn = wb.block_norm(*dst, src);
                if bn <= group_l1 {
                    for r in 0..3 {
                        for c in 0..3 {
                            wb.weights[*dst * 3 + r][src * 3 + c] = 0.0;
                        }
                    }
                } else {
                    let shrink = (bn - group_l1) / bn;
                    for r in 0..3 {
                        for c in 0..3 {
                            wb.weights[*dst * 3 + r][src * 3 + c] *= shrink;
                        }
                    }
                }
            }
        }
    }
    wb.step += 1;
    total_loss
}
#[allow(dead_code)]
#[derive(Debug)]
pub struct RealFlywheelReport {
    pub corpus_sentences: usize,
    pub learned_blocks: usize,
    pub bad_fragments_survived: usize,
    pub dp_fixed_xuexi: bool,
    pub dp_fixed_liaojie: bool,
    pub wave1_shell_rooms: usize,
    pub wave2_content_rooms: usize,
    pub wave1_drift_bits: u32,
    pub shell_to_content_mean_norm: f64,
    pub content_to_content_mean_norm: f64,
    pub carved_content_edges: usize,
    pub probes_with_multihop: usize,
}

/// Runs the Full-Scale 17.6k Real-Corpus Unsupervised Recursive Flywheel Verification!
pub fn run_real_recursive_flywheel(verbose: bool) -> Result<RealFlywheelReport, Box<dyn Error>> {
    let t0 = Instant::now();
    let mut rng = FastRng::new(20261213);

    // =========================================================================
    // STAGE 1: Load 21 Grade 1–6 Real Textbooks + Dictionary-Free Block-Reuse DP Tokenizer
    // =========================================================================
    let corpus = load_pure_grade1_to_6_textbooks();
    let n_sents = corpus.len();
    let tok = LargeBlockReuseTokenizer::learn_from_real_corpus(&corpus);

    let bad_list = ["的学", "们可", "还可", "的时", "里都"];
    let bad_survived = bad_list
        .iter()
        .filter(|&&b| tok.block_scores.contains_key(b))
        .count();

    let probe_a = "妈妈每天都很关心孩子的学习。";
    let probe_b = "我们可以根据这些信息来了解该城市的情况。";
    let dp_a = tok.segment(probe_a);
    let dp_b = tok.segment(probe_b);
    let dp_fixed_xuexi = dp_a.iter().any(|w| w == "学习") && !dp_a.iter().any(|w| w == "的学");
    let dp_fixed_liaojie = dp_b.iter().any(|w| w == "了解") && !dp_b.iter().any(|w| w == "来了");

    // Segment all 17.6k sentences via DP tokenizer and build token IDs & empirical room stats
    let mut tok_to_id: HashMap<String, usize> = HashMap::new();
    let mut id_to_tok: Vec<String> = Vec::new();
    let mut df: Vec<usize> = Vec::new();
    let mut word_sents: Vec<Vec<usize>> = Vec::new();
    let mut sent_ids: Vec<Vec<usize>> = Vec::with_capacity(n_sents);

    for (sid, s) in corpus.iter().enumerate() {
        let segs = tok.segment(s);
        let mut ids = Vec::with_capacity(segs.len());
        let mut seen = HashSet::new();
        for w in segs {
            let tid = if let Some(&id) = tok_to_id.get(&w) {
                id
            } else {
                let id = id_to_tok.len();
                id_to_tok.push(w.clone());
                tok_to_id.insert(w, id);
                df.push(0);
                word_sents.push(Vec::new());
                id
            };
            ids.push(tid);
            if seen.insert(tid) {
                df[tid] += 1;
                word_sents[tid].push(sid);
            }
        }
        sent_ids.push(ids);
    }
    let edge_id = id_to_tok.len();

    // Compute purely unsupervised Hippocampus room-neighborhood topic specificity `conc(w) * idf(w)`
    // for every 2–3 char block with df >= 15 (ZERO stopword lists!)
    let mut word_conc: Vec<f64> = vec![0.0; id_to_tok.len()];
    let mut word_spec: Vec<f64> = vec![0.0; id_to_tok.len()];
    for tid in 0..id_to_tok.len() {
        if id_to_tok[tid].chars().count() < 2 || df[tid] < 15 {
            continue;
        }
        let sids = &word_sents[tid];
        let step = (sids.len() / 45).max(1);
        let mut sampled = 0usize;
        let mut nbr_cnt: HashMap<usize, usize> = HashMap::new();
        for &sid in sids.iter().step_by(step).take(45) {
            sampled += 1;
            let mut local_seen = HashSet::new();
            for &other in &sent_ids[sid] {
                if other != tid && id_to_tok[other].chars().count() >= 2 && df[other] >= 8 && local_seen.insert(other) {
                    *nbr_cnt.entry(other).or_default() += 1;
                }
            }
        }
        let mut counts: Vec<usize> = nbr_cnt.into_values().collect();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let top5: usize = counts.into_iter().take(5).sum();
        let conc = (top5 as f64) / (5.0 * (sampled as f64 + 6.0));
        let idf = ((n_sents as f64) / (df[tid] as f64 + 5.0)).ln().clamp(0.3, 6.0);
        word_conc[tid] = conc;
        word_spec[tid] = idf * (0.05 + 2.8 * conc);
    }

    // =========================================================================
    // STAGE 2: Wave-1 Automatic Shell Discovery & Freeze (High-DF Syntactic Shell)
    // =========================================================================
    // Select top-220 highest-DF multi-char words (naturally the high-frequency glue/shell layer!)
    let mut high_df_cands: Vec<usize> = (0..id_to_tok.len())
        .filter(|&tid| id_to_tok[tid].chars().count() >= 2 && df[tid] >= 35)
        .collect();
    high_df_cands.sort_by(|&a, &b| df[b].cmp(&df[a]).then(a.cmp(&b)));
    high_df_cands.truncate(220);

    // Cluster Wave-1 shell primarily by syntactic left/right frame similarity (0.75 frame + 0.25 topic)
    let wave1_groups = cluster_candidate_words(
        &sent_ids,
        &id_to_tok,
        &df,
        n_sents,
        edge_id,
        &high_df_cands,
        0.75,
        0.25,
        0.15,
        7,
        10,
    );

    // Track ALL words peeled off by Wave-1 shell (plus dispersed high-DF glue tokens)
    let mut wave1_claimed: HashSet<String> = HashSet::new();
    for g in &wave1_groups {
        for w in g {
            wave1_claimed.insert(w.clone());
        }
    }
    for &tid in &high_df_cands {
        if df[tid] >= 75 && word_conc[tid] < 0.13 {
            wave1_claimed.insert(id_to_tok[tid].clone());
        }
    }

    // Build Wave-1 frozen rooms with pure random init + Wave-1 end-to-end backprop on 81x81 -> FREEZE -> RESET!
    let mut rooms: Vec<RealRoom3D> = Vec::new();
    for (idx, grp) in wave1_groups.iter().enumerate() {
        rooms.push(RealRoom3D::new_random(
            format!("W1#{idx:02}(壳层)"),
            grp.clone(),
            &mut rng,
        ));
    }
    let n_w1 = rooms.len();

    let mut address_rng = FastRng::new(20261214);
    let mut addresses: HashMap<_, _> = id_to_tok
        .iter()
        .map(|w| (w.clone(), rand_unit3(&mut address_rng)))
        .collect();
    let mut w1_wb = DynamicWorkbench::new(n_w1.max(1));
    let mut w1_biases = vec![[0.0; 3]; n_w1];
    let w1_attn = vec![1.0; n_w1];
    let w1_frames = learning_frames(&sent_ids, &id_to_tok, &room_index(&rooms), &addresses, 0);
    for _ in 0..8 {
        for hits in w1_frames.iter().take(2500) {
            backprop_real_sentence(&mut rooms, &mut w1_wb, &mut w1_biases, hits, &w1_attn, 0.04, 0.05, 0.0005);
        }
    }

    // Freeze ALL Wave-1 rooms and capture bit-exact snapshots -> wipe 81x81!
    let mut w1_snaps = Vec::new();
    for r in &mut rooms {
        r.frozen = true;
        w1_snaps.push(r.snapshot_bits());
    }
    w1_wb.reset();
    drop(w1_wb);

    // =========================================================================
    // STAGE 3: Wave-2 Unsupervised Pure-Content Room Discovery (Peeling Off Wave-1!)
    // =========================================================================
    let mut content_cands: Vec<usize> = (0..id_to_tok.len())
        .filter(|&tid| {
            let w = &id_to_tok[tid];
            w.chars().count() >= 2
                && df[tid] >= 10
                && df[tid] <= 600
                && !wave1_claimed.contains(w)
                && word_conc[tid] >= 0.08
        })
        .collect();
    // Rank unknown words by unsupervised Topic Specificity (`conc * idf`)!
    content_cands.sort_by(|&a, &b| word_spec[b].total_cmp(&word_spec[a]).then(a.cmp(&b)));
    content_cands.truncate(550);

    let max_w2 = 18;
    // Cluster Wave-2 pure-content rooms with strong topic co-occurrence + syntactic coherence!
    let wave2_groups = cluster_candidate_words(
        &sent_ids,
        &id_to_tok,
        &df,
        n_sents,
        edge_id,
        &content_cands,
        0.30,
        0.70,
        0.14,
        max_w2,
        10,
    );

    for (idx, grp) in wave2_groups.iter().enumerate() {
        rooms.push(RealRoom3D::new_random(
            format!("W2#{idx:02}(实义)"),
            grp.clone(),
            &mut rng,
        ));
    }
    let total_slots = rooms.len();
    let n_w2 = total_slots - n_w1;

    // =========================================================================
    // STAGE 4: Wave-2 End-to-End Backprop on Reset 81x81 (W1=Read-Only Scaffold attn=0,
    //          W2=Full Random-Init Exploration attn=1 -> Destroy 81x81!)
    // =========================================================================
    let word_rooms = room_index(&rooms);
    let w2_frames = learning_frames(&sent_ids, &id_to_tok, &word_rooms, &addresses, n_w1);
    let mut wb2 = DynamicWorkbench::new(total_slots);
    let mut biases = vec![[0.0; 3]; total_slots];
    let mut slot_attention = vec![0.0; total_slots];
    for s in n_w1..total_slots {
        slot_attention[s] = 1.0; // Wave-1 = 0.0 (read-only scaffold), Wave-2 = 1.0 (full attention!)
    }

    let epochs = 26;
    let mut final_loss = 0.0;
    for ep in 0..epochs {
        let decay = 1.0 - 0.5 * (ep as f64 / epochs as f64);
        let lr_w = 0.055 * decay;
        let lr_v = 0.075 * decay;
        let mut ep_loss = 0.0;
        for hits in &w2_frames {
            ep_loss += backprop_real_sentence(
                &mut rooms,
                &mut wb2,
                &mut biases,
                hits,
                &slot_attention,
                lr_w,
                lr_v,
                0.00035,
            );
        }
        final_loss = ep_loss / (w2_frames.len().max(1) as f64);
    }

    // Verify 0-bit drift on ALL frozen Wave-1 shell rooms!
    let mut wave1_drift_bits = 0u32;
    for i in 0..n_w1 {
        wave1_drift_bits = wave1_drift_bits.max(rooms[i].diff_bits(&w1_snaps[i]));
    }

    // Audit Wave-1 shell -> Wave-2 content norms vs Wave-2 <-> Wave-2 content norms!
    let mut shell_norm_sum = 0.0;
    let mut shell_cnt = 0usize;
    for dst in n_w1..total_slots {
        for src in 0..n_w1 {
            shell_norm_sum += wb2.block_norm(dst, src);
            shell_cnt += 1;
        }
    }
    let shell_mean_norm = shell_norm_sum / (shell_cnt.max(1) as f64);

    let (carved_edges, _) = wb2.excavate_blocks(0.20);
    let mut carved_all_to_w2: BTreeMap<(usize, usize), (f64, Highway3x3)> = BTreeMap::new();
    let mut carved_content: BTreeMap<(usize, usize), (f64, Highway3x3)> = BTreeMap::new();
    let mut content_norm_sum = 0.0;
    for &(dst, src, bn, block) in &carved_edges {
        if dst >= n_w1 {
            let hw = Highway3x3 {
                src_room: src,
                dst_room: dst,
                w: block,
            };
            carved_all_to_w2.insert((dst, src), (bn, hw));
            if src >= n_w1 {
                carved_content.insert((dst, src), (bn, hw));
                content_norm_sum += bn;
            }
        }
    }
    let content_mean_norm = if carved_content.is_empty() {
        0.0
    } else {
        content_norm_sum / (carved_content.len() as f64)
    };

    // Freeze Wave-2 rooms and COMPLETELY DESTROY the 81x81 workbench!
    for r in &mut rooms {
        r.frozen = true;
    }
    drop(wb2);

    // =========================================================================
    // STAGE 5: Audit Real Multi-Hop Cross-Room Reasoning on Unsupervised 17.6k Graph!
    // =========================================================================
    let probes = [
        "太阳和地球都在宇宙中，人类不断探索火星和月球。",
        "地球内部的地壳运动会产生火山和地震现象。",
        "使用简单机械滑轮装置可以改变力的方向并传递能量。",
        "动物和植物需要食物获得营养，能量在过程中不断传递。",
        "为了探究植物生长的条件，我们先制订计划收集相关资料。",
    ];

    let mut probes_with_multihop = 0usize;
    let mut probe_logs: Vec<(String, Vec<String>)> = Vec::new();

    for &q in &probes {
        let segs = tok.segment(q);
        for word in &segs {
            addresses
                .entry(word.clone())
                .or_insert_with(|| rand_unit3(&mut address_rng));
        }
        let query = ordered_frame(&segs, &word_rooms, &addresses);
        let q_hits: HashSet<_> = query.iter().flat_map(|t| t.tags.iter().copied()).collect();
        let mut lines = Vec::new();
        let mut found_2hop = false;
        let mut best_1hops: Vec<(f64, usize, usize, [f64; 3], String)> = Vec::new();

        for (pos, token, src) in query
            .iter()
            .enumerate()
            .flat_map(|(pos, t)| t.tags.iter().map(move |&s| (pos, t, s)))
        {
            let z0 = mat3x3_mul_vec3(&token.rotation, rooms[src].vectors[&token.word]);
            for (&(mid, s), &(bn1, hw1)) in &carved_all_to_w2 {
                if s != src || q_hits.contains(&mid) {
                    continue;
                }
                let q1 = add3(hw1.apply(z0), biases[mid]);
                let ranked1 = rooms[mid].rank_members(q1);
                if let Some((w1, _, c1)) = ranked1.first() {
                    let z1 = rooms[mid].nonlinear_readout(q1);
                    let tr1 = format!(
                        "{}({}@{pos}) --[3x3:{:.2}]--> {}({} cos={:+.2})",
                        rooms[src].name,
                        token.word,
                        bn1,
                        rooms[mid].name,
                        w1,
                        c1
                    );
                    best_1hops.push((bn1 * c1.max(0.1), src, mid, z1, tr1));
                }
            }
        }
        best_1hops.sort_by(|a, b| b.0.total_cmp(&a.0));

        for &(_, src, mid, z1, ref tr1) in best_1hops.iter().take(2) {
            lines.push(format!("  1跳: {}", tr1));
            let mut best_2hop: Option<(f64, String)> = None;
            for (&(dst, m), &(bn2, hw2)) in &carved_content {
                if m != mid || dst == src || q_hits.contains(&dst) {
                    continue;
                }
                let q2 = add3(hw2.apply(z1), biases[dst]);
                let ranked2 = rooms[dst].rank_members(q2);
                if let Some((w2, _, c2)) = ranked2.first() {
                    let sc = bn2 * c2.max(0.05);
                    let tr2 = format!(
                        "{} --[3x3:{:.2}]--> {}({} cos={:+.2}) [2跳!]",
                        tr1, bn2, rooms[dst].name, w2, c2
                    );
                    if best_2hop.as_ref().map(|b| sc > b.0).unwrap_or(true) {
                        best_2hop = Some((sc, tr2));
                    }
                }
            }
            if let Some((_, tr2)) = best_2hop {
                found_2hop = true;
                lines.push(format!("  2跳: {}", tr2));
            }
        }
        if found_2hop {
            probes_with_multihop += 1;
        }
        probe_logs.push((q.to_string(), lines));
    }

    if verbose {
        println!("================================================================================");
        println!("  HermitCrab 21本小学语文+科学真实教材「全自动无监督递归飞轮」实测（零人工划房/零停用词）");
        println!("================================================================================");
        println!("[1. 真实教材大语料积木跨句复用 DP 分词验真（零词典）]");
        println!(
            "  总语料 = {} 句 | 挖掘高复用积木块 = {} 个 | 经典断片(的学/们可/还可/的时/里都)残留 = {}/5",
            n_sents,
            tok.block_scores.len(),
            bad_survived
        );
        println!("  句A「{}」 -> [{}] (学习完整={})", probe_a, dp_a.join(" | "), dp_fixed_xuexi);
        println!("  句B「{}」 -> [{}] (了解完整={})\n", probe_b, dp_b.join(" | "), dp_fixed_liaojie);

        println!("[2. 波次剥壳对比：第 1 波自动吸收冻结的壳层房 ({} 间) vs 第 2 波无监督纯实义新房 ({} 间)]", n_w1, n_w2);
        println!("  --- Wave 1 自动剥离并冻结的高频壳层房（只读踏板 attn=0，位漂移={} bits）---", wave1_drift_bits);
        for r in &rooms[..n_w1] {
            println!("    · {}（{}词）: [{}]", r.name, r.members.len(), r.members.join(", "));
        }
        println!("  --- Wave 2 剥壳后在未知词里全自动长出的纯实义 3D 关系房（全随机端到端反传）---");
        for r in &rooms[n_w1..] {
            // Find sharpest emergent synonym pair & sharpest contrast pair inside this room!
            let mut best_syn = (-2.0_f64, "", "");
            let mut best_ant = (2.0_f64, "", "");
            for i in 0..r.members.len() {
                for j in (i + 1)..r.members.len() {
                    let c = dot3(r.vectors[&r.members[i]], r.vectors[&r.members[j]]);
                    if c > best_syn.0 {
                        best_syn = (c, r.members[i].as_str(), r.members[j].as_str());
                    }
                    if c < best_ant.0 {
                        best_ant = (c, r.members[i].as_str(), r.members[j].as_str());
                    }
                }
            }
            println!(
                "    · {}（{}词）: [{}]  | 近邻({}↔{} {:+.2}) 分化({}↔{} {:+.2})",
                r.name,
                r.members.len(),
                r.members.join(", "),
                best_syn.1,
                best_syn.2,
                best_syn.0,
                best_ant.1,
                best_ant.2,
                best_ant.0
            );
        }
        println!();

        println!("[3. 52 KB 81x81 端到端反传 + 虚词静音 + 真实跨实义房 3x3 公路（81x81 已销毁）]");
        println!(
            "  参与训练句数 = {} | 终值 Loss = {:.4} | Wave-1 壳层->实义 3x3 均值 = {:.4} | 实义间雕刻公路({}) 均值 = {:.4} ({:.1}x 信噪比)",
            w2_frames.len(),
            final_loss,
            shell_mean_norm,
            carved_content.len(),
            content_mean_norm,
            content_mean_norm / shell_mean_norm.max(1e-4)
        );
        let mut top_edges: Vec<(f64, usize, usize)> = carved_content
            .iter()
            .map(|(&(dst, src), &(bn, _))| (bn, src, dst))
            .collect();
        top_edges.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("  最强真实跨实义房 3x3 高速公路（Top 12）:");
        for &(bn, src, dst) in top_edges.iter().take(12) {
            let s_preview: Vec<&str> = rooms[src].members.iter().take(3).map(String::as_str).collect();
            let d_preview: Vec<&str> = rooms[dst].members.iter().take(3).map(String::as_str).collect();
            println!(
                "    · {}[{}] --[3x3:{:.2}]--> {}[{}]",
                rooms[src].name,
                s_preview.join("/"),
                bn,
                rooms[dst].name,
                d_preview.join("/")
            );
        }
        println!();

        println!("[4. 真实小学科学/生活问题跨实义房 1–2 跳推理轨迹实测（零 81x81）]");
        for (q, lines) in &probe_logs {
            println!("  【探针】「{}」", q);
            if lines.is_empty() {
                println!("    (未命中跨实义房导通边)");
            } else {
                for l in lines {
                    println!("  {}", l);
                }
            }
        }
        println!(
            "\n总耗时（纯 CPU，含 17.6k 句积木 DP 分词 + Wave1 剥壳 + Wave2 无监督建房 + 端到端反传）= {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        println!("================================================================================");
    }

    Ok(RealFlywheelReport {
        corpus_sentences: n_sents,
        learned_blocks: tok.block_scores.len(),
        bad_fragments_survived: bad_survived,
        dp_fixed_xuexi,
        dp_fixed_liaojie,
        wave1_shell_rooms: n_w1,
        wave2_content_rooms: n_w2,
        wave1_drift_bits,
        shell_to_content_mean_norm: shell_mean_norm,
        content_to_content_mean_norm: content_mean_norm,
        carved_content_edges: carved_content.len(),
        probes_with_multihop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn occurrence_frame_preserves_repetitions_and_source_order() {
        let mut rng = FastRng::new(17);
        let mut rooms = vec![
            RealRoom3D::new_random("a".into(), vec!["a".into(), "b".into()], &mut rng),
            RealRoom3D::new_random("b".into(), vec!["c".into(), "d".into()], &mut rng),
        ];
        rooms[0].frozen = true;
        let before = rooms[0].snapshot_bits();
        let index = room_index(&rooms);
        let words = ["a", "x", "b", "a", "c"].map(String::from);
        let addresses = words
            .iter()
            .map(|w| (w.clone(), rand_unit3(&mut rng)))
            .collect();
        let frame = ordered_frame(&words, &index, &addresses);
        assert_eq!(frame.len(), words.len());
        assert!(frame[1].tags.is_empty());
        assert_ne!(frame[0].rotation, frame[3].rotation);
        let mut reversed = words;
        reversed.swap(0, 2);
        let swapped = ordered_frame(&reversed, &index, &addresses);
        let step = |tokens: &[Occurrence]| {
            let mut wb = DynamicWorkbench::new(2);
            let mut live = rooms.clone();
            backprop_real_sentence(
                &mut live,
                &mut wb,
                &mut [[0.0; 3]; 2],
                tokens,
                &[0.0, 1.0],
                0.05,
                0.07,
                0.0,
            );
            assert_eq!(live[0].diff_bits(&before), 0);
            wb.slice_3x3(1, 0)
        };
        assert_ne!(step(&frame), step(&swapped));
    }
    #[test]
    fn real_17k_corpus_recursive_flywheel_peels_shell_and_learns_content_highways() {
        let rep = run_real_recursive_flywheel(false).expect("real flywheel must succeed");
        assert!(rep.corpus_sentences >= 8000);
        assert_eq!(rep.bad_fragments_survived, 0, "classic broken fragments must be eliminated");
        assert!(rep.dp_fixed_xuexi, "large DP tokenizer must keep 学习 intact");
        assert!(rep.dp_fixed_liaojie, "large DP tokenizer must keep 来|了解 intact");
        assert!(rep.wave1_shell_rooms >= 4);
        assert!(rep.wave2_content_rooms >= 10);
        assert_eq!(rep.wave1_drift_bits, 0, "frozen Wave-1 shell must have 0-bit drift");
        assert!(rep.carved_content_edges >= 6);
        assert!(rep.content_to_content_mean_norm > rep.shell_to_content_mean_norm * 1.5);
        assert!(rep.probes_with_multihop >= 4);
    }
}
