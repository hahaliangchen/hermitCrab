//! 512D × 4-Layer × 8-Head Standard Pre-RMSNorm Softmax Transformer Hippocampus (`HCB5` Loader & Pure-CPU Engine).
//!
//! Architectural boundary (strictly obeying `AGENTS.md`):
//! - Trained on GPU (`scripts/train_hippo_512d.py`) strictly over the locked Hippocampus knowledge
//!   scope, then frozen (`0-bit`) and loaded into pure Rust CPU inference (`f32` SIMD-friendly).
//! - **Zero representation leakage**: internal 512D hidden states and 128D private surface recall
//!   keys NEVER escape this module; downstream V2 reasoning receives ONLY symbolic tokens, spans,
//!   3-state function-word roles (`Content / Glue / Switch`), order-conflict flags, and verbatim
//!   [`MaterialBriefing`] records.
//! - **IDF-weighted coverage guard**: prevents single-character / common-word collisions so
//!   unmemorized mystery traps cleanly abstain (`∅`).

use crate::hippocampus_v2::bootstrap_seg::is_boundary_punct;
use crate::hippocampus_v2::episodic::{
    EpisodicOrderConflict, RealizeRequest, RealizeResult, RealizeSource, SparseEpisodicBank,
};
use crate::hippocampus_v2::function_gate::WordRoleClass;
use crate::hippocampus_v2::realizer::ChineseRealizer512V3;
use crate::hippocampus_v2::{MaterialBriefing, MaterialRecallSource, ReadOutput};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const HCB5_MAGIC: &[u8; 4] = b"HCB5";
pub const HCB5_VERSION: u32 = 1;
const RMS_EPS: f32 = 1e-6;
/// Cooperative Dual-Path Fusion weight (`score = surface_sim + IDF_FUSION_ALPHA * idf_cov`).
/// Matches `scripts/train_hippo_512d_verify_v3.py` bit-for-bit (zero hardcoded words!).
pub const IDF_FUSION_ALPHA: f64 = 0.50;

#[derive(Debug, Clone)]
struct LinearF32 {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // [out_dim * in_dim]
    bias: Option<Vec<f32>>,
}

impl LinearF32 {
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let bias = self.bias.as_deref();
        let n = self.in_dim;
        let n4 = n & !3;
        for o in 0..self.out_dim {
            let row = &self.weight[o * n..(o + 1) * n];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut i = 0usize;
            while i < n4 {
                s0 += row[i] * x[i];
                s1 += row[i + 1] * x[i + 1];
                s2 += row[i + 2] * x[i + 2];
                s3 += row[i + 3] * x[i + 3];
                i += 4;
            }
            let mut sum = (s0 + s1) + (s2 + s3) + bias.map(|b| b[o]).unwrap_or(0.0);
            while i < n {
                sum += row[i] * x[i];
                i += 1;
            }
            out[o] = sum;
        }
    }

    fn mix_checksum(&self, h: &mut u64) {
        for &v in &self.weight {
            *h = h.rotate_left(7) ^ (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        if let Some(ref b) = self.bias {
            for &v in b {
                *h = h.rotate_left(7) ^ (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Layer512 {
    norm1_w: Vec<f32>,
    wq: LinearF32,
    wk: LinearF32,
    wv: LinearF32,
    wo: LinearF32,
    rel_bias: Vec<f32>, // [num_heads * rel_buckets]
    norm2_w: Vec<f32>,
    ffn1: LinearF32,
    ffn2: LinearF32,
}

#[derive(Debug, Clone)]
struct CompactBoot {
    max_word_len: usize,
    total_chars: f64,
    word_scores: FxHashMap<String, f32>,
    char_counts: FxHashMap<char, u64>,
}

impl CompactBoot {
    fn segment_cuts(&self, chars: &[char]) -> Vec<bool> {
        let n = chars.len();
        if n <= 1 {
            return Vec::new();
        }
        let mut dp = vec![f64::NEG_INFINITY; n + 1];
        let mut back = vec![0usize; n + 1];
        dp[0] = 0.0;
        let tot = self.total_chars.max(1.0);
        for i in 0..n {
            if !dp[i].is_finite() {
                continue;
            }
            let ch = chars[i];
            if is_boundary_punct(ch) {
                if dp[i] > dp[i + 1] {
                    dp[i + 1] = dp[i];
                    back[i + 1] = i;
                }
                continue;
            }
            let c1 = (*self.char_counts.get(&ch).unwrap_or(&1)).max(1) as f64;
            let single_sc = 0.03 * (c1 / tot).ln().max(-10.0);
            if dp[i] + single_sc > dp[i + 1] {
                dp[i + 1] = dp[i] + single_sc;
                back[i + 1] = i;
            }
            let max_l = self.max_word_len.min(n - i);
            let mut buf = ch.to_string();
            for l in 2..=max_l {
                let nc = chars[i + l - 1];
                if is_boundary_punct(nc) {
                    break;
                }
                buf.push(nc);
                if let Some(&ws) = self.word_scores.get(&buf) {
                    let cand = dp[i] + ws as f64;
                    if cand > dp[i + l] {
                        dp[i + l] = cand;
                        back[i + l] = i;
                    }
                }
            }
        }
        let mut spans = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = back[cur];
            spans.push((prev, cur));
            cur = prev;
        }
        spans.reverse();
        let mut cuts = vec![false; n - 1];
        for (idx, &(_, e)) in spans.iter().enumerate() {
            if idx + 1 < spans.len() && e >= 1 && e - 1 < cuts.len() {
                cuts[e - 1] = true;
            }
        }
        cuts
    }
}

/// GPU-trained 512D × 4-Layer × 8-Head Standard Bidirectional Transformer Hippocampus.
#[derive(Debug, Clone)]
pub struct Hippocampus512 {
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_rel_dist: isize,
    pub rel_buckets: usize,
    pub surf_dim: usize,
    pub seed: u64,
    pub cut_threshold: f32,

    char_emb: FxHashMap<char, Vec<f32>>,
    /// Exact integer character ID mapping matching `HCB5` file order (`id = idx + 2`; `0=PAD, 1=UNK`).
    pub char_to_id: FxHashMap<char, usize>,
    pub id_to_char: Vec<char>,
    layers: Vec<Layer512>,
    final_norm_w: Vec<f32>,

    cut_fc1: LinearF32,
    cut_fc2: LinearF32,
    swap_fc1: LinearF32,
    swap_fc2: LinearF32,

    // Stage 0.5 FunctionWordGate (512D)
    gate_ctx_fc1: LinearF32,
    gate_ctx_fc2: LinearF32,
    gate_tok_fc1: LinearF32,
    gate_tok_fc2: LinearF32,
    lex_counts: FxHashMap<String, [u32; 3]>,

    // Private SurfaceRecallHead (512D -> 128D)
    surf_wq: LinearF32,
    surf_wk: LinearF32,
    surf_mu: Vec<f32>,
    pub surface_null_floor: f64,

    boot: CompactBoot,

    // Clean verbatim episodic memory bank (strictly separate from pretraining corpus!)
    pub episodic: SparseEpisodicBank,
    /// Private 128D surface keys aligned by `entry.id` (NEVER exposed to reasoning!).
    surface_keys: Vec<Option<Vec<f32>>>,
    /// Non-punct, non-Glue content cue sets aligned by `entry.id` (from Stage-0.5 FunctionWordGate).
    entry_cues: Vec<FxHashSet<String>>,
    /// Optional Vector-RAG source labels (`entry_id -> source title / file#chunk`) for grounded citations.
    rag_sources: FxHashMap<usize, String>,
    /// Optional pure-CPU Prefix-Causal Speaking Organ (`ChineseRealizer512V3`, `HCR3`, strictly inside Hippocampus).
    pub realizer: Option<ChineseRealizer512V3>,
    frozen_checksum: u64,
}

fn rmsnorm_f32(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq / (d as f32) + RMS_EPS).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

impl Hippocampus512 {
    /// Load a GPU-trained `HCB5` binary checkpoint and lock its `0-bit` frozen checksum.
    pub fn load_hcb5<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("open HCB5 {} failed: {}", path.as_ref().display(), e))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(io_err)?;
        if &magic != HCB5_MAGIC {
            return Err(format!("Invalid HCB5 magic: {:?}", magic));
        }
        let ver = read_u32(&mut r)?;
        if ver != HCB5_VERSION {
            return Err(format!("Unsupported HCB5 version: {}", ver));
        }
        let d_model = read_u64(&mut r)? as usize;
        let num_layers = read_u64(&mut r)? as usize;
        let num_heads = read_u64(&mut r)? as usize;
        let ffn_dim = read_u64(&mut r)? as usize;
        let max_rel_dist = read_u64(&mut r)? as isize;
        let surf_dim = read_u64(&mut r)? as usize;
        let seed = read_u64(&mut r)?;
        let head_dim = d_model / num_heads;
        let rel_buckets = (max_rel_dist as usize) * 2 + 1;

        let char_n = read_u64(&mut r)? as usize;
        let mut char_emb = FxHashMap::default();
        let mut char_to_id = FxHashMap::default();
        let mut id_to_char = vec!['\0'; char_n + 2];
        char_emb.reserve(char_n);
        char_to_id.reserve(char_n);
        for idx in 0..char_n {
            let cu = read_u32(&mut r)?;
            let ch = char::from_u32(cu).ok_or_else(|| format!("Invalid char code {}", cu))?;
            let emb = read_f32_vec(&mut r, d_model)?;
            char_emb.insert(ch, emb);
            char_to_id.insert(ch, idx + 2);
            id_to_char[idx + 2] = ch;
        }

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let norm1_w = read_f32_vec(&mut r, d_model)?;
            let wq = read_linear_f32(&mut r)?;
            let wk = read_linear_f32(&mut r)?;
            let wv = read_linear_f32(&mut r)?;
            let wo = read_linear_f32(&mut r)?;
            let rel_bias = read_f32_vec(&mut r, num_heads * rel_buckets)?;
            let norm2_w = read_f32_vec(&mut r, d_model)?;
            let ffn1 = read_linear_f32(&mut r)?;
            let ffn2 = read_linear_f32(&mut r)?;
            layers.push(Layer512 {
                norm1_w,
                wq,
                wk,
                wv,
                wo,
                rel_bias,
                norm2_w,
                ffn1,
                ffn2,
            });
        }
        let final_norm_w = read_f32_vec(&mut r, d_model)?;

        let cut_fc1 = read_linear_f32(&mut r)?;
        let cut_fc2 = read_linear_f32(&mut r)?;
        let swap_fc1 = read_linear_f32(&mut r)?;
        let swap_fc2 = read_linear_f32(&mut r)?;

        let gate_ctx_fc1 = read_linear_f32(&mut r)?;
        let gate_ctx_fc2 = read_linear_f32(&mut r)?;
        let gate_tok_fc1 = read_linear_f32(&mut r)?;
        let gate_tok_fc2 = read_linear_f32(&mut r)?;
        let lex_n = read_u64(&mut r)? as usize;
        let mut lex_counts = FxHashMap::default();
        lex_counts.reserve(lex_n);
        for _ in 0..lex_n {
            let k = read_str(&mut r)?;
            let c0 = read_u32(&mut r)?;
            let c1 = read_u32(&mut r)?;
            let c2 = read_u32(&mut r)?;
            lex_counts.insert(k, [c0, c1, c2]);
        }

        let surf_wq = read_linear_f32(&mut r)?;
        let surf_wk = read_linear_f32(&mut r)?;
        let surf_mu = read_f32_vec(&mut r, d_model)?;
        let surface_null_floor = read_f64(&mut r)?;

        let max_word_len = read_u64(&mut r)? as usize;
        let total_chars = read_f64(&mut r)?;
        let ws_n = read_u64(&mut r)? as usize;
        let mut word_scores = FxHashMap::default();
        word_scores.reserve(ws_n);
        for _ in 0..ws_n {
            let w = read_str(&mut r)?;
            let sc = read_f32(&mut r)?;
            word_scores.insert(w, sc);
        }
        let c1_n = read_u64(&mut r)? as usize;
        let mut char_counts = FxHashMap::default();
        char_counts.reserve(c1_n);
        for _ in 0..c1_n {
            let cu = read_u32(&mut r)?;
            let cnt = read_u64(&mut r)?;
            if let Some(ch) = char::from_u32(cu) {
                char_counts.insert(ch, cnt);
            }
        }

        let mut h = Self {
            d_model,
            num_layers,
            num_heads,
            head_dim,
            ffn_dim,
            max_rel_dist,
            rel_buckets,
            surf_dim,
            seed,
            cut_threshold: 0.5,
            char_emb,
            char_to_id,
            id_to_char,
            layers,
            final_norm_w,
            cut_fc1,
            cut_fc2,
            swap_fc1,
            swap_fc2,
            gate_ctx_fc1,
            gate_ctx_fc2,
            gate_tok_fc1,
            gate_tok_fc2,
            lex_counts,
            surf_wq,
            surf_wk,
            surf_mu,
            surface_null_floor,
            boot: CompactBoot {
                max_word_len,
                total_chars,
                word_scores,
                char_counts,
            },
            episodic: SparseEpisodicBank::new(),
            surface_keys: Vec::new(),
            entry_cues: Vec::new(),
            rag_sources: FxHashMap::default(),
            realizer: None,
            frozen_checksum: 0,
        };
        h.frozen_checksum = h.compute_weights_checksum();
        Ok(h)
    }

    pub fn char_vocab_size(&self) -> usize {
        self.char_emb.len()
    }

    /// Returns `true` iff `ch` is strictly inside this frozen Hippocampus's open character vocabulary.
    pub fn has_char(&self, ch: char) -> bool {
        self.char_emb.contains_key(&ch)
    }

    pub fn bootstrap_vocab_size(&self) -> usize {
        self.boot.word_scores.len()
    }

    /// Mount a GPU-trained Prefix-Causal Speaking Organ (`HCR3`) inside this 512D Hippocampus.
    /// Does NOT touch a single bit of the frozen 512D BERT encoder or Reasoning Layer.
    pub fn load_realizer_hcr3<P: AsRef<Path>>(&mut self, path: P) -> Result<(), String> {
        let model = ChineseRealizer512V3::load_hcr3(path)?;
        self.realizer = Some(model);
        Ok(())
    }

    /// Speak a natural Chinese sentence from a symbolic prompt using the mounted `HCR3` speaking organ.
    pub fn speak_prompt(&self, prompt: &str, max_new_tokens: usize) -> Option<String> {
        let rz = self.realizer.as_ref()?;
        Some(rz.generate_with_guard(prompt, &self.char_to_id, &self.id_to_char, max_new_tokens, 1.05, 8))
    }

    /// Return all verbatim sentences sharing the same paragraph/RAG source label as `entry_id`
    /// in chronological `entry_id` order (capped at `max_entries`), strictly read-only.
    pub fn same_source_passage_clauses(&self, entry_id: usize, max_entries: usize) -> Vec<String> {
        let Some(src) = self.rag_sources.get(&entry_id) else {
            return self
                .episodic
                .entry(entry_id)
                .map(|e| vec![e.raw_text.clone()])
                .unwrap_or_default();
        };
        let mut ids: Vec<usize> = self
            .rag_sources
            .iter()
            .filter_map(|(&id, s)| if s == src { Some(id) } else { None })
            .collect();
        ids.sort_unstable();
        ids.truncate(max_entries);
        ids.into_iter()
            .filter_map(|id| self.episodic.entry(id).map(|e| e.raw_text.clone()))
            .collect()
    }

    /// Speak with custom repetition penalty and hard no-repeat n-gram guard (e.g. `ng=5` for essays).
    pub fn speak_prompt_guarded(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        repetition_penalty: f32,
        no_repeat_ngram: usize,
    ) -> Option<String> {
        let rz = self.realizer.as_ref()?;
        Some(rz.generate_with_guard(
            prompt,
            &self.char_to_id,
            &self.id_to_char,
            max_new_tokens,
            repetition_penalty,
            no_repeat_ngram,
        ))
    }

    pub fn compute_weights_checksum(&self) -> u64 {
        let mut h = 0x51A7_512D_0000_0001u64;
        for layer in &self.layers {
            layer.wq.mix_checksum(&mut h);
            layer.wk.mix_checksum(&mut h);
            layer.wv.mix_checksum(&mut h);
            layer.wo.mix_checksum(&mut h);
            layer.ffn1.mix_checksum(&mut h);
            layer.ffn2.mix_checksum(&mut h);
        }
        self.cut_fc1.mix_checksum(&mut h);
        self.cut_fc2.mix_checksum(&mut h);
        self.swap_fc1.mix_checksum(&mut h);
        self.swap_fc2.mix_checksum(&mut h);
        self.gate_ctx_fc1.mix_checksum(&mut h);
        self.gate_tok_fc1.mix_checksum(&mut h);
        self.surf_wq.mix_checksum(&mut h);
        self.surf_wk.mix_checksum(&mut h);
        h
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.compute_weights_checksum() == self.frozen_checksum
    }

    fn lookup_char_vec(&self, ch: char) -> Vec<f32> {
        if let Some(v) = self.char_emb.get(&ch) {
            return v.clone();
        }
        // Deterministic OOV char embedding (open vocabulary, ZERO <UNK>)
        let mut st = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((ch as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut v = vec![0.0f32; self.d_model];
        for x in &mut v {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            let u = ((st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
            *x = ((u * 2.0 - 1.0) * 0.05) as f32;
        }
        v
    }

    /// Pure-CPU forward pass through the 512D × 4-Layer Pre-RMSNorm Softmax Transformer.
    /// Strictly private: internal 512D hidden vectors NEVER escape this module!
    fn encode_chars_private(&self, chars: &[char]) -> Vec<Vec<f32>> {
        let l = chars.len();
        if l == 0 {
            return Vec::new();
        }
        let d = self.d_model;
        let mut x: Vec<Vec<f32>> = chars.iter().map(|&c| self.lookup_char_vec(c)).collect();

        // Add exact sinusoidal positional encoding (`0.12 * pe`) matching GPU trainer
        let half = d / 2;
        let mut inv_freq = vec![0.0f32; half];
        for k in 0..half {
            inv_freq[k] = (-((2 * k) as f32) * (10000.0f32.ln() / d as f32)).exp();
        }
        for (pos, row) in x.iter_mut().enumerate() {
            let p = pos as f32;
            for k in 0..half {
                let ang = p * inv_freq[k];
                row[2 * k] += 0.12 * ang.sin();
                row[2 * k + 1] += 0.12 * ang.cos();
            }
        }

        let inv_sqrt_hd = 1.0 / (self.head_dim as f32).sqrt();
        let mut xn = vec![vec![0.0f32; d]; l];
        let mut q = vec![vec![0.0f32; d]; l];
        let mut k = vec![vec![0.0f32; d]; l];
        let mut v = vec![vec![0.0f32; d]; l];
        let mut ctx = vec![vec![0.0f32; d]; l];
        let mut attn_out = vec![0.0f32; d];
        let mut ff1 = vec![0.0f32; self.ffn_dim];
        let mut ff2 = vec![0.0f32; d];
        let mut scores = vec![0.0f32; l];

        for layer in &self.layers {
            for i in 0..l {
                rmsnorm_f32(&x[i], &layer.norm1_w, &mut xn[i]);
                layer.wq.forward(&xn[i], &mut q[i]);
                layer.wk.forward(&xn[i], &mut k[i]);
                layer.wv.forward(&xn[i], &mut v[i]);
                ctx[i].fill(0.0);
            }
            for h in 0..self.num_heads {
                let h_off = h * self.head_dim;
                let rb_off = h * self.rel_buckets;
                for i in 0..l {
                    let qi = &q[i][h_off..h_off + self.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..l {
                        let kj = &k[j][h_off..h_off + self.head_dim];
                        let mut dot = 0.0f32;
                        for dd in 0..self.head_dim {
                            dot += qi[dd] * kj[dd];
                        }
                        let diff = (j as isize - i as isize).clamp(-self.max_rel_dist, self.max_rel_dist);
                        let bucket = (diff + self.max_rel_dist) as usize;
                        let s = dot * inv_sqrt_hd + layer.rel_bias[rb_off + bucket];
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..l {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv_s = 1.0 / sum_e.max(1e-12);
                    for j in 0..l {
                        let a = scores[j] * inv_s;
                        let vj = &v[j][h_off..h_off + self.head_dim];
                        let ci = &mut ctx[i][h_off..h_off + self.head_dim];
                        for dd in 0..self.head_dim {
                            ci[dd] += a * vj[dd];
                        }
                    }
                }
            }
            for i in 0..l {
                layer.wo.forward(&ctx[i], &mut attn_out);
                for c in 0..d {
                    x[i][c] += attn_out[c];
                }
                rmsnorm_f32(&x[i], &layer.norm2_w, &mut xn[i]);
                layer.ffn1.forward(&xn[i], &mut ff1);
                for u in &mut ff1 {
                    *u = if *u > 0.0 { 0.5 * (*u) * (*u) } else { 0.0 };
                }
                layer.ffn2.forward(&ff1, &mut ff2);
                for c in 0..d {
                    x[i][c] += ff2[c];
                }
            }
        }

        let mut out = vec![vec![0.0f32; d]; l];
        for i in 0..l {
            rmsnorm_f32(&x[i], &self.final_norm_w, &mut out[i]);
        }
        out
    }

    fn decode_from_hidden(
        &self,
        chars: &[char],
        hidden: &[Vec<f32>],
    ) -> (Vec<String>, Vec<bool>) {
        let n = chars.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        if n == 1 {
            return (vec![chars[0].to_string()], Vec::new());
        }
        let d = self.d_model;
        let mut feat = vec![0.0f32; d * 3];
        let mut h1 = vec![0.0f32; self.cut_fc1.out_dim];
        let mut logit = [0.0f32; 1];
        let mut probs = Vec::with_capacity(n - 1);
        for t in 0..(n - 1) {
            for c in 0..d {
                let a = hidden[t][c];
                let b = hidden[t + 1][c];
                feat[c] = a;
                feat[d + c] = b;
                feat[2 * d + c] = b - a;
            }
            self.cut_fc1.forward(&feat, &mut h1);
            for v in &mut h1 {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            self.cut_fc2.forward(&h1, &mut logit);
            probs.push(sigmoid_f32(logit[0]));
        }
        let b_cuts = self.boot.segment_cuts(chars);
        let mut cuts = vec![false; n - 1];
        for t in 0..(n - 1) {
            if is_boundary_punct(chars[t]) || is_boundary_punct(chars[t + 1]) {
                cuts[t] = true;
            } else {
                let oov = !self.char_emb.contains_key(&chars[t])
                    || !self.char_emb.contains_key(&chars[t + 1]);
                let uncertain = probs[t] > 0.25 && probs[t] < 0.75;
                cuts[t] = if oov || uncertain {
                    b_cuts[t]
                } else {
                    probs[t] >= self.cut_threshold
                };
            }
        }
        let mut tokens = Vec::new();
        let mut start = 0usize;
        for t in 0..(n - 1) {
            if cuts[t] {
                tokens.push(chars[start..=t].iter().collect());
                start = t + 1;
            }
        }
        tokens.push(chars[start..n].iter().collect());
        (tokens, cuts)
    }

    pub fn segment_text(&self, sentence: &str) -> (Vec<String>, Vec<bool>) {
        let chars: Vec<char> = sentence.trim().chars().collect();
        if chars.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let hidden = self.encode_chars_private(&chars);
        self.decode_from_hidden(&chars, &hidden)
    }

    fn classify_roles_from_hidden(
        &self,
        chars: &[char],
        hidden: &[Vec<f32>],
        tokens: &[String],
        spans: &[(usize, usize)],
    ) -> Vec<WordRoleClass> {
        let l = chars.len();
        let d = self.d_model;
        let zeros = vec![0.0f32; d];
        let mut ctx_in = vec![0.0f32; d * 3 + 6];
        let mut ctx_h = vec![0.0f32; self.gate_ctx_fc1.out_dim];
        let mut ctx_out = [0.0f32; 3];
        let mut tok_in = vec![0.0f32; d * 3];
        let mut tok_h = vec![0.0f32; self.gate_tok_fc1.out_dim];
        let mut tok_out = [0.0f32; 3];

        let mut roles = Vec::with_capacity(tokens.len());
        for (tok, &(s, e)) in tokens.iter().zip(spans.iter()) {
            if tok.chars().all(is_boundary_punct) || l == 0 {
                roles.push(WordRoleClass::Content);
                continue;
            }
            let s = s.min(l - 1);
            let e = e.max(s + 1).min(l);
            let hp = if s > 0 { &hidden[s - 1] } else { &zeros };
            let hn = if e < l { &hidden[e] } else { &zeros };
            for c in 0..d {
                ctx_in[c] = hp[c];
                ctx_in[d + c] = hn[c];
                ctx_in[2 * d + c] = hn[c] - hp[c];
            }
            let tok_len = e - s;
            ctx_in[3 * d] = if s == 0 { 1.0 } else { 0.0 };
            ctx_in[3 * d + 1] = if e >= l || is_boundary_punct(chars[e]) { 1.0 } else { 0.0 };
            ctx_in[3 * d + 2] = if tok_len == 1 { 1.0 } else { 0.0 };
            ctx_in[3 * d + 3] = if tok_len == 2 { 1.0 } else { 0.0 };
            ctx_in[3 * d + 4] = if tok_len >= 3 { 1.0 } else { 0.0 };
            ctx_in[3 * d + 5] = (s as f32) / ((l - 1).max(1) as f32);

            self.gate_ctx_fc1.forward(&ctx_in, &mut ctx_h);
            for v in &mut ctx_h {
                *v = if *v > 0.0 { (*v) * (*v) } else { 0.0 };
            }
            self.gate_ctx_fc2.forward(&ctx_h, &mut ctx_out);

            let hs = &hidden[s];
            let he = &hidden[e - 1];
            for c in 0..d {
                tok_in[c] = hs[c];
                tok_in[d + c] = he[c];
                tok_in[2 * d + c] = he[c] - hs[c];
            }
            self.gate_tok_fc1.forward(&tok_in, &mut tok_h);
            for v in &mut tok_h {
                *v = if *v > 0.0 { (*v) * (*v) } else { 0.0 };
            }
            self.gate_tok_fc2.forward(&tok_h, &mut tok_out);

            let mut comb = [0.0f32; 3];
            for c in 0..3 {
                comb[c] = 0.65 * ctx_out[c] + 0.35 * tok_out[c];
            }
            if let Some(lc) = self.lex_counts.get(tok) {
                let tot = lc[0] + lc[1] + lc[2];
                if tot > 0 {
                    for c in 0..3 {
                        comb[c] += 1.4 * (lc[c] as f32 / tot as f32);
                    }
                }
            }
            let mut best = 0usize;
            if comb[1] > comb[best] {
                best = 1;
            }
            if comb[2] > comb[best] {
                best = 2;
            }
            roles.push(WordRoleClass::from_idx(best));
        }
        roles
    }

    fn pool_surface_private(
        &self,
        hidden: &[Vec<f32>],
        tokens: &[String],
        spans: &[(usize, usize)],
        roles: &[WordRoleClass],
    ) -> Vec<f32> {
        let d = self.d_model;
        let mut acc = vec![0.0f32; d];
        let mut active = 0usize;
        for ((tok, &(s, e)), &role) in tokens.iter().zip(spans.iter()).zip(roles.iter()) {
            if tok.chars().all(is_boundary_punct) || role == WordRoleClass::Glue {
                continue;
            }
            for idx in s..e.min(hidden.len()) {
                for c in 0..d {
                    acc[c] += hidden[idx][c];
                }
                active += 1;
            }
        }
        if active == 0 {
            for row in hidden {
                for c in 0..d {
                    acc[c] += row[c];
                }
            }
        }
        let n2: f32 = acc.iter().map(|v| v * v).sum();
        let inv = 1.0 / (n2 + 1e-8).sqrt();
        for v in &mut acc {
            *v *= inv;
        }
        acc
    }

    fn project_surface(&self, lin: &LinearF32, sig: &[f32]) -> Vec<f32> {
        let d = self.d_model;
        let mut cen = vec![0.0f32; d];
        let mut n2 = 0.0f32;
        for i in 0..d {
            let v = sig[i] - self.surf_mu[i];
            cen[i] = v;
            n2 += v * v;
        }
        let inv = 1.0 / (n2 + 1e-8).sqrt();
        for v in &mut cen {
            *v *= inv;
        }
        let mut out = vec![0.0f32; self.surf_dim];
        lin.forward(&cen, &mut out);
        let o2: f32 = out.iter().map(|v| v * v).sum();
        let oinv = 1.0 / (o2 + 1e-8).sqrt();
        for v in &mut out {
            *v *= oinv;
        }
        out
    }

    fn memorize_new_sentence_inner(&mut self, sentence: &str, rebuild_skel: bool) -> usize {
        let trimmed = sentence.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        let hidden = self.encode_chars_private(&chars);
        let (tokens, _) = self.decode_from_hidden(&chars, &hidden);
        let spans = tokens_to_spans(&tokens);
        let roles = self.classify_roles_from_hidden(&chars, &hidden, &tokens, &spans);
        let sig = self.pool_surface_private(&hidden, &tokens, &spans, &roles);
        let kvec = self.project_surface(&self.surf_wk, &sig);

        let cues: FxHashSet<String> = tokens
            .iter()
            .zip(roles.iter())
            .filter(|(t, r)| !t.chars().all(is_boundary_punct) && **r != WordRoleClass::Glue)
            .map(|(t, _)| t.clone())
            .collect();
        let id = self.episodic.memorize(trimmed, tokens);
        if id >= self.surface_keys.len() {
            self.surface_keys.resize(id + 1, None);
        }
        if id >= self.entry_cues.len() {
            self.entry_cues.resize_with(id + 1, FxHashSet::default);
        }
        self.surface_keys[id] = Some(kvec);
        self.entry_cues[id] = cues;
        if rebuild_skel {
            self.episodic.rebuild_skeletons();
        }
        id
    }

    /// Zero-forgetting append of a verbatim sentence into episodic memory (NEVER mutates encoder!).
    pub fn memorize_new_sentence(&mut self, sentence: &str) -> usize {
        self.memorize_new_sentence_inner(sentence, true)
    }

    /// Memorize a verbatim Vector-RAG knowledge entry with its source label (`0-bit` backbone untouched).
    pub fn memorize_rag_entry(&mut self, source_label: &str, raw_text: &str) -> usize {
        let id = self.memorize_new_sentence_inner(raw_text, true);
        if !source_label.is_empty() {
            self.rag_sources.insert(id, source_label.to_string());
        }
        id
    }

    /// Look up the optional Vector-RAG source label associated with an episodic entry id.
    pub fn source_of_entry(&self, entry_id: usize) -> Option<&str> {
        self.rag_sources.get(&entry_id).map(|s| s.as_str())
    }

    /// Ingest an external knowledge file (`.tsv`, `.tsv.gz`, `.jsonl`, `.jsonl.gz`, `.txt`, `.md`)
    /// directly into Hippocampus 512D's zero-forgetting Vector-RAG bank (`0-bit` frozen weights untouched!).
    /// Rebuilds skeletons ONCE at the end (`O(N)` instead of `O(N^2)`).
    /// Returns `(newly_ingested_entries, total_episodic_entries)`.
    pub fn ingest_rag_file(&mut self, path: &Path, max_entries: usize) -> Result<(usize, usize), String> {
        let raw_content = if path.extension().and_then(|s| s.to_str()) == Some("gz") {
            let out = std::process::Command::new("gzip")
                .args(["-dc", path.to_str().unwrap_or("")])
                .output()
                .map_err(|e| format!("gzip -dc {} failed: {}", path.display(), e))?;
            if !out.status.success() {
                return Err(format!("gzip -dc {} failed", path.display()));
            }
            String::from_utf8(out.stdout).map_err(|e| format!("utf8 decode failed: {}", e))?
        } else {
            std::fs::read_to_string(path).map_err(|e| format!("read {} failed: {}", path.display(), e))?
        };

        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("rag_doc")
            .to_string();
        let lower = fname.to_ascii_lowercase();
        let is_tsv = lower.ends_with(".tsv") || lower.ends_with(".tsv.gz");
        let is_jsonl = lower.ends_with(".jsonl") || lower.ends_with(".jsonl.gz");

        let mut pending: Vec<(String, String)> = Vec::new();
        let cap = if max_entries == 0 { usize::MAX } else { max_entries };

        if is_tsv {
            for (li, ln) in raw_content.lines().enumerate() {
                if pending.len() >= cap {
                    break;
                }
                let mut cols = ln.split('\t');
                let Some(c0) = cols.next() else { continue };
                let Some(c1) = cols.next() else { continue };
                let src = c0.trim();
                let ans = c1.trim();
                if ans.chars().count() < 4 {
                    continue;
                }
                let label = if src.is_empty() {
                    format!("{}#{}", fname, li + 1)
                } else {
                    format!("{} | {}", fname, src)
                };
                pending.push((ans.to_string(), label));
            }
        } else if is_jsonl {
            for (li, ln) in raw_content.lines().enumerate() {
                if pending.len() >= cap {
                    break;
                }
                let t = ln.trim();
                if t.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(t) else {
                    continue;
                };
                let explicit_src = v["source"].as_str().map(|s| s.trim()).unwrap_or("");
                let title = if !explicit_src.is_empty() {
                    explicit_src
                } else {
                    v["title"]
                        .as_str()
                        .or_else(|| v["q"].as_str())
                        .or_else(|| v["prompt"].as_str())
                        .unwrap_or("")
                        .trim()
                };
                let body = v["answer"]
                    .as_str()
                    .or_else(|| v["a"].as_str())
                    .or_else(|| v["response"].as_str())
                    .or_else(|| v["text"].as_str())
                    .or_else(|| v["content"].as_str())
                    .or_else(|| v["context"].as_str())
                    .unwrap_or("")
                    .trim();
                for sent in body.split(|c| matches!(c, '。' | '！' | '？' | '\n')) {
                    if pending.len() >= cap {
                        break;
                    }
                    let s = sent.trim();
                    if s.chars().count() < 6 {
                        continue;
                    }
                    let label = if !explicit_src.is_empty() {
                        explicit_src.to_string()
                    } else if title.is_empty() {
                        format!("{}#{}", fname, li + 1)
                    } else {
                        format!("{} | {}", fname, title)
                    };
                    pending.push((format!("{}。", s), label));
                }
            }
        } else {
            let mut cur_heading = String::new();
            for (li, ln) in raw_content.lines().enumerate() {
                if pending.len() >= cap {
                    break;
                }
                let trimmed = ln.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.starts_with('#') {
                    cur_heading = trimmed.trim_start_matches('#').trim().to_string();
                    continue;
                }
                for sent in trimmed.split(|c| matches!(c, '。' | '！' | '？')) {
                    if pending.len() >= cap {
                        break;
                    }
                    let s = sent.trim();
                    if s.chars().count() < 6 {
                        continue;
                    }
                    let label = if cur_heading.is_empty() {
                        format!("{}#L{}", fname, li + 1)
                    } else {
                        format!("{} §{}", fname, cur_heading)
                    };
                    pending.push((format!("{}。", s), label));
                }
            }
        }

        // Parallel read-only 512D surface encoding (`0-bit` frozen weights untouched!) followed by
        // deterministic sequential insertion so entry IDs & hashes stay 100% reproducible.
        let encoded: Vec<(String, String, Vec<String>, Vec<f32>, FxHashSet<String>)> = pending
            .into_par_iter()
            .map(|(text, label)| {
                let trimmed = text.trim().to_string();
                let chars: Vec<char> = trimmed.chars().collect();
                let hidden = self.encode_chars_private(&chars);
                let (tokens, _) = self.decode_from_hidden(&chars, &hidden);
                let spans = tokens_to_spans(&tokens);
                let roles = self.classify_roles_from_hidden(&chars, &hidden, &tokens, &spans);
                let sig = self.pool_surface_private(&hidden, &tokens, &spans, &roles);
                let kvec = self.project_surface(&self.surf_wk, &sig);
                let cues: FxHashSet<String> = tokens
                    .iter()
                    .zip(roles.iter())
                    .filter(|(t, r)| !t.chars().all(is_boundary_punct) && **r != WordRoleClass::Glue)
                    .map(|(t, _)| t.clone())
                    .collect();
                (trimmed, label, tokens, kvec, cues)
            })
            .collect();

        let added = encoded.len();
        for (trimmed, label, tokens, kvec, cues) in encoded {
            let id = self.episodic.memorize(&trimmed, tokens);
            if id >= self.surface_keys.len() {
                self.surface_keys.resize(id + 1, None);
            }
            if id >= self.entry_cues.len() {
                self.entry_cues.resize_with(id + 1, FxHashSet::default);
            }
            self.surface_keys[id] = Some(kvec);
            self.entry_cues[id] = cues;
            self.rag_sources.insert(id, label);
        }

        if added > 0 {
            self.episodic.rebuild_skeletons();
        }
        Ok((added, self.episodic.len()))
    }

    /// Save the current Hippocampus 512D Vector-RAG bank (verbatim entries, pre-encoded 128D surface
    /// keys, content cues, and source citations) to a compact binary `.hrag` file for instant cold-load!
    pub fn save_rag_index(&self, path: &Path) -> Result<usize, String> {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut buf: Vec<u8> = Vec::with_capacity(self.episodic.len() * 1024);
        buf.extend_from_slice(b"HRAG");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(self.surf_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.episodic.len() as u64).to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            let bytes = s.as_bytes();
            b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            b.extend_from_slice(bytes);
        };

        for entry in self.episodic.entries() {
            write_str(&mut buf, &entry.raw_text);
            let src = self.rag_sources.get(&entry.id).map(|s| s.as_str()).unwrap_or("");
            write_str(&mut buf, src);
            buf.extend_from_slice(&(entry.tokens.len() as u32).to_le_bytes());
            for tok in &entry.tokens {
                write_str(&mut buf, tok);
            }
            let cues_slice: Vec<&String> = self
                .entry_cues
                .get(entry.id)
                .map(|c| c.iter().collect())
                .unwrap_or_default();
            buf.extend_from_slice(&(cues_slice.len() as u32).to_le_bytes());
            for c in cues_slice {
                write_str(&mut buf, c);
            }
            if let Some(Some(kv)) = self.surface_keys.get(entry.id) {
                buf.push(1u8);
                for &v in kv {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                buf.push(0u8);
            }
        }
        let mut f = File::create(path).map_err(|e| format!("create {} failed: {}", path.display(), e))?;
        f.write_all(&buf)
            .map_err(|e| format!("write {} failed: {}", path.display(), e))?;
        Ok(buf.len())
    }

    /// Cold-load a pre-encoded `.hrag` binary Vector-RAG bank directly into Hippocampus 512D in
    /// milliseconds (zero re-encoding, 0-bit backbone untouched!). Returns `(loaded, total)`.
    pub fn load_rag_index(&mut self, path: &Path) -> Result<(usize, usize), String> {
        let data = std::fs::read(path).map_err(|e| format!("read {} failed: {}", path.display(), e))?;
        if data.len() < 20 || &data[0..4] != b"HRAG" {
            return Err(format!("invalid HRAG magic in {}", path.display()));
        }
        let mut pos = 4usize;
        let read_u32 = |p: &mut usize| -> Result<u32, String> {
            if *p + 4 > data.len() {
                return Err("unexpected EOF reading u32".into());
            }
            let v = u32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_u64 = |p: &mut usize| -> Result<u64, String> {
            if *p + 8 > data.len() {
                return Err("unexpected EOF reading u64".into());
            }
            let v = u64::from_le_bytes(data[*p..*p + 8].try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        let read_str = |p: &mut usize| -> Result<String, String> {
            let n = read_u32(p)? as usize;
            if *p + n > data.len() {
                return Err("unexpected EOF reading string".into());
            }
            let s = String::from_utf8(data[*p..*p + n].to_vec())
                .map_err(|e| format!("utf8 error: {}", e))?;
            *p += n;
            Ok(s)
        };

        let ver = read_u32(&mut pos)?;
        if ver != 1 {
            return Err(format!("unsupported HRAG version {}", ver));
        }
        let sdim = read_u32(&mut pos)? as usize;
        if sdim != self.surf_dim {
            return Err(format!("HRAG surf_dim {} != model {}", sdim, self.surf_dim));
        }
        let count = read_u64(&mut pos)? as usize;
        let mut loaded = 0usize;
        for _ in 0..count {
            let raw_text = read_str(&mut pos)?;
            let src = read_str(&mut pos)?;
            let n_toks = read_u32(&mut pos)? as usize;
            let mut tokens = Vec::with_capacity(n_toks);
            for _ in 0..n_toks {
                tokens.push(read_str(&mut pos)?);
            }
            let n_cues = read_u32(&mut pos)? as usize;
            let mut cues = FxHashSet::default();
            for _ in 0..n_cues {
                cues.insert(read_str(&mut pos)?);
            }
            if pos >= data.len() {
                return Err("unexpected EOF reading key flag".into());
            }
            let has_key = data[pos] != 0;
            pos += 1;
            let key_opt = if has_key {
                if pos + sdim * 4 > data.len() {
                    return Err("unexpected EOF reading key vec".into());
                }
                let mut kv = Vec::with_capacity(sdim);
                for _ in 0..sdim {
                    kv.push(f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()));
                    pos += 4;
                }
                Some(kv)
            } else {
                None
            };
            let id = self.episodic.memorize(&raw_text, tokens);
            if id >= self.surface_keys.len() {
                self.surface_keys.resize(id + 1, None);
            }
            if id >= self.entry_cues.len() {
                self.entry_cues.resize_with(id + 1, FxHashSet::default);
            }
            self.surface_keys[id] = key_opt;
            self.entry_cues[id] = cues;
            if !src.is_empty() {
                self.rag_sources.insert(id, src);
            }
            loaded += 1;
        }
        if loaded > 0 {
            self.episodic.rebuild_skeletons();
        }
        Ok((loaded, self.episodic.len()))
    }

    /// One-way read of a sentence (NEVER leaks 512D surface vectors to reasoning!).
    pub fn read_sentence(&self, sentence: &str) -> ReadOutput {
        let trimmed = sentence.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        let hidden = self.encode_chars_private(&chars);
        let (tokens, _) = self.decode_from_hidden(&chars, &hidden);
        let spans = tokens_to_spans(&tokens);
        let token_roles = self.classify_roles_from_hidden(&chars, &hidden, &tokens, &spans);

        let mut sw_h = vec![0.0f32; self.swap_fc1.out_dim];
        let mut sw_l = [0.0f32; 1];
        let mut char_probs = Vec::with_capacity(chars.len());
        let mut fluency_energy = 0.0f64;
        let mut max_char_anomaly = 0.0f64;
        for row in &hidden {
            self.swap_fc1.forward(row, &mut sw_h);
            for v in &mut sw_h {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            self.swap_fc2.forward(&sw_h, &mut sw_l);
            let logit = sw_l[0] as f64;
            let p = sigmoid_f32(sw_l[0]) as f64;
            fluency_energy += softplus_f64(logit);
            if p > max_char_anomaly {
                max_char_anomaly = p;
            }
            char_probs.push(p);
        }

        let mut per_token_anomaly = Vec::with_capacity(spans.len());
        for &(s, e) in &spans {
            let mut mp = 0.0f64;
            for i in s..e.min(char_probs.len()) {
                if char_probs[i] > mp {
                    mp = char_probs[i];
                }
            }
            per_token_anomaly.push(mp);
        }

        let episodic_hits = self.episodic.recall(&tokens, 3);
        let order_conflicts = self.episodic.check_order_conflicts(&tokens);

        ReadOutput {
            tokens,
            spans,
            token_roles,
            fluency_energy,
            max_char_anomaly,
            per_token_anomaly,
            episodic_hits,
            order_conflicts,
        }
    }

    /// Dual-path guarded material recall (Exact IDF with coverage guard + Private 512->128 SurfaceRecall):
    /// - Enforces IDF-weighted query coverage so common words / single-char collisions NEVER spoof hits;
    /// - Always preserves same-bag reversed-order conflicts (`EpisodicOrderConflict`) for trap defense;
    /// - Abstains honestly (`Vec::new()`) when neither path clears its threshold.
    pub fn recall_materials(&self, query: &str, top_k: usize) -> Vec<MaterialBriefing> {
        if top_k == 0 || self.episodic.is_empty() {
            return Vec::new();
        }
        let trimmed = query.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        let hidden = self.encode_chars_private(&chars);
        let (tokens, _) = self.decode_from_hidden(&chars, &hidden);
        let spans = tokens_to_spans(&tokens);
        let roles = self.classify_roles_from_hidden(&chars, &hidden, &tokens, &spans);
        let order_conflicts: Vec<EpisodicOrderConflict> = self.episodic.check_order_conflicts(&tokens);

        let q_cues: Vec<String> = tokens
            .iter()
            .zip(roles.iter())
            .filter(|(t, r)| !t.chars().all(is_boundary_punct) && **r != WordRoleClass::Glue)
            .map(|(t, _)| t.clone())
            .collect();
        let q_set: FxHashSet<String> = q_cues.iter().cloned().collect();

        // Compute document frequencies over Stage-0.5 non-Glue content cues for cooperative IDF fusion
        let n_ep = self.episodic.len();
        let max_idf = ((n_ep as f64) + 1.0).ln() + 1.0;
        let mut q_df: FxHashMap<&str, usize> = FxHashMap::default();
        for entry in self.episodic.entries() {
            if let Some(ec) = self.entry_cues.get(entry.id) {
                for t in &q_set {
                    if ec.contains(t.as_str()) {
                        *q_df.entry(t.as_str()).or_insert(0) += 1;
                    }
                }
            }
        }
        let q_total_idf: f64 = q_set
            .iter()
            .map(|t| {
                let df = *q_df.get(t.as_str()).unwrap_or(&0);
                if df > 0 {
                    (((n_ep as f64) + 1.0) / ((df as f64) + 1.0)).ln() + 1.0
                } else {
                    max_idf
                }
            })
            .sum();

        // Cooperative Dual-Path Fusion: `fusion_score = surface_sim + 0.50 * idf_cov > surface_null_floor`
        // (Zero hardcoded words; always preserves same-bag reversed-order conflicts for swap-trap defense!)
        let q_sig = self.pool_surface_private(&hidden, &tokens, &spans, &roles);
        let q_vec = self.project_surface(&self.surf_wq, &q_sig);
        let floor = self.surface_null_floor;
        let conflict_ids: FxHashSet<usize> = order_conflicts.iter().map(|c| c.memory_id).collect();
        let mut by_id: FxHashMap<usize, (f64, MaterialBriefing)> = FxHashMap::default();

        for entry in self.episodic.entries() {
            let surf_sim = if let Some(Some(k_vec)) = self.surface_keys.get(entry.id) {
                let mut sim = 0.0f64;
                for i in 0..self.surf_dim {
                    sim += (q_vec[i] * k_vec[i]) as f64;
                }
                sim.max(0.0)
            } else {
                0.0
            };

            let mut matched_idf = 0.0f64;
            let mut matched_cnt = 0usize;
            if let Some(ec) = self.entry_cues.get(entry.id) {
                for t in &q_set {
                    if ec.contains(t.as_str()) {
                        matched_cnt += 1;
                        let df = *q_df.get(t.as_str()).unwrap_or(&0);
                        matched_idf += if df > 0 {
                            (((n_ep as f64) + 1.0) / ((df as f64) + 1.0)).ln() + 1.0
                        } else {
                            max_idf
                        };
                    }
                }
            }
            let idf_cov = if q_total_idf > 1e-6 {
                matched_idf / q_total_idf
            } else {
                0.0
            };
            let fusion_score = surf_sim + IDF_FUSION_ALPHA * idf_cov;
            let has_conflict = conflict_ids.contains(&entry.id);

            if fusion_score <= floor && !has_conflict {
                continue;
            }
            let recall_source = if matched_cnt > 0 && surf_sim > 0.0 {
                MaterialRecallSource::DualConfirmed
            } else if matched_cnt > 0 {
                MaterialRecallSource::VerbatimExact
            } else {
                MaterialRecallSource::MiniBertSurface
            };
            by_id.insert(
                entry.id,
                (
                    fusion_score,
                    MaterialBriefing {
                        entry_id: entry.id,
                        raw_text: entry.raw_text.clone(),
                        tokens: entry.tokens.clone(),
                        matched_cues: matched_cnt,
                        total_cues: q_cues.len(),
                        verbatim_idf: idf_cov,
                        exact_order_match: false,
                        surface_sim: surf_sim,
                        recall_source,
                        order_conflicts: Vec::new(),
                    },
                ),
            );
        }

        // Paragraph-Level Cross-Sentence Bookmark (handles cross-sentence pronoun coreference like
        // "老周" in sent 1 + "石桥/他" in sent 2 without polluting sentence-level swap defense!):
        if !self.rag_sources.is_empty() && !q_set.is_empty() {
            let mut groups: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
            for (&eid, src) in &self.rag_sources {
                groups.entry(src.as_str()).or_default().push(eid);
            }
            for (_src, mut ids) in groups {
                if ids.len() < 2 {
                    continue;
                }
                ids.sort_unstable();
                let mut para_cues: FxHashSet<&str> = FxHashSet::default();
                let mut best_surf = 0.0f64;
                let mut sum_k = vec![0.0f32; self.surf_dim];
                let mut k_cnt = 0usize;
                let mut rep_id = ids[0];
                let mut best_rep_score = -1.0f64;
                let mut already_hit = false;
                for &eid in &ids {
                    if by_id.contains_key(&eid) {
                        already_hit = true;
                        break;
                    }
                    let s_sim = if let Some(Some(k_vec)) = self.surface_keys.get(eid) {
                        k_cnt += 1;
                        let mut sim = 0.0f64;
                        for i in 0..self.surf_dim {
                            sum_k[i] += k_vec[i];
                            sim += (q_vec[i] * k_vec[i]) as f64;
                        }
                        sim.max(0.0)
                    } else {
                        0.0
                    };
                    if s_sim > best_surf {
                        best_surf = s_sim;
                    }
                    let mut sent_hits = 0usize;
                    if let Some(ec) = self.entry_cues.get(eid) {
                        for t in ec {
                            para_cues.insert(t.as_str());
                            if q_set.contains(t.as_str()) {
                                sent_hits += 1;
                            }
                        }
                    }
                    let rep_sc = s_sim + 0.25 * (sent_hits as f64);
                    if rep_sc > best_rep_score {
                        best_rep_score = rep_sc;
                        rep_id = eid;
                    }
                }
                if already_hit {
                    continue;
                }
                let para_surf = if k_cnt > 0 {
                    let norm = sum_k.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt().max(1e-8);
                    let mut sim = 0.0f64;
                    for i in 0..self.surf_dim {
                        sim += (q_vec[i] as f64) * ((sum_k[i] as f64) / norm);
                    }
                    sim.max(0.0).max(best_surf)
                } else {
                    best_surf
                };
                let mut matched_idf = 0.0f64;
                let mut matched_cnt = 0usize;
                for t in &q_set {
                    if para_cues.contains(t.as_str()) {
                        matched_cnt += 1;
                        let df = *q_df.get(t.as_str()).unwrap_or(&0);
                        matched_idf += if df > 0 {
                            (((n_ep as f64) + 1.0) / ((df as f64) + 1.0)).ln() + 1.0
                        } else {
                            max_idf
                        };
                    }
                }
                // Require >= 2 distinct cues across the paragraph so single-word noise never triggers!
                if matched_cnt < 2 {
                    continue;
                }
                let para_idf_cov = if q_total_idf > 1e-6 {
                    matched_idf / q_total_idf
                } else {
                    0.0
                };
                // Cross-sentence paragraph recall: combines paragraph-pooled surface sim + cue coverage,
                // OR strong multi-cue cross-sentence grounding (`>= 3` distinct non-Glue cues + positive surface sim)
                let para_fusion = para_surf + 0.70 * para_idf_cov;
                let strong_cross_sent = matched_cnt >= 3 && para_idf_cov >= 0.35 && para_surf > 0.12;
                if (para_fusion > floor && para_surf > 0.25) || strong_cross_sent {
                    if let Some(entry) = self.episodic.entry(rep_id) {
                        by_id.insert(
                            rep_id,
                            (
                                para_fusion,
                                MaterialBriefing {
                                    entry_id: rep_id,
                                    raw_text: entry.raw_text.clone(),
                                    tokens: entry.tokens.clone(),
                                    matched_cues: matched_cnt,
                                    total_cues: q_cues.len(),
                                    verbatim_idf: para_idf_cov,
                                    exact_order_match: false,
                                    surface_sim: para_surf,
                                    recall_source: MaterialRecallSource::DualConfirmed,
                                    order_conflicts: Vec::new(),
                                },
                            ),
                        );
                    }
                }
            }
        }

        for conf in order_conflicts {
            if let Some((_, b)) = by_id.get_mut(&conf.memory_id) {
                b.order_conflicts.push(conf);
            } else if let Some(entry) = self.episodic.entry(conf.memory_id) {
                by_id.insert(
                    conf.memory_id,
                    (
                        0.0,
                        MaterialBriefing {
                            entry_id: conf.memory_id,
                            raw_text: entry.raw_text.clone(),
                            tokens: entry.tokens.clone(),
                            matched_cues: conf.shared_tokens,
                            total_cues: q_cues.len().max(1),
                            verbatim_idf: 1.0,
                            exact_order_match: false,
                            surface_sim: 0.0,
                            recall_source: MaterialRecallSource::VerbatimExact,
                            order_conflicts: vec![conf],
                        },
                    ),
                );
            }
        }

        let mut scored: Vec<(f64, MaterialBriefing)> = by_id.into_values().collect();
        scored.sort_by(|(sa, a), (sb, b)| {
            let a_conf = !a.order_conflicts.is_empty();
            let b_conf = !b.order_conflicts.is_empty();
            b_conf
                .cmp(&a_conf)
                .then_with(|| sb.total_cmp(sa))
                .then_with(|| b.surface_sim.total_cmp(&a.surface_sim))
                .then_with(|| a.entry_id.cmp(&b.entry_id))
        });
        scored.truncate(top_k);
        scored.into_iter().map(|(_, b)| b).collect()
    }

    /// Template-free realization: prioritizes memorized verbatim sentences matching key_words &
    /// avoiding forbidden_words, falling back cleanly to ordered key_words assembly.
    pub fn realize_sentence(&self, req: &RealizeRequest) -> RealizeResult {
        let mut best: Option<(usize, String, Vec<String>, Vec<String>)> = None;
        for entry in self.episodic.entries() {
            if req
                .forbidden_words
                .iter()
                .any(|fw| !fw.is_empty() && entry.raw_text.contains(fw.as_str()))
            {
                continue;
            }
            let used: Vec<String> = req
                .key_words
                .iter()
                .filter(|kw| entry.raw_text.contains(kw.as_str()))
                .cloned()
                .collect();
            if used.is_empty() {
                continue;
            }
            let unused: Vec<String> = req
                .key_words
                .iter()
                .filter(|kw| !entry.raw_text.contains(kw.as_str()))
                .cloned()
                .collect();
            let score = used.len();
            if best.as_ref().map(|b| score > b.0).unwrap_or(true) {
                best = Some((score, entry.raw_text.clone(), used, unused));
            }
        }
        if let Some((_, sent, used, unused)) = best {
            let r = self.read_sentence(&sent);
            return RealizeResult {
                sentence: sent,
                used_words: used,
                unused_words: unused,
                guessed_words: Vec::new(),
                fluency_energy: r.fluency_energy,
                source: RealizeSource::EpisodicVerbatim,
            };
        }
        let joined = req.key_words.join("");
        let r = self.read_sentence(&joined);
        RealizeResult {
            sentence: joined,
            used_words: req.key_words.clone(),
            unused_words: Vec::new(),
            guessed_words: Vec::new(),
            fluency_energy: r.fluency_energy,
            source: RealizeSource::FallbackDirect,
        }
    }
}

fn tokens_to_spans(tokens: &[String]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut off = 0usize;
    for tok in tokens {
        let len = tok.chars().count();
        out.push((off, off + len));
        off += len;
    }
    out
}

fn io_err(e: std::io::Error) -> String {
    format!("HCB5 I/O error: {}", e)
}
fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(b[0])
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(f64::from_le_bytes(b))
}
fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(io_err)?;
    String::from_utf8(buf).map_err(|e| format!("HCB5 UTF-8 error: {}", e))
}
fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw).map_err(io_err)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}
fn read_linear_f32<R: Read>(r: &mut R) -> Result<LinearF32, String> {
    let in_dim = read_u64(r)? as usize;
    let out_dim = read_u64(r)? as usize;
    let weight = read_f32_vec(r, out_dim * in_dim)?;
    let bias = if read_u8(r)? == 1 {
        Some(read_f32_vec(r, out_dim)?)
    } else {
        None
    };
    Ok(LinearF32 {
        in_dim,
        out_dim,
        weight,
        bias,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-Rust CPU graduation parity check against `checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb`.
    /// Run with: `cargo test --release --lib hippo_v3_cpu_graduation_parity -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn hippo_v3_cpu_graduation_parity() {
        let hcb = Path::new("../checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb");
        let tsv_gz = Path::new("../checkpoints/v2_hippo_512_grad_v3/clean_commonsense_valid_300.tsv.gz");
        assert!(hcb.exists(), "missing {}", hcb.display());
        assert!(tsv_gz.exists(), "missing {}", tsv_gz.display());

        let mut hippo = Hippocampus512::load_hcb5(hcb).expect("load HCB5 v3");
        assert!(hippo.verify_frozen_0bit(), "0-bit checksum mismatch after load");
        println!(
            "[Rust CPU] Loaded {} | chars={} | boot={} | null_floor={:.4}",
            hcb.display(),
            hippo.char_vocab_size(),
            hippo.bootstrap_vocab_size(),
            hippo.surface_null_floor
        );

        // Item 3 SwapHead fluency check in pure Rust CPU
        let swap_pairs = [
            ("医生仔细检查了病人的体温。", "病人仔细检查了医生的体温。"),
            ("老师认真批改了学生的作业。", "学生认真批改了老师的作业。"),
            ("太阳每天从东方升起。", "东方每天从太阳升起。"),
            ("消防员迅速扑灭了大火。", "大火迅速扑灭了消防员。"),
            ("将军命令士兵巡夜。", "士兵命令将军巡夜。"),
        ];
        let mut sw_ok = 0usize;
        for (o, s) in swap_pairs {
            let e0 = hippo.read_sentence(o).fluency_energy;
            let e1 = hippo.read_sentence(s).fluency_energy;
            if e1 > e0 {
                sw_ok += 1;
            }
        }
        assert!(sw_ok >= 4, "Rust SwapHead failed: {}/5", sw_ok);

        // Item 4 Clean Commonsense-300 (200 mem + 100 trap) in pure Rust CPU
        let raw_bytes = std::process::Command::new("gzip")
            .args(["-dc", tsv_gz.to_str().unwrap()])
            .output()
            .expect("gzip -dc")
            .stdout;
        let text = String::from_utf8(raw_bytes).expect("utf8");
        let pairs: Vec<(&str, &str)> = text
            .lines()
            .filter_map(|ln| {
                let mut it = ln.split('\t');
                Some((it.next()?, it.next()?))
            })
            .collect();
        assert_eq!(pairs.len(), 300);

        for (_, a) in &pairs[..200] {
            hippo.memorize_new_sentence(a);
        }
        assert!(hippo.verify_frozen_0bit(), "0-bit checksum mutated after memorize!");

        let mut rec_ok = 0usize;
        for (i, (q, _)) in pairs[..200].iter().enumerate() {
            let hits = hippo.recall_materials(q, 1);
            if hits.first().map(|h| h.entry_id == i).unwrap_or(false) {
                rec_ok += 1;
            }
        }
        let mut ab_ok = 0usize;
        for (q, _) in &pairs[200..300] {
            if hippo.recall_materials(q, 1).is_empty() {
                ab_ok += 1;
            }
        }
        println!(
            "[Rust CPU Parity] Swap={}/5 | Clean Commonsense-300 Guarded Recall={}/200 ({:.1}%) | Abstain={}/100 ({:.1}%) | 0-bit={}",
            sw_ok,
            rec_ok,
            rec_ok as f64 / 2.0,
            ab_ok,
            ab_ok as f64,
            hippo.verify_frozen_0bit()
        );
        assert!(rec_ok >= 140, "Rust recall < 70%: {}/200", rec_ok);
        assert!(ab_ok >= 95, "Rust abstain < 95%: {}/100", ab_ok);
    }
}
