//! Pure-CPU FP16->FP32 KV-Cached Prefix-Causal Speaking Organ (`ChineseRealizer512V3`, `HCR3`).
//!
//! Strictly lives inside the Hippocampus module (`hippocampus_v2`):
//! - Shares the Hippocampus's exact character vocabulary (`char_to_id` / `id_to_char`), ZERO OOV!
//! - Never modifies a single bit of the frozen 512D BERT encoder (`HCB5`) or Reasoning Layer (`HCV2`).
//! - Uses an incremental KV-cache + `rayon`-accelerated matvecs so a 6L×512D (`~20.2M` params,
//!   `~38.5 MB` FP16 on disk) natural Chinese response decodes smoothly on pure CPU.

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const HCR3_MAGIC: &[u8; 4] = b"HCR3";
pub const HCR3_VERSION: u32 = 3;
const RMS_EPS: f32 = 1e-6;

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x03FF;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half -> normal f32
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("HCR3 read u32: {}", e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_f16_as_f32_vec<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    r.read_exact(&mut raw)
        .map_err(|e| format!("HCR3 read {} fp16 elems: {}", n, e))?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([ch[0], ch[1]]);
        out.push(f16_to_f32(bits));
    }
    Ok(out)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let n4 = n & !3;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[inline]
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

fn matvec_f32(weight: &[f32], bias: Option<&[f32]>, x: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    if out_dim >= 1024 {
        out.par_iter_mut().enumerate().for_each(|(o, dst)| {
            let row = &weight[o * in_dim..(o + 1) * in_dim];
            let b = bias.map(|bv| bv[o]).unwrap_or(0.0);
            *dst = dot_f32(row, x) + b;
        });
    } else {
        for o in 0..out_dim {
            let row = &weight[o * in_dim..(o + 1) * in_dim];
            let b = bias.map(|bv| bv[o]).unwrap_or(0.0);
            out[o] = dot_f32(row, x) + b;
        }
    }
}

#[derive(Debug, Clone)]
struct CausalLayer512 {
    norm1_w: Vec<f32>,
    wq: Vec<f32>, // [D, D]
    wk: Vec<f32>, // [D, D]
    wv: Vec<f32>, // [D, D]
    wo: Vec<f32>, // [D, D]
    norm2_w: Vec<f32>,
    ffn1_w: Vec<f32>, // [F, D]
    ffn1_b: Vec<f32>, // [F]
    ffn2_w: Vec<f32>, // [D, F]
    ffn2_b: Vec<f32>, // [D]
}

/// Pure-CPU KV-Cached Prefix-Causal 6L×512D Speaking Organ (`HCR3`).
#[derive(Debug, Clone)]
pub struct ChineseRealizer512V3 {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_len: usize,
    pub bos_id: usize,
    pub sep_id: usize,
    pub eos_id: usize,

    tok_emb: Vec<f32>, // [vocab_size * d_model] (tied with lm_head)
    pos_emb: Vec<f32>, // [max_len * d_model]
    layers: Vec<CausalLayer512>,
    final_norm_w: Vec<f32>,
    frozen_checksum: u64,
}

impl ChineseRealizer512V3 {
    pub fn load_hcr3<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("open HCR3 {} failed: {}", path.as_ref().display(), e))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("HCR3 read magic: {}", e))?;
        if &magic != HCR3_MAGIC {
            return Err(format!("Invalid HCR3 magic: {:?}", magic));
        }
        let ver = read_u32(&mut r)?;
        if ver != HCR3_VERSION {
            return Err(format!("Unsupported HCR3 version: {}", ver));
        }
        let vocab_size = read_u32(&mut r)? as usize;
        let d_model = read_u32(&mut r)? as usize;
        let n_layers = read_u32(&mut r)? as usize;
        let n_heads = read_u32(&mut r)? as usize;
        let ffn_dim = read_u32(&mut r)? as usize;
        let max_len = read_u32(&mut r)? as usize;
        let bos_id = read_u32(&mut r)? as usize;
        let sep_id = read_u32(&mut r)? as usize;
        let eos_id = read_u32(&mut r)? as usize;
        if d_model == 0 || n_heads == 0 || d_model % n_heads != 0 {
            return Err(format!("Invalid HCR3 dims: d={} h={}", d_model, n_heads));
        }
        let head_dim = d_model / n_heads;

        let tok_emb = read_f16_as_f32_vec(&mut r, vocab_size * d_model)?;
        let pos_emb = read_f16_as_f32_vec(&mut r, max_len * d_model)?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let norm1_w = read_f16_as_f32_vec(&mut r, d_model)?;
            let wq = read_f16_as_f32_vec(&mut r, d_model * d_model)?;
            let wk = read_f16_as_f32_vec(&mut r, d_model * d_model)?;
            let wv = read_f16_as_f32_vec(&mut r, d_model * d_model)?;
            let wo = read_f16_as_f32_vec(&mut r, d_model * d_model)?;
            let norm2_w = read_f16_as_f32_vec(&mut r, d_model)?;
            let ffn1_w = read_f16_as_f32_vec(&mut r, ffn_dim * d_model)?;
            let ffn1_b = read_f16_as_f32_vec(&mut r, ffn_dim)?;
            let ffn2_w = read_f16_as_f32_vec(&mut r, d_model * ffn_dim)?;
            let ffn2_b = read_f16_as_f32_vec(&mut r, d_model)?;
            layers.push(CausalLayer512 {
                norm1_w,
                wq,
                wk,
                wv,
                wo,
                norm2_w,
                ffn1_w,
                ffn1_b,
                ffn2_w,
                ffn2_b,
            });
        }
        let final_norm_w = read_f16_as_f32_vec(&mut r, d_model)?;

        let mut model = Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            head_dim,
            ffn_dim,
            max_len,
            bos_id,
            sep_id,
            eos_id,
            tok_emb,
            pos_emb,
            layers,
            final_norm_w,
            frozen_checksum: 0,
        };
        model.frozen_checksum = model.compute_checksum();
        Ok(model)
    }

    fn compute_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, slice: &[f32]| {
            for &v in slice.iter().step_by(17) {
                *h = h.rotate_left(7) ^ (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        };
        mix(&mut h, &self.tok_emb);
        mix(&mut h, &self.pos_emb);
        for l in &self.layers {
            mix(&mut h, &l.wq);
            mix(&mut h, &l.ffn2_w);
        }
        mix(&mut h, &self.final_norm_w);
        h
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.compute_checksum() == self.frozen_checksum
    }

    /// Single-step incremental KV-cached forward pass for token `tok_id` at position `pos`.
    fn step_token(
        &self,
        tok_id: usize,
        pos: usize,
        k_cache: &mut [Vec<Vec<f32>>],
        v_cache: &mut [Vec<Vec<f32>>],
        x: &mut [f32],
        h: &mut [f32],
        q: &mut [f32],
        attn_out: &mut [f32],
        proj_out: &mut [f32],
        ffn_mid: &mut [f32],
    ) {
        let d = self.d_model;
        let tid = tok_id.min(self.vocab_size - 1);
        let pid = pos.min(self.max_len - 1);
        let te = &self.tok_emb[tid * d..(tid + 1) * d];
        let pe = &self.pos_emb[pid * d..(pid + 1) * d];
        for i in 0..d {
            x[i] = te[i] + pe[i];
        }

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let nh = self.n_heads;
        let hd = self.head_dim;

        for (li, layer) in self.layers.iter().enumerate() {
            rmsnorm_f32(x, &layer.norm1_w, h);
            matvec_f32(&layer.wq, None, h, q);
            let mut k_vec = vec![0.0f32; d];
            let mut v_vec = vec![0.0f32; d];
            matvec_f32(&layer.wk, None, h, &mut k_vec);
            matvec_f32(&layer.wv, None, h, &mut v_vec);
            k_cache[li].push(k_vec);
            v_cache[li].push(v_vec);

            let seq_len = k_cache[li].len();
            attn_out.fill(0.0);
            let mut scores = vec![0.0f32; seq_len];

            for head in 0..nh {
                let hoff = head * hd;
                let qh = &q[hoff..hoff + hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &k_cache[li][t][hoff..hoff + hd];
                    let s = dot_f32(qh, kh) * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let dst = &mut attn_out[hoff..hoff + hd];
                for t in 0..seq_len {
                    let w = scores[t] * inv_sum;
                    let vh = &v_cache[li][t][hoff..hoff + hd];
                    for j in 0..hd {
                        dst[j] += w * vh[j];
                    }
                }
            }

            matvec_f32(&layer.wo, None, attn_out, proj_out);
            for i in 0..d {
                x[i] += proj_out[i];
            }

            rmsnorm_f32(x, &layer.norm2_w, h);
            matvec_f32(&layer.ffn1_w, Some(&layer.ffn1_b), h, ffn_mid);
            for v in ffn_mid.iter_mut() {
                let x_v = *v;
                *v = x_v / (1.0 + (-x_v).exp()); // SiLU
            }
            matvec_f32(&layer.ffn2_w, Some(&layer.ffn2_b), ffn_mid, proj_out);
            for i in 0..d {
                x[i] += proj_out[i];
            }
        }
    }

    /// Generate natural Chinese text from a symbolic prompt using KV-cached greedy decoding
    /// with 48-token mild repetition penalty and Hard No-Repeat N-gram Blocking (`no_repeat_ngram`).
    pub fn generate(
        &self,
        prompt: &str,
        char_to_id: &FxHashMap<char, usize>,
        id_to_char: &[char],
        max_new_tokens: usize,
        repetition_penalty: f32,
    ) -> String {
        self.generate_with_guard(prompt, char_to_id, id_to_char, max_new_tokens, repetition_penalty, 6)
    }

    pub fn generate_with_guard(
        &self,
        prompt: &str,
        char_to_id: &FxHashMap<char, usize>,
        id_to_char: &[char],
        max_new_tokens: usize,
        repetition_penalty: f32,
        no_repeat_ngram: usize,
    ) -> String {
        let d = self.d_model;
        let max_prefix = self.max_len.saturating_sub(max_new_tokens + 2);
        let mut prefix: Vec<usize> = Vec::with_capacity(prompt.chars().count().min(max_prefix) + 2);
        prefix.push(self.bos_id);
        for ch in prompt.chars().take(max_prefix) {
            prefix.push(*char_to_id.get(&ch).unwrap_or(&1));
        }
        prefix.push(self.sep_id);

        let mut k_cache: Vec<Vec<Vec<f32>>> = (0..self.n_layers)
            .map(|_| Vec::with_capacity(self.max_len))
            .collect();
        let mut v_cache: Vec<Vec<Vec<f32>>> = (0..self.n_layers)
            .map(|_| Vec::with_capacity(self.max_len))
            .collect();

        let mut x = vec![0.0f32; d];
        let mut h = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut proj_out = vec![0.0f32; d];
        let mut ffn_mid = vec![0.0f32; self.ffn_dim];
        let mut logits = vec![0.0f32; self.vocab_size];

        let mut pos = 0usize;
        for &tid in &prefix {
            self.step_token(
                tid,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut x,
                &mut h,
                &mut q,
                &mut attn_out,
                &mut proj_out,
                &mut ffn_mid,
            );
            pos += 1;
        }

        let mut gen: Vec<usize> = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            if pos >= self.max_len {
                break;
            }
            rmsnorm_f32(&x, &self.final_norm_w, &mut h);
            matvec_f32(&self.tok_emb, None, &h, &mut logits);

            // 1. Mild repetition penalty over last 48 generated tokens
            if repetition_penalty > 1.0 && !gen.is_empty() {
                let start = gen.len().saturating_sub(48);
                let mut seen = Vec::new();
                for &pid in &gen[start..] {
                    if !seen.contains(&pid) {
                        seen.push(pid);
                        if logits[pid] > 0.0 {
                            logits[pid] /= repetition_penalty;
                        } else {
                            logits[pid] *= repetition_penalty;
                        }
                    }
                }
            }

            // 2. Hard No-Repeat N-gram blocking on generated text (kills sentence loops!)
            if no_repeat_ngram >= 3 && gen.len() >= no_repeat_ngram {
                let k = no_repeat_ngram - 1;
                let tail = &gen[gen.len() - k..];
                for i in 0..=(gen.len() - no_repeat_ngram) {
                    if &gen[i..i + k] == tail {
                        let banned = gen[i + k];
                        if banned < logits.len() {
                            logits[banned] = f32::NEG_INFINITY;
                        }
                    }
                }
            }

            logits[0] = f32::NEG_INFINITY;
            logits[1] = f32::NEG_INFINITY;
            logits[self.bos_id] = f32::NEG_INFINITY;
            logits[self.sep_id] = f32::NEG_INFINITY;

            let mut best_id = self.eos_id;
            let mut best_val = f32::NEG_INFINITY;
            for (vid, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = vid;
                }
            }
            if best_id == self.eos_id {
                break;
            }
            gen.push(best_id);
            self.step_token(
                best_id,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut x,
                &mut h,
                &mut q,
                &mut attn_out,
                &mut proj_out,
                &mut ffn_mid,
            );
            pos += 1;
        }

        let mut out = String::with_capacity(gen.len() * 3);
        for id in gen {
            if let Some(&ch) = id_to_char.get(id) {
                if ch != '\0' {
                    out.push(ch);
                }
            }
        }
        out
    }

    /// Interactive multi-step tool-calling KV-cached decoding for **Math Hippocampus #2**:
    /// Whenever the neural planner finishes emitting `[CALL:...]` at `]`, immediately executes
    /// the deterministic Rust `math_kernel::exec_math_call(...)`, injects `[RET:<exact_value>]`
    /// directly into the incremental KV-cache, and continues generating the next step until `<EOS>`.
    /// Returns `(full_trace, executed_tool_calls)`.
    pub fn generate_interactive_math(
        &self,
        prompt: &str,
        char_to_id: &FxHashMap<char, usize>,
        id_to_char: &[char],
        max_new_tokens: usize,
        max_tool_calls: usize,
    ) -> (String, Vec<crate::hippocampus_v2::math_kernel::MathCallResult>) {
        use crate::hippocampus_v2::math_kernel::{exec_math_call, MathCallResult};

        let d = self.d_model;
        let max_prefix = self.max_len.saturating_sub(max_new_tokens + 2);
        let mut prefix: Vec<usize> = Vec::with_capacity(prompt.chars().count().min(max_prefix) + 2);
        prefix.push(self.bos_id);
        for ch in prompt.chars().take(max_prefix) {
            prefix.push(*char_to_id.get(&ch).unwrap_or(&1));
        }
        prefix.push(self.sep_id);

        let mut k_cache: Vec<Vec<Vec<f32>>> = (0..self.n_layers)
            .map(|_| Vec::with_capacity(self.max_len))
            .collect();
        let mut v_cache: Vec<Vec<Vec<f32>>> = (0..self.n_layers)
            .map(|_| Vec::with_capacity(self.max_len))
            .collect();

        let mut x = vec![0.0f32; d];
        let mut h = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut proj_out = vec![0.0f32; d];
        let mut ffn_mid = vec![0.0f32; self.ffn_dim];
        let mut logits = vec![0.0f32; self.vocab_size];

        let mut pos = 0usize;
        for &tid in &prefix {
            self.step_token(
                tid,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut x,
                &mut h,
                &mut q,
                &mut attn_out,
                &mut proj_out,
                &mut ffn_mid,
            );
            pos += 1;
        }

        let mut out = String::with_capacity(max_new_tokens * 3);
        let mut calls: Vec<MathCallResult> = Vec::new();
        let mut step_cnt = 0usize;

        while step_cnt < max_new_tokens && pos < self.max_len {
            rmsnorm_f32(&x, &self.final_norm_w, &mut h);
            matvec_f32(&self.tok_emb, None, &h, &mut logits);

            logits[0] = f32::NEG_INFINITY;
            logits[1] = f32::NEG_INFINITY;
            logits[self.bos_id] = f32::NEG_INFINITY;
            logits[self.sep_id] = f32::NEG_INFINITY;

            let mut best_id = self.eos_id;
            let mut best_val = f32::NEG_INFINITY;
            for (vid, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = vid;
                }
            }
            if best_id == self.eos_id {
                break;
            }
            self.step_token(
                best_id,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut x,
                &mut h,
                &mut q,
                &mut attn_out,
                &mut proj_out,
                &mut ffn_mid,
            );
            pos += 1;
            step_cnt += 1;

            let ch = id_to_char.get(best_id).copied().unwrap_or('\0');
            if ch != '\0' {
                out.push(ch);
            }

            // Intercept `[CALL:...]` the instant `]` closes -> execute deterministic Rust math_kernel!
            if ch == ']' && calls.len() < max_tool_calls {
                if let Some(call_idx) = out.rfind("[CALL:") {
                    let body_slice = &out[call_idx + 6..out.len() - 1];
                    if !body_slice.contains(']') {
                        let inject = match exec_math_call(body_slice) {
                            Ok(res) => {
                                let ret_tag = if let Some(chk) = res.passed_check {
                                    if chk {
                                        "[RET:PASS]".to_string()
                                    } else {
                                        "[RET:FAIL]".to_string()
                                    }
                                } else {
                                    format!("[RET:{}]", res.value_str)
                                };
                                calls.push(res);
                                ret_tag
                            }
                            Err(_) => "[RET:ERR]".to_string(),
                        };
                        for ich in inject.chars() {
                            if pos >= self.max_len {
                                break;
                            }
                            let tid = *char_to_id.get(&ich).unwrap_or(&1);
                            self.step_token(
                                tid,
                                pos,
                                &mut k_cache,
                                &mut v_cache,
                                &mut x,
                                &mut h,
                                &mut q,
                                &mut attn_out,
                                &mut proj_out,
                                &mut ffn_mid,
                            );
                            pos += 1;
                            out.push(ich);
                        }
                    }
                }
            }
        }
        (out, calls)
    }
}
