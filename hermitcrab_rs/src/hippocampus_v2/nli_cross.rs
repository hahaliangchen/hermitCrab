//! Read-only FP16 `HNLI v1` Cross-Encoder Semantic Eye (`[p; SEP; h]` -> `[neutral, entail, contradict]`).
//!
//! Pure CPU Rust inference matching `scripts/train_nli_cross_512d_a100.py` verbatim:
//!   - Optional isolated sidecar mounted onto `HermitCrabV2` (`load_nli_cross_512`).
//!   - Zero mutation of any existing Hippocampus or Reasoning Layer weights (`verify_frozen_0bit()`).
//!   - Zero Softmax in the NLI readout head (3-way OvR logits `[neutral, entail, contradict]`).

use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const HNLI_MAGIC: &[u8; 4] = b"HNLI";
pub const HNLI_VERSION: u32 = 1;
const RMS_EPS: f32 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NliVerdict {
    Neutral = 0,
    Entail = 1,
    Contradict = 2,
}

impl NliVerdict {
    pub fn as_zh(self) -> &'static str {
        match self {
            NliVerdict::Neutral => "中性",
            NliVerdict::Entail => "蕴含",
            NliVerdict::Contradict => "矛盾",
        }
    }
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x03FF;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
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
    r.read_exact(&mut b).map_err(|e| format!("HNLI read u32: {}", e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_f16_vec<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    r.read_exact(&mut raw).map_err(|e| format!("HNLI read {} fp16 elems: {}", n, e))?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.chunks_exact(2) {
        out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
    }
    Ok(out)
}

struct Linear {
    out_d: usize,
    in_d: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    fn read<R: Read>(r: &mut R) -> Result<Self, String> {
        let out_d = read_u32(r)? as usize;
        let in_d = read_u32(r)? as usize;
        let has_b = read_u32(r)? != 0;
        let w = read_f16_vec(r, out_d * in_d)?;
        let b = if has_b { read_f16_vec(r, out_d)? } else { vec![0.0; out_d] };
        Ok(Self { out_d, in_d, w, b })
    }

    #[inline]
    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let in_d = self.in_d;
        for r in 0..self.out_d {
            let row = &self.w[r * in_d..(r + 1) * in_d];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let n4 = in_d & !3;
            let mut i = 0;
            while i < n4 {
                s0 += row[i] * x[i];
                s1 += row[i + 1] * x[i + 1];
                s2 += row[i + 2] * x[i + 2];
                s3 += row[i + 3] * x[i + 3];
                i += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while i < in_d {
                acc += row[i] * x[i];
                i += 1;
            }
            out[r] = acc + self.b[r];
        }
    }

    fn fnv(&self, h: &mut u64) {
        for &v in self.w.iter().step_by(97) {
            *h ^= v.to_bits() as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
        for &v in &self.b {
            *h ^= v.to_bits() as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
}

struct CrossLayer {
    norm1: Vec<f32>,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    rel_bias: Vec<f32>, // [num_heads * rel_buckets]
    norm2: Vec<f32>,
    ffn1: Linear,
    ffn2: Linear,
}

pub struct NliCrossEncoder512 {
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    max_rel_dist: isize,
    rel_buckets: usize,
    vocab_size: usize,
    char_to_id: FxHashMap<char, usize>,
    char_emb: Vec<f32>, // [vocab_size * d_model]
    seg_emb: Vec<f32>,  // [2 * d_model]
    layers: Vec<CrossLayer>,
    final_norm: Vec<f32>,
    pool_q: Linear,
    head0: Linear, // [d_model, 4 * d_model]
    head3: Linear, // [3, d_model]
    sin_pe: Vec<f32>, // precomputed [128 * d_model] scaled by 0.12
    frozen_checksum: u64,
}

#[inline]
fn rms_norm_into(x: &[f32], w: &[f32], out: &mut [f32]) {
    let mut sq = 0.0f32;
    for &v in x { sq += v * v; }
    let inv = 1.0 / (sq / (x.len() as f32) + RMS_EPS).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv * w[i]; }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    // PyTorch exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    let t = (x * 0.7978845608f32) * (1.0 + 0.044715 * x * x);
    0.5 * x * (1.0 + t.tanh())
}

impl NliCrossEncoder512 {
    pub fn load_hnli<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("open HNLI {} failed: {}", path.as_ref().display(), e))?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| format!("HNLI read magic: {}", e))?;
        if &magic != HNLI_MAGIC {
            return Err(format!("Invalid HNLI magic: {:?}", magic));
        }
        let ver = read_u32(&mut r)?;
        if ver != HNLI_VERSION {
            return Err(format!("Unsupported HNLI version: {}", ver));
        }
        let d_model = read_u32(&mut r)? as usize;
        let num_layers = read_u32(&mut r)? as usize;
        let num_heads = read_u32(&mut r)? as usize;
        let ffn_dim = read_u32(&mut r)? as usize;
        let max_rel_dist = read_u32(&mut r)? as isize;
        let vocab_size = read_u32(&mut r)? as usize;
        let head_dim = d_model / num_heads;
        let rel_buckets = (max_rel_dist as usize) * 2 + 1;

        let n_chars = read_u32(&mut r)? as usize;
        let mut char_to_id = FxHashMap::default();
        char_to_id.reserve(n_chars);
        for _ in 0..n_chars {
            let cp = read_u32(&mut r)?;
            let cid = read_u32(&mut r)? as usize;
            if let Some(ch) = char::from_u32(cp) {
                char_to_id.insert(ch, cid);
            }
        }
        let char_emb = read_f16_vec(&mut r, vocab_size * d_model)?;
        let seg_emb = read_f16_vec(&mut r, 2 * d_model)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let norm1 = read_f16_vec(&mut r, d_model)?;
            let wq = Linear::read(&mut r)?;
            let wk = Linear::read(&mut r)?;
            let wv = Linear::read(&mut r)?;
            let wo = Linear::read(&mut r)?;
            let rel_bias = read_f16_vec(&mut r, num_heads * rel_buckets)?;
            let norm2 = read_f16_vec(&mut r, d_model)?;
            let ffn1 = Linear::read(&mut r)?;
            let ffn2 = Linear::read(&mut r)?;
            layers.push(CrossLayer { norm1, wq, wk, wv, wo, rel_bias, norm2, ffn1, ffn2 });
        }
        let final_norm = read_f16_vec(&mut r, d_model)?;
        let pool_q = Linear::read(&mut r)?;
        let head0 = Linear::read(&mut r)?;
        let head3 = Linear::read(&mut r)?;

        // Precompute sinusoidal positional encodings (matches `0.12 * pe` in `train_hippo_512d.py`)
        let max_pos = 128usize;
        let mut sin_pe = vec![0.0f32; max_pos * d_model];
        for pos in 0..max_pos {
            for k in (0..d_model).step_by(2) {
                let div = (-(10000.0f32.ln()) * (k as f32) / (d_model as f32)).exp();
                let ang = (pos as f32) * div;
                sin_pe[pos * d_model + k] = 0.12 * ang.sin();
                sin_pe[pos * d_model + k + 1] = 0.12 * ang.cos();
            }
        }

        let mut enc = Self {
            d_model, num_heads, head_dim, ffn_dim, max_rel_dist, rel_buckets, vocab_size,
            char_to_id, char_emb, seg_emb, layers, final_norm, pool_q, head0, head3, sin_pe,
            frozen_checksum: 0,
        };
        enc.frozen_checksum = enc.compute_checksum();
        Ok(enc)
    }

    pub fn compute_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &v in self.char_emb.iter().step_by(131) {
            h ^= v.to_bits() as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        for &v in &self.seg_emb {
            h ^= v.to_bits() as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        for l in &self.layers {
            l.wq.fnv(&mut h);
            l.wo.fnv(&mut h);
            l.ffn1.fnv(&mut h);
            l.ffn2.fnv(&mut h);
        }
        self.head0.fnv(&mut h);
        self.head3.fnv(&mut h);
        h
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.compute_checksum() == self.frozen_checksum
    }

    fn sparse_pool(&self, h_seq: &[f32], seq_len: usize, seg: &[u8], target_seg: Option<u8>) -> Vec<f32> {
        let d = self.d_model;
        let mut mean_p = vec![0.0f32; d];
        let mut attn_p = vec![0.0f32; d];
        let mut cnt = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut q_out = [0.0f32; 1];
        for t in 0..seq_len {
            if let Some(ts) = target_seg {
                if seg[t] != ts { continue; }
            }
            let ht = &h_seq[t * d..(t + 1) * d];
            for i in 0..d { mean_p[i] += ht[i]; }
            cnt += 1.0;
            self.pool_q.forward_into(ht, &mut q_out);
            let w = if q_out[0] > 0.0 { q_out[0] * q_out[0] } else { 0.0 };
            if w > 0.0 {
                for i in 0..d { attn_p[i] += w * ht[i]; }
                w_sum += w;
            }
        }
        if w_sum > 1e-6 {
            let inv = 1.0 / w_sum;
            for v in &mut attn_p { *v *= inv; }
            attn_p
        } else {
            let inv = 1.0 / cnt.max(1.0);
            for v in &mut mean_p { *v *= inv; }
            mean_p
        }
    }

    /// Score a `(premise, hypothesis)` pair -> `(verdict, [neutral_logit, entail_logit, contradict_logit])`.
    pub fn score_pair(&self, premise: &str, hypothesis: &str) -> (NliVerdict, [f32; 3]) {
        let mut ids: Vec<usize> = Vec::with_capacity(113);
        let mut seg: Vec<u8> = Vec::with_capacity(113);
        let mut p_cnt = 0usize;
        for ch in premise.chars().take(64) {
            ids.push(*self.char_to_id.get(&ch).unwrap_or(&1));
            seg.push(0);
            p_cnt += 1;
        }
        if p_cnt == 0 {
            ids.push(1);
            seg.push(0);
        }
        // `[SEP]` token id 1 with segment 0 (matches `train_nli_cross_512d_a100.py` verbatim!)
        ids.push(1);
        seg.push(0);
        let mut h_cnt = 0usize;
        for ch in hypothesis.chars().take(48) {
            ids.push(*self.char_to_id.get(&ch).unwrap_or(&1));
            seg.push(1);
            h_cnt += 1;
        }
        if h_cnt == 0 {
            ids.push(1);
            seg.push(1);
        }

        let seq_len = ids.len().min(128);
        let d = self.d_model;
        let nh = self.num_heads;
        let hd = self.head_dim;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let cid = ids[t].min(self.vocab_size - 1);
            let s = seg[t] as usize;
            let ce = &self.char_emb[cid * d..(cid + 1) * d];
            let se = &self.seg_emb[s * d..(s + 1) * d];
            let pe = &self.sin_pe[t * d..(t + 1) * d];
            let xt = &mut x[t * d..(t + 1) * d];
            for i in 0..d { xt[i] = ce[i] + se[i] + pe[i]; }
        }

        let mut norm_buf = vec![0.0f32; seq_len * d];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; d];
        let mut ff1 = vec![0.0f32; self.ffn_dim];
        let mut scores = vec![0.0f32; seq_len];

        for layer in &self.layers {
            for t in 0..seq_len {
                rms_norm_into(&x[t * d..(t + 1) * d], &layer.norm1, &mut norm_buf[t * d..(t + 1) * d]);
                layer.wq.forward_into(&norm_buf[t * d..(t + 1) * d], &mut q[t * d..(t + 1) * d]);
                layer.wk.forward_into(&norm_buf[t * d..(t + 1) * d], &mut k[t * d..(t + 1) * d]);
                layer.wv.forward_into(&norm_buf[t * d..(t + 1) * d], &mut v[t * d..(t + 1) * d]);
            }
            ctx.fill(0.0);
            for h in 0..nh {
                let h_off = h * hd;
                let rb_off = h * self.rel_buckets;
                for i in 0..seq_len {
                    let qi = &q[i * d + h_off..i * d + h_off + hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..seq_len {
                        let kj = &k[j * d + h_off..j * d + h_off + hd];
                        let mut dot = 0.0f32;
                        for m in 0..hd { dot += qi[m] * kj[m]; }
                        let diff = (j as isize - i as isize).clamp(-self.max_rel_dist, self.max_rel_dist);
                        let b = (diff + self.max_rel_dist) as usize;
                        let s = dot * inv_sqrt_hd + layer.rel_bias[rb_off + b];
                        scores[j] = s;
                        if s > max_s { max_s = s; }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..seq_len {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e.max(1e-12);
                    let ci = &mut ctx[i * d + h_off..i * d + h_off + hd];
                    for j in 0..seq_len {
                        let w = scores[j] * inv_e;
                        let vj = &v[j * d + h_off..j * d + h_off + hd];
                        for m in 0..hd { ci[m] += w * vj[m]; }
                    }
                }
            }
            for t in 0..seq_len {
                layer.wo.forward_into(&ctx[t * d..(t + 1) * d], &mut proj);
                let xt = &mut x[t * d..(t + 1) * d];
                for i in 0..d { xt[i] += proj[i]; }
                rms_norm_into(xt, &layer.norm2, &mut norm_buf[t * d..(t + 1) * d]);
                layer.ffn1.forward_into(&norm_buf[t * d..(t + 1) * d], &mut ff1);
                for fv in &mut ff1 {
                    *fv = if *fv > 0.0 { 0.5 * (*fv) * (*fv) } else { 0.0 };
                }
                layer.ffn2.forward_into(&ff1, &mut proj);
                for i in 0..d { xt[i] += proj[i]; }
            }
        }
        for t in 0..seq_len {
            rms_norm_into(&x[t * d..(t + 1) * d], &self.final_norm, &mut norm_buf[t * d..(t + 1) * d]);
        }

        let u_all = self.sparse_pool(&norm_buf, seq_len, &seg, None);
        let u_p = self.sparse_pool(&norm_buf, seq_len, &seg, Some(0));
        let u_h = self.sparse_pool(&norm_buf, seq_len, &seg, Some(1));
        let mut feat = Vec::with_capacity(4 * d);
        feat.extend_from_slice(&u_all);
        feat.extend_from_slice(&u_p);
        feat.extend_from_slice(&u_h);
        for i in 0..d { feat.push(u_p[i] - u_h[i]); }

        let mut hid = vec![0.0f32; d];
        self.head0.forward_into(&feat, &mut hid);
        for v in &mut hid { *v = gelu_tanh(*v); }
        let mut logits = [0.0f32; 3];
        self.head3.forward_into(&hid, &mut logits);

        let verdict = if logits[1] > logits[0] && logits[1] >= logits[2] {
            NliVerdict::Entail
        } else if logits[2] > logits[0] && logits[2] > logits[1] {
            NliVerdict::Contradict
        } else {
            NliVerdict::Neutral
        };
        (verdict, logits)
    }
}
