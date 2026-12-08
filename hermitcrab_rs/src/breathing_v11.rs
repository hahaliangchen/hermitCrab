//! Phase 11: CLEAN-SHEET FROM-SCRATCH PRETRAINING of the Native Plan A Brain!
//!   ZERO Phase 3 old weights! Starts from 0-word open dynamic vocabulary!
//!
//! Architecture (`192D / 64x3D` + Dual-Orthogonal-Axis `ProjRestoreLayer2Axis` with `M_GATES = 128`):
//!   - Stage 0 (Open-Vocab Streaming Masked Cloze Pretraining on 1.26 GB Local Chinese Corpora):
//!       Streams ~800k diverse full sentences (Wikipedia CN 501MB + Chinese Reasoning + Baike QA +
//!       BELLE + Commonsense + COIG + History) x 2 passes = ~3.2M masked cloze predictions!
//!       At each masked slot, the 3-Layer Plan A Brain predicts a contextual 192D (64x3D) state and
//!       scores 16 open-vocab candidates (true word + 1 same-sentence hard distractor + 14 in-batch
//!       negatives) — ZERO fixed-vocab Softmax, dynamic unlimited open vocabulary, pure 24-core CPU!
//!   - Stage 1 (Balanced 2x Native OCNLI + CMNLI Fine-Tuning, 6 Epochs):
//!       Transfers the freshly pretrained 3-Layer Plan A Brain + open-vocab word atoms directly into
//!       Cross-Space Discrepancy Breathing (GateDrop = 0.14), saving checkpoints cleanly!
//!   - Stage 2 (Anti-Memorization Full-Passage LogiQA 2.0):
//!       Zero-Shot + Frozen-Vocab (`bb_lr = 0.0`, GateDrop = 0.25, RoomDrop = 0.25, NLI Replay 1/10)
//!       + Passage-Ablation Check + Unseen MLM & OCNLI Retention Audits!
//!
//! Total Interaction Model: ~191k params (~1.49 MB) — 270x smaller than BERT-base!
//! ZERO hardcoded bridges/rules | ZERO Softmax Attention | ZERO fixed vocab (`AGENTS.md`).

use crate::breathing_cross::format_breakdown;
use crate::breathing_scale::{eval_probes, DilatedAtomGrads, DilatedBreathingTree};
use crate::math3d::*;
use jieba_rs::Jieba;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

const N_HEADS: usize = 8;
const K_SLOTS: usize = 6;
const M_GATES: usize = 128; // Upgraded 128 ReLU^2 gates in the 128D (2-axis x 64 rooms) independent space!
const EPS_ATTN: f64 = 0.08;
const EPS_SPOT: f64 = 0.15;
const MLM_TEMP: f64 = 10.0;
const NLI_TEMP: f64 = 4.0;
const MC_TEMP: f64 = 4.0;
const MLM_CANDS: usize = 16; // 16-way Open-Vocab Masked Cloze (random = 6.25%)
const MAX_MLM_T: usize = 36;
const MAX_NLI_P: usize = 40;
const MAX_NLI_H: usize = 28;
const MAX_LOGIQA_P: usize = 112;
const MAX_LOGIQA_QO: usize = 48;
const MASK_TOKEN_STR: &str = "[MASK]";
const MASK_ID: u32 = 0;

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn mat3t_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn eye3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[inline]
fn tangent_proj(g_u: [f64; 3], raw: [f64; 3], u: [f64; 3]) -> [f64; 3] {
    let n = norm3(raw);
    if n <= 1e-8 {
        return [0.0; 3];
    }
    let pr = dot3(g_u, u);
    scale3(add3(g_u, scale3(u, -pr)), 1.0 / n)
}

#[inline]
fn orthonormalize_pair(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let p0 = unit3(a);
    let mut p1 = sub3(b, scale3(p0, dot3(b, p0)));
    if norm3(p1) < 1e-6 {
        let fb = if p0[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        p1 = sub3(fb, scale3(p0, dot3(fb, p0)));
    }
    (p0, unit3(p1))
}

#[inline]
fn rope3d(pos: usize, head: usize) -> [[f64; 3]; 3] {
    let p = pos as f64;
    let freq = 0.22 + 0.08 * ((head % 16) as f64);
    let a = p * freq;
    let b = p * (freq * 0.618);
    let (ca, sa) = (a.cos(), a.sin());
    let (cb, sb) = (b.cos(), b.sin());
    [
        [ca, -sa, 0.0],
        [cb * sa, cb * ca, -sb],
        [sb * sa, sb * ca, cb],
    ]
}

#[inline]
fn adamw_scalar(p: &mut f64, g: f64, m1: &mut f64, m2: &mut f64, lr: f64, wd: f64, bc1: f64, bc2: f64, decay: bool) {
    let gg = g.clamp(-5.0, 5.0);
    *m1 = 0.9 * (*m1) + 0.1 * gg;
    *m2 = 0.999 * (*m2) + 0.001 * gg * gg;
    if decay {
        *p *= 1.0 - lr * wd;
    }
    *p = (*p - lr * (*m1 / bc1) / ((*m2 / bc2).sqrt() + 1e-8)).clamp(-4.0, 4.0);
}

fn make_gate_drop_mask(m_n: usize, drop_rate: f64, seed: u64) -> Vec<f64> {
    if drop_rate <= 0.0 {
        return vec![1.0; m_n];
    }
    let mut rng = FastRng::new(seed);
    let ks = 1.0 / (1.0 - drop_rate);
    let mut mask = Vec::with_capacity(m_n);
    for _ in 0..m_n {
        mask.push(if rng.next_f64() < drop_rate { 0.0 } else { ks });
    }
    mask
}

// ============================================================================
// Part 0: Dual-Orthogonal-Axis `ProjRestoreLayerV11` (2-Axis -> 128D Space -> Restore 3D)
// ============================================================================

#[derive(Clone)]
pub struct ProjRestoreLayerV11 {
    pub h_n: usize,
    pub m_n: usize,
    pub p_axis: Vec<[[f64; 3]; 2]>,
    pub w_in: Vec<f64>,
    pub b_in: Vec<f64>,
    pub w_out: Vec<f64>,
}

#[derive(Clone)]
struct ProjRestoreGrad11 {
    p_axis: Vec<[[f64; 3]; 2]>,
    w_in: Vec<f64>,
    b_in: Vec<f64>,
    w_out: Vec<f64>,
}

struct ProjTokCache11 {
    s_in: Vec<f64>,
    z_gate: Vec<f64>,
    a_gate: Vec<f64>,
    active_m: Vec<usize>,
    ds: Vec<f64>,
    raw_out: Vec<[f64; 3]>,
    u_out: Vec<[f64; 3]>,
}

impl ProjRestoreGrad11 {
    fn zero(h_n: usize, m_n: usize) -> Self {
        let s_dim = 2 * h_n;
        Self {
            p_axis: vec![[[0.0; 3]; 2]; h_n],
            w_in: vec![0.0; m_n * s_dim],
            b_in: vec![0.0; m_n],
            w_out: vec![0.0; s_dim * m_n],
        }
    }

    fn add_assign(&mut self, o: &Self) {
        for h in 0..self.p_axis.len() {
            self.p_axis[h][0] = add3(self.p_axis[h][0], o.p_axis[h][0]);
            self.p_axis[h][1] = add3(self.p_axis[h][1], o.p_axis[h][1]);
        }
        for i in 0..self.w_in.len() { self.w_in[i] += o.w_in[i]; }
        for i in 0..self.b_in.len() { self.b_in[i] += o.b_in[i]; }
        for i in 0..self.w_out.len() { self.w_out[i] += o.w_out[i]; }
    }
}

impl ProjRestoreLayerV11 {
    pub fn num_params(h_n: usize, m_n: usize) -> usize {
        let s_dim = 2 * h_n;
        h_n * 6 + m_n * s_dim + m_n + s_dim * m_n
    }

    pub fn new(h_n: usize, m_n: usize, rng: &mut FastRng) -> Self {
        let s_dim = 2 * h_n;
        let p_axis = (0..h_n)
            .map(|_| {
                let a = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
                let b = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
                let (p0, p1) = orthonormalize_pair(a, b);
                [p0, p1]
            })
            .collect();
        let w_in = (0..m_n * s_dim).map(|_| rng.next_normal() * 0.65).collect();
        let b_in = vec![0.05; m_n];
        let w_out = (0..s_dim * m_n).map(|_| rng.next_normal() * 0.06).collect();
        Self { h_n, m_n, p_axis, w_in, b_in, w_out }
    }

    fn forward_one(&self, u_in: &[[f64; 3]], drop_mask: &[f64]) -> ProjTokCache11 {
        let h_n = self.h_n;
        let m_n = self.m_n;
        let s_dim = 2 * h_n;
        let inv_ss = 1.0 / (s_dim as f64).sqrt();
        let inv_sm = 1.0 / (m_n as f64).sqrt();

        let mut s_in = vec![0.0; s_dim];
        for h in 0..h_n {
            s_in[2 * h] = dot3(self.p_axis[h][0], u_in[h]);
            s_in[2 * h + 1] = dot3(self.p_axis[h][1], u_in[h]);
        }

        let mut z_gate = vec![0.0; m_n];
        let mut a_gate = vec![0.0; m_n];
        let mut active_m = Vec::with_capacity(m_n);
        for m in 0..m_n {
            let dm = drop_mask[m];
            if dm == 0.0 { continue; }
            let row = &self.w_in[m * s_dim..(m + 1) * s_dim];
            let mut acc = 0.0;
            for c in 0..s_dim { acc += row[c] * s_in[c]; }
            let z = self.b_in[m] + acc * inv_ss;
            z_gate[m] = z;
            if z > 0.0 {
                let q = z * z;
                a_gate[m] = dm * (q / (1.0 + 0.1 * q));
                active_m.push(m);
            }
        }

        let mut ds = vec![0.0; s_dim];
        for c in 0..s_dim {
            let row = &self.w_out[c * m_n..(c + 1) * m_n];
            let mut acc = 0.0;
            for &m in &active_m { acc += row[m] * a_gate[m]; }
            ds[c] = acc * inv_sm;
        }

        let mut raw_out = vec![[0.0; 3]; h_n];
        let mut u_out = vec![[0.0; 3]; h_n];
        for h in 0..h_n {
            let d0 = ds[2 * h];
            let d1 = ds[2 * h + 1];
            let p0 = self.p_axis[h][0];
            let p1 = self.p_axis[h][1];
            let raw = [
                u_in[h][0] + d0 * p0[0] + d1 * p1[0],
                u_in[h][1] + d0 * p0[1] + d1 * p1[1],
                u_in[h][2] + d0 * p0[2] + d1 * p1[2],
            ];
            raw_out[h] = raw;
            u_out[h] = unit3(raw);
        }

        ProjTokCache11 { s_in, z_gate, a_gate, active_m, ds, raw_out, u_out }
    }

    fn backward_one(
        &self,
        u_in: &[[f64; 3]],
        cache: &ProjTokCache11,
        drop_mask: &[f64],
        g_u_out: &[[f64; 3]],
        grads: &mut ProjRestoreGrad11,
    ) -> Vec<[f64; 3]> {
        let h_n = self.h_n;
        let m_n = self.m_n;
        let s_dim = 2 * h_n;
        let inv_ss = 1.0 / (s_dim as f64).sqrt();
        let inv_sm = 1.0 / (m_n as f64).sqrt();

        let mut g_u_in = vec![[0.0; 3]; h_n];
        let mut g_ds = vec![0.0; s_dim];

        for h in 0..h_n {
            let graw = tangent_proj(g_u_out[h], cache.raw_out[h], cache.u_out[h]);
            g_u_in[h] = graw;
            let p0 = self.p_axis[h][0];
            let p1 = self.p_axis[h][1];
            g_ds[2 * h] = dot3(graw, p0);
            g_ds[2 * h + 1] = dot3(graw, p1);
            let d0 = cache.ds[2 * h];
            let d1 = cache.ds[2 * h + 1];
            grads.p_axis[h][0][0] += graw[0] * d0;
            grads.p_axis[h][0][1] += graw[1] * d0;
            grads.p_axis[h][0][2] += graw[2] * d0;
            grads.p_axis[h][1][0] += graw[0] * d1;
            grads.p_axis[h][1][1] += graw[1] * d1;
            grads.p_axis[h][1][2] += graw[2] * d1;
        }

        if cache.active_m.is_empty() {
            return g_u_in;
        }

        let mut g_a = vec![0.0; m_n];
        for c in 0..s_dim {
            let gd = g_ds[c] * inv_sm;
            let base = c * m_n;
            let row = &self.w_out[base..base + m_n];
            let grow = &mut grads.w_out[base..base + m_n];
            for &m in &cache.active_m {
                grow[m] += gd * cache.a_gate[m];
                g_a[m] += gd * row[m];
            }
        }

        let mut g_s = vec![0.0; s_dim];
        for &m in &cache.active_m {
            let z = cache.z_gate[m];
            let dm = drop_mask[m];
            let den = 1.0 + 0.1 * z * z;
            let gz = g_a[m] * dm * (2.0 * z) / (den * den);
            grads.b_in[m] += gz;
            let gzs = gz * inv_ss;
            let base = m * s_dim;
            let row = &self.w_in[base..base + s_dim];
            let grow = &mut grads.w_in[base..base + s_dim];
            for c in 0..s_dim {
                grow[c] += gzs * cache.s_in[c];
                g_s[c] += gzs * row[c];
            }
        }

        for h in 0..h_n {
            let gs0 = g_s[2 * h];
            let gs1 = g_s[2 * h + 1];
            let p0 = self.p_axis[h][0];
            let p1 = self.p_axis[h][1];
            let uh = u_in[h];
            g_u_in[h][0] += p0[0] * gs0 + p1[0] * gs1;
            g_u_in[h][1] += p0[1] * gs0 + p1[1] * gs1;
            g_u_in[h][2] += p0[2] * gs0 + p1[2] * gs1;
            grads.p_axis[h][0][0] += uh[0] * gs0;
            grads.p_axis[h][0][1] += uh[1] * gs0;
            grads.p_axis[h][0][2] += uh[2] * gs0;
            grads.p_axis[h][1][0] += uh[0] * gs1;
            grads.p_axis[h][1][1] += uh[1] * gs1;
            grads.p_axis[h][1][2] += uh[2] * gs1;
        }

        g_u_in
    }

    fn apply_adamw(
        &mut self,
        g: &ProjRestoreGrad11,
        m1: &mut ProjRestoreGrad11,
        m2: &mut ProjRestoreGrad11,
        inv_a: f64,
        lr: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
    ) {
        for h in 0..self.h_n {
            for ax in 0..2 {
                for r in 0..3 {
                    adamw_scalar(
                        &mut self.p_axis[h][ax][r], g.p_axis[h][ax][r] * inv_a,
                        &mut m1.p_axis[h][ax][r], &mut m2.p_axis[h][ax][r],
                        lr, 0.0, bc1, bc2, false,
                    );
                }
            }
            let (p0, p1) = orthonormalize_pair(self.p_axis[h][0], self.p_axis[h][1]);
            self.p_axis[h][0] = p0;
            self.p_axis[h][1] = p1;
        }
        for i in 0..self.w_in.len() {
            adamw_scalar(&mut self.w_in[i], g.w_in[i] * inv_a, &mut m1.w_in[i], &mut m2.w_in[i], lr, wd, bc1, bc2, true);
        }
        for i in 0..self.b_in.len() {
            adamw_scalar(&mut self.b_in[i], g.b_in[i] * inv_a, &mut m1.b_in[i], &mut m2.b_in[i], lr, 0.0, bc1, bc2, false);
        }
        for i in 0..self.w_out.len() {
            adamw_scalar(&mut self.w_out[i], g.w_out[i] * inv_a, &mut m1.w_out[i], &mut m2.w_out[i], lr, wd, bc1, bc2, true);
        }
    }

    fn write_binary(&self, w: &mut BufWriter<File>) -> std::io::Result<()> {
        w.write_all(&(self.h_n as u32).to_le_bytes())?;
        w.write_all(&(self.m_n as u32).to_le_bytes())?;
        for h in 0..self.h_n {
            for ax in 0..2 {
                for r in 0..3 { w.write_all(&self.p_axis[h][ax][r].to_le_bytes())?; }
            }
        }
        for &v in &self.w_in { w.write_all(&v.to_le_bytes())?; }
        for &v in &self.b_in { w.write_all(&v.to_le_bytes())?; }
        for &v in &self.w_out { w.write_all(&v.to_le_bytes())?; }
        Ok(())
    }

    fn read_binary(r: &mut BufReader<File>) -> std::io::Result<Self> {
        let ru32 = |r: &mut BufReader<File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b))
        };
        let rf = |r: &mut BufReader<File>| -> std::io::Result<f64> {
            let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(f64::from_le_bytes(b))
        };
        let h_n = ru32(r)? as usize;
        let m_n = ru32(r)? as usize;
        let s_dim = 2 * h_n;
        let mut p_axis = vec![[[0.0; 3]; 2]; h_n];
        for h in 0..h_n {
            for ax in 0..2 {
                for row in 0..3 { p_axis[h][ax][row] = rf(r)?; }
            }
        }
        let mut w_in = vec![0.0; m_n * s_dim];
        for v in &mut w_in { *v = rf(r)?; }
        let mut b_in = vec![0.0; m_n];
        for v in &mut b_in { *v = rf(r)?; }
        let mut w_out = vec![0.0; s_dim * m_n];
        for v in &mut w_out { *v = rf(r)?; }
        Ok(Self { h_n, m_n, p_axis, w_in, b_in, w_out })
    }
}

// ============================================================================
// Part 1: 3-Layer Cross-Space Self-Breathing + Dual-Axis `ProjRestoreLayerV11`
// ============================================================================

#[derive(Clone)]
pub struct SelfAtomV11 {
    pub w_sq: [[f64; 3]; 3],
    pub w_sk: [[f64; 3]; 3],
    pub w_sv: [[f64; 3]; 3],
    pub d_ffn: [f64; 3],
    pub b_ffn: f64,
    pub m_ffn: [[f64; 3]; K_SLOTS],
}

impl SelfAtomV11 {
    pub const NUM_PARAMS: usize = 9 + 9 + 9 + 3 + 1 + 18;

    fn new(rng: &mut FastRng) -> Self {
        let mut w_sv = [[0.0; 3]; 3];
        for r in 0..3 {
            w_sv[r][r] = 0.30;
            for c in 0..3 { w_sv[r][c] += rng.next_normal() * 0.10; }
        }
        let mut m_ffn = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
            m_ffn[p] = scale3(unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]), 0.20);
        }
        Self {
            w_sq: eye3(), w_sk: eye3(), w_sv,
            d_ffn: unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
            b_ffn: 0.0, m_ffn,
        }
    }

    fn zero() -> Self {
        Self {
            w_sq: [[0.0; 3]; 3], w_sk: [[0.0; 3]; 3], w_sv: [[0.0; 3]; 3],
            d_ffn: [0.0; 3], b_ffn: 0.0, m_ffn: [[0.0; 3]; K_SLOTS],
        }
    }

    fn add_assign(&mut self, o: &Self) {
        self.b_ffn += o.b_ffn;
        for r in 0..3 {
            self.d_ffn[r] += o.d_ffn[r];
            for c in 0..3 {
                self.w_sq[r][c] += o.w_sq[r][c];
                self.w_sk[r][c] += o.w_sk[r][c];
                self.w_sv[r][c] += o.w_sv[r][c];
            }
        }
        for p in 0..K_SLOTS {
            for r in 0..3 { self.m_ffn[p][r] += o.m_ffn[p][r]; }
        }
    }

    fn apply_adamw(&mut self, g: &Self, m1: &mut Self, m2: &mut Self, inv_a: f64, lr: f64, wd: f64, bc1: f64, bc2: f64) {
        adamw_scalar(&mut self.b_ffn, g.b_ffn * inv_a, &mut m1.b_ffn, &mut m2.b_ffn, lr, wd, bc1, bc2, false);
        for r in 0..3 {
            adamw_scalar(&mut self.d_ffn[r], g.d_ffn[r] * inv_a, &mut m1.d_ffn[r], &mut m2.d_ffn[r], lr, wd, bc1, bc2, true);
            for c in 0..3 {
                adamw_scalar(&mut self.w_sq[r][c], g.w_sq[r][c] * inv_a, &mut m1.w_sq[r][c], &mut m2.w_sq[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_sk[r][c], g.w_sk[r][c] * inv_a, &mut m1.w_sk[r][c], &mut m2.w_sk[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_sv[r][c], g.w_sv[r][c] * inv_a, &mut m1.w_sv[r][c], &mut m2.w_sv[r][c], lr, wd, bc1, bc2, true);
            }
        }
        for p in 0..K_SLOTS {
            for r in 0..3 {
                adamw_scalar(&mut self.m_ffn[p][r], g.m_ffn[p][r] * inv_a, &mut m1.m_ffn[p][r], &mut m2.m_ffn[p][r], lr, wd, bc1, bc2, true);
            }
        }
    }
}

#[derive(Clone)]
pub struct SelfLayerV11 {
    pub num_atoms: usize,
    pub ffn_stride: usize,
    pub atoms: Vec<SelfAtomV11>,
    pub v_vote: Vec<[f64; N_HEADS]>,
    pub b_vote: [f64; N_HEADS],
    pub proj_restore: ProjRestoreLayerV11,
}

#[derive(Clone)]
struct SelfGradV11 {
    atoms: Vec<SelfAtomV11>,
    v_vote: Vec<[f64; N_HEADS]>,
    b_vote: [f64; N_HEADS],
    proj_restore: ProjRestoreGrad11,
}

impl SelfGradV11 {
    fn zero(h_n: usize, m_n: usize) -> Self {
        Self {
            atoms: (0..h_n).map(|_| SelfAtomV11::zero()).collect(),
            v_vote: vec![[0.0; N_HEADS]; h_n],
            b_vote: [0.0; N_HEADS],
            proj_restore: ProjRestoreGrad11::zero(h_n, m_n),
        }
    }
    fn add_assign(&mut self, o: &Self) {
        for h in 0..self.atoms.len() {
            self.atoms[h].add_assign(&o.atoms[h]);
            for g in 0..N_HEADS { self.v_vote[h][g] += o.v_vote[h][g]; }
        }
        for g in 0..N_HEADS { self.b_vote[g] += o.b_vote[g]; }
        self.proj_restore.add_assign(&o.proj_restore);
    }
}

struct SelfCacheV11 {
    q_rot: Vec<Vec<[f64; 3]>>,
    k_rot: Vec<Vec<[f64; 3]>>,
    v_val: Vec<Vec<[f64; 3]>>,
    e_mat: Vec<Vec<[f64; N_HEADS]>>,
    row_den: Vec<[f64; N_HEADS]>,
    ctx: Vec<Vec<[f64; 3]>>,
    s_ffn: Vec<Vec<f64>>,
    z_mid: Vec<Vec<[f64; 3]>>,
    u_mid: Vec<Vec<[f64; 3]>>,
    drop_mask: Vec<f64>,
    pr_caches: Vec<ProjTokCache11>,
    u_out: Vec<Vec<[f64; 3]>>,
}

impl SelfLayerV11 {
    fn new(num_atoms: usize, m_gates: usize, ffn_stride: usize, rng: &mut FastRng) -> Self {
        let atoms = (0..num_atoms).map(|_| SelfAtomV11::new(rng)).collect();
        let home_w = 2.0 / ((num_atoms / N_HEADS).max(1) as f64);
        let mut v_vote = vec![[0.0; N_HEADS]; num_atoms];
        for h in 0..num_atoms {
            let hg = h & (N_HEADS - 1);
            for g in 0..N_HEADS {
                v_vote[h][g] = if g == hg { home_w } else { rng.next_normal() * 0.025 };
            }
        }
        let proj_restore = ProjRestoreLayerV11::new(num_atoms, m_gates, rng);
        Self { num_atoms, ffn_stride, atoms, v_vote, b_vote: [0.25; N_HEADS], proj_restore }
    }

    fn forward(&self, u_in: &[Vec<[f64; 3]>], drop_mask: Vec<f64>) -> SelfCacheV11 {
        let n = u_in.len();
        let h_n = self.num_atoms;

        let mut q_rot = vec![vec![[0.0; 3]; h_n]; n];
        let mut k_rot = vec![vec![[0.0; 3]; h_n]; n];
        let mut v_val = vec![vec![[0.0; 3]; h_n]; n];
        for i in 0..n {
            for h in 0..h_n {
                let a = &self.atoms[h];
                let r = rope3d(i, h);
                q_rot[i][h] = mat3x3_mul_vec3(&r, mat3x3_mul_vec3(&a.w_sq, u_in[i][h]));
                k_rot[i][h] = mat3x3_mul_vec3(&r, mat3x3_mul_vec3(&a.w_sk, u_in[i][h]));
                v_val[i][h] = mat3x3_mul_vec3(&a.w_sv, u_in[i][h]);
            }
        }

        let mut e_mat = vec![vec![[0.0; N_HEADS]; n]; n];
        let mut row_den = vec![[EPS_ATTN; N_HEADS]; n];
        let mut ctx = vec![vec![[0.0; 3]; h_n]; n];
        let mut acc_h = vec![[0.0; 3]; h_n];

        for i in 0..n {
            for x in &mut acc_h { *x = [0.0; 3]; }
            let qi = &q_rot[i];
            for j in 0..n {
                let kj = &k_rot[j];
                let mut e_g = self.b_vote;
                for h in 0..h_n {
                    let d = dot3(qi[h], kj[h]);
                    let vh = &self.v_vote[h];
                    e_g[0] += vh[0] * d; e_g[1] += vh[1] * d;
                    e_g[2] += vh[2] * d; e_g[3] += vh[3] * d;
                    e_g[4] += vh[4] * d; e_g[5] += vh[5] * d;
                    e_g[6] += vh[6] * d; e_g[7] += vh[7] * d;
                }
                e_mat[i][j] = e_g;
                let mut a_g = [0.0; N_HEADS];
                let mut any = false;
                for g in 0..N_HEADS {
                    if e_g[g] > 0.0 {
                        let a = e_g[g] * e_g[g];
                        a_g[g] = a;
                        row_den[i][g] += a;
                        any = true;
                    }
                }
                if any {
                    let vj = &v_val[j];
                    for h in 0..h_n {
                        let ag = a_g[h & 7];
                        if ag > 0.0 {
                            acc_h[h][0] += vj[h][0] * ag;
                            acc_h[h][1] += vj[h][1] * ag;
                            acc_h[h][2] += vj[h][2] * ag;
                        }
                    }
                }
            }
            let mut inv_d = [0.0; N_HEADS];
            for g in 0..N_HEADS { inv_d[g] = 1.0 / row_den[i][g]; }
            for h in 0..h_n {
                let inv = inv_d[h & 7];
                ctx[i][h] = [acc_h[h][0] * inv, acc_h[h][1] * inv, acc_h[h][2] * inv];
            }
        }

        let mut s_ffn = vec![vec![0.0; h_n]; n];
        let mut z_mid = vec![vec![[0.0; 3]; h_n]; n];
        let mut u_mid = vec![vec![[0.0; 3]; h_n]; n];
        let mut pr_caches = Vec::with_capacity(n);
        let mut u_out = Vec::with_capacity(n);
        for i in 0..n {
            for h in 0..h_n {
                let a = &self.atoms[h];
                s_ffn[i][h] = (dot3(ctx[i][h], a.d_ffn) + a.b_ffn).tanh();
            }
            for h in 0..h_n {
                let a = &self.atoms[h];
                let mut z = add3(u_in[i][h], ctx[i][h]);
                for slot in 0..K_SLOTS {
                    let src = (h + slot * self.ffn_stride) % h_n;
                    z = add3(z, scale3(a.m_ffn[slot], s_ffn[i][src]));
                }
                z_mid[i][h] = z;
                u_mid[i][h] = unit3(z);
            }
            let pc = self.proj_restore.forward_one(&u_mid[i], &drop_mask);
            u_out.push(pc.u_out.clone());
            pr_caches.push(pc);
        }

        SelfCacheV11 { q_rot, k_rot, v_val, e_mat, row_den, ctx, s_ffn, z_mid, u_mid, drop_mask, pr_caches, u_out }
    }

    fn backward(
        &self,
        u_in: &[Vec<[f64; 3]>],
        sc: &SelfCacheV11,
        g_u_out: &[Vec<[f64; 3]>],
        grads: &mut SelfGradV11,
    ) -> Vec<Vec<[f64; 3]>> {
        let n = u_in.len();
        let h_n = self.num_atoms;
        let mut g_u_in = vec![vec![[0.0; 3]; h_n]; n];
        let mut g_ctx = vec![vec![[0.0; 3]; h_n]; n];
        let mut g_s = vec![0.0; h_n];

        for i in 0..n {
            let g_u_mid = self.proj_restore.backward_one(
                &sc.u_mid[i], &sc.pr_caches[i], &sc.drop_mask, &g_u_out[i], &mut grads.proj_restore,
            );
            for x in &mut g_s { *x = 0.0; }
            for h in 0..h_n {
                let gz = tangent_proj(g_u_mid[h], sc.z_mid[i][h], sc.u_mid[i][h]);
                g_u_in[i][h] = add3(g_u_in[i][h], gz);
                g_ctx[i][h] = add3(g_ctx[i][h], gz);
                for slot in 0..K_SLOTS {
                    let src = (h + slot * self.ffn_stride) % h_n;
                    let sv = sc.s_ffn[i][src];
                    for r in 0..3 { grads.atoms[h].m_ffn[slot][r] += gz[r] * sv; }
                    g_s[src] += dot3(gz, self.atoms[h].m_ffn[slot]);
                }
            }
            for h in 0..h_n {
                let sv = sc.s_ffn[i][h];
                let dpre = g_s[h] * (1.0 - sv * sv);
                grads.atoms[h].b_ffn += dpre;
                for r in 0..3 {
                    grads.atoms[h].d_ffn[r] += dpre * sc.ctx[i][h][r];
                    g_ctx[i][h][r] += dpre * self.atoms[h].d_ffn[r];
                }
            }
        }

        let mut g_qrot = vec![vec![[0.0; 3]; h_n]; n];
        let mut g_krot = vec![vec![[0.0; 3]; h_n]; n];
        let mut g_vval = vec![vec![[0.0; 3]; h_n]; n];

        for i in 0..n {
            let mut inv_d = [0.0; N_HEADS];
            for g in 0..N_HEADS { inv_d[g] = 1.0 / sc.row_den[i][g]; }
            for j in 0..n {
                let e_g = sc.e_mat[i][j];
                let mut any_pos = false;
                for g in 0..N_HEADS { if e_g[g] > 0.0 { any_pos = true; break; } }
                if !any_pos { continue; }
                let mut g_ag = [0.0; N_HEADS];
                for h in 0..h_n {
                    let g = h & 7;
                    let eg = e_g[g];
                    if eg > 0.0 {
                        let ag = eg * eg;
                        let scl = ag * inv_d[g];
                        g_vval[j][h][0] += g_ctx[i][h][0] * scl;
                        g_vval[j][h][1] += g_ctx[i][h][1] * scl;
                        g_vval[j][h][2] += g_ctx[i][h][2] * scl;
                        g_ag[g] += dot3(g_ctx[i][h], sub3(sc.v_val[j][h], sc.ctx[i][h])) * inv_d[g];
                    }
                }
                let mut g_eg = [0.0; N_HEADS];
                for g in 0..N_HEADS {
                    if e_g[g] > 0.0 {
                        let ge = g_ag[g] * 2.0 * e_g[g];
                        g_eg[g] = ge;
                        grads.b_vote[g] += ge;
                    }
                }
                for h in 0..h_n {
                    let d = dot3(sc.q_rot[i][h], sc.k_rot[j][h]);
                    let vh = &self.v_vote[h];
                    let gvh = &mut grads.v_vote[h];
                    let mut gd = 0.0;
                    for g in 0..N_HEADS {
                        let ge = g_eg[g];
                        if ge != 0.0 {
                            gvh[g] += ge * d;
                            gd += ge * vh[g];
                        }
                    }
                    if gd != 0.0 {
                        g_qrot[i][h][0] += sc.k_rot[j][h][0] * gd;
                        g_qrot[i][h][1] += sc.k_rot[j][h][1] * gd;
                        g_qrot[i][h][2] += sc.k_rot[j][h][2] * gd;
                        g_krot[j][h][0] += sc.q_rot[i][h][0] * gd;
                        g_krot[j][h][1] += sc.q_rot[i][h][1] * gd;
                        g_krot[j][h][2] += sc.q_rot[i][h][2] * gd;
                    }
                }
            }
        }

        for i in 0..n {
            for h in 0..h_n {
                let a = &self.atoms[h];
                let r = rope3d(i, h);
                let gq = mat3t_vec3(&r, g_qrot[i][h]);
                let gk = mat3t_vec3(&r, g_krot[i][h]);
                let gv = g_vval[i][h];
                let ui = u_in[i][h];
                for row in 0..3 {
                    for col in 0..3 {
                        grads.atoms[h].w_sq[row][col] += gq[row] * ui[col];
                        grads.atoms[h].w_sk[row][col] += gk[row] * ui[col];
                        grads.atoms[h].w_sv[row][col] += gv[row] * ui[col];
                    }
                }
                g_u_in[i][h] = add3(g_u_in[i][h], mat3t_vec3(&a.w_sq, gq));
                g_u_in[i][h] = add3(g_u_in[i][h], mat3t_vec3(&a.w_sk, gk));
                g_u_in[i][h] = add3(g_u_in[i][h], mat3t_vec3(&a.w_sv, gv));
            }
        }
        g_u_in
    }
}

// ============================================================================
// Part 2: Cross-Space 3D Discrepancy + Full Native Plan A Brain (`CrossSpaceModelV11`)
// ============================================================================

#[derive(Clone)]
pub struct CrossAtomV11 {
    pub w_cq: [[f64; 3]; 3],
    pub w_ck: [[f64; 3]; 3],
    pub w_diff: [[f64; 3]; 3],
    pub w_cross: [[f64; 3]; 3],
    pub w_match: [[f64; 3]; 3],
    pub w_rdiff: [[f64; 3]; 3],
    pub w_rmatch: [[f64; 3]; 3],
    pub spot_q: [[f64; 3]; K_SLOTS],
    pub c1_down: [[f64; 3]; K_SLOTS],
    pub c1_bias: [f64; K_SLOTS],
    pub c1_up: [[f64; 3]; K_SLOTS],
    pub c2_down_anc: [f64; 3],
    pub c2_down_bias: f64,
    pub c2_up: [[f64; 3]; K_SLOTS],
    pub c3_down_anc: [f64; 3],
    pub c3_down_bias: f64,
    pub c3_up: [[f64; 3]; K_SLOTS],
    pub v_nli: [[f64; 3]; 3],
    pub w_mc_abs: [f64; 3],
    pub w_mc_rel: [f64; 3],
}

impl CrossAtomV11 {
    pub const NUM_PARAMS: usize = 7 * 9 + K_SLOTS * (3 + 3 + 1 + 3 + 3 + 3) + 4 + 4 + 9 + 6;

    fn new(rng: &mut FastRng) -> Self {
        fn rmat(rng: &mut FastRng, diag: f64, std: f64) -> [[f64; 3]; 3] {
            let mut m = [[0.0; 3]; 3];
            for r in 0..3 {
                m[r][r] = diag;
                for c in 0..3 { m[r][c] += rng.next_normal() * std; }
            }
            m
        }
        let mut spot_q = [[0.0; 3]; K_SLOTS];
        let mut c1_down = [[0.0; 3]; K_SLOTS];
        let mut c1_up = [[0.0; 3]; K_SLOTS];
        let mut c2_up = [[0.0; 3]; K_SLOTS];
        let mut c3_up = [[0.0; 3]; K_SLOTS];
        for p in 0..K_SLOTS {
            spot_q[p] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            c1_down[p] = unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]);
            c1_up[p] = scale3(unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]), 0.22);
            c2_up[p] = scale3(unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]), 0.16);
            c3_up[p] = scale3(unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]), 0.16);
        }
        Self {
            w_cq: eye3(), w_ck: eye3(),
            w_diff: rmat(rng, 0.75, 0.12), w_cross: rmat(rng, 0.0, 0.35), w_match: rmat(rng, 0.30, 0.12),
            w_rdiff: rmat(rng, 0.60, 0.12), w_rmatch: rmat(rng, 0.25, 0.12),
            spot_q, c1_down, c1_bias: [0.0; K_SLOTS], c1_up,
            c2_down_anc: unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
            c2_down_bias: 0.0, c2_up,
            c3_down_anc: unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
            c3_down_bias: 0.0, c3_up,
            v_nli: rmat(rng, 0.0, 0.25),
            w_mc_abs: [rng.next_normal() * 0.20, rng.next_normal() * 0.20, rng.next_normal() * 0.20],
            w_mc_rel: [rng.next_normal() * 0.20, rng.next_normal() * 0.20, rng.next_normal() * 0.20],
        }
    }

    fn zero() -> Self {
        Self {
            w_cq: [[0.0; 3]; 3], w_ck: [[0.0; 3]; 3],
            w_diff: [[0.0; 3]; 3], w_cross: [[0.0; 3]; 3], w_match: [[0.0; 3]; 3],
            w_rdiff: [[0.0; 3]; 3], w_rmatch: [[0.0; 3]; 3],
            spot_q: [[0.0; 3]; K_SLOTS], c1_down: [[0.0; 3]; K_SLOTS],
            c1_bias: [0.0; K_SLOTS], c1_up: [[0.0; 3]; K_SLOTS],
            c2_down_anc: [0.0; 3], c2_down_bias: 0.0, c2_up: [[0.0; 3]; K_SLOTS],
            c3_down_anc: [0.0; 3], c3_down_bias: 0.0, c3_up: [[0.0; 3]; K_SLOTS],
            v_nli: [[0.0; 3]; 3], w_mc_abs: [0.0; 3], w_mc_rel: [0.0; 3],
        }
    }

    fn add_assign(&mut self, o: &Self) {
        self.c2_down_bias += o.c2_down_bias;
        self.c3_down_bias += o.c3_down_bias;
        for r in 0..3 {
            self.c2_down_anc[r] += o.c2_down_anc[r];
            self.c3_down_anc[r] += o.c3_down_anc[r];
            self.w_mc_abs[r] += o.w_mc_abs[r];
            self.w_mc_rel[r] += o.w_mc_rel[r];
            for c in 0..3 {
                self.w_cq[r][c] += o.w_cq[r][c];
                self.w_ck[r][c] += o.w_ck[r][c];
                self.w_diff[r][c] += o.w_diff[r][c];
                self.w_cross[r][c] += o.w_cross[r][c];
                self.w_match[r][c] += o.w_match[r][c];
                self.w_rdiff[r][c] += o.w_rdiff[r][c];
                self.w_rmatch[r][c] += o.w_rmatch[r][c];
                self.v_nli[r][c] += o.v_nli[r][c];
            }
        }
        for p in 0..K_SLOTS {
            self.c1_bias[p] += o.c1_bias[p];
            for r in 0..3 {
                self.spot_q[p][r] += o.spot_q[p][r];
                self.c1_down[p][r] += o.c1_down[p][r];
                self.c1_up[p][r] += o.c1_up[p][r];
                self.c2_up[p][r] += o.c2_up[p][r];
                self.c3_up[p][r] += o.c3_up[p][r];
            }
        }
    }

    fn apply_adamw(&mut self, g: &Self, m1: &mut Self, m2: &mut Self, inv_a: f64, lr: f64, wd: f64, bc1: f64, bc2: f64) {
        adamw_scalar(&mut self.c2_down_bias, g.c2_down_bias * inv_a, &mut m1.c2_down_bias, &mut m2.c2_down_bias, lr, wd, bc1, bc2, false);
        adamw_scalar(&mut self.c3_down_bias, g.c3_down_bias * inv_a, &mut m1.c3_down_bias, &mut m2.c3_down_bias, lr, wd, bc1, bc2, false);
        for r in 0..3 {
            adamw_scalar(&mut self.c2_down_anc[r], g.c2_down_anc[r] * inv_a, &mut m1.c2_down_anc[r], &mut m2.c2_down_anc[r], lr, wd, bc1, bc2, true);
            adamw_scalar(&mut self.c3_down_anc[r], g.c3_down_anc[r] * inv_a, &mut m1.c3_down_anc[r], &mut m2.c3_down_anc[r], lr, wd, bc1, bc2, true);
            adamw_scalar(&mut self.w_mc_abs[r], g.w_mc_abs[r] * inv_a, &mut m1.w_mc_abs[r], &mut m2.w_mc_abs[r], lr, wd, bc1, bc2, true);
            adamw_scalar(&mut self.w_mc_rel[r], g.w_mc_rel[r] * inv_a, &mut m1.w_mc_rel[r], &mut m2.w_mc_rel[r], lr, wd, bc1, bc2, true);
            for c in 0..3 {
                adamw_scalar(&mut self.w_cq[r][c], g.w_cq[r][c] * inv_a, &mut m1.w_cq[r][c], &mut m2.w_cq[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_ck[r][c], g.w_ck[r][c] * inv_a, &mut m1.w_ck[r][c], &mut m2.w_ck[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_diff[r][c], g.w_diff[r][c] * inv_a, &mut m1.w_diff[r][c], &mut m2.w_diff[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_cross[r][c], g.w_cross[r][c] * inv_a, &mut m1.w_cross[r][c], &mut m2.w_cross[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_match[r][c], g.w_match[r][c] * inv_a, &mut m1.w_match[r][c], &mut m2.w_match[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_rdiff[r][c], g.w_rdiff[r][c] * inv_a, &mut m1.w_rdiff[r][c], &mut m2.w_rdiff[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.w_rmatch[r][c], g.w_rmatch[r][c] * inv_a, &mut m1.w_rmatch[r][c], &mut m2.w_rmatch[r][c], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.v_nli[r][c], g.v_nli[r][c] * inv_a, &mut m1.v_nli[r][c], &mut m2.v_nli[r][c], lr, wd, bc1, bc2, true);
            }
        }
        for p in 0..K_SLOTS {
            adamw_scalar(&mut self.c1_bias[p], g.c1_bias[p] * inv_a, &mut m1.c1_bias[p], &mut m2.c1_bias[p], lr, wd, bc1, bc2, false);
            for r in 0..3 {
                adamw_scalar(&mut self.spot_q[p][r], g.spot_q[p][r] * inv_a, &mut m1.spot_q[p][r], &mut m2.spot_q[p][r], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.c1_down[p][r], g.c1_down[p][r] * inv_a, &mut m1.c1_down[p][r], &mut m2.c1_down[p][r], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.c1_up[p][r], g.c1_up[p][r] * inv_a, &mut m1.c1_up[p][r], &mut m2.c1_up[p][r], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.c2_up[p][r], g.c2_up[p][r] * inv_a, &mut m1.c2_up[p][r], &mut m2.c2_up[p][r], lr, wd, bc1, bc2, true);
                adamw_scalar(&mut self.c3_up[p][r], g.c3_up[p][r] * inv_a, &mut m1.c3_up[p][r], &mut m2.c3_up[p][r], lr, wd, bc1, bc2, true);
            }
        }
    }
}

#[derive(Clone)]
pub struct CrossSpaceModelV11 {
    pub num_atoms: usize,
    pub m_gates: usize,
    pub self_layers: Vec<SelfLayerV11>,
    pub v_cross: Vec<[f64; N_HEADS]>,
    pub b_cross: [f64; N_HEADS],
    pub atoms: Vec<CrossAtomV11>,
    pub proj_cross_tok: ProjRestoreLayerV11,
    pub proj_final: ProjRestoreLayerV11,
    pub b_nli: [f64; 3],
    // AdamW moments
    m1_s: Vec<SelfGradV11>,
    m2_s: Vec<SelfGradV11>,
    m1_vc: Vec<[f64; N_HEADS]>,
    m2_vc: Vec<[f64; N_HEADS]>,
    m1_bc: [f64; N_HEADS],
    m2_bc: [f64; N_HEADS],
    m1_ca: Vec<CrossAtomV11>,
    m2_ca: Vec<CrossAtomV11>,
    m1_ptok: ProjRestoreGrad11,
    m2_ptok: ProjRestoreGrad11,
    m1_pfin: ProjRestoreGrad11,
    m2_pfin: ProjRestoreGrad11,
    m1_bn: [f64; 3],
    m2_bn: [f64; 3],
    adam_t: u64,
}

#[derive(Clone)]
struct ModelV11Grad {
    s: Vec<SelfGradV11>,
    v_cross: Vec<[f64; N_HEADS]>,
    b_cross: [f64; N_HEADS],
    atoms: Vec<CrossAtomV11>,
    ptok: ProjRestoreGrad11,
    pfin: ProjRestoreGrad11,
    b_nli: [f64; 3],
}

impl ModelV11Grad {
    fn zero(h_n: usize, m_n: usize, n_self: usize) -> Self {
        Self {
            s: (0..n_self).map(|_| SelfGradV11::zero(h_n, m_n)).collect(),
            v_cross: vec![[0.0; N_HEADS]; h_n],
            b_cross: [0.0; N_HEADS],
            atoms: (0..h_n).map(|_| CrossAtomV11::zero()).collect(),
            ptok: ProjRestoreGrad11::zero(h_n, m_n),
            pfin: ProjRestoreGrad11::zero(h_n, m_n),
            b_nli: [0.0; 3],
        }
    }
    fn add_assign(&mut self, o: &Self) {
        for li in 0..self.s.len() { self.s[li].add_assign(&o.s[li]); }
        for h in 0..self.atoms.len() {
            self.atoms[h].add_assign(&o.atoms[h]);
            for g in 0..N_HEADS { self.v_cross[h][g] += o.v_cross[h][g]; }
        }
        for g in 0..N_HEADS { self.b_cross[g] += o.b_cross[g]; }
        self.ptok.add_assign(&o.ptok);
        self.pfin.add_assign(&o.pfin);
        for cl in 0..3 { self.b_nli[cl] += o.b_nli[cl]; }
    }
}

struct SeqEncodeCacheV11 {
    u0: Vec<Vec<[f64; 3]>>,
    layers: Vec<SelfCacheV11>,
}

struct CrossPairCacheV11 {
    qb: Vec<Vec<[f64; 3]>>,
    ka: Vec<Vec<[f64; 3]>>,
    ec_mat: Vec<Vec<[f64; N_HEADS]>>,
    row_den: Vec<[f64; N_HEADS]>,
    col_den: Vec<[f64; N_HEADS]>,
    a_tilde: Vec<Vec<[f64; 3]>>,
    b_tilde: Vec<Vec<[f64; 3]>>,
    df_raw: Vec<Vec<[f64; 3]>>,
    df_u0: Vec<Vec<[f64; 3]>>,
    ptok_mask: Vec<f64>,
    df_pr: Vec<ProjTokCache11>,
    df_u: Vec<Vec<[f64; 3]>>,
    dr_raw: Vec<Vec<[f64; 3]>>,
    dr_u0: Vec<Vec<[f64; 3]>>,
    dr_pr: Vec<ProjTokCache11>,
    dr_u: Vec<Vec<[f64; 3]>>,
    spot_den: Vec<[f64; K_SLOTS]>,
    slots: Vec<[[f64; 3]; K_SLOTS]>,
    s_c1: Vec<[f64; K_SLOTS]>,
    c1_raw: Vec<[f64; 3]>,
    c1_u: Vec<[f64; 3]>,
    s_c2: Vec<f64>,
    c2_raw: Vec<[f64; 3]>,
    c2_u: Vec<[f64; 3]>,
    s_c3: Vec<f64>,
    c3_raw: Vec<[f64; 3]>,
    d_pre: Vec<[f64; 3]>,
    pfin_mask: Vec<f64>,
    pfin_cache: ProjTokCache11,
    d_out: Vec<[f64; 3]>,
}

impl CrossSpaceModelV11 {
    pub fn total_params(h_n: usize, m_n: usize) -> usize {
        let s_l = h_n * SelfAtomV11::NUM_PARAMS + h_n * N_HEADS + N_HEADS + ProjRestoreLayerV11::num_params(h_n, m_n);
        let c_l = h_n * CrossAtomV11::NUM_PARAMS + h_n * N_HEADS + N_HEADS + 3 + 2 * ProjRestoreLayerV11::num_params(h_n, m_n);
        3 * s_l + c_l
    }

    pub fn new(num_atoms: usize, m_gates: usize, seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let strides = [1usize, 5, 17];
        let self_layers: Vec<SelfLayerV11> = strides
            .iter()
            .map(|&st| SelfLayerV11::new(num_atoms, m_gates, st, &mut rng))
            .collect();
        let home_w = 2.0 / ((num_atoms / N_HEADS).max(1) as f64);
        let mut v_cross = vec![[0.0; N_HEADS]; num_atoms];
        for h in 0..num_atoms {
            let hg = h & (N_HEADS - 1);
            for g in 0..N_HEADS {
                v_cross[h][g] = if g == hg { home_w } else { rng.next_normal() * 0.025 };
            }
        }
        let atoms = (0..num_atoms).map(|_| CrossAtomV11::new(&mut rng)).collect();
        let proj_cross_tok = ProjRestoreLayerV11::new(num_atoms, m_gates, &mut rng);
        let proj_final = ProjRestoreLayerV11::new(num_atoms, m_gates, &mut rng);
        let n_s = self_layers.len();
        Self {
            num_atoms, m_gates, self_layers, v_cross, b_cross: [0.25; N_HEADS], atoms,
            proj_cross_tok, proj_final, b_nli: [0.0; 3],
            m1_s: (0..n_s).map(|_| SelfGradV11::zero(num_atoms, m_gates)).collect(),
            m2_s: (0..n_s).map(|_| SelfGradV11::zero(num_atoms, m_gates)).collect(),
            m1_vc: vec![[0.0; N_HEADS]; num_atoms], m2_vc: vec![[0.0; N_HEADS]; num_atoms],
            m1_bc: [0.0; N_HEADS], m2_bc: [0.0; N_HEADS],
            m1_ca: (0..num_atoms).map(|_| CrossAtomV11::zero()).collect(),
            m2_ca: (0..num_atoms).map(|_| CrossAtomV11::zero()).collect(),
            m1_ptok: ProjRestoreGrad11::zero(num_atoms, m_gates),
            m2_ptok: ProjRestoreGrad11::zero(num_atoms, m_gates),
            m1_pfin: ProjRestoreGrad11::zero(num_atoms, m_gates),
            m2_pfin: ProjRestoreGrad11::zero(num_atoms, m_gates),
            m1_bn: [0.0; 3], m2_bn: [0.0; 3], adam_t: 0,
        }
    }

    pub fn reset_adam(&mut self) {
        let h_n = self.num_atoms;
        let m_n = self.m_gates;
        let n_s = self.self_layers.len();
        self.m1_s = (0..n_s).map(|_| SelfGradV11::zero(h_n, m_n)).collect();
        self.m2_s = (0..n_s).map(|_| SelfGradV11::zero(h_n, m_n)).collect();
        self.m1_vc = vec![[0.0; N_HEADS]; h_n]; self.m2_vc = vec![[0.0; N_HEADS]; h_n];
        self.m1_bc = [0.0; N_HEADS]; self.m2_bc = [0.0; N_HEADS];
        self.m1_ca = (0..h_n).map(|_| CrossAtomV11::zero()).collect();
        self.m2_ca = (0..h_n).map(|_| CrossAtomV11::zero()).collect();
        self.m1_ptok = ProjRestoreGrad11::zero(h_n, m_n);
        self.m2_ptok = ProjRestoreGrad11::zero(h_n, m_n);
        self.m1_pfin = ProjRestoreGrad11::zero(h_n, m_n);
        self.m2_pfin = ProjRestoreGrad11::zero(h_n, m_n);
        self.m1_bn = [0.0; 3]; self.m2_bn = [0.0; 3];
        self.adam_t = 0;
    }

    fn encode_sequence(
        &self,
        bb: &DilatedBreathingTree,
        toks: &[u32],
        gate_drop: f64,
        drop_seed: u64,
    ) -> SeqEncodeCacheV11 {
        let h_n = self.num_atoms;
        let u0: Vec<Vec<[f64; 3]>> = toks
            .iter()
            .map(|&wid| {
                let base = (wid as usize) * h_n;
                bb.word_atoms[base..base + h_n].to_vec()
            })
            .collect();
        let mut layers = Vec::with_capacity(self.self_layers.len());
        let mut cur: &[Vec<[f64; 3]>] = &u0;
        for (li, sl) in self.self_layers.iter().enumerate() {
            let mask = make_gate_drop_mask(self.m_gates, gate_drop, drop_seed.wrapping_add((li as u64 + 1) * 1315423911));
            let c = sl.forward(cur, mask);
            layers.push(c);
            cur = &layers.last().unwrap().u_out;
        }
        SeqEncodeCacheV11 { u0, layers }
    }

    fn backward_sequence(
        &self,
        toks: &[u32],
        enc: &SeqEncodeCacheV11,
        g_out: &[Vec<[f64; 3]>],
        mg: &mut ModelV11Grad,
        wgs: &mut FxHashMap<usize, [f64; 3]>,
        compute_word_grads: bool,
    ) {
        let n_l = self.self_layers.len();
        let mut g_cur = g_out.to_vec();
        for li in (0..n_l).rev() {
            let u_in: &[Vec<[f64; 3]>] = if li == 0 { &enc.u0 } else { &enc.layers[li - 1].u_out };
            g_cur = self.self_layers[li].backward(u_in, &enc.layers[li], &g_cur, &mut mg.s[li]);
        }
        if compute_word_grads {
            let h_n = self.num_atoms;
            for (i, &wid) in toks.iter().enumerate() {
                let base = (wid as usize) * h_n;
                for h in 0..h_n {
                    let e = wgs.entry(base + h).or_insert([0.0; 3]);
                    *e = add3(*e, g_cur[i][h]);
                }
            }
        }
    }

    // ========================================================================
    // Native Stage-0 Objective: Open-Vocab 16-Way Masked Cloze Contrastive MLM!
    //   ZERO fixed-vocab Softmax! Updates all 3 Self-Layers + Dual-Axis ProjRestore + word_atoms!
    // ========================================================================
    fn forward_and_backward_mlm(
        &self,
        bb: &DilatedBreathingTree,
        masked_toks: &[u32],
        mask_positions: &[usize],
        cands_per_mask: &[[u32; MLM_CANDS]], // index 0 = true target word, 1..16 = hard distractors
        gate_drop: f64,
        drop_seed: u64,
        compute_grad: bool,
    ) -> (f64, usize, usize, Vec<SelfGradV11>, FxHashMap<usize, [f64; 3]>) {
        let h_n = self.num_atoms;
        let n_l = self.self_layers.len();
        let enc = self.encode_sequence(bb, masked_toks, gate_drop, drop_seed);
        let u_out = &enc.layers.last().unwrap().u_out;
        let scale = MLM_TEMP / (h_n as f64);
        let inv_m = 1.0 / (mask_positions.len().max(1) as f64);

        let mut total_loss = 0.0;
        let mut hits = 0usize;
        let mut g_u_out = if compute_grad {
            vec![vec![[0.0; 3]; h_n]; masked_toks.len()]
        } else {
            Vec::new()
        };
        let mut wgs: FxHashMap<usize, [f64; 3]> = FxHashMap::default();

        for (mi, &pos) in mask_positions.iter().enumerate() {
            let pred = &u_out[pos];
            let cands = &cands_per_mask[mi];
            let mut logits = [0.0; MLM_CANDS];
            let mut max_l = f64::NEG_INFINITY;
            for c in 0..MLM_CANDS {
                let base = (cands[c] as usize) * h_n;
                let mut s = 0.0;
                for h in 0..h_n {
                    s += dot3(pred[h], bb.word_atoms[base + h]);
                }
                let lv = s * scale;
                logits[c] = lv;
                if lv > max_l { max_l = lv; }
            }
            let mut probs = [0.0; MLM_CANDS];
            let mut se = 0.0;
            let mut best_c = 0usize;
            for c in 0..MLM_CANDS {
                if logits[c] > logits[best_c] { best_c = c; }
                probs[c] = (logits[c] - max_l).exp();
                se += probs[c];
            }
            for c in 0..MLM_CANDS { probs[c] /= se; }
            if best_c == 0 { hits += 1; }
            let ce = -(probs[0].max(1e-9)).ln();
            total_loss += ce * inv_m;

            if compute_grad {
                for c in 0..MLM_CANDS {
                    let dl = (probs[c] - if c == 0 { 1.0 } else { 0.0 }) * inv_m * scale;
                    let base = (cands[c] as usize) * h_n;
                    for h in 0..h_n {
                        let wa = bb.word_atoms[base + h];
                        g_u_out[pos][h][0] += dl * wa[0];
                        g_u_out[pos][h][1] += dl * wa[1];
                        g_u_out[pos][h][2] += dl * wa[2];
                        let e = wgs.entry(base + h).or_insert([0.0; 3]);
                        e[0] += dl * pred[h][0];
                        e[1] += dl * pred[h][1];
                        e[2] += dl * pred[h][2];
                    }
                }
            }
        }

        let mut s_grads: Vec<SelfGradV11> = (0..n_l).map(|_| SelfGradV11::zero(h_n, self.m_gates)).collect();
        if !compute_grad {
            return (total_loss, hits, mask_positions.len(), s_grads, wgs);
        }

        let mut g_cur = g_u_out;
        for li in (0..n_l).rev() {
            let u_in: &[Vec<[f64; 3]>] = if li == 0 { &enc.u0 } else { &enc.layers[li - 1].u_out };
            g_cur = self.self_layers[li].backward(u_in, &enc.layers[li], &g_cur, &mut s_grads[li]);
        }
        for (i, &wid) in masked_toks.iter().enumerate() {
            let base = (wid as usize) * h_n;
            for h in 0..h_n {
                let e = wgs.entry(base + h).or_insert([0.0; 3]);
                *e = add3(*e, g_cur[i][h]);
            }
        }

        (total_loss, hits, mask_positions.len(), s_grads, wgs)
    }

    pub fn train_mlm_batch(
        &mut self,
        bb: &mut DilatedBreathingTree,
        sents: &[Vec<u32>],
        lr: f64,
        wd: f64,
        gate_drop: f64,
        batch_seed: u64,
        bb_lr: f64,
    ) -> (usize, usize, usize) {
        let b_n = sents.len();
        if b_n < 4 { return (0, 0, 0); }
        let h_n = self.num_atoms;
        let n_s = self.self_layers.len();

        // Pick 2 distinct mask positions per sentence deterministically
        let mut rng = FastRng::new(batch_seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
        let mut m_pos_all: Vec<Vec<usize>> = Vec::with_capacity(b_n);
        let mut target_pool: Vec<u32> = Vec::with_capacity(b_n * 2);
        for s in sents {
            let len = s.len();
            let p1 = (rng.next_u64() as usize) % len;
            let mut p2 = (rng.next_u64() as usize) % len;
            if len >= 2 && p2 == p1 { p2 = (p1 + 1) % len; }
            if len >= 4 && p1 != p2 {
                m_pos_all.push(vec![p1, p2]);
                target_pool.push(s[p1]);
                target_pool.push(s[p2]);
            } else {
                m_pos_all.push(vec![p1]);
                target_pool.push(s[p1]);
            }
        }

        // Pre-build masked sentences & 16-way open-vocab candidate tables (same-sentence hard neg + 14 in-batch negs)
        let mut jobs: Vec<(Vec<u32>, Vec<usize>, Vec<[u32; MLM_CANDS]>, u64)> = Vec::with_capacity(b_n);
        let pool_n = target_pool.len();
        for (bi, s) in sents.iter().enumerate() {
            let mut masked = s.clone();
            for &p in &m_pos_all[bi] { masked[p] = MASK_ID; }
            let mut cands_list = Vec::with_capacity(m_pos_all[bi].len());
            for &p in &m_pos_all[bi] {
                let w_pos = s[p];
                let mut cands = [0u32; MLM_CANDS];
                cands[0] = w_pos;
                let mut filled = 1usize;
                // Hard distractor #1: distinct word from the SAME sentence!
                let start_off = (rng.next_u64() as usize) % s.len();
                for k in 0..s.len() {
                    let w = s[(start_off + k) % s.len()];
                    if w != w_pos && w != MASK_ID {
                        cands[filled] = w;
                        filled += 1;
                        break;
                    }
                }
                // Fill remaining slots from in-batch target pool (automatic frequency-weighted negatives!)
                let mut tries = 0usize;
                while filled < MLM_CANDS && tries < 64 {
                    let w = target_pool[(rng.next_u64() as usize) % pool_n];
                    tries += 1;
                    if w == MASK_ID || cands[..filled].contains(&w) { continue; }
                    cands[filled] = w;
                    filled += 1;
                }
                while filled < MLM_CANDS {
                    let w = ((rng.next_u64() as usize) % bb.id_to_word.len().max(2)) as u32;
                    if w != MASK_ID && !cands[..filled].contains(&w) {
                        cands[filled] = w;
                        filled += 1;
                    }
                }
                cands_list.push(cands);
            }
            let dseed = batch_seed.wrapping_mul(1000003).wrapping_add(bi as u64 * 131 + 19);
            jobs.push((masked, m_pos_all[bi].clone(), cands_list, dseed));
        }

        let res: Vec<_> = jobs
            .par_iter()
            .map(|(masked, pos, cands, dseed)| {
                let (loss, hits, cnt, sgs, wgs) = self.forward_and_backward_mlm(
                    bb, masked, pos, cands, gate_drop, *dseed, true,
                );
                let mv = loss > 0.25; // Error dead-zone!
                (mv, hits, cnt, sgs, wgs)
            })
            .collect();

        let mut agg_s: Vec<SelfGradV11> = (0..n_s).map(|_| SelfGradV11::zero(h_n, self.m_gates)).collect();
        let mut bb_res = Vec::with_capacity(res.len());
        let mut active = 0usize;
        let mut hit_sum = 0usize;
        let mut cnt_sum = 0usize;
        for (mv, hits, cnt, sgs, wgs) in res {
            hit_sum += hits;
            cnt_sum += cnt;
            if mv {
                active += 1;
                for li in 0..n_s { agg_s[li].add_assign(&sgs[li]); }
            }
            bb_res.push((mv, (0..h_n).map(|_| DilatedAtomGrads::zero()).collect(), wgs));
        }

        if active > 0 {
            let inv_a = 1.0 / (active as f64);
            self.adam_t += 1;
            let bc1 = 1.0 - 0.9_f64.powi(self.adam_t as i32);
            let bc2 = 1.0 - 0.999_f64.powi(self.adam_t as i32);
            for li in 0..n_s {
                for h in 0..h_n {
                    self.self_layers[li].atoms[h].apply_adamw(
                        &agg_s[li].atoms[h], &mut self.m1_s[li].atoms[h], &mut self.m2_s[li].atoms[h],
                        inv_a, lr, wd, bc1, bc2,
                    );
                    for g in 0..N_HEADS {
                        adamw_scalar(
                            &mut self.self_layers[li].v_vote[h][g], agg_s[li].v_vote[h][g] * inv_a,
                            &mut self.m1_s[li].v_vote[h][g], &mut self.m2_s[li].v_vote[h][g],
                            lr, wd, bc1, bc2, true,
                        );
                    }
                }
                for g in 0..N_HEADS {
                    adamw_scalar(
                        &mut self.self_layers[li].b_vote[g], agg_s[li].b_vote[g] * inv_a,
                        &mut self.m1_s[li].b_vote[g], &mut self.m2_s[li].b_vote[g],
                        lr, wd, bc1, bc2, false,
                    );
                }
                self.self_layers[li].proj_restore.apply_adamw(
                    &agg_s[li].proj_restore, &mut self.m1_s[li].proj_restore, &mut self.m2_s[li].proj_restore,
                    inv_a, lr, wd, bc1, bc2,
                );
            }
            if bb_lr > 0.0 {
                bb.apply_parallel_results(bb_res, bb_lr, 2.2);
            }
        }
        (active, hit_sum, cnt_sum)
    }

    pub fn eval_mlm(&self, bb: &DilatedBreathingTree, sents: &[Vec<u32>]) -> f64 {
        if sents.len() < 32 { return 0.0; }
        let mut rng = FastRng::new(20261199);
        let mut pool: Vec<u32> = Vec::with_capacity(sents.len());
        let mut positions: Vec<usize> = Vec::with_capacity(sents.len());
        for s in sents {
            let p = (rng.next_u64() as usize) % s.len();
            positions.push(p);
            pool.push(s[p]);
        }
        let jobs: Vec<(Vec<u32>, usize, [u32; MLM_CANDS])> = sents
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let p = positions[i];
                let w_pos = s[p];
                let mut masked = s.clone();
                masked[p] = MASK_ID;
                let mut cands = [0u32; MLM_CANDS];
                cands[0] = w_pos;
                let mut filled = 1usize;
                for k in 1..s.len() {
                    let w = s[(p + k) % s.len()];
                    if w != w_pos && w != MASK_ID { cands[filled] = w; filled += 1; break; }
                }
                let mut step = 1usize;
                while filled < MLM_CANDS && step < pool.len() {
                    let w = pool[(i + step * 17) % pool.len()];
                    step += 1;
                    if w != MASK_ID && !cands[..filled].contains(&w) {
                        cands[filled] = w;
                        filled += 1;
                    }
                }
                (masked, p, cands)
            })
            .collect();

        let (hits, tot): (usize, usize) = jobs
            .par_iter()
            .map(|(masked, pos, cands)| {
                let (_, h, c, _, _) = self.forward_and_backward_mlm(bb, masked, &[*pos], &[*cands], 0.0, 0, false);
                (h, c)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        100.0 * hits as f64 / tot.max(1) as f64
    }

    fn forward_cross_pair(
        &self,
        ua: &[Vec<[f64; 3]>],
        ub: &[Vec<[f64; 3]>],
        gate_drop: f64,
        drop_seed: u64,
    ) -> CrossPairCacheV11 {
        let h_n = self.num_atoms;
        let na = ua.len().max(1);
        let nb = ub.len().max(1);
        let inv_na = 1.0 / (na as f64);
        let inv_nb = 1.0 / (nb as f64);

        let mut qb = vec![vec![[0.0; 3]; h_n]; nb];
        let mut ka = vec![vec![[0.0; 3]; h_n]; na];
        for i in 0..nb {
            for h in 0..h_n { qb[i][h] = mat3x3_mul_vec3(&self.atoms[h].w_cq, ub[i][h]); }
        }
        for j in 0..na {
            for h in 0..h_n { ka[j][h] = mat3x3_mul_vec3(&self.atoms[h].w_ck, ua[j][h]); }
        }

        let mut ec_mat = vec![vec![[0.0; N_HEADS]; na]; nb];
        let mut row_den = vec![[EPS_ATTN; N_HEADS]; nb];
        let mut col_den = vec![[EPS_ATTN; N_HEADS]; na];
        let mut a_num = vec![vec![[0.0; 3]; h_n]; nb];
        let mut b_num = vec![vec![[0.0; 3]; h_n]; na];

        for i in 0..nb {
            let qbi = &qb[i];
            for j in 0..na {
                let kaj = &ka[j];
                let mut e_g = self.b_cross;
                for h in 0..h_n {
                    let d = dot3(qbi[h], kaj[h]);
                    let vh = &self.v_cross[h];
                    e_g[0] += vh[0] * d; e_g[1] += vh[1] * d;
                    e_g[2] += vh[2] * d; e_g[3] += vh[3] * d;
                    e_g[4] += vh[4] * d; e_g[5] += vh[5] * d;
                    e_g[6] += vh[6] * d; e_g[7] += vh[7] * d;
                }
                ec_mat[i][j] = e_g;
                let mut a_g = [0.0; N_HEADS];
                let mut any = false;
                for g in 0..N_HEADS {
                    if e_g[g] > 0.0 {
                        let a = e_g[g] * e_g[g];
                        a_g[g] = a;
                        row_den[i][g] += a;
                        col_den[j][g] += a;
                        any = true;
                    }
                }
                if any {
                    let uaj = &ua[j];
                    let ubi = &ub[i];
                    let ani = &mut a_num[i];
                    let bnj = &mut b_num[j];
                    for h in 0..h_n {
                        let ag = a_g[h & 7];
                        if ag > 0.0 {
                            ani[h][0] += uaj[h][0] * ag;
                            ani[h][1] += uaj[h][1] * ag;
                            ani[h][2] += uaj[h][2] * ag;
                            bnj[h][0] += ubi[h][0] * ag;
                            bnj[h][1] += ubi[h][1] * ag;
                            bnj[h][2] += ubi[h][2] * ag;
                        }
                    }
                }
            }
        }

        let mut a_tilde = vec![vec![[0.0; 3]; h_n]; nb];
        let mut b_tilde = vec![vec![[0.0; 3]; h_n]; na];
        for i in 0..nb {
            let mut inv = [0.0; N_HEADS];
            for g in 0..N_HEADS { inv[g] = 1.0 / row_den[i][g]; }
            for h in 0..h_n { a_tilde[i][h] = scale3(a_num[i][h], inv[h & 7]); }
        }
        for j in 0..na {
            let mut inv = [0.0; N_HEADS];
            for g in 0..N_HEADS { inv[g] = 1.0 / col_den[j][g]; }
            for h in 0..h_n { b_tilde[j][h] = scale3(b_num[j][h], inv[h & 7]); }
        }

        let ptok_mask = make_gate_drop_mask(self.m_gates, gate_drop, drop_seed.wrapping_add(4 * 1315423911));
        let pfin_mask = make_gate_drop_mask(self.m_gates, gate_drop, drop_seed.wrapping_add(5 * 1315423911));

        let mut df_raw = vec![vec![[0.0; 3]; h_n]; nb];
        let mut df_u0 = vec![vec![[0.0; 3]; h_n]; nb];
        let mut df_pr = Vec::with_capacity(nb);
        let mut df_u = Vec::with_capacity(nb);
        let mut dr_raw = vec![vec![[0.0; 3]; h_n]; na];
        let mut dr_u0 = vec![vec![[0.0; 3]; h_n]; na];
        let mut dr_pr = Vec::with_capacity(na);
        let mut dr_u = Vec::with_capacity(na);
        let mut mean_df = vec![[0.0; 3]; h_n];
        let mut mean_dr = vec![[0.0; 3]; h_n];

        for i in 0..nb {
            for h in 0..h_n {
                let ca = &self.atoms[h];
                let diff = sub3(ub[i][h], a_tilde[i][h]);
                let cr = cross3(ub[i][h], a_tilde[i][h]);
                let raw = add3(
                    add3(mat3x3_mul_vec3(&ca.w_diff, diff), mat3x3_mul_vec3(&ca.w_cross, cr)),
                    mat3x3_mul_vec3(&ca.w_match, a_tilde[i][h]),
                );
                df_raw[i][h] = raw;
                df_u0[i][h] = unit3(raw);
            }
            let pc = self.proj_cross_tok.forward_one(&df_u0[i], &ptok_mask);
            for h in 0..h_n { mean_df[h] = add3(mean_df[h], scale3(pc.u_out[h], inv_nb)); }
            df_u.push(pc.u_out.clone());
            df_pr.push(pc);
        }
        for j in 0..na {
            for h in 0..h_n {
                let ca = &self.atoms[h];
                let rdiff = sub3(ua[j][h], b_tilde[j][h]);
                let raw = add3(
                    mat3x3_mul_vec3(&ca.w_rdiff, rdiff),
                    mat3x3_mul_vec3(&ca.w_rmatch, b_tilde[j][h]),
                );
                dr_raw[j][h] = raw;
                dr_u0[j][h] = unit3(raw);
            }
            let pc = self.proj_cross_tok.forward_one(&dr_u0[j], &ptok_mask);
            for h in 0..h_n { mean_dr[h] = add3(mean_dr[h], scale3(pc.u_out[h], inv_na)); }
            dr_u.push(pc.u_out.clone());
            dr_pr.push(pc);
        }

        let mut spot_den = vec![[EPS_SPOT; K_SLOTS]; h_n];
        let mut slots = vec![[[0.0; 3]; K_SLOTS]; h_n];
        let mut s_c1 = vec![[0.0; K_SLOTS]; h_n];
        let mut c1_raw = vec![[0.0; 3]; h_n];
        let mut c1_u = vec![[0.0; 3]; h_n];
        let mut s_c2 = vec![0.0; h_n];

        for h in 0..h_n {
            let ca = &self.atoms[h];
            for p in 0..3 {
                let mut den = EPS_SPOT;
                let mut acc = [0.0; 3];
                for i in 0..nb {
                    let e = dot3(ca.spot_q[p], df_u[i][h]) + 0.5;
                    if e > 0.0 {
                        let a = e * e;
                        den += a;
                        acc = add3(acc, scale3(df_u[i][h], a));
                    }
                }
                spot_den[h][p] = den;
                slots[h][p] = scale3(acc, 1.0 / den);
            }
            for p in 3..6 {
                let mut den = EPS_SPOT;
                let mut acc = [0.0; 3];
                for j in 0..na {
                    let e = dot3(ca.spot_q[p], dr_u[j][h]) + 0.5;
                    if e > 0.0 {
                        let a = e * e;
                        den += a;
                        acc = add3(acc, scale3(dr_u[j][h], a));
                    }
                }
                spot_den[h][p] = den;
                slots[h][p] = scale3(acc, 1.0 / den);
            }
            let mut z1 = add3(scale3(mean_df[h], 0.5), scale3(mean_dr[h], 0.5));
            for p in 0..K_SLOTS {
                let sv = (dot3(slots[h][p], ca.c1_down[p]) + ca.c1_bias[p]).tanh();
                s_c1[h][p] = sv;
                z1 = add3(z1, scale3(ca.c1_up[p], sv));
            }
            let u1 = unit3(z1);
            c1_raw[h] = z1;
            c1_u[h] = u1;
            s_c2[h] = (dot3(u1, ca.c2_down_anc) + ca.c2_down_bias).tanh();
        }

        let mut c2_raw = vec![[0.0; 3]; h_n];
        let mut c2_u = vec![[0.0; 3]; h_n];
        let mut s_c3 = vec![0.0; h_n];
        for h in 0..h_n {
            let ca = &self.atoms[h];
            let mut z2 = c1_u[h];
            for slot in 0..K_SLOTS {
                let src = (h + slot) % h_n;
                z2 = add3(z2, scale3(ca.c2_up[slot], s_c2[src]));
            }
            let u2 = unit3(z2);
            c2_raw[h] = z2;
            c2_u[h] = u2;
            s_c3[h] = (dot3(u2, ca.c3_down_anc) + ca.c3_down_bias).tanh();
        }

        let mut c3_raw = vec![[0.0; 3]; h_n];
        let mut d_pre = vec![[0.0; 3]; h_n];
        for h in 0..h_n {
            let ca = &self.atoms[h];
            let mut z3 = c2_u[h];
            for slot in 0..K_SLOTS {
                let src = (h + slot * 11) % h_n;
                z3 = add3(z3, scale3(ca.c3_up[slot], s_c3[src]));
            }
            c3_raw[h] = z3;
            d_pre[h] = unit3(z3);
        }

        let pfin_cache = self.proj_final.forward_one(&d_pre, &pfin_mask);
        let d_out = pfin_cache.u_out.clone();

        CrossPairCacheV11 {
            qb, ka, ec_mat, row_den, col_den, a_tilde, b_tilde,
            df_raw, df_u0, ptok_mask, df_pr, df_u, dr_raw, dr_u0, dr_pr, dr_u,
            spot_den, slots, s_c1, c1_raw, c1_u, s_c2, c2_raw, c2_u, s_c3, c3_raw, d_pre, pfin_mask, pfin_cache, d_out,
        }
    }

    fn backward_cross_pair(
        &self,
        ua: &[Vec<[f64; 3]>],
        ub: &[Vec<[f64; 3]>],
        cc: &CrossPairCacheV11,
        g_dout: &[[f64; 3]],
        mg: &mut ModelV11Grad,
    ) -> (Vec<Vec<[f64; 3]>>, Vec<Vec<[f64; 3]>>) {
        let h_n = self.num_atoms;
        let na = ua.len().max(1);
        let nb = ub.len().max(1);
        let inv_na = 1.0 / (na as f64);
        let inv_nb = 1.0 / (nb as f64);

        let g_dpre = self.proj_final.backward_one(&cc.d_pre, &cc.pfin_cache, &cc.pfin_mask, g_dout, &mut mg.pfin);

        let mut g_c2 = vec![[0.0; 3]; h_n];
        let mut g_sc3 = vec![0.0; h_n];
        for h in 0..h_n {
            let gz3 = tangent_proj(g_dpre[h], cc.c3_raw[h], cc.d_pre[h]);
            g_c2[h] = add3(g_c2[h], gz3);
            for slot in 0..K_SLOTS {
                let src = (h + slot * 11) % h_n;
                for r in 0..3 { mg.atoms[h].c3_up[slot][r] += gz3[r] * cc.s_c3[src]; }
                g_sc3[src] += dot3(gz3, self.atoms[h].c3_up[slot]);
            }
        }
        for h in 0..h_n {
            let s = cc.s_c3[h];
            let dpre = g_sc3[h] * (1.0 - s * s);
            mg.atoms[h].c3_down_bias += dpre;
            for r in 0..3 {
                mg.atoms[h].c3_down_anc[r] += dpre * cc.c2_u[h][r];
                g_c2[h][r] += dpre * self.atoms[h].c3_down_anc[r];
            }
        }

        let mut g_c1 = vec![[0.0; 3]; h_n];
        let mut g_sc2 = vec![0.0; h_n];
        for h in 0..h_n {
            let gz2 = tangent_proj(g_c2[h], cc.c2_raw[h], cc.c2_u[h]);
            g_c1[h] = add3(g_c1[h], gz2);
            for slot in 0..K_SLOTS {
                let src = (h + slot) % h_n;
                for r in 0..3 { mg.atoms[h].c2_up[slot][r] += gz2[r] * cc.s_c2[src]; }
                g_sc2[src] += dot3(gz2, self.atoms[h].c2_up[slot]);
            }
        }
        for h in 0..h_n {
            let s = cc.s_c2[h];
            let dpre = g_sc2[h] * (1.0 - s * s);
            mg.atoms[h].c2_down_bias += dpre;
            for r in 0..3 {
                mg.atoms[h].c2_down_anc[r] += dpre * cc.c1_u[h][r];
                g_c1[h][r] += dpre * self.atoms[h].c2_down_anc[r];
            }
        }

        let mut g_dfu = vec![vec![[0.0; 3]; h_n]; nb];
        let mut g_dru = vec![vec![[0.0; 3]; h_n]; na];
        for h in 0..h_n {
            let ca = &self.atoms[h];
            let gz1 = tangent_proj(g_c1[h], cc.c1_raw[h], cc.c1_u[h]);
            let base_f = scale3(gz1, 0.5 * inv_nb);
            let base_r = scale3(gz1, 0.5 * inv_na);
            for i in 0..nb { g_dfu[i][h] = add3(g_dfu[i][h], base_f); }
            for j in 0..na { g_dru[j][h] = add3(g_dru[j][h], base_r); }

            for p in 0..K_SLOTS {
                let sv = cc.s_c1[h][p];
                for r in 0..3 { mg.atoms[h].c1_up[p][r] += gz1[r] * sv; }
                let dpre = dot3(gz1, ca.c1_up[p]) * (1.0 - sv * sv);
                mg.atoms[h].c1_bias[p] += dpre;
                for r in 0..3 { mg.atoms[h].c1_down[p][r] += dpre * cc.slots[h][p][r]; }
                let g_slot = scale3(ca.c1_down[p], dpre);
                let inv_d = 1.0 / cc.spot_den[h][p];
                if p < 3 {
                    for i in 0..nb {
                        let e = dot3(ca.spot_q[p], cc.df_u[i][h]) + 0.5;
                        if e > 0.0 {
                            let a = e * e;
                            g_dfu[i][h] = add3(g_dfu[i][h], scale3(g_slot, a * inv_d));
                            let ga = dot3(g_slot, sub3(cc.df_u[i][h], cc.slots[h][p])) * inv_d;
                            let ge = ga * 2.0 * e;
                            mg.atoms[h].spot_q[p] = add3(mg.atoms[h].spot_q[p], scale3(cc.df_u[i][h], ge));
                            g_dfu[i][h] = add3(g_dfu[i][h], scale3(ca.spot_q[p], ge));
                        }
                    }
                } else {
                    for j in 0..na {
                        let e = dot3(ca.spot_q[p], cc.dr_u[j][h]) + 0.5;
                        if e > 0.0 {
                            let a = e * e;
                            g_dru[j][h] = add3(g_dru[j][h], scale3(g_slot, a * inv_d));
                            let ga = dot3(g_slot, sub3(cc.dr_u[j][h], cc.slots[h][p])) * inv_d;
                            let ge = ga * 2.0 * e;
                            mg.atoms[h].spot_q[p] = add3(mg.atoms[h].spot_q[p], scale3(cc.dr_u[j][h], ge));
                            g_dru[j][h] = add3(g_dru[j][h], scale3(ca.spot_q[p], ge));
                        }
                    }
                }
            }
        }

        let mut g_dfu0 = Vec::with_capacity(nb);
        for i in 0..nb {
            g_dfu0.push(self.proj_cross_tok.backward_one(&cc.df_u0[i], &cc.df_pr[i], &cc.ptok_mask, &g_dfu[i], &mut mg.ptok));
        }
        let mut g_dru0 = Vec::with_capacity(na);
        for j in 0..na {
            g_dru0.push(self.proj_cross_tok.backward_one(&cc.dr_u0[j], &cc.dr_pr[j], &cc.ptok_mask, &g_dru[j], &mut mg.ptok));
        }

        let mut g_ua = vec![vec![[0.0; 3]; h_n]; na];
        let mut g_ub = vec![vec![[0.0; 3]; h_n]; nb];
        let mut g_atil = vec![vec![[0.0; 3]; h_n]; nb];
        let mut g_btil = vec![vec![[0.0; 3]; h_n]; na];

        for h in 0..h_n {
            let ca = &self.atoms[h];
            for i in 0..nb {
                let graw = tangent_proj(g_dfu0[i][h], cc.df_raw[i][h], cc.df_u0[i][h]);
                let diff = sub3(ub[i][h], cc.a_tilde[i][h]);
                let cr = cross3(ub[i][h], cc.a_tilde[i][h]);
                for r in 0..3 {
                    for c in 0..3 {
                        mg.atoms[h].w_diff[r][c] += graw[r] * diff[c];
                        mg.atoms[h].w_cross[r][c] += graw[r] * cr[c];
                        mg.atoms[h].w_match[r][c] += graw[r] * cc.a_tilde[i][h][c];
                    }
                }
                let g_diff = mat3t_vec3(&ca.w_diff, graw);
                let g_cr = mat3t_vec3(&ca.w_cross, graw);
                let g_mat = mat3t_vec3(&ca.w_match, graw);
                g_ub[i][h] = add3(g_ub[i][h], add3(g_diff, cross3(cc.a_tilde[i][h], g_cr)));
                g_atil[i][h] = add3(g_atil[i][h], add3(sub3(g_mat, g_diff), cross3(g_cr, ub[i][h])));
            }
            for j in 0..na {
                let graw = tangent_proj(g_dru0[j][h], cc.dr_raw[j][h], cc.dr_u0[j][h]);
                let rdiff = sub3(ua[j][h], cc.b_tilde[j][h]);
                for r in 0..3 {
                    for c in 0..3 {
                        mg.atoms[h].w_rdiff[r][c] += graw[r] * rdiff[c];
                        mg.atoms[h].w_rmatch[r][c] += graw[r] * cc.b_tilde[j][h][c];
                    }
                }
                let g_rd = mat3t_vec3(&ca.w_rdiff, graw);
                let g_rm = mat3t_vec3(&ca.w_rmatch, graw);
                g_ua[j][h] = add3(g_ua[j][h], g_rd);
                g_btil[j][h] = add3(g_btil[j][h], sub3(g_rm, g_rd));
            }
        }

        let mut g_qb = vec![vec![[0.0; 3]; h_n]; nb];
        let mut g_ka = vec![vec![[0.0; 3]; h_n]; na];
        for i in 0..nb {
            let mut inv_r = [0.0; N_HEADS];
            for g in 0..N_HEADS { inv_r[g] = 1.0 / cc.row_den[i][g]; }
            for j in 0..na {
                let e_g = cc.ec_mat[i][j];
                let mut any_pos = false;
                for g in 0..N_HEADS { if e_g[g] > 0.0 { any_pos = true; break; } }
                if !any_pos { continue; }
                let mut inv_c = [0.0; N_HEADS];
                for g in 0..N_HEADS { inv_c[g] = 1.0 / cc.col_den[j][g]; }
                let mut g_ag = [0.0; N_HEADS];
                for h in 0..h_n {
                    let g = h & 7;
                    let eg = e_g[g];
                    if eg > 0.0 {
                        let ag = eg * eg;
                        let sr = ag * inv_r[g];
                        let sc = ag * inv_c[g];
                        g_ua[j][h][0] += g_atil[i][h][0] * sr;
                        g_ua[j][h][1] += g_atil[i][h][1] * sr;
                        g_ua[j][h][2] += g_atil[i][h][2] * sr;
                        g_ub[i][h][0] += g_btil[j][h][0] * sc;
                        g_ub[i][h][1] += g_btil[j][h][1] * sc;
                        g_ub[i][h][2] += g_btil[j][h][2] * sc;
                        g_ag[g] += dot3(g_atil[i][h], sub3(ua[j][h], cc.a_tilde[i][h])) * inv_r[g]
                            + dot3(g_btil[j][h], sub3(ub[i][h], cc.b_tilde[j][h])) * inv_c[g];
                    }
                }
                let mut g_eg = [0.0; N_HEADS];
                for g in 0..N_HEADS {
                    if e_g[g] > 0.0 {
                        let ge = g_ag[g] * 2.0 * e_g[g];
                        g_eg[g] = ge;
                        mg.b_cross[g] += ge;
                    }
                }
                for h in 0..h_n {
                    let d = dot3(cc.qb[i][h], cc.ka[j][h]);
                    let vh = &self.v_cross[h];
                    let gvh = &mut mg.v_cross[h];
                    let mut gd = 0.0;
                    for g in 0..N_HEADS {
                        let ge = g_eg[g];
                        if ge != 0.0 {
                            gvh[g] += ge * d;
                            gd += ge * vh[g];
                        }
                    }
                    if gd != 0.0 {
                        g_qb[i][h][0] += cc.ka[j][h][0] * gd;
                        g_qb[i][h][1] += cc.ka[j][h][1] * gd;
                        g_qb[i][h][2] += cc.ka[j][h][2] * gd;
                        g_ka[j][h][0] += cc.qb[i][h][0] * gd;
                        g_ka[j][h][1] += cc.qb[i][h][1] * gd;
                        g_ka[j][h][2] += cc.qb[i][h][2] * gd;
                    }
                }
            }
        }

        for h in 0..h_n {
            let ca = &self.atoms[h];
            for i in 0..nb {
                let gq = g_qb[i][h];
                for r in 0..3 {
                    for c in 0..3 { mg.atoms[h].w_cq[r][c] += gq[r] * ub[i][h][c]; }
                }
                g_ub[i][h] = add3(g_ub[i][h], mat3t_vec3(&ca.w_cq, gq));
            }
            for j in 0..na {
                let gk = g_ka[j][h];
                for r in 0..3 {
                    for c in 0..3 { mg.atoms[h].w_ck[r][c] += gk[r] * ua[j][h][c]; }
                }
                g_ua[j][h] = add3(g_ua[j][h], mat3t_vec3(&ca.w_ck, gk));
            }
        }

        (g_ua, g_ub)
    }

    fn forward_and_backward_nli(
        &self,
        bb: &DilatedBreathingTree,
        toks_a: &[u32],
        toks_b: &[u32],
        label: usize,
        label_smooth: f64,
        gate_drop: f64,
        drop_seed: u64,
        compute_grad: bool,
        compute_word_grads: bool,
    ) -> ([f64; 3], f64, ModelV11Grad, FxHashMap<usize, [f64; 3]>) {
        let h_n = self.num_atoms;
        let enc_a = self.encode_sequence(bb, toks_a, gate_drop, drop_seed);
        let enc_b = self.encode_sequence(bb, toks_b, gate_drop, drop_seed);
        let ua = &enc_a.layers.last().unwrap().u_out;
        let ub = &enc_b.layers.last().unwrap().u_out;
        let cc = self.forward_cross_pair(ua, ub, gate_drop, drop_seed);

        let inv_h = NLI_TEMP / (h_n as f64);
        let mut logits = self.b_nli;
        for h in 0..h_n {
            let ca = &self.atoms[h];
            let dh = cc.d_out[h];
            for cl in 0..3 { logits[cl] += dot3(ca.v_nli[cl], dh) * inv_h; }
        }
        let ml = logits[0].max(logits[1]).max(logits[2]);
        let mut probs = [0.0; 3];
        let mut se = 0.0;
        for cl in 0..3 { probs[cl] = (logits[cl] - ml).exp(); se += probs[cl]; }
        for cl in 0..3 { probs[cl] /= se; }
        let ce = -(probs[label].max(1e-9)).ln();

        let mut mg = ModelV11Grad::zero(h_n, self.m_gates, self.self_layers.len());
        let mut wgs: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        if !compute_grad {
            return (logits, ce, mg, wgs);
        }

        let mut d_logits = probs;
        let ls_u = label_smooth / 3.0;
        for cl in 0..3 {
            let t = if cl == label { 1.0 - label_smooth + ls_u } else { ls_u };
            d_logits[cl] -= t;
            mg.b_nli[cl] += d_logits[cl];
        }
        let mut g_dout = vec![[0.0; 3]; h_n];
        for h in 0..h_n {
            let dh = cc.d_out[h];
            for cl in 0..3 {
                let sc = d_logits[cl] * inv_h;
                for r in 0..3 {
                    mg.atoms[h].v_nli[cl][r] += sc * dh[r];
                    g_dout[h][r] += sc * self.atoms[h].v_nli[cl][r];
                }
            }
        }
        let (g_ua, g_ub) = self.backward_cross_pair(ua, ub, &cc, &g_dout, &mut mg);
        self.backward_sequence(toks_a, &enc_a, &g_ua, &mut mg, &mut wgs, compute_word_grads);
        self.backward_sequence(toks_b, &enc_b, &g_ub, &mut mg, &mut wgs, compute_word_grads);

        (logits, ce, mg, wgs)
    }

    fn forward_and_backward_mc(
        &self,
        bb: &DilatedBreathingTree,
        pas_toks: &[u32],
        qo_toks: &[Vec<u32>; 4],
        ans: usize,
        room_drop: f64,
        gate_drop: f64,
        drop_seed: u64,
        label_smooth: f64,
        compute_grad: bool,
        compute_word_grads: bool,
    ) -> ([f64; 4], f64, ModelV11Grad, FxHashMap<usize, [f64; 3]>) {
        let h_n = self.num_atoms;
        let enc_p = self.encode_sequence(bb, pas_toks, gate_drop, drop_seed);
        let up = &enc_p.layers.last().unwrap().u_out;

        let mut enc_qos = Vec::with_capacity(4);
        let mut ccs = Vec::with_capacity(4);
        let mut d_all = Vec::with_capacity(4);

        for k in 0..4 {
            let eq = self.encode_sequence(bb, &qo_toks[k], gate_drop, drop_seed);
            let uq = &eq.layers.last().unwrap().u_out;
            let cc = self.forward_cross_pair(up, uq, gate_drop, drop_seed);
            d_all.push(cc.d_out.clone());
            ccs.push(cc);
            enc_qos.push(eq);
        }

        let mut mask = vec![1.0; h_n];
        if room_drop > 0.0 {
            let mut drng = FastRng::new(drop_seed.wrapping_add(7 * 1315423911));
            let ks = 1.0 / (1.0 - room_drop);
            for h in 0..h_n { mask[h] = if drng.next_f64() < room_drop { 0.0 } else { ks }; }
        }

        let mut d_mean = vec![[0.0; 3]; h_n];
        for h in 0..h_n {
            let mut acc = [0.0; 3];
            for k in 0..4 { acc = add3(acc, scale3(d_all[k][h], 0.25)); }
            d_mean[h] = acc;
        }
        let mut logits = [0.0; 4];
        let inv_hm = MC_TEMP / (h_n as f64);
        for k in 0..4 {
            let mut s = 0.0;
            for h in 0..h_n {
                let dm = mask[h];
                let dk = d_all[k][h];
                let rel = sub3(dk, d_mean[h]);
                s += dm * (dot3(dk, self.atoms[h].w_mc_abs) + dot3(rel, self.atoms[h].w_mc_rel));
            }
            logits[k] = s * inv_hm;
        }

        let ml = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut probs = [0.0; 4];
        let mut se = 0.0;
        for k in 0..4 { probs[k] = (logits[k] - ml).exp(); se += probs[k]; }
        for k in 0..4 { probs[k] /= se; }
        let ce = -(probs[ans].max(1e-9)).ln();

        let mut mg = ModelV11Grad::zero(h_n, self.m_gates, self.self_layers.len());
        let mut wgs: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        if !compute_grad {
            return (logits, ce, mg, wgs);
        }

        let mut d_logits = probs;
        let ls_u = label_smooth * 0.25;
        for k in 0..4 {
            let t = if k == ans { 1.0 - label_smooth + ls_u } else { ls_u };
            d_logits[k] -= t;
        }

        let mut g_d_all = vec![vec![[0.0; 3]; h_n]; 4];
        let mut g_rel_all = vec![vec![[0.0; 3]; h_n]; 4];
        for k in 0..4 {
            let sk = d_logits[k] * inv_hm;
            for h in 0..h_n {
                let sm = sk * mask[h];
                let dk = d_all[k][h];
                let rel = sub3(dk, d_mean[h]);
                mg.atoms[h].w_mc_abs = add3(mg.atoms[h].w_mc_abs, scale3(dk, sm));
                mg.atoms[h].w_mc_rel = add3(mg.atoms[h].w_mc_rel, scale3(rel, sm));
                g_d_all[k][h] = add3(g_d_all[k][h], scale3(self.atoms[h].w_mc_abs, sm));
                g_rel_all[k][h] = scale3(self.atoms[h].w_mc_rel, sm);
            }
        }
        for h in 0..h_n {
            let mut mean_gr = [0.0; 3];
            for k in 0..4 { mean_gr = add3(mean_gr, scale3(g_rel_all[k][h], 0.25)); }
            for k in 0..4 { g_d_all[k][h] = add3(g_d_all[k][h], sub3(g_rel_all[k][h], mean_gr)); }
        }

        let mut g_up_total = vec![vec![[0.0; 3]; h_n]; up.len()];
        for k in 0..4 {
            let uq = &enc_qos[k].layers.last().unwrap().u_out;
            let (g_up_k, g_uq_k) = self.backward_cross_pair(up, uq, &ccs[k], &g_d_all[k], &mut mg);
            for j in 0..up.len() {
                for h in 0..h_n { g_up_total[j][h] = add3(g_up_total[j][h], g_up_k[j][h]); }
            }
            self.backward_sequence(&qo_toks[k], &enc_qos[k], &g_uq_k, &mut mg, &mut wgs, compute_word_grads);
        }
        self.backward_sequence(pas_toks, &enc_p, &g_up_total, &mut mg, &mut wgs, compute_word_grads);

        (logits, ce, mg, wgs)
    }

    fn apply_grad_step(
        &mut self,
        agg: &ModelV11Grad,
        active: usize,
        self_lr: f64,
        cross_lr: f64,
        wd: f64,
        bb: &mut DilatedBreathingTree,
        bb_res: Vec<(bool, Vec<DilatedAtomGrads>, FxHashMap<usize, [f64; 3]>)>,
        bb_lr: f64,
        emb_mult: f64,
    ) {
        if active == 0 { return; }
        let h_n = self.num_atoms;
        let inv_a = 1.0 / (active as f64);
        self.adam_t += 1;
        let bc1 = 1.0 - 0.9_f64.powi(self.adam_t as i32);
        let bc2 = 1.0 - 0.999_f64.powi(self.adam_t as i32);

        for li in 0..self.self_layers.len() {
            for h in 0..h_n {
                self.self_layers[li].atoms[h].apply_adamw(
                    &agg.s[li].atoms[h], &mut self.m1_s[li].atoms[h], &mut self.m2_s[li].atoms[h],
                    inv_a, self_lr, wd, bc1, bc2,
                );
                for g in 0..N_HEADS {
                    adamw_scalar(
                        &mut self.self_layers[li].v_vote[h][g], agg.s[li].v_vote[h][g] * inv_a,
                        &mut self.m1_s[li].v_vote[h][g], &mut self.m2_s[li].v_vote[h][g],
                        self_lr, wd, bc1, bc2, true,
                    );
                }
            }
            for g in 0..N_HEADS {
                adamw_scalar(
                    &mut self.self_layers[li].b_vote[g], agg.s[li].b_vote[g] * inv_a,
                    &mut self.m1_s[li].b_vote[g], &mut self.m2_s[li].b_vote[g],
                    self_lr, wd, bc1, bc2, false,
                );
            }
            self.self_layers[li].proj_restore.apply_adamw(
                &agg.s[li].proj_restore, &mut self.m1_s[li].proj_restore, &mut self.m2_s[li].proj_restore,
                inv_a, self_lr, wd, bc1, bc2,
            );
        }
        for h in 0..h_n {
            self.atoms[h].apply_adamw(&agg.atoms[h], &mut self.m1_ca[h], &mut self.m2_ca[h], inv_a, cross_lr, wd, bc1, bc2);
            for g in 0..N_HEADS {
                adamw_scalar(&mut self.v_cross[h][g], agg.v_cross[h][g] * inv_a, &mut self.m1_vc[h][g], &mut self.m2_vc[h][g], cross_lr, wd, bc1, bc2, true);
            }
        }
        for g in 0..N_HEADS {
            adamw_scalar(&mut self.b_cross[g], agg.b_cross[g] * inv_a, &mut self.m1_bc[g], &mut self.m2_bc[g], cross_lr, wd, bc1, bc2, false);
        }
        self.proj_cross_tok.apply_adamw(&agg.ptok, &mut self.m1_ptok, &mut self.m2_ptok, inv_a, cross_lr, wd, bc1, bc2);
        self.proj_final.apply_adamw(&agg.pfin, &mut self.m1_pfin, &mut self.m2_pfin, inv_a, cross_lr, wd, bc1, bc2);
        for cl in 0..3 {
            adamw_scalar(&mut self.b_nli[cl], agg.b_nli[cl] * inv_a, &mut self.m1_bn[cl], &mut self.m2_bn[cl], cross_lr, wd, bc1, bc2, false);
        }
        if bb_lr > 0.0 {
            bb.apply_parallel_results(bb_res, bb_lr, emb_mult);
        }
    }

    pub fn train_nli_batch(
        &mut self,
        bb: &mut DilatedBreathingTree,
        batch: &[(Vec<u32>, Vec<u32>, usize)],
        self_lr: f64,
        cross_lr: f64,
        wd: f64,
        gate_drop: f64,
        batch_seed: u64,
        bb_lr: f64,
    ) {
        let h_n = self.num_atoms;
        let m_n = self.m_gates;
        let n_s = self.self_layers.len();
        let upd_w = bb_lr > 0.0;
        let res: Vec<_> = batch
            .par_iter()
            .enumerate()
            .map(|(bi, (pa, hb, lbl))| {
                let dseed = batch_seed.wrapping_mul(1000003).wrapping_add(bi as u64 * 97 + 13);
                let (_, ce, mg, wgs) = self.forward_and_backward_nli(
                    bb, pa, hb, *lbl, 0.03, gate_drop, dseed, true, upd_w,
                );
                if ce <= 0.14 { (false, mg, wgs) } else { (true, mg, wgs) }
            })
            .collect();
        let mut agg = ModelV11Grad::zero(h_n, m_n, n_s);
        let mut bb_res = Vec::with_capacity(if upd_w { res.len() } else { 0 });
        let mut active = 0usize;
        for (mv, mg, wgs) in res {
            if mv { active += 1; agg.add_assign(&mg); }
            if upd_w {
                bb_res.push((mv, (0..h_n).map(|_| DilatedAtomGrads::zero()).collect(), wgs));
            }
        }
        self.apply_grad_step(&agg, active, self_lr, cross_lr, wd, bb, bb_res, bb_lr, 1.5);
    }

    pub fn train_mc_batch(
        &mut self,
        bb: &mut DilatedBreathingTree,
        batch: &[&FullLogiqaItemV11],
        self_lr: f64,
        cross_lr: f64,
        wd: f64,
        room_drop: f64,
        gate_drop: f64,
        batch_seed: u64,
        bb_lr: f64,
    ) -> usize {
        let h_n = self.num_atoms;
        let m_n = self.m_gates;
        let n_s = self.self_layers.len();
        let upd_w = bb_lr > 0.0;
        let res: Vec<_> = batch
            .par_iter()
            .enumerate()
            .map(|(bi, item)| {
                let dseed = batch_seed.wrapping_mul(1000003).wrapping_add(bi as u64 * 97 + 17);
                let (_, ce, mg, wgs) = self.forward_and_backward_mc(
                    bb, &item.pas_toks, &item.qo_toks, item.ans, room_drop, gate_drop, dseed, 0.06, true, upd_w,
                );
                if ce <= 0.18 { (false, mg, wgs) } else { (true, mg, wgs) }
            })
            .collect();
        let mut agg = ModelV11Grad::zero(h_n, m_n, n_s);
        let mut bb_res = Vec::with_capacity(if upd_w { res.len() } else { 0 });
        let mut active = 0usize;
        for (mv, mg, wgs) in res {
            if mv { active += 1; agg.add_assign(&mg); }
            if upd_w {
                bb_res.push((mv, (0..h_n).map(|_| DilatedAtomGrads::zero()).collect(), wgs));
            }
        }
        self.apply_grad_step(&agg, active, self_lr, cross_lr, wd, bb, bb_res, bb_lr, 0.5);
        active
    }

    pub fn eval_nli(&self, bb: &DilatedBreathingTree, pairs: &[(Vec<u32>, Vec<u32>, usize)]) -> (f64, f64) {
        let stats: Vec<(usize, usize, usize)> = pairs
            .par_iter()
            .map(|(pa, hb, lbl)| {
                let (logits, _, _, _) = self.forward_and_backward_nli(bb, pa, hb, 0, 0.0, 0.0, 0, false, false);
                let mut bi = 0;
                if logits[1] > logits[bi] { bi = 1; }
                if logits[2] > logits[bi] { bi = 2; }
                let ok3 = if bi == *lbl { 1 } else { 0 };
                let (bn, bok) = if *lbl == 1 || *lbl == 2 {
                    let pb = if logits[1] >= logits[2] { 1 } else { 2 };
                    (1, if pb == *lbl { 1 } else { 0 })
                } else { (0, 0) };
                (ok3, bok, bn)
            })
            .collect();
        let n3 = pairs.len().max(1) as f64;
        let ok3: usize = stats.iter().map(|x| x.0).sum();
        let bok: usize = stats.iter().map(|x| x.1).sum();
        let bn: usize = stats.iter().map(|x| x.2).sum();
        (100.0 * ok3 as f64 / n3, 100.0 * bok as f64 / bn.max(1) as f64)
    }

    pub fn eval_mc(
        &self,
        bb: &DilatedBreathingTree,
        items: &[FullLogiqaItemV11],
    ) -> (f64, usize, BTreeMap<&'static str, (usize, usize)>) {
        let hits: Vec<(bool, &'static str)> = items
            .par_iter()
            .map(|item| {
                let (logits, _, _, _) = self.forward_and_backward_mc(
                    bb, &item.pas_toks, &item.qo_toks, item.ans, 0.0, 0.0, 0, 0.0, false, false,
                );
                let mut bi = 0;
                for k in 1..4 { if logits[k] > logits[bi] { bi = k; } }
                (bi == item.ans, item.eval_qt)
            })
            .collect();
        let mut ok = 0usize;
        let mut by_t: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        for (hit, qt) in hits {
            if hit { ok += 1; }
            let e = by_t.entry(qt).or_insert((0, 0));
            e.1 += 1;
            if hit { e.0 += 1; }
        }
        (100.0 * ok as f64 / items.len().max(1) as f64, ok, by_t)
    }

    pub fn save_binary(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(p) = path.parent() { std::fs::create_dir_all(p)?; }
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"HCV111")?;
        w.write_all(&(self.num_atoms as u32).to_le_bytes())?;
        w.write_all(&(self.m_gates as u32).to_le_bytes())?;
        w.write_all(&(self.self_layers.len() as u32).to_le_bytes())?;
        let wf = |w: &mut BufWriter<File>, v: f64| w.write_all(&v.to_le_bytes());
        for sl in &self.self_layers {
            w.write_all(&(sl.ffn_stride as u32).to_le_bytes())?;
            for g in 0..N_HEADS { wf(&mut w, sl.b_vote[g])?; }
            for h in 0..self.num_atoms {
                for g in 0..N_HEADS { wf(&mut w, sl.v_vote[h][g])?; }
                let a = &sl.atoms[h];
                wf(&mut w, a.b_ffn)?;
                for r in 0..3 {
                    wf(&mut w, a.d_ffn[r])?;
                    for c in 0..3 {
                        wf(&mut w, a.w_sq[r][c])?;
                        wf(&mut w, a.w_sk[r][c])?;
                        wf(&mut w, a.w_sv[r][c])?;
                    }
                }
                for p in 0..K_SLOTS {
                    for r in 0..3 { wf(&mut w, a.m_ffn[p][r])?; }
                }
            }
            sl.proj_restore.write_binary(&mut w)?;
        }
        for g in 0..N_HEADS { wf(&mut w, self.b_cross[g])?; }
        for cl in 0..3 { wf(&mut w, self.b_nli[cl])?; }
        for h in 0..self.num_atoms {
            for g in 0..N_HEADS { wf(&mut w, self.v_cross[h][g])?; }
            let a = &self.atoms[h];
            wf(&mut w, a.c2_down_bias)?;
            wf(&mut w, a.c3_down_bias)?;
            for r in 0..3 {
                wf(&mut w, a.c2_down_anc[r])?;
                wf(&mut w, a.c3_down_anc[r])?;
                wf(&mut w, a.w_mc_abs[r])?;
                wf(&mut w, a.w_mc_rel[r])?;
                for c in 0..3 {
                    wf(&mut w, a.w_cq[r][c])?;
                    wf(&mut w, a.w_ck[r][c])?;
                    wf(&mut w, a.w_diff[r][c])?;
                    wf(&mut w, a.w_cross[r][c])?;
                    wf(&mut w, a.w_match[r][c])?;
                    wf(&mut w, a.w_rdiff[r][c])?;
                    wf(&mut w, a.w_rmatch[r][c])?;
                    wf(&mut w, a.v_nli[r][c])?;
                }
            }
            for p in 0..K_SLOTS {
                wf(&mut w, a.c1_bias[p])?;
                for r in 0..3 {
                    wf(&mut w, a.spot_q[p][r])?;
                    wf(&mut w, a.c1_down[p][r])?;
                    wf(&mut w, a.c1_up[p][r])?;
                    wf(&mut w, a.c2_up[p][r])?;
                    wf(&mut w, a.c3_up[p][r])?;
                }
            }
        }
        self.proj_cross_tok.write_binary(&mut w)?;
        self.proj_final.write_binary(&mut w)?;
        w.flush()?;
        Ok(())
    }

    pub fn load_binary(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)?;
        if &magic != b"HCV111" { return Err("Invalid HCV111 checkpoint".into()); }
        let ru32 = |r: &mut BufReader<File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b))
        };
        let rf = |r: &mut BufReader<File>| -> std::io::Result<f64> {
            let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(f64::from_le_bytes(b))
        };
        let num_atoms = ru32(&mut r)? as usize;
        let m_gates = ru32(&mut r)? as usize;
        let n_s = ru32(&mut r)? as usize;
        let mut m = Self::new(num_atoms, m_gates, 1);
        if n_s != m.self_layers.len() { return Err("Mismatched layer count".into()); }
        for sl in &mut m.self_layers {
            sl.ffn_stride = ru32(&mut r)? as usize;
            for g in 0..N_HEADS { sl.b_vote[g] = rf(&mut r)?; }
            for h in 0..num_atoms {
                for g in 0..N_HEADS { sl.v_vote[h][g] = rf(&mut r)?; }
                let a = &mut sl.atoms[h];
                a.b_ffn = rf(&mut r)?;
                for row in 0..3 {
                    a.d_ffn[row] = rf(&mut r)?;
                    for col in 0..3 {
                        a.w_sq[row][col] = rf(&mut r)?;
                        a.w_sk[row][col] = rf(&mut r)?;
                        a.w_sv[row][col] = rf(&mut r)?;
                    }
                }
                for p in 0..K_SLOTS {
                    for row in 0..3 { a.m_ffn[p][row] = rf(&mut r)?; }
                }
            }
            sl.proj_restore = ProjRestoreLayerV11::read_binary(&mut r)?;
        }
        for g in 0..N_HEADS { m.b_cross[g] = rf(&mut r)?; }
        for cl in 0..3 { m.b_nli[cl] = rf(&mut r)?; }
        for h in 0..num_atoms {
            for g in 0..N_HEADS { m.v_cross[h][g] = rf(&mut r)?; }
            let a = &mut m.atoms[h];
            a.c2_down_bias = rf(&mut r)?;
            a.c3_down_bias = rf(&mut r)?;
            for row in 0..3 {
                a.c2_down_anc[row] = rf(&mut r)?;
                a.c3_down_anc[row] = rf(&mut r)?;
                a.w_mc_abs[row] = rf(&mut r)?;
                a.w_mc_rel[row] = rf(&mut r)?;
                for col in 0..3 {
                    a.w_cq[row][col] = rf(&mut r)?;
                    a.w_ck[row][col] = rf(&mut r)?;
                    a.w_diff[row][col] = rf(&mut r)?;
                    a.w_cross[row][col] = rf(&mut r)?;
                    a.w_match[row][col] = rf(&mut r)?;
                    a.w_rdiff[row][col] = rf(&mut r)?;
                    a.w_rmatch[row][col] = rf(&mut r)?;
                    a.v_nli[row][col] = rf(&mut r)?;
                }
            }
            for p in 0..K_SLOTS {
                a.c1_bias[p] = rf(&mut r)?;
                for row in 0..3 {
                    a.spot_q[p][row] = rf(&mut r)?;
                    a.c1_down[p][row] = rf(&mut r)?;
                    a.c1_up[p][row] = rf(&mut r)?;
                    a.c2_up[p][row] = rf(&mut r)?;
                    a.c3_up[p][row] = rf(&mut r)?;
                }
            }
        }
        m.proj_cross_tok = ProjRestoreLayerV11::read_binary(&mut r)?;
        m.proj_final = ProjRestoreLayerV11::read_binary(&mut r)?;
        Ok(m)
    }
}

// ============================================================================
// Part 3: Full-Sentence 1.26 GB Corpus Streamer + Balanced NLI & Full LogiQA Loaders
// ============================================================================

fn split_full_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '\n' | '!' | '?') {
            let s = text[start..idx].trim();
            let n = s.chars().count();
            if n >= 14 && n <= 90 { out.push(s.to_string()); }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    let n = tail.chars().count();
    if n >= 14 && n <= 90 { out.push(tail.to_string()); }
    out
}

/// Stream ~800k rich full Chinese sentences across ALL 1.26 GB local corpora
/// (Wikipedia CN 501MB + Chinese Reasoning + Baike QA + BELLE + Commonsense + COIG + History).
/// STRICTLY excludes LogiQA dev/test & OCNLI val!
fn load_full_corpus_sentences(max_total: usize) -> Vec<String> {
    let mut sents = Vec::with_capacity(max_total);

    // 1. Wikipedia CN (501 MB) — encyclopedic world knowledge & definitions!
    let wiki_cap = (max_total * 28) / 100;
    let wiki_path = Path::new("data/chinese_open/massive_scale/wikipedia_cn.json");
    if wiki_path.exists() {
        if let Ok(f) = File::open(wiki_path) {
            let mut r = BufReader::with_capacity(512 * 1024, f);
            let mut buf = Vec::with_capacity(8192);
            let mut depth = 0i32;
            let mut in_str = false;
            let mut esc = false;
            let mut started = false;
            let mut chunk = [0u8; 65536];
            let mut w_cnt = 0usize;
            'wiki_loop: loop {
                let Ok(n) = r.read(&mut chunk) else { break };
                if n == 0 { break; }
                for &b in &chunk[..n] {
                    if !started {
                        if b == b'{' { started = true; depth = 1; in_str = false; esc = false; buf.clear(); buf.push(b); }
                        continue;
                    }
                    buf.push(b);
                    if in_str {
                        if esc { esc = false; } else if b == b'\\' { esc = true; } else if b == b'"' { in_str = false; }
                    } else {
                        match b {
                            b'"' => in_str = true,
                            b'{' => depth += 1,
                            b'}' => {
                                depth -= 1;
                                if depth == 0 {
                                    started = false;
                                    if let Ok(v) = serde_json::from_slice::<Value>(&buf) {
                                        if let Some(comp) = v.get("completion").and_then(|x| x.as_str()) {
                                            for s in split_full_sentences(comp).into_iter().take(4) {
                                                sents.push(s);
                                                w_cnt += 1;
                                                if w_cnt >= wiki_cap || sents.len() >= max_total { break 'wiki_loop; }
                                            }
                                        }
                                    }
                                    buf.clear();
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            println!("  [Corpus] wikipedia_cn.json: {} full sentences", w_cnt);
        }
    }

    // 2. Reasoning, QA, Encyclopedia, Commonsense, History (strictly train/open only!)
    let sources = [
        ("data/chinese_open/massive_scale/chinese_reasoning_1.jsonl", (max_total * 20) / 100),
        ("data/chinese_open/baike_qa2019/baike_qa_train.json", (max_total * 16) / 100),
        ("data/chinese_open/massive_scale/belle_1m.json", (max_total * 20) / 100),
        ("data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", (max_total * 6) / 100),
        ("data/chinese_open/massive_scale/coig_cqia.jsonl", (max_total * 6) / 100),
        ("data/shiji/segmented/shiji_segmented.txt", (max_total * 2) / 100),
        ("data/history_washed/zizhitongjian_segmented.txt", (max_total * 2) / 100),
    ];
    for (p_str, cap) in sources {
        if sents.len() >= max_total { break; }
        let path = Path::new(p_str);
        if !path.exists() { continue; }
        let Ok(f) = File::open(path) else { continue };
        let mut cnt = 0usize;
        for line_res in BufReader::with_capacity(256 * 1024, f).lines() {
            if cnt >= cap || sents.len() >= max_total { break; }
            let Ok(line) = line_res else { continue };
            let trimmed = line.trim();
            let text = if trimmed.starts_with('{') {
                if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    let mut acc = String::new();
                    for k in ["response", "answer", "a", "text", "output", "completion", "desc", "title"] {
                        if let Some(val) = v.get(k).and_then(|x| x.as_str()) {
                            if val.chars().count() >= 18 { acc = val.to_string(); break; }
                        }
                    }
                    acc
                } else { String::new() }
            } else {
                trimmed.split_whitespace().collect::<Vec<_>>().join("")
            };
            if text.is_empty() { continue; }
            for s in split_full_sentences(&text).into_iter().take(3) {
                sents.push(s);
                cnt += 1;
                if cnt >= cap || sents.len() >= max_total { break; }
            }
        }
        println!("  [Corpus] {}: {} full sentences", p_str, cnt);
    }

    sents
}

#[derive(Clone)]
pub struct FullLogiqaItemV11 {
    pub pas_toks: Vec<u32>,
    pub qo_toks: [Vec<u32>; 4],
    pub ans: usize,
    pub eval_qt: &'static str,
}

fn strip_opt_prefix(raw: &str) -> &str {
    let s = raw.trim();
    let b = s.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'A'..=b'D' | b'a'..=b'd') {
        let rest = &s[1..];
        if let Some(a) = rest.strip_prefix('.').or_else(|| rest.strip_prefix('．')).or_else(|| rest.strip_prefix('、')).or_else(|| rest.strip_prefix(':')).or_else(|| rest.strip_prefix('：')).or_else(|| rest.strip_prefix(' ')) {
            return a.trim();
        }
    }
    s.strip_prefix('.').unwrap_or(s).trim()
}

fn load_full_logiqa(path: &str, bb: &mut DilatedBreathingTree, jieba: &Jieba) -> Vec<FullLogiqaItemV11> {
    let Ok(f) = File::open(path) else { return Vec::new() };
    let mut out = Vec::new();
    for line_res in BufReader::new(f).lines() {
        let Ok(line) = line_res else { continue };
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
        let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
        let q = v.get("question").and_then(|x| x.as_str()).unwrap_or("");
        let ans = v.get("answer").and_then(|x| x.as_u64()).unwrap_or(99) as usize;
        let Some(arr) = v.get("options").and_then(|x| x.as_array()) else { continue };
        if arr.len() != 4 || ans >= 4 { continue; }

        let mut cut_ids = |s: &str| -> Vec<u32> {
            let mut ids = Vec::new();
            for raw in jieba.cut(s, false) {
                let t = raw.trim();
                if !t.is_empty() && t.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric()) {
                    ids.push(bb.intern_word(t));
                }
            }
            ids
        };

        let p_all = cut_ids(text);
        let pas_toks = if p_all.is_empty() {
            vec![MASK_ID]
        } else if p_all.len() <= MAX_LOGIQA_P {
            p_all
        } else {
            let half = MAX_LOGIQA_P / 2;
            let mut kept = Vec::with_capacity(MAX_LOGIQA_P);
            kept.extend_from_slice(&p_all[..half]);
            kept.extend_from_slice(&p_all[p_all.len() - half..]);
            kept
        };
        let q_ids = cut_ids(q);
        let mut qo_vec: Vec<Vec<u32>> = Vec::with_capacity(4);
        for o in arr {
            let o_ids = cut_ids(strip_opt_prefix(o.as_str().unwrap_or("")));
            let mut qo = Vec::with_capacity((q_ids.len() + o_ids.len()).min(MAX_LOGIQA_QO));
            for &id in q_ids.iter().take(16) { qo.push(id); }
            for &id in o_ids.iter().take(MAX_LOGIQA_QO - qo.len()) { qo.push(id); }
            if qo.is_empty() { qo.push(MASK_ID); }
            qo_vec.push(qo);
        }
        let qo_toks = [qo_vec[0].clone(), qo_vec[1].clone(), qo_vec[2].clone(), qo_vec[3].clone()];
        let eval_qt = if ["削弱", "质疑", "反驳", "动摇", "不足", "缺陷", "不能支持", "最能反驳"].iter().any(|&kw| q.contains(kw)) {
            "weaken"
        } else if ["加强", "支持", "前提", "假设", "解释", "依赖"].iter().any(|&kw| q.contains(kw)) {
            "strengthen"
        } else if ["定义", "属于"].iter().any(|&kw| q.contains(kw)) {
            "definition"
        } else if ["推出", "结论", "由此"].iter().any(|&kw| q.contains(kw)) {
            "deduce"
        } else {
            "other"
        };
        out.push(FullLogiqaItemV11 { pas_toks, qo_toks, ans, eval_qt });
    }
    out
}

fn load_balanced_nli(
    path: &str,
    bb: &mut DilatedBreathingTree,
    jieba: &Jieba,
    intern_new: bool,
    upsample_ocnli: usize,
) -> Vec<(Vec<u32>, Vec<u32>, usize)> {
    let Ok(f) = File::open(path) else { return Vec::new() };
    let mut out = Vec::new();
    for line_res in BufReader::with_capacity(256 * 1024, f).lines() {
        let Ok(line) = line_res else { continue };
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
        let ps = v.get("p").and_then(|x| x.as_str()).unwrap_or("");
        let hs = v.get("h").and_then(|x| x.as_str()).unwrap_or("");
        let lbl = v.get("label").and_then(|x| x.as_u64()).unwrap_or(99) as usize;
        let src = v.get("src").and_then(|x| x.as_str()).unwrap_or("");
        if lbl > 2 { continue; }
        let mut map_s = |s: &str, max_n: usize| -> Vec<u32> {
            let mut toks = Vec::with_capacity(max_n);
            for raw in jieba.cut(s, false) {
                let t = raw.trim();
                if !t.is_empty() && t.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric()) {
                    if intern_new {
                        toks.push(bb.intern_word(t));
                    } else if let Some(&id) = bb.word_to_id.get(t) {
                        toks.push(id);
                    }
                    if toks.len() >= max_n { break; }
                }
            }
            toks
        };
        let pt = map_s(ps, MAX_NLI_P);
        let ht = map_s(hs, MAX_NLI_H);
        if !pt.is_empty() && !ht.is_empty() {
            let reps = if src == "ocnli" { upsample_ocnli } else { 1 };
            for _ in 0..reps { out.push((pt.clone(), ht.clone(), lbl)); }
        }
    }
    out
}

// ============================================================================
// Part 4: 21-Point Central Finite-Diff Gradient Check (MLM + NLI + 4-Option MC WITH Dropout!)
// ============================================================================

fn verify_v11_gradients() -> f64 {
    let h_n = 16usize;
    let m_n = 24usize;
    let mut bb = DilatedBreathingTree::new(h_n, 0.0, 1101);
    let mask_id = bb.intern_word(MASK_TOKEN_STR);
    assert_eq!(mask_id, MASK_ID);
    let mut m = CrossSpaceModelV11::new(h_n, m_n, 1102);

    let (mlm_masked, mlm_pos, mlm_cands, pa, hb, item) = {
        let mut mk = |ws: &[&str]| -> Vec<u32> { ws.iter().map(|w| bb.intern_word(w)).collect() };
        let sent = mk(&["所有", "哺乳动物", "都", "用", "肺", "呼吸", "空气"]);
        let extra = mk(&[
            "汽车", "海洋", "电脑", "苹果", "历史", "函数", "音乐",
            "经济", "法律", "哲学", "宇宙", "天气", "森林", "桥梁", "科技",
        ]);
        let mut masked = sent.clone();
        masked[1] = MASK_ID;
        masked[5] = MASK_ID;
        let mut c1 = [0u32; MLM_CANDS];
        let mut c2 = [0u32; MLM_CANDS];
        c1[0] = sent[1];
        c2[0] = sent[5];
        for k in 1..MLM_CANDS {
            c1[k] = extra[k - 1];
            c2[k] = extra[(k + 3) % extra.len()];
        }
        let pa = mk(&["张三", "没有", "去", "北京", "开会"]);
        let hb = mk(&["张三", "去", "北京", "了"]);
        let item = FullLogiqaItemV11 {
            pas_toks: mk(&["企业", "盲目", "扩张", "增加", "负债", "因此", "资金链", "断裂"]),
            qo_toks: [
                mk(&["最能", "削弱", "企业", "拥有", "充足", "现金"]),
                mk(&["最能", "削弱", "行业", "竞争", "激烈"]),
                mk(&["最能", "削弱", "产品", "质量", "优秀"]),
                mk(&["最能", "削弱", "需求", "短期", "难", "恢复"]),
            ],
            ans: 0,
            eval_qt: "weaken",
        };
        (masked, vec![1usize, 5usize], vec![c1, c2], pa, hb, item)
    };

    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let s_dim = 2 * h_n;

    macro_rules! chk {
        ($label:expr, $ana:expr, $field:expr, $eval:expr) => {{
            let orig = $field;
            $field = orig + eps;
            let lp = $eval;
            $field = orig - eps;
            let lm = $eval;
            $field = orig;
            let num = (lp - lm) / (2.0 * eps);
            let err = ($ana - num).abs();
            if err > max_err { max_err = err; }
            println!("    grad {:30}: ana={:+.8} | num={:+.8} | err={:.2e}", $label, $ana, num, err);
        }};
    }

    // 1. Open-Vocab 16-Way Masked Cloze MLM WITH active Gated Dropout (0.15)
    let mlm_seed = 11111u64;
    let mlm_loss = |mdl: &CrossSpaceModelV11, b: &DilatedBreathingTree| -> f64 {
        mdl.forward_and_backward_mlm(b, &mlm_masked, &mlm_pos, &mlm_cands, 0.15, mlm_seed, false).0
    };
    let (_, _, _, sgs_m, wgs_m) = m.forward_and_backward_mlm(&bb, &mlm_masked, &mlm_pos, &mlm_cands, 0.15, mlm_seed, true);

    chk!("MLM: s2.proj.p_axis[3][1][0]", sgs_m[2].proj_restore.p_axis[3][1][0], m.self_layers[2].proj_restore.p_axis[3][1][0], mlm_loss(&m, &bb));
    chk!("MLM: s1.proj.w_in[4,9]", sgs_m[1].proj_restore.w_in[4 * s_dim + 9], m.self_layers[1].proj_restore.w_in[4 * s_dim + 9], mlm_loss(&m, &bb));
    chk!("MLM: s0.proj.w_out[7,3]", sgs_m[0].proj_restore.w_out[7 * m_n + 3], m.self_layers[0].proj_restore.w_out[7 * m_n + 3], mlm_loss(&m, &bb));
    chk!("MLM: s0.w_sq[2][1][0]", sgs_m[0].atoms[2].w_sq[1][0], m.self_layers[0].atoms[2].w_sq[1][0], mlm_loss(&m, &bb));
    chk!("MLM: s2.v_vote[5][4]", sgs_m[2].v_vote[5][4], m.self_layers[2].v_vote[5][4], mlm_loss(&m, &bb));
    let mask_idx = (MASK_ID as usize) * h_n + 2;
    chk!("MLM: word_atoms[MASK,2][1]", wgs_m.get(&mask_idx).copied().unwrap_or([0.0; 3])[1], bb.word_atoms[mask_idx][1], mlm_loss(&m, &bb));
    let ctx_idx = (mlm_masked[0] as usize) * h_n + 4;
    chk!("MLM: word_atoms[ctx,4][2]", wgs_m.get(&ctx_idx).copied().unwrap_or([0.0; 3])[2], bb.word_atoms[ctx_idx][2], mlm_loss(&m, &bb));
    let pos_idx = (mlm_cands[0][0] as usize) * h_n + 3;
    chk!("MLM: word_atoms[pos,3][0]", wgs_m.get(&pos_idx).copied().unwrap_or([0.0; 3])[0], bb.word_atoms[pos_idx][0], mlm_loss(&m, &bb));
    let neg_idx = (mlm_cands[0][2] as usize) * h_n + 5;
    chk!("MLM: word_atoms[neg,5][1]", wgs_m.get(&neg_idx).copied().unwrap_or([0.0; 3])[1], bb.word_atoms[neg_idx][1], mlm_loss(&m, &bb));

    // 2. NLI WITH Gated Dropout (0.15)
    let nli_seed = 22222u64;
    let nli_loss = |mdl: &CrossSpaceModelV11, b: &DilatedBreathingTree| -> f64 {
        mdl.forward_and_backward_nli(b, &pa, &hb, 2, 0.0, 0.15, nli_seed, false, false).1
    };
    let (_, _, mg_n, wg_n) = m.forward_and_backward_nli(&bb, &pa, &hb, 2, 0.0, 0.15, nli_seed, true, true);
    chk!("NLI: pfin.p_axis[2][1][2]", mg_n.pfin.p_axis[2][1][2], m.proj_final.p_axis[2][1][2], nli_loss(&m, &bb));
    chk!("NLI: pfin.w_out[9,5]", mg_n.pfin.w_out[9 * m_n + 5], m.proj_final.w_out[9 * m_n + 5], nli_loss(&m, &bb));
    chk!("NLI: ptok.w_in[6,8]", mg_n.ptok.w_in[6 * s_dim + 8], m.proj_cross_tok.w_in[6 * s_dim + 8], nli_loss(&m, &bb));
    chk!("NLI: s1.proj.p_axis[5][0][1]", mg_n.s[1].proj_restore.p_axis[5][0][1], m.self_layers[1].proj_restore.p_axis[5][0][1], nli_loss(&m, &bb));
    let wn_idx = (pa[1] as usize) * h_n + 3;
    chk!("NLI: word_atoms[没有,3][2]", wg_n.get(&wn_idx).copied().unwrap_or([0.0; 3])[2], bb.word_atoms[wn_idx][2], nli_loss(&m, &bb));

    // 3. 4-Option MC WITH RoomDrop (0.25) + GateDrop (0.25)
    let mc_seed = 33333u64;
    let mc_loss = |mdl: &CrossSpaceModelV11, b: &DilatedBreathingTree| -> f64 {
        mdl.forward_and_backward_mc(b, &item.pas_toks, &item.qo_toks, item.ans, 0.25, 0.25, mc_seed, 0.0, false, false).1
    };
    let (_, _, mg_mc, wg_mc) = m.forward_and_backward_mc(&bb, &item.pas_toks, &item.qo_toks, item.ans, 0.25, 0.25, mc_seed, 0.0, true, true);
    chk!("MC: pfin.w_in[5,4]", mg_mc.pfin.w_in[5 * s_dim + 4], m.proj_final.w_in[5 * s_dim + 4], mc_loss(&m, &bb));
    chk!("MC: ptok.p_axis[3][1][1]", mg_mc.ptok.p_axis[3][1][1], m.proj_cross_tok.p_axis[3][1][1], mc_loss(&m, &bb));
    chk!("MC: s2.proj.w_out[8,4]", mg_mc.s[2].proj_restore.w_out[8 * m_n + 4], m.self_layers[2].proj_restore.w_out[8 * m_n + 4], mc_loss(&m, &bb));
    chk!("MC: v_cross[4][6]", mg_mc.v_cross[4][6], m.v_cross[4][6], mc_loss(&m, &bb));
    let wp_idx = (item.pas_toks[2] as usize) * h_n + 5;
    chk!("MC: shared pas word[2,5][0]", wg_mc.get(&wp_idx).copied().unwrap_or([0.0; 3])[0], bb.word_atoms[wp_idx][0], mc_loss(&m, &bb));

    max_err
}

// ============================================================================
// Part 5: Full Phase 11 Clean-Sheet From-Scratch Runner (`hermitcrab_rs test-v11`)
// ============================================================================

pub fn run_v11_verification() -> Result<(), Box<dyn std::error::Error>> {
    let num_atoms = 64usize; // 192D (64x3D)
    let m_gates = M_GATES;   // 128 ReLU^2 gates in 128D (2-axis) independent cross-room space!
    let n_params = CrossSpaceModelV11::total_params(num_atoms, m_gates);
    println!("================================================================================");
    println!(" Phase 11: CLEAN-SHEET FROM-SCRATCH PRETRAINING of Native Plan A Brain!");
    println!(" ZERO old Phase 3 weights | Open Dynamic Vocab from 0 -> 1.26 GB Corpora");
    println!(" 192D (64x3D) | 2-Axis 128D Independent Space -> {} ReLU^2 Gates -> Exact 3D Restore", m_gates);
    println!(" Total Interaction Model: {} params ({:.1} KB) — 270x smaller than BERT-base!", n_params, (n_params * 8) as f64 / 1024.0);
    println!("================================================================================");

    println!("[Step 1] Central Finite-Difference Gradient Check (19 checks: MLM + NLI + 4-Option MC WITH Dropout!):");
    let max_err = verify_v11_gradients();
    println!(
        "  ==> Max Gradient Error = {:.2e} [{}]",
        max_err, if max_err < 1e-5 { "EXACT PASS" } else { "FAIL" }
    );
    if max_err >= 1e-4 {
        return Err(format!("Phase 11 gradient check failed: {}", max_err).into());
    }

    let jieba = Jieba::new();
    let mlm_bb_ckpt = Path::new("outputs/v11_mlm_bb.bin");
    let mlm_m_ckpt = Path::new("outputs/v11_mlm_model.bin");

    // ========================================================================
    // Stage 0: FROM-SCRATCH Open-Vocab Streaming Masked Cloze Pretraining (1.26 GB Corpora!)
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Stage 0] From-Scratch Open-Vocab 16-Way Masked Cloze Pretraining (1.26 GB Corpora)");
    println!("================================================================================");
    let t_corp = Instant::now();
    let raw_sents = load_full_corpus_sentences(800_000);
    println!("  Streamed {} full sentences in {:.1}s (threads={})", raw_sents.len(), t_corp.elapsed().as_secs_f64(), rayon::current_num_threads());

    // Parallel Jieba tokenization first (blazing fast across 24 cores!)
    let t_tok = Instant::now();
    let tok_sents: Vec<Vec<String>> = raw_sents
        .par_iter()
        .map(|s| {
            let mut toks = Vec::with_capacity(MAX_MLM_T);
            for raw in jieba.cut(s, false) {
                let t = raw.trim();
                if !t.is_empty() && t.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric()) {
                    toks.push(t.to_string());
                    if toks.len() >= MAX_MLM_T { break; }
                }
            }
            toks
        })
        .filter(|v| v.len() >= 6)
        .collect();
    drop(raw_sents);

    let mut srng = FastRng::new(20261101);
    let mut perm: Vec<usize> = (0..tok_sents.len()).collect();
    for i in (1..perm.len()).rev() {
        let j = (srng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let val_n = 4000.min(perm.len() / 20);
    let tr_n = perm.len() - val_n;
    println!("  Tokenized {} valid sentences in {:.1}s (train={}, unseen val={})", tok_sents.len(), t_tok.elapsed().as_secs_f64(), tr_n, val_n);

    let (mut bb, mut model, val_mlm_ids) = if mlm_bb_ckpt.exists() && mlm_m_ckpt.exists() {
        let tl = Instant::now();
        let bb = DilatedBreathingTree::load_binary(mlm_bb_ckpt)?;
        let model = CrossSpaceModelV11::load_binary(mlm_m_ckpt)?;
        let val_ids: Vec<Vec<u32>> = perm[tr_n..]
            .iter()
            .map(|&k| tok_sents[k].iter().filter_map(|w| bb.word_to_id.get(w).copied()).collect::<Vec<_>>())
            .filter(|v| v.len() >= 6)
            .collect();
        let va0 = model.eval_mlm(&bb, &val_ids);
        println!(
            "  Loaded cached Stage 0 MLM Plan A Brain ({} open words) in {:.2}s | Unseen 16-Way Cloze = {:.2}%",
            bb.id_to_word.len(), tl.elapsed().as_secs_f64(), va0
        );
        (bb, model, val_ids)
    } else {
        // BRAND NEW 0-word open dynamic vocabulary!
        let mut bb = DilatedBreathingTree::new(num_atoms, 0.0, 20261111);
        let mid = bb.intern_word(MASK_TOKEN_STR);
        assert_eq!(mid, MASK_ID);
        let mut model = CrossSpaceModelV11::new(num_atoms, m_gates, 20261112);

        // Dynamically grow open vocab as training sentences stream in!
        let mut tr_ids: Vec<Vec<u32>> = Vec::with_capacity(tr_n);
        for &k in &perm[..tr_n] {
            let ids: Vec<u32> = tok_sents[k].iter().map(|w| bb.intern_word(w)).collect();
            tr_ids.push(ids);
        }
        let val_ids: Vec<Vec<u32>> = perm[tr_n..]
            .iter()
            .map(|&k| tok_sents[k].iter().filter_map(|w| bb.word_to_id.get(w).copied()).collect::<Vec<_>>())
            .filter(|v| v.len() >= 6)
            .collect();
        drop(tok_sents);

        let va_init = model.eval_mlm(&bb, &val_ids);
        println!(
            "  Fresh 0->{} Open Dynamic Vocab | [Init] Unseen 16-Way Masked Cloze = {:.2}% (Random = 6.25%)",
            bb.id_to_word.len(), va_init
        );

        let t_mlm = Instant::now();
        let mut bstep = 1u64;
        let mut rng_m = FastRng::new(20261113);
        let mut best_mlm = 0.0f64;
        let mut best_bb = bb.clone();
        let mut best_m = model.clone();

        // 2 full passes over ~800k sentences = ~3.2M masked cloze predictions!
        for pass in 0..2usize {
            for i in (1..tr_ids.len()).rev() {
                let j = (rng_m.next_u64() as usize) % (i + 1);
                tr_ids.swap(i, j);
            }
            let lr = if pass == 0 { 0.0032 } else { 0.0014 };
            let bb_lr = if pass == 0 { 0.0080 } else { 0.0035 };
            let mut idx = 0usize;
            let mut sb = 0usize;
            let mut tr_hits = 0usize;
            let mut tr_cnt = 0usize;
            let mut act_sum = 0usize;
            let mut tot_b = 0usize;
            while idx < tr_ids.len() {
                let end = (idx + 64).min(tr_ids.len());
                let (act, hits, cnt) = model.train_mlm_batch(&mut bb, &tr_ids[idx..end], lr, 2e-4, 0.08, bstep, bb_lr);
                bstep += 1;
                sb += 1;
                act_sum += act;
                tot_b += end - idx;
                tr_hits += hits;
                tr_cnt += cnt;
                idx = end;

                if sb % 3125 == 0 || idx == tr_ids.len() {
                    let va = model.eval_mlm(&bb, &val_ids);
                    println!(
                        "  [Stage 0 MLM Pass {} | {:6} | {:6.1}s] Tr_16Way={:5.2}% | Unseen 16-Way Cloze={:5.2}% | Active={:5.1}%",
                        pass + 1, idx, t_mlm.elapsed().as_secs_f64(),
                        100.0 * tr_hits as f64 / tr_cnt.max(1) as f64,
                        va,
                        100.0 * act_sum as f64 / tot_b.max(1) as f64
                    );
                    tr_hits = 0; tr_cnt = 0; act_sum = 0; tot_b = 0;
                    if va > best_mlm {
                        best_mlm = va;
                        best_bb = bb.clone();
                        best_m = model.clone();
                    }
                }
            }
        }

        best_bb.save_binary(mlm_bb_ckpt)?;
        best_m.save_binary(mlm_m_ckpt)?;
        println!(
            "  ==> STAGE 0 COMPLETE! Best Unseen 16-Way Masked Cloze = {:.2}% (vs Random 6.25%) | Saved -> {} & {}",
            best_mlm, mlm_bb_ckpt.display(), mlm_m_ckpt.display()
        );
        (best_bb, best_m, val_ids)
    };

    let mlm_pre = model.eval_mlm(&bb, &val_mlm_ids);

    // ========================================================================
    // Stage 1: Balanced Native-OCNLI (2x) + CMNLI on Pretrained Plan A Brain (6 Epochs)
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Stage 1] Balanced NLI (2x OCNLI + CMNLI) on From-Scratch Pretrained Plan A Brain");
    println!("================================================================================");
    let nli_bb_ckpt = Path::new("outputs/v11_nli_bb.bin");
    let nli_m_ckpt = Path::new("outputs/v11_nli_model.bin");

    let (bb_nli, model_nli, nli_train_replay, nli_val) = if nli_bb_ckpt.exists() && nli_m_ckpt.exists() {
        let tl = Instant::now();
        let mut bb_l = DilatedBreathingTree::load_binary(nli_bb_ckpt)?;
        let m_l = CrossSpaceModelV11::load_binary(nli_m_ckpt)?;
        let nli_tr = load_balanced_nli("data/logic_open/cn_nli_train.jsonl", &mut bb_l, &jieba, false, 1);
        let nli_va = load_balanced_nli("data/logic_open/cn_nli_val.jsonl", &mut bb_l, &jieba, false, 1);
        println!("  Loaded cached Stage 1 NLI checkpoints in {:.2}s!", tl.elapsed().as_secs_f64());
        (bb_l, m_l, nli_tr, nli_va)
    } else {
        let mut nli_train = load_balanced_nli("data/logic_open/cn_nli_train.jsonl", &mut bb, &jieba, true, 2);
        let nli_val = load_balanced_nli("data/logic_open/cn_nli_val.jsonl", &mut bb, &jieba, false, 1);
        println!(
            "  Open Vocab after NLI intern: {} words | Balanced NLI train={} | Unseen OCNLI val={}",
            bb.id_to_word.len(), nli_train.len(), nli_val.len()
        );
        model.reset_adam();
        let (v3_0, vb_0) = model.eval_nli(&bb, &nli_val);
        println!("  [Epoch 0 Init] Unseen OCNLI 3-Way={:.2}% | Ent-vs-Con={:.2}%", v3_0, vb_0);

        let mut rng = FastRng::new(111111);
        let t_nli = Instant::now();
        let mut best_ocnli = 0.0f64;
        let mut best_bb = bb.clone();
        let mut best_m = model.clone();
        let mut bstep = 1u64;

        for ep in 0..6usize {
            for i in (1..nli_train.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                nli_train.swap(i, j);
            }
            // Differential LR: gentler on Stage-0 pretrained Self-Layers, faster on fresh Cross-Breathing!
            let (self_lr, cross_lr, bb_lr) = match ep {
                0 => (0.0016, 0.0030, 0.0040),
                1 => (0.0018, 0.0026, 0.0040),
                2 | 3 => (0.0010, 0.0014, 0.0022),
                _ => (0.00045, 0.00055, 0.0009),
            };
            let mut idx = 0;
            let mut step_b = 0usize;
            while idx < nli_train.len() {
                let end = (idx + 64).min(nli_train.len());
                model.train_nli_batch(&mut bb, &nli_train[idx..end], self_lr, cross_lr, 3e-4, 0.14, bstep, bb_lr);
                bstep += 1;
                idx = end;
                step_b += 1;
                if step_b % 3800 == 0 || idx == nli_train.len() {
                    let (v3, vb) = model.eval_nli(&bb, &nli_val);
                    let (tr3, _) = model.eval_nli(&bb, &nli_train[..3000]);
                    println!(
                        "  [V11 From-Scratch NLI Ep {} | {:6} | {:6.1}s] Tr_NLI={:5.2}% | Unseen OCNLI 3-Way={:5.2}% | Ent-vs-Con={:5.2}%",
                        ep + 1, idx, t_nli.elapsed().as_secs_f64(), tr3, v3, vb
                    );
                    if v3 > best_ocnli {
                        best_ocnli = v3;
                        best_bb = bb.clone();
                        best_m = model.clone();
                    }
                }
            }
        }
        best_bb.save_binary(nli_bb_ckpt)?;
        best_m.save_binary(nli_m_ckpt)?;
        println!("  Saved Phase 11 NLI checkpoints -> {} & {}", nli_bb_ckpt.display(), nli_m_ckpt.display());
        (best_bb, best_m, nli_train, nli_val)
    };

    let (v3_pre, vb_pre) = model_nli.eval_nli(&bb_nli, &nli_val);
    let mlm_after_nli = model_nli.eval_mlm(&bb_nli, &val_mlm_ids);
    println!(
        "\n  ==> PHASE 11 (FROM-SCRATCH PRETRAINED PLAN A, {:.1} KB) BEST UNSEEN OCNLI: 3-Way = {:.2}% | Ent-vs-Con = {:.2}%",
        (n_params * 8) as f64 / 1024.0, v3_pre, vb_pre
    );
    println!(
        "      Progression: P5(44.54%) -> P6(50.27%) -> P7(54.24%) -> P8 384D(55.22%) -> P9/10 Old-BB(58.44%) -> P11 Native-Pretrain({:.2}%)",
        v3_pre
    );
    println!("      Stage 0 Cloze Retention after 6 ep NLI: {:.2}% (was {:.2}%)", mlm_after_nli, mlm_pre);

    // ========================================================================
    // Stage 2: Anti-Memorization Full-Passage LogiQA 2.0 (Zero-Shot + Frozen-Vocab FT)
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Stage 2] Anti-Memorization Full-Passage LogiQA 2.0 on Native Pretrained Plan A");
    println!("   Frozen Vocab (bb_lr=0.0) | GateDrop=0.25 | RoomDrop=0.25 | wd=0.02 | NLI Replay 1/10");
    println!("================================================================================");

    let mut bb_mc = bb_nli.clone();
    let mut m_mc = model_nli.clone();
    let tr_items = load_full_logiqa("data/logic_open/train_zh.txt", &mut bb_mc, &jieba);
    let dev_items = load_full_logiqa("data/logic_open/dev_zh.txt", &mut bb_mc, &jieba);
    let te_items = load_full_logiqa("data/logic_open/test_zh.txt", &mut bb_mc, &jieba);
    println!("  Loaded Full-Length LogiQA 2.0: train={} | dev={} | blind test={}", tr_items.len(), dev_items.len(), te_items.len());

    for h in 0..num_atoms {
        m_mc.atoms[h].w_mc_abs = sub3(m_mc.atoms[h].v_nli[1], m_mc.atoms[h].v_nli[2]);
        m_mc.atoms[h].w_mc_rel = scale3(sub3(m_mc.atoms[h].v_nli[1], m_mc.atoms[h].v_nli[2]), 0.5);
    }
    m_mc.reset_adam();

    let (zs_dev, _, _) = m_mc.eval_mc(&bb_mc, &dev_items);
    let (zs_te, zs_ok, zs_bt) = m_mc.eval_mc(&bb_mc, &te_items);
    println!(
        "  [Zero-Shot Full-Passage Init] Dev={:.2}% | Unseen Test={}/{} = {:.2}% | {}",
        zs_dev, zs_ok, te_items.len(), zs_te, format_breakdown(&zs_bt)
    );

    let mut best_dev = 0.0f64;
    let mut best_te_snap = (0.0, 0usize, BTreeMap::new());
    let mut best_ft_m = m_mc.clone();
    let mut order: Vec<usize> = (0..tr_items.len()).collect();
    let mut rng_mc = FastRng::new(112233);
    let t_mc = Instant::now();
    let mut bstep = 1u64;
    let rn_nli = nli_train_replay.len();

    for ep in 0..6usize {
        for i in (1..order.len()).rev() {
            let j = (rng_mc.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let (slr, clr) = match ep {
            0 | 1 => (0.0005, 0.0009),
            2 | 3 => (0.0003, 0.0005),
            _ => (0.00015, 0.00025),
        };
        let mut idx = 0;
        let mut act_sum = 0usize;
        let mut step_c = 0usize;
        while idx < order.len() {
            let end = (idx + 32).min(order.len());
            let batch: Vec<&FullLogiqaItemV11> = order[idx..end].iter().map(|&k| &tr_items[k]).collect();
            act_sum += m_mc.train_mc_batch(&mut bb_mc, &batch, slr, clr, 0.02, 0.25, 0.25, bstep, 0.0);
            bstep += 1;
            step_c += 1;
            idx = end;

            if step_c % 10 == 0 && rn_nli > 64 {
                let mut r_nli = Vec::with_capacity(64);
                for _ in 0..64 {
                    let k = (rng_mc.next_u64() as usize) % rn_nli;
                    r_nli.push(nli_train_replay[k].clone());
                }
                m_mc.train_nli_batch(&mut bb_mc, &r_nli, slr * 0.6, clr * 0.6, 5e-4, 0.15, bstep, 0.0);
                bstep += 1;
            }
        }
        let (tr_a, _, _) = m_mc.eval_mc(&bb_mc, &tr_items[..2000]);
        let (dev_a, _, _) = m_mc.eval_mc(&bb_mc, &dev_items);
        let (nli_ret, _) = m_mc.eval_nli(&bb_mc, &nli_val[..1000.min(nli_val.len())]);
        println!(
            "  [V11 Anti-Mem Ep {} | {:5.1}s] Train={:5.2}% | Dev={:5.2}% | Gap={:5.2}% | Active={:5.1}% | OCNLI_Ret={:5.2}%",
            ep + 1, t_mc.elapsed().as_secs_f64(), tr_a, dev_a, tr_a - dev_a, 100.0 * act_sum as f64 / tr_items.len() as f64, nli_ret
        );
        if dev_a > best_dev {
            best_dev = dev_a;
            best_te_snap = m_mc.eval_mc(&bb_mc, &te_items);
            best_ft_m = m_mc.clone();
        }
    }

    let _ = best_ft_m.save_binary(Path::new("outputs/v11_ft_model.bin"));
    let (ret_nli3, ret_nlib) = best_ft_m.eval_nli(&bb_mc, &nli_val);
    let ret_mlm = best_ft_m.eval_mlm(&bb_mc, &val_mlm_ids);
    println!(
        "\n  ==> PHASE 11 (NATIVE PRETRAINED PLAN A) BLIND UNSEEN LogiQA 2.0 Test: {}/{} = {:.2}% (Dev={:.2}%)",
        best_te_snap.1, te_items.len(), best_te_snap.0, best_dev
    );
    println!("      Breakdown: {}", format_breakdown(&best_te_snap.2));
    println!(
        "      Retention Audit: Unseen OCNLI 3-Way={:.2}% (was {:.2}%) | Ent-vs-Con={:.2}% (was {:.2}%) | 16-Way Cloze={:.2}% (was {:.2}%)",
        ret_nli3, v3_pre, ret_nlib, vb_pre, ret_mlm, mlm_pre
    );

    {
        let mut te_m = te_items.clone();
        for x in &mut te_m { x.pas_toks = vec![MASK_ID]; }
        let (ctl_te, ctl_ok, ctl_bt) = best_ft_m.eval_mc(&bb_mc, &te_m);
        println!(
            "  [Passage-Ablation Check (Masking Passage at Test Time!)] {}/{} = {:.2}% (vs {:.2}% WITH Passage = {:+.2} pts true Passage Gain!) | {}",
            ctl_ok, te_m.len(), ctl_te, best_te_snap.0, best_te_snap.0 - ctl_te, format_breakdown(&ctl_bt)
        );
    }

    eval_probes(&bb_mc, &jieba, "Phase 11 From-Scratch Pretrained Plan A Backbone");
    Ok(())
}
