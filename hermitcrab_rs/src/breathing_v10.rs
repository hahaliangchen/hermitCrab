//! Phase 10: Plan A v2 — Dual-Orthogonal-Axis 3D->2D Scalar Projection + Independent Cross-Room Space
//! with Consistent Gated Dropout + Exact 3D Restoration + Frozen-Vocab Anti-Memorization LogiQA 2.0!
//!
//! Directly upgrades Phase 9 (`58.44%` OCNLI / `75.64%` Ent-vs-Con / `40.1%` deduce, but Stage 2 memorized
//! `Train 49.7%` vs `Test 31.37%` due to zero dropout inside `ProjRestoreLayer` & unlocked word_atoms):
//!   1. Dual-Orthogonal-Axis Projection (2x cross-room visibility per 3D room, 100% lossless recovery!):
//!        p_{h,0} perp p_{h,1} on S^2 (Gram-Schmidt orthonormalized every step)
//!        s_{h,0} = <p_{h,0}, u_h>,   s_{h,1} = <p_{h,1}, u_h>
//!        u_h_perp = u_h - s_{h,0}*p_{h,0} - s_{h,1}*p_{h,1}
//!   2. Independent Cross-Room Scalar Space (`2H = 128D -> M = 96` Bounded ReLU^2 Gates) WITH Gated Dropout:
//!        z_m = b_m + (1/sqrt(2H)) * sum_c W_in[m, c] * s_c
//!        a_m = drop_mask[m] * ReLU^2(z_m) / (1 + 0.1 * ReLU^2(z_m))
//!        ds_c = (1/sqrt(M)) * sum_{m in active} W_out[c, m] * a_m   (exact sparse acceleration!)
//!   3. Exact Restoration Back to 3D:
//!        u_h_new = unit3(u_h_perp + (s_{h,0}+ds_{h,0})*p_{h,0} + (s_{h,1}+ds_{h,1})*p_{h,1})
//!               === unit3(u_h + ds_{h,0}*p_{h,0} + ds_{h,1}*p_{h,1})
//!      Supports BOTH Householder flips AND continuous 2D rotations inside room h's (p0, p1) plane!
//!   4. Anti-Memorization Stage 2 (`LogiQA 2.0`):
//!        - Gated Dropout = 0.25 inside ALL 5 ProjRestoreLayer2Axis layers + 0.25 room dropout in MC head!
//!        - Frozen `word_atoms` (`bb_lr = 0.0`) -> 0.0000% lexical distortion, blocks rote memorization!
//!        - Stronger NLI Replay (1 NLI batch per 10 LogiQA batches) + wd = 0.02!

use crate::breathing_cross::{
    eval_selfsup_val, format_breakdown, load_logiqa_cross, CrossQuestion,
};
use crate::breathing_floors::{DynamicFloorTower, FloorAtom, GroundState};
use crate::breathing_scale::{
    eval_probes, load_massive_triples, tokenize_ordered, DilatedAtomGrads, DilatedBreathingTree,
};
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
const M_GATES: usize = 96; // 96 ReLU^2 transistor gates in the 128D (2-axis x 64 rooms) independent space!
const EPS_ATTN: f64 = 0.08;
const EPS_SPOT: f64 = 0.15;
const NLI_TEMP: f64 = 4.0;
const MC_TEMP: f64 = 4.0;
const MAX_NLI_P: usize = 40;
const MAX_NLI_H: usize = 28;
const MAX_LOGIQA_P: usize = 112;
const MAX_LOGIQA_QO: usize = 48;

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
// Part 0: Core Upgrade — `ProjRestoreLayer2Axis`
//   3D Rooms -> 2 Orthonormal Scalars/Room -> Independent 2H-Dim Space + Gated Dropout -> Restore 3D!
// ============================================================================

#[derive(Clone)]
pub struct ProjRestoreLayer2Axis {
    pub h_n: usize,
    pub m_n: usize,
    pub p_axis: Vec<[[f64; 3]; 2]>, // [H][2] strictly orthonormal projection & restoration axes on S^2
    pub w_in: Vec<f64>,             // [M * 2H] row-major
    pub b_in: Vec<f64>,             // [M]
    pub w_out: Vec<f64>,            // [2H * M] row-major
}

#[derive(Clone)]
struct ProjRestoreGrad2 {
    p_axis: Vec<[[f64; 3]; 2]>,
    w_in: Vec<f64>,
    b_in: Vec<f64>,
    w_out: Vec<f64>,
}

struct ProjTokCache2 {
    s_in: Vec<f64>,       // [2H]
    z_gate: Vec<f64>,     // [M]
    a_gate: Vec<f64>,     // [M]
    active_m: Vec<usize>, // indices where drop_mask[m] > 0 && z_gate[m] > 0 (exact sparse accel!)
    ds: Vec<f64>,         // [2H]
    raw_out: Vec<[f64; 3]>,
    u_out: Vec<[f64; 3]>,
}

impl ProjRestoreGrad2 {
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

impl ProjRestoreLayer2Axis {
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
        // Small output init so Epoch 0 begins near 100% exact lossless restoration!
        let w_out = (0..s_dim * m_n).map(|_| rng.next_normal() * 0.06).collect();
        Self { h_n, m_n, p_axis, w_in, b_in, w_out }
    }

    fn forward_one(&self, u_in: &[[f64; 3]], drop_mask: &[f64]) -> ProjTokCache2 {
        let h_n = self.h_n;
        let m_n = self.m_n;
        let s_dim = 2 * h_n;
        let inv_ss = 1.0 / (s_dim as f64).sqrt();
        let inv_sm = 1.0 / (m_n as f64).sqrt();

        // 1. Dual-Orthogonal-Axis Projection: 3D room -> 2 orthonormal scalars!
        let mut s_in = vec![0.0; s_dim];
        for h in 0..h_n {
            s_in[2 * h] = dot3(self.p_axis[h][0], u_in[h]);
            s_in[2 * h + 1] = dot3(self.p_axis[h][1], u_in[h]);
        }

        // 2. Independent 2H-Dim Cross-Room Scalar Space + Bounded ReLU^2 + Gated Dropout!
        let mut z_gate = vec![0.0; m_n];
        let mut a_gate = vec![0.0; m_n];
        let mut active_m = Vec::with_capacity(m_n);
        for m in 0..m_n {
            let dm = drop_mask[m];
            if dm == 0.0 {
                continue;
            }
            let row = &self.w_in[m * s_dim..(m + 1) * s_dim];
            let mut acc = 0.0;
            for c in 0..s_dim {
                acc += row[c] * s_in[c];
            }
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
            for &m in &active_m {
                acc += row[m] * a_gate[m];
            }
            ds[c] = acc * inv_sm;
        }

        // 3. Exact Restoration back to 3D:
        //    u_perp + (s0 + ds0)*p0 + (s1 + ds1)*p1 === u_in + ds0*p0 + ds1*p1!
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

        ProjTokCache2 { s_in, z_gate, a_gate, active_m, ds, raw_out, u_out }
    }

    fn backward_one(
        &self,
        u_in: &[[f64; 3]],
        cache: &ProjTokCache2,
        drop_mask: &[f64],
        g_u_out: &[[f64; 3]],
        grads: &mut ProjRestoreGrad2,
    ) -> Vec<[f64; 3]> {
        let h_n = self.h_n;
        let m_n = self.m_n;
        let s_dim = 2 * h_n;
        let inv_ss = 1.0 / (s_dim as f64).sqrt();
        let inv_sm = 1.0 / (m_n as f64).sqrt();

        let mut g_u_in = vec![[0.0; 3]; h_n];
        let mut g_ds = vec![0.0; s_dim];

        // Backprop Step 3: unit3(u_in[h] + ds0*p0 + ds1*p1)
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

        // Backprop Step 2 (sparse over active_m — 100% bit-exact!)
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

        // Backprop Step 1: s_{h,0} = dot3(p0, u_h), s_{h,1} = dot3(p1, u_h)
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
        g: &ProjRestoreGrad2,
        m1: &mut ProjRestoreGrad2,
        m2: &mut ProjRestoreGrad2,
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
            // Enforce strict Gram-Schmidt orthonormality on S^2 after every step!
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
// Part 1: 3-Layer Cross-Space Self-Breathing + Dual-Axis `ProjRestoreLayer2Axis`
// ============================================================================

#[derive(Clone)]
pub struct SelfAtomV10 {
    pub w_sq: [[f64; 3]; 3],
    pub w_sk: [[f64; 3]; 3],
    pub w_sv: [[f64; 3]; 3],
    pub d_ffn: [f64; 3],
    pub b_ffn: f64,
    pub m_ffn: [[f64; 3]; K_SLOTS],
}

impl SelfAtomV10 {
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
pub struct SelfLayerV10 {
    pub num_atoms: usize,
    pub ffn_stride: usize,
    pub atoms: Vec<SelfAtomV10>,
    pub v_vote: Vec<[f64; N_HEADS]>,
    pub b_vote: [f64; N_HEADS],
    pub proj_restore: ProjRestoreLayer2Axis,
}

#[derive(Clone)]
struct SelfGradV10 {
    atoms: Vec<SelfAtomV10>,
    v_vote: Vec<[f64; N_HEADS]>,
    b_vote: [f64; N_HEADS],
    proj_restore: ProjRestoreGrad2,
}

impl SelfGradV10 {
    fn zero(h_n: usize, m_n: usize) -> Self {
        Self {
            atoms: (0..h_n).map(|_| SelfAtomV10::zero()).collect(),
            v_vote: vec![[0.0; N_HEADS]; h_n],
            b_vote: [0.0; N_HEADS],
            proj_restore: ProjRestoreGrad2::zero(h_n, m_n),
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

struct SelfCacheV10 {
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
    pr_caches: Vec<ProjTokCache2>,
    u_out: Vec<Vec<[f64; 3]>>,
}

impl SelfLayerV10 {
    fn new(num_atoms: usize, m_gates: usize, ffn_stride: usize, rng: &mut FastRng) -> Self {
        let atoms = (0..num_atoms).map(|_| SelfAtomV10::new(rng)).collect();
        let home_w = 2.0 / ((num_atoms / N_HEADS).max(1) as f64);
        let mut v_vote = vec![[0.0; N_HEADS]; num_atoms];
        for h in 0..num_atoms {
            let hg = h & (N_HEADS - 1);
            for g in 0..N_HEADS {
                v_vote[h][g] = if g == hg { home_w } else { rng.next_normal() * 0.025 };
            }
        }
        let proj_restore = ProjRestoreLayer2Axis::new(num_atoms, m_gates, rng);
        Self { num_atoms, ffn_stride, atoms, v_vote, b_vote: [0.25; N_HEADS], proj_restore }
    }

    fn forward(&self, u_in: &[Vec<[f64; 3]>], drop_mask: Vec<f64>) -> SelfCacheV10 {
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

        SelfCacheV10 { q_rot, k_rot, v_val, e_mat, row_den, ctx, s_ffn, z_mid, u_mid, drop_mask, pr_caches, u_out }
    }

    fn backward(
        &self,
        u_in: &[Vec<[f64; 3]>],
        sc: &SelfCacheV10,
        g_u_out: &[Vec<[f64; 3]>],
        grads: &mut SelfGradV10,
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
// Part 2: Cross-Space 3D Discrepancy Breathing + Dual-Axis `ProjRestoreLayer2Axis`
// ============================================================================

#[derive(Clone)]
pub struct CrossAtomV10 {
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

impl CrossAtomV10 {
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
pub struct CrossSpaceModelV10 {
    pub num_atoms: usize,
    pub m_gates: usize,
    pub self_layers: Vec<SelfLayerV10>,
    pub v_cross: Vec<[f64; N_HEADS]>,
    pub b_cross: [f64; N_HEADS],
    pub atoms: Vec<CrossAtomV10>,
    pub proj_cross_tok: ProjRestoreLayer2Axis,
    pub proj_final: ProjRestoreLayer2Axis,
    pub b_nli: [f64; 3],
    // AdamW moments
    m1_s: Vec<SelfGradV10>,
    m2_s: Vec<SelfGradV10>,
    m1_vc: Vec<[f64; N_HEADS]>,
    m2_vc: Vec<[f64; N_HEADS]>,
    m1_bc: [f64; N_HEADS],
    m2_bc: [f64; N_HEADS],
    m1_ca: Vec<CrossAtomV10>,
    m2_ca: Vec<CrossAtomV10>,
    m1_ptok: ProjRestoreGrad2,
    m2_ptok: ProjRestoreGrad2,
    m1_pfin: ProjRestoreGrad2,
    m2_pfin: ProjRestoreGrad2,
    m1_bn: [f64; 3],
    m2_bn: [f64; 3],
    adam_t: u64,
}

#[derive(Clone)]
struct ModelV10Grad {
    s: Vec<SelfGradV10>,
    v_cross: Vec<[f64; N_HEADS]>,
    b_cross: [f64; N_HEADS],
    atoms: Vec<CrossAtomV10>,
    ptok: ProjRestoreGrad2,
    pfin: ProjRestoreGrad2,
    b_nli: [f64; 3],
}

impl ModelV10Grad {
    fn zero(h_n: usize, m_n: usize, n_self: usize) -> Self {
        Self {
            s: (0..n_self).map(|_| SelfGradV10::zero(h_n, m_n)).collect(),
            v_cross: vec![[0.0; N_HEADS]; h_n],
            b_cross: [0.0; N_HEADS],
            atoms: (0..h_n).map(|_| CrossAtomV10::zero()).collect(),
            ptok: ProjRestoreGrad2::zero(h_n, m_n),
            pfin: ProjRestoreGrad2::zero(h_n, m_n),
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

struct SeqEncodeCacheV10 {
    u0: Vec<Vec<[f64; 3]>>,
    layers: Vec<SelfCacheV10>,
}

struct CrossPairCacheV10 {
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
    df_pr: Vec<ProjTokCache2>,
    df_u: Vec<Vec<[f64; 3]>>,
    dr_raw: Vec<Vec<[f64; 3]>>,
    dr_u0: Vec<Vec<[f64; 3]>>,
    dr_pr: Vec<ProjTokCache2>,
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
    pfin_cache: ProjTokCache2,
    d_out: Vec<[f64; 3]>,
}

impl CrossSpaceModelV10 {
    pub fn total_params(h_n: usize, m_n: usize) -> usize {
        let s_l = h_n * SelfAtomV10::NUM_PARAMS + h_n * N_HEADS + N_HEADS + ProjRestoreLayer2Axis::num_params(h_n, m_n);
        let c_l = h_n * CrossAtomV10::NUM_PARAMS + h_n * N_HEADS + N_HEADS + 3 + 2 * ProjRestoreLayer2Axis::num_params(h_n, m_n);
        3 * s_l + c_l
    }

    pub fn new(num_atoms: usize, m_gates: usize, seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let strides = [1usize, 5, 17];
        let self_layers: Vec<SelfLayerV10> = strides
            .iter()
            .map(|&st| SelfLayerV10::new(num_atoms, m_gates, st, &mut rng))
            .collect();
        let home_w = 2.0 / ((num_atoms / N_HEADS).max(1) as f64);
        let mut v_cross = vec![[0.0; N_HEADS]; num_atoms];
        for h in 0..num_atoms {
            let hg = h & (N_HEADS - 1);
            for g in 0..N_HEADS {
                v_cross[h][g] = if g == hg { home_w } else { rng.next_normal() * 0.025 };
            }
        }
        let atoms = (0..num_atoms).map(|_| CrossAtomV10::new(&mut rng)).collect();
        let proj_cross_tok = ProjRestoreLayer2Axis::new(num_atoms, m_gates, &mut rng);
        let proj_final = ProjRestoreLayer2Axis::new(num_atoms, m_gates, &mut rng);
        let n_s = self_layers.len();
        Self {
            num_atoms, m_gates, self_layers, v_cross, b_cross: [0.25; N_HEADS], atoms,
            proj_cross_tok, proj_final, b_nli: [0.0; 3],
            m1_s: (0..n_s).map(|_| SelfGradV10::zero(num_atoms, m_gates)).collect(),
            m2_s: (0..n_s).map(|_| SelfGradV10::zero(num_atoms, m_gates)).collect(),
            m1_vc: vec![[0.0; N_HEADS]; num_atoms], m2_vc: vec![[0.0; N_HEADS]; num_atoms],
            m1_bc: [0.0; N_HEADS], m2_bc: [0.0; N_HEADS],
            m1_ca: (0..num_atoms).map(|_| CrossAtomV10::zero()).collect(),
            m2_ca: (0..num_atoms).map(|_| CrossAtomV10::zero()).collect(),
            m1_ptok: ProjRestoreGrad2::zero(num_atoms, m_gates),
            m2_ptok: ProjRestoreGrad2::zero(num_atoms, m_gates),
            m1_pfin: ProjRestoreGrad2::zero(num_atoms, m_gates),
            m2_pfin: ProjRestoreGrad2::zero(num_atoms, m_gates),
            m1_bn: [0.0; 3], m2_bn: [0.0; 3], adam_t: 0,
        }
    }

    pub fn reset_adam(&mut self) {
        let h_n = self.num_atoms;
        let m_n = self.m_gates;
        let n_s = self.self_layers.len();
        self.m1_s = (0..n_s).map(|_| SelfGradV10::zero(h_n, m_n)).collect();
        self.m2_s = (0..n_s).map(|_| SelfGradV10::zero(h_n, m_n)).collect();
        self.m1_vc = vec![[0.0; N_HEADS]; h_n]; self.m2_vc = vec![[0.0; N_HEADS]; h_n];
        self.m1_bc = [0.0; N_HEADS]; self.m2_bc = [0.0; N_HEADS];
        self.m1_ca = (0..h_n).map(|_| CrossAtomV10::zero()).collect();
        self.m2_ca = (0..h_n).map(|_| CrossAtomV10::zero()).collect();
        self.m1_ptok = ProjRestoreGrad2::zero(h_n, m_n);
        self.m2_ptok = ProjRestoreGrad2::zero(h_n, m_n);
        self.m1_pfin = ProjRestoreGrad2::zero(h_n, m_n);
        self.m2_pfin = ProjRestoreGrad2::zero(h_n, m_n);
        self.m1_bn = [0.0; 3]; self.m2_bn = [0.0; 3];
        self.adam_t = 0;
    }

    fn encode_sequence(
        &self,
        bb: &DilatedBreathingTree,
        toks: &[u32],
        gate_drop: f64,
        drop_seed: u64,
    ) -> SeqEncodeCacheV10 {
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
        SeqEncodeCacheV10 { u0, layers }
    }

    fn backward_sequence(
        &self,
        toks: &[u32],
        enc: &SeqEncodeCacheV10,
        g_out: &[Vec<[f64; 3]>],
        mg: &mut ModelV10Grad,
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

    fn forward_cross_pair(
        &self,
        ua: &[Vec<[f64; 3]>],
        ub: &[Vec<[f64; 3]>],
        gate_drop: f64,
        drop_seed: u64,
    ) -> CrossPairCacheV10 {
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

        CrossPairCacheV10 {
            qb, ka, ec_mat, row_den, col_den, a_tilde, b_tilde,
            df_raw, df_u0, ptok_mask, df_pr, df_u, dr_raw, dr_u0, dr_pr, dr_u,
            spot_den, slots, s_c1, c1_raw, c1_u, s_c2, c2_raw, c2_u, s_c3, c3_raw, d_pre, pfin_mask, pfin_cache, d_out,
        }
    }

    fn backward_cross_pair(
        &self,
        ua: &[Vec<[f64; 3]>],
        ub: &[Vec<[f64; 3]>],
        cc: &CrossPairCacheV10,
        g_dout: &[[f64; 3]],
        mg: &mut ModelV10Grad,
    ) -> (Vec<Vec<[f64; 3]>>, Vec<Vec<[f64; 3]>>) {
        let h_n = self.num_atoms;
        let na = ua.len().max(1);
        let nb = ub.len().max(1);
        let inv_na = 1.0 / (na as f64);
        let inv_nb = 1.0 / (nb as f64);

        let g_dpre = self.proj_final.backward_one(&cc.d_pre, &cc.pfin_cache, &cc.pfin_mask, g_dout, &mut mg.pfin);

        // C3 backward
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

        // C2 backward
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
    ) -> ([f64; 3], f64, ModelV10Grad, FxHashMap<usize, [f64; 3]>) {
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

        let mut mg = ModelV10Grad::zero(h_n, self.m_gates, self.self_layers.len());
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
    ) -> ([f64; 4], f64, Vec<Vec<[f64; 3]>>, [[f64; 3]; 4], ModelV10Grad, FxHashMap<usize, [f64; 3]>) {
        let h_n = self.num_atoms;
        let enc_p = self.encode_sequence(bb, pas_toks, gate_drop, drop_seed);
        let up = &enc_p.layers.last().unwrap().u_out;

        let mut enc_qos = Vec::with_capacity(4);
        let mut ccs = Vec::with_capacity(4);
        let mut d_all = Vec::with_capacity(4);
        let mut nli_probs_all = [[0.0; 3]; 4];
        let inv_hn = NLI_TEMP / (h_n as f64);

        for k in 0..4 {
            // Consistent variational gate dropout across all 4 options so relative comparison is clean!
            let eq = self.encode_sequence(bb, &qo_toks[k], gate_drop, drop_seed);
            let uq = &eq.layers.last().unwrap().u_out;
            let cc = self.forward_cross_pair(up, uq, gate_drop, drop_seed);
            let mut nl = self.b_nli;
            for h in 0..h_n {
                for cl in 0..3 { nl[cl] += dot3(self.atoms[h].v_nli[cl], cc.d_out[h]) * inv_hn; }
            }
            let ml = nl[0].max(nl[1]).max(nl[2]);
            let mut se = 0.0;
            for cl in 0..3 { nli_probs_all[k][cl] = (nl[cl] - ml).exp(); se += nli_probs_all[k][cl]; }
            for cl in 0..3 { nli_probs_all[k][cl] /= se; }

            d_all.push(cc.d_out.clone());
            ccs.push(cc);
            enc_qos.push(eq);
        }

        let mut mask = vec![1.0; h_n];
        if room_drop > 0.0 {
            let mut drng = FastRng::new(drop_seed.wrapping_add(7 * 1315423911));
            let ks = 1.0 / (1.0 - room_drop);
            for h in 0..h_n {
                mask[h] = if drng.next_f64() < room_drop { 0.0 } else { ks };
            }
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

        let mut mg = ModelV10Grad::zero(h_n, self.m_gates, self.self_layers.len());
        let mut wgs: FxHashMap<usize, [f64; 3]> = FxHashMap::default();
        if !compute_grad {
            return (logits, ce, d_all, nli_probs_all, mg, wgs);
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

        (logits, ce, d_all, nli_probs_all, mg, wgs)
    }

    fn apply_grad_step(
        &mut self,
        agg: &ModelV10Grad,
        active: usize,
        lr: f64,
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
                    inv_a, lr, wd, bc1, bc2,
                );
                for g in 0..N_HEADS {
                    adamw_scalar(
                        &mut self.self_layers[li].v_vote[h][g], agg.s[li].v_vote[h][g] * inv_a,
                        &mut self.m1_s[li].v_vote[h][g], &mut self.m2_s[li].v_vote[h][g],
                        lr, wd, bc1, bc2, true,
                    );
                }
            }
            for g in 0..N_HEADS {
                adamw_scalar(
                    &mut self.self_layers[li].b_vote[g], agg.s[li].b_vote[g] * inv_a,
                    &mut self.m1_s[li].b_vote[g], &mut self.m2_s[li].b_vote[g],
                    lr, wd, bc1, bc2, false,
                );
            }
            self.self_layers[li].proj_restore.apply_adamw(
                &agg.s[li].proj_restore, &mut self.m1_s[li].proj_restore, &mut self.m2_s[li].proj_restore,
                inv_a, lr, wd, bc1, bc2,
            );
        }
        for h in 0..h_n {
            self.atoms[h].apply_adamw(&agg.atoms[h], &mut self.m1_ca[h], &mut self.m2_ca[h], inv_a, lr, wd, bc1, bc2);
            for g in 0..N_HEADS {
                adamw_scalar(&mut self.v_cross[h][g], agg.v_cross[h][g] * inv_a, &mut self.m1_vc[h][g], &mut self.m2_vc[h][g], lr, wd, bc1, bc2, true);
            }
        }
        for g in 0..N_HEADS {
            adamw_scalar(&mut self.b_cross[g], agg.b_cross[g] * inv_a, &mut self.m1_bc[g], &mut self.m2_bc[g], lr, wd, bc1, bc2, false);
        }
        self.proj_cross_tok.apply_adamw(&agg.ptok, &mut self.m1_ptok, &mut self.m2_ptok, inv_a, lr, wd, bc1, bc2);
        self.proj_final.apply_adamw(&agg.pfin, &mut self.m1_pfin, &mut self.m2_pfin, inv_a, lr, wd, bc1, bc2);
        for cl in 0..3 {
            adamw_scalar(&mut self.b_nli[cl], agg.b_nli[cl] * inv_a, &mut self.m1_bn[cl], &mut self.m2_bn[cl], lr, wd, bc1, bc2, false);
        }
        if bb_lr > 0.0 {
            bb.apply_parallel_results(bb_res, bb_lr, emb_mult);
        }
    }

    pub fn train_nli_batch(
        &mut self,
        bb: &mut DilatedBreathingTree,
        batch: &[(Vec<u32>, Vec<u32>, usize)],
        lr: f64,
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
        let mut agg = ModelV10Grad::zero(h_n, m_n, n_s);
        let mut bb_res = Vec::with_capacity(if upd_w { res.len() } else { 0 });
        let mut active = 0usize;
        for (mv, mg, wgs) in res {
            if mv { active += 1; agg.add_assign(&mg); }
            if upd_w {
                bb_res.push((mv, (0..h_n).map(|_| DilatedAtomGrads::zero()).collect(), wgs));
            }
        }
        self.apply_grad_step(&agg, active, lr, wd, bb, bb_res, bb_lr, 1.8);
    }

    pub fn train_mc_batch(
        &mut self,
        bb: &mut DilatedBreathingTree,
        batch: &[&FullLogiqaItemV10],
        lr: f64,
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
                let (_, ce, _, _, mg, wgs) = self.forward_and_backward_mc(
                    bb, &item.pas_toks, &item.qo_toks, item.ans, room_drop, gate_drop, dseed, 0.06, true, upd_w,
                );
                if ce <= 0.18 { (false, mg, wgs) } else { (true, mg, wgs) }
            })
            .collect();
        let mut agg = ModelV10Grad::zero(h_n, m_n, n_s);
        let mut bb_res = Vec::with_capacity(if upd_w { res.len() } else { 0 });
        let mut active = 0usize;
        for (mv, mg, wgs) in res {
            if mv { active += 1; agg.add_assign(&mg); }
            if upd_w {
                bb_res.push((mv, (0..h_n).map(|_| DilatedAtomGrads::zero()).collect(), wgs));
            }
        }
        self.apply_grad_step(&agg, active, lr, wd, bb, bb_res, bb_lr, 0.5);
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
        items: &[FullLogiqaItemV10],
    ) -> (f64, usize, BTreeMap<&'static str, (usize, usize)>) {
        let hits: Vec<(bool, &'static str)> = items
            .par_iter()
            .map(|item| {
                let (logits, _, _, _, _, _) = self.forward_and_backward_mc(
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

    pub fn audit_proj_restore(&self, bb: &DilatedBreathingTree, pairs: &[(Vec<u32>, Vec<u32>, usize)]) {
        let sample = &pairs[..pairs.len().min(300)];
        let (mut sum_ds, mut sum_flips, mut cnt_ax, mut active_gates, mut cnt_gates) = (0.0, 0usize, 0usize, 0usize, 0usize);
        for (pa, hb, _) in sample {
            let ea = self.encode_sequence(bb, pa, 0.0, 0);
            let eb = self.encode_sequence(bb, hb, 0.0, 0);
            for li in 0..self.self_layers.len() {
                for pc in &eb.layers[li].pr_caches {
                    for c in 0..pc.ds.len() {
                        sum_ds += pc.ds[c].abs();
                        if pc.s_in[c] * (pc.s_in[c] + pc.ds[c]) < 0.0 { sum_flips += 1; }
                        cnt_ax += 1;
                    }
                    active_gates += pc.active_m.len();
                    cnt_gates += self.m_gates;
                }
            }
            let cc = self.forward_cross_pair(&ea.layers.last().unwrap().u_out, &eb.layers.last().unwrap().u_out, 0.0, 0);
            let pf = &cc.pfin_cache;
            for c in 0..pf.ds.len() {
                sum_ds += pf.ds[c].abs();
                if pf.s_in[c] * (pf.s_in[c] + pf.ds[c]) < 0.0 { sum_flips += 1; }
                cnt_ax += 1;
            }
            active_gates += pf.active_m.len();
            cnt_gates += self.m_gates;
        }
        println!(
            "  [Plan A v2 (2-Axis) Audit] mean|ds|={:.4} | Axis Polarity Flip Rate={:.2}% | Active ReLU^2 Gates={:.1}%",
            sum_ds / cnt_ax.max(1) as f64,
            100.0 * sum_flips as f64 / cnt_ax.max(1) as f64,
            100.0 * active_gates as f64 / cnt_gates.max(1) as f64,
        );
    }

    pub fn save_binary(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(p) = path.parent() { std::fs::create_dir_all(p)?; }
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"HCV101")?;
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
        if &magic != b"HCV101" { return Err("Invalid HCV101 checkpoint".into()); }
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
            sl.proj_restore = ProjRestoreLayer2Axis::read_binary(&mut r)?;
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
        m.proj_cross_tok = ProjRestoreLayer2Axis::read_binary(&mut r)?;
        m.proj_final = ProjRestoreLayer2Axis::read_binary(&mut r)?;
        Ok(m)
    }
}

// ============================================================================
// Part 3: Full-Length LogiQA 2.0 & Balanced Native-OCNLI Loaders
// ============================================================================

#[derive(Clone)]
pub struct FullLogiqaItemV10 {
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

fn load_full_logiqa(path: &str, bb: &mut DilatedBreathingTree, jieba: &Jieba) -> Vec<FullLogiqaItemV10> {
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
            vec![0]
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
            if qo.is_empty() { qo.push(0); }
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
        out.push(FullLogiqaItemV10 { pas_toks, qo_toks, ans, eval_qt });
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
// Part 4: Exact 2-Axis Restoration Geometry Check + 18-Point Gradient Check (WITH Dropout!)
// ============================================================================

fn verify_2axis_restoration_geometry() -> (f64, f64, f64) {
    let mut rng = FastRng::new(10101);
    let h_n = 16usize;
    let m_n = 24usize;
    let mut pr = ProjRestoreLayer2Axis::new(h_n, m_n, &mut rng);
    let u_in: Vec<[f64; 3]> = (0..h_n)
        .map(|_| unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]))
        .collect();

    // Test 1: Strict Orthonormality of (p0, p1)
    let mut max_ortho_err = 0.0f64;
    for h in 0..h_n {
        let [p0, p1] = pr.p_axis[h];
        max_ortho_err = max_ortho_err
            .max((norm3(p0) - 1.0).abs())
            .max((norm3(p1) - 1.0).abs())
            .max(dot3(p0, p1).abs());
    }

    // Test 2: Zero-edit lossless restoration (w_out = 0 => ds0 = ds1 = 0 => u_out === u_in!)
    for v in &mut pr.w_out { *v = 0.0; }
    let ones = vec![1.0; m_n];
    let c0 = pr.forward_one(&u_in, &ones);
    let mut max_id_err = 0.0f64;
    for h in 0..h_n {
        max_id_err = max_id_err.max(norm3(sub3(c0.u_out[h], u_in[h])));
    }

    // Test 3: Exact 2-axis 180-deg rotation / flip in (p0, p1) plane while preserving 3rd orthogonal residual!
    let mut max_rot_err = 0.0f64;
    for h in 0..h_n {
        let [p0, p1] = pr.p_axis[h];
        let s0 = dot3(p0, u_in[h]);
        let s1 = dot3(p1, u_in[h]);
        let u_perp = sub3(u_in[h], add3(scale3(p0, s0), scale3(p1, s1)));
        // Rotate (s0, s1) by arbitrary angle theta = 1.17 rad inside (p0, p1) plane!
        let (ct, st) = (1.17_f64.cos(), 1.17_f64.sin());
        let s0_new = ct * s0 - st * s1;
        let s1_new = st * s0 + ct * s1;
        let ds0 = s0_new - s0;
        let ds1 = s1_new - s1;
        let u_rot = unit3(add3(u_in[h], add3(scale3(p0, ds0), scale3(p1, ds1))));
        let perp_new = sub3(u_rot, add3(scale3(p0, dot3(p0, u_rot)), scale3(p1, dot3(p1, u_rot))));
        max_rot_err = max_rot_err
            .max((dot3(p0, u_rot) - s0_new).abs())
            .max((dot3(p1, u_rot) - s1_new).abs())
            .max(norm3(sub3(perp_new, u_perp)));
    }

    (max_ortho_err, max_id_err, max_rot_err)
}

fn verify_v10_gradients() -> f64 {
    let h_n = 16usize;
    let m_n = 24usize;
    let mut bb = DilatedBreathingTree::new(h_n, 0.0, 1001);
    let mut m = CrossSpaceModelV10::new(h_n, m_n, 1002);

    let (pa, hb, item) = {
        let mut mk = |ws: &[&str]| -> Vec<u32> { ws.iter().map(|w| bb.intern_word(w)).collect() };
        let pa = mk(&["张三", "没有", "去", "北京", "开会"]);
        let hb = mk(&["张三", "去", "北京", "了"]);
        let item = FullLogiqaItemV10 {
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
        (pa, hb, item)
    };

    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let s_dim = 2 * h_n;

    // 1. NLI WITH active Gated Dropout (0.20)
    let nli_seed = 77777u64;
    let nli_loss = |mdl: &CrossSpaceModelV10, b: &DilatedBreathingTree| -> f64 {
        mdl.forward_and_backward_nli(b, &pa, &hb, 2, 0.0, 0.20, nli_seed, false, false).1
    };
    let (_, _, mg_n, wg_n) = m.forward_and_backward_nli(&bb, &pa, &hb, 2, 0.0, 0.20, nli_seed, true, true);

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

    chk!("NLI: pfin.p_axis[3][0][1]", mg_n.pfin.p_axis[3][0][1], m.proj_final.p_axis[3][0][1], nli_loss(&m, &bb));
    chk!("NLI: pfin.p_axis[3][1][2]", mg_n.pfin.p_axis[3][1][2], m.proj_final.p_axis[3][1][2], nli_loss(&m, &bb));
    chk!("NLI: pfin.w_in[4,2*3+1]", mg_n.pfin.w_in[4 * s_dim + 7], m.proj_final.w_in[4 * s_dim + 7], nli_loss(&m, &bb));
    chk!("NLI: pfin.w_out[2*5+1,6]", mg_n.pfin.w_out[11 * m_n + 6], m.proj_final.w_out[11 * m_n + 6], nli_loss(&m, &bb));
    chk!("NLI: ptok.p_axis[6][1][0]", mg_n.ptok.p_axis[6][1][0], m.proj_cross_tok.p_axis[6][1][0], nli_loss(&m, &bb));
    chk!("NLI: ptok.w_in[8,5]", mg_n.ptok.w_in[8 * s_dim + 5], m.proj_cross_tok.w_in[8 * s_dim + 5], nli_loss(&m, &bb));
    chk!("NLI: ptok.w_out[9,4]", mg_n.ptok.w_out[9 * m_n + 4], m.proj_cross_tok.w_out[9 * m_n + 4], nli_loss(&m, &bb));
    chk!("NLI: s2.proj.p_axis[4][1][1]", mg_n.s[2].proj_restore.p_axis[4][1][1], m.self_layers[2].proj_restore.p_axis[4][1][1], nli_loss(&m, &bb));
    chk!("NLI: s1.proj.w_in[3,10]", mg_n.s[1].proj_restore.w_in[3 * s_dim + 10], m.self_layers[1].proj_restore.w_in[3 * s_dim + 10], nli_loss(&m, &bb));
    chk!("NLI: s0.proj.w_out[7,5]", mg_n.s[0].proj_restore.w_out[7 * m_n + 5], m.self_layers[0].proj_restore.w_out[7 * m_n + 5], nli_loss(&m, &bb));
    let widx = (pa[1] as usize) * h_n + 3;
    let wana = wg_n.get(&widx).copied().unwrap_or([0.0; 3])[2];
    chk!("NLI: word_atoms[没有,3][2]", wana, bb.word_atoms[widx][2], nli_loss(&m, &bb));

    // 2. 4-Option MC WITH BOTH Room Dropout (0.25) AND Gated Dropout (0.25)!
    let mc_seed = 88888u64;
    let mc_loss = |mdl: &CrossSpaceModelV10, b: &DilatedBreathingTree| -> f64 {
        mdl.forward_and_backward_mc(b, &item.pas_toks, &item.qo_toks, item.ans, 0.25, 0.25, mc_seed, 0.0, false, false).1
    };
    let (_, _, _, _, mg_m, wg_m) = m.forward_and_backward_mc(&bb, &item.pas_toks, &item.qo_toks, item.ans, 0.25, 0.25, mc_seed, 0.0, true, true);

    chk!("MC: pfin.p_axis[2][1][0]", mg_m.pfin.p_axis[2][1][0], m.proj_final.p_axis[2][1][0], mc_loss(&m, &bb));
    chk!("MC: pfin.w_out[5,3]", mg_m.pfin.w_out[5 * m_n + 3], m.proj_final.w_out[5 * m_n + 3], mc_loss(&m, &bb));
    chk!("MC: ptok.p_axis[2][0][1]", mg_m.ptok.p_axis[2][0][1], m.proj_cross_tok.p_axis[2][0][1], mc_loss(&m, &bb));
    chk!("MC: s2.proj.w_in[2,7]", mg_m.s[2].proj_restore.w_in[2 * s_dim + 7], m.self_layers[2].proj_restore.w_in[2 * s_dim + 7], mc_loss(&m, &bb));
    chk!("MC: w_mc_abs[3][1]", mg_m.atoms[3].w_mc_abs[1], m.atoms[3].w_mc_abs[1], mc_loss(&m, &bb));
    chk!("MC: v_cross[6][5]", mg_m.v_cross[6][5], m.v_cross[6][5], mc_loss(&m, &bb));
    let pidx = (item.pas_toks[1] as usize) * h_n + 4;
    let pana = wg_m.get(&pidx).copied().unwrap_or([0.0; 3])[0];
    chk!("MC: shared pas word[1,4][0]", pana, bb.word_atoms[pidx][0], mc_loss(&m, &bb));

    max_err
}

// ============================================================================
// Part 5: Full Phase 10 Runner (`hermitcrab_rs test-v10`)
// ============================================================================

pub fn run_v10_verification() -> Result<(), Box<dyn std::error::Error>> {
    let num_atoms = 64usize; // Controlled 192D (64x3D) -> 2 orthonormal axes/room = 128D independent space!
    let m_gates = M_GATES;
    let n_params = CrossSpaceModelV10::total_params(num_atoms, m_gates);
    println!("================================================================================");
    println!(" Phase 10: Plan A v2 — Dual-Orthogonal-Axis 3D->2D Projection + Gated Dropout + Exact 3D Restore");
    println!(" Controlled 192D (64x3D) | Independent Space: 128D (2-axis) -> {} ReLU^2 Gates -> Restore 3D", m_gates);
    println!(" Total Interaction Model: {} params ({:.1} KB) — 690x smaller than BERT-base!", n_params, (n_params * 8) as f64 / 1024.0);
    println!(" Anti-Memorization Stage 2: GateDrop=0.25 | RoomDrop=0.25 | Frozen Word Atoms (bb_lr=0.0)");
    println!("================================================================================");

    let (o_err, id_err, rot_err) = verify_2axis_restoration_geometry();
    println!(
        "[Step 1a] Exact 2-Axis Restoration Geometry: Orthonorm Err={:.2e} | Zero-Edit Id Err={:.2e} | 2D Plane-Rot Restore Err={:.2e} [{}]",
        o_err, id_err, rot_err,
        if o_err < 1e-14 && id_err < 1e-14 && rot_err < 1e-14 { "EXACT PASS" } else { "FAIL" }
    );
    if o_err >= 1e-12 || id_err >= 1e-12 || rot_err >= 1e-12 {
        return Err("2-Axis restoration geometry check failed".into());
    }

    println!("[Step 1b] Central Finite-Difference Gradient Check (18 checks WITH Active Gated Dropout!):");
    let max_err = verify_v10_gradients();
    println!(
        "  ==> Max Gradient Error = {:.2e} [{}]",
        max_err, if max_err < 1e-5 { "EXACT PASS" } else { "FAIL" }
    );
    if max_err >= 1e-4 {
        return Err(format!("Phase 10 gradient check failed: {}", max_err).into());
    }

    let t0 = Instant::now();
    let jieba = Jieba::new();
    let raw_triples = load_massive_triples(100000);
    let mut tok_triples: Vec<(Vec<String>, Vec<String>, Vec<String>)> = raw_triples
        .par_iter()
        .map(|(a, b, c)| (tokenize_ordered(&jieba, a), tokenize_ordered(&jieba, b), tokenize_ordered(&jieba, c)))
        .filter(|(a, b, c)| a.len() >= 2 && b.len() >= 2 && c.len() >= 2)
        .collect();
    let mut srng = FastRng::new(314159);
    for i in (1..tok_triples.len()).rev() {
        let j = (srng.next_u64() as usize) % (i + 1);
        tok_triples.swap(i, j);
    }
    let split = tok_triples.len().saturating_sub(2000);
    let (_, val_toks) = tok_triples.split_at(split);
    println!("\n[Step 2] Audit Ready in {:.2}s (threads={})", t0.elapsed().as_secs_f64(), rayon::current_num_threads());

    // ========================================================================
    // Stage 1: 192D Balanced Native-OCNLI (2x) + CMNLI Pretraining WITH Gated Dropout=0.12 (6 Epochs)
    // ========================================================================
    let v10_bb_ckpt = Path::new("outputs/v10_192d_bb.bin");
    let v10_m_ckpt = Path::new("outputs/v10_192d_model.bin");

    let (bb_nli, model_nli, nli_train_replay, nli_val) = if v10_bb_ckpt.exists() && v10_m_ckpt.exists() {
        let tl = Instant::now();
        let mut bb = DilatedBreathingTree::load_binary(v10_bb_ckpt)?;
        let model = CrossSpaceModelV10::load_binary(v10_m_ckpt)?;
        let nli_tr = load_balanced_nli("data/logic_open/cn_nli_train.jsonl", &mut bb, &jieba, false, 1);
        let nli_va = load_balanced_nli("data/logic_open/cn_nli_val.jsonl", &mut bb, &jieba, false, 1);
        println!(
            "[Step 3] Loaded cached Phase 10 192D Backbone ({} words) & CrossSpaceV10 in {:.2}s!",
            bb.id_to_word.len(), tl.elapsed().as_secs_f64()
        );
        (bb, model, nli_tr, nli_va)
    } else {
        println!("[Step 3] Loading 100%-pretrained 192D Backbone + Training 6 Epochs Balanced NLI (2-Axis + GateDrop=0.12)...");
        let mut bb = DilatedBreathingTree::load_binary(Path::new("outputs/breathing_192d_backbone.bin"))?;
        let mut nli_train = load_balanced_nli("data/logic_open/cn_nli_train.jsonl", &mut bb, &jieba, true, 2);
        let nli_val = load_balanced_nli("data/logic_open/cn_nli_val.jsonl", &mut bb, &jieba, false, 1);
        println!(
            "  192D Open Vocab: {} words | Balanced NLI train={} (2x native OCNLI + CMNLI) | Unseen OCNLI val={}",
            bb.id_to_word.len(), nli_train.len(), nli_val.len()
        );

        let mut model = CrossSpaceModelV10::new(num_atoms, m_gates, 20261010);
        let (v3_0, vb_0) = model.eval_nli(&bb, &nli_val);
        println!("  [Epoch 0 Init] Unseen OCNLI 3-Way={:.2}% | Ent-vs-Con={:.2}%", v3_0, vb_0);

        let mut rng = FastRng::new(101010);
        let t_nli = Instant::now();
        let mut best_ocnli = 0.0f64;
        let mut best_bb = bb.clone();
        let mut best_m = model.clone();
        let mut bstep = 1u64;

        for ep in 0..6 {
            for i in (1..nli_train.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                nli_train.swap(i, j);
            }
            let lr = match ep {
                0 | 1 => 0.0028,
                2 | 3 => 0.0014,
                _ => 0.00055,
            };
            let bb_lr = match ep {
                0 | 1 => 0.0060,
                2 | 3 => 0.0030,
                _ => 0.0012,
            };
            let mut idx = 0;
            let mut step_b = 0usize;
            while idx < nli_train.len() {
                let end = (idx + 64).min(nli_train.len());
                model.train_nli_batch(&mut bb, &nli_train[idx..end], lr, 3e-4, 0.12, bstep, bb_lr);
                bstep += 1;
                idx = end;
                step_b += 1;
                if step_b % 3800 == 0 || idx == nli_train.len() {
                    let (v3, vb) = model.eval_nli(&bb, &nli_val);
                    let (tr3, _) = model.eval_nli(&bb, &nli_train[..3000]);
                    println!(
                        "  [Plan A v2 192D NLI Ep {} | {:6} | {:6.1}s] Tr_NLI={:5.2}% | Unseen OCNLI 3-Way={:5.2}% | Ent-vs-Con={:5.2}%",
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
        best_bb.save_binary(v10_bb_ckpt)?;
        best_m.save_binary(v10_m_ckpt)?;
        println!("  Saved Phase 10 NLI checkpoints -> {} & {}", v10_bb_ckpt.display(), v10_m_ckpt.display());
        (best_bb, best_m, nli_train, nli_val)
    };

    let (v3_pre, vb_pre) = model_nli.eval_nli(&bb_nli, &nli_val);
    let va_ids_pre: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = val_toks
        .iter()
        .map(|(a, b, c)| (bb_nli.lookup_tokens(a), bb_nli.lookup_tokens(b), bb_nli.lookup_tokens(c)))
        .filter(|(a, b, c)| !a.is_empty() && !b.is_empty() && !c.is_empty())
        .collect();
    let (pre_4w, pre_ord, _) = eval_selfsup_val(&bb_nli, &va_ids_pre);
    println!(
        "\n  ==> PHASE 10 (2-AXIS PLAN A + GATE-DROP 192D, {:.1} KB) BEST UNSEEN OCNLI (2,950 pairs): 3-Way = {:.2}% | Ent-vs-Con = {:.2}%",
        (n_params * 8) as f64 / 1024.0, v3_pre, vb_pre
    );
    println!("      Progression: P5(44.54%) -> P6(50.27%) -> P7(54.24%) -> P8 384D(55.22%) -> P9 1-Axis(58.44%) -> P10 2-Axis({:.2}%)", v3_pre);
    println!("      Stage 1 Self-Sup Audit: Val_4Way={:.2}% | Causal Order={:.2}%", pre_4w, pre_ord);
    model_nli.audit_proj_restore(&bb_nli, &nli_val);

    // ========================================================================
    // Stage 2: ANTI-MEMORIZATION FULL-PASSAGE LogiQA 2.0 FINE-TUNING!
    //   Frozen Word Atoms (bb_lr = 0.0) + GateDrop = 0.25 + RoomDrop = 0.25 + Strong NLI Replay (1/10) + wd = 0.02
    // ========================================================================
    println!("\n================================================================================");
    println!(" [Stage 2] Anti-Memorization Full-Passage LogiQA 2.0 Fine-Tuning");
    println!("   Frozen Vocab (bb_lr=0.0) | GateDrop=0.25 | RoomDrop=0.25 | wd=0.02 | NLI Replay 1/10");
    println!("================================================================================");

    let mut bb = bb_nli.clone();
    let mut model = model_nli.clone();
    let tr_items = load_full_logiqa("data/logic_open/train_zh.txt", &mut bb, &jieba);
    let dev_items = load_full_logiqa("data/logic_open/dev_zh.txt", &mut bb, &jieba);
    let te_items = load_full_logiqa("data/logic_open/test_zh.txt", &mut bb, &jieba);
    println!("  Loaded Full-Length LogiQA 2.0: train={} | dev={} | blind test={}", tr_items.len(), dev_items.len(), te_items.len());

    // Align MC readout cleanly with pretrained NLI (Entail - Contradict) vector
    for h in 0..num_atoms {
        model.atoms[h].w_mc_abs = sub3(model.atoms[h].v_nli[1], model.atoms[h].v_nli[2]);
        model.atoms[h].w_mc_rel = scale3(sub3(model.atoms[h].v_nli[1], model.atoms[h].v_nli[2]), 0.5);
    }
    model.reset_adam();

    let (zs_dev, _, _) = model.eval_mc(&bb, &dev_items);
    let (zs_te, zs_ok, zs_bt) = model.eval_mc(&bb, &te_items);
    println!(
        "  [Zero-Shot Full-Passage Init] Dev={:.2}% | Unseen Test={}/{} = {:.2}% | {}",
        zs_dev, zs_ok, te_items.len(), zs_te, format_breakdown(&zs_bt)
    );

    let mut best_dev = 0.0f64;
    let mut best_te_snap = (0.0, 0usize, BTreeMap::new());
    let mut best_ft_m = model.clone();
    let mut order: Vec<usize> = (0..tr_items.len()).collect();
    let mut rng_mc = FastRng::new(102030);
    let t_mc = Instant::now();
    let mut bstep = 1u64;
    let rn_nli = nli_train_replay.len();

    for ep in 0..6 {
        for i in (1..order.len()).rev() {
            let j = (rng_mc.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = match ep {
            0 | 1 => 0.0008,
            2 | 3 => 0.00045,
            _ => 0.0002,
        };
        let mut idx = 0;
        let mut act_sum = 0usize;
        let mut step_c = 0usize;
        while idx < order.len() {
            let end = (idx + 32).min(order.len());
            let batch: Vec<&FullLogiqaItemV10> = order[idx..end].iter().map(|&k| &tr_items[k]).collect();
            // STRICTLY FROZEN word_atoms (bb_lr = 0.0) + 0.25 GateDrop + 0.25 RoomDrop + wd = 0.02!
            act_sum += model.train_mc_batch(&mut bb, &batch, lr, 0.02, 0.25, 0.25, bstep, 0.0);
            bstep += 1;
            step_c += 1;
            idx = end;

            // Strong NLI Replay (1 every 10 batches) so general logic NEVER degrades!
            if step_c % 10 == 0 && rn_nli > 64 {
                let mut r_nli = Vec::with_capacity(64);
                for _ in 0..64 {
                    let k = (rng_mc.next_u64() as usize) % rn_nli;
                    r_nli.push(nli_train_replay[k].clone());
                }
                model.train_nli_batch(&mut bb, &r_nli, lr * 0.6, 5e-4, 0.15, bstep, 0.0);
                bstep += 1;
            }
        }
        let (tr_a, _, _) = model.eval_mc(&bb, &tr_items[..2000]);
        let (dev_a, _, _) = model.eval_mc(&bb, &dev_items);
        let (nli_ret, _) = model.eval_nli(&bb, &nli_val[..1000.min(nli_val.len())]);
        println!(
            "  [Anti-Mem Plan A v2 Ep {} | {:5.1}s] Train={:5.2}% | Dev={:5.2}% | Gap={:5.2}% | Active={:5.1}% | OCNLI_Ret={:5.2}%",
            ep + 1, t_mc.elapsed().as_secs_f64(), tr_a, dev_a, tr_a - dev_a, 100.0 * act_sum as f64 / tr_items.len() as f64, nli_ret
        );
        if dev_a > best_dev {
            best_dev = dev_a;
            best_te_snap = model.eval_mc(&bb, &te_items);
            best_ft_m = model.clone();
        }
    }

    let _ = best_ft_m.save_binary(Path::new("outputs/v10_192d_ft_model.bin"));
    let (ret_nli3, ret_nlib) = best_ft_m.eval_nli(&bb, &nli_val);
    let va_ids_ft: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = val_toks
        .iter()
        .map(|(a, b, c)| (bb.lookup_tokens(a), bb.lookup_tokens(b), bb.lookup_tokens(c)))
        .filter(|(a, b, c)| !a.is_empty() && !b.is_empty() && !c.is_empty())
        .collect();
    let (ret_4w, ret_ord, _) = eval_selfsup_val(&bb, &va_ids_ft);
    println!(
        "\n  ==> PHASE 10 (ANTI-MEMORIZATION 2-AXIS PLAN A) BLIND UNSEEN LogiQA 2.0 Test: {}/{} = {:.2}% (Dev={:.2}%)",
        best_te_snap.1, te_items.len(), best_te_snap.0, best_dev
    );
    println!("      Breakdown: {}", format_breakdown(&best_te_snap.2));
    println!(
        "      Retention Audit: Unseen OCNLI 3-Way={:.2}% (was {:.2}%) | Ent-vs-Con={:.2}% (was {:.2}%) | Val_4Way={:.2}% (was {:.2}%) | Order={:.2}% (was {:.2}%)",
        ret_nli3, v3_pre, ret_nlib, vb_pre, ret_4w, pre_4w, ret_ord, pre_ord
    );

    // Passage-Ablation Check (masking passage at test time!)
    {
        let mut te_m = te_items.clone();
        for x in &mut te_m { x.pas_toks = vec![0]; }
        let (ctl_te, ctl_ok, ctl_bt) = best_ft_m.eval_mc(&bb, &te_m);
        println!(
            "  [Passage-Ablation Check (Masking Passage at Test Time!)] {}/{} = {:.2}% (vs {:.2}% WITH Passage = {:+.2} pts true Passage Gain!) | {}",
            ctl_ok, te_m.len(), ctl_te, best_te_snap.0, best_te_snap.0 - ctl_te, format_breakdown(&ctl_bt)
        );
    }

    // ========================================================================
    // Stage 3: Clean Dynamic Vertical Floors on FROZEN Stage-1 Plan A v2 Foundation!
    // ========================================================================
    let tr_q = load_logiqa_cross("data/logic_open/train_zh.txt", &mut bb, &jieba, true);
    let dev_q = load_logiqa_cross("data/logic_open/dev_zh.txt", &mut bb, &jieba, true);
    let te_q = load_logiqa_cross("data/logic_open/test_zh.txt", &mut bb, &jieba, true);

    let build_v10_gs = |q: &CrossQuestion, item: &FullLogiqaItemV10, bb_ref: &DilatedBreathingTree, m_ref: &CrossSpaceModelV10| -> GroundState {
        let mut gs = DynamicFloorTower::build_ground_state(bb_ref, q);
        let (_, _, d_all, probs, _, _) = m_ref.forward_and_backward_mc(
            bb_ref, &item.pas_toks, &item.qo_toks, item.ans, 0.0, 0.0, 0, 0.0, false, false,
        );
        let h_n = bb_ref.num_atoms;
        let m_old = gs.m_clauses;
        let s_new = m_old + 3;
        let mut x_new = vec![vec![vec![[0.0; 3]; h_n]; s_new]; 4];
        for k in 0..4 {
            let pol = probs[k][1] - probs[k][2];
            let con = probs[k][2];
            for h in 0..h_n {
                for mi in 0..m_old { x_new[k][mi][h] = gs.x0[k][mi][h]; }
                x_new[k][m_old][h] = d_all[k][h];
                x_new[k][m_old + 1][h] = gs.x0[k][m_old][h];
                x_new[k][m_old + 2][h] = gs.x0[k][m_old + 1][h];
                gs.b0[k][h] = d_all[k][h];
                gs.tok_o2p[k][h] = 0.5 * gs.tok_o2p[k][h] + 0.5 * pol;
                gs.tok_gap[k][h] = 0.5 * gs.tok_gap[k][h] + 0.5 * con;
            }
        }
        gs.m_clauses = m_old + 1;
        gs.x0 = x_new;
        gs
    };

    let t_fl = Instant::now();
    let tr_gs: Vec<GroundState> = tr_q.par_iter().zip(tr_items.par_iter()).map(|(q, it)| build_v10_gs(q, it, &bb, &model_nli)).collect();
    let dev_gs: Vec<GroundState> = dev_q.par_iter().zip(dev_items.par_iter()).map(|(q, it)| build_v10_gs(q, it, &bb, &model_nli)).collect();
    let te_gs: Vec<GroundState> = te_q.par_iter().zip(te_items.par_iter()).map(|(q, it)| build_v10_gs(q, it, &bb, &model_nli)).collect();
    let dev_ev: Vec<(&GroundState, usize, &'static str)> = dev_gs.iter().zip(dev_q.iter()).map(|(g, q)| (g, q.ans, q.eval_qt)).collect();
    let te_ev: Vec<(&GroundState, usize, &'static str)> = te_gs.iter().zip(te_q.iter()).map(|(g, q)| (g, q.ans, q.eval_qt)).collect();
    println!(
        "\n[Stage 3] Dynamic Vertical Floors on FROZEN Stage-1 2-Axis Plan A Foundation (built in {:.1}s | {:.1} KB/floor)",
        t_fl.elapsed().as_secs_f64(), ((num_atoms * FloorAtom::NUM_PARAMS + 1) * 8) as f64 / 1024.0
    );

    let mut tower = DynamicFloorTower::new(num_atoms, 0.15, 20261099);
    let mut frozen_cks: Vec<f64> = Vec::new();
    let mut best_t_dev = 0.0f64;
    let mut rng_f = FastRng::new(77777);
    let mut bs_f = 1u64;
    let all_i: Vec<usize> = (0..tr_gs.len()).collect();
    for fl in 1..=4usize {
        if fl > 1 {
            frozen_cks = tower.floors.iter().map(|f| f.checksum()).collect();
            tower.grow_new_floor();
        }
        let mut fb_dev = tower.eval_adaptive(&dev_ev, 2.0).0;
        let mut fb_snap = tower.clone();
        for ep in 0..8 {
            let mut ord = all_i.clone();
            for i in (1..ord.len()).rev() {
                let j = (rng_f.next_u64() as usize) % (i + 1);
                ord.swap(i, j);
            }
            let lr = if ep < 4 { 0.0028 } else { 0.0010 };
            let mut idx = 0;
            while idx < ord.len() {
                let end = (idx + 32).min(ord.len());
                let batch: Vec<(&GroundState, usize)> = ord[idx..end].iter().map(|&k| (&tr_gs[k], tr_q[k].ans)).collect();
                tower.train_top_floor_batch(&batch, lr, 0.018, 0.25, 0.04, bs_f);
                bs_f += 1;
                idx = end;
            }
            let (da, _, _, _, _, _) = tower.eval_adaptive(&dev_ev, 2.0);
            if da > fb_dev { fb_dev = da; fb_snap = tower.clone(); }
        }
        tower = fb_snap;
        let mut md = 0.0f64;
        for (fi, &ck) in frozen_cks.iter().enumerate() {
            md = md.max((tower.floors[fi].checksum() - ck).abs());
        }
        let (ta, tok, tbt, _, _, _) = tower.eval_adaptive(&te_ev, 2.0);
        println!(
            "  ==> [Frozen 2-Axis Plan A + Floor {}] Dev={:.2}% | Blind Test={}/{} = {:.2}% | Frozen Drift={:.10} | {}",
            fl, fb_dev, tok, te_q.len(), ta, md, format_breakdown(&tbt)
        );
        if fb_dev > best_t_dev + 0.25 || fl == 1 {
            best_t_dev = fb_dev;
        } else {
            break;
        }
    }

    eval_probes(&bb, &jieba, "Phase 10 Final 2-Axis Plan A Backbone");
    Ok(())
}

/// Fast Stage-3-only continuation from cached FROZEN Phase 10 Stage-1 2-Axis Plan A foundation:
/// Lets Dynamic Vertical Floors grow organically up to 12 floors with strict `+0.25%` Dev auto-stop,
/// `0.0000000000` frozen drift verification, and Adaptive Moving-Frame Bézier Early-Exit Audit!
pub fn run_v10_floors_only() -> Result<(), Box<dyn std::error::Error>> {
    let v10_bb_ckpt = Path::new("outputs/v10_192d_bb.bin");
    let v10_m_ckpt = Path::new("outputs/v10_192d_model.bin");
    let tl = Instant::now();
    let mut bb = DilatedBreathingTree::load_binary(v10_bb_ckpt)?;
    let model_nli = CrossSpaceModelV10::load_binary(v10_m_ckpt)?;
    let num_atoms = bb.num_atoms;
    let jieba = Jieba::new();
    println!("================================================================================");
    println!(" Phase 10 Stage 3 Extended: Uncapped Dynamic Vertical Floor Growth (Floor 1..=12)");
    println!(
        " Loaded FROZEN 2-Axis Plan A Foundation ({} words, 192D) in {:.2}s | {:.1} KB/floor",
        bb.id_to_word.len(),
        tl.elapsed().as_secs_f64(),
        ((num_atoms * FloorAtom::NUM_PARAMS + 1) * 8) as f64 / 1024.0
    );
    println!("================================================================================");

    let tr_items = load_full_logiqa("data/logic_open/train_zh.txt", &mut bb, &jieba);
    let dev_items = load_full_logiqa("data/logic_open/dev_zh.txt", &mut bb, &jieba);
    let te_items = load_full_logiqa("data/logic_open/test_zh.txt", &mut bb, &jieba);
    let tr_q = load_logiqa_cross("data/logic_open/train_zh.txt", &mut bb, &jieba, true);
    let dev_q = load_logiqa_cross("data/logic_open/dev_zh.txt", &mut bb, &jieba, true);
    let te_q = load_logiqa_cross("data/logic_open/test_zh.txt", &mut bb, &jieba, true);

    let build_v10_gs = |q: &CrossQuestion, item: &FullLogiqaItemV10, bb_ref: &DilatedBreathingTree, m_ref: &CrossSpaceModelV10| -> GroundState {
        let mut gs = DynamicFloorTower::build_ground_state(bb_ref, q);
        let (_, _, d_all, probs, _, _) = m_ref.forward_and_backward_mc(
            bb_ref, &item.pas_toks, &item.qo_toks, item.ans, 0.0, 0.0, 0, 0.0, false, false,
        );
        let h_n = bb_ref.num_atoms;
        let m_old = gs.m_clauses;
        let s_new = m_old + 3;
        let mut x_new = vec![vec![vec![[0.0; 3]; h_n]; s_new]; 4];
        for k in 0..4 {
            let pol = probs[k][1] - probs[k][2];
            let con = probs[k][2];
            for h in 0..h_n {
                for mi in 0..m_old { x_new[k][mi][h] = gs.x0[k][mi][h]; }
                x_new[k][m_old][h] = d_all[k][h];
                x_new[k][m_old + 1][h] = gs.x0[k][m_old][h];
                x_new[k][m_old + 2][h] = gs.x0[k][m_old + 1][h];
                gs.b0[k][h] = d_all[k][h];
                gs.tok_o2p[k][h] = 0.5 * gs.tok_o2p[k][h] + 0.5 * pol;
                gs.tok_gap[k][h] = 0.5 * gs.tok_gap[k][h] + 0.5 * con;
            }
        }
        gs.m_clauses = m_old + 1;
        gs.x0 = x_new;
        gs
    };

    let t_fl = Instant::now();
    let tr_gs: Vec<GroundState> = tr_q.par_iter().zip(tr_items.par_iter()).map(|(q, it)| build_v10_gs(q, it, &bb, &model_nli)).collect();
    let dev_gs: Vec<GroundState> = dev_q.par_iter().zip(dev_items.par_iter()).map(|(q, it)| build_v10_gs(q, it, &bb, &model_nli)).collect();
    let te_gs: Vec<GroundState> = te_q.par_iter().zip(te_items.par_iter()).map(|(q, it)| build_v10_gs(q, it, &bb, &model_nli)).collect();
    let tr_ev: Vec<(&GroundState, usize, &'static str)> = tr_gs[..2000].iter().zip(tr_q[..2000].iter()).map(|(g, q)| (g, q.ans, q.eval_qt)).collect();
    let dev_ev: Vec<(&GroundState, usize, &'static str)> = dev_gs.iter().zip(dev_q.iter()).map(|(g, q)| (g, q.ans, q.eval_qt)).collect();
    let te_ev: Vec<(&GroundState, usize, &'static str)> = te_gs.iter().zip(te_q.iter()).map(|(g, q)| (g, q.ans, q.eval_qt)).collect();
    println!("  Ground states built in {:.1}s (train={}, dev={}, blind test={})\n", t_fl.elapsed().as_secs_f64(), tr_q.len(), dev_q.len(), te_q.len());

    let mut tower = DynamicFloorTower::new(num_atoms, 0.15, 20261099);
    let mut frozen_cks: Vec<f64> = Vec::new();
    let mut best_t_dev = 0.0f64;
    let mut best_tower = tower.clone();
    let mut no_imp_streak = 0usize;
    let mut rng_f = FastRng::new(77777);
    let mut bs_f = 1u64;
    let all_i: Vec<usize> = (0..tr_gs.len()).collect();
    let t_run = Instant::now();

    for fl in 1..=12usize {
        if fl > 1 {
            frozen_cks = tower.floors.iter().map(|f| f.checksum()).collect();
            tower.grow_new_floor();
        }
        let mut fb_dev = tower.eval_adaptive(&dev_ev, 2.0).0;
        let mut fb_snap = tower.clone();
        for ep in 0..8 {
            let mut ord = all_i.clone();
            for i in (1..ord.len()).rev() {
                let j = (rng_f.next_u64() as usize) % (i + 1);
                ord.swap(i, j);
            }
            let lr = if ep < 4 { 0.0028 } else { 0.0010 };
            let mut idx = 0;
            while idx < ord.len() {
                let end = (idx + 32).min(ord.len());
                let batch: Vec<(&GroundState, usize)> = ord[idx..end].iter().map(|&k| (&tr_gs[k], tr_q[k].ans)).collect();
                tower.train_top_floor_batch(&batch, lr, 0.018, 0.25, 0.04, bs_f);
                bs_f += 1;
                idx = end;
            }
            let (da, _, _, _, _, _) = tower.eval_adaptive(&dev_ev, 2.0);
            if da > fb_dev { fb_dev = da; fb_snap = tower.clone(); }
        }
        tower = fb_snap;
        let mut md = 0.0f64;
        for (fi, &ck) in frozen_cks.iter().enumerate() {
            md = md.max((tower.floors[fi].checksum() - ck).abs());
        }
        let (tra, _, _, _, _, _) = tower.eval_adaptive(&tr_ev, 2.0);
        let (ta, tok, tbt, _, _, _) = tower.eval_adaptive(&te_ev, 2.0);
        println!(
            "  ==> [Floor {:2} | {:5.1}s] Train={:5.2}% | Dev={:5.2}% | Blind Test={}/{} = {:5.2}% | Gap(Dev-Te)={:+.2}% | Drift={:.10}",
            fl, t_run.elapsed().as_secs_f64(), tra, fb_dev, tok, te_q.len(), ta, fb_dev - ta, md
        );
        println!("      Breakdown: {}", format_breakdown(&tbt));

        if fb_dev > best_t_dev + 0.25 || fl == 1 {
            best_t_dev = fb_dev;
            best_tower = tower.clone();
            no_imp_streak = 0;
        } else {
            if fb_dev > best_t_dev {
                best_t_dev = fb_dev;
                best_tower = tower.clone();
            }
            no_imp_streak += 1;
            if no_imp_streak >= 2 {
                println!(
                    "\n  >>> [AUTO-STOP GROWTH] {} consecutive floors lacked >= +0.25% real Dev gain (Best Dev={:.2}%). Natural Tower Height = {} Floors! <<<",
                    no_imp_streak, best_t_dev, best_tower.floors.len()
                );
                break;
            }
        }
    }

    println!("\n================================================================================");
    println!(" Adaptive Moving-Frame Bézier Early-Exit Audit (Best Tower = {} Floors, 1,594 Blind Qs)", best_tower.floors.len());
    println!("================================================================================");
    for tau in [0.10, 0.16, 0.24, 0.35, 2.00] {
        let (acc, ok, bt, ecnt, eok, avg_d) = best_tower.eval_adaptive(&te_ev, tau);
        let dist: Vec<String> = ecnt
            .iter()
            .zip(eok.iter())
            .enumerate()
            .map(|(fi, (&cnt, &cok))| {
                let pct = 100.0 * cnt as f64 / te_q.len().max(1) as f64;
                let a = if cnt > 0 { 100.0 * cok as f64 / cnt as f64 } else { 0.0 };
                format!("F{}:{:.1}%(acc={:.1}%)", fi + 1, pct, a)
            })
            .collect();
        let mode_lbl = if tau > 1.0 { "Full Tower  ".to_string() } else { format!("EarlyExit<{:.2}", tau) };
        println!(
            "  [{}] Test={:5.2}% ({:3}/{}) | AvgDepth={:.2} | {}",
            mode_lbl, acc, ok, te_q.len(), avg_d, dist.join(" | ")
        );
        if tau > 1.0 {
            println!("      Final Best-Tower Breakdown: {}", format_breakdown(&bt));
        }
    }

    Ok(())
}
