//! Isolated, test-only prototype for HermitCrab's "FFN-first, QK-second" whole-sentence
//! 3D resonance ("互相吹捧") + 2-round transistor echo (trained end-to-end) + O(n)
//! leave-one-out ablation ("去成分找不同") + Wave-1 familiarity exemption + dynamic
//! conflict-driven room growth from `K = 0` (B70).
//!
//! Strict boundaries (`AGENTS.md §0–§2`):
//! - Compiled ONLY under `#[cfg(test)]`; zero changes to formal release paths, weights, or memory.
//! - Zero writes to repository files; any corpus loading is strictly read-only.
//! - Zero hardcoded stopwords, synonym tables, entity aliases, or keyword rules.
//! - Pure 3D vectors inside each independent room `r`, strictly inside the unit ball (`||v|| <= 1`).
//! - Zero Softmax, zero averaging (`/ n`, `/ K`), zero cross-room raw vector addition.
//! - Forward pass is strictly `O(n)` per room via prefix/suffix sums (no `C(n, 2)` pair objects).

use super::chunks::QkRoom3x6;
use super::Vector;
use crate::math3d::{cross3, dot3, norm3, unit3, FastRng};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

mod assembly_gates;

#[inline]
fn relu2(x: f64) -> f64 {
    if x > 0.0 {
        x * x
    } else {
        0.0
    }
}

#[inline]
fn project_unit_ball(v: Vector) -> Vector {
    let n = norm3(v);
    if n > 1.0 {
        let s = 1.0 / n;
        [v[0] * s, v[1] * s, v[2] * s]
    } else {
        v
    }
}

#[inline]
fn clip_norm(v: Vector, max_n: f64) -> Vector {
    let n = norm3(v);
    if n > max_n {
        let s = max_n / n;
        [v[0] * s, v[1] * s, v[2] * s]
    } else {
        v
    }
}

#[inline]
fn shrink_l1(v: Vector, step: f64) -> Vector {
    let n = norm3(v);
    if n <= step || n <= 1e-12 {
        [0.0; 3]
    } else {
        let s = (n - step) / n;
        [v[0] * s, v[1] * s, v[2] * s]
    }
}

#[inline]
fn cos3(a: Vector, b: Vector) -> f64 {
    let na = norm3(a);
    let nb = norm3(b);
    if na < 1e-9 || nb < 1e-9 {
        0.0
    } else {
        dot3(a, b) / (na * nb)
    }
}

/// Differentiable physical transistor gate: strictly `0.0` at `s <= gate_theta`,
/// linearly ramping to saturation `1.0` at `s >= gate_theta + gate_tau`.
/// Zero Softmax, zero averaging, bounded in `[0, 1]` so no token can exceed unit-ball norm.
#[inline]
fn transistor_gate(s: f64, gate_theta: f64, gate_tau: f64) -> (f64, f64) {
    let z = s - gate_theta;
    if z <= 0.0 {
        (0.0, 0.0)
    } else if z >= gate_tau {
        (1.0, 0.0)
    } else {
        (z / gate_tau, 1.0 / gate_tau)
    }
}

/// Dynamic open vocabulary (grows on demand, never emits `<UNK>`).
#[derive(Clone, Default)]
struct OpenVocab {
    w2i: BTreeMap<String, usize>,
    i2w: Vec<String>,
}

impl OpenVocab {
    fn intern(&mut self, w: &str) -> usize {
        if let Some(&id) = self.w2i.get(w) {
            id
        } else {
            let id = self.i2w.len();
            self.w2i.insert(w.to_owned(), id);
            self.i2w.push(w.to_owned());
            id
        }
    }

    fn get(&self, w: &str) -> Option<usize> {
        self.w2i.get(w).copied()
    }

    fn len(&self) -> usize {
        self.i2w.len()
    }

    fn encode_add(&mut self, toks: &[&str]) -> Vec<usize> {
        toks.iter().map(|t| self.intern(t)).collect()
    }

    fn encode_existing(&self, toks: &[&str]) -> Vec<usize> {
        toks.iter().filter_map(|t| self.get(t)).collect()
    }
}

#[derive(Clone, Copy)]
struct ResonanceConfig {
    theta: f64,
    gate_theta: f64,
    gate_tau: f64,
    pos_margin: f64,
    neg_margin: f64,
    train_echo2: bool,
    z_anti: f64,
    use_r0_sponge: bool,
    unordered: bool,
    hard_mute_fillers: bool,
    use_swap_neg: bool,
    /// Skip `admitted_pool` negative draw when replacing `ids[j]` with `wn` forms a sentence in `sent_set`.
    skip_true_neg: bool,
    /// Pin full shared non-collinear interface `B_i` (`>= 2` tokens, `angle > 5°`) when auto-growing rooms.
    pin_interface: bool,
    lr: f64,
    n_neg: usize,
    neg_weight: f64,
    swap_weight: f64,
    l1: f64,
    echo1_loss_w: f64,
    echo2_loss_w: f64,
    max_rooms: usize,
    min_shared_content: usize,
    forget_tol: f64,
    steps_per_sent: usize,
    settle_epochs: usize,
}

impl Default for ResonanceConfig {
    fn default() -> Self {
        // `gate_theta + gate_tau = 0.95 <= 1.0` allows even a tightly aligned 2-word core
        // (`dot >= 0.95`) to saturate the transistor and survive round 2 without damping.
        Self {
            theta: 0.70,
            gate_theta: 0.70,
            gate_tau: 0.25,
            pos_margin: 0.75,
            neg_margin: 0.25,
            train_echo2: true,
            z_anti: 0.20,
            use_r0_sponge: true,
            unordered: false,
            hard_mute_fillers: false,
            use_swap_neg: false,
            skip_true_neg: false,
            pin_interface: false,
            lr: 0.08,
            n_neg: 6,
            neg_weight: 0.70,
            swap_weight: 0.55,
            l1: 0.015,
            echo1_loss_w: 0.60,
            echo2_loss_w: 1.00,
            max_rooms: 24,
            min_shared_content: 1,
            forget_tol: 0.40,
            steps_per_sent: 35,
            settle_epochs: 140,
        }
    }
}

impl ResonanceConfig {
    #[inline]
    fn target_pos(&self) -> f64 {
        self.theta + self.pos_margin
    }
    #[inline]
    fn target_neg(&self) -> f64 {
        self.theta - self.neg_margin
    }
}

/// One independent 3D local relation room.
/// Un-admitted tokens are exact `[0.0; 3]` (physically absent / silent).
#[derive(Clone)]
struct ResonanceRoom3D {
    q: Vec<Vector>,
    k: Vec<Vector>,
    content_vocab: BTreeSet<usize>,
    promoted: BTreeSet<usize>,
    pinned: BTreeMap<usize, (Vector, Vector)>,
    sents: Vec<usize>,
    frozen: bool,
}

impl ResonanceRoom3D {
    fn new(vocab_len: usize) -> Self {
        Self {
            q: vec![[0.0; 3]; vocab_len],
            k: vec![[0.0; 3]; vocab_len],
            content_vocab: BTreeSet::new(),
            promoted: BTreeSet::new(),
            pinned: BTreeMap::new(),
            sents: Vec::new(),
            frozen: false,
        }
    }

    fn restore_pinned(&mut self) {
        for (&w, &(qv, kv)) in &self.pinned {
            if w < self.q.len() {
                self.q[w] = qv;
                self.k[w] = kv;
            }
        }
    }

    fn ensure_vocab(&mut self, vocab_len: usize) {
        if self.q.len() < vocab_len {
            self.q.resize(vocab_len, [0.0; 3]);
            self.k.resize(vocab_len, [0.0; 3]);
        }
    }

    fn admit(&mut self, ids: &[usize], speaker_mask: &[f64], rng: &mut FastRng, unordered: bool) {
        for &w in ids {
            if speaker_mask.get(w).copied().unwrap_or(1.0) == 0.0 {
                continue;
            }
            if w >= self.q.len() {
                self.ensure_vocab(w + 1);
            }
            if norm3(self.q[w]) < 1e-12 && norm3(self.k[w]) < 1e-12 {
                let qv = project_unit_ball([
                    rng.next_normal() * 0.25,
                    rng.next_normal() * 0.25,
                    rng.next_normal() * 0.25,
                ]);
                self.q[w] = qv;
                self.k[w] = if unordered {
                    qv
                } else {
                    project_unit_ball([
                        rng.next_normal() * 0.25,
                        rng.next_normal() * 0.25,
                        rng.next_normal() * 0.25,
                    ])
                };
            }
        }
    }

    #[inline]
    fn qv(&self, w: usize) -> Vector {
        self.q.get(w).copied().unwrap_or([0.0; 3])
    }

    #[inline]
    fn kv(&self, w: usize, unordered: bool) -> Vector {
        if unordered {
            self.qv(w)
        } else {
            self.k.get(w).copied().unwrap_or([0.0; 3])
        }
    }

    /// Exact bitwise snapshot for strict 0-bit forgetting verification.
    fn bits_snapshot(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity((self.q.len() + self.k.len()) * 3);
        for v in self.q.iter().chain(self.k.iter()) {
            out.push(v[0].to_bits());
            out.push(v[1].to_bits());
            out.push(v[2].to_bits());
        }
        out
    }

    /// Strictly `O(n)` single-pass prefix/suffix resonance inside this room's 3D frame.
    fn pass_scores(
        &self,
        ids: &[usize],
        weights: &[f64],
        unordered: bool,
    ) -> (Vec<f64>, Vec<Vector>, Vec<Vector>) {
        let n = ids.len();
        let mut prefix = vec![[0.0; 3]; n];
        let mut suffix = vec![[0.0; 3]; n];
        let mut acc = [0.0; 3];
        for i in 0..n {
            prefix[i] = acc;
            let wi = weights[i];
            if wi != 0.0 {
                let q = self.qv(ids[i]);
                acc[0] += wi * q[0];
                acc[1] += wi * q[1];
                acc[2] += wi * q[2];
            }
        }
        acc = [0.0; 3];
        for i in (0..n).rev() {
            suffix[i] = acc;
            let wi = weights[i];
            if wi != 0.0 {
                let k = self.kv(ids[i], unordered);
                acc[0] += wi * k[0];
                acc[1] += wi * k[1];
                acc[2] += wi * k[2];
            }
        }
        let mut s = vec![0.0; n];
        for j in 0..n {
            s[j] = dot3(self.kv(ids[j], unordered), prefix[j]) + dot3(self.qv(ids[j]), suffix[j]);
        }
        (s, prefix, suffix)
    }

    /// Forward pass returning round-1 and round-2 states & transistor gates (all `O(n)`).
    fn forward_two_round(
        &self,
        ids: &[usize],
        base_mask: &[f64],
        cfg: &ResonanceConfig,
        hard_gate: bool,
    ) -> TwoRoundCache {
        let n = ids.len();
        let (s1, p1, f1) = self.pass_scores(ids, base_mask, cfg.unordered);
        let mut g = vec![0.0; n];
        let mut dg = vec![0.0; n];
        let mut a2 = vec![0.0; n];
        let mut h1 = vec![0.0; n];
        for j in 0..n {
            h1[j] = relu2(s1[j] - cfg.theta) * base_mask[j];
            if hard_gate {
                g[j] = if s1[j] > cfg.gate_theta { 1.0 } else { 0.0 };
                dg[j] = 0.0;
            } else {
                let (gv, dv) = transistor_gate(s1[j], cfg.gate_theta, cfg.gate_tau);
                g[j] = gv;
                dg[j] = dv;
            }
            a2[j] = base_mask[j] * g[j];
        }
        let (s2, p2, f2) = self.pass_scores(ids, &a2, cfg.unordered);
        let mut h2 = vec![0.0; n];
        for j in 0..n {
            h2[j] = relu2(s2[j] - cfg.theta) * base_mask[j];
        }
        TwoRoundCache {
            s1,
            p1,
            f1,
            h1,
            g,
            dg,
            a2,
            s2,
            p2,
            f2,
            h2,
        }
    }

    /// Exact `O(n)` chain-rule adjoint from `(ds1_ext, ds2_ext)` back into sparse `(gq, gk)`.
    #[allow(clippy::too_many_arguments)]
    fn backward_two_round(
        &self,
        ids: &[usize],
        base_mask: &[f64],
        cache: &TwoRoundCache,
        ds1_ext: &[f64],
        ds2_ext: &[f64],
        unordered: bool,
        gq: &mut BTreeMap<usize, Vector>,
        gk: &mut BTreeMap<usize, Vector>,
    ) {
        let n = ids.len();
        let mut ds1 = ds1_ext.to_vec();

        // Round 2 -> Round 1 gate -> Round 1 scores
        let mut adj_q2 = vec![[0.0; 3]; n];
        let mut adj_k2 = vec![[0.0; 3]; n];
        let mut acc = [0.0; 3];
        for i in (0..n).rev() {
            adj_q2[i] = acc;
            let c = ds2_ext[i];
            if c != 0.0 {
                let k = self.kv(ids[i], unordered);
                acc[0] += c * k[0];
                acc[1] += c * k[1];
                acc[2] += c * k[2];
            }
        }
        acc = [0.0; 3];
        for i in 0..n {
            adj_k2[i] = acc;
            let c = ds2_ext[i];
            if c != 0.0 {
                let q = self.qv(ids[i]);
                acc[0] += c * q[0];
                acc[1] += c * q[1];
                acc[2] += c * q[2];
            }
        }
        for i in 0..n {
            let w = ids[i];
            let c = ds2_ext[i];
            let a2 = cache.a2[i];
            let dq = [
                c * cache.f2[i][0] + a2 * adj_q2[i][0],
                c * cache.f2[i][1] + a2 * adj_q2[i][1],
                c * cache.f2[i][2] + a2 * adj_q2[i][2],
            ];
            let dk = [
                c * cache.p2[i][0] + a2 * adj_k2[i][0],
                c * cache.p2[i][1] + a2 * adj_k2[i][1],
                c * cache.p2[i][2] + a2 * adj_k2[i][2],
            ];
            accum_vec(gq, w, dq);
            if unordered {
                accum_vec(gq, w, dk);
            } else {
                accum_vec(gk, w, dk);
            }
            if cache.dg[i] != 0.0 && base_mask[i] != 0.0 {
                let da2 = dot3(self.qv(w), adj_q2[i]) + dot3(self.kv(w, unordered), adj_k2[i]);
                ds1[i] += da2 * base_mask[i] * cache.dg[i];
            }
        }

        // Round 1
        let mut adj_q1 = vec![[0.0; 3]; n];
        let mut adj_k1 = vec![[0.0; 3]; n];
        acc = [0.0; 3];
        for i in (0..n).rev() {
            adj_q1[i] = acc;
            let c = ds1[i];
            if c != 0.0 {
                let k = self.kv(ids[i], unordered);
                acc[0] += c * k[0];
                acc[1] += c * k[1];
                acc[2] += c * k[2];
            }
        }
        acc = [0.0; 3];
        for i in 0..n {
            adj_k1[i] = acc;
            let c = ds1[i];
            if c != 0.0 {
                let q = self.qv(ids[i]);
                acc[0] += c * q[0];
                acc[1] += c * q[1];
                acc[2] += c * q[2];
            }
        }
        for i in 0..n {
            let w = ids[i];
            let c = ds1[i];
            let bm = base_mask[i];
            let dq = [
                c * cache.f1[i][0] + bm * adj_q1[i][0],
                c * cache.f1[i][1] + bm * adj_q1[i][1],
                c * cache.f1[i][2] + bm * adj_q1[i][2],
            ];
            let dk = [
                c * cache.p1[i][0] + bm * adj_k1[i][0],
                c * cache.p1[i][1] + bm * adj_k1[i][1],
                c * cache.p1[i][2] + bm * adj_k1[i][2],
            ];
            accum_vec(gq, w, dq);
            if unordered {
                accum_vec(gq, w, dk);
            } else {
                accum_vec(gk, w, dk);
            }
        }
    }
}

struct TwoRoundCache {
    s1: Vec<f64>,
    p1: Vec<Vector>,
    f1: Vec<Vector>,
    h1: Vec<f64>,
    #[allow(dead_code)]
    g: Vec<f64>,
    dg: Vec<f64>,
    a2: Vec<f64>,
    s2: Vec<f64>,
    p2: Vec<Vector>,
    f2: Vec<Vector>,
    h2: Vec<f64>,
}

#[inline]
fn accum_vec(map: &mut BTreeMap<usize, Vector>, key: usize, dv: Vector) {
    if dv[0] == 0.0 && dv[1] == 0.0 && dv[2] == 0.0 {
        return;
    }
    let e = map.entry(key).or_insert([0.0; 3]);
    e[0] += dv[0];
    e[1] += dv[1];
    e[2] += dv[2];
}

struct DynamicResonanceBank {
    cfg: ResonanceConfig,
    rng: FastRng,
    vocab_len: usize,
    rooms: Vec<ResonanceRoom3D>,
    r0_room: ResonanceRoom3D,
    r0_vocab: BTreeSet<usize>,
    base_b: Vec<f64>,
    df: Vec<usize>,
    speaker_mask: Vec<f64>,
    rollbacks: usize,
    promotions: usize,
}

impl DynamicResonanceBank {
    fn new(vocab_len: usize, seed: u64, cfg: ResonanceConfig) -> Self {
        Self {
            cfg,
            rng: FastRng::new(seed),
            vocab_len,
            rooms: Vec::new(),
            r0_room: ResonanceRoom3D::new(vocab_len),
            r0_vocab: BTreeSet::new(),
            base_b: vec![0.0; vocab_len],
            df: vec![0; vocab_len],
            speaker_mask: vec![1.0; vocab_len],
            rollbacks: 0,
            promotions: 0,
        }
    }

    /// Tokens whose Wave-1 familiarity already reaches `target_pos` (zero remaining surprise)
    /// are parked in the single shared holding room `r0_room` instead of being cloned into
    /// every content room `R_1..R_K` (zero extra threshold hyperparameter).
    #[inline]
    fn is_r0_default(&self, w: usize) -> bool {
        self.cfg.use_r0_sponge
            && self.base_b.get(w).copied().unwrap_or(0.0) >= self.cfg.target_pos()
    }

    #[inline]
    fn room_mask(&self, r: usize, w: usize) -> f64 {
        let base = self.speaker_mask.get(w).copied().unwrap_or(1.0);
        if base == 0.0 {
            return 0.0;
        }
        if self.is_r0_default(w) && !self.rooms[r].promoted.contains(&w) {
            0.0
        } else {
            base
        }
    }

    fn admit_room(&mut self, r: usize, ids: &[usize]) {
        let unordered = self.cfg.unordered;
        for &w in ids {
            if self.room_mask(r, w) == 0.0 {
                continue;
            }
            if w >= self.rooms[r].q.len() {
                self.rooms[r].ensure_vocab(w + 1);
            }
            if norm3(self.rooms[r].q[w]) < 1e-12 && norm3(self.rooms[r].k[w]) < 1e-12 {
                let qv = project_unit_ball([
                    self.rng.next_normal() * 0.25,
                    self.rng.next_normal() * 0.25,
                    self.rng.next_normal() * 0.25,
                ]);
                self.rooms[r].q[w] = qv;
                self.rooms[r].k[w] = if unordered {
                    qv
                } else {
                    project_unit_ball([
                        self.rng.next_normal() * 0.25,
                        self.rng.next_normal() * 0.25,
                        self.rng.next_normal() * 0.25,
                    ])
                };
            }
        }
    }

    fn shrink_room(&mut self, r: usize, lr: f64, l1: f64) {
        let step = lr * l1;
        let unordered = self.cfg.unordered;
        let len = self.rooms[r].q.len();
        for w in 0..len {
            if self.room_mask(r, w) == 0.0 {
                self.rooms[r].q[w] = [0.0; 3];
                self.rooms[r].k[w] = [0.0; 3];
                continue;
            }
            if step > 0.0 {
                self.rooms[r].q[w] = shrink_l1(self.rooms[r].q[w], step);
            }
            self.rooms[r].q[w] = project_unit_ball(self.rooms[r].q[w]);
            if unordered {
                self.rooms[r].k[w] = self.rooms[r].q[w];
            } else {
                if step > 0.0 {
                    self.rooms[r].k[w] = shrink_l1(self.rooms[r].k[w], step);
                }
                self.rooms[r].k[w] = project_unit_ball(self.rooms[r].k[w]);
            }
        }
    }

    fn promote_deficit(&mut self, r: usize, ids: &[usize]) -> usize {
        if !self.cfg.use_r0_sponge {
            return 0;
        }
        let mut added = 0;
        loop {
            let mut active = BTreeSet::new();
            for &w in ids {
                if self.room_mask(r, w) != 0.0 {
                    active.insert(w);
                }
            }
            if active.len() >= 2 {
                break;
            }
            let next = ids
                .iter()
                .copied()
                .filter(|&w| {
                    self.speaker_mask[w] != 0.0
                        && self.is_r0_default(w)
                        && !self.rooms[r].promoted.contains(&w)
                })
                .min_by(|&a, &b| self.base_b[a].total_cmp(&self.base_b[b]).then_with(|| a.cmp(&b)));
            let Some(w) = next else { break; };
            self.rooms[r].promoted.insert(w);
            added += 1;
        }
        added
    }

    fn pick_diff_promos(
        &self,
        r: usize,
        si: usize,
        rival: usize,
        trial: &[usize],
        sent_sets: &[BTreeSet<usize>],
    ) -> Vec<usize> {
        let tlen = trial.len();
        let count_in = |w: usize| trial.iter().filter(|&&ti| sent_sets[ti].contains(&w)).count();
        let best_in = |a: &BTreeSet<usize>, b: &BTreeSet<usize>| -> Option<usize> {
            a.difference(b)
                .copied()
                .filter(|&w| {
                    self.speaker_mask[w] != 0.0
                        && self.is_r0_default(w)
                        && !self.rooms[r].promoted.contains(&w)
                        && count_in(w) < tlen
                })
                .min_by(|&x, &y| self.base_b[x].total_cmp(&self.base_b[y]).then_with(|| x.cmp(&y)))
        };
        let mut out = Vec::new();
        if let Some(w) = best_in(&sent_sets[si], &sent_sets[rival]) {
            out.push(w);
        }
        if let Some(w) = best_in(&sent_sets[rival], &sent_sets[si]) {
            if !out.contains(&w) {
                out.push(w);
            }
        }
        out
    }

    /// Parameter-free Wave-1 NCE log-lift familiarity:
    /// `b_w = max(0, ln(df(w) / mean_df))` — zero hardcoded stopwords or frequency cutoffs.
    fn fit_wave1_familiarity(&mut self, sentences: &[Vec<usize>]) {
        self.df = vec![0; self.vocab_len];
        for s in sentences {
            let uniq: BTreeSet<usize> = s.iter().copied().collect();
            for w in uniq {
                if w < self.vocab_len {
                    self.df[w] += 1;
                }
            }
        }
        let seen_cnt = self.df.iter().filter(|&&d| d > 0).count().max(1);
        let sum_df: usize = self.df.iter().sum();
        let mean_df = (sum_df as f64) / (seen_cnt as f64);
        self.base_b = vec![0.0; self.vocab_len];
        for w in 0..self.vocab_len {
            if self.df[w] > 0 && mean_df > 1e-9 {
                self.base_b[w] = ((self.df[w] as f64) / mean_df).ln().max(0.0);
            }
        }
        self.speaker_mask = if self.cfg.hard_mute_fillers {
            self.base_b
                .iter()
                .map(|&b| if b >= 0.5 * self.cfg.target_pos() { 0.0 } else { 1.0 })
                .collect()
        } else {
            vec![1.0; self.vocab_len]
        };
    }

    fn room_pos_loss(&self, r: usize, sents: &[Vec<usize>], indices: &[usize]) -> f64 {
        let room = &self.rooms[r];
        let mut tot = 0.0;
        for &si in indices {
            let ids = &sents[si];
            let bm: Vec<f64> = ids.iter().map(|&w| self.room_mask(r, w)).collect();
            let cache = room.forward_two_round(ids, &bm, &self.cfg, false);
            for (j, &w) in ids.iter().enumerate() {
                if bm[j] == 0.0 {
                    continue;
                }
                let g1 = (self.cfg.target_pos() - (self.base_b[w] + cache.s1[j])).max(0.0);
                tot += self.cfg.echo1_loss_w * g1 * g1;
                if self.cfg.train_echo2 {
                    let g2 = (self.cfg.target_pos() - (self.base_b[w] + cache.s2[j])).max(0.0);
                    tot += self.cfg.echo2_loss_w * g2 * g2;
                }
            }
        }
        tot
    }

    fn step_room_on_sentence(
        &mut self,
        r: usize,
        ids: &[usize],
        in_s: &BTreeSet<usize>,
        sent_set: &BTreeSet<Vec<usize>>,
        lr: f64,
    ) {
        let n = ids.len();
        if n < 2 {
            return;
        }
        let cfg = self.cfg;
        let bm: Vec<f64> = ids.iter().map(|&w| self.room_mask(r, w)).collect();
        let mut gq: BTreeMap<usize, Vector> = BTreeMap::new();
        let mut gk: BTreeMap<usize, Vector> = BTreeMap::new();

        // 1. Positive (1-round + optional 2-round echo) inside room r
        let cache = self.rooms[r].forward_two_round(ids, &bm, &cfg, false);
        let mut ds1 = vec![0.0; n];
        let mut ds2 = vec![0.0; n];
        for (j, &w) in ids.iter().enumerate() {
            if bm[j] == 0.0 {
                continue;
            }
            let g1 = (cfg.target_pos() - (self.base_b[w] + cache.s1[j])).max(0.0);
            if g1 > 0.0 {
                ds1[j] += -0.35 * cfg.echo1_loss_w * g1;
            }
            if cfg.train_echo2 {
                let g2 = (cfg.target_pos() - (self.base_b[w] + cache.s2[j])).max(0.0);
                if g2 > 0.0 {
                    ds2[j] += -0.35 * cfg.echo2_loss_w * g2;
                }
            }
        }
        self.rooms[r].backward_two_round(
            ids,
            &bm,
            &cache,
            &ds1,
            &ds2,
            cfg.unordered,
            &mut gq,
            &mut gk,
        );

        // 2. Contrastive wrong-word negatives drawn strictly from room r's admitted non-zero
        //    tokens outside `S` (sampling full `0..V` wastes ~95% of draws on `[0; 3]` tokens).
        let admitted_pool: Vec<usize> = (0..self.vocab_len)
            .filter(|&w| {
                !in_s.contains(&w)
                    && self.room_mask(r, w) != 0.0
                    && (norm3(self.rooms[r].qv(w)) > 1e-12
                        || norm3(self.rooms[r].kv(w, cfg.unordered)) > 1e-12)
            })
            .collect();
        if !admitted_pool.is_empty() && cfg.n_neg > 0 {
            let scale = 0.35 * cfg.neg_weight / (cfg.n_neg as f64);
            let mut sum_ck1 = vec![[0.0; 3]; n];
            let mut sum_cq1 = vec![[0.0; 3]; n];
            let mut sum_ck2 = vec![[0.0; 3]; n];
            let mut sum_cq2 = vec![[0.0; 3]; n];
            for j in 0..n {
                for _ in 0..cfg.n_neg {
                    let wn = admitted_pool[(self.rng.next_u64() as usize) % admitted_pool.len()];
                    if cfg.skip_true_neg {
                        let mut cand = ids.to_vec();
                        cand[j] = wn;
                        if sent_set.contains(&cand) {
                            continue;
                        }
                    }
                    let qn = self.rooms[r].qv(wn);
                    let kn = self.rooms[r].kv(wn, cfg.unordered);
                    let sn1 = dot3(kn, cache.p1[j]) + dot3(qn, cache.f1[j]);
                    let v1 = sn1 - cfg.target_neg();
                    if v1 > 0.0 {
                        let c = scale * v1;
                        accum_vec(&mut gq, wn, [c * cache.f1[j][0], c * cache.f1[j][1], c * cache.f1[j][2]]);
                        let dk = [c * cache.p1[j][0], c * cache.p1[j][1], c * cache.p1[j][2]];
                        if cfg.unordered { accum_vec(&mut gq, wn, dk); } else { accum_vec(&mut gk, wn, dk); }
                        for d in 0..3 {
                            sum_ck1[j][d] += c * kn[d];
                            sum_cq1[j][d] += c * qn[d];
                        }
                    }
                    if cfg.train_echo2 {
                        let sn2 = dot3(kn, cache.p2[j]) + dot3(qn, cache.f2[j]);
                        let v2 = sn2 - cfg.target_neg();
                        if v2 > 0.0 {
                            let c = scale * v2;
                            accum_vec(&mut gq, wn, [c * cache.f2[j][0], c * cache.f2[j][1], c * cache.f2[j][2]]);
                            let dk = [c * cache.p2[j][0], c * cache.p2[j][1], c * cache.p2[j][2]];
                            if cfg.unordered { accum_vec(&mut gq, wn, dk); } else { accum_vec(&mut gk, wn, dk); }
                            for d in 0..3 {
                                sum_ck2[j][d] += c * kn[d];
                                sum_cq2[j][d] += c * qn[d];
                            }
                        }
                    }
                }
            }
            // Context adjoint in O(n)
            for (sum_ck, sum_cq, a_w) in [
                (&sum_ck1, &sum_cq1, &bm[..]),
                (&sum_ck2, &sum_cq2, &cache.a2[..]),
            ] {
                let mut acc_q = [0.0; 3];
                for i in (0..n).rev() {
                    let aw = a_w[i];
                    if aw != 0.0 {
                        accum_vec(&mut gq, ids[i], [aw * acc_q[0], aw * acc_q[1], aw * acc_q[2]]);
                    }
                    for d in 0..3 { acc_q[d] += sum_ck[i][d]; }
                }
                let mut acc_k = [0.0; 3];
                for i in 0..n {
                    let aw = a_w[i];
                    if aw != 0.0 {
                        let dk = [aw * acc_k[0], aw * acc_k[1], aw * acc_k[2]];
                        if cfg.unordered { accum_vec(&mut gq, ids[i], dk); } else { accum_vec(&mut gk, ids[i], dk); }
                    }
                    for d in 0..3 { acc_k[d] += sum_cq[i][d]; }
                }
            }
        }

        // 3. Unsupervised order-swap negative (only if swapped sentence not in training corpus)
        if cfg.use_swap_neg && !cfg.unordered && n >= 2 {
            let a = (self.rng.next_u64() as usize) % n;
            let mut b = (self.rng.next_u64() as usize) % (n - 1);
            if b >= a { b += 1; }
            let mut sw = ids.to_vec();
            sw.swap(a, b);
            if !sent_set.contains(&sw) {
                let bm_s: Vec<f64> = sw.iter().map(|&w| self.room_mask(r, w)).collect();
                let sc = self.rooms[r].forward_two_round(&sw, &bm_s, &cfg, false);
                let mut sds1 = vec![0.0; n];
                let mut sds2 = vec![0.0; n];
                for j in 0..n {
                    let v1 = (sc.s1[j] - cfg.theta).max(0.0);
                    if v1 > 0.0 { sds1[j] = 0.25 * cfg.swap_weight * v1; }
                    if cfg.train_echo2 {
                        let v2 = (sc.s2[j] - cfg.theta).max(0.0);
                        if v2 > 0.0 { sds2[j] = 0.25 * cfg.swap_weight * v2; }
                    }
                }
                self.rooms[r].backward_two_round(
                    &sw,
                    &bm_s,
                    &sc,
                    &sds1,
                    &sds2,
                    false,
                    &mut gq,
                    &mut gk,
                );
            }
        }

        // 3b. Breadth-weighted intra-room +z constant-bias suppression (zero averaging/Softmax).
        // Opposite rival tokens in `r \ S` cancel inside un-averaged `q_out`/`k_out`, exposing
        // any shared constant-bias axis; `ReLU²` scaled by `b_w = max(0, ln(df/mean_df))` pushes
        // ubiquitous fillers off that axis without moving rare words (`b_w == 0` or `u in r \ S`)
        // or harming antipodal switches (e.g. `不`) whose dot product with `r \ S` is <= 0.
        if cfg.z_anti > 0.0 && !admitted_pool.is_empty() {
            let mut q_out = [0.0; 3];
            let mut k_out = [0.0; 3];
            for &u in &admitted_pool {
                let qu = self.rooms[r].qv(u);
                let ku = self.rooms[r].kv(u, cfg.unordered);
                for d in 0..3 {
                    q_out[d] += qu[d];
                    k_out[d] += ku[d];
                }
            }
            for &w in in_s {
                if self.room_mask(r, w) == 0.0 || self.base_b[w] <= 0.0 {
                    continue;
                }
                let z_w = cfg.z_anti * self.base_b[w];
                let qw = self.rooms[r].qv(w);
                let kw = self.rooms[r].kv(w, cfg.unordered);
                let dq_s = dot3(qw, k_out);
                if dq_s > 0.0 {
                    let c = z_w * dq_s;
                    accum_vec(&mut gq, w, [c * k_out[0], c * k_out[1], c * k_out[2]]);
                }
                let dk_s = dot3(kw, q_out);
                if dk_s > 0.0 {
                    let c = z_w * dk_s;
                    let dk = [c * q_out[0], c * q_out[1], c * q_out[2]];
                    if cfg.unordered {
                        accum_vec(&mut gq, w, dk);
                    } else {
                        accum_vec(&mut gk, w, dk);
                    }
                }
            }
        }

        for (w, dv) in gq {
            let m = self.room_mask(r, w);
            if m == 0.0 { continue; }
            let c = clip_norm(dv, 2.0);
            for d in 0..3 { self.rooms[r].q[w][d] -= lr * m * c[d]; }
        }
        if !cfg.unordered {
            for (w, dv) in gk {
                let m = self.room_mask(r, w);
                if m == 0.0 { continue; }
                let c = clip_norm(dv, 2.0);
                for d in 0..3 { self.rooms[r].k[w][d] -= lr * m * c[d]; }
            }
        }
    }

    /// Inherit & pin full shared non-collinear interface `B_i` (`>= 2` tokens, `angle > 5°`)
    /// from earlier consistent rooms (`Point` overlaps of 1 token or collinear sets are never pinned).
    /// Returns `(donor_room, newly_pinned_words)` so callers can undo donor pins on rollback.
    fn inherit_interface(&mut self, r: usize) -> Vec<(usize, Vec<usize>)> {
        const SIN_5_DEG: f64 = 0.08715574274765817;
        if !self.cfg.pin_interface || self.rooms[r].frozen {
            return Vec::new();
        }
        let mut active_r = Vec::new();
        for w in 0..self.rooms[r].q.len() {
            if self.room_mask(r, w) != 0.0 && norm3(self.rooms[r].q[w]) > 1e-6 {
                active_r.push(w);
            }
        }
        // Rank donors: frozen first, then largest shared overlap, then earliest room id.
        let mut donors: Vec<(bool, usize, std::cmp::Reverse<usize>, Vec<usize>)> = Vec::new();
        for rp in 0..self.rooms.len() {
            if rp == r || rp > r && !self.rooms[rp].frozen {
                continue;
            }
            let sh: Vec<usize> = active_r
                .iter()
                .copied()
                .filter(|&w| w < self.rooms[rp].q.len() && norm3(self.rooms[rp].q[w]) > 1e-3)
                .collect();
            if sh.len() < 2 {
                continue;
            }
            let mut noncol = false;
            'nc: for i in 0..sh.len() {
                for j in (i + 1)..sh.len() {
                    let qa = unit3(self.rooms[rp].q[sh[i]]);
                    let qb = unit3(self.rooms[rp].q[sh[j]]);
                    if norm3(cross3(qa, qb)) > SIN_5_DEG {
                        noncol = true;
                        break 'nc;
                    }
                }
            }
            if noncol {
                donors.push((self.rooms[rp].frozen, sh.len(), std::cmp::Reverse(rp), sh));
            }
        }
        donors.sort_by(|a, b| (b.0, b.1, b.2).cmp(&(a.0, a.1, a.2)));
        let mut donor_undo: Vec<(usize, Vec<usize>)> = Vec::new();
        for (_, _, std::cmp::Reverse(rp), sh) in donors {
            // Ensure donor agrees with every token already pinned in `r` (avoid conflicting charts).
            let mut consistent = true;
            for &w in &sh {
                if let Some(&(pq, pk)) = self.rooms[r].pinned.get(&w) {
                    let dq = norm3([
                        self.rooms[rp].q[w][0] - pq[0],
                        self.rooms[rp].q[w][1] - pq[1],
                        self.rooms[rp].q[w][2] - pq[2],
                    ]);
                    let dk = norm3([
                        self.rooms[rp].k[w][0] - pk[0],
                        self.rooms[rp].k[w][1] - pk[1],
                        self.rooms[rp].k[w][2] - pk[2],
                    ]);
                    if dq > 1e-6 || dk > 1e-6 {
                        consistent = false;
                        break;
                    }
                }
            }
            if !consistent {
                continue;
            }
            let mut added_donor = Vec::new();
            for w in sh {
                if !self.rooms[r].pinned.contains_key(&w) {
                    let pair = (self.rooms[rp].q[w], self.rooms[rp].k[w]);
                    self.rooms[r].q[w] = pair.0;
                    self.rooms[r].k[w] = pair.1;
                    self.rooms[r].pinned.insert(w, pair);
                    if !self.rooms[rp].frozen && !self.rooms[rp].pinned.contains_key(&w) {
                        self.rooms[rp].pinned.insert(w, pair);
                        added_donor.push(w);
                    }
                }
            }
            if !added_donor.is_empty() {
                donor_undo.push((rp, added_donor));
            }
        }
        donor_undo
    }

    fn undo_donor_pins(&mut self, undo: Vec<(usize, Vec<usize>)>) {
        for (rp, ws) in undo {
            for w in ws {
                self.rooms[rp].pinned.remove(&w);
            }
        }
    }

    fn train(&mut self, sents: &[Vec<usize>], warm_corpus: Option<&[Vec<usize>]>) {
        self.fit_wave1_familiarity(warm_corpus.unwrap_or(sents));
        self.r0_vocab.clear();
        self.r0_room = ResonanceRoom3D::new(self.vocab_len);
        if self.cfg.use_r0_sponge {
            let mut r0_ids = Vec::new();
            for w in 0..self.vocab_len {
                if self.df[w] > 0 && self.is_r0_default(w) {
                    self.r0_vocab.insert(w);
                    r0_ids.push(w);
                }
            }
            self.r0_room.admit(&r0_ids, &self.speaker_mask, &mut self.rng, self.cfg.unordered);
        }
        self.run_streaming_stage(sents, 0);
    }

    /// True incremental open-vocab stage training: preserves all frozen rooms bitwise (`0..old_vocab_len`
    /// untouched, new vocab slots appended as exact `[0.0; 3]`), accumulates Wave-1 familiarity without
    /// peeking at future stages, and optionally freezes newly grown rooms on completion.
    fn train_stage(&mut self, stage_sents: &[Vec<usize>], new_vocab_len: usize, freeze_after: bool) {
        if new_vocab_len > self.vocab_len {
            self.df.resize(new_vocab_len, 0);
            self.base_b.resize(new_vocab_len, 0.0);
            self.speaker_mask.resize(new_vocab_len, 1.0);
            self.r0_room.ensure_vocab(new_vocab_len);
            for room in &mut self.rooms {
                room.ensure_vocab(new_vocab_len);
            }
            self.vocab_len = new_vocab_len;
        }
        for s in stage_sents {
            let uniq: BTreeSet<usize> = s.iter().copied().collect();
            for w in uniq {
                if w < self.vocab_len {
                    self.df[w] += 1;
                }
            }
        }
        let seen_cnt = self.df.iter().filter(|&&d| d > 0).count().max(1);
        let sum_df: usize = self.df.iter().sum();
        let mean_df = (sum_df as f64) / (seen_cnt as f64);
        for w in 0..self.vocab_len {
            self.base_b[w] = if self.df[w] > 0 && mean_df > 1e-9 {
                ((self.df[w] as f64) / mean_df).ln().max(0.0)
            } else {
                0.0
            };
            self.speaker_mask[w] = if self.cfg.hard_mute_fillers && self.base_b[w] >= 0.5 * self.cfg.target_pos() {
                0.0
            } else {
                1.0
            };
        }
        if self.cfg.use_r0_sponge {
            let mut newly_r0 = Vec::new();
            for w in 0..self.vocab_len {
                if self.df[w] > 0 && self.is_r0_default(w) && self.r0_vocab.insert(w) {
                    newly_r0.push(w);
                }
            }
            if !newly_r0.is_empty() {
                self.r0_room.admit(&newly_r0, &self.speaker_mask, &mut self.rng, self.cfg.unordered);
            }
        }
        let start_room = self.rooms.len();
        self.run_streaming_stage(stage_sents, start_room);
        if freeze_after {
            for room in &mut self.rooms[start_room..] {
                room.frozen = true;
            }
        }
    }

    fn run_streaming_stage(&mut self, sents: &[Vec<usize>], start_room: usize) {
        let sent_set: BTreeSet<Vec<usize>> = sents.iter().cloned().collect();
        let sent_sets: Vec<BTreeSet<usize>> = sents.iter().map(|s| s.iter().copied().collect()).collect();
        let content_sets: Vec<BTreeSet<usize>> = sent_sets
            .iter()
            .map(|ss| {
                let cs: BTreeSet<usize> = ss
                    .iter()
                    .copied()
                    .filter(|&w| {
                        if self.cfg.use_r0_sponge {
                            !self.is_r0_default(w)
                        } else {
                            self.base_b[w] < 0.7 * self.cfg.target_pos()
                        }
                    })
                    .collect();
                if cs.is_empty() { ss.clone() } else { cs }
            })
            .collect();

        // Stage 1: Dynamic streaming growth from K = 0 (rollback on forgetting -> 0-bit drift!)
        for si in 0..sents.len() {
            let ids = &sents[si];
            if ids.len() < 2 { continue; }
            let cs = &content_sets[si];
            let mut cands: Vec<(usize, i64, usize)> = Vec::new();
            for r in 0..self.rooms.len() {
                if self.rooms[r].frozen { continue; }
                let ov = cs.intersection(&self.rooms[r].content_vocab).count();
                if ov >= self.cfg.min_shared_content {
                    let bm: Vec<f64> = ids.iter().map(|&w| self.room_mask(r, w)).collect();
                    let (sr, _, _) = self.rooms[r].pass_scores(ids, &bm, self.cfg.unordered);
                    let fit_q = (sr.iter().sum::<f64>() * 1e6) as i64;
                    cands.push((ov, fit_q, r));
                }
            }
            cands.sort_by(|a, b| b.cmp(a));

            let mut placed = false;
            let loss_mult = if self.cfg.train_echo2 { 1.6 } else { 0.6 };
            for &(_, _, r) in cands.iter().take(2) {
                let snap_q = self.rooms[r].q.clone();
                let snap_k = self.rooms[r].k.clone();
                let snap_prom = self.rooms[r].promoted.clone();
                let snap_pin = self.rooms[r].pinned.clone();
                let prev_sents = self.rooms[r].sents.clone();
                let prev_each_before: Vec<f64> = prev_sents
                    .iter()
                    .map(|&pi| self.room_pos_loss(r, sents, &[pi]))
                    .collect();
                let prev_before: f64 = prev_each_before.iter().sum();
                let def_added = self.promote_deficit(r, ids);
                self.admit_room(r, ids);
                let mut donor_undo = self.inherit_interface(r);
                let mut trial = prev_sents.clone();
                trial.push(si);
                for _ in 0..self.cfg.steps_per_sent {
                    let ti = trial[(self.rng.next_u64() as usize) % trial.len()];
                    self.step_room_on_sentence(r, &sents[ti], &sent_sets[ti], &sent_set, self.cfg.lr);
                    self.shrink_room(r, self.cfg.lr, self.cfg.l1);
                    if self.cfg.pin_interface {
                        self.rooms[r].restore_pinned();
                    }
                }
                let prev_each_after: Vec<f64> = prev_sents
                    .iter()
                    .map(|&pi| self.room_pos_loss(r, sents, &[pi]))
                    .collect();
                let prev_after: f64 = prev_each_after.iter().sum();
                let new_after = self.room_pos_loss(r, sents, &[si]);
                let forgetting = prev_after - prev_before;
                let forget_lim = self.cfg.forget_tol * (prev_sents.len().max(1) as f64) * loss_mult;
                let new_lim = 0.75 * (cs.len().max(1) as f64) * loss_mult;
                let mut ok = forgetting <= forget_lim && new_after <= new_lim;
                let mut total_added = def_added;

                if !ok && self.cfg.use_r0_sponge && !prev_sents.is_empty() {
                    let rival = prev_sents
                        .iter()
                        .enumerate()
                        .max_by(|&(ai, &ap), &(bi, &bp)| {
                            let da = prev_each_after[ai] - prev_each_before[ai];
                            let db = prev_each_after[bi] - prev_each_before[bi];
                            let oa = sent_sets[ap].intersection(&sent_sets[si]).count();
                            let ob = sent_sets[bp].intersection(&sent_sets[si]).count();
                            da.total_cmp(&db).then_with(|| oa.cmp(&ob))
                        })
                        .map(|(_, &p)| p)
                        .unwrap();
                    let diff = self.pick_diff_promos(r, si, rival, &trial, &sent_sets);
                    if !diff.is_empty() {
                        self.rooms[r].q = snap_q.clone();
                        self.rooms[r].k = snap_k.clone();
                        self.rooms[r].pinned = snap_pin.clone();
                        self.undo_donor_pins(donor_undo);
                        for &w in &diff {
                            self.rooms[r].promoted.insert(w);
                        }
                        self.admit_room(r, ids);
                        self.admit_room(r, &diff);
                        donor_undo = self.inherit_interface(r);
                        for _ in 0..self.cfg.steps_per_sent {
                            let ti = trial[(self.rng.next_u64() as usize) % trial.len()];
                            self.step_room_on_sentence(r, &sents[ti], &sent_sets[ti], &sent_set, self.cfg.lr);
                            self.shrink_room(r, self.cfg.lr, self.cfg.l1);
                            if self.cfg.pin_interface {
                                self.rooms[r].restore_pinned();
                            }
                        }
                        let pa2 = self.room_pos_loss(r, sents, &prev_sents);
                        let na2 = self.room_pos_loss(r, sents, &[si]);
                        if (pa2 - prev_before) <= forget_lim && na2 <= new_lim {
                            ok = true;
                            total_added += diff.len();
                        }
                    }
                }

                if ok {
                    self.rooms[r].sents.push(si);
                    self.rooms[r].content_vocab.extend(cs.iter().copied());
                    self.promotions += total_added;
                    placed = true;
                    break;
                } else {
                    self.rooms[r].q = snap_q;
                    self.rooms[r].k = snap_k;
                    self.rooms[r].promoted = snap_prom;
                    self.rooms[r].pinned = snap_pin;
                    self.undo_donor_pins(donor_undo);
                    self.rollbacks += 1;
                    if prev_sents.len() >= 6 {
                        self.rooms[r].frozen = true;
                    }
                }
            }

            if !placed {
                let r_new = if self.rooms.len() < self.cfg.max_rooms {
                    let idx = self.rooms.len();
                    self.rooms.push(ResonanceRoom3D::new(self.vocab_len));
                    idx
                } else if start_room == 0 {
                    let idx = (0..self.rooms.len())
                        .min_by_key(|&r| self.rooms[r].sents.len())
                        .unwrap();
                    self.rooms[idx].frozen = false;
                    idx
                } else if let Some(idx) = (start_room..self.rooms.len())
                    .min_by_key(|&r| self.rooms[r].sents.len())
                {
                    self.rooms[idx].frozen = false;
                    idx
                } else {
                    // Never unfreeze a locked earlier-stage room; append a new room.
                    let idx = self.rooms.len();
                    self.rooms.push(ResonanceRoom3D::new(self.vocab_len));
                    idx
                };
                self.promotions += self.promote_deficit(r_new, ids);
                self.admit_room(r_new, ids);
                let _ = self.inherit_interface(r_new);
                for _ in 0..self.cfg.steps_per_sent {
                    self.step_room_on_sentence(r_new, ids, &sent_sets[si], &sent_set, self.cfg.lr);
                    self.shrink_room(r_new, self.cfg.lr, self.cfg.l1);
                    if self.cfg.pin_interface {
                        self.rooms[r_new].restore_pinned();
                    }
                }
                self.rooms[r_new].sents.push(si);
                self.rooms[r_new].content_vocab.extend(cs.iter().copied());
            }
        }

        // Stage 2: Local settle inside each current-stage room (earlier frozen stages `< start_room` untouched)
        for r in start_room..self.rooms.len() {
            let mut order = self.rooms[r].sents.clone();
            if order.is_empty() { continue; }
            for _ in 0..self.cfg.settle_epochs {
                // Fisher-Yates shuffle
                for i in (1..order.len()).rev() {
                    let j = (self.rng.next_u64() as usize) % (i + 1);
                    order.swap(i, j);
                }
                for &si in &order {
                    self.step_room_on_sentence(r, &sents[si], &sent_sets[si], &sent_set, self.cfg.lr * 0.7);
                    if self.cfg.pin_interface {
                        self.rooms[r].restore_pinned();
                    }
                }
                self.shrink_room(r, self.cfg.lr * 0.7, self.cfg.l1);
                if self.cfg.pin_interface {
                    self.rooms[r].restore_pinned();
                }
            }
        }
    }

    fn forward_with_mask(&self, ids: &[usize], extra_mask: Option<&[f64]>, echo2: bool, hard_gate: bool) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let n = ids.len();
        let bm: Vec<f64> = (0..n)
            .map(|i| {
                let s = self.speaker_mask.get(ids[i]).copied().unwrap_or(1.0);
                s * extra_mask.map_or(1.0, |m| m[i])
            })
            .collect();
        let mut h_all = Vec::with_capacity(self.rooms.len());
        let mut s_all = Vec::with_capacity(self.rooms.len());
        for room in &self.rooms {
            let c = room.forward_two_round(ids, &bm, &self.cfg, hard_gate);
            if echo2 {
                h_all.push(c.h2);
                s_all.push(c.s2);
            } else {
                h_all.push(c.h1);
                s_all.push(c.s1);
            }
        }
        (h_all, s_all)
    }

    fn energy(&self, ids: &[usize], echo2: bool, hard_gate: bool) -> (f64, Vec<f64>) {
        let (h, _) = self.forward_with_mask(ids, None, echo2, hard_gate);
        let per_r: Vec<f64> = h.iter().map(|hr| hr.iter().sum::<f64>()).collect();
        let tot = per_r.iter().sum();
        (tot, per_r)
    }

    /// `O(n)` leave-one-out ablation: returns `delta[i][j] = H_j(S) - H_j(S \ {i})`.
    fn leave_one_out(&self, ids: &[usize], echo2: bool, hard_gate: bool) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = ids.len();
        let (hf, _) = self.forward_with_mask(ids, None, echo2, hard_gate);
        let mut h_sum = vec![0.0; n];
        for hr in &hf {
            for j in 0..n { h_sum[j] += hr[j]; }
        }
        let mut delta = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut m = vec![1.0; n];
            m[i] = 0.0;
            let (hd, _) = self.forward_with_mask(ids, Some(&m), echo2, hard_gate);
            for j in 0..n {
                if i == j { continue; }
                let hj: f64 = hd.iter().map(|hr| hr[j]).sum();
                delta[i][j] = h_sum[j] - hj;
            }
        }
        (h_sum, delta)
    }
}

/// Exact singular values & effective rank of a 3D point cloud via Jacobi eigendecomposition of `X^T X`.
fn singular_values_3d(vecs: &[Vector]) -> (usize, [f64; 3]) {
    let mut g = [[0.0_f64; 3]; 3];
    for &v in vecs {
        if norm3(v) <= 1e-4 { continue; }
        for r in 0..3 {
            for c in 0..3 { g[r][c] += v[r] * v[c]; }
        }
    }
    // Cyclic Jacobi on 3x3 symmetric PSD matrix
    for _ in 0..40 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = g[p][q];
            if apq.abs() < 1e-15 { continue; }
            let tau = (g[q][q] - g[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = g[p][p] - t * apq;
            let aqq = g[q][q] + t * apq;
            g[p][p] = app;
            g[q][q] = aqq;
            g[p][q] = 0.0;
            g[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = c * g[r][p] - s * g[r][q];
            let arq = s * g[r][p] + c * g[r][q];
            g[r][p] = arp; g[p][r] = arp;
            g[r][q] = arq; g[q][r] = arq;
        }
    }
    let mut sv = [g[0][0].max(0.0).sqrt(), g[1][1].max(0.0).sqrt(), g[2][2].max(0.0).sqrt()];
    sv.sort_by(|a, b| b.total_cmp(a));
    if sv[0] < 1e-9 {
        return (0, [0.0; 3]);
    }
    let rank = sv.iter().filter(|&&x| x > 0.05 * sv[0]).count();
    (rank, sv)
}

fn split_punct_clauses(text: &str, stops: &[char]) -> Vec<String> {
    text.split(|c| stops.contains(&c) || c.is_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn build_unsupervised_lexicon(texts: &[String], min_freq: usize, min_pmi: f64, max_words: usize) -> BTreeSet<String> {
    let mut uni: BTreeMap<char, usize> = BTreeMap::new();
    let mut bi: BTreeMap<String, usize> = BTreeMap::new();
    let (mut tu, mut tb) = (0usize, 0usize);
    for t in texts {
        for chunk in split_punct_clauses(t, &['，', '。', '！', '？', '、', '；', '：', '“', '”', '‘', '’']) {
            let cs: Vec<char> = chunk.chars().collect();
            for &ch in &cs { *uni.entry(ch).or_insert(0) += 1; tu += 1; }
            for i in 0..cs.len().saturating_sub(1) {
                let mut pair = String::with_capacity(6);
                pair.push(cs[i]); pair.push(cs[i + 1]);
                *bi.entry(pair).or_insert(0) += 1; tb += 1;
            }
        }
    }
    let mut scored: Vec<(f64, String)> = Vec::new();
    for (pair, cnt) in bi {
        if cnt < min_freq { continue; }
        let mut it = pair.chars();
        let (a, b) = (it.next().unwrap(), it.next().unwrap());
        let p_ab = (cnt as f64) / (tb.max(1) as f64);
        let p_a = (*uni.get(&a).unwrap_or(&1) as f64) / (tu.max(1) as f64);
        let p_b = (*uni.get(&b).unwrap_or(&1) as f64) / (tu.max(1) as f64);
        let pmi = (p_ab / (p_a * p_b).max(1e-12)).ln();
        if pmi >= min_pmi {
            scored.push((pmi * (1.0 + cnt as f64).ln(), pair));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(max_words).map(|(_, p)| p).collect()
}

fn segment_sentences(text: &str, lex: &BTreeSet<String>) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for raw in split_punct_clauses(text, &['。', '！', '？']) {
        let mut toks = Vec::new();
        for part in split_punct_clauses(&raw, &['，', '、', '；', '：']) {
            let cs: Vec<char> = part.chars().collect();
            let mut i = 0;
            while i < cs.len() {
                if i + 1 < cs.len() {
                    let mut pair = String::with_capacity(6);
                    pair.push(cs[i]); pair.push(cs[i + 1]);
                    if lex.contains(&pair) {
                        toks.push(pair);
                        i += 2;
                        continue;
                    }
                }
                toks.push(cs[i].to_string());
                i += 1;
            }
        }
        if toks.len() >= 2 {
            out.push(toks);
        }
    }
    out
}

fn load_tsv_pairs(rel: &str) -> Vec<(String, String)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(rel);
    let data = std::fs::read_to_string(&path).expect("read TSV");
    data.lines()
        .filter_map(|ln| ln.split_once('\t').map(|(a, b)| (a.to_owned(), b.to_owned())))
        .collect()
}

fn eval_qk_room_stats(clauses: &[Vec<String>], seed: u64) -> (usize, usize, f64, usize, usize) {
    let mut room = QkRoom3x6::new("P#0", seed);
    room.observe_composite_branch(clauses);
    room.fit_composite(360);
    let mut uniq = Vec::new();
    for cl in clauses {
        for w in cl {
            if !uniq.contains(w) { uniq.push(w.clone()); }
        }
    }
    let qv: Vec<Vector> = uniq.iter().filter_map(|w| room.query_pos(w)).collect();
    let kv: Vec<Vector> = uniq.iter().filter_map(|w| room.key_pos(w)).collect();
    let (rq, sq) = singular_values_3d(&qv);
    let (rk, _) = singular_values_3d(&kv);
    let s1_s0 = if sq[0] > 1e-9 { sq[1] / sq[0] } else { 0.0 };
    let (mut asym, mut total) = (0usize, 0usize);
    for i in 0..uniq.len() {
        for j in (i + 1)..uniq.len() {
            if let (Some(qi), Some(kj), Some(qj), Some(ki)) = (
                room.query_pos(&uniq[i]),
                room.key_pos(&uniq[j]),
                room.query_pos(&uniq[j]),
                room.key_pos(&uniq[i]),
            ) {
                total += 1;
                if (dot3(qi, kj) - dot3(qj, ki)).abs() > 0.05 {
                    asym += 1;
                }
            }
        }
    }
    (rq, rk, s1_s0, asym, total)
}

#[test]
fn resonance_invariants_exact_prefix_sum_unit_ball_translation_and_zero_bit_rollback() {
    let mut rng = FastRng::new(31);
    let mut room = ResonanceRoom3D::new(8);
    let mask = vec![1.0; 8];
    // Admit tokens 0..6, deliberately leaving token 7 unadmitted ([0; 3]).
    room.admit(&[0, 1, 2, 3, 4, 5, 6], &mask, &mut rng, false);

    // Sequence with repeated token `1`
    let seq = [2usize, 1, 4, 1, 0, 5];
    let w = [1.0, 0.7, 1.0, 0.3, 0.9, 1.0];
    let (fast_s, _, _) = room.pass_scores(&seq, &w, false);
    for j in 0..seq.len() {
        let mut naive = 0.0;
        for i in 0..seq.len() {
            if i < j {
                naive += w[i] * dot3(room.kv(seq[j], false), room.qv(seq[i]));
            } else if i > j {
                naive += w[i] * dot3(room.qv(seq[j]), room.kv(seq[i], false));
            }
        }
        assert!(
            (fast_s[j] - naive).abs() < 1e-12,
            "O(n) prefix/suffix mismatch at j={j}: {} vs {}",
            fast_s[j],
            naive
        );
    }

    // Translation invariance: inserting unadmitted token 7 anywhere leaves all scores identical.
    let cfg = ResonanceConfig { theta: 0.1, gate_theta: 0.1, ..Default::default() };
    let seq_pad = [7usize, 7, 2, 1, 4, 7, 1, 0, 5, 7];
    let bm1 = vec![1.0; seq.len()];
    let bm2 = vec![1.0; seq_pad.len()];
    let c1 = room.forward_two_round(&seq, &bm1, &cfg, false);
    let c2 = room.forward_two_round(&seq_pad, &bm2, &cfg, false);
    let map_idx = [2usize, 3, 4, 6, 7, 8];
    for (a, &b) in map_idx.iter().enumerate() {
        assert!((c1.h1[a] - c2.h1[b]).abs() < 1e-12);
        assert!((c1.h2[a] - c2.h2[b]).abs() < 1e-12);
    }

    // Unit-ball bound + exact 0-bit rollback & frozen-room isolation.
    let mut bank = DynamicResonanceBank::new(6, 31, ResonanceConfig::default());
    let mut r0 = ResonanceRoom3D::new(6);
    r0.admit(&[0, 1, 2], &[1.0; 6], &mut bank.rng, false);
    r0.frozen = true;
    r0.content_vocab.extend([0, 1, 2]);
    let snap_before = r0.bits_snapshot();
    bank.rooms.push(r0);
    // Add a conflicting sentence sharing token 0 with a second mutable room
    let mut r1 = ResonanceRoom3D::new(6);
    r1.admit(&[0, 1, 2], &[1.0; 6], &mut bank.rng, false);
    r1.content_vocab.extend([0, 1, 2]);
    r1.sents.push(0);
    bank.rooms.push(r1);
    let sents = vec![vec![0, 1, 2], vec![0, 3, 4], vec![3, 4, 5]];
    bank.cfg.forget_tol = 1e-9; // force rollback on tentative conflict
    bank.train(&sents, None);
    assert_eq!(bank.rooms[0].bits_snapshot(), snap_before, "frozen room mutated!");
    assert!(bank.rollbacks >= 1 || bank.rooms.len() >= 3);
    for room in &bank.rooms {
        for v in room.q.iter().chain(room.k.iter()) {
            assert!(norm3(*v) <= 1.0 + 1e-12, "escaped unit ball: {}", norm3(*v));
        }
    }
}

#[test]
fn resonance_two_round_echo_gradient_matches_finite_difference() {
    let cfg = ResonanceConfig {
        theta: 0.30,
        gate_theta: 0.82,
        gate_tau: 0.14,
        pos_margin: 0.90,
        ..Default::default()
    };
    let mut room = ResonanceRoom3D::new(5);
    // Deliberately pick non-boundary vectors so several positions lie strictly inside (0.30, 0.80)
    // transistor ramp (verifying gate chain rule) and include repeated token ID `1`.
    room.q = vec![
        [0.45, 0.20, 0.10],
        [0.50, 0.35, -0.15],
        [0.30, -0.25, 0.40],
        [0.60, 0.15, 0.25],
        [0.0; 3],
    ];
    room.k = vec![
        [0.40, 0.30, -0.10],
        [0.55, 0.10, 0.20],
        [0.25, 0.45, 0.15],
        [0.35, 0.25, 0.35],
        [0.0; 3],
    ];
    let ids = [0usize, 1, 2, 1, 3];
    let bm = [1.0, 1.0, 0.8, 1.0, 1.0];
    let w1 = [0.7, -0.4, 0.5, 0.9, -0.3];
    let w2 = [1.1, 0.8, -0.6, 0.4, 1.3];

    let eval_loss = |rm: &ResonanceRoom3D| -> f64 {
        let c = rm.forward_two_round(&ids, &bm, &cfg, false);
        let mut l = 0.0;
        for j in 0..ids.len() {
            l += w1[j] * c.s1[j] + 0.5 * c.s1[j] * c.s1[j] * 0.2
                + w2[j] * c.s2[j] + 0.5 * c.s2[j] * c.s2[j] * 0.3;
        }
        l
    };

    let c0 = room.forward_two_round(&ids, &bm, &cfg, false);
    assert!(
        c0.g.iter().any(|&v| v == 0.0)
            && c0.dg.iter().any(|&d| d > 0.0)
            && c0.g.iter().any(|&v| v == 1.0),
        "test fixture must exercise off/ramp/saturated regions of transistor, got s1={:?}",
        c0.s1
    );
    let ds1: Vec<f64> = (0..ids.len()).map(|j| w1[j] + 0.2 * c0.s1[j]).collect();
    let ds2: Vec<f64> = (0..ids.len()).map(|j| w2[j] + 0.3 * c0.s2[j]).collect();
    let mut gq = BTreeMap::new();
    let mut gk = BTreeMap::new();
    room.backward_two_round(&ids, &bm, &c0, &ds1, &ds2, false, &mut gq, &mut gk);

    let eps = 1e-6;
    let mut max_err = 0.0_f64;
    for tok in 0..5 {
        for d in 0..3 {
            let mut rp = room.clone();
            let mut rm = room.clone();
            rp.q[tok][d] += eps;
            rm.q[tok][d] -= eps;
            let fd = (eval_loss(&rp) - eval_loss(&rm)) / (2.0 * eps);
            let an = gq.get(&tok).copied().unwrap_or([0.0; 3])[d];
            max_err = max_err.max((fd - an).abs());

            let mut rp = room.clone();
            let mut rm = room.clone();
            rp.k[tok][d] += eps;
            rm.k[tok][d] -= eps;
            let fd_k = (eval_loss(&rp) - eval_loss(&rm)) / (2.0 * eps);
            let an_k = gk.get(&tok).copied().unwrap_or([0.0; 3])[d];
            max_err = max_err.max((fd_k - an_k).abs());
        }
    }
    assert!(max_err < 1e-6, "2-round finite-diff max_err={max_err}");
}

#[test]
fn resonance_vs_qk_room_3x6_b64_head_to_head() {
    let cases: Vec<(&str, Vec<Vec<&str>>)> = vec![
        (
            "two_pools_branch_a",
            vec![vec!["小雀", "在", "圆", "池", "边"], vec!["圆", "池", "踏板", "降", "了"]],
        ),
        (
            "order_hanxin",
            vec![
                vec!["刘邦", "封", "韩信", "大将军"],
                vec!["项羽", "封", "刘邦", "汉王"],
                vec!["朱元璋", "封", "徐达", "大将军"],
                vec!["李世民", "封", "秦琼", "大将军"],
            ],
        ),
        (
            "duty_2x2",
            vec![
                vec!["小明", "按下", "开关", "红灯", "亮", "了"],
                vec!["小芳", "按下", "开关", "绿灯", "亮", "了"],
                vec!["小芳", "关掉", "开关", "绿灯", "灭", "了"],
                vec!["小明", "关掉", "开关", "红灯", "灭", "了"],
            ],
        ),
    ];

    let mut qk_rank1_count = 0usize;
    let mut res_rank_ge2_count = 0usize;
    let mut res_asym_total = 0usize;
    let mut qk_asym_total = 0usize;
    for (name, raw_clauses) in &cases {
        let clauses: Vec<Vec<String>> = raw_clauses
            .iter()
            .map(|c| c.iter().map(|s| (*s).to_owned()).collect())
            .collect();
        let (qk_rq, qk_rk, qk_s10, qk_asym, qk_tot) = eval_qk_room_stats(&clauses, 31);
        if qk_rq <= 1 { qk_rank1_count += 1; }
        qk_asym_total += qk_asym;

        let mut vb = OpenVocab::default();
        let sents: Vec<Vec<usize>> = raw_clauses.iter().map(|c| vb.encode_add(c)).collect();
        let cfg = ResonanceConfig {
            use_swap_neg: true,
            settle_epochs: 180,
            max_rooms: 1, // single 3D room head-to-head against single QkRoom3x6
            ..Default::default()
        };
        let mut bank = DynamicResonanceBank::new(vb.len(), 31, cfg);
        bank.train(&sents, None);
        let rm = &bank.rooms[0];
        let (rr_q, s_q) = singular_values_3d(&rm.q);
        let (rr_k, _) = singular_values_3d(&rm.k);
        let rr_s10 = if s_q[0] > 1e-9 { s_q[1] / s_q[0] } else { 0.0 };
        let (mut r_asym, mut r_tot) = (0usize, 0usize);
        for i in 0..vb.len() {
            for j in (i + 1)..vb.len() {
                r_tot += 1;
                if (dot3(rm.q[i], rm.k[j]) - dot3(rm.q[j], rm.k[i])).abs() > 0.05 {
                    r_asym += 1;
                }
            }
        }
        if rr_q >= 2 { res_rank_ge2_count += 1; }
        res_asym_total += r_asym;
        println!(
            "[B64 A/B {name}] QkRoom3x6: rank=({qk_rq},{qk_rk}) s1/s0={qk_s10:.3} asym={qk_asym}/{qk_tot} | \
             Resonance3D: rank=({rr_q},{rr_k}) s1/s0={rr_s10:.3} asym={r_asym}/{r_tot}"
        );
    }
    assert_eq!(qk_rank1_count, cases.len(), "expected QkRoom3x6 P# rank-1 baseline (B64)");
    assert_eq!(res_rank_ge2_count, cases.len(), "Resonance3D must avoid rank-1 collapse");
    assert!(res_asym_total > qk_asym_total, "Resonance3D must preserve directional asymmetry");
}

#[test]
fn resonance_controlled_probes_echo1_vs_echo2_and_exempt_vs_mute() {
    let seeds = [31u64, 57, 101];

    // A1: Polysemy
    let poly = [
        "苹果 很 甜 的", "橘子 很 甜 的", "梨子 很 脆 的", "香蕉 很 甜 的", "苹果 很 脆 的", "西瓜 很 甜 的",
        "苹果 手机 很 贵 的", "华为 手机 很 贵 的", "小米 手机 很 贵 的",
        "苹果 电脑 很 贵 的", "华为 电脑 很 贵 的", "苹果 手机 好用 的",
    ];
    let mut a1_ok = 0;
    for seed in seeds {
        let mut vb = OpenVocab::default();
        let sents: Vec<Vec<usize>> = poly.iter().map(|s| vb.encode_add(&s.split_whitespace().collect::<Vec<_>>())).collect();
        let cfg = ResonanceConfig { settle_epochs: 180, forget_tol: 0.25, l1: 0.02, ..Default::default() };
        let mut bank = DynamicResonanceBank::new(vb.len(), seed, cfg);
        bank.train(&sents, None);
        let (ef, _) = bank.energy(&vb.encode_existing(&["苹果", "很", "甜", "的"]), true, false);
        let (et, _) = bank.energy(&vb.encode_existing(&["苹果", "手机", "很", "贵", "的"]), true, false);
        let (ew, _) = bank.energy(&vb.encode_existing(&["香蕉", "很", "贵", "的"]), true, false);
        if ef > ew && et > ew { a1_ok += 1; }
        println!("[A1 polysemy seed={seed}] K={} rb={} fruit={ef:.2} tech={et:.2} wrong={ew:.2}", bank.rooms.len(), bank.rollbacks);
    }
    assert_eq!(a1_ok, 3);

    // A2: Word order (directed vs unordered control)
    let order = [
        "刘邦 封 韩信 大将军", "项羽 封 刘邦 汉王",
        "朱元璋 封 徐达 大将军", "李世民 封 秦琼 大将军",
        "刘邦 派 萧何 留守", "韩信 攻打 齐国 成功",
    ];
    for unordered in [false, true] {
        let mut wins = 0;
        let mut summary = Vec::new();
        for seed in seeds {
            let mut vb = OpenVocab::default();
            let sents: Vec<Vec<usize>> = order.iter().map(|s| vb.encode_add(&s.split_whitespace().collect::<Vec<_>>())).collect();
            let cfg = ResonanceConfig { unordered, use_swap_neg: true, settle_epochs: 200, ..Default::default() };
            let mut bank = DynamicResonanceBank::new(vb.len(), seed, cfg);
            bank.train(&sents, None);
            let (et, _) = bank.energy(&vb.encode_existing(&["刘邦", "封", "韩信", "大将军"]), true, false);
            let (es, _) = bank.energy(&vb.encode_existing(&["韩信", "封", "刘邦", "大将军"]), true, false);
            let (em, _) = bank.energy(&vb.encode_existing(&["项羽", "封", "韩信", "汉王"]), true, false);
            if et > es + 1e-3 { wins += 1; }
            if unordered { assert!((et - es).abs() < 1e-12); }
            summary.push(format!("({et:.2}/{es:.2}/{em:.2})"));
        }
        println!("[A2 order unordered={unordered}] wins={wins}/3 true/swap/mix={}", summary.join(" "));
        if !unordered { assert_eq!(wins, 3); }
    }

    // A3: Zero-cooccurrence bridge
    let bridge = [
        "冬天 天气 冷 穿上 外套", "外面 觉得 冷 穿上 外套", "大风 吹来 冷 穿上 厚衣",
        "小明 直 打哆嗦 穿上 外套", "小红 冻得 打哆嗦 穿上 外套", "小东 冻得 打哆嗦 穿上 厚衣",
        "夏天 天气 热 脱下 外套", "外面 觉得 热 脱下 外套", "烈日 晒着 热 脱下 厚衣",
        "小芳 直 冒汗 脱下 外套", "小兰 晒得 冒汗 脱下 外套", "小刚 跑得 冒汗 脱下 厚衣",
    ];
    assert!(!bridge.iter().any(|s| s.contains('冷') && s.contains("打哆嗦")));
    assert!(!bridge.iter().any(|s| s.contains('热') && s.contains("冒汗")));
    for seed in seeds {
        let mut vb = OpenVocab::default();
        let sents: Vec<Vec<usize>> = bridge.iter().map(|s| vb.encode_add(&s.split_whitespace().collect::<Vec<_>>())).collect();
        let cfg = ResonanceConfig { settle_epochs: 180, ..Default::default() };
        let mut bank = DynamicResonanceBank::new(vb.len(), seed, cfg);
        bank.train(&sents, None);
        let id_cold = vb.get("冷").unwrap();
        let id_shiv = vb.get("打哆嗦").unwrap();
        let id_hot = vb.get("热").unwrap();
        let id_sw = vb.get("冒汗").unwrap();
        let rc = (0..bank.rooms.len()).max_by(|&a, &b| norm3(bank.rooms[a].q[id_cold]).total_cmp(&norm3(bank.rooms[b].q[id_cold]))).unwrap();
        let rs = (0..bank.rooms.len()).max_by(|&a, &b| norm3(bank.rooms[a].q[id_shiv]).total_cmp(&norm3(bank.rooms[b].q[id_shiv]))).unwrap();
        let rh = (0..bank.rooms.len()).max_by(|&a, &b| norm3(bank.rooms[a].q[id_hot]).total_cmp(&norm3(bank.rooms[b].q[id_hot]))).unwrap();
        let c1 = cos3(bank.rooms[rc].q[id_cold], bank.rooms[rc].q[id_shiv]);
        let c2 = cos3(bank.rooms[rh].q[id_hot], bank.rooms[rh].q[id_sw]);
        let (eo1, _) = bank.energy(&vb.encode_existing(&["冬天", "天气", "打哆嗦", "穿上", "外套"]), false, false);
        let (eb1, _) = bank.energy(&vb.encode_existing(&["冬天", "天气", "打哆嗦", "脱下", "外套"]), false, false);
        let (eo2, _) = bank.energy(&vb.encode_existing(&["夏天", "天气", "冒汗", "脱下", "外套"]), false, false);
        let (eb2, _) = bank.energy(&vb.encode_existing(&["夏天", "天气", "冒汗", "穿上", "外套"]), false, false);
        println!(
            "[A3 bridge seed={seed}] K={} rc={rc} rs={rs} rh={rh} cos(冷,哆嗦)={c1:+.3} cos(热,冒汗)={c2:+.3} unseen=({eo1:.2}/{eb1:.2}, {eo2:.2}/{eb2:.2})",
            bank.rooms.len()
        );
    }

    // A4: High-freq switch ('不/没') vs high-freq filler ('的/了'): exempt vs hard_mute
    let neg = [
        "小明 很 开心 笑 了 的", "小红 很 开心 笑 了 的", "小东 很 开心 跳 了 的", "小芳 很 开心 跳 了 的",
        "小明 不 开心 哭 了 的", "小红 不 开心 哭 了 的", "小东 没 开心 哭 了 的", "小芳 没 开心 哭 了 的",
        "小明 浇水 吊兰 绿 了 的", "小红 浇水 吊兰 绿 了 的",
        "小明 没 浇水 吊兰 蔫 了 的", "小红 不 浇水 吊兰 蔫 了 的",
    ];
    for hard in [false, true] {
        let mut s = Vec::new();
        for seed in seeds {
            let mut vb = OpenVocab::default();
            let sents: Vec<Vec<usize>> = neg.iter().map(|l| vb.encode_add(&l.split_whitespace().collect::<Vec<_>>())).collect();
            let cfg = ResonanceConfig { hard_mute_fillers: hard, settle_epochs: 180, l1: 0.02, ..Default::default() };
            let mut bank = DynamicResonanceBank::new(vb.len(), seed, cfg);
            bank.train(&sents, None);
            let (ep, _) = bank.energy(&vb.encode_existing(&["小明", "不", "开心", "哭", "了", "的"]), true, false);
            let (ec, _) = bank.energy(&vb.encode_existing(&["小明", "不", "开心", "笑", "了", "的"]), true, false);
            let (eup, _) = bank.energy(&vb.encode_existing(&["小东", "没", "浇水", "吊兰", "蔫", "了", "的"]), false, false);
            let (euc, _) = bank.energy(&vb.encode_existing(&["小东", "没", "浇水", "吊兰", "绿", "了", "的"]), false, false);
            if seed == 31 && !hard {
                let ids = vb.encode_existing(&["小明", "不", "开心", "哭", "了", "的"]);
                let (hs, delta) = bank.leave_one_out(&ids, true, false);
                let dec_bu: f64 = delta[1].iter().sum();
                let dec_le: f64 = delta[4].iter().sum();
                let dec_de: f64 = delta[5].iter().sum();
                println!("[A4 exempt seed=31 e2] H={hs:.2?} dec(不)={dec_bu:.2} dec(了)={dec_le:.2} dec(的)={dec_de:.2}");
            }
            s.push(format!("(e2 {ep:.2}/{ec:.2}, un {eup:.2}/{euc:.2})"));
        }
        println!("[A4 neg hard_mute={hard}] {}", s.join(" "));
    }

    // A5: Duty 2x2: echo1-trained vs echo2-trained
    let duty = [
        "小明 按下 开关 红灯 亮 了", "小芳 按下 开关 绿灯 亮 了",
        "小芳 关掉 开关 绿灯 灭 了", "小明 关掉 开关 红灯 灭 了",
        "小东 按下 开关 红灯 亮 了", "小兰 按下 开关 绿灯 亮 了",
        "小兰 关掉 开关 绿灯 灭 了", "小东 关掉 开关 红灯 灭 了",
    ];
    for train_echo2 in [false, true] {
        let mut s = Vec::new();
        for seed in seeds {
            let mut vb = OpenVocab::default();
            let sents: Vec<Vec<usize>> = duty.iter().map(|l| vb.encode_add(&l.split_whitespace().collect::<Vec<_>>())).collect();
            let cfg = ResonanceConfig { train_echo2, settle_epochs: 200, ..Default::default() };
            let mut bank = DynamicResonanceBank::new(vb.len(), seed, cfg);
            bank.train(&sents, None);
            let (e2_ok, _) = bank.energy(&vb.encode_existing(&["小明", "按下", "开关", "红灯", "亮", "了"]), true, false);
            let (e2_bd, _) = bank.energy(&vb.encode_existing(&["小明", "按下", "开关", "红灯", "灭", "了"]), true, false);
            let (eu_ok, _) = bank.energy(&vb.encode_existing(&["小兰", "按下", "开关", "红灯", "亮", "了"]), true, false);
            let (eu_bd, _) = bank.energy(&vb.encode_existing(&["小兰", "按下", "开关", "红灯", "灭", "了"]), true, false);
            s.push(format!("(K{} ok/bd={e2_ok:.2}/{e2_bd:.2}, un={eu_ok:.2}/{eu_bd:.2})", bank.rooms.len()));
        }
        println!("[A5 duty train_echo2={train_echo2}] {}", s.join(" "));
    }
}

#[test]
fn resonance_real_grade1_passages_and_zero_label_qk_second() {
    let primer_train = load_tsv_pairs("data/grade1_qa/primer/read.tsv");
    let primer_check = load_tsv_pairs("data/grade1_qa/primer/check_read.tsv");
    let g1_train = load_tsv_pairs("data/grade1_qa/read.tsv");
    let life_train = load_tsv_pairs("data/grade1_qa/life/read.tsv");

    // B1: primer (strictly trained on 12 primer_train passages)
    let p_bodies: Vec<String> = primer_train.iter().map(|(_, b)| b.clone()).collect();
    let lex_p = build_unsupervised_lexicon(&p_bodies, 3, 1.2, 120);
    let mut vb_p = OpenVocab::default();
    let mut p_sents = Vec::new();
    let mut p_titles = Vec::new();
    for (t, b) in &primer_train {
        for toks in segment_sentences(b, &lex_p) {
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            p_sents.push(vb_p.encode_add(&refs));
            p_titles.push(t.clone());
        }
    }
    let cfg_p = ResonanceConfig { theta: 0.70, gate_theta: 0.70, gate_tau: 0.25, max_rooms: 12, settle_epochs: 140, ..Default::default() };
    let mut mp = DynamicResonanceBank::new(vb_p.len(), 31, cfg_p);
    mp.train(&p_sents, None);
    println!("[B1 primer] K={} rb={} sents={} V={}", mp.rooms.len(), mp.rollbacks, p_sents.len(), vb_p.len());
    for (r, rm) in mp.rooms.iter().enumerate() {
        let mut cnt: BTreeMap<String, usize> = BTreeMap::new();
        for &si in &rm.sents {
            let suf: String = p_titles[si].chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
            *cnt.entry(suf).or_insert(0) += 1;
        }
        let (rk, _) = singular_values_3d(&rm.q);
        println!("  R{r} ({} sents, rank={rk}): {cnt:?}", rm.sents.len());
    }

    // B3: Zero-QA-label FFN-first -> QK-second retrieval on primer train & held-out check
    let check_keys: Vec<String> = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/grade1_qa/primer/check_key.tsv"),
    )
    .expect("read check_key")
    .lines()
    .filter(|l| !l.trim().is_empty())
    .map(|l| l.split('\t').last().unwrap_or("").to_owned())
    .collect();
    for (name, passages, q_rel, use_keys) in [
        ("primer/train", &primer_train, "data/grade1_qa/primer/train.tsv", false),
        ("primer/check", &primer_check, "data/grade1_qa/primer/check.tsv", true),
    ] {
        let p_map: BTreeMap<&str, &str> = passages.iter().map(|(t, b)| (t.as_str(), b.as_str())).collect();
        let q_data = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(q_rel)).expect("read q");
        let (mut ok, mut tot, mut pruned, mut total_p) = (0usize, 0usize, 0usize, 0usize);
        for (qi, ln) in q_data.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let parts: Vec<&str> = ln.split('\t').collect();
            if parts.len() < 2 { continue; }
            let (title, q) = (parts[0], parts[1]);
            let gold = if !use_keys && parts.len() >= 3 { parts[2] } else { check_keys.get(qi).map(String::as_str).unwrap_or("") };
            let Some(&body) = p_map.get(title) else { continue; };
            let raw_sents: Vec<String> = split_punct_clauses(body, &['。', '！', '？']).into_iter().map(|s| format!("{s}。")).collect();
            let q_seg = segment_sentences(q, &lex_p);
            let q_ids = q_seg.first().map(|ts| {
                let refs: Vec<&str> = ts.iter().map(String::as_str).collect();
                vb_p.encode_existing(&refs)
            }).unwrap_or_default();
            if q_ids.is_empty() { continue; }
            let (hq, sq) = mp.forward_with_mask(&q_ids, None, true, false);
            let mut q_rooms: Vec<usize> = (0..mp.rooms.len()).filter(|&r| hq[r].iter().sum::<f64>() > 1e-4).collect();
            if q_rooms.is_empty() {
                if let Some(best_r) = (0..mp.rooms.len()).max_by(|&a, &b| sq[a].iter().sum::<f64>().total_cmp(&sq[b].iter().sum::<f64>())) {
                    q_rooms.push(best_r);
                }
            }
            let mut best = (f64::NEG_INFINITY, 0usize);
            for (si, rs) in raw_sents.iter().enumerate() {
                let s_seg = segment_sentences(rs, &lex_p);
                let s_ids = s_seg.first().map(|ts| {
                    let refs: Vec<&str> = ts.iter().map(String::as_str).collect();
                    vb_p.encode_existing(&refs)
                }).unwrap_or_default();
                let (hs, _) = mp.forward_with_mask(&s_ids, None, true, false);
                let all_p = mp.rooms.len() * q_ids.len() * s_ids.len();
                total_p += all_p;
                let (mut sc, mut used) = (0.0, 0usize);
                for &r in &q_rooms {
                    let act_s: Vec<usize> = (0..s_ids.len()).filter(|&j| hs[r][j] > 1e-4).collect();
                    used += q_ids.len() * act_s.len();
                    for &qi_w in &q_ids {
                        let qq = mp.rooms[r].qv(qi_w);
                        for &j in &act_s {
                            let kk = mp.rooms[r].kv(s_ids[j], false);
                            sc += relu2(dot3(qq, kk));
                        }
                    }
                }
                pruned += all_p.saturating_sub(used);
                if sc > best.0 { best = (sc, si); }
            }
            tot += 1;
            if raw_sents[best.1] == gold { ok += 1; }
        }
        println!("[B3 {name}] zero-label top-1={ok}/{tot} QK_pruned={pruned}/{total_p} ({:.1}%)", 100.0 * pruned as f64 / total_p.max(1) as f64);
    }

    // B2: grade1 16 isolated free-text passages (Wave-1 warmed strictly on 174 training sentences)
    //     Direct A/B: train_echo2=false vs train_echo2=true (short-sentence survival under echo=2!)
    let all_tr_bodies: Vec<String> = primer_train.iter().chain(&g1_train).chain(&life_train).map(|(_, b)| b.clone()).collect();
    let lex_g = build_unsupervised_lexicon(&all_tr_bodies, 3, 1.5, 180);
    let mut vb_g = OpenVocab::default();
    let mut g_sents = Vec::new();
    let mut g_toks = Vec::new();
    let mut warm_sents = Vec::new();
    for (_, b) in &g1_train {
        for toks in segment_sentences(b, &lex_g) {
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            let ids = vb_g.encode_add(&refs);
            g_sents.push(ids.clone());
            g_toks.push(toks);
            warm_sents.push(ids);
        }
    }
    for (_, b) in primer_train.iter().chain(&life_train) {
        for toks in segment_sentences(b, &lex_g) {
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            warm_sents.push(vb_g.encode_existing(&refs));
        }
    }
    for train_echo2 in [false, true] {
        let cfg_g = ResonanceConfig {
            train_echo2,
            theta: 0.70,
            gate_theta: 0.70,
            gate_tau: 0.25,
            max_rooms: 24,
            steps_per_sent: 25,
            settle_epochs: 100,
            ..Default::default()
        };
        let mut mg = DynamicResonanceBank::new(vb_g.len(), 31, cfg_g);
        mg.train(&g_sents, Some(&warm_sents));
        let (mut alive_e2, mut active_rt, mut total_rt) = (0usize, 0usize, 0usize);
        let mut imp_sum = vec![0.0_f64; vb_g.len()];
        let mut imp_cnt = vec![0usize; vb_g.len()];
        let mut water_e2 = 0.0_f64;
        for (ids, toks) in g_sents.iter().zip(&g_toks) {
            let (e2, _) = mg.energy(ids, true, false);
            if e2 > 1e-4 { alive_e2 += 1; }
            if toks.iter().any(|t| t.contains("水面")) && toks.iter().any(|t| t.contains("升")) {
                water_e2 = e2;
            }
            let (h, _) = mg.forward_with_mask(ids, None, true, false);
            for hr in &h {
                total_rt += hr.len();
                active_rt += hr.iter().filter(|&&v| v > 1e-4).count();
            }
            let (_, delta) = mg.leave_one_out(ids, true, false);
            for (i, &w) in ids.iter().enumerate() {
                imp_sum[w] += delta[i].iter().sum::<f64>();
                imp_cnt[w] += 1;
            }
        }
        let mean_imp = |word: &str| -> String {
            vb_g.get(word)
                .filter(|&w| imp_cnt[w] > 0)
                .map_or("-".into(), |w| format!("{:.2}(b={:.1})", imp_sum[w] / imp_cnt[w] as f64, mg.base_b[w]))
        };
        println!(
            "[B2 G1 train_echo2={train_echo2}] K={} rb={} alive_e2={alive_e2}/{} water_rise_e2={water_e2:.2} \
             active_rt={active_rt}/{total_rt} ({:.1}%) | LOO: 了={} 的={} 一={} 里={} 水={} 看={} 不={}",
            mg.rooms.len(),
            mg.rollbacks,
            g_sents.len(),
            100.0 * active_rt as f64 / total_rt.max(1) as f64,
            mean_imp("了"),
            mean_imp("的"),
            mean_imp("一"),
            mean_imp("里"),
            mean_imp("水"),
            mean_imp("看"),
            mean_imp("不"),
        );
        if train_echo2 {
            assert!(alive_e2 >= 75, "2-round echo training should keep most short sentences alive under echo=2, got {alive_e2}/{}", g_sents.len());
        }
    }
}

#[test]
fn resonance_filler_recruitment_regression() {
    let primer_train = load_tsv_pairs("data/grade1_qa/primer/read.tsv");
    let g1_train = load_tsv_pairs("data/grade1_qa/read.tsv");
    let life_train = load_tsv_pairs("data/grade1_qa/life/read.tsv");
    let all_tr_bodies: Vec<String> = primer_train
        .iter()
        .chain(&g1_train)
        .chain(&life_train)
        .map(|(_, b)| b.clone())
        .collect();
    let lex_g = build_unsupervised_lexicon(&all_tr_bodies, 3, 1.5, 180);
    let mut vb_g = OpenVocab::default();
    let mut g_sents = Vec::new();
    let mut g_toks = Vec::new();
    let mut warm_sents = Vec::new();
    for (_, b) in &g1_train {
        for toks in segment_sentences(b, &lex_g) {
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            let ids = vb_g.encode_add(&refs);
            g_sents.push(ids.clone());
            g_toks.push(toks);
            warm_sents.push(ids);
        }
    }
    for (_, b) in primer_train.iter().chain(&life_train) {
        for toks in segment_sentences(b, &lex_g) {
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            warm_sents.push(vb_g.encode_existing(&refs));
        }
    }

    // A4b: Stress test where polarity switch `不` is genuinely high-frequency (12/24 sentences,
    // high b_w > 1.0) right alongside ubiquitous fillers `了`/`的` (24/24 sentences).
    let neg_stress = [
        "小明 很 开心 笑 了 的", "小红 很 开心 笑 了 的",
        "小明 不 开心 哭 了 的", "小红 不 开心 哭 了 的",
        "小东 很 喜欢 留 了 的", "小兰 很 喜欢 留 了 的",
        "小东 不 喜欢 走 了 的", "小兰 不 喜欢 走 了 的",
        "小芳 很 勇敢 进 了 的", "小刚 很 勇敢 进 了 的",
        "小芳 不 勇敢 退 了 的", "小刚 不 勇敢 退 了 的",
        "花儿 很 饱满 挺 了 的", "树叶 很 饱满 挺 了 的",
        "花儿 不 饱满 蔫 了 的", "树叶 不 饱满 蔫 了 的",
        "大门 很 结实 稳 了 的", "木桥 很 结实 稳 了 的",
        "大门 不 结实 晃 了 的", "木桥 不 结实 晃 了 的",
        "天气 很 暖和 暖 了 的", "屋子 很 暖和 暖 了 的",
        "天气 不 暖和 凉 了 的", "屋子 不 暖和 凉 了 的",
    ];
    let duty = [
        "小明 按下 开关 红灯 亮 了", "小芳 按下 开关 绿灯 亮 了",
        "小芳 关掉 开关 绿灯 灭 了", "小明 关掉 开关 红灯 灭 了",
        "小东 按下 开关 红灯 亮 了", "小兰 按下 开关 绿灯 亮 了",
        "小兰 关掉 开关 绿灯 灭 了", "小东 关掉 开关 红灯 灭 了",
    ];
    let order = [
        "刘邦 封 韩信 大将军", "项羽 封 刘邦 汉王",
        "朱元璋 封 徐达 大将军", "李世民 封 秦琼 大将军",
        "刘邦 派 萧何 留守", "韩信 攻打 齐国 成功",
    ];

    let bridge = [
        "冬天 天气 冷 穿上 外套", "外面 觉得 冷 穿上 外套", "大风 吹来 冷 穿上 厚衣",
        "小明 直 打哆嗦 穿上 外套", "小红 冻得 打哆嗦 穿上 外套", "小东 冻得 打哆嗦 穿上 厚衣",
        "夏天 天气 热 脱下 外套", "外面 觉得 热 脱下 外套", "烈日 晒着 热 脱下 厚衣",
        "小芳 直 冒汗 脱下 外套", "小兰 晒得 冒汗 脱下 外套", "小刚 跑得 冒汗 脱下 厚衣",
    ];

    let seeds = [31u64, 57, 101];
    let arms = [
        ("z0.00", false, 0.0_f64),
        ("z0.20", false, 0.20_f64),
        ("r0+z0.20", true, 0.20_f64),
    ];
    let rm_cnt = |bank: &DynamicResonanceBank, vb: &OpenVocab, w: &str| -> usize {
        vb.get(w).map_or(0, |id| {
            bank.rooms
                .iter()
                .filter(|rm| norm3(rm.qv(id)) > 1e-12 || norm3(rm.kv(id, false)) > 1e-12)
                .count()
        })
    };

    println!("=== B2 G1 3-seed check (16 passages, 85 sents, in-room negatives) ===");
    let mut b2_hi = [0.0; 3];
    let mut b2_le = [0.0; 3];
    let mut b2_de = [0.0; 3];
    let mut b2_lo = [0.0; 3];
    let mut b2_rm_le = [0usize; 3];
    for (ai, &(name, use_r0, z_anti)) in arms.iter().enumerate() {
        let mut sum_w = [0.0_f64; 7];
        let mut sum_hi = 0.0;
        let mut sum_lo = 0.0;
        let mut sum_alive = 0usize;
        let mut sum_wtr = 0.0;
        let mut sum_prom = 0usize;
        let mut r0_v = 0usize;
        let mut per_seed = Vec::new();
        for &seed in &seeds {
            let cfg = ResonanceConfig {
                use_r0_sponge: use_r0,
                z_anti,
                steps_per_sent: 25,
                settle_epochs: 100,
                ..Default::default()
            };
            let mut mg = DynamicResonanceBank::new(vb_g.len(), seed, cfg);
            mg.train(&g_sents, Some(&warm_sents));
            r0_v = mg.r0_vocab.len();
            sum_prom += mg.promotions;
            b2_rm_le[ai] += rm_cnt(&mg, &vb_g, "了");
            if use_r0 {
                // Verify strict 0-bit isolation of non-promoted R0 tokens and unit-ball R0 storage.
                for &w in &mg.r0_vocab {
                    assert!(norm3(mg.r0_room.qv(w)) > 0.0 && norm3(mg.r0_room.qv(w)) <= 1.0 + 1e-12);
                    assert!(norm3(mg.r0_room.kv(w, false)) <= 1.0 + 1e-12);
                    for rm in &mg.rooms {
                        if !rm.promoted.contains(&w) {
                            assert_eq!(rm.qv(w).map(f64::to_bits), [0; 3]);
                            assert_eq!(rm.kv(w, false).map(f64::to_bits), [0; 3]);
                        }
                    }
                }
            }
            let (mut alive, mut water_e2) = (0usize, 0.0);
            let mut imp_s = vec![0.0; vb_g.len()];
            let mut imp_c = vec![0usize; vb_g.len()];
            for (ids, toks) in g_sents.iter().zip(&g_toks) {
                let (e2, _) = mg.energy(ids, true, false);
                if e2 > 1e-4 { alive += 1; }
                if toks.iter().any(|t| t.contains("水面")) && toks.iter().any(|t| t.contains("升")) {
                    water_e2 = e2;
                }
                let (_, delta) = mg.leave_one_out(ids, true, false);
                for (i, &w) in ids.iter().enumerate() {
                    imp_s[w] += delta[i].iter().sum::<f64>();
                    imp_c[w] += 1;
                }
            }
            assert!(alive >= 75, "{name} seed={seed} alive={alive}/85");
            let mi = |w: &str| {
                vb_g.get(w).filter(|&i| imp_c[i] > 0).map_or(0.0, |i| imp_s[i] / imp_c[i] as f64)
            };
            let vals = [mi("了"), mi("的"), mi("一"), mi("里"), mi("水"), mi("看"), mi("不")];
            for k in 0..7 { sum_w[k] += vals[k]; }
            let (mut hi_s, mut hi_c, mut lo_s, mut lo_c) = (0.0, 0usize, 0.0, 0usize);
            for w in 0..vb_g.len() {
                if imp_c[w] == 0 { continue; }
                if mg.base_b[w] >= 1.5 { hi_s += imp_s[w]; hi_c += imp_c[w]; }
                else if mg.base_b[w] <= 0.1 { lo_s += imp_s[w]; lo_c += imp_c[w]; }
            }
            let hi_m = hi_s / hi_c.max(1) as f64;
            let lo_m = lo_s / lo_c.max(1) as f64;
            sum_hi += hi_m;
            sum_lo += lo_m;
            sum_alive += alive;
            sum_wtr += water_e2;
            per_seed.push(format!("s{seed}(了={:.2},的={:.2},水={:.2},不={:.2},hi={hi_m:.2})", vals[0], vals[1], vals[4], vals[6]));
        }
        let m = seeds.len() as f64;
        b2_le[ai] = sum_w[0] / m;
        b2_de[ai] = sum_w[1] / m;
        b2_hi[ai] = sum_hi / m;
        b2_lo[ai] = sum_lo / m;
        println!(
            "  {name:<8} r0={r0_v} pr={:.1} rm(了)={:.1} alive={:.1}/85 wtr={:.2} | 了={:.2} 的={:.2} 一={:.2} 里={:.2} | 水={:.2} 看={:.2} 不={:.2} | hi_b={:.2} lo_b={:.2}",
            sum_prom as f64 / m, b2_rm_le[ai] as f64 / m, sum_alive as f64 / m, sum_wtr / m,
            sum_w[0] / m, sum_w[1] / m, sum_w[2] / m, sum_w[3] / m,
            sum_w[4] / m, sum_w[5] / m, sum_w[6] / m,
            b2_hi[ai], b2_lo[ai],
        );
        println!("    {}", per_seed.join(" "));
    }
    assert!(b2_hi[2] < b2_hi[1] && b2_hi[1] < b2_hi[0], "hi_b must drop z0 -> z0.20 -> r0+z0.20: {:?}", b2_hi);
    assert!(b2_le[2] < b2_le[1] && b2_le[1] < b2_le[0] && b2_de[2] < b2_de[1] && b2_de[1] < b2_de[0]);
    assert!(b2_rm_le[2] * 3 < b2_rm_le[1], "R0 sponge must sharply cut `了` room copies: {:?}", b2_rm_le);
    assert!(b2_lo[2] > 10.0 * b2_hi[2], "rare content words must stay >10x above high-b fillers");

    println!("=== A4b + A2 + A3 + A5 3-seed check ===");
    let mut a4_le = [0.0; 3];
    let mut a4_de = [0.0; 3];
    for (ai, &(name, use_r0, z_anti)) in arms.iter().enumerate() {
        let (mut neg_ok, mut un_ok, mut drop_bu_ok, mut drop_le_ok, mut rm_le) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut d_bu, mut d_le, mut d_de, mut d1_bu, mut d1_le) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut ord_ok, mut duty_un_ok, mut a3_un_ok) = (0usize, 0usize, 0usize);
        for &seed in &seeds {
            let base_cfg = ResonanceConfig { use_r0_sponge: use_r0, z_anti, ..Default::default() };
            let mut vb = OpenVocab::default();
            let sents: Vec<Vec<usize>> = neg_stress.iter().map(|l| vb.encode_add(&l.split_whitespace().collect::<Vec<_>>())).collect();
            let mut m = DynamicResonanceBank::new(vb.len(), seed, ResonanceConfig { settle_epochs: 160, l1: 0.02, ..base_cfg });
            m.train(&sents, None);
            rm_le += rm_cnt(&m, &vb, "了");
            let pairs = [
                (["小明", "不", "开心", "哭", "了", "的"], ["小明", "不", "开心", "笑", "了", "的"]),
                (["小东", "不", "喜欢", "走", "了", "的"], ["小东", "不", "喜欢", "留", "了", "的"]),
                (["小芳", "不", "勇敢", "退", "了", "的"], ["小芳", "不", "勇敢", "进", "了", "的"]),
                (["花儿", "不", "饱满", "蔫", "了", "的"], ["花儿", "不", "饱满", "挺", "了", "的"]),
                (["大门", "不", "结实", "晃", "了", "的"], ["大门", "不", "结实", "稳", "了", "的"]),
                (["天气", "不", "暖和", "凉", "了", "的"], ["天气", "不", "暖和", "暖", "了", "的"]),
            ];
            for (ok_t, bd_t) in &pairs {
                let ids = vb.encode_existing(ok_t);
                let bd_ids = vb.encode_existing(bd_t);
                if m.energy(&ids, true, false).0 > m.energy(&bd_ids, true, false).0 + 1e-4 { neg_ok += 1; }
                let (_, delta) = m.leave_one_out(&ids, true, false);
                d_bu += delta[1].iter().sum::<f64>();
                d_le += delta[4].iter().sum::<f64>();
                d_de += delta[5].iter().sum::<f64>();
                let (_, d1) = m.leave_one_out(&ids, false, false);
                d1_bu += d1[1].iter().sum::<f64>();
                d1_le += d1[4].iter().sum::<f64>();
                let mut ok_nb = ids.clone(); ok_nb.remove(1);
                let mut bd_nb = bd_ids.clone(); bd_nb.remove(1);
                if m.energy(&ok_nb, true, false).0 > m.energy(&bd_nb, true, false).0 + 1e-4 { drop_bu_ok += 1; }
                let mut ok_nl = ids; ok_nl.remove(4);
                let mut bd_nl = bd_ids; bd_nl.remove(4);
                if m.energy(&ok_nl, true, false).0 > m.energy(&bd_nl, true, false).0 + 1e-4 { drop_le_ok += 1; }
            }
            let ep = m.energy(&vb.encode_existing(&["小东", "不", "开心", "哭", "了", "的"]), false, false).0;
            let eb = m.energy(&vb.encode_existing(&["小东", "不", "开心", "笑", "了", "的"]), false, false).0;
            if ep > eb + 1e-4 { un_ok += 1; }

            let mut vbo = OpenVocab::default();
            let so: Vec<Vec<usize>> = order.iter().map(|l| vbo.encode_add(&l.split_whitespace().collect::<Vec<_>>())).collect();
            let mut mo = DynamicResonanceBank::new(vbo.len(), seed, ResonanceConfig { use_swap_neg: true, settle_epochs: 180, ..base_cfg });
            mo.train(&so, None);
            if mo.energy(&vbo.encode_existing(&["刘邦", "封", "韩信", "大将军"]), true, false).0
                > mo.energy(&vbo.encode_existing(&["韩信", "封", "刘邦", "大将军"]), true, false).0 + 1e-4
            { ord_ok += 1; }

            let mut vbb = OpenVocab::default();
            let sb: Vec<Vec<usize>> = bridge.iter().map(|l| vbb.encode_add(&l.split_whitespace().collect::<Vec<_>>())).collect();
            let mut mb = DynamicResonanceBank::new(vbb.len(), seed, ResonanceConfig { settle_epochs: 180, ..base_cfg });
            mb.train(&sb, None);
            if mb.energy(&vbb.encode_existing(&["冬天", "天气", "打哆嗦", "穿上", "外套"]), false, false).0
                > mb.energy(&vbb.encode_existing(&["冬天", "天气", "打哆嗦", "脱下", "外套"]), false, false).0 + 1e-4
            { a3_un_ok += 1; }
            if mb.energy(&vbb.encode_existing(&["夏天", "天气", "冒汗", "脱下", "外套"]), false, false).0
                > mb.energy(&vbb.encode_existing(&["夏天", "天气", "冒汗", "穿上", "外套"]), false, false).0 + 1e-4
            { a3_un_ok += 1; }

            let mut vbd = OpenVocab::default();
            let sd: Vec<Vec<usize>> = duty.iter().map(|l| vbd.encode_add(&l.split_whitespace().collect::<Vec<_>>())).collect();
            let mut md = DynamicResonanceBank::new(vbd.len(), seed, ResonanceConfig { settle_epochs: 180, ..base_cfg });
            md.train(&sd, None);
            if md.energy(&vbd.encode_existing(&["小兰", "按下", "开关", "红灯", "亮", "了"]), true, false).0
                > md.energy(&vbd.encode_existing(&["小兰", "按下", "开关", "红灯", "灭", "了"]), true, false).0 + 1e-4
            { duty_un_ok += 1; }
        }
        let (m_bu, m_le, m_de) = (d_bu / 18.0, d_le / 18.0, d_de / 18.0);
        let (m1_bu, m1_le) = (d1_bu / 18.0, d1_le / 18.0);
        a4_le[ai] = m_le;
        a4_de[ai] = m_de;
        println!(
            "  {name:<8} A4b={neg_ok}/18(-不:{drop_bu_ok},-了:{drop_le_ok}) un={un_ok}/3 rm(了)={rm_le} \
             e2(不/了/的)=({m_bu:.2}/{m_le:.2}/{m_de:.2}) e1(不/了)=({m1_bu:.2}/{m1_le:.2}) | A2={ord_ok}/3 A3={a3_un_ok}/6 A5={duty_un_ok}/3"
        );
        if ai == 2 {
            assert_eq!(neg_ok, 18);
            assert_eq!(un_ok, 3);
            assert_eq!(rm_le, 0, "ubiquitous `了` should stay parked in R0 on A4b");
            assert!(m_le.abs() < 1e-12 && m_de.abs() < 1e-12);
            assert!(m_bu > 0.1 && m1_bu > 0.2 && m1_le.abs() < 1e-12);
            assert_eq!(ord_ok, 3);
            assert_eq!(a3_un_ok, 6);
            assert_eq!(duty_un_ok, 3);
        }
    }
    assert!(a4_le[2] <= a4_le[1] && a4_le[1] < a4_le[0] && a4_de[2] <= a4_de[1] && a4_de[1] < a4_de[0]);
}

