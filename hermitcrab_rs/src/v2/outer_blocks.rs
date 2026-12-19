//! Outer Layer: Frozen `64×64` Specialist Blocks, QK Block Router, Multi-Cause Nonlinear `ReLU²` Judge,
//! and Real Crowding Auto-Freeze Pool (`外层 64×64 多块并联池`).
//!
//! Strictly enforces HermitCrab V2 invariants:
//! - `O(L)` whole-sentence compression into 1 compact 64D event/relation vector (no `O(N²)` pair chopping!).
//! - Sparse `ReLU²` QK block routing (zero Softmax, noise wakes 0 blocks!).
//! - Real crowding monitor: tracks BOTH actual off-diagonal prototype cosine (CW-3 redline `~0.20..0.25`)
//!   AND old-fact retention fidelity before executing `0-bit` rollback-freeze + parallel block growth.

use crate::v2::math64::{
    checksum_mat64_list, cos64, dot64, normalize64, radial_cap64, radial_cap64_bwd, soft_cap64,
    soft_cap64_bwd, Rng64, Vec64, D,
};

pub const DEFAULT_DECAY: f64 = 0.55;
pub const DEFAULT_RADIAL_CAP: f64 = 6.0;
pub const DEFAULT_EVENT_CAP: f64 = 2.6;

/// Forward cache for `EventCompressor64::compress_clause`, enabling exact analytical BPTT.
#[derive(Clone)]
pub struct ClauseCompressCache {
    pub xs: Vec<Vec64>,
    pub ls: Vec<Vec64>,
    pub rs: Vec<Vec64>,
    pub zs: Vec<Vec64>,
    pub h: Vec64,
    pub r_h: f64,
    pub s_h: f64,
    pub h_cap: Vec64,
    pub raw_e: Vec64,
    pub den_e: f64,
    pub e_vec: Vec64,
}

/// Analytic gradient accumulator for `EventCompressor64`.
#[derive(Clone)]
pub struct CompressorGrad {
    pub c_self: [[f64; D]; D],
    pub c_l: [[f64; D]; D],
    pub c_r: [[f64; D]; D],
    pub c_b: Vec64,
    pub c_out: [[f64; D]; D],
}

impl CompressorGrad {
    pub fn zero() -> Self {
        Self {
            c_self: [[0.0; D]; D],
            c_l: [[0.0; D]; D],
            c_r: [[0.0; D]; D],
            c_b: [0.0; D],
            c_out: [[0.0; D]; D],
        }
    }
}

/// One `64×64` Outer Specialist Block compressing an entire converted clause `[y_0 .. y_{L-1}]`
/// into a single 64D event/relation vector in `O(L)` linear time.
#[derive(Clone)]
pub struct EventCompressor64 {
    pub name: String,
    pub c_self: [[f64; D]; D],
    pub c_l: [[f64; D]; D],
    pub c_r: [[f64; D]; D],
    pub c_b: Vec64,
    pub c_out: [[f64; D]; D],
    /// Sparse 64D input-space domain key vectors for Outer QK Block Routing
    /// (one key per hosted domain/cluster — ZERO cross-domain averaging dilution!)
    pub block_keys: Vec<Vec64>,
    /// Domain labels / prototypes hosted by this block (for crowding & retention audit)
    pub hosted_domains: Vec<String>,
    frozen_checksum: Option<u64>,
}

impl EventCompressor64 {
    pub fn new(name: &str, seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            name: name.to_string(),
            c_self: rng.mat64(0.65),
            c_l: rng.mat64(0.45),
            c_r: rng.mat64(0.45),
            c_b: [0.12; D],
            c_out: rng.mat64(0.95),
            block_keys: Vec::new(),
            hosted_domains: Vec::new(),
            frozen_checksum: None,
        }
    }

    pub fn checksum(&self) -> u64 {
        checksum_mat64_list(
            &[&self.c_self, &self.c_l, &self.c_r, &self.c_out],
            &[&self.c_b],
        )
    }

    pub fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen_checksum.is_some()
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }

    /// `O(L)` whole-sentence forward pass: couples every word in the clause via relative
    /// left/right prefix sums + sparse `ReLU²` -> radial cap -> 64D event/relation vector `e_vec`.
    pub fn compress_clause(&self, xs: &[Vec64]) -> ClauseCompressCache {
        let n = xs.len();
        let mut ls = vec![[0.0; D]; n];
        let mut rs = vec![[0.0; D]; n];
        for t in 1..n {
            for j in 0..D {
                ls[t][j] = DEFAULT_DECAY * ls[t - 1][j] + xs[t - 1][j];
            }
        }
        if n >= 2 {
            for t in (0..n - 1).rev() {
                for j in 0..D {
                    rs[t][j] = DEFAULT_DECAY * rs[t + 1][j] + xs[t + 1][j];
                }
            }
        }
        let mut zs = vec![[0.0; D]; n];
        let mut h = [0.0; D];
        for t in 0..n {
            for i in 0..D {
                let mut acc = self.c_b[i];
                for j in 0..D {
                    acc += self.c_self[i][j] * xs[t][j]
                        + self.c_l[i][j] * ls[t][j]
                        + self.c_r[i][j] * rs[t][j];
                }
                zs[t][i] = acc;
                if acc > 0.0 {
                    h[i] += acc * acc;
                }
            }
        }
        let (h_cap, r_h, s_h) = radial_cap64(&h, DEFAULT_RADIAL_CAP);
        let mut raw_e = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.c_out[i][j] * h_cap[j];
            }
            raw_e[i] = acc;
        }
        let (e_vec, den_e) = soft_cap64(&raw_e, DEFAULT_EVENT_CAP);
        ClauseCompressCache {
            xs: xs.to_vec(),
            ls,
            rs,
            zs,
            h,
            r_h,
            s_h,
            h_cap,
            raw_e,
            den_e,
            e_vec,
        }
    }

    /// Exact analytic backward pass accumulating `dL/d(c_self, c_l, c_r, c_b, c_out)`.
    pub fn backprop_clause(&self, cc: &ClauseCompressCache, g_e: &Vec64, grad: &mut CompressorGrad) {
        let g_raw_e = soft_cap64_bwd(&cc.raw_e, cc.den_e, DEFAULT_EVENT_CAP, g_e);
        let mut gh_cap = [0.0; D];
        for i in 0..D {
            let gi = g_raw_e[i];
            for j in 0..D {
                grad.c_out[i][j] += gi * cc.h_cap[j];
                gh_cap[j] += self.c_out[i][j] * gi;
            }
        }
        let gh = radial_cap64_bwd(&cc.h, cc.r_h, cc.s_h, DEFAULT_RADIAL_CAP, &gh_cap);
        for t in 0..cc.xs.len() {
            for i in 0..D {
                if cc.zs[t][i] > 0.0 {
                    let gzi = gh[i] * 2.0 * cc.zs[t][i];
                    grad.c_b[i] += gzi;
                    for j in 0..D {
                        grad.c_self[i][j] += gzi * cc.xs[t][j];
                        grad.c_l[i][j] += gzi * cc.ls[t][j];
                        grad.c_r[i][j] += gzi * cc.rs[t][j];
                    }
                }
            }
        }
    }

    pub fn apply_grad(&mut self, g: &CompressorGrad, lr: f64, wd: f64) {
        assert!(
            self.frozen_checksum.is_none(),
            "Refusing to modify 0-bit frozen EventCompressor64 `{}`!",
            self.name
        );
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for i in 0..D {
            self.c_b[i] = self.c_b[i] * keep - lr * clip(g.c_b[i]);
            for j in 0..D {
                self.c_self[i][j] = self.c_self[i][j] * keep - lr * clip(g.c_self[i][j]);
                self.c_l[i][j] = self.c_l[i][j] * keep - lr * clip(g.c_l[i][j]);
                self.c_r[i][j] = self.c_r[i][j] * keep - lr * clip(g.c_r[i][j]);
                self.c_out[i][j] = self.c_out[i][j] * keep - lr * clip(g.c_out[i][j]);
            }
        }
    }

    /// Shared O(L) input-space 64D query signature for Outer QK Block Routing
    /// (runs BEFORE waking any `64×64` block so non-matching blocks cost zero `64×64` matmuls!).
    pub fn clause_input_signature(clause_y: &[Vec64]) -> Vec64 {
        let mut sum = [0.0; D];
        for v in clause_y {
            for i in 0..D {
                sum[i] += v[i];
            }
        }
        normalize64(&sum)
    }

    /// Register a new non-diluted 64D input-space key for a domain/cluster hosted in this block
    /// (or refresh from individual clause signatures so distinct sub-domains never dilute each other!).
    pub fn register_domain_keys(&mut self, sample_clauses: &[Vec<Vec64>]) {
        for c in sample_clauses {
            let sig = Self::clause_input_signature(c);
            if !self.block_keys.iter().any(|k| cos64(k, &sig) > 0.85) {
                self.block_keys.push(sig);
            }
        }
    }

    /// Unsupervised Next-Clause Event Self-Supervision (ZERO causal labels, ZERO Softmax!):
    /// Aligns compressed `e(prev)` toward stationary observable next-clause signature `next_sig`
    /// while repelling distinct non-matching continuations via sparse `ReLU²` hinge loss.
    /// Breaks syntactic antonym collapse (`拒绝` vs `采纳`) while maintaining uniform `||e|| ≈ 1.0`!
    pub fn pretrain_unlabeled_next_clause(
        &mut self,
        pairs: &[(Vec<Vec64>, Vec64)],
        epochs: usize,
        lr: f64,
        seed: u64,
    ) {
        assert!(
            self.frozen_checksum.is_none(),
            "Refusing to train 0-bit frozen EventCompressor64 `{}`!",
            self.name
        );
        let mut rng = Rng64::new(seed);
        let m = pairs.len();
        if m == 0 {
            return;
        }
        let mut order: Vec<usize> = (0..m).collect();
        let mut unique_nexts: Vec<Vec64> = Vec::new();
        for (_, ns) in pairs {
            if !unique_nexts.iter().any(|u| cos64(u, ns) > 0.999) {
                unique_nexts.push(*ns);
            }
        }

        for ep in 0..epochs {
            for i in (1..m).rev() {
                let j = rng.usize_below(i + 1);
                order.swap(i, j);
            }
            let cur_lr = lr / (1.0 + 0.015 * (ep as f64));
            for &idx in &order {
                let (ref prev_s, ref next_sig) = pairs[idx];
                let cc = self.compress_clause(prev_s);
                let mut ge = [0.0; D];
                for i in 0..D {
                    ge[i] = cc.e_vec[i] - next_sig[i];
                }
                for other_sig in &unique_nexts {
                    if dot64(other_sig, next_sig) > 0.35 {
                        continue;
                    }
                    let hinge = dot64(&cc.e_vec, other_sig);
                    if hinge > 0.0 {
                        let c = 0.70 * hinge;
                        for i in 0..D {
                            ge[i] += c * other_sig[i];
                        }
                    }
                }
                let mut grad = CompressorGrad::zero();
                self.backprop_clause(&cc, &ge, &mut grad);
                self.apply_grad(&grad, cur_lr, 0.0);
            }
        }
    }

    /// Supervised prototype alignment for specialist domain training (plus optional negative noise
    /// clauses pushed strictly toward the zero vector `0` for silent abstention!).
    pub fn train_prototypes(
        &mut self,
        labeled_clauses: &[(Vec<Vec64>, Vec64)],
        noise_clauses: &[Vec<Vec64>],
        epochs: usize,
        lr: f64,
        seed: u64,
    ) {
        assert!(
            self.frozen_checksum.is_none(),
            "Refusing to train 0-bit frozen EventCompressor64 `{}`!",
            self.name
        );
        let mut rng = Rng64::new(seed);
        let n_pos = labeled_clauses.len();
        let n_neg = noise_clauses.len();
        let mut order: Vec<usize> = (0..(n_pos + n_neg)).collect();

        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = rng.usize_below(i + 1);
                order.swap(i, j);
            }
            let cur_lr = lr / (1.0 + 0.02 * (ep as f64));
            for &idx in &order {
                let mut grad = CompressorGrad::zero();
                if idx < n_pos {
                    let (ref clause, ref target) = labeled_clauses[idx];
                    let cc = self.compress_clause(clause);
                    let mut ge = [0.0; D];
                    for i in 0..D {
                        ge[i] = cc.e_vec[i] - target[i];
                    }
                    self.backprop_clause(&cc, &ge, &mut grad);
                } else {
                    let clause = &noise_clauses[idx - n_pos];
                    let cc = self.compress_clause(clause);
                    // Push irrelevant noise strictly to 0.00000
                    let mut ge = [0.0; D];
                    for i in 0..D {
                        ge[i] = 1.2 * cc.e_vec[i];
                    }
                    self.backprop_clause(&cc, &ge, &mut grad);
                }
                self.apply_grad(&grad, cur_lr, 1e-4);
            }
        }
    }
}

/// Diagnostic report emitted when `OuterBlockPool` ingests a new domain stream.
#[derive(Clone, Debug)]
pub struct StreamIngestReport {
    pub domain_name: String,
    pub triggered_freeze_and_split: bool,
    pub active_block_index: usize,
    pub total_blocks: usize,
    pub old_retention: f64,
    pub new_accuracy: f64,
    pub measured_max_off_diag_cos: f64,
}

/// Multi-Block `0-bit` Frozen Parallel Specialist Pool with:
/// 1. Outer sparse `ReLU²` QK Block Router (wakes ONLY matching block(s); noise wakes `0` blocks!);
/// 2. **Real Crowding Auto-Freeze Trigger** monitoring BOTH actual off-diagonal prototype cosine
///    (`crowding_cos_redline`, from `CW-3`) AND old-fact retention (`retention_redline`)!
#[derive(Clone)]
pub struct OuterBlockPool {
    pub blocks: Vec<EventCompressor64>,
    /// Stored per-block validation samples `(clause_y, target_proto)` for rollback & retention checks
    block_records: Vec<Vec<(Vec<Vec64>, Vec64)>>,
    /// Distinct target prototypes hosted in each block (for REAL off-diagonal crowding measurement!)
    block_protos: Vec<Vec<Vec64>>,
    pub crowding_cos_redline: f64,
    pub retention_redline: f64,
    pub route_tau: f64,
    seed_counter: u64,
}

impl OuterBlockPool {
    pub fn new(crowding_cos_redline: f64, retention_redline: f64, route_tau: f64, seed: u64) -> Self {
        let first = EventCompressor64::new("Block_0", seed);
        Self {
            blocks: vec![first],
            block_records: vec![Vec::new()],
            block_protos: vec![Vec::new()],
            crowding_cos_redline,
            retention_redline,
            route_tau,
            seed_counter: seed + 101,
        }
    }

    /// Compute the REAL maximum off-diagonal cosine among mean compressed representations of
    /// distinct prototypes hosted inside `block_idx` (replaces any static placeholder!).
    pub fn measure_real_crowding_cos(&self, block_idx: usize) -> f64 {
        let block = &self.blocks[block_idx];
        let records = &self.block_records[block_idx];
        let protos = &self.block_protos[block_idx];
        if protos.len() < 2 {
            return 0.0;
        }
        // Compute empirical centroid of block outputs for each distinct prototype
        let mut centroids: Vec<Vec64> = Vec::with_capacity(protos.len());
        for p in protos {
            let mut sum = [0.0; D];
            let mut cnt = 0usize;
            for (c, tp) in records {
                if cos64(tp, p) > 0.99 {
                    let e = block.compress_clause(c).e_vec;
                    for i in 0..D {
                        sum[i] += e[i];
                    }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                centroids.push(normalize64(&sum));
            }
        }
        let mut max_cos = 0.0f64;
        for i in 0..centroids.len() {
            for j in (i + 1)..centroids.len() {
                let c = cos64(&centroids[i], &centroids[j]).abs();
                if c > max_cos {
                    max_cos = c;
                }
            }
        }
        max_cos
    }

    fn eval_records(block: &EventCompressor64, records: &[(Vec<Vec64>, Vec64)], protos: &[Vec64]) -> f64 {
        if records.is_empty() {
            return 1.0;
        }
        let mut ok = 0usize;
        for (c, target) in records {
            let e = block.compress_clause(c).e_vec;
            let best = protos
                .iter()
                .max_by(|a, b| cos64(&e, a).partial_cmp(&cos64(&e, b)).unwrap())
                .unwrap();
            if cos64(best, target) > 0.99 && cos64(&e, target) > 0.55 {
                ok += 1;
            }
        }
        (ok as f64) / (records.len() as f64)
    }

    fn merge_unique_protos(dst: &mut Vec<Vec64>, src: &[(Vec<Vec64>, Vec64)]) {
        for (_, p) in src {
            if !dst.iter().any(|u| cos64(u, p) > 0.99) {
                dst.push(*p);
            }
        }
    }

    /// Stream a new domain batch into the active block with **automatic rollback + `0-bit` freeze + parallel split**
    /// whenever real crowding cosine exceeds `crowding_cos_redline` OR old retention drops below `retention_redline`!
    pub fn ingest_domain_streaming(
        &mut self,
        domain_name: &str,
        new_samples: &[(Vec<Vec64>, Vec64)],
        noise_clauses: &[Vec<Vec64>],
        epochs: usize,
        lr: f64,
    ) -> StreamIngestReport {
        let active_idx = self.blocks.len() - 1;
        let had_existing = !self.block_records[active_idx].is_empty();

        // Snapshot active block BEFORE attempting peaceful merge (for exact 0-bit rollback!)
        let backup_block = self.blocks[active_idx].clone();
        let backup_records = self.block_records[active_idx].clone();
        let backup_protos = self.block_protos[active_idx].clone();

        // Attempt peaceful merge into active block
        let mut combined_records = backup_records.clone();
        combined_records.extend_from_slice(new_samples);
        let mut combined_protos = backup_protos.clone();
        Self::merge_unique_protos(&mut combined_protos, new_samples);

        self.seed_counter += 17;
        let seed_try = self.seed_counter;
        self.blocks[active_idx].train_prototypes(&combined_records, noise_clauses, epochs, lr, seed_try);
        self.block_records[active_idx] = combined_records;
        self.block_protos[active_idx] = combined_protos;

        let old_ret = if had_existing {
            Self::eval_records(&self.blocks[active_idx], &backup_records, &self.block_protos[active_idx])
        } else {
            1.0
        };
        let new_acc = Self::eval_records(&self.blocks[active_idx], new_samples, &self.block_protos[active_idx]);
        let crowding_cos = self.measure_real_crowding_cos(active_idx);

        let should_split = had_existing
            && (old_ret < self.retention_redline
                || new_acc < self.retention_redline
                || crowding_cos >= self.crowding_cos_redline);

        if !should_split {
            // Peaceful absorption succeeded! Register non-diluted domain keys and keep active.
            self.blocks[active_idx].hosted_domains.push(domain_name.to_string());
            let new_only: Vec<Vec<Vec64>> = new_samples.iter().map(|(c, _)| c.clone()).collect();
            self.blocks[active_idx].register_domain_keys(&new_only);
            return StreamIngestReport {
                domain_name: domain_name.to_string(),
                triggered_freeze_and_split: false,
                active_block_index: active_idx,
                total_blocks: self.blocks.len(),
                old_retention: old_ret,
                new_accuracy: new_acc,
                measured_max_off_diag_cos: crowding_cos,
            };
        }

        // Crowding / forgetting redline hit! Roll back old block, 0-bit freeze it permanently, grow new parallel block!
        self.blocks[active_idx] = backup_block;
        self.block_records[active_idx] = backup_records;
        self.block_protos[active_idx] = backup_protos;
        self.blocks[active_idx].freeze();

        let new_idx = self.blocks.len();
        self.seed_counter += 31;
        let mut fresh = EventCompressor64::new(&format!("Block_{}", new_idx), self.seed_counter);
        fresh.train_prototypes(new_samples, noise_clauses, epochs, lr, self.seed_counter + 7);
        fresh.hosted_domains.push(domain_name.to_string());
        let new_samples_only: Vec<Vec<Vec64>> = new_samples.iter().map(|(c, _)| c.clone()).collect();
        fresh.register_domain_keys(&new_samples_only);

        let mut fresh_protos = Vec::new();
        Self::merge_unique_protos(&mut fresh_protos, new_samples);
        let fresh_acc = Self::eval_records(&fresh, new_samples, &fresh_protos);

        self.blocks.push(fresh);
        self.block_records.push(new_samples.to_vec());
        self.block_protos.push(fresh_protos);

        StreamIngestReport {
            domain_name: domain_name.to_string(),
            triggered_freeze_and_split: true,
            active_block_index: new_idx,
            total_blocks: self.blocks.len(),
            old_retention: old_ret,
            new_accuracy: fresh_acc,
            measured_max_off_diag_cos: crowding_cos,
        }
    }

    /// Verify that EVERY frozen block in the pool is strictly `0-bit` unchanged!
    pub fn verify_all_frozen_0bit(&self) -> (usize, usize) {
        let mut frozen = 0usize;
        let mut passed = 0usize;
        for b in &self.blocks {
            if b.is_frozen() {
                frozen += 1;
                if b.verify_frozen_0bit() {
                    passed += 1;
                }
            }
        }
        (passed, frozen)
    }

    /// Evaluate exact retention across ALL stored records of ALL blocks in the pool.
    pub fn total_retention(&self) -> (usize, usize) {
        let mut ok = 0usize;
        let mut tot = 0usize;
        for (bi, b) in self.blocks.iter().enumerate() {
            let recs = &self.block_records[bi];
            let protos = &self.block_protos[bi];
            for (c, target) in recs {
                tot += 1;
                let e = b.compress_clause(c).e_vec;
                if let Some(best) = protos
                    .iter()
                    .max_by(|x, y| cos64(&e, x).partial_cmp(&cos64(&e, y)).unwrap())
                {
                    if cos64(best, target) > 0.99 && cos64(&e, target) > 0.55 {
                        ok += 1;
                    }
                }
            }
        }
        (ok, tot)
    }

    /// Outer Sparse `ReLU²` QK Block Router (ZERO averaging dilution, ZERO Softmax!):
    /// 1. Computes ONE shared `O(L)` 64D input signature `q_in`;
    /// 2. Scores each block by max sparse `ReLU²(dot(q_in, key_k) - route_tau)` across its
    ///    non-diluted domain keys (ZERO wasted `64×64` matmuls on non-matching blocks!);
    /// 3. Executes ONLY waking candidate block(s) and verifies output energy `||e|| >= 0.25`
    ///    (irrelevant noise clauses stay strictly silent with `0` blocks woken!).
    pub fn route_clause(&self, clause_y: &[Vec64]) -> Vec<(usize, f64, Vec64)> {
        let q_in = EventCompressor64::clause_input_signature(clause_y);
        let mut woken = Vec::new();
        for (bi, b) in self.blocks.iter().enumerate() {
            let best_align = b
                .block_keys
                .iter()
                .map(|k| dot64(&q_in, k) - self.route_tau)
                .fold(0.0f64, f64::max);
            if best_align <= 0.0 {
                continue;
            }
            let e = b.compress_clause(clause_y).e_vec;
            let mag = dot64(&e, &e).sqrt();
            if mag < 0.25 {
                continue;
            }
            woken.push((bi, best_align * best_align, e));
        }
        woken.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        woken
    }
}

/// Forward cache for `MultiCauseJudge64`.
#[derive(Clone)]
pub struct MultiCauseCache {
    pub state_v: Vec64,
    pub ev_sum: Vec64,
    pub z_j: Vec64,
    pub h_j: Vec64,
    pub r_j: f64,
    pub s_j: f64,
    pub h_j_cap: Vec64,
    pub pred_64: Vec64,
}

/// Analytic gradient accumulator for `MultiCauseJudge64`.
#[derive(Clone)]
pub struct MultiCauseGrad {
    pub j_state: [[f64; D]; D],
    pub j_ev: [[f64; D]; D],
    pub j_b: Vec64,
    pub j_out: [[f64; D]; D],
}

impl MultiCauseGrad {
    pub fn zero() -> Self {
        Self {
            j_state: [[0.0; D]; D],
            j_ev: [[0.0; D]; D],
            j_b: [0.0; D],
            j_out: [[0.0; D]; D],
        }
    }
}

/// Outer `64×64` Permutation-Invariant Nonlinear `ReLU²` Multi-Cause Judgment Block:
/// Fuses the inner `8×8` sequential final state (`state_v`) with unordered parallel event vectors (`ev_sum`)
/// to execute nonlinear AND-gates, exceptions, and causal condition reversals.
#[derive(Clone)]
pub struct MultiCauseJudge64 {
    pub j_state: [[f64; D]; D],
    pub j_ev: [[f64; D]; D],
    pub j_b: Vec64,
    pub j_out: [[f64; D]; D],
}

impl MultiCauseJudge64 {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            j_state: rng.mat64(0.65),
            j_ev: rng.mat64(0.65),
            j_b: [0.12; D],
            j_out: rng.mat64(0.55),
        }
    }

    pub fn forward(&self, state_v: &Vec64, ev_sum: &Vec64) -> MultiCauseCache {
        let mut z_j = [0.0; D];
        let mut h_j = [0.0; D];
        for i in 0..D {
            let mut acc = self.j_b[i];
            for j in 0..D {
                acc += self.j_state[i][j] * state_v[j] + self.j_ev[i][j] * ev_sum[j];
            }
            z_j[i] = acc;
            if acc > 0.0 {
                h_j[i] = acc * acc;
            }
        }
        let (h_j_cap, r_j, s_j) = radial_cap64(&h_j, DEFAULT_RADIAL_CAP);
        let mut pred_64 = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.j_out[i][j] * h_j_cap[j];
            }
            pred_64[i] = acc;
        }
        MultiCauseCache {
            state_v: *state_v,
            ev_sum: *ev_sum,
            z_j,
            h_j,
            r_j,
            s_j,
            h_j_cap,
            pred_64,
        }
    }

    /// Exact backward pass returning `(g_state_v, g_ev_sum)` while accumulating judge parameter grads.
    pub fn backward(
        &self,
        cache: &MultiCauseCache,
        g_pred: &Vec64,
        grad: &mut MultiCauseGrad,
    ) -> (Vec64, Vec64) {
        let mut gh_j_cap = [0.0; D];
        for i in 0..D {
            let gpi = g_pred[i];
            for j in 0..D {
                grad.j_out[i][j] += gpi * cache.h_j_cap[j];
                gh_j_cap[j] += self.j_out[i][j] * gpi;
            }
        }
        let gh_j = radial_cap64_bwd(&cache.h_j, cache.r_j, cache.s_j, DEFAULT_RADIAL_CAP, &gh_j_cap);
        let mut g_state_v = [0.0; D];
        let mut g_ev_sum = [0.0; D];
        for i in 0..D {
            if cache.z_j[i] > 0.0 {
                let gzi = gh_j[i] * 2.0 * cache.z_j[i];
                grad.j_b[i] += gzi;
                for j in 0..D {
                    grad.j_state[i][j] += gzi * cache.state_v[j];
                    grad.j_ev[i][j] += gzi * cache.ev_sum[j];
                    g_state_v[j] += self.j_state[i][j] * gzi;
                    g_ev_sum[j] += self.j_ev[i][j] * gzi;
                }
            }
        }
        (g_state_v, g_ev_sum)
    }

    pub fn apply_grad(&mut self, g: &MultiCauseGrad, lr: f64) {
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        for i in 0..D {
            self.j_b[i] -= lr * clip(g.j_b[i]);
            for j in 0..D {
                self.j_state[i][j] -= lr * clip(g.j_state[i][j]);
                self.j_ev[i][j] -= lr * clip(g.j_ev[i][j]);
                self.j_out[i][j] -= lr * clip(g.j_out[i][j]);
            }
        }
    }
}
