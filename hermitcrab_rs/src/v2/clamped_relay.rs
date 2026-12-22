//! Ephemeral `64×64` (4,096D) Bilateral Clamped Relay + In-Table Orthogonal Spotlight
//! + `8×8` `GL(8)` Tree Crystallizer (`外层 4096D 夹逼中继 + 桌上聚光灯 + 内层 8×8 结晶`).
//!
//! Architectural role (see `docs/HERMITCRAB_V2_CLAMPED_4096D_RELAY_PROPOSAL.md`):
//! - **Fused second-stage organ downstream of [`DecoupledBridgeQK64`]** (NOT a replacement for it):
//!   - [`DecoupledBridgeQK64`] performs token-level dual-anchor sparse `ReLU²` QK routing
//!     (`√(s_ik · s_mk)`), `O(n)` leave-one-out causal impact `Δ`, and Round-1 phrase clustering.
//!   - [`ClampedRelay4096`] ingests either QK-gated sequences (fused bridge path) or whole lossless
//!     sentences with a 2-beam Gram-Schmidt orthogonal in-table spotlight (multi-hop / long-sentence
//!     spotlight path), runs 2-stage `S^{4095}` unit-sphere aligned `ReLU²` bilateral clamping,
//!     crystallizes into a 64-float `8×8` `GL(8)` operator (`P_8 · Z_2 · Q_8^T`), and **immediately
//!     drops every 4,096D temporary table to `0` live floats**.
//!
//! Core invariants strictly enforced:
//! 1. **Zero Softmax, zero `/n` mean dilution, zero cross-space residual vector addition (`v_A + v_B`)**:
//!    fusion with [`DecoupledBridgeQK64`] happens strictly by scalar local-space centered cosine
//!    (`score_fused_local_cos`) or token-level dual-anchor QK gating (`dual_anchor_qk_weights`).
//! 2. **Zero absolute distance `|j - i|`**: only pure relative-order regions (`before`, `between-fwd`,
//!    `between-bwd`, `after`) and pure relative direction (`src < tgt` vs `src > tgt`).
//! 3. **Non-transposeable single-clamp direction discipline**: forward (`earlier -> later`) reads out
//!    via `Z_2^T · q`; backward (`later -> earlier`) reads out via `Z_2 · q`.
//! 4. **Heap-backed `64×64` matrices** (`Vec<f64>` of length 4096) for cross-platform stack safety
//!    and bit-exact FNV-1a `0-bit` freeze auditing.
//! 5. **Exact analytical gradients** verified `< 1e-8` against central finite differences on both
//!    the spotlight path and the fused bridge path.

use crate::v2::bridge_qk::{BridgeReadout, DecoupledBridgeQK64};
use crate::v2::math64::{
    bridge64_to_gl8, checksum_f64_slice, cos64, dot64, mat8_frob2, mat8_mul, mat8_sub, norm64,
    normalize64, smooth_unit64, smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, Mat8, Rng64, Vec64,
    D, S,
};

pub const DD: usize = D * D;
const EPS_F: f64 = 1e-4;

/// Configuration for [`ClampedRelay4096`].
#[derive(Clone, Debug)]
pub struct ClampedRelayConfig {
    /// Whether `forward_spotlight_table` applies 2-beam Gram-Schmidt orthogonal in-table spotlight
    /// `(u_1 u_1^T + û_2 û_2^T) Z_0` BEFORE `S^{4095}` normalization (cures long-sentence `√n` drop).
    pub use_spotlight: bool,
    /// Prefix-sum exponential decay `γ ∈ (0, 1]` for `O(n)` relative-order accumulation.
    pub rel_decay: f64,
    /// Initial `ReLU²` sparsity threshold for Stage 1 (`Z_1`) and Stage 2 (`Z_2`).
    pub init_tau: f64,
    /// Lower clamp bound for learnable thresholds `tau1, tau2`.
    pub tau_min: f64,
    /// Upper clamp bound for learnable thresholds `tau1, tau2`.
    pub tau_max: f64,
}

impl Default for ClampedRelayConfig {
    fn default() -> Self {
        Self {
            use_spotlight: true,
            rel_decay: 0.92,
            init_tau: 0.008,
            tau_min: 0.002,
            tau_max: 0.030,
        }
    }
}

/// Output of the fused QK-gated 4,096D clamped bridge + `8×8` crystallization.
/// Every ephemeral `64×64` table (`Z_0, Z_1, Z_2`) is dropped before returning (`live_table_floats == 0`).
#[derive(Clone, Debug)]
pub struct ClampedBridgeReadout {
    /// Crystallized 64D unit semantic operator vector `r_sem = smooth_unit64(P_8 · Z_2 · Q_8^T)`.
    pub r_sem: Vec64,
    /// Decoupled `8×8` unary bridge prediction `u_eq = smooth_unit64(M(r_sem) · (I_8 + M(v_dir)) · W_src · y_src)`.
    pub u_eq: Vec64,
    /// Range-narrowing progress `cos(u_eq, y_op) - mean_{t != sp, op} cos(u_eq, y_t)`.
    pub delta_progress: f64,
    /// Invertible `GL(8)` operator `I_8 + alpha * M(r_sem)` ready for `mat8_mul` / `mat8_inv` tree nesting.
    pub gl8_op: Mat8,
    /// Stage-1 `Z_1` sparsity ratio (`1 - nnz / 4096`).
    pub z1_sparsity: f64,
    /// Stage-2 `Z_2` sparsity ratio (`1 - nnz / 4096`).
    pub z2_sparsity: f64,
    /// Live ephemeral 4,096D table floats still resident after crystallization (always `0`).
    pub live_table_floats: usize,
}

/// Ephemeral `64×64` forward cache for the whole-sentence spotlight & crystallization path.
/// Drop this struct immediately after readout / crystallization to free all 4,096D working memory.
pub struct ClampedTableCache {
    pub ps: Vec<Vec64>,
    pub as_: Vec<Vec64>,
    pub bs: Vec<Vec64>,
    pub z0: Vec<f64>,
    pub used_spotlight: bool,
    pub q_spot: Vec64,
    pub a1: Vec64,
    pub u1: Vec64,
    pub d1: f64,
    pub a2: Vec64,
    pub u2: Vec64,
    pub d2: f64,
    pub c12: f64,
    pub w2: Vec64,
    pub u2_hat: Vec64,
    pub d2_hat: f64,
    pub v1: Vec64,
    pub v2: Vec64,
    pub z_spot: Vec<f64>,
    pub z_spot_norm: Vec<f64>,
    pub z_spot_den: f64,
    pub z1: Vec<f64>,
    pub t_mat: Vec<f64>,
    pub u_raw: Vec<f64>,
    pub u_norm: Vec<f64>,
    pub u_den: f64,
    pub z2: Vec<f64>,
    pub nnz_z1: usize,
    pub nnz_z2: usize,
}

impl ClampedTableCache {
    pub fn z1_sparsity(&self) -> f64 {
        1.0 - self.nnz_z1 as f64 / DD as f64
    }

    pub fn z2_sparsity(&self) -> f64 {
        1.0 - self.nnz_z2 as f64 / DD as f64
    }

    /// Directional readout from `Z_2`:
    /// - `forward_dir == true` (`earlier -> later`): `Z_2^T · q`
    /// - `forward_dir == false` (`later -> earlier`): `Z_2 · q`
    pub fn readout(&self, q: &Vec64, forward_dir: bool) -> Vec64 {
        if forward_dir {
            matvec64_t(&self.z2, q)
        } else {
            matvec64(&self.z2, q)
        }
    }
}

/// Ephemeral lossless `64×64` whole-sequence table `Z_0`, built ONCE in `O(n)` and shared across
/// Pass-1 fast spotlight and Pass-2 backward gap recovery without re-encoding or lowering `tau1/tau2`.
/// Drop immediately after the pass loop completes to release all 4,096D working memory.
pub struct FrozenZ0Table {
    pub z0: Vec<f64>,
    pub ps: Vec<Vec64>,
    pub as_: Vec<Vec64>,
    pub bs: Vec<Vec64>,
}

/// Output of one orthogonal-complement (`⊥ Pass 1`) backward gap recovery pass on a [`FrozenZ0Table`].
/// Uses non-amplifying `soft_cap4096` + `soft_cap64` (strictly ZERO free energy on absent-clue noise!).
#[derive(Clone, Debug)]
pub struct GapRecoveryReadout {
    /// Orthonormal row spotlight beam `u_l` used in this pass (strictly `⊥ exclude_l`).
    pub u_l: Vec64,
    /// Unnormalized forward directional readout `Z_2^T · q_gap`.
    pub raw_v: Vec64,
    /// Non-amplifying soft-capped readout `soft_cap64(raw_v, r_max)` (`||v_cap|| <= ||raw_v||`).
    pub v_cap: Vec64,
    /// Non-amplifying recovery signal energy `||v_cap||_2` (stays near `0` when clue is absent -> honest `∅`).
    pub energy: f64,
    /// Stage-1 `Z_1` sparsity ratio (`1 - nnz / 4096`).
    pub z1_sparsity: f64,
    /// Live ephemeral 4,096D stage-1/2 table floats still resident (always `0`).
    pub live_table_floats: usize,
}

/// Unified exact analytical gradient accumulator for [`ClampedRelay4096`].
pub struct ClampedRelayGrad {
    pub bos: Vec64,
    pub l1: Vec<f64>,
    pub r1: Vec<f64>,
    pub l2: Vec<f64>,
    pub r2: Vec<f64>,
    pub p8: Vec<f64>,
    pub q8: Vec<f64>,
    pub w_src: Vec<f64>,
    pub w_gap: Vec<f64>,
    pub q_event: Vec64,
    pub v_reg: [Vec64; 4],
    pub v_dir: [Vec64; 2],
    pub tau1: f64,
    pub tau2: f64,
    pub forget_logit: f64,
}

impl ClampedRelayGrad {
    pub fn zeros() -> Self {
        Self {
            bos: [0.0; D],
            l1: vec![0.0; DD],
            r1: vec![0.0; DD],
            l2: vec![0.0; DD],
            r2: vec![0.0; DD],
            p8: vec![0.0; S * D],
            q8: vec![0.0; S * D],
            w_src: vec![0.0; DD],
            w_gap: vec![0.0; DD],
            q_event: [0.0; D],
            v_reg: [[0.0; D]; 4],
            v_dir: [[0.0; D]; 2],
            tau1: 0.0,
            tau2: 0.0,
            forget_logit: 0.0,
        }
    }
}

#[derive(Clone)]
struct AdamState {
    m: Vec<f64>,
    v: Vec<f64>,
    t: usize,
}

impl AdamState {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }

    fn step(&mut self, w: &mut [f64], g: &[f64], lr: f64) {
        self.t += 1;
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..w.len() {
            let gi = g[i];
            if gi == 0.0 && self.m[i] == 0.0 && self.v[i] == 0.0 {
                continue;
            }
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            w[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

/// Internal cache for the fused QK-gated bridge path (`bridge_loss_and_grad`).
struct FusedBridgeCache {
    c_vecs: Vec<Vec64>,
    c_regs: Vec<usize>,
    c_ws: Vec<f64>,
    ps: Vec<Vec64>,
    as_: Vec<Vec64>,
    bs: Vec<Vec64>,
    z0: Vec<f64>,
    z0_norm: Vec<f64>,
    z0_den: f64,
    z1: Vec<f64>,
    t_mat: Vec<f64>,
    u_raw: Vec<f64>,
    u_norm: Vec<f64>,
    u_den: f64,
    z2: Vec<f64>,
    raw_r: Vec64,
    r_sem: Vec64,
    den_r: f64,
    nnz_z1: usize,
    nnz_z2: usize,
}

/// Production V2 second-stage organ: ephemeral `64×64` (4,096D) bilateral clamped relay
/// with in-table 2-beam Gram-Schmidt orthogonal spotlight, self-generated `q_event` curiosity beam,
/// `DecoupledBridgeQK64` dual-anchor fusion interface, and `8×8` `GL(8)` crystallization.
#[derive(Clone)]
pub struct ClampedRelay4096 {
    pub cfg: ClampedRelayConfig,
    pub bos: Vec64,
    pub l1: Vec<f64>,
    pub r1: Vec<f64>,
    pub l2: Vec<f64>,
    pub r2: Vec<f64>,
    pub p8: Vec<f64>,
    pub q8: Vec<f64>,
    pub w_src: Vec<f64>,
    /// Learnable gap-query encoder (`I_64`-aligned) mapping an inner `8×8` residual `r_gap -> q_gap`.
    pub w_gap: Vec<f64>,
    /// Learnable self-curiosity beam used when cold-reading a sentence with no external query `q`.
    pub q_event: Vec64,
    /// Pure relative-order region encodings: 0=before, 1=between(src<tgt), 2=between(src>tgt), 3=after.
    pub v_reg: [Vec64; 4],
    /// Pure relative direction operators: 0=(src<tgt), 1=(src>tgt).
    pub v_dir: [Vec64; 2],
    pub tau1: f64,
    pub tau2: f64,
    /// Learnable logit for content-salience event forget rate `f_base = sigmoid(forget_logit)`.
    /// Silent/glue tokens (`w_t = 0`) get `keep = 1.0` -> ZERO physical-distance decay!
    pub forget_logit: f64,
    frozen_checksum: Option<u64>,
    opt_bos: AdamState,
    opt_l1: AdamState,
    opt_r1: AdamState,
    opt_l2: AdamState,
    opt_r2: AdamState,
    opt_p8: AdamState,
    opt_q8: AdamState,
    opt_wsrc: AdamState,
    opt_wgap: AdamState,
    opt_qevent: AdamState,
    opt_vreg: [AdamState; 4],
    opt_vdir: [AdamState; 2],
    opt_tau: AdamState,
}

impl ClampedRelay4096 {
    pub fn new(seed: u64, cfg: ClampedRelayConfig) -> Self {
        let mut rng = Rng64::new(seed);
        let bos = rng.unit_vec64();
        let l1 = orth_mat64(&mut rng);
        let r1 = orth_mat64(&mut rng);
        let l2 = orth_mat64(&mut rng);
        let r2 = orth_mat64(&mut rng);
        let p8 = rand_rect_mat(&mut rng, S, D, 1.0);
        let q8 = rand_rect_mat(&mut rng, S, D, 1.0);
        let w_src = orth_mat64(&mut rng);
        let mut w_gap = orth_mat64(&mut rng);
        for i in 0..D {
            for j in 0..D {
                w_gap[i * D + j] = if i == j { 0.95 } else { w_gap[i * D + j] * 0.05 };
            }
        }
        let q_event = rng.unit_vec64();
        let v_reg = [
            scale64(&rng.unit_vec64(), 0.30),
            scale64(&rng.unit_vec64(), 0.30),
            scale64(&rng.unit_vec64(), 0.30),
            scale64(&rng.unit_vec64(), 0.30),
        ];
        let v_dir = [
            scale64(&rng.unit_vec64(), 0.25),
            scale64(&rng.unit_vec64(), 0.25),
        ];
        let tau1 = cfg.init_tau;
        let tau2 = cfg.init_tau;
        let f0 = (1.0 - cfg.rel_decay).clamp(0.02, 0.98);
        let forget_logit = (f0 / (1.0 - f0)).ln();
        Self {
            cfg,
            bos,
            l1,
            r1,
            l2,
            r2,
            p8,
            q8,
            w_src,
            w_gap,
            q_event,
            v_reg,
            v_dir,
            tau1,
            tau2,
            forget_logit,
            frozen_checksum: None,
            opt_bos: AdamState::new(D),
            opt_l1: AdamState::new(DD),
            opt_r1: AdamState::new(DD),
            opt_l2: AdamState::new(DD),
            opt_r2: AdamState::new(DD),
            opt_p8: AdamState::new(S * D),
            opt_q8: AdamState::new(S * D),
            opt_wsrc: AdamState::new(DD),
            opt_wgap: AdamState::new(DD),
            opt_qevent: AdamState::new(D),
            opt_vreg: [
                AdamState::new(D),
                AdamState::new(D),
                AdamState::new(D),
                AdamState::new(D),
            ],
            opt_vdir: [AdamState::new(D), AdamState::new(D)],
            opt_tau: AdamState::new(3),
        }
    }

    /// Current learned active-event forget rate `f_base = sigmoid(forget_logit) ∈ (0, 1)`.
    /// Used strictly proportionally to token salience `w_t` (`keep = 1 - f_base * w_t`),
    /// so skipped/glue tokens (`w_t == 0`) experience EXACT ZERO physical-distance decay!
    #[inline]
    pub fn active_forget_rate(&self) -> f64 {
        1.0 / (1.0 + (-self.forget_logit).exp())
    }

    pub fn default_fused(seed: u64) -> Self {
        Self::new(seed, ClampedRelayConfig::default())
    }

    /// Bit-exact 64-bit FNV-1a checksum over all learnable parameters of this organ.
    pub fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(6 * DD + 2 * S * D + 8 * D + 2);
        flat.extend_from_slice(&self.bos);
        flat.extend_from_slice(&self.l1);
        flat.extend_from_slice(&self.r1);
        flat.extend_from_slice(&self.l2);
        flat.extend_from_slice(&self.r2);
        flat.extend_from_slice(&self.p8);
        flat.extend_from_slice(&self.q8);
        flat.extend_from_slice(&self.w_src);
        flat.extend_from_slice(&self.w_gap);
        flat.extend_from_slice(&self.q_event);
        for v in &self.v_reg {
            flat.extend_from_slice(v);
        }
        for v in &self.v_dir {
            flat.extend_from_slice(v);
        }
        flat.push(self.tau1);
        flat.push(self.tau2);
        flat.push(self.forget_logit);
        checksum_f64_slice(&flat)
    }

    pub fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen_checksum.is_some()
    }

    pub fn frozen_checksum(&self) -> Option<u64> {
        self.frozen_checksum
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        match self.frozen_checksum {
            Some(expected) => self.checksum() == expected,
            None => true,
        }
    }

    /// Restore a persisted frozen checksum and hard-verify bit-exact `0-bit` fidelity.
    pub fn restore_and_verify_frozen(&mut self, frozen_ck: Option<u64>) -> Result<(), String> {
        if let Some(expected) = frozen_ck {
            let actual = self.checksum();
            if actual != expected {
                return Err(format!(
                    "ClampedRelay4096 0-bit checksum mismatch: expected {:#x}, got {:#x}",
                    expected, actual
                ));
            }
        }
        self.frozen_checksum = frozen_ck;
        Ok(())
    }

    // ========================================================================
    // 1. Mainline Fusion Interface with `DecoupledBridgeQK64`
    // ========================================================================

    /// Compute dual-anchor sparse `ReLU²` QK token weights `√(s_ik · s_mk)` from a mainline
    /// [`DecoupledBridgeQK64`] shell.
    ///
    /// - When `mask_tgt == true` (training or masked RK-3 inference), position `tgt_m` is replaced
    ///   by `bridge.q_slot` so there is ZERO target-entity leakage.
    /// - When `mask_tgt == false` (full-sentence RK-1B / RK-4 bridge readout), all tokens are visible.
    /// - If every QK link is silent on extreme OOV, falls back cleanly to relative-order region weights.
    pub fn dual_anchor_qk_weights(
        bridge: &DecoupledBridgeQK64,
        ys: &[Vec64],
        src_i: usize,
        tgt_m: usize,
        mask_tgt: bool,
    ) -> Vec<f64> {
        let n = ys.len();
        let mut inp = ys.to_vec();
        if mask_tgt && tgt_m < n {
            inp[tgt_m] = bridge.q_slot;
        }
        let pass = bridge.forward_qk_pass(&inp);
        let mut ws = vec![0.0; n];
        let mut max_w = 0.0f64;
        for k in 0..n {
            if k == src_i || k == tgt_m {
                continue;
            }
            let s_ik = 0.5 * (pass.a[src_i * n + k] + pass.a[k * n + src_i]);
            let s_mk = 0.5 * (pass.a[tgt_m * n + k] + pass.a[k * n + tgt_m]);
            let a_br = ((s_ik * s_mk + 1e-8).sqrt() - 1e-4).max(0.0);
            ws[k] = a_br;
            if a_br > max_w {
                max_w = a_br;
            }
        }
        if max_w < 1e-4 {
            let lo = src_i.min(tgt_m);
            let hi = src_i.max(tgt_m);
            for k in 0..n {
                if k != src_i && k != tgt_m {
                    ws[k] = if k > lo && k < hi { 0.5 } else { 0.1 };
                }
            }
        }
        ws
    }

    /// Score similarity between two `(sp -> op)` relation readouts strictly inside each organ's
    /// local space (ZERO cross-space vector addition `v_A + v_B`!).
    pub fn score_fused_local_cos(
        ro_main_a: &BridgeReadout,
        ro_main_b: &BridgeReadout,
        mu_main: &Vec64,
        ro_clamp_a: &ClampedBridgeReadout,
        ro_clamp_b: &ClampedBridgeReadout,
        mu_clamp: &Vec64,
        main_weight: f64,
        clamp_weight: f64,
    ) -> f64 {
        let c_main = centered_cos64(&ro_main_a.r_sem, &ro_main_b.r_sem, mu_main);
        let c_clamp = centered_cos64(&ro_clamp_a.r_sem, &ro_clamp_b.r_sem, mu_clamp);
        main_weight * c_main + clamp_weight * c_clamp
    }

    // ========================================================================
    // 2. Path A: Whole-Sentence In-Table Orthogonal Spotlight + 8×8 Tree Crystallizer
    // ========================================================================

    /// Build the ephemeral `64×64` table (`Z_0 -> [2-beam Gram-Schmidt Spotlight] -> Z_1 -> Z_2`).
    ///
    /// - When `q_spot` is `Some(q)`, illuminates `Z_0` along the 2D orthonormal span of `(L_1 q, R_1 q)`
    ///   AFTER lossless whole-sentence `Z_0` construction and BEFORE `S^{4095}` unit-sphere alignment.
    /// - When `q_spot` is `None`, automatically uses the self-curiosity beam `self.q_event`.
    pub fn forward_spotlight_table(
        &self,
        ys: &[Vec64],
        q_spot: Option<&Vec64>,
    ) -> ClampedTableCache {
        let n = ys.len();
        let mut ps = Vec::with_capacity(n);
        let mut as_ = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;

        for y in ys {
            ps.push(p);
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, y);
            for i in 0..D {
                let ai = a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += ai * b[j];
                }
            }
            as_.push(a);
            bs.push(b);
            let mut next_p = [0.0; D];
            for d in 0..D {
                next_p[d] = self.cfg.rel_decay * p[d] + y[d];
            }
            p = next_p;
        }

        let q_vec = match q_spot {
            Some(q) => *q,
            None => self.q_event,
        };

        let (a1, u1, d1, a2, u2, d2, c12, w2, u2_hat, d2_hat, v1, v2, z_spot) =
            if self.cfg.use_spotlight {
                let a1 = matvec64(&self.l1, &q_vec);
                let (u1, d1) = smooth_unit64(&a1);
                let a2 = matvec64(&self.r1, &q_vec);
                let (u2, d2) = smooth_unit64(&a2);
                let c12 = dot64(&u1, &u2);
                let mut w2 = [0.0; D];
                for i in 0..D {
                    w2[i] = u2[i] - c12 * u1[i];
                }
                let (u2_hat, d2_hat) = smooth_unit64(&w2);
                let v1 = matvec64_t(&z0, &u1);
                let v2 = matvec64_t(&z0, &u2_hat);
                let mut zs = vec![0.0; DD];
                for i in 0..D {
                    let u1i = u1[i];
                    let u2i = u2_hat[i];
                    let row = &mut zs[i * D..(i + 1) * D];
                    for j in 0..D {
                        row[j] = u1i * v1[j] + u2i * v2[j];
                    }
                }
                (a1, u1, d1, a2, u2, d2, c12, w2, u2_hat, d2_hat, v1, v2, zs)
            } else {
                (
                    [0.0; D],
                    [0.0; D],
                    1.0,
                    [0.0; D],
                    [0.0; D],
                    1.0,
                    0.0,
                    [0.0; D],
                    [0.0; D],
                    1.0,
                    [0.0; D],
                    [0.0; D],
                    z0.clone(),
                )
            };

        let (z_spot_norm, z_spot_den) = smooth_unit4096(&z_spot);
        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = relu2_fwd(z_spot_norm[i], self.tau1);
        }

        let (t_mat, nnz_z1) = sparse_mul_lz(&self.l2, &z1);
        let u_raw = sparse_mul_trt(&t_mat, &self.r2);
        let (u_norm, u_den) = smooth_unit4096(&u_raw);

        let mut z2 = vec![0.0; DD];
        let mut nnz_z2 = 0usize;
        for i in 0..DD {
            let v = relu2_fwd(u_norm[i], self.tau2);
            if v != 0.0 {
                nnz_z2 += 1;
            }
            z2[i] = v;
        }

        ClampedTableCache {
            ps,
            as_,
            bs,
            z0,
            used_spotlight: self.cfg.use_spotlight,
            q_spot: q_vec,
            a1,
            u1,
            d1,
            a2,
            u2,
            d2,
            c12,
            w2,
            u2_hat,
            d2_hat,
            v1,
            v2,
            z_spot,
            z_spot_norm,
            z_spot_den,
            z1,
            t_mat,
            u_raw,
            u_norm,
            u_den,
            z2,
            nnz_z1,
            nnz_z2,
        }
    }

    /// Crystallize an ephemeral `64×64` table `Z_2` into a 64-float unit vector `r_sem`
    /// and an invertible `8×8` `GL(8)` operator `I_8 + alpha * M(r_sem)` for tree nesting.
    pub fn crystallize_table_to_gl8(&self, cache: &ClampedTableCache, alpha: f64) -> (Mat8, Vec64) {
        let raw_r = crystallize_p8_z2_q8t(&self.p8, &cache.z2, &self.q8);
        let (r_sem, _) = smooth_unit64(&raw_r);
        (bridge64_to_gl8(&r_sem, alpha), r_sem)
    }

    /// Exact analytical backward pass from `g_z2` through Stage 2, Stage 1, optional 2-beam
    /// Gram-Schmidt orthogonal spotlight, and `O(n)` lossless prefix-sum `Z_0`.
    fn backward_spotlight_from_z2(
        &self,
        ys: &[Vec64],
        cache: &ClampedTableCache,
        g_z2: &[f64],
        grad: &mut ClampedRelayGrad,
        accum_q_event: bool,
    ) {
        // 1. Stage 2 ReLU² + S^{4095}
        let mut g_u_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(cache.u_norm[i], self.tau2, g_z2[i]);
            g_u_norm[i] = gx;
            grad.tau2 += gt;
        }
        let g_u_raw = smooth_unit4096_bwd(&cache.u_raw, cache.u_den, &g_u_norm);

        // U_raw = T * R2^T, T = L2 * Z1
        let g_t = matmul64(&g_u_raw, &self.r2);
        let g_r2 = matmul64_at(&g_u_raw, &cache.t_mat);
        let g_l2 = matmul64_bt(&g_t, &cache.z1);
        let g_z1 = matmul64_at(&self.l2, &g_t);
        for i in 0..DD {
            grad.l2[i] += g_l2[i];
            grad.r2[i] += g_r2[i];
        }

        // 2. Stage 1 ReLU² + S^{4095}
        let mut g_zspot_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(cache.z_spot_norm[i], self.tau1, g_z1[i]);
            g_zspot_norm[i] = gx;
            grad.tau1 += gt;
        }
        let g_zspot = smooth_unit4096_bwd(&cache.z_spot, cache.z_spot_den, &g_zspot_norm);

        // 3. Optional 2-beam Gram-Schmidt orthogonal spotlight backward
        let g_z0 = if cache.used_spotlight {
            let mut g_u1 = matvec64(&g_zspot, &cache.v1);
            let g_v1 = matvec64_t(&g_zspot, &cache.u1);
            let mut g_u2_hat = matvec64(&g_zspot, &cache.v2);
            let g_v2 = matvec64_t(&g_zspot, &cache.u2_hat);

            let mut gz0 = vec![0.0; DD];
            for i in 0..D {
                let u1i = cache.u1[i];
                let u2i = cache.u2_hat[i];
                let row = &mut gz0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = u1i * g_v1[j] + u2i * g_v2[j];
                }
            }
            let z0_gv1 = matvec64(&cache.z0, &g_v1);
            let z0_gv2 = matvec64(&cache.z0, &g_v2);
            for i in 0..D {
                g_u1[i] += z0_gv1[i];
                g_u2_hat[i] += z0_gv2[i];
            }

            let g_w2 = smooth_unit64_bwd(&cache.w2, cache.d2_hat, &g_u2_hat);
            let dot_gw2_u1 = dot64(&g_w2, &cache.u1);
            let mut g_u2 = [0.0; D];
            for i in 0..D {
                g_u2[i] = g_w2[i] - dot_gw2_u1 * cache.u1[i];
                g_u1[i] += -dot_gw2_u1 * cache.u2[i] - cache.c12 * g_w2[i];
            }

            let g_a1 = smooth_unit64_bwd(&cache.a1, cache.d1, &g_u1);
            let g_a2 = smooth_unit64_bwd(&cache.a2, cache.d2, &g_u2);
            for i in 0..D {
                let ga1i = g_a1[i];
                let ga2i = g_a2[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                let r1_row = &mut grad.r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += ga1i * cache.q_spot[j];
                    r1_row[j] += ga2i * cache.q_spot[j];
                }
            }
            if accum_q_event {
                let gq1 = matvec64_t(&self.l1, &g_a1);
                let gq2 = matvec64_t(&self.r1, &g_a2);
                for i in 0..D {
                    grad.q_event[i] += gq1[i] + gq2[i];
                }
            }
            gz0
        } else {
            g_zspot
        };

        // 4. O(n) prefix-sum Z_0 backward
        let mut g_p_next = [0.0; D];
        for idx in (0..ys.len()).rev() {
            let g_a = matvec64(&g_z0, &cache.bs[idx]);
            let g_b = matvec64_t(&g_z0, &cache.as_[idx]);
            for i in 0..D {
                let gai = g_a[i];
                let gbi = g_b[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                let r1_row = &mut grad.r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += gai * cache.ps[idx][j];
                    r1_row[j] += gbi * ys[idx][j];
                }
            }
            let g_p_cur = matvec64_t(&self.l1, &g_a);
            for d in 0..D {
                g_p_next[d] = g_p_cur[d] + self.cfg.rel_decay * g_p_next[d];
            }
        }
        for d in 0..D {
            grad.bos[d] += g_p_next[d];
        }
    }

    /// Exact loss & analytical gradient for directional readout from the spotlighted 4,096D table.
    pub fn spotlight_readout_loss_and_grad(
        &self,
        ys: &[Vec64],
        q_spot: Option<&Vec64>,
        q_read: &Vec64,
        forward_dir: bool,
        target: &Vec64,
        negs: &[Vec64],
    ) -> (f64, ClampedRelayGrad) {
        let cache = self.forward_spotlight_table(ys, q_spot);
        let raw_v = cache.readout(q_read, forward_dir);
        let (u_v, den_v) = smooth_unit64(&raw_v);

        let mut loss = 1.0 - dot64(&u_v, target);
        let mut g_u = [0.0; D];
        for d in 0..D {
            g_u[d] = -target[d];
        }
        for neg in negs {
            let v = dot64(&u_v, neg) - 0.10;
            if v > 0.0 {
                loss += 0.5 * v * v;
                for d in 0..D {
                    g_u[d] += v * neg[d];
                }
            }
        }
        let g_raw_v = smooth_unit64_bwd(&raw_v, den_v, &g_u);

        let mut g_z2 = vec![0.0; DD];
        if forward_dir {
            // raw_v[j] = sum_i Z2[i, j] * q_read[i]
            for i in 0..D {
                let qi = q_read[i];
                let row = &mut g_z2[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = qi * g_raw_v[j];
                }
            }
        } else {
            // raw_v[i] = sum_j Z2[i, j] * q_read[j]
            for i in 0..D {
                let gi = g_raw_v[i];
                let row = &mut g_z2[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] = gi * q_read[j];
                }
            }
        }

        let mut grad = ClampedRelayGrad::zeros();
        self.backward_spotlight_from_z2(ys, &cache, &g_z2, &mut grad, q_spot.is_none());
        (loss, grad)
    }

    /// Exact loss & analytical gradient for `8×8` crystallization (`P_8 · Z_2 · Q_8^T -> r_sem`)
    /// from the spotlighted 4,096D table.
    pub fn spotlight_crystallize_loss_and_grad(
        &self,
        ys: &[Vec64],
        q_spot: Option<&Vec64>,
        target_r: &Vec64,
    ) -> (f64, ClampedRelayGrad) {
        let cache = self.forward_spotlight_table(ys, q_spot);
        let raw_r = crystallize_p8_z2_q8t(&self.p8, &cache.z2, &self.q8);
        let (r_sem, den_r) = smooth_unit64(&raw_r);

        let loss = 1.0 - dot64(&r_sem, target_r);
        let mut g_r = [0.0; D];
        for d in 0..D {
            g_r[d] = -target_r[d];
        }
        let g_raw_r = smooth_unit64_bwd(&raw_r, den_r, &g_r);

        let mut grad = ClampedRelayGrad::zeros();
        let g_z2 = backward_p8_z2_q8t(&self.p8, &cache.z2, &self.q8, &g_raw_r, &mut grad);
        self.backward_spotlight_from_z2(ys, &cache, &g_z2, &mut grad, q_spot.is_none());
        (loss, grad)
    }

    /// Zero-parameter bidirectional Gödel `min` meet-in-the-middle bridge discovery over lossless `Z_0`.
    /// Returns `(best_bridge_token_idx, best_score, all_token_scores)` for linking query `q1` (e.g.
    /// narrator event) to query `q2` (e.g. embedded historical event) without pre-filtering tokens.
    pub fn score_bidirectional_meet(
        &self,
        ys: &[Vec64],
        q1: &Vec64,
        q2: &Vec64,
    ) -> (usize, f64, Vec<f64>) {
        let n = ys.len();
        if n == 0 {
            return (0, 0.0, Vec::new());
        }
        // Build lossless Z_0 on the raw sequence
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;
        for y in ys {
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, y);
            for i in 0..D {
                let ai = a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += ai * b[j];
                }
            }
            for d in 0..D {
                p[d] = self.cfg.rel_decay * p[d] + y[d];
            }
        }
        // Forward from q1 (`L1 q1 -> Z0^T -> R1^T`) & backward from q2 (`R1 q2 -> Z0 -> L1^T`)
        let lq1 = normalize64(&matvec64(&self.l1, q1));
        let rq2 = normalize64(&matvec64(&self.r1, q2));
        let fwd_r = normalize64(&matvec64_t(&z0, &lq1));
        let bwd_l = normalize64(&matvec64(&z0, &rq2));

        let mut scores = vec![0.0; n];
        let mut best_idx = 0usize;
        let mut best_score = -1.0f64;
        for (idx, y) in ys.iter().enumerate() {
            let ry = normalize64(&matvec64(&self.r1, y));
            let ly = normalize64(&matvec64(&self.l1, y));
            // Gödel min of forward arrival from q1 and backward arrival from q2 (both sparse ReLU²)
            let s_fwd = dot64(&fwd_r, &ry).max(0.0).powi(2);
            let s_bwd = dot64(&bwd_l, &ly).max(0.0).powi(2);
            let meet = s_fwd.min(s_bwd);
            scores[idx] = meet;
            if meet > best_score {
                best_score = meet;
                best_idx = idx;
            }
        }
        (best_idx, best_score, scores)
    }

    // ========================================================================
    // 2.5. Backward Gap-Driven Clue Recovery (`q_gap -> Frozen Z_0 (⊥ Pass 1)` + Bilateral Recall)
    // ========================================================================

    /// Build the lossless whole-sequence `Z_0` table ONCE in `O(n)` (`decay` controls local event memory).
    /// Shared across Pass-1 fast spotlight and Pass-2 backward gap recovery with ZERO re-encoding.
    pub fn build_frozen_z0(&self, ys: &[Vec64], decay: f64) -> FrozenZ0Table {
        let n = ys.len();
        let mut ps = Vec::with_capacity(n);
        let mut as_ = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;

        for y in ys {
            ps.push(p);
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, y);
            for i in 0..D {
                let ai = a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += ai * b[j];
                }
            }
            as_.push(a);
            bs.push(b);
            let mut next_p = [0.0; D];
            for d in 0..D {
                next_p[d] = decay * p[d] + y[d];
            }
            p = next_p;
        }
        FrozenZ0Table { z0, ps, as_, bs }
    }

    /// Distance-agnostic content-gated `Z_0` table builder (`O(n)`):
    /// - Silent / glue tokens (`token_w[t] <= 1e-8`) write `0` noise into `Z_0` and pass the
    ///   prefix state `p` forward with `keep = 1.0` (**ZERO physical-distance decay** across
    ///   arbitrarily many intervening modifiers/fillers!).
    /// - Active content/switch tokens advance the event prefix via the **learnable** `active_forget_rate()`:
    ///   `keep = 1.0 - f_base * w_t.clamp(0.0, 1.0)`.
    pub fn build_frozen_z0_gated(&self, ys: &[Vec64], token_w: &[f64]) -> FrozenZ0Table {
        let n = ys.len();
        let mut ps = Vec::with_capacity(n);
        let mut as_ = Vec::with_capacity(n);
        let mut bs = Vec::with_capacity(n);
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;
        let f_base = self.active_forget_rate();

        for (t, y) in ys.iter().enumerate() {
            let wt = token_w.get(t).copied().unwrap_or(1.0).max(0.0);
            ps.push(p);
            if wt <= 1e-8 {
                as_.push([0.0; D]);
                bs.push([0.0; D]);
                // Exact lossless skip: `p` is 100% preserved regardless of physical distance!
                continue;
            }
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, y);
            for i in 0..D {
                let wai = wt * a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += wai * b[j];
                }
            }
            as_.push(a);
            bs.push(b);
            let keep = 1.0 - f_base * wt.clamp(0.0, 1.0);
            let mut next_p = [0.0; D];
            for d in 0..D {
                next_p[d] = keep * p[d] + wt * y[d];
            }
            p = next_p;
        }
        FrozenZ0Table { z0, ps, as_, bs }
    }

    /// Encode an inner-layer residual / gap vector `r_gap` into a unit gap query `q_gap`.
    pub fn encode_gap_query(&self, r_gap: &Vec64) -> Vec64 {
        smooth_unit64(&matvec64(&self.w_gap, r_gap)).0
    }

    /// Run a sharp rank-1 orthogonal-complement (`u_l ⊥ exclude_l`) backward gap recovery pass
    /// on an ALREADY-BUILT [`FrozenZ0Table`] — ZERO re-encoding, ZERO global `tau` relaxation,
    /// and strictly non-amplifying `soft_cap4096` + `soft_cap64` (zero free energy on absent-clue traps!).
    pub fn recover_from_frozen_z0(
        &self,
        fz: &FrozenZ0Table,
        q_gap: &Vec64,
        exclude_l: &[Vec64],
        soft_cap_r: f64,
    ) -> GapRecoveryReadout {
        let a1 = matvec64(&self.l1, q_gap);
        let (_, u_l, _) = gs_orth_against(&a1, exclude_l);
        let v_l = matvec64_t(&fz.z0, &u_l);
        let mut z_spot = vec![0.0; DD];
        for i in 0..D {
            let uli = u_l[i];
            let row = &mut z_spot[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = uli * v_l[j];
            }
        }
        let (z_spot_cap, _) = soft_cap4096(&z_spot, 1.0);
        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = relu2_fwd(z_spot_cap[i], self.tau1);
        }
        let (t_mat, nnz_z1) = sparse_mul_lz(&self.l2, &z1);
        let u_raw = sparse_mul_trt(&t_mat, &self.r2);
        let (u_norm, _) = smooth_unit4096(&u_raw);
        let mut z2 = vec![0.0; DD];
        for i in 0..DD {
            z2[i] = relu2_fwd(u_norm[i], self.tau2);
        }
        let raw_v = matvec64_t(&z2, q_gap);
        let (v_cap, _) = soft_cap64(&raw_v, soft_cap_r);
        let energy = norm64(&v_cap);
        let z1_sparsity = 1.0 - nnz_z1 as f64 / DD as f64;
        GapRecoveryReadout {
            u_l,
            raw_v,
            v_cap,
            energy,
            z1_sparsity,
            live_table_floats: 0,
        }
    }

    /// Exact differentiable backward gap recovery loss & analytical gradient through
    /// `W_gap -> (u_l ⊥ pass1_l) -> soft_cap4096 -> Z_1 -> Z_2 -> soft_cap64 -> GL(8)` non-commutative
    /// composition `M_final = (I_8 + alpha * M(v_cap)) · M_p1` (ZERO vector addition!).
    #[allow(clippy::too_many_arguments)]
    pub fn gap_recovery_loss_and_grad(
        &self,
        ys: &[Vec64],
        decay: f64,
        pass1_l: &[Vec64],
        r_gap: &Vec64,
        m_p1: &Mat8,
        target_m_final: &Mat8,
        gl8_alpha: f64,
        soft_cap_r: f64,
        is_absent_trap: bool,
    ) -> (f64, ClampedRelayGrad) {
        let fz = self.build_frozen_z0(ys, decay);
        let raw_q = matvec64(&self.w_gap, r_gap);
        let (q_gap, den_q) = smooth_unit64(&raw_q);

        let a1 = matvec64(&self.l1, &q_gap);
        let (w1, u_l, d1) = gs_orth_against(&a1, pass1_l);
        let v_l = matvec64_t(&fz.z0, &u_l);
        let mut z_spot = vec![0.0; DD];
        for i in 0..D {
            let uli = u_l[i];
            let row = &mut z_spot[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = uli * v_l[j];
            }
        }
        let (z_spot_cap, z_spot_den) = soft_cap4096(&z_spot, 1.0);
        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = relu2_fwd(z_spot_cap[i], self.tau1);
        }
        let (t_mat, _) = sparse_mul_lz(&self.l2, &z1);
        let u_raw = sparse_mul_trt(&t_mat, &self.r2);
        let (u_norm, u_den) = smooth_unit4096(&u_raw);
        let mut z2 = vec![0.0; DD];
        for i in 0..DD {
            z2[i] = relu2_fwd(u_norm[i], self.tau2);
        }
        let raw_v = matvec64_t(&z2, &q_gap);
        let (v_cap, cap_den) = soft_cap64(&raw_v, soft_cap_r);

        let m_rec = bridge64_to_gl8(&v_cap, gl8_alpha);
        let m_final = mat8_mul(&m_rec, m_p1);

        let (loss, g_v_cap) = if is_absent_trap {
            (0.5 * dot64(&v_cap, &v_cap), v_cap)
        } else {
            let diff = mat8_sub(&m_final, target_m_final);
            let l = 0.5 * mat8_frob2(&diff);
            let mut g_v = [0.0; D];
            for a in 0..S {
                for b in 0..S {
                    let mut acc = 0.0;
                    for c in 0..S {
                        acc += diff[a][c] * m_p1[b][c];
                    }
                    g_v[a * S + b] = gl8_alpha * acc;
                }
            }
            (l, g_v)
        };

        let mut grad = ClampedRelayGrad::zeros();
        let g_raw_v = soft_cap64_bwd(&raw_v, cap_den, soft_cap_r, &g_v_cap);

        let mut g_z2 = vec![0.0; DD];
        let mut g_q_gap = matvec64(&z2, &g_raw_v);
        for i in 0..D {
            let qi = q_gap[i];
            let row = &mut g_z2[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = qi * g_raw_v[j];
            }
        }

        let mut g_u_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(u_norm[i], self.tau2, g_z2[i]);
            g_u_norm[i] = gx;
            grad.tau2 += gt;
        }
        let g_u_raw = smooth_unit4096_bwd(&u_raw, u_den, &g_u_norm);
        let g_t = matmul64(&g_u_raw, &self.r2);
        let g_r2 = matmul64_at(&g_u_raw, &t_mat);
        let g_l2 = matmul64_bt(&g_t, &z1);
        let g_z1 = matmul64_at(&self.l2, &g_t);
        for i in 0..DD {
            grad.l2[i] += g_l2[i];
            grad.r2[i] += g_r2[i];
        }

        let mut g_zspot_cap = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(z_spot_cap[i], self.tau1, g_z1[i]);
            g_zspot_cap[i] = gx;
            grad.tau1 += gt;
        }
        let g_zspot = soft_cap4096_bwd(&z_spot, z_spot_den, 1.0, &g_zspot_cap);

        let mut g_ul = matvec64(&g_zspot, &v_l);
        let g_vl = matvec64_t(&g_zspot, &u_l);
        let mut g_z0 = vec![0.0; DD];
        for i in 0..D {
            let uli = u_l[i];
            let row = &mut g_z0[i * D..(i + 1) * D];
            for j in 0..D {
                row[j] = uli * g_vl[j];
            }
        }
        let z0_gvl = matvec64(&fz.z0, &g_vl);
        for i in 0..D {
            g_ul[i] += z0_gvl[i];
        }

        let g_a1 = gs_orth_bwd_raw(&w1, d1, pass1_l, &g_ul);
        for i in 0..D {
            let ga1i = g_a1[i];
            let l1_row = &mut grad.l1[i * D..(i + 1) * D];
            for j in 0..D {
                l1_row[j] += ga1i * q_gap[j];
            }
        }
        let gq1 = matvec64_t(&self.l1, &g_a1);
        for i in 0..D {
            g_q_gap[i] += gq1[i];
        }

        let g_raw_q = smooth_unit64_bwd(&raw_q, den_q, &g_q_gap);
        for i in 0..D {
            let grqi = g_raw_q[i];
            let wrow = &mut grad.w_gap[i * D..(i + 1) * D];
            for j in 0..D {
                wrow[j] += grqi * r_gap[j];
            }
        }

        let mut g_p_next = [0.0; D];
        for idx in (0..ys.len()).rev() {
            let g_a = matvec64(&g_z0, &fz.bs[idx]);
            let g_b = matvec64_t(&g_z0, &fz.as_[idx]);
            for i in 0..D {
                let gai = g_a[i];
                let gbi = g_b[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                let r1_row = &mut grad.r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += gai * fz.ps[idx][j];
                    r1_row[j] += gbi * ys[idx][j];
                }
            }
            let g_p_cur = matvec64_t(&self.l1, &g_a);
            for d in 0..D {
                g_p_next[d] = g_p_cur[d] + decay * g_p_next[d];
            }
        }
        for d in 0..D {
            grad.bos[d] += g_p_next[d];
        }
        (loss, grad)
    }

    /// True bilateral `Z_0` presence probe (`u_L = unit(L_1 q_gap)` on rows + `u_R = unit(R_1 q_gap)`
    /// on columns, subtracting overlap `u_L^T Z_0 u_R`) for cross-paragraph Hippocampus recall.
    /// Catches foreshadowing concepts identically whether they sit at the start, middle, OR final token!
    /// Returns `(non_amplifying_score, best_resonating_token_idx)`.
    pub fn score_bilateral_episode_presence(&self, ys: &[Vec64], q_gap: &Vec64) -> (f64, usize) {
        if ys.is_empty() {
            return (0.0, 0);
        }
        let fz = self.build_frozen_z0(ys, self.cfg.rel_decay);
        self.score_bilateral_presence_on_fz(&fz, ys, q_gap)
    }

    /// Distance-agnostic content-gated bilateral `Z_0` episode presence scoring:
    /// ignores intervening `Glue`/filler tokens (`token_w[t] == 0`) with zero physical-distance decay!
    pub fn score_bilateral_episode_presence_gated(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
        q_gap: &Vec64,
    ) -> (f64, usize) {
        if ys.is_empty() {
            return (0.0, 0);
        }
        let fz = self.build_frozen_z0_gated(ys, token_w);
        self.score_bilateral_presence_on_fz(&fz, ys, q_gap)
    }

    fn score_bilateral_presence_on_fz(
        &self,
        fz: &FrozenZ0Table,
        ys: &[Vec64],
        q_gap: &Vec64,
    ) -> (f64, usize) {
        let f_z0 = fz.z0.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-8);
        let u_l = smooth_unit64(&matvec64(&self.l1, q_gap)).0;
        let u_r = smooth_unit64(&matvec64(&self.r1, q_gap)).0;
        let v_l = matvec64_t(&fz.z0, &u_l);
        let v_r = matvec64(&fz.z0, &u_r);
        let s_lr = dot64(&u_l, &v_r);
        let f_bi = (dot64(&v_l, &v_l) + dot64(&v_r, &v_r) - s_lr * s_lr)
            .max(0.0)
            .sqrt();
        let ratio = f_bi / f_z0;

        let mut best_t = 0usize;
        let mut best_c = -1.0f64;
        for (ti, y) in ys.iter().enumerate() {
            let c = cos64(y, q_gap);
            if c > best_c {
                best_c = c;
                best_t = ti;
            }
        }
        // Length-aware bilateral Z0 presence floor (`~0.35 / sqrt(L)` clamped to `[0.08, 0.22]`):
        // prevents trained/sharper L1/R1 projections on longer episodes from starving true clues
        // while keeping `y_gate` (`best_c > 0.35`) strictly zero on absent mystery episodes!
        let tau_bi = (0.35 / (ys.len().max(2) as f64).sqrt()).clamp(0.08, 0.22);
        let z_gate = (ratio - tau_bi).max(0.0);
        let y_gate = (best_c - 0.35).max(0.0).powi(2);
        (z_gate * y_gate, best_t)
    }

    // ========================================================================
    // 3. Path B: Fused Dual-Anchor QK-Gated Clamped Bridge + 8×8 Crystallizer
    // ========================================================================

    fn extract_fused_bridge_cache(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
        src_i: usize,
        tgt_m: usize,
    ) -> FusedBridgeCache {
        let mut c_vecs = Vec::with_capacity(ys.len());
        let mut c_regs = Vec::with_capacity(ys.len());
        let mut c_ws = Vec::with_capacity(ys.len());
        for k in 0..ys.len() {
            if k == src_i || k == tgt_m {
                continue;
            }
            let wk = token_w[k];
            if wk <= 1e-6 {
                continue;
            }
            let reg = rel_region_idx(k, src_i, tgt_m);
            let mut ck = [0.0; D];
            for d in 0..D {
                ck[d] = ys[k][d] + self.v_reg[reg][d];
            }
            c_vecs.push(ck);
            c_regs.push(reg);
            c_ws.push(wk);
        }

        let mut ps = Vec::with_capacity(c_vecs.len());
        let mut as_ = Vec::with_capacity(c_vecs.len());
        let mut bs = Vec::with_capacity(c_vecs.len());
        let mut z0 = vec![0.0; DD];
        let mut p = self.bos;
        let f_base = self.active_forget_rate();

        for idx in 0..c_vecs.len() {
            let wk = c_ws[idx];
            ps.push(p);
            let a = matvec64(&self.l1, &p);
            let b = matvec64(&self.r1, &c_vecs[idx]);
            for i in 0..D {
                let wai = wk * a[i];
                let row = &mut z0[i * D..(i + 1) * D];
                for j in 0..D {
                    row[j] += wai * b[j];
                }
            }
            as_.push(a);
            bs.push(b);
            let keep = 1.0 - f_base * wk.clamp(0.0, 1.0);
            let mut next_p = [0.0; D];
            for d in 0..D {
                next_p[d] = keep * p[d] + wk * c_vecs[idx][d];
            }
            p = next_p;
        }

        let (z0_norm, z0_den) = smooth_unit4096(&z0);
        let mut z1 = vec![0.0; DD];
        for i in 0..DD {
            z1[i] = relu2_fwd(z0_norm[i], self.tau1);
        }

        let (t_mat, nnz_z1) = sparse_mul_lz(&self.l2, &z1);
        let u_raw = sparse_mul_trt(&t_mat, &self.r2);
        let (u_norm, u_den) = smooth_unit4096(&u_raw);

        let mut z2 = vec![0.0; DD];
        let mut nnz_z2 = 0usize;
        for i in 0..DD {
            let v = relu2_fwd(u_norm[i], self.tau2);
            if v != 0.0 {
                nnz_z2 += 1;
            }
            z2[i] = v;
        }

        let raw_r = crystallize_p8_z2_q8t(&self.p8, &z2, &self.q8);
        let (r_sem, den_r) = smooth_unit64(&raw_r);

        FusedBridgeCache {
            c_vecs,
            c_regs,
            c_ws,
            ps,
            as_,
            bs,
            z0,
            z0_norm,
            z0_den,
            z1,
            t_mat,
            u_raw,
            u_norm,
            u_den,
            z2,
            raw_r,
            r_sem,
            den_r,
            nnz_z1,
            nnz_z2,
        }
    }

    fn apply_unary_eq(
        &self,
        r_sem: &Vec64,
        y_src: &Vec64,
        dir: usize,
    ) -> (Vec64, Vec64, Vec64, Vec64, f64) {
        let x_vec = matvec64(&self.w_src, y_src);
        let p_bias = &self.v_dir[dir];
        let mut z_vec = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut s = x_vec[a * S + c];
                for b in 0..S {
                    s += p_bias[a * S + b] * x_vec[b * S + c];
                }
                z_vec[a * S + c] = s;
            }
        }
        let mut raw_eq = [0.0; D];
        for a in 0..S {
            for c in 0..S {
                let mut s = 0.0;
                for b in 0..S {
                    s += r_sem[a * S + b] * z_vec[b * S + c];
                }
                raw_eq[a * S + c] = s;
            }
        }
        let (u_eq, den_eq) = smooth_unit64(&raw_eq);
        (x_vec, z_vec, raw_eq, u_eq, den_eq)
    }

    /// Run the fused QK-gated 4,096D clamped bridge, crystallize into `r_sem` & `GL(8)`,
    /// and immediately drop every ephemeral 4,096D table (`live_table_floats == 0`).
    pub fn extract_gated_bridge_and_crystallize(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
        sp: usize,
        op: usize,
        gl8_alpha: f64,
    ) -> ClampedBridgeReadout {
        let dir = if sp < op { 0 } else { 1 };
        let cache = self.extract_fused_bridge_cache(ys, token_w, sp, op);
        let r_sem = cache.r_sem;
        let z1_sparsity = 1.0 - cache.nnz_z1 as f64 / DD as f64;
        let z2_sparsity = 1.0 - cache.nnz_z2 as f64 / DD as f64;
        drop(cache); // Explicitly free all 4,096D working tables immediately!

        let (_, _, _, u_eq, _) = self.apply_unary_eq(&r_sem, &ys[sp], dir);
        let mut bg = 0.0;
        let mut cnt = 0usize;
        for (t, y) in ys.iter().enumerate() {
            if t != sp && t != op {
                bg += cos64(&u_eq, y);
                cnt += 1;
            }
        }
        let bg_mean = if cnt > 0 { bg / cnt as f64 } else { 0.0 };
        let delta_progress = cos64(&u_eq, &ys[op]) - bg_mean;
        let gl8_op = bridge64_to_gl8(&r_sem, gl8_alpha);

        ClampedBridgeReadout {
            r_sem,
            u_eq,
            delta_progress,
            gl8_op,
            z1_sparsity,
            z2_sparsity,
            live_table_floats: 0,
        }
    }

    /// Exact unsupervised fused bridge equation loss & analytical gradients.
    pub fn bridge_loss_and_grad(
        &self,
        ys: &[Vec64],
        token_w: &[f64],
        src_i: usize,
        tgt_m: usize,
        negs: &[Vec64],
    ) -> (f64, ClampedRelayGrad) {
        let dir = if src_i < tgt_m { 0usize } else { 1usize };
        let cache = self.extract_fused_bridge_cache(ys, token_w, src_i, tgt_m);
        let (x_vec, z_vec, raw_eq, u_eq, den_eq) = self.apply_unary_eq(&cache.r_sem, &ys[src_i], dir);

        let target = &ys[tgt_m];
        let mut loss = 1.0 - dot64(&u_eq, target);
        let mut g_u = [0.0; D];
        for d in 0..D {
            g_u[d] = -target[d];
        }
        // Hard negative `ys[src_i]` prevents `M(r_sem)` from collapsing into identity `I_8`.
        let v_src = dot64(&u_eq, &ys[src_i]) - 0.10;
        if v_src > 0.0 {
            loss += 0.75 * v_src * v_src;
            let sc = 1.5 * v_src;
            for d in 0..D {
                g_u[d] += sc * ys[src_i][d];
            }
        }
        for neg in negs {
            let v = dot64(&u_eq, neg) - 0.10;
            if v > 0.0 {
                loss += 0.5 * v * v;
                for d in 0..D {
                    g_u[d] += v * neg[d];
                }
            }
        }

        let mut grad = ClampedRelayGrad::zeros();
        let g_raw_eq = smooth_unit64_bwd(&raw_eq, den_eq, &g_u);

        let mut g_r_sem = [0.0; D];
        let mut g_z_vec = [0.0; D];
        for a in 0..S {
            for b in 0..S {
                let mut sr = 0.0;
                for c in 0..S {
                    sr += g_raw_eq[a * S + c] * z_vec[b * S + c];
                    g_z_vec[b * S + c] += cache.r_sem[a * S + b] * g_raw_eq[a * S + c];
                }
                g_r_sem[a * S + b] = sr;
            }
        }

        let p_bias = &self.v_dir[dir];
        let mut g_x_vec = g_z_vec;
        for a in 0..S {
            for b in 0..S {
                let mut sp_val = 0.0;
                for c in 0..S {
                    sp_val += g_z_vec[a * S + c] * x_vec[b * S + c];
                    g_x_vec[b * S + c] += p_bias[a * S + b] * g_z_vec[a * S + c];
                }
                grad.v_dir[dir][a * S + b] += sp_val;
            }
        }
        for i in 0..D {
            let gxi = g_x_vec[i];
            let wrow = &mut grad.w_src[i * D..(i + 1) * D];
            for j in 0..D {
                wrow[j] += gxi * ys[src_i][j];
            }
        }

        // Backprop into `P_8 * Z_2 * Q_8^T`
        let g_raw_r = smooth_unit64_bwd(&cache.raw_r, cache.den_r, &g_r_sem);
        let g_z2 = backward_p8_z2_q8t(&self.p8, &cache.z2, &self.q8, &g_raw_r, &mut grad);

        // Stage 2 backward
        let mut g_u_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(cache.u_norm[i], self.tau2, g_z2[i]);
            g_u_norm[i] = gx;
            grad.tau2 += gt;
        }
        let g_u_raw = smooth_unit4096_bwd(&cache.u_raw, cache.u_den, &g_u_norm);

        let g_t = matmul64(&g_u_raw, &self.r2);
        let g_r2 = matmul64_at(&g_u_raw, &cache.t_mat);
        let g_l2 = matmul64_bt(&g_t, &cache.z1);
        let g_z1 = matmul64_at(&self.l2, &g_t);
        for i in 0..DD {
            grad.l2[i] += g_l2[i];
            grad.r2[i] += g_r2[i];
        }

        // Stage 1 backward
        let mut g_z0_norm = vec![0.0; DD];
        for i in 0..DD {
            let (gx, gt) = relu2_bwd(cache.z0_norm[i], self.tau1, g_z1[i]);
            g_z0_norm[i] = gx;
            grad.tau1 += gt;
        }
        let g_z0 = smooth_unit4096_bwd(&cache.z0, cache.z0_den, &g_z0_norm);

        // Prefix-sum Z_0 backward (distance-agnostic salience-gated keep = 1 - f_base * wk_clamped)
        let f_base = self.active_forget_rate();
        let df_dlogit = f_base * (1.0 - f_base);
        let mut g_p_next = [0.0; D];
        for idx in (0..cache.c_vecs.len()).rev() {
            let wk = cache.c_ws[idx];
            let wk_c = wk.clamp(0.0, 1.0);
            let keep = 1.0 - f_base * wk_c;
            let reg = cache.c_regs[idx];
            let g_a_raw = matvec64(&g_z0, &cache.bs[idx]);
            let g_b_raw = matvec64_t(&g_z0, &cache.as_[idx]);
            let mut g_a = [0.0; D];
            let mut g_b = [0.0; D];
            for d in 0..D {
                g_a[d] = wk * g_a_raw[d];
                g_b[d] = wk * g_b_raw[d];
            }
            for i in 0..D {
                let gai = g_a[i];
                let gbi = g_b[i];
                let l1_row = &mut grad.l1[i * D..(i + 1) * D];
                let r1_row = &mut grad.r1[i * D..(i + 1) * D];
                for j in 0..D {
                    l1_row[j] += gai * cache.ps[idx][j];
                    r1_row[j] += gbi * cache.c_vecs[idx][j];
                }
            }
            let g_p_cur = matvec64_t(&self.l1, &g_a);
            let g_c_cur = matvec64_t(&self.r1, &g_b);
            let mut g_keep = 0.0;
            for d in 0..D {
                g_keep += g_p_next[d] * cache.ps[idx][d];
                let g_cd = g_c_cur[d] + wk * g_p_next[d];
                grad.v_reg[reg][d] += g_cd;
                g_p_next[d] = g_p_cur[d] + keep * g_p_next[d];
            }
            grad.forget_logit += g_keep * (-wk_c) * df_dlogit;
        }
        for d in 0..D {
            grad.bos[d] += g_p_next[d];
        }
        (loss, grad)
    }

    /// Apply an analytical gradient step via per-parameter Adam.
    /// Panics if this organ is `0-bit` frozen!
    pub fn apply_grad(&mut self, grad: &ClampedRelayGrad, lr: f64) {
        assert!(
            !self.is_frozen(),
            "ClampedRelay4096 is 0-bit frozen and must not be mutated!"
        );
        self.opt_bos.step(&mut self.bos, &grad.bos, lr);
        self.opt_l1.step(&mut self.l1, &grad.l1, lr);
        self.opt_r1.step(&mut self.r1, &grad.r1, lr);
        self.opt_l2.step(&mut self.l2, &grad.l2, lr);
        self.opt_r2.step(&mut self.r2, &grad.r2, lr);
        self.opt_p8.step(&mut self.p8, &grad.p8, lr);
        self.opt_q8.step(&mut self.q8, &grad.q8, lr);
        self.opt_wsrc.step(&mut self.w_src, &grad.w_src, lr);
        self.opt_wgap.step(&mut self.w_gap, &grad.w_gap, lr);
        self.opt_qevent.step(&mut self.q_event, &grad.q_event, lr);
        for r in 0..4 {
            self.opt_vreg[r].step(&mut self.v_reg[r], &grad.v_reg[r], lr);
        }
        for d in 0..2 {
            self.opt_vdir[d].step(&mut self.v_dir[d], &grad.v_dir[d], lr);
        }
        let mut scalars = [self.tau1, self.tau2, self.forget_logit];
        self.opt_tau
            .step(&mut scalars, &[grad.tau1, grad.tau2, grad.forget_logit], lr * 0.25);
        self.tau1 = scalars[0].clamp(self.cfg.tau_min, self.cfg.tau_max);
        self.tau2 = scalars[1].clamp(self.cfg.tau_min, self.cfg.tau_max);
        self.forget_logit = scalars[2].clamp(-4.0, 4.0);
    }
}

// ============================================================================
// Pure Heap-Backed Dense & Sparse 64×64 Primitives
// ============================================================================

#[inline]
fn scale64(v: &Vec64, s: f64) -> Vec64 {
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = v[i] * s;
    }
    out
}

#[inline]
fn centered_cos64(a: &Vec64, b: &Vec64, mu: &Vec64) -> f64 {
    let mut ca = [0.0; D];
    let mut cb = [0.0; D];
    for i in 0..D {
        ca[i] = a[i] - mu[i];
        cb[i] = b[i] - mu[i];
    }
    cos64(&ca, &cb)
}

#[inline]
fn rel_region_idx(k: usize, src_i: usize, tgt_m: usize) -> usize {
    let lo = src_i.min(tgt_m);
    let hi = src_i.max(tgt_m);
    if k < lo {
        0
    } else if k > hi {
        3
    } else if src_i < tgt_m {
        1
    } else {
        2
    }
}

fn orth_mat64(rng: &mut Rng64) -> Vec<f64> {
    let protos = rng.orthogonal_prototypes(D);
    let mut out = vec![0.0; DD];
    for r in 0..D {
        out[r * D..(r + 1) * D].copy_from_slice(&protos[r]);
    }
    out
}

fn rand_rect_mat(rng: &mut Rng64, rows: usize, cols: usize, scale: f64) -> Vec<f64> {
    let s = scale / (cols as f64).sqrt();
    let mut out = vec![0.0; rows * cols];
    for v in &mut out {
        *v = rng.gauss() * s;
    }
    out
}

#[inline]
fn matvec64(m: &[f64], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for i in 0..D {
        let row = &m[i * D..(i + 1) * D];
        let mut s = 0.0;
        for j in 0..D {
            s += row[j] * x[j];
        }
        out[i] = s;
    }
    out
}

#[inline]
fn matvec64_t(m: &[f64], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for i in 0..D {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let row = &m[i * D..(i + 1) * D];
        for j in 0..D {
            out[j] += xi * row[j];
        }
    }
    out
}

fn sparse_mul_lz(l: &[f64], z: &[f64]) -> (Vec<f64>, usize) {
    let mut t = vec![0.0; DD];
    let mut nnz = 0usize;
    for k in 0..D {
        let zrow = &z[k * D..(k + 1) * D];
        let mut nz_cols: [(usize, f64); D] = [(0, 0.0); D];
        let mut cnt = 0usize;
        for c in 0..D {
            let v = zrow[c];
            if v != 0.0 {
                nz_cols[cnt] = (c, v);
                cnt += 1;
            }
        }
        nnz += cnt;
        if cnt == 0 {
            continue;
        }
        for r in 0..D {
            let lrk = l[r * D + k];
            let trow = &mut t[r * D..(r + 1) * D];
            for &(c, zkc) in &nz_cols[..cnt] {
                trow[c] += lrk * zkc;
            }
        }
    }
    (t, nnz)
}

fn sparse_mul_trt(t: &[f64], r_mat: &[f64]) -> Vec<f64> {
    let mut u = vec![0.0; DD];
    for i in 0..D {
        let trow = &t[i * D..(i + 1) * D];
        let mut nz_k: [(usize, f64); D] = [(0, 0.0); D];
        let mut cnt = 0usize;
        for k in 0..D {
            let v = trow[k];
            if v != 0.0 {
                nz_k[cnt] = (k, v);
                cnt += 1;
            }
        }
        if cnt == 0 {
            continue;
        }
        let urow = &mut u[i * D..(i + 1) * D];
        for j in 0..D {
            let rrow = &r_mat[j * D..(j + 1) * D];
            let mut s = 0.0;
            for &(k, tik) in &nz_k[..cnt] {
                s += tik * rrow[k];
            }
            urow[j] = s;
        }
    }
    u
}

fn matmul64(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; DD];
    for i in 0..D {
        let arow = &a[i * D..(i + 1) * D];
        let crow = &mut c[i * D..(i + 1) * D];
        for k in 0..D {
            let aik = arow[k];
            if aik == 0.0 {
                continue;
            }
            let brow = &b[k * D..(k + 1) * D];
            for j in 0..D {
                crow[j] += aik * brow[j];
            }
        }
    }
    c
}

fn matmul64_bt(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; DD];
    for i in 0..D {
        let arow = &a[i * D..(i + 1) * D];
        let crow = &mut c[i * D..(i + 1) * D];
        for j in 0..D {
            let brow = &b[j * D..(j + 1) * D];
            let mut s = 0.0;
            for k in 0..D {
                s += arow[k] * brow[k];
            }
            crow[j] = s;
        }
    }
    c
}

fn matmul64_at(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; DD];
    for k in 0..D {
        let arow = &a[k * D..(k + 1) * D];
        let brow = &b[k * D..(k + 1) * D];
        for i in 0..D {
            let aki = arow[i];
            if aki == 0.0 {
                continue;
            }
            let crow = &mut c[i * D..(i + 1) * D];
            for j in 0..D {
                crow[j] += aki * brow[j];
            }
        }
    }
    c
}

fn gs_orth_against(raw: &Vec64, prev: &[Vec64]) -> (Vec64, Vec64, f64) {
    let mut w = *raw;
    for p in prev {
        let c = dot64(&w, p);
        for i in 0..D {
            w[i] -= c * p[i];
        }
    }
    let (u, den) = smooth_unit64(&w);
    (w, u, den)
}

fn gs_orth_bwd_raw(w: &Vec64, den: f64, prev: &[Vec64], g_u: &Vec64) -> Vec64 {
    let mut g_w = smooth_unit64_bwd(w, den, g_u);
    for p in prev.iter().rev() {
        let c = dot64(&g_w, p);
        for i in 0..D {
            g_w[i] -= c * p[i];
        }
    }
    g_w
}

fn soft_cap4096(z: &[f64], r_max: f64) -> (Vec<f64>, f64) {
    let mut n2 = 0.0;
    for &v in z {
        n2 += v * v;
    }
    let denom = (1.0 + n2 / (r_max * r_max)).sqrt();
    let inv = 1.0 / denom;
    (z.iter().map(|&v| v * inv).collect(), denom)
}

fn soft_cap4096_bwd(z: &[f64], denom: f64, r_max: f64, g_out: &[f64]) -> Vec<f64> {
    let mut dot = 0.0;
    for i in 0..DD {
        dot += g_out[i] * z[i];
    }
    let inv = 1.0 / denom;
    let coeff = dot * inv * inv * inv / (r_max * r_max);
    let mut g_in = vec![0.0; DD];
    for i in 0..DD {
        g_in[i] = g_out[i] * inv - z[i] * coeff;
    }
    g_in
}

fn smooth_unit4096(z: &[f64]) -> (Vec<f64>, f64) {
    let mut n2 = 0.0;
    for &v in z {
        n2 += v * v;
    }
    let denom = (EPS_F * EPS_F + n2).sqrt();
    let inv = 1.0 / denom;
    (z.iter().map(|&v| v * inv).collect(), denom)
}

fn smooth_unit4096_bwd(z: &[f64], denom: f64, g_out: &[f64]) -> Vec<f64> {
    let mut dot = 0.0;
    for i in 0..DD {
        dot += g_out[i] * z[i];
    }
    let inv = 1.0 / denom;
    let inv3 = inv * inv * inv;
    let mut g_in = vec![0.0; DD];
    for i in 0..DD {
        g_in[i] = g_out[i] * inv - z[i] * (dot * inv3);
    }
    g_in
}

#[inline]
fn relu2_fwd(x: f64, tau: f64) -> f64 {
    let d = x - tau;
    if d > 0.0 {
        d * d
    } else {
        0.0
    }
}

#[inline]
fn relu2_bwd(x: f64, tau: f64, g_out: f64) -> (f64, f64) {
    let d = x - tau;
    if d > 0.0 {
        let s = 2.0 * d * g_out;
        (s, -s)
    } else {
        (0.0, 0.0)
    }
}

fn crystallize_p8_z2_q8t(p8: &[f64], z2: &[f64], q8: &[f64]) -> Vec64 {
    let mut tmp = vec![0.0; S * D];
    for a in 0..S {
        for i in 0..D {
            let pai = p8[a * D + i];
            let zrow = &z2[i * D..(i + 1) * D];
            let trow = &mut tmp[a * D..(a + 1) * D];
            for j in 0..D {
                trow[j] += pai * zrow[j];
            }
        }
    }
    let mut raw_r = [0.0; D];
    for a in 0..S {
        for b in 0..S {
            let mut s = 0.0;
            for j in 0..D {
                s += tmp[a * D + j] * q8[b * D + j];
            }
            raw_r[a * S + b] = s;
        }
    }
    raw_r
}

fn backward_p8_z2_q8t(
    p8: &[f64],
    z2: &[f64],
    q8: &[f64],
    g_raw_r: &Vec64,
    grad: &mut ClampedRelayGrad,
) -> Vec<f64> {
    // tmp[a, j] = sum_i p8[a, i] * z2[i, j]
    // raw_r[a, b] = sum_j tmp[a, j] * q8[b, j]
    let mut tmp = vec![0.0; S * D];
    for a in 0..S {
        for i in 0..D {
            let pai = p8[a * D + i];
            let zrow = &z2[i * D..(i + 1) * D];
            let trow = &mut tmp[a * D..(a + 1) * D];
            for j in 0..D {
                trow[j] += pai * zrow[j];
            }
        }
    }
    let mut g_tmp = vec![0.0; S * D];
    for a in 0..S {
        for b in 0..S {
            let gab = g_raw_r[a * S + b];
            for j in 0..D {
                g_tmp[a * D + j] += gab * q8[b * D + j];
                grad.q8[b * D + j] += gab * tmp[a * D + j];
            }
        }
    }
    let mut g_z2 = vec![0.0; DD];
    for a in 0..S {
        for i in 0..D {
            let pai = p8[a * D + i];
            let mut gp = 0.0;
            let zrow = &z2[i * D..(i + 1) * D];
            let grow = &mut g_z2[i * D..(i + 1) * D];
            for j in 0..D {
                let gt = g_tmp[a * D + j];
                gp += gt * zrow[j];
                grow[j] += pai * gt;
            }
            grad.p8[a * D + i] += gp;
        }
    }
    g_z2
}
