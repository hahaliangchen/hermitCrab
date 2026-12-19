//! Two-Layer Whole-Sentence Causal Engine & Dual-Track Dirty-Paragraph Narrative Tracker.
//!
//! Unifies:
//! 1. `TwoLayerCausalEngine`: Stage 1 `EventCompressor64` (`O(L)` whole-clause -> 64D event,
//!    supports `0-bit` freeze after unsupervised next-clause alignment!) -> Stage 2a inner `8×8`
//!    sequential causal state chain + Stage 2b outer `MultiCauseJudge64` (`ReLU²` multi-condition gate).
//! 2. `DualTrackNarrativeTracker`: Combines Hippocampus concrete entity continuity (`x`-track)
//!    with isotropic `8×8` event flow (`y`-track) to power asymmetric arrow-of-time prediction and
//!    Dual-Track Detour Gating (`I_8` lossless skip on mid-paragraph filler/detours!).

use crate::v2::hippocampus::Hippocampus;
use crate::v2::math64::{
    cos64, dot64, mat8_at_mul, mat8_lie_op, mat8_mul, mat8_mul_bt, mat8_to_vec64, matvec64_unit,
    smooth_unit64, smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, vec64_to_mat8, Mat8, Rng64,
    Vec64, D, S,
};
use crate::v2::outer_blocks::{
    ClauseCompressCache, CompressorGrad, EventCompressor64, MultiCauseCache, MultiCauseGrad,
    MultiCauseJudge64, DEFAULT_EVENT_CAP,
};

/// Forward cache for `TwoLayerCausalEngine::forward_story`.
pub struct CausalForwardCache {
    pub ev_caches: Vec<ClauseCompressCache>,
    pub states: Vec<Mat8>,
    pub pre_caps: Vec<Vec64>,
    pub cap_dens: Vec<f64>,
    pub ev_sum: Vec64,
    pub judge_cache: MultiCauseCache,
}

/// Complete analytic gradient bundle for `TwoLayerCausalEngine`.
pub struct CausalEngineGrad {
    pub comp: CompressorGrad,
    pub init_state: Vec64,
    pub judge: MultiCauseGrad,
}

impl CausalEngineGrad {
    pub fn zero() -> Self {
        Self {
            comp: CompressorGrad::zero(),
            init_state: [0.0; D],
            judge: MultiCauseGrad::zero(),
        }
    }
}

/// Two-Layer Whole-Sentence Causal Engine:
/// - Stage 1 (`compressor`): `O(L)` whole-clause -> 64D event operator (freezable `0-bit`!)
/// - Stage 2a (`init_state` + `8×8` chain): sequential causal evolution (`S_k = soft_cap(S_{k-1} · M(e_k))`)
/// - Stage 2b (`judge`): permutation-invariant `64×64` `ReLU²` multi-condition AND-gate & condition reversal.
#[derive(Clone)]
pub struct TwoLayerCausalEngine {
    pub compressor: EventCompressor64,
    pub init_state: Vec64,
    pub judge: MultiCauseJudge64,
    pub effect_names: Vec<String>,
    pub effect_protos: Vec<Vec64>,
}

impl TwoLayerCausalEngine {
    pub fn new(effect_names: &[&str], seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let effect_protos = rng.orthogonal_prototypes(effect_names.len());
        let mut init_m = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                init_m[i][j] = if i == j { 0.55 } else { rng.gauss() * 0.04 };
            }
        }
        Self {
            compressor: EventCompressor64::new("CausalStage1_Compressor", seed + 11),
            init_state: mat8_to_vec64(&init_m),
            judge: MultiCauseJudge64::new(seed + 23),
            effect_names: effect_names.iter().map(|s| s.to_string()).collect(),
            effect_protos,
        }
    }

    /// Freeze Stage 1 (`EventCompressor64`) `0-bit` so causal training on a source era (e.g. Ancient History)
    /// CANNOT overwrite event alignments learned from unlabeled cross-domain text!
    pub fn freeze_stage1(&mut self) {
        self.compressor.freeze();
    }

    pub fn verify_stage1_frozen_0bit(&self) -> bool {
        self.compressor.verify_frozen_0bit()
    }

    pub fn forward_story(&self, story_clauses_y: &[Vec<Vec64>]) -> CausalForwardCache {
        let m = story_clauses_y.len();
        let mut ev_caches = Vec::with_capacity(m);
        let mut ev_sum = [0.0; D];
        for sent in story_clauses_y {
            let ec = self.compressor.compress_clause(sent);
            for i in 0..D {
                ev_sum[i] += ec.e_vec[i];
            }
            ev_caches.push(ec);
        }

        let mut states = Vec::with_capacity(m + 1);
        let mut pre_caps = Vec::with_capacity(m);
        let mut cap_dens = Vec::with_capacity(m);
        states.push(vec64_to_mat8(&self.init_state));
        for k in 0..m {
            let op_k = vec64_to_mat8(&ev_caches[k].e_vec);
            let prod = mat8_mul(&states[k], &op_k);
            let pre_v = mat8_to_vec64(&prod);
            let (capped_v, den) = soft_cap64(&pre_v, DEFAULT_EVENT_CAP);
            pre_caps.push(pre_v);
            cap_dens.push(den);
            states.push(vec64_to_mat8(&capped_v));
        }

        let final_state_v = mat8_to_vec64(&states[m]);
        let judge_cache = self.judge.forward(&final_state_v, &ev_sum);
        CausalForwardCache {
            ev_caches,
            states,
            pre_caps,
            cap_dens,
            ev_sum,
            judge_cache,
        }
    }

    /// Predict the best causal outcome `(effect_id, cosine_confidence)` via zero-Softmax QK dot product.
    pub fn predict_effect(&self, story_clauses_y: &[Vec<Vec64>]) -> (usize, f64) {
        let cache = self.forward_story(story_clauses_y);
        let mut best_id = 0;
        let mut best_cos = -2.0;
        for (i, proto) in self.effect_protos.iter().enumerate() {
            let c = cos64(&cache.judge_cache.pred_64, proto);
            if c > best_cos {
                best_cos = c;
                best_id = i;
            }
        }
        (best_id, best_cos)
    }

    /// Exact loss & analytic 3-stage BPTT gradient (`Outer Judge -> Inner 8x8 Chain -> Stage 1 Compressor`).
    pub fn story_loss_and_grad(
        &self,
        story_clauses_y: &[Vec<Vec64>],
        target_effect: usize,
    ) -> (f64, CausalEngineGrad) {
        let cache = self.forward_story(story_clauses_y);
        let target = &self.effect_protos[target_effect];
        let mut loss = 0.0;
        let mut g_pred = [0.0; D];
        for i in 0..D {
            let diff = cache.judge_cache.pred_64[i] - target[i];
            loss += 0.5 * diff * diff;
            g_pred[i] = diff;
        }

        let mut grad = CausalEngineGrad::zero();
        let (mut g_state_v, g_ev_sum) =
            self.judge.backward(&cache.judge_cache, &g_pred, &mut grad.judge);

        let m = story_clauses_y.len();
        let mut g_ev_vecs = vec![g_ev_sum; m];
        for k in (0..m).rev() {
            let g_pre_v = soft_cap64_bwd(
                &cache.pre_caps[k],
                cache.cap_dens[k],
                DEFAULT_EVENT_CAP,
                &g_state_v,
            );
            let g_prod = vec64_to_mat8(&g_pre_v);
            let op_k = vec64_to_mat8(&cache.ev_caches[k].e_vec);
            let g_prev_state = mat8_mul_bt(&g_prod, &op_k);
            let g_op_k = mat8_at_mul(&cache.states[k], &g_prod);
            let g_op_v = mat8_to_vec64(&g_op_k);
            for i in 0..D {
                g_ev_vecs[k][i] += g_op_v[i];
            }
            g_state_v = mat8_to_vec64(&g_prev_state);
        }
        grad.init_state = g_state_v;

        for k in 0..m {
            self.compressor
                .backprop_clause(&cache.ev_caches[k], &g_ev_vecs[k], &mut grad.comp);
        }

        (loss, grad)
    }

    pub fn train_stories(
        &mut self,
        stories: &[(Vec<Vec<Vec64>>, usize)],
        epochs: usize,
        lr: f64,
        seed: u64,
    ) {
        let freeze_stage1 = self.compressor.is_frozen();
        let mut rng = Rng64::new(seed);
        let mut order: Vec<usize> = (0..stories.len()).collect();
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = rng.usize_below(i + 1);
                order.swap(i, j);
            }
            let cur_lr = lr / (1.0 + 0.015 * (ep as f64));
            for &idx in &order {
                let (ref st, target) = stories[idx];
                let (_, g) = self.story_loss_and_grad(st, target);
                self.judge.apply_grad(&g.judge, cur_lr);
                for i in 0..D {
                    self.init_state[i] -= cur_lr * clip(g.init_state[i]);
                }
                if !freeze_stage1 {
                    self.compressor.apply_grad(&g.comp, cur_lr, 0.0);
                }
            }
        }
    }

    /// Exact theoretical MAC count `(total_macs, causal_core_only_macs)` for compute auditing.
    pub fn estimate_macs(num_events: usize, words_per_event: usize) -> (usize, usize) {
        let total_words = num_events * words_per_event;
        let macs_compress = total_words * (3 * D * D) + num_events * (D * D);
        let macs_causal_only = num_events * (S * S * S) + 3 * (D * D);
        (macs_compress + macs_causal_only, macs_causal_only)
    }
}

/// Per-step forward cache for `DualTrackNarrativeTracker`'s Pure-Relational Learned Dynamic Gate.
#[derive(Clone)]
pub struct GateStepCache {
    pub cc: ClauseCompressCache,
    pub u_k: Vec64,
    pub den_uk: f64,
    pub raw_qg: Vec64,
    pub u_qg: Vec64,
    pub den_qg: f64,
    pub r_flow: f64,
    pub raw_qs: Vec64,
    pub u_qs: Vec64,
    pub den_qs: f64,
    pub r_step: f64,
    pub u_f: Vec64,
    pub den_f: f64,
    pub r_field: f64,
    pub z: f64,
    pub p: f64,
    pub g: f64,
    pub state_in: Mat8,
    pub e_last_in: Vec64,
    pub field_in: Vec64,
    pub pre_cap: Vec64,
    pub cap_den: f64,
}

/// Analytic gradient bundle for `DualTrackNarrativeTracker` (including full BPTT through the
/// Pure-Relational Learned Dynamic Gate `w_gate`, `g_w`, `g_tau`, `g_gamma`).
pub struct NarrativeGrad {
    pub comp: CompressorGrad,
    pub init_state: Vec64,
    pub w_fwd: [[f64; D]; D],
    pub w_step: [[f64; D]; D],
    pub w_gate: [[f64; D]; D],
    pub g_w: [f64; 3],
    pub g_tau: f64,
    pub g_gamma: f64,
}

impl NarrativeGrad {
    pub fn zero() -> Self {
        Self {
            comp: CompressorGrad::zero(),
            init_state: [0.0; D],
            w_fwd: [[0.0; D]; D],
            w_step: [[0.0; D]; D],
            w_gate: [[0.0; D]; D],
            g_w: [0.0; 3],
            g_tau: 0.0,
            g_gamma: 0.0,
        }
    }
}

/// Dual-Track Narrative Tracker with Pure-Relational Learned Dynamic Detour Gating:
/// - Compresses raw clauses into isotropic 64D events (with direct event-to-event repulsion `L_iso`
///   eliminating the BYOL/SimCLR cone-collapse stationary point!).
/// - Evolves an `8×8` GL(8) narrative state via `mat8_lie_op(e_k, g_k)` (`g_k == 0 => exact I_8`).
/// - **Pure-Relational Learned Dynamic Gate (ZERO `x_cont` literal word-repeat crutch!)**:
///   Uses dedicated 64×64 relational compatibility projection `w_gate`, 1-step causal transition
///   `w_step`, and gated relational field continuity `r_field` through a learnable sparse-zero
///   saturating gate `g = ReLU(z)² / (ReLU(z)² + γ² + 0.01)` trained end-to-end via BPTT with
///   self-supervised detour injection (physical orthogonality invariant `g_tau >= 0.05`).
/// - Hippocampus `x`-track remains cleanly decoupled and fused only at candidate scoring time
///   (`score_continuation_dual`) without ever forcing literal word repetition inside the gate!
#[derive(Clone)]
pub struct DualTrackNarrativeTracker {
    pub compressor: EventCompressor64,
    pub init_state: Vec64,
    pub w_fwd: [[f64; D]; D],
    pub w_step: [[f64; D]; D],
    /// Dedicated 64×64 relational compatibility query matrix (pure `y`-space!)
    pub w_gate: [[f64; D]; D],
    /// Learned weights on `[r_flow, r_step, r_field]`
    pub g_w: [f64; 3],
    /// Learned sparse-zero dead-zone threshold (`z <= 0 => g == 0.0 => exact I_8 skip`)
    pub g_tau: f64,
    /// Learned saturation softness (`gam2 = g_gamma^2 + 0.01`)
    pub g_gamma: f64,
}

impl DualTrackNarrativeTracker {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut init_m = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                init_m[i][j] = if i == j { 0.65 } else { rng.gauss() * 0.05 };
            }
        }
        let mut comp = EventCompressor64::new("NarrativeStage1_Compressor", seed + 7);
        comp.c_b = [-0.04; D];
        Self {
            compressor: comp,
            init_state: mat8_to_vec64(&init_m),
            w_fwd: rng.mat64(0.80),
            w_step: rng.mat64(0.80),
            w_gate: rng.mat64(0.80),
            g_w: [2.2, 1.8, 1.8],
            g_tau: 0.05,
            g_gamma: 0.35,
        }
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.g_gamma * self.g_gamma + 0.01
    }

    /// Roll a sequence of converted clauses through the **Pure-Relational Learned Dynamic Gate**
    /// (ZERO `x_cont` literal word-overlap crutch!).
    /// Returns `(final_state, final_e_last, final_field, step_caches)`.
    pub fn roll_pure_relational_gate(
        &self,
        clauses_y: &[Vec<Vec64>],
        use_gate: bool,
    ) -> (Mat8, Vec64, Vec64, Vec<GateStepCache>) {
        let m = clauses_y.len();
        let mut state = vec64_to_mat8(&self.init_state);
        let mut e_last = [0.0; D];
        let mut field = [0.0; D];
        let mut caches = Vec::with_capacity(m);
        let gam2 = self.gam2();

        for (k, cy) in clauses_y.iter().enumerate() {
            let cc = self.compressor.compress_clause(cy);
            let (u_k, den_uk) = smooth_unit64(&cc.e_vec);
            let state_in = state;
            let e_last_in = e_last;
            let field_in = field;

            let (raw_qg, u_qg, den_qg, r_flow, raw_qs, u_qs, den_qs, r_step, u_f, den_f, r_field, z, p, g) =
                if k == 0 || !use_gate {
                    (
                        [0.0; D], [0.0; D], 1.0, 0.0, [0.0; D], [0.0; D], 1.0, 0.0, [0.0; D], 1.0,
                        0.0, 0.0, 0.0, 1.0,
                    )
                } else {
                    let sv = mat8_to_vec64(&state_in);
                    let (rqg, uqg, dqg) = matvec64_unit(&self.w_gate, &sv);
                    let rf = dot64(&uqg, &u_k);
                    let (rqs, uqs, dqs) = matvec64_unit(&self.w_step, &e_last_in);
                    let rs = dot64(&uqs, &u_k);
                    let (uf, df) = smooth_unit64(&field_in);
                    let rfi = dot64(&uf, &u_k);
                    let z_val = self.g_w[0] * rf + self.g_w[1] * rs + self.g_w[2] * rfi - self.g_tau;
                    let p_val = z_val.max(0.0);
                    let g_val = (p_val * p_val) / (p_val * p_val + gam2);
                    (rqg, uqg, dqg, rf, rqs, uqs, dqs, rs, uf, df, rfi, z_val, p_val, g_val)
                };

            let op = mat8_lie_op(&cc.e_vec, g);
            let prod = mat8_mul(&state_in, &op);
            let pre_cap = mat8_to_vec64(&prod);
            let (cap_v, cap_den) = soft_cap64(&pre_cap, DEFAULT_EVENT_CAP);
            state = vec64_to_mat8(&cap_v);

            if k == 0 {
                e_last = cc.e_vec;
                field = cc.e_vec;
            } else {
                for i in 0..D {
                    e_last[i] = (1.0 - g) * e_last_in[i] + g * cc.e_vec[i];
                    field[i] = field_in[i] + g * cc.e_vec[i];
                }
            }

            caches.push(GateStepCache {
                cc,
                u_k,
                den_uk,
                raw_qg,
                u_qg,
                den_qg,
                r_flow,
                raw_qs,
                u_qs,
                den_qs,
                r_step,
                u_f,
                den_f,
                r_field,
                z,
                p,
                g,
                state_in,
                e_last_in,
                field_in,
                pre_cap,
                cap_den,
            });
        }
        (state, e_last, field, caches)
    }

    /// Ergonomic wrapper returning `(final_state, per_clause_gates)` using the pure-relational gate.
    pub fn roll_relational_gates(
        &self,
        clauses_y: &[Vec<Vec64>],
        use_gate: bool,
    ) -> (Mat8, Vec<f64>) {
        let (state, _, _, caches) = self.roll_pure_relational_gate(clauses_y, use_gate);
        let gates = caches.iter().map(|c| c.g).collect();
        (state, gates)
    }

    /// Pure-relational (`y`-only, zero `x_cont` crutch) next-clause continuation score.
    pub fn score_continuation_relational(
        &self,
        hist_y: &[Vec<Vec64>],
        cand_y: &[Vec64],
        use_gate: bool,
    ) -> f64 {
        let (state, _, _, _) = self.roll_pure_relational_gate(hist_y, use_gate);
        let sv = mat8_to_vec64(&state);
        let (_, q_pred, _) = matvec64_unit(&self.w_fwd, &sv);
        let cc_next = self.compressor.compress_clause(cand_y);
        let (u_next, _) = smooth_unit64(&cc_next.e_vec);
        dot64(&q_pred, &u_next)
    }

    /// Rolls the `8×8` narrative state using the Pure-Relational Learned Dynamic Gate (zero `x_cont`
    /// crutch inside the gate!). Retained signature for seamless compatibility with Dual-Track callers.
    pub fn roll_dual_track(
        &self,
        _hippo: &Hippocampus,
        _raw_clauses: &[Vec<String>],
        clauses_y: &[Vec<Vec64>],
        use_gate: bool,
        _gate_tau_unused: f64,
    ) -> (Mat8, Vec<f64>) {
        self.roll_relational_gates(clauses_y, use_gate)
    }

    pub fn score_continuation_dual(
        &self,
        hippo: &Hippocampus,
        hist_raw: &[Vec<String>],
        hist_y: &[Vec<Vec64>],
        cand_raw: &[String],
        cand_y: &[Vec64],
        use_gate: bool,
        _gate_tau_unused: f64,
    ) -> f64 {
        let y_score = self.score_continuation_relational(hist_y, cand_y, use_gate);
        let x_score = hippo.entity_continuity_score(hist_raw, cand_raw);
        0.60 * y_score + 0.70 * x_score
    }

    pub fn score_1step_arrow(&self, clause_a_y: &[Vec64], clause_b_y: &[Vec64]) -> f64 {
        let ca = self.compressor.compress_clause(clause_a_y);
        let cb = self.compressor.compress_clause(clause_b_y);
        let (_, q_a, _) = matvec64_unit(&self.w_step, &ca.e_vec);
        let (u_b, _) = smooth_unit64(&cb.e_vec);
        dot64(&q_a, &u_b)
    }

    /// Exact loss & analytic BPTT gradient for one rolling window (clean or detour-injected!),
    /// differentiating end-to-end through the Pure-Relational Learned Dynamic Gate (`w_gate`,
    /// `g_w`, `g_tau`, `g_gamma`), `8×8` Lie state chain, `L_iso` isotropy, and 1-step forward arrow.
    pub fn window_loss_and_grad_gated(
        &self,
        seq_y: &[Vec<Vec64>],
        is_true_mask: &[bool],
        pos_next: &[Vec64],
        skip_next: Option<&[Vec64]>,
        cross_negs: &[&[Vec64]],
        use_gate: bool,
    ) -> (f64, NarrativeGrad) {
        let m = seq_y.len();
        let (final_state, final_e_last, _, caches) = self.roll_pure_relational_gate(seq_y, use_gate);
        let final_sv = mat8_to_vec64(&final_state);
        let (raw_q, u_q, den_q) = matvec64_unit(&self.w_fwd, &final_sv);

        let mut loss = 0.0;
        let mut grad = NarrativeGrad::zero();
        let mut gu_q = [0.0; D];

        let cc_pos = self.compressor.compress_clause(pos_next);
        let (u_pos, den_upos) = smooth_unit64(&cc_pos.e_vec);
        let mut g_epos = [0.0; D];

        // 1. Multi-clause 8×8 positive
        {
            let diff = 1.0 - dot64(&u_q, &u_pos);
            loss += 0.5 * diff * diff;
            let coeff = -diff;
            let mut gu_p = [0.0; D];
            for i in 0..D {
                gu_q[i] += coeff * u_pos[i];
                gu_p[i] = coeff * u_q[i];
            }
            let ge = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
            for i in 0..D {
                g_epos[i] += ge[i];
            }
        }

        // 2. Skip-1 forward positive (bridges parenthetical filler)
        if let Some(sk) = skip_next {
            let cc_sk = self.compressor.compress_clause(sk);
            let (u_sk, den_sk) = smooth_unit64(&cc_sk.e_vec);
            let diff = 1.0 - dot64(&u_q, &u_sk);
            loss += 0.5 * 0.30 * diff * diff;
            let coeff = -0.30 * diff;
            let mut gu_sk = [0.0; D];
            for i in 0..D {
                gu_q[i] += coeff * u_sk[i];
                gu_sk[i] = coeff * u_q[i];
            }
            let ge_sk = smooth_unit64_bwd(&cc_sk.e_vec, den_sk, &gu_sk);
            self.compressor.backprop_clause(&cc_sk, &ge_sk, &mut grad.comp);
        }

        // 3. Cross-paragraph negatives + direct Event-to-Event Isotropy repulsion (`L_iso`)
        let (raw_fwd_1, q_fwd_1, den_fwd_1) = matvec64_unit(&self.w_step, &final_e_last);
        let mut gq_fwd_1 = [0.0; D];

        for &neg in cross_negs {
            let cc_neg = self.compressor.compress_clause(neg);
            let (u_neg, den_neg) = smooth_unit64(&cc_neg.e_vec);
            let mut gu_neg = [0.0; D];
            let mut active = false;

            let h_q = dot64(&u_q, &u_neg);
            if h_q > 0.0 {
                loss += 0.5 * 0.85 * h_q * h_q;
                let c = 0.85 * h_q;
                for i in 0..D {
                    gu_q[i] += c * u_neg[i];
                    gu_neg[i] += c * u_q[i];
                }
                active = true;
            }
            let h_iso = dot64(&u_pos, &u_neg);
            if h_iso > 0.0 {
                loss += 0.5 * 0.95 * h_iso * h_iso;
                let c = 0.95 * h_iso;
                let mut gu_p = [0.0; D];
                for i in 0..D {
                    gu_p[i] = c * u_neg[i];
                    gu_neg[i] += c * u_pos[i];
                }
                let gep = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
                for i in 0..D {
                    g_epos[i] += gep[i];
                }
                active = true;
            }
            let h_1 = dot64(&q_fwd_1, &u_neg);
            if h_1 > 0.0 {
                loss += 0.5 * 0.45 * h_1 * h_1;
                let c = 0.45 * h_1;
                for i in 0..D {
                    gq_fwd_1[i] += c * u_neg[i];
                    gu_neg[i] += c * q_fwd_1[i];
                }
                active = true;
            }
            if active {
                let ge_neg = smooth_unit64_bwd(&cc_neg.e_vec, den_neg, &gu_neg);
                self.compressor.backprop_clause(&cc_neg, &ge_neg, &mut grad.comp);
            }
        }

        // 4. 1-step Asymmetric Forward Arrow of Time (`final_e_last -> pos_next` vs reversed)
        let mut g_e_last = [0.0; D];
        {
            let (u_last, den_ulast) = smooth_unit64(&final_e_last);
            let (raw_rev, q_rev, den_rev) = matvec64_unit(&self.w_step, &cc_pos.e_vec);
            let s_fwd = dot64(&q_fwd_1, &u_pos);
            let s_rev = dot64(&q_rev, &u_last);
            let d1 = 1.0 - s_fwd;
            loss += 0.5 * 0.50 * d1 * d1;
            {
                let c1 = -0.50 * d1;
                let mut gu_p = [0.0; D];
                for i in 0..D {
                    gq_fwd_1[i] += c1 * u_pos[i];
                    gu_p[i] = c1 * q_fwd_1[i];
                }
                let gep = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
                for i in 0..D {
                    g_epos[i] += gep[i];
                }
            }
            let gap = 0.45 - (s_fwd - s_rev);
            if gap > 0.0 {
                let w_ord = 1.10;
                loss += 0.5 * w_ord * gap * gap;
                let c = -w_ord * gap;
                let mut gu_p = [0.0; D];
                let mut gq_rev = [0.0; D];
                let mut gu_l = [0.0; D];
                for i in 0..D {
                    gq_fwd_1[i] += c * u_pos[i];
                    gu_p[i] = c * q_fwd_1[i];
                    gq_rev[i] = -c * u_last[i];
                    gu_l[i] = -c * q_rev[i];
                }
                let gr_rev = smooth_unit64_bwd(&raw_rev, den_rev, &gq_rev);
                for i in 0..D {
                    let gr = gr_rev[i];
                    for j in 0..D {
                        grad.w_step[i][j] += gr * cc_pos.e_vec[j];
                        g_epos[j] += self.w_step[i][j] * gr;
                    }
                }
                let gep = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
                let gel = smooth_unit64_bwd(&final_e_last, den_ulast, &gu_l);
                for i in 0..D {
                    g_epos[i] += gep[i];
                    g_e_last[i] += gel[i];
                }
            }
            let gr_fwd = smooth_unit64_bwd(&raw_fwd_1, den_fwd_1, &gq_fwd_1);
            for i in 0..D {
                let gf = gr_fwd[i];
                for j in 0..D {
                    grad.w_step[i][j] += gf * final_e_last[j];
                    g_e_last[j] += self.w_step[i][j] * gf;
                }
            }
        }
        self.compressor.backprop_clause(&cc_pos, &g_epos, &mut grad.comp);

        // 5. Backprop through `w_fwd` -> `final_sv`
        let g_raw_q = smooth_unit64_bwd(&raw_q, den_q, &gu_q);
        let mut g_state_v = [0.0; D];
        for i in 0..D {
            let gi = g_raw_q[i];
            for j in 0..D {
                grad.w_fwd[i][j] += gi * final_sv[j];
                g_state_v[j] += self.w_fwd[i][j] * gi;
            }
        }
        let mut g_field = [0.0; D];
        let gam2 = self.gam2();
        let has_detour_in_window = is_true_mask.iter().any(|&t| !t);

        // 6. Full exact reverse-mode BPTT through the learned dynamic gate & 8×8 Lie chain!
        for k in (0..m).rev() {
            let c = &caches[k];

            let g_pre_v = soft_cap64_bwd(&c.pre_cap, c.cap_den, DEFAULT_EVENT_CAP, &g_state_v);
            let g_prod = vec64_to_mat8(&g_pre_v);
            let op_k = mat8_lie_op(&c.cc.e_vec, c.g);
            let g_state_prev_m = mat8_mul_bt(&g_prod, &op_k);
            let mut g_state_prev = mat8_to_vec64(&g_state_prev_m);
            let g_op_m = mat8_at_mul(&c.state_in, &g_prod);
            let g_op_v = mat8_to_vec64(&g_op_m);

            let mut g_ek = [0.0; D];
            for i in 0..D {
                g_ek[i] += 1.25 * c.g * g_op_v[i];
            }

            if k == 0 {
                for i in 0..D {
                    g_ek[i] += g_e_last[i] + g_field[i];
                }
                self.compressor.backprop_clause(&c.cc, &g_ek, &mut grad.comp);
                g_state_v = g_state_prev;
                g_e_last = [0.0; D];
                g_field = [0.0; D];
                continue;
            }

            let mut dg_k = 0.0;
            for r in 0..S {
                for col in 0..S {
                    let idx = r * S + col;
                    let d_op_dg = (if r == col { -0.65 } else { 0.0 }) + 1.25 * c.cc.e_vec[idx];
                    dg_k += g_op_m[r][col] * d_op_dg;
                }
            }
            let mut g_e_last_prev = [0.0; D];
            let mut g_field_prev = g_field;
            for i in 0..D {
                dg_k += g_e_last[i] * (c.cc.e_vec[i] - c.e_last_in[i]);
                dg_k += g_field[i] * c.cc.e_vec[i];
                g_ek[i] += c.g * (g_e_last[i] + g_field[i]);
                g_e_last_prev[i] = (1.0 - c.g) * g_e_last[i];
            }

            let mut dz_k = 0.0;
            if use_gate {
                // Strictly 1:1 balanced self-supervised detour contrast on detour-injected windows
                if has_detour_in_window {
                    if is_true_mask[k] {
                        let gap = 1.15 - c.z;
                        if gap > 0.0 {
                            let w_g = 0.65;
                            loss += 0.5 * w_g * gap * gap;
                            dz_k += -w_g * gap;
                        }
                    } else {
                        let gap = c.z + 0.25;
                        if gap > 0.0 {
                            let w_g = 0.85;
                            loss += 0.5 * w_g * gap * gap;
                            dz_k += w_g * gap;
                        }
                    }
                }

                if c.z > 0.0 {
                    let denom = c.p * c.p + gam2;
                    let denom2 = denom * denom;
                    dz_k += dg_k * (2.0 * c.p * gam2 / denom2);
                    grad.g_gamma += dg_k * (-2.0 * self.g_gamma * c.p * c.p / denom2);
                }

                if dz_k.abs() > 0.0 {
                    grad.g_w[0] += dz_k * c.r_flow;
                    grad.g_w[1] += dz_k * c.r_step;
                    grad.g_w[2] += dz_k * c.r_field;
                    grad.g_tau += -dz_k;

                    let d_rflow = dz_k * self.g_w[0];
                    let d_rstep = dz_k * self.g_w[1];
                    let d_rfield = dz_k * self.g_w[2];

                    let mut gu_k = [0.0; D];
                    let mut gu_qg = [0.0; D];
                    let mut gu_qs = [0.0; D];
                    let mut gu_f = [0.0; D];
                    for i in 0..D {
                        gu_qg[i] = d_rflow * c.u_k[i];
                        gu_qs[i] = d_rstep * c.u_k[i];
                        gu_f[i] = d_rfield * c.u_k[i];
                        gu_k[i] = d_rflow * c.u_qg[i] + d_rstep * c.u_qs[i] + d_rfield * c.u_f[i];
                    }

                    let gek_from_gate = smooth_unit64_bwd(&c.cc.e_vec, c.den_uk, &gu_k);
                    for i in 0..D {
                        g_ek[i] += gek_from_gate[i];
                    }

                    let sv_in = mat8_to_vec64(&c.state_in);
                    let g_raw_qg = smooth_unit64_bwd(&c.raw_qg, c.den_qg, &gu_qg);
                    for i in 0..D {
                        let gi = g_raw_qg[i];
                        for j in 0..D {
                            grad.w_gate[i][j] += gi * sv_in[j];
                            g_state_prev[j] += self.w_gate[i][j] * gi;
                        }
                    }

                    let g_raw_qs = smooth_unit64_bwd(&c.raw_qs, c.den_qs, &gu_qs);
                    for i in 0..D {
                        let gi = g_raw_qs[i];
                        for j in 0..D {
                            grad.w_step[i][j] += gi * c.e_last_in[j];
                            g_e_last_prev[j] += self.w_step[i][j] * gi;
                        }
                    }

                    let gf_in = smooth_unit64_bwd(&c.field_in, c.den_f, &gu_f);
                    for i in 0..D {
                        g_field_prev[i] += gf_in[i];
                    }
                }
            }

            self.compressor.backprop_clause(&c.cc, &g_ek, &mut grad.comp);
            g_state_v = g_state_prev;
            g_e_last = g_e_last_prev;
            g_field = g_field_prev;
        }
        grad.init_state = g_state_v;
        (loss, grad)
    }

    /// Clean ungated window loss & gradient wrapper (`use_gate = false`).
    pub fn window_loss_and_grad(
        &self,
        hist: &[Vec<Vec64>],
        pos_next: &[Vec64],
        skip_next: Option<&[Vec64]>,
        cross_negs: &[&[Vec64]],
    ) -> (f64, NarrativeGrad) {
        let mask = vec![true; hist.len()];
        self.window_loss_and_grad_gated(hist, &mask, pos_next, skip_next, cross_negs, false)
    }

    pub fn apply_grad_gated(&mut self, g: &NarrativeGrad, lr: f64, wd: f64, train_gate: bool) {
        self.compressor.apply_grad(&g.comp, lr, wd);
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for i in 0..D {
            self.init_state[i] = self.init_state[i] * keep - lr * clip(g.init_state[i]);
            for j in 0..D {
                self.w_fwd[i][j] = self.w_fwd[i][j] * keep - lr * clip(g.w_fwd[i][j]);
                self.w_step[i][j] = self.w_step[i][j] * keep - lr * clip(g.w_step[i][j]);
                if train_gate {
                    self.w_gate[i][j] = self.w_gate[i][j] * keep - lr * clip(g.w_gate[i][j]);
                }
            }
        }
        if train_gate {
            for k in 0..3 {
                self.g_w[k] = (self.g_w[k] - lr * 2.5 * clip(g.g_w[k])).clamp(0.1, 14.0);
            }
            // Physical orthogonality invariant: zero relational resonance MUST sit inside `I_8` dead zone!
            self.g_tau = (self.g_tau - lr * 2.5 * clip(g.g_tau)).clamp(0.05, 5.0);
            self.g_gamma = (self.g_gamma - lr * 2.0 * clip(g.g_gamma)).clamp(0.08, 1.5);
        }
    }

    pub fn apply_grad(&mut self, g: &NarrativeGrad, lr: f64, wd: f64) {
        self.apply_grad_gated(g, lr, wd, false);
    }

    /// Trains both the `8×8` narrative chain AND the Pure-Relational Learned Dynamic Detour Gate
    /// end-to-end via self-supervised detour injection (ZERO `x_cont` crutch!).
    pub fn train_paragraphs(&mut self, paras_y: &[Vec<Vec<Vec64>>], epochs: usize, lr: f64, seed: u64) {
        let mut rng = Rng64::new(seed);
        let num_p = paras_y.len();
        let mut transitions: Vec<(usize, usize)> = Vec::new();
        for (pi, p) in paras_y.iter().enumerate() {
            for ci in 0..p.len().saturating_sub(1) {
                transitions.push((pi, ci));
            }
        }
        let total_steps = epochs * transitions.len();
        let warmup_steps = (total_steps / 8).min(6_000);
        let mut global_step = 0usize;

        for ep in 0..epochs {
            for i in (1..transitions.len()).rev() {
                let j = rng.usize_below(i + 1);
                transitions.swap(i, j);
            }
            let cur_lr = lr / (1.0 + 0.06 * (ep as f64));
            for &(pi, ci) in &transitions {
                let p = &paras_y[pi];
                let start = ci.saturating_sub(2);
                let clean_hist: Vec<Vec<Vec64>> = p[start..=ci].to_vec();
                let pos_next = &p[ci + 1];
                let skip_next = if ci + 2 < p.len() { Some(p[ci + 2].as_slice()) } else { None };
                let mut negs: Vec<&[Vec64]> = Vec::with_capacity(6);
                for _ in 0..6 {
                    let mut opi = rng.usize_below(num_p);
                    if opi == pi && num_p > 1 {
                        opi = (opi + 1) % num_p;
                    }
                    let op = &paras_y[opi];
                    let oci = rng.usize_below(op.len());
                    negs.push(op[oci].as_slice());
                }

                let engaged = global_step >= warmup_steps && num_p >= 2;
                if !engaged {
                    let mask = vec![true; clean_hist.len()];
                    let (_, g) = self.window_loss_and_grad_gated(
                        &clean_hist,
                        &mask,
                        pos_next,
                        skip_next,
                        &negs,
                        false,
                    );
                    self.apply_grad_gated(&g, cur_lr, 8e-4, false);
                } else if global_step % 2 == 0 && clean_hist.len() >= 2 {
                    // Inject 2 real clauses from OTHER paragraphs right before `C_t` (1:1 true:detour balance!)
                    let mut bomb_seq = Vec::with_capacity(clean_hist.len() + 2);
                    let mut bomb_mask = Vec::with_capacity(clean_hist.len() + 2);
                    for idx in 0..clean_hist.len() - 1 {
                        bomb_seq.push(clean_hist[idx].clone());
                        bomb_mask.push(true);
                    }
                    for _ in 0..2 {
                        let mut picked = None;
                        for _attempt in 0..8 {
                            let mut opi = rng.usize_below(num_p);
                            if opi == pi {
                                opi = (opi + 1) % num_p;
                            }
                            let op = &paras_y[opi];
                            let oci = rng.usize_below(op.len());
                            let cand = &op[oci];
                            if !p.iter().any(|own| own == cand) {
                                picked = Some(cand.clone());
                                break;
                            }
                        }
                        if let Some(c) = picked {
                            bomb_seq.push(c);
                            bomb_mask.push(false);
                        }
                    }
                    bomb_seq.push(clean_hist.last().unwrap().clone());
                    bomb_mask.push(true);
                    let (_, g) = self.window_loss_and_grad_gated(
                        &bomb_seq,
                        &bomb_mask,
                        pos_next,
                        skip_next,
                        &negs,
                        true,
                    );
                    self.apply_grad_gated(&g, cur_lr, 8e-4, true);
                } else {
                    let mask = vec![true; clean_hist.len()];
                    let (_, g) = self.window_loss_and_grad_gated(
                        &clean_hist,
                        &mask,
                        pos_next,
                        skip_next,
                        &negs,
                        true,
                    );
                    self.apply_grad_gated(&g, cur_lr, 8e-4, true);
                }
                global_step += 1;
            }
        }
    }
}
