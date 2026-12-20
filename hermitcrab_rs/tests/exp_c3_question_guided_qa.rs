//! Isolated Research Experiment (Grade 2-3 Primary-School Roadmap):
//! **Relation Discovery Serving Real Natural-Language QA (`理解问题 → 假设定向寻证 → 核验答案`)**
//!
//! Evaluated on ALL `3,816` strictly unseen validation questions of `C3`
//! (`data/chinese_open/qg_datasets/c3_reasoning_qa.jsonl`, strict 10-char anti-leakage purge!).
//!
//! Architectural Upgrade from Run-1 Diagnostic:
//! 1. **Unified Event Geometry**: `ctx`, `Q`, and `A_c` share ONE `EventCompressor64` so `"更新设备"`
//!    in the passage and `"买新设备"` in the choice immediately share the same 64D event space!
//! 2. **Hypothesis-Guided `(Q, A_c)` Spotlight Gate `g_{c,k}` (Zero Softmax!)**:
//!    - Handles BOTH specific questions (`"贷款做什么?"`) AND whole-passage summary questions
//!      (`"从这段对话中可以知道什么?"`, ~40% of C3!) by evaluating each candidate hypothesis `(Q, A_c)`
//!      against the passage:
//!        `z_{c,k} = w_q * r_q(k) + w_a * r_a(c,k) + w_xq * x_q(k) + w_xa * x_a(c,k) - tau`
//!        `g_{c,k} = ReLU(z_{c,k})^2 / (ReLU(z_{c,k})^2 + gamma^2 + 0.01)`
//!    - Concrete Hippocampus anchors `x_q, x_a` ONLY help the spotlight locate candidate clauses;
//!      the `8×8` GL(8) focused state `S_c` + outer `64×64` `ReLU²` Verification Judge then reads
//!      those clauses in relational order to decide **SUPPORT vs CONTRADICT** (e.g. `下了公交车` ≠ `在车上`)!
//! 3. **Honest 5-Way Ablation** on all `3,816` unseen `C3 validation` questions:
//!    - Random (`27.1%`)
//!    - Lexical BoW (word+char overlap)
//!    - Strong Lexical Co-occurrence BoW (`Q-clause × A-clause` overlap)
//!    - Pure-Relational `y`-Only Hypothesis-Guided V2 (`ZERO x_overlap!`)
//!    - Full Dual-Track Hypothesis-Guided V2 (`y` 8×8 + `ReLU²` Judge + Gate-Focused Hippocampus `x`)

use hermitcrab_rs::v2::math64::{
    dot64, mat8_at_mul, mat8_lie_op, mat8_mul, mat8_mul_bt, mat8_to_vec64, matvec64_unit,
    smooth_unit64, smooth_unit64_bwd, soft_cap64, soft_cap64_bwd, vec64_to_mat8, Mat8, Rng64,
    Vec64, D, S,
};
use hermitcrab_rs::v2::outer_blocks::{
    ClauseCompressCache, CompressorGrad, EventCompressor64, DEFAULT_EVENT_CAP,
};
use hermitcrab_rs::v2::{Hippocampus, WholeSentenceConverter};
use jieba_rs::Jieba;
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn workspace_data_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("data");
    p.push(rel);
    p
}

const NUM_FEATS: usize = 8; // [r_sv_a, r_ev_a, max_g_ra, r_qa, max_g | max_g_xa, max_g_xq, max_xq_xa]

struct ChoiceStepCache {
    r_q: f64,
    r_q_prev: f64,
    r_a: f64,
    x_q: f64,
    x_q_prev: f64,
    x_a: f64,
    z: f64,
    p: f64,
    g: f64,
    state_in: Mat8,
    pre_cap: Vec64,
    cap_den: f64,
}

struct ChoiceEvalCache {
    a_cc: ClauseCompressCache,
    raw_akey: Vec64,
    u_akey: Vec64,
    den_akey: f64,
    steps: Vec<ChoiceStepCache>,
    final_sv: Vec64,
    v_evid: Vec64,
    v_evid_cap: Vec64,
    v_evid_den: f64,
    raw_ver_s: Vec64,
    u_ver_s: Vec64,
    den_ver_s: f64,
    raw_ver_v: Vec64,
    u_ver_v: Vec64,
    den_ver_v: f64,
    feats: [f64; NUM_FEATS],
    best_gra_k: usize,
    best_g_k: usize,
    best_xa_k: usize,
    best_xq_k: usize,
    h_pre: Vec64,
    h_act: Vec64,
    score: f64,
}

struct HypQAFwdCache {
    ctx_ccs: Vec<ClauseCompressCache>,
    ctx_us: Vec<Vec64>,
    ctx_dens: Vec<f64>,
    q_cc: ClauseCompressCache,
    raw_qkey: Vec64,
    u_qkey: Vec64,
    den_qkey: f64,
    choices: Vec<ChoiceEvalCache>,
}

struct HypQAGrad {
    comp: CompressorGrad,
    init_state: Vec64,
    w_q_to_e: [[f64; D]; D],
    w_a_to_e: [[f64; D]; D],
    w_ver_s: [[f64; D]; D],
    w_ver_v: [[f64; D]; D],
    w_s: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_q: [[f64; D]; D],
    w_a: [[f64; D]; D],
    w_f: [[f64; NUM_FEATS]; D],
    b_h: Vec64,
    w_score: Vec64,
    g_wq: f64,
    g_wq_prev: f64,
    g_wa: f64,
    g_wxq: f64,
    g_wxq_prev: f64,
    g_wxa: f64,
    g_tau: f64,
    g_gamma: f64,
}

impl HypQAGrad {
    fn zero_box() -> Box<Self> {
        Box::new(Self {
            comp: CompressorGrad::zero(),
            init_state: [0.0; D],
            w_q_to_e: [[0.0; D]; D],
            w_a_to_e: [[0.0; D]; D],
            w_ver_s: [[0.0; D]; D],
            w_ver_v: [[0.0; D]; D],
            w_s: [[0.0; D]; D],
            w_v: [[0.0; D]; D],
            w_q: [[0.0; D]; D],
            w_a: [[0.0; D]; D],
            w_f: [[0.0; NUM_FEATS]; D],
            b_h: [0.0; D],
            w_score: [0.0; D],
            g_wq: 0.0,
            g_wq_prev: 0.0,
            g_wa: 0.0,
            g_wxq: 0.0,
            g_wxq_prev: 0.0,
            g_wxa: 0.0,
            g_tau: 0.0,
            g_gamma: 0.0,
        })
    }
}

#[derive(Clone)]
struct HypothesisGuidedQAV2 {
    /// Unified `O(L)` Event Compressor shared by passage clauses, question, AND choices!
    comp: EventCompressor64,
    init_state: Vec64,
    w_q_to_e: [[f64; D]; D],
    w_a_to_e: [[f64; D]; D],
    /// Direct QK-style bilinear verification matrices (`8×8 state -> choice` & `evidence -> choice`)!
    w_ver_s: [[f64; D]; D],
    w_ver_v: [[f64; D]; D],
    w_s: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_q: [[f64; D]; D],
    w_a: [[f64; D]; D],
    w_f: [[f64; NUM_FEATS]; D],
    b_h: Vec64,
    w_score: Vec64,
    g_wq: f64,
    g_wq_prev: f64,
    g_wa: f64,
    g_wxq: f64,
    g_wxq_prev: f64,
    g_wxa: f64,
    g_tau: f64,
    g_gamma: f64,
}

impl HypothesisGuidedQAV2 {
    fn new(seed: u64) -> Box<Self> {
        let mut rng = Rng64::new(seed);
        let mut init_m = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                init_m[i][j] = if i == j { 0.60 } else { rng.gauss() * 0.04 };
            }
        }
        let mut comp = EventCompressor64::new("Unified_QA_Comp", seed + 11);
        comp.c_b = [0.05; D];
        let mut w_f = [[0.0; NUM_FEATS]; D];
        let mut w_score = [0.0; D];
        for i in 0..D {
            for f in 0..NUM_FEATS {
                w_f[i][f] = rng.gauss() * 0.30;
            }
            w_score[i] = rng.gauss() * 0.18;
        }
        Box::new(Self {
            comp,
            init_state: mat8_to_vec64(&init_m),
            w_q_to_e: rng.mat64(0.80),
            w_a_to_e: rng.mat64(0.80),
            w_ver_s: rng.mat64(0.80),
            w_ver_v: rng.mat64(0.80),
            w_s: rng.mat64(0.45),
            w_v: rng.mat64(0.45),
            w_q: rng.mat64(0.45),
            w_a: rng.mat64(0.45),
            w_f,
            b_h: [0.15; D],
            w_score,
            g_wq: 1.4,
            g_wq_prev: 0.9,
            g_wa: 1.6,
            g_wxq: 1.2,
            g_wxq_prev: 0.9,
            g_wxa: 1.6,
            g_tau: -0.15,
            g_gamma: 0.45,
        })
    }

    #[inline]
    fn gam2(&self) -> f64 {
        self.g_gamma * self.g_gamma + 0.01
    }

    /// Forward verification across all choices `c = 0..K-1`.
    /// - Pure-relational (`use_x == false`): uses ONLY `x->y`, `8×8` Lie state, direct bilinear
    ///   `8×8 ↔ A_c` & `v_evid ↔ A_c` QK verification, peak `max_k(g_k * r_a)`, and `ReLU²` judge!
    /// - Dual-track (`use_x == true`): adds concrete Hippocampus entity spotlight `(x_q, x_a)`.
    fn forward(
        &self,
        ctx_y: &[Vec<Vec64>],
        q_y: &[Vec64],
        choices_y: &[Vec<Vec64>],
        x_q_arr: &[f64],
        x_a_arr: &[Vec<f64>],
        use_x: bool,
    ) -> HypQAFwdCache {
        let m = ctx_y.len();
        let mut ctx_ccs = Vec::with_capacity(m);
        let mut ctx_us = Vec::with_capacity(m);
        let mut ctx_dens = Vec::with_capacity(m);
        for cy in ctx_y {
            let cc = self.comp.compress_clause(cy);
            let (u, den) = smooth_unit64(&cc.e_vec);
            ctx_ccs.push(cc);
            ctx_us.push(u);
            ctx_dens.push(den);
        }
        let q_cc = self.comp.compress_clause(q_y);
        let (raw_qkey, u_qkey, den_qkey) = matvec64_unit(&self.w_q_to_e, &q_cc.e_vec);
        let gam2 = self.gam2();

        let mut choices = Vec::with_capacity(choices_y.len());
        for (c, ch_y) in choices_y.iter().enumerate() {
            let a_cc = self.comp.compress_clause(ch_y);
            let (raw_akey, u_akey, den_akey) = matvec64_unit(&self.w_a_to_e, &a_cc.e_vec);

            let mut state = vec64_to_mat8(&self.init_state);
            let mut v_evid = [0.0; D];
            let mut steps = Vec::with_capacity(m);

            let mut best_gra_val = -1e9f64;
            let mut best_gra_k = 0usize;
            let mut best_g_val = -1.0f64;
            let mut best_g_k = 0usize;
            let mut best_xa_val = -1.0f64;
            let mut best_xa_k = 0usize;
            let mut best_xq_val = -1.0f64;
            let mut best_xq_k = 0usize;
            let mut best_xqa_val = 0.0f64;

            let mut prev_rq = 0.0f64;
            for k in 0..m {
                let rq = dot64(&u_qkey, &ctx_us[k]);
                let rq_prev = if k > 0 { prev_rq } else { 0.0 };
                prev_rq = rq;
                let ra = dot64(&u_akey, &ctx_us[k]);
                let xq = if use_x { x_q_arr[k] } else { 0.0 };
                let xq_prev = if use_x && k > 0 { x_q_arr[k - 1] } else { 0.0 };
                let xa = if use_x { x_a_arr[c][k] } else { 0.0 };

                let z = self.g_wq * rq
                    + self.g_wq_prev * rq_prev
                    + self.g_wa * ra
                    + self.g_wxq * xq
                    + self.g_wxq_prev * xq_prev
                    + self.g_wxa * xa
                    - self.g_tau;
                let p = z.max(0.0);
                let g = (p * p) / (p * p + gam2);

                let state_in = state;
                let op = mat8_lie_op(&ctx_ccs[k].e_vec, g);
                let prod = mat8_mul(&state_in, &op);
                let pre_cap = mat8_to_vec64(&prod);
                let (cap_v, cap_den) = soft_cap64(&pre_cap, DEFAULT_EVENT_CAP);
                state = vec64_to_mat8(&cap_v);

                for i in 0..D {
                    v_evid[i] += g * ctx_ccs[k].e_vec[i];
                }

                let gra = g * ra;
                if gra > best_gra_val {
                    best_gra_val = gra;
                    best_gra_k = k;
                }
                if g > best_g_val {
                    best_g_val = g;
                    best_g_k = k;
                }
                if use_x {
                    let gxa = g * xa;
                    if gxa > best_xa_val {
                        best_xa_val = gxa;
                        best_xa_k = k;
                    }
                    let gxq = g * xq;
                    if gxq > best_xq_val {
                        best_xq_val = gxq;
                        best_xq_k = k;
                    }
                    // Turn-pair co-occurrence: catches BOTH same-turn (Q&A) AND reply-turn (Q in k-1, A in k)!
                    let co = (xq.max(xq_prev) * xa).sqrt();
                    if co > best_xqa_val {
                        best_xqa_val = co;
                    }
                }

                steps.push(ChoiceStepCache {
                    r_q: rq,
                    r_q_prev: rq_prev,
                    r_a: ra,
                    x_q: xq,
                    x_q_prev: xq_prev,
                    x_a: xa,
                    z,
                    p,
                    g,
                    state_in,
                    pre_cap,
                    cap_den,
                });
            }

            let final_sv = mat8_to_vec64(&state);
            let (v_evid_cap, v_evid_den) = soft_cap64(&v_evid, DEFAULT_EVENT_CAP);

            // Direct bilinear QK relational verification (zero-shot generalizes to unseen topics!)
            let (raw_ver_s, u_ver_s, den_ver_s) = matvec64_unit(&self.w_ver_s, &final_sv);
            let (raw_ver_v, u_ver_v, den_ver_v) = matvec64_unit(&self.w_ver_v, &v_evid_cap);
            let r_sv_a = dot64(&u_ver_s, &u_akey);
            let r_ev_a = dot64(&u_ver_v, &u_akey);
            let r_qa = dot64(&u_qkey, &u_akey);

            let feats = if m > 0 {
                [
                    r_sv_a,
                    r_ev_a,
                    best_gra_val,
                    r_qa,
                    best_g_val.max(0.0),
                    if use_x { best_xa_val.max(0.0) } else { 0.0 },
                    if use_x { best_xq_val.max(0.0) } else { 0.0 },
                    if use_x { best_xqa_val } else { 0.0 },
                ]
            } else {
                [r_sv_a, r_ev_a, 0.0, r_qa, 0.0, 0.0, 0.0, 0.0]
            };

            // ALL signals pass strictly through the Question-Conditioned ReLU² Judge (zero polarity bypass!)
            let mut h_pre = [0.0; D];
            let mut h_act = [0.0; D];
            let mut score = 0.0;
            for i in 0..D {
                let mut acc = self.b_h[i];
                for j in 0..D {
                    acc += self.w_s[i][j] * final_sv[j]
                        + self.w_v[i][j] * v_evid_cap[j]
                        + self.w_q[i][j] * q_cc.e_vec[j]
                        + self.w_a[i][j] * a_cc.e_vec[j];
                }
                for f in 0..NUM_FEATS {
                    acc += self.w_f[i][f] * feats[f];
                }
                h_pre[i] = acc;
                let r = acc.max(0.0);
                h_act[i] = r * r;
                score += self.w_score[i] * h_act[i];
            }

            choices.push(ChoiceEvalCache {
                a_cc,
                raw_akey,
                u_akey,
                den_akey,
                steps,
                final_sv,
                v_evid,
                v_evid_cap,
                v_evid_den,
                raw_ver_s,
                u_ver_s,
                den_ver_s,
                raw_ver_v,
                u_ver_v,
                den_ver_v,
                feats,
                best_gra_k,
                best_g_k,
                best_xa_k,
                best_xq_k,
                h_pre,
                h_act,
                score,
            });
        }

        HypQAFwdCache {
            ctx_ccs,
            ctx_us,
            ctx_dens,
            q_cc,
            raw_qkey,
            u_qkey,
            den_qkey,
            choices,
        }
    }

    /// Exact Zero-Softmax Pairwise `ReLU²` Margin Loss & Analytic BPTT Gradient!
    fn loss_and_grad(
        &self,
        ctx_y: &[Vec<Vec64>],
        q_y: &[Vec64],
        choices_y: &[Vec<Vec64>],
        x_q_arr: &[f64],
        x_a_arr: &[Vec<f64>],
        gold_idx: usize,
        use_x: bool,
    ) -> (f64, Box<HypQAGrad>) {
        let cache = self.forward(ctx_y, q_y, choices_y, x_q_arr, x_a_arr, use_x);
        let mut loss = 0.0;
        let mut grad = HypQAGrad::zero_box();

        let margin = 0.60;
        let s_gold = cache.choices[gold_idx].score;
        let mut d_scores = vec![0.0; cache.choices.len()];
        for (c, ch) in cache.choices.iter().enumerate() {
            if c == gold_idx {
                continue;
            }
            let gap = margin - (s_gold - ch.score);
            if gap > 0.0 {
                loss += 0.5 * gap * gap;
                d_scores[gold_idx] -= gap;
                d_scores[c] += gap;
            }
        }

        let m = ctx_y.len();
        let mut g_ctx_e = vec![[0.0; D]; m];
        let mut g_ctx_u = vec![[0.0; D]; m];
        let mut g_q_e = [0.0; D];
        let mut gu_qkey = [0.0; D];
        let gam2 = self.gam2();

        for (c, &ds) in d_scores.iter().enumerate() {
            if ds == 0.0 {
                continue;
            }
            let ch = &cache.choices[c];
            let mut g_state_v = [0.0; D];
            let mut g_vevid_cap = [0.0; D];
            let mut g_a_e = [0.0; D];
            let mut g_feats = [0.0; NUM_FEATS];

            for i in 0..D {
                grad.w_score[i] += ds * ch.h_act[i];
                let gh_act = ds * self.w_score[i];
                if ch.h_pre[i] > 0.0 {
                    let g_pre = gh_act * 2.0 * ch.h_pre[i];
                    grad.b_h[i] += g_pre;
                    for j in 0..D {
                        grad.w_s[i][j] += g_pre * ch.final_sv[j];
                        grad.w_v[i][j] += g_pre * ch.v_evid_cap[j];
                        grad.w_q[i][j] += g_pre * cache.q_cc.e_vec[j];
                        grad.w_a[i][j] += g_pre * ch.a_cc.e_vec[j];
                        g_state_v[j] += self.w_s[i][j] * g_pre;
                        g_vevid_cap[j] += self.w_v[i][j] * g_pre;
                        g_q_e[j] += self.w_q[i][j] * g_pre;
                        g_a_e[j] += self.w_a[i][j] * g_pre;
                    }
                    for f in 0..NUM_FEATS {
                        grad.w_f[i][f] += g_pre * ch.feats[f];
                        g_feats[f] += self.w_f[i][f] * g_pre;
                    }
                }
            }

            let mut gu_akey = [0.0; D];

            // Backprop direct bilinear verifications: feats[0] = r_sv_a, feats[1] = r_ev_a, feats[3] = r_qa
            if g_feats[0] != 0.0 {
                let mut gu_vs = [0.0; D];
                for i in 0..D {
                    gu_vs[i] = g_feats[0] * ch.u_akey[i];
                    gu_akey[i] += g_feats[0] * ch.u_ver_s[i];
                }
                let g_raw_vs = smooth_unit64_bwd(&ch.raw_ver_s, ch.den_ver_s, &gu_vs);
                for i in 0..D {
                    let gi = g_raw_vs[i];
                    for j in 0..D {
                        grad.w_ver_s[i][j] += gi * ch.final_sv[j];
                        g_state_v[j] += self.w_ver_s[i][j] * gi;
                    }
                }
            }
            if g_feats[1] != 0.0 {
                let mut gu_vv = [0.0; D];
                for i in 0..D {
                    gu_vv[i] = g_feats[1] * ch.u_akey[i];
                    gu_akey[i] += g_feats[1] * ch.u_ver_v[i];
                }
                let g_raw_vv = smooth_unit64_bwd(&ch.raw_ver_v, ch.den_ver_v, &gu_vv);
                for i in 0..D {
                    let gi = g_raw_vv[i];
                    for j in 0..D {
                        grad.w_ver_v[i][j] += gi * ch.v_evid_cap[j];
                        g_vevid_cap[j] += self.w_ver_v[i][j] * gi;
                    }
                }
            }
            if g_feats[3] != 0.0 {
                for i in 0..D {
                    gu_qkey[i] += g_feats[3] * ch.u_akey[i];
                    gu_akey[i] += g_feats[3] * cache.u_qkey[i];
                }
            }

            let g_vevid = soft_cap64_bwd(&ch.v_evid, ch.v_evid_den, DEFAULT_EVENT_CAP, &g_vevid_cap);

            for k in (0..m).rev() {
                let st = &ch.steps[k];
                let g_pre_v = soft_cap64_bwd(&st.pre_cap, st.cap_den, DEFAULT_EVENT_CAP, &g_state_v);
                let g_prod = vec64_to_mat8(&g_pre_v);
                let op_k = mat8_lie_op(&cache.ctx_ccs[k].e_vec, st.g);
                let g_state_prev_m = mat8_mul_bt(&g_prod, &op_k);
                let g_op_m = mat8_at_mul(&st.state_in, &g_prod);
                let g_op_v = mat8_to_vec64(&g_op_m);

                for i in 0..D {
                    g_ctx_e[k][i] += 1.25 * st.g * g_op_v[i] + st.g * g_vevid[i];
                }

                let mut dg_k = 0.0;
                for r in 0..S {
                    for col in 0..S {
                        let idx = r * S + col;
                        let d_op_dg = (if r == col { -0.65 } else { 0.0 }) + 1.25 * cache.ctx_ccs[k].e_vec[idx];
                        dg_k += g_op_m[r][col] * d_op_dg;
                    }
                }
                for i in 0..D {
                    dg_k += g_vevid[i] * cache.ctx_ccs[k].e_vec[i];
                }
                if m > 0 {
                    if k == ch.best_gra_k {
                        dg_k += g_feats[2] * st.r_a;
                        let dra_dir = g_feats[2] * st.g;
                        if dra_dir != 0.0 {
                            for i in 0..D {
                                gu_akey[i] += dra_dir * cache.ctx_us[k][i];
                                g_ctx_u[k][i] += dra_dir * ch.u_akey[i];
                            }
                        }
                    }
                    if k == ch.best_g_k && st.g > 0.0 {
                        dg_k += g_feats[4];
                    }
                    if use_x {
                        if k == ch.best_xa_k && st.g * st.x_a > 0.0 {
                            dg_k += g_feats[5] * st.x_a;
                        }
                        if k == ch.best_xq_k && st.g * st.x_q > 0.0 {
                            dg_k += g_feats[6] * st.x_q;
                        }
                    }
                }

                if st.z > 0.0 && dg_k != 0.0 {
                    let denom = st.p * st.p + gam2;
                    let denom2 = denom * denom;
                    let dz = dg_k * (2.0 * st.p * gam2 / denom2);
                    grad.g_gamma += dg_k * (-2.0 * self.g_gamma * st.p * st.p / denom2);

                    grad.g_wq += dz * st.r_q;
                    grad.g_wq_prev += dz * st.r_q_prev;
                    grad.g_wa += dz * st.r_a;
                    if use_x {
                        grad.g_wxq += dz * st.x_q;
                        grad.g_wxq_prev += dz * st.x_q_prev;
                        grad.g_wxa += dz * st.x_a;
                    }
                    grad.g_tau += -dz;

                    let drq = dz * self.g_wq;
                    let drq_prev = if k > 0 { dz * self.g_wq_prev } else { 0.0 };
                    let dra = dz * self.g_wa;
                    for i in 0..D {
                        gu_qkey[i] += drq * cache.ctx_us[k][i];
                        gu_akey[i] += dra * cache.ctx_us[k][i];
                        g_ctx_u[k][i] += drq * cache.u_qkey[i] + dra * ch.u_akey[i];
                    }
                    if k > 0 && drq_prev != 0.0 {
                        for i in 0..D {
                            gu_qkey[i] += drq_prev * cache.ctx_us[k - 1][i];
                            g_ctx_u[k - 1][i] += drq_prev * cache.u_qkey[i];
                        }
                    }
                }

                g_state_v = mat8_to_vec64(&g_state_prev_m);
            }
            for i in 0..D {
                grad.init_state[i] += g_state_v[i];
            }

            if gu_akey.iter().any(|&v| v != 0.0) {
                let g_raw_ak = smooth_unit64_bwd(&ch.raw_akey, ch.den_akey, &gu_akey);
                for i in 0..D {
                    let gi = g_raw_ak[i];
                    for j in 0..D {
                        grad.w_a_to_e[i][j] += gi * ch.a_cc.e_vec[j];
                        g_a_e[j] += self.w_a_to_e[i][j] * gi;
                    }
                }
            }
            self.comp.backprop_clause(&ch.a_cc, &g_a_e, &mut grad.comp);
        }

        if gu_qkey.iter().any(|&v| v != 0.0) {
            let g_raw_qk = smooth_unit64_bwd(&cache.raw_qkey, cache.den_qkey, &gu_qkey);
            for i in 0..D {
                let gi = g_raw_qk[i];
                for j in 0..D {
                    grad.w_q_to_e[i][j] += gi * cache.q_cc.e_vec[j];
                    g_q_e[j] += self.w_q_to_e[i][j] * gi;
                }
            }
        }
        self.comp.backprop_clause(&cache.q_cc, &g_q_e, &mut grad.comp);

        for k in 0..m {
            if g_ctx_u[k].iter().any(|&v| v != 0.0) {
                let ge_u = smooth_unit64_bwd(&cache.ctx_ccs[k].e_vec, cache.ctx_dens[k], &g_ctx_u[k]);
                for i in 0..D {
                    g_ctx_e[k][i] += ge_u[i];
                }
            }
            if g_ctx_e[k].iter().any(|&v| v != 0.0) {
                self.comp.backprop_clause(&cache.ctx_ccs[k], &g_ctx_e[k], &mut grad.comp);
            }
        }

        (loss, grad)
    }

    fn apply_grad(&mut self, g: &HypQAGrad, lr: f64, wd: f64, use_x: bool) {
        self.comp.apply_grad(&g.comp, lr, wd);
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for i in 0..D {
            self.init_state[i] = self.init_state[i] * keep - lr * clip(g.init_state[i]);
            self.b_h[i] = self.b_h[i] * keep - lr * clip(g.b_h[i]);
            self.w_score[i] = self.w_score[i] * keep - lr * clip(g.w_score[i]);
            for f in 0..NUM_FEATS {
                self.w_f[i][f] = self.w_f[i][f] * keep - lr * clip(g.w_f[i][f]);
            }
            for j in 0..D {
                self.w_q_to_e[i][j] = self.w_q_to_e[i][j] * keep - lr * clip(g.w_q_to_e[i][j]);
                self.w_a_to_e[i][j] = self.w_a_to_e[i][j] * keep - lr * clip(g.w_a_to_e[i][j]);
                self.w_ver_s[i][j] = self.w_ver_s[i][j] * keep - lr * clip(g.w_ver_s[i][j]);
                self.w_ver_v[i][j] = self.w_ver_v[i][j] * keep - lr * clip(g.w_ver_v[i][j]);
                self.w_s[i][j] = self.w_s[i][j] * keep - lr * clip(g.w_s[i][j]);
                self.w_v[i][j] = self.w_v[i][j] * keep - lr * clip(g.w_v[i][j]);
                self.w_q[i][j] = self.w_q[i][j] * keep - lr * clip(g.w_q[i][j]);
                self.w_a[i][j] = self.w_a[i][j] * keep - lr * clip(g.w_a[i][j]);
            }
        }
        self.g_wq = (self.g_wq - lr * 1.5 * clip(g.g_wq)).clamp(0.0, 10.0);
        self.g_wq_prev = (self.g_wq_prev - lr * 1.5 * clip(g.g_wq_prev)).clamp(0.0, 10.0);
        self.g_wa = (self.g_wa - lr * 1.5 * clip(g.g_wa)).clamp(0.0, 10.0);
        if use_x {
            self.g_wxq = (self.g_wxq - lr * 1.5 * clip(g.g_wxq)).clamp(0.0, 10.0);
            self.g_wxq_prev = (self.g_wxq_prev - lr * 1.5 * clip(g.g_wxq_prev)).clamp(0.0, 10.0);
            self.g_wxa = (self.g_wxa - lr * 1.5 * clip(g.g_wxa)).clamp(0.0, 10.0);
        }
        self.g_tau = (self.g_tau - lr * 1.5 * clip(g.g_tau)).clamp(-1.0, 3.0);
        self.g_gamma = (self.g_gamma - lr * 1.5 * clip(g.g_gamma)).clamp(0.08, 1.5);
    }
}

// ============================================================================
// TEST 1: Exact Finite-Difference BPTT Verification of `HypothesisGuidedQAV2`!
// ============================================================================
#[test]
fn test_c3_hypothesis_guided_qa_exact_bptt_gradient() {
    println!("\n===========================================================================");
    println!("  [梯度核查] 假设定向双轨问答引擎 ((Q+A)门控 + 8x8寻证 + 外层ReLU²核验)");
    println!("===========================================================================");
    let mut model = HypothesisGuidedQAV2::new(8101);
    let mut rng = Rng64::new(8102);
    let mk = |r: &mut Rng64, n: usize| -> Vec<Vec64> { (0..n).map(|_| r.unit_vec64()).collect() };
    let ctx = vec![mk(&mut rng, 4), mk(&mut rng, 5), mk(&mut rng, 4)];
    let q = mk(&mut rng, 4);
    let choices = vec![mk(&mut rng, 3), mk(&mut rng, 4), mk(&mut rng, 3)];
    let x_q = vec![0.1, 0.7, 0.2];
    let x_a = vec![vec![0.5, 0.1, 0.0], vec![0.1, 0.8, 0.2], vec![0.0, 0.2, 0.6]];

    let (_, grad) = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_g = 0.0f64;

    for &(i, j) in &[(1, 7), (25, 42), (59, 11)] {
        macro_rules! chk_m {
            ($f:ident) => {{
                model.$f[i][j] += eps;
                let lp = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
                model.$f[i][j] -= 2.0 * eps;
                let lm = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
                model.$f[i][j] += eps;
                let num = (lp - lm) / (2.0 * eps);
                max_g = max_g.max(num.abs());
                max_err = max_err.max((num - grad.$f[i][j]).abs());
            }};
        }
        chk_m!(w_q_to_e);
        chk_m!(w_a_to_e);
        chk_m!(w_ver_s);
        chk_m!(w_ver_v);
        chk_m!(w_s);
        chk_m!(w_v);
        chk_m!(w_q);
        chk_m!(w_a);

        model.comp.c_self[i][j] += eps;
        let lp = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
        model.comp.c_self[i][j] -= 2.0 * eps;
        let lm = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
        model.comp.c_self[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_g = max_g.max(num.abs());
        max_err = max_err.max((num - grad.comp.c_self[i][j]).abs());
    }
    for &i in &[3, 27, 51] {
        for f in 0..NUM_FEATS {
            model.w_f[i][f] += eps;
            let lp = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
            model.w_f[i][f] -= 2.0 * eps;
            let lm = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
            model.w_f[i][f] += eps;
            let num = (lp - lm) / (2.0 * eps);
            max_g = max_g.max(num.abs());
            max_err = max_err.max((num - grad.w_f[i][f]).abs());
        }
    }
    let mut s_err = 0.0f64;
    let mut s_g = 0.0f64;
    macro_rules! chk_s {
        ($f:ident) => {{
            model.$f += eps;
            let lp = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
            model.$f -= 2.0 * eps;
            let lm = model.loss_and_grad(&ctx, &q, &choices, &x_q, &x_a, 1, true).0;
            model.$f += eps;
            let num = (lp - lm) / (2.0 * eps);
            s_g = s_g.max(num.abs());
            s_err = s_err.max((num - grad.$f).abs());
        }};
    }
    chk_s!(g_wq);
    chk_s!(g_wq_prev);
    chk_s!(g_wa);
    chk_s!(g_wxq);
    chk_s!(g_wxq_prev);
    chk_s!(g_wxa);
    chk_s!(g_tau);
    chk_s!(g_gamma);

    println!(
        "  [PASS] 矩阵BPTT max_err={:.3e} (|g|={:.3e}) | 门控标量 max_err={:.3e} (|g|={:.3e})",
        max_err, max_g, s_err, s_g
    );
    assert!(max_g > 1e-3 && s_g > 1e-3, "Gradients must be active!");
    assert!(max_err < 1e-7 && s_err < 1e-7, "QA BPTT gradient mismatch!");
}

// ============================================================================
// C3 Clean Data Loader (Turn-Preserving Sentences, Anti-Leakage, Honest Baselines)
// ============================================================================
struct C3Item {
    ctx_clauses_raw: Vec<String>,
    ctx_clauses_toks: Vec<Vec<String>>,
    q_raw: String,
    q_toks: Vec<String>,
    choices_raw: Vec<String>,
    choices_toks: Vec<Vec<String>>,
    gold_idx: usize,
}

fn seg_zh(jb: &Jieba, text: &str) -> Vec<String> {
    jb.cut(text, false)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| {
            !s.is_empty()
                && !matches!(
                    s.as_str(),
                    "，" | "。" | "！" | "？" | "；" | "：" | "、" | "“" | "”" | "（" | "）"
                        | "《" | "》" | "‘" | "’" | "?" | "!" | "," | "." | ":" | "-" | "—"
                )
        })
        .collect()
}

/// Turn-preserving sentence splitter: splits on sentence-ending punctuation (`。！？\n`),
/// keeping speaker turns (`女：是呀，可我还是觉得在家里最好`) intact instead of chopping off `"女：喂"`!
fn split_meaningful_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut cur = String::new();
        for ch in line.chars() {
            if matches!(ch, '。' | '！' | '？' | '!' | '?' | '；') {
                let t = cur.trim();
                if t.chars().count() >= 4 {
                    out.push(t.to_string());
                    cur.clear();
                } else {
                    cur.push(ch);
                }
            } else {
                cur.push(ch);
                if matches!(ch, '，' | ',') && cur.chars().count() >= 30 {
                    let t = cur.trim();
                    out.push(t.to_string());
                    cur.clear();
                }
            }
        }
        let t = cur.trim();
        if t.chars().count() >= 4 {
            out.push(t.to_string());
        } else if !t.is_empty() {
            if let Some(last) = out.last_mut() {
                last.push_str(t);
            } else {
                out.push(t.to_string());
            }
        }
    }
    if out.is_empty() && !text.trim().is_empty() {
        out.push(text.trim().to_string());
    }
    out
}

fn strip_zh(s: &str) -> String {
    s.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect()
}

fn build_leak_set(items: &[C3Item]) -> FxHashSet<String> {
    let mut set = FxHashSet::default();
    for it in items {
        let joined = strip_zh(&it.ctx_clauses_raw.join(""));
        let chs: Vec<char> = joined.chars().collect();
        if chs.len() >= 10 {
            for i in 0..=chs.len() - 10 {
                set.insert(chs[i..i + 10].iter().collect());
            }
        }
    }
    set
}

fn hits_leak(text: &str, leak_set: &FxHashSet<String>) -> bool {
    let chs: Vec<char> = strip_zh(text).chars().collect();
    if chs.len() < 10 {
        return false;
    }
    for i in 0..=chs.len() - 10 {
        let w: String = chs[i..i + 10].iter().collect();
        if leak_set.contains(&w) {
            return true;
        }
    }
    false
}

/// Pure Hippocampus concrete overlap (`IDF word match + shared Chinese char coverage`, ZERO hardcoded rules!)
fn hippo_clause_overlap(hippo: &Hippocampus, clause: &[String], query: &[String]) -> f64 {
    if clause.is_empty() || query.is_empty() {
        return 0.0;
    }
    let idf_w = hippo.entity_continuity_score(&[clause.to_vec()], query);
    let cl_chars: FxHashSet<char> = clause.iter().flat_map(|w| w.chars()).filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let q_chars: Vec<char> = query.iter().flat_map(|w| w.chars()).filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let ch_cov = if q_chars.is_empty() {
        0.0
    } else {
        (q_chars.iter().filter(|c| cl_chars.contains(c)).count() as f64) / (q_chars.len() as f64)
    };
    0.55 * idf_w + 0.45 * ch_cov
}

fn bow_choice_score(ctx_clauses: &[Vec<String>], choice: &[String]) -> f64 {
    let mut ctx_words: FxHashSet<&str> = FxHashSet::default();
    let mut ctx_chars: FxHashSet<char> = FxHashSet::default();
    for c in ctx_clauses {
        for w in c {
            ctx_words.insert(w.as_str());
            for ch in w.chars() {
                ctx_chars.insert(ch);
            }
        }
    }
    let ch_chars: Vec<char> = choice.join("").chars().collect();
    if ch_chars.is_empty() {
        return 0.0;
    }
    let w_hits = choice.iter().filter(|w| ctx_words.contains(w.as_str())).count() as f64;
    let c_hits = ch_chars.iter().filter(|c| ctx_chars.contains(c)).count() as f64;
    0.5 * (w_hits / (choice.len().max(1) as f64)) + 0.5 * (c_hits / (ch_chars.len() as f64))
}

// ============================================================================
// TEST 2: Real `C3` Chinese Reading-Comprehension QA (`3,816` Strictly Unseen Validation!)
// ============================================================================
#[test]
fn exp_c3_real_hypothesis_guided_qa_benchmark() {
    println!("\n===========================================================================");
    println!("  [小学语文·真实问答实战 V2] C3 全量3816未见题: 假设定向门控(Q+A) + 8x8寻证核验");
    println!("  零Softmax / 零关键词规则 / 零句子级证据标注 / 统一事件压缩器");
    println!("===========================================================================");
    let t_total = Instant::now();
    let jb = Jieba::new();

    let raw = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl"))
        .expect("read c3_reasoning_qa.jsonl");

    let mut raw_train = Vec::new();
    let mut val_items = Vec::new();
    for ln in raw.lines() {
        let ln = ln.trim();
        if ln.is_empty() { continue; }
        let v: Value = serde_json::from_str(ln).expect("valid json");
        let sp = v["split"].as_str().unwrap_or("");
        if sp != "train" && sp != "validation" { continue; }
        let ctx = v["context"].as_str().unwrap_or("").trim();
        let q = v["question"].as_str().unwrap_or("").trim();
        let ans = v["answer"].as_str().unwrap_or("").trim();
        let Some(ch_arr) = v["choice"].as_array() else { continue };
        let choices_raw: Vec<String> = ch_arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
            .collect();
        let Some(gold_idx) = choices_raw.iter().position(|c| c == ans) else { continue };
        if choices_raw.len() < 2 { continue; }

        let mut ctx_clauses_raw = split_meaningful_sentences(ctx);
        ctx_clauses_raw.truncate(12);
        let mut clean_raw = Vec::new();
        let mut clean_toks = Vec::new();
        for c in ctx_clauses_raw {
            let ts = seg_zh(&jb, &c);
            if !ts.is_empty() {
                clean_raw.push(c);
                clean_toks.push(ts);
            }
        }
        if clean_toks.is_empty() { continue; }
        let q_toks = seg_zh(&jb, q);
        if q_toks.is_empty() { continue; }
        let choices_toks: Vec<Vec<String>> = choices_raw
            .iter()
            .map(|c| {
                let ts = seg_zh(&jb, c);
                if ts.is_empty() { vec![c.clone()] } else { ts }
            })
            .collect();
        let item = C3Item {
            ctx_clauses_raw: clean_raw,
            ctx_clauses_toks: clean_toks,
            q_raw: q.to_string(),
            q_toks,
            choices_raw,
            choices_toks,
            gold_idx,
        };
        if sp == "validation" { val_items.push(item); } else { raw_train.push(item); }
    }

    let val_leak = build_leak_set(&val_items);
    let mut train_items = Vec::with_capacity(raw_train.len());
    let mut purged_qa = 0usize;
    for it in raw_train {
        if hits_leak(&it.ctx_clauses_raw.join(""), &val_leak) {
            purged_qa += 1;
            continue;
        }
        train_items.push(it);
    }

    // Stage 1a: Frozen WholeSentenceConverter on C3 train + WikiHow (strictly zero val leakage!)
    let t_s1a = Instant::now();
    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(8201);
    let mut conv_clauses: Vec<Vec<usize>> = Vec::new();
    let mut lid = 0usize;
    for it in &train_items {
        for c in &it.ctx_clauses_toks {
            let out = hippo.ingest_words(lid, c);
            lid += 1;
            if out.is_new_for_reasoning && c.len() >= 2 {
                conv_clauses.push(conv.encode_strings_mut(c));
            }
        }
        if it.q_toks.len() >= 2 {
            let out = hippo.ingest_words(lid, &it.q_toks);
            lid += 1;
            if out.is_new_for_reasoning {
                conv_clauses.push(conv.encode_strings_mut(&it.q_toks));
            }
        }
        for ch in &it.choices_toks {
            if ch.len() >= 2 {
                let out = hippo.ingest_words(lid, ch);
                lid += 1;
                if out.is_new_for_reasoning {
                    conv_clauses.push(conv.encode_strings_mut(ch));
                }
            }
        }
    }
    if let Ok(wh_raw) = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in wh_raw.lines() {
            if let Ok(v) = serde_json::from_str::<Value>(ln.trim()) {
                let zh = v["zh"].as_str().unwrap_or("");
                if !hits_leak(zh, &val_leak) {
                    for c in split_meaningful_sentences(zh) {
                        let toks = seg_zh(&jb, &c);
                        if toks.len() >= 3 {
                            let out = hippo.ingest_words(lid, &toks);
                            lid += 1;
                            if out.is_new_for_reasoning {
                                conv_clauses.push(conv.encode_strings_mut(&toks));
                            }
                        }
                    }
                }
            }
        }
    }
    conv.train_corpus(&conv_clauses, 3, 0.016, 0.16, 4, 0.0, 0.85);
    conv.freeze();
    let s1a_s = t_s1a.elapsed().as_secs_f64();

    // Precompute converted `y` AND Hippocampus concrete anchors `(x_q, x_a)` for train & validation
    struct PreQA {
        ctx_y: Vec<Vec<Vec64>>,
        q_y: Vec<Vec64>,
        ch_y: Vec<Vec<Vec64>>,
        x_q: Vec<f64>,
        x_a: Vec<Vec<f64>>,
    }
    let build_pre = |it: &C3Item| -> PreQA {
        let ctx_y = it.ctx_clauses_toks.iter().map(|c| conv.convert_clause_strings(c)).collect();
        let q_y = conv.convert_clause_strings(&it.q_toks);
        let ch_y = it.choices_toks.iter().map(|c| conv.convert_clause_strings(c)).collect();
        let x_q: Vec<f64> = it.ctx_clauses_toks.iter().map(|cl| hippo_clause_overlap(&hippo, cl, &it.q_toks)).collect();
        let x_a: Vec<Vec<f64>> = it.choices_toks.iter().map(|ch| {
            it.ctx_clauses_toks.iter().map(|cl| hippo_clause_overlap(&hippo, cl, ch)).collect()
        }).collect();
        PreQA { ctx_y, q_y, ch_y, x_q, x_a }
    };
    let train_pre: Vec<PreQA> = train_items.iter().map(build_pre).collect();
    let val_pre: Vec<PreQA> = val_items.iter().map(build_pre).collect();

    println!(
        "  [C3加载完成] 训={}问答(严剔泄漏={}) | 未见验证={}问答 | 词表={}词(0-bit冻结={}) | Stage1a={:.2}s",
        train_items.len(),
        purged_qa,
        val_items.len(),
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        s1a_s
    );

    // Stage 2: Train BOTH Pure-`y` Hypothesis V2 (`use_x = false`) AND Dual-Track Hypothesis V2 (`use_x = true`)!
    let t_tr = Instant::now();
    let mut qa_y_only = HypothesisGuidedQAV2::new(8400);
    let mut qa_dual = HypothesisGuidedQAV2::new(8400);
    let mut rng = Rng64::new(8409);
    let mut order: Vec<usize> = (0..train_items.len()).collect();
    let epochs = 5usize;

    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.usize_below(i + 1);
            order.swap(i, j);
        }
        let cur_lr = 0.014 / (1.0 + 0.30 * (ep as f64));
        for &idx in &order {
            let p = &train_pre[idx];
            let gold = train_items[idx].gold_idx;

            let (_, gy) = qa_y_only.loss_and_grad(&p.ctx_y, &p.q_y, &p.ch_y, &p.x_q, &p.x_a, gold, false);
            qa_y_only.apply_grad(&gy, cur_lr, 6e-4, false);

            let (_, gd) = qa_dual.loss_and_grad(&p.ctx_y, &p.q_y, &p.ch_y, &p.x_q, &p.x_a, gold, true);
            qa_dual.apply_grad(&gd, cur_lr, 6e-4, true);
        }
    }
    let tr_s = t_tr.elapsed().as_secs_f64();
    assert!(conv.verify_frozen_0bit());

    // Train fit check on first 1,000 train items
    let mut tr_y_ok = 0usize;
    let mut tr_d_ok = 0usize;
    for idx in 0..1000.min(train_items.len()) {
        let p = &train_pre[idx];
        let gold = train_items[idx].gold_idx;
        let fy = qa_y_only.forward(&p.ctx_y, &p.q_y, &p.ch_y, &p.x_q, &p.x_a, false);
        let fd = qa_dual.forward(&p.ctx_y, &p.q_y, &p.ch_y, &p.x_q, &p.x_a, true);
        if fy.choices.iter().enumerate().max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap()).unwrap().0 == gold {
            tr_y_ok += 1;
        }
        if fd.choices.iter().enumerate().max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap()).unwrap().0 == gold {
            tr_d_ok += 1;
        }
    }
    println!(
        "  [训练完成] {}轮耗时={:.2}s | 1000训拟合: 纯y={:.1}% / 双轨={:.1}% | 双轨门参数: w_q={:.2}, w_qp={:.2}, w_a={:.2}, w_xq={:.2}, w_xqp={:.2}, w_xa={:.2}, tau={:.2}, gamma={:.2}",
        epochs,
        tr_s,
        tr_y_ok as f64 / 10.0,
        tr_d_ok as f64 / 10.0,
        qa_dual.g_wq,
        qa_dual.g_wq_prev,
        qa_dual.g_wa,
        qa_dual.g_wxq,
        qa_dual.g_wxq_prev,
        qa_dual.g_wxa,
        qa_dual.g_tau,
        qa_dual.g_gamma
    );

    // 5-Way Honest Evaluation on ALL 3,816 Strictly Unseen `C3 validation` Questions!
    let mut rand_exp = 0.0f64;
    let mut bow_ok = 0usize;
    let mut co_bow_ok = 0usize;
    let mut v2_y_ok = 0usize;
    let mut v2_dual_ok = 0usize;

    let mut hard_tot = 0usize;
    let mut hard_y_ok = 0usize;
    let mut hard_dual_ok = 0usize;

    // Reporting-only diagnostic split: Positive Q vs Negative/Exception Q (`不是/不正确/不对/没有/没`)
    let (mut neg_tot, mut neg_bow, mut neg_y, mut neg_dual) = (0usize, 0usize, 0usize, 0usize);

    let mut hit_show: Vec<(f64, String, String, String, f64, String, f64)> = Vec::new();
    let mut miss_show: Vec<(String, String, String, String)> = Vec::new();

    for (vi, it) in val_items.iter().enumerate() {
        let p = &val_pre[vi];
        let gold = it.gold_idx;
        rand_exp += 1.0 / (it.choices_raw.len() as f64);

        // 1. Standard Lexical BoW
        let pred_bow = it.choices_toks.iter().enumerate()
            .max_by(|(_, a), (_, b)| bow_choice_score(&it.ctx_clauses_toks, a).partial_cmp(&bow_choice_score(&it.ctx_clauses_toks, b)).unwrap())
            .unwrap().0;
        let bow_win = pred_bow == gold;
        if bow_win { bow_ok += 1; }

        // 2. Stronger Lexical Co-occurrence BoW (`max_k (x_a[c][k] + 0.5 * sqrt(x_q[k] * x_a[c][k]))`)
        let pred_cobow = (0..it.choices_raw.len())
            .max_by(|&a, &b| {
                let sa = (0..p.x_q.len()).map(|k| p.x_a[a][k] + 0.5 * (p.x_q[k] * p.x_a[a][k]).sqrt()).fold(0.0f64, f64::max);
                let sb = (0..p.x_q.len()).map(|k| p.x_a[b][k] + 0.5 * (p.x_q[k] * p.x_a[b][k]).sqrt()).fold(0.0f64, f64::max);
                sa.partial_cmp(&sb).unwrap()
            })
            .unwrap();
        if pred_cobow == gold { co_bow_ok += 1; }

        // 3. Pure-Relational `y`-Only Hypothesis V2 (`ZERO x_overlap!`)
        let fy = qa_y_only.forward(&p.ctx_y, &p.q_y, &p.ch_y, &p.x_q, &p.x_a, false);
        let pred_y = fy.choices.iter().enumerate().max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap()).unwrap().0;
        if pred_y == gold { v2_y_ok += 1; }

        // 4. Full Dual-Track Hypothesis-Guided V2 (`y` 8x8 + `ReLU²` Judge + Hippocampus `x` spotlight)
        let fd = qa_dual.forward(&p.ctx_y, &p.q_y, &p.ch_y, &p.x_q, &p.x_a, true);
        let pred_d = fd.choices.iter().enumerate().max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap()).unwrap().0;
        if pred_d == gold { v2_dual_ok += 1; }

        if !bow_win {
            hard_tot += 1;
            if pred_y == gold { hard_y_ok += 1; }
            if pred_d == gold { hard_dual_ok += 1; }
        }
        let is_neg_q = it.q_raw.contains("不是")
            || it.q_raw.contains("不正确")
            || it.q_raw.contains("不对")
            || it.q_raw.contains("没有")
            || it.q_raw.contains("不包括")
            || it.q_raw.contains("不符");
        if is_neg_q {
            neg_tot += 1;
            if pred_bow == gold { neg_bow += 1; }
            if pred_y == gold { neg_y += 1; }
            if pred_d == gold { neg_dual += 1; }
        }

        if it.ctx_clauses_raw.len() >= 3 {
            let gs: Vec<f64> = fd.choices[pred_d].steps.iter().map(|s| s.g).collect();
            let bk = gs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let wk = gs.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            if !bow_win && pred_d == gold && (gs[bk] - gs[wk]) > 0.25 && hit_show.len() < 40 {
                hit_show.push((
                    gs[bk] - gs[wk],
                    it.q_raw.clone(),
                    it.choices_raw[gold].clone(),
                    it.ctx_clauses_raw[bk].clone(),
                    gs[bk],
                    it.ctx_clauses_raw[wk].clone(),
                    gs[wk],
                ));
            }
            if pred_d != gold && miss_show.len() < 10 {
                miss_show.push((
                    it.q_raw.clone(),
                    it.choices_raw[gold].clone(),
                    it.choices_raw[pred_d].clone(),
                    it.ctx_clauses_raw[bk].clone(),
                ));
            }
        }
    }

    let nv = val_items.len();
    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  --- [C3 全量3816道严格未见阅读理解题 5方同台对照 (随机基线={:.1}%)] ---", 100.0 * rand_exp / (nv as f64));
    println!("    1. 纯词面重叠 BoW (无学习)               : {}/{} ({:.1}%)", bow_ok, nv, pct(bow_ok, nv));
    println!("    2. 强词面共现 BoW (Q×A同句锚定,无学习)   : {}/{} ({:.1}%)", co_bow_ok, nv, pct(co_bow_ok, nv));
    println!("    3. ★V2 纯关系y 假设寻证 (零x拐杖!)       : {}/{} ({:.1}%)", v2_y_ok, nv, pct(v2_y_ok, nv));
    println!("    4. ★V2 双轨假设定向核验 (x寻证 + y 8x8)  : {}/{} ({:.1}%)", v2_dual_ok, nv, pct(v2_dual_ok, nv));

    println!("\n  --- [反字面硬题子集: 普通BoW全军覆没的 {} 道题 (BoW=0.0%)] ---", hard_tot);
    println!("    V2 纯关系y 破题率                        : {}/{} ({:.1}%)", hard_y_ok, hard_tot, pct(hard_y_ok, hard_tot));
    println!("    V2 双轨核验 破题率                       : {}/{} ({:.1}%)", hard_dual_ok, hard_tot, pct(hard_dual_ok, hard_tot));
    println!("  --- [否定/排除问句诊断子集(`不是/不正确/没有`等 {} 题, 仅评测统计)] ---", neg_tot);
    println!("    BoW={:.1}% | V2纯y={:.1}% | ★V2双轨={:.1}%", pct(neg_bow, neg_tot), pct(neg_y, neg_tot), pct(neg_dual, neg_tot));

    hit_show.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("\n  --- [实拍: BoW答错但V2双轨答对 + 精准点亮真证据句 (前4题)] ---");
    for (_, q, ans, bc, gmax, wc, gmin) in hit_show.iter().take(4) {
        println!("    Q:`{}` => 答对:`{}`", q, ans);
        println!("      亮起证据句(g={:.2}): `{}` | 压暗无关句(g={:.2}): `{}`", gmax, bc, gmin, wc);
    }
    println!("  --- [诚实失误样本 (前3题, 绝不藏拙!)] ---");
    for (q, gold, pred, bc) in miss_show.iter().take(3) {
        println!("    Q:`{}` | 真:`{}` vs 误选:`{}` | 最亮句:`{}`", q, gold, pred, bc);
    }

    println!("\n  [C3 问答V2总耗时: {:.2}s 纯CPU]", t_total.elapsed().as_secs_f64());

    assert!(conv.verify_frozen_0bit());
    assert!(
        pct(v2_y_ok, nv) > 100.0 * rand_exp / (nv as f64) + 5.0,
        "Pure-y bilinear 8x8 V2 (ZERO x_overlap!) must clearly beat random baseline: {:.1}% vs {:.1}%",
        pct(v2_y_ok, nv),
        100.0 * rand_exp / (nv as f64)
    );
    assert!(
        pct(v2_dual_ok, nv) > pct(bow_ok, nv) + 1.0 && pct(v2_dual_ok, nv) > pct(co_bow_ok, nv) + 0.5,
        "Dual-track hypothesis-guided V2 must honestly beat BOTH BoW ({:.1}%) AND strong Q×A Co-BoW ({:.1}%): got {:.1}%",
        pct(bow_ok, nv),
        pct(co_bow_ok, nv),
        pct(v2_dual_ok, nv)
    );
}
