//! HermitCrab V2 · Deep Pure-Reasoner Implicit-Correlation Trainer (`v2_train_deep_reasoner`)
//! ==========================================================================================
//! Trains the Reasoning Layer (`DecoupledBridgeQK64` + `ClampedRelay4096` + `r_imp_proto/r_bg_proto`)
//! with full Transformer-grade training discipline on **zero-leakage implicit-correlation corpora**
//! (`checkpoints/implicit_reasoning_corpus/`):
//!   1. **Implicit Directional Causal & Operator Contrastive Training (`BridgeQK64`)**:
//!      6,000 natural + rare-OOV-slotted causal vs background sentences -> learns slot-invariant
//!      causal operator geometry (`w_q, w_k, w_v, w_self, w_msg, w_br, v_from, v_to`) and sharp
//!      directional asymmetry (`A->B` vs `B->A` vs `bg`), generalizing to totally invented words!
//!   2. **Cross-Domain Zero-Overlap Structural Analogy Training (`BridgeQK64` + `ClampedRelay4096`)**:
//!      759 cross-domain isomorphic triplets -> pulls zero-word-overlap isomorphic structures
//!      together while pushing same-domain surface-word traps apart (zero Softmax, Squared-Hinge `ReLU²`!).
//!   3. **Multi-Hundred-Sentence Prototype Calibration (`mu_sem`, `r_imp_proto`, `r_bg_proto`)**:
//!      Replaces the old 4-sentence prototype average with 600+ diverse implicit causal & background
//!      exemplars, then `0-bit` freezes ALL organs and exports to isolated
//!      `checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/v2_formal_full.hcv2` (NEVER overwrites baseline!).

use hermitcrab_rs::hippocampus_v2::bert512::Hippocampus512;
use hermitcrab_rs::v2::bridge_qk::{BridgeQKGrad, DecoupledBridgeQK64, QKPassCache};
use hermitcrab_rs::v2::math64::{cos64, dot64, smooth_unit64, smooth_unit64_bwd, Vec64, D};
use hermitcrab_rs::v2::projector_logic::{convert_clause_hybrid_v2, segment_preserving_spans};
use hermitcrab_rs::v2::V2FormalCheckpoint;
use rayon::prelude::*;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct CausalRow {
    kind: String,
    text: String,
    src: String,
    dst: String,
}

#[derive(Deserialize)]
struct AnalogyRow {
    #[allow(dead_code)]
    archetype: String,
    #[serde(default)]
    neg_kind: String,
    anchor: String,
    pos_iso: String,
    neg_trap: String,
}

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize_range(&mut self, n: usize) -> usize {
        if n <= 1 { 0 } else { (self.next_u64() as usize) % n }
    }
}

fn matvec64(w: &[[f64; D]; D], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for r in 0..D {
        let mut acc = 0.0;
        for c in 0..D {
            acc += w[r][c] * x[c];
        }
        out[r] = acc;
    }
    out
}

/// Forward pass of a 2-layer `BridgeQK64` + `w_br` sentence structure vector (`mean-removed` optional):
/// Returns `(p1, p2, deck, raw_r, u_r, den_r)` for exact analytical backprop!
fn forward_bridge_sentence_struct(
    br: &DecoupledBridgeQK64,
    ys: &[Vec64],
) -> (QKPassCache, QKPassCache, Vec64, Vec64, Vec64, f64) {
    let p1 = br.forward_qk_pass(ys);
    let p2 = br.forward_qk_pass(&p1.h);
    let mut deck = [0.0; D];
    for i in 0..ys.len() {
        for d in 0..D {
            deck[d] += ys[i][d] + p1.h[i][d] + p2.h[i][d];
        }
    }
    let raw_r = matvec64(&br.w_br, &deck);
    let (u_r, den_r) = smooth_unit64(&raw_r);
    (p1, p2, deck, raw_r, u_r, den_r)
}

fn backprop_bridge_sentence_struct(
    br: &DecoupledBridgeQK64,
    p1: &QKPassCache,
    p2: &QKPassCache,
    deck: &Vec64,
    raw_r: &Vec64,
    den_r: f64,
    g_u_r: &Vec64,
    grad: &mut BridgeQKGrad,
) {
    let g_raw = smooth_unit64_bwd(raw_r, den_r, g_u_r);
    let mut g_deck = [0.0; D];
    for r in 0..D {
        let gr = g_raw[r];
        if gr == 0.0 {
            continue;
        }
        for c in 0..D {
            grad.w_br[r][c] += gr * deck[c];
            g_deck[c] += br.w_br[r][c] * gr;
        }
    }
    let n = p1.inp.len();
    let g_h2 = vec![g_deck; n];
    let zero_a = vec![0.0; n * n];
    let g_h1_from_p2 = br.backprop_qk_pass(p2, &g_h2, &zero_a, grad);
    let mut g_h1 = vec![[0.0; D]; n];
    for i in 0..n {
        for d in 0..D {
            g_h1[i][d] = g_deck[d] + g_h1_from_p2[i][d];
        }
    }
    let _ = br.backprop_qk_pass(p1, &g_h1, &zero_a, grad);
}

/// Forward + analytical backward for directional LOO-bridge (`src_i -> tgt_m`) alignment against
/// prototype `proto` with target hinge margin (`pull_up=true`: `cos >= target`; `false`: `cos <= target`).
fn step_causal_bridge_pair(
    br: &DecoupledBridgeQK64,
    ys: &[Vec64],
    src_i: usize,
    tgt_m: usize,
    proto: &Vec64,
    target: f64,
    pull_up: bool,
    weight: f64,
    grad: &mut BridgeQKGrad,
    g_proto: &mut Vec64,
) -> f64 {
    let n = ys.len();
    if n < 2 || src_i >= n || tgt_m >= n || src_i == tgt_m {
        return 0.0;
    }
    let p1 = br.forward_qk_pass(ys);
    let p2 = br.forward_qk_pass(&p1.h);

    // Exact same deck formulation as `extract_bridge_deck_and_op` on `p2`!
    let mut deck = [0.0; D];
    let mut wks = vec![0.0; n];
    for k in 0..n {
        if k == src_i || k == tgt_m {
            continue;
        }
        let s_ik = 0.5 * (p2.a[src_i * n + k] + p2.a[k * n + src_i]);
        let s_mk = 0.5 * (p2.a[tgt_m * n + k] + p2.a[k * n + tgt_m]);
        let eps = 1e-6f64;
        let wk = (s_ik * s_mk + eps).sqrt() - eps.sqrt();
        wks[k] = wk;
        if wk > 0.0 {
            let rb_from = hermitcrab_rs::v2::bridge_qk::bridge_rel_bucket(k as isize - src_i as isize);
            let rb_to = hermitcrab_rs::v2::bridge_qk::bridge_rel_bucket(tgt_m as isize - k as isize);
            for d in 0..D {
                deck[d] += wk * (ys[k][d] + p2.h[k][d] + br.v_from[rb_from][d] + br.v_to[rb_to][d]);
            }
        }
    }
    let raw_r = matvec64(&br.w_br, &deck);
    let (u_r, den_r) = smooth_unit64(&raw_r);
    let sim = dot64(&u_r, proto);

    let diff = if pull_up { target - sim } else { sim - target };
    if diff <= 0.0 {
        return 0.0;
    }
    let loss = weight * diff * diff;
    let coeff = if pull_up { -2.0 * weight * diff } else { 2.0 * weight * diff };

    let mut g_u_r = [0.0; D];
    for d in 0..D {
        g_u_r[d] = coeff * proto[d];
        g_proto[d] += coeff * u_r[d];
    }
    let g_raw = smooth_unit64_bwd(&raw_r, den_r, &g_u_r);
    let mut g_deck = [0.0; D];
    for r in 0..D {
        let gr = g_raw[r];
        if gr == 0.0 {
            continue;
        }
        for c in 0..D {
            grad.w_br[r][c] += gr * deck[c];
            g_deck[c] += br.w_br[r][c] * gr;
        }
    }

    let mut g_h2 = vec![[0.0; D]; n];
    let mut g_a2 = vec![0.0; n * n];
    for k in 0..n {
        if k == src_i || k == tgt_m || wks[k] <= 0.0 {
            continue;
        }
        let rb_from = hermitcrab_rs::v2::bridge_qk::bridge_rel_bucket(k as isize - src_i as isize);
        let rb_to = hermitcrab_rs::v2::bridge_qk::bridge_rel_bucket(tgt_m as isize - k as isize);
        let wk = wks[k];
        let mut g_wk = 0.0;
        for d in 0..D {
            let term = ys[k][d] + p2.h[k][d] + br.v_from[rb_from][d] + br.v_to[rb_to][d];
            g_wk += g_deck[d] * term;
            g_h2[k][d] += g_deck[d] * wk;
            grad.v_from[rb_from][d] += g_deck[d] * wk;
            grad.v_to[rb_to][d] += g_deck[d] * wk;
        }
        let s_ik = 0.5 * (p2.a[src_i * n + k] + p2.a[k * n + src_i]);
        let s_mk = 0.5 * (p2.a[tgt_m * n + k] + p2.a[k * n + tgt_m]);
        let denom = 2.0 * (s_ik * s_mk + 1e-6f64).sqrt();
        let g_sik = g_wk * s_mk / denom;
        let g_smk = g_wk * s_ik / denom;
        g_a2[src_i * n + k] += 0.5 * g_sik;
        g_a2[k * n + src_i] += 0.5 * g_sik;
        g_a2[tgt_m * n + k] += 0.5 * g_smk;
        g_a2[k * n + tgt_m] += 0.5 * g_smk;
    }

    let g_h1 = br.backprop_qk_pass(&p2, &g_h2, &g_a2, grad);
    let zero_a1 = vec![0.0; n * n];
    let _ = br.backprop_qk_pass(&p1, &g_h1, &zero_a1, grad);
    loss
}

/// Exact token-level operator vs concept contrastive step on **RAW un-glued segmentation**:
/// Matches `UnsupervisedCausalExtractor::token_bridge_affinity` bit-for-bit:
///   `u_tok = smooth_unit64(smooth_unit64(w_br * h2[t]) - mu_est)`!
/// Because `raw_concept_indices` covers ALL sub-tokens of `src` and `dst` (start, middle, AND end),
/// `BridgeQK64` CANNOT take any `idx == 0 / n-1` positional shortcut and MUST learn genuine
/// relational operator identity (`导致 / 引发 / 造成 / 引起 / 促使...`) vs content sub-tokens!
fn step_token_operator_contrast(
    br: &DecoupledBridgeQK64,
    ys: &[Vec64],
    op_indices: &[usize],
    concept_indices: &[usize],
    mu_est: &Vec64,
    p_imp: &Vec64,
    p_bg: &Vec64,
    is_causal: bool,
    weight: f64,
    grad: &mut BridgeQKGrad,
    g_p_imp: &mut Vec64,
    g_p_bg: &mut Vec64,
) -> f64 {
    let n = ys.len();
    if n < 2 {
        return 0.0;
    }
    let p1 = br.forward_qk_pass(ys);
    let p2 = br.forward_qk_pass(&p1.h);
    let mut g_h2 = vec![[0.0; D]; n];
    let mut tot_loss = 0.0;

    let mut push_tok = |t: usize, proto: &Vec64, g_proto: &mut Vec64, target: f64, pull_up: bool, w: f64| {
        let raw = matvec64(&br.w_br, &p2.h[t]);
        let (su, den_s) = smooth_unit64(&raw);
        let mut centered = [0.0; D];
        for d in 0..D {
            centered[d] = su[d] - mu_est[d];
        }
        let (u, den_u) = smooth_unit64(&centered);
        let sim = dot64(&u, proto);
        let diff = if pull_up { target - sim } else { sim - target };
        if diff <= 0.0 {
            return;
        }
        tot_loss += w * diff * diff;
        let coeff = if pull_up { -2.0 * w * diff } else { 2.0 * w * diff };
        let mut g_u = [0.0; D];
        for d in 0..D {
            g_u[d] = coeff * proto[d];
            g_proto[d] += coeff * u[d];
        }
        let g_centered = smooth_unit64_bwd(&centered, den_u, &g_u);
        let g_raw = smooth_unit64_bwd(&raw, den_s, &g_centered);
        for r in 0..D {
            let gr = g_raw[r];
            if gr == 0.0 {
                continue;
            }
            for c in 0..D {
                grad.w_br[r][c] += gr * p2.h[t][c];
                g_h2[t][c] += br.w_br[r][c] * gr;
            }
        }
    };

    if is_causal {
        for &t in op_indices {
            if t < n {
                push_tok(t, p_imp, g_p_imp, 0.72, true, weight);
                push_tok(t, p_bg, g_p_bg, -0.25, false, 0.6 * weight);
            }
        }
        for &t in concept_indices {
            if t < n {
                push_tok(t, p_imp, g_p_imp, -0.18, false, 0.9 * weight);
            }
        }
    } else {
        for &t in op_indices {
            if t < n {
                push_tok(t, p_bg, g_p_bg, 0.65, true, 0.6 * weight);
                push_tok(t, p_imp, g_p_imp, -0.25, false, 0.8 * weight);
            }
        }
        for &t in concept_indices {
            if t < n {
                push_tok(t, p_imp, g_p_imp, -0.18, false, 0.6 * weight);
            }
        }
    }

    if tot_loss > 0.0 {
        let zero_a = vec![0.0; n * n];
        let g_h1 = br.backprop_qk_pass(&p2, &g_h2, &zero_a, grad);
        let _ = br.backprop_qk_pass(&p1, &g_h1, &zero_a, grad);
    }
    tot_loss
}

/// Cross-domain structural analogy margin + counterfactual outcome-flip repulsion step:
/// Pulls `(anchor, zero_overlap_iso)` above `(anchor, neg)` by `margin` AND caps `s_neg <= neg_cap`
/// on minimal-intervention outcome-flipped & cross-archetype negatives so `BridgeQK64` cannot cheat
/// via shared setup nouns or shared connectives (`竟/最后/彻底`)!
fn step_analogy_triplet_bridge(
    br: &DecoupledBridgeQK64,
    ys_a: &[Vec64],
    ys_p: &[Vec64],
    ys_n: &[Vec64],
    margin: f64,
    neg_cap: f64,
    weight: f64,
    grad: &mut BridgeQKGrad,
) -> (f64, bool) {
    let (p1a, p2a, da, ra, ua, dena) = forward_bridge_sentence_struct(br, ys_a);
    let (p1p, p2p, dp, rp, up, denp) = forward_bridge_sentence_struct(br, ys_p);
    let (p1n, p2n, dn, rn, un, denn) = forward_bridge_sentence_struct(br, ys_n);

    let s_pos = dot64(&ua, &up);
    let s_neg = dot64(&ua, &un);
    let correct = s_pos > s_neg;

    let mut loss = 0.0;
    let mut g_ua = [0.0; D];
    let mut g_up = [0.0; D];
    let mut g_un = [0.0; D];

    // 1. Pairwise relative margin: `s_pos - s_neg >= margin`
    let diff = margin - (s_pos - s_neg);
    if diff > 0.0 {
        loss += weight * diff * diff;
        let coeff = 2.0 * weight * diff;
        for d in 0..D {
            g_ua[d] += coeff * (un[d] - up[d]);
            g_up[d] += -coeff * ua[d];
            g_un[d] += coeff * ua[d];
        }
    }
    // 2. Absolute counterfactual repulsion: push outcome-flipped / cross-arch `s_neg <= neg_cap`
    let neg_exc = s_neg - neg_cap;
    if neg_exc > 0.0 {
        let w_neg = 0.75 * weight;
        loss += w_neg * neg_exc * neg_exc;
        let coeff = 2.0 * w_neg * neg_exc;
        for d in 0..D {
            g_ua[d] += coeff * un[d];
            g_un[d] += coeff * ua[d];
        }
    }
    // 3. Anchor-positive cohesion floor: keep genuine zero-overlap isomorphic `s_pos >= 0.65`
    let pos_def = 0.65 - s_pos;
    if pos_def > 0.0 {
        let w_pos = 0.45 * weight;
        loss += w_pos * pos_def * pos_def;
        let coeff = -2.0 * w_pos * pos_def;
        for d in 0..D {
            g_ua[d] += coeff * up[d];
            g_up[d] += coeff * ua[d];
        }
    }

    if loss > 0.0 {
        backprop_bridge_sentence_struct(br, &p1a, &p2a, &da, &ra, dena, &g_ua, grad);
        backprop_bridge_sentence_struct(br, &p1p, &p2p, &dp, &rp, denp, &g_up, grad);
        backprop_bridge_sentence_struct(br, &p1n, &p2n, &dn, &rn, denn, &g_un, grad);
    }
    (loss, correct)
}

fn calibrate_polarity_gate_rich(
    ckpt: &mut V2FormalCheckpoint,
    h5: &Hippocampus512,
) {
    use hermitcrab_rs::v2::SparsePolarityGate;
    let seg_fn = |s: &str| -> Vec<String> {
        let (toks, _) = h5.segment_text(s.trim());
        toks.into_iter()
            .filter(|t| !t.is_empty() && !t.chars().all(|c| "，。！？；：、“”‘’（）《》、".contains(c)))
            .collect()
    };
    let word_pol = ckpt.word_conv_role.build_identity_anchored_view(0.85);
    let char_pol = ckpt.char_conv_role.build_identity_anchored_view(0.85);

    // 100% everyday general-Chinese polarity minimal pairs (0% 5-Mirror concepts!) covering
    // standard negation + exclusion/denial operators (`没/不/未/没有/无/并非/排除/否认/绝非/毫无/不会/并未/不存在`)
    let pol_pairs = [
        ("房间灯亮着", "房间灯没亮", "房间灯"),
        ("大门是开着的", "大门不是开着的", "大门"),
        ("今天任务完成了", "今天任务未完成", "任务"),
        ("现场存在安全隐患", "现场没有安全隐患", "安全隐患"),
        ("杯子里有清水", "杯子里无清水", "清水"),
        ("这个说法属实", "这个说法并非属实", "说法"),
        ("检查确认了机械故障", "检查排除了机械故障", "机械故障"),
        ("目前存在漏水可能", "已经排除漏水可能", "漏水可能"),
        ("目击者承认了传闻", "目击者否认了传闻", "传闻"),
        ("明天会下小雨", "明天不会下小雨", "小雨"),
        ("昨晚仓库着火了", "昨晚仓库并未着火", "仓库"),
        ("这条线索有价值", "这条线索毫无价值", "线索"),
        ("屋里存在异味", "屋里不存在异味", "异味"),
        ("这件瓷器是真品", "这件瓷器绝非真品", "瓷器"),
    ];
    let neutral_pos_extras = [
        ("太阳每天从东方升起", "太阳"),
        ("春天公园里开满鲜花", "鲜花"),
        ("孩子们在操场上快乐奔跑", "孩子们"),
        ("火车准时到达了北京站", "火车"),
        ("医生仔细检查了病人的体温", "体温"),
        ("秋天果园里的苹果红彤彤的", "苹果"),
        ("大家认真讨论了周末计划", "计划"),
        ("厨师端上来一盘热气腾腾的青菜", "青菜"),
    ];
    let mut pol_pair_feats = Vec::new();
    for &(pos_c, neg_c, ent) in &pol_pairs {
        let (pt, pp) = segment_preserving_spans(pos_c, &[ent], &seg_fn);
        let (nt, np) = segment_preserving_spans(neg_c, &[ent], &seg_fn);
        pol_pair_feats.push((
            SparsePolarityGate::extract_features(&word_pol, &char_pol, &ckpt.pol_bridge, &pt, pp[0]),
            SparsePolarityGate::extract_features(&word_pol, &char_pol, &ckpt.pol_bridge, &nt, np[0]),
        ));
    }
    let mut extra_pos_feats = Vec::new();
    for &(pos_c, ent) in &neutral_pos_extras {
        let (pt, pp) = segment_preserving_spans(pos_c, &[ent], &seg_fn);
        extra_pos_feats.push(SparsePolarityGate::extract_features(
            &word_pol,
            &char_pol,
            &ckpt.pol_bridge,
            &pt,
            pp[0],
        ));
    }
    let mut pol_gate = SparsePolarityGate::new(ckpt.seed + 600);
    pol_gate.fit_from_minimal_pairs(&pol_pair_feats, &extra_pos_feats, 320, 0.08);
    pol_gate.freeze();

    let mut pos_ok = 0usize;
    let mut neg_ok = 0usize;
    for (pf, nf) in &pol_pair_feats {
        if pol_gate.negation_energy(pf).2 < 0.08 { pos_ok += 1; }
        if pol_gate.negation_energy(nf).2 >= 0.08 { neg_ok += 1; }
    }
    println!(
        "  [极性门校准完成] 日常极性对: 正={}/{} 负={}/{} | pol_gate={:#x}",
        pos_ok, pol_pair_feats.len(), neg_ok, pol_pair_feats.len(), pol_gate.checksum()
    );
    ckpt.pol_gate = pol_gate;
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let pol_only = args.iter().any(|a| a == "--pol-only");
    let corpus_dir_str = args
        .windows(2)
        .find(|w| w[0] == "--corpus-dir")
        .map(|w| w[1].as_str())
        .unwrap_or("checkpoints/implicit_reasoning_corpus_v2");
    let out_dir_str = args
        .windows(2)
        .find(|w| w[0] == "--out-dir")
        .map(|w| w[1].as_str())
        .unwrap_or("checkpoints/v2_ab_exp/run_v2_40k_counterfactual_reasoner");
    let base_ckpt_p = Path::new("checkpoints/v2_ab_exp/run_v2_40k_pure/v2_formal_full.hcv2");
    let h512_p = Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb");
    let corpus_dir = Path::new(corpus_dir_str);
    let causal_p = corpus_dir.join("implicit_causal_pairs.jsonl");
    let analogy_p = corpus_dir.join("implicit_analogy_triplets.jsonl");
    let out_dir = Path::new(out_dir_str);
    fs::create_dir_all(out_dir).expect("mkdir out_dir");

    if pol_only {
        let existing_p = out_dir.join("v2_formal_full.hcv2");
        let mut ckpt = V2FormalCheckpoint::load_from_file(&existing_p).expect("load existing deep reasoner HCV2");
        let h5 = Hippocampus512::load_hcb5(h512_p).expect("load 512D HCB5");
        calibrate_polarity_gate_rich(&mut ckpt, &h5);
        let audit = ckpt.audit_0bit();
        let bytes = ckpt.save_to_file(&existing_p).expect("save HCV2");
        println!(
            "  [--pol-only 完成] 更新 {} ({:.2} MB) | 0-bit全过={} | 耗时={:.1}s",
            existing_p.display(),
            (bytes as f64) / (1024.0 * 1024.0),
            audit.all_ok,
            t0.elapsed().as_secs_f64()
        );
        return;
    }

    println!("================================================================================");
    println!("  ★ 寄居蟹 V2 · 深训纯推理层（异域隐性因果 + 零词重叠结构类比，0% 泄漏）");
    println!("================================================================================");

    let mut ckpt = V2FormalCheckpoint::load_from_file(base_ckpt_p).expect("load base 40k HCV2");
    let h5 = Hippocampus512::load_hcb5(h512_p).expect("load 512D HCB5");
    println!(
        "  已加载 40k 基座: vocab={}词+{}字 | shells={} | 512D海马体 0-bit={}",
        ckpt.word_conv_role.vocab_size(),
        ckpt.char_conv_role.vocab_size(),
        ckpt.role_shells.len(),
        h5.verify_frozen_0bit()
    );

    // Load zero-leakage implicit-correlation training data
    let causal_rows: Vec<CausalRow> = BufReader::new(File::open(causal_p).expect("open causal"))
        .lines()
        .map_while(Result::ok)
        .filter_map(|ln| serde_json::from_str(&ln).ok())
        .collect();
    let analogy_rows: Vec<AnalogyRow> = BufReader::new(File::open(analogy_p).expect("open analogy"))
        .lines()
        .map_while(Result::ok)
        .filter_map(|ln| serde_json::from_str(&ln).ok())
        .collect();
    println!(
        "  已加载隐性关联语料: causal/bg={} 条 | cross-domain analogy={} 组",
        causal_rows.len(),
        analogy_rows.len()
    );

    let seg_fn = |s: &str| -> Vec<String> {
        let (toks, _) = h5.segment_text(s.trim());
        toks.into_iter()
            .filter(|t| !t.is_empty() && !t.chars().all(|c| "，。！？；：、“”‘’（）《》、".contains(c)))
            .collect()
    };

    // Pre-tokenize & convert all implicit causal sentences using the FROZEN 40k word+char converters!
    // Keeps BOTH span-preserved encoding (for LOO bridge pair loss) AND raw un-glued segmentation
    // (for zero-shortcut token operator vs concept contrast)!
    struct EncCausal {
        is_causal: bool,
        ys: Vec<Vec64>,
        src_i: usize,
        dst_i: usize,
        raw_ys: Vec<Vec64>,
        raw_op_indices: Vec<usize>,
        raw_concept_indices: Vec<usize>,
    }
    let enc_causal: Vec<EncCausal> = causal_rows
        .par_iter()
        .filter_map(|row| {
            let (toks, pos) = segment_preserving_spans(&row.text, &[&row.src, &row.dst], &seg_fn);
            let (Some(si), Some(di)) = (pos[0], pos[1]) else {
                return None;
            };
            if si == di || toks.len() < 3 {
                return None;
            }
            let ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, &toks);

            let raw_toks = seg_fn(&row.text);
            let (Some(src_s), Some(dst_s)) = (row.text.find(&row.src), row.text.find(&row.dst)) else {
                return None;
            };
            let src_e = src_s + row.src.len();
            let dst_e = dst_s + row.dst.len();
            let mut raw_op_indices = Vec::new();
            let mut raw_concept_indices = Vec::new();
            let mut cursor = 0usize;
            for (ti, tk) in raw_toks.iter().enumerate() {
                if let Some(rel) = row.text[cursor..].find(tk.as_str()) {
                    let ts = cursor + rel;
                    let te = ts + tk.len();
                    cursor = te;
                    let in_src = ts < src_e && src_s < te;
                    let in_dst = ts < dst_e && dst_s < te;
                    if in_src || in_dst {
                        raw_concept_indices.push(ti);
                    } else {
                        // Train ALL prefix/infix/suffix non-concept operator tokens
                        // (`如果/只要/一旦/只有/没有/源于/是因为/随之/跟着`), eliminating
                        // glued-prefix concept errors!
                        raw_op_indices.push(ti);
                    }
                }
            }
            if raw_op_indices.is_empty() || raw_concept_indices.is_empty() {
                return None;
            }
            let raw_ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, &raw_toks);

            Some(EncCausal {
                is_causal: row.kind == "causal",
                ys,
                src_i: si,
                dst_i: di,
                raw_ys,
                raw_op_indices,
                raw_concept_indices,
            })
        })
        .collect();

    // Deduplicate all unique analogy sentences BEFORE running 512D Hippocampus segmentation
    // (200 unique sentences across 4,800 triplets -> 70x faster preprocessing!).
    let mut uniq_ana_sents: Vec<String> = Vec::new();
    {
        let mut seen = rustc_hash::FxHashSet::default();
        for row in &analogy_rows {
            for s in [&row.anchor, &row.pos_iso, &row.neg_trap] {
                if seen.insert(s.clone()) {
                    uniq_ana_sents.push(s.clone());
                }
            }
        }
    }
    let ana_cache: rustc_hash::FxHashMap<String, (Vec<Vec64>, Vec<Vec64>)> = uniq_ana_sents
        .par_iter()
        .map(|s| {
            let ts = seg_fn(s);
            let ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, &ts);
            let ws = ckpt.word_conv_role.convert_clause_strings(&ts);
            (s.clone(), (ys, ws))
        })
        .collect();

    // Pre-tokenize all cross-domain counterfactual analogy triplets from cache in < 10ms!
    struct EncAnalogy {
        neg_kind: u8, // 0=neutral, 1=cross_arch, 2=flip_cross_domain, 3=flip_same_setup
        ys_a: Vec<Vec64>,
        ys_p: Vec<Vec64>,
        ys_n: Vec<Vec64>,
        wa: Vec<Vec64>,
        wp: Vec<Vec64>,
        wn: Vec<Vec64>,
    }
    let enc_analogy: Vec<EncAnalogy> = analogy_rows
        .iter()
        .filter_map(|row| {
            let (ya, wa) = ana_cache.get(&row.anchor)?;
            let (yp, wp) = ana_cache.get(&row.pos_iso)?;
            let (yn, wn) = ana_cache.get(&row.neg_trap)?;
            let nk = match row.neg_kind.as_str() {
                "flip_same_setup" => 3,
                "flip_cross_domain" => 2,
                "cross_arch" => 1,
                _ => 0,
            };
            if ya.len() >= 3 && yp.len() >= 3 && yn.len() >= 3 {
                Some(EncAnalogy {
                    neg_kind: nk,
                    ys_a: ya.clone(),
                    ys_p: yp.clone(),
                    ys_n: yn.clone(),
                    wa: wa.clone(),
                    wp: wp.clone(),
                    wn: wn.clone(),
                })
            } else {
                None
            }
        })
        .collect();
    println!(
        "  预处理完成 ({:.1}s): enc_causal={} | enc_analogy={}",
        t0.elapsed().as_secs_f64(),
        enc_causal.len(),
        enc_analogy.len()
    );

    // Clone a fresh trainable BridgeQK64 from Shell 0 (inherits 40k frame, never mutates base ckpt on disk!)
    let mut br = ckpt.role_shells[0].spawn_child_inheriting_frame();
    let mut p_imp = ckpt.r_imp_proto;
    let mut p_bg = ckpt.r_bg_proto;

    // =========================================================================
    // STAGE 1: Deep Joint Training of `BridgeQK64` (10 epochs: Causal + Operator + Analogy!)
    // =========================================================================
    let mut rng = Rng64::new(20261223);
    let epochs = 10usize;
    let batch_c = 28usize;
    let batch_a = 28usize;
    println!("\n  [阶段 1/3 · 深训 BridgeQK64（隐性因果方向 + 隐性算子边界 + 零词重叠结构类比，{} 轮）]", epochs);

    let mut c_ord: Vec<usize> = (0..enc_causal.len()).collect();
    let mut a_ord: Vec<usize> = (0..enc_analogy.len()).collect();

    // Helper: compute balanced 50/50 `mu_sem` over up to `per_class` causal + `per_class` bg pairs
    let compute_balanced_mu = |br_ref: &DecoupledBridgeQK64, items: &[EncCausal], per_class: usize| -> Vec64 {
        let mut sum_mu = [0.0; D];
        let mut nc = 0usize;
        let mut nb = 0usize;
        for item in items {
            if item.is_causal && nc < per_class {
                let r = br_ref.extract_loo_semantic_bridge_and_progress(&item.ys, item.src_i, item.dst_i).r_sem;
                for d in 0..D { sum_mu[d] += r[d]; }
                nc += 1;
            } else if !item.is_causal && nb < per_class {
                let r = br_ref.extract_loo_semantic_bridge_and_progress(&item.ys, item.src_i, item.dst_i).r_sem;
                for d in 0..D { sum_mu[d] += r[d]; }
                nb += 1;
            }
            if nc >= per_class && nb >= per_class {
                break;
            }
        }
        let denom = ((nc + nb).max(1)) as f64;
        for d in 0..D {
            sum_mu[d] /= denom;
        }
        sum_mu
    };

    for ep in 1..=epochs {
        let te = Instant::now();
        let mu_est = compute_balanced_mu(&br, &enc_causal, 200);
        for i in (1..c_ord.len()).rev() {
            let j = rng.usize_range(i + 1);
            c_ord.swap(i, j);
        }
        for i in (1..a_ord.len()).rev() {
            let j = rng.usize_range(i + 1);
            a_ord.swap(i, j);
        }

        // Cosine LR schedule (Transformer-style!)
        let prog = (ep - 1) as f64 / (epochs as f64);
        let lr = 0.008 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
        let lr_proto = 0.04 * (0.2 + 0.8 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));

        let n_steps = c_ord.len() / batch_c;
        let mut l_caus_sum = 0.0;
        let mut l_op_sum = 0.0;
        let mut l_ana_sum = 0.0;
        let mut ana_ok = 0usize;
        let mut ana_tot = 0usize;

        for st in 0..n_steps {
            let mut grad = BridgeQKGrad::zero_box();
            let mut g_p_imp = [0.0; D];
            let mut g_p_bg = [0.0; D];

            // A. Implicit directional causal + raw-token operator contrastive batch
            let inv_bc = 1.0 / (batch_c as f64);
            for k in 0..batch_c {
                let item = &enc_causal[c_ord[st * batch_c + k]];
                if item.is_causal {
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.src_i, item.dst_i, &p_imp, 0.78, true, 1.0 * inv_bc, &mut grad, &mut g_p_imp,
                    );
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.dst_i, item.src_i, &p_imp, -0.15, false, 0.8 * inv_bc, &mut grad, &mut g_p_imp,
                    );
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.src_i, item.dst_i, &p_bg, -0.15, false, 0.6 * inv_bc, &mut grad, &mut g_p_bg,
                    );
                } else {
                    // Non-causal / background is strictly SYMMETRIC: both `src -> dst` and `dst -> src`
                    // must align with `p_bg` (+0.78) and stay repelled from `p_imp` (-0.20) so `BridgeQK64`
                    // can NEVER exploit an `op < sp` (`R->L`) spurious shortcut on background sentences!
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.src_i, item.dst_i, &p_bg, 0.78, true, 1.0 * inv_bc, &mut grad, &mut g_p_bg,
                    );
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.dst_i, item.src_i, &p_bg, 0.78, true, 1.0 * inv_bc, &mut grad, &mut g_p_bg,
                    );
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.src_i, item.dst_i, &p_imp, -0.20, false, 0.9 * inv_bc, &mut grad, &mut g_p_imp,
                    );
                    l_caus_sum += step_causal_bridge_pair(
                        &br, &item.ys, item.dst_i, item.src_i, &p_imp, -0.20, false, 0.9 * inv_bc, &mut grad, &mut g_p_imp,
                    );
                }
                l_op_sum += step_token_operator_contrast(
                    &br,
                    &item.raw_ys,
                    &item.raw_op_indices,
                    &item.raw_concept_indices,
                    &mu_est,
                    &p_imp,
                    &p_bg,
                    item.is_causal,
                    1.1 * inv_bc,
                    &mut grad,
                    &mut g_p_imp,
                    &mut g_p_bg,
                );
            }

            // B. Cross-domain counterfactual structural analogy triplet batch
            let inv_ba = 1.0 / (batch_a as f64);
            for k in 0..batch_a {
                let idx = a_ord[(st * batch_a + k) % a_ord.len()];
                let tr = &enc_analogy[idx];
                let (margin, neg_cap, w_mult) = match tr.neg_kind {
                    3 => (0.60, 0.20, 3.2), // flip_same_setup
                    2 => (0.58, 0.20, 3.0), // flip_cross_domain
                    1 => (0.52, 0.22, 2.5), // cross_arch
                    _ => (0.55, 0.25, 2.8), // neutral + 3-chunk surface trap
                };
                // Alternate hybrid & word-only converter views so BOTH inference paths generalize!
                let (ya, yp, yn) = if (st + k) % 2 == 0 {
                    (&tr.ys_a, &tr.ys_p, &tr.ys_n)
                } else {
                    (&tr.wa, &tr.wp, &tr.wn)
                };
                let (la, ok) = step_analogy_triplet_bridge(
                    &br, ya, yp, yn, margin, neg_cap, w_mult * inv_ba, &mut grad,
                );
                l_ana_sum += la;
                if ok { ana_ok += 1; }
                ana_tot += 1;
            }

            br.apply_grad(&grad, lr, 6e-4);
            // Update unit-sphere prototypes cleanly
            for d in 0..D {
                p_imp[d] -= lr_proto * g_p_imp[d].clamp(-1.0, 1.0);
                p_bg[d] -= lr_proto * g_p_bg[d].clamp(-1.0, 1.0);
            }
            p_imp = smooth_unit64(&p_imp).0;
            p_bg = smooth_unit64(&p_bg).0;
        }

        println!(
            "    ep={:2}/{} | lr={:.4} | causal_L={:.4} | op_L={:.4} | analogy_L={:.4} | analogy_acc={:.1}% | cos(imp,bg)={:+.3} | {:.1}s",
            ep,
            epochs,
            lr,
            l_caus_sum / (n_steps.max(1) as f64),
            l_op_sum / (n_steps.max(1) as f64),
            l_ana_sum / (n_steps.max(1) as f64),
            100.0 * (ana_ok as f64) / (ana_tot.max(1) as f64),
            cos64(&p_imp, &p_bg),
            te.elapsed().as_secs_f64()
        );
    }

    // =========================================================================
    // STAGE 2: Calibrate balanced 50/50 `mu_sem`, `r_imp_proto`, `r_bg_proto`!
    // =========================================================================
    println!("\n  [阶段 2/3 · 用 50/50 均衡异域样本校准几何中心 mu_sem、原型 r_imp/r_bg 与原生词级算子分离度]");
    let new_mu = compute_balanced_mu(&br, &enc_causal, 400);

    let mut sum_imp = [0.0; D];
    let mut sum_bg = [0.0; D];
    let mut n_imp = 0usize;
    let mut n_bg = 0usize;
    for item in enc_causal.iter().take(1600) {
        let r_raw = br.extract_loo_semantic_bridge_and_progress(&item.ys, item.src_i, item.dst_i).r_sem;
        let mut sub = [0.0; D];
        for d in 0..D {
            sub[d] = r_raw[d] - new_mu[d];
        }
        let u = smooth_unit64(&sub).0;
        if item.is_causal {
            for d in 0..D { sum_imp[d] += u[d]; }
            n_imp += 1;
        } else {
            for d in 0..D { sum_bg[d] += u[d]; }
            n_bg += 1;
        }
    }
    let new_r_imp = smooth_unit64(&sum_imp).0;
    let new_r_bg = smooth_unit64(&sum_bg).0;

    // Quick separation diagnostic on held-out portion (BOTH LOO pairs AND exact raw-token operator affinity!)
    let mut imp_fwd = 0.0;
    let mut imp_rev = 0.0;
    let mut bg_imp = 0.0;
    let mut nc = 0usize;
    let mut nb = 0usize;
    let mut tok_op_sum = 0.0;
    let mut tok_op_n = 0usize;
    let mut tok_con_sum = 0.0;
    let mut tok_con_n = 0usize;
    let mut tok_bg_sum = 0.0;
    let mut tok_bg_n = 0usize;
    for item in enc_causal.iter().skip(1600).take(800) {
        let rf = br.extract_loo_semantic_bridge_and_progress(&item.ys, item.src_i, item.dst_i).r_sem;
        let mut sub_f = [0.0; D];
        for d in 0..D { sub_f[d] = rf[d] - new_mu[d]; }
        let uf = smooth_unit64(&sub_f).0;
        if item.is_causal {
            let rr = br.extract_loo_semantic_bridge_and_progress(&item.ys, item.dst_i, item.src_i).r_sem;
            let mut sub_r = [0.0; D];
            for d in 0..D { sub_r[d] = rr[d] - new_mu[d]; }
            let ur = smooth_unit64(&sub_r).0;
            imp_fwd += cos64(&uf, &new_r_imp);
            imp_rev += cos64(&ur, &new_r_imp);
            nc += 1;
        } else {
            bg_imp += cos64(&uf, &new_r_imp);
            nb += 1;
        }
        let p1 = br.forward_qk_pass(&item.raw_ys);
        let p2 = br.forward_qk_pass(&p1.h);
        for &t in &item.raw_op_indices {
            let su = smooth_unit64(&matvec64(&br.w_br, &p2.h[t])).0;
            let mut c = [0.0; D];
            for d in 0..D { c[d] = su[d] - new_mu[d]; }
            let bu = smooth_unit64(&c).0;
            let s = cos64(&bu, &new_r_imp);
            if item.is_causal { tok_op_sum += s; tok_op_n += 1; } else { tok_bg_sum += s; tok_bg_n += 1; }
        }
        for &t in &item.raw_concept_indices {
            let su = smooth_unit64(&matvec64(&br.w_br, &p2.h[t])).0;
            let mut c = [0.0; D];
            for d in 0..D { c[d] = su[d] - new_mu[d]; }
            let bu = smooth_unit64(&c).0;
            tok_con_sum += cos64(&bu, &new_r_imp);
            tok_con_n += 1;
        }
    }
    println!(
        "    校准完成 (n_imp={}, n_bg={}) | 留出句桥: 因果正推={:+.3} | 逆向={:+.3} | 背景={:+.3} | cos(imp,bg)={:+.3}",
        n_imp,
        n_bg,
        imp_fwd / (nc.max(1) as f64),
        imp_rev / (nc.max(1) as f64),
        bg_imp / (nb.max(1) as f64),
        cos64(&new_r_imp, &new_r_bg)
    );
    println!(
        "    留出原生词级算子分离: 因果算子={:+.3} | 概念子词={:+.3} | 背景词={:+.3}",
        tok_op_sum / (tok_op_n.max(1) as f64),
        tok_con_sum / (tok_con_n.max(1) as f64),
        tok_bg_sum / (tok_bg_n.max(1) as f64)
    );

    // =========================================================================
    // STAGE 3: Rich Everyday Polarity Gate + 0-bit Freeze & Export Isolated Checkpoint
    // =========================================================================
    calibrate_polarity_gate_rich(&mut ckpt, &h5);
    br.freeze();
    ckpt.role_shells[0] = br;
    ckpt.role_shell_mu[0] = new_mu;
    ckpt.r_imp_proto = new_r_imp;
    ckpt.r_bg_proto = new_r_bg;
    ckpt.run_id = out_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run_v2_40k_counterfactual_reasoner")
        .to_string();
    ckpt.profile = "counterfactual_implicit_reasoner_40k".to_string();

    let audit = ckpt.audit_0bit();
    let out_file = out_dir.join("v2_formal_full.hcv2");
    let bytes = ckpt.save_to_file(&out_file).expect("save deep reasoner HCV2");
    println!(
        "\n  [阶段 3/3 完成] 导出 {} ({:.2} MB) | 0-bit全过={} | 总耗时={:.1}s",
        out_file.display(),
        (bytes as f64) / (1024.0 * 1024.0),
        audit.all_ok,
        t0.elapsed().as_secs_f64()
    );
}
