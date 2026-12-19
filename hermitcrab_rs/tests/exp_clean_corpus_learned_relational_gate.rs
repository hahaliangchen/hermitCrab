//! Isolated Research Experiment: Clean Chinese Corpora (`CMRC2018 + C3 + WikiHow`)
//! + Pure-Relational End-to-End Learned Dynamic Gate (ZERO `x_cont` literal-word-repeat crutch!).
//!
//! Directly addresses two core discoveries:
//! 1. Train & evaluate on 100% CLEAN Chinese corpora (ZERO PDF-OCR book covers / `画像砖` captions!),
//!    with strict 10-char window anti-leakage assertion between train and unseen `test` articles.
//! 2. Replace the old rigid heuristic gate (`0.55 * y_res + 0.85 * x_cont - 0.04` into `c²/(c²+0.05)`,
//!    which implicitly forced surface word repetition `x_cont` to open the gate and choked zero-overlap
//!    true continuations to `g ≈ 0.29`) with a **100% Pure-Relational Learned Dynamic Gate**:
//!    - Computes 3 pure-`y` relational signals (`r_flow` via dedicated `W_gate`, `r_step` via `W_step`,
//!      `r_field` via gated relational field accumulation — ZERO literal word overlap `x_cont`!).
//!    - Passes through a learnable sparse-zero saturating gate `g = ReLU(z)² / (ReLU(z)² + γ² + 0.01)`
//!      with differentiable gated updates for `state` (`mat8_lie_op`), `e_last`, and `field`.
//!    - Trained end-to-end in true 1-pass online streaming with self-supervised detour injection
//!      (real clauses from OTHER clean articles), verified by central finite-difference BPTT check!

use hermitcrab_rs::v2::math64::{
    cos64, dot64, mat8_lie_op, mat8_mul, mat8_to_vec64, matvec64_unit, smooth_unit64, soft_cap64,
    vec64_to_mat8, Rng64, Vec64,
};
use hermitcrab_rs::v2::outer_blocks::DEFAULT_EVENT_CAP;
use hermitcrab_rs::v2::{DualTrackNarrativeTracker, Hippocampus, WholeSentenceConverter};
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

// ============================================================================
// TEST 1: Exact Finite-Difference BPTT Verification of `hermitcrab_rs::v2::DualTrackNarrativeTracker`!
// ============================================================================
#[test]
fn test_clean_gate_exact_bptt_gradient_check() {
    println!("\n===========================================================================");
    println!("  [梯度核查] src/v2 DualTrackNarrativeTracker 纯关系动态自学门控 (5步含闲笔BPTT)");
    println!("===========================================================================");
    let mut model = DualTrackNarrativeTracker::new(7101);
    model.g_tau = -0.35;
    let mut rng = Rng64::new(7102);
    let mk_clause = |r: &mut Rng64, len: usize| -> Vec<Vec64> {
        (0..len).map(|_| r.unit_vec64()).collect()
    };
    let seq = vec![
        mk_clause(&mut rng, 4),
        mk_clause(&mut rng, 5),
        mk_clause(&mut rng, 4),
        mk_clause(&mut rng, 4),
        mk_clause(&mut rng, 5),
    ];
    let mask = [true, true, false, false, true];
    let pos = mk_clause(&mut rng, 4);
    let skip = mk_clause(&mut rng, 4);
    let n1 = mk_clause(&mut rng, 4);
    let n2 = mk_clause(&mut rng, 4);
    let negs: Vec<&[Vec64]> = vec![&n1, &n2];

    let (_, grad) = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true);

    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_grad = 0.0f64;

    for &(i, j) in &[(0, 3), (17, 41), (55, 12)] {
        macro_rules! check_mat {
            ($field:ident, $gfield:ident) => {{
                model.$field[i][j] += eps;
                let lp = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
                model.$field[i][j] -= 2.0 * eps;
                let lm = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
                model.$field[i][j] += eps;
                let num = (lp - lm) / (2.0 * eps);
                max_grad = max_grad.max(num.abs());
                max_err = max_err.max((num - grad.$gfield[i][j]).abs());
            }};
        }
        check_mat!(w_fwd, w_fwd);
        check_mat!(w_step, w_step);
        check_mat!(w_gate, w_gate);

        model.compressor.c_self[i][j] += eps;
        let lp = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.compressor.c_self[i][j] -= 2.0 * eps;
        let lm = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.compressor.c_self[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.comp.c_self[i][j]).abs());
    }
    for &i in &[2, 19, 48] {
        model.init_state[i] += eps;
        let lp = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.init_state[i] -= 2.0 * eps;
        let lm = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.init_state[i] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.init_state[i]).abs());
    }
    let mut scalar_max_err = 0.0f64;
    let mut scalar_max_g = 0.0f64;
    for k in 0..3 {
        model.g_w[k] += eps;
        let lp = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.g_w[k] -= 2.0 * eps;
        let lm = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.g_w[k] += eps;
        let num = (lp - lm) / (2.0 * eps);
        scalar_max_g = scalar_max_g.max(num.abs());
        scalar_max_err = scalar_max_err.max((num - grad.g_w[k]).abs());
    }
    {
        model.g_tau += eps;
        let lp = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.g_tau -= 2.0 * eps;
        let lm = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.g_tau += eps;
        let num = (lp - lm) / (2.0 * eps);
        scalar_max_g = scalar_max_g.max(num.abs());
        scalar_max_err = scalar_max_err.max((num - grad.g_tau).abs());
    }
    {
        model.g_gamma += eps;
        let lp = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.g_gamma -= 2.0 * eps;
        let lm = model.window_loss_and_grad_gated(&seq, &mask, &pos, Some(&skip), &negs, true).0;
        model.g_gamma += eps;
        let num = (lp - lm) / (2.0 * eps);
        scalar_max_g = scalar_max_g.max(num.abs());
        scalar_max_err = scalar_max_err.max((num - grad.g_gamma).abs());
    }

    println!(
        "  [PASS] 矩阵BPTT max_err={:.3e} (|g|={:.3e}) | 门控标量(g_w/tau/gamma) max_err={:.3e} (|g|={:.3e})",
        max_err, max_grad, scalar_max_err, scalar_max_g
    );
    assert!(max_grad > 1e-3 && scalar_max_g > 1e-3, "Gradients must be active!");
    assert!(max_err < 1e-7 && scalar_max_err < 1e-7, "BPTT gradient mismatch!");
}

// ============================================================================
// Clean Corpus Loader: `CMRC2018` + `C3` + `WikiHow` (ZERO OCR / Book-Cover Noise!)
// ============================================================================
fn strip_for_leak(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() && !c.is_ascii())
        .collect()
}

fn is_clean_chinese_clause(toks: &[String]) -> bool {
    if toks.len() < 3 || toks.len() > 22 {
        return false;
    }
    let mut zh_chars = 0usize;
    let mut ascii_letters = 0usize;
    for w in toks {
        for c in w.chars() {
            if ('\u{4E00}'..='\u{9FFF}').contains(&c) {
                zh_chars += 1;
            } else if c.is_ascii_alphabetic() {
                ascii_letters += 1;
            }
        }
    }
    zh_chars >= 5 && ascii_letters <= 3
}

fn segment_clean_article(jb: &Jieba, text: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for raw_c in Hippocampus::split_natural_clauses(text) {
        let toks: Vec<String> = jb
            .cut(&raw_c, false)
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| {
                !s.is_empty()
                    && !matches!(
                        s.as_str(),
                        "，" | "。" | "！" | "？" | "；" | "：" | "、" | "“" | "”" | "（" | "）"
                            | "《" | "》" | "‘" | "’" | "-" | "—" | "(" | ")" | "," | "."
                    )
            })
            .collect();
        if is_clean_chinese_clause(&toks) {
            out.push(toks);
        }
    }
    out
}

fn build_10char_windows(texts: &[String]) -> FxHashSet<String> {
    let mut set = FxHashSet::default();
    for t in texts {
        let chs: Vec<char> = strip_for_leak(t).chars().collect();
        if chs.len() >= 10 {
            for i in 0..=chs.len() - 10 {
                set.insert(chs[i..i + 10].iter().collect());
            }
        }
    }
    set
}

fn hits_leak(text: &str, leak_set: &FxHashSet<String>) -> bool {
    let chs: Vec<char> = strip_for_leak(text).chars().collect();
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

fn lexical_overlap_score(hist: &[Vec<String>], cand: &[String]) -> f64 {
    let mut hset: FxHashSet<&str> = FxHashSet::default();
    for c in hist {
        for w in c {
            hset.insert(w.as_str());
        }
    }
    if cand.is_empty() || hset.is_empty() {
        return 0.0;
    }
    let mut hits = 0.0;
    for w in cand {
        if hset.contains(w.as_str()) {
            hits += if w.chars().count() >= 2 { 2.0 } else { 0.5 };
        }
    }
    hits / (cand.len() as f64)
}

fn share_content_word(a: &[String], b: &[String]) -> bool {
    let sa: FxHashSet<&str> = a
        .iter()
        .filter(|w| w.chars().count() >= 2)
        .map(|s| s.as_str())
        .collect();
    b.iter()
        .any(|w| w.chars().count() >= 2 && sa.contains(w.as_str()))
}

/// Old hardcoded heuristic gate (exact replica of old `0.55*y + 0.85*x - 0.04` for fair A/B!)
fn score_with_old_heuristic_gate(
    model: &DualTrackNarrativeTracker,
    hippo: &Hippocampus,
    hist_raw: &[Vec<String>],
    hist_y: &[Vec<Vec64>],
    cand_y: &[Vec64],
    use_x_crutch: bool,
) -> (f64, Vec<f64>) {
    let mut state = vec64_to_mat8(&model.init_state);
    let mut gates = Vec::with_capacity(hist_y.len());
    let mut accepted_raw: Vec<Vec<String>> = Vec::new();
    for (idx, cy) in hist_y.iter().enumerate() {
        let cc = model.compressor.compress_clause(cy);
        let g = if idx >= 1 {
            let sv = mat8_to_vec64(&state);
            let (_, q_pred, _) = matvec64_unit(&model.w_fwd, &sv);
            let (u_cur, _) = smooth_unit64(&cc.e_vec);
            let y_res = dot64(&q_pred, &u_cur).max(0.0);
            let comb = if use_x_crutch {
                let xc = hippo.entity_continuity_score(&accepted_raw, &hist_raw[idx]);
                (0.55 * y_res + 0.85 * xc - 0.04).max(0.0)
            } else {
                (y_res - 0.12).max(0.0)
            };
            let c2 = comb * comb;
            c2 / (c2 + 0.05)
        } else {
            1.0
        };
        gates.push(g);
        if g > 0.20 || idx == 0 {
            accepted_raw.push(hist_raw[idx].clone());
        }
        let op = mat8_lie_op(&cc.e_vec, g);
        let prod = mat8_mul(&state, &op);
        let pre_v = mat8_to_vec64(&prod);
        let (cap_v, _) = soft_cap64(&pre_v, DEFAULT_EVENT_CAP);
        state = vec64_to_mat8(&cap_v);
    }
    let sv = mat8_to_vec64(&state);
    let (_, q_pred, _) = matvec64_unit(&model.w_fwd, &sv);
    let cc_next = model.compressor.compress_clause(cand_y);
    let (u_next, _) = smooth_unit64(&cc_next.e_vec);
    (dot64(&q_pred, &u_next), gates)
}

// ============================================================================
// TEST 2: Clean Corpora Streaming + Pure-Relational Learned Dynamic Gate!
// ============================================================================
#[test]
fn exp_clean_corpora_pure_relational_gate_streaming() {
    println!("\n===========================================================================");
    println!("  [干净语料 + 纯关系动态自学门控对照实验 (ZERO x_cont原词重复拐杖!)]");
    println!("  语料: CMRC2018 + C3 + WikiHow (100%干净现代中文, 零OCR封面/画像砖脏句!)");
    println!("===========================================================================");
    let t_total = Instant::now();
    let jb = Jieba::new();

    // 1. Load unique clean articles from official splits (CMRC2018 + C3 + WikiHow)
    let mut train_texts: Vec<String> = Vec::new();
    let mut test_texts: Vec<String> = Vec::new();
    let mut seen_tr: FxHashSet<String> = FxHashSet::default();
    let mut seen_te: FxHashSet<String> = FxHashSet::default();

    for &(rel, max_te) in &[
        ("chinese_open/qg_datasets/c3_reasoning_qa.jsonl", 140usize),
        ("chinese_open/qg_datasets/cmrc2018_qa.jsonl", 100usize),
    ] {
        let raw = fs::read_to_string(workspace_data_path(rel)).expect("read jsonl");
        let mut te_cnt = 0usize;
        for ln in raw.lines() {
            let ln = ln.trim();
            if ln.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(ln).expect("valid json");
            let sp = v["split"].as_str().unwrap_or("");
            let ctx = v["context"].as_str().unwrap_or("").trim();
            if ctx.chars().count() < 80 {
                continue;
            }
            if sp == "test" && te_cnt < max_te && seen_te.insert(ctx.to_string()) {
                test_texts.push(ctx.to_string());
                te_cnt += 1;
            } else if sp == "train" && seen_tr.insert(ctx.to_string()) {
                train_texts.push(ctx.to_string());
            }
        }
    }
    // Add WikiHow causal procedural Chinese guides strictly to train!
    {
        let raw = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl"))
            .expect("read wikihow");
        for ln in raw.lines() {
            let ln = ln.trim();
            if ln.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(ln).expect("valid json");
            let zh = v["zh"].as_str().unwrap_or("").trim();
            if zh.chars().count() >= 80 && seen_tr.insert(zh.to_string()) {
                train_texts.push(zh.to_string());
            }
        }
    }

    // Strict 10-char window anti-leakage purge against ALL unseen test articles!
    let leak_set = build_10char_windows(&test_texts);
    let mut purged_cnt = 0usize;
    let mut train_paras: Vec<Vec<Vec<String>>> = Vec::new();
    for t in &train_texts {
        if hits_leak(t, &leak_set) {
            purged_cnt += 1;
            continue;
        }
        let mut cs = segment_clean_article(&jb, t);
        if cs.len() >= 4 {
            // Cap ultra-long Wikipedia articles into coherent 18-clause chunks so transitions stay balanced
            cs.truncate(18);
            train_paras.push(cs);
        }
    }

    let mut eval_paras: Vec<Vec<Vec<String>>> = Vec::new();
    for t in &test_texts {
        let mut cs = segment_clean_article(&jb, t);
        if cs.len() >= 5 {
            cs.truncate(16);
            eval_paras.push(cs);
        }
    }

    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(7201);
    let mut all_conv_clauses: Vec<Vec<usize>> = Vec::new();
    let mut lid = 0usize;
    for p in &train_paras {
        for c in p {
            let out = hippo.ingest_words(lid, c);
            lid += 1;
            if out.is_new_for_reasoning {
                all_conv_clauses.push(conv.encode_strings_mut(c));
            }
        }
    }
    let tr_trans_tot: usize = train_paras.iter().map(|p| p.len().saturating_sub(1)).sum();
    let ev_clause_tot: usize = eval_paras.iter().map(|p| p.len()).sum();
    println!(
        "  [干净语料加载] 训={}篇干净文章({}唯一分句, {}条续接, 剔除10字泄漏={}篇) | 未见test={}篇({}分句)",
        train_paras.len(),
        all_conv_clauses.len(),
        tr_trans_tot,
        purged_cnt,
        eval_paras.len(),
        ev_clause_tot
    );

    // 2. Stage 1a: Online streaming WholeSentenceConverter -> 0-bit freeze!
    let t_s1a = Instant::now();
    conv.train_corpus(&all_conv_clauses, 2, 0.015, 0.16, 4, 0.0, 0.85);
    conv.freeze();
    let s1a_s = t_s1a.elapsed().as_secs_f64();

    let mut ev_w_tot = 0usize;
    let mut ev_w_oov = 0usize;
    for p in &eval_paras {
        for c in p {
            for w in c {
                ev_w_tot += 1;
                if conv.token_id(w).is_none() {
                    ev_w_oov += 1;
                }
            }
        }
    }
    println!(
        "  [Stage 1a 整句转换完成] 耗时 {:.2}s | 开放词表={} 词 | 0-bit冻结={} | 未见test生词率={}/{} ({:.1}%)",
        s1a_s,
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        ev_w_oov,
        ev_w_tot,
        100.0 * (ev_w_oov as f64) / (ev_w_tot.max(1) as f64)
    );

    let train_paras_y: Vec<Vec<Vec<Vec64>>> = train_paras
        .iter()
        .map(|p| p.iter().map(|c| conv.convert_clause_strings(c)).collect())
        .collect();
    let eval_paras_y: Vec<Vec<Vec<Vec64>>> = eval_paras
        .iter()
        .map(|p| p.iter().map(|c| conv.convert_clause_strings(c)).collect())
        .collect();

    // 3. Build unified shuffled 1-pass streaming transition stream (identical data for BOTH models!)
    let mut all_trans: Vec<(usize, usize)> = Vec::new();
    for (pi, p) in train_paras_y.iter().enumerate() {
        for ci in 0..p.len().saturating_sub(1) {
            all_trans.push((pi, ci));
        }
    }
    let mut rng_tr = Rng64::new(7209);
    for i in (1..all_trans.len()).rev() {
        let j = rng_tr.usize_below(i + 1);
        all_trans.swap(i, j);
    }
    let num_tp = train_paras_y.len();
    let max_steps = all_trans.len().min(48_000);

    // Train Model A (Control: No detour training, fixed g=1.0 during training)
    // AND Model B (NEW: Pure-Relational Learned Dynamic Gate, ZERO x_cont, 50% detour-injected streaming!)
    let t_s1b = Instant::now();
    let mut model_base = DualTrackNarrativeTracker::new(7300);
    let mut model_relgate = DualTrackNarrativeTracker::new(7300);

    for (step, &(pi, ci)) in all_trans.iter().take(max_steps).enumerate() {
        let p = &train_paras_y[pi];
        let start = ci.saturating_sub(2);
        let clean_hist: Vec<Vec<Vec64>> = p[start..=ci].to_vec();
        let clean_mask = vec![true; clean_hist.len()];
        let pos_next = &p[ci + 1];
        let skip_next = if ci + 2 < p.len() { Some(p[ci + 2].as_slice()) } else { None };

        let mut negs: Vec<&[Vec64]> = Vec::with_capacity(6);
        for _ in 0..6 {
            let mut opi = rng_tr.usize_below(num_tp);
            if opi == pi && num_tp > 1 {
                opi = (opi + 1) % num_tp;
            }
            let op = &train_paras_y[opi];
            let oci = rng_tr.usize_below(op.len());
            negs.push(op[oci].as_slice());
        }
        let cur_lr = 0.018 / (1.0 + (step as f64) / 22_000.0);

        let (_, ga) = model_base.window_loss_and_grad_gated(
            &clean_hist,
            &clean_mask,
            pos_next,
            skip_next,
            &negs,
            false,
        );
        model_base.apply_grad_gated(&ga, cur_lr, 6e-4, false);

        let warmup_done = step >= 6_000;
        if !warmup_done {
            let (_, gb) = model_relgate.window_loss_and_grad_gated(
                &clean_hist,
                &clean_mask,
                pos_next,
                skip_next,
                &negs,
                false,
            );
            model_relgate.apply_grad_gated(&gb, cur_lr, 6e-4, false);
        } else if step % 2 == 0 && clean_hist.len() >= 2 {
            let n_detours = 2usize;
            let mut bomb_seq = Vec::with_capacity(clean_hist.len() + n_detours);
            let mut bomb_mask = Vec::with_capacity(clean_hist.len() + n_detours);
            for idx in 0..clean_hist.len() - 1 {
                bomb_seq.push(clean_hist[idx].clone());
                bomb_mask.push(true);
            }
            for _ in 0..n_detours {
                let mut opi = rng_tr.usize_below(num_tp);
                if opi == pi && num_tp > 1 {
                    opi = (opi + 1) % num_tp;
                }
                let op = &train_paras_y[opi];
                let oci = rng_tr.usize_below(op.len());
                bomb_seq.push(op[oci].clone());
                bomb_mask.push(false);
            }
            bomb_seq.push(clean_hist.last().unwrap().clone());
            bomb_mask.push(true);
            let (_, gb) = model_relgate.window_loss_and_grad_gated(
                &bomb_seq,
                &bomb_mask,
                pos_next,
                skip_next,
                &negs,
                true,
            );
            model_relgate.apply_grad_gated(&gb, cur_lr, 6e-4, true);
        } else {
            let (_, gb) = model_relgate.window_loss_and_grad_gated(
                &clean_hist,
                &clean_mask,
                pos_next,
                skip_next,
                &negs,
                true,
            );
            model_relgate.apply_grad_gated(&gb, cur_lr, 6e-4, true);
        }
    }
    let s1b_s = t_s1b.elapsed().as_secs_f64();
    assert!(conv.verify_frozen_0bit());

    // Check event isotropy on unseen pool
    let mut rng_iso = Rng64::new(7401);
    let mut iso_sum = 0.0;
    for _ in 0..300 {
        let p1 = rng_iso.usize_below(eval_paras_y.len());
        let p2 = (p1 + 1 + rng_iso.usize_below(eval_paras_y.len() - 1)) % eval_paras_y.len();
        let e1 = model_relgate.compressor.compress_clause(&eval_paras_y[p1][0]).e_vec;
        let e2 = model_relgate.compressor.compress_clause(&eval_paras_y[p2][0]).e_vec;
        iso_sum += cos64(&e1, &e2);
    }
    println!(
        "  [Stage 1b 双模型单遍流式对比完成] 耗时 {:.2}s ({}步) | 随机事件对余弦={:+.3}",
        s1b_s,
        max_steps,
        iso_sum / 300.0
    );
    println!(
        "  [自学门控最终参数 (全由BPTT学出, 零手填!)] g_w=[flow:{:.2}, step:{:.2}, field:{:.2}] | tau={:.3} | gamma={:.3}",
        model_relgate.g_w[0],
        model_relgate.g_w[1],
        model_relgate.g_w[2],
        model_relgate.g_tau,
        model_relgate.g_gamma
    );

    // ========================================================================
    // 4. STRICT UNSEEN EVALUATION ON 100% CLEAN `CMRC2018 + C3` TEST ARTICLES!
    // ========================================================================
    let mut rng_ev = Rng64::new(88888);
    let num_ep = eval_paras.len();

    let mut tot_trans = 0usize;
    let mut lex_ok = 0usize;
    let mut base_y_ok = 0usize;
    let mut rel_y_ok = 0usize;
    let mut rel_dual_ok = 0usize;
    let mut order_ok = 0usize;

    let mut zero_tot = 0usize;
    let mut lex_zero_ok = 0usize;
    let mut rel_y_zero_ok = 0usize;

    // Detour bombardment metrics (`[C_{t-2}, C_{t-1}, NOISE_1, NOISE_2, C_t] -> predict C_{t+1}`)
    let mut det_cases = 0usize;
    let mut base_clean_ok = 0usize;
    let mut base_bomb_ungated_ok = 0usize;
    let mut base_bomb_old_ygate_ok = 0usize;
    let mut base_bomb_old_dualgate_ok = 0usize;

    let mut rel_clean_ok = 0usize;
    let mut rel_bomb_ungated_ok = 0usize;
    let mut rel_bomb_learned_gate_ok = 0usize;

    // Specifically track ZERO-OVERLAP true clauses vs SHARED-WORD true clauses vs DETOURS!
    let mut g_true_shared_sum = 0.0;
    let mut g_true_shared_cnt = 0usize;
    let mut g_true_zero_sum = 0.0;
    let mut g_true_zero_cnt = 0usize;
    let mut g_noise_sum = 0.0;
    let mut g_noise_cnt = 0usize;
    let mut g_noise_exact_zero_cnt = 0usize;

    let mut auroc_all_sum = 0.0;
    let mut auroc_all_tot = 0usize;
    let mut auroc_zero_only_sum = 0.0;
    let mut auroc_zero_only_tot = 0usize;

    // Old heuristic pure-y gate AUROC on same exact bombarded sequences
    let mut old_y_auroc_sum = 0.0;
    let mut old_y_auroc_tot = 0usize;

    // Adversarial lexical-bait detour test (detour SHARES a content word with context, yet is from another article!)
    let mut bait_true_zero_g_sum = 0.0;
    let mut bait_detour_g_sum = 0.0;
    let mut bait_cnt = 0usize;

    let mut zero_pass_samples: Vec<(f64, String, String, f64, String)> = Vec::new();
    let mut miss_samples: Vec<(f64, String, String)> = Vec::new();

    for (pi, ep) in eval_paras.iter().enumerate() {
        let py = &eval_paras_y[pi];
        for ci in 0..ep.len().saturating_sub(1) {
            tot_trans += 1;
            let start = ci.saturating_sub(2);
            let hist_w = &ep[start..=ci];
            let hist_y = &py[start..=ci];
            let true_w = &ep[ci + 1];
            let true_y = &py[ci + 1];

            let mut dists = Vec::with_capacity(3);
            while dists.len() < 3 {
                let opi = rng_ev.usize_below(num_ep);
                if opi == pi { continue; }
                let oci = rng_ev.usize_below(eval_paras[opi].len());
                dists.push((opi, oci));
            }

            let l_t = lexical_overlap_score(hist_w, true_w);
            let l_win = dists.iter().all(|&(opi, oci)| l_t > lexical_overlap_score(hist_w, &eval_paras[opi][oci]));
            if l_win { lex_ok += 1; }

            let b_t = model_base.score_continuation_relational(hist_y, true_y, false);
            if dists.iter().all(|&(opi, oci)| b_t > model_base.score_continuation_relational(hist_y, &eval_paras_y[opi][oci], false)) {
                base_y_ok += 1;
            }

            let r_t = model_relgate.score_continuation_relational(hist_y, true_y, true);
            let r_win = dists.iter().all(|&(opi, oci)| r_t > model_relgate.score_continuation_relational(hist_y, &eval_paras_y[opi][oci], true));
            if r_win { rel_y_ok += 1; }

            let d_t = 0.60 * r_t + 0.70 * hippo.entity_continuity_score(hist_w, true_w);
            if dists.iter().all(|&(opi, oci)| {
                let s = 0.60 * model_relgate.score_continuation_relational(hist_y, &eval_paras_y[opi][oci], true)
                    + 0.70 * hippo.entity_continuity_score(hist_w, &eval_paras[opi][oci]);
                d_t > s
            }) {
                rel_dual_ok += 1;
            }

            if model_relgate.score_1step_arrow(&py[ci], true_y) > model_relgate.score_1step_arrow(true_y, &py[ci]) {
                order_ok += 1;
            }

            let hist_flat: Vec<String> = hist_w.iter().flat_map(|c| c.iter().cloned()).collect();
            if !share_content_word(&hist_flat, true_w) {
                zero_tot += 1;
                if l_win { lex_zero_ok += 1; }
                if r_win { rel_y_zero_ok += 1; }
            }

            // Detour bombardment when ci >= 2
            if ci >= 2 {
                det_cases += 1;
                let clean_y = vec![py[ci - 2].clone(), py[ci - 1].clone(), py[ci].clone()];

                let pick_other = |r: &mut Rng64| -> (usize, usize) {
                    loop {
                        let opi = r.usize_below(num_ep);
                        if opi != pi {
                            let oci = r.usize_below(eval_paras[opi].len());
                            return (opi, oci);
                        }
                    }
                };
                let (n1p, n1c) = pick_other(&mut rng_ev);
                let (n2p, n2c) = pick_other(&mut rng_ev);
                let bomb_raw = vec![
                    ep[ci - 2].clone(),
                    ep[ci - 1].clone(),
                    eval_paras[n1p][n1c].clone(),
                    eval_paras[n2p][n2c].clone(),
                    ep[ci].clone(),
                ];
                let bomb_y = vec![
                    py[ci - 2].clone(),
                    py[ci - 1].clone(),
                    eval_paras_y[n1p][n1c].clone(),
                    eval_paras_y[n2p][n2c].clone(),
                    py[ci].clone(),
                ];

                // Inspect pure-relational learned gate values on `bomb_y` (ZERO x_cont!)
                let (_, _, _, gcaches) = model_relgate.roll_pure_relational_gate(&bomb_y, true);
                let g_t1 = gcaches[1].g; // true C_{t-1}
                let g_n1 = gcaches[2].g; // NOISE_1
                let g_n2 = gcaches[3].g; // NOISE_2
                let g_t2 = gcaches[4].g; // true C_t (AFTER surviving 2 detours!)

                let prev01_flat: Vec<String> = ep[ci - 2].iter().chain(ep[ci - 1].iter()).cloned().collect();
                let t1_shared = share_content_word(&ep[ci - 2], &ep[ci - 1]);
                let t2_shared = share_content_word(&prev01_flat, &ep[ci]);
                let n1_shared = share_content_word(&prev01_flat, &eval_paras[n1p][n1c]);
                let n2_shared = share_content_word(&prev01_flat, &eval_paras[n2p][n2c]);

                for &(gt, shared) in &[(g_t1, t1_shared), (g_t2, t2_shared)] {
                    if shared {
                        g_true_shared_sum += gt;
                        g_true_shared_cnt += 1;
                    } else {
                        g_true_zero_sum += gt;
                        g_true_zero_cnt += 1;
                    }
                }
                for &gn in &[g_n1, g_n2] {
                    g_noise_sum += gn;
                    g_noise_cnt += 1;
                    if gn <= 1e-9 {
                        g_noise_exact_zero_cnt += 1;
                    }
                }
                for &gn in &[g_n1, g_n2] {
                    for &(gt, shared) in &[(g_t1, t1_shared), (g_t2, t2_shared)] {
                        auroc_all_tot += 1;
                        let score = if gt > gn { 1.0 } else if (gt - gn).abs() <= 1e-12 { 0.5 } else { 0.0 };
                        auroc_all_sum += score;
                        if !shared {
                            auroc_zero_only_tot += 1;
                            auroc_zero_only_sum += score;
                        }
                    }
                }
                // Track cases where a noise detour ACTUALLY shared a content word while true C_t shared ZERO!
                if !t2_shared && (n1_shared || n2_shared) {
                    let gn_bait = if n1_shared { g_n1 } else { g_n2 };
                    bait_true_zero_g_sum += g_t2;
                    bait_detour_g_sum += gn_bait;
                    bait_cnt += 1;
                }
                if !t2_shared && g_t2 > 0.75 && g_n1 < 0.05 && zero_pass_samples.len() < 40 {
                    zero_pass_samples.push((
                        g_t2 - g_n1,
                        ep[ci - 1].join(""),
                        ep[ci].join(""),
                        g_t2,
                        eval_paras[n1p][n1c].join(""),
                    ));
                }
                if !t2_shared && g_t2 < 0.15 && miss_samples.len() < 40 {
                    miss_samples.push((g_t2, ep[ci - 1].join(""), ep[ci].join("")));
                }

                // Compare Base model (clean vs bombed ungated vs old y-gate vs old dual-gate)
                let sb_c = model_base.score_continuation_relational(&clean_y, true_y, false);
                if dists.iter().all(|&(opi, oci)| sb_c > model_base.score_continuation_relational(&clean_y, &eval_paras_y[opi][oci], false)) {
                    base_clean_ok += 1;
                }
                let sb_ub = model_base.score_continuation_relational(&bomb_y, true_y, false);
                if dists.iter().all(|&(opi, oci)| sb_ub > model_base.score_continuation_relational(&bomb_y, &eval_paras_y[opi][oci], false)) {
                    base_bomb_ungated_ok += 1;
                }
                let (sb_oy, old_yg) = score_with_old_heuristic_gate(&model_base, &hippo, &bomb_raw, &bomb_y, true_y, false);
                for &gn in &[old_yg[2], old_yg[3]] {
                    for &gt in &[old_yg[1], old_yg[4]] {
                        old_y_auroc_tot += 1;
                        if gt > gn { old_y_auroc_sum += 1.0; } else if (gt - gn).abs() <= 1e-12 { old_y_auroc_sum += 0.5; }
                    }
                }
                if dists.iter().all(|&(opi, oci)| sb_oy > score_with_old_heuristic_gate(&model_base, &hippo, &bomb_raw, &bomb_y, &eval_paras_y[opi][oci], false).0) {
                    base_bomb_old_ygate_ok += 1;
                }
                let (sb_od, _) = score_with_old_heuristic_gate(&model_base, &hippo, &bomb_raw, &bomb_y, true_y, true);
                if dists.iter().all(|&(opi, oci)| sb_od > score_with_old_heuristic_gate(&model_base, &hippo, &bomb_raw, &bomb_y, &eval_paras_y[opi][oci], true).0) {
                    base_bomb_old_dualgate_ok += 1;
                }

                // Compare NEW Pure-Relational Learned Gate model (clean vs bombed ungated vs bombed GATED!)
                let sr_c = model_relgate.score_continuation_relational(&clean_y, true_y, true);
                if dists.iter().all(|&(opi, oci)| sr_c > model_relgate.score_continuation_relational(&clean_y, &eval_paras_y[opi][oci], true)) {
                    rel_clean_ok += 1;
                }
                let sr_ub = model_relgate.score_continuation_relational(&bomb_y, true_y, false);
                if dists.iter().all(|&(opi, oci)| sr_ub > model_relgate.score_continuation_relational(&bomb_y, &eval_paras_y[opi][oci], false)) {
                    rel_bomb_ungated_ok += 1;
                }
                let sr_gb = model_relgate.score_continuation_relational(&bomb_y, true_y, true);
                if dists.iter().all(|&(opi, oci)| sr_gb > model_relgate.score_continuation_relational(&bomb_y, &eval_paras_y[opi][oci], true)) {
                    rel_bomb_learned_gate_ok += 1;
                }
            }
        }
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  --- [1. 100%干净未见中文测试集 4选1续句 ({}处续接 / {}处零重合词, 随机=25%)] ---", tot_trans, zero_tot);
    println!("    纯词面重叠 BoW                  : 全量={:.1}% | 零共享实词={:.1}%", pct(lex_ok, tot_trans), pct(lex_zero_ok, zero_tot));
    println!("    基线模型 纯y (无闲笔训练)       : 全量={:.1}%", pct(base_y_ok, tot_trans));
    println!("    NEW自学门控模型 纯y (零x拐杖!)  : 全量={:.1}% | 零共享实词={:.1}%", pct(rel_y_ok, tot_trans), pct(rel_y_zero_ok, zero_tot));
    println!("    NEW自学门控模型 双轨(x+y)       : 全量={:.1}% | 同段时序方向={:.1}%", pct(rel_dual_ok, tot_trans), pct(order_ok, tot_trans));

    let mean_t_shared = g_true_shared_sum / (g_true_shared_cnt.max(1) as f64);
    let mean_t_zero = g_true_zero_sum / (g_true_zero_cnt.max(1) as f64);
    let mean_noise = g_noise_sum / (g_noise_cnt.max(1) as f64);
    let auroc_all = 100.0 * auroc_all_sum / (auroc_all_tot.max(1) as f64);
    let auroc_zero = 100.0 * auroc_zero_only_sum / (auroc_zero_only_tot.max(1) as f64);
    let old_y_auroc = 100.0 * old_y_auroc_sum / (old_y_auroc_tot.max(1) as f64);

    println!("\n  --- [2. 核心酸测: 去掉x_cont原词重复拐杖, 纯关系门控能否独立辨别真续接 vs 2条闲笔? ({}段)] ---", det_cases);
    println!("    纯关系门控开度均值 (0=单位阵跳过, 1=满格放行):");
    println!("      有共享词的真续接 ({}条)       : g = {:.3}", g_true_shared_cnt, mean_t_shared);
    println!("      ★零共享实词真续接 ({}条)      : g = {:.3}  <-- 一个实词不重复, 全靠关系映射放行!", g_true_zero_cnt, mean_t_zero);
    println!("      插入的无关闲笔 ({}条)         : g = {:.3} (其中精确归零I_8跳过占比={:.1}%)", g_noise_cnt, mean_noise, pct(g_noise_exact_zero_cnt, g_noise_cnt));
    println!("    闲笔辨别 AUROC: 旧手写纯y门={:.1}% -> NEW自学纯关系门: 全量={:.1}% | ★仅零重合真句vs闲笔={:.1}%", old_y_auroc, auroc_all, auroc_zero);
    if bait_cnt > 0 {
        println!(
            "    ★反字面诱饵子集 ({}例: 闲笔反倒蹭了原词, 真句却零重合): 真句g={:.3} vs 蹭词闲笔g={:.3}",
            bait_cnt,
            bait_true_zero_g_sum / (bait_cnt as f64),
            bait_detour_g_sum / (bait_cnt as f64)
        );
    }

    println!("\n  --- [3. 插播2条无关闲笔后 4选1续句实战 (能否真正反超硬吞基线?!)] ---");
    println!(
        "    [旧模型+手写门] 干净={:.1}% | 硬吞2闲笔={:.1}% | 旧手写纯y门={:.1}% | 旧0.55y+0.85x门={:.1}%",
        pct(base_clean_ok, det_cases),
        pct(base_bomb_ungated_ok, det_cases),
        pct(base_bomb_old_ygate_ok, det_cases),
        pct(base_bomb_old_dualgate_ok, det_cases)
    );
    println!(
        "    [NEW纯关系自学门] 干净={:.1}% | 硬吞2闲笔(关门)={:.1}% | ★开纯关系自学门(零x)={:.1}% (较硬吞{:+.1}%!)",
        pct(rel_clean_ok, det_cases),
        pct(rel_bomb_ungated_ok, det_cases),
        pct(rel_bomb_learned_gate_ok, det_cases),
        pct(rel_bomb_learned_gate_ok, det_cases) - pct(rel_bomb_ungated_ok, det_cases)
    );

    zero_pass_samples.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("\n  --- [实拍: 零共享实词靠纯关系放行(高g) + 同时精确拦截闲笔(g≈0) 真实样本] ---");
    for (_, prev, cur, g_val, noise) in zero_pass_samples.iter().take(4) {
        println!("    [放行 g={:.2}] 前:`{}` -> 零重合真续:`{}` | 同期拦截闲笔(g<0.05):`{}`", g_val, prev, cur, noise);
    }
    println!("  --- [诚实失误样本: 纯关系门控误杀的零重合真句 (前3条, 绝不藏拙!)] ---");
    for (g_val, prev, cur) in miss_samples.iter().take(3) {
        println!("    [误杀 g={:.2}] 前:`{}` -> 真续:`{}`", g_val, prev, cur);
    }

    println!("\n  [总耗时: {:.2}s 纯CPU]", t_total.elapsed().as_secs_f64());

    assert!(auroc_zero > 65.0, "Pure relational gate must cleanly separate zero-overlap true clauses from detours: {:.1}%", auroc_zero);
    assert!(mean_t_zero > mean_noise * 1.60, "Zero-overlap true clauses must open substantially higher than detours: {:.3} vs {:.3}", mean_t_zero, mean_noise);
    assert!(
        rel_bomb_learned_gate_ok > rel_bomb_ungated_ok,
        "Learned pure-relational gate MUST genuinely beat ungated swallowing under 2-detour bombardment: {:.1}% vs {:.1}%",
        pct(rel_bomb_learned_gate_ok, det_cases),
        pct(rel_bomb_ungated_ok, det_cases)
    );
}
