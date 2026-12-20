//! HermitCrab V2 Structural Acceptance Test Suite (`V2-ACC-1` .. `V2-ACC-11`).
//!
//! Runs exclusively against the modular `hermitcrab_rs::v2` library crate (pure CPU,
//! zero formal training, zero modification of legacy `src/` files or formal weights!).
//!
//! Verifies every core invariant required to freeze the V2 Structural Baseline:
//!   - `V2-ACC-1`: Exact finite-difference gradient checks (`max_err < 1e-7`, `|g| > 1e-3`) across
//!       all 4 differentiable V2 engines (`WholeSentenceConverter`, `InnerAlgebra8`,
//!       `TwoLayerCausalEngine`, `DualTrackNarrativeTracker`).
//!   - `V2-ACC-2`: Hippocampus open vocab, exact `1× == 10,000×` dedup (`diff == 0`),
//!       timeline slicing, contrast-pair discovery, and natural-language verbalization.
//!   - `V2-ACC-3`: `OuterBlockPool` real off-diagonal crowding auto-freeze + `0-bit` checksum lock
//!       + `100%` total retention + sparse `ReLU²` QK block routing (noise wakes `0` blocks!).
//!   - `V2-ACC-4`: `InnerAlgebra8` zero-permanent-star Dynamic Context Stars (`0.00000` cross-domain
//!       & noise leakage, 6-hop rescue), Unified 3-Family Pure Algebraic Reverse (`己` / von Neumann /
//!       symmetric local unit), and Gödel `min` Spotlight with `∅` contradiction abstention.
//!   - `V2-ACC-5`: End-to-End Whole-Sentence `x -> y` + OOV 1-shot `做了` + Unlabeled Cross-Clause
//!       Antonym Split + `0-bit` Frozen Stage 1 -> Ancient-Only Causal Training -> Zero-Retrain
//!       Modern Company Transfer + Dual-Track (`x + y`) Detour Gating + Compute Savings audit!
//!   - `V2-ACC-6`: Decoupled Semantic Bridge (`M_sem·(I+P[rb])`) 3-step BPTT gradient + Anchor-Preserving
//!       Segmentation + `SaturationShellPool` automatic rollback/freeze + `ΔProgress` shell routing.
//!   - `V2-ACC-7`: Multi-Level Hierarchical Folding (`L1..L4 -> H1 -> H2`: `4->2->1` staircase) +
//!       Open-Loop Drift Pruning + Half/Full Trap Safety + Emergent 4-Hop Displacement.
//!   - `V2-ACC-8`: Differentiable `8×8` Subspace Projector Logic Room (`ProjectorLogicRoom`): exact
//!       Cayley-Gram gradient, spontaneous rank pyramid, zero-shot contrapositive (`I-Π`), fallacy rejection,
//!       contradiction `∅`, De Morgan duality, pure matrix-subtraction counterexamples, and `0-bit` integrity.
//!   - `V2-ACC-9`: Zero-Dilution Unit-Sphere `SparsePolarityGate`: exact analytical gradient through
//!       `smooth_unit64_bwd`, zero-dilution invariance under 20 random unseen neutral tokens, and `0-bit` freeze.
//!   - `V2-ACC-10`: Ephemeral Dynamic `(8K)×(8K)` (`128×128`) Block-Orthogonal Scratchpad + `beam=3`
//!       Fast/Slow Solver (`DualSpeedAlgebraicSolver`): `0.000000` cross-slot leakage, `I_8-Π` pruning,
//!       optimal-path `256×` distillation -> `0`-float release, `beam=3` surviving 2 simultaneous local decoys
//!       with `0` scratchpad allocs, half-trap escalation, and contradiction `∅` abstention.
//!   - `V2-ACC-11`: Bit-Exact `HCV2` Binary Persistence (`V2FormalCheckpoint::save_to_file` ->
//!       `load_from_file`): bit-for-bit IEEE-754 `0-bit` checksum identity across every frozen organ!

use hermitcrab_rs::v2::converter::NUM_DIRS;
use hermitcrab_rs::v2::math64::{cos64, mat8_cos, norm8, normalize64, Rng64, Vec64, D};
use hermitcrab_rs::v2::{
    intersect_proj, negate_proj, union_proj, ClausePolarityFeatures, DecoupledBridgeQK64,
    DualTrackNarrativeTracker, HermitCrabV2, HierarchicalFoldingEngine, Hippocampus, InnerAlgebra8,
    InverseFamily, MultiRoomProblem, OuterBlockPool, ProjectorLogicRoom, SaturationShellPool,
    ScratchEdge, SparsePolarityGate, Spotlight64, TwoLayerCausalEngine, V2FormalCheckpoint,
    WholeSentenceConverter, BRIDGE_REL_BUCKETS, HCV2_FORMAT_VERSION,
};
use std::time::Instant;

// ============================================================================
// V2-ACC-1: Exact Analytic Finite-Difference Gradient Checks Across All 4 Engines
// ============================================================================
#[test]
fn v2_acc1_all_exact_gradient_checks() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-1] 全模块解析梯度数值验收 (转换器 + 内层8x8 + 双层因果 + 双轨叙事)");
    println!("===========================================================================");
    let eps = 1e-6;

    // 1. WholeSentenceConverter
    let mut conv = WholeSentenceConverter::new(1101);
    let sent = conv.encode_clause_mut(&["刘邦", "封", "韩信", "为", "齐王"]);
    let extra = conv.encode_clause_mut(&["项羽", "攻打", "咸阳"]);
    let negs: Vec<Vec<Vec<usize>>> = (0..sent.len())
        .map(|_| (0..NUM_DIRS).map(|_| vec![extra[0], extra[1]]).collect())
        .collect();
    let (_, gwd, gy) = conv.whole_sentence_loss_and_grad(&sent, &negs, -0.20, 0.65);
    let mut err_conv = 0.0f64;
    let mut mag_conv = 0.0f64;
    for d in 0..NUM_DIRS {
        for &(i, j) in &[(0, 3), (21, 47), (60, 12)] {
            conv.w_dir[d][i][j] += eps;
            let lp = conv.whole_sentence_loss_and_grad(&sent, &negs, -0.20, 0.65).0;
            conv.w_dir[d][i][j] -= 2.0 * eps;
            let lm = conv.whole_sentence_loss_and_grad(&sent, &negs, -0.20, 0.65).0;
            conv.w_dir[d][i][j] += eps;
            let num = (lp - lm) / (2.0 * eps);
            mag_conv = mag_conv.max(num.abs());
            err_conv = err_conv.max((num - gwd[d][i][j]).abs());
        }
    }
    for &wid in &[sent[0], sent[2], extra[0]] {
        for &j in &[4, 33, 59] {
            conv.y_embs[wid][j] += eps;
            let lp = conv.whole_sentence_loss_and_grad(&sent, &negs, -0.20, 0.65).0;
            conv.y_embs[wid][j] -= 2.0 * eps;
            let lm = conv.whole_sentence_loss_and_grad(&sent, &negs, -0.20, 0.65).0;
            conv.y_embs[wid][j] += eps;
            let num = (lp - lm) / (2.0 * eps);
            let ana = gy.get(&wid).map(|v| v[j]).unwrap_or(0.0);
            mag_conv = mag_conv.max(num.abs());
            err_conv = err_conv.max((num - ana).abs());
        }
    }

    // 2. InnerAlgebra8 (2-hop 8x8 composition + orthogonality repulsion)
    let mut alg = InnerAlgebra8::new(&["己", "父", "兄", "伯父", "子"], "己", 1102);
    let (_, g_alg) = alg.composition_rule_loss_and_grad(1, 2, 3, 0.05, 0.40);
    let mut err_alg = 0.0f64;
    let mut mag_alg = 0.0f64;
    for &oid in &[1usize, 2, 3, 4] {
        for &(r, c) in &[(0, 1), (3, 5), (7, 2)] {
            alg.ops[oid][r][c] += eps;
            let lp = alg.composition_rule_loss_and_grad(1, 2, 3, 0.05, 0.40).0;
            alg.ops[oid][r][c] -= 2.0 * eps;
            let lm = alg.composition_rule_loss_and_grad(1, 2, 3, 0.05, 0.40).0;
            alg.ops[oid][r][c] += eps;
            let num = (lp - lm) / (2.0 * eps);
            let ana = g_alg.get(&oid).map(|m| m[r][c]).unwrap_or(0.0);
            mag_alg = mag_alg.max(num.abs());
            err_alg = err_alg.max((num - ana).abs());
        }
    }

    // 3. TwoLayerCausalEngine (3-step 8x8 BPTT + MultiCauseJudge64 + EventCompressor64)
    let mut causal = TwoLayerCausalEngine::new(&["A", "B", "C", "D"], 1103);
    let mut rng = Rng64::new(4242);
    let story = vec![
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
        vec![rng.unit_vec64(), rng.unit_vec64()],
    ];
    let (_, gc) = causal.story_loss_and_grad(&story, 1);
    let mut err_causal = 0.0f64;
    let mut mag_causal = 0.0f64;
    for &(i, j) in &[(1, 7), (19, 38), (52, 4)] {
        causal.compressor.c_self[i][j] += eps;
        let lp = causal.story_loss_and_grad(&story, 1).0;
        causal.compressor.c_self[i][j] -= 2.0 * eps;
        let lm = causal.story_loss_and_grad(&story, 1).0;
        causal.compressor.c_self[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_causal = mag_causal.max(num.abs());
        err_causal = err_causal.max((num - gc.comp.c_self[i][j]).abs());

        causal.judge.j_state[i][j] += eps;
        let lp = causal.story_loss_and_grad(&story, 1).0;
        causal.judge.j_state[i][j] -= 2.0 * eps;
        let lm = causal.story_loss_and_grad(&story, 1).0;
        causal.judge.j_state[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_causal = mag_causal.max(num.abs());
        err_causal = err_causal.max((num - gc.judge.j_state[i][j]).abs());

        causal.judge.j_out[i][j] += eps;
        let lp = causal.story_loss_and_grad(&story, 1).0;
        causal.judge.j_out[i][j] -= 2.0 * eps;
        let lm = causal.story_loss_and_grad(&story, 1).0;
        causal.judge.j_out[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_causal = mag_causal.max(num.abs());
        err_causal = err_causal.max((num - gc.judge.j_out[i][j]).abs());
    }
    for &i in &[0, 17, 44] {
        causal.init_state[i] += eps;
        let lp = causal.story_loss_and_grad(&story, 1).0;
        causal.init_state[i] -= 2.0 * eps;
        let lm = causal.story_loss_and_grad(&story, 1).0;
        causal.init_state[i] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_causal = mag_causal.max(num.abs());
        err_causal = err_causal.max((num - gc.init_state[i]).abs());
    }

    // 4. DualTrackNarrativeTracker (5-step detour-injected GL(8) BPTT + W_gate/g_w/tau/gamma + L_iso + forward arrow)
    let mut narr = DualTrackNarrativeTracker::new(1104);
    narr.g_tau = -0.30; // keep z active across both true and detour steps for full finite-diff coverage
    let gated_seq = vec![
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()], // synthetic detour 1
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()], // synthetic detour 2
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()], // return true clause
    ];
    let gmask = [true, true, false, false, true];
    let pos = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let skip = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let neg1 = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let negs = vec![neg1.as_slice()];
    let (_, gn) = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true);
    let mut err_narr = 0.0f64;
    let mut mag_narr = 0.0f64;
    for &(i, j) in &[(2, 9), (24, 51), (57, 13)] {
        narr.compressor.c_out[i][j] += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.compressor.c_out[i][j] -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.compressor.c_out[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.comp.c_out[i][j]).abs());

        narr.w_fwd[i][j] += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.w_fwd[i][j] -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.w_fwd[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.w_fwd[i][j]).abs());

        narr.w_step[i][j] += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.w_step[i][j] -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.w_step[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.w_step[i][j]).abs());

        narr.w_gate[i][j] += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.w_gate[i][j] -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.w_gate[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.w_gate[i][j]).abs());
    }
    for k in 0..3 {
        narr.g_w[k] += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.g_w[k] -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.g_w[k] += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.g_w[k]).abs());
    }
    {
        narr.g_tau += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.g_tau -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.g_tau += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.g_tau).abs());
    }
    {
        narr.g_gamma += eps;
        let lp = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.g_gamma -= 2.0 * eps;
        let lm = narr.window_loss_and_grad_gated(&gated_seq, &gmask, &pos, Some(&skip), &negs, true).0;
        narr.g_gamma += eps;
        let num = (lp - lm) / (2.0 * eps);
        mag_narr = mag_narr.max(num.abs());
        err_narr = err_narr.max((num - gn.g_gamma).abs());
    }

    println!("  WholeSentenceConverter   max_err={:.3e} (|g|={:.3e})", err_conv, mag_conv);
    println!("  InnerAlgebra8 (8x8)      max_err={:.3e} (|g|={:.3e})", err_alg, mag_alg);
    println!("  TwoLayerCausalEngine     max_err={:.3e} (|g|={:.3e})", err_causal, mag_causal);
    println!("  DualTrackNarrativeTracker max_err={:.3e} (|g|={:.3e})", err_narr, mag_narr);

    assert!(mag_conv > 1e-3 && err_conv < 1e-7);
    assert!(mag_alg > 1e-3 && err_alg < 1e-7);
    assert!(mag_causal > 1e-3 && err_causal < 1e-7);
    assert!(mag_narr > 1e-3 && err_narr < 1e-7);
}

// ============================================================================
// V2-ACC-2: Hippocampus Open Vocab, 1× == 10,000× Dedup, Timeline Slice & Verbalizer
// ============================================================================
#[test]
fn v2_acc2_hippocampus_dedup_timeline_and_verbalizer() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-2] 海马体底盘验收: 开放切词 / 1x==10000x去重 / 时间切片 / 造句解耦");
    println!("===========================================================================");

    let mut hippo = Hippocampus::new();
    for w in &["刘邦", "韩信", "张耳", "齐王", "赵王", "封", "为", "率军", "破赵"] {
        hippo.intern_word(w);
    }

    // 1. Greedy open-vocab segmentation on raw unspaced Chinese (zero <UNK>!)
    let clauses = Hippocampus::split_natural_clauses("刘邦封韩信为齐王，韩信率军破赵。");
    assert_eq!(clauses.len(), 2);
    let seg0 = hippo.segment_clause(&clauses[0], true);
    assert_eq!(seg0, vec!["刘邦", "封", "韩信", "为", "齐王"]);

    // 2. Exact `1× == 10,000×` deduplication invariance
    let mut new_count = 0usize;
    let mut last_dup = 0usize;
    for _ in 0..10_000 {
        let out = hippo.ingest_words(0, &seg0);
        if out.is_new_for_reasoning {
            new_count += 1;
        }
        last_dup = out.duplicate_count;
    }
    assert_eq!(new_count, 1, "10,000 duplicate clauses must only trigger 1 reasoning update!");
    assert_eq!(last_dup, 10_000);

    // Add contrast sentence so Hippocampus automatically surfaces contrast pair
    let seg_contrast = hippo.segment_clause("刘邦封张耳为赵王", true);
    let out2 = hippo.ingest_words(1, &seg_contrast);
    assert!(out2.is_new_for_reasoning);
    let pairs = hippo.find_contrast_pairs(8);
    assert!(!pairs.is_empty(), "Hippocampus must surface anchor-sharing contrast pairs!");

    // 3. Timeline slicing (`t=1 委任盟友 -> t=2 荥阳倒戈`)
    hippo.record_timeline_fact(1, "吕禄", "灌婴", "APPOINT", "吕禄任命灌婴为大将");
    hippo.record_timeline_fact(2, "灌婴", "吕禄", "BETRAY", "灌婴驻守荥阳倒戈联合周勃");
    let slice_t1 = hippo.timeline_slice_until("灌婴", "吕禄", 1);
    let slice_t2 = hippo.timeline_slice_until("灌婴", "吕禄", 2);
    assert_eq!(slice_t1.len(), 1);
    assert_eq!(slice_t1[0].event_tag, "APPOINT");
    assert_eq!(slice_t2.len(), 2);
    assert_eq!(slice_t2[1].event_tag, "BETRAY");

    // 4. Natural-language verbalization (reasoning core never generates text!)
    let nl = hippo.verbalize_causal_verdict(
        &["刘邦", "韩信"],
        "猜忌削权",
        0.98,
        &["封为齐王", "握重兵", "天下已定"],
    );
    let abst = hippo.verbalize_spotlight(&[]);
    println!("  10,000x 重复拦截 => 仅放行 {} 次进推理区 (去重计数={})", new_count, last_dup);
    println!("  自动递送对比句数 = {} | 时间切片 t=1({}) -> t=2({})", pairs.len(), slice_t1[0].event_tag, slice_t2[1].event_tag);
    println!("  海马体造句输出: {}", nl);
    println!("  矛盾拒答输出  : {}", abst);
    assert!(nl.contains("刘邦与韩信") && nl.contains("猜忌削权"));
    assert!(abst.contains("∅"));
}

// ============================================================================
// V2-ACC-3: OuterBlockPool Real Crowding Auto-Freeze + 0-bit Lock + QK Routing
// ============================================================================
#[test]
fn v2_acc3_real_crowding_auto_freeze_and_qk_routing() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-3] 外层64x64多块池验收: 真拥挤余弦触发0-bit自动冻块 + QK选块路由");
    println!("===========================================================================");

    let mut conv = WholeSentenceConverter::new(3301);
    // Build 4 clearly distinct domain corpora + unrelated noise
    let domains: Vec<(&str, Vec<Vec<&str>>)> = vec![
        (
            "D0_宗族亲属",
            vec![
                vec!["宗族", "父亲", "教导", "儿子", "礼仪"],
                vec!["家族", "母亲", "抚养", "幼子", "成长"],
                vec!["长兄", "照顾", "弟弟", "同住", "乡里"],
                vec!["伯父", "探望", "祖父", "商议", "宗祠"],
            ],
        ),
        (
            "D1_楚汉军政",
            vec![
                vec!["刘邦", "封赏", "韩信", "统帅", "三军"],
                vec!["项羽", "与", "彭越", "是", "劲敌"],
                vec!["萧何", "与", "张良", "是", "盟友"],
                vec!["韩信", "麾下", "攻克", "齐地", "城池"],
            ],
        ),
        (
            "D2_朝廷任免",
            vec![
                vec!["秦始皇", "任命", "李斯", "担任", "丞相"],
                vec!["汉武帝", "提拔", "卫青", "出任", "大将军"],
                vec!["楚怀王", "委任", "屈原", "执掌", "令尹"],
                vec!["景帝", "拜", "周亚夫", "接管", "太尉"],
            ],
        ),
        (
            "D3_局势条件",
            vec![
                vec!["外敌", "未灭", "边关", "战火", "危急"],
                vec!["天下", "已定", "四海", "风波", "平息"],
                vec!["加重", "赋税", "修筑", "宫殿", "怨声"],
                vec!["采纳", "进谏", "停止", "扩建", "安民"],
            ],
        ),
    ];
    let noise_raw: Vec<Vec<&str>> = vec![
        vec!["今天", "天上", "下雨", "路滑", "难走"],
        vec!["隔壁", "老王", "集市", "买马", "喂草"],
        vec!["春天", "花园", "桃花", "盛开", "蜜蜂"],
    ];

    let mut all_enc = Vec::new();
    for (_, sents) in &domains {
        for s in sents {
            all_enc.push(conv.encode_clause_mut(s));
        }
    }
    for s in &noise_raw {
        all_enc.push(conv.encode_clause_mut(s));
    }
    conv.train_corpus(&all_enc, 40, 0.02, 0.14, 5, 0.0, 0.70);
    conv.freeze();

    let mut rng_p = Rng64::new(3302);
    let protos = rng_p.orthogonal_prototypes(16);
    let noise_y: Vec<Vec<Vec64>> = noise_raw.iter().map(|s| conv.convert_clause_strs(s)).collect();

    // Use a real off-diagonal crowding redline (0.14) so streaming genuinely triggers
    // rollback + 0-bit freeze + parallel growth when domains start crowding!
    let mut pool = OuterBlockPool::new(0.14, 0.98, 0.45, 3303);
    let mut p_cursor = 0usize;
    let mut domain_samples_y: Vec<Vec<Vec<Vec64>>> = Vec::new();

    for (d_name, sents) in &domains {
        let mut samples = Vec::new();
        let mut raw_y = Vec::new();
        for s in sents {
            let cy = conv.convert_clause_strs(s);
            samples.push((cy.clone(), protos[p_cursor]));
            raw_y.push(cy);
            p_cursor += 1;
        }
        domain_samples_y.push(raw_y);
        let rep = pool.ingest_domain_streaming(d_name, &samples, &noise_y, 120, 0.035);
        println!(
            "  [流式灌入 {}] 触发分裂={} | 落块=Block_{} | 总块数={} | 旧保真={:.1}% | 新准确={:.1}% | 真跨域余弦={:.3}",
            rep.domain_name,
            rep.triggered_freeze_and_split,
            rep.active_block_index,
            rep.total_blocks,
            rep.old_retention * 100.0,
            rep.new_accuracy * 100.0,
            rep.measured_max_off_diag_cos
        );
    }

    let (frozen_ok, frozen_tot) = pool.verify_all_frozen_0bit();
    let (ret_ok, ret_tot) = pool.total_retention();

    // Test Outer QK Block Routing on domain queries + garbage noise!
    let mut route_hits = 0usize;
    let mut route_tot = 0usize;
    for (di, d_sents) in domain_samples_y.iter().enumerate() {
        let expected_block = pool
            .blocks
            .iter()
            .position(|b| b.hosted_domains.iter().any(|h| h == domains[di].0))
            .unwrap();
        for cy in d_sents {
            route_tot += 1;
            let woken = pool.route_clause(cy);
            if woken.first().map(|x| x.0) == Some(expected_block) {
                route_hits += 1;
            }
        }
    }
    let noise_woken: usize = noise_y.iter().map(|ny| pool.route_clause(ny).len()).sum();

    println!(
        "  [池终审] 共长出 {} 块64x64 | 0-bit冻结校验={}/{} | 总记忆保持={}/{} ({:.1}%) | QK路由={}/{} | 噪音误唤醒={}块",
        pool.blocks.len(),
        frozen_ok,
        frozen_tot,
        ret_ok,
        ret_tot,
        100.0 * (ret_ok as f64) / (ret_tot as f64),
        route_hits,
        route_tot,
        noise_woken
    );

    assert!(conv.verify_frozen_0bit());
    assert!(pool.blocks.len() >= 2, "Real crowding monitor should grow >= 2 parallel blocks!");
    assert_eq!(frozen_ok, frozen_tot);
    assert_eq!(ret_ok, ret_tot, "Zero forgetting required across all frozen & active blocks!");
    assert_eq!(route_hits, route_tot, "Outer QK router should wake the exact specialist block!");
    assert_eq!(noise_woken, 0, "Irrelevant noise must wake strictly 0 blocks!");
}

// ============================================================================
// V2-ACC-4: Inner 8x8 Dynamic Context Stars + 3-Family Algebraic Inverse + Spotlight
// ============================================================================
#[test]
fn v2_acc4_inner_8x8_dynamic_stars_3family_inverse_and_spotlight() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-4] 内层8x8验收: 动态恒星(零串扰) + 三类纯代数逆 + 探照灯矛盾拒答");
    println!("===========================================================================");

    let rels = [
        "己", "父", "子", "兄", "弟", "伯父", "祖父", // Kinship (1..=6)
        "封赏", "受封", "统帅", "麾下", "盟友", "劲敌", "友主", "敌主", // Han-Chu (7..=14)
    ];
    let mut alg = InnerAlgebra8::new(&rels, "己", 4401);
    let mut rules = Vec::new();
    {
        let id = |s: &str| alg.id_of(s).unwrap();
        // Self-return idempotent & neutral laws
        rules.push((id("己"), id("己"), id("己")));
        for &nm in &rels[1..] {
            rules.push((id("己"), id(nm), id(nm)));
            rules.push((id(nm), id("己"), id(nm)));
        }
        // Kinship laws:
        // Note exact semigroup consistency: `子 · 父 = 己` ("儿子的父亲 = 己", 1-to-1 retraction),
        // whereas `父 · 子` is one-to-many ({己, 兄, 弟}) and would contradict `兄 · 父 = 父` & `兄 · 己 = 兄`!
        rules.extend_from_slice(&[
            (id("子"), id("父"), id("己")),
            (id("兄"), id("兄"), id("兄")),
            (id("弟"), id("弟"), id("弟")),
            (id("父"), id("兄"), id("伯父")),
            (id("伯父"), id("兄"), id("伯父")),
            (id("父"), id("父"), id("祖父")),
            (id("伯父"), id("父"), id("祖父")),
            (id("兄"), id("父"), id("父")),
            (id("弟"), id("父"), id("父")),
        ]);
        // Han-Chu Military laws
        rules.extend_from_slice(&[
            (id("封赏"), id("受封"), id("己")),
            (id("受封"), id("封赏"), id("己")),
            (id("统帅"), id("麾下"), id("己")),
            (id("麾下"), id("统帅"), id("己")),
            (id("盟友"), id("盟友"), id("盟友")),
            (id("劲敌"), id("劲敌"), id("盟友")),
            (id("盟友"), id("劲敌"), id("劲敌")),
            (id("劲敌"), id("盟友"), id("劲敌")),
            (id("盟友"), id("受封"), id("友主")),
            (id("劲敌"), id("受封"), id("敌主")),
            (id("盟友"), id("友主"), id("友主")),
            (id("劲敌"), id("友主"), id("敌主")),
            (id("劲敌"), id("敌主"), id("友主")),
            (id("盟友"), id("敌主"), id("敌主")),
        ]);
    }

    alg.train_composition_laws(&rules, 700, 0.075, 4402);
    let id = |s: &str| alg.id_of(s).unwrap();
    let max_crowd = alg.max_off_diagonal_cos();

    // 1. Dynamic Context Stars (zero permanent stars, zero cross-domain leakage, zero noise ignition!)
    let kin_ctx = vec![alg.ops[id("父")], alg.ops[id("兄")], alg.ops[id("伯父")]];
    let han_ctx = vec![alg.ops[id("盟友")], alg.ops[id("劲敌")], alg.ops[id("受封")], alg.ops[id("友主")]];
    let stars_kin = alg.compute_dynamic_context_stars(&kin_ctx);
    let stars_han = alg.compute_dynamic_context_stars(&han_ctx);
    let stars_noise = alg.compute_dynamic_context_stars(&[[[0.01; 8]; 8]]);

    let han_leak_in_kin: f64 = (7..=14).map(|r| stars_kin[r]).fold(0.0, f64::max);
    let kin_leak_in_han: f64 = (1..=6).map(|r| stars_han[r]).fold(0.0, f64::max);
    let noise_star_max: f64 = stars_noise.iter().copied().fold(0.0, f64::max);

    // 2. 6-hop unseen deep chain with Dynamic Context Stars ON vs damped Stars OFF!
    // Chain: 劲敌 · 劲敌 · 盟友 · 劲敌 · 劲敌 · 受封 = 盟友 · 受封 = 友主!
    let deep_hops = vec![
        alg.ops[id("劲敌")],
        alg.ops[id("劲敌")],
        alg.ops[id("盟友")],
        alg.ops[id("劲敌")],
        alg.ops[id("劲敌")],
        alg.ops[id("受封")],
    ];
    let (res_on, ign_on) = alg.chain_with_dynamic_stars(&deep_hops, &stars_han);
    let (res_off, ign_off) = alg.chain_with_dynamic_stars(&deep_hops, &vec![0.0; rels.len()]);
    let (id_on, cos_on, norm_on) = alg.decode(&res_on);
    let (_, _, norm_off) = alg.decode(&res_off);

    // 3. Unified 3-Family Pure Algebraic Reverse Solver (ZERO +/- polarity!)
    let rev_fu = alg.solve_algebraic_reverse(id("父")).unwrap();
    let rev_feng = alg.solve_algebraic_reverse(id("封赏")).unwrap();
    let rev_tong = alg.solve_algebraic_reverse(id("统帅")).unwrap();
    let rev_enemy = alg.solve_algebraic_reverse(id("劲敌")).unwrap();
    let rev_ally = alg.solve_algebraic_reverse(id("盟友")).unwrap();
    let rev_bro = alg.solve_algebraic_reverse(id("兄"));

    // 4. Gödel `min` Spotlight with exact contradiction abstention `∅`
    let mut rng_s = Rng64::new(4409);
    let clue_protos = rng_s.orthogonal_prototypes(4); // 0=楚汉将领, 1=被封齐王, 2=秦朝丞相, 3=西汉文臣
    let mut spot = Spotlight64::new();
    spot.register_entity_clue("韩信", clue_protos[0]);
    spot.register_entity_clue("韩信", clue_protos[1]);
    spot.register_entity_clue("彭越", clue_protos[0]);
    spot.register_entity_clue("李斯", clue_protos[2]);
    spot.register_entity_clue("萧何", clue_protos[3]);
    let hit_hx = spot.narrow(&[clue_protos[0], clue_protos[1]], 0.70);
    let hit_contra = spot.narrow(&[clue_protos[1], clue_protos[2]], 0.70);

    println!("  算子库最大异类余弦={:.3} | 跨域串扰: 宗族内楚汉={:.5}, 楚汉内宗族={:.5}, 噪音={:.5}",
        max_crowd, han_leak_in_kin, kin_leak_in_han, noise_star_max);
    println!("  未见6跳链: 动态恒星ON=>{}({:.3}, ||{:.2}||, 点火{}跳) | 关星OFF=>||{:.3}|| (零免费能量!)",
        alg.names[id_on], cos_on, norm_on, ign_on, norm_off);
    println!("  三类纯代数逆: 父->{}({:?}), 封赏->{}({:?}), 统帅->{}({:?}), 劲敌->{}({:?}), 盟友->{}({:?}), 兄=>{:?}",
        alg.names[rev_fu.0], rev_fu.1,
        alg.names[rev_feng.0], rev_feng.1,
        alg.names[rev_tong.0], rev_tong.1,
        alg.names[rev_enemy.0], rev_enemy.1,
        alg.names[rev_ally.0], rev_ally.1,
        rev_bro.map(|x| (&alg.names[x.0], x.1)));
    println!("  Gödel min探照灯: 多线索锁定={:?} | 矛盾线索={:?} (空集拒答)", hit_hx, hit_contra);

    assert_eq!(han_leak_in_kin, 0.0, "Zero cross-domain star leakage required!");
    assert_eq!(kin_leak_in_han, 0.0, "Zero cross-domain star leakage required!");
    assert_eq!(noise_star_max, 0.0, "Noise must ignite strictly 0 stars!");
    assert_eq!(id_on, id("友主"));
    assert!(cos_on > 0.85 && norm_on > 0.60 && ign_on >= 3 && ign_off == 0 && norm_off < 0.20);
    assert_eq!(rev_fu.0, id("子"), "Algebraic inverse of `父` must recover `子`!");
    assert_eq!((rev_feng.0, rev_feng.1), (id("受封"), InverseFamily::SelfReturnRetraction));
    assert_eq!((rev_tong.0, rev_tong.1), (id("麾下"), InverseFamily::SelfReturnRetraction));
    assert_eq!((rev_enemy.0, rev_enemy.1), (id("劲敌"), InverseFamily::VonNeumannRegular));
    assert_eq!((rev_ally.0, rev_ally.1), (id("盟友"), InverseFamily::SymmetricLocalUnit));
    assert!(rev_bro.is_none(), "Asymmetric `兄` must NOT self-invert!");
    assert_eq!(hit_hx.len(), 1);
    assert_eq!(hit_hx[0].0, "韩信");
    assert!(hit_contra.is_empty(), "Contradictory clues must abstain with ∅!");
}

// ============================================================================
// V2-ACC-5: End-to-End Whole-Sentence Conversion + Zero-Retrain Modern Causal Transfer
//           + Dual-Track (`x + y`) Detour Gating + Compute Savings Audit!
// ============================================================================
#[test]
fn v2_acc5_e2e_whole_sentence_causal_transfer_and_dual_track_detour_gate() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-5] 端到端闭环验收: 整句转换+因果跨界迁移+双轨闲笔门控+算力红利");
    println!("===========================================================================");
    let t0 = Instant::now();

    let mut sys = HermitCrabV2::new(&["己", "封赏", "受封"], "己", 5501);

    // 1. Ingest unlabeled whole sentences via Hippocampus deduplication (`1× == 10,000×`!)
    let unlabeled_raw: Vec<&str> = vec![
        "刘邦 封 韩信 为 齐王", "刘邦 封 彭越 为 梁王", "刘邦 任命 萧何 为 丞相",
        "秦始皇 任命 李斯 为 丞相", "汉武帝 拜 卫青 为 大将军", "楚怀王 任命 屈原 为 令尹",
        "楚怀王 封 子兰 为 大夫", "吕禄 任命 灌婴 为 大将", "景帝 任命 周亚夫 为 太尉",
        "张总 任命 小李 为 总监", "张总 任命 陈明 为 副总", "王董 任命 小李 为 总监",
        "王董 任命 陈明 为 副总", "张总 提拔 小李 为 总监", "王董 提拔 陈明 为 副总",
        "刘邦 提拔 韩信 为 大将",
        "韩信 担任 齐王", "李斯 担任 丞相", "屈原 担任 令尹", "小李 担任 总监", "陈明 担任 副总",
        "韩信 领兵 破敌 握重兵 立下 大功", "彭越 领兵 破敌 握重兵 立下 大功", "卫青 领兵 破敌 握重兵 立下 大功",
        "小李 掌管 核心 业务 立下 大功", "陈明 掌管 核心 业务 立下 大功",
        "萧何 主动 交权 守法 深受 称赞", "卫青 主动 交权 守法 深受 称赞",
        "陈明 辞去 实权 配合 深受 称赞", "小李 辞去 实权 配合 深受 称赞",
        "外敌 未灭 楚汉 激战 局势 紧迫", "匈奴 未灭 边关 激战 局势 紧迫", "竞争 激烈 强敌 环伺 局势 紧迫",
        "天下 已定 外敌 败亡 局势 安定", "四海 已定 匈奴 远遁 局势 安定", "市场 垄断 大局 落定 局势 安定",
        "秦二世 皇帝 即位 执掌 大权", "秦始皇 皇帝 即位 执掌 大权", "王董 上任 掌舵 执掌 大权", "张总 上任 掌舵 执掌 大权",
        "秦二世 加重 赋税 修筑 宫殿 怨声 载道", "秦始皇 加重 赋税 修筑 宫殿 怨声 载道",
        "王董 克扣 薪资 强制 加班 怨声 载道", "张总 克扣 薪资 强制 加班 怨声 载道",
        "秦二世 拒绝 李斯 进谏 一意孤行", "楚怀王 拒绝 屈原 进谏 一意孤行",
        "王董 否决 陈明 建议 一意孤行", "张总 否决 小李 建议 一意孤行",
        "秦始皇 采纳 优旃 进谏 从善如流", "汉武帝 采纳 卫青 进谏 从善如流",
        "张总 听取 小李 建议 从善如流", "王董 听取 陈明 建议 从善如流",
        "灌婴 率军 驻守 荥阳 手握 重兵", "周亚夫 率军 驻守 细柳 手握 重兵",
        "小李 带队 驻扎 华东 手握 大单", "陈明 带队 驻扎 华南 手握 大单",
        "吕禄 独揽 朝政 猜忌 诸将 人心 涣散", "王董 架空 团队 猜疑 高管 人心 涣散",
        "朝廷 赏赐 信任 诸将 军心 稳固", "张总 分红 信任 高管 军心 稳固",
    ];
    let mut enc_all = Vec::new();
    for (pi, line) in unlabeled_raw.iter().enumerate() {
        enc_all.extend(sys.ingest_paragraph_for_converter(pi, line));
    }
    sys.converter.train_corpus(&enc_all, 75, 0.025, 0.18, 6, 0.0, 0.70);
    sys.converter.freeze();

    // 1-Shot OOV verb check (`做了` strictly unseen!)
    let oov_toks = sys.converter.encode_clause_ro(&["子兰", "做了", "令尹"]);
    assert!(oov_toks[1].is_none());
    let y_zuole = sys.converter.predict_slot_from_context(&oov_toks, 1);
    let cos_zuole = cos64(&y_zuole, &sys.converter.y_of_word("担任").unwrap());
    let cos_zuole_neg = cos64(&y_zuole, &sys.converter.y_of_word("拒绝").unwrap());

    // 2. Unlabeled cross-clause pretraining on Stage 1 -> 0-bit freeze Stage 1!
    let effects = ["重用笼络", "猜忌削权", "功臣善终", "官逼民反", "纳谏稳局", "阵前倒戈", "忠心死守"];
    let mut causal_v2 = TwoLayerCausalEngine::new(&effects, 5502);
    let mut causal_ctrl = TwoLayerCausalEngine::new(&effects, 5502);

    let next_pairs_raw: Vec<(Vec<&str>, Vec<&str>)> = vec![
        (vec!["韩信", "领兵", "破敌", "握重兵"], vec!["立下", "大功"]),
        (vec!["彭越", "领兵", "破敌", "握重兵"], vec!["立下", "大功"]),
        (vec!["卫青", "领兵", "破敌", "握重兵"], vec!["立下", "大功"]),
        (vec!["小李", "掌管", "核心", "业务"], vec!["立下", "大功"]),
        (vec!["陈明", "掌管", "核心", "业务"], vec!["立下", "大功"]),
        (vec!["萧何", "主动", "交权", "守法"], vec!["深受", "称赞"]),
        (vec!["卫青", "主动", "交权", "守法"], vec!["深受", "称赞"]),
        (vec!["陈明", "辞去", "实权", "配合"], vec!["深受", "称赞"]),
        (vec!["小李", "辞去", "实权", "配合"], vec!["深受", "称赞"]),
        (vec!["外敌", "未灭", "楚汉", "激战"], vec!["局势", "紧迫"]),
        (vec!["匈奴", "未灭", "边关", "激战"], vec!["局势", "紧迫"]),
        (vec!["竞争", "激烈", "强敌", "环伺"], vec!["局势", "紧迫"]),
        (vec!["天下", "已定", "外敌", "败亡"], vec!["局势", "安定"]),
        (vec!["四海", "已定", "匈奴", "远遁"], vec!["局势", "安定"]),
        (vec!["市场", "垄断", "大局", "落定"], vec!["局势", "安定"]),
        (vec!["秦二世", "皇帝", "即位"], vec!["执掌", "大权"]),
        (vec!["秦始皇", "皇帝", "即位"], vec!["执掌", "大权"]),
        (vec!["王董", "上任", "掌舵"], vec!["执掌", "大权"]),
        (vec!["张总", "上任", "掌舵"], vec!["执掌", "大权"]),
        (vec!["秦二世", "加重", "赋税", "修筑", "宫殿"], vec!["怨声", "载道"]),
        (vec!["秦始皇", "加重", "赋税", "修筑", "宫殿"], vec!["怨声", "载道"]),
        (vec!["王董", "克扣", "薪资", "强制", "加班"], vec!["怨声", "载道"]),
        (vec!["张总", "克扣", "薪资", "强制", "加班"], vec!["怨声", "载道"]),
        (vec!["秦二世", "拒绝", "李斯", "进谏"], vec!["一意孤行"]),
        (vec!["楚怀王", "拒绝", "屈原", "进谏"], vec!["一意孤行"]),
        (vec!["王董", "否决", "陈明", "建议"], vec!["一意孤行"]),
        (vec!["张总", "否决", "小李", "建议"], vec!["一意孤行"]),
        (vec!["秦始皇", "采纳", "优旃", "进谏"], vec!["从善如流"]),
        (vec!["汉武帝", "采纳", "卫青", "进谏"], vec!["从善如流"]),
        (vec!["张总", "听取", "小李", "建议"], vec!["从善如流"]),
        (vec!["王董", "听取", "陈明", "建议"], vec!["从善如流"]),
        (vec!["灌婴", "率军", "驻守", "荥阳"], vec!["手握", "重兵"]),
        (vec!["周亚夫", "率军", "驻守", "细柳"], vec!["手握", "重兵"]),
        (vec!["小李", "带队", "驻扎", "华东"], vec!["手握", "大单"]),
        (vec!["陈明", "带队", "驻扎", "华南"], vec!["手握", "大单"]),
        (vec!["吕禄", "独揽", "朝政", "猜忌", "诸将"], vec!["人心", "涣散"]),
        (vec!["王董", "架空", "团队", "猜疑", "高管"], vec!["人心", "涣散"]),
        (vec!["朝廷", "赏赐", "信任", "诸将"], vec!["军心", "稳固"]),
        (vec!["张总", "分红", "信任", "高管"], vec!["军心", "稳固"]),
        (vec!["刘邦", "封", "韩信", "为", "齐王"], vec!["执掌", "大权"]),
        (vec!["张总", "提拔", "小李", "为", "总监"], vec!["执掌", "大权"]),
    ];
    let next_pairs: Vec<(Vec<Vec64>, Vec64)> = next_pairs_raw
        .iter()
        .map(|(a, b)| (sys.converter.convert_clause_strs(a), sys.converter.raw_clause_signature(b)))
        .collect();
    causal_v2.compressor.pretrain_unlabeled_next_clause(&next_pairs, 200, 0.030, 5503);
    causal_v2.freeze_stage1();

    let e_rej = causal_v2.compressor.compress_clause(&sys.converter.convert_clause_strs(&["秦二世", "拒绝", "李斯", "进谏"])).e_vec;
    let e_acc = causal_v2.compressor.compress_clause(&sys.converter.convert_clause_strs(&["秦始皇", "采纳", "优旃", "进谏"])).e_vec;
    let e_mod_rej = causal_v2.compressor.compress_clause(&sys.converter.convert_clause_strs(&["王董", "否决", "陈明", "建议"])).e_vec;
    let antonym_cos = cos64(&e_rej, &e_acc);
    let cross_domain_cos = cos64(&e_rej, &e_mod_rej);

    // 3. Ancient-only causal training (Stage 1 strictly 0-bit frozen!)
    let enc_story_y = |st: &[Vec<&str>]| -> Vec<Vec<Vec64>> {
        st.iter().map(|s| sys.converter.convert_clause_strs(s)).collect()
    };
    let enc_story_x = |st: &[Vec<&str>]| -> Vec<Vec<Vec64>> {
        st.iter().map(|s| sys.converter.raw_clause_vecs(s)).collect()
    };

    let ancient_train: Vec<(Vec<Vec<&str>>, usize)> = vec![
        (vec![vec!["刘邦", "封", "韩信", "为", "齐王"], vec!["韩信", "领兵", "破敌", "握重兵"], vec!["外敌", "未灭", "楚汉", "激战"]], 0),
        (vec![vec!["刘邦", "封", "彭越", "为", "梁王"], vec!["彭越", "领兵", "破敌", "握重兵"], vec!["外敌", "未灭", "楚汉", "激战"]], 0),
        (vec![vec!["刘邦", "封", "韩信", "为", "齐王"], vec!["韩信", "领兵", "破敌", "握重兵"], vec!["天下", "已定", "外敌", "败亡"]], 1),
        (vec![vec!["刘邦", "封", "彭越", "为", "梁王"], vec!["彭越", "领兵", "破敌", "握重兵"], vec!["天下", "已定", "外敌", "败亡"]], 1),
        (vec![vec!["刘邦", "任命", "萧何", "为", "丞相"], vec!["萧何", "主动", "交权", "守法"], vec!["天下", "已定", "外敌", "败亡"]], 2),
        (vec![vec!["秦二世", "皇帝", "即位"], vec!["秦二世", "加重", "赋税", "修筑", "宫殿"], vec!["秦二世", "拒绝", "李斯", "进谏"]], 3),
        (vec![vec!["秦始皇", "皇帝", "即位"], vec!["秦始皇", "加重", "赋税", "修筑", "宫殿"], vec!["秦始皇", "采纳", "优旃", "进谏"]], 4),
        (vec![vec!["吕禄", "任命", "灌婴", "为", "大将"], vec!["灌婴", "率军", "驻守", "荥阳"], vec!["吕禄", "独揽", "朝政", "猜忌", "诸将"]], 5),
        (vec![vec!["吕禄", "任命", "灌婴", "为", "大将"], vec!["灌婴", "率军", "驻守", "荥阳"], vec!["朝廷", "赏赐", "信任", "诸将"]], 6),
        // Temporal order reversal in training
        (vec![vec!["朝廷", "赏赐", "信任", "诸将"], vec!["灌婴", "率军", "驻守", "荥阳"], vec!["吕禄", "独揽", "朝政", "猜忌", "诸将"]], 5),
    ];
    let tr_v2: Vec<(Vec<Vec<Vec64>>, usize)> = ancient_train.iter().map(|(s, y)| (enc_story_y(s), *y)).collect();
    let tr_ctrl: Vec<(Vec<Vec<Vec64>>, usize)> = ancient_train.iter().map(|(s, y)| (enc_story_x(s), *y)).collect();

    causal_v2.train_stories(&tr_v2, 260, 0.032, 5504);
    causal_ctrl.train_stories(&tr_ctrl, 260, 0.032, 5504);
    assert!(causal_v2.verify_stage1_frozen_0bit());
    assert!(sys.audit_0bit_integrity().0);

    // Zero-retrain Modern Company blind test (ZERO content word overlap!)
    let modern_test: Vec<(Vec<Vec<&str>>, usize)> = vec![
        (vec![vec!["张总", "提拔", "小李", "为", "总监"], vec!["小李", "掌管", "核心", "业务"], vec!["竞争", "激烈", "强敌", "环伺"]], 0),
        (vec![vec!["张总", "提拔", "小李", "为", "总监"], vec!["小李", "掌管", "核心", "业务"], vec!["市场", "垄断", "大局", "落定"]], 1),
        (vec![vec!["王董", "提拔", "陈明", "为", "副总"], vec!["陈明", "辞去", "实权", "配合"], vec!["市场", "垄断", "大局", "落定"]], 2),
        (vec![vec!["王董", "上任", "掌舵"], vec!["王董", "克扣", "薪资", "强制", "加班"], vec!["王董", "否决", "陈明", "建议"]], 3),
        (vec![vec!["张总", "上任", "掌舵"], vec!["张总", "克扣", "薪资", "强制", "加班"], vec!["张总", "听取", "小李", "建议"]], 4),
        (vec![vec!["王董", "提拔", "小李", "为", "总监"], vec!["小李", "带队", "驻扎", "华东"], vec!["王董", "架空", "团队", "猜疑", "高管"]], 5),
        (vec![vec!["张总", "提拔", "陈明", "为", "副总"], vec!["陈明", "带队", "驻扎", "华南"], vec!["张总", "分红", "信任", "高管"]], 6),
        (vec![vec!["张总", "分红", "信任", "高管"], vec!["小李", "带队", "驻扎", "华东"], vec!["王董", "架空", "团队", "猜疑", "高管"]], 5),
    ];
    let mod_v2_ok = modern_test.iter().filter(|(s, y)| causal_v2.predict_effect(&enc_story_y(s)).0 == *y).count();
    let mod_ctrl_ok = modern_test.iter().filter(|(s, y)| causal_ctrl.predict_effect(&enc_story_x(s)).0 == *y).count();

    // 4. Pure-Relational Learned Dynamic Detour Gate check (ZERO `x_cont` literal word-repeat crutch!)
    //    Give each ancient story its natural 4th continuation clause so C2 (`天下已定外敌败亡`) is a real
    //    mid-narrative step (not only a terminal target), then bombard mid-stream with 2 unrelated detours!
    let mut tracker = DualTrackNarrativeTracker::new(5505);
    let tail_for_effect = |eff: usize| -> Vec<&str> {
        match eff {
            0 => vec!["局势", "紧迫"],
            1 | 2 => vec!["局势", "安定"],
            3 => vec!["一意孤行"],
            4 => vec!["从善如流"],
            5 => vec!["人心", "涣散"],
            _ => vec!["军心", "稳固"],
        }
    };
    let stories_for_narr: Vec<Vec<Vec<&str>>> = ancient_train
        .iter()
        .map(|(s, eff)| {
            let mut full = s.clone();
            full.push(tail_for_effect(*eff));
            full
        })
        .collect();
    let stories_y: Vec<Vec<Vec<Vec64>>> = stories_for_narr.iter().map(|s| enc_story_y(s)).collect();
    tracker.train_paragraphs(&stories_y, 70, 0.025, 5506);

    // Bombarded paragraph: real Chu-Han chain with 2 unrelated detours injected mid-stream,
    // followed by a ZERO-WORD-OVERLAP true return clause (`天下 已定 外敌 败亡`)!
    let bomb_raw: Vec<Vec<String>> = vec![
        vec!["刘邦", "封", "韩信", "为", "齐王"],
        vec!["韩信", "领兵", "破敌", "握重兵"],
        vec!["秦始皇", "采纳", "优旃", "进谏"], // injected detour 1
        vec!["王董", "克扣", "薪资", "强制", "加班"], // injected detour 2 (unseen modern words!)
        vec!["天下", "已定", "外敌", "败亡"], // ZERO shared words with clauses 0..1!
    ]
    .into_iter()
    .map(|v| v.into_iter().map(|s| s.to_string()).collect())
    .collect();
    let bomb_y: Vec<Vec<Vec64>> = bomb_raw.iter().map(|c| sys.converter.convert_clause_strings(c)).collect();
    let (_, rel_gates) = tracker.roll_relational_gates(&bomb_y, true);

    let (macs_tot_8, macs_causal_8) = TwoLayerCausalEngine::estimate_macs(8, 8);
    let macs_pairwise_64 = (64 * 63 / 2) * (2 * D * D);

    println!("  OOV 1-shot `子兰[做了]令尹` => cos(担任)={:+.3} vs cos(拒绝)={:+.3}", cos_zuole, cos_zuole_neg);
    println!("  跨句反义劈开: cos(拒谏,纳谏)={:+.3} | 古今同构 cos(拒谏,否决)={:+.3}", antonym_cos, cross_domain_cos);
    println!("  古代专训 -> 现代零重叠迁移: V2={}/{} vs 无转换对照={}/{} (Stage1 0-bit冻结={})",
        mod_v2_ok, modern_test.len(), mod_ctrl_ok, modern_test.len(), causal_v2.verify_stage1_frozen_0bit());
    println!("  纯关系自学门控 (零x拐杖!): 真句g1={:.3}, 闲笔1={:.3}, 闲笔2={:.3}, 零重合恢复真句g4={:.3}",
        rel_gates[1], rel_gates[2], rel_gates[3], rel_gates[4]);
    println!("  算力账(8事件/64词): V2总MACs={} (因果区仅{}) vs 两两拆对={} ({:.1}x节省) | 总耗时={:.2}s",
        macs_tot_8, macs_causal_8, macs_pairwise_64, (macs_pairwise_64 as f64) / (macs_tot_8 as f64), t0.elapsed().as_secs_f64());

    assert!(cos_zuole > 0.65 && cos_zuole > cos_zuole_neg + 0.40);
    assert!(cross_domain_cos > 0.65 && antonym_cos < 0.25);
    assert!(mod_v2_ok >= 7 && mod_v2_ok >= mod_ctrl_ok + 4,
        "V2 zero-retrain modern transfer must crush unconverted baseline: {} vs {}", mod_v2_ok, mod_ctrl_ok);
    assert!(
        rel_gates[1] > rel_gates[2] + 0.35
            && rel_gates[1] > rel_gates[3] + 0.35
            && rel_gates[4] > rel_gates[2] + 0.35
            && rel_gates[4] > rel_gates[3] + 0.35,
        "Pure-relational learned gate (zero x_cont!) must open for BOTH g1 and zero-overlap return g4 while blocking both detours! gates={:?}",
        rel_gates
    );
}

// ============================================================================
// V2-ACC-6: Decoupled Semantic Bridge BPTT + Pure O(n) LOO Causal Δ +
//           Saturation Auto-Shelling Pool + Query-Directed ΔProgress Routing
// ============================================================================
#[test]
fn v2_acc6_decoupled_bridge_loo_saturation_and_progress_pool() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-6] 解耦语义桥BPTT + 纯留一因果Δ + 饱和自动长壳 + 推进量路由 + 锚点保整");
    println!("===========================================================================");
    let eps = 1e-6;
    let mut rng = Rng64::new(6601);

    // 1. Exact 3-step stateful BPTT finite-difference gradient check on `DecoupledBridgeQK64`
    let mut blk = DecoupledBridgeQK64::new(6602);
    let ys: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let tw = vec![1.0; 6];
    let targets = vec![1usize, 4, 2];
    let anchors = vec![vec![0usize, 3], vec![1, 5], vec![0, 4]];
    let negs: Vec<Vec<Vec64>> = (0..3)
        .map(|_| (0..3).map(|_| rng.unit_vec64()).collect())
        .collect();
    let (_, grad) = blk.rotating_bridge_loss_and_grad(&ys, &tw, &targets, &anchors, &negs);
    let mut max_err = 0.0f64;
    let mut max_mag = 0.0f64;
    macro_rules! chk {
        ($p:expr, $g:expr) => {{
            let orig = $p;
            $p = orig + eps;
            let lp = blk.rotating_bridge_loss_and_grad(&ys, &tw, &targets, &anchors, &negs).0;
            $p = orig - eps;
            let lm = blk.rotating_bridge_loss_and_grad(&ys, &tw, &targets, &anchors, &negs).0;
            $p = orig;
            let num = (lp - lm) / (2.0 * eps);
            max_mag = max_mag.max(num.abs());
            max_err = max_err.max((num - $g).abs());
        }};
    }
    chk!(blk.g_qk, grad.g_qk);
    chk!(blk.tau_qk, grad.tau_qk);
    chk!(blk.gamma_qk, grad.gamma_qk);
    for b in 0..BRIDGE_REL_BUCKETS {
        chk!(blk.b_rel[b], grad.b_rel[b]);
        for d in [0usize, 19, 47] {
            chk!(blk.v_rel[b][d], grad.v_rel[b][d]);
            chk!(blk.v_from[b][d], grad.v_from[b][d]);
            chk!(blk.v_to[b][d], grad.v_to[b][d]);
            chk!(blk.v_edge_rel[b][d], grad.v_edge_rel[b][d]);
        }
    }
    for d in [0usize, 17, 51] {
        chk!(blk.b_h[d], grad.b_h[d]);
        chk!(blk.q_slot[d], grad.q_slot[d]);
        for c in [0usize, 23, 58] {
            chk!(blk.w_q[d][c], grad.w_q[d][c]);
            chk!(blk.w_k[d][c], grad.w_k[d][c]);
            chk!(blk.w_v[d][c], grad.w_v[d][c]);
            chk!(blk.w_self[d][c], grad.w_self[d][c]);
            chk!(blk.w_msg[d][c], grad.w_msg[d][c]);
            chk!(blk.w_pred[d][c], grad.w_pred[d][c]);
            chk!(blk.w_br[d][c], grad.w_br[d][c]);
            chk!(blk.w_src[d][c], grad.w_src[d][c]);
        }
    }
    println!("  DecoupledBridgeQK64 3步BPTT梯度: max_err={:.3e} (max|g|={:.3e})", max_err, max_mag);
    assert!(max_err < 1e-8 && max_mag > 1e-3);

    // 2. Open-Vocab Anchor-Preserving Segmentation (never chops OOV entity spans into bridge fragments!)
    let mut hippo = Hippocampus::new();
    for w in &["拜", "为师", "不是", "儿子"] {
        hippo.intern_word(w);
    }
    let (toks_bq, pos_bq) = hippo.segment_clause_preserving_anchors("扁鹊拜长桑君为师", &["扁鹊", "长桑君"], true);
    assert_eq!(toks_bq, vec!["扁鹊", "拜", "长桑君", "为师"]);
    assert_eq!(pos_bq, vec![Some(0), Some(2)]);
    let (toks_xz, pos_xz) = hippo.segment_clause_preserving_anchors("小赵不是老钱的儿子", &["小赵", "老钱"], true);
    assert_eq!(toks_xz, vec!["小赵", "不是", "老钱", "的", "儿子"]);
    assert_eq!(pos_xz, vec![Some(0), Some(2)]);

    // 3. SaturationShellPool: automatic rollback + 0-bit freeze + inherited-frame child spawn + ΔProgress routing
    let mut pool = SaturationShellPool::new(6610, 0.015, 2, 3);
    let dom_a: Vec<Vec<Vec64>> = (0..6)
        .map(|_| (0..5).map(|_| rng.unit_vec64()).collect())
        .collect();
    let dom_b: Vec<Vec<Vec64>> = (0..6)
        .map(|_| (0..5).map(|_| rng.unit_vec64()).collect())
        .collect();
    let anc_a: Vec<(Vec<Vec64>, usize)> = dom_a.iter().map(|s| (s.clone(), 2)).collect();
    let anc_b: Vec<(Vec<Vec64>, usize)> = dom_b.iter().map(|s| (s.clone(), 2)).collect();
    pool.set_initial_anchors(anc_a.clone());

    let mut split_happened = false;
    let ones5 = vec![1.0; 5];
    let neg_pool: Vec<Vec64> = (0..12).map(|_| rng.unit_vec64()).collect();
    // Chunk 1: adapt cleanly to Domain A (error drops -> peak snapshot stored)
    for _ in 0..8 {
        for s in &dom_a {
            let g = pool
                .active
                .rotating_bridge_loss_and_grad(s, &ones5, &[2], &[vec![0, 4]], &[neg_pool[..3].to_vec()])
                .1;
            pool.active.apply_grad(&g, 0.04, 1e-4);
        }
    }
    let rep1 = pool.audit_chunk_and_maybe_split(anc_b.clone());
    assert!(!rep1.triggered_split);

    // Chunk 2: sudden shift to orthogonal Domain B -> drives Domain A anchor error up -> auto rollback & 0-bit freeze!
    for _ in 0..16 {
        for s in &dom_b {
            let g = pool
                .active
                .rotating_bridge_loss_and_grad(s, &ones5, &[2], &[vec![0, 4]], &[neg_pool[3..6].to_vec()])
                .1;
            pool.active.apply_grad(&g, 0.06, 1e-4);
        }
    }
    let rep2 = pool.audit_chunk_and_maybe_split(anc_b.clone());
    if rep2.triggered_split {
        split_happened = true;
    }
    pool.seal_active_shell();
    let (ok_f, tot_f) = pool.verify_all_frozen_0bit();
    let ro_q = pool.readout_all_frozen(&dom_a[0], 0, 4);
    let ro_c = pool.readout_all_frozen(&dom_a[0], 0, 4);
    let (ws_top1, act_top1, _) = SaturationShellPool::query_progress_weights(&ro_q, 0.0);
    let sc_self = SaturationShellPool::score_in_query_shells(&ws_top1, &ro_q, &ro_c);
    println!(
        "  SaturationShellPool: 自动切壳={} (漂移={:+.4}) | 0-bit冻结={}/{} | Top-1激活={}壳 | 自匹配={:.4} | LOO词数={}",
        split_happened, rep2.crowding_drift, ok_f, tot_f, act_top1, sc_self, ro_q[0].loo_stats.len()
    );
    assert!(split_happened && ok_f == tot_f && tot_f == 2);
    assert_eq!(act_top1, 1);
    assert!((sc_self - 1.0).abs() < 1e-9);
    assert_eq!(ro_q[0].loo_stats.len(), 3);
}

// ============================================================================
// V2-ACC-7: Multi-Level Hierarchical Folding (`L1..L4 -> H1 -> H2`) +
//           Open-Loop Drift Pruning + `4->2->1` Staircase + Half/Full Trap Safety
// ============================================================================
#[test]
fn v2_acc7_multilevel_hierarchical_folding_and_drift_pruning() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-7] 多级闭环折叠 (L1..L4 → H1 → H2: 4→2→1步) + 漂移拦截 + 半/全陷阱安全");
    println!("===========================================================================");
    let mut rng = Rng64::new(7701);
    let protos = rng.orthogonal_prototypes(10); // 8 clean archetype facets + 2 unrelated trap facets
    let mu_zero = [0.0; D];
    let perturb = |base: &Vec64, scale: f64, r: &mut Rng64| -> Vec64 {
        let n = r.unit_vec64();
        let mut out = [0.0; D];
        for i in 0..D {
            out[i] = base[i] + scale * n[i];
        }
        out
    };
    let probe = norm8(&[0.5, -0.3, 0.7, 0.2, -0.6, 0.4, 0.1, -0.8]);

    let mut eng = HierarchicalFoldingEngine::new(0.35, 0.35, 0.35);
    // Archetype I: Seed A (`A0->A1->A2->A3->A4`), Seed B (`B0->...->B4`), Modern Analog (`M0->...->M4`)
    for (prefix, noise) in [("A", 0.0), ("B", 0.12), ("M", 0.15)] {
        for h in 0..4 {
            let v = perturb(&protos[h], noise, &mut rng);
            eng.insert_lower_edge(
                h,
                &format!("{}{}", prefix, h),
                &format!("{}{}", prefix, h + 1),
                "arch1",
                &v,
                &mu_zero,
            );
        }
    }
    // Archetype II: Seed C, Seed D, Modern Analog N
    for (prefix, noise) in [("C", 0.0), ("D", 0.12), ("N", 0.15)] {
        for h in 0..4 {
            let v = perturb(&protos[4 + h], noise, &mut rng);
            eng.insert_lower_edge(
                h,
                &format!("{}{}", prefix, h),
                &format!("{}{}", prefix, h + 1),
                "arch2",
                &v,
                &mu_zero,
            );
        }
    }
    // Full trap T (uses unrelated facets 8,9) & Half-broken trap H (matches Arch I front 0,1; breaks back 8,9!)
    for (h, p_idx) in [(0, 8), (1, 9), (2, 8), (3, 9)] {
        let v = perturb(&protos[p_idx], 0.05, &mut rng);
        eng.insert_lower_edge(h, &format!("T{}", h), &format!("T{}", h + 1), "trap_full", &v, &mu_zero);
    }
    for (h, p_idx) in [(0, 0), (1, 1), (2, 8), (3, 9)] {
        let v = perturb(&protos[p_idx], 0.10, &mut rng);
        eng.insert_lower_edge(h, &format!("H{}", h), &format!("H{}", h + 1), "trap_half", &v, &mu_zero);
    }
    // Inject open-loop drift branches in L2 & L3
    eng.insert_lower_edge(1, "A1", "DRIFT_1", "drift", &protos[8], &mu_zero);
    eng.insert_lower_edge(2, "A2", "DRIFT_2", "drift", &protos[9], &mu_zero);

    // Stage 0: Cold start (4 hops) + drift pruning -> fold into H1
    let (es_a, drifts_a) = eng.crawl_4hop_broadcast("A0", "A4");
    let es_a = es_a.unwrap();
    let (_, _, lc_a) = eng.fold_cold_4hop_into_h1(&es_a, "H1_I_front", "H1_I_back", &probe).unwrap();
    let es_c = eng.crawl_4hop_broadcast("C0", "C4").0.unwrap();
    let (_, _, lc_c) = eng.fold_cold_4hop_into_h1(&es_c, "H1_II_front", "H1_II_back", &probe).unwrap();
    assert_eq!(drifts_a, 2);
    assert!(lc_a > 0.9999 && lc_c > 0.9999);

    // Stage 1: H1 compresses 4 -> 2 steps and promotes verified pairs to H2!
    let es_b = eng.crawl_4hop_broadcast("B0", "B4").0.unwrap();
    let (hops_b, h2_i) = eng.promote_verified_h1_pair_to_h2(&es_b, "H2_Arch_I", &probe);
    let es_d = eng.crawl_4hop_broadcast("D0", "D4").0.unwrap();
    let (hops_d, h2_ii) = eng.promote_verified_h1_pair_to_h2(&es_d, "H2_Arch_II", &probe);
    assert_eq!((hops_b, hops_d), (2, 2));
    assert_eq!((h2_i, h2_ii), (Some(0), Some(1)));

    // Stage 2: Unseen analogs M & N compress to 1 step on exact H2 concept; T rejected completely; H stops at H1_front!
    let rep_m = eng.infer_4hop_with_early_stop(&eng.crawl_4hop_broadcast("M0", "M4").0.unwrap());
    let rep_n = eng.infer_4hop_with_early_stop(&eng.crawl_4hop_broadcast("N0", "N4").0.unwrap());
    let rep_t = eng.infer_4hop_with_early_stop(&eng.crawl_4hop_broadcast("T0", "T4").0.unwrap());
    let rep_h = eng.infer_4hop_with_early_stop(&eng.crawl_4hop_broadcast("H0", "H4").0.unwrap());

    // Stage 3: Pure 4-hop displacement separation
    let disp_a = HierarchicalFoldingEngine::emergent_4hop_displacement(&es_a);
    let disp_m = HierarchicalFoldingEngine::emergent_4hop_displacement(&eng.crawl_4hop_broadcast("M0", "M4").0.unwrap());
    let disp_n = HierarchicalFoldingEngine::emergent_4hop_displacement(&eng.crawl_4hop_broadcast("N0", "N4").0.unwrap());
    let same_c = mat8_cos(&disp_a, &disp_m);
    let diff_c = mat8_cos(&disp_a, &disp_n);

    println!(
        "  阶梯跳数: 冷启动=4跳(拦漂移={}) → H1={}/{}步 → H2现代类比={}/{}步(分型={:?}/{:?})",
        drifts_a, hops_b, hops_d, rep_m.hops_used, rep_n.hops_used, rep_m.h2_hit, rep_n.h2_hit
    );
    println!(
        "  双反陷阱: 全破T(h1={:?}/{:?}, h2={:?}) | 半截H(h1_front={:?}, h1_back={:?}, h2={:?}) | 4跳位移同类={:+.3} vs 跨类={:+.3}",
        rep_t.h1_front_hit, rep_t.h1_back_hit, rep_t.h2_hit, rep_h.h1_front_hit, rep_h.h1_back_hit, rep_h.h2_hit, same_c, diff_c
    );
    assert_eq!(rep_m.hops_used, 1);
    assert_eq!(rep_m.h2_hit, Some(0));
    assert_eq!(rep_n.hops_used, 1);
    assert_eq!(rep_n.h2_hit, Some(1));
    assert!(rep_t.h2_hit.is_none() && rep_t.h1_front_hit.is_none() && rep_t.h1_back_hit.is_none());
    assert!(rep_h.h1_front_hit == Some(0) && rep_h.h1_back_hit.is_none() && rep_h.h2_hit.is_none());
    assert!(same_c > 0.85 && diff_c.abs() < 0.25);
}

// ============================================================================
// V2-ACC-8: Differentiable `8×8` Subspace Projector Logic Room (Cayley-Gram Lattice)
// ============================================================================
#[test]
fn v2_acc8_projector_logic_room_contrapositive_demorgan_and_counterexamples() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-8] 8×8子空间投影逻辑房: 解析梯度 + 零样本逆否 + 德摩根律 + 矩阵反例");
    println!("===========================================================================");

    // 1. Exact analytical gradient verification via central finite differences (`eps = 1e-6`)
    let mut g_room = ProjectorLogicRoom::from_explicit_graph(
        &["A", "B", "C"],
        &[(0, 1), (1, 2)],
        &[],
        8801,
        0,
    );
    let edges_chk = vec![(0, 1), (1, 2)];
    let disj_chk = vec![(0, 2)];
    let (_, g_bs) = g_room.loss_and_grad(&edges_chk, &disj_chk, 0.35);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_mag = 0.0f64;
    for i in 0..3 {
        for r in [0usize, 3, 7] {
            for c in [0usize, 4, 6] {
                let old = g_room.b_mats[i][r][c];
                g_room.b_mats[i][r][c] = old + eps;
                let lp = g_room.loss_and_grad(&edges_chk, &disj_chk, 0.35).0;
                g_room.b_mats[i][r][c] = old - eps;
                let lm = g_room.loss_and_grad(&edges_chk, &disj_chk, 0.35).0;
                g_room.b_mats[i][r][c] = old;
                let num = (lp - lm) / (2.0 * eps);
                let ana = g_bs[i][r][c];
                max_err = max_err.max((num - ana).abs());
                max_mag = max_mag.max(ana.abs());
            }
        }
    }
    println!("  Cayley-Gram 投影逻辑解析梯度: max_err={:.3e} (max|g|={:.3e})", max_err, max_mag);
    assert!(max_err < 1e-8 && max_mag > 1e-2);

    // 2. Grow independent `8×8` weather logic room STRICTLY from 1-hop positive forward edges (ZERO negations!)
    let mut v2 = HermitCrabV2::new(&["己", "因果"], "己", 8810);
    let weather_edges: Vec<(String, String)> = vec![
        ("暴雨", "下雨"),
        ("下雨", "地湿"),
        ("洒水车", "地湿"),
        ("地湿", "路滑"),
        ("结冰", "路滑"),
    ]
    .into_iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect();
    let rid = v2.add_projector_logic_room("天气逻辑房", &weather_edges, 8820);
    let room = &v2.logic_rooms[rid].1;

    // Verify spontaneous rank pyramid (`暴雨 < 下雨 < 地湿 < 路滑`)
    let ranks: std::collections::HashMap<String, f64> = room.concept_ranks().into_iter().collect();
    assert!(ranks["暴雨"] < ranks["下雨"] && ranks["下雨"] < ranks["地湿"] && ranks["地湿"] < ranks["路滑"]);

    // Verify 3-hop zero-shot forward & contrapositive (`¬路滑 => ¬暴雨`), fallacy rejection, contradiction `∅`
    let fwd_3 = room.query_implies_volume("暴雨", true, "路滑", true).unwrap();
    let contra_3 = room.query_implies_volume("路滑", false, "暴雨", false).unwrap();
    let conv_fallacy = room.query_implies_volume("地湿", true, "下雨", true).unwrap();
    let inv_fallacy = room.query_implies_volume("下雨", false, "地湿", false).unwrap();
    let contra_empty = room.query_compatible_volume("暴雨", true, "路滑", false).unwrap();
    let coexist = room.query_compatible_volume("地湿", true, "下雨", false).unwrap();

    // Verify De Morgan law `¬(下雨 ∨ 洒水车) == (¬下雨 ∧ ¬洒水车)` & pure matrix-subtraction counterexamples
    let p_rain = room.proj("下雨").unwrap();
    let p_spr = room.proj("洒水车").unwrap();
    let dm_lhs = negate_proj(&union_proj(&p_rain, &p_spr));
    let dm_rhs = intersect_proj(&negate_proj(&p_rain), &negate_proj(&p_spr));
    let dm_cos = mat8_cos(&dm_lhs, &dm_rhs);
    let ces_wet: Vec<String> = room
        .find_counterexamples("地湿", "下雨")
        .into_iter()
        .map(|x| x.0)
        .collect();
    let (ok_0bit, cnt_ok, cnt_tot) = v2.audit_0bit_integrity();

    println!(
        "  3跳正推={:.4} | ★3跳零样本逆否={:.4} | 逆/否谬误={:.3}/{:.3} | 矛盾∅={:.4} vs 共存={:.3}",
        fwd_3, contra_3, conv_fallacy, inv_fallacy, contra_empty, coexist
    );
    println!(
        "  德摩根律 cos={:.5} | 纯矩阵反例(地湿-下雨)={:?} | 0-bit审计={} ({}/{})",
        dm_cos, ces_wet, ok_0bit, cnt_ok, cnt_tot
    );
    assert!(fwd_3 < 0.02 && contra_3 < 0.02 && (fwd_3 - contra_3).abs() < 1e-12);
    assert!(conv_fallacy > 1.0 && inv_fallacy > 1.0 && (conv_fallacy - inv_fallacy).abs() < 1e-12);
    assert!(contra_empty < 0.02 && coexist > 1.0);
    assert!(dm_cos > 0.995);
    assert!(ces_wet.iter().any(|c| c == "洒水车"));
    assert!(ok_0bit && cnt_ok == cnt_tot && cnt_tot >= 1);
}

// ============================================================================
// V2-ACC-9: Zero-Dilution Unit-Sphere `SparsePolarityGate` Gradient & Invariance
// ============================================================================
#[test]
fn v2_acc9_sparse_polarity_gate_gradient_and_zero_dilution() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-9] 单位球稀疏ReLU²极性门: 解析梯度验证 + 20倍无关词零稀释不变性");
    println!("===========================================================================");

    let mut rng = Rng64::new(9901);
    let orth = rng.orthogonal_prototypes(30);

    // Build 3 minimal pairs (shared neutral contexts `0..4`, distinct negation pulses `10,11,12`)
    let pairs: Vec<(ClausePolarityFeatures, ClausePolarityFeatures)> = (0..3)
        .map(|k| {
            let pos = ClausePolarityFeatures {
                tok_states: vec![orth[k], orth[k + 3]],
                chr_states: vec![orth[k], orth[k + 4]],
            };
            let neg = ClausePolarityFeatures {
                tok_states: vec![orth[k], orth[10 + k], orth[k + 3]],
                chr_states: vec![orth[k], orth[15 + k], orth[k + 4]],
            };
            (pos, neg)
        })
        .collect();

    // 1. Exact analytical gradient verification through `smooth_unit64_bwd` (`eps = 1e-6`)
    let mut gate_chk = SparsePolarityGate::new(9902);
    gate_chk.w_tok = vec![rng.unit_vec64(), rng.unit_vec64()];
    gate_chk.w_chr = vec![rng.unit_vec64(), rng.unit_vec64()];
    gate_chk.tau_tok = 0.05; // keep active so gradients are non-zero everywhere for FD audit!
    gate_chk.tau_chr = 0.05;
    let samples_chk = vec![
        (pairs[0].0.clone(), false),
        (pairs[0].1.clone(), true),
        (pairs[1].0.clone(), false),
        (pairs[1].1.clone(), true),
    ];
    let (_, g) = gate_chk.loss_and_grad(&samples_chk, 0.20);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_mag = 0.0f64;
    macro_rules! chk_scalar {
        ($field:expr, $ana:expr) => {{
            let old = $field;
            $field = old + eps;
            let lp = gate_chk.loss_and_grad(&samples_chk, 0.20).0;
            $field = old - eps;
            let lm = gate_chk.loss_and_grad(&samples_chk, 0.20).0;
            $field = old;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - $ana).abs());
            max_mag = max_mag.max($ana.abs());
        }};
    }
    chk_scalar!(gate_chk.tau_tok, g.tau_tok);
    chk_scalar!(gate_chk.tau_chr, g.tau_chr);
    for k in 0..2 {
        for d in [0usize, 13, 37, 61] {
            chk_scalar!(gate_chk.w_tok[k][d], g.w_tok[k][d]);
            chk_scalar!(gate_chk.w_chr[k][d], g.w_chr[k][d]);
        }
    }
    println!("  SparsePolarityGate 解析梯度: max_err={:.3e} (max|g|={:.3e})", max_err, max_mag);
    assert!(max_err < 1e-8 && max_mag > 1e-2);

    // 2. Fit strictly from minimal pairs + verify ZERO dilution even with 20 unseen orthogonal neutral tokens!
    let mut gate = SparsePolarityGate::new(9903);
    gate.fit_from_minimal_pairs(&pairs, &[], 180, 0.08);
    gate.freeze();
    assert!(gate.verify_frozen_0bit());

    // Unseen neutral clause with 20 completely unseen random orthogonal tokens: MUST stay strictly `0.0000`!
    let unseen_neutrals: Vec<Vec64> = (20..30)
        .map(|i| orth[i])
        .chain((0..10).map(|_| rng.unit_vec64()))
        .collect();
    let long_pos = ClausePolarityFeatures {
        tok_states: unseen_neutrals.clone(),
        chr_states: unseen_neutrals.clone(),
    };
    let short_neg = ClausePolarityFeatures {
        tok_states: vec![orth[10]],
        chr_states: vec![orth[15]],
    };
    let mut long_neg_toks = unseen_neutrals.clone();
    long_neg_toks.push(orth[10]);
    let mut long_neg_chrs = unseen_neutrals;
    long_neg_chrs.push(orth[15]);
    let long_neg = ClausePolarityFeatures {
        tok_states: long_neg_toks,
        chr_states: long_neg_chrs,
    };

    let (_, _, e_pos_20) = gate.negation_energy(&long_pos);
    let (_, _, e_neg_1) = gate.negation_energy(&short_neg);
    let (_, _, e_neg_21) = gate.negation_energy(&long_neg);
    println!(
        "  20个未见无关词正句 E_neg={:.6} | 1词负句 E_neg={:.4} vs 夹20个无关词负句 E_neg={:.4} (零稀释差={:.6})",
        e_pos_20, e_neg_1, e_neg_21, (e_neg_21 - e_neg_1).abs()
    );
    assert!(e_pos_20 == 0.0, "20 unseen neutral vectors must output exact 0.0!");
    assert!(e_neg_1 > 0.35 && (e_neg_21 - e_neg_1).abs() < 1e-12, "Adding 20 neutral tokens must NOT dilute 1 negation pulse!");
}

// ============================================================================
// V2-ACC-10: Ephemeral `(8K)×(8K)` (`128×128`) Block Scratchpad + `beam=3` Fast/Slow Solver
// ============================================================================
#[test]
fn v2_acc10_ephemeral_128_scratchpad_beam3_fast_slow_and_release() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-10] 临时128×128分块正交草稿板 + beam=3快慢思考切换 + 256×压缩释放");
    println!("===========================================================================");

    let mut rng = Rng64::new(10010);
    let protos = rng.orthogonal_prototypes(18);
    let alpha = 0.35;
    let perturb = |base: &Vec64, scale: f64, r: &mut Rng64| -> Vec64 {
        let n = r.unit_vec64();
        let mut out = [0.0; D];
        for i in 0..D {
            out[i] = base[i] + scale * n[i];
        }
        normalize64(&out)
    };

    let mut v2 = HermitCrabV2::new(&["己", "因果"], "己", 10020);
    assert_eq!(v2.dual_speed_solver.fast_beam_width, 3);
    let rid = v2.add_projector_logic_room(
        "守卫房",
        &[("违约".to_string(), "停摆".to_string())],
        10021,
    );
    let pi_fact = v2.logic_rooms[rid].1.proj("违约").unwrap();
    let pi_neg = negate_proj(&pi_fact);

    // 1. Cold 16-node problem (`128×128`): 3-hop optimal vs 5-hop detour vs 2-hop `I-Π` contradiction trap
    let mut guards_a = vec![None; 16];
    guards_a[4] = Some((pi_fact, pi_neg));
    let prob_a = MultiRoomProblem {
        name: "冷启动16槽".to_string(),
        node_names: (0..16).map(|i| format!("N{}", i)).collect(),
        contradiction_guards: guards_a,
        edges: vec![
            ScratchEdge::from_bridge_sig(0, 1, protos[0], alpha, false),
            ScratchEdge::from_bridge_sig(1, 6, protos[1], alpha, true),
            ScratchEdge::from_bridge_sig(6, 11, protos[2], alpha, true),
            // 5-hop detour
            ScratchEdge::from_bridge_sig(0, 2, protos[3], alpha, false),
            ScratchEdge::from_bridge_sig(2, 3, protos[4], alpha, false),
            ScratchEdge::from_bridge_sig(3, 7, protos[5], alpha, true),
            ScratchEdge::from_bridge_sig(7, 8, protos[6], alpha, false),
            ScratchEdge::from_bridge_sig(8, 11, protos[7], alpha, true),
            // Shorter 2-hop contradiction trap (MUST be pruned!)
            ScratchEdge::from_bridge_sig(0, 4, protos[8], alpha, false),
            ScratchEdge::from_bridge_sig(4, 11, protos[9], alpha, true),
            // Dead-end drifts
            ScratchEdge::from_bridge_sig(1, 12, protos[10], alpha, true),
            ScratchEdge::from_bridge_sig(6, 13, protos[11], alpha, true),
        ],
        start: 0,
        goal: 11,
    };
    let out_a = v2.dual_speed_solver.solve_problem(&prob_a, 0.70, 0.70, 6);
    let rep_a = out_a.slow_detail.as_ref().unwrap();
    assert!(out_a.solved && out_a.escalated_to_scratchpad);
    assert_eq!(out_a.peak_scratch_floats, 16_384);
    assert_eq!(out_a.live_scratch_floats_after, 0);
    assert_eq!(v2.dual_speed_solver.live_scratchpad_floats(), 0);
    assert_eq!(v2.dual_speed_solver.permanent_eq_floats(), 64);
    assert_eq!(rep_a.cross_slot_leakage, 0.0);
    assert_eq!(out_a.path, vec![0, 1, 6, 11]);
    assert_eq!(rep_a.all_valid_count, 2);

    // 2. Fast-path `beam=3` stress test: TWO higher-scoring local decoys on hop 2 (`0.02` & `0.05` noise)
    //    temporarily beat the true hop (`0.22` noise) — `beam=1` & `beam=2` would BOTH fail, while `beam=3`
    //    carries the true hop to the end-to-end `8×8` equation arbiter with ZERO `128×128` allocations!
    let prob_b = MultiRoomProblem {
        name: "双诱饵beam=3新域16槽".to_string(),
        node_names: (0..16).map(|i| format!("M{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: vec![
            ScratchEdge::from_bridge_sig(0, 3, perturb(&protos[0], 0.08, &mut rng), alpha, false),
            // Two local dead-end decoys at hop 2 with HIGHER single-hop similarity than the true hop!
            ScratchEdge::from_bridge_sig(3, 5, perturb(&protos[1], 0.02, &mut rng), alpha, true),
            ScratchEdge::from_bridge_sig(3, 7, perturb(&protos[1], 0.05, &mut rng), alpha, true),
            ScratchEdge::from_bridge_sig(5, 12, protos[14], alpha, true), // dead end 1
            ScratchEdge::from_bridge_sig(7, 13, protos[15], alpha, true), // dead end 2
            // True 3rd-ranked local hop 2 -> reaches goal 14 & passes global `8×8` equation check!
            ScratchEdge::from_bridge_sig(3, 9, perturb(&protos[1], 0.22, &mut rng), alpha, true),
            ScratchEdge::from_bridge_sig(9, 14, perturb(&protos[2], 0.08, &mut rng), alpha, true),
        ],
        start: 0,
        goal: 14,
    };
    let out_b = v2.dual_speed_solver.solve_problem(&prob_b, 0.70, 0.70, 6);
    assert!(out_b.solved && out_b.used_fast_shortcut == Some(0) && !out_b.escalated_to_scratchpad);
    assert_eq!(out_b.peak_scratch_floats, 0);
    assert_eq!(out_b.path, vec![0, 3, 9, 14]);

    // 3. Impossible contradiction problem -> rejects shortcuts -> escalates -> honest abstention `∅` -> release 0!
    let mut guards_c = vec![None; 16];
    guards_c[6] = Some((pi_fact, pi_neg));
    let prob_c = MultiRoomProblem {
        name: "必经矛盾无解题".to_string(),
        node_names: (0..16).map(|i| format!("X{}", i)).collect(),
        contradiction_guards: guards_c,
        edges: vec![
            ScratchEdge::from_bridge_sig(0, 1, protos[0], alpha, false),
            ScratchEdge::from_bridge_sig(1, 6, protos[1], alpha, true),
            ScratchEdge::from_bridge_sig(6, 11, protos[2], alpha, true),
        ],
        start: 0,
        goal: 11,
    };
    let out_c = v2.dual_speed_solver.solve_problem(&prob_c, 0.70, 0.70, 6);
    println!(
        "  冷启动128×128: 峰值={} → 释后={} | 永久={} (256×压缩) | 跨槽串扰={:.6} | 同解择优={:?}",
        out_a.peak_scratch_floats, out_a.live_scratch_floats_after,
        v2.dual_speed_solver.permanent_eq_floats(), rep_a.cross_slot_leakage, out_a.path
    );
    println!(
        "  beam=3双诱饵快思考: 命中={:?}, 开128×128={}, 方程cos={:.4}, MACs={} (较稠密省{:.0}×) | 矛盾拒答={} (释后={})",
        out_b.used_fast_shortcut, out_b.escalated_to_scratchpad, out_b.eq_cos, out_b.total_macs,
        (out_b.dense_baseline_macs as f64) / (out_b.total_macs.max(1) as f64), !out_c.solved, out_c.live_scratch_floats_after
    );
    assert!(!out_c.solved && out_c.escalated_to_scratchpad && out_c.live_scratch_floats_after == 0);
}

// ============================================================================
// V2-ACC-11: Bit-Exact `HCV2` Binary Persistence & `0-bit` Cold-Reload Audit
// ============================================================================
#[test]
fn v2_acc11_bit_exact_persistence_save_and_cold_reload() {
    println!("\n===========================================================================");
    println!("  [V2-ACC-11] HCV2 位级无损持久化落盘与冷加载 0-bit 校验和审计");
    println!("===========================================================================");

    let mut wc = WholeSentenceConverter::new(11001);
    let mut cc = WholeSentenceConverter::new(11002);
    let s1 = wc.encode_clause_mut(&["刘邦", "封赏", "韩信", "大将军"]);
    let s2 = wc.encode_clause_mut(&["韩信", "平定", "齐地", "重兵"]);
    let c1 = cc.encode_clause_mut(&["刘", "邦", "封", "韩", "信"]);
    wc.train_corpus(&[s1, s2], 4, 0.02, 0.15, 2, 0.0, 0.8);
    cc.train_corpus(&[c1], 4, 0.02, 0.15, 2, 0.0, 0.8);
    wc.freeze();
    cc.freeze();

    let mut sh0 = DecoupledBridgeQK64::new(11003);
    sh0.freeze();
    let mut sh1 = sh0.spawn_child_inheriting_frame();
    sh1.freeze();
    let mut pb = DecoupledBridgeQK64::new(11004);
    pb.freeze();
    let mut pg = SparsePolarityGate::new(11005);
    pg.freeze();
    let rm = ProjectorLogicRoom::from_extracted_edges(
        &[("暴雨".to_string(), "下雨".to_string()), ("下雨".to_string(), "地湿".to_string())],
        11006,
    );

    let mut rng = Rng64::new(11007);
    let ckpt = V2FormalCheckpoint {
        version: HCV2_FORMAT_VERSION,
        run_id: "acc11_smoke".to_string(),
        profile: "test".to_string(),
        seed: 11000,
        total_sentences_trained: 2,
        wave_boundaries: vec![("wave1".to_string(), 2)],
        word_conv_role: wc,
        char_conv_role: cc,
        role_shells: vec![sh0, sh1],
        role_shell_mu: vec![rng.unit_vec64(), rng.unit_vec64()],
        pol_bridge: pb,
        pol_gate: pg,
        r_imp_proto: rng.unit_vec64(),
        r_bg_proto: rng.unit_vec64(),
        logic_rooms: vec![("天气房".to_string(), rm)],
        shortcuts: Vec::new(),
    };
    let before = ckpt.audit_0bit();
    assert!(before.all_ok);

    let tmp_file = std::env::temp_dir().join("hermitcrab_v2_acc11_test.hcv2");
    let bytes = ckpt.save_to_file(&tmp_file).expect("save_to_file must succeed");
    let loaded = V2FormalCheckpoint::load_from_file(&tmp_file).expect("cold reload must verify 0-bit");
    let _ = std::fs::remove_file(&tmp_file);

    let after = loaded.audit_0bit();
    println!(
        "  落盘体积={:.1} KB | 冷加载0-bit全过={} | 词底座={:#x}=={:#x} | 壳数={} ({:#x}=={:#x})",
        (bytes as f64) / 1024.0,
        after.all_ok,
        before.word_conv_ck,
        after.word_conv_ck,
        after.shell_cks.len(),
        before.shell_cks[0],
        after.shell_cks[0]
    );
    assert!(after.all_ok);
    assert_eq!(before.word_conv_ck, after.word_conv_ck);
    assert_eq!(before.char_conv_ck, after.char_conv_ck);
    assert_eq!(before.shell_cks, after.shell_cks);
    assert_eq!(before.pol_bridge_ck, after.pol_bridge_ck);
    assert_eq!(before.pol_gate_ck, after.pol_gate_ck);
    assert_eq!(before.room_cks, after.room_cks);
}
