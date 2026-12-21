//! HermitCrab V2 Structural Acceptance Test Suite (`V2-ACC-1` .. `V2-ACC-13`).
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
//!   - `V2-ACC-12`: Fused Ephemeral `64×64` (4,096D) Bilateral Clamped Relay + 2-Beam Gram-Schmidt
//!       In-Table Orthogonal Spotlight + `8×8` `GL(8)` Tree Crystallizer (`ClampedRelay4096`):
//!       exact `< 1e-8` gradients on both spotlight & fused-bridge paths, long-sentence spotlight
//!       rescue, bidirectional meet-in-the-middle bridge pinpoint, end-to-end `HermitCrabV2` fusion
//!       (`live_table_floats == 0`), reversible `GL(8)` shell peeling (`cos > 0.999999`), and `0-bit` freeze!
//!   - `V2-ACC-13`: Backward Gap-Driven Clue Recovery (`q_gap -> Frozen Z_0 (⊥ Pass 1) + Hippocampus`):
//!       exact `< 1e-8` gradients through `W_gap` + orthogonal-complement spotlight + non-amplifying
//!       `soft_cap4096` + `GL(8)` composition, strict `u_l ⊥ Pass 1` orthogonality, Present vs Absent
//!       energy separation (honest `∅` abstention), and end-to-end `HermitCrabV2::recover_logic_gap_from_hippocampus`
//!       on real Chinese multi-paragraph foreshadowing (including final-position `海拔缺氧`) + mystery trap `∅`!

use hermitcrab_rs::v2::converter::NUM_DIRS;
use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, dot64, mat8_cos, mat8_inv, mat8_mul, norm8, normalize64, Rng64, Vec64,
    D,
};
use hermitcrab_rs::v2::{
    intersect_proj, negate_proj, union_proj, ClampedRelay4096, ClampedRelayConfig,
    ClausePolarityFeatures, DecoupledBridgeQK64, DualTrackNarrativeTracker, HermitCrabV2,
    HierarchicalFoldingEngine, Hippocampus, HippocampusV2, HippocampusV2Config, InnerAlgebra8,
    InverseFamily, MultiRoomProblem,
    OuterBlockPool, ProjectorLogicRoom, SaturationShellPool, ScratchEdge, SparsePolarityGate,
    Spotlight64, TwoLayerCausalEngine, V2FormalCheckpoint, WholeSentenceConverter,
    BRIDGE_REL_BUCKETS, HCV2_FORMAT_VERSION,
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

    let mut cr = ClampedRelay4096::default_fused(11008);
    cr.freeze();
    let mut hb_cfg = HippocampusV2Config::default();
    hb_cfg.encoder_cfg.seed = 11009;
    let mut hb = HippocampusV2::new(hb_cfg);
    hb.train_foundation(
        &[
            "刘邦封韩信为齐王。".to_string(),
            "刘邦封彭越为梁王。".to_string(),
            "萧何推荐韩信为大将。".to_string(),
        ],
        2,
    );
    hb.freeze_surface_recall();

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
        clamped_relay: Some(cr),
        hippo_bert: Some(hb),
    };
    let before = ckpt.audit_0bit();
    assert!(before.all_ok);

    let tmp_file = std::env::temp_dir().join("hermitcrab_v2_acc11_test.hcv2");
    let bytes = ckpt.save_to_file(&tmp_file).expect("save_to_file must succeed");
    let loaded = V2FormalCheckpoint::load_from_file(&tmp_file).expect("cold reload must verify 0-bit");
    let _ = std::fs::remove_file(&tmp_file);

    let after = loaded.audit_0bit();
    println!(
        "  落盘体积={:.1} KB | 冷加载0-bit全过={} | 词底座={:#x}=={:#x} | 壳数={} ({:#x}=={:#x}) | 夹逼={:?} | 海马体={:?}",
        (bytes as f64) / 1024.0,
        after.all_ok,
        before.word_conv_ck,
        after.word_conv_ck,
        after.shell_cks.len(),
        before.shell_cks[0],
        after.shell_cks[0],
        after.clamped_relay_ck,
        after.hippo_bert_ck
    );
    assert!(after.all_ok);
    assert_eq!(before.word_conv_ck, after.word_conv_ck);
    assert_eq!(before.char_conv_ck, after.char_conv_ck);
    assert_eq!(before.shell_cks, after.shell_cks);
    assert_eq!(before.pol_bridge_ck, after.pol_bridge_ck);
    assert_eq!(before.pol_gate_ck, after.pol_gate_ck);
    assert_eq!(before.room_cks, after.room_cks);
    assert_eq!(before.clamped_relay_ck, after.clamped_relay_ck);
    assert_eq!(before.hippo_bert_ck, after.hippo_bert_ck);

    // Boot a live HermitCrabV2 directly from the cold-loaded HCV2 v2 checkpoint & verify unified QA!
    let live = HermitCrabV2::from_checkpoint(loaded);
    let q_ok = live.answer_question("刘邦封韩信为齐王", 3);
    assert_eq!(q_ok.kind, hermitcrab_rs::v2::QaResolutionKind::HippocampusVerbatim);
    let q_swap = live.answer_question("韩信封刘邦为齐王", 3);
    assert_eq!(q_swap.kind, hermitcrab_rs::v2::QaResolutionKind::OrderConflictRejected);
    let q_logic = live.answer_question("如果出现暴雨，是否会地湿？", 3);
    assert_eq!(q_logic.kind, hermitcrab_rs::v2::QaResolutionKind::LogicMultiHopVerified);
    assert!(q_logic.trace.logic_violation.unwrap_or(1.0) < 0.08);
    let q_abs = live.answer_question("火星探测器今天发回了什么照片？", 3);
    assert_eq!(q_abs.kind, hermitcrab_rs::v2::QaResolutionKind::AbstainedEmpty);
}

#[test]
fn v2_acc12_clamped_4096d_spotlight_fusion_and_8x8_tree_nesting() {
    println!("\n=== V2-ACC-12: Fused 4096D Clamped Relay + Orthogonal Spotlight + 8×8 GL(8) Tree Nesting ===");
    let t0 = Instant::now();

    // ------------------------------------------------------------------------
    // Part A: Exact central finite-difference gradient verification (< 1e-8)
    //         on BOTH Path A (Spotlight + Crystallize) and Path B (Fused Bridge)
    // ------------------------------------------------------------------------
    let mut rng = Rng64::new(12001);
    let ys_fd: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let q_read = rng.unit_vec64();
    let target = rng.unit_vec64();
    let negs: Vec<Vec64> = (0..3).map(|_| rng.unit_vec64()).collect();
    let eps = 3e-7;

    // A1: Path A spotlight readout (q_spot = None -> exercises self.q_event + Gram-Schmidt spotlight!)
    let mut m_spot = ClampedRelay4096::new(
        12002,
        ClampedRelayConfig {
            use_spotlight: true,
            init_tau: 0.005,
            ..ClampedRelayConfig::default()
        },
    );
    let (_, g_spot) =
        m_spot.spotlight_readout_loss_and_grad(&ys_fd, None, &q_read, true, &target, &negs);
    let mut max_err_spot = 0.0f64;
    let mut max_g_spot = 0.0f64;

    macro_rules! check_fd_spot_read {
        ($field:ident, $gfield:ident, $idxs:expr) => {
            for &idx in &$idxs {
                let orig = m_spot.$field[idx];
                m_spot.$field[idx] = orig + eps;
                let lp = m_spot
                    .spotlight_readout_loss_and_grad(&ys_fd, None, &q_read, true, &target, &negs)
                    .0;
                m_spot.$field[idx] = orig - eps;
                let lm = m_spot
                    .spotlight_readout_loss_and_grad(&ys_fd, None, &q_read, true, &target, &negs)
                    .0;
                m_spot.$field[idx] = orig;
                let num = (lp - lm) / (2.0 * eps);
                let ana = g_spot.$gfield[idx];
                max_err_spot = max_err_spot.max((num - ana).abs());
                max_g_spot = max_g_spot.max(ana.abs());
            }
        };
    }
    check_fd_spot_read!(bos, bos, [0, 17, 63]);
    check_fd_spot_read!(q_event, q_event, [3, 29, 58]);
    check_fd_spot_read!(l1, l1, [5, 777, 3011]);
    check_fd_spot_read!(r1, r1, [19, 1402, 3890]);
    check_fd_spot_read!(l2, l2, [11, 1024, 2999]);
    check_fd_spot_read!(r2, r2, [23, 2048, 4001]);
    for which in 0..2 {
        let orig = if which == 0 { m_spot.tau1 } else { m_spot.tau2 };
        if which == 0 {
            m_spot.tau1 = orig + eps;
        } else {
            m_spot.tau2 = orig + eps;
        }
        let lp = m_spot
            .spotlight_readout_loss_and_grad(&ys_fd, None, &q_read, true, &target, &negs)
            .0;
        if which == 0 {
            m_spot.tau1 = orig - eps;
        } else {
            m_spot.tau2 = orig - eps;
        }
        let lm = m_spot
            .spotlight_readout_loss_and_grad(&ys_fd, None, &q_read, true, &target, &negs)
            .0;
        if which == 0 {
            m_spot.tau1 = orig;
        } else {
            m_spot.tau2 = orig;
        }
        let num = (lp - lm) / (2.0 * eps);
        let ana = if which == 0 { g_spot.tau1 } else { g_spot.tau2 };
        max_err_spot = max_err_spot.max((num - ana).abs());
        max_g_spot = max_g_spot.max(ana.abs());
    }

    // Also verify P8 & Q8 gradients on spotlight_crystallize_loss_and_grad
    let (_, g_crys) = m_spot.spotlight_crystallize_loss_and_grad(&ys_fd, None, &target);
    let mut max_err_crys = 0.0f64;
    for &idx in &[0usize, 137, 509] {
        let orig_p = m_spot.p8[idx];
        m_spot.p8[idx] = orig_p + eps;
        let lp = m_spot.spotlight_crystallize_loss_and_grad(&ys_fd, None, &target).0;
        m_spot.p8[idx] = orig_p - eps;
        let lm = m_spot.spotlight_crystallize_loss_and_grad(&ys_fd, None, &target).0;
        m_spot.p8[idx] = orig_p;
        max_err_crys = max_err_crys.max(((lp - lm) / (2.0 * eps) - g_crys.p8[idx]).abs());

        let orig_q = m_spot.q8[idx];
        m_spot.q8[idx] = orig_q + eps;
        let lp = m_spot.spotlight_crystallize_loss_and_grad(&ys_fd, None, &target).0;
        m_spot.q8[idx] = orig_q - eps;
        let lm = m_spot.spotlight_crystallize_loss_and_grad(&ys_fd, None, &target).0;
        m_spot.q8[idx] = orig_q;
        max_err_crys = max_err_crys.max(((lp - lm) / (2.0 * eps) - g_crys.q8[idx]).abs());
    }

    // A2: Path B fused QK-gated bridge gradient check
    let mut m_br = ClampedRelay4096::default_fused(12003);
    let token_w = vec![0.45, 0.0, 0.90, 0.65, 0.0, 0.35];
    let (_, g_br) = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs);
    let mut max_err_br = 0.0f64;
    let mut max_g_br = 0.0f64;

    macro_rules! check_fd_br {
        ($field:ident, $gfield:ident, $idxs:expr) => {
            for &idx in &$idxs {
                let orig = m_br.$field[idx];
                m_br.$field[idx] = orig + eps;
                let lp = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs).0;
                m_br.$field[idx] = orig - eps;
                let lm = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs).0;
                m_br.$field[idx] = orig;
                let num = (lp - lm) / (2.0 * eps);
                let ana = g_br.$gfield[idx];
                max_err_br = max_err_br.max((num - ana).abs());
                max_g_br = max_g_br.max(ana.abs());
            }
        };
    }
    check_fd_br!(bos, bos, [1, 31]);
    check_fd_br!(l1, l1, [9, 1700]);
    check_fd_br!(r1, r1, [14, 2500]);
    check_fd_br!(l2, l2, [7, 1900]);
    check_fd_br!(r2, r2, [21, 3300]);
    check_fd_br!(p8, p8, [2, 260]);
    check_fd_br!(q8, q8, [5, 410]);
    check_fd_br!(w_src, w_src, [13, 1234]);
    for r in [0usize, 1, 3] {
        let orig = m_br.v_reg[r][7];
        m_br.v_reg[r][7] = orig + eps;
        let lp = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs).0;
        m_br.v_reg[r][7] = orig - eps;
        let lm = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs).0;
        m_br.v_reg[r][7] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = g_br.v_reg[r][7];
        max_err_br = max_err_br.max((num - ana).abs());
        max_g_br = max_g_br.max(ana.abs());
    }
    {
        let orig = m_br.v_dir[0][11];
        m_br.v_dir[0][11] = orig + eps;
        let lp = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs).0;
        m_br.v_dir[0][11] = orig - eps;
        let lm = m_br.bridge_loss_and_grad(&ys_fd, &token_w, 1, 4, &negs).0;
        m_br.v_dir[0][11] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = g_br.v_dir[0][11];
        max_err_br = max_err_br.max((num - ana).abs());
        max_g_br = max_g_br.max(ana.abs());
    }

    println!(
        "  [Part A · 梯度体检] Spotlight max_err={:.3e} (|g|={:.3e}) | Crystallize max_err={:.3e} | FusedBridge max_err={:.3e} (|g|={:.3e})",
        max_err_spot, max_g_spot, max_err_crys, max_err_br, max_g_br
    );
    assert!(max_err_spot < 1e-8, "Spotlight grad mismatch: {}", max_err_spot);
    assert!(max_err_crys < 1e-8, "Crystallize grad mismatch: {}", max_err_crys);
    assert!(max_err_br < 1e-8, "Fused bridge grad mismatch: {}", max_err_br);
    assert!(max_g_spot > 1e-4 && max_g_br > 1e-4);

    // ------------------------------------------------------------------------
    // Part B: Long-Sentence Orthogonal Spotlight Rescue + Bidirectional Meet
    // ------------------------------------------------------------------------
    let protos = rng.orthogonal_prototypes(48);
    let q_narrator = protos[0];
    let v_bridge = protos[1];
    let q_target = protos[2];
    let v_filler_base = &protos[8..44];

    // Bidirectional meet-in-the-middle on a noisy 2-hop sequence:
    //   [fillers..., narrator(q1), bridge(story), target(q2), fillers...]
    let mut seq_meet = Vec::new();
    for f in &v_filler_base[0..6] {
        seq_meet.push(*f);
    }
    seq_meet.push(q_narrator);
    let bridge_pos = seq_meet.len();
    seq_meet.push(v_bridge);
    seq_meet.push(q_target);
    for f in &v_filler_base[6..12] {
        seq_meet.push(*f);
    }
    let meet_relay = ClampedRelay4096::default_fused(12004);
    let (best_meet_idx, best_meet_score, all_meet_scores) =
        meet_relay.score_bidirectional_meet(&seq_meet, &q_narrator, &q_target);
    let max_filler_meet = all_meet_scores
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != bridge_pos && i != bridge_pos - 1 && i != bridge_pos + 1)
        .map(|(_, &s)| s)
        .fold(0.0f64, f64::max);
    println!(
        "  [Part B1 · 双向夹逼会师] bridge_pos={} -> top1={} | score={:.4} vs max_filler={:.4}",
        bridge_pos, best_meet_idx, best_meet_score, max_filler_meet
    );
    assert_eq!(best_meet_idx, bridge_pos, "Bidirectional meet must pinpoint the 2-hop bridge token");
    assert!(best_meet_score > max_filler_meet * 3.0);

    // Long-sentence (34 tokens) orthogonal spotlight vs blind global S^{4095}
    let mut relay_spot = ClampedRelay4096::new(
        12005,
        ClampedRelayConfig {
            use_spotlight: true,
            ..ClampedRelayConfig::default()
        },
    );
    let mut relay_blind = ClampedRelay4096::new(
        12005,
        ClampedRelayConfig {
            use_spotlight: false,
            ..ClampedRelayConfig::default()
        },
    );
    // 4 short training patterns (6 tokens each), then zero-shot test on 34-token noisy sentence!
    let pairs = [
        (protos[0], protos[4]),
        (protos[1], protos[5]),
        (protos[2], protos[6]),
        (protos[3], protos[7]),
    ];
    for step in 0..80 {
        let pi = step % pairs.len();
        let (q_i, t_i) = pairs[pi];
        let mut short_seq = vec![
            v_filler_base[step % 10],
            v_filler_base[(step + 3) % 10],
            q_i,
            t_i,
            v_filler_base[(step + 7) % 10],
            v_filler_base[(step + 9) % 10],
        ];
        let neg_pair: Vec<Vec64> = pairs
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != pi)
            .map(|(_, &(_, tj))| tj)
            .collect();
        let (_, gs) = relay_spot.spotlight_readout_loss_and_grad(
            &short_seq,
            Some(&q_i),
            &q_i,
            true,
            &t_i,
            &neg_pair,
        );
        relay_spot.apply_grad(&gs, 0.015);
        let (_, gb) = relay_blind.spotlight_readout_loss_and_grad(
            &short_seq,
            Some(&q_i),
            &q_i,
            true,
            &t_i,
            &neg_pair,
        );
        relay_blind.apply_grad(&gb, 0.015);
        short_seq.clear();
    }
    let mut spot_hits = 0usize;
    let mut blind_hits = 0usize;
    let mut spot_cos_sum = 0.0;
    let mut blind_cos_sum = 0.0;
    for (pi, &(q_i, t_i)) in pairs.iter().enumerate() {
        let mut long_seq = Vec::with_capacity(34);
        for f in &v_filler_base[0..16] {
            long_seq.push(*f);
        }
        long_seq.push(q_i);
        long_seq.push(t_i);
        for f in &v_filler_base[16..32] {
            long_seq.push(*f);
        }
        let cs = relay_spot.forward_spotlight_table(&long_seq, Some(&q_i));
        let vs = normalize64(&cs.readout(&q_i, true));
        let best_s = pairs
            .iter()
            .enumerate()
            .max_by(|a, b| cos64(&vs, &a.1 .1).partial_cmp(&cos64(&vs, &b.1 .1)).unwrap())
            .unwrap()
            .0;
        if best_s == pi {
            spot_hits += 1;
        }
        spot_cos_sum += cos64(&vs, &t_i);

        let cb = relay_blind.forward_spotlight_table(&long_seq, Some(&q_i));
        let vb = normalize64(&cb.readout(&q_i, true));
        let best_b = pairs
            .iter()
            .enumerate()
            .max_by(|a, b| cos64(&vb, &a.1 .1).partial_cmp(&cos64(&vb, &b.1 .1)).unwrap())
            .unwrap()
            .0;
        if best_b == pi {
            blind_hits += 1;
        }
        blind_cos_sum += cos64(&vb, &t_i);
    }
    let spot_cos = spot_cos_sum / pairs.len() as f64;
    let blind_cos = blind_cos_sum / pairs.len() as f64;
    println!(
        "  [Part B2 · 34词长句抗衰减] OrthogonalSpotlight={}/{} (cos={:+.4}) vs BlindGlobal={}/{} (cos={:+.4})",
        spot_hits,
        pairs.len(),
        spot_cos,
        blind_hits,
        pairs.len(),
        blind_cos
    );
    assert_eq!(spot_hits, pairs.len(), "Spotlight must achieve 4/4 on 34-token zero-shot long sentences");
    assert!(spot_cos > 0.65 && spot_cos > blind_cos);

    // ------------------------------------------------------------------------
    // Part C: End-to-End HermitCrabV2 Mainline Fusion + 8×8 GL(8) Reversible
    //         Tree Shell-Peeling + 0-bit Freeze Audit
    // ------------------------------------------------------------------------
    let mut v2 = HermitCrabV2::new(&["己", "封赏", "平定", "否认"], "己", 12010);
    let corpus = [
        &["刘邦", "封赏", "韩信", "为", "齐王"][..],
        &["张良", "辅助", "刘邦", "定", "关中"][..],
        &["老王", "否认", "李四", "支持", "韩信"][..],
        &["韩信", "平定", "齐地", "立下", "大功"][..],
    ];
    let encoded: Vec<Vec<usize>> = corpus
        .iter()
        .map(|s| v2.converter.encode_clause_mut(s))
        .collect();
    v2.converter.train_corpus(&encoded, 6, 0.02, 0.15, 2, 0.0, 0.8);
    v2.converter.freeze();

    let ys_list: Vec<Vec<Vec64>> = corpus
        .iter()
        .map(|s| {
            let owned: Vec<String> = s.iter().map(|w| (*w).to_string()).collect();
            v2.converter.convert_clause_strings(&owned)
        })
        .collect();

    // Train Stage 1 (`DecoupledBridgeQK64`) briefly, then train Stage 2 (`ClampedRelay4096`)
    // via its exact dual-anchor QK gate (`dual_anchor_qk_weights`).
    let neg_pool: Vec<Vec64> = ys_list.iter().flatten().copied().collect();
    let ones5 = vec![1.0; 5];
    for step in 0..12 {
        let si = step % ys_list.len();
        let negs_step = vec![neg_pool[step % neg_pool.len()], neg_pool[(step + 5) % neg_pool.len()]];
        let (_, g) = v2.bridge_pool.active.rotating_bridge_loss_and_grad(
            &ys_list[si],
            &ones5,
            &[2],
            &[vec![0, 4]],
            &[negs_step],
        );
        v2.bridge_pool.active.apply_grad(&g, 0.03, 1e-4);
    }
    v2.bridge_pool.seal_active_shell();

    for step in 0..20 {
        let si = step % ys_list.len();
        let ys = &ys_list[si];
        let token_w = ClampedRelay4096::dual_anchor_qk_weights(
            &v2.bridge_pool.frozen_shells[0],
            ys,
            0,
            2,
            true,
        );
        let negs_step = vec![neg_pool[(step + 3) % neg_pool.len()], neg_pool[(step + 7) % neg_pool.len()]];
        let (_, g) = v2.clamped_relay.bridge_loss_and_grad(ys, &token_w, 0, 2, &negs_step);
        v2.clamped_relay.apply_grad(&g, 0.008);
    }
    v2.clamped_relay.freeze();

    let (all_ok, ok_cnt, frozen_cnt) = v2.audit_0bit_integrity();
    assert!(all_ok && ok_cnt == frozen_cnt && frozen_cnt >= 2);

    // Run unified fused readout (`HermitCrabV2::extract_fused_bridge`) on two clauses
    let shell0 = &v2.bridge_pool.frozen_shells[0];
    let (ro_main_0, ro_clamp_0) = v2.extract_fused_bridge(shell0, &ys_list[0], 0, 2, false, 0.45);
    let (ro_main_2, ro_clamp_2) = v2.extract_fused_bridge(shell0, &ys_list[2], 0, 2, false, 0.45);

    // Ephemeral 4,096D table MUST be dropped to 0 live floats!
    assert_eq!(ro_clamp_0.live_table_floats, 0);
    assert_eq!(ro_clamp_2.live_table_floats, 0);

    // Strictly local-space centered cosine fusion (ZERO cross-space vector addition!)
    let zero_mu = [0.0; D];
    let fused_self = ClampedRelay4096::score_fused_local_cos(
        &ro_main_0,
        &ro_main_0,
        &zero_mu,
        &ro_clamp_0,
        &ro_clamp_0,
        &zero_mu,
        0.5,
        0.5,
    );
    let fused_diff = ClampedRelay4096::score_fused_local_cos(
        &ro_main_0,
        &ro_main_2,
        &zero_mu,
        &ro_clamp_0,
        &ro_clamp_2,
        &zero_mu,
        0.5,
        0.5,
    );
    assert!((fused_self - 1.0).abs() < 1e-6);
    assert!(fused_self > fused_diff);

    // Compose crystallized `8×8` `GL(8)` operators into a 2-layer nested tree:
    //   M_tree = M_outer * M_inner (non-commutative!)
    //   Peel outer shell: M_outer^{-1} * M_tree == M_inner (exact reversible cos > 0.999999!)
    let m_outer = ro_clamp_2.gl8_op;
    let m_inner = ro_clamp_0.gl8_op;
    let m_oi = mat8_mul(&m_outer, &m_inner);
    let m_io = mat8_mul(&m_inner, &m_outer);
    let comm_cos = mat8_cos(&m_oi, &m_io);
    let m_outer_inv = mat8_inv(&m_outer).expect("Crystallized GL(8) operator must be invertible");
    let peeled_inner = mat8_mul(&m_outer_inv, &m_oi);
    let peel_cos = mat8_cos(&peeled_inner, &m_inner);

    println!(
        "  [Part C · 主线融合 + 8×8可逆剥壳] 0-bit={}/{}(ok={}) | live_4096D={} | fused_self={:.4}>diff={:+.4} | noncomm_cos={:.4} | peel_cos={:.6} ({:.2}s)",
        ok_cnt,
        frozen_cnt,
        all_ok,
        ro_clamp_0.live_table_floats,
        fused_self,
        fused_diff,
        comm_cos,
        peel_cos,
        t0.elapsed().as_secs_f64()
    );
    assert!(comm_cos < 0.9999, "Crystallized GL(8) operators must be non-commutative");
    assert!(peel_cos > 0.999999, "Reversible GL(8) shell peeling failed: {}", peel_cos);
}

#[test]
fn v2_acc13_backward_gap_recovery_z0_spotlight_and_hippocampus_loop() {
    println!("\n=== V2-ACC-13: Backward Gap-Driven Clue Recovery (`q_gap -> Frozen Z0 (⊥P1) + Hippocampus`) ===");
    let t0 = Instant::now();

    // 1. Exact central finite-difference gradient check (< 1e-8) on production `gap_recovery_loss_and_grad`
    let mut rng = Rng64::new(13001);
    let mut relay = ClampedRelay4096::new(
        13002,
        ClampedRelayConfig {
            init_tau: 0.005,
            ..ClampedRelayConfig::default()
        },
    );
    let ys_fd: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let p1_l = vec![rng.unit_vec64()];
    let r_gap = rng.unit_vec64();
    let m_p1 = bridge64_to_gl8(&rng.unit_vec64(), 0.45);
    let target_m = bridge64_to_gl8(&rng.unit_vec64(), 0.45);
    let eps = 3e-7;

    let (_, g_pres) =
        relay.gap_recovery_loss_and_grad(&ys_fd, 0.50, &p1_l, &r_gap, &m_p1, &target_m, 0.60, 1.0, false);
    let mut max_err = 0.0f64;
    let mut max_g = 0.0f64;
    macro_rules! check_fd_rec {
        ($field:ident, $gfield:ident, $idxs:expr) => {
            for &idx in &$idxs {
                let orig = relay.$field[idx];
                relay.$field[idx] = orig + eps;
                let lp = relay
                    .gap_recovery_loss_and_grad(&ys_fd, 0.50, &p1_l, &r_gap, &m_p1, &target_m, 0.60, 1.0, false)
                    .0;
                relay.$field[idx] = orig - eps;
                let lm = relay
                    .gap_recovery_loss_and_grad(&ys_fd, 0.50, &p1_l, &r_gap, &m_p1, &target_m, 0.60, 1.0, false)
                    .0;
                relay.$field[idx] = orig;
                let num = (lp - lm) / (2.0 * eps);
                let ana = g_pres.$gfield[idx];
                max_err = max_err.max((num - ana).abs());
                max_g = max_g.max(ana.abs());
            }
        };
    }
    check_fd_rec!(bos, bos, [0, 29]);
    check_fd_rec!(w_gap, w_gap, [0, 513, 2049, 4095]);
    check_fd_rec!(l1, l1, [7, 1300]);
    check_fd_rec!(r1, r1, [11, 2200]);
    check_fd_rec!(l2, l2, [13, 1800]);
    check_fd_rec!(r2, r2, [19, 3100]);

    let (_, g_abs) =
        relay.gap_recovery_loss_and_grad(&ys_fd, 0.50, &p1_l, &r_gap, &m_p1, &target_m, 0.60, 1.0, true);
    let orig = relay.w_gap[777];
    relay.w_gap[777] = orig + eps;
    let lp = relay
        .gap_recovery_loss_and_grad(&ys_fd, 0.50, &p1_l, &r_gap, &m_p1, &target_m, 0.60, 1.0, true)
        .0;
    relay.w_gap[777] = orig - eps;
    let lm = relay
        .gap_recovery_loss_and_grad(&ys_fd, 0.50, &p1_l, &r_gap, &m_p1, &target_m, 0.60, 1.0, true)
        .0;
    relay.w_gap[777] = orig;
    let abs_err = ((lp - lm) / (2.0 * eps) - g_abs.w_gap[777]).abs();
    assert!(max_err < 1e-8 && abs_err < 1e-8 && max_g > 1e-4);

    // 2. Orthogonal-complement (`u_l ⊥ Pass 1`) frozen-Z0 recovery + Present vs Absent separation
    let protos = rng.orthogonal_prototypes(32);
    let main_a = protos[0];
    let main_b = protos[1];
    let clue_k = protos[2];
    let clue_pos = protos[3];
    let clue_neg = protos[4];
    let fillers: Vec<Vec64> = (0..24).map(|_| rng.unit_vec64()).collect();
    let m_main = bridge64_to_gl8(&main_b, 0.45);
    let m_tgt_pos = mat8_mul(&bridge64_to_gl8(&clue_pos, 0.60), &m_main);
    let m_tgt_neg = mat8_mul(&bridge64_to_gl8(&clue_neg, 0.60), &m_main);

    let mut rec_model = ClampedRelay4096::new(
        13003,
        ClampedRelayConfig {
            init_tau: 0.012,
            ..ClampedRelayConfig::default()
        },
    );
    for step in 0..220 {
        let mode = step % 3;
        let mut seq = vec![
            fillers[(step * 5) % 24],
            fillers[(step * 5 + 1) % 24],
            fillers[(step * 5 + 2) % 24],
        ];
        if mode == 0 {
            seq.push(clue_k);
            seq.push(clue_pos);
        } else if mode == 1 {
            seq.push(clue_k);
            seq.push(clue_neg);
        } else {
            seq.push(fillers[(step * 7 + 7) % 24]);
            seq.push(fillers[(step * 7 + 11) % 24]);
        }
        seq.push(fillers[(step * 3 + 13) % 24]);
        seq.push(main_a);
        seq.push(main_b);
        seq.push(fillers[(step * 11 + 15) % 24]);
        seq.push(fillers[(step * 11 + 17) % 24]);
        let fz = rec_model.build_frozen_z0(&seq, 0.50);
        let p1 = rec_model.recover_from_frozen_z0(&fz, &main_a, &[], 1.0);
        let tgt = if mode == 0 { &m_tgt_pos } else { &m_tgt_neg };
        let (_, g) = rec_model.gap_recovery_loss_and_grad(
            &seq,
            0.50,
            &[p1.u_l],
            &clue_k,
            &m_main,
            tgt,
            0.60,
            1.0,
            mode == 2,
        );
        rec_model.apply_grad(&g, 0.012);
    }
    let q_gap = rec_model.encode_gap_query(&clue_k);
    // Test on 30-token sequence with buried clue vs absent-clue trap!
    let mut seq_pres = vec![fillers[0], fillers[1], fillers[2], clue_k, clue_pos];
    for i in 3..20 {
        seq_pres.push(fillers[i]);
    }
    seq_pres.push(main_a);
    seq_pres.push(main_b);
    for i in 20..24 {
        seq_pres.push(fillers[i]);
    }
    let mut seq_abs = seq_pres.clone();
    seq_abs[3] = fillers[18];
    seq_abs[4] = fillers[19];

    let fz_p = rec_model.build_frozen_z0(&seq_pres, 0.50);
    let p1_p = rec_model.recover_from_frozen_z0(&fz_p, &main_a, &[], 1.0);
    let p2_p = rec_model.recover_from_frozen_z0(&fz_p, &q_gap, &[p1_p.u_l], 1.0);
    let orth_err = dot64(&p2_p.u_l, &p1_p.u_l).abs();
    assert!(orth_err < 1e-7);
    assert_eq!(p2_p.live_table_floats, 0);

    let fz_a = rec_model.build_frozen_z0(&seq_abs, 0.50);
    let p1_a = rec_model.recover_from_frozen_z0(&fz_a, &main_a, &[], 1.0);
    let p2_a = rec_model.recover_from_frozen_z0(&fz_a, &q_gap, &[p1_a.u_l], 1.0);
    assert!(
        p2_p.energy > p2_a.energy * 4.0 && cos64(&p2_p.v_cap, &clue_pos) > cos64(&p2_p.v_cap, &clue_neg),
        "Present energy {:.4} must strongly exceed Absent {:.4} and match clue_pos",
        p2_p.energy,
        p2_a.energy
    );

    // 3. End-to-End `HermitCrabV2::recover_logic_gap_from_hippocampus` (final-position `海拔缺氧` + Mystery Trap `∅`!)
    let mut v2 = HermitCrabV2::new(&["己", "引发", "排除"], "己", 13010);
    let room_idx = v2.add_projector_logic_room(
        "医疗逻辑房",
        &[
            ("细菌感染".to_string(), "肺部炎症".to_string()),
            ("肺部炎症".to_string(), "血氧下降".to_string()),
            ("海拔缺氧".to_string(), "血氧下降".to_string()),
        ],
        13011,
    );
    let paras = [
        "门诊 大厅 今天 上午 调试 新 挂号 打印 终端",
        "前天 患者 刚 从 高原 景区 返程 经历 严重 海拔缺氧",
        "药房 核对 常规 生理盐水 与 纱布 绷带 库存",
        "急诊 检测 患者 血氧下降 影像 排除 肺部炎症 且无 细菌感染",
    ];
    let mut enc = Vec::new();
    for (pid, text) in paras.iter().enumerate() {
        let ws: Vec<String> = text.split_whitespace().map(|s| s.to_string()).collect();
        for w in &ws {
            v2.hippo.intern_word(w);
        }
        v2.hippo.ingest_words(pid, &ws);
        enc.push(v2.converter.encode_strings_mut(&ws));
    }
    for c in &["细菌感染", "肺部炎症", "血氧下降", "海拔缺氧"] {
        v2.converter.encode_strings_mut(&[(*c).to_string()]);
    }
    v2.converter.train_corpus(&enc, 8, 0.02, 0.15, 2, 0.0, 0.8);
    v2.converter.freeze();
    v2.clamped_relay.freeze();
    assert!(v2.audit_0bit_integrity().0);

    let hit = v2
        .recover_logic_gap_from_hippocampus(room_idx, "血氧下降", &["肺部炎症", "细菌感染"], 3)
        .expect("Must recall final-position 海拔缺氧 from Paragraph 1 via bilateral Z0 spotlight");
    assert_eq!(hit.0, 1);
    assert_eq!(hit.1, "海拔缺氧");
    assert!(hit.3 < 0.05);

    // Negative control: same room without Paragraph 1 -> MUST return honest `None` (∅)!
    let mut v2_mystery = HermitCrabV2::new(&["己", "引发", "排除"], "己", 13010);
    v2_mystery.converter = v2.converter.clone();
    v2_mystery.clamped_relay = v2.clamped_relay.clone();
    v2_mystery.logic_rooms = v2.logic_rooms.clone();
    for &pid in &[0usize, 2, 3] {
        let ws: Vec<String> = paras[pid].split_whitespace().map(|s| s.to_string()).collect();
        v2_mystery.hippo.ingest_words(pid, &ws);
    }
    let miss = v2_mystery.recover_logic_gap_from_hippocampus(
        room_idx,
        "血氧下降",
        &["肺部炎症", "细菌感染"],
        3,
    );
    assert!(miss.is_none(), "Mystery trap must return honest None (∅), got {:?}", miss);

    println!(
        "  梯度={:.3e}/{:.3e} | ⊥Pass1={:.3e} | 30词能量: Present={:.4} vs Absent={:.4} | 跨段海马体回捞=P{}({}) viol={:.4} | 悬案拒答=∅ ({:.2}s)",
        max_err,
        abs_err,
        orth_err,
        p2_p.energy,
        p2_a.energy,
        hit.0,
        hit.1,
        hit.3,
        t0.elapsed().as_secs_f64()
    );
}

// ============================================================================
// V2-ACC-14: Mini-BERT Hippocampus Integration + Distance-Agnostic Gated `Z_0`
// ============================================================================
#[test]
fn v2_acc14_mini_bert_hippocampus_and_distance_agnostic_gated_z0() {
    use hermitcrab_rs::v2::{MaterialRecallSource, RealizeSource};

    println!("\n===========================================================================");
    println!("  [V2-ACC-14] 小BERT海马体接入 + 距离无关门控Z0 + 异序报警 + 无模板原句直出");
    println!("===========================================================================");
    let t0 = Instant::now();

    // 1. Exact finite-difference check for `ClampedRelay4096::forget_logit` in `bridge_loss_and_grad`
    let mut rng = Rng64::new(14001);
    let mut relay = ClampedRelay4096::default_fused(14002);
    let ys: Vec<Vec64> = (0..7).map(|_| rng.unit_vec64()).collect();
    let token_w = vec![0.4, 0.9, 0.25, 0.85, 0.6, 0.15, 0.7];
    let negs: Vec<Vec64> = (0..3).map(|_| rng.unit_vec64()).collect();
    let (_, grad) = relay.bridge_loss_and_grad(&ys, &token_w, 1, 5, &negs);
    let eps = 1e-6;
    let old_fl = relay.forget_logit;
    relay.forget_logit = old_fl + eps;
    let lp = relay.bridge_loss_and_grad(&ys, &token_w, 1, 5, &negs).0;
    relay.forget_logit = old_fl - eps;
    let lm = relay.bridge_loss_and_grad(&ys, &token_w, 1, 5, &negs).0;
    relay.forget_logit = old_fl;
    let num_fl = (lp - lm) / (2.0 * eps);
    let fl_err = (num_fl - grad.forget_logit).abs();
    assert!(
        fl_err < 1e-7,
        "forget_logit analytical grad error too large: {:.3e} (num={:.6}, ana={:.6})",
        fl_err,
        num_fl,
        grad.forget_logit
    );

    // 2. Physical-Distance Invariance: 0 fillers vs 25 intervening glue/filler tokens (`w_t = 0.0`)
    //    Old hardcoded `decay=0.50` decays by `0.50^25 ≈ 3e-8`; gated `Z_0` must preserve `1.000000`!
    let orth = rng.orthogonal_prototypes(32);
    let clue_k = orth[0];
    let clue_v = orth[1];
    let seq_adj = vec![orth[2], clue_k, clue_v, orth[3]];
    let w_adj = vec![1.0, 1.0, 1.0, 1.0];

    let mut seq_far = vec![orth[2], clue_k];
    let mut w_far = vec![1.0, 1.0];
    for f in 0..25 {
        seq_far.push(orth[4 + (f % 24)]);
        w_far.push(0.0); // Glue / irrelevant modifiers skipped losslessly!
    }
    seq_far.push(clue_v);
    w_far.push(1.0);
    seq_far.push(orth[3]);
    w_far.push(1.0);

    let fz_adj = relay.build_frozen_z0_gated(&seq_adj, &w_adj);
    let fz_far = relay.build_frozen_z0_gated(&seq_far, &w_far);
    let mut max_z0_diff = 0.0f64;
    for i in 0..fz_adj.z0.len() {
        max_z0_diff = max_z0_diff.max((fz_adj.z0[i] - fz_far.z0[i]).abs());
    }
    assert!(
        max_z0_diff < 1e-12,
        "25 skipped glue tokens must produce EXACT 0.0 physical-distance decay (diff={:.3e})",
        max_z0_diff
    );

    // Compare against legacy fixed exponential decay (proving why fixed decay failed!)
    let fz_fixed_adj = relay.build_frozen_z0(&seq_adj, 0.50);
    let fz_fixed_far = relay.build_frozen_z0(&seq_far, 0.50);
    let r_gated_adj = relay.recover_from_frozen_z0(&fz_adj, &clue_k, &[], 1.0);
    let r_gated_far = relay.recover_from_frozen_z0(&fz_far, &clue_k, &[], 1.0);
    let r_fixed_adj = relay.recover_from_frozen_z0(&fz_fixed_adj, &clue_k, &[], 1.0);
    let r_fixed_far = relay.recover_from_frozen_z0(&fz_fixed_far, &clue_k, &[], 1.0);
    let gated_cos = cos64(&r_gated_adj.v_cap, &r_gated_far.v_cap);
    assert!(gated_cos > 0.999_999);
    assert!(
        (r_gated_adj.energy - r_gated_far.energy).abs() < 1e-12,
        "Gated energy must be bit-identical across 25 glue tokens"
    );

    // 3. Full `HermitCrabV2` + Mini-BERT `hippo_bert` closed loop:
    //    - Verbatim memorization + 0-bit prefix integrity;
    //    - Order-reversal detection (`韩信封刘邦为齐王` vs `刘邦封韩信为齐王`);
    //    - Distance-agnostic `recover_logic_gap_via_hippo_bert` + `EpisodicVerbatim` realization!
    let mut v2 = HermitCrabV2::new(&["己", "引发", "排除"], "己", 14010);
    let foundation_sents: Vec<String> = vec![
        "刘邦封韩信为齐王。",
        "刘邦封彭越为梁王。",
        "刘邦封英布为淮南王。",
        "周宁封林青为队长。",
        "周宁封阿明为船长。",
        "前天患者从高原返程经历严重海拔缺氧。",
        "急诊检测血氧下降并排除肺部炎症。",
    ]
    .into_iter()
    .map(|s| s.to_string())
    .collect();
    let _rep = v2.hippo_bert.train_foundation(&foundation_sents, 10);
    let prefix_n = v2.hippo_bert.episodic.len();
    let prefix_ck0 = v2.hippo_bert.episodic.prefix_checksum(prefix_n);

    // Append new verbatim encyclopedia facts and verify 0-bit prefix integrity
    let _ = v2.memorize_verbatim_episode(0, "巧克力含有大量可可碱。");
    let _ = v2.memorize_verbatim_episode(1, "犬类摄入可可碱会导致急性中毒。");
    assert_eq!(
        v2.hippo_bert.episodic.prefix_checksum(prefix_n),
        prefix_ck0,
        "Appending new episodes must preserve 0-bit prefix checksum!"
    );

    // Verbatim QA hit preserves original text intact
    let hits_ok = v2.recall_and_verify_qa("巧克力含有什么成分", 3);
    assert!(
        !hits_ok.is_empty() && hits_ok[0].verbatim_text == "巧克力含有大量可可碱。",
        "Verbatim encyclopedia entry must be recalled intact: {:?}",
        hits_ok
    );
    assert!(!hits_ok[0].order_conflict_detected);
    assert!(matches!(
        hits_ok[0].recall_source,
        MaterialRecallSource::VerbatimExact | MaterialRecallSource::DualConfirmed
    ));

    // Role-swapped trap (`韩信封刘邦为齐王。`) MUST trigger `order_conflict_detected`!
    let hits_swap = v2.recall_and_verify_qa("韩信封刘邦为齐王。", 3);
    assert!(
        hits_swap.iter().any(|h| h.order_conflict_detected),
        "Swapped-role query must trigger Mini-BERT Hippocampus order conflict: {:?}",
        hits_swap
    );

    // Distance-agnostic `recover_logic_gap_via_hippo_bert` with `EpisodicVerbatim` realization!
    let room_idx = v2.add_projector_logic_room(
        "医疗逻辑房",
        &[
            ("细菌感染".to_string(), "肺部炎症".to_string()),
            ("肺部炎症".to_string(), "血氧下降".to_string()),
            ("海拔缺氧".to_string(), "血氧下降".to_string()),
        ],
        14020,
    );
    let med_paras = [
        "前天 患者 从 高原 返程 经历 严重 海拔缺氧",
        "急诊 检测 患者 血氧下降 排除 肺部炎症 且无 细菌感染",
    ];
    let mut enc = Vec::new();
    for (pid, p) in med_paras.iter().enumerate() {
        let ws: Vec<String> = p.split_whitespace().map(|s| s.to_string()).collect();
        v2.hippo.ingest_words(pid + 10, &ws);
        enc.push(v2.converter.encode_strings_mut(&ws));
    }
    for c in &["细菌感染", "肺部炎症", "血氧下降", "海拔缺氧"] {
        v2.converter.encode_strings_mut(&[(*c).to_string()]);
    }
    v2.converter.train_corpus(&enc, 8, 0.02, 0.15, 2, 0.0, 0.8);
    v2.converter.freeze();
    v2.clamped_relay.freeze();
    v2.hippo_bert.freeze_surface_recall();
    assert!(v2.audit_0bit_integrity().0);

    let gap_rec = v2
        .recover_logic_gap_via_hippo_bert(room_idx, "血氧下降", &["肺部炎症", "细菌感染"], 11)
        .expect("Must recover 海拔缺氧 via Mini-BERT gated Z0 and realize via HippocampusV2");
    assert_eq!(gap_rec.concept_name, "海拔缺氧");
    assert!(gap_rec.logic_violation < 0.05);
    assert_eq!(gap_rec.realized.source, RealizeSource::EpisodicVerbatim);
    assert!(gap_rec.realized.sentence.contains("海拔缺氧"));

    println!(
        "  forget_logit梯度={:.3e} | 25词跳过门控Z0误差={:.2e} (cos={:.6}, E={:.4} vs 固定decay E:{:.4}→{:.4})",
        fl_err, max_z0_diff, gated_cos, r_gated_far.energy, r_fixed_adj.energy, r_fixed_far.energy
    );
    println!(
        "  海马体原句直出=`{}` | 换位冲突拦截={} | 缺口回捞=`{}` (source={:?}, viol={:.4}) ({:.2}s)",
        hits_ok[0].verbatim_text,
        hits_swap.iter().any(|h| h.order_conflict_detected),
        gap_rec.realized.sentence,
        gap_rec.realized.source,
        gap_rec.logic_violation,
        t0.elapsed().as_secs_f64()
    );
}
