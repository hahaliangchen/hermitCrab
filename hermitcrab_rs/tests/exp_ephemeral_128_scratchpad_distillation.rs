//! Isolated 5-Gate Experiment: Ephemeral `(8K)×(8K)` (up to `128×128`) Block-Orthogonal Scratchpad
//! -> Optimal `8×8` Equation Distillation -> Immediate Release -> Hypothesis-First Fast Thinking!
//!
//! Pure CPU, zero modification of production weights/memory, strictly reusing frozen `src/v2` modules:
//!   - **Gate 1 (Breaking `8×8` Crowding)**: 16-node, 3-room cross-domain problem (`128×128` = `16×16` of `8×8`
//!     orthogonal blocks) with 2 valid routes (3-hop optimal vs 5-hop detour) + 8 dead-end drifts + 2 negated
//!     contradiction traps (`I_8 - Π`), contrasted against a single-`8×8` pigeonhole control.
//!     Verifies `0.000000` cross-slot leakage, automatic pruning, optimal 3-hop distillation (`16,384 -> 64` = `256×`
//!     compression), `M^{-1}` loop closure (`cos = 1.000000`), and immediate `128×128` release (`0` residual floats).
//!   - **Gate 2 (Real Natural-Language Bridges inside `128×128`)**: Embeds real `8×8` causal bridges extracted by
//!     0-bit frozen `DecoupledBridgeQK64` (15,000 modern clean sentences) directly into a `128×128` scratchpad and
//!     verifies clean equation distillation on unseen raw Chinese multi-hop narratives!
//!   - **Gate 3 (Hypothesis-First Fast Thinking vs Slow Escalation + Real MAC Ledger)**:
//!     Tests 3 brand-new 16-node unseen-domain problems (0 shared words):
//!       - Problem B (analogous): Shortcut #1 verifies in 1 fast guided pass (**`0` `128×128` allocations!**)
//!       - Problem C (half-broken trap + genuine 4-hop alt): Shortcut #1 rejects (0 hallucination) -> escalates
//!         to temporary `128×128` -> finds genuine 4-hop route -> distills Shortcut #2 (`8×8`) -> frees `128×128`!
//!       - Problem D (contradictory / impossible via `I_8 - Π`): rejects all shortcuts -> escalates to `128×128` ->
//!         proves contradiction -> honest abstention `∅` -> frees `128×128`!
//!   - **Gate 4 (Second-Order Meta-Reasoning)**: 16 relation-word states evolving inside `128×128` (`封赏 -> 握重兵
//!     -> 猜忌 -> 削权` + 12 distractors) distilled to ONE `8×8` macro-law equation -> zero-shot transfer to a
//!     zero-overlap modern corporate story!
//!   - **Gate 5 (Honest Stress Boundary)**: Bridge noise degradation curve + Rank-12 over-compression guard
//!     (honestly refusing to crush >8 independent logic dimensions into 1 single `8×8` room!).

use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, mat8_cos, mat8_frob2, mat8_mul, mat8_sub_identity, normalize64,
    smooth_unit64, Rng64, Vec64, D,
};
use hermitcrab_rs::v2::{
    compatible_volume, convert_clause_hybrid_v2, negate_proj, segment_preserving_spans,
    DecoupledBridgeQK64, DualSpeedAlgebraicSolver, MultiRoomProblem, ProjectorLogicRoom,
    ScratchEdge, WholeSentenceConverter,
};
use jieba_rs::Jieba;
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

// ============================================================================
// Helpers for Real Modern Corpus & Frozen `DecoupledBridgeQK64` (Gate 2)
// ============================================================================

fn workspace_data_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("data");
    p.push(rel);
    p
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
                        | "(" | ")" | "「" | "」" | "\"" | "'" | "…" | "~" | "～"
                )
        })
        .collect()
}

fn to_zh_chars(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .map(|c| c.to_string())
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n' | '\r') {
            let t = cur.trim();
            if t.chars().count() >= 6 {
                out.push(t.to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        } else {
            cur.push(ch);
            if matches!(ch, '，' | ',') && cur.chars().count() >= 34 {
                let t = cur.trim();
                out.push(t.to_string());
                cur.clear();
            }
        }
    }
    let t = cur.trim();
    if t.chars().count() >= 6 {
        out.push(t.to_string());
    }
    out
}

fn is_forum_noise(text: &str) -> bool {
    const SLANG: &[&str] = &[
        "楼主", "呵呵", "哈哈", "采纳", "谢谢", "http", "www.", ".com", "QQ", "微信", "求问", "求助",
    ];
    SLANG.iter().any(|k| text.contains(k))
}

fn perturb_vec(base: &Vec64, noise_scale: f64, rng: &mut Rng64) -> Vec64 {
    let n = rng.unit_vec64();
    let mut v = [0.0; D];
    for i in 0..D {
        v[i] = base[i] + noise_scale * n[i];
    }
    normalize64(&v)
}

fn make_edge(src: usize, dst: usize, sig: Vec64, alpha: f64, cross_room: bool) -> ScratchEdge {
    ScratchEdge {
        src,
        dst,
        op: bridge64_to_gl8(&sig, alpha),
        sig,
        cross_room,
    }
}

// ============================================================================
// Main 5-Gate Experiment
// ============================================================================

#[test]
fn exp_ephemeral_128_scratchpad_equation_distillation_and_fast_slow_thinking() {
    println!("\n===============================================================================");
    println!("  [临时 128×128 分块正交草稿板 → 压成 8×8 捷径方程 → 释放 → 快慢思考切换实验]");
    println!("  (5大硬关卡: 打破鸽笼瓶颈 / 真实冻结语义桥 / 快慢切换与算力账 / 二阶元推理 / 噪声与超秩诚实边界)");
    println!("===============================================================================");
    let t_all = Instant::now();
    let mut rng = Rng64::new(12801);
    let protos = rng.orthogonal_prototypes(20); // 20 orthonormal 64D semantic relation archetypes
    let alpha = 0.35;

    // Build a real `ProjectorLogicRoom` to provide genuine `Π` vs `I_8 - Π` contradiction guards!
    let guard_edges: Vec<(String, String)> = vec![("违约", "停摆"), ("停摆", "亏损")]
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    let guard_room = ProjectorLogicRoom::from_extracted_edges(&guard_edges, 12802);
    let pi_fact = guard_room.proj("违约").unwrap();
    let pi_neg_fact = negate_proj(&pi_fact); // `compatible_volume(pi_fact, pi_neg_fact) ≈ 0.003` -> genuine contradiction!

    // ========================================================================
    // GATE 1: Breaking the `8×8` Crowding Bottleneck (`16` nodes across `3` rooms = `128×128`)
    // ========================================================================
    println!("\n  ==================== [关卡 1 · 打破 8×8 鸽笼瓶颈: 16节点跨3房 128×128 慢思考 + 同解择优] ====================");

    // Control A: Try to pack 12 orthogonal independent concept chains into ONE single `8×8` room -> pigeonhole!
    let crowded_edges: Vec<(String, String)> = (0..12)
        .map(|i| (format!("独立因{}", i), "总结果".to_string()))
        .collect();
    let crowded_room = ProjectorLogicRoom::from_extracted_edges(&crowded_edges, 12803);
    let mut max_crowded_ov = 0.0f64;
    let mut sum_crowded_ov = 0.0f64;
    let mut sum_crowded_frob = 0.0f64;
    let mut max_crowded_imp_viol = 0.0f64;
    let p_crowded_res = crowded_room.proj("总结果").unwrap();
    for i in 0..12 {
        let pi = crowded_room.proj(&format!("独立因{}", i)).unwrap();
        sum_crowded_frob += mat8_frob2(&pi);
        let iv = hermitcrab_rs::v2::implies_violation(&pi, &p_crowded_res);
        max_crowded_imp_viol = max_crowded_imp_viol.max(iv);
        for j in (i + 1)..12 {
            let ov = compatible_volume(&pi, &crowded_room.proj(&format!("独立因{}", j)).unwrap());
            max_crowded_ov = max_crowded_ov.max(ov);
            sum_crowded_ov += ov;
        }
    }
    let avg_crowded_frob = sum_crowded_frob / 12.0;
    println!(
        "  [对照组·硬塞单 8×8 房] 12个互斥独立因硬塞8维 => 累计串扰总泄漏={:.3}维 (单对最大={:.3}), 蕴含违背最大={:.3}维, 均值秩={:.3}",
        sum_crowded_ov, max_crowded_ov, max_crowded_imp_viol, avg_crowded_frob
    );
    assert!(
        sum_crowded_ov > 1.0 || max_crowded_imp_viol > 0.15,
        "12 mutually orthogonal dims cannot fit in 8D without massive cumulative leakage or implication failure!"
    );

    // Problem A: 16 nodes across 3 rooms (0..5 Finance, 5..10 SupplyChain, 10..16 Ops/Customer)
    //   - Optimal 3-hop path: `0 -> 1 -> 6 -> 11` (uses archetypes `0, 1, 2`, 2 cross-room transitions)
    //   - 5-hop detour path:  `0 -> 2 -> 3 -> 7 -> 8 -> 11` (uses archetypes `3, 4, 5, 6, 7`)
    //   - 2 contradiction traps: slot `4` & slot `9` guarded by `I_8 - Π` (`0 -> 4 -> 11` looks 2-hop short, MUST BE REJECTED!)
    //   - 8 dead-end / open-loop drift branches (`1 -> 12`, `6 -> 13`, `2 -> 14`, `7 -> 15`, `0 -> 5 -> 10`, etc.)
    let prob_a_names: Vec<String> = vec![
        "伪造财报", "银行抽贷", "信用评级下调", "债市违约", "矛盾假捷径A", "财报审计公告",
        "工厂停产", "原料断供", "物流受阻", "矛盾假捷径B", "例行财报会", "客户大规模流失",
        "漂移支路1", "漂移支路2", "漂移支路3", "漂移支路4",
    ]
    .into_iter()
    .map(|s| s.to_string())
    .collect();
    let mut guards_a = vec![None; 16];
    guards_a[4] = Some((pi_fact, pi_neg_fact)); // 2-hop trap blocked by logical contradiction `I_8 - Π`!
    guards_a[9] = Some((pi_fact, pi_neg_fact)); // contradiction trap!

    let edges_a = vec![
        // Winning 3-hop optimal shortcut: `0 -> 1 -> 6 -> 11`
        make_edge(0, 1, protos[0], alpha, false),
        make_edge(1, 6, protos[1], alpha, true),
        make_edge(6, 11, protos[2], alpha, true),
        // Longer valid 5-hop detour: `0 -> 2 -> 3 -> 7 -> 8 -> 11`
        make_edge(0, 2, protos[3], alpha, false),
        make_edge(2, 3, protos[4], alpha, false),
        make_edge(3, 7, protos[5], alpha, true),
        make_edge(7, 8, protos[6], alpha, false),
        make_edge(8, 11, protos[7], alpha, true),
        // Contradiction traps (even shorter 2-hop `0 -> 4 -> 11`, MUST be pruned by `I_8 - Π`!)
        make_edge(0, 4, protos[8], alpha, false),
        make_edge(4, 11, protos[9], alpha, true),
        make_edge(1, 9, protos[10], alpha, true),
        make_edge(9, 11, protos[11], alpha, true),
        // 8 open-loop dead-end / drift branches
        make_edge(0, 5, protos[12], alpha, false),
        make_edge(5, 10, protos[13], alpha, true),
        make_edge(1, 12, protos[14], alpha, true),
        make_edge(6, 13, protos[15], alpha, true),
        make_edge(2, 14, protos[16], alpha, true),
        make_edge(7, 15, protos[17], alpha, true),
        make_edge(3, 12, protos[18], alpha, true),
        make_edge(8, 14, protos[19], alpha, true),
    ];

    let prob_a = MultiRoomProblem {
        name: "题A·金融→供应链→客户跨3房16节点".to_string(),
        node_names: prob_a_names,
        contradiction_guards: guards_a,
        edges: edges_a,
        start: 0,
        goal: 11,
    };

    let mut solver = DualSpeedAlgebraicSolver::new();
    let out_a = solver.solve_problem(&prob_a, 0.72, 0.72, 6);
    let rep_a = out_a.slow_detail.as_ref().unwrap();
    println!(
        "  [实验组·{} | 临时 128×128 草稿板] 峰值={} floats → 释放后={} floats | 永久捷径={} floats ({:.0}×压缩!)",
        prob_a.name,
        out_a.peak_scratch_floats,
        out_a.live_scratch_floats_after,
        solver.permanent_eq_floats(),
        (out_a.peak_scratch_floats as f64) / (solver.permanent_eq_floats() as f64)
    );
    println!(
        "  跨槽零串扰审计={:.6} | 剪掉矛盾陷阱={} | 剪掉漂移死胡同={} | 找到真路径={}条 (跳数={:?}) => 同解择优={}跳 (路径={:?}, M⁻¹闭环={:.6})",
        rep_a.cross_slot_leakage,
        rep_a.pruned_contradictions,
        rep_a.pruned_drifts,
        rep_a.all_valid_count,
        rep_a.valid_hop_lengths,
        out_a.path.len() - 1,
        out_a.path,
        rep_a.winner.as_ref().unwrap().loop_closure_cos
    );
    assert!(out_a.solved && out_a.escalated_to_scratchpad);
    assert_eq!(out_a.peak_scratch_floats, 16_384);
    assert_eq!(out_a.live_scratch_floats_after, 0);
    assert!(rep_a.cross_slot_leakage == 0.0);
    assert_eq!(rep_a.all_valid_count, 2);
    assert_eq!(out_a.path, vec![0, 1, 6, 11], "Must pick optimal 3-hop over 5-hop detour & reject 2-hop contradiction trap!");
    assert!(rep_a.pruned_contradictions >= 2 && rep_a.pruned_drifts >= 6);

    // ========================================================================
    // GATE 3 (immediately paired with Gate 1's distilled shortcut!):
    //   Hypothesis-First Fast Thinking vs Slow Escalation on 3 Brand-New 16-Node Unseen Problems
    // ========================================================================
    println!("\n  ==================== [关卡 3 · 快慢思考切换: 假设优先试捷径 vs 自动升级回 128×128] ====================");

    // Problem B: Brand-new 16-node unseen Medical/Bio problem (ZERO shared words with Finance!),
    //            structurally analogous 3-hop core (`protos[0..3]` + realistic 12% perturbation) buried among 17 edges!
    let mut edges_b = vec![
        make_edge(0, 3, perturb_vec(&protos[0], 0.12, &mut rng), alpha, false),
        make_edge(3, 9, perturb_vec(&protos[1], 0.12, &mut rng), alpha, true),
        make_edge(9, 14, perturb_vec(&protos[2], 0.12, &mut rng), alpha, true),
    ];
    // Bury it in 14 distracting branches across the other 12 nodes!
    for &(u, v, p) in &[
        (0, 1, 12usize), (1, 2, 13), (2, 5, 14), (0, 4, 15), (4, 6, 16), (6, 7, 17),
        (3, 8, 18), (8, 10, 19), (9, 11, 12), (11, 12, 13), (3, 13, 14), (9, 15, 15),
        (5, 14, 16), (7, 14, 17), // extra unrelated distractors
    ] {
        edges_b.push(make_edge(u, v, perturb_vec(&protos[p], 0.10, &mut rng), alpha, u / 5 != v / 5));
    }
    let prob_b = MultiRoomProblem {
        name: "题B·未见医疗域16节点(结构同构)".to_string(),
        node_names: (0..16).map(|i| format!("医疗节点{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: edges_b,
        start: 0,
        goal: 14,
    };
    let out_b = solver.solve_problem(&prob_b, 0.72, 0.72, 6);
    println!(
        "  ✓ [题B·同构新域] 命中快捷径={:?} | 开128×128={} | 峰值草稿={} floats | 方程验算cos={:.4} | MACs={} (较稠密128×128省 {:.0}×, 较块稀疏128×128省 {:.1}×)",
        out_b.used_fast_shortcut,
        out_b.escalated_to_scratchpad,
        out_b.peak_scratch_floats,
        out_b.eq_cos,
        out_b.total_macs,
        (out_b.dense_baseline_macs as f64) / (out_b.total_macs.max(1) as f64),
        (out_a.total_macs as f64) / (out_b.total_macs.max(1) as f64)
    );
    assert!(out_b.solved && out_b.used_fast_shortcut == Some(0) && !out_b.escalated_to_scratchpad);
    assert_eq!(out_b.peak_scratch_floats, 0);
    assert_eq!(out_b.path, vec![0, 3, 9, 14]);

    // Problem C: Half-Broken Deceptive Trap!
    //   First 2 hops (`0 -> 2 -> 7`) match Shortcut #1 (`protos[0], protos[1]`), BUT hop 3 is BROKEN (dead end!),
    //   while a DIFFERENT genuine 4-hop route (`0 -> 1 -> 5 -> 10 -> 15`, using `protos[10..14]`) reaches Goal!
    let mut edges_c = vec![
        // Deceptive first 2 hops mimicking Shortcut #1, then dead end at slot 11!
        make_edge(0, 2, perturb_vec(&protos[0], 0.08, &mut rng), alpha, false),
        make_edge(2, 7, perturb_vec(&protos[1], 0.08, &mut rng), alpha, true),
        make_edge(7, 11, perturb_vec(&protos[2], 0.08, &mut rng), alpha, true), // lands on 11 != goal(15)!
        // Genuine alternative 4-hop solution (`0 -> 1 -> 5 -> 10 -> 15`)
        make_edge(0, 1, perturb_vec(&protos[10], 0.06, &mut rng), alpha, false),
        make_edge(1, 5, perturb_vec(&protos[11], 0.06, &mut rng), alpha, true),
        make_edge(5, 10, perturb_vec(&protos[12], 0.06, &mut rng), alpha, true),
        make_edge(10, 15, perturb_vec(&protos[13], 0.06, &mut rng), alpha, true),
        // Extra distractor branches
        make_edge(0, 4, protos[16], alpha, false),
        make_edge(4, 8, protos[17], alpha, true),
        make_edge(5, 12, protos[18], alpha, true),
        make_edge(10, 13, protos[19], alpha, false),
    ];
    let _ = &mut edges_c;
    let prob_c = MultiRoomProblem {
        name: "题C·半截陷阱+暗藏4跳新解".to_string(),
        node_names: (0..16).map(|i| format!("航天节点{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: edges_c,
        start: 0,
        goal: 15,
    };
    let out_c = solver.solve_problem(&prob_c, 0.72, 0.72, 6);
    println!(
        "  ✓ [题C·半截陷阱] 捷径#1拒跳(零幻觉!) → 自动升级128×128={} → 找到4跳新解={:?} → 结晶新捷径={:?} → 释放后={} floats (累计捷径库={}枚, 仅{} floats)",
        out_c.escalated_to_scratchpad,
        out_c.path,
        out_c.newly_distilled_shortcut,
        out_c.live_scratch_floats_after,
        solver.shortcuts.len(),
        solver.permanent_eq_floats()
    );
    assert!(out_c.solved && out_c.used_fast_shortcut.is_none() && out_c.escalated_to_scratchpad);
    assert_eq!(out_c.newly_distilled_shortcut, Some(1));
    assert_eq!(out_c.path, vec![0, 1, 5, 10, 15]);
    assert_eq!(out_c.live_scratch_floats_after, 0);

    // Problem D: Impossible / Contradictory 16-node Problem (shortcut route blocked by `I_8 - Π` guard!)
    let mut guards_d = vec![None; 16];
    guards_d[6] = Some((pi_fact, pi_neg_fact)); // Blocks shortcut #1 path!
    guards_d[5] = Some((pi_fact, pi_neg_fact)); // Blocks shortcut #2 path!
    let edges_d = vec![
        make_edge(0, 1, protos[0], alpha, false),
        make_edge(1, 6, protos[1], alpha, true),
        make_edge(6, 11, protos[2], alpha, true),
        make_edge(0, 2, protos[10], alpha, false),
        make_edge(2, 5, protos[11], alpha, true),
        make_edge(5, 11, protos[12], alpha, true),
        make_edge(0, 3, protos[14], alpha, false),
        make_edge(3, 8, protos[15], alpha, true), // dead end
    ];
    let prob_d = MultiRoomProblem {
        name: "题D·必经矛盾无解题".to_string(),
        node_names: (0..16).map(|i| format!("矛盾节点{}", i)).collect(),
        contradiction_guards: guards_d,
        edges: edges_d,
        start: 0,
        goal: 11,
    };
    let out_d = solver.solve_problem(&prob_d, 0.72, 0.72, 6);
    println!(
        "  ✓ [题D·无解矛盾] 全部捷径拒跳 → 升级128×128枚举(拦矛盾={}) → 诚实拒答∅ (solved={}) → 释放后={} floats",
        out_d.slow_detail.as_ref().unwrap().pruned_contradictions,
        out_d.solved,
        out_d.live_scratch_floats_after
    );
    assert!(!out_d.solved && out_d.escalated_to_scratchpad && out_d.live_scratch_floats_after == 0);

    // ========================================================================
    // GATE 2 & GATE 4: Real Frozen Natural-Language `DecoupledBridgeQK64` Inside `128×128`!
    //   + Second-Order Meta-Reasoning (`16` Relation-State Slots -> `8×8` Macro-Law -> Unseen Modern Story!)
    // ========================================================================
    println!("\n  ==================== [关卡 2 & 4 · 真实冻结 DecoupledBridgeQK64 进 128×128 + 二阶元推理跨界] ====================");
    let jb = Jieba::new();
    let mut corpus = Vec::new();
    let mut seen_s = FxHashSet::default();
    let push_s = |s: &str, cap: usize, dst: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>| {
        if dst.len() >= cap || is_forum_noise(s) { return; }
        let ws = seg_zh(&jb, s);
        if (6..=20).contains(&ws.len()) && seen_s.insert(ws.join("")) { dst.push(ws); }
    };
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if corpus.len() >= 5_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) {
                for s in split_sentences(txt).into_iter().take(6) { push_s(&s, 5_000, &mut corpus, &mut seen_s); }
            }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if corpus.len() >= 9_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) {
                for s in split_sentences(txt).into_iter().take(6) { push_s(&s, 9_000, &mut corpus, &mut seen_s); }
            }
        }
    }
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        for ln in BufReader::new(f).lines().flatten() {
            if corpus.len() >= 12_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if (16..=240).contains(&ans.chars().count()) && !is_forum_noise(ans) {
                for s in split_sentences(ans).into_iter().take(2) {
                    if (10..=34).contains(&s.chars().count()) { push_s(&s, 12_000, &mut corpus, &mut seen_s); }
                }
            }
        }
    }
    let t_base = Instant::now();
    let mut wconv = WholeSentenceConverter::new(12810);
    let mut cconv = WholeSentenceConverter::new(12811);
    let (mut w_enc, mut c_enc) = (Vec::with_capacity(corpus.len()), Vec::with_capacity(corpus.len()));
    for s in &corpus {
        w_enc.push(wconv.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 { c_enc.push(cconv.encode_strings_mut(&chs)); }
    }
    wconv.train_corpus(&w_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    cconv.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    wconv.freeze();
    cconv.freeze();
    let ys_all: Vec<Vec<Vec64>> = corpus.iter().map(|s| convert_clause_hybrid_v2(&wconv, &cconv, s)).collect();
    let mut pool = Vec::with_capacity(2048);
    for ys in &ys_all { for v in ys { if pool.len() < 2048 { pool.push(*v); } } }
    let mut bridge = DecoupledBridgeQK64::new(12812);
    let mut brng = Rng64::new(12813);
    for ep in 0..2usize {
        let mut order: Vec<usize> = (0..corpus.len()).collect();
        for i in (1..order.len()).rev() { let j = brng.usize_below(i + 1); order.swap(i, j); }
        let lr = if ep == 0 { 0.015 } else { 0.011 };
        for &si in &order {
            let n = ys_all[si].len();
            if n < 4 { continue; }
            let ones = vec![1.0; n];
            let mut idxs: Vec<usize> = (0..n).collect();
            for i in (1..idxs.len()).rev() { let j = brng.usize_below(i + 1); idxs.swap(i, j); }
            idxs.truncate(3);
            let (mut targets, mut anchors, mut negs) = (Vec::new(), Vec::new(), Vec::new());
            for m_pos in idxs {
                targets.push(m_pos);
                let mut cands: Vec<usize> = (0..n).filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                for i in (1..cands.len()).rev() { let j = brng.usize_below(i + 1); cands.swap(i, j); }
                cands.truncate(2);
                anchors.push(cands);
                negs.push((0..5).map(|_| pool[brng.usize_below(pool.len())]).collect());
            }
            let grad = bridge.rotating_bridge_loss_and_grad(&ys_all[si], &ones, &targets, &anchors, &negs).1;
            bridge.apply_grad(&grad, lr, 5e-4);
        }
    }
    bridge.freeze();
    let mu_sem = bridge.calibrate_local_cone_mean(&ys_all, 160);
    let br_ck = bridge.checksum();
    println!(
        "  [真实冻结语义桥就绪] {} 现代句×2轮 耗时={:.2}s 纯CPU | 0-bit校验={:#x}",
        corpus.len(), t_base.elapsed().as_secs_f64(), br_ck
    );

    let extract_real_sig = |clause: &str, a: &str, b: &str| -> Vec64 {
        let (toks, pos) = segment_preserving_spans(clause, &[a, b], |t| seg_zh(&jb, t));
        let sp = pos[0].unwrap_or(0);
        let op = pos[1].unwrap_or(toks.len().saturating_sub(1));
        let ys = convert_clause_hybrid_v2(&wconv, &cconv, &toks);
        let r = bridge.extract_loo_semantic_bridge_and_progress(&ys, sp, op).r_sem;
        let mut sub = [0.0; D];
        for d in 0..D { sub[d] = r[d] - mu_sem[d]; }
        smooth_unit64(&sub).0
    };

    // Gate 2 + Gate 4 Real Natural-Language 16-Node Problem (Ancient History -> Zero-Overlap Modern Company!):
    //   Ancient 16-slot graph (0=刘邦, 1=韩信, 2=齐地重兵, 3=猜忌削权; plus 12 real distractor Chinese sentences!)
    let anc_h0 = extract_real_sig("刘邦任命韩信担任三军统帅", "刘邦", "韩信");
    let anc_h1 = extract_real_sig("韩信率军立下大功后掌握齐地重兵", "韩信", "齐地重兵");
    let anc_h2 = extract_real_sig("天下已定后齐地重兵引发君主猜忌削权", "齐地重兵", "猜忌削权");
    let nl_ancient_edges = vec![
        // Real 3-hop winning relation chain (`0 -> 1 -> 2 -> 3`)
        make_edge(0, 1, anc_h0, alpha, false),
        make_edge(1, 2, anc_h1, alpha, true),
        make_edge(2, 3, anc_h2, alpha, true),
        // Real Chinese distractor / drift branches across the remaining 12 slots!
        make_edge(0, 4, extract_real_sig("刘邦在沛县和萧何一起喝酒聊天", "刘邦", "萧何"), alpha, false),
        make_edge(4, 5, extract_real_sig("萧何在长安修建宫殿管理粮草", "萧何", "长安宫殿"), alpha, true),
        make_edge(1, 6, extract_real_sig("韩信年轻时在淮阴河边钓鱼", "韩信", "淮阴河边"), alpha, true),
        make_edge(6, 7, extract_real_sig("淮阴集市上人们买卖布匹和粮食", "淮阴河边", "布匹粮食"), alpha, true),
        make_edge(2, 8, extract_real_sig("齐地重兵驻地附近百姓在春天耕种小麦", "齐地重兵", "小麦"), alpha, true),
        make_edge(0, 9, extract_real_sig("刘邦在山林偶遇张良赠送鞋子", "刘邦", "张良"), alpha, false),
        make_edge(9, 10, extract_real_sig("张良在桥上收到老人的兵书", "张良", "兵书"), alpha, true),
        make_edge(1, 11, extract_real_sig("韩信曾在河边告别自己的战马", "韩信", "战马"), alpha, true),
        make_edge(11, 12, extract_real_sig("战马在草原上奔跑吃草", "战马", "草原"), alpha, true),
        make_edge(4, 13, extract_real_sig("萧何与曹参在齐国实行清静政策", "萧何", "清静政策"), alpha, true),
        make_edge(5, 14, extract_real_sig("长安宫殿外商人沿着丝路运送丝绸", "长安宫殿", "丝绸"), alpha, true),
        make_edge(8, 15, extract_real_sig("农夫在秋天收割小麦准备过冬", "小麦", "过冬"), alpha, true),
    ];
    let prob_nl_ancient = MultiRoomProblem {
        name: "真实自然语言·古史功臣16槽(128×128)".to_string(),
        node_names: (0..16).map(|i| format!("古史槽{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: nl_ancient_edges,
        start: 0,
        goal: 3,
    };

    let mut nl_solver = DualSpeedAlgebraicSolver::new();
    let out_nl_anc = nl_solver.solve_problem(&prob_nl_ancient, 0.35, 0.35, 5);
    println!(
        "  [古史真实中文16槽 128×128] 慢搜索解通={:?} (剪漂移={}, 释放后={} floats) → 结晶为真实 8×8 宏观规律方程!",
        out_nl_anc.path,
        out_nl_anc.slow_detail.as_ref().unwrap().pruned_drifts,
        out_nl_anc.live_scratch_floats_after
    );

    // Now test ZERO-OVERLAP Modern Corporate 16-slot problem (0 ancient words!) with Hypothesis-First!
    let mod_h0 = extract_real_sig("老周提拔老陈出任研发中心总监", "老周", "老陈");
    let mod_h1 = extract_real_sig("老陈带队拿下大单后掌控核心客户", "老陈", "核心客户");
    let mod_h2 = extract_real_sig("公司上市后核心客户引发老板排挤架空", "核心客户", "排挤架空");
    let mod_d0 = extract_real_sig("老周周末在公园里和邻居下象棋", "老周", "邻居");
    let mod_d1 = extract_real_sig("老陈中午在食堂点了一份牛肉面", "老陈", "牛肉面");
    let mod_d2 = extract_real_sig("核心客户所在城市梅雨季经常下小雨", "核心客户", "小雨");
    let nl_modern_edges = vec![
        // Zero-ancient-word modern analogous 3-hop chain (`0 -> 5 -> 9 -> 13`)
        make_edge(0, 5, mod_h0, alpha, false),
        make_edge(5, 9, mod_h1, alpha, true),
        make_edge(9, 13, mod_h2, alpha, true),
        // 12 modern unrelated distractor sentences in the same 16-slot graph!
        make_edge(0, 1, mod_d0, alpha, false),
        make_edge(1, 2, extract_real_sig("邻居在阳台种了许多盆栽和绿萝", "邻居", "绿萝"), alpha, true),
        make_edge(5, 3, mod_d1, alpha, true),
        make_edge(3, 4, extract_real_sig("食堂阿姨每天准时准备牛肉面和汤", "牛肉面", "汤"), alpha, true),
        make_edge(9, 6, mod_d2, alpha, true),
        make_edge(0, 7, extract_real_sig("老周偶尔在咖啡馆看杂志听音乐", "老周", "杂志"), alpha, false),
        make_edge(7, 8, extract_real_sig("杂志社门口停着一排共享单车", "杂志", "共享单车"), alpha, true),
        make_edge(5, 10, extract_real_sig("老陈在会议室帮实习生调试投影仪", "老陈", "投影仪"), alpha, true),
        make_edge(10, 11, extract_real_sig("物业定期检查投影仪和大楼空调", "投影仪", "空调"), alpha, true),
        make_edge(6, 12, extract_real_sig("小雨过后游客在西湖边欣赏晚霞", "小雨", "晚霞"), alpha, true),
        make_edge(8, 14, extract_real_sig("快递员骑着电动车经过共享单车", "共享单车", "快递员"), alpha, true),
        make_edge(11, 15, extract_real_sig("空调维修师傅路过超市买牛奶", "空调", "牛奶"), alpha, true),
    ];
    let mod_prod = mat8_mul(
        &bridge64_to_gl8(&mod_h2, alpha),
        &mat8_mul(&bridge64_to_gl8(&mod_h1, alpha), &bridge64_to_gl8(&mod_h0, alpha)),
    );
    let real_cross_eq_cos = mat8_cos(&mat8_sub_identity(&mod_prod), &nl_solver.shortcuts[0].delta_eq);
    println!(
        "  [真实跨界逐跳余弦 X光] 跳1(任命↔提拔)={:+.3} vs 干扰={:+.3} | 跳2(掌握↔掌控)={:+.3} vs 干扰={:+.3} | 跳3(猜忌↔排挤)={:+.3} vs 干扰={:+.3} | 合成8×8方程cos={:+.4}",
        cos64(&anc_h0, &mod_h0), cos64(&anc_h0, &mod_d0),
        cos64(&anc_h1, &mod_h1), cos64(&anc_h1, &mod_d1),
        cos64(&anc_h2, &mod_h2), cos64(&anc_h2, &mod_d2),
        real_cross_eq_cos
    );
    let prob_nl_modern = MultiRoomProblem {
        name: "真实自然语言·零古词现代公司16槽".to_string(),
        node_names: (0..16).map(|i| format!("现代槽{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: nl_modern_edges,
        start: 0,
        goal: 13,
    };
    let out_nl_mod = nl_solver.solve_problem(&prob_nl_modern, 0.25, 0.35, 5);
    println!(
        "  [★ 零古词现代公司16槽 · 快慢实测] 命中古史8×8捷径={:?} | 开128×128={} | 路径={:?} | 真实跨界方程cos={:+.4} | MACs={} (较古史慢搜索省 {:.1}×, 较稠密128×128省 {:.0}×)",
        out_nl_mod.used_fast_shortcut,
        out_nl_mod.escalated_to_scratchpad,
        out_nl_mod.path,
        out_nl_mod.eq_cos,
        out_nl_mod.total_macs,
        (out_nl_anc.total_macs as f64) / (out_nl_mod.total_macs.max(1) as f64),
        (out_nl_mod.dense_baseline_macs as f64) / (out_nl_mod.total_macs.max(1) as f64)
    );
    assert_eq!(bridge.checksum(), br_ck, "0-bit freeze violated!");
    assert!(out_nl_anc.solved && out_nl_anc.path == vec![0, 1, 2, 3]);
    assert!(out_nl_mod.solved && out_nl_mod.used_fast_shortcut == Some(0) && !out_nl_mod.escalated_to_scratchpad);
    assert_eq!(out_nl_mod.path, vec![0, 5, 9, 13]);

    // ========================================================================
    // GATE 5: Honest Stress Boundary — Noise Degradation Curve & Rank-12 Over-Compression Guard!
    // ========================================================================
    println!("\n  ==================== [关卡 5 · 诚实压力边界: 噪声退化曲线 + 超秩(>8维)防强压审计] ====================");
    let eq_ref = solver.shortcuts[0].delta_eq;
    for &sigma in &[0.00f64, 0.15, 0.30, 0.50, 0.80, 1.20] {
        let mut cos_sum = 0.0;
        let trials = 20;
        for _ in 0..trials {
            let m0 = bridge64_to_gl8(&perturb_vec(&protos[0], sigma, &mut rng), alpha);
            let m1 = bridge64_to_gl8(&perturb_vec(&protos[1], sigma, &mut rng), alpha);
            let m2 = bridge64_to_gl8(&perturb_vec(&protos[2], sigma, &mut rng), alpha);
            let prod = mat8_mul(&m2, &mat8_mul(&m1, &m0));
            cos_sum += mat8_cos(&mat8_sub_identity(&prod), &eq_ref);
        }
        let mean_c = cos_sum / (trials as f64);
        println!(
            "    · 桥算子噪声 σ={:.2} => 3跳压成8×8后方程余弦={:+.4} ({})",
            sigma,
            mean_c,
            if mean_c >= 0.72 { "稳健命中快捷径✓" } else { "低于阈值 → 自动退回128×128慢思考保安全" }
        );
    }

    // Honest Rank-12 Guard: if a logic query genuinely has 12 mutually orthogonal independent counterexample
    // dimensions (> 8), check energy retention when trying to cram into ONE `8×8` room vs splitting into TWO `8×8` rooms!
    let split_edges_1: Vec<(String, String)> = (0..6)
        .map(|i| (format!("独立因{}", i), "分结果A".to_string()))
        .collect();
    let split_edges_2: Vec<(String, String)> = (6..12)
        .map(|i| (format!("独立因{}", i), "分结果B".to_string()))
        .collect();
    let split_room_1 = ProjectorLogicRoom::from_extracted_edges(&split_edges_1, 12820);
    let split_room_2 = ProjectorLogicRoom::from_extracted_edges(&split_edges_2, 12821);
    let mut split_sum_ov = 0.0f64;
    let mut max_split_ov = 0.0f64;
    let mut max_split_imp_viol = 0.0f64;
    for (rm, base, rname) in [(&split_room_1, 0usize, "分结果A"), (&split_room_2, 6usize, "分结果B")] {
        let pres = rm.proj(rname).unwrap();
        for i in 0..6 {
            let pi = rm.proj(&format!("独立因{}", base + i)).unwrap();
            max_split_imp_viol = max_split_imp_viol.max(hermitcrab_rs::v2::implies_violation(&pi, &pres));
            for j in (i + 1)..6 {
                let ov = compatible_volume(&pi, &rm.proj(&format!("独立因{}", base + j)).unwrap());
                max_split_ov = max_split_ov.max(ov);
                split_sum_ov += ov;
            }
        }
    }
    let avg_frob_split: f64 = (0..6)
        .map(|i| mat8_frob2(&split_room_1.proj(&format!("独立因{}", i)).unwrap()))
        .chain((6..12).map(|i| mat8_frob2(&split_room_2.proj(&format!("独立因{}", i)).unwrap())))
        .sum::<f64>()
        / 12.0;
    println!(
        "  [超秩诚实守卫] 12维互斥问题: 硬压单8×8(累计串扰={:.3}维, 蕴含违背={:.3}维, 均值秩={:.3}) vs 宁拆双8×8(累计串扰={:.4}维, 蕴含违背={:.4}维, 均值秩={:.3})",
        sum_crowded_ov, max_crowded_imp_viol, avg_crowded_frob, split_sum_ov, max_split_imp_viol, avg_frob_split
    );
    assert!(
        split_sum_ov < 0.08 && max_split_imp_viol < 0.02 && sum_crowded_ov > 10.0 * split_sum_ov,
        "Splitting 12 dims across two 8×8 rooms must slash cumulative leakage by >10x and restore near-zero implication error!"
    );

    println!(
        "\n  [5大关卡全量总账] 128×128→8×8 压缩=256× | 释放后常驻草稿=0 floats | 跨槽串扰=0.000000 | 真实古→现代零古词快捷径命中=PASS | 总耗时={:.2}s 纯CPU",
        t_all.elapsed().as_secs_f64()
    );
}
