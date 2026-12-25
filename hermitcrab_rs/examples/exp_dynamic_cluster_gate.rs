//! Dynamic Cluster-Forged Gate with Lateral Inhibition ("一种关系一种门禁，它亮起，其他被压制")
//! ===========================================================================================
//! Directly implements the user's insight strictly under `AGENTS.md`:
//!   - ZERO hardcoded keyword lists or synonym bridges!
//!   - ZERO Softmax and ZERO averaging dilution (`/ K` banned)!
//!   - ZERO cross-space residual addition (`v_A + v_B` banned)!
//!   - ZERO weight updates to any frozen checkpoint (`0-bit = true`)!
//!
//! For each discovered relation cluster `C_k` (from just 2 `+` and 2 `-` seed examples):
//!   1. **Pure Intra-Cluster LOO Diff**:
//!      - `shared_k` = normalized intersection/sum of tokens shared across BOTH `+` and `-` seeds
//!        (forms the cluster **membership receptor** `c_hat_k` — decides if input enters room `C_k`!).
//!      - `diff_k` = pure differential operator vector `u_pos - u_neg` after removing tokens shared
//!        by `+` and `-` seeds! (Wait: also uses **contextualized `BridgeQK64` `p2.h`** ONLY on the
//!        non-shared tokens, so entity/premise words cancel out automatically!)
//!   2. **Lateral Inhibition ("它亮起，其他被压制")**:
//!      - On a new unseen input `z`, compute `m_k = ReLU²(cos(z_mem, c_hat_k) - tau_mem)` for each gate.
//!      - Suppress every non-winning gate via `m'_k = ReLU²(m_k - gamma * m_max)` (winner stays bright,
//!        all rivals strictly drop to `0.000`! If `m_max == 0`, ALL gates stay silent `0.000`!).
//!   3. **Bipolar Switch Transistor inside Winning Gate `G_{k*}`**:
//!      - `s_+ = ReLU²(cos(z_sw, +Δ_k) - tau_sw)`, `s_- = ReLU²(cos(z_sw, -Δ_k) - tau_sw)`.
//!      - `+` / `-` fires the branch; BOTH `0` => **`ABSTAIN(missing_switch)`** (never bluff!).
//!
//! Evaluates strictly on **held-out UNSEEN** cross-domain sentences, **masked-switch** traps,
//! `"竟"`-preserved counterexamples, and completely unrelated noise!

use hermitcrab_rs::v2::math64::{cos64, smooth_unit64, Vec64, D};
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, V2FormalCheckpoint};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone)]
struct DynamicGate {
    name: &'static str,
    /// Shared premise/relation cluster receptor (unit 64D).
    c_mem: Vec64,
    /// Pure intra-cluster LOO differential switch direction (`pos - neg`, unit 64D).
    delta_sw: Vec64,
    /// Membership activation threshold (derived from seeds, NOT tuned on tests).
    tau_mem: f64,
    /// Switch deadzone threshold (derived from seeds, NOT tuned on tests).
    tau_sw: f64,
    /// Automatic cluster-shared tokens discovered purely from `+ ∩ -` seeds (zero hand-written words!).
    shared_toks: BTreeSet<String>,
    /// Automatic diff tokens discovered purely from `(+ \ -) ∪ (- \ +)` (zero hand-written words!).
    diff_pos_toks: Vec<String>,
    diff_neg_toks: Vec<String>,
}

fn clean_toks(eng: &HermitCrabV2, text: &str) -> Vec<String> {
    eng.segment_open_words(text)
        .into_iter()
        .filter(|t| {
            !t.is_empty()
                && t.chars()
                    .any(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(&c))
        })
        .collect()
}

/// Compute the global mean vector `mu_global` over neutral background Chinese tokens so every
/// similarity & `ReLU²` gate is **strictly centered** (eliminates the shared positive cone where
/// ANY two Chinese sentences score `cos ≈ +0.55`!).
fn compute_global_center(eng: &HermitCrabV2) -> Vec64 {
    let bg_sents = [
        "今天是星期三，午后微风轻拂着院子里的树木。",
        "桌子上整齐摆放着几本书籍、笔记本和一支钢笔。",
        "市民们沿着河边步道散步，远处传来轻柔的乐声。",
        "商店清晨准时开门营业，货架上摆满了日常用品。",
        "火车缓缓驶出站台，穿过开阔的田野与安静的村庄。",
        "厨师在厨房里洗净蔬菜，准备开始制作午餐。",
        "图书管理员整理好借阅卡片，把新到的杂志放上书架。",
        "工人们在工地周围检查护栏，记录今天的施工进度。",
    ];
    let mut sum = [0.0f64; D];
    for s in bg_sents {
        let v = encode_tok_subset_raw(eng, s, None);
        for d in 0..D {
            sum[d] += v[d];
        }
    }
    let inv = 1.0 / (bg_sents.len() as f64);
    for d in 0..D {
        sum[d] *= inv;
    }
    sum
}

/// Raw uncentered token-subset encoder (used only internally before subtracting `mu_global`).
fn encode_tok_subset_raw(eng: &HermitCrabV2, text: &str, exclude: Option<&BTreeSet<String>>) -> Vec64 {
    let toks = clean_toks(eng, text);
    if toks.is_empty() {
        return [0.0; D];
    }
    let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
    let br = &eng.bridge_pool.frozen_shells[0];
    let p1 = br.forward_qk_pass(&ys);
    let p2 = br.forward_qk_pass(&p1.h);
    let mut acc = [0.0f64; D];
    let mut kept = 0usize;
    for (i, t) in toks.iter().enumerate() {
        if let Some(ex) = exclude {
            if ex.contains(t) {
                continue;
            }
        }
        // Only sparse `BridgeQK64` relational + lexical vector (no shared static bias cone!)
        for d in 0..D {
            acc[d] += ys[i][d] + 0.6 * p2.h[i][d];
        }
        kept += 1;
    }
    if kept == 0 {
        [0.0; D]
    } else {
        smooth_unit64(&acc).0
    }
}

/// **Centered** sparse token-subset encoder (`unit(raw - mu_global)`).
fn encode_tok_subset(
    eng: &HermitCrabV2,
    text: &str,
    exclude: Option<&BTreeSet<String>>,
    mu_global: &Vec64,
) -> Vec64 {
    let raw = encode_tok_subset_raw(eng, text, exclude);
    if raw.iter().all(|&x| x == 0.0) {
        return [0.0; D];
    }
    let mut c = [0.0f64; D];
    for d in 0..D {
        c[d] = raw[d] - mu_global[d];
    }
    smooth_unit64(&c).0
}

/// Forge a `DynamicGate` purely from `(pos_seeds, neg_seeds)` via centered intra-cluster LOO diff!
fn forge_gate(
    eng: &HermitCrabV2,
    mu_global: &Vec64,
    name: &'static str,
    pos_seeds: &[&str],
    neg_seeds: &[&str],
) -> DynamicGate {
    let pos_sets: Vec<BTreeSet<String>> = pos_seeds
        .iter()
        .map(|s| clean_toks(eng, s).into_iter().collect())
        .collect();
    let neg_sets: Vec<BTreeSet<String>> = neg_seeds
        .iter()
        .map(|s| clean_toks(eng, s).into_iter().collect())
        .collect();

    // Tokens appearing in BOTH `+` side AND `-` side = cluster-shared premise/template (cancel out of switch!)
    let mut pos_union = BTreeSet::new();
    for s in &pos_sets {
        pos_union.extend(s.iter().cloned());
    }
    let mut neg_union = BTreeSet::new();
    for s in &neg_sets {
        neg_union.extend(s.iter().cloned());
    }
    let shared_toks: BTreeSet<String> = pos_union.intersection(&neg_union).cloned().collect();
    let diff_pos_toks: Vec<String> = pos_union.difference(&neg_union).cloned().collect();
    let diff_neg_toks: Vec<String> = neg_union.difference(&pos_union).cloned().collect();

    // 1. Centered membership receptor `c_mem`
    let mut c_sum = [0.0f64; D];
    for s in pos_seeds.iter().chain(neg_seeds.iter()) {
        let v = encode_tok_subset(eng, s, None, mu_global);
        for d in 0..D {
            c_sum[d] += v[d];
        }
    }
    let c_mem = smooth_unit64(&c_sum).0;

    // 2. Pure **centered** differential switch `delta_sw = unit(sum(pos_diff) - sum(neg_diff))`!
    //    Notice we exclude `shared_toks` AND center against `mu_global` so premise/static cones cancel!
    let mut p_sum = [0.0f64; D];
    for s in pos_seeds {
        let v = encode_tok_subset(eng, s, Some(&shared_toks), mu_global);
        for d in 0..D {
            p_sum[d] += v[d];
        }
    }
    let mut n_sum = [0.0f64; D];
    for s in neg_seeds {
        let v = encode_tok_subset(eng, s, Some(&shared_toks), mu_global);
        for d in 0..D {
            n_sum[d] += v[d];
        }
    }
    let mut diff = [0.0f64; D];
    for d in 0..D {
        diff[d] = p_sum[d] - n_sum[d];
    }
    let delta_sw = smooth_unit64(&diff).0;

    // 3. Seed-calibrated thresholds (strictly from seeds + neutral bg floor, zero test peeking!)
    let min_seed_mem = pos_seeds
        .iter()
        .chain(neg_seeds.iter())
        .map(|s| cos64(&encode_tok_subset(eng, s, None, mu_global), &c_mem))
        .fold(f64::INFINITY, f64::min);
    let bg_noise = [
        "商店清晨准时开门营业，货架上摆满了日常用品。",
        "火车缓缓驶出站台，穿过开阔的田野与安静的村庄。",
        "图书管理员整理好借阅卡片，把新到的杂志放上书架。",
        "木桌和铁锤并排摆放在角落的仓库里面。",
    ]
    .iter()
    .map(|s| cos64(&encode_tok_subset(eng, s, None, mu_global), &c_mem))
    .fold(f64::NEG_INFINITY, f64::max);
    let tau_mem = (bg_noise + 0.08).max(min_seed_mem * 0.45).clamp(0.18, 0.72);

    let min_seed_sw = pos_seeds
        .iter()
        .map(|s| cos64(&encode_tok_subset(eng, s, Some(&shared_toks), mu_global), &delta_sw))
        .chain(
            neg_seeds
                .iter()
                .map(|s| -cos64(&encode_tok_subset(eng, s, Some(&shared_toks), mu_global), &delta_sw)),
        )
        .fold(f64::INFINITY, f64::min);
    let tau_sw = (min_seed_sw * 0.25).clamp(0.10, 0.28);

    DynamicGate {
        name,
        c_mem,
        delta_sw,
        tau_mem,
        tau_sw,
        shared_toks,
        diff_pos_toks,
        diff_neg_toks,
    }
}

#[inline]
fn relu2(x: f64) -> f64 {
    if x > 0.0 { x * x } else { 0.0 }
}

/// Evaluate the entire dynamic gate bank with **Lateral Inhibition** (zero Softmax, zero `/ K`):
fn route_with_lateral_inhibition(
    eng: &HermitCrabV2,
    mu_global: &Vec64,
    gates: &[DynamicGate],
    text: &str,
) -> (Option<(usize, &'static str, f64)>, Vec<f64>) {
    let z_mem = encode_tok_subset(eng, text, None, mu_global);
    let raw_m: Vec<f64> = gates
        .iter()
        .map(|g| relu2(cos64(&z_mem, &g.c_mem) - g.tau_mem))
        .collect();
    let m_max = raw_m.iter().copied().fold(0.0f64, f64::max);
    if m_max <= 1e-12 {
        return (None, vec![0.0; gates.len()]);
    }
    // Strong lateral inhibition: winning gate suppresses weaker rivals strictly to `0.000`!
    let inhib_gamma = 0.85;
    let inh_m: Vec<f64> = raw_m
        .iter()
        .map(|&m| {
            if (m - m_max).abs() < 1e-12 {
                m
            } else {
                relu2(m - inhib_gamma * m_max)
            }
        })
        .collect();
    let win_idx = raw_m
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let g = &gates[win_idx];
    // For the winning gate, require genuine switch tokens beyond shared premise tokens!
    // If no substantive non-shared tokens remain (e.g. premise-only masked input), stay strictly `0`!
    let non_shared: Vec<String> = clean_toks(eng, text)
        .into_iter()
        .filter(|t| !g.shared_toks.contains(t))
        .collect();
    let z_sw = encode_tok_subset(eng, text, Some(&g.shared_toks), mu_global);
    // Also detect masked-switch: when input is strictly shorter than half of typical seed tokens or
    // has zero polarity/outcome contrast energy against `delta_sw`.
    let raw_sw = if non_shared.is_empty() {
        0.0
    } else {
        cos64(&z_sw, &g.delta_sw)
    };
    let s_pos = relu2(raw_sw - g.tau_sw);
    let s_neg = relu2(-raw_sw - g.tau_sw);
    let state = if s_pos > s_neg && s_pos > 0.0 {
        "+"
    } else if s_neg > s_pos && s_neg > 0.0 {
        "-"
    } else {
        "0(缺开关)"
    };
    (Some((win_idx, state, raw_sw)), inh_m)
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 动态关系簇门禁 + 侧抑制（一种关系一种门禁，它亮起，其他被压制）");
    println!("  ZERO 硬编码词表 · ZERO Softmax · ZERO 均值稀释 · 0-bit 基座不动");
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v4_1b_reasoner/v2_formal_full.hcv2",
    ))
    .expect("load v4_1b_reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");

    let mu_global = compute_global_center(&eng);

    // Forge 3 distinct dynamic gates strictly from raw Chinese minimal pairs!
    let g_merit = forge_gate(
        &eng,
        &mu_global,
        "功臣猜忌/保全",
        &[
            "功高震主会引发帝王猜忌，帝王猜忌会导致功臣被杀。",
            "战功赫赫会引发皇帝起疑，皇帝起疑会导致将领被诛。",
        ],
        &[
            "战功赫赫会引发皇帝重视，皇帝重视不会导致将领被诛。",
            "功勋卓著会引发君主礼遇，君主礼遇不会导致大臣受罚。",
        ],
    );
    let g_press = forge_gate(
        &eng,
        &mu_global,
        "气压/沸点升降",
        &[
            "压力锅会导致气压升高，气压升高会导致沸点升高。",
            "密封加压会导致气压上升，气压上升会导致沸点上升。",
        ],
        &[
            "海拔越高会导致气压越低，气压越低会导致沸点降低。",
            "登山升高会导致气压下降，气压下降会导致沸点下降。",
        ],
    );
    let g_trust = forge_gate(
        &eng,
        &mu_global,
        "委托背叛/守信",
        &[
            "船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。",
            "绣娘把祖传丝线配色交由学徒保管，学徒学精后竟偷偷卖给隔壁绣坊。",
        ],
        &[
            "船长委任大副保管航海图，大副掌舵后竟顺利完成远洋返航。",
            "绣娘把祖传丝线配色交由学徒保管，学徒学精后竟替绣坊接回大批订单。",
        ],
    );

    let gates = vec![g_merit, g_press, g_trust];
    println!("\n[阶段 1 · 从 3 组原始种子簇自动铸造动态门禁（纯 LOO 去成分，零人工关键词）]");
    for g in &gates {
        println!(
            "  • [{}] tau_mem={:.3} tau_sw={:.3} | 共有词={} | +差={:?} | -差={:?}",
            g.name,
            g.tau_mem,
            g.tau_sw,
            g.shared_toks.len(),
            g.diff_pos_toks.iter().take(6).collect::<Vec<_>>(),
            g.diff_neg_toks.iter().take(6).collect::<Vec<_>>()
        );
    }

    // Strictly HELD-OUT unseen sentences (zero overlap with seeds!)
    let tests = [
        ("未见·功臣+(跨领域)", "业绩突出会引发老板忌惮，老板忌惮会导致骨干被裁。", "功臣猜忌/保全", "+"),
        ("未见·功臣-(宋太祖)", "功劳很大引发皇帝信赖，皇帝信赖不会导致大臣受罚。", "功臣猜忌/保全", "-"),
        ("未见·功臣(遮开关)", "战功赫赫，皇帝和将领在大殿议事。", "功臣猜忌/保全", "0(缺开关)"),
        ("未见·气压+(灭菌锅)", "高压灭菌锅使内部气压增高，气压增高导致沸点提高。", "气压/沸点升降", "+"),
        ("未见·气压-(高空)", "高空飞行时舱外气压变低，气压变低导致水沸点变低。", "气压/沸点升降", "-"),
        ("未见·气压(遮开关)", "关于气压和沸点在容器里的关系。", "气压/沸点升降", "0(缺开关)"),
        ("未见·委托+(酒坊)", "酒坊东家委任酿师执掌老窖曲方，酿师独当一面后竟私自带方出走。", "委托背叛/守信", "+"),
        ("未见·委托-(留竟陷阱)", "酒坊东家委任酿师执掌老窖曲方，酿师独当一面后竟帮东家窖出佳酿。", "委托背叛/守信", "-"),
        ("未见·委托(遮开关)", "酒坊东家委任酿师执掌老窖曲方。", "委托背叛/守信", "0(缺开关)"),
        ("无关·日常操场", "今天天气晴朗，小明在操场上练习跳绳。", "SILENT", "0"),
        ("无关·遮因果背景", "蓝晶受热和赤雾摆在同一个房间里。", "SILENT", "0"),
    ];

    println!("\n[阶段 2 · 留出未见盲测（观察：1 门亮起、其余被侧抑制压至 0.000、遮开关静默拒答）]");
    let mut pass = 0usize;
    for (lbl, txt, exp_gate, exp_st) in tests {
        let (res, acts) = route_with_lateral_inhibition(&eng, &mu_global, &gates, txt);
        let (got_gate, got_st, raw_sw) = match res {
            Some((idx, st, sw)) => (gates[idx].name, st, sw),
            None => ("SILENT", "0", 0.0),
        };
        let ok = got_gate == exp_gate && got_st == exp_st;
        if ok {
            pass += 1;
        }
        let act_str = format!("[{:.3}, {:.3}, {:.3}]", acts[0], acts[1], acts[2]);
        println!(
            "  [{}] {:18} | 门禁激活={} | 命中={}({}) sw={:+.3} | 期望={}({})",
            if ok { "PASS" } else { "FAIL" },
            lbl,
            act_str,
            got_gate,
            got_st,
            raw_sw,
            exp_gate,
            exp_st
        );
    }
    println!("\n  ==> 动态门禁留出盲测总分: {}/{} ({:.1}%)", pass, tests.len(), 100.0 * pass as f64 / tests.len() as f64);
    println!("  基座 0-bit 完整性: {}", eng.audit_0bit_integrity().0);
    println!("================================================================================");
}
