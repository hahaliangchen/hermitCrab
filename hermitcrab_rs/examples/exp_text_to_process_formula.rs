//! Zero-Slot Raw-Text → Nested Process Formula Compiler (`f(g(x)) ⊕ a(b(y))`)
//! =============================================================================
//! Directly tests the user's core breakthrough on **RAW natural Chinese text**
//! (ZERO manual slot filling, ZERO hardcoded verb/entity tables, ZERO cross-space
//! raw vector addition, 0-bit frozen `v4_1b_reasoner` + `512D` Hippocampus!):
//!
//!   - **Transform / Serial Composition `f(g(x))`**: when edge `u --f--> v` feeds its
//!     output node `v` directly into the next edge `v --h--> w`, compile into nested
//!     function composition `h(f(u))`!
//!   - **Process / Parallel Composition `f(g(x)) ⊕ a(b(y))`**: when independent root
//!     chains converge on the same sink node (without sharing output→input), keep them
//!     as **independent orthogonal branches** joined by `⊕` (meet/branch confluence,
//!     NEVER raw vector addition `v_A + v_B`!).
//!   - **Entity-Stripped Operator Vector `r_op`**: for every extracted edge `(u, v)`,
//!     compute the `BridgeQK64` LOO semantic bridge vector (`u` and `v` stripped out!),
//!     plus `SparsePolarityGate` sign (`+` / `¬`).
//!
//! Evaluates honestly on 4 raw Chinese scenarios:
//!   1. `Mirror 1` fictional chain (2-hop serial `f(g(x))` ⊕ parallel branch `h(y)`)
//!   2. `Mirror 5` financial chain (3-hop serial `f3(f2(f1(x)))` ⊕ 2 parallel branches)
//!   3. Real `.hrag` physics sentences (`C1`: 高原气压沸点 vs 压力锅)
//!   4. Raw Chinese history minimal contrasts (刘邦-韩信 vs 朱元璋-蓝玉 vs 李世民-功臣)
//!      + deliberate key-relation masking check!

use hermitcrab_rs::v2::math64::{cos64, Vec64};
use hermitcrab_rs::v2::projector_logic::{
    segment_preserving_spans, SparsePolarityGate, UnsupervisedCausalExtractor,
};
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

/// A compiled process-math AST node extracted automatically from raw text!
#[derive(Clone, Debug)]
enum ProcExpr {
    /// Root input variable (leaf concept discovered automatically by `v4_1b_reasoner`).
    Root(String),
    /// Serial function application `f(arg) -> out_node` (`op_vec` is entity-stripped 64D `r_sem`!).
    Apply {
        op_id: usize,
        negated: bool,
        arg: Box<ProcExpr>,
        out_node: String,
    },
    /// Parallel process confluence `branch_1 ⊕ branch_2 ⊕ ... -> target_node`
    /// (independent branches kept in separate slots — zero cross-space vector addition!).
    Confluence {
        branches: Vec<ProcExpr>,
        target: String,
    },
}

impl ProcExpr {
    fn fmt_compact(&self) -> String {
        match self {
            ProcExpr::Root(x) => x.clone(),
            ProcExpr::Apply {
                op_id,
                negated,
                arg,
                out_node,
            } => {
                let sg = if *negated { "¬" } else { "" };
                format!("{}f{}({})[→{}]", sg, op_id, arg.fmt_compact(), out_node)
            }
            ProcExpr::Confluence { branches, target } => {
                let ps: Vec<String> = branches.iter().map(|b| b.fmt_compact()).collect();
                format!("({}) ⇒ {}", ps.join(" ⊕ "), target)
            }
        }
    }

    /// Pure **entity-stripped operator signature** (`f_k` chain depth, polarity, and 64D `r_sem`
    /// vectors ONLY — zero leaf variable names leak into cross-entity comparison!).
    fn operator_skeleton(&self, op_vecs: &[Vec64]) -> (String, Vec<(bool, Vec64)>) {
        match self {
            ProcExpr::Root(_) => ("x".to_string(), Vec::new()),
            ProcExpr::Apply {
                op_id,
                negated,
                arg,
                ..
            } => {
                let (inner, mut vecs) = arg.operator_skeleton(op_vecs);
                let sg = if *negated { "¬" } else { "" };
                vecs.push((*negated, op_vecs[*op_id]));
                (format!("{}f({})", sg, inner), vecs)
            }
            ProcExpr::Confluence { branches, .. } => {
                let mut parts = Vec::new();
                let mut vecs = Vec::new();
                for b in branches {
                    let (ps, pv) = b.operator_skeleton(op_vecs);
                    parts.push(ps);
                    vecs.extend(pv);
                }
                parts.sort();
                (format!("({})", parts.join(" ⊕ ")), vecs)
            }
        }
    }
}

struct CompiledParagraph {
    edges: Vec<(String, String, bool, f64, usize)>, // (src, dst, negated, asym, op_id)
    op_vecs: Vec<Vec64>,
    formulas: Vec<ProcExpr>,
    all_nodes: Vec<String>,
}

impl fmt::Display for CompiledParagraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, fm) in self.formulas.iter().enumerate() {
            writeln!(f, "    式#{}: {}", i + 1, fm.fmt_compact())?;
        }
        Ok(())
    }
}

fn compile_raw_text(eng: &HermitCrabV2, paragraph: &str) -> CompiledParagraph {
    let ext = UnsupervisedCausalExtractor {
        word_conv_role: &eng.converter,
        char_conv: &eng.char_converter,
        bridge_role: &eng.bridge_pool.frozen_shells[0],
        mu_sem: eng.role_shell_mu[0],
        r_imp_proto: eng.r_imp_proto,
        r_bg_proto: eng.r_bg_proto,
    };

    let mut sents: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in paragraph.chars() {
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '；') {
            let t = cur.trim();
            if !t.is_empty() {
                sents.push(t.to_string());
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        sents.push(cur.trim().to_string());
    }
    let refs: Vec<&str> = sents.iter().map(|s| s.as_str()).collect();
    let (all_nodes, raw_edges) = ext.extract_edges_from_raw_sentences(&refs, |t| eng.segment_open_words(t));

    // Cluster or index entity-stripped operator vectors `r_sem` + polarity via `SparsePolarityGate`!
    let mut edges = Vec::new();
    let mut op_vecs = Vec::new();
    let pb = &eng.bridge_pool.frozen_shells[0];
    for e in raw_edges.into_iter().filter(|x| x.accepted) {
        let r_op = ext.centered_bridge_vec(&e.sentence, &e.src, &e.dst, |t| eng.segment_open_words(t));
        // Polarity of the sentence relation via the real trained `SparsePolarityGate` (zero hardcoded words!)
        let (toks, pos) = segment_preserving_spans(&e.sentence, &[&e.src, &e.dst], |t| eng.segment_open_words(t));
        let mask_set: Vec<usize> = pos.iter().copied().flatten().collect();
        let filt_toks: Vec<String> = toks
            .iter()
            .enumerate()
            .filter(|(i, _)| !mask_set.contains(i))
            .map(|(_, t)| t.clone())
            .collect();
        let negated = if filt_toks.is_empty() {
            false
        } else {
            let feats = SparsePolarityGate::extract_features(
                &eng.converter,
                &eng.char_converter,
                pb,
                &filt_toks,
                None,
            );
            eng.polarity_gate.negation_energy(&feats).2 >= 0.08
        };
        let op_id = op_vecs.len();
        op_vecs.push(r_op);
        edges.push((e.src, e.dst, negated, e.asym_score, op_id));
    }

    // Build directed graph: incoming edges per node + out-degree to find terminal sinks!
    let mut incoming: BTreeMap<String, Vec<(String, bool, usize)>> = BTreeMap::new();
    let mut out_deg: BTreeMap<String, usize> = BTreeMap::new();
    let mut nodes_set: BTreeSet<String> = BTreeSet::new();
    for (src, dst, neg, _, op_id) in &edges {
        incoming
            .entry(dst.clone())
            .or_default()
            .push((src.clone(), *neg, *op_id));
        *out_deg.entry(src.clone()).or_default() += 1;
        out_deg.entry(dst.clone()).or_default();
        nodes_set.insert(src.clone());
        nodes_set.insert(dst.clone());
    }

    fn build_node(
        node: &str,
        incoming: &BTreeMap<String, Vec<(String, bool, usize)>>,
        visited: &mut BTreeSet<String>,
    ) -> ProcExpr {
        if !visited.insert(node.to_string()) {
            return ProcExpr::Root(node.to_string());
        }
        let expr = match incoming.get(node) {
            None => ProcExpr::Root(node.to_string()),
            Some(incs) if incs.len() == 1 => {
                let (src, neg, op_id) = &incs[0];
                let arg = build_node(src, incoming, visited);
                ProcExpr::Apply {
                    op_id: *op_id,
                    negated: *neg,
                    arg: Box::new(arg),
                    out_node: node.to_string(),
                }
            }
            Some(incs) => {
                // Parallel process confluence `f(g(x)) ⊕ a(b(y))`!
                let mut branches = Vec::new();
                for (src, neg, op_id) in incs {
                    let arg = build_node(src, incoming, visited);
                    branches.push(ProcExpr::Apply {
                        op_id: *op_id,
                        negated: *neg,
                        arg: Box::new(arg),
                        out_node: node.to_string(),
                    });
                }
                ProcExpr::Confluence {
                    branches,
                    target: node.to_string(),
                }
            }
        };
        visited.remove(node);
        expr
    }

    let sinks: Vec<String> = nodes_set
        .iter()
        .filter(|n| *out_deg.get(*n).unwrap_or(&0) == 0)
        .cloned()
        .collect();
    let mut formulas = Vec::new();
    for s in sinks {
        let mut vis = BTreeSet::new();
        formulas.push(build_node(&s, &incoming, &mut vis));
    }

    CompiledParagraph {
        edges,
        op_vecs,
        formulas,
        all_nodes,
    }
}

/// Compare two compiled operator skeletons **WITHOUT comparing entity spellings**:
/// averages matched-depth polarity-signed cosine across operator vectors (`f_k`!).
fn compare_operator_chains(a: &CompiledParagraph, b: &CompiledParagraph) -> f64 {
    let (Some(fa), Some(fb)) = (a.formulas.first(), b.formulas.first()) else {
        return 0.0;
    };
    let (_, va) = fa.operator_skeleton(&a.op_vecs);
    let (_, vb) = fb.operator_skeleton(&b.op_vecs);
    if va.is_empty() || vb.is_empty() {
        return 0.0;
    }
    let m = va.len().min(vb.len());
    let mut acc = 0.0;
    for i in 0..m {
        let (na, ref ra) = va[va.len() - 1 - i];
        let (nb, ref rb) = vb[vb.len() - 1 - i];
        let sign = if na == nb { 1.0 } else { -1.0 };
        acc += sign * cos64(ra, rb);
    }
    acc / (m as f64)
}

fn flat_char_jaccard(a: &str, b: &str) -> f64 {
    let sa: BTreeSet<char> = a.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let sb: BTreeSet<char> = b.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let inter = sa.intersection(&sb).count() as f64;
    let uni = sa.union(&sb).count().max(1) as f64;
    inter / uni
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 零填槽：纯自然语言 → 嵌套式 `f(g(x)) ⊕ a(b(y))` 自动编译实验");
    println!("  基座: v4_1b_reasoner (0-bit frozen) · ZERO 手工填槽 · ZERO 写死词表");
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v4_1b_reasoner/v2_formal_full.hcv2",
    ))
    .expect("load v4_1b_reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");

    let scenarios = [
        (
            "1. Mirror 1 虚构世界（预期：2跳串行 ⊕ 并行分支）",
            "蓝晶受热会引发赤雾。赤雾会导致铁桥软化。地脉震动会导致铁桥软化。",
        ),
        (
            "2. Mirror 5 金融合规（预期：3跳串行 ⊕ 2条并行分支）",
            "企业虚增收入会引发财务造假。财务造假会导致审计爆雷。审计爆雷会导致股价崩盘。大股东清仓会导致股价崩盘。行业政策收紧会导致股价崩盘。",
        ),
        (
            "3. 真实 .hrag 物理常识（C1：高原低气压沸点 vs 压力锅高气压沸点）",
            "海拔越高会导致气压越低。气压越低会导致沸点降低。压力锅会导致气压升高。气压升高会导致沸点升高。",
        ),
        (
            "4. 遮关键关系对照（去掉所有因果动词，预期：拒边/空式！）",
            "蓝晶受热和赤雾摆在同一个房间里。展厅里陈列着赤雾与铁桥软化。",
        ),
    ];

    for (title, text) in scenarios {
        let cp = compile_raw_text(&eng, text);
        println!("\n[{}]", title);
        println!("  原文: {}", text);
        println!("  发现概念({}): {:?}", cp.all_nodes.len(), cp.all_nodes);
        println!("  自动抽边({}): {:?}", cp.edges.len(), cp.edges.iter().map(|(s, d, n, a, id)| format!("{}f{}:{}->{}({:+.2})", if *n {"¬"} else {""}, id, s, d, a)).collect::<Vec<_>>());
        if cp.formulas.is_empty() {
            println!("  编译结果: <空式 ∅ — 无有效因果/转化边，拒绝脑补!>");
        } else {
            print!("{}", cp);
            for (i, fm) in cp.formulas.iter().enumerate() {
                let (sk, _) = fm.operator_skeleton(&cp.op_vecs);
                println!("    去实体算子骨架#{}: {}", i + 1, sk);
            }
        }
    }

    // 5. Cross-entity isomorphism vs minimal counterfactual on RAW Chinese historical sentences!
    println!("\n[5. 纯文本历史对比（零人工填槽：刘邦—韩信 vs 朱元璋—蓝玉 vs 李世民—功臣）]");
    let t_liubang = "功高震主会引发帝王猜忌。帝王猜忌会导致功臣被杀。";
    let t_zhuyuanzhang = "战功赫赫会引发皇帝起疑。皇帝起疑会导致将领被诛。";
    let t_lishimin = "战功赫赫会引发皇帝重视。皇帝重视不会导致将领被诛。";
    let t_neutral = "将军和皇帝坐在同一间大殿里。大殿旁边陈列着兵符与盔甲。";

    let c_lb = compile_raw_text(&eng, t_liubang);
    let c_zy = compile_raw_text(&eng, t_zhuyuanzhang);
    let c_ls = compile_raw_text(&eng, t_lishimin);
    let c_nt = compile_raw_text(&eng, t_neutral);

    for (name, raw, cp) in [
        ("刘邦式", t_liubang, &c_lb),
        ("朱元璋式(同构换词)", t_zhuyuanzhang, &c_zy),
        ("李世民式(翻极性)", t_lishimin, &c_ls),
        ("中性陷阱(无关系)", t_neutral, &c_nt),
    ] {
        println!("  • {:16} | {}", name, raw);
        if cp.formulas.is_empty() {
            println!("    式: <空式 ∅>");
        } else {
            for fm in &cp.formulas {
                let (sk, _) = fm.operator_skeleton(&cp.op_vecs);
                println!("    式: {}  | 骨架={}", fm.fmt_compact(), sk);
            }
        }
    }

    println!("\n  [纯去实体算子链相似度 vs 扁平字面 Jaccard（对照「刘邦式」）]");
    for (name, raw, cp) in [
        ("朱元璋式(同构换词)", t_zhuyuanzhang, &c_zy),
        ("李世民式(翻极性)", t_lishimin, &c_ls),
        ("中性陷阱(无关系)", t_neutral, &c_nt),
    ] {
        let op_sim = compare_operator_chains(&c_lb, cp);
        let flat_sim = flat_char_jaccard(t_liubang, raw);
        println!(
            "    {:18} | 算子链相似度={:+.4} | 扁平字面 Jaccard={:.4}",
            name, op_sim, flat_sim
        );
    }

    println!("\n  初始/结束 0-bit: {}", eng.audit_0bit_integrity().0);
    println!("================================================================================");
}
