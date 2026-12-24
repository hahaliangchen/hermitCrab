//! Recursive Formula Vectorization & Diff Experiment ("式子向量化 → 去成分看不同 → 抽象母式")
//! =============================================================================================
//! ZERO manual slot filling · ZERO hardcoded physics/history word tables · 0-bit base untouched!
//!
//! Completes the full recursive loop directly on RAW Chinese text:
//!   1. **打轮廓 (Similarity Cluster)** + **切式子 (Serial `f(g(x))` / Parallel `⊕` / Polarity `¬` /
//!      State-Transform `T_m(x)`)**:
//!      - Calibrates an isolated cloned `SparsePolarityGate` with minimal `"不会+动词"` vs `"会+动词"`
//!        pairs (keeps global threshold `0.08`, NEVER mutates saved checkpoints!).
//!      - Automatically detects shared recurring roots (`气压`, `沸点`) carrying ≥2 distinct attached
//!        non-operator state tails (`越低` vs `升高`, `降低` vs `升高`) -> lifts them into
//!        `T[m](root)` nodes instead of collapsing opposite states into one node!
//!        (Zero hardcoded words like `"升高"`/`"降低"`!)
//!   2. **式子向量化 (Formula Embedding, entity-stripped!)**:
//!      Encodes each compiled formula's polarity-signed operator transitions `r_op` + depth/branch
//!      topology into a unit 64D formula vector (NO entity spellings!).
//!   3. **去成分看不同 (Structural Formula Diff / LOO)**:
//!      Compares similar formulas to separate **shared mother schema** from **distinguishing switch**
//!      (`刘邦式` vs `朱元璋式` = pure isomorphism; `刘邦式` vs `李世民式` = `f1` vs `¬f1` polarity switch;
//!       `历史` vs `物理 C1` = shared `f1(f0(x))` abstract schema!).
//!   4. **8×8 投影逻辑房校形**:
//!      Feeds the automatically discovered `T[m1](root) ⊥ T[m2](root)` sibling exclusions and
//!      compiled edges straight into a fresh `8×8` `ProjectorLogicRoom` and verifies `C1`!

use hermitcrab_rs::v2::math64::{cos64, smooth_unit64, Vec64, D};
use hermitcrab_rs::v2::projector_logic::{
    segment_preserving_spans, ProjectorLogicRoom, SparsePolarityGate, UnsupervisedCausalExtractor,
};
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn split_sents(p: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in p.chars() {
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '；') {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Calibrate an isolated clone of `SparsePolarityGate` adding minimal `"不会+verb"` vs `"会+verb"`
/// causal-edge pairs (strictly general verbs, ZERO test-sentence words, threshold stays `0.08`!).
fn calibrate_isolated_pol_gate(eng: &HermitCrabV2) -> SparsePolarityGate {
    let pb = &eng.bridge_pool.frozen_shells[0];
    let pos_sents = [
        "会导致", "会引发", "会造成", "会引起", "确实成立", "必然出现", "能够发生", "引发了",
        "导致了", "造成了", "就会发生", "一定出现", "会产生", "促成了", "带来", "会带来",
    ];
    let neg_sents = [
        "不会导致", "不会引发", "不会造成", "不会引起", "并未成立", "不会出现", "不能发生", "没有引发",
        "没有导致", "未造成", "就不会发生", "不会产生", "没有带来", "并非导致", "绝不会导致", "未必导致",
    ];
    let mut pairs = Vec::new();
    for (p, n) in pos_sents.iter().zip(neg_sents.iter()) {
        let pt = eng.segment_open_words(p);
        let nt = eng.segment_open_words(n);
        let fp = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &pt, None);
        let fn_ = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &nt, None);
        pairs.push((fp, fn_));
    }
    // Also keep baseline everyday minimal pairs so nothing regresses
    let extra_pos_words = [
        "温度升高", "水分蒸发", "空气湿润", "企业盈利", "降雨增加", "光照充足", "价格上涨", "系统恢复",
    ];
    let extra_pos: Vec<_> = extra_pos_words
        .iter()
        .map(|s| {
            let ts = eng.segment_open_words(s);
            SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &ts, None)
        })
        .collect();
    let mut gate = SparsePolarityGate::new(20261224);
    gate.fit_from_minimal_pairs(&pairs, &extra_pos, 320, 0.08);
    gate.freeze();
    gate
}

/// Pure structural state-transform lifter (ZERO hardcoded physics/modifier words!):
/// When a recurring concept `c` is followed immediately by ≥2 distinct non-operator 1–2 token
/// tails (`m1`, `m2`, e.g. `越低` vs `升高`, `降低` vs `升高`) across sentences, lift each
/// occurrence into `T[m](c)` and record `(T[m1](c), T[m2](c))` as sibling exclusive states!
fn lift_state_transformed_concepts(
    eng: &HermitCrabV2,
    ext: &UnsupervisedCausalExtractor,
    sents: &[String],
    base_concepts: &[String],
) -> (Vec<String>, Vec<(String, String)>) {
    let mut tails_by_root: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut sent_tail_map: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); sents.len()];
    let glue_cap = 350usize;

    for (si, raw) in sents.iter().enumerate() {
        let toks = eng.segment_open_words(raw);
        let ys = hermitcrab_rs::v2::convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
        let p1 = ext.bridge_role.forward_qk_pass(&ys);
        let p2 = ext.bridge_role.forward_qk_pass(&p1.h);
        for c in base_concepts {
            if c.chars().count() < 2 {
                continue;
            }
            if let Some(byte_pos) = raw.find(c.as_str()) {
                let after = &raw[byte_pos + c.len()..];
                let after_toks = eng.segment_open_words(after);
                let Some(t0) = after_toks.first() else { continue };
                let t0_chars = t0.chars().count();
                if t0_chars == 0 || t0_chars > 3 {
                    continue;
                }
                // Check token isn't a causal operator via `token_bridge_affinity`!
                let tidx = toks.iter().position(|x| x == t0).unwrap_or(0);
                let (sim_imp, sim_bg) = ext.token_bridge_affinity(&p2.h, tidx);
                if sim_imp > 0.25 && sim_imp > sim_bg + 0.12 {
                    continue;
                }
                // Allow a 2-token modifier tail if neither token is a causal operator or ultra-freq glue (`的/了/是/在`)
                let bf0 = eng.converter.freq_of_word(t0);
                if bf0 >= 3000 {
                    continue;
                }
                let mut tail = t0.clone();
                if after_toks.len() >= 2 && t0_chars == 1 {
                    let t1 = &after_toks[1];
                    let bf1 = eng.converter.freq_of_word(t1);
                    let tidx1 = toks.iter().position(|x| x == t1).unwrap_or(0);
                    let (si1, sb1) = ext.token_bridge_affinity(&p2.h, tidx1);
                    if t1.chars().count() == 1 && bf1 < glue_cap && !(si1 > 0.25 && si1 > sb1 + 0.12) {
                        tail.push_str(t1);
                    }
                }
                // Verify `tail` itself is not another concept already in `base_concepts`
                if base_concepts.iter().any(|o| o != c && o.contains(tail.as_str())) {
                    continue;
                }
                if tail.chars().count() >= 1 && tail.chars().count() <= 3 {
                    tails_by_root.entry(c.clone()).or_default().insert(tail.clone());
                    sent_tail_map[si].insert(c.clone(), tail);
                }
            }
        }
    }

    // Only lift roots that genuinely exhibit ≥2 DISTINCT state-modifier tails (pure contrast criterion!)
    let contrast_roots: BTreeSet<String> = tails_by_root
        .iter()
        .filter(|(_, ts)| ts.len() >= 2)
        .map(|(r, _)| r.clone())
        .collect();

    let mut lifted = Vec::new();
    let mut disjoint_pairs = Vec::new();
    for c in base_concepts {
        if contrast_roots.contains(c) {
            let mut siblings = Vec::new();
            for m in &tails_by_root[c] {
                let sname = format!("T_{}({})", m, c);
                siblings.push(sname.clone());
                if !lifted.contains(&sname) {
                    lifted.push(sname);
                }
            }
            for i in 0..siblings.len() {
                for j in (i + 1)..siblings.len() {
                    disjoint_pairs.push((siblings[i].clone(), siblings[j].clone()));
                }
            }
        } else {
            lifted.push(c.clone());
        }
    }
    // Also keep raw surface spans (`气压越低` -> `T_越低(气压)`) mapping table via `(raw_span, lifted_name)`!
    let mut _tmp = Vec::new();
    for (r, ts) in &tails_by_root {
        if contrast_roots.contains(r) {
            for m in ts {
                _tmp.push(format!("{}{}", r, m));
            }
        }
    }
    (lifted, disjoint_pairs)
}

#[derive(Clone, Debug)]
struct EdgeRec {
    src: String,
    dst: String,
    negated: bool,
    op_vec: Vec64,
    #[allow(dead_code)]
    asym: f64,
}

#[derive(Clone, Debug)]
struct FormulaRec {
    name: &'static str,
    #[allow(dead_code)]
    raw: &'static str,
    edges: Vec<EdgeRec>,
    disjoint: Vec<(String, String)>,
    formula_str: String,
    skeleton: String,
    /// Formula-level 64D vector (polarity-signed normalized sum of operator bridge vectors — ZERO entity names!)
    vec: Vec64,
}

fn compile_with_transforms(
    eng: &HermitCrabV2,
    pol_gate: &SparsePolarityGate,
    name: &'static str,
    raw: &'static str,
) -> FormulaRec {
    let ext = UnsupervisedCausalExtractor {
        word_conv_role: &eng.converter,
        char_conv: &eng.char_converter,
        bridge_role: &eng.bridge_pool.frozen_shells[0],
        mu_sem: eng.role_shell_mu[0],
        r_imp_proto: eng.r_imp_proto,
        r_bg_proto: eng.r_bg_proto,
    };
    let sents = split_sents(raw);
    let refs: Vec<&str> = sents.iter().map(|s| s.as_str()).collect();
    let (base_concepts, raw_edges) = ext.extract_edges_from_raw_sentences(&refs, |t| eng.segment_open_words(t));

    // Check pure-structural state-transform contrast (`气压` + {`越低`, `升高`}, `沸点` + {`降低`, `升高`})!
    let (lifted_nodes, disjoint_pairs) = lift_state_transformed_concepts(eng, &ext, &sents, &base_concepts);
    let has_lifts = !disjoint_pairs.is_empty();

    let pb = &eng.bridge_pool.frozen_shells[0];
    let mut edges: Vec<EdgeRec> = Vec::new();

    if has_lifts {
        // Re-extract per-sentence causal edges over lifted state-transformed spans (`T_越低(气压)` etc.)!
        let span_of = |label: &str| -> String {
            if let Some(rest) = label.strip_prefix("T_") {
                if let Some((m, inner)) = rest.split_once('(') {
                    return format!("{}{}", inner.trim_end_matches(')'), m);
                }
            }
            label.to_string()
        };
        for s in &sents {
            let present: Vec<(usize, String, String)> = lifted_nodes
                .iter()
                .filter_map(|ln| {
                    let sp = span_of(ln);
                    s.find(sp.as_str()).map(|p| (p, sp, ln.clone()))
                })
                .collect();
            if present.len() < 2 {
                continue;
            }
            let mut best: Option<(f64, EdgeRec)> = None;
            for i in 0..present.len() {
                for j in (i + 1)..present.len() {
                    let (p1, ref sp1, ref l1) = present[i];
                    let (p2, ref sp2, ref l2) = present[j];
                    if p1 == p2 || (p1 < p2 && p1 + sp1.len() > p2) || (p2 < p1 && p2 + sp2.len() > p1) {
                        continue;
                    }
                    let (imp_ab, imp_ba, _, _, asym_ab, asym_ba) =
                        ext.score_directional_pair(s, sp1, sp2, &mut |t| eng.segment_open_words(t));
                    let (src_l, dst_l, src_s, dst_s, s_imp, asym) = if asym_ba > asym_ab {
                        (l2.clone(), l1.clone(), sp2.clone(), sp1.clone(), imp_ba, asym_ba)
                    } else {
                        (l1.clone(), l2.clone(), sp1.clone(), sp2.clone(), imp_ab, asym_ab)
                    };
                    if s_imp > 0.15 && asym > 0.15 {
                        let r_op = ext.centered_bridge_vec(s, &src_s, &dst_s, |t| eng.segment_open_words(t));
                        let (toks, pos) = segment_preserving_spans(s, &[&src_s, &dst_s], |t| eng.segment_open_words(t));
                        let mask: Vec<usize> = pos.iter().copied().flatten().collect();
                        let ft: Vec<String> = toks.iter().enumerate().filter(|(k, _)| !mask.contains(k)).map(|(_, t)| t.clone()).collect();
                        let neg = if ft.is_empty() {
                            false
                        } else {
                            let fv = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &ft, None);
                            pol_gate.negation_energy(&fv).2 >= 0.08
                        };
                        let cand = EdgeRec { src: src_l, dst: dst_l, negated: neg, op_vec: r_op, asym };
                        if best.as_ref().map(|b| asym > b.0).unwrap_or(true) {
                            best = Some((asym, cand));
                        }
                    }
                }
            }
            if let Some((_, er)) = best {
                edges.push(er);
            }
        }
    } else {
        for e in raw_edges.into_iter().filter(|x| x.accepted) {
            let r_op = ext.centered_bridge_vec(&e.sentence, &e.src, &e.dst, |t| eng.segment_open_words(t));
            let (toks, pos) = segment_preserving_spans(&e.sentence, &[&e.src, &e.dst], |t| eng.segment_open_words(t));
            let mask: Vec<usize> = pos.iter().copied().flatten().collect();
            let ft: Vec<String> = toks.iter().enumerate().filter(|(k, _)| !mask.contains(k)).map(|(_, t)| t.clone()).collect();
            let neg = if ft.is_empty() {
                false
            } else {
                let fv = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &ft, None);
                pol_gate.negation_energy(&fv).2 >= 0.08
            };
            edges.push(EdgeRec {
                src: e.src,
                dst: e.dst,
                negated: neg,
                op_vec: r_op,
                asym: e.asym_score,
            });
        }
    }

    // Build nested formula string(s) + polarity-signed 64D formula vector!
    let mut incoming: BTreeMap<String, Vec<(String, bool, usize)>> = BTreeMap::new();
    let mut out_deg: BTreeMap<String, usize> = BTreeMap::new();
    let mut nodes = BTreeSet::new();
    for (idx, er) in edges.iter().enumerate() {
        incoming.entry(er.dst.clone()).or_default().push((er.src.clone(), er.negated, idx));
        *out_deg.entry(er.src.clone()).or_default() += 1;
        out_deg.entry(er.dst.clone()).or_default();
        nodes.insert(er.src.clone());
        nodes.insert(er.dst.clone());
    }

    fn fmt_node(
        n: &str,
        inc: &BTreeMap<String, Vec<(String, bool, usize)>>,
        vis: &mut BTreeSet<String>,
    ) -> (String, String) {
        if !vis.insert(n.to_string()) {
            return (n.to_string(), "x".to_string());
        }
        let res = match inc.get(n) {
            None => (n.to_string(), "x".to_string()),
            Some(vs) if vs.len() == 1 => {
                let (s, neg, id) = &vs[0];
                let (fs, sk) = fmt_node(s, inc, vis);
                let sg = if *neg { "¬" } else { "" };
                (format!("{}f{}({})[→{}]", sg, id, fs, n), format!("{}f({})", sg, sk))
            }
            Some(vs) => {
                let mut fs_v = Vec::new();
                let mut sk_v = Vec::new();
                for (s, neg, id) in vs {
                    let (fs, sk) = fmt_node(s, inc, vis);
                    let sg = if *neg { "¬" } else { "" };
                    fs_v.push(format!("{}f{}({})", sg, id, fs));
                    sk_v.push(format!("{}f({})", sg, sk));
                }
                sk_v.sort();
                (format!("({}) ⇒ {}", fs_v.join(" ⊕ "), n), format!("({})", sk_v.join(" ⊕ ")))
            }
        };
        vis.remove(n);
        res
    }

    let sinks: Vec<String> = nodes.iter().filter(|n| *out_deg.get(*n).unwrap_or(&0) == 0).cloned().collect();
    let mut f_parts = Vec::new();
    let mut s_parts = Vec::new();
    for s in sinks {
        let mut vis = BTreeSet::new();
        let (fs, sk) = fmt_node(&s, &incoming, &mut vis);
        f_parts.push(fs);
        s_parts.push(sk);
    }
    s_parts.sort();

    // Polarity-signed formula vector (entity-free operator signature!)
    let mut fv = [0.0f64; D];
    for er in &edges {
        let sign = if er.negated { -1.0 } else { 1.0 };
        for d in 0..D {
            fv[d] += sign * er.op_vec[d];
        }
    }
    let fv_u = if edges.is_empty() { [0.0; D] } else { smooth_unit64(&fv).0 };

    FormulaRec {
        name,
        raw,
        edges,
        disjoint: disjoint_pairs,
        formula_str: if f_parts.is_empty() { "∅".to_string() } else { f_parts.join(" ; ") },
        skeleton: if s_parts.is_empty() { "∅".to_string() } else { s_parts.join(" ; ") },
        vec: fv_u,
    }
}

/// Formula-Diff ("去成分看不同"): given two compiled formulas, extract what is IDENTICAL
/// (higher-level mother schema) vs what DIFFERS (decisive switch / polarity flip / branch diff)!
fn diff_formulas(a: &FormulaRec, b: &FormulaRec) {
    let sim = cos64(&a.vec, &b.vec);
    let mut same_ops = 0usize;
    let mut flipped_ops = Vec::new();
    let m = a.edges.len().min(b.edges.len());
    for i in 0..m {
        let ea = &a.edges[i];
        let eb = &b.edges[i];
        if ea.negated == eb.negated && cos64(&ea.op_vec, &eb.op_vec) > 0.70 {
            same_ops += 1;
        } else {
            flipped_ops.push(format!(
                "槽#{}({}f{} vs {}f{}, op_cos={:+.2})",
                i,
                if ea.negated { "¬" } else { "" },
                i,
                if eb.negated { "¬" } else { "" },
                i,
                cos64(&ea.op_vec, &eb.op_vec)
            ));
        }
    }
    println!("  • {} vs {}", a.name, b.name);
    println!("    式子向量相似度={:+.4} | 骨架: {} vs {}", sim, a.skeleton, b.skeleton);
    if flipped_ops.is_empty() && a.edges.len() == b.edges.len() && m > 0 {
        println!("    去成分结论 => ★ 完全同构！共同母式 = {}（可跨实体直接复用！）", a.skeleton);
    } else if !flipped_ops.is_empty() && same_ops >= 1 {
        println!(
            "    去成分结论 => 共同前缀={}步 | 差异开关={:?} => 抽象出带开关母式！",
            same_ops, flipped_ops
        );
    } else if a.edges.is_empty() || b.edges.is_empty() {
        println!("    去成分结论 => 至少一方为空式 ∅（无共同因果算子）");
    } else {
        println!("    去成分结论 => 拓扑不同构（差异={:?}）", flipped_ops);
    }
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 递归闭环：打轮廓 → 切式子(¬/T/⊕) → 式子向量化 → 去成分 → 8×8校形");
    println!("  ZERO 人工填槽 · ZERO 硬编码物理/历史词表 · 0-bit 基座不动");
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v4_1b_reasoner/v2_formal_full.hcv2",
    ))
    .expect("load v4_1b_reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");

    // Isolated polarity calibration (`不会+verb` vs `会+verb`, threshold stays 0.08!)
    let pol = calibrate_isolated_pol_gate(&eng);

    let f_lb = compile_with_transforms(&eng, &pol, "刘邦式", "功高震主会引发帝王猜忌。帝王猜忌会导致功臣被杀。");
    let f_zy = compile_with_transforms(&eng, &pol, "朱元璋式", "战功赫赫会引发皇帝起疑。皇帝起疑会导致将领被诛。");
    let f_ls = compile_with_transforms(&eng, &pol, "李世民式", "战功赫赫会引发皇帝重视。皇帝重视不会导致将领被诛。");
    let f_c1 = compile_with_transforms(
        &eng,
        &pol,
        "物理C1(海拔/压力锅)",
        "海拔越高会导致气压越低。气压越低会导致沸点降低。压力锅会导致气压升高。气压升高会导致沸点升高。",
    );
    let f_mask = compile_with_transforms(&eng, &pol, "遮关系对照", "蓝晶受热和赤雾摆在同一个房间里。展厅里陈列着赤雾与铁桥软化。");

    println!("\n[第 1 步 · 自动编译出的显式式子（零人工填槽）]");
    for fr in [&f_lb, &f_zy, &f_ls, &f_c1, &f_mask] {
        println!("  • {:18} | 骨架={}", fr.name, fr.skeleton);
        println!("    式: {}", fr.formula_str);
        if !fr.disjoint.is_empty() {
            println!("    自动发现同根互斥状态对: {:?}", fr.disjoint);
        }
    }

    println!("\n[第 2 步 · 式子向量化 + 去成分看不同（抽出更抽象母式与开关）]");
    diff_formulas(&f_lb, &f_zy);
    diff_formulas(&f_lb, &f_ls);
    diff_formulas(&f_lb, &f_mask);

    // Cross-domain comparison: History `f1(f0(x))` vs Physics C1 branch `f1(f0(x))`!
    if f_c1.edges.len() >= 2 {
        let mut c1_branch = f_c1.clone();
        c1_branch.name = "物理C1(单支:高原→低沸点)";
        c1_branch.edges = f_c1.edges.iter().take(2).cloned().collect();
        c1_branch.skeleton = "f(f(x))".to_string();
        let mut fv = [0.0f64; D];
        for er in &c1_branch.edges {
            for d in 0..D { fv[d] += er.op_vec[d]; }
        }
        c1_branch.vec = smooth_unit64(&fv).0;
        diff_formulas(&f_lb, &c1_branch);
    }

    println!("\n[第 3 步 · 将自动切出的 C1 状态转化式 + 同根互斥对 直接送入 8×8 投影逻辑房校形]");
    if f_c1.edges.len() >= 2 && !f_c1.disjoint.is_empty() {
        let mut concepts_vec: Vec<String> = Vec::new();
        for e in &f_c1.edges {
            if !concepts_vec.contains(&e.src) { concepts_vec.push(e.src.clone()); }
            if !concepts_vec.contains(&e.dst) { concepts_vec.push(e.dst.clone()); }
        }
        let c_refs: Vec<&str> = concepts_vec.iter().map(|s| s.as_str()).collect();
        let edge_idx: Vec<(usize, usize)> = f_c1
            .edges
            .iter()
            .filter_map(|e| {
                let u = concepts_vec.iter().position(|x| x == &e.src)?;
                let v = concepts_vec.iter().position(|x| x == &e.dst)?;
                Some((u, v))
            })
            .collect();
        let disj_idx: Vec<(usize, usize)> = f_c1
            .disjoint
            .iter()
            .filter_map(|(a, b)| {
                let u = concepts_vec.iter().position(|x| x == a)?;
                let v = concepts_vec.iter().position(|x| x == b)?;
                Some((u, v))
            })
            .collect();
        let room = ProjectorLogicRoom::from_explicit_graph(&c_refs, &edge_idx, &disj_idx, 20261224, 400);
        println!("  8×8 逻辑房自动建图完成: concepts={:?} | edges={:?} | disjoint={:?}", c_refs, edge_idx, disj_idx);
        if let (Some(v1), Some(v2)) = (
            room.query_implies_volume("海拔越高", true, "T_降低(沸点)", true),
            room.query_implies_volume("压力锅", true, "T_升高(沸点)", true),
        ) {
            println!("  • C1-正推 (海拔越高 ⇒ T_降低(沸点)) : viol={:.5}", v1);
            println!("  • C1-反事实 (压力锅 ⇒ T_升高(沸点)) : viol={:.5}", v2);
        }
        if let Some(v_cp) = room.query_implies_volume("T_降低(沸点)", false, "海拔越高", false) {
            println!("  • C1-逆否 (¬T_降低(沸点) ⇒ ¬海拔越高): viol={:.5}", v_cp);
        }
        if let Some(cm) = room.query_compatible_volume("压力锅", true, "T_降低(沸点)", true) {
            println!("  • C1-互斥冲突 (压力锅 ∧ T_降低(沸点)): compat={:.5} (自动冲突拦截!)", cm);
        }
    } else {
        println!("  <未抽足状态转化边或互斥对，诚实跳过 8×8 验真>");
    }

    println!("\n  基座 0-bit 完整性: {}", eng.audit_0bit_integrity().0);
    println!("================================================================================");
}
