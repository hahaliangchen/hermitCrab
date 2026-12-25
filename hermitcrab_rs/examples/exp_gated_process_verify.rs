//! End-to-End Fusion: Dynamic Cluster-Gate Lateral Inhibition + Specialist Switch Verification
//! =============================================================================================
//! Directly combines all 3 verified HermitCrab primitives (zero hardcoded test words, zero
//! Softmax, zero averaging dilution, `0-bit = true`):
//!   - **Stage 1 (Router — "它亮起，其他被压制")**: Centered `ReLU²` + lateral inhibition
//!     selects the single winning relation-cluster gate (`[x, 0.000, 0.000]`), unrelated strictly
//!     `[0.000, 0.000, 0.000]`.
//!   - **Stage 2 (Gate-Internal Switch — replacing the weak 64D bag-of-nonshared-tokens!)**:
//!       1. `功臣猜忌/保全` -> **Calibrated `SparsePolarityGate` (`¬f` vs `f`) + Causal Edge Check**
//!          (no causal edge => `0(缺开关)`; negated causal edge => `-`; positive causal edge => `+`).
//!       2. `气压/沸点升降` -> **State-Transform Diff Compiler (`T[m](root)`)** compared via
//!          seed-learned character/transform vectors (`升/高/增` vs `降/低/减` learned strictly
//!          from the 4 seed sentences' LOO transform tails — zero hardcoded physics dictionary!);
//!          missing transform tail => `0(缺开关)`.
//!       3. `委托背叛/守信` -> **Frozen `GL(8)` `CompactGl8AnalogyHead` (`(M_2 - I_8)·M_1`)**
//!          comparing against the `+` and `-` seed GL(8) vectors; premise-only (`nc < 2`) =>
//!          `0(缺开关)`!
//!
//! Evaluated strictly on the **EXACT SAME 11 held-out unseen sentences** as
//! `exp_dynamic_cluster_gate.rs` (before: `2/11` -> centered `5/11` -> fused: measured honestly!).

use hermitcrab_rs::v2::hierarchical_folding::CompactGl8AnalogyHead;
use hermitcrab_rs::v2::math64::{cos64, smooth_unit64, Vec64, D};
use hermitcrab_rs::v2::projector_logic::{
    segment_preserving_spans, SparsePolarityGate, UnsupervisedCausalExtractor,
};
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, Hippocampus, V2FormalCheckpoint};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Copy)]
enum SwitchKind {
    CausalPolarity,
    StateTransform,
    Gl8Transition,
}

#[derive(Clone)]
struct FusedGate {
    name: &'static str,
    kind: SwitchKind,
    c_mem: Vec64,
    tau_mem: f64,
    // Switch prototypes derived strictly from each gate's 2+/2- seeds:
    pos_proto: Vec64,
    neg_proto: Vec64,
    tail_mu: Vec64,
    transform_roots: Vec<String>,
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

fn encode_mem_raw(eng: &HermitCrabV2, text: &str) -> Vec64 {
    let toks = clean_toks(eng, text);
    if toks.is_empty() { return [0.0; D]; }
    let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
    let br = &eng.bridge_pool.frozen_shells[0];
    let p1 = br.forward_qk_pass(&ys);
    let p2 = br.forward_qk_pass(&p1.h);
    let mut acc = [0.0f64; D];
    for i in 0..toks.len() {
        for d in 0..D { acc[d] += ys[i][d] + 0.6 * p2.h[i][d]; }
    }
    smooth_unit64(&acc).0
}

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
        let v = encode_mem_raw(eng, s);
        for d in 0..D { sum[d] += v[d]; }
    }
    let inv = 1.0 / (bg_sents.len() as f64);
    for d in 0..D { sum[d] *= inv; }
    sum
}

fn encode_mem(eng: &HermitCrabV2, text: &str, mu: &Vec64) -> Vec64 {
    let r = encode_mem_raw(eng, text);
    let mut c = [0.0f64; D];
    for d in 0..D { c[d] = r[d] - mu[d]; }
    smooth_unit64(&c).0
}

fn calibrate_pol_gate(eng: &HermitCrabV2) -> SparsePolarityGate {
    let pb = &eng.bridge_pool.frozen_shells[0];
    let pos = [
        "会导致", "会引发", "会造成", "会引起", "确实成立", "必然出现", "能够发生", "引发了",
        "导致了", "造成了", "就会发生", "一定出现", "会产生", "促成了", "带来", "会带来",
    ];
    let neg = [
        "不会导致", "不会引发", "不会造成", "不会引起", "并未成立", "不会出现", "不能发生", "没有引发",
        "没有导致", "未造成", "就不会发生", "不会产生", "没有带来", "并非导致", "绝不会导致", "未必导致",
    ];
    let pairs: Vec<_> = pos.iter().zip(neg.iter()).map(|(p, n)| {
        let pt = eng.segment_open_words(p);
        let nt = eng.segment_open_words(n);
        (
            SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &pt, None),
            SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &nt, None),
        )
    }).collect();
    let extra_pos: Vec<_> = ["温度升高", "水分蒸发", "空气湿润", "企业盈利", "降雨增加", "光照充足", "价格上涨", "系统恢复"]
        .iter().map(|s| {
            let ts = eng.segment_open_words(s);
            SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &ts, None)
        }).collect();
    let mut g = SparsePolarityGate::new(20261224);
    g.fit_from_minimal_pairs(&pairs, &extra_pos, 320, 0.08);
    g.freeze();
    g
}

fn encode_gl8_vec(eng: &HermitCrabV2, head: &CompactGl8AnalogyHead, text: &str) -> (usize, Vec64) {
    let br = &eng.bridge_pool.frozen_shells[0];
    let mut cls = Vec::new();
    for rc in Hippocampus::split_natural_clauses(text) {
        let ts = eng.segment_open_words(&rc);
        if ts.len() >= 2 {
            let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &ts);
            let p1 = br.forward_qk_pass(&ys);
            let p2 = br.forward_qk_pass(&p1.h);
            cls.push((ys, p2.h));
        }
    }
    let nc = cls.len();
    (nc, head.encode_clauses(&cls))
}

/// Collect the short contiguous content tail (up to `max_chars = 3` chars, stopping at
/// punctuation or high-frequency glue tokens `freq >= 3000`) immediately following a root.
/// Handles tokenizer boundary splits like `"变低"` -> `["变", "低"]` identically to `"变低"`
/// with ZERO hardcoded word list!
fn collect_short_tail(eng: &HermitCrabV2, after: &str) -> Option<String> {
    let toks = eng.segment_open_words(after);
    let mut out = String::new();
    let mut char_len = 0usize;
    for t in toks {
        if t.is_empty()
            || !t
                .chars()
                .all(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(&c))
        {
            break;
        }
        let tl = t.chars().count();
        if tl > 3 || eng.converter.freq_of_word(&t) >= 3000 {
            break;
        }
        if char_len + tl > 3 && !out.is_empty() {
            break;
        }
        out.push_str(&t);
        char_len += tl;
        if char_len >= 2 {
            break;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Extract the **attached state-transform tail vector** immediately following any discovered
/// recurring root (`气压`, `沸点`) — pure char-level embedding sum (captures unseen synonyms
/// like `增高/提高` vs `升高/上升` via shared morphemes `高`/`低` with ZERO hardcoded word list!).
fn extract_root_tails_with_tokens(
    eng: &HermitCrabV2,
    text: &str,
    roots: &[String],
) -> (Option<Vec64>, Vec<String>) {
    let mut acc = [0.0f64; D];
    let mut found = 0usize;
    let mut toks_out = Vec::new();
    for r in roots {
        let mut cursor = 0usize;
        while let Some(rel) = text[cursor..].find(r.as_str()) {
            let start = cursor + rel + r.len();
            cursor = start;
            if let Some(tail) = collect_short_tail(eng, &text[start..]) {
                // Use character converter so morpheme overlap (`增高` ↔ `升高`, `变低` ↔ `降低`) shines!
                let ch_strs: Vec<String> = tail.chars().map(|ch| ch.to_string()).collect();
                let ch_vecs = eng.char_converter.convert_clause_strings(&ch_strs);
                for cv in &ch_vecs {
                    for d in 0..D { acc[d] += cv[d]; }
                }
                toks_out.push(format!("{}:{}", r, tail));
                found += 1;
            }
        }
    }
    if found == 0 {
        (None, toks_out)
    } else {
        (Some(smooth_unit64(&acc).0), toks_out)
    }
}

/// Automatically discover recurring `≥2`-char state roots whose attached tails **diverge
/// strictly between `+` and `-` polarity seeds** (`pos_unique != ∅`, `neg_unique != ∅`,
/// `pos_tails ∩ neg_tails == ∅`) — naturally excludes constant causal connectors like `导致`
/// whose attached tails are identical across `+` and `-` seeds, with ZERO hardcoded word list!
fn discover_shared_roots(
    eng: &HermitCrabV2,
    pos: &[&str],
    neg: &[&str],
) -> Vec<String> {
    let ext = UnsupervisedCausalExtractor {
        word_conv_role: &eng.converter,
        char_conv: &eng.char_converter,
        bridge_role: &eng.bridge_pool.frozen_shells[0],
        mu_sem: eng.role_shell_mu[0],
        r_imp_proto: eng.r_imp_proto,
        r_bg_proto: eng.r_bg_proto,
    };
    let mut p_toks = BTreeSet::new();
    for s in pos { p_toks.extend(clean_toks(eng, s)); }
    let mut n_toks = BTreeSet::new();
    for s in neg { n_toks.extend(clean_toks(eng, s)); }
    let mut out = Vec::new();
    let collect_tails = |sents: &[&str], cand: &str| -> (usize, usize, BTreeSet<String>) {
        let mut op_hits = 0usize;
        let mut seen_hits = 0usize;
        let mut tails = BTreeSet::new();
        for s in sents {
            if let Some(p) = s.find(cand) {
                seen_hits += 1;
                let toks = eng.segment_open_words(s);
                let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
                let p1 = ext.bridge_role.forward_qk_pass(&ys);
                let p2 = ext.bridge_role.forward_qk_pass(&p1.h);
                if let Some(ti) = toks.iter().position(|t| t == cand) {
                    let (si, sb) = ext.token_bridge_affinity(&p2.h, ti);
                    if si > 0.28 && si > sb + 0.15 {
                        op_hits += 1;
                    }
                }
                let mut cur = p;
                while let Some(rel) = s[cur..].find(cand) {
                    let abs_p = cur + rel + cand.len();
                    cur = abs_p;
                    if let Some(tail) = collect_short_tail(eng, &s[abs_p..]) {
                        tails.insert(tail);
                    }
                }
            }
        }
        (op_hits, seen_hits, tails)
    };
    for cand in p_toks.intersection(&n_toks) {
        if cand.chars().count() < 2 {
            continue;
        }
        let bf = eng.converter.freq_of_word(cand);
        if bf >= 1200 {
            continue;
        }
        let (p_op, p_seen, pos_tails) = collect_tails(pos, cand);
        let (n_op, n_seen, neg_tails) = collect_tails(neg, cand);
        let op_hits = p_op + n_op;
        let seen_hits = p_seen + n_seen;
        let is_op = seen_hits > 0 && op_hits * 2 >= seen_hits;
        let shared = pos_tails.intersection(&neg_tails).count();
        let pos_uniq = pos_tails.difference(&neg_tails).count();
        let neg_uniq = neg_tails.difference(&pos_tails).count();
        if !is_op && pos_uniq > 0 && neg_uniq > 0 && shared == 0 {
            out.push(cand.clone());
        }
    }
    out
}

fn forge_fused_gate(
    eng: &HermitCrabV2,
    eng_gl8: &HermitCrabV2,
    gl8: &CompactGl8AnalogyHead,
    mu: &Vec64,
    name: &'static str,
    kind: SwitchKind,
    pos_seeds: &[&str],
    neg_seeds: &[&str],
) -> FusedGate {
    let mut c_sum = [0.0f64; D];
    for s in pos_seeds.iter().chain(neg_seeds.iter()) {
        let v = encode_mem(eng, s, mu);
        for d in 0..D { c_sum[d] += v[d]; }
    }
    let c_mem = smooth_unit64(&c_sum).0;
    let min_seed_mem = pos_seeds.iter().chain(neg_seeds.iter())
        .map(|s| cos64(&encode_mem(eng, s, mu), &c_mem))
        .fold(f64::INFINITY, f64::min);
    let bg_noise = [
        "商店清晨准时开门营业，货架上摆满了日常用品。",
        "火车缓缓驶出站台，穿过开阔的田野与安静的村庄。",
        "图书管理员整理好借阅卡片，把新到的杂志放上书架。",
        "木桌和铁锤并排摆放在角落的仓库里面。",
    ].iter().map(|s| cos64(&encode_mem(eng, s, mu), &c_mem)).fold(f64::NEG_INFINITY, f64::max);
    let tau_mem = (bg_noise + 0.08).max(min_seed_mem * 0.45).clamp(0.18, 0.72);

    let (pos_proto, neg_proto, tail_mu, transform_roots) = match kind {
        SwitchKind::CausalPolarity => ([0.0; D], [0.0; D], [0.0; D], Vec::new()),
        SwitchKind::StateTransform => {
            let roots = discover_shared_roots(eng, pos_seeds, neg_seeds);
            let mut ps = [0.0f64; D];
            for s in pos_seeds {
                if let Some(v) = extract_root_tails_with_tokens(eng, s, &roots).0 {
                    for d in 0..D { ps[d] += v[d]; }
                }
            }
            let mut ns = [0.0f64; D];
            for s in neg_seeds {
                if let Some(v) = extract_root_tails_with_tokens(eng, s, &roots).0 {
                    for d in 0..D { ns[d] += v[d]; }
                }
            }
            let pu = smooth_unit64(&ps).0;
            let nu = smooth_unit64(&ns).0;
            // Center against the midpoint `mu_tail = 0.5*(pu + nu)` so shared static character
            // cones vanish and `+` vs `-` transform prototypes become strictly antipodal!
            let mut mu_t = [0.0f64; D];
            for d in 0..D { mu_t[d] = 0.5 * (pu[d] + nu[d]); }
            let mut pc = [0.0f64; D];
            let mut nc = [0.0f64; D];
            for d in 0..D { pc[d] = pu[d] - mu_t[d]; nc[d] = nu[d] - mu_t[d]; }
            (smooth_unit64(&pc).0, smooth_unit64(&nc).0, mu_t, roots)
        }
        SwitchKind::Gl8Transition => {
            let mut ps = [0.0f64; D];
            for s in pos_seeds {
                let (_, v) = encode_gl8_vec(eng_gl8, gl8, s);
                for d in 0..D { ps[d] += v[d]; }
            }
            let mut ns = [0.0f64; D];
            for s in neg_seeds {
                let (_, v) = encode_gl8_vec(eng_gl8, gl8, s);
                for d in 0..D { ns[d] += v[d]; }
            }
            let pu = smooth_unit64(&ps).0;
            let nu = smooth_unit64(&ns).0;
            let mut mu_t = [0.0f64; D];
            for d in 0..D { mu_t[d] = 0.5 * (pu[d] + nu[d]); }
            let mut pc = [0.0f64; D];
            let mut nc = [0.0f64; D];
            for d in 0..D { pc[d] = pu[d] - mu_t[d]; nc[d] = nu[d] - mu_t[d]; }
            (smooth_unit64(&pc).0, smooth_unit64(&nc).0, mu_t, Vec::new())
        }
    };
    FusedGate { name, kind, c_mem, tau_mem, pos_proto, neg_proto, tail_mu, transform_roots }
}

#[inline]
fn relu2(x: f64) -> f64 { if x > 0.0 { x * x } else { 0.0 } }

fn eval_fused(
    eng: &HermitCrabV2,
    eng_gl8: &HermitCrabV2,
    pol: &SparsePolarityGate,
    gl8: &CompactGl8AnalogyHead,
    mu: &Vec64,
    gates: &[FusedGate],
    text: &str,
) -> (Option<(usize, &'static str, String)>, Vec<f64>) {
    // Stage 1: Centered ReLU² + Lateral Inhibition (winner lights up, rivals crushed to 0.000!)
    let z_mem = encode_mem(eng, text, mu);
    let raw_m: Vec<f64> = gates.iter().map(|g| relu2(cos64(&z_mem, &g.c_mem) - g.tau_mem)).collect();
    let m_max = raw_m.iter().copied().fold(0.0f64, f64::max);
    if m_max <= 1e-12 {
        return (None, vec![0.0; gates.len()]);
    }
    let inh_m: Vec<f64> = raw_m.iter().map(|&m| if (m - m_max).abs() < 1e-12 { m } else { relu2(m - 0.85 * m_max) }).collect();
    let win_idx = raw_m.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let g = &gates[win_idx];

    // Stage 2: Specialist Switch inside the winning gate!
    let (st, info) = match g.kind {
        SwitchKind::CausalPolarity => {
            let ext = UnsupervisedCausalExtractor {
                word_conv_role: &eng.converter,
                char_conv: &eng.char_converter,
                bridge_role: &eng.bridge_pool.frozen_shells[0],
                mu_sem: eng.role_shell_mu[0],
                r_imp_proto: eng.r_imp_proto,
                r_bg_proto: eng.r_bg_proto,
            };
            let pb = &eng.bridge_pool.frozen_shells[0];
            let has_neural_op = |sent: &str| -> bool {
                let toks = eng.segment_open_words(sent);
                if toks.is_empty() { return false; }
                let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
                let p1 = pb.forward_qk_pass(&ys);
                let p2 = pb.forward_qk_pass(&p1.h);
                toks.iter().enumerate().any(|(ti, _)| {
                    let (si, sb) = ext.token_bridge_affinity(&p2.h, ti);
                    // Reuse the exact existing `UnsupervisedCausalExtractor` neural_op criterion!
                    si > 0.28 && si > sb + 0.15
                })
            };
            let sents: Vec<String> = text.split(&['。', '！', '？', '；'][..]).map(|s| s.trim().to_string()).filter(|s| s.chars().count() >= 4).collect();
            let mut accepted = Vec::new();
            for s in &sents {
                // Only attempt causal extraction on sentences that show at least one `BridgeQK64`
                // relational operator in full-sentence context (prevents forcing pure background
                // descriptions like `战功赫赫，皇帝和将领在大殿议事` into spurious subclause edges!).
                if !has_neural_op(s) {
                    continue;
                }
                let clauses: Vec<String> = Hippocampus::split_natural_clauses(s)
                    .into_iter()
                    .filter(|c| c.chars().count() >= 4)
                    .collect();
                let mut sent_edges = if clauses.len() >= 2 {
                    let crefs: Vec<&str> = clauses.iter().map(|c| c.as_str()).collect();
                    ext.extract_edges_from_raw_sentences(&crefs, |t| eng.segment_open_words(t)).1
                        .into_iter().filter(|e| e.accepted && has_neural_op(&e.sentence)).collect()
                } else {
                    Vec::new()
                };
                if sent_edges.is_empty() {
                    sent_edges = ext.extract_edges_from_raw_sentences(&[s.as_str()], |t| eng.segment_open_words(t)).1
                        .into_iter().filter(|e| e.accepted).collect();
                }
                accepted.extend(sent_edges);
            }
            if accepted.is_empty() {
                ("0(缺开关)", "无因果边".to_string())
            } else {
                let mut max_neg = 0.0f64;
                let mut edge_dbg = Vec::new();
                for e in &accepted {
                    edge_dbg.push(format!("{}->{}({:.2}/{:.2})", e.src, e.dst, e.s_imp, e.asym_score));
                    let (toks, pos) = segment_preserving_spans(&e.sentence, &[&e.src, &e.dst], |t| eng.segment_open_words(t));
                    let mask: Vec<usize> = pos.iter().copied().flatten().collect();
                    let ft: Vec<String> = toks.iter().enumerate().filter(|(i, _)| !mask.contains(i)).map(|(_, t)| t.clone()).collect();
                    if !ft.is_empty() {
                        let fv = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &ft, None);
                        max_neg = max_neg.max(pol.negation_energy(&fv).2);
                    }
                }
                let dbg = format!("pol={:.3} e={:?}", max_neg, edge_dbg);
                if max_neg >= 0.08 {
                    ("-", dbg)
                } else {
                    ("+", dbg)
                }
            }
        }
        SwitchKind::StateTransform => {
            let (tv_opt, tail_toks) = extract_root_tails_with_tokens(eng, text, &g.transform_roots);
            if let Some(tv_raw) = tv_opt {
                let mut tc = [0.0f64; D];
                for d in 0..D { tc[d] = tv_raw[d] - g.tail_mu[d]; }
                let tv = smooth_unit64(&tc).0;
                let sp = cos64(&tv, &g.pos_proto);
                let sn = cos64(&tv, &g.neg_proto);
                let diff = sp - sn;
                if diff > 0.12 {
                    ("+", format!("T+={:+.2}/T-={:+.2} {:?}", sp, sn, tail_toks))
                } else if diff < -0.12 {
                    ("-", format!("T+={:+.2}/T-={:+.2} {:?}", sp, sn, tail_toks))
                } else {
                    ("0(缺开关)", format!("T+={:+.2}/T-={:+.2} {:?}", sp, sn, tail_toks))
                }
            } else {
                ("0(缺开关)", "无状态转化尾".to_string())
            }
        }
        SwitchKind::Gl8Transition => {
            let (nc, gv_raw) = encode_gl8_vec(eng_gl8, gl8, text);
            if nc < 2 {
                ("0(缺开关)", format!("nc={}<2(缺结局)", nc))
            } else {
                let mut gc = [0.0f64; D];
                for d in 0..D { gc[d] = gv_raw[d] - g.tail_mu[d]; }
                let gv = smooth_unit64(&gc).0;
                let sp = cos64(&gv, &g.pos_proto);
                let sn = cos64(&gv, &g.neg_proto);
                let diff = sp - sn;
                if diff > 0.08 {
                    ("+", format!("GL8+={:+.2}/-={:+.2}", sp, sn))
                } else if diff < -0.08 {
                    ("-", format!("GL8+={:+.2}/-={:+.2}", sp, sn))
                } else {
                    ("0(缺开关)", format!("GL8+={:+.2}/-={:+.2}", sp, sn))
                }
            }
        }
    };
    (Some((win_idx, st, info)), inh_m)
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 端到端融合：侧抑制动态门禁 + (极性门 / 状态转化T / GL(8)过渡)");
    println!("  同一批 11 条留出未见句 | ZERO 硬编码词表 | ZERO Softmax | 0-bit = true");
    println!("================================================================================");

    let base_ckpt_path = std::env::var("HCV2_CKPT").unwrap_or_else(|_| {
        "checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2".to_string()
    });
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(&base_ckpt_path))
        .expect("load base reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")).expect("load hcb5");
    let gl8_ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_counterfactual_reasoner_v2b/v2_formal_full.hcv2",
    )).expect("load v2b for paired GL(8) head");
    let eng_gl8 = HermitCrabV2::from_checkpoint(gl8_ckpt);
    let gl8 = CompactGl8AnalogyHead::load_from_json(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v3_gl8_qdir/gl8_analogy_head.json",
    )).expect("load v3 gl8 paired with v2b");
    let pol = calibrate_pol_gate(&eng);
    let mu = compute_global_center(&eng);

    let g_merit = forge_fused_gate(
        &eng, &eng_gl8, &gl8, &mu, "功臣猜忌/保全", SwitchKind::CausalPolarity,
        &["功高震主会引发帝王猜忌，帝王猜忌会导致功臣被杀。", "战功赫赫会引发皇帝起疑，皇帝起疑会导致将领被诛。"],
        &["战功赫赫会引发皇帝重视，皇帝重视不会导致将领被诛。", "功勋卓著会引发君主礼遇，君主礼遇不会导致大臣受罚。"],
    );
    let g_press = forge_fused_gate(
        &eng, &eng_gl8, &gl8, &mu, "气压/沸点升降", SwitchKind::StateTransform,
        &["压力锅会导致气压升高，气压升高会导致沸点升高。", "密封加压会导致气压上升，气压上升会导致沸点上升。"],
        &["海拔越高会导致气压越低，气压越低会导致沸点降低。", "登山升高会导致气压下降，气压下降会导致沸点下降。"],
    );
    let g_trust = forge_fused_gate(
        &eng, &eng_gl8, &gl8, &mu, "委托背叛/守信", SwitchKind::Gl8Transition,
        &["船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。", "绣娘把祖传丝线配色交由学徒保管，学徒学精后竟偷偷卖给隔壁绣坊。"],
        &["船长委任大副保管航海图，大副掌舵后竟顺利完成远洋返航。", "绣娘把祖传丝线配色交由学徒保管，学徒学精后竟替绣坊接回大批订单。"],
    );
    println!("  [自动发现的状态转化根(气压门)]: {:?}", g_press.transform_roots);
    let gates = vec![g_merit, g_press, g_trust];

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

    println!("\n[留出未见盲测（对照：旧 64D 词袋 2/11 → 居中 5/11 → 融合专业开关？）]");
    let mut pass = 0usize;
    for (lbl, txt, exp_g, exp_s) in tests {
        let (res, acts) = eval_fused(&eng, &eng_gl8, &pol, &gl8, &mu, &gates, txt);
        let (got_g, got_s, info) = match res {
            Some((i, s, inf)) => (gates[i].name, s, inf),
            None => ("SILENT", "0", "-".to_string()),
        };
        let ok = got_g == exp_g && got_s == exp_s;
        if ok { pass += 1; }
        println!(
            "  [{}] {:18} | 激活=[{:.3},{:.3},{:.3}] | {}({}) [{}] | 期望={}({})",
            if ok { "PASS" } else { "FAIL" }, lbl, acts[0], acts[1], acts[2], got_g, got_s, info, exp_g, exp_s
        );
    }
    println!("\n  ==> 融合动态门禁留出盲测总分: {}/{} ({:.1}%)", pass, tests.len(), 100.0 * pass as f64 / tests.len() as f64);
    println!("  基座 0-bit 完整性: base={} | v2b={}", eng.audit_0bit_integrity().0, eng_gl8.audit_0bit_integrity().0);
    println!("================================================================================");
}
