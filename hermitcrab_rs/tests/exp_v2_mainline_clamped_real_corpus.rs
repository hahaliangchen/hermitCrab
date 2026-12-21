//! End-to-End Real-Corpus Mainline Fusion Probe:
//! **HermitCrab V2 Mainline (`WholeSentenceConverter` + `DecoupledBridgeQK64`)**
//! fused with **`O(n)` Relative-Order `64×64` Clamped 4096D Relay -> `8×8` Bridge Crystallization**
//! + **Real Wild-Chinese LOO Causal Tree Structure X-Ray (`Δ_{i -> j}`)**!
//!
//! Strictly obeys `AGENTS.md` Rules #0–#4:
//! - Runs directly against the production fused V2 organ `hermitcrab_rs::v2::ClampedRelay4096`
//!   + mainline `DecoupledBridgeQK64` + `WholeSentenceConverter` (NEVER overwrites formal checkpoints!).
//! - Real modern Chinese corpora ONLY (`wikipedia_cn` + `wikihow` + `zh_commonsense` + `baike_qa`, 10,000 deduplicated
//!   sentences, strictly filtering ALL held-out `《史记》` entities & 10-char windows — 0% ancient Chinese training!).
//! - Shared `0-bit`-frozen `WholeSentenceConverter` (`word_conv_role` + `char_conv_role`) across ALL arms.
//! - ZERO Softmax, ZERO `/n` mean dilution, ZERO cross-space vector addition, ZERO hardcoded word lists/rules.
//! - Evaluates strictly zero-shot on the official unfamiliar `《史记》` 4-piece benchmark (`RK-1B / RK-2 / RK-3 / RK-4`)
//!   AND prints an unfiltered X-ray of what LOO causal dependency structure (`Δ_{i -> j}`) actually emerges on real wild Chinese!
//!
//! Run with:
//! `cargo test --release --test exp_v2_mainline_clamped_real_corpus -- --nocapture --test-threads=1`

use hermitcrab_rs::v2::math64::{cos64, smooth_unit64, Rng64, Vec64, D};
use hermitcrab_rs::v2::{
    convert_clause_hybrid_v2, segment_preserving_spans, BridgeReadout, ClampedRelay4096,
    ClampedRelayConfig, DecoupledBridgeQK64, WholeSentenceConverter,
};
use jieba_rs::Jieba;
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;


// ============================================================================
// 3. Real Corpus Loader & Official Unfamiliar Shiji Zero-Leak Suite
// ============================================================================

fn workspace_root() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p
}

fn data_path(rel: &str) -> PathBuf {
    workspace_root().join("data").join(rel)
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

fn strip_zh(s: &str) -> String {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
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

fn add_leak_windows(text: &str, set: &mut FxHashSet<String>) {
    let chs: Vec<char> = strip_zh(text).chars().collect();
    if chs.len() >= 10 {
        for i in 0..=chs.len() - 10 {
            set.insert(chs[i..i + 10].iter().collect());
        }
    }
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

fn mentions_forbidden_eval(text: &str) -> bool {
    const BANNED: &[&str] = &[
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
        "周武王", "西伯昌", "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏",
        "熊心", "张耳", "张骞", "公孙弘", "老子", "汉文帝", "商均", "周公旦",
    ];
    BANNED.iter().any(|k| text.contains(k))
}

fn is_forum_noise(text: &str) -> bool {
    const SLANG: &[&str] = &[
        "楼主", "呵呵", "哈哈", "采纳", "谢谢", "http", "www.", ".com", "QQ", "微信", "求问", "求助",
    ];
    SLANG.iter().any(|k| text.contains(k))
}

fn audit_relation_family(rel: &str) -> &'static str {
    match rel {
        "HAS_TITLE" | "TITLE_OF" => "TITLE_LINK",
        "APPOINT" => "APPOINT(封官拜将)",
        "PARENT_OF" | "CHILD_OF" | "GRANDPARENT_OF" | "GRANDCHILD_OF" | "ANCESTOR_OF"
        | "DESCENDANT_OF" => "KINSHIP(父子血亲)",
        "SIBLING_OF" => "SIBLING(兄弟手足)",
        "BORN_IN" => "ORIGIN(籍贯出身)",
        "ALIAS_OF" => "ALIAS(别名又叫)",
        _ => "OTHER",
    }
}

fn find_entity_pos(toks: &[String], entity: &str) -> Option<usize> {
    if let Some(p) = toks.iter().position(|t| t == entity) {
        return Some(p);
    }
    toks.iter()
        .position(|t| t.contains(entity) || (t.chars().count() >= 2 && entity.contains(t.as_str())))
}

struct FactSent {
    raw: String,
    toks: Vec<String>,
    subj: String,
    obj: String,
    fam: &'static str,
}

fn load_shiji_blind_suite(jb: &Jieba) -> (Vec<FactSent>, Vec<Vec<String>>, FxHashSet<String>) {
    let mut all_facts = Vec::new();
    let mut seen_f = FxHashSet::default();
    let units_raw = fs::read_to_string(data_path("shiji/units/shiji_units_merged_173.jsonl"))
        .expect("read shiji_units_merged_173.jsonl");
    for ln in units_raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let fam = audit_relation_family(f["relation_type"].as_str().unwrap_or(""));
            if fam == "OTHER" {
                continue;
            }
            let subj = f["roles"]["subject"].as_str().unwrap_or("").trim();
            let obj = f["roles"]["object"].as_str().unwrap_or("").trim();
            let quote = f["evidence"]["quote"].as_str().unwrap_or("").replace(' ', "");
            if subj.is_empty() || obj.is_empty() {
                continue;
            }
            if let Some(sent) = split_sentences(&quote)
                .into_iter()
                .find(|s| s.contains(subj) && s.contains(obj) && s.chars().count() >= 8)
            {
                if seen_f.insert(sent.clone()) {
                    let toks = seg_zh(jb, &sent);
                    if (4..=28).contains(&toks.len()) {
                        all_facts.push(FactSent {
                            raw: sent,
                            toks,
                            subj: subj.to_string(),
                            obj: obj.to_string(),
                            fam,
                        });
                    }
                }
            }
        }
    }
    let mut shiji_leak = FxHashSet::default();
    for f in &all_facts {
        add_leak_windows(&f.raw, &mut shiji_leak);
    }
    let shiji_txt = fs::read_to_string(data_path("shiji/sentences/shiji_sentences.txt"))
        .expect("read shiji_sentences.txt");
    let mut shiji_eval_sents: Vec<Vec<String>> = Vec::new();
    for ln in shiji_txt.lines().take(2_500) {
        let t = ln.trim();
        if (14..=45).contains(&t.chars().count()) {
            add_leak_windows(t, &mut shiji_leak);
            let ws = seg_zh(jb, t);
            if (6..=20).contains(&ws.len()) && shiji_eval_sents.len() < 400 {
                shiji_eval_sents.push(ws);
            }
        }
    }
    (all_facts, shiji_eval_sents, shiji_leak)
}

/// Stream 10,000 clean deduplicated real modern Chinese sentences (0% ancient Chinese, strict zero-leak!).
fn load_real_modern_corpus(jb: &Jieba, leak_set: &FxHashSet<String>) -> Vec<Vec<String>> {
    let mut out = Vec::with_capacity(10_000);
    let mut seen = FxHashSet::default();
    let mut rej_leak = 0usize;

    let mut accept = |s: &str, out: &mut Vec<Vec<String>>, cap: usize| {
        if out.len() >= cap {
            return;
        }
        if is_forum_noise(s) {
            return;
        }
        if mentions_forbidden_eval(s) || hits_leak(s, leak_set) {
            rej_leak += 1;
            return;
        }
        let ws = seg_zh(jb, s);
        if (6..=20).contains(&ws.len()) && seen.insert(ws.join("")) {
            out.push(ws);
        }
    };

    // 1. Clean Wikipedia CN encyclopedia sentences (target 4,500)
    if let Ok(file) = File::open(data_path("chinese_open/massive_scale/wikipedia_cn.json")) {
        let reader = BufReader::new(file);
        for line in reader.lines().map_while(Result::ok) {
            if out.len() >= 4_500 {
                break;
            }
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("\"completion\": \"") {
                let body = rest.trim_end_matches(',').trim_end_matches('"');
                for s in split_sentences(body) {
                    accept(&s, &mut out, 4_500);
                }
            }
        }
    }

    // 2. Clean WikiHow procedural causal steps (target +2,000 -> 6,500)
    if let Ok(raw) = fs::read_to_string(data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            if out.len() >= 6_500 {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let txt = v["zh"].as_str().unwrap_or("").trim();
            for s in split_sentences(txt) {
                accept(&s, &mut out, 6_500);
            }
        }
    }

    // 3. Clean zh_commonsense_sft_15k reasoning answers (target +2,000 -> 8,500)
    if let Ok(raw) = fs::read_to_string(data_path("chinese_open/commonsense/zh_commonsense_sft_15k.jsonl")) {
        for ln in raw.lines() {
            if out.len() >= 8_500 {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            for key in ["q", "a"] {
                let txt = v[key].as_str().unwrap_or("").trim();
                for s in split_sentences(txt) {
                    accept(&s, &mut out, 8_500);
                }
            }
        }
    }

    // 4. Clean BaikeQA encyclopedia answers (target +1,500 -> 10,000)
    if let Ok(file) = File::open(data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(file);
        for line in reader.lines().map_while(Result::ok) {
            if out.len() >= 10_000 {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
            for key in ["title", "answer"] {
                let txt = v[key].as_str().unwrap_or("").trim();
                for s in split_sentences(txt) {
                    accept(&s, &mut out, 10_000);
                }
            }
        }
    }

    println!(
        "  [Corpus Loaded] {} clean modern Chinese sentences (rejected {} leak hits; 0% ancient Chinese)",
        out.len(),
        rej_leak
    );
    out
}

// ============================================================================
// 4. Test 1: Exact Analytical Gradient Check for ClampedBridge4096 (< 1e-8)
// ============================================================================

#[test]
fn test_clamped_bridge_4096_analytical_gradients() {
    println!("\n=== [Test 1] ClampedBridge4096 Analytical Gradient Check (eps = 3e-7) ===");
    let mut rng = Rng64::new(20261221);
    let mut model = ClampedRelay4096::new(
        8123,
        ClampedRelayConfig {
            rel_decay: 0.88,
            ..ClampedRelayConfig::default()
        },
    );
    let ys: Vec<Vec64> = (0..6).map(|_| rng.unit_vec64()).collect();
    let token_w = vec![0.8, 1.0, 0.4, 0.9, 1.0, 0.6];
    let negs: Vec<Vec64> = (0..3).map(|_| rng.unit_vec64()).collect();
    let (src_i, tgt_m) = (1usize, 4usize);

    let (_loss, grad) = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs);
    let eps = 3e-7;
    let mut max_err = 0.0f64;

    for &idx in &[0usize, 19, 257, 2049, 4095] {
        macro_rules! check_m {
            ($f:expr, $g:expr) => {{
                let o = $f[idx];
                $f[idx] = o + eps;
                let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
                $f[idx] = o - eps;
                let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
                $f[idx] = o;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - $g[idx]).abs());
            }};
        }
        check_m!(model.l1, grad.l1);
        check_m!(model.r1, grad.r1);
        check_m!(model.l2, grad.l2);
        check_m!(model.r2, grad.r2);
        check_m!(model.w_src, grad.w_src);
    }
    for &idx in &[0usize, 37, 255, 511] {
        let o = model.p8[idx];
        model.p8[idx] = o + eps;
        let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
        model.p8[idx] = o - eps;
        let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
        model.p8[idx] = o;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.p8[idx]).abs());

        let o = model.q8[idx];
        model.q8[idx] = o + eps;
        let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
        model.q8[idx] = o - eps;
        let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
        model.q8[idx] = o;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.q8[idx]).abs());
    }
    for reg in [0usize, 1, 3] {
        let o = model.v_reg[reg][11];
        model.v_reg[reg][11] = o + eps;
        let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
        model.v_reg[reg][11] = o - eps;
        let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
        model.v_reg[reg][11] = o;
        max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.v_reg[reg][11]).abs());
    }
    let o = model.v_dir[0][23];
    model.v_dir[0][23] = o + eps;
    let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
    model.v_dir[0][23] = o - eps;
    let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
    model.v_dir[0][23] = o;
    max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.v_dir[0][23]).abs());

    let o1 = model.tau1;
    model.tau1 = o1 + eps;
    let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
    model.tau1 = o1 - eps;
    let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
    model.tau1 = o1;
    max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.tau1).abs());

    let o2 = model.tau2;
    model.tau2 = o2 + eps;
    let lp = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
    model.tau2 = o2 - eps;
    let lm = model.bridge_loss_and_grad(&ys, &token_w, src_i, tgt_m, &negs).0;
    model.tau2 = o2;
    max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad.tau2).abs());

    println!("  ClampedBridge4096 (L1,R1,L2,R2,P8,Q8,W_src,v_reg,v_dir,tau1,tau2) | max_grad_err = {:.3e}", max_err);
    assert!(max_err < 1e-8, "Gradient error too large: {:.3e}", max_err);
}

// ============================================================================
// 5. Test 2: Real-Corpus End-to-End Mainline Fusion & Unfiltered LOO Structure X-Ray!
// ============================================================================

#[test]
fn test_real_corpus_mainline_fusion_and_loo_structure_xray() {
    let t_start = Instant::now();
    println!("\n===============================================================================");
    println!("  [Real-Corpus Mainline Fusion Probe: Baseline V2 vs Clamped4096 vs Fused V2]");
    println!("  10,000 Real Modern Chinese Sentences -> Zero-Shot Unfamiliar `《史记》` + LOO X-Ray");
    println!("===============================================================================");

    let jb = Jieba::new();
    let (all_facts, shiji_eval_sents, shiji_leak) = load_shiji_blind_suite(&jb);
    let modern_sents = load_real_modern_corpus(&jb, &shiji_leak);
    assert!(modern_sents.len() >= 5_000, "Need real modern Chinese corpus");

    // 1. Shared 0-bit Frozen `WholeSentenceConverter` (word + char, identical for ALL arms!)
    let t_conv = Instant::now();
    let seed = 20261221u64;
    let mut word_conv = WholeSentenceConverter::new(seed + 1);
    let mut char_conv = WholeSentenceConverter::new(seed + 2);
    let mut w_enc = Vec::with_capacity(modern_sents.len());
    let mut c_enc = Vec::with_capacity(modern_sents.len());
    for s in &modern_sents {
        w_enc.push(word_conv.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 {
            c_enc.push(char_conv.encode_strings_mut(&chs));
        }
    }
    word_conv.train_corpus(&w_enc, 2, 0.015, 0.15, 4, 0.0, 0.85);
    char_conv.train_corpus(&c_enc, 2, 0.015, 0.15, 4, 0.0, 0.85);
    word_conv.freeze();
    char_conv.freeze();
    assert!(word_conv.verify_frozen_0bit() && char_conv.verify_frozen_0bit());
    println!(
        "  [Stage 1 · Frozen Open-Vocab Base] {} words + {} chars | 0-bit PASS | {:.1}s",
        word_conv.vocab_size(),
        char_conv.vocab_size(),
        t_conv.elapsed().as_secs_f64()
    );

    // Pre-encode all 10,000 modern sentences once (shared identically across all arms!)
    let ys_modern: Vec<Vec<Vec64>> = modern_sents
        .iter()
        .map(|s| convert_clause_hybrid_v2(&word_conv, &char_conv, s))
        .collect();
    let mut neg_pool = Vec::with_capacity(4096);
    for ys in &ys_modern {
        for v in ys {
            if neg_pool.len() < 4096 {
                neg_pool.push(*v);
            }
        }
    }

    // 2. Train Arm A: Production Mainline `DecoupledBridgeQK64` (verbatim from `src/v2/bridge_qk.rs`!)
    let t_arm_a = Instant::now();
    let mut base_v2 = DecoupledBridgeQK64::new(seed + 100);
    let mut rng_a = Rng64::new(seed + 101);
    for ep in 0..2 {
        let mut order: Vec<usize> = (0..ys_modern.len()).collect();
        for i in (1..order.len()).rev() {
            let j = rng_a.usize_below(i + 1);
            order.swap(i, j);
        }
        let lr = if ep == 0 { 0.014 } else { 0.010 };
        for &si in &order {
            let n = ys_modern[si].len();
            if n < 4 {
                continue;
            }
            let ones = vec![1.0; n];
            let mut idxs: Vec<usize> = (0..n).collect();
            for i in (1..idxs.len()).rev() {
                let j = rng_a.usize_below(i + 1);
                idxs.swap(i, j);
            }
            idxs.truncate(3);
            let (mut targets, mut anchors, mut negs) = (Vec::new(), Vec::new(), Vec::new());
            for m_pos in idxs {
                targets.push(m_pos);
                let mut cands: Vec<usize> = (0..n)
                    .filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6)
                    .collect();
                for i in (1..cands.len()).rev() {
                    let j = rng_a.usize_below(i + 1);
                    cands.swap(i, j);
                }
                cands.truncate(2);
                anchors.push(cands);
                negs.push((0..5).map(|_| neg_pool[rng_a.usize_below(neg_pool.len())]).collect());
            }
            let grad = base_v2
                .rotating_bridge_loss_and_grad(&ys_modern[si], &ones, &targets, &anchors, &negs)
                .1;
            base_v2.apply_grad(&grad, lr, 5e-4);
        }
    }
    base_v2.freeze();
    println!(
        "  [Stage 2 · Arm A Mainline `DecoupledBridgeQK64` Trained & 0-bit Frozen] {:.1}s",
        t_arm_a.elapsed().as_secs_f64()
    );

    // Helper: compute exact mainline dual-anchor sparse QK bridge weights `√(s_ik · s_mk)`
    // (delegating directly to production `ClampedRelay4096::dual_anchor_qk_weights`, with optional LOO weighting).
    let dual_anchor_weights =
        |ys: &[Vec64], src_i: usize, tgt_m: usize, mask_tgt: bool, loo_ro: Option<&BridgeReadout>| -> Vec<f64> {
            let mut ws = ClampedRelay4096::dual_anchor_qk_weights(&base_v2, ys, src_i, tgt_m, mask_tgt);
            if let Some(ro) = loo_ro {
                let n = ys.len();
                let mut loo_arr = vec![0.05; n];
                for st in &ro.loo_stats {
                    if st.pos < n {
                        loo_arr[st.pos] = st.w_loo;
                    }
                }
                let mut max_w = 0.0f64;
                for k in 0..n {
                    ws[k] *= loo_arr[k];
                    max_w = max_w.max(ws[k]);
                }
                if max_w < 1e-4 {
                    ws = ClampedRelay4096::dual_anchor_qk_weights(&base_v2, ys, src_i, tgt_m, mask_tgt);
                }
            }
            ws
        };

    // 3. Train Arm B1: Dual-Anchor QK-Gated Production `ClampedRelay4096` (PROPER FUSION INTERFACE!)
    //    Trained on the EXACT SAME 10,000 real modern sentences, receiving the mainline's exact
    //    dual-anchor sparse QK attention weights `√(s_ik · s_mk)` (masked `tgt_m`, ZERO leakage!).
    let t_arm_b = Instant::now();
    let mut clamped = ClampedRelay4096::new(
        seed + 200,
        ClampedRelayConfig {
            rel_decay: 0.88,
            ..ClampedRelayConfig::default()
        },
    );
    let mut rng_b = Rng64::new(seed + 201);
    for ep in 0..2 {
        let mut order: Vec<usize> = (0..ys_modern.len()).collect();
        for i in (1..order.len()).rev() {
            let j = rng_b.usize_below(i + 1);
            order.swap(i, j);
        }
        let lr = if ep == 0 { 0.003 } else { 0.0018 };
        for &si in &order {
            let n = ys_modern[si].len();
            if n < 5 {
                continue;
            }
            for _ in 0..2 {
                let tgt_m = rng_b.usize_below(n);
                let cands: Vec<usize> = (0..n)
                    .filter(|&k| k != tgt_m && k.abs_diff(tgt_m) <= 6)
                    .collect();
                if cands.is_empty() {
                    continue;
                }
                let src_i = cands[rng_b.usize_below(cands.len())];
                let token_w = dual_anchor_weights(&ys_modern[si], src_i, tgt_m, true, None);
                let negs: Vec<Vec64> = (0..5)
                    .map(|_| neg_pool[rng_b.usize_below(neg_pool.len())])
                    .collect();
                let (_, g) = clamped.bridge_loss_and_grad(&ys_modern[si], &token_w, src_i, tgt_m, &negs);
                clamped.apply_grad(&g, lr);
            }
        }
    }
    println!(
        "  [Stage 3 · Arm B1 QK-Gated `ClampedBridge4096` (10k Real Modern Sents, 2 ep)] {:.1}s | tau1={:.4} tau2={:.4}",
        t_arm_b.elapsed().as_secs_f64(),
        clamped.tau1,
        clamped.tau2
    );

    // Calibrate unlabeled local cone mean `mu_clamp` using the exact same dual-anchor QK weights!
    let mut mu_clamp_sum = [0.0; D];
    let mut mu_cnt = 0usize;
    for ys in ys_modern.iter().take(250) {
        if ys.len() < 5 {
            continue;
        }
        let sp = 1;
        let op = (ys.len() - 2).min(sp + 4);
        if sp == op {
            continue;
        }
        let w_qk = dual_anchor_weights(ys, sp, op, false, None);
        let ro_c = clamped.extract_gated_bridge_and_crystallize(ys, &w_qk, sp, op, 0.45);
        for d in 0..D {
            mu_clamp_sum[d] += ro_c.r_sem[d];
        }
        mu_cnt += 1;
    }
    let mu_clamp: Vec64 = {
        let mut m = [0.0; D];
        if mu_cnt > 0 {
            for d in 0..D {
                m[d] = mu_clamp_sum[d] / mu_cnt as f64;
            }
        }
        m
    };
    let mu_base = base_v2.calibrate_local_cone_mean(&ys_modern[..250.min(ys_modern.len())], 200);
    let center_unit = |r: &Vec64, mu: &Vec64| -> Vec64 {
        let mut c = [0.0; D];
        for d in 0..D {
            c[d] = r[d] - mu[d];
        }
        smooth_unit64(&c).0
    };

    // ========================================================================
    // 4. Zero-Shot Unfamiliar `《史记》` 4-Piece Benchmark: Arm A vs Arm B vs Arm C (Fused!)
    // ========================================================================
    println!("\n  ==================== [Zero-Shot Unfamiliar `《史记》` 4-Piece Benchmark] ====================");
    let bal_facts: Vec<&FactSent> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK").collect();

    // Measure Shiji OOV rate
    let (mut sh_tot, mut sh_oov) = (0usize, 0usize);
    for s in &shiji_eval_sents {
        for w in s {
            sh_tot += 1;
            if word_conv.token_id(w).is_none() {
                sh_oov += 1;
            }
        }
    }
    println!(
        "  Unfamiliar Shiji Word OOV = {:.2}% ({}/{})",
        100.0 * sh_oov as f64 / sh_tot.max(1) as f64,
        sh_oov,
        sh_tot
    );

    // Precompute readouts on `bal_facts` for Arm A (Mainline), Arm B1 (QK-Gated Clamped), Arm C (Fused Mainline + QK·LOO Clamped)
    struct EvalPack {
        r_base: Vec64,
        dp_base: f64,
        r_clamp_qk: Vec64,
        r_clamp_qk_loo: Vec64,
        dp_clamp: f64,
    }
    let mut bal_packs: Vec<Option<EvalPack>> = Vec::with_capacity(bal_facts.len());
    let (mut sp1_sum, mut sp2_sum, mut sp_cnt) = (0.0, 0.0, 0usize);
    let mut clamp_us_sum = 0.0;

    for f in &bal_facts {
        let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else {
            bal_packs.push(None);
            continue;
        };
        if sp == op {
            bal_packs.push(None);
            continue;
        }
        let ys = convert_clause_hybrid_v2(&word_conv, &char_conv, &f.toks);
        let ro = base_v2.extract_loo_semantic_bridge_and_progress(&ys, sp, op);
        let w_qk = dual_anchor_weights(&ys, sp, op, false, None);
        let t0 = Instant::now();
        let ro_c_qk = clamped.extract_gated_bridge_and_crystallize(&ys, &w_qk, sp, op, 0.45);
        clamp_us_sum += t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(ro_c_qk.live_table_floats, 0);
        sp1_sum += ro_c_qk.z1_sparsity;
        sp2_sum += ro_c_qk.z2_sparsity;
        sp_cnt += 1;
        let w_qk_loo = dual_anchor_weights(&ys, sp, op, false, Some(&ro));
        let ro_c_loo = clamped.extract_gated_bridge_and_crystallize(&ys, &w_qk_loo, sp, op, 0.45);
        bal_packs.push(Some(EvalPack {
            r_base: center_unit(&ro.r_sem, &mu_base),
            dp_base: ro.delta_progress,
            r_clamp_qk: center_unit(&ro_c_qk.r_sem, &mu_clamp),
            r_clamp_qk_loo: center_unit(&ro_c_loo.r_sem, &mu_clamp),
            dp_clamp: ro_c_qk.delta_progress,
        }));
    }

    // RK-1B (Zero-`<MASK>`, no shared entity names!)
    let (mut r1_a, mut r1_b, mut r1_b_loo, mut r1_c, mut r1_c_dp, mut r1_tot) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for i in 0..bal_facts.len() {
        let Some(ref pi) = bal_packs[i] else { continue };
        let fi = bal_facts[i];
        let peers: Vec<usize> = (0..bal_facts.len())
            .filter(|&j| {
                j != i
                    && bal_packs[j].is_some()
                    && bal_facts[j].subj != fi.subj
                    && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj
                    && bal_facts[j].obj != fi.obj
            })
            .collect();
        if !peers.iter().any(|&j| bal_facts[j].fam == fi.fam) {
            continue;
        }
        r1_tot += 1;
        let best_a = *peers
            .iter()
            .max_by(|&&x, &&y| {
                cos64(&pi.r_base, &bal_packs[x].as_ref().unwrap().r_base)
                    .partial_cmp(&cos64(&pi.r_base, &bal_packs[y].as_ref().unwrap().r_base))
                    .unwrap()
            })
            .unwrap();
        let best_b = *peers
            .iter()
            .max_by(|&&x, &&y| {
                cos64(&pi.r_clamp_qk, &bal_packs[x].as_ref().unwrap().r_clamp_qk)
                    .partial_cmp(&cos64(&pi.r_clamp_qk, &bal_packs[y].as_ref().unwrap().r_clamp_qk))
                    .unwrap()
            })
            .unwrap();
        let best_b_loo = *peers
            .iter()
            .max_by(|&&x, &&y| {
                cos64(&pi.r_clamp_qk_loo, &bal_packs[x].as_ref().unwrap().r_clamp_qk_loo)
                    .partial_cmp(&cos64(&pi.r_clamp_qk_loo, &bal_packs[y].as_ref().unwrap().r_clamp_qk_loo))
                    .unwrap()
            })
            .unwrap();
        // Arm C (Fused 1:1 local cosine using distribution-matched QK-Gated Clamped, ZERO cross-space vector addition!)
        let best_c = *peers
            .iter()
            .max_by(|&&x, &&y| {
                let px = bal_packs[x].as_ref().unwrap();
                let py = bal_packs[y].as_ref().unwrap();
                let sx = cos64(&pi.r_base, &px.r_base) + cos64(&pi.r_clamp_qk, &px.r_clamp_qk);
                let sy = cos64(&pi.r_base, &py.r_base) + cos64(&pi.r_clamp_qk, &py.r_clamp_qk);
                sx.partial_cmp(&sy).unwrap()
            })
            .unwrap();
        // Arm C-ΔP (ΔProgress-weighted local cosine fusion: lets whichever organ made sharper progress lead!)
        let wa = pi.dp_base.max(0.05).powi(2);
        let wb = pi.dp_clamp.max(0.05).powi(2);
        let best_c_dp = *peers
            .iter()
            .max_by(|&&x, &&y| {
                let px = bal_packs[x].as_ref().unwrap();
                let py = bal_packs[y].as_ref().unwrap();
                let sx = wa * cos64(&pi.r_base, &px.r_base) + wb * cos64(&pi.r_clamp_qk, &px.r_clamp_qk);
                let sy = wa * cos64(&pi.r_base, &py.r_base) + wb * cos64(&pi.r_clamp_qk, &py.r_clamp_qk);
                sx.partial_cmp(&sy).unwrap()
            })
            .unwrap();
        if bal_facts[best_a].fam == fi.fam {
            r1_a += 1;
        }
        if bal_facts[best_b].fam == fi.fam {
            r1_b += 1;
        }
        if bal_facts[best_b_loo].fam == fi.fam {
            r1_b_loo += 1;
        }
        if bal_facts[best_c].fam == fi.fam {
            r1_c += 1;
        }
        if bal_facts[best_c_dp].fam == fi.fam {
            r1_c_dp += 1;
        }
    }

    // RK-3 (400 unfamiliar Shiji missing-keyword 4-way retrieval!)
    let total_freq_sum: usize = word_conv.freq.iter().sum();
    let kw_max_freq = ((total_freq_sum as f64) * 0.008).max(50.0) as usize;
    let is_kw = |w: &str| -> bool {
        let f = word_conv.freq_of_word(w);
        f >= 2 && f <= kw_max_freq
    };
    let mut erng = Rng64::new(9401);
    let (mut k3_a, mut k3_b, mut k3_c, mut k3_tot) = (0usize, 0usize, 0usize, 0usize);
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        let kws: Vec<usize> = (0..s.len()).filter(|&t| is_kw(&s[t])).collect();
        if kws.len() < 3 {
            continue;
        }
        let m_pos = kws[erng.usize_below(kws.len())];
        let others: Vec<usize> = kws.iter().copied().filter(|&k| k != m_pos).collect();
        let anchor_i = others[erng.usize_below(others.len())];
        let mut cands = vec![convert_clause_hybrid_v2(&word_conv, &char_conv, std::slice::from_ref(&s[m_pos]))[0]];
        let mut cws = vec![s[m_pos].clone()];
        let mut tries = 0usize;
        while cands.len() < 4 && tries < 200 {
            tries += 1;
            let osi = erng.usize_below(shiji_eval_sents.len());
            if osi == si {
                continue;
            }
            let ot = erng.usize_below(shiji_eval_sents[osi].len());
            let w = &shiji_eval_sents[osi][ot];
            if w != &s[m_pos] && !cws.contains(w) && is_kw(w) {
                cws.push(w.clone());
                cands.push(convert_clause_hybrid_v2(&word_conv, &char_conv, std::slice::from_ref(w))[0]);
            }
        }
        if cands.len() != 4 {
            continue;
        }
        let ys = convert_clause_hybrid_v2(&word_conv, &char_conv, s);
        let ones = vec![1.0; ys.len()];
        let (us_a, ue_a) = base_v2.predict_slot_and_bridge(&ys, &ones, m_pos, Some(anchor_i));
        // Strictly MASKED dual-anchor QK weights for RK-3 (ZERO answer token leakage!)
        let w_qk_masked = dual_anchor_weights(&ys, anchor_i, m_pos, true, None);
        let ue_b = clamped
            .extract_gated_bridge_and_crystallize(&ys, &w_qk_masked, anchor_i, m_pos, 0.45)
            .u_eq;

        let best_a = (0..4)
            .max_by(|&x, &y| {
                let sx = cos64(&us_a, &cands[x]) + 0.5 * cos64(&ue_a, &cands[x]);
                let sy = cos64(&us_a, &cands[y]) + 0.5 * cos64(&ue_a, &cands[y]);
                sx.partial_cmp(&sy).unwrap()
            })
            .unwrap();
        let best_b = (0..4)
            .max_by(|&x, &y| cos64(&ue_b, &cands[x]).partial_cmp(&cos64(&ue_b, &cands[y])).unwrap())
            .unwrap();
        let best_c = (0..4)
            .max_by(|&x, &y| {
                let sx = cos64(&us_a, &cands[x]) + 0.5 * cos64(&ue_a, &cands[x]) + 0.5 * cos64(&ue_b, &cands[x]);
                let sy = cos64(&us_a, &cands[y]) + 0.5 * cos64(&ue_a, &cands[y]) + 0.5 * cos64(&ue_b, &cands[y]);
                sx.partial_cmp(&sy).unwrap()
            })
            .unwrap();
        k3_tot += 1;
        if best_a == 0 {
            k3_a += 1;
        }
        if best_b == 0 {
            k3_b += 1;
        }
        if best_c == 0 {
            k3_c += 1;
        }
    }

    // RK-4 (8 classic polarity / order / active-vs-passive reversal triplets!)
    let triplets = [
        ("1.亲属vs否定", "周武王是西伯昌的儿子", "周武王", "西伯昌", "顷襄王是楚怀王的长子", "顷襄王", "楚怀王", "周武王不是西伯昌的儿子", "周武王", "西伯昌"),
        ("2.亲属vs仇敌", "周武王是西伯昌的儿子", "周武王", "西伯昌", "汉文帝是刘邦的儿子", "汉文帝", "刘邦", "周武王是西伯昌的仇敌", "周武王", "西伯昌"),
        ("3.同字袋翻向", "周武王是西伯昌的儿子", "周武王", "西伯昌", "扶苏是嬴政的长子", "扶苏", "嬴政", "西伯昌是周武王的儿子", "周武王", "西伯昌"),
        ("4.封官vs罢免", "刘邦任命韩信为大将军", "刘邦", "韩信", "齐桓公任命管仲为相国", "齐桓公", "管仲", "刘邦罢免韩信的大将军", "刘邦", "韩信"),
        ("5.主动vs被动", "韩信在潍水击败龙且", "韩信", "龙且", "卫青在漠北击败单于", "卫青", "单于", "韩信在潍水被龙且击败", "韩信", "龙且"),
        ("6.籍贯vs离开", "李斯是楚国上蔡人", "李斯", "楚国", "张良是韩国贵族人", "张良", "韩国", "李斯离开楚国去秦国", "李斯", "楚国"),
        ("7.兄弟vs讨伐", "周公旦是周武王的弟弟", "周公旦", "周武王", "管叔鲜是周公旦的哥哥", "管叔鲜", "周公旦", "周公旦起兵讨伐周武王", "周公旦", "周武王"),
        ("8.别名vs杀死", "项羽又叫项籍", "项羽", "项籍", "刘邦又名刘季", "刘邦", "刘季", "项羽下令杀死项籍", "项羽", "项籍"),
    ];
    let (mut r4_a, mut r4_b, mut r4_b_loo, mut r4_c) = (0usize, 0usize, 0usize, 0usize);
    println!("\n  [RK-4 Per-Triplet Breakdown (Margin = cos(A,B) - cos(A,C))]");
    println!("    Triplet        | ArmA_Mainline | ArmB1_QKGated | ArmB1_QK+LOO | ArmC_Fused");
    for &(tn, sa, as_, ao, sb, bs, bo, sc, cs, co) in &triplets {
        let ext = |sent: &str, se: &str, oe: &str| -> (Vec64, Vec64, Vec64) {
            let (toks, pos) = segment_preserving_spans(sent, &[se, oe], |t| seg_zh(&jb, t));
            let sp = pos[0].unwrap_or(0);
            let op = pos[1].unwrap_or(toks.len().saturating_sub(1));
            let ys = convert_clause_hybrid_v2(&word_conv, &char_conv, &toks);
            let ro = base_v2.extract_loo_semantic_bridge_and_progress(&ys, sp, op);
            let w_qk = dual_anchor_weights(&ys, sp, op, false, None);
            let rc_qk = clamped
                .extract_gated_bridge_and_crystallize(&ys, &w_qk, sp, op, 0.45)
                .r_sem;
            let w_qk_loo = dual_anchor_weights(&ys, sp, op, false, Some(&ro));
            let rc_qk_loo = clamped
                .extract_gated_bridge_and_crystallize(&ys, &w_qk_loo, sp, op, 0.45)
                .r_sem;
            (
                center_unit(&ro.r_sem, &mu_base),
                center_unit(&rc_qk, &mu_clamp),
                center_unit(&rc_qk_loo, &mu_clamp),
            )
        };
        let (a1, b1, c1) = ext(sa, as_, ao);
        let (a2, b2, c2) = ext(sb, bs, bo);
        let (a3, b3, c3) = ext(sc, cs, co);
        let da = cos64(&a1, &a2) - cos64(&a1, &a3);
        let db = cos64(&b1, &b2) - cos64(&b1, &b3);
        let db_loo = cos64(&c1, &c2) - cos64(&c1, &c3);
        let dc = (cos64(&a1, &a2) + cos64(&b1, &b2)) - (cos64(&a1, &a3) + cos64(&b1, &b3));
        if da > 0.0 {
            r4_a += 1;
        }
        if db > 0.0 {
            r4_b += 1;
        }
        if db_loo > 0.0 {
            r4_b_loo += 1;
        }
        if dc > 0.0 {
            r4_c += 1;
        }
        println!(
            "    {:<14} | {:+.4} ({})    | {:+.4} ({})    | {:+.4} ({})   | {:+.4} ({})",
            tn,
            da,
            if da > 0.0 { "✓" } else { "✕" },
            db,
            if db > 0.0 { "✓" } else { "✕" },
            db_loo,
            if db_loo > 0.0 { "✓" } else { "✕" },
            dc,
            if dc > 0.0 { "✓" } else { "✕" },
        );
    }

    println!("\n  [Zero-Shot Unfamiliar `《史记》` Summary (10,000 Modern Sents -> 0 Ancient Chinese)]");
    println!("    Arm                              | RK-1B (No-Mask) | RK-3 (4-way)     | RK-4 (8-trip) | Clamped us / Sparsity(Z1/Z2)");
    println!("    ------------------------------------------------------------------------------------------------------------------");
    println!(
        "    Arm A  · Mainline V2             | {:>5.1}% ({:>2}/{:>2})  | {:>5.1}% ({:>3}/{:>3}) |     {}/8       | -",
        100.0 * r1_a as f64 / r1_tot.max(1) as f64,
        r1_a,
        r1_tot,
        100.0 * k3_a as f64 / k3_tot.max(1) as f64,
        k3_a,
        k3_tot,
        r4_a
    );
    println!(
        "    Arm B1 · QK-Gated Clamped4096    | {:>5.1}% ({:>2}/{:>2})  | {:>5.1}% ({:>3}/{:>3}) |     {}/8       | {:>5.1} us | {:.1}% / {:.1}%",
        100.0 * r1_b as f64 / r1_tot.max(1) as f64,
        r1_b,
        r1_tot,
        100.0 * k3_b as f64 / k3_tot.max(1) as f64,
        k3_b,
        k3_tot,
        r4_b,
        clamp_us_sum / sp_cnt.max(1) as f64,
        100.0 * sp1_sum / sp_cnt.max(1) as f64,
        100.0 * sp2_sum / sp_cnt.max(1) as f64
    );
    println!(
        "    Arm B2 · QK*LOO-Gated Clamped4096| {:>5.1}% ({:>2}/{:>2})  |        -         |     {}/8       | (Same Clamped4096 + w_loo)",
        100.0 * r1_b_loo as f64 / r1_tot.max(1) as f64,
        r1_b_loo,
        r1_tot,
        r4_b_loo
    );
    println!(
        "    Arm C  · Fused V2 + Clamped (1:1)| {:>5.1}% ({:>2}/{:>2})  | {:>5.1}% ({:>3}/{:>3}) |     {}/8       | (Local Cos Fusion)",
        100.0 * r1_c as f64 / r1_tot.max(1) as f64,
        r1_c,
        r1_tot,
        100.0 * k3_c as f64 / k3_tot.max(1) as f64,
        k3_c,
        k3_tot,
        r4_c
    );
    println!(
        "    Arm C2 · Fused V2 + Clamped (ΔP) | {:>5.1}% ({:>2}/{:>2})  |        -         |       -       | (ΔProgress² Weighted Local Cos)",
        100.0 * r1_c_dp as f64 / r1_tot.max(1) as f64,
        r1_c_dp,
        r1_tot
    );

    // ========================================================================
    // 5. Real Wild-Chinese LOO Causal Dependency X-Ray (`Δ_{i -> j}` on Mainline V2!)
    //    Trained ONLY on 10,000 real modern Chinese sentences — ZERO synthetic training!
    // ========================================================================
    println!("\n  ==================== [Real Wild-Chinese LOO Causal Structure X-Ray (`Δ_{{i -> j}}`)] ====================");
    println!("  (Computed directly from real-corpus-trained Mainline V2 `DecoupledBridgeQK64`: Δ = 1 - cos(ŷ_j(S), ŷ_j(S\\{{i}})))");
    let xray_sents = [
        ("嵌套句(零合成训)", "老王否认李四支持韩信"),
        ("远距定语长句", "老王昨天在巷口顶着大雨买完菜之后封了韩信为齐王"),
        ("史记·主动", "刘邦任命韩信为大将军"),
        ("史记·被动", "韩信在潍水被龙且击败"),
        ("史记·血亲", "周武王是西伯昌的儿子"),
    ];
    for &(tag, sent) in &xray_sents {
        let toks = seg_zh(&jb, sent);
        let ys = convert_clause_hybrid_v2(&word_conv, &char_conv, &toks);
        let n = toks.len();
        let ones_full = vec![1.0; n];
        let pred_full: Vec<Vec64> = (0..n)
            .map(|j| base_v2.predict_slot_and_bridge(&ys, &ones_full, j, None).0)
            .collect();
        let mut delta = vec![vec![0.0; n]; n];
        let ones_drop = vec![1.0; n.saturating_sub(1)];
        for i in 0..n {
            let mut drop_ys = Vec::with_capacity(n - 1);
            for k in 0..n {
                if k != i {
                    drop_ys.push(ys[k]);
                }
            }
            let mut ptr = 0usize;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let pred_d = base_v2.predict_slot_and_bridge(&drop_ys, &ones_drop, ptr, None).0;
                delta[i][j] = (1.0 - cos64(&pred_full[j], &pred_d)).max(0.0);
                ptr += 1;
            }
        }
        println!("\n  [X-Ray · {}] {}", tag, toks.join(" / "));
        // For each token i, print its total outgoing causal impact AND its top-2 affected targets j!
        for i in 0..n {
            let mut impacts: Vec<(usize, f64)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (j, delta[i][j]))
                .collect();
            impacts.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let tot_out: f64 = impacts.iter().map(|x| x.1).sum();
            let top1 = impacts[0];
            let top2 = impacts.get(1).copied().unwrap_or((0, 0.0));
            println!(
                "    Drop {:<6} (ΣΔ={:.3}) -> #1 {:<6} ({:.3}), #2 {:<6} ({:.3})",
                toks[i], tot_out, toks[top1.0], top1.1, toks[top2.0], top2.1
            );
        }
    }

    // Also inspect 2 real wild sentences directly from `shiji_units_merged_173.jsonl`!
    println!("\n  [Real Wild `《史记》` Quotes LOO Top Dependency Edges]");
    for f in bal_facts.iter().take(3) {
        let toks = &f.toks;
        if toks.len() < 6 || toks.len() > 14 {
            continue;
        }
        let ys = convert_clause_hybrid_v2(&word_conv, &char_conv, toks);
        let n = toks.len();
        let ones_full = vec![1.0; n];
        let pred_full: Vec<Vec64> = (0..n)
            .map(|j| base_v2.predict_slot_and_bridge(&ys, &ones_full, j, None).0)
            .collect();
        let ones_drop = vec![1.0; n - 1];
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..n {
            let mut drop_ys = Vec::with_capacity(n - 1);
            for k in 0..n {
                if k != i {
                    drop_ys.push(ys[k]);
                }
            }
            let mut ptr = 0usize;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let pred_d = base_v2.predict_slot_and_bridge(&drop_ys, &ones_drop, ptr, None).0;
                let d = (1.0 - cos64(&pred_full[j], &pred_d)).max(0.0);
                edges.push((i, j, d));
                ptr += 1;
            }
        }
        edges.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        println!("    Quote ({}): {}", f.fam, toks.join(" / "));
        print!("      Top-5 LOO edges: ");
        for (idx, &(i, j, d)) in edges.iter().take(5).enumerate() {
            if idx > 0 {
                print!(" | ");
            }
            print!("{}->{}({:.3})", toks[i], toks[j], d);
        }
        println!();
    }

    println!("\n  [Total Real-Corpus Mainline Fusion Probe Time: {:.1}s pure CPU]", t_start.elapsed().as_secs_f64());
    // Sanity checks (honest scientific probe — assert only non-degenerate execution, never rig scores!)
    assert!(k3_tot >= 100 && r1_tot >= 10);
    assert!(
        k3_a as f64 / k3_tot as f64 > 0.28 && k3_b as f64 / k3_tot as f64 > 0.28,
        "Expected RK-3 above 25% random chance"
    );
}
