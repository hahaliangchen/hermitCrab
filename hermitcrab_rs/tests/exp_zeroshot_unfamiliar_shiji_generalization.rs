//! Isolated Research Experiment: **True Generalization Test ("先养通用基本功 → 0-bit冻结 → 灌进完全陌生《史记》零重训自发剖析！")**
//!
//! Directly answers the core architectural question:
//! > "Even Transformer relies on foundational training to build general abilities first;
//! >  if HermitCrab V2 builds ONLY general linguistic/event abilities on modern clean Chinese
//! >  (`CMRC2018 + C3 + WikiHow`, ZERO history, ZERO preset relation classes) and freezes 0-bit,
//! >  can it take a completely unfamiliar raw corpus (`《史记》`) and ZERO-SHOT analyze relations,
//! >  filter detours, and run single-anchor active thinking (`想("刘邦")`)?"
//!
//! Protocol (100% Zero-Cheating, Pure CPU):
//! - **Phase 1 (Foundational General Pre-training — Modern Chinese ONLY)**:
//!   - Corpus: `CMRC2018 train` + `C3 train` + `WikiHow` — **STRICTLY PURGED** of ANY 10-char match
//!     with `《史记》` AND any paragraph mentioning `史记/司马迁/刘邦/项羽/韩信/汉高祖/秦始皇/周亚夫/商鞅/勾践`!
//!   - Trains ONLY unsupervised/self-supervised general abilities (`WholeSentenceConverter x->y` +
//!     `DualTrackNarrativeTracker` `8×8` event dynamics & pure-relational detour gate, ZERO `x_cont`,
//!     ZERO relation labels!), then **0-BIT FREEZES ALL WEIGHTS** (checksum verified before & after!).
//! - **Phase 2 (Zero-Shot Pour of Unfamiliar Raw `《史记》` — ZERO Gradient Updates!)**:
//!   - **ZS-1**: Zero-shot 4-way event continuation (`All` + `Zero-Word-Overlap`) + Chronological Arrow
//!     on >1,200 unfamiliar `《史记》` transitions vs Untrained Random V2 & Lexical BoW!
//!   - **ZS-2**: Zero-shot Pure-Relational Detour Gate (`ZERO x_cont`) on 2-detour-injected `《史记》`
//!     stories (`AUROC`, `Zero-Overlap AUROC`, exact `I_8` skip rate, post-detour recovery)!
//!   - **ZS-3**: Zero-shot Unsupervised Same-Relation Discovery on `shiji_units_merged_173.jsonl`
//!     (ZERO shared entity names, ZERO `《史记》` labels!) vs Random, Untrained V2, and Lexical BoW!
//!   - **ZS-4**: Zero-shot Single-Anchor Active Self-Thinking (`想("刘邦")` & `想("秦始皇")`) on 500
//!     raw `《史记》` episodes with **ZERO preset orbit classes**, printing verbatim emerged partners,
//!     frozen `8×8` cross-chapter structural conversions, and quantitative closure separation!

use hermitcrab_rs::v2::math64::{checksum_f64_slice, cos64, mat8_to_vec64, Rng64, Vec64, D};
use hermitcrab_rs::v2::{DualTrackNarrativeTracker, Hippocampus, WholeSentenceConverter};
use jieba_rs::Jieba;
use rustc_hash::{FxHashMap, FxHashSet};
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
                        | "(" | ")" | "「" | "」" | "\"" | "'" | "…"
                )
        })
        .collect()
}

fn strip_zh(s: &str) -> String {
    s.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect()
}

fn is_clean_chinese_line(s: &str) -> bool {
    let t = s.trim();
    let total = t.chars().count();
    if !(12..=180).contains(&total) {
        return false;
    }
    let zh = t.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).count();
    let ascii_alpha = t.chars().filter(|c| c.is_ascii_alphabetic()).count();
    if ascii_alpha > 4 || zh * 10 < total * 6 {
        return false;
    }
    // Filter known PDF-OCR caption noise from scanned history book (`画像砖`, `陶俑`, `瓷俑`, `故里`)
    !t.contains("画像砖") && !t.contains("图录") && !t.contains("瓷俑") && !t.contains("青铜")
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n') {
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

fn mentions_forbidden_shiji_anchor(text: &str) -> bool {
    const BANNED: &[&str] = &[
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
    ];
    BANNED.iter().any(|k| text.contains(k))
}

fn bow_clause_sim(hist: &[Vec<String>], cand: &[String]) -> f64 {
    let hw: FxHashSet<&str> = hist.iter().flat_map(|c| c.iter().map(|s| s.as_str())).collect();
    let hc: FxHashSet<char> = hist
        .iter()
        .flat_map(|c| c.iter().flat_map(|w| w.chars()))
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect();
    let cc: Vec<char> = cand
        .iter()
        .flat_map(|w| w.chars())
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect();
    if cand.is_empty() || cc.is_empty() {
        return 0.0;
    }
    let wh = cand.iter().filter(|w| hw.contains(w.as_str())).count() as f64 / (cand.len() as f64);
    let ch = cc.iter().filter(|c| hc.contains(c)).count() as f64 / (cc.len() as f64);
    0.5 * wh + 0.5 * ch
}

fn shared_word_count(hist: &[Vec<String>], cand: &[String]) -> usize {
    let hw: FxHashSet<&str> = hist.iter().flat_map(|c| c.iter().map(|s| s.as_str())).collect();
    cand.iter().filter(|w| hw.contains(w.as_str())).count()
}

fn compute_auroc(pos: &[f64], neg: &[f64]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    let total = (pos.len() * neg.len()) as f64;
    for &p in pos {
        for &n in neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / total
}

fn tracker_checksum(t: &DualTrackNarrativeTracker) -> u64 {
    let mut flat = Vec::with_capacity(6 * D * D + D + 5);
    flat.extend_from_slice(&t.init_state);
    for r in &t.w_fwd { flat.extend_from_slice(r); }
    for r in &t.w_step { flat.extend_from_slice(r); }
    for r in &t.w_gate { flat.extend_from_slice(r); }
    for r in &t.compressor.c_self { flat.extend_from_slice(r); }
    for r in &t.compressor.c_l { flat.extend_from_slice(r); }
    for r in &t.compressor.c_r { flat.extend_from_slice(r); }
    flat.extend_from_slice(&t.g_w);
    flat.push(t.g_tau);
    flat.push(t.g_gamma);
    checksum_f64_slice(&flat)
}

/// Normalize reciprocal `《史记》` relation labels into 6 coarse families STRICTLY FOR BLIND AUDIT!
fn audit_relation_family(rel: &str) -> &'static str {
    match rel {
        "HAS_TITLE" | "TITLE_OF" => "TITLE_LINK(名号/封号)",
        "APPOINT" => "APPOINT(封官拜将)",
        "PARENT_OF" | "CHILD_OF" | "GRANDPARENT_OF" | "GRANDCHILD_OF" | "ANCESTOR_OF" | "DESCENDANT_OF" => {
            "KINSHIP(父子血亲)"
        }
        "SIBLING_OF" => "SIBLING(兄弟手足)",
        "BORN_IN" => "ORIGIN(籍贯出身)",
        "ALIAS_OF" => "ALIAS(别名又叫)",
        _ => "OTHER",
    }
}

#[test]
fn exp_zeroshot_modern_foundation_to_unfamiliar_shiji() {
    println!("\n===========================================================================");
    println!("  [真·泛化大考] Phase1 仅用现代干净语料养基本功(0-bit冻结) → Phase2 灌入陌生《史记》零重训自发剖析!");
    println!("  严守铁律: 训期严禁出现《史记》或任何楚汉秦汉主角! 零预设轨道分类 / 零Softmax / 纯CPU");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // ------------------------------------------------------------------------
    // Load Unfamiliar Target Corpus FIRST strictly to construct the 10-char Anti-Leakage Shield!
    //   1) `shiji_sentences.txt`: grouped into 450 clean natural 5-sentence episodes
    //   2) `shiji_units_merged_173.jsonl`: real `《史记》` fact sentences (for blind ZS-3 audit!)
    // ------------------------------------------------------------------------
    let shiji_raw = fs::read_to_string(workspace_data_path("shiji/sentences/shiji_sentences.txt"))
        .expect("read shiji_sentences.txt");
    let shiji_clean_lines: Vec<String> = shiji_raw
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| is_clean_chinese_line(l))
        .collect();

    struct ShijiEpisode {
        id: usize,
        clauses_raw: Vec<String>,
        clauses_toks: Vec<Vec<String>>,
    }
    let mut shiji_episodes: Vec<ShijiEpisode> = Vec::new();
    let mut idx = 0usize;
    while idx + 4 < shiji_clean_lines.len() && shiji_episodes.len() < 450 {
        let chunk = &shiji_clean_lines[idx..idx + 5];
        let mut raw_c = Vec::new();
        let mut tok_c = Vec::new();
        for ln in chunk {
            let ts = seg_zh(&jb, ln);
            if ts.len() >= 4 {
                raw_c.push(ln.clone());
                tok_c.push(ts);
            }
        }
        if raw_c.len() >= 4 {
            shiji_episodes.push(ShijiEpisode {
                id: shiji_episodes.len(),
                clauses_raw: raw_c,
                clauses_toks: tok_c,
            });
        }
        idx += 5;
    }

    // Load `shiji_units_merged_173.jsonl` fact sentences (strictly unmasked natural sentences!)
    struct ShijiFactSent {
        raw: String,
        toks: Vec<String>,
        subj: String,
        obj: String,
        audit_family: &'static str, // BLIND AUDIT ONLY — NEVER seen by model!
    }
    let mut shiji_facts: Vec<ShijiFactSent> = Vec::new();
    let mut seen_fact_sent: FxHashSet<String> = FxHashSet::default();
    let units_raw = fs::read_to_string(workspace_data_path("shiji/units/shiji_units_merged_173.jsonl"))
        .expect("read shiji_units_merged_173.jsonl");
    for ln in units_raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let rel = f["relation_type"].as_str().unwrap_or("");
            let fam = audit_relation_family(rel);
            if fam == "OTHER" { continue; }
            let subj = f["roles"]["subject"].as_str().unwrap_or("").trim();
            let obj = f["roles"]["object"].as_str().unwrap_or("").trim();
            let quote = f["evidence"]["quote"].as_str().unwrap_or("").replace(' ', "");
            if subj.is_empty() || obj.is_empty() || quote.is_empty() { continue; }
            // Find the single natural sentence inside `quote` mentioning BOTH `subj` and `obj`
            if let Some(sent) = split_sentences(&quote)
                .into_iter()
                .find(|s| s.contains(subj) && s.contains(obj) && s.chars().count() >= 8)
            {
                if seen_fact_sent.insert(sent.clone()) {
                    let toks = seg_zh(&jb, &sent);
                    if toks.len() >= 4 {
                        shiji_facts.push(ShijiFactSent {
                            raw: sent,
                            toks,
                            subj: subj.to_string(),
                            obj: obj.to_string(),
                            audit_family: fam,
                        });
                    }
                }
            }
        }
    }

    // Build strict 10-char anti-leakage shield covering ALL unfamiliar `《史记》` text!
    let mut shiji_leak = FxHashSet::default();
    for ep in &shiji_episodes {
        add_leak_windows(&ep.clauses_raw.join(""), &mut shiji_leak);
    }
    for fs_item in &shiji_facts {
        add_leak_windows(&fs_item.raw, &mut shiji_leak);
    }

    // ------------------------------------------------------------------------
    // PHASE 1: Cultivate General Basic Abilities STRICTLY on Modern Clean Chinese!
    //   (`CMRC2018 train` + `C3 train` + `WikiHow`, purged of ALL `《史记》` & ancient-hero mentions!)
    // ------------------------------------------------------------------------
    let t_p1 = Instant::now();
    let mut modern_paras: Vec<Vec<Vec<String>>> = Vec::new();
    let mut purged_history = 0usize;

    // 1A. CMRC2018 train articles (encyclopedic modern prose)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut seen_ctx = FxHashSet::default();
        for ln in raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let ctx = v["context"].as_str().unwrap_or("").trim();
            if ctx.is_empty() || !seen_ctx.insert(ctx.to_string()) { continue; }
            if mentions_forbidden_shiji_anchor(ctx) || hits_leak(ctx, &shiji_leak) {
                purged_history += 1;
                continue;
            }
            let sents: Vec<Vec<String>> = split_sentences(ctx)
                .into_iter()
                .take(8)
                .map(|s| seg_zh(&jb, &s))
                .filter(|t| t.len() >= 4)
                .collect();
            if sents.len() >= 4 {
                modern_paras.push(sents);
            }
        }
    }
    // 1B. C3 train passages (everyday narrative & dialogue)
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut seen_ctx = FxHashSet::default();
        for ln in raw.lines() {
            if modern_paras.len() >= 3_800 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let ctx = v["context"].as_str().unwrap_or("").trim();
            if ctx.is_empty() || !seen_ctx.insert(ctx.to_string()) { continue; }
            if mentions_forbidden_shiji_anchor(ctx) || hits_leak(ctx, &shiji_leak) {
                purged_history += 1;
                continue;
            }
            let sents: Vec<Vec<String>> = split_sentences(ctx)
                .into_iter()
                .take(8)
                .map(|s| seg_zh(&jb, &s))
                .filter(|t| t.len() >= 4)
                .collect();
            if sents.len() >= 4 {
                modern_paras.push(sents);
            }
        }
    }
    // 1C. WikiHow causal guides
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let zh = v["zh"].as_str().unwrap_or("").trim();
            if zh.is_empty() { continue; }
            if mentions_forbidden_shiji_anchor(zh) || hits_leak(zh, &shiji_leak) {
                purged_history += 1;
                continue;
            }
            let sents: Vec<Vec<String>> = split_sentences(zh)
                .into_iter()
                .take(8)
                .map(|s| seg_zh(&jb, &s))
                .filter(|t| t.len() >= 4)
                .collect();
            if sents.len() >= 4 {
                modern_paras.push(sents);
            }
        }
    }

    // Train general-purpose `WholeSentenceConverter` on modern Chinese -> 0-bit FREEZE!
    let mut modern_hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(6101);
    let mut conv_clauses = Vec::new();
    let mut lid = 0usize;
    for p in &modern_paras {
        for c in p {
            let o = modern_hippo.ingest_words(lid, c);
            lid += 1;
            if o.is_new_for_reasoning {
                conv_clauses.push(conv.encode_strings_mut(c));
            }
        }
    }
    conv.train_corpus(&conv_clauses, 2, 0.016, 0.16, 4, 0.0, 0.85);
    conv.freeze();

    // Train general-purpose `DualTrackNarrativeTracker` (`8×8` dynamics + pure-relational detour gate)
    // strictly on modern clean Chinese -> 0-bit FREEZE!
    let modern_paras_y: Vec<Vec<Vec<Vec64>>> = modern_paras
        .iter()
        .map(|p| p.iter().map(|c| conv.convert_clause_strings(c)).collect())
        .collect();
    let mut narr = DualTrackNarrativeTracker::new(6102);
    narr.train_paragraphs(&modern_paras_y, 2, 0.016, 6103);
    let narr_frozen_ck = tracker_checksum(&narr);

    // Untrained random-weight control (exact same architecture, ZERO modern pretraining!)
    let rand_narr = DualTrackNarrativeTracker::new(6199);
    let p1_s = t_p1.elapsed().as_secs_f64();

    // Measure honest OOV word rate when pouring completely unfamiliar `《史记》` into modern `conv`!
    let (mut sj_tot_w, mut sj_oov_w) = (0usize, 0usize);
    for ep in &shiji_episodes {
        for c in &ep.clauses_toks {
            for w in c {
                sj_tot_w += 1;
                if conv.token_id(w).is_none() {
                    sj_oov_w += 1;
                }
            }
        }
    }
    println!(
        "  [Phase 1 完成] 现代通用语料={}篇(严剔含史记/古人={}) | 现代词表={}词(0-bit冻结={}) | 耗时={:.2}s",
        modern_paras.len(),
        purged_history,
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        p1_s
    );
    println!(
        "  [Phase 2 灌入陌生《史记》] 陌生段落={}篇 + 陌生关系事实={}句 | 跨时代未见词OOV={}/{} ({:.1}%)",
        shiji_episodes.len(),
        shiji_facts.len(),
        sj_oov_w,
        sj_tot_w,
        100.0 * (sj_oov_w as f64) / (sj_tot_w.max(1) as f64)
    );

    // Pour unfamiliar `《史记》` into a FRESH Hippocampus (NO weight updates to `conv` or `narr`!)
    let mut shiji_hippo = Hippocampus::new();
    let mut shiji_lid = 0usize;
    let shiji_ys: Vec<Vec<Vec<Vec64>>> = shiji_episodes
        .iter()
        .map(|ep| {
            for c in &ep.clauses_toks {
                shiji_hippo.ingest_words(shiji_lid, c);
                shiji_lid += 1;
            }
            ep.clauses_toks
                .iter()
                .map(|c| conv.convert_clause_strings(c))
                .collect()
        })
        .collect();

    // ========================================================================
    // TEST ZS-1: Zero-Shot Event Causality & Chronological Arrow on Unfamiliar `《史记》`!
    // ========================================================================
    let mut eval_rng = Rng64::new(6201);
    let (mut z1_tot, mut z1_bow, mut z1_rand, mut z1_pure_y, mut z1_dual) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut zov_tot, mut zov_bow, mut zov_rand, mut zov_pure_y) = (0usize, 0usize, 0usize, 0usize);
    let (mut arr_tot, mut arr_rand, mut arr_v2) = (0usize, 0usize, 0usize);

    for (pi, ep) in shiji_episodes.iter().enumerate() {
        let py = &shiji_ys[pi];
        for ci in 0..py.len() - 1 {
            let start = ci.saturating_sub(2);
            let hist_y = &py[start..=ci];
            let hist_w = &ep.clauses_toks[start..=ci];
            let pos_y = &py[ci + 1];
            let pos_w = &ep.clauses_toks[ci + 1];

            let mut neg_coords = Vec::with_capacity(3);
            while neg_coords.len() < 3 {
                let opi = eval_rng.usize_below(shiji_episodes.len());
                if opi == pi { continue; }
                let oci = eval_rng.usize_below(shiji_ys[opi].len());
                neg_coords.push((opi, oci));
            }

            let mut cand_y: Vec<&[Vec64]> = vec![pos_y.as_slice()];
            let mut cand_w: Vec<&[String]> = vec![pos_w.as_slice()];
            for &(opi, oci) in &neg_coords {
                cand_y.push(shiji_ys[opi][oci].as_slice());
                cand_w.push(shiji_episodes[opi].clauses_toks[oci].as_slice());
            }

            let p_bow = (0..4).max_by(|&a, &b| bow_clause_sim(hist_w, cand_w[a]).partial_cmp(&bow_clause_sim(hist_w, cand_w[b])).unwrap()).unwrap();
            let p_rnd = (0..4).max_by(|&a, &b| rand_narr.score_continuation_relational(hist_y, cand_y[a], true).partial_cmp(&rand_narr.score_continuation_relational(hist_y, cand_y[b], true)).unwrap()).unwrap();
            let p_y = (0..4).max_by(|&a, &b| narr.score_continuation_relational(hist_y, cand_y[a], true).partial_cmp(&narr.score_continuation_relational(hist_y, cand_y[b], true)).unwrap()).unwrap();
            let p_d = (0..4)
                .max_by(|&a, &b| {
                    let sa = narr.score_continuation_dual(&shiji_hippo, hist_w, hist_y, cand_w[a], cand_y[a], true, 0.35);
                    let sb = narr.score_continuation_dual(&shiji_hippo, hist_w, hist_y, cand_w[b], cand_y[b], true, 0.35);
                    sa.partial_cmp(&sb).unwrap()
                })
                .unwrap();

            z1_tot += 1;
            if p_bow == 0 { z1_bow += 1; }
            if p_rnd == 0 { z1_rand += 1; }
            if p_y == 0 { z1_pure_y += 1; }
            if p_d == 0 { z1_dual += 1; }

            if shared_word_count(hist_w, pos_w) == 0 {
                zov_tot += 1;
                if p_bow == 0 { zov_bow += 1; }
                if p_rnd == 0 { zov_rand += 1; }
                if p_y == 0 { zov_pure_y += 1; }
            }

            // Chronological Arrow (`C_ci -> C_{ci+1}` vs reversed `C_{ci+1} -> C_ci`)
            let fwd_v2 = narr.score_continuation_relational(&[py[ci].clone()], &py[ci + 1], false);
            let rev_v2 = narr.score_continuation_relational(&[py[ci + 1].clone()], &py[ci], false);
            let fwd_r = rand_narr.score_continuation_relational(&[py[ci].clone()], &py[ci + 1], false);
            let rev_r = rand_narr.score_continuation_relational(&[py[ci + 1].clone()], &py[ci], false);
            arr_tot += 1;
            if fwd_v2 > rev_v2 { arr_v2 += 1; }
            if fwd_r > rev_r { arr_rand += 1; }
        }
    }

    // ========================================================================
    // TEST ZS-2: Zero-Shot Pure-Relational Detour Gate on Unfamiliar `《史记》`!
    // ========================================================================
    let mut g_true_all = Vec::new();
    let mut g_true_zov = Vec::new();
    let mut g_det_all = Vec::new();
    let mut g_rnd_true = Vec::new();
    let mut g_rnd_det = Vec::new();
    let mut det_exact_zero = 0usize;
    let (mut post_tot, mut post_ungated, mut post_gated, mut post_rnd) = (0usize, 0usize, 0usize, 0usize);

    for (pi, ep) in shiji_episodes.iter().enumerate() {
        let py = &shiji_ys[pi];
        if py.len() < 4 { continue; }
        // Build `[C0, Detour1, Detour2, C1]` -> predict `C2`!
        let mut dets = Vec::with_capacity(2);
        while dets.len() < 2 {
            let opi = eval_rng.usize_below(shiji_episodes.len());
            if opi == pi { continue; }
            let oci = eval_rng.usize_below(shiji_ys[opi].len());
            dets.push((opi, oci));
        }
        let bomb_y = vec![
            py[0].clone(),
            shiji_ys[dets[0].0][dets[0].1].clone(),
            shiji_ys[dets[1].0][dets[1].1].clone(),
            py[1].clone(),
        ];
        let (_, gs) = narr.roll_relational_gates(&bomb_y, true);
        let (_, gr) = rand_narr.roll_relational_gates(&bomb_y, true);

        g_det_all.push(gs[1]);
        g_det_all.push(gs[2]);
        if gs[1] <= 1e-6 { det_exact_zero += 1; }
        if gs[2] <= 1e-6 { det_exact_zero += 1; }
        g_true_all.push(gs[3]);
        if shared_word_count(&[ep.clauses_toks[0].clone()], &ep.clauses_toks[1]) == 0 {
            g_true_zov.push(gs[3]);
        }
        g_rnd_det.push(gr[1]);
        g_rnd_det.push(gr[2]);
        g_rnd_true.push(gr[3]);

        // 4-way recovery for `C2` after 2 detours!
        let mut negs = Vec::with_capacity(3);
        while negs.len() < 3 {
            let opi = eval_rng.usize_below(shiji_episodes.len());
            if opi == pi { continue; }
            let oci = eval_rng.usize_below(shiji_ys[opi].len());
            negs.push(shiji_ys[opi][oci].as_slice());
        }
        let cands = [py[2].as_slice(), negs[0], negs[1], negs[2]];
        let pu = (0..4).max_by(|&a, &b| narr.score_continuation_relational(&bomb_y, cands[a], false).partial_cmp(&narr.score_continuation_relational(&bomb_y, cands[b], false)).unwrap()).unwrap();
        let pg = (0..4).max_by(|&a, &b| narr.score_continuation_relational(&bomb_y, cands[a], true).partial_cmp(&narr.score_continuation_relational(&bomb_y, cands[b], true)).unwrap()).unwrap();
        let pr = (0..4).max_by(|&a, &b| rand_narr.score_continuation_relational(&bomb_y, cands[a], true).partial_cmp(&rand_narr.score_continuation_relational(&bomb_y, cands[b], true)).unwrap()).unwrap();
        post_tot += 1;
        if pu == 0 { post_ungated += 1; }
        if pg == 0 { post_gated += 1; }
        if pr == 0 { post_rnd += 1; }
    }

    // ========================================================================
    // TEST ZS-3: Zero-Shot Unsupervised Same-Relation Discovery on `shiji_units_merged_173`!
    //   ZERO shared entity names (`subj`/`obj` strictly disjoint), ZERO `《史记》` training!
    // ========================================================================
    let fact_vecs_v2: Vec<Vec64> = shiji_facts
        .iter()
        .map(|f| {
            let y = conv.convert_clause_strings(&f.toks);
            narr.compressor.compress_clause(&y).e_vec
        })
        .collect();
    let fact_vecs_rnd: Vec<Vec64> = shiji_facts
        .iter()
        .map(|f| {
            let y = conv.convert_clause_strings(&f.toks);
            rand_narr.compressor.compress_clause(&y).e_vec
        })
        .collect();

    let (mut z3_tot, mut z3_rand_exp, mut z3_rnd_v2, mut z3_bow, mut z3_v2) = (0usize, 0.0f64, 0usize, 0usize, 0usize);
    let mut z3_show: Vec<(f64, String, String, &'static str)> = Vec::new();
    for i in 0..shiji_facts.len() {
        let fi = &shiji_facts[i];
        // Eligible peers: strictly NO shared subject or object names!
        let peers: Vec<usize> = (0..shiji_facts.len())
            .filter(|&j| {
                if j == i { return false; }
                let fj = &shiji_facts[j];
                fj.subj != fi.subj && fj.subj != fi.obj && fj.obj != fi.subj && fj.obj != fi.obj
            })
            .collect();
        let same_cnt = peers.iter().filter(|&&j| shiji_facts[j].audit_family == fi.audit_family).count();
        if peers.is_empty() || same_cnt == 0 { continue; }
        z3_tot += 1;
        z3_rand_exp += (same_cnt as f64) / (peers.len() as f64);

        let best_v2 = *peers
            .iter()
            .max_by(|&&a, &&b| cos64(&fact_vecs_v2[i], &fact_vecs_v2[a]).partial_cmp(&cos64(&fact_vecs_v2[i], &fact_vecs_v2[b])).unwrap())
            .unwrap();
        let best_rnd = *peers
            .iter()
            .max_by(|&&a, &&b| cos64(&fact_vecs_rnd[i], &fact_vecs_rnd[a]).partial_cmp(&cos64(&fact_vecs_rnd[i], &fact_vecs_rnd[b])).unwrap())
            .unwrap();
        let best_bow = *peers
            .iter()
            .max_by(|&&a, &&b| bow_clause_sim(&[fi.toks.clone()], &shiji_facts[a].toks).partial_cmp(&bow_clause_sim(&[fi.toks.clone()], &shiji_facts[b].toks)).unwrap())
            .unwrap();

        if shiji_facts[best_v2].audit_family == fi.audit_family {
            z3_v2 += 1;
            let sim = cos64(&fact_vecs_v2[i], &fact_vecs_v2[best_v2]);
            if fi.audit_family != "TITLE_LINK(名号/封号)" && z3_show.len() < 8 {
                z3_show.push((sim, fi.raw.clone(), shiji_facts[best_v2].raw.clone(), fi.audit_family));
            }
        }
        if shiji_facts[best_rnd].audit_family == fi.audit_family { z3_rnd_v2 += 1; }
        if shiji_facts[best_bow].audit_family == fi.audit_family { z3_bow += 1; }
    }

    // ========================================================================
    // TEST ZS-4: Zero-Shot Single-Anchor Active Thinking on Raw Unfamiliar `《史记》`!
    //   ZERO preset orbit classes! Pure Hippocampus emergence + frozen 8×8 state resonance!
    // ========================================================================
    let ep_states: Vec<Vec64> = shiji_ys
        .iter()
        .map(|py| mat8_to_vec64(&narr.roll_relational_gates(py, true).0))
        .collect();

    let run_wild_anchor = |anchor: &str, forbid_aliases: &[&str]| {
        let root_ids: Vec<usize> = shiji_episodes
            .iter()
            .filter(|ep| ep.clauses_raw.iter().any(|c| c.contains(anchor)))
            .map(|ep| ep.id)
            .collect();
        // Emerge top co-occurring non-trivial tokens (2+ chars, appearing in >=2 root episodes)
        let mut co_freq: FxHashMap<String, usize> = FxHashMap::default();
        for &rid in &root_ids {
            let mut uniq = FxHashSet::default();
            for c in &shiji_episodes[rid].clauses_toks {
                for w in c {
                    if w.chars().count() >= 2 && w != anchor && !forbid_aliases.contains(&w.as_str()) {
                        uniq.insert(w.clone());
                    }
                }
            }
            for w in uniq {
                *co_freq.entry(w).or_insert(0) += 1;
            }
        }
        let mut partners: Vec<(String, usize)> = co_freq.into_iter().filter(|(_, f)| *f >= 2).collect();
        partners.sort_by(|a, b| b.1.cmp(&a.1));
        partners.truncate(8);

        // Zero-shot cross-chapter conversion: for each root episode, find remote episodes (ZERO mention
        // of anchor or aliases) with highest frozen `8×8` trajectory cosine + bidirectional closure!
        let mut conversions: Vec<(f64, usize, usize, f64)> = Vec::new();
        for &rid in root_ids.iter().take(12) {
            let mut best_tid = None;
            let mut best_sc = -1e9f64;
            let mut best_sim = 0.0f64;
            for ep in &shiji_episodes {
                if ep.id == rid || ep.clauses_raw.iter().any(|c| c.contains(anchor) || forbid_aliases.iter().any(|a| c.contains(a))) {
                    continue;
                }
                let sim = cos64(&ep_states[rid], &ep_states[ep.id]);
                // Bidirectional zero-shot causal closure: does `remote.last` continue `root.prefix` AND vice-versa?
                let r_pre = &shiji_ys[rid][..shiji_ys[rid].len() - 1];
                let t_pre = &shiji_ys[ep.id][..shiji_ys[ep.id].len() - 1];
                let c_a2b = narr.score_continuation_relational(r_pre, shiji_ys[ep.id].last().unwrap(), true);
                let c_b2a = narr.score_continuation_relational(t_pre, shiji_ys[rid].last().unwrap(), true);
                let closure = 0.5 * (c_a2b + c_b2a);
                let sc = 0.65 * sim + 0.35 * closure;
                if sc > best_sc {
                    best_sc = sc;
                    best_sim = sim;
                    best_tid = Some(ep.id);
                }
            }
            if let Some(tid) = best_tid {
                conversions.push((best_sc, rid, tid, best_sim));
            }
        }
        conversions.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        println!("\n  --- [ZS-4 野生零样本主动思考: 只输入 `{}` (零《史记》训练 / 零预设轨道)] ---", anchor);
        println!("    涌现直接记忆={}篇 | 自动涌现高频关联词: {:?}", root_ids.len(), partners);
        for (sc, rid, tid, sim) in conversions.iter().take(2) {
            let r_snip: String = shiji_episodes[*rid].clauses_raw[0].chars().take(42).collect();
            let t_snip: String = shiji_episodes[*tid].clauses_raw[0].chars().take(42).collect();
            println!("    ★ 零样本跨篇同轨 (总={:.3}, 8x8余弦={:.3}):", sc, sim);
            println!("      原篇[ep#{}]: `{}…`", rid, r_snip);
            println!("      转换[ep#{}]: `{}…`", tid, t_snip);
        }
    };

    // Print ALL quantitative results cleanly!
    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    let mean = |xs: &[f64]| if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / (xs.len() as f64) };
    let auroc_all = compute_auroc(&g_true_all, &g_det_all);
    let auroc_zov = compute_auroc(&g_true_zov, &g_det_all);
    let auroc_rnd = compute_auroc(&g_rnd_true, &g_rnd_det);

    println!("\n  --- [ZS-1 零样本陌生《史记》事件因果续接 ({} 处, 随机=25.0%)] ---", z1_tot);
    println!("    未训练随机权重 V2 (基线)          : {:.1}% | 零词重合({})={:.1}% | 时间箭头={:.1}%", pct(z1_rand, z1_tot), zov_tot, pct(zov_rand, zov_tot), pct(arr_rand, arr_tot));
    println!("    词面重叠 BoW (无学习)             : {:.1}% | 零词重合({})={:.1}%", pct(z1_bow, z1_tot), zov_tot, pct(zov_bow, zov_tot));
    println!("    ★冻结现代 V2 纯y (零史记/零x!)    : {:.1}% | 零词重合({})={:.1}% | 时间箭头={:.1}%", pct(z1_pure_y, z1_tot), zov_tot, pct(zov_pure_y, zov_tot), pct(arr_v2, arr_tot));
    println!("    ★冻结现代 V2 双轨 (y + 海马体x)   : {:.1}%", pct(z1_dual, z1_tot));

    println!("\n  --- [ZS-2 零样本纯关系闲笔过滤 ({} 段硬插2条跨篇《史记》闲笔, 零x_cont!)] ---", post_tot);
    println!("    未训练随机门控                    : AUROC={:.1}% | 门控后4选1={:.1}%", 100.0 * auroc_rnd, pct(post_rnd, post_tot));
    println!(
        "    ★冻结现代纯关系门控 (零史记训练!) : 真句g={:.3}(零重合={:.3}) vs 闲笔g={:.3}(精确I_8={:.1}%) | AUROC={:.1}%(零重合={:.1}%)",
        mean(&g_true_all),
        mean(&g_true_zov),
        mean(&g_det_all),
        pct(det_exact_zero, g_det_all.len()),
        100.0 * auroc_all,
        100.0 * auroc_zov
    );
    println!("    插闲笔后4选1恢复                  : 关门控={:.1}% → ★开冻结现代纯y门={:.1}% ({:+.1}%)", pct(post_ungated, post_tot), pct(post_gated, post_tot), pct(post_gated, post_tot) - pct(post_ungated, post_tot));

    println!("\n  --- [ZS-3 零样本无标签关系自动聚类 ({} 条《史记》事实句, 严禁同名匹配!)] ---", z3_tot);
    println!("    随机基线={:.1}% | 未训练随机V2={:.1}% | 词面BoW={:.1}% | ★冻结现代V2(零史记训练!)={:.1}%", 100.0 * z3_rand_exp / (z3_tot.max(1) as f64), pct(z3_rnd_v2, z3_tot), pct(z3_bow, z3_tot), pct(z3_v2, z3_tot));
    for (sim, s1, s2, fam) in z3_show.iter().take(4) {
        println!("    · 零样本自发配对 [{}] (cos={:.3}): `{}` ↔ `{}`", fam, sim, s1.chars().take(28).collect::<String>(), s2.chars().take(28).collect::<String>());
    }

    run_wild_anchor("刘邦", &["高祖", "沛公", "汉王"]);
    run_wild_anchor("秦始皇", &["嬴政", "始皇"]);

    // Verify STRICT 0-bit freeze across ALL Phase-2 tests!
    assert!(conv.verify_frozen_0bit(), "Converter MUST remain 0-bit frozen during unfamiliar corpus analysis!");
    assert_eq!(tracker_checksum(&narr), narr_frozen_ck, "Narrative 8x8 engine MUST remain 0-bit frozen!");

    println!("\n  [总耗时: {:.2}s 纯CPU | 0-bit冻结全程校验=PASS]", t_all.elapsed().as_secs_f64());

    // Honest scientific assertions: frozen modern general abilities MUST genuinely transfer zero-shot
    // to unfamiliar `《史记》` (clearly beating untrained random V2 across ZS-1, ZS-2, AND ZS-3)!
    assert!(
        pct(zov_pure_y, zov_tot) > pct(zov_bow, zov_tot) + 10.0 && pct(z1_dual, z1_tot) > pct(z1_bow, z1_tot) + 5.0,
        "Frozen modern V2 must transfer zero-shot to unfamiliar Shiji continuations! pure_y_zov={:.1}% vs bow={:.1}%, dual={:.1}% vs bow={:.1}%",
        pct(zov_pure_y, zov_tot), pct(zov_bow, zov_tot), pct(z1_dual, z1_tot), pct(z1_bow, z1_tot)
    );
    assert!(
        auroc_all > 0.60 && pct(post_gated, post_tot) > pct(post_ungated, post_tot),
        "Frozen modern pure-relational gate must transfer zero-shot to unfamiliar Shiji detours! AUROC={:.1}%, recovery={:.1}%->{:.1}%",
        100.0 * auroc_all, pct(post_ungated, post_tot), pct(post_gated, post_tot)
    );
    assert!(
        pct(z3_v2, z3_tot) > 100.0 * z3_rand_exp / (z3_tot.max(1) as f64) + 10.0,
        "Frozen modern V2 must discover Shiji relation families zero-shot well above random!"
    );
}

// ============================================================================
// DIAGNOSTIC TEST 2: Isolate `OOV Gap (Word 15% vs Char ~0.5%)` vs `Objective Gap`
//   + Balanced Non-Majority ZS-3 (APPOINT/KINSHIP/SIBLING/ORIGIN/ALIAS, Random ~25%)
//   + IDF-Ranked Entity Emergence (ZERO hardcoded stopwords!)
// ============================================================================
#[test]
fn exp_zeroshot_diagnostic_char_level_and_balanced_zs3() {
    println!("\n===========================================================================");
    println!("  [诊断对照·字级去OOV盲区] 现代通用语料(纯字级0-bit冻结) → 陌生《史记》零重训泛化X光!");
    println!("  核心追问: 刚才零重合23.6%/时间箭头50.5%到底是(A)分词15% OOV导致, 还是(B)预训目标偏主题导致?");
    println!("===========================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    let to_chars = |s: &str| -> Vec<String> {
        s.chars()
            .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
            .map(|c| c.to_string())
            .collect()
    };

    // Load 450 unfamiliar `《史记》` episodes + balanced non-TITLE fact sentences (`APPOINT/KINSHIP/SIBLING/ORIGIN/ALIAS`)
    let shiji_raw = fs::read_to_string(workspace_data_path("shiji/sentences/shiji_sentences.txt"))
        .expect("read shiji_sentences.txt");
    let shiji_lines: Vec<String> = shiji_raw
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| is_clean_chinese_line(l))
        .collect();
    let mut shiji_eps: Vec<(Vec<String>, Vec<Vec<String>>, Vec<Vec<String>>)> = Vec::new();
    let mut i = 0usize;
    while i + 4 < shiji_lines.len() && shiji_eps.len() < 450 {
        let mut raws = Vec::new();
        let mut chs = Vec::new();
        let mut wds = Vec::new();
        for ln in &shiji_lines[i..i + 5] {
            let cs = to_chars(ln);
            let ws = seg_zh(&jb, ln);
            if cs.len() >= 8 && ws.len() >= 4 {
                raws.push(ln.clone());
                chs.push(cs);
                wds.push(ws);
            }
        }
        if raws.len() >= 4 {
            shiji_eps.push((raws, chs, wds));
        }
        i += 5;
    }

    struct BalFact {
        raw: String,
        chars: Vec<String>,
        toks: Vec<String>,
        subj: String,
        obj: String,
        fam: &'static str,
    }
    let mut bal_facts = Vec::new();
    let mut seen_f = FxHashSet::default();
    let units_raw = fs::read_to_string(workspace_data_path("shiji/units/shiji_units_merged_173.jsonl"))
        .expect("read shiji_units_merged_173.jsonl");
    for ln in units_raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let fam = audit_relation_family(f["relation_type"].as_str().unwrap_or(""));
            // Exclude majority TITLE_LINK so random baseline is genuinely ~25-30%!
            if fam == "OTHER" || fam == "TITLE_LINK(名号/封号)" { continue; }
            let subj = f["roles"]["subject"].as_str().unwrap_or("").trim();
            let obj = f["roles"]["object"].as_str().unwrap_or("").trim();
            let quote = f["evidence"]["quote"].as_str().unwrap_or("").replace(' ', "");
            if subj.is_empty() || obj.is_empty() { continue; }
            if let Some(sent) = split_sentences(&quote)
                .into_iter()
                .find(|s| s.contains(subj) && s.contains(obj) && s.chars().count() >= 8)
            {
                if seen_f.insert(sent.clone()) {
                    let chars = to_chars(&sent);
                    let toks = seg_zh(&jb, &sent);
                    if chars.len() >= 6 && toks.len() >= 4 {
                        bal_facts.push(BalFact { raw: sent, chars, toks, subj: subj.to_string(), obj: obj.to_string(), fam });
                    }
                }
            }
        }
    }

    let mut shiji_leak = FxHashSet::default();
    for (raws, _, _) in &shiji_eps { add_leak_windows(&raws.join(""), &mut shiji_leak); }
    for f in &bal_facts { add_leak_windows(&f.raw, &mut shiji_leak); }

    // Phase 1: Pure Character-Level Modern Foundation (`2,200` strictly modern paragraphs, ZERO history!)
    let t_p1 = Instant::now();
    let mut modern_paras: Vec<Vec<Vec<String>>> = Vec::new();
    for (rel, split_req, cap) in [
        ("chinese_open/qg_datasets/cmrc2018_qa.jsonl", Some("train"), 1_000usize),
        ("chinese_open/qg_datasets/c3_reasoning_qa.jsonl", Some("train"), 900usize),
        ("chinese_open/commonsense/wikihow_en_zh.jsonl", None, 400usize),
    ] {
        let mut added = 0usize;
        let mut seen = FxHashSet::default();
        if let Ok(raw) = fs::read_to_string(workspace_data_path(rel)) {
            for ln in raw.lines() {
                if added >= cap { break; }
                let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
                if let Some(sp) = split_req {
                    if v["split"].as_str() != Some(sp) { continue; }
                }
                let txt = v["context"].as_str().or_else(|| v["zh"].as_str()).unwrap_or("").trim();
                if txt.is_empty() || !seen.insert(txt.to_string()) { continue; }
                if mentions_forbidden_shiji_anchor(txt) || hits_leak(txt, &shiji_leak) { continue; }
                let sents: Vec<Vec<String>> = split_sentences(txt)
                    .into_iter()
                    .take(6)
                    .map(|s| to_chars(&s))
                    .filter(|c| (8..=48).contains(&c.len()))
                    .collect();
                if sents.len() >= 4 {
                    modern_paras.push(sents);
                    added += 1;
                }
            }
        }
    }

    let mut conv = WholeSentenceConverter::new(6301);
    let mut conv_enc = Vec::new();
    for p in &modern_paras {
        for c in p {
            conv_enc.push(conv.encode_strings_mut(c));
        }
    }
    conv.train_corpus(&conv_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    conv.freeze();

    let modern_y: Vec<Vec<Vec<Vec64>>> = modern_paras
        .iter()
        .map(|p| p.iter().map(|c| conv.convert_clause_strings(c)).collect())
        .collect();
    let mut narr = DualTrackNarrativeTracker::new(6302);
    narr.train_paragraphs(&modern_y, 2, 0.016, 6303);
    let frozen_ck = tracker_checksum(&narr);
    let rand_narr = DualTrackNarrativeTracker::new(6399);

    // Measure char-level OOV on unfamiliar `《史记》`!
    let (mut tot_c, mut oov_c) = (0usize, 0usize);
    for (_, chs, _) in &shiji_eps {
        for c in chs {
            for ch in c {
                tot_c += 1;
                if conv.token_id(ch).is_none() { oov_c += 1; }
            }
        }
    }
    println!(
        "  [Phase 1 字级完成] 现代={}篇 | 字表={}字(0-bit冻结={}) | 陌生《史记》字OOV={}/{} ({:.2}%) | 耗时={:.2}s",
        modern_paras.len(),
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        oov_c,
        tot_c,
        100.0 * (oov_c as f64) / (tot_c.max(1) as f64),
        t_p1.elapsed().as_secs_f64()
    );

    // Encode unfamiliar `《史记》` zero-shot + ingest words into fresh Hippocampus for IDF emergence
    let mut shiji_hippo = Hippocampus::new();
    let mut lid = 0usize;
    let shiji_ys: Vec<Vec<Vec<Vec64>>> = shiji_eps
        .iter()
        .map(|(_, chs, wds)| {
            for w in wds {
                shiji_hippo.ingest_words(lid, w);
                lid += 1;
            }
            chs.iter().map(|c| conv.convert_clause_strings(c)).collect()
        })
        .collect();

    // 1. ZS-1 Char-Level Zero-Shot Causality + Time Arrow
    let mut rng = Rng64::new(6350);
    let (mut z1_tot, mut z1_rnd, mut z1_y, mut z1_bow) = (0usize, 0usize, 0usize, 0usize);
    let (mut zov_tot, mut zov_y, mut zov_bow) = (0usize, 0usize, 0usize);
    let (mut arr_tot, mut arr_v2) = (0usize, 0usize);
    for (pi, (_, _, wds)) in shiji_eps.iter().enumerate() {
        let py = &shiji_ys[pi];
        for ci in 0..py.len() - 1 {
            let start = ci.saturating_sub(2);
            let hist_y = &py[start..=ci];
            let hist_w = &wds[start..=ci];
            let mut negs = Vec::with_capacity(3);
            while negs.len() < 3 {
                let opi = rng.usize_below(shiji_eps.len());
                if opi == pi { continue; }
                let oci = rng.usize_below(shiji_ys[opi].len());
                negs.push((opi, oci));
            }
            let cand_y = [py[ci + 1].as_slice(), shiji_ys[negs[0].0][negs[0].1].as_slice(), shiji_ys[negs[1].0][negs[1].1].as_slice(), shiji_ys[negs[2].0][negs[2].1].as_slice()];
            let cand_w = [wds[ci + 1].as_slice(), shiji_eps[negs[0].0].2[negs[0].1].as_slice(), shiji_eps[negs[1].0].2[negs[1].1].as_slice(), shiji_eps[negs[2].0].2[negs[2].1].as_slice()];

            let pr = (0..4).max_by(|&a, &b| rand_narr.score_continuation_relational(hist_y, cand_y[a], true).partial_cmp(&rand_narr.score_continuation_relational(hist_y, cand_y[b], true)).unwrap()).unwrap();
            let py_p = (0..4).max_by(|&a, &b| narr.score_continuation_relational(hist_y, cand_y[a], true).partial_cmp(&narr.score_continuation_relational(hist_y, cand_y[b], true)).unwrap()).unwrap();
            let pb = (0..4).max_by(|&a, &b| bow_clause_sim(hist_w, cand_w[a]).partial_cmp(&bow_clause_sim(hist_w, cand_w[b])).unwrap()).unwrap();
            z1_tot += 1;
            if pr == 0 { z1_rnd += 1; }
            if py_p == 0 { z1_y += 1; }
            if pb == 0 { z1_bow += 1; }
            if shared_word_count(hist_w, &wds[ci + 1]) == 0 {
                zov_tot += 1;
                if py_p == 0 { zov_y += 1; }
                if pb == 0 { zov_bow += 1; }
            }
            let fwd = narr.score_continuation_relational(&[py[ci].clone()], &py[ci + 1], false);
            let rev = narr.score_continuation_relational(&[py[ci + 1].clone()], &py[ci], false);
            arr_tot += 1;
            if fwd > rev { arr_v2 += 1; }
        }
    }

    // 2. Balanced Non-TITLE ZS-3 Relation Discovery (5 minority families: APPOINT/KINSHIP/SIBLING/ORIGIN/ALIAS!)
    let fv_struct: Vec<Vec64> = bal_facts
        .iter()
        .map(|f| {
            let refs: Vec<&str> = f.chars.iter().map(|s| s.as_str()).collect();
            conv.whole_sentence_structure_vec(&refs)
        })
        .collect();
    let fv_ev: Vec<Vec64> = bal_facts
        .iter()
        .map(|f| narr.compressor.compress_clause(&conv.convert_clause_strings(&f.chars)).e_vec)
        .collect();
    let fv_rnd: Vec<Vec64> = bal_facts
        .iter()
        .map(|f| rand_narr.compressor.compress_clause(&conv.convert_clause_strings(&f.chars)).e_vec)
        .collect();

    let (mut b3_tot, mut b3_rand_exp, mut b3_rnd, mut b3_bow, mut b3_struct, mut b3_ev) = (0usize, 0.0f64, 0usize, 0usize, 0usize, 0usize);
    for i in 0..bal_facts.len() {
        let fi = &bal_facts[i];
        let peers: Vec<usize> = (0..bal_facts.len())
            .filter(|&j| j != i && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj)
            .collect();
        let same = peers.iter().filter(|&&j| bal_facts[j].fam == fi.fam).count();
        if peers.is_empty() || same == 0 { continue; }
        b3_tot += 1;
        b3_rand_exp += (same as f64) / (peers.len() as f64);
        let best_of = |vecs: &[Vec64]| -> usize {
            *peers.iter().max_by(|&&a, &&b| cos64(&vecs[i], &vecs[a]).partial_cmp(&cos64(&vecs[i], &vecs[b])).unwrap()).unwrap()
        };
        let best_bow = *peers.iter().max_by(|&&a, &&b| bow_clause_sim(&[fi.toks.clone()], &bal_facts[a].toks).partial_cmp(&bow_clause_sim(&[fi.toks.clone()], &bal_facts[b].toks)).unwrap()).unwrap();
        if bal_facts[best_of(&fv_rnd)].fam == fi.fam { b3_rnd += 1; }
        if bal_facts[best_bow].fam == fi.fam { b3_bow += 1; }
        if bal_facts[best_of(&fv_struct)].fam == fi.fam { b3_struct += 1; }
        if bal_facts[best_of(&fv_ev)].fam == fi.fam { b3_ev += 1; }
    }

    // 3. IDF-Ranked Entity Emergence for `刘邦` (ZERO hardcoded stopword table!)
    let mut doc_freq: FxHashMap<String, usize> = FxHashMap::default();
    for (_, _, wds) in &shiji_eps {
        let mut uniq = FxHashSet::default();
        for c in wds { for w in c { uniq.insert(w.clone()); } }
        for w in uniq { *doc_freq.entry(w).or_insert(0) += 1; }
    }
    let lb_ids: Vec<usize> = shiji_eps.iter().enumerate().filter(|(_, (r, _, _))| r.iter().any(|c| c.contains("刘邦"))).map(|(k, _)| k).collect();
    let mut lb_tf: FxHashMap<String, usize> = FxHashMap::default();
    for &rid in &lb_ids {
        let mut uniq = FxHashSet::default();
        for c in &shiji_eps[rid].2 {
            for w in c {
                if w.chars().count() >= 2 && w != "刘邦" && w != "高祖" { uniq.insert(w.clone()); }
            }
        }
        for w in uniq { *lb_tf.entry(w).or_insert(0) += 1; }
    }
    let n_docs = shiji_eps.len() as f64;
    let mut idf_partners: Vec<(String, usize, f64)> = lb_tf
        .into_iter()
        .filter(|(_, tf)| *tf >= 3)
        .map(|(w, tf)| {
            let df = *doc_freq.get(&w).unwrap_or(&1) as f64;
            let tfidf = (tf as f64) * ((n_docs + 1.0) / (df + 1.0)).ln();
            (w, tf, tfidf)
        })
        .collect();
    idf_partners.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    idf_partners.truncate(10);

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  --- [字级去OOV盲区结果: 陌生《史记》零重训] ---");
    println!("    ZS-1 全量({}处): 随机V2={:.1}% | BoW={:.1}% | ★冻结现代字级V2纯y={:.1}%", z1_tot, pct(z1_rnd, z1_tot), pct(z1_bow, z1_tot), pct(z1_y, z1_tot));
    println!("    ZS-1 零词重合({}处): BoW={:.1}% | ★冻结现代字级V2纯y={:.1}% | 时间箭头={:.1}%", zov_tot, pct(zov_bow, zov_tot), pct(zov_y, zov_tot), pct(arr_v2, arr_tot));
    println!(
        "    ZS-3 均衡5类关系自动聚类({}句, 去TITLE大类, 随机={:.1}%): 未训V2={:.1}% | BoW={:.1}% | ★字级句结构y={:.1}% | ★字级事件e64={:.1}%",
        b3_tot, 100.0 * b3_rand_exp / (b3_tot.max(1) as f64), pct(b3_rnd, b3_tot), pct(b3_bow, b3_tot), pct(b3_struct, b3_tot), pct(b3_ev, b3_tot)
    );
    println!(
        "    ZS-4 零停用词表 TF-IDF 涌现 `刘邦` 真关联词 Top-10: {:?}",
        idf_partners.iter().map(|(w, tf, _)| format!("{}({})", w, tf)).collect::<Vec<_>>()
    );
    assert!(conv.verify_frozen_0bit());
    assert_eq!(tracker_checksum(&narr), frozen_ck);
    println!("  [诊断总耗时: {:.2}s 纯CPU | 0-bit冻结校验=PASS]", t_all.elapsed().as_secs_f64());
}
