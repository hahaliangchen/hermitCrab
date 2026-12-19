//! Step 3 Three-Stage Anchored Starter Curriculum & Real-Data Streaming Evaluation
//! running strictly on the frozen `hermitcrab_rs::v2` library (pure CPU, isolated in `tests/`,
//! zero edits to `src/` or formal weights!).
//!
//! - **Stage A (`data/event_stories.txt` -> `data/event_holdout.txt`)**:
//!     High-density tense/voice/negation/identity-equality causal stories.
//!     Pure open character-level (ZERO external dictionary, ZERO keyword rules!), comparing
//!     Pure `y`-only vs Dual-Track (`y + Hippocampus x_repeat` self-identity recurrence signal)
//!     on 30 strictly unseen holdout cases (unseen names `刘邦/韩信/陆逊/孙权`, unseen `大将军/小兵`).
//! - **Stage B (`data/cross_domain_principles.jsonl`)**:
//!     32 train stories across 4 domains (`history / tech / business / nature_life`) ->
//!     8 strictly unseen test stories across **7 NEVER-SEEN DOMAINS**
//!     (`sports / finance / medicine / engineering / research / diplomacy / agriculture`)!
//!     Evaluates both 8-way Premise-Only Principle ID and 8-way Premise -> Unseen Outcome Matching
//!     against Lexical BoW and unconverted `x_raw` controls.
//! - **Stage C (`15×` Full History Streaming -> 45 Unseen `《史记》` Dirty Long Paragraphs)**:
//!     Streams all clean non-leaked lines from `shiji_segmented.txt` + `zizhitongjian_segmented.txt`
//!     + `ershiwushi_segmented.txt` (strict 10-char window + ±2-line neighborhood anti-leakage purge!)
//!     using `hermitcrab_rs::v2` (`Hippocampus` + `WholeSentenceConverter` + `DualTrackNarrativeTracker`)
//!     and evaluates apples-to-apples against Experiment #10 (`110` quotes) on the exact same
//!     45 unseen `dev+test` `《史记》` long paragraphs (`710` transitions, `517` zero-overlap,
//!     `710` temporal order, `620` detour bombardment with Dual-Track `x+y` gating, `LP-3` acid test)!

use hermitcrab_rs::v2::math64::{cos64, dot64, mat8_to_vec64, matvec64_unit, normalize64, smooth_unit64, Rng64, Vec64, D};
use hermitcrab_rs::v2::{DualTrackNarrativeTracker, Hippocampus, TwoLayerCausalEngine, WholeSentenceConverter};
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

// ============================================================================
// STAGE A: `data/event_stories.txt` (96 train) -> `data/event_holdout.txt` (30 unseen)
//   Pure open character-level (ZERO external dictionary, ZERO keyword lists!)
// ============================================================================
fn parse_event_story_line(line: &str) -> Option<(String, usize)> {
    let clauses = Hippocampus::split_natural_clauses(line);
    if clauses.len() < 4 {
        return None;
    }
    let trigger = clauses[0].clone();
    let rest = clauses[1..].join("。");
    // 6 mutually exclusive causal outcome classes directly observable from S1..S4:
    let label = if rest.contains("误会解开了") {
        5 // MISIDENTIFIED (误认/错认 -> 误会解开 + 名册原样)
    } else if rest.contains("仪式取消了") {
        4 // CANCELLED (没有 -> 仪式取消 + 名册原样)
    } else if rest.contains("仪式尚未开始") {
        2 // NOT_STARTED (准备 -> 仪式未开始 + 名册原样)
    } else if rest.contains("仪式正在进行") {
        3 // IN_PROGRESS (正在 -> 仪式进行中 + 名册原样)
    } else if rest.contains("名册换了人") {
        0 // CHANGE_DONE (正式/已经/将把/改职 -> 仪式结束 + 名册换人)
    } else {
        1 // SAME_DONE (再次 / 同职任命 -> 仪式结束 + 名册原样)
    };
    Some((trigger, label))
}

fn char_tokens(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_string())
        .collect()
}

/// Convert a character sequence into Dual-Track `y` vectors:
/// - `with_x_repeat == false`: pure converted `y` (OOV chars get 1-shot context assimilation)
/// - `with_x_repeat == true`: appends a pure Hippocampus concrete-identity self-recurrence signal
///   (`x_repeat_axis`, orthogonal unit vector) strictly on characters belonging to a repeated
///   >=2-char substring inside the same clause (e.g. `大将军...大将军` vs `小兵...大将军`)!
///   ZERO hardcoded title/keyword list — works for ANY unseen OOV word in any language!
fn convert_stage_a_clause(
    conv: &WholeSentenceConverter,
    chars: &[String],
    with_x_repeat: bool,
    x_repeat_axis: &Vec64,
) -> Vec<Vec64> {
    let mut ys = conv.convert_clause_strings(chars);
    if !with_x_repeat || chars.len() < 4 {
        return ys;
    }
    // Pure Hippocampus concrete self-identity recurrence: mark positions belonging to any
    // non-overlapping repeated >=2-char concrete span inside the same clause!
    let n = chars.len();
    let mut is_repeated = vec![false; n];
    for i in 0..n.saturating_sub(1) {
        for j in (i + 2)..n.saturating_sub(1) {
            if chars[i] == chars[j] && chars[i + 1] == chars[j + 1] {
                is_repeated[i] = true;
                is_repeated[i + 1] = true;
                is_repeated[j] = true;
                is_repeated[j + 1] = true;
            }
        }
    }
    for (t, v) in ys.iter_mut().enumerate() {
        if is_repeated[t] {
            for k in 0..D {
                v[k] += 0.85 * x_repeat_axis[k];
            }
            *v = normalize64(v);
        }
    }
    ys
}

#[test]
fn stage_a_event_stories_tense_voice_negation_and_oov_identity() {
    println!("\n===========================================================================");
    println!("  [Stage A 起步课本1] 动作/主被动/时态/否定/同职恒等 96训->30严格未见盲测");
    println!("===========================================================================");
    let t0 = Instant::now();

    let train_raw = fs::read_to_string(workspace_data_path("event_stories.txt"))
        .expect("read event_stories.txt");
    let holdout_raw = fs::read_to_string(workspace_data_path("event_holdout.txt"))
        .expect("read event_holdout.txt");

    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(6101);
    let mut train_pairs: Vec<(Vec<String>, usize, String)> = Vec::new();
    let mut conv_enc: Vec<Vec<usize>> = Vec::new();

    for (li, line) in train_raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((trig, label)) = parse_event_story_line(line) {
            let toks = char_tokens(&trig);
            let out = hippo.ingest_words(li, &toks);
            if out.is_new_for_reasoning {
                conv_enc.push(conv.encode_strings_mut(&out.words));
                train_pairs.push((out.words, label, trig));
            }
        }
    }

    let mut holdout_pairs: Vec<(Vec<String>, usize, String)> = Vec::new();
    for line in holdout_raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((trig, label)) = parse_event_story_line(line) {
            holdout_pairs.push((char_tokens(&trig), label, trig));
        }
    }

    // Train pure char-level WholeSentenceConverter strictly on the 96 train triggers -> 0-bit freeze!
    conv.train_corpus(&conv_enc, 70, 0.025, 0.16, 6, 0.0, 0.70);
    conv.freeze();

    // Count OOV chars in holdout (honest report: `刘/邦/韩/信/陆/逊/孙/权/鲁/肃/恒/枫/大/兵/把` etc.)
    let mut ho_tot_ch = 0usize;
    let mut ho_oov_ch = 0usize;
    for (toks, _, _) in &holdout_pairs {
        for ch in toks {
            ho_tot_ch += 1;
            if conv.token_id(ch).is_none() {
                ho_oov_ch += 1;
            }
        }
    }

    let outcome_names = [
        "CHANGE_DONE(换人)",
        "SAME_DONE(原样完)",
        "NOT_STARTED(未开始)",
        "IN_PROGRESS(进行中)",
        "CANCELLED(取消)",
        "MISIDENTIFIED(误会)",
    ];
    let mut rng_ax = Rng64::new(6109);
    let x_repeat_axis = rng_ax.unit_vec64();

    // Train BOTH Pure y-only AND Dual-Track (y + Hippocampus x_repeat) on the exact same 96 stories!
    let mut eng_y_only = TwoLayerCausalEngine::new(&outcome_names, 6102);
    let mut eng_dual = TwoLayerCausalEngine::new(&outcome_names, 6102);

    let tr_y_only: Vec<(Vec<Vec<Vec64>>, usize)> = train_pairs
        .iter()
        .map(|(toks, lbl, _)| (vec![convert_stage_a_clause(&conv, toks, false, &x_repeat_axis)], *lbl))
        .collect();
    let tr_dual: Vec<(Vec<Vec<Vec64>>, usize)> = train_pairs
        .iter()
        .map(|(toks, lbl, _)| (vec![convert_stage_a_clause(&conv, toks, true, &x_repeat_axis)], *lbl))
        .collect();

    eng_y_only.train_stories(&tr_y_only, 220, 0.030, 6103);
    eng_dual.train_stories(&tr_dual, 220, 0.030, 6103);

    // Freeze Stage A Block_0 and verify 0-bit integrity!
    eng_dual.freeze_stage1();
    assert!(conv.verify_frozen_0bit());
    assert!(eng_dual.verify_stage1_frozen_0bit());

    let fit_y = tr_y_only.iter().filter(|(s, y)| eng_y_only.predict_effect(s).0 == *y).count();
    let fit_d = tr_dual.iter().filter(|(s, y)| eng_dual.predict_effect(s).0 == *y).count();

    let mut ho_bow_ok = 0usize;
    let mut ho_y_ok = 0usize;
    let mut ho_d_ok = 0usize;
    let mut id_trap_bow_ok = 0usize;
    let mut id_trap_y_ok = 0usize; // Lines 15..18 + 26 (`大将军->大将军`, `小兵->大将军`, `将军->将军`)
    let mut id_trap_d_ok = 0usize;
    let mut id_trap_tot = 0usize;

    println!(
        "  [数据加载] train={} 唯一句(开放字表={}字, 0-bit冻结={}) | holdout={} 句 (未见OOV字率={}/{}, {:.1}%)",
        train_pairs.len(),
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        holdout_pairs.len(),
        ho_oov_ch,
        ho_tot_ch,
        100.0 * (ho_oov_ch as f64) / (ho_tot_ch.max(1) as f64)
    );
    println!("  [训练拟合] 纯y={}/{} | 双轨(y+海马体x_repeat)={}/{}", fit_y, train_pairs.len(), fit_d, train_pairs.len());

    let mut misses_dual = Vec::new();
    for (idx, (toks, exp, raw_trig)) in holdout_pairs.iter().enumerate() {
        // Pure char-level lexical BoW nearest-neighbor control
        let p_bow = train_pairs
            .iter()
            .max_by(|a, b| bow_jaccard(toks, &a.0).partial_cmp(&bow_jaccard(toks, &b.0)).unwrap())
            .map(|x| x.1)
            .unwrap_or(0);
        let (py, _) = eng_y_only.predict_effect(&[convert_stage_a_clause(&conv, toks, false, &x_repeat_axis)]);
        let (pd, cd) = eng_dual.predict_effect(&[convert_stage_a_clause(&conv, toks, true, &x_repeat_axis)]);
        if p_bow == *exp {
            ho_bow_ok += 1;
        }
        if py == *exp {
            ho_y_ok += 1;
        }
        if pd == *exp {
            ho_d_ok += 1;
        } else {
            misses_dual.push((idx + 1, raw_trig.clone(), outcome_names[*exp], outcome_names[pd], cd));
        }
        // Track the 5 hardest OOV title-identity traps (lines 15, 16, 17, 18, 26 -> 0-based 14..=17, 25)
        if matches!(idx, 14 | 15 | 16 | 17 | 25) {
            id_trap_tot += 1;
            if p_bow == *exp {
                id_trap_bow_ok += 1;
            }
            if py == *exp {
                id_trap_y_ok += 1;
            }
            if pd == *exp {
                id_trap_d_ok += 1;
            }
            println!(
                "    [OOV同职陷阱 #{:02}] `{}` | 期望={:<16} | BoW={} | 纯y={} | 双轨={}({:.2})",
                idx + 1,
                raw_trig,
                outcome_names[*exp],
                if p_bow == *exp { "OK  " } else { "MISS" },
                if py == *exp { "OK  " } else { "MISS" },
                if pd == *exp { "OK" } else { "MISS" },
                cd
            );
        }
    }

    println!(
        "  [Stage A 盲测总分 (30条严格未见)] 字面BoW={}/{} ({:.1}%) | 纯y={}/{} ({:.1}%) | 双轨(y+x_repeat)={}/{} ({:.1}%) | OOV同职陷阱: BoW={}/{} vs 纯y={}/{} vs 双轨={}/{} | 耗时={:.2}s",
        ho_bow_ok,
        holdout_pairs.len(),
        100.0 * (ho_bow_ok as f64) / (holdout_pairs.len() as f64),
        ho_y_ok,
        holdout_pairs.len(),
        100.0 * (ho_y_ok as f64) / (holdout_pairs.len() as f64),
        ho_d_ok,
        holdout_pairs.len(),
        100.0 * (ho_d_ok as f64) / (holdout_pairs.len() as f64),
        id_trap_bow_ok,
        id_trap_tot,
        id_trap_y_ok,
        id_trap_tot,
        id_trap_d_ok,
        id_trap_tot,
        t0.elapsed().as_secs_f64()
    );
    if !misses_dual.is_empty() {
        println!("  [双轨失误解剖 (绝不藏拙)]:");
        for (lno, trig, exp, pred, conf) in &misses_dual {
            println!("    [MISS #{:02}] `{}` | 期望={} | 预测={}({:.2})", lno, trig, exp, pred, conf);
        }
    }

    assert_eq!(fit_d, train_pairs.len(), "Stage A dual-track should fit 100% of 96 train stories!");
    assert!(ho_d_ok >= 27, "Stage A dual-track holdout should reach >= 27/30 (90%), got {}/30", ho_d_ok);
    assert!(id_trap_d_ok >= 4, "Dual-track x_repeat must solve unseen OOV identity traps: {}/{}", id_trap_d_ok, id_trap_tot);
}

// ============================================================================
// STAGE B: `data/cross_domain_principles.jsonl`
//   32 Train (history/tech/business/nature_life) -> 8 Unseen Test across 7 NEW DOMAINS!
// ============================================================================
#[derive(Clone, Debug)]
struct PrincipleCase {
    principle: String,
    domain: String,
    premise_clauses: Vec<Vec<String>>,
    premise_raw: String,
    outcome_raw: String,
}

fn seg_jieba(jb: &Jieba, text: &str) -> Vec<String> {
    jb.cut(text, false)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| {
            !s.is_empty()
                && !matches!(
                    s.as_str(),
                    "，" | "。" | "！" | "？" | "；" | "：" | "、" | "“" | "”" | "（" | "）"
                )
        })
        .collect()
}

fn load_cross_domain_principles() -> (Vec<PrincipleCase>, Vec<PrincipleCase>, Vec<String>) {
    let jb = Jieba::new();
    let raw = fs::read_to_string(workspace_data_path("cross_domain_principles.jsonl"))
        .expect("read cross_domain_principles.jsonl");

    let mut principle_list: Vec<String> = Vec::new();
    let mut train_cases = Vec::new();
    let mut test_cases = Vec::new();

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).expect("valid json");
        let principle = v["principle"].as_str().unwrap_or("").to_string();
        let domain = v["domain"].as_str().unwrap_or("").to_string();
        let split = v["split"].as_str().unwrap_or("").to_string();
        if !principle_list.contains(&principle) {
            principle_list.push(principle.clone());
        }

        if split == "train" {
            let text = v["text"].as_str().unwrap_or("");
            let raw_clauses = Hippocampus::split_natural_clauses(text);
            if raw_clauses.len() < 2 {
                continue;
            }
            // Last natural clause is the causal outcome; preceding clauses form the premise!
            let premise_raw = raw_clauses[..raw_clauses.len() - 1].join("，");
            let outcome_raw = raw_clauses[raw_clauses.len() - 1].clone();
            let premise_clauses: Vec<Vec<String>> = raw_clauses[..raw_clauses.len() - 1]
                .iter()
                .map(|c| seg_jieba(&jb, c))
                .filter(|c| !c.is_empty())
                .collect();
            train_cases.push(PrincipleCase {
                principle,
                domain,
                premise_clauses,
                premise_raw,
                outcome_raw,
            });
        } else {
            let prem = v["premise"].as_str().unwrap_or("");
            let outc = v["outcome"].as_str().unwrap_or("");
            let prem_clauses: Vec<Vec<String>> = Hippocampus::split_natural_clauses(prem)
                .iter()
                .map(|c| seg_jieba(&jb, c))
                .filter(|c| !c.is_empty())
                .collect();
            test_cases.push(PrincipleCase {
                principle,
                domain,
                premise_clauses: prem_clauses,
                premise_raw: prem.to_string(),
                outcome_raw: outc.to_string(),
            });
        }
    }
    (train_cases, test_cases, principle_list)
}

/// Also enrich Stage B's unsupervised `WholeSentenceConverter` ONLY with unlabeled domain text
/// from `train` (ZERO test labels, ZERO outcome peeking!). Plus compute pure lexical BoW baseline!
fn bow_jaccard(a: &[String], b: &[String]) -> f64 {
    let sa: FxHashSet<&str> = a.iter().map(|s| s.as_str()).collect();
    let sb: FxHashSet<&str> = b.iter().map(|s| s.as_str()).collect();
    let inter = sa.intersection(&sb).count() as f64;
    let uni = sa.union(&sb).count().max(1) as f64;
    inter / uni
}

#[test]
fn stage_b_cross_domain_principles_7_unseen_domains() {
    println!("\n===========================================================================");
    println!("  [Stage B 起步课本2] 8大跨界因果原理: 4领域32条训 -> 7全新未见领域8条盲测");
    println!("===========================================================================");
    let t0 = Instant::now();

    let (train_cases, test_cases, principles) = load_cross_domain_principles();
    let p_to_id: FxHashMap<&str, usize> = principles
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let p_refs: Vec<&str> = principles.iter().map(|s| s.as_str()).collect();

    // Train unsupervised WholeSentenceConverter on TRAIN clauses ONLY (strict zero peeking at test!)
    // Also add character-augmented bigrams? No — keep 100% pure word + char fallback cleanly!
    // Wait: in Chinese, compound words like `退路/断绝/后撤/后退/阻塞/堵塞` share single characters
    // (`退`, `塞`, `裂`, `简`, `弱`, `强`, `盲`, `缩`) across unseen domains!
    // Let's compare BOTH Word-level (`jieba`) AND Pure Char-level (`char_tokens`) cleanly!
    let mut conv_char = WholeSentenceConverter::new(6201);
    let mut tr_char_enc = Vec::new();
    for tc in &train_cases {
        for c in Hippocampus::split_natural_clauses(&tc.premise_raw) {
            tr_char_enc.push(conv_char.encode_strings_mut(&char_tokens(&c)));
        }
        tr_char_enc.push(conv_char.encode_strings_mut(&char_tokens(&tc.outcome_raw)));
    }
    conv_char.train_corpus(&tr_char_enc, 50, 0.020, 0.14, 6, 0.0, 0.75);
    conv_char.freeze();

    // Helper: convert premise clauses to char-level converted `y` (or raw `x_raw` for Control A!)
    let prem_to_y = |raw_prem: &str, use_y: bool| -> Vec<Vec<Vec64>> {
        Hippocampus::split_natural_clauses(raw_prem)
            .iter()
            .map(|c| {
                let chs = char_tokens(c);
                if use_y {
                    conv_char.convert_clause_strings(&chs)
                } else {
                    let refs: Vec<&str> = chs.iter().map(|s| s.as_str()).collect();
                    conv_char.raw_clause_vecs(&refs)
                }
            })
            .filter(|v| !v.is_empty())
            .collect()
    };

    // Train TwoLayerCausalEngine ONLY on the 32 train premises -> 8 causal principle prototypes!
    let mut eng_v2 = TwoLayerCausalEngine::new(&p_refs, 6202);
    let mut eng_raw = TwoLayerCausalEngine::new(&p_refs, 6202);

    // Pre-align Stage 1 compressor on unlabeled train `(premise_last_clause, outcome_clause)` pairs!
    let pre_pairs: Vec<(Vec<Vec64>, Vec64)> = train_cases
        .iter()
        .map(|tc| {
            let p_cs = prem_to_y(&tc.premise_raw, true);
            let last_p = p_cs.last().cloned().unwrap_or_default();
            let out_chs = char_tokens(&tc.outcome_raw);
            let out_refs: Vec<&str> = out_chs.iter().map(|s| s.as_str()).collect();
            (last_p, conv_char.raw_clause_signature(&out_refs))
        })
        .collect();
    eng_v2.compressor.pretrain_unlabeled_next_clause(&pre_pairs, 120, 0.025, 6203);

    let tr_v2: Vec<(Vec<Vec<Vec64>>, usize)> = train_cases
        .iter()
        .map(|tc| (prem_to_y(&tc.premise_raw, true), p_to_id[tc.principle.as_str()]))
        .collect();
    let tr_raw: Vec<(Vec<Vec<Vec64>>, usize)> = train_cases
        .iter()
        .map(|tc| (prem_to_y(&tc.premise_raw, false), p_to_id[tc.principle.as_str()]))
        .collect();

    eng_v2.train_stories(&tr_v2, 240, 0.028, 6204);
    eng_raw.train_stories(&tr_raw, 240, 0.028, 6204);

    // Also train a clean Outcome -> Principle recognizer ONLY on the 32 train outcomes,
    // SHARING the exact same `effect_protos` coordinate frame as `eng_v2`!
    let mut out_eng = TwoLayerCausalEngine::new(&p_refs, 6205);
    out_eng.effect_protos = eng_v2.effect_protos.clone();
    let tr_out: Vec<(Vec<Vec<Vec64>>, usize)> = train_cases
        .iter()
        .map(|tc| (vec![conv_char.convert_clause_strings(&char_tokens(&tc.outcome_raw))], p_to_id[tc.principle.as_str()]))
        .collect();
    out_eng.train_stories(&tr_out, 220, 0.030, 6206);

    let fit_v2 = tr_v2.iter().filter(|(s, y)| eng_v2.predict_effect(s).0 == *y).count();
    let fit_raw = tr_raw.iter().filter(|(s, y)| eng_raw.predict_effect(s).0 == *y).count();
    println!(
        "  [训练拟合 (32条4领域)] V2(整句转换+跨句预对齐)={}/{} | 无转换原字={}/{} | 开放字表={}字",
        fit_v2,
        train_cases.len(),
        fit_raw,
        train_cases.len(),
        conv_char.vocab_size()
    );

    // Evaluate ALL 8 strictly unseen test cases across 7 BRAND-NEW DOMAINS!
    let mut v2_prem_ok = 0usize;
    let mut raw_prem_ok = 0usize;
    let mut bow_prem_ok = 0usize;
    let mut v2_out_match_ok = 0usize;

    // Precompute unseen outcome 64D causal vectors for Task 2B (8-way matching)
    let unseen_out_vecs: Vec<Vec64> = test_cases
        .iter()
        .map(|tc| {
            let st = vec![conv_char.convert_clause_strings(&char_tokens(&tc.outcome_raw))];
            out_eng.forward_story(&st).judge_cache.pred_64
        })
        .collect();

    println!("\n  --- [严格未见7大全新领域盲测明细 (随机基线=12.5%, 绝不藏拙!)] ---");
    for (ti, tc) in test_cases.iter().enumerate() {
        let exp = p_to_id[tc.principle.as_str()];
        let st_v2 = prem_to_y(&tc.premise_raw, true);
        let st_raw = prem_to_y(&tc.premise_raw, false);

        let (p_v2, c_v2) = eng_v2.predict_effect(&st_v2);
        let (p_raw, c_raw) = eng_raw.predict_effect(&st_raw);

        // Lexical BoW nearest train-story principle baseline
        let test_words: Vec<String> = tc.premise_clauses.iter().flatten().cloned().collect();
        let mut best_bow_p = 0usize;
        let mut best_bow_s = -1.0f64;
        for tr in &train_cases {
            let tr_w: Vec<String> = tr.premise_clauses.iter().flatten().cloned().collect();
            let sc = bow_jaccard(&test_words, &tr_w);
            if sc > best_bow_s {
                best_bow_s = sc;
                best_bow_p = p_to_id[tr.principle.as_str()];
            }
        }

        // Task 2B: Match unseen premise's 64D predicted causal vector against all 8 unseen outcomes!
        let pred_v = eng_v2.forward_story(&st_v2).judge_cache.pred_64;
        let best_out_idx = unseen_out_vecs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| cos64(&pred_v, a).partial_cmp(&cos64(&pred_v, b)).unwrap())
            .map(|(i, _)| i)
            .unwrap();

        if p_v2 == exp { v2_prem_ok += 1; }
        if p_raw == exp { raw_prem_ok += 1; }
        if best_bow_p == exp { bow_prem_ok += 1; }
        if best_out_idx == ti { v2_out_match_ok += 1; }

        println!(
            "    [{:<11}] 期望={:<32} | V2={:<32}({:.2}) {} | 无转换={}({:.2}) | BoW={} | 8选1结局={}",
            tc.domain,
            principles[exp],
            principles[p_v2],
            c_v2,
            if p_v2 == exp { "OK  " } else { "MISS" },
            if p_raw == exp { "OK  " } else { "MISS" },
            c_raw,
            if best_bow_p == exp { "OK  " } else { "MISS" },
            if best_out_idx == ti { "OK  " } else { "MISS" }
        );
    }

    println!(
        "\n  [Stage B-1 原版带锚点总分 (8选1, 随机=12.5%)] 仅看前提判原理: V2={}/8 ({:.1}%) | 无转换={}/8 ({:.1}%) | 词面BoW={}/8 ({:.1}%) | 未见前提->8选1未见结局={}/8 ({:.1}%)",
        v2_prem_ok, 100.0 * (v2_prem_ok as f64) / 8.0,
        raw_prem_ok, 100.0 * (raw_prem_ok as f64) / 8.0,
        bow_prem_ok, 100.0 * (bow_prem_ok as f64) / 8.0,
        v2_out_match_ok, 100.0 * (v2_out_match_ok as f64) / 8.0
    );

    // ------------------------------------------------------------------------
    // Stage B-2: BRUTALLY HONEST ANTI-KEYWORD STRESS TEST!
    //   Strip EVERY >=2-char word from each test premise that appeared verbatim in that
    //   principle's 4 training premises (replacing them with unseen OOV chars `□`),
    //   directly testing the User's Anchor Principle ("没锚点咋连接?")!
    // ------------------------------------------------------------------------
    let mut princ_train_words: Vec<FxHashSet<String>> = vec![FxHashSet::default(); principles.len()];
    for tr in &train_cases {
        let pid = p_to_id[tr.principle.as_str()];
        for c in &tr.premise_clauses {
            for w in c {
                if w.chars().count() >= 2 {
                    princ_train_words[pid].insert(w.clone());
                }
            }
        }
    }
    let mut b2_v2_ok = 0usize;
    let mut b2_raw_ok = 0usize;
    let mut b2_bow_ok = 0usize;
    println!("\n  --- [Stage B-2 去关键词压测: 挖掉所有与同原理训练集重合的>=2字实词锚点!] ---");
    for tc in &test_cases {
        let exp = p_to_id[tc.principle.as_str()];
        let mut masked_clauses_raw = Vec::new();
        let mut masked_words_flat = Vec::new();
        let mut stripped_list = Vec::new();
        for c in &tc.premise_clauses {
            let mut cs = String::new();
            for w in c {
                if w.chars().count() >= 2 && princ_train_words[exp].contains(w) {
                    stripped_list.push(w.clone());
                    for _ in w.chars() {
                        cs.push('□'); // 100% OOV unseen placeholder char
                    }
                } else {
                    cs.push_str(w);
                    masked_words_flat.push(w.clone());
                }
            }
            masked_clauses_raw.push(cs);
        }
        let masked_prem = masked_clauses_raw.join("，");
        let st_v2 = prem_to_y(&masked_prem, true);
        let st_raw = prem_to_y(&masked_prem, false);
        let (p_v2, c_v2) = eng_v2.predict_effect(&st_v2);
        let (p_raw, _) = eng_raw.predict_effect(&st_raw);
        let mut best_bow_p = 0usize;
        let mut best_bow_s = -1.0f64;
        for tr in &train_cases {
            let tr_w: Vec<String> = tr.premise_clauses.iter().flatten().cloned().collect();
            let sc = bow_jaccard(&masked_words_flat, &tr_w);
            if sc > best_bow_s {
                best_bow_s = sc;
                best_bow_p = p_to_id[tr.principle.as_str()];
            }
        }
        if p_v2 == exp { b2_v2_ok += 1; }
        if p_raw == exp { b2_raw_ok += 1; }
        if best_bow_p == exp { b2_bow_ok += 1; }
        println!(
            "    [{:<11}] 挖掉词锚={:?} | V2={}({:.2}) | 无转换={} | BoW={}",
            tc.domain,
            stripped_list,
            if p_v2 == exp { "OK  " } else { "MISS" },
            c_v2,
            if p_raw == exp { "OK  " } else { "MISS" },
            if best_bow_p == exp { "OK  " } else { "MISS" }
        );
    }
    println!(
        "  [Stage B-2 去关键词压测总分 (8选1)] V2={}/8 ({:.1}%) | 无转换={}/8 ({:.1}%) | 词面BoW={}/8 ({:.1}%) | 总耗时={:.2}s",
        b2_v2_ok, 100.0 * (b2_v2_ok as f64) / 8.0,
        b2_raw_ok, 100.0 * (b2_raw_ok as f64) / 8.0,
        b2_bow_ok, 100.0 * (b2_bow_ok as f64) / 8.0,
        t0.elapsed().as_secs_f64()
    );

    assert_eq!(fit_v2, train_cases.len(), "Stage B should fit 100% of 32 train stories");
    assert!(v2_prem_ok >= 5, "Stage B V2 should clearly beat 12.5% random on 7 unseen domains: {}/8", v2_prem_ok);
    assert!(v2_out_match_ok >= 5, "Stage B V2 unseen premise -> 8-way unseen outcome should succeed: {}/8", v2_out_match_ok);
}

// ============================================================================
// STAGE C: `15×` Full History Online Streaming -> Exact Same 45 Unseen `《史记》` Dirty Paragraphs!
//   Apples-to-apples direct comparison against Experiment #10 (`110` quotes, `26.7%` OOV):
//   - Strict 10-char sliding window + ±2-line neighborhood anti-leakage purge!
//   - Pure open-vocab streaming on `shiji_segmented.txt` + `zizhitongjian_segmented.txt`
//     + `ershiwushi_segmented.txt` (ZERO offline multi-epoch memorization on Stage 1b!).
//   - Evaluates LP-1A (710), LP-1B (517 zero-overlap), LP-1C (710 temporal arrow),
//     LP-2 (620 detour bombardment: old y-only gate vs NEW Dual-Track x+y gate!), and LP-3!
// ============================================================================
#[derive(Clone, Debug)]
struct ShijiEvalParagraph {
    source_group: String,
    clauses: Vec<Vec<String>>,
    raw_stripped: String,
}

fn parse_segmented_clauses(raw_line: &str) -> Vec<Vec<String>> {
    let mut clauses = Vec::new();
    for seg in raw_line.split(|c| matches!(c, '。' | '！' | '？' | '；' | '，')) {
        let toks: Vec<String> = seg
            .split_whitespace()
            .filter(|t| {
                !matches!(
                    *t,
                    "“" | "”" | "：" | "、" | "（" | "）" | "‘" | "’" | "《" | "》" | "—" | "-" | "," | "."
                )
            })
            .map(|s| s.to_string())
            .collect();
        if toks.len() >= 3 && toks.len() <= 20 {
            clauses.push(toks);
        }
    }
    clauses
}

fn strip_for_leak_check(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '，' | '。' | '！' | '？' | '；' | '：' | '、' | '“' | '”' | '（' | '）' | '《' | '》' | '‘' | '’' | '—' | '-' | ',' | '.'))
        .collect()
}

/// Loads the EXACT same 45 strictly unseen `dev+test` `《史记》` long paragraphs as Experiment #10!
fn load_exact_45_unseen_shiji_eval_paragraphs() -> Vec<ShijiEvalParagraph> {
    let raw = fs::read_to_string(workspace_data_path("shiji/units/shiji_units_merged_173.jsonl"))
        .expect("read shiji_units_merged_173.jsonl");

    let mut sg_best_quote: FxHashMap<String, String> = FxHashMap::default();
    let mut sg_split: FxHashMap<String, String> = FxHashMap::default();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).expect("valid jsonl");
        let sg = v["source_group"].as_str().unwrap_or("").to_string();
        let sp = v["split"].as_str().unwrap_or("").to_string();
        if sg.is_empty() {
            continue;
        }
        sg_split.entry(sg.clone()).or_insert(sp);
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let q = f["evidence"]["quote"].as_str().unwrap_or("").trim();
            if q.is_empty() {
                continue;
            }
            let entry = sg_best_quote.entry(sg.clone()).or_default();
            if q.len() > entry.len() {
                *entry = q.to_string();
            }
        }
    }
    let mut sgs: Vec<String> = sg_best_quote.keys().cloned().collect();
    sgs.sort();

    let mut eval_paras = Vec::new();
    for sg in sgs {
        if sg_split[&sg] == "train" {
            continue;
        }
        let q = &sg_best_quote[&sg];
        let clauses = parse_segmented_clauses(q);
        if clauses.len() < 3 {
            continue;
        }
        eval_paras.push(ShijiEvalParagraph {
            source_group: sg,
            clauses,
            raw_stripped: strip_for_leak_check(q),
        });
    }
    eval_paras
}

fn build_anti_leak_10char_set(eval_paras: &[ShijiEvalParagraph]) -> FxHashSet<String> {
    let mut set = FxHashSet::default();
    for ep in eval_paras {
        let chars: Vec<char> = ep.raw_stripped.chars().collect();
        if chars.len() >= 10 {
            for i in 0..=chars.len() - 10 {
                let w: String = chars[i..i + 10].iter().collect();
                set.insert(w);
            }
        }
    }
    set
}

fn line_has_leak(stripped: &str, leak_set: &FxHashSet<String>) -> bool {
    let chars: Vec<char> = stripped.chars().collect();
    if chars.len() < 10 {
        return false;
    }
    for i in 0..=chars.len() - 10 {
        let w: String = chars[i..i + 10].iter().collect();
        if leak_set.contains(&w) {
            return true;
        }
    }
    false
}

fn lexical_overlap_score_stage_c(hist_clauses: &[Vec<String>], cand: &[String]) -> f64 {
    let mut h_set: FxHashSet<&str> = FxHashSet::default();
    for c in hist_clauses {
        for w in c {
            h_set.insert(w.as_str());
        }
    }
    if cand.is_empty() || h_set.is_empty() {
        return 0.0;
    }
    let mut hits = 0.0;
    for w in cand {
        if h_set.contains(w.as_str()) {
            hits += if w.chars().count() >= 2 { 2.0 } else { 0.5 };
        }
    }
    hits / (cand.len() as f64)
}

fn intra_only_score_stage_c(hist_y: &[Vec<Vec64>], cand_y: &[Vec64]) -> f64 {
    let mut sh = [0.0; D];
    for c in hist_y {
        for v in c {
            for i in 0..D {
                sh[i] += v[i];
            }
        }
    }
    let mut sc = [0.0; D];
    for v in cand_y {
        for i in 0..D {
            sc[i] += v[i];
        }
    }
    cos64(&sh, &sc)
}

fn share_content_word_stage_c(a: &[String], b: &[String]) -> bool {
    let sa: FxHashSet<&str> = a
        .iter()
        .filter(|w| w.chars().count() >= 2)
        .map(|s| s.as_str())
        .collect();
    b.iter()
        .any(|w| w.chars().count() >= 2 && sa.contains(w.as_str()))
}

/// Pure `y`-only continuation score (exact apples-to-apples counterpart of Experiment #10!)
fn score_y_only(
    tracker: &DualTrackNarrativeTracker,
    hippo: &Hippocampus,
    hist_raw: &[Vec<String>],
    hist_y: &[Vec<Vec64>],
    cand_y: &[Vec64],
    use_y_gate: bool,
    gate_tau: f64,
) -> f64 {
    let state = if !use_y_gate {
        tracker.roll_dual_track(hippo, hist_raw, hist_y, false, 0.0).0
    } else {
        // Pure y-only gate (for direct LP-2 ablation vs Dual-Track x+y gate!)
        let mut st = hermitcrab_rs::v2::math64::vec64_to_mat8(&tracker.init_state);
        for (idx, cy) in hist_y.iter().enumerate() {
            let cc = tracker.compressor.compress_clause(cy);
            let g = if idx >= 1 {
                let sv = mat8_to_vec64(&st);
                let (_, q_pred, _) = matvec64_unit(&tracker.w_fwd, &sv);
                let (u_cur, _) = smooth_unit64(&cc.e_vec);
                let res = (dot64(&q_pred, &u_cur) - gate_tau).max(0.0);
                let r2 = res * res;
                r2 / (r2 + 0.05)
            } else {
                1.0
            };
            let op = hermitcrab_rs::v2::math64::mat8_lie_op(&cc.e_vec, g);
            let prod = hermitcrab_rs::v2::math64::mat8_mul(&st, &op);
            let pre_v = mat8_to_vec64(&prod);
            let (cap_v, _) = hermitcrab_rs::v2::math64::soft_cap64(&pre_v, 3.0);
            st = hermitcrab_rs::v2::math64::vec64_to_mat8(&cap_v);
        }
        st
    };
    let sv = mat8_to_vec64(&state);
    let (_, q_pred, _) = matvec64_unit(&tracker.w_fwd, &sv);
    let cc_next = tracker.compressor.compress_clause(cand_y);
    let (u_next, _) = smooth_unit64(&cc_next.e_vec);
    dot64(&q_pred, &u_next)
}

#[test]
fn stage_c_15x_full_history_streaming_to_45_unseen_shiji_paragraphs() {
    println!("\n===========================================================================");
    println!("  [Stage C 15×真史书流式扩量实战] 《史记+资治通鉴+二十五史》 -> 原45篇严格未见《史记》");
    println!("  对照基准: 第10组实验 (仅110篇史记quote, 未见OOV=26.7%)");
    println!("===========================================================================");
    let t_total = Instant::now();

    let eval_paras = load_exact_45_unseen_shiji_eval_paragraphs();
    let eval_clause_cnt: usize = eval_paras.iter().map(|p| p.clauses.len()).sum();
    let leak_set = build_anti_leak_10char_set(&eval_paras);

    // Stream clean non-leaked lines from all 3 full historical corpora (ZERO overlap with 45 eval!)
    let corpus_files = [
        ("史记全本", "shiji/segmented/shiji_segmented.txt"),
        ("资治通鉴", "history_washed/zizhitongjian_segmented.txt"),
        ("二十五史", "history_washed/ershiwushi_segmented.txt"),
    ];

    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(6301);
    let mut all_conv_clauses: Vec<Vec<usize>> = Vec::new();
    let mut stream_paragraphs: Vec<Vec<Vec<String>>> = Vec::new();
    let mut total_lines = 0usize;
    let mut dropped_leak_lines = 0usize;
    let mut dropped_neighbor_lines = 0usize;
    let mut unique_clauses = 0usize;
    let mut dedup_skipped = 0usize;

    let mut global_line_id = 0usize;
    for &(book_name, rel_path) in &corpus_files {
        let raw = fs::read_to_string(workspace_data_path(rel_path))
            .unwrap_or_else(|e| panic!("read {}: {}", rel_path, e));
        let lines: Vec<&str> = raw.lines().collect();
        let mut is_leaked = vec![false; lines.len()];
        let mut book_direct_leaks = 0usize;
        for (i, &ln) in lines.iter().enumerate() {
            let st = strip_for_leak_check(ln);
            if line_has_leak(&st, &leak_set) {
                is_leaked[i] = true;
                book_direct_leaks += 1;
            }
        }
        // Purge ±2 neighboring lines around EVERY leaked hit to guarantee 0% paragraph-level leakage!
        let mut purged = is_leaked.clone();
        for (i, &lk) in is_leaked.iter().enumerate() {
            if lk {
                let lo = i.saturating_sub(2);
                let hi = (i + 2).min(lines.len().saturating_sub(1));
                for k in lo..=hi {
                    if !purged[k] {
                        purged[k] = true;
                        dropped_neighbor_lines += 1;
                    }
                }
            }
        }
        dropped_leak_lines += book_direct_leaks;
        total_lines += lines.len();

        // Group up to 4 consecutive clean lines into natural multi-clause narrative paragraphs
        // (immediately resetting group boundary whenever a purged/empty line is encountered,
        // AND checking the joined paragraph against `leak_set` to prevent any cross-line boundary match!).
        let mut cur_para: Vec<Vec<String>> = Vec::new();
        let mut cur_line_cnt = 0usize;
        let flush_para = |cp: &mut Vec<Vec<String>>, out_p: &mut Vec<Vec<Vec<String>>>| {
            if cp.len() >= 3 {
                let joined: String = cp.iter().flat_map(|c| c.iter()).cloned().collect();
                let st = strip_for_leak_check(&joined);
                if !line_has_leak(&st, &leak_set) {
                    out_p.push(std::mem::take(cp));
                } else {
                    cp.clear();
                }
            } else {
                cp.clear();
            }
        };
        for (i, &ln) in lines.iter().enumerate() {
            if purged[i] || ln.trim().is_empty() {
                flush_para(&mut cur_para, &mut stream_paragraphs);
                cur_line_cnt = 0;
                continue;
            }
            let clauses = parse_segmented_clauses(ln);
            if clauses.is_empty() {
                continue;
            }
            for c in clauses {
                cur_para.push(c);
            }
            cur_line_cnt += 1;
            if cur_line_cnt >= 4 || cur_para.len() >= 14 {
                flush_para(&mut cur_para, &mut stream_paragraphs);
                cur_line_cnt = 0;
            }
        }
        flush_para(&mut cur_para, &mut stream_paragraphs);
        println!(
            "    [防泄漏流式清洗] {}: 总{}行 | 命中10字窗口剔除={}行 (含±2邻行保护)",
            book_name,
            lines.len(),
            book_direct_leaks
        );
    }

    // Hard verification: ZERO 10-char overlap between ANY retained streaming paragraph and ANY of the 45 eval paragraphs!
    for sp in &stream_paragraphs {
        let joined: String = sp.iter().flat_map(|c| c.iter()).cloned().collect();
        let st = strip_for_leak_check(&joined);
        assert!(!line_has_leak(&st, &leak_set), "Anti-leakage invariant violated!");
        for c in sp {
            let out = hippo.ingest_words(global_line_id, c);
            global_line_id += 1;
            if out.is_new_for_reasoning {
                all_conv_clauses.push(conv.encode_strings_mut(c));
                unique_clauses += 1;
            } else {
                dedup_skipped += 1;
            }
        }
    }

    let total_stream_trans: usize = stream_paragraphs
        .iter()
        .map(|p| p.len().saturating_sub(1))
        .sum();
    println!(
        "  [清洗&去重汇总] 三书总{}行 -> 剔除泄漏{}行+邻行{}行 | 海马体唯一分句={} (去重省算={}) | 有效长段={}段({}条真实续接) | 待测未见《史记》={}段({}分句, source_groups={})",
        total_lines,
        dropped_leak_lines,
        dropped_neighbor_lines,
        unique_clauses,
        dedup_skipped,
        stream_paragraphs.len(),
        total_stream_trans,
        eval_paras.len(),
        eval_clause_cnt,
        eval_paras.iter().map(|e| e.source_group.as_str()).collect::<FxHashSet<_>>().len()
    );

    // ------------------------------------------------------------------------
    // Stage 1a: True Online Streaming `WholeSentenceConverter` (2 passes over ~78K clauses -> 0-bit freeze!)
    // ------------------------------------------------------------------------
    let t_s1a = Instant::now();
    conv.train_corpus(&all_conv_clauses, 2, 0.015, 0.16, 4, 0.0, 0.85);
    conv.freeze();
    let s1a_s = t_s1a.elapsed().as_secs_f64();

    // Measure exact OOV drop on the exact 45 unseen `《史记》` paragraphs!
    let mut eval_tot_w = 0usize;
    let mut eval_oov_w = 0usize;
    let mut oov_sample: Vec<String> = Vec::new();
    for ep in &eval_paras {
        for c in &ep.clauses {
            for w in c {
                eval_tot_w += 1;
                if conv.token_id(w).is_none() {
                    eval_oov_w += 1;
                    if oov_sample.len() < 12 && !oov_sample.contains(w) {
                        oov_sample.push(w.clone());
                    }
                }
            }
        }
    }
    let oov_pct = 100.0 * (eval_oov_w as f64) / (eval_tot_w.max(1) as f64);
    println!(
        "  [Stage 1a 流式整句转换完成] 耗时 {:.2}s | 开放词表={} 词 | 0-bit冻结={} | 未见45篇《史记》生词率={}/{} ({:.1}% vs 旧26.7%!, 样本={:?})",
        s1a_s,
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        eval_oov_w,
        eval_tot_w,
        oov_pct,
        oov_sample
    );

    // ------------------------------------------------------------------------
    // Stage 1b: TRUE FULL 1-PASS ONLINE STREAMING on `DualTrackNarrativeTracker`!
    //   ZERO multi-epoch memorization: visit ALL ~73,000 unique real transitions across all
    //   3 full historical corpora ONCE (~16s pure CPU — ~44× more unique real transitions than Exp #10's 1,640!).
    // ------------------------------------------------------------------------
    let t_s1b = Instant::now();
    let mut tracker = DualTrackNarrativeTracker::new(40404);
    let mut rng_st = Rng64::new(6309);

    let stream_paras_y: Vec<Vec<Vec<Vec64>>> = stream_paragraphs
        .iter()
        .map(|p| p.iter().map(|c| conv.convert_clause_strings(c)).collect())
        .collect();

    let mut all_trans: Vec<(usize, usize)> = Vec::new();
    for (pi, p) in stream_paras_y.iter().enumerate() {
        for ci in 0..p.len().saturating_sub(1) {
            all_trans.push((pi, ci));
        }
    }
    for i in (1..all_trans.len()).rev() {
        let j = rng_st.usize_below(i + 1);
        all_trans.swap(i, j);
    }
    let max_steps = all_trans.len();
    let num_sp = stream_paras_y.len();
    for (step, &(pi, ci)) in all_trans.iter().enumerate() {
        let p = &stream_paras_y[pi];
        let start = ci.saturating_sub(2);
        let hist = &p[start..=ci];
        let pos_next = &p[ci + 1];
        let skip_next = if ci + 2 < p.len() { Some(p[ci + 2].as_slice()) } else { None };
        let mut negs: Vec<&[Vec64]> = Vec::with_capacity(6);
        for _ in 0..6 {
            let mut opi = rng_st.usize_below(num_sp);
            if opi == pi && num_sp > 1 {
                opi = (opi + 1) % num_sp;
            }
            let op = &stream_paras_y[opi];
            let oci = rng_st.usize_below(op.len());
            negs.push(op[oci].as_slice());
        }
        let cur_lr = 0.018 / (1.0 + (step as f64) / 28_000.0);
        if step < 6_000 {
            let mask = vec![true; hist.len()];
            let (_, g) = tracker.window_loss_and_grad_gated(hist, &mask, pos_next, skip_next, &negs, false);
            tracker.apply_grad_gated(&g, cur_lr, 6e-4, false);
        } else if step % 2 == 0 && hist.len() >= 2 {
            let mut bomb_seq = Vec::with_capacity(hist.len() + 2);
            let mut bomb_mask = Vec::with_capacity(hist.len() + 2);
            for idx in 0..hist.len() - 1 {
                bomb_seq.push(hist[idx].clone());
                bomb_mask.push(true);
            }
            for _ in 0..2 {
                let mut opi = rng_st.usize_below(num_sp);
                if opi == pi && num_sp > 1 {
                    opi = (opi + 1) % num_sp;
                }
                let op = &stream_paras_y[opi];
                let oci = rng_st.usize_below(op.len());
                bomb_seq.push(op[oci].clone());
                bomb_mask.push(false);
            }
            bomb_seq.push(hist.last().unwrap().clone());
            bomb_mask.push(true);
            let (_, g) = tracker.window_loss_and_grad_gated(&bomb_seq, &bomb_mask, pos_next, skip_next, &negs, true);
            tracker.apply_grad_gated(&g, cur_lr, 6e-4, true);
        } else {
            let mask = vec![true; hist.len()];
            let (_, g) = tracker.window_loss_and_grad_gated(hist, &mask, pos_next, skip_next, &negs, true);
            tracker.apply_grad_gated(&g, cur_lr, 6e-4, true);
        }
    }
    let s1b_s = t_s1b.elapsed().as_secs_f64();
    assert!(conv.verify_frozen_0bit(), "Stage 1a must remain 0-bit frozen during Stage 1b!");

    // Check random-event-pair isotropy on streaming pool
    let mut rng_diag = Rng64::new(12345);
    let mut rand_cos_sum = 0.0;
    let mut rand_cos_cnt = 0usize;
    for _ in 0..400 {
        let p1 = rng_diag.usize_below(num_sp);
        let p2 = (p1 + 1 + rng_diag.usize_below(num_sp - 1)) % num_sp;
        let c1 = rng_diag.usize_below(stream_paras_y[p1].len());
        let c2 = rng_diag.usize_below(stream_paras_y[p2].len());
        let e1 = tracker.compressor.compress_clause(&stream_paras_y[p1][c1]).e_vec;
        let e2 = tracker.compressor.compress_clause(&stream_paras_y[p2][c2]).e_vec;
        rand_cos_sum += cos64(&e1, &e2);
        rand_cos_cnt += 1;
    }
    println!(
        "  [Stage 1b 真·单遍流式训练完成] 耗时 {:.2}s | 流式唯一续接={}步 (vs 旧110篇仅1640条×14轮) | 随机事件对余弦={:+.3}",
        s1b_s,
        max_steps,
        rand_cos_sum / (rand_cos_cnt.max(1) as f64)
    );

    // Pre-convert the exact 45 unseen `《史记》` eval paragraphs
    let eval_paras_y: Vec<Vec<Vec<Vec64>>> = eval_paras
        .iter()
        .map(|p| p.clauses.iter().map(|c| conv.convert_clause_strings(c)).collect())
        .collect();

    // ========================================================================
    // LP-1A, LP-1B, LP-1C: Identical RNG seed `77777` & exact 45 unseen paragraphs as Exp #10!
    // ========================================================================
    let mut rng_eval = Rng64::new(77777);
    let num_ep = eval_paras.len();

    let mut total_trans = 0usize;
    let mut lex_4way_ok = 0usize;
    let mut hippo_idf_4way_ok = 0usize;
    let mut intra_4way_ok = 0usize;
    let mut v2_1step_4way_ok = 0usize;
    let mut v2_chain_4way_ok = 0usize;
    let mut dual_old_4way_ok = 0usize;
    let mut dual_v2_4way_ok = 0usize;

    let mut zero_ov_total = 0usize;
    let mut lex_zero_ok = 0usize;
    let mut intra_zero_ok = 0usize;
    let mut v2_chain_zero_ok = 0usize;
    let mut dual_v2_zero_ok = 0usize;

    let mut order_total = 0usize;
    let mut v2_order_ok = 0usize;
    let mut v2_order_margin_sum = 0.0f64;

    let mut hit_samples: Vec<(f64, String, String)> = Vec::new();
    let mut miss_samples: Vec<(f64, String, String, String)> = Vec::new();

    for (pi, ep) in eval_paras.iter().enumerate() {
        let py = &eval_paras_y[pi];
        for ci in 0..ep.clauses.len().saturating_sub(1) {
            total_trans += 1;
            let start = ci.saturating_sub(2);
            let hist_words = &ep.clauses[start..=ci];
            let hist_y = &py[start..=ci];
            let true_words = &ep.clauses[ci + 1];
            let true_y = &py[ci + 1];

            let mut dist_idx: Vec<(usize, usize)> = Vec::with_capacity(3);
            while dist_idx.len() < 3 {
                let opi = rng_eval.usize_below(num_ep);
                if opi == pi {
                    continue;
                }
                let oci = rng_eval.usize_below(eval_paras[opi].clauses.len());
                dist_idx.push((opi, oci));
            }

            let lex_true = lexical_overlap_score_stage_c(hist_words, true_words);
            let lex_win = dist_idx
                .iter()
                .all(|&(opi, oci)| lex_true > lexical_overlap_score_stage_c(hist_words, &eval_paras[opi].clauses[oci]));
            if lex_win { lex_4way_ok += 1; }

            let hidf_true = hippo.entity_continuity_score(hist_words, true_words);
            let hidf_win = dist_idx
                .iter()
                .all(|&(opi, oci)| hidf_true > hippo.entity_continuity_score(hist_words, &eval_paras[opi].clauses[oci]));
            if hidf_win { hippo_idf_4way_ok += 1; }

            let intra_true = intra_only_score_stage_c(hist_y, true_y);
            let intra_win = dist_idx
                .iter()
                .all(|&(opi, oci)| intra_true > intra_only_score_stage_c(hist_y, &eval_paras_y[opi][oci]));
            if intra_win { intra_4way_ok += 1; }

            let s1_true = tracker.score_1step_arrow(&py[ci], true_y);
            let s1_win = dist_idx
                .iter()
                .all(|&(opi, oci)| s1_true > tracker.score_1step_arrow(&py[ci], &eval_paras_y[opi][oci]));
            if s1_win { v2_1step_4way_ok += 1; }

            let sc_true = score_y_only(&tracker, &hippo, hist_words, hist_y, true_y, false, 0.0);
            let mut best_dist_score = -2.0;
            let mut best_dist_text = String::new();
            for &(opi, oci) in &dist_idx {
                let sd = score_y_only(&tracker, &hippo, hist_words, hist_y, &eval_paras_y[opi][oci], false, 0.0);
                if sd > best_dist_score {
                    best_dist_score = sd;
                    best_dist_text = eval_paras[opi].clauses[oci].join("");
                }
            }
            let sc_win = sc_true > best_dist_score;
            if sc_win { v2_chain_4way_ok += 1; }

            // Exp #10 exact formula (`lex + 0.45*chain + 0.35*intra`) for 1-to-1 apples-to-apples comparison
            let dt_old_true = lex_true + 0.45 * sc_true + 0.35 * intra_true;
            let dt_old_win = dist_idx.iter().all(|&(opi, oci)| {
                let sd = lexical_overlap_score_stage_c(hist_words, &eval_paras[opi].clauses[oci])
                    + 0.45 * score_y_only(&tracker, &hippo, hist_words, hist_y, &eval_paras_y[opi][oci], false, 0.0)
                    + 0.35 * intra_only_score_stage_c(hist_y, &eval_paras_y[opi][oci]);
                dt_old_true > sd
            });
            if dt_old_win { dual_old_4way_ok += 1; }

            // V2 library native `score_continuation_dual` (Hippocampus IDF x + V2 8x8 y!)
            let dt_v2_true = tracker.score_continuation_dual(&hippo, hist_words, hist_y, true_words, true_y, false, 0.0);
            let dt_v2_win = dist_idx.iter().all(|&(opi, oci)| {
                dt_v2_true > tracker.score_continuation_dual(
                    &hippo,
                    hist_words,
                    hist_y,
                    &eval_paras[opi].clauses[oci],
                    &eval_paras_y[opi][oci],
                    false,
                    0.0,
                )
            });
            if dt_v2_win { dual_v2_4way_ok += 1; }

            let hist_flat: Vec<String> = hist_words.iter().flat_map(|c| c.iter().cloned()).collect();
            if !share_content_word_stage_c(&hist_flat, true_words) {
                zero_ov_total += 1;
                if lex_win { lex_zero_ok += 1; }
                if intra_win { intra_zero_ok += 1; }
                if sc_win {
                    v2_chain_zero_ok += 1;
                    hit_samples.push((sc_true - best_dist_score, ep.clauses[ci].join(""), true_words.join("")));
                } else {
                    miss_samples.push((
                        sc_true - best_dist_score,
                        ep.clauses[ci].join(""),
                        true_words.join(""),
                        best_dist_text,
                    ));
                }
                if dt_v2_win { dual_v2_zero_ok += 1; }
            }

            order_total += 1;
            let fwd = tracker.score_1step_arrow(&py[ci], &py[ci + 1]);
            let rev = tracker.score_1step_arrow(&py[ci + 1], &py[ci]);
            v2_order_margin_sum += fwd - rev;
            if fwd > rev { v2_order_ok += 1; }
        }
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  --- [Stage C LP-1A 严格未见45篇《史记》4选1续句 ({}处, 对比第10组110篇基准)] ---", total_trans);
    println!("    纯词面重叠 BoW (基准42.4%)           : {}/{} ({:.1}%)", lex_4way_ok, total_trans, pct(lex_4way_ok, total_trans));
    println!("    海马体三书IDF实体连贯 x-only          : {}/{} ({:.1}%)", hippo_idf_4way_ok, total_trans, pct(hippo_idf_4way_ok, total_trans));
    println!("    仅Stage 1a句内x->y (基准32.0%)       : {}/{} ({:.1}%)", intra_4way_ok, total_trans, pct(intra_4way_ok, total_trans));
    println!("    V2 跨句单步 W_step (基准37.6%)       : {}/{} ({:.1}%)", v2_1step_4way_ok, total_trans, pct(v2_1step_4way_ok, total_trans));
    println!("    V2 跨句8x8多步链 y (基准37.6%)       : {}/{} ({:.1}%)", v2_chain_4way_ok, total_trans, pct(v2_chain_4way_ok, total_trans));
    println!("    双轨联合·原公式 (基准51.8%)          : {}/{} ({:.1}%)", dual_old_4way_ok, total_trans, pct(dual_old_4way_ok, total_trans));
    println!("    双轨联合·V2库原生IDF x+y             : {}/{} ({:.1}%)", dual_v2_4way_ok, total_trans, pct(dual_v2_4way_ok, total_trans));

    println!("\n  --- [Stage C LP-1B 零共享实词硬骨头子集 ({}处, 随机=25.0%)] ---", zero_ov_total);
    println!("    纯词面重叠 BoW (基准22.1%)           : {}/{} ({:.1}%)", lex_zero_ok, zero_ov_total, pct(lex_zero_ok, zero_ov_total));
    println!("    仅Stage 1a句内 (基准30.6%)           : {}/{} ({:.1}%)", intra_zero_ok, zero_ov_total, pct(intra_zero_ok, zero_ov_total));
    println!("    V2 跨句8x8多步链 y (基准36.2%)       : {}/{} ({:.1}%)", v2_chain_zero_ok, zero_ov_total, pct(v2_chain_zero_ok, zero_ov_total));
    println!("    双轨联合·V2库原生IDF x+y             : {}/{} ({:.1}%)", dual_v2_zero_ok, zero_ov_total, pct(dual_v2_zero_ok, zero_ov_total));

    println!("\n  --- [Stage C LP-1C 同段时序方向盲测 ({}对, 基准58.0% / 随机50.0%)] ---", order_total);
    println!(
        "    V2 非对称8x8方向辨别准确率           : {}/{} ({:.1}%) | 平均正向余量={:+.4}",
        v2_order_ok,
        order_total,
        pct(v2_order_ok, order_total),
        v2_order_margin_sum / (order_total.max(1) as f64)
    );

    // ========================================================================
    // LP-2: Detour Bombardment — Direct Head-to-Head:
    //   Old pure `y`-only gate (Exp #10 AUROC=54.7%) vs NEW Dual-Track `x+y` gate!
    // ========================================================================
    let mut detour_cases = 0usize;
    let mut y_clean_ok = 0usize;
    let mut y_bomb_ungated_ok = 0usize;
    let mut y_bomb_gated_ok = 0usize;
    let mut dual_clean_ok = 0usize;
    let mut dual_bomb_ungated_ok = 0usize;
    let mut dual_bomb_gated_ok = 0usize;
    let mut dual_auroc_sum = 0.0f64;
    let mut dual_auroc_tot = 0usize;
    let mut yonly_auroc_sum = 0.0f64;
    let mut yonly_auroc_tot = 0usize;
    let mut sum_true_dg = 0.0f64;
    let mut sum_noise_dg = 0.0f64;
    let mut noise_dg_cnt = 0usize;

    // Note: inside `roll_dual_track`, `combined = (0.55 * y_res + 0.85 * x_cont - gate_tau).max(0.0)`.
    // Setting `gate_tau = 0.04` corresponds to `y_res > 0.073` when `x_cont == 0` (killing random detours
    // whose expected dot product is ~0.04 while keeping real zero-overlap continuations open!).
    let gate_tau = 0.04;
    let y_gate_tau = 0.12;
    for (pi, ep) in eval_paras.iter().enumerate() {
        let py = &eval_paras_y[pi];
        if ep.clauses.len() < 4 {
            continue;
        }
        for ci in 2..ep.clauses.len() - 1 {
            detour_cases += 1;
            let clean_raw = vec![ep.clauses[ci - 2].clone(), ep.clauses[ci - 1].clone(), ep.clauses[ci].clone()];
            let clean_y = vec![py[ci - 2].clone(), py[ci - 1].clone(), py[ci].clone()];
            let true_raw = &ep.clauses[ci + 1];
            let true_y = &py[ci + 1];

            let pick_other = |r: &mut Rng64| -> (usize, usize) {
                loop {
                    let opi = r.usize_below(num_ep);
                    if opi != pi {
                        let oci = r.usize_below(eval_paras[opi].clauses.len());
                        return (opi, oci);
                    }
                }
            };
            let (n1p, n1c) = pick_other(&mut rng_eval);
            let (n2p, n2c) = pick_other(&mut rng_eval);
            let bomb_raw = vec![
                ep.clauses[ci - 2].clone(),
                ep.clauses[ci - 1].clone(),
                eval_paras[n1p].clauses[n1c].clone(),
                eval_paras[n2p].clauses[n2c].clone(),
                ep.clauses[ci].clone(),
            ];
            let bomb_y = vec![
                py[ci - 2].clone(),
                py[ci - 1].clone(),
                eval_paras_y[n1p][n1c].clone(),
                eval_paras_y[n2p][n2c].clone(),
                py[ci].clone(),
            ];
            let dists = vec![
                pick_other(&mut rng_eval),
                pick_other(&mut rng_eval),
                pick_other(&mut rng_eval),
            ];

            // NEW Dual-Track (x + y) Detour Gate inspection (proper tie-aware AUROC: > = 1.0, == = 0.5)!
            let (_, dgates) = tracker.roll_dual_track(&hippo, &bomb_raw, &bomb_y, true, gate_tau);
            sum_true_dg += 0.5 * (dgates[1] + dgates[4]);
            sum_noise_dg += dgates[2] + dgates[3];
            noise_dg_cnt += 2;
            for &gn in &[dgates[2], dgates[3]] {
                for &gt in &[dgates[1], dgates[4]] {
                    dual_auroc_tot += 1;
                    if gt > gn {
                        dual_auroc_sum += 1.0;
                    } else if (gt - gn).abs() <= 1e-12 {
                        dual_auroc_sum += 0.5;
                    }
                }
            }
            // Also compute pure y-only gate AUROC (same exact sequence) for head-to-head!
            let mut yg = [0.0; 5];
            {
                let mut st = hermitcrab_rs::v2::math64::vec64_to_mat8(&tracker.init_state);
                for (idx, cy) in bomb_y.iter().enumerate() {
                    let cc = tracker.compressor.compress_clause(cy);
                    let g = if idx >= 1 {
                        let sv = mat8_to_vec64(&st);
                        let (_, q_pred, _) = matvec64_unit(&tracker.w_fwd, &sv);
                        let (u_cur, _) = smooth_unit64(&cc.e_vec);
                        let res = (dot64(&q_pred, &u_cur) - y_gate_tau).max(0.0);
                        let r2 = res * res;
                        r2 / (r2 + 0.05)
                    } else {
                        1.0
                    };
                    yg[idx] = g;
                    let op = hermitcrab_rs::v2::math64::mat8_lie_op(&cc.e_vec, g);
                    let prod = hermitcrab_rs::v2::math64::mat8_mul(&st, &op);
                    let pre_v = mat8_to_vec64(&prod);
                    let (cap_v, _) = hermitcrab_rs::v2::math64::soft_cap64(&pre_v, 3.0);
                    st = hermitcrab_rs::v2::math64::vec64_to_mat8(&cap_v);
                }
            }
            for &gn in &[yg[2], yg[3]] {
                for &gt in &[yg[1], yg[4]] {
                    yonly_auroc_tot += 1;
                    if gt > gn {
                        yonly_auroc_sum += 1.0;
                    } else if (gt - gn).abs() <= 1e-12 {
                        yonly_auroc_sum += 0.5;
                    }
                }
            }

            // Pure y-only clean / bombed / y-gated
            let sy_c = score_y_only(&tracker, &hippo, &clean_raw, &clean_y, true_y, false, y_gate_tau);
            if dists.iter().all(|&(opi, oci)| sy_c > score_y_only(&tracker, &hippo, &clean_raw, &clean_y, &eval_paras_y[opi][oci], false, y_gate_tau)) {
                y_clean_ok += 1;
            }
            let sy_ub = score_y_only(&tracker, &hippo, &bomb_raw, &bomb_y, true_y, false, y_gate_tau);
            if dists.iter().all(|&(opi, oci)| sy_ub > score_y_only(&tracker, &hippo, &bomb_raw, &bomb_y, &eval_paras_y[opi][oci], false, y_gate_tau)) {
                y_bomb_ungated_ok += 1;
            }
            let sy_gb = score_y_only(&tracker, &hippo, &bomb_raw, &bomb_y, true_y, true, y_gate_tau);
            if dists.iter().all(|&(opi, oci)| sy_gb > score_y_only(&tracker, &hippo, &bomb_raw, &bomb_y, &eval_paras_y[opi][oci], true, y_gate_tau)) {
                y_bomb_gated_ok += 1;
            }

            // Dual-Track (x + y) clean / bombed / Dual-Track gated
            let sd_c = tracker.score_continuation_dual(&hippo, &clean_raw, &clean_y, true_raw, true_y, false, gate_tau);
            if dists.iter().all(|&(opi, oci)| sd_c > tracker.score_continuation_dual(&hippo, &clean_raw, &clean_y, &eval_paras[opi].clauses[oci], &eval_paras_y[opi][oci], false, gate_tau)) {
                dual_clean_ok += 1;
            }
            let sd_ub = tracker.score_continuation_dual(&hippo, &bomb_raw, &bomb_y, true_raw, true_y, false, gate_tau);
            if dists.iter().all(|&(opi, oci)| sd_ub > tracker.score_continuation_dual(&hippo, &bomb_raw, &bomb_y, &eval_paras[opi].clauses[oci], &eval_paras_y[opi][oci], false, gate_tau)) {
                dual_bomb_ungated_ok += 1;
            }
            let sd_gb = tracker.score_continuation_dual(&hippo, &bomb_raw, &bomb_y, true_raw, true_y, true, gate_tau);
            if dists.iter().all(|&(opi, oci)| sd_gb > tracker.score_continuation_dual(&hippo, &bomb_raw, &bomb_y, &eval_paras[opi].clauses[oci], &eval_paras_y[opi][oci], true, gate_tau)) {
                dual_bomb_gated_ok += 1;
            }
        }
    }

    println!("\n  --- [Stage C LP-2 插播2条真实史记闲笔抗噪实测 ({}段, 严格平分tie AUROC)] ---", detour_cases);
    println!(
        "    NEW双轨门控(x+y)权重: 真叙事句均值={:.3} vs 插入闲笔均值={:.3} | 闲笔辨别AUROC: 双轨={:.1}% vs 纯y单轨={:.1}% (旧基准54.7%!)",
        sum_true_dg / (detour_cases.max(1) as f64),
        sum_noise_dg / (noise_dg_cnt.max(1) as f64),
        100.0 * dual_auroc_sum / (dual_auroc_tot.max(1) as f64),
        100.0 * yonly_auroc_sum / (yonly_auroc_tot.max(1) as f64)
    );
    println!(
        "    纯y 4选1: 干净={:.1}% | 硬吞2闲笔={:.1}% | 单轨y门控={:.1}%",
        pct(y_clean_ok, detour_cases),
        pct(y_bomb_ungated_ok, detour_cases),
        pct(y_bomb_gated_ok, detour_cases)
    );
    println!(
        "    双轨(x+y) 4选1: 干净={:.1}% | 硬吞2闲笔={:.1}% | 双轨Lie门控={:.1}%",
        pct(dual_clean_ok, detour_cases),
        pct(dual_bomb_ungated_ok, detour_cases),
        pct(dual_bomb_gated_ok, detour_cases)
    );

    // ========================================================================
    // LP-3: Real `《史记》` Acid Test (`即位` vs `去世/死/自刎` + Cross-Dynasty `封/任命`)
    // ========================================================================
    let e_t1 = tracker.compressor.compress_clause(&conv.convert_clause_strs(&["秦二世", "皇帝", "即位"])).e_vec;
    let e_t2 = tracker.compressor.compress_clause(&conv.convert_clause_strs(&["楚怀王", "的", "长子", "顷襄王", "即位"])).e_vec;
    let e_d1 = tracker.compressor.compress_clause(&conv.convert_clause_strs(&["秦始皇", "在", "沙丘", "去世"])).e_vec;
    let e_d2 = tracker.compressor.compress_clause(&conv.convert_clause_strs(&["最后", "失败", "自刎", "乌江"])).e_vec;
    let e_a1 = tracker.compressor.compress_clause(&conv.convert_clause_strs(&["刘邦", "封", "韩信", "为", "齐王"])).e_vec;
    let e_a2 = tracker.compressor.compress_clause(&conv.convert_clause_strs(&["秦始皇", "任命", "李斯", "为", "丞相"])).e_vec;

    let w_jiwei_qushi = match (conv.y_of_word("即位"), conv.y_of_word("去世")) {
        (Some(a), Some(b)) => cos64(&a, &b),
        _ => 0.0,
    };
    let w_jiwei_si = match (conv.y_of_word("即位"), conv.y_of_word("死")) {
        (Some(a), Some(b)) => cos64(&a, &b),
        _ => 0.0,
    };
    let w_feng_renming = match (conv.y_of_word("封"), conv.y_of_word("任命")) {
        (Some(a), Some(b)) => cos64(&a, &b),
        _ => 0.0,
    };
    let w_chengxiang_taiwei = match (conv.y_of_word("丞相"), conv.y_of_word("太尉")) {
        (Some(a), Some(b)) => cos64(&a, &b),
        _ => 0.0,
    };

    println!("\n  --- [Stage C LP-3 三史扩量后酸测: 反义劈裂 & 跨朝代角色涌现] ---");
    println!(
        "    Stage 1a(纯句内词级): cos(封, 任命)={:+.3} | cos(丞相, 太尉)={:+.3} | cos(即位, 去世)={:+.3} | cos(即位, 死)={:+.3}",
        w_feng_renming, w_chengxiang_taiwei, w_jiwei_qushi, w_jiwei_si
    );
    println!(
        "    Stage 1b(跨句事件): cos(`秦二世皇帝即位`, `顷襄王即位`)={:+.3} vs `秦始皇在沙丘去世`={:+.3} vs `自刎乌江`={:+.3}",
        cos64(&e_t1, &e_t2), cos64(&e_t1, &e_d1), cos64(&e_t1, &e_d2)
    );
    println!(
        "    Stage 1b(封赏共性): cos(`刘邦封韩信为齐王`, `秦始皇任命李斯为丞相`)={:+.3} vs `自刎乌江`={:+.3}",
        cos64(&e_a1, &e_a2), cos64(&e_a1, &e_d2)
    );

    hit_samples.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    miss_samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("\n  --- [Stage C 真实未见《史记》零实词重叠续接·命中样本 (前3条)] ---");
    for (m, prev, next) in hit_samples.iter().take(3) {
        println!("    [HIT  margin={:+.2}] `{}` ==> `{}`", m, prev, next);
    }
    println!("  --- [Stage C 真实未见《史记》零实词重叠续接·失误样本 (最惨3条，绝不藏拙!)] ---");
    for (m, prev, next, wrong) in miss_samples.iter().take(3) {
        println!("    [MISS margin={:+.2}] `{}` => 真:`{}` | 误选:`{}`", m, prev, next, wrong);
    }

    println!("\n  [Stage C 总耗时: {:.2}s 纯CPU]", t_total.elapsed().as_secs_f64());

    assert!(conv.verify_frozen_0bit());
    assert!(oov_pct < 7.0, "15x full history streaming must crush OOV from 26.7% below 7%: {:.1}%", oov_pct);
    assert!(pct(dual_v2_4way_ok, total_trans) > pct(lex_4way_ok, total_trans));
    assert!(pct(v2_order_ok, order_total) > 54.0, "15x streaming temporal arrow must beat 54% (random=50%): {:.1}%", pct(v2_order_ok, order_total));
}
