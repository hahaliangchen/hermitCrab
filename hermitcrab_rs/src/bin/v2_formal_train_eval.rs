//! HermitCrab V2 Formal Pure-CPU Online Streaming Trainer & Zero-Leak 5-Dimension Evaluator.
//!
//! Strictly obeys `AGENTS.md` Rules #0–#4:
//! - Writes ONLY to an isolated formal directory (`checkpoints/v2_formal/run_a_100k/` by default);
//!   NEVER overwrites legacy formal weights, legacy memories, or prior experimental results.
//! - Pure CPU, open dynamic vocabulary (zero `<UNK>`), 4-wave clean modern streaming curriculum
//!   (strictly excluding all held-out `《史记》` and unseen logic-domain strings!), automatic
//!   `SaturationShellPool` rollback + `0-bit` freeze + inherited-frame shell growth (`0.0000%` forgetting).
//! - Atomically saves bit-exact `HCV2` binary checkpoints after every wave, then cold-reloads the
//!   final checkpoint from disk to run the full 5-Dimension Zero-Leak Formal Evaluation Suite:
//!     1. Bit-exact `0-bit` physical zero-forgetting audit across every frozen organ;
//!     2. Unfamiliar `《史记》` 4-piece zero-shot benchmark (`RK-1B / RK-2 / RK-3 / RK-4`) comparing
//!        per-shell specialties, Top-1 `ΔProgress` early-stop, and Query-Directed Adaptive Sparse routing;
//!     3. Zero-concept-list 5-domain natural-language multi-hop logic QA (`30` causal + `10` distractors,
//!        `22` multi-hop QA items across Finance / IT / Medical / Legal / SupplyChain + `5` matrix counterexamples);
//!     4. Ephemeral `128×128` scratchpad + `beam=3` fast/slow real-language ancient->modern 16-slot transfer;
//!     5. Held-out `CMRC2018` / `C3` validation OOV coverage & structured JSON formal report (`eval_report.json`).

use hermitcrab_rs::hippocampus_v2::bootstrap_seg::is_boundary_punct;
use hermitcrab_rs::hippocampus_v2::function_gate::load_curriculum_tsv;
use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, mat8_cos, mat8_mul, mat8_sub_identity, smooth_unit64, Rng64, Vec64, D,
};
use hermitcrab_rs::v2::{
    compatible_volume, convert_clause_hybrid_v2, implies_violation, negate_proj,
    segment_preserving_spans, ClampedRelay4096, DecoupledBridgeQK64, DualSpeedAlgebraicSolver,
    HermitCrabV2, Hippocampus, Hippocampus512, HippocampusV2, HippocampusV2Config,
    MultiRoomProblem, ProjectorLogicRoom, QaResolutionKind, SaturationShellPool, ScratchEdge,
    SparsePolarityGate, UnsupervisedCausalExtractor, V2FormalCheckpoint, WholeSentenceConverter,
    HCV2_FORMAT_VERSION,
};
use jieba_rs::Jieba;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde_json::{json, Value};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn workspace_root() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p
}

fn data_path(rel: &str) -> PathBuf {
    workspace_root().join("data").join(rel)
}

/// Unified tokenizer: new V2 training & HCV2 v2 evaluation run 100% on Mini-BERT `HippocampusV2`
/// open-vocab segmentation (ZERO `jieba`!); `LegacyJieba` is kept ONLY for backward-compatible
/// `--eval-only` checks of legacy HCV2 v1 archives that lack `hippo_bert`.
enum Segmenter<'a> {
    Hippo512(&'a Hippocampus512),
    Hippo(&'a HippocampusV2),
    LegacyJieba(Jieba),
}

fn is_blank_or_punct_tok(s: &str) -> bool {
    let t = s.trim();
    t.is_empty() || t.chars().all(|c| c.is_whitespace() || is_boundary_punct(c))
}

impl<'a> Segmenter<'a> {
    fn cut_words(&self, text: &str) -> Vec<String> {
        match self {
            Segmenter::Hippo512(h5) => {
                let (toks, _) = h5.segment_text(text.trim());
                toks.into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !is_blank_or_punct_tok(s))
                    .collect()
            }
            Segmenter::Hippo(hb) => {
                let (toks, _) = hb.segment_text(text.trim());
                toks.into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !is_blank_or_punct_tok(s))
                    .collect()
            }
            Segmenter::LegacyJieba(jb) => jb
                .cut(text, false)
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !is_blank_or_punct_tok(s))
                .collect(),
        }
    }
}

/// Strictly bounded locked scope loader (`<= Hippocampus` Iron Law):
/// - Supports both `.jsonl` and `.jsonl.gz`;
/// - Strips ALL blank/whitespace tokens & boundary punctuation;
/// - Rejects any sentence with ANY OOV char outside `h5.has_char(ch)` or forbidden eval/forum noise;
/// - Preserves Stage-0.5 `FunctionWordGate` role tags (`0=Content, 1=Glue, 2=Switch`);
/// - Hard-asserts `0` blank tokens and `0` OOV chars before returning!
fn load_locked_scope_manifest(
    path: &Path,
    h5: &Hippocampus512,
    per_wave_cap: usize,
) -> Vec<(String, Vec<(Vec<String>, Vec<u8>)>)> {
    let mut wave_order: Vec<String> = Vec::new();
    let mut by_wave: std::collections::HashMap<String, Vec<(Vec<String>, Vec<u8>)>> =
        std::collections::HashMap::new();
    let lines_buf: Vec<String> = if path.extension().and_then(|s| s.to_str()) == Some("gz") {
        let out = std::process::Command::new("gzip")
            .args(["-dc", path.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("gzip -dc {} failed: {}", path.display(), e));
        assert!(
            out.status.success(),
            "gzip -dc {} failed with status {:?}",
            path.display(),
            out.status
        );
        String::from_utf8(out.stdout)
            .expect("scope manifest utf8")
            .lines()
            .map(|s| s.to_string())
            .collect()
    } else {
        let file = File::open(path)
            .unwrap_or_else(|e| panic!("open scope manifest {} failed: {}", path.display(), e));
        BufReader::new(file).lines().flatten().collect()
    };

    let mut dropped_oov = 0usize;
    let mut dropped_noise = 0usize;
    let mut stripped_blanks = 0usize;
    for ln in lines_buf {
        let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
        let wname = v["wave"].as_str().unwrap_or("Wave1").to_string();
        if per_wave_cap > 0
            && by_wave.get(&wname).map(|v| v.len()).unwrap_or(0) >= per_wave_cap
        {
            continue;
        }
        let raw_text = v["text"].as_str().unwrap_or("");
        if mentions_forbidden_eval(raw_text) || is_forum_noise(raw_text) {
            dropped_noise += 1;
            continue;
        }
        let Some(arr) = v["tokens"].as_array() else { continue };
        let roles_arr = v["roles"].as_array();
        let mut toks: Vec<String> = Vec::with_capacity(arr.len());
        let mut roles: Vec<u8> = Vec::with_capacity(arr.len());
        let mut has_oov = false;
        for (ti, x) in arr.iter().enumerate() {
            let Some(raw_t) = x.as_str() else { continue };
            let t = raw_t.trim();
            if is_blank_or_punct_tok(t) {
                if !raw_t.is_empty() && raw_t.chars().all(|c| c.is_whitespace()) {
                    stripped_blanks += 1;
                }
                continue;
            }
            if t.chars().any(|ch| !h5.has_char(ch)) {
                has_oov = true;
                break;
            }
            let r = roles_arr
                .and_then(|ra| ra.get(ti))
                .and_then(|rv| rv.as_u64())
                .unwrap_or(0) as u8;
            toks.push(t.to_string());
            roles.push(r);
        }
        if has_oov {
            dropped_oov += 1;
            continue;
        }
        if !(5..=28).contains(&toks.len()) {
            continue;
        }
        if !by_wave.contains_key(&wname) {
            wave_order.push(wname.clone());
        }
        by_wave.entry(wname).or_default().push((toks, roles));
    }

    // Hard pre-flight invariant: ZERO blank/whitespace tokens and ZERO OOV chars!
    let mut total_toks = 0usize;
    let mut glue_toks = 0usize;
    let mut switch_toks = 0usize;
    for sents in by_wave.values() {
        for (toks, roles) in sents {
            assert_eq!(toks.len(), roles.len());
            for (t, &r) in toks.iter().zip(roles.iter()) {
                assert!(!is_blank_or_punct_tok(t), "Blank/punct token leaked: {:?}", t);
                for ch in t.chars() {
                    assert!(h5.has_char(ch), "OOV char {:?} in token {:?}", ch, t);
                }
                total_toks += 1;
                if r == 1 {
                    glue_toks += 1;
                } else if r == 2 {
                    switch_toks += 1;
                }
            }
        }
    }
    println!(
        "  [Zero-OOV & Zero-Blank Pre-Flight Audit] PASS | total_toks={} (Glue={:.1}%, Switch={:.1}%) | stripped_blanks={} | dropped_oov_sents={} | dropped_noise_sents={}",
        total_toks,
        100.0 * (glue_toks as f64) / (total_toks.max(1) as f64),
        100.0 * (switch_toks as f64) / (total_toks.max(1) as f64),
        stripped_blanks,
        dropped_oov,
        dropped_noise
    );
    wave_order
        .into_iter()
        .map(|w| {
            let sents = by_wave.remove(&w).unwrap_or_default();
            (w, sents)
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
        // Held-out `《史记》` benchmark entities
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
        "周武王", "西伯昌", "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏",
        "熊心", "张耳", "张骞", "公孙弘", "老子", "汉文帝", "商均", "周公旦",
        // Held-out 5-domain unseen logic test signatures
        "伪造财报", "银行抽贷", "资金链断裂", "空指针异常", "机房断电",
        "丧失投标资格", "港口封航", "芯片短缺",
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

struct FactSent {
    raw: String,
    subj: String,
    obj: String,
    fam: &'static str,
}

fn load_shiji_leak_windows() -> FxHashSet<String> {
    let mut shiji_leak = FxHashSet::default();
    if let Ok(units_raw) = fs::read_to_string(data_path("shiji/units/shiji_units_merged_173.jsonl")) {
        for ln in units_raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let Some(facts) = v["facts"].as_array() else { continue };
            for f in facts {
                let quote = f["evidence"]["quote"].as_str().unwrap_or("").replace(' ', "");
                for s in split_sentences(&quote) {
                    if s.chars().count() >= 8 {
                        add_leak_windows(&s, &mut shiji_leak);
                    }
                }
            }
        }
    }
    if let Ok(shiji_txt) = fs::read_to_string(data_path("shiji/sentences/shiji_sentences.txt")) {
        for ln in shiji_txt.lines().take(2_500) {
            let t = ln.trim();
            if (14..=45).contains(&t.chars().count()) {
                add_leak_windows(t, &mut shiji_leak);
            }
        }
    }
    shiji_leak
}

fn load_shiji_blind_suite(seg: &Segmenter<'_>) -> (Vec<FactSent>, Vec<Vec<String>>, FxHashSet<String>) {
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
                    all_facts.push(FactSent {
                        raw: sent,
                        subj: subj.to_string(),
                        obj: obj.to_string(),
                        fam,
                    });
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
    let mut cand_lines: Vec<&str> = Vec::new();
    for ln in shiji_txt.lines().take(2_500) {
        let t = ln.trim();
        if (14..=45).contains(&t.chars().count()) {
            add_leak_windows(t, &mut shiji_leak);
            if cand_lines.len() < 460 {
                cand_lines.push(t);
            }
        }
    }
    let shiji_eval_sents: Vec<Vec<String>> = cand_lines
        .par_iter()
        .map(|t| seg.cut_words(t))
        .filter(|ws| (6..=20).contains(&ws.len()))
        .take_any(400)
        .collect();
    (all_facts, shiji_eval_sents, shiji_leak)
}

/// Load 4 clean deduplicated raw modern sentence waves (`target_per_wave` each) BEFORE segmentation,
/// plus clean `(question, answer)` training pairs from `baike_qa_train` for `HippocampusV2`.
fn load_4wave_raw_modern_corpus(
    target_per_wave: usize,
    leak_set: &FxHashSet<String>,
) -> (Vec<(String, Vec<String>)>, Vec<(String, String)>) {
    let mut seen_s: FxHashSet<String> = FxHashSet::default();
    let mut rejected_leak = 0usize;
    let mut rejected_noise = 0usize;

    let mut accept_raw = |s: &str, dst: &mut Vec<String>, cap: usize| {
        if dst.len() >= cap {
            return;
        }
        if is_forum_noise(s) {
            rejected_noise += 1;
            return;
        }
        if mentions_forbidden_eval(s) || hits_leak(s, leak_set) {
            rejected_leak += 1;
            return;
        }
        let clean = s.trim();
        let cc = clean.chars().count();
        if (10..=42).contains(&cc) && seen_s.insert(strip_zh(clean)) {
            dst.push(clean.to_string());
        }
    };

    // Wave 1: Encyclopedic definitions & structured facts (`CMRC2018 train`)
    let mut w1 = Vec::with_capacity(target_per_wave);
    if let Ok(raw) = fs::read_to_string(data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if w1.len() >= target_per_wave {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") {
                continue;
            }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) {
                for s in split_sentences(txt) {
                    accept_raw(&s, &mut w1, target_per_wave);
                }
            }
        }
    }

    // Wave 2: Reasoning dialogues & multi-turn narratives (`C3 train`)
    let mut w2 = Vec::with_capacity(target_per_wave);
    if let Ok(raw) = fs::read_to_string(data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if w2.len() >= target_per_wave {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") {
                continue;
            }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) {
                for s in split_sentences(txt) {
                    accept_raw(&s, &mut w2, target_per_wave);
                }
            }
        }
    }

    // Wave 3: Procedural / commonsense causal steps (`WikiHow` + clean `BaikeQA` procedural answers)
    let mut w3 = Vec::with_capacity(target_per_wave);
    if let Ok(raw) = fs::read_to_string(data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            if w3.len() >= target_per_wave {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let txt = v["zh"].as_str().unwrap_or("").trim();
            if !txt.is_empty() {
                for s in split_sentences(txt) {
                    accept_raw(&s, &mut w3, target_per_wave);
                }
            }
        }
    }

    // Wave 4 (and topping up Wave 1/2/3 if smaller than target): Clean open-domain `BaikeQA2019 train`
    let mut w4 = Vec::with_capacity(target_per_wave);
    let mut qa_pairs: Vec<(String, String)> = Vec::with_capacity(1_000);
    let mut seen_qa_a: FxHashSet<String> = FxHashSet::default();
    if let Ok(f) = File::open(data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if w1.len() >= target_per_wave
                && w2.len() >= target_per_wave
                && w3.len() >= target_per_wave
                && w4.len() >= target_per_wave
                && qa_pairs.len() >= 1_000
            {
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let q = v["title"].as_str().unwrap_or("").trim();
            let ans = v["answer"].as_str().unwrap_or("").trim();
            let cc = ans.chars().count();
            if !(18..=320).contains(&cc) {
                continue;
            }
            if qa_pairs.len() < 1_000
                && !is_forum_noise(q)
                && !is_forum_noise(ans)
                && !mentions_forbidden_eval(q)
                && !mentions_forbidden_eval(ans)
                && !hits_leak(ans, leak_set)
            {
                let qn = strip_zh(q).chars().count();
                if (6..=28).contains(&qn) {
                    if let Some(a_clause) = Hippocampus::split_natural_clauses(ans)
                        .into_iter()
                        .find(|c| {
                            let n = strip_zh(c).chars().count();
                            (10..=38).contains(&n)
                        })
                    {
                        if seen_qa_a.insert(a_clause.clone()) {
                            qa_pairs.push((q.to_string(), a_clause));
                        }
                    }
                }
            }
            let cat = v["category"].as_str().unwrap_or("");
            for s in split_sentences(ans).into_iter().take(2) {
                if !(10..=40).contains(&s.chars().count()) {
                    continue;
                }
                if w1.len() < target_per_wave
                    && (cat.contains("教育") || cat.contains("科学") || cat.contains("文化") || cat.contains("历史") || cat.contains("理工"))
                {
                    accept_raw(&s, &mut w1, target_per_wave);
                } else if w2.len() < target_per_wave
                    && (cat.contains("情感") || cat.contains("生活") || cat.contains("社会") || cat.contains("健康"))
                {
                    accept_raw(&s, &mut w2, target_per_wave);
                } else if w3.len() < target_per_wave {
                    accept_raw(&s, &mut w3, target_per_wave);
                } else if w4.len() < target_per_wave {
                    accept_raw(&s, &mut w4, target_per_wave);
                }
            }
        }
    }

    println!(
        "  [4波原始干净语料加载完成] Wave1_百科={} | Wave2_对话推理={} | Wave3_步骤常识={} | Wave4_开放问答={} | 总计={}句 | 海马体表层QA对={} (严剔泄漏={}条, 剔除噪声={}条)",
        w1.len(),
        w2.len(),
        w3.len(),
        w4.len(),
        w1.len() + w2.len() + w3.len() + w4.len(),
        qa_pairs.len(),
        rejected_leak,
        rejected_noise
    );
    (
        vec![
            ("Wave1_百科结构".to_string(), w1),
            ("Wave2_对话推理".to_string(), w2),
            ("Wave3_步骤常识".to_string(), w3),
            ("Wave4_开放问答".to_string(), w4),
        ],
        qa_pairs,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V2TrainMode {
    /// Legacy training method (uniform `ones` weights, static Wave-1 neg pool, random Glue+Content targets).
    Baseline,
    /// Role-weighted deck (`Glue=0.50, Switch=1.15`) + in-sentence hard negs in both bridge & clamped relay.
    V2Clean,
    /// Train/infer aligned: uniform `token_w=1.0` in bridge, Content/Switch target & anchor sampling,
    /// full-vocab reservoir + 1 in-sent HN in bridge, + in-sent HN & 4-wave sampling in ClampedRelay4096.
    V2Aligned,
    /// Pareto-clean recipe: keep full-token (Content+Switch+Glue) targets/anchors & uniform `token_w=1.0`
    /// in `bridge` (preserves QK connective links & Dim 3 `TP=28/30, q_gap=true`), upgrade negative pool
    /// to 4-wave full-vocab reservoir, and apply full 4-wave + Content/Switch + 2 in-sentence hard negatives
    /// strictly to `ClampedRelay4096`.
    V2Hybrid,
    /// 100% decoupled pure reasoning-layer training (strictly respects Hippocampus vs Reasoner boundary:
    /// ZERO Hippocampus `roles` intervention in bridge or clamped-relay training!):
    /// - Uniform `token_w=1.0`, full-token targets/anchors (reasoner's own LOO decides word importance)
    /// - Stationary Wave-1 neg pool + cross-wave reservoir refresh across Waves 2..4 (prevents premature B_0 jitter)
    /// - 4-wave 10k-sent `ClampedRelay4096` + 2 in-sentence hard negatives + 4 cross-wave reservoir negatives
    PureReasoner,
}

fn role_to_weight(role: u8) -> f64 {
    match role {
        1 => 0.50, // Glue: gentle downweight so structural glue (`是/的/为/之`) stays aligned with LOO eval
        2 => 1.15, // Switch: modest boost for negation/role/causal switch markers
        _ => 1.0,  // Content
    }
}

fn train_bridge_chunk(
    blk: &mut DecoupledBridgeQK64,
    ys_chunk: &[Vec<Vec64>],
    roles_chunk: &[Vec<u8>],
    pool: &[Vec64],
    rng: &mut Rng64,
    epochs: usize,
    lr0: f64,
    mode: V2TrainMode,
) {
    let n_chunk = ys_chunk.len();
    for ep in 0..epochs {
        let mut order: Vec<usize> = (0..n_chunk).collect();
        for i in (1..order.len()).rev() {
            let j = rng.usize_below(i + 1);
            order.swap(i, j);
        }
        let lr = if ep == 0 { lr0 } else { lr0 * 0.72 };
        for &si in &order {
            let ys = &ys_chunk[si];
            let n = ys.len();
            if n < 4 {
                continue;
            }
            let r_slice = roles_chunk.get(si).map(|v| v.as_slice());
            let token_w: Vec<f64> = match (mode, r_slice) {
                (V2TrainMode::V2Clean, Some(rs)) if rs.len() == n => {
                    rs.iter().map(|&r| role_to_weight(r)).collect()
                }
                _ => vec![1.0; n],
            };
            let mut idxs: Vec<usize> = match (mode, r_slice) {
                (V2TrainMode::V2Clean | V2TrainMode::V2Aligned, Some(rs)) if rs.len() == n => {
                    let non_glue: Vec<usize> = (0..n).filter(|&i| rs[i] != 1).collect();
                    if non_glue.len() >= 3 { non_glue } else { (0..n).collect() }
                }
                _ => (0..n).collect(),
            };
            for i in (1..idxs.len()).rev() {
                let j = rng.usize_below(i + 1);
                idxs.swap(i, j);
            }
            idxs.truncate(3);
            let (mut targets, mut anchors, mut negs) = (Vec::new(), Vec::new(), Vec::new());
            for m_pos in idxs {
                targets.push(m_pos);
                let mut cands: Vec<usize> = (0..n)
                    .filter(|&k| {
                        k != m_pos
                            && k.abs_diff(m_pos) <= 6
                            && (matches!(
                                mode,
                                V2TrainMode::Baseline | V2TrainMode::V2Hybrid | V2TrainMode::PureReasoner
                            )
                                || r_slice.and_then(|rs| rs.get(k)).copied().unwrap_or(0) != 1)
                    })
                    .collect();
                if cands.is_empty() {
                    cands = (0..n).filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                }
                for i in (1..cands.len()).rev() {
                    let j = rng.usize_below(i + 1);
                    cands.swap(i, j);
                }
                cands.truncate(2);
                let mut row_negs: Vec<Vec64> = Vec::with_capacity(6);
                if mode == V2TrainMode::V2Clean {
                    // 2 in-sentence non-target Content/Switch hard negatives!
                    let mut in_sent: Vec<usize> = (0..n)
                        .filter(|&k| {
                            k != m_pos
                                && !cands.contains(&k)
                                && r_slice.and_then(|rs| rs.get(k)).copied().unwrap_or(0) != 1
                        })
                        .collect();
                    for i in (1..in_sent.len()).rev() {
                        let j = rng.usize_below(i + 1);
                        in_sent.swap(i, j);
                    }
                    for &k in in_sent.iter().take(2) {
                        row_negs.push(ys[k]);
                    }
                    while row_negs.len() < 6 {
                        row_negs.push(pool[rng.usize_below(pool.len())]);
                    }
                } else if mode == V2TrainMode::V2Aligned {
                    // Balanced: 1 in-sentence hard negative (prevents QK dead-ReLU collapse)
                    // + 4 cross-wave full-vocab reservoir negatives (preserves clean Dim 3 op/noun separation!)
                    let in_sent: Vec<usize> = (0..n)
                        .filter(|&k| k != m_pos && !cands.contains(&k))
                        .collect();
                    if !in_sent.is_empty() {
                        let pick = in_sent[rng.usize_below(in_sent.len())];
                        row_negs.push(ys[pick]);
                    }
                    while row_negs.len() < 5 {
                        row_negs.push(pool[rng.usize_below(pool.len())]);
                    }
                } else {
                    for _ in 0..5 {
                        row_negs.push(pool[rng.usize_below(pool.len())]);
                    }
                }
                anchors.push(cands);
                negs.push(row_negs);
            }
            let grad = blk
                .rotating_bridge_loss_and_grad(ys, &token_w, &targets, &anchors, &negs)
                .1;
            blk.apply_grad(&grad, lr, 5e-4);
        }
    }
}

fn sample_chunk_anchors(ys_chunk: &[Vec<Vec64>], count: usize, rng: &mut Rng64) -> Vec<(Vec<Vec64>, usize)> {
    let mut out = Vec::with_capacity(count);
    if ys_chunk.is_empty() {
        return out;
    }
    let step = (ys_chunk.len() / count.max(1)).max(1);
    for i in (0..ys_chunk.len()).step_by(step) {
        if out.len() >= count {
            break;
        }
        let n = ys_chunk[i].len();
        if n >= 5 {
            let pos = 1 + rng.usize_below(n - 2);
            out.push((ys_chunk[i].clone(), pos));
        }
    }
    out
}

/// Train downstream `ClampedRelay4096` fused with frozen `shell0` dual-anchor sparse QK weights.
fn train_clamped_relay_fused(
    relay: &mut ClampedRelay4096,
    shell0: &DecoupledBridgeQK64,
    ys_sents: &[Vec<Vec64>],
    roles_sents: &[Vec<u8>],
    pool: &[Vec64],
    rng: &mut Rng64,
    epochs: usize,
    lr0: f64,
    mode: V2TrainMode,
) {
    let n_sents = ys_sents.len();
    if n_sents == 0 || pool.is_empty() {
        return;
    }
    for ep in 0..epochs {
        let mut order: Vec<usize> = (0..n_sents).collect();
        for i in (1..order.len()).rev() {
            let j = rng.usize_below(i + 1);
            order.swap(i, j);
        }
        let lr = if ep == 0 { lr0 } else { lr0 * 0.65 };
        for &si in &order {
            let ys = &ys_sents[si];
            let n = ys.len();
            if n < 5 {
                continue;
            }
            let r_slice = roles_sents.get(si).map(|v| v.as_slice());
            let valid_pos: Vec<usize> = match (mode, r_slice) {
                (V2TrainMode::V2Clean | V2TrainMode::V2Aligned | V2TrainMode::V2Hybrid, Some(rs))
                    if rs.len() == n =>
                {
                    let ng: Vec<usize> = (0..n).filter(|&i| rs[i] != 1).collect();
                    if ng.len() >= 3 { ng } else { (0..n).collect() }
                }
                _ => (0..n).collect(),
            };
            for _ in 0..2 {
                let p1 = rng.usize_below(valid_pos.len());
                let mut p2 = rng.usize_below(valid_pos.len());
                if p2 == p1 {
                    p2 = (p1 + 1) % valid_pos.len();
                }
                let tgt_m = valid_pos[p1];
                let src_i = valid_pos[p2];
                let mut ws = ClampedRelay4096::dual_anchor_qk_weights(shell0, ys, src_i, tgt_m, true);
                if mode == V2TrainMode::V2Clean {
                    if let Some(rs) = r_slice {
                        if rs.len() == n {
                            for i in 0..n {
                                ws[i] *= role_to_weight(rs[i]);
                            }
                        }
                    }
                }
                let mut negs: Vec<Vec64> = Vec::with_capacity(6);
                if matches!(
                    mode,
                    V2TrainMode::V2Clean
                        | V2TrainMode::V2Aligned
                        | V2TrainMode::V2Hybrid
                        | V2TrainMode::PureReasoner
                ) {
                    // Mix 2 in-sentence non-target hard negatives + 4 cross-wave reservoir negatives
                    let mut in_s: Vec<usize> = valid_pos
                        .iter()
                        .copied()
                        .filter(|&k| k != tgt_m && k != src_i)
                        .collect();
                    for i in (1..in_s.len()).rev() {
                        let j = rng.usize_below(i + 1);
                        in_s.swap(i, j);
                    }
                    for &k in in_s.iter().take(2) {
                        negs.push(ys[k]);
                    }
                    while negs.len() < 6 {
                        negs.push(pool[rng.usize_below(pool.len())]);
                    }
                } else {
                    for _ in 0..4 {
                        negs.push(pool[rng.usize_below(pool.len())]);
                    }
                }
                let (_loss, grad) = relay.bridge_loss_and_grad(ys, &ws, src_i, tgt_m, &negs);
                relay.apply_grad(&grad, lr);
            }
        }
    }
}

/// Run the full V2 pure-CPU online streaming training pipeline.
/// When `hippo_512_path` + `scope_manifest_path` are supplied, strictly locks V2 reasoning to the
/// exact corpus mastered by the GPU-trained 512D Transformer Hippocampus (NEVER exceeds scope!).
fn run_formal_training_a100k(
    out_dir: &Path,
    seed: u64,
    target_per_wave: usize,
    hippo_512_path: Option<&Path>,
    scope_manifest_path: Option<&Path>,
    train_mode: V2TrainMode,
    min_chunks_before_split: usize,
) -> PathBuf {
    let t_total = Instant::now();
    fs::create_dir_all(out_dir).expect("create formal out_dir");
    let run_id = out_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run_v2")
        .to_string();
    println!("\n===============================================================================");
    println!(
        "  [HermitCrab V2 · 纯 CPU 整机在线流式训练 (mode={:?}, per_wave={})]",
        train_mode, target_per_wave
    );
    println!("  独立输出目录: {}", out_dir.display());
    println!("  架构铁律: 零旧权重覆写 | 推理范围严格<=海马体(零OOV/零空白词) | 饱和回滚+0-bit冻结");
    println!("===============================================================================");
    let _ = io::stdout().flush();

    let (hippo_512_opt, hippo_bert_opt, waves_with_roles): (
        Option<Hippocampus512>,
        Option<HippocampusV2>,
        Vec<(String, Vec<(Vec<String>, Vec<u8>)>)>,
    ) = if let (Some(hp), Some(sp)) = (hippo_512_path, scope_manifest_path) {
        let t_hb = Instant::now();
        let h5 = Hippocampus512::load_hcb5(hp).expect("load HCB5 512D Hippocampus");
        assert!(h5.verify_frozen_0bit(), "Loaded HCB5 failed 0-bit check");
        let w = load_locked_scope_manifest(sp, &h5, target_per_wave);
        let n_tot: usize = w.iter().map(|(_, s)| s.len()).sum();
        println!(
            "\n  [阶段 0/5 · 冷加载 GPU 毕业 512D 海马体 & 锁定范围语料] 耗时={:.2}s | 字表={} | 自举词表={} | 范围句数={} (严格<=海马体, 0 OOV, 0 空白词!)",
            t_hb.elapsed().as_secs_f64(),
            h5.char_vocab_size(),
            h5.bootstrap_vocab_size(),
            n_tot
        );
        let _ = io::stdout().flush();
        (Some(h5), None, w)
    } else {
        let shiji_leak = load_shiji_leak_windows();
        let (raw_waves, qa_pairs) = load_4wave_raw_modern_corpus(target_per_wave, &shiji_leak);

        let t_hb = Instant::now();
        println!("\n  [阶段 0/5 · 小 BERT 海马体 HippocampusV2 自主地基 + 虚词三态课 + 表层检索头]");
        let _ = io::stdout().flush();
        let mut hb_cfg = HippocampusV2Config::default();
        hb_cfg.encoder_cfg.seed = seed.wrapping_add(500);
        let mut hippo_bert = HippocampusV2::new(hb_cfg);

        let mut foundation_sents: Vec<String> = Vec::with_capacity(420);
        for (_, sents) in &raw_waves {
            for s in sents.iter().take(100) {
                foundation_sents.push(s.clone());
            }
        }
        let hb_rep = hippo_bert.train_foundation(&foundation_sents, 3);
        let extra_boot: Vec<String> = raw_waves
            .iter()
            .flat_map(|(_, sents)| sents.iter().take(1_000).cloned())
            .collect();
        if let Some(ref mut boot) = hippo_bert.bootstrapper {
            boot.observe_sentences(&extra_boot);
        }
        let curr_path = data_path("function_word_curriculum.tsv");
        let lessons = load_curriculum_tsv(&curr_path);
        let fg_rep = if !lessons.is_empty() {
            Some(hippo_bert.train_function_word_curriculum(&lessons, 40))
        } else {
            None
        };
        if qa_pairs.len() >= 20 {
            let train_n = (qa_pairs.len() * 4 / 5).max(16).min(800);
            hippo_bert.train_surface_recall(&qa_pairs[..train_n], 10, 8e-3, seed + 55);
            let cal_slice = &qa_pairs[train_n..];
            let mut unrelated = Vec::new();
            for i in 0..cal_slice.len().min(120) {
                let j = (i + 7) % cal_slice.len();
                if i != j {
                    unrelated.push((cal_slice[i].0.clone(), cal_slice[j].1.clone()));
                }
            }
            let floor = hippo_bert.calibrate_surface_null_floor(&unrelated, 0.96);
            hippo_bert.freeze_surface_recall();
            println!(
                "    · 表层语义头训完并 0-bit 冻结 | 训练QA={}对 | 零噪声底 null_floor={:.3}",
                train_n, floor
            );
        } else {
            hippo_bert.freeze_surface_recall();
        }
        println!(
            "  [阶段 0/5 完成] 耗时={:.1}s | 开放字表={} | 自举词表={} | 切分acc={:.3} | 虚词门comb={:.3} | 海马体校验={:#x}",
            t_hb.elapsed().as_secs_f64(),
            hb_rep.char_vocab,
            hb_rep.bootstrap_vocab,
            hb_rep.cut_boundary_acc,
            fg_rep.as_ref().map(|r| r.combined_acc).unwrap_or(0.0),
            hippo_bert.checksum_all()
        );
        let _ = io::stdout().flush();

        let t_seg = Instant::now();
        let seg_tmp = Segmenter::Hippo(&hippo_bert);
        let cut_waves: Vec<(String, Vec<(Vec<String>, Vec<u8>)>)> = raw_waves
            .into_iter()
            .map(|(wname, raw_s)| {
                let cut: Vec<(Vec<String>, Vec<u8>)> = raw_s
                    .par_iter()
                    .map(|s| {
                        let ws = seg_tmp.cut_words(s);
                        let rs = vec![0u8; ws.len()];
                        (ws, rs)
                    })
                    .filter(|(ws, _)| (5..=24).contains(&ws.len()))
                    .collect();
                (wname, cut)
            })
            .collect();
        let n_tot: usize = cut_waves.iter().map(|(_, s)| s.len()).sum();
        println!(
            "  [海马体自主并行切词完成] 有效句数={} | 耗时={:.1}s (零外部词典/零jieba)",
            n_tot,
            t_seg.elapsed().as_secs_f64()
        );
        let _ = io::stdout().flush();
        (None, Some(hippo_bert), cut_waves)
    };
    let seg = if let Some(ref h5) = hippo_512_opt {
        Segmenter::Hippo512(h5)
    } else if let Some(ref hb) = hippo_bert_opt {
        Segmenter::Hippo(hb)
    } else {
        unreachable!()
    };
    let wave_boundaries: Vec<(String, usize)> = waves_with_roles.iter().map(|(n, s)| (n.clone(), s.len())).collect();
    let total_sents: usize = waves_with_roles.iter().map(|(_, s)| s.len()).sum();

    // 1. Open-Vocab Dual Whole-Sentence Base (`word_conv_role` + `char_conv_role`)
    let t_conv = Instant::now();
    let mut word_conv_role = WholeSentenceConverter::new(seed + 1);
    let mut char_conv_role = WholeSentenceConverter::new(seed + 2);
    let mut w_enc = Vec::with_capacity(total_sents);
    let mut c_enc = Vec::with_capacity(total_sents);
    for (_, sents) in &waves_with_roles {
        for (s, _) in sents {
            w_enc.push(word_conv_role.encode_strings_mut(s));
            let chs = to_zh_chars(&s.join(""));
            if chs.len() >= 4 {
                c_enc.push(char_conv_role.encode_strings_mut(&chs));
            }
        }
    }
    println!(
        "\n  [阶段 1/5 · 开放词表底座训练] 句数={} | 词表={} 词 + {} 字 (零<UNK>, 零空白词)",
        total_sents,
        word_conv_role.vocab_size(),
        char_conv_role.vocab_size()
    );
    let _ = io::stdout().flush();
    let conv_epochs = 2;
    word_conv_role.train_corpus(&w_enc, conv_epochs, 0.015, 0.15, 4, 0.0, 0.85);
    char_conv_role.train_corpus(&c_enc, conv_epochs, 0.015, 0.15, 4, 0.0, 0.85);
    word_conv_role.freeze();
    char_conv_role.freeze();
    println!(
        "  [阶段 1/5 完成] 耗时={:.1}s | word_ck={:#x} | char_ck={:#x}",
        t_conv.elapsed().as_secs_f64(),
        word_conv_role.checksum(),
        char_conv_role.checksum()
    );
    let _ = io::stdout().flush();

    // Arm 4 identity-anchored dual views (read-only!)
    let word_conv_pol = word_conv_role.build_identity_anchored_view(0.85);
    let char_conv_pol = char_conv_role.build_identity_anchored_view(0.85);

    // 2. Streaming 4-Wave `SaturationShellPool` Growth (automatic crowding rollback & 0-bit freeze!)
    let t_pool = Instant::now();
    let chunk_size = (target_per_wave / 5).clamp(500, 5_000);
    println!(
        "\n  [阶段 2/5 · 4波流式 SaturationShellPool 自动饱和切壳生长 (chunk={}句, mode={:?}, max=6壳)]",
        chunk_size, train_mode
    );
    let _ = io::stdout().flush();
    let mut shell_pool = SaturationShellPool::new(seed + 100, 0.016, min_chunks_before_split, 6);
    let mut rng = Rng64::new(seed + 101);
    let clamp_cap = if matches!(
        train_mode,
        V2TrainMode::V2Clean
            | V2TrainMode::V2Aligned
            | V2TrainMode::V2Hybrid
            | V2TrainMode::PureReasoner
    ) {
        10_000
    } else {
        4_000
    };
    let mut ys_sample_for_mu: Vec<Vec<Vec64>> = Vec::with_capacity(400);
    let mut ys_sample_for_clamp: Vec<Vec<Vec64>> = Vec::with_capacity(clamp_cap);
    let mut roles_sample_for_clamp: Vec<Vec<u8>> = Vec::with_capacity(clamp_cap);
    let mut global_neg_pool: Vec<Vec64> = Vec::with_capacity(4096);
    let mut reservoir_seen: usize = 0;
    let mut chunk_idx = 0usize;

    for (wi, (wname, sents)) in waves_with_roles.iter().enumerate() {
        let mut cursor = 0usize;
        while cursor < sents.len() {
            let end = (cursor + chunk_size).min(sents.len());
            let slice = &sents[cursor..end];
            let ys_chunk: Vec<Vec<Vec64>> = slice
                .iter()
                .map(|(s, _)| convert_clause_hybrid_v2(&word_conv_role, &char_conv_role, s))
                .collect();
            let roles_chunk: Vec<Vec<u8>> = slice.iter().map(|(_, r)| r.clone()).collect();

            if train_mode == V2TrainMode::PureReasoner {
                // Keep Wave 1 neg pool stationary once filled (prevents premature B_0 rollback jitter),
                // then smoothly refresh via cross-wave reservoir from Wave 2 onward!
                for ys in &ys_chunk {
                    for v in ys {
                        reservoir_seen += 1;
                        if global_neg_pool.len() < 4096 {
                            global_neg_pool.push(*v);
                        } else if wi > 0 {
                            let j = rng.usize_below(reservoir_seen);
                            if j < 4096 {
                                global_neg_pool[j] = *v;
                            }
                        }
                    }
                }
            } else if matches!(
                train_mode,
                V2TrainMode::V2Clean | V2TrainMode::V2Aligned | V2TrainMode::V2Hybrid
            ) {
                // Reservoir refresh across ALL waves!
                // V2Clean filters out Glue; V2Aligned keeps full vocab distribution so bridge QK stays balanced.
                for (ys, rs) in ys_chunk.iter().zip(roles_chunk.iter()) {
                    for (v, &r) in ys.iter().zip(rs.iter()) {
                        if train_mode == V2TrainMode::V2Clean && r == 1 {
                            continue;
                        }
                        reservoir_seen += 1;
                        if global_neg_pool.len() < 4096 {
                            global_neg_pool.push(*v);
                        } else {
                            let j = rng.usize_below(reservoir_seen);
                            if j < 4096 {
                                global_neg_pool[j] = *v;
                            }
                        }
                    }
                }
            } else if global_neg_pool.len() < 4096 {
                for ys in &ys_chunk {
                    for v in ys {
                        if global_neg_pool.len() < 4096 {
                            global_neg_pool.push(*v);
                        }
                    }
                }
            }
            if ys_sample_for_mu.len() < 400 {
                for ys in ys_chunk.iter().take(25) {
                    if ys_sample_for_mu.len() < 400 {
                        ys_sample_for_mu.push(ys.clone());
                    }
                }
            }
            if ys_sample_for_clamp.len() < clamp_cap {
                let per_wave_clamp = (clamp_cap / 4).max(500);
                let per_chunk = (per_wave_clamp / (sents.len() / chunk_size.max(1)).max(1)).max(100);
                for (ys, rs) in ys_chunk.iter().zip(roles_chunk.iter()).take(per_chunk) {
                    if ys_sample_for_clamp.len() < clamp_cap {
                        ys_sample_for_clamp.push(ys.clone());
                        roles_sample_for_clamp.push(rs.clone());
                    }
                }
            }
            let chunk_anchors = sample_chunk_anchors(&ys_chunk, 120, &mut rng);
            if chunk_idx == 0 {
                shell_pool.set_initial_anchors(chunk_anchors.clone());
            }

            let t_ch = Instant::now();
            train_bridge_chunk(
                &mut shell_pool.active,
                &ys_chunk,
                &roles_chunk,
                &global_neg_pool,
                &mut rng,
                2,
                0.014,
                train_mode,
            );
            let rep = shell_pool.audit_chunk_and_maybe_split(chunk_anchors);
            chunk_idx += 1;
            println!(
                "    · [Chunk {:>2} | {} {}-{}] 锚点误差={:.4} (峰值={:.4}, 漂移={:+.4}) | 自动切壳={} | 已冻结={}壳 | 本块耗时={:.1}s",
                chunk_idx,
                wname,
                cursor,
                end,
                rep.anchor_err,
                rep.min_anchor_err,
                rep.crowding_drift,
                rep.triggered_split,
                rep.frozen_count,
                t_ch.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
            cursor = end;
        }
        let (ok_f, tot_f) = shell_pool.verify_all_frozen_0bit();
        println!(
            "  ★ [波次 {}/4 ({}) 结束] 0-bit冻结校验={}/{} | 累计耗时={:.1}s",
            wi + 1,
            wname,
            ok_f,
            tot_f,
            t_pool.elapsed().as_secs_f64()
        );
        let _ = io::stdout().flush();
    }
    shell_pool.seal_active_shell();
    let (ok_f, tot_f) = shell_pool.verify_all_frozen_0bit();
    assert_eq!(ok_f, tot_f, "All grown shells must pass 0-bit freeze verification!");

    let mut role_shell_mu = Vec::with_capacity(shell_pool.frozen_shells.len());
    for (bi, sh) in shell_pool.frozen_shells.iter().enumerate() {
        let mu = sh.calibrate_local_cone_mean(&ys_sample_for_mu, 200);
        println!(
            "    · 专长壳 B_{} 冻结完毕 | 0-bit校验={:#x}",
            bi,
            sh.checksum()
        );
        role_shell_mu.push(mu);
    }

    // 3. Identity-Anchored Polarity Bridge (`pol_bridge`) + Unit-Sphere `SparsePolarityGate`
    let t_pol = Instant::now();
    println!("\n  [阶段 3/5 · 身份锚定极性桥 + 单位球 S^63 稀疏ReLU²极性门校准]");
    let _ = io::stdout().flush();
    let mut pol_sents: Vec<Vec<Vec64>> = Vec::with_capacity(20_000);
    let mut pol_roles: Vec<Vec<u8>> = Vec::with_capacity(20_000);
    for (_, sents) in &waves_with_roles {
        for (s, r) in sents.iter().take(5_000) {
            pol_sents.push(convert_clause_hybrid_v2(&word_conv_pol, &char_conv_pol, s));
            pol_roles.push(r.clone());
        }
    }
    let mut pol_neg_pool = Vec::with_capacity(2048);
    for ys in &pol_sents {
        for v in ys {
            if pol_neg_pool.len() < 2048 {
                pol_neg_pool.push(*v);
            }
        }
    }
    let mut pol_bridge = DecoupledBridgeQK64::new(seed + 500);
    let mut prng = Rng64::new(seed + 501);
    train_bridge_chunk(&mut pol_bridge, &pol_sents, &pol_roles, &pol_neg_pool, &mut prng, 2, 0.015, train_mode);
    pol_bridge.freeze();

    // Calibrate everyday causal vs co-occurrence prototypes on shell 0 (encyclopedic specialist!)
    let ext0 = UnsupervisedCausalExtractor {
        word_conv_role: &word_conv_role,
        char_conv: &char_conv_role,
        bridge_role: &shell_pool.frozen_shells[0],
        mu_sem: role_shell_mu[0],
        r_imp_proto: [0.0; D],
        r_bg_proto: [0.0; D],
    };
    let imp_exemplars = [
        ("长期熬夜容易导致精力不足", "长期熬夜", "精力不足"),
        ("经常吸烟会引起肺部疾病", "经常吸烟", "肺部疾病"),
        ("只要温度达标就会触发警报", "温度达标", "触发警报"),
        ("凡是麻雀都属于常见鸟类", "麻雀", "常见鸟类"),
    ];
    let bg_exemplars = [
        ("张三和李四在操场一起散步", "张三", "李四"),
        ("苹果和橘子在市场上同时销售", "苹果", "橘子"),
        ("铅笔与橡皮放在同一个文具盒", "铅笔", "橡皮"),
        ("小王和老赵昨天在会议室聊了天", "小王", "老赵"),
    ];
    let mut s_imp = [0.0; D];
    for &(c, a, b) in &imp_exemplars {
        let r = ext0.centered_bridge_vec(c, a, b, |t| seg.cut_words(t));
        for d in 0..D {
            s_imp[d] += r[d];
        }
    }
    let r_imp_proto = smooth_unit64(&s_imp).0;
    let mut s_bg = [0.0; D];
    for &(c, a, b) in &bg_exemplars {
        let r = ext0.centered_bridge_vec(c, a, b, |t| seg.cut_words(t));
        for d in 0..D {
            s_bg[d] += r[d];
        }
    }
    let r_bg_proto = smooth_unit64(&s_bg).0;

    // Calibrate unit-sphere `SparsePolarityGate` strictly on 6 basic everyday pairs + 6 unrelated everyday positives
    let pol_pairs = [
        ("房间灯亮着", "房间灯没亮", "房间灯"),
        ("大门是开着的", "大门不是开着的", "大门"),
        ("今天任务完成了", "今天任务未完成", "任务"),
        ("现场存在安全隐患", "现场没有安全隐患", "安全隐患"),
        ("杯子里有清水", "杯子里无清水", "清水"),
        ("这个说法属实", "这个说法并非属实", "说法"),
    ];
    let neutral_pos_extras = [
        ("太阳每天从东方升起", "太阳"),
        ("春天公园里开满鲜花", "鲜花"),
        ("孩子们在操场上快乐奔跑", "孩子们"),
        ("火车准时到达了北京站", "火车"),
        ("医生仔细检查了病人的体温", "体温"),
        ("秋天果园里的苹果红彤彤的", "苹果"),
    ];
    let mut pol_pair_feats = Vec::new();
    for &(pos_c, neg_c, ent) in &pol_pairs {
        let (pt, pp) = segment_preserving_spans(pos_c, &[ent], |t| seg.cut_words(t));
        let (nt, np) = segment_preserving_spans(neg_c, &[ent], |t| seg.cut_words(t));
        pol_pair_feats.push((
            SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &pol_bridge, &pt, pp[0]),
            SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &pol_bridge, &nt, np[0]),
        ));
    }
    let mut extra_pos_feats = Vec::new();
    for &(pos_c, ent) in &neutral_pos_extras {
        let (pt, pp) = segment_preserving_spans(pos_c, &[ent], |t| seg.cut_words(t));
        extra_pos_feats.push(SparsePolarityGate::extract_features(
            &word_conv_pol,
            &char_conv_pol,
            &pol_bridge,
            &pt,
            pp[0],
        ));
    }
    let mut pol_gate = SparsePolarityGate::new(seed + 600);
    pol_gate.fit_from_minimal_pairs(&pol_pair_feats, &extra_pos_feats, 240, 0.08);
    pol_gate.freeze();
    println!(
        "  [阶段 3/5 完成] 耗时={:.1}s | pol_bridge={:#x} | pol_gate={:#x}",
        t_pol.elapsed().as_secs_f64(),
        pol_bridge.checksum(),
        pol_gate.checksum()
    );

    // 4. Downstream 4,096D Bilateral Clamped Relay (`ClampedRelay4096`) Fused Training + 0-bit Freeze
    let t_cr = Instant::now();
    println!(
        "\n  [阶段 4/5 · 下游 4,096D 双边夹逼器官 ClampedRelay4096 双锚点融合训练 ({}句) + 0-bit冻结]",
        ys_sample_for_clamp.len()
    );
    let _ = io::stdout().flush();
    let mut clamped_relay = ClampedRelay4096::default_fused(seed + 1750);
    let mut cr_rng = Rng64::new(seed + 1751);
    train_clamped_relay_fused(
        &mut clamped_relay,
        &shell_pool.frozen_shells[0],
        &ys_sample_for_clamp,
        &roles_sample_for_clamp,
        &global_neg_pool,
        &mut cr_rng,
        2,
        6e-3,
        train_mode,
    );
    clamped_relay.freeze();
    println!(
        "  [阶段 4/5 完成] 耗时={:.1}s | clamped_relay={:#x} | 0-bit={}",
        t_cr.elapsed().as_secs_f64(),
        clamped_relay.checksum(),
        clamped_relay.verify_frozen_0bit()
    );
    let _ = io::stdout().flush();

    // 5. Atomic Bit-Exact `HCV2 v2` Binary Checkpoint Save!
    let profile_label = format!("V2-{}x4", target_per_wave);
    let ckpt = V2FormalCheckpoint {
        version: HCV2_FORMAT_VERSION,
        run_id,
        profile: profile_label,
        seed,
        total_sentences_trained: total_sents,
        wave_boundaries,
        word_conv_role,
        char_conv_role,
        role_shells: shell_pool.frozen_shells,
        role_shell_mu,
        pol_bridge,
        pol_gate,
        r_imp_proto,
        r_bg_proto,
        logic_rooms: Vec::new(),
        shortcuts: Vec::new(),
        clamped_relay: Some(clamped_relay),
        hippo_bert: hippo_bert_opt,
    };
    let audit_before = ckpt.audit_0bit();
    assert!(audit_before.all_ok, "Pre-save 0-bit integrity audit failed!");

    let ckpt_path = out_dir.join("v2_formal_full.hcv2");
    let t_save = Instant::now();
    let bytes = ckpt.save_to_file(&ckpt_path).expect("save formal checkpoint");
    println!(
        "\n  [阶段 5/5 · HCV2 v2 位级无损持久化完成] 文件={} | 大小={:.2} MB | 落盘耗时={:.2}s | 训练总耗时={:.1}s 纯CPU",
        ckpt_path.display(),
        (bytes as f64) / (1024.0 * 1024.0),
        t_save.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64()
    );
    let _ = io::stdout().flush();
    ckpt_path
}

/// Cold-load a saved `HCV2` checkpoint from disk and run the complete 6-Dimension Zero-Leak Formal Eval!
fn run_formal_eval(ckpt_path: &Path, report_path: &Path, hippo_512_path: Option<&Path>) {
    let t_eval = Instant::now();
    println!("\n===============================================================================");
    println!("  [HermitCrab V2 · 冷加载正式盲测评测台账 (6 大零泄漏维度)]");
    println!("  加载权重: {}", ckpt_path.display());
    println!("===============================================================================");
    let _ = io::stdout().flush();

    let t_load = Instant::now();
    let ckpt = V2FormalCheckpoint::load_from_file(ckpt_path).expect("cold load HCV2 checkpoint");
    let hippo_512_loaded = hippo_512_path.map(|p| {
        let h5 = Hippocampus512::load_hcb5(p).expect("load HCB5 512D Hippocampus for eval");
        assert!(h5.verify_frozen_0bit());
        h5
    });
    let audit = ckpt.audit_0bit();
    println!(
        "  [维度 1 · 0-bit 物理零遗忘审计] 格式=HCV2 v{} | 冷加载耗时={:.2}s | 全器官0-bit通过={} | 词表={}词+{}字 | 冻结专长壳={}枚 | 4096D夹逼={} | 512D海马体={} | 64D海马体={}",
        ckpt.version,
        t_load.elapsed().as_secs_f64(),
        audit.all_ok,
        ckpt.word_conv_role.vocab_size(),
        ckpt.char_conv_role.vocab_size(),
        ckpt.role_shells.len(),
        ckpt.clamped_relay.is_some(),
        hippo_512_loaded.is_some(),
        ckpt.hippo_bert.is_some()
    );
    assert!(audit.all_ok, "Cold-loaded checkpoint failed 0-bit integrity audit!");

    let seg = if let Some(ref h5) = hippo_512_loaded {
        Segmenter::Hippo512(h5)
    } else if let Some(ref hb) = ckpt.hippo_bert {
        Segmenter::Hippo(hb)
    } else {
        Segmenter::LegacyJieba(Jieba::new())
    };
    let word_conv_pol = ckpt.word_conv_role.build_identity_anchored_view(0.85);
    let char_conv_pol = ckpt.char_conv_role.build_identity_anchored_view(0.85);

    // ------------------------------------------------------------------------
    // DIMENSION 2: Unfamiliar `《史记》` 4-Piece Zero-Shot Cross-Era Benchmark
    // ------------------------------------------------------------------------
    println!("\n  ==================== [维度 2 · 陌生《史记》零样本四件套 (零古文训练接触)] ====================");
    let (all_facts, shiji_eval_sents, _) = load_shiji_blind_suite(&seg);
    let bal_facts: Vec<&FactSent> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK").collect();

    // Measure Shiji OOV rate!
    let (mut shiji_toks_tot, mut shiji_toks_oov) = (0usize, 0usize);
    for s in &shiji_eval_sents {
        for w in s {
            shiji_toks_tot += 1;
            if ckpt.word_conv_role.token_id(w).is_none() {
                shiji_toks_oov += 1;
            }
        }
    }
    let shiji_oov_pct = 100.0 * (shiji_toks_oov as f64) / (shiji_toks_tot.max(1) as f64);

    // Precompute readouts for all frozen shells on `bal_facts` and `all_facts`
    // Use `segment_preserving_spans` (matching RK-4) so zero-leak ancient names split into sub-tokens are aligned cleanly!
    let n_shells = ckpt.role_shells.len();
    let mut bal_ro: Vec<Option<Vec<hermitcrab_rs::v2::BridgeReadout>>> = Vec::with_capacity(bal_facts.len());
    for f in &bal_facts {
        let (toks, pos) = segment_preserving_spans(&f.raw, &[&f.subj, &f.obj], |t| seg.cut_words(t));
        let (Some(sp), Some(op)) = (pos[0], pos[1]) else {
            bal_ro.push(None);
            continue;
        };
        if sp == op || toks.len() < 3 {
            bal_ro.push(None);
            continue;
        }
        let ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, &toks);
        let ros = ckpt
            .role_shells
            .iter()
            .map(|sh| sh.extract_loo_semantic_bridge_and_progress(&ys, sp, op))
            .collect();
        bal_ro.push(Some(ros));
    }

    let mut all_ro: Vec<Option<Vec<hermitcrab_rs::v2::BridgeReadout>>> = Vec::with_capacity(all_facts.len());
    for f in &all_facts {
        let (toks, pos) = segment_preserving_spans(&f.raw, &[&f.subj, &f.obj], |t| seg.cut_words(t));
        let (Some(sp), Some(op)) = (pos[0], pos[1]) else {
            all_ro.push(None);
            continue;
        };
        if sp == op || toks.len() < 3 {
            all_ro.push(None);
            continue;
        }
        let ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, &toks);
        let ros = ckpt
            .role_shells
            .iter()
            .map(|sh| sh.extract_loo_semantic_bridge_and_progress(&ys, sp, op))
            .collect();
        all_ro.push(Some(ros));
    }

    // Helper to score RK-1B / RK-2 / RK-4 for either a single shell or ΔProgress routing (`margin`)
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
    let rk4_ros: Vec<(
        &str,
        Vec<hermitcrab_rs::v2::BridgeReadout>,
        Vec<hermitcrab_rs::v2::BridgeReadout>,
        Vec<hermitcrab_rs::v2::BridgeReadout>,
    )> = triplets
        .iter()
        .map(|&(tn, sa, as_, ao, sb, bs, bo, sc, cs, co)| {
            let ext = |sent: &str, se: &str, oe: &str| -> Vec<hermitcrab_rs::v2::BridgeReadout> {
                let (toks, pos) = segment_preserving_spans(sent, &[se, oe], |t| seg.cut_words(t));
                let sp = pos[0].unwrap_or(0);
                let op = pos[1].unwrap_or(toks.len().saturating_sub(1));
                let ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, &toks);
                ckpt.role_shells
                    .iter()
                    .map(|sh| sh.extract_loo_semantic_bridge_and_progress(&ys, sp, op))
                    .collect()
            };
            (tn, ext(sa, as_, ao), ext(sb, bs, bo), ext(sc, cs, co))
        })
        .collect();

    // Build RK-3 evaluation items (399 unfamiliar Shiji missing-keyword 4-way)
    let total_freq_sum: usize = ckpt.word_conv_role.freq.iter().sum();
    let kw_max_freq = ((total_freq_sum as f64) * 0.008).max(50.0) as usize;
    let is_kw = |w: &str| -> bool {
        let f = ckpt.word_conv_role.freq_of_word(w);
        f >= 2 && f <= kw_max_freq
    };
    let mut erng = Rng64::new(9401);
    let mut rk3_items: Vec<(Vec<Vec64>, usize, usize, Vec<Vec64>)> = Vec::new();
    for (si, s) in shiji_eval_sents.iter().enumerate() {
        let kws: Vec<usize> = (0..s.len()).filter(|&t| is_kw(&s[t])).collect();
        if kws.len() < 3 {
            continue;
        }
        let m_pos = kws[erng.usize_below(kws.len())];
        let others: Vec<usize> = kws.iter().copied().filter(|&k| k != m_pos).collect();
        let anchor_i = others[erng.usize_below(others.len())];
        let mut cands = vec![convert_clause_hybrid_v2(
            &ckpt.word_conv_role,
            &ckpt.char_conv_role,
            std::slice::from_ref(&s[m_pos]),
        )[0]];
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
                cands.push(
                    convert_clause_hybrid_v2(
                        &ckpt.word_conv_role,
                        &ckpt.char_conv_role,
                        std::slice::from_ref(w),
                    )[0],
                );
            }
        }
        if cands.len() == 4 {
            let ys = convert_clause_hybrid_v2(&ckpt.word_conv_role, &ckpt.char_conv_role, s);
            rk3_items.push((ys, m_pos, anchor_i, cands));
        }
    }

    let eval_routing = |label: &str, single_shell: Option<usize>, margin: f64| -> (f64, f64, f64, usize, f64) {
        let (mut r1_hit, mut r1_tot) = (0usize, 0usize);
        let mut active_sum = 0usize;
        let mut active_cnt = 0usize;
        for i in 0..bal_facts.len() {
            let Some(ref ro_i) = bal_ro[i] else { continue };
            let fi = bal_facts[i];
            let peers: Vec<usize> = (0..bal_facts.len())
                .filter(|&j| {
                    j != i
                        && bal_ro[j].is_some()
                        && bal_facts[j].subj != fi.subj
                        && bal_facts[j].subj != fi.obj
                        && bal_facts[j].obj != fi.subj
                        && bal_facts[j].obj != fi.obj
                })
                .collect();
            if !peers.iter().any(|&j| bal_facts[j].fam == fi.fam) {
                continue;
            }
            let (ws, act) = if let Some(bi) = single_shell {
                let mut w = vec![0.0; n_shells];
                w[bi] = 1.0;
                (w, 1)
            } else {
                let (w, a, _) = SaturationShellPool::query_progress_weights(ro_i, margin);
                (w, a)
            };
            active_sum += act;
            active_cnt += 1;
            r1_tot += 1;
            let best = *peers
                .iter()
                .max_by(|&&a, &&b| {
                    let sa = SaturationShellPool::score_in_query_shells(&ws, ro_i, bal_ro[a].as_ref().unwrap());
                    let sb = SaturationShellPool::score_in_query_shells(&ws, ro_i, bal_ro[b].as_ref().unwrap());
                    sa.partial_cmp(&sb).unwrap()
                })
                .unwrap();
            if bal_facts[best].fam == fi.fam {
                r1_hit += 1;
            }
        }

        let (mut r2_hit, mut r2_tot) = (0usize, 0usize);
        for ro_opt in &all_ro {
            let Some(ref ro) = ro_opt else { continue };
            r2_tot += 1;
            let beat = if let Some(bi) = single_shell {
                ro[bi].qk_link_beat
            } else {
                let (_, _, top_b) = SaturationShellPool::query_progress_weights(ro, margin);
                ro[top_b].qk_link_beat
            };
            if beat {
                r2_hit += 1;
            }
        }

        let (mut k3_hit, mut k3_tot) = (0usize, 0usize);
        for (ys, m_pos, anchor_i, cands) in &rk3_items {
            let ones = vec![1.0; ys.len()];
            let mut best_c = 0usize;
            let mut best_sc = f64::NEG_INFINITY;
            let shell_idxs: Vec<usize> = if let Some(bi) = single_shell {
                vec![bi]
            } else {
                // Route RK-3 by each shell's lowest slot surprisal (sharpest local prediction)
                let mut scored_s: Vec<(usize, f64)> = (0..n_shells)
                    .map(|bi| (bi, -ckpt.role_shells[bi].slot_error(ys, *m_pos)))
                    .collect();
                scored_s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                if margin == 0.0 {
                    vec![scored_s[0].0]
                } else {
                    let top_s = scored_s[0].1;
                    scored_s
                        .into_iter()
                        .filter(|&(_, sc)| sc >= top_s - margin)
                        .map(|x| x.0)
                        .collect()
                }
            };
            for c in 0..4 {
                let mut sc = 0.0;
                for &bi in &shell_idxs {
                    let (us, ue) = ckpt.role_shells[bi].predict_slot_and_bridge(ys, &ones, *m_pos, Some(*anchor_i));
                    sc += cos64(&us, &cands[c]) + 0.5 * cos64(&ue, &cands[c]);
                }
                if sc > best_sc {
                    best_sc = sc;
                    best_c = c;
                }
            }
            k3_tot += 1;
            if best_c == 0 {
                k3_hit += 1;
            }
        }

        let mut r4_hit = 0usize;
        for (_, ra, rb, rc) in &rk4_ros {
            let ws = if let Some(bi) = single_shell {
                let mut w = vec![0.0; n_shells];
                w[bi] = 1.0;
                w
            } else {
                SaturationShellPool::query_progress_weights(ra, margin).0
            };
            let d = SaturationShellPool::score_in_query_shells(&ws, ra, rb)
                - SaturationShellPool::score_in_query_shells(&ws, ra, rc);
            if d > 0.0 {
                r4_hit += 1;
            }
        }

        let r1 = 100.0 * (r1_hit as f64) / (r1_tot.max(1) as f64);
        let r2 = 100.0 * (r2_hit as f64) / (r2_tot.max(1) as f64);
        let r3 = 100.0 * (k3_hit as f64) / (k3_tot.max(1) as f64);
        let avg_act = (active_sum as f64) / (active_cnt.max(1) as f64);
        println!(
            "    · {:<24} | RK-1B={:5.1}% ({}/{}) | RK-2={:5.1}% ({}/{}) | RK-3={:5.1}% ({}/{}) | RK-4={}/8 | 平均亮壳={:.2}",
            label, r1, r1_hit, r1_tot, r2, r2_hit, r2_tot, r3, k3_hit, k3_tot, r4_hit, avg_act
        );
        (r1, r2, r3, r4_hit, avg_act)
    };

    println!("  《史记》零样本 OOV 率 = {:.2}% ({}/{})", shiji_oov_pct, shiji_toks_oov, shiji_toks_tot);
    let mut shell_scores = Vec::new();
    for bi in 0..n_shells {
        let sc = eval_routing(&format!("单专长壳 B_{}", bi), Some(bi), 0.0);
        shell_scores.push(sc);
    }
    let top1_sc = eval_routing("★ Top-1 ΔProgress 早停", None, 0.0);
    let adapt_sc = eval_routing("★ 查询稀疏自适应路由", None, 0.06);

    // Optional Dimension 2B: ClampedRelay4096 Margin-Routed Fusion on Shiji RK-3
    let clamped_rk3_pct: Option<f64> = if let Some(ref cr) = ckpt.clamped_relay {
        let mut cr_hit = 0usize;
        let mut fused_hit = 0usize;
        let mut cr_won = 0usize;
        let mut tot = 0usize;
        for (ys, m_pos, anchor_i, cands) in &rk3_items {
            let ones = vec![1.0; ys.len()];
            let best_sh = (0..n_shells)
                .max_by(|&a, &b| {
                    let sa = -ckpt.role_shells[a].slot_error(ys, *m_pos);
                    let sb = -ckpt.role_shells[b].slot_error(ys, *m_pos);
                    sa.total_cmp(&sb)
                })
                .unwrap_or(0);
            let (us, ue) = ckpt.role_shells[best_sh].predict_slot_and_bridge(ys, &ones, *m_pos, Some(*anchor_i));
            let main_sc: Vec<f64> = (0..4)
                .map(|c| cos64(&us, &cands[c]) + 0.5 * cos64(&ue, &cands[c]))
                .collect();

            let tw = ClampedRelay4096::dual_anchor_qk_weights(
                &ckpt.role_shells[0],
                ys,
                *anchor_i,
                *m_pos,
                true,
            );
            let ro_c = cr.extract_gated_bridge_and_crystallize(ys, &tw, *anchor_i, *m_pos, 0.35);
            let cr_sc: Vec<f64> = (0..4).map(|c| cos64(&ro_c.u_eq, &cands[c])).collect();

            let margin_of = |xs: &[f64]| -> (usize, f64) {
                let mut idx: Vec<usize> = (0..xs.len()).collect();
                idx.sort_by(|&a, &b| xs[b].total_cmp(&xs[a]));
                (idx[0], xs[idx[0]] - xs[idx[1]])
            };
            let (m_best, m_mar) = margin_of(&main_sc);
            let (c_best, c_mar) = margin_of(&cr_sc);
            let f_best = if c_mar > m_mar * 1.15 {
                cr_won += 1;
                c_best
            } else {
                m_best
            };
            if c_best == 0 {
                cr_hit += 1;
            }
            if f_best == 0 {
                fused_hit += 1;
            }
            tot += 1;
        }
        let cp = 100.0 * (cr_hit as f64) / (tot.max(1) as f64);
        let fp = 100.0 * (fused_hit as f64) / (tot.max(1) as f64);
        println!(
            "    · ★ 4096D夹逼单头/自适应融合 | RK-3 单头={:5.1}% ({}/{}) | Margin融合={:5.1}% ({}/{}, 夹逼主导={}题)",
            cp, cr_hit, tot, fp, fused_hit, tot, cr_won
        );
        Some(fp)
    } else {
        None
    };

    // ------------------------------------------------------------------------
    // DIMENSION 3: Zero-Concept-List 5-Domain Natural-Language Multi-Hop Logic QA!
    // ------------------------------------------------------------------------
    println!("\n  ==================== [维度 3 · 零概念表 5 未见领域自然语言多跳逻辑问答 (30因果+10干扰+22问)] ====================");
    // Pick the shell with sharpest causal progress on shell 0 (encyclopedic base calibrated with `r_imp_proto`)
    let extractor = UnsupervisedCausalExtractor {
        word_conv_role: &ckpt.word_conv_role,
        char_conv: &ckpt.char_conv_role,
        bridge_role: &ckpt.role_shells[0],
        mu_sem: ckpt.role_shell_mu[0],
        r_imp_proto: ckpt.r_imp_proto,
        r_bg_proto: ckpt.r_bg_proto,
    };

    #[derive(Clone, Copy)]
    enum LogicQaExpect { ValidImplies, InvalidFallacy, Contradiction, Compatible }
    struct RawLogicQaItem {
        room_idx: usize,
        label: &'static str,
        premise_sent: &'static str,
        premise_gt_pos: bool,
        query_sent: &'static str,
        query_gt_pos: bool,
        expect: LogicQaExpect,
        expect_ce_sub: Option<&'static str>,
    }
    struct RawDomainSpec {
        name: &'static str,
        sentences: Vec<(&'static str, bool)>,
    }

    let logic_domains = vec![
        RawDomainSpec {
            name: "域1·金融风控网",
            sentences: vec![
                ("企业伪造财报必然触发严重违约", true),
                ("恶意拖欠货款也会造成严重违约", true),
                ("一旦严重违约就会遭到银行抽贷", true),
                ("如果抵押物贬值同样会遭到银行抽贷", true),
                ("遭到银行抽贷最终引发资金链断裂", true),
                ("核心股东撤资同样会引发资金链断裂", true),
                ("银行抽贷和股东撤资在年会上被一起讨论", false),
                ("伪造财报与拖欠货款同时出现在审计报告里", false),
            ],
        },
        RawDomainSpec {
            name: "域2·IT系统故障网",
            sentences: vec![
                ("如果发生内存泄漏就会造成程序崩溃", true),
                ("遇到空指针异常必然导致程序崩溃", true),
                ("凡是程序崩溃都会引发服务中断", true),
                ("如果机房断电同样会引发服务中断", true),
                ("一旦服务中断最终招致客户投诉", true),
                ("严重配送延迟也会招致客户投诉", true),
                ("机房断电和配送延迟都在周一例会上被提到了", false),
                ("内存泄漏与空指针异常放在同一份排查清单里", false),
            ],
        },
        RawDomainSpec {
            name: "域3·临床医疗诊断网",
            sentences: vec![
                ("如果发生细菌感染就会造成肺部炎症", true),
                ("遇到病毒侵入必然导致肺部炎症", true),
                ("凡是肺部炎症都会引发血氧下降", true),
                ("如果高海拔缺氧同样会引发血氧下降", true),
                ("一旦血氧下降最终导致呼吸困难", true),
                ("严重过敏水肿也会导致呼吸困难", true),
                ("细菌感染和病毒侵入都写在化验单里", false),
                ("肺部炎症与高海拔缺氧在同一堂医学课上被讲解", false),
            ],
        },
        RawDomainSpec {
            name: "域4·法律合同违约网",
            sentences: vec![
                ("如果企业逾期交货就会构成根本违约", true),
                ("出现严重质量缺陷必然导致根本违约", true),
                ("凡是根本违约都会触发违约赔偿", true),
                ("如果泄露商业机密同样会触发违约赔偿", true),
                ("一旦触发违约赔偿最终造成丧失投标资格", true),
                ("存在围标串标也会造成丧失投标资格", true),
                ("逾期交货和围标串标都在法务手册里被列举", false),
                ("根本违约与泄露商业机密同时出现在培训课件里", false),
            ],
        },
        RawDomainSpec {
            name: "域5·供应链生态网",
            sentences: vec![
                ("如果出现港口封航就会造成产线停工", true),
                ("遭遇芯片短缺必然导致产线停工", true),
                ("凡是产线停工都会引发订单延期", true),
                ("如果物流瘫痪同样会引发订单延期", true),
                ("一旦订单延期最终招致份额下滑", true),
                ("竞争对手降价也会招致份额下滑", true),
                ("港口封航和芯片短缺在行业峰会上被一起提及", false),
                ("产线停工与物流瘫痪同时记入季度运营简报", false),
            ],
        },
    ];

    let mut built_rooms: Vec<(&'static str, ProjectorLogicRoom)> = Vec::new();
    let (mut l_tp, mut l_fn, mut l_fp, mut l_tn) = (0usize, 0usize, 0usize, 0usize);
    for (di, dom) in logic_domains.iter().enumerate() {
        let raw_list: Vec<&str> = dom.sentences.iter().map(|x| x.0).collect();
        let (auto_c, edge_reps) = extractor.extract_edges_from_raw_sentences(&raw_list, |t| seg.cut_words(t));
        let mut accepted = Vec::new();
        let (mut d_tp, mut d_fp, mut d_tn) = (0, 0, 0);
        for &(raw_s, gt) in &dom.sentences {
            let rep = edge_reps.iter().find(|e| e.sentence == raw_s);
            let pred = rep.map(|e| e.accepted).unwrap_or(false);
            match (gt, pred) {
                (true, true) => { l_tp += 1; d_tp += 1; }
                (true, false) => { l_fn += 1; }
                (false, true) => { l_fp += 1; d_fp += 1; }
                (false, false) => { l_tn += 1; d_tn += 1; }
            }
            if let Some(e) = rep {
                if e.accepted {
                    accepted.push((e.src.clone(), e.dst.clone()));
                }
            }
        }
        let room = ProjectorLogicRoom::from_extracted_edges(&accepted, 7200 + di as u64);
        assert!(room.verify_frozen_0bit());
        println!(
            "    · [{}] 发现概念={:?}\n        抽边 TP={}/6, 滤干扰 TN={}/2 (FP={}) | 自动建房概念={:?}",
            dom.name, auto_c, d_tp, d_tn, d_fp, room.concepts
        );
        built_rooms.push((dom.name, room));
    }

    let qa_suite = vec![
        // Domain 1: Finance (6)
        RawLogicQaItem { room_idx: 0, label: "D1·3跳正推", premise_sent: "审计查实企业存在伪造财报", premise_gt_pos: true, query_sent: "最终必然出现资金链断裂", query_gt_pos: true, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 0, label: "D1·3跳逆否", premise_sent: "公司至今没有发生资金链断裂", premise_gt_pos: false, query_sent: "企业肯定没有伪造财报", query_gt_pos: false, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 0, label: "D1·逆谬误+反例", premise_sent: "公司已经遭遇资金链断裂", premise_gt_pos: true, query_sent: "一定是存在伪造财报", query_gt_pos: true, expect: LogicQaExpect::InvalidFallacy, expect_ce_sub: Some("撤资") },
        RawLogicQaItem { room_idx: 0, label: "D1·否谬误(未见从未/不会)", premise_sent: "企业从未发生伪造财报", premise_gt_pos: false, query_sent: "公司一定不会发生资金链断裂", query_gt_pos: false, expect: LogicQaExpect::InvalidFallacy, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 0, label: "D1·跨3跳矛盾", premise_sent: "审计确认企业存在伪造财报", premise_gt_pos: true, query_sent: "同时公司至今没有发生资金链断裂", query_gt_pos: false, expect: LogicQaExpect::Contradiction, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 0, label: "D1·相容共存", premise_sent: "公司已经遭遇资金链断裂", premise_gt_pos: true, query_sent: "但企业并没有伪造财报", query_gt_pos: false, expect: LogicQaExpect::Compatible, expect_ce_sub: None },
        // Domain 2: IT (4)
        RawLogicQaItem { room_idx: 1, label: "D2·3跳正推", premise_sent: "线上监控捕获到内存泄漏", premise_gt_pos: true, query_sent: "最终必然出现客户投诉", query_gt_pos: true, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 1, label: "D2·3跳逆否", premise_sent: "今天完全没有接到客户投诉", premise_gt_pos: false, query_sent: "系统一定没有出现内存泄漏", query_gt_pos: false, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 1, label: "D2·逆谬误+反例", premise_sent: "平台收到了大量客户投诉", premise_gt_pos: true, query_sent: "所以一定是出现了程序崩溃", query_gt_pos: true, expect: LogicQaExpect::InvalidFallacy, expect_ce_sub: Some("延迟") },
        RawLogicQaItem { room_idx: 1, label: "D2·跨3跳矛盾", premise_sent: "日志实锤存在空指针异常", premise_gt_pos: true, query_sent: "同时今天并未收到客户投诉", query_gt_pos: false, expect: LogicQaExpect::Contradiction, expect_ce_sub: None },
        // Domain 3: Medical (4)
        RawLogicQaItem { room_idx: 2, label: "D3·3跳正推", premise_sent: "化验确认患者存在细菌感染", premise_gt_pos: true, query_sent: "最终必然出现呼吸困难", query_gt_pos: true, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 2, label: "D3·3跳逆否", premise_sent: "病人全程没有出现呼吸困难", premise_gt_pos: false, query_sent: "患者一定没有细菌感染", query_gt_pos: false, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 2, label: "D3·逆谬误+反例", premise_sent: "病人已经出现严重呼吸困难", premise_gt_pos: true, query_sent: "所以一定是发生了肺部炎症", query_gt_pos: true, expect: LogicQaExpect::InvalidFallacy, expect_ce_sub: Some("水肿") },
        RawLogicQaItem { room_idx: 2, label: "D3·跨3跳矛盾", premise_sent: "检测证实存在病毒侵入", premise_gt_pos: true, query_sent: "同时患者并未出现呼吸困难", query_gt_pos: false, expect: LogicQaExpect::Contradiction, expect_ce_sub: None },
        // Domain 4: Legal (4)
        RawLogicQaItem { room_idx: 3, label: "D4·3跳正推", premise_sent: "证据显示供方确实逾期交货", premise_gt_pos: true, query_sent: "最终必然造成丧失投标资格", query_gt_pos: true, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 3, label: "D4·3跳逆否", premise_sent: "该公司目前并未丧失投标资格", premise_gt_pos: false, query_sent: "企业肯定没有逾期交货", query_gt_pos: false, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 3, label: "D4·逆谬误+反例", premise_sent: "这家公司已经丧失投标资格", premise_gt_pos: true, query_sent: "一定是构成了根本违约", query_gt_pos: true, expect: LogicQaExpect::InvalidFallacy, expect_ce_sub: Some("围标") },
        RawLogicQaItem { room_idx: 3, label: "D4·相容共存", premise_sent: "这家公司已经丧失投标资格", premise_gt_pos: true, query_sent: "但它从未出现逾期交货", query_gt_pos: false, expect: LogicQaExpect::Compatible, expect_ce_sub: None },
        // Domain 5: Supply Chain (4)
        RawLogicQaItem { room_idx: 4, label: "D5·3跳正推", premise_sent: "监测确认当地发生港口封航", premise_gt_pos: true, query_sent: "最终必然出现份额下滑", query_gt_pos: true, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 4, label: "D5·3跳逆否", premise_sent: "本季度完全没有出现份额下滑", premise_gt_pos: false, query_sent: "上游一定不会出现芯片短缺", query_gt_pos: false, expect: LogicQaExpect::ValidImplies, expect_ce_sub: None },
        RawLogicQaItem { room_idx: 4, label: "D5·逆谬误+反例", premise_sent: "企业今年遭遇了份额下滑", premise_gt_pos: true, query_sent: "所以一定是发生了产线停工", query_gt_pos: true, expect: LogicQaExpect::InvalidFallacy, expect_ce_sub: Some("降价") },
        RawLogicQaItem { room_idx: 4, label: "D5·跨3跳矛盾", premise_sent: "工厂实锤遭遇芯片短缺", premise_gt_pos: true, query_sent: "同时本季度并未发生份额下滑", query_gt_pos: false, expect: LogicQaExpect::Contradiction, expect_ce_sub: None },
    ];

    let fire_thr = 0.08;
    let (mut pol_ok, mut pol_tot, mut strict_qa_ok, mut ce_ok, mut ce_tot) = (0, 0, 0, 0, 0);
    for item in &qa_suite {
        let (_, ref room) = built_rooms[item.room_idx];
        let (Some(pc), Some(qc)) = (
            room.match_concept_in_text(item.premise_sent),
            room.match_concept_in_text(item.query_sent),
        ) else {
            println!("    ✕ [{}] 概念未自动匹配!", item.label);
            continue;
        };
        let (pt, pp) = segment_preserving_spans(item.premise_sent, &[pc.as_str()], |t| seg.cut_words(t));
        let (qt, qp) = segment_preserving_spans(item.query_sent, &[qc.as_str()], |t| seg.cut_words(t));
        let pf = SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &ckpt.pol_bridge, &pt, pp[0]);
        let qf = SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &ckpt.pol_bridge, &qt, qp[0]);
        let pe = ckpt.pol_gate.negation_energy(&pf).2;
        let qe = ckpt.pol_gate.negation_energy(&qf).2;
        let p_pos = pe < fire_thr;
        let q_pos = qe < fire_thr;
        pol_tot += 2;
        if p_pos == item.premise_gt_pos { pol_ok += 1; }
        if q_pos == item.query_gt_pos { pol_ok += 1; }
        let both_pol = p_pos == item.premise_gt_pos && q_pos == item.query_gt_pos;

        let raw_p = room.proj(&pc).unwrap();
        let raw_q = room.proj(&qc).unwrap();
        let pi_p = if p_pos { raw_p } else { negate_proj(&raw_p) };
        let pi_q = if q_pos { raw_q } else { negate_proj(&raw_q) };

        let ok_verdict = match item.expect {
            LogicQaExpect::ValidImplies => implies_violation(&pi_p, &pi_q) < 0.08,
            LogicQaExpect::InvalidFallacy => {
                if let Some(sub) = item.expect_ce_sub {
                    ce_tot += 1;
                    let ces = room.find_counterexamples(&pc, &qc);
                    if ces.iter().any(|(c, _)| c.contains(sub)) {
                        ce_ok += 1;
                    }
                }
                implies_violation(&pi_p, &pi_q) >= 0.60
            }
            LogicQaExpect::Contradiction => compatible_volume(&pi_p, &pi_q) < 0.08,
            LogicQaExpect::Compatible => compatible_volume(&pi_p, &pi_q) >= 0.60,
        };
        if ok_verdict && both_pol {
            strict_qa_ok += 1;
        } else {
            println!(
                "    ✕ [{}] 锚=({}, {}) | pe={:.3}({}/{}) qe={:.3}({}/{}) | verdict={}",
                item.label, pc, qc, pe, p_pos, item.premise_gt_pos, qe, q_pos, item.query_gt_pos, ok_verdict
            );
        }
    }
    println!(
        "  ★ [5未见域逻辑总账] 自动抽边 TP={}/30, 滤干扰 TN={}/10 (FP={}, FN={}) | 稀疏极性门={}/{} | 严格满分问答={}/22 | 自动矩阵反例={}/{}",
        l_tp, l_tn, l_fp, l_fn, pol_ok, pol_tot, strict_qa_ok, ce_ok, ce_tot
    );

    // ------------------------------------------------------------------------
    // DIMENSION 4: Ephemeral `128×128` Scratchpad + `beam=3` Real-Language Transfer
    // ------------------------------------------------------------------------
    println!("\n  ==================== [维度 4 · 临时 128×128 草稿板 + beam=3 正式底座跨界迁移] ====================");
    let alpha = 0.35;
    let extract_sig = |clause: &str, a: &str, b: &str| -> Vec64 {
        extractor.centered_bridge_vec(clause, a, b, |t| seg.cut_words(t))
    };
    let anc_edges = vec![
        ScratchEdge::from_bridge_sig(0, 1, extract_sig("刘邦任命韩信担任三军统帅", "刘邦", "韩信"), alpha, false),
        ScratchEdge::from_bridge_sig(1, 2, extract_sig("韩信率军立下大功后掌握齐地重兵", "韩信", "齐地重兵"), alpha, true),
        ScratchEdge::from_bridge_sig(2, 3, extract_sig("天下已定后齐地重兵引发君主猜忌削权", "齐地重兵", "猜忌削权"), alpha, true),
        ScratchEdge::from_bridge_sig(0, 4, extract_sig("刘邦在沛县和萧何一起喝酒聊天", "刘邦", "萧何"), alpha, false),
        ScratchEdge::from_bridge_sig(4, 5, extract_sig("萧何在长安修建宫殿管理粮草", "萧何", "长安宫殿"), alpha, true),
        ScratchEdge::from_bridge_sig(1, 6, extract_sig("韩信年轻时在淮阴河边钓鱼", "韩信", "淮阴河边"), alpha, true),
        ScratchEdge::from_bridge_sig(6, 7, extract_sig("淮阴集市上人们买卖布匹和粮食", "淮阴河边", "布匹粮食"), alpha, true),
        ScratchEdge::from_bridge_sig(2, 8, extract_sig("齐地重兵驻地附近百姓在春天耕种小麦", "齐地重兵", "小麦"), alpha, true),
        ScratchEdge::from_bridge_sig(0, 9, extract_sig("刘邦在山林偶遇张良赠送鞋子", "刘邦", "张良"), alpha, false),
        ScratchEdge::from_bridge_sig(9, 10, extract_sig("张良在桥上收到老人的兵书", "张良", "兵书"), alpha, true),
        ScratchEdge::from_bridge_sig(1, 11, extract_sig("韩信曾在河边告别自己的战马", "韩信", "战马"), alpha, true),
        ScratchEdge::from_bridge_sig(11, 12, extract_sig("战马在草原上奔跑吃草", "战马", "草原"), alpha, true),
        ScratchEdge::from_bridge_sig(4, 13, extract_sig("萧何与曹参在齐国实行清静政策", "萧何", "清静政策"), alpha, true),
        ScratchEdge::from_bridge_sig(5, 14, extract_sig("长安宫殿外商人沿着丝路运送丝绸", "长安宫殿", "丝绸"), alpha, true),
        ScratchEdge::from_bridge_sig(8, 15, extract_sig("农夫在秋天收割小麦准备过冬", "小麦", "过冬"), alpha, true),
    ];
    let mod_h0 = extract_sig("老周提拔老陈出任研发中心总监", "老周", "老陈");
    let mod_h1 = extract_sig("老陈带队拿下大单后掌控核心客户", "老陈", "核心客户");
    let mod_h2 = extract_sig("公司上市后核心客户引发老板排挤架空", "核心客户", "排挤架空");
    let mod_edges = vec![
        ScratchEdge::from_bridge_sig(0, 5, mod_h0, alpha, false),
        ScratchEdge::from_bridge_sig(5, 9, mod_h1, alpha, true),
        ScratchEdge::from_bridge_sig(9, 13, mod_h2, alpha, true),
        ScratchEdge::from_bridge_sig(0, 1, extract_sig("老周周末在公园里和邻居下象棋", "老周", "邻居"), alpha, false),
        ScratchEdge::from_bridge_sig(1, 2, extract_sig("邻居在阳台种了许多盆栽和绿萝", "邻居", "绿萝"), alpha, true),
        ScratchEdge::from_bridge_sig(5, 3, extract_sig("老陈中午在食堂点了一份牛肉面", "老陈", "牛肉面"), alpha, true),
        ScratchEdge::from_bridge_sig(3, 4, extract_sig("食堂阿姨每天准时准备牛肉面和汤", "牛肉面", "汤"), alpha, true),
        ScratchEdge::from_bridge_sig(9, 6, extract_sig("核心客户所在城市梅雨季经常下小雨", "核心客户", "小雨"), alpha, true),
        ScratchEdge::from_bridge_sig(0, 7, extract_sig("老周偶尔在咖啡馆看杂志听音乐", "老周", "杂志"), alpha, false),
        ScratchEdge::from_bridge_sig(7, 8, extract_sig("杂志社门口停着一排共享单车", "杂志", "共享单车"), alpha, true),
        ScratchEdge::from_bridge_sig(5, 10, extract_sig("老陈在会议室帮实习生调试投影仪", "老陈", "投影仪"), alpha, true),
        ScratchEdge::from_bridge_sig(10, 11, extract_sig("物业定期检查投影仪和大楼空调", "投影仪", "空调"), alpha, true),
        ScratchEdge::from_bridge_sig(6, 12, extract_sig("小雨过后游客在西湖边欣赏晚霞", "小雨", "晚霞"), alpha, true),
        ScratchEdge::from_bridge_sig(8, 14, extract_sig("快递员骑着电动车经过共享单车", "共享单车", "快递员"), alpha, true),
        ScratchEdge::from_bridge_sig(11, 15, extract_sig("空调维修师傅路过超市买牛奶", "空调", "牛奶"), alpha, true),
    ];
    let prob_anc = MultiRoomProblem {
        name: "古史16槽".to_string(),
        node_names: (0..16).map(|i| format!("A{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: anc_edges,
        start: 0,
        goal: 3,
    };
    let prob_mod = MultiRoomProblem {
        name: "现代零古词16槽".to_string(),
        node_names: (0..16).map(|i| format!("M{}", i)).collect(),
        contradiction_guards: vec![None; 16],
        edges: mod_edges,
        start: 0,
        goal: 13,
    };
    let mut ds_solver = DualSpeedAlgebraicSolver::new(); // beam = 3!
    let out_anc = ds_solver.solve_problem(&prob_anc, 0.15, 0.35, 5);
    let out_mod = ds_solver.solve_problem(&prob_mod, 0.15, 0.35, 5);
    let mod_prod = mat8_mul(
        &bridge64_to_gl8(&mod_h2, alpha),
        &mat8_mul(&bridge64_to_gl8(&mod_h1, alpha), &bridge64_to_gl8(&mod_h0, alpha)),
    );
    let true_cross_cos = mat8_cos(&mat8_sub_identity(&mod_prod), &ds_solver.shortcuts[0].delta_eq);
    println!(
        "  [维度4逐跳余弦] h0={:+.3}, h1={:+.3}, h2={:+.3} | 合成方程cos={:+.4}",
        cos64(&ds_solver.shortcuts[0].hop_cues[0], &mod_h0),
        cos64(&ds_solver.shortcuts[0].hop_cues[1], &mod_h1),
        cos64(&ds_solver.shortcuts[0].hop_cues[2], &mod_h2),
        true_cross_cos
    );
    println!(
        "  古史慢搜={:?} (峰值={} → 释后={}) | 现代零古词(beam=3): 命中快捷径={:?}, 开128×128={}, 路径={:?}, 跨界方程cos={:+.4}, MACs={} (较稠密省 {:.0}×)",
        out_anc.path,
        out_anc.peak_scratch_floats,
        out_anc.live_scratch_floats_after,
        out_mod.used_fast_shortcut,
        out_mod.escalated_to_scratchpad,
        out_mod.path,
        true_cross_cos,
        out_mod.total_macs,
        (out_mod.dense_baseline_macs as f64) / (out_mod.total_macs.max(1) as f64)
    );

    // ------------------------------------------------------------------------
    // DIMENSION 5: Held-Out Modern Validation (`CMRC2018 dev` & `C3 dev`) OOV Coverage + JSON Ledger
    // ------------------------------------------------------------------------
    let mut val_short_sents: Vec<String> = Vec::new();
    for &(rel, split_name) in &[
        ("chinese_open/qg_datasets/cmrc2018_qa.jsonl", "validation"),
        ("chinese_open/qg_datasets/c3_reasoning_qa.jsonl", "validation"),
    ] {
        if let Ok(raw) = fs::read_to_string(data_path(rel)) {
            let mut seen_ctx = FxHashSet::default();
            for ln in raw.lines() {
                let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
                if v["split"].as_str() != Some(split_name) {
                    continue;
                }
                let txt = v["context"].as_str().unwrap_or("").trim();
                if !txt.is_empty() && seen_ctx.insert(txt.to_string()) {
                    for s in split_sentences(txt) {
                        if s.chars().count() <= 45 {
                            val_short_sents.push(s);
                            if val_short_sents.len() >= 1_200 {
                                break;
                            }
                        }
                    }
                    if val_short_sents.len() >= 1_200 {
                        break;
                    }
                }
            }
        }
    }
    let val_tok_lists: Vec<Vec<String>> = val_short_sents
        .par_iter()
        .map(|s| seg.cut_words(s))
        .collect();
    let (mut val_toks, mut val_oov) = (0usize, 0usize);
    for ws in &val_tok_lists {
        for w in ws {
            val_toks += 1;
            if ckpt.word_conv_role.token_id(w).is_none() {
                val_oov += 1;
            }
        }
    }
    let modern_val_oov_pct = 100.0 * (val_oov as f64) / (val_toks.max(1) as f64);
    println!(
        "\n  [维度 5 · 现代未见验证集覆盖] CMRC+C3 验证集词覆盖率={:.2}% (OOV 仅 {:.2}%, {}/{}) | 评测总耗时={:.1}s",
        100.0 - modern_val_oov_pct,
        modern_val_oov_pct,
        val_oov,
        val_toks,
        t_eval.elapsed().as_secs_f64()
    );

    // ------------------------------------------------------------------------
    // DIMENSION 6: Unified Live `HermitCrabV2::from_checkpoint` End-to-End Closed-Loop Audit
    // ------------------------------------------------------------------------
    println!("\n  ==================== [维度 6 · 整机 HermitCrabV2::from_checkpoint 端到端闭环实战体检] ====================");
    let mut live = HermitCrabV2::from_checkpoint(ckpt.clone());
    if let Some(h5) = hippo_512_loaded {
        live.attach_hippo_512(h5);
    }
    // Feed 40 unseen clean Commonsense entries + hold out 20 unmemorized mystery traps
    let mut valid_baike: Vec<(String, String)> = Vec::new();
    let clean_cs_gz = workspace_root()
        .join("checkpoints/v2_hippo_512_grad_v3/clean_commonsense_valid_300.tsv.gz");
    if clean_cs_gz.exists() {
        if let Ok(out) = std::process::Command::new("gzip")
            .args(["-dc", clean_cs_gz.to_str().unwrap()])
            .output()
        {
            if out.status.success() {
                if let Ok(txt) = String::from_utf8(out.stdout) {
                    let all_p: Vec<(String, String)> = txt
                        .lines()
                        .filter_map(|ln| {
                            let mut it = ln.split('\t');
                            Some((it.next()?.to_string(), it.next()?.to_string()))
                        })
                        .collect();
                    for p in all_p.iter().take(40) {
                        valid_baike.push(p.clone());
                    }
                    for p in all_p.iter().skip(200).take(20) {
                        valid_baike.push(p.clone());
                    }
                }
            }
        }
    }
    if valid_baike.is_empty() {
        let mut seen_va = FxHashSet::default();
        if let Ok(f) = File::open(data_path("chinese_open/baike_qa2019/baike_qa_valid.json")) {
            for ln in BufReader::new(f).lines().flatten() {
                if valid_baike.len() >= 60 {
                    break;
                }
                let Ok(v) = serde_json::from_str::<Value>(&ln) else { continue };
                let q = v["title"].as_str().unwrap_or("").trim();
                let a_full = v["answer"].as_str().unwrap_or("").trim();
                let qn = strip_zh(q).chars().count();
                if !(6..=26).contains(&qn) || is_forum_noise(q) || is_forum_noise(a_full) {
                    continue;
                }
                if let Some(a) = Hippocampus::split_natural_clauses(a_full).into_iter().find(|c| {
                    let n = strip_zh(c).chars().count();
                    (10..=36).contains(&n)
                }) {
                    if seen_va.insert(a.clone()) {
                        valid_baike.push((q.to_string(), a));
                    }
                }
            }
        }
    }
    let mem_n = valid_baike.len().min(40);
    for (idx, (_, a)) in valid_baike.iter().take(mem_n).enumerate() {
        live.memorize_verbatim_episode(100 + idx, a);
    }
    let mut baike_hit = 0usize;
    for (q, a) in valid_baike.iter().take(mem_n) {
        let out = live.answer_question(q, 3);
        if out.kind == QaResolutionKind::HippocampusVerbatim && out.answer == *a {
            baike_hit += 1;
        }
    }
    let trap_slice = if valid_baike.len() > mem_n {
        &valid_baike[mem_n..]
    } else {
        &[]
    };
    let mut trap_abstain = 0usize;
    for (q, _) in trap_slice {
        let out = live.answer_question(q, 3);
        if out.kind == QaResolutionKind::AbstainedEmpty {
            trap_abstain += 1;
        }
    }

    // Role-reversal trap check
    live.learn_paragraph(200, "刘邦封韩信为齐王。周宁封林青为队长。", None);
    let swap1 = live.answer_question("韩信封刘邦为齐王", 3);
    let swap2 = live.answer_question("林青封周宁为队长", 3);
    let swap_ok = usize::from(swap1.kind == QaResolutionKind::OrderConflictRejected)
        + usize::from(swap2.kind == QaResolutionKind::OrderConflictRejected);

    // Cross-paragraph backward `q_gap` recovery via live `learn_paragraph` + `answer_question`
    live.learn_paragraph(300, "上周小李在高原徒步时出现高海拔缺氧。", None);
    live.learn_paragraph(301, "昨天天气不错，小李在公园散步并买了两本书。", None);
    if let Some((_, med_room)) = built_rooms.get(2) {
        live.logic_rooms.push(("临床医疗诊断网".to_string(), med_room.clone()));
    }
    let gap_out = live.answer_question("患者出现呼吸困难，但没有肺部炎症，也没有严重过敏水肿。", 3);
    let gap_ok = gap_out.kind == QaResolutionKind::GapRecoveredFromHippocampus
        && gap_out
            .gap_recovery
            .as_ref()
            .map(|r| r.concept_name.contains("海拔缺氧"))
            .unwrap_or(false);

    println!(
        "  ★ [整机闭环体检] BaikeQA未见记忆召回={}/{} | 未记悬案诚实拒答∅={}/{} | 换位冲突拦截={}/2 | 跨段q_gap伏笔回捞={} ({})",
        baike_hit,
        mem_n,
        trap_abstain,
        trap_slice.len(),
        swap_ok,
        gap_ok,
        gap_out.answer
    );

    // Write structured formal JSON ledger
    let report = json!({
        "run_id": ckpt.run_id,
        "profile": ckpt.profile,
        "hcv2_version": ckpt.version,
        "seed": ckpt.seed,
        "total_sentences_trained": ckpt.total_sentences_trained,
        "wave_boundaries": ckpt.wave_boundaries,
        "vocab_words": ckpt.word_conv_role.vocab_size(),
        "vocab_chars": ckpt.char_conv_role.vocab_size(),
        "frozen_shells": ckpt.role_shells.len(),
        "has_clamped_relay": ckpt.clamped_relay.is_some(),
        "has_hippo_bert": ckpt.hippo_bert.is_some(),
        "audit_0bit_all_ok": audit.all_ok,
        "shiji_zeroshot": {
            "oov_pct": shiji_oov_pct,
            "per_shell": shell_scores.iter().enumerate().map(|(i, s)| json!({
                "shell": i, "rk1b": s.0, "rk2": s.1, "rk3": s.2, "rk4": s.3
            })).collect::<Vec<_>>(),
            "top1_progress": { "rk1b": top1_sc.0, "rk2": top1_sc.1, "rk3": top1_sc.2, "rk4": top1_sc.3, "avg_shells": top1_sc.4 },
            "adaptive_sparse": { "rk1b": adapt_sc.0, "rk2": adapt_sc.1, "rk3": adapt_sc.2, "rk4": adapt_sc.3, "avg_shells": adapt_sc.4 },
            "clamped_margin_fused_rk3": clamped_rk3_pct,
        },
        "zero_concept_5domain_logic": {
            "edges_tp": l_tp, "edges_fn": l_fn, "distractors_tn": l_tn, "distractors_fp": l_fp,
            "polarity_ok": pol_ok, "polarity_tot": pol_tot,
            "strict_qa_ok": strict_qa_ok, "strict_qa_tot": qa_suite.len(),
            "counterexamples_ok": ce_ok, "counterexamples_tot": ce_tot,
        },
        "scratchpad_128_beam3_transfer": {
            "fast_hit": out_mod.used_fast_shortcut.is_some(),
            "escalated_to_128": out_mod.escalated_to_scratchpad,
            "cross_eq_cos": true_cross_cos,
            "macs": out_mod.total_macs,
            "live_scratch_after": out_mod.live_scratch_floats_after,
        },
        "live_closed_loop_audit": {
            "baike_verbatim_hit": baike_hit,
            "baike_verbatim_tot": mem_n,
            "mystery_abstain_ok": trap_abstain,
            "mystery_abstain_tot": trap_slice.len(),
            "order_conflict_ok": swap_ok,
            "order_conflict_tot": 2,
            "cross_paragraph_gap_recovery_ok": gap_ok,
        },
        "modern_val_oov_pct": modern_val_oov_pct,
    });
    if let Some(parent) = report_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(report_path, serde_json::to_string_pretty(&report).unwrap()).expect("write eval_report.json");
    println!("  [正式评测台账已落盘] {}", report_path.display());
}

fn main() {
    let builder = std::thread::Builder::new()
        .name("v2-formal-worker".to_string())
        .stack_size(32 * 1024 * 1024);
    let handle = builder
        .spawn(|| {
            let args: Vec<String> = env::args().collect();
            let mut out_dir = workspace_root()
                .join("checkpoints")
                .join("v2_formal")
                .join("run_v2_smoke");
            let mut eval_only: Option<PathBuf> = None;
            let mut hippo_512: Option<PathBuf> = None;
            let mut scope_corpus: Option<PathBuf> = None;
            let mut seed = 20261221u64;
            let mut per_wave = 2_500usize;
            let mut train_mode = V2TrainMode::PureReasoner;
            let mut min_chunks = 2usize;

            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--out-dir" if i + 1 < args.len() => {
                        out_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--eval-only" if i + 1 < args.len() => {
                        eval_only = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--hippo-512" if i + 1 < args.len() => {
                        hippo_512 = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--scope-corpus" if i + 1 < args.len() => {
                        scope_corpus = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--train-mode" if i + 1 < args.len() => {
                        train_mode = match args[i + 1].as_str() {
                            "baseline" => V2TrainMode::Baseline,
                            "v2_clean" => V2TrainMode::V2Clean,
                            "v2_aligned" => V2TrainMode::V2Aligned,
                            "v2_hybrid" => V2TrainMode::V2Hybrid,
                            _ => V2TrainMode::PureReasoner,
                        };
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        seed = args[i + 1].parse().unwrap_or(seed);
                        i += 2;
                    }
                    "--per-wave" if i + 1 < args.len() => {
                        per_wave = args[i + 1].parse().unwrap_or(per_wave);
                        i += 2;
                    }
                    "--min-chunks" if i + 1 < args.len() => {
                        min_chunks = args[i + 1].parse().unwrap_or(min_chunks);
                        i += 2;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }

            let ckpt_path = if let Some(p) = eval_only {
                p
            } else {
                run_formal_training_a100k(
                    &out_dir,
                    seed,
                    per_wave,
                    hippo_512.as_deref(),
                    scope_corpus.as_deref(),
                    train_mode,
                    min_chunks,
                )
            };
            let report_path = out_dir.join("eval_report.json");
            run_formal_eval(&ckpt_path, &report_path, hippo_512.as_deref());
        })
        .expect("spawn 32MB worker thread");
    handle.join().expect("v2 formal worker panicked");
}
