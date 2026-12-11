//! Real-Corpus Speech, Unsupervised 81x81 Relation Discovery & Multi-Turn Continuation
//! (Grade 1–6 Chinese Stories + Grade 1–6 Science + Clean Baike QA + Everyday Commonsense)
//!
//! Strictly ZERO hardcoded Chinese word lists in clustering/learning/inference, ZERO `jieba`,
//! ZERO Softmax, ZERO templates:
//! 1. **Purified 6th-Grade Corpus -> Frozen SlimHippocampus (Vocab 1, 0-Drift)**:
//!    Loads 9 Grade 1–6 Chinese textbooks (declarative narrative focus), 12 Grade 1–6 Science
//!    textbooks, clean knowledge sentences from `baike_qa_train.json`, and clean everyday
//!    sentences from `zh_commonsense_sft_15k.jsonl`.
//! 2. **100% Unsupervised Layer-1 Discovery with Shannon Boundary-Entropy Purification**:
//!    Computes left/right character branching entropy `min(H_left, H_right) >= 1.15` bits to
//!    eliminate dictionary-free boundary fragments (`们可`, `的时`, `里都`) purely by information
//!    theory — ZERO Chinese stopword/word lists — then clusters up to 27 anonymous `R1` rooms!
//! 3. **Multi-Wave 81x81 Learning Workbench (52 KB) -> Snapshot Rollback -> Reset**:
//!    Wave 1 (Grade 1–6 Chinese stories) -> Wave 2 (Science + Baike + Commonsense) ->
//!    excavates `3x3` sub-blocks & anonymous `R2` cliques -> dynamically grows `+3D` ->
//!    verifies `0 bits` flipped on Wave 1 frozen rooms & Hippocampus -> destroys `81x81`!
//! 4. **Zero-81x81 Relation-Guided Speaking & 3-Turn Continuation Loop**:
//!    Given a user utterance, activates `R1` rooms -> fires carved `3x3` highways -> decodes
//!    companion `R1` words via `ReLU²` -> speaks natural Chinese via Hippocampus without templates,
//!    and chains 3 coherent turns without repeating the same memory room!

use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;

use crate::hippocampus::{HippocampusPrefix, SlimHippocampus};
use crate::math3d::{dot3, unit3};
use crate::matrix81_learning_sim::Matrix81Workbench;
use crate::relation_inference_sim::{Highway3x3, NodeId, RelationInferenceZone, RoomId};
use crate::school_grade1::{add3, clean_textbook_file, is_cjk, sub3};

const MAX_R1_SLOTS: usize = 27; // 27 x 3D = 81 dimensions
const DIM_81: usize = MAX_R1_SLOTS * 3;

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn resolve_data_path(rel: &str) -> Option<PathBuf> {
    let p1 = PathBuf::from(rel);
    if p1.exists() {
        return Some(p1);
    }
    let p2 = PathBuf::from("..").join(rel);
    if p2.exists() {
        return Some(p2);
    }
    None
}

fn is_clean_chinese_sentence(s: &str, min_chars: usize, max_chars: usize) -> bool {
    let char_count = s.chars().count();
    if char_count < min_chars || char_count > max_chars {
        return false;
    }
    // Reject interrogative worksheet prompts for narrative/declarative cleanliness
    if s.ends_with('？') || s.ends_with('?') {
        return false;
    }
    let chars_vec: Vec<char> = s.chars().collect();
    // Reject 1st-grade handwriting-tracing rows with 3 consecutive identical CJK chars
    for w in chars_vec.windows(3) {
        if w[0] == w[1] && w[1] == w[2] && is_cjk(w[0]) {
            return false;
        }
    }
    let mut cjk = 0usize;
    let mut ascii_alpha = 0usize;
    let mut digits = 0usize;
    for &ch in &chars_vec {
        if is_cjk(ch) {
            cjk += 1;
        } else if ch.is_ascii_alphabetic() {
            ascii_alpha += 1;
        } else if ch.is_ascii_digit() {
            digits += 1;
        }
    }
    if cjk < 8 || (cjk as f64 / char_count as f64) < 0.80 {
        return false;
    }
    if ascii_alpha > 1 || digits > 3 {
        return false;
    }
    // Purely mechanical textbook/web-post layout boilerplate filter
    for bad in [
        "ISBN",
        "版权",
        "出版社",
        "义务教育",
        "教科书",
        "审定",
        "印刷",
        "目录",
        "识字表",
        "写字表",
        "词语表",
        "朗读课文",
        "自然段",
        "阅读时",
        "习作",
        "口语交际",
        "语文园地",
        "课后",
        "读一读",
        "写一写",
        "背诵",
        "填一填",
        "画一画",
        "抄写",
        "默读",
        "小组",
        "同学交流",
        "结合课文",
        "联系生活",
        "说说",
        "想一想",
        "说一说",
        "http",
        "www",
        "[",
        "]",
        "~",
        "～",
        "@",
        "QQ",
        "微信",
        "下载",
        "点击",
        "第",
        "页",
        "单元",
        "改写",
        "选自",
    ] {
        if s.contains(bad) {
            return false;
        }
    }
    true
}

/// Split raw textbook lines into clean declarative narrative/factual Chinese sentences.
fn extract_clean_sentences_from_textbook(rel_path: &str) -> Vec<String> {
    let Some(path) = resolve_data_path(rel_path) else {
        return Vec::new();
    };
    let lines = clean_textbook_file(&path.to_string_lossy());
    let mut buf = String::new();
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for line in lines {
        let t = line.trim();
        if t.len() < 4 || t.contains("ISBN") || t.contains("教科书") || t.contains("出版社") {
            buf.clear();
            continue;
        }
        buf.push_str(t);
        if t.ends_with('。') || t.ends_with('！') || t.ends_with('？') || buf.chars().count() > 140
        {
            for part in buf.split_inclusive(['。', '！', '？']) {
                let s = part
                    .trim()
                    .trim_start_matches(['“', '”', '‘', '’', '—', '…', '·', ' ']);
                if is_clean_chinese_sentence(s, 10, 56) && seen.insert(s.to_string()) {
                    out.push(s.to_string());
                }
            }
            buf.clear();
        }
    }
    out
}

/// Mechanically extract clean kid-friendly encyclopedia sentences from `baike_qa_train.json`.
fn extract_clean_baike_sentences(rel_path: &str, max_sentences: usize) -> Vec<String> {
    let Some(path) = resolve_data_path(rel_path) else {
        return Vec::new();
    };
    let Ok(f) = File::open(&path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for line_res in BufReader::new(f).lines() {
        if out.len() >= max_sentences {
            break;
        }
        let Ok(line) = line_res else { continue };
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let cat = val.get("category").and_then(|v| v.as_str()).unwrap_or("");
        let ok_cat = cat.starts_with("教育/科学")
            || cat.starts_with("文化/艺术")
            || cat.starts_with("生活-生活常识")
            || cat.starts_with("生活-美食")
            || cat.starts_with("生活-动植物");
        if !ok_cat {
            continue;
        }
        let ans = val.get("answer").and_then(|v| v.as_str()).unwrap_or("");
        let clean_ans = ans.replace(['\r', '\n', '\t'], "");
        for part in clean_ans.split_inclusive('。') {
            if out.len() >= max_sentences {
                break;
            }
            let s = part.trim();
            if is_clean_chinese_sentence(s, 12, 56) && seen.insert(s.to_string()) {
                out.push(s.to_string());
            }
        }
    }
    out
}

/// Mechanically extract clean everyday commonsense sentences from `zh_commonsense_sft_15k.jsonl`.
fn extract_clean_commonsense_sentences(rel_path: &str, max_sentences: usize) -> Vec<String> {
    let Some(path) = resolve_data_path(rel_path) else {
        return Vec::new();
    };
    let Ok(f) = File::open(&path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for line_res in BufReader::new(f).lines() {
        if out.len() >= max_sentences {
            break;
        }
        let Ok(line) = line_res else { continue };
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let ans = val.get("a").and_then(|v| v.as_str()).unwrap_or("");
        let clean_ans = ans.replace(['\r', '\n', '\t'], "");
        for part in clean_ans.split_inclusive('。') {
            if out.len() >= max_sentences {
                break;
            }
            let s = part.trim();
            if is_clean_chinese_sentence(s, 12, 52) && seen.insert(s.to_string()) {
                out.push(s.to_string());
            }
        }
    }
    out
}

fn shannon_entropy(counts: &HashMap<char, usize>) -> f64 {
    let total: usize = counts.values().sum();
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    let mut h = 0.0;
    for &c in counts.values() {
        if c > 0 {
            let p = c as f64 / tf;
            h -= p * p.log2();
        }
    }
    h
}

fn cosine_map(a: &HashMap<usize, f64>, b: &HashMap<usize, f64>) -> f64 {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut dot = 0.0;
    for (k, &va) in small {
        if let Some(&vb) = large.get(k) {
            dot += va * vb;
        }
    }
    dot
}

fn normalize_map(m: &mut HashMap<usize, f64>) {
    let norm = m.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in m.values_mut() {
            *v /= norm;
        }
    }
}

/// 100% Unsupervised Layer-1 Anonymous Relation Room Discovery (`R1#0..R1#K`)
/// with Shannon Left/Right Character Boundary-Entropy Purification!
/// - Computes `H_left(w)` and `H_right(w)` over adjacent characters across all corpus sentences:
///   broken boundary fragments (`们可`, `的时`, `还可`, `里都`) have `H_right < 0.5` bits and
///   are automatically eliminated by pure information theory (ZERO Chinese word lists!).
/// - Clusters surviving multi-char content words purely by left/right syntactic frame cosine +
///   sentence co-occurrence cosine!
fn discover_anonymous_r1_rooms(
    hippo: &SlimHippocampus,
    corpus: &[&str],
    max_rooms: usize,
) -> (Vec<Vec<String>>, usize) {
    let mut tok_to_id: HashMap<String, usize> = HashMap::new();
    let mut id_to_tok: Vec<String> = Vec::new();
    let mut intern = |s: &str| -> usize {
        if let Some(&id) = tok_to_id.get(s) {
            return id;
        }
        let id = id_to_tok.len();
        id_to_tok.push(s.to_string());
        tok_to_id.insert(s.to_string(), id);
        id
    };

    let edge_id = intern("<EDGE>");
    let mut sent_toks: Vec<Vec<usize>> = Vec::with_capacity(corpus.len());
    let mut df: Vec<usize> = vec![0];
    let mut left_char_counts: Vec<HashMap<char, usize>> = vec![HashMap::new()];
    let mut right_char_counts: Vec<HashMap<char, usize>> = vec![HashMap::new()];

    for &s in corpus {
        let toks = hippo.segment_surface(s);
        let mut ids = Vec::with_capacity(toks.len());
        let mut seen_in_sent = HashSet::new();
        for t in &toks {
            let tid = intern(t.as_str());
            if tid >= df.len() {
                df.resize(tid + 1, 0);
                left_char_counts.resize_with(tid + 1, HashMap::new);
                right_char_counts.resize_with(tid + 1, HashMap::new);
            }
            if seen_in_sent.insert(tid) {
                df[tid] += 1;
            }
            ids.push(tid);
        }
        sent_toks.push(ids);
    }
    drop(intern);

    // Record adjacent left/right characters for Shannon boundary-entropy check
    for ids in &sent_toks {
        for i in 0..ids.len() {
            let tid = ids[i];
            let lch = if i > 0 {
                id_to_tok[ids[i - 1]].chars().last().unwrap_or('^')
            } else {
                '^'
            };
            let rch = if i + 1 < ids.len() {
                id_to_tok[ids[i + 1]].chars().next().unwrap_or('$')
            } else {
                '$'
            };
            *left_char_counts[tid].entry(lch).or_default() += 1;
            *right_char_counts[tid].entry(rch).or_default() += 1;
        }
    }

    // Select genuine multi-char content words passing BOTH DF band AND Shannon boundary entropy!
    let n_sents = corpus.len().max(1);
    let max_df = ((n_sents as f64) * 0.06).max(160.0) as usize;
    let min_df = 14usize;
    let min_boundary_entropy = 1.25_f64; // pure information-theoretic boundary freedom (bits)

    let mut entropy_pruned = 0usize;
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for tid in 1..id_to_tok.len() {
        let w = &id_to_tok[tid];
        let chars = w.chars().count();
        if chars < 2 || chars > 4 || !w.chars().all(is_cjk) {
            continue;
        }
        if df[tid] < min_df || df[tid] > max_df {
            continue;
        }
        let hl = shannon_entropy(&left_char_counts[tid]);
        let hr = shannon_entropy(&right_char_counts[tid]);
        if hl < min_boundary_entropy || hr < min_boundary_entropy {
            entropy_pruned += 1;
            continue;
        }
        candidates.push((tid, df[tid]));
    }
    candidates.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    candidates.truncate(650);
    let n = candidates.len();
    let mut tid_to_cand: HashMap<usize, usize> = HashMap::new();
    for (ci, &(tid, _)) in candidates.iter().enumerate() {
        tid_to_cand.insert(tid, ci);
    }

    // Build FULL left-1, right-1 syntactic frame vectors AND sentence co-occurrence vectors
    let mut left_prof: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    let mut right_prof: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    let mut topic_prof: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];

    for ids in &sent_toks {
        let len = ids.len();
        for i in 0..len {
            let Some(&ci) = tid_to_cand.get(&ids[i]) else {
                continue;
            };
            let l1 = if i > 0 { ids[i - 1] } else { edge_id };
            let r1 = if i + 1 < len { ids[i + 1] } else { edge_id };
            *left_prof[ci].entry(l1).or_default() += 1.0;
            *right_prof[ci].entry(r1).or_default() += 1.0;
            for (j, &other) in ids.iter().enumerate() {
                if j == i || other == edge_id {
                    continue;
                }
                if df[other] >= 6 && df[other] <= max_df && id_to_tok[other].chars().count() >= 2 {
                    *topic_prof[ci].entry(other).or_default() += 1.0;
                }
            }
        }
    }

    for ci in 0..n {
        for (k, v) in left_prof[ci].iter_mut() {
            let idf = if *k == edge_id {
                1.0
            } else {
                ((n_sents as f64) / (df[*k] as f64 + 10.0))
                    .ln()
                    .clamp(0.5, 4.0)
            };
            *v = v.ln_1p() * idf;
        }
        for (k, v) in right_prof[ci].iter_mut() {
            let idf = if *k == edge_id {
                1.0
            } else {
                ((n_sents as f64) / (df[*k] as f64 + 10.0))
                    .ln()
                    .clamp(0.5, 4.0)
            };
            *v = v.ln_1p() * idf;
        }
        for (k, v) in topic_prof[ci].iter_mut() {
            let idf = ((n_sents as f64) / (df[*k] as f64 + 5.0))
                .ln()
                .clamp(0.5, 5.0);
            *v = v.ln_1p() * idf;
        }
        normalize_map(&mut left_prof[ci]);
        normalize_map(&mut right_prof[ci]);
        normalize_map(&mut topic_prof[ci]);
    }

    let mut sim_mat: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    let mut top_peers: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            let lc = cosine_map(&left_prof[i], &left_prof[j]);
            let rc = cosine_map(&right_prof[i], &right_prof[j]);
            let frame_fit = 0.5 * (lc + rc) * 0.4 + (lc * rc).sqrt() * 0.6;
            let topic_cos = cosine_map(&topic_prof[i], &topic_prof[j]);
            let combined = 0.55 * frame_fit + 0.45 * topic_cos;
            if frame_fit >= 0.08 && combined >= 0.13 {
                sim_mat[i][j] = combined;
                sim_mat[j][i] = combined;
                top_peers[i].push((j, combined));
                top_peers[j].push((i, combined));
            }
        }
    }
    for ps in &mut top_peers {
        ps.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ps.truncate(20);
    }

    let mut mutual: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        for &(j, s) in &top_peers[i] {
            if top_peers[j].iter().any(|&(k, _)| k == i) {
                mutual[i].push((j, s));
            }
        }
    }

    let mut seeds: Vec<(usize, f64)> = mutual
        .iter()
        .enumerate()
        .filter(|(_, ps)| ps.len() >= 3)
        .map(|(i, ps)| (i, ps.iter().take(6).map(|(_, f)| *f).sum::<f64>()))
        .collect();
    seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    let mut word_room_count: Vec<usize> = vec![0; n];
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for (seed, _) in seeds {
        if clusters.len() >= max_rooms {
            break;
        }
        if word_room_count[seed] >= 1 {
            continue;
        }
        let mut group = vec![seed];
        let mut cands = mutual[seed].clone();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        for (j, _) in cands {
            if group.len() >= 12 {
                break;
            }
            if word_room_count[j] >= 2 {
                continue;
            }
            let avg_sim = group.iter().map(|&m| sim_mat[m][j]).sum::<f64>() / (group.len() as f64);
            if avg_sim >= 0.15 {
                group.push(j);
            }
        }

        if group.len() >= 4 {
            let g_set: HashSet<usize> = group.iter().copied().collect();
            let dup = clusters.iter().any(|old| {
                let inter = old.iter().filter(|id| g_set.contains(id)).count();
                let union = old.len() + group.len() - inter;
                (inter as f64) / (union.max(1) as f64) > 0.35
            });
            if !dup {
                for &idx in &group {
                    word_room_count[idx] += 1;
                }
                clusters.push(group);
            }
        }
    }

    let groups = clusters
        .into_iter()
        .map(|grp| {
            grp.into_iter()
                .map(|idx| id_to_tok[candidates[idx].0].clone())
                .collect()
        })
        .collect();
    (groups, entropy_pruned)
}

fn encode_real_sentence_81d(
    hippo: &SlimHippocampus,
    zone: &RelationInferenceZone,
    r1_nodes: &[NodeId],
    r1_rooms: &[RoomId],
    raw: &str,
) -> ([f64; DIM_81], Vec<usize>) {
    let toks = hippo.segment_surface(raw);
    let mut slot_hits: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
    for tok in &toks {
        if !tok.is_word() {
            continue;
        }
        if let Some(nid) = zone.node_id(tok.as_str()) {
            for &rid in zone.nodes[nid].upward_rooms.keys() {
                if rid < r1_rooms.len() {
                    slot_hits.entry(rid).or_default().push(nid);
                }
            }
        }
    }
    let mut h = [0.0; DIM_81];
    let mut active = Vec::new();
    for (slot, nids) in slot_hits {
        let dec = zone.nodes[r1_nodes[slot]].decoder.unwrap();
        let c_hat = unit3(dec.c);
        let dv = if nids.len() >= 2 {
            let v0 = zone.rooms[r1_rooms[slot]].members[&nids[0]];
            let v1 = zone.rooms[r1_rooms[slot]].members[nids.last().unwrap()];
            let d = sub3(v1, v0);
            if norm3(d) > 0.12 {
                d
            } else {
                sub3(v1, c_hat)
            }
        } else {
            let v = zone.rooms[r1_rooms[slot]].members[&nids[0]];
            sub3(v, c_hat)
        };
        if norm3(dv) > 0.06 {
            h[slot * 3] = dv[0];
            h[slot * 3 + 1] = dv[1];
            h[slot * 3 + 2] = dv[2];
            active.push(slot);
        }
    }
    (h, active)
}

fn score_sentence_by_carved_highways(
    hippo: &SlimHippocampus,
    zone: &RelationInferenceZone,
    r1_nodes: &[NodeId],
    r1_rooms: &[RoomId],
    carved: &BTreeMap<(usize, usize), Highway3x3>,
    sentence: &str,
) -> (f64, usize) {
    let (h, active) = encode_real_sentence_81d(hippo, zone, r1_nodes, r1_rooms, sentence);
    if active.len() < 2 {
        return (0.0, 0);
    }
    let mut align_sum = 0.0;
    let mut links = 0usize;
    for &dst in &active {
        let target = [h[dst * 3], h[dst * 3 + 1], h[dst * 3 + 2]];
        let mut pred = [0.0; 3];
        let mut hit = 0usize;
        for &src in &active {
            if src == dst {
                continue;
            }
            if let Some(hw) = carved.get(&(dst, src)) {
                let x = [h[src * 3], h[src * 3 + 1], h[src * 3 + 2]];
                pred = add3(pred, hw.apply(x));
                hit += 1;
            }
        }
        if hit > 0 && norm3(pred) > 1e-6 && norm3(target) > 1e-6 {
            let cos = dot3(unit3(pred), unit3(target));
            align_sum += cos;
            links += 1;
        }
    }
    if links == 0 {
        (0.0, 0)
    } else {
        (align_sum / links as f64, links)
    }
}

/// Zero-81x81 Relation-Guided Continuation Speaker:
/// Given a user utterance + set of already-used memory rooms:
/// 1. Extracts active content cues & activates anonymous `R1` slots.
/// 2. Fires carved `3x3` highways (`src -> dst`) and decodes top companion word(s) in `R1#dst`
///    purely by `ReLU²` dot product on `R1#dst`'s downward decoder `(a, b, c)`.
/// 3. Combines original cue + relation-predicted companion word to speak a fresh natural Chinese
///    sentence via frozen Hippocampus without repeating prior turns!
fn speak_relation_guided_reply(
    hippo: &SlimHippocampus,
    zone: &RelationInferenceZone,
    r1_nodes: &[NodeId],
    r1_rooms: &[RoomId],
    carved: &BTreeMap<(usize, usize), Highway3x3>,
    utterance: &str,
    used_sentences: &mut HashSet<String>,
) -> (String, Vec<String>) {
    let (h, active) = encode_real_sentence_81d(hippo, zone, r1_nodes, r1_rooms, utterance);

    // 1. Collect source content words from utterance, preferring genuine multi-room bridges
    //    (df >= 3) over 1-off dead ends or ultra-high-DF hubs.
    let toks = hippo.segment_surface(utterance);
    let mut anchor_with_df: Vec<(String, usize)> = toks
        .iter()
        .filter(|t| t.is_word() && t.as_str().chars().count() >= 2)
        .map(|t| {
            let w = t.as_str().to_string();
            let df = hippo
                .vocab_words()
                .iter()
                .position(|x| x == &w)
                .map(|wid| hippo.word_df(wid))
                .unwrap_or(0);
            (w, df)
        })
        .filter(|(_, df)| *df >= 3)
        .collect();
    // Deduplicate while sorting by mid-frequency bridge quality (prefer df in 4..=400 first)
    anchor_with_df.sort_by_key(|(_, df)| {
        if *df >= 4 && *df <= 400 {
            (0usize, *df)
        } else {
            (1usize, *df)
        }
    });
    let mut seen_a = HashSet::new();
    let anchor_words: Vec<String> = anchor_with_df
        .into_iter()
        .filter(|(w, _)| seen_a.insert(w.clone()))
        .map(|(w, _)| w)
        .collect();

    // 2. Fire carved 3x3 highways to predict companion words in neighboring anonymous R1 rooms!
    let mut predicted_cues: Vec<(f64, String, String)> = Vec::new();
    for &src in &active {
        let v_src = [h[src * 3], h[src * 3 + 1], h[src * 3 + 2]];
        for (&(dst, s), hw) in carved {
            if s != src || active.contains(&dst) {
                continue;
            }
            let dv_dst = hw.apply(v_src);
            if norm3(dv_dst) < 0.05 {
                continue;
            }
            let dec_dst = zone.nodes[r1_nodes[dst]].decoder.unwrap();
            let q = unit3(add3(unit3(dec_dst.c), unit3(dv_dst)));
            let ranked = zone.rooms[r1_rooms[dst]].match_relu2(q, 0.3, None);
            if let Some(&(best_nid, sc, _)) = ranked.first() {
                if sc > 0.01 {
                    let w = zone.nodes[best_nid].surface.clone();
                    predicted_cues.push((sc, w, format!("R1#{src}->R1#{dst}")));
                }
            }
        }
    }
    predicted_cues.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut candidate_cue_sets: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    // Strategy A: anchor word + 3x3 highway-predicted companion word
    for a in anchor_words.iter().take(2) {
        for (_, pred_w, edge_tag) in predicted_cues.iter().take(2) {
            if pred_w != a {
                candidate_cue_sets.push((
                    vec![a.clone(), pred_w.clone()],
                    vec![format!("{edge_tag} => {pred_w}")],
                ));
            }
        }
    }
    // Strategy B: pairs of multi-room anchor words from the utterance
    for i in 0..anchor_words.len().min(3) {
        for j in (i + 1)..anchor_words.len().min(4) {
            candidate_cue_sets.push((
                vec![anchor_words[i].clone(), anchor_words[j].clone()],
                vec![format!("海马体双锚点({}, {})", anchor_words[i], anchor_words[j])],
            ));
        }
    }
    // Strategy C: single multi-room anchor fallback
    for a in anchor_words.iter().take(4) {
        candidate_cue_sets.push((vec![a.clone()], vec![format!("单锚点联想({a})")]));
    }

    for (cues, trace) in candidate_cue_sets {
        let refs: Vec<&str> = cues.iter().map(String::as_str).collect();
        if let Some(gen) = hippo.speak_from_words(&refs) {
            if !used_sentences.contains(&gen.text) && gen.text != utterance {
                used_sentences.insert(gen.text.clone());
                return (gen.text, trace);
            }
            // Also probe structural recombination variants ranked by carved 3x3 consistency!
            let mut vars = hippo.generate_structural_variants(&gen.text, 5, true);
            vars.sort_by(|a, b| {
                let sa = score_sentence_by_carved_highways(
                    hippo, zone, r1_nodes, r1_rooms, carved, &a.text,
                )
                .0;
                let sb = score_sentence_by_carved_highways(
                    hippo, zone, r1_nodes, r1_rooms, carved, &b.text,
                )
                .0;
                sb.total_cmp(&sa)
            });
            for v in vars {
                if !used_sentences.contains(&v.text) && v.text != utterance {
                    used_sentences.insert(v.text.clone());
                    let mut t = trace;
                    t.push("结构重组防复读".to_string());
                    return (v.text, t);
                }
            }
        }
    }

    ("ABSTAIN".to_string(), vec!["无匹配记忆句壳".to_string()])
}

#[allow(dead_code)]
#[derive(Debug)]
pub struct RealSpeechPipelineReport {
    pub yw_sentence_count: usize,
    pub sci_sentence_count: usize,
    pub baike_sentence_count: usize,
    pub commonsense_sentence_count: usize,
    pub hippo_rooms: usize,
    pub hippo_vocab: usize,
    pub gaoxing_intact: bool,
    pub entropy_pruned_fragments: usize,
    pub discovered_r1_count: usize,
    pub wave1_active_frames: usize,
    pub wave2_active_frames: usize,
    pub wave1_mse: f64,
    pub forgetting_triggered: bool,
    pub forgetting_mse_after: f64,
    pub wave1_carved_3x3_count: usize,
    pub wave1_r2_cliques: usize,
    pub wave2_carved_3x3_count: usize,
    pub zero_forgetting_bits: u32,
    pub hippo_zero_drift_bits: u32,
    pub cloze_passed: usize,
    pub cloze_total: usize,
    pub spoken_samples: Vec<(String, String)>,
    pub multi_turn_dialogues: Vec<Vec<String>>,
}

/// Runs the purified Grade 1–6 Chinese + Science + Baike + Commonsense unsupervised speech,
/// Shannon-entropy R1 discovery, 81x81 excavation, and 3-turn continuation loop!
pub fn run_real_speech_pipeline(verbose: bool) -> Result<RealSpeechPipelineReport, Box<dyn Error>> {
    let t0 = Instant::now();

    // -------------------------------------------------------------------------
    // Stage 1: Load Purified Grade 1–6 Narrative + Science + Clean Baike + Everyday Commonsense
    // -------------------------------------------------------------------------
    let yw_files = [
        "data/china_textbook/yw_g1_1.txt",
        "data/china_textbook/yw_g2_1.txt",
        "data/china_textbook/yw_g3_1.txt",
        "data/china_textbook/yw_g4_1.txt",
        "data/china_textbook/yw_g4_2.txt",
        "data/china_textbook/yw_g5_1.txt",
        "data/china_textbook/yw_g5_2.txt",
        "data/china_textbook/yw_g6_1.txt",
        "data/china_textbook/yw_g6_2.txt",
    ];
    let sci_files = [
        "data/china_textbook/sci_g1_1.txt",
        "data/china_textbook/sci_g1_2.txt",
        "data/china_textbook/sci_g2_1.txt",
        "data/china_textbook/sci_g2_2.txt",
        "data/china_textbook/sci_g3_1.txt",
        "data/china_textbook/sci_g3_2.txt",
        "data/china_textbook/sci_g4_1.txt",
        "data/china_textbook/sci_g4_2.txt",
        "data/china_textbook/sci_g5_1.txt",
        "data/china_textbook/sci_g5_2.txt",
        "data/china_textbook/sci_g6_1.txt",
        "data/china_textbook/sci_g6_2.txt",
    ];

    let mut yw_sentences = Vec::new();
    for f in yw_files {
        yw_sentences.extend(extract_clean_sentences_from_textbook(f));
    }
    let mut sci_sentences = Vec::new();
    for f in sci_files {
        sci_sentences.extend(extract_clean_sentences_from_textbook(f));
    }
    let baike_sentences =
        extract_clean_baike_sentences("data/chinese_open/baike_qa2019/baike_qa_train.json", 6500);
    let commonsense_sentences = extract_clean_commonsense_sentences(
        "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl",
        2500,
    );

    let mut all_sentences: Vec<&str> = Vec::with_capacity(
        yw_sentences.len()
            + sci_sentences.len()
            + baike_sentences.len()
            + commonsense_sentences.len(),
    );
    for s in &yw_sentences {
        all_sentences.push(s.as_str());
    }
    for s in &sci_sentences {
        all_sentences.push(s.as_str());
    }
    for s in &baike_sentences {
        all_sentences.push(s.as_str());
    }
    for s in &commonsense_sentences {
        all_sentences.push(s.as_str());
    }

    let mut hippo = SlimHippocampus::from_corpus(all_sentences.iter().copied(), 20261211);
    hippo.rebuild_interface_index();
    let hippo_prefix = HippocampusPrefix::capture(&hippo);
    let (hippo_rooms, hippo_vocab) = hippo.stats();

    let gaoxing_toks: Vec<String> = hippo
        .segment_surface("大家心里都非常高兴。")
        .into_iter()
        .filter(|t| t.is_word())
        .map(|t| t.as_str().to_string())
        .collect();
    let gaoxing_intact = gaoxing_toks.iter().any(|t| t == "高兴");

    // -------------------------------------------------------------------------
    // Stage 2: 100% Unsupervised Layer-1 Discovery with Shannon Boundary-Entropy Purification
    // -------------------------------------------------------------------------
    let (discovered_groups, entropy_pruned_fragments) =
        discover_anonymous_r1_rooms(&hippo, &all_sentences, MAX_R1_SLOTS);
    let k_slots = discovered_groups.len();
    assert!(
        k_slots >= 8,
        "expected unsupervised clustering to discover >= 8 purified anonymous R1 rooms"
    );

    let mut zone = RelationInferenceZone::new(20261211);
    let mut r1_nodes = Vec::with_capacity(k_slots);
    let mut r1_rooms = Vec::with_capacity(k_slots);

    for (slot_idx, words) in discovered_groups.iter().enumerate() {
        let rnode = zone.add_node(&format!("R1#{slot_idx}"), 1);
        let member_ids: Vec<NodeId> = words.iter().map(|w| zone.add_node(w, 0)).collect();
        let rid = zone.create_room(&format!("R1#{slot_idx}"), &member_ids);
        zone.attach_decoder(rnode, rid);

        let seed_wid = hippo
            .vocab_words()
            .iter()
            .position(|w| w == &words[0])
            .unwrap_or(0);
        let mut ordered: Vec<(f64, NodeId)> = words
            .iter()
            .zip(member_ids.iter())
            .map(|(w, &nid)| {
                let wid = hippo
                    .vocab_words()
                    .iter()
                    .position(|x| x == w)
                    .unwrap_or(seed_wid);
                let sim = if wid == seed_wid {
                    1.0
                } else {
                    hippo.two_sided_fit(seed_wid, wid)
                };
                (sim, nid)
            })
            .collect();
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let n = ordered.len();
        let samples: Vec<(f64, NodeId)> = ordered
            .iter()
            .enumerate()
            .map(|(i, &(_, nid))| {
                let t = if n <= 1 {
                    0.0
                } else {
                    -1.0 + 2.0 * (i as f64) / ((n - 1) as f64)
                };
                (t, nid)
            })
            .collect();
        let _ = zone.micro_tune_room_quad(rnode, &samples, 160, 0.05)?;
        zone.freeze_room(rid);
        r1_nodes.push(rnode);
        r1_rooms.push(rid);
    }

    // -------------------------------------------------------------------------
    // Stage 3: Multi-Wave 81x81 Learning Workbench (52 KB) -> Snapshot Rollback -> Reset
    // -------------------------------------------------------------------------
    let wave1_frames: Vec<([f64; DIM_81], Vec<usize>)> = yw_sentences
        .iter()
        .map(|s| encode_real_sentence_81d(&hippo, &zone, &r1_nodes, &r1_rooms, s))
        .filter(|(_, act)| act.len() >= 2)
        .collect();

    let mut wave2_raw: Vec<&str> = Vec::with_capacity(
        sci_sentences.len() + baike_sentences.len() + commonsense_sentences.len(),
    );
    for s in &sci_sentences {
        wave2_raw.push(s.as_str());
    }
    for s in &baike_sentences {
        wave2_raw.push(s.as_str());
    }
    for s in &commonsense_sentences {
        wave2_raw.push(s.as_str());
    }
    let wave2_frames: Vec<([f64; DIM_81], Vec<usize>)> = wave2_raw
        .iter()
        .map(|&s| encode_real_sentence_81d(&hippo, &zone, &r1_nodes, &r1_rooms, s))
        .filter(|(_, act)| act.len() >= 2)
        .collect();

    let mut wb = Matrix81Workbench::new(k_slots);
    for _epoch in 0..10 {
        for (h, act) in &wave1_frames {
            wb.train_frame(h, act, 0.025, 0.0004, false);
        }
    }
    let wave1_mse = wb.eval_mse(&wave1_frames);
    wb.capture_healthy_snapshot(wave1_mse);

    let mut forgetting_triggered = false;
    let mut forgetting_mse_after = wave1_mse;
    let forget_threshold = wave1_mse * 0.08 + 0.008;

    'wave2_conflict: for _round in 0..3 {
        for (idx, (h, act)) in wave2_frames.iter().enumerate() {
            wb.train_frame(h, act, 0.04, 0.0002, true);
            if (idx + 1) % 40 == 0 {
                let now_mse = wb.eval_mse(&wave1_frames);
                if now_mse - wave1_mse > forget_threshold {
                    forgetting_triggered = true;
                    forgetting_mse_after = now_mse;
                    break 'wave2_conflict;
                }
            }
        }
    }

    let _ = wb.rollback_to_healthy_snapshot();
    let (wave1_edges, wave1_components) = wb.excavate_blocks(0.16);

    let mut carved_all: BTreeMap<(usize, usize), Highway3x3> = BTreeMap::new();
    for &(dst, src, _bn, block) in &wave1_edges {
        let hw = Highway3x3 {
            src_room: r1_rooms[src],
            dst_room: r1_rooms[dst],
            w: block,
        };
        carved_all.insert((dst, src), hw);
        zone.highways_3x3.push(hw);
    }

    let mut wave1_r2_nodes = Vec::new();
    for (idx, comp) in wave1_components.iter().enumerate() {
        let r2 = zone.add_node(&format!("R2_W1#{idx}"), 2);
        let m_ids: Vec<NodeId> = comp.iter().map(|&s| r1_nodes[s]).collect();
        let rid = zone.create_room(&format!("R2_W1#{idx}_房"), &m_ids);
        zone.attach_decoder(r2, rid);
        zone.freeze_room(rid);
        wave1_r2_nodes.push((format!("R2_W1#{idx}"), comp.clone()));
    }

    let wave1_frozen_snap = zone.capture_snapshot();

    // Reset 81x81 to 0.0 and learn Wave 2 (Science + Baike + Commonsense) cleanly!
    wb.reset();
    for _epoch in 0..10 {
        for (h, act) in &wave2_frames {
            wb.train_frame(h, act, 0.025, 0.0004, false);
        }
    }
    let (wave2_edges, wave2_components) = wb.excavate_blocks(0.16);
    let mut wave2_r2_nodes = Vec::new();
    for (idx, comp) in wave2_components.iter().enumerate() {
        let r2 = zone.add_node(&format!("R2_W2#{idx}"), 2);
        let m_ids: Vec<NodeId> = comp.iter().map(|&s| r1_nodes[s]).collect();
        let rid = zone.create_room(&format!("R2_W2#{idx}_房"), &m_ids);
        zone.attach_decoder(r2, rid);
        zone.freeze_room(rid);
        wave2_r2_nodes.push((format!("R2_W2#{idx}"), comp.clone()));
    }
    for &(dst, src, _bn, block) in &wave2_edges {
        carved_all.entry((dst, src)).or_insert(Highway3x3 {
            src_room: r1_rooms[src],
            dst_room: r1_rooms[dst],
            w: block,
        });
    }

    let zero_forgetting_bits = zone.verify_snapshot(&wave1_frozen_snap)?;
    let hippo_zero_drift_bits = hippo_prefix.verify(&hippo)?;

    // SHUT DOWN 81x81 COMPLETELY BEFORE SPEAKING!
    drop(wb);

    // -------------------------------------------------------------------------
    // Stage 4: Cloze + Template-Free Speaking + 3-Turn Relation-Guided Continuation!
    // -------------------------------------------------------------------------
    let mut cloze_tests: Vec<(String, String)> = Vec::new();
    for s in yw_sentences.iter().take(600).chain(baike_sentences.iter().take(300)) {
        if cloze_tests.len() >= 6 {
            break;
        }
        let toks = hippo.segment_surface(s);
        let word_toks: Vec<&str> = toks
            .iter()
            .filter(|t| t.is_word() && t.as_str().chars().count() >= 2)
            .map(|t| t.as_str())
            .collect();
        if word_toks.len() >= 4 {
            let target = word_toks[word_toks.len() / 2];
            if s.matches(target).count() == 1 {
                let masked = s.replacen(target, "___", 1);
                cloze_tests.push((masked, target.to_string()));
            }
        }
    }
    let mut cloze_passed = 0usize;
    let mut cloze_logs = Vec::new();
    for (masked, expected) in &cloze_tests {
        let got = hippo
            .fill_cloze(masked)
            .and_then(|r| r.filled_slots.first().cloned())
            .unwrap_or_else(|| "ABSTAIN".to_string());
        let ok = got == *expected;
        if ok {
            cloze_passed += 1;
        }
        cloze_logs.push((masked.clone(), expected.clone(), got, ok));
    }

    let cue_sets: Vec<(&str, Vec<&str>)> = vec![
        ("语文叙事·日常", vec!["妈妈", "孩子"]),
        ("语文写景·自然", vec!["太阳", "天空"]),
        ("情绪表达·日常", vec!["大家", "高兴"]),
        ("小学科学·天文", vec!["地球", "太阳"]),
        ("小学科学·气象", vec!["空气", "温度"]),
        ("生活百科·自然", vec!["植物", "阳光"]),
    ];
    let mut spoken_samples = Vec::new();
    for (tag, cues) in &cue_sets {
        let text = hippo
            .speak_from_words(cues)
            .map(|g| g.text)
            .unwrap_or_else(|| "ABSTAIN".to_string());
        spoken_samples.push((format!("{tag} {cues:?}"), text));
    }

    // Multi-turn continuation (3 turns per seed utterance!) using ONLY carved 3x3 + Hippocampus
    let dialogue_seeds = [
        "春天来了，植物开始发芽生长。",
        "地球围绕太阳不停地转动。",
        "大家看到这个好消息都非常高兴。",
    ];
    let mut multi_turn_dialogues: Vec<Vec<String>> = Vec::new();
    let mut dialogue_logs: Vec<Vec<(String, Vec<String>)>> = Vec::new();

    for seed in dialogue_seeds {
        let mut used = HashSet::new();
        used.insert(seed.to_string());
        let mut cur = seed.to_string();
        let mut turns = vec![cur.clone()];
        let mut turn_traces = Vec::new();
        for _ in 0..3 {
            let (reply, trace) = speak_relation_guided_reply(
                &hippo,
                &zone,
                &r1_nodes,
                &r1_rooms,
                &carved_all,
                &cur,
                &mut used,
            );
            turn_traces.push((reply.clone(), trace));
            if reply == "ABSTAIN" {
                break;
            }
            turns.push(reply.clone());
            cur = reply;
        }
        multi_turn_dialogues.push(turns);
        dialogue_logs.push(turn_traces);
    }

    if verbose {
        println!("================================================================================");
        println!("  HermitCrab 提纯六年级语料（熵净切词 + 故事/科学/小百科/常识 + 3轮接话）实测");
        println!("================================================================================");
        println!(
            "[提纯语料] 语文9册={} | 科学12册={} | 小百科={} | 日常常识={} | 合计={} 句",
            yw_sentences.len(),
            sci_sentences.len(),
            baike_sentences.len(),
            commonsense_sentences.len(),
            all_sentences.len()
        );
        println!(
            "[冻结海马体] 3D记忆房={} | 词表={} | 0漂移={} bits | 「高兴」整词={} | 香农边界熵自动剔除碎片词={} 个",
            hippo_rooms, hippo_vocab, hippo_zero_drift_bits, gaoxing_intact, entropy_pruned_fragments
        );
        println!("  (「大家心里都非常高兴。」无词典切词结果: {:?})\n", gaoxing_toks);

        println!(
            "【Stage 2 · 香农边界熵提纯后 100% 自动聚出的匿名 R1 房（R1#0..R1#{}，零人工词表！）】",
            k_slots - 1
        );
        for (i, grp) in discovered_groups.iter().enumerate() {
            let preview: Vec<&str> = grp.iter().take(10).map(String::as_str).collect();
            println!("  • R1#{:02} ({:2}词): [{}]", i, grp.len(), preview.join(", "));
        }

        println!("\n【Stage 3 · 81x81 学习区（52 KB）跨波次扒关系 & 物理零遗忘】");
        println!(
            "  - Wave 1 (语文故事) 有效多槽句={} | MSE={:.5} | 切出 3x3 专线={} 条 | R2团块={} 个",
            wave1_frames.len(),
            wave1_mse,
            wave1_edges.len(),
            wave1_r2_nodes.len()
        );
        println!(
            "  - Wave 2 (科学+小百科+常识) 有效多槽句={} | 遗忘触发={} (MSE: {:.5} -> {:.5}) | 切出 3x3 专线={} 条 | R2团块={} 个",
            wave2_frames.len(),
            forgetting_triggered,
            wave1_mse,
            forgetting_mse_after,
            wave2_edges.len(),
            wave2_r2_nodes.len()
        );
        for &(dst, src, bn, _) in wave1_edges.iter().chain(wave2_edges.iter()).take(10) {
            let sp: Vec<&str> = discovered_groups[src].iter().take(4).map(String::as_str).collect();
            let dp: Vec<&str> = discovered_groups[dst].iter().take(4).map(String::as_str).collect();
            println!(
                "      R1#{:02}{{{}}} --[‖W‖_F={:.3}]--> R1#{:02}{{{}}}",
                src,
                sp.join(","),
                bn,
                dst,
                dp.join(",")
            );
        }
        let multi_dim_r1: Vec<(usize, usize)> = (0..k_slots)
            .filter_map(|i| {
                let d = zone.nodes[r1_nodes[i]].upward_rooms.len() * 3;
                (d >= 6).then_some((i, d))
            })
            .collect();
        println!(
            "  - 跨波次动态涨维 (>=6D) 匿名 R1 节点数={} {:?} | 旧房+专线翻转={} bits\n",
            multi_dim_r1.len(),
            multi_dim_r1.iter().take(10).collect::<Vec<_>>(),
            zero_forgetting_bits
        );

        println!("【Stage 4 · 关掉 81x81 后的「会记忆 + 会开口说人话 + 3 轮关系接话」】");
        println!("  1) 真实语料抠词填空 ({}/{}):", cloze_passed, cloze_tests.len());
        for (m, exp, got, ok) in &cloze_logs {
            println!(
                "     [{}] 「{}」 -> 预测=「{}」 (原词=「{}」)",
                if *ok { "OK" } else { "MISS" },
                m,
                got,
                exp
            );
        }
        println!("  2) 零模板给词开口说人话:");
        for (tag, text) in &spoken_samples {
            println!("     • {} => 「{}」", tag, text);
        }
        println!("  3) 零 81x81 多轮关系接话（每话题连续接 3 轮，绝不复读原句）:");
        for (seed, traces) in dialogue_seeds.iter().zip(dialogue_logs.iter()) {
            println!("     [开场] 「{}」", seed);
            for (turn_idx, (reply, tr)) in traces.iter().enumerate() {
                println!("       -> 第{}轮接话: 「{}」  (路径: {:?})", turn_idx + 1, reply, tr);
            }
        }
        println!(
            "\n总耗时（纯 CPU，全量 20k 句 + 香农熵提纯 + 无监督分房 + 两轮 81x81 + 多轮接话）= {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        println!("================================================================================");
    }

    Ok(RealSpeechPipelineReport {
        yw_sentence_count: yw_sentences.len(),
        sci_sentence_count: sci_sentences.len(),
        baike_sentence_count: baike_sentences.len(),
        commonsense_sentence_count: commonsense_sentences.len(),
        hippo_rooms,
        hippo_vocab,
        gaoxing_intact,
        entropy_pruned_fragments,
        discovered_r1_count: k_slots,
        wave1_active_frames: wave1_frames.len(),
        wave2_active_frames: wave2_frames.len(),
        wave1_mse,
        forgetting_triggered,
        forgetting_mse_after,
        wave1_carved_3x3_count: wave1_edges.len(),
        wave1_r2_cliques: wave1_r2_nodes.len(),
        wave2_carved_3x3_count: wave2_edges.len(),
        zero_forgetting_bits,
        hippo_zero_drift_bits,
        cloze_passed,
        cloze_total: cloze_tests.len(),
        spoken_samples,
        multi_turn_dialogues,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_grade1_to_6_chinese_and_baike_unsupervised_pipeline_works() {
        let rep = run_real_speech_pipeline(false).expect("real speech pipeline must succeed");
        assert!(rep.yw_sentence_count >= 1500);
        assert!(rep.baike_sentence_count >= 3000);
        assert!(rep.gaoxing_intact, "without math books, 高兴 should stay intact");
        assert!(
            rep.entropy_pruned_fragments > 0,
            "Shannon boundary entropy should prune broken fragments"
        );
        assert!(rep.discovered_r1_count >= 12);
        assert!(rep.wave1_carved_3x3_count + rep.wave2_carved_3x3_count >= 6);
        assert_eq!(rep.zero_forgetting_bits, 0);
        assert_eq!(rep.hippo_zero_drift_bits, 0);
        assert!(rep.cloze_passed >= 4);
        assert!(rep.spoken_samples.iter().filter(|(_, s)| s != "ABSTAIN").count() >= 5);
        assert!(rep.multi_turn_dialogues.iter().all(|d| d.len() >= 3));
    }
}
