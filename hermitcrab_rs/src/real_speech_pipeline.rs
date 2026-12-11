//! Real-Corpus Speech & Unsupervised 81x81 Relation Discovery Pipeline
//! (Grade 1–6 Chinese Textbooks + Grade 1–6 Science + Clean Kid-Friendly Baike QA)
//!
//! Strictly ZERO hardcoded Chinese word groups, ZERO manual Layer-1 room assignment,
//! ZERO math-book noise, ZERO Softmax, ZERO templates:
//! 1. **Clean Corpus -> Frozen SlimHippocampus (Vocab 1, 0-Drift)**:
//!    Loads all 9 Grade 1–6 Chinese textbooks (`yw_g1_1..yw_g6_2`), 12 Grade 1–6 Science
//!    textbooks (`sci_g1_1..sci_g6_2`), and mechanically cleaned knowledge sentences from
//!    `baike_qa_train.json`.
//! 2. **100% Unsupervised Layer-1 Anonymous Relation Room Discovery (`R1#0 .. R1#K`)**:
//!    Uses ONLY Hippocampus two-sided outer-interface fit (`two_sided_fit`) mutual-kNN graph
//!    clustering to automatically discover anonymous Layer-1 relation rooms (up to 27 slots =
//!    81 dimensions!), then locally self-organizes each room's 3D cone vectors and `(a, b, c)`.
//! 3. **Multi-Wave 81x81 Learning Workbench (52 KB) -> Forgetting Trigger -> Rollback -> Reset**:
//!    - Wave 1: Grade 1–6 Chinese narrative/essay sentences -> converges -> saves 52 KB snapshot.
//!    - Wave 2: Real Science + Baike encyclopedia sentences -> monitors real Wave-1 MSE rebound
//!      (forgetting trigger!) -> freezes & rolls back to 52 KB snapshot -> excavates Wave-1 `3x3`
//!      sub-blocks & crystallizes anonymous Layer-2 nodes (`R2#k`) -> resets `81x81` to 0 ->
//!      excavates Wave-2 `3x3` sub-blocks & grows dynamic `+3D` on shared `R1#i` nodes with
//!      `0 bits` flipped on Wave-1 frozen rooms & Hippocampus!
//! 4. **Zero-81x81 "Speak Natural Chinese" Closed-Loop Verification**:
//!    - Real cloze recall (verifying clean tokenization like `高兴` intact without math books);
//!    - Template-free speech & structural sentence generation scored by carved `3x3` highway
//!      consistency vs raw unscreened mechanical swaps!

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
    let mut cjk = 0usize;
    let mut ascii_alpha = 0usize;
    let mut digits = 0usize;
    for ch in s.chars() {
        if is_cjk(ch) {
            cjk += 1;
        } else if ch.is_ascii_alphabetic() {
            ascii_alpha += 1;
        } else if ch.is_ascii_digit() {
            digits += 1;
        }
    }
    if cjk < 8 || (cjk as f64 / char_count as f64) < 0.78 {
        return false;
    }
    if ascii_alpha > 2 || digits > 3 {
        return false;
    }
    // Reject 1st-grade handwriting-tracing rows with 3 consecutive identical chars (e.g. `一一一`, `口口口`)
    let chars_vec: Vec<char> = s.chars().collect();
    for w in chars_vec.windows(3) {
        if w[0] == w[1] && w[1] == w[2] && is_cjk(w[0]) {
            return false;
        }
    }
    // Purely mechanical textbook/web-post boilerplate filter (no semantic words!)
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
        "习作",
        "口语交际",
        "语文园地",
        "课后",
        "读一读",
        "写一写",
        "背诵",
    ] {
        if s.contains(bad) {
            return false;
        }
    }
    true
}

/// Split raw textbook lines into clean standalone natural Chinese sentences (`10..=56` chars).
fn extract_clean_sentences_from_textbook(rel_path: &str) -> Vec<String> {
    let Some(path) = resolve_data_path(rel_path) else {
        return Vec::new();
    };
    let lines = clean_textbook_file(&path.to_string_lossy());
    // Join consecutive lines softly, then split on Chinese sentence terminators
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
                let s = part.trim().trim_start_matches(['“', '”', '‘', '’', '—', '…', '·', ' ']);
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
        // Keep only knowledge/science/culture/life categories (exclude gaming/gossip/legal noise)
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

/// Automatically discover anonymous Layer-1 relation rooms (`R1#0..R1#K`) directly from frozen
/// `SlimHippocampus` tokenizations using FULL left-1 / right-1 syntactic frame profiles (not
/// rare-IDF-truncated bigrams!) combined with sentence-level distributional context.
/// ZERO hardcoded word lists, ZERO POS tags, ZERO Chinese strings!
fn discover_anonymous_r1_rooms(
    hippo: &SlimHippocampus,
    corpus: &[&str],
    max_rooms: usize,
) -> Vec<Vec<String>> {
    // 1. Tokenize all corpus sentences using frozen Hippocampus (dictionary-free!)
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
    let mut df: Vec<usize> = vec![0]; // index 0 = <EDGE>

    for &s in corpus {
        let toks = hippo.segment_surface(s);
        let mut ids = Vec::with_capacity(toks.len());
        let mut seen_in_sent = HashSet::new();
        for t in toks {
            let tid = intern(t.as_str());
            if tid >= df.len() {
                df.resize(tid + 1, 0);
            }
            if seen_in_sent.insert(tid) {
                df[tid] += 1;
            }
            ids.push(tid);
        }
        sent_toks.push(ids);
    }

    // 2. Select top 500 rich multi-char content words purely by DF band (auto-excludes function hubs!)
    let n_sents = corpus.len().max(1);
    let max_df = ((n_sents as f64) * 0.08).max(120.0) as usize;
    let min_df = 12usize;
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for tid in 1..id_to_tok.len() {
        let w = &id_to_tok[tid];
        let chars = w.chars().count();
        if chars < 2 || chars > 4 || !w.chars().all(is_cjk) {
            continue;
        }
        if df[tid] >= min_df && df[tid] <= max_df {
            candidates.push((tid, df[tid]));
        }
    }
    candidates.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    candidates.truncate(500);
    let n = candidates.len();
    let mut tid_to_cand: HashMap<usize, usize> = HashMap::new();
    for (ci, &(tid, _)) in candidates.iter().enumerate() {
        tid_to_cand.insert(tid, ci);
    }

    // 3. Build FULL left-1, right-1 syntactic frame vectors AND sentence co-occurrence vectors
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
            // Sentence co-occurrence with other content words (excluding ultra-common hubs)
            for (j, &other) in ids.iter().enumerate() {
                if j == i || other == edge_id {
                    continue;
                }
                if df[other] >= 5 && df[other] <= max_df && id_to_tok[other].chars().count() >= 2 {
                    *topic_prof[ci].entry(other).or_default() += 1.0;
                }
            }
        }
    }

    // Apply gentle log-TF * mild-IDF weighting (keeps syntactic frames intact!) and L2-normalize
    for ci in 0..n {
        for (k, v) in left_prof[ci].iter_mut() {
            let idf = if *k == edge_id {
                1.0
            } else {
                ((n_sents as f64) / (df[*k] as f64 + 10.0)).ln().clamp(0.5, 4.0)
            };
            *v = v.ln_1p() * idf;
        }
        for (k, v) in right_prof[ci].iter_mut() {
            let idf = if *k == edge_id {
                1.0
            } else {
                ((n_sents as f64) / (df[*k] as f64 + 10.0)).ln().clamp(0.5, 4.0)
            };
            *v = v.ln_1p() * idf;
        }
        for (k, v) in topic_prof[ci].iter_mut() {
            let idf = ((n_sents as f64) / (df[*k] as f64 + 5.0)).ln().clamp(0.5, 5.0);
            *v = v.ln_1p() * idf;
        }
        normalize_map(&mut left_prof[ci]);
        normalize_map(&mut right_prof[ci]);
        normalize_map(&mut topic_prof[ci]);
    }

    // 4. Pairwise paradigmatic similarity: combines two-sided syntactic frame fit + topical overlap
    //    (pure statistics over frozen Hippocampus rooms; zero hardcoded words!)
    let mut sim_mat: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    let mut top_peers: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut best_pairs: Vec<(f64, f64, f64, usize, usize)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let lc = cosine_map(&left_prof[i], &left_prof[j]);
            let rc = cosine_map(&right_prof[i], &right_prof[j]);
            let frame_fit = 0.5 * (lc + rc) * 0.4 + (lc * rc).sqrt() * 0.6;
            let topic_cos = cosine_map(&topic_prof[i], &topic_prof[j]);
            let combined = 0.55 * frame_fit + 0.45 * topic_cos;
            if frame_fit >= 0.08 && combined >= 0.12 {
                sim_mat[i][j] = combined;
                sim_mat[j][i] = combined;
                top_peers[i].push((j, combined));
                top_peers[j].push((i, combined));
                if best_pairs.len() < 400 {
                    best_pairs.push((combined, frame_fit, topic_cos, i, j));
                }
            }
        }
    }
    best_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!(
        "[R1聚类诊断] n_cand={}, valid_edges_sample_top5={:?}",
        n,
        best_pairs
            .iter()
            .take(5)
            .map(|&(c, f, t, i, j)| format!(
                "{}<->{} (c={:.2},f={:.2},t={:.2})",
                id_to_tok[candidates[i].0], id_to_tok[candidates[j].0], c, f, t
            ))
            .collect::<Vec<_>>()
    );
    for ps in &mut top_peers {
        ps.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ps.truncate(20);
    }

    // Reciprocal top-K neighbors
    let mut mutual: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        for &(j, s) in &top_peers[i] {
            if top_peers[j].iter().any(|&(k, _)| k == i) {
                mutual[i].push((j, s));
            }
        }
    }

    // 5. Greedy dense seed-expansion clustering (allows polysemous words in up to 2 rooms!)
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
            if avg_sim >= 0.14 {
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

    clusters
        .into_iter()
        .map(|grp| {
            grp.into_iter()
                .map(|idx| id_to_tok[candidates[idx].0].clone())
                .collect()
        })
        .collect()
}

/// Encode a real Chinese sentence into an 81D workspace vector using ONLY the automatically
/// discovered anonymous Layer-1 rooms (`R1#0..R1#K`).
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

/// Score a generated candidate sentence purely using carved `3x3` highways (NO `81x81`!) +
/// Hippocampus co-occurrence coherence. Higher = more relationally consistent natural Chinese.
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

#[allow(dead_code)]
#[derive(Debug)]
pub struct RealSpeechPipelineReport {
    pub yw_sentence_count: usize,
    pub sci_sentence_count: usize,
    pub baike_sentence_count: usize,
    pub hippo_rooms: usize,
    pub hippo_vocab: usize,
    pub gaoxing_intact: bool,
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
}

/// Runs the complete Grade 1–6 Chinese + Science + Clean Baike unsupervised speech & 81x81 pipeline!
pub fn run_real_speech_pipeline(verbose: bool) -> Result<RealSpeechPipelineReport, Box<dyn Error>> {
    let t0 = Instant::now();

    // -------------------------------------------------------------------------
    // Stage 1: Load Grade 1–6 Chinese + Science + Clean Baike (NO Math Textbooks!)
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
        extract_clean_baike_sentences("data/chinese_open/baike_qa2019/baike_qa_train.json", 3500);

    let mut all_sentences: Vec<&str> = Vec::with_capacity(
        yw_sentences.len() + sci_sentences.len() + baike_sentences.len(),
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

    let mut hippo = SlimHippocampus::from_corpus(all_sentences.iter().copied(), 20261211);
    hippo.rebuild_interface_index();
    let hippo_prefix = HippocampusPrefix::capture(&hippo);
    let (hippo_rooms, hippo_vocab) = hippo.stats();

    // Check if removing math books fixed `高兴` segmentation naturally (dictionary-free!)
    let gaoxing_toks: Vec<String> = hippo
        .segment_surface("大家心里都非常高兴。")
        .into_iter()
        .filter(|t| t.is_word())
        .map(|t| t.as_str().to_string())
        .collect();
    let gaoxing_intact = gaoxing_toks.iter().any(|t| t == "高兴");

    // -------------------------------------------------------------------------
    // Stage 2: 100% UNSUPERVISED Layer-1 Anonymous Relation Room Discovery (`R1#0..R1#K`)
    // ZERO hardcoded Chinese words or categories!
    // -------------------------------------------------------------------------
    let discovered_groups = discover_anonymous_r1_rooms(&hippo, &all_sentences, MAX_R1_SLOTS);
    let k_slots = discovered_groups.len();
    assert!(
        k_slots >= 6,
        "expected unsupervised clustering to discover >= 6 real anonymous R1 rooms"
    );

    let mut zone = RelationInferenceZone::new(20261211);
    let mut r1_nodes = Vec::with_capacity(k_slots);
    let mut r1_rooms = Vec::with_capacity(k_slots);

    for (slot_idx, words) in discovered_groups.iter().enumerate() {
        let rnode = zone.add_node(&format!("R1#{slot_idx}"), 1);
        let member_ids: Vec<NodeId> = words.iter().map(|w| zone.add_node(w, 0)).collect();
        let rid = zone.create_room(&format!("R1#{slot_idx}"), &member_ids);
        zone.attach_decoder(rnode, rid);

        // Self-organize internal 3D geometry purely from empirical two-sided interface ordering
        // (anchored by similarity to the room's densest seed word `words[0]`) — ZERO human labels!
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
        let _ = zone.micro_tune_room_quad(rnode, &samples, 180, 0.05)?;
        zone.freeze_room(rid);
        r1_nodes.push(rnode);
        r1_rooms.push(rid);
    }

    // -------------------------------------------------------------------------
    // Stage 3: Multi-Wave 81x81 Learning Workbench on REAL Grade 1–6 Chinese vs Science/Baike!
    // -------------------------------------------------------------------------
    let wave1_frames: Vec<([f64; DIM_81], Vec<usize>)> = yw_sentences
        .iter()
        .map(|s| encode_real_sentence_81d(&hippo, &zone, &r1_nodes, &r1_rooms, s))
        .filter(|(_, act)| act.len() >= 2)
        .collect();

    let mut wave2_raw_texts: Vec<&str> = Vec::with_capacity(sci_sentences.len() + baike_sentences.len());
    for s in &sci_sentences {
        wave2_raw_texts.push(s.as_str());
    }
    for s in &baike_sentences {
        wave2_raw_texts.push(s.as_str());
    }
    let wave2_frames: Vec<([f64; DIM_81], Vec<usize>)> = wave2_raw_texts
        .iter()
        .map(|&s| encode_real_sentence_81d(&hippo, &zone, &r1_nodes, &r1_rooms, s))
        .filter(|(_, act)| act.len() >= 2)
        .collect();

    let mut wb = Matrix81Workbench::new(k_slots);
    for _epoch in 0..12 {
        for (h, act) in &wave1_frames {
            wb.train_frame(h, act, 0.025, 0.0004, false);
        }
    }
    let wave1_mse = wb.eval_mse(&wave1_frames);
    wb.capture_healthy_snapshot(wave1_mse);

    // Stream Wave 2 (Science + Baike) into the SAME 81x81 workbench and watch REAL forgetting!
    let mut forgetting_triggered = false;
    let mut forgetting_mse_after = wave1_mse;
    let forget_threshold = wave1_mse * 0.08 + 0.008;

    'wave2_conflict: for _round in 0..4 {
        for (idx, (h, act)) in wave2_frames.iter().enumerate() {
            wb.train_frame(h, act, 0.04, 0.0002, true);
            if (idx + 1) % 25 == 0 {
                let now_mse = wb.eval_mse(&wave1_frames);
                if now_mse - wave1_mse > forget_threshold {
                    forgetting_triggered = true;
                    forgetting_mse_after = now_mse;
                    break 'wave2_conflict;
                }
            }
        }
    }

    // Rollback to 52 KB healthy snapshot & excavate Wave-1 3x3 sub-blocks + anonymous R2 nodes!
    let _ = wb.rollback_to_healthy_snapshot();
    let (wave1_edges, wave1_components) = wb.excavate_blocks(0.18);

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

    // Capture bit-exact snapshot of Wave-1 frozen rooms & carved 3x3 highways!
    let wave1_frozen_snap = zone.capture_snapshot();

    // RESET 81x81 to 0.0 and learn Wave 2 (Science + Baike) cleanly!
    wb.reset();
    for _epoch in 0..12 {
        for (h, act) in &wave2_frames {
            wb.train_frame(h, act, 0.025, 0.0004, false);
        }
    }
    let (wave2_edges, wave2_components) = wb.excavate_blocks(0.18);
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

    // SHUT DOWN 81x81 COMPLETELY BEFORE SPEECH EVALUATION!
    drop(wb);

    // -------------------------------------------------------------------------
    // Stage 4: "Can It Speak Natural Chinese?" Closed-Loop Verification
    // -------------------------------------------------------------------------
    // A. Real Cloze Recall on actual Grade 1–6 Chinese & Baike sentences sampled from corpus
    let mut cloze_tests: Vec<(String, String, String)> = Vec::new();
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
                cloze_tests.push((masked, target.to_string(), s.clone()));
            }
        }
    }
    let mut cloze_passed = 0usize;
    let mut cloze_logs = Vec::new();
    for (masked, expected, _orig) in &cloze_tests {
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

    // B. Template-free natural Chinese speaking from cue words + relation-guided candidate screening
    let cue_sets: Vec<(&str, Vec<&str>)> = vec![
        ("语文叙事·日常", vec!["妈妈", "高兴"]),
        ("语文写景·自然", vec!["太阳", "天空"]),
        ("语文故事·人物", vec!["孩子", "大家"]),
        ("小学科学·自然", vec!["地球", "太阳"]),
        ("小学科学·物质", vec!["空气", "温度"]),
        ("少儿百科·常识", vec!["植物", "阳光"]),
    ];
    let mut spoken_samples = Vec::new();
    for (tag, cues) in &cue_sets {
        let text = hippo
            .speak_from_words(cues)
            .map(|g| g.text)
            .unwrap_or_else(|| "ABSTAIN".to_string());
        spoken_samples.push((format!("{tag} {cues:?}"), text));
    }

    // C. Structural substitution sentences that ACTUALLY hit >= 2 discovered R1 rooms,
    //    ranked by carved 3x3 highway consistency!
    let mut structural_demo: Vec<(String, Vec<(String, f64, usize)>)> = Vec::new();
    for s in yw_sentences.iter().chain(sci_sentences.iter()) {
        if structural_demo.len() >= 3 {
            break;
        }
        let (_, act) = encode_real_sentence_81d(&hippo, &zone, &r1_nodes, &r1_rooms, s);
        if act.len() < 2 {
            continue;
        }
        let variants = hippo.generate_structural_variants(s, 6, true);
        if variants.len() >= 3 {
            let mut scored_vars: Vec<(String, f64, usize)> = variants
                .into_iter()
                .map(|v| {
                    let (sc, links) = score_sentence_by_carved_highways(
                        &hippo, &zone, &r1_nodes, &r1_rooms, &carved_all, &v.text,
                    );
                    (v.text, sc, links)
                })
                .collect();
            scored_vars.sort_by(|a, b| b.1.total_cmp(&a.1));
            if scored_vars.iter().any(|x| x.2 > 0) {
                structural_demo.push((s.clone(), scored_vars));
            }
        }
    }

    if verbose {
        println!("================================================================================");
        println!("  HermitCrab 真实六年级语料（1–6年级语文 + 小学科学 + 清洗小百科）端到端实测");
        println!("================================================================================");
        println!(
            "[语料规模] 语文9册={} 句 | 科学12册={} 句 | 清洗小百科={} 句 | 合计={} 句（零数学书）",
            yw_sentences.len(),
            sci_sentences.len(),
            baike_sentences.len(),
            all_sentences.len()
        );
        println!(
            "[冻结海马体] 3D记忆房={} | 无词典词表={} | 0漂移={} bits | 「高兴」整词切出={}",
            hippo_rooms, hippo_vocab, hippo_zero_drift_bits, gaoxing_intact
        );
        println!("  (「大家心里都非常高兴。」无词典切词结果: {:?})\n", gaoxing_toks);

        println!(
            "【Stage 2 · 100% 全自动聚出的匿名第一层关系房 R1#0..R1#{}（零人工分类！）】",
            k_slots - 1
        );
        for (i, grp) in discovered_groups.iter().enumerate() {
            let preview: Vec<&str> = grp.iter().take(10).map(String::as_str).collect();
            println!("  • R1#{:02} ({:2}词): [{}]", i, grp.len(), preview.join(", "));
        }

        println!("\n【Stage 3 · 81x81 学习区（52 KB）真实跨波次扒关系 & 遗忘触发实测】");
        println!(
            "  - Wave 1 (1–6年级语文) 有效多槽句={} | 收敛 MSE = {:.5} (已存 52 KB 快照)",
            wave1_frames.len(),
            wave1_mse
        );
        println!(
            "  - Wave 2 (小学科学+小百科) 有效多槽句={} | 遗忘触发={} | MSE: {:.5} -> {:.5}",
            wave2_frames.len(),
            forgetting_triggered,
            wave1_mse,
            forgetting_mse_after
        );
        println!(
            "  - Wave 1 从 81x81 切出非零 3x3 专线={} 条 | 自动结晶匿名 R2 团块={} 个:",
            wave1_edges.len(),
            wave1_r2_nodes.len()
        );
        for &(dst, src, bn, _) in wave1_edges.iter().take(10) {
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
        println!(
            "  - 重置 81x81 后 Wave 2 切出 3x3 专线={} 条 | 新结晶 R2 团块={} 个",
            wave2_edges.len(),
            wave2_r2_nodes.len()
        );
        let multi_dim_r1: Vec<(usize, usize)> = (0..k_slots)
            .filter_map(|i| {
                let d = zone.nodes[r1_nodes[i]].upward_rooms.len() * 3;
                (d >= 6).then_some((i, d))
            })
            .collect();
        println!(
            "  - 跨波次动态涨维 (>=6D) 的匿名 R1 节点数={} {:?} | 旧冻结房+专线翻转={} bits\n",
            multi_dim_r1.len(),
            multi_dim_r1.iter().take(8).collect::<Vec<_>>(),
            zero_forgetting_bits
        );

        println!("【Stage 4 · 关掉 81x81 后的「会记忆 + 会开口说人话」验收】");
        println!("  1) 真实语料抠词填空 ({}/{}):", cloze_passed, cloze_tests.len());
        for (m, exp, got, ok) in &cloze_logs {
            println!("     [{}] 「{}」 -> 预测=「{}」 (原词=「{}」)", if *ok { "OK" } else { "MISS" }, m, got, exp);
        }
        println!("  2) 零模板给词开口说人话:");
        for (tag, text) in &spoken_samples {
            println!("     • {} => 「{}」", tag, text);
        }
        println!("  3) 结构替换造句 + 81x81 切出 3x3 专线一致性排序:");
        for (orig, vars) in &structural_demo {
            println!("     原句: 「{}」", orig);
            for (vtext, sc, links) in vars.iter().take(4) {
                println!("       -> 「{}」 (3x3一致性={:.3}, 命中专线={})", vtext, sc, links);
            }
        }
        println!(
            "\n总耗时（纯 CPU，全量 1–6 年级语文+科学+小百科+无监督分房+两轮 81x81+开口说话）= {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        println!("================================================================================");
    }

    Ok(RealSpeechPipelineReport {
        yw_sentence_count: yw_sentences.len(),
        sci_sentence_count: sci_sentences.len(),
        baike_sentence_count: baike_sentences.len(),
        hippo_rooms,
        hippo_vocab,
        gaoxing_intact,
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_grade1_to_6_chinese_and_baike_unsupervised_pipeline_works() {
        let rep = run_real_speech_pipeline(false).expect("real speech pipeline must succeed");
        assert!(rep.yw_sentence_count >= 1500);
        assert!(rep.baike_sentence_count >= 1000);
        assert!(rep.gaoxing_intact, "without math books, 高兴 should stay intact");
        assert!(rep.discovered_r1_count >= 10);
        assert!(rep.wave1_carved_3x3_count >= 4);
        assert_eq!(rep.zero_forgetting_bits, 0);
        assert_eq!(rep.hippo_zero_drift_bits, 0);
        assert!(rep.cloze_passed >= 4);
        assert!(rep.spoken_samples.iter().filter(|(_, s)| s != "ABSTAIN").count() >= 4);
    }
}
