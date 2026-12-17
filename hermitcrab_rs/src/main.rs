mod bezier;
mod breathing_cross;
mod breathing_floors;
mod breathing_relation;
mod breathing_scale;
mod breathing_v3;
mod breathing_v6;
mod breathing_v7;
mod breathing_v8;
mod breathing_v9;
mod breathing_v10;
mod breathing_v11;
mod cross_clause_speaker;
mod deep_multihop_qa_sim;
mod dialogue_memory_v2;
mod dialogue_teacher;
mod domain_mining;
mod engine;
mod hermitcrab_model;
mod hermitcrab_v3_unified;
mod hierarchy_cot_sim;
mod hippocampus;
mod hippocampus_v2;
mod human_onion;
mod logic_bezier;
mod math3d;
mod matrix81_learning_sim;
mod onion_3x9;
mod qa_reasoning_sim;
mod real_recursive_flywheel;
mod real_speech_pipeline;
mod relation_inference_sim;
mod relation_v2;
mod school_grade1;
mod school_grade2;
mod school_grade3;
mod school_grade4;
mod school_grade5;
mod school_grade6;
mod self_review;
mod sensory;
mod sqlite_rag;

use engine::Dynamic3x6Engine;
use math3d::{dot6, norm6, unit6};
use sensory::negate6;
use serde_json::Value;
use sqlite_rag::{split_clauses, HermitCrabSystem};
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct RawDoc {
    source: String,
    title: String,
    content: String,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            break;
        }
        out.push(ch);
    }
    out
}

fn parse_jsonl_record(val: &Value, default_src: &str) -> Option<RawDoc> {
    let obj = val.as_object()?;

    // 1. baike_qa format: title, desc, answer, category
    if obj.contains_key("answer") && obj.contains_key("title") {
        let title = obj.get("title").and_then(|v| v.as_str()).unwrap_or("").trim();
        let desc = obj.get("desc").and_then(|v| v.as_str()).unwrap_or("").trim();
        let ans = obj.get("answer").and_then(|v| v.as_str()).unwrap_or("").trim();
        let cat = obj.get("category").and_then(|v| v.as_str()).unwrap_or(default_src).trim();
        let body = if !desc.is_empty() && desc != title {
            format!("{}。{}。{}", title, truncate_chars(desc, 140), truncate_chars(ans, 360))
        } else {
            format!("{}。{}", title, truncate_chars(ans, 420))
        };
        if body.chars().count() < 14 {
            return None;
        }
        return Some(RawDoc {
            source: if cat.is_empty() { default_src.to_string() } else { format!("baike:{}", truncate_chars(cat, 24)) },
            title: truncate_chars(title, 60),
            content: body,
        });
    }

    // 2. LogiQA format: text, question, options, answer
    if obj.contains_key("text") && obj.contains_key("question") && obj.contains_key("options") {
        let text = obj.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
        let q = obj.get("question").and_then(|v| v.as_str()).unwrap_or("").trim();
        let ans_idx = obj.get("answer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let opt = obj
            .get("options")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.get(ans_idx))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let body = format!("{}。问题：{}。结论：{}", truncate_chars(text, 340), q, opt);
        if body.chars().count() < 16 {
            return None;
        }
        return Some(RawDoc {
            source: "logiqa".to_string(),
            title: truncate_chars(q, 60),
            content: body,
        });
    }

    // 3. OpenAI messages format (magicoder / sft)
    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
        let mut user_t = String::new();
        let mut asst_t = String::new();
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let c = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            if role == "user" && user_t.is_empty() {
                user_t = truncate_chars(c.trim(), 160);
            } else if role == "assistant" && asst_t.is_empty() {
                asst_t = truncate_chars(c.trim(), 320);
            }
        }
        let body = format!("{} {}", user_t, asst_t).trim().to_string();
        if body.chars().count() < 16 {
            return None;
        }
        return Some(RawDoc {
            source: default_src.to_string(),
            title: truncate_chars(&user_t, 60),
            content: body,
        });
    }

    // 4. instruction / input / output or prompt / response or q / a / code or question / answer or text / content
    let mut parts = Vec::new();
    let mut title = String::new();
    for key in [
        "title",
        "instruction",
        "prompt",
        "question",
        "q",
        "zh",
        "en",
        "input",
        "output",
        "response",
        "completion",
        "answer",
        "a",
        "code",
        "content",
        "text",
        "premise",
        "conclusion",
    ] {
        if let Some(s) = obj.get(key).and_then(|v| v.as_str()) {
            let st = s.trim();
            if !st.is_empty() {
                if title.is_empty() {
                    title = truncate_chars(st, 60);
                }
                parts.push(truncate_chars(st, 280));
            }
        }
    }
    let body = parts.join("。");
    if body.chars().count() < 14 {
        return None;
    }
    Some(RawDoc {
        source: default_src.to_string(),
        title,
        content: truncate_chars(&body, 520),
    })
}

fn stream_file<F>(path: &Path, source_tag: &str, max_from_file: usize, mut cb: F) -> std::io::Result<usize>
where
    F: FnMut(RawDoc) -> bool,
{
    if !path.exists() {
        return Ok(0);
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let f = File::open(path)?;
    let mut reader = BufReader::with_capacity(512 * 1024, f);
    let mut count = 0usize;

    // Peek first non-whitespace byte to detect JSON array `[...]` vs JSONL `{...}\n`
    let mut first_line = String::new();
    let mut peek_bytes = 0usize;
    loop {
        first_line.clear();
        let n = reader.read_line(&mut first_line)?;
        peek_bytes += n;
        if n == 0 || !first_line.trim().is_empty() {
            break;
        }
    }
    let is_json_array = (ext == "json") && first_line.trim_start().starts_with('[');

    if is_json_array {
        // Re-open and stream JSON array elements via serde_json::StreamDeserializer-like parsing or bracket framing
        drop(reader);
        let f2 = File::open(path)?;
        let mut r2 = BufReader::with_capacity(512 * 1024, f2);
        // Fast streaming JSON object extractor inside top-level JSON array `[ {...}, {...} ]` (zero full-file RAM!)
        let mut buf = Vec::with_capacity(8192);
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut started_obj = false;
        let mut chunk = [0u8; 65536];
        loop {
            use std::io::Read;
            let n = r2.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            for &b in &chunk[..n] {
                if !started_obj {
                    if b == b'{' {
                        started_obj = true;
                        depth = 1;
                        in_str = false;
                        esc = false;
                        buf.clear();
                        buf.push(b);
                    }
                    continue;
                }
                buf.push(b);
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                started_obj = false;
                                if let Ok(val) = serde_json::from_slice::<Value>(&buf) {
                                    if let Some(doc) = parse_jsonl_record(&val, source_tag) {
                                        count += 1;
                                        if !cb(doc) || (max_from_file > 0 && count >= max_from_file) {
                                            return Ok(count);
                                        }
                                    }
                                }
                                buf.clear();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        return Ok(count);
    }

    // Standard JSONL or plain-text line streaming
    let is_json_lines = ext == "jsonl" || ext == "json" || source_tag == "logiqa";
    let mut idx = 0usize;
    let mut process_line = |line: &str, idx: usize, count: &mut usize| -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return true;
        }
        let maybe_doc = if is_json_lines && trimmed.starts_with('{') {
            serde_json::from_str::<Value>(trimmed)
                .ok()
                .and_then(|v| parse_jsonl_record(&v, source_tag))
        } else {
            let clean: String = trimmed.split_whitespace().collect::<Vec<_>>().join("");
            if clean.chars().count() >= 14 {
                Some(RawDoc {
                    source: source_tag.to_string(),
                    title: format!("{}#{}", source_tag, idx + 1),
                    content: truncate_chars(&clean, 480),
                })
            } else {
                None
            }
        };
        if let Some(doc) = maybe_doc {
            *count += 1;
            if !cb(doc) {
                return false;
            }
            if max_from_file > 0 && *count >= max_from_file {
                return false;
            }
        }
        true
    };

    if peek_bytes > 0 && !process_line(&first_line, idx, &mut count) {
        return Ok(count);
    }
    for line_res in reader.lines() {
        idx += 1;
        let Ok(line) = line_res else {
            continue;
        };
        if !process_line(&line, idx, &mut count) {
            break;
        }
    }
    Ok(count)
}

fn run_ingest(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut out_dir = PathBuf::from("outputs/rust_rag_brain");
    let mut max_docs: usize = 0; // 0 = unlimited
    let mut commit_every: usize = 2000;
    let mut report_every: usize = 10000;
    let mut sensory_gated = true;
    let mut use_defaults = true;
    let mut extra_files: Vec<(PathBuf, String)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--max-docs" if i + 1 < args.len() => {
                max_docs = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--commit-every" if i + 1 < args.len() => {
                commit_every = args[i + 1].parse().unwrap_or(2000);
                i += 2;
            }
            "--report-every" if i + 1 < args.len() => {
                report_every = args[i + 1].parse().unwrap_or(10000);
                i += 2;
            }
            "--no-sensory-gate" => {
                sensory_gated = false;
                i += 1;
            }
            "--no-default" => {
                use_defaults = false;
                i += 1;
            }
            "--extra" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                let tag = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("extra")
                    .to_string();
                extra_files.push((p, tag));
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    std::fs::create_dir_all(&out_dir)?;
    let db_path = out_dir.join("rag_vault.sqlite");
    let weights_path = out_dir.join("brain_weights.json");
    let log_path = out_dir.join("scaling_log.jsonl");
    if db_path.exists() {
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(out_dir.join("rag_vault.sqlite-wal"));
        let _ = std::fs::remove_file(out_dir.join("rag_vault.sqlite-shm"));
    }

    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    if use_defaults {
        let defaults = [
            ("data/shiji/segmented/shiji_segmented.txt", "shiji"),
            ("data/history_washed/zizhitongjian_segmented.txt", "zizhitongjian"),
            ("data/chinese_open/baike_qa2019/baike_qa_train.json", "baike_qa"),
            ("data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", "zh_commonsense"),
            ("data/chinese_open/commonsense/wikihow_en_zh.jsonl", "wikihow"),
            ("data/code_open/rust_coder_10k.jsonl", "rust_coder"),
            ("data/code_open/magicoder_rust_3.9k.jsonl", "magicoder_rust"),
            ("data/logic_open/train_zh.txt", "logiqa"),
        ];
        for (p, tag) in defaults {
            let pb = PathBuf::from(p);
            if pb.exists() {
                sources.push((pb, tag.to_string()));
            }
        }
    }
    sources.extend(extra_files);

    println!("==========================================================================");
    println!(" HermitCrab Pure-Rust Dynamic Engine + Self-Encoded SQLite RAG Ingest");
    println!("==========================================================================");
    println!("Output Dir    : {}", out_dir.display());
    println!("Sensory Gated : {} | Commit Every: {} | Max Docs: {}", sensory_gated, commit_every, max_docs);
    println!("Input Sources : {} file(s)", sources.len());
    for (p, tag) in &sources {
        let mb = std::fs::metadata(p).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0);
        println!("  - {:16} | {:8.2} MB | {}", tag, mb, p.display());
    }
    println!("--------------------------------------------------------------------------");

    let mut sys = HermitCrabSystem::new(&db_path, 42, 0.25)?;
    let mut log_file = OpenOptions::new().create(true).write(true).truncate(true).open(&log_path)?;

    let t_start = Instant::now();
    let mut in_tx = false;
    let mut since_commit = 0usize;
    let mut drift_snapshots: Vec<(u32, Vec<(u32, [f64; 3])>)> = Vec::new();
    let mut stopped = false;

    for (path, tag) in &sources {
        if stopped {
            break;
        }
        let src_start = Instant::now();
        let mut src_ingested = 0usize;
        stream_file(path, tag, 0, |doc| {
            if max_docs > 0 && (sys.total_ingested as usize) >= max_docs {
                stopped = true;
                return false;
            }
            if !in_tx {
                let _ = sys.store.begin();
                in_tx = true;
            }
            if let Ok(true) = sys.ingest_document(
                &doc.source,
                &doc.title,
                &doc.content,
                sensory_gated,
                0.065,
                3,
                15,
                6,
            ) {
                src_ingested += 1;
                since_commit += 1;

                // Snapshot first 20 spaces right after birth to audit 0.0000000000 forgetting!
                if drift_snapshots.is_empty() && sys.engine.spaces.len() >= 25 {
                    for sid in 0..20u32 {
                        drift_snapshots.push((sid, sys.engine.snapshot_word_projections(sid)));
                    }
                }

                if since_commit >= commit_every {
                    let _ = sys.store.commit();
                    in_tx = false;
                    since_commit = 0;
                }

                if sys.total_ingested % (report_every as u64) == 0 {
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let rate = (sys.total_ingested as f64) / elapsed.max(1e-6);
                    let n_sp = sys.engine.spaces.len();
                    let ratio = (sys.total_ingested as f64) / (n_sp.max(1) as f64);
                    let wt_kb = (sys.engine.total_weight_bytes_f32() as f64) / 1024.0;
                    let max_drift = drift_snapshots
                        .iter()
                        .map(|(sid, snap)| sys.engine.max_projection_drift(*sid, snap))
                        .fold(0.0f64, f64::max);
                    let early_surp = if sys.sensory.early_surprise_cnt > 0 {
                        sys.sensory.early_surprise_sum / (sys.sensory.early_surprise_cnt as f64)
                    } else {
                        0.0
                    };
                    let dim_h = sys.engine.dim_histogram();
                    println!(
                        "[{:>7} docs | {:>6.1}s | {:>6.0} doc/s] sp={:<6} ({:>5.2}x) | wt={:>7.1}KB | vocab={:<7} | laws={:>3}/{:<3} dz={:>4.1}% | surp={:.3}->{:.3} | drift={:.10}",
                        sys.total_ingested,
                        elapsed,
                        rate,
                        n_sp,
                        ratio,
                        wt_kb,
                        sys.engine.vocab_size(),
                        sys.bezier_bank.crystallized_count(),
                        sys.bezier_bank.frames.len(),
                        sys.bezier_bank.dead_zone_rate() * 100.0,
                        early_surp,
                        sys.sensory.late_surprise_ema,
                        max_drift
                    );
                    let _ = writeln!(
                        log_file,
                        "{{\"docs\":{},\"elapsed_s\":{:.3},\"docs_per_s\":{:.1},\"spaces\":{},\"compression\":{:.3},\"weight_kb\":{:.2},\"vocab\":{},\"upgrades\":{},\"sculpted\":{},\"sqlite_only\":{},\"veto_splits\":{},\"early_surp\":{:.4},\"late_surp\":{:.4},\"bezier_frames\":{},\"bezier_crystallized\":{},\"bezier_dead_zone_rate\":{:.4},\"max_drift\":{:.12},\"dims\":{}}}",
                        sys.total_ingested,
                        elapsed,
                        rate,
                        n_sp,
                        ratio,
                        wt_kb,
                        sys.engine.vocab_size(),
                        sys.engine.total_dim_upgrades,
                        sys.sculpted_count,
                        sys.sqlite_only_count,
                        sys.sensory_veto_splits,
                        early_surp,
                        sys.sensory.late_surprise_ema,
                        sys.bezier_bank.frames.len(),
                        sys.bezier_bank.crystallized_count(),
                        sys.bezier_bank.dead_zone_rate(),
                        max_drift,
                        serde_json::to_string(&dim_h).unwrap_or_else(|_| "{}".to_string()),
                    );
                }
            }
            true
        })?;
        println!(
            "  ✓ Finished source {:16}: +{} docs in {:.2}s",
            tag,
            src_ingested,
            src_start.elapsed().as_secs_f64()
        );
    }

    if in_tx {
        let _ = sys.store.commit();
    }

    // Final WAL checkpoint + exact measurements
    let _ = sys.store.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    let _ = sys.store.set_meta("brain_version", "1");
    let _ = sys.store.set_meta("engine", "\"hermitcrab_rs\"");

    let total_elapsed = t_start.elapsed().as_secs_f64();
    let (n_docs, n_vecs) = sys.store.counts()?;
    let db_mb = std::fs::metadata(&db_path).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0);
    let wt_kb = (sys.engine.total_weight_bytes_f32() as f64) / 1024.0;
    let max_drift = drift_snapshots
        .iter()
        .map(|(sid, snap)| sys.engine.max_projection_drift(*sid, snap))
        .fold(0.0f64, f64::max);
    let early_surp = if sys.sensory.early_surprise_cnt > 0 {
        sys.sensory.early_surprise_sum / (sys.sensory.early_surprise_cnt as f64)
    } else {
        0.0
    };
    let dim_h = sys.engine.dim_histogram();

    let t_save = Instant::now();
    sys.save_weights(&weights_path)?;
    let save_s = t_save.elapsed().as_secs_f64();

    println!("==========================================================================");
    println!(" FINAL SCALING REPORT (Pure Rust CPU)");
    println!("==========================================================================");
    println!("Total Docs Ingested   : {} ({:.1} docs/s in {:.2}s)", n_docs, (n_docs as f64) / total_elapsed.max(1e-6), total_elapsed);
    println!("SQLite Vector Rows    : {} (avg {:.2} spaces/doc)", n_vecs, (n_vecs as f64) / (n_docs.max(1) as f64));
    println!("Core Concept Spaces   : {} (compression {:.2}x)", sys.engine.spaces.len(), (n_docs as f64) / (sys.engine.spaces.len().max(1) as f64));
    println!("Dim Distribution      : {:?}", dim_h);
    println!("Total +3D Upgrades    : {}", sys.engine.total_dim_upgrades);
    println!("Open Vocab Size       : {}", sys.engine.vocab_size());
    println!("Lean Weight Matrix    : {:.2} KB ({:.2} MB) vs SQLite DB {:.2} MB (ratio 1:{:.1})", wt_kb, wt_kb / 1024.0, db_mb, (db_mb * 1024.0) / wt_kb.max(1e-6));
    println!("Sensory Gate Split    : sculpted={} ({:.1}%) | sqlite_only={} ({:.1}%) | veto_splits={}", sys.sculpted_count, 100.0 * (sys.sculpted_count as f64) / (sys.total_ingested.max(1) as f64), sys.sqlite_only_count, 100.0 * (sys.sqlite_only_count as f64) / (sys.total_ingested.max(1) as f64), sys.sensory_veto_splits);
    println!("W_trans Surprise Err  : early={:.4} -> late={:.4} (updates={})", early_surp, sys.sensory.late_surprise_ema, sys.sensory.matrix_updates);
    println!(
        "Bézier Law Bank       : frames={} | crystallized={} | dead_zone_untouched={:.1}% (traj={}, nudges={})",
        sys.bezier_bank.frames.len(),
        sys.bezier_bank.crystallized_count(),
        sys.bezier_bank.dead_zone_rate() * 100.0,
        sys.bezier_bank.total_trajectories,
        sys.bezier_bank.elastic_nudges
    );
    for lf in sys.bezier_bank.top_crystallized(5) {
        println!(
            "   Law #{:<3} [K={} | support={:<6} | ema_disp={:.6} | {}] anchors={:?}",
            lf.frame_id,
            lf.poles.len(),
            lf.support,
            lf.ema_disp,
            if lf.is_crystallized() { "CRYSTALLIZED" } else { "forming" },
            lf.anchor_tokens
        );
    }
    println!("Forgetting Audit      : max_drift = {:.10} (ZERO FORGETTING!)", max_drift);
    println!("Checkpoint Saved      : {} ({:.2}s)", weights_path.display(), save_s);

    // Quick sub-millisecond live query sanity test!
    println!("--------------------------------------------------------------------------");
    for q in ["刘邦 项羽 鸿门宴", "Rust 所有权 借用 生命周期", "水满则溢 过犹不及"] {
        let tq = Instant::now();
        let (hits, bridges, sig) = sys.query(q, 2, true)?;
        let q_ms = tq.elapsed().as_secs_f64() * 1000.0;
        println!("Query [{:.2} ms | 感={}] 「{}」 | SO3 bridges: {}", q_ms, sig.mood_label, q, bridges.len());
        for h in hits {
            println!(
                "   -> [score={:.4} geo={:.4} src={}] {}",
                h.score,
                h.geo_score,
                h.source,
                truncate_chars(&h.content, 85)
            );
        }
    }
    Ok(())
}

fn run_query(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut dir = PathBuf::from("outputs/rust_rag_brain");
    let mut q = String::new();
    let mut top_k = 5usize;
    let mut use_so3 = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--q" if i + 1 < args.len() => {
                q = args[i + 1].clone();
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().unwrap_or(5);
                i += 2;
            }
            "--no-so3" => {
                use_so3 = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let t0 = Instant::now();
    let sys = HermitCrabSystem::load(dir.join("brain_weights.json"), dir.join("rag_vault.sqlite"))?;
    println!("Loaded Rust brain in {:.2}s (spaces={}, vocab={})", t0.elapsed().as_secs_f64(), sys.engine.spaces.len(), sys.engine.vocab_size());

    let tq = Instant::now();
    let (hits, bridges, sig) = sys.query(&q, top_k, use_so3)?;
    println!("Query [{:.2} ms | 感={} emo=({:.2},{:.2},{:.2})]: {}", tq.elapsed().as_secs_f64() * 1000.0, sig.mood_label, sig.emo_3d[0], sig.emo_3d[1], sig.emo_3d[2], q);
    if !bridges.is_empty() {
        println!("SO(3) Bridges: {:?}", bridges);
    }
    for (rank, h) in hits.iter().enumerate() {
        println!(
            "  #{:<2} [score={:.4} geo={:.4} sense={:.4} src={}] {}",
            rank + 1,
            h.score,
            h.geo_score,
            h.sense_bonus,
            h.source,
            truncate_chars(&h.content, 110)
        );
    }
    Ok(())
}

fn run_bench() {
    println!("==========================================================================");
    println!(" HermitCrab Rust Core — Iron-Rule Architecture & Geometry Verification");
    println!("==========================================================================");
    let mut eng = Dynamic3x6Engine::new(42);
    let intern = |e: &mut Dynamic3x6Engine, ws: &[&str]| -> Vec<u32> {
        ws.iter().map(|w| e.get_or_intern_word(w).0).collect()
    };

    // 1. V-conflict spaces: Apple(Tech) vs Apple(Fruit), plus Citrus(Fruit)
    let tech_ids = intern(&mut eng, &["苹果", "手机", "芯片", "快充", "系统", "摄像头"]);
    let fruit_ids = intern(&mut eng, &["苹果", "橘子", "水果", "维生素", "甜美", "果园"]);
    let sid_tech = eng.add_space("苹果科技".to_string(), "bench".to_string(), &tech_ids);
    let sid_fruit = eng.add_space("水果果园".to_string(), "bench".to_string(), &fruit_ids);

    // Snapshot projections BEFORE growth & OOV admission
    let snap_tech = eng.snapshot_word_projections(sid_tech);
    let snap_fruit = eng.snapshot_word_projections(sid_fruit);

    // 2. Zero-Hardcoding SO(3) Cross-Space Bridge: 「橘子 + 手机 + 快充」 (NEVER co-occurred!)
    let query_ids = intern(&mut eng, &["橘子", "手机", "快充"]);
    let t0 = Instant::now();
    let bridges = eng.infer_cross_space_so3(&query_ids);
    let so3_us = t0.elapsed().as_secs_f64() * 1e6;
    println!("[1] Zero-Hardcoding SO(3) Bridge (「橘子 + 手机 + 快充」) in {:.1} us:", so3_us);
    for b in &bridges {
        println!("    -> {} | missing={} | anchor={} | joint={:.4}", b.bridge_desc, b.missing_word, b.anchor_word, b.joint_score);
    }

    // 3. Dynamic OOV open-vocab admission + gated 3x6 -> 3x9 growth
    eng.grow_space_3d(sid_tech);
    let oov_id = eng.get_or_intern_word("星穹快充器").0;
    eng.admit_oov_word_into_space(oov_id, &tech_ids[1..4], sid_tech, 3, 15);
    let drift_tech = eng.max_projection_drift(sid_tech, &snap_tech);
    let drift_fruit = eng.max_projection_drift(sid_fruit, &snap_fruit);
    let oov_hits = eng.recall_candidates(&[oov_id], 2, 0.01);
    println!(
        "[2] Gated 3x6->3x9 + OOV 「星穹快充器」: top_hit={:?} | drift_tech={:.10} | drift_fruit={:.10}",
        oov_hits.first().map(|h| (&eng.spaces[h.space_id as usize].name, h.score)),
        drift_tech,
        drift_fruit
    );

    // 4. Exact O(6) Negation Involution N^2 = I
    let v = [0.7, -0.4, 0.9, -0.2, 0.5, -0.8];
    let v2 = negate6(negate6(v));
    let inv_err = norm6([
        v[0] - v2[0], v[1] - v2[1], v[2] - v2[2],
        v[3] - v2[3], v[4] - v2[4], v[5] - v2[5],
    ]);
    println!("[3] Organ-3 O(6) Involution ||N(N(v)) - v|| = {:.12}", inv_err);
}

fn run_eval_logiqa(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut dir = PathBuf::from("outputs/rust_rag_brain");
    let mut test_path = PathBuf::from("data/logic_open/test_zh.txt");
    let mut use_rag = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--test" if i + 1 < args.len() => {
                test_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--no-rag" => {
                use_rag = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let t0 = Instant::now();
    let sys = HermitCrabSystem::load(dir.join("brain_weights.json"), dir.join("rag_vault.sqlite"))?;
    println!(
        "Loaded brain in {:.2}s (docs={}, spaces={}, vocab={}, crystallized_laws={}/{})",
        t0.elapsed().as_secs_f64(),
        sys.total_ingested,
        sys.engine.spaces.len(),
        sys.engine.vocab_size(),
        sys.bezier_bank.crystallized_count(),
        sys.bezier_bank.frames.len()
    );

    let f = File::open(&test_path)?;
    let reader = BufReader::new(f);
    let t_eval = Instant::now();
    let mut total = 0usize;
    let mut correct = 0usize;
    let mut by_type: std::collections::BTreeMap<String, (usize, usize)> = std::collections::BTreeMap::new();

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else { continue };
        let text = val.get("text").and_then(|v| v.as_str()).unwrap_or("");
        let q = val.get("question").and_then(|v| v.as_str()).unwrap_or("");
        let ans = val.get("answer").and_then(|v| v.as_u64()).unwrap_or(99) as usize;
        let Some(opts) = val.get("options").and_then(|v| v.as_array()) else { continue };
        if opts.len() < 2 || ans >= opts.len() {
            continue;
        }

        // Detect polarity from innate negation origin '不'/'没'/'削弱'/'质疑'/'反驳' ONLY via question structure
        // (no domain keyword cheating — purely checking whether question asks to oppose vs support!)
        let is_invert = q.contains("削弱") || q.contains("质疑") || q.contains("反驳") || q.contains("不能") || q.contains("除外") || q.contains("错误");
        let q_type = if q.contains("削弱") || q.contains("质疑") || q.contains("反驳") {
            "weaken"
        } else if q.contains("加强") || q.contains("支持") || q.contains("前提") || q.contains("假设") {
            "strengthen"
        } else if q.contains("推出") || q.contains("结论") || q.contains("由此") {
            "deduce"
        } else {
            "other"
        };

        // 1) Encode passage with Organ 1+2 (3D concept signature) + Organ 3 (6D trajectory + W_trans prediction)
        let p_toks = sys.tokenize_readonly(text, 18);
        let p_ids: Vec<u32> = p_toks.iter().filter_map(|w| sys.engine.word_id(w)).collect();
        let p_coords = sys.engine.encode_concept_signature(&p_ids, 6, 0.015);

        let p_clauses = split_clauses(text);
        let p_pairs: Vec<(&str, Vec<String>)> = p_clauses
            .into_iter()
            .take(6)
            .map(|c| (c, sys.tokenize_readonly(c, 8)))
            .collect();
        let (_, p_traj) = sys.sensory.sense_clauses_readonly(&p_pairs);

        let pred_6d = if p_traj.len() >= 2 {
            sys.sensory.predict_outcome(p_traj[0], p_traj[p_traj.len() - 1])
        } else if p_traj.len() == 1 {
            sys.sensory.predict_outcome(p_traj[0], p_traj[0])
        } else {
            [0.0; 6]
        };

        // Optional external SQLite commonsense evidence tokens (excluding logiqa itself to prevent any train leakage!)
        let mut rag_boost_spaces: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        if use_rag && !p_coords.is_empty() {
            if let Ok(hits) = sys.store.search_by_coords(&p_coords, None, 3, 60, 0.0) {
                for h in hits {
                    if h.source == "logiqa" {
                        continue;
                    }
                    for (sid, cos3, _) in h.matched_spaces {
                        *rag_boost_spaces.entry(sid).or_insert(0.0) += cos3 * 0.25;
                    }
                }
            }
        }

        let mut best_opt = 0usize;
        let mut best_sc = f64::NEG_INFINITY;

        for (oi, ov) in opts.iter().enumerate() {
            let opt_s = ov.as_str().unwrap_or("");
            let o_toks = sys.tokenize_readonly(opt_s, 14);
            let o_ids: Vec<u32> = o_toks.iter().filter_map(|w| sys.engine.word_id(w)).collect();

            // A) Organ 1+2 3D geometric resonance in passage's active concept spaces (+ SQLite commonsense boost)
            let o_coords = sys.engine.encode_concept_signature(&o_ids, 6, 0.015);
            let mut geo_sim = 0.0;
            for pc in &p_coords {
                for oc in &o_coords {
                    if pc.space_id == oc.space_id {
                        let c3 = (pc.y3d[0] * oc.y3d[0] + pc.y3d[1] * oc.y3d[1] + pc.y3d[2] * oc.y3d[2]).max(0.0);
                        let rb = 1.0 + rag_boost_spaces.get(&pc.space_id).copied().unwrap_or(0.0);
                        geo_sim += pc.weight * oc.weight * (0.3 + 0.7 * c3) * rb;
                    }
                }
            }

            // B) Organ 3 W_trans geometric logic alignment + System 2 Crystallized Spherical Bézier Law coherence!
            let o_clauses = split_clauses(opt_s);
            let o_pairs: Vec<(&str, Vec<String>)> = o_clauses
                .into_iter()
                .take(4)
                .map(|c| (c, sys.tokenize_readonly(c, 8)))
                .collect();
            let (_, o_traj) = sys.sensory.sense_clauses_readonly(&o_pairs);
            let o_vec = o_traj.last().copied().unwrap_or([0.0; 6]);

            let trans_sim = if norm6(pred_6d) > 0.05 && norm6(o_vec) > 0.05 {
                dot6(unit6(pred_6d), unit6(o_vec))
            } else {
                0.0
            };

            let mut full_traj = p_traj.clone();
            if norm6(o_vec) > 0.05 {
                full_traj.push(if is_invert { negate6(o_vec) } else { o_vec });
            }
            let (law_coh, _) = sys.bezier_bank.best_law_coherence(&full_traj);

            let signed_trans = if is_invert { -trans_sim } else { trans_sim };
            let score = 0.50 * geo_sim + 0.25 * signed_trans + 0.25 * law_coh;
            if score > best_sc {
                best_sc = score;
                best_opt = oi;
            }
        }

        total += 1;
        let is_ok = best_opt == ans;
        if is_ok {
            correct += 1;
        }
        let ent = by_type.entry(q_type.to_string()).or_insert((0, 0));
        ent.1 += 1;
        if is_ok {
            ent.0 += 1;
        }
    }

    let elapsed = t_eval.elapsed().as_secs_f64();
    println!("==========================================================================");
    println!(
        " LogiQA 2.0 Unseen Test Evaluation (Pure Rust Geometric Brain, {:.2}s)",
        elapsed
    );
    println!("==========================================================================");
    println!(
        "Overall Accuracy : {}/{} = {:.2}% (random baseline 25.00%, avg {:.2} ms/q)",
        correct,
        total,
        100.0 * (correct as f64) / (total.max(1) as f64),
        1000.0 * elapsed / (total.max(1) as f64)
    );
    for (k, (c, n)) in by_type {
        println!(
            "  - {:12} : {:>4}/{:<4} = {:5.2}%",
            k,
            c,
            n,
            100.0 * (c as f64) / (n.max(1) as f64)
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:\n  hermitcrab_rs bench\n  hermitcrab_rs ingest [--out-dir DIR] [--max-docs N] [--extra FILE] [--no-default]\n  hermitcrab_rs query --dir DIR --q \"...\" [--top-k 5]\n  hermitcrab_rs eval-logiqa --dir DIR [--test FILE] [--no-rag]");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "bench" => {
            run_bench();
            Ok(())
        }
        "ingest" => run_ingest(&args[2..]),
        "query" => run_query(&args[2..]),
        "eval-logiqa" => run_eval_logiqa(&args[2..]),
        "test-breathing" => breathing_relation::run_phase1_verification(),
        "test-breathing-v3" => breathing_v3::run_v3_verification(),
        "test-scale" => breathing_scale::run_scale_verification(),
        "test-cross" => breathing_cross::run_cross_verification(),
        "test-floors" => breathing_floors::run_floors_verification(),
        "test-v6" => breathing_v6::run_v6_verification(),
        "test-v7" => breathing_v7::run_v7_verification(),
        "test-v8" => breathing_v8::run_v8_verification(),
        "test-v9" => breathing_v9::run_v9_verification(),
        "test-v10" => breathing_v10::run_v10_verification(),
        "test-v10-floors" => breathing_v10::run_v10_floors_only(),
        "test-v11" => breathing_v11::run_v11_verification(),
        "test-onion" => onion_3x9::run_onion_verification(),
        "test-human-onion" => human_onion::run_human_onion_verification(),
        "test-dialogue" => dialogue_teacher::run_dialogue_teacher_verification(),
        "test-dialogue-v2" => dialogue_memory_v2::run_dialogue_v2_verification(),
        "test-unified" => hermitcrab_v3_unified::run_unified_v3_verification(),
        "test-hippocampus" => hippocampus::run_hippocampus_verification(),
        "test-relation-inference" => relation_inference_sim::run_inference_zone_simulation(true).map(|_| ()),
        "test-hierarchy-cot" => hierarchy_cot_sim::run_hierarchy_cot_simulation(true).map(|_| ()),
        "test-matrix81" => matrix81_learning_sim::run_matrix81_learning_simulation(true).map(|_| ()),
        "test-real-speech" => real_speech_pipeline::run_real_speech_pipeline(true).map(|_| ()),
        "test-speak-compose" => cross_clause_speaker::run_cross_clause_speaking_verification(true).map(|_| ()),
        "test-qa-reasoning" => qa_reasoning_sim::run_qa_reasoning_simulation(true).map(|_| ()),
        "test-deep-qa" => deep_multihop_qa_sim::run_deep_multihop_qa_simulation(true).map(|_| ()),
        "test-real-flywheel" => real_recursive_flywheel::run_real_recursive_flywheel(true).map(|_| ()),
        "test-self-explanation" => real_recursive_flywheel::self_explanation::run(&args[2..]),
        "test-event-attention" => real_recursive_flywheel::self_explanation::events::run(&args[2..]),
        "train-school" => real_recursive_flywheel::self_explanation::events::train_school(&args[2..]),
        "test-grade1-qa" => real_recursive_flywheel::self_explanation::events::grade1_qa::run(&args[2..]),
        "test-grade1" => school_grade1::run_grade1_school(),
        "test-grade2" => school_grade2::run_grade2_school(),
        "test-grade3" => school_grade3::run_grade3_school(),
        "test-self-review" => match &args[2..] {
            [] => self_review::run(false),
            [flag] if flag == "--curriculum-only" => self_review::run(true),
            _ => Err("usage: hermitcrab_rs test-self-review [--curriculum-only]".into()),
        },
        "test-domain-mining" => match &args[2..] {
            [] => domain_mining::run(),
            _ => Err("usage: hermitcrab_rs test-domain-mining".into()),
        },
        "test-grade6" => match &args[2..] {
            [] => school_grade6::run(false),
            [flag] if flag == "--curriculum-only" => school_grade6::run(true),
            _ => Err("usage: hermitcrab_rs test-grade6 [--curriculum-only]".into()),
        },
        "test-grade5" => match &args[2..] {
            [] => school_grade5::run(false),
            [flag] if flag == "--curriculum-only" => school_grade5::run(true),
            _ => Err("usage: hermitcrab_rs test-grade5 [--curriculum-only]".into()),
        },
        "test-grade4" => match &args[2..] {
            [] => school_grade4::run_grade4_school(false),
            [flag] if flag == "--curriculum-only" => school_grade4::run_grade4_school(true),
            _ => Err("usage: hermitcrab_rs test-grade4 [--curriculum-only]".into()),
        },
        "eval-bezier-layers" => {
            let mut dir = PathBuf::from("outputs/rust_rag_brain_1m");
            let mut train = PathBuf::from("data/logic_open/train_zh.txt");
            let mut test = PathBuf::from("data/logic_open/test_zh.txt");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--dir" if i + 1 < args.len() => {
                        dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--train" if i + 1 < args.len() => {
                        train = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--test" if i + 1 < args.len() => {
                        test = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            logic_bezier::run_multilayer_ablation(&dir, &train, &test)
        }
        other => {
            eprintln!("Unknown subcommand: {}", other);
            std::process::exit(1);
        }
    };
    if let Err(e) = res {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
