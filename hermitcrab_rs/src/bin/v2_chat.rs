//! Interactive & Scriptable CLI for HermitCrab V2 (`v2_chat`).
//!
//! Boots a live [`HermitCrabV2`] engine from any bit-exact `HCV2 v1/v2` checkpoint (or clean cold
//! start), lets you feed natural-language paragraphs online (`/learn`), ask questions with full
//! per-organ diagnostic traces, inspect `0-bit` integrity (`/audit`), list grown `8×8` logic rooms
//! (`/rooms`), and atomically save incremental memories to a new `HCV2 v2` checkpoint (`/save`).

use hermitcrab_rs::v2::{HermitCrabV2, QaResolutionKind, V2FormalCheckpoint};
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct LoadedMeta {
    run_id: String,
    profile: String,
    seed: u64,
    total_sentences_trained: usize,
    wave_boundaries: Vec<(String, usize)>,
}

impl Default for LoadedMeta {
    fn default() -> Self {
        Self {
            run_id: "interactive_session".to_string(),
            profile: "live".to_string(),
            seed: 20261221,
            total_sentences_trained: 0,
            wave_boundaries: Vec::new(),
        }
    }
}

fn print_help() {
    println!("\n可用命令：");
    println!("  <直接输入问题>            提问并展示统一闭环回答 + 诊断摘要");
    println!("  /learn <段落>             在线学习自然语言段落（海马体零遗忘录入 + 自动抽因果建逻辑房）");
    println!("  /learn @<房名> <段落>     指定逻辑房名称进行在线学习");
    println!("  /rooms                    查看当前全部已冻结 8×8 逻辑房及概念");
    println!("  /audit                    执行全器官 0-bit 物理零遗忘校验");
    println!("  /trace on|off             开启/关闭详细分器官诊断信息");
    println!("  /save <路径.hcv2>         将当前整机状态与新增记忆原子保存为 HCV2 v2");
    println!("  /help                     显示本帮助");
    println!("  /quit                     退出\n");
}

fn print_outcome(query: &str, engine: &HermitCrabV2, verbose_trace: bool) {
    let out = engine.answer_question(query, 3);
    let tag = match out.kind {
        QaResolutionKind::OrderConflictRejected => "换位冲突拦截",
        QaResolutionKind::LogicMultiHopVerified => "8×8逻辑房验真",
        QaResolutionKind::GapRecoveredFromHippocampus => "q_gap反向伏笔回捞",
        QaResolutionKind::HippocampusVerbatim => "海马体原话召回",
        QaResolutionKind::AbstainedEmpty => "诚实拒答∅",
    };
    println!("\n[{}] {}", tag, out.answer);
    let tr = &out.trace;
    println!(
        "  诊断摘要: 耗时={}µs | 海马体命中={} (来源={:?}, idf={:.2}, surf={:.3}/底={:.3}) | 逻辑房={:?} | viol={:?}",
        tr.latency_us,
        tr.hippo_hits,
        tr.hippo_top_source,
        tr.hippo_top_idf,
        tr.hippo_top_surface_sim,
        tr.hippo_null_floor,
        tr.matched_logic_room,
        tr.logic_violation
    );
    if verbose_trace {
        let role_pairs: Vec<String> = tr
            .tokens
            .iter()
            .zip(tr.token_roles.iter())
            .map(|(t, r)| format!("{}:{}", t, r.label()))
            .collect();
        println!("  分词与三态角色: {}", role_pairs.join(" "));
        println!(
            "  问句异常能量={:.3} | 换位冲突数={} | 匹配概念={:?} | 反例={:?} | 回捞分={:?}",
            tr.query_fluency_energy,
            tr.order_conflict_count,
            tr.matched_concepts,
            tr.logic_counterexamples,
            tr.gap_recovery_score
        );
        for (i, h) in out.material_hits.iter().take(3).enumerate() {
            println!(
                "  海马体候选 #{}: {:?} | exact_ord={} | conflict={} | idf={:.2} | surf={:.3} | 「{}」",
                i + 1,
                h.recall_source,
                h.exact_order_match,
                h.order_conflict_detected,
                h.verbatim_idf,
                h.surface_sim,
                h.verbatim_text
            );
        }
    }
}

fn handle_learn(engine: &mut HermitCrabV2, next_pid: &mut usize, payload: &str) {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        println!("用法: /learn <自然语言段落> 或 /learn @<房名> <段落>");
        return;
    }
    let (room_name, text) = if let Some(rest) = trimmed.strip_prefix('@') {
        if let Some(sp) = rest.find(char::is_whitespace) {
            (Some(rest[..sp].trim()), rest[sp..].trim())
        } else {
            (None, trimmed)
        }
    } else {
        (None, trimmed)
    };
    let pid = *next_pid;
    *next_pid += 1;
    let rep = engine.learn_paragraph(pid, text, room_name);
    println!(
        "[在线学习完成] 段落#{} | 切出={}句 | 新记={}句 | 去重跳过={}句 | 抽出因果边={}条",
        rep.paragraph_id,
        rep.clauses_seen,
        rep.new_clauses_memorized,
        rep.duplicate_clauses_skipped,
        rep.extracted_causal_edges.len()
    );
    if !rep.extracted_causal_edges.is_empty() {
        println!("  因果边: {:?}", rep.extracted_causal_edges);
    }
    if let Some((rname, concepts)) = rep.created_logic_room {
        println!("  ★ 新建 0-bit 冻结逻辑房「{}」| 发现概念={:?}", rname, concepts);
    }
}

fn run_cli() {
    let args: Vec<String> = env::args().collect();
    let mut load_path: Option<PathBuf> = None;
    let mut hippo_512_path: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut batch_learns: Vec<String> = Vec::new();
    let mut batch_queries: Vec<String> = Vec::new();
    let mut verbose_trace = true;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--load" if i + 1 < args.len() => {
                load_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--hippo-512" if i + 1 < args.len() => {
                hippo_512_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--learn" if i + 1 < args.len() => {
                batch_learns.push(args[i + 1].clone());
                i += 2;
            }
            "--query" if i + 1 < args.len() => {
                batch_queries.push(args[i + 1].clone());
                i += 2;
            }
            "--brief" => {
                verbose_trace = false;
                i += 1;
            }
            "--help" | "-h" => {
                println!("用法: v2_chat [--load <ckpt.hcv2>] [--hippo-512 <hippo_512d.hcb>] [--learn <段落>]... [--query <问题>]... [--save <out.hcv2>] [--brief]");
                return;
            }
            _ => i += 1,
        }
    }

    let (mut engine, meta) = if let Some(ref p) = load_path {
        let t0 = Instant::now();
        let ckpt = V2FormalCheckpoint::load_from_file(p)
            .unwrap_or_else(|e| panic!("加载权重 {} 失败: {}", p.display(), e));
        let audit = ckpt.audit_0bit();
        println!(
            "===============================================================================\n  HermitCrab V2 整机已冷加载 ({:.2}s) | 文件={}\n  HCV2 v{} | run_id={} | 0-bit全过={} | 词表={}词+{}字 | 冻结壳={} | 逻辑房={} | 记忆={}条\n===============================================================================",
            t0.elapsed().as_secs_f64(),
            p.display(),
            ckpt.version,
            ckpt.run_id,
            audit.all_ok,
            ckpt.word_conv_role.vocab_size(),
            ckpt.char_conv_role.vocab_size(),
            ckpt.role_shells.len(),
            ckpt.logic_rooms.len(),
            ckpt.hippo_bert.as_ref().map(|h| h.episodic.len()).unwrap_or(0)
        );
        let meta = LoadedMeta {
            run_id: ckpt.run_id.clone(),
            profile: ckpt.profile.clone(),
            seed: ckpt.seed,
            total_sentences_trained: ckpt.total_sentences_trained,
            wave_boundaries: ckpt.wave_boundaries.clone(),
        };
        (HermitCrabV2::from_checkpoint(ckpt), meta)
    } else {
        println!("===============================================================================");
        println!("  HermitCrab V2 空整机冷启动（未指定 --load，可用 /learn 现场喂入语料测试）");
        println!("===============================================================================");
        (HermitCrabV2::new(&["己", "引发", "排除"], "己", 20261221), LoadedMeta::default())
    };

    if let Some(ref hp) = hippo_512_path {
        let th = Instant::now();
        engine
            .load_hippo_512(hp)
            .unwrap_or_else(|e| panic!("加载 512D 海马体 {} 失败: {}", hp.display(), e));
        let h5 = engine.hippo_512.as_ref().unwrap();
        println!(
            "  ★ 已挂载 512D 4层海马体 ({:.2}s) | 文件={} | 字表={} | 自举词表={} | null_floor={:.3} | 0-bit={}",
            th.elapsed().as_secs_f64(),
            hp.display(),
            h5.char_vocab_size(),
            h5.bootstrap_vocab_size(),
            h5.surface_null_floor,
            h5.verify_frozen_0bit()
        );
    }

    let mut next_pid = engine.hippo.episodes().len() + 1;

    // Non-interactive scriptable mode if `--learn` or `--query` were supplied
    if !batch_learns.is_empty() || !batch_queries.is_empty() {
        for text in &batch_learns {
            handle_learn(&mut engine, &mut next_pid, text);
        }
        for q in &batch_queries {
            println!("\n> 问题: {}", q);
            print_outcome(q, &engine, verbose_trace);
        }
        if let Some(ref sp) = save_path {
            save_engine(&engine, &meta, sp);
        }
        return;
    }

    print_help();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            print!("hermitcrab> ");
            let _ = stdout.flush();
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        } else if trimmed == "/help" {
            print_help();
        } else if let Some(rest) = trimmed.strip_prefix("/learn") {
            handle_learn(&mut engine, &mut next_pid, rest);
        } else if trimmed == "/rooms" {
            if engine.logic_rooms.is_empty() {
                println!("当前尚无逻辑房（可用 /learn 输入多句因果段落自动生长）。");
            } else {
                for (idx, (name, rm)) in engine.logic_rooms.iter().enumerate() {
                    println!(
                        "  [Room #{}] {} | 概念({}): {:?} | 边数={} | 0-bit={}",
                        idx,
                        name,
                        rm.concepts.len(),
                        rm.concepts,
                        rm.edges.len(),
                        rm.verify_frozen_0bit()
                    );
                }
            }
        } else if trimmed == "/audit" {
            let (ok, ok_n, tot_n) = engine.audit_0bit_integrity();
            println!(
                "[0-bit 完整性审计] all_ok={} ({}/{}) | 海马体记忆={}条 | 逻辑房={}座",
                ok,
                ok_n,
                tot_n,
                engine.hippo_bert.episodic.len(),
                engine.logic_rooms.len()
            );
        } else if let Some(rest) = trimmed.strip_prefix("/trace") {
            match rest.trim() {
                "on" => {
                    verbose_trace = true;
                    println!("详细诊断已开启。");
                }
                "off" => {
                    verbose_trace = false;
                    println!("详细诊断已关闭。");
                }
                _ => println!("用法: /trace on|off"),
            }
        } else if let Some(rest) = trimmed.strip_prefix("/save") {
            let target = rest.trim();
            if target.is_empty() {
                println!("用法: /save <输出路径.hcv2>");
            } else {
                save_engine(&engine, &meta, Path::new(target));
            }
        } else {
            print_outcome(trimmed, &engine, verbose_trace);
        }
        print!("\nhermitcrab> ");
        let _ = stdout.flush();
    }

    if let Some(ref sp) = save_path {
        save_engine(&engine, &meta, sp);
    }
}

fn save_engine(engine: &HermitCrabV2, meta: &LoadedMeta, path: &Path) {
    match engine.to_checkpoint(
        &meta.run_id,
        &meta.profile,
        meta.seed,
        meta.total_sentences_trained,
        meta.wave_boundaries.clone(),
    ) {
        Ok(ckpt) => match ckpt.save_to_file(path) {
            Ok(bytes) => println!(
                "[HCV2 v2 保存成功] {} ({:.2} MB, 0-bit审计={})",
                path.display(),
                (bytes as f64) / (1024.0 * 1024.0),
                ckpt.audit_0bit().all_ok
            ),
            Err(e) => println!("[保存失败] {}", e),
        },
        Err(e) => println!("[导出检查点失败] {}", e),
    }
}

fn main() {
    let builder = std::thread::Builder::new()
        .name("v2-chat-worker".to_string())
        .stack_size(32 * 1024 * 1024);
    let handle = builder.spawn(run_cli).expect("spawn 32MB chat worker");
    handle.join().expect("v2_chat worker panicked");
}
