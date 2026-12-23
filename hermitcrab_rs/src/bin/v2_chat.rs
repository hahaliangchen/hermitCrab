//! Interactive & Scriptable CLI for HermitCrab V2 (`v2_chat`).
//!
//! Boots a live [`HermitCrabV2`] engine from any bit-exact `HCV2 v1/v2` checkpoint (or clean cold
//! start), lets you feed natural-language paragraphs online (`/learn`), ask questions with full
//! per-organ diagnostic traces, inspect `0-bit` integrity (`/audit`), list grown `8×8` logic rooms
//! (`/rooms`), and atomically save incremental memories to a new `HCV2 v2` checkpoint (`/save`).

use hermitcrab_rs::v2::{HermitCrabV2, HippocampusPort, QaResolutionKind, V2FormalCheckpoint};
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
    println!("  <直接自然说话>            日常聊天、直接告诉事实/故事/因果规则（免/learn自动记住并建逻辑房）、多轮追问/改参算题/总结");
    println!("  /learn <段落>             显式在线学习自然语言段落（海马体零遗忘录入 + 自动抽因果建逻辑房）");
    println!("  /learn @<房名> <段落>     指定逻辑房名称进行在线学习");
    println!("  /reset-ctx                清空当前多轮对话短期上下文（不删除任何已记住的事实、RAG 资料或逻辑房）");
    println!("  /rag <文件路径> [上限N]   接入外部资料库(.txt/.md/.tsv/.jsonl)或秒载预编码索引(.hrag)");
    println!("  /save-rag <路径.hrag>     将当前 512D 海马体向量化 RAG 索引落盘，下次毫秒级冷启");
    println!("  /recall <查询>            直接查看 512D 海马体向量化 RAG 召回的 Top-5 原文与来源");
    println!("  /speak <指令原文>         直接调用海马体说话嘴(如 [缩句]... / [扩句]... / [总结]... / [作文]...)");
    println!("  /read <短文> || <问题>    阅读理解细节问答(原文未提及自动拒答)");
    println!("  /judge <原文> || <说法>   阅读理解三分类判断(符合原文 / 与原文矛盾 / 原文未提及)");
    println!("  /summary <短文>           陌生短文主旨概括");
    println!("  /essay <题目或要求>       命题小作文(120~240字起承转合)");
    println!("  /outline <主题> || <要点1 → 要点2>  推理层防跑题闭环提纲成文");
    println!("  /debate on|off            开启/关闭自然语言逻辑答辩润色输出（默认 on）");
    println!("  /rooms                    查看当前全部已冻结 8×8 逻辑房及概念");
    println!("  /audit                    执行全器官 0-bit 物理零遗忘校验");
    println!("  /trace on|off             开启/关闭详细分器官诊断信息");
    println!("  /save <路径.hcv2>         将当前整机状态与新增记忆原子保存为 HCV2 v2");
    println!("  /help                     显示本帮助");
    println!("  /quit                     退出\n");
}

fn print_outcome(query: &str, engine: &mut HermitCrabV2, verbose_trace: bool, debate_mode: bool) {
    let (tag, reply, verify_note, out) = if debate_mode {
        engine.converse_turn(query)
    } else {
        let out = engine.answer_question(query, 5);
        let raw_tag = match out.kind {
            QaResolutionKind::OrderConflictRejected => "换位冲突拦截",
            QaResolutionKind::LogicMultiHopVerified => "8×8逻辑房验真",
            QaResolutionKind::GapRecoveredFromHippocampus => "q_gap反向伏笔回捞",
            QaResolutionKind::HippocampusVerbatim => "海马体向量RAG召回",
            QaResolutionKind::AbstainedEmpty => "诚实拒答∅",
        };
        let ans = out.answer.clone();
        (raw_tag, ans, "原始模式".to_string(), out)
    };
    println!("\n[{}] {}", tag, reply);
    let tr = &out.trace;
    println!(
        "  诊断摘要: 耗时={}µs | {} | 海马体命中={} (来源={:?}, idf={:.2}, surf={:.3}/底={:.3}) | 逻辑房={:?} | viol={:?}",
        tr.latency_us,
        verify_note,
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
    let pid = engine.dialogue.next_paragraph_id.max(*next_pid);
    *next_pid = pid + 1;
    engine.dialogue.next_paragraph_id = pid + 1;
    let rep = engine.learn_paragraph(pid, text, room_name);
    if let Some(ref h5) = engine.hippo_512 {
        if h5.episodic.len() > 0 {
            engine.dialogue.active_passage_entry_id = Some(h5.episodic.len() - 1);
            engine.dialogue.active_passage_text = Some(text.to_string());
        }
    }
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
    let mut realizer_path: Option<PathBuf> = None;
    let mut math_hippo_path: Option<PathBuf> = None;
    let mut math_kb_path: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut rag_paths: Vec<PathBuf> = Vec::new();
    let mut save_rag_path: Option<PathBuf> = None;
    let mut rag_limit: usize = 1000;
    let mut batch_learns: Vec<String> = Vec::new();
    let mut batch_queries: Vec<String> = Vec::new();
    let mut verbose_trace = true;
    let mut debate_mode = true;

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
            "--realizer" if i + 1 < args.len() => {
                realizer_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--math-hippo" if i + 1 < args.len() => {
                math_hippo_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--math-kb" if i + 1 < args.len() => {
                math_kb_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rag" if i + 1 < args.len() => {
                rag_paths.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rag-limit" if i + 1 < args.len() => {
                rag_limit = args[i + 1].parse().unwrap_or(rag_limit);
                i += 2;
            }
            "--save-rag" if i + 1 < args.len() => {
                save_rag_path = Some(PathBuf::from(&args[i + 1]));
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
            "--raw" => {
                debate_mode = false;
                i += 1;
            }
            "--help" | "-h" => {
                println!("用法: v2_chat [--load <ckpt.hcv2>] [--hippo-512 <hippo_512d.hcb>] [--realizer <realizer_v3.hcr>] [--rag <知识库文件>]... [--rag-limit <N>] [--learn <段落>]... [--query <问题>]... [--save <out.hcv2>] [--brief] [--raw]");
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

    if let Some(ref rp) = realizer_path {
        let tr = Instant::now();
        engine
            .load_realizer_hcr3(rp)
            .unwrap_or_else(|e| panic!("加载 HCR3 说话嘴 {} 失败: {}", rp.display(), e));
        let rz = engine.hippo_512.as_ref().unwrap().realizer.as_ref().unwrap();
        println!(
            "  ★ 已挂载海马体说话嘴 HCR3 ({:.2}s) | 文件={} | {}L×{}D | vocab={} | max_len={} | 0-bit={}",
            tr.elapsed().as_secs_f64(),
            rp.display(),
            rz.n_layers,
            rz.d_model,
            rz.vocab_size,
            rz.max_len,
            rz.verify_frozen_0bit()
        );
    }

    if let Some(ref mp) = math_hippo_path {
        let tm = Instant::now();
        let kb_cnt = engine
            .load_math_hippo_hcr3(mp, math_kb_path.as_deref())
            .unwrap_or_else(|e| panic!("加载数学海马体#2 {} 失败: {}", mp.display(), e));
        println!(
            "  ★ 已热插数学海马体#2 ({:.2}s) | 文件={} | 教材概念={}条 | 0-bit={}",
            tm.elapsed().as_secs_f64(),
            mp.display(),
            kb_cnt,
            engine.math_hippo.as_ref().map(|m| m.verify_frozen_0bit()).unwrap_or(false)
        );
    }

    for rp in &rag_paths {
        let tr = Instant::now();
        match engine.load_rag_knowledge_file(rp, rag_limit) {
            Ok((added, tot)) => println!(
                "  ★ 已接入海马体向量化 RAG 资料库 ({:.2}s) | 文件={} | 新增={}条 | 海马体总条目={}条",
                tr.elapsed().as_secs_f64(),
                rp.display(),
                added,
                tot
            ),
            Err(e) => println!("  ✕ 加载 RAG 资料库 {} 失败: {}", rp.display(), e),
        }
    }

    if let Some(ref srp) = save_rag_path {
        match engine.save_rag_index_file(srp) {
            Ok(bytes) => println!(
                "  ★ 向量化 RAG 索引已落盘: {} ({:.2} KB)",
                srp.display(),
                (bytes as f64) / 1024.0
            ),
            Err(e) => println!("  ✕ 保存 RAG 索引失败: {}", e),
        }
    }

    let mut next_pid = engine.hippo.episodes().len() + 1;

    // Non-interactive scriptable mode if `--learn` or `--query` were supplied
    if !batch_learns.is_empty() || !batch_queries.is_empty() {
        for text in &batch_learns {
            handle_learn(&mut engine, &mut next_pid, text);
        }
        for q in &batch_queries {
            println!("\n> 输入: {}", q);
            print_outcome(q, &mut engine, verbose_trace, debate_mode);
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
        } else if trimmed == "/reset-ctx" {
            engine.reset_dialogue_context();
            println!("[已清空多轮对话短期上下文] 已记住的事实、RAG 知识库与 8×8 逻辑房全部保持 0-bit 完好。");
        } else if let Some(rest) = trimmed.strip_prefix("/learn") {
            handle_learn(&mut engine, &mut next_pid, rest);
        } else if let Some(rest) = trimmed.strip_prefix("/save-rag") {
            let target = rest.trim();
            if target.is_empty() {
                println!("用法: /save-rag <输出路径.hrag>");
            } else {
                match engine.save_rag_index_file(Path::new(target)) {
                    Ok(bytes) => println!(
                        "[RAG 索引落盘成功] {} ({:.2} KB)",
                        target,
                        (bytes as f64) / 1024.0
                    ),
                    Err(e) => println!("[RAG 索引落盘失败] {}", e),
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("/rag") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.is_empty() {
                println!("用法: /rag <知识库文件路径> [最多导入条数]");
            } else {
                let lim = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(rag_limit);
                let tr = Instant::now();
                match engine.load_rag_knowledge_file(Path::new(parts[0]), lim) {
                    Ok((added, tot)) => println!(
                        "[海马体向量化 RAG 导入完成] 耗时={:.2}s | 新增={}条 | 海马体总记忆={}条",
                        tr.elapsed().as_secs_f64(),
                        added,
                        tot
                    ),
                    Err(e) => println!("[RAG 导入失败] {}", e),
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("/recall") {
            let q = rest.trim();
            if q.is_empty() {
                println!("用法: /recall <查询内容>");
            } else {
                let hits = engine.recall_and_verify_qa(q, 5);
                if hits.is_empty() {
                    println!("[向量 RAG 召回] ∅（未命中超过底噪门槛的资料）");
                } else {
                    for (idx, h) in hits.iter().enumerate() {
                        let src = engine.rag_source_of(h.entry_id).unwrap_or("在线记忆");
                        println!(
                            "  #{} [{:?}] surf={:.3} | idf={:.2} | 来源={} | 「{}」",
                            idx + 1,
                            h.recall_source,
                            h.surface_sim,
                            h.verbatim_idf,
                            src,
                            h.verbatim_text
                        );
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("/speak") {
            let p = rest.trim();
            if p.is_empty() {
                println!("用法: /speak [缩句]原句 | [扩句]骨架 | [总结]段落 | [命题作文]题目");
            } else if let Some(ref h5) = engine.hippo_512 {
                let ts = Instant::now();
                match h5.speak_prompt(p, 210) {
                    Some(out) => println!("[海马体说话嘴 {}ms] {}", ts.elapsed().as_millis(), out),
                    None => println!("未挂载 --realizer <HCR3> 说话嘴。"),
                }
            } else {
                println!("请先通过 --hippo-512 挂载 512D 海马体。");
            }
        } else if let Some(rest) = trimmed.strip_prefix("/read") {
            let body = rest.trim();
            if let Some((passage, q)) = body.split_once("||") {
                if let Some(ref h5) = engine.hippo_512 {
                    let prompt = format!("[阅读问答] 短文:{} | 问题:{}", passage.trim(), q.trim());
                    let ts = Instant::now();
                    match h5.speak_prompt(&prompt, 128) {
                        Some(out) => println!("[阅读理解问答 {}ms] {}", ts.elapsed().as_millis(), out),
                        None => println!("未挂载 --realizer 说话嘴。"),
                    }
                } else {
                    println!("请先挂载 --hippo-512。");
                }
            } else {
                println!("用法: /read <短文> || <问题>");
            }
        } else if let Some(rest) = trimmed.strip_prefix("/judge") {
            let body = rest.trim();
            if let Some((p, h)) = body.split_once("||") {
                if let Some(ref h5) = engine.hippo_512 {
                    let prompt = format!("[阅读判断] 原文:{} | 说法:{}", p.trim(), h.trim());
                    let ts = Instant::now();
                    match h5.speak_prompt(&prompt, 84) {
                        Some(out) => println!("[阅读理解判断 {}ms] {}", ts.elapsed().as_millis(), out),
                        None => println!("未挂载 --realizer 说话嘴。"),
                    }
                } else {
                    println!("请先挂载 --hippo-512。");
                }
            } else {
                println!("用法: /judge <原文> || <说法>");
            }
        } else if let Some(rest) = trimmed.strip_prefix("/summary") {
            let body = rest.trim();
            if body.is_empty() {
                println!("用法: /summary <短文>");
            } else if let Some(ref h5) = engine.hippo_512 {
                let prompt = format!("[总结]请用一句话概括下面短文的主旨：{}", body);
                let ts = Instant::now();
                match h5.speak_prompt(&prompt, 96) {
                    Some(out) => println!("[主旨概括 {}ms] {}", ts.elapsed().as_millis(), out),
                    None => println!("未挂载 --realizer 说话嘴。"),
                }
            } else {
                println!("请先挂载 --hippo-512。");
            }
        } else if let Some(rest) = trimmed.strip_prefix("/essay") {
            let body = rest.trim();
            if body.is_empty() {
                println!("用法: /essay <作文题目或要求>");
            } else if let Some(ref h5) = engine.hippo_512 {
                let prompt = format!("[命题作文]{}", body);
                let ts = Instant::now();
                match h5.speak_prompt(&prompt, 220) {
                    Some(out) => println!("[命题作文 {}ms]\n{}", ts.elapsed().as_millis(), out),
                    None => println!("未挂载 --realizer 说话嘴。"),
                }
            } else {
                println!("请先挂载 --hippo-512。");
            }
        } else if let Some(rest) = trimmed.strip_prefix("/outline") {
            let body = rest.trim();
            if body.is_empty() {
                println!("用法: /outline <主题> || <要点1 → 要点2 → 要点3>");
            } else {
                let (theme, beats_raw) = if let Some((th, b)) = body.split_once("||") {
                    (th.trim(), b.trim())
                } else {
                    let first = body.split('→').next().unwrap_or(body).trim();
                    (first, body)
                };
                let beats: Vec<String> = beats_raw
                    .split('→')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let (essay, audit) = engine.compose_essay_closed_loop(theme, &beats);
                println!("[闭环提纲成文] {}\n  {}", essay, audit);
            }
        } else if let Some(rest) = trimmed.strip_prefix("/debate") {
            match rest.trim() {
                "on" => {
                    debate_mode = true;
                    println!("自然语言逻辑答辩输出已开启。");
                }
                "off" => {
                    debate_mode = false;
                    println!("已切回紧凑原始结论模式。");
                }
                _ => println!("用法: /debate on|off"),
            }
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
            let h_mem = engine
                .hippo_512
                .as_ref()
                .map(|h| h.episodic.len())
                .unwrap_or_else(|| engine.hippo_bert.episodic.len());
            println!(
                "[0-bit 完整性审计] all_ok={} ({}/{}) | 海马体记忆/RAG={}条 | 逻辑房={}座",
                ok,
                ok_n,
                tot_n,
                h_mem,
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
            print_outcome(trimmed, &mut engine, verbose_trace, debate_mode);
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
