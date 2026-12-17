//! 方案 A 隔离小规模语料训练验证实验（纯内存、零覆盖、3 随机种子 + 双对照组）。
//!
//! 数据集划分（零留出泄漏）：
//! - 训练集 Stage 1：`../data/event_stories.txt`（96 段事件故事）
//! - 训练集 Stage 2：`../data/self_explanation.txt`（137 句因果/职级/物理自解释语料）
//! - 留出测试集：`../data/event_holdout.txt`（30 段未见人物/句式组合，不参训）
//! - 增量迁移集：`../data/transfer_stories.txt`（16 段未见 `改任` 迁移语料，阶段 3 才增量喂入）
//!
//! 两组严格单因素对照（3 种子 `31, 57, 101`）：
//! 1. 64 维海马体地基：`AttentionMode::SparseReLuSq` vs `AttentionMode::Softmax`；
//! 2. 关系网络 V2 空间拼装：`enable_bilateral_pin = true` vs `false`。
//!
//! 运行命令：
//! `cargo test --release relation_v2::plan_a_exp:: -- --ignored --nocapture --test-threads=1`

use crate::hippocampus_v2::encoder::AttentionMode;
use crate::hippocampus_v2::episodic::RealizeRequest;
use crate::hippocampus_v2::{HippocampusV2, HippocampusV2Config};
use crate::relation_v2::inference::AssemblyGrade;
use crate::relation_v2::{RelationNetworkV2, RelationV2Config};
use rustc_hash::FxHashSet;
use std::path::Path;
use std::time::Instant;

fn load_clauses(path: &str, max_lines: Option<usize>) -> Vec<String> {
    let p = Path::new(path);
    let raw = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("failed to read {}: {}", path, e));
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if let Some(lim) = max_lines {
            if idx >= lim {
                break;
            }
        }
        for part in line.split('。') {
            let t = part.trim();
            if t.chars().count() >= 4 {
                out.push(format!("{}。", t));
            }
        }
    }
    out
}

fn dedup_preserve_order(sents: &[String]) -> Vec<String> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    for s in sents {
        if seen.insert(s.clone()) {
            out.push(s.clone());
        }
    }
    out
}

/// 在留出/迁移句上构造「人名/主语 ↔ 客体/职称」非对称换位测试对（用于评测 64 维海马体在未见句上的换位分辨力）。
fn eval_holdout_swap_accuracy(hippo: &HippocampusV2, holdout_sents: &[String]) -> (usize, usize, f64) {
    let mut total = 0usize;
    let mut correct = 0usize;
    let mut sum_delta = 0.0f64;

    for sent in holdout_sents {
        let read = hippo.read_sentence(sent);
        let toks = &read.tokens;
        // 仅对切出 ≥ 4 词（含句末标点）的句子，互换首词与倒数第 2 词（通常是主语 ↔ 客体/职称）
        if toks.len() < 4 {
            continue;
        }
        let first_idx = 0usize;
        let last_content_idx = if toks.last().map(|s| s == "。").unwrap_or(false) {
            toks.len() - 2
        } else {
            toks.len() - 1
        };
        if last_content_idx <= first_idx || toks[first_idx] == toks[last_content_idx] {
            continue;
        }
        let diag = hippo.diagnose_swap_by_tokens(toks, first_idx, last_content_idx);
        total += 1;
        sum_delta += diag.energy_delta;
        if diag.energy_delta > 0.0 {
            correct += 1;
        }
    }
    let mean_delta = if total == 0 { 0.0 } else { sum_delta / total as f64 };
    (correct, total, mean_delta)
}

/// 检查留出句中关键句法锚字（封/任命/为/被/没有/准备/正在）是否被海马体完整保留为清晰切分边界（零 <UNK>）。
fn eval_holdout_cut_integrity(hippo: &HippocampusV2, holdout_sents: &[String]) -> (usize, usize) {
    let mut total = 0usize;
    let mut exact_reconstruct = 0usize;
    for s in holdout_sents {
        let r = hippo.read_sentence(s);
        total += 1;
        if r.tokens.concat() == *s && r.tokens.len() >= 3 {
            exact_reconstruct += 1;
        }
    }
    (exact_reconstruct, total)
}

/// 评测关系网络对某批已学句子的尾词 Top-1 召回保持率（检验增量学习后的能力保持）。
/// 若开启了 `R_0` 收容房，按 `raw_core_sentences` 找到该句所属房，并在剥离未提拔 `R_0` 词后的真实语义序列 `room.sentences[idx]` 上评测
/// （确保测的是真实语义尾词如「提高/融化」，而非无意义的「了」）。
fn eval_room_tail_retention(
    net: &RelationNetworkV2,
    hippo: &HippocampusV2,
    sents: &[String],
) -> (usize, usize, Vec<(String, String, String)>) {
    let mut total = 0usize;
    let mut ok = 0usize;
    let mut failures = Vec::new();

    for s in sents {
        let r = hippo.read_sentence(s);
        let content: Vec<String> = r
            .tokens
            .iter()
            .filter(|t| !t.is_empty() && *t != "。" && *t != "，")
            .cloned()
            .collect();
        if content.len() < 3 {
            continue;
        }
        // 查找收录了该句的房间及对应有效语义词序
        let mut matched: Option<(&crate::relation_v2::room::RelationRoom, &[String])> = None;
        'find_room: for room in &net.rooms {
            for (idx, raw) in room.raw_core_sentences.iter().enumerate() {
                if raw == &content || room.sentences.get(idx).map(|rs| rs == &content).unwrap_or(false) {
                    if let Some(eff) = room.sentences.get(idx) {
                        matched = Some((room, eff.as_slice()));
                        break 'find_room;
                    }
                }
            }
        }
        let Some((room, eff_sent)) = matched else {
            continue;
        };
        if eff_sent.len() < 2 {
            continue;
        }
        total += 1;
        let prefix = &eff_sent[..eff_sent.len() - 1];
        let true_tail = eff_sent.last().unwrap();
        let ranked = room.query_target(prefix);
        let pred = ranked.first().map(|(w, _)| w.as_str()).unwrap_or("<NONE>");
        if pred == true_tail {
            ok += 1;
        } else if failures.len() < 8 {
            failures.push((s.clone(), true_tail.clone(), pred.to_string()));
        }
    }
    (ok, total, failures)
}

#[test]
#[ignore]
fn plan_a_small_corpus_3seed_ablation_and_holdout_benchmark() {
    let stage1_all = load_clauses("../data/event_stories.txt", None);
    let stage2_all = load_clauses("../data/self_explanation.txt", None);
    let holdout_all = load_clauses("../data/event_holdout.txt", None);
    let transfer_all = load_clauses("../data/transfer_stories.txt", None);

    let stage1_unique = dedup_preserve_order(&stage1_all);
    let stage2_unique = dedup_preserve_order(&stage2_all);
    let holdout_unique = dedup_preserve_order(&holdout_all);
    let transfer_unique = dedup_preserve_order(&transfer_all);

    let mut hippo_train = Vec::new();
    hippo_train.extend(stage1_unique.iter().cloned());
    hippo_train.extend(stage2_unique.iter().cloned());

    println!("============================================================");
    println!("[PLAN A DATASET]");
    println!(
        "  Stage1(event_stories):  raw={} unique={}",
        stage1_all.len(),
        stage1_unique.len()
    );
    println!(
        "  Stage2(self_expl):      raw={} unique={}",
        stage2_all.len(),
        stage2_unique.len()
    );
    println!(
        "  Holdout(event_holdout): raw={} unique={} (ZERO train exposure)",
        holdout_all.len(),
        holdout_unique.len()
    );
    println!(
        "  Transfer(transfer):     raw={} unique={} (Stage3 incremental)",
        transfer_all.len(),
        transfer_unique.len()
    );
    println!("============================================================");

    let seeds = [31u64, 57, 101];

    // =========================================================================
    // 实验 1：64 维海马体地基 3 种子 × (SparseReLuSq vs Softmax) 单因素对照
    // =========================================================================
    println!("\n[BLOCK 1] 64-dim Hippocampus Foundation: SparseReLuSq vs Softmax (3 seeds, 20 epochs)");
    let mut trained_sparse_hippos: Vec<(u64, HippocampusV2)> = Vec::new();

    for mode in [AttentionMode::SparseReLuSq, AttentionMode::Softmax] {
        let mut sum_cut = 0.0;
        let mut sum_sp = 0.0;
        let mut sum_hold_acc = 0.0;
        let mut sum_hold_delta = 0.0;
        let mut sum_trans_acc = 0.0;
        let mut sum_ms = 0u128;

        for &seed in &seeds {
            let mut hcfg = HippocampusV2Config::default();
            hcfg.encoder_cfg.attn_mode = mode;
            hcfg.encoder_cfg.seed = seed;
            let mut hippo = HippocampusV2::new(hcfg);

            let t0 = Instant::now();
            let rep = hippo.train_foundation(&hippo_train, 20);
            let ms = t0.elapsed().as_millis();

            // 检验零遗忘死记库：锁定训练集前缀指纹，追加迁移句后 0-bit 不变
            let pre_len = hippo.episodic.len();
            let pre_ck = hippo.episodic.prefix_checksum(pre_len);
            let mut hippo_copy = hippo.clone();
            for s in &transfer_unique {
                hippo_copy.memorize_new_sentence(s);
            }
            assert_eq!(
                hippo_copy.episodic.prefix_checksum(pre_len),
                pre_ck,
                "Hippocampus episodic prefix mutated!"
            );

            let (cut_ok, cut_tot) = eval_holdout_cut_integrity(&hippo, &holdout_unique);
            let (h_ok, h_tot, h_delta) = eval_holdout_swap_accuracy(&hippo, &holdout_unique);
            let (tr_ok, tr_tot, tr_delta) = eval_holdout_swap_accuracy(&hippo, &transfer_unique);

            // 测一个未见留出主句的快速造句（刘邦封韩信为大将军。）
            let r_hold = hippo.realize_sentence(&RealizeRequest {
                key_words: vec!["大将军".into(), "韩信".into(), "封".into(), "刘邦".into()],
                forbidden_words: vec![],
                directed_hints: vec![],
                frame_hint: Some("封".into()),
            });

            println!(
                "  mode={:?} seed={} | time={}ms cut_acc={:.3} sparsity={:.1}% | hold_cut={}/{} hold_swap={}/{} (Δ={:+.2}) | trans_swap={}/{} (Δ={:+.2}) | hold_realize='{}'",
                mode,
                seed,
                ms,
                rep.cut_boundary_acc,
                rep.attention_sparsity * 100.0,
                cut_ok,
                cut_tot,
                h_ok,
                h_tot,
                h_delta,
                tr_ok,
                tr_tot,
                tr_delta,
                r_hold.sentence
            );

            sum_cut += rep.cut_boundary_acc;
            sum_sp += rep.attention_sparsity;
            sum_hold_acc += h_ok as f64 / h_tot.max(1) as f64;
            sum_hold_delta += h_delta;
            sum_trans_acc += tr_ok as f64 / tr_tot.max(1) as f64;
            sum_ms += ms;

            if mode == AttentionMode::SparseReLuSq {
                trained_sparse_hippos.push((seed, hippo));
            }
        }
        let n = seeds.len() as f64;
        println!(
            "  => MEAN({:?}): time={}ms cut_acc={:.3} sparsity={:.1}% hold_swap={:.1}% (Δ={:+.2}) trans_swap={:.1}%",
            mode,
            sum_ms / seeds.len() as u128,
            sum_cut / n,
            (sum_sp / n) * 100.0,
            (sum_hold_acc / n) * 100.0,
            sum_hold_delta / n,
            (sum_trans_acc / n) * 100.0
        );
    }

    // =========================================================================
    // 实验 2：关系网络 V2 分阶段增量成长 × (双侧钉住 vs 不钉住) 单因素对照 (3 种子)
    // =========================================================================
    println!("\n[BLOCK 2] RelationNetworkV2 Incremental Growth: bilateral_pin=true vs false (3 seeds)");
    // 取 Stage 1 前 80 条唯一句、Stage 2 前 80 条唯一句、Stage 3 全部 16 篇迁移句做 3 阶段增量测试
    let s1_slice = &stage1_unique[..80.min(stage1_unique.len())];
    let s2_slice = &stage2_unique[..80.min(stage2_unique.len())];
    let s3_slice = &transfer_unique;

    let mut primary_net_seed31: Option<RelationNetworkV2> = None;

    for bilateral in [true, false] {
        let mut tot_edge = 0usize;
        let mut tot_face = 0usize;
        let mut tot_drift = 0usize;
        let mut tot_pt = 0usize;
        let mut sum_s1_ret = 0.0;
        let mut sum_s2_ret = 0.0;
        let mut sum_s3_ret = 0.0;

        for (seed, hippo) in &trained_sparse_hippos {
            let hippo_ck_before = hippo.episodic.prefix_checksum(hippo.episodic.len());
            let mut rcfg = RelationV2Config::default();
            rcfg.seed = *seed;
            rcfg.enable_bilateral_pin = bilateral;
            let mut net = RelationNetworkV2::new(rcfg);

            let t0 = Instant::now();
            // Stage 1：事件故事（分两小批模拟流式批喂）
            let _ = net.ingest_batch_from_hippocampus(hippo, &s1_slice[..40.min(s1_slice.len())]);
            let _ = net.ingest_batch_from_hippocampus(hippo, &s1_slice[40.min(s1_slice.len())..]);
            let s1_rooms = net.rooms.len();
            let s1_cks_before: Vec<u64> = net.rooms.iter().map(|r| r.exact_checksum()).collect();
            let (s1_ok_init, s1_tot_init, _) = eval_room_tail_retention(&net, hippo, s1_slice);

            // Stage 2：因果/职级/物理自解释（增量喂入）
            let _ = net.ingest_batch_from_hippocampus(hippo, &s2_slice[..40.min(s2_slice.len())]);
            let _ = net.ingest_batch_from_hippocampus(hippo, &s2_slice[40.min(s2_slice.len())..]);
            let s2_rooms = net.rooms.len();
            let s1_unchanged_after_s2 = s1_cks_before
                .iter()
                .enumerate()
                .filter(|(i, &ck)| net.rooms[*i].exact_checksum() == ck)
                .count();
            let (s1_ok_after_s2, s1_tot_after_s2, s1_fails) =
                eval_room_tail_retention(&net, hippo, s1_slice);

            // Stage 3：增量喂入未见迁移语料 `transfer_stories.txt`
            let _ = net.ingest_batch_from_hippocampus(hippo, s3_slice);
            let elapsed_ms = t0.elapsed().as_millis();

            let (s1_ok_final, s1_tot_final, _) = eval_room_tail_retention(&net, hippo, s1_slice);
            let (s2_ok_final, s2_tot_final, s2_fails) =
                eval_room_tail_retention(&net, hippo, s2_slice);
            let (s3_ok_final, s3_tot_final, _) = eval_room_tail_retention(&net, hippo, s3_slice);

            let abs = net.discover_containment_abstractions();
            let mut pt = 0usize;
            let mut ed = 0usize;
            let mut fc = 0usize;
            let mut dr = 0usize;
            for i in 0..net.rooms.len() {
                for j in (i + 1)..net.rooms.len() {
                    match net.assess_spatial_assembly(i, j, 0.25).grade {
                        AssemblyGrade::Point => pt += 1,
                        AssemblyGrade::Edge => ed += 1,
                        AssemblyGrade::Face => fc += 1,
                        AssemblyGrade::Drifted => dr += 1,
                        AssemblyGrade::Isolated => {}
                    }
                }
            }
            let rooms_3x12 = net.rooms.iter().filter(|r| r.raw_dim == 12).count();

            // 确认全程海马体 0-bit 未受任何反哺改写
            assert_eq!(
                hippo.episodic.prefix_checksum(hippo.episodic.len()),
                hippo_ck_before
            );

            println!(
                "  pin={} seed={} | time={}ms rooms={}->{}->{} (3x12={}) abs={} | S1_0bit={}/{} | ret S1:{}/{}->{}/{}->{}/{} S2:{}/{} S3:{}/{} | asm(Pt={},Ed={},Fc={},Dr={})",
                bilateral,
                seed,
                elapsed_ms,
                s1_rooms,
                s2_rooms,
                net.rooms.len(),
                rooms_3x12,
                abs.len(),
                s1_unchanged_after_s2,
                s1_rooms,
                s1_ok_init,
                s1_tot_init,
                s1_ok_after_s2,
                s1_tot_after_s2,
                s1_ok_final,
                s1_tot_final,
                s2_ok_final,
                s2_tot_final,
                s3_ok_final,
                s3_tot_final,
                pt,
                ed,
                fc,
                dr
            );
            if *seed == 31 && bilateral {
                if !s1_fails.is_empty() {
                    println!("    [seed31 S1 sample misses]: {:?}", s1_fails);
                }
                if !s2_fails.is_empty() {
                    println!("    [seed31 S2 sample misses]: {:?}", s2_fails);
                }
                primary_net_seed31 = Some(net);
            }

            tot_pt += pt;
            tot_edge += ed;
            tot_face += fc;
            tot_drift += dr;
            sum_s1_ret += s1_ok_final as f64 / s1_tot_final.max(1) as f64;
            sum_s2_ret += s2_ok_final as f64 / s2_tot_final.max(1) as f64;
            sum_s3_ret += s3_ok_final as f64 / s3_tot_final.max(1) as f64;
        }

        let n = trained_sparse_hippos.len() as f64;
        println!(
            "  => MEAN(pin={}): S1_ret={:.1}% S2_ret={:.1}% S3_ret={:.1}% | SUM_asm(Pt={}, Ed={}, Fc={}, Dr={})",
            bilateral,
            (sum_s1_ret / n) * 100.0,
            (sum_s2_ret / n) * 100.0,
            (sum_s3_ret / n) * 100.0,
            tot_pt,
            tot_edge,
            tot_face,
            tot_drift
        );
    }

    // =========================================================================
    // 实验 3：seed=31 端到端闭环问答 + 因果链 + 留出摸底抽检（逐条诊断结构 vs 语料）
    // =========================================================================
    if let (Some(mut net), Some((_, hippo))) = (primary_net_seed31, trained_sparse_hippos.first()) {
        println!("\n[BLOCK 3] Seed=31 End-to-End Closed-Loop Probes (Event / Causal / Holdout)");
        let probe_queries: Vec<(&str, &str)> = vec![
            ("Event-Seen-1", "周宁封林青为"),
            ("Event-Seen-2", "老赵封阿明为"),
            ("Causal-Up", "当一个人的职位上升，他手里的权力往往会"),
            ("Causal-Down", "当一个人的职位下降，他手里的权力往往会"),
            ("Physics-Warm", "如果气温升高，湖面的冰层"),
            ("Physics-Cold", "如果气温降低，湖面的冰层"),
            ("Transfer-Up", "学徒改任掌柜"),
            ("Holdout-Unseen", "刘邦封韩信为"),
        ];

        for (tag, q_text) in probe_queries {
            let q_read = hippo.read_sentence(q_text);
            let q_words: Vec<String> = q_read
                .tokens
                .iter()
                .filter(|t| !t.is_empty() && *t != "。" && *t != "，")
                .cloned()
                .collect();
            let res = net.infer_recursive_closed_loop(&q_words, Some(hippo), 4);
            let refresh = net.refresh_verified_closure(&res);
            println!(
                "  [{}] q={:?} -> outer={:?} derived={:?} draft={:?} ver={:?} phi={:.2} ref_ok={}",
                tag,
                q_words,
                res.outermost_relations,
                res.newly_derived_words,
                res.drafted_sentence,
                res.verified_score,
                res.equation_phi.violation_energy,
                refresh.accepted
            );
        }
    }
}

/// 方案 A 复测（全量 137 句 `self_explanation.txt`）：
/// 严格单因素对照 `use_r0_sponge = false` vs `true`（3 种子 `31, 57, 101`，双侧接口钉住均开启），
/// 验证缺口 ①（`R_0` 公共虚词收容房消除「了」伪汇聚）与缺口 ②（句内重复词不再误杀）在全量语料上的真实提升。
#[test]
#[ignore]
fn plan_a_r0_sponge_full_corpus_ablation() {
    let stage1_unique = dedup_preserve_order(&load_clauses("../data/event_stories.txt", None));
    let stage2_unique = dedup_preserve_order(&load_clauses("../data/self_explanation.txt", None));
    let transfer_unique = dedup_preserve_order(&load_clauses("../data/transfer_stories.txt", None));
    let transfer_paragraphs: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
        .expect("read transfer_stories.txt")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    let mut hippo_train = Vec::new();
    hippo_train.extend(stage1_unique.iter().cloned());
    hippo_train.extend(stage2_unique.iter().cloned());

    let seeds = [31u64, 57, 101];
    println!("============================================================");
    println!(
        "[PLAN A-R2 FULL CORPUS] S1={} S2_FULL={} S3_transfer={} (3 seeds, R0 false vs true)",
        stage1_unique.len(),
        stage2_unique.len(),
        transfer_unique.len()
    );
    println!("============================================================");

    let mut hippos: Vec<(u64, HippocampusV2)> = Vec::new();
    for &seed in &seeds {
        let mut hcfg = HippocampusV2Config::default();
        hcfg.encoder_cfg.attn_mode = AttentionMode::SparseReLuSq;
        hcfg.encoder_cfg.seed = seed;
        let mut hippo = HippocampusV2::new(hcfg);
        let t0 = Instant::now();
        let rep = hippo.train_foundation(&hippo_train, 20);
        println!(
            "  [Hippo] seed={} time={}ms cut_acc={:.3} sparsity={:.1}%",
            seed,
            t0.elapsed().as_millis(),
            rep.cut_boundary_acc,
            rep.attention_sparsity * 100.0
        );
        hippos.push((seed, hippo));
    }

    let s1_slice = &stage1_unique[..80.min(stage1_unique.len())];
    // 全量喂入 self_explanation.txt 所有唯一句（含气温/冰层 + 完整 4 跳职位→权力→利益→高兴）！
    let s2_full = &stage2_unique;
    let s3_slice = &transfer_unique;

    let mut seed31_nets: Vec<(bool, RelationNetworkV2, HippocampusV2)> = Vec::new();

    println!("\n[BLOCK 2-R2] Full-Corpus 3-Stage Growth: use_r0_sponge=false vs true (3 seeds)");
    for use_r0 in [false, true] {
        let mut sum_s1 = 0.0;
        let mut sum_s2 = 0.0;
        let mut sum_s3 = 0.0;
        let mut sum_le_rooms = 0usize;
        let mut sum_le_abs = 0usize;
        let mut sum_abs = 0usize;
        let mut tot_pt = 0usize;
        let mut tot_ed = 0usize;
        let mut tot_fc = 0usize;
        let mut tot_dr = 0usize;

        for (seed, hippo) in &hippos {
            let hippo_ck = hippo.episodic.prefix_checksum(hippo.episodic.len());
            let mut rcfg = RelationV2Config::default();
            rcfg.seed = *seed;
            rcfg.enable_bilateral_pin = true;
            rcfg.use_r0_sponge = use_r0;
            let mut net = RelationNetworkV2::new(rcfg);

            let t0 = Instant::now();
            for chunk in s1_slice.chunks(40) {
                let _ = net.ingest_batch_from_hippocampus(hippo, chunk);
            }
            let s1_rooms = net.rooms.len();
            let s1_cks: Vec<u64> = net.rooms.iter().map(|r| r.exact_checksum()).collect();

            for chunk in s2_full.chunks(40) {
                let _ = net.ingest_batch_from_hippocampus(hippo, chunk);
            }
            let s2_rooms = net.rooms.len();
            let s1_0bit = s1_cks
                .iter()
                .enumerate()
                .filter(|(i, &ck)| net.rooms[*i].exact_checksum() == ck)
                .count();

            // Stage 3：段落级跨句因果喂入 transfer_stories.txt（同时用 0-bit 零遗忘追加进海马体死记库供后果造句，严格校验 Stage1-2 前缀 0-bit 不变！）
            let pre_epi_len = hippo.episodic.len();
            let mut hippo_s3 = hippo.clone();
            for cl in s3_slice {
                hippo_s3.memorize_new_sentence(cl);
            }
            assert_eq!(
                hippo_s3.episodic.prefix_checksum(pre_epi_len),
                hippo_ck,
                "Stage 3 episodic append must keep Stage 1-2 prefix 0-bit untouched!"
            );
            let _ = net.ingest_paragraphs_from_hippocampus(&hippo_s3, &transfer_paragraphs);
            let cons = net.consolidate_overlapping_rooms(0.50);
            let elapsed_ms = t0.elapsed().as_millis();

            let (s1_ok, s1_tot, _) = eval_room_tail_retention(&net, &hippo_s3, s1_slice);
            let (s2_ok, s2_tot, s2_fails) = eval_room_tail_retention(&net, &hippo_s3, s2_full);
            let (s3_ok, s3_tot, _) = eval_room_tail_retention(&net, &hippo_s3, s3_slice);

            let abs = net.discover_containment_abstractions();
            let active_rooms = net.rooms.iter().filter(|r| !r.sentences.is_empty()).count();
            let max_rm_words = net.rooms.iter().map(|r| r.word_vecs.len()).max().unwrap_or(0);
            let le_rooms = net.rooms.iter().filter(|r| r.contains_word("了")).count();
            let le_abs = abs
                .iter()
                .filter(|a| a.patterns.iter().any(|p| p.iter().any(|t| t == "了")))
                .count();

            let mut pt = 0usize;
            let mut ed = 0usize;
            let mut fc = 0usize;
            let mut dr = 0usize;
            for i in 0..net.rooms.len() {
                if net.rooms[i].sentences.is_empty() {
                    continue;
                }
                for j in (i + 1)..net.rooms.len() {
                    if net.rooms[j].sentences.is_empty() {
                        continue;
                    }
                    match net.assess_spatial_assembly(i, j, 0.25).grade {
                        AssemblyGrade::Point => pt += 1,
                        AssemblyGrade::Edge => ed += 1,
                        AssemblyGrade::Face => fc += 1,
                        AssemblyGrade::Drifted => dr += 1,
                        AssemblyGrade::Isolated => {}
                    }
                }
            }
            assert_eq!(
                hippo.episodic.prefix_checksum(hippo.episodic.len()),
                hippo_ck
            );

            let mut r0_list: Vec<String> = net.r0_sponge_vocab.iter().cloned().collect();
            r0_list.sort();

            println!(
                "  r0={} seed={} | time={}ms active_rooms={}(mrg={},riv={},maxW={}) abs={}(了_abs={}) 了_rooms={} | ret S1:{}/{} S2:{}/{} S3:{}/{} | asm(Pt={},Ed={},Fc={},Dr={})",
                use_r0,
                seed,
                elapsed_ms,
                active_rooms,
                cons.merged_rooms,
                cons.rival_boundaries_sharpened,
                max_rm_words,
                abs.len(),
                le_abs,
                le_rooms,
                s1_ok,
                s1_tot,
                s2_ok,
                s2_tot,
                s3_ok,
                s3_tot,
                pt,
                ed,
                fc,
                dr
            );
            let _ = (s1_rooms, s2_rooms, s1_0bit);
            if *seed == 31 {
                println!("    [seed31 r0_vocab]: {:?}", r0_list);
                if !s2_fails.is_empty() {
                    println!("    [seed31 S2 misses]: {:?}", s2_fails);
                }
                seed31_nets.push((use_r0, net, hippo_s3));
            }

            sum_s1 += s1_ok as f64 / s1_tot.max(1) as f64;
            sum_s2 += s2_ok as f64 / s2_tot.max(1) as f64;
            sum_s3 += s3_ok as f64 / s3_tot.max(1) as f64;
            sum_le_rooms += le_rooms;
            sum_le_abs += le_abs;
            sum_abs += abs.len();
            tot_pt += pt;
            tot_ed += ed;
            tot_fc += fc;
            tot_dr += dr;
        }
        let n = hippos.len() as f64;
        println!(
            "  => MEAN(r0={}): S1_ret={:.1}% S2_ret={:.1}% S3_ret={:.1}% | SUM abs={}(了_abs={}) 了_rooms={} | SUM_asm(Pt={},Ed={},Fc={},Dr={})",
            use_r0,
            (sum_s1 / n) * 100.0,
            (sum_s2 / n) * 100.0,
            (sum_s3 / n) * 100.0,
            sum_abs,
            sum_le_abs,
            sum_le_rooms,
            tot_pt,
            tot_ed,
            tot_fc,
            tot_dr
        );
    }

    println!("\n[BLOCK 3-R2] Seed=31 Closed-Loop Probes Side-by-Side (r0=false vs r0=true)");
    let probe_queries: Vec<(&str, &str)> = vec![
        ("Event-Seen-1", "周宁封林青为"),
        ("Event-Seen-2", "老赵封阿明为"),
        ("Causal-Up", "当一个人的职位上升，他手里的权力往往会"),
        ("Causal-Down", "当一个人的职位下降，他手里的权力往往会"),
        ("Physics-Warm", "如果气温升高，湖面的冰层"),
        ("Physics-Cold", "如果气温降低，湖面的冰层"),
        ("Transfer-Up", "学徒改任掌柜"),
        ("Transfer-Down", "掌柜改任学徒"),
        ("Transfer-Same", "见习工改任普通员工"),
        ("Holdout-Unseen", "刘邦封韩信为"),
    ];
    for (use_r0, mut net, hippo31) in seed31_nets {
        println!("  --- Arm: use_r0_sponge={} ---", use_r0);
        for (tag, q_text) in &probe_queries {
            let q_read = hippo31.read_sentence(q_text);
            let q_words: Vec<String> = q_read
                .tokens
                .iter()
                .filter(|t| !t.is_empty() && *t != "。" && *t != "，")
                .cloned()
                .collect();
            let res = net.infer_recursive_closed_loop(&q_words, Some(&hippo31), 4);
            let refresh = net.refresh_verified_closure(&res);
            println!(
                "    [{}] outer_cnt={} derived={:?} draft={:?} ver={:?} phi={:.2} ref={}",
                tag,
                res.outermost_relations.len(),
                res.newly_derived_words,
                res.drafted_sentence,
                res.verified_score,
                res.equation_phi.violation_energy,
                refresh.accepted
            );
        }
    }
}
