//! 海马体 V2（独立先训的 64 维类 BERT 地基 + 外挂稀疏精确死记库）。
//!
//! 设计铁律（对齐 `docs/HERMITCRAB_MODEL_DESIGN.md` 2026-12-17 定盘决议）：
//! 1. 与关系网络彻底分家：内部 64 维表层语言向量不暴露给关系网络，**不接受推理层反哺**；
//! 2. 独立先训打牢四项地基能力：
//!    - 无监督自举分词（PMI + 左右分支熵 → 64 维双向裁剪点位头，无外部词典、无 `<UNK>`）；
//!    - 零遗忘死记硬背（外挂稀疏精确情景库，只追加不覆盖）；
//!    - 表层句式关系与换位敏感（对比换位训练 + 减法去力探针，知道人物 a/b 换位不对但无需懂深层因果）；
//!    - 拿到关键客观词一次性排座快速造句（不逐字猜，并回报 `used_words` / `unused_words`）。
//! 3. 注意力默认采用稀疏 `ReLU²`（无 Softmax 平均稀释），并保留 `Softmax` 对照开关。

pub mod bootstrap_seg;
pub mod encoder;
pub mod episodic;

use bootstrap_seg::{is_boundary_punct, BootstrapSegConfig, UnsupervisedBootstrapper};
use encoder::{AttentionMode, BertHippocampusEncoder, EncoderConfig, SwapScoreOutput};
use episodic::{
    EpisodicHit, EpisodicOrderConflict, RealizeRequest, RealizeResult, SparseEpisodicBank,
};

#[derive(Debug, Clone)]
pub struct HippocampusV2Config {
    pub bootstrap_cfg: BootstrapSegConfig,
    pub encoder_cfg: EncoderConfig,
    pub cut_threshold: f64,
    pub swap_pos_weight: f64,
    pub swaps_per_sentence: usize,
}

impl Default for HippocampusV2Config {
    fn default() -> Self {
        Self {
            bootstrap_cfg: BootstrapSegConfig::default(),
            encoder_cfg: EncoderConfig::default(),
            cut_threshold: 0.5,
            swap_pos_weight: 2.0,
            swaps_per_sentence: 2,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TrainReport {
    pub epochs: usize,
    pub num_sentences: usize,
    pub bootstrap_vocab: usize,
    pub char_vocab: usize,
    pub skeleton_count: usize,
    pub initial_cut_loss: f64,
    pub final_cut_loss: f64,
    pub initial_swap_loss: f64,
    pub final_swap_loss: f64,
    pub cut_boundary_acc: f64,
    pub attention_sparsity: f64,
}

/// 海马体向关系网络输出的单向读句结果（绝不暴露内部 64 维表层向量）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ReadOutput {
    pub tokens: Vec<String>,
    pub spans: Vec<(usize, usize)>,
    pub fluency_energy: f64,
    pub max_char_anomaly: f64,
    pub per_token_anomaly: Vec<f64>,
    pub episodic_hits: Vec<EpisodicHit>,
    pub order_conflicts: Vec<EpisodicOrderConflict>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SwapDiagnosis {
    pub original_sentence: String,
    pub swapped_sentence: String,
    pub original_energy: f64,
    pub swapped_energy: f64,
    pub energy_delta: f64,
    pub episodic_conflicts: Vec<EpisodicOrderConflict>,
}

#[derive(Debug, Clone)]
pub struct HippocampusV2 {
    pub cfg: HippocampusV2Config,
    pub bootstrapper: Option<UnsupervisedBootstrapper>,
    pub encoder: BertHippocampusEncoder,
    pub episodic: SparseEpisodicBank,
}

impl HippocampusV2 {
    pub fn new(cfg: HippocampusV2Config) -> Self {
        let encoder = BertHippocampusEncoder::new(cfg.encoder_cfg.clone());
        Self {
            cfg,
            bootstrapper: None,
            encoder,
            episodic: SparseEpisodicBank::new(),
        }
    }

    /// 独立训练海马体地基：
    /// 1. 纯无监督统计（PMI + 左右分支熵）自举初始切词边界；
    /// 2. 写入稀疏精确死记库并纯 LCS 提炼句式骨架；
    /// 3. 联合训练 64 维双向类 BERT 编码器的裁剪点位头与换位检测头。
    pub fn train_foundation(&mut self, sentences: &[String], epochs: usize) -> TrainReport {
        // 1. 纯无监督统计自举分词边界（零外部词典）
        let bootstrapper = UnsupervisedBootstrapper::fit(sentences, self.cfg.bootstrap_cfg.clone());
        let mut prepared: Vec<(String, Vec<String>, Vec<bool>)> = Vec::with_capacity(sentences.len());

        for sent in sentences {
            let trimmed = sent.trim();
            if trimmed.chars().count() < 2 {
                continue;
            }
            self.encoder.ensure_sentence_chars(trimmed);
            let (tokens, cuts) = bootstrapper.segment_with_cuts(trimmed);
            self.episodic.memorize(trimmed, tokens.clone());
            prepared.push((trimmed.to_string(), tokens, cuts));
        }

        self.episodic.rebuild_skeletons();
        let bootstrap_vocab = bootstrapper.discovered_vocab_size();
        self.bootstrapper = Some(bootstrapper);

        let mut initial_cut_loss = 0.0;
        let mut final_cut_loss = 0.0;
        let mut initial_swap_loss = 0.0;
        let mut final_swap_loss = 0.0;

        let batch_size = 8usize.min(prepared.len().max(1));
        let mut order: Vec<usize> = (0..prepared.len()).collect();

        for ep in 0..epochs {
            // 确定性 Fisher-Yates 洗牌
            for i in (1..order.len()).rev() {
                let j = self.encoder.next_rng_usize(i + 1);
                order.swap(i, j);
            }

            let mut ep_cut_loss = 0.0;
            let mut ep_swap_loss = 0.0;
            let mut step_count = 0usize;

            let lr_decay = 1.0 - 0.55 * (ep as f64 / epochs.max(1) as f64);
            let cur_lr = self.cfg.encoder_cfg.lr * lr_decay;

            for chunk in order.chunks(batch_size) {
                let mut grad = self.encoder.zero_grad();
                let inv_bs = 1.0 / (chunk.len() as f64);

                for &idx in chunk {
                    let (ref sent, ref tokens, ref cuts) = prepared[idx];
                    // 任务 1：无监督自举分词裁剪点位学习
                    let l_cut = self.encoder.accumulate_cut_loss(sent, cuts, inv_bs, &mut grad);
                    ep_cut_loss += l_cut * (chunk.len() as f64);

                    // 任务 2a：原句正例（全字异常目标 = 0.0）
                    let n_chars = sent.chars().count();
                    let pos_targets = vec![0.0; n_chars];
                    let l_pos = self.encoder.accumulate_swap_loss(
                        sent,
                        &pos_targets,
                        self.cfg.swap_pos_weight,
                        inv_bs,
                        &mut grad,
                    );
                    ep_swap_loss += l_pos * (chunk.len() as f64);

                    // 任务 2b：随机互换两个非标点词块构造换位负例（只给被换位的两块打 1.0，其余 0.0）
                    let content_indices: Vec<usize> = tokens
                        .iter()
                        .enumerate()
                        .filter(|(_, t)| !t.chars().all(is_boundary_punct))
                        .map(|(i, _)| i)
                        .collect();

                    if content_indices.len() >= 2 {
                        let n_swaps = self.cfg.swaps_per_sentence.max(1);
                        let swap_w = inv_bs / (n_swaps as f64);
                        for _ in 0..n_swaps {
                            let p1 = self.encoder.next_rng_usize(content_indices.len());
                            let mut p2 = self.encoder.next_rng_usize(content_indices.len() - 1);
                            if p2 >= p1 {
                                p2 += 1;
                            }
                            let ti = content_indices[p1];
                            let tj = content_indices[p2];
                            if tokens[ti] == tokens[tj] {
                                continue;
                            }
                            let (swapped_sent, neg_targets) = build_swapped_example(tokens, ti, tj);
                            let l_neg = self.encoder.accumulate_swap_loss(
                                &swapped_sent,
                                &neg_targets,
                                self.cfg.swap_pos_weight,
                                swap_w,
                                &mut grad,
                            );
                            ep_swap_loss += l_neg * (chunk.len() as f64);
                        }
                    }
                    step_count += 1;
                }

                self.encoder.apply_adamw(&grad, Some(cur_lr));
            }

            let denom = step_count.max(1) as f64;
            let avg_cut = ep_cut_loss / denom;
            let avg_swap = ep_swap_loss / denom;
            if ep == 0 {
                initial_cut_loss = avg_cut;
                initial_swap_loss = avg_swap;
            }
            final_cut_loss = avg_cut;
            final_swap_loss = avg_swap;
        }

        // 统计分词边界拟合准确率
        let mut total_b = 0usize;
        let mut correct_b = 0usize;
        for (sent, _, cuts) in &prepared {
            let (_, pred_cuts, _) = self.encoder.segment_with_cuts(sent, self.cfg.cut_threshold);
            for (p, t) in pred_cuts.iter().zip(cuts.iter()) {
                total_b += 1;
                if p == t {
                    correct_b += 1;
                }
            }
        }
        let cut_boundary_acc = if total_b == 0 {
            1.0
        } else {
            correct_b as f64 / total_b as f64
        };
        let sample_sents: Vec<String> = prepared.iter().take(24).map(|x| x.0.clone()).collect();
        let attention_sparsity = self.encoder.measure_attention_sparsity(&sample_sents);

        TrainReport {
            epochs,
            num_sentences: prepared.len(),
            bootstrap_vocab,
            char_vocab: self.encoder.char_vocab_size(),
            skeleton_count: self.episodic.skeleton_count(),
            initial_cut_loss,
            final_cut_loss,
            initial_swap_loss,
            final_swap_loss,
            cut_boundary_acc,
            attention_sparsity,
        }
    }

    /// 零遗忘增量追加背诵新句（仅写入稀疏精确死记库，不改写编码器已有权重）。
    pub fn memorize_new_sentence(&mut self, sentence: &str) -> usize {
        let trimmed = sentence.trim();
        let (tokens, _, _) = self.encoder.segment_with_cuts(trimmed, self.cfg.cut_threshold);
        let id = self.episodic.memorize(trimmed, tokens);
        self.episodic.rebuild_skeletons();
        id
    }

    /// 海马体 → 关系网络单向读句接口（只读，不接受反哺，不暴露内部 64 维向量）。
    pub fn read_sentence(&self, sentence: &str) -> ReadOutput {
        let trimmed = sentence.trim();
        let (tokens, _, _) = self.encoder.segment_with_cuts(trimmed, self.cfg.cut_threshold);
        let spans = tokens_to_char_spans(&tokens);
        let swap_out: SwapScoreOutput = self.encoder.score_swap(trimmed);

        let mut per_token_anomaly = Vec::with_capacity(spans.len());
        for &(s, e) in &spans {
            let mut max_p = 0.0f64;
            for i in s..e.min(swap_out.char_probs.len()) {
                if swap_out.char_probs[i] > max_p {
                    max_p = swap_out.char_probs[i];
                }
            }
            per_token_anomaly.push(max_p);
        }

        let episodic_hits = self.episodic.recall(&tokens, 3);
        let order_conflicts = self.episodic.check_order_conflicts(&tokens);

        ReadOutput {
            tokens,
            spans,
            fluency_energy: swap_out.fluency_energy,
            max_char_anomaly: swap_out.max_char_prob,
            per_token_anomaly,
            episodic_hits,
            order_conflicts,
        }
    }

    /// 诊断句中任意两个词块互换位置后的顺口度能量差与死记库实例冲突。
    pub fn diagnose_swap_by_tokens(&self, tokens: &[String], idx_a: usize, idx_b: usize) -> SwapDiagnosis {
        let orig_sent: String = tokens.concat();
        let mut swapped_tokens = tokens.to_vec();
        if idx_a < swapped_tokens.len() && idx_b < swapped_tokens.len() {
            swapped_tokens.swap(idx_a, idx_b);
        }
        let swapped_sent: String = swapped_tokens.concat();
        let orig_e = self.encoder.score_swap(&orig_sent).fluency_energy;
        let swap_e = self.encoder.score_swap(&swapped_sent).fluency_energy;
        let conflicts = self.episodic.check_order_conflicts(&swapped_tokens);
        SwapDiagnosis {
            original_sentence: orig_sent,
            swapped_sentence: swapped_sent,
            original_energy: orig_e,
            swapped_energy: swap_e,
            energy_delta: swap_e - orig_e,
            episodic_conflicts: conflicts,
        }
    }

    /// 减法去力探针：返回句内词与词之间的基本有向影响矩阵。
    pub fn probe_basic_relations(&self, sentence: &str) -> (Vec<String>, Vec<Vec<f64>>) {
        let trimmed = sentence.trim();
        let (tokens, _, _) = self.encoder.segment_with_cuts(trimmed, self.cfg.cut_threshold);
        let spans = tokens_to_char_spans(&tokens);
        let forces = self.encoder.probe_subtraction_forces(trimmed, &spans);
        (tokens, forces)
    }

    /// 快速造句接口：接收推理层推出的关键客观词（及可选方向约束），一次性排座出句（严格只读、不反哺）。
    pub fn realize_sentence(&self, req: &RealizeRequest) -> RealizeResult {
        self.episodic.realize(req, &self.encoder)
    }
}

fn tokens_to_char_spans(tokens: &[String]) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(tokens.len());
    let mut off = 0usize;
    for tok in tokens {
        let len = tok.chars().count();
        spans.push((off, off + len));
        off += len;
    }
    spans
}

fn build_swapped_example(tokens: &[String], ti: usize, tj: usize) -> (String, Vec<f64>) {
    let mut swapped = tokens.to_vec();
    swapped.swap(ti, tj);
    let mut sent = String::new();
    let mut targets = Vec::new();
    for (idx, tok) in swapped.iter().enumerate() {
        sent.push_str(tok);
        let val = if idx == ti || idx == tj { 1.0 } else { 0.0 };
        for _ in tok.chars() {
            targets.push(val);
        }
    }
    (sent, targets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use episodic::RealizeSource;
    use std::time::Instant;

    /// 干净可复现的小规模研究语料：同时包含非对称句式（封、任命、指挥、安排）与天然对称句式（A 和 B）。
    fn sample_foundation_corpus() -> Vec<String> {
        vec![
            // 非对称：上位者 封 下位者 为 职称（留出「刘邦封英布为齐王」「刘邦封彭越为齐王」作为未见组合泛化测试）
            "刘邦封韩信为齐王。".into(),
            "刘邦封张耳为赵王。".into(),
            "刘邦封彭越为梁王。".into(),
            "刘邦封英布为淮南王。".into(),
            "刘邦封吴芮为长沙王。".into(),
            "刘邦任命萧何为丞相。".into(),
            "刘邦任命曹参为相国。".into(),
            "刘邦任命张良为军师。".into(),
            "周宁封林青为队长。".into(),
            "周宁封阿明为船长。".into(),
            "周宁封小陆为领队。".into(),
            "周宁任命老吴为参谋。".into(),
            "周宁任命小方为向导。".into(),
            "船长指挥水手修帆。".into(),
            "船长指挥学徒擦板。".into(),
            "掌柜安排学徒算账。".into(),
            "掌柜安排伙计看店。".into(),
            "将军命令士兵巡夜。".into(),
            "将军命令校尉守城。".into(),
            // 天然对称：人物 A 和 人物 B 共同行动（语料中双向自然对称出现）
            "韩信和张耳攻打赵王。".into(),
            "张耳和韩信攻打赵王。".into(),
            "彭越和英布攻打楚军。".into(),
            "英布和彭越攻打楚军。".into(),
            "韩信和彭越攻打楚军。".into(),
            "彭越和韩信攻打楚军。".into(),
            "张耳和英布守卫北门。".into(),
            "英布和张耳守卫北门。".into(),
            "萧何和曹参商议政事。".into(),
            "曹参和萧何商议政事。".into(),
            "萧何和张良商议政事。".into(),
            "张良和萧何商议政事。".into(),
            "林青和阿明巡查营地。".into(),
            "阿明和林青巡查营地。".into(),
            "林青和小陆巡查营地。".into(),
            "小陆和林青巡查营地。".into(),
            "阿明和小陆守卫码头。".into(),
            "小陆和阿明守卫码头。".into(),
            "水手和学徒清理甲板。".into(),
            "学徒和水手清理甲板。".into(),
            "士兵和校尉巡查营地。".into(),
            "校尉和士兵巡查营地。".into(),
            // 补充词频多样性，帮助无监督 PMI + 分支熵清晰识别人名、动作与职称边界
            "韩信熟悉兵法。".into(),
            "张耳熟悉地形。".into(),
            "彭越善于游击。".into(),
            "英布善于冲锋。".into(),
            "刘邦听取萧何建议。".into(),
            "刘邦听取张良建议。".into(),
            "周宁听取老吴建议。".into(),
            "周宁听取林青建议。".into(),
            "齐王统领东路军。".into(),
            "赵王统领北路军。".into(),
            "梁王统领中路军。".into(),
            "队长巡查营地。".into(),
            "船长检查船帆。".into(),
            "领队清点人数。".into(),
            "丞相管理粮草。".into(),
            "相国管理政事。".into(),
        ]
    }

    #[test]
    fn t1_analytical_gradients_match_finite_diff_both_modes() {
        for mode in [AttentionMode::SparseReLuSq, AttentionMode::Softmax] {
            let mut enc = BertHippocampusEncoder::new(EncoderConfig {
                num_layers: 2,
                attn_mode: mode,
                seed: 42,
                ..Default::default()
            });
            let max_err = enc.numerical_gradient_max_error("刘邦封韩信为齐王。");
            println!("[T1] mode={:?} finite_diff_max_err={:.3e}", mode, max_err);
            assert!(
                max_err < 1e-5,
                "mode {:?} analytical grad mismatch: {:.3e}",
                mode,
                max_err
            );
        }
    }

    #[test]
    fn t2_unsupervised_segmentation_and_open_vocab_no_unk() {
        let corpus = sample_foundation_corpus();
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let rep = hippo.train_foundation(&corpus, 28);
        println!(
            "[T2] bootstrap_vocab={} char_vocab={} cut_loss={:.4}->{:.4} cut_acc={:.3} sparsity={:.3}",
            rep.bootstrap_vocab,
            rep.char_vocab,
            rep.initial_cut_loss,
            rep.final_cut_loss,
            rep.cut_boundary_acc,
            rep.attention_sparsity
        );

        assert!(rep.cut_boundary_acc >= 0.90, "cut_acc too low: {:.3}", rep.cut_boundary_acc);
        let r1 = hippo.read_sentence("刘邦封韩信为齐王。");
        println!("[T2] seg(刘邦封韩信为齐王。) = {:?}", r1.tokens);
        assert!(r1.tokens.contains(&"刘邦".to_string()));
        assert!(r1.tokens.contains(&"韩信".to_string()));
        assert!(r1.tokens.contains(&"齐王".to_string()));

        // 未见新字/新人名开放词表测试：零 <UNK>、且能按上下文切出「封」「为」框架
        let unseen = "朱元璋封徐达为魏国公。";
        let r_unseen = hippo.read_sentence(unseen);
        println!("[T2] seg(未见新词句) = {:?}", r_unseen.tokens);
        assert_eq!(r_unseen.tokens.concat(), unseen);
        assert!(
            r_unseen.tokens.contains(&"封".to_string()) && r_unseen.tokens.contains(&"为".to_string()),
            "unseen sentence should still preserve structural cuts around 封/为: {:?}",
            r_unseen.tokens
        );
    }

    #[test]
    fn t3_zero_forgetting_episodic_memory_and_instance_conflict() {
        let corpus = sample_foundation_corpus();
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let _ = hippo.train_foundation(&corpus[..20], 10);

        let prefix_len = hippo.episodic.len();
        let checksum_before = hippo.episodic.prefix_checksum(prefix_len);

        // 追加后续所有新记忆（零遗忘：不得改写旧条目 1 比特）
        for s in &corpus[20..] {
            hippo.memorize_new_sentence(s);
        }
        let checksum_after = hippo.episodic.prefix_checksum(prefix_len);
        assert_eq!(
            checksum_before, checksum_after,
            "episodic prefix was mutated after adding new memories!"
        );

        // 100% 精确召回首批记忆
        let hits = hippo.episodic.recall(
            &["刘邦".into(), "韩信".into(), "齐王".into()],
            3,
        );
        assert!(!hits.is_empty());
        assert_eq!(hits[0].raw_text, "刘邦封韩信为齐王。");

        // 实例级同词异序冲突检测
        let reversed = hippo.read_sentence("韩信封刘邦为齐王。");
        assert!(
            !reversed.order_conflicts.is_empty(),
            "expected episodic order conflict for 韩信封刘邦为齐王。"
        );
        println!("[T3] conflict={:?}", reversed.order_conflicts[0]);
    }

    #[test]
    fn t4_swap_sensitivity_asymmetric_vs_symmetric_and_realization() {
        let corpus = sample_foundation_corpus();
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let t0 = Instant::now();
        let rep = hippo.train_foundation(&corpus, 45);
        let elapsed_ms = t0.elapsed().as_millis();
        println!(
            "[T4] trained {} sents in {}ms | cut={:.4}->{:.4} swap={:.4}->{:.4} skels={} sparsity={:.3}",
            rep.num_sentences,
            elapsed_ms,
            rep.initial_cut_loss,
            rep.final_cut_loss,
            rep.initial_swap_loss,
            rep.final_swap_loss,
            rep.skeleton_count,
            rep.attention_sparsity
        );

        // 1. 非对称句式换位检测（人名互换 & 人名与职称互换）
        let asym_person = hippo.diagnose_swap_by_tokens(
            &["刘邦".into(), "封".into(), "韩信".into(), "为".into(), "齐王".into(), "。".into()],
            0,
            2,
        );
        let asym_title = hippo.diagnose_swap_by_tokens(
            &["刘邦".into(), "封".into(), "韩信".into(), "为".into(), "齐王".into(), "。".into()],
            0,
            4,
        );
        println!(
            "[T4] asym person: orig={:.3} swap={:.3} delta={:+.3} conflicts={}",
            asym_person.original_energy,
            asym_person.swapped_energy,
            asym_person.energy_delta,
            asym_person.episodic_conflicts.len()
        );
        println!(
            "[T4] asym title:  orig={:.3} swap={:.3} delta={:+.3}",
            asym_title.original_energy, asym_title.swapped_energy, asym_title.energy_delta
        );
        assert!(asym_person.energy_delta > 0.5, "expected positive swap delta for 刘邦<->韩信");
        assert!(asym_title.energy_delta > 0.5, "expected positive swap delta for 刘邦<->齐王");

        // 2. 对称句式换位检测（韩信和张耳 <-> 张耳和韩信：两边都顺口、死记库无冲突）
        let sym_pair = hippo.diagnose_swap_by_tokens(
            &["韩信".into(), "和".into(), "张耳".into(), "攻打".into(), "赵王".into(), "。".into()],
            0,
            2,
        );
        println!(
            "[T4] sym pair:    orig={:.3} swap={:.3} delta={:+.3} conflicts={}",
            sym_pair.original_energy,
            sym_pair.swapped_energy,
            sym_pair.energy_delta,
            sym_pair.episodic_conflicts.len()
        );
        assert!(sym_pair.episodic_conflicts.is_empty());
        assert!(
            sym_pair.energy_delta.abs() < asym_person.energy_delta * 0.4,
            "symmetric swap delta ({:.3}) should be much smaller than asymmetric ({:.3})",
            sym_pair.energy_delta.abs(),
            asym_person.energy_delta
        );

        // 3. 未见组合泛化：「刘邦封彭越为齐王。」从未在训练语料中出现，但编码器应判正序远顺于反序
        let unseen_diag = hippo.diagnose_swap_by_tokens(
            &["刘邦".into(), "封".into(), "彭越".into(), "为".into(), "齐王".into(), "。".into()],
            0,
            2,
        );
        let unseen_title_diag = hippo.diagnose_swap_by_tokens(
            &["刘邦".into(), "封".into(), "彭越".into(), "为".into(), "齐王".into(), "。".into()],
            2,
            4,
        );
        println!(
            "[T4] unseen(刘邦封彭越为齐王): person_delta={:+.3} (orig={:.3} vs swap={:.3}), title_delta={:+.3}",
            unseen_diag.energy_delta,
            unseen_diag.original_energy,
            unseen_diag.swapped_energy,
            unseen_title_diag.energy_delta
        );
        assert!(
            unseen_diag.energy_delta > 0.3,
            "unseen asymmetric person swap should be detected: delta={:.3}",
            unseen_diag.energy_delta
        );
        assert!(
            unseen_title_diag.energy_delta > 0.3,
            "unseen asymmetric title swap should be detected: delta={:.3}",
            unseen_title_diag.energy_delta
        );

        // 4. 减法去力基本关系探针
        let (toks, forces) = hippo.probe_basic_relations("刘邦封韩信为齐王。");
        let max_force = forces
            .iter()
            .flat_map(|row| row.iter())
            .copied()
            .fold(0.0f64, f64::max);
        println!("[T4] subtraction_force max={:.3} tokens={:?}", max_force, toks);
        assert!(max_force > 0.1);

        // 5. 快速造句验证：
        // 5a. 背过的事实（打乱词序输入） -> 死记库精确直出
        let r_exact = hippo.realize_sentence(&RealizeRequest {
            key_words: vec!["齐王".into(), "韩信".into(), "封".into(), "刘邦".into()],
            forbidden_words: vec![],
            directed_hints: vec![],
            frame_hint: None,
        });
        println!("[T4] realize exact: {:?}", r_exact);
        assert_eq!(r_exact.sentence, "刘邦封韩信为齐王。");
        assert_eq!(r_exact.source, RealizeSource::EpisodicVerbatim);

        // 5b. 未见组合（打乱词序输入，且夹带无关试探词「苹果」）-> 骨架+64维排座直出并标出 unused_words
        let r_unseen = hippo.realize_sentence(&RealizeRequest {
            key_words: vec![
                "齐王".into(),
                "彭越".into(),
                "封".into(),
                "刘邦".into(),
                "苹果".into(),
            ],
            forbidden_words: vec![],
            directed_hints: vec![],
            frame_hint: Some("封".into()),
        });
        println!("[T4] realize unseen+noise: {:?}", r_unseen);
        assert_eq!(r_unseen.sentence, "刘邦封彭越为齐王。");
        assert_eq!(r_unseen.source, RealizeSource::SkeletonRealized);
        assert_eq!(r_unseen.unused_words, vec!["苹果".to_string()]);

        // 5c. 跨句式迁移未见人物（「张良」从未出现在任何「封...为...」句里，只出现过「任命/和/听取」），
        //     零方向提示下检验 64 维编码器能否自动把「张良」放在受封位、「齐王」放在职称位；
        //     以及两个完全 0 曝光 OOV 陌生词（张三、李四）在推理层给出完整方向约束时的精准一次拼句。
        let r_cross_frame = hippo.realize_sentence(&RealizeRequest {
            key_words: vec!["齐王".into(), "张良".into(), "封".into(), "刘邦".into()],
            forbidden_words: vec![],
            directed_hints: vec![],
            frame_hint: Some("封".into()),
        });
        println!("[T4] realize cross-frame(张良 never in 封): {:?}", r_cross_frame);
        assert_eq!(r_cross_frame.sentence, "刘邦封张良为齐王。");

        let r_novel_full_hint = hippo.realize_sentence(&RealizeRequest {
            key_words: vec!["李四".into(), "张三".into(), "队长".into(), "封".into()],
            forbidden_words: vec![],
            directed_hints: vec![
                ("张三".into(), "李四".into()),
                ("李四".into(), "队长".into()),
            ],
            frame_hint: Some("封".into()),
        });
        println!("[T4] realize novel+full_hint: {:?}", r_novel_full_hint);
        assert_eq!(r_novel_full_hint.sentence, "张三封李四为队长。");
    }

    #[test]
    fn t5_ablation_sparse_relu_sq_vs_softmax() {
        let corpus = sample_foundation_corpus();
        let mut sparse_delta = 0.0;
        let mut softmax_delta = 0.0;

        for mode in [AttentionMode::SparseReLuSq, AttentionMode::Softmax] {
            let mut cfg = HippocampusV2Config::default();
            cfg.encoder_cfg.attn_mode = mode;
            cfg.encoder_cfg.seed = 20261217;
            let mut hippo = HippocampusV2::new(cfg);

            let t0 = Instant::now();
            let rep = hippo.train_foundation(&corpus, 40);
            let ms = t0.elapsed().as_millis();

            let asym = hippo.diagnose_swap_by_tokens(
                &["刘邦".into(), "封".into(), "彭越".into(), "为".into(), "齐王".into(), "。".into()],
                0,
                2,
            );
            let sym = hippo.diagnose_swap_by_tokens(
                &["韩信".into(), "和".into(), "张耳".into(), "攻打".into(), "赵王".into(), "。".into()],
                0,
                2,
            );
            let real = hippo.realize_sentence(&RealizeRequest {
                key_words: vec!["齐王".into(), "彭越".into(), "封".into(), "刘邦".into()],
                forbidden_words: vec![],
                directed_hints: vec![],
                frame_hint: Some("封".into()),
            });

            println!(
                "[T5 ABLATION] mode={:?} time={}ms cut_acc={:.3} swap_loss={:.4} sparsity={:.1}% unseen_asym_delta={:+.3} sym_delta={:+.3} realize='{}'",
                mode,
                ms,
                rep.cut_boundary_acc,
                rep.final_swap_loss,
                rep.attention_sparsity * 100.0,
                asym.energy_delta,
                sym.energy_delta,
                real.sentence
            );
            match mode {
                AttentionMode::SparseReLuSq => {
                    sparse_delta = asym.energy_delta;
                    assert_eq!(real.sentence, "刘邦封彭越为齐王。");
                    assert!(
                        rep.attention_sparsity > 0.30,
                        "SparseReLuSq should maintain strong exact-zero sparsity: {:.3}",
                        rep.attention_sparsity
                    );
                }
                AttentionMode::Softmax => {
                    softmax_delta = asym.energy_delta;
                }
            }
        }

        // 同种子、同语料、同 40 轮下，稀疏 ReLU² 在未见组合换位分辨力上显著优于标准 Softmax
        assert!(
            sparse_delta > softmax_delta,
            "expected SparseReLuSq ({:.3}) to outperform Softmax ({:.3}) at 40 epochs",
            sparse_delta,
            softmax_delta
        );
    }

    #[test]
    fn t6_real_repo_event_stories_corpus_smoke() {
        let path = std::path::Path::new("../data/event_stories.txt");
        if !path.exists() {
            println!("[T6] skipped: {:?} not found", path);
            return;
        }
        let raw = std::fs::read_to_string(path).expect("read event_stories.txt");
        let mut sents: Vec<String> = Vec::new();
        for line in raw.lines().take(24) {
            for part in line.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    sents.push(format!("{}。", t));
                }
            }
        }
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let t0 = Instant::now();
        let rep = hippo.train_foundation(&sents, 25);
        let ms = t0.elapsed().as_millis();
        println!(
            "[T6 REAL CORPUS] sents={} time={}ms cut_acc={:.3} swap_loss={:.4}->{:.4} skels={} sparsity={:.1}%",
            rep.num_sentences,
            ms,
            rep.cut_boundary_acc,
            rep.initial_swap_loss,
            rep.final_swap_loss,
            rep.skeleton_count,
            rep.attention_sparsity * 100.0
        );
        let sample = hippo.read_sentence("周宁封林青为队长。");
        println!("[T6 REAL CORPUS] seg(周宁封林青为队长。) = {:?}", sample.tokens);
        assert!(rep.cut_boundary_acc >= 0.90);
        assert!(rep.final_swap_loss < rep.initial_swap_loss);
        assert!(rep.skeleton_count >= 1);

        // 角色-职称换位（周宁封林青为队长 -> 队长封林青为周宁）应被显著检出
        let title_swap = hippo.diagnose_swap_by_tokens(
            &["周宁".into(), "封".into(), "林青".into(), "为".into(), "队长".into(), "。".into()],
            0,
            4,
        );
        println!(
            "[T6 REAL CORPUS] title swap delta={:+.3} (orig={:.3} vs swap={:.3})",
            title_swap.energy_delta, title_swap.original_energy, title_swap.swapped_energy
        );
        assert!(title_swap.energy_delta > 0.5);
    }

    #[test]
    fn t7_guess_and_prune_loop_with_relation_verifier() {
        let corpus = sample_foundation_corpus();
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let _ = hippo.train_foundation(&corpus, 35);

        // 场景：关系模块目前只推出来残缺的关键客观词 {刘邦, 封, 齐王}（缺了中间的人物），
        // 交给海马体「造句 + 蒙答案」；关系模块对新填入的词逐轮核验——不匹配就删掉（放进 forbidden_words）再造。
        // 假设当前新情境下，关系层真正要找的是「彭越」（而海马体第一轮会凭死记先蒙出「韩信」）。
        let mut forbidden: Vec<String> = Vec::new();
        let mut matched_sentence = String::new();
        let mut rounds = 0usize;

        for round in 1..=8 {
            rounds = round;
            let draft = hippo.realize_sentence(&RealizeRequest {
                key_words: vec!["刘邦".into(), "封".into(), "齐王".into()],
                forbidden_words: forbidden.clone(),
                directed_hints: vec![],
                frame_hint: Some("封".into()),
            });
            println!(
                "[T7 round {}] draft='{}' guessed={:?} source={:?} energy={:.3}",
                round, draft.sentence, draft.guessed_words, draft.source, draft.fluency_energy
            );
            assert!(
                !draft.guessed_words.is_empty(),
                "expected hippocampus to guess missing objective word"
            );

            // 模拟关系层检查海马体新蒙进来的词是否满足当前关系约束（目标 = 彭越）
            if draft.guessed_words.iter().any(|w| w == "彭越") {
                matched_sentence = draft.sentence;
                break;
            } else {
                // 不匹配 -> 删掉该蒙词，让海马体避开它重新造句
                for bad in draft.guessed_words {
                    if !forbidden.contains(&bad) {
                        forbidden.push(bad);
                    }
                }
            }
        }

        assert_eq!(matched_sentence, "刘邦封彭越为齐王。");
        assert!(
            rounds >= 2,
            "first round should guess verbatim 韩信 and prune it before guessing 彭越"
        );
        assert!(forbidden.contains(&"韩信".to_string()));
    }
}
