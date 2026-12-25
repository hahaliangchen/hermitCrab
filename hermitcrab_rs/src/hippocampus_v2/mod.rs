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

pub mod bert512;
pub mod bootstrap_seg;
pub mod encoder;
pub mod episodic;
pub mod function_gate;
pub mod math_hippo;
pub mod math_kernel;
pub mod nli_cross;
pub mod realizer;

use bootstrap_seg::{is_boundary_punct, BootstrapSegConfig, UnsupervisedBootstrapper};
use encoder::{BertHippocampusEncoder, EncoderConfig, Rng, SwapScoreOutput, D_MODEL};
use episodic::{
    EpisodicHit, EpisodicOrderConflict, RealizeRequest, RealizeResult, SparseEpisodicBank,
};
use function_gate::{
    FunctionGateTrainReport, FunctionWordGate, FunctionWordLesson, WordRoleClass,
};
use rustc_hash::FxHashMap;

/// Standard Multi-Hippocampus Socket (`一脑多官` 统一接口契约):
/// Any specialized Hippocampus (Chinese Expression & Commonsense, Math, Code, Vision...) implements
/// this trait so it plugs directly into the unified Reasoning Layer without leaking private hidden
/// vectors or mutating any other module's weights (`0-bit` module isolation!).
pub trait HippocampusPort {
    /// Human-readable modality/specialty tag (e.g. `"chinese_512d"`, `"math"`, `"code"`, `"vision"`).
    fn modality_name(&self) -> &'static str;
    /// Verify `0-bit` weight integrity of this Hippocampus's frozen backbone.
    fn verify_frozen_0bit(&self) -> bool;
    /// One-way symbolic read (tokens, spans, roles, order conflicts; NEVER leaks private hidden vectors!).
    fn read_input(&self, raw_text: &str) -> ReadOutput;
    /// Append a verbatim entry + optional source label into this Hippocampus's zero-forgetting memory/RAG bank.
    fn memorize_entry(&mut self, source_label: &str, raw_text: &str) -> usize;
    /// Dual-path guarded Vector-RAG / episodic recall (abstains honestly with empty Vec below null floor).
    fn recall_materials_port(&self, query: &str, top_k: usize) -> Vec<MaterialBriefing>;
    /// Express a verified reasoning skeleton/conclusion back into this modality's natural output.
    fn realize_from_request(&self, req: &RealizeRequest) -> RealizeResult;
    /// Total verbatim / Vector-RAG entries currently stored in this Hippocampus.
    fn entry_count(&self) -> usize;
    /// Optional source citation label for an entry id.
    fn source_of_entry(&self, entry_id: usize) -> Option<&str>;
}

impl HippocampusPort for bert512::Hippocampus512 {
    fn modality_name(&self) -> &'static str {
        "chinese_512d"
    }
    fn verify_frozen_0bit(&self) -> bool {
        bert512::Hippocampus512::verify_frozen_0bit(self)
    }
    fn read_input(&self, raw_text: &str) -> ReadOutput {
        self.read_sentence(raw_text)
    }
    fn memorize_entry(&mut self, source_label: &str, raw_text: &str) -> usize {
        self.memorize_rag_entry(source_label, raw_text)
    }
    fn recall_materials_port(&self, query: &str, top_k: usize) -> Vec<MaterialBriefing> {
        self.recall_materials(query, top_k)
    }
    fn realize_from_request(&self, req: &RealizeRequest) -> RealizeResult {
        self.realize_sentence(req)
    }
    fn entry_count(&self) -> usize {
        self.episodic.len()
    }
    fn source_of_entry(&self, entry_id: usize) -> Option<&str> {
        bert512::Hippocampus512::source_of_entry(self, entry_id)
    }
}

impl HippocampusPort for HippocampusV2 {
    fn modality_name(&self) -> &'static str {
        "chinese_mini_64d"
    }
    fn verify_frozen_0bit(&self) -> bool {
        self.verify_surface_recall_frozen_0bit()
    }
    fn read_input(&self, raw_text: &str) -> ReadOutput {
        self.read_sentence(raw_text)
    }
    fn memorize_entry(&mut self, _source_label: &str, raw_text: &str) -> usize {
        self.memorize_new_sentence(raw_text)
    }
    fn recall_materials_port(&self, query: &str, top_k: usize) -> Vec<MaterialBriefing> {
        self.recall_materials(query, top_k)
    }
    fn realize_from_request(&self, req: &RealizeRequest) -> RealizeResult {
        self.realize_sentence(req)
    }
    fn entry_count(&self) -> usize {
        self.episodic.len()
    }
    fn source_of_entry(&self, _entry_id: usize) -> Option<&str> {
        None
    }
}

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
    /// 经海马体虚词三态专项门控头裁决的纯符号角色标签（`Content / Glue / Switch`，绝不暴露内部 64 维向量）
    pub token_roles: Vec<WordRoleClass>,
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

/// 海马体资料召回来源：严格区分精确字面命中、小 BERT 表层语义命中与双路互证。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialRecallSource {
    VerbatimExact,
    MiniBertSurface,
    DualConfirmed,
}

/// 海马体递交给推理层的纯符号原资料简报（绝不暴露海马体内部 64 维表层语言向量！）。
#[derive(Debug, Clone)]
pub struct MaterialBriefing {
    pub entry_id: usize,
    pub raw_text: String,
    pub tokens: Vec<String>,
    pub matched_cues: usize,
    pub total_cues: usize,
    pub verbatim_idf: f64,
    pub exact_order_match: bool,
    pub surface_sim: f64,
    pub recall_source: MaterialRecallSource,
    pub order_conflicts: Vec<EpisodicOrderConflict>,
}

/// 海马体内部私有表层语义检索头（64×64 双线性稀疏 `ReLU²` 检索，严格只读复用小 BERT 隐状态，
/// 绝不暴露 64 维表层向量给推理层，支持 0-bit 冻结与无监督/自监督表层关联学习）。
#[derive(Debug, Clone)]
pub(crate) struct SurfaceRecallHead {
    w_q: Vec<f64>, // D_MODEL * D_MODEL
    w_k: Vec<f64>, // D_MODEL * D_MODEL
    mu_sig: [f64; D_MODEL],
    m_q: Vec<f64>,
    v_q: Vec<f64>,
    m_k: Vec<f64>,
    v_k: Vec<f64>,
    step: usize,
    pub null_floor: f64,
    frozen_checksum: Option<u64>,
}

impl SurfaceRecallHead {
    fn new() -> Self {
        let mut w_q = vec![0.0; D_MODEL * D_MODEL];
        let mut w_k = vec![0.0; D_MODEL * D_MODEL];
        for i in 0..D_MODEL {
            w_q[i * D_MODEL + i] = 1.0;
            w_k[i * D_MODEL + i] = 1.0;
        }
        Self {
            w_q,
            w_k,
            mu_sig: [0.0; D_MODEL],
            m_q: vec![0.0; D_MODEL * D_MODEL],
            v_q: vec![0.0; D_MODEL * D_MODEL],
            m_k: vec![0.0; D_MODEL * D_MODEL],
            v_k: vec![0.0; D_MODEL * D_MODEL],
            step: 0,
            null_floor: 0.35,
            frozen_checksum: None,
        }
    }

    fn checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &v in self
            .w_q
            .iter()
            .chain(self.w_k.iter())
            .chain(self.mu_sig.iter())
        {
            for b in v.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    fn is_frozen(&self) -> bool {
        self.frozen_checksum.is_some()
    }

    fn verify_frozen_0bit(&self) -> bool {
        match self.frozen_checksum {
            Some(ck) => self.checksum() == ck,
            None => true,
        }
    }

    fn matvec_unit(w: &[f64], x: &[f64; D_MODEL]) -> ([f64; D_MODEL], [f64; D_MODEL], f64) {
        let mut raw = [0.0; D_MODEL];
        let mut n2 = 0.0;
        for i in 0..D_MODEL {
            let row = &w[i * D_MODEL..(i + 1) * D_MODEL];
            let mut s = 0.0;
            for j in 0..D_MODEL {
                s += row[j] * x[j];
            }
            raw[i] = s;
            n2 += s * s;
        }
        let den = (n2 + 1e-8).sqrt();
        let mut u = [0.0; D_MODEL];
        for i in 0..D_MODEL {
            u[i] = raw[i] / den;
        }
        (raw, u, den)
    }

    fn unit_bwd(raw: &[f64; D_MODEL], den: f64, g_u: &[f64; D_MODEL]) -> [f64; D_MODEL] {
        let mut dot = 0.0;
        for i in 0..D_MODEL {
            dot += raw[i] * g_u[i];
        }
        let inv = 1.0 / den;
        let coeff = dot / (den * den * den);
        let mut g_raw = [0.0; D_MODEL];
        for i in 0..D_MODEL {
            g_raw[i] = g_u[i] * inv - raw[i] * coeff;
        }
        g_raw
    }

    fn center_unit(&self, sig: &[f64; D_MODEL]) -> [f64; D_MODEL] {
        let mut c = [0.0; D_MODEL];
        let mut n2 = 0.0;
        for d in 0..D_MODEL {
            let v = sig[d] - self.mu_sig[d];
            c[d] = v;
            n2 += v * v;
        }
        let den = (n2 + 1e-8).sqrt();
        for d in 0..D_MODEL {
            c[d] /= den;
        }
        c
    }

    fn encode_query(&self, sig: &[f64; D_MODEL]) -> [f64; D_MODEL] {
        let c = self.center_unit(sig);
        Self::matvec_unit(&self.w_q, &c).1
    }

    fn encode_key(&self, sig: &[f64; D_MODEL]) -> [f64; D_MODEL] {
        let c = self.center_unit(sig);
        Self::matvec_unit(&self.w_k, &c).1
    }

    fn train_pairs(
        &mut self,
        pairs: &[([f64; D_MODEL], [f64; D_MODEL])],
        epochs: usize,
        lr: f64,
        seed: u64,
    ) {
        assert!(
            self.frozen_checksum.is_none(),
            "Refusing to modify 0-bit frozen HippocampusV2 SurfaceRecallHead!"
        );
        let n = pairs.len();
        if n < 2 {
            return;
        }
        // Strip unlabeled Mini-BERT cone mean strictly on training signatures (eliminates RMSNorm anisotropy!)
        let mut mu = [0.0; D_MODEL];
        for (sq, sk) in pairs {
            for d in 0..D_MODEL {
                mu[d] += sq[d] + sk[d];
            }
        }
        let inv_tot = 1.0 / ((2 * n) as f64);
        for d in 0..D_MODEL {
            self.mu_sig[d] = mu[d] * inv_tot;
        }
        let centered_pairs: Vec<([f64; D_MODEL], [f64; D_MODEL])> = pairs
            .iter()
            .map(|(sq, sk)| (self.center_unit(sq), self.center_unit(sk)))
            .collect();
        let pairs = &centered_pairs;
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..n).collect();
        let margin = 0.42;
        let num_negs = 4usize.min(n - 1);

        for ep in 0..epochs {
            let cur_lr = lr * (1.0 - 0.5 * (ep as f64) / (epochs.max(1) as f64));
            for i in (1..n).rev() {
                let j = rng.usize_range(i + 1);
                order.swap(i, j);
            }
            for &idx in &order {
                let (ref sq, ref sk_pos) = pairs[idx];
                let (rq, uq, dq) = Self::matvec_unit(&self.w_q, sq);
                let (rk_pos, uk_pos, dk_pos) = Self::matvec_unit(&self.w_k, sk_pos);
                let mut s_pos = 0.0;
                for d in 0..D_MODEL {
                    s_pos += uq[d] * uk_pos[d];
                }

                let mut g_uq = [0.0; D_MODEL];
                let mut g_uk_pos = [0.0; D_MODEL];
                let mut neg_updates: Vec<(usize, [f64; D_MODEL], f64, [f64; D_MODEL])> = Vec::new();
                let mut active = false;

                for _ in 0..num_negs {
                    let mut j = rng.usize_range(n);
                    if j == idx {
                        j = (j + 1) % n;
                    }
                    let sk_neg = &pairs[j].1;
                    let (rk_neg, uk_neg, dk_neg) = Self::matvec_unit(&self.w_k, sk_neg);
                    let mut s_neg = 0.0;
                    for d in 0..D_MODEL {
                        s_neg += uq[d] * uk_neg[d];
                    }
                    let diff = margin - (s_pos - s_neg);
                    if diff > 0.0 {
                        active = true;
                        let w = 2.0 * diff;
                        let mut g_uk_neg = [0.0; D_MODEL];
                        for d in 0..D_MODEL {
                            g_uq[d] += w * (uk_neg[d] - uk_pos[d]);
                            g_uk_pos[d] += -w * uq[d];
                            g_uk_neg[d] = w * uq[d];
                        }
                        neg_updates.push((j, rk_neg, dk_neg, g_uk_neg));
                    }
                }
                if !active {
                    continue;
                }
                let g_rq = Self::unit_bwd(&rq, dq, &g_uq);
                let g_rk_pos = Self::unit_bwd(&rk_pos, dk_pos, &g_uk_pos);
                let mut gw_q = vec![0.0; D_MODEL * D_MODEL];
                let mut gw_k = vec![0.0; D_MODEL * D_MODEL];
                for i in 0..D_MODEL {
                    let gqi = g_rq[i];
                    let gki = g_rk_pos[i];
                    let rq_row = &mut gw_q[i * D_MODEL..(i + 1) * D_MODEL];
                    let rk_row = &mut gw_k[i * D_MODEL..(i + 1) * D_MODEL];
                    for j in 0..D_MODEL {
                        rq_row[j] = gqi * sq[j];
                        rk_row[j] = gki * sk_pos[j];
                    }
                }
                for (j_idx, rk_neg, dk_neg, g_uk_neg) in neg_updates {
                    let g_rk_neg = Self::unit_bwd(&rk_neg, dk_neg, &g_uk_neg);
                    let sk_neg = &pairs[j_idx].1;
                    for i in 0..D_MODEL {
                        let gni = g_rk_neg[i];
                        let rk_row = &mut gw_k[i * D_MODEL..(i + 1) * D_MODEL];
                        for c in 0..D_MODEL {
                            rk_row[c] += gni * sk_neg[c];
                        }
                    }
                }
                self.step += 1;
                let t = self.step as f64;
                let bc1 = 1.0 - 0.9f64.powf(t);
                let bc2 = 1.0 - 0.999f64.powf(t);
                for k in 0..(D_MODEL * D_MODEL) {
                    let gq = gw_q[k].clamp(-2.0, 2.0);
                    self.m_q[k] = 0.9 * self.m_q[k] + 0.1 * gq;
                    self.v_q[k] = 0.999 * self.v_q[k] + 0.001 * gq * gq;
                    self.w_q[k] -= cur_lr * (self.m_q[k] / bc1) / ((self.v_q[k] / bc2).sqrt() + 1e-8);

                    let gk = gw_k[k].clamp(-2.0, 2.0);
                    self.m_k[k] = 0.9 * self.m_k[k] + 0.1 * gk;
                    self.v_k[k] = 0.999 * self.v_k[k] + 0.001 * gk * gk;
                    self.w_k[k] -= cur_lr * (self.m_k[k] / bc1) / ((self.v_k[k] / bc2).sqrt() + 1e-8);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct HippocampusV2 {
    pub cfg: HippocampusV2Config,
    pub bootstrapper: Option<UnsupervisedBootstrapper>,
    pub encoder: BertHippocampusEncoder,
    pub episodic: SparseEpisodicBank,
    /// Stage 0.5 虚词三态专项门控头（只读复用 64 维隐状态，训完即 0-bit 冻结）
    pub function_gate: FunctionWordGate,
    /// 海马体内部私有表层语义检索头（绝不暴露 64 维向量给推理层）
    surface_recall: SurfaceRecallHead,
}

impl HippocampusV2 {
    pub fn new(cfg: HippocampusV2Config) -> Self {
        let gate_seed = cfg.encoder_cfg.seed;
        let encoder = BertHippocampusEncoder::new(cfg.encoder_cfg.clone());
        Self {
            cfg,
            bootstrapper: None,
            encoder,
            episodic: SparseEpisodicBank::new(),
            function_gate: FunctionWordGate::new(gate_seed),
            surface_recall: SurfaceRecallHead::new(),
        }
    }

    /// Stage 0.5：独立虚词三态专项训练（自然语言对照课 `OMIT / FLIP / SUBST` → 零 Softmax `ReLU²` 三态门控头）。
    /// 严格只读复用 64 维编码器，**零改动编码器/分词头/换位头/情景库权重**。
    pub fn train_function_word_curriculum(
        &mut self,
        lessons: &[FunctionWordLesson],
        epochs: usize,
    ) -> FunctionGateTrainReport {
        self.function_gate
            .train_curriculum(&self.encoder, lessons, epochs, 4e-3)
    }

    /// 在线增量单课补训虚词三态门控头（无需重训编码器或关系层）。
    pub fn learn_function_word_lesson(
        &mut self,
        lesson: &FunctionWordLesson,
        steps: usize,
    ) -> usize {
        self.function_gate
            .learn_lesson_online(&self.encoder, lesson, steps, 4e-3)
    }

    /// 对整句输出每个词的三态角色及打分（只读，不暴露 64 维隐向量）。
    pub fn classify_sentence_roles(
        &self,
        sentence: &str,
    ) -> Vec<(String, WordRoleClass, [f64; 3])> {
        let trimmed = sentence.trim();
        let (tokens, _) = self.segment_text(trimmed);
        let spans = tokens_to_char_spans(&tokens);
        let chars: Vec<char> = trimmed.chars().collect();
        if chars.is_empty() || tokens.is_empty() {
            return Vec::new();
        }
        let fwd = self.encoder.forward_chars_readonly(&chars, None);
        let preds = self
            .function_gate
            .classify_spans_from_hidden(&fwd.hidden, &chars, &tokens, &spans);
        tokens
            .into_iter()
            .zip(preds)
            .map(|(t, (role, sc))| (t, role, sc))
            .collect()
    }

    /// 独立训练海马体地基：
    /// 1. 纯无监督统计（PMI + 左右分支熵）自举初始切词边界；
    /// 2. 写入稀疏精确死记库并纯 LCS 提炼句式骨架；
    /// 3. 联合训练 64 维双向类 BERT 编码器的裁剪点位头与换位检测头。
    pub fn train_foundation(&mut self, sentences: &[String], epochs: usize) -> TrainReport {
        // 1. 纯无监督统计自举分词边界（零外部词典；若已通过 train_segmentation_standalone 预建自举器则直接复用其开放词表统计！）
        let bootstrapper = match self.bootstrapper.take() {
            Some(b) => b,
            None => UnsupervisedBootstrapper::fit(sentences, self.cfg.bootstrap_cfg.clone()),
        };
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
                    // 任务 1a：无监督自举分词裁剪点位学习（完整句）
                    let l_cut = self.encoder.accumulate_cut_loss(sent, cuts, inv_bs, &mut grad);
                    ep_cut_loss += l_cut * (chunk.len() as f64);

                    // 任务 1b：轻量截断前缀一致性增强（保持换位头主梯度主导，专项前缀强化由 train_segmentation_standalone 承担）
                    if tokens.len() >= 4 && ep % 2 == 0 {
                        let max_tok = tokens.len() - 1;
                        let pref_toks = 2 + ((ep * 7 + idx) % (max_tok - 1));
                        let pref_sent: String = tokens[..pref_toks].concat();
                        let pref_chars = pref_sent.chars().count();
                        if pref_chars >= 2 && pref_chars - 1 <= cuts.len() {
                            let l_pref = self.encoder.accumulate_cut_loss(
                                &pref_sent,
                                &cuts[..(pref_chars - 1)],
                                0.15 * inv_bs,
                                &mut grad,
                            );
                            ep_cut_loss += l_pref * (chunk.len() as f64);
                        }
                    }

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
            let (_, pred_cuts) = self.segment_text(sent);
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
        self.refresh_surface_keys();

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

    /// 独立精准分词专项训练（仅训练 64 维海马体切词边界头 + 无监督统计自举器 + 截断前缀一致增强）：
    /// 适合在接关系层之前先单独把分词地基打牢，零外部词典、零停用词表。
    pub fn train_segmentation_standalone(&mut self, sentences: &[String], epochs: usize) -> f64 {
        let bootstrapper = match self.bootstrapper.take() {
            Some(mut b) => {
                b.observe_sentences(sentences);
                b
            }
            None => UnsupervisedBootstrapper::fit(sentences, self.cfg.bootstrap_cfg.clone()),
        };
        let mut prepared: Vec<(String, Vec<String>, Vec<bool>)> = Vec::with_capacity(sentences.len());
        for sent in sentences {
            let trimmed = sent.trim();
            if trimmed.chars().count() < 2 {
                continue;
            }
            self.encoder.ensure_sentence_chars(trimmed);
            let (tokens, cuts) = bootstrapper.segment_with_cuts(trimmed);
            prepared.push((trimmed.to_string(), tokens, cuts));
        }
        self.bootstrapper = Some(bootstrapper);

        let batch_size = 8usize.min(prepared.len().max(1));
        let mut order: Vec<usize> = (0..prepared.len()).collect();
        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = self.encoder.next_rng_usize(i + 1);
                order.swap(i, j);
            }
            let lr_decay = 1.0 - 0.55 * (ep as f64 / epochs.max(1) as f64);
            let cur_lr = self.cfg.encoder_cfg.lr * lr_decay;
            for chunk in order.chunks(batch_size) {
                let mut grad = self.encoder.zero_grad();
                let inv_bs = 1.0 / (chunk.len() as f64);
                for &idx in chunk {
                    let (ref sent, ref tokens, ref cuts) = prepared[idx];
                    let _ = self.encoder.accumulate_cut_loss(sent, cuts, inv_bs, &mut grad);
                    if tokens.len() >= 4 {
                        let max_tok = tokens.len() - 1;
                        let pref_toks = 2 + self.encoder.next_rng_usize(max_tok - 1);
                        let pref_sent: String = tokens[..pref_toks].concat();
                        let pref_chars = pref_sent.chars().count();
                        if pref_chars >= 2 && pref_chars - 1 <= cuts.len() {
                            let _ = self.encoder.accumulate_cut_loss(
                                &pref_sent,
                                &cuts[..(pref_chars - 1)],
                                0.75 * inv_bs,
                                &mut grad,
                            );
                        }
                    }
                }
                self.encoder.apply_adamw(&grad, Some(cur_lr));
            }
        }
        let mut tot = 0usize;
        let mut ok = 0usize;
        for (sent, _, cuts) in &prepared {
            let (_, pred_cuts) = self.segment_text(sent);
            for (p, t) in pred_cuts.iter().zip(cuts.iter()) {
                tot += 1;
                if p == t {
                    ok += 1;
                }
            }
        }
        if tot == 0 { 1.0 } else { ok as f64 / tot as f64 }
    }

    /// 融合 64 维双向裁剪头与开放词表无监督自举器的精准切词解码：
    /// - 编码器高置信边界（p <= 0.25 或 p >= 0.75）直接听 64 维神经编码器；
    /// - 遇到流式新字（编码器冻结后尚未见过的 OOV 字符，如 Stage 3 的「改任」）或神经边界不确定区间（0.25..0.75）时，
    ///   无缝回退到实时开放词表无监督自举边界，既保 0-bit 冻结编码器又保新词不断裂！
    pub fn segment_text(&self, sentence: &str) -> (Vec<String>, Vec<bool>) {
        let trimmed = sentence.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        let n = chars.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        if n == 1 {
            return (vec![chars[0].to_string()], Vec::new());
        }
        let (_, mut cuts, probs) = self.encoder.segment_with_cuts(trimmed, self.cfg.cut_threshold);
        if let Some(ref boot) = self.bootstrapper {
            let (_, b_cuts) = boot.segment_with_cuts(trimmed);
            for t in 0..(n - 1) {
                if is_boundary_punct(chars[t]) || is_boundary_punct(chars[t + 1]) {
                    cuts[t] = true;
                    continue;
                }
                let oov_pair = !self.encoder.has_char(chars[t]) || !self.encoder.has_char(chars[t + 1]);
                let uncertain = probs[t] > 0.25 && probs[t] < 0.75;
                // 若相邻双字在开放统计词表中具有明确成词凝聚分（如流式新词「改任」），或神经边界不确定/含新字，采纳自举边界
                let pair_str: String = [chars[t], chars[t + 1]].iter().collect();
                let strong_new_bigram = oov_pair && boot.word_score(&pair_str).is_some();
                if oov_pair || uncertain || strong_new_bigram {
                    cuts[t] = b_cuts[t];
                }
            }
        }
        let mut tokens = Vec::new();
        let mut start = 0;
        for t in 0..(n - 1) {
            if cuts[t] {
                tokens.push(chars[start..=t].iter().collect());
                start = t + 1;
            }
        }
        tokens.push(chars[start..n].iter().collect());
        (tokens, cuts)
    }

    /// 候选分词生成器（供关系层推理逻辑反推最佳切分！零硬编码、零偷看关系房）：
    /// - 候选 0 恒为 `segment_text` 的主切分；
    /// - 找出最不确定的少数非标点字符边界（优先「64 维神经头与无监督自举器意见分歧的边界」，再按 `|p - 0.5|` 最小排序，最多取 3 处）；
    /// - 枚举至多 `max_cands` 组（如 `<= 8` 组）边界翻转候选，交给关系层用自身 3D 推理逻辑择优（谁能点亮闭环就听谁的！）。
    pub fn segment_candidates(&self, sentence: &str, max_cands: usize) -> Vec<Vec<String>> {
        let trimmed = sentence.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        let n = chars.len();
        if n == 0 || max_cands == 0 {
            return Vec::new();
        }
        let (base_toks, base_cuts) = self.segment_text(trimmed);
        if n == 1 || max_cands == 1 {
            return vec![base_toks];
        }
        let (_, _, probs) = self.encoder.segment_with_cuts(trimmed, self.cfg.cut_threshold);
        let boot_cuts = self
            .bootstrapper
            .as_ref()
            .map(|b| b.segment_with_cuts(trimmed).1);

        // 对全部非标点边界按不确定度打分：神经头与自举器分歧最优先，其次按 |p - 0.5| 最小排序
        let mut ambig: Vec<(usize, bool, f64)> = Vec::new();
        for t in 0..(n - 1) {
            if is_boundary_punct(chars[t]) || is_boundary_punct(chars[t + 1]) {
                continue;
            }
            let disagree = boot_cuts
                .as_ref()
                .map(|bc| bc[t] != base_cuts[t])
                .unwrap_or(false);
            let margin = (probs[t] - 0.5).abs();
            ambig.push((t, disagree, margin));
        }
        ambig.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let flip_pos: Vec<usize> = ambig.into_iter().take(3).map(|x| x.0).collect();
        let k = flip_pos.len();
        if k == 0 {
            return vec![base_toks];
        }

        let decode_cuts = |cuts: &[bool]| -> Vec<String> {
            let mut toks = Vec::new();
            let mut start = 0usize;
            for t in 0..(n - 1) {
                if cuts[t] {
                    toks.push(chars[start..=t].iter().collect());
                    start = t + 1;
                }
            }
            toks.push(chars[start..n].iter().collect());
            toks
        };

        // 按翻转位数从少到多枚举（0 位 = 主切分，1 位 = 单边界消歧，2~3 位 = 联合消歧）
        let mut masks: Vec<usize> = (0..(1usize << k)).collect();
        masks.sort_by_key(|m| (m.count_ones(), *m));

        let mut out: Vec<Vec<String>> = Vec::with_capacity(max_cands.min(masks.len()));
        for mask in masks {
            if out.len() >= max_cands {
                break;
            }
            let mut cuts = base_cuts.clone();
            for bit in 0..k {
                if (mask & (1usize << bit)) != 0 {
                    let pos = flip_pos[bit];
                    cuts[pos] = !cuts[pos];
                }
            }
            let toks = decode_cuts(&cuts);
            if !out.contains(&toks) {
                out.push(toks);
            }
        }
        out
    }

    /// 零遗忘增量追加背诵新句（仅写入稀疏精确死记库并增量观测开放词表统计，不改写编码器已有权重）。
    pub fn memorize_new_sentence(&mut self, sentence: &str) -> usize {
        let trimmed = sentence.trim();
        if let Some(ref mut boot) = self.bootstrapper {
            boot.observe_sentences(&[trimmed.to_string()]);
        } else {
            self.bootstrapper = Some(UnsupervisedBootstrapper::fit(
                &[trimmed.to_string()],
                self.cfg.bootstrap_cfg.clone(),
            ));
        }
        let (tokens, _) = self.segment_text(trimmed);
        let id = self.episodic.memorize(trimmed, tokens);
        let key = self
            .surface_recall
            .encode_key(&self.pool_surface_signature_private(trimmed));
        self.episodic.set_surface_key(id, key);
        self.episodic.rebuild_skeletons();
        id
    }

    /// 零遗忘批量增量追加背诵新句（仅 1 次批量更新开放词表统计 + 1 次重建骨架，消除逐句调用 `rebuild_skeletons()` 的 `O(N²)` 开销，绝不改写编码器权重！）。
    pub fn memorize_new_sentences_batch(&mut self, sentences: &[String]) -> usize {
        let trimmed: Vec<String> = sentences
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if trimmed.is_empty() {
            return 0;
        }
        if let Some(ref mut boot) = self.bootstrapper {
            boot.observe_sentences(&trimmed);
        } else {
            self.bootstrapper = Some(UnsupervisedBootstrapper::fit(
                &trimmed,
                self.cfg.bootstrap_cfg.clone(),
            ));
        }
        let before = self.episodic.len();
        for s in &trimmed {
            let (tokens, _) = self.segment_text(s);
            let id = self.episodic.memorize(s, tokens);
            let key = self
                .surface_recall
                .encode_key(&self.pool_surface_signature_private(s));
            self.episodic.set_surface_key(id, key);
        }
        self.episodic.rebuild_skeletons();
        self.episodic.len().saturating_sub(before)
    }

    /// 海马体内部私有表层语义汇集（只读复用小 BERT 64 维隐状态 + 虚词门控滤除 `Glue` 噪声，
    /// 绝不除以句长稀释，绝不暴露给推理层！）。
    fn pool_surface_signature_private(&self, sentence: &str) -> [f64; D_MODEL] {
        let trimmed = sentence.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        if chars.is_empty() {
            return [0.0; D_MODEL];
        }
        let (tokens, _) = self.segment_text(trimmed);
        let spans = tokens_to_char_spans(&tokens);
        let fwd = self.encoder.forward_chars_readonly(&chars, None);
        let roles: Vec<WordRoleClass> = if self.function_gate.is_trained() {
            self.function_gate
                .classify_spans_from_hidden(&fwd.hidden, &chars, &tokens, &spans)
                .into_iter()
                .map(|(r, _)| r)
                .collect()
        } else {
            vec![WordRoleClass::Content; tokens.len()]
        };

        let mut acc = [0.0; D_MODEL];
        let mut active_chars = 0usize;
        for ((tok, &(s, e)), role) in tokens.iter().zip(spans.iter()).zip(roles.iter()) {
            if tok.chars().all(is_boundary_punct) || *role == WordRoleClass::Glue {
                continue;
            }
            for c_idx in s..e.min(fwd.hidden.len()) {
                for d in 0..D_MODEL {
                    acc[d] += fwd.hidden[c_idx][d];
                }
                active_chars += 1;
            }
        }
        if active_chars == 0 {
            for h in &fwd.hidden {
                for d in 0..D_MODEL {
                    acc[d] += h[d];
                }
            }
        }
        let n2: f64 = acc.iter().map(|v| v * v).sum();
        let den = (n2 + 1e-8).sqrt();
        for v in &mut acc {
            *v /= den;
        }
        acc
    }

    /// 训练海马体内部小 BERT 表层语义检索头（仅在海马体内部学习基本问-答/同话题表层关联，
    /// 零 Softmax、零硬编码词表、严格只读小 BERT 编码器，训完刷新索引并可选 0-bit 冻结）。
    pub fn train_surface_recall(
        &mut self,
        pairs: &[(String, String)],
        epochs: usize,
        lr: f64,
        seed: u64,
    ) {
        let pair_sigs: Vec<([f64; D_MODEL], [f64; D_MODEL])> = pairs
            .iter()
            .map(|(q, a)| {
                (
                    self.pool_surface_signature_private(q),
                    self.pool_surface_signature_private(a),
                )
            })
            .collect();
        self.surface_recall.train_pairs(&pair_sigs, epochs, lr, seed);
        self.refresh_surface_keys();
    }

    /// 使用无重叠训练无关句对校准海马体表层语义零噪声底（严格零测试集偷看！）。
    pub fn calibrate_surface_null_floor(
        &mut self,
        unrelated_pairs: &[(String, String)],
        quantile: f64,
    ) -> f64 {
        if unrelated_pairs.is_empty() {
            return self.surface_recall.null_floor;
        }
        let mut sims = Vec::with_capacity(unrelated_pairs.len());
        for (q, d) in unrelated_pairs {
            let qv = self
                .surface_recall
                .encode_query(&self.pool_surface_signature_private(q));
            let kv = self
                .surface_recall
                .encode_key(&self.pool_surface_signature_private(d));
            let mut dot = 0.0;
            for i in 0..D_MODEL {
                dot += qv[i] * kv[i];
            }
            sims.push(dot.max(0.0));
        }
        sims.sort_by(|a, b| a.total_cmp(b));
        let idx = (((sims.len() - 1) as f64) * quantile.clamp(0.5, 0.99)).round() as usize;
        self.surface_recall.null_floor = sims[idx.min(sims.len() - 1)];
        self.surface_recall.null_floor
    }

    /// 刷新稀疏死记库中每条原句对应的私有表层语义键（绝不改写原句文本）。
    pub fn refresh_surface_keys(&mut self) {
        let texts: Vec<String> = self
            .episodic
            .entries()
            .iter()
            .map(|e| e.raw_text.clone())
            .collect();
        for (id, text) in texts.iter().enumerate() {
            let key = self
                .surface_recall
                .encode_key(&self.pool_surface_signature_private(text));
            self.episodic.set_surface_key(id, key);
        }
    }

    pub fn freeze_surface_recall(&mut self) {
        self.surface_recall.freeze();
    }

    pub fn verify_surface_recall_frozen_0bit(&self) -> bool {
        self.surface_recall.verify_frozen_0bit()
    }

    pub fn is_surface_recall_frozen(&self) -> bool {
        self.surface_recall.is_frozen()
    }

    pub fn surface_null_floor(&self) -> f64 {
        self.surface_recall.null_floor
    }

    /// 双路海马体资料检索（精确死记稀疏 IDF + 小 BERT 表层语义检索）：
    /// - 绝不覆盖或篡改精确死记原话；
    /// - 遇到零字面重叠/换词问句时，自动由小 BERT 表层语义翻出相关原资料；
    /// - 若精确库与表层语义均低于零噪声底，诚实返回空列表（`∅`），绝不瞎编；
    /// - 全程只输出纯符号原资料简报 [`MaterialBriefing`]，严守「表层 64 维向量绝不漏进推理层」！
    pub fn recall_materials(&self, query: &str, top_k: usize) -> Vec<MaterialBriefing> {
        if top_k == 0 || self.episodic.is_empty() {
            return Vec::new();
        }
        let read = self.read_sentence(query);
        let active_cues: Vec<String> = read
            .tokens
            .iter()
            .zip(read.token_roles.iter())
            .filter(|(t, r)| !t.chars().all(is_boundary_punct) && **r != WordRoleClass::Glue)
            .map(|(t, _)| t.clone())
            .collect();
        let cues = if active_cues.is_empty() {
            read.tokens.clone()
        } else {
            active_cues
        };

        // 路径 1：精确死记稀疏 IDF 倒排召回
        let exact_hits = self
            .episodic
            .recall_sparse_idf(&cues, top_k.saturating_mul(3).max(6));
        let mut by_id: FxHashMap<usize, MaterialBriefing> = FxHashMap::default();
        for (hit, idf_score) in exact_hits {
            let entry = &self.episodic.entries()[hit.entry_id];
            by_id.insert(
                hit.entry_id,
                MaterialBriefing {
                    entry_id: hit.entry_id,
                    raw_text: hit.raw_text,
                    tokens: entry.tokens.clone(),
                    matched_cues: hit.matched_cues,
                    total_cues: hit.total_cues,
                    verbatim_idf: idf_score,
                    exact_order_match: hit.exact_order_match,
                    surface_sim: 0.0,
                    recall_source: MaterialRecallSource::VerbatimExact,
                    order_conflicts: Vec::new(),
                },
            );
        }

        // 路径 2：海马体内部小 BERT 表层语义检索（专治零字面重叠/换词问法）
        let q_vec = self
            .surface_recall
            .encode_query(&self.pool_surface_signature_private(query));
        let floor = self.surface_recall.null_floor;
        let mut surf_cands: Vec<(usize, f64)> = Vec::new();
        for entry in self.episodic.entries() {
            if let Some(k_vec) = self.episodic.surface_key(entry.id) {
                let mut sim = 0.0;
                for d in 0..D_MODEL {
                    sim += q_vec[d] * k_vec[d];
                }
                let sim = sim.max(0.0);
                if let Some(existing) = by_id.get_mut(&entry.id) {
                    existing.surface_sim = sim;
                    if sim > floor {
                        existing.recall_source = MaterialRecallSource::DualConfirmed;
                    }
                } else if sim > floor {
                    surf_cands.push((entry.id, sim));
                }
            }
        }
        surf_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (id, sim) in surf_cands.into_iter().take(top_k.saturating_mul(2).max(4)) {
            let entry = &self.episodic.entries()[id];
            by_id.insert(
                id,
                MaterialBriefing {
                    entry_id: id,
                    raw_text: entry.raw_text.clone(),
                    tokens: entry.tokens.clone(),
                    matched_cues: 0,
                    total_cues: cues.len(),
                    verbatim_idf: 0.0,
                    exact_order_match: false,
                    surface_sim: sim,
                    recall_source: MaterialRecallSource::MiniBertSurface,
                    order_conflicts: Vec::new(),
                },
            );
        }

        // 附加实例级异序冲突报警（仅针对本次查询触发的冲突条目）
        for conf in &read.order_conflicts {
            if let Some(b) = by_id.get_mut(&conf.memory_id) {
                b.order_conflicts.push(conf.clone());
            }
        }

        let mut out: Vec<MaterialBriefing> = by_id.into_values().collect();
        out.sort_by(|a, b| {
            // 严格分层保真：精确死记命中（`verbatim_idf > 0`）永远排在纯表层猜测之前且按稀疏 IDF 排序，
            // 绝不允许弱表层语义分覆盖精确原话；仅在精确 IDF 相等或零字面重叠兜底时由小 BERT 表层语义决胜！
            let a_has_exact = a.verbatim_idf > 0.0;
            let b_has_exact = b.verbatim_idf > 0.0;
            b_has_exact
                .cmp(&a_has_exact)
                .then_with(|| {
                    if a_has_exact {
                        b.verbatim_idf
                            .total_cmp(&a.verbatim_idf)
                            .then_with(|| b.matched_cues.cmp(&a.matched_cues))
                            .then_with(|| b.exact_order_match.cmp(&a.exact_order_match))
                            .then_with(|| b.surface_sim.total_cmp(&a.surface_sim))
                    } else {
                        b.surface_sim.total_cmp(&a.surface_sim)
                    }
                })
                .then_with(|| a.entry_id.cmp(&b.entry_id))
        });
        out.truncate(top_k);
        out
    }

    /// 海马体 → 关系网络单向读句接口（只读，不接受反哺，不暴露内部 64 维向量）。
    pub fn read_sentence(&self, sentence: &str) -> ReadOutput {
        let trimmed = sentence.trim();
        let (tokens, _) = self.segment_text(trimmed);
        let spans = tokens_to_char_spans(&tokens);
        let (swap_out, fwd_opt): (SwapScoreOutput, _) = self.encoder.score_swap_with_cache(trimmed);
        let token_roles = if self.function_gate.is_trained() {
            if let Some(ref cache) = fwd_opt {
                self.function_gate
                    .classify_spans_from_hidden(&cache.hidden, &cache.chars, &tokens, &spans)
                    .into_iter()
                    .map(|(r, _)| r)
                    .collect()
            } else {
                vec![WordRoleClass::Content; tokens.len()]
            }
        } else {
            vec![WordRoleClass::Content; tokens.len()]
        };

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
            token_roles,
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
        let (tokens, _) = self.segment_text(trimmed);
        let spans = tokens_to_char_spans(&tokens);
        let forces = self.encoder.probe_subtraction_forces(trimmed, &spans);
        (tokens, forces)
    }

    /// 快速造句接口：接收推理层推出的关键客观词（及可选方向约束），一次性排座出句（严格只读、不反哺）。
    pub fn realize_sentence(&self, req: &RealizeRequest) -> RealizeResult {
        self.episodic.realize(req, &self.encoder)
    }

    /// 综合位级校验和（覆盖编码器、虚词三态门、表层检索头、死记情景前缀）。
    pub fn checksum_all(&self) -> u64 {
        let mut h = self.encoder.checksum();
        h = h.rotate_left(13) ^ self.function_gate.checksum();
        h = h.rotate_left(13) ^ self.surface_recall.checksum();
        h = h.rotate_left(13) ^ self.episodic.prefix_checksum(self.episodic.len());
        h
    }

    /// 位级无损序列化海马体全部私有状态（绝不向推理层暴露 64D 表层向量）。
    pub fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use bin_io::*;
        write_f64(w, self.cfg.cut_threshold)?;
        write_f64(w, self.cfg.swap_pos_weight)?;
        write_u64(w, self.cfg.swaps_per_sentence as u64)?;
        write_u64(w, self.cfg.bootstrap_cfg.max_word_len as u64)?;
        write_u64(w, self.cfg.bootstrap_cfg.min_count as u64)?;
        write_f64(w, self.cfg.bootstrap_cfg.pmi_weight)?;
        write_f64(w, self.cfg.bootstrap_cfg.entropy_weight)?;
        write_f64(w, self.cfg.bootstrap_cfg.length_bonus)?;
        write_f64(w, self.cfg.bootstrap_cfg.min_word_score)?;

        match &self.bootstrapper {
            Some(boot) => {
                write_u8(w, 1)?;
                boot.write_binary(w)?;
            }
            None => write_u8(w, 0)?,
        }
        self.encoder.write_binary(w)?;
        self.episodic.write_binary(w)?;
        self.function_gate.write_binary(w)?;
        self.surface_recall.write_binary(w)
    }

    /// 位级无损反序列化海马体并硬校验表层检索头 `0-bit` 冻结指纹。
    #[inline(never)]
    pub fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use bin_io::*;
        let cut_threshold = read_f64(r)?;
        let swap_pos_weight = read_f64(r)?;
        let swaps_per_sentence = read_u64(r)? as usize;
        let bootstrap_cfg = BootstrapSegConfig {
            max_word_len: read_u64(r)? as usize,
            min_count: read_u64(r)? as usize,
            pmi_weight: read_f64(r)?,
            entropy_weight: read_f64(r)?,
            length_bonus: read_f64(r)?,
            min_word_score: read_f64(r)?,
        };
        let bootstrapper = if read_u8(r)? == 1 {
            Some(UnsupervisedBootstrapper::read_binary(r)?)
        } else {
            None
        };
        let encoder = BertHippocampusEncoder::read_binary(r)?;
        let encoder_cfg = encoder.cfg.clone();
        let episodic = SparseEpisodicBank::read_binary(r)?;
        let function_gate = FunctionWordGate::read_binary(r, encoder_cfg.seed)?;
        let surface_recall = SurfaceRecallHead::read_binary(r)?;
        Ok(Self {
            cfg: HippocampusV2Config {
                bootstrap_cfg,
                encoder_cfg,
                cut_threshold,
                swap_pos_weight,
                swaps_per_sentence,
            },
            bootstrapper,
            encoder,
            episodic,
            function_gate,
            surface_recall,
        })
    }
}

impl SurfaceRecallHead {
    fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use bin_io::*;
        write_f64_slice(w, &self.w_q)?;
        write_f64_slice(w, &self.w_k)?;
        write_f64_slice(w, &self.mu_sig)?;
        write_u64(w, self.step as u64)?;
        write_f64(w, self.null_floor)?;
        match self.frozen_checksum {
            Some(ck) => {
                write_u8(w, 1)?;
                write_u64(w, ck)
            }
            None => write_u8(w, 0),
        }
    }

    fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use bin_io::*;
        let w_q = read_f64_vec(r, D_MODEL * D_MODEL)?;
        let w_k = read_f64_vec(r, D_MODEL * D_MODEL)?;
        let mut mu_sig = [0.0; D_MODEL];
        read_f64_slice(r, &mut mu_sig)?;
        let step = read_u64(r)? as usize;
        let null_floor = read_f64(r)?;
        let frozen_checksum = if read_u8(r)? == 1 {
            Some(read_u64(r)?)
        } else {
            None
        };
        let head = Self {
            w_q,
            w_k,
            mu_sig,
            m_q: vec![0.0; D_MODEL * D_MODEL],
            v_q: vec![0.0; D_MODEL * D_MODEL],
            m_k: vec![0.0; D_MODEL * D_MODEL],
            v_k: vec![0.0; D_MODEL * D_MODEL],
            step,
            null_floor,
            frozen_checksum,
        };
        if !head.verify_frozen_0bit() {
            return Err("HippocampusV2 SurfaceRecallHead 0-bit checksum mismatch!".to_string());
        }
        Ok(head)
    }
}

pub(crate) mod bin_io {
    use std::io::{Read, Write};

    fn io_err(e: std::io::Error) -> String {
        format!("HippocampusV2 I/O error: {}", e)
    }
    pub fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<(), String> {
        w.write_all(&[v]).map_err(io_err)
    }
    pub fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
        let mut b = [0u8; 1];
        r.read_exact(&mut b).map_err(io_err)?;
        Ok(b[0])
    }
    pub fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
        w.write_all(&v.to_le_bytes()).map_err(io_err)
    }
    pub fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).map_err(io_err)?;
        Ok(u32::from_le_bytes(b))
    }
    pub fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
        w.write_all(&v.to_le_bytes()).map_err(io_err)
    }
    pub fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).map_err(io_err)?;
        Ok(u64::from_le_bytes(b))
    }
    pub fn write_f64<W: Write>(w: &mut W, v: f64) -> Result<(), String> {
        w.write_all(&v.to_le_bytes()).map_err(io_err)
    }
    pub fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).map_err(io_err)?;
        Ok(f64::from_le_bytes(b))
    }
    pub fn write_f64_slice<W: Write>(w: &mut W, s: &[f64]) -> Result<(), String> {
        for &v in s {
            write_f64(w, v)?;
        }
        Ok(())
    }
    pub fn read_f64_slice<R: Read>(r: &mut R, dst: &mut [f64]) -> Result<(), String> {
        for v in dst.iter_mut() {
            *v = read_f64(r)?;
        }
        Ok(())
    }
    pub fn read_f64_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; len];
        read_f64_slice(r, &mut out)?;
        Ok(out)
    }
    pub fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
        let b = s.as_bytes();
        write_u32(w, b.len() as u32)?;
        w.write_all(b).map_err(io_err)
    }
    pub fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
        let len = read_u32(r)? as usize;
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).map_err(io_err)?;
        String::from_utf8(buf).map_err(|e| format!("HippocampusV2 UTF-8 error: {}", e))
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
    use crate::hippocampus_v2::encoder::AttentionMode;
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

    #[test]
    fn t8_standalone_precise_segmentation_and_prefix_consistency() {
        let load_clauses = |path: &str, dedup: bool| -> Vec<String> {
            let raw = std::fs::read_to_string(path).expect("read corpus");
            let mut seen = rustc_hash::FxHashSet::default();
            let mut out = Vec::new();
            for line in raw.lines() {
                for part in line.split('。') {
                    let t = part.trim();
                    if t.chars().count() >= 4 {
                        let s = format!("{}。", t);
                        if !dedup || seen.insert(s.clone()) {
                            out.push(s);
                        }
                    }
                }
            }
            out
        };
        let mut corpus = Vec::new();
        corpus.extend(load_clauses("../data/event_stories.txt", true).into_iter().take(80));
        corpus.extend(load_clauses("../data/self_explanation.txt", true));
        // transfer_stories 保留自然出现频次（职级提高了/降低了/没有变在 16 段里重复出现）
        corpus.extend(load_clauses("../data/transfer_stories.txt", false));

        let mut cfg = HippocampusV2Config::default();
        cfg.encoder_cfg.attn_mode = AttentionMode::SparseReLuSq;
        cfg.encoder_cfg.seed = 31;
        let mut hippo = HippocampusV2::new(cfg);
        let acc = hippo.train_segmentation_standalone(&corpus, 28);
        println!("[T8 STANDALONE SEG] corpus={} cut_acc={:.4}", corpus.len(), acc);

        let check_pairs = [
            ("周宁封林青为队长。", "周宁封林青为"),
            ("老赵封阿明为队长。", "老赵封阿明为"),
            ("如果气温升高，湖面的冰层变薄了。", "如果气温升高，湖面的冰层"),
            ("如果气温降低，湖面的冰层变厚了。", "如果气温降低，湖面的冰层"),
            ("当一个人的职位上升，他手里的权力往往会增大。", "当一个人的职位上升，他手里的权力往往会"),
            ("学徒改任掌柜。", "学徒改任掌柜"),
            ("掌柜改任学徒。", "掌柜改任学徒"),
            ("职级提高了。", "职级提高"),
            ("见习工改任普通员工。", "见习工改任普通员工"),
        ];
        let mut prefix_exact = 0usize;
        for (full, pref) in &check_pairs {
            let tf = hippo.read_sentence(full).tokens;
            let tp = hippo.read_sentence(pref).tokens;
            let is_pref = tf.len() >= tp.len() && tf[..tp.len()] == tp[..];
            if is_pref {
                prefix_exact += 1;
            }
            println!("  [T8] full={:?}\n       pref={:?} (prefix_match={})", tf, tp, is_pref);
        }
        assert!(acc >= 0.94, "expected standalone seg acc >= 0.94, got {}", acc);
        // 确认不再出现典型跨界错粘残片
        let ice = hippo.read_sentence("如果气温升高，湖面的冰层变薄了。").tokens;
        assert!(
            !ice.iter().any(|t| t == "的冰" || t == "层变" || t == "薄了"),
            "ice sentence still has glued fragments: {:?}",
            ice
        );
        let feng = hippo.read_sentence("周宁封林青为队长。").tokens;
        assert!(
            !feng.iter().any(|t| t == "为队长"),
            "feng sentence still glued 为队长: {:?}",
            feng
        );
        let tr = hippo.read_sentence("学徒改任掌柜。").tokens;
        assert!(
            tr.iter().any(|t| t == "改任") && tr.iter().any(|t| t == "掌柜"),
            "transfer sentence lost 改任/掌柜: {:?}",
            tr
        );
        assert!(
            prefix_exact >= 7,
            "expected >= 7/9 exact prefix consistency, got {}/9",
            prefix_exact
        );
    }

    #[test]
    fn t9_function_word_gate_gradients_and_zero_shot_slot() {
        let mut cfg = HippocampusV2Config::default();
        cfg.encoder_cfg.attn_mode = AttentionMode::SparseReLuSq;
        cfg.encoder_cfg.seed = 31;
        let mut hippo = HippocampusV2::new(cfg);

        // 先用极简基础语料预热 64 维双向编码器
        let base_sents: Vec<String> = vec![
            "湖面的冰层变薄了。".into(),
            "山上的积雪融化了。".into(),
            "气温升高，冰层变薄。".into(),
            "气温升高，冰层不变薄。".into(),
            "周宁封林青为队长。".into(),
            "周宁没有封林青为队长。".into(),
            "人喝水。".into(),
            "国强盛。".into(),
            "王下令。".into(),
        ];
        let _ = hippo.train_foundation(&base_sents, 8);

        // 1. 解析梯度 vs 数值有限差分核验（零 Softmax ReLU² 门控头）
        let max_grad_err = hippo.function_gate.numerical_gradient_max_error(
            &hippo.encoder,
            "湖面的冰层变薄了。",
            (2, 3),
            WordRoleClass::Glue,
        );
        println!("[T9 FUNC_GATE GRAD] max_err={:.3e}", max_grad_err);
        assert!(
            max_grad_err < 1e-5,
            "FunctionWordGate analytical gradient error too large: {}",
            max_grad_err
        );

        // 2. 加载自然语言虚词对照课程（零硬编码停用词），验证编码器/情景库 0-bit 不动且三态拟合高准
        let lessons = function_gate::load_curriculum_tsv(std::path::Path::new(
            "../data/function_word_curriculum.tsv",
        ));
        assert!(
            lessons.len() >= 80,
            "expected >= 80 contrastive lessons in data/function_word_curriculum.tsv, got {}",
            lessons.len()
        );
        let vocab_before = hippo.encoder.char_vocab_size();
        let epi_before = hippo.episodic.prefix_checksum(hippo.episodic.len());
        let rep = hippo.train_function_word_curriculum(&lessons, 60);
        println!(
            "[T9 FUNC_GATE TRAIN] lessons={} ex={} (G:{} S:{} C:{}) loss={:.4}->{:.4} ctx_acc={:.3} comb_acc={:.3}",
            rep.lessons,
            rep.extracted_examples,
            rep.glue_examples,
            rep.switch_examples,
            rep.content_examples,
            rep.initial_loss,
            rep.final_loss,
            rep.ctx_only_acc,
            rep.combined_acc
        );
        assert_eq!(hippo.encoder.char_vocab_size(), vocab_before);
        assert_eq!(
            hippo.episodic.prefix_checksum(hippo.episodic.len()),
            epi_before
        );
        assert!(
            rep.final_loss < rep.initial_loss * 0.25,
            "expected loss to drop sharply: {:.4} -> {:.4}",
            rep.initial_loss,
            rep.final_loss
        );
        assert!(
            rep.combined_acc >= 0.95 && rep.ctx_only_acc >= 0.85,
            "expected combined_acc >= 0.95 & ctx_only_acc >= 0.85, got comb={:.3} ctx={:.3}",
            rep.combined_acc,
            rep.ctx_only_acc
        );

        // 3. 验证从未在课程出现过的文言新字「之 / 未」可仅凭纯上下文槽位（Branch A）零样本泛化！
        assert!(
            hippo.function_gate.lexical_counts("之").is_none(),
            "之 must be held out from curriculum for zero-shot test!"
        );
        assert!(
            hippo.function_gate.lexical_counts("未").is_none(),
            "未 must be held out from curriculum for zero-shot test!"
        );
        let s_zhi: Vec<char> = "湖面之冰层变薄。".chars().collect();
        let fwd_zhi = hippo.encoder.forward_chars_readonly(&s_zhi, None);
        let (role_zhi, sc_zhi) = hippo
            .function_gate
            .classify_slot_context_only(&fwd_zhi.hidden, &s_zhi, (2, 3));
        let s_wei: Vec<char> = "气温升高，冰层未变薄。".chars().collect();
        let fwd_wei = hippo.encoder.forward_chars_readonly(&s_wei, None);
        let (role_wei, sc_wei) = hippo
            .function_gate
            .classify_slot_context_only(&fwd_wei.hidden, &s_wei, (7, 8));
        println!(
            "[T9 ZERO-SHOT SLOT] 湖面[之]冰层 -> {:?} ({:?}) | 冰层[未]变薄 -> {:?} ({:?})",
            role_zhi, sc_zhi, role_wei, sc_wei
        );
        assert_eq!(
            role_zhi,
            WordRoleClass::Glue,
            "unseen classical particle 之 in [N _ N] slot should generalize to Glue via Branch A!"
        );
        assert_eq!(
            role_wei,
            WordRoleClass::Switch,
            "unseen classical negator 未 in [Subj _ Verb] slot should generalize to Switch via Branch A!"
        );
        assert!(hippo.function_gate.lex_vocab_len() >= 60);
        let roles_demo = hippo.classify_sentence_roles("如果气温升高，湖面的冰层变薄了。");
        assert!(
            roles_demo.iter().any(|(w, r, _)| w == "的" && *r == WordRoleClass::Glue)
                && roles_demo.iter().any(|(w, r, _)| w == "了" && *r == WordRoleClass::Glue),
            "classify_sentence_roles should tag 的/了 as Glue: {:?}",
            roles_demo
        );
    }
}
