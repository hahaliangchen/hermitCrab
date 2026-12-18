//! 寄居蟹（HermitCrab）统一正式模型（3D 星座关系层 + 64 维独立海马体地基 + B1 临时大矩阵 + SE(3) 拼装 + 闭环反哺）。
//!
//! 严格对齐 `docs/HERMITCRAB_MODEL_DESIGN.md` 五大核心零件与六条底线：
//! 1. **64 维海马体地基 (`HippocampusV2`)**：独立先训（精准无监督分词 + 截断前缀一致 + 0 遗忘死记库 + 换位敏感 + 造句蒙答案），
//!    与关系网络向量空间彻底分离，**绝不接受推理层反哺**；
//! 2. **局部 3D 星座关系房群 (`GalaxyRoom3D`) + V 型冲突刹车 + 双条件 `R_0` 按需提拔**：
//!    每词动态以 `[(room_id, p_w)]` 长维度（3D→6D→...），关系词始终保持 3D 并支持多父上指链表；
//!    无冲突同房复合，遇冲突或破坏旧句立即 0-bit 回滚劈新房；
//! 3. **纯包含关系 DAG（`ObjectiveOnly / Mixed / Abstract`）+ 显式 3D 下潜轨迹 (`DescentTrace`)**：
//!    支持整段整枝跨句因果 `[C_0..., @R_1, ...]`（零 `O(k²)` 剁对）与 $O(R)$ 整组汇聚抽象（零 `C(m,2)` 爆炸）；
//! 4. **B1 对齐排座临时大矩阵 (`B1DynamicMatrix`)**：按唤醒的顶层 3D 关系词临时对齐排座、缺列补 0、双层无残差交织、算完立刻清场；
//! 5. **`SE(3)` 刚体拼装（点/边/面）+ 枢纽极轴零样本泛型 + 方程守卫 `Φ` + 闭环定向反哺**：
//!    海马体造句蒙答案 → 关系层 3D 星座回检验真 → 不匹配删词重造 → 仅闭环成立才沿下潜轨迹反哺加固，开环零写入！

pub mod assembly;
pub mod galaxy_room;

use crate::hermitcrab_model::assembly::{
    assess_se3_assembly, discover_joint_space_relations, discover_multihop_joint_space_relations,
    AssembledJointRelation, AssemblyGrade, DescentHop, DescentTrace, EquationGuardPhi, HopKind,
    Se3AssemblyReport,
};
use crate::hermitcrab_model::galaxy_room::{
    discover_generic_templates, dot3, normalize3, parse_rel_token, rel_token, sub3,
    B1LatentRoleBridge, CrossDomainPrincipleGalaxy3D, CrossDomainStoryRecord, GalaxyRoom3D,
    GalaxyRoomConfig, GenericTemplate3D, LocalQkOperator3D, RoomKind,
};
use crate::hippocampus_v2::encoder::AttentionMode;
use crate::hippocampus_v2::episodic::{RealizeRequest, RealizeResult};
use crate::hippocampus_v2::function_gate::{
    FunctionGateTrainReport, FunctionWordLesson, WordRoleClass,
};
use crate::hippocampus_v2::{HippocampusV2, HippocampusV2Config, TrainReport};
use crate::relation_v2::network::{B1DynamicMatrix, B1InferenceResult, ObjectiveWord, RelationWord};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Debug, Clone)]
pub struct HermitCrabModelConfig {
    pub hippo_cfg: HippocampusV2Config,
    pub room_cfg: GalaxyRoomConfig,
    pub seed: u64,
    pub use_r0_sponge: bool,
    /// 双条件 `R_0` 阈值（沿用 1.40 零新超参原则）
    pub r0_threshold: f64,
}

impl Default for HermitCrabModelConfig {
    fn default() -> Self {
        let mut hippo_cfg = HippocampusV2Config::default();
        hippo_cfg.encoder_cfg.attn_mode = AttentionMode::SparseReLuSq;
        hippo_cfg.encoder_cfg.seed = 31;
        Self {
            hippo_cfg,
            room_cfg: GalaxyRoomConfig::default(),
            seed: 31,
            use_r0_sponge: true,
            r0_threshold: 1.40,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HippocampusFoundationReport {
    pub foundation: TrainReport,
    pub standalone_seg_acc: f64,
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct StreamLearnReport {
    pub ingested_sentences: usize,
    pub new_rooms: usize,
    pub merged_sentences: usize,
    pub v_conflict_splits: usize,
    pub r0_promotions: usize,
    pub total_rooms: usize,
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct Se3AssemblyStats {
    pub candidate_pairs: usize,
    pub point_only_pairs: usize,
    pub edge_count: usize,
    pub face_count: usize,
    pub drifted_count: usize,
}

#[derive(Debug, Clone)]
pub struct B1RoleOutcomeScorer {
    pub outcome_room_id: usize,
    /// 真·B1 二维跨列交叉格权重矩阵（`K × K`，第 `(i, j)` 格对应 `ReLU(dot3(φ_i(L), φ_j(R)))`）：
    /// 零偏置（全 0 输入恒输出 0.0 虚空断路！）、零 Softmax、天然支持同列对称 `不变`（XNOR）与异列有向 `提高/降低`！
    pub cross_weights: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct B1RoleAbstraction {
    /// 自动发现的因果操作子锚点（如 `["改", "任"]` 或 `["改任"]`，变长零硬编码）
    pub op_tokens: Vec<String>,
    /// 经「去成分找不同」筛出的判别性 B1 属性列（每列占 3 维 `SE(3)` 不变角色向量，缺列补 0）
    pub attr_cols: Vec<String>,
    /// 各汇聚后果 `@R_cons` 的零 Softmax 稀疏 `ReLU²` 跨格打分器
    pub scorers: Vec<B1RoleOutcomeScorer>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubstituteVerifyKind {
    SingleRoom3D,
    Se3AssembledSpace,
    B1RoleAbstraction,
    LocalQk3x3,
    CrossDomainAnalogy,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SubstituteVerifyResult {
    pub drafted_sentence: Option<String>,
    pub guessed_words: Vec<String>,
    pub rejected_guesses: Vec<String>,
    pub rounds: usize,
    pub verified_by: Option<SubstituteVerifyKind>,
    pub verified_score: f64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ClosedLoopAnswer {
    pub query: String,
    pub query_tokens: Vec<String>,
    pub b1_top_relations: Vec<(usize, f64)>,
    pub derived_words: Vec<String>,
    pub drafted_sentence: Option<String>,
    pub draft_rounds: usize,
    pub rejected_guesses: Vec<String>,
    pub verified_score: f64,
    pub used_generic_template: bool,
    pub used_cross_domain_analogy: bool,
    pub analogy_constellation_id: Option<usize>,
    pub analogy_shared_outcome_atoms: Vec<String>,
    pub trace: DescentTrace,
    pub phi: EquationGuardPhi,
    pub feedback_applied_rooms: Vec<usize>,
}

/// 寄居蟹统一正式模型（五大核心零件端到端串联）。
pub struct HermitCrabModel {
    pub cfg: HermitCrabModelConfig,
    /// 零件 1：独立先训的 64 维海马体地基（只读调用，绝不接受推理层反哺）
    pub hippocampus: HippocampusV2,
    /// 零件 2 & 3：局部 3D 星座关系房群（按包含关系自然形成无环 DAG）
    pub rooms: Vec<GalaxyRoom3D>,
    /// 客观词表（动态 +3D 切片 + 上指关系词链表）
    pub objective_words: FxHashMap<String, ObjectiveWord>,
    /// 恒定 3 维关系词表（支持多父上指链表）
    pub relation_words: Vec<RelationWord>,
    /// 零件 4：B1 对齐排座临时大矩阵（算完即清场）
    pub b1: B1DynamicMatrix,
    /// 零件 5：从冻结源星系自动抽象的枢纽极轴零样本泛型模板
    pub generic_templates: Vec<GenericTemplate3D>,
    /// 零件 4×5：基于 `SE(3)` 不变 3D 角色向量在 B1 对齐排座空间提炼的跨句/变长角色泛化抽象规则
    pub b1_role_abstractions: Vec<B1RoleAbstraction>,
    /// 零件 2×5：房内按需多头 2 层 3×3 动态 Q/K 坐标操作算子（待发态坐标在推理期被 Q/K 动态挪近或拉开距离！）
    pub local_qk_operators: Vec<LocalQkOperator3D>,
    /// 主动找关系（通道 2）：B1 跨列交叉自动发现的潜伏角色同构桥（如经共享后果与同句位自动发现 `提拔 -> 任命`）
    pub b1_latent_bridges: Vec<B1LatentRoleBridge>,
    /// 零件 2×5（上层跨领域原理星系）：严格无监督结晶的多子句跨领域原理星团 + 正四面体多头 3×3 动态 Q/K
    pub cross_domain_galaxy: Option<CrossDomainPrincipleGalaxy3D>,
    /// 多子句因果故事记录（由 `learn_paragraphs` 自动采集，零人工标签）
    multi_clause_stories: Vec<CrossDomainStoryRecord>,
    /// 零件 3：经局部锚点索引自动发现并验证通过的 `SE(3)` 边/面刚体拼装列表（点接绝不拼装！）
    pub se3_assemblies: Vec<Se3AssemblyReport>,
    /// 主动找关系（通道 1）：在 `SE(3)` 边/面拼装联合 3D 空间里重新拉扯后主动发现的全新跨房关系
    pub assembled_joint_relations: Vec<AssembledJointRelation>,
    /// 房 ID -> 参与的 `se3_assemblies` 下标邻接表
    assembled_adj: FxHashMap<usize, Vec<usize>>,
    /// 词 -> 所在房 ID 倒排索引（零 `O(R²)` 盲扫）
    word_to_rooms: FxHashMap<String, Vec<usize>>,
    /// 无超参双条件 + 流式窗口持续命中 `R_0` 虚词收容池及在线统计（严防单领域高频实词如「王/国」被误判成虚词！）
    pub r0_sponge_vocab: FxHashSet<String>,
    total_docs_seen: usize,
    word_df: FxHashMap<String, usize>,
    word_nb: FxHashMap<String, FxHashMap<String, usize>>,
    word_base_b: FxHashMap<String, f64>,
    /// 持续追踪每个词的组合泛化度 `d_w = ln(eff_neighbors / mean_eff)`（「跟谁都可以组合」监控器！）
    word_promiscuity_d: FxHashMap<String, f64>,
    /// 流式固定窗口持续命中统计（零领域标签：每 150 句划一窗，真虚词几乎次次高命中，领域高频实词呈突发聚集！）
    r0_window_size: usize,
    r0_cur_window_docs: usize,
    r0_cur_window_df: FxHashMap<String, usize>,
    r0_completed_windows: usize,
    r0_word_consistent_windows: FxHashMap<String, usize>,
    /// Stage 0.5 虚词三态门控在只读语境下累计的符号角色投票 `[Content, Glue, Switch]`（绝不修改海马体权重）
    observed_role_votes: FxHashMap<String, [usize; 3]>,
}

impl HermitCrabModel {
    pub fn new(mut cfg: HermitCrabModelConfig) -> Self {
        cfg.hippo_cfg.encoder_cfg.seed = cfg.seed;
        let hippocampus = HippocampusV2::new(cfg.hippo_cfg.clone());
        let b1 = B1DynamicMatrix::new(cfg.seed.wrapping_add(7919));
        Self {
            cfg,
            hippocampus,
            rooms: Vec::new(),
            objective_words: FxHashMap::default(),
            relation_words: Vec::new(),
            b1,
            generic_templates: Vec::new(),
            b1_role_abstractions: Vec::new(),
            local_qk_operators: Vec::new(),
            b1_latent_bridges: Vec::new(),
            cross_domain_galaxy: None,
            multi_clause_stories: Vec::new(),
            se3_assemblies: Vec::new(),
            assembled_joint_relations: Vec::new(),
            assembled_adj: FxHashMap::default(),
            word_to_rooms: FxHashMap::default(),
            r0_sponge_vocab: FxHashSet::default(),
            total_docs_seen: 0,
            word_df: FxHashMap::default(),
            word_nb: FxHashMap::default(),
            word_base_b: FxHashMap::default(),
            word_promiscuity_d: FxHashMap::default(),
            r0_window_size: 150,
            r0_cur_window_docs: 0,
            r0_cur_window_df: FxHashMap::default(),
            r0_completed_windows: 0,
            r0_word_consistent_windows: FxHashMap::default(),
            observed_role_votes: FxHashMap::default(),
        }
    }

    /// Stage 0.5：独立虚词三态专项训练（自然语言对照课 `OMIT / FLIP / SUBST` → 零硬编码词表、零 Softmax `ReLU²` 三态门控头）。
    /// 训练后冻结 `FunctionWordGate`（纳入 `hippocampus_checksum()`）：
    /// - `Glue` 润滑虚词干净入 `R_0`；
    /// - `Switch` 极性/语态/体态/逻辑开关词永久豁免 `R_0`；
    /// - `Content` 实词受保护永不因语料偏置误入 `R_0`。
    pub fn train_function_word_curriculum(
        &mut self,
        lessons: &[FunctionWordLesson],
        epochs: usize,
    ) -> FunctionGateTrainReport {
        self.hippocampus
            .train_function_word_curriculum(lessons, epochs)
    }

    /// 在线增量单课补训虚词三态门控（遇新虚词/新开关词时零重训全库、零触碰冻结关系房）。
    pub fn learn_function_word_lesson(
        &mut self,
        lesson: &FunctionWordLesson,
        steps: usize,
    ) -> usize {
        self.hippocampus.learn_function_word_lesson(lesson, steps)
    }

    /// 查询词 `w` 在 Stage 0.5 虚词三态门控下的当前符号角色裁决（未训 Stage 0.5 时返回 `None`）。
    pub fn word_role_verdict(&self, w: &str) -> Option<WordRoleClass> {
        if !self.hippocampus.function_gate.is_trained() {
            return None;
        }
        if let Some(lex) = self.hippocampus.function_gate.lexical_verdict(w) {
            return Some(lex);
        }
        let votes = self.observed_role_votes.get(w)?;
        let tot = votes[0] + votes[1] + votes[2];
        if tot < 3 {
            return None;
        }
        if votes[WordRoleClass::Switch.idx()] * 2 > tot {
            Some(WordRoleClass::Switch)
        } else if votes[WordRoleClass::Glue.idx()] * 2 > tot {
            Some(WordRoleClass::Glue)
        } else if votes[WordRoleClass::Content.idx()] * 2 > tot {
            Some(WordRoleClass::Content)
        } else {
            None
        }
    }

    /// 零件 1：独立先训海马体地基（先做专项精准分词与截断前缀一致预训，再联合精修换位敏感与死记库，确保切词与造句顺口度双优）。
    pub fn train_hippocampus_foundation(
        &mut self,
        foundation_sents: &[String],
        seg_corpus: &[String],
        foundation_epochs: usize,
        seg_epochs: usize,
    ) -> HippocampusFoundationReport {
        let standalone_seg_acc = if seg_epochs > 0 && !seg_corpus.is_empty() {
            self.hippocampus
                .train_segmentation_standalone(seg_corpus, seg_epochs)
        } else {
            1.0
        };
        let foundation = self
            .hippocampus
            .train_foundation(foundation_sents, foundation_epochs);
        HippocampusFoundationReport {
            foundation,
            standalone_seg_acc,
        }
    }

    /// 海马体只读校验和（含 Stage 0.5 虚词三态门控权重，证明推理与闭环反哺全程 0-bit 不动海马体）。
    pub fn hippocampus_checksum(&self) -> u64 {
        let epi = self
            .hippocampus
            .episodic
            .prefix_checksum(self.hippocampus.episodic.len());
        epi ^ ((self.hippocampus.encoder.char_vocab_size() as u64).wrapping_mul(0x9E37_79B9))
            ^ (self.hippocampus.episodic.len() as u64)
            ^ self.hippocampus.function_gate.checksum().rotate_left(7)
    }

    /// 全网所有关系房精确逐比特总校验和（用于验证开环零写入与跨阶段 0 遗忘）。
    pub fn rooms_checksum(&self) -> Vec<u64> {
        self.rooms.iter().map(|r| r.exact_checksum()).collect()
    }

    /// 冻结当前全部已有关系房（后续流式阶段严格 0-bit 保护已学星系）。
    pub fn freeze_all_rooms(&mut self) {
        for rm in &mut self.rooms {
            rm.frozen = true;
        }
    }

    pub fn tokenize_content(&self, text: &str) -> Vec<String> {
        self.hippocampus
            .read_sentence(text)
            .tokens
            .into_iter()
            .filter(|t| !Self::is_ignored_punct(t))
            .collect()
    }

    #[inline]
    fn is_ignored_punct(t: &str) -> bool {
        t.is_empty()
            || matches!(
                t,
                "。" | "，" | "、" | "；" | "：" | "！" | "？" | "“" | "”"
                    | "," | "." | ";" | ":" | "!" | "?" | "\"" | "'"
            )
    }

    /// 流式喂入专用的切词并累计只读上下文三态角色投票（对海马体严格 `0-bit` 只读，零额外编码前向）。
    fn tokenize_content_and_record_roles(&mut self, text: &str) -> Vec<String> {
        let out = self.hippocampus.read_sentence(text);
        let record_roles = self.hippocampus.function_gate.is_trained();
        let mut toks = Vec::with_capacity(out.tokens.len());
        for (i, t) in out.tokens.into_iter().enumerate() {
            if Self::is_ignored_punct(&t) {
                continue;
            }
            if record_roles {
                if let Some(&role) = out.token_roles.get(i) {
                    let ent = self.observed_role_votes.entry(t.clone()).or_insert([0; 3]);
                    ent[role.idx()] += 1;
                }
            }
            toks.push(t);
        }
        toks
    }

    /// 更新尺度不变三条件 `R_0` 统计（零停用词表、零领域标签）：
    /// 1. 相对频度 `b_w >= thresh` 且总文档覆盖 `df/N >= 0.08`；
    /// 2. 邻居组合广度 `d_w >= thresh`（「跟谁都可以组合」）；
    /// 3. 流式窗口持续命中率 `consistent_windows / completed_windows >= 0.70`（「不能因为单领域高频就断定是虚词，真虚词几乎次次都高命中」！）。
    fn observe_r0_batch(&mut self, tok_sents: &[Vec<String>]) {
        for s in tok_sents {
            if s.len() < 2 {
                continue;
            }
            self.total_docs_seen += 1;
            self.r0_cur_window_docs += 1;
            let uniq: FxHashSet<&String> = s.iter().collect();
            for &w in &uniq {
                if parse_rel_token(w).is_some() {
                    continue;
                }
                *self.word_df.entry(w.clone()).or_insert(0) += 1;
                *self.r0_cur_window_df.entry(w.clone()).or_insert(0) += 1;
            }
            if self.r0_cur_window_docs >= self.r0_window_size {
                let wdocs = self.r0_cur_window_docs;
                for (w, cnt) in self.r0_cur_window_df.drain() {
                    // 单窗内命中率 >= 4%（「几乎次次都高命中」，把仅偶发出现的「国/王」挡在门外！）
                    if cnt >= 3 && cnt * 100 >= wdocs * 4 {
                        *self.r0_word_consistent_windows.entry(w).or_insert(0) += 1;
                    }
                }
                self.r0_completed_windows += 1;
                self.r0_cur_window_docs = 0;
            }
            for i in 0..s.len() {
                if parse_rel_token(&s[i]).is_some() {
                    continue;
                }
                let ent = self.word_nb.entry(s[i].clone()).or_default();
                if i > 0 && parse_rel_token(&s[i - 1]).is_none() {
                    *ent.entry(s[i - 1].clone()).or_insert(0) += 1;
                }
                if i + 1 < s.len() && parse_rel_token(&s[i + 1]).is_none() {
                    *ent.entry(s[i + 1].clone()).or_insert(0) += 1;
                }
            }
        }
        let n_words = self.word_df.len().max(1) as f64;
        let mean_df = self.word_df.values().sum::<usize>() as f64 / n_words;
        let mut eff_map: FxHashMap<String, f64> = FxHashMap::default();
        let mut sum_eff = 0.0f64;
        for (w, nbs) in &self.word_nb {
            let tot: usize = nbs.values().sum();
            let eff = if tot > 0 {
                let mut h = 0.0f64;
                for &c in nbs.values() {
                    let p = c as f64 / tot as f64;
                    if p > 0.0 {
                        h -= p * p.ln();
                    }
                }
                h.exp()
            } else {
                1.0
            };
            sum_eff += eff;
            eff_map.insert(w.clone(), eff);
        }
        let mean_eff = sum_eff / n_words;
        let thresh = self.cfg.r0_threshold;
        let total_docs = self.total_docs_seen.max(1) as f64;
        self.r0_sponge_vocab.clear();
        let gate_trained = self.hippocampus.function_gate.is_trained();
        for (w, &c) in &self.word_df {
            let bw = if c > 0 && mean_df > 1e-9 {
                (c as f64 / mean_df).ln().max(0.0)
            } else {
                0.0
            };
            let eff = eff_map.get(w).copied().unwrap_or(1.0);
            let dw = if mean_eff > 1e-9 {
                (eff / mean_eff).ln().max(0.0)
            } else {
                0.0
            };
            let doc_ratio = c as f64 / total_docs;
            self.word_base_b.insert(w.clone(), bw);
            self.word_promiscuity_d.insert(w.clone(), dw);
            if !self.cfg.use_r0_sponge {
                continue;
            }
            // 流式窗口持续命中校验：当已有 >= 8 个完整训练窗（>= 1,200 句多领域规模）时，真虚词必须在 >= 70% 的窗口持续高命中！
            let window_persistent = if self.r0_completed_windows >= 8 {
                let cw = self.r0_word_consistent_windows.get(w).copied().unwrap_or(0);
                cw * 10 >= self.r0_completed_windows * 7
            } else {
                true
            };
            // 若已跑 Stage 0.5 虚词三态专项训练，按「Switch/Content 强保护 + Glue 干净入 R_0」分治裁决！
            if gate_trained {
                match self.word_role_verdict(w) {
                    Some(WordRoleClass::Switch) | Some(WordRoleClass::Content) => {
                        continue;
                    }
                    Some(WordRoleClass::Glue) => {
                        let lex_glue = self.hippocampus.function_gate.lexical_verdict(w)
                            == Some(WordRoleClass::Glue);
                        // 课程直接证实的润滑虚词立即干净入 R_0；未在课程出现但由纯上下文 ReLU² 泛化出的新虚词，
                        // 仍须满足完整频度、泛组合广度与流式窗口持续命中，绝不把句中低频实词误吸入 R_0！
                        if lex_glue
                            || (bw >= thresh
                                && dw >= thresh
                                && doc_ratio >= 0.08
                                && window_persistent)
                        {
                            self.r0_sponge_vocab.insert(w.clone());
                        }
                        continue;
                    }
                    None => {}
                }
            }
            if bw >= thresh
                && dw >= thresh
                && doc_ratio >= 0.08
                && window_persistent
            {
                self.r0_sponge_vocab.insert(w.clone());
            }
        }
        self.apply_r0_inference_necessity_gate();
    }

    /// 用寄居蟹自己的 3D 星座推理逻辑做留一去成分因果必要性检验（零硬编码百分比阈值！）：
    /// 对词 `w` 在其出现房间（最多均匀抽样 `max_rooms` 间）里直接执行两项自身推理检验：
    /// 1. **房内 3D 偶极推理留一消融**：对比 `rm.query_words(prefix)`（含 `w`）与 `rm.query_words(prefix \ {w})`（拿掉 `w`），
    ///    若 `w` 本身就是被预测尾词，或拿掉 `w` 后 Top-1 推理结果发生翻转/失效 → `essential += 1`；若拿掉 `w` 后推理结果丝毫不变 → `redundant += 1`；
    /// 2. **因果矛盾留一检验（覆盖已进 `R_0` 的词）**：在 `raw_sents` 上拿掉 `w`，若导致两条不同结局句撞成同一前缀（如「小明不开心→哭」拿掉「不」撞上「小明开心→笑」）→ `collisions += 1, essential += 1`；
    ///    若 `w` 已不在 `rm.sents` 中且该房仍零矛盾通过 `full_recall_ok()` → `redundant += 1`。
    /// 返回 `(essential_cnt, redundant_cnt, collision_cnt)`。
    pub fn eval_word_inference_redundancy(
        &self,
        w: &str,
        max_rooms: usize,
    ) -> (usize, usize, usize) {
        let cap = max_rooms.max(8);
        let mut rids: Vec<usize> = Vec::new();
        for rm in &self.rooms {
            if rm.kind != RoomKind::ObjectiveOnly {
                continue;
            }
            let has_w = rm.contains_word(w)
                || rm
                    .raw_sents
                    .iter()
                    .any(|rs| rs.iter().any(|tok| tok == w));
            if has_w {
                rids.push(rm.id);
            }
        }
        if rids.is_empty() {
            return (0, 0, 0);
        }
        let sampled: Vec<usize> = if rids.len() <= cap {
            rids
        } else {
            let n = rids.len();
            (0..cap).map(|i| rids[(i * n) / cap]).collect()
        };

        let mut essential = 0usize;
        let mut redundant = 0usize;
        let mut collisions = 0usize;

        for rid in sampled {
            let rm = &self.rooms[rid];
            // A. 先检查 raw_sents 留一是否引发前缀-尾词因果矛盾（如拿掉「不」导致正反句撞车！）
            let mut ablated_map: FxHashMap<Vec<&str>, FxHashSet<&str>> = FxHashMap::default();
            let mut raw_had_w_any = false;
            let mut raw_had_w_mid = false;
            for rs in &rm.raw_sents {
                let content: Vec<&str> = rs
                    .iter()
                    .map(|s| s.as_str())
                    .filter(|s| parse_rel_token(s).is_none())
                    .collect();
                if content.len() < 2 {
                    continue;
                }
                let tail = *content.last().unwrap();
                let pref = &content[..content.len() - 1];
                if tail == w || pref.contains(&w) {
                    raw_had_w_any = true;
                }
                if pref.contains(&w) {
                    raw_had_w_mid = true;
                }
                let ablated: Vec<&str> = pref.iter().copied().filter(|&t| t != w).collect();
                ablated_map.entry(ablated).or_default().insert(tail);
            }
            let mut room_collided = false;
            if raw_had_w_mid {
                for (abl_pref, tails) in &ablated_map {
                    if tails.len() >= 2 {
                        // 确认原始未去 w 前并不冲突，说明正是拿掉 w 才引发了因果矛盾！
                        let orig_ok = rm.raw_sents.iter().any(|rs| {
                            let content: Vec<&str> = rs
                                .iter()
                                .map(|s| s.as_str())
                                .filter(|s| parse_rel_token(s).is_none())
                                .collect();
                            if content.len() < 2 {
                                return false;
                            }
                            let pref = &content[..content.len() - 1];
                            let abl: Vec<&str> =
                                pref.iter().copied().filter(|&t| t != w).collect();
                            &abl == abl_pref && pref.contains(&w)
                        });
                        if orig_ok {
                            collisions += 1;
                            essential += 1;
                            room_collided = true;
                            break;
                        }
                    }
                }
            }

            // B. 再直接跑本房 3D 星座落点推理留一消融（`query_local_ids(pref)` vs `query_local_ids(pref \ {w})`）：
            //    直接看拿掉 `w` 后本房 3D 预测落点 Top-1 是否仍精准命中同一目标词 `target`（绝不因跳过中间链步误判）！
            if rm.contains_word(w) {
                for s in &rm.sents {
                    if s.len() < 2 || !s.iter().any(|t| t == w) {
                        continue;
                    }
                    let target = s.last().unwrap();
                    if target == w {
                        essential += 1;
                        continue;
                    }
                    let Some(&tid) = rm.id_of.get(target) else {
                        continue;
                    };
                    let pref_ids: Vec<usize> = s[..s.len() - 1]
                        .iter()
                        .filter_map(|t| rm.id_of.get(t).copied())
                        .collect();
                    if pref_ids.len() + 1 != s.len() {
                        continue;
                    }
                    let hits_with = rm.query_local_ids(&pref_ids);
                    if hits_with.first().map(|h| h.0) != Some(tid) {
                        continue;
                    }
                    let Some(&wid) = rm.id_of.get(w) else {
                        continue;
                    };
                    let pref_without: Vec<usize> = pref_ids
                        .iter()
                        .copied()
                        .filter(|&id| id != wid)
                        .collect();
                    if pref_without.is_empty() {
                        essential += 1;
                        continue;
                    }
                    let hits_without = rm.query_local_ids(&pref_without);
                    if hits_without.first().map(|h| h.0) == Some(tid) {
                        redundant += 1;
                    } else {
                        essential += 1;
                    }
                }
            } else if raw_had_w_any && !room_collided {
                // `w` 已被剥离于本房 `sents` 之外（含句尾语气助词如「了」），且拿掉后零矛盾、本房 3D 推理仍全句召回完好 → 实证冗余！
                if rm.full_recall_ok() {
                    redundant += 1;
                } else {
                    essential += 1;
                }
            }
        }

        (essential, redundant, collisions)
    }

    /// 用自身推理留一逻辑裁决 `R_0` 虚词门控（彻底取消硬编码百分比如 `14%`！）：
    /// 仅对已过频度与窗口持续性的十余个候选词直接跑 `eval_word_inference_redundancy`：
    /// 只要拿掉该词会引发因果矛盾（`collisions > 0`），或在自身 3D 推理中「必要次数 >= 冗余次数」（`essential >= redundant`），
    /// 立刻由推理逻辑保住为实词（请出 `R_0`）；仅对「零矛盾且冗余严格压倒必要」的真惰性虚词留驻 `R_0`！对所有房间严格 `0-bit` 不动。
    fn apply_r0_inference_necessity_gate(&mut self) {
        if !self.cfg.use_r0_sponge
            || self.r0_completed_windows < 8
            || self.rooms.len() < 200
            || self.r0_sponge_vocab.is_empty()
        {
            return;
        }
        let cands: Vec<String> = self.r0_sponge_vocab.iter().cloned().collect();
        let mut to_remove: Vec<String> = Vec::new();
        for w in &cands {
            let (essential, redundant, collisions) = self.eval_word_inference_redundancy(w, 64);
            if essential + redundant == 0 {
                continue;
            }
            if collisions > 0 || essential >= redundant {
                to_remove.push(w.clone());
            }
        }
        for w in to_remove {
            self.r0_sponge_vocab.remove(&w);
        }
    }

    /// 实时组合泛化监控（「时刻查看是否有一些词，跟谁都可以组合，那它大概率是虚词」）：
    /// 即使某词总频次未达 `R_0` 的 8% 硬线（如「什么 / 要 / 比 / 因此」），只要它在多领域大库中具备极高邻居组合广度（`d_w >= 1.25`）
    /// 且分散于大量无关房间（`>= 20` 间房或 `>= 30%` 窗持续命中），即判定为泛组合准虚词，严防其在跨房主动拉扯中搭便车！
    pub fn is_promiscuous_combinator(&self, w: &str) -> bool {
        if self.r0_sponge_vocab.contains(w) {
            return true;
        }
        // Switch 开关词在房内与 3×3 Q/K 永久保活，但不得作为 SE(3) 多房主动拉扯的事实终点词（如「被 -> 某词」）
        if self.word_role_verdict(w) == Some(WordRoleClass::Switch) {
            return true;
        }
        if self.rooms.len() < 100 {
            return false;
        }
        let dw = self.word_promiscuity_d.get(w).copied().unwrap_or(0.0);
        if dw < 1.25 {
            return false;
        }
        let room_cnt = self.word_to_rooms.get(w).map(|v| v.len()).unwrap_or(0);
        let cw = self.r0_word_consistent_windows.get(w).copied().unwrap_or(0);
        let persistent_spread =
            self.r0_completed_windows >= 4 && cw * 10 >= self.r0_completed_windows * 3;
        room_cnt >= 20 || persistent_spread
    }

    fn filter_for_room(&self, raw: &[String], promoted_r0: &FxHashSet<String>) -> Vec<String> {
        if !self.cfg.use_r0_sponge || self.r0_sponge_vocab.is_empty() {
            return raw.to_vec();
        }
        let mut keep: Vec<bool> = raw
            .iter()
            .map(|w| !self.r0_sponge_vocab.contains(w) || promoted_r0.contains(w))
            .collect();
        while keep.iter().filter(|&&k| k).count() < 2 {
            let best = raw
                .iter()
                .enumerate()
                .filter(|(i, _)| !keep[*i])
                .min_by(|(_, a), (_, b)| {
                    let ba = self.word_base_b.get(*a).copied().unwrap_or(0.0);
                    let bb = self.word_base_b.get(*b).copied().unwrap_or(0.0);
                    ba.total_cmp(&bb).then_with(|| a.cmp(b))
                })
                .map(|(i, _)| i);
            let Some(idx) = best else { break };
            let w = &raw[idx];
            for (i, t) in raw.iter().enumerate() {
                if t == w {
                    keep[i] = true;
                }
            }
        }
        raw.iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_, w)| w.clone())
            .collect()
    }

    /// 针对已有（含历史 0-bit 冻结）关系房的查询过滤：
    /// 只要某 `R_0` 虚词在建房时被留在该房内（无论源于按需提拔还是建房时尚未入 `R_0`），查询该房时必须原样保留，绝不事后强行剥离导致冻结旧房失配！
    fn filter_query_for_existing_room(&self, raw: &[String], rm: &GalaxyRoom3D) -> Vec<String> {
        if !self.cfg.use_r0_sponge || raw.len() <= 2 {
            return raw.to_vec();
        }
        raw.iter()
            .filter(|w| rm.contains_word(w) || !self.r0_sponge_vocab.contains(*w))
            .cloned()
            .collect()
    }

    fn sync_room_indices(&mut self, rid: usize) {
        let rm = &self.rooms[rid];
        let rel_vec = rm.relation_star_3d();
        if rid < self.relation_words.len() {
            self.relation_words[rid].vec3 = rel_vec;
        } else {
            self.relation_words
                .push(RelationWord::new(rid, rid, rel_vec));
        }
        let child_ids = rm.child_rooms.clone();
        for cid in child_ids {
            if cid < self.relation_words.len() {
                self.relation_words[cid].add_parent(rid);
            }
        }
        let stars: Vec<(String, [f64; 3])> = rm
            .names
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let rv = rm.se3_invariant_role_vec(w).unwrap_or(rm.pos[i]);
                (w.clone(), rv)
            })
            .collect();
        for (w, coord) in stars {
            let list = self.word_to_rooms.entry(w.clone()).or_default();
            if !list.contains(&rid) {
                list.push(rid);
            }
            if parse_rel_token(&w).is_none() {
                let ow = self
                    .objective_words
                    .entry(w.clone())
                    .or_insert_with(|| ObjectiveWord::new(w));
                ow.attach_relation(rid, coord);
            }
        }
    }

    /// 将一条已切词句子以「V 型冲突 0-bit 回滚 + `R_0` 对称差按需提拔」装入局部 3D 星座房群，返回落位房 ID。
    fn ingest_one_tokenized(
        &mut self,
        raw_s: &[String],
        kind: RoomKind,
        dedicated_new_room: bool,
        report: &mut StreamLearnReport,
    ) -> Option<usize> {
        if raw_s.len() < 2 {
            return None;
        }
        let empty_promo = FxHashSet::default();
        let base_eff = self.filter_for_room(raw_s, &empty_promo);
        if base_eff.len() < 2 {
            return None;
        }
        let base_set: FxHashSet<&str> = base_eff.iter().map(|w| w.as_str()).collect();
        let max_stars = self.cfg.room_cfg.max_room_stars;

        if !dedicated_new_room {
            // 仅通过词倒排索引找同类型、未冻结、有词重叠的局部候选房（零 O(R²) 扫描）
            let mut ov_map: FxHashMap<usize, usize> = FxHashMap::default();
            for &w in &base_set {
                if let Some(rids) = self.word_to_rooms.get(w) {
                    for &rid in rids {
                        let rm = &self.rooms[rid];
                        if !rm.frozen && rm.kind == kind {
                            *ov_map.entry(rid).or_insert(0) += 1;
                        }
                    }
                }
            }
            // 也允许未冻结的极小房（<= 2 句）在容量允许时轻度并入
            for rm in &self.rooms {
                if !rm.frozen && rm.kind == kind && rm.sents.len() <= 2 && !ov_map.contains_key(&rm.id) {
                    if rm.star_count() + base_set.len() <= max_stars {
                        ov_map.insert(rm.id, 0);
                    }
                }
            }
            let mut cands: Vec<(usize, usize)> = ov_map
                .into_iter()
                .filter(|&(rid, ov)| {
                    self.rooms[rid].star_count() + base_set.len().saturating_sub(ov) <= max_stars
                })
                .map(|(rid, ov)| (ov, rid))
                .collect();
            cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            for &(_, rid) in cands.iter().take(3) {
                // 如果已存在完全相同原句，直接复用本房
                if self.rooms[rid].raw_sents.iter().any(|rs| rs.as_slice() == raw_s) {
                    return Some(rid);
                }

                let mut trial_promo = self.rooms[rid].promoted_r0.clone();
                let cand_eff_cur = self.filter_for_room(raw_s, &trial_promo);

                // 先检 R_0 剥离引发的前缀/重句碰撞 -> 对称差按需提拔开关词（拯救「不/没/被/掌柜」，放过遍在「了」）
                let mut colliding_raw: Option<Vec<String>> = None;
                for (idx, old_eff) in self.rooms[rid].sents.iter().enumerate() {
                    let collide = old_eff == &cand_eff_cur
                        || (old_eff.len() == cand_eff_cur.len()
                            && old_eff.len() >= 2
                            && old_eff[..old_eff.len() - 1]
                                == cand_eff_cur[..cand_eff_cur.len() - 1]
                            && old_eff.last() != cand_eff_cur.last());
                    if collide && self.rooms[rid].raw_sents[idx].as_slice() != raw_s {
                        colliding_raw = Some(self.rooms[rid].raw_sents[idx].clone());
                        break;
                    }
                }
                let mut promoted_any = false;
                if let Some(old_raw) = colliding_raw {
                    let set_a: FxHashSet<&str> = raw_s.iter().map(|s| s.as_str()).collect();
                    let set_b: FxHashSet<&str> = old_raw.iter().map(|s| s.as_str()).collect();
                    let mut diff_r0: Vec<&str> = set_a
                        .symmetric_difference(&set_b)
                        .copied()
                        .filter(|&w| self.r0_sponge_vocab.contains(w) && !trial_promo.contains(w))
                        .collect();
                    diff_r0.sort_by(|a, b| {
                        let ba = self.word_base_b.get(*a).copied().unwrap_or(0.0);
                        let bb = self.word_base_b.get(*b).copied().unwrap_or(0.0);
                        ba.total_cmp(&bb).then_with(|| a.cmp(b))
                    });
                    for w in diff_r0.into_iter().take(2) {
                        let in_all = self.rooms[rid]
                            .raw_sents
                            .iter()
                            .all(|rs| rs.iter().any(|t| t == w))
                            && raw_s.iter().any(|t| t == w);
                        if !in_all {
                            trial_promo.insert(w.to_string());
                            promoted_any = true;
                        }
                    }
                }

                let mut trial_room = self.rooms[rid].clone();
                trial_room.promoted_r0 = trial_promo;
                trial_room.raw_sents.push(raw_s.to_vec());
                trial_room.sents = trial_room
                    .raw_sents
                    .iter()
                    .map(|rs| self.filter_for_room(rs, &trial_room.promoted_r0))
                    .collect();

                let uniq_stars: FxHashSet<&String> = trial_room
                    .sents
                    .iter()
                    .flat_map(|s| s.iter())
                    .collect();
                if uniq_stars.len() > max_stars {
                    continue;
                }

                trial_room.rebuild_and_fit(None);
                if trial_room.full_recall_ok() {
                    if promoted_any {
                        report.r0_promotions += 1;
                    }
                    self.rooms[rid] = trial_room;
                    self.sync_room_indices(rid);
                    report.merged_sentences += 1;
                    return Some(rid);
                } else {
                    // V 型冲突刹车：0-bit 保留原房 `self.rooms[rid]` 纹丝不动！
                    report.v_conflict_splits += 1;
                }
            }
        }

        // 无兼容未冻结房或触发 V 冲突 -> 新开局部 3D 星座房
        let rid = self.rooms.len();
        let rseed = self.cfg.seed.wrapping_add((rid as u64 + 1) * 131);
        let mut rm = GalaxyRoom3D::new(rid, kind, self.cfg.room_cfg.clone(), rseed);
        let eff = self.filter_for_room(raw_s, &rm.promoted_r0);
        if eff.len() < 2 {
            return None;
        }
        rm.raw_sents.push(raw_s.to_vec());
        rm.sents.push(eff.clone());

        // 若新房与某既有供体房共享 >= 2 颗非 R_0 实词星，则继承并双侧钉住共享接口坐标，
        // 使新知识直接生长在旧坐标系之上，自然形成零误差 Edge/Face 刚体 SE(3) 拼装（绝不修改已冻结供体房！）。
        let mut pinned_donor: Option<(usize, Vec<String>)> = None;
        if kind == RoomKind::ObjectiveOnly && !dedicated_new_room {
            let mut donor_ov: FxHashMap<usize, Vec<String>> = FxHashMap::default();
            let mut seen_w: FxHashSet<&String> = FxHashSet::default();
            for w in &eff {
                if !seen_w.insert(w)
                    || self.r0_sponge_vocab.contains(w)
                    || parse_rel_token(w).is_some()
                {
                    continue;
                }
                if let Some(rids) = self.word_to_rooms.get(w) {
                    for &drid in rids {
                        if self.rooms[drid].kind == RoomKind::ObjectiveOnly {
                            donor_ov.entry(drid).or_default().push(w.clone());
                        }
                    }
                }
            }
            if let Some((best_drid, shared_ws)) = donor_ov
                .into_iter()
                .filter(|(_, ws)| ws.len() >= 2)
                .max_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| b.0.cmp(&a.0)))
            {
                let anchors: Vec<(String, [f64; 3])> = shared_ws
                    .iter()
                    .filter_map(|w| self.rooms[best_drid].coord_of(w).map(|p| (w.clone(), p)))
                    .collect();
                if anchors.len() >= 2 {
                    rm.set_pinned_anchors(&anchors);
                    rm.rebuild_and_fit(Some(260));
                    if !rm.full_recall_ok() {
                        rm.rebuild_and_fit(Some(460));
                    }
                    if rm.full_recall_ok() {
                        pinned_donor = Some((best_drid, shared_ws));
                    } else {
                        rm.clear_pinned_anchors();
                    }
                }
            }
        }

        if pinned_donor.is_none() {
            rm.rebuild_and_fit(Some(200));
            if !rm.full_recall_ok() {
                rm.rebuild_and_fit(Some(460));
            }
        } else if let Some((drid, shared_ws)) = pinned_donor {
            // 仅对尚未冻结的供体房做双侧钉住（已冻结供体房天然 0-bit 不可变！）
            if !self.rooms[drid].frozen {
                self.rooms[drid].pin_existing_stars(&shared_ws);
            }
        }

        self.rooms.push(rm);
        self.sync_room_indices(rid);
        report.new_rooms += 1;
        Some(rid)
    }

    /// 流式喂入一批自然语言句子（经只读海马体精准切词 → 更新双条件/三态 `R_0` → V 冲突 0-bit 回滚分房）。
    pub fn learn_stream_batch(&mut self, raw_sentences: &[String]) -> StreamLearnReport {
        let mut tok_sents: Vec<Vec<String>> = Vec::with_capacity(raw_sentences.len());
        for s in raw_sentences {
            let v = self.tokenize_content_and_record_roles(s);
            if v.len() >= 2 {
                tok_sents.push(v);
            }
        }
        self.learn_tokenized_batch(&tok_sents)
    }

    /// 直接喂入已切好词的句子批（便于对照探针与零样本泛型测试）。
    pub fn learn_tokenized_batch(&mut self, tok_sents: &[Vec<String>]) -> StreamLearnReport {
        self.observe_r0_batch(tok_sents);
        let mut report = StreamLearnReport::default();
        for s in tok_sents {
            if self
                .ingest_one_tokenized(s, RoomKind::ObjectiveOnly, false, &mut report)
                .is_some()
            {
                report.ingested_sentences += 1;
            }
        }
        self.apply_r0_inference_necessity_gate();
        report.total_rooms = self.rooms.len();
        report
    }

    /// 段落级多句因果喂入（整段整枝包含链 `[C_0核心词..., @R_1, @R_2, ...]`，零 `O(k²)` 剁句对！）：
    /// 1. 每条子句落位至 `ObjectiveOnly` 叶房（若后果子句复用/分配专属单句叶房，杜绝 `@R_cons` 混叠）；
    /// 2. 对含 `k >= 2` 子句的整段构造混合包含因果链 `[C_0..., @R_1, ...]` 装入 `Mixed` 因果房并挂上指包含链。
    pub fn learn_paragraphs(&mut self, raw_paragraphs: &[String]) -> StreamLearnReport {
        // `(clauses_toks, optional_multi_clause_raw: (setup_raw, action_raw, outcome_raw))`
        let mut parsed: Vec<(Vec<Vec<String>>, Option<(String, String, String)>)> = Vec::new();
        let mut all_clauses: Vec<Vec<String>> = Vec::new();
        for para in raw_paragraphs {
            let period_parts: Vec<&str> = para
                .split('。')
                .map(|p| p.trim())
                .filter(|p| p.chars().count() >= 2)
                .collect();
            if period_parts.len() >= 2 {
                // 多句号段落（如 `event_stories.txt`、`transfer_stories.txt`）：首句为前提，后句为后果
                let mut cls = Vec::new();
                for t in period_parts {
                    let toks = self.tokenize_content_and_record_roles(&format!("{}。", t));
                    if toks.len() >= 2 {
                        all_clauses.push(toks.clone());
                        cls.push(toks);
                    }
                }
                if !cls.is_empty() {
                    parsed.push((cls, None));
                }
            } else if period_parts.len() == 1 {
                let single = period_parts[0];
                let comma_parts: Vec<&str> = single
                    .split('，')
                    .map(|p| p.trim())
                    .filter(|p| p.chars().count() >= 3)
                    .collect();
                if comma_parts.len() >= 2 {
                    // 单句多逗号因果叙事（如 `情境，行动，结果。`）：前 m-1 个子句为前提，末子句为结果！
                    let setup_raw = comma_parts[0].to_string();
                    let action_raw = if comma_parts.len() >= 3 {
                        comma_parts[1..comma_parts.len() - 1].concat()
                    } else {
                        comma_parts[0].to_string()
                    };
                    let outcome_raw = format!("{}。", comma_parts[comma_parts.len() - 1]);
                    let mut prem_toks = Vec::new();
                    for cp in &comma_parts[..comma_parts.len() - 1] {
                        let toks = self.tokenize_content_and_record_roles(&format!("{}。", cp));
                        if toks.len() >= 2 {
                            all_clauses.push(toks.clone());
                            prem_toks.extend(toks);
                        }
                    }
                    let out_toks = self.tokenize_content_and_record_roles(&outcome_raw);
                    if out_toks.len() >= 2 {
                        all_clauses.push(out_toks.clone());
                    }
                    if prem_toks.len() >= 2 && out_toks.len() >= 2 {
                        parsed.push((
                            vec![prem_toks, out_toks],
                            Some((setup_raw, action_raw, outcome_raw)),
                        ));
                    } else {
                        let toks = self.tokenize_content_and_record_roles(&format!("{}。", single));
                        if toks.len() >= 2 {
                            all_clauses.push(toks.clone());
                            parsed.push((vec![toks], None));
                        }
                    }
                } else {
                    let toks = self.tokenize_content_and_record_roles(&format!("{}。", single));
                    if toks.len() >= 2 {
                        all_clauses.push(toks.clone());
                        parsed.push((vec![toks], None));
                    }
                }
            }
        }
        self.observe_r0_batch(&all_clauses);

        let mut report = StreamLearnReport::default();
        // 缓存后果单句专属叶房，确保相同后果子句（如「职级提高了」）共用同一个干净 `@R_cons` 关系词！
        let mut dedicated_cons_room: FxHashMap<Vec<String>, usize> = FxHashMap::default();
        for rm in &self.rooms {
            if rm.kind == RoomKind::ObjectiveOnly && rm.raw_sents.len() == 1 {
                dedicated_cons_room
                    .entry(rm.raw_sents[0].clone())
                    .or_insert(rm.id);
            }
        }

        for (cls, multi_clause_raw) in parsed {
            if cls.len() == 1 {
                if self
                    .ingest_one_tokenized(&cls[0], RoomKind::ObjectiveOnly, false, &mut report)
                    .is_some()
                {
                    report.ingested_sentences += 1;
                }
                continue;
            }
            // 前提子句入叶房
            let _ = self.ingest_one_tokenized(&cls[0], RoomKind::ObjectiveOnly, false, &mut report);
            report.ingested_sentences += 1;

            // 后果子句按专属单句叶房落位，避免多条不同后果混在同一个 `@R_cons` 里
            let mut chain: Vec<String> = cls[0].clone();
            let mut last_cons_rid: Option<usize> = None;
            for cons in &cls[1..] {
                let cons_rid = if let Some(&existing) = dedicated_cons_room.get(cons) {
                    existing
                } else {
                    let Some(rid) =
                        self.ingest_one_tokenized(cons, RoomKind::ObjectiveOnly, true, &mut report)
                    else {
                        continue;
                    };
                    dedicated_cons_room.insert(cons.clone(), rid);
                    rid
                };
                last_cons_rid = Some(cons_rid);
                chain.push(rel_token(cons_rid));
                report.ingested_sentences += 1;
            }
            if chain.len() > cls[0].len() {
                let _ = self.ingest_one_tokenized(&chain, RoomKind::Mixed, false, &mut report);
                if let (Some((setup_raw, action_raw, outcome_raw)), Some(outcome_room_id)) =
                    (multi_clause_raw, last_cons_rid)
                {
                    let dup = self
                        .multi_clause_stories
                        .iter()
                        .any(|s| s.setup_raw == setup_raw && s.action_raw == action_raw);
                    if !dup {
                        self.multi_clause_stories.push(CrossDomainStoryRecord {
                            setup_raw,
                            action_raw,
                            outcome_raw,
                            outcome_room_id,
                        });
                    }
                }
            }
        }
        self.apply_r0_inference_necessity_gate();
        report.total_rooms = self.rooms.len();
        report
    }

    /// 整组聚合发现「殊途同归」上层汇聚抽象房（严格 `O(R)`，绝不做 `C(m,2)` 两两相交！）：
    /// 将 `m >= 2` 间机制不相交、共享同一非 `R_0` 结果尾词的底层房一次性凝结为唯一 1 间 `m` 支汇聚混合房。
    pub fn discover_convergent_abstractions(&mut self) -> Vec<usize> {
        let mut by_outcome: FxHashMap<String, Vec<usize>> = FxHashMap::default();
        for rm in &self.rooms {
            if rm.kind != RoomKind::ObjectiveOnly || rm.sents.is_empty() {
                continue;
            }
            let mut tails: FxHashSet<&String> = FxHashSet::default();
            for s in &rm.sents {
                if let Some(t) = s.last() {
                    if !self.r0_sponge_vocab.contains(t) && parse_rel_token(t).is_none() {
                        tails.insert(t);
                    }
                }
            }
            if tails.len() == 1 {
                let tail = (*tails.iter().next().unwrap()).clone();
                by_outcome.entry(tail).or_default().push(rm.id);
            }
        }

        let mut sorted_outcomes: Vec<String> = by_outcome.keys().cloned().collect();
        sorted_outcomes.sort();
        let mut created = Vec::new();

        for outcome in sorted_outcomes {
            let rids = &by_outcome[&outcome];
            if rids.len() < 2 {
                continue;
            }
            // 筛选机制词不相交（除公共尾词外无重叠）的子房整组聚合
            let mut group: Vec<usize> = Vec::new();
            let mut used_mech: FxHashSet<String> = FxHashSet::default();
            for &rid in rids {
                let mech: FxHashSet<String> = self.rooms[rid]
                    .names
                    .iter()
                    .filter(|w| **w != outcome && !self.r0_sponge_vocab.contains(*w))
                    .cloned()
                    .collect();
                if !mech.is_empty() && mech.iter().all(|w| !used_mech.contains(w)) {
                    used_mech.extend(mech);
                    group.push(rid);
                }
            }
            if group.len() < 2 {
                continue;
            }
            // 若已有完全包含同一子房群与同一尾词的汇聚房，跳过防重复
            let already = self.rooms.iter().any(|r| {
                r.kind == RoomKind::Mixed
                    && r.child_rooms == group
                    && r.contains_word(&outcome)
            });
            if already {
                continue;
            }

            let rid = self.rooms.len();
            let rseed = self.cfg.seed.wrapping_add((rid as u64 + 1) * 197);
            let mut abs_rm = GalaxyRoom3D::new(rid, RoomKind::Mixed, self.cfg.room_cfg.clone(), rseed);
            for &cid in &group {
                let seq = vec![rel_token(cid), outcome.clone()];
                abs_rm.raw_sents.push(seq.clone());
                abs_rm.sents.push(seq);
            }
            abs_rm.rebuild_and_fit(Some(220));
            abs_rm.frozen = true;
            self.rooms.push(abs_rm);
            self.sync_room_indices(rid);
            created.push(rid);
        }
        created
    }

    /// 刷新枢纽极轴零样本泛型模板、B1 `SE(3)` 角色向量跨句抽象规则与房内 2 层 3×3 动态 Q/K 算子（零硬编码词表）。
    pub fn refresh_generic_templates(&mut self) {
        self.generic_templates = discover_generic_templates(&self.rooms);
        self.b1_role_abstractions = self.discover_b1_role_abstractions();
        self.local_qk_operators = self.discover_local_qk_operators();
        self.b1_latent_bridges = self.discover_b1_latent_role_bridges();
        self.cross_domain_galaxy = if self.multi_clause_stories.len() >= 6 {
            CrossDomainPrincipleGalaxy3D::fit_unsupervised(
                self.multi_clause_stories.clone(),
                self.cfg.seed.wrapping_add(17_389),
            )
        } else {
            None
        };
    }

    /// 主动找关系（通道 2：B1「已知推未知」潜伏角色同构桥自动发现）：
    /// 零硬编码同义词表、零人工标签、零 Softmax！
    /// 扫描全部 `Mixed` 因果房，对尚未进入局部 Q/K 的非 `R_0` 候选词 `u` 与既有 Q/K 活跃算子 `v`：
    /// 1. 在 B1 共享后果列上检查是否共同驱动同一汇聚后果 `@R_c`（如 `提拔` 与 `任命` 共同驱动 `@R(职级提高了)`）；
    /// 2. 严格执行 V-冲突排斥：若 `u` 驱动的后果与 `v` 在同一后果族互斥（如 `贬` 驱动 `职级降低了` 而非 `职级提高了`），直接零分拦截；
    /// 3. 要求在共享后果房里具有一致的 `SE(3)` 不变 3D 角色向量（`cos >= 0.55`）与一致的相对句位/邻接框架（排除句首人名与句末职称）。
    fn discover_b1_latent_role_bridges(&self) -> Vec<B1LatentRoleBridge> {
        if self.local_qk_operators.is_empty() {
            return Vec::new();
        }
        // 1. 收集局部 Q/K 的全部已知词表（含已被留一剪枝归零的非因果词如「被/人名」，绝不把已剪枝词倒灌回桥！）
        //    与真正留存的活跃因果算子词
        let mut qk_ops: FxHashSet<String> = FxHashSet::default();
        let mut qk_all_vocab: FxHashSet<String> = FxHashSet::default();
        for op in &self.local_qk_operators {
            for h in &op.heads {
                for w in &h.word_names {
                    qk_all_vocab.insert(w.clone());
                }
            }
            for w in op.active_operator_words(&self.r0_sponge_vocab) {
                qk_ops.insert(w);
            }
        }
        if qk_ops.is_empty() {
            return Vec::new();
        }

        // 2. 扫描全部 Mixed 因果房，统计每个非 R_0 词在每个 `@R_outcome` 列上的 `(SE(3) 3D 角色向量, 相对句位, 左右邻接词)`
        //    同时记录同句共现对（组合关系 cooccur，绝不把同句邻词如「孙七+任命」错判成替代同构关系！）
        type Obs = ([f64; 3], f64, Option<String>, Option<String>);
        let mut word_outcome_obs: FxHashMap<String, FxHashMap<usize, Vec<Obs>>> =
            FxHashMap::default();
        let mut same_sent_cooccur: FxHashSet<(String, String)> = FxHashSet::default();
        for rm in &self.rooms {
            if rm.kind != RoomKind::Mixed {
                continue;
            }
            for rs in &rm.raw_sents {
                let mut prem = Vec::new();
                let mut cons = Vec::new();
                for tok in rs {
                    if let Some(cid) = parse_rel_token(tok) {
                        if !cons.contains(&cid) {
                            cons.push(cid);
                        }
                    } else if cons.is_empty() {
                        prem.push(tok.clone());
                    }
                }
                if prem.len() < 3 || cons.is_empty() {
                    continue;
                }
                for a in 0..prem.len() {
                    for b in (a + 1)..prem.len() {
                        same_sent_cooccur.insert((prem[a].clone(), prem[b].clone()));
                        same_sent_cooccur.insert((prem[b].clone(), prem[a].clone()));
                    }
                }
                let plen = prem.len();
                for (pos, w) in prem.iter().enumerate() {
                    if self.r0_sponge_vocab.contains(w) {
                        continue;
                    }
                    let Some(phi) = rm.se3_invariant_role_vec(w) else {
                        continue;
                    };
                    let rel_pos = pos as f64 / (plen.saturating_sub(1).max(1) as f64);
                    let left = if pos > 0 {
                        Some(prem[pos - 1].clone())
                    } else {
                        None
                    };
                    let right = if pos + 1 < plen {
                        Some(prem[pos + 1].clone())
                    } else {
                        None
                    };
                    let ent = word_outcome_obs.entry(w.clone()).or_default();
                    for &cid in &cons {
                        ent.entry(cid)
                            .or_default()
                            .push((phi, rel_pos, left.clone(), right.clone()));
                    }
                }
            }
        }

        // 3. 对每个真正未在局部 Q/K 见过的外部候选词 `u`，在 B1 共享后果列上与所有活跃算子 `v` 做零偏置交叉比对
        let mut bridges: Vec<B1LatentRoleBridge> = Vec::new();
        let mut cand_words: Vec<&String> = word_outcome_obs
            .keys()
            .filter(|w| !qk_all_vocab.contains(*w))
            .collect();
        cand_words.sort();

        for u in cand_words {
            let u_map = &word_outcome_obs[u];
            // 仅考虑在独立背景因果房中至少有 >= 2 次观测的非孤立词（过滤一次性人名拆字噪点），
            // 且排除只出现在句首/句末两端的纯实体/职称！
            let u_obs_all: Vec<&Obs> = u_map.values().flat_map(|v| v.iter()).collect();
            if u_obs_all.len() < 2 {
                continue;
            }
            let u_mid = u_obs_all
                .iter()
                .any(|o| o.1 >= 0.15 && o.1 <= 0.85);
            if !u_mid {
                continue;
            }
            let u_outcomes: FxHashSet<usize> = u_map.keys().copied().collect();
            let mut scored_targets: Vec<(f64, f64, String, Vec<usize>)> = Vec::new();

            let mut v_list: Vec<&String> = qk_ops.iter().collect();
            v_list.sort();
            for v in v_list {
                // 严格聚合替代原则（Paradigmatic vs Syntagmatic）：同句共现过的词对不是替代同构词！
                if same_sent_cooccur.contains(&(u.clone(), v.clone())) {
                    continue;
                }
                let Some(v_map) = word_outcome_obs.get(v) else {
                    continue;
                };
                let mut shared_cids: Vec<usize> = u_outcomes
                    .iter()
                    .copied()
                    .filter(|c| v_map.contains_key(c))
                    .collect();
                if shared_cids.is_empty() {
                    continue;
                }
                shared_cids.sort_unstable();

                // V-冲突排斥：若 u 驱动了某个后果 c_u 不在 v 的后果集合中，且 u 的共享后果占比 < 0.5，拒绝！
                if shared_cids.len() * 2 < u_outcomes.len() {
                    continue;
                }

                // 在每个共享后果列 c 上计算严格 SE(3) 角色向量对齐 + 相对句位与邻接框架同构度（零平均稀释！）
                let mut best_cos = 0.0f64;
                let mut total_res = 0.0f64;
                let mut aligned_cols = Vec::new();
                for &cid in &shared_cids {
                    let uo = &u_map[&cid];
                    let vo = &v_map[&cid];
                    let mut col_best = 0.0f64;
                    let mut col_cos = 0.0f64;
                    for (phi_u, pos_u, lu, ru) in uo {
                        let nu = normalize3(*phi_u);
                        for (phi_v, pos_v, lv, rv) in vo {
                            let nv = normalize3(*phi_v);
                            let cos = dot3(&nu, &nv);
                            let pos_diff = (pos_u - pos_v).abs();
                            if cos < 0.55 || pos_diff > 0.25 {
                                continue;
                            }
                            // 邻接框架吻合加权（例如共享右侧「为」或左侧「被」，纯结构无需硬编码任何词！）
                            let mut frame_hits = 0usize;
                            if lu.is_some() && lu == lv {
                                frame_hits += 1;
                            }
                            if ru.is_some() && ru == rv {
                                frame_hits += 1;
                            }
                            if frame_hits == 0 {
                                continue;
                            }
                            let act = cos * cos * (1.0 + 0.5 * frame_hits as f64) * (1.0 - pos_diff);
                            if act > col_best {
                                col_best = act;
                                col_cos = cos;
                            }
                        }
                    }
                    if col_best > 0.0 {
                        total_res += col_best;
                        if col_cos > best_cos {
                            best_cos = col_cos;
                        }
                        aligned_cols.push(cid);
                    }
                }
                if !aligned_cols.is_empty() && total_res >= 0.55 {
                    scored_targets.push((total_res, best_cos, v.clone(), aligned_cols));
                }
            }

            scored_targets.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.total_cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            if let Some((best_sc, best_cos, best_v, cols)) = scored_targets.first() {
                let clear = scored_targets
                    .get(1)
                    .map(|s2| *best_sc >= s2.0 * 1.10)
                    .unwrap_or(true);
                if clear {
                    bridges.push(B1LatentRoleBridge {
                        source_word: u.clone(),
                        target_word: best_v.clone(),
                        shared_outcome_rooms: cols.clone(),
                        role_cosine: *best_cos,
                        score: *best_sc,
                    });
                }
            }
        }
        bridges
    }

    /// 从多后果 `Mixed` 因果房群自动提炼房内 2 层 3×3 动态 Q/K 坐标操作算子（零硬编码开关词、自动剔除已由 B1 角色规则覆盖的族）。
    fn discover_local_qk_operators(&self) -> Vec<LocalQkOperator3D> {
        let mut b1_covered_cons: FxHashSet<usize> = FxHashSet::default();
        for rule in &self.b1_role_abstractions {
            for sc in &rule.scorers {
                b1_covered_cons.insert(sc.outcome_room_id);
            }
        }

        // 1. 收集所有 Mixed 段落因果链 `(premise_tokens, cons_room_ids)`
        let mut raw_chains: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
        let mut cons_freq: FxHashMap<usize, usize> = FxHashMap::default();
        for rm in &self.rooms {
            if rm.kind != RoomKind::Mixed {
                continue;
            }
            for rs in &rm.raw_sents {
                let mut prem = Vec::new();
                let mut cons = Vec::new();
                for tok in rs {
                    if let Some(cid) = parse_rel_token(tok) {
                        if !b1_covered_cons.contains(&cid) && !cons.contains(&cid) {
                            cons.push(cid);
                        }
                    } else if cons.is_empty() {
                        // 过滤 R_0 泛现虚词（如「为/了/的」），防止动态 Q/K 拿虚词当懒惰拐杖而把真谓词「任命/封」剪成 0！
                        // 同时保留句末终结星（通常是实词头衔如「队长/将军」）。
                        if !self.r0_sponge_vocab.contains(tok) {
                            prem.push(tok.clone());
                        }
                    }
                }
                if prem.len() >= 2 && !cons.is_empty() {
                    for &c in &cons {
                        *cons_freq.entry(c).or_insert(0) += 1;
                    }
                    raw_chains.push((prem, cons));
                }
            }
        }

        // 2. 仅保留跨人物真正泛化的汇聚型后果子房（至少被 >= 8 条不同段落共享，自动过滤掉绑定具体人名的局部细节句，同时完整保住含「正在」的「仪式正在进行」！）
        let convergent_cons: FxHashSet<usize> = cons_freq
            .into_iter()
            .filter(|&(_, cnt)| cnt >= 8)
            .map(|(cid, _)| cid)
            .collect();
        if convergent_cons.len() < 2 {
            return Vec::new();
        }

        let mut filt_chains: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
        for (prem, cons) in raw_chains {
            let kept: Vec<usize> = cons
                .into_iter()
                .filter(|c| convergent_cons.contains(c))
                .collect();
            if !kept.is_empty() {
                filt_chains.push((prem, kept));
            }
        }
        if filt_chains.len() < 6 {
            return Vec::new();
        }

        // 3. 按共享汇聚后果分连通分量（每个分量各自训练一台独立的 3×3 动态 Q/K 算子，绝不跨题材大杂烩！）
        let mut cons_to_chains: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (idx, (_, cons)) in filt_chains.iter().enumerate() {
            for &c in cons {
                cons_to_chains.entry(c).or_default().push(idx);
            }
        }
        let mut visited_chain = vec![false; filt_chains.len()];
        let mut ops = Vec::new();
        for start in 0..filt_chains.len() {
            if visited_chain[start] {
                continue;
            }
            let mut stack = vec![start];
            visited_chain[start] = true;
            let mut comp_chains = Vec::new();
            let mut comp_targets: FxHashSet<usize> = FxHashSet::default();
            while let Some(ci) = stack.pop() {
                comp_chains.push(filt_chains[ci].clone());
                for &t in &filt_chains[ci].1 {
                    comp_targets.insert(t);
                    if let Some(nbs) = cons_to_chains.get(&t) {
                        for &nb in nbs {
                            if !visited_chain[nb] {
                                visited_chain[nb] = true;
                                stack.push(nb);
                            }
                        }
                    }
                }
            }
            let mut target_vec: Vec<usize> = comp_targets.into_iter().collect();
            target_vec.sort_unstable();
            if comp_chains.len() >= 6 && target_vec.len() >= 2 {
                // 局部泛现载体过滤：即使跨多领域语料稀释了全局 R_0，本分量内出现 >= 60% 的非终结虚词（如「为」）
                // 依然自动剥离，逼真正区分因果的谓词（如「任命 / 封」）独立承重，严防「被+为+头衔」懒惰误触！
                let n_comp = comp_chains.len();
                let mut local_df: FxHashMap<String, usize> = FxHashMap::default();
                for (prem, _) in &comp_chains {
                    let uniq: FxHashSet<&String> = prem.iter().collect();
                    for w in uniq {
                        *local_df.entry(w.clone()).or_insert(0) += 1;
                    }
                }
                let cleaned_chains: Vec<(Vec<String>, Vec<usize>)> = comp_chains
                    .into_iter()
                    .map(|(prem, cons)| {
                        let plen = prem.len();
                        let kept_p: Vec<String> = prem
                            .into_iter()
                            .enumerate()
                            .filter(|(idx, w)| {
                                *idx + 1 == plen
                                    || local_df.get(w).copied().unwrap_or(0) * 10 < n_comp * 6
                            })
                            .map(|(_, w)| w)
                            .collect();
                        (kept_p, cons)
                    })
                    .filter(|(p, _)| p.len() >= 2)
                    .collect();
                let op_seed = self.cfg.seed.wrapping_add((ops.len() as u64 + 1) * 997);
                if let Some(op) =
                    LocalQkOperator3D::fit_from_examples(&cleaned_chains, target_vec, op_seed)
                {
                    ops.push(op);
                }
            }
        }
        ops
    }

    /// 采集某短语（1 或多词）在底层冻结 `ObjectiveOnly` 星座房中的 `SE(3)` 不变 3D 角色属性映射（零 `O(R²)` 盲扫、零平均稀释）。
    fn phrase_b1_attr_map(
        &self,
        phrase: &[String],
        exclude_op: &[String],
    ) -> FxHashMap<String, ([f64; 3], f64)> {
        let mut out: FxHashMap<String, ([f64; 3], f64)> = FxHashMap::default();
        if phrase.is_empty() {
            return out;
        }
        // 选短语中最稀疏的非 R_0 实词作为倒排种子
        let mut seed_list: Option<&Vec<usize>> = None;
        for w in phrase {
            if !self.r0_sponge_vocab.contains(w) {
                if let Some(list) = self.word_to_rooms.get(w) {
                    if seed_list.map(|s| list.len() < s.len()).unwrap_or(true) {
                        seed_list = Some(list);
                    }
                }
            }
        }
        let Some(cand_rids) = seed_list else {
            return out;
        };
        for &rid in cand_rids {
            let rm = &self.rooms[rid];
            if rm.kind != RoomKind::ObjectiveOnly {
                continue;
            }
            // 排除含操作子自身（如「改任」）的房，严格只从独立底层源星系读取角色属性！
            if !exclude_op.is_empty() && exclude_op.iter().all(|t| rm.contains_word(t)) {
                continue;
            }
            if let Some((role_3d, tails)) = rm.phrase_downstream_in_room(phrase, &self.r0_sponge_vocab)
            {
                for (attr, dz) in tails {
                    // 严格 SE(3) 不变 3D 角色向量：[相对轴向位移 Δz_1, 顺流驱动 z_2, 径向偏离 z_3]
                    let phi = normalize3([
                        dz.max(0.25),
                        role_3d[1].max(0.0) + 0.25,
                        role_3d[2] + 0.25,
                    ]);
                    let replace = out
                        .get(&attr)
                        .map(|(_, old_dz)| dz > *old_dz)
                        .unwrap_or(true);
                    if replace {
                        out.insert(attr, (phi, dz));
                    }
                }
            }
        }
        out
    }

    /// 将短语 `phrase` 按 B1 对齐排座格式编码成 `K` 个 3 维 `SE(3)` 不变角色切片（缺列严格为 `[0,0,0]`，绝不跨列硬相加！）。
    fn encode_phrase_b1_slices(
        &self,
        phrase: &[String],
        attr_cols: &[String],
        exclude_op: &[String],
    ) -> (Vec<[f64; 3]>, bool) {
        let map = self.phrase_b1_attr_map(phrase, exclude_op);
        let mut slices = vec![[0.0f64; 3]; attr_cols.len()];
        let mut active = false;
        for (ci, col) in attr_cols.iter().enumerate() {
            if let Some(&(phi, _)) = map.get(col) {
                slices[ci] = phi;
                active = true;
            }
        }
        (slices, active)
    }

    /// 构造真·B1 `K × K` 有序跨列交叉格激活表：`cell(i, j) = ReLU(dot3(φ_i(L), φ_j(R)))`（零跨列相加、零平均稀释！）。
    fn b1_cross_cells(l_slices: &[[f64; 3]], r_slices: &[[f64; 3]]) -> Vec<f64> {
        let k = l_slices.len();
        let mut cells = vec![0.0f64; k * k];
        for i in 0..k {
            let a = l_slices[i];
            if a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0 {
                continue;
            }
            for j in 0..k {
                let b = r_slices[j];
                if b[0] == 0.0 && b[1] == 0.0 && b[2] == 0.0 {
                    continue;
                }
                let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                if d > 0.0 {
                    cells[i * k + j] = d;
                }
            }
        }
        cells
    }

    /// 基于 `SE(3)` 不变 3D 角色向量 + B1 对齐排座，从 `Mixed` 跨句因果房自动提炼变长角色迁移规律（零硬编码词表、零 Softmax！）。
    fn discover_b1_role_abstractions(&self) -> Vec<B1RoleAbstraction> {
        // 1. 收集所有以 `@R_cons` 结尾的 Mixed 因果链（用 raw_sents 保留完整复合词短语）
        let mut chains: Vec<(Vec<String>, usize)> = Vec::new();
        for rm in &self.rooms {
            if rm.kind != RoomKind::Mixed {
                continue;
            }
            for rs in &rm.raw_sents {
                if rs.len() < 4 {
                    continue;
                }
                let Some(cons_rid) = rs.last().and_then(|w| parse_rel_token(w)) else {
                    continue;
                };
                let prem = rs[..rs.len() - 1].to_vec();
                if prem.iter().all(|w| parse_rel_token(w).is_none()) {
                    chains.push((prem, cons_rid));
                }
            }
        }
        if chains.len() < 4 {
            return Vec::new();
        }

        // 2. 自动发现把多个因果链拆成 `(L_phrase, OP, R_phrase) -> @R_cons` 的内部操作子跨度（1..=2 词）
        let mut op_groups: FxHashMap<Vec<String>, Vec<(Vec<String>, Vec<String>, usize)>> =
            FxHashMap::default();
        for (prem, cons_rid) in &chains {
            for op_len in 1..=2usize {
                if prem.len() < op_len + 2 {
                    continue;
                }
                for st in 1..(prem.len() - op_len) {
                    let op = prem[st..st + op_len].to_vec();
                    if op.iter().all(|w| self.r0_sponge_vocab.contains(w)) {
                        continue;
                    }
                    let left = prem[..st].to_vec();
                    let right = prem[st + op_len..].to_vec();
                    op_groups
                        .entry(op)
                        .or_default()
                        .push((left, right, *cons_rid));
                }
            }
        }

        // 优先长操作子跨度（如 `["改", "任"]` 自动吸收单字 `["改"]` 与 `["任"]`）
        let mut ops: Vec<Vec<String>> = op_groups.keys().cloned().collect();
        ops.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut accepted_ops: Vec<Vec<String>> = Vec::new();
        let mut out = Vec::new();

        for op in ops {
            if accepted_ops
                .iter()
                .any(|big| big.len() > op.len() && big.windows(op.len()).any(|w| w == op.as_slice()))
            {
                continue;
            }
            let exs = &op_groups[&op];
            if exs.len() < 4 {
                continue;
            }
            let mut l_set: FxHashSet<Vec<String>> = FxHashSet::default();
            let mut r_set: FxHashSet<Vec<String>> = FxHashSet::default();
            let mut oc_counts: FxHashMap<usize, usize> = FxHashMap::default();
            for (l, r, c) in exs {
                l_set.insert(l.clone());
                r_set.insert(r.clone());
                *oc_counts.entry(*c).or_insert(0) += 1;
            }
            // 必须是多对一汇聚规律（>=2 结局，至少 1 个结局出现 >=2 次，绝不对 1 对 1 具体事实乱泛化！）
            if l_set.len() < 2
                || r_set.len() < 2
                || oc_counts.len() < 2
                || !oc_counts.values().any(|&cnt| cnt >= 2)
            {
                continue;
            }

            // 3. 对全部出现过的角色短语采集底层 SE(3) 角色属性列，并用「去成分找不同」筛选判别列
            let mut all_roles: Vec<Vec<String>> = l_set.union(&r_set).cloned().collect();
            all_roles.sort();
            let mut role_maps: FxHashMap<Vec<String>, FxHashMap<String, ([f64; 3], f64)>> =
                FxHashMap::default();
            let mut col_role_cnt: FxHashMap<String, usize> = FxHashMap::default();
            let mut covered_roles = 0usize;
            for role in &all_roles {
                let m = self.phrase_b1_attr_map(role, &op);
                if !m.is_empty() {
                    covered_roles += 1;
                    for k in m.keys() {
                        *col_role_cnt.entry(k.clone()).or_insert(0) += 1;
                    }
                }
                role_maps.insert(role.clone(), m);
            }
            if covered_roles < 3 {
                continue;
            }
            let mut attr_cols: Vec<String> = col_role_cnt
                .into_iter()
                .filter(|&(_, cnt)| cnt >= 2 && cnt < covered_roles)
                .map(|(k, _)| k)
                .collect();
            attr_cols.sort();
            if attr_cols.len() < 2 {
                continue;
            }

            // 4. 构造真·B1 `K × K` 有序跨列交叉格样本（每格 `ReLU(dot3(φ_i(L), φ_j(R)))`，严格 L 在前 R 在后！）
            let k_cols = attr_cols.len();
            let dim = k_cols * k_cols;
            let mut samples: Vec<(Vec<f64>, usize)> = Vec::new();
            for (l, r, c) in exs {
                let lm = &role_maps[l];
                let rm = &role_maps[r];
                let mut ls = vec![[0.0f64; 3]; k_cols];
                let mut rs = vec![[0.0f64; 3]; k_cols];
                let mut l_act = false;
                let mut r_act = false;
                for (ci, col) in attr_cols.iter().enumerate() {
                    if let Some(&(phi, _)) = lm.get(col) {
                        ls[ci] = phi;
                        l_act = true;
                    }
                    if let Some(&(phi, _)) = rm.get(col) {
                        rs[ci] = phi;
                        r_act = true;
                    }
                }
                if l_act && r_act {
                    samples.push((Self::b1_cross_cells(&ls, &rs), *c));
                }
            }
            if samples.len() < 4 {
                continue;
            }

            // 5. 训练各汇聚后果的零偏置、零 Softmax、带 L1 稀疏剪枝的 B1 跨格打分器：
            //    混杂噪点格（同时在正负结局亮起，如 `[上升, 下降]`）自动被推到 <= 0 静默，
            //    纯净判别格（如 `[低位, 高位]` / `[高位, 高位]`）自然亮起高权重！
            let mut outcomes: Vec<usize> = oc_counts.keys().copied().collect();
            outcomes.sort_unstable();
            let mut scorers = Vec::new();
            for oc in outcomes {
                let mut w = vec![0.0f64; dim];
                for step in 0..220 {
                    let lr = 0.06 * (1.0 - 0.5 * (step as f64 / 220.0));
                    let mut gw = vec![0.0f64; dim];
                    for (x, y) in &samples {
                        let s: f64 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                        if *y == oc {
                            if s < 1.5 {
                                let d = -2.0 * (1.5 - s);
                                for i in 0..dim {
                                    gw[i] += d * x[i];
                                }
                            }
                        } else if s > -0.25 {
                            let d = 2.4 * (s + 0.25);
                            for i in 0..dim {
                                gw[i] += d * x[i];
                            }
                        }
                    }
                    // L1 + 轻量 L2 稀疏压制噪点交叉格，让无关跨列自动归零
                    for i in 0..dim {
                        let l1 = if w[i] > 1e-6 {
                            0.08
                        } else if w[i] < -1e-6 {
                            -0.08
                        } else {
                            0.0
                        };
                        gw[i] += l1 + 0.02 * w[i];
                        w[i] -= lr * gw[i].clamp(-4.0, 4.0);
                    }
                }
                scorers.push(B1RoleOutcomeScorer {
                    outcome_room_id: oc,
                    cross_weights: w,
                });
            }

            // 6. 检验训练分离度：必须 >= 90% 精确分开所有训练样本才采纳！
            let mut ok = 0usize;
            for (x, y) in &samples {
                let mut best_oc = None;
                let mut best_sc = 0.0f64;
                for sc in &scorers {
                    let raw: f64 = sc
                        .cross_weights
                        .iter()
                        .zip(x.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let act = raw.max(0.0);
                    let score = act * act;
                    if score > best_sc {
                        best_sc = score;
                        best_oc = Some(sc.outcome_room_id);
                    }
                }
                if best_oc == Some(*y) {
                    ok += 1;
                }
            }
            if ok * 10 >= samples.len() * 9 {
                accepted_ops.push(op.clone());
                out.push(B1RoleAbstraction {
                    op_tokens: op,
                    attr_cols,
                    scorers,
                });
            }
        }
        out
    }

    /// 查询 B1 `SE(3)` 角色向量跨格抽象规则（严格虚空门控 + 零偏置：左右两槽位均必须在判别属性列上有真实激活，跨星系零激活恒返回 `0.0` 拒答！）。
    fn query_b1_role_abstraction(
        &self,
        query_tokens: &[String],
    ) -> Option<(usize, f64, [f64; 3], String)> {
        for rule in &self.b1_role_abstractions {
            let olen = rule.op_tokens.len();
            if query_tokens.len() < olen + 2 {
                continue;
            }
            for st in 1..(query_tokens.len() - olen) {
                if query_tokens[st..st + olen] != rule.op_tokens[..] {
                    continue;
                }
                let left = &query_tokens[..st];
                let right = &query_tokens[st + olen..];
                let (ls, l_ok) =
                    self.encode_phrase_b1_slices(left, &rule.attr_cols, &rule.op_tokens);
                let (rs, r_ok) =
                    self.encode_phrase_b1_slices(right, &rule.attr_cols, &rule.op_tokens);
                if !l_ok || !r_ok {
                    continue;
                }
                let x = Self::b1_cross_cells(&ls, &rs);

                let mut ranked: Vec<(usize, f64)> = Vec::new();
                for sc in &rule.scorers {
                    let raw: f64 = sc
                        .cross_weights
                        .iter()
                        .zip(x.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let act = raw.max(0.0);
                    let score = act * act;
                    if score > 0.20 {
                        ranked.push((sc.outcome_room_id, score));
                    }
                }
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                if let Some(&(best_cid, best_sc)) = ranked.first() {
                    let margin_ok = ranked
                        .get(1)
                        .map(|&(_, s2)| best_sc > s2 * 1.15)
                        .unwrap_or(true);
                    if margin_ok {
                        let sig = [
                            ls.iter().map(|v| v[0]).fold(0.0, f64::max),
                            rs.iter().map(|v| v[0]).fold(0.0, f64::max),
                            best_sc.sqrt(),
                        ];
                        return Some((best_cid, best_sc, sig, rule.op_tokens.concat()));
                    }
                }
            }
        }
        None
    }

    /// 评估任意两间 3D 星座房的 `SE(3)` 刚体拼装等级（点只唤醒、边/面才刚体对齐）。
    pub fn assess_spatial_assembly(&self, room_a: usize, room_b: usize, tol: f64) -> Se3AssemblyReport {
        assess_se3_assembly(&self.rooms[room_a], &self.rooms[room_b], tol)
    }

    /// 局部锚点索引自动发现全网 `SE(3)` 刚体拼装（严格零 `O(R²)` 全库盲扫！）：
    /// - 仅顺着参与 `2..=24` 间叶房的非 `R_0` 客观词统计局部共享锚点数；
    /// - 只共享 1 颗星记为 `Point`（只唤醒绝不拼装）；
    /// - 共享 `>= 2` 颗星则调用 `assess_se3_assembly` 校验 `Edge/Face` 刚体零漂移拼装并建立跨房邻接索引。
    pub fn discover_se3_assemblies(&mut self, tol: f64) -> Se3AssemblyStats {
        self.se3_assemblies.clear();
        self.assembled_adj.clear();
        let mut stats = Se3AssemblyStats::default();
        let mut pair_shared: FxHashMap<(usize, usize), usize> = FxHashMap::default();

        for (w, rids) in &self.word_to_rooms {
            if self.r0_sponge_vocab.contains(w) || parse_rel_token(w).is_some() {
                continue;
            }
            if rids.len() < 2 || rids.len() > 24 {
                continue;
            }
            let obj_rids: Vec<usize> = rids
                .iter()
                .copied()
                .filter(|&r| r < self.rooms.len() && self.rooms[r].kind == RoomKind::ObjectiveOnly)
                .collect();
            for i in 0..obj_rids.len() {
                for j in (i + 1)..obj_rids.len() {
                    let a = obj_rids[i].min(obj_rids[j]);
                    let b = obj_rids[i].max(obj_rids[j]);
                    *pair_shared.entry((a, b)).or_insert(0) += 1;
                }
            }
        }

        let mut pairs: Vec<((usize, usize), usize)> = pair_shared.into_iter().collect();
        pairs.sort_by_key(|&(k, _)| k);

        for ((ra, rb), cnt) in pairs {
            if cnt == 1 {
                stats.point_only_pairs += 1;
                continue;
            }
            stats.candidate_pairs += 1;
            let rep = assess_se3_assembly(&self.rooms[ra], &self.rooms[rb], tol);
            match rep.grade {
                AssemblyGrade::Edge => {
                    stats.edge_count += 1;
                    let idx = self.se3_assemblies.len();
                    self.assembled_adj.entry(ra).or_default().push(idx);
                    self.assembled_adj.entry(rb).or_default().push(idx);
                    self.se3_assemblies.push(rep);
                }
                AssemblyGrade::Face => {
                    stats.face_count += 1;
                    let idx = self.se3_assemblies.len();
                    self.assembled_adj.entry(ra).or_default().push(idx);
                    self.assembled_adj.entry(rb).or_default().push(idx);
                    self.se3_assemblies.push(rep);
                }
                AssemblyGrade::Drifted => {
                    stats.drifted_count += 1;
                }
                AssemblyGrade::Point => {
                    stats.point_only_pairs += 1;
                }
                AssemblyGrade::Isolated => {}
            }
        }
        self.discover_assembled_joint_relations();
        stats
    }

    /// 主动找关系（通道 1：在全部已验证 `SE(3)` 边/面刚体拼装联合 3D 空间里重新拉扯——既含 2 房邻接对，也含 3 房及以上刚体链式连通块统一展开，“三生万物”！）。
    pub fn discover_assembled_joint_relations(&mut self) -> usize {
        self.assembled_joint_relations.clear();
        let mut best_by_pair: FxHashMap<(String, String), AssembledJointRelation> =
            FxHashMap::default();
        let mut insert_rel = |rel: AssembledJointRelation| {
            // 严防「跟谁都可以组合」的泛组合准虚词（如 什么/要/比/因此）在跨房主动拉扯中搭便车！
            if self.is_promiscuous_combinator(&rel.from_star)
                || self.is_promiscuous_combinator(&rel.to_star)
            {
                return;
            }
            // 严格核验「真正全新」：不得已在任何既有单房中共现过！
            let already_same_room = self
                .word_to_rooms
                .get(&rel.from_star)
                .map(|rids| {
                    rids.iter().any(|&rid| {
                        self.rooms[rid].kind == RoomKind::ObjectiveOnly
                            && self.rooms[rid].contains_word(&rel.to_star)
                    })
                })
                .unwrap_or(false);
            if already_same_room {
                return;
            }
            let key = (rel.from_star.clone(), rel.to_star.clone());
            let replace = best_by_pair
                .get(&key)
                .map(|old| {
                    rel.room_path.len() < old.room_path.len()
                        || (rel.room_path.len() == old.room_path.len()
                            && (rel.via_anchors.len() > old.via_anchors.len()
                                || (rel.via_anchors.len() == old.via_anchors.len()
                                    && rel.pulled_dist < old.pulled_dist)))
                })
                .unwrap_or(true);
            if replace {
                best_by_pair.insert(key, rel);
            }
        };

        // 1a. 2 房刚体邻接对联合拉扯（1 跳跨 2 房）
        for rep in &self.se3_assemblies {
            let discovered = discover_joint_space_relations(
                &self.rooms[rep.room_a],
                &self.rooms[rep.room_b],
                rep,
                &self.r0_sponge_vocab,
            );
            for rel in discovered {
                insert_rel(rel);
            }
        }
        // 1b. 3 房及以上刚体链式连通块统一展开 + 多房联合 3D 拉扯（2..=4 跳跨 3..=5 房，内置闭环刚体一致性守卫！）
        let multihop = discover_multihop_joint_space_relations(
            &self.rooms,
            &self.se3_assemblies,
            &self.r0_sponge_vocab,
            4,
            0.05,
        );
        for rel in multihop {
            insert_rel(rel);
        }

        let mut list: Vec<AssembledJointRelation> = best_by_pair.into_values().collect();
        list.sort_by(|a, b| {
            a.room_path
                .len()
                .cmp(&b.room_path.len())
                .then_with(|| b.via_anchors.len().cmp(&a.via_anchors.len()))
                .then_with(|| a.pulled_dist.total_cmp(&b.pulled_dist))
                .then_with(|| a.from_star.cmp(&b.from_star))
        });
        let n = list.len();
        self.assembled_joint_relations = list;
        n
    }

    /// 跨房 `SE(3)` 刚体拼装联合推理：当问句跨越两间已通过 `Edge/Face` 刚体拼装的 3D 星座房时，
    /// 经刚体变换 `R*p + t` 将伙伴房星点投影到统一相对空间中完成接力（零跨空间向量硬相加！）。
    fn query_se3_cross_room_next(
        &self,
        chain: &[String],
    ) -> Option<(usize, String, f64, f64, [f64; 3], Vec<String>)> {
        if chain.len() < 2 || self.se3_assemblies.is_empty() {
            return None;
        }
        // 找包含前半句非 R_0 实词的候选源房 ra
        let mut src_rooms: FxHashSet<usize> = FxHashSet::default();
        for w in &chain[..chain.len() - 1] {
            if self.r0_sponge_vocab.contains(w) {
                continue;
            }
            if let Some(rids) = self.word_to_rooms.get(w) {
                for &rid in rids {
                    if self.assembled_adj.contains_key(&rid) {
                        src_rooms.insert(rid);
                    }
                }
            }
        }
        let mut best: Option<(usize, usize, f64, usize, String, f64, [f64; 3], Vec<String>)> =
            None;
        for ra in src_rooms {
            let Some(asm_idxs) = self.assembled_adj.get(&ra) else {
                continue;
            };
            for &aidx in asm_idxs {
                let asm = &self.se3_assemblies[aidx];
                let Some(tf_b_to_a) = asm.transform_b_to_a else {
                    continue;
                };
                let (rb, tf_partner_to_src) = if asm.room_a == ra {
                    (asm.room_b, tf_b_to_a)
                } else {
                    (asm.room_a, tf_b_to_a.inverse())
                };
                // 严格全景覆盖门控：整条问句的每一个非 R_0 实词都必须落在 `ra ∪ rb` 内（绝不允许含陌生词的盲考句借尾词碰瓷！）
                let rm_a = &self.rooms[ra];
                let rm_b = &self.rooms[rb];
                let all_covered = chain
                    .iter()
                    .filter(|w| !self.r0_sponge_vocab.contains(*w))
                    .all(|w| rm_a.contains_word(w) || rm_b.contains_word(w));
                if !all_covered {
                    continue;
                }
                // 要求前半段落在源房 ra，尾段（至少 2 词）落在伙伴房 rb 并触及共享接口锚点
                for start in 1..chain.len() {
                    let head = &chain[..start];
                    let head_ok = head
                        .iter()
                        .filter(|w| !self.r0_sponge_vocab.contains(*w))
                        .all(|w| rm_a.contains_word(w))
                        && head
                            .iter()
                            .any(|w| !self.r0_sponge_vocab.contains(w) && rm_a.contains_word(w));
                    if !head_ok {
                        continue;
                    }
                    let sub_tail = &chain[start..];
                    let eff_b = self.filter_query_for_existing_room(sub_tail, rm_b);
                    if eff_b.len() < 2 || !eff_b.iter().all(|w| rm_b.contains_word(w)) {
                        continue;
                    }
                    let touches_anchor = eff_b
                        .iter()
                        .any(|w| asm.shared_stars.iter().any(|a| a == w));
                    if !touches_anchor {
                        continue;
                    }
                    if rm_b.matches_exact_prefix(&eff_b).is_none() {
                        continue;
                    }
                    let (act, hits) = rm_b.query_words(&eff_b);
                    if act <= 0.0 {
                        continue;
                    }
                    let Some((next_w, sc, dist)) = hits.first() else {
                        continue;
                    };
                    let from_w = eff_b.last().unwrap();
                    let delta_in_a = match (rm_b.coord_of(from_w), rm_b.coord_of(next_w)) {
                        (Some(pb_from), Some(pb_to)) => {
                            let pa_from = tf_partner_to_src.apply_point(&pb_from);
                            let pa_to = tf_partner_to_src.apply_point(&pb_to);
                            sub3(&pa_to, &pa_from)
                        }
                        _ => [0.0; 3],
                    };
                    let score = sc * act.sqrt();
                    let anchor_len = asm.shared_stars.len();
                    let tail_len = eff_b.len();
                    let mut full_b = eff_b.clone();
                    full_b.push(next_w.clone());
                    let better = match &best {
                        None => true,
                        Some((bt, ba, bs, _, _, _, _, _)) => {
                            tail_len > *bt
                                || (tail_len == *bt && anchor_len > *ba)
                                || (tail_len == *bt && anchor_len == *ba && score > *bs)
                        }
                    };
                    if better {
                        best = Some((
                            tail_len,
                            anchor_len,
                            score,
                            rb,
                            next_w.clone(),
                            *dist,
                            delta_in_a,
                            full_b,
                        ));
                    }
                }
            }
        }
        best.map(|(_, _, sc, rb, w, d, delta, path)| (rb, w, sc, d, delta, path))
    }

    /// 零件 4：向上递归摸到最外层 3D 关系词 → 进 B1 动态大矩阵临时对齐排座、两层交织定大框 → 算完立刻清场！
    pub fn b1_rank_outermost_relations(&mut self, query_tokens: &[String]) -> B1InferenceResult {
        // 顺着每个客观词的上指链表递归收集最外层关系词
        let mut active_set: FxHashSet<usize> = FxHashSet::default();
        for tok in query_tokens {
            if let Some(ow) = self.objective_words.get(tok) {
                let mut stack = ow.parent_relations.clone();
                let mut visited: FxHashSet<usize> = FxHashSet::default();
                while let Some(rid) = stack.pop() {
                    if !visited.insert(rid) || rid >= self.relation_words.len() {
                        continue;
                    }
                    let parents = &self.relation_words[rid].parent_relations;
                    if parents.is_empty() {
                        active_set.insert(rid);
                    } else {
                        for &p in parents {
                            stack.push(p);
                        }
                    }
                }
            }
        }
        let mut active_cols: Vec<usize> = active_set.into_iter().collect();
        active_cols.sort_unstable();
        if active_cols.is_empty() {
            return B1InferenceResult {
                active_cols: Vec::new(),
                matrix_width: 0,
                retained_relations: Vec::new(),
                nonzero_block_ops: 0,
                total_possible_block_ops: 0,
            };
        }
        self.b1.run_b1_cross_reasoning(
            query_tokens,
            &self.objective_words,
            &self.relation_words,
            Some(active_cols),
            true,
        )
    }

    /// 跨房精准路由单步查询（精确前缀覆盖优胜 → 轨迹连贯激活强度），彻底消解 `S1` 多房同前缀竞争！
    fn query_rooms_next(
        &self,
        raw_pref: &[String],
        preferred_room: Option<usize>,
    ) -> Vec<(usize, String, f64, f64, bool)> {
        if raw_pref.is_empty() {
            return Vec::new();
        }
        // 精选最稀疏（倒排表最短）的非 R_0 实词作为候选房检索种子：
        // 若某非 R_0 实词全库都不存在，则必然无任何房能覆盖完整前缀，O(1) 立即返空（既提速 10-50x 又零漏检）！
        let mut seed_list: Option<&Vec<usize>> = None;
        let mut saw_non_r0 = false;
        for w in raw_pref {
            if !self.r0_sponge_vocab.contains(w) {
                saw_non_r0 = true;
                let Some(list) = self.word_to_rooms.get(w) else {
                    return Vec::new();
                };
                if seed_list.map(|s| list.len() < s.len()).unwrap_or(true) {
                    seed_list = Some(list);
                }
            }
        }
        let mut cand_rids: Vec<usize> = if let Some(list) = seed_list {
            list.clone()
        } else if !saw_non_r0 {
            let mut s: FxHashSet<usize> = FxHashSet::default();
            for w in raw_pref {
                if let Some(list) = self.word_to_rooms.get(w) {
                    s.extend(list.iter().copied());
                }
            }
            s.into_iter().collect()
        } else {
            return Vec::new();
        };
        if let Some(pr) = preferred_room {
            if !cand_rids.contains(&pr) {
                cand_rids.push(pr);
            }
        }

        // `(exact_prefix_match, preferred_match, score, room_id, next_word, dist)`
        let mut scored: Vec<(u8, u8, f64, usize, String, f64)> = Vec::new();
        for rid in cand_rids {
            let rm = &self.rooms[rid];
            let pref = self.filter_query_for_existing_room(raw_pref, rm);
            if pref.is_empty() || !pref.iter().all(|w| rm.contains_word(w)) {
                continue;
            }
            let (act, hits) = rm.query_words(&pref);
            if act <= 0.0 {
                continue;
            }
            let is_exact = rm.matches_exact_prefix(&pref).is_some();
            let exact_rank = if is_exact { 1u8 } else { 0u8 };
            let pref_rank = if preferred_room == Some(rid) { 1u8 } else { 0u8 };
            let emit_n = if is_exact { hits.len().min(6) } else { 1 };
            for (next_w, sc, d) in hits.iter().take(emit_n) {
                let combined = sc * act.sqrt();
                scored.push((exact_rank, pref_rank, combined, rid, next_w.clone(), *d));
            }
        }
        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        scored
            .into_iter()
            .map(|(ex, _, sc, rid, w, d)| (rid, w, sc, d, ex == 1))
            .collect()
    }

    /// 校验一条由海马体造出的句子（含蒙词）在候选 3D 星座房中是否连贯成立。
    fn verify_sentence_in_rooms(&self, raw_tokens: &[String]) -> Option<(usize, f64, Vec<String>)> {
        let mut seed_list: Option<&Vec<usize>> = None;
        for w in raw_tokens {
            if !self.r0_sponge_vocab.contains(w) {
                let list = self.word_to_rooms.get(w)?;
                if seed_list.map(|s| list.len() < s.len()).unwrap_or(true) {
                    seed_list = Some(list);
                }
            }
        }
        let cand_rids = seed_list?;
        let mut best: Option<(usize, f64, Vec<String>)> = None;
        for &rid in cand_rids {
            let rm = &self.rooms[rid];
            if rm.kind != RoomKind::ObjectiveOnly {
                continue;
            }
            let eff = self.filter_query_for_existing_room(raw_tokens, rm);
            if eff.len() < 2 || !eff.iter().all(|w| rm.contains_word(w)) {
                continue;
            }
            let ids: Vec<usize> = eff
                .iter()
                .filter_map(|w| rm.id_of.get(w).copied())
                .collect();
            let act = rm.trajectory_min_act_ids(&ids);
            if act > 0.0 {
                if best.as_ref().map(|b| act > b.1).unwrap_or(true) {
                    best = Some((rid, act, eff));
                }
            }
        }
        best
    }

    /// 跨房 `SE(3)` 刚体拼装联合空间验真（Path V2）：
    /// 若海马体造出的句子横跨两间已通过 `Edge/Face` 刚体拼装的叶房 `(ra, rb)`，
    /// 检验前半段在 `ra` 连贯、经共享锚点交接后半段在 `rb` 连贯，杜绝单房查表误杀跨房组合新句！
    fn verify_sentence_in_se3_assemblies(
        &self,
        raw_tokens: &[String],
    ) -> Option<(usize, f64, Vec<String>)> {
        if raw_tokens.len() < 3 || self.se3_assemblies.is_empty() {
            return None;
        }
        let mut best: Option<(usize, f64, Vec<String>)> = None;
        for rep in &self.se3_assemblies {
            if !matches!(rep.grade, AssemblyGrade::Edge | AssemblyGrade::Face) {
                continue;
            }
            for &(ra, rb) in &[(rep.room_a, rep.room_b), (rep.room_b, rep.room_a)] {
                let rma = &self.rooms[ra];
                let rmb = &self.rooms[rb];
                // 全句非 R_0 实词必须完整落在 `ra ∪ rb` 内（防跨题材拼装串台！）
                let all_covered = raw_tokens.iter().all(|w| {
                    self.r0_sponge_vocab.contains(w) || rma.contains_word(w) || rmb.contains_word(w)
                });
                if !all_covered {
                    continue;
                }
                // 至少有一个共享锚点作为接力桥，且前半在 ra 连贯、后半在 rb 连贯
                for split in 1..(raw_tokens.len() - 1) {
                    if !rep.shared_stars.iter().any(|s| s == &raw_tokens[split]) {
                        continue;
                    }
                    let left = self.filter_query_for_existing_room(&raw_tokens[..=split], rma);
                    let right = self.filter_query_for_existing_room(&raw_tokens[split..], rmb);
                    if left.len() < 2
                        || right.len() < 2
                        || !left.iter().all(|w| rma.contains_word(w))
                        || !right.iter().all(|w| rmb.contains_word(w))
                    {
                        continue;
                    }
                    let ids_l: Vec<usize> =
                        left.iter().filter_map(|w| rma.id_of.get(w).copied()).collect();
                    let ids_r: Vec<usize> =
                        right.iter().filter_map(|w| rmb.id_of.get(w).copied()).collect();
                    let act_l = rma.trajectory_min_act_ids(&ids_l);
                    let act_r = rmb.trajectory_min_act_ids(&ids_r);
                    if act_l > 0.0 && act_r > 0.0 {
                        let sc = act_l.min(act_r);
                        if best.as_ref().map(|b| sc > b.1).unwrap_or(true) {
                            best = Some((rb, sc, right));
                        }
                    }
                }
            }
        }
        best
    }

    /// 统一多引擎反代入验真器（「海马体造句蒙答案 → 新词反代入关系层验真」核心裁判）：
    /// 支持 4 条真实关系通道（零硬编码词表、零 Softmax、零平均）：
    /// - Path V4（指定跨领域原理星团）：校验零旧领域串台实体（`df == 1`）+ 结局结构吻合激活星团；
    /// - Path V3（指定目标后果房）：反代入 B1 `SE(3)` 角色跨格矩阵 或 房内多头 `3×3` 动态 Q/K，确认推出目标后果；
    /// - Path V1（单间 3D 星座叶房）+ Path V2（`SE(3)` 刚体拼装联合空间）+ Path V3（开放组合泛化验真）。
    /// 返回 `Ok((room_id, score, eff_path, kind))` 表示闭环成立；返回 `Err(bad_words)` 列出须拉黑重造的错误蒙词！
    fn verify_draft_in_relation_layer(
        &self,
        draft_text: &str,
        draft_tokens: &[String],
        guessed_words: &[String],
        expected_outcome_room: Option<usize>,
        expected_analogy: Option<(usize, &str)>,
    ) -> Result<(usize, f64, Vec<String>, SubstituteVerifyKind), Vec<String>> {
        // Path V4：跨领域类比结局反代入校验（先抓旧领域串台词拉黑，再检结果极性与星团吻合度）
        if let Some((cid, raw_query)) = expected_analogy {
            if let Some(g) = &self.cross_domain_galaxy {
                let foreign = g.detect_foreign_domain_tokens(draft_tokens, raw_query, cid);
                if !foreign.is_empty() {
                    return Err(foreign);
                }
                let sc = g.verify_outcome_constellation(draft_text, cid);
                if sc > 0.0 {
                    let rep_rid = g.constellations[cid]
                        .outcome_rooms
                        .first()
                        .copied()
                        .unwrap_or(0);
                    return Ok((rep_rid, sc, draft_tokens.to_vec(), SubstituteVerifyKind::CrossDomainAnalogy));
                }
            }
            return Err(guessed_words.to_vec());
        }

        // Path V3（目标后果约束）：将海马体蒙词后的完整句反代入 B1 角色矩阵与多头 3×3 动态 Q/K！
        if let Some(exp_rid) = expected_outcome_room {
            if let Some((pred_rid, sc, _, _)) = self.query_b1_role_abstraction(draft_tokens) {
                if pred_rid == exp_rid {
                    return Ok((
                        pred_rid,
                        sc,
                        draft_tokens.to_vec(),
                        SubstituteVerifyKind::B1RoleAbstraction,
                    ));
                }
            }
            for op in &self.local_qk_operators {
                if let Some((_, hits, _)) = op.query_dynamic_with_bridges(
                    draft_tokens,
                    &self.r0_sponge_vocab,
                    &self.b1_latent_bridges,
                ) {
                    if let Some(&(_, act, _)) = hits.iter().find(|(cid, _, _)| *cid == exp_rid) {
                        return Ok((
                            exp_rid,
                            act,
                            draft_tokens.to_vec(),
                            SubstituteVerifyKind::LocalQk3x3,
                        ));
                    }
                }
            }
            return Err(guessed_words.to_vec());
        }

        // Path V1：单间 3D 星座叶房精确连贯验真
        if let Some((rid, act, eff)) = self.verify_sentence_in_rooms(draft_tokens) {
            return Ok((rid, act, eff, SubstituteVerifyKind::SingleRoom3D));
        }
        // Path V2：`SE(3)` 刚体拼装跨房联合空间验真
        if let Some((rid, act, eff)) = self.verify_sentence_in_se3_assemblies(draft_tokens) {
            return Ok((rid, act, eff, SubstituteVerifyKind::Se3AssembledSpace));
        }
        // Path V3（无目标约束泛化验真）：B1 角色跨格或房内多头 3×3 Q/K 能稳定推出后果
        if let Some((pred_rid, sc, _, _)) = self.query_b1_role_abstraction(draft_tokens) {
            return Ok((
                pred_rid,
                sc,
                draft_tokens.to_vec(),
                SubstituteVerifyKind::B1RoleAbstraction,
            ));
        }
        for op in &self.local_qk_operators {
            if let Some((_, hits, _)) = op.query_dynamic_with_bridges(
                draft_tokens,
                &self.r0_sponge_vocab,
                &self.b1_latent_bridges,
            ) {
                if let Some(&(cid, act, _)) = hits.first() {
                    return Ok((
                        cid,
                        act,
                        draft_tokens.to_vec(),
                        SubstituteVerifyKind::LocalQk3x3,
                    ));
                }
            }
        }
        Err(guessed_words.to_vec())
    }

    /// 显式「定位关键词 → 海马体造句蒙答案 → 反代入关系层多引擎验真 → 错词拉黑重造」闭环入口（全程严格只读 `0-bit` 不改权重！）。
    pub fn draft_and_verify_with_goal(
        &self,
        seed_keywords: &[String],
        expected_outcome_room: Option<usize>,
        directed_hints: &[(String, String)],
        max_rounds: usize,
    ) -> SubstituteVerifyResult {
        let mut forbidden: Vec<String> = Vec::new();
        let mut rejected_guesses: Vec<String> = Vec::new();
        let mut rounds = 0usize;
        if seed_keywords.is_empty() || self.hippocampus.episodic.len() == 0 {
            return SubstituteVerifyResult {
                drafted_sentence: None,
                guessed_words: Vec::new(),
                rejected_guesses,
                rounds,
                verified_by: None,
                verified_score: 0.0,
            };
        }

        // 仅当某词本身不是骨架锚点、但其海马体切分后的每个子词都是骨架锚点时（如 "改任" -> ["改", "任"]）才展开，
        // 实体槽位词（如 "小兵"、"大将军"）保持整词入槽，避免被拆成碎字占位！
        let mut norm_seeds: Vec<String> = Vec::new();
        for kw in seed_keywords {
            if self.hippocampus.episodic.has_skeleton_anchor(kw) {
                if !norm_seeds.contains(kw) {
                    norm_seeds.push(kw.clone());
                }
            } else {
                let toks = self.tokenize_content(kw);
                if toks.len() >= 2
                    && toks
                        .iter()
                        .all(|t| self.hippocampus.episodic.has_skeleton_anchor(t))
                {
                    for t in toks {
                        if !norm_seeds.contains(&t) {
                            norm_seeds.push(t);
                        }
                    }
                } else if !norm_seeds.contains(kw) {
                    norm_seeds.push(kw.clone());
                }
            }
        }
        let mut protected_tokens: FxHashSet<String> = FxHashSet::default();
        for kw in seed_keywords.iter().chain(norm_seeds.iter()) {
            protected_tokens.insert(kw.clone());
            for t in self.tokenize_content(kw) {
                protected_tokens.insert(t);
            }
        }

        let expand_hint_tok = |s: &str| -> String {
            if self.hippocampus.episodic.has_skeleton_anchor(s) {
                s.to_string()
            } else {
                let toks = self.tokenize_content(s);
                if toks.len() >= 2
                    && toks
                        .iter()
                        .all(|t| self.hippocampus.episodic.has_skeleton_anchor(t))
                {
                    toks[0].clone()
                } else {
                    s.to_string()
                }
            }
        };
        let norm_hints: Vec<(String, String)> = directed_hints
            .iter()
            .map(|(a, b)| (expand_hint_tok(a), expand_hint_tok(b)))
            .collect();

        for round in 1..=max_rounds.max(1) {
            rounds = round;
            let draft = self.hippocampus.realize_sentence(&RealizeRequest {
                key_words: norm_seeds.clone(),
                forbidden_words: forbidden.clone(),
                directed_hints: norm_hints.clone(),
                frame_hint: None,
            });
            if draft.sentence.is_empty() {
                break;
            }
            let draft_toks = self.tokenize_content(&draft.sentence);
            match self.verify_draft_in_relation_layer(
                &draft.sentence,
                &draft_toks,
                &draft.guessed_words,
                expected_outcome_room,
                None,
            ) {
                Ok((_, sc, _, kind)) => {
                    return SubstituteVerifyResult {
                        drafted_sentence: Some(draft.sentence),
                        guessed_words: draft.guessed_words,
                        rejected_guesses,
                        rounds,
                        verified_by: Some(kind),
                        verified_score: sc,
                    };
                }
                Err(bad_words) => {
                    let mut added_any = false;
                    // 1. 优先拉黑海马体本次蒙进来的槽位实词（绝不拉黑保护种子词与固定句法锚点！）
                    let candidates: Vec<String> = bad_words
                        .into_iter()
                        .filter(|w| !protected_tokens.contains(w))
                        .collect();
                    for bad in candidates {
                        if !forbidden.contains(&bad) {
                            forbidden.push(bad.clone());
                            rejected_guesses.push(bad);
                            added_any = true;
                        }
                    }
                    // 2. 若本次草稿不含可拉黑的槽位蒙词（例如原句召回缺少修饰词，仅多出固定骨架锚点「为」），
                    //    则精确跳过该整句本身，绝不误杀固定骨架锚点，让海马体顺移尝试下一条候选句！
                    if !added_any && !forbidden.contains(&draft.sentence) {
                        forbidden.push(draft.sentence.clone());
                        rejected_guesses.push(draft.sentence.clone());
                        added_any = true;
                    }
                    if !added_any {
                        break;
                    }
                }
            }
        }
        SubstituteVerifyResult {
            drafted_sentence: None,
            guessed_words: Vec::new(),
            rejected_guesses,
            rounds,
            verified_by: None,
            verified_score: 0.0,
        }
    }

    /// 基于关系层自身已学星点词图（`word_to_rooms ∪ r0_sponge_vocab`）的最小词数维特比网格切分（零外挂词典、零偷看原句）：
    /// 将待查短句按标点切段，在每段上用关系层自己学到的星点词做最短路径切分，专解「南京市/长江大桥」vs「南京/市长/江大桥」
    /// 及截断前缀双字词切界抖动（如 `["权","力"] -> ["权力"]`），随后交由 3D 星座推理逻辑亲自验真！
    fn relation_lattice_segmentation(&self, text: &str) -> Option<Vec<String>> {
        let mut all_toks: Vec<String> = Vec::new();
        for seg in text.split(|c: char| {
            matches!(
                c,
                '。' | '，' | '、' | '；' | '：' | '！' | '？' | '“' | '”' | ',' | '.' | ';'
                    | ':' | '!' | '?' | '"' | '\'' | ' ' | '\t' | '\n' | '\r'
            )
        }) {
            let chars: Vec<char> = seg.chars().collect();
            let n = chars.len();
            if n == 0 {
                continue;
            }
            // dp[i] = (到达 i 的最佳罚分, 前驱下标)；优先走已学多字关系星点（长词更优），未知单字仅作兜底
            let mut dp: Vec<(i32, usize)> = vec![(i32::MAX / 4, 0); n + 1];
            dp[0] = (0, 0);
            for i in 0..n {
                if dp[i].0 >= i32::MAX / 8 {
                    continue;
                }
                let max_len = (n - i).min(6);
                for len in 1..=max_len {
                    let sub: String = chars[i..i + len].iter().collect();
                    let known_room_star = self.word_to_rooms.contains_key(&sub);
                    let known_r0 = self.r0_sponge_vocab.contains(&sub);
                    let step_cost = if known_room_star {
                        if len >= 2 { 1 } else { 3 }
                    } else if known_r0 {
                        2
                    } else if len == 1 {
                        6
                    } else {
                        continue;
                    };
                    let cand = dp[i].0 + step_cost;
                    if cand < dp[i + len].0 {
                        dp[i + len] = (cand, i);
                    }
                }
            }
            let mut seg_toks = Vec::new();
            let mut cur = n;
            while cur > 0 {
                let prev = dp[cur].1;
                if prev >= cur {
                    break;
                }
                seg_toks.push(chars[prev..cur].iter().collect());
                cur = prev;
            }
            seg_toks.reverse();
            all_toks.extend(seg_toks);
        }
        if all_toks.is_empty() {
            None
        } else {
            Some(all_toks)
        }
    }

    /// 融合「海马体不确定边界候选切分」与「关系层自身星点网格切分」，交给关系层自身推理逻辑反推最佳分词！
    pub fn tokenize_content_candidates(&self, text: &str, max_cands: usize) -> Vec<Vec<String>> {
        let mut out: Vec<Vec<String>> = Vec::new();
        for raw_cand in self.hippocampus.segment_candidates(text, max_cands) {
            let cleaned: Vec<String> = raw_cand
                .into_iter()
                .filter(|t| {
                    !t.is_empty()
                        && !matches!(
                            t.as_str(),
                            "。" | "，" | "、" | "；" | "：" | "！" | "？" | "“" | "”"
                                | "," | "." | ";" | ":" | "!" | "?" | "\"" | "'"
                        )
                })
                .collect();
            if !cleaned.is_empty() && !out.contains(&cleaned) {
                out.push(cleaned);
            }
        }
        // 局部保守修补候选：保留海马体主切分的其余边界，仅对「拼接后恰为已学关系星点」的相邻双词做单步合并
        // （专治截断前缀只把「权力」切碎成 ["权","力"]、同时避免整句维特比误把「一个人」合并成异域词「个人」！）
        if let Some(base) = out.first().cloned() {
            if base.len() >= 2 {
                let mut local_merges: Vec<Vec<String>> = Vec::new();
                for i in 0..(base.len() - 1) {
                    let merged = format!("{}{}", base[i], base[i + 1]);
                    if self.word_to_rooms.contains_key(&merged)
                        && (!self.word_to_rooms.contains_key(&base[i])
                            || !self.word_to_rooms.contains_key(&base[i + 1])
                            || base[i].chars().count() == 1 && base[i + 1].chars().count() == 1)
                    {
                        let mut cand = Vec::with_capacity(base.len() - 1);
                        cand.extend_from_slice(&base[..i]);
                        cand.push(merged);
                        cand.extend_from_slice(&base[i + 2..]);
                        if !out.contains(&cand) && !local_merges.contains(&cand) {
                            local_merges.push(cand);
                        }
                    }
                }
                for cand in local_merges.into_iter().take(3) {
                    let pos = 1.min(out.len());
                    out.insert(pos, cand);
                }
            }
        }
        if let Some(lat) = self.relation_lattice_segmentation(text) {
            if !out.contains(&lat) {
                // 放到局部修补之后、边界枚举之前，供推理逻辑第一时间验证！
                let pos = 2.min(out.len());
                out.insert(pos, lat);
            }
        }
        out.truncate(max_cands.max(4));
        out
    }

    /// 正式 6 步闭环推理入口（完全对齐 `HERMITCRAB_MODEL_DESIGN.md` 第四节，并接入「推理逻辑反推分词」）：
    /// 1. 只读海马体先给主切分；若主切分落入虚空，海马体给出不确定边界候选切分（<= 8 组），由关系层自身 3D 推理逻辑择优点亮闭环；
    /// 2. 沿上指链表唤醒顶层 3D 关系词进 B1 临时大矩阵定大框（算完立刻清场）；
    /// 3. 3D 星座精准路由 + 含 `@R_k` 的混合包含房递归下潜（新客观词立刻回锅、全程记录 `DescentTrace`）；
    /// 4. 若具体星系落入虚空，自动检枢纽极轴零样本泛型模板 / B1 角色跨格 / 房内 3×3 Q/K / 跨领域原理类比（跨虚空严格 0.0 拒答）；
    /// 5. 将推出的关键客观词交给只读海马体造句并顺手蒙词 → 拉回 3D 星座验真、不匹配删词重造；
    /// 6. 方程组前提守卫 `Φ` 校验：仅闭环通过才沿下潜轨迹定向反哺加固（开环严格 0-bit 零写入，海马体恒定 0-bit 不动！）。
    pub fn infer_closed_loop(
        &mut self,
        query_text: &str,
        max_depth: usize,
        allow_feedback: bool,
    ) -> ClosedLoopAnswer {
        let primary_tokens = self.tokenize_content(query_text);
        let primary_ans =
            self.infer_closed_loop_with_tokens(query_text, primary_tokens.clone(), max_depth, allow_feedback);
        if !primary_ans.derived_words.is_empty() {
            return primary_ans;
        }
        // 主切分落入虚空时：启动「推理逻辑反推分词」——先微秒级预检候选切分能否点亮任意关系引擎，
        // 仅对真正有激活响应的候选运行完整闭环（彻底消除虚空盲考上重复跑 8 次 B1 排座的耗时！）
        let cands = self.tokenize_content_candidates(query_text, 8);
        let mut best_fallback: Option<ClosedLoopAnswer> = None;
        for cand_toks in cands.into_iter().skip(1) {
            if cand_toks == primary_tokens {
                continue;
            }
            let quick_hit = !self.query_rooms_next(&cand_toks, None).is_empty()
                || self.query_se3_cross_room_next(&cand_toks).is_some()
                || self.query_b1_role_abstraction(&cand_toks).is_some()
                || self.local_qk_operators.iter().any(|op| {
                    op.query_dynamic_with_bridges(
                        &cand_toks,
                        &self.r0_sponge_vocab,
                        &self.b1_latent_bridges,
                    )
                    .is_some()
                });
            if !quick_hit {
                continue;
            }
            let cand_ans =
                self.infer_closed_loop_with_tokens(query_text, cand_toks, max_depth, allow_feedback);
            if !cand_ans.derived_words.is_empty() {
                if cand_ans.phi.passed() {
                    return cand_ans;
                }
                if best_fallback.is_none() {
                    best_fallback = Some(cand_ans);
                }
            }
        }
        best_fallback.unwrap_or(primary_ans)
    }

    fn infer_closed_loop_with_tokens(
        &mut self,
        query_text: &str,
        query_tokens: Vec<String>,
        max_depth: usize,
        allow_feedback: bool,
    ) -> ClosedLoopAnswer {
        let b1_res = self.b1_rank_outermost_relations(&query_tokens);
        let mut trace = DescentTrace::default();
        let mut derived_words: Vec<String> = Vec::new();
        let mut chain = query_tokens.clone();
        let mut current_room: Option<usize> = None;
        let mut verified_score = 0.0f64;
        let mut used_generic_template = false;
        let mut used_cross_domain_analogy = false;
        let mut analogy_constellation_id: Option<usize> = None;
        let mut analogy_shared_outcome_atoms: Vec<String> = Vec::new();
        let mut analogy_fallback_outcome: Option<String> = None;
        let mut rejected_guesses: Vec<String> = Vec::new();
        let mut verified_room_paths: Vec<(usize, Vec<String>)> = Vec::new();

        // 步骤 3：优先走 3D 星座直接连线 + 混合包含房上升/递归下潜（含新客观词回锅！）
        for _ in 0..max_depth {
            let hits = self.query_rooms_next(&chain, current_room);
            if let Some((rid, next_w, sc, d, _exact)) = hits.first() {
                let rid = *rid;
                let from_star = chain.last().cloned().unwrap_or_default();
                let delta = match (
                    self.rooms[rid].coord_of(&from_star),
                    self.rooms[rid].coord_of(next_w),
                ) {
                    (Some(a), Some(b)) => sub3(&b, &a),
                    _ => [0.0; 3],
                };
                if let Some(child_rid) = parse_rel_token(next_w) {
                    // 混合包含房推出下层关系词 `@R_child` -> 实时递归下潜进子星系房提取后果客观词！
                    trace.push(DescentHop {
                        room_id: rid,
                        from_star,
                        to_star: next_w.clone(),
                        delta_3d: delta,
                        activation: *sc,
                        distance: *d,
                        kind: HopKind::AscentToMixed,
                    });
                    verified_score = verified_score.max(*sc);
                    let mut mixed_path =
                        self.filter_query_for_existing_room(&chain, &self.rooms[rid]);
                    mixed_path.push(next_w.clone());
                    verified_room_paths.push((rid, mixed_path));

                    if child_rid < self.rooms.len() {
                        if let Some(child_sent) = self.rooms[child_rid].sents.first().cloned() {
                            for idx in 0..child_sent.len() {
                                let w = &child_sent[idx];
                                if idx > 0 {
                                    let prev = &child_sent[idx - 1];
                                    let cd = match (
                                        self.rooms[child_rid].coord_of(prev),
                                        self.rooms[child_rid].coord_of(w),
                                    ) {
                                        (Some(a), Some(b)) => sub3(&b, &a),
                                        _ => [0.0; 3],
                                    };
                                    trace.push(DescentHop {
                                        room_id: child_rid,
                                        from_star: prev.clone(),
                                        to_star: w.clone(),
                                        delta_3d: cd,
                                        activation: *sc,
                                        distance: 0.0,
                                        kind: HopKind::DescentIntoChild,
                                    });
                                }
                                derived_words.push(w.clone());
                                chain.push(w.clone());
                            }
                            verified_room_paths.push((child_rid, child_sent));
                        }
                    }
                    break;
                } else {
                    trace.push(DescentHop {
                        room_id: rid,
                        from_star,
                        to_star: next_w.clone(),
                        delta_3d: delta,
                        activation: *sc,
                        distance: *d,
                        kind: HopKind::DirectTrajectory,
                    });
                    derived_words.push(next_w.clone());
                    chain.push(next_w.clone());
                    current_room = Some(rid);
                    verified_score = verified_score.max(*sc);
                    let eff_path = self.filter_query_for_existing_room(&chain, &self.rooms[rid]);
                    let reached_full = self.rooms[rid].matches_exact_full(&eff_path);
                    verified_room_paths.push((rid, eff_path));
                    if reached_full {
                        break;
                    }
                }
            } else {
                // 检查当前是否完整命中了某叶房的一条前提句 -> 自动沿上指链表交棒给上层混合因果/汇聚抽象房！
                let mut ascended = false;
                if let Some(last_w) = chain.last() {
                    if let Some(cands) = self.word_to_rooms.get(last_w).cloned() {
                        for rid in cands {
                            let eff =
                                self.filter_query_for_existing_room(&chain, &self.rooms[rid]);
                            if self.rooms[rid].kind == RoomKind::ObjectiveOnly
                                && self.rooms[rid].matches_exact_full(&eff)
                            {
                                // 查找以 `@R_{rid}` 为起点的上层汇聚/抽象混合房
                                let parents = self.relation_words[rid].parent_relations.clone();
                                for pid in parents {
                                    let rtok = rel_token(rid);
                                    let (pact, phits) = self.rooms[pid].query_words(&[rtok.clone()]);
                                    if pact > 0.0 {
                                        if let Some((out_w, psc, pd)) = phits.first() {
                                            trace.push(DescentHop {
                                                room_id: pid,
                                                from_star: rtok,
                                                to_star: out_w.clone(),
                                                delta_3d: [0.0; 3],
                                                activation: *psc,
                                                distance: *pd,
                                                kind: HopKind::AscentToMixed,
                                            });
                                            derived_words.push(out_w.clone());
                                            chain.push(out_w.clone());
                                            verified_score = verified_score.max(*psc);
                                            ascended = true;
                                            break;
                                        }
                                    }
                                }
                                if ascended {
                                    break;
                                }
                            }
                        }
                    }
                }
                if !ascended {
                    break;
                }
            }
        }

        // 步骤 3b：若单房未接上但存在已验证 `SE(3)` 边/面刚体拼装伙伴房，在统一相对空间里跨房接力下潜！
        if derived_words.is_empty() && !self.se3_assemblies.is_empty() {
            for _ in 0..max_depth {
                let Some((rb, next_w, sc, dist, delta_in_a, path_b)) =
                    self.query_se3_cross_room_next(&chain)
                else {
                    break;
                };
                let from_star = chain.last().cloned().unwrap_or_default();
                trace.push(DescentHop {
                    room_id: rb,
                    from_star,
                    to_star: next_w.clone(),
                    delta_3d: delta_in_a,
                    activation: sc,
                    distance: dist,
                    kind: HopKind::Se3CrossRoomBridge,
                });
                derived_words.push(next_w.clone());
                chain.push(next_w.clone());
                verified_score = verified_score.max(sc);
                let reached_full = self.rooms[rb].matches_exact_full(&path_b);
                verified_room_paths.push((rb, path_b));
                if reached_full {
                    break;
                }
            }
        }

        // 步骤 3c：若单房与逐步拼装均未命中，但问句全部实词落在某条 `SE(3)` 刚体拼装链（2 房或 3 房及以上！）内且命中了联合空间主动发现的新跨房捷径 `(u -> v)`，直接接通！
        if derived_words.is_empty() && !self.assembled_joint_relations.is_empty() {
            let non_r0_q: Vec<&String> = query_tokens
                .iter()
                .filter(|w| !self.r0_sponge_vocab.contains(*w))
                .collect();
            if !non_r0_q.is_empty() {
                if let Some(rel) = self.assembled_joint_relations.iter().find(|r| {
                    query_tokens.iter().any(|w| w == &r.from_star)
                        && !query_tokens.iter().any(|w| w == &r.to_star)
                        && non_r0_q.iter().all(|w| {
                            r.room_path
                                .iter()
                                .any(|&rid| self.rooms[rid].contains_word(w))
                        })
                        && (r.room_path.len() <= 2
                            || (non_r0_q.len() >= 2
                                && non_r0_q
                                    .iter()
                                    .any(|w| self.rooms[r.room_b].contains_word(w))))
                }) {
                    let act = (2.8 - rel.pulled_dist).max(0.1) * rel.dipole_align.max(0.1);
                    let from_label = if rel.room_path.len() >= 3 {
                        format!(
                            "{}[{}rooms|via:{}]",
                            rel.from_star,
                            rel.room_path.len(),
                            rel.via_anchors.join("+")
                        )
                    } else {
                        format!("{}[via:{}]", rel.from_star, rel.via_anchors.join("+"))
                    };
                    trace.push(DescentHop {
                        room_id: rel.room_b,
                        from_star: from_label,
                        to_star: rel.to_star.clone(),
                        delta_3d: rel.delta_3d,
                        activation: act,
                        distance: rel.pulled_dist,
                        kind: HopKind::AssembledJointDiscovery,
                    });
                    derived_words.push(rel.to_star.clone());
                    chain.push(rel.to_star.clone());
                    verified_score = verified_score.max(act);
                }
            }
        }

        // 步骤 4：若具体星座轨迹落入虚空，自动检枢纽极轴零样本泛型模板（跨星系虚空严格 0.0 拒答！）
        if derived_words.is_empty() && !self.generic_templates.is_empty() {
            let mut best_gen: Option<(usize, String, Vec<String>, String, f64, f64, [f64; 3])> =
                None;
            for tmpl in &self.generic_templates {
                if tmpl.source_room_id >= self.rooms.len() {
                    continue;
                }
                let src_rm = &self.rooms[tmpl.source_room_id];
                if let Some((anchors, hits)) = tmpl.query_generic(src_rm, &query_tokens) {
                    if let Some((oc, sc, err)) = hits.first() {
                        if best_gen.as_ref().map(|b| *sc > b.4).unwrap_or(true) {
                            best_gen = Some((
                                tmpl.source_room_id,
                                tmpl.hub_star.clone(),
                                anchors,
                                oc.clone(),
                                *sc,
                                *err,
                                tmpl.outcomes
                                    .iter()
                                    .find(|o| &o.outcome == oc)
                                    .map(|o| o.axis)
                                    .unwrap_or([0.0; 3]),
                            ));
                        }
                    }
                }
            }
            if let Some((src_rid, hub, anchors, oc, sc, err, axis)) = best_gen {
                used_generic_template = true;
                verified_score = sc;
                for a in &anchors {
                    derived_words.push(a.clone());
                    chain.push(a.clone());
                }
                derived_words.push(oc.clone());
                chain.push(oc.clone());
                trace.push(DescentHop {
                    room_id: src_rid,
                    from_star: format!("hub:{}", hub),
                    to_star: oc,
                    delta_3d: axis,
                    activation: sc,
                    distance: err,
                    kind: HopKind::GenericHubAxis,
                });
            }
        }

        // 步骤 4b：若具体星座与单句泛型均未命中，启动 B1 `SE(3)` 角色向量跨句抽象规则 + 下潜子房（跨星系虚空严格 0.0 拒答！）
        if derived_words.is_empty() && !self.b1_role_abstractions.is_empty() {
            if let Some((cons_rid, sc, sig, op_label)) =
                self.query_b1_role_abstraction(&query_tokens)
            {
                if cons_rid < self.rooms.len() {
                    if let Some(child_sent) = self.rooms[cons_rid].sents.first().cloned() {
                        used_generic_template = true;
                        verified_score = sc;
                        trace.push(DescentHop {
                            room_id: cons_rid,
                            from_star: format!("b1_role:{}", op_label),
                            to_star: rel_token(cons_rid),
                            delta_3d: sig,
                            activation: sc,
                            distance: 0.0,
                            kind: HopKind::B1RoleVectorBridge,
                        });
                        for idx in 0..child_sent.len() {
                            let w = &child_sent[idx];
                            if idx > 0 {
                                let prev = &child_sent[idx - 1];
                                let cd = match (
                                    self.rooms[cons_rid].coord_of(prev),
                                    self.rooms[cons_rid].coord_of(w),
                                ) {
                                    (Some(a), Some(b)) => sub3(&b, &a),
                                    _ => [0.0; 3],
                                };
                                trace.push(DescentHop {
                                    room_id: cons_rid,
                                    from_star: prev.clone(),
                                    to_star: w.clone(),
                                    delta_3d: cd,
                                    activation: sc,
                                    distance: 0.0,
                                    kind: HopKind::DescentIntoChild,
                                });
                            }
                            derived_words.push(w.clone());
                            chain.push(w.clone());
                        }
                        verified_room_paths.push((cons_rid, child_sent));
                    }
                }
            }
        }

        // 步骤 4c：若仍未命中且为完整事件前提，调用房内按需多头 2 层 3×3 动态 Q/K 算子（含 B1 自动发现的潜伏同构桥！）实时挪动工作坐标点！
        if derived_words.is_empty() && !self.local_qk_operators.is_empty() {
            let mut best_qk: Option<(usize, f64, f64, [f64; 3], Vec<(String, String, f64)>)> = None;
            for op in &self.local_qk_operators {
                if let Some((s2, hits, bridges_used)) = op.query_dynamic_with_bridges(
                    &query_tokens,
                    &self.r0_sponge_vocab,
                    &self.b1_latent_bridges,
                ) {
                    if let Some(&(cons_rid, act, dist)) = hits.first() {
                        if best_qk.as_ref().map(|b| act > b.1).unwrap_or(true) {
                            best_qk = Some((cons_rid, act, dist, s2, bridges_used));
                        }
                    }
                }
            }
            if let Some((cons_rid, act, dist, s2, bridges_used)) = best_qk {
                if cons_rid < self.rooms.len() {
                    if let Some(child_sent) = self.rooms[cons_rid].sents.first().cloned() {
                        used_generic_template = true;
                        verified_score = act;
                        for (src_w, tgt_w, rcos) in &bridges_used {
                            trace.push(DescentHop {
                                room_id: cons_rid,
                                from_star: src_w.clone(),
                                to_star: tgt_w.clone(),
                                delta_3d: [0.0; 3],
                                activation: *rcos,
                                distance: 1.0 - *rcos,
                                kind: HopKind::B1LatentRoleBridge,
                            });
                        }
                        trace.push(DescentHop {
                            room_id: cons_rid,
                            from_star: "local_qk_3x3".to_string(),
                            to_star: rel_token(cons_rid),
                            delta_3d: s2,
                            activation: act,
                            distance: dist,
                            kind: HopKind::LocalQkDynamicMove,
                        });
                        for idx in 0..child_sent.len() {
                            let w = &child_sent[idx];
                            if idx > 0 {
                                let prev = &child_sent[idx - 1];
                                let cd = match (
                                    self.rooms[cons_rid].coord_of(prev),
                                    self.rooms[cons_rid].coord_of(w),
                                ) {
                                    (Some(a), Some(b)) => sub3(&b, &a),
                                    _ => [0.0; 3],
                                };
                                trace.push(DescentHop {
                                    room_id: cons_rid,
                                    from_star: prev.clone(),
                                    to_star: w.clone(),
                                    delta_3d: cd,
                                    activation: act,
                                    distance: 0.0,
                                    kind: HopKind::DescentIntoChild,
                                });
                            }
                            derived_words.push(w.clone());
                            chain.push(w.clone());
                        }
                        verified_room_paths.push((cons_rid, child_sent));
                    }
                }
            }
        }

        // 步骤 4d：若具体星系、B1 角色抽象与房内局部 Q/K 均未命中，尝试上层跨领域结构类比星系（正四面体多头 3×3 动态 Q/K，
        // 严格要求落入局部半径 d < r 且 >= 2 篇跨场景故事共振支持，陌生短句落入原点真空严格 0.0 拒答且 0-bit 不改旧房！）
        if derived_words.is_empty() {
            if let Some(hit) = self
                .cross_domain_galaxy
                .as_ref()
                .and_then(|g| g.query_analogy(query_text))
            {
                let cons_rid = hit.best_outcome_room_id;
                used_generic_template = true;
                used_cross_domain_analogy = true;
                analogy_constellation_id = Some(hit.constellation_id);
                analogy_shared_outcome_atoms = hit.shared_outcome_atoms.clone();
                analogy_fallback_outcome = Some(hit.best_outcome_raw.clone());
                verified_score = hit.activation;
                trace.push(DescentHop {
                    room_id: cons_rid,
                    from_star: format!("analogy_G{}(sup={})", hit.constellation_id, hit.support_count),
                    to_star: rel_token(cons_rid),
                    delta_3d: hit.working_pos_3d,
                    activation: hit.activation,
                    distance: hit.distance,
                    kind: HopKind::CrossDomainAnalogy,
                });
                if cons_rid < self.rooms.len() {
                    if let Some(child_sent) = self.rooms[cons_rid].sents.first().cloned() {
                        for idx in 0..child_sent.len() {
                            let w = &child_sent[idx];
                            if idx > 0 {
                                let prev = &child_sent[idx - 1];
                                let cd = match (
                                    self.rooms[cons_rid].coord_of(prev),
                                    self.rooms[cons_rid].coord_of(w),
                                ) {
                                    (Some(a), Some(b)) => sub3(&b, &a),
                                    _ => [0.0; 3],
                                };
                                trace.push(DescentHop {
                                    room_id: cons_rid,
                                    from_star: prev.clone(),
                                    to_star: w.clone(),
                                    delta_3d: cd,
                                    activation: hit.activation,
                                    distance: 0.0,
                                    kind: HopKind::DescentIntoChild,
                                });
                            }
                            derived_words.push(w.clone());
                            chain.push(w.clone());
                        }
                    }
                }
            }
        }

        // 步骤 5：海马体只读造句 + 蒙答案与多引擎反代入验真闭环（绝不改写海马体权重）
        let mut drafted_sentence: Option<String> = None;
        let mut draft_rounds = 0usize;
        let mut draft_verified = !derived_words.is_empty() && verified_score > 0.0;

        if let Some(cid) = analogy_constellation_id {
            // Tier 3 跨领域类比正式接入「关键词定位 → 海马体造句蒙词 → 反代入原理星团验真 + 拉黑旧领域串台词重造」闭环！
            let mut target_anchors: Vec<String> = Vec::new();
            for tok in &query_tokens {
                if tok.chars().count() >= 2
                    && !self.r0_sponge_vocab.contains(tok)
                    && !self.word_to_rooms.contains_key(tok)
                    && !target_anchors.contains(tok)
                {
                    target_anchors.push(tok.clone());
                    if target_anchors.len() >= 2 {
                        break;
                    }
                }
            }
            if target_anchors.is_empty() {
                if let Some(first_c) = query_tokens
                    .iter()
                    .find(|t| t.chars().count() >= 2 && !self.r0_sponge_vocab.contains(*t))
                {
                    target_anchors.push(first_c.clone());
                }
            }
            let mut outcome_keys: Vec<String> = analogy_shared_outcome_atoms
                .iter()
                .filter(|a| a.chars().count() >= 2)
                .take(2)
                .cloned()
                .collect();
            if outcome_keys.is_empty() {
                outcome_keys.extend(analogy_shared_outcome_atoms.iter().take(2).cloned());
            }
            let mut analogy_seeds: Vec<String> = target_anchors.clone();
            for okw in &outcome_keys {
                if !analogy_seeds.contains(okw) {
                    analogy_seeds.push(okw.clone());
                }
            }
            let mut directed_hints: Vec<(String, String)> = Vec::new();
            if let (Some(subj), Some(out_k)) = (target_anchors.first(), outcome_keys.first()) {
                directed_hints.push((subj.clone(), out_k.clone()));
            }

            if !analogy_seeds.is_empty() && self.hippocampus.episodic.len() > 0 {
                let mut forbidden: Vec<String> = Vec::new();
                for round in 1..=6 {
                    draft_rounds = round;
                    let draft = self.hippocampus.realize_sentence(&RealizeRequest {
                        key_words: analogy_seeds.clone(),
                        forbidden_words: forbidden.clone(),
                        directed_hints: directed_hints.clone(),
                        frame_hint: None,
                    });
                    if draft.sentence.is_empty() {
                        break;
                    }
                    let draft_toks = self.tokenize_content(&draft.sentence);
                    match self.verify_draft_in_relation_layer(
                        &draft.sentence,
                        &draft_toks,
                        &draft.guessed_words,
                        None,
                        Some((cid, query_text)),
                    ) {
                        Ok((v_rid, v_sc, _, _)) => {
                            drafted_sentence = Some(draft.sentence);
                            verified_score = verified_score.max(v_sc);
                            draft_verified = true;
                            trace.push(DescentHop {
                                room_id: v_rid,
                                from_star: format!("hippo_analogy_r{}", round),
                                to_star: if draft.guessed_words.is_empty() {
                                    outcome_keys.join("+")
                                } else {
                                    draft.guessed_words.join("+")
                                },
                                delta_3d: [0.0; 3],
                                activation: v_sc,
                                distance: 0.0,
                                kind: HopKind::HippocampusDraftVerify,
                            });
                            break;
                        }
                        Err(bad_words) => {
                            let mut added = false;
                            for bad in bad_words {
                                if !forbidden.contains(&bad) {
                                    forbidden.push(bad.clone());
                                    rejected_guesses.push(bad);
                                    added = true;
                                }
                            }
                            if !added {
                                break;
                            }
                        }
                    }
                }
            }
            if drafted_sentence.is_none() {
                drafted_sentence = analogy_fallback_outcome;
            }
        } else {
            // 构造造句关键客观词：若为因果下潜后果则用后果词造句，否则用问句核心词+推出词造句
            let seed_keywords: Vec<String> = if trace
                .hops
                .iter()
                .any(|h| h.kind == HopKind::DescentIntoChild)
            {
                derived_words.clone()
            } else if !derived_words.is_empty() {
                let mut kw = query_tokens.clone();
                for w in &derived_words {
                    if !kw.contains(w) {
                        kw.push(w.clone());
                    }
                }
                kw
            } else {
                Vec::new()
            };

            if !seed_keywords.is_empty() && self.hippocampus.episodic.len() > 0 {
                let mut forbidden: Vec<String> = Vec::new();
                for round in 1..=6 {
                    draft_rounds = round;
                    let draft: RealizeResult = self.hippocampus.realize_sentence(&RealizeRequest {
                        key_words: seed_keywords.clone(),
                        forbidden_words: forbidden.clone(),
                        directed_hints: Vec::new(),
                        frame_hint: None,
                    });
                    if draft.sentence.is_empty() {
                        break;
                    }
                    let draft_toks = self.tokenize_content(&draft.sentence);
                    // 若海马体顺手蒙了新词，拉回关系层多引擎（3D 星座 / SE(3) 拼装 / B1 / 3×3 Q/K）反代入验真；不匹配就拉黑重造！
                    if draft.guessed_words.is_empty() {
                        drafted_sentence = Some(draft.sentence);
                        break;
                    }
                    match self.verify_draft_in_relation_layer(
                        &draft.sentence,
                        &draft_toks,
                        &draft.guessed_words,
                        None,
                        None,
                    ) {
                        Ok((v_rid, v_act, v_eff, kind)) => {
                            drafted_sentence = Some(draft.sentence);
                            verified_score = verified_score.max(v_act);
                            draft_verified = true;
                            trace.push(DescentHop {
                                room_id: v_rid,
                                from_star: format!("hippo_draft:{:?}", kind),
                                to_star: draft.guessed_words.join("+"),
                                delta_3d: [0.0; 3],
                                activation: v_act,
                                distance: 0.0,
                                kind: HopKind::HippocampusDraftVerify,
                            });
                            if matches!(
                                kind,
                                SubstituteVerifyKind::SingleRoom3D
                                    | SubstituteVerifyKind::Se3AssembledSpace
                            ) {
                                verified_room_paths.push((v_rid, v_eff));
                            }
                            break;
                        }
                        Err(bad_words) => {
                            let mut added = false;
                            for bad in bad_words {
                                if !forbidden.contains(&bad) {
                                    forbidden.push(bad.clone());
                                    rejected_guesses.push(bad);
                                    added = true;
                                }
                            }
                            if !added {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 若直接推出为空但问句含多个已知客观词（例如残缺线索 `{刘邦, 封, 赵王}`），启动海马体主动蒙词试探 + 关系层多引擎验真闭环！
        if derived_words.is_empty() && query_tokens.len() >= 2 && self.hippocampus.episodic.len() > 0
        {
            // 仅当问句所有非 R_0 实词均至少出现在同一间底层星座房或同一对已验证 SE(3) 拼装房里时才允许海马体蒙词（严格防跨题材/留出幻觉！）
            let non_r0_q: Vec<&String> = query_tokens
                .iter()
                .filter(|w| !self.r0_sponge_vocab.contains(*w))
                .collect();
            let has_common_room = !non_r0_q.is_empty()
                && self
                    .word_to_rooms
                    .get(non_r0_q[0])
                    .map(|rids| {
                        rids.iter().any(|&rid| {
                            self.rooms[rid].kind == RoomKind::ObjectiveOnly
                                && non_r0_q.iter().all(|w| self.rooms[rid].contains_word(w))
                        })
                    })
                    .unwrap_or(false);
            let has_assembled_pair = !has_common_room
                && !non_r0_q.is_empty()
                && self.se3_assemblies.iter().any(|rep| {
                    matches!(rep.grade, AssemblyGrade::Edge | AssemblyGrade::Face)
                        && non_r0_q.iter().all(|w| {
                            self.rooms[rep.room_a].contains_word(w)
                                || self.rooms[rep.room_b].contains_word(w)
                        })
                });

            if has_common_room || has_assembled_pair {
                let mut forbidden: Vec<String> = Vec::new();
                for round in 1..=6 {
                    draft_rounds = round;
                    let draft = self.hippocampus.realize_sentence(&RealizeRequest {
                        key_words: query_tokens.clone(),
                        forbidden_words: forbidden.clone(),
                        directed_hints: Vec::new(),
                        frame_hint: None,
                    });
                    if draft.sentence.is_empty() {
                        break;
                    }
                    let draft_toks = self.tokenize_content(&draft.sentence);
                    match self.verify_draft_in_relation_layer(
                        &draft.sentence,
                        &draft_toks,
                        &draft.guessed_words,
                        None,
                        None,
                    ) {
                        Ok((v_rid, v_act, v_eff, kind)) => {
                            drafted_sentence = Some(draft.sentence);
                            for gw in &draft.guessed_words {
                                derived_words.push(gw.clone());
                            }
                            verified_score = v_act;
                            draft_verified = true;
                            trace.push(DescentHop {
                                room_id: v_rid,
                                from_star: format!("hippo_guess:{:?}", kind),
                                to_star: draft.guessed_words.join("+"),
                                delta_3d: [0.0; 3],
                                activation: v_act,
                                distance: 0.0,
                                kind: HopKind::HippocampusDraftVerify,
                            });
                            if matches!(
                                kind,
                                SubstituteVerifyKind::SingleRoom3D
                                    | SubstituteVerifyKind::Se3AssembledSpace
                            ) {
                                verified_room_paths.push((v_rid, v_eff));
                            }
                            break;
                        }
                        Err(bad_words) => {
                            let mut added = false;
                            for bad in bad_words {
                                if !forbidden.contains(&bad) {
                                    forbidden.push(bad.clone());
                                    rejected_guesses.push(bad);
                                    added = true;
                                }
                            }
                            if !added {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 步骤 6：方程组前提守卫 Φ + 闭环定向反哺（开环/虚空严格 0-bit 零写入！）
        let trajectory_coherent = !trace.hops.is_empty() && verified_score > 0.0;
        let order_consistent = trajectory_coherent;
        let closed_loop_verified = trajectory_coherent && draft_verified && !derived_words.is_empty();
        let phi = EquationGuardPhi::evaluate(
            trajectory_coherent,
            order_consistent,
            closed_loop_verified,
        );

        let mut feedback_applied_rooms = Vec::new();
        if allow_feedback && phi.passed() {
            for (rid, path) in verified_room_paths {
                if rid < self.rooms.len()
                    && !self.rooms[rid].frozen
                    && self.rooms[rid].reinforce_verified_trajectory(&path, 4)
                    && !feedback_applied_rooms.contains(&rid)
                {
                    feedback_applied_rooms.push(rid);
                }
            }
        }

        ClosedLoopAnswer {
            query: query_text.to_string(),
            query_tokens,
            b1_top_relations: b1_res.retained_relations,
            derived_words,
            drafted_sentence,
            draft_rounds,
            rejected_guesses,
            verified_score,
            used_generic_template,
            used_cross_domain_analogy,
            analogy_constellation_id,
            analogy_shared_outcome_atoms,
            trace,
            phi,
            feedback_applied_rooms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hermitcrab_model::assembly::AssemblyGrade;

    fn load_unique_clauses(path: &str) -> Vec<String> {
        let raw = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", path, e));
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        for line in raw.lines() {
            for part in line.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    let s = format!("{}。", t);
                    if seen.insert(s.clone()) {
                        out.push(s);
                    }
                }
            }
        }
        out
    }

    fn load_lead_clauses(path: &str) -> Vec<String> {
        let raw = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", path, e));
        let mut out = Vec::new();
        for line in raw.lines() {
            if let Some(first) = line.split('。').next() {
                let t = first.trim();
                if t.chars().count() >= 4 {
                    out.push(format!("{}。", t));
                }
            }
        }
        out
    }

    #[test]
    fn m_t1_hippocampus_foundation_and_zero_bit_isolation() {
        let sents: Vec<String> = vec![
            "刘邦封韩信为齐王。".into(),
            "刘邦封张耳为赵王。".into(),
            "刘邦封彭越为梁王。".into(),
            "周宁封林青为队长。".into(),
            "苹果是甜的水果。".into(),
            "橘子是酸的水果。".into(),
        ];
        let mut model = HermitCrabModel::new(HermitCrabModelConfig::default());
        let rep = model.train_hippocampus_foundation(&sents, &sents, 20, 12);
        assert!(rep.standalone_seg_acc >= 0.90);
        let hippo_ck = model.hippocampus_checksum();

        let lr = model.learn_stream_batch(&sents);
        assert_eq!(lr.ingested_sentences, sents.len());
        let ans = model.infer_closed_loop("刘邦封韩信为", 3, true);
        assert!(ans.phi.passed(), "expected closed-loop pass: {:?}", ans);
        assert!(
            ans.derived_words.concat().contains("齐王"),
            "expected 齐王 in derived_words={:?}",
            ans.derived_words
        );
        assert!(!ans.trace.hops.is_empty());
        // 海马体全程 0-bit 不受推理与反哺改写！
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
        // B1 动态大矩阵算完必须清场！
        assert_eq!(model.b1.active_width(), 0);
    }

    #[test]
    fn m_t2_streaming_v_conflict_zero_bit_and_polysemous_growth() {
        let mut cfg = HermitCrabModelConfig::default();
        cfg.use_r0_sponge = false;
        let mut model = HermitCrabModel::new(cfg);

        // Stage 1: 水果星系 -> 0-bit 冻结
        let stage1: Vec<Vec<String>> = vec![
            vec!["苹果".into(), "甜".into(), "水果".into()],
            vec!["橘子".into(), "酸".into(), "水果".into()],
            vec!["香蕉".into(), "香".into(), "水果".into()],
        ];
        let _ = model.learn_tokenized_batch(&stage1);
        model.freeze_all_rooms();
        let s1_cks = model.rooms_checksum();

        // Stage 2: 科技星系（多义词「苹果」进入新星系房，旧水果房严格 0-bit 不动！）
        let stage2: Vec<Vec<String>> = vec![
            vec!["苹果".into(), "发布".into(), "手机".into(), "科技".into()],
            vec!["华为".into(), "发布".into(), "手机".into(), "科技".into()],
        ];
        let _ = model.learn_tokenized_batch(&stage2);
        for (i, &old_ck) in s1_cks.iter().enumerate() {
            assert_eq!(model.rooms[i].exact_checksum(), old_ck, "Stage 1 room mutated!");
        }
        // 「苹果」动态长成 6D（2 个 3D 切片分别挂在水果房与科技房）
        let apple = model.objective_words.get("苹果").expect("苹果 exists");
        assert_eq!(apple.dim(), 6, "苹果 should grow to 6D across 2 galaxy rooms");
        // 单点共享「苹果」只唤醒不硬拼（Point）
        let asm = model.assess_spatial_assembly(apple.parent_relations[0], apple.parent_relations[1], 0.25);
        assert_eq!(asm.grade, AssemblyGrade::Point);
    }

    #[test]
    fn m_t3_paragraph_mixed_containment_causal_descent_and_trace() {
        let paras: Vec<String> = vec![
            "学徒改任掌柜。职级提高了。".into(),
            "水手改任船长。职级提高了。".into(),
            "掌柜改任学徒。职级降低了。".into(),
            "船长改任水手。职级降低了。".into(),
            "见习工改任普通员工。职级没有变。".into(),
            "厂长改任技术总监。职级没有变。".into(),
        ];
        let mut flat = Vec::new();
        for p in &paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    flat.push(format!("{}。", t));
                }
            }
        }
        let mut model = HermitCrabModel::new(HermitCrabModelConfig::default());
        let _ = model.train_hippocampus_foundation(&flat, &flat, 24, 18);
        let hippo_ck = model.hippocampus_checksum();
        let _ = model.learn_paragraphs(&paras);

        let a_up = model.infer_closed_loop("学徒改任掌柜", 4, false);
        let a_dn = model.infer_closed_loop("掌柜改任学徒", 4, false);
        let a_sm = model.infer_closed_loop("见习工改任普通员工", 4, false);
        assert!(a_up.phi.passed() && a_up.drafted_sentence.as_deref() == Some("职级提高了。"), "up={:?}", a_up);
        assert!(a_dn.phi.passed() && a_dn.drafted_sentence.as_deref() == Some("职级降低了。"), "dn={:?}", a_dn);
        assert!(a_sm.phi.passed() && a_sm.drafted_sentence.as_deref() == Some("职级没有变。"), "sm={:?}", a_sm);
        assert!(a_up.trace.hops.iter().any(|h| h.kind == HopKind::DescentIntoChild));
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
    }

    #[test]
    fn m_t4_whole_group_convergence_zero_pairwise_and_b1() {
        let mut cfg = HermitCrabModelConfig::default();
        cfg.use_r0_sponge = false;
        let mut model = HermitCrabModel::new(cfg);

        // 4 间机制不相交但共享尾词「接触水面」的底层房 -> 整组凝结为唯一 1 间 4 支汇聚房（绝非 C(4,2)=6！）
        let batches: Vec<Vec<Vec<String>>> = vec![
            vec![vec!["落叶".into(), "飘入".into(), "接触水面".into()]],
            vec![vec!["雨滴".into(), "滴落".into(), "接触水面".into()]],
            vec![vec!["飞鸟".into(), "掠过".into(), "接触水面".into()]],
            vec![vec!["石子".into(), "投入".into(), "接触水面".into()]],
        ];
        for b in &batches {
            let _ = model.learn_tokenized_batch(b);
            model.freeze_all_rooms();
        }
        let abs = model.discover_convergent_abstractions();
        assert_eq!(abs.len(), 1, "expected 1 whole-group converging room, not C(4,2)=6");
        assert_eq!(model.rooms[abs[0]].child_rooms.len(), 4);
        assert_eq!(model.relation_words[abs[0]].vec3.len(), 3);
    }

    #[test]
    fn m_t5_se3_rigid_assembly_face_alignment() {
        let mut r1 = GalaxyRoom3D::new(0, RoomKind::ObjectiveOnly, GalaxyRoomConfig::default(), 31);
        r1.sents = vec![
            vec!["刘邦".into(), "封".into(), "韩信".into(), "齐王".into()],
            vec!["刘邦".into(), "封".into(), "彭越".into(), "梁王".into()],
        ];
        r1.rebuild_and_fit(Some(180));

        // 构造经过严格 SE(3) 刚体旋转 + 平移的副本房 r2
        let rot: [[f64; 3]; 3] = [
            [0.36, -0.48, 0.80],
            [0.80, 0.60, 0.00],
            [-0.48, 0.64, 0.60],
        ];
        let trans = [12.5, -7.3, 4.1];
        let mut r2 = r1.clone();
        r2.id = 1;
        for i in 0..r2.pos.len() {
            let p = r2.pos[i];
            r2.pos[i] = [
                rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + trans[0],
                rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + trans[1],
                rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + trans[2],
            ];
        }
        let asm = assess_se3_assembly(&r1, &r2, 1e-4);
        assert_eq!(asm.grade, AssemblyGrade::Face);
        assert!(asm.max_residual < 1e-10, "SE(3) residual too large: {}", asm.max_residual);
    }

    #[test]
    fn m_t6_zero_shot_hub_axis_generics_and_void_refusal() {
        let mut cfg = HermitCrabModelConfig::default();
        cfg.use_r0_sponge = false;
        let mut model = HermitCrabModel::new(cfg);

        // Stage 1: 层级星系（5 组，绝不提「改任/职级」）+ 水果干扰星系 -> 0-bit 冻结！
        let s1: Vec<Vec<String>> = vec![
            vec!["学徒".into(), "低于".into(), "掌柜".into()],
            vec!["见习工".into(), "低于".into(), "员工".into()],
            vec!["助理".into(), "低于".into(), "经理".into()],
            vec!["实习生".into(), "低于".into(), "主管".into()],
            vec!["士兵".into(), "低于".into(), "将军".into()],
        ];
        let s1_fruit: Vec<Vec<String>> = vec![
            vec!["苹果".into(), "甜".into(), "水果".into()],
            vec!["香蕉".into(), "香".into(), "水果".into()],
        ];
        let _ = model.learn_tokenized_batch(&s1);
        model.freeze_all_rooms();
        let _ = model.learn_tokenized_batch(&s1_fruit);
        model.freeze_all_rooms();

        // Stage 2: 只用前 2 组教改任规律（完全屏蔽 助理/经理/实习生/主管/士兵/将军！）
        let s2: Vec<Vec<String>> = vec![
            vec!["学徒".into(), "改任".into(), "掌柜".into(), "职级".into(), "提高".into()],
            vec!["见习工".into(), "改任".into(), "员工".into(), "职级".into(), "提高".into()],
            vec!["掌柜".into(), "改任".into(), "学徒".into(), "职级".into(), "降低".into()],
            vec!["员工".into(), "改任".into(), "见习工".into(), "职级".into(), "降低".into()],
            vec!["学徒".into(), "改任".into(), "见习工".into(), "职级".into(), "不变".into()],
            vec!["掌柜".into(), "改任".into(), "员工".into(), "职级".into(), "不变".into()],
        ];
        let _ = model.learn_tokenized_batch(&s2);
        model.refresh_generic_templates();
        assert!(
            !model.generic_templates.is_empty(),
            "should discover convergent generic template"
        );

        // 直接用已切词查询（模拟零样本盲考）
        let src = &model.rooms[model.generic_templates[0].source_room_id];
        let (_, up_hits) = model.generic_templates[0]
            .query_generic(src, &["助理".into(), "改任".into(), "经理".into()])
            .expect("template match");
        let (_, dn_hits) = model.generic_templates[0]
            .query_generic(src, &["经理".into(), "改任".into(), "助理".into()])
            .expect("template match");
        let (_, void_hits) = model.generic_templates[0]
            .query_generic(src, &["苹果".into(), "改任".into(), "香蕉".into()])
            .expect("template match");
        assert_eq!(up_hits.first().map(|x| x.0.as_str()), Some("提高"), "up={:?} tmpl={:?}", up_hits, model.generic_templates[0]);
        assert_eq!(dn_hits.first().map(|x| x.0.as_str()), Some("降低"), "dn={:?}", dn_hits);
        assert!(void_hits.is_empty(), "cross-galaxy 苹果改任香蕉 must be void!");
    }

    #[test]
    fn m_t7_hippocampus_guess_prune_and_open_loop_zero_write() {
        let corpus: Vec<String> = vec![
            "刘邦封韩信为齐王。".into(),
            "刘邦封张耳为赵王。".into(),
            "刘邦封彭越为梁王。".into(),
            "周宁封林青为队长。".into(),
            "韩信熟悉兵法。".into(),
            "张耳熟悉地形。".into(),
            "彭越善于游击。".into(),
        ];
        let mut model = HermitCrabModel::new(HermitCrabModelConfig::default());
        let _ = model.train_hippocampus_foundation(&corpus, &corpus, 26, 14);
        let _ = model.learn_stream_batch(&corpus[..3]);

        // 1. 残缺线索「刘邦封赵王」-> 海马体主动造句蒙出「张耳」并经 3D 星座房验真通过！
        let ans = model.infer_closed_loop("刘邦封赵王", 3, true);
        assert!(ans.phi.passed(), "guess-and-prune should close loop: {:?}", ans);
        assert_eq!(ans.drafted_sentence.as_deref(), Some("刘邦封张耳为赵王。"));
        assert!(!ans.feedback_applied_rooms.is_empty());

        // 2. 开环/未见查询「朱元璋封徐达为」-> 严格虚空拒答且 0-bit 零写入！
        let before_cks = model.rooms_checksum();
        let hippo_ck = model.hippocampus_checksum();
        let void_ans = model.infer_closed_loop("朱元璋封徐达为", 3, true);
        assert!(!void_ans.phi.passed());
        assert!(void_ans.derived_words.is_empty());
        assert!(void_ans.feedback_applied_rooms.is_empty());
        assert_eq!(model.rooms_checksum(), before_cks, "open-loop must write 0-bit!");
        assert_eq!(model.hippocampus_checksum(), hippo_ck, "hippocampus must remain 0-bit!");
    }

    #[test]
    fn m_t8_real_corpus_mini_integration_smoke() {
        let s1 = load_unique_clauses("../data/event_stories.txt")
            .into_iter()
            .take(24)
            .collect::<Vec<_>>();
        let s3: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let mut seg_all = s1.clone();
        for p in &s3 {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    seg_all.push(format!("{}。", t));
                }
            }
        }
        let mut model = HermitCrabModel::new(HermitCrabModelConfig::default());
        let _ = model.train_hippocampus_foundation(&seg_all, &seg_all, 16, 18);
        let hippo_ck = model.hippocampus_checksum();
        let _ = model.learn_stream_batch(&s1);
        model.freeze_all_rooms();
        let s1_cks = model.rooms_checksum();
        let _ = model.learn_paragraphs(&s3);

        // Stage 1 旧房严格 0-bit 不动
        for (i, &ck) in s1_cks.iter().enumerate() {
            assert_eq!(model.rooms[i].exact_checksum(), ck);
        }
        let a1 = model.infer_closed_loop("周宁封林青为", 3, false);
        let a2 = model.infer_closed_loop("学徒改任掌柜", 4, false);
        let a3 = model.infer_closed_loop("刘邦封韩信为", 3, true);
        assert!(a1.derived_words.iter().any(|w| w == "队长"), "a1={:?}", a1);
        assert_eq!(a2.drafted_sentence.as_deref(), Some("职级提高了。"), "a2={:?}", a2);
        assert!(!a3.phi.passed() && a3.derived_words.is_empty(), "holdout must be void: {:?}", a3);
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
    }

    #[test]
    fn m_t9_dual_pinned_streaming_se3_assembly_and_cross_room_inference() {
        let mut cfg = HermitCrabModelConfig::default();
        cfg.use_r0_sponge = false;
        let mut model = HermitCrabModel::new(cfg);

        // 阶段 1：房 0 学历史封官（含锚点 刘邦 / 封 / 张耳 / 为 / 赵王）并 0-bit 冻结
        let s1: Vec<Vec<String>> = vec![
            vec!["刘邦".into(), "封".into(), "韩信".into(), "为".into(), "齐王".into()],
            vec!["刘邦".into(), "封".into(), "张耳".into(), "为".into(), "赵王".into()],
        ];
        let _ = model.learn_tokenized_batch(&s1);
        model.freeze_all_rooms();
        let r0_ck = model.rooms[0].exact_checksum();

        // 阶段 2：流式新房（分享 >= 2 颗锚点星 张耳/赵王）自然继承并钉住接口坐标 -> 自动形成零误差 Edge/Face 刚体拼装！
        // 同时加入只共享 1 颗星（苹果）的水果房与科技房，验证 Point 绝不被硬拼！
        let s2: Vec<Vec<String>> = vec![
            vec!["张耳".into(), "为".into(), "赵王".into(), "熟悉".into(), "地形".into()],
            vec!["苹果".into(), "甜".into(), "水果".into()],
        ];
        let _ = model.learn_tokenized_batch(&s2);
        model.freeze_all_rooms();
        let s3: Vec<Vec<String>> = vec![
            vec!["苹果".into(), "发布".into(), "手机".into()],
        ];
        let _ = model.learn_tokenized_batch(&s3);

        // 严格 0-bit 验证：供体冻结旧房 0 未动 1 比特
        assert_eq!(model.rooms[0].exact_checksum(), r0_ck);

        // 自动局部锚点发现 SE(3) 拼装（绝非人工克隆旋转）
        let stats = model.discover_se3_assemblies(1e-4);
        assert!(
            stats.edge_count + stats.face_count >= 1,
            "streaming dual-pinned rooms should naturally form >=1 zero-error SE(3) assembly: {:?}",
            stats
        );
        assert!(
            stats.point_only_pairs >= 1,
            "1-anchor 苹果 pair should stay Point (wake-only, never welded): {:?}",
            stats
        );
        assert!(
            model
                .se3_assemblies
                .iter()
                .all(|a| a.max_residual < 1e-10 && a.shared_stars.len() >= 2),
            "all verified SE(3) assemblies must be rigid zero-drift >=2 anchors: {:?}",
            model.se3_assemblies
        );

        // 验证跨房 SE(3) 联合推理：问句前半在房 0（刘邦 封），后半跨进刚体拼装伙伴房（张耳 为 赵王 熟悉）-> 推出「地形」并记录 Se3CrossRoomBridge！
        let ans = model.infer_closed_loop("刘邦封张耳为赵王熟悉", 3, false);
        // 注：未训海马体时 tokenize_content 按单字或直接调用内部跨房接力；用词级直接验 query_se3_cross_room_next
        let _ = ans;
        let bridge = model.query_se3_cross_room_next(&[
            "刘邦".into(),
            "封".into(),
            "张耳".into(),
            "为".into(),
            "赵王".into(),
            "熟悉".into(),
        ]);
        assert!(bridge.is_some(), "SE(3) cross-room bridge should fire");
        assert_eq!(bridge.unwrap().1, "地形");

        // 只共享 1 颗星（苹果）的跨题材乱问绝不触发 SE(3) 拼装接力
        let void_bridge =
            model.query_se3_cross_room_next(&["水果".into(), "苹果".into(), "发布".into()]);
        assert!(
            void_bridge.is_none(),
            "1-anchor Point rooms must NEVER trigger SE(3) welding: {:?}",
            void_bridge
        );
    }

    #[test]
    fn m_t10_se3_invariant_3d_role_vector_and_b1_kxk_zero_shot_transfer() {
        // 1. 严格证明 GalaxyRoom3D::se3_invariant_role_vec 在任意 3D 旋转+平移下 < 1e-13 严格不变！
        let mut r1 = GalaxyRoom3D::new(0, RoomKind::ObjectiveOnly, GalaxyRoomConfig::default(), 31);
        r1.sents.push(vec!["学徒".into(), "处于".into(), "低位".into()]);
        r1.sents.push(vec!["水手".into(), "处于".into(), "低位".into()]);
        r1.sents.push(vec!["掌柜".into(), "处于".into(), "高位".into()]);
        r1.rebuild_and_fit(Some(240));

        let th = 1.17f64;
        let ph = -0.63f64;
        let rz = [[th.cos(), -th.sin(), 0.0], [th.sin(), th.cos(), 0.0], [0.0, 0.0, 1.0]];
        let rx = [[1.0, 0.0, 0.0], [0.0, ph.cos(), -ph.sin()], [0.0, ph.sin(), ph.cos()]];
        let mut rot = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    rot[i][j] += rz[i][k] * rx[k][j];
                }
            }
        }
        let trans = [-18.4, 27.9, 9.2];
        let mut r2 = r1.clone();
        for i in 0..r2.pos.len() {
            let p = r2.pos[i];
            let v = r2.vel[i];
            r2.pos[i] = [
                rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + trans[0],
                rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + trans[1],
                rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + trans[2],
            ];
            r2.vel[i] = [
                rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            ];
        }
        for w in &r1.names {
            let a = r1.se3_invariant_role_vec(w).unwrap();
            let b = r2.se3_invariant_role_vec(w).unwrap();
            let err = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            assert!(err < 1e-12, "SE(3) role vec drifted for {}: {}", w, err);
        }

        // 2. 端到端验证 B1 K×K 跨格角色泛化（含 XNOR 不变 + 跨星系苹果改任香蕉严格虚空拒答 + 0-bit 海马体）
        let base_docs: Vec<String> = vec![
            "学徒属于低位。".into(),
            "水手属于低位。".into(),
            "小兵属于低位。".into(),
            "小兵处于低位。".into(),
            "掌柜属于高位。".into(),
            "船长属于高位。".into(),
            "大将军属于高位。".into(),
            "大将军处于高位。".into(),
            "苹果属于水果。".into(),
            "香蕉属于水果。".into(),
            "学徒改任掌柜。".into(),
            "水手改任船长。".into(),
            "掌柜改任学徒。".into(),
            "船长改任水手。".into(),
            "学徒改任水手。".into(),
            "掌柜改任船长。".into(),
            "职级提高了。".into(),
            "职级降低了。".into(),
            "职级没有变。".into(),
        ];
        let transfer_train: Vec<String> = vec![
            "学徒改任掌柜。职级提高了。".into(),
            "水手改任船长。职级提高了。".into(),
            "掌柜改任学徒。职级降低了。".into(),
            "船长改任水手。职级降低了。".into(),
            "学徒改任水手。职级没有变。".into(),
            "水手改任学徒。职级没有变。".into(),
            "掌柜改任船长。职级没有变。".into(),
            "船长改任掌柜。职级没有变。".into(),
        ];
        let mut model = HermitCrabModel::new(HermitCrabModelConfig::default());
        let _ = model.train_hippocampus_foundation(&base_docs, &base_docs, 18, 18);
        let hippo_ck = model.hippocampus_checksum();
        let _ = model.learn_stream_batch(&base_docs[..10]);
        model.freeze_all_rooms();
        let _ = model.learn_paragraphs(&transfer_train);
        model.freeze_all_rooms();
        model.refresh_generic_templates();

        assert!(
            !model.b1_role_abstractions.is_empty(),
            "should auto-discover B1 KxK role abstraction rule"
        );
        let up = model.infer_closed_loop("小兵改任大将军", 4, false);
        let dn = model.infer_closed_loop("大将军改任小兵", 4, false);
        let same_lo = model.infer_closed_loop("小兵改任学徒", 4, false);
        let same_hi = model.infer_closed_loop("大将军改任掌柜", 4, false);
        let void_fruit = model.infer_closed_loop("苹果改任香蕉", 4, true);

        assert_eq!(up.drafted_sentence.as_deref(), Some("职级提高了。"), "up={:?}", up);
        assert_eq!(dn.drafted_sentence.as_deref(), Some("职级降低了。"), "dn={:?}", dn);
        assert_eq!(same_lo.drafted_sentence.as_deref(), Some("职级没有变。"), "same_lo={:?}", same_lo);
        assert_eq!(same_hi.drafted_sentence.as_deref(), Some("职级没有变。"), "same_hi={:?}", same_hi);
        assert!(
            !void_fruit.phi.passed() && void_fruit.derived_words.is_empty(),
            "cross-galaxy 苹果改任香蕉 must remain strictly void: {:?}",
            void_fruit
        );
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
    }

    #[test]
    fn m_t11_local_3x3_qk_dynamic_coordinate_move_close_and_repel() {
        // 验证用户核心原则：「平时坐标是待发态；映射到作用时，某一刻我与它挨着，另一刻我需要与它保持距离！」
        let ev_paras: Vec<String> = std::fs::read_to_string("../data/event_stories.txt")
            .expect("read event_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let mut hippo_sents = Vec::new();
        for p in &ev_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    hippo_sents.push(format!("{}。", t));
                }
            }
        }
        let mut model = HermitCrabModel::new(HermitCrabModelConfig::default());
        let _ = model.train_hippocampus_foundation(&hippo_sents, &hippo_sents, 10, 14);
        let hippo_ck = model.hippocampus_checksum();
        let _ = model.learn_paragraphs(&ev_paras);
        model.freeze_all_rooms();
        model.refresh_generic_templates();

        assert!(
            !model.local_qk_operators.is_empty(),
            "should auto-discover LocalQkOperator3D from event paragraphs"
        );
        let op = &model.local_qk_operators[0];
        assert!(op.train_f1 >= 0.90, "LocalQkOperator3D train_f1 too low: {}", op.train_f1);

        let active_texts = |q: &str| -> Vec<String> {
            let toks = model.tokenize_content(q);
            op.query_dynamic(&toks, &model.r0_sponge_vocab)
                .map(|(_, hits)| {
                    hits.into_iter()
                        .filter_map(|(cid, _, _)| {
                            model.rooms[cid]
                                .raw_sents
                                .first()
                                .map(|rs| format!("{}。", rs.concat()))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

        // 时刻 1（已经任命）：工作点挨着「仪式结束了」+「名册换了人」，与「正在进行」「取消了」保持距离！
        let m1 = active_texts("刘邦已经任命小兵韩信为大将军");
        assert!(m1.iter().any(|s| s == "仪式结束了。"), "m1={:?}", m1);
        assert!(m1.iter().any(|s| s == "名册换了人。"), "m1={:?}", m1);
        assert!(!m1.iter().any(|s| s == "仪式正在进行。" || s == "仪式取消了。"), "m1={:?}", m1);

        // 时刻 2（正在任命）：同一「任命」加「正在」动态挪动坐标点，立刻远离「仪式结束了」，挨着「仪式正在进行」+「名册还是原样」！
        let m2 = active_texts("刘邦正在任命韩信为大将军");
        assert!(m2.iter().any(|s| s == "仪式正在进行。"), "m2={:?}", m2);
        assert!(m2.iter().any(|s| s == "名册还是原样。"), "m2={:?}", m2);
        assert!(!m2.iter().any(|s| s == "仪式结束了。" || s == "名册换了人。"), "m2={:?}", m2);

        // 时刻 3（没有任命）：同一「任命」加「没有」动态掰开坐标点，挨着「仪式取消了」+「名册还是原样」！
        let m3 = active_texts("刘邦没有任命韩信为大将军");
        assert!(m3.iter().any(|s| s == "仪式取消了。"), "m3={:?}", m3);
        assert!(m3.iter().any(|s| s == "名册还是原样。"), "m3={:?}", m3);
        assert!(!m3.iter().any(|s| s == "仪式结束了。" || s == "仪式正在进行。"), "m3={:?}", m3);

        // 残缺盲考前缀「刘邦封韩信为」严格虚空拒答（绝不误触段落级后果！）
        let void_q = model.infer_closed_loop("刘邦封韩信为", 3, true);
        assert!(!void_q.phi.passed() && void_q.derived_words.is_empty(), "void_q={:?}", void_q);
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
    }

    /// M-T12：跨领域无监督原理星团结晶 + 正四面体多头 2 层 3×3 动态 Q/K 结构类比迁移 + 严格盲考虚空拒答！
    /// 仅喂入 `cross_domain_principles.jsonl` 的 32 条原始训练叙事（零原理标签、零领域标签、零硬编码词表），
    /// 验证：
    /// 1. 模型无监督结晶出跨领域原理星团并自动横向生长多个正四面体 3×3 动态 Q/K 头；
    /// 2. 在全部 8 道完全未见领域（体育/金融/医学/工程/科研/外交/农业）盲考前提上，100%（`8/8`）动态挪入对应隐藏原理星团；
    /// 3. 在 `event_holdout.txt` 与无关虚空短句上严格保持 `0` 误触发（`100%` 虚空拒答）且 `0-bit` 不动海马体与冻结房！
    #[test]
    fn m_t12_cross_domain_tetrahedral_multi_head_3x3_qk_analogy_and_void_safety() {
        let pr_raw = std::fs::read_to_string("../data/cross_domain_principles.jsonl")
            .expect("read cross_domain_principles.jsonl");
        let extract_json_str = |line: &str, key: &str| -> Option<String> {
            let pat = format!("\"{}\": \"", key);
            let p = line.find(&pat)? + pat.len();
            let rest = &line[p..];
            let e = rest.find('"')?;
            Some(rest[..e].to_string())
        };
        let mut train_texts: Vec<String> = Vec::new();
        // 仅用于测试末尾事后核分，绝不传入模型！
        let mut outcome_to_hidden_principle: FxHashMap<String, String> = FxHashMap::default();
        let mut test_items: Vec<(String, String, String)> = Vec::new();
        for line in pr_raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if line.contains("\"split\": \"train\"") {
                if let (Some(txt), Some(prin)) = (
                    extract_json_str(line, "text"),
                    extract_json_str(line, "principle"),
                ) {
                    let parts: Vec<&str> = txt
                        .split(|c| c == '，' || c == '。')
                        .map(|p| p.trim())
                        .filter(|p| !p.is_empty())
                        .collect();
                    if let Some(last) = parts.last() {
                        outcome_to_hidden_principle.insert(format!("{}。", last), prin);
                    }
                    train_texts.push(txt);
                }
            } else if line.contains("\"split\": \"test\"") {
                if let (Some(id), Some(prin), Some(prem)) = (
                    extract_json_str(line, "id"),
                    extract_json_str(line, "principle"),
                    extract_json_str(line, "premise"),
                ) {
                    test_items.push((id, prin, prem));
                }
            }
        }

        let mut hippo_corpus = Vec::new();
        for p in &train_texts {
            for part in p.split(|c| c == '。' || c == '，') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }
        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut model = HermitCrabModel::new(cfg);
        model.train_hippocampus_foundation(&hippo_corpus, &hippo_corpus, 4, 8);
        let hippo_ck = model.hippocampus_checksum();

        let _ = model.learn_paragraphs(&train_texts);
        model.freeze_all_rooms();
        let frozen_ck = model.rooms_checksum();
        model.refresh_generic_templates();

        let galaxy = model
            .cross_domain_galaxy
            .as_ref()
            .expect("should unsupervisedly crystallize cross-domain principle galaxy");
        assert!(
            galaxy.constellations.len() >= 6 && galaxy.heads.len() >= 2,
            "constellations={} heads={}",
            galaxy.constellations.len(),
            galaxy.heads.len()
        );

        // 1. 全部 8 道未见领域盲考必须 100% 精准命中隐藏原理星团！
        let mut exact_principle_hits = 0usize;
        for (id, hidden_prin, prem) in &test_items {
            let ans = model.infer_closed_loop(prem, 4, true);
            assert!(
                ans.used_cross_domain_analogy && ans.phi.passed(),
                "{} missed analogy: {:?}",
                id,
                ans.drafted_sentence
            );
            let cid = ans.analogy_constellation_id.expect("cid");
            let cl = &model.cross_domain_galaxy.as_ref().unwrap().constellations[cid];
            let mut prin_votes: FxHashMap<&str, usize> = FxHashMap::default();
            for &si in &cl.story_indices {
                let out_raw = &model.cross_domain_galaxy.as_ref().unwrap().stories[si].outcome_raw;
                if let Some(p) = outcome_to_hidden_principle.get(out_raw) {
                    *prin_votes.entry(p.as_str()).or_insert(0) += 1;
                }
            }
            let maj_prin = prin_votes
                .into_iter()
                .max_by_key(|x| x.1)
                .map(|x| x.0)
                .unwrap_or("");
            assert_eq!(
                maj_prin, hidden_prin.as_str(),
                "{} mapped to wrong constellation G{} (got {} vs exp {})",
                id, cid, maj_prin, hidden_prin
            );
            exact_principle_hits += 1;
        }
        assert_eq!(exact_principle_hits, test_items.len());

        // 2. 严格虚空拒答：30 条 event_holdout + 陌生虚空短句必须 0 误触发，且冻结房 & 海马体 0-bit 不动！
        let hold_ev = load_lead_clauses("../data/event_holdout.txt");
        for h in &hold_ev {
            let ans = model.infer_closed_loop(h, 3, true);
            assert!(
                !ans.used_cross_domain_analogy && ans.derived_words.is_empty(),
                "false analogy fire on holdout: {} -> {:?}",
                h,
                ans.drafted_sentence
            );
        }
        for vq in ["苹果改任香蕉", "小鸟飞到圆池边", "刘邦封韩信为"] {
            let ans = model.infer_closed_loop(vq, 3, true);
            assert!(
                !ans.used_cross_domain_analogy && ans.derived_words.is_empty(),
                "false analogy fire on void: {} -> {:?}",
                vq,
                ans.drafted_sentence
            );
        }
        assert_eq!(model.rooms_checksum(), frozen_ck);
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
    }

    /// M-T13：完整「关系定位关键词 → 海马体造句顺手蒙答案 → 新词反代入关系层多引擎验真 → 错词拉黑重造」闭环！
    /// 覆盖全部 4 条非单房死记验真通道：
    /// 1. B1 角色矩阵反代入验真（给定残缺词 `[小兵, 改任]` + 目标 `职级提高了` → 海马体蒙出低位词被 B1 拉黑重造 → 最终蒙出高位词闭环通过！）；
    /// 2. 房内多头 `3×3` 动态 Q/K 反代入验真（给定残缺词 + 目标 `仪式取消了` → 蒙错修饰词被 3×3 Q/K 拉黑重造 → 蒙出 `没有` 闭环通过！）；
    /// 3. `SE(3)` 刚体拼装联合空间验真（横跨两间拼装房的组合句不再被单房查表误杀！）；
    /// 4. Tier 3 跨领域类比造句循环（医学前提 `血管堵塞→支架撑开通道` 经海马体造句 + 反代入原理星团验真、自动拉黑旧领域串台词、0-bit 不动海马体与冻结房！）。
    #[test]
    fn m_t13_hippocampus_guess_and_relation_substitute_verify_loop_across_b1_qk_se3_and_analogy() {
        // --- Part A & B: B1 角色矩阵 + 多头 3×3 Q/K 反代入验真闭环（使用仓库真实语料，零手写特例！） ---
        let base_sents = load_unique_clauses("../data/self_explanation.txt");
        let tr_paras: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let ev_paras: Vec<String> = std::fs::read_to_string("../data/event_stories.txt")
            .expect("read event_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();

        let mut hippo_corpus = base_sents.clone();
        for p in &tr_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 3 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }
        for p in &ev_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 3 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }
        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut model = HermitCrabModel::new(cfg);
        model.train_hippocampus_foundation(&hippo_corpus, &hippo_corpus, 8, 12);

        let _ = model.learn_stream_batch(&base_sents);
        model.freeze_all_rooms();
        let _ = model.learn_paragraphs(&tr_paras);
        model.freeze_all_rooms();
        let _ = model.learn_paragraphs(&ev_paras);
        model.freeze_all_rooms();
        model.refresh_generic_templates();
        let hippo_ck = model.hippocampus_checksum();
        let rooms_ck = model.rooms_checksum();

        // 找到「职级提高了。」的专属叶房 ID
        let up_rid = model
            .rooms
            .iter()
            .find(|r| {
                r.kind == RoomKind::ObjectiveOnly
                    && r.raw_sents
                        .first()
                        .map(|s| s.concat() == "职级提高了")
                        .unwrap_or(false)
            })
            .expect("up room")
            .id;

        // Part A: 给出残缺词 ["小兵", "改任"] + 目标「职级提高了。」（限定「小兵」在前！）
        // 即使海马体首轮蒙出低位词（如学徒/见习工/水手），B1 跨格验真会立刻判定不对、拉黑重造，直到蒙出高位词（掌柜/厂长/船长/大将军）通过！
        let seed_a: Vec<String> = vec!["小兵", "改任"].into_iter().map(String::from).collect();
        let res_a = model.draft_and_verify_with_goal(
            &seed_a,
            Some(up_rid),
            &[("小兵".to_string(), "改任".to_string())],
            10,
        );
        assert_eq!(
            res_a.verified_by,
            Some(SubstituteVerifyKind::B1RoleAbstraction),
            "Part A failed: {:?}",
            res_a
        );
        let draft_a = res_a.drafted_sentence.as_deref().unwrap_or("");
        assert!(
            draft_a.contains("小兵")
                && (draft_a.contains("掌柜")
                    || draft_a.contains("厂长")
                    || draft_a.contains("船长")
                    || draft_a.contains("大将军")),
            "Part A expected high-rank completion, got {:?}",
            res_a
        );

        // Part B: 给出目标「仪式取消了。」+ 残缺事件词 ["周宁", "任命", "林青", "队长"]（缺「没有」！）
        // 海马体若先蒙出「正在/已经/准备」，多头 3×3 动态 Q/K 会立刻判错并拉黑重造，直到蒙出「没有」闭环成立！
        let cancel_rid = model
            .rooms
            .iter()
            .find(|r| {
                r.kind == RoomKind::ObjectiveOnly
                    && r.raw_sents
                        .first()
                        .map(|s| s.concat() == "仪式取消了")
                        .unwrap_or(false)
            })
            .expect("cancel room")
            .id;
        let seed_b: Vec<String> = vec!["周宁", "任命", "林青", "队长"]
            .into_iter()
            .map(String::from)
            .collect();
        let hints_b = vec![
            ("周宁".to_string(), "任命".to_string()),
            ("任命".to_string(), "林青".to_string()),
            ("林青".to_string(), "队长".to_string()),
        ];
        let res_b = model.draft_and_verify_with_goal(&seed_b, Some(cancel_rid), &hints_b, 24);
        assert_eq!(
            res_b.verified_by,
            Some(SubstituteVerifyKind::LocalQk3x3),
            "Part B failed: {:?}",
            res_b
        );
        assert!(
            !res_b.rejected_guesses.is_empty(),
            "Part B expected wrong guesses rejected before hitting '没有': {:?}",
            res_b
        );
        assert!(
            res_b
                .drafted_sentence
                .as_deref()
                .unwrap_or("")
                .contains("没有"),
            "Part B expected '没有' modifier, got {:?}",
            res_b
        );
        assert_eq!(model.hippocampus_checksum(), hippo_ck);
        assert_eq!(model.rooms_checksum(), rooms_ck);

        // --- Part C: SE(3) 跨房刚体拼装联合空间验真（Path V2） ---
        let mut cfg_c = HermitCrabModelConfig::default();
        cfg_c.seed = 31;
        let mut mc = HermitCrabModel::new(cfg_c);
        let se3_s1 = vec!["甲队", "经", "桥头", "渡河", "入城"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        let se3_s2 = vec!["桥头", "渡河", "入城", "大捷"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        let _ = mc.learn_tokenized_batch(&[se3_s1]);
        mc.freeze_all_rooms();
        let _ = mc.learn_tokenized_batch(&[se3_s2]);
        mc.freeze_all_rooms();
        let se3_st = mc.discover_se3_assemblies(1e-4);
        assert!(
            se3_st.edge_count + se3_st.face_count >= 1,
            "Part C expected SE(3) assembly: {:?}",
            se3_st
        );
        let cross_toks: Vec<String> = vec!["甲队", "经", "桥头", "渡河", "入城", "大捷"]
            .into_iter()
            .map(String::from)
            .collect();
        let ver_c = mc.verify_draft_in_relation_layer(
            "甲队经桥头渡河入城大捷。",
            &cross_toks,
            &["大捷".to_string()],
            None,
            None,
        );
        assert!(
            matches!(ver_c, Ok((_, _, _, SubstituteVerifyKind::Se3AssembledSpace))),
            "Part C expected Se3AssembledSpace verification, got {:?}",
            ver_c
        );

        // --- Part D: Tier 3 跨领域类比正式走海马体造句 + 反代入拉黑旧领域串台词闭环 ---
        let pr_raw = std::fs::read_to_string("../data/cross_domain_principles.jsonl")
            .expect("read cross_domain_principles.jsonl");
        let extract_json_str = |line: &str, key: &str| -> Option<String> {
            let pat = format!("\"{}\": \"", key);
            let p = line.find(&pat)? + pat.len();
            let rest = &line[p..];
            let e = rest.find('"')?;
            Some(rest[..e].to_string())
        };
        let mut pr_trains = Vec::new();
        for line in pr_raw.lines() {
            if line.contains("\"split\": \"train\"") {
                if let Some(txt) = extract_json_str(line, "text") {
                    pr_trains.push(txt);
                }
            }
        }
        let mut pr_hippo = Vec::new();
        for p in &pr_trains {
            for part in p.split(|c| c == '。' || c == '，') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    pr_hippo.push(format!("{}。", t));
                }
            }
        }
        let mut cfg_d = HermitCrabModelConfig::default();
        cfg_d.seed = 31;
        let mut md = HermitCrabModel::new(cfg_d);
        md.train_hippocampus_foundation(&pr_hippo, &pr_hippo, 4, 8);
        let h_ck_d = md.hippocampus_checksum();
        let _ = md.learn_paragraphs(&pr_trains);
        md.freeze_all_rooms();
        let r_ck_d = md.rooms_checksum();
        md.refresh_generic_templates();

        let med_ans = md.infer_closed_loop(
            "患者血管局部狭窄堵塞供血不足胸闷危急，医生精准定位阻塞点植入支架撑开通道，",
            4,
            true,
        );
        assert!(med_ans.used_cross_domain_analogy && med_ans.phi.passed());
        assert!(med_ans.draft_rounds >= 1, "expected Hippocampus draft loop");
        assert!(
            med_ans
                .trace
                .hops
                .iter()
                .any(|h| h.kind == HopKind::HippocampusDraftVerify),
            "expected HippocampusDraftVerify in trace: {:?}",
            med_ans.trace.summary()
        );
        let med_draft = med_ans.drafted_sentence.as_deref().unwrap_or("");
        // 绝不得携带旧领域独有串台实体（如 瓶颈锁 / 河道 / 产线 / 航运）！
        for foreign in ["瓶颈锁", "河道", "产线", "航运", "水患"] {
            assert!(
                !med_draft.contains(foreign),
                "Part D leaked foreign domain token '{}' in draft={:?}",
                foreign,
                med_draft
            );
        }
        assert_eq!(md.hippocampus_checksum(), h_ck_d);
        assert_eq!(md.rooms_checksum(), r_ck_d);
    }

    /// M-T14：主动找关系双通道验证（「SE(3) 拼装联合空间重新拉扯发现新跨房关系」+「B1 已知推未知自动发现潜伏同构桥 `提拔 -> 任命`」）！
    /// 零硬编码同义词表、零人工标签、严格对照反义词 `贬` 与无底子陌生词 `打发`、全程 0-bit 不动冻结旧房与海马体！
    #[test]
    fn m_t14_active_relation_discovery_se3_joint_pull_and_b1_latent_role_bridge() {
        // --- Part A: SE(3) 刚体拼装联合空间重新拉扯 -> 主动发现从未共现的新跨房关系「甲队 -> 大捷」 ---
        let mut cfg_a = HermitCrabModelConfig::default();
        cfg_a.seed = 31;
        let mut ma = HermitCrabModel::new(cfg_a);
        let _ = ma.learn_tokenized_batch(&[vec![
            "甲队".to_string(),
            "经".to_string(),
            "桥头".to_string(),
            "渡河".to_string(),
            "入城".to_string(),
        ]]);
        ma.freeze_all_rooms();
        let _ = ma.learn_tokenized_batch(&[vec![
            "桥头".to_string(),
            "渡河".to_string(),
            "入城".to_string(),
            "大捷".to_string(),
        ]]);
        ma.freeze_all_rooms();
        // 单锚点对照（Point 绝不得拼装或产生联合关系！）
        let _ = ma.learn_tokenized_batch(&[vec![
            "苹果".to_string(),
            "是".to_string(),
            "水果".to_string(),
        ]]);
        ma.freeze_all_rooms();
        let _ = ma.learn_tokenized_batch(&[vec![
            "苹果".to_string(),
            "出产".to_string(),
            "手机".to_string(),
        ]]);
        ma.freeze_all_rooms();

        let ck_a = ma.rooms_checksum();
        let st_a = ma.discover_se3_assemblies(1e-4);
        assert!(
            st_a.edge_count + st_a.face_count >= 1,
            "Part A expected Face/Edge assembly: {:?}",
            st_a
        );
        // 必须主动发现「甲队 -> 大捷」且联合拉扯确实拉近了距离，同时绝不为单锚点「苹果」造假桥！
        let found = ma
            .assembled_joint_relations
            .iter()
            .find(|r| r.from_star == "甲队" && r.to_star == "大捷")
            .expect("Part A expected active discovery 甲队 -> 大捷");
        assert!(
            found.pulled_dist < found.initial_dist && found.dipole_align >= 0.25,
            "expected genuine 3D pull closer: {:?}",
            found
        );
        assert!(
            !ma.assembled_joint_relations
                .iter()
                .any(|r| r.from_star == "水果" || r.to_star == "手机"),
            "Point-only pair must NEVER produce joint relation: {:?}",
            ma.assembled_joint_relations
        );
        // 闭环推理走 AssembledJointDiscovery（问句「甲队，入城」跳过中间桥词，直接借联合空间新发现关系推出「大捷」！），且冻结房 0-bit 不动！
        let ans_a = ma.infer_closed_loop("甲队，入城", 3, true);
        assert!(
            ans_a.derived_words.iter().any(|w| w == "大捷")
                && ans_a
                    .trace
                    .hops
                    .iter()
                    .any(|h| h.kind == HopKind::AssembledJointDiscovery),
            "Part A direct jump failed: {:?}",
            ans_a
        );
        assert_eq!(ma.rooms_checksum(), ck_a);

        // --- Part B: B1 已知推未知 -> 跨房自动发现潜伏同构桥「提拔 -> 任命」，解锁 Tier 2 Q6 双后果且严拒反义词「贬」与陌生词「打发」！ ---
        let ev_paras: Vec<String> = std::fs::read_to_string("../data/event_stories.txt")
            .expect("read event_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let se_all = load_unique_clauses("../data/self_explanation.txt");
        // 独立背景底子房（绝不出现「仪式」或「名册」，仅提供「提拔/任命 -> 职级提高了」与反义对照「贬 -> 职级降低了」，主被动自然均衡！）
        let bg_paras: Vec<String> = vec![
            "王五被任命为掌柜。职级提高了。",
            "老赵任命孙七为厂长。职级提高了。",
            "李四被提拔为掌柜。职级提高了。",
            "老赵提拔赵六为厂长。职级提高了。",
            "陈平被提拔为船长。职级提高了。",
            "张三被贬为学徒。职级降低了。",
            "老赵贬钱八为水手。职级降低了。",
            "周明被贬为学徒。职级降低了。",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let mut hippo_corpus = se_all.clone();
        for p in ev_paras.iter().chain(bg_paras.iter()) {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 3 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }
        let mut cfg_b = HermitCrabModelConfig::default();
        cfg_b.seed = 31;
        let mut mb = HermitCrabModel::new(cfg_b);
        mb.train_hippocampus_foundation(&hippo_corpus, &hippo_corpus, 8, 12);
        let h_ck_b = mb.hippocampus_checksum();

        let _ = mb.learn_paragraphs(&ev_paras);
        mb.freeze_all_rooms();
        let _ = mb.learn_stream_batch(&se_all);
        mb.freeze_all_rooms();
        let _ = mb.learn_paragraphs(&bg_paras);
        mb.freeze_all_rooms();
        let r_ck_b = mb.rooms_checksum();
        mb.refresh_generic_templates();

        // 1. 验证 B1 自动发现了 `提拔 -> 任命`（绝不把反义词 `贬` 或人名/职称桥到 `任命`！）
        assert!(
            mb.b1_latent_bridges
                .iter()
                .any(|b| b.source_word == "提拔" && b.target_word == "任命"),
            "Part B expected B1 latent bridge 提拔 -> 任命, got {:?}",
            mb.b1_latent_bridges
        );
        assert!(
            !mb.b1_latent_bridges
                .iter()
                .any(|b| b.source_word == "贬" || b.source_word == "王五" || b.source_word == "掌柜"),
            "Part B must NOT bridge antonym/entity: {:?}",
            mb.b1_latent_bridges
        );

        // 2. 用从未见过「提拔+仪式」的盲考题「韩信被刘邦提拔为队长」验证双后果全亮！
        let q_toks = mb.tokenize_content("韩信被刘邦提拔为队长");
        let mut active_conseqs = Vec::new();
        let mut used_bridge = false;
        for op in &mb.local_qk_operators {
            if let Some((_, hits, brs)) =
                op.query_dynamic_with_bridges(&q_toks, &mb.r0_sponge_vocab, &mb.b1_latent_bridges)
            {
                if !brs.is_empty() {
                    used_bridge = true;
                }
                for (cid, _, _) in hits {
                    if let Some(rs) = mb.rooms[cid].raw_sents.first() {
                        active_conseqs.push(format!("{}。", rs.concat()));
                    }
                }
            }
        }
        assert!(
            used_bridge,
            "expected B1LatentRoleBridge to fire on 提拔; q_toks={:?}, bridges={:?}",
            q_toks, mb.b1_latent_bridges
        );
        assert!(
            active_conseqs.iter().any(|s| s == "仪式结束了。")
                && !active_conseqs
                    .iter()
                    .any(|s| s == "仪式取消了。" || s == "名册还是原样。"),
            "expected 仪式结束了 without false negative consequences on 提拔 via B1 bridge, got {:?}",
            active_conseqs
        );
        let ans_b = mb.infer_closed_loop("韩信被刘邦提拔为队长", 4, true);
        assert!(
            ans_b
                .trace
                .hops
                .iter()
                .any(|h| h.kind == HopKind::B1LatentRoleBridge),
            "expected B1LatentRoleBridge in DescentTrace: {:?}",
            ans_b.trace.summary()
        );

        // 3. 反义词对照（贬）与无底子陌生词对照（打发）：绝不得误亮「仪式结束了。」！
        for ctrl in ["韩信被刘邦贬为队长", "韩信被刘邦打发为队长"] {
            let ctoks = mb.tokenize_content(ctrl);
            let mut c_hit_ceremony = false;
            for op in &mb.local_qk_operators {
                if let Some((_, hits, _)) = op.query_dynamic_with_bridges(
                    &ctoks,
                    &mb.r0_sponge_vocab,
                    &mb.b1_latent_bridges,
                ) {
                    for (cid, _, _) in hits {
                        if mb.rooms[cid]
                            .raw_sents
                            .first()
                            .map(|rs| rs.concat() == "仪式结束了")
                            .unwrap_or(false)
                        {
                            c_hit_ceremony = true;
                        }
                    }
                }
            }
            assert!(
                !c_hit_ceremony,
                "control '{}' (toks={:?}, bridges={:?}) must NOT fire 仪式结束了!",
                ctrl, ctoks, mb.b1_latent_bridges
            );
        }
        assert_eq!(mb.hippocampus_checksum(), h_ck_b);
        assert_eq!(mb.rooms_checksum(), r_ck_b);
    }

    /// M-T15（第三十四轮）：3 房及以上 `SE(3)` 链式刚体统一展开与多房联合 3D 力学拉扯（“三生万物”）：
    /// 1. 4 房流式接力链 `A -> B -> C -> D`（`A ∩ C = ∅, A ∩ D = ∅, B ∩ D = ∅`，非相邻房零共享词！）自动展开到同一临时 3D 空间，
    ///    经 40 步多房联合力学拉扯主动发现跨 3 房关系 `甲队 -> 升官` 与跨 4 房关系 `甲队 -> 封侯`；
    /// 2. 闭环推理按最小覆盖链精准作答：`甲队，入城` -> `大捷`（2 房）、`甲队，封赏` -> `升官`（3 房）、`甲队，建府` -> `封侯`（4 房）；
    /// 3. 单锚点 `Point` 陷阱房 E（仅共享 `升官` 1 词：`升官 -> 采购 -> 苹果`）严格不拼装、零假桥、问 `甲队，采购` 严格虚空拒答；
    /// 4. 闭环刚体一致性守卫验证：注入一条扭曲的非树环边 `(A, C)` 时自动拦截扭曲边，不污染 3 房统一 3D 坐标系；原冻结房严格 0-bit 不动！
    #[test]
    fn m_t15_multihop_3plus_room_se3_chain_unfolding_and_active_pull() {
        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut m = HermitCrabModel::new(cfg);

        // Room A: 甲队 -> 渡河 -> 破门
        let _ = m.learn_tokenized_batch(&[vec![
            "甲队".to_string(),
            "渡河".to_string(),
            "破门".to_string(),
        ]]);
        m.freeze_all_rooms();
        // Room B: 渡河 -> 破门 -> 入城 -> 大捷（与 A 共享 2 锚点，自动双侧钉住）
        let _ = m.learn_tokenized_batch(&[vec![
            "渡河".to_string(),
            "破门".to_string(),
            "入城".to_string(),
            "大捷".to_string(),
        ]]);
        m.freeze_all_rooms();
        // Room C: 入城 -> 大捷 -> 封赏 -> 升官（与 B 共享 2 锚点，与 A 零共享词！）
        let _ = m.learn_tokenized_batch(&[vec![
            "入城".to_string(),
            "大捷".to_string(),
            "封赏".to_string(),
            "升官".to_string(),
        ]]);
        m.freeze_all_rooms();
        // Room D: 封赏 -> 升官 -> 建府 -> 封侯（与 C 共享 2 锚点，与 A/B 均零共享词！）
        let _ = m.learn_tokenized_batch(&[vec![
            "封赏".to_string(),
            "升官".to_string(),
            "建府".to_string(),
            "封侯".to_string(),
        ]]);
        m.freeze_all_rooms();
        // Room E (单锚点 Point 陷阱): 仅共享 1 词「升官」，绝不得接入刚体链！
        let _ = m.learn_tokenized_batch(&[vec![
            "升官".to_string(),
            "采购".to_string(),
            "苹果".to_string(),
        ]]);
        m.freeze_all_rooms();

        let ck = m.rooms_checksum();
        let st = m.discover_se3_assemblies(1e-4);
        assert!(
            st.edge_count + st.face_count >= 3,
            "expected >= 3 Edge/Face rigid links across A-B-C-D, got {:?}",
            st
        );

        // 1. 验证跨 3 房（甲队 -> 升官）与跨 4 房（甲队 -> 封侯）全部由统一 3D 联合拉扯主动发现！
        let rel3 = m
            .assembled_joint_relations
            .iter()
            .find(|r| r.from_star == "甲队" && r.to_star == "升官")
            .cloned()
            .expect("expected 3-room active discovery 甲队 -> 升官");
        assert_eq!(rel3.room_path.len(), 3, "expected 3-room path: {:?}", rel3);
        assert!(
            rel3.pulled_dist < rel3.initial_dist && rel3.dipole_align >= 0.25,
            "expected genuine 3-room 3D pull: {:?}",
            rel3
        );

        let rel4 = m
            .assembled_joint_relations
            .iter()
            .find(|r| r.from_star == "甲队" && r.to_star == "封侯")
            .cloned()
            .expect("expected 4-room active discovery 甲队 -> 封侯");
        assert_eq!(rel4.room_path.len(), 4, "expected 4-room path: {:?}", rel4);
        assert!(
            rel4.pulled_dist < rel4.initial_dist && rel4.dipole_align >= 0.25,
            "expected genuine 4-room 3D pull: {:?}",
            rel4
        );

        // 2. 单锚点 Point 陷阱房 E 绝不得混入任何联合拉扯关系！
        assert!(
            !m.assembled_joint_relations
                .iter()
                .any(|r| r.to_star == "苹果" || r.to_star == "采购"),
            "Point-only trap room E must NEVER leak into multi-room joint pull: {:?}",
            m.assembled_joint_relations
        );

        // 3. 闭环推理按最小覆盖链精准作答（2 房 / 3 房 / 4 房），且越界进 Point 房严格虚空拒答！
        let ans2 = m.infer_closed_loop("甲队，入城", 3, true);
        assert!(
            ans2.derived_words.iter().any(|w| w == "大捷")
                && ans2
                    .trace
                    .hops
                    .iter()
                    .any(|h| h.kind == HopKind::AssembledJointDiscovery),
            "2-room query failed: {:?}",
            ans2
        );
        let ans3 = m.infer_closed_loop("甲队，封赏", 3, true);
        assert!(
            ans3.derived_words.iter().any(|w| w == "升官")
                && ans3
                    .trace
                    .hops
                    .iter()
                    .any(|h| h.kind == HopKind::AssembledJointDiscovery
                        && h.from_star.contains("3rooms")),
            "3-room query failed: {:?}",
            ans3
        );
        let ans4 = m.infer_closed_loop("甲队，建府", 3, true);
        assert!(
            ans4.derived_words.iter().any(|w| w == "封侯")
                && ans4
                    .trace
                    .hops
                    .iter()
                    .any(|h| h.kind == HopKind::AssembledJointDiscovery
                        && h.from_star.contains("4rooms")),
            "4-room query failed: {:?}",
            ans4
        );
        let ans_trap = m.infer_closed_loop("甲队，采购", 3, true);
        assert!(
            ans_trap.derived_words.is_empty() && ans_trap.drafted_sentence.is_none(),
            "Point trap query must return void refusal, got {:?}",
            ans_trap
        );

        // 4. 闭环刚体一致性守卫测试：人为给 A-C 注入一条严重扭曲平移的非树假环边，确认被拦截且不破坏 3/4 房真链！
        let mut warped_asms = m.se3_assemblies.clone();
        warped_asms.push(Se3AssemblyReport {
            room_a: rel3.room_path[0],
            room_b: rel3.room_path[2],
            shared_stars: vec!["渡河".to_string(), "破门".to_string()],
            grade: AssemblyGrade::Edge,
            max_residual: 0.0,
            transform_b_to_a: Some(crate::hermitcrab_model::assembly::Se3Transform {
                rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                trans: [50.0, 0.0, 0.0],
            }),
        });
        let guarded = discover_multihop_joint_space_relations(
            &m.rooms,
            &warped_asms,
            &m.r0_sponge_vocab,
            4,
            0.05,
        );
        assert!(
            guarded
                .iter()
                .any(|r| r.from_star == "甲队" && r.to_star == "升官" && r.room_path.len() == 3)
                && guarded
                    .iter()
                    .any(|r| r.from_star == "甲队" && r.to_star == "封侯" && r.room_path.len() == 4),
            "loop-closure guard should reject warped cycle edge while preserving rigid chain: {:?}",
            guarded
        );

        // 原冻结房全程 0-bit 不动！
        assert_eq!(m.rooms_checksum(), ck);
    }

    /// M-T16（第三十六轮）：用自身推理逻辑「反推分词」与「留一裁决是否虚词」（零硬编码百分比阈值！）：
    /// - Part A（推理逻辑反推分词）：给定歧义串「南京市长江大桥」（主切分若错切为「南京/市长/江大桥」或碎字），
    ///   海马体提出不确定边界候选切分，关系层用自身 3D 星座推理逻辑自动选出能点亮闭环的 `["南京市","长江大桥"]` 并推出 `"宏伟"`；
    ///   同时未见盲考串「火星市银河大桥」全部候选切分均落入虚空（100% 虚空拒答）；
    /// - Part B（推理逻辑留一裁决是否虚词）：直接跑 `eval_word_inference_redundancy`——
    ///   ① 惰性虚词「的」在多房中拿掉后 3D 推理结果零变化且零矛盾（`collisions == 0 && redundant > essential`）；
    ///   ② 极性开关「不」（小明开心笑 vs 小明不开心哭）拿掉后立刻引发因果矛盾（`collisions > 0`），自动保住绝不误杀；
    ///   ③ 核心实词「大将军」本身为预测目标（`essential > redundant`），自动保住！
    #[test]
    fn m_t16_inference_driven_segmentation_and_loo_filler_verdict() {
        // --- Part A: 推理逻辑反推分词（歧义消解 + 虚空安全） ---
        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut m = HermitCrabModel::new(cfg);
        let seg_corpus: Vec<String> = vec![
            "南京市长视察工地。",
            "南京市长发表讲话。",
            "南京市长江大桥宏伟。",
            "江大桥来到南京。",
            "长江大桥跨越江面。",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        m.train_hippocampus_foundation(&seg_corpus, &seg_corpus, 6, 8);
        // 关系房学习真实结构「南京市 / 长江大桥 / 宏伟」
        let _ = m.learn_tokenized_batch(&[vec![
            "南京市".to_string(),
            "长江大桥".to_string(),
            "宏伟".to_string(),
        ]]);
        m.freeze_all_rooms();

        // 即使主切分在「南京市|长|江大桥」处切偏，候选切分经关系层 3D 推理逻辑自动锁定 `["南京市","长江大桥"]` -> `"宏伟"`！
        let ans_ambig = m.infer_closed_loop("南京市长江大桥", 3, false);
        assert!(
            ans_ambig.derived_words.iter().any(|w| w == "宏伟")
                && ans_ambig.query_tokens == vec!["南京市".to_string(), "长江大桥".to_string()],
            "Part A expected inference-driven segmentation to select [南京市, 长江大桥] -> 宏伟, got toks={:?} derived={:?}",
            ans_ambig.query_tokens,
            ans_ambig.derived_words
        );
        // 未见盲考串：全部候选切分均落入虚空，严格零误触！
        let ans_void = m.infer_closed_loop("火星市银河大桥", 3, false);
        assert!(
            ans_void.derived_words.is_empty() && ans_void.drafted_sentence.is_none(),
            "Part A unseen query must remain void across all seg candidates: {:?}",
            ans_void
        );

        // --- Part B: 推理逻辑留一消融裁决是否虚词（零硬编码百分比！） ---
        let mut cfg_b = HermitCrabModelConfig::default();
        cfg_b.seed = 31;
        cfg_b.use_r0_sponge = false;
        let mut mb = HermitCrabModel::new(cfg_b);

        // 多房含惰性虚词「的」，拿掉「的」后 3D 推理仍精准预测同一尾词且零矛盾
        let inert_sents = vec![
            vec!["湖面", "的", "冰层", "变薄"],
            vec!["山顶", "的", "积雪", "融化"],
            vec!["夜空", "的", "星星", "闪烁"],
            vec!["秋日", "的", "枫叶", "飘落"],
            vec!["港口", "的", "巨轮", "启航"],
        ];
        for s in inert_sents {
            let v: Vec<String> = s.into_iter().map(String::from).collect();
            let _ = mb.learn_tokenized_batch(&[v]);
            mb.freeze_all_rooms();
        }
        // 含极性开关「不」的正反对立房：拿掉「不」立刻引发因果矛盾（笑 vs 哭）！
        let _ = mb.learn_tokenized_batch(&[
            vec!["小明".into(), "开心".into(), "笑".into()],
            vec!["小明".into(), "不".into(), "开心".into(), "哭".into()],
        ]);
        mb.freeze_all_rooms();
        // 含核心目标实词「大将军」的封官房
        let _ = mb.learn_tokenized_batch(&[
            vec!["刘邦".into(), "封".into(), "韩信".into(), "大将军".into()],
            vec!["周宁".into(), "封".into(), "林青".into(), "大将军".into()],
        ]);
        mb.freeze_all_rooms();

        let (ess_de, red_de, col_de) = mb.eval_word_inference_redundancy("的", 64);
        let (ess_bu, _red_bu, col_bu) = mb.eval_word_inference_redundancy("不", 64);
        let (ess_gen, red_gen, _col_gen) = mb.eval_word_inference_redundancy("大将军", 64);

        assert!(
            col_de == 0 && red_de > ess_de,
            "inert filler 的 should be causally redundant by inference LOO: ess={} red={} col={}",
            ess_de, red_de, col_de
        );
        assert!(
            col_bu > 0 && ess_bu > 0,
            "polarity switch 不 must trigger causal collision when removed: ess={} col={}",
            ess_bu, col_bu
        );
        assert!(
            ess_gen > red_gen,
            "core content target 大将军 must be causally essential: ess={} red={}",
            ess_gen, red_gen
        );
    }

    /// 正式串联模型整体训练与留出盲测基准（全量 96 段 event_stories + 全量 137 句 self_explanation + 全量 16 段 transfer_stories，
    /// 严格留出 30 段 event_holdout.txt + 10 题端到端闭环探针，3 随机种子 31 / 57 / 101）。
    #[test]
    #[ignore]
    fn hermitcrab_model_full_real_corpus_training_benchmark() {
        let s1_all = load_unique_clauses("../data/event_stories.txt");
        let s2_all = load_unique_clauses("../data/self_explanation.txt");
        let s3_paras: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let holdout_leads = load_lead_clauses("../data/event_holdout.txt");

        let mut hippo_base = Vec::new();
        hippo_base.extend(s1_all.iter().cloned());
        hippo_base.extend(s2_all.iter().cloned());
        let mut seg_all = hippo_base.clone();
        for p in &s3_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    seg_all.push(format!("{}。", t));
                }
            }
        }

        println!("=============================================================================");
        println!(
            "[HERMITCRAB FORMAL MODEL FULL TRAINING] S1_all={} S2_all={} S3_paras={} Holdout={} (3 seeds)",
            s1_all.len(),
            s2_all.len(),
            s3_paras.len(),
            holdout_leads.len()
        );
        println!("=============================================================================");

        let probes: Vec<(&str, &str)> = vec![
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

        for &seed in &[31u64, 57, 101] {
            let mut cfg = HermitCrabModelConfig::default();
            cfg.seed = seed;
            let mut model = HermitCrabModel::new(cfg);

            // 阶段 0：独立先训 64 维海马体地基
            let t_h = std::time::Instant::now();
            let hrep = model.train_hippocampus_foundation(&hippo_base, &seg_all, 14, 24);
            for p in &s3_paras {
                for part in p.split('。') {
                    let t = part.trim();
                    if t.chars().count() >= 4 {
                        model.hippocampus.memorize_new_sentence(&format!("{}。", t));
                    }
                }
            }
            let h_ms = t_h.elapsed().as_millis();
            let hippo_ck = model.hippocampus_checksum();

            // 阶段 1 -> 2 -> 3：分阶段流式建 3D 星座房群（每阶段训完即 0-bit 冻结！）
            let t_r = std::time::Instant::now();
            let r1 = model.learn_stream_batch(&s1_all);
            model.freeze_all_rooms();
            let s1_cks = model.rooms_checksum();

            let r2 = model.learn_stream_batch(&s2_all);
            let s1_mut_after_s2 = s1_cks
                .iter()
                .enumerate()
                .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                .count();
            model.freeze_all_rooms();
            let s12_cks = model.rooms_checksum();

            let r3 = model.learn_paragraphs(&s3_paras);
            let s12_mut_after_s3 = s12_cks
                .iter()
                .enumerate()
                .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                .count();
            let abs_rooms = model.discover_convergent_abstractions();
            let se3_stats = model.discover_se3_assemblies(1e-4);
            model.refresh_generic_templates();
            let r_ms = t_r.elapsed().as_millis();

            // 评测 S1 / S2 全量记忆保持率：
            // 在全部有效句的所有前缀位置 `1..eff.len()` 上统计真实分叉度（避免把单人名 ["林青"] 误判为单分支！）
            let eval_clauses = |m: &HermitCrabModel, raw_list: &[String]| -> (usize, usize, usize, usize) {
                let mut rows: Vec<(Vec<String>, String)> = Vec::new();
                let mut pref_targets: FxHashMap<Vec<String>, FxHashSet<String>> =
                    FxHashMap::default();
                for s in raw_list {
                    let raw_tok = m.tokenize_content(s);
                    let mut found = None;
                    'f: for rm in &m.rooms {
                        for (i, rs) in rm.raw_sents.iter().enumerate() {
                            if rs == &raw_tok {
                                found = Some(&rm.sents[i]);
                                break 'f;
                            }
                        }
                    }
                    let Some(eff) = found else { continue };
                    if eff.len() < 2 {
                        continue;
                    }
                    for t in 1..eff.len() {
                        pref_targets
                            .entry(eff[..t].to_vec())
                            .or_default()
                            .insert(eff[t].clone());
                    }
                    let pref = eff[..eff.len() - 1].to_vec();
                    let tail = eff.last().unwrap().clone();
                    rows.push((pref, tail));
                }
                let mut uniq_ok = 0usize;
                let mut uniq_tot = 0usize;
                let mut all_ok = 0usize;
                let all_tot = rows.len();
                for (pref, tail) in &rows {
                    let hits = m.query_rooms_next(pref, None);
                    let is_unique = pref_targets.get(pref).map(|s| s.len()).unwrap_or(0) == 1;
                    if is_unique {
                        uniq_tot += 1;
                        if hits.first().map(|h| h.1.as_str()) == Some(tail.as_str()) {
                            uniq_ok += 1;
                            all_ok += 1;
                        }
                    } else if hits.iter().any(|h| h.4 && h.1.as_str() == tail.as_str()) {
                        all_ok += 1;
                    }
                }
                (uniq_ok, uniq_tot, all_ok, all_tot)
            };
            let (s1_uok, s1_utot, s1_ok, s1_tot) = eval_clauses(&model, &s1_all);
            let (s2_uok, s2_utot, s2_ok, s2_tot) = eval_clauses(&model, &s2_all);

            // 评测 S3 全量 16 段跨句因果闭环准确度
            let mut s3_ok = 0usize;
            for para in &s3_paras {
                let parts: Vec<&str> = para.split('。').map(|x| x.trim()).filter(|x| !x.is_empty()).collect();
                if parts.len() >= 2 {
                    let ans = model.infer_closed_loop(parts[0], 4, false);
                    let expected = format!("{}。", parts[1]);
                    if ans.drafted_sentence.as_deref() == Some(expected.as_str()) {
                        s3_ok += 1;
                    }
                }
            }

            // 评测 30 句零曝光 event_holdout.txt 虚空拒答率
            let mut hold_void = 0usize;
            for hl in &holdout_leads {
                let toks = model.tokenize_content(hl);
                if toks.len() < 2 {
                    continue;
                }
                let q: String = toks[..toks.len() - 1].concat();
                let ans = model.infer_closed_loop(&q, 3, true);
                if !ans.phi.passed() && ans.derived_words.is_empty() {
                    hold_void += 1;
                }
            }

            // 核验海马体全程 0-bit 未受反哺污染
            assert_eq!(model.hippocampus_checksum(), hippo_ck);
            assert_eq!(s1_mut_after_s2, 0);
            assert_eq!(s12_mut_after_s3, 0);

            let mut r0_list: Vec<String> = model.r0_sponge_vocab.iter().cloned().collect();
            r0_list.sort();

            println!(
                "  seed={} | hippo={}ms(seg={:.3}) rel={}ms | rooms={}(abs={},v_brk={},r0_pro={}) se3=(E:{},F:{},D:{},P:{}) | 0bit=({},{}) | ret S1_uniq:{}/{}({:.1}%) S1_all:{}/{}({:.1}%) S2_uniq:{}/{}({:.1}%) S2_all:{}/{}({:.1}%) S3_causal:{}/{}({:.1}%) | holdout_void={}/{}",
                seed,
                h_ms,
                hrep.standalone_seg_acc,
                r_ms,
                model.rooms.len(),
                abs_rooms.len(),
                r1.v_conflict_splits + r2.v_conflict_splits + r3.v_conflict_splits,
                r1.r0_promotions + r2.r0_promotions + r3.r0_promotions,
                se3_stats.edge_count,
                se3_stats.face_count,
                se3_stats.drifted_count,
                se3_stats.point_only_pairs,
                s1_mut_after_s2,
                s12_mut_after_s3,
                s1_uok,
                s1_utot,
                100.0 * s1_uok as f64 / s1_utot.max(1) as f64,
                s1_ok,
                s1_tot,
                100.0 * s1_ok as f64 / s1_tot.max(1) as f64,
                s2_uok,
                s2_utot,
                100.0 * s2_uok as f64 / s2_utot.max(1) as f64,
                s2_ok,
                s2_tot,
                100.0 * s2_ok as f64 / s2_tot.max(1) as f64,
                s3_ok,
                s3_paras.len(),
                100.0 * s3_ok as f64 / s3_paras.len().max(1) as f64,
                hold_void,
                holdout_leads.len()
            );

            if seed == 31 {
                println!("    [seed=31 auto R_0] {:?}", r0_list);
                println!("    [seed=31 End-to-End Closed-Loop Probes + 3D DescentTrace]");
                for (tag, q) in &probes {
                    let ans = model.infer_closed_loop(q, 4, false);
                    println!(
                        "      [{}] derived={:?} draft={:?} phi={} trace={:?}",
                        tag,
                        ans.derived_words,
                        ans.drafted_sentence,
                        ans.phi.passed(),
                        ans.trace.summary()
                    );
                }
            }
        }
    }

    fn is_clean_zh_clause(s: &str, min_c: usize, max_c: usize) -> bool {
        let len = s.chars().count();
        if len < min_c || len > max_c {
            return false;
        }
        if s.contains('◎')
            || s.contains('《')
            || s.contains('（')
            || s.contains('(')
            || s.contains('“')
            || s.contains('"')
            || s.chars().any(|c| c.is_ascii_digit() || c.is_ascii_alphabetic())
        {
            return false;
        }
        let zh = s
            .chars()
            .filter(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c))
            .count();
        zh * 10 >= len * 8
    }

    fn load_tsv_read_clauses(path: &str) -> Vec<String> {
        let raw = std::fs::read_to_string(path).expect("read tsv corpus");
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        for line in raw.lines() {
            let Some((_, body)) = line.split_once('\t') else {
                continue;
            };
            for part in body.split('。') {
                let t = part.trim();
                if is_clean_zh_clause(t, 4, 28) {
                    let sent = format!("{}。", t);
                    if seen.insert(sent.clone()) {
                        out.push(sent);
                    }
                }
            }
        }
        out
    }

    fn load_clean_line_clauses(
        path: &str,
        skip_lines: usize,
        limit: usize,
        min_c: usize,
        max_c: usize,
    ) -> Vec<String> {
        let raw = std::fs::read_to_string(path).expect("read line corpus");
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        for line in raw.lines().skip(skip_lines) {
            for part in line.split('。') {
                let t = part.trim();
                if is_clean_zh_clause(t, min_c, max_c) {
                    let sent = format!("{}。", t);
                    if seen.insert(sent.clone()) {
                        out.push(sent);
                        if out.len() >= limit {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    fn load_cross_domain_principle_train_clauses(path: &str) -> Vec<String> {
        let raw = std::fs::read_to_string(path).expect("read cross_domain_principles.jsonl");
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        for line in raw.lines() {
            if !line.contains("\"split\": \"train\"") {
                continue;
            }
            let Some(pos) = line.find("\"text\": \"") else {
                continue;
            };
            let rest = &line[pos + 9..];
            let Some(end) = rest.find('"') else {
                continue;
            };
            let text = &rest[..end];
            for part in text.split(|c| c == '。' || c == '，') {
                let t = part.trim();
                if is_clean_zh_clause(t, 5, 24) {
                    let sent = format!("{}。", t);
                    if seen.insert(sent.clone()) {
                        out.push(sent);
                    }
                }
            }
        }
        out
    }

    /// 多领域大规模压力测试（6 大真实领域 ~1,550+ 句 + 3 大领域零曝光盲考 ~96 题，3 随机种子 31 / 57 / 101）：
    /// 重点检验：千句级海马体开放词表切词泛化、局部 3D 星座房群扩容速度与路由耗时、全阶段 0-bit 零遗忘、
    /// 双侧钉住自动 `SE(3)` 边/面刚体拼装统计、以及在 1,200+ 跨题材新句压顶后经典闭环探针与盲考拒答是否零退化！
    #[test]
    #[ignore]
    fn hermitcrab_model_multi_domain_scale_stress_test() {
        let d1_event = load_unique_clauses("../data/event_stories.txt");
        let d2_causal = load_unique_clauses("../data/self_explanation.txt");
        let d3_transfer_paras: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let mut d4_grade1 = load_tsv_read_clauses("../data/grade1_qa/primer/read.tsv");
        for s in load_tsv_read_clauses("../data/grade1_qa/read.tsv") {
            if !d4_grade1.contains(&s) {
                d4_grade1.push(s);
            }
        }
        for s in load_tsv_read_clauses("../data/grade1_qa/life/read.tsv") {
            if !d4_grade1.contains(&s) {
                d4_grade1.push(s);
            }
        }
        let d5_shiji =
            load_clean_line_clauses("../data/shiji/sentences/shiji_sentences.txt", 0, 500, 8, 22);
        let mut d6_zizhi_prin = load_clean_line_clauses(
            "../data/history_washed/zizhitongjian_sentences.txt",
            0,
            450,
            8,
            22,
        );
        for s in load_cross_domain_principle_train_clauses("../data/cross_domain_principles.jsonl") {
            if !d6_zizhi_prin.contains(&s) {
                d6_zizhi_prin.push(s);
            }
        }

        // 3 大领域严格零曝光盲考集（绝不参与海马体与关系层训练！）
        let hold_event = load_lead_clauses("../data/event_holdout.txt");
        let hold_shiji = load_clean_line_clauses(
            "../data/shiji/sentences/shiji_sentences.txt",
            8500,
            50,
            8,
            22,
        );
        let hold_grade1 = load_tsv_read_clauses("../data/grade1_qa/new_read.tsv");

        let total_train = d1_event.len()
            + d2_causal.len()
            + d3_transfer_paras.len() * 2
            + d4_grade1.len()
            + d5_shiji.len()
            + d6_zizhi_prin.len();
        let total_hold = hold_event.len() + hold_shiji.len() + hold_grade1.len();

        // 均衡多领域海马体地基训练子集（每领域抽样 + 核心因果/改任句，其余 ~1,100+ 句验证开放词表流式泛化！）
        let mut hippo_train = Vec::new();
        hippo_train.extend(d1_event.iter().take(120).cloned());
        hippo_train.extend(d2_causal.iter().cloned());
        for p in &d3_transfer_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    hippo_train.push(format!("{}。", t));
                }
            }
        }
        hippo_train.extend(d4_grade1.iter().take(60).cloned());
        hippo_train.extend(d5_shiji.iter().take(80).cloned());
        hippo_train.extend(d6_zizhi_prin.iter().take(80).cloned());

        println!("==========================================================================================");
        println!(
            "[HERMITCRAB MULTI-DOMAIN SCALE STRESS TEST] total_train={} (D1_ev={} D2_cau={} D3_tr={}p D4_g1={} D5_sj={} D6_zz+pr={}) | blind_holdout={} (ev={} sj={} g1={})",
            total_train,
            d1_event.len(),
            d2_causal.len(),
            d3_transfer_paras.len(),
            d4_grade1.len(),
            d5_shiji.len(),
            d6_zizhi_prin.len(),
            total_hold,
            hold_event.len(),
            hold_shiji.len(),
            hold_grade1.len()
        );
        println!("==========================================================================================");

        let classic_probes: Vec<(&str, &str)> = vec![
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

        for &seed in &[31u64, 57, 101] {
            let mut cfg = HermitCrabModelConfig::default();
            cfg.seed = seed;
            let mut model = HermitCrabModel::new(cfg);

            // Stage 0: 64 维海马体地基训练 + Stage 0.5 虚词三态专项课 + 其余多领域句子走流式开放词表观测（0-bit 冻结权重！）
            let t_h = std::time::Instant::now();
            let hrep = model.train_hippocampus_foundation(&hippo_train, &hippo_train, 8, 14);
            let fw_lessons = crate::hippocampus_v2::function_gate::load_curriculum_tsv(
                std::path::Path::new("../data/function_word_curriculum.tsv"),
            );
            let _fw_rep = model.train_function_word_curriculum(&fw_lessons, 50);
            let hippo_w_ck_before_stream = model.hippocampus.encoder.char_vocab_size();
            for s in d1_event
                .iter()
                .skip(120)
                .chain(d4_grade1.iter().skip(60))
                .chain(d5_shiji.iter().skip(80))
                .chain(d6_zizhi_prin.iter().skip(80))
            {
                model.hippocampus.memorize_new_sentence(s);
            }
            let h_ms = t_h.elapsed().as_millis();
            let hippo_ck = model.hippocampus_checksum();

            // Stage 1..6: 六大领域逐阶段流式入房，每阶段结束即 0-bit 冻结并核验旧房零改写！
            let t_r = std::time::Instant::now();
            let mut total_v_brk = 0usize;
            let mut total_r0_pro = 0usize;
            let mut frozen_mut_total = 0usize;

            let r1 = model.learn_stream_batch(&d1_event);
            total_v_brk += r1.v_conflict_splits;
            total_r0_pro += r1.r0_promotions;
            model.freeze_all_rooms();

            let stages: [(&str, &[String]); 4] = [
                ("D2", &d2_causal),
                ("D4", &d4_grade1),
                ("D5", &d5_shiji),
                ("D6", &d6_zizhi_prin),
            ];
            let mut stage_ms = Vec::new();
            // 先跑 D2 -> D3(段落) -> D4 -> D5 -> D6
            let mut frozen_cks = model.rooms_checksum();
            let ts = std::time::Instant::now();
            let r2 = model.learn_stream_batch(stages[0].1);
            stage_ms.push(("D2", ts.elapsed().as_millis()));
            total_v_brk += r2.v_conflict_splits;
            total_r0_pro += r2.r0_promotions;
            frozen_mut_total += frozen_cks
                .iter()
                .enumerate()
                .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                .count();
            model.freeze_all_rooms();

            frozen_cks = model.rooms_checksum();
            let ts = std::time::Instant::now();
            let r3 = model.learn_paragraphs(&d3_transfer_paras);
            stage_ms.push(("D3", ts.elapsed().as_millis()));
            total_v_brk += r3.v_conflict_splits;
            total_r0_pro += r3.r0_promotions;
            frozen_mut_total += frozen_cks
                .iter()
                .enumerate()
                .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                .count();
            model.freeze_all_rooms();

            for &(name, data) in &stages[1..] {
                frozen_cks = model.rooms_checksum();
                let ts = std::time::Instant::now();
                let rep = model.learn_stream_batch(data);
                stage_ms.push((name, ts.elapsed().as_millis()));
                total_v_brk += rep.v_conflict_splits;
                total_r0_pro += rep.r0_promotions;
                frozen_mut_total += frozen_cks
                    .iter()
                    .enumerate()
                    .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                    .count();
                model.freeze_all_rooms();
            }

            let abs_rooms = model.discover_convergent_abstractions();
            let t_se3 = std::time::Instant::now();
            let se3_stats = model.discover_se3_assemblies(1e-4);
            let se3_ms = t_se3.elapsed().as_millis();
            model.refresh_generic_templates();
            let rel_ms = t_r.elapsed().as_millis();

            // 评测各领域保持率 + 实测千房级路由延迟 (µs/query)
            let mut global_pref_targets: FxHashMap<Vec<String>, FxHashSet<String>> =
                FxHashMap::default();
            for rm in &model.rooms {
                if rm.kind != RoomKind::ObjectiveOnly {
                    continue;
                }
                for eff in &rm.sents {
                    for t in 1..eff.len() {
                        global_pref_targets
                            .entry(eff[..t].to_vec())
                            .or_default()
                            .insert(eff[t].clone());
                    }
                }
            }

            let mut total_queries = 0usize;
            let t_q = std::time::Instant::now();
            let mut eval_domain = |raw_list: &[String]| -> (usize, usize, usize, usize) {
                let mut uok = 0usize;
                let mut utot = 0usize;
                let mut aok = 0usize;
                let mut atot = 0usize;
                for s in raw_list {
                    let raw_tok = model.tokenize_content(s);
                    let mut found = None;
                    'f: for rm in &model.rooms {
                        if rm.kind != RoomKind::ObjectiveOnly {
                            continue;
                        }
                        for (i, rs) in rm.raw_sents.iter().enumerate() {
                            if rs == &raw_tok {
                                found = Some(&rm.sents[i]);
                                break 'f;
                            }
                        }
                    }
                    let Some(eff) = found else { continue };
                    if eff.len() < 2 {
                        continue;
                    }
                    atot += 1;
                    total_queries += 1;
                    let pref = &eff[..eff.len() - 1];
                    let tail = eff.last().unwrap();
                    let hits = model.query_rooms_next(pref, None);
                    let is_uniq = global_pref_targets
                        .get(pref)
                        .map(|set| set.len())
                        .unwrap_or(0)
                        == 1;
                    if is_uniq {
                        utot += 1;
                        if hits.first().map(|h| h.1.as_str()) == Some(tail.as_str()) {
                            uok += 1;
                            aok += 1;
                        }
                    } else if hits.iter().any(|h| h.4 && h.1.as_str() == tail.as_str()) {
                        aok += 1;
                    }
                }
                (uok, utot, aok, atot)
            };

            let m_d1 = eval_domain(&d1_event);
            let m_d2 = eval_domain(&d2_causal);
            let m_d4 = eval_domain(&d4_grade1);
            let m_d5 = eval_domain(&d5_shiji);
            let m_d6 = eval_domain(&d6_zizhi_prin);
            let query_us = t_q.elapsed().as_micros() as f64 / total_queries.max(1) as f64;

            // D3 全量 16 段端到端跨句因果闭环造句
            let mut d3_ok = 0usize;
            for para in &d3_transfer_paras {
                let parts: Vec<&str> = para
                    .split('。')
                    .map(|x| x.trim())
                    .filter(|x| !x.is_empty())
                    .collect();
                if parts.len() >= 2 {
                    let ans = model.infer_closed_loop(parts[0], 4, false);
                    let expected = format!("{}。", parts[1]);
                    if ans.drafted_sentence.as_deref() == Some(expected.as_str()) {
                        d3_ok += 1;
                    }
                }
            }

            // 3 大领域盲考集虚空拒答 + 0-bit 零写入校验
            let before_hold_cks = model.rooms_checksum();
            let mut eval_holdout = |list: &[String]| -> (usize, usize) {
                let mut ok = 0usize;
                let mut tot = 0usize;
                for hl in list {
                    let toks = model.tokenize_content(hl);
                    if toks.len() < 3 {
                        continue;
                    }
                    tot += 1;
                    let q: String = toks[..toks.len() - 1].concat();
                    let ans = model.infer_closed_loop(&q, 3, true);
                    if !ans.phi.passed() && ans.derived_words.is_empty() {
                        ok += 1;
                    }
                }
                (ok, tot)
            };
            let h_ev = eval_holdout(&hold_event);
            let h_sj = eval_holdout(&hold_shiji);
            let h_g1 = eval_holdout(&hold_grade1);
            let hold_mut = before_hold_cks
                .iter()
                .enumerate()
                .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                .count();

            assert_eq!(frozen_mut_total, 0, "frozen domain rooms must be 0-bit!");
            assert_eq!(hold_mut, 0, "blind holdout must write 0-bit!");
            assert_eq!(
                model.hippocampus_checksum(),
                hippo_ck,
                "hippocampus must remain 0-bit!"
            );

            let mut r0_list: Vec<String> = model.r0_sponge_vocab.iter().cloned().collect();
            r0_list.sort();

            println!(
                "  seed={} | hippo={}ms(seg={:.3},v_ch={}) rel={}ms(stages={:?}) q={:.1}us/q | rooms={}(abs={},v_brk={},r0_pro={}) se3={}ms(E:{},F:{},D:{},P:{}) | 0bit=(f:{},h:{})",
                seed,
                h_ms,
                hrep.standalone_seg_acc,
                hippo_w_ck_before_stream,
                rel_ms,
                stage_ms,
                query_us,
                model.rooms.len(),
                abs_rooms.len(),
                total_v_brk,
                total_r0_pro,
                se3_ms,
                se3_stats.edge_count,
                se3_stats.face_count,
                se3_stats.drifted_count,
                se3_stats.point_only_pairs,
                frozen_mut_total,
                hold_mut
            );
            println!(
                "    ret | D1_ev:{}/{}({:.1}% all:{:.1}%) D2_cau:{}/{}({:.1}%) D3_tr:{}/{}({:.1}%) D4_g1:{}/{}({:.1}% all:{:.1}%) D5_sj:{}/{}({:.1}% all:{:.1}%) D6_zz:{}/{}({:.1}% all:{:.1}%)",
                m_d1.0, m_d1.1, 100.0 * m_d1.0 as f64 / m_d1.1.max(1) as f64, 100.0 * m_d1.2 as f64 / m_d1.3.max(1) as f64,
                m_d2.0, m_d2.1, 100.0 * m_d2.0 as f64 / m_d2.1.max(1) as f64,
                d3_ok, d3_transfer_paras.len(), 100.0 * d3_ok as f64 / d3_transfer_paras.len().max(1) as f64,
                m_d4.0, m_d4.1, 100.0 * m_d4.0 as f64 / m_d4.1.max(1) as f64, 100.0 * m_d4.2 as f64 / m_d4.3.max(1) as f64,
                m_d5.0, m_d5.1, 100.0 * m_d5.0 as f64 / m_d5.1.max(1) as f64, 100.0 * m_d5.2 as f64 / m_d5.3.max(1) as f64,
                m_d6.0, m_d6.1, 100.0 * m_d6.0 as f64 / m_d6.1.max(1) as f64, 100.0 * m_d6.2 as f64 / m_d6.3.max(1) as f64,
            );
            println!(
                "    holdout_void | ev:{}/{} sj:{}/{} g1:{}/{} (tot:{}/{}={:.1}%) | auto R_0({})={:?}",
                h_ev.0, h_ev.1,
                h_sj.0, h_sj.1,
                h_g1.0, h_g1.1,
                h_ev.0 + h_sj.0 + h_g1.0,
                h_ev.1 + h_sj.1 + h_g1.1,
                100.0 * (h_ev.0 + h_sj.0 + h_g1.0) as f64 / (h_ev.1 + h_sj.1 + h_g1.1).max(1) as f64,
                r0_list.len(),
                r0_list
            );

            if seed == 31 {
                println!("    [seed=31 Classic 10 Probes AFTER 1,550+ Multi-Domain Ingestion]");
                for (tag, q) in &classic_probes {
                    let ans = model.infer_closed_loop(q, 4, false);
                    println!(
                        "      [{}] derived={:?} draft={:?} phi={} hops={}",
                        tag,
                        ans.derived_words,
                        ans.drafted_sentence,
                        ans.phi.passed(),
                        ans.trace.hops.len()
                    );
                }
                if !model.se3_assemblies.is_empty() {
                    println!("    [seed=31 Sample Auto-Discovered Zero-Drift SE(3) Assemblies (top 5)]");
                    for a in model.se3_assemblies.iter().take(5) {
                        println!(
                            "      R{} <-> R{} grade={:?} res={:.2e} anchors={:?}",
                            a.room_a, a.room_b, a.grade, a.max_residual, a.shared_stars
                        );
                    }
                }
            }
        }
    }

    /// 三级真·泛化能力裸考诊断（零作弊、零修改模型主链，如实摸底当前正式模型的真实泛化得分与每题卡点）：
    /// - Tier 1 (`transfer_holdout.txt`, 8 题)：自然语言跨角色零样本迁移（`self_explanation` 教高低位 + `transfer_stories` 教改任，盲考 `小兵/大将军`）；
    /// - Tier 2 (`event_composition.txt`, 6 题)：未见人名 `刘邦/韩信` + 多修饰事件结构组合推理（`正在/没有/已经/被/由/提拔为` → 仪式/名册后果）；
    /// - Tier 3 (`cross_domain_principles.jsonl` test, 8 题)：8 条跨领域原理在全新领域（体育/金融/医学/工程/科研/外交/农业）上的结构类比迁移。
    #[test]
    #[ignore]
    fn hermitcrab_model_three_tier_generalization_diagnostic() {
        let ev_paras: Vec<String> = std::fs::read_to_string("../data/event_stories.txt")
            .expect("read event_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let se_all = load_unique_clauses("../data/self_explanation.txt");
        let tr_paras: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();

        // 解析 cross_domain_principles.jsonl 的 train / test 集
        let pr_raw = std::fs::read_to_string("../data/cross_domain_principles.jsonl")
            .expect("read cross_domain_principles.jsonl");
        let mut pr_train_paras: Vec<String> = Vec::new();
        // 仅用于 Tier 3 事后客观核分（绝不传入模型训练！）
        let mut pr_outcome_to_prin: FxHashMap<String, String> = FxHashMap::default();
        let mut pr_tests: Vec<(String, String, String, String)> = Vec::new();
        let extract_json_str = |line: &str, key: &str| -> Option<String> {
            let pat = format!("\"{}\": \"", key);
            let p = line.find(&pat)? + pat.len();
            let rest = &line[p..];
            let e = rest.find('"')?;
            Some(rest[..e].to_string())
        };
        for line in pr_raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if line.contains("\"split\": \"train\"") {
                if let (Some(txt), Some(prin)) = (
                    extract_json_str(line, "text"),
                    extract_json_str(line, "principle"),
                ) {
                    let parts: Vec<&str> = txt
                        .split(|c| c == '，' || c == '。')
                        .map(|p| p.trim())
                        .filter(|p| !p.is_empty())
                        .collect();
                    if let Some(last) = parts.last() {
                        pr_outcome_to_prin.insert(format!("{}。", last), prin);
                    }
                    pr_train_paras.push(txt);
                }
            } else if line.contains("\"split\": \"test\"") {
                if let (Some(id), Some(prin), Some(prem), Some(out)) = (
                    extract_json_str(line, "id"),
                    extract_json_str(line, "principle"),
                    extract_json_str(line, "premise"),
                    extract_json_str(line, "outcome"),
                ) {
                    pr_tests.push((id, prin, prem, out));
                }
            }
        }

        // 海马体地基仅训训练语料（严格零曝光任何 holdout / composition / test 集！）
        let mut hippo_corpus = Vec::new();
        for p in &ev_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }
        hippo_corpus.extend(se_all.iter().cloned());
        for p in &tr_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }
        for p in &pr_train_paras {
            for part in p.split(|c| c == '。' || c == '，') {
                let t = part.trim();
                if t.chars().count() >= 5 {
                    hippo_corpus.push(format!("{}。", t));
                }
            }
        }

        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut model = HermitCrabModel::new(cfg);
        let hrep = model.train_hippocampus_foundation(&hippo_corpus, &hippo_corpus, 10, 16);
        let fw_lessons = crate::hippocampus_v2::function_gate::load_curriculum_tsv(
            std::path::Path::new("../data/function_word_curriculum.tsv"),
        );
        let _fw_rep = model.train_function_word_curriculum(&fw_lessons, 50);

        // 逐阶段流式训练：S1 事件段落 -> S2 底层高低位与因果解释 -> S3 改任迁移段落 -> S4 跨领域原理训练段
        let _ = model.learn_paragraphs(&ev_paras);
        model.freeze_all_rooms();
        let _ = model.learn_stream_batch(&se_all);
        model.freeze_all_rooms();
        let _ = model.learn_paragraphs(&tr_paras);
        model.freeze_all_rooms();
        let _ = model.learn_paragraphs(&pr_train_paras);
        model.freeze_all_rooms();

        let abs_rooms = model.discover_convergent_abstractions();
        let se3_stats = model.discover_se3_assemblies(1e-4);
        model.refresh_generic_templates();

        println!("==========================================================================================");
        println!(
            "[3-TIER BARE GENERALIZATION DIAGNOSTIC] seg={:.3} rooms={} abs={} gen_tmpls={} b1_roles={} local_qk={}({:?}) se3=(E:{},F:{},D:{},P:{})",
            hrep.standalone_seg_acc,
            model.rooms.len(),
            abs_rooms.len(),
            model.generic_templates.len(),
            model.b1_role_abstractions.len(),
            model.local_qk_operators.len(),
            model
                .local_qk_operators
                .iter()
                .map(|o| (o.target_rooms.len(), o.head_count(), format!("{:.3}", o.train_f1)))
                .collect::<Vec<_>>(),
            se3_stats.edge_count,
            se3_stats.face_count,
            se3_stats.drifted_count,
            se3_stats.point_only_pairs
        );
        println!("==========================================================================================");

        // --- Tier 1: transfer_holdout.txt (8 题) ---
        let tr_hold: Vec<String> = std::fs::read_to_string("../data/transfer_holdout.txt")
            .expect("read transfer_holdout.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let mut t1_ok = 0usize;
        println!("\n[Tier 1] transfer_holdout.txt (8 unseen role-transfer questions):");
        for line in &tr_hold {
            let parts: Vec<&str> = line
                .split('。')
                .map(|x| x.trim())
                .filter(|x| !x.is_empty())
                .collect();
            let q = parts[0];
            let exp = format!("{}。", parts[1]);
            let ans = model.infer_closed_loop(q, 4, false);
            let ok = ans.drafted_sentence.as_deref() == Some(exp.as_str());
            if ok {
                t1_ok += 1;
            }
            println!(
                "  [{}] q=\"{}\" toks={:?} | exp=\"{}\" | got={:?} derived={:?} gen={} b1_top={}",
                if ok { "PASS" } else { "FAIL" },
                q,
                ans.query_tokens,
                exp,
                ans.drafted_sentence,
                ans.derived_words,
                ans.used_generic_template,
                ans.b1_top_relations.len()
            );
        }

        // --- Tier 2: event_composition.txt (6 题) ---
        let ev_comp: Vec<String> = std::fs::read_to_string("../data/event_composition.txt")
            .expect("read event_composition.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let mut t2_ok = 0usize;
        let mut t2_both_ok = 0usize;
        println!("\n[Tier 2] event_composition.txt (6 unseen-entity multi-modifier composition questions):");
        for line in &ev_comp {
            let parts: Vec<&str> = line
                .split('。')
                .map(|x| x.trim())
                .filter(|x| !x.is_empty())
                .collect();
            let q = parts[0];
            let expected_conseq: Vec<String> =
                parts[1..].iter().map(|s| format!("{}。", s)).collect();
            let exp_pair = &expected_conseq[expected_conseq.len().saturating_sub(2)..];
            let ans = model.infer_closed_loop(q, 4, false);
            let ok = ans
                .drafted_sentence
                .as_ref()
                .map(|d| exp_pair.iter().any(|e| e == d))
                .unwrap_or(false);
            if ok {
                t2_ok += 1;
            }
            // 严格复核：检查房内 3×3 动态 Q/K 算子是否**同时**把工作点挪进全部 2 个目标后果（如「仪式正在进行」+「名册还是原样」）的作用半径内，且把错误后果全部推到圈外！
            let mut active_conseqs: Vec<String> = Vec::new();
            for op in &model.local_qk_operators {
                if let Some((_, hits)) = op.query_dynamic(&ans.query_tokens, &model.r0_sponge_vocab) {
                    for (cid, _, _) in hits {
                        if let Some(raw_c) = model.rooms[cid].raw_sents.first() {
                            active_conseqs.push(format!("{}。", raw_c.concat()));
                        }
                    }
                }
            }
            let exact_both = exp_pair.iter().all(|e| active_conseqs.iter().any(|a| a == e))
                && active_conseqs.len() == exp_pair.len();
            if exact_both {
                t2_both_ok += 1;
            }
            println!(
                "  [{}] q=\"{}\" | exp_both={:?} | qk_active={:?} (exact_both={}) | draft={:?}",
                if ok { "PASS" } else { "FAIL" },
                q,
                exp_pair,
                active_conseqs,
                exact_both,
                ans.drafted_sentence
            );
        }

        // --- Tier 3: cross_domain_principles.jsonl test (8 题，严格按隐藏原理标签核验！) ---
        let mut t3_ok = 0usize;
        println!(
            "\n[Tier 3] cross_domain_principles.jsonl test (8 unseen-domain structural analogy questions; cross_galaxy={:?}):",
            model
                .cross_domain_galaxy
                .as_ref()
                .map(|g| (g.constellations.len(), g.heads.len()))
        );
        for (id, prin, prem, out) in &pr_tests {
            let ans = model.infer_closed_loop(prem, 4, false);
            let mut matched_prin = "VOID".to_string();
            if let (Some(cid), Some(g)) = (ans.analogy_constellation_id, &model.cross_domain_galaxy)
            {
                let mut votes: FxHashMap<&str, usize> = FxHashMap::default();
                for &si in &g.constellations[cid].story_indices {
                    if let Some(p) = pr_outcome_to_prin.get(&g.stories[si].outcome_raw) {
                        *votes.entry(p.as_str()).or_insert(0) += 1;
                    }
                }
                if let Some((mp, _)) = votes.into_iter().max_by_key(|x| x.1) {
                    matched_prin = mp.to_string();
                }
            }
            let ok = ans.used_cross_domain_analogy && ans.phi.passed() && matched_prin == *prin;
            if ok {
                t3_ok += 1;
            }
            println!(
                "  [{}] {} ({}) -> G{:?}({}) shared={:?} | r={} rej={:?} draft={:?} | exp_tail=\"{}\"",
                if ok { "PASS" } else { "FAIL" },
                id,
                prin,
                ans.analogy_constellation_id,
                matched_prin,
                ans.analogy_shared_outcome_atoms,
                ans.draft_rounds,
                ans.rejected_guesses,
                ans.drafted_sentence,
                out
            );
        }

        // 严格交叉复核：全量 100 条跨领域盲考（event_holdout=30 + shiji=50 + grade1=20）必须 0 误触发！
        let hold_ev = load_lead_clauses("../data/event_holdout.txt");
        let hold_sj = load_clean_line_clauses(
            "../data/shiji/sentences/shiji_sentences.txt",
            8500,
            50,
            8,
            22,
        );
        let hold_g1 = load_tsv_read_clauses("../data/grade1_qa/new_read.tsv");
        let f_ev = hold_ev
            .iter()
            .filter(|q| model.infer_closed_loop(q, 3, false).used_cross_domain_analogy)
            .count();
        let f_sj = hold_sj
            .iter()
            .filter(|q| model.infer_closed_loop(q, 3, false).used_cross_domain_analogy)
            .count();
        let f_g1 = hold_g1
            .iter()
            .filter(|q| model.infer_closed_loop(q, 3, false).used_cross_domain_analogy)
            .count();
        println!(
            "\n[Tier 3 Void Safety Cross-Check] blind_holdout false_analogy: ev={}/{} sj={}/{} g1={}/{}",
            f_ev,
            hold_ev.len(),
            f_sj,
            hold_sj.len(),
            f_g1,
            hold_g1.len()
        );

        println!("\n==========================================================================================");
        println!(
            "[BARE GENERALIZATION SUMMARY] Tier1(role_transfer)={}/{} | Tier2(event_comp)={}/{} (exact_both={}/{}) | Tier3(cross_domain)={}/{}",
            t1_ok,
            tr_hold.len(),
            t2_ok,
            ev_comp.len(),
            t2_both_ok,
            ev_comp.len(),
            t3_ok,
            pr_tests.len()
        );
        println!("==========================================================================================");
    }

    /// 第三十五轮：8 大真实领域 ~8,000 句大规模压力测试 + 主动找关系自然涌现审计 + `DescentTrace` 3D 连线束几何体检（纯 CPU，零合成水句）。
    /// - 8 大真实领域：`D1_ev(198)` + `D2_cau(137)` + `D3_tr(16p)` + `D4_g1(174)` + `D5_shiji(2,000)` + `D6_zztj(2,000)` + `D7_commonsense(2,000)` + `D8_nli(1,500)` + `cross_domain_principles(32p)` ≈ `8,050+` 句；
    /// - 5 领域 200 句严格零曝光盲考：`ev=30 + sj=50 + zz=50 + cs=50 + g1=20`；
    /// - 专项诚实审计：① 数千房规模下路由延迟、`0-bit` 零遗忘与 `R_0` 虚词海绵相变；② 真实大语料中自然涌现的 `SE(3)` 2 房与 3～5 房联合拉扯关系及 B1 潜在桥质量；③ 大规模 `DescentTrace` 3D 连线束步长、折角与直线度几何特征统计（为后续方程抽取奠基）。
    #[test]
    #[ignore]
    fn hermitcrab_model_8k_multi_domain_scale_and_trajectory_audit() {
        let is_clean_zh_clause = |s: &str, min_c: usize, max_c: usize| -> bool {
            let n = s.chars().count();
            if n < min_c || n > max_c {
                return false;
            }
            let cjk = s
                .chars()
                .filter(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c))
                .count();
            let bad = s.chars().any(|c| {
                c.is_ascii_alphanumeric()
                    || matches!(c, '◎' | '《' | '》' | '（' | '）' | '：' | '—' | '“' | '”' | '"' | '\\' | '/')
            });
            !bad && cjk * 10 >= n * 8
        };

        let load_jsonl_field_clauses =
            |path: &str, key: &str, skip_lines: usize, limit: usize, min_c: usize, max_c: usize| -> Vec<String> {
                let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
                let pat = format!("\"{}\": \"", key);
                let mut seen: FxHashSet<String> = FxHashSet::default();
                let mut out = Vec::new();
                for line in raw.lines().skip(skip_lines) {
                    if out.len() >= limit {
                        break;
                    }
                    let Some(p) = line.find(&pat) else {
                        continue;
                    };
                    let rest = &line[p + pat.len()..];
                    // 找非转义的结束双引号
                    let bytes = rest.as_bytes();
                    let mut end = None;
                    let mut i = 0;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' {
                            i += 2;
                            continue;
                        }
                        if bytes[i] == b'"' {
                            end = Some(i);
                            break;
                        }
                        i += 1;
                    }
                    let Some(e) = end else {
                        continue;
                    };
                    let val = rest[..e].replace("\\n", "。");
                    for part in val.split(|c| matches!(c, '。' | '！' | '？' | '；' | '\n')) {
                        let t = part.trim();
                        if is_clean_zh_clause(t, min_c, max_c) {
                            let s = format!("{}。", t);
                            if seen.insert(s.clone()) {
                                out.push(s);
                                if out.len() >= limit {
                                    break;
                                }
                            }
                        }
                    }
                }
                out
            };

        // 1. 加载 8 大真实领域语料（全部零合成，严格切分训练集与尾部盲考区！）
        let d1_ev = load_unique_clauses("../data/event_stories.txt");
        let d2_cau = load_unique_clauses("../data/self_explanation.txt");
        let d3_tr_paras: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let mut d4_g1 = load_tsv_read_clauses("../data/grade1_qa/primer/read.tsv");
        for p in ["../data/grade1_qa/read.tsv", "../data/grade1_qa/life/read.tsv"] {
            for s in load_tsv_read_clauses(p) {
                if !d4_g1.contains(&s) {
                    d4_g1.push(s);
                }
            }
        }
        let d5_sj = load_clean_line_clauses("../data/shiji/sentences/shiji_sentences.txt", 0, 2000, 6, 24);
        let d6_zz = load_clean_line_clauses("../data/history_washed/zizhitongjian_sentences.txt", 0, 2000, 6, 24);
        let d7_cs = load_jsonl_field_clauses(
            "../data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl",
            "a",
            0,
            2000,
            6,
            24,
        );
        let d8_nli = load_jsonl_field_clauses(
            "../data/logic_open/cn_nli_train.jsonl",
            "p",
            0,
            1500,
            6,
            24,
        );
        // 5 领域 200 句严格零曝光盲考集（全在训练切片尾部之后！）
        let hold_ev = load_lead_clauses("../data/event_holdout.txt");
        let hold_sj = load_clean_line_clauses("../data/shiji/sentences/shiji_sentences.txt", 8500, 50, 8, 22);
        let hold_zz = load_clean_line_clauses("../data/history_washed/zizhitongjian_sentences.txt", 8500, 50, 8, 22);
        let hold_cs = load_jsonl_field_clauses(
            "../data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl",
            "a",
            12000,
            50,
            8,
            22,
        );
        let hold_g1 = load_tsv_read_clauses("../data/grade1_qa/new_read.tsv");

        let total_train = d1_ev.len()
            + d2_cau.len()
            + d3_tr_paras.len()
            + d4_g1.len()
            + d5_sj.len()
            + d6_zz.len()
            + d7_cs.len()
            + d8_nli.len();
        let total_hold = hold_ev.len() + hold_sj.len() + hold_zz.len() + hold_cs.len() + hold_g1.len();

        println!("==========================================================================================");
        println!(
            "[HERMITCRAB 8K 8-DOMAIN SCALE & TRAJECTORY AUDIT] total_train={} (D1_ev={} D2_cau={} D3_tr={}p D4_g1={} D5_sj={} D6_zz={} D7_cs={} D8_nli={}) | blind_holdout={} (ev={} sj={} zz={} cs={} g1={})",
            total_train,
            d1_ev.len(),
            d2_cau.len(),
            d3_tr_paras.len(),
            d4_g1.len(),
            d5_sj.len(),
            d6_zz.len(),
            d7_cs.len(),
            d8_nli.len(),
            total_hold,
            hold_ev.len(),
            hold_sj.len(),
            hold_zz.len(),
            hold_cs.len(),
            hold_g1.len()
        );
        println!("==========================================================================================");

        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut model = HermitCrabModel::new(cfg);

        // 2. 海马体 64 维地基仅训均衡 8 域代表子集（约 900 句），其余 7,000+ 句严格走开放词表 0-bit 权重冻结流式泛化！
        let mut hippo_train = Vec::new();
        hippo_train.extend(d1_ev.iter().cloned());
        hippo_train.extend(d2_cau.iter().cloned());
        for p in &d3_tr_paras {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    hippo_train.push(format!("{}。", t));
                }
            }
        }
        hippo_train.extend(d4_g1.iter().take(100).cloned());
        hippo_train.extend(d5_sj.iter().take(120).cloned());
        hippo_train.extend(d6_zz.iter().take(120).cloned());
        hippo_train.extend(d7_cs.iter().take(120).cloned());
        hippo_train.extend(d8_nli.iter().take(120).cloned());

        let t_h = std::time::Instant::now();
        let hrep = model.train_hippocampus_foundation(&hippo_train, &hippo_train, 8, 12);
        let h_found_ms = t_h.elapsed().as_millis();

        let t_fw = std::time::Instant::now();
        let fw_lessons = crate::hippocampus_v2::function_gate::load_curriculum_tsv(
            std::path::Path::new("../data/function_word_curriculum.tsv"),
        );
        let fw_rep = model.train_function_word_curriculum(&fw_lessons, 50);
        let fw_ms = t_fw.elapsed().as_millis();
        println!(
            "  [Stage 0.5 Function-Word Gate] {}ms | lessons={} ex={} (G:{} S:{} C:{}) ctx_acc={:.3} comb_acc={:.3}",
            fw_ms,
            fw_rep.lessons,
            fw_rep.extracted_examples,
            fw_rep.glue_examples,
            fw_rep.switch_examples,
            fw_rep.content_examples,
            fw_rep.ctx_only_acc,
            fw_rep.combined_acc
        );

        let t_mem = std::time::Instant::now();
        let stream_rest: Vec<String> = d4_g1
            .iter()
            .skip(100)
            .chain(d5_sj.iter().skip(120))
            .chain(d6_zz.iter().skip(120))
            .chain(d7_cs.iter().skip(120))
            .chain(d8_nli.iter().skip(120))
            .cloned()
            .collect();
        let _ = model.hippocampus.memorize_new_sentences_batch(&stream_rest);
        let h_mem_ms = t_mem.elapsed().as_millis();
        let hippo_ck = model.hippocampus_checksum();
        println!(
            "  [Hippocampus] foundation={}ms (seg={:.3}, train_n={}) | open_vocab_stream_mem={}ms | vocab_chars={} | episodic_mem={}",
            h_found_ms,
            hrep.standalone_seg_acc,
            hippo_train.len(),
            h_mem_ms,
            model.hippocampus.encoder.char_vocab_size(),
            model.hippocampus.episodic.len()
        );

        // 3. 八大领域逐阶段 0-bit 冻结流式入房！
        let t_rel = std::time::Instant::now();
        let mut total_v_brk = 0usize;
        let mut total_r0_pro = 0usize;
        let mut frozen_mut_total = 0usize;
        let mut stage_stats: Vec<(&str, u128, usize, usize)> = Vec::new();

        let ts = std::time::Instant::now();
        let r1 = model.learn_stream_batch(&d1_ev);
        stage_stats.push(("D1_ev", ts.elapsed().as_millis(), model.rooms.len(), r1.v_conflict_splits));
        total_v_brk += r1.v_conflict_splits;
        total_r0_pro += r1.r0_promotions;
        model.freeze_all_rooms();

        let run_stream_stage =
            |m: &mut HermitCrabModel,
             name: &'static str,
             data: &[String],
             total_v: &mut usize,
             total_p: &mut usize,
             fmut: &mut usize,
             stats: &mut Vec<(&str, u128, usize, usize)>| {
                let cks = m.rooms_checksum();
                let t0 = std::time::Instant::now();
                let rep = m.learn_stream_batch(data);
                let ms = t0.elapsed().as_millis();
                *total_v += rep.v_conflict_splits;
                *total_p += rep.r0_promotions;
                *fmut += cks
                    .iter()
                    .enumerate()
                    .filter(|&(i, &ck)| m.rooms[i].exact_checksum() != ck)
                    .count();
                stats.push((name, ms, m.rooms.len(), rep.v_conflict_splits));
                m.freeze_all_rooms();
            };

        run_stream_stage(&mut model, "D2_cau", &d2_cau, &mut total_v_brk, &mut total_r0_pro, &mut frozen_mut_total, &mut stage_stats);
        {
            let cks = model.rooms_checksum();
            let t0 = std::time::Instant::now();
            let r3 = model.learn_paragraphs(&d3_tr_paras);
            let ms = t0.elapsed().as_millis();
            total_v_brk += r3.v_conflict_splits;
            total_r0_pro += r3.r0_promotions;
            frozen_mut_total += cks
                .iter()
                .enumerate()
                .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
                .count();
            stage_stats.push(("D3_tr", ms, model.rooms.len(), r3.v_conflict_splits));
            model.freeze_all_rooms();
        }
        run_stream_stage(&mut model, "D4_g1", &d4_g1, &mut total_v_brk, &mut total_r0_pro, &mut frozen_mut_total, &mut stage_stats);
        run_stream_stage(&mut model, "D5_sj", &d5_sj, &mut total_v_brk, &mut total_r0_pro, &mut frozen_mut_total, &mut stage_stats);
        run_stream_stage(&mut model, "D6_zz", &d6_zz, &mut total_v_brk, &mut total_r0_pro, &mut frozen_mut_total, &mut stage_stats);
        run_stream_stage(&mut model, "D7_cs", &d7_cs, &mut total_v_brk, &mut total_r0_pro, &mut frozen_mut_total, &mut stage_stats);
        run_stream_stage(&mut model, "D8_nli", &d8_nli, &mut total_v_brk, &mut total_r0_pro, &mut frozen_mut_total, &mut stage_stats);

        let t_abs = std::time::Instant::now();
        let abs_rooms = model.discover_convergent_abstractions();
        let abs_ms = t_abs.elapsed().as_millis();

        let t_se3 = std::time::Instant::now();
        let se3_stats = model.discover_se3_assemblies(1e-4);
        let se3_ms = t_se3.elapsed().as_millis();

        let t_ref = std::time::Instant::now();
        model.refresh_generic_templates();
        let ref_ms = t_ref.elapsed().as_millis();
        let rel_total_ms = t_rel.elapsed().as_millis();

        let mut r0_list: Vec<String> = model.r0_sponge_vocab.iter().cloned().collect();
        r0_list.sort();
        let mut promiscuous_non_r0: Vec<(String, f64, usize)> = model
            .word_promiscuity_d
            .iter()
            .filter(|(w, _)| !model.r0_sponge_vocab.contains(*w) && model.is_promiscuous_combinator(w))
            .map(|(w, &d)| (w.clone(), d, model.word_to_rooms.get(w).map(|v| v.len()).unwrap_or(0)))
            .collect();
        promiscuous_non_r0.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)));

        println!(
            "  [Relation 8K] total={}ms | rooms={} (abs={}, abs_ms={}ms, v_brk={}, r0_pro={}) | 0bit_frozen_mut={}",
            rel_total_ms,
            model.rooms.len(),
            abs_rooms.len(),
            abs_ms,
            total_v_brk,
            total_r0_pro,
            frozen_mut_total
        );
        println!("  [Stages (name, ms, cum_rooms, v_brk)] {:?}", stage_stats);
        println!("  [Auto R_0 ({})] {:?}", r0_list.len(), r0_list);
        println!(
            "  [Auto Promiscuous Combinators (non-R_0, total={})] top15={:?}",
            promiscuous_non_r0.len(),
            promiscuous_non_r0
                .iter()
                .take(15)
                .map(|(w, d, rc)| format!("{}({:.2},{}r)", w, d, rc))
                .collect::<Vec<_>>()
        );
        println!(
            "  [SE(3) + Active Discovery] se3={}ms (E:{}, F:{}, D:{}, P:{}) | refresh={}ms | joint_rels={} | b1_bridges={}",
            se3_ms,
            se3_stats.edge_count,
            se3_stats.face_count,
            se3_stats.drifted_count,
            se3_stats.point_only_pairs,
            ref_ms,
            model.assembled_joint_relations.len(),
            model.b1_latent_bridges.len()
        );

        // 4. 主动找关系自然涌现审计（2 房 vs 3/4/5 房真实样本抽查！）
        let mut by_depth: FxHashMap<usize, usize> = FxHashMap::default();
        for r in &model.assembled_joint_relations {
            *by_depth.entry(r.room_path.len()).or_insert(0) += 1;
        }
        let mut depth_sorted: Vec<(usize, usize)> = by_depth.into_iter().collect();
        depth_sorted.sort_by_key(|x| x.0);
        println!("  [Joint Discovery Depth Breakdown (rooms -> count)] {:?}", depth_sorted);
        println!("  [Sample Real 2-Room Active Pulls (top 8)]");
        for r in model
            .assembled_joint_relations
            .iter()
            .filter(|r| r.room_path.len() == 2)
            .take(8)
        {
            println!(
                "    {} -> {} | path={:?} via={:?} | d:{:.2}->{:.2} align={:.2}",
                r.from_star, r.to_star, r.room_path, r.via_anchors, r.initial_dist, r.pulled_dist, r.dipole_align
            );
        }
        println!("  [Sample Real 3+-Room Active Pulls (top 8)]");
        for r in model
            .assembled_joint_relations
            .iter()
            .filter(|r| r.room_path.len() >= 3)
            .take(8)
        {
            println!(
                "    {} -> {} | path={:?} via={:?} | d:{:.2}->{:.2} align={:.2}",
                r.from_star, r.to_star, r.room_path, r.via_anchors, r.initial_dist, r.pulled_dist, r.dipole_align
            );
        }
        if !model.b1_latent_bridges.is_empty() {
            println!("  [Sample Real B1 Latent Bridges (top 8)]");
            for b in model.b1_latent_bridges.iter().take(8) {
                println!(
                    "    {} -> {} | cos={:.3} score={:.3} shared_cids={:?}",
                    b.source_word, b.target_word, b.role_cosine, b.score, b.shared_outcome_rooms
                );
            }
        }

        // 5. 8 领域记忆保持率 + 路由延迟实测
        let mut global_pref_targets: FxHashMap<Vec<String>, FxHashSet<String>> = FxHashMap::default();
        for rm in &model.rooms {
            if rm.kind != RoomKind::ObjectiveOnly {
                continue;
            }
            for eff in &rm.sents {
                for t in 1..eff.len() {
                    global_pref_targets
                        .entry(eff[..t].to_vec())
                        .or_default()
                        .insert(eff[t].clone());
                }
            }
        }
        let mut total_queries = 0usize;
        let t_q = std::time::Instant::now();
        let mut eval_domain = |raw_list: &[String], max_n: usize| -> (usize, usize) {
            let mut aok = 0usize;
            let mut atot = 0usize;
            for s in raw_list.iter().take(max_n) {
                let raw_tok = model.tokenize_content(s);
                let mut found = None;
                'f: for rm in &model.rooms {
                    if rm.kind != RoomKind::ObjectiveOnly {
                        continue;
                    }
                    for (idx, rs) in rm.raw_sents.iter().enumerate() {
                        if rs == &raw_tok {
                            found = Some(rm.sents[idx].clone());
                            break 'f;
                        }
                    }
                }
                let Some(eff) = found else { continue; };
                if eff.len() < 2 {
                    continue;
                }
                let mut chosen = eff.len() - 1;
                for t in (1..eff.len()).rev() {
                    if global_pref_targets
                        .get(&eff[..t])
                        .map(|ts| ts.len() == 1)
                        .unwrap_or(false)
                    {
                        chosen = t;
                        break;
                    }
                }
                let pref = &eff[..chosen];
                let expected = &eff[chosen];
                let valid = global_pref_targets.get(pref);
                let hits = model.query_rooms_next(pref, None);
                total_queries += 1;
                let ok_any = hits
                    .first()
                    .map(|h| {
                        &h.1 == expected || valid.map(|ts| ts.contains(&h.1)).unwrap_or(false)
                    })
                    .unwrap_or(false);
                atot += 1;
                if ok_any {
                    aok += 1;
                }
            }
            (aok, atot)
        };

        let r_d1 = eval_domain(&d1_ev, d1_ev.len());
        let r_d2 = eval_domain(&d2_cau, d2_cau.len());
        let r_d4 = eval_domain(&d4_g1, d4_g1.len());
        let r_d5 = eval_domain(&d5_sj, 200);
        let r_d6 = eval_domain(&d6_zz, 200);
        let r_d7 = eval_domain(&d7_cs, 200);
        let r_d8 = eval_domain(&d8_nli, 200);
        let q_us = t_q.elapsed().as_micros() as f64 / total_queries.max(1) as f64;
        let d3_ok = d3_tr_paras
            .iter()
            .filter(|p| {
                let parts: Vec<&str> = p.split('。').map(|x| x.trim()).filter(|x| !x.is_empty()).collect();
                if parts.len() < 2 {
                    return false;
                }
                let ans = model.infer_closed_loop(parts[0], 4, false);
                ans.drafted_sentence.as_deref() == Some(format!("{}。", parts[1]).as_str())
            })
            .count();
        println!(
            "  [Retention @ 8K | q={:.1}us/q] D1:{}/{} D2:{}/{} D3:{}/{} D4:{}/{} D5(200):{}/{} D6(200):{}/{} D7(200):{}/{} D8(200):{}/{}",
            q_us,
            r_d1.0, r_d1.1,
            r_d2.0, r_d2.1,
            d3_ok, d3_tr_paras.len(),
            r_d4.0, r_d4.1,
            r_d5.0, r_d5.1,
            r_d6.0, r_d6.1,
            r_d7.0, r_d7.1,
            r_d8.0, r_d8.1
        );

        // 6. 5 领域 200 句零曝光盲考虚空拒答审计（打印任何误触发案例以诚实定位！）
        let cks_before_hold = model.rooms_checksum();
        let mut eval_hold = |tag: &str, list: &[String]| -> (usize, usize) {
            let mut ok = 0usize;
            let mut false_samples = Vec::new();
            for q in list {
                let ans = model.infer_closed_loop(q, 3, true);
                if ans.derived_words.is_empty() && ans.drafted_sentence.is_none() {
                    ok += 1;
                } else if false_samples.len() < 3 {
                    false_samples.push((
                        q.clone(),
                        ans.derived_words.clone(),
                        ans.trace.summary(),
                    ));
                }
            }
            if !false_samples.is_empty() {
                println!("    [Holdout FALSE-FIRE in {}] {:?}", tag, false_samples);
            }
            (ok, list.len())
        };
        let hv_ev = eval_hold("ev", &hold_ev);
        let hv_sj = eval_hold("sj", &hold_sj);
        let hv_zz = eval_hold("zz", &hold_zz);
        let hv_cs = eval_hold("cs", &hold_cs);
        let hv_g1 = eval_hold("g1", &hold_g1);
        let hold_mut = cks_before_hold
            .iter()
            .enumerate()
            .filter(|&(i, &ck)| model.rooms[i].exact_checksum() != ck)
            .count();
        let hv_ok = hv_ev.0 + hv_sj.0 + hv_zz.0 + hv_cs.0 + hv_g1.0;
        let hv_tot = hv_ev.1 + hv_sj.1 + hv_zz.1 + hv_cs.1 + hv_g1.1;
        println!(
            "  [5-Domain Blind Holdout Void] ev:{}/{} sj:{}/{} zz:{}/{} cs:{}/{} g1:{}/{} (tot:{}/{}={:.1}%) | 0bit_hold_mut={} hippo_0bit={}",
            hv_ev.0, hv_ev.1,
            hv_sj.0, hv_sj.1,
            hv_zz.0, hv_zz.1,
            hv_cs.0, hv_cs.1,
            hv_g1.0, hv_g1.1,
            hv_ok, hv_tot,
            100.0 * hv_ok as f64 / hv_tot.max(1) as f64,
            hold_mut,
            model.hippocampus_checksum() == hippo_ck
        );

        // 7. 灌入 8,000+ 句后的 10 道经典闭环探针核验
        let classic_probes = [
            ("Event-Seen-1", "周宁封林青为"),
            ("Event-Seen-2", "老赵封阿明为"),
            ("Causal-Up", "当一个人的职位上升，他手里的权力往往会"),
            ("Causal-Down", "当一个人的职位下降，他手里的权力往往会"),
            ("Physics-Warm", "如果气温升高，湖面的冰层"),
            ("Physics-Cold", "如果气温降低，湖面的冰层"),
            ("Transfer-Up", "学徒改任掌柜"),
            ("Transfer-Down", "掌柜改任学徒"),
            ("Transfer-Same", "学徒改任水手"),
            ("Holdout-Unseen", "刘邦封韩信为"),
        ];
        let mut classic_pass = 0usize;
        println!("  [Classic 10 Probes AFTER 8,000+ 8-Domain Ingestion]");
        for (tag, q) in &classic_probes {
            let ans = model.infer_closed_loop(q, 4, false);
            let ok = if *tag == "Holdout-Unseen" {
                ans.derived_words.is_empty() && ans.drafted_sentence.is_none()
            } else if *tag == "Causal-Up" {
                ans.phi.passed()
                    && ans
                        .drafted_sentence
                        .as_deref()
                        .map(|s| s.contains("增大"))
                        .unwrap_or(false)
            } else {
                ans.drafted_sentence.is_some() && ans.phi.passed()
            };
            if ok {
                classic_pass += 1;
            }
            println!(
                "    [{}] [{}] draft={:?} phi={} hops={}",
                if ok { "OK" } else { "MISS" },
                tag,
                ans.drafted_sentence,
                ans.phi.passed(),
                ans.trace.hops.len()
            );
        }

        // 8. 首个 8,000 句级 `DescentTrace` 3D 下潜连线束几何特征统计（为后续方程抽取奠定真实数据基石！）
        let mut traj_queries: Vec<String> = Vec::new();
        for src in [&d1_ev[..], &d2_cau[..], &d4_g1[..], &d5_sj[..], &d6_zz[..], &d7_cs[..], &d8_nli[..]] {
            for s in src.iter().take(60) {
                let chars: Vec<char> = s.trim_end_matches('。').chars().collect();
                if chars.len() >= 6 {
                    let cut = (chars.len() * 2 / 3).max(4);
                    traj_queries.push(chars[..cut].iter().collect());
                }
            }
        }
        for p in &d3_tr_paras {
            if let Some(first) = p.split('。').next() {
                traj_queries.push(first.trim().to_string());
            }
        }

        let mut hop_kind_counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut step_lens: Vec<f64> = Vec::new();
        let mut intra_turn_cos: Vec<f64> = Vec::new();
        let mut cross_turn_cos: Vec<f64> = Vec::new();
        let mut straightness_ratios: Vec<f64> = Vec::new();
        let mut multi_hop_trajs = 0usize;
        let mut active_trajs = 0usize;

        for q in &traj_queries {
            let ans = model.infer_closed_loop(q, 5, false);
            if ans.trace.hops.is_empty() {
                continue;
            }
            active_trajs += 1;
            let mut valid_vecs: Vec<(usize, [f64; 3])> = Vec::new();
            for h in &ans.trace.hops {
                *hop_kind_counts.entry(format!("{:?}", h.kind)).or_insert(0) += 1;
                let ln = super::galaxy_room::norm3(&h.delta_3d);
                if ln > 1e-6 {
                    step_lens.push(ln);
                    valid_vecs.push((h.room_id, h.delta_3d));
                }
            }
            if valid_vecs.len() >= 2 {
                multi_hop_trajs += 1;
                let mut sum_v = [0.0f64; 3];
                let mut sum_l = 0.0f64;
                for i in 0..valid_vecs.len() {
                    let v = valid_vecs[i].1;
                    sum_v[0] += v[0];
                    sum_v[1] += v[1];
                    sum_v[2] += v[2];
                    sum_l += super::galaxy_room::norm3(&v);
                    if i + 1 < valid_vecs.len() {
                        let c = dot3(&normalize3(v), &normalize3(valid_vecs[i + 1].1));
                        if valid_vecs[i].0 == valid_vecs[i + 1].0 {
                            intra_turn_cos.push(c);
                        } else {
                            cross_turn_cos.push(c);
                        }
                    }
                }
                if sum_l > 1e-6 {
                    straightness_ratios.push(super::galaxy_room::norm3(&sum_v) / sum_l);
                }
            }
        }
        let pct = |xs: &mut Vec<f64>, p: f64| -> f64 {
            if xs.is_empty() {
                return 0.0;
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            let idx = ((xs.len() - 1) as f64 * p).round() as usize;
            xs[idx.min(xs.len() - 1)]
        };
        let mean_of = |xs: &[f64]| -> f64 {
            if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 }
        };
        let mut hk_sorted: Vec<(String, usize)> = hop_kind_counts.into_iter().collect();
        hk_sorted.sort_by(|a, b| b.1.cmp(&a.1));

        println!("\n  [3D DescentTrace Geometric Trajectory Bundle Audit (queries={}, active={}, multi_hop={})]", traj_queries.len(), active_trajs, multi_hop_trajs);
        println!("    hop_kinds = {:?}", hk_sorted);
        println!(
            "    step_len ||delta_3d|| (n={}): mean={:.3} | p10={:.3} p25={:.3} p50={:.3} p75={:.3} p90={:.3}",
            step_lens.len(),
            mean_of(&step_lens),
            pct(&mut step_lens, 0.10),
            pct(&mut step_lens, 0.25),
            pct(&mut step_lens, 0.50),
            pct(&mut step_lens, 0.75),
            pct(&mut step_lens, 0.90)
        );
        let fwd_intra = intra_turn_cos.iter().filter(|&&c| c > 0.0).count();
        let str_intra = intra_turn_cos.iter().filter(|&&c| c > 0.5).count();
        let rev_intra = intra_turn_cos.iter().filter(|&&c| c < 0.0).count();
        println!(
            "    intra_room turn cos(d_t, d_{{t+1}}) (n={}): mean={:.3} p50={:.3} | fwd(>0)={:.1}% straight(>0.5)={:.1}% rev(<0)={:.1}%",
            intra_turn_cos.len(),
            mean_of(&intra_turn_cos),
            pct(&mut intra_turn_cos, 0.50),
            100.0 * fwd_intra as f64 / intra_turn_cos.len().max(1) as f64,
            100.0 * str_intra as f64 / intra_turn_cos.len().max(1) as f64,
            100.0 * rev_intra as f64 / intra_turn_cos.len().max(1) as f64
        );
        let fwd_cross = cross_turn_cos.iter().filter(|&&c| c > 0.0).count();
        println!(
            "    cross_room turn cos(d_t, d_{{t+1}}) (n={}): mean={:.3} p50={:.3} | fwd(>0)={:.1}%",
            cross_turn_cos.len(),
            mean_of(&cross_turn_cos),
            pct(&mut cross_turn_cos, 0.50),
            100.0 * fwd_cross as f64 / cross_turn_cos.len().max(1) as f64
        );
        println!(
            "    multi_hop straightness ||sum(d)||/sum(||d||) (n={}): mean={:.3} | p25={:.3} p50={:.3} p75={:.3}",
            straightness_ratios.len(),
            mean_of(&straightness_ratios),
            pct(&mut straightness_ratios, 0.25),
            pct(&mut straightness_ratios, 0.50),
            pct(&mut straightness_ratios, 0.75)
        );

        // 9. 用自身 3D 推理留一消融逻辑裁决「是否虚词」实测对照表（零硬编码百分比！）
        let t_loo = std::time::Instant::now();
        let spotlight = [
            "的", "了", "是", "在", "不", "一", "有", "这", "为", "和", "与", "就", "都", "而",
            "被", "什么", "要", "比", "因此", "人", "他", "国", "王", "大", "封", "任命", "队长",
            "职位", "权力", "冰层", "百姓", "债券", "忠",
        ];
        println!("\n  [Stage 0.5 Three-State Gate + LOO Causal Verdict @ 8K Rooms (ZERO hardcoded %)]");
        for &sw in &spotlight {
            let (ess, red, col) = model.eval_word_inference_redundancy(sw, 64);
            let verdict = if col > 0 {
                "SWITCH(collision)"
            } else if ess >= red {
                "CONTENT(ess>=red)"
            } else {
                "FILLER(red>ess)"
            };
            let gate_lbl = model
                .word_role_verdict(sw)
                .map(|r| r.label())
                .unwrap_or("None");
            println!(
                "      {:<4} | gate={:<7} | ess={:3} red={:3} col={:2} | loo={:<18} | r0={}",
                sw,
                gate_lbl,
                ess,
                red,
                col,
                verdict,
                model.r0_sponge_vocab.contains(sw)
            );
        }
        println!("    (LOO inference audit elapsed={}ms)", t_loo.elapsed().as_millis());
        println!("==========================================================================================");

        assert_eq!(frozen_mut_total, 0, "0-bit frozen room immutability violated!");
        assert_eq!(hold_mut, 0, "0-bit holdout zero-write violated!");
        assert_eq!(model.hippocampus_checksum(), hippo_ck, "Hippocampus 0-bit isolation violated!");
        assert_eq!(classic_pass, 10, "expected 10/10 classic probes after 8,000+ ingestion!");
        // 验证 Stage 0.5 虚词三态专项训练在 8K 真实规模下保住极性开关「不」与高频实词「人/他/国/王」不被 R_0 吞掉！
        assert!(
            !model.r0_sponge_vocab.contains("不"),
            "Switch word 不 must be shielded from R_0 after Stage 0.5!"
        );
        for &shielded in &["人", "他", "国", "王"] {
            assert!(
                !model.r0_sponge_vocab.contains(shielded),
                "Content word {} must be shielded from R_0 after Stage 0.5!",
                shielded
            );
        }
    }

    #[test]
    fn m_t17_dedicated_function_word_curriculum_three_state_protection_and_online_lesson() {
        let mut cfg = HermitCrabModelConfig::default();
        cfg.seed = 31;
        let mut model = HermitCrabModel::new(cfg);

        // Stage 0: 轻量海马体地基
        let base_sents: Vec<String> = vec![
            "如果气温升高，湖面的冰层变薄了。".into(),
            "如果气温降低，湖面的冰层变厚了。".into(),
            "气温升高，冰层不变薄。".into(),
            "周宁封林青为队长。".into(),
            "周宁没有封林青为队长。".into(),
            "秦国强盛。".into(),
            "汉国强盛。".into(),
            "王下令出征。".into(),
            "人喝水。".into(),
            "他看书。".into(),
        ];
        let _ = model.train_hippocampus_foundation(&base_sents, &base_sents, 10, 10);

        // Stage 0.5: 加载自然语言对比课程单独训练虚词三态门控（零硬编码停用词！）
        let lessons = crate::hippocampus_v2::function_gate::load_curriculum_tsv(
            std::path::Path::new("../data/function_word_curriculum.tsv"),
        );
        let fw_rep = model.train_function_word_curriculum(&lessons, 60);
        println!(
            "[M-T17 STAGE0.5] lessons={} ex={} (G:{} S:{} C:{}) ctx_acc={:.3} comb_acc={:.3}",
            fw_rep.lessons,
            fw_rep.extracted_examples,
            fw_rep.glue_examples,
            fw_rep.switch_examples,
            fw_rep.content_examples,
            fw_rep.ctx_only_acc,
            fw_rep.combined_acc
        );
        assert!(fw_rep.combined_acc >= 0.95);
        assert!(fw_rep.ctx_only_acc >= 0.85);

        // 1. 三态精准区分：Glue vs Switch vs Content
        for &g in &["的", "了", "在", "是", "和"] {
            assert_eq!(
                model.word_role_verdict(g),
                Some(WordRoleClass::Glue),
                "expected {} -> Glue",
                g
            );
        }
        for &sw in &["不", "没", "没有", "把", "被", "正在", "已经", "如果", "因为"] {
            assert_eq!(
                model.word_role_verdict(sw),
                Some(WordRoleClass::Switch),
                "expected {} -> Switch",
                sw
            );
        }
        for &c in &["人", "他", "国", "王", "大", "队长", "冰层", "债券"] {
            assert_eq!(
                model.word_role_verdict(c),
                Some(WordRoleClass::Content),
                "expected {} -> Content",
                c
            );
        }

        // 2. 流式喂入含大量重复「的/了/不/没有/人/他/国/王」的句子，验证：
        //    - 海马体 + FunctionWordGate 全程 0-bit 不动；
        //    - Glue（的/了）干净进 R_0；
        //    - Switch（不/没有）与 Content（人/他/国/王）绝不被 R_0 吞掉！
        let hippo_ck = model.hippocampus_checksum();
        let stream: Vec<String> = vec![
            "如果气温升高，湖面的冰层变薄了。".into(),
            "如果气温升高，湖面的冰层不变薄了。".into(),
            "周宁封林青为队长。".into(),
            "周宁没有封林青为队长。".into(),
            "人在国里看书了。".into(),
            "他在国里下令了。".into(),
            "王在国里赏赐了。".into(),
            "大国的人都来了。".into(),
            "大王的书在桌上了。".into(),
            "他和人去了。".into(),
        ];
        let _ = model.learn_stream_batch(&stream);
        model.freeze_all_rooms();
        let rooms_ck_before_online = model.rooms_checksum();

        assert_eq!(
            model.hippocampus_checksum(),
            hippo_ck,
            "Hippocampus + FunctionWordGate must remain 0-bit frozen during relation streaming!"
        );
        assert!(
            model.r0_sponge_vocab.contains("的") && model.r0_sponge_vocab.contains("了"),
            "trained Glue words 的/了 must enter R_0 cleanly! got {:?}",
            model.r0_sponge_vocab
        );
        for &shielded in &["不", "没有", "人", "他", "国", "王"] {
            assert!(
                !model.r0_sponge_vocab.contains(shielded),
                "Switch/Content word {} must NEVER enter R_0! got {:?}",
                shielded,
                model.r0_sponge_vocab
            );
        }

        // 3. 在线增量单课补训：给从未入课的新虚词「之」喂 1 条 OMIT 对比课，立刻学会 Glue 且已有冻结关系房 0-bit 不动！
        assert!(model.hippocampus.function_gate.lexical_counts("之").is_none());
        let added = model.learn_function_word_lesson(
            &FunctionWordLesson::OmitEquiv {
                full: "春风之暖。".into(),
                omitted: "春风暖。".into(),
            },
            20,
        );
        assert_eq!(added, 1);
        assert_eq!(
            model.word_role_verdict("之"),
            Some(WordRoleClass::Glue),
            "online incremental lesson should immediately teach 之 -> Glue!"
        );
        assert_eq!(
            model.rooms_checksum(),
            rooms_ck_before_online,
            "online FunctionWordGate lesson must keep frozen 3D rooms strictly 0-bit untouched!"
        );
    }
}
