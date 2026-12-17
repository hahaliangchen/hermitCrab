//! 关系网络 V2（严格按 `docs/HERMITCRAB_MODEL_DESIGN.md` 主干干净搭建，完全隔离旧主链）。
//!
//! 完整链路：
//! 1. 单向消费 `hippocampus_v2`（只读切词与造句，**绝不反哺改写海马体权重**）；
//! 2. 冷启动动态大矩阵（`cold_matrix.rs`）：整句拉扯 + O(n) 留一去成分，落位后立刻 `clear()` 退场；
//! 3. `3×6`（饱和可横扩 `3×12`）非对称 Q/K 关系房（`room.rs`）：无冲突适度复合同房，两道几何 V 型冲突阀门刹车并 0-bit 回滚旧房；
//! 4. 客观词动态 `+3D` 累加 + 恒定 3 维关系词（支持多父上指链表）+ B1 对齐排座动态大矩阵（`network.rs`）；
//! 5. 推理闭环：接收海马体「造句 + 蒙答案」草稿，用关系房 Q/K 实地验证——匹配留下、不匹配删掉（`forbidden_words`）再让海马体造句。

pub mod cold_matrix;
#[cfg(test)]
mod galaxy_exp;
pub mod inference;
pub mod network;
#[cfg(test)]
mod plan_a_exp;
pub mod room;

use crate::hippocampus_v2::episodic::{RealizeRequest, RealizeResult};
use crate::hippocampus_v2::HippocampusV2;
use cold_matrix::{ColdMatrixConfig, ColdSentenceAnalysis, ColdStartBigMatrix};
use network::{
    climb_to_top_relations, B1DynamicMatrix, B1InferenceResult, ObjectiveWord, RelationWord,
};
use room::{AdmitOutcome, RelationRoom, RoomConfig, VConflictReason};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Debug, Clone)]
pub struct RelationV2Config {
    pub cold_cfg: ColdMatrixConfig,
    pub room_cfg: RoomConfig,
    pub seed: u64,
    /// 是否在新建房共享 ≥ 2 个非共线接口词时启用双侧接口钉住（默认 true；保留开关供单因素对照）
    pub enable_bilateral_pin: bool,
    /// 是否启用 Round 19 验证通过的 `R_0` 公共虚词收容房（零停用词表，复用 `pos_margin` 无参边界 + 按需提拔）
    pub use_r0_sponge: bool,
}

impl Default for RelationV2Config {
    fn default() -> Self {
        Self {
            cold_cfg: ColdMatrixConfig::default(),
            room_cfg: RoomConfig::default(),
            seed: 20261217,
            enable_bilateral_pin: true,
            use_r0_sponge: true,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PlacementRecord {
    pub sentence: String,
    pub core_tokens: Vec<String>,
    pub observer_fillers: Vec<String>,
    pub assigned_room_id: usize,
    pub opened_new_room: bool,
    pub expanded_to_3x12: bool,
    pub v_conflicts_encountered: Vec<(usize, VConflictReason)>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BatchIngestReport {
    pub placements: Vec<PlacementRecord>,
    pub total_rooms: usize,
    pub total_objective_words: usize,
    pub total_relation_words: usize,
    pub cold_matrix_cleared: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DraftVerifyLoopResult {
    pub accepted: bool,
    pub final_sentence: String,
    pub verified_room_id: Option<usize>,
    pub verify_score: f64,
    pub rounds: usize,
    pub rejected_guesses: Vec<String>,
    pub history: Vec<(RealizeResult, Option<(usize, f64)>)>,
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct OverlapConsolidationReport {
    pub inspected_pairs: usize,
    pub merged_rooms: usize,
    pub rival_boundaries_sharpened: usize,
}

#[derive(Debug, Clone)]
pub struct RelationNetworkV2 {
    pub cfg: RelationV2Config,
    pub cold_matrix: ColdStartBigMatrix,
    pub rooms: Vec<RelationRoom>,
    pub relation_words: Vec<RelationWord>,
    pub objective_words: FxHashMap<String, ObjectiveWord>,
    pub b1_matrix: B1DynamicMatrix,
    /// 记录被留一去成分或 R_0 收容房归入观察席的高频捧场词出现次数（仅观察，不写死停用词表）
    pub observer_filler_counts: FxHashMap<String, usize>,
    /// Wave-1 增量句频统计（只从已喂入批次累计，永不偷看未来阶段）
    pub word_df: FxHashMap<String, usize>,
    /// 增量共现邻居频次表（用于计算跨语境有效邻居广度 `E_w = exp(H_w)`，零硬编码词表区分「到处捧场的虚词」与「领域高频主角」）
    pub word_cooccur: FxHashMap<String, FxHashMap<String, usize>>,
    /// 无参熟悉度 `b_w = max(0, ln(df_w / mean_df))`
    pub word_base_b: FxHashMap<String, f64>,
    /// 无参跨语境广度 `d_w = max(0, ln(exp(H_w) / mean_exp_H))`
    pub word_dispersion_d: FxHashMap<String, f64>,
    /// `R_0` 公共虚词收容房词池（同时跨过 `b_w >= pos_margin` 且 `d_w >= pos_margin` 的跨主题遍在词；严禁参与主题路由、跨房架桥与汇聚抽象）
    pub r0_sponge_vocab: FxHashSet<String>,
    /// 统计 `R_0` 按需提拔（缺词保底或冲突对称差提拔）发生次数
    pub r0_promotions: usize,
}

impl RelationNetworkV2 {
    pub fn new(cfg: RelationV2Config) -> Self {
        let cold_matrix = ColdStartBigMatrix::new(cfg.cold_cfg.clone());
        let b1_matrix = B1DynamicMatrix::new(cfg.seed);
        Self {
            cfg,
            cold_matrix,
            rooms: Vec::new(),
            relation_words: Vec::new(),
            objective_words: FxHashMap::default(),
            b1_matrix,
            observer_filler_counts: FxHashMap::default(),
            word_df: FxHashMap::default(),
            word_cooccur: FxHashMap::default(),
            word_base_b: FxHashMap::default(),
            word_dispersion_d: FxHashMap::default(),
            r0_sponge_vocab: FxHashSet::default(),
            r0_promotions: 0,
        }
    }

    #[inline]
    pub fn is_r0_sponge_word(&self, w: &str) -> bool {
        self.cfg.use_r0_sponge && self.r0_sponge_vocab.contains(w)
    }

    /// 增量更新 Wave-1 双条件无参指标并维护 `R_0` 公共虚词收容房（零人工停用词表、零新增超参）：
    /// 1. 词频熟悉度 `b_w = max(0, ln(df_w / mean_df))`（出现多不多）；
    /// 2. 跨语境有效邻居广度 `d_w = max(0, ln(exp(H_w) / mean_exp_H))`（共现伙伴散不散）。
    /// 只有双维度同时跨过房内零剩余惊奇线 `pos_margin` 的词才默认收入 `R_0`，从而保住高频但语境集中的领域主角（如「职位/权力/船长」）。
    fn update_wave1_familiarity(&mut self, batch: &[(String, Vec<String>)]) {
        for (_, toks) in batch {
            let mut uniq: Vec<&str> = Vec::new();
            let mut seen: FxHashSet<&str> = FxHashSet::default();
            for t in toks {
                let s = t.trim();
                if s.is_empty()
                    || s.chars()
                        .all(crate::hippocampus_v2::bootstrap_seg::is_boundary_punct)
                {
                    continue;
                }
                if seen.insert(s) {
                    uniq.push(s);
                }
            }
            for &w in &uniq {
                *self.word_df.entry(w.to_string()).or_insert(0) += 1;
            }
            for i in 0..uniq.len() {
                let wi = uniq[i];
                let nb_map = self.word_cooccur.entry(wi.to_string()).or_default();
                for (j, &wj) in uniq.iter().enumerate() {
                    if i != j {
                        *nb_map.entry(wj.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
        let seen_cnt = self.word_df.len().max(1);
        let sum_df: usize = self.word_df.values().sum();
        let mean_df = (sum_df as f64) / (seen_cnt as f64);

        // 计算每个词的跨语境有效邻居数 E_w = exp(H_w) 及其全词表均值 mean_eff
        let mut eff_map: FxHashMap<String, f64> = FxHashMap::default();
        let mut sum_eff = 0.0f64;
        for w in self.word_df.keys() {
            let eff = if let Some(nbs) = self.word_cooccur.get(w) {
                let tot: usize = nbs.values().sum();
                if tot == 0 {
                    1.0
                } else {
                    let tot_f = tot as f64;
                    let mut h = 0.0f64;
                    for &c in nbs.values() {
                        if c > 0 {
                            let p = (c as f64) / tot_f;
                            h -= p * p.ln();
                        }
                    }
                    h.exp()
                }
            } else {
                1.0
            };
            sum_eff += eff;
            eff_map.insert(w.clone(), eff);
        }
        let mean_eff = sum_eff / (seen_cnt as f64);

        let r0_threshold = self.cfg.room_cfg.pos_margin;
        self.r0_sponge_vocab.clear();
        for (w, &df) in &self.word_df {
            let bw = if df > 0 && mean_df > 1e-9 {
                ((df as f64) / mean_df).ln().max(0.0)
            } else {
                0.0
            };
            let eff = eff_map.get(w).copied().unwrap_or(1.0);
            let dw = if mean_eff > 1e-9 {
                (eff / mean_eff).ln().max(0.0)
            } else {
                0.0
            };
            self.word_base_b.insert(w.clone(), bw);
            self.word_dispersion_d.insert(w.clone(), dw);
            if self.cfg.use_r0_sponge && bw >= r0_threshold && dw >= r0_threshold {
                self.r0_sponge_vocab.insert(w.clone());
            }
        }
    }

    /// 按 `R_0` 收容房与单房提拔列表过滤句子核心词序，保留相对词序；
    /// 若剥离 `R_0` 后剩余词 `< 2`，自动按最低熟悉度 `b_w` 保底提拔，返回 `(filtered, parked, deficit_promoted)`。
    fn filter_core_with_r0(
        &self,
        raw_core: &[String],
        room_promoted: &FxHashSet<String>,
    ) -> (Vec<String>, Vec<String>, Vec<String>) {
        if !self.cfg.use_r0_sponge || self.r0_sponge_vocab.is_empty() {
            return (raw_core.to_vec(), Vec::new(), Vec::new());
        }
        let mut keep_flags: Vec<bool> = raw_core
            .iter()
            .map(|t| !self.r0_sponge_vocab.contains(t) || room_promoted.contains(t))
            .collect();
        let mut deficit_promoted = Vec::new();
        while keep_flags.iter().filter(|&&k| k).count() < 2 {
            // 找尚未保留的 R_0 词里熟悉度 b_w 最低的一个做缺词保底提拔
            let next_idx = raw_core
                .iter()
                .enumerate()
                .filter(|(i, _)| !keep_flags[*i])
                .min_by(|(_, a), (_, b)| {
                    let ba = self.word_base_b.get(*a).copied().unwrap_or(0.0);
                    let bb = self.word_base_b.get(*b).copied().unwrap_or(0.0);
                    ba.total_cmp(&bb).then_with(|| a.cmp(b))
                })
                .map(|(i, _)| i);
            let Some(idx) = next_idx else {
                break;
            };
            let w = raw_core[idx].clone();
            for (i, t) in raw_core.iter().enumerate() {
                if *t == w {
                    keep_flags[i] = true;
                }
            }
            deficit_promoted.push(w);
        }
        let mut filtered = Vec::new();
        let mut parked = Vec::new();
        for (i, t) in raw_core.iter().enumerate() {
            if keep_flags[i] {
                filtered.push(t.clone());
            } else {
                parked.push(t.clone());
            }
        }
        (filtered, parked, deficit_promoted)
    }

    /// 冲突按需提拔：找房内与当前句冲突最大的竞争旧句，提取两句 `R_0` 词集合的**对称差**（共同都有的遍在捧场词如「了」严格不提拔！），
    /// 返回其中熟悉度 `b_w` 最低的区分性开关词（如「不/没」）。
    fn pick_r0_diff_promos(&self, rid: usize, cand_raw: &[String], cand_filtered: &[String]) -> Vec<String> {
        let room = &self.rooms[rid];
        if room.raw_core_sentences.is_empty() {
            return Vec::new();
        }
        let cand_set: FxHashSet<&str> = cand_filtered.iter().map(|s| s.as_str()).collect();
        // 优先找同剥离前缀互斥的竞争旧句，其次找内容词重叠最多的旧句
        let mut best_rival: Option<usize> = None;
        let mut best_key: (u8, usize) = (0, 0);
        for (idx, rs) in room.sentences.iter().enumerate() {
            let same_prefix = rs.len() == cand_filtered.len()
                && rs.len() >= 2
                && rs[..rs.len() - 1] == cand_filtered[..cand_filtered.len() - 1]
                && rs.last() != cand_filtered.last();
            let ov = rs.iter().filter(|t| cand_set.contains(t.as_str())).count();
            let key = (if same_prefix { 2 } else { 1 }, ov);
            if best_rival.is_none() || key > best_key {
                best_key = key;
                best_rival = Some(idx);
            }
        }
        let Some(rival_idx) = best_rival else {
            return Vec::new();
        };
        let rival_raw = &room.raw_core_sentences[rival_idx];
        let set_a: FxHashSet<&str> = cand_raw.iter().map(|s| s.as_str()).collect();
        let set_b: FxHashSet<&str> = rival_raw.iter().map(|s| s.as_str()).collect();

        // 计算在房间全部句子里是否“句句都有”（若每句都有则是纯捧场词，绝不提拔）
        let total_with_cand = room.raw_core_sentences.len() + 1;
        let count_in_all = |w: &str| -> usize {
            let old_c = room
                .raw_core_sentences
                .iter()
                .filter(|s| s.iter().any(|t| t == w))
                .count();
            old_c + usize::from(set_a.contains(w))
        };

        let pick_side = |src: &FxHashSet<&str>, other: &FxHashSet<&str>| -> Option<String> {
            src.difference(other)
                .copied()
                .filter(|&w| {
                    self.r0_sponge_vocab.contains(w)
                        && !room.promoted_r0_words.contains(w)
                        && count_in_all(w) < total_with_cand
                })
                .min_by(|&x, &y| {
                    let bx = self.word_base_b.get(x).copied().unwrap_or(0.0);
                    let by = self.word_base_b.get(y).copied().unwrap_or(0.0);
                    bx.total_cmp(&by).then_with(|| x.cmp(y))
                })
                .map(|s| s.to_string())
        };

        let mut out = Vec::new();
        if let Some(w) = pick_side(&set_a, &set_b) {
            out.push(w);
        }
        if let Some(w) = pick_side(&set_b, &set_a) {
            if !out.contains(&w) {
                out.push(w);
            }
        }
        out
    }

    /// 批量喂数据（通过已训好的海马体地基单向切词 → 冷启动大矩阵拉扯与留一去成分 → 装房与 V 型刹车 → 结晶 3D 关系词 → 大矩阵清场）。
    pub fn ingest_batch_from_hippocampus(
        &mut self,
        hippo: &HippocampusV2,
        raw_sentences: &[String],
    ) -> BatchIngestReport {
        let mut tokenized = Vec::with_capacity(raw_sentences.len());
        for s in raw_sentences {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }
            let read_out = hippo.read_sentence(trimmed);
            tokenized.push((trimmed.to_string(), read_out.tokens));
        }
        self.ingest_tokenized_batch(&tokenized)
    }

    /// 段落级多句因果喂入（缺口 ③）：保留同一段/同一故事内的相邻句时序关系，不再按句号 `。` 拆成孤立碎片。
    /// - 单句段落：按单句喂入；
    /// - 短多句因果段（如「学徒改任掌柜。职级提高了。」，总有效词数 ≤ 10）：作为整段复合因果序一次喂入，
    ///   由现有 V 型冲突刹车自然按结果分房（提高房 / 降低房 / 不变房）；
    /// - 较长多句段（> 10 词）：保留各单句并线性串联 `O(k)` 相邻短句对（严禁 `O(k²)` 两两组合）。
    pub fn ingest_paragraphs_from_hippocampus(
        &mut self,
        hippo: &HippocampusV2,
        raw_paragraphs: &[String],
    ) -> BatchIngestReport {
        let mut parsed_paras: Vec<Vec<(String, Vec<String>)>> = Vec::with_capacity(raw_paragraphs.len());
        for para in raw_paragraphs {
            let mut clauses = Vec::new();
            for part in para.split('。') {
                let t = part.trim();
                if t.chars().count() < 2 {
                    continue;
                }
                let full = format!("{}。", t);
                let read_out = hippo.read_sentence(&full);
                clauses.push((full, read_out.tokens));
            }
            if !clauses.is_empty() {
                parsed_paras.push(clauses);
            }
        }
        self.ingest_tokenized_paragraphs(&parsed_paras)
    }

    /// 接收已按段落分组、且切好词的句子批执行跨句因果落位（纯包含关系混合房架构，零硬编码、零 `O(k²)` 组合）：
    /// 1. 先将每条子句按原有链路落位到干净的纯客观词叶房（如 `学徒改任掌柜`、`职级提高了` -> `@R_up`、`职级降低了` -> `@R_down`）；
    /// 2. 对多句段落中的每对相邻因果句 `(C_i, C_{i+1})`（严格 `O(k)`），直接用后句落位后的 3D 关系词 `@R_{next}`
    ///    构造混合包含因果序列 `[C_i核心词..., @R_{next}]` 落位到上层混合房（由现有 V 型冲突刹车与逆序负例自动区分正反因果方向），
    ///    并挂好 `@R_{next} -> 混合因果房` 的无环上指包含链！
    pub fn ingest_tokenized_paragraphs(
        &mut self,
        paragraphs: &[Vec<(String, Vec<String>)>],
    ) -> BatchIngestReport {
        // 阶段 1：收集全部独立子句并落位到纯客观词叶房，记录每条子句对应的落位房间与有效核心词
        let mut clause_batch: Vec<(String, Vec<String>)> = Vec::new();
        let mut para_spans: Vec<(usize, usize)> = Vec::with_capacity(paragraphs.len());
        for clauses in paragraphs {
            let start = clause_batch.len();
            for cl in clauses {
                clause_batch.push(cl.clone());
            }
            para_spans.push((start, clause_batch.len()));
        }

        let mut report = self.ingest_tokenized_batch(&clause_batch);

        // 阶段 2：整段整枝跨句因果（绝不做 C(k,2) 两两组合，也不把长段拆成两句碎片！）：
        // 每段 `[C_0, C_1, ..., C_{k-1}]`（k >= 2）直接构成一条完整包含链 `[C_0核心词..., @R_1, @R_2, ...]`
        let mut causal_patterns: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
        for (start, end) in para_spans {
            if end <= start + 1 {
                continue;
            }
            let prem_core = report.placements[start].core_tokens.clone();
            let prem_rid = report.placements[start].assigned_room_id;
            if prem_core.len() < 2 {
                continue;
            }
            let mut pat = prem_core;
            let mut cons_rids: Vec<usize> = Vec::new();
            for idx in (start + 1)..end {
                let cons_core = report.placements[idx].core_tokens.clone();
                let mut cons_rid = report.placements[idx].assigned_room_id;
                if cons_core.len() < 2 || cons_rid == prem_rid {
                    continue;
                }
                // 若后果子句（如「职级没有变」）恰好并入了一间多句杂房（如含 Stage-1 其他句），
                // 则为该独立后果事实分配/复用专属单句叶房，确保 `@R_cons` 语义唯一无混叠！
                if self.rooms[cons_rid].sentences.len() > 1 {
                    if let Some(existing_exact) = self.rooms.iter().position(|r| {
                        r.sentences.len() == 1 && r.sentences[0] == cons_core
                    }) {
                        cons_rid = existing_exact;
                    } else {
                        let new_cons_rid = self.rooms.len();
                        let cons_room = RelationRoom::new_with_context(
                            new_cons_rid,
                            cons_core.clone(),
                            cons_core.clone(),
                            FxHashSet::default(),
                            self.cfg.seed,
                            self.cfg.room_cfg.clone(),
                            Some(&self.word_base_b),
                        );
                        let rel_v = cons_room.relation_vec3;
                        self.rooms.push(cons_room);
                        self.relation_words
                            .push(RelationWord::new(new_cons_rid, new_cons_rid, rel_v));
                        self.sync_room_to_graph(new_cons_rid);
                        cons_rid = new_cons_rid;
                    }
                }
                if cons_rids.last() != Some(&cons_rid) {
                    pat.push(inference::rel_token(cons_rid));
                    cons_rids.push(cons_rid);
                }
            }
            if !cons_rids.is_empty() {
                causal_patterns.push((pat, cons_rids));
            }
        }

        for (pat, cons_rids) in causal_patterns {
            self.admit_mixed_causal_pattern(pat, &cons_rids);
        }

        report.total_rooms = self.rooms.len();
        report.total_objective_words = self.objective_words.len();
        report.total_relation_words = self.relation_words.len();
        report
    }

    /// 将一条整段跨句因果混合包含序列 `[前提核心词..., @R_1, ...]` 装入兼容的 `Mixed` 因果房（绝不污染纯客观词叶房），
    /// 遇 V 型冲突自动 0-bit 回滚并另开新混合房，同步挂好所有 `@R_i -> causal_rid` 的无环包含链。
    fn admit_mixed_causal_pattern(&mut self, pattern: Vec<String>, child_rel_ids: &[usize]) -> usize {
        let mut cand_mixed: Vec<(usize, usize)> = self
            .rooms
            .iter()
            .enumerate()
            .filter(|(rid, _)| self.room_containment_kind(*rid) == inference::ContainmentKind::Mixed)
            .map(|(rid, r)| (rid, r.shared_words(&pattern).len()))
            .filter(|&(_, sh)| sh > 0)
            .collect();
        cand_mixed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for (rid, _) in cand_mixed {
            if let AdmitOutcome::Merged { .. } =
                self.rooms[rid].try_admit_with_context(pattern.clone(), pattern.clone(), None)
            {
                for &cid in child_rel_ids {
                    self.link_relation_parent(cid, rid);
                }
                self.sync_mixed_room_to_graph(rid);
                return rid;
            }
        }

        let new_rid = self.rooms.len();
        let room = RelationRoom::new(new_rid, pattern, self.cfg.seed, self.cfg.room_cfg.clone());
        let rel_vec3 = room.relation_vec3;
        self.rooms.push(room);
        self.relation_words
            .push(RelationWord::new(new_rid, new_rid, rel_vec3));
        for &cid in child_rel_ids {
            self.link_relation_parent(cid, new_rid);
        }
        self.sync_mixed_room_to_graph(new_rid);
        new_rid
    }

    /// 同步混合包含房内的具体客观词（跳过 `@R` 内部符号）与本房 3D 关系词到链表。
    fn sync_mixed_room_to_graph(&mut self, room_id: usize) {
        let room = &self.rooms[room_id];
        if let Some(rw) = self.relation_words.get_mut(room_id) {
            rw.vec3 = room.relation_vec3;
        }
        let obj_words: Vec<String> = room
            .word_vecs
            .keys()
            .filter(|w| inference::parse_rel_token(w).is_none())
            .cloned()
            .collect();
        for w in obj_words {
            if let Some(coord3) = self.rooms[room_id].word_3d_coord(&w) {
                let ow = self
                    .objective_words
                    .entry(w.clone())
                    .or_insert_with(|| ObjectiveWord::new(w));
                ow.attach_relation(room_id, coord3);
            }
        }
    }

    /// 局部高重叠房展开重整（严格零 `O(R²)` 全库扫描，顺着客观词 `parent_relations` 链表局部发现重叠邻房）：
    /// - 仅对同类型、共享非 `R_0` 实词 `≥ 2` 且重叠密度 `|V_a ∩ V_b| / min(|V_a|, |V_b|) >= min_overlap_ratio` 的局部房对触发；
    /// - **出路 A（无冲突碎片合并）**：拍快照将 `R_b` 展开并入 `R_a` 联合重算，全部旧句零损且尾词 Top-1 保持则合并成 1 间大房；
    /// - **出路 B（真 V 型互斥 / 主被动冤家）**：0-bit 回滚保持独立分房，并互把对方投影句序用统一相对排斥力推远，从此互不抢答！
    /// - 全库其余无关旧房严格 0-bit 不动。
    pub fn consolidate_overlapping_rooms(
        &mut self,
        min_overlap_ratio: f64,
    ) -> OverlapConsolidationReport {
        let mut rep = OverlapConsolidationReport::default();

        // 1. 零 O(R²)：仅顺着参与 ≥ 2 间房的非 R_0 客观词链表累计邻房共享词数
        let mut pair_shared: FxHashMap<(usize, usize), usize> = FxHashMap::default();
        for (w, ow) in &self.objective_words {
            if self.is_r0_sponge_word(w) || ow.parent_relations.len() < 2 {
                continue;
            }
            let rids: Vec<usize> = ow
                .parent_relations
                .iter()
                .copied()
                .filter(|&r| r < self.rooms.len() && !self.rooms[r].sentences.is_empty())
                .collect();
            for i in 0..rids.len() {
                for j in (i + 1)..rids.len() {
                    let (a, b) = if rids[i] < rids[j] {
                        (rids[i], rids[j])
                    } else {
                        (rids[j], rids[i])
                    };
                    if self.room_containment_kind(a) == self.room_containment_kind(b) {
                        *pair_shared.entry((a, b)).or_insert(0) += 1;
                    }
                }
            }
        }

        // 计算每间活跃房的非 R_0 实词数，筛出高重叠密度局部房对并按共享词数降序处理
        let mut high_overlap: Vec<(usize, f64, usize, usize)> = Vec::new();
        for ((ra, rb), sh) in pair_shared {
            if sh < 2 {
                continue;
            }
            let va = self.rooms[ra]
                .word_vecs
                .keys()
                .filter(|w| inference::parse_rel_token(w).is_none() && !self.is_r0_sponge_word(w))
                .count();
            let vb = self.rooms[rb]
                .word_vecs
                .keys()
                .filter(|w| inference::parse_rel_token(w).is_none() && !self.is_r0_sponge_word(w))
                .count();
            let min_v = va.min(vb);
            if min_v == 0 {
                continue;
            }
            let ratio = (sh as f64) / (min_v as f64);
            if ratio >= min_overlap_ratio {
                high_overlap.push((sh, ratio, ra, rb));
            }
        }
        high_overlap.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        let mut retired: FxHashSet<usize> = FxHashSet::default();
        for (_, _, ra, rb) in high_overlap {
            if retired.contains(&ra) || retired.contains(&rb) {
                continue;
            }
            if self.rooms[ra].sentences.is_empty() || self.rooms[rb].sentences.is_empty() {
                continue;
            }
            // 不合并已被其他跨房接口钉住的专属单句后果房
            if self.rooms[ra].sentences.len() == 1
                && self.relation_words.get(ra).map(|rw| !rw.parent_relations.is_empty()).unwrap_or(false)
            {
                continue;
            }
            if self.rooms[rb].sentences.len() == 1
                && self.relation_words.get(rb).map(|rw| !rw.parent_relations.is_empty()).unwrap_or(false)
            {
                continue;
            }
            rep.inspected_pairs += 1;

            // 出路 A：拍快照，尝试将 rb 的句子全部展开并入 ra
            let snap_ra = self.rooms[ra].clone();
            let rb_sents = self.rooms[rb].sentences.clone();
            let rb_raws = self.rooms[rb].raw_core_sentences.clone();
            let mut all_merged = true;
            for (idx, s) in rb_sents.iter().enumerate() {
                let raw = rb_raws.get(idx).cloned().unwrap_or_else(|| s.clone());
                match self.rooms[ra].try_admit_with_context(
                    s.clone(),
                    raw,
                    Some(&self.word_base_b),
                ) {
                    AdmitOutcome::Merged { .. } => {}
                    AdmitOutcome::RejectedVConflict(_) => {
                        all_merged = false;
                        break;
                    }
                }
            }

            if all_merged {
                // 合并成功：退役 rb，把客观词链表里指向 rb 的指针重定向到 ra，无关旧房 0-bit 不动！
                retired.insert(rb);
                self.rooms[rb].sentences.clear();
                self.rooms[rb].raw_core_sentences.clear();
                self.rooms[rb].word_vecs.clear();
                for ow in self.objective_words.values_mut() {
                    ow.parent_relations.retain(|&r| r != rb);
                    ow.slices.retain(|&(r, _)| r != rb);
                }
                if self.room_containment_kind(ra) == inference::ContainmentKind::ObjectiveOnly {
                    self.sync_room_to_graph(ra);
                } else {
                    self.sync_mixed_room_to_graph(ra);
                }
                rep.merged_rooms += 1;
            } else {
                // 出路 B：真 V 型冲突 / 冤家房 -> 0-bit 回滚 ra，保持分房并互划静默边界！
                self.rooms[ra] = snap_ra;
                let ra_sents = self.rooms[ra].sentences.clone();
                let ok_a = self.rooms[ra].reinforce_against_rival_sentences(&rb_sents, 40);
                let ok_b = self.rooms[rb].reinforce_against_rival_sentences(&ra_sents, 40);
                if ok_a {
                    if self.room_containment_kind(ra) == inference::ContainmentKind::ObjectiveOnly {
                        self.sync_room_to_graph(ra);
                    } else {
                        self.sync_mixed_room_to_graph(ra);
                    }
                    rep.rival_boundaries_sharpened += 1;
                }
                if ok_b {
                    if self.room_containment_kind(rb) == inference::ContainmentKind::ObjectiveOnly {
                        self.sync_room_to_graph(rb);
                    } else {
                        self.sync_mixed_room_to_graph(rb);
                    }
                    rep.rival_boundaries_sharpened += 1;
                }
            }
        }
        rep
    }

    /// 直接接收已切好词的句子批执行冷启动/增量落位（便于隔离单测与复用）。
    pub fn ingest_tokenized_batch(&mut self, batch: &[(String, Vec<String>)]) -> BatchIngestReport {
        // 先用本批增量更新 Wave-1 无参熟悉度 b_w 与 R_0 公共虚词收容房词池（零人工词表、绝不偷看未来批）
        self.update_wave1_familiarity(batch);
        let analyses: Vec<ColdSentenceAnalysis> = self.cold_matrix.analyze_batch(batch);
        let mut placements = Vec::with_capacity(analyses.len());

        for ana in analyses {
            for f in &ana.observer_fillers {
                *self.observer_filler_counts.entry(f.clone()).or_insert(0) += 1;
            }
            let rec = self.place_sentence_with_v_brake(&ana);
            placements.push(rec);
        }

        // 本批落位结晶完毕：立刻清出冷启动临时大矩阵，随时减负！
        self.cold_matrix.clear();

        BatchIngestReport {
            placements,
            total_rooms: self.rooms.len(),
            total_objective_words: self.objective_words.len(),
            total_relation_words: self.relation_words.len(),
            cold_matrix_cleared: self.cold_matrix.active_word_count() == 0,
        }
    }

    fn place_sentence_with_v_brake(&mut self, ana: &ColdSentenceAnalysis) -> PlacementRecord {
        let raw_core = &ana.core_tokens;
        let empty_prom = FxHashSet::default();
        let (default_core, default_parked, default_deficit) =
            self.filter_core_with_r0(raw_core, &empty_prom);
        for f in &default_parked {
            *self.observer_filler_counts.entry(f.clone()).or_insert(0) += 1;
        }
        let mut all_fillers = ana.observer_fillers.clone();
        for f in &default_parked {
            if !all_fillers.contains(f) {
                all_fillers.push(f.clone());
            }
        }

        // 寻找与本句共享至少 1 个非 R_0 核心内容词的候选房间（R_0 收容词严禁参与主题路由！）
        let mut candidate_rooms: Vec<(usize, usize)> = self
            .rooms
            .iter()
            .enumerate()
            .map(|(rid, r)| {
                let shared = r
                    .shared_words(&default_core)
                    .into_iter()
                    .filter(|w| !self.is_r0_sponge_word(w) || r.promoted_r0_words.contains(w))
                    .count();
                (rid, shared)
            })
            .filter(|&(_, shared)| shared > 0)
            .collect();
        candidate_rooms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut v_conflicts = Vec::new();
        for (rid, _) in candidate_rooms {
            let room_prom = self.rooms[rid].promoted_r0_words.clone();
            let (cand_for_room, _, def_prom) = self.filter_core_with_r0(raw_core, &room_prom);
            let outcome = self.rooms[rid].try_admit_with_context(
                cand_for_room.clone(),
                raw_core.clone(),
                Some(&self.word_base_b),
            );
            match outcome {
                AdmitOutcome::Merged { expanded_to_3x12 } => {
                    for w in &def_prom {
                        self.rooms[rid].promoted_r0_words.insert(w.clone());
                    }
                    self.r0_promotions += def_prom.len();
                    self.sync_room_to_graph(rid);
                    return PlacementRecord {
                        sentence: ana.raw_text.clone(),
                        core_tokens: cand_for_room,
                        observer_fillers: all_fillers,
                        assigned_room_id: rid,
                        opened_new_room: false,
                        expanded_to_3x12,
                        v_conflicts_encountered: v_conflicts,
                    };
                }
                AdmitOutcome::RejectedVConflict(reason) => {
                    // 冲突按需提拔：若因剥离 R_0 导致极性/角色对立冲突，仅提拔两句对称差中的区分词（如「不/没」，绝不提拔共有捧场词「了」）重试！
                    let can_try_r0_promo = self.cfg.use_r0_sponge
                        && matches!(
                            reason,
                            VConflictReason::NegativeGradientConflict { .. }
                                | VConflictReason::OldMemoryDegraded
                                | VConflictReason::NewSentenceUnfittable
                        );
                    if can_try_r0_promo {
                        let diff_promos = self.pick_r0_diff_promos(rid, raw_core, &cand_for_room);
                        if !diff_promos.is_empty() {
                            if let AdmitOutcome::Merged { expanded_to_3x12 } =
                                self.rooms[rid].try_admit_with_promoted_r0(
                                    raw_core,
                                    &diff_promos,
                                    &self.r0_sponge_vocab,
                                    &self.word_base_b,
                                )
                            {
                                self.r0_promotions += diff_promos.len();
                                self.sync_room_to_graph(rid);
                                let final_core = self.rooms[rid]
                                    .sentences
                                    .last()
                                    .cloned()
                                    .unwrap_or(cand_for_room);
                                return PlacementRecord {
                                    sentence: ana.raw_text.clone(),
                                    core_tokens: final_core,
                                    observer_fillers: all_fillers,
                                    assigned_room_id: rid,
                                    opened_new_room: false,
                                    expanded_to_3x12,
                                    v_conflicts_encountered: v_conflicts,
                                };
                            }
                        }
                    }
                    v_conflicts.push((rid, reason));
                }
            }
        }

        // 无兼容旧房（或全部触发 V 型冲突刹车）-> 另开一间全新独立 3×6 Q/K 关系房，并结晶 3D 关系词；
        // 若与某供体底层旧房共享 ≥ 2 个非共线客观词（边/面接条件）且并非直接负梯度互斥冲突，
        // 自动执行**双侧接口钉住**（新房继承并钉住，同时在供体旧房同步钉住这批公共接口词，防止后续微调把接口拉漂；单点 Point 绝不钉住）
        let new_rid = self.rooms.len();
        let neg_conflicted_rooms: FxHashSet<usize> = v_conflicts
            .iter()
            .filter_map(|(rid, reason)| match reason {
                VConflictReason::NegativeGradientConflict { .. } => Some(*rid),
                _ => None,
            })
            .collect();
        let new_promoted: FxHashSet<String> = default_deficit.iter().cloned().collect();
        self.r0_promotions += default_deficit.len();
        let donor_iface = if self.cfg.enable_bilateral_pin {
            self.find_pinned_interface_donor(&default_core, &neg_conflicted_rooms)
        } else {
            None
        };
        let room = if let Some((donor_id, iface_words)) = donor_iface {
            let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let new_room = RelationRoom::new_with_pinned_interface_and_context(
                new_rid,
                default_core.clone(),
                raw_core.clone(),
                new_promoted,
                &self.rooms[donor_id],
                &iface_words,
                eye,
                self.cfg.seed,
                self.cfg.room_cfg.clone(),
                Some(&self.word_base_b),
            );
            // 双侧钉住：同步钉住供体旧房对应的公共接口词（不改供体已有数值 1 比特，仅防止未来微调挪歪公共榫头）
            let donor = &mut self.rooms[donor_id];
            for w in &iface_words {
                donor.pinned_words.insert(w.clone());
            }
            if donor.pinned_words.len() >= 2 {
                donor.lock_qk_for_interface = true;
            }
            new_room
        } else {
            RelationRoom::new_with_context(
                new_rid,
                default_core.clone(),
                raw_core.clone(),
                new_promoted,
                self.cfg.seed,
                self.cfg.room_cfg.clone(),
                Some(&self.word_base_b),
            )
        };
        let rel_vec3 = room.relation_vec3;
        self.rooms.push(room);
        self.relation_words
            .push(RelationWord::new(new_rid, new_rid, rel_vec3));
        self.sync_room_to_graph(new_rid);

        PlacementRecord {
            sentence: ana.raw_text.clone(),
            core_tokens: default_core,
            observer_fillers: all_fillers,
            assigned_room_id: new_rid,
            opened_new_room: true,
            expanded_to_3x12: false,
            v_conflicts_encountered: v_conflicts,
        }
    }

    /// 为即将新建的关系房查找满足「≥ 2 非共线共享接口词（边/面接）」且非直接负梯度互斥的供体旧房（单锚点 Point 绝不钉住）。
    fn find_pinned_interface_donor(
        &self,
        core: &[String],
        neg_conflicted: &rustc_hash::FxHashSet<usize>,
    ) -> Option<(usize, Vec<String>)> {
        let mut best: Option<(usize, Vec<String>)> = None;
        for (rid, room) in self.rooms.iter().enumerate() {
            if neg_conflicted.contains(&rid)
                || self.room_containment_kind(rid) != inference::ContainmentKind::ObjectiveOnly
            {
                continue;
            }
            let shared: Vec<String> = room
                .shared_words(core)
                .into_iter()
                .filter(|w| !self.is_r0_sponge_word(w) || room.promoted_r0_words.contains(w))
                .collect();
            // 必须共享 ≥ 2 词，且新句本身至少带来 1 个新词（真跨房扩展，而非同词互斥翻盘）
            if shared.len() < 2 || shared.len() >= core.len() {
                continue;
            }
            // 校验共享词在供体房内至少存在一对非共线向量（夹角 > 5°）
            let qs: Vec<[f64; 3]> = shared.iter().filter_map(|w| room.q_unit_3d(w)).collect();
            let mut noncol = false;
            'pair: for i in 0..qs.len() {
                for j in (i + 1)..qs.len() {
                    let c = [
                        qs[i][1] * qs[j][2] - qs[i][2] * qs[j][1],
                        qs[i][2] * qs[j][0] - qs[i][0] * qs[j][2],
                        qs[i][0] * qs[j][1] - qs[i][1] * qs[j][0],
                    ];
                    if (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() > 0.0872 {
                        noncol = true;
                        break 'pair;
                    }
                }
            }
            if !noncol {
                continue;
            }
            let better = match &best {
                None => true,
                Some((_, b_shared)) => shared.len() > b_shared.len(),
            };
            if better {
                best = Some((rid, shared));
            }
        }
        best
    }

    /// 把某间关系房最新的 3D 关系词与房内客观词坐标同步到链表（只触及本房涉及的词，无关旧房 0 扰动）。
    fn sync_room_to_graph(&mut self, room_id: usize) {
        let room = &self.rooms[room_id];
        if let Some(rw) = self.relation_words.get_mut(room_id) {
            rw.vec3 = room.relation_vec3;
        }
        let words: Vec<String> = room.word_vecs.keys().cloned().collect();
        for w in words {
            if let Some(coord3) = room.word_3d_coord(&w) {
                let ow = self
                    .objective_words
                    .entry(w.clone())
                    .or_insert_with(|| ObjectiveWord::new(w));
                ow.attach_relation(room_id, coord3);
            }
        }
    }

    /// 显式建立上层关系词连接（允许单个 3D 关系词挂到多个不同上层关系词，自身仍恒定 3 维）。
    pub fn link_relation_parent(&mut self, child_rel_id: usize, parent_rel_id: usize) {
        if child_rel_id < self.relation_words.len() && parent_rel_id < self.relation_words.len() {
            self.relation_words[child_rel_id].add_parent(parent_rel_id);
        }
    }

    /// 沿客观词链表一路摸到所有顶层关系词，并送进 B1 动态大矩阵临时排座推导。
    pub fn reason_top_level_with_b1(
        &mut self,
        sentence_words: &[String],
        ordered_cols: Option<Vec<usize>>,
        auto_clear: bool,
    ) -> B1InferenceResult {
        let cols = ordered_cols.or_else(|| {
            let mut starts = Vec::new();
            for w in sentence_words {
                if let Some(ow) = self.objective_words.get(w) {
                    starts.extend(ow.parent_relations.iter().copied());
                }
            }
            let tops = climb_to_top_relations(&starts, &self.relation_words);
            if tops.is_empty() {
                None
            } else {
                Some(tops)
            }
        });
        self.b1_matrix.run_b1_cross_reasoning(
            sentence_words,
            &self.objective_words,
            &self.relation_words,
            cols,
            auto_clear,
        )
    }

    /// 检验一条候选句的词序列是否在已有某间 Q/K 关系房里严格成立（用于审核海马体蒙出来的词！）。
    /// 返回得分最高且覆盖全部核心词的 `(room_id, min_step_resonance)`。
    pub fn verify_draft_tokens(&self, tokens: &[String]) -> Option<(usize, f64)> {
        let content: Vec<String> = tokens
            .iter()
            .filter(|t| {
                !t.is_empty()
                    && !t
                        .chars()
                        .all(crate::hippocampus_v2::bootstrap_seg::is_boundary_punct)
            })
            .cloned()
            .collect();

        let mut best: Option<(usize, f64)> = None;
        for room in &self.rooms {
            // 只在房间里过滤出本房收录的核心词序（跳过海马体造句补入的骨架字如「为」）
            let in_room: Vec<String> = content
                .iter()
                .filter(|t| room.contains_word(t))
                .cloned()
                .collect();
            // 至少覆盖 3 个核心词（或全部内容词），且不能漏掉海马体新蒙进来的实体词
            if in_room.len() < 2 {
                continue;
            }
            if let Some(score) = room.verify_sentence_score(&in_room) {
                let better = match best {
                    None => true,
                    Some((_, bs)) => score > bs,
                };
                if better {
                    best = Some((room.id, score));
                }
            }
        }
        best
    }

    /// 完整闭环：关系层给出一部分关键客观词 → 海马体立刻造句并蒙答案 →
    /// 关系层把新填入的词拉进 Q/K 关系房检验是否匹配 → 匹配留下、不匹配删掉（`forbidden_words`）再让海马体造句！
    pub fn draft_and_verify_with_hippocampus(
        &self,
        hippo: &HippocampusV2,
        key_words: &[String],
        frame_hint: Option<String>,
        accept_threshold: f64,
        max_rounds: usize,
    ) -> DraftVerifyLoopResult {
        let mut forbidden: Vec<String> = Vec::new();
        let mut history = Vec::new();

        for round in 1..=max_rounds {
            let draft = hippo.realize_sentence(&RealizeRequest {
                key_words: key_words.to_vec(),
                forbidden_words: forbidden.clone(),
                directed_hints: vec![],
                frame_hint: frame_hint.clone(),
            });
            let read_back = hippo.read_sentence(&draft.sentence);
            // 确保海马体蒙进来的词在命中房间里真实存在且通过 Q/K 方向共振校验
            let verification = self.verify_draft_tokens(&read_back.tokens).filter(|&(rid, _)| {
                draft
                    .guessed_words
                    .iter()
                    .all(|g| self.rooms[rid].contains_word(g))
            });

            history.push((draft.clone(), verification));

            if let Some((rid, score)) = verification {
                if score >= accept_threshold {
                    return DraftVerifyLoopResult {
                        accepted: true,
                        final_sentence: draft.sentence,
                        verified_room_id: Some(rid),
                        verify_score: score,
                        rounds: round,
                        rejected_guesses: forbidden,
                        history,
                    };
                }
            }

            // 不匹配 -> 删除海马体本轮蒙进来的词，让海马体避开它重新造句
            if draft.guessed_words.is_empty() {
                break;
            }
            for bad in draft.guessed_words {
                if !forbidden.contains(&bad) {
                    forbidden.push(bad);
                }
            }
        }

        let last_sent = history
            .last()
            .map(|(d, _)| d.sentence.clone())
            .unwrap_or_default();
        DraftVerifyLoopResult {
            accepted: false,
            final_sentence: last_sent,
            verified_room_id: None,
            verify_score: f64::NEG_INFINITY,
            rounds: history.len(),
            rejected_guesses: forbidden,
            history,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hippocampus_v2::HippocampusV2Config;

    #[test]
    fn t1_cold_start_pull_leave_one_out_and_offload() {
        let batch = vec![
            (
                "刘邦封韩信为齐王。".into(),
                vec!["刘邦".into(), "封".into(), "韩信".into(), "为".into(), "齐王".into(), "。".into()],
            ),
            (
                "刘邦封张耳为赵王。".into(),
                vec!["刘邦".into(), "封".into(), "张耳".into(), "为".into(), "赵王".into(), "。".into()],
            ),
            (
                "刘邦封彭越为梁王。".into(),
                vec!["刘邦".into(), "封".into(), "彭越".into(), "为".into(), "梁王".into(), "。".into()],
            ),
            (
                "周宁封林青为队长。".into(),
                vec!["周宁".into(), "封".into(), "林青".into(), "为".into(), "队长".into(), "。".into()],
            ),
        ];

        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let rep = net.ingest_tokenized_batch(&batch);
        println!(
            "[R-T1] rooms={} obj_words={} rel_words={} cold_cleared={}",
            rep.total_rooms, rep.total_objective_words, rep.total_relation_words, rep.cold_matrix_cleared
        );
        assert!(rep.cold_matrix_cleared, "cold matrix must clear immediately after crystallization");
        assert!(rep.total_rooms >= 1);
        assert_eq!(rep.total_rooms, rep.total_relation_words);
    }

    #[test]
    fn t2_compatible_merge_single_room_and_unrelated_separate_room() {
        // 同类适度复合（3 条刘邦封官）应和平合并进同一间 3×6 关系房，且房内 Q/K 查询 3/3 准确；
        // 完全无关的「苹果是甜的水果」应另开独立房间。
        let batch = vec![
            (
                "刘邦封韩信为齐王。".into(),
                vec!["刘邦".into(), "封".into(), "韩信".into(), "齐王".into()],
            ),
            (
                "刘邦封张耳为赵王。".into(),
                vec!["刘邦".into(), "封".into(), "张耳".into(), "赵王".into()],
            ),
            (
                "刘邦封彭越为梁王。".into(),
                vec!["刘邦".into(), "封".into(), "彭越".into(), "梁王".into()],
            ),
            (
                "苹果是甜的水果。".into(),
                vec!["苹果".into(), "甜".into(), "水果".into()],
            ),
            (
                "橘子是酸的水果。".into(),
                vec!["橘子".into(), "酸".into(), "水果".into()],
            ),
        ];

        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let rep = net.ingest_tokenized_batch(&batch);
        println!(
            "[R-T2] total_rooms={} placements={:?}",
            rep.total_rooms,
            rep.placements
                .iter()
                .map(|p| (&p.sentence, p.assigned_room_id))
                .collect::<Vec<_>>()
        );

        // 3 条封官同属 Room #0，2 条水果同属 Room #1 -> 总共干净分出 2 间房（绝不剁碎成 5 间，也不糊成 1 间！）
        assert_eq!(rep.total_rooms, 2, "expected exactly 2 rooms (封官 & 水果)");
        let r_feng = rep.placements[0].assigned_room_id;
        assert_eq!(rep.placements[1].assigned_room_id, r_feng);
        assert_eq!(rep.placements[2].assigned_room_id, r_feng);
        let r_fruit = rep.placements[3].assigned_room_id;
        assert_ne!(r_feng, r_fruit);
        assert_eq!(rep.placements[4].assigned_room_id, r_fruit);

        // 检验封官房内 3×6 Q/K 定向反推准确率 3/3
        let room0 = &net.rooms[r_feng];
        let q1 = room0.query_target(&["刘邦".into(), "封".into(), "韩信".into()]);
        let q2 = room0.query_target(&["刘邦".into(), "封".into(), "张耳".into()]);
        let q3 = room0.query_target(&["刘邦".into(), "封".into(), "彭越".into()]);
        println!(
            "[R-T2] Q/K top1: 韩信->{:?} 张耳->{:?} 彭越->{:?}",
            q1.first(),
            q2.first(),
            q3.first()
        );
        assert_eq!(q1[0].0, "齐王");
        assert_eq!(q2[0].0, "赵王");
        assert_eq!(q3[0].0, "梁王");
    }

    #[test]
    fn t3_v_conflict_brake_zero_bit_rollback_and_anchor_growth() {
        let mut net = RelationNetworkV2::new(RelationV2Config::default());

        // 第一批：先建立「水果房」（苹果/橘子/香蕉）与「池边位置房」（小雀圆池/小燕方池）
        let batch1 = vec![
            ("苹果甜水果".into(), vec!["苹果".into(), "甜".into(), "水果".into()]),
            ("橘子酸水果".into(), vec!["橘子".into(), "酸".into(), "水果".into()]),
            ("香蕉甜水果".into(), vec!["香蕉".into(), "甜".into(), "水果".into()]),
            ("小雀在圆池".into(), vec!["小雀".into(), "在".into(), "圆池".into()]),
            ("小燕在方池".into(), vec!["小燕".into(), "在".into(), "方池".into()]),
        ];
        let rep1 = net.ingest_tokenized_batch(&batch1);
        assert_eq!(rep1.total_rooms, 2);
        let fruit_rid = rep1.placements[0].assigned_room_id;
        let pond_rid = rep1.placements[3].assigned_room_id;

        // 锁定两间旧房的精确二进制指纹，验证后续 V 型冲突绝不改动旧房 1 比特！
        let fruit_ck_before = net.rooms[fruit_rid].exact_checksum();
        let pond_ck_before = net.rooms[pond_rid].exact_checksum();
        assert_eq!(net.objective_words["苹果"].dim(), 3);

        // 第二批：
        // 1) 跨界同词 V 型分叉：「苹果发布手机」+「华为发布手机」
        // 2) 同前缀直接互斥 V 型冲突：「小雀在方池」（与「小雀在圆池」直接矛盾！）
        let batch2 = vec![
            ("苹果发布手机".into(), vec!["苹果".into(), "发布".into(), "手机".into()]),
            ("华为发布手机".into(), vec!["华为".into(), "发布".into(), "手机".into()]),
            ("小雀在方池".into(), vec!["小雀".into(), "在".into(), "方池".into()]),
        ];
        let rep2 = net.ingest_tokenized_batch(&batch2);
        for p in &rep2.placements {
            println!(
                "[R-T3] '{}' -> room={} new={} conflicts={:?}",
                p.sentence, p.assigned_room_id, p.opened_new_room, p.v_conflicts_encountered
            );
        }

        // 验证 1：两间旧房严格 0-bit 未被改写！
        assert_eq!(
            net.rooms[fruit_rid].exact_checksum(),
            fruit_ck_before,
            "Fruit room must stay 0-bit untouched on V-conflict!"
        );
        assert_eq!(
            net.rooms[pond_rid].exact_checksum(),
            pond_ck_before,
            "Pond room must stay 0-bit untouched on contradictory V-conflict!"
        );

        // 验证 2：「苹果发布手机」与「华为发布手机」触发 V 型冲突劈出新科技房并合并在同一新房
        let tech_rid = rep2.placements[0].assigned_room_id;
        assert_ne!(tech_rid, fruit_rid);
        assert!(!rep2.placements[0].v_conflicts_encountered.is_empty());
        assert_eq!(rep2.placements[1].assigned_room_id, tech_rid);

        // 验证 3：共享锚点「苹果」自然从 3 维长成 6 维，链表指向 2 个不同关系词！
        let apple = &net.objective_words["苹果"];
        assert_eq!(apple.dim(), 6, "苹果 should grow from 3D to 6D across Fruit & Tech rooms");
        assert_eq!(apple.parent_relations.len(), 2);

        // 验证 4：「小雀在方池」触发梯度/同前缀 V 型冲突，绝不污染原池边房
        let contra_rid = rep2.placements[2].assigned_room_id;
        assert_ne!(contra_rid, pond_rid);
        assert!(!rep2.placements[2].v_conflicts_encountered.is_empty());
    }

    #[test]
    fn t4_b1_dynamic_matrix_column_invariance_and_multi_parent_3d_rel() {
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let batch = vec![
            ("苹果甜水果".into(), vec!["苹果".into(), "甜".into(), "水果".into()]),
            ("苹果发布手机".into(), vec!["苹果".into(), "发布".into(), "手机".into()]),
            ("苹果食物营养".into(), vec!["苹果".into(), "食物".into(), "营养".into()]),
            ("苹果植物开花".into(), vec!["苹果".into(), "植物".into(), "开花".into()]),
        ];
        let rep = net.ingest_tokenized_batch(&batch);
        assert_eq!(rep.total_rooms, 4);
        let r_fruit = rep.placements[0].assigned_room_id;
        let r_tech = rep.placements[1].assigned_room_id;
        let r_food = rep.placements[2].assigned_room_id;
        let r_plant = rep.placements[3].assigned_room_id;

        // 测试多上层关系词：把「水果」同时挂到「食物」和「植物」两个上层
        net.link_relation_parent(r_fruit, r_food);
        net.link_relation_parent(r_fruit, r_plant);
        let fruit_rw = &net.relation_words[r_fruit];
        assert_eq!(fruit_rw.vec3.len(), 3, "multi-parent relation word must remain strictly 3D");
        assert_eq!(fruit_rw.parent_relations.len(), 2);

        let tops = climb_to_top_relations(&[r_fruit], &net.relation_words);
        assert_eq!(tops, vec![r_food, r_plant]);

        // 测试 B1 对齐排座：无论唤醒的关系列排成 [r_fruit, r_tech, r_food] 还是 [r_food, r_fruit, r_tech]，
        // 专属交叉格按关系词对复用，产出分数严格一致，且跳过 0 列、算完立即清场！
        let query = vec!["苹果".into(), "甜".into(), "手机".into()];
        let res_a = net.reason_top_level_with_b1(
            &query,
            Some(vec![r_fruit, r_tech, r_food]),
            true,
        );
        let res_b = net.reason_top_level_with_b1(
            &query,
            Some(vec![r_food, r_fruit, r_tech]),
            true,
        );
        println!(
            "[R-T4] B1 width={} ops={}/{} res_a={:?} res_b={:?}",
            res_a.matrix_width,
            res_a.nonzero_block_ops,
            res_a.total_possible_block_ops,
            res_a.retained_relations,
            res_b.retained_relations
        );
        assert_eq!(res_a.matrix_width, 9);
        assert!(
            res_a.nonzero_block_ops < res_a.total_possible_block_ops,
            "B1 must skip zero-padded columns"
        );
        assert_eq!(net.b1_matrix.active_width(), 0, "B1 must clear session immediately");
        assert_eq!(net.b1_matrix.active_row_count(), 0);
        assert_eq!(res_a.retained_relations.len(), res_b.retained_relations.len());
        for ((id_a, sc_a), (id_b, sc_b)) in res_a
            .retained_relations
            .iter()
            .zip(res_b.retained_relations.iter())
        {
            assert_eq!(id_a, id_b);
            assert!((sc_a - sc_b).abs() < 1e-12, "B1 cross-block reuse must be column-order invariant");
        }
    }

    #[test]
    fn t5_end_to_end_hippocampus_foundation_plus_relation_v2_guess_and_verify() {
        // 第一步：先独立训好 64 维海马体地基（零反哺）
        let hippo_corpus: Vec<String> = vec![
            "刘邦封韩信为齐王。".into(),
            "刘邦封张耳为赵王。".into(),
            "刘邦封彭越为梁王。".into(),
            "周宁封林青为队长。".into(),
            "周宁封阿明为船长。".into(),
            "韩信和张耳攻打赵王。".into(),
            "张耳和韩信攻打赵王。".into(),
            "韩信熟悉兵法。".into(),
            "张耳熟悉地形。".into(),
            "彭越善于游击。".into(),
            "齐王统领东路军。".into(),
            "赵王统领北路军。".into(),
            "梁王统领中路军。".into(),
            "东路军驻扎东岸。".into(),
            "北路军驻扎北坡。".into(),
            "中路军驻扎中营。".into(),
            "苹果是甜的水果。".into(),
            "橘子是酸的水果。".into(),
            "苹果发布新手机。".into(),
            "华为发布新手机。".into(),
        ];
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let _ = hippo.train_foundation(&hippo_corpus, 30);
        let hippo_ck_before = hippo.episodic.prefix_checksum(hippo.episodic.len());

        // 第二步：由海马体单向切词喂给关系网络 V2，冷启动建房（注意：这里只喂封官事实给关系层，
        // 检验关系层与海马体联动：给残缺词 {刘邦, 封, 赵王}，海马体先蒙词造句，关系房 3×6 Q/K 实地验真！）
        let relation_lessons: Vec<String> = vec![
            "刘邦封韩信为齐王。".into(),
            "刘邦封张耳为赵王。".into(),
            "刘邦封彭越为梁王。".into(),
        ];
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let ingest = net.ingest_batch_from_hippocampus(&hippo, &relation_lessons);
        println!(
            "[R-T5] ingested rooms={} fillers={:?}",
            ingest.total_rooms, net.observer_filler_counts
        );
        assert_eq!(ingest.total_rooms, 1, "3 封官句应自然同房");

        // 故意先在 forbidden 里制造干扰测试？不，直接用真实闭环测试：
        // 1) 查 {刘邦, 封, 赵王} -> 海马体蒙出 张耳，关系房 3×6 Q/K 验真通过！
        let res_direct = net.draft_and_verify_with_hippocampus(
            &hippo,
            &["刘邦".into(), "封".into(), "赵王".into()],
            Some("封".into()),
            0.8,
            6,
        );
        println!(
            "[R-T5 direct] accepted={} rounds={} sent='{}' score={:.3}",
            res_direct.accepted, res_direct.rounds, res_direct.final_sentence, res_direct.verify_score
        );
        assert!(res_direct.accepted);
        assert_eq!(res_direct.final_sentence, "刘邦封张耳为赵王。");

        // 2) 反向压力测试：把死记库里「刘邦封张耳为赵王。」的「张耳」藏在假冲突后面——
        //    检验当海马体蒙出错误的「韩信」（拼成「刘邦封韩信为赵王。」）时，关系房 3×6 Q/K 能真把错句打回！
        let wrong_draft_score = net.verify_draft_tokens(&[
            "刘邦".into(),
            "封".into(),
            "韩信".into(),
            "为".into(),
            "赵王".into(),
            "。".into(),
        ]);
        let right_draft_score = net.verify_draft_tokens(&[
            "刘邦".into(),
            "封".into(),
            "张耳".into(),
            "为".into(),
            "赵王".into(),
            "。".into(),
        ]);
        println!(
            "[R-T5 verify] wrong(韩信->赵王)={:?} vs right(张耳->赵王)={:?}",
            wrong_draft_score, right_draft_score
        );
        assert!(right_draft_score.unwrap().1 > 1.0);
        assert!(
            wrong_draft_score.unwrap().1 < right_draft_score.unwrap().1 - 0.8,
            "relation room must sharply reject mismatched guess 韩信->赵王!"
        );

        // 验证全程海马体零反哺、零改动
        assert_eq!(
            hippo.episodic.prefix_checksum(hippo.episodic.len()),
            hippo_ck_before
        );
    }

    #[test]
    fn t6_containment_abstraction_mixed_and_pure() {
        use crate::relation_v2::inference::ContainmentKind;

        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        // 第一批：只有「刘邦」一位封官主语（2 条桥接路径：齐王、赵王）
        let batch1 = vec![
            ("刘邦封韩信齐王".into(), vec!["刘邦".into(), "封".into(), "韩信".into(), "齐王".into()]),
            ("刘邦封张耳赵王".into(), vec!["刘邦".into(), "封".into(), "张耳".into(), "赵王".into()]),
            ("齐王统领东路军".into(), vec!["齐王".into(), "统领".into(), "东路军".into()]),
            ("赵王统领北路军".into(), vec!["赵王".into(), "统领".into(), "北路军".into()]),
        ];
        let rep1 = net.ingest_tokenized_batch(&batch1);
        assert_eq!(rep1.total_rooms, 2);

        let abs1 = net.discover_containment_abstractions();
        println!("[R-T6 phase1] discovered={:?}", abs1);
        assert_eq!(abs1.len(), 1);
        // 因两条路径共享常量主语「刘邦」，自然先结晶出「客观词+关系词」半抽象混合房！
        assert_eq!(abs1[0].kind, ContainmentKind::Mixed);
        assert_eq!(abs1[0].witness_count, 2);
        assert_eq!(net.relation_words[abs1[0].upper_room_id].vec3.len(), 3);

        // 第二批：加入另一位封官主语「周宁」，使主语也发生变化 -> 再去成分找不同，自然剥离「刘邦」长出纯抽象房！
        let batch2 = vec![
            ("周宁封林青队长".into(), vec!["周宁".into(), "封".into(), "林青".into(), "队长".into()]),
            ("队长统领先锋队".into(), vec!["队长".into(), "统领".into(), "先锋队".into()]),
        ];
        let _ = net.ingest_tokenized_batch(&batch2);
        let abs2 = net.discover_containment_abstractions();
        println!("[R-T6 phase2] discovered={:?}", abs2);
        assert!(
            abs2.iter().any(|a| a.kind == ContainmentKind::PureRelation),
            "expected PureRelation room once grantor varies across witnesses: {:?}",
            abs2
        );
    }

    #[test]
    fn t7_recursive_descent_with_new_word_reentry_and_hippocampus() {
        // 先独立训好 64 维海马体地基
        let hippo_corpus: Vec<String> = vec![
            "刘邦封韩信为齐王。".into(),
            "刘邦封张耳为赵王。".into(),
            "刘邦封彭越为梁王。".into(),
            "齐王统领先锋。".into(),
            "赵王统领后卫。".into(),
            "梁王统领中军。".into(),
            "先锋驻扎东岸。".into(),
            "后卫驻扎北坡。".into(),
            "中军驻扎中营。".into(),
            "韩信熟悉兵法。".into(),
            "张耳熟悉地形。".into(),
            "彭越善于游击。".into(),
        ];
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let _ = hippo.train_foundation(&hippo_corpus, 30);

        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        // 仅用韩信、张耳两条路径自动结晶上层关系房 R_upper（彭越留出作未参与抽象的泛化测试！）
        let batch_train = vec![
            ("刘邦封韩信齐王".into(), vec!["刘邦".into(), "封".into(), "韩信".into(), "齐王".into()]),
            ("刘邦封张耳赵王".into(), vec!["刘邦".into(), "封".into(), "张耳".into(), "赵王".into()]),
            ("齐王统领先锋".into(), vec!["齐王".into(), "统领".into(), "先锋".into()]),
            ("赵王统领后卫".into(), vec!["赵王".into(), "统领".into(), "后卫".into()]),
        ];
        let _ = net.ingest_tokenized_batch(&batch_train);
        let abs = net.discover_containment_abstractions();
        assert_eq!(abs.len(), 1);
        let upper_id = abs[0].upper_room_id;

        // 增量学入留出的「彭越→梁王」「梁王→中军」（不重做抽象！）
        let batch_holdout = vec![
            ("刘邦封彭越梁王".into(), vec!["刘邦".into(), "封".into(), "彭越".into(), "梁王".into()]),
            ("梁王统领中军".into(), vec!["梁王".into(), "统领".into(), "中军".into()]),
        ];
        let _ = net.ingest_tokenized_batch(&batch_holdout);

        // 正式推理闭环：仅给「刘邦 封 彭越」，看能否自动爬到 R_upper -> B1 定大框 -> 下潜 R0 推出「梁王」回锅 ->
        // 再下潜 R1 推出「统领」「中军」-> 交海马体造出「梁王统领中军。」并验真，同时产出相对约束方程组 Φ_γ！
        let res = net.infer_recursive_closed_loop(
            &["刘邦".into(), "封".into(), "彭越".into()],
            Some(&hippo),
            4,
        );
        println!(
            "[R-T7] outermost={:?} b1={:?} derived={:?} draft={:?} verified={:?} phi_energy={:.3e} guards={:?}",
            res.outermost_relations,
            res.b1_retained_relations,
            res.newly_derived_words,
            res.drafted_sentence,
            res.verified_score,
            res.equation_phi.violation_energy,
            res.equation_phi.guards
        );
        assert!(res.outermost_relations.contains(&upper_id));
        assert!(
            res.newly_derived_words.contains(&"梁王".to_string()),
            "must derive intermediate objective word 梁王 and re-enter it: {:?}",
            res.newly_derived_words
        );
        assert!(
            res.newly_derived_words.contains(&"中军".to_string()),
            "must derive final multi-hop objective word 中军 via re-entered 梁王: {:?}",
            res.newly_derived_words
        );
        assert_eq!(res.drafted_sentence.as_deref(), Some("梁王统领中军。"));
        assert!(res.verified_score.unwrap_or(-10.0) > 0.8);
        assert_eq!(res.equation_phi.violation_energy, 0.0);
        assert!(res.equation_phi.guards.iter().all(|g| g.passed));
    }

    #[test]
    fn t8_multipath_convergence_two_ponds_mixed_room() {
        use crate::relation_v2::inference::DescentStep;

        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        // 两条机制完全不相交、但汇聚到同一结果「接触水面」的底层房
        let batch = vec![
            ("踏板下降接触水面".into(), vec!["踏板".into(), "下降".into(), "接触水面".into()]),
            ("水面上升接触水面".into(), vec!["水面".into(), "上升".into(), "接触水面".into()]),
        ];
        let rep = net.ingest_tokenized_batch(&batch);
        // 仅共享末尾结果「接触水面」还是合房？先检查如果不同机制独立分房，或在 V-冲突下分开：
        // 这里显式把两条独立机制分别放入独立底层房，验证汇聚混合房与下潜分流！
        println!("[R-T8] initial rooms={}", rep.total_rooms);

        // 若两条句被自动合成 1 间房，则用两间独立机制房（带各自专有动作）构造标准双水池场景：
        let mut net2 = RelationNetworkV2::new(RelationV2Config::default());
        let b_a: Vec<String> = vec!["鸟".into(), "踏板".into(), "接触水面".into()];
        let b_b: Vec<String> = vec!["注水".into(), "水面".into(), "接触水面".into()];
        // 分别独立建立两间底层机制房（如来自两段独立课文）
        let r_a = net2.rooms.len();
        let room_a = RelationRoom::new(r_a, b_a, net2.cfg.seed, net2.cfg.room_cfg.clone());
        let v_a = room_a.relation_vec3;
        net2.rooms.push(room_a);
        net2.relation_words.push(RelationWord::new(r_a, r_a, v_a));
        net2.sync_room_to_graph(r_a);

        let r_b = net2.rooms.len();
        let room_b = RelationRoom::new(r_b, b_b, net2.cfg.seed + 7, net2.cfg.room_cfg.clone());
        let v_b = room_b.relation_vec3;
        net2.rooms.push(room_b);
        net2.relation_words.push(RelationWord::new(r_b, r_b, v_b));
        net2.sync_room_to_graph(r_b);

        let abs = net2.discover_containment_abstractions();
        println!("[R-T8] converging abstraction={:?}", abs);
        assert_eq!(abs.len(), 1);
        assert_eq!(abs[0].kind, inference::ContainmentKind::Mixed);

        // 用「踏板」推理 -> 爬到汇聚顶层 -> 精准分流下潜到 r_a，绝不误入 r_b！
        let res_a = net2.infer_recursive_closed_loop(&["鸟".into(), "踏板".into()], None, 4);
        let res_b = net2.infer_recursive_closed_loop(&["注水".into(), "水面".into()], None, 4);
        println!("[R-T8] query(踏板) trace={:?}", res_a.trace);
        println!("[R-T8] query(水面) trace={:?}", res_b.trace);

        assert!(res_a
            .trace
            .iter()
            .any(|s| matches!(s, DescentStep::DescendRelation { child_rel_id, .. } if *child_rel_id == r_a)));
        assert!(!res_a
            .trace
            .iter()
            .any(|s| matches!(s, DescentStep::DescendRelation { child_rel_id, .. } if *child_rel_id == r_b)));
        assert!(res_b
            .trace
            .iter()
            .any(|s| matches!(s, DescentStep::DescendRelation { child_rel_id, .. } if *child_rel_id == r_b)));
        assert!(res_a.newly_derived_words.contains(&"接触水面".to_string()));
        assert!(res_b.newly_derived_words.contains(&"接触水面".to_string()));
    }

    #[test]
    fn t9_spatial_assembly_point_reject_and_face_pinned_interface() {
        use crate::relation_v2::inference::{so3_align_unit_vectors, AssemblyGrade};

        let mut net = RelationNetworkV2::new(RelationV2Config::default());

        // 9A：点接拒拼验证（水果房 ↔ 手机房仅共享 1 个词「苹果」）
        let batch1 = vec![
            ("苹果甜水果".into(), vec!["苹果".into(), "甜".into(), "水果".into()]),
            ("橘子酸水果".into(), vec!["橘子".into(), "酸".into(), "水果".into()]),
            ("香蕉甜水果".into(), vec!["香蕉".into(), "甜".into(), "水果".into()]),
        ];
        let rep1 = net.ingest_tokenized_batch(&batch1);
        let fruit_rid = rep1.placements[0].assigned_room_id;

        let batch2 = vec![
            ("苹果发布手机".into(), vec!["苹果".into(), "发布".into(), "手机".into()]),
            ("华为发布手机".into(), vec!["华为".into(), "发布".into(), "手机".into()]),
        ];
        let rep2 = net.ingest_tokenized_batch(&batch2);
        let tech_rid = rep2.placements[0].assigned_room_id;
        assert_ne!(fruit_rid, tech_rid);

        // 单锚点（苹果）：必须严格判 Point、fused=false（只唤醒不硬拼旋转！），且不强制抽象上层
        let pt_assess = net.assess_spatial_assembly(fruit_rid, tech_rid, 0.20);
        println!("[R-T9A Point] {:?}", pt_assess);
        assert_eq!(pt_assess.grade, AssemblyGrade::Point);
        assert!(!pt_assess.fused, "Point (single anchor 苹果) must NEVER fuse!");
        assert!(
            net.transport_across_assembled_rooms("橘子", fruit_rid, tech_rid, 0.20)
                .is_none(),
            "Point must fail-closed on spatial transport!"
        );

        // 9B：面接（Face）空间拼装 + 完整接口钉住 + 秘密 SO(3) 旋转复原与零共现迁移
        // Room A（供体房）：包含「小明」「小红」「小东」「小芳」等 4 个主语配「打开」「关掉」
        let mut net_f = RelationNetworkV2::new(RelationV2Config::default());
        let batch_a = vec![
            ("小明打开红灯".into(), vec!["小明".into(), "打开".into(), "红灯".into()]),
            ("小红打开绿灯".into(), vec!["小红".into(), "打开".into(), "绿灯".into()]),
            ("小东打开蓝灯".into(), vec!["小东".into(), "打开".into(), "蓝灯".into()]),
            ("小芳打开红灯".into(), vec!["小芳".into(), "打开".into(), "红灯".into()]),
        ];
        let rep_a = net_f.ingest_tokenized_batch(&batch_a);
        assert_eq!(rep_a.total_rooms, 1);
        let room_a = 0usize;
        let donor_ck_before = net_f.rooms[room_a].exact_checksum();

        // 构造秘密随机 SO(3) 旋转施加于 Room B，并钉住 3 个共享接口词 {小明, 小红, 小东}；
        // 「小芳」仅存在于 Room A、从未在 Room B 出现！
        let mut axis_to = [0.35, -0.82, 0.45];
        crate::relation_v2::cold_matrix::normalize3(&mut axis_to);
        let secret_rot = so3_align_unit_vectors([1.0, 0.0, 0.0], axis_to);
        let interface = vec!["小明".into(), "小红".into(), "小东".into()];
        let room_b_id = net_f.rooms.len();
        let mut room_b = RelationRoom::new_with_pinned_interface(
            room_b_id,
            vec!["小明".into(), "推开".into(), "木门".into()],
            &net_f.rooms[room_a],
            &interface,
            secret_rot,
            net_f.cfg.seed + 99,
            net_f.cfg.room_cfg.clone(),
        );
        let _ = room_b.try_admit(vec!["小红".into(), "推开".into(), "铁门".into()]);
        let _ = room_b.try_admit(vec!["小东".into(), "推开".into(), "玻璃门".into()]);
        let rel_b = room_b.relation_vec3;
        net_f.rooms.push(room_b);
        net_f
            .relation_words
            .push(RelationWord::new(room_b_id, room_b_id, rel_b));
        net_f.sync_room_to_graph(room_b_id);

        // 供体旧房 A 保持严格 0-bit 不动！
        assert_eq!(net_f.rooms[room_a].exact_checksum(), donor_ck_before);

        // 空间拼装评估：必须判 Face、fused=true，且复原秘密 SO(3) 误差 < 1e-12！
        let face_assess = net_f.assess_spatial_assembly(room_a, room_b_id, 0.20);
        println!(
            "[R-T9B Face] grade={:?} fused={} rms={:.2e} orth={:.2e} det={:+.6}",
            face_assess.grade,
            face_assess.fused,
            face_assess.interface_rms,
            face_assess.orthogonality_err,
            face_assess.determinant
        );
        assert_eq!(face_assess.grade, AssemblyGrade::Face);
        assert!(face_assess.fused);
        assert!(face_assess.interface_rms < 1e-12);
        assert!(face_assess.orthogonality_err < 1e-12);
        assert!((face_assess.determinant - 1.0).abs() < 1e-12);

        // 零共现迁移：「小芳」从未在 Room B 出现，经 Face 拼装后的统一相对空间映入 Room B，直接激活「推开」！
        let trans = net_f
            .transport_across_assembled_rooms("小芳", room_a, room_b_id, 0.20)
            .expect("Face assembly must allow transport");
        println!(
            "[R-T9B transport 小芳] direct={:?} chained={:?}",
            trans.direct_predictions, trans.chained_predictions
        );
        assert_eq!(trans.direct_predictions[0].0, "推开");
    }

    #[test]
    fn t10_closed_loop_refresh_and_open_loop_zero_write() {
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let batch = vec![
            ("刘邦封韩信齐王".into(), vec!["刘邦".into(), "封".into(), "韩信".into(), "齐王".into()]),
            ("刘邦封张耳赵王".into(), vec!["刘邦".into(), "封".into(), "张耳".into(), "赵王".into()]),
            ("刘邦封彭越梁王".into(), vec!["刘邦".into(), "封".into(), "彭越".into(), "梁王".into()]),
            ("齐王统领先锋".into(), vec!["齐王".into(), "统领".into(), "先锋".into()]),
            ("赵王统领后卫".into(), vec!["赵王".into(), "统领".into(), "后卫".into()]),
            ("梁王统领中军".into(), vec!["梁王".into(), "统领".into(), "中军".into()]),
            // 一间完全无关的旧房，验证反哺刷新时严格 0-bit 不动！
            ("苹果甜水果".into(), vec!["苹果".into(), "甜".into(), "水果".into()]),
            ("橘子酸水果".into(), vec!["橘子".into(), "酸".into(), "水果".into()]),
        ];
        let rep = net.ingest_tokenized_batch(&batch);
        let fruit_rid = rep.placements[6].assigned_room_id;
        let _ = net.discover_containment_abstractions();

        let fruit_ck_before = net.rooms[fruit_rid].exact_checksum();

        // 10A：闭环验真通过 -> 只反哺刷新参与链路的关系房与关系词，无关水果房严格 0-bit 不动！
        let res_ok = net.infer_recursive_closed_loop(
            &["刘邦".into(), "封".into(), "彭越".into()],
            None,
            4,
        );
        assert_eq!(res_ok.equation_phi.violation_energy, 0.0);
        let refresh = net.refresh_verified_closure(&res_ok);
        println!(
            "[R-T10A closed refresh] accepted={} refreshed={:?} rolled_back={:?}",
            refresh.accepted, refresh.refreshed_rooms, refresh.rolled_back_rooms
        );
        assert!(refresh.accepted);
        assert!(!refresh.refreshed_rooms.is_empty());
        assert!(!refresh.refreshed_rooms.contains(&fruit_rid));
        assert_eq!(
            net.rooms[fruit_rid].exact_checksum(),
            fruit_ck_before,
            "unrelated Fruit room must stay 0-bit untouched during closure refresh!"
        );
        // 确认刷新后原有旧句全部保持 100% 精准反推
        assert_eq!(
            net.rooms[0].query_target(&["刘邦".into(), "封".into(), "韩信".into()])[0].0,
            "齐王"
        );
        assert_eq!(
            net.rooms[0].query_target(&["刘邦".into(), "封".into(), "张耳".into()])[0].0,
            "赵王"
        );

        // 10B：开环/未知查询（守卫失败 violation_energy > 0）-> 严禁写入记忆，全部房间 0-bit 不动！
        let all_cks_before: Vec<u64> = net.rooms.iter().map(|r| r.exact_checksum()).collect();
        let res_bad = net.infer_recursive_closed_loop(
            &["火星人".into(), "驾驶".into(), "飞船".into()],
            None,
            4,
        );
        assert!(res_bad.equation_phi.violation_energy > 0.0);
        let bad_refresh = net.refresh_verified_closure(&res_bad);
        println!("[R-T10B open-loop reject] {:?}", bad_refresh);
        assert!(!bad_refresh.accepted);
        assert!(bad_refresh.refreshed_rooms.is_empty());
        let all_cks_after: Vec<u64> = net.rooms.iter().map(|r| r.exact_checksum()).collect();
        assert_eq!(
            all_cks_before, all_cks_after,
            "open-loop result must never mutate any room!"
        );
    }

    #[test]
    fn t11_real_repo_corpus_end_to_end_trial() {
        use crate::relation_v2::inference::AssemblyGrade;
        use std::time::Instant;

        let p1 = std::path::Path::new("../data/event_stories.txt");
        let p2 = std::path::Path::new("../data/self_explanation.txt");
        if !p1.exists() || !p2.exists() {
            println!("[R-T11] skipped: real repo corpora not found");
            return;
        }

        // 只读加载仓库真实语料（前 14 段事件故事 + 前 32 句自解释语料，纯内存隔离，不落盘）
        let raw1 = std::fs::read_to_string(p1).expect("read event_stories.txt");
        let raw2 = std::fs::read_to_string(p2).expect("read self_explanation.txt");
        let mut real_sents: Vec<String> = Vec::new();
        for line in raw1.lines().take(14) {
            for part in line.split('。') {
                let t = part.trim();
                if t.chars().count() >= 4 {
                    real_sents.push(format!("{}。", t));
                }
            }
        }
        for line in raw2.lines().take(32) {
            let t = line.trim();
            if t.chars().count() >= 4 {
                real_sents.push(t.to_string());
            }
        }

        // 阶段 1：独立先训 64 维海马体地基（零反哺）
        let t0 = Instant::now();
        let mut hippo = HippocampusV2::new(HippocampusV2Config::default());
        let h_rep = hippo.train_foundation(&real_sents, 18);
        let hippo_ms = t0.elapsed().as_millis();
        let hippo_ck = hippo.episodic.prefix_checksum(hippo.episodic.len());
        println!(
            "[R-T11 Stage1 Hippo] sents={} time={}ms cut_acc={:.3} swap={:.3}->{:.3} skels={} sparsity={:.1}%",
            h_rep.num_sentences,
            hippo_ms,
            h_rep.cut_boundary_acc,
            h_rep.initial_swap_loss,
            h_rep.final_swap_loss,
            h_rep.skeleton_count,
            h_rep.attention_sparsity * 100.0
        );
        assert!(h_rep.cut_boundary_acc >= 0.85);

        // 阶段 2：海马体单向切词喂给 relation_v2 分批冷启动落房（先喂前 24 句，再喂后 24 句）
        let t1 = Instant::now();
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let batch_a = &real_sents[..24.min(real_sents.len())];
        let batch_b = &real_sents[24.min(real_sents.len())..48.min(real_sents.len())];
        let rep_a = net.ingest_batch_from_hippocampus(&hippo, batch_a);
        let rep_b = net.ingest_batch_from_hippocampus(&hippo, batch_b);
        let rel_ms = t1.elapsed().as_millis();

        let expanded_3x12 = net.rooms.iter().filter(|r| r.raw_dim == 12).count();
        let v_conflict_events: usize = rep_a
            .placements
            .iter()
            .chain(rep_b.placements.iter())
            .map(|p| p.v_conflicts_encountered.len())
            .sum();
        println!(
            "[R-T11 Stage2 Relation] batch_sents={} time={}ms rooms={} (3x12={}) obj_words={} v_conflicts={} fillers={:?}",
            batch_a.len() + batch_b.len(),
            rel_ms,
            net.rooms.len(),
            expanded_3x12,
            net.objective_words.len(),
            v_conflict_events,
            net.observer_filler_counts
        );
        assert!(rep_a.cold_matrix_cleared && rep_b.cold_matrix_cleared);
        assert!(net.rooms.len() >= 2);

        // 阶段 3：扫描自动包含抽象 + 点/边/面空间拼装审计
        let abs = net.discover_containment_abstractions();
        let mut pt_cnt = 0usize;
        let mut edge_cnt = 0usize;
        let mut face_cnt = 0usize;
        let mut drift_cnt = 0usize;
        for i in 0..net.rooms.len() {
            for j in (i + 1)..net.rooms.len() {
                let a = net.assess_spatial_assembly(i, j, 0.25);
                match a.grade {
                    AssemblyGrade::Point => pt_cnt += 1,
                    AssemblyGrade::Edge => edge_cnt += 1,
                    AssemblyGrade::Face => face_cnt += 1,
                    AssemblyGrade::Drifted => drift_cnt += 1,
                    AssemblyGrade::Isolated => {}
                }
            }
        }
        println!(
            "[R-T11 Stage3 Structure] abstractions={} assembly(Point={}, Edge={}, Face={}, Drifted={})",
            abs.len(),
            pt_cnt,
            edge_cnt,
            face_cnt,
            drift_cnt
        );

        // 阶段 4：真实问句闭环推理 + 海马体造句蒙答案 + 闭环反哺刷新验证
        let sample_read = hippo.read_sentence("周宁封林青为队长。");
        let query_prefix: Vec<String> = sample_read
            .tokens
            .iter()
            .filter(|t| *t != "。" && *t != "队长")
            .cloned()
            .collect();
        let infer_res = net.infer_recursive_closed_loop(&query_prefix, Some(&hippo), 4);
        let refresh = net.refresh_verified_closure(&infer_res);
        println!(
            "[R-T11 Stage4 Loop] query={:?} derived={:?} draft={:?} verified={:?} phi_e={:.3} refresh_accepted={}",
            query_prefix,
            infer_res.newly_derived_words,
            infer_res.drafted_sentence,
            infer_res.verified_score,
            infer_res.equation_phi.violation_energy,
            refresh.accepted
        );
        if let Some(ref d) = infer_res.drafted_sentence {
            assert!(
                !d.contains("@R"),
                "internal @R relation token must never leak to hippocampus draft: {}",
                d
            );
        }
        assert_eq!(infer_res.drafted_sentence.as_deref(), Some("周宁封林青为队长。"));
        assert!(infer_res.verified_score.unwrap_or(-10.0) > 0.5);
        assert!(refresh.accepted);

        // 全程硬不变量：海马体 0-bit 未受任何反哺改写
        assert_eq!(
            hippo.episodic.prefix_checksum(hippo.episodic.len()),
            hippo_ck
        );
    }

    /// R-T12：R_0 公共虚词收容房（零停用词表）+ 冲突按需提拔（保「不」隔「了」）+ 句内重复词不再误杀验证。
    #[test]
    fn r_t12_r0_sponge_isolation_polarity_promotion_and_duplicate_word_query() {
        let mut batch: Vec<(String, Vec<String>)> = vec![
            // 多主题句子都以高频捧场词「了」结尾，令「了」自然跨过 Wave-1 零剩余惊奇边界进入 R_0
            ("甲队 赢 决赛 了".into(), vec!["甲队".into(), "赢".into(), "决赛".into(), "了".into()]),
            ("乙队 输 比赛 了".into(), vec!["乙队".into(), "输".into(), "比赛".into(), "了".into()]),
            ("丙船 靠 港口 了".into(), vec!["丙船".into(), "靠".into(), "港口".into(), "了".into()]),
            ("丁车 过 大桥 了".into(), vec!["丁车".into(), "过".into(), "大桥".into(), "了".into()]),
            ("戊鸟 落 枝头 了".into(), vec!["戊鸟".into(), "落".into(), "枝头".into(), "了".into()]),
            ("己鱼 跃 水面 了".into(), vec!["己鱼".into(), "跃".into(), "水面".into(), "了".into()]),
            ("庚花 开 满园 了".into(), vec!["庚花".into(), "开".into(), "满园".into(), "了".into()]),
            ("辛雨 润 农田 了".into(), vec!["辛雨".into(), "润".into(), "农田".into(), "了".into()]),
            ("壬雪 盖 山顶 了".into(), vec!["壬雪".into(), "盖".into(), "山顶".into(), "了".into()]),
            ("癸风 吹 麦浪 了".into(), vec!["癸风".into(), "吹".into(), "麦浪".into(), "了".into()]),
            // 极性最小对压力：刻意让「不」跨多语境同时冲破 b_w 与 d_w 进 R_0，测对称差按需提拔！
            ("小华 开心 笑 了".into(), vec!["小华".into(), "开心".into(), "笑".into(), "了".into()]),
            ("小华 不 开心 哭 了".into(), vec!["小华".into(), "不".into(), "开心".into(), "哭".into(), "了".into()]),
            ("小兰 不 喜欢 雨 了".into(), vec!["小兰".into(), "不".into(), "喜欢".into(), "雨".into(), "了".into()]),
            ("小刚 不 害怕 黑 了".into(), vec!["小刚".into(), "不".into(), "害怕".into(), "黑".into(), "了".into()]),
            ("小明 不 忘记 书 了".into(), vec!["小明".into(), "不".into(), "忘记".into(), "书".into(), "了".into()]),
            ("小红 不 放弃 梦 了".into(), vec!["小红".into(), "不".into(), "放弃".into(), "梦".into(), "了".into()]),
            ("小强 不 抱怨 苦 了".into(), vec!["小强".into(), "不".into(), "抱怨".into(), "苦".into(), "了".into()]),
            ("小芳 不 耽误 课 了".into(), vec!["小芳".into(), "不".into(), "耽误".into(), "课".into(), "了".into()]),
            ("老陈 不 拒绝 茶 了".into(), vec!["老陈".into(), "不".into(), "拒绝".into(), "茶".into(), "了".into()]),
            ("老王 不 错过 车 了".into(), vec!["老王".into(), "不".into(), "错过".into(), "车".into(), "了".into()]),
            // 高频但窄语境的领域主角（「职位」高频出现但共现伙伴集中在窄圈子，b_w 高而 d_w 低 -> 必须保住不被误扫进 R_0！）
            ("职位 提高 带来 权力 了".into(), vec!["职位".into(), "提高".into(), "带来".into(), "权力".into(), "了".into()]),
            ("职位 降低 减少 权力 了".into(), vec!["职位".into(), "降低".into(), "减少".into(), "权力".into(), "了".into()]),
            ("职位 提高 提升 待遇 了".into(), vec!["职位".into(), "提高".into(), "提升".into(), "待遇".into(), "了".into()]),
            ("职位 降低 缩减 待遇 了".into(), vec!["职位".into(), "降低".into(), "缩减".into(), "待遇".into(), "了".into()]),
            ("职位 提高 扩大 权力 了".into(), vec!["职位".into(), "提高".into(), "扩大".into(), "权力".into(), "了".into()]),
            ("职位 降低 削弱 权力 了".into(), vec!["职位".into(), "降低".into(), "削弱".into(), "权力".into(), "了".into()]),
            ("职位 提高 增加 收入 了".into(), vec!["职位".into(), "提高".into(), "增加".into(), "收入".into(), "了".into()]),
            // 句内重复词：「位」同时出现在前缀和句尾
            (
                "每 位 员工 有 座 位 了".into(),
                vec![
                    "每".into(),
                    "位".into(),
                    "员工".into(),
                    "有".into(),
                    "座".into(),
                    "位".into(),
                    "了".into(),
                ],
            ),
        ];

        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let _ = net.ingest_tokenized_batch(&batch);
        let abs = net.discover_containment_abstractions();

        println!(
            "[R-T12] r0_vocab={:?} b/d(了)=({:.2},{:.2}) b/d(不)=({:.2},{:.2}) b/d(职位)=({:.2},{:.2}) promotions={} rooms={} abs={}",
            net.r0_sponge_vocab,
            net.word_base_b.get("了").copied().unwrap_or(0.0),
            net.word_dispersion_d.get("了").copied().unwrap_or(0.0),
            net.word_base_b.get("不").copied().unwrap_or(0.0),
            net.word_dispersion_d.get("不").copied().unwrap_or(0.0),
            net.word_base_b.get("职位").copied().unwrap_or(0.0),
            net.word_dispersion_d.get("职位").copied().unwrap_or(0.0),
            net.r0_promotions,
            net.rooms.len(),
            abs.len()
        );

        // 1. 「了」双指标超阈自动进入 R_0（零硬编码停用词表）且在所有实词房中物理缺席；
        //    高频但窄语境的领域主角「职位」虽 b_w 高但 d_w 低，绝不能被误扫进 R_0！
        assert!(net.is_r0_sponge_word("了"), "「了」应自然跨过双条件边界进入 R_0");
        assert!(
            !net.is_r0_sponge_word("职位"),
            "高频窄语境领域主角「职位」绝不能被误扫进 R_0（b={:.2}, d={:.2}）",
            net.word_base_b.get("职位").copied().unwrap_or(0.0),
            net.word_dispersion_d.get("职位").copied().unwrap_or(0.0)
        );
        let rooms_with_le = net.rooms.iter().filter(|r| r.contains_word("了")).count();
        assert_eq!(rooms_with_le, 0, "未提拔的「了」应在所有实词房物理缺席！");

        // 2. 绝不允许因共尾「了」产生伪汇聚上层房
        for a in &abs {
            assert!(
                !a.patterns.iter().any(|p| p.iter().any(|t| t == "了")),
                "R_0 虚词「了」绝不能引发伪汇聚抽象: {:?}",
                a.patterns
            );
        }

        // 3. 极性对立房必须准确区分「小华 开心 -> 笑」与「小华 不 开心 -> 哭」（即便「不」进了 R_0 也应被对称差按需提拔！）
        let mood_room = net
            .rooms
            .iter()
            .find(|r| r.contains_word("小华") && r.contains_word("笑") && r.contains_word("哭"))
            .expect("极性最小对通过按需提拔「不」应能无冲突同房共存");
        assert!(mood_room.contains_word("不"), "极性开关「不」必须被按需提拔进情绪房");
        assert!(!mood_room.contains_word("了"), "共有捧场词「了」绝不应被顺带提拔进情绪房");
        let q_pos = mood_room.query_target(&["小华".into(), "开心".into()]);
        let q_neg = mood_room.query_target(&["小华".into(), "不".into(), "开心".into()]);
        assert_eq!(q_pos[0].0, "笑");
        assert_eq!(q_neg[0].0, "哭");

        // 4. 句内重复词（「每 位 员工 有 座 位」）不再被前缀屏蔽误杀为 <NONE>
        let dup_room = net
            .rooms
            .iter()
            .find(|r| r.contains_word("员工") && r.contains_word("座"))
            .expect("应存在包含重复词「位」的房间");
        let q_dup = dup_room.query_target(&[
            "每".into(),
            "位".into(),
            "员工".into(),
            "有".into(),
            "座".into(),
        ]);
        assert_eq!(
            q_dup.first().map(|(w, _)| w.as_str()),
            Some("位"),
            "句内重复词「位」应准确召回而非被前缀屏蔽误杀: {:?}",
            q_dup
        );
        // keep batch referenced cleanly
        assert!(!batch.is_empty());
        batch.clear();
    }

    /// R-T13：缺口 ③ 段落级跨句因果衔接（`学徒改任掌柜。职级提高了。` vs `掌柜改任学徒。职级降低了。` vs `职级没有变。`）。
    /// 验证：多句因果不再被句号 `。` 拆断，正反方向自动分房隔离，问前句能连贯推到后句后果并由海马体造句闭环验真！
    #[test]
    fn r_t13_cross_clause_paragraph_causal_linkage_and_consequence_drafting() {
        let raw_paragraphs: Vec<String> = vec![
            "学徒改任掌柜。职级提高了。".into(),
            "水手改任船长。职级提高了。".into(),
            "船长改任水手。职级降低了。".into(),
            "掌柜改任学徒。职级降低了。".into(),
            "见习工改任普通员工。职级没有变。".into(),
            "厂长改任技术总监。职级没有变。".into(),
        ];

        // 1. 先训独立 64 维海马体地基（纯单句形式，与真实流程一致）
        let mut hippo_clauses = Vec::new();
        for p in &raw_paragraphs {
            for part in p.split('。') {
                let t = part.trim();
                if t.chars().count() >= 2 {
                    hippo_clauses.push(format!("{}。", t));
                }
            }
        }
        let mut hcfg = crate::hippocampus_v2::HippocampusV2Config::default();
        hcfg.encoder_cfg.seed = 20261217;
        let mut hippo = HippocampusV2::new(hcfg);
        let _ = hippo.train_foundation(&hippo_clauses, 25);
        let hippo_ck = hippo.episodic.prefix_checksum(hippo.episodic.len());

        // 2. 用段落级因果接口喂入关系网络 V2
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let rep = net.ingest_paragraphs_from_hippocampus(&hippo, &raw_paragraphs);
        let _ = net.discover_containment_abstractions();
        println!(
            "[R-T13] rooms={} obj_words={} r0_vocab={:?}",
            rep.total_rooms, rep.total_objective_words, net.r0_sponge_vocab
        );
        for r in &net.rooms {
            println!("  room#{}: {:?}", r.id, r.sentences);
        }

        // 3. 问前句、闭环推后句：提升 / 降低 / 不变 三个方向必须全部精确区分并通过海马体造句验真！
        let cases = [
            ("学徒改任掌柜", "职级提高了。", "提高"),
            ("掌柜改任学徒", "职级降低了。", "降低"),
            ("见习工改任普通员工", "职级没有变。", "变"),
        ];
        for (q_text, expected_draft, expected_kw) in cases {
            let q_read = hippo.read_sentence(q_text);
            let q_words: Vec<String> = q_read
                .tokens
                .iter()
                .filter(|t| !t.is_empty() && *t != "。" && *t != "，")
                .cloned()
                .collect();
            let res = net.infer_recursive_closed_loop(&q_words, Some(&hippo), 4);
            let refresh = net.refresh_verified_closure(&res);
            println!(
                "[R-T13 query '{}'] q={:?} derived={:?} draft={:?} ver={:?} phi={:.2} ref={}",
                q_text,
                q_words,
                res.newly_derived_words,
                res.drafted_sentence,
                res.verified_score,
                res.equation_phi.violation_energy,
                refresh.accepted
            );
            assert!(
                res.newly_derived_words
                    .iter()
                    .any(|w| w.contains(expected_kw)),
                "query '{}' should derive '{}', got {:?}",
                q_text,
                expected_kw,
                res.newly_derived_words
            );
            assert_eq!(
                res.drafted_sentence.as_deref(),
                Some(expected_draft),
                "query '{}' should draft '{}'",
                q_text,
                expected_draft
            );
            assert!(
                res.verified_score.unwrap_or(-10.0) > 0.35,
                "query '{}' must pass relation verification: {:?}",
                q_text,
                res.verified_score
            );
            assert_eq!(res.equation_phi.violation_energy, 0.0);
            assert!(refresh.accepted);
        }

        // 海马体全程 0-bit 未受任何反哺改写
        assert_eq!(
            hippo.episodic.prefix_checksum(hippo.episodic.len()),
            hippo_ck
        );
    }

    /// R-T14：验证「整组聚合（零 `C(m,2)` 两两相交爆炸）」：
    /// 4 间机制完全不相交的底层房共同指向同一结果词「接触水面」时，
    /// 必须整组凝结为**唯一 1 间** 4 支汇聚混合房（绝不能两两相交炸出 `C(4,2) = 6` 间碎片房！），
    /// 且任意一支查询都能经这唯一上层房精准下潜分流！
    #[test]
    fn r_t14_whole_group_convergence_zero_pairwise_explosion() {
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        // 显式构造 4 间机制完全不相交、但共尾「接触水面」的底层叶房
        let mechanisms = vec![
            vec!["鸟".into(), "踏板".into(), "接触水面".into()],
            vec!["注水".into(), "水面".into(), "接触水面".into()],
            vec!["重物".into(), "滑轮".into(), "接触水面".into()],
            vec!["浮球".into(), "阀门".into(), "接触水面".into()],
        ];
        for (i, sent) in mechanisms.iter().enumerate() {
            let r = RelationRoom::new(i, sent.clone(), net.cfg.seed, net.cfg.room_cfg.clone());
            let rv = r.relation_vec3;
            net.rooms.push(r);
            net.relation_words.push(RelationWord::new(i, i, rv));
            net.sync_room_to_graph(i);
        }

        let abs = net.discover_containment_abstractions();
        println!(
            "[R-T14] discovered_count={} first={:?}",
            abs.len(),
            abs.first()
        );
        // 铁律断言：4 间殊途同归底层房必须整组聚为 1 间 4 支汇聚房（绝非 C(4,2)=6 间！）
        assert_eq!(
            abs.len(),
            1,
            "4 disjoint converging rooms must aggregate into 1 whole-group room, not C(4,2)=6!"
        );
        assert_eq!(abs[0].child_rel_ids, vec![0, 1, 2, 3]);
        assert_eq!(abs[0].witness_count, 4);
        assert_eq!(abs[0].kind, inference::ContainmentKind::Mixed);

        // 4 条支路各自查询都经这唯一上层房精准分流并推出「接触水面」
        for (idx, sent) in mechanisms.iter().enumerate() {
            let res = net.infer_recursive_closed_loop(&sent[..2], None, 4);
            assert_eq!(res.outermost_relations, vec![4]);
            assert!(
                res.newly_derived_words.contains(&"接触水面".to_string()),
                "branch {} failed to derive 接触水面: {:?}",
                idx,
                res.newly_derived_words
            );
            assert_eq!(res.equation_phi.violation_energy, 0.0);
        }
    }

    /// R-T15：纯相对力 3D 单房容量突破（不再硬逼 >95° 钝角）+ 局部链表高重叠房展开重整（出路 A 合并 & 出路 B 冤家静默边界 + 无关旧房 0-bit 不动）。
    #[test]
    fn r_t15_relative_force_3d_capacity_and_local_overlap_consolidation() {
        // 1. 纯相对力单房容量实测：12 组一对一「刘邦 封 人_i -> 爵位_i」（共 26 词！）
        let pairs = [
            ("韩信", "齐王"),
            ("张耳", "赵王"),
            ("彭越", "梁王"),
            ("英布", "九江王"),
            ("卢绾", "燕王"),
            ("陈豨", "代王"),
            ("吴芮", "长沙王"),
            ("臧荼", "北王"),
            ("韩王信", "韩王"),
            ("刘肥", "齐公"),
            ("刘交", "楚王"),
            ("刘贾", "荆王"),
        ];
        let mut cap_net = RelationNetworkV2::new(RelationV2Config::default());
        let cap_batch: Vec<(String, Vec<String>)> = pairs
            .iter()
            .map(|(p, t)| {
                (
                    format!("刘邦封{}为{}。", p, t),
                    vec!["刘邦".into(), "封".into(), (*p).into(), (*t).into()],
                )
            })
            .collect();
        let cap_rep = cap_net.ingest_tokenized_batch(&cap_batch);
        let max_room_sents = cap_net
            .rooms
            .iter()
            .map(|r| r.sentences.len())
            .max()
            .unwrap_or(0);
        let max_room_words = cap_net
            .rooms
            .iter()
            .map(|r| r.word_vecs.len())
            .max()
            .unwrap_or(0);
        let mut recall_ok = 0usize;
        for (p, t) in &pairs {
            let pref = vec!["刘邦".to_string(), "封".to_string(), (*p).to_string()];
            let hit = cap_net.rooms.iter().any(|r| {
                r.contains_word(p)
                    && r.query_target(&pref)
                        .first()
                        .map(|(w, _)| w == t)
                        .unwrap_or(false)
            });
            if hit {
                recall_ok += 1;
            }
        }
        println!(
            "[R-T15A Capacity] pairs=12 rooms={} max_room_sents={} max_room_words={} recall={}/12",
            cap_rep.total_rooms, max_room_sents, max_room_words, recall_ok
        );
        assert_eq!(recall_ok, 12, "all 12 pairs must be recalled 100%");
        assert!(
            max_room_sents >= 8,
            "pure relative force should pack >= 8 1-to-1 pairs into 1 3D room (was capped at 4-6 under obtuse -0.35), got {}",
            max_room_sents
        );

        // 2. 局部高重叠房展开重整：
        //    - 主动房（周宁封林青为队长）与被动冤家房（林青被周宁封为将军）共享 4 词（密度 80%）；
        //    - 另加一间完全无关的水果房，严格检验重整后水果房 0-bit 不动！
        let mut net = RelationNetworkV2::new(RelationV2Config::default());
        let r0 = RelationRoom::new(
            0,
            vec!["周宁".into(), "封".into(), "林青".into(), "为".into(), "队长".into()],
            net.cfg.seed,
            net.cfg.room_cfg.clone(),
        );
        let rv0 = r0.relation_vec3;
        net.rooms.push(r0);
        net.relation_words.push(RelationWord::new(0, 0, rv0));
        net.sync_room_to_graph(0);

        let mut r1 = RelationRoom::new(
            1,
            vec!["林青".into(), "被".into(), "周宁".into(), "封".into(), "为".into(), "将军".into()],
            net.cfg.seed,
            net.cfg.room_cfg.clone(),
        );
        let _ = r1.try_admit(vec![
            "魏平".into(),
            "被".into(),
            "小方".into(),
            "封".into(),
            "为".into(),
            "领队".into(),
        ]);
        let rv1 = r1.relation_vec3;
        net.rooms.push(r1);
        net.relation_words.push(RelationWord::new(1, 1, rv1));
        net.sync_room_to_graph(1);

        let r2 = RelationRoom::new(
            2,
            vec!["苹果".into(), "甜".into(), "水果".into()],
            net.cfg.seed,
            net.cfg.room_cfg.clone(),
        );
        let rv2 = r2.relation_vec3;
        net.rooms.push(r2);
        net.relation_words.push(RelationWord::new(2, 2, rv2));
        net.sync_room_to_graph(2);
        let fruit_ck_before = net.rooms[2].exact_checksum();

        let active_pref = vec!["周宁".into(), "封".into(), "林青".into(), "为".into()];
        let passive_score_before = net.rooms[1].verify_sentence_score(&active_pref);
        let cons_rep = net.consolidate_overlapping_rooms(0.50);
        let passive_score_after = if net.rooms[1].sentences.is_empty() {
            None
        } else {
            net.rooms[1].verify_sentence_score(&active_pref)
        };
        let active_res = net.infer_recursive_closed_loop(&active_pref, None, 4);
        println!(
            "[R-T15B Consolidate] rep={:?} passive_on_active={:?}->{:?} active_derived={:?}",
            cons_rep, passive_score_before, passive_score_after, active_res.newly_derived_words
        );

        assert!(cons_rep.inspected_pairs >= 1);
        assert!(
            active_res.newly_derived_words.contains(&"队长".to_string()),
            "active query 周宁封林青为 must cleanly derive 队长, got {:?}",
            active_res.newly_derived_words
        );
        // 无关水果房严格 0-bit 不动！
        assert_eq!(
            net.rooms[2].exact_checksum(),
            fruit_ck_before,
            "unrelated Fruit room must stay 0-bit untouched during local overlap consolidation!"
        );
    }
}
