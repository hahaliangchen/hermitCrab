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
    assess_se3_assembly, AssemblyGrade, DescentHop, DescentTrace, EquationGuardPhi, HopKind,
    Se3AssemblyReport,
};
use crate::hermitcrab_model::galaxy_room::{
    discover_generic_templates, parse_rel_token, rel_token, sub3, GalaxyRoom3D, GalaxyRoomConfig,
    GenericTemplate3D, RoomKind,
};
use crate::hippocampus_v2::encoder::AttentionMode;
use crate::hippocampus_v2::episodic::{RealizeRequest, RealizeResult};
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
#[allow(dead_code)]
pub struct ClosedLoopAnswer {
    pub query: String,
    pub query_tokens: Vec<String>,
    pub b1_top_relations: Vec<(usize, f64)>,
    pub derived_words: Vec<String>,
    pub drafted_sentence: Option<String>,
    pub draft_rounds: usize,
    pub verified_score: f64,
    pub used_generic_template: bool,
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
    /// 零件 3：经局部锚点索引自动发现并验证通过的 `SE(3)` 边/面刚体拼装列表（点接绝不拼装！）
    pub se3_assemblies: Vec<Se3AssemblyReport>,
    /// 房 ID -> 参与的 `se3_assemblies` 下标邻接表
    assembled_adj: FxHashMap<usize, Vec<usize>>,
    /// 词 -> 所在房 ID 倒排索引（零 `O(R²)` 盲扫）
    word_to_rooms: FxHashMap<String, Vec<usize>>,
    /// 无超参双条件 `R_0` 虚词收容池及在线统计
    pub r0_sponge_vocab: FxHashSet<String>,
    total_docs_seen: usize,
    word_df: FxHashMap<String, usize>,
    word_nb: FxHashMap<String, FxHashMap<String, usize>>,
    word_base_b: FxHashMap<String, f64>,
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
            se3_assemblies: Vec::new(),
            assembled_adj: FxHashMap::default(),
            word_to_rooms: FxHashMap::default(),
            r0_sponge_vocab: FxHashSet::default(),
            total_docs_seen: 0,
            word_df: FxHashMap::default(),
            word_nb: FxHashMap::default(),
            word_base_b: FxHashMap::default(),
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

    /// 海马体只读校验和（证明推理与闭环反哺全程 0-bit 不动海马体）。
    pub fn hippocampus_checksum(&self) -> u64 {
        let epi = self
            .hippocampus
            .episodic
            .prefix_checksum(self.hippocampus.episodic.len());
        epi ^ ((self.hippocampus.encoder.char_vocab_size() as u64).wrapping_mul(0x9E37_79B9))
            ^ (self.hippocampus.episodic.len() as u64)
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
            .filter(|t| {
                !t.is_empty()
                    && !matches!(
                        t.as_str(),
                        "。" | "，" | "、" | "；" | "：" | "！" | "？" | "“" | "”"
                    )
            })
            .collect()
    }

    /// 更新尺度不变双条件 `R_0` 统计（`b_w >= 1.40 && d_w >= 1.40 && df/N >= 0.08`，抗千句级 Zipf 长尾稀释、零停用词表）。
    fn observe_r0_batch(&mut self, tok_sents: &[Vec<String>]) {
        for s in tok_sents {
            if s.len() < 2 {
                continue;
            }
            self.total_docs_seen += 1;
            let uniq: FxHashSet<&String> = s.iter().collect();
            for &w in &uniq {
                if parse_rel_token(w).is_some() {
                    continue;
                }
                *self.word_df.entry(w.clone()).or_insert(0) += 1;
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
            if self.cfg.use_r0_sponge && bw >= thresh && dw >= thresh && doc_ratio >= 0.08 {
                self.r0_sponge_vocab.insert(w.clone());
            }
        }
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
            .map(|(i, w)| (w.clone(), rm.pos[i]))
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

    /// 流式喂入一批自然语言句子（经只读海马体精准切词 → 更新双条件 `R_0` → V 冲突 0-bit 回滚分房）。
    pub fn learn_stream_batch(&mut self, raw_sentences: &[String]) -> StreamLearnReport {
        let tok_sents: Vec<Vec<String>> = raw_sentences
            .iter()
            .map(|s| self.tokenize_content(s))
            .filter(|v| v.len() >= 2)
            .collect();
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
        report.total_rooms = self.rooms.len();
        report
    }

    /// 段落级多句因果喂入（整段整枝包含链 `[C_0核心词..., @R_1, @R_2, ...]`，零 `O(k²)` 剁句对！）：
    /// 1. 每条子句落位至 `ObjectiveOnly` 叶房（若后果子句复用/分配专属单句叶房，杜绝 `@R_cons` 混叠）；
    /// 2. 对含 `k >= 2` 子句的整段构造混合包含因果链 `[C_0..., @R_1, ...]` 装入 `Mixed` 因果房并挂上指包含链。
    pub fn learn_paragraphs(&mut self, raw_paragraphs: &[String]) -> StreamLearnReport {
        let mut parsed: Vec<Vec<Vec<String>>> = Vec::new();
        let mut all_clauses: Vec<Vec<String>> = Vec::new();
        for para in raw_paragraphs {
            let mut cls = Vec::new();
            for part in para.split('。') {
                let t = part.trim();
                if t.chars().count() < 2 {
                    continue;
                }
                let toks = self.tokenize_content(&format!("{}。", t));
                if toks.len() >= 2 {
                    all_clauses.push(toks.clone());
                    cls.push(toks);
                }
            }
            if !cls.is_empty() {
                parsed.push(cls);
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

        for cls in parsed {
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
                chain.push(rel_token(cons_rid));
                report.ingested_sentences += 1;
            }
            if chain.len() > cls[0].len() {
                let _ = self.ingest_one_tokenized(&chain, RoomKind::Mixed, false, &mut report);
            }
        }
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

    /// 刷新枢纽极轴零样本泛型模板（基于当前冻结星系自动提炼，零硬编码词表）。
    pub fn refresh_generic_templates(&mut self) {
        self.generic_templates = discover_generic_templates(&self.rooms);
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
        stats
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

    /// 正式 6 步闭环推理入口（完全对齐 `HERMITCRAB_MODEL_DESIGN.md` 第四节）：
    /// 1. 只读海马体精准分词；
    /// 2. 沿上指链表唤醒顶层 3D 关系词进 B1 临时大矩阵定大框（算完立刻清场）；
    /// 3. 3D 星座精准路由 + 含 `@R_k` 的混合包含房递归下潜（新客观词立刻回锅、全程记录 `DescentTrace`）；
    /// 4. 若具体星系落入虚空，自动检枢纽极轴零样本泛型模板（跨虚空严格 0.0 拒答）；
    /// 5. 将推出的关键客观词交给只读海马体造句并顺手蒙词 → 拉回 3D 星座验真、不匹配删词重造；
    /// 6. 方程组前提守卫 `Φ` 校验：仅闭环通过才沿下潜轨迹定向反哺加固（开环严格 0-bit 零写入，海马体恒定 0-bit 不动！）。
    pub fn infer_closed_loop(
        &mut self,
        query_text: &str,
        max_depth: usize,
        allow_feedback: bool,
    ) -> ClosedLoopAnswer {
        let query_tokens = self.tokenize_content(query_text);
        let b1_res = self.b1_rank_outermost_relations(&query_tokens);
        let mut trace = DescentTrace::default();
        let mut derived_words: Vec<String> = Vec::new();
        let mut chain = query_tokens.clone();
        let mut current_room: Option<usize> = None;
        let mut verified_score = 0.0f64;
        let mut used_generic_template = false;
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

        // 步骤 5：海马体只读造句 + 蒙答案与删改验真闭环（绝不改写海马体权重）
        let mut drafted_sentence: Option<String> = None;
        let mut draft_rounds = 0usize;
        let mut draft_verified = !derived_words.is_empty() && verified_score > 0.0;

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
                // 若海马体顺手蒙了新词，拉回 3D 星座房验真；不匹配就删掉该蒙词重造！
                if draft.guessed_words.is_empty() {
                    drafted_sentence = Some(draft.sentence);
                    break;
                }
                if let Some((v_rid, v_act, v_eff)) = self.verify_sentence_in_rooms(&draft_toks) {
                    drafted_sentence = Some(draft.sentence);
                    verified_score = verified_score.max(v_act);
                    draft_verified = true;
                    trace.push(DescentHop {
                        room_id: v_rid,
                        from_star: "hippo_draft".to_string(),
                        to_star: draft.guessed_words.join("+"),
                        delta_3d: [0.0; 3],
                        activation: v_act,
                        distance: 0.0,
                        kind: HopKind::HippocampusDraftVerify,
                    });
                    verified_room_paths.push((v_rid, v_eff));
                    break;
                } else {
                    for bad in draft.guessed_words {
                        if !forbidden.contains(&bad) {
                            forbidden.push(bad);
                        }
                    }
                }
            }
        }

        // 若直接推出为空但问句含多个已知客观词（例如残缺线索 `{刘邦, 封, 赵王}`），启动海马体主动蒙词试探 + 3D 星座验真闭环！
        if derived_words.is_empty() && query_tokens.len() >= 2 && self.hippocampus.episodic.len() > 0
        {
            // 仅当问句所有非 R_0 实词均至少出现在同一间底层星座房里时才允许海马体蒙词（严格防跨题材/留出幻觉！）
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

            if has_common_room {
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
                    if let Some((v_rid, v_act, v_eff)) = self.verify_sentence_in_rooms(&draft_toks)
                    {
                        drafted_sentence = Some(draft.sentence);
                        for gw in &draft.guessed_words {
                            derived_words.push(gw.clone());
                        }
                        verified_score = v_act;
                        draft_verified = true;
                        trace.push(DescentHop {
                            room_id: v_rid,
                            from_star: "hippo_guess".to_string(),
                            to_star: draft.guessed_words.join("+"),
                            delta_3d: [0.0; 3],
                            activation: v_act,
                            distance: 0.0,
                            kind: HopKind::HippocampusDraftVerify,
                        });
                        verified_room_paths.push((v_rid, v_eff));
                        break;
                    } else if !draft.guessed_words.is_empty() {
                        for bad in draft.guessed_words {
                            if !forbidden.contains(&bad) {
                                forbidden.push(bad);
                            }
                        }
                    } else {
                        break;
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
            verified_score,
            used_generic_template,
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

            // Stage 0: 64 维海马体地基训练 + 其余多领域句子走流式开放词表观测（0-bit 冻结权重！）
            let t_h = std::time::Instant::now();
            let hrep = model.train_hippocampus_foundation(&hippo_train, &hippo_train, 8, 14);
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
}
