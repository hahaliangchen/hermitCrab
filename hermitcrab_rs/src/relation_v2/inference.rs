//! 基于「包含关系（无环 DAG）」的抽象结晶、点/边/面空间拼装、相对方程组记录与实时递归下潜闭环。
//!
//! 核心原则（严格对齐 `docs/HERMITCRAB_MODEL_DESIGN.md`、`docs/SESSION_20261215_ROUND10_RESULTS_AND_RUBIK_CUBE.md` §5.2–5.3
//! 与 `docs/HERMITCRAB_CLOSED_LOOP_SPEC.md` 考题 1–4）：
//! 1. **不硬划楼层、只看包含关系**：关系房里可全包客观词（底层/同级），可全包下层关系词（纯抽象），
//!    也可**同时包含客观词与关系词**（半抽象混合房，如 `[刘邦, @R0, @R1]` 或 `[@Ra, 接触水面]`）；
//! 2. **点 / 边 / 面 空间拼装红线**：
//!    - `Point`（仅共享 1 词，如水果房 ↔ 手机房仅共享 `苹果`）：**只唤醒、绝不硬拼旋转（`fused = false`）**；
//!    - `Edge`（2 个非共线一致锚点）/ `Face`（≥ 3 个非共线一致锚点）：共享完整接口且几何一致（`rms <= 0.20`）时，
//!      才通过刚体对齐统一两房相对坐标系（`fused = true`），服务带约束下潜与零共现迁移；
//! 3. **相对约束方程组 $\Phi_\gamma$ 记录下潜过程**：把一次下潜凝结为主关系 + 逐条可查前提守卫
//!    （`g1_rel_order` / `g2_relu2_active` / `g3_no_v_conflict` / `g4_distinct_sources`）及等价非负能量 `E_γ = Σ ReLU²(-g_k)`；
//! 4. **实时双向确认递归下潜 + 新客观词回锅**：沿包含链摸到最外层 → B1 大矩阵定大框 → 实时递归下潜，
//!    碰见关系词继续钻、碰见客观词立刻回锅重算，并可交海马体造句与关系房闭环验真。

use crate::hippocampus_v2::episodic::RealizeRequest;
use crate::hippocampus_v2::HippocampusV2;
use crate::relation_v2::cold_matrix::{dot3, mat3x3_vec, normalize3};
use crate::relation_v2::network::{climb_to_top_relations, RelationWord};
use crate::relation_v2::room::RelationRoom;
use crate::relation_v2::RelationNetworkV2;
use rustc_hash::FxHashSet;

const BRIDGE_GAMMA: f64 = 0.72;

/// 关系词在更高层关系空间里作为参与者时的规范引用符号（与客观词自然共存于同一 3×6 Q/K 空间）。
pub fn rel_token(rel_id: usize) -> String {
    format!("@R{}", rel_id)
}

pub fn parse_rel_token(tok: &str) -> Option<usize> {
    tok.strip_prefix("@R")?.parse::<usize>().ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentKind {
    /// 全包具体客观词（底层事实房 / 同级横向关系）
    ObjectiveOnly,
    /// 既有具体客观词、又有下层关系词（半抽象混合房）
    Mixed,
    /// 全包下层关系词（纯抽象关系房）
    PureRelation,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DiscoveredAbstraction {
    pub upper_room_id: usize,
    pub kind: ContainmentKind,
    pub patterns: Vec<Vec<String>>,
    pub child_rel_ids: Vec<usize>,
    pub witness_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssemblyGrade {
    /// 无共享词
    Isolated,
    /// 点接（仅共享 1 个词，如「苹果」）：只负责唤醒，绝不强拼旋转（`fused = false`）
    Point,
    /// 共享 ≥ 2 词但共线或几何漂移超阈（拒拼，`fused = false`）
    Drifted,
    /// 边接（2 个非共线一致接口词，`fused = true`）
    Edge,
    /// 面接（≥ 3 个非共线一致接口词，`fused = true`）
    Face,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SpatialAssemblyAssessment {
    pub room_a: usize,
    pub room_b: usize,
    pub grade: AssemblyGrade,
    pub fused: bool,
    pub shared_anchors: Vec<String>,
    pub interface_rms: f64,
    /// 仅在 `fused == true`（Edge / Face）时给出统一相对坐标的刚体对齐矩阵 `R_{A -> B} ∈ SO(3)`
    pub rotation_a_to_b: Option<[[f64; 3]; 3]>,
    pub orthogonality_err: f64,
    pub determinant: f64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AssembledTransportResult {
    pub src_word: String,
    pub assembly: SpatialAssemblyAssessment,
    pub direct_predictions: Vec<(String, f64)>,
    pub chained_predictions: Vec<(String, f64)>,
}

/// 相对约束方程组 $\Phi_\gamma$ 中的单条可逐项检查的前提守卫（错了能一眼定位坏掉的那条前提）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct GuardTerm {
    pub name: &'static str,
    pub margin: f64,
    pub passed: bool,
}

/// 记录一次递归下潜路径的相对约束方程组 $\Phi_\gamma$（主关系 + 守卫不等式 + 等价 ReLU² 违背能量）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RelativeEquationPhi {
    pub root_words: Vec<String>,
    pub derived_targets: Vec<String>,
    pub room_chain: Vec<usize>,
    pub guards: Vec<GuardTerm>,
    /// 单方程等价形式：E_γ = sum_k ReLU²(-g_k)，全部守卫成立时严格 == 0.0
    pub violation_energy: f64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum DescentStep {
    /// 进入某间关系房（可能是顶层/混合/底层）
    EnterRoom { room_id: usize, kind: ContainmentKind },
    /// 命中子关系词，实时递归下潜
    DescendRelation { from_room: usize, child_rel_id: usize },
    /// 到底推出具体客观词，并立刻回锅写入 active_words 参与后续计算
    LeafDerived {
        room_id: usize,
        prefix: Vec<String>,
        derived_word: String,
        score: f64,
    },
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ClosureRefreshReport {
    pub accepted: bool,
    pub refreshed_rooms: Vec<usize>,
    pub rolled_back_rooms: Vec<usize>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RecursiveInferenceResult {
    pub query_words: Vec<String>,
    pub outermost_relations: Vec<usize>,
    pub b1_retained_relations: Vec<(usize, f64)>,
    pub active_words_final: Vec<String>,
    pub newly_derived_words: Vec<String>,
    pub trace: Vec<DescentStep>,
    /// 本次下潜凝结出的可检查相对约束方程组 $\Phi_\gamma$
    pub equation_phi: RelativeEquationPhi,
    pub drafted_sentence: Option<String>,
    pub verified_score: Option<f64>,
}

impl RelationNetworkV2 {
    /// 判断某间关系房的包含形态（纯客观词 / 混合半抽象 / 纯关系词）。
    pub fn room_containment_kind(&self, room_id: usize) -> ContainmentKind {
        let Some(room) = self.rooms.get(room_id) else {
            return ContainmentKind::ObjectiveOnly;
        };
        let mut has_obj = false;
        let mut has_rel = false;
        for tok in room.word_vecs.keys() {
            if parse_rel_token(tok).is_some() {
                has_rel = true;
            } else {
                has_obj = true;
            }
        }
        match (has_obj, has_rel) {
            (true, false) | (false, false) => ContainmentKind::ObjectiveOnly,
            (true, true) => ContainmentKind::Mixed,
            (false, true) => ContainmentKind::PureRelation,
        }
    }

    /// 检查 `child_id` 是否直接或间接包含 `ancestor_id`（确保包含关系严格无环 DAG）。
    fn contains_descendant(&self, room_id: usize, target_rel: usize) -> bool {
        let mut stack = vec![room_id];
        let mut visited = FxHashSet::default();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(room) = self.rooms.get(cur) {
                for tok in room.word_vecs.keys() {
                    if let Some(cid) = parse_rel_token(tok) {
                        if cid == target_rel {
                            return true;
                        }
                        stack.push(cid);
                    }
                }
            }
        }
        false
    }

    /// 显式/自动创建一间包含关系词（可与具体客观词混合）的上层关系房，并建立无环包含链。
    fn create_upper_containment_room(
        &mut self,
        patterns: Vec<Vec<String>>,
        child_rel_ids: &[usize],
    ) -> Option<usize> {
        if patterns.is_empty() || child_rel_ids.is_empty() {
            return None;
        }
        // 去重：若已存在包含完全相同模式集合的上层房则不重复造轮子
        if self.rooms.iter().any(|r| {
            patterns
                .iter()
                .all(|p| r.sentences.iter().any(|s| s == p))
                && r.sentences.len() == patterns.len()
        }) {
            return None;
        }

        let new_rid = self.rooms.len();
        // 防环校验（新房 id 尚未被任何人包含，此处顺便检查子关系彼此合法）
        for &cid in child_rel_ids {
            if cid >= self.rooms.len() || self.contains_descendant(cid, new_rid) {
                return None;
            }
        }

        let mut room = RelationRoom::new(
            new_rid,
            patterns[0].clone(),
            self.cfg.seed,
            self.cfg.room_cfg.clone(),
        );
        for pat in patterns.iter().skip(1) {
            let _ = room.try_admit(pat.clone());
        }
        let rel_vec3 = room.relation_vec3;
        self.rooms.push(room);
        self.relation_words
            .push(RelationWord::new(new_rid, new_rid, rel_vec3));

        // 挂上指包含链：仅对实际成功装入本上层房的子关系词挂链（自身恒定 3 维）；若房内混有具体客观词也一并挂链
        for &cid in child_rel_ids {
            if self.rooms[new_rid].contains_word(&rel_token(cid)) {
                self.link_relation_parent(cid, new_rid);
            }
        }
        let obj_members: Vec<String> = self.rooms[new_rid]
            .word_vecs
            .keys()
            .filter(|t| parse_rel_token(t).is_none())
            .cloned()
            .collect();
        for w in obj_members {
            if let Some(coord3) = self.rooms[new_rid].word_3d_coord(&w) {
                let ow = self
                    .objective_words
                    .entry(w.clone())
                    .or_insert_with(|| crate::relation_v2::network::ObjectiveWord::new(w));
                ow.attach_relation(new_rid, coord3);
            }
        }
        Some(new_rid)
    }

    /// 纯「去成分找不同」自动发现两类纵向包含关系（零手写规则、零全库 `O(R²)` 两两相交、零 `C(m,2)` 碎片爆炸）：
    /// 1. **链式组合抽象（按桥接词倒排索引，仅扫描真实共享桥词的链，要求 ≥ 2 条独立桥接路径）**：
    ///    - 若 `R_a` 与 `R_b` 之间有 ≥ 2 个不同非 `R_0` 桥接词（如 `齐王/赵王`）把 `R_a` 的尾连到 `R_b` 的头：
    ///      - 若所有见证句在 `R_a` 中共享同一个不变主语（如全都是 `刘邦`），长出**半抽象混合房** `[刘邦, @Ra, @Rb]`；
    ///      - 若见证句连主语都不同（如既有 `刘邦` 又有 `周宁`），剥离具体主语，长出**纯抽象房** `[@Ra, @Rb]`。
    /// 2. **多路径「殊途同归」整组汇聚抽象（`O(R)` 按结果词整组聚合，绝不两两配对拆成 `C(m,2)` 间碎片房！）**：
    ///    - 单遍扫过全部底层房，按非 `R_0` 结果尾词 `outcome` 归组；
    ///    - 凡是同指 `outcome` 且非尾机制词集合彼此不相交的 `m ≥ 2` 间底层房，**整组凝结为唯一 1 间汇聚混合房**
    ///      `{[@R_1, outcome], [@R_2, outcome], ..., [@R_m, outcome]}`。
    pub fn discover_containment_abstractions(&mut self) -> Vec<DiscoveredAbstraction> {
        let mut created = Vec::new();
        let base_room_count = self.rooms.len();

        // 1. 链式组合抽象：先用 O(R) 建「尾词 -> 源房」与「头词 -> 目标房」倒排索引，绝不做全库 R×R 两两相交
        let mut tail_index: rustc_hash::FxHashMap<String, Vec<(usize, String)>> =
            rustc_hash::FxHashMap::default();
        let mut head_index: rustc_hash::FxHashMap<String, Vec<usize>> =
            rustc_hash::FxHashMap::default();
        let mut head_seen_per_room: rustc_hash::FxHashSet<(String, usize)> = FxHashSet::default();

        for rid in 0..base_room_count {
            if self.room_containment_kind(rid) != ContainmentKind::ObjectiveOnly {
                continue;
            }
            for s in &self.rooms[rid].sentences {
                if s.len() < 2 {
                    continue;
                }
                let head = &s[0];
                let tail = s.last().unwrap();
                if !self.is_r0_sponge_word(tail) {
                    tail_index
                        .entry(tail.clone())
                        .or_default()
                        .push((rid, head.clone()));
                }
                if !self.is_r0_sponge_word(head)
                    && head_seen_per_room.insert((head.clone(), rid))
                {
                    head_index.entry(head.clone()).or_default().push(rid);
                }
            }
        }

        // 仅沿真实共享桥接词累加 (ra -> rb) 的独立桥词集与主语集
        let mut chain_map: rustc_hash::FxHashMap<(usize, usize), (FxHashSet<String>, FxHashSet<String>)> =
            rustc_hash::FxHashMap::default();
        for (bridge, src_entries) in &tail_index {
            let Some(dst_rooms) = head_index.get(bridge) else {
                continue;
            };
            for &(ra, ref head_a) in src_entries {
                for &rb in dst_rooms {
                    if ra == rb {
                        continue;
                    }
                    let entry = chain_map.entry((ra, rb)).or_default();
                    entry.0.insert(bridge.clone());
                    entry.1.insert(head_a.clone());
                }
            }
        }

        let mut chain_keys: Vec<(usize, usize)> = chain_map.keys().copied().collect();
        chain_keys.sort();
        let mut chain_candidates: Vec<(Vec<Vec<String>>, Vec<usize>, usize)> = Vec::new();
        for (ra, rb) in chain_keys {
            let (distinct_bridges, head_words_a) = &chain_map[&(ra, rb)];
            // 铁律：至少 ≥ 2 条独立桥接路径才抽象为上层，单锚点不强行抽象
            if distinct_bridges.len() >= 2 {
                let pat = if head_words_a.len() == 1 {
                    let const_head = head_words_a.iter().next().unwrap().clone();
                    vec![const_head, rel_token(ra), rel_token(rb)]
                } else {
                    vec![rel_token(ra), rel_token(rb)]
                };
                chain_candidates.push((vec![pat], vec![ra, rb], distinct_bridges.len()));
            }
        }

        for (pats, children, w_cnt) in chain_candidates {
            if let Some(upper_id) = self.create_upper_containment_room(pats.clone(), &children) {
                let kind = self.room_containment_kind(upper_id);
                created.push(DiscoveredAbstraction {
                    upper_room_id: upper_id,
                    kind,
                    patterns: pats,
                    child_rel_ids: children,
                    witness_count: w_cnt,
                });
            }
        }

        // 2. 多路径「殊途同归」整组汇聚抽象（严格 O(R) 按 outcome 归组，m 间不相交底层房只凝结为 1 间整组汇聚房，零 C(m,2)！）
        let mut outcome_groups: rustc_hash::FxHashMap<String, Vec<(usize, FxHashSet<String>)>> =
            rustc_hash::FxHashMap::default();
        for rid in 0..base_room_count {
            if self.room_containment_kind(rid) != ContainmentKind::ObjectiveOnly {
                continue;
            }
            let mut per_tail_mech: rustc_hash::FxHashMap<&String, FxHashSet<String>> =
                rustc_hash::FxHashMap::default();
            for s in &self.rooms[rid].sentences {
                if s.len() < 2 {
                    continue;
                }
                let tail = s.last().unwrap();
                if self.is_r0_sponge_word(tail) {
                    continue;
                }
                let mech = per_tail_mech.entry(tail).or_default();
                for w in &s[..s.len() - 1] {
                    mech.insert(w.clone());
                }
            }
            for (tail, mech) in per_tail_mech {
                if !mech.is_empty() {
                    outcome_groups
                        .entry(tail.clone())
                        .or_default()
                        .push((rid, mech));
                }
            }
        }

        let mut outcomes: Vec<String> = outcome_groups.keys().cloned().collect();
        outcomes.sort();
        let mut conv_candidates: Vec<(Vec<Vec<String>>, Vec<usize>, usize)> = Vec::new();
        for outcome in outcomes {
            let members = &outcome_groups[&outcome];
            if members.len() < 2 {
                continue;
            }
            // 整组选出机制词集合彼此互不相交的全部支路，统一装进同一间汇聚混合房（绝不两两拆碎！）
            let mut chosen_rooms: Vec<usize> = Vec::new();
            let mut used_mechs: FxHashSet<&str> = FxHashSet::default();
            for (rid, mech) in members {
                if mech.iter().all(|m| !used_mechs.contains(m.as_str())) {
                    chosen_rooms.push(*rid);
                    for m in mech {
                        used_mechs.insert(m.as_str());
                    }
                }
            }
            if chosen_rooms.len() >= 2 {
                let pats: Vec<Vec<String>> = chosen_rooms
                    .iter()
                    .map(|&r| vec![rel_token(r), outcome.clone()])
                    .collect();
                let w_cnt = chosen_rooms.len();
                conv_candidates.push((pats, chosen_rooms, w_cnt));
            }
        }

        for (pats, children, w_cnt) in conv_candidates {
            if let Some(upper_id) = self.create_upper_containment_room(pats.clone(), &children) {
                let kind = self.room_containment_kind(upper_id);
                created.push(DiscoveredAbstraction {
                    upper_room_id: upper_id,
                    kind,
                    patterns: pats,
                    child_rel_ids: children,
                    witness_count: w_cnt,
                });
            }
        }

        created
    }

    /// 严格按「点 / 边 / 面」分级评估两间独立关系房是否满足空间拼装条件：
    /// - 0 共享词 -> `Isolated` (`fused=false`)
    /// - 1 共享词（如「苹果」）-> **`Point` (`fused=false`，只唤醒、绝不硬拼旋转！)**
    /// - ≥ 2 共享词：检验非共线（夹角 > 5°）与统一相对坐标对齐后的接口误差 `rms <= rms_tol`：
    ///   - 通过则判 `Edge`（2 词）或 `Face`（≥ 3 词），`fused = true`，返回精确 `R_{A -> B} ∈ SO(3)`；
    ///   - 共线或漂移超阈则判 `Drifted`（`fused = false`）。
    pub fn assess_spatial_assembly(
        &self,
        room_a: usize,
        room_b: usize,
        rms_tol: f64,
    ) -> SpatialAssemblyAssessment {
        let (Some(ra), Some(rb)) = (self.rooms.get(room_a), self.rooms.get(room_b)) else {
            return SpatialAssemblyAssessment {
                room_a,
                room_b,
                grade: AssemblyGrade::Isolated,
                fused: false,
                shared_anchors: Vec::new(),
                interface_rms: f64::INFINITY,
                rotation_a_to_b: None,
                orthogonality_err: 0.0,
                determinant: 0.0,
            };
        };

        let mut anchors: Vec<String> = ra
            .word_vecs
            .keys()
            .filter(|w| {
                parse_rel_token(w).is_none()
                    && rb.contains_word(w)
                    && (!self.is_r0_sponge_word(w)
                        || (ra.promoted_r0_words.contains(*w) && rb.promoted_r0_words.contains(*w)))
            })
            .cloned()
            .collect();
        anchors.sort();

        if anchors.is_empty() {
            return SpatialAssemblyAssessment {
                room_a,
                room_b,
                grade: AssemblyGrade::Isolated,
                fused: false,
                shared_anchors: anchors,
                interface_rms: f64::INFINITY,
                rotation_a_to_b: None,
                orthogonality_err: 0.0,
                determinant: 0.0,
            };
        }
        if anchors.len() == 1 {
            // 铁律：单锚点点接（如「苹果」）只负责唤醒，绝不硬算单点旋转拼装！
            return SpatialAssemblyAssessment {
                room_a,
                room_b,
                grade: AssemblyGrade::Point,
                fused: false,
                shared_anchors: anchors,
                interface_rms: 0.0,
                rotation_a_to_b: None,
                orthogonality_err: 0.0,
                determinant: 0.0,
            };
        }

        let qa_list: Vec<[f64; 3]> = anchors.iter().filter_map(|w| ra.q_unit_3d(w)).collect();
        let qb_list: Vec<[f64; 3]> = anchors.iter().filter_map(|w| rb.q_unit_3d(w)).collect();
        if qa_list.len() < 2 || qb_list.len() < 2 {
            return SpatialAssemblyAssessment {
                room_a,
                room_b,
                grade: AssemblyGrade::Drifted,
                fused: false,
                shared_anchors: anchors,
                interface_rms: f64::INFINITY,
                rotation_a_to_b: None,
                orthogonality_err: 0.0,
                determinant: 0.0,
            };
        }

        // 找夹角最张开的一对非共线接口词（要求正弦 > sin(5°) ≈ 0.0872）
        let mut best_pair: Option<(usize, usize, f64)> = None;
        for i in 0..qa_list.len() {
            for j in (i + 1)..qa_list.len() {
                let ca = cross3(&qa_list[i], &qa_list[j]);
                let cb = cross3(&qb_list[i], &qb_list[j]);
                let sin_min = dot3(&ca, &ca).sqrt().min(dot3(&cb, &cb).sqrt());
                if sin_min > 0.0872 {
                    let better = match best_pair {
                        None => true,
                        Some((_, _, s)) => sin_min > s,
                    };
                    if better {
                        best_pair = Some((i, j, sin_min));
                    }
                }
            }
        }
        let Some((p0, p1, _)) = best_pair else {
            return SpatialAssemblyAssessment {
                room_a,
                room_b,
                grade: AssemblyGrade::Drifted,
                fused: false,
                shared_anchors: anchors,
                interface_rms: f64::INFINITY,
                rotation_a_to_b: None,
                orthogonality_err: 0.0,
                determinant: 0.0,
            };
        };

        // 用两根非共线接口词唯一锁定刚体对齐 R ∈ SO(3)（先对齐 p0，再绕 b[p0] 轴滚转对齐 p1）
        let r0 = so3_align_unit_vectors(qa_list[p0], qb_list[p0]);
        let ra1 = mat3x3_vec(&r0, &qa_list[p1]);
        let roll = so3_roll_around_axis(qb_list[p0], ra1, qb_list[p1]);
        let rot = mat3x3_mul(&roll, &r0);
        let (orth_err, det) = so3_metrics(&rot);

        // 复验全部共享接口词在统一相对坐标系下的一致性 RMS
        let mut sq_err = 0.0;
        for (va, vb) in qa_list.iter().zip(qb_list.iter()) {
            let mapped = mat3x3_vec(&rot, va);
            let dx = mapped[0] - vb[0];
            let dy = mapped[1] - vb[1];
            let dz = mapped[2] - vb[2];
            sq_err += dx * dx + dy * dy + dz * dz;
        }
        let rms = (sq_err / qa_list.len() as f64).sqrt();
        if rms > rms_tol || (det - 1.0).abs() > 1e-6 {
            return SpatialAssemblyAssessment {
                room_a,
                room_b,
                grade: AssemblyGrade::Drifted,
                fused: false,
                shared_anchors: anchors,
                interface_rms: rms,
                rotation_a_to_b: None,
                orthogonality_err: orth_err,
                determinant: det,
            };
        }

        let grade = if anchors.len() >= 3 {
            AssemblyGrade::Face
        } else {
            AssemblyGrade::Edge
        };
        SpatialAssemblyAssessment {
            room_a,
            room_b,
            grade,
            fused: true,
            shared_anchors: anchors,
            interface_rms: rms,
            rotation_a_to_b: Some(rot),
            orthogonality_err: orth_err,
            determinant: det,
        }
    }

    /// 仅当两间房通过「边接 / 面接」空间拼装（`fused == true`）时，才在统一相对坐标系内把源词映入目标房；
    /// 遇单锚点 `Point` 或几何漂移 `Drifted` 时严格 fail-closed 返回 `None`（绝不硬拼！）。
    pub fn transport_across_assembled_rooms(
        &self,
        src_word: &str,
        src_room_id: usize,
        dst_room_id: usize,
        rms_tol: f64,
    ) -> Option<AssembledTransportResult> {
        let assembly = self.assess_spatial_assembly(src_room_id, dst_room_id, rms_tol);
        if !assembly.fused {
            return None;
        }
        let rot = assembly.rotation_a_to_b?;
        let src_room = self.rooms.get(src_room_id)?;
        let dst_room = self.rooms.get(dst_room_id)?;
        let q_src_word = src_room.q_vec_3d(src_word)?;
        let q_in_dst = mat3x3_vec(&rot, &q_src_word);

        let mut direct_preds: Vec<(String, f64)> = dst_room
            .word_vecs
            .keys()
            .filter(|w| !assembly.shared_anchors.iter().any(|a| a == *w) && w.as_str() != src_word)
            .filter_map(|w| {
                let k = dst_room.k_vec_3d(w)?;
                Some((w.clone(), dot3(&q_in_dst, &k)))
            })
            .collect();
        direct_preds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut chained_preds = Vec::new();
        if let Some((best_mid, _)) = direct_preds.first() {
            if let Some(q_mid) = dst_room.q_vec_3d(best_mid) {
                let left2 = [
                    BRIDGE_GAMMA * q_in_dst[0] + q_mid[0],
                    BRIDGE_GAMMA * q_in_dst[1] + q_mid[1],
                    BRIDGE_GAMMA * q_in_dst[2] + q_mid[2],
                ];
                chained_preds = dst_room
                    .word_vecs
                    .keys()
                    .filter(|w| {
                        w.as_str() != best_mid.as_str()
                            && !assembly.shared_anchors.iter().any(|a| a == *w)
                            && w.as_str() != src_word
                    })
                    .filter_map(|w| {
                        let k = dst_room.k_vec_3d(w)?;
                        Some((w.clone(), dot3(&left2, &k)))
                    })
                    .collect();
                chained_preds
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            }
        }

        Some(AssembledTransportResult {
            src_word: src_word.to_string(),
            assembly,
            direct_predictions: direct_preds,
            chained_predictions: chained_preds,
        })
    }

    /// 完整正式推理闭环（严格按主干文档第四节）：
    /// ① 沿包含链摸到最外层顶层关系词 → ② 进 B1 动态大矩阵临时排座定大框并立即清场 →
    /// ③ 带着问句客观词**实时递归下潜**（碰见关系词继续钻、碰见客观词立刻**回锅**写入 active_words 参与后续计算）→
    /// ④ 可选交给只读海马体造句并由关系房 Q/K 闭环验真。
    pub fn infer_recursive_closed_loop(
        &mut self,
        query_words: &[String],
        hippo: Option<&HippocampusV2>,
        max_depth: usize,
    ) -> RecursiveInferenceResult {
        // Step ②：每个客观词沿包含链表一路摸到最外层关系词
        let mut starts = Vec::new();
        for w in query_words {
            if let Some(ow) = self.objective_words.get(w) {
                starts.extend(ow.parent_relations.iter().copied());
            }
        }
        let outermost = climb_to_top_relations(&starts, &self.relation_words);

        // Step ③：送进 B1 动态大矩阵临时对齐排座定大框，算完立刻清场
        let b1_res = self.reason_top_level_with_b1(query_words, Some(outermost.clone()), true);
        let retained = b1_res.retained_relations.clone();

        let mut active_words: Vec<String> = query_words.to_vec();
        let mut newly_derived: Vec<String> = Vec::new();
        let mut trace: Vec<DescentStep> = Vec::new();
        let mut visited_rooms: FxHashSet<usize> = FxHashSet::default();

        // Step ④：双向确认排序——优先进入覆盖问句非 R_0 实词最多、且 B1 共振最强的候选根房；
        // 避免仅匹配 1~2 个泛词的无关叶房抢跑截胡完整前提的因果混合房或诱导 OOV 幻觉！
        let query_content_cnt = query_words
            .iter()
            .filter(|w| !self.is_r0_sponge_word(w))
            .count()
            .max(1);
        let b1_score_map: rustc_hash::FxHashMap<usize, f64> =
            retained.iter().copied().collect();
        let mut candidate_roots: Vec<usize> = if !retained.is_empty() {
            retained.iter().map(|(id, _)| *id).collect()
        } else {
            outermost.clone()
        };
        // 相干覆盖度：取「本房自身直接覆盖」与「单个子房覆盖」的最大值（严禁把分散在两个无关子房的零散词硬拼成假高覆盖！）
        let room_query_coverage = |rid: usize| -> usize {
            let Some(r) = self.rooms.get(rid) else {
                return 0;
            };
            let direct = query_words
                .iter()
                .filter(|w| !self.is_r0_sponge_word(w) && r.contains_word(w))
                .collect::<FxHashSet<_>>()
                .len();
            let mut best = direct;
            for tok in r.word_vecs.keys() {
                if let Some(cid) = parse_rel_token(tok) {
                    if let Some(cr) = self.rooms.get(cid) {
                        let c_cov = query_words
                            .iter()
                            .filter(|w| !self.is_r0_sponge_word(w) && cr.contains_word(w))
                            .collect::<FxHashSet<_>>()
                            .len();
                        if c_cov > best {
                            best = c_cov;
                        }
                    }
                }
            }
            best
        };
        let room_prefix_fit = |rid: usize| -> f64 {
            let Some(r) = self.rooms.get(rid) else {
                return f64::NEG_INFINITY;
            };
            let pref: Vec<String> = query_words
                .iter()
                .filter(|w| r.contains_word(w))
                .cloned()
                .collect();
            if pref.len() >= 2 {
                r.verify_sentence_score(&pref).unwrap_or(f64::NEG_INFINITY)
            } else {
                // 对纯抽象/子房包裹型混合房（如 `[刘邦, @R0, @R1]`），取被命中子房的最高有序拟合分
                let mut best = f64::NEG_INFINITY;
                for tok in r.word_vecs.keys() {
                    if let Some(cid) = parse_rel_token(tok) {
                        if let Some(cr) = self.rooms.get(cid) {
                            let cpref: Vec<String> = query_words
                                .iter()
                                .filter(|w| cr.contains_word(w))
                                .cloned()
                                .collect();
                            if cpref.len() >= 2 {
                                if let Some(sc) = cr.verify_sentence_score(&cpref) {
                                    if sc > best {
                                        best = sc;
                                    }
                                }
                            }
                        }
                    }
                }
                best
            }
        };
        candidate_roots.sort_by(|&a, &b| {
            let ca = room_query_coverage(a);
            let cb = room_query_coverage(b);
            let fa = room_prefix_fit(a);
            let fb = room_prefix_fit(b);
            let fa_ok = fa > 0.70;
            let fb_ok = fb > 0.70;
            let ma = self.room_containment_kind(a) != ContainmentKind::ObjectiveOnly;
            let mb = self.room_containment_kind(b) != ContainmentKind::ObjectiveOnly;
            let sa = b1_score_map.get(&a).copied().unwrap_or(0.0);
            let sb = b1_score_map.get(&b).copied().unwrap_or(0.0);
            cb.cmp(&ca)
                .then_with(|| fb_ok.cmp(&fa_ok))
                .then_with(|| mb.cmp(&ma))
                .then_with(|| fb.total_cmp(&fa))
                .then_with(|| sb.total_cmp(&sa))
                .then_with(|| a.cmp(&b))
        });

        for &top_rid in &candidate_roots {
            // 双向确认底线：若问句含 ≥ 3 个非 R_0 词，候选顶层房必须覆盖过半问句核心词（防 OOV 主语被 2 个动词凑数幻觉！）
            if query_content_cnt >= 3 && room_query_coverage(top_rid) * 2 <= query_content_cnt {
                continue;
            }
            self.descend_room(
                top_rid,
                0,
                max_depth,
                &mut active_words,
                &mut newly_derived,
                &mut trace,
                &mut visited_rooms,
            );
            if !newly_derived.is_empty() {
                break;
            }
        }

        // Step ⑤：若接了海马体且推出了新客观词，拿叶房里的纯客观词（严禁把内部 @R 关系引用喂给海马体！）造句并验真
        let mut drafted_sentence = None;
        let mut verified_score = None;
        if let Some(h) = hippo {
            if !newly_derived.is_empty() {
                let leaf_keys: Vec<String> = trace
                    .iter()
                    .rev()
                    .find_map(|st| match st {
                        DescentStep::LeafDerived {
                            room_id,
                            prefix,
                            derived_word,
                            ..
                        } if self.room_containment_kind(*room_id)
                            == ContainmentKind::ObjectiveOnly =>
                        {
                            let mut ks: Vec<String> = prefix
                                .iter()
                                .filter(|w| parse_rel_token(w).is_none())
                                .cloned()
                                .collect();
                            if parse_rel_token(derived_word).is_none() {
                                ks.push(derived_word.clone());
                            }
                            Some(ks)
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| {
                        active_words
                            .iter()
                            .filter(|w| parse_rel_token(w).is_none())
                            .cloned()
                            .collect()
                    });

                let draft = h.realize_sentence(&RealizeRequest {
                    key_words: leaf_keys,
                    forbidden_words: vec![],
                    directed_hints: vec![],
                    frame_hint: None,
                });
                let read_back = h.read_sentence(&draft.sentence);
                let mut ver_score = self.verify_draft_tokens(&read_back.tokens).map(|(_, s)| s);
                let mut chosen_sentence = draft.sentence;

                // 跨句因果补救：若本轮推导出了完整后果子句（≥ 2 个新客观词，如 `["职级", "提高"]`）
                // 且整句混拼造句未过关系房验真，则让海马体专门为后果子句造句，再将「前提问句 + 后果草稿」整体送关系房验真！
                let derived_obj: Vec<String> = newly_derived
                    .iter()
                    .filter(|w| parse_rel_token(w).is_none())
                    .cloned()
                    .collect();
                if ver_score.map(|s| s < 0.35).unwrap_or(true) && derived_obj.len() >= 2 {
                    let cons_draft = h.realize_sentence(&RealizeRequest {
                        key_words: derived_obj,
                        forbidden_words: vec![],
                        directed_hints: vec![],
                        frame_hint: None,
                    });
                    let cons_read = h.read_sentence(&cons_draft.sentence);
                    let mut combined_toks = query_words.to_vec();
                    combined_toks.extend(cons_read.tokens.iter().cloned());
                    if let Some((_, cs)) = self.verify_draft_tokens(&combined_toks) {
                        if cs > ver_score.unwrap_or(f64::NEG_INFINITY) {
                            ver_score = Some(cs);
                            chosen_sentence = cons_draft.sentence;
                        }
                    }
                }

                verified_score = ver_score;
                drafted_sentence = Some(chosen_sentence);
            }
        }

        // 凝结本次下潜过程为可逐项检查的相对约束方程组 Φ_γ
        let room_chain: Vec<usize> = trace
            .iter()
            .filter_map(|st| match st {
                DescentStep::EnterRoom { room_id, .. } => Some(*room_id),
                _ => None,
            })
            .collect();
        let min_leaf_score = trace
            .iter()
            .filter_map(|st| match st {
                DescentStep::LeafDerived { score, .. } => Some(*score),
                _ => None,
            })
            .fold(f64::INFINITY, f64::min);
        let g1_margin = if newly_derived.is_empty() { -1.0 } else { 1.0 };
        let g2_margin = if min_leaf_score.is_finite() {
            min_leaf_score - 0.35
        } else {
            -1.0
        };
        let g3_margin = if drafted_sentence.is_some() {
            // 若已产出海马体草稿但关系房验真返回 None，严格 fail-closed 拒收！
            verified_score.map(|s| s - 0.35).unwrap_or(-1.0)
        } else {
            1.0
        };
        let g4_margin = (room_chain.len() as f64) - 1.0;

        let guards = vec![
            GuardTerm {
                name: "g1_rel_order",
                margin: g1_margin,
                passed: g1_margin >= 0.0,
            },
            GuardTerm {
                name: "g2_relu2_active",
                margin: g2_margin,
                passed: g2_margin >= 0.0,
            },
            GuardTerm {
                name: "g3_no_v_conflict",
                margin: g3_margin,
                passed: g3_margin >= 0.0,
            },
            GuardTerm {
                name: "g4_distinct_sources",
                margin: g4_margin,
                passed: g4_margin >= 0.0,
            },
        ];
        let violation_energy: f64 = guards
            .iter()
            .map(|g| {
                let v = (-g.margin).max(0.0);
                v * v
            })
            .sum();
        let equation_phi = RelativeEquationPhi {
            root_words: query_words.to_vec(),
            derived_targets: newly_derived.clone(),
            room_chain,
            guards,
            violation_energy,
        };

        RecursiveInferenceResult {
            query_words: query_words.to_vec(),
            outermost_relations: outermost,
            b1_retained_relations: retained,
            active_words_final: active_words,
            newly_derived_words: newly_derived,
            trace,
            equation_phi,
            drafted_sentence,
            verified_score,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn descend_room(
        &self,
        room_id: usize,
        depth: usize,
        max_depth: usize,
        active_words: &mut Vec<String>,
        newly_derived: &mut Vec<String>,
        trace: &mut Vec<DescentStep>,
        visited_rooms: &mut FxHashSet<usize>,
    ) {
        if depth > max_depth || !visited_rooms.insert(room_id) {
            return;
        }
        let kind = self.room_containment_kind(room_id);
        trace.push(DescentStep::EnterRoom { room_id, kind });

        match kind {
            ContainmentKind::ObjectiveOnly => {
                self.descend_leaf_room(room_id, depth, active_words, newly_derived, trace);
            }
            ContainmentKind::Mixed | ContainmentKind::PureRelation => {
                // 1. 找出当前房间里包含的、且与 active_words 有证据咬合的子关系词（双向确认！）
                let mut child_hits: Vec<(usize, usize)> = Vec::new();
                for tok in self.rooms[room_id].word_vecs.keys() {
                    if let Some(cid) = parse_rel_token(tok) {
                        let overlap = active_words
                            .iter()
                            .filter(|w| self.rooms[cid].contains_word(w))
                            .count();
                        if overlap > 0 {
                            child_hits.push((cid, overlap));
                        }
                    }
                }
                child_hits.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                // 2. 先下潜到被问句客观词咬合的首个子关系词（推导出中间客观词并立刻回锅！）
                let mut parent_prefix: Vec<String> = Vec::new();
                // 若混合房本身包含问句里出现的具体客观词（如 `刘邦`），按房内原句顺序纳入父房前缀
                for w in active_words.iter() {
                    if self.rooms[room_id].contains_word(w) && !parent_prefix.contains(w) {
                        parent_prefix.push(w.clone());
                    }
                }

                if let Some(&(first_child, _)) = child_hits.first() {
                    trace.push(DescentStep::DescendRelation {
                        from_room: room_id,
                        child_rel_id: first_child,
                    });
                    self.descend_room(
                        first_child,
                        depth + 1,
                        max_depth,
                        active_words,
                        newly_derived,
                        trace,
                        visited_rooms,
                    );
                    parent_prefix.push(rel_token(first_child));

                    // 3. 带着「刚回锅的新客观词」在当前上层房里用 Q/K 推下一个成员！
                    let ranked = self.rooms[room_id].query_target(&parent_prefix);
                    if let Some((next_tok, next_score)) = ranked.first() {
                        if *next_score > 0.35 {
                            if let Some(next_child_id) = parse_rel_token(next_tok) {
                                // 下一个成员仍是关系词 -> 带着回锅后的 active_words 继续实时递归下潜！
                                trace.push(DescentStep::DescendRelation {
                                    from_room: room_id,
                                    child_rel_id: next_child_id,
                                });
                                self.descend_room(
                                    next_child_id,
                                    depth + 1,
                                    max_depth,
                                    active_words,
                                    newly_derived,
                                    trace,
                                    visited_rooms,
                                );
                            } else if !active_words.contains(next_tok) {
                                // 下一个成员直接是客观词（例如汇聚混合房推出「接触水面」）-> 到底回锅！
                                active_words.push(next_tok.clone());
                                newly_derived.push(next_tok.clone());
                                trace.push(DescentStep::LeafDerived {
                                    room_id,
                                    prefix: parent_prefix,
                                    derived_word: next_tok.clone(),
                                    score: *next_score,
                                });
                            }
                        }
                    }
                } else if parent_prefix.len() >= 2 {
                    // 混合包含因果房（如 `[学徒, 改任, 掌柜, @R_up]`）：
                    // 双向确认：前提词序本身必须先通过本房 Q/K 有向自洽校验（防反序 `掌柜改任学徒` 误撞进正序房！），
                    // 校验通过后再定向推出目标后果关系词 `@R_next` 并立刻实时下潜到后果叶房！
                    let prefix_consistent = self.rooms[room_id]
                        .verify_sentence_score(&parent_prefix)
                        .map(|s| s > 0.70)
                        .unwrap_or(false);
                    if prefix_consistent {
                        let ranked = self.rooms[room_id].query_target(&parent_prefix);
                        if let Some((next_tok, next_score)) = ranked.first() {
                            if *next_score > 0.35 {
                                if let Some(next_child_id) = parse_rel_token(next_tok) {
                                    trace.push(DescentStep::DescendRelation {
                                        from_room: room_id,
                                        child_rel_id: next_child_id,
                                    });
                                    self.descend_room(
                                        next_child_id,
                                        depth + 1,
                                        max_depth,
                                        active_words,
                                        newly_derived,
                                        trace,
                                        visited_rooms,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn descend_leaf_room(
        &self,
        room_id: usize,
        depth: usize,
        active_words: &mut Vec<String>,
        newly_derived: &mut Vec<String>,
        trace: &mut Vec<DescentStep>,
    ) {
        let room = &self.rooms[room_id];
        // 在房内找与 active_words 匹配的有序前缀；若房内有共有动作词（如「统领」）且只匹配到首主语（如回锅的「梁王」），
        // 用房内 Q/K 逐步展开整条链（梁王 → 统领 → 中路军）！
        let mut prefix: Vec<String> = active_words
            .iter()
            .filter(|w| room.contains_word(w))
            .cloned()
            .collect();
        if prefix.is_empty() {
            // 若是由上层因果混合房经 `@R_consequence` 精准下潜进来的纯后果叶房（与前提问句零共词，如「职级提高了」），
            // 直接展开该后果房结晶出的规范事实序列回锅，供海马体造句与关系房闭环验真！
            if depth > 0 {
                if let Some(first_sent) = room.sentences.first() {
                    if first_sent.len() >= 2 {
                        let base_score = room.verify_sentence_score(first_sent).unwrap_or(0.0);
                        if base_score > 0.35 {
                            let cons_prefix = first_sent[..first_sent.len() - 1].to_vec();
                            let cons_tail = first_sent.last().unwrap().clone();
                            for w in first_sent {
                                if !active_words.contains(w) {
                                    active_words.push(w.clone());
                                    newly_derived.push(w.clone());
                                }
                            }
                            trace.push(DescentStep::LeafDerived {
                                room_id,
                                prefix: cons_prefix,
                                derived_word: cons_tail,
                                score: base_score,
                            });
                        }
                    }
                }
            }
            return;
        }

        // 若当前问句词序本身已完整命中本叶房某条已存句，则本叶房无新尾词可推，直接交由上层因果混合房继续下潜！
        if room.sentences.iter().any(|s| s == &prefix) {
            return;
        }
        // 双向确认：当叶房前缀 ≥ 2 词时，前缀自身必须先通过本房 Q/K 有向自洽校验（防反序前提误撞叶房！）
        if prefix.len() >= 2
            && !room
                .verify_sentence_score(&prefix)
                .map(|s| s > 0.70)
                .unwrap_or(false)
        {
            return;
        }

        // 最多连续展开 4 步（覆盖 2 步实体链 `梁王->统领->中军` 与 2~3 步跨句因果后果 `学徒改任掌柜->职级->没有->变`），
        // 每推出一个新客观词立刻回锅，达到房内完整句长或分值不足即停！
        let max_room_len = room
            .sentences
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0);
        for _ in 0..4 {
            if max_room_len > 0 && prefix.len() >= max_room_len {
                break;
            }
            let ranked = room.query_target(&prefix);
            let Some((best_w, best_s)) = ranked.first() else {
                break;
            };
            if *best_s < 0.35 || prefix.contains(best_w) {
                break;
            }
            let used_prefix = prefix.clone();
            let derived = best_w.clone();
            if !active_words.contains(&derived) {
                active_words.push(derived.clone());
                newly_derived.push(derived.clone());
            }
            trace.push(DescentStep::LeafDerived {
                room_id,
                prefix: used_prefix,
                derived_word: derived.clone(),
                score: *best_s,
            });
            prefix.push(derived);

            // 若当前已凑齐一条在房内成立的完整句长，则本叶房推导完毕
            if room.sentences.iter().any(|s| s.len() == prefix.len()) {
                break;
            }
        }
    }

    /// 主干第 ⑥ 步：闭环验真通过后的关系层局部反哺刷新（严守「只从验证闭环自训练、开环丢弃、无关旧房与海马体 0-bit 不动」）。
    pub fn refresh_verified_closure(
        &mut self,
        res: &RecursiveInferenceResult,
    ) -> ClosureRefreshReport {
        // 硬门槛：必须所有守卫通过（violation_energy == 0.0）且确实推出了新客观词；开环/失败直接拦截丢弃！
        let closed_ok = res.equation_phi.violation_energy == 0.0
            && res.equation_phi.guards.iter().all(|g| g.passed)
            && !res.newly_derived_words.is_empty();
        if !closed_ok {
            return ClosureRefreshReport {
                accepted: false,
                refreshed_rooms: Vec::new(),
                rolled_back_rooms: Vec::new(),
            };
        }

        let mut refreshed_rooms = Vec::new();
        let mut rolled_back_rooms = Vec::new();

        for step in &res.trace {
            if let DescentStep::LeafDerived {
                room_id,
                prefix,
                derived_word,
                ..
            } = step
            {
                let mut seq = prefix.clone();
                seq.push(derived_word.clone());
                if *room_id < self.rooms.len() {
                    let ok = self.rooms[*room_id].reinforce_verified_sequence(&seq, 12);
                    if ok {
                        self.sync_room_to_graph(*room_id);
                        if !refreshed_rooms.contains(room_id) {
                            refreshed_rooms.push(*room_id);
                        }
                    } else if !rolled_back_rooms.contains(room_id) {
                        rolled_back_rooms.push(*room_id);
                    }
                }
            }
        }

        // 同步刷新本次参与链上的上层关系词 3D 向量（不触碰任何链外无关旧房！）
        for &rid in &res.equation_phi.room_chain {
            if rid < self.rooms.len() && !refreshed_rooms.contains(&rid) {
                self.rooms[rid].refresh_relation_vec3();
                self.sync_room_to_graph(rid);
                refreshed_rooms.push(rid);
            }
        }

        ClosureRefreshReport {
            accepted: true,
            refreshed_rooms,
            rolled_back_rooms,
        }
    }
}

/// 精确 Rodrigues 公式：构造最小角度刚体旋转矩阵 `R ∈ SO(3)` 使 `R * a == b`（`a, b` 为单位向量）。
pub fn so3_align_unit_vectors(a: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 3] {
    let c = dot3(&a, &b).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if c < -1.0 + 1e-12 {
        // 180° 翻转：找任意与 a 正交的单位轴 u，R = 2 u u^T - I (det = +1)
        let ref_v = if a[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let mut u = cross3(&a, &ref_v);
        normalize3(&mut u);
        return [
            [2.0 * u[0] * u[0] - 1.0, 2.0 * u[0] * u[1], 2.0 * u[0] * u[2]],
            [2.0 * u[1] * u[0], 2.0 * u[1] * u[1] - 1.0, 2.0 * u[1] * u[2]],
            [2.0 * u[2] * u[0], 2.0 * u[2] * u[1], 2.0 * u[2] * u[2] - 1.0],
        ];
    }
    let v = cross3(&a, &b);
    let s2 = dot3(&v, &v);
    let k = (1.0 - c) / s2;
    let vx = [
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ];
    let vx2 = mat3x3_mul(&vx, &vx);
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let eye = if i == j { 1.0 } else { 0.0 };
            r[i][j] = eye + vx[i][j] + k * vx2[i][j];
        }
    }
    r
}

/// 绕单位轴 `axis` 旋转，将 `from` 在垂直平面上的投影对齐到 `to` 的投影（保持 `R * axis == axis` 且 `R ∈ SO(3)`）。
fn so3_roll_around_axis(axis: [f64; 3], from: [f64; 3], to: [f64; 3]) -> [[f64; 3]; 3] {
    let proj = |x: [f64; 3]| -> [f64; 3] {
        let d = dot3(&x, &axis);
        let mut p = [x[0] - d * axis[0], x[1] - d * axis[1], x[2] - d * axis[2]];
        normalize3(&mut p);
        p
    };
    let pf = proj(from);
    let pt = proj(to);
    if dot3(&pf, &pf) < 0.5 || dot3(&pt, &pt) < 0.5 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let cos_t = dot3(&pf, &pt).clamp(-1.0, 1.0);
    let cr = cross3(&pf, &pt);
    let sin_t = dot3(&cr, &axis);
    let k = [
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ];
    let k2 = mat3x3_mul(&k, &k);
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let eye = if i == j { 1.0 } else { 0.0 };
            r[i][j] = eye + sin_t * k[i][j] + (1.0 - cos_t) * k2[i][j];
        }
    }
    r
}

fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn mat3x3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn so3_metrics(r: &[[f64; 3]; 3]) -> (f64, f64) {
    let mut max_err = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot_ij = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot_ij - target).abs());
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    (max_err, det)
}
