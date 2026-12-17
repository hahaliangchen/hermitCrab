//! 客观词（动态 +3D）、恒定 3 维关系词（多父上指链表）与 B1 对齐排座动态大矩阵。
//!
//! 对齐 `docs/HERMITCRAB_MODEL_DESIGN.md` 第八节已定盘决议：
//! 1. **客观词**：每参与 1 间关系房动态长 +3 维，各房 3 维切片独立存放（绝不跨房硬加），并挂上指关系词链表；
//! 2. **关系词**：自身**始终保持 3 维**，绑定专属 3×6 / 3×12 Q/K 关系房；连着多个上层时仍恒定 3 维，仅挂多条上指链；
//! 3. **B1 动态大矩阵**：按本次唤醒的关系词去重排成临时列（宽 3×K），各客观词按词位占行、按列首尾拼接缺列补 0（跳过 0 计算），
//!    专属 3×3 交叉格跟随 `(rel_a, rel_b)` 持久化复用；两层无残差交织，算完立刻 `clear_session()` 减负退场。

use crate::hippocampus_v2::encoder::Rng;
use crate::relation_v2::cold_matrix::{dot3, mat3x3_vec, normalize3};
use crate::relation_v2::room::REL_DIM;
use rustc_hash::{FxHashMap, FxHashSet};

/// 客观词：动态维度（3 维的整数倍），每 3 维对应一个参与的适度复合关系房，上指链表连向上层关系词。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ObjectiveWord {
    pub text: String,
    /// `(rel_word_id, 本房内 3D 局部坐标)`，长度每 +1 代表动态增长 +3 维
    pub slices: Vec<(usize, [f64; REL_DIM])>,
    /// 指向自己上一层关系词的链表（无重复）
    pub parent_relations: Vec<usize>,
}

impl ObjectiveWord {
    pub fn new(text: String) -> Self {
        Self {
            text,
            slices: Vec::new(),
            parent_relations: Vec::new(),
        }
    }

    pub fn dim(&self) -> usize {
        self.slices.len() * REL_DIM
    }

    pub fn attach_relation(&mut self, rel_id: usize, coord3: [f64; REL_DIM]) {
        if let Some(slot) = self.slices.iter_mut().find(|(id, _)| *id == rel_id) {
            slot.1 = coord3;
        } else {
            self.slices.push((rel_id, coord3));
        }
        if !self.parent_relations.contains(&rel_id) {
            self.parent_relations.push(rel_id);
        }
    }

    pub fn coord_for_rel(&self, rel_id: usize) -> Option<[f64; REL_DIM]> {
        self.slices
            .iter()
            .find(|(id, _)| *id == rel_id)
            .map(|(_, c)| *c)
    }
}

/// 关系词：自身**始终保持 3 维**，绑定一间专属 Q/K 关系空间，并可同时通过链表指向多个更上层的关系词。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RelationWord {
    pub id: usize,
    pub room_id: usize,
    /// 恒定 3 维向量（不随下层客观词数量或上层父节点数量膨胀）
    pub vec3: [f64; REL_DIM],
    /// 上指链表：可同时指向多个不同上层关系词（例如「水果」同时指向「食物」和「植物」）
    pub parent_relations: Vec<usize>,
}

impl RelationWord {
    pub fn new(id: usize, room_id: usize, vec3: [f64; REL_DIM]) -> Self {
        Self {
            id,
            room_id,
            vec3,
            parent_relations: Vec::new(),
        }
    }

    pub fn add_parent(&mut self, parent_rel_id: usize) {
        if parent_rel_id != self.id && !self.parent_relations.contains(&parent_rel_id) {
            self.parent_relations.push(parent_rel_id);
        }
    }
}

/// B1 对齐排座的单个词位行：保留原始词位顺序，同关系词下的不同客观词（人物 a / 人物 b）各占独立行，绝不合并。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SeatedRow {
    pub token_pos: usize,
    pub word: String,
    /// 长度为 `active_cols.len()`；有对应关系列放 `Some([f64; 3])`，缺列为 `None`（物理补 0、计算直接跳过）
    pub col_blocks: Vec<Option<[f64; REL_DIM]>>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct B1InferenceResult {
    pub active_cols: Vec<usize>,
    pub matrix_width: usize,
    /// 两层无残差交织后，按激活强度排序的「保留关系词」`(rel_id, score)`
    pub retained_relations: Vec<(usize, f64)>,
    /// 本次实际执行的非零交叉块乘次数（用于验证跳过 0 列的稀疏计算省算）
    pub nonzero_block_ops: usize,
    pub total_possible_block_ops: usize,
}

/// B1 对齐排座动态大矩阵（只作临时「已知推未知」演算台，不存已知，算完即散）。
#[derive(Debug, Clone)]
pub struct B1DynamicMatrix {
    rng: Rng,
    /// 持久化专属 3×3 交叉格（跟着「关系词对 (rel_a, rel_b)」保存，临时排在任意列号都能直接贴进去复用）
    pair_blocks_l1: FxHashMap<(usize, usize), [[f64; REL_DIM]; REL_DIM]>,
    pair_blocks_l2: FxHashMap<(usize, usize), [[f64; REL_DIM]; REL_DIM]>,
    /// 当前临时演算台会话（算完即 `clear_session()`）
    active_cols: Vec<usize>,
    seated_rows: Vec<SeatedRow>,
}

impl B1DynamicMatrix {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            pair_blocks_l1: FxHashMap::default(),
            pair_blocks_l2: FxHashMap::default(),
            active_cols: Vec::new(),
            seated_rows: Vec::new(),
        }
    }

    pub fn active_width(&self) -> usize {
        self.active_cols.len() * REL_DIM
    }

    pub fn active_row_count(&self) -> usize {
        self.seated_rows.len()
    }

    /// 算完立刻清空临时排座（随时减负退场，持久化交叉格权重不受影响）。
    pub fn clear_session(&mut self) {
        self.active_cols.clear();
        self.seated_rows.clear();
    }

    fn ensure_pair_block(
        map: &mut FxHashMap<(usize, usize), [[f64; REL_DIM]; REL_DIM]>,
        rng: &mut Rng,
        rel_a: usize,
        rel_b: usize,
    ) -> [[f64; REL_DIM]; REL_DIM] {
        if let Some(&blk) = map.get(&(rel_a, rel_b)) {
            return blk;
        }
        // 确定性按 (rel_a, rel_b) 生成初始 3×3 交叉格，保证不论临时排在第几列结果严格一致！
        let mut local_rng = Rng::new(
            ((rel_a as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((rel_b as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ 0x243F_6A88_85A3_08D3,
        );
        let _ = rng; // 保留构造器种子字段供后续微调随机性扩展
        let mut m = [[0.0; REL_DIM]; REL_DIM];
        for r in 0..REL_DIM {
            for c in 0..REL_DIM {
                m[r][c] = if rel_a == rel_b && r == c {
                    0.85
                } else {
                    local_rng.uniform(-0.35, 0.35) + if r == c { 0.35 } else { 0.0 }
                };
            }
        }
        map.insert((rel_a, rel_b), m);
        m
    }

    /// 按 B1 规则临时对齐排座并跑两层无残差跨关系交织，随后自动清场（或可选择保留检查后清场）。
    ///
    /// - `ordered_cols`: 可显式指定本次唤醒的关系列顺序（用于验证：无论列顺序怎么重排，计算结果严格不变）；
    ///   传 `None` 时自动按本句客观词唤醒的关系词去重排成临时列。
    pub fn run_b1_cross_reasoning(
        &mut self,
        sentence_words: &[String],
        objective_words: &FxHashMap<String, ObjectiveWord>,
        rel_words: &[RelationWord],
        ordered_cols: Option<Vec<usize>>,
        auto_clear: bool,
    ) -> B1InferenceResult {
        self.clear_session();

        // 1. 去重列成本次唤醒的临时关系列（沿链表上探到指定关系层或直接取唤醒关系）
        let cols: Vec<usize> = if let Some(explicit) = ordered_cols {
            explicit
        } else {
            let mut list = Vec::new();
            let mut seen = FxHashSet::default();
            for w in sentence_words {
                if let Some(ow) = objective_words.get(w) {
                    for &rid in &ow.parent_relations {
                        if seen.insert(rid) {
                            list.push(rid);
                        }
                    }
                }
            }
            list
        };

        self.active_cols = cols.clone();
        let k_cols = cols.len();
        let matrix_width = k_cols * REL_DIM;

        // 2. 各客观词按词位占行，各自坐进对应列、没有的列补 None（逻辑补 0、计算跳过）
        for (pos, w) in sentence_words.iter().enumerate() {
            let mut row_blocks = vec![None; k_cols];
            if let Some(ow) = objective_words.get(w) {
                for (c_idx, &rid) in cols.iter().enumerate() {
                    if let Some(coord3) = ow.coord_for_rel(rid) {
                        row_blocks[c_idx] = Some(coord3);
                    } else if let Some(rw) = rel_words.get(rid) {
                        // 若该词通过多跳上指链表挂到了顶层关系 rid，则用该顶层关系的 3D 向量落座
                        if reaches_parent_relation(ow, rid, rel_words) {
                            row_blocks[c_idx] = Some(rw.vec3);
                        }
                    }
                }
            }
            self.seated_rows.push(SeatedRow {
                token_pos: pos,
                word: w.clone(),
                col_blocks: row_blocks,
            });
        }

        let n_rows = self.seated_rows.len();
        if k_cols == 0 || n_rows == 0 {
            if auto_clear {
                self.clear_session();
            }
            return B1InferenceResult {
                active_cols: cols,
                matrix_width,
                retained_relations: Vec::new(),
                nonzero_block_ops: 0,
                total_possible_block_ops: 0,
            };
        }

        // 3. 第一层（无残差）：两两不同词位、两两非零关系列经专属 3×3 交叉格直接交织（缺列补 0 直接跳过）
        let mut l1_col_vecs = vec![[0.0; REL_DIM]; k_cols];
        let mut l1_col_energy = vec![0.0; k_cols];
        let mut nonzero_ops = 0usize;
        let total_possible = n_rows * n_rows * k_cols * k_cols;

        for i in 0..n_rows {
            for ca in 0..k_cols {
                let Some(va) = self.seated_rows[i].col_blocks[ca] else {
                    continue; // 0 列直接跳过，零无效计算
                };
                let rel_a = cols[ca];
                for j in 0..n_rows {
                    if i == j && n_rows > 1 {
                        continue;
                    }
                    // 相对位置方向权重（记录谁在前、谁在后，绝不退回绝对词位）
                    let dir_w = if i < j { 1.0 } else { 0.65 };
                    for cb in 0..k_cols {
                        let Some(vb) = self.seated_rows[j].col_blocks[cb] else {
                            continue; // 0 列直接跳过
                        };
                        let rel_b = cols[cb];
                        let blk =
                            Self::ensure_pair_block(&mut self.pair_blocks_l1, &mut self.rng, rel_a, rel_b);
                        nonzero_ops += 1;
                        let mapped = mat3x3_vec(&blk, &va);
                        let z = dot3(&mapped, &vb) * dir_w;
                        if z > 0.0 {
                            let act = z * z; // 零 Softmax 稀疏 ReLU²，不做平均稀释
                            l1_col_energy[cb] += act;
                            for d in 0..REL_DIM {
                                l1_col_vecs[cb][d] += act * mapped[d];
                            }
                        }
                    }
                }
            }
        }

        // 4. 第二层（严格无残差）：仅把第一层亮起来的关系列组合再交织一次，织成高阶关系网
        let mut l2_scores = vec![0.0; k_cols];
        for ca in 0..k_cols {
            if l1_col_energy[ca] <= 0.0 {
                continue;
            }
            let mut va = l1_col_vecs[ca];
            normalize3(&mut va);
            let rel_a = cols[ca];
            for cb in 0..k_cols {
                if l1_col_energy[cb] <= 0.0 {
                    continue;
                }
                let mut vb = l1_col_vecs[cb];
                normalize3(&mut vb);
                let rel_b = cols[cb];
                let blk =
                    Self::ensure_pair_block(&mut self.pair_blocks_l2, &mut self.rng, rel_a, rel_b);
                nonzero_ops += 1;
                let mapped = mat3x3_vec(&blk, &va);
                let z = dot3(&mapped, &vb);
                if z > 0.0 {
                    l2_scores[cb] += z * z * (l1_col_energy[ca] * l1_col_energy[cb]).sqrt().min(10.0);
                }
            }
        }

        let mut retained: Vec<(usize, f64)> = cols
            .iter()
            .enumerate()
            .map(|(idx, &rid)| (rid, l1_col_energy[idx] + l2_scores[idx]))
            .filter(|(_, s)| *s > 0.0)
            .collect();
        retained.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        if auto_clear {
            self.clear_session();
        }

        B1InferenceResult {
            active_cols: cols,
            matrix_width,
            retained_relations: retained,
            nonzero_block_ops: nonzero_ops,
            total_possible_block_ops: total_possible,
        }
    }
}

/// 沿客观词的上指链表递归上探，判断是否连通到目标上层关系词 `target_rel`。
pub fn reaches_parent_relation(
    ow: &ObjectiveWord,
    target_rel: usize,
    rel_words: &[RelationWord],
) -> bool {
    let mut stack = ow.parent_relations.clone();
    let mut visited = FxHashSet::default();
    while let Some(rid) = stack.pop() {
        if rid == target_rel {
            return true;
        }
        if !visited.insert(rid) {
            continue;
        }
        if let Some(rw) = rel_words.get(rid) {
            for &p in &rw.parent_relations {
                stack.push(p);
            }
        }
    }
    false
}

/// 从一组起始关系词沿链表一路摸到所有顶层关系词（无父节点的终端关系词）。
pub fn climb_to_top_relations(start_rels: &[usize], rel_words: &[RelationWord]) -> Vec<usize> {
    let mut tops = Vec::new();
    let mut top_seen = FxHashSet::default();
    let mut stack = start_rels.to_vec();
    let mut visited = FxHashSet::default();
    while let Some(rid) = stack.pop() {
        if !visited.insert(rid) {
            continue;
        }
        if let Some(rw) = rel_words.get(rid) {
            if rw.parent_relations.is_empty() {
                if top_seen.insert(rid) {
                    tops.push(rid);
                }
            } else {
                for &p in &rw.parent_relations {
                    stack.push(p);
                }
            }
        }
    }
    tops.sort();
    tops
}
