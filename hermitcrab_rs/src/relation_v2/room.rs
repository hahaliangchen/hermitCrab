//! 动态 3×6（容量饱和时可横扩至 3×12）非对称 Q/K 关系房与 V 型冲突刹车机制。
//!
//! 架构对齐 `docs/HERMITCRAB_MODEL_DESIGN.md`：
//! 1. 每间关系房内部维护：
//!    - 局部词向量 `u_w ∈ R^{d_raw}`（起步 `d_raw = 6`，单位球约束，禁止单词靠大模长霸屏）；
//!    - 非对称长方形投影矩阵 `Q, K ∈ R^{3 × d_raw}`，将词映射到 3 维有向关系空间（分清谁作用于谁）；
//!    - 整句有向耦合：左向衰减合力 `L_t = sum_{i<t} gamma^{t-i} (Q u_i)` 与 `k_t = K u_t` 稀疏 `ReLU²` 共振。
//! 2. 两道纯几何 V 型冲突刹车阀门（+ 单锚点发散 V 叉快检）：
//!    - 阀门 0（单锚点发散 V 叉）：仅共享 1 个起始锚点且后继完全不相交（如 `苹果→甜水果` vs `苹果→发布手机`）直接劈房；
//!    - 阀门 1（梯度负夹角）：共享词与 `Q/K` 上的新旧梯度余弦 `< -tau_v`（如 `小雀在圆池` vs `小雀在方池` 反向撕扯）立刻刹车；
//!    - 阀门 2（快照试探 + 零损回滚）：试探合房后复验全部旧句误差与目标排序，一旦拉坏旧句或新句压不下去，
//!      若属纯容量饱和且梯度和谐则尝试 `3×6 -> 3×12` 横向扩容，否则立刻无损回滚旧房（0-bit 遗忘）并劈出新房。
//! 3. 稳定关系房结晶出一枚恒定 **3 维** 的关系词向量（`[f64; 3]`）绑定本房。

use crate::hippocampus_v2::encoder::Rng;
use crate::relation_v2::cold_matrix::{dot3, normalize3};
use rustc_hash::{FxHashMap, FxHashSet};

pub const REL_DIM: usize = 3;
pub const INITIAL_RAW_DIM: usize = 6;
pub const EXPANDED_RAW_DIM: usize = 12;
const ROOM_GAMMA: f64 = 0.72;

#[derive(Debug, Clone)]
pub struct RoomConfig {
    /// 正句尺度基准（维持正向共振 > 0，同时被 `R_0` Wave-1 复用为零新增超参阈值）
    pub pos_margin: f64,
    /// 统一相对排斥间隔 `ReLU(sep_margin - (z_pos - z_neg))^2`：
    /// 不设任何绝对负壁（不硬逼 `> 95°` 钝角，也不区分负例类型设不同距离），纯靠正负相对力自动平衡 3D 球面排布！
    pub sep_margin: f64,
    pub fit_steps: usize,
    pub lr: f64,
    /// 阀门 1：共享词与 Q/K 梯度负夹角阈值（低于此值判为 V 型反向撕扯）
    pub v_grad_cos_threshold: f64,
    /// 阀门 2：旧句拟合误差允许的最大微幅波动
    pub old_loss_tol: f64,
    /// 新句与旧句拟合收敛阈值
    pub max_accept_loss: f64,
    /// 触发纯容量扩容 `3×6 -> 3×12` 的最少词数门槛
    pub expand_min_words: usize,
    /// 可选房内广度加权 `+z` 抗偏置系数（默认 `0.0`：在 V-冲突已分房的纯单主题有向 Q/K 房内，
    /// 房内共享谓词/类目如「封/水果」的 `q_out/k_out` 正是真实主轴而非对立抵消后的 `+z` 拐杖，跨主题遍在虚词改由 `R_0` 收容房精确隔离）
    pub z_anti: f64,
}

impl Default for RoomConfig {
    fn default() -> Self {
        Self {
            pos_margin: 1.4,
            sep_margin: 1.0,
            fit_steps: 90,
            lr: 0.08,
            v_grad_cos_threshold: -0.15,
            old_loss_tol: 0.12,
            max_accept_loss: 0.18,
            expand_min_words: 8,
            z_anti: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VConflictReason {
    /// 仅共享单个起始锚点且后继完全不相交（典型跨界 V 型分叉，如 苹果→水果 vs 苹果→手机）
    SingleAnchorDivergingFork { anchor: String },
    /// 仅共享单个尾接头锚点（如 `封官` 尾词 `齐王` 接 `统军` 首词 `齐王`），属不同关系链，按点接不硬揉同房
    SingleAnchorChainHandoff { anchor: String },
    /// 阀门 1：共享词与 Q/K 上的新旧梯度呈钝角反向撕扯
    NegativeGradientConflict { cos_bits: i64 },
    /// 阀门 2：试探合房导致已有旧句受损或排序翻盘，已无损回滚
    OldMemoryDegraded,
    /// 阀门 2：新句无法在当前空间内无冲突拟合，已无损回滚
    NewSentenceUnfittable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// 无冲突，成功合并进当前关系房（适度复合）
    Merged { expanded_to_3x12: bool },
    /// 触发 V 型冲突刹车，旧房已 0-bit 回滚，应另开独立新房
    RejectedVConflict(VConflictReason),
}

#[derive(Debug, Clone)]
pub struct RelationRoom {
    pub id: usize,
    pub raw_dim: usize, // 6（默认 3×6）或 12（容量饱和横扩 3×12）
    pub cfg: RoomConfig,
    rng: Rng,
    /// 房内已落位句子的核心词序（保留词序与相对位置，已剥离未提拔的 R_0 收容词）
    pub sentences: Vec<Vec<String>>,
    /// 与 `sentences` 逐条对应的未剥离 R_0 前原始核心词序（供冲突按需提拔做对称差检查）
    pub raw_core_sentences: Vec<Vec<String>>,
    /// 仅针对本房按需提拔进来的 R_0 虚词/开关词（如「不/没」；未提拔的 R_0 词在本房物理缺席）
    pub promoted_r0_words: FxHashSet<String>,
    /// 每个词在当前房内的局部原生存储向量（长度 = raw_dim，单位球约束）
    pub word_vecs: FxHashMap<String, Vec<f64>>,
    /// 边/面空间拼装时从供体旧房继承并钉住的共享接口词集合（单锚点 Point 绝不钉住！）
    pub pinned_words: FxHashSet<String>,
    /// 当存在 ≥ 2 个钉住接口词时，锁定已对齐的 Q/K 投影基底以防跨房几何漂移
    pub lock_qk_for_interface: bool,
    /// 非对称 Q / K 矩阵：[3][raw_dim]
    pub wq: [Vec<f64>; REL_DIM],
    pub wk: [Vec<f64>; REL_DIM],
    /// 结晶后的恒定 3 维关系词向量
    pub relation_vec3: [f64; REL_DIM],
}

impl RelationRoom {
    pub fn new(id: usize, first_sentence: Vec<String>, seed: u64, cfg: RoomConfig) -> Self {
        Self::new_with_context(id, first_sentence.clone(), first_sentence, FxHashSet::default(), seed, cfg, None)
    }

    pub fn new_with_context(
        id: usize,
        first_sentence: Vec<String>,
        first_raw_core: Vec<String>,
        promoted_r0_words: FxHashSet<String>,
        seed: u64,
        cfg: RoomConfig,
        word_base_b: Option<&FxHashMap<String, f64>>,
    ) -> Self {
        let mut rng = Rng::new(seed.wrapping_add((id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let raw_dim = INITIAL_RAW_DIM;
        let mut wq = [vec![0.0; raw_dim], vec![0.0; raw_dim], vec![0.0; raw_dim]];
        let mut wk = [vec![0.0; raw_dim], vec![0.0; raw_dim], vec![0.0; raw_dim]];
        for r in 0..REL_DIM {
            for c in 0..raw_dim {
                wq[r][c] = rng.uniform(-0.55, 0.55);
                wk[r][c] = rng.uniform(-0.55, 0.55);
            }
        }
        let mut room = Self {
            id,
            raw_dim,
            cfg,
            rng,
            sentences: Vec::new(),
            raw_core_sentences: Vec::new(),
            promoted_r0_words,
            word_vecs: FxHashMap::default(),
            pinned_words: FxHashSet::default(),
            lock_qk_for_interface: false,
            wq,
            wk,
            relation_vec3: [1.0, 0.0, 0.0],
        };
        for tok in &first_sentence {
            room.ensure_word(tok);
        }
        room.sentences.push(first_sentence);
        room.raw_core_sentences.push(first_raw_core);
        let steps = room.cfg.fit_steps;
        room.fit_internal_with_bias(steps, word_base_b);
        room.refresh_relation_vec3();
        room
    }

    /// 边/面空间拼装专用建房：从供体旧房继承并钉住完整非共线共享接口 `interface_words`（`>= 2` 词），
    /// 可施加任意刚体旋转 `secret_rot ∈ SO(3)`（验证参考系等变性，旧房 0-bit 不动，单点 `Point` 绝不调用）。
    pub fn new_with_pinned_interface(
        id: usize,
        first_sentence: Vec<String>,
        donor: &RelationRoom,
        interface_words: &[String],
        secret_rot: [[f64; 3]; 3],
        seed: u64,
        cfg: RoomConfig,
    ) -> Self {
        Self::new_with_pinned_interface_and_context(
            id,
            first_sentence.clone(),
            first_sentence,
            FxHashSet::default(),
            donor,
            interface_words,
            secret_rot,
            seed,
            cfg,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_pinned_interface_and_context(
        id: usize,
        first_sentence: Vec<String>,
        first_raw_core: Vec<String>,
        promoted_r0_words: FxHashSet<String>,
        donor: &RelationRoom,
        interface_words: &[String],
        secret_rot: [[f64; 3]; 3],
        seed: u64,
        cfg: RoomConfig,
        word_base_b: Option<&FxHashMap<String, f64>>,
    ) -> Self {
        let rng = Rng::new(seed.wrapping_add((id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let raw_dim = donor.raw_dim;
        // 旋转供体房的 Q/K 基底：R * Wq, R * Wk（保持接口词在 3D 中的全部相对夹角与模长零失真！）
        let mut wq = [vec![0.0; raw_dim], vec![0.0; raw_dim], vec![0.0; raw_dim]];
        let mut wk = [vec![0.0; raw_dim], vec![0.0; raw_dim], vec![0.0; raw_dim]];
        for r in 0..REL_DIM {
            for c in 0..raw_dim {
                let mut sq = 0.0;
                let mut sk = 0.0;
                for k in 0..REL_DIM {
                    sq += secret_rot[r][k] * donor.wq[k][c];
                    sk += secret_rot[r][k] * donor.wk[k][c];
                }
                wq[r][c] = sq;
                wk[r][c] = sk;
            }
        }
        let mut word_vecs = FxHashMap::default();
        let mut pinned_words = FxHashSet::default();
        for w in interface_words {
            if let Some(u) = donor.word_vecs.get(w) {
                word_vecs.insert(w.clone(), u.clone());
                pinned_words.insert(w.clone());
            }
        }
        let lock_qk = pinned_words.len() >= 2;
        let mut room = Self {
            id,
            raw_dim,
            cfg,
            rng,
            sentences: Vec::new(),
            raw_core_sentences: Vec::new(),
            promoted_r0_words,
            word_vecs,
            pinned_words,
            lock_qk_for_interface: lock_qk,
            wq,
            wk,
            relation_vec3: [1.0, 0.0, 0.0],
        };
        for tok in &first_sentence {
            room.ensure_word(tok);
        }
        room.sentences.push(first_sentence);
        room.raw_core_sentences.push(first_raw_core);
        let steps = room.cfg.fit_steps;
        room.fit_internal_with_bias(steps, word_base_b);
        room.refresh_relation_vec3();
        room
    }

    pub fn contains_word(&self, w: &str) -> bool {
        self.word_vecs.contains_key(w)
    }

    pub fn shared_words(&self, tokens: &[String]) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        for t in tokens {
            if self.word_vecs.contains_key(t) && seen.insert(t.as_str()) {
                out.push(t.clone());
            }
        }
        out
    }

    /// 计算房间全部权重与词向量的确定性二进制指纹，用于严格校验「V 型冲突回滚后旧房 0-bit 变化」。
    pub fn exact_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |b: u64| {
            h ^= b;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(self.raw_dim as u64);
        mix(self.sentences.len() as u64);
        for r in 0..REL_DIM {
            for &v in &self.wq[r] {
                mix(v.to_bits());
            }
            for &v in &self.wk[r] {
                mix(v.to_bits());
            }
        }
        let mut keys: Vec<&String> = self.word_vecs.keys().collect();
        keys.sort();
        for k in keys {
            for &b in k.as_bytes() {
                mix(b as u64);
            }
            for &v in &self.word_vecs[k] {
                mix(v.to_bits());
            }
        }
        h
    }

    fn ensure_word(&mut self, w: &str) {
        if self.word_vecs.contains_key(w) {
            return;
        }
        let mut v = vec![0.0; self.raw_dim];
        for k in 0..self.raw_dim {
            v[k] = self.rng.uniform(-1.0, 1.0);
        }
        normalize_vec(&mut v);
        self.word_vecs.insert(w.to_string(), v);
    }

    /// 某客观词在本房内的 3 维投影坐标（供客观词动态累加 `+3D` 时读取，永不直接跨房相加）。
    pub fn word_3d_coord(&self, w: &str) -> Option<[f64; REL_DIM]> {
        let u = self.word_vecs.get(w)?;
        let q = self.proj_q(u);
        let k = self.proj_k(u);
        // 合并本房内该词的 Q/K 均值方向并归一化到本房单位球（仅表示该词在本房内的 3D 锚点坐标）
        let mut v = [0.5 * (q[0] + k[0]), 0.5 * (q[1] + k[1]), 0.5 * (q[2] + k[2])];
        normalize3(&mut v);
        Some(v)
    }

    /// 读取某词在本房 Q 侧（发力端）的单位 3D 方向向量（供 SO(3) 跨房旋转桥使用）。
    pub fn q_unit_3d(&self, w: &str) -> Option<[f64; REL_DIM]> {
        let u = self.word_vecs.get(w)?;
        let mut q = self.proj_q(u);
        normalize3(&mut q);
        Some(q)
    }

    /// 读取某词在本房 Q 侧原始 3D 投影。
    pub fn q_vec_3d(&self, w: &str) -> Option<[f64; REL_DIM]> {
        let u = self.word_vecs.get(w)?;
        Some(self.proj_q(u))
    }

    /// 读取某词在本房 K 侧（受力/目标端）的 3D 投影（供 SO(3) 跨房桥接目标匹配使用）。
    pub fn k_vec_3d(&self, w: &str) -> Option<[f64; REL_DIM]> {
        let u = self.word_vecs.get(w)?;
        Some(self.proj_k(u))
    }

    #[inline]
    fn proj_q(&self, u: &[f64]) -> [f64; REL_DIM] {
        proj_mat(&self.wq, u)
    }

    #[inline]
    fn proj_k(&self, u: &[f64]) -> [f64; REL_DIM] {
        proj_mat(&self.wk, u)
    }

    /// 对整句算 Q/K 有向拟合损失（不做步数平均稀释，每一步都要求过正向阈值）。
    pub fn sentence_pos_loss(&self, tokens: &[String]) -> f64 {
        let m = tokens.len();
        if m < 2 {
            return 0.0;
        }
        let mut left = [0.0; REL_DIM];
        let mut loss = 0.0;
        for t in 0..m {
            let Some(u) = self.word_vecs.get(&tokens[t]) else {
                return 10.0;
            };
            let q = self.proj_q(u);
            let k = self.proj_k(u);
            if t > 0 {
                let z = dot3(&left, &k);
                if z < self.cfg.pos_margin {
                    let d = self.cfg.pos_margin - z;
                    loss += d * d;
                }
            }
            for d in 0..REL_DIM {
                left[d] = ROOM_GAMMA * left[d] + q[d];
            }
        }
        loss
    }

    /// 给定前缀词序列（如 `["刘邦", "封", "韩信"]`），用本房的 Q/K 投影对所有候选目标词打分排序。
    /// 允许在房内确实担任过尾词角色的词（如句内重复词「每位...座位」中的「位」）突破前缀去重，
    /// 同时继续屏蔽纯前缀词（不占用 3D 容量去反推非尾词），仅排除紧邻前词重复。
    pub fn query_target(&self, prefix: &[String]) -> Vec<(String, f64)> {
        let mut left = [0.0; REL_DIM];
        let mut seen_prefix = FxHashSet::default();
        for tok in prefix {
            seen_prefix.insert(tok.as_str());
            if let Some(u) = self.word_vecs.get(tok) {
                let q = self.proj_q(u);
                for d in 0..REL_DIM {
                    left[d] = ROOM_GAMMA * left[d] + q[d];
                }
            } else {
                for d in 0..REL_DIM {
                    left[d] *= ROOM_GAMMA;
                }
            }
        }
        let tail_vocab: FxHashSet<&str> = self
            .sentences
            .iter()
            .filter_map(|s| s.last().map(|w| w.as_str()))
            .collect();
        let last_tok = prefix.last().map(|s| s.as_str());
        let mut scored: Vec<(String, f64)> = self
            .word_vecs
            .iter()
            .filter(|(w, _)| {
                let ws = w.as_str();
                Some(ws) != last_tok && (!seen_prefix.contains(ws) || tail_vocab.contains(ws))
            })
            .map(|(w, u)| {
                let k = self.proj_k(u);
                (w.clone(), dot3(&left, &k))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    /// 检查一个完整句子在本房内的有向自洽度（越高越匹配本房学到的关系，用于核验海马体蒙出的词！）。
    pub fn verify_sentence_score(&self, tokens: &[String]) -> Option<f64> {
        if tokens.len() < 2 || !tokens.iter().all(|t| self.word_vecs.contains_key(t)) {
            return None;
        }
        let mut left = [0.0; REL_DIM];
        let mut min_z = f64::INFINITY;
        for (t, tok) in tokens.iter().enumerate() {
            let u = &self.word_vecs[tok];
            let q = self.proj_q(u);
            let k = self.proj_k(u);
            if t > 0 {
                let z = dot3(&left, &k);
                if z < min_z {
                    min_z = z;
                }
            }
            for d in 0..REL_DIM {
                left[d] = ROOM_GAMMA * left[d] + q[d];
            }
        }
        Some(min_z)
    }

    /// 计算句子最后一步 `t = m - 1` 的 Q/K 点积分数（供统一相对排斥力使用）。
    fn sentence_tail_score(&self, tokens: &[String]) -> Option<f64> {
        let m = tokens.len();
        if m < 2 || !tokens.iter().all(|t| self.word_vecs.contains_key(t)) {
            return None;
        }
        let mut left = [0.0; REL_DIM];
        for tok in &tokens[..m - 1] {
            let q = self.proj_q(&self.word_vecs[tok]);
            for d in 0..REL_DIM {
                left[d] = ROOM_GAMMA * left[d] + q[d];
            }
        }
        let k_last = self.proj_k(&self.word_vecs[&tokens[m - 1]]);
        Some(dot3(&left, &k_last))
    }

    /// 构造本房内自动对比负例（零作弊，纯由房内已有句子生成）：
    /// 返回 `(tokens, tail_only)`：
    /// 1. 逆序负例 (`tail_only = false`)：整条逆序的每一步都压低（保护 Q/K 方向性）；
    /// 2. 房内错配尾词负例 (`tail_only = true`)：前段前缀本身合法，将房内任意其他词拼到末尾（如 `刘邦封韩信→赵王`/`彭越`），仅压低最后一步 `t = m - 1`！
    fn build_room_negatives(sents: &[Vec<String>]) -> Vec<(Vec<String>, bool)> {
        let mut pos_set: FxHashSet<Vec<String>> = FxHashSet::default();
        let mut all_words: Vec<String> = Vec::new();
        let mut word_seen: FxHashSet<String> = FxHashSet::default();
        for s in sents {
            pos_set.insert(s.clone());
            for w in s {
                if word_seen.insert(w.clone()) {
                    all_words.push(w.clone());
                }
            }
        }
        let mut negs: Vec<(Vec<String>, bool)> = Vec::new();
        let mut neg_seen: FxHashSet<(Vec<String>, bool)> = FxHashSet::default();

        for s in sents {
            if s.len() >= 2 {
                let mut rev = s.clone();
                rev.reverse();
                if !pos_set.contains(&rev) && neg_seen.insert((rev.clone(), false)) {
                    negs.push((rev, false));
                }
            }
        }

        // 房内错配尾词：对每条正句的合法前缀，把房内任意其他非前缀词（或担任过尾词的词）作错配尾词 -> 仅压低最后一步 t = m - 1！
        let tail_vocab: FxHashSet<&String> = sents.iter().filter_map(|s| s.last()).collect();
        for si in sents {
            if si.len() < 2 {
                continue;
            }
            let prefix = &si[..si.len() - 1];
            let last_prefix = prefix.last();
            let true_tail = si.last().unwrap();
            for cand_tail in &all_words {
                if cand_tail == true_tail || Some(cand_tail) == last_prefix {
                    continue;
                }
                if prefix.contains(cand_tail) && !tail_vocab.contains(cand_tail) {
                    continue;
                }
                let mut mix = si.clone();
                *mix.last_mut().unwrap() = cand_tail.clone();
                if !pos_set.contains(&mix) && neg_seen.insert((mix.clone(), true)) {
                    negs.push((mix, true));
                }
            }
        }
        negs
    }

    /// 检查单锚点分房边界（严格对齐「点接只唤醒、不硬揉同房」）：
    /// 1. 单锚点发散 V 叉：仅共享 1 个句首主语锚点（如 `苹果 甜 水果` vs `苹果 发布 手机`）；
    /// 2. 单锚点尾接头切换：仅共享 1 个词且角色从旧房末尾切到新句开头（或反之，如 `刘邦 封 韩信 齐王` vs `齐王 统领 东路军`），
    ///    无任何共享谓词，属两类不同关系房，拆房后由上层包含关系串联！
    /// 反例（不误拆，保持同房适度复合）：
    /// - `刘邦 封 韩信 齐王` vs `刘邦 封 张耳 赵王` -> 共享 2 词（`刘邦`+`封`）；
    /// - `苹果 甜 水果` vs `橘子 酸 水果` -> 共享 `水果` 同在末尾收敛 K 端；
    /// - `小雀 在 圆池` vs `小燕 在 方池` -> 共享 `在` 同在句中谓词位。
    fn check_single_anchor_boundary(&self, cand: &[String]) -> Option<VConflictReason> {
        let shared = self.shared_words(cand);
        if shared.len() != 1 || cand.len() < 2 {
            return None;
        }
        let anchor = &shared[0];
        let cand_is_head = cand[0] == *anchor;
        let cand_is_tail = cand.last() == Some(anchor);

        let old_has_head = self
            .sentences
            .iter()
            .any(|s| s.len() >= 2 && s[0] == *anchor);
        let old_has_tail = self
            .sentences
            .iter()
            .any(|s| s.len() >= 2 && s.last() == Some(anchor));

        if cand_is_head && old_has_head {
            return Some(VConflictReason::SingleAnchorDivergingFork {
                anchor: anchor.clone(),
            });
        }
        if (cand_is_head && old_has_tail) || (cand_is_tail && old_has_head) {
            return Some(VConflictReason::SingleAnchorChainHandoff {
                anchor: anchor.clone(),
            });
        }
        None
    }

    /// 冻结旧房权重与旧词向量，仅把新句里尚未见过的新词对齐到当前房间的 Q/K 坐标系中（0-bit 保护旧房）。
    fn warm_align_new_words(&mut self, cand: &[String], old_words: &FxHashSet<String>, steps: usize) {
        let mut all_sents = self.sentences.clone();
        all_sents.push(cand.to_vec());
        let all_negs = Self::build_room_negatives(&all_sents);
        let lr = self.cfg.lr * 1.2;
        for _ in 0..steps {
            let (_, _, du) = self.compute_batch_gradients(&[cand.to_vec()], &all_negs);
            let mut moved = false;
            for (tok, g) in &du {
                if old_words.contains(tok) {
                    continue;
                }
                if let Some(u) = self.word_vecs.get_mut(tok) {
                    for c in 0..self.raw_dim {
                        u[c] -= lr * g[c].clamp(-2.0, 2.0);
                    }
                    normalize_vec(u);
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }

    /// 计算联合微调收敛后，旧句与新句在共享参数上是否仍存在“永久拔河式”的负梯度冲突。
    fn residual_gradient_cosine(&self, old_cnt: usize, shared_words: &[String]) -> Option<f64> {
        let old_sents = &self.sentences[..old_cnt];
        let cand_sents = &self.sentences[old_cnt..];
        let all_negs = Self::build_room_negatives(&self.sentences);
        let old_negs = Self::build_room_negatives(old_sents);
        let new_only_negs: Vec<(Vec<String>, bool)> = all_negs
            .into_iter()
            .filter(|n| !old_negs.contains(n))
            .collect();

        let (old_dq, old_dk, old_du) = self.compute_batch_gradients(old_sents, &old_negs);
        let (new_dq, new_dk, new_du) = self.compute_batch_gradients(cand_sents, &new_only_negs);

        let mut dot = 0.0;
        let mut n1 = 0.0;
        let mut n2 = 0.0;
        for r in 0..REL_DIM {
            for c in 0..self.raw_dim {
                dot += old_dq[r][c] * new_dq[r][c] + old_dk[r][c] * new_dk[r][c];
                n1 += old_dq[r][c].powi(2) + old_dk[r][c].powi(2);
                n2 += new_dq[r][c].powi(2) + new_dk[r][c].powi(2);
            }
        }
        for w in shared_words {
            if let (Some(g1), Some(g2)) = (old_du.get(w), new_du.get(w)) {
                for c in 0..self.raw_dim {
                    dot += g1[c] * g2[c];
                    n1 += g1[c].powi(2);
                    n2 += g2[c].powi(2);
                }
            }
        }
        if n1.sqrt() < 0.15 || n2.sqrt() < 0.15 {
            return None;
        }
        Some(dot / (n1.sqrt() * n2.sqrt()))
    }

    /// 尝试将一条新句纳入本房（完整走完 阀门 0 → 同前缀互斥检查 → 阀门 2 快照试探、拔河梯度与零损回滚）。
    pub fn try_admit(&mut self, cand: Vec<String>) -> AdmitOutcome {
        self.try_admit_with_context(cand.clone(), cand, None)
    }

    pub fn try_admit_with_context(
        &mut self,
        cand: Vec<String>,
        cand_raw_core: Vec<String>,
        word_base_b: Option<&FxHashMap<String, f64>>,
    ) -> AdmitOutcome {
        if self.sentences.iter().any(|s| s == &cand) {
            return AdmitOutcome::Merged {
                expanded_to_3x12: false,
            };
        }

        // 阀门 0：单锚点边界（发散 V 叉或尾接头不同关系链，按点接不硬揉同房）
        if let Some(reason) = self.check_single_anchor_boundary(&cand) {
            return AdmitOutcome::RejectedVConflict(reason);
        }

        // 阀门 1a：同主语单槽互斥 V 型冲突（统一覆盖「同前缀异尾词」如 `小雀 在 圆池` vs `小雀 在 方池`
        // 与「同首尾单中槽互斥」如 `职级 提高 了` vs `职级 降低 了`；不同主语收敛如 `苹果甜水果` vs `香蕉甜水果` 放行同房！）
        let same_subject_single_slot_conflict = self.sentences.iter().any(|s| {
            if s.len() != cand.len() || s.len() < 2 || s[0] != cand[0] {
                return false;
            }
            let diff_cnt = (1..s.len()).filter(|&i| s[i] != cand[i]).count();
            diff_cnt == 1
        });
        if same_subject_single_slot_conflict {
            return AdmitOutcome::RejectedVConflict(VConflictReason::NegativeGradientConflict {
                cos_bits: -1000,
            });
        }

        // 阀门 2：拍完整快照 → 先冻结旧房对齐新词 → 联合微调 → 复验旧句零损、新句收敛与永久负梯度拔河
        let snapshot = self.clone();
        let old_words: FxHashSet<String> = self.word_vecs.keys().cloned().collect();
        let shared = self.shared_words(&cand);
        let old_cnt = self.sentences.len();
        let old_losses: Vec<f64> = self
            .sentences
            .iter()
            .map(|s| self.sentence_pos_loss(s))
            .collect();

        for tok in &cand {
            self.ensure_word(tok);
        }
        self.warm_align_new_words(&cand, &old_words, 30);
        self.sentences.push(cand.clone());
        self.raw_core_sentences.push(cand_raw_core.clone());
        let steps = self.cfg.fit_steps;
        self.fit_internal_with_bias(steps, word_base_b);

        let tug_cos = self.residual_gradient_cosine(old_cnt, &shared);
        let verify_ok = self.verify_admit_health(&old_losses, tug_cos);
        if verify_ok.is_ok() {
            self.refresh_relation_vec3();
            return AdmitOutcome::Merged {
                expanded_to_3x12: false,
            };
        }

        // 若未出现永久负梯度冲突且房间词数较多、尚处于 3×6，则尝试横向扩容至 3×12（保留原 3×6 子空间）重验一次
        let harmonious_grad = tug_cos.map(|c| c >= self.cfg.v_grad_cos_threshold).unwrap_or(true);
        if harmonious_grad
            && self.raw_dim == INITIAL_RAW_DIM
            && self.word_vecs.len() >= self.cfg.expand_min_words
        {
            *self = snapshot.clone();
            self.expand_to_3x12();
            for tok in &cand {
                self.ensure_word(tok);
            }
            self.warm_align_new_words(&cand, &old_words, 30);
            self.sentences.push(cand);
            self.raw_core_sentences.push(cand_raw_core);
            self.fit_internal_with_bias(steps + 30, word_base_b);
            let tug_cos2 = self.residual_gradient_cosine(old_cnt, &shared);
            if self.verify_admit_health(&old_losses, tug_cos2).is_ok() {
                self.refresh_relation_vec3();
                return AdmitOutcome::Merged {
                    expanded_to_3x12: true,
                };
            }
        }

        // 无损回滚到快照（旧房 0-bit 变化！）
        let reason = verify_ok.unwrap_err();
        *self = snapshot;
        AdmitOutcome::RejectedVConflict(reason)
    }

    /// 冲突按需提拔试探：将 `newly_promoted`（如对称差极性词「不/没」）仅提拔进本房，
    /// 按 `r0_vocab` 重建本房已有句与新句的词序后重拟合；任一旧句退化或新句不收敛则 0-bit 回滚。
    pub fn try_admit_with_promoted_r0(
        &mut self,
        cand_raw_core: &[String],
        newly_promoted: &[String],
        r0_vocab: &FxHashSet<String>,
        word_base_b: &FxHashMap<String, f64>,
    ) -> AdmitOutcome {
        if newly_promoted.is_empty() {
            return AdmitOutcome::RejectedVConflict(VConflictReason::NewSentenceUnfittable);
        }
        let snapshot = self.clone();
        for w in newly_promoted {
            self.promoted_r0_words.insert(w.clone());
        }
        let filter_one = |raw: &[String], promoted: &FxHashSet<String>| -> Vec<String> {
            let mut kept: Vec<String> = raw
                .iter()
                .filter(|t| !r0_vocab.contains(*t) || promoted.contains(*t))
                .cloned()
                .collect();
            if kept.len() < 2 {
                kept = raw.to_vec();
            }
            kept
        };

        let mut rebuilt_old = Vec::with_capacity(self.raw_core_sentences.len());
        for raw in &self.raw_core_sentences {
            rebuilt_old.push(filter_one(raw, &self.promoted_r0_words));
        }
        let rebuilt_cand = filter_one(cand_raw_core, &self.promoted_r0_words);

        // 若提拔后仍存在同前缀互斥后果，直接回滚
        let still_same_prefix_conflict = rebuilt_old.iter().any(|s| {
            s.len() == rebuilt_cand.len()
                && s.len() >= 2
                && s[..s.len() - 1] == rebuilt_cand[..rebuilt_cand.len() - 1]
                && s.last() != rebuilt_cand.last()
        });
        if still_same_prefix_conflict {
            *self = snapshot;
            return AdmitOutcome::RejectedVConflict(VConflictReason::NegativeGradientConflict {
                cos_bits: -1000,
            });
        }

        self.sentences = rebuilt_old;
        self.sentences.push(rebuilt_cand);
        self.raw_core_sentences.push(cand_raw_core.to_vec());
        let all_tokens: Vec<String> = self
            .sentences
            .iter()
            .flat_map(|s| s.iter().cloned())
            .collect();
        for tok in all_tokens {
            self.ensure_word(&tok);
        }
        let steps = self.cfg.fit_steps + 30;
        self.fit_internal_with_bias(steps, Some(word_base_b));

        // 复验全部句（含原有旧句与新句）：误差收敛且每一句都能准确排序其尾词
        let mut all_ok = true;
        for s in &self.sentences {
            if self.sentence_pos_loss(s) > self.cfg.max_accept_loss
                || !self.check_sentence_tail_rank(s)
            {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            self.refresh_relation_vec3();
            AdmitOutcome::Merged {
                expanded_to_3x12: false,
            }
        } else {
            *self = snapshot;
            AdmitOutcome::RejectedVConflict(VConflictReason::NewSentenceUnfittable)
        }
    }

    fn verify_admit_health(
        &self,
        old_losses: &[f64],
        tug_cos: Option<f64>,
    ) -> Result<(), VConflictReason> {
        if let Some(cos) = tug_cos {
            if cos < self.cfg.v_grad_cos_threshold {
                return Err(VConflictReason::NegativeGradientConflict {
                    cos_bits: (cos * 1000.0).round() as i64,
                });
            }
        }
        let old_cnt = old_losses.len();
        // 1. 复验全部旧句：误差不得反弹超阈，且旧句必须依然能把自己的正确尾词排在房内所有其他词之上
        for i in 0..old_cnt {
            let new_l = self.sentence_pos_loss(&self.sentences[i]);
            if new_l > old_losses[i] + self.cfg.old_loss_tol || new_l > self.cfg.max_accept_loss {
                return Err(VConflictReason::OldMemoryDegraded);
            }
            if !self.check_sentence_tail_rank(&self.sentences[i]) {
                return Err(VConflictReason::OldMemoryDegraded);
            }
        }
        // 2. 复验新句自身：拟合误差收敛且目标排序正确
        let cand = self.sentences.last().unwrap();
        let cand_loss = self.sentence_pos_loss(cand);
        if cand_loss > self.cfg.max_accept_loss || !self.check_sentence_tail_rank(cand) {
            return Err(VConflictReason::NewSentenceUnfittable);
        }
        Ok(())
    }

    fn check_sentence_tail_rank(&self, sent: &[String]) -> bool {
        if sent.len() < 2 {
            return true;
        }
        let prefix = &sent[..sent.len() - 1];
        let true_tail = sent.last().unwrap();
        let ranked = self.query_target(prefix);
        match ranked.first() {
            Some((top_w, _)) => top_w == true_tail,
            None => false,
        }
    }

    /// 容量饱和时横向扩容：`3×6 -> 3×12`（前 6 维严格保留旧参数，新增 6 维微幅正交初始化）。
    fn expand_to_3x12(&mut self) {
        if self.raw_dim >= EXPANDED_RAW_DIM {
            return;
        }
        let add = EXPANDED_RAW_DIM - self.raw_dim;
        for r in 0..REL_DIM {
            for _ in 0..add {
                self.wq[r].push(self.rng.uniform(-0.25, 0.25));
                self.wk[r].push(self.rng.uniform(-0.25, 0.25));
            }
        }
        for v in self.word_vecs.values_mut() {
            for _ in 0..add {
                v.push(self.rng.uniform(-0.08, 0.08));
            }
            normalize_vec(v);
        }
        self.raw_dim = EXPANDED_RAW_DIM;
    }

    fn compute_batch_gradients(
        &self,
        pos_sents: &[Vec<String>],
        neg_sents: &[(Vec<String>, bool)],
    ) -> ([Vec<f64>; REL_DIM], [Vec<f64>; REL_DIM], FxHashMap<String, Vec<f64>>) {
        self.compute_batch_gradients_with_bias(pos_sents, neg_sents, None)
    }

    fn compute_batch_gradients_with_bias(
        &self,
        pos_sents: &[Vec<String>],
        neg_sents: &[(Vec<String>, bool)],
        word_base_b: Option<&FxHashMap<String, f64>>,
    ) -> ([Vec<f64>; REL_DIM], [Vec<f64>; REL_DIM], FxHashMap<String, Vec<f64>>) {
        let mut dq = [
            vec![0.0; self.raw_dim],
            vec![0.0; self.raw_dim],
            vec![0.0; self.raw_dim],
        ];
        let mut dk = [
            vec![0.0; self.raw_dim],
            vec![0.0; self.raw_dim],
            vec![0.0; self.raw_dim],
        ];
        let mut du: FxHashMap<String, Vec<f64>> = FxHashMap::default();

        // 1. 正句引力 + 缓存每条正句前缀的当前尾步正分 z_pos_tail（供统一相对排斥力使用）
        let mut prefix_pos_tail: FxHashMap<Vec<String>, (String, f64)> = FxHashMap::default();
        let mut pos_ref_min = f64::INFINITY;
        for s in pos_sents {
            self.accum_sentence_grad(
                s,
                self.cfg.pos_margin,
                true,
                false,
                1.0,
                &mut dq,
                &mut dk,
                &mut du,
            );
            if let Some(sc) = self.verify_sentence_score(s) {
                if sc < pos_ref_min {
                    pos_ref_min = sc;
                }
            }
            if s.len() >= 2 {
                if let Some(zt) = self.sentence_tail_score(s) {
                    prefix_pos_tail
                        .insert(s[..s.len() - 1].to_vec(), (s.last().unwrap().clone(), zt));
                }
            }
        }
        let seq_z_ref = if pos_ref_min.is_finite() {
            pos_ref_min.max(self.cfg.pos_margin)
        } else {
            self.cfg.pos_margin
        };

        // 2. 统一相对排斥力 `ReLU(sep_margin - (z_pos - z_neg))^2`（不设绝对负壁、不区分负例类型！）：
        //    只要 z_neg 已经离 z_pos 足够远（差值 >= sep_margin），排斥力立刻自然归零，绝不硬逼 >95° 钝角！
        for (s, tail_only) in neg_sents {
            if *tail_only && s.len() >= 2 {
                let pref = &s[..s.len() - 1];
                if let Some((true_tail, z_pos_tail)) = prefix_pos_tail.get(pref) {
                    let target_neg = *z_pos_tail - self.cfg.sep_margin;
                    if let Some(z_neg_tail) = self.sentence_tail_score(s) {
                        if z_neg_tail > target_neg {
                            // 同一个前缀的相对力：同时把负尾推低、把真尾拉高（双向弹簧排斥）
                            self.accum_sentence_grad(
                                s,
                                target_neg,
                                false,
                                true,
                                0.85,
                                &mut dq,
                                &mut dk,
                                &mut du,
                            );
                            let mut pos_s = pref.to_vec();
                            pos_s.push(true_tail.clone());
                            let pos_pull_target = z_neg_tail + self.cfg.sep_margin;
                            self.accum_sentence_grad(
                                &pos_s,
                                pos_pull_target,
                                true,
                                true,
                                0.55,
                                &mut dq,
                                &mut dk,
                                &mut du,
                            );
                        }
                    }
                    continue;
                }
            }
            // 整句逆序 / 对家冤家负例：复用完全相同的相对间隔 `seq_z_ref - sep_margin`
            let target_neg = seq_z_ref - self.cfg.sep_margin;
            self.accum_sentence_grad(
                s,
                target_neg,
                false,
                *tail_only,
                0.85,
                &mut dq,
                &mut dk,
                &mut du,
            );
        }

        // Round 19 广度加权房内 +z 抗偏置（零平均、零 Softmax、只更新 w 且不扰动 r\S 稀词）：
        // 房内其他对立词在直接叠加 Q_out / K_out 中彼此抵消，唯一暴露的就是偷懒的公共 +z 轴；
        // 仅对 b_w > 0 的遍在词施加 0.5 * z_anti * b_w * (ReLU(q_w·K_out)^2 + ReLU(k_w·Q_out)^2)。
        if self.cfg.z_anti > 0.0 {
            if let Some(base_b) = word_base_b {
                if self.word_vecs.len() >= 3 {
                    let mut all_q = [0.0; REL_DIM];
                    let mut all_k = [0.0; REL_DIM];
                    let mut proj_cache: FxHashMap<&str, ([f64; REL_DIM], [f64; REL_DIM])> =
                        FxHashMap::default();
                    for (w, u) in &self.word_vecs {
                        let q = self.proj_q(u);
                        let k = self.proj_k(u);
                        for d in 0..REL_DIM {
                            all_q[d] += q[d];
                            all_k[d] += k[d];
                        }
                        proj_cache.insert(w.as_str(), (q, k));
                    }
                    for s in pos_sents {
                        let in_s: FxHashSet<&str> = s.iter().map(|t| t.as_str()).collect();
                        if in_s.len() >= self.word_vecs.len() {
                            continue;
                        }
                        let mut q_out = all_q;
                        let mut k_out = all_k;
                        for &w in &in_s {
                            if let Some(&(qw, kw)) = proj_cache.get(w) {
                                for d in 0..REL_DIM {
                                    q_out[d] -= qw[d];
                                    k_out[d] -= kw[d];
                                }
                            }
                        }
                        for &w in &in_s {
                            let bw = base_b.get(w).copied().unwrap_or(0.0);
                            if bw <= 0.0 {
                                continue;
                            }
                            let Some(&(qw, kw)) = proj_cache.get(w) else {
                                continue;
                            };
                            let z_w = self.cfg.z_anti * bw;
                            let dq_s = dot3(&qw, &k_out);
                            let dk_s = dot3(&kw, &q_out);
                            if dq_s > 0.0 || dk_s > 0.0 {
                                let entry = du
                                    .entry(w.to_string())
                                    .or_insert_with(|| vec![0.0; self.raw_dim]);
                                if dq_s > 0.0 {
                                    let c = z_w * dq_s;
                                    for r in 0..REL_DIM {
                                        let gq_r = c * k_out[r];
                                        for col in 0..self.raw_dim {
                                            entry[col] += self.wq[r][col] * gq_r;
                                        }
                                    }
                                }
                                if dk_s > 0.0 {
                                    let c = z_w * dk_s;
                                    for r in 0..REL_DIM {
                                        let gk_r = c * q_out[r];
                                        for col in 0..self.raw_dim {
                                            entry[col] += self.wk[r][col] * gk_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (dq, dk, du)
    }

    #[allow(clippy::too_many_arguments)]
    fn accum_sentence_grad(
        &self,
        tokens: &[String],
        target: f64,
        is_pos: bool,
        tail_only: bool,
        weight: f64,
        dq: &mut [Vec<f64>; REL_DIM],
        dk: &mut [Vec<f64>; REL_DIM],
        du: &mut FxHashMap<String, Vec<f64>>,
    ) {
        let m = tokens.len();
        if m < 2 {
            return;
        }
        let mut us: Vec<&[f64]> = Vec::with_capacity(m);
        for tok in tokens {
            let Some(u) = self.word_vecs.get(tok) else {
                return;
            };
            us.push(u.as_slice());
        }
        let qs: Vec<[f64; REL_DIM]> = us.iter().map(|u| self.proj_q(u)).collect();
        let ks: Vec<[f64; REL_DIM]> = us.iter().map(|u| self.proj_k(u)).collect();

        let mut lefts = vec![[0.0; REL_DIM]; m];
        for t in 1..m {
            for d in 0..REL_DIM {
                lefts[t][d] = ROOM_GAMMA * lefts[t - 1][d] + qs[t - 1][d];
            }
        }

        let mut d_qs = vec![[0.0; REL_DIM]; m];
        let mut d_us = vec![vec![0.0; self.raw_dim]; m];

        let t_start = if tail_only { m - 1 } else { 1 };
        for t in t_start..m {
            let z = dot3(&lefts[t], &ks[t]);
            let dz = if is_pos {
                if z < target {
                    -2.0 * (target - z) * weight
                } else {
                    0.0
                }
            } else if z > target {
                2.0 * (z - target) * weight
            } else {
                0.0
            };
            if dz == 0.0 {
                continue;
            }
            let mut dk_t = [0.0; REL_DIM];
            let mut dl_t = [0.0; REL_DIM];
            for d in 0..REL_DIM {
                dk_t[d] = dz * lefts[t][d];
                dl_t[d] = dz * ks[t][d];
            }
            for r in 0..REL_DIM {
                for c in 0..self.raw_dim {
                    dk[r][c] += dk_t[r] * us[t][c];
                    d_us[t][c] += self.wk[r][c] * dk_t[r];
                }
            }
            let mut g_pow = 1.0;
            for i in (0..t).rev() {
                for d in 0..REL_DIM {
                    d_qs[i][d] += dl_t[d] * g_pow;
                }
                g_pow *= ROOM_GAMMA;
            }
        }

        for i in 0..m {
            for r in 0..REL_DIM {
                let gq = d_qs[i][r];
                if gq == 0.0 {
                    continue;
                }
                for c in 0..self.raw_dim {
                    dq[r][c] += gq * us[i][c];
                    d_us[i][c] += self.wq[r][c] * gq;
                }
            }
        }

        for (i, tok) in tokens.iter().enumerate() {
            let entry = du.entry(tok.clone()).or_insert_with(|| vec![0.0; self.raw_dim]);
            for c in 0..self.raw_dim {
                entry[c] += d_us[i][c];
            }
        }
    }

    fn fit_internal_with_bias(&mut self, steps: usize, word_base_b: Option<&FxHashMap<String, f64>>) {
        let negs = Self::build_room_negatives(&self.sentences);
        let lr = self.cfg.lr;
        let mat_lr = lr * 0.35;

        for _ in 0..steps {
            let (dq, dk, du) =
                self.compute_batch_gradients_with_bias(&self.sentences, &negs, word_base_b);
            let mut total_sq = 0.0;
            for r in 0..REL_DIM {
                for c in 0..self.raw_dim {
                    total_sq += dq[r][c] * dq[r][c] + dk[r][c] * dk[r][c];
                }
            }
            for g in du.values() {
                for &x in g {
                    total_sq += x * x;
                }
            }
            if total_sq < 1e-10 {
                break;
            }
            let scale = if total_sq.sqrt() > 4.0 {
                4.0 / total_sq.sqrt()
            } else {
                1.0
            };

            for (tok, g) in &du {
                if self.pinned_words.contains(tok) {
                    continue;
                }
                if let Some(u) = self.word_vecs.get_mut(tok) {
                    for c in 0..self.raw_dim {
                        u[c] -= lr * g[c] * scale;
                    }
                    normalize_vec(u);
                }
            }
            if !self.lock_qk_for_interface {
                for r in 0..REL_DIM {
                    for c in 0..self.raw_dim {
                        self.wq[r][c] = (self.wq[r][c] - mat_lr * dq[r][c] * scale).clamp(-2.5, 2.5);
                        self.wk[r][c] = (self.wk[r][c] - mat_lr * dk[r][c] * scale).clamp(-2.5, 2.5);
                    }
                }
            }
        }
    }

    /// 闭环验真通过后的局部反哺刷新（只微调当前命中的受影响关系房，绝不破坏任何已答对旧句）：
    /// 拍完整快照 → 用较小学习率联合加固已验路径与房内旧句 → 复验全部旧句零损且排序不退化；
    /// 一旦出现旧句退化立刻 0-bit 回滚并返回 `false`。
    pub fn reinforce_verified_sequence(&mut self, seq: &[String], steps: usize) -> bool {
        if seq.len() < 2 || !seq.iter().all(|t| self.word_vecs.contains_key(t)) {
            return false;
        }
        let snapshot = self.clone();
        let old_losses: Vec<f64> = self
            .sentences
            .iter()
            .map(|s| self.sentence_pos_loss(s))
            .collect();

        let mut pos_sents = self.sentences.clone();
        if !pos_sents.iter().any(|s| s == seq) {
            pos_sents.push(seq.to_vec());
        }
        let negs = Self::build_room_negatives(&pos_sents);
        let lr = self.cfg.lr * 0.35;
        let mat_lr = lr * 0.35;

        for _ in 0..steps {
            let (dq, dk, du) = self.compute_batch_gradients(&pos_sents, &negs);
            let mut total_sq = 0.0;
            for r in 0..REL_DIM {
                for c in 0..self.raw_dim {
                    total_sq += dq[r][c] * dq[r][c] + dk[r][c] * dk[r][c];
                }
            }
            for g in du.values() {
                for &x in g {
                    total_sq += x * x;
                }
            }
            if total_sq < 1e-10 {
                break;
            }
            let scale = if total_sq.sqrt() > 3.0 {
                3.0 / total_sq.sqrt()
            } else {
                1.0
            };

            for (tok, g) in &du {
                if self.pinned_words.contains(tok) {
                    continue;
                }
                if let Some(u) = self.word_vecs.get_mut(tok) {
                    for c in 0..self.raw_dim {
                        u[c] -= lr * g[c] * scale;
                    }
                    normalize_vec(u);
                }
            }
            if !self.lock_qk_for_interface {
                for r in 0..REL_DIM {
                    for c in 0..self.raw_dim {
                        self.wq[r][c] = (self.wq[r][c] - mat_lr * dq[r][c] * scale).clamp(-2.5, 2.5);
                        self.wk[r][c] = (self.wk[r][c] - mat_lr * dk[r][c] * scale).clamp(-2.5, 2.5);
                    }
                }
            }
        }

        // 严格旧句保护复验：任何一条旧句受损或排序翻盘 -> 立即 0-bit 回滚！
        for (i, s) in self.sentences.iter().enumerate() {
            let new_l = self.sentence_pos_loss(s);
            if new_l > old_losses[i] + 0.05 || !self.check_sentence_tail_rank(s) {
                *self = snapshot;
                return false;
            }
        }
        self.refresh_relation_vec3();
        true
    }

    /// 局部高重叠冤家房（出路 B）静默边界加固：
    /// 用完全相同的统一相对排斥力，把对家冤家房的冲突句序在本房内自然推远，使本房面对对家句式保持静默不抢答；
    /// 拍完整快照，任一旧句退化或尾词排序翻盘立刻 0-bit 无损回滚！
    pub fn reinforce_against_rival_sentences(
        &mut self,
        rival_sents: &[Vec<String>],
        steps: usize,
    ) -> bool {
        // 将对家句序按相对词序投影到本房已收录词表上（例如主动句「周宁封林青为队长」投影到被动房即得「周宁封林青为」），
        // 若投影后 ≥ 2 词且不是本房任何正句或正句前缀，则作为对家边界负例用统一相对排斥力推远！
        let mut valid_rivals: Vec<(Vec<String>, bool)> = Vec::new();
        let mut seen_rivals: FxHashSet<Vec<String>> = FxHashSet::default();
        for rs in rival_sents {
            let proj: Vec<String> = rs
                .iter()
                .filter(|t| self.word_vecs.contains_key(*t))
                .cloned()
                .collect();
            if proj.len() < 2 {
                continue;
            }
            let is_own_prefix = self
                .sentences
                .iter()
                .any(|s| s.len() >= proj.len() && s[..proj.len()] == proj[..]);
            if !is_own_prefix && seen_rivals.insert(proj.clone()) {
                valid_rivals.push((proj, false));
            }
        }
        if valid_rivals.is_empty() {
            return false;
        }

        let snapshot = self.clone();
        let old_losses: Vec<f64> = self
            .sentences
            .iter()
            .map(|s| self.sentence_pos_loss(s))
            .collect();
        let mut negs = Self::build_room_negatives(&self.sentences);
        negs.extend(valid_rivals);

        let lr = self.cfg.lr * 0.55;
        let mat_lr = lr * 0.35;
        for _ in 0..steps {
            let (dq, dk, du) = self.compute_batch_gradients(&self.sentences, &negs);
            let mut total_sq = 0.0;
            for r in 0..REL_DIM {
                for c in 0..self.raw_dim {
                    total_sq += dq[r][c] * dq[r][c] + dk[r][c] * dk[r][c];
                }
            }
            for g in du.values() {
                for &x in g {
                    total_sq += x * x;
                }
            }
            if total_sq < 1e-10 {
                break;
            }
            let scale = if total_sq.sqrt() > 3.5 {
                3.5 / total_sq.sqrt()
            } else {
                1.0
            };
            for (tok, g) in &du {
                if self.pinned_words.contains(tok) {
                    continue;
                }
                if let Some(u) = self.word_vecs.get_mut(tok) {
                    for c in 0..self.raw_dim {
                        u[c] -= lr * g[c] * scale;
                    }
                    normalize_vec(u);
                }
            }
            if !self.lock_qk_for_interface {
                for r in 0..REL_DIM {
                    for c in 0..self.raw_dim {
                        self.wq[r][c] = (self.wq[r][c] - mat_lr * dq[r][c] * scale).clamp(-2.5, 2.5);
                        self.wk[r][c] = (self.wk[r][c] - mat_lr * dk[r][c] * scale).clamp(-2.5, 2.5);
                    }
                }
            }
        }

        for (i, s) in self.sentences.iter().enumerate() {
            let new_l = self.sentence_pos_loss(s);
            if new_l > old_losses[i] + 0.08 || !self.check_sentence_tail_rank(s) {
                *self = snapshot;
                return false;
            }
        }
        self.refresh_relation_vec3();
        true
    }

    /// 结晶本房的恒定 3 维关系词向量（由本房所有正句的 3D Q/K 耦合主方向确定）。
    pub fn refresh_relation_vec3(&mut self) {
        let mut acc = [0.0; REL_DIM];
        for s in &self.sentences {
            let mut left = [0.0; REL_DIM];
            for (t, tok) in s.iter().enumerate() {
                let Some(u) = self.word_vecs.get(tok) else {
                    continue;
                };
                let q = self.proj_q(u);
                let k = self.proj_k(u);
                if t > 0 {
                    let z = dot3(&left, &k);
                    if z > 0.0 {
                        let w = z * z;
                        for d in 0..REL_DIM {
                            acc[d] += w * (left[d] + k[d]);
                        }
                    }
                }
                for d in 0..REL_DIM {
                    left[d] = ROOM_GAMMA * left[d] + q[d];
                }
            }
        }
        let n = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
        if n > 1e-10 {
            self.relation_vec3 = [acc[0] / n, acc[1] / n, acc[2] / n];
        } else {
            self.relation_vec3 = [1.0, 0.0, 0.0];
        }
    }
}

#[inline]
fn proj_mat(m: &[Vec<f64>; REL_DIM], x: &[f64]) -> [f64; REL_DIM] {
    let mut out = [0.0; REL_DIM];
    for r in 0..REL_DIM {
        let mut s = 0.0;
        for c in 0..x.len() {
            s += m[r][c] * x[c];
        }
        out[r] = s;
    }
    out
}

#[inline]
fn normalize_vec(v: &mut [f64]) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}
