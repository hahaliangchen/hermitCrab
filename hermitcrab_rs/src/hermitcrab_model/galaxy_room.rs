//! 局部 3D 星座关系房（`GalaxyRoom3D`）与枢纽极轴零样本泛型模板（`GenericTemplate3D`）。
//!
//! 核心物理特征（对齐 `docs/HERMITCRAB_MODEL_DESIGN.md` 第八节第 5 条定盘决议）：
//! 1. 每词在房内占 1 个自由 3D 体积坐标点 `p_w ∈ R^3` 与 1 条局部偶极流向 `v_w ∈ R^3`（严格 `SE(3)` 平移+旋转不变，无永久全局原点）；
//! 2. 顺序与相对间距由 `O(n)` 整句相对滞后连线表达（绝不剁成 `O(n²)` 词对）；
//! 3. 匹配采用短程局部作用半径 `r`（`ReLU(r - d)²`，圈外严格 `0.0` 断路，零 Softmax、零平均稀释、根治跨题材串台）；
//! 4. 非对称有向边施加 1D 星盘偶极流向力，自然把上游/下游角色拉成两层平行星盘；
//! 5. 支持 0-bit 冻结校验、V 型冲突回滚、闭环定向微调反哺，以及自动区分「多对一汇聚泛型规律」与「一对一具体事实」。

use crate::hippocampus_v2::encoder::Rng;
use rustc_hash::{FxHashMap, FxHashSet};

/// 关系房包含类型（不硬划死楼层，仅按包含成员区分：纯客观词 / 混合包含 / 纯关系词抽象）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RoomKind {
    ObjectiveOnly,
    Mixed,
    Abstract,
}

#[derive(Debug, Clone)]
pub struct GalaxyRoomConfig {
    /// 局部作用半径 r：圈外严格 0.0 断路
    pub action_radius: f64,
    /// 同句相邻词最小安全距离（防塌缩）
    pub min_word_sep: f64,
    /// 房内非共现词之间的短程星系隔离半径
    pub galaxy_sep_radius: f64,
    /// 单间局部 3D 星座房容量上限（防止单房拥挤退化）
    pub max_room_stars: usize,
    /// 单房力学演化步数
    pub fit_steps: usize,
    /// 初始学习率
    pub lr: f64,
    /// 非对称星盘偶极流向强度
    pub dipole_weight: f64,
}

impl Default for GalaxyRoomConfig {
    fn default() -> Self {
        Self {
            action_radius: 1.25,
            min_word_sep: 0.70,
            galaxy_sep_radius: 4.50,
            max_room_stars: 36,
            fit_steps: 360,
            lr: 0.045,
            dipole_weight: 0.40,
        }
    }
}

#[inline]
pub fn dist_sq3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
pub fn dist3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    dist_sq3(a, b).sqrt()
}

#[inline]
pub fn norm3(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn sub3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn clip3(v: [f64; 3], max_n: f64) -> [f64; 3] {
    let n = norm3(&v);
    if n > max_n && n > 1e-12 {
        let s = max_n / n;
        [v[0] * s, v[1] * s, v[2] * s]
    } else {
        v
    }
}

#[inline]
pub fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(&v);
    if n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// 关系词 token 命名约定（与 `relation_v2` 一致：`@R_<room_id>`）。
pub fn rel_token(room_id: usize) -> String {
    format!("@R_{}", room_id)
}

pub fn parse_rel_token(tok: &str) -> Option<usize> {
    tok.strip_prefix("@R_").and_then(|s| s.parse::<usize>().ok())
}

/// 局部 3D 星座关系房：存放一组无冲突的局部星点 `(p_w, v_w)` 与相对连线轨迹。
#[derive(Debug, Clone)]
pub struct GalaxyRoom3D {
    pub id: usize,
    pub kind: RoomKind,
    pub cfg: GalaxyRoomConfig,
    pub seed: u64,
    rng: Rng,
    pub names: Vec<String>,
    pub id_of: FxHashMap<String, usize>,
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    /// 接口双侧钉住标记（与供体房共享 >= 2 颗锚点星时锁定局部 3D 坐标，防 SE(3) 拼装漂移）
    pub pinned: Vec<bool>,
    pub pinned_anchors: FxHashMap<String, [f64; 3]>,
    pub frozen: bool,
    /// 剥离 `R_0` 前的原始切词序列（用于 `R_0` 冲突对称差按需提拔与精确复核）
    pub raw_sents: Vec<Vec<String>>,
    /// 实际参与本房 3D 星座建模的有效词序
    pub sents: Vec<Vec<String>>,
    /// 本房按需提拔的 `R_0` 开关词（如「不/没/被/掌柜」，放过遍在「了」）
    pub promoted_r0: FxHashSet<String>,
    /// 本房直接包含的下层关系房 ID（无环 DAG 包含链）
    pub child_rooms: Vec<usize>,
    /// 闭环验证反哺次数统计
    pub feedback_updates: usize,
}

impl GalaxyRoom3D {
    pub fn new(id: usize, kind: RoomKind, cfg: GalaxyRoomConfig, seed: u64) -> Self {
        Self {
            id,
            kind,
            cfg,
            seed,
            rng: Rng::new(seed),
            names: Vec::new(),
            id_of: FxHashMap::default(),
            pos: Vec::new(),
            vel: Vec::new(),
            pinned: Vec::new(),
            pinned_anchors: FxHashMap::default(),
            frozen: false,
            raw_sents: Vec::new(),
            sents: Vec::new(),
            promoted_r0: FxHashSet::default(),
            child_rooms: Vec::new(),
            feedback_updates: 0,
        }
    }

    pub fn star_count(&self) -> usize {
        self.names.len()
    }

    pub fn contains_word(&self, w: &str) -> bool {
        self.id_of.contains_key(w)
    }

    pub fn coord_of(&self, w: &str) -> Option<[f64; 3]> {
        self.id_of.get(w).map(|&i| self.pos[i])
    }

    pub fn vel_of(&self, w: &str) -> Option<[f64; 3]> {
        self.id_of.get(w).map(|&i| self.vel[i])
    }

    /// 精确逐比特校验和（用于严格证明 0-bit 遗忘与开环零写入）。
    pub fn exact_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.names.len() as u64);
        mix(&mut h, self.sents.len() as u64);
        for i in 0..self.pos.len() {
            for d in 0..3 {
                mix(&mut h, self.pos[i][d].to_bits());
                mix(&mut h, self.vel[i][d].to_bits());
            }
        }
        h
    }

    /// 为新房继承并钉住来自供体旧房的共享接口星坐标（支持 SE(3) 零误差边/面拼装）。
    pub fn set_pinned_anchors(&mut self, anchors: &[(String, [f64; 3])]) {
        self.pinned_anchors.clear();
        for (w, p) in anchors {
            self.pinned_anchors.insert(w.clone(), *p);
        }
    }

    /// 清空接口钉住（若几何冲突导致无法满召回，可退回自由演化）。
    pub fn clear_pinned_anchors(&mut self) {
        self.pinned_anchors.clear();
        for p in &mut self.pinned {
            *p = false;
        }
    }

    /// 双侧钉住：对尚未冻结的供体房，把已分享出去的接口星当前 3D 坐标钉住，防止后续合入新句时把接口拉漂。
    pub fn pin_existing_stars(&mut self, words: &[String]) {
        for w in words {
            if let Some(&id) = self.id_of.get(w) {
                self.pinned[id] = true;
                self.pinned_anchors.insert(w.clone(), self.pos[id]);
            }
        }
    }

    fn ensure_star(&mut self, w: &str) -> usize {
        if let Some(&id) = self.id_of.get(w) {
            return id;
        }
        let id = self.names.len();
        self.names.push(w.to_string());
        self.id_of.insert(w.to_string(), id);
        if let Some(&p) = self.pinned_anchors.get(w) {
            self.pos.push(p);
            self.pinned.push(true);
        } else {
            self.pos.push([
                self.rng.uniform(-2.0, 2.0),
                self.rng.uniform(-2.0, 2.0),
                self.rng.uniform(-2.0, 2.0),
            ]);
            self.pinned.push(false);
        }
        self.vel.push([
            self.rng.uniform(-0.35, 0.35),
            self.rng.uniform(-0.35, 0.35),
            self.rng.uniform(-0.35, 0.35),
        ]);
        id
    }

    /// 计算前缀轨迹的下一步 3D 预测落点 `P_t ∈ R^3`（严格 `SE(3)` 平移+旋转等变，不依赖永久全局原点）。
    #[inline]
    pub fn predict_landing_ids(&self, pref: &[usize]) -> [f64; 3] {
        let len = pref.len();
        let last = pref[len - 1];
        let p_last = self.pos[last];
        let v_last = self.vel[last];
        let mut land = [
            p_last[0] + v_last[0],
            p_last[1] + v_last[1],
            p_last[2] + v_last[2],
        ];
        let mut decay = 0.45f64;
        let max_k = (len - 1).min(3);
        for k in 1..=max_k {
            let p_prev = self.pos[pref[len - 1 - k]];
            land[0] += decay * (p_last[0] - p_prev[0]);
            land[1] += decay * (p_last[1] - p_prev[1]);
            land[2] += decay * (p_last[2] - p_prev[2]);
            decay *= 0.5;
        }
        land
    }

    /// 局部作用半径探针：仅返回落入 `P_t` 局部作用圈 `r` 内的星点 `(star_id, score, dist)`，圈外严格 `0.0` 断路！
    pub fn query_local_ids(&self, pref: &[usize]) -> Vec<(usize, f64, f64)> {
        if pref.is_empty() {
            return Vec::new();
        }
        let land = self.predict_landing_ids(pref);
        let last = *pref.last().unwrap();
        let r = self.cfg.action_radius;
        let r2 = r * r;
        let mut hits = Vec::new();
        for u in 0..self.pos.len() {
            if u == last {
                continue;
            }
            let d2 = dist_sq3(&land, &self.pos[u]);
            if d2 < r2 {
                let d = d2.sqrt();
                hits.push((u, (r - d) * (r - d), d));
            }
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hits
    }

    /// 校验一条词序列在房内是否每一步都在局部作用圈内连贯成立（任一步掉入虚空返回 `0.0`）。
    pub fn trajectory_min_act_ids(&self, seq: &[usize]) -> f64 {
        if seq.len() < 2 {
            return 0.0;
        }
        let r = self.cfg.action_radius;
        let mut min_s = f64::INFINITY;
        for t in 1..seq.len() {
            let land = self.predict_landing_ids(&seq[..t]);
            let d = dist3(&land, &self.pos[seq[t]]);
            let s = if d < r { (r - d) * (r - d) } else { 0.0 };
            if s < min_s {
                min_s = s;
            }
        }
        min_s
    }

    pub fn query_words(&self, pref: &[String]) -> (f64, Vec<(String, f64, f64)>) {
        if pref.is_empty() {
            return (0.0, Vec::new());
        }
        let mut ids = Vec::with_capacity(pref.len());
        for w in pref {
            let Some(&id) = self.id_of.get(w) else {
                return (0.0, Vec::new());
            };
            ids.push(id);
        }
        let act = if ids.len() == 1 {
            1.0
        } else {
            self.trajectory_min_act_ids(&ids)
        };
        if act <= 0.0 {
            return (0.0, Vec::new());
        }
        let hits = self
            .query_local_ids(&ids)
            .into_iter()
            .map(|(u, sc, d)| (self.names[u].clone(), sc, d))
            .collect();
        (act, hits)
    }

    /// 检查给定词序是否为本房某条已存句子的严格有序前缀（用于跨房多候选取优，彻底消解 `S1` 多房同前缀竞争）。
    pub fn matches_exact_prefix(&self, pref: &[String]) -> Option<usize> {
        if pref.is_empty() {
            return None;
        }
        for (i, s) in self.sents.iter().enumerate() {
            if s.len() > pref.len() && s[..pref.len()] == pref[..] {
                return Some(i);
            }
        }
        None
    }

    /// 检查给定词序是否已完整命中本房某条已存句子（用于叶房到上层因果混合房的无缝交棒）。
    pub fn matches_exact_full(&self, seq: &[String]) -> bool {
        self.sents.iter().any(|s| s.as_slice() == seq)
    }

    /// 重新从当前 `sents` 构建并演化本房 3D 星座坐标（确定性种子，确保 V 冲突试合与回滚严格可复现）。
    pub fn rebuild_and_fit(&mut self, steps_override: Option<usize>) {
        self.rng = Rng::new(self.seed);
        self.names.clear();
        self.id_of.clear();
        self.pos.clear();
        self.vel.clear();
        self.pinned.clear();
        self.child_rooms.clear();

        let sents_snap = self.sents.clone();
        let mut child_set: FxHashSet<usize> = FxHashSet::default();
        let mut id_sents: Vec<Vec<usize>> = Vec::with_capacity(sents_snap.len());
        for s in &sents_snap {
            if s.len() < 2 {
                continue;
            }
            let mut ids = Vec::with_capacity(s.len());
            for w in s {
                if let Some(cid) = parse_rel_token(w) {
                    if child_set.insert(cid) {
                        self.child_rooms.push(cid);
                    }
                }
                ids.push(self.ensure_star(w));
            }
            id_sents.push(ids);
        }
        self.child_rooms.sort_unstable();
        if id_sents.is_empty() {
            return;
        }
        let steps = steps_override.unwrap_or(self.cfg.fit_steps);
        self.evolve_ids(&id_sents, steps);
    }

    fn evolve_ids(&mut self, id_sents: &[Vec<usize>], steps: usize) {
        let n = self.pos.len();
        let mut cooccur: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
        let mut dir_edges: FxHashSet<(usize, usize)> = FxHashSet::default();
        let mut has_outgoing: Vec<bool> = vec![false; n];
        let mut pos_next: FxHashMap<Vec<usize>, FxHashSet<usize>> = FxHashMap::default();

        for s in id_sents {
            for i in 0..s.len() {
                for j in 0..s.len() {
                    if i != j {
                        cooccur[s[i]].insert(s[j]);
                    }
                }
            }
            for t in 1..s.len() {
                dir_edges.insert((s[t - 1], s[t]));
                has_outgoing[s[t - 1]] = true;
                pos_next.entry(s[..t].to_vec()).or_default().insert(s[t]);
            }
        }

        // 仅在本局部小房（<= 36 星）内部对既不共现又不共享枢纽星的词对施加短程推斥
        let mut gal_rep_pairs: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if cooccur[i].contains(&j) {
                    continue;
                }
                let share_hub = cooccur[i].iter().any(|h| cooccur[j].contains(h));
                if !share_hub {
                    gal_rep_pairs.push((i, j));
                }
            }
        }

        let r_act = self.cfg.action_radius;
        let r_act2 = r_act * r_act;
        let r_min = self.cfg.min_word_sep;
        let r_gal = self.cfg.galaxy_sep_radius;
        let r_gal2 = r_gal * r_gal;
        let dip_w = self.cfg.dipole_weight;

        let mut gp = vec![[0.0f64; 3]; n];
        let mut gv = vec![[0.0f64; 3]; n];

        for step in 0..steps {
            let lr = self.cfg.lr * (1.0 - 0.55 * (step as f64 / steps.max(1) as f64));
            for x in &mut gp {
                *x = [0.0; 3];
            }
            for x in &mut gv {
                *x = [0.0; 3];
            }

            for s in id_sents {
                for t in 1..s.len() {
                    let pref = &s[..t];
                    let tw = s[t];
                    let lw = pref[t - 1];
                    let land = self.predict_landing_ids(pref);
                    let pt = self.pos[tw];

                    let mut d_land = [
                        2.0 * (land[0] - pt[0]),
                        2.0 * (land[1] - pt[1]),
                        2.0 * (land[2] - pt[2]),
                    ];
                    gp[tw][0] -= d_land[0];
                    gp[tw][1] -= d_land[1];
                    gp[tw][2] -= d_land[2];

                    let valid = &pos_next[pref];
                    for u in 0..n {
                        if u == lw || valid.contains(&u) {
                            continue;
                        }
                        let pu = self.pos[u];
                        let d2 = dist_sq3(&land, &pu);
                        if d2 < r_act2 {
                            let d_u = d2.sqrt();
                            let inv = if d_u > 1e-6 { 1.0 / d_u } else { 1.0 };
                            let coeff = -3.2 * (r_act - d_u) * inv;
                            let px = coeff * (land[0] - pu[0]);
                            let py = coeff * (land[1] - pu[1]);
                            let pz = coeff * (land[2] - pu[2]);
                            d_land[0] += px;
                            d_land[1] += py;
                            d_land[2] += pz;
                            gp[u][0] -= px;
                            gp[u][1] -= py;
                            gp[u][2] -= pz;
                        }
                    }

                    gv[lw][0] += d_land[0];
                    gv[lw][1] += d_land[1];
                    gv[lw][2] += d_land[2];

                    let mut decay = 0.45f64;
                    let max_k = (t - 1).min(3);
                    let mut last_coeff = 1.0f64;
                    for k in 1..=max_k {
                        let pw = pref[t - 1 - k];
                        last_coeff += decay;
                        gp[pw][0] -= decay * d_land[0];
                        gp[pw][1] -= decay * d_land[1];
                        gp[pw][2] -= decay * d_land[2];
                        decay *= 0.5;
                    }
                    gp[lw][0] += last_coeff * d_land[0];
                    gp[lw][1] += last_coeff * d_land[1];
                    gp[lw][2] += last_coeff * d_land[2];

                    // 相邻星距保持 [r_min, 2.2]
                    let p_prev = self.pos[lw];
                    let d_adj = dist3(&p_prev, &pt);
                    if d_adj < r_min {
                        let inv = if d_adj > 1e-6 { 1.0 / d_adj } else { 1.0 };
                        let c = -1.2 * (r_min - d_adj) * inv;
                        let px = c * (p_prev[0] - pt[0]);
                        let py = c * (p_prev[1] - pt[1]);
                        let pz = c * (p_prev[2] - pt[2]);
                        gp[lw][0] += px;
                        gp[lw][1] += py;
                        gp[lw][2] += pz;
                        gp[tw][0] -= px;
                        gp[tw][1] -= py;
                        gp[tw][2] -= pz;
                    } else if d_adj > 2.2 {
                        let c = 0.35 * (d_adj - 2.2) / d_adj;
                        let px = c * (p_prev[0] - pt[0]);
                        let py = c * (p_prev[1] - pt[1]);
                        let pz = c * (p_prev[2] - pt[2]);
                        gp[lw][0] += px;
                        gp[lw][1] += py;
                        gp[lw][2] += pz;
                        gp[tw][0] -= px;
                        gp[tw][1] -= py;
                        gp[tw][2] -= pz;
                    }

                    // 非对称双星盘偶极流向力（仅用拥有真实出边的枢纽星极轴，绝不用未训练叶节点的随机速度！）：
                    // - 若 target_w 是枢纽星：把入边前驱 lw 推到其上游星盘 ⟨p_tw - p_lw, v̂_tw⟩ = target；
                    // - 若 last_w 是枢纽星：把出边后继 tw 推到其下游星盘 ⟨p_tw - p_lw, v̂_lw⟩ = target！
                    if !dir_edges.contains(&(tw, lw)) {
                        if has_outgoing[tw] {
                            let vt = self.vel[tw];
                            let vn = norm3(&vt);
                            if vn > 0.10 {
                                let et = [vt[0] / vn, vt[1] / vn, vt[2] / vn];
                                let rel = [pt[0] - p_prev[0], pt[1] - p_prev[1], pt[2] - p_prev[2]];
                                let axial = rel[0] * et[0] + rel[1] * et[1] + rel[2] * et[2];
                                let err = axial - vn.max(1.25);
                                let c = 2.0 * dip_w * err;
                                gp[lw][0] -= c * et[0];
                                gp[lw][1] -= c * et[1];
                                gp[lw][2] -= c * et[2];
                                gp[tw][0] += c * et[0];
                                gp[tw][1] += c * et[1];
                                gp[tw][2] += c * et[2];
                            }
                        }
                        if has_outgoing[lw] && !has_outgoing[tw] {
                            let vl = self.vel[lw];
                            let vn = norm3(&vl);
                            if vn > 0.10 {
                                let el = [vl[0] / vn, vl[1] / vn, vl[2] / vn];
                                let rel = [pt[0] - p_prev[0], pt[1] - p_prev[1], pt[2] - p_prev[2]];
                                let axial = rel[0] * el[0] + rel[1] * el[1] + rel[2] * el[2];
                                let err = axial - vn.max(1.25);
                                let c = 2.0 * dip_w * err;
                                gp[lw][0] -= c * el[0];
                                gp[lw][1] -= c * el[1];
                                gp[lw][2] -= c * el[2];
                                gp[tw][0] += c * el[0];
                                gp[tw][1] += c * el[1];
                                gp[tw][2] += c * el[2];
                            }
                        }
                    }
                }
            }

            for &(i, j) in &gal_rep_pairs {
                let pi = self.pos[i];
                let pj = self.pos[j];
                let d2 = dist_sq3(&pi, &pj);
                if d2 < r_gal2 {
                    let d_ij = d2.sqrt();
                    let inv = if d_ij > 1e-6 { 1.0 / d_ij } else { 1.0 };
                    let c = -0.14 * (r_gal - d_ij) * inv;
                    let px = c * (pi[0] - pj[0]);
                    let py = c * (pi[1] - pj[1]);
                    let pz = c * (pi[2] - pj[2]);
                    gp[i][0] += px;
                    gp[i][1] += py;
                    gp[i][2] += pz;
                    gp[j][0] -= px;
                    gp[j][1] -= py;
                    gp[j][2] -= pz;
                }
            }

            for u in 0..n {
                let g_p = clip3(gp[u], 4.0);
                let g_v = clip3(gv[u], 4.0);
                if !self.pinned[u] {
                    self.pos[u][0] -= lr * g_p[0];
                    self.pos[u][1] -= lr * g_p[1];
                    self.pos[u][2] -= lr * g_p[2];
                }
                self.vel[u][0] -= lr * g_v[0];
                self.vel[u][1] -= lr * g_v[1];
                self.vel[u][2] -= lr * g_v[2];
                self.vel[u] = clip3(self.vel[u], 2.2);
            }
        }
    }

    /// 检验本房所有已存句子是否 100% 全链激活，且每个「唯一后继前缀」均精准 Top-1 召回（V 型冲突刹车判据）。
    pub fn full_recall_ok(&self) -> bool {
        let mut prefix_next: FxHashMap<Vec<usize>, FxHashSet<usize>> = FxHashMap::default();
        let mut id_sents: Vec<Vec<usize>> = Vec::with_capacity(self.sents.len());
        for s in &self.sents {
            if s.len() < 2 {
                continue;
            }
            let ids: Vec<usize> = s
                .iter()
                .filter_map(|w| self.id_of.get(w).copied())
                .collect();
            if ids.len() != s.len() {
                return false;
            }
            for t in 1..ids.len() {
                prefix_next
                    .entry(ids[..t].to_vec())
                    .or_default()
                    .insert(ids[t]);
            }
            id_sents.push(ids);
        }

        for ids in &id_sents {
            for t in 1..ids.len() {
                let pref = &ids[..t];
                let target = ids[t];
                let hits = self.query_local_ids(pref);
                let valid_set = &prefix_next[pref];
                if valid_set.len() == 1 {
                    if hits.first().map(|h| h.0) != Some(target) {
                        return false;
                    }
                } else if !hits.iter().any(|h| h.0 == target) {
                    return false;
                }
            }
        }
        true
    }

    /// 闭环验证通过后的定向轻量微调反哺：仅加固本房内已闭环验证的轨迹连线，若破坏任何旧句召回立即 0-bit 回滚！
    pub fn reinforce_verified_trajectory(&mut self, seq: &[String], steps: usize) -> bool {
        if seq.len() < 2 {
            return false;
        }
        let ids: Vec<usize> = seq
            .iter()
            .filter_map(|w| self.id_of.get(w).copied())
            .collect();
        if ids.len() != seq.len() {
            return false;
        }
        let backup_pos = self.pos.clone();
        let backup_vel = self.vel.clone();
        // 统计本房各词的入度/出度：共享枢纽词（如「封」「为」拥有多条出边或入边）保持平衡不偏拉，
        // 仅沿非共享节点精确加固已闭环验证的轨迹连线，避免牵动兄弟分支。
        let n = self.names.len();
        let mut out_set: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
        let mut in_set: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
        for s in &self.sents {
            let sids: Vec<usize> = s.iter().filter_map(|w| self.id_of.get(w).copied()).collect();
            if sids.len() != s.len() {
                continue;
            }
            for t in 1..sids.len() {
                out_set[sids[t - 1]].insert(sids[t]);
                in_set[sids[t]].insert(sids[t - 1]);
            }
        }

        let lr = 0.005;
        for _ in 0..steps {
            for t in 1..ids.len() {
                let pref = &ids[..t];
                let tw = ids[t];
                let lw = pref[t - 1];
                let land = self.predict_landing_ids(pref);
                let pt = self.pos[tw];
                let d_land = [
                    2.0 * (land[0] - pt[0]),
                    2.0 * (land[1] - pt[1]),
                    2.0 * (land[2] - pt[2]),
                ];
                let g = clip3(d_land, 2.0);
                if out_set[lw].len() <= 1 {
                    for d in 0..3 {
                        self.vel[lw][d] -= lr * g[d];
                    }
                    self.vel[lw] = clip3(self.vel[lw], 2.2);
                }
                if in_set[tw].len() <= 1 && out_set[tw].len() == 0 && !self.pinned[tw] {
                    for d in 0..3 {
                        self.pos[tw][d] += 0.25 * lr * g[d];
                    }
                }
            }
        }
        if self.full_recall_ok() {
            self.feedback_updates += 1;
            true
        } else {
            self.pos = backup_pos;
            self.vel = backup_vel;
            false
        }
    }

    /// 计算本房严格 `SE(3)` 平移+旋转不变的内禀标尺 `(房心 c_k, 主流极轴 e_1)`：
    /// 仅由房内真实有向句流的净位移合成，绝不引入未训练叶节点的随机速度噪声，
    /// 任意 3D 刚体旋转+平移下 `e_1` 严格随房间同步旋转、`c_k` 同步平移。
    pub fn intrinsic_origin_and_axis(&self) -> ([f64; 3], [f64; 3]) {
        let n = self.pos.len();
        if n == 0 {
            return ([0.0; 3], [1.0, 0.0, 0.0]);
        }
        let mut c = [0.0; 3];
        for p in &self.pos {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        let inv_n = 1.0 / (n as f64);
        c[0] *= inv_n;
        c[1] *= inv_n;
        c[2] *= inv_n;

        let mut flow = [0.0; 3];
        let mut has_out = vec![false; n];
        for s in &self.sents {
            let ids: Vec<usize> = s.iter().filter_map(|w| self.id_of.get(w).copied()).collect();
            if ids.len() != s.len() {
                continue;
            }
            for t in 1..ids.len() {
                let a = ids[t - 1];
                let b = ids[t];
                has_out[a] = true;
                flow[0] += self.pos[b][0] - self.pos[a][0];
                flow[1] += self.pos[b][1] - self.pos[a][1];
                flow[2] += self.pos[b][2] - self.pos[a][2];
            }
        }
        if norm3(&flow) > 1e-7 {
            return (c, normalize3(flow));
        }
        let mut vacc = [0.0; 3];
        for u in 0..n {
            if has_out[u] {
                vacc[0] += self.vel[u][0];
                vacc[1] += self.vel[u][1];
                vacc[2] += self.vel[u][2];
            }
        }
        if norm3(&vacc) > 1e-7 {
            (c, normalize3(vacc))
        } else {
            (c, [1.0, 0.0, 0.0])
        }
    }

    /// 将房内某词的 3D 星座坐标转化为进 B1 动态大矩阵的严格 `SE(3)` 不变 3 维角色向量：
    /// `φ(w) = [轴向站位 z_1, 顺流驱动 z_2, 径向偏离 z_3]`。
    /// - `z_1`: 在主极轴上处于上游前提（负）还是下游结局（正）；
    /// - `z_2`: 沿主极轴的出射驱动力（开关/施动枢纽高，句尾结局归 0）；
    /// - `z_3`: 离主极轴的横向径向距离（消掉圆盘方位角，使同类实体角色自动对齐！）。
    pub fn se3_invariant_role_vec(&self, w: &str) -> Option<[f64; 3]> {
        let &uid = self.id_of.get(w)?;
        let (c, e1) = self.intrinsic_origin_and_axis();
        let has_out = self.sents.iter().any(|s| {
            s.len() >= 2 && s[..s.len() - 1].iter().any(|tok| tok == w)
        });
        let dp = sub3(&self.pos[uid], &c);
        let z1 = dot3(&dp, &e1);
        let z2 = if has_out {
            dot3(&self.vel[uid], &e1)
        } else {
            0.0
        };
        let perp = [
            dp[0] - z1 * e1[0],
            dp[1] - z1 * e1[1],
            dp[2] - z1 * e1[2],
        ];
        let z3 = norm3(&perp);
        Some([z1, z2, z3])
    }

    /// 检查短语 `phrase`（1 或多词）是否连续出现在本房某句中（优先在 `raw_sents` 中精准匹配连续短语，
    /// 防止 `R_0` 剥离导致「大将军」「小兵」等复合词短语漏匹配），并返回 `(phrase_role_vec, 下游非R_0结局星列表)`。
    pub fn phrase_downstream_in_room(
        &self,
        phrase: &[String],
        r0_vocab: &FxHashSet<String>,
    ) -> Option<([f64; 3], Vec<(String, f64)>)> {
        if phrase.is_empty() {
            return None;
        }
        // 在短语里至少要有一颗非 R_0 实词星真正落在本房内
        let anchor_tok = phrase
            .iter()
            .rev()
            .find(|w| !r0_vocab.contains(*w) && self.contains_word(w))
            .or_else(|| phrase.iter().rev().find(|w| self.contains_word(w)))?;
        let aid = *self.id_of.get(anchor_tok)?;
        let plen = phrase.len();
        let (c, e1) = self.intrinsic_origin_and_axis();
        let z_p = dot3(&sub3(&self.pos[aid], &c), &e1);
        let mut matched_any = false;
        let mut downstream: FxHashMap<String, f64> = FxHashMap::default();

        for (si, raw_s) in self.raw_sents.iter().enumerate() {
            if raw_s.len() <= plen {
                continue;
            }
            let hit = (0..=(raw_s.len() - plen)).any(|st| raw_s[st..st + plen] == phrase[..]);
            if !hit {
                continue;
            }
            matched_any = true;
            // 从对应有效句 `sents[si]` 中提取位于短语之后的下游实词结局（句末属性星）
            let eff_s = self.sents.get(si).unwrap_or(raw_s);
            if let Some(tail_w) = eff_s.last() {
                if !r0_vocab.contains(tail_w)
                    && parse_rel_token(tail_w).is_none()
                    && !phrase.contains(tail_w)
                {
                    if let Some(&tid) = self.id_of.get(tail_w) {
                        let z_t = dot3(&sub3(&self.pos[tid], &c), &e1);
                        let dz = (z_t - z_p).max(0.25);
                        let entry = downstream.entry(tail_w.clone()).or_insert(0.0);
                        if dz > *entry {
                            *entry = dz;
                        }
                    }
                }
            }
        }

        if !matched_any || downstream.is_empty() {
            return None;
        }
        let role = self.se3_invariant_role_vec(&self.names[aid])?;
        let mut out: Vec<(String, f64)> = downstream.into_iter().collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some((role, out))
    }

    /// 提炼本房恒定 3 维关系词签名（`SE(3)` 不变拓扑指纹，始终保持 3 维，用于上层关系词与 B1 临时大矩阵对齐排座）。
    pub fn relation_star_3d(&self) -> [f64; 3] {
        if self.pos.is_empty() {
            return [1.0, 0.0, 0.0];
        }
        let (c, e1) = self.intrinsic_origin_and_axis();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut max_drive = 0.0f64;
        let mut tails: FxHashSet<&String> = FxHashSet::default();
        for s in &self.sents {
            if let Some(t) = s.last() {
                tails.insert(t);
            }
        }
        for u in 0..self.pos.len() {
            let z = dot3(&sub3(&self.pos[u], &c), &e1);
            lo = lo.min(z);
            hi = hi.max(z);
            let d = dot3(&self.vel[u], &e1);
            if d > max_drive {
                max_drive = d;
            }
        }
        let span = (hi - lo).max(0.0);
        let conv = if self.sents.is_empty() {
            0.0
        } else {
            self.sents.len() as f64 / tails.len().max(1) as f64
        };
        normalize3([span.max(1e-3), max_drive.max(1e-3), conv.max(1e-3)])
    }
}

// =========================================================================
// 枢纽极轴零样本泛型模板（GenericTemplate3D）
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplatePart {
    Anchor(String),
    Slot(usize),
}

#[derive(Debug, Clone)]
pub struct GenericAxisOutcome {
    pub outcome: String,
    /// 沿冻结源星系枢纽极轴的标定投影向量 a_h = v_h / ||v_h||^2（严格 SE(3) + 尺度不变）
    pub axis: [f64; 3],
    pub center: f64,
    pub radius: f64,
}

#[derive(Debug, Clone)]
pub struct GenericTemplate3D {
    pub prefix_pattern: Vec<TemplatePart>,
    /// 该泛型模板挂载的冻结底层源星系房 ID（例如层级星系房）
    pub source_room_id: usize,
    /// 源星系共享枢纽星名（例如 `低于`）
    pub hub_star: String,
    pub is_convergent: bool,
    pub outcomes: Vec<GenericAxisOutcome>,
}

impl GenericTemplate3D {
    /// 查询零样本泛型模板：仅对落在冻结源星系房内的未见槽位词对激活，跨星系虚空严格返回 `0.0` 拒答！
    pub fn query_generic(
        &self,
        source_room: &GalaxyRoom3D,
        prefix: &[String],
    ) -> Option<(Vec<String>, Vec<(String, f64, f64)>)> {
        if !self.is_convergent || self.outcomes.is_empty() {
            return None;
        }
        if prefix.len() > self.prefix_pattern.len() {
            return None;
        }
        let mut trailing_anchors = Vec::new();
        for part in &self.prefix_pattern[prefix.len()..] {
            match part {
                TemplatePart::Anchor(a) => trailing_anchors.push(a.clone()),
                TemplatePart::Slot(_) => return None,
            }
        }
        let mut slot_words: Vec<Option<String>> = vec![None; 2];
        for (i, part) in self.prefix_pattern[..prefix.len()].iter().enumerate() {
            match part {
                TemplatePart::Anchor(a) => {
                    if &prefix[i] != a {
                        return None;
                    }
                }
                TemplatePart::Slot(sid) => {
                    if *sid < slot_words.len() {
                        slot_words[*sid] = Some(prefix[i].clone());
                    }
                }
            }
        }
        let w0 = slot_words[0].as_ref()?;
        let w1 = slot_words[1].as_ref()?;
        // 源星系域门控：两槽位词都必须在源星系房内（隔着虚空的异题材星系词直接 0.0 拒答！）
        let (Some(p0), Some(p1)) = (source_room.coord_of(w0), source_room.coord_of(w1)) else {
            return Some((trailing_anchors, Vec::new()));
        };

        let delta = sub3(&p1, &p0);
        let min_c = self
            .outcomes
            .iter()
            .map(|o| o.center)
            .fold(f64::INFINITY, f64::min);
        let max_c = self
            .outcomes
            .iter()
            .map(|o| o.center)
            .fold(f64::NEG_INFINITY, f64::max);

        let mut hits = Vec::new();
        for oc in &self.outcomes {
            let z = dot3(&oc.axis, &delta);
            let err = if (oc.center - max_c).abs() < 1e-9 && self.outcomes.len() >= 2 {
                (oc.center - z).max(0.0)
            } else if (oc.center - min_c).abs() < 1e-9 && self.outcomes.len() >= 2 {
                (z - oc.center).max(0.0)
            } else {
                (z - oc.center).abs()
            };
            if err < oc.radius {
                let score = (oc.radius - err) * (oc.radius - err);
                hits.push((oc.outcome.clone(), score, err));
            }
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some((trailing_anchors, hits))
    }
}

/// 从已建好的 3D 星座房群中自动提炼汇聚泛型模板（零硬编码词表、复用底层冻结源星系枢纽极轴）。
pub fn discover_generic_templates(rooms: &[GalaxyRoom3D]) -> Vec<GenericTemplate3D> {
    let mut all_sents: Vec<Vec<String>> = Vec::new();
    for rm in rooms {
        for s in &rm.sents {
            if s.len() >= 3 && s.iter().all(|w| parse_rel_token(w).is_none()) {
                all_sents.push(s.clone());
            }
        }
    }

    // 倒排索引 `(len, pos, word) -> sent indices`
    let mut inv: FxHashMap<(usize, usize, String), Vec<usize>> = FxHashMap::default();
    for (idx, s) in all_sents.iter().enumerate() {
        for p in 0..(s.len() - 1) {
            inv.entry((s.len(), p, s[p].clone())).or_default().push(idx);
        }
    }

    let mut pattern_groups: FxHashMap<Vec<String>, (Vec<TemplatePart>, Vec<usize>, Vec<usize>)> =
        FxHashMap::default();
    let mut keys: Vec<(usize, usize, String)> = inv.keys().cloned().collect();
    keys.sort();

    for key in keys {
        let idxs = &inv[&key];
        if idxs.len() < 2 {
            continue;
        }
        let len = key.0;
        let mut pat = Vec::with_capacity(len - 1);
        let mut slots = Vec::new();
        let mut pkey = Vec::with_capacity(len - 1);
        let mut anc_cnt = 0usize;
        for p in 0..(len - 1) {
            let w0 = &all_sents[idxs[0]][p];
            if idxs.iter().all(|&i| &all_sents[i][p] == w0) {
                pat.push(TemplatePart::Anchor(w0.clone()));
                pkey.push(format!("A:{}", w0));
                anc_cnt += 1;
            } else {
                let sid = slots.len();
                slots.push(p);
                pat.push(TemplatePart::Slot(sid));
                pkey.push(format!("S:{}", sid));
            }
        }
        if anc_cnt == 0 || slots.len() != 2 {
            continue;
        }
        let replace = match pattern_groups.get(&pkey) {
            None => true,
            Some((_, _, old)) => idxs.len() > old.len(),
        };
        if replace {
            pattern_groups.insert(pkey, (pat, slots, idxs.clone()));
        }
    }

    let mut sorted_pkeys: Vec<Vec<String>> = pattern_groups.keys().cloned().collect();
    sorted_pkeys.sort();
    let mut out = Vec::new();

    for pk in &sorted_pkeys {
        let (ref pat, ref slots, ref idxs) = pattern_groups[pk];
        let is_subsumed = sorted_pkeys.iter().any(|ok| {
            if ok == pk {
                return false;
            }
            let (_, ref os, ref oi) = pattern_groups[ok];
            ok.len() == pk.len()
                && os.len() > slots.len()
                && oi.len() > idxs.len()
                && idxs.iter().all(|i| oi.contains(i))
        });
        if is_subsumed {
            continue;
        }
        let len = pat.len() + 1;
        let p0 = slots[0];
        let p1 = slots[1];
        let mut outcome_counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut slot_vocab: FxHashSet<String> = FxHashSet::default();
        let mut anchor_set: FxHashSet<String> = FxHashSet::default();
        for part in pat {
            if let TemplatePart::Anchor(a) = part {
                anchor_set.insert(a.clone());
            }
        }
        for &si in idxs {
            slot_vocab.insert(all_sents[si][p0].clone());
            slot_vocab.insert(all_sents[si][p1].clone());
            *outcome_counts
                .entry(all_sents[si][len - 1].clone())
                .or_insert(0) += 1;
        }
        let is_convergent = outcome_counts.values().any(|&c| c >= 2) && outcome_counts.len() >= 2;
        if !is_convergent {
            continue;
        }

        // 在已有底层星座房中寻找包含这些槽位词且自身不含本模板锚点（即独立底层源星系，如「层级房」）的最佳枢纽极轴
        let mut best_pick: Option<(usize, String, [f64; 3], f64)> = None;
        let mut uniq_out: Vec<String> = outcome_counts.keys().cloned().collect();
        uniq_out.sort();

        for rm in rooms {
            if rm.kind != RoomKind::ObjectiveOnly {
                continue;
            }
            if anchor_set.iter().any(|a| rm.contains_word(a)) {
                continue;
            }
            let covered = slot_vocab.iter().filter(|w| rm.contains_word(w)).count();
            if covered < 2 {
                continue;
            }
            let mut exs: Vec<([f64; 3], String)> = Vec::new();
            for &si in idxs {
                let s = &all_sents[si];
                if let (Some(a), Some(b)) = (rm.coord_of(&s[p0]), rm.coord_of(&s[p1])) {
                    exs.push((sub3(&b, &a), s[len - 1].clone()));
                }
            }
            if exs.len() < 3 {
                continue;
            }
            // 找房内度最高的非槽位枢纽星（如 `低于`）
            let mut deg: FxHashMap<usize, usize> = FxHashMap::default();
            for s in &rm.sents {
                for w in s {
                    if !slot_vocab.contains(w) {
                        if let Some(&id) = rm.id_of.get(w) {
                            *deg.entry(id).or_insert(0) += 1;
                        }
                    }
                }
            }
            for (&hid, &d_cnt) in &deg {
                if d_cnt < 2 {
                    continue;
                }
                let vh = rm.vel[hid];
                let vn = norm3(&vh);
                if vn < 0.05 {
                    continue;
                }
                let scale = vn.max(0.60);
                let inv = 1.0 / (vn * scale);
                let ax = [vh[0] * inv, vh[1] * inv, vh[2] * inv];

                let mut ranges: Vec<(f64, f64)> = Vec::new();
                for o in &uniq_out {
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for (d, oc) in &exs {
                        if oc == o {
                            let z = dot3(&ax, d);
                            lo = lo.min(z);
                            hi = hi.max(z);
                        }
                    }
                    if lo.is_finite() {
                        ranges.push((lo, hi));
                    }
                }
                ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
                if ranges.len() >= 2 {
                    let mut min_gap = f64::INFINITY;
                    for i in 1..ranges.len() {
                        min_gap = min_gap.min(ranges[i].0 - ranges[i - 1].1);
                    }
                    let max_sp = ranges.iter().map(|(l, h)| h - l).fold(0.0f64, f64::max);
                    let margin = min_gap - 0.35 * max_sp;
                    if margin > 0.25
                        && best_pick
                            .as_ref()
                            .map(|bp| margin > bp.3)
                            .unwrap_or(true)
                    {
                        best_pick = Some((rm.id, rm.names[hid].clone(), ax, margin));
                    }
                }
            }
        }

        let Some((src_rid, hub_name, best_axis, _)) = best_pick else {
            continue;
        };
        let src_rm = &rooms[src_rid];
        let mut exs: Vec<([f64; 3], String)> = Vec::new();
        for &si in idxs {
            let s = &all_sents[si];
            if let (Some(a), Some(b)) = (src_rm.coord_of(&s[p0]), src_rm.coord_of(&s[p1])) {
                exs.push((sub3(&b, &a), s[len - 1].clone()));
            }
        }
        let mut raw_c: Vec<(String, f64)> = Vec::new();
        for o in &uniq_out {
            let mut zs: Vec<f64> = exs
                .iter()
                .filter(|(_, oc)| oc == o)
                .map(|(d, _)| dot3(&best_axis, d))
                .collect();
            zs.sort_by(|a, b| a.total_cmp(b));
            let c = if zs.is_empty() {
                0.0
            } else {
                0.5 * (zs[0] + zs[zs.len() - 1])
            };
            raw_c.push((o.clone(), c));
        }
        let mut sc: Vec<f64> = raw_c.iter().map(|(_, c)| *c).collect();
        sc.sort_by(|a, b| a.total_cmp(b));
        let mut min_dc = f64::INFINITY;
        for i in 1..sc.len() {
            min_dc = min_dc.min(sc[i] - sc[i - 1]);
        }
        let r_sep = (min_dc * 0.65).max(0.35);

        let mut outcomes = Vec::new();
        for (o, init_c) in raw_c {
            let mut center = init_c;
            for step in 0..140 {
                let lr = 0.03 * (1.0 - 0.55 * (step as f64 / 140.0));
                let mut gc = 0.0f64;
                for (delta, oc) in &exs {
                    let z = dot3(&best_axis, delta);
                    let diff = z - center;
                    if oc == &o {
                        gc -= 2.0 * diff;
                    } else {
                        let ad = diff.abs();
                        if ad < r_sep {
                            let sgn = if diff >= 0.0 { 1.0 } else { -1.0 };
                            gc += 4.0 * (r_sep - ad) * sgn;
                        }
                    }
                }
                center -= lr * gc.clamp(-4.0, 4.0);
            }
            outcomes.push(GenericAxisOutcome {
                outcome: o,
                axis: best_axis,
                center,
                radius: r_sep,
            });
        }

        out.push(GenericTemplate3D {
            prefix_pattern: pat.clone(),
            source_room_id: src_rid,
            hub_star: hub_name,
            is_convergent: true,
            outcomes,
        });
    }

    out
}

// =========================================================================
// 关系房内 2 层 3×3 动态 Q/K 坐标操作算子（LocalQkOperator3D）
// 核心几何直觉：「平时坐标是待发态；映射到作用时，在某个时刻我与它挨着，在另一个时刻我与它保持距离！」
// - 零 Softmax、零平均稀释、零硬编码开关词；
// - 仅 6 块 3×3 小矩阵（54 个浮点数）动态挪动工作坐标点 s^(0) -> s^(1) -> s^(2)；
// - 陌生词/无关实体自动归 0 静默，空上下文 [0,0,0] 恒落在所有后果作用半径 r 之外（严格 0.0 虚空拒答）！
// =========================================================================

#[inline]
fn mat3_mul(m: &[[f64; 3]; 3], x: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * x[0] + m[0][1] * x[1] + m[0][2] * x[2],
        m[1][0] * x[0] + m[1][1] * x[1] + m[1][2] * x[2],
        m[2][0] * x[0] + m[2][1] * x[1] + m[2][2] * x[2],
    ]
}

#[inline]
fn mat3_t_mul(m: &[[f64; 3]; 3], y: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * y[0] + m[1][0] * y[1] + m[2][0] * y[2],
        m[0][1] * y[0] + m[1][1] * y[1] + m[2][1] * y[2],
        m[0][2] * y[0] + m[1][2] * y[1] + m[2][2] * y[2],
    ]
}

#[inline]
fn mat3_outer_add(g: &mut [[f64; 3]; 3], y: &[f64; 3], x: &[f64; 3]) {
    for r in 0..3 {
        for c in 0..3 {
            g[r][c] += y[r] * x[c];
        }
    }
}

#[inline]
fn clip_mat3(m: &mut [[f64; 3]; 3], max_abs: f64) {
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = m[r][c].clamp(-max_abs, max_abs);
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct QkHead3D {
    pub word_names: Vec<String>,
    pub word_id: FxHashMap<String, usize>,
    /// 待发态 3D 坐标（经留一「去成分找不同」剪枝，非本轴因果决定词自然归 0 静默）
    pub word_pos: Vec<[f64; 3]>,
    /// 纯数据统计：该词是否仅在正例中出现且从未在全假负例（如「误认/错认」无仪式后果）里出现（零硬编码！）
    pub causal_specific: Vec<bool>,
    pub has_neg_examples: bool,
    /// 本头负责的后果子房 `@R_cons` 列表及其 3D 目标星坐标（均保持 ||t_c|| >= 1.65 > action_radius）
    pub target_rooms: Vec<usize>,
    pub target_pos: Vec<[f64; 3]>,
    /// 2 层 3×3 动态 Q/K/V 坐标挪动小矩阵（共 54 个浮点数）
    pub w_q1: [[f64; 3]; 3],
    pub w_k1: [[f64; 3]; 3],
    pub w_v1: [[f64; 3]; 3],
    pub w_q2: [[f64; 3]; 3],
    pub w_k2: [[f64; 3]; 3],
    pub w_v2: [[f64; 3]; 3],
    pub action_radius: f64,
    pub train_f1: f64,
}

impl QkHead3D {
    /// 前向动态推演：从当前句活跃词的待发态坐标出发，经 2 层 3×3 Q/K 实时挪动本头工作点至 `s2 ∈ R^3`。
    pub fn forward_state_ids(&self, active_ids: &[usize]) -> [f64; 3] {
        let m = active_ids.len();
        if m == 0 {
            return [0.0; 3];
        }
        let mut x0 = Vec::with_capacity(m);
        let mut q1 = Vec::with_capacity(m);
        let mut k1 = Vec::with_capacity(m);
        let mut v1 = Vec::with_capacity(m);
        for &u in active_ids {
            let p = self.word_pos[u];
            x0.push(p);
            q1.push(mat3_mul(&self.w_q1, &p));
            k1.push(mat3_mul(&self.w_k1, &p));
            v1.push(mat3_mul(&self.w_v1, &p));
        }

        let mut x1 = vec![[0.0f64; 3]; m];
        let mut s1 = [0.0f64; 3];
        for a in 0..m {
            let mut acc = x0[a];
            for b in 0..m {
                let z = dot3(&q1[a], &k1[b]);
                if z > 0.0 {
                    let g = z.min(2.5);
                    acc[0] += g * v1[b][0];
                    acc[1] += g * v1[b][1];
                    acc[2] += g * v1[b][2];
                }
            }
            x1[a] = acc;
            s1[0] += acc[0];
            s1[1] += acc[1];
            s1[2] += acc[2];
        }

        let q2 = mat3_mul(&self.w_q2, &s1);
        let mut s2 = s1;
        for a in 0..m {
            let k2 = mat3_mul(&self.w_k2, &x1[a]);
            let z = dot3(&q2, &k2);
            if z > 0.0 {
                let g = z.min(2.5);
                let v2 = mat3_mul(&self.w_v2, &x1[a]);
                s2[0] += g * v2[0];
                s2[1] += g * v2[1];
                s2[2] += g * v2[2];
            }
        }
        s2
    }

    pub fn query_head(
        &self,
        tokens: &[String],
        r0_vocab: &FxHashSet<String>,
    ) -> Option<([f64; 3], Vec<(usize, f64, f64)>)> {
        let mut active_ids = Vec::new();
        let mut seen = FxHashSet::default();
        let mut strong_non_r0 = 0usize;
        let mut has_causal_specific = !self.has_neg_examples;
        for tok in tokens {
            if let Some(&id) = self.word_id.get(tok) {
                if seen.insert(id) && norm3(&self.word_pos[id]) > 0.05 {
                    active_ids.push(id);
                    if !r0_vocab.contains(tok) && norm3(&self.word_pos[id]) > 0.12 {
                        strong_non_r0 += 1;
                        if self.causal_specific.get(id).copied().unwrap_or(false) {
                            has_causal_specific = true;
                        }
                    }
                }
            }
        }
        if active_ids.is_empty() || strong_non_r0 == 0 || !has_causal_specific {
            return None;
        }
        let s2 = self.forward_state_ids(&active_ids);
        let r = self.action_radius;
        let mut hits = Vec::new();
        for (ci, &cons_rid) in self.target_rooms.iter().enumerate() {
            let d = dist3(&s2, &self.target_pos[ci]);
            if d < r {
                let act = (r - d) * (r - d);
                hits.push((cons_rid, act, d));
            }
        }
        if hits.is_empty() {
            return None;
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some((s2, hits))
    }

    fn fit_single_head(
        examples: &[(Vec<String>, Vec<usize>)],
        target_rooms: Vec<usize>,
        seed: u64,
    ) -> Option<Self> {
        if examples.len() < 6 || target_rooms.len() < 2 {
            return None;
        }
        let mut rng = Rng::new(seed);
        let mut word_names = Vec::new();
        let mut word_id: FxHashMap<String, usize> = FxHashMap::default();
        let mut t_idx: FxHashMap<usize, usize> = FxHashMap::default();
        for (i, &rid) in target_rooms.iter().enumerate() {
            t_idx.insert(rid, i);
        }

        let mut encoded: Vec<(Vec<usize>, Vec<bool>)> = Vec::with_capacity(examples.len());
        let mut pos_examples = 0usize;
        for (prem, cons) in examples {
            let mut ids = Vec::new();
            let mut seen = FxHashSet::default();
            for w in prem {
                let id = *word_id.entry(w.clone()).or_insert_with(|| {
                    let nid = word_names.len();
                    word_names.push(w.clone());
                    nid
                });
                if seen.insert(id) {
                    ids.push(id);
                }
            }
            let mut mask = vec![false; target_rooms.len()];
            let mut any_t = false;
            for &cr in cons {
                if let Some(&ti) = t_idx.get(&cr) {
                    mask[ti] = true;
                    any_t = true;
                }
            }
            if any_t {
                pos_examples += 1;
            }
            // 保留全假负例（如「误认/错认」不含任何仪式后果！），把「被+头衔」无真谓词的样本拉回原点真空，严防懒惰误触！
            if !ids.is_empty() {
                encoded.push((ids, mask));
            }
        }
        if encoded.len() < 6 || pos_examples < 4 {
            return None;
        }

        let nw = word_names.len();
        let nt = target_rooms.len();
        let mut target_seen: Vec<Vec<bool>> = vec![vec![false; nt]; nw];
        let mut pos_occ = vec![0usize; nw];
        let mut neg_occ = vec![0usize; nw];
        let mut neg_examples = 0usize;
        for (ids, mask) in &encoded {
            let is_pos = mask.iter().any(|&b| b);
            if !is_pos {
                neg_examples += 1;
            }
            for &id in ids {
                if is_pos {
                    pos_occ[id] += 1;
                    for ci in 0..nt {
                        if mask[ci] {
                            target_seen[id][ci] = true;
                        }
                    }
                } else {
                    neg_occ[id] += 1;
                }
            }
        }
        // 纯数据统计：当本头含 >= 3 个互斥目标（如 4 仪式 + 误会解开）时，覆盖全部 nt 个目标的词（如「被/队长/将军」）
        // 属于不区分结果的背景载体词；推理时必须至少激活 1 颗真正区分目标的因果算子词（target_spread < nt 且 neg_occ == 0）！
        let causal_specific: Vec<bool> = (0..nw)
            .map(|u| {
                let spread = target_seen[u].iter().filter(|&&b| b).count();
                pos_occ[u] > 0 && neg_occ[u] == 0 && (nt < 3 || spread < nt)
            })
            .collect();
        let has_neg_examples = neg_examples >= 2 || nt >= 3;
        let mut word_pos = Vec::with_capacity(nw);
        for _ in 0..nw {
            word_pos.push([
                rng.uniform(-0.35, 0.35),
                rng.uniform(-0.35, 0.35),
                rng.uniform(-0.35, 0.35),
            ]);
        }
        let mut target_pos = Vec::with_capacity(nt);
        for _ in 0..nt {
            let v = normalize3([
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
            ]);
            target_pos.push([v[0] * 2.0, v[1] * 2.0, v[2] * 2.0]);
        }
        let mut init_mat = || -> [[f64; 3]; 3] {
            let mut m = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = rng.uniform(-0.35, 0.35);
                }
                m[r][r] += 0.25;
            }
            m
        };
        let mut op = Self {
            word_names,
            word_id,
            word_pos,
            causal_specific,
            has_neg_examples,
            target_rooms,
            target_pos,
            w_q1: init_mat(),
            w_k1: init_mat(),
            w_v1: init_mat(),
            w_q2: init_mat(),
            w_k2: init_mat(),
            w_v2: init_mat(),
            action_radius: 1.25,
            train_f1: 0.0,
        };

        let r_pos = 0.70f64;
        let r_sep = 1.85f64;
        let r_vac = 1.65f64;
        let inv_n = 1.0 / (encoded.len() as f64);
        let mut locked_zero = vec![false; nw];

        let run_phase = |op: &mut Self, locked: &[bool], steps: usize, lr_init: f64, l1_w: f64| {
            for step in 0..steps {
                let lr = lr_init * (1.0 - 0.55 * (step as f64 / steps.max(1) as f64));
                let mut g_wp = vec![[0.0f64; 3]; nw];
                let mut g_tp = vec![[0.0f64; 3]; nt];
                let mut g_wq1 = [[0.0f64; 3]; 3];
                let mut g_wk1 = [[0.0f64; 3]; 3];
                let mut g_wv1 = [[0.0f64; 3]; 3];
                let mut g_wq2 = [[0.0f64; 3]; 3];
                let mut g_wk2 = [[0.0f64; 3]; 3];
                let mut g_wv2 = [[0.0f64; 3]; 3];

                for (active_ids, mask) in &encoded {
                    let m = active_ids.len();
                    let mut x0 = Vec::with_capacity(m);
                    let mut q1 = Vec::with_capacity(m);
                    let mut k1 = Vec::with_capacity(m);
                    let mut v1 = Vec::with_capacity(m);
                    for &u in active_ids {
                        let p = op.word_pos[u];
                        x0.push(p);
                        q1.push(mat3_mul(&op.w_q1, &p));
                        k1.push(mat3_mul(&op.w_k1, &p));
                        v1.push(mat3_mul(&op.w_v1, &p));
                    }

                    let mut z1 = vec![vec![0.0f64; m]; m];
                    let mut g1 = vec![vec![0.0f64; m]; m];
                    let mut x1 = vec![[0.0f64; 3]; m];
                    let mut s1 = [0.0f64; 3];
                    for a in 0..m {
                        let mut acc = x0[a];
                        for b in 0..m {
                            let z = dot3(&q1[a], &k1[b]);
                            z1[a][b] = z;
                            if z > 0.0 {
                                let g = z.min(2.5);
                                g1[a][b] = g;
                                acc[0] += g * v1[b][0];
                                acc[1] += g * v1[b][1];
                                acc[2] += g * v1[b][2];
                            }
                        }
                        x1[a] = acc;
                        s1[0] += acc[0];
                        s1[1] += acc[1];
                        s1[2] += acc[2];
                    }

                    let q2 = mat3_mul(&op.w_q2, &s1);
                    let mut k2 = Vec::with_capacity(m);
                    let mut v2 = Vec::with_capacity(m);
                    let mut z2 = Vec::with_capacity(m);
                    let mut g2 = Vec::with_capacity(m);
                    let mut s2 = s1;
                    for a in 0..m {
                        let ka = mat3_mul(&op.w_k2, &x1[a]);
                        let va = mat3_mul(&op.w_v2, &x1[a]);
                        let z = dot3(&q2, &ka);
                        let g = if z > 0.0 { z.min(2.5) } else { 0.0 };
                        k2.push(ka);
                        v2.push(va);
                        z2.push(z);
                        g2.push(g);
                        if g > 0.0 {
                            s2[0] += g * va[0];
                            s2[1] += g * va[1];
                            s2[2] += g * va[2];
                        }
                    }

                    let mut ds2 = [0.0f64; 3];
                    let has_pos = mask.iter().any(|&b| b);
                    for ci in 0..nt {
                        let tc = op.target_pos[ci];
                        let diff = sub3(&s2, &tc);
                        let d = norm3(&diff);
                        if mask[ci] {
                            if d > r_pos {
                                let inv = if d > 1e-6 { 1.0 / d } else { 1.0 };
                                let coeff = 2.6 * (d - r_pos) * inv;
                                for k in 0..3 {
                                    ds2[k] += coeff * diff[k];
                                    g_tp[ci][k] -= coeff * diff[k];
                                }
                            }
                        } else if d < r_sep {
                            let inv = if d > 1e-6 { 1.0 / d } else { 1.0 };
                            let coeff = -4.4 * (r_sep - d) * inv;
                            for k in 0..3 {
                                ds2[k] += coeff * diff[k];
                                g_tp[ci][k] -= coeff * diff[k];
                            }
                        }
                    }
                    // 全假负例额外拉向原点真空，避免仅有「被+职称」却无真动作词时滑进任何后果圈！
                    if !has_pos {
                        let dn = norm3(&s2);
                        if dn > 0.35 {
                            let coeff = 2.0 * (dn - 0.35) / dn;
                            for k in 0..3 {
                                ds2[k] += coeff * s2[k];
                            }
                        }
                    }

                    let mut ds1 = ds2;
                    let mut dq2 = [0.0f64; 3];
                    let mut dx1 = vec![[0.0f64; 3]; m];
                    for a in 0..m {
                        let ga = g2[a];
                        if ga > 0.0 {
                            let dv2 = [ga * ds2[0], ga * ds2[1], ga * ds2[2]];
                            mat3_outer_add(&mut g_wv2, &dv2, &x1[a]);
                            let dx_from_v2 = mat3_t_mul(&op.w_v2, &dv2);
                            for k in 0..3 {
                                dx1[a][k] += dx_from_v2[k];
                            }
                            if z2[a] < 2.5 {
                                let dg = dot3(&ds2, &v2[a]);
                                let dk2 = [dg * q2[0], dg * q2[1], dg * q2[2]];
                                for k in 0..3 {
                                    dq2[k] += dg * k2[a][k];
                                }
                                mat3_outer_add(&mut g_wk2, &dk2, &x1[a]);
                                let dx_from_k2 = mat3_t_mul(&op.w_k2, &dk2);
                                for k in 0..3 {
                                    dx1[a][k] += dx_from_k2[k];
                                }
                            }
                        }
                    }
                    mat3_outer_add(&mut g_wq2, &dq2, &s1);
                    let ds1_from_q2 = mat3_t_mul(&op.w_q2, &dq2);
                    for k in 0..3 {
                        ds1[k] += ds1_from_q2[k];
                    }
                    for a in 0..m {
                        for k in 0..3 {
                            dx1[a][k] += ds1[k];
                        }
                    }

                    let dx0 = dx1.clone();
                    let mut dq1 = vec![[0.0f64; 3]; m];
                    let mut dk1 = vec![[0.0f64; 3]; m];
                    let mut dv1 = vec![[0.0f64; 3]; m];
                    for a in 0..m {
                        for b in 0..m {
                            let gab = g1[a][b];
                            if gab > 0.0 {
                                for k in 0..3 {
                                    dv1[b][k] += gab * dx1[a][k];
                                }
                                if z1[a][b] < 2.5 {
                                    let dg = dot3(&dx1[a], &v1[b]);
                                    for k in 0..3 {
                                        dq1[a][k] += dg * k1[b][k];
                                        dk1[b][k] += dg * q1[a][k];
                                    }
                                }
                            }
                        }
                    }
                    for a in 0..m {
                        mat3_outer_add(&mut g_wq1, &dq1[a], &x0[a]);
                        mat3_outer_add(&mut g_wk1, &dk1[a], &x0[a]);
                        mat3_outer_add(&mut g_wv1, &dv1[a], &x0[a]);
                        let d_q = mat3_t_mul(&op.w_q1, &dq1[a]);
                        let d_k = mat3_t_mul(&op.w_k1, &dk1[a]);
                        let d_v = mat3_t_mul(&op.w_v1, &dv1[a]);
                        let uid = active_ids[a];
                        for k in 0..3 {
                            g_wp[uid][k] += dx0[a][k] + d_q[k] + d_k[k] + d_v[k];
                        }
                    }
                }

                for ci in 0..nt {
                    let d0 = norm3(&op.target_pos[ci]);
                    if d0 < r_vac {
                        let inv = if d0 > 1e-6 { 1.0 / d0 } else { 1.0 };
                        let coeff = -3.0 * (r_vac - d0) * inv;
                        for k in 0..3 {
                            g_tp[ci][k] += coeff * op.target_pos[ci][k];
                        }
                    }
                }

                for u in 0..nw {
                    if locked[u] {
                        op.word_pos[u] = [0.0; 3];
                        continue;
                    }
                    for k in 0..3 {
                        g_wp[u][k] *= inv_n;
                    }
                    let nu = norm3(&op.word_pos[u]);
                    if nu > 1e-4 {
                        for k in 0..3 {
                            g_wp[u][k] += l1_w * op.word_pos[u][k] / nu;
                        }
                    }
                    let g = clip3(g_wp[u], 4.0);
                    for k in 0..3 {
                        op.word_pos[u][k] -= lr * g[k];
                    }
                    op.word_pos[u] = clip3(op.word_pos[u], 2.2);
                }
                for ci in 0..nt {
                    for k in 0..3 {
                        g_tp[ci][k] *= inv_n;
                    }
                    let g = clip3(g_tp[ci], 4.0);
                    for k in 0..3 {
                        op.target_pos[ci][k] -= lr * g[k];
                    }
                    op.target_pos[ci] = clip3(op.target_pos[ci], 3.5);
                }
                let update_mat = |w: &mut [[f64; 3]; 3], g: &[[f64; 3]; 3]| {
                    for r in 0..3 {
                        for c in 0..3 {
                            let g_sc = g[r][c] * inv_n + 0.015 * w[r][c];
                            w[r][c] -= lr * g_sc.clamp(-4.0, 4.0);
                        }
                    }
                    clip_mat3(w, 1.8);
                };
                update_mat(&mut op.w_q1, &g_wq1);
                update_mat(&mut op.w_k1, &g_wk1);
                update_mat(&mut op.w_v1, &g_wv1);
                update_mat(&mut op.w_q2, &g_wq2);
                update_mat(&mut op.w_k2, &g_wk2);
                update_mat(&mut op.w_v2, &g_wv2);
            }
        };

        let eval_f1 = |op: &Self| -> f64 {
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_ = 0usize;
            for (active_ids, mask) in &encoded {
                let s2 = op.forward_state_ids(active_ids);
                for ci in 0..nt {
                    let pred = dist3(&s2, &op.target_pos[ci]) < op.action_radius;
                    match (pred, mask[ci]) {
                        (true, true) => tp += 1,
                        (true, false) => fp += 1,
                        (false, true) => fn_ += 1,
                        (false, false) => {}
                    }
                }
            }
            if 2 * tp + fp + fn_ > 0 {
                (2 * tp) as f64 / (2 * tp + fp + fn_) as f64
            } else {
                0.0
            }
        };

        run_phase(&mut op, &locked_zero, 380, 0.14, 0.015);
        let base_f1 = eval_f1(&op);
        let mut order: Vec<usize> = (0..nw).collect();
        order.sort_by(|&a, &b| norm3(&op.word_pos[a]).total_cmp(&norm3(&op.word_pos[b])));
        for u in order {
            let backup = op.word_pos[u];
            op.word_pos[u] = [0.0; 3];
            let f1_without = eval_f1(&op);
            if f1_without + 0.002 >= base_f1 {
                locked_zero[u] = true;
            } else {
                op.word_pos[u] = backup;
            }
        }
        run_phase(&mut op, &locked_zero, 200, 0.09, 0.004);
        op.train_f1 = eval_f1(&op);
        Some(op)
    }
}

/// 按需生长的多头 3×3 动态 Q/K 算子组（起步永远 1 对 Q/K；仅当单头留有残余误差时，
/// 自动按后果互斥图发现正交因果轴并横向长出第 2~4 对独立 3×3 Q/K 头，绝不做多头求平均！）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct LocalQkOperator3D {
    pub heads: Vec<QkHead3D>,
    pub target_rooms: Vec<usize>,
    pub terminal_stars: FxHashSet<String>,
    pub train_f1: f64,
}

/// 主动找关系（通道 2：B1「已知推未知」潜伏角色同构桥）：
/// 当未直接进入局部 Q/K 算子的候选词 `source_word`（如「提拔」）与既有活跃因果算子 `target_word`（如「任命」）
/// 在其他独立 `Mixed` 因果房里共同驱动同一汇聚后果（如 `@R(职级提高了)`）、具有一致的 `SE(3)` 角色向量与相对句位，
/// 且无任何反义/互斥 V-冲突后果时，由 B1 跨列交叉自动发现此潜伏角色同构桥（绝不硬编码同义词表！）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct B1LatentRoleBridge {
    pub source_word: String,
    pub target_word: String,
    pub shared_outcome_rooms: Vec<usize>,
    pub role_cosine: f64,
    pub score: f64,
}

impl LocalQkOperator3D {
    pub fn head_count(&self) -> usize {
        self.heads.len()
    }

    /// 返回经留一「去成分找不同」剪枝后仍在本多头 Q/K 算子里真实起作用的非 `R_0` 因果算子词。
    pub fn active_operator_words(&self, r0_vocab: &FxHashSet<String>) -> Vec<String> {
        let mut out = Vec::new();
        for head in &self.heads {
            for (idx, w) in head.word_names.iter().enumerate() {
                if !r0_vocab.contains(w)
                    && norm3(&head.word_pos[idx]) > 0.12
                    && !out.contains(w)
                {
                    out.push(w.clone());
                }
            }
        }
        out
    }

    /// 跨多头独立推演并汇聚全部落入各自作用半径 `r` 内的真后果（零跨头平均稀释、零硬编码）。
    pub fn query_dynamic(
        &self,
        tokens: &[String],
        r0_vocab: &FxHashSet<String>,
    ) -> Option<([f64; 3], Vec<(usize, f64, f64)>)> {
        self.query_dynamic_with_bridges(tokens, r0_vocab, &[])
            .map(|(s2, hits, _)| (s2, hits))
    }

    /// 带 B1 潜伏角色同构桥的多头 3×3 动态 Q/K 推演（零改写原头权重，仅在推理态将已验证同构词投影到目标算子坐标）：
    /// 若 `tokens` 中某陌生谓词 `u`（如「提拔」）有 B1 自动发现的潜伏同构桥 `u -> v`（如 `提拔 -> 任命`），
    /// 则在临时工作态中将其借位投向 `v` 参与 3×3 Q/K 挪动，并返回实际触发的桥清单记入 `DescentTrace`！
    pub fn query_dynamic_with_bridges(
        &self,
        tokens: &[String],
        r0_vocab: &FxHashSet<String>,
        bridges: &[B1LatentRoleBridge],
    ) -> Option<([f64; 3], Vec<(usize, f64, f64)>, Vec<(String, String, f64)>)> {
        if tokens.len() < 2 {
            return None;
        }
        let last_tok = tokens.last()?;
        let matched_terminal = self.terminal_stars.iter().find(|ts| {
            last_tok == *ts || (ts.chars().count() >= 2 && last_tok.ends_with(ts.as_str()))
        })?;
        let mut eff_tokens: Vec<String> = tokens.to_vec();
        if last_tok != matched_terminal {
            eff_tokens.push(matched_terminal.clone());
        }
        let mut fired_bridges: Vec<(String, String, f64)> = Vec::new();
        if !bridges.is_empty() {
            let is_known_in_head = |w: &str| -> bool {
                self.heads.iter().any(|h| {
                    h.word_id
                        .get(w)
                        .map(|&id| norm3(&h.word_pos[id]) > 0.05)
                        .unwrap_or(false)
                })
            };
            // 收集单词与未入头的相邻双词拼接候选（防未见上下文把低频复合谓词拆成单字如 ["提","拔"]）
            let mut query_cands: Vec<String> = Vec::with_capacity(tokens.len() * 2);
            for i in 0..tokens.len() {
                if !is_known_in_head(&tokens[i]) {
                    query_cands.push(tokens[i].clone());
                    if i + 1 < tokens.len() && !is_known_in_head(&tokens[i + 1]) {
                        let merged2 = format!("{}{}", tokens[i], tokens[i + 1]);
                        if !is_known_in_head(&merged2) {
                            query_cands.push(merged2);
                        }
                    }
                }
            }
            for cand in &query_cands {
                if let Some(br) = bridges
                    .iter()
                    .filter(|b| {
                        &b.source_word == cand
                            && self.heads.iter().any(|h| {
                                h.word_id
                                    .get(&b.target_word)
                                    .map(|&id| norm3(&h.word_pos[id]) > 0.12)
                                    .unwrap_or(false)
                            })
                    })
                    .max_by(|a, b| a.score.total_cmp(&b.score))
                {
                    if !eff_tokens.contains(&br.target_word) {
                        eff_tokens.push(br.target_word.clone());
                        fired_bridges.push((
                            br.source_word.clone(),
                            br.target_word.clone(),
                            br.role_cosine,
                        ));
                    }
                }
            }
        }
        let mut best_s2 = [0.0; 3];
        let mut best_act = -1.0f64;
        let mut merged: FxHashMap<usize, (f64, f64)> = FxHashMap::default();
        for head in &self.heads {
            if let Some((s2, hits)) = head.query_head(&eff_tokens, r0_vocab) {
                for (cid, act, dist) in hits {
                    if act > best_act {
                        best_act = act;
                        best_s2 = s2;
                    }
                    let replace = merged
                        .get(&cid)
                        .map(|&(old_a, _)| act > old_a)
                        .unwrap_or(true);
                    if replace {
                        merged.insert(cid, (act, dist));
                    }
                }
            }
        }
        if merged.is_empty() {
            return None;
        }
        let mut out: Vec<(usize, f64, f64)> = merged
            .into_iter()
            .map(|(cid, (a, d))| (cid, a, d))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some((best_s2, out, fired_bridges))
    }

    /// 端到端按需生长训练：先试 1 对 3×3 Q/K；若 `f1 < 0.995` 则自动检测后果互斥正交轴并长出独立多头 3×3 Q/K！
    pub fn fit_from_examples(
        examples: &[(Vec<String>, Vec<usize>)],
        target_rooms: Vec<usize>,
        seed: u64,
    ) -> Option<Self> {
        if examples.len() < 6 || target_rooms.len() < 2 {
            return None;
        }
        let mut terminal_stars: FxHashSet<String> = FxHashSet::default();
        for (prem, _) in examples {
            if let Some(last) = prem.last() {
                terminal_stars.insert(last.clone());
            }
        }

        // 1. 先试单对 3×3 Q/K（简单关系房绝不浪费多余头！）
        let head0 = QkHead3D::fit_single_head(examples, target_rooms.clone(), seed)?;
        let mut best_heads = vec![head0.clone()];
        let mut best_f1 = head0.train_f1;

        // 2. 若单对 Q/K 仍留有残余误差（f1 < 0.995），从训练样本共现图自动发现互斥正交因果轴（如「仪式轴」vs「名册轴」）并按需生长独立 3×3 Q/K 头！
        if best_f1 < 0.995 && target_rooms.len() >= 4 {
            let nt = target_rooms.len();
            let mut t_idx: FxHashMap<usize, usize> = FxHashMap::default();
            for (i, &rid) in target_rooms.iter().enumerate() {
                t_idx.insert(rid, i);
            }
            let mut cooccur = vec![vec![0usize; nt]; nt];
            for (_, cons) in examples {
                let idxs: Vec<usize> = cons
                    .iter()
                    .filter_map(|c| t_idx.get(c).copied())
                    .collect();
                for &a in &idxs {
                    for &b in &idxs {
                        cooccur[a][b] += 1;
                    }
                }
            }
            // 按互斥边（cooccur[a][b] == 0）贪心切分极大互斥团（每个团 = 1 条独立正交因果轴）
            let mut unassigned: Vec<usize> = (0..nt).collect();
            let mut cliques: Vec<Vec<usize>> = Vec::new();
            while !unassigned.is_empty() && cliques.len() < 4 {
                // 选当前在剩余节点中互斥度最高的点作种子
                let seed_node = *unassigned
                    .iter()
                    .max_by_key(|&&u| {
                        unassigned
                            .iter()
                            .filter(|&&v| v != u && cooccur[u][v] == 0)
                            .count()
                    })
                    .unwrap();
                let mut clique = vec![seed_node];
                for &v in &unassigned {
                    if v != seed_node && clique.iter().all(|&c| cooccur[c][v] == 0) {
                        clique.push(v);
                    }
                }
                unassigned.retain(|u| !clique.contains(u));
                cliques.push(clique);
            }
            // 仅当真正拆出 >= 2 条各含 >= 2 目标的正交互斥轴时，分别独立长出 3×3 Q/K 头
            if cliques.len() >= 2 && cliques.iter().all(|c| c.len() >= 2) {
                let mut grown_heads = Vec::new();
                for (hi, clq) in cliques.iter().enumerate() {
                    let sub_targets: Vec<usize> = clq.iter().map(|&i| target_rooms[i]).collect();
                    let hseed = seed.wrapping_add((hi as u64 + 1) * 313);
                    if let Some(h) = QkHead3D::fit_single_head(examples, sub_targets, hseed) {
                        grown_heads.push(h);
                    }
                }
                if grown_heads.len() == cliques.len() {
                    // 核算多头联合 F1（零平均，各头独立产出各自轴的命中集合）
                    let mut tp = 0usize;
                    let mut fp = 0usize;
                    let mut fn_ = 0usize;
                    for (prem, cons) in examples {
                        let mut pred_set: FxHashSet<usize> = FxHashSet::default();
                        for h in &grown_heads {
                            let mut aids = Vec::new();
                            let mut seen = FxHashSet::default();
                            for w in prem {
                                if let Some(&id) = h.word_id.get(w) {
                                    if seen.insert(id) && norm3(&h.word_pos[id]) > 0.05 {
                                        aids.push(id);
                                    }
                                }
                            }
                            if !aids.is_empty() {
                                let s2 = h.forward_state_ids(&aids);
                                for (ci, &crid) in h.target_rooms.iter().enumerate() {
                                    if dist3(&s2, &h.target_pos[ci]) < h.action_radius {
                                        pred_set.insert(crid);
                                    }
                                }
                            }
                        }
                        let true_set: FxHashSet<usize> = cons
                            .iter()
                            .copied()
                            .filter(|c| t_idx.contains_key(c))
                            .collect();
                        for &tr in &target_rooms {
                            match (pred_set.contains(&tr), true_set.contains(&tr)) {
                                (true, true) => tp += 1,
                                (true, false) => fp += 1,
                                (false, true) => fn_ += 1,
                                (false, false) => {}
                            }
                        }
                    }
                    let multi_f1 = if 2 * tp + fp + fn_ > 0 {
                        (2 * tp) as f64 / (2 * tp + fp + fn_) as f64
                    } else {
                        0.0
                    };
                    if multi_f1 > best_f1 {
                        best_f1 = multi_f1;
                        best_heads = grown_heads;
                    }
                }
            }
        }

        if best_f1 >= 0.85 {
            Some(Self {
                heads: best_heads,
                target_rooms,
                terminal_stars,
                train_f1: best_f1,
            })
        } else {
            None
        }
    }
}

/// 一条多子句因果故事记录（`Setup，Action -> Outcome`），供上层跨领域原理星座无监督结晶使用（严格零标签！）。
#[derive(Debug, Clone)]
pub struct CrossDomainStoryRecord {
    pub setup_raw: String,
    pub action_raw: String,
    pub outcome_raw: String,
    pub outcome_room_id: usize,
}

/// 无监督结晶出的跨领域原理星团（至少含 `>= 2` 篇不同场景故事，严格零人工分类标签）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PrincipleConstellation3D {
    pub constellation_id: usize,
    pub story_indices: Vec<usize>,
    pub outcome_rooms: Vec<usize>,
    /// 经「去成分找不同」提纯的星团共有结果结构原子（在星团内 `>= 2` 篇故事结果中共同出现）
    pub shared_outcome_atoms: Vec<String>,
}

/// 跨领域结构类比推理命中结果（附 3D 工作点位移、局部半径距离与多故事共识支持数）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CrossDomainAnalogyHit {
    pub constellation_id: usize,
    pub best_story_idx: usize,
    pub best_outcome_room_id: usize,
    pub best_outcome_raw: String,
    pub member_outcome_rooms: Vec<usize>,
    pub shared_outcome_atoms: Vec<String>,
    pub working_pos_3d: [f64; 3],
    pub distance: f64,
    pub activation: f64,
    pub support_count: usize,
}

/// 单个正四面体 3D 动态 `3×3` Q/K 类比头（每头最多承载 4 个原理星团置于半径 `R = 2.0` 的正四面体顶点，
/// 顶点两两间距 `3.266 >> r = 1.25`，真空原点距每顶点 `2.0 > r = 1.25`，头外故事全拉回真空原点，
/// 严格零 Softmax、零跨头平均、仅 6 块 `3×3` 矩阵 = 54 浮点！）。
#[derive(Debug, Clone)]
pub struct CrossDomainQkHead3D {
    pub constellation_ids: Vec<usize>,
    pub target_pos: Vec<[f64; 3]>,
    pub atom_vec: Vec<[f64; 3]>,
    pub w_q1: [[f64; 3]; 3],
    pub w_k1: [[f64; 3]; 3],
    pub w_v1: [[f64; 3]; 3],
    pub w_q2: [[f64; 3]; 3],
    pub w_k2: [[f64; 3]; 3],
    pub w_v2: [[f64; 3]; 3],
}

impl CrossDomainQkHead3D {
    fn eye3(s: f64) -> [[f64; 3]; 3] {
        [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]]
    }

    fn forward_with_cache(
        &self,
        feat: &[(usize, f64)],
    ) -> (
        [f64; 3],
        [f64; 3],
        [f64; 3],
        [f64; 3],
        [f64; 3],
        f64,
        f64,
        f64,
        Vec<(usize, f64, [f64; 3], [f64; 3], [f64; 3], f64, f64)>,
        [f64; 3],
        [f64; 3],
        f64,
        f64,
        f64,
        Vec<(usize, f64, [f64; 3], [f64; 3], [f64; 3], f64, f64)>,
    ) {
        let mut s0 = [0.0f64; 3];
        let mut uas: Vec<(usize, f64, [f64; 3])> = Vec::with_capacity(feat.len());
        for &(ai, w) in feat {
            let u = self.atom_vec[ai];
            let ua = [w * u[0], w * u[1], w * u[2]];
            s0[0] += ua[0];
            s0[1] += ua[1];
            s0[2] += ua[2];
            uas.push((ai, w, ua));
        }
        // Layer 1: 零 Softmax 稀疏 ReLU² 动态 3×3 Q/K 挪动工作点
        let qs0 = mat3_mul(&self.w_q1, &s0);
        let mut ds1 = [0.0f64; 3];
        let mut l1_items = Vec::with_capacity(uas.len());
        for &(ai, w, ua) in &uas {
            let ka = mat3_mul(&self.w_k1, &ua);
            let va = mat3_mul(&self.w_v1, &ua);
            let g = dot3(&qs0, &ka);
            let gp = g.max(0.0);
            let g2 = (gp * gp).min(4.0);
            if g2 > 0.0 {
                ds1[0] += g2 * va[0];
                ds1[1] += g2 * va[1];
                ds1[2] += g2 * va[2];
            }
            l1_items.push((ai, w, ua, ka, va, gp, g2));
        }
        let n1 = dot3(&ds1, &ds1).sqrt() + 1e-8;
        let t1 = (n1 / 1.5).tanh();
        let c1 = 1.5 * t1 / n1;
        let s1 = [s0[0] + ds1[0] * c1, s0[1] + ds1[1] * c1, s0[2] + ds1[2] * c1];

        // Layer 2: 二次动态 3×3 Q/K 坐标精调
        let qs1 = mat3_mul(&self.w_q2, &s1);
        let mut ds2 = [0.0f64; 3];
        let mut l2_items = Vec::with_capacity(uas.len());
        for &(ai, w, ua) in &uas {
            let ka = mat3_mul(&self.w_k2, &ua);
            let va = mat3_mul(&self.w_v2, &ua);
            let g = dot3(&qs1, &ka);
            let gp = g.max(0.0);
            let g2 = (gp * gp).min(4.0);
            if g2 > 0.0 {
                ds2[0] += g2 * va[0];
                ds2[1] += g2 * va[1];
                ds2[2] += g2 * va[2];
            }
            l2_items.push((ai, w, ua, ka, va, gp, g2));
        }
        let n2 = dot3(&ds2, &ds2).sqrt() + 1e-8;
        let t2 = (n2 / 1.5).tanh();
        let c2 = 1.5 * t2 / n2;
        let s2 = [s1[0] + ds2[0] * c2, s1[1] + ds2[1] * c2, s1[2] + ds2[2] * c2];

        (
            s0, s1, s2, qs0, ds1, n1, t1, c1, l1_items, qs1, ds2, n2, t2, c2, l2_items,
        )
    }

    pub fn forward_state(&self, feat: &[(usize, f64)]) -> [f64; 3] {
        self.forward_with_cache(feat).2
    }

    #[allow(clippy::too_many_arguments)]
    fn backprop_layer(
        g_out: &[f64; 3],
        s_prev: &[f64; 3],
        ds: &[f64; 3],
        n: f64,
        t: f64,
        c: f64,
        qs: &[f64; 3],
        items: &[(usize, f64, [f64; 3], [f64; 3], [f64; 3], f64, f64)],
        w_q: &[[f64; 3]; 3],
        w_k: &[[f64; 3]; 3],
        w_v: &[[f64; 3]; 3],
        g_q: &mut [[f64; 3]; 3],
        g_k: &mut [[f64; 3]; 3],
        g_v: &mut [[f64; 3]; 3],
        g_u: &mut [[f64; 3]],
    ) -> [f64; 3] {
        let mut g_prev = *g_out;
        let dt = 1.0 - t * t;
        let dot_gd = dot3(g_out, ds);
        let dc_dn = (dt - c) / n;
        let g_ds = [
            c * g_out[0] + (dc_dn * dot_gd / n) * ds[0],
            c * g_out[1] + (dc_dn * dot_gd / n) * ds[1],
            c * g_out[2] + (dc_dn * dot_gd / n) * ds[2],
        ];
        let mut g_qs = [0.0f64; 3];
        for &(ai, w, ua, ka, va, gp, g2) in items {
            if g2 <= 0.0 {
                continue;
            }
            let g_va = [g2 * g_ds[0], g2 * g_ds[1], g2 * g_ds[2]];
            for r in 0..3 {
                for cc in 0..3 {
                    g_v[r][cc] += g_va[r] * ua[cc];
                }
            }
            let mut g_ua = mat3_t_mul(w_v, &g_va);
            if gp * gp < 4.0 {
                let g_g2 = dot3(&g_ds, &va);
                let g_g = 2.0 * gp * g_g2;
                g_qs[0] += g_g * ka[0];
                g_qs[1] += g_g * ka[1];
                g_qs[2] += g_g * ka[2];
                let g_ka = [g_g * qs[0], g_g * qs[1], g_g * qs[2]];
                for r in 0..3 {
                    for cc in 0..3 {
                        g_k[r][cc] += g_ka[r] * ua[cc];
                    }
                }
                let g_ua_k = mat3_t_mul(w_k, &g_ka);
                g_ua[0] += g_ua_k[0];
                g_ua[1] += g_ua_k[1];
                g_ua[2] += g_ua_k[2];
            }
            g_u[ai][0] += w * g_ua[0];
            g_u[ai][1] += w * g_ua[1];
            g_u[ai][2] += w * g_ua[2];
        }
        for r in 0..3 {
            for cc in 0..3 {
                g_q[r][cc] += g_qs[r] * s_prev[cc];
            }
        }
        let g_prev_q = mat3_t_mul(w_q, &g_qs);
        g_prev[0] += g_prev_q[0];
        g_prev[1] += g_prev_q[1];
        g_prev[2] += g_prev_q[2];
        g_prev
    }
}

/// 零件 2×5（上层跨领域结构类比星系）：
/// 1. 严格无监督（零人工原理/领域标签、零停用词表）对多子句因果故事做「开放单字/双字结构原子 + 尺度不变 R₀ 过滤 + 行动/结果联合一致结晶」；
/// 2. 自动按需横向生长正四面体多头 2 层 `3×3` 动态 Q/K 头（每头 `<= 4` 个原理星团，零跨头平均、零 Softmax）；
/// 3. 推理期动态把未见领域前提的工作坐标点挪进对应跨领域原理星团作用半径内（且要求 `>= 2` 篇训练故事形成跨场景共识支持），
///    陌生短句与无关盲考落入原点真空严格 `0.0` 断路拒答！
#[derive(Debug, Clone)]
pub struct CrossDomainPrincipleGalaxy3D {
    pub stories: Vec<CrossDomainStoryRecord>,
    pub constellations: Vec<PrincipleConstellation3D>,
    pub atom_id: FxHashMap<String, usize>,
    pub atom_stories: Vec<Vec<usize>>,
    pub heads: Vec<CrossDomainQkHead3D>,
    pub action_radius: f64,
}

impl CrossDomainPrincipleGalaxy3D {
    fn extract_hanzi_atoms(text: &str) -> FxHashSet<String> {
        let chars: Vec<char> = text
            .chars()
            .filter(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c))
            .collect();
        let mut out: FxHashSet<String> = FxHashSet::default();
        for i in 0..chars.len() {
            out.insert(chars[i].to_string());
            if i + 1 < chars.len() {
                let mut bi = String::with_capacity(6);
                bi.push(chars[i]);
                bi.push(chars[i + 1]);
                out.insert(bi);
            }
        }
        out
    }

    fn atom_weight(atom: &str, df: usize) -> f64 {
        let base = if atom.chars().count() >= 2 { 2.2 } else { 0.70 };
        if df <= 4 {
            base
        } else {
            base * (4.0 / df as f64)
        }
    }

    fn split_query_phases(raw_query: &str) -> (String, String) {
        let parts: Vec<&str> = raw_query
            .split(|c| c == '，' || c == '。')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() >= 2 {
            (parts[0].to_string(), parts[1..].concat())
        } else {
            (String::new(), raw_query.to_string())
        }
    }

    fn encode_phase_atoms(
        &self,
        setup: &str,
        action: &str,
    ) -> Vec<(usize, f64)> {
        let qa0 = Self::extract_hanzi_atoms(setup);
        let qa1 = Self::extract_hanzi_atoms(action);
        let mut wmap: FxHashMap<usize, f64> = FxHashMap::default();
        for a in &qa0 {
            if let Some(&ai) = self.atom_id.get(a) {
                let w = if a.chars().count() >= 2 { 1.6 } else { 0.7 };
                let ent = wmap.entry(ai).or_insert(0.0);
                if w > *ent {
                    *ent = w;
                }
            }
        }
        for a in &qa1 {
            if let Some(&ai) = self.atom_id.get(a) {
                let w = 1.2 * if a.chars().count() >= 2 { 1.6 } else { 0.7 };
                let ent = wmap.entry(ai).or_insert(0.0);
                if w > *ent {
                    *ent = w;
                }
            }
        }
        let mut out: Vec<(usize, f64)> = wmap.into_iter().collect();
        out.sort_unstable_by_key(|x| x.0);
        out
    }

    /// 严格无监督结晶跨领域原理星团 + 按需生长正四面体多头 2 层 `3×3` 动态 Q/K 算子。
    pub fn fit_unsupervised(
        stories: Vec<CrossDomainStoryRecord>,
        seed: u64,
    ) -> Option<Self> {
        let m = stories.len();
        if m < 6 {
            return None;
        }
        let mut parsed: Vec<(FxHashSet<String>, FxHashSet<String>, FxHashSet<String>)> =
            Vec::with_capacity(m);
        let mut df_prem: FxHashMap<String, usize> = FxHashMap::default();
        let mut df_out: FxHashMap<String, usize> = FxHashMap::default();

        for st in &stories {
            let a0 = Self::extract_hanzi_atoms(&st.setup_raw);
            let a1 = Self::extract_hanzi_atoms(&st.action_raw);
            let ao = Self::extract_hanzi_atoms(&st.outcome_raw);
            let mut prem_union = a0.clone();
            prem_union.extend(a1.iter().cloned());
            for a in &prem_union {
                *df_prem.entry(a.clone()).or_insert(0) += 1;
            }
            for a in &ao {
                *df_out.entry(a.clone()).or_insert(0) += 1;
            }
            parsed.push((a0, a1, ao));
        }

        // 尺度不变 R_0 海绵上限（出现超过 25% 故事的通用高频字/双字自动静默，零硬编码停用词！）
        let max_df = (m / 4).max(2);

        // 1. 无监督 2 跳结果相容余弦（自动捕捉「大胜↔大升↔成功」与「溃败↔失败↔崩盘」的因果结局一致性）
        let mut w_out = vec![vec![0.0f64; m]; m];
        for i in 0..m {
            for j in (i + 1)..m {
                let mut w = 0.0f64;
                for a in &parsed[i].2 {
                    if parsed[j].2.contains(a) {
                        let d = df_out.get(a).copied().unwrap_or(0);
                        if d >= 2 && d <= max_df {
                            w += Self::atom_weight(a, d);
                        }
                    }
                }
                w_out[i][j] = w;
                w_out[j][i] = w;
            }
        }
        let mut out_vec = vec![vec![0.0f64; m]; m];
        for i in 0..m {
            let mut v = w_out[i].clone();
            let row_max = v.iter().copied().fold(0.0f64, f64::max);
            v[i] = if row_max > 0.0 { row_max * 1.1 } else { 1.0 };
            let mut v2 = vec![0.0f64; m];
            for j in 0..m {
                let mut hop2 = 0.0f64;
                for k in 0..m {
                    hop2 += v[k] * w_out[k][j];
                }
                v2[j] = v[j] + 0.30 * hop2;
            }
            let n = v2.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-8);
            for x in &mut v2 {
                *x /= n;
            }
            out_vec[i] = v2;
        }
        let out_cos = |i: usize, j: usize| -> f64 {
            out_vec[i]
                .iter()
                .zip(out_vec[j].iter())
                .map(|(a, b)| a * b)
                .sum()
        };

        // 2. 行动-情境-结果联合因果亲和度（严格零人工标签！）
        let mut w_aff = vec![vec![0.0f64; m]; m];
        for i in 0..m {
            let (a0i, a1i, _) = &parsed[i];
            for j in (i + 1)..m {
                let (a0j, a1j, _) = &parsed[j];
                let mut s_act = 0.0f64;
                for a in a1i {
                    if a1j.contains(a) {
                        let d = df_prem.get(a).copied().unwrap_or(0);
                        if d >= 2 && d <= max_df {
                            s_act += Self::atom_weight(a, d);
                        }
                    }
                }
                let mut s_set = 0.0f64;
                for a in a0i {
                    if a0j.contains(a) {
                        let d = df_prem.get(a).copied().unwrap_or(0);
                        if d >= 2 && d <= max_df {
                            s_set += Self::atom_weight(a, d);
                        }
                    }
                }
                let mut s_crs = 0.0f64;
                for a in a0i {
                    if a1j.contains(a) && !(a0j.contains(a) || (a1i.contains(a) && a1j.contains(a)))
                    {
                        let d = df_prem.get(a).copied().unwrap_or(0);
                        if d >= 2 && d <= max_df {
                            s_crs += 0.8 * Self::atom_weight(a, d);
                        }
                    }
                }
                for a in a1i {
                    if a0j.contains(a) && !(a0i.contains(a) && a0j.contains(a)) && !a1j.contains(a)
                    {
                        let d = df_prem.get(a).copied().unwrap_or(0);
                        if d >= 2 && d <= max_df {
                            s_crs += 0.8 * Self::atom_weight(a, d);
                        }
                    }
                }
                let oc = out_cos(i, j);
                let val = (1.35 * s_act + 1.05 * s_set + s_crs) * (0.20 + 1.5 * oc)
                    + 0.35 * w_out[i][j];
                w_aff[i][j] = val;
                w_aff[j][i] = val;
            }
        }

        // 3. 无监督结晶原理星团（要求星团内故事结果相容，避免 V 冲突混装）
        let mut clusters: Vec<Vec<usize>> = (0..m).map(|i| vec![i]).collect();
        loop {
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_sc = 0.0f64;
            for a in 0..clusters.len() {
                for b in (a + 1)..clusters.len() {
                    if clusters[a].len() + clusters[b].len() > 5 {
                        continue;
                    }
                    let mut sum_l = 0.0f64;
                    let mut min_oc = 1.0f64;
                    let mut cnt = 0usize;
                    for &i in &clusters[a] {
                        for &j in &clusters[b] {
                            sum_l += w_aff[i][j];
                            let oc = out_cos(i, j);
                            if oc < min_oc {
                                min_oc = oc;
                            }
                            cnt += 1;
                        }
                    }
                    let avg_l = sum_l / cnt.max(1) as f64;
                    let sc = avg_l * (0.55 + 0.45 * min_oc);
                    if sc > best_sc {
                        best_sc = sc;
                        best_pair = Some((a, b));
                    }
                }
            }
            if best_sc < 1.35 {
                break;
            }
            if let Some((a, b)) = best_pair {
                let mut cb = clusters.remove(b);
                clusters[a].append(&mut cb);
            } else {
                break;
            }
        }

        let mut multi: Vec<Vec<usize>> = clusters
            .iter()
            .filter(|c| c.len() >= 2)
            .cloned()
            .collect();
        let singles: Vec<usize> = clusters
            .iter()
            .filter(|c| c.len() == 1)
            .map(|c| c[0])
            .collect();
        if multi.len() < 2 {
            return None;
        }
        for si in singles {
            let mut best_ci = None;
            let mut best_s = 0.0f64;
            for (ci, cl) in multi.iter().enumerate() {
                if cl.len() >= 5 {
                    continue;
                }
                let s: f64 = cl.iter().map(|&j| w_aff[si][j]).sum::<f64>() / cl.len() as f64;
                if s > best_s {
                    best_s = s;
                    best_ci = Some(ci);
                }
            }
            if let Some(ci) = best_ci {
                if best_s >= 0.85 {
                    multi[ci].push(si);
                }
            }
        }

        // 组装 PrincipleConstellation3D 并提取每个星团的共有结果结构原子
        let mut constellations = Vec::with_capacity(multi.len());
        for (cid, cl) in multi.iter().enumerate() {
            let mut oc_df: FxHashMap<String, usize> = FxHashMap::default();
            let mut outcome_rooms = Vec::with_capacity(cl.len());
            for &si in cl {
                outcome_rooms.push(stories[si].outcome_room_id);
                for a in &parsed[si].2 {
                    if df_out.get(a).copied().unwrap_or(0) <= max_df {
                        *oc_df.entry(a.clone()).or_insert(0) += 1;
                    }
                }
            }
            let mut shared_out: Vec<(usize, usize, String)> = oc_df
                .into_iter()
                .filter(|(_, c)| *c >= 2)
                .map(|(a, c)| (a.chars().count(), c, a))
                .collect();
            shared_out.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
            let shared_outcome_atoms = shared_out.into_iter().take(6).map(|x| x.2).collect();
            constellations.push(PrincipleConstellation3D {
                constellation_id: cid,
                story_indices: cl.clone(),
                outcome_rooms,
                shared_outcome_atoms,
            });
        }

        // 4. 构建跨领域前提原子词表（1 <= df_prem <= max_df）
        let mut atoms: Vec<String> = df_prem
            .iter()
            .filter(|(_, &d)| d >= 1 && d <= max_df)
            .map(|(a, _)| a.clone())
            .collect();
        atoms.sort();
        let mut atom_id: FxHashMap<String, usize> = FxHashMap::default();
        for (idx, a) in atoms.iter().enumerate() {
            atom_id.insert(a.clone(), idx);
        }
        let v_cnt = atoms.len();
        let mut atom_stories: Vec<Vec<usize>> = vec![Vec::new(); v_cnt];
        for i in 0..m {
            let mut seen_a: FxHashSet<usize> = FxHashSet::default();
            for a in parsed[i].0.iter().chain(parsed[i].1.iter()) {
                if let Some(&ai) = atom_id.get(a) {
                    if seen_a.insert(ai) {
                        atom_stories[ai].push(i);
                    }
                }
            }
        }

        let mut galaxy = Self {
            stories,
            constellations,
            atom_id,
            atom_stories,
            heads: Vec::new(),
            action_radius: 1.25,
        };

        // 预编码全部训练故事的相位加权特征
        let tr_feats: Vec<Vec<(usize, f64)>> = galaxy
            .stories
            .iter()
            .map(|st| galaxy.encode_phase_atoms(&st.setup_raw, &st.action_raw))
            .collect();

        // 5. 按需横向生长正四面体多头 2 层 3×3 动态 Q/K 头（每头 <= 4 星团，顶点距原点 2.0、两两相距 3.266！）
        const TETRA: [[f64; 3]; 4] = [
            [1.1547005383792515, 1.1547005383792515, 1.1547005383792515],
            [1.1547005383792515, -1.1547005383792515, -1.1547005383792515],
            [-1.1547005383792515, 1.1547005383792515, -1.1547005383792515],
            [-1.1547005383792515, -1.1547005383792515, 1.1547005383792515],
        ];
        let n_const = galaxy.constellations.len();
        let mut heads = Vec::new();
        let mut start = 0usize;
        while start < n_const {
            let end = (start + 4).min(n_const);
            let h_cids: Vec<usize> = (start..end).collect();
            let target_pos: Vec<[f64; 3]> = (0..h_cids.len()).map(|k| TETRA[k]).collect();
            let mut story_target: FxHashMap<usize, (usize, [f64; 3])> = FxHashMap::default();
            for (k, &cid) in h_cids.iter().enumerate() {
                for &si in &galaxy.constellations[cid].story_indices {
                    story_target.insert(si, (cid, target_pos[k]));
                }
            }

            let mut atom_vec = vec![[0.0f64; 3]; v_cnt];
            for ai in 0..v_cnt {
                let mut cnt = 0usize;
                let mut acc = [0.0f64; 3];
                for &si in &galaxy.atom_stories[ai] {
                    if let Some(&(_, tpos)) = story_target.get(&si) {
                        acc[0] += tpos[0];
                        acc[1] += tpos[1];
                        acc[2] += tpos[2];
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let tot = galaxy.atom_stories[ai].len().max(1) as f64;
                    let sc = 0.25 * (cnt as f64 / tot) / (cnt as f64);
                    atom_vec[ai] = [acc[0] * sc, acc[1] * sc, acc[2] * sc];
                }
            }

            let mut head = CrossDomainQkHead3D {
                constellation_ids: h_cids.clone(),
                target_pos: target_pos.clone(),
                atom_vec,
                w_q1: CrossDomainQkHead3D::eye3(0.55),
                w_k1: CrossDomainQkHead3D::eye3(0.55),
                w_v1: CrossDomainQkHead3D::eye3(0.45),
                w_q2: CrossDomainQkHead3D::eye3(0.55),
                w_k2: CrossDomainQkHead3D::eye3(0.55),
                w_v2: CrossDomainQkHead3D::eye3(0.45),
            };

            let mut rng = Rng::new(seed.wrapping_add((start as u64 + 1) * 37));
            let lr_u = 0.10f64;
            let lr_m = 0.015f64;
            let inv = 1.0 / (m as f64 * 1.8);
            for _ep in 0..380 {
                let mut g_u = vec![[0.0f64; 3]; v_cnt];
                let mut g_q1 = [[0.0f64; 3]; 3];
                let mut g_k1 = [[0.0f64; 3]; 3];
                let mut g_v1 = [[0.0f64; 3]; 3];
                let mut g_q2 = [[0.0f64; 3]; 3];
                let mut g_k2 = [[0.0f64; 3]; 3];
                let mut g_v2 = [[0.0f64; 3]; 3];

                for i in 0..m {
                    let feat_full = &tr_feats[i];
                    let views: Vec<Vec<(usize, f64)>> = if story_target.contains_key(&i) {
                        // 稀疏跨域子采样视图（3 份低比例视图，仅保留 ~20% 原子），逼真正跨域原子独立拉动工作点到位、消除随机种子抖动！
                        let mut vs = Vec::with_capacity(3);
                        for _ in 0..3 {
                            let mut fv: Vec<(usize, f64)> = feat_full
                                .iter()
                                .copied()
                                .filter(|_| rng.uniform(0.0, 1.0) < 0.20)
                                .collect();
                            if fv.len() < 3 {
                                fv = feat_full.iter().take(4).copied().collect();
                            }
                            vs.push(fv);
                        }
                        vs
                    } else {
                        vec![feat_full.clone()]
                    };

                    for feat in &views {
                        let (
                            s0,
                            s1,
                            s2,
                            qs0,
                            ds1,
                            n1,
                            t1,
                            c1,
                            l1_items,
                            qs1,
                            ds2,
                            n2,
                            t2,
                            c2,
                            l2_items,
                        ) = head.forward_with_cache(feat);

                        let mut g_s2 = [0.0f64; 3];
                        if let Some(&(cid, tpos)) = story_target.get(&i) {
                            let dx = s2[0] - tpos[0];
                            let dy = s2[1] - tpos[1];
                            let dz = s2[2] - tpos[2];
                            let d = (dx * dx + dy * dy + dz * dz).sqrt() + 1e-8;
                            if d > 0.22 {
                                let f = 2.6 * (d - 0.22) / d;
                                g_s2[0] += f * dx;
                                g_s2[1] += f * dy;
                                g_s2[2] += f * dz;
                            }
                            for (k, &ocid) in head.constellation_ids.iter().enumerate() {
                                if ocid == cid {
                                    continue;
                                }
                                let ot = head.target_pos[k];
                                let nx = s2[0] - ot[0];
                                let ny = s2[1] - ot[1];
                                let nz = s2[2] - ot[2];
                                let dn = (nx * nx + ny * ny + nz * nz).sqrt() + 1e-8;
                                if dn < 2.25 {
                                    let f = -0.8 * (2.25 - dn) / dn;
                                    g_s2[0] += f * nx;
                                    g_s2[1] += f * ny;
                                    g_s2[2] += f * nz;
                                }
                            }
                        } else {
                            // 头外故事全压回原点真空（保证陌生/头外句绝不串台！）
                            let d = dot3(&s2, &s2).sqrt() + 1e-8;
                            if d > 0.40 {
                                let f = 2.0 * (d - 0.40) / d;
                                g_s2[0] += f * s2[0];
                                g_s2[1] += f * s2[1];
                                g_s2[2] += f * s2[2];
                            }
                        }
                        if dot3(&g_s2, &g_s2) < 1e-12 {
                            continue;
                        }
                        let g_s1 = CrossDomainQkHead3D::backprop_layer(
                            &g_s2,
                            &s1,
                            &ds2,
                            n2,
                            t2,
                            c2,
                            &qs1,
                            &l2_items,
                            &head.w_q2,
                            &head.w_k2,
                            &head.w_v2,
                            &mut g_q2,
                            &mut g_k2,
                            &mut g_v2,
                            &mut g_u,
                        );
                        let g_s0 = CrossDomainQkHead3D::backprop_layer(
                            &g_s1,
                            &s0,
                            &ds1,
                            n1,
                            t1,
                            c1,
                            &qs0,
                            &l1_items,
                            &head.w_q1,
                            &head.w_k1,
                            &head.w_v1,
                            &mut g_q1,
                            &mut g_k1,
                            &mut g_v1,
                            &mut g_u,
                        );
                        for &(ai, w) in feat {
                            g_u[ai][0] += w * g_s0[0];
                            g_u[ai][1] += w * g_s0[1];
                            g_u[ai][2] += w * g_s0[2];
                        }
                    }
                }

                for ai in 0..v_cnt {
                    for k in 0..3 {
                        head.atom_vec[ai][k] = (head.atom_vec[ai][k] * 0.998
                            - lr_u * g_u[ai][k] * inv)
                            .clamp(-2.0, 2.0);
                    }
                }
                let update_mat = |m: &mut [[f64; 3]; 3], g: &[[f64; 3]; 3]| {
                    for r in 0..3 {
                        for cc in 0..3 {
                            m[r][cc] = (m[r][cc] * 0.999 - lr_m * g[r][cc] * inv).clamp(-1.5, 1.5);
                        }
                    }
                };
                update_mat(&mut head.w_q1, &g_q1);
                update_mat(&mut head.w_k1, &g_k1);
                update_mat(&mut head.w_v1, &g_v1);
                update_mat(&mut head.w_q2, &g_q2);
                update_mat(&mut head.w_k2, &g_k2);
                update_mat(&mut head.w_v2, &g_v2);
            }
            heads.push(head);
            start = end;
        }
        galaxy.heads = heads;
        Some(galaxy)
    }

    /// 跨领域结构类比查询：各正四面体 3D Q/K 头独立把工作坐标点从原点动态挪向匹配的原理星团，
    /// 须同时满足「落入局部作用半径 `d < r`」与「`>= 2` 篇不同训练故事对齐支持」，否则严格 `None` 虚空拒答！
    pub fn query_analogy(&self, raw_query: &str) -> Option<CrossDomainAnalogyHit> {
        let (q0, q1) = Self::split_query_phases(raw_query);
        let feat = self.encode_phase_atoms(&q0, &q1);
        if feat.is_empty() {
            return None;
        }
        let r = self.action_radius;
        let mut best: Option<CrossDomainAnalogyHit> = None;

        for head in &self.heads {
            let s2 = head.forward_state(&feat);
            for (k, &cid) in head.constellation_ids.iter().enumerate() {
                let tpos = head.target_pos[k];
                let d = dist3(&s2, &tpos);
                if d >= r {
                    continue;
                }
                let cl = &self.constellations[cid];
                let mut st_sup: FxHashMap<usize, f64> = FxHashMap::default();
                for &(ai, w) in &feat {
                    let al = dot3(&head.atom_vec[ai], &tpos);
                    if al > 0.08 {
                        for &si in &self.atom_stories[ai] {
                            if cl.story_indices.contains(&si) {
                                *st_sup.entry(si).or_insert(0.0) += w * al;
                            }
                        }
                    }
                }
                let support_count = st_sup.values().filter(|&&v| v >= 0.35).count();
                if support_count < 2 {
                    continue;
                }
                let (&best_si, _) = st_sup
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))?;
                let act = (r - d) * (r - d);
                let replace = best
                    .as_ref()
                    .map(|b| d < b.distance)
                    .unwrap_or(true);
                if replace {
                    best = Some(CrossDomainAnalogyHit {
                        constellation_id: cid,
                        best_story_idx: best_si,
                        best_outcome_room_id: self.stories[best_si].outcome_room_id,
                        best_outcome_raw: self.stories[best_si].outcome_raw.clone(),
                        member_outcome_rooms: cl.outcome_rooms.clone(),
                        shared_outcome_atoms: cl.shared_outcome_atoms.clone(),
                        working_pos_3d: s2,
                        distance: d,
                        activation: act,
                        support_count,
                    });
                }
            }
        }
        best
    }

    /// 检验海马体新造出的跨领域结局句中，哪些新填入的词属于「旧训练领域独有串台实体」（纯统计 `df == 1` 且未出现在新领域前提里，零硬编码词表！）。
    pub fn detect_foreign_domain_tokens(
        &self,
        draft_tokens: &[String],
        raw_query: &str,
        constellation_id: usize,
    ) -> Vec<String> {
        let Some(cl) = self.constellations.get(constellation_id) else {
            return Vec::new();
        };
        let q_atoms = Self::extract_hanzi_atoms(raw_query);
        // 统计各汉字双字/单字在全部训练故事中的文档频次，识别旧领域独有词（df == 1 且不在本星团共有结果原子里）
        let mut story_df: FxHashMap<String, usize> = FxHashMap::default();
        for st in &self.stories {
            let mut u = Self::extract_hanzi_atoms(&st.setup_raw);
            u.extend(Self::extract_hanzi_atoms(&st.action_raw));
            u.extend(Self::extract_hanzi_atoms(&st.outcome_raw));
            for a in u {
                *story_df.entry(a).or_insert(0) += 1;
            }
        }
        let shared_set: FxHashSet<&str> = cl
            .shared_outcome_atoms
            .iter()
            .map(|s| s.as_str())
            .collect();
        let mut foreign = Vec::new();
        for tok in draft_tokens {
            let t_atoms = Self::extract_hanzi_atoms(tok);
            if t_atoms.is_empty() {
                continue;
            }
            // 若该词来自当前新领域前提，或命中星团共有跨领域结果原子，绝不判串台！
            if tok.chars().all(|c| !('\u{4e00}'..='\u{9fff}').contains(&c)) {
                continue;
            }
            if raw_query.contains(tok.as_str())
                || t_atoms.iter().any(|a| shared_set.contains(a.as_str()))
            {
                continue;
            }
            // 若该词包含任何仅出现在单一旧训练故事（df == 1）且未在新前提里出现的字/双字，判为旧领域串台词！
            let has_unique_old_domain = t_atoms.iter().any(|a| {
                !q_atoms.contains(a) && story_df.get(a).copied().unwrap_or(0) == 1
            });
            if has_unique_old_domain && !foreign.contains(tok) {
                foreign.push(tok.clone());
            }
        }
        foreign
    }

    /// 将海马体新造出的候选结局句反代入跨领域原理星团，校验其结果结构是否与激活星团 `constellation_id` 吻合且未反转极性。
    pub fn verify_outcome_constellation(&self, draft_text: &str, constellation_id: usize) -> f64 {
        let Some(cl) = self.constellations.get(constellation_id) else {
            return 0.0;
        };
        let d_atoms = Self::extract_hanzi_atoms(draft_text);
        if d_atoms.is_empty() {
            return 0.0;
        }
        // 统计全部训练故事结果的 df，用于过滤高频虚字
        let m = self.stories.len().max(1);
        let max_df = (m / 4).max(2);
        let mut df_out: FxHashMap<String, usize> = FxHashMap::default();
        let mut story_out_atoms: Vec<FxHashSet<String>> = Vec::with_capacity(m);
        for st in &self.stories {
            let ao = Self::extract_hanzi_atoms(&st.outcome_raw);
            for a in &ao {
                *df_out.entry(a.clone()).or_insert(0) += 1;
            }
            story_out_atoms.push(ao);
        }
        // 计算候选句与目标星团内故事结果 + 共有结果原子的稀疏共鸣分（零平均！）
        let mut score = 0.0f64;
        for a in &cl.shared_outcome_atoms {
            if d_atoms.contains(a) {
                score += if a.chars().count() >= 2 { 2.0 } else { 0.8 };
            }
        }
        for &si in &cl.story_indices {
            for a in &story_out_atoms[si] {
                if d_atoms.contains(a) {
                    let d = df_out.get(a).copied().unwrap_or(0);
                    if d >= 2 && d <= max_df {
                        score += if a.chars().count() >= 2 { 0.9 } else { 0.3 };
                    }
                }
            }
        }
        score
    }
}
