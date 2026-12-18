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

    /// 提炼本房恒定 3 维关系词签名（用于上层关系词与 B1 临时大矩阵对齐排座，始终保持 3 维）。
    pub fn relation_star_3d(&self) -> [f64; 3] {
        if self.vel.is_empty() {
            return [1.0, 0.0, 0.0];
        }
        // 取主偶极流向（最活跃星点出射向量之和）归一化成恒定 3 维特征向量
        let mut acc = [0.0; 3];
        for v in &self.vel {
            acc[0] += v[0];
            acc[1] += v[1];
            acc[2] += v[2];
        }
        if norm3(&acc) > 1e-6 {
            normalize3(acc)
        } else {
            normalize3(self.pos[0])
        }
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
