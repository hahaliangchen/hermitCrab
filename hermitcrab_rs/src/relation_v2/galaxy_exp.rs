//! 隔离探索实验：3D 空间坐标点（星系聚团）+ 相对连线轨迹 + 局部作用半径（零硬编码、零 Softmax、零平均、零预分房）。
//!
//! 核心假设验证（严格隔离于 `#[cfg(test)]`，不改动任何正式模块或权重）：
//! 1. 每个词在 3D 自由体积空间中仅占 **1 个坐标点** `p_w ∈ R^3` + **1 个局部出射步进向量** `v_w ∈ R^3`；
//! 2. 顺序与间距完全由星系内的**相对位移连线**表达（不记绝对词位，`SE(3)` 平移+旋转严格等变，无永久原点）：
//!    `P_t = p_{t-1} + v_{t-1} + 0.45 * Σ_{k=1..min(t-1,3)} 0.5^{k-1} (p_{t-1} - p_{t-1-k})`；
//! 3. 纯物理力学 Loss（无硬编码绝对负壁角度）：
//!    - 正例引力：`||P_t - p_{w_t}||^2` + 句内适度凝聚力（防塌缩到同一点）；
//!    - 短程局部斥力：`ReLU(r - ||P_t - p_neg||)^2`（半径 `r` 外严格 `0.0` 断路！）；
//!    - 跨题材星系斥力：非共现词对在星系隔离半径 `R_gal` 内受短程推斥，自然在 3D 体积里拉出一团团星系与漆黑虚空！
//! 4. 把 5 个完全不同题材（12 组一对一封官 + 主被动 + 物理气温 + 职场因果 + 正反改任 + 水果）全部丢进**同 1 个 3D 空间**，
//!    实测：星系自然分团比、全量召回、零跨星系串台、虚空诚实拒答与 `SE(3)` 刚体不变性。

use crate::hippocampus_v2::encoder::Rng;
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Debug, Clone)]
pub struct GalaxyConfig {
    /// 局部作用力半径 r：超出此距离严格 0.0 断路（局部泡泡，绝非半空间探照灯！）
    pub action_radius: f64,
    /// 同句相邻词最小安全距离（避免同句词塌缩重叠成同一个点）
    pub min_word_sep: f64,
    /// 不同题材非共现词之间的星系隔离半径（自然拉开一团团星系间的漆黑虚空）
    pub galaxy_sep_radius: f64,
    pub steps: usize,
    pub lr: f64,
    pub seed: u64,
}

impl Default for GalaxyConfig {
    fn default() -> Self {
        Self {
            action_radius: 1.25,
            min_word_sep: 0.70,
            galaxy_sep_radius: 4.50,
            steps: 320,
            lr: 0.045,
            seed: 31,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GalaxySpace3D {
    pub cfg: GalaxyConfig,
    rng: Rng,
    /// 每个词在 3D 体积空间中的星点坐标 `p_w ∈ R^3`
    pub pos: FxHashMap<String, [f64; 3]>,
    /// 每个词的局部出射连线步进向量 `v_w ∈ R^3`（严格平移不变、旋转等变）
    pub vel: FxHashMap<String, [f64; 3]>,
    pub sentences: Vec<Vec<String>>,
}

#[inline]
fn dist_sq(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    dist_sq(a, b).sqrt()
}

#[inline]
fn norm3(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn clip3(v: [f64; 3], max_n: f64) -> [f64; 3] {
    let n = norm3(&v);
    if n > max_n && n > 1e-12 {
        let s = max_n / n;
        [v[0] * s, v[1] * s, v[2] * s]
    } else {
        v
    }
}

impl GalaxySpace3D {
    pub fn new(cfg: GalaxyConfig) -> Self {
        let rng = Rng::new(cfg.seed);
        Self {
            cfg,
            rng,
            pos: FxHashMap::default(),
            vel: FxHashMap::default(),
            sentences: Vec::new(),
        }
    }

    fn ensure_word(&mut self, w: &str) {
        if self.pos.contains_key(w) {
            return;
        }
        let p = [
            self.rng.uniform(-2.0, 2.0),
            self.rng.uniform(-2.0, 2.0),
            self.rng.uniform(-2.0, 2.0),
        ];
        let v = [
            self.rng.uniform(-0.35, 0.35),
            self.rng.uniform(-0.35, 0.35),
            self.rng.uniform(-0.35, 0.35),
        ];
        self.pos.insert(w.to_string(), p);
        self.vel.insert(w.to_string(), v);
    }

    /// 计算前缀轨迹 `[w_0, ..., w_{t-1}]` 的下一步 3D 预测落点 `P_t ∈ R^3`。
    /// 仅依赖当前星点与相对步距连线 `(p_{t-1} - p_{t-1-k})`，严格满足 `SE(3)` 平移+旋转等变性！
    pub fn predict_landing(&self, prefix: &[String]) -> Option<[f64; 3]> {
        let len = prefix.len();
        if len == 0 {
            return None;
        }
        let last_w = &prefix[len - 1];
        let p_last = self.pos.get(last_w)?;
        let v_last = self.vel.get(last_w)?;

        let mut land = [
            p_last[0] + v_last[0],
            p_last[1] + v_last[1],
            p_last[2] + v_last[2],
        ];
        let mut decay = 0.45f64;
        let max_k = (len - 1).min(3);
        for k in 1..=max_k {
            let prev_w = &prefix[len - 1 - k];
            let p_prev = self.pos.get(prev_w)?;
            for d in 0..3 {
                land[d] += decay * (p_last[d] - p_prev[d]);
            }
            decay *= 0.5;
        }
        Some(land)
    }

    /// 局部作用半径探针：仅返回落在 `P_t` 局部作用圈 `r` 内的候选星点，圈外全员严格 `0.0` 断路！
    pub fn query_local(&self, prefix: &[String]) -> Vec<(String, f64, f64)> {
        let Some(land) = self.predict_landing(prefix) else {
            return Vec::new();
        };
        let last_tok = prefix.last().map(|s| s.as_str());
        let r = self.cfg.action_radius;
        let mut hits = Vec::new();
        for (w, pw) in &self.pos {
            if Some(w.as_str()) == last_tok {
                continue;
            }
            let d = dist(&land, pw);
            if d < r {
                let s = (r - d) * (r - d);
                hits.push((w.clone(), s, d));
            }
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hits
    }

    /// 校验一条前缀轨迹本身是否在星系连线作用圈内连贯成立（若含未知词或某一步落入虚空则拒收！）。
    pub fn trajectory_min_activation(&self, seq: &[String]) -> Option<f64> {
        if seq.len() < 2 {
            return None;
        }
        let r = self.cfg.action_radius;
        let mut min_s = f64::INFINITY;
        for t in 1..seq.len() {
            let land = self.predict_landing(&seq[..t])?;
            let pt = self.pos.get(&seq[t])?;
            let d = dist(&land, pt);
            let s = if d < r { (r - d) * (r - d) } else { 0.0 };
            if s < min_s {
                min_s = s;
            }
        }
        Some(min_s)
    }

    /// 纯物理力学演化：长程轨迹引力 + 同句适度凝聚 + 短程局部斥力（半径 r 外严格 0）+ 非共现星系隔离斥力。
    pub fn fit_galaxies(&mut self, sents: &[Vec<String>]) {
        self.sentences = sents.to_vec();
        let mut vocab: Vec<String> = Vec::new();
        let mut vocab_set: FxHashSet<String> = FxHashSet::default();
        let mut cooccur: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        let mut dir_edges: FxHashSet<(String, String)> = FxHashSet::default();
        let mut pos_prefix_next: FxHashMap<Vec<String>, FxHashSet<String>> = FxHashMap::default();

        for s in sents {
            for w in s {
                self.ensure_word(w);
                if vocab_set.insert(w.clone()) {
                    vocab.push(w.clone());
                }
            }
            for i in 0..s.len() {
                for j in 0..s.len() {
                    if i != j {
                        cooccur.entry(s[i].clone()).or_default().insert(s[j].clone());
                    }
                }
            }
            for t in 1..s.len() {
                dir_edges.insert((s[t - 1].clone(), s[t].clone()));
                pos_prefix_next
                    .entry(s[..t].to_vec())
                    .or_default()
                    .insert(s[t].clone());
            }
        }
        vocab.sort();

        // 计算星系连通分量仅用于统计，训练本身完全零标签、只看共现与句序！
        let r_act = self.cfg.action_radius;
        let r_min = self.cfg.min_word_sep;
        let r_gal = self.cfg.galaxy_sep_radius;

        for step in 0..self.cfg.steps {
            let lr = self.cfg.lr * (1.0 - 0.55 * (step as f64 / self.cfg.steps as f64));
            let mut gp: FxHashMap<String, [f64; 3]> = FxHashMap::default();
            let mut gv: FxHashMap<String, [f64; 3]> = FxHashMap::default();
            for w in &vocab {
                gp.insert(w.clone(), [0.0; 3]);
                gv.insert(w.clone(), [0.0; 3]);
            }

            // 1. 轨迹长程引力 + 局域短程斥力（作用半径 r_act 外严格 0！）
            for s in sents {
                for t in 1..s.len() {
                    let pref = &s[..t];
                    let target_w = &s[t];
                    let Some(land) = self.predict_landing(pref) else {
                        continue;
                    };
                    let pt = self.pos[target_w];
                    let last_w = &pref[t - 1];

                    // 1a. 正例引力：L = ||land - p_target||^2 -> dL/d(land) = 2*(land - pt)
                    let mut d_land = [
                        2.0 * (land[0] - pt[0]),
                        2.0 * (land[1] - pt[1]),
                        2.0 * (land[2] - pt[2]),
                    ];
                    {
                        let e_t = gp.get_mut(target_w).unwrap();
                        for d in 0..3 {
                            e_t[d] -= d_land[d];
                        }
                    }

                    // 1b. 短程局部排斥力：对任意落入作用半径 r_act 内的错误候选词 u，推离至圈外！
                    let valid_next = &pos_prefix_next[pref];
                    for u in &vocab {
                        if valid_next.contains(u) || u == last_w {
                            continue;
                        }
                        let pu = self.pos[u];
                        let d_u = dist(&land, &pu);
                        if d_u < r_act {
                            let inv = if d_u > 1e-6 { 1.0 / d_u } else { 1.0 };
                            // L_rep = 1.6 * (r_act - d_u)^2 -> dL/d(land) = -3.2 * (r_act - d_u) * (land - pu) / d_u
                            let coeff = -3.2 * (r_act - d_u) * inv;
                            let push = [
                                coeff * (land[0] - pu[0]),
                                coeff * (land[1] - pu[1]),
                                coeff * (land[2] - pu[2]),
                            ];
                            for d in 0..3 {
                                d_land[d] += push[d];
                            }
                            let e_u = gp.get_mut(u).unwrap();
                            for d in 0..3 {
                                e_u[d] -= push[d];
                            }
                        }
                    }

                    // 反向传播 d_land 到 p_{last}, v_{last} 与相对步距前驱 p_{t-1-k}
                    {
                        let ev = gv.get_mut(last_w).unwrap();
                        for d in 0..3 {
                            ev[d] += d_land[d];
                        }
                    }
                    let mut decay = 0.45f64;
                    let max_k = (t - 1).min(3);
                    let mut last_coeff = 1.0f64;
                    for k in 1..=max_k {
                        let prev_w = &pref[t - 1 - k];
                        last_coeff += decay;
                        let ep = gp.get_mut(prev_w).unwrap();
                        for d in 0..3 {
                            ep[d] -= decay * d_land[d];
                        }
                        decay *= 0.5;
                    }
                    {
                        let el = gp.get_mut(last_w).unwrap();
                        for d in 0..3 {
                            el[d] += last_coeff * d_land[d];
                        }
                    }

                    // 1c. 同句相邻词保持合理星距（既聚在同一星系内 <= 2.2，又不塌缩到同一点 >= r_min）
                    let p_prev = self.pos[last_w];
                    let d_adj = dist(&p_prev, &pt);
                    if d_adj < r_min {
                        let inv = if d_adj > 1e-6 { 1.0 / d_adj } else { 1.0 };
                        let c = -1.2 * (r_min - d_adj) * inv;
                        let push = [
                            c * (p_prev[0] - pt[0]),
                            c * (p_prev[1] - pt[1]),
                            c * (p_prev[2] - pt[2]),
                        ];
                        for d in 0..3 {
                            gp.get_mut(last_w).unwrap()[d] += push[d];
                            gp.get_mut(target_w).unwrap()[d] -= push[d];
                        }
                    } else if d_adj > 2.2 {
                        let inv = 1.0 / d_adj;
                        let c = 0.35 * (d_adj - 2.2) * inv;
                        let pull = [
                            c * (p_prev[0] - pt[0]),
                            c * (p_prev[1] - pt[1]),
                            c * (p_prev[2] - pt[2]),
                        ];
                        for d in 0..3 {
                            gp.get_mut(last_w).unwrap()[d] += pull[d];
                            gp.get_mut(target_w).unwrap()[d] -= pull[d];
                        }
                    }
                    // 1d. 非对称星盘偶极流向（仅当 B->A 不存在时生效）：
                    //     仅在 target_w 的极轴方向 e_t = normalize(v_target) 上施加 1D 轴向定位力，
                    //     把入边前驱 p_{last} 推到上游平行星盘 ⟨p_target - p_{last}, e_t⟩ = max(||v_target||, 1.2) 上，
                    //     同时保留另外 2 个横向自由度让同角色兄弟星自由铺展成星盘，避免挤在同一点上造成轴向抖动！
                    if !dir_edges.contains(&(target_w.clone(), last_w.clone())) {
                        let vt = self.vel[target_w];
                        let vn = norm3(&vt);
                        if vn > 0.15 {
                            let et = [vt[0] / vn, vt[1] / vn, vt[2] / vn];
                            let rel = [pt[0] - p_prev[0], pt[1] - p_prev[1], pt[2] - p_prev[2]];
                            let axial = rel[0] * et[0] + rel[1] * et[1] + rel[2] * et[2];
                            let target_axial = vn.max(1.25);
                            let err = axial - target_axial;
                            let dipole_w = 0.40f64;
                            // d/d(p_prev) [dipole_w * (dot(pt - p_prev, et) - target)^2] = -2 * dipole_w * err * et
                            let coeff = 2.0 * dipole_w * err;
                            for d in 0..3 {
                                gp.get_mut(last_w).unwrap()[d] -= coeff * et[d];
                                gp.get_mut(target_w).unwrap()[d] += coeff * et[d];
                            }
                        }
                    }
                }
            }
            // 2. 星系自然分团短程斥力：仅对“既不直接共现、又不共享同一枢纽星”的跨星系词对在 r_gal 内推斥，
            //    这样异题材星系之间拉开漆黑虚空，而绕同一枢纽星（如 `低于`/`封`）旋转的同角色兄弟星云不被横向炸扁！
            for i in 0..vocab.len() {
                let wi = &vocab[i];
                let pi = self.pos[wi];
                let co_i = cooccur.get(wi);
                for j in (i + 1)..vocab.len() {
                    let wj = &vocab[j];
                    if co_i.map(|s| s.contains(wj)).unwrap_or(false) {
                        continue;
                    }
                    let co_j = cooccur.get(wj);
                    let share_hub = match (co_i, co_j) {
                        (Some(si), Some(sj)) => si.iter().any(|h| sj.contains(h)),
                        _ => false,
                    };
                    if share_hub {
                        continue;
                    }
                    let pj = self.pos[wj];
                    let d_ij = dist(&pi, &pj);
                    if d_ij < r_gal {
                        let inv = if d_ij > 1e-6 { 1.0 / d_ij } else { 1.0 };
                        let c = -0.18 * (r_gal - d_ij) * inv;
                        let push = [
                            c * (pi[0] - pj[0]),
                            c * (pi[1] - pj[1]),
                            c * (pi[2] - pj[2]),
                        ];
                        for d in 0..3 {
                            gp.get_mut(wi).unwrap()[d] += push[d];
                            gp.get_mut(wj).unwrap()[d] -= push[d];
                        }
                    }
                }
            }

            // 3. 梯度裁剪更新（自由 3D 体积坐标，仅限制单步位移步长与局部出射速度模长防爆）
            for w in &vocab {
                let g_p = clip3(gp[w], 4.0);
                let g_v = clip3(gv[w], 4.0);
                let p = self.pos.get_mut(w).unwrap();
                let v = self.vel.get_mut(w).unwrap();
                for d in 0..3 {
                    p[d] -= lr * g_p[d];
                    v[d] -= lr * g_v[d];
                }
                *v = clip3(*v, 2.2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_5_galaxy_corpus() -> Vec<(&'static str, Vec<String>)> {
        let raw: Vec<(&'static str, Vec<&str>)> = vec![
            // 星系 1：封官星系（12 组一对一配对 + 主被动对比）
            ("封官", vec!["刘邦", "封", "韩信", "齐王"]),
            ("封官", vec!["刘邦", "封", "张耳", "赵王"]),
            ("封官", vec!["刘邦", "封", "彭越", "梁王"]),
            ("封官", vec!["刘邦", "封", "英布", "九江王"]),
            ("封官", vec!["刘邦", "封", "卢绾", "燕王"]),
            ("封官", vec!["刘邦", "封", "陈豨", "代王"]),
            ("封官", vec!["刘邦", "封", "吴芮", "长沙王"]),
            ("封官", vec!["刘邦", "封", "臧荼", "北王"]),
            ("封官", vec!["刘邦", "封", "韩王信", "韩王"]),
            ("封官", vec!["刘邦", "封", "刘肥", "齐公"]),
            ("封官", vec!["刘邦", "封", "刘交", "楚王"]),
            ("封官", vec!["刘邦", "封", "刘贾", "荆王"]),
            ("封官", vec!["周宁", "封", "林青", "队长"]),
            ("封官", vec!["林青", "被", "周宁", "封", "将军"]),
            // 星系 2：物理气温星系
            ("物理", vec!["气温", "升高", "湖面", "冰层", "变薄"]),
            ("物理", vec!["气温", "降低", "湖面", "冰层", "变厚"]),
            ("物理", vec!["太阳", "暴晒", "河水", "蒸发", "变少"]),
            ("物理", vec!["寒风", "吹过", "湖水", "结冰", "变硬"]),
            // 星系 3：职场因果星系
            ("职场", vec!["职位", "上升", "权力", "增大"]),
            ("职场", vec!["职位", "下降", "权力", "减小"]),
            ("职场", vec!["权力", "增大", "利益", "增加"]),
            ("职场", vec!["权力", "减小", "利益", "减少"]),
            // 星系 4：改任升降星系（正反同词异序！）
            ("改任", vec!["学徒", "改任", "掌柜", "职级", "提高"]),
            ("改任", vec!["水手", "改任", "船长", "职级", "提高"]),
            ("改任", vec!["掌柜", "改任", "学徒", "职级", "降低"]),
            ("改任", vec!["船长", "改任", "水手", "职级", "降低"]),
            ("改任", vec!["见习工", "改任", "普通员工", "职级", "不变"]),
            // 星系 5：水果星系
            ("水果", vec!["苹果", "甜", "水果"]),
            ("水果", vec!["橘子", "酸", "水果"]),
            ("水果", vec!["香蕉", "香", "水果"]),
            ("水果", vec!["西瓜", "脆", "水果"]),
        ];
        raw.into_iter()
            .map(|(tag, toks)| (tag, toks.into_iter().map(|s| s.to_string()).collect()))
            .collect()
    }

    #[test]
    #[ignore]
    fn galaxy_3d_single_space_5_topics_and_se3_invariance_experiment() {
        let labeled = build_5_galaxy_corpus();
        let sents: Vec<Vec<String>> = labeled.iter().map(|(_, s)| s.clone()).collect();
        let mut word_topic: FxHashMap<String, &'static str> = FxHashMap::default();
        for (tag, s) in &labeled {
            for w in s {
                word_topic.entry(w.clone()).or_insert(*tag);
            }
        }

        let seeds = [31u64, 57, 101];
        println!("============================================================");
        println!(
            "[3D GALAXY EXP] Single 3D Space, ZERO pre-splitting: sents={} words={} topics=5 (3 seeds)",
            sents.len(),
            word_topic.len()
        );
        println!("============================================================");

        let mut seed31_gal: Option<GalaxySpace3D> = None;

        for &seed in &seeds {
            let mut cfg = GalaxyConfig::default();
            cfg.seed = seed;
            let mut gal = GalaxySpace3D::new(cfg);
            let t0 = std::time::Instant::now();
            gal.fit_galaxies(&sents);
            let ms = t0.elapsed().as_millis();

            // 1. 统计所有 31 句尾词召回率 + 前 12 组一对一封官召回率
            let mut all_ok = 0usize;
            let mut feng_12_ok = 0usize;
            let mut miss_list = Vec::new();
            for (idx, s) in sents.iter().enumerate() {
                let pref = &s[..s.len() - 1];
                let true_tail = s.last().unwrap();
                let hits = gal.query_local(pref);
                let pred = hits.first().map(|(w, _, _)| w.as_str()).unwrap_or("<VOID>");
                if pred == true_tail {
                    all_ok += 1;
                    if idx < 12 {
                        feng_12_ok += 1;
                    }
                } else {
                    miss_list.push((pref.join(" "), true_tail.clone(), pred.to_string()));
                }
            }

            // 2. 跨题材星系自然分团指标：团内平均距离 vs 团间平均距离（完全无监督自组织！）
            let words: Vec<String> = gal.pos.keys().cloned().collect();
            let mut intra_sum = 0.0;
            let mut intra_cnt = 0usize;
            let mut inter_sum = 0.0;
            let mut inter_cnt = 0usize;
            for i in 0..words.len() {
                for j in (i + 1)..words.len() {
                    let d = dist(&gal.pos[&words[i]], &gal.pos[&words[j]]);
                    if word_topic[&words[i]] == word_topic[&words[j]] {
                        intra_sum += d;
                        intra_cnt += 1;
                    } else {
                        inter_sum += d;
                        inter_cnt += 1;
                    }
                }
            }
            let intra_mean = intra_sum / intra_cnt.max(1) as f64;
            let inter_mean = inter_sum / inter_cnt.max(1) as f64;

            // 3. 虚空诚实拒答测试（跨星系乱拼 + 未见词组合）
            let void_queries: Vec<Vec<String>> = vec![
                vec!["苹果".into(), "封".into(), "韩信".into()],
                vec!["气温".into(), "改任".into(), "掌柜".into()],
                vec!["刘邦".into(), "升高".into(), "冰层".into()],
                vec!["朱元璋".into(), "封".into(), "徐达".into()],
                vec!["林青".into(), "封".into(), "周宁".into()], // 反序！
            ];
            let mut void_rejected = 0usize;
            for vq in &void_queries {
                let min_act = gal.trajectory_min_activation(vq).unwrap_or(0.0);
                if min_act == 0.0 {
                    void_rejected += 1;
                }
            }

            // 4. SE(3) 刚体平移 + 旋转不变性验证（无永久全局原点！）
            let rot: [[f64; 3]; 3] = [
                [0.36, -0.48, 0.80],
                [0.80, 0.60, 0.00],
                [-0.48, 0.64, 0.60],
            ];
            let trans = [17.3, -42.1, 9.8];
            let mut gal_moved = gal.clone();
            for (w, p) in gal_moved.pos.iter_mut() {
                let old_p = *p;
                *p = [
                    rot[0][0] * old_p[0] + rot[0][1] * old_p[1] + rot[0][2] * old_p[2] + trans[0],
                    rot[1][0] * old_p[0] + rot[1][1] * old_p[1] + rot[1][2] * old_p[2] + trans[1],
                    rot[2][0] * old_p[0] + rot[2][1] * old_p[1] + rot[2][2] * old_p[2] + trans[2],
                ];
                let v = gal_moved.vel.get_mut(w).unwrap();
                let old_v = *v;
                *v = [
                    rot[0][0] * old_v[0] + rot[0][1] * old_v[1] + rot[0][2] * old_v[2],
                    rot[1][0] * old_v[0] + rot[1][1] * old_v[1] + rot[1][2] * old_v[2],
                    rot[2][0] * old_v[0] + rot[2][1] * old_v[1] + rot[2][2] * old_v[2],
                ];
            }
            let mut max_se3_err = 0.0f64;
            for s in &sents {
                let a = gal.trajectory_min_activation(s).unwrap_or(0.0);
                let b = gal_moved.trajectory_min_activation(s).unwrap_or(0.0);
                max_se3_err = max_se3_err.max((a - b).abs());
            }

            println!(
                "  seed={} | time={}ms | all_recall={}/{} feng12={}/12 | intra_d={:.2} inter_d={:.2} (ratio={:.2}x) | void_reject={}/{} | SE(3)_err={:.2e}",
                seed,
                ms,
                all_ok,
                sents.len(),
                feng_12_ok,
                intra_mean,
                inter_mean,
                inter_mean / intra_mean.max(1e-9),
                void_rejected,
                void_queries.len(),
                max_se3_err
            );
            if !miss_list.is_empty() {
                println!("    misses: {:?}", miss_list);
            }
            assert!(max_se3_err < 1e-11, "SE(3) invariance violated: {}", max_se3_err);

            if seed == 31 {
                seed31_gal = Some(gal);
            }
        }

        // 打印 seed=31 的关键探针与 3D 坐标（供星图可视化使用）
        if let Some(gal) = seed31_gal {
            println!("\n[SEED=31 PROBES]");
            let probes = [
                vec!["周宁", "封", "林青"],
                vec!["林青", "被", "周宁", "封"],
                vec!["气温", "升高", "湖面", "冰层"],
                vec!["气温", "降低", "湖面", "冰层"],
                vec!["职位", "上升", "权力"],
                vec!["职位", "下降", "权力"],
                vec!["学徒", "改任", "掌柜"],
                vec!["掌柜", "改任", "学徒"],
                vec!["见习工", "改任", "普通员工"],
                vec!["苹果", "封", "韩信"],
            ];
            for p in probes {
                let pv: Vec<String> = p.iter().map(|s| s.to_string()).collect();
                let coh = gal.trajectory_min_activation(&pv).unwrap_or(0.0);
                // 2-step rollout for multi-step probes
                let mut chain = pv.clone();
                let mut derived = Vec::new();
                if coh > 0.0 {
                    for _ in 0..2 {
                        let hits = gal.query_local(&chain);
                        if let Some((w, sc, d)) = hits.first() {
                            derived.push(format!("{}({:.2},d={:.2})", w, sc, d));
                            chain.push(w.clone());
                        } else {
                            break;
                        }
                    }
                }
                println!("  q={:?} | prefix_act={:.2} -> {:?}", p, coh, derived);
            }

            println!("\n[SEED=31 GALAXY_COORDS_JSON]");
            let mut sorted_w: Vec<String> = gal.pos.keys().cloned().collect();
            sorted_w.sort();
            print!("[");
            for (i, w) in sorted_w.iter().enumerate() {
                let p = gal.pos[w];
                let tag = word_topic[w];
                if i > 0 {
                    print!(",");
                }
                print!(
                    "{{\"w\":\"{}\",\"g\":\"{}\",\"x\":{:.3},\"y\":{:.3},\"z\":{:.3}}}",
                    w, tag, p[0], p[1], p[2]
                );
            }
            println!("]");
        }
    }

    // =========================================================================
    // 实验二：3D 星座泛型（平行位移零样本迁移 + 角色骨架识别）与流式 0 遗忘多义分星
    // =========================================================================

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum TemplatePart {
        Anchor(String),
        Slot(usize),
    }

    #[derive(Debug, Clone)]
    struct GenericAxisOutcome {
        outcome: String,
        /// 沿因果轴的标定投影向量 a_o = v̂_h / ||v_h||（随空间旋转 Q·a_o，满足严格 SE(3) + 尺度不变！）
        axis: [f64; 3],
        /// 沿因果轴的目标投影中心 c_o（以枢纽步长 ||v_h|| 为无量纲单位，SE(3) 严格不变）
        center: f64,
        /// 沿因果轴的局部作用半径 r_o（圈外严格 0.0 断路）
        radius: f64,
    }

    #[derive(Debug, Clone)]
    struct GenericConstellationTemplate {
        /// 前缀骨架（去掉尾结果位）
        prefix_pattern: Vec<TemplatePart>,
        /// 每个槽位在训练句里见过的星点
        slot_clouds: Vec<Vec<String>>,
        /// 纯 3D 空间连通星系域（从 slot_clouds 出发按局部星距漫游可达的同星系星点，跨虚空自动截断！）
        domain_galaxy_stars: FxHashSet<String>,
        /// 是否为多对一汇聚规律（true=可泛型推结果；false=一对一事实骨架，禁止伪泛化！）
        is_convergent: bool,
        /// 汇聚规律学到的 3D 单位相对位移因果轴结果
        outcomes: Vec<GenericAxisOutcome>,
    }

    #[inline]
    fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    fn sub3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    /// 纯星座连线连通域（零标签、零魔术步距、SE(3) 严格不变）：
    /// 从槽位观测星点出发，仅沿“局部作用半径内真实连贯激活”的星线漫游，同时返回连接槽位星云的共享枢纽星列表（如 `低于`）！
    fn compute_constellation_domain_and_hubs(
        gal: &GalaxySpace3D,
        seeds: &[String],
        exclude_anchors: &FxHashSet<String>,
    ) -> (FxHashSet<String>, Vec<String>) {
        let all_words: Vec<String> = gal.pos.keys().cloned().collect();
        let mut adj: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        for w in &all_words {
            if exclude_anchors.contains(w) {
                continue;
            }
            let hits = gal.query_local(std::slice::from_ref(w));
            for (nb, sc, _) in hits {
                if sc > 0.0 && !exclude_anchors.contains(&nb) {
                    adj.entry(w.clone()).or_default().insert(nb.clone());
                    adj.entry(nb).or_default().insert(w.clone());
                }
            }
        }
        // 2-hop 轨迹 `[a, b] -> c`（如 `助理 -> 低于 -> 经理`）
        let snap_adj = adj.clone();
        for a in &all_words {
            if exclude_anchors.contains(a) {
                continue;
            }
            if let Some(mids) = snap_adj.get(a) {
                for b in mids {
                    let pref = [a.clone(), b.clone()];
                    if gal.trajectory_min_activation(&pref).unwrap_or(0.0) > 0.0 {
                        for (c, sc, _) in gal.query_local(&pref) {
                            if sc > 0.0 && !exclude_anchors.contains(&c) {
                                adj.entry(b.clone()).or_default().insert(c.clone());
                                adj.entry(c).or_default().insert(b.clone());
                            }
                        }
                    }
                }
            }
        }

        let seed_set: FxHashSet<String> = seeds.iter().cloned().collect();
        let mut visited: FxHashSet<String> = FxHashSet::default();
        let mut queue: Vec<String> = Vec::new();
        for w in seeds {
            if gal.pos.contains_key(w) && visited.insert(w.clone()) {
                queue.push(w.clone());
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head].clone();
            head += 1;
            if let Some(nbs) = adj.get(&cur) {
                for nb in nbs {
                    if visited.insert(nb.clone()) {
                        queue.push(nb.clone());
                    }
                }
            }
        }

        // 找出真正桥接槽位星云的共享枢纽星（连向 >= 2 颗观测槽位星、且自身不在槽位叶节点里）
        let mut hubs: Vec<(usize, String)> = Vec::new();
        for w in &visited {
            if seed_set.contains(w) {
                continue;
            }
            if let Some(nbs) = adj.get(w) {
                let seed_deg = nbs.iter().filter(|x| seed_set.contains(*x)).count();
                if seed_deg >= 2 {
                    hubs.push((nbs.len(), w.clone()));
                }
            }
        }
        hubs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let hub_names: Vec<String> = hubs.into_iter().map(|(_, w)| w).collect();
        (visited, hub_names)
    }

    /// 完全无硬编码词表、自动从星座句群抽象出「泛型骨架 + 单位相对位移因果轴」：
    /// 1. 同一句长内，按共享 `(pos, word)` 倒排聚合候选句群；群内 100% 一致的位置自动为 Anchor，多值变化位置自动为 Slot；
    /// 2. 若尾词出现「多对一汇聚」（某结果被 >=2 组不同槽位指向），自动判定为可泛型规律并拟合 SE(3) 单位位移因果轴；
    /// 3. 若尾词均为「一对一唯一叶节点」（如韩信→齐王、彭越→梁王），自动标记为非汇聚事实骨架，绝不乱泛化！
    fn discover_generic_templates(
        gal: &GalaxySpace3D,
        sents: &[Vec<String>],
    ) -> Vec<GenericConstellationTemplate> {
        // 倒排索引：(len, pos, word) -> sentence indices
        let mut inv: FxHashMap<(usize, usize, String), Vec<usize>> = FxHashMap::default();
        for (idx, s) in sents.iter().enumerate() {
            if s.len() < 3 {
                continue;
            }
            for p in 0..(s.len() - 1) {
                inv.entry((s.len(), p, s[p].clone())).or_default().push(idx);
            }
        }

        // 从每个共享锚点句群提炼严格不变的 Anchor 骨架，按 prefix_pattern 去重（保留覆盖最广的极大概括组）
        let mut pattern_groups: FxHashMap<Vec<String>, (Vec<TemplatePart>, Vec<usize>, Vec<usize>)> =
            FxHashMap::default();
        let mut inv_keys: Vec<(usize, usize, String)> = inv.keys().cloned().collect();
        inv_keys.sort();

        for key in inv_keys {
            let idxs = &inv[&key];
            if idxs.len() < 2 {
                continue;
            }
            let len = key.0;
            let mut prefix_pattern = Vec::with_capacity(len - 1);
            let mut slot_positions = Vec::new();
            let mut pat_key = Vec::with_capacity(len - 1);
            let mut anchor_cnt = 0usize;
            for p in 0..(len - 1) {
                let first_w = &sents[idxs[0]][p];
                if idxs.iter().all(|&i| &sents[i][p] == first_w) {
                    prefix_pattern.push(TemplatePart::Anchor(first_w.clone()));
                    pat_key.push(format!("A:{}", first_w));
                    anchor_cnt += 1;
                } else {
                    let sid = slot_positions.len();
                    slot_positions.push(p);
                    prefix_pattern.push(TemplatePart::Slot(sid));
                    pat_key.push(format!("S:{}", sid));
                }
            }
            if anchor_cnt == 0 || slot_positions.is_empty() {
                continue;
            }
            let replace = match pattern_groups.get(&pat_key) {
                None => true,
                Some((_, _, old_idxs)) => idxs.len() > old_idxs.len(),
            };
            if replace {
                pattern_groups.insert(pat_key, (prefix_pattern, slot_positions, idxs.clone()));
            }
        }

        // 剔除被更一般骨架真包含的子特化组（例如固定了某一个具体人名的子组）
        let mut sorted_keys: Vec<Vec<String>> = pattern_groups.keys().cloned().collect();
        sorted_keys.sort();
        let mut templates = Vec::new();

        for pk in &sorted_keys {
            let (ref prefix_pattern, ref slot_positions, ref idxs) = pattern_groups[pk];
            // 如果存在另一组句长相同、严格包含本组全部句子、且槽位更多（更一般），跳过本特化子组
            let is_subsumed = sorted_keys.iter().any(|other_pk| {
                if other_pk == pk {
                    return false;
                }
                let (_, ref other_slots, ref other_idxs) = pattern_groups[other_pk];
                other_pk.len() == pk.len()
                    && other_slots.len() > slot_positions.len()
                    && other_idxs.len() > idxs.len()
                    && idxs.iter().all(|i| other_idxs.contains(i))
            });
            if is_subsumed {
                continue;
            }

            let len = prefix_pattern.len() + 1;
            let mut slot_clouds: Vec<Vec<String>> = vec![Vec::new(); slot_positions.len()];
            let mut slot_sets: Vec<FxHashSet<String>> =
                vec![FxHashSet::default(); slot_positions.len()];
            let mut outcome_counts: FxHashMap<String, usize> = FxHashMap::default();
            for &si in idxs {
                let s = &sents[si];
                for (sid, &p) in slot_positions.iter().enumerate() {
                    if slot_sets[sid].insert(s[p].clone()) {
                        slot_clouds[sid].push(s[p].clone());
                    }
                }
                *outcome_counts.entry(s[len - 1].clone()).or_insert(0) += 1;
            }

            let is_convergent = outcome_counts.values().any(|&c| c >= 2);
            let mut all_slot_seeds: Vec<String> = Vec::new();
            for c in &slot_clouds {
                all_slot_seeds.extend(c.iter().cloned());
            }
            let mut exclude_anchors: FxHashSet<String> = FxHashSet::default();
            for part in prefix_pattern {
                if let TemplatePart::Anchor(a) = part {
                    exclude_anchors.insert(a.clone());
                }
            }
            for oc in outcome_counts.keys() {
                exclude_anchors.insert(oc.clone());
            }
            let (domain_galaxy_stars, domain_hubs) =
                compute_constellation_domain_and_hubs(gal, &all_slot_seeds, &exclude_anchors);

            let mut outcomes = Vec::new();
            if is_convergent && slot_positions.len() == 2 {
                let p0 = slot_positions[0];
                let p1 = slot_positions[1];
                // 原始相对位移向量 Δ = p_Y - p_X（不除以 ||p_Y - p_X||，防止同星盘近邻词微小轴向抖动被放大！
                // 改为除以共享枢纽星的步长尺度 ||v_h||：严格 SE(3) 等变 + 严格整体尺度不变！）
                let mut examples: Vec<([f64; 3], String)> = Vec::new();
                for &si in idxs {
                    let s = &sents[si];
                    if let (Some(a), Some(b)) = (gal.pos.get(&s[p0]), gal.pos.get(&s[p1])) {
                        examples.push((sub3(b, a), s[len - 1].clone()));
                    }
                }
                let mut uniq_out: Vec<String> = outcome_counts.keys().cloned().collect();
                uniq_out.sort();

                // 寄居蟹铁律「新知识建立在旧知识坐标系之上」：
                // 直接复用共享枢纽星（如 `低于`）的极轴及其步长尺度：a_h = v̂_h / ||v_h|| = v_h / ||v_h||^2
                let mut cand_axes: Vec<[f64; 3]> = Vec::new();
                for h in &domain_hubs {
                    if let Some(vh) = gal.vel.get(h) {
                        let vn = norm3(vh);
                        if vn > 0.25 {
                            let inv2 = 1.0 / (vn * vn);
                            cand_axes.push([vh[0] * inv2, vh[1] * inv2, vh[2] * inv2]);
                        }
                    }
                }
                if cand_axes.is_empty() {
                    for o in &uniq_out {
                        let mut sum_pos = [0.0; 3];
                        for (d, oc) in &examples {
                            if oc == o {
                                for k in 0..3 {
                                    sum_pos[k] += d[k];
                                }
                            }
                        }
                        let n = norm3(&sum_pos);
                        if n > 0.2 {
                            cand_axes.push([sum_pos[0] / n, sum_pos[1] / n, sum_pos[2] / n]);
                        }
                    }
                }

                // 选择使类间分离净间距（最小类间差 - 最大类内散度）最大的枢纽星极轴
                let mut best_axis = [1.0, 0.0, 0.0];
                let mut best_margin = f64::NEG_INFINITY;
                for &ax in &cand_axes {
                    let mut class_ranges: Vec<(f64, f64)> = Vec::new();
                    for o in &uniq_out {
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for (d, oc) in &examples {
                            if oc == o {
                                let z = dot3(&ax, d);
                                lo = lo.min(z);
                                hi = hi.max(z);
                            }
                        }
                        if lo.is_finite() {
                            class_ranges.push((lo, hi));
                        }
                    }
                    class_ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if class_ranges.len() >= 2 {
                        let mut min_gap = f64::INFINITY;
                        for i in 1..class_ranges.len() {
                            let gap = class_ranges[i].0 - class_ranges[i - 1].1;
                            if gap < min_gap {
                                min_gap = gap;
                            }
                        }
                        let max_spread = class_ranges
                            .iter()
                            .map(|(lo, hi)| hi - lo)
                            .fold(0.0f64, f64::max);
                        let score = min_gap - 0.35 * max_spread;
                        if score > best_margin {
                            best_margin = score;
                            best_axis = ax;
                        }
                    }
                }

                // 在选定的枢纽标定轴 best_axis 上，为每个结果用 1D 纯局部弹簧力定出中心 c_o 与自适应局部半径 r_o
                let mut raw_centers: Vec<(String, f64)> = Vec::new();
                for o in &uniq_out {
                    let mut pos_z: Vec<f64> = examples
                        .iter()
                        .filter(|(_, oc)| oc == o)
                        .map(|(d, _)| dot3(&best_axis, d))
                        .collect();
                    pos_z.sort_by(|a, b| a.total_cmp(b));
                    let c = if pos_z.is_empty() {
                        0.0
                    } else {
                        0.5 * (pos_z[0] + pos_z[pos_z.len() - 1])
                    };
                    raw_centers.push((o.clone(), c));
                }
                let mut sorted_c: Vec<f64> = raw_centers.iter().map(|(_, c)| *c).collect();
                sorted_c.sort_by(|a, b| a.total_cmp(b));
                let r_sep = if sorted_c.len() >= 2 {
                    let mut min_dc = f64::INFINITY;
                    for i in 1..sorted_c.len() {
                        min_dc = min_dc.min(sorted_c[i] - sorted_c[i - 1]);
                    }
                    (min_dc * 0.65).max(0.35)
                } else {
                    0.50
                };

                for (o, init_c) in raw_centers {
                    let mut center = init_c;
                    for step in 0..140 {
                        let lr = 0.03 * (1.0 - 0.55 * (step as f64 / 140.0));
                        let mut gc = 0.0f64;
                        for (delta, oc) in &examples {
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
            }

            templates.push(GenericConstellationTemplate {
                prefix_pattern: prefix_pattern.clone(),
                slot_clouds,
                domain_galaxy_stars,
                is_convergent,
                outcomes,
            });
        }

        templates
    }

    impl GenericConstellationTemplate {
        /// 查询泛型骨架：
        /// - 支持输入前缀提前停在末尾固定锚点之前（如输入 `[助理, 改任, 经理]` 自动补出固定中间锚点 `职级` 再推 `提高`）；
        /// - 先检纯 3D 空间连通星系域（任一槽位在虚空另一侧直接严格返回 `0.0` 拒答）；
        /// - 再按单位 3D 相对位移 `Δ̂` 在因果轴上的局部 `ReLU²` 泡泡打分。
        fn query_generic(
            &self,
            gal: &GalaxySpace3D,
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
            let mut slot_words: Vec<Option<String>> = vec![None; self.slot_clouds.len()];
            for (i, part) in self.prefix_pattern[..prefix.len()].iter().enumerate() {
                match part {
                    TemplatePart::Anchor(a) => {
                        if &prefix[i] != a {
                            return None;
                        }
                    }
                    TemplatePart::Slot(sid) => {
                        slot_words[*sid] = Some(prefix[i].clone());
                    }
                }
            }
            if slot_words.len() != 2 {
                return None;
            }
            let w0 = slot_words[0].as_ref()?;
            let w1 = slot_words[1].as_ref()?;
            let p0 = gal.pos.get(w0)?;
            let p1 = gal.pos.get(w1)?;

            // 1. 3D 空间星系连通域门控（跨虚空的异题材星系严格 0.0 拒答！）
            if !self.domain_galaxy_stars.contains(w0) || !self.domain_galaxy_stars.contains(w1) {
                return Some((trailing_anchors, Vec::new()));
            }

            // 2. 纯 3D 相对位移投影局部泡泡打分（以枢纽步长为尺度，不除以 ||p_Y - p_X||，严格 SE(3) + 尺度不变！）
            //    极值外侧结果（沿因果轴无更高/更低结果）向外半开放：比训练正例对齐更强绝不被误判“过冲出圈”！
            let delta = sub3(p1, p0);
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

        fn transform_se3(&self, rot: &[[f64; 3]; 3]) -> Self {
            let mut cloned = self.clone();
            for oc in &mut cloned.outcomes {
                let a = oc.axis;
                oc.axis = [
                    rot[0][0] * a[0] + rot[0][1] * a[1] + rot[0][2] * a[2],
                    rot[1][0] * a[0] + rot[1][1] * a[1] + rot[1][2] * a[2],
                    rot[2][0] * a[0] + rot[2][1] * a[1] + rot[2][2] * a[2],
                ];
            }
            cloned
        }
    }

    /// 流式 0 遗忘多星生长：当已有冻结星系中的词在新流式语料里出现完全不重合语境（V 型冲突）时，
    /// 原有旧星 1 比特不动，原地长出第二颗 3D 坐标星（`词#1`）进入新星系虚空！
    fn stream_grow_with_zero_forgetting(
        gal: &mut GalaxySpace3D,
        word_stars: &mut FxHashMap<String, Vec<String>>,
        frozen_cooccur: &FxHashMap<String, FxHashSet<String>>,
        new_raw_sents: &[Vec<String>],
    ) -> (Vec<String>, usize) {
        let frozen_stars: FxHashSet<String> = gal.pos.keys().cloned().collect();
        let mut new_cooccur: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        for s in new_raw_sents {
            for i in 0..s.len() {
                for j in 0..s.len() {
                    if i != j {
                        new_cooccur
                            .entry(s[i].clone())
                            .or_default()
                            .insert(s[j].clone());
                    }
                }
            }
        }

        // 检测 V 型冲突：已冻结星点的新旧共现邻居交集为 0 -> 自动长出第二颗 3D 星（3D -> 6D）！
        let mut split_words = Vec::new();
        let mut local_binding: FxHashMap<String, String> = FxHashMap::default();
        for s in new_raw_sents {
            for w in s {
                if local_binding.contains_key(w) {
                    continue;
                }
                if let Some(stars) = word_stars.get(w) {
                    // 看看现有星点里有没有语境相容（有共现邻居重叠）的星
                    let new_nb = new_cooccur.get(w);
                    let mut matched_star = None;
                    for sid in stars {
                        if let (Some(old_nb), Some(nb)) = (frozen_cooccur.get(sid), new_nb) {
                            if old_nb.iter().any(|x| nb.contains(x)) {
                                matched_star = Some(sid.clone());
                                break;
                            }
                        }
                    }
                    if let Some(ms) = matched_star {
                        local_binding.insert(w.clone(), ms);
                    } else {
                        // V 型冲突！保留原冻结星 1 比特不动，长出新星 `w#k`
                        let new_id = format!("{}#{}", w, stars.len());
                        word_stars.get_mut(w).unwrap().push(new_id.clone());
                        local_binding.insert(w.clone(), new_id.clone());
                        split_words.push(format!("{} -> {}", w, new_id));
                    }
                } else {
                    word_stars.insert(w.clone(), vec![w.clone()]);
                    local_binding.insert(w.clone(), w.clone());
                }
            }
        }

        // 把新句子绑定到新星系 ID
        let bound_sents: Vec<Vec<String>> = new_raw_sents
            .iter()
            .map(|s| s.iter().map(|w| local_binding[w].clone()).collect())
            .collect();

        // 在远离冻结星系的虚空区域初始化新星点
        let mut new_stars: Vec<String> = Vec::new();
        let mut new_set: FxHashSet<String> = FxHashSet::default();
        let mut pos_prefix_next: FxHashMap<Vec<String>, FxHashSet<String>> = FxHashMap::default();
        for s in &bound_sents {
            for sid in s {
                if !frozen_stars.contains(sid) && new_set.insert(sid.clone()) {
                    let p = [
                        gal.rng.uniform(4.5, 7.5),
                        gal.rng.uniform(4.5, 7.5),
                        gal.rng.uniform(-2.0, 2.0),
                    ];
                    let v = [
                        gal.rng.uniform(-0.35, 0.35),
                        gal.rng.uniform(-0.35, 0.35),
                        gal.rng.uniform(-0.35, 0.35),
                    ];
                    gal.pos.insert(sid.clone(), p);
                    gal.vel.insert(sid.clone(), v);
                    new_stars.push(sid.clone());
                }
            }
            for t in 1..s.len() {
                pos_prefix_next
                    .entry(s[..t].to_vec())
                    .or_default()
                    .insert(s[t].clone());
            }
        }
        new_stars.sort();

        // 严格只更新 new_stars，所有 frozen_stars 1 比特不动（物理 0 遗忘！）
        let r_act = gal.cfg.action_radius;
        let r_min = gal.cfg.min_word_sep;
        let r_gal = gal.cfg.galaxy_sep_radius;
        let all_stars: Vec<String> = gal.pos.keys().cloned().collect();

        for step in 0..gal.cfg.steps {
            let lr = gal.cfg.lr * (1.0 - 0.55 * (step as f64 / gal.cfg.steps as f64));
            let mut gp: FxHashMap<String, [f64; 3]> = FxHashMap::default();
            let mut gv: FxHashMap<String, [f64; 3]> = FxHashMap::default();
            for w in &new_stars {
                gp.insert(w.clone(), [0.0; 3]);
                gv.insert(w.clone(), [0.0; 3]);
            }

            for s in &bound_sents {
                for t in 1..s.len() {
                    let pref = &s[..t];
                    let target_w = &s[t];
                    let Some(land) = gal.predict_landing(pref) else {
                        continue;
                    };
                    let pt = gal.pos[target_w];
                    let last_w = &pref[t - 1];

                    let mut d_land = [
                        2.0 * (land[0] - pt[0]),
                        2.0 * (land[1] - pt[1]),
                        2.0 * (land[2] - pt[2]),
                    ];
                    if let Some(et) = gp.get_mut(target_w) {
                        for d in 0..3 {
                            et[d] -= d_land[d];
                        }
                    }

                    let valid_next = &pos_prefix_next[pref];
                    for u in &all_stars {
                        if valid_next.contains(u) || u == last_w {
                            continue;
                        }
                        let pu = gal.pos[u];
                        let d_u = dist(&land, &pu);
                        if d_u < r_act {
                            let inv = if d_u > 1e-6 { 1.0 / d_u } else { 1.0 };
                            let coeff = -3.2 * (r_act - d_u) * inv;
                            let push = [
                                coeff * (land[0] - pu[0]),
                                coeff * (land[1] - pu[1]),
                                coeff * (land[2] - pu[2]),
                            ];
                            for d in 0..3 {
                                d_land[d] += push[d];
                            }
                            if let Some(eu) = gp.get_mut(u) {
                                for d in 0..3 {
                                    eu[d] -= push[d];
                                }
                            }
                        }
                    }

                    if let Some(ev) = gv.get_mut(last_w) {
                        for d in 0..3 {
                            ev[d] += d_land[d];
                        }
                    }
                    let mut decay = 0.45f64;
                    let max_k = (t - 1).min(3);
                    let mut last_coeff = 1.0f64;
                    for k in 1..=max_k {
                        let prev_w = &pref[t - 1 - k];
                        last_coeff += decay;
                        if let Some(ep) = gp.get_mut(prev_w) {
                            for d in 0..3 {
                                ep[d] -= decay * d_land[d];
                            }
                        }
                        decay *= 0.5;
                    }
                    if let Some(el) = gp.get_mut(last_w) {
                        for d in 0..3 {
                            el[d] += last_coeff * d_land[d];
                        }
                    }

                    let p_prev = gal.pos[last_w];
                    let d_adj = dist(&p_prev, &pt);
                    if d_adj < r_min {
                        let inv = if d_adj > 1e-6 { 1.0 / d_adj } else { 1.0 };
                        let c = -1.2 * (r_min - d_adj) * inv;
                        let push = [
                            c * (p_prev[0] - pt[0]),
                            c * (p_prev[1] - pt[1]),
                            c * (p_prev[2] - pt[2]),
                        ];
                        if let Some(e1) = gp.get_mut(last_w) {
                            for d in 0..3 {
                                e1[d] += push[d];
                            }
                        }
                        if let Some(e2) = gp.get_mut(target_w) {
                            for d in 0..3 {
                                e2[d] -= push[d];
                            }
                        }
                    } else if d_adj > 2.2 {
                        let inv = 1.0 / d_adj;
                        let c = 0.35 * (d_adj - 2.2) * inv;
                        let pull = [
                            c * (p_prev[0] - pt[0]),
                            c * (p_prev[1] - pt[1]),
                            c * (p_prev[2] - pt[2]),
                        ];
                        if let Some(e1) = gp.get_mut(last_w) {
                            for d in 0..3 {
                                e1[d] += pull[d];
                            }
                        }
                        if let Some(e2) = gp.get_mut(target_w) {
                            for d in 0..3 {
                                e2[d] -= pull[d];
                            }
                        }
                    }
                }
            }

            // 新星受冻结星系的星系隔离推斥（只推新星，冻结星 1 比特不动！）
            for nw in &new_stars {
                let pn = gal.pos[nw];
                for fw in &frozen_stars {
                    let pf = gal.pos[fw];
                    let d_nf = dist(&pn, &pf);
                    if d_nf < r_gal {
                        let inv = if d_nf > 1e-6 { 1.0 / d_nf } else { 1.0 };
                        let c = -0.25 * (r_gal - d_nf) * inv;
                        let e = gp.get_mut(nw).unwrap();
                        e[0] += c * (pn[0] - pf[0]);
                        e[1] += c * (pn[1] - pf[1]);
                        e[2] += c * (pn[2] - pf[2]);
                    }
                }
            }

            for w in &new_stars {
                let g_p = clip3(gp[w], 4.0);
                let g_v = clip3(gv[w], 4.0);
                let p = gal.pos.get_mut(w).unwrap();
                let v = gal.vel.get_mut(w).unwrap();
                for d in 0..3 {
                    p[d] -= lr * g_p[d];
                    v[d] -= lr * g_v[d];
                }
                *v = clip3(*v, 2.2);
            }
        }

        // 统计新星系召回率
        let mut new_ok = 0usize;
        for s in &bound_sents {
            let pref = &s[..s.len() - 1];
            let true_tail = s.last().unwrap();
            let hits = gal.query_local(pref);
            if hits.first().map(|(w, _, _)| w) == Some(true_tail) {
                new_ok += 1;
            }
        }
        (split_words, new_ok)
    }

    /// 多星身份消歧查询：将表面词展开到其拥有的各星系星点（如 `苹果` -> `苹果` / `苹果#1`），
    /// 仅激活轨迹在局部作用圈内连贯成立的那颗星！
    fn query_multistar(
        gal: &GalaxySpace3D,
        word_stars: &FxHashMap<String, Vec<String>>,
        raw_prefix: &[&str],
    ) -> Vec<(String, String, f64)> {
        let mut combos: Vec<Vec<String>> = vec![Vec::new()];
        for &w in raw_prefix {
            let Some(cands) = word_stars.get(w) else {
                return Vec::new();
            };
            let mut next_combos = Vec::new();
            for c in &combos {
                for sid in cands {
                    let mut nc = c.clone();
                    nc.push(sid.clone());
                    next_combos.push(nc);
                }
            }
            combos = next_combos;
        }
        let mut out = Vec::new();
        for seq in combos {
            let ok = if seq.len() == 1 {
                true
            } else {
                gal.trajectory_min_activation(&seq).unwrap_or(0.0) > 0.0
            };
            if ok {
                let hits = gal.query_local(&seq);
                if let Some((w, sc, _)) = hits.first() {
                    out.push((seq.join("->"), w.clone(), *sc));
                }
            }
        }
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }

    #[test]
    #[ignore]
    fn galaxy_3d_zero_shot_generics_and_multistar_growth_experiment() {
        // 严格分阶段流式训练（寄居蟹铁律：新知识建立在旧知识已冻结的坐标系之上，旧星 0-bit 不动！）：
        // Stage 1：基础事实星系（层级 + 水果 + 封官），训完即 0-bit 冻结！
        // Stage 2：建立在冻结层级坐标之上的「改任」因果规律（只教前 2 组 {学徒,掌柜,见习工,员工}，
        //          绝不提 {助理,经理,实习生,主管,士兵,将军}，也不破坏 Stage 1 的层级偶极坐标！）
        // Stage 3：流式新增「科技」星系（含多义词「苹果」V 型冲突自动长出第二颗星 `苹果#1`）
        let stage1_raw: Vec<(&str, Vec<&str>)> = vec![
            // 层级星系（5 组）
            ("层级", vec!["学徒", "低于", "掌柜"]),
            ("层级", vec!["见习工", "低于", "员工"]),
            ("层级", vec!["助理", "低于", "经理"]),
            ("层级", vec!["实习生", "低于", "主管"]),
            ("层级", vec!["士兵", "低于", "将军"]),
            // 干扰星系：水果
            ("水果", vec!["苹果", "甜", "水果"]),
            ("水果", vec!["橘子", "酸", "水果"]),
            ("水果", vec!["香蕉", "香", "水果"]),
            ("水果", vec!["西瓜", "脆", "水果"]),
            // 干扰星系：封官（一对一事实，不应伪泛化！）
            ("封官", vec!["刘邦", "封", "韩信", "齐王"]),
            ("封官", vec!["刘邦", "封", "彭越", "梁王"]),
            ("封官", vec!["刘邦", "封", "张耳", "赵王"]),
        ];
        let stage2_raw: Vec<(&str, Vec<&str>)> = vec![
            // 改任因果（只教前 2 组！）
            ("改任", vec!["学徒", "改任", "掌柜", "职级", "提高"]),
            ("改任", vec!["见习工", "改任", "员工", "职级", "提高"]),
            ("改任", vec!["掌柜", "改任", "学徒", "职级", "降低"]),
            ("改任", vec!["员工", "改任", "见习工", "职级", "降低"]),
            ("改任", vec!["学徒", "改任", "见习工", "职级", "不变"]),
            ("改任", vec!["掌柜", "改任", "员工", "职级", "不变"]),
        ];
        let stage1_sents: Vec<Vec<String>> = stage1_raw
            .iter()
            .map(|(_, s)| s.iter().map(|w| w.to_string()).collect())
            .collect();
        let stage2_sents: Vec<Vec<String>> = stage2_raw
            .iter()
            .map(|(_, s)| s.iter().map(|w| w.to_string()).collect())
            .collect();
        let mut sents: Vec<Vec<String>> = stage1_sents.clone();
        sents.extend(stage2_sents.iter().cloned());

        let mut word_topic: FxHashMap<String, &'static str> = FxHashMap::default();
        for (tag, s) in stage1_raw.iter().chain(stage2_raw.iter()) {
            for &w in s {
                word_topic.entry(w.to_string()).or_insert(*tag);
            }
        }

        // 零样本盲考题（训练集中从未出现过这些词与「改任 / 职级」的任何共现！）
        let unseen_pos: Vec<(Vec<&str>, &str)> = vec![
            (vec!["助理", "改任", "经理"], "提高"),
            (vec!["实习生", "改任", "主管"], "提高"),
            (vec!["士兵", "改任", "将军"], "提高"),
            (vec!["经理", "改任", "助理"], "降低"),
            (vec!["主管", "改任", "实习生"], "降低"),
            (vec!["将军", "改任", "士兵"], "降低"),
            (vec!["助理", "改任", "实习生"], "不变"),
            (vec!["经理", "改任", "主管"], "不变"),
        ];
        let void_neg: Vec<Vec<&str>> = vec![
            vec!["苹果", "改任", "香蕉"],
            vec!["韩信", "改任", "彭越"],
            vec!["苹果", "改任", "经理"],
            vec!["橘子", "改任", "西瓜"],
        ];

        // 流式 Stage 2 新星系（含多义词「苹果」！）
        let tech_sents: Vec<Vec<String>> = vec![
            vec!["苹果", "发布", "手机", "科技"],
            vec!["华为", "发布", "手机", "科技"],
            vec!["小米", "发布", "手机", "科技"],
            vec!["苹果", "研发", "芯片", "科技"],
        ]
        .into_iter()
        .map(|s| s.into_iter().map(|w| w.to_string()).collect())
        .collect();

        println!("=========================================================================");
        println!("[3D GALAXY GENERICS & MULTISTAR EXP] 3 Seeds (31, 57, 101)");
        println!("=========================================================================");

        let seeds = [31u64, 57, 101];
        for &seed in &seeds {
            let mut cfg = GalaxyConfig::default();
            cfg.seed = seed;
            let mut gal = GalaxySpace3D::new(cfg);
            let t0 = std::time::Instant::now();
            // Stage 1：基础星系（层级 + 水果 + 封官），训完即 0-bit 冻结！
            gal.fit_galaxies(&stage1_sents);
            let mut stage1_bits: FxHashMap<String, ([u64; 3], [u64; 3])> = FxHashMap::default();
            for (w, p) in &gal.pos {
                let v = gal.vel[w];
                stage1_bits.insert(
                    w.clone(),
                    (
                        [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()],
                        [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()],
                    ),
                );
            }
            // Stage 2：在已冻结的 Stage 1 坐标之上流式长出「改任 / 职级 / 提高 / 降低 / 不变」新星（Stage 1 严格 0-bit 不动！）
            {
                let frozen_s1: FxHashSet<String> = gal.pos.keys().cloned().collect();
                let mut new_s2: Vec<String> = Vec::new();
                for s in &stage2_sents {
                    for w in s {
                        if !frozen_s1.contains(w) && !gal.pos.contains_key(w) {
                            gal.pos.insert(
                                w.clone(),
                                [
                                    gal.rng.uniform(-1.5, 1.5),
                                    gal.rng.uniform(-1.5, 1.5),
                                    gal.rng.uniform(-1.5, 1.5),
                                ],
                            );
                            gal.vel.insert(w.clone(), [0.0; 3]);
                            new_s2.push(w.clone());
                        }
                    }
                }
                // 仅更新 Stage 2 新星（Stage 1 全部冻结 0-bit）
                for step in 0..160 {
                    let lr = 0.04 * (1.0 - 0.5 * (step as f64 / 160.0));
                    let mut gp: FxHashMap<String, [f64; 3]> = FxHashMap::default();
                    let mut gv: FxHashMap<String, [f64; 3]> = FxHashMap::default();
                    for w in &new_s2 {
                        gp.insert(w.clone(), [0.0; 3]);
                        gv.insert(w.clone(), [0.0; 3]);
                    }
                    for s in &stage2_sents {
                        for t in 1..s.len() {
                            let pref = &s[..t];
                            let tw = &s[t];
                            let lw = &pref[t - 1];
                            let Some(land) = gal.predict_landing(pref) else {
                                continue;
                            };
                            let pt = gal.pos[tw];
                            let d_land = [
                                2.0 * (land[0] - pt[0]),
                                2.0 * (land[1] - pt[1]),
                                2.0 * (land[2] - pt[2]),
                            ];
                            if let Some(et) = gp.get_mut(tw) {
                                for d in 0..3 {
                                    et[d] -= d_land[d];
                                }
                            }
                            if let Some(ev) = gv.get_mut(lw) {
                                for d in 0..3 {
                                    ev[d] += d_land[d];
                                }
                            }
                            if let Some(el) = gp.get_mut(lw) {
                                for d in 0..3 {
                                    el[d] += d_land[d];
                                }
                            }
                        }
                    }
                    for w in &new_s2 {
                        let g_p = clip3(gp[w], 4.0);
                        let g_v = clip3(gv[w], 4.0);
                        let p = gal.pos.get_mut(w).unwrap();
                        let v = gal.vel.get_mut(w).unwrap();
                        for d in 0..3 {
                            p[d] -= lr * g_p[d];
                            v[d] -= lr * g_v[d];
                        }
                        *v = clip3(*v, 2.2);
                    }
                }
            }
            // 核验 Stage 1 全部星点在 Stage 2 学习后仍严格 0-bit 未改！
            for (w, (op, ov)) in &stage1_bits {
                let np = gal.pos[w];
                let nv = gal.vel[w];
                assert_eq!([np[0].to_bits(), np[1].to_bits(), np[2].to_bits()], *op);
                assert_eq!([nv[0].to_bits(), nv[1].to_bits(), nv[2].to_bits()], *ov);
            }
            let templates = discover_generic_templates(&gal, &sents);
            let ms = t0.elapsed().as_millis();

            // 检查自动抽象出的泛型模板数量与汇聚/非汇聚区分
            let conv_cnt = templates.iter().filter(|t| t.is_convergent).count();
            let nonconv_cnt = templates.iter().filter(|t| !t.is_convergent).count();

            // 1. 零样本盲考（8 题：3 升 + 3 降 + 2 平级）
            let mut zs_ok = 0usize;
            let mut zs_details = Vec::new();
            for (q, expected) in &unseen_pos {
                let qv: Vec<String> = q.iter().map(|w| w.to_string()).collect();
                let mut best: Option<(Vec<String>, String, f64, f64)> = None;
                for tmpl in &templates {
                    if let Some((anchors, hits)) = tmpl.query_generic(&gal, &qv) {
                        if let Some((oc, sc, err)) = hits.first() {
                            if best.as_ref().map(|b| *sc > b.2).unwrap_or(true) {
                                best = Some((anchors, oc.clone(), *sc, *err));
                            }
                        }
                    }
                }
                let pred = best
                    .as_ref()
                    .map(|(_, o, _, _)| o.as_str())
                    .unwrap_or("<VOID>");
                if pred == *expected {
                    zs_ok += 1;
                }
                zs_details.push((q.join(" "), *expected, best));
            }

            // 2. 跨星系防幻觉反证（4 题：必须全部落入虚空 0.0！）
            let mut void_ok = 0usize;
            for q in &void_neg {
                let qv: Vec<String> = q.iter().map(|w| w.to_string()).collect();
                let mut any_hit = false;
                for tmpl in &templates {
                    if let Some((_, hits)) = tmpl.query_generic(&gal, &qv) {
                        if !hits.is_empty() {
                            any_hit = true;
                        }
                    }
                }
                if !any_hit {
                    void_ok += 1;
                }
            }

            // 3. 零样本泛型查询的严格 SE(3) 刚体旋转 + 平移不变性验证
            let rot: [[f64; 3]; 3] = [
                [0.36, -0.48, 0.80],
                [0.80, 0.60, 0.00],
                [-0.48, 0.64, 0.60],
            ];
            let trans = [-23.7, 51.2, -14.4];
            let mut gal_se3 = gal.clone();
            for (_, p) in gal_se3.pos.iter_mut() {
                let old_p = *p;
                *p = [
                    rot[0][0] * old_p[0] + rot[0][1] * old_p[1] + rot[0][2] * old_p[2] + trans[0],
                    rot[1][0] * old_p[0] + rot[1][1] * old_p[1] + rot[1][2] * old_p[2] + trans[1],
                    rot[2][0] * old_p[0] + rot[2][1] * old_p[1] + rot[2][2] * old_p[2] + trans[2],
                ];
            }
            let templates_se3: Vec<GenericConstellationTemplate> =
                templates.iter().map(|t| t.transform_se3(&rot)).collect();
            let mut max_se3_err = 0.0f64;
            for (q, _) in &unseen_pos {
                let qv: Vec<String> = q.iter().map(|w| w.to_string()).collect();
                for (t1, t2) in templates.iter().zip(templates_se3.iter()) {
                    let s1 = t1
                        .query_generic(&gal, &qv)
                        .and_then(|(_, h)| h.first().map(|x| x.1))
                        .unwrap_or(0.0);
                    let s2 = t2
                        .query_generic(&gal_se3, &qv)
                        .and_then(|(_, h)| h.first().map(|x| x.1))
                        .unwrap_or(0.0);
                    max_se3_err = max_se3_err.max((s1 - s2).abs());
                }
            }
            assert!(
                max_se3_err < 1e-11,
                "Generic SE(3) invariance violated: {}",
                max_se3_err
            );

            // 4. 流式 0 遗忘 + 多义词「苹果」V 型冲突自动分星（3D -> 6D）！
            let mut snapshot_bits: FxHashMap<String, ([u64; 3], [u64; 3])> = FxHashMap::default();
            let mut word_stars: FxHashMap<String, Vec<String>> = FxHashMap::default();
            let mut frozen_cooccur: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
            for (w, p) in &gal.pos {
                let v = gal.vel[w];
                snapshot_bits.insert(
                    w.clone(),
                    (
                        [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()],
                        [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()],
                    ),
                );
                word_stars.insert(w.clone(), vec![w.clone()]);
            }
            for s in &sents {
                for i in 0..s.len() {
                    for j in 0..s.len() {
                        if i != j {
                            frozen_cooccur
                                .entry(s[i].clone())
                                .or_default()
                                .insert(s[j].clone());
                        }
                    }
                }
            }

            let (splits, tech_ok) = stream_grow_with_zero_forgetting(
                &mut gal,
                &mut word_stars,
                &frozen_cooccur,
                &tech_sents,
            );
            // 逐比特核验所有 Stage 1 旧星（含水果星系「苹果」）严格 0-bit 未改！
            let mut bit_mutated = 0usize;
            for (w, (old_p, old_v)) in &snapshot_bits {
                let np = gal.pos[w];
                let nv = gal.vel[w];
                let cur_p = [np[0].to_bits(), np[1].to_bits(), np[2].to_bits()];
                let cur_v = [nv[0].to_bits(), nv[1].to_bits(), nv[2].to_bits()];
                if cur_p != *old_p || cur_v != *old_v {
                    bit_mutated += 1;
                }
            }
            let apple_sep = dist(&gal.pos["苹果"], &gal.pos["苹果#1"]);
            let q_fruit = query_multistar(&gal, &word_stars, &["苹果", "甜"]);
            let q_tech = query_multistar(&gal, &word_stars, &["苹果", "发布", "手机"]);
            let q_chip = query_multistar(&gal, &word_stars, &["苹果", "研发", "芯片"]);
            let q_cross_void = query_multistar(&gal, &word_stars, &["苹果", "甜", "手机"]);

            println!(
                "  seed={} | time={}ms | tmpl(conv={},1to1={}) | zero_shot={}/{} | void_rej={}/{} | SE(3)_err={:.2e}",
                seed,
                ms,
                conv_cnt,
                nonconv_cnt,
                zs_ok,
                unseen_pos.len(),
                void_ok,
                void_neg.len(),
                max_se3_err
            );
            println!(
                "    stream_grow: splits={:?} | bit_mutated={} | tech_recall={}/{} | dist(苹果#0,苹果#1)={:.2}",
                splits,
                bit_mutated,
                tech_ok,
                tech_sents.len(),
                apple_sep
            );
            println!(
                "    multistar: [苹果 甜]->{:?} | [苹果 发布 手机]->{:?} | [苹果 研发 芯片]->{:?} | [苹果 甜 手机]->{:?}",
                q_fruit.first().map(|x| (&x.0, &x.1)),
                q_tech.first().map(|x| (&x.0, &x.1)),
                q_chip.first().map(|x| (&x.0, &x.1)),
                q_cross_void.first().map(|x| (&x.0, &x.1)),
            );

            if zs_ok < unseen_pos.len() {
                for (q, exp, best) in &zs_details {
                    let pred = best.as_ref().map(|(_, o, _, _)| o.as_str()).unwrap_or("<VOID>");
                    if pred != *exp {
                        println!("      [miss seed={}] q=[{}] -> {} (exp={})", seed, q, pred, exp);
                    }
                }
            }
            if seed == 31 {
                println!("    [SEED=31 ZERO-SHOT DETAILS]");
                for (q, exp, best) in &zs_details {
                    if let Some((anc, oc, sc, err)) = best {
                        println!(
                            "      q=[{}] -> {:?} {} (exp={}, score={:.2}, axis_err={:.2})",
                            q, anc, oc, exp, sc, err
                        );
                    } else {
                        println!("      q=[{}] -> <VOID> (exp={})", q, exp);
                    }
                }
                // 打印 5 组层级位移向量在「提高」因果轴上的真实投影值（直观看到平行位移泛型的几何本质！）
                if let Some(conv_t) = templates.iter().find(|t| t.is_convergent) {
                    if let Some(up_oc) = conv_t.outcomes.iter().find(|o| o.outcome == "提高") {
                        println!(
                            "    [SEED=31 PARALLEL DISPLACEMENT PROJECTIONS along axis_提高={:.2?}]",
                            up_oc.axis
                        );
                        for (a, b, seen_tag) in [
                            ("学徒", "掌柜", "已教"),
                            ("见习工", "员工", "已教"),
                            ("助理", "经理", "零样本!"),
                            ("实习生", "主管", "零样本!"),
                            ("士兵", "将军", "零样本!"),
                            ("经理", "助理", "零样本反序!"),
                            ("助理", "实习生", "零样本同级!"),
                        ] {
                            let delta = sub3(&gal.pos[b], &gal.pos[a]);
                            let proj = dot3(&up_oc.axis, &delta);
                            println!("      {} -> {} ({}) : proj={:+.2}", a, b, seen_tag, proj);
                        }
                    }
                }
                // 输出带科技分星的新星图 JSON（供交互式 3D 星图可视化）
                println!("\n[SEED=31 GENERICS_MULTISTAR_JSON]");
                let mut all_w: Vec<String> = gal.pos.keys().cloned().collect();
                all_w.sort();
                print!("[");
                for (i, w) in all_w.iter().enumerate() {
                    let p = gal.pos[w];
                    let tag = word_topic
                        .get(w)
                        .copied()
                        .unwrap_or("科技");
                    if i > 0 {
                        print!(",");
                    }
                    print!(
                        "{{\"w\":\"{}\",\"g\":\"{}\",\"x\":{:.3},\"y\":{:.3},\"z\":{:.3}}}",
                        w, tag, p[0], p[1], p[2]
                    );
                }
                println!("]");
            }

            assert_eq!(bit_mutated, 0, "0-bit forgetting violated!");
        }
    }

    // =========================================================================
    // 实验三：真实全量脏语料压力测试（233 句真实语料 + 64 维海马体切词 + 双条件 R_0 对照
    //       + 单空间极限容量 vs 3 阶段 0-bit 流式分星 + 30 句零曝光 holdout + 潜伏关系节点近邻审计）
    // =========================================================================

    use crate::hippocampus_v2::encoder::AttentionMode;
    use crate::hippocampus_v2::{HippocampusV2, HippocampusV2Config};

    fn load_real_clauses(path: &str) -> Vec<String> {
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

    fn load_real_lead_clauses(path: &str) -> Vec<String> {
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

    fn tokenize_content(hippo: &HippocampusV2, text: &str) -> Vec<String> {
        hippo
            .read_sentence(text)
            .tokens
            .into_iter()
            .filter(|t| !t.is_empty() && t != "。" && t != "，")
            .collect()
    }

    /// 复用与 relation_v2 完全一致的无超参双条件 R_0 虚词检测（b_w >= 1.40 && d_w >= 1.40，零停用词表！）
    fn detect_r0_dual_condition(sents: &[Vec<String>]) -> (FxHashSet<String>, FxHashMap<String, f64>) {
        let mut df: FxHashMap<String, usize> = FxHashMap::default();
        let mut nb_counts: FxHashMap<String, FxHashMap<String, usize>> = FxHashMap::default();
        for s in sents {
            let uniq: FxHashSet<&String> = s.iter().collect();
            for &w in &uniq {
                *df.entry(w.clone()).or_insert(0) += 1;
            }
            for i in 0..s.len() {
                let ent = nb_counts.entry(s[i].clone()).or_default();
                if i > 0 {
                    *ent.entry(s[i - 1].clone()).or_insert(0) += 1;
                }
                if i + 1 < s.len() {
                    *ent.entry(s[i + 1].clone()).or_insert(0) += 1;
                }
            }
        }
        let n_words = df.len().max(1) as f64;
        let mean_df = df.values().sum::<usize>() as f64 / n_words;
        let mut eff_map: FxHashMap<String, f64> = FxHashMap::default();
        let mut sum_eff = 0.0f64;
        for (w, nbs) in &nb_counts {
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
        let thresh = 1.40f64; // 与 relation_v2 pos_margin 严格一致，零新超参
        let mut r0 = FxHashSet::default();
        let mut b_map = FxHashMap::default();
        for (w, &c) in &df {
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
            b_map.insert(w.clone(), bw);
            if bw >= thresh && dw >= thresh {
                r0.insert(w.clone());
            }
        }
        (r0, b_map)
    }

    fn strip_r0_with_deficit(
        sent: &[String],
        r0: &FxHashSet<String>,
        b_map: &FxHashMap<String, f64>,
    ) -> Vec<String> {
        if r0.is_empty() {
            return sent.to_vec();
        }
        let mut keep: Vec<bool> = sent.iter().map(|w| !r0.contains(w)).collect();
        while keep.iter().filter(|&&k| k).count() < 2 {
            let best = sent
                .iter()
                .enumerate()
                .filter(|(i, _)| !keep[*i])
                .min_by(|(_, a), (_, b)| {
                    let ba = b_map.get(*a).copied().unwrap_or(0.0);
                    let bb = b_map.get(*b).copied().unwrap_or(0.0);
                    ba.total_cmp(&bb).then_with(|| a.cmp(b))
                })
                .map(|(i, _)| i);
            let Some(idx) = best else { break };
            let w = &sent[idx];
            for (i, t) in sent.iter().enumerate() {
                if t == w {
                    keep[i] = true;
                }
            }
        }
        sent.iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_, w)| w.clone())
            .collect()
    }

    /// 紧凑数组索引版 3D 星座空间（完全相同物理定律，内层零 HashMap 查询，专用于 200+ 真实语料高速压测）
    struct FastGalaxy3D {
        action_radius: f64,
        min_word_sep: f64,
        galaxy_sep_radius: f64,
        rng: Rng,
        names: Vec<String>,
        id_of: FxHashMap<String, usize>,
        pos: Vec<[f64; 3]>,
        vel: Vec<[f64; 3]>,
        frozen: Vec<bool>,
    }

    impl FastGalaxy3D {
        fn new(seed: u64) -> Self {
            Self {
                action_radius: 1.25,
                min_word_sep: 0.70,
                galaxy_sep_radius: 4.50,
                rng: Rng::new(seed),
                names: Vec::new(),
                id_of: FxHashMap::default(),
                pos: Vec::new(),
                vel: Vec::new(),
                frozen: Vec::new(),
            }
        }

        fn ensure_star(&mut self, name: &str, init_center: [f64; 3], spread: f64) -> usize {
            if let Some(&id) = self.id_of.get(name) {
                return id;
            }
            let id = self.names.len();
            self.names.push(name.to_string());
            self.id_of.insert(name.to_string(), id);
            self.pos.push([
                init_center[0] + self.rng.uniform(-spread, spread),
                init_center[1] + self.rng.uniform(-spread, spread),
                init_center[2] + self.rng.uniform(-spread, spread),
            ]);
            self.vel.push([
                self.rng.uniform(-0.35, 0.35),
                self.rng.uniform(-0.35, 0.35),
                self.rng.uniform(-0.35, 0.35),
            ]);
            self.frozen.push(false);
            id
        }

        #[inline]
        fn predict_landing_ids(&self, pref: &[usize]) -> [f64; 3] {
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

        fn query_local_ids(&self, pref: &[usize]) -> Vec<(usize, f64, f64)> {
            if pref.is_empty() {
                return Vec::new();
            }
            let land = self.predict_landing_ids(pref);
            let last = *pref.last().unwrap();
            let r = self.action_radius;
            let r2 = r * r;
            let mut hits = Vec::new();
            for u in 0..self.pos.len() {
                if u == last {
                    continue;
                }
                let d2 = dist_sq(&land, &self.pos[u]);
                if d2 < r2 {
                    let d = d2.sqrt();
                    hits.push((u, (r - d) * (r - d), d));
                }
            }
            hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            hits
        }

        fn trajectory_min_act_ids(&self, seq: &[usize]) -> f64 {
            if seq.len() < 2 {
                return 0.0;
            }
            let r = self.action_radius;
            let mut min_s = f64::INFINITY;
            for t in 1..seq.len() {
                let land = self.predict_landing_ids(&seq[..t]);
                let d = dist(&land, &self.pos[seq[t]]);
                let s = if d < r { (r - d) * (r - d) } else { 0.0 };
                if s < min_s {
                    min_s = s;
                }
            }
            min_s
        }

        fn fit_batch(&mut self, sents: &[Vec<String>], steps: usize, init_center: [f64; 3]) {
            let mut id_sents: Vec<Vec<usize>> = Vec::with_capacity(sents.len());
            for s in sents {
                if s.len() < 2 {
                    continue;
                }
                let ids: Vec<usize> = s
                    .iter()
                    .map(|w| self.ensure_star(w, init_center, 2.2))
                    .collect();
                id_sents.push(ids);
            }
            let n = self.pos.len();
            let mut cooccur: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
            let mut dir_edges: FxHashSet<(usize, usize)> = FxHashSet::default();
            let mut pos_next: FxHashMap<Vec<usize>, FxHashSet<usize>> = FxHashMap::default();
            for s in &id_sents {
                for i in 0..s.len() {
                    for j in 0..s.len() {
                        if i != j {
                            cooccur[s[i]].insert(s[j]);
                        }
                    }
                }
                for t in 1..s.len() {
                    dir_edges.insert((s[t - 1], s[t]));
                    pos_next.entry(s[..t].to_vec()).or_default().insert(s[t]);
                }
            }

            // 预计算需要跨星系隔离推斥的无关星对（既不共现、又不共享公共枢纽星）
            let mut gal_rep_pairs: Vec<(usize, usize)> = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    if self.frozen[i] && self.frozen[j] {
                        continue;
                    }
                    if cooccur[i].contains(&j) {
                        continue;
                    }
                    let share_hub = cooccur[i].iter().any(|h| cooccur[j].contains(h));
                    if !share_hub {
                        gal_rep_pairs.push((i, j));
                    }
                }
            }

            let r_act = self.action_radius;
            let r_act2 = r_act * r_act;
            let r_min = self.min_word_sep;
            let r_gal = self.galaxy_sep_radius;
            let r_gal2 = r_gal * r_gal;

            // 当词数放大到 200+ 时，单颗星承受的跨星系推斥邻居变多，保持温和系数防盖过轨迹引力
            let gal_rep_w = if n > 100 { 0.08 } else { 0.16 };

            let mut gp = vec![[0.0f64; 3]; n];
            let mut gv = vec![[0.0f64; 3]; n];

            for step in 0..steps {
                let lr = 0.045 * (1.0 - 0.55 * (step as f64 / steps as f64));
                for x in &mut gp {
                    *x = [0.0; 3];
                }
                for x in &mut gv {
                    *x = [0.0; 3];
                }

                for s in &id_sents {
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
                        if !self.frozen[tw] {
                            gp[tw][0] -= d_land[0];
                            gp[tw][1] -= d_land[1];
                            gp[tw][2] -= d_land[2];
                        }

                        // 短程局部斥力（r_act 外严格 0！）
                        let valid = &pos_next[pref];
                        for u in 0..n {
                            if u == lw || valid.contains(&u) {
                                continue;
                            }
                            let pu = self.pos[u];
                            let d2 = dist_sq(&land, &pu);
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
                                if !self.frozen[u] {
                                    gp[u][0] -= px;
                                    gp[u][1] -= py;
                                    gp[u][2] -= pz;
                                }
                            }
                        }

                        if !self.frozen[lw] {
                            gv[lw][0] += d_land[0];
                            gv[lw][1] += d_land[1];
                            gv[lw][2] += d_land[2];
                        }
                        let mut decay = 0.45f64;
                        let max_k = (t - 1).min(3);
                        let mut last_coeff = 1.0f64;
                        for k in 1..=max_k {
                            let pw = pref[t - 1 - k];
                            last_coeff += decay;
                            if !self.frozen[pw] {
                                gp[pw][0] -= decay * d_land[0];
                                gp[pw][1] -= decay * d_land[1];
                                gp[pw][2] -= decay * d_land[2];
                            }
                            decay *= 0.5;
                        }
                        if !self.frozen[lw] {
                            gp[lw][0] += last_coeff * d_land[0];
                            gp[lw][1] += last_coeff * d_land[1];
                            gp[lw][2] += last_coeff * d_land[2];
                        }

                        // 相邻星距保持 [r_min, 2.2]
                        let p_prev = self.pos[lw];
                        let d_adj = dist(&p_prev, &pt);
                        if d_adj < r_min {
                            let inv = if d_adj > 1e-6 { 1.0 / d_adj } else { 1.0 };
                            let c = -1.2 * (r_min - d_adj) * inv;
                            let px = c * (p_prev[0] - pt[0]);
                            let py = c * (p_prev[1] - pt[1]);
                            let pz = c * (p_prev[2] - pt[2]);
                            if !self.frozen[lw] {
                                gp[lw][0] += px;
                                gp[lw][1] += py;
                                gp[lw][2] += pz;
                            }
                            if !self.frozen[tw] {
                                gp[tw][0] -= px;
                                gp[tw][1] -= py;
                                gp[tw][2] -= pz;
                            }
                        } else if d_adj > 2.2 {
                            let c = 0.35 * (d_adj - 2.2) / d_adj;
                            let px = c * (p_prev[0] - pt[0]);
                            let py = c * (p_prev[1] - pt[1]);
                            let pz = c * (p_prev[2] - pt[2]);
                            if !self.frozen[lw] {
                                gp[lw][0] += px;
                                gp[lw][1] += py;
                                gp[lw][2] += pz;
                            }
                            if !self.frozen[tw] {
                                gp[tw][0] -= px;
                                gp[tw][1] -= py;
                                gp[tw][2] -= pz;
                            }
                        }

                        // 非对称星盘偶极流向
                        if !dir_edges.contains(&(tw, lw)) {
                            let vt = self.vel[tw];
                            let vn = norm3(&vt);
                            if vn > 0.15 {
                                let et = [vt[0] / vn, vt[1] / vn, vt[2] / vn];
                                let rel = [pt[0] - p_prev[0], pt[1] - p_prev[1], pt[2] - p_prev[2]];
                                let axial = rel[0] * et[0] + rel[1] * et[1] + rel[2] * et[2];
                                let err = axial - vn.max(1.25);
                                let c = 0.50 * err;
                                if !self.frozen[lw] {
                                    gp[lw][0] -= c * et[0];
                                    gp[lw][1] -= c * et[1];
                                    gp[lw][2] -= c * et[2];
                                }
                                if !self.frozen[tw] {
                                    gp[tw][0] += c * et[0];
                                    gp[tw][1] += c * et[1];
                                    gp[tw][2] += c * et[2];
                                }
                            }
                        }
                    }
                }

                // 跨星系隔离短程推斥（超出 r_gal 严格 0！）
                for &(i, j) in &gal_rep_pairs {
                    let pi = self.pos[i];
                    let pj = self.pos[j];
                    let d2 = dist_sq(&pi, &pj);
                    if d2 < r_gal2 {
                        let d_ij = d2.sqrt();
                        let inv = if d_ij > 1e-6 { 1.0 / d_ij } else { 1.0 };
                        let c = -gal_rep_w * (r_gal - d_ij) * inv;
                        let px = c * (pi[0] - pj[0]);
                        let py = c * (pi[1] - pj[1]);
                        let pz = c * (pi[2] - pj[2]);
                        if !self.frozen[i] {
                            gp[i][0] += px;
                            gp[i][1] += py;
                            gp[i][2] += pz;
                        }
                        if !self.frozen[j] {
                            gp[j][0] -= px;
                            gp[j][1] -= py;
                            gp[j][2] -= pz;
                        }
                    }
                }

                for u in 0..n {
                    if self.frozen[u] {
                        continue;
                    }
                    let g_p = clip3(gp[u], 4.0);
                    let g_v = clip3(gv[u], 4.0);
                    self.pos[u][0] -= lr * g_p[0];
                    self.pos[u][1] -= lr * g_p[1];
                    self.pos[u][2] -= lr * g_p[2];
                    self.vel[u][0] -= lr * g_v[0];
                    self.vel[u][1] -= lr * g_v[1];
                    self.vel[u][2] -= lr * g_v[2];
                    self.vel[u] = clip3(self.vel[u], 2.2);
                }
            }
        }

        fn freeze_all(&mut self) {
            for f in &mut self.frozen {
                *f = true;
            }
        }

        fn snapshot_bits(&self) -> Vec<([u64; 3], [u64; 3])> {
            (0..self.pos.len())
                .map(|i| {
                    (
                        [
                            self.pos[i][0].to_bits(),
                            self.pos[i][1].to_bits(),
                            self.pos[i][2].to_bits(),
                        ],
                        [
                            self.vel[i][0].to_bits(),
                            self.vel[i][1].to_bits(),
                            self.vel[i][2].to_bits(),
                        ],
                    )
                })
                .collect()
        }

        fn count_prefix_mutations(&self, snap: &[([u64; 3], [u64; 3])]) -> usize {
            let mut m = 0usize;
            for (i, (op, ov)) in snap.iter().enumerate() {
                let cp = [
                    self.pos[i][0].to_bits(),
                    self.pos[i][1].to_bits(),
                    self.pos[i][2].to_bits(),
                ];
                let cv = [
                    self.vel[i][0].to_bits(),
                    self.vel[i][1].to_bits(),
                    self.vel[i][2].to_bits(),
                ];
                if cp != *op || cv != *ov {
                    m += 1;
                }
            }
            m
        }

        fn eval_tail_recall(
            &self,
            sents: &[Vec<String>],
            word_stars: &FxHashMap<String, Vec<String>>,
        ) -> (usize, usize, Vec<(String, String, String)>) {
            let mut ok = 0usize;
            let mut tot = 0usize;
            let mut misses = Vec::new();
            for s in sents {
                if s.len() < 2 {
                    continue;
                }
                tot += 1;
                let pref = &s[..s.len() - 1];
                let true_tail = s.last().unwrap();
                let hits = self.query_multistar_words(pref, word_stars);
                let pred = hits
                    .first()
                    .map(|(w, _, _)| base_word(w).to_string())
                    .unwrap_or_else(|| "<VOID>".to_string());
                if &pred == true_tail {
                    ok += 1;
                } else if misses.len() < 6 {
                    misses.push((pref.join(" "), true_tail.clone(), pred));
                }
            }
            (ok, tot, misses)
        }

        fn query_multistar_words(
            &self,
            raw_prefix: &[String],
            word_stars: &FxHashMap<String, Vec<String>>,
        ) -> Vec<(String, f64, f64)> {
            // 贪心束扩展避免长句笛卡尔爆炸：只保留前一步轨迹连贯激活 (> 0) 的星链！
            let Some(first_cands) = word_stars.get(&raw_prefix[0]) else {
                return Vec::new();
            };
            let mut chains: Vec<Vec<usize>> = first_cands
                .iter()
                .filter_map(|sid| self.id_of.get(sid).copied().map(|id| vec![id]))
                .collect();
            for w in &raw_prefix[1..] {
                let Some(cands) = word_stars.get(w) else {
                    return Vec::new();
                };
                let mut next_chains = Vec::new();
                for ch in &chains {
                    let land = self.predict_landing_ids(ch);
                    for sid in cands {
                        if let Some(&id) = self.id_of.get(sid) {
                            let d = dist(&land, &self.pos[id]);
                            if d < self.action_radius {
                                let mut nc = ch.clone();
                                nc.push(id);
                                next_chains.push(nc);
                            }
                        }
                    }
                }
                if next_chains.is_empty() {
                    return Vec::new();
                }
                chains = next_chains;
            }
            let mut out: Vec<(String, f64, f64)> = Vec::new();
            for ch in chains {
                for (u, sc, d) in self.query_local_ids(&ch) {
                    out.push((self.names[u].clone(), sc, d));
                }
            }
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out
        }
    }

    fn base_word(star_id: &str) -> &str {
        star_id.split('#').next().unwrap_or(star_id)
    }

    #[test]
    #[ignore]
    fn galaxy_3d_real_corpus_stress_test() {
        let s1_raw_all = load_real_clauses("../data/event_stories.txt");
        let s1_raw: Vec<String> = s1_raw_all.into_iter().take(80).collect();
        let s2_raw = load_real_clauses("../data/self_explanation.txt");
        let s3_paras: Vec<String> = std::fs::read_to_string("../data/transfer_stories.txt")
            .expect("read transfer_stories.txt")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let holdout_leads = load_real_lead_clauses("../data/event_holdout.txt");

        let mut hippo_train = Vec::new();
        hippo_train.extend(s1_raw.iter().cloned());
        hippo_train.extend(s2_raw.iter().cloned());

        println!("=========================================================================");
        println!(
            "[REAL CORPUS 3D GALAXY STRESS TEST] S1={} S2={} S3_paras={} Holdout_leads={} (3 seeds)",
            s1_raw.len(),
            s2_raw.len(),
            s3_paras.len(),
            holdout_leads.len()
        );
        println!("=========================================================================");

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

        let seeds = [31u64, 57, 101];
        for &seed in &seeds {
            let mut hcfg = HippocampusV2Config::default();
            hcfg.encoder_cfg.attn_mode = AttentionMode::SparseReLuSq;
            hcfg.encoder_cfg.seed = seed;
            let mut hippo = HippocampusV2::new(hcfg);
            let _ = hippo.train_foundation(&hippo_train, 12);
            // 独立精准分词强化（自然语料频次 + 截断前缀一致增强，零外部词典！）
            let mut seg_corpus = hippo_train.clone();
            for p in &s3_paras {
                for part in p.split('。') {
                    let t = part.trim();
                    if t.chars().count() >= 4 {
                        seg_corpus.push(format!("{}。", t));
                    }
                }
            }
            let seg_acc = hippo.train_segmentation_standalone(&seg_corpus, 24);
            for p in &s3_paras {
                for part in p.split('。') {
                    let t = part.trim();
                    if t.chars().count() >= 4 {
                        hippo.memorize_new_sentence(&format!("{}。", t));
                    }
                }
            }
            let _ = seg_acc;

            let s1_tok: Vec<Vec<String>> = s1_raw.iter().map(|s| tokenize_content(&hippo, s)).collect();
            let s2_tok: Vec<Vec<String>> = s2_raw.iter().map(|s| tokenize_content(&hippo, s)).collect();
            let s3_tok: Vec<Vec<String>> = s3_paras
                .iter()
                .map(|p| tokenize_content(&hippo, p))
                .collect();
            let holdout_tok: Vec<Vec<String>> = holdout_leads
                .iter()
                .map(|s| tokenize_content(&hippo, s))
                .collect();

            let mut all_tok = Vec::new();
            all_tok.extend(s1_tok.iter().cloned());
            all_tok.extend(s2_tok.iter().cloned());
            all_tok.extend(s3_tok.iter().cloned());

            let (r0_vocab, b_map) = detect_r0_dual_condition(&all_tok);
            let mut r0_sorted: Vec<String> = r0_vocab.iter().cloned().collect();
            r0_sorted.sort();

            println!("\n--- SEED={} (auto R_0={:?}) ---", seed, r0_sorted);

            // =================================================================
            // 模式 A：单空间全量压测（233 句全丢进同 1 个 3D 空间，零预分房，对比 r0=false vs true）
            // =================================================================
            for use_r0 in [false, true] {
                let empty_r0 = FxHashSet::default();
                let r0_ref = if use_r0 { &r0_vocab } else { &empty_r0 };
                let s1_f: Vec<Vec<String>> = s1_tok
                    .iter()
                    .map(|s| strip_r0_with_deficit(s, r0_ref, &b_map))
                    .collect();
                let s2_f: Vec<Vec<String>> = s2_tok
                    .iter()
                    .map(|s| strip_r0_with_deficit(s, r0_ref, &b_map))
                    .collect();
                let s3_f: Vec<Vec<String>> = s3_tok
                    .iter()
                    .map(|s| strip_r0_with_deficit(s, r0_ref, &b_map))
                    .collect();
                let mut all_f = Vec::new();
                all_f.extend(s1_f.iter().cloned());
                all_f.extend(s2_f.iter().cloned());
                all_f.extend(s3_f.iter().cloned());

                let t0 = std::time::Instant::now();
                let mut gal = FastGalaxy3D::new(seed);
                gal.fit_batch(&all_f, 320, [0.0, 0.0, 0.0]);
                let ms = t0.elapsed().as_millis();

                let mut ws: FxHashMap<String, Vec<String>> = FxHashMap::default();
                for name in &gal.names {
                    ws.insert(name.clone(), vec![name.clone()]);
                }
                let (s1_ok, s1_tot, s1_miss) = gal.eval_tail_recall(&s1_f, &ws);
                let (s2_ok, s2_tot, s2_miss) = gal.eval_tail_recall(&s2_f, &ws);
                let (s3_ok, s3_tot, s3_miss) = gal.eval_tail_recall(&s3_f, &ws);

                // 统计 30 句零曝光 holdout 虚空拒答率
                let mut hold_void = 0usize;
                for hs in &holdout_tok {
                    let hf = strip_r0_with_deficit(hs, r0_ref, &b_map);
                    if hf.len() < 2 {
                        continue;
                    }
                    let pref = &hf[..hf.len() - 1];
                    if gal.query_multistar_words(pref, &ws).is_empty() {
                        hold_void += 1;
                    }
                }

                // 计算自然分团比（按首现阶段归属统计 intra vs inter，训练完全无标签）
                let mut stage_tag: FxHashMap<String, &'static str> = FxHashMap::default();
                for s in &s1_f {
                    for w in s {
                        stage_tag.entry(w.clone()).or_insert("事件");
                    }
                }
                for s in &s2_f {
                    for w in s {
                        let tag = if s.iter().any(|t| t == "气温" || t == "冰层" || t == "太阳" || t == "湖面") {
                            "物理"
                        } else if s.iter().any(|t| t == "职位" || t == "权力" || t == "利益" || t == "高兴") {
                            "职场"
                        } else {
                            "历史"
                        };
                        stage_tag.entry(w.clone()).or_insert(tag);
                    }
                }
                for s in &s3_f {
                    for w in s {
                        stage_tag.entry(w.clone()).or_insert("改任");
                    }
                }
                let mut intra_s = 0.0;
                let mut intra_c = 0usize;
                let mut inter_s = 0.0;
                let mut inter_c = 0usize;
                for i in 0..gal.names.len() {
                    for j in (i + 1)..gal.names.len() {
                        let d = dist(&gal.pos[i], &gal.pos[j]);
                        if stage_tag[&gal.names[i]] == stage_tag[&gal.names[j]] {
                            intra_s += d;
                            intra_c += 1;
                        } else {
                            inter_s += d;
                            inter_c += 1;
                        }
                    }
                }
                let intra_d = intra_s / intra_c.max(1) as f64;
                let inter_d = inter_s / inter_c.max(1) as f64;

                println!(
                    "  [ModeA SingleSpace r0={:<5}] time={}ms stars={} | ret S1:{}/{}({:.1}%) S2:{}/{}({:.1}%) S3:{}/{}({:.1}%) | intra={:.2} inter={:.2}({:.2}x) | holdout_void={}/{}",
                    use_r0,
                    ms,
                    gal.names.len(),
                    s1_ok,
                    s1_tot,
                    100.0 * s1_ok as f64 / s1_tot.max(1) as f64,
                    s2_ok,
                    s2_tot,
                    100.0 * s2_ok as f64 / s2_tot.max(1) as f64,
                    s3_ok,
                    s3_tot,
                    100.0 * s3_ok as f64 / s3_tot.max(1) as f64,
                    intra_d,
                    inter_d,
                    inter_d / intra_d.max(1e-9),
                    hold_void,
                    holdout_tok.len()
                );

                if seed == 31 && use_r0 {
                    println!("    [ModeA seed=31 r0=true Sample Misses] S1:{:?} S2:{:?} S3:{:?}", s1_miss.first(), s2_miss.first(), s3_miss.first());
                    println!("    [ModeA seed=31 r0=true Block-3 Probes]");
                    for (tag, qtext) in &probes {
                        let qtok = strip_r0_with_deficit(&tokenize_content(&hippo, qtext), r0_ref, &b_map);
                        // 2-step rollout
                        let mut chain = qtok.clone();
                        let mut derived = Vec::new();
                        for _ in 0..3 {
                            let hits = gal.query_multistar_words(&chain, &ws);
                            if let Some((w, sc, d)) = hits.first() {
                                derived.push(format!("{}({:.2},d={:.2})", w, sc, d));
                                chain.push(w.clone());
                            } else {
                                break;
                            }
                        }
                        println!("      [{}] tok={:?} -> {:?}", tag, qtok, derived);
                    }
                    // 审计潜伏关系节点在 3D 空间里的真实最近邻！
                    println!("    [ModeA seed=31 r0=true Latent Relation-Node 3D Nearest Neighbors]");
                    for kw in ["封", "升高", "降低", "上升", "下降", "增大", "减小", "改任", "提高"] {
                        if let Some(&id) = gal.id_of.get(kw) {
                            let mut nbs: Vec<(f64, &str)> = (0..gal.names.len())
                                .filter(|&j| j != id)
                                .map(|j| (dist(&gal.pos[id], &gal.pos[j]), gal.names[j].as_str()))
                                .collect();
                            nbs.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let top5: Vec<String> = nbs
                                .iter()
                                .take(5)
                                .map(|(d, w)| format!("{}({:.2})", w, d))
                                .collect();
                            println!("      [{}] top5_3D_neighbors: {:?}", kw, top5);
                        }
                    }
                    // 导出真实 233 句语料的 3D 星图 JSON（供交互式可视化）
                    println!("\n[REAL_CORPUS_SEED31_JSON]");
                    print!("[");
                    for (i, name) in gal.names.iter().enumerate() {
                        let p = gal.pos[i];
                        let tag = stage_tag[name];
                        if i > 0 {
                            print!(",");
                        }
                        print!(
                            "{{\"w\":\"{}\",\"g\":\"{}\",\"x\":{:.3},\"y\":{:.3},\"z\":{:.3}}}",
                            name, tag, p[0], p[1], p[2]
                        );
                    }
                    println!("]");
                }
            }

            // =================================================================
            // 模式 B：真实 3 阶段 0-bit 流式生长 + V 型冲突自动多义分星（r0=true）
            // =================================================================
            {
                let s1_f: Vec<Vec<String>> = s1_tok
                    .iter()
                    .map(|s| strip_r0_with_deficit(s, &r0_vocab, &b_map))
                    .collect();
                let s2_f: Vec<Vec<String>> = s2_tok
                    .iter()
                    .map(|s| strip_r0_with_deficit(s, &r0_vocab, &b_map))
                    .collect();
                let s3_f: Vec<Vec<String>> = s3_tok
                    .iter()
                    .map(|s| strip_r0_with_deficit(s, &r0_vocab, &b_map))
                    .collect();

                let t0 = std::time::Instant::now();
                let mut gal = FastGalaxy3D::new(seed);
                let mut ws: FxHashMap<String, Vec<String>> = FxHashMap::default();
                let mut star_co: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();

                // Stage 1: 事件故事 -> 0-bit 冻结！
                gal.fit_batch(&s1_f, 300, [0.0, 0.0, 0.0]);
                for s in &s1_f {
                    for i in 0..s.len() {
                        ws.entry(s[i].clone()).or_insert_with(|| vec![s[i].clone()]);
                        for j in 0..s.len() {
                            if i != j {
                                star_co.entry(s[i].clone()).or_default().insert(s[j].clone());
                            }
                        }
                    }
                }
                gal.freeze_all();
                let s1_snap = gal.snapshot_bits();

                // 通用流式阶段接入函数：对每个已冻结词检测新旧语境交集；交集为空 -> 触发 V 型冲突分星（0-bit 保护旧星）！
                let stream_stage = |gal: &mut FastGalaxy3D,
                                        ws: &mut FxHashMap<String, Vec<String>>,
                                        star_co: &mut FxHashMap<String, FxHashSet<String>>,
                                        raw_batch: &[Vec<String>],
                                        init_center: [f64; 3]|
                 -> Vec<String> {
                    let mut batch_co: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
                    for s in raw_batch {
                        for i in 0..s.len() {
                            for j in 0..s.len() {
                                if i != j {
                                    batch_co.entry(s[i].clone()).or_default().insert(s[j].clone());
                                }
                            }
                        }
                    }
                    let mut bind: FxHashMap<String, String> = FxHashMap::default();
                    let mut splits = Vec::new();
                    for s in raw_batch {
                        for w in s {
                            if bind.contains_key(w) {
                                continue;
                            }
                            if let Some(cands) = ws.get(w) {
                                // 如果所有旧星已冻结，统一检测是否需要分星（注意：一旦旧星冻结，若新批次要改写它的出射关系，
                                // 任何与旧星语境无重叠的词必须分星，避免与冻结旧星互相卡死！）
                                let nb_new = batch_co.get(w);
                                let mut compat = None;
                                for sid in cands {
                                    if let (Some(old_nb), Some(nb)) = (star_co.get(sid), nb_new) {
                                        if old_nb.iter().any(|x| nb.contains(x)) {
                                            compat = Some(sid.clone());
                                            break;
                                        }
                                    }
                                }
                                if let Some(c) = compat {
                                    bind.insert(w.clone(), c);
                                } else {
                                    let nid = format!("{}#{}", w, cands.len());
                                    ws.get_mut(w).unwrap().push(nid.clone());
                                    bind.insert(w.clone(), nid.clone());
                                    splits.push(nid);
                                }
                            } else {
                                ws.insert(w.clone(), vec![w.clone()]);
                                bind.insert(w.clone(), w.clone());
                            }
                        }
                    }
                    let bound: Vec<Vec<String>> = raw_batch
                        .iter()
                        .map(|s| s.iter().map(|w| bind[w].clone()).collect())
                        .collect();
                    gal.fit_batch(&bound, 300, init_center);
                    for s in &bound {
                        for i in 0..s.len() {
                            for j in 0..s.len() {
                                if i != j {
                                    star_co.entry(s[i].clone()).or_default().insert(s[j].clone());
                                }
                            }
                        }
                    }
                    gal.freeze_all();
                    splits
                };

                let s2_splits = stream_stage(&mut gal, &mut ws, &mut star_co, &s2_f, [8.5, 0.0, 0.0]);
                let s1_mut_after_s2 = gal.count_prefix_mutations(&s1_snap);
                let s12_snap = gal.snapshot_bits();

                let s3_splits = stream_stage(&mut gal, &mut ws, &mut star_co, &s3_f, [-8.5, 6.0, 0.0]);
                let s12_mut_after_s3 = gal.count_prefix_mutations(&s12_snap);
                let ms = t0.elapsed().as_millis();

                let (s1_ok, s1_tot, _) = gal.eval_tail_recall(&s1_f, &ws);
                let (s2_ok, s2_tot, _) = gal.eval_tail_recall(&s2_f, &ws);
                let (s3_ok, s3_tot, _) = gal.eval_tail_recall(&s3_f, &ws);

                let mut hold_void = 0usize;
                for hs in &holdout_tok {
                    let hf = strip_r0_with_deficit(hs, &r0_vocab, &b_map);
                    if hf.len() < 2 {
                        continue;
                    }
                    if gal.query_multistar_words(&hf[..hf.len() - 1], &ws).is_empty() {
                        hold_void += 1;
                    }
                }

                println!(
                    "  [ModeB 3Stage-0Bit r0=true ] time={}ms stars={} (s2_split={}, s3_split={}) | 0bit_mut=({},{}) | ret S1:{}/{}({:.1}%) S2:{}/{}({:.1}%) S3:{}/{}({:.1}%) | holdout_void={}/{}",
                    ms,
                    gal.names.len(),
                    s2_splits.len(),
                    s3_splits.len(),
                    s1_mut_after_s2,
                    s12_mut_after_s3,
                    s1_ok,
                    s1_tot,
                    100.0 * s1_ok as f64 / s1_tot.max(1) as f64,
                    s2_ok,
                    s2_tot,
                    100.0 * s2_ok as f64 / s2_tot.max(1) as f64,
                    s3_ok,
                    s3_tot,
                    100.0 * s3_ok as f64 / s3_tot.max(1) as f64,
                    hold_void,
                    holdout_tok.len()
                );
                if seed == 31 {
                    println!("    [ModeB seed=31 splits] s2={:?} | s3={:?}", s2_splits, s3_splits);
                    println!("    [ModeB seed=31 Block-3 Probes]");
                    for (tag, qtext) in &probes {
                        let qtok = strip_r0_with_deficit(&tokenize_content(&hippo, qtext), &r0_vocab, &b_map);
                        let mut chain = qtok.clone();
                        let mut derived = Vec::new();
                        for _ in 0..3 {
                            let hits = gal.query_multistar_words(&chain, &ws);
                            if let Some((w, sc, d)) = hits.first() {
                                derived.push(format!("{}({:.2},d={:.2})", w, sc, d));
                                chain.push(base_word(w).to_string());
                            } else {
                                break;
                            }
                        }
                        println!("      [{}] tok={:?} -> {:?}", tag, qtok, derived);
                    }
                }
                assert_eq!(s1_mut_after_s2, 0);
                assert_eq!(s12_mut_after_s3, 0);
            }

            // =================================================================
            // 模式 C：寄居蟹局部 3D 星座房群（V 型冲突 0-bit 回滚分房 + R_0 冲突按需提拔 + 精准海马体分词）
            // =================================================================
            {
                struct GalaxyRoom {
                    gal: FastGalaxy3D,
                    raw_sents: Vec<Vec<String>>,
                    sents: Vec<Vec<String>>,
                    promoted_r0: FxHashSet<String>,
                    vocab: FxHashSet<String>,
                }

                let filter_room_r0 = |raw: &[String],
                                      r0: &FxHashSet<String>,
                                      bm: &FxHashMap<String, f64>,
                                      promoted: &FxHashSet<String>|
                 -> Vec<String> {
                    if r0.is_empty() {
                        return raw.to_vec();
                    }
                    let mut eff_r0 = FxHashSet::default();
                    for w in r0 {
                        if !promoted.contains(w) {
                            eff_r0.insert(w.clone());
                        }
                    }
                    strip_r0_with_deficit(raw, &eff_r0, bm)
                };

                let room_full_recall_ok = |gal: &FastGalaxy3D, sents: &[Vec<String>]| -> bool {
                    for s in sents {
                        if s.len() < 2 {
                            continue;
                        }
                        let ids: Vec<usize> = s
                            .iter()
                            .filter_map(|w| gal.id_of.get(w).copied())
                            .collect();
                        if ids.len() != s.len() {
                            return false;
                        }
                        let pref = &ids[..ids.len() - 1];
                        let tail_id = *ids.last().unwrap();
                        if pref.len() >= 2 && gal.trajectory_min_act_ids(pref) <= 0.0 {
                            return false;
                        }
                        let hits = gal.query_local_ids(pref);
                        if hits.first().map(|h| h.0) != Some(tail_id) {
                            return false;
                        }
                    }
                    true
                };

                let t0 = std::time::Instant::now();
                let mut rooms: Vec<GalaxyRoom> = Vec::new();
                let mut word_to_rooms: FxHashMap<String, Vec<usize>> = FxHashMap::default();
                let max_room_stars = 36usize;
                let mut v_splits = 0usize;
                let mut r0_promos = 0usize;

                let mut ingest_stage_rooms = |rooms: &mut Vec<GalaxyRoom>,
                                              word_to_rooms: &mut FxHashMap<String, Vec<usize>>,
                                              raw_batch: &[Vec<String>],
                                              seed_base: u64| {
                    let start_room_idx = rooms.len();
                    for raw_s in raw_batch {
                        if raw_s.len() < 2 {
                            continue;
                        }
                        let empty_promo = FxHashSet::default();
                        let base_eff = filter_room_r0(raw_s, &r0_vocab, &b_map, &empty_promo);
                        if base_eff.len() < 2 {
                            continue;
                        }
                        let base_set: FxHashSet<&str> =
                            base_eff.iter().map(|w| w.as_str()).collect();

                        // 排序候选本阶段房（优先内容词重叠最多的同类房，绝不修改已冻结旧阶段房 1 比特！）
                        let mut cands: Vec<(usize, usize)> = Vec::new();
                        for rid in start_room_idx..rooms.len() {
                            let rm = &rooms[rid];
                            let ov = base_set
                                .iter()
                                .filter(|&&w| rm.vocab.contains(w))
                                .count();
                            let union_est = rm.vocab.len() + base_set.len() - ov;
                            if union_est <= max_room_stars && (ov >= 1 || rm.sents.len() <= 2) {
                                cands.push((ov, rid));
                            }
                        }
                        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                        let mut placed = false;
                        // 仅试最多 3 个最相近候选房，避免 O(R) 扫描
                        for &(_, rid) in cands.iter().take(3) {
                            let rm = &rooms[rid];
                            let mut trial_promo = rm.promoted_r0.clone();
                            let cand_eff_cur =
                                filter_room_r0(raw_s, &r0_vocab, &b_map, &trial_promo);

                            // 若剥离 R_0 后与房内已有句发生前缀碰撞/重句碰撞，先尝试 R_0 对称差按需提拔（拯救「被/掌柜/水手/没有」，放过遍在「了」！）
                            let mut colliding_raw: Option<&Vec<String>> = None;
                            for (idx, old_eff) in rm.sents.iter().enumerate() {
                                let same_or_prefix = old_eff == &cand_eff_cur
                                    || (old_eff.len() == cand_eff_cur.len()
                                        && old_eff.len() >= 2
                                        && old_eff[..old_eff.len() - 1]
                                            == cand_eff_cur[..cand_eff_cur.len() - 1]
                                        && old_eff.last() != cand_eff_cur.last());
                                if same_or_prefix && rm.raw_sents[idx] != *raw_s {
                                    colliding_raw = Some(&rm.raw_sents[idx]);
                                    break;
                                }
                            }
                            let mut promoted_any = false;
                            if let Some(old_raw) = colliding_raw {
                                let set_a: FxHashSet<&str> =
                                    raw_s.iter().map(|s| s.as_str()).collect();
                                let set_b: FxHashSet<&str> =
                                    old_raw.iter().map(|s| s.as_str()).collect();
                                let mut diff_r0: Vec<&str> = set_a
                                    .symmetric_difference(&set_b)
                                    .copied()
                                    .filter(|&w| r0_vocab.contains(w) && !trial_promo.contains(w))
                                    .collect();
                                diff_r0.sort_by(|a, b| {
                                    let ba = b_map.get(*a).copied().unwrap_or(0.0);
                                    let bb = b_map.get(*b).copied().unwrap_or(0.0);
                                    ba.total_cmp(&bb).then_with(|| a.cmp(b))
                                });
                                for w in diff_r0.into_iter().take(2) {
                                    // 仅提拔并非房内每句都出现的区分词
                                    let in_all = rm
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

                            let mut trial_raw = rm.raw_sents.clone();
                            trial_raw.push(raw_s.clone());
                            let trial_sents: Vec<Vec<String>> = trial_raw
                                .iter()
                                .map(|rs| filter_room_r0(rs, &r0_vocab, &b_map, &trial_promo))
                                .collect();
                            let mut trial_vocab: FxHashSet<String> = FxHashSet::default();
                            for ts in &trial_sents {
                                for w in ts {
                                    trial_vocab.insert(w.clone());
                                }
                            }
                            if trial_vocab.len() > max_room_stars {
                                continue;
                            }

                            // V 型冲突刹车试合：必须保证旧句 + 新句全链 100% 无损召回；否则 0-bit 回滚老房！
                            let mut trial_gal =
                                FastGalaxy3D::new(seed_base.wrapping_add(rid as u64 * 131));
                            trial_gal.fit_batch(&trial_sents, 240, [0.0, 0.0, 0.0]);
                            if room_full_recall_ok(&trial_gal, &trial_sents) {
                                if promoted_any {
                                    r0_promos += 1;
                                }
                                rooms[rid] = GalaxyRoom {
                                    gal: trial_gal,
                                    raw_sents: trial_raw,
                                    sents: trial_sents,
                                    promoted_r0: trial_promo,
                                    vocab: trial_vocab,
                                };
                                placed = true;
                                break;
                            } else {
                                v_splits += 1;
                            }
                        }

                        if !placed {
                            // 回滚保护已有房，开新局部 3D 星座房
                            let rid = rooms.len();
                            let init_promo = FxHashSet::default();
                            let eff = filter_room_r0(raw_s, &r0_vocab, &b_map, &init_promo);
                            let vocab: FxHashSet<String> = eff.iter().cloned().collect();
                            let mut gal =
                                FastGalaxy3D::new(seed_base.wrapping_add(rid as u64 * 131));
                            let sents = vec![eff];
                            gal.fit_batch(&sents, 200, [0.0, 0.0, 0.0]);
                            rooms.push(GalaxyRoom {
                                gal,
                                raw_sents: vec![raw_s.clone()],
                                sents,
                                promoted_r0: init_promo,
                                vocab,
                            });
                        }
                    }

                    // 本阶段全部房训完冻结 0-bit 并注册词倒排索引
                    for rid in start_room_idx..rooms.len() {
                        rooms[rid].gal.freeze_all();
                        for w in &rooms[rid].vocab {
                            word_to_rooms.entry(w.clone()).or_default().push(rid);
                        }
                    }
                };

                ingest_stage_rooms(&mut rooms, &mut word_to_rooms, &s1_tok, seed);
                let s1_snaps: Vec<_> = rooms.iter().map(|r| r.gal.snapshot_bits()).collect();

                ingest_stage_rooms(&mut rooms, &mut word_to_rooms, &s2_tok, seed + 1000);
                let s1_mut: usize = s1_snaps
                    .iter()
                    .enumerate()
                    .map(|(i, sn)| rooms[i].gal.count_prefix_mutations(sn))
                    .sum();
                let s12_snaps: Vec<_> = rooms.iter().map(|r| r.gal.snapshot_bits()).collect();

                ingest_stage_rooms(&mut rooms, &mut word_to_rooms, &s3_tok, seed + 2000);
                let s12_mut: usize = s12_snaps
                    .iter()
                    .enumerate()
                    .map(|(i, sn)| rooms[i].gal.count_prefix_mutations(sn))
                    .sum();
                let ms = t0.elapsed().as_millis();

                // 局部星座房群查询：按问句非 R_0 实词倒排唤醒候选房（零 O(R) 盲扫），
                // 在每间候选房内按该房自己的 promoted_r0 过滤问句，验证全步轨迹活跃 (>0) 后返回最强局部落点！
                let query_rooms = |raw_pref: &[String]| -> Vec<(String, f64, f64, usize)> {
                    if raw_pref.is_empty() {
                        return Vec::new();
                    }
                    let mut cand_rids: FxHashSet<usize> = FxHashSet::default();
                    for w in raw_pref.iter().rev() {
                        if let Some(list) = word_to_rooms.get(w) {
                            for &rid in list {
                                cand_rids.insert(rid);
                            }
                            if !r0_vocab.contains(w) {
                                break;
                            }
                        }
                    }
                    let mut out = Vec::new();
                    for rid in cand_rids {
                        let rm = &rooms[rid];
                        let pref = filter_room_r0(raw_pref, &r0_vocab, &b_map, &rm.promoted_r0);
                        if pref.is_empty() || !pref.iter().all(|w| rm.vocab.contains(w)) {
                            continue;
                        }
                        let ids: Vec<usize> = pref
                            .iter()
                            .filter_map(|w| rm.gal.id_of.get(w).copied())
                            .collect();
                        if ids.len() != pref.len() {
                            continue;
                        }
                        let act = if ids.len() == 1 {
                            1.0
                        } else {
                            rm.gal.trajectory_min_act_ids(&ids)
                        };
                        if act > 0.0 {
                            if let Some((u, sc, d)) = rm.gal.query_local_ids(&ids).first() {
                                out.push((rm.gal.names[*u].clone(), *sc * act.sqrt(), *d, rid));
                            }
                        }
                    }
                    out.sort_by(|a, b| b.1.total_cmp(&a.1));
                    out
                };

                let eval_stage = |raw_batch: &[Vec<String>]| -> (usize, usize) {
                    let mut ok = 0usize;
                    let mut tot = 0usize;
                    for raw_s in raw_batch {
                        // 找到存放该句的房间，在真实有效语义尾词上评测（绝不测末尾无意义的「了」）
                        let mut found = None;
                        'find: for rm in &rooms {
                            for (i, rs) in rm.raw_sents.iter().enumerate() {
                                if rs == raw_s {
                                    found = Some((rm, &rm.sents[i]));
                                    break 'find;
                                }
                            }
                        }
                        let Some((_, eff_s)) = found else { continue };
                        if eff_s.len() < 2 {
                            continue;
                        }
                        tot += 1;
                        let hits = query_rooms(&eff_s[..eff_s.len() - 1]);
                        if hits.first().map(|h| h.0.as_str()) == Some(eff_s.last().unwrap().as_str())
                        {
                            ok += 1;
                        }
                    }
                    (ok, tot)
                };

                let (s1_ok, s1_tot) = eval_stage(&s1_tok);
                let (s2_ok, s2_tot) = eval_stage(&s2_tok);
                let (s3_ok, s3_tot) = eval_stage(&s3_tok);

                let mut hold_void = 0usize;
                for hs in &holdout_tok {
                    if hs.len() < 2 {
                        continue;
                    }
                    if query_rooms(&hs[..hs.len() - 1]).is_empty() {
                        hold_void += 1;
                    }
                }
                let max_rm_w = rooms.iter().map(|r| r.gal.names.len()).max().unwrap_or(0);

                println!(
                    "  [ModeC V-ConfRooms r0+pro ] time={}ms rooms={}(maxW={},v_brk={},r0_pro={}) | 0bit_mut=({},{}) | ret S1:{}/{}({:.1}%) S2:{}/{}({:.1}%) S3:{}/{}({:.1}%) | holdout_void={}/{}",
                    ms,
                    rooms.len(),
                    max_rm_w,
                    v_splits,
                    r0_promos,
                    s1_mut,
                    s12_mut,
                    s1_ok,
                    s1_tot,
                    100.0 * s1_ok as f64 / s1_tot.max(1) as f64,
                    s2_ok,
                    s2_tot,
                    100.0 * s2_ok as f64 / s2_tot.max(1) as f64,
                    s3_ok,
                    s3_tot,
                    100.0 * s3_ok as f64 / s3_tot.max(1) as f64,
                    hold_void,
                    holdout_tok.len()
                );

                if seed == 31 {
                    println!("    [ModeC seed=31 Block-3 Probes]");
                    for (tag, qtext) in &probes {
                        let raw_q = tokenize_content(&hippo, qtext);
                        let mut chain = raw_q.clone();
                        let mut derived = Vec::new();
                        for _ in 0..3 {
                            let hits = query_rooms(&chain);
                            if let Some((w, sc, d, rid)) = hits.first() {
                                derived.push(format!("{}@R{}({:.2},d={:.2})", w, rid, sc, d));
                                chain.push(w.clone());
                            } else {
                                break;
                            }
                        }
                        println!("      [{}] raw_tok={:?} -> {:?}", tag, raw_q, derived);
                    }
                }
                assert_eq!(s1_mut, 0);
                assert_eq!(s12_mut, 0);
            }
        }
    }
}
