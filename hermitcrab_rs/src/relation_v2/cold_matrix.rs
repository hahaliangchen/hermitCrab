//! 冷启动动态大矩阵（拉扯器）与 O(n) 留一去成分。
//!
//! 职责：
//! 1. 起初脑子里没有任何关系房与关系词时，以**整句为单位**（严禁剁成两两词对）把本批句子
//!    送进稀疏 `ReLU²` 非对称相对位置大矩阵中拉扯几轮，摸清哪些词之间存在强关系；
//! 2. 拉扯完毕后对每句做 `O(n)` 留一去成分（减法去力）：拿掉词 w_i 看整句共振变化 Δ_i，
//!    自然淘汰只捧场、对实体关系区分贡献微末的虚词（零硬编码停用词表）；
//! 3. 产出核心词序列与句间亲疏顺序，供下一步装房与 V 型冲突判别；
//! 4. 本批关系结晶落位后立刻 `clear()` 清空退场，绝不长期囤积已知。

use crate::hippocampus_v2::bootstrap_seg::is_boundary_punct;
use crate::hippocampus_v2::encoder::Rng;
use rustc_hash::{FxHashMap, FxHashSet};

pub const COLD_DIM: usize = 6;
pub const PROJ_DIM: usize = 3;
const GAMMA: f64 = 0.72;

#[derive(Debug, Clone)]
pub struct ColdMatrixConfig {
    pub steps: usize,
    pub lr: f64,
    pub seed: u64,
    /// 留一去成分相对保留阈值：若某词移除后对整句共振影响低于本句最大影响的该比例且高频泛现，视作捧场虚词
    pub filler_rel_threshold: f64,
}

impl Default for ColdMatrixConfig {
    fn default() -> Self {
        Self {
            steps: 36,
            lr: 0.06,
            seed: 20261217,
            filler_rel_threshold: 0.12,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ColdSentenceAnalysis {
    pub raw_text: String,
    pub all_tokens: Vec<String>,
    pub core_tokens: Vec<String>,
    pub observer_fillers: Vec<String>,
    pub leave_one_out_deltas: Vec<(String, f64)>,
    /// 本句在冷启动大矩阵里拉出的 3D 方向特征（仅用于排定装房尝试顺序，落位后即丢弃）
    pub signature: [f64; PROJ_DIM],
}

#[derive(Debug, Clone)]
pub struct ColdStartBigMatrix {
    pub cfg: ColdMatrixConfig,
    rng: Rng,
    /// 临时词向量（单位球约束，冷启动结束后清空）
    word_vecs: FxHashMap<String, [f64; COLD_DIM]>,
    /// 非对称 Q / K 3×6 投影矩阵（左向发力 Q，右向受力 K）
    wq: [[f64; COLD_DIM]; PROJ_DIM],
    wk: [[f64; COLD_DIM]; PROJ_DIM],
    /// 第二层跨关系交织 3×3（无残差）
    w2: [[f64; PROJ_DIM]; PROJ_DIM],
}

impl ColdStartBigMatrix {
    pub fn new(cfg: ColdMatrixConfig) -> Self {
        let mut rng = Rng::new(cfg.seed);
        let mut wq = [[0.0; COLD_DIM]; PROJ_DIM];
        let mut wk = [[0.0; COLD_DIM]; PROJ_DIM];
        let mut w2 = [[0.0; PROJ_DIM]; PROJ_DIM];
        for r in 0..PROJ_DIM {
            for c in 0..COLD_DIM {
                wq[r][c] = rng.uniform(-0.45, 0.45);
                wk[r][c] = rng.uniform(-0.45, 0.45);
            }
            for c in 0..PROJ_DIM {
                w2[r][c] = if r == c { 0.8 } else { rng.uniform(-0.15, 0.15) };
            }
        }
        Self {
            cfg,
            rng,
            word_vecs: FxHashMap::default(),
            wq,
            wk,
            w2,
        }
    }

    pub fn active_word_count(&self) -> usize {
        self.word_vecs.len()
    }

    /// 本批关系落位结晶后，立刻清出临时大矩阵、随时减负。
    pub fn clear(&mut self) {
        self.word_vecs.clear();
    }

    fn ensure_word(&mut self, w: &str) {
        if self.word_vecs.contains_key(w) {
            return;
        }
        let mut v = [0.0; COLD_DIM];
        for k in 0..COLD_DIM {
            v[k] = self.rng.uniform(-1.0, 1.0);
        }
        normalize6(&mut v);
        self.word_vecs.insert(w.to_string(), v);
    }

    #[inline]
    fn proj_q(&self, u: &[f64; COLD_DIM]) -> [f64; PROJ_DIM] {
        mat3x6_vec(&self.wq, u)
    }

    #[inline]
    fn proj_k(&self, u: &[f64; COLD_DIM]) -> [f64; PROJ_DIM] {
        mat3x6_vec(&self.wk, u)
    }

    /// 整句有向稀疏 `ReLU²` 共振（两层无残差）：
    /// 第 1 层：O(n) 左向衰减合力 L_t = sum_{i<t} gamma^{t-i} q_i 与 k_t 共振；
    /// 第 2 层：把第 1 层激活的 3D 组合向量经 w2 再交织一次得到整句总共振能量。
    fn sentence_resonance(&self, tokens: &[String], skip_idx: Option<usize>) -> (f64, [f64; PROJ_DIM]) {
        let mut left_force = [0.0; PROJ_DIM];
        let mut layer1_sum = [0.0; PROJ_DIM];
        let mut total_res = 0.0;

        for (idx, tok) in tokens.iter().enumerate() {
            if Some(idx) == skip_idx {
                // 保持相对位置衰减，仅减去该词的向量贡献（纯粹减法去力）
                for d in 0..PROJ_DIM {
                    left_force[d] *= GAMMA;
                }
                continue;
            }
            let Some(u) = self.word_vecs.get(tok) else {
                continue;
            };
            let q = self.proj_q(u);
            let k = self.proj_k(u);
            if idx > 0 {
                let z = dot3(&left_force, &k);
                if z > 0.0 {
                    let act = z * z;
                    total_res += act;
                    for d in 0..PROJ_DIM {
                        layer1_sum[d] += act * (left_force[d] + k[d]) * 0.5;
                    }
                }
            }
            for d in 0..PROJ_DIM {
                left_force[d] = GAMMA * left_force[d] + q[d];
            }
        }

        // 第 2 层无残差交织：把第 1 层亮起的组合再投一次
        let mut sig = mat3x3_vec(&self.w2, &layer1_sum);
        normalize3(&mut sig);
        (total_res, sig)
    }

    /// 对一批经海马体切好词的句子执行冷启动拉扯 + O(n) 留一去成分。
    pub fn analyze_batch(&mut self, batch: &[(String, Vec<String>)]) -> Vec<ColdSentenceAnalysis> {
        let mut cleaned: Vec<(String, Vec<String>)> = Vec::with_capacity(batch.len());
        let mut doc_freq: FxHashMap<String, usize> = FxHashMap::default();
        let mut vocab_list: Vec<String> = Vec::new();
        let mut vocab_set: FxHashSet<String> = FxHashSet::default();

        for (raw, toks) in batch {
            let content: Vec<String> = toks
                .iter()
                .filter(|t| !t.is_empty() && !t.chars().all(is_boundary_punct))
                .cloned()
                .collect();
            if content.len() < 2 {
                continue;
            }
            let mut seen_in_sent = FxHashSet::default();
            for t in &content {
                self.ensure_word(t);
                if seen_in_sent.insert(t.clone()) {
                    *doc_freq.entry(t.clone()).or_insert(0) += 1;
                }
                if vocab_set.insert(t.clone()) {
                    vocab_list.push(t.clone());
                }
            }
            cleaned.push((raw.clone(), content));
        }

        if cleaned.is_empty() {
            return Vec::new();
        }

        // 1. 冷启动整句拉扯（正例拉近 + 逆序/错配负例推开，每步保持单位球约束防霸屏）
        let lr = self.cfg.lr;
        let target_pos = 1.4;
        let target_neg = -0.35;

        for _ in 0..self.cfg.steps {
            for (_, content) in &cleaned {
                // 正向整句每步左合力 -> 右受力拉近
                self.step_sentence_pull(content, target_pos, true, lr);

                // 逆序对比负例（打破对称，建立有向顺序感）
                let mut rev = content.clone();
                rev.reverse();
                self.step_sentence_pull(&rev, target_neg, false, lr * 0.45);

                // 跨句随机替换一个尾词做错配负例（拉开无关词，防塌缩成单点）
                if vocab_list.len() > content.len() {
                    let mut neg = content.clone();
                    let ridx = self.rng.usize_range(vocab_list.len());
                    let repl = &vocab_list[ridx];
                    if !content.iter().any(|w| w == repl) {
                        let pos = 1 + self.rng.usize_range(neg.len() - 1);
                        neg[pos] = repl.clone();
                        self.step_sentence_pull(&neg, target_neg, false, lr * 0.45);
                    }
                }
            }
        }

        // 2. 对每句做 O(n) 留一去成分（拿掉 w_i 看整句共振变化 Δ_i）
        // 同时统计每个词的跨句语境分布多样性（捧场虚词往往高频出现但单句特异性差）
        let num_docs = cleaned.len().max(1) as f64;
        let mut results = Vec::with_capacity(cleaned.len());

        for (raw, content) in cleaned {
            let (base_res, sig) = self.sentence_resonance(&content, None);
            let mut deltas: Vec<(String, f64)> = Vec::with_capacity(content.len());
            let mut max_delta = 0.0f64;

            for i in 0..content.len() {
                let (ablated_res, _) = self.sentence_resonance(&content, Some(i));
                // 用 |base - ablated| 测词 i 对整句共振的实际贡献力
                let d = (base_res - ablated_res).abs();
                if d > max_delta {
                    max_delta = d;
                }
                deltas.push((content[i].clone(), d));
            }

            let mut core_tokens = Vec::new();
            let mut observer_fillers = Vec::new();

            // 高频豁免先验、但不硬删：仅当某词在多数不相关句里反复出现、且本句留一贡献相对微末（Δ ≈ 0）时归入虚词观察席
            for (tok, d) in &deltas {
                let df_ratio = (*doc_freq.get(tok).unwrap_or(&1) as f64) / num_docs;
                let rel_d = if max_delta > 1e-9 { d / max_delta } else { 1.0 };
                let is_low_contrib_filler =
                    content.len() >= 4 && rel_d < self.cfg.filler_rel_threshold && df_ratio >= 0.20;
                if is_low_contrib_filler {
                    observer_fillers.push(tok.clone());
                } else {
                    core_tokens.push(tok.clone());
                }
            }
            // 保底：核心词至少留 2 个
            if core_tokens.len() < 2 {
                core_tokens = content.clone();
                observer_fillers.clear();
            }

            results.push(ColdSentenceAnalysis {
                raw_text: raw,
                all_tokens: content,
                core_tokens,
                observer_fillers,
                leave_one_out_deltas: deltas,
                signature: sig,
            });
        }

        results
    }

    fn step_sentence_pull(&mut self, tokens: &[String], target: f64, is_pos: bool, lr: f64) {
        let m = tokens.len();
        if m < 2 {
            return;
        }
        let us: Vec<[f64; COLD_DIM]> = tokens
            .iter()
            .map(|t| *self.word_vecs.get(t).unwrap_or(&[0.0; COLD_DIM]))
            .collect();
        let qs: Vec<[f64; PROJ_DIM]> = us.iter().map(|u| self.proj_q(u)).collect();
        let ks: Vec<[f64; PROJ_DIM]> = us.iter().map(|u| self.proj_k(u)).collect();

        // 计算前向衰减左合力
        let mut lefts = vec![[0.0; PROJ_DIM]; m];
        for t in 1..m {
            for d in 0..PROJ_DIM {
                lefts[t][d] = GAMMA * lefts[t - 1][d] + qs[t - 1][d];
            }
        }

        let mut d_us = vec![[0.0; COLD_DIM]; m];
        let mut d_wq = [[0.0; COLD_DIM]; PROJ_DIM];
        let mut d_wk = [[0.0; COLD_DIM]; PROJ_DIM];
        let mut d_qs = vec![[0.0; PROJ_DIM]; m];

        for t in 1..m {
            let z = dot3(&lefts[t], &ks[t]);
            let dz = if is_pos {
                if z < target {
                    -2.0 * (target - z)
                } else {
                    0.0
                }
            } else if z > target {
                2.0 * (z - target)
            } else {
                0.0
            };
            if dz == 0.0 {
                continue;
            }
            // dz / d(k_t) = dz * lefts[t]
            let mut dk_t = [0.0; PROJ_DIM];
            let mut dl_t = [0.0; PROJ_DIM];
            for d in 0..PROJ_DIM {
                dk_t[d] = dz * lefts[t][d];
                dl_t[d] = dz * ks[t][d];
            }
            // 回传到 wk 与 u_t
            for r in 0..PROJ_DIM {
                for c in 0..COLD_DIM {
                    d_wk[r][c] += dk_t[r] * us[t][c];
                    d_us[t][c] += self.wk[r][c] * dk_t[r];
                }
            }
            // 回传左合力到所有前置词 i < t
            let mut g_pow = 1.0;
            for i in (0..t).rev() {
                for d in 0..PROJ_DIM {
                    d_qs[i][d] += dl_t[d] * g_pow;
                }
                g_pow *= GAMMA;
            }
        }

        for i in 0..m {
            for r in 0..PROJ_DIM {
                let gq = d_qs[i][r];
                if gq == 0.0 {
                    continue;
                }
                for c in 0..COLD_DIM {
                    d_wq[r][c] += gq * us[i][c];
                    d_us[i][c] += self.wq[r][c] * gq;
                }
            }
        }

        // 更新并投影回单位球（禁止单个词靠大模长霸屏）
        for (i, tok) in tokens.iter().enumerate() {
            if let Some(v) = self.word_vecs.get_mut(tok) {
                for c in 0..COLD_DIM {
                    v[c] -= lr * d_us[i][c].clamp(-2.0, 2.0);
                }
                normalize6(v);
            }
        }
        let mat_lr = lr * 0.25;
        for r in 0..PROJ_DIM {
            for c in 0..COLD_DIM {
                self.wq[r][c] = (self.wq[r][c] - mat_lr * d_wq[r][c].clamp(-2.0, 2.0)).clamp(-2.0, 2.0);
                self.wk[r][c] = (self.wk[r][c] - mat_lr * d_wk[r][c].clamp(-2.0, 2.0)).clamp(-2.0, 2.0);
            }
        }
    }
}

#[inline]
pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn mat3x6_vec(m: &[[f64; 6]; 3], x: &[f64; 6]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for r in 0..3 {
        let mut s = 0.0;
        for c in 0..6 {
            s += m[r][c] * x[c];
        }
        out[r] = s;
    }
    out
}

#[inline]
pub fn mat3x3_vec(m: &[[f64; 3]; 3], x: &[f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for r in 0..3 {
        out[r] = m[r][0] * x[0] + m[r][1] * x[1] + m[r][2] * x[2];
    }
    out
}

#[inline]
pub fn normalize6(v: &mut [f64; 6]) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

#[inline]
pub fn normalize3(v: &mut [f64; 3]) {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 {
        v[0] /= n;
        v[1] /= n;
        v[2] /= n;
    }
}
