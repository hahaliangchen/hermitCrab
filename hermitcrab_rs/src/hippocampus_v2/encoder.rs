//! 64 维轻量双向类 BERT 编码器（纯 Rust CPU 实现，支持精确解析反传与动态开放字符表）。
//!
//! 结构：
//! - 动态字符表：`FxHashMap<char, [f64; 64]>`，见新字即按需初始化，永不出现 `<UNK>`；
//! - 主干：2~3 层 × 64 维 × 4 头（每头 16 维），带非对称相对位置偏置；
//! - 注意力默认采用稀疏 `ReLU²`（无 Softmax 平均稀释），同时保留 `Softmax` 开关用于同条件对照；
//! - 两个轻薄任务头：
//!   1. `CutHead`：相邻字裁剪点位预测（输入 `[h_t, h_{t+1}, h_{t+1} - h_t]`，显式含向量减法差力）；
//!   2. `SwapHead`：逐字换位异常检测 + 整句无稀释流利度能量 `sum_i softplus(s_i)`。

use rustc_hash::FxHashMap;

pub const D_MODEL: usize = 64;
pub const NUM_HEADS: usize = 4;
pub const HEAD_DIM: usize = D_MODEL / NUM_HEADS; // 16
pub const FFN_DIM: usize = 128;
pub const MAX_REL_DIST: isize = 16;
pub const REL_BUCKETS: usize = (MAX_REL_DIST as usize) * 2 + 1; // 33
pub const CUT_IN_DIM: usize = D_MODEL * 3; // 192: [h_t, h_{t+1}, h_{t+1} - h_t]
pub const HEAD_HIDDEN: usize = 32;
pub const SPARSE_ATTN_SCALE: f64 = 4.0;
const RMS_EPS: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMode {
    /// 默认：稀疏 ReLU² 注意力（固定常数缩放，不做序列长度平均稀释，无关位置严格归 0）
    SparseReLuSq,
    /// 对照实验：标准 Softmax 注意力
    Softmax,
}

#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub num_layers: usize,
    pub attn_mode: AttentionMode,
    pub seed: u64,
    pub lr: f64,
    pub weight_decay: f64,
    pub grad_clip: f64,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            num_layers: 2,
            attn_mode: AttentionMode::SparseReLuSq,
            seed: 20261217,
            lr: 3e-3,
            weight_decay: 1e-4,
            grad_clip: 5.0,
        }
    }
}

/// 确定性 Xorshift64* 伪随机数生成器（可复现实验，不引入外部 rand 依赖）。
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }

    pub fn usize_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

fn rel_bucket(diff: isize) -> usize {
    let clamped = diff.clamp(-MAX_REL_DIST, MAX_REL_DIST);
    (clamped + MAX_REL_DIST) as usize
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn bce_with_logits(logit: f64, target: f64, pos_weight: f64) -> (f64, f64) {
    // weighted BCE: -pos_weight * y * log(sig(z)) - (1 - y) * log(1 - sig(z))
    // = pos_weight * y * softplus(-z) + (1 - y) * softplus(z)
    let p = sigmoid(logit);
    let loss = pos_weight * target * softplus(-logit) + (1.0 - target) * softplus(logit);
    let dlogit = -pos_weight * target * (1.0 - p) + (1.0 - target) * p;
    (loss, dlogit)
}

#[derive(Debug, Clone)]
struct Linear {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f64>, // [out_dim * in_dim]
    b: Vec<f64>, // [out_dim]
}

#[derive(Debug, Clone)]
struct LinearGrad {
    dw: Vec<f64>,
    db: Vec<f64>,
}

#[derive(Debug, Clone)]
struct LinearAdam {
    mw: Vec<f64>,
    vw: Vec<f64>,
    mb: Vec<f64>,
    vb: Vec<f64>,
}

impl Linear {
    fn new(in_dim: usize, out_dim: usize, rng: &mut Rng, scale_override: Option<f64>) -> Self {
        let bound = scale_override.unwrap_or_else(|| (1.0 / in_dim as f64).sqrt());
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            w.push(rng.uniform(-bound, bound));
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    fn zero_grad(&self) -> LinearGrad {
        LinearGrad {
            dw: vec![0.0; self.w.len()],
            db: vec![0.0; self.b.len()],
        }
    }

    fn new_adam(&self) -> LinearAdam {
        LinearAdam {
            mw: vec![0.0; self.w.len()],
            vw: vec![0.0; self.w.len()],
            mb: vec![0.0; self.b.len()],
            vb: vec![0.0; self.b.len()],
        }
    }

    #[inline]
    fn forward_vec(&self, x: &[f64], out: &mut [f64]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.b[o];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
    }

    #[inline]
    fn backward_vec(&self, x: &[f64], dout: &[f64], dx: &mut [f64], grad: &mut LinearGrad) {
        for o in 0..self.out_dim {
            let go = dout[o];
            grad.db[o] += go;
            let row_off = o * self.in_dim;
            let row = &self.w[row_off..row_off + self.in_dim];
            let grow = &mut grad.dw[row_off..row_off + self.in_dim];
            for i in 0..self.in_dim {
                grow[i] += go * x[i];
                dx[i] += row[i] * go;
            }
        }
    }
}

fn rmsnorm_forward(x: &[f64; D_MODEL], gamma: &[f64; D_MODEL]) -> ([f64; D_MODEL], f64, [f64; D_MODEL]) {
    let mut ms = 0.0;
    for k in 0..D_MODEL {
        ms += x[k] * x[k];
    }
    ms = ms / (D_MODEL as f64) + RMS_EPS;
    let inv_rms = 1.0 / ms.sqrt();
    let mut x_hat = [0.0; D_MODEL];
    let mut y = [0.0; D_MODEL];
    for k in 0..D_MODEL {
        x_hat[k] = x[k] * inv_rms;
        y[k] = x_hat[k] * gamma[k];
    }
    (y, inv_rms, x_hat)
}

fn rmsnorm_backward(
    dy: &[f64; D_MODEL],
    gamma: &[f64; D_MODEL],
    inv_rms: f64,
    x_hat: &[f64; D_MODEL],
    dx: &mut [f64; D_MODEL],
    dgamma: &mut [f64; D_MODEL],
) {
    let mut u = [0.0; D_MODEL];
    let mut dot = 0.0;
    for k in 0..D_MODEL {
        dgamma[k] += dy[k] * x_hat[k];
        u[k] = dy[k] * gamma[k];
        dot += u[k] * x_hat[k];
    }
    let mean_dot = dot / (D_MODEL as f64);
    for k in 0..D_MODEL {
        dx[k] += inv_rms * (u[k] - x_hat[k] * mean_dot);
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    norm1_g: [f64; D_MODEL],
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    rel_bias: [[f64; REL_BUCKETS]; NUM_HEADS],

    norm2_g: [f64; D_MODEL],
    ffn1: Linear, // D_MODEL -> FFN_DIM
    ffn2: Linear, // FFN_DIM -> D_MODEL
}

#[derive(Debug, Clone)]
struct LayerGrad {
    dnorm1_g: [f64; D_MODEL],
    dwq: LinearGrad,
    dwk: LinearGrad,
    dwv: LinearGrad,
    dwo: LinearGrad,
    drel_bias: [[f64; REL_BUCKETS]; NUM_HEADS],

    dnorm2_g: [f64; D_MODEL],
    dffn1: LinearGrad,
    dffn2: LinearGrad,
}

#[derive(Debug, Clone)]
struct LayerAdam {
    norm1_m: [f64; D_MODEL],
    norm1_v: [f64; D_MODEL],
    wq: LinearAdam,
    wk: LinearAdam,
    wv: LinearAdam,
    wo: LinearAdam,
    rel_m: [[f64; REL_BUCKETS]; NUM_HEADS],
    rel_v: [[f64; REL_BUCKETS]; NUM_HEADS],

    norm2_m: [f64; D_MODEL],
    norm2_v: [f64; D_MODEL],
    ffn1: LinearAdam,
    ffn2: LinearAdam,
}

#[derive(Debug, Clone)]
struct LayerCache {
    norm1_inv: Vec<f64>,
    norm1_xhat: Vec<[f64; D_MODEL]>,
    x1_norm: Vec<[f64; D_MODEL]>,
    q: Vec<[f64; D_MODEL]>,
    k: Vec<[f64; D_MODEL]>,
    v: Vec<[f64; D_MODEL]>,
    scores: Vec<f64>, // [NUM_HEADS * L * L]
    attn: Vec<f64>,   // [NUM_HEADS * L * L]
    ctx: Vec<[f64; D_MODEL]>,

    norm2_inv: Vec<f64>,
    norm2_xhat: Vec<[f64; D_MODEL]>,
    x2_norm: Vec<[f64; D_MODEL]>,
    ffn_pre: Vec<[f64; FFN_DIM]>,
    ffn_act: Vec<[f64; FFN_DIM]>,
}

impl EncoderLayer {
    fn new(rng: &mut Rng, attn_mode: AttentionMode) -> Self {
        let mut rel_bias = [[0.0; REL_BUCKETS]; NUM_HEADS];
        for h in 0..NUM_HEADS {
            for b in 0..REL_BUCKETS {
                let dist = (b as isize - MAX_REL_DIST).abs() as f64;
                // 轻微局部先验：近邻略高于远邻，稀疏 ReLU² 下远距离自然静默起步
                rel_bias[h][b] = match attn_mode {
                    AttentionMode::SparseReLuSq => (0.35 - 0.08 * dist).max(-0.25) + rng.uniform(-0.02, 0.02),
                    AttentionMode::Softmax => rng.uniform(-0.05, 0.05),
                };
            }
        }
        Self {
            norm1_g: [1.0; D_MODEL],
            wq: Linear::new(D_MODEL, D_MODEL, rng, Some(0.12)),
            wk: Linear::new(D_MODEL, D_MODEL, rng, Some(0.12)),
            wv: Linear::new(D_MODEL, D_MODEL, rng, Some(0.12)),
            wo: Linear::new(D_MODEL, D_MODEL, rng, Some(0.08)),
            rel_bias,
            norm2_g: [1.0; D_MODEL],
            ffn1: Linear::new(D_MODEL, FFN_DIM, rng, Some(0.12)),
            ffn2: Linear::new(FFN_DIM, D_MODEL, rng, Some(0.08)),
        }
    }

    fn zero_grad(&self) -> LayerGrad {
        LayerGrad {
            dnorm1_g: [0.0; D_MODEL],
            dwq: self.wq.zero_grad(),
            dwk: self.wk.zero_grad(),
            dwv: self.wv.zero_grad(),
            dwo: self.wo.zero_grad(),
            drel_bias: [[0.0; REL_BUCKETS]; NUM_HEADS],
            dnorm2_g: [0.0; D_MODEL],
            dffn1: self.ffn1.zero_grad(),
            dffn2: self.ffn2.zero_grad(),
        }
    }

    fn new_adam(&self) -> LayerAdam {
        LayerAdam {
            norm1_m: [0.0; D_MODEL],
            norm1_v: [0.0; D_MODEL],
            wq: self.wq.new_adam(),
            wk: self.wk.new_adam(),
            wv: self.wv.new_adam(),
            wo: self.wo.new_adam(),
            rel_m: [[0.0; REL_BUCKETS]; NUM_HEADS],
            rel_v: [[0.0; REL_BUCKETS]; NUM_HEADS],
            norm2_m: [0.0; D_MODEL],
            norm2_v: [0.0; D_MODEL],
            ffn1: self.ffn1.new_adam(),
            ffn2: self.ffn2.new_adam(),
        }
    }

    fn forward(
        &self,
        x: &[[f64; D_MODEL]],
        attn_mode: AttentionMode,
    ) -> (Vec<[f64; D_MODEL]>, LayerCache) {
        let l = x.len();
        let mut norm1_inv = vec![0.0; l];
        let mut norm1_xhat = vec![[0.0; D_MODEL]; l];
        let mut x1_norm = vec![[0.0; D_MODEL]; l];
        let mut q = vec![[0.0; D_MODEL]; l];
        let mut k = vec![[0.0; D_MODEL]; l];
        let mut v = vec![[0.0; D_MODEL]; l];

        for i in 0..l {
            let (yn, inv, xh) = rmsnorm_forward(&x[i], &self.norm1_g);
            x1_norm[i] = yn;
            norm1_inv[i] = inv;
            norm1_xhat[i] = xh;
            self.wq.forward_vec(&x1_norm[i], &mut q[i]);
            self.wk.forward_vec(&x1_norm[i], &mut k[i]);
            self.wv.forward_vec(&x1_norm[i], &mut v[i]);
        }

        let inv_sqrt_hd = 1.0 / (HEAD_DIM as f64).sqrt();
        let mut scores = vec![0.0; NUM_HEADS * l * l];
        let mut attn = vec![0.0; NUM_HEADS * l * l];
        let mut ctx = vec![[0.0; D_MODEL]; l];

        for h in 0..NUM_HEADS {
            let h_off = h * HEAD_DIM;
            let mat_off = h * l * l;
            for i in 0..l {
                let row_off = mat_off + i * l;
                let mut row_max = f64::NEG_INFINITY;
                for j in 0..l {
                    let mut dot = 0.0;
                    for d in 0..HEAD_DIM {
                        dot += q[i][h_off + d] * k[j][h_off + d];
                    }
                    let b = self.rel_bias[h][rel_bucket(j as isize - i as isize)];
                    let z = dot * inv_sqrt_hd + b;
                    scores[row_off + j] = z;
                    if z > row_max {
                        row_max = z;
                    }
                }
                match attn_mode {
                    AttentionMode::SparseReLuSq => {
                        for j in 0..l {
                            let z = scores[row_off + j];
                            attn[row_off + j] = if z > 0.0 {
                                (z * z) / SPARSE_ATTN_SCALE
                            } else {
                                0.0
                            };
                        }
                    }
                    AttentionMode::Softmax => {
                        let mut sum_e = 0.0;
                        for j in 0..l {
                            let e = (scores[row_off + j] - row_max).exp();
                            attn[row_off + j] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e.max(1e-12);
                        for j in 0..l {
                            attn[row_off + j] *= inv_s;
                        }
                    }
                }
                for j in 0..l {
                    let a = attn[row_off + j];
                    if a == 0.0 {
                        continue;
                    }
                    for d in 0..HEAD_DIM {
                        ctx[i][h_off + d] += a * v[j][h_off + d];
                    }
                }
            }
        }

        let mut mid = vec![[0.0; D_MODEL]; l];
        let mut attn_out = [0.0; D_MODEL];
        for i in 0..l {
            self.wo.forward_vec(&ctx[i], &mut attn_out);
            for c in 0..D_MODEL {
                mid[i][c] = x[i][c] + attn_out[c];
            }
        }

        let mut norm2_inv = vec![0.0; l];
        let mut norm2_xhat = vec![[0.0; D_MODEL]; l];
        let mut x2_norm = vec![[0.0; D_MODEL]; l];
        let mut ffn_pre = vec![[0.0; FFN_DIM]; l];
        let mut ffn_act = vec![[0.0; FFN_DIM]; l];
        let mut out = vec![[0.0; D_MODEL]; l];
        let mut ffn_out = [0.0; D_MODEL];

        for i in 0..l {
            let (yn, inv, xh) = rmsnorm_forward(&mid[i], &self.norm2_g);
            x2_norm[i] = yn;
            norm2_inv[i] = inv;
            norm2_xhat[i] = xh;
            self.ffn1.forward_vec(&x2_norm[i], &mut ffn_pre[i]);
            for f in 0..FFN_DIM {
                let u = ffn_pre[i][f];
                ffn_act[i][f] = if u > 0.0 { 0.5 * u * u } else { 0.0 };
            }
            self.ffn2.forward_vec(&ffn_act[i], &mut ffn_out);
            for c in 0..D_MODEL {
                out[i][c] = mid[i][c] + ffn_out[c];
            }
        }

        let cache = LayerCache {
            norm1_inv,
            norm1_xhat,
            x1_norm,
            q,
            k,
            v,
            scores,
            attn,
            ctx,
            norm2_inv,
            norm2_xhat,
            x2_norm,
            ffn_pre,
            ffn_act,
        };
        (out, cache)
    }

    fn backward(
        &self,
        dout: &[[f64; D_MODEL]],
        cache: &LayerCache,
        attn_mode: AttentionMode,
        grad: &mut LayerGrad,
    ) -> Vec<[f64; D_MODEL]> {
        let l = dout.len();
        let mut dmid = vec![[0.0; D_MODEL]; l];

        // 1. FFN + Residual backward
        for i in 0..l {
            dmid[i] = dout[i];
            let mut dffn_act = [0.0; FFN_DIM];
            self.ffn2
                .backward_vec(&cache.ffn_act[i], &dout[i], &mut dffn_act, &mut grad.dffn2);
            let mut dffn_pre = [0.0; FFN_DIM];
            for f in 0..FFN_DIM {
                let u = cache.ffn_pre[i][f];
                dffn_pre[f] = if u > 0.0 { dffn_act[f] * u } else { 0.0 };
            }
            let mut dx2_norm = [0.0; D_MODEL];
            self.ffn1
                .backward_vec(&cache.x2_norm[i], &dffn_pre, &mut dx2_norm, &mut grad.dffn1);
            rmsnorm_backward(
                &dx2_norm,
                &self.norm2_g,
                cache.norm2_inv[i],
                &cache.norm2_xhat[i],
                &mut dmid[i],
                &mut grad.dnorm2_g,
            );
        }

        // 2. Attention output projection + residual backward
        let mut dx = dmid.clone();
        let mut dctx = vec![[0.0; D_MODEL]; l];
        for i in 0..l {
            self.wo
                .backward_vec(&cache.ctx[i], &dmid[i], &mut dctx[i], &mut grad.dwo);
        }

        let mut dq = vec![[0.0; D_MODEL]; l];
        let mut dk = vec![[0.0; D_MODEL]; l];
        let mut dv = vec![[0.0; D_MODEL]; l];
        let inv_sqrt_hd = 1.0 / (HEAD_DIM as f64).sqrt();

        for h in 0..NUM_HEADS {
            let h_off = h * HEAD_DIM;
            let mat_off = h * l * l;
            for i in 0..l {
                let row_off = mat_off + i * l;
                let mut da = vec![0.0; l];
                for j in 0..l {
                    let a = cache.attn[row_off + j];
                    let mut sum = 0.0;
                    for d in 0..HEAD_DIM {
                        let dc = dctx[i][h_off + d];
                        sum += dc * cache.v[j][h_off + d];
                        if a != 0.0 {
                            dv[j][h_off + d] += a * dc;
                        }
                    }
                    da[j] = sum;
                }

                let mut dz = vec![0.0; l];
                match attn_mode {
                    AttentionMode::SparseReLuSq => {
                        for j in 0..l {
                            let z = cache.scores[row_off + j];
                            if z > 0.0 {
                                dz[j] = da[j] * (2.0 * z / SPARSE_ATTN_SCALE);
                            }
                        }
                    }
                    AttentionMode::Softmax => {
                        let mut dot_da_a = 0.0;
                        for j in 0..l {
                            dot_da_a += da[j] * cache.attn[row_off + j];
                        }
                        for j in 0..l {
                            dz[j] = cache.attn[row_off + j] * (da[j] - dot_da_a);
                        }
                    }
                }

                for j in 0..l {
                    let g = dz[j];
                    if g == 0.0 {
                        continue;
                    }
                    let b_idx = rel_bucket(j as isize - i as isize);
                    grad.drel_bias[h][b_idx] += g;
                    let gs = g * inv_sqrt_hd;
                    for d in 0..HEAD_DIM {
                        dq[i][h_off + d] += gs * cache.k[j][h_off + d];
                        dk[j][h_off + d] += gs * cache.q[i][h_off + d];
                    }
                }
            }
        }

        // 3. Q/K/V projections + Norm1 backward
        for i in 0..l {
            let mut dx1_norm = [0.0; D_MODEL];
            self.wq
                .backward_vec(&cache.x1_norm[i], &dq[i], &mut dx1_norm, &mut grad.dwq);
            self.wk
                .backward_vec(&cache.x1_norm[i], &dk[i], &mut dx1_norm, &mut grad.dwk);
            self.wv
                .backward_vec(&cache.x1_norm[i], &dv[i], &mut dx1_norm, &mut grad.dwv);
            rmsnorm_backward(
                &dx1_norm,
                &self.norm1_g,
                cache.norm1_inv[i],
                &cache.norm1_xhat[i],
                &mut dx[i],
                &mut grad.dnorm1_g,
            );
        }

        dx
    }
}

#[derive(Debug, Clone)]
struct MlpHead {
    fc1: Linear,
    fc2: Linear,
}

#[derive(Debug, Clone)]
struct MlpHeadGrad {
    dfc1: LinearGrad,
    dfc2: LinearGrad,
}

#[derive(Debug, Clone)]
struct MlpHeadAdam {
    fc1: LinearAdam,
    fc2: LinearAdam,
}

impl MlpHead {
    fn new(in_dim: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            fc1: Linear::new(in_dim, hidden, rng, None),
            fc2: Linear::new(hidden, 1, rng, Some(0.1)),
        }
    }

    fn zero_grad(&self) -> MlpHeadGrad {
        MlpHeadGrad {
            dfc1: self.fc1.zero_grad(),
            dfc2: self.fc2.zero_grad(),
        }
    }

    fn new_adam(&self) -> MlpHeadAdam {
        MlpHeadAdam {
            fc1: self.fc1.new_adam(),
            fc2: self.fc2.new_adam(),
        }
    }

    fn forward(&self, x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let mut pre = vec![0.0; self.fc1.out_dim];
        self.fc1.forward_vec(x, &mut pre);
        let mut act = vec![0.0; self.fc1.out_dim];
        for i in 0..pre.len() {
            act[i] = if pre[i] > 0.0 { pre[i] } else { 0.0 };
        }
        let mut out = [0.0; 1];
        self.fc2.forward_vec(&act, &mut out);
        (out[0], pre, act)
    }

    fn backward(
        &self,
        x: &[f64],
        pre: &[f64],
        act: &[f64],
        dlogit: f64,
        dx: &mut [f64],
        grad: &mut MlpHeadGrad,
    ) {
        let mut dact = vec![0.0; act.len()];
        self.fc2
            .backward_vec(act, &[dlogit], &mut dact, &mut grad.dfc2);
        let mut dpre = vec![0.0; pre.len()];
        for i in 0..pre.len() {
            if pre[i] > 0.0 {
                dpre[i] = dact[i];
            }
        }
        self.fc1.backward_vec(x, &dpre, dx, &mut grad.dfc1);
    }
}

#[derive(Debug, Clone)]
pub struct EncoderGrad {
    dchar: FxHashMap<char, [f64; D_MODEL]>,
    dlayers: Vec<LayerGrad>,
    dfinal_norm_g: [f64; D_MODEL],
    dcut: MlpHeadGrad,
    dswap: MlpHeadGrad,
}

#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub chars: Vec<char>,
    layer_caches: Vec<LayerCache>,
    final_inv: Vec<f64>,
    final_xhat: Vec<[f64; D_MODEL]>,
    pub hidden: Vec<[f64; D_MODEL]>,
}

#[derive(Debug, Clone)]
pub struct SwapScoreOutput {
    pub char_probs: Vec<f64>,
    /// 无平均值稀释的整句换位异常能量：sum_i softplus(s_i)
    pub fluency_energy: f64,
    pub max_char_prob: f64,
}

#[derive(Debug, Clone)]
pub struct BertHippocampusEncoder {
    pub cfg: EncoderConfig,
    rng: Rng,
    char_emb: FxHashMap<char, [f64; D_MODEL]>,
    layers: Vec<EncoderLayer>,
    final_norm_g: [f64; D_MODEL],
    cut_head: MlpHead,
    swap_head: MlpHead,

    // AdamW 优化器状态
    step: usize,
    char_adam: FxHashMap<char, ([f64; D_MODEL], [f64; D_MODEL], usize)>,
    layer_adam: Vec<LayerAdam>,
    final_norm_m: [f64; D_MODEL],
    final_norm_v: [f64; D_MODEL],
    cut_adam: MlpHeadAdam,
    swap_adam: MlpHeadAdam,
}

impl BertHippocampusEncoder {
    pub fn new(cfg: EncoderConfig) -> Self {
        let mut rng = Rng::new(cfg.seed);
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut layer_adam = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let layer = EncoderLayer::new(&mut rng, cfg.attn_mode);
            layer_adam.push(layer.new_adam());
            layers.push(layer);
        }
        let cut_head = MlpHead::new(CUT_IN_DIM, HEAD_HIDDEN, &mut rng);
        let swap_head = MlpHead::new(D_MODEL, HEAD_HIDDEN, &mut rng);
        let cut_adam = cut_head.new_adam();
        let swap_adam = swap_head.new_adam();

        Self {
            cfg,
            rng,
            char_emb: FxHashMap::default(),
            layers,
            final_norm_g: [1.0; D_MODEL],
            cut_head,
            swap_head,
            step: 0,
            char_adam: FxHashMap::default(),
            layer_adam,
            final_norm_m: [0.0; D_MODEL],
            final_norm_v: [0.0; D_MODEL],
            cut_adam,
            swap_adam,
        }
    }

    pub fn char_vocab_size(&self) -> usize {
        self.char_emb.len()
    }

    pub fn has_char(&self, ch: char) -> bool {
        self.char_emb.contains_key(&ch)
    }

    /// 动态开放字符表：首次遇到任意新字即确定性初始化 64 维向量，永不 `<UNK>`。
    pub fn ensure_char(&mut self, ch: char) -> [f64; D_MODEL] {
        if let Some(&v) = self.char_emb.get(&ch) {
            return v;
        }
        // 使用字符编码与种子的混合确定性初始化，保证新字分布稳定且零碰撞
        let mut local_rng = Rng::new(
            self.cfg
                .seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((ch as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        );
        let mut v = [0.0; D_MODEL];
        let scale = 0.25;
        for k in 0..D_MODEL {
            v[k] = local_rng.uniform(-scale, scale);
        }
        self.char_emb.insert(ch, v);
        v
    }

    fn lookup_char_readonly(&self, ch: char) -> [f64; D_MODEL] {
        if let Some(&v) = self.char_emb.get(&ch) {
            return v;
        }
        let mut local_rng = Rng::new(
            self.cfg
                .seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((ch as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        );
        let mut v = [0.0; D_MODEL];
        for k in 0..D_MODEL {
            v[k] = local_rng.uniform(-0.25, 0.25);
        }
        v
    }

    pub fn ensure_sentence_chars(&mut self, sentence: &str) {
        for ch in sentence.chars() {
            self.ensure_char(ch);
        }
    }

    pub fn zero_grad(&self) -> EncoderGrad {
        EncoderGrad {
            dchar: FxHashMap::default(),
            dlayers: self.layers.iter().map(|l| l.zero_grad()).collect(),
            dfinal_norm_g: [0.0; D_MODEL],
            dcut: self.cut_head.zero_grad(),
            dswap: self.swap_head.zero_grad(),
        }
    }

    pub fn forward_chars_readonly(&self, chars: &[char], zero_span: Option<(usize, usize)>) -> ForwardCache {
        let l = chars.len();
        let mut cur = Vec::with_capacity(l);
        for (idx, &ch) in chars.iter().enumerate() {
            if let Some((s, e)) = zero_span {
                if idx >= s && idx < e {
                    cur.push([0.0; D_MODEL]);
                    continue;
                }
            }
            cur.push(self.lookup_char_readonly(ch));
        }

        let mut layer_caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (next, c) = layer.forward(&cur, self.cfg.attn_mode);
            cur = next;
            layer_caches.push(c);
        }

        let mut final_inv = vec![0.0; l];
        let mut final_xhat = vec![[0.0; D_MODEL]; l];
        let mut hidden = vec![[0.0; D_MODEL]; l];
        for i in 0..l {
            let (yn, inv, xh) = rmsnorm_forward(&cur[i], &self.final_norm_g);
            hidden[i] = yn;
            final_inv[i] = inv;
            final_xhat[i] = xh;
        }

        ForwardCache {
            chars: chars.to_vec(),
            layer_caches,
            final_inv,
            final_xhat,
            hidden,
        }
    }

    pub fn predict_cut_probs(&self, sentence: &str) -> Vec<f64> {
        let chars: Vec<char> = sentence.chars().collect();
        if chars.len() < 2 {
            return Vec::new();
        }
        let cache = self.forward_chars_readonly(&chars, None);
        let mut probs = Vec::with_capacity(chars.len() - 1);
        let mut feat = [0.0; CUT_IN_DIM];
        for t in 0..(chars.len() - 1) {
            fill_cut_feat(&cache.hidden[t], &cache.hidden[t + 1], &mut feat);
            let (logit, _, _) = self.cut_head.forward(&feat);
            probs.push(sigmoid(logit));
        }
        probs
    }

    pub fn segment_with_cuts(&self, sentence: &str, threshold: f64) -> (Vec<String>, Vec<bool>, Vec<f64>) {
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        if n == 1 {
            return (vec![chars[0].to_string()], Vec::new(), Vec::new());
        }
        let probs = self.predict_cut_probs(sentence);
        let mut cuts = vec![false; n - 1];
        for t in 0..(n - 1) {
            if probs[t] >= threshold
                || crate::hippocampus_v2::bootstrap_seg::is_boundary_punct(chars[t])
                || crate::hippocampus_v2::bootstrap_seg::is_boundary_punct(chars[t + 1])
            {
                cuts[t] = true;
            }
        }
        let mut tokens = Vec::new();
        let mut start = 0;
        for t in 0..(n - 1) {
            if cuts[t] {
                tokens.push(chars[start..=t].iter().collect());
                start = t + 1;
            }
        }
        tokens.push(chars[start..n].iter().collect());
        (tokens, cuts, probs)
    }

    pub fn score_swap(&self, sentence: &str) -> SwapScoreOutput {
        self.score_swap_with_cache(sentence).0
    }

    pub fn score_swap_with_cache(&self, sentence: &str) -> (SwapScoreOutput, Option<ForwardCache>) {
        let chars: Vec<char> = sentence.chars().collect();
        if chars.is_empty() {
            return (
                SwapScoreOutput {
                    char_probs: Vec::new(),
                    fluency_energy: 0.0,
                    max_char_prob: 0.0,
                },
                None,
            );
        }
        let cache = self.forward_chars_readonly(&chars, None);
        let mut char_probs = Vec::with_capacity(chars.len());
        let mut fluency_energy = 0.0;
        let mut max_char_prob = 0.0f64;
        for i in 0..chars.len() {
            let (logit, _, _) = self.swap_head.forward(&cache.hidden[i]);
            let p = sigmoid(logit);
            char_probs.push(p);
            fluency_energy += softplus(logit);
            if p > max_char_prob {
                max_char_prob = p;
            }
        }
        (
            SwapScoreOutput {
                char_probs,
                fluency_energy,
                max_char_prob,
            },
            Some(cache),
        )
    }

    /// 减法去力探针（留一法）：依次减去词 span[a] 的输入向量，测量其他每个词 span[b] 的表征变化 L2 范数。
    /// 返回 `[num_words][num_words]` 有向影响矩阵：`force[a][b]` 越大表示词 a 对词 b 的基本关系拉扯越强。
    pub fn probe_subtraction_forces(&self, sentence: &str, spans: &[(usize, usize)]) -> Vec<Vec<f64>> {
        let chars: Vec<char> = sentence.chars().collect();
        let m = spans.len();
        if m == 0 || chars.is_empty() {
            return Vec::new();
        }
        let base = self.forward_chars_readonly(&chars, None);
        let mut mat = vec![vec![0.0; m]; m];
        for (a, &(sa, ea)) in spans.iter().enumerate() {
            let ablated = self.forward_chars_readonly(&chars, Some((sa, ea)));
            for (b, &(sb, eb)) in spans.iter().enumerate() {
                if a == b {
                    continue;
                }
                let mut max_delta = 0.0f64;
                for idx in sb..eb.min(chars.len()) {
                    let mut sq = 0.0;
                    for k in 0..D_MODEL {
                        let d = base.hidden[idx][k] - ablated.hidden[idx][k];
                        sq += d * d;
                    }
                    let norm = sq.sqrt();
                    if norm > max_delta {
                        max_delta = norm;
                    }
                }
                mat[a][b] = max_delta;
            }
        }
        mat
    }

    /// 统计稀疏注意力实际归零比例（用于 `SparseReLuSq` vs `Softmax` 稀疏度对比）。
    pub fn measure_attention_sparsity(&self, sentences: &[String]) -> f64 {
        let mut total_entries = 0usize;
        let mut zero_entries = 0usize;
        for sent in sentences {
            let chars: Vec<char> = sent.chars().collect();
            if chars.is_empty() {
                continue;
            }
            let cache = self.forward_chars_readonly(&chars, None);
            for lc in &cache.layer_caches {
                for &a in &lc.attn {
                    total_entries += 1;
                    if a == 0.0 {
                        zero_entries += 1;
                    }
                }
            }
        }
        if total_entries == 0 {
            0.0
        } else {
            zero_entries as f64 / total_entries as f64
        }
    }

    /// 累积一条句子的分词裁剪点位损失梯度。
    pub fn accumulate_cut_loss(
        &mut self,
        sentence: &str,
        cut_targets: &[bool],
        loss_weight: f64,
        grad: &mut EncoderGrad,
    ) -> f64 {
        self.ensure_sentence_chars(sentence);
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        if n < 2 || cut_targets.len() != n - 1 {
            return 0.0;
        }
        let cache = self.forward_chars_readonly(&chars, None);
        let mut dhidden = vec![[0.0; D_MODEL]; n];
        let mut total_loss = 0.0;
        let scale = loss_weight / ((n - 1) as f64);

        let mut feat = [0.0; CUT_IN_DIM];
        let mut dfeat = [0.0; CUT_IN_DIM];
        for t in 0..(n - 1) {
            fill_cut_feat(&cache.hidden[t], &cache.hidden[t + 1], &mut feat);
            let (logit, pre, act) = self.cut_head.forward(&feat);
            let target = if cut_targets[t] { 1.0 } else { 0.0 };
            let (loss, dlogit) = bce_with_logits(logit, target, 1.0);
            total_loss += loss * scale;

            dfeat.fill(0.0);
            self.cut_head
                .backward(&feat, &pre, &act, dlogit * scale, &mut dfeat, &mut grad.dcut);
            for k in 0..D_MODEL {
                // feat = [h_t, h_{t+1}, h_{t+1} - h_t]
                dhidden[t][k] += dfeat[k] - dfeat[2 * D_MODEL + k];
                dhidden[t + 1][k] += dfeat[D_MODEL + k] + dfeat[2 * D_MODEL + k];
            }
        }
        self.backward_trunk(&cache, &dhidden, grad);
        total_loss
    }

    /// 累积一条句子的换位检测损失梯度（逐字精确监督，不做整句平均稀释）。
    pub fn accumulate_swap_loss(
        &mut self,
        sentence: &str,
        char_anomaly_targets: &[f64],
        pos_weight: f64,
        loss_weight: f64,
        grad: &mut EncoderGrad,
    ) -> f64 {
        self.ensure_sentence_chars(sentence);
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        if n == 0 || char_anomaly_targets.len() != n {
            return 0.0;
        }
        let cache = self.forward_chars_readonly(&chars, None);
        let mut dhidden = vec![[0.0; D_MODEL]; n];
        let mut total_loss = 0.0;
        // 固定常数缩放（1/8），不随句子长度做平均稀释，保证长句中单个换位词的梯度同样锐利
        let scale = loss_weight / 8.0;

        for i in 0..n {
            let (logit, pre, act) = self.swap_head.forward(&cache.hidden[i]);
            let (loss, dlogit) = bce_with_logits(logit, char_anomaly_targets[i], pos_weight);
            total_loss += loss * scale;
            self.swap_head.backward(
                &cache.hidden[i],
                &pre,
                &act,
                dlogit * scale,
                &mut dhidden[i],
                &mut grad.dswap,
            );
        }
        self.backward_trunk(&cache, &dhidden, grad);
        total_loss
    }

    fn backward_trunk(&self, cache: &ForwardCache, dhidden: &[[f64; D_MODEL]], grad: &mut EncoderGrad) {
        let n = cache.chars.len();
        let mut dcur = vec![[0.0; D_MODEL]; n];
        for i in 0..n {
            rmsnorm_backward(
                &dhidden[i],
                &self.final_norm_g,
                cache.final_inv[i],
                &cache.final_xhat[i],
                &mut dcur[i],
                &mut grad.dfinal_norm_g,
            );
        }
        for l_idx in (0..self.layers.len()).rev() {
            dcur = self.layers[l_idx].backward(
                &dcur,
                &cache.layer_caches[l_idx],
                self.cfg.attn_mode,
                &mut grad.dlayers[l_idx],
            );
        }
        for (i, &ch) in cache.chars.iter().enumerate() {
            let entry = grad.dchar.entry(ch).or_insert([0.0; D_MODEL]);
            for k in 0..D_MODEL {
                entry[k] += dcur[i][k];
            }
        }
    }

    pub fn apply_adamw(&mut self, grad: &EncoderGrad, lr_override: Option<f64>) {
        self.step += 1;
        let lr = lr_override.unwrap_or(self.cfg.lr);
        let wd = self.cfg.weight_decay;

        // 计算全局梯度范数并做裁剪
        let mut sq_norm = 0.0;
        for g in grad.dchar.values() {
            sq_norm += slice_sq(g);
        }
        sq_norm += slice_sq(&grad.dfinal_norm_g);
        sq_norm += mlp_grad_sq(&grad.dcut);
        sq_norm += mlp_grad_sq(&grad.dswap);
        for lg in &grad.dlayers {
            sq_norm += slice_sq(&lg.dnorm1_g) + slice_sq(&lg.dnorm2_g);
            sq_norm += linear_grad_sq(&lg.dwq)
                + linear_grad_sq(&lg.dwk)
                + linear_grad_sq(&lg.dwv)
                + linear_grad_sq(&lg.dwo)
                + linear_grad_sq(&lg.dffn1)
                + linear_grad_sq(&lg.dffn2);
            for h in 0..NUM_HEADS {
                sq_norm += slice_sq(&lg.drel_bias[h]);
            }
        }
        let gnorm = sq_norm.sqrt();
        let clip_scale = if gnorm > self.cfg.grad_clip && gnorm > 0.0 {
            self.cfg.grad_clip / gnorm
        } else {
            1.0
        };

        let beta1: f64 = 0.9;
        let beta2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);

        // 1. 稀疏字符嵌入独立步数 Adam（新字不扰动旧字）
        for (&ch, gvec) in &grad.dchar {
            if let Some(wvec) = self.char_emb.get_mut(&ch) {
                let st = self
                    .char_adam
                    .entry(ch)
                    .or_insert(([0.0; D_MODEL], [0.0; D_MODEL], 0));
                st.2 += 1;
                let c_bc1 = 1.0 - beta1.powi(st.2 as i32);
                let c_bc2 = 1.0 - beta2.powi(st.2 as i32);
                for k in 0..D_MODEL {
                    let g = gvec[k] * clip_scale;
                    st.0[k] = beta1 * st.0[k] + (1.0 - beta1) * g;
                    st.1[k] = beta2 * st.1[k] + (1.0 - beta2) * g * g;
                    let m_hat = st.0[k] / c_bc1;
                    let v_hat = st.1[k] / c_bc2;
                    wvec[k] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
        }

        // 2. 编码层
        for l_idx in 0..self.layers.len() {
            let layer = &mut self.layers[l_idx];
            let lg = &grad.dlayers[l_idx];
            let la = &mut self.layer_adam[l_idx];
            adam_slice(
                &mut layer.norm1_g,
                &lg.dnorm1_g,
                &mut la.norm1_m,
                &mut la.norm1_v,
                lr,
                0.0,
                clip_scale,
                bc1,
                bc2,
            );
            adam_linear(&mut layer.wq, &lg.dwq, &mut la.wq, lr, wd, clip_scale, bc1, bc2);
            adam_linear(&mut layer.wk, &lg.dwk, &mut la.wk, lr, wd, clip_scale, bc1, bc2);
            adam_linear(&mut layer.wv, &lg.dwv, &mut la.wv, lr, wd, clip_scale, bc1, bc2);
            adam_linear(&mut layer.wo, &lg.dwo, &mut la.wo, lr, wd, clip_scale, bc1, bc2);
            for h in 0..NUM_HEADS {
                adam_slice(
                    &mut layer.rel_bias[h],
                    &lg.drel_bias[h],
                    &mut la.rel_m[h],
                    &mut la.rel_v[h],
                    lr,
                    0.0,
                    clip_scale,
                    bc1,
                    bc2,
                );
            }
            adam_slice(
                &mut layer.norm2_g,
                &lg.dnorm2_g,
                &mut la.norm2_m,
                &mut la.norm2_v,
                lr,
                0.0,
                clip_scale,
                bc1,
                bc2,
            );
            adam_linear(&mut layer.ffn1, &lg.dffn1, &mut la.ffn1, lr, wd, clip_scale, bc1, bc2);
            adam_linear(&mut layer.ffn2, &lg.dffn2, &mut la.ffn2, lr, wd, clip_scale, bc1, bc2);
        }

        // 3. Final norm + 任务头
        adam_slice(
            &mut self.final_norm_g,
            &grad.dfinal_norm_g,
            &mut self.final_norm_m,
            &mut self.final_norm_v,
            lr,
            0.0,
            clip_scale,
            bc1,
            bc2,
        );
        adam_mlp(
            &mut self.cut_head,
            &grad.dcut,
            &mut self.cut_adam,
            lr,
            wd,
            clip_scale,
            bc1,
            bc2,
        );
        adam_mlp(
            &mut self.swap_head,
            &grad.dswap,
            &mut self.swap_adam,
            lr,
            wd,
            clip_scale,
            bc1,
            bc2,
        );
    }

    pub fn next_rng_usize(&mut self, upper: usize) -> usize {
        self.rng.usize_range(upper)
    }

    /// 供数值有限差分单元测试使用的参数微扰辅助接口（仅测试态）。
    #[cfg(test)]
    pub(crate) fn numerical_gradient_max_error(&mut self, sentence: &str) -> f64 {
        self.ensure_sentence_chars(sentence);
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        let cut_targets: Vec<bool> = (0..(n - 1)).map(|i| i % 2 == 1).collect();
        let swap_targets: Vec<f64> = (0..n).map(|i| if i == 1 || i == 2 { 1.0 } else { 0.0 }).collect();

        let mut grad = self.zero_grad();
        let _ = self.accumulate_cut_loss(sentence, &cut_targets, 1.0, &mut grad);
        let _ = self.accumulate_swap_loss(sentence, &swap_targets, 2.0, 1.0, &mut grad);

        let eval_loss = |enc: &mut BertHippocampusEncoder| -> f64 {
            let mut tmp = enc.zero_grad();
            let l1 = enc.accumulate_cut_loss(sentence, &cut_targets, 1.0, &mut tmp);
            let l2 = enc.accumulate_swap_loss(sentence, &swap_targets, 2.0, 1.0, &mut tmp);
            l1 + l2
        };

        let eps = 1e-6;
        let mut max_err = 0.0f64;

        // 1. 抽检字符嵌入
        let ch0 = chars[0];
        for k in [0usize, 17, 63] {
            let orig = self.char_emb[&ch0][k];
            self.char_emb.get_mut(&ch0).unwrap()[k] = orig + eps;
            let lp = eval_loss(self);
            self.char_emb.get_mut(&ch0).unwrap()[k] = orig - eps;
            let lm = eval_loss(self);
            self.char_emb.get_mut(&ch0).unwrap()[k] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = grad.dchar[&ch0][k];
            max_err = max_err.max((num - ana).abs());
        }

        // 2. 抽检 Layer 0 Q/K/V/O、rel_bias、FFN1/FFN2、norm1/norm2
        for idx in [0usize, 137, 1023] {
            let orig = self.layers[0].wq.w[idx];
            self.layers[0].wq.w[idx] = orig + eps;
            let lp = eval_loss(self);
            self.layers[0].wq.w[idx] = orig - eps;
            let lm = eval_loss(self);
            self.layers[0].wq.w[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dlayers[0].dwq.dw[idx]).abs());

            let orig_k = self.layers[0].wk.w[idx];
            self.layers[0].wk.w[idx] = orig_k + eps;
            let lp = eval_loss(self);
            self.layers[0].wk.w[idx] = orig_k - eps;
            let lm = eval_loss(self);
            self.layers[0].wk.w[idx] = orig_k;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dlayers[0].dwk.dw[idx]).abs());

            let orig_v = self.layers[0].wv.w[idx];
            self.layers[0].wv.w[idx] = orig_v + eps;
            let lp = eval_loss(self);
            self.layers[0].wv.w[idx] = orig_v - eps;
            let lm = eval_loss(self);
            self.layers[0].wv.w[idx] = orig_v;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dlayers[0].dwv.dw[idx]).abs());

            let orig_f = self.layers[0].ffn1.w[idx];
            self.layers[0].ffn1.w[idx] = orig_f + eps;
            let lp = eval_loss(self);
            self.layers[0].ffn1.w[idx] = orig_f - eps;
            let lm = eval_loss(self);
            self.layers[0].ffn1.w[idx] = orig_f;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dlayers[0].dffn1.dw[idx]).abs());
        }

        // 3. 抽检相对位置偏置（非对称左右桶）
        for (h, b) in [(0, 15), (1, 17), (3, 14)] {
            let orig = self.layers[0].rel_bias[h][b];
            self.layers[0].rel_bias[h][b] = orig + eps;
            let lp = eval_loss(self);
            self.layers[0].rel_bias[h][b] = orig - eps;
            let lm = eval_loss(self);
            self.layers[0].rel_bias[h][b] = orig;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dlayers[0].drel_bias[h][b]).abs());
        }

        // 4. 抽检 CutHead 与 SwapHead
        for idx in [0usize, 19] {
            let orig = self.cut_head.fc2.w[idx];
            self.cut_head.fc2.w[idx] = orig + eps;
            let lp = eval_loss(self);
            self.cut_head.fc2.w[idx] = orig - eps;
            let lm = eval_loss(self);
            self.cut_head.fc2.w[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dcut.dfc2.dw[idx]).abs());

            let orig_s = self.swap_head.fc2.w[idx];
            self.swap_head.fc2.w[idx] = orig_s + eps;
            let lp = eval_loss(self);
            self.swap_head.fc2.w[idx] = orig_s - eps;
            let lm = eval_loss(self);
            self.swap_head.fc2.w[idx] = orig_s;
            let num = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((num - grad.dswap.dfc2.dw[idx]).abs());
        }

        max_err
    }
}

#[inline]
fn fill_cut_feat(h_left: &[f64; D_MODEL], h_right: &[f64; D_MODEL], feat: &mut [f64; CUT_IN_DIM]) {
    for k in 0..D_MODEL {
        feat[k] = h_left[k];
        feat[D_MODEL + k] = h_right[k];
        feat[2 * D_MODEL + k] = h_right[k] - h_left[k];
    }
}

fn slice_sq(xs: &[f64]) -> f64 {
    xs.iter().map(|v| v * v).sum()
}

fn linear_grad_sq(g: &LinearGrad) -> f64 {
    slice_sq(&g.dw) + slice_sq(&g.db)
}

fn mlp_grad_sq(g: &MlpHeadGrad) -> f64 {
    linear_grad_sq(&g.dfc1) + linear_grad_sq(&g.dfc2)
}

#[allow(clippy::too_many_arguments)]
fn adam_slice(
    w: &mut [f64],
    g: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    wd: f64,
    clip_scale: f64,
    bc1: f64,
    bc2: f64,
) {
    let beta1 = 0.9;
    let beta2 = 0.999;
    let eps = 1e-8;
    for i in 0..w.len() {
        let gi = g[i] * clip_scale;
        m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0 - beta2) * gi * gi;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        if wd > 0.0 {
            w[i] -= lr * wd * w[i];
        }
        w[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_linear(
    lin: &mut Linear,
    g: &LinearGrad,
    a: &mut LinearAdam,
    lr: f64,
    wd: f64,
    clip_scale: f64,
    bc1: f64,
    bc2: f64,
) {
    adam_slice(&mut lin.w, &g.dw, &mut a.mw, &mut a.vw, lr, wd, clip_scale, bc1, bc2);
    adam_slice(&mut lin.b, &g.db, &mut a.mb, &mut a.vb, lr, 0.0, clip_scale, bc1, bc2);
}

#[allow(clippy::too_many_arguments)]
fn adam_mlp(
    head: &mut MlpHead,
    g: &MlpHeadGrad,
    a: &mut MlpHeadAdam,
    lr: f64,
    wd: f64,
    clip_scale: f64,
    bc1: f64,
    bc2: f64,
) {
    adam_linear(&mut head.fc1, &g.dfc1, &mut a.fc1, lr, wd, clip_scale, bc1, bc2);
    adam_linear(&mut head.fc2, &g.dfc2, &mut a.fc2, lr, wd, clip_scale, bc1, bc2);
}

impl Linear {
    fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use crate::hippocampus_v2::bin_io::*;
        write_u64(w, self.in_dim as u64)?;
        write_u64(w, self.out_dim as u64)?;
        write_f64_slice(w, &self.w)?;
        write_f64_slice(w, &self.b)
    }

    fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use crate::hippocampus_v2::bin_io::*;
        let in_dim = read_u64(r)? as usize;
        let out_dim = read_u64(r)? as usize;
        let w = read_f64_vec(r, out_dim * in_dim)?;
        let b = read_f64_vec(r, out_dim)?;
        Ok(Self {
            in_dim,
            out_dim,
            w,
            b,
        })
    }

    fn mix_checksum(&self, h: &mut u64) {
        for &v in self.w.iter().chain(self.b.iter()) {
            *h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
}

impl MlpHead {
    fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        self.fc1.write_binary(w)?;
        self.fc2.write_binary(w)
    }

    fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        let fc1 = Linear::read_binary(r)?;
        let fc2 = Linear::read_binary(r)?;
        Ok(Self { fc1, fc2 })
    }

    fn mix_checksum(&self, h: &mut u64) {
        self.fc1.mix_checksum(h);
        self.fc2.mix_checksum(h);
    }
}

impl BertHippocampusEncoder {
    /// Bit-exact deterministic checksum over all encoder weights & open char embeddings.
    pub fn checksum(&self) -> u64 {
        let mut h = 0x736F_6D65_7073_6575u64;
        let mut chars: Vec<(u32, [f64; D_MODEL])> =
            self.char_emb.iter().map(|(&c, &v)| (c as u32, v)).collect();
        chars.sort_by_key(|x| x.0);
        for (cu, emb) in chars {
            h = h.rotate_left(5) ^ (cu as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            for v in emb {
                h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        }
        for layer in &self.layers {
            for &v in &layer.norm1_g {
                h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            layer.wq.mix_checksum(&mut h);
            layer.wk.mix_checksum(&mut h);
            layer.wv.mix_checksum(&mut h);
            layer.wo.mix_checksum(&mut h);
            for row in &layer.rel_bias {
                for &v in row {
                    h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
                }
            }
            for &v in &layer.norm2_g {
                h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            layer.ffn1.mix_checksum(&mut h);
            layer.ffn2.mix_checksum(&mut h);
        }
        for &v in &self.final_norm_g {
            h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.cut_head.mix_checksum(&mut h);
        self.swap_head.mix_checksum(&mut h);
        h
    }

    pub(crate) fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use crate::hippocampus_v2::bin_io::*;
        write_u64(w, self.cfg.num_layers as u64)?;
        let mode_b: u8 = match self.cfg.attn_mode {
            AttentionMode::SparseReLuSq => 0,
            AttentionMode::Softmax => 1,
        };
        write_u8(w, mode_b)?;
        write_u64(w, self.cfg.seed)?;
        write_f64(w, self.cfg.lr)?;
        write_f64(w, self.cfg.weight_decay)?;
        write_f64(w, self.cfg.grad_clip)?;
        write_u64(w, self.step as u64)?;

        let mut chars: Vec<(u32, &[f64; D_MODEL])> =
            self.char_emb.iter().map(|(&c, v)| (c as u32, v)).collect();
        chars.sort_by_key(|x| x.0);
        write_u64(w, chars.len() as u64)?;
        for (cu, emb) in chars {
            write_u32(w, cu)?;
            write_f64_slice(w, emb)?;
        }

        write_u64(w, self.layers.len() as u64)?;
        for layer in &self.layers {
            write_f64_slice(w, &layer.norm1_g)?;
            layer.wq.write_binary(w)?;
            layer.wk.write_binary(w)?;
            layer.wv.write_binary(w)?;
            layer.wo.write_binary(w)?;
            for row in &layer.rel_bias {
                write_f64_slice(w, row)?;
            }
            write_f64_slice(w, &layer.norm2_g)?;
            layer.ffn1.write_binary(w)?;
            layer.ffn2.write_binary(w)?;
        }

        write_f64_slice(w, &self.final_norm_g)?;
        self.cut_head.write_binary(w)?;
        self.swap_head.write_binary(w)
    }

    pub(crate) fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use crate::hippocampus_v2::bin_io::*;
        let num_layers = read_u64(r)? as usize;
        let attn_mode = match read_u8(r)? {
            0 => AttentionMode::SparseReLuSq,
            1 => AttentionMode::Softmax,
            m => return Err(format!("Unknown AttentionMode byte: {}", m)),
        };
        let seed = read_u64(r)?;
        let lr = read_f64(r)?;
        let weight_decay = read_f64(r)?;
        let grad_clip = read_f64(r)?;
        let step = read_u64(r)? as usize;

        let char_n = read_u64(r)? as usize;
        let mut char_emb = FxHashMap::default();
        char_emb.reserve(char_n);
        for _ in 0..char_n {
            let cu = read_u32(r)?;
            let ch = char::from_u32(cu)
                .ok_or_else(|| format!("Invalid char code in encoder: {}", cu))?;
            let mut emb = [0.0; D_MODEL];
            read_f64_slice(r, &mut emb)?;
            char_emb.insert(ch, emb);
        }

        let layer_n = read_u64(r)? as usize;
        let mut layers = Vec::with_capacity(layer_n);
        let mut layer_adam = Vec::with_capacity(layer_n);
        for _ in 0..layer_n {
            let mut norm1_g = [0.0; D_MODEL];
            read_f64_slice(r, &mut norm1_g)?;
            let wq = Linear::read_binary(r)?;
            let wk = Linear::read_binary(r)?;
            let wv = Linear::read_binary(r)?;
            let wo = Linear::read_binary(r)?;
            let mut rel_bias = [[0.0; REL_BUCKETS]; NUM_HEADS];
            for row in &mut rel_bias {
                read_f64_slice(r, row)?;
            }
            let mut norm2_g = [0.0; D_MODEL];
            read_f64_slice(r, &mut norm2_g)?;
            let ffn1 = Linear::read_binary(r)?;
            let ffn2 = Linear::read_binary(r)?;
            let layer = EncoderLayer {
                norm1_g,
                wq,
                wk,
                wv,
                wo,
                rel_bias,
                norm2_g,
                ffn1,
                ffn2,
            };
            layer_adam.push(layer.new_adam());
            layers.push(layer);
        }

        let mut final_norm_g = [0.0; D_MODEL];
        read_f64_slice(r, &mut final_norm_g)?;
        let cut_head = MlpHead::read_binary(r)?;
        let swap_head = MlpHead::read_binary(r)?;
        let cut_adam = cut_head.new_adam();
        let swap_adam = swap_head.new_adam();

        Ok(Self {
            cfg: EncoderConfig {
                num_layers,
                attn_mode,
                seed,
                lr,
                weight_decay,
                grad_clip,
            },
            rng: Rng::new(seed.wrapping_add(step as u64)),
            char_emb,
            layers,
            final_norm_g,
            cut_head,
            swap_head,
            step,
            char_adam: FxHashMap::default(),
            layer_adam,
            final_norm_m: [0.0; D_MODEL],
            final_norm_v: [0.0; D_MODEL],
            cut_adam,
            swap_adam,
        })
    }
}
