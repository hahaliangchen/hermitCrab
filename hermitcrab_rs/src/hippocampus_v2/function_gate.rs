//! 虚词三态专项门控头（Stage 0.5 独立对比课程训练，零硬编码停用词、零 Softmax、零平均稀释）。
//!
//! 设计原则：
//! 1. **三态严格分治**（`WordRoleClass`）：
//!    - `Content (0)`：实词（人/他/国/王/大/队长/冰层/债券...），永不误入 `R_0`；
//!    - `Glue (1)`：纯润滑虚词（的/了/着/在/是/有/和...），删去后因果不变，干净进入 `R_0` 防止伪汇聚；
//!    - `Switch (2)`：逻辑/极性/语态/体态开关虚词（不/没/没有/把/被/将/由/正在/已经/如果/因为...），
//!      删去或替换会导致因果反转或主宾对调，**永久豁免 `R_0`** 并保留给动态 `3×3` Q/K 门控。
//! 2. **纯自然语言对照课自举监督（代码零硬编码词表）**：
//!    通过字符级 LCS 差分直接从 `OmitEquiv / PolarityFlip / ContentSubst` 自然语言对中提取 `(句子, 词跨度, 三态目标)`，
//!    并同步驱动三条无 Softmax 稀疏 `ReLU²` 分支：
//!    - **Branch A（纯上下文槽位 `ReLU²` MLP）**：输入 `[h_prev, h_next, h_next - h_prev, 6 结构标量]`，
//!      **完全不看目标词自身向量**，专司对**从未见过的新虚词**（如文言 `之 / 未`）按句法槽位零样本泛化；
//!    - **Branch B（词跨度边界 `ReLU²` MLP）**：输入 `[h_start, h_end, h_end - h_start]`（零平均稀释），捕捉词表征细节；
//!    - **Branch C（对比课程实证记忆）**：仅记录自然语言对照课真实差分命中的 `(Content, Glue, Switch)` 计数。
//! 3. **严格隔离与 `0-bit` 冻结**：
//!    只读复用 64 维海马体编码器隐状态 `ForwardCache.hidden`，不改写编码器/分词头/换位头权重；
//!    课程训完即冻结，校验和纳入 `hippocampus_checksum()`，推理与关系流式学习期间严格 `0-bit` 不动。

use crate::hippocampus_v2::bootstrap_seg::is_boundary_punct;
use crate::hippocampus_v2::encoder::{BertHippocampusEncoder, Rng, D_MODEL};
use rustc_hash::FxHashMap;
use std::path::Path;

pub const ROLE_CLASSES: usize = 3;
/// Branch A 输入维度：[h_prev(64), h_next(64), h_next - h_prev(64), 6 结构标量] = 198
const CTX_IN_DIM: usize = D_MODEL * 3 + 6;
const CTX_HIDDEN: usize = 32;
/// Branch B 输入维度：[h_start(64), h_end(64), h_end - h_start(64)] = 192
const TOK_IN_DIM: usize = D_MODEL * 3;
const TOK_HIDDEN: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WordRoleClass {
    Content = 0,
    Glue = 1,
    Switch = 2,
}

impl WordRoleClass {
    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn from_idx(i: usize) -> Self {
        match i {
            1 => Self::Glue,
            2 => Self::Switch,
            _ => Self::Content,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Content => "Content",
            Self::Glue => "Glue",
            Self::Switch => "Switch",
        }
    }
}

/// 纯自然语言虚词专项对照课条目（零硬编码词标签，由字符级 LCS 差分自动提取训练跨度）。
#[derive(Debug, Clone)]
pub enum FunctionWordLesson {
    /// 去词等价对：删去润滑虚词后核心因果不变 → 差分被删词 = Glue
    OmitEquiv { full: String, omitted: String },
    /// 极性/角色/逻辑反转最小对：插入或替换算子词导致因果反转或主宾对调 → 差分算子词 = Switch
    PolarityFlip { sent_a: String, sent_b: String },
    /// 同骨架实词替换组：共享句法骨架、轮换实体/属性槽位 → 差分轮换词 = Content
    ContentSubst { sentences: Vec<String> },
}

#[derive(Debug, Clone)]
pub struct ExtractedRoleExample {
    pub sentence: String,
    pub span: (usize, usize),
    pub token: String,
    pub role: WordRoleClass,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct FunctionGateTrainReport {
    pub lessons: usize,
    pub extracted_examples: usize,
    pub glue_examples: usize,
    pub switch_examples: usize,
    pub content_examples: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub ctx_only_acc: f64,
    pub combined_acc: f64,
}

/// 稀疏 `ReLU²` 两层 MLP（零 Softmax）：`W2 · ReLU²(W1 · x + b1) + b2 -> [f64; 3]`。
#[derive(Debug, Clone)]
struct ReLuSqMlp3 {
    in_dim: usize,
    hid_dim: usize,
    w1: Vec<f64>, // [hid_dim * in_dim]
    b1: Vec<f64>, // [hid_dim]
    w2: Vec<f64>, // [ROLE_CLASSES * hid_dim]
    b2: Vec<f64>, // [ROLE_CLASSES]
    // AdamW 状态
    m_w1: Vec<f64>,
    v_w1: Vec<f64>,
    m_b1: Vec<f64>,
    v_b1: Vec<f64>,
    m_w2: Vec<f64>,
    v_w2: Vec<f64>,
    m_b2: Vec<f64>,
    v_b2: Vec<f64>,
}

#[derive(Debug, Clone)]
struct ReLuSqMlp3Grad {
    dw1: Vec<f64>,
    db1: Vec<f64>,
    dw2: Vec<f64>,
    db2: Vec<f64>,
}

impl ReLuSqMlp3 {
    fn new(in_dim: usize, hid_dim: usize, rng: &mut Rng) -> Self {
        let s1 = (1.0 / in_dim as f64).sqrt();
        let s2 = (1.0 / hid_dim as f64).sqrt();
        let mut w1 = Vec::with_capacity(hid_dim * in_dim);
        for _ in 0..(hid_dim * in_dim) {
            w1.push(rng.uniform(-s1, s1));
        }
        let mut w2 = Vec::with_capacity(ROLE_CLASSES * hid_dim);
        for _ in 0..(ROLE_CLASSES * hid_dim) {
            w2.push(rng.uniform(-s2, s2));
        }
        Self {
            in_dim,
            hid_dim,
            m_w1: vec![0.0; w1.len()],
            v_w1: vec![0.0; w1.len()],
            m_b1: vec![0.0; hid_dim],
            v_b1: vec![0.0; hid_dim],
            m_w2: vec![0.0; w2.len()],
            v_w2: vec![0.0; w2.len()],
            m_b2: vec![0.0; ROLE_CLASSES],
            v_b2: vec![0.0; ROLE_CLASSES],
            w1,
            b1: vec![0.0; hid_dim],
            w2,
            b2: vec![0.0; ROLE_CLASSES],
        }
    }

    fn zero_grad(&self) -> ReLuSqMlp3Grad {
        ReLuSqMlp3Grad {
            dw1: vec![0.0; self.w1.len()],
            db1: vec![0.0; self.b1.len()],
            dw2: vec![0.0; self.w2.len()],
            db2: vec![0.0; self.b2.len()],
        }
    }

    #[inline]
    fn forward(&self, x: &[f64]) -> ([f64; ROLE_CLASSES], Vec<f64>, Vec<f64>) {
        let mut pre = vec![0.0; self.hid_dim];
        let mut act = vec![0.0; self.hid_dim];
        for h in 0..self.hid_dim {
            let row = &self.w1[h * self.in_dim..(h + 1) * self.in_dim];
            let mut sum = self.b1[h];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            pre[h] = sum;
            if sum > 0.0 {
                act[h] = sum * sum; // ReLU²
            }
        }
        let mut out = [0.0; ROLE_CLASSES];
        for c in 0..ROLE_CLASSES {
            let row = &self.w2[c * self.hid_dim..(c + 1) * self.hid_dim];
            let mut sum = self.b2[c];
            for h in 0..self.hid_dim {
                sum += row[h] * act[h];
            }
            out[c] = sum;
        }
        (out, pre, act)
    }

    #[inline]
    fn backward(
        &self,
        x: &[f64],
        pre: &[f64],
        act: &[f64],
        dout: &[f64; ROLE_CLASSES],
        g: &mut ReLuSqMlp3Grad,
    ) {
        let mut dact = vec![0.0; self.hid_dim];
        for c in 0..ROLE_CLASSES {
            let gc = dout[c];
            if gc == 0.0 {
                continue;
            }
            g.db2[c] += gc;
            let off = c * self.hid_dim;
            for h in 0..self.hid_dim {
                g.dw2[off + h] += gc * act[h];
                dact[h] += gc * self.w2[off + h];
            }
        }
        for h in 0..self.hid_dim {
            let p = pre[h];
            if p <= 0.0 || dact[h] == 0.0 {
                continue;
            }
            let dpre = dact[h] * (2.0 * p); // d/dp (p^2) = 2p
            g.db1[h] += dpre;
            let off = h * self.in_dim;
            for i in 0..self.in_dim {
                g.dw1[off + i] += dpre * x[i];
            }
        }
    }

    fn apply_adamw(&mut self, g: &ReLuSqMlp3Grad, lr: f64, wd: f64, step: usize) {
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let eps = 1e-8;
        let bc1 = 1.0 - b1.powi(step.max(1) as i32);
        let bc2 = 1.0 - b2.powi(step.max(1) as i32);

        let update = |w: &mut [f64], dw: &[f64], m: &mut [f64], v: &mut [f64], decay: f64| {
            for i in 0..w.len() {
                let gi = dw[i].clamp(-5.0, 5.0);
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                if decay > 0.0 {
                    w[i] -= lr * decay * w[i];
                }
                w[i] -= lr * mh / (vh.sqrt() + eps);
            }
        };
        update(&mut self.w1, &g.dw1, &mut self.m_w1, &mut self.v_w1, wd);
        update(&mut self.b1, &g.db1, &mut self.m_b1, &mut self.v_b1, 0.0);
        update(&mut self.w2, &g.dw2, &mut self.m_w2, &mut self.v_w2, wd);
        update(&mut self.b2, &g.db2, &mut self.m_b2, &mut self.v_b2, 0.0);
    }

    fn checksum(&self) -> u64 {
        let mut h = 0x517C_C1B7_2722_0A95u64;
        for slice in [&self.w1[..], &self.b1[..], &self.w2[..], &self.b2[..]] {
            for &v in slice {
                h = h.rotate_left(7) ^ v.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        }
        h
    }
}

/// 零 Softmax 稀疏 `ReLU²` 三分类间隔损失（One-vs-Rest Squared Hinge Loss）：
/// `L = sum_c 0.5 * ReLU(1.0 - t_c * y_c)^2`，其中目标类 `t_c = +1`，其余类 `t_c = -1`。
#[inline]
fn squared_hinge_loss_3(
    logits: &[f64; ROLE_CLASSES],
    target: WordRoleClass,
    class_weight: f64,
) -> (f64, [f64; ROLE_CLASSES]) {
    let tid = target.idx();
    let mut loss = 0.0;
    let mut dlogits = [0.0; ROLE_CLASSES];
    for c in 0..ROLE_CLASSES {
        let tc = if c == tid { 1.0 } else { -1.0 };
        let margin = 1.0 - tc * logits[c];
        if margin > 0.0 {
            loss += 0.5 * class_weight * margin * margin;
            dlogits[c] = -class_weight * tc * margin;
        }
    }
    (loss, dlogits)
}

#[inline]
fn argmax3(scores: &[f64; ROLE_CLASSES]) -> WordRoleClass {
    let mut best = 0usize;
    if scores[1] > scores[best] {
        best = 1;
    }
    if scores[2] > scores[best] {
        best = 2;
    }
    WordRoleClass::from_idx(best)
}

/// 虚词三态专项门控器（挂载在海马体 64 维只读隐状态之上，训完 `0-bit` 冻结）。
#[derive(Debug, Clone)]
pub struct FunctionWordGate {
    ctx_mlp: ReLuSqMlp3,
    tok_mlp: ReLuSqMlp3,
    /// 纯由自然语言对比课程 LCS 差分累计的实证观测计数 `[content, glue, switch]`（零硬编码词表）
    lex_counts: FxHashMap<String, [u32; ROLE_CLASSES]>,
    step: usize,
    trained: bool,
    rng: Rng,
}

impl FunctionWordGate {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1357_9BDF);
        let ctx_mlp = ReLuSqMlp3::new(CTX_IN_DIM, CTX_HIDDEN, &mut rng);
        let tok_mlp = ReLuSqMlp3::new(TOK_IN_DIM, TOK_HIDDEN, &mut rng);
        Self {
            ctx_mlp,
            tok_mlp,
            lex_counts: FxHashMap::default(),
            step: 0,
            trained: false,
            rng,
        }
    }

    pub fn is_trained(&self) -> bool {
        self.trained
    }

    pub fn lex_vocab_len(&self) -> usize {
        self.lex_counts.len()
    }

    /// 精确逐比特校验和（并入 `hippocampus_checksum()`，验证流式学习与盲考全程 `0-bit` 不动）。
    pub fn checksum(&self) -> u64 {
        let mut h = self.ctx_mlp.checksum() ^ self.tok_mlp.checksum().rotate_left(13);
        h ^= (self.step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= if self.trained { 0xCAFE_BABE_1234_5678 } else { 0 };
        let mut keys: Vec<&String> = self.lex_counts.keys().collect();
        keys.sort();
        for k in keys {
            let c = self.lex_counts[k];
            for b in k.as_bytes() {
                h = h.rotate_left(5) ^ (*b as u64);
            }
            h ^= ((c[0] as u64) << 40) ^ ((c[1] as u64) << 20) ^ (c[2] as u64);
        }
        h
    }

    /// 查询某词在对比课程中是否已有直接实证观测（严格来自课程自然语言差分，零硬编码）。
    pub fn lexical_counts(&self, word: &str) -> Option<[u32; ROLE_CLASSES]> {
        self.lex_counts.get(word).copied()
    }

    /// 直接查询某词的对比课程实证裁决（`Switch` 优先级最高以绝不误吞极性开关；其次按严格主导计数）。
    pub fn lexical_verdict(&self, word: &str) -> Option<WordRoleClass> {
        let c = self.lex_counts.get(word)?;
        if c[WordRoleClass::Switch.idx()] > 0
            && c[WordRoleClass::Switch.idx()] >= c[WordRoleClass::Glue.idx()]
        {
            return Some(WordRoleClass::Switch);
        }
        if c[WordRoleClass::Content.idx()] > c[WordRoleClass::Glue.idx()]
            && c[WordRoleClass::Content.idx()] > c[WordRoleClass::Switch.idx()]
        {
            return Some(WordRoleClass::Content);
        }
        if c[WordRoleClass::Glue.idx()] > c[WordRoleClass::Content.idx()]
            && c[WordRoleClass::Glue.idx()] > c[WordRoleClass::Switch.idx()]
        {
            return Some(WordRoleClass::Glue);
        }
        None
    }

    /// 构造 Branch A（纯上下文槽位，不看词自身）与 Branch B（词跨度边界，零平均稀释）特征。
    fn build_features(
        hidden: &[[f64; D_MODEL]],
        chars: &[char],
        span: (usize, usize),
    ) -> ([f64; CTX_IN_DIM], [f64; TOK_IN_DIM]) {
        let n = hidden.len();
        let (s, e) = span;
        let s = s.min(n.saturating_sub(1));
        let e = e.max(s + 1).min(n);

        // 有效句长（不含末尾标点），让相对位置特征不受句号有无影响
        let mut eff_n = n;
        while eff_n > 1 && is_boundary_punct(chars[eff_n - 1]) {
            eff_n -= 1;
        }

        let h_prev = if s > 0 && !is_boundary_punct(chars[s - 1]) {
            hidden[s - 1]
        } else {
            [0.0; D_MODEL]
        };
        let h_next = if e < n && !is_boundary_punct(chars[e]) {
            hidden[e]
        } else {
            [0.0; D_MODEL]
        };

        let mut ctx_x = [0.0; CTX_IN_DIM];
        for k in 0..D_MODEL {
            ctx_x[k] = h_prev[k];
            ctx_x[D_MODEL + k] = h_next[k];
            ctx_x[2 * D_MODEL + k] = h_next[k] - h_prev[k];
        }
        let base = 3 * D_MODEL;
        let tok_len = (e - s).max(1) as f64;
        ctx_x[base] = s as f64 / eff_n.max(1) as f64;
        ctx_x[base + 1] = e as f64 / eff_n.max(1) as f64;
        ctx_x[base + 2] = if s == 0 || is_boundary_punct(chars[s - 1]) {
            1.0
        } else {
            0.0
        };
        ctx_x[base + 3] = if e >= eff_n || (e < n && is_boundary_punct(chars[e])) {
            1.0
        } else {
            0.0
        };
        ctx_x[base + 4] = if e - s == 1 { 1.0 } else { 0.0 };
        ctx_x[base + 5] = 1.0 / tok_len;

        let h_start = hidden[s];
        let h_end = hidden[e - 1];
        let mut tok_x = [0.0; TOK_IN_DIM];
        for k in 0..D_MODEL {
            tok_x[k] = h_start[k];
            tok_x[D_MODEL + k] = h_end[k];
            tok_x[2 * D_MODEL + k] = h_end[k] - h_start[k];
        }
        (ctx_x, tok_x)
    }

    /// 仅凭纯上下文槽位（Branch A，完全屏蔽词自身向量）打分，用于验证对未见词的零样本句法泛化能力。
    pub fn classify_slot_context_only(
        &self,
        hidden: &[[f64; D_MODEL]],
        chars: &[char],
        span: (usize, usize),
    ) -> (WordRoleClass, [f64; ROLE_CLASSES]) {
        if !self.trained || hidden.is_empty() {
            return (WordRoleClass::Content, [0.0; ROLE_CLASSES]);
        }
        let (ctx_x, _) = Self::build_features(hidden, chars, span);
        let (out_a, _, _) = self.ctx_mlp.forward(&ctx_x);
        (argmax3(&out_a), out_a)
    }

    /// 复用单次只读 `ForwardCache.hidden` 对全句全部词跨度执行三态判定（零额外编码前向、零暴露 64 维向量）。
    pub fn classify_spans_from_hidden(
        &self,
        hidden: &[[f64; D_MODEL]],
        chars: &[char],
        tokens: &[String],
        spans: &[(usize, usize)],
    ) -> Vec<(WordRoleClass, [f64; ROLE_CLASSES])> {
        if !self.trained || hidden.is_empty() {
            return vec![(WordRoleClass::Content, [0.0; ROLE_CLASSES]); tokens.len()];
        }
        let mut out = Vec::with_capacity(tokens.len());
        for (tok, &span) in tokens.iter().zip(spans.iter()) {
            if tok.is_empty() || tok.chars().all(is_boundary_punct) {
                out.push((WordRoleClass::Glue, [0.0, 1.0, 0.0]));
                continue;
            }
            let (ctx_x, tok_x) = Self::build_features(hidden, chars, span);
            let (out_a, _, _) = self.ctx_mlp.forward(&ctx_x);
            let (out_b, _, _) = self.tok_mlp.forward(&tok_x);
            let mut scores = [
                out_a[0] + out_b[0],
                out_a[1] + out_b[1],
                out_a[2] + out_b[2],
            ];
            // 叠加对比课程直接实证证据（未在课程出现的新词 lex_counts 为空 → 纯靠 Branch A + B 泛化！）
            if let Some(c) = self.lex_counts.get(tok) {
                let tot = (c[0] + c[1] + c[2]).max(1) as f64;
                for k in 0..ROLE_CLASSES {
                    let ratio = c[k] as f64 / tot;
                    scores[k] += 1.5 * (2.0 * ratio - 1.0);
                }
            }
            out.push((argmax3(&scores), scores));
        }
        out
    }

    /// 从自然语言对照课批量训练虚词三态门控头（严格只读复用 `encoder`，不改写海马体分词/换位权重）。
    pub fn train_curriculum(
        &mut self,
        encoder: &BertHippocampusEncoder,
        lessons: &[FunctionWordLesson],
        epochs: usize,
        lr: f64,
    ) -> FunctionGateTrainReport {
        let examples = extract_examples_from_lessons(lessons);
        if examples.is_empty() {
            return FunctionGateTrainReport {
                lessons: lessons.len(),
                extracted_examples: 0,
                glue_examples: 0,
                switch_examples: 0,
                content_examples: 0,
                initial_loss: 0.0,
                final_loss: 0.0,
                ctx_only_acc: 0.0,
                combined_acc: 0.0,
            };
        }

        // 记录自然语言对比课程直接差分证据（零硬编码词表）
        let mut class_cnt = [0usize; ROLE_CLASSES];
        for ex in &examples {
            class_cnt[ex.role.idx()] += 1;
            let ent = self.lex_counts.entry(ex.token.clone()).or_insert([0; 3]);
            ent[ex.role.idx()] += 1;
        }
        let max_c = class_cnt.iter().copied().max().unwrap_or(1) as f64;
        let class_w = [
            (max_c / class_cnt[0].max(1) as f64).min(3.0),
            (max_c / class_cnt[1].max(1) as f64).min(3.0),
            (max_c / class_cnt[2].max(1) as f64).min(3.0),
        ];

        // 预计算每句只读 64 维隐状态特征（单次编码，极速 CPU 训练）
        let mut sent_cache: FxHashMap<String, (Vec<char>, Vec<[f64; D_MODEL]>)> =
            FxHashMap::default();
        let mut cached_feats: Vec<([f64; CTX_IN_DIM], [f64; TOK_IN_DIM], WordRoleClass)> =
            Vec::with_capacity(examples.len());
        for ex in &examples {
            let entry = sent_cache.entry(ex.sentence.clone()).or_insert_with(|| {
                let chars: Vec<char> = ex.sentence.chars().collect();
                let fwd = encoder.forward_chars_readonly(&chars, None);
                (chars, fwd.hidden)
            });
            let (ctx_x, tok_x) = Self::build_features(&entry.1, &entry.0, ex.span);
            cached_feats.push((ctx_x, tok_x, ex.role));
        }

        let mut order: Vec<usize> = (0..cached_feats.len()).collect();
        let batch_size = 16usize.min(cached_feats.len().max(1));
        let mut initial_loss = 0.0;
        let mut final_loss = 0.0;
        let epochs = epochs.max(1);

        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = self.rng.usize_range(i + 1);
                order.swap(i, j);
            }
            let cur_lr = lr * (1.0 - 0.55 * (ep as f64 / epochs as f64));
            let mut ep_loss = 0.0;

            for chunk in order.chunks(batch_size) {
                let mut g_ctx = self.ctx_mlp.zero_grad();
                let mut g_tok = self.tok_mlp.zero_grad();
                let inv_bs = 1.0 / (chunk.len() as f64);

                for &idx in chunk {
                    let (ref ctx_x, ref tok_x, role) = cached_feats[idx];
                    let cw = class_w[role.idx()];

                    let (out_a, pre_a, act_a) = self.ctx_mlp.forward(ctx_x);
                    let (out_b, pre_b, act_b) = self.tok_mlp.forward(tok_x);
                    let out_ab = [
                        out_a[0] + out_b[0],
                        out_a[1] + out_b[1],
                        out_a[2] + out_b[2],
                    ];

                    // 双项联合损失：
                    // 1) Branch A 独立过关 → 强制学会纯句法槽位泛化（遇未见词照样准！）
                    // 2) Branch A + B 联合过关 → 精修词跨度特征
                    let (la, mut da) = squared_hinge_loss_3(&out_a, role, cw * inv_bs);
                    let (lab, dab) = squared_hinge_loss_3(&out_ab, role, cw * inv_bs);
                    ep_loss += (la + lab) * (chunk.len() as f64);

                    for c in 0..ROLE_CLASSES {
                        da[c] += dab[c];
                    }
                    self.ctx_mlp.backward(ctx_x, &pre_a, &act_a, &da, &mut g_ctx);
                    self.tok_mlp.backward(tok_x, &pre_b, &act_b, &dab, &mut g_tok);
                }

                self.step += 1;
                self.ctx_mlp.apply_adamw(&g_ctx, cur_lr, 1e-4, self.step);
                self.tok_mlp.apply_adamw(&g_tok, cur_lr, 1e-4, self.step);
            }

            let avg_loss = ep_loss / cached_feats.len().max(1) as f64;
            if ep == 0 {
                initial_loss = avg_loss;
            }
            final_loss = avg_loss;
        }

        self.trained = true;

        let mut ok_ctx = 0usize;
        let mut ok_comb = 0usize;
        for (ctx_x, tok_x, role) in &cached_feats {
            let (out_a, _, _) = self.ctx_mlp.forward(ctx_x);
            let (out_b, _, _) = self.tok_mlp.forward(tok_x);
            let out_ab = [
                out_a[0] + out_b[0],
                out_a[1] + out_b[1],
                out_a[2] + out_b[2],
            ];
            if argmax3(&out_a) == *role {
                ok_ctx += 1;
            }
            if argmax3(&out_ab) == *role {
                ok_comb += 1;
            }
        }

        FunctionGateTrainReport {
            lessons: lessons.len(),
            extracted_examples: examples.len(),
            glue_examples: class_cnt[WordRoleClass::Glue.idx()],
            switch_examples: class_cnt[WordRoleClass::Switch.idx()],
            content_examples: class_cnt[WordRoleClass::Content.idx()],
            initial_loss,
            final_loss,
            ctx_only_acc: ok_ctx as f64 / cached_feats.len().max(1) as f64,
            combined_acc: ok_comb as f64 / cached_feats.len().max(1) as f64,
        }
    }

    /// 在线增量单课补训（遇到新虚词或新开关词时，零重训全库、零触碰冻结关系房）。
    pub fn learn_lesson_online(
        &mut self,
        encoder: &BertHippocampusEncoder,
        lesson: &FunctionWordLesson,
        steps: usize,
        lr: f64,
    ) -> usize {
        let rep = self.train_curriculum(encoder, std::slice::from_ref(lesson), steps.max(1), lr);
        rep.extracted_examples
    }

    /// 供数值有限差分单测核验解析梯度精确性（零 Softmax `ReLU²` 门控头）。
    #[cfg(test)]
    pub(crate) fn numerical_gradient_max_error(
        &mut self,
        encoder: &BertHippocampusEncoder,
        sentence: &str,
        span: (usize, usize),
        role: WordRoleClass,
    ) -> f64 {
        let chars: Vec<char> = sentence.chars().collect();
        let fwd = encoder.forward_chars_readonly(&chars, None);
        let (ctx_x, tok_x) = Self::build_features(&fwd.hidden, &chars, span);

        let eval = |g: &FunctionWordGate| -> f64 {
            let (out_a, _, _) = g.ctx_mlp.forward(&ctx_x);
            let (out_b, _, _) = g.tok_mlp.forward(&tok_x);
            let out_ab = [
                out_a[0] + out_b[0],
                out_a[1] + out_b[1],
                out_a[2] + out_b[2],
            ];
            let (la, _) = squared_hinge_loss_3(&out_a, role, 1.0);
            let (lab, _) = squared_hinge_loss_3(&out_ab, role, 1.0);
            la + lab
        };

        let (out_a, pre_a, act_a) = self.ctx_mlp.forward(&ctx_x);
        let (out_b, pre_b, act_b) = self.tok_mlp.forward(&tok_x);
        let out_ab = [
            out_a[0] + out_b[0],
            out_a[1] + out_b[1],
            out_a[2] + out_b[2],
        ];
        let (_, mut da) = squared_hinge_loss_3(&out_a, role, 1.0);
        let (_, dab) = squared_hinge_loss_3(&out_ab, role, 1.0);
        for c in 0..ROLE_CLASSES {
            da[c] += dab[c];
        }
        let mut g_ctx = self.ctx_mlp.zero_grad();
        let mut g_tok = self.tok_mlp.zero_grad();
        self.ctx_mlp
            .backward(&ctx_x, &pre_a, &act_a, &da, &mut g_ctx);
        self.tok_mlp
            .backward(&tok_x, &pre_b, &act_b, &dab, &mut g_tok);

        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for idx in [0usize, 17, 197, 512, 1024] {
            if idx < self.ctx_mlp.w1.len() {
                let orig = self.ctx_mlp.w1[idx];
                self.ctx_mlp.w1[idx] = orig + eps;
                let lp = eval(self);
                self.ctx_mlp.w1[idx] = orig - eps;
                let lm = eval(self);
                self.ctx_mlp.w1[idx] = orig;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - g_ctx.dw1[idx]).abs());
            }
            if idx < self.tok_mlp.w1.len() {
                let orig = self.tok_mlp.w1[idx];
                self.tok_mlp.w1[idx] = orig + eps;
                let lp = eval(self);
                self.tok_mlp.w1[idx] = orig - eps;
                let lm = eval(self);
                self.tok_mlp.w1[idx] = orig;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - g_tok.dw1[idx]).abs());
            }
        }
        for idx in [0usize, 5, 31, 63] {
            if idx < self.ctx_mlp.w2.len() {
                let orig = self.ctx_mlp.w2[idx];
                self.ctx_mlp.w2[idx] = orig + eps;
                let lp = eval(self);
                self.ctx_mlp.w2[idx] = orig - eps;
                let lm = eval(self);
                self.ctx_mlp.w2[idx] = orig;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - g_ctx.dw2[idx]).abs());
            }
            if idx < self.tok_mlp.w2.len() {
                let orig = self.tok_mlp.w2[idx];
                self.tok_mlp.w2[idx] = orig + eps;
                let lp = eval(self);
                self.tok_mlp.w2[idx] = orig - eps;
                let lm = eval(self);
                self.tok_mlp.w2[idx] = orig;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - g_tok.dw2[idx]).abs());
            }
        }
        max_err
    }
}

/// 字符级 LCS 匹配：返回 `(matched_in_a, matched_in_b)` 布尔掩码。
fn char_lcs_masks(a: &[char], b: &[char]) -> (Vec<bool>, Vec<bool>) {
    let m = a.len();
    let n = b.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut ma = vec![false; m];
    let mut mb = vec![false; n];
    let (mut i, mut j) = (0usize, 0usize);
    while i < m && j < n {
        if a[i] == b[j] {
            ma[i] = true;
            mb[j] = true;
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (ma, mb)
}

/// 将未匹配字符掩码按连续非标点片段切出差分跨度。
fn unmatched_non_punct_spans(chars: &[char], matched: &[bool]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if matched[i] || is_boundary_punct(chars[i]) {
            i += 1;
            continue;
        }
        let s = i;
        while i < n && !matched[i] && !is_boundary_punct(chars[i]) {
            i += 1;
        }
        if i > s && i - s <= 4 {
            spans.push((s, i));
        }
    }
    spans
}

/// 纯字符级 LCS 差分提取：从自然语言对比课程自动抽取出 `(句子, 跨度, 词, 三态角色)` 训练样本，零硬编码词表。
pub fn extract_examples_from_lessons(lessons: &[FunctionWordLesson]) -> Vec<ExtractedRoleExample> {
    let mut out = Vec::new();
    for lesson in lessons {
        match lesson {
            FunctionWordLesson::OmitEquiv { full, omitted } => {
                let ca: Vec<char> = full.trim().chars().collect();
                let cb: Vec<char> = omitted.trim().chars().collect();
                if ca.len() < 2 || cb.is_empty() {
                    continue;
                }
                let (ma, _) = char_lcs_masks(&ca, &cb);
                for (s, e) in unmatched_non_punct_spans(&ca, &ma) {
                    let tok: String = ca[s..e].iter().collect();
                    out.push(ExtractedRoleExample {
                        sentence: full.trim().to_string(),
                        span: (s, e),
                        token: tok,
                        role: WordRoleClass::Glue,
                    });
                }
            }
            FunctionWordLesson::PolarityFlip { sent_a, sent_b } => {
                let ca: Vec<char> = sent_a.trim().chars().collect();
                let cb: Vec<char> = sent_b.trim().chars().collect();
                if ca.len() < 2 || cb.len() < 2 {
                    continue;
                }
                let (ma, mb) = char_lcs_masks(&ca, &cb);
                for (s, e) in unmatched_non_punct_spans(&ca, &ma) {
                    let tok: String = ca[s..e].iter().collect();
                    out.push(ExtractedRoleExample {
                        sentence: sent_a.trim().to_string(),
                        span: (s, e),
                        token: tok,
                        role: WordRoleClass::Switch,
                    });
                }
                for (s, e) in unmatched_non_punct_spans(&cb, &mb) {
                    let tok: String = cb[s..e].iter().collect();
                    out.push(ExtractedRoleExample {
                        sentence: sent_b.trim().to_string(),
                        span: (s, e),
                        token: tok,
                        role: WordRoleClass::Switch,
                    });
                }
            }
            FunctionWordLesson::ContentSubst { sentences } => {
                if sentences.len() < 2 {
                    continue;
                }
                let char_vecs: Vec<Vec<char>> = sentences
                    .iter()
                    .map(|s| s.trim().chars().collect::<Vec<char>>())
                    .filter(|c| c.len() >= 2)
                    .collect();
                if char_vecs.len() < 2 {
                    continue;
                }
                // 对组内每句与其他句求公共骨架交集，未落在公共骨架里的轮换槽位即实词 `Content`
                for i in 0..char_vecs.len() {
                    let ci = &char_vecs[i];
                    let mut in_common_frame = vec![true; ci.len()];
                    for j in 0..char_vecs.len() {
                        if i == j {
                            continue;
                        }
                        let (mi, _) = char_lcs_masks(ci, &char_vecs[j]);
                        for k in 0..ci.len() {
                            if !mi[k] {
                                in_common_frame[k] = false;
                            }
                        }
                    }
                    let sent_str: String = ci.iter().collect();
                    for (s, e) in unmatched_non_punct_spans(ci, &in_common_frame) {
                        let tok: String = ci[s..e].iter().collect();
                        out.push(ExtractedRoleExample {
                            sentence: sent_str.clone(),
                            span: (s, e),
                            token: tok,
                            role: WordRoleClass::Content,
                        });
                    }
                }
            }
        }
    }
    out
}

/// 从纯文本 TSV 加载自然语言虚词专项对照课程（`OMIT` / `FLIP` / `SUBST`）。
pub fn load_curriculum_tsv(path: &Path) -> Vec<FunctionWordLesson> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut lessons = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').map(|s| s.trim()).collect();
        if cols.len() < 3 {
            continue;
        }
        match cols[0] {
            "OMIT" => lessons.push(FunctionWordLesson::OmitEquiv {
                full: cols[1].to_string(),
                omitted: cols[2].to_string(),
            }),
            "FLIP" => lessons.push(FunctionWordLesson::PolarityFlip {
                sent_a: cols[1].to_string(),
                sent_b: cols[2].to_string(),
            }),
            "SUBST" => lessons.push(FunctionWordLesson::ContentSubst {
                sentences: cols[1..].iter().map(|s| (*s).to_string()).collect(),
            }),
            _ => {}
        }
    }
    lessons
}

impl ReLuSqMlp3 {
    fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use crate::hippocampus_v2::bin_io::*;
        write_u64(w, self.in_dim as u64)?;
        write_u64(w, self.hid_dim as u64)?;
        write_f64_slice(w, &self.w1)?;
        write_f64_slice(w, &self.b1)?;
        write_f64_slice(w, &self.w2)?;
        write_f64_slice(w, &self.b2)
    }

    fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use crate::hippocampus_v2::bin_io::*;
        let in_dim = read_u64(r)? as usize;
        let hid_dim = read_u64(r)? as usize;
        let w1 = read_f64_vec(r, hid_dim * in_dim)?;
        let b1 = read_f64_vec(r, hid_dim)?;
        let w2 = read_f64_vec(r, ROLE_CLASSES * hid_dim)?;
        let b2 = read_f64_vec(r, ROLE_CLASSES)?;
        Ok(Self {
            in_dim,
            hid_dim,
            m_w1: vec![0.0; w1.len()],
            v_w1: vec![0.0; w1.len()],
            m_b1: vec![0.0; b1.len()],
            v_b1: vec![0.0; b1.len()],
            m_w2: vec![0.0; w2.len()],
            v_w2: vec![0.0; w2.len()],
            m_b2: vec![0.0; b2.len()],
            v_b2: vec![0.0; b2.len()],
            w1,
            b1,
            w2,
            b2,
        })
    }
}

impl FunctionWordGate {
    pub(crate) fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use crate::hippocampus_v2::bin_io::*;
        self.ctx_mlp.write_binary(w)?;
        self.tok_mlp.write_binary(w)?;
        let mut lex: Vec<(&String, &[u32; ROLE_CLASSES])> = self.lex_counts.iter().collect();
        lex.sort_by(|a, b| a.0.cmp(b.0));
        write_u64(w, lex.len() as u64)?;
        for (k, counts) in lex {
            write_str(w, k)?;
            for &c in counts {
                write_u32(w, c)?;
            }
        }
        write_u64(w, self.step as u64)?;
        write_u8(w, u8::from(self.trained))
    }

    pub(crate) fn read_binary<R: std::io::Read>(r: &mut R, seed: u64) -> Result<Self, String> {
        use crate::hippocampus_v2::bin_io::*;
        let ctx_mlp = ReLuSqMlp3::read_binary(r)?;
        let tok_mlp = ReLuSqMlp3::read_binary(r)?;
        let lex_n = read_u64(r)? as usize;
        let mut lex_counts = FxHashMap::default();
        lex_counts.reserve(lex_n);
        for _ in 0..lex_n {
            let k = read_str(r)?;
            let c0 = read_u32(r)?;
            let c1 = read_u32(r)?;
            let c2 = read_u32(r)?;
            lex_counts.insert(k, [c0, c1, c2]);
        }
        let step = read_u64(r)? as usize;
        let trained = read_u8(r)? != 0;
        Ok(Self {
            ctx_mlp,
            tok_mlp,
            lex_counts,
            step,
            trained,
            rng: Rng::new(seed.wrapping_add(step as u64)),
        })
    }
}
