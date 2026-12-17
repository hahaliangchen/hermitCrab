//! 纯无监督统计分词自举器（零外部词典、零停用词表）。
//!
//! 原理：
//! 1. 统计语料中长度 1..=max_word_len 的连续子串频次，以及每个子串的左邻/右邻字符分布；
//! 2. 计算内部凝固度（PMI：整体概率 / 最佳切分两段概率之积的对数）与外部自由度（左、右分支熵）；
//! 3. 用动态规划（Viterbi / 最大综合凝聚-自由度路径）给每句话生成初始字间裁剪点位，
//!    作为 64 维双向类 BERT 编码器裁剪点位头的无监督自举训练信号。

use rustc_hash::FxHashMap;

#[derive(Debug, Clone)]
pub struct BootstrapSegConfig {
    pub max_word_len: usize,
    pub min_count: usize,
    pub pmi_weight: f64,
    pub entropy_weight: f64,
    pub length_bonus: f64,
    pub min_word_score: f64,
}

impl Default for BootstrapSegConfig {
    fn default() -> Self {
        Self {
            max_word_len: 4,
            min_count: 2,
            pmi_weight: 1.0,
            entropy_weight: 0.7,
            length_bonus: 0.15,
            min_word_score: 0.9,
        }
    }
}

#[derive(Debug, Clone)]
pub struct UnsupervisedBootstrapper {
    pub cfg: BootstrapSegConfig,
    total_chars: f64,
    ngram_counts: FxHashMap<String, usize>,
    word_scores: FxHashMap<String, f64>,
}

/// 标点符号作为自然断句边界（纯 Unicode 标点类别，不涉及任何词典或停用词）。
pub fn is_boundary_punct(ch: char) -> bool {
    matches!(
        ch,
        '。' | '，' | '、' | '；' | '：' | '！' | '？' | '“' | '”' | '‘' | '’'
            | '（' | '）' | '《' | '》' | '【' | '】' | '—' | '…' | '·'
    ) || ch.is_ascii_punctuation()
        || ch.is_whitespace()
}

fn shannon_entropy(counts: &FxHashMap<char, usize>) -> f64 {
    let total: usize = counts.values().sum();
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut h = 0.0;
    for &c in counts.values() {
        if c > 0 {
            let p = c as f64 / total_f;
            h -= p * p.ln();
        }
    }
    h
}

impl UnsupervisedBootstrapper {
    pub fn fit(sentences: &[String], cfg: BootstrapSegConfig) -> Self {
        let mut total_chars = 0usize;
        let mut ngram_counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut left_neighbors: FxHashMap<String, FxHashMap<char, usize>> = FxHashMap::default();
        let mut right_neighbors: FxHashMap<String, FxHashMap<char, usize>> = FxHashMap::default();

        for sent in sentences {
            let chars: Vec<char> = sent.chars().collect();
            let n = chars.len();
            for i in 0..n {
                if is_boundary_punct(chars[i]) {
                    continue;
                }
                total_chars += 1;
                let max_l = cfg.max_word_len.min(n - i);
                let mut buf = String::new();
                for len in 1..=max_l {
                    let ch = chars[i + len - 1];
                    if is_boundary_punct(ch) {
                        break;
                    }
                    buf.push(ch);
                    *ngram_counts.entry(buf.clone()).or_insert(0) += 1;
                    let left_ch = if i == 0 { '^' } else { chars[i - 1] };
                    let right_ch = if i + len >= n { '$' } else { chars[i + len] };
                    *left_neighbors
                        .entry(buf.clone())
                        .or_default()
                        .entry(left_ch)
                        .or_insert(0) += 1;
                    *right_neighbors
                        .entry(buf.clone())
                        .or_default()
                        .entry(right_ch)
                        .or_insert(0) += 1;
                }
            }
        }

        let total_f = (total_chars.max(1)) as f64;
        let mut word_scores: FxHashMap<String, f64> = FxHashMap::default();

        for (w, &cnt) in &ngram_counts {
            let char_len = w.chars().count();
            if char_len < 2 || cnt < cfg.min_count {
                continue;
            }
            let chars: Vec<char> = w.chars().collect();
            let p_w = cnt as f64 / total_f;

            // 内部凝固度 PMI：取所有二分切法中最大的乘积概率，测「整体相对最紧切法」的凝聚增益
            let mut max_split_prob = 0.0f64;
            for split in 1..char_len {
                let left: String = chars[..split].iter().collect();
                let right: String = chars[split..].iter().collect();
                let c_l = *ngram_counts.get(&left).unwrap_or(&1) as f64;
                let c_r = *ngram_counts.get(&right).unwrap_or(&1) as f64;
                let p_split = (c_l / total_f) * (c_r / total_f);
                if p_split > max_split_prob {
                    max_split_prob = p_split;
                }
            }
            let pmi = if max_split_prob > 0.0 {
                (p_w / max_split_prob).ln()
            } else {
                0.0
            };

            let h_l = left_neighbors.get(w).map(shannon_entropy).unwrap_or(0.0);
            let h_r = right_neighbors.get(w).map(shannon_entropy).unwrap_or(0.0);
            let h_min = h_l.min(h_r);

            // 若左右邻接完全单一（h_min == 0）说明它很可能只是更长词的残片，需强压制；
            // 仅当外部左右均可自由接不同上下文或内部凝固极高时才成词。
            let score = cfg.pmi_weight * pmi
                + cfg.entropy_weight * (0.65 * h_min + 0.35 * (0.5 * (h_l + h_r)))
                + cfg.length_bonus * ((char_len - 1) as f64)
                + 0.12 * (cnt as f64).ln();

            if pmi > 0.35 && score >= cfg.min_word_score {
                // 对 3+ 字候选：若可拆成已知高分 2 字词且自身左右自由度更低，惩罚防止把「词+虚词」粘成大块
                let mut penalty = 0.0;
                if char_len >= 3 && h_min < 0.25 {
                    penalty = 1.5;
                }
                let final_score = score - penalty;
                if final_score >= cfg.min_word_score {
                    word_scores.insert(w.clone(), final_score);
                }
            }
        }

        Self {
            cfg,
            total_chars: total_f,
            ngram_counts,
            word_scores,
        }
    }

    pub fn discovered_vocab_size(&self) -> usize {
        self.word_scores.len()
    }

    /// 对单个句子做 Viterbi 最优切分，返回词序列与对应的字间裁剪标记（长度 = chars.len() - 1）。
    /// `cuts[t] == true` 表示 `chars[t]` 与 `chars[t+1]` 之间裁剪切开。
    pub fn segment_with_cuts(&self, sentence: &str) -> (Vec<String>, Vec<bool>) {
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        if n == 1 {
            return (vec![chars[0].to_string()], Vec::new());
        }

        // dp[i] = 覆盖 chars[0..i] 的最大总分
        let mut dp = vec![f64::NEG_INFINITY; n + 1];
        let mut back = vec![0usize; n + 1];
        dp[0] = 0.0;

        for i in 0..n {
            if dp[i].is_infinite() {
                continue;
            }
            // 单字基础分（标点固定单字切分）
            let ch = chars[i];
            let single_score = if is_boundary_punct(ch) {
                0.0
            } else {
                let c = *self.ngram_counts.get(&ch.to_string()).unwrap_or(&1) as f64;
                // 轻微平滑的单字对数先验（避免无根据地乱合并）
                0.05 * (c / self.total_chars).ln().max(-8.0)
            };
            if dp[i] + single_score > dp[i + 1] {
                dp[i + 1] = dp[i] + single_score;
                back[i + 1] = i;
            }
            if is_boundary_punct(ch) {
                continue;
            }

            let max_l = self.cfg.max_word_len.min(n - i);
            let mut buf = ch.to_string();
            for len in 2..=max_l {
                let next_ch = chars[i + len - 1];
                if is_boundary_punct(next_ch) {
                    break;
                }
                buf.push(next_ch);
                if let Some(&w_score) = self.word_scores.get(&buf) {
                    // 优先奖励多字强凝聚词
                    let cand = dp[i] + w_score;
                    if cand > dp[i + len] {
                        dp[i + len] = cand;
                        back[i + len] = i;
                    }
                }
            }
        }

        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = back[cur];
            spans.push((prev, cur));
            cur = prev;
        }
        spans.reverse();

        let mut tokens = Vec::with_capacity(spans.len());
        let mut cuts = vec![false; n - 1];
        for (idx, &(s, e)) in spans.iter().enumerate() {
            let tok: String = chars[s..e].iter().collect();
            tokens.push(tok);
            if idx + 1 < spans.len() && e >= 1 && e - 1 < cuts.len() {
                cuts[e - 1] = true;
            }
        }
        (tokens, cuts)
    }
}
