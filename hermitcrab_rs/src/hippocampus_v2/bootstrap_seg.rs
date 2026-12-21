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
    left_neighbors: FxHashMap<String, FxHashMap<char, usize>>,
    right_neighbors: FxHashMap<String, FxHashMap<char, usize>>,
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

/// 若子串左/右邻接几乎全被同一非标点字符占据（占比 >= 0.80），返回该非标点字符。
fn dominant_non_punct_neighbor(counts: &FxHashMap<char, usize>) -> Option<char> {
    let total: usize = counts.values().sum();
    if total == 0 {
        return None;
    }
    let mut best_ch = None;
    let mut best_c = 0usize;
    for (&ch, &c) in counts {
        if c > best_c {
            best_c = c;
            best_ch = Some(ch);
        }
    }
    let ch = best_ch?;
    if ch == '^' || ch == '$' || is_boundary_punct(ch) {
        return None;
    }
    if (best_c as f64 / total as f64) >= 0.80 {
        Some(ch)
    } else {
        None
    }
}

/// 计算边界自由度：句首/句尾/标点本身就是天然自由词界（不因总挨着句号就被误当成 entropy=0 残片！）。
fn boundary_freedom(counts: &FxHashMap<char, usize>) -> f64 {
    let h = shannon_entropy(counts);
    let total: usize = counts.values().sum();
    if total == 0 {
        return h;
    }
    let punct_cnt: usize = counts
        .iter()
        .filter(|&(&ch, _)| ch == '^' || ch == '$' || is_boundary_punct(ch))
        .map(|(_, &c)| c)
        .sum();
    let punct_ratio = punct_cnt as f64 / total as f64;
    h.max(1.1 * punct_ratio)
}

impl UnsupervisedBootstrapper {
    pub fn fit(sentences: &[String], cfg: BootstrapSegConfig) -> Self {
        let mut s = Self {
            cfg,
            total_chars: 0.0,
            ngram_counts: FxHashMap::default(),
            left_neighbors: FxHashMap::default(),
            right_neighbors: FxHashMap::default(),
            word_scores: FxHashMap::default(),
        };
        s.observe_sentences(sentences);
        s
    }

    /// 增量观测新语料并刷新无监督词表分值（动态开放词表，零外部词典、不覆盖旧统计）。
    pub fn observe_sentences(&mut self, sentences: &[String]) {
        let mut added_chars = 0usize;
        for sent in sentences {
            let chars: Vec<char> = sent.chars().collect();
            let n = chars.len();
            for i in 0..n {
                if is_boundary_punct(chars[i]) {
                    continue;
                }
                added_chars += 1;
                let max_l = self.cfg.max_word_len.min(n - i);
                let mut buf = String::new();
                for len in 1..=max_l {
                    let ch = chars[i + len - 1];
                    if is_boundary_punct(ch) {
                        break;
                    }
                    buf.push(ch);
                    *self.ngram_counts.entry(buf.clone()).or_insert(0) += 1;
                    let left_ch = if i == 0 { '^' } else { chars[i - 1] };
                    let right_ch = if i + len >= n { '$' } else { chars[i + len] };
                    *self
                        .left_neighbors
                        .entry(buf.clone())
                        .or_default()
                        .entry(left_ch)
                        .or_insert(0) += 1;
                    *self
                        .right_neighbors
                        .entry(buf.clone())
                        .or_default()
                        .entry(right_ch)
                        .or_insert(0) += 1;
                }
            }
        }
        self.total_chars += added_chars as f64;
        self.recompute_word_scores();
    }

    #[inline]
    fn pair_sym_cohesion(&self, a: char, b: char) -> f64 {
        let mut ab = String::with_capacity(8);
        ab.push(a);
        ab.push(b);
        let c_ab = *self.ngram_counts.get(&ab).unwrap_or(&0) as f64;
        if c_ab <= 0.0 {
            return 0.0;
        }
        let sa = a.to_string();
        let sb = b.to_string();
        let c_a = (*self.ngram_counts.get(&sa).unwrap_or(&1)).max(1) as f64;
        let c_b = (*self.ngram_counts.get(&sb).unwrap_or(&1)).max(1) as f64;
        ((c_ab / c_a) * (c_ab / c_b)).sqrt()
    }

    fn max_left_char_cohesion(&self, ch: char) -> f64 {
        let s = ch.to_string();
        let Some(nbs) = self.left_neighbors.get(&s) else {
            return 0.0;
        };
        let mut best = 0.0f64;
        for &lch in nbs.keys() {
            if lch == '^' || is_boundary_punct(lch) {
                continue;
            }
            let c = self.pair_sym_cohesion(lch, ch);
            if c > best {
                best = c;
            }
        }
        best
    }

    fn max_right_char_cohesion(&self, ch: char) -> f64 {
        let s = ch.to_string();
        let Some(nbs) = self.right_neighbors.get(&s) else {
            return 0.0;
        };
        let mut best = 0.0f64;
        for &rch in nbs.keys() {
            if rch == '$' || is_boundary_punct(rch) {
                continue;
            }
            let c = self.pair_sym_cohesion(ch, rch);
            if c > best {
                best = c;
            }
        }
        best
    }

    fn recompute_word_scores(&mut self) {
        let total_f = self.total_chars.max(1.0);
        let mut word_scores: FxHashMap<String, f64> = FxHashMap::default();

        for (w, &cnt) in &self.ngram_counts {
            let chars: Vec<char> = w.chars().collect();
            let char_len = chars.len();
            if char_len < 2 || cnt < self.cfg.min_count {
                continue;
            }
            let p_w = cnt as f64 / total_f;

            // 1. 内部凝固度：同时计算最紧二分 PMI 与对称条件转移凝聚度 sym_coh = sqrt(P(R|L)*P(L|R))
            let mut max_split_prob = 0.0f64;
            let mut min_split_sym_coh = f64::INFINITY;
            let mut min_split_cond = f64::INFINITY;
            let mut best_split_idx = 1usize;
            for split in 1..char_len {
                let left: String = chars[..split].iter().collect();
                let right: String = chars[split..].iter().collect();
                let c_l = (*self.ngram_counts.get(&left).unwrap_or(&1)).max(1) as f64;
                let c_r = (*self.ngram_counts.get(&right).unwrap_or(&1)).max(1) as f64;
                let p_split = (c_l / total_f) * (c_r / total_f);
                if p_split > max_split_prob {
                    max_split_prob = p_split;
                    best_split_idx = split;
                }
                let p_r_given_l = (cnt as f64) / c_l;
                let p_l_given_r = (cnt as f64) / c_r;
                let sym = (p_r_given_l * p_l_given_r).sqrt();
                let mcond = p_r_given_l.min(p_l_given_r);
                if sym < min_split_sym_coh {
                    min_split_sym_coh = sym;
                }
                if mcond < min_split_cond {
                    min_split_cond = mcond;
                }
            }
            let pmi = if max_split_prob > 0.0 {
                (p_w / max_split_prob).ln()
            } else {
                0.0
            };
            // 归一化 PMI（NPMI ∈ [-1, +1]）：根治低频 2 次跨界残片（如「的冰 / 薄了」）被原始 PMI 虚高放大！
            let neg_log_pw = (-p_w.ln()).max(1e-6);
            let npmi = pmi / neg_log_pw;

            // 2. 拦截高自由度单字虚词误粘（零停用词表，纯靠对称条件转移凝聚度 sym_coh = sqrt(P(R|L)*P(L|R))！）
            //    「的冰(0.13) / 薄了(0.09) / 高了(0.10) / 里的(0.14) / 当一(0.20)」均 < 0.26 被拦截；
            //    而真词「齐王(0.38) / 队长(0.65) / 提高(0.44) / 职级(0.60) / 变薄(0.58)」全部稳健保留！
            if min_split_sym_coh < 0.26 {
                continue;
            }
            let first_s = chars[0].to_string();
            let last_s = chars[char_len - 1].to_string();
            let h_r_first = self
                .right_neighbors
                .get(&first_s)
                .map(shannon_entropy)
                .unwrap_or(0.0);
            let h_l_last = self
                .left_neighbors
                .get(&last_s)
                .map(shannon_entropy)
                .unwrap_or(0.0);
            let c_first = (*self.ngram_counts.get(&first_s).unwrap_or(&1)).max(1) as f64;
            let c_last = (*self.ngram_counts.get(&last_s).unwrap_or(&1)).max(1) as f64;
            // 仅对极端遍在虚词（单侧分支熵 > 2.2 且条件转移 < 0.12，如「的 / 了 / 在」）拦截粘连，
            // 绝不误杀「齐王 / 队长 / 船长」等构词后缀！
            if h_r_first > 2.20 && (cnt as f64 / c_first) < 0.12 {
                continue;
            }
            if h_l_last > 2.20 && (cnt as f64 / c_last) < 0.12 {
                continue;
            }

            let h_l = self
                .left_neighbors
                .get(w)
                .map(boundary_freedom)
                .unwrap_or(0.0);
            let h_r = self
                .right_neighbors
                .get(w)
                .map(boundary_freedom)
                .unwrap_or(0.0);
            let h_min = h_l.min(h_r);

            // 2b. 截断残片剔除：若 W 右侧 100% 紧跟着同一个非标点字 r_dom（如「为队」后 100% 是「长」、「普通员」后 100% 是「工」），
            //     且 (W末字, r_dom) 本身具备实质凝聚度 (>= 0.30，自动放行「变薄+了」等虚词右邻)，说明 W 截断了右半个词 -> 剔除！
            //     左侧互为最紧伴侣残片同理（同时保护「变薄」，因其左邻「层」已被更紧的「冰-层」占走）。
            if let Some(r_dom) = self
                .right_neighbors
                .get(w)
                .and_then(dominant_non_punct_neighbor)
            {
                let ext = self.pair_sym_cohesion(chars[char_len - 1], r_dom);
                let r_exact_100 = self
                    .right_neighbors
                    .get(w)
                    .map(|m| m.len() == 1)
                    .unwrap_or(false);
                if (min_split_sym_coh < 0.85 && r_exact_100 && ext >= min_split_sym_coh * 0.72)
                    || (ext > min_split_sym_coh && ext >= self.max_right_char_cohesion(r_dom) * 0.95)
                {
                    continue;
                }
            }
            if let Some(l_dom) = self
                .left_neighbors
                .get(w)
                .and_then(dominant_non_punct_neighbor)
            {
                let ext = self.pair_sym_cohesion(l_dom, chars[0]);
                if ext > min_split_sym_coh && ext >= self.max_left_char_cohesion(l_dom) * 0.95 {
                    continue;
                }
            }

            // 3. 对 3+ 字候选：若跨界切分处存在自由边界且条件转移弱（如「为+队长」「封为+队长」「的+冰层」），拦截防黏连；
            //    4 字串仅在内部三处粘连都极紧时才保留，否则让 Viterbi 自然切为两个 2 字词（如「冰层 + 变薄」）。
            if char_len >= 3 {
                let left_s: String = chars[..best_split_idx].iter().collect();
                let right_s: String = chars[best_split_idx..].iter().collect();
                let hl_r = self
                    .right_neighbors
                    .get(&left_s)
                    .map(shannon_entropy)
                    .unwrap_or(0.0);
                let hr_l = self
                    .left_neighbors
                    .get(&right_s)
                    .map(shannon_entropy)
                    .unwrap_or(0.0);
                if (hl_r > 0.85 || hr_l > 0.85) && min_split_cond < 0.45 {
                    continue;
                }
                // 拦截「2字实词 + 自由单字动词/介词」（如「刘邦+封」「湖面+的」）粘成 3 字块：
                // 末字 C 若自身右分支熵高 (>= 1.0，能接多种后继) 且不专属本词 (cnt < c_last)，不应粘到前词尾部！
                if char_len == 3 {
                    let h_r_last_raw = self
                        .right_neighbors
                        .get(&last_s)
                        .map(shannon_entropy)
                        .unwrap_or(0.0);
                    if h_r_last_raw >= 1.0 && (cnt as f64) < c_last {
                        continue;
                    }
                    let h_l_first_raw = self
                        .left_neighbors
                        .get(&first_s)
                        .map(shannon_entropy)
                        .unwrap_or(0.0);
                    if h_l_first_raw >= 1.0 && (cnt as f64) < c_first {
                        continue;
                    }
                }
                if char_len >= 4 && min_split_sym_coh < 0.78 {
                    continue;
                }
                if h_min < 0.20 && min_split_sym_coh < 0.65 {
                    continue;
                }
            }

            // 综合无监督成词分：NPMI + 对称条件凝聚 + 外部自由度 + 适度频次与词长增益
            let score = self.cfg.pmi_weight * (2.8 * npmi + 2.2 * min_split_sym_coh)
                + self.cfg.entropy_weight * (0.65 * h_min + 0.35 * (0.5 * (h_l + h_r)))
                + self.cfg.length_bonus * ((char_len - 1) as f64)
                + 0.15 * (cnt as f64).ln();

            if npmi > 0.20 && pmi > 0.35 && score >= self.cfg.min_word_score {
                word_scores.insert(w.clone(), score);
            }
        }

        self.word_scores = word_scores;
    }

    pub fn discovered_vocab_size(&self) -> usize {
        self.word_scores.len()
    }

    /// 供开放词表联合解码使用：返回某字间位置在无监督统计器上的边界置信分（用于未见新词如「改任」的即时无遗忘补全）。
    pub fn word_score(&self, w: &str) -> Option<f64> {
        self.word_scores.get(w).copied()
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

    pub(crate) fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use crate::hippocampus_v2::bin_io::*;
        write_u64(w, self.cfg.max_word_len as u64)?;
        write_u64(w, self.cfg.min_count as u64)?;
        write_f64(w, self.cfg.pmi_weight)?;
        write_f64(w, self.cfg.entropy_weight)?;
        write_f64(w, self.cfg.length_bonus)?;
        write_f64(w, self.cfg.min_word_score)?;
        write_f64(w, self.total_chars)?;

        let mut ng: Vec<(&String, &usize)> = self.ngram_counts.iter().collect();
        ng.sort_by(|a, b| a.0.cmp(b.0));
        write_u64(w, ng.len() as u64)?;
        for (k, &v) in ng {
            write_str(w, k)?;
            write_u64(w, v as u64)?;
        }

        let write_nb = |w: &mut W, m: &FxHashMap<String, FxHashMap<char, usize>>| -> Result<(), String> {
            let mut ks: Vec<(&String, &FxHashMap<char, usize>)> = m.iter().collect();
            ks.sort_by(|a, b| a.0.cmp(b.0));
            write_u64(w, ks.len() as u64)?;
            for (k, inner) in ks {
                write_str(w, k)?;
                let mut cs: Vec<(u32, usize)> = inner.iter().map(|(&ch, &c)| (ch as u32, c)).collect();
                cs.sort_by_key(|x| x.0);
                write_u64(w, cs.len() as u64)?;
                for (ch_u32, c) in cs {
                    write_u32(w, ch_u32)?;
                    write_u64(w, c as u64)?;
                }
            }
            Ok(())
        };
        write_nb(w, &self.left_neighbors)?;
        write_nb(w, &self.right_neighbors)?;

        let mut ws: Vec<(&String, &f64)> = self.word_scores.iter().collect();
        ws.sort_by(|a, b| a.0.cmp(b.0));
        write_u64(w, ws.len() as u64)?;
        for (k, &v) in ws {
            write_str(w, k)?;
            write_f64(w, v)?;
        }
        Ok(())
    }

    pub(crate) fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use crate::hippocampus_v2::bin_io::*;
        let cfg = BootstrapSegConfig {
            max_word_len: read_u64(r)? as usize,
            min_count: read_u64(r)? as usize,
            pmi_weight: read_f64(r)?,
            entropy_weight: read_f64(r)?,
            length_bonus: read_f64(r)?,
            min_word_score: read_f64(r)?,
        };
        let total_chars = read_f64(r)?;

        let ng_n = read_u64(r)? as usize;
        let mut ngram_counts = FxHashMap::default();
        ngram_counts.reserve(ng_n);
        for _ in 0..ng_n {
            let k = read_str(r)?;
            let v = read_u64(r)? as usize;
            ngram_counts.insert(k, v);
        }

        let read_nb = |r: &mut R| -> Result<FxHashMap<String, FxHashMap<char, usize>>, String> {
            let n = read_u64(r)? as usize;
            let mut out = FxHashMap::default();
            out.reserve(n);
            for _ in 0..n {
                let k = read_str(r)?;
                let m = read_u64(r)? as usize;
                let mut inner = FxHashMap::default();
                inner.reserve(m);
                for _ in 0..m {
                    let ch_u32 = read_u32(r)?;
                    let ch = char::from_u32(ch_u32)
                        .ok_or_else(|| format!("Invalid char code in bootstrapper: {}", ch_u32))?;
                    let c = read_u64(r)? as usize;
                    inner.insert(ch, c);
                }
                out.insert(k, inner);
            }
            Ok(out)
        };
        let left_neighbors = read_nb(r)?;
        let right_neighbors = read_nb(r)?;

        let ws_n = read_u64(r)? as usize;
        let mut word_scores = FxHashMap::default();
        word_scores.reserve(ws_n);
        for _ in 0..ws_n {
            let k = read_str(r)?;
            let v = read_f64(r)?;
            word_scores.insert(k, v);
        }

        Ok(Self {
            cfg,
            total_chars,
            ngram_counts,
            left_neighbors,
            right_neighbors,
            word_scores,
        })
    }
}
