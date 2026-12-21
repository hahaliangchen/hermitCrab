//! 外挂稀疏精确死记库 + 自动句式骨架提取 + 快速造句器。
//!
//! 职责：
//! 1. 零遗忘死记硬背：每条原句独立占槽，只追加不覆盖，物理遗忘率严格 0.0000%；
//! 2. 稀疏精确召回：按词倒排索引精准召回，不做无关记忆求平均；
//! 3. 实例级换位冲突检测：发现「与已背原句同词集、但两词先后顺序相反」时直接报警；
//! 4. 纯数据驱动句式骨架提取：通过已背句之间的 LCS 对齐自动沉淀 `[Slot] 封 [Slot] 为 [Slot]` 等骨架（零手写模板）；
//! 5. 快速造句器：接推理层给出的关键客观词 + 可选方向约束，先查死记快路径，再由骨架 + 64 维编码器一次性排座出句。

use crate::hippocampus_v2::bootstrap_seg::is_boundary_punct;
use crate::hippocampus_v2::encoder::BertHippocampusEncoder;
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EpisodicEntry {
    pub id: usize,
    pub raw_text: String,
    pub tokens: Vec<String>,
    /// 去掉标点后的内容词序（用于同词集异序冲突与精确线索召回）
    pub content_tokens: Vec<String>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EpisodicHit {
    pub entry_id: usize,
    pub raw_text: String,
    pub matched_cues: usize,
    pub total_cues: usize,
    pub exact_order_match: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EpisodicOrderConflict {
    pub memory_id: usize,
    pub memory_text: String,
    pub reversed_pair: (String, String),
    pub shared_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SkeletonPart {
    Anchor(String),
    Slot,
}

#[derive(Debug, Clone)]
pub struct LearnedSkeleton {
    pub parts: Vec<SkeletonPart>,
    pub num_slots: usize,
    pub anchor_tokens: Vec<String>,
    /// 每个槽位在已背句里自然出现过的候选词（用于海马体造句时顺手「蒙」出缺漏客观词）
    pub slot_fillers: Vec<Vec<String>>,
    pub support_count: usize,
}

#[derive(Debug, Clone)]
pub struct RealizeRequest {
    /// 推理层推出的关键客观词（允许无序、允许还不全，也可包含动作词或试探词）
    pub key_words: Vec<String>,
    /// 关系层已验出「不匹配」并删掉的候选词，海马体再次造句/蒙词时必须避开
    pub forbidden_words: Vec<String>,
    /// 可选：推理层已确定的方向约束 (A, B)，表示 A 必须在 B 之前出现
    pub directed_hints: Vec<(String, String)>,
    /// 可选：指定句式线索词（如 "封"、"攻打"），为空时自动从 key_words 中匹配
    pub frame_hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealizeSource {
    /// 死记库精确原句直出（可能顺手蒙出缺漏词）
    EpisodicVerbatim,
    /// 召回句式骨架 + 64 维编码器最低异常能量一次性排座/补蒙成句
    SkeletonRealized,
    /// 未匹配到可用骨架时的保底按提示直拼
    FallbackDirect,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RealizeResult {
    pub sentence: String,
    pub used_words: Vec<String>,
    pub unused_words: Vec<String>,
    /// 海马体为了把句子造完整，自己顺手「蒙」进去的新客观词（交回关系层检验，匹配留下、不匹配删掉再造）
    pub guessed_words: Vec<String>,
    pub fluency_energy: f64,
    pub source: RealizeSource,
}

#[derive(Debug, Clone, Default)]
pub struct SparseEpisodicBank {
    entries: Vec<EpisodicEntry>,
    /// 精确原句去重（保留首次录入顺序与物理不可变前缀）
    seen_raw: FxHashMap<String, usize>,
    /// 稀疏倒排索引：content token -> entry_ids
    inverted: FxHashMap<String, Vec<usize>>,
    /// 形态学字符双字倒排索引（仅用于未整词命中的开放词表子词对齐，零硬编码同义词表）
    bigram_inverted: FxHashMap<(char, char), Vec<usize>>,
    /// 海马体内部私有 64 维表层语义键（严格禁止暴露给推理层！）
    surface_keys: Vec<Option<[f64; 64]>>,
    /// 纯 LCS 自动沉淀出的句式骨架
    skeletons: Vec<LearnedSkeleton>,
    skeleton_index: FxHashMap<Vec<SkeletonPart>, usize>,
}

fn is_punct_token(tok: &str) -> bool {
    !tok.is_empty() && tok.chars().all(is_boundary_punct)
}

impl SparseEpisodicBank {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[EpisodicEntry] {
        &self.entries
    }

    pub fn entry(&self, id: usize) -> Option<&EpisodicEntry> {
        self.entries.get(id)
    }

    pub(crate) fn set_surface_key(&mut self, id: usize, key: [f64; 64]) {
        if id < self.surface_keys.len() {
            self.surface_keys[id] = Some(key);
        }
    }

    pub(crate) fn surface_key(&self, id: usize) -> Option<&[f64; 64]> {
        self.surface_keys.get(id).and_then(|o| o.as_ref())
    }

    pub fn skeleton_count(&self) -> usize {
        self.skeletons.len()
    }

    /// 计算前 `prefix_len` 条记忆的确定性内容指纹，用于严格验证「后续追加新记忆对旧记忆 0-bit 破坏」。
    pub fn prefix_checksum(&self, prefix_len: usize) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let lim = prefix_len.min(self.entries.len());
        for e in &self.entries[..lim] {
            for b in e.raw_text.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x0100_0000_01b3);
            for tok in &e.tokens {
                for b in tok.as_bytes() {
                    h ^= *b as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                h ^= 0xfe;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    /// 写入一条精确原句记忆（只追加、绝不改写已有条目）。
    pub fn memorize(&mut self, raw_text: &str, tokens: Vec<String>) -> usize {
        if let Some(&existing_id) = self.seen_raw.get(raw_text) {
            return existing_id;
        }
        let id = self.entries.len();
        let content_tokens: Vec<String> = tokens
            .iter()
            .filter(|t| !is_punct_token(t))
            .cloned()
            .collect();

        let mut unique_in_sent: FxHashSet<&str> = FxHashSet::default();
        for tok in &content_tokens {
            if unique_in_sent.insert(tok.as_str()) {
                self.inverted.entry(tok.clone()).or_default().push(id);
            }
        }
        let raw_chars: Vec<char> = raw_text
            .chars()
            .filter(|c| !is_boundary_punct(*c) && !c.is_whitespace())
            .collect();
        let mut unique_bg: FxHashSet<(char, char)> = FxHashSet::default();
        for w in raw_chars.windows(2) {
            let bg = (w[0], w[1]);
            if unique_bg.insert(bg) {
                self.bigram_inverted.entry(bg).or_default().push(id);
            }
        }

        let entry = EpisodicEntry {
            id,
            raw_text: raw_text.to_string(),
            tokens,
            content_tokens,
        };
        self.seen_raw.insert(raw_text.to_string(), id);
        self.entries.push(entry);
        self.surface_keys.push(None);
        id
    }

    /// 按线索词集做稀疏精确召回（仅扫描倒排命中的条目，按命中数与覆盖率排序，绝不对无关条目求平均）。
    pub fn recall(&self, cue_tokens: &[String], top_k: usize) -> Vec<EpisodicHit> {
        let cues: Vec<&str> = cue_tokens
            .iter()
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty() && !is_punct_token(s))
            .collect();
        if cues.is_empty() {
            return Vec::new();
        }
        let mut hit_counts: FxHashMap<usize, usize> = FxHashMap::default();
        let mut unique_cues: FxHashSet<&str> = FxHashSet::default();
        for &c in &cues {
            if !unique_cues.insert(c) {
                continue;
            }
            if let Some(ids) = self.inverted.get(c) {
                for &id in ids {
                    *hit_counts.entry(id).or_insert(0) += 1;
                }
            }
        }

        let total_cues = unique_cues.len();
        let mut hits: Vec<EpisodicHit> = hit_counts
            .into_iter()
            .map(|(entry_id, matched_cues)| {
                let entry = &self.entries[entry_id];
                let exact_order_match = check_subsequence_order(&cues, &entry.content_tokens);
                EpisodicHit {
                    entry_id,
                    raw_text: entry.raw_text.clone(),
                    matched_cues,
                    total_cues,
                    exact_order_match,
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            b.matched_cues
                .cmp(&a.matched_cues)
                .then_with(|| b.exact_order_match.cmp(&a.exact_order_match))
                .then_with(|| {
                    self.entries[a.entry_id]
                        .content_tokens
                        .len()
                        .cmp(&self.entries[b.entry_id].content_tokens.len())
                })
                .then_with(|| a.entry_id.cmp(&b.entry_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// 无平均稀释的稀疏 IDF 精确召回：
    /// - 严格仅对倒排命中的实词/开关词做稀有度加权求和（`Σ ln(1 + N / df(c))`），绝不除以句长稀释；
    /// - 对未整词命中的开放词表词，使用形态学相邻双字倒排作温和补充，零硬编码词表/停用词表。
    pub fn recall_sparse_idf(&self, cue_tokens: &[String], top_k: usize) -> Vec<(EpisodicHit, f64)> {
        let cues: Vec<&str> = cue_tokens
            .iter()
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty() && !is_punct_token(s))
            .collect();
        if cues.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }
        let total_n = self.entries.len() as f64;
        let mut hit_counts: FxHashMap<usize, usize> = FxHashMap::default();
        let mut idf_scores: FxHashMap<usize, f64> = FxHashMap::default();
        let mut unique_cues: FxHashSet<&str> = FxHashSet::default();

        for &c in &cues {
            if !unique_cues.insert(c) {
                continue;
            }
            if let Some(ids) = self.inverted.get(c) {
                let df = ids.len().max(1) as f64;
                let idf = (1.0 + total_n / df).ln();
                for &id in ids {
                    *hit_counts.entry(id).or_insert(0) += 1;
                    *idf_scores.entry(id).or_insert(0.0) += idf;
                }
            } else {
                // 开放词表子词形态学对齐：避免分词粒度差异（「金毛幼犬」vs「幼犬」）导致精确库漏检
                let chs: Vec<char> = c
                    .chars()
                    .filter(|ch| !is_boundary_punct(*ch) && !ch.is_whitespace())
                    .collect();
                let mut seen_bg_entry: FxHashSet<usize> = FxHashSet::default();
                for w in chs.windows(2) {
                    if let Some(ids) = self.bigram_inverted.get(&(w[0], w[1])) {
                        let df = ids.len().max(1) as f64;
                        let idf = 0.5 * (1.0 + total_n / df).ln();
                        for &id in ids {
                            if seen_bg_entry.insert(id) {
                                *hit_counts.entry(id).or_insert(0) += 1;
                            }
                            *idf_scores.entry(id).or_insert(0.0) += idf;
                        }
                    }
                }
            }
        }

        let total_cues = unique_cues.len();
        let mut scored: Vec<(EpisodicHit, f64)> = idf_scores
            .into_iter()
            .map(|(entry_id, idf_score)| {
                let entry = &self.entries[entry_id];
                let matched_cues = hit_counts.get(&entry_id).copied().unwrap_or(0);
                let exact_order_match = check_subsequence_order(&cues, &entry.content_tokens);
                (
                    EpisodicHit {
                        entry_id,
                        raw_text: entry.raw_text.clone(),
                        matched_cues,
                        total_cues,
                        exact_order_match,
                    },
                    idf_score,
                )
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.0.matched_cues.cmp(&a.0.matched_cues))
                .then_with(|| b.0.exact_order_match.cmp(&a.0.exact_order_match))
                .then_with(|| a.0.entry_id.cmp(&b.0.entry_id))
        });
        scored.truncate(top_k);
        scored
    }

    /// 实例级换位冲突检测：检查输入词序是否与死记库中已背过的原句「词集高度一致但顺序相反」。
    pub fn check_order_conflicts(&self, query_tokens: &[String]) -> Vec<EpisodicOrderConflict> {
        let q_content: Vec<&str> = query_tokens
            .iter()
            .map(|s| s.as_str())
            .filter(|s| !is_punct_token(s))
            .collect();
        if q_content.len() < 2 {
            return Vec::new();
        }

        let mut cand_counts: FxHashMap<usize, usize> = FxHashMap::default();
        let mut q_pos: FxHashMap<&str, usize> = FxHashMap::default();
        for (idx, &tok) in q_content.iter().enumerate() {
            q_pos.entry(tok).or_insert(idx);
            if let Some(ids) = self.inverted.get(tok) {
                for &id in ids {
                    *cand_counts.entry(id).or_insert(0) += 1;
                }
            }
        }

        let mut conflicts = Vec::new();
        for (entry_id, shared) in cand_counts {
            let entry = &self.entries[entry_id];
            // 仅在词集几乎完全重合（同事件）且内容词数一致时判实例级换位冲突
            if entry.content_tokens.len() != q_content.len() || shared < q_content.len() {
                continue;
            }
            // 若原句与查询句完全同序，则无冲突（注意：如果语料本身对称背过正反两句，下面会再过滤）
            if entry
                .content_tokens
                .iter()
                .map(|s| s.as_str())
                .eq(q_content.iter().copied())
            {
                // 查到了完全一致的正向记忆，说明当前句本身是已背正例，直接无冲突返回
                return Vec::new();
            }

            let mut m_pos: FxHashMap<&str, usize> = FxHashMap::default();
            for (idx, tok) in entry.content_tokens.iter().enumerate() {
                m_pos.entry(tok.as_str()).or_insert(idx);
            }
            // 找出首对顺序颠倒的词对
            let mut reversed: Option<(String, String)> = None;
            'outer: for i in 0..q_content.len() {
                for j in (i + 1)..q_content.len() {
                    let a = q_content[i];
                    let b = q_content[j];
                    if let (Some(&ma), Some(&mb)) = (m_pos.get(a), m_pos.get(b)) {
                        if ma > mb {
                            reversed = Some((a.to_string(), b.to_string()));
                            break 'outer;
                        }
                    }
                }
            }
            if let Some(pair) = reversed {
                conflicts.push(EpisodicOrderConflict {
                    memory_id: entry_id,
                    memory_text: entry.raw_text.clone(),
                    reversed_pair: pair,
                    shared_tokens: shared,
                });
            }
        }

        // 兜底：若分词边界在换位前后微调导致 token 数差 1，仍以严格 100% 同字袋（非标点字符多重集相等且序列不同）拦截角色反转！
        if conflicts.is_empty() {
            let q_chars: Vec<char> = q_content.iter().flat_map(|s| s.chars()).collect();
            if q_chars.len() >= 4 {
                let mut q_sorted = q_chars.clone();
                q_sorted.sort_unstable();
                let mut exact_char_match = false;
                let mut bag_hits: Vec<&EpisodicEntry> = Vec::new();
                for entry in &self.entries {
                    let e_chars: Vec<char> =
                        entry.content_tokens.iter().flat_map(|s| s.chars()).collect();
                    if e_chars.len() != q_chars.len() {
                        continue;
                    }
                    if e_chars == q_chars {
                        exact_char_match = true;
                        break;
                    }
                    let mut e_sorted = e_chars;
                    e_sorted.sort_unstable();
                    if e_sorted == q_sorted {
                        bag_hits.push(entry);
                    }
                }
                if !exact_char_match {
                    for entry in bag_hits {
                        let e_chars: Vec<char> =
                            entry.content_tokens.iter().flat_map(|s| s.chars()).collect();
                        let mut first_diff = (String::new(), String::new());
                        for (qc, ec) in q_chars.iter().zip(e_chars.iter()) {
                            if qc != ec {
                                first_diff = (qc.to_string(), ec.to_string());
                                break;
                            }
                        }
                        conflicts.push(EpisodicOrderConflict {
                            memory_id: entry.id,
                            memory_text: entry.raw_text.clone(),
                            reversed_pair: first_diff,
                            shared_tokens: q_chars.len(),
                        });
                    }
                }
            }
        }

        conflicts
    }

    /// 纯数据驱动（LCS 对齐）从已背句中自动沉淀句式骨架，不写死任何模板或虚词表。
    pub fn rebuild_skeletons(&mut self) {
        self.skeletons.clear();
        self.skeleton_index.clear();

        let n = self.entries.len();
        if n < 2 {
            return;
        }
        // 只对共享至少 1 个内容锚点词的句对做对齐（稀疏倒排避免 O(N²) 盲扫）
        let mut seen_pairs: FxHashSet<(usize, usize)> = FxHashSet::default();
        let mut discovered: Vec<Vec<SkeletonPart>> = Vec::new();
        for ids in self.inverted.values() {
            // 单锚点命中条目过多时限幅抽样前 48 条，保持纯 CPU 极快
            let cap = ids.len().min(48);
            for i in 0..cap {
                for j in (i + 1)..cap {
                    let a = ids[i].min(ids[j]);
                    let b = ids[i].max(ids[j]);
                    if !seen_pairs.insert((a, b)) {
                        continue;
                    }
                    if let Some(parts) = align_pair_to_skeleton(&self.entries[a].tokens, &self.entries[b].tokens) {
                        discovered.push(parts);
                    }
                }
            }
        }
        for parts in discovered {
            self.register_skeleton(parts);
        }

        // 二次归并：把仅有部分具体词不同的半骨架再做一次对齐，提炼出通用全槽骨架
        // 例如 `[刘邦, 封, Slot, 为, Slot, 。]` + `[周宁, 封, Slot, 为, Slot, 。]` -> `[Slot, 封, Slot, 为, Slot, 。]`
        let base_skels: Vec<Vec<SkeletonPart>> =
            self.skeletons.iter().map(|s| s.parts.clone()).collect();
        let m = base_skels.len().min(96);
        for i in 0..m {
            for j in (i + 1)..m {
                if let Some(parts) = align_skeleton_pair(&base_skels[i], &base_skels[j]) {
                    self.register_skeleton(parts);
                }
            }
        }

        // 统计每个骨架在死记库中的真实支撑句数，并顺便收集各槽位自然出现过的候选词（供缺词时顺手蒙答案）
        for skel in &mut self.skeletons {
            let mut sup = 0usize;
            let mut fillers: Vec<Vec<String>> = vec![Vec::new(); skel.num_slots];
            for e in &self.entries {
                if sentence_matches_skeleton(&e.tokens, &skel.parts) {
                    sup += 1;
                    let mut s_idx = 0usize;
                    for (tok, part) in e.tokens.iter().zip(skel.parts.iter()) {
                        if matches!(part, SkeletonPart::Slot) {
                            if !fillers[s_idx].iter().any(|x| x == tok) {
                                fillers[s_idx].push(tok.clone());
                            }
                            s_idx += 1;
                        }
                    }
                }
            }
            skel.support_count = sup;
            skel.slot_fillers = fillers;
        }
        self.skeletons.retain(|s| s.support_count >= 2 && s.num_slots >= 1 && s.num_slots <= 5);
        self.skeletons.sort_by(|a, b| {
            b.support_count
                .cmp(&a.support_count)
                .then_with(|| b.num_slots.cmp(&a.num_slots))
        });
        self.skeleton_index.clear();
        for (idx, s) in self.skeletons.iter().enumerate() {
            self.skeleton_index.insert(s.parts.clone(), idx);
        }
    }

    /// 判断某骨架在 `pos` 处的锚点，在更通用的同框架父骨架中是否退化为 Slot（说明它是具体实体锚点而非固定句式词）。
    fn is_slot_in_generalized_skeleton(&self, skel: &LearnedSkeleton, pos: usize) -> bool {
        for other in &self.skeletons {
            if other.parts.len() != skel.parts.len() || other.num_slots <= skel.num_slots {
                continue;
            }
            if !matches!(other.parts[pos], SkeletonPart::Slot) {
                continue;
            }
            let subsumes = skel.parts.iter().zip(other.parts.iter()).all(|(a, b)| {
                matches!(b, SkeletonPart::Slot) || a == b
            });
            if subsumes {
                return true;
            }
        }
        false
    }

    fn slot_tokens_of_entry<'a>(&self, entry: &'a EpisodicEntry) -> FxHashSet<&'a str> {
        // 找匹配该原句且槽位最通用的骨架，收集其中落在 Slot 位置上的词（纯数据驱动，无硬编码虚词表）
        let mut best_skel: Option<&LearnedSkeleton> = None;
        for skel in &self.skeletons {
            if sentence_matches_skeleton(&entry.tokens, &skel.parts) {
                let better = match best_skel {
                    None => true,
                    Some(prev) => {
                        skel.num_slots > prev.num_slots
                            || (skel.num_slots == prev.num_slots
                                && skel.support_count > prev.support_count)
                    }
                };
                if better {
                    best_skel = Some(skel);
                }
            }
        }
        let mut out = FxHashSet::default();
        if let Some(skel) = best_skel {
            for (tok, part) in entry.tokens.iter().zip(skel.parts.iter()) {
                if matches!(part, SkeletonPart::Slot) {
                    out.insert(tok.as_str());
                }
            }
        }
        out
    }

    fn register_skeleton(&mut self, parts: Vec<SkeletonPart>) {
        let num_slots = parts.iter().filter(|p| matches!(p, SkeletonPart::Slot)).count();
        let anchor_tokens: Vec<String> = parts
            .iter()
            .filter_map(|p| match p {
                SkeletonPart::Anchor(t) if !is_punct_token(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
        if num_slots == 0 || num_slots > 5 || anchor_tokens.is_empty() {
            return;
        }
        if let Some(&idx) = self.skeleton_index.get(&parts) {
            self.skeletons[idx].support_count += 1;
        } else {
            let idx = self.skeletons.len();
            self.skeleton_index.insert(parts.clone(), idx);
            self.skeletons.push(LearnedSkeleton {
                parts,
                num_slots,
                anchor_tokens,
                slot_fillers: vec![Vec::new(); num_slots],
                support_count: 1,
            });
        }
    }

    pub fn has_skeleton_anchor(&self, token: &str) -> bool {
        self.skeletons
            .iter()
            .any(|s| s.anchor_tokens.iter().any(|a| a == token))
    }

    /// 快速造句 + 蒙答案：
    /// 接收推理层定位出的关键客观词（可以还不全）+ 被删掉的 `forbidden_words`，
    /// 一次性排座出句；若缺槽位则顺手从死记库/骨架槽位池里蒙出候选词并在 `guessed_words` 中回报。
    pub fn realize(
        &self,
        req: &RealizeRequest,
        encoder: &BertHippocampusEncoder,
    ) -> RealizeResult {
        let forbidden: FxHashSet<&str> = req
            .forbidden_words
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        let mut unique_keys: Vec<String> = Vec::new();
        for w in &req.key_words {
            let t = w.trim();
            if !t.is_empty()
                && !is_punct_token(t)
                && !forbidden.contains(t)
                && !unique_keys.iter().any(|x| x == t)
            {
                unique_keys.push(t.to_string());
            }
        }
        if let Some(fh) = &req.frame_hint {
            let t = fh.trim();
            if !t.is_empty() && !unique_keys.iter().any(|x| x == t) {
                unique_keys.push(t.to_string());
            }
        }

        // 1. 死记快路径：若已背原句完整覆盖所有关键客观词、不含任何被删词且满足方向约束，直接原句蹦出
        //    （若原句里比 key_words 多出其他内容词，作为 guessed_words 回报给关系层验证）
        let hits = self.recall(&unique_keys, 16);
        for hit in &hits {
            if hit.matched_cues == unique_keys.len() {
                let entry = &self.entries[hit.entry_id];
                if forbidden.contains(entry.raw_text.as_str())
                    || entry
                        .content_tokens
                        .iter()
                        .any(|t| forbidden.contains(t.as_str()))
                {
                    continue;
                }
                if obeys_directed_hints(&entry.content_tokens, &req.directed_hints) {
                    let score = encoder.score_swap(&entry.raw_text);
                    // 用已学到的骨架区分「骨架锚点（如 为）」和「真实槽位客观词（如 韩信）」，
                    // 只把真正填入槽位的新词当作 guessed_words 回报，避免误把骨架字放进 forbidden。
                    let slot_set = self.slot_tokens_of_entry(entry);
                    let guessed_words: Vec<String> = entry
                        .content_tokens
                        .iter()
                        .filter(|t| {
                            !unique_keys.iter().any(|k| k == *t)
                                && (slot_set.is_empty() || slot_set.contains(t.as_str()))
                        })
                        .cloned()
                        .collect();
                    return RealizeResult {
                        sentence: entry.raw_text.clone(),
                        used_words: unique_keys,
                        unused_words: Vec::new(),
                        guessed_words,
                        fluency_energy: score.fluency_energy,
                        source: RealizeSource::EpisodicVerbatim,
                    };
                }
            }
        }

        // 2. 句式骨架召回 + 64 维双向编码器一次性排座（支持缺槽时顺手蒙词补齐）
        // 排序优先级：覆盖的 key_words 越多越好 > 蒙词越少越好 > 64 维异常能量越低越好
        let mut best: Option<(usize, usize, f64, String, Vec<String>, Vec<String>, Vec<String>)> =
            None;

        for skel in &self.skeletons {
            if let Some(fh) = &req.frame_hint {
                if !skel.anchor_tokens.iter().any(|a| a == fh) {
                    continue;
                }
            }
            if skel
                .anchor_tokens
                .iter()
                .any(|a| forbidden.contains(a.as_str()))
            {
                continue;
            }

            let mut matched_anchors = Vec::new();
            let mut remaining = Vec::new();
            for kw in &unique_keys {
                if skel.anchor_tokens.iter().any(|a| a == kw) {
                    matched_anchors.push(kw.clone());
                } else {
                    remaining.push(kw.clone());
                }
            }
            if matched_anchors.is_empty() {
                continue;
            }
            // 半具体骨架自带、但不在 key_words 里的锚点：若在同框架更通用的骨架中该位置是 Slot（如「周宁」），
            // 则它属于海马体蒙进来的实体词；若始终是固定 Anchor（如「为」），则是纯句式骨架字。
            let extra_entity_anchors: Vec<String> = skel
                .parts
                .iter()
                .enumerate()
                .filter_map(|(pos, part)| match part {
                    SkeletonPart::Anchor(a)
                        if !is_punct_token(a)
                            && !unique_keys.iter().any(|k| k == a)
                            && self.is_slot_in_generalized_skeleton(skel, pos) =>
                    {
                        Some(a.clone())
                    }
                    _ => None,
                })
                .collect();

            if remaining.len() >= skel.num_slots {
                // 情况 A：推理层给的词够填满全部槽位（纯排座）
                let mut perms: Vec<Vec<usize>> = Vec::new();
                let mut used_idx = vec![false; remaining.len()];
                let mut cur = Vec::with_capacity(skel.num_slots);
                gen_k_permutations(
                    remaining.len(),
                    skel.num_slots,
                    &mut used_idx,
                    &mut cur,
                    &mut perms,
                    240,
                );

                for perm in perms {
                    let mut assembled_tokens = Vec::with_capacity(skel.parts.len());
                    let mut slot_pos = 0usize;
                    for part in &skel.parts {
                        match part {
                            SkeletonPart::Anchor(a) => assembled_tokens.push(a.clone()),
                            SkeletonPart::Slot => {
                                assembled_tokens.push(remaining[perm[slot_pos]].clone());
                                slot_pos += 1;
                            }
                        }
                    }
                    let content_seq: Vec<String> = assembled_tokens
                        .iter()
                        .filter(|t| !is_punct_token(t))
                        .cloned()
                        .collect();
                    if !obeys_directed_hints(&content_seq, &req.directed_hints) {
                        continue;
                    }

                    let sent: String = assembled_tokens.concat();
                    if forbidden.contains(sent.as_str()) {
                        continue;
                    }
                    let mut energy = encoder.score_swap(&sent).fluency_energy;
                    if !self.check_order_conflicts(&assembled_tokens).is_empty() {
                        energy += 10.0;
                    }

                    let mut used_words = matched_anchors.clone();
                    for &idx in &perm {
                        used_words.push(remaining[idx].clone());
                    }
                    let unused_words: Vec<String> = remaining
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !perm.contains(i))
                        .map(|(_, w)| w.clone())
                        .collect();
                    let coverage = used_words.len();
                    let guess_cnt = extra_entity_anchors.len();

                    let better = match &best {
                        None => true,
                        Some((b_cov, b_guess, b_e, _, _, _, _)) => {
                            coverage > *b_cov
                                || (coverage == *b_cov && guess_cnt < *b_guess)
                                || (coverage == *b_cov && guess_cnt == *b_guess && energy < *b_e)
                        }
                    };
                    if better {
                        best = Some((
                            coverage,
                            guess_cnt,
                            energy,
                            sent,
                            used_words,
                            unused_words,
                            extra_entity_anchors.clone(),
                        ));
                    }
                }
            } else if remaining.len() + 1 == skel.num_slots {
                // 情况 B：差 1 个槽位（海马体顺手「蒙答案」补齐空槽，供关系层检验留/删）
                // 先枚举 remaining 占哪 (num_slots - 1) 个槽位及顺序
                let mut slot_perms: Vec<Vec<usize>> = Vec::new();
                let mut used_slot = vec![false; skel.num_slots];
                let mut cur_slots = Vec::with_capacity(remaining.len());
                gen_k_permutations(
                    skel.num_slots,
                    remaining.len(),
                    &mut used_slot,
                    &mut cur_slots,
                    &mut slot_perms,
                    60,
                );

                for sp in slot_perms {
                    // 找到那个空着的槽位
                    let empty_slot = (0..skel.num_slots).find(|s| !sp.contains(s)).unwrap();
                    let candidates = &skel.slot_fillers[empty_slot];
                    for cand in candidates.iter().take(16) {
                        if forbidden.contains(cand.as_str())
                            || unique_keys.iter().any(|k| k == cand)
                            || skel.anchor_tokens.iter().any(|a| a == cand)
                        {
                            continue;
                        }
                        let mut slot_vals: Vec<&str> = vec![""; skel.num_slots];
                        for (rem_i, &s_idx) in sp.iter().enumerate() {
                            slot_vals[s_idx] = remaining[rem_i].as_str();
                        }
                        slot_vals[empty_slot] = cand.as_str();

                        let mut assembled_tokens = Vec::with_capacity(skel.parts.len());
                        let mut s_ptr = 0usize;
                        for part in &skel.parts {
                            match part {
                                SkeletonPart::Anchor(a) => assembled_tokens.push(a.clone()),
                                SkeletonPart::Slot => {
                                    assembled_tokens.push(slot_vals[s_ptr].to_string());
                                    s_ptr += 1;
                                }
                            }
                        }
                        let content_seq: Vec<String> = assembled_tokens
                            .iter()
                            .filter(|t| !is_punct_token(t))
                            .cloned()
                            .collect();
                        if !obeys_directed_hints(&content_seq, &req.directed_hints) {
                            continue;
                        }

                        let sent: String = assembled_tokens.concat();
                        if forbidden.contains(sent.as_str()) {
                            continue;
                        }
                        let mut energy = encoder.score_swap(&sent).fluency_energy;
                        if !self.check_order_conflicts(&assembled_tokens).is_empty() {
                            energy += 10.0;
                        }

                        let mut used_words = matched_anchors.clone();
                        used_words.extend(remaining.iter().cloned());
                        let coverage = used_words.len();
                        let mut guessed = extra_entity_anchors.clone();
                        guessed.push(cand.clone());
                        let guess_cnt = guessed.len();

                        let better = match &best {
                            None => true,
                            Some((b_cov, b_guess, b_e, _, _, _, _)) => {
                                coverage > *b_cov
                                    || (coverage == *b_cov && guess_cnt < *b_guess)
                                    || (coverage == *b_cov
                                        && guess_cnt == *b_guess
                                        && energy < *b_e)
                            }
                        };
                        if better {
                            best = Some((
                                coverage,
                                guess_cnt,
                                energy,
                                sent,
                                used_words,
                                Vec::new(),
                                guessed,
                            ));
                        }
                    }
                }
            }
        }

        if let Some((_, _, energy, sentence, used_words, unused_words, guessed_words)) = best {
            return RealizeResult {
                sentence,
                used_words,
                unused_words,
                guessed_words,
                fluency_energy: energy,
                source: RealizeSource::SkeletonRealized,
            };
        }

        // 2b. 跨场景/新实体替槽造句：当推理层给出了新领域实体词 + 已知结果/动作锚点词，
        //     而死记原句的旧实体词被关系层拉黑（或不在 key_words 中）时，海马体借最相近的已背句骨架
        //     把新实体替入槽位、用 64 维编码器评顺口度，并将句中多出来的未点名实词回报为 `guessed_words` 供关系层反代入验真！
        let mut best_swap: Option<(usize, f64, String, Vec<String>, Vec<String>, Vec<String>)> =
            None;
        let partial_hits = self.recall(&unique_keys, 12);
        for hit in &partial_hits {
            let entry = &self.entries[hit.entry_id];
            if entry.content_tokens.len() < 2 {
                continue;
            }
            let unmatched_keys: Vec<String> = unique_keys
                .iter()
                .filter(|k| !entry.content_tokens.iter().any(|t| t == *k))
                .cloned()
                .collect();
            if unmatched_keys.is_empty() {
                continue;
            }
            // 找到原句中可被替换掉的旧槽位（优先替换已被 forbidden 拉黑的词，其次替换首个不在 unique_keys 里的实词）
            let mut replace_positions: Vec<usize> = Vec::new();
            for (pos, tok) in entry.content_tokens.iter().enumerate() {
                if forbidden.contains(tok.as_str()) {
                    replace_positions.push(pos);
                }
            }
            // 若原句里被拉黑的旧领域词比待填的新实体词还多，说明整条旧句属于异域模板，直接跳过绝不硬拼接碎词！
            if replace_positions.len() > unmatched_keys.len() {
                continue;
            }
            if replace_positions.is_empty() {
                let slot_set = self.slot_tokens_of_entry(entry);
                for (pos, tok) in entry.content_tokens.iter().enumerate() {
                    if !unique_keys.iter().any(|k| k == tok)
                        && (slot_set.is_empty() || slot_set.contains(tok.as_str()))
                    {
                        replace_positions.push(pos);
                        if replace_positions.len() >= unmatched_keys.len() {
                            break;
                        }
                    }
                }
            }
            if replace_positions.is_empty() {
                continue;
            }
            let mut cand_toks = entry.content_tokens.clone();
            let mut used_new = 0usize;
            for &pos in &replace_positions {
                if used_new < unmatched_keys.len() {
                    cand_toks[pos] = unmatched_keys[used_new].clone();
                    used_new += 1;
                } else {
                    cand_toks[pos].clear();
                }
            }
            cand_toks.retain(|t| !t.is_empty());
            // 若仍有被关系层拉黑的旧词残留在句中，跳过此模板（逼海马体避开所有黑名单词！）
            if cand_toks.iter().any(|t| forbidden.contains(t.as_str())) {
                continue;
            }
            if !obeys_directed_hints(&cand_toks, &req.directed_hints) {
                continue;
            }
            let sent = format!("{}。", cand_toks.concat());
            let energy = encoder.score_swap(&sent).fluency_energy;
            let used_words: Vec<String> = unique_keys
                .iter()
                .filter(|k| cand_toks.iter().any(|t| t == *k))
                .cloned()
                .collect();
            let unused_words: Vec<String> = unique_keys
                .iter()
                .filter(|k| !cand_toks.iter().any(|t| t == *k))
                .cloned()
                .collect();
            let guessed_words: Vec<String> = cand_toks
                .iter()
                .filter(|t| !unique_keys.iter().any(|k| k == *t))
                .cloned()
                .collect();
            let cov = used_words.len();
            let better = match &best_swap {
                None => true,
                Some((b_cov, b_e, _, _, _, _)) => cov > *b_cov || (cov == *b_cov && energy < *b_e),
            };
            if better {
                best_swap = Some((cov, energy, sent, used_words, unused_words, guessed_words));
            }
        }
        if let Some((_, energy, sentence, used_words, unused_words, guessed_words)) = best_swap {
            return RealizeResult {
                sentence,
                used_words,
                unused_words,
                guessed_words,
                fluency_energy: energy,
                source: RealizeSource::SkeletonRealized,
            };
        }

        // 3. 保底按 64 维编码器顺口度排座（尊重 directed_hints，带句号收口）
        let mut best_fb_sent = if unique_keys.is_empty() {
            String::new()
        } else {
            format!("{}。", unique_keys.concat())
        };
        let mut best_fb_energy = if best_fb_sent.is_empty() {
            0.0
        } else {
            encoder.score_swap(&best_fb_sent).fluency_energy
        };
        if unique_keys.len() >= 2 && unique_keys.len() <= 5 {
            let mut perms: Vec<Vec<usize>> = Vec::new();
            let mut used = vec![false; unique_keys.len()];
            let mut cur = Vec::with_capacity(unique_keys.len());
            gen_k_permutations(unique_keys.len(), unique_keys.len(), &mut used, &mut cur, &mut perms, 48);
            for perm in perms {
                let seq: Vec<String> = perm.iter().map(|&i| unique_keys[i].clone()).collect();
                if !obeys_directed_hints(&seq, &req.directed_hints) {
                    continue;
                }
                let s = format!("{}。", seq.concat());
                let e = encoder.score_swap(&s).fluency_energy;
                if e < best_fb_energy {
                    best_fb_energy = e;
                    best_fb_sent = s;
                }
            }
        }
        RealizeResult {
            sentence: best_fb_sent,
            used_words: unique_keys,
            unused_words: Vec::new(),
            guessed_words: Vec::new(),
            fluency_energy: best_fb_energy,
            source: RealizeSource::FallbackDirect,
        }
    }
}

fn check_subsequence_order(cues: &[&str], seq: &[String]) -> bool {
    let mut pos = 0usize;
    for &c in cues {
        let mut found = false;
        while pos < seq.len() {
            if seq[pos] == c {
                found = true;
                pos += 1;
                break;
            }
            pos += 1;
        }
        if !found {
            return false;
        }
    }
    true
}

fn obeys_directed_hints(content_tokens: &[String], hints: &[(String, String)]) -> bool {
    for (before, after) in hints {
        let pb = content_tokens.iter().position(|t| t == before);
        let pa = content_tokens.iter().position(|t| t == after);
        if let (Some(i), Some(j)) = (pb, pa) {
            if i >= j {
                return false;
            }
        }
    }
    true
}

fn gen_k_permutations(
    n: usize,
    k: usize,
    used: &mut [bool],
    cur: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if cur.len() == k {
        out.push(cur.clone());
        return;
    }
    for i in 0..n {
        if !used[i] {
            used[i] = true;
            cur.push(i);
            gen_k_permutations(n, k, used, cur, out, limit);
            cur.pop();
            used[i] = false;
            if out.len() >= limit {
                return;
            }
        }
    }
}

/// 等长词列对齐提炼骨架（差异位置抽象为 Slot，相同位置保留为 Anchor）。
fn align_pair_to_skeleton(a: &[String], b: &[String]) -> Option<Vec<SkeletonPart>> {
    if a.len() != b.len() || a.len() < 3 {
        return None;
    }
    let mut parts = Vec::with_capacity(a.len());
    let mut diffs = 0usize;
    let mut content_anchors = 0usize;
    for i in 0..a.len() {
        if a[i] == b[i] {
            if !is_punct_token(&a[i]) {
                content_anchors += 1;
            }
            parts.push(SkeletonPart::Anchor(a[i].clone()));
        } else {
            if is_punct_token(&a[i]) || is_punct_token(&b[i]) {
                return None;
            }
            diffs += 1;
            parts.push(SkeletonPart::Slot);
        }
    }
    if diffs >= 1 && content_anchors >= 1 {
        Some(parts)
    } else {
        None
    }
}

fn align_skeleton_pair(a: &[SkeletonPart], b: &[SkeletonPart]) -> Option<Vec<SkeletonPart>> {
    if a.len() != b.len() {
        return None;
    }
    let mut parts = Vec::with_capacity(a.len());
    let mut content_anchors = 0usize;
    let mut slots = 0usize;
    for i in 0..a.len() {
        if a[i] == b[i] {
            if let SkeletonPart::Anchor(t) = &a[i] {
                if !is_punct_token(t) {
                    content_anchors += 1;
                }
            } else {
                slots += 1;
            }
            parts.push(a[i].clone());
        } else {
            // 若任一端是标点锚点，不合并
            if let SkeletonPart::Anchor(t) = &a[i] {
                if is_punct_token(t) {
                    return None;
                }
            }
            if let SkeletonPart::Anchor(t) = &b[i] {
                if is_punct_token(t) {
                    return None;
                }
            }
            slots += 1;
            parts.push(SkeletonPart::Slot);
        }
    }
    if content_anchors >= 1 && slots >= 1 && slots <= 5 {
        Some(parts)
    } else {
        None
    }
}

fn sentence_matches_skeleton(tokens: &[String], parts: &[SkeletonPart]) -> bool {
    if tokens.len() != parts.len() {
        return false;
    }
    for (t, p) in tokens.iter().zip(parts.iter()) {
        match p {
            SkeletonPart::Anchor(a) => {
                if t != a {
                    return false;
                }
            }
            SkeletonPart::Slot => {
                if is_punct_token(t) {
                    return false;
                }
            }
        }
    }
    true
}

impl SparseEpisodicBank {
    pub(crate) fn write_binary<W: std::io::Write>(&self, w: &mut W) -> Result<(), String> {
        use crate::hippocampus_v2::bin_io::*;
        write_u64(w, self.entries.len() as u64)?;
        for (idx, e) in self.entries.iter().enumerate() {
            write_str(w, &e.raw_text)?;
            write_u64(w, e.tokens.len() as u64)?;
            for tok in &e.tokens {
                write_str(w, tok)?;
            }
            match self.surface_keys.get(idx).and_then(|o| o.as_ref()) {
                Some(k) => {
                    write_u8(w, 1)?;
                    write_f64_slice(w, k)?;
                }
                None => write_u8(w, 0)?,
            }
        }
        Ok(())
    }

    pub(crate) fn read_binary<R: std::io::Read>(r: &mut R) -> Result<Self, String> {
        use crate::hippocampus_v2::bin_io::*;
        let n = read_u64(r)? as usize;
        let mut bank = SparseEpisodicBank::new();
        for _ in 0..n {
            let raw_text = read_str(r)?;
            let tn = read_u64(r)? as usize;
            let mut tokens = Vec::with_capacity(tn);
            for _ in 0..tn {
                tokens.push(read_str(r)?);
            }
            let id = bank.memorize(&raw_text, tokens);
            if read_u8(r)? == 1 {
                let mut key = [0.0; 64];
                read_f64_slice(r, &mut key)?;
                bank.set_surface_key(id, key);
            }
        }
        if !bank.is_empty() {
            bank.rebuild_skeletons();
        }
        Ok(bank)
    }
}
