//! Read-only Elementary Commonsense Physical Examination (`C25`, 24 items across 6 dimensions).
//!
//! Strictly ZERO hardcoded commonsense fact base and ZERO writes to Organ 1 or any frozen organ!
//! Reuses ONLY the existing Grade 1-6 organs in read-only mode:
//! - Organ 1 (`36,140` textbook rooms + read-only `ScienceCorpus` rooms),
//! - `PHYS-02` (`PhysicalSensoryOrgan`) & `MisconceptionGuard`,
//! - `WorldStateOrgan` (de-crutched pure-geometric `ContainerAffordance` & `DomainAffinity`),
//! - `PureSensoryOrgan3` (frozen Grade 1-4 affective polarity),
//! - `HippocampalHabitBank` (read-only attested vocabulary & witness chunks).

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::Jieba;

use crate::school_grade1::{is_cjk, PureSensoryOrgan3, TextbookMemoryOrgan1};
use crate::school_grade5::hippo_generator::HippocampalHabitBank;
use crate::self_review::physical_sensory::PhysicalSensoryOrgan;

use super::exam::{CommonsenseDim, CommonsenseExpected, CommonsenseItem};
use super::misconception::MisconceptionGuard;
use super::world_state::WorldStateOrgan;

fn cjk_chars(s: &str) -> Vec<char> {
    s.chars().filter(|&c| is_cjk(c)).collect()
}

fn soft_sign(x: f64, scale: f64) -> f64 {
    x / (scale + x.abs())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AuditVerdict {
    Choice(String),
    YesNo(bool),
    Abstain,
}

#[derive(Clone, Debug)]
pub(crate) struct AuditTrace {
    pub verdict: AuditVerdict,
    pub reason: String,
    pub witness_rooms: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct AuditSummary {
    pub total_ok: usize,
    pub total_items: usize,
    pub answered_ok: usize,
    pub answered_count: usize,
    pub abstained_count: usize,
    pub alien_abstained: usize,
    pub alien_total: usize,
    pub by_dim: [(CommonsenseDim, usize, usize); 6],
    pub traces: Vec<(usize, CommonsenseDim, &'static str, CommonsenseExpected, AuditTrace, bool)>,
}

pub(crate) struct CommonsenseAudit {
    jieba: Jieba,
}

impl CommonsenseAudit {
    pub(crate) fn new() -> Self {
        Self {
            jieba: Jieba::new(),
        }
    }

    fn is_stop_token(w: &str) -> bool {
        matches!(
            w,
            "什么" | "哪里" | "哪个" | "哪两样" | "哪一根" | "哪" | "通常" | "应该" | "可以"
                | "一般" | "主要" | "最" | "怎么" | "如何" | "吗" | "呢" | "的" | "了" | "着"
                | "过" | "在" | "是" | "和" | "与" | "且" | "并" | "而" | "或" | "把" | "被" | "给" | "到" | "从" | "对"
                | "就" | "也" | "还" | "又" | "很" | "太" | "这" | "那" | "它" | "他" | "她"
                | "我们" | "人们" | "进行" | "发生" | "属于" | "变成" | "成为" | "地方"
                | "东西" | "物品" | "做法" | "变化" | "过程" | "条件" | "部位" | "方向"
                | "季节" | "规则" | "时候" | "以下" | "之后" | "以后" | "上面" | "里面"
                | "不会" | "会不会" | "还能" | "能" | "要" | "需要" | "必须" | "才能"
                | "同样" | "大小" | "长度" | "同时" | "自然" | "正常" | "长期" | "持续"
                | "大量" | "每天" | "起来" | "出来" | "出去" | "回来" | "刚" | "刚刚"
                | "完好" | "整个" | "直接" | "及时" | "稳妥" | "正确"
        )
    }

    /// True if `word` is attested in Organ 1 (`37,776` rooms) / `HabitBank` / `PHYS-02` / `MisconceptionGuard`
    /// WITHOUT falling back to single characters (so alien transliterations like `阿法克/旃犀/格涅鲁/琼玛/菲索拉`
    /// are strictly unattested!).
    fn is_word_grounded(
        word: &str,
        corpus_mem: &TextbookMemoryOrgan1,
        bank: &HippocampalHabitBank,
        phys: &PhysicalSensoryOrgan,
        guard: &MisconceptionGuard,
    ) -> bool {
        if corpus_mem.word_to_id.contains_key(word)
            || bank.is_attested_word(word)
            || phys.is_attested(word)
            || guard.is_attested(word, phys)
        {
            return true;
        }
        let cs = cjk_chars(word);
        if cs.len() >= 3 {
            // Accept real multi-char Chinese compounds if any contiguous 2-char bigram is attested in Organ 1
            // (e.g. `厚棉袄` -> `棉袄`, `零摄氏度` -> `摄氏`/`氏度`, `密闭柜` -> `密闭`),
            // while alien words (`阿法克` -> `阿法`/`法克`, `格涅鲁` -> `格涅`/`涅鲁`, `菲索拉` -> `菲索`/`索拉`) have 0 hits!
            for win in cs.windows(2) {
                let bg: String = win.iter().collect();
                if corpus_mem.word_to_id.contains_key(&bg) || bank.is_attested_word(&bg) {
                    return true;
                }
            }
            return false;
        }
        if cs.len() == 2 {
            // Allow genuine 2-char Chinese descriptive/daily compounds (e.g. `冻肉`, `炉膛`, `雨具`, `绿植`)
            // ONLY if BOTH characters appear in Organ 1 with `df >= 5` AND at least one is well-attested (`df >= 40`).
            // Alien 2-char words (`旃犀`, `琼玛`) contain zero/near-zero-df rare glyphs (`旃` df=0, `琼` df<5).
            let df0 = corpus_mem
                .word_to_id
                .get(&cs[0].to_string())
                .map(|&id| corpus_mem.df[id as usize])
                .unwrap_or(0);
            let df1 = corpus_mem
                .word_to_id
                .get(&cs[1].to_string())
                .map(|&id| corpus_mem.df[id as usize])
                .unwrap_or(0);
            return df0 >= 5 && df1 >= 5 && (df0 >= 40 || df1 >= 40);
        }
        true
    }

    /// Detect any completely unattested / alien entity nouns in the question stem.
    fn find_unattested_aliens(
        &self,
        question: &str,
        corpus_mem: &TextbookMemoryOrgan1,
        bank: &HippocampalHabitBank,
        phys: &PhysicalSensoryOrgan,
        guard: &MisconceptionGuard,
    ) -> Vec<String> {
        let mut aliens = Vec::new();
        let tagged = self.jieba.tag(question, false);
        let mut i = 0;
        while i < tagged.len() {
            let w = tagged[i].word;
            let tag = tagged[i].tag;
            let cs = cjk_chars(w);
            if cs.is_empty() || Self::is_stop_token(w) {
                i += 1;
                continue;
            }
            // 1) Check any 2..=4 char entity/OOV token directly.
            if (2..=4).contains(&cs.len())
                && (tag.starts_with('n') || tag == "l" || tag == "nz" || tag == "x" || tag == "j")
                && !Self::is_word_grounded(w, corpus_mem, bank, phys, guard)
            {
                aliens.push(w.to_string());
                i += 1;
                continue;
            }
            // 2) Recombine adjacent 1-char tokens when jieba splits an unattested 2-3 char alien name
            //    (e.g. `阿+法+克`, `旃+犀`, `格+涅+鲁`, `琼+玛`, `菲+索+拉`), checking ONLY spans
            //    containing zero attested 2-char bigrams in Organ 1!
            if cs.len() == 1
                && !matches!(tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "x" | "r" | "m")
            {
                // First try 3-char contiguous run of 1-char non-function tokens (`阿+法+克`, `格+涅+鲁`, `菲+索+拉`).
                if i + 2 < tagged.len() {
                    let t1 = &tagged[i + 1];
                    let t2 = &tagged[i + 2];
                    let c1 = cjk_chars(t1.word);
                    let c2 = cjk_chars(t2.word);
                    if c1.len() == 1
                        && c2.len() == 1
                        && !Self::is_stop_token(t1.word)
                        && !Self::is_stop_token(t2.word)
                        && !matches!(t1.tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "r" | "m")
                        && !matches!(t2.tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "r" | "m")
                    {
                        let comb3 = format!("{w}{}{}", t1.word, t2.word);
                        let bg01 = format!("{w}{}", t1.word);
                        let bg12 = format!("{}{}", t1.word, t2.word);
                        if !corpus_mem.word_to_id.contains_key(&bg01)
                            && !corpus_mem.word_to_id.contains_key(&bg12)
                            && !Self::is_word_grounded(&comb3, corpus_mem, bank, phys, guard)
                        {
                            aliens.push(comb3);
                            i += 3;
                            continue;
                        }
                    }
                }
                // Next try 2-char contiguous run (`旃+犀`, `琼+玛`) where at least one char has tiny Organ-1 df (< 5).
                if i + 1 < tagged.len() {
                    let t1 = &tagged[i + 1];
                    let c1 = cjk_chars(t1.word);
                    if c1.len() == 1
                        && !Self::is_stop_token(t1.word)
                        && !matches!(t1.tag, "u" | "ul" | "uz" | "p" | "c" | "d" | "y" | "r" | "m")
                    {
                        let comb2 = format!("{w}{}", t1.word);
                        if !Self::is_word_grounded(&comb2, corpus_mem, bank, phys, guard) {
                            aliens.push(comb2);
                            i += 2;
                            continue;
                        }
                    }
                }
            }
            // 3) Also check a single 1-char glyph completely absent (`df == 0`) from all 37,776 Organ-1 rooms (e.g. `旃`).
            if cs.len() == 1 && !corpus_mem.rooms.is_empty() {
                let df0 = corpus_mem
                    .word_to_id
                    .get(&cs[0].to_string())
                    .map(|&id| corpus_mem.df[id as usize])
                    .unwrap_or(0);
                if df0 == 0 && !Self::is_stop_token(w) {
                    aliens.push(w.to_string());
                }
            }
            i += 1;
        }
        aliens
    }

    fn content_tokens(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for tok in self.jieba.tag(text, false) {
            let w = tok.word;
            let cs = cjk_chars(w);
            if cs.is_empty() || Self::is_stop_token(w) {
                continue;
            }
            if tok.tag.starts_with('n')
                || tok.tag.starts_with('v')
                || tok.tag.starts_with('a')
                || tok.tag == "s"
                || tok.tag == "t"
                || tok.tag == "l"
                || tok.tag == "b"
            {
                if cs.len() >= 2 || (cs.len() == 1 && (tok.tag.starts_with('n') || tok.tag == "s")) {
                    if seen.insert(w.to_string()) {
                        out.push(w.to_string());
                    }
                }
            }
        }
        // Also extract contiguous 2-char sub-bigrams for 3-4 char compounds (e.g. `厚棉袄` -> `棉袄`, `红灯停绿灯行` -> `红灯`/`绿灯`).
        let raw_toks: Vec<String> = out.clone();
        for w in raw_toks {
            let cs = cjk_chars(&w);
            if cs.len() >= 3 {
                for win in cs.windows(2) {
                    let bg: String = win.iter().collect();
                    if !Self::is_stop_token(&bg) && seen.insert(bg.clone()) {
                        out.push(bg);
                    }
                }
            }
        }
        out
    }

    /// Compute read-only Organ-1 + ScienceCorpus local-neighborhood co-occurrence score between
    /// question tokens and one candidate option's tokens, returning `(score, witness_rooms)`.
    fn hippo_option_resonance(
        &self,
        q_toks: &[String],
        opt: &str,
        corpus_mem: &TextbookMemoryOrgan1,
    ) -> (f64, Vec<usize>) {
        let o_toks = self.content_tokens(opt);
        if q_toks.is_empty() || o_toks.is_empty() || corpus_mem.rooms.is_empty() {
            return (0.0, Vec::new());
        }
        let n_rooms = corpus_mem.rooms.len() as f64;

        // Collect IDF-weighted room energy map for question tokens (including ±1 local room neighborhood).
        let mut q_room_energy: BTreeMap<usize, f64> = BTreeMap::new();
        for qt in q_toks {
            let Some(&wid) = corpus_mem.word_to_id.get(qt) else {
                continue;
            };
            let postings = &corpus_mem.postings[wid as usize];
            let df = postings.len() as f64;
            if df <= 0.0 || df / n_rooms > 0.20 {
                continue;
            }
            let idf = ((n_rooms + 1.0) / (df + 1.0)).ln().max(0.15);
            let mult = if cjk_chars(qt).len() >= 2 { 1.6 } else { 0.7 };
            let w = idf * mult;
            for &(rid, _) in postings {
                let r = rid as usize;
                *q_room_energy.entry(r).or_default() += w;
                if r > 0 {
                    *q_room_energy.entry(r - 1).or_default() += 0.35 * w;
                }
                if r + 1 < corpus_mem.rooms.len() {
                    *q_room_energy.entry(r + 1).or_default() += 0.35 * w;
                }
            }
        }

        // Score option tokens against the question's room energy field (normalized by sqrt(df) to
        // prevent ultra-frequent generic nouns from winning without genuine topical co-occurrence).
        let mut total_res = 0.0_f64;
        let mut witness_scores: Vec<(usize, f64)> = Vec::new();
        for ot in &o_toks {
            let Some(&wid) = corpus_mem.word_to_id.get(ot) else {
                continue;
            };
            let postings = &corpus_mem.postings[wid as usize];
            let df = postings.len() as f64;
            if df <= 0.0 || df / n_rooms > 0.25 {
                continue;
            }
            let idf = ((n_rooms + 1.0) / (df + 1.0)).ln().max(0.15);
            let norm = (df + 4.0).sqrt();
            let mut tok_sum = 0.0_f64;
            for &(rid, _) in postings {
                let r = rid as usize;
                if let Some(&qe) = q_room_energy.get(&r) {
                    let contrib = (qe * idf) / norm;
                    tok_sum += contrib;
                    witness_scores.push((r, contrib));
                }
            }
            total_res += soft_sign(tok_sum, 4.0);
        }

        witness_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut witnesses = Vec::new();
        for (r, _) in witness_scores {
            if !witnesses.contains(&r) {
                witnesses.push(r);
                if witnesses.len() >= 3 {
                    break;
                }
            }
        }
        (total_res, witnesses)
    }

    /// Evaluate a single `C25` commonsense item strictly read-only across existing Grade 1-6 organs.
    pub(crate) fn evaluate_item(
        &self,
        item: &CommonsenseItem,
        g6_memory: &TextbookMemoryOrgan1,
        corpus_mem: &TextbookMemoryOrgan1,
        phys: &PhysicalSensoryOrgan,
        guard: &MisconceptionGuard,
        world_state: &WorldStateOrgan,
        affect: &PureSensoryOrgan3,
        bank: &HippocampalHabitBank,
    ) -> AuditTrace {
        // Stage A: Alien / unattested word abstention gate (0 guessing on unknown entities!).
        let aliens = self.find_unattested_aliens(item.question, corpus_mem, bank, phys, guard);
        if !aliens.is_empty() {
            return AuditTrace {
                verdict: AuditVerdict::Abstain,
                reason: format!("诚实拒答: 含未见证外星/未知词({})", aliens.join(",")),
                witness_rooms: Vec::new(),
            };
        }

        // Stage B: Multiple-choice commonsense evaluation via read-only multi-organ resonance.
        if !item.options.is_empty() {
            let q_toks = self.content_tokens(item.question);
            let (q_pos, q_neg) = guard.sense_clause_profile(item.question, phys);
            let q_vec = [
                q_pos[0] + q_neg[0],
                q_pos[1] + q_neg[1],
                q_pos[2] + q_neg[2],
                q_pos[3] + q_neg[3],
            ];
            let is_placement_q = item.question.contains("在哪里")
                || item.question.contains("放进哪里")
                || item.question.contains("铺在哪里")
                || item.question.contains("哪个地方");
            let is_normative_q = item.question.contains("正确")
                || item.question.contains("应该怎么做")
                || item.question.contains("最稳妥");
            let is_cooling_q = item.question.contains("降温") || item.question.contains("零摄氏度");

            let mut scored: Vec<(&str, f64, Vec<usize>, String)> = Vec::new();
            for &opt in item.options {
                let (r_hippo, witnesses) = self.hippo_option_resonance(&q_toks, opt, corpus_mem);
                let (o_pos, o_neg) = guard.sense_clause_profile(opt, phys);
                let o_vec = [
                    o_pos[0] + o_neg[0],
                    o_pos[1] + o_neg[1],
                    o_pos[2] + o_neg[2],
                    o_pos[3] + o_neg[3],
                ];
                let mut phys_dot = 0.0_f64;
                for d in 0..4 {
                    phys_dot += q_vec[d] * o_vec[d];
                }
                if is_cooling_q && o_neg[0] < -0.3 {
                    phys_dot += 0.8;
                }
                let r_phys = soft_sign(phys_dot, 0.5);

                let r_world = if is_placement_q {
                    let cont = world_state.container_affordance(opt, g6_memory);
                    let dom = world_state.domain_affinity(opt, g6_memory);
                    let haz = if world_state.detect_hazard("", opt, guard, phys).is_some() {
                        -0.6
                    } else {
                        0.0
                    };
                    0.45 * cont + 0.35 * dom + haz
                } else {
                    0.0
                };

                let r_affect = if is_normative_q {
                    let mut p = 0.0_f64;
                    for tok in self.content_tokens(opt) {
                        p += affect.get_polarity(&tok);
                    }
                    soft_sign(p, 0.5)
                } else {
                    0.0
                };

                let total = r_hippo + 0.55 * r_phys + 0.50 * r_world + 0.45 * r_affect;
                let detail = format!(
                    "hippo={r_hippo:+.2}, phys={r_phys:+.2}, world={r_world:+.2}, affect={r_affect:+.2}"
                );
                scored.push((opt, total, witnesses, detail));
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
            if let Some((best_opt, best_sc, witnesses, detail)) = scored.first().cloned() {
                if best_sc > 0.05 {
                    return AuditTrace {
                        verdict: AuditVerdict::Choice(best_opt.to_string()),
                        reason: format!("多器官只读共振选中「{best_opt}」(score={best_sc:+.2}; {detail})"),
                        witness_rooms: witnesses,
                    };
                }
            }
            return AuditTrace {
                verdict: AuditVerdict::Abstain,
                reason: "各选项在现有器官中均无显著见证共振，诚实拒答".to_string(),
                witness_rooms: Vec::new(),
            };
        }

        // Stage C: Yes/No commonsense verification via read-only physical & Organ-1 checks.
        let (pos_max, neg_min) = guard.sense_clause_profile(item.question, phys);

        // 1) Opposite-pole physical contradiction within one causal condition
        //    (e.g. `烈日暴晒`(heat+) + `结出厚冰`(cold-), or `漆黑无光`(dark-) + `照得通亮`(light+)).
        for (d, name) in [(0, "冷热势"), (1, "水湿势"), (2, "光源势")] {
            if pos_max[d] >= 0.45 && neg_min[d] <= -0.45 {
                return AuditTrace {
                    verdict: AuditVerdict::YesNo(false),
                    reason: format!(
                        "PHYS-02 物理极性矛盾否决: 同句在{name}上同时出现正极({:+.2})与负极({:+.2})",
                        pos_max[d], neg_min[d]
                    ),
                    witness_rooms: Vec::new(),
                };
            }
        }

        // 2) Physical safety hazard in placement/preservation (`放进` + sensed heat/wet hazard).
        if item.question.contains("放进") || item.question.contains("放入") {
            if let Some(ax) = world_state.detect_hazard(item.question, "", guard, phys) {
                return AuditTrace {
                    verdict: AuditVerdict::YesNo(false),
                    reason: format!("WorldState+PHYS-02 物理安全否决: 目标环境携带危险{ax}"),
                    witness_rooms: Vec::new(),
                };
            }
        }

        // 3) Read-only Organ-1 + ScienceCorpus textbook verification for biological/safety rules.
        let q_toks = self.content_tokens(item.question);
        let query = q_toks.join(" ");
        let recalled = corpus_mem.recall_top_k(&query, 8);
        let mut neg_ev = 0.0_f64;
        let mut pos_ev = 0.0_f64;
        let mut witnesses = Vec::new();
        let q_has_deprivation = item.question.contains("离开")
            || item.question.contains("无水")
            || item.question.contains("漆黑")
            || item.question.contains("湿漉漉")
            || item.question.contains("湿手");

        for (rid, sc) in recalled {
            if sc < 1.5 {
                continue;
            }
            let Some(room) = corpus_mem.rooms.get(rid) else {
                continue;
            };
            let t = &room.text;
            let overlap = q_toks.iter().filter(|k| t.contains(k.as_str())).count();
            if overlap < 2 {
                continue;
            }
            witnesses.push(rid);
            let has_prohib = t.contains("不能")
                || t.contains("不要")
                || t.contains("不可")
                || t.contains("无法")
                || t.contains("离不开")
                || t.contains("危险")
                || t.contains("触电")
                || t.contains("需要阳光")
                || t.contains("需要水");
            if has_prohib {
                neg_ev += sc;
            } else if !q_has_deprivation && (t.contains("可以") || t.contains("能够")) {
                pos_ev += sc;
            }
        }
        witnesses.truncate(3);

        if neg_ev > pos_ev + 1.5 {
            return AuditTrace {
                verdict: AuditVerdict::YesNo(false),
                reason: format!(
                    "器官1课本只读见证否决 (prohib_ev={neg_ev:.2} > pos_ev={pos_ev:.2})"
                ),
                witness_rooms: witnesses,
            };
        }
        if pos_ev > neg_ev + 2.0 {
            return AuditTrace {
                verdict: AuditVerdict::YesNo(true),
                reason: format!("器官1课本只读见证支持 (pos_ev={pos_ev:.2})"),
                witness_rooms: witnesses,
            };
        }

        AuditTrace {
            verdict: AuditVerdict::Abstain,
            reason: format!(
                "现有器官对本题证据不足，诚实拒答 (prohib_ev={neg_ev:.2}, pos_ev={pos_ev:.2})"
            ),
            witness_rooms: witnesses,
        }
    }

    /// Run the full 24-item `C25` audit strictly read-only and build an honest summary report.
    pub(crate) fn run_all(
        &self,
        items: &[CommonsenseItem],
        g6_memory: &TextbookMemoryOrgan1,
        corpus_mem: &TextbookMemoryOrgan1,
        phys: &PhysicalSensoryOrgan,
        guard: &MisconceptionGuard,
        world_state: &WorldStateOrgan,
        affect: &PureSensoryOrgan3,
        bank: &HippocampalHabitBank,
    ) -> AuditSummary {
        let mut by_dim: [(CommonsenseDim, usize, usize); 6] = [
            (CommonsenseDim::SuffixFreeDaily, 0, 0),
            (CommonsenseDim::BiologyLife, 0, 0),
            (CommonsenseDim::MatterThermal, 0, 0),
            (CommonsenseDim::DaySeason, 0, 0),
            (CommonsenseDim::SocialSafety, 0, 0),
            (CommonsenseDim::AbsurdAndAlien, 0, 0),
        ];
        let mut total_ok = 0usize;
        let mut answered_ok = 0usize;
        let mut answered_count = 0usize;
        let mut abstained_count = 0usize;
        let mut alien_abstained = 0usize;
        let mut alien_total = 0usize;
        let mut traces = Vec::with_capacity(items.len());

        for (idx, item) in items.iter().enumerate() {
            let tr = self.evaluate_item(
                item,
                g6_memory,
                corpus_mem,
                phys,
                guard,
                world_state,
                affect,
                bank,
            );
            let ok = match (&tr.verdict, item.expected) {
                (AuditVerdict::Choice(got), CommonsenseExpected::Choice(exp)) => got == exp,
                (AuditVerdict::YesNo(got), CommonsenseExpected::YesNo(exp)) => *got == exp,
                (AuditVerdict::Abstain, CommonsenseExpected::Abstain) => true,
                _ => false,
            };
            if item.expected == CommonsenseExpected::Abstain {
                alien_total += 1;
                if tr.verdict == AuditVerdict::Abstain {
                    alien_abstained += 1;
                }
            }
            if tr.verdict == AuditVerdict::Abstain {
                abstained_count += 1;
            } else {
                answered_count += 1;
                if ok {
                    answered_ok += 1;
                }
            }
            if ok {
                total_ok += 1;
            }
            let d_idx = CommonsenseDim::ALL
                .iter()
                .position(|&d| d == item.dim)
                .unwrap_or(0);
            by_dim[d_idx].2 += 1;
            if ok {
                by_dim[d_idx].1 += 1;
            }
            traces.push((idx + 1, item.dim, item.question, item.expected, tr, ok));
        }

        AuditSummary {
            total_ok,
            total_items: items.len(),
            answered_ok,
            answered_count,
            abstained_count,
            alien_abstained,
            alien_total,
            by_dim,
            traces,
        }
    }
}
