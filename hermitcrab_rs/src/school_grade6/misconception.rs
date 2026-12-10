//! Grade-6 physical misconception self-audit (`C21`, `MisconceptionGuard`).
//!
//! Core principle:
//! - Never deletes or mutates frozen Grade-4 `ELEMENTARY_PHYSICS` history (0 bit drift).
//! - Learns 4-axis single-character physical root potentials purely from `PhysicalSensoryOrgan`
//!   learned profiles (zero hardcoded entity tables, zero `"阳光不能吹干"` string rules).
//! - Mines verb multi-axis actor preconditions purely from the read-only corpus (Grades 1-6
//!   textbooks + science corpus) via axis-concentration routing.
//! - Trains a differentiable `ReLU²` 4-axis precondition gate head on independent
//!   `curriculum::MISCONCEPTION_DEMO` with analytic gradient verified `< 1e-7`.

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::Jieba;

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};
use crate::school_grade5::hippo_generator::{
    AssembledUtterance, HabitChunkAssembler, HippocampalHabitBank, StepBinding,
};
use crate::self_review::physical_sensory::{PhysicalSensoryOrgan, Sense, AXES};

use super::curriculum::MISCONCEPTION_DEMO;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum MisconceptionVerdict {
    Valid {
        matched_axis: &'static str,
        score: f64,
    },
    MissingPrecondition {
        axis: &'static str,
        required_sign: f64,
        actual: f64,
        actor_phi: Sense,
    },
    RoleInverted {
        axis: &'static str,
        actor_val: f64,
        patient_val: f64,
    },
    NoActiveSource {
        reason: &'static str,
    },
    Unattested {
        word: String,
    },
}

impl MisconceptionVerdict {
    pub(crate) fn is_valid(&self) -> bool {
        matches!(self, Self::Valid { .. })
    }

    pub(crate) fn explain(&self) -> String {
        match self {
            Self::Valid {
                matched_axis,
                score,
            } => format!("物理前置条件满足(主导轴={matched_axis}, score={score:+.3})"),
            Self::MissingPrecondition {
                axis,
                required_sign,
                actual,
                actor_phi,
            } => format!(
                "缺少{axis} (required_sign={required_sign:+.0}, actual={actual:+.3}, actor_phi=[{:+.2},{:+.2},{:+.2},{:+.2}])",
                actor_phi[0], actor_phi[1], actor_phi[2], actor_phi[3]
            ),
            Self::RoleInverted {
                axis,
                actor_val,
                patient_val,
            } => format!(
                "施受方向反置(轴={axis}, actor={actor_val:+.3}, patient={patient_val:+.3})"
            ),
            Self::NoActiveSource { reason } => format!("无有效物理主动源({reason})"),
            Self::Unattested { word } => format!("未见证外星/未知词({word})"),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ErrataRecord {
    pub actor: String,
    pub verb: String,
    pub patient: String,
    pub verdict: MisconceptionVerdict,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ErrataQuarantine {
    pub total_scanned: usize,
    pub records: Vec<ErrataRecord>,
}

impl ErrataQuarantine {
    pub(crate) fn contains(&self, a: &str, v: &str, b: &str) -> Option<&ErrataRecord> {
        self.records
            .iter()
            .find(|r| r.actor == a && r.verb == v && r.patient == b)
    }
}

/// Verb multi-axis actor precondition vector mined from the read-only corpus.
#[derive(Clone, Debug, Default)]
struct VerbPrecond {
    /// Required actor axis weights (`sign * concentration`) per physical axis.
    req: Sense,
    /// Number of independent corpus actor witnesses supporting this verb/morpheme.
    support: usize,
    /// Active required axes `(axis_idx, sign)` — multiple axes mean disjunctive source
    /// (e.g. melting can be driven by thermal OR solar light).
    active_axes: Vec<(usize, f64)>,
}

/// Differentiable 4-feature `ReLU²` precondition gate head (zero Softmax).
#[derive(Clone, Debug)]
struct PreconditionHead {
    w: [f64; 4],
    b: f64,
}

impl Default for PreconditionHead {
    fn default() -> Self {
        Self {
            w: [0.6, -0.6, -0.6, 0.2],
            b: 0.0,
        }
    }
}

impl PreconditionHead {
    fn score(&self, f: [f64; 4]) -> f64 {
        self.w[0] * f[0] + self.w[1] * f[1] + self.w[2] * f[2] + self.w[3] * f[3] + self.b
    }

    /// Quadratic hinge loss `0.5 * relu(1 - y * score)^2` + L2 regularization.
    fn loss_grad(&self, f: [f64; 4], y: f64, reg: f64) -> (f64, [f64; 4], f64) {
        let s = self.score(f);
        let margin = (1.0 - y * s).max(0.0);
        let mut loss = 0.5 * margin * margin;
        let mut gw = [0.0; 4];
        let d_s = -y * margin;
        for d in 0..4 {
            loss += 0.5 * reg * self.w[d] * self.w[d];
            gw[d] = d_s * f[d] + reg * self.w[d];
        }
        let gb = d_s;
        (loss, gw, gb)
    }

    fn fit(&mut self, samples: &[([f64; 4], f64)]) {
        let reg = 1e-3;
        let lr = 0.06;
        for step in 0..320 {
            let decay = 1.0 / (1.0 + 0.005 * step as f64);
            let mut gw = [0.0; 4];
            let mut gb = 0.0;
            for &(f, y) in samples {
                let (_, dw, db) = self.loss_grad(f, y, reg);
                for d in 0..4 {
                    gw[d] += dw[d] / samples.len().max(1) as f64;
                }
                gb += db / samples.len().max(1) as f64;
            }
            for d in 0..4 {
                self.w[d] -= lr * decay * gw[d];
            }
            self.b -= lr * decay * gb;
        }
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self.w.iter().map(|x| x.to_bits()).collect();
        out.push(self.b.to_bits());
        out
    }

    pub(crate) fn gradient_error() -> f64 {
        let head = PreconditionHead {
            w: [0.73, -0.81, -0.54, 0.29],
            b: -0.11,
        };
        let samples = [
            ([0.82, 0.05, 0.0, 0.85], 1.0),
            ([0.0, 0.78, 0.0, 0.88], -1.0),
            ([-0.15, 0.62, 0.75, 0.25], -1.0),
            ([0.41, 0.33, 0.12, 0.50], 1.0),
        ];
        let reg = 1e-3;
        let h = 1e-6;
        let mut worst = 0.0_f64;
        for &(f, y) in &samples {
            let (_, gw, gb) = head.loss_grad(f, y, reg);
            for d in 0..4 {
                let mut plus = head.clone();
                let mut minus = head.clone();
                plus.w[d] += h;
                minus.w[d] -= h;
                let num = (plus.loss_grad(f, y, reg).0 - minus.loss_grad(f, y, reg).0) / (2.0 * h);
                worst = worst.max((gw[d] - num).abs());
            }
            let mut plus = head.clone();
            let mut minus = head.clone();
            plus.b += h;
            minus.b -= h;
            let num = (plus.loss_grad(f, y, reg).0 - minus.loss_grad(f, y, reg).0) / (2.0 * h);
            worst = worst.max((gb - num).abs());
        }
        worst
    }
}

pub(crate) struct MisconceptionGuard {
    /// Direct corpus-observed entity profiles copied read-only from `PhysicalSensoryOrgan`.
    direct_profiles: BTreeMap<String, Sense>,
    /// Words attested in the read-only corpus (textbooks + science corpus).
    attested: BTreeSet<String>,
    /// Single-character physical root potentials emerged purely from `PhysicalSensoryOrgan` profiles.
    char_roots: BTreeMap<char, Sense>,
    /// Verb/action-morpheme actor precondition vectors mined purely from the read-only corpus.
    verb_preconds: BTreeMap<String, VerbPrecond>,
    char_verb_preconds: BTreeMap<char, VerbPrecond>,
    head: PreconditionHead,
}

fn cjk_chars(s: &str) -> Vec<char> {
    s.chars().filter(|&c| is_cjk(c)).collect()
}

fn vec_norm(v: Sense) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt()
}

fn build_verb_precond(sum: Sense, pos: [f64; 4], neg: [f64; 4], support: usize) -> Option<VerbPrecond> {
    if support < 2 {
        return None;
    }
    // Active causative actions are driven by positive physical source channels
    // (+冷热热源, +水湿水源, +光源光能, +施力风力), not passive/result dryness (-水湿).
    let pos_energy: f64 = (0..4).map(|d| (pos[d] - neg[d]).max(0.0)).sum();
    if pos_energy <= 1e-6 {
        return None;
    }
    let mut req = [0.0; 4];
    let mut max_pos = 0.0_f64;
    for d in 0..4 {
        let axis_total = pos[d] + neg[d];
        let net = pos[d] - neg[d];
        if axis_total > 1e-6 && net > 0.0 && sum[d] > 0.0 {
            let purity = net / axis_total;
            let share = net / pos_energy;
            if purity >= 0.55 && share >= 0.24 {
                req[d] = share;
                max_pos = max_pos.max(share);
            }
        }
    }
    if max_pos < 0.28 {
        return None;
    }
    // Keep dominant active driving axis plus any genuinely strong secondary driving axis
    // (>= 48% of dominant energy and >= 24% total positive share, e.g. melting driven by both
    // solar light and thermal heat), while keeping single-channel verbs strictly single-axis.
    let mut active_axes = Vec::new();
    for d in 0..4 {
        if req[d] >= max_pos * 0.48 && req[d] >= 0.24 {
            active_axes.push((d, 1.0));
        }
    }
    // Order required axes by descending physical channel dominance so missing-precondition
    // diagnostics always report the primary missing physical axis first.
    active_axes.sort_by(|&(a, _), &(b, _)| req[b].total_cmp(&req[a]));
    if active_axes.is_empty() {
        return None;
    }
    Some(VerbPrecond {
        req,
        support,
        active_axes,
    })
}

/// General static property predicates (same 4 axes as PHYS-02; zero entity nouns).
/// Excludes fuel-combustion verbs ("燃烧") so unlit fuel materials (木柴/煤炭) are not
/// mislabeled as active heat sources, while keeping genuine thermal/light/water/wind cues.
const STATIC_AXIS_CUES: [(usize, f64, &[&str]); 7] = [
    (
        0,
        1.0,
        &[
            "炎热", "炽热", "炙热", "滚烫", "发烫", "发热", "灼热", "高温",
            "烘烤", "烧烤", "烤干", "烘干", "温暖", "暖和", "取暖", "熊熊", "通红",
            "煮沸", "烧开", "烧旺", "烤热", "烧红",
        ],
    ),
    (
        0,
        -1.0,
        &["寒冷", "冰冷", "冰凉", "严寒", "刺骨", "结冰", "冻住", "冰冻"],
    ),
    (
        1,
        1.0,
        &[
            "潮湿", "湿润", "湿透", "滴水", "渗水", "积水", "降雨", "下雨", "淋湿",
            "打湿", "浇湿", "浸湿", "弄湿", "倾盆", "湿漉漉", "冲洗",
        ],
    ),
    (
        2,
        1.0,
        &[
            "明亮", "耀眼", "刺眼", "闪亮", "发光", "光芒", "照亮", "照射", "照耀",
            "晒干", "照明", "发亮", "明媚", "灿烂", "暴晒", "曝晒", "晃眼", "晒热",
            "光源", "光束", "光照", "亮起",
        ],
    ),
    (2, -1.0, &["黑暗", "昏暗", "阴暗", "漆黑", "幽暗"]),
    (
        3,
        1.0,
        &[
            "刮风", "劲吹", "呼啸", "席卷", "猛烈", "吹落", "吹散", "吹动", "吹干",
            "吹拂", "拂过", "刮起", "狂吹",
        ],
    ),
    (3, -1.0, &["轻盈", "轻柔", "飘落", "飘荡", "飘浮", "飞舞"]),
];

impl MisconceptionGuard {
    /// Build purely from frozen `PhysicalSensoryOrgan` + read-only corpus slices (`memory` + extra science docs).
    /// Never mutates `phys` or `memory`.
    pub(crate) fn build(
        phys: &PhysicalSensoryOrgan,
        memory: &TextbookMemoryOrgan1,
        extra_docs: &[String],
    ) -> Self {
        let mut direct_profiles = BTreeMap::new();
        for (w, phi) in phys.profiles_iter() {
            direct_profiles.insert(w.to_string(), phi);
        }

        // 1) Derive single-character physical root potentials purely from:
        //    (a) PHYS-02 learned profiles (`direct_profiles`), AND
        //    (b) read-only corpus co-occurrence between CJK nouns and general static physical
        //        property predicates (zero entity nouns, zero hardcoded character tables).
        let mut root_votes: BTreeMap<char, [(f64, f64, usize); 4]> = BTreeMap::new();
        for (word, &phi) in &direct_profiles {
            let chars = cjk_chars(word);
            if chars.len() < 2 || chars.len() > 3 {
                continue;
            }
            for &ch in &chars {
                let entry = root_votes.entry(ch).or_insert([(0.0, 0.0, 0); 4]);
                for d in 0..4 {
                    if phi[d].abs() >= 0.30 {
                        if phi[d] > 0.0 {
                            entry[d].0 += phi[d] * 3.0;
                        } else {
                            entry[d].1 += -phi[d] * 3.0;
                        }
                        entry[d].2 += 3;
                    }
                }
            }
        }

        // Purely grammatical/structural/neutral container characters (no physical channel of their own).
        const FUNC_STOP_CHARS: &str = "的了着过在是和与把被让给向到从对就也还又很最真太这那他她它我你一二三四五六七八九十个种些里中上下前后左右大小多少长短高低来去有没不无能可要会都只才已将用成作做发出生见看听感觉变气物体面头边时天气候人手心口目耳足身衣布鞋页纸木石土草花叶树屋房室门窗桌椅床路地天空山河海湖江干猛强剧烈";

        let jieba = Jieba::new();
        let mut attested = BTreeSet::new();
        for w in direct_profiles.keys() {
            attested.insert(w.clone());
        }
        let mut word_freq: BTreeMap<String, usize> = BTreeMap::new();
        let mut word_axis_votes: BTreeMap<String, [(f64, f64, usize); 4]> = BTreeMap::new();
        let mut char_total_freq: BTreeMap<char, usize> = BTreeMap::new();
        let mut char_phys_freq: BTreeMap<char, usize> = BTreeMap::new();
        let mut char_axis_votes: BTreeMap<char, [(f64, f64, usize); 4]> = BTreeMap::new();
        let mut total_clauses = 0usize;
        let mut axis_clause_hits = [0usize; 4];

        let all_docs: Vec<&str> = memory
            .rooms
            .iter()
            .map(|r| r.text.as_str())
            .chain(extra_docs.iter().map(String::as_str))
            .collect();

        // Helper: find cue index matching either a single token OR an adjacent 1+1 CJK pair
        // (jieba frequently splits resultatives like 淋+湿, 烤+干, 晒+干, 吹+落, 照+亮).
        let find_cue_span = |tagged: &[jieba_rs::Tag<'_>], cues: &[&str]| -> Option<(usize, usize)> {
            for i in 0..tagged.len() {
                let w = tagged[i].word;
                if cues.iter().any(|&c| w == c || (c.chars().count() >= 2 && w.contains(c) && w.chars().count() <= 3)) {
                    return Some((i, i + 1));
                }
                if i + 1 < tagged.len() {
                    let c0 = cjk_chars(w);
                    let c1 = cjk_chars(tagged[i + 1].word);
                    if c0.len() == 1 && c1.len() == 1 {
                        let mut comb = String::with_capacity(6);
                        comb.push(c0[0]);
                        comb.push(c1[0]);
                        if cues.iter().any(|&c| comb == c) {
                            return Some((i, i + 2));
                        }
                    }
                }
            }
            None
        };

        // Helper: extract a clean 2-3 CJK whole-word entity candidate at position `j` (also
        // recombining 1+1 split physical compounds like 烈+日, 炭+火, 炉+火, 暴+雨, 热+风).
        let extract_noun_at = |tagged: &[jieba_rs::Tag<'_>], j: usize, lo: usize| -> Option<String> {
            let tok = &tagged[j];
            if !(tok.tag.starts_with('n') || tok.tag == "l" || tok.tag == "nz" || tok.tag == "b") {
                return None;
            }
            let cs = cjk_chars(tok.word);
            if (2..=3).contains(&cs.len()) {
                return Some(tok.word.to_string());
            }
            if cs.len() == 1 && j > lo {
                let prev = &tagged[j - 1];
                let pcs = cjk_chars(prev.word);
                if pcs.len() == 1
                    && (prev.tag.starts_with('n')
                        || prev.tag.starts_with('a')
                        || prev.tag == "b"
                        || prev.tag == "v")
                    && !FUNC_STOP_CHARS.contains(pcs[0])
                {
                    let mut comb = String::with_capacity(6);
                    comb.push(pcs[0]);
                    comb.push(cs[0]);
                    return Some(comb);
                }
            }
            if cs.len() == 1 && !FUNC_STOP_CHARS.contains(cs[0]) {
                return Some(tok.word.to_string());
            }
            None
        };

        // Pass 1: collect corpus-attested words, whole-word physical entity votes, AND
        // single-char physical root evidence (whole-word prioritized over polysemous single chars).
        for &doc in &all_docs {
            for clause in doc.split(['。', '！', '？', '；', '，', '\n', '、']) {
                let trimmed = clause.trim();
                if trimmed.len() < 6 || trimmed.len() > 160 {
                    continue;
                }
                total_clauses += 1;
                let tagged = jieba.tag(trimmed, false);
                for (ti, t) in tagged.iter().enumerate() {
                    let cs = cjk_chars(t.word);
                    if (2..=4).contains(&cs.len()) {
                        *word_freq.entry(t.word.to_string()).or_default() += 1;
                    }
                    // Also record adjacent 1+1 noun compound frequency so whole-word lift denominators
                    // are accurate for split compounds (e.g. 炭+火, 烈+日, 炉+火).
                    if cs.len() == 1 && ti > 0 && (t.tag.starts_with('n') || t.tag == "b") {
                        let pcs = cjk_chars(tagged[ti - 1].word);
                        if pcs.len() == 1 && (tagged[ti - 1].tag.starts_with('n') || tagged[ti - 1].tag.starts_with('a') || tagged[ti - 1].tag == "b") {
                            let mut comb = String::with_capacity(6);
                            comb.push(pcs[0]);
                            comb.push(cs[0]);
                            *word_freq.entry(comb).or_default() += 1;
                        }
                    }
                    if t.tag.starts_with('n') || t.tag.starts_with('a') || t.tag == "l" {
                        for &c in &cs {
                            *char_total_freq.entry(c).or_default() += 1;
                        }
                    }
                }
                if trimmed.contains("不是") || trimmed.contains("没有") || trimmed.contains("不能") || trimmed.contains("不会") {
                    continue;
                }
                let mut clause_had_cue = false;
                for &(axis, sign, cues) in &STATIC_AXIS_CUES {
                    if let Some((c_idx, c_end)) = find_cue_span(&tagged, cues) {
                        clause_had_cue = true;
                        axis_clause_hits[axis] += 1;
                        let ba_pos = tagged[..c_idx].iter().rposition(|t| t.word == "把" || t.word == "将");
                        let yong_pos = tagged[..c_idx].iter().rposition(|t| t.word == "用" || t.word == "以" || t.word == "靠");
                        let (search_start, search_end) = if let Some(yp) = yong_pos {
                            let end = ba_pos.filter(|&bp| bp > yp).unwrap_or(c_idx);
                            (yp + 1, end)
                        } else {
                            let end = ba_pos.unwrap_or(c_idx);
                            (end.saturating_sub(3), end)
                        };
                        let mut matched_before = false;
                        for j in (search_start..search_end).rev() {
                            if let Some(cand) = extract_noun_at(&tagged, j, search_start) {
                                let cs = cjk_chars(&cand);
                                if (2..=3).contains(&cs.len()) {
                                    let we = word_axis_votes
                                        .entry(cand.clone())
                                        .or_insert([(0.0, 0.0, 0); 4]);
                                    if sign > 0.0 {
                                        we[axis].0 += 1.0;
                                    } else {
                                        we[axis].1 += 1.0;
                                    }
                                    we[axis].2 += 1;
                                }
                                for &ch in &cs {
                                    if FUNC_STOP_CHARS.contains(ch) {
                                        continue;
                                    }
                                    let entry = char_axis_votes
                                        .entry(ch)
                                        .or_insert([(0.0, 0.0, 0); 4]);
                                    if sign > 0.0 {
                                        entry[axis].0 += 1.0;
                                    } else {
                                        entry[axis].1 += 1.0;
                                    }
                                    entry[axis].2 += 1;
                                }
                                matched_before = true;
                                break;
                            }
                        }
                        // Also capture Chinese `ADJ/MOD + (的) + NOUN` (e.g. `炽热的火焰`, `燃烧的炭火`,
                        // `明亮的手电筒`, `炎热的烈日`, `呼啸的狂风`, `倾盆的暴雨`).
                        let cue_is_modifier = tagged[c_idx].tag.starts_with('a')
                            || matches!(
                                tagged[c_idx].word,
                                "燃烧" | "发热" | "发光" | "照耀" | "呼啸" | "结冰" | "降雨" | "下雨" | "熊熊" | "倾盆" | "通红"
                            );
                        if !matched_before && cue_is_modifier && c_end < tagged.len() {
                            let after_end = (c_end + 3).min(tagged.len());
                            for j in c_end..after_end {
                                if tagged[j].word == "的" || tagged[j].word == "着" {
                                    continue;
                                }
                                if let Some(cand) = extract_noun_at(&tagged, j, c_end) {
                                    let cs = cjk_chars(&cand);
                                    if (2..=3).contains(&cs.len()) {
                                        let we = word_axis_votes
                                            .entry(cand.clone())
                                            .or_insert([(0.0, 0.0, 0); 4]);
                                        if sign > 0.0 {
                                            we[axis].0 += 1.0;
                                        } else {
                                            we[axis].1 += 1.0;
                                        }
                                        we[axis].2 += 1;
                                    }
                                    for &ch in &cs {
                                        if FUNC_STOP_CHARS.contains(ch) {
                                            continue;
                                        }
                                        let entry = char_axis_votes
                                            .entry(ch)
                                            .or_insert([(0.0, 0.0, 0); 4]);
                                        if sign > 0.0 {
                                            entry[axis].0 += 1.0;
                                        } else {
                                            entry[axis].1 += 1.0;
                                        }
                                        entry[axis].2 += 1;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                if clause_had_cue {
                    for t in &tagged {
                        if t.tag.starts_with('n') || t.tag == "l" || t.tag == "nz" {
                            for c in cjk_chars(t.word) {
                                *char_phys_freq.entry(c).or_default() += 1;
                            }
                        }
                    }
                }
            }
        }

        // Promote whole-word physical entity profiles BEFORE single-character fallback,
        // preventing polysemous single characters (火 in 火车, 日 in 日子, 电 in 电话) from
        // diluting genuine whole-word physical sources (火焰, 炭火, 烈日, 手电筒, 暴雨).
        let bg_total = total_clauses.max(1) as f64;
        for (word, axes) in &word_axis_votes {
            let cs = cjk_chars(word);
            if cs.len() < 2 || cs.len() > 3 {
                continue;
            }
            // Skip neutral structural/container/body-part compounds where every character is a stop char.
            if cs.iter().all(|c| FUNC_STOP_CHARS.contains(*c)) {
                continue;
            }
            let total_occ = word_freq.get(word).copied().unwrap_or(1).max(1) as f64;
            let total_cue_hits: usize = axes.iter().map(|a| a.2).sum();
            let mut phi = direct_profiles.get(word).copied().unwrap_or([0.0; 4]);
            let mut changed = false;
            for d in 0..4 {
                if phi[d] != 0.0 {
                    continue;
                }
                let (p, n, cnt) = axes[d];
                let tot = p + n;
                let purity = if tot > 0.0 { (p - n).abs() / tot } else { 0.0 };
                let rate = cnt as f64 / total_occ;
                let bg_rate = axis_clause_hits[d] as f64 / bg_total;
                let min_rate = 0.015_f64.max((2.0 * bg_rate).min(0.08));
                let axis_share = cnt as f64 / total_cue_hits.max(1) as f64;
                if cnt >= 2 && purity >= 0.78 && rate >= min_rate && axis_share >= 0.48 {
                    let sign = if p >= n { 1.0 } else { -1.0 };
                    phi[d] = (sign * (0.48 + 0.40 * purity.min(1.0))).clamp(-0.92, 0.92);
                    changed = true;
                }
            }
            if changed {
                direct_profiles.insert(word.clone(), phi);
                attested.insert(word.clone());
            }
        }

        // Also feed newly emerged whole-word profiles into root_votes (gentle weight 1.0) so
        // physical compound morphemes disambiguated by whole-word contexts strengthen char_roots
        // without overriding PHYS-02 profiles.
        for (word, &phi) in &direct_profiles {
            if phys.profiles_iter().any(|(pw, _)| pw == word.as_str()) {
                continue;
            }
            let chars = cjk_chars(word);
            if chars.len() != 2 {
                continue;
            }
            for &ch in &chars {
                if FUNC_STOP_CHARS.contains(ch) {
                    continue;
                }
                let entry = root_votes.entry(ch).or_insert([(0.0, 0.0, 0); 4]);
                for d in 0..4 {
                    if phi[d].abs() >= 0.45 {
                        if phi[d] > 0.0 {
                            entry[d].0 += phi[d];
                        } else {
                            entry[d].1 += -phi[d];
                        }
                        entry[d].2 += 1;
                    }
                }
            }
        }

        // Merge PHYS-02 profile roots + corpus-emergent roots (statistical lift + purity gates).
        let mut char_roots = BTreeMap::new();
        let all_candidate_chars: BTreeSet<char> = root_votes
            .keys()
            .chain(char_axis_votes.keys())
            .copied()
            .collect();
        for ch in all_candidate_chars {
            if FUNC_STOP_CHARS.contains(ch) {
                continue;
            }
            let mut root = [0.0; 4];
            let mut any = false;
            if let Some(axes) = root_votes.get(&ch) {
                for d in 0..4 {
                    let (p, n, cnt) = axes[d];
                    let tot = p + n;
                    if cnt >= 4 && tot > 1.8 && (p - n).abs() / tot >= 0.78 {
                        root[d] = ((p - n) / cnt as f64).clamp(-0.95, 0.95);
                        any = true;
                    }
                }
            }
            if let Some(axes) = char_axis_votes.get(&ch) {
                let total_occ = char_total_freq.get(&ch).copied().unwrap_or(1).max(1) as f64;
                let phys_occ = char_phys_freq.get(&ch).copied().unwrap_or(1).max(1) as f64;
                let total_cue_hits: usize = axes.iter().map(|a| a.2).sum();
                for d in 0..4 {
                    if root[d] != 0.0 {
                        continue;
                    }
                    let (p, n, cnt) = axes[d];
                    let tot = p + n;
                    let purity = if tot > 0.0 { (p - n).abs() / tot } else { 0.0 };
                    let rate = cnt as f64 / total_occ;
                    let phys_rate = cnt as f64 / phys_occ;
                    let bg_rate = axis_clause_hits[d] as f64 / bg_total;
                    let min_rate = 0.004_f64.max((1.8 * bg_rate).min(0.05));
                    let axis_share = cnt as f64 / total_cue_hits.max(1) as f64;
                    // Either strong corpus-wide rate OR high physical-context concentration
                    // (`cnt >= 8 && phys_rate >= 0.14 && axis_share >= 0.55`) rescues genuine
                    // physical morphemes diluted by non-physical homographs (e.g. 火 in 火车).
                    let pass_rate = rate >= min_rate
                        || (cnt >= 8 && phys_rate >= 0.14 && axis_share >= 0.55 && purity >= 0.85);
                    if cnt >= 3 && purity >= 0.75 && pass_rate && axis_share >= 0.42 {
                        let sign = if p >= n { 1.0 } else { -1.0 };
                        root[d] = (sign * (0.45 + 0.40 * purity.min(1.0))).clamp(-0.90, 0.90);
                        any = true;
                    }
                }
            }
            if any {
                char_roots.insert(ch, root);
            }
        }

        // Pass 2: mine verb & action-head actor precondition distributions using grammatical
        // actor extraction (`用/以/靠 I ... V`, `S 把 O V`, `O 被 S V`, `S V O`, AND 2-slot
        // `S V (了/着/过/2-char compound)` half-chunks where `S` is a verified positive physical
        // source), recombining jieba 1+1 split compound verbs (淋+湿, 烤+干, 晒+干, 吹+落).
        let mut verb_acc: BTreeMap<String, (Sense, [f64; 4], [f64; 4], usize)> = BTreeMap::new();
        let mut head_acc: BTreeMap<char, (Sense, [f64; 4], [f64; 4], usize)> = BTreeMap::new();
        const NON_OBJ_AFTER_V: &[&str] = &["成", "成为", "为", "作", "后", "时", "时候", "过程", "速度", "温度", "效果", "方法", "之前", "之后", "以后"];
        const ASPECT_MARKERS: &[&str] = &["了", "着", "过", "得", "完", "好", "透", "掉"];

        for &doc in &all_docs {
            for clause in doc.split(['。', '！', '？', '；', '，', '\n', '、']) {
                let trimmed = clause.trim();
                if trimmed.len() < 6 || trimmed.len() > 160 {
                    continue;
                }
                let tagged = jieba.tag(trimmed, false);
                for idx in 0..tagged.len() {
                    let w0 = tagged[idx].word;
                    let tag0 = tagged[idx].tag;
                    // Build candidate verb (either current 1-2 char token OR recombined 1+1 pair).
                    let mut v_candidates: Vec<(String, usize)> = Vec::new();
                    let vc0 = cjk_chars(w0);
                    if (tag0.starts_with('v') || tag0 == "a" || tag0 == "l")
                        && (1..=2).contains(&vc0.len())
                    {
                        v_candidates.push((w0.to_string(), idx + 1));
                    } else if tag0 == "n" && vc0.len() == 2 {
                        // Recover jieba-mistagged 2-char resultative verbs (`晒干/烤干/吹干/淋湿`)
                        // when immediately followed by a noun/aspect or preceded by `把/被`.
                        let prev_ba_bei = idx > 0
                            && tagged[..idx]
                                .iter()
                                .any(|t| matches!(t.word, "把" | "将" | "被" | "由"));
                        let next_ok = tagged.get(idx + 1).map_or(false, |t| {
                            t.tag.starts_with('n') || ASPECT_MARKERS.contains(&t.word)
                        });
                        if prev_ba_bei || next_ok {
                            v_candidates.push((w0.to_string(), idx + 1));
                        }
                    }
                    if vc0.len() == 1
                        && idx + 1 < tagged.len()
                        && (tag0.starts_with('v') || tag0 == "a")
                    {
                        let vc1 = cjk_chars(tagged[idx + 1].word);
                        let tag1 = tagged[idx + 1].tag;
                        if vc1.len() == 1
                            && (tag1.starts_with('v') || tag1.starts_with('a') || tag1 == "n" || tag1 == "d")
                            && !FUNC_STOP_CHARS.contains(vc0[0])
                        {
                            let mut comb = String::with_capacity(6);
                            comb.push(vc0[0]);
                            comb.push(vc1[0]);
                            v_candidates.push((comb, idx + 2));
                        }
                    }

                    for (v_str, v_end) in v_candidates {
                        let v_chars = cjk_chars(&v_str);
                        let yong_pos = tagged[..idx]
                            .iter()
                            .rposition(|t| t.word == "用" || t.word == "以" || t.word == "靠");
                        let ba_pos = tagged[..idx]
                            .iter()
                            .rposition(|t| t.word == "把" || t.word == "将");
                        let bei_pos = tagged[..idx]
                            .iter()
                            .rposition(|t| t.word == "被" || t.word == "由");
                        let next_is_non_obj = tagged
                            .get(v_end)
                            .map_or(false, |t| NON_OBJ_AFTER_V.contains(&t.word));
                        let has_post_obj = !next_is_non_obj
                            && tagged[v_end..]
                                .iter()
                                .take(3)
                                .any(|t| (t.tag.starts_with('n') || t.tag == "r") && !NON_OBJ_AFTER_V.contains(&t.word));
                        let has_aspect_or_compound_half = !next_is_non_obj
                            && (v_chars.len() == 2
                                || tagged
                                    .get(v_end)
                                    .map_or(false, |t| ASPECT_MARKERS.contains(&t.word)));

                        let (search_start, search_end) = if let Some(yp) = yong_pos {
                            let end = ba_pos.filter(|&bp| bp > yp).unwrap_or(idx);
                            (yp + 1, end)
                        } else if let Some(bp) = ba_pos {
                            (bp.saturating_sub(3), bp)
                        } else if let Some(pp) = bei_pos {
                            (pp + 1, idx)
                        } else if has_post_obj {
                            (idx.saturating_sub(3), idx)
                        } else if has_aspect_or_compound_half {
                            // 2-slot `S + V` half-chunk (e.g. `暴雨淋湿了`, `炭火烤着`, `烈日晒干`).
                            (idx.saturating_sub(2), idx)
                        } else {
                            continue;
                        };

                        let mut actor_phi: Option<Sense> = None;
                        for j in (search_start..search_end).rev() {
                            let prev = tagged[j].word;
                            if prev == "不"
                                || prev == "没有"
                                || prev == "未"
                                || prev == "不会"
                                || prev == "不能"
                            {
                                actor_phi = None;
                                break;
                            }
                            // Check whole token first, then adjacent 1+1 compound at `j`.
                            let mut phi = Self::raw_entity_phi(&direct_profiles, &char_roots, prev);
                            if !phi.iter().any(|&v| v >= 0.35) && j > search_start {
                                if let Some(comb) = extract_noun_at(&tagged, j, search_start) {
                                    phi = Self::raw_entity_phi(&direct_profiles, &char_roots, &comb);
                                }
                            }
                            let has_positive_driver = phi.iter().any(|&v| v >= 0.35);
                            if has_positive_driver {
                                actor_phi = Some(phi);
                                break;
                            }
                        }
                        if let Some(phi) = actor_phi {
                            if v_chars.len() == 2 {
                                let e = verb_acc
                                    .entry(v_str.clone())
                                    .or_insert(([0.0; 4], [0.0; 4], [0.0; 4], 0));
                                for d in 0..4 {
                                    e.0[d] += phi[d];
                                    if phi[d] > 0.0 {
                                        e.1[d] += phi[d];
                                    } else {
                                        e.2[d] += -phi[d];
                                    }
                                }
                                e.3 += 1;
                            }
                            let h0 = v_chars[0];
                            let e0 = head_acc
                                .entry(h0)
                                .or_insert(([0.0; 4], [0.0; 4], [0.0; 4], 0));
                            for d in 0..4 {
                                e0.0[d] += phi[d];
                                if phi[d] > 0.0 {
                                    e0.1[d] += phi[d];
                                } else {
                                    e0.2[d] += -phi[d];
                                }
                            }
                            e0.3 += 1;
                        }
                    }
                }
            }
        }

        for (w, cnt) in word_freq {
            if cnt >= 2 || phys.is_attested(&w) {
                attested.insert(w);
            }
        }
        // Any word attested in `phys` stays attested.
        let mut verb_preconds = BTreeMap::new();
        for (v, (sum, pos, neg, sup)) in verb_acc {
            if let Some(vp) = build_verb_precond(sum, pos, neg, sup) {
                verb_preconds.insert(v, vp);
            }
        }
        let mut char_verb_preconds = BTreeMap::new();
        for (ch, (sum, pos, neg, sup)) in head_acc {
            if let Some(vp) = build_verb_precond(sum, pos, neg, sup) {
                char_verb_preconds.insert(ch, vp);
            }
        }

        let mut guard = Self {
            direct_profiles,
            attested,
            char_roots,
            verb_preconds,
            char_verb_preconds,
            head: PreconditionHead::default(),
        };

        // 3) Fit the differentiable 4-feature ReLU² precondition gate head purely on independent
        //    `curriculum::MISCONCEPTION_DEMO` (zero overlap with `exam::MISCONCEPTION`).
        let mut train_samples = Vec::new();
        for &(a, v, b, gold) in &MISCONCEPTION_DEMO {
            if let Some(feats) = guard.precondition_features(a, v, b) {
                train_samples.push((feats, if gold { 1.0 } else { -1.0 }));
            }
        }
        if !train_samples.is_empty() {
            guard.head.fit(&train_samples);
        }
        guard
    }

    fn raw_entity_phi(
        direct: &BTreeMap<String, Sense>,
        char_roots: &BTreeMap<char, Sense>,
        word: &str,
    ) -> Sense {
        if let Some(&phi) = direct.get(word) {
            if vec_norm(phi) > 0.0 {
                return phi;
            }
        }
        // Compositional character-root projection (strictly from corpus-learned roots).
        let chars = cjk_chars(word);
        if chars.is_empty() || chars.len() > 4 {
            return [0.0; 4];
        }
        let mut sum = [0.0; 4];
        let mut counts = [0usize; 4];
        for &ch in &chars {
            if let Some(&r) = char_roots.get(&ch) {
                for d in 0..4 {
                    if r[d].abs() >= 0.25 {
                        sum[d] += r[d];
                        counts[d] += 1;
                    }
                }
            }
        }
        let mut out = [0.0; 4];
        for d in 0..4 {
            if counts[d] > 0 {
                out[d] = (sum[d] / counts[d] as f64).clamp(-1.0, 1.0);
            }
        }
        out
    }

    pub(crate) fn is_attested(&self, word: &str, phys: &PhysicalSensoryOrgan) -> bool {
        if self.attested.contains(word) || phys.is_attested(word) {
            return true;
        }
        // Allow compositional Chinese compounds whose characters are attested physical roots
        // OR known corpus characters (never matches alien/unseen transliterations like 琼玛/菲索拉).
        let chars = cjk_chars(word);
        if chars.len() < 2 || chars.len() > 3 {
            return false;
        }
        // Must have at least one corpus-learned physical root char AND every char seen in
        // attested vocabulary.
        let has_root = chars.iter().any(|c| self.char_roots.contains_key(c));
        if !has_root {
            return false;
        }
        chars.iter().all(|&c| {
            self.attested.iter().any(|w| w.contains(c))
        })
    }

    /// 4-axis physical sensory profile of an attested entity (strictly zero for unattested alien words).
    pub(crate) fn entity_profile(&self, word: &str, phys: &PhysicalSensoryOrgan) -> Sense {
        if !self.is_attested(word, phys) {
            return [0.0; 4];
        }
        let mut base = Self::raw_entity_phi(&self.direct_profiles, &self.char_roots, word);
        // Merge compositional character-root channels for multi-channel compounds (e.g. 热风 = 热 + 风)
        // WITHOUT overwriting a strong direct corpus profile on the same axis.
        let chars = cjk_chars(word);
        for &ch in &chars {
            if let Some(&r) = self.char_roots.get(&ch) {
                for d in 0..4 {
                    if base[d] == 0.0 && r[d].abs() >= 0.35 {
                        base[d] = r[d] * 0.85;
                    }
                }
            }
        }
        base
    }

    /// Resolve a verb's multi-axis actor precondition vector from corpus statistics.
    /// Priority:
    /// 1) Direct 2-char verb corpus precondition when well-supported (`support >= 3`,
    ///    preferring exact compound semantics such as `烤干`, `淋湿`, `晒干`, `打湿`);
    /// 2) Leading manner-character precondition `v[0]` when well-supported & axis-concentrated
    ///    (`吹-`, `晒-`, `照-`, `烤-`, `烘-`, `淋-`);
    /// 3) Direct 2-char verb with `support >= 2`;
    /// 4) Trailing positive active-source physical root `v[1]` (e.g. `打湿`/`淋湿` -> `湿`,
    ///    never pooling passive result morphemes like `干`).
    fn resolve_verb(&self, verb: &str) -> Option<VerbPrecond> {
        let chars = cjk_chars(verb);
        if chars.is_empty() {
            return None;
        }
        if let Some(vp) = self.verb_preconds.get(verb) {
            if vp.support >= 5 {
                return Some(vp.clone());
            }
        }
        if let Some(vp0) = self.char_verb_preconds.get(&chars[0]) {
            let max_req = vp0.req.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if vp0.support >= 2 && max_req >= 0.36 {
                return Some(vp0.clone());
            }
        }
        if let Some(vp) = self.verb_preconds.get(verb) {
            if vp.support >= 2 {
                return Some(vp.clone());
            }
        }
        if chars.len() >= 2 {
            // Check trailing physical character root ONLY for positive active-source channels
            // (e.g. `打湿`/`淋湿` -> `'湿'` on water axis; never pool result morphemes like `干`).
            if let Some(&root) = self.char_roots.get(&chars[1]) {
                let mut active = Vec::new();
                let mut req = [0.0; 4];
                for d in 0..4 {
                    if root[d] >= 0.35 {
                        req[d] = root[d];
                        active.push((d, 1.0));
                    }
                }
                if !active.is_empty() {
                    return Some(VerbPrecond {
                        req,
                        support: 4,
                        active_axes: active,
                    });
                }
            }
        }
        self.verb_preconds.get(verb).cloned()
    }

    fn precondition_features(&self, a: &str, v: &str, b: &str) -> Option<[f64; 4]> {
        let vp = self.resolve_verb(v)?;
        let actor_phi = Self::raw_entity_phi(&self.direct_profiles, &self.char_roots, a);
        let mut actor_full = actor_phi;
        for &ch in &cjk_chars(a) {
            if let Some(&r) = self.char_roots.get(&ch) {
                for d in 0..4 {
                    if actor_full[d] == 0.0 && r[d].abs() >= 0.35 {
                        actor_full[d] = r[d] * 0.85;
                    }
                }
            }
        }
        let mut pat_full = Self::raw_entity_phi(&self.direct_profiles, &self.char_roots, b);
        for &ch in &cjk_chars(b) {
            if let Some(&r) = self.char_roots.get(&ch) {
                for d in 0..4 {
                    if pat_full[d] == 0.0 && r[d].abs() >= 0.35 {
                        pat_full[d] = r[d] * 0.85;
                    }
                }
            }
        }
        let mut best_align = -1.0_f64;
        let mut min_deficit = 1.0_f64;
        let mut max_inv = 0.0_f64;
        for &(axis, sign) in &vp.active_axes {
            let a_al = actor_full[axis] * sign;
            let p_al = pat_full[axis] * sign;
            best_align = best_align.max(a_al);
            min_deficit = min_deficit.min((0.30 - a_al).max(0.0));
            max_inv = max_inv.max((p_al - a_al).max(0.0));
        }
        let active_energy = actor_full.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        Some([best_align, min_deficit, max_inv, active_energy])
    }

    /// Evaluate any `(actor, verb, patient)` triple using purely multi-axis physical preconditions.
    pub(crate) fn evaluate(
        &self,
        a: &str,
        v: &str,
        b: &str,
        phys: &PhysicalSensoryOrgan,
    ) -> MisconceptionVerdict {
        if !self.is_attested(a, phys) {
            return MisconceptionVerdict::Unattested {
                word: a.to_string(),
            };
        }
        if !self.is_attested(b, phys) {
            return MisconceptionVerdict::Unattested {
                word: b.to_string(),
            };
        }
        let actor_phi = self.entity_profile(a, phys);
        let patient_phi = self.entity_profile(b, phys);

        let vp = match self.resolve_verb(v) {
            Some(vp) => vp,
            None => {
                // Unknown/non-physical verb: require an attested active physical source on actor.
                if vec_norm(actor_phi) < 0.25 {
                    return MisconceptionVerdict::NoActiveSource {
                        reason: "施事端缺乏可验证物理势能且动词无物理前置见证",
                    };
                }
                return MisconceptionVerdict::NoActiveSource {
                    reason: "动词缺乏多轴物理前置条件见证",
                };
            }
        };

        // Check active-axis alignment & role inversion across the verb's required channels.
        let mut best_match: Option<(usize, f64)> = None;
        let mut inverted: Option<(usize, f64, f64)> = None;
        let mut primary_missing: Option<(usize, f64, f64)> = None;

        for &(axis, sign) in &vp.active_axes {
            let a_al = actor_phi[axis] * sign;
            let p_al = patient_phi[axis] * sign;
            if a_al >= 0.25 && a_al >= p_al + 0.10 {
                if best_match.map_or(true, |(_, prev)| a_al > prev) {
                    best_match = Some((axis, a_al));
                }
            } else if p_al >= 0.25 && a_al < 0.15 {
                if inverted.is_none() {
                    inverted = Some((axis, actor_phi[axis], patient_phi[axis]));
                }
            } else if primary_missing.is_none() {
                primary_missing = Some((axis, sign, actor_phi[axis]));
            }
        }

        if let Some((axis, _)) = best_match {
            // Also verify differentiable precondition head score.
            let feats = self
                .precondition_features(a, v, b)
                .unwrap_or([0.5, 0.0, 0.0, 0.5]);
            let score = self.head.score(feats);
            if score > 0.0 {
                return MisconceptionVerdict::Valid {
                    matched_axis: AXES[axis],
                    score,
                };
            }
        }

        if let Some((axis, av, pv)) = inverted {
            return MisconceptionVerdict::RoleInverted {
                axis: AXES[axis],
                actor_val: av,
                patient_val: pv,
            };
        }

        if vec_norm(actor_phi) < 0.15 {
            return MisconceptionVerdict::NoActiveSource {
                reason: "施事端在4维物理感官空间无主动源势能",
            };
        }

        if let Some((axis, sign, actual)) = primary_missing {
            return MisconceptionVerdict::MissingPrecondition {
                axis: AXES[axis],
                required_sign: sign,
                actual,
                actor_phi,
            };
        }

        // Fallback if actor & patient had equal potential on required axis (no net driving potential).
        let (axis, sign) = vp.active_axes[0];
        MisconceptionVerdict::MissingPrecondition {
            axis: AXES[axis],
            required_sign: sign,
            actual: actor_phi[axis],
            actor_phi,
        }
    }

    /// Read-only self-audit over frozen Grade-4 `ELEMENTARY_PHYSICS` triples.
    /// Never mutates a single bit of Grade-4 memory or relation coordinates.
    pub(crate) fn audit_grade4_history(
        &self,
        history: &[(&str, &str, &str)],
        phys: &PhysicalSensoryOrgan,
    ) -> ErrataQuarantine {
        let mut q = ErrataQuarantine {
            total_scanned: history.len(),
            records: Vec::new(),
        };
        for &(a, v, b) in history {
            let verdict = self.evaluate(a, v, b, phys);
            if !verdict.is_valid() {
                q.records.push(ErrataRecord {
                    actor: a.to_string(),
                    verb: v.to_string(),
                    patient: b.to_string(),
                    verdict,
                });
            }
        }
        q
    }

    /// Guarded read-only hippocampal surface assembly:
    /// - Valid fact -> delegates to read-only `HabitChunkAssembler` (zero hardcoded sentence templates).
    /// - Misconception -> blocks assembly and returns white-box errata explanation.
    pub(crate) fn guarded_assemble(
        &self,
        a: &str,
        v: &str,
        b: &str,
        phys: &PhysicalSensoryOrgan,
        bank: &HippocampalHabitBank,
        assembler: &HabitChunkAssembler<'_>,
    ) -> Result<Option<AssembledUtterance>, String> {
        let verdict = self.evaluate(a, v, b, phys);
        if !verdict.is_valid() {
            return Err(format!(
                "[G6 Errata Guard] rejected 「{a}/{v}/{b}」: {}",
                verdict.explain()
            ));
        }
        let target_coord = bank.project_segments(&[a, v, b]);
        let step = StepBinding {
            actor: a,
            verb: v,
            patient: b,
            target_coord,
            cross_domain_delta: 0.0,
            grounded: true,
        };
        Ok(assembler.assemble_single(&step))
    }

    /// Read-only dynamic physical sensory projection of a Chinese clause across all 4 PHYS-02 axes.
    /// Returns `(pos_max, neg_min)` over `[冷热势, 水湿势, 光源势, 施力轻重势]` by querying:
    /// 1) `entity_profile` (learned from PHYS-02 + Organ-1/corpus),
    /// 2) `resolve_verb` (learned verb active-source preconditions), and
    /// 3) `STATIC_AXIS_CUES` (general stative physical predicates).
    /// Zero hardcoded entity nouns or duplicate hazard word lists!
    pub(crate) fn sense_clause_profile(
        &self,
        clause: &str,
        phys: &PhysicalSensoryOrgan,
    ) -> (Sense, Sense) {
        let jieba = Jieba::new();
        let tagged = jieba.tag(clause, false);
        let mut pos_max = [0.0_f64; 4];
        let mut neg_min = [0.0_f64; 4];

        let mut update = |phi: Sense| {
            for d in 0..4 {
                if phi[d] > pos_max[d] {
                    pos_max[d] = phi[d];
                }
                if phi[d] < neg_min[d] {
                    neg_min[d] = phi[d];
                }
            }
        };

        for i in 0..tagged.len() {
            let w = tagged[i].word;
            let cs = cjk_chars(w);
            if cs.is_empty() {
                continue;
            }
            // 1) Learned entity profile from PHYS-02 + MisconceptionGuard (content nouns/adjs only)
            if tagged[i].tag.starts_with('n') || tagged[i].tag.starts_with('a') || tagged[i].tag == "b" {
                let phi = self.entity_profile(w, phys);
                if phi.iter().any(|x| x.abs() >= 0.45) {
                    update(phi);
                }
            }
            // Also check 1+1 CJK adjacent compound (e.g. jieba splitting `沸+水`, `淋+湿`, `烤+裂`)
            let mut adj_pair = None;
            if i + 1 < tagged.len() {
                let c1 = cjk_chars(tagged[i + 1].word);
                if cs.len() == 1 && c1.len() == 1 {
                    let mut comb = String::with_capacity(6);
                    comb.push(cs[0]);
                    comb.push(c1[0]);
                    let phi_pair = self.entity_profile(&comb, phys);
                    if phi_pair.iter().any(|x| x.abs() >= 0.45) {
                        update(phi_pair);
                    }
                    adj_pair = Some(comb);
                }
            }
            // 2) Exact well-supported 2-char corpus verb preconditions (never 1-char generic verbs like 装/放)
            if cs.len() >= 2 {
                if let Some(vp) = self.verb_preconds.get(w) {
                    if vp.support >= 5 {
                        update(vp.req);
                    }
                }
            }
            if let Some(ref pair) = adj_pair {
                if let Some(vp) = self.verb_preconds.get(pair) {
                    if vp.support >= 5 {
                        update(vp.req);
                    }
                }
            }
            // 3) Static physical property cues (general adjectives/predicates, zero entity nouns)
            for &(axis, sign, cues) in &STATIC_AXIS_CUES {
                let matched = cues.iter().any(|&c| {
                    w == c
                        || (c.chars().count() >= 2 && w.contains(c) && w.chars().count() <= 3)
                        || adj_pair.as_deref() == Some(c)
                });
                if matched {
                    let mut v = [0.0_f64; 4];
                    v[axis] = sign * 0.85;
                    update(v);
                }
            }
        }
        (pos_max, neg_min)
    }

    pub(crate) fn verb_summary(&self, verbs: &[&str]) -> Vec<(String, Option<Sense>, usize)> {
        verbs
            .iter()
            .map(|&v| {
                if let Some(vp) = self.resolve_verb(v) {
                    (v.to_string(), Some(vp.req), vp.support)
                } else {
                    (v.to_string(), None, 0)
                }
            })
            .collect()
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        self.head.bits()
    }

    pub(crate) fn gradient_error() -> f64 {
        PreconditionHead::gradient_error()
    }
}
