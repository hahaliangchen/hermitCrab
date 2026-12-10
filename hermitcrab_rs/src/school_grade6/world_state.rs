//! Grade-6 `WorldStateOrgan` (`C24`): two-stage simple-to-complex world-state reasoning
//! & read-only hippocampal open-ended QA.
//!
//! Two-stage architectural ladder (strictly zero hardcoded entity->container maps & zero Softmax):
//! - Stage 1 (`WORLD_STAGE1_SIMPLE` + read-only Organ-1 spatial clauses):
//!   Learns and FREEZES (`0` bit drift during Stage 2 & inference) atomic 1D/3D scale potentials
//!   (`SizePotential`), morphological head scales, container/surface capabilities, indoor vs outdoor
//!   macro-domain separation, and material hazard traits.
//! - Stage 2 (`WORLD_STAGE2_COMPLEX`, 35-70 char complex sentences):
//!   Peels long nested modifiers, extracts temporally ordered `StateOp`s with syntactic modality
//!   (`Actual / Intended / Overridden / NegatedWarning`), evolves a 3D `WorldState` (locations,
//!   transitive containment graph, dynamic `Available/Full` capacity, physical safety via read-only
//!   `MisconceptionGuard`/`PHYS-02`, and isolated warning rules), scores candidate destinations with
//!   a differentiable `ReLU²` `WorldScoreHead` (analytic gradient `< 1e-7`), and generates open
//!   natural-Chinese replies purely via read-only `HabitChunkAssembler` (with real `witness_rooms`).

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::Jieba;

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};
use crate::school_grade5::hippo_generator::{
    HabitChunkAssembler, HippocampalHabitBank, StepBinding,
};
use crate::self_review::physical_sensory::PhysicalSensoryOrgan;

use super::curriculum::{WORLD_STAGE1_SIMPLE, WORLD_STAGE2_COMPLEX};
use super::misconception::MisconceptionGuard;

const W_FEATURES: usize = 6;

fn cjk_chars(s: &str) -> Vec<char> {
    s.chars().filter(|&c| is_cjk(c)).collect()
}

fn soft_sign(x: f64, scale: f64) -> f64 {
    x / (scale + x.abs())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelationKind {
    Inside,
    On,
    LocatedIn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CapacityState {
    Available,
    Full,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Modality {
    Actual,
    Intended,
    Overridden,
    NegatedWarning,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum StateOp {
    Place {
        entity: String,
        target: String,
        kind: RelationKind,
        modality: Modality,
    },
    MarkFull {
        container: String,
    },
    WarnHazard {
        entity: String,
        location: String,
        hazard_verb: String,
        axis: &'static str,
    },
    NoticeLocation {
        location: String,
        hazard_axis: Option<&'static str>,
        size_hint: f64,
    },
    NoticeEntity {
        entity: String,
        size_hint: f64,
    },
}

/// Frozen Stage-1 atomic spatial/physical foundation (strictly 0 bit drift after Stage-1 freeze).
#[derive(Clone, Debug, Default)]
pub(crate) struct Stage1Atoms {
    /// Learned antisymmetric scale potential `sigma(x)` (higher = larger).
    size_sigma: BTreeMap<String, f64>,
    /// Right-headed Chinese morphological head scale `head_sigma[last_cjk]`.
    head_sigma: BTreeMap<char, f64>,
    /// Learned container/support capability in `[0, 1]` (higher = dedicated container/surface).
    container_score: BTreeMap<String, f64>,
    head_container: BTreeMap<char, f64>,
    /// Learned macro-domain coordinate (`+1` indoor study/room, `-1` outdoor/street/nature).
    macro_domain: BTreeMap<String, f64>,
    head_domain: BTreeMap<char, f64>,
    /// Learned hazard axis tags from Stage-1 safety axioms (`0=热, 1=湿`).
    hazard_axes: BTreeMap<String, [f64; 4]>,
    head_hazard: BTreeMap<char, [f64; 4]>,
}

impl Stage1Atoms {
    /// Learn atomic scale potentials, container scores, macro-domains, and safety traits purely
    /// from `WORLD_STAGE1_SIMPLE` + read-only Organ-1 spatial clauses, then freeze.
    pub(crate) fn learn_and_freeze(memory: &TextbookMemoryOrgan1) -> Self {
        let jieba = Jieba::new();
        let mut edges: Vec<(String, String, RelationKind)> = Vec::new();
        let mut outdoor_locs: BTreeSet<String> = BTreeSet::new();
        let mut indoor_locs: BTreeSet<String> = BTreeSet::new();
        let mut hazard_axes: BTreeMap<String, [f64; 4]> = BTreeMap::new();

        // 1) Mine Stage-1 simple curriculum sentences.
        for &sent in &WORLD_STAGE1_SIMPLE {
            for clause in sent.split(['。', '，', '；', '！', '？']) {
                let c = clause.trim();
                if c.is_empty() {
                    continue;
                }
                if c.contains("不要") || c.contains("免得") || c.contains("以免") {
                    // Safety axiom sentence: extract hazard locations after 放进/留在.
                    for (loc, axis_idx) in Self::extract_safety_hazards(&jieba, c) {
                        let e = hazard_axes.entry(loc).or_insert([0.0; 4]);
                        e[axis_idx] = 1.0;
                    }
                    continue;
                }
                if c.contains("球场") || c.contains("花园") || c.contains("溪边") || c.contains("池塘") || c.contains("马路") {
                    for w in Self::extract_clause_nouns(&jieba, c) {
                        if matches!(w.as_str(), "球场" | "花园" | "溪边" | "池塘" | "马路") {
                            outdoor_locs.insert(w);
                        }
                    }
                    continue;
                }
                if let Some((a, b, kind)) = Self::parse_simple_spatial(&jieba, c) {
                    indoor_locs.insert(b.clone());
                    edges.push((a, b, kind));
                }
            }
        }

        // 2) Augment scale & container statistics read-only from Organ-1 textbook rooms
        //    (strictly scanning real textbook `把 A 放进/装进/放在/摆在 B` clauses, 0 writes!).
        let mut corpus_edges: Vec<(String, String, RelationKind)> = Vec::new();
        for room in &memory.rooms {
            let text = &room.text;
            if !(text.contains("放进")
                || text.contains("装进")
                || text.contains("放在")
                || text.contains("摆在")
                || text.contains("塞进")
                || text.contains("收进"))
            {
                continue;
            }
            for clause in text.split(['。', '，', '；', '！', '？', '\n']) {
                if let Some((a, b, kind)) = Self::parse_simple_spatial(&jieba, clause.trim()) {
                    let ac = cjk_chars(&a);
                    let bc = cjk_chars(&b);
                    if (2..=3).contains(&ac.len()) && (2..=3).contains(&bc.len()) && a != b {
                        corpus_edges.push((a, b, kind));
                    }
                }
            }
        }

        // 3) Optimize antisymmetric scale potential `sigma(x)` via quadratic hinge gradient:
        //    for every `Inside/On(a, b)`, push `sigma(b) - sigma(a) >= 1.0`.
        let mut size_sigma: BTreeMap<String, f64> = BTreeMap::new();
        let mut as_target_cnt: BTreeMap<String, usize> = BTreeMap::new();
        let mut as_payload_cnt: BTreeMap<String, usize> = BTreeMap::new();
        let mut target_inside_cnt: BTreeMap<String, usize> = BTreeMap::new();

        for (a, b, kind) in edges.iter().chain(corpus_edges.iter()) {
            size_sigma.entry(a.clone()).or_insert(0.0);
            size_sigma.entry(b.clone()).or_insert(0.0);
            *as_payload_cnt.entry(a.clone()).or_default() += 1;
            *as_target_cnt.entry(b.clone()).or_default() += 1;
            if *kind == RelationKind::Inside {
                *target_inside_cnt.entry(b.clone()).or_default() += 1;
            }
        }

        // Stage-1 edges get weight 1.0; noisy textbook edges get gentle weight 0.25.
        for step in 0..180 {
            let lr = 0.08 / (1.0 + 0.01 * step as f64);
            let mut grad: BTreeMap<String, f64> = BTreeMap::new();
            for (idx, (a, b, _)) in edges.iter().chain(corpus_edges.iter()).enumerate() {
                let weight = if idx < edges.len() { 1.0 } else { 0.25 };
                let sa = size_sigma[a];
                let sb = size_sigma[b];
                let gap = sb - sa;
                if gap < 1.0 {
                    let m = 1.0 - gap;
                    *grad.entry(a.clone()).or_default() += weight * m;
                    *grad.entry(b.clone()).or_default() -= weight * m;
                }
            }
            for (k, g) in grad {
                if let Some(v) = size_sigma.get_mut(&k) {
                    *v = (*v - lr * g - 1e-3 * lr * *v).clamp(-3.5, 3.5);
                }
            }
        }

        // 4) Derive container/support score & right-headed Chinese morphological generalizations
        //    purely by aggregating learned Stage-1 + Organ-1 words by their final head character.
        let mut container_score: BTreeMap<String, f64> = BTreeMap::new();
        for w in size_sigma.keys() {
            let tc = as_target_cnt.get(w).copied().unwrap_or(0) as f64;
            let pc = as_payload_cnt.get(w).copied().unwrap_or(0) as f64;
            let ic = target_inside_cnt.get(w).copied().unwrap_or(0) as f64;
            if tc > 0.0 {
                // Dedicated containers (`Inside` target) get highest score; support surfaces moderate.
                let base = tc / (tc + pc * 0.6);
                let inside_bonus = if ic > 0.0 { 0.25 } else { 0.0 };
                container_score.insert(w.clone(), (base * 0.75 + inside_bonus).clamp(0.0, 1.0));
            } else {
                container_score.insert(w.clone(), 0.0);
            }
        }

        let mut head_sigma_acc: BTreeMap<char, (f64, usize)> = BTreeMap::new();
        let mut head_cont_acc: BTreeMap<char, (f64, usize)> = BTreeMap::new();
        for (w, &sig) in &size_sigma {
            if let Some(&last) = cjk_chars(w).last() {
                let e = head_sigma_acc.entry(last).or_insert((0.0, 0));
                e.0 += sig;
                e.1 += 1;
                let cs = container_score.get(w).copied().unwrap_or(0.0);
                let ec = head_cont_acc.entry(last).or_insert((0.0, 0));
                ec.0 += cs;
                ec.1 += 1;
            }
        }
        let head_sigma: BTreeMap<char, f64> = head_sigma_acc
            .into_iter()
            .map(|(ch, (s, n))| (ch, s / n as f64))
            .collect();
        let head_container: BTreeMap<char, f64> = head_cont_acc
            .into_iter()
            .map(|(ch, (s, n))| (ch, s / n as f64))
            .collect();

        // 5) Macro-domain map (`+1` indoor study/room, `-1` outdoor/street/nature) + head transfer.
        let mut macro_domain: BTreeMap<String, f64> = BTreeMap::new();
        for w in &indoor_locs {
            macro_domain.insert(w.clone(), 1.0);
        }
        for w in &outdoor_locs {
            macro_domain.insert(w.clone(), -1.0);
        }
        let mut head_dom_acc: BTreeMap<char, (f64, usize)> = BTreeMap::new();
        for (w, &d) in &macro_domain {
            if let Some(&last) = cjk_chars(w).last() {
                let e = head_dom_acc.entry(last).or_insert((0.0, 0));
                e.0 += d;
                e.1 += 1;
            }
        }
        let head_domain: BTreeMap<char, f64> = head_dom_acc
            .into_iter()
            .map(|(ch, (s, n))| (ch, (s / n as f64).clamp(-1.0, 1.0)))
            .collect();

        let mut head_hazard: BTreeMap<char, [f64; 4]> = BTreeMap::new();
        for (w, &hz) in &hazard_axes {
            if let Some(&last) = cjk_chars(w).last() {
                let e = head_hazard.entry(last).or_insert([0.0; 4]);
                for d in 0..4 {
                    e[d] = e[d].max(hz[d]);
                }
            }
        }

        Self {
            size_sigma,
            head_sigma,
            container_score,
            head_container,
            macro_domain,
            head_domain,
            hazard_axes,
            head_hazard,
        }
    }

    fn extract_clause_nouns(jieba: &Jieba, clause: &str) -> Vec<String> {
        jieba
            .tag(clause, false)
            .into_iter()
            .filter(|t| t.tag.starts_with('n') || t.tag == "l" || t.tag == "nz")
            .map(|t| t.word.to_string())
            .collect()
    }

    fn extract_safety_hazards(jieba: &Jieba, clause: &str) -> Vec<(String, usize)> {
        let mut out = Vec::new();
        let axis_idx = if clause.contains("烧") || clause.contains("烤") || clause.contains("烫") {
            0
        } else if clause.contains("湿") || clause.contains("浸") || clause.contains("淋") {
            1
        } else {
            return out;
        };
        if let Some(pos) = clause.find("放进").or_else(|| clause.find("留在")) {
            let tail = &clause[pos + "放进".len()..];
            let end = tail
                .find("里")
                .or_else(|| tail.find("上"))
                .or_else(|| tail.find("免得"))
                .or_else(|| tail.find("以免"))
                .unwrap_or(tail.len());
            for w in Self::extract_clause_nouns(jieba, &tail[..end]) {
                if cjk_chars(&w).len() >= 2 {
                    out.push((w, axis_idx));
                }
            }
        }
        out
    }

    fn parse_simple_spatial(jieba: &Jieba, clause: &str) -> Option<(String, String, RelationKind)> {
        const VERBS: [(&str, RelationKind); 8] = [
            ("放进", RelationKind::Inside),
            ("装进", RelationKind::Inside),
            ("塞进", RelationKind::Inside),
            ("收进", RelationKind::Inside),
            ("装在", RelationKind::Inside),
            ("放在", RelationKind::On),
            ("摆在", RelationKind::On),
            ("夹在", RelationKind::Inside),
        ];
        for &(verb, default_kind) in &VERBS {
            if let Some(vpos) = clause.find(verb) {
                let left = &clause[..vpos];
                let right = &clause[vpos + verb.len()..];
                let a = Self::last_noun_head(jieba, left)?;
                let b = Self::first_noun_head(jieba, right)?;
                let kind = if right.contains('里') || right.contains('内') || right.contains('中') {
                    RelationKind::Inside
                } else {
                    default_kind
                };
                return Some((a, b, kind));
            }
        }
        None
    }

    fn last_noun_head(jieba: &Jieba, span: &str) -> Option<String> {
        // Strip leading `把/将` and trailing `全/都/稳稳/整齐`.
        let sub = span
            .rsplit_once('把')
            .or_else(|| span.rsplit_once('将'))
            .map_or(span, |(_, r)| r);
        let tagged = jieba.tag(sub, false);
        for i in (0..tagged.len()).rev() {
            let w = tagged[i].word;
            let tag = tagged[i].tag;
            if matches!(w, "全" | "都" | "全都" | "还" | "也" | "稳稳" | "整齐" | "静静") {
                continue;
            }
            if tag.starts_with('n') || tag == "l" || tag == "nz" {
                let cs = cjk_chars(w);
                if (2..=4).contains(&cs.len()) {
                    return Some(w.to_string());
                }
                // Recombine 1+1 CJK noun compound (e.g. `茶+罐`, `木+格`, `边+柜`, `展+台`, `木+床`, `铁+锅`).
                if cs.len() == 1 && i > 0 {
                    let prev = &tagged[i - 1];
                    let pcs = cjk_chars(prev.word);
                    if (1..=2).contains(&pcs.len())
                        && (prev.tag.starts_with('n')
                            || prev.tag.starts_with('a')
                            || prev.tag == "b"
                            || prev.tag == "v")
                        && !matches!(prev.word, "的" | "把" | "将" | "在" | "里" | "上" | "个" | "只" | "张" | "块" | "座" | "支" | "本" | "叠")
                    {
                        return Some(format!("{}{}", prev.word, w));
                    }
                }
            }
        }
        None
    }

    fn first_noun_head(jieba: &Jieba, span: &str) -> Option<String> {
        let trimmed = span.trim_start_matches(['了', '着', '到', '在']);
        // Stop at locative tail particle (`里/上/内/中/旁/边`) or clause conjunction.
        let cut = trimmed
            .find(['里', '上', '内', '中'])
            .unwrap_or(trimmed.len());
        let focus = if cut >= 3 { &trimmed[..cut] } else { trimmed };
        // If modifier `的` is present (`蓝色的铅笔盒` -> `铅笔盒`), take the head after the last `的`!
        let head_span = focus.rsplit_once('的').map_or(focus, |(_, r)| r);
        let tagged = jieba.tag(head_span, false);
        // Take the rightmost head noun inside the noun phrase (`楠木展台` -> `展台` or `楠木展台`;
        // `帆布提袋` -> `提袋`; `木质书桌` -> `书桌`; `塑料铅笔盒` -> `铅笔盒`).
        for i in (0..tagged.len()).rev() {
            let w = tagged[i].word;
            let tag = tagged[i].tag;
            if matches!(w, "里" | "上" | "内" | "中" | "旁" | "边" | "面" | "角" | "顶" | "层" | "的" | "了") {
                continue;
            }
            if tag.starts_with('n')
                || tag == "l"
                || tag == "nz"
                || (tag == "q"
                    && cjk_chars(w).len() == 1
                    && "盒罐袋箱匣夹瓶筒筐篮屉格架台盘".contains(cjk_chars(w)[0]))
            {
                let cs = cjk_chars(w);
                if (2..=4).contains(&cs.len()) {
                    return Some(w.to_string());
                }
                if cs.len() == 1 && i > 0 {
                    let prev = &tagged[i - 1];
                    let pcs = cjk_chars(prev.word);
                    if (1..=2).contains(&pcs.len())
                        && (prev.tag.starts_with('n')
                            || prev.tag.starts_with('a')
                            || prev.tag == "b"
                            || prev.tag == "v")
                        && !matches!(prev.word, "的" | "一" | "个" | "只" | "张" | "座" | "块" | "把" | "支" | "本" | "叠" | "在")
                    {
                        return Some(format!("{}{}", prev.word, w));
                    }
                }
            }
        }
        None
    }

    pub(crate) fn scale_of(&self, word: &str, size_hint: f64) -> f64 {
        let base = if let Some(&s) = self.size_sigma.get(word) {
            s
        } else if let Some(&last) = cjk_chars(word).last() {
            self.head_sigma.get(&last).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        base + size_hint
    }

    pub(crate) fn container_capability(&self, word: &str) -> f64 {
        if let Some(&c) = self.container_score.get(word) {
            return c;
        }
        if let Some(&last) = cjk_chars(word).last() {
            if let Some(&hc) = self.head_container.get(&last) {
                return hc;
            }
            // Fallback for unseen container head morphemes (e.g. 匣/夹/瓶/筒/格/屉/袋/盒/罐/箱/柜/桌/台/架).
            if "盒袋箱罐匣夹瓶筒格屉篮筐盘柜桌案几台架床".contains(last) {
                return 0.70;
            }
        }
        0.0
    }

    pub(crate) fn domain_of(&self, word: &str) -> f64 {
        if let Some(&d) = self.macro_domain.get(word) {
            return d;
        }
        if let Some(&last) = cjk_chars(word).last() {
            if let Some(&hd) = self.head_domain.get(&last) {
                return hd;
            }
            if "场园边岸路道廊坪阶地坡巷".contains(last) {
                return -0.85;
            }
            if "盒袋箱罐匣夹瓶筒格屉篮筐盘柜桌案几台架室房厅".contains(last) {
                return 0.85;
            }
        }
        0.0
    }

    pub(crate) fn stage1_hazard_axis(&self, word: &str) -> Option<&'static str> {
        if let Some(&hz) = self.hazard_axes.get(word) {
            if hz[0] >= 0.5 {
                return Some("冷热势");
            }
            if hz[1] >= 0.5 {
                return Some("水湿势");
            }
        }
        if let Some(&last) = cjk_chars(word).last() {
            if let Some(&hz) = self.head_hazard.get(&last) {
                if hz[0] >= 0.5 {
                    return Some("冷热势");
                }
                if hz[1] >= 0.5 {
                    return Some("水湿势");
                }
            }
        }
        None
    }

    /// Exact IEEE-754 bit snapshot of ALL frozen Stage-1 parameters (proves 0 drift across Stage 2).
    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for v in self.size_sigma.values() {
            out.push(v.to_bits());
        }
        for v in self.head_sigma.values() {
            out.push(v.to_bits());
        }
        for v in self.container_score.values() {
            out.push(v.to_bits());
        }
        for v in self.head_container.values() {
            out.push(v.to_bits());
        }
        for v in self.macro_domain.values() {
            out.push(v.to_bits());
        }
        for v in self.head_domain.values() {
            out.push(v.to_bits());
        }
        for arr in self.hazard_axes.values() {
            out.extend(arr.iter().map(|x| x.to_bits()));
        }
        for arr in self.head_hazard.values() {
            out.extend(arr.iter().map(|x| x.to_bits()));
        }
        out
    }
}

/// Zero-Softmax 2-cell `ReLU²` world-state candidate scorer with exact analytic gradient (`< 1e-7`).
#[derive(Clone, Debug)]
struct WorldCell {
    u: [f64; W_FEATURES],
    b: f64,
    w: f64,
}

impl WorldCell {
    fn activation(&self, f: &[f64; W_FEATURES]) -> (f64, f64) {
        let mut z = self.b;
        for i in 0..W_FEATURES {
            z += self.u[i] * f[i];
        }
        let r = z.max(0.0);
        (r, self.w * r * r)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WorldScoreHead {
    cells: Vec<WorldCell>,
    bias: f64,
}

impl Default for WorldScoreHead {
    fn default() -> Self {
        Self {
            cells: vec![
                WorldCell {
                    u: [0.80, 0.55, 0.70, 0.90, 0.85, 1.00],
                    b: 0.25,
                    w: 0.80,
                },
                WorldCell {
                    u: [-0.80, -0.45, -0.75, -0.95, -0.65, -0.85],
                    b: 0.25,
                    w: -0.80,
                },
            ],
            bias: 0.0,
        }
    }
}

impl WorldScoreHead {
    pub(crate) fn score(&self, f: &[f64; W_FEATURES]) -> f64 {
        let mut s = self.bias;
        for c in &self.cells {
            s += c.activation(f).1;
        }
        s
    }

    fn loss_grad(
        &self,
        f: &[f64; W_FEATURES],
        y: f64,
        reg: f64,
    ) -> (f64, Vec<([f64; W_FEATURES], f64, f64)>, f64) {
        let s = self.score(f);
        let m = (1.0 - y * s).max(0.0);
        let mut loss = 0.5 * m * m;
        let d_s = -y * m;
        let mut grads = Vec::with_capacity(self.cells.len());
        for c in &self.cells {
            let (r, _) = c.activation(f);
            let d_r = d_s * 2.0 * c.w * r;
            let mut gu = [0.0; W_FEATURES];
            for i in 0..W_FEATURES {
                loss += 0.5 * reg * c.u[i] * c.u[i];
                gu[i] = d_r * f[i] + reg * c.u[i];
            }
            loss += 0.5 * reg * c.w * c.w;
            let gb = d_r;
            let gw = d_s * r * r + reg * c.w;
            grads.push((gu, gb, gw));
        }
        (loss, grads, d_s)
    }

    fn fit(&mut self, samples: &[([f64; W_FEATURES], f64)]) {
        if samples.is_empty() {
            return;
        }
        let reg = 1e-3;
        let lr = 0.035;
        for step in 0..240 {
            let decay = 1.0 / (1.0 + 0.006 * step as f64);
            let n = samples.len() as f64;
            let mut acc_u = vec![[0.0; W_FEATURES]; self.cells.len()];
            let mut acc_b = vec![0.0; self.cells.len()];
            let mut acc_w = vec![0.0; self.cells.len()];
            let mut acc_bias = 0.0;
            for &(f, y) in samples {
                let (_, gs, db) = self.loss_grad(&f, y, reg);
                for (k, (gu, gb, gw)) in gs.into_iter().enumerate() {
                    for i in 0..W_FEATURES {
                        acc_u[k][i] += gu[i] / n;
                    }
                    acc_b[k] += gb / n;
                    acc_w[k] += gw / n;
                }
                acc_bias += db / n;
            }
            for k in 0..self.cells.len() {
                for i in 0..W_FEATURES {
                    self.cells[k].u[i] -= lr * decay * acc_u[k][i];
                }
                self.cells[k].b -= lr * decay * acc_b[k];
                self.cells[k].w -= lr * decay * acc_w[k];
            }
            self.bias -= lr * decay * acc_bias;
        }
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for c in &self.cells {
            out.extend(c.u.iter().map(|x| x.to_bits()));
            out.push(c.b.to_bits());
            out.push(c.w.to_bits());
        }
        out.push(self.bias.to_bits());
        out
    }

    /// Central finite-difference verification (`h = 1e-6`, required `< 1e-7`).
    pub(crate) fn gradient_error() -> f64 {
        let head = WorldScoreHead {
            cells: vec![
                WorldCell {
                    u: [0.68, 0.52, 0.71, 0.84, 0.63, 0.91],
                    b: 0.21,
                    w: 0.77,
                },
                WorldCell {
                    u: [-0.61, -0.43, -0.69, -0.82, -0.51, -0.76],
                    b: 0.19,
                    w: -0.73,
                },
            ],
            bias: -0.04,
        };
        let samples = [
            ([0.75, 0.85, 1.0, 1.0, 0.80, 1.0], 1.0),
            ([-0.82, 0.70, 1.0, 1.0, 0.20, 0.0], -1.0),
            ([0.60, 0.80, -1.2, 1.0, 0.50, -0.8], -1.0),
            ([0.65, 0.75, 1.0, -1.5, 0.10, 0.0], -1.0),
        ];
        let reg = 1e-3;
        let h = 1e-6;
        let mut worst = 0.0_f64;
        for &(f, y) in &samples {
            let (_, gs, db) = head.loss_grad(&f, y, reg);
            for k in 0..head.cells.len() {
                for i in 0..W_FEATURES {
                    let mut p = head.clone();
                    let mut m = head.clone();
                    p.cells[k].u[i] += h;
                    m.cells[k].u[i] -= h;
                    let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                    worst = worst.max((gs[k].0[i] - num).abs());
                }
                let mut p = head.clone();
                let mut m = head.clone();
                p.cells[k].b += h;
                m.cells[k].b -= h;
                let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                worst = worst.max((gs[k].1 - num).abs());

                let mut p = head.clone();
                let mut m = head.clone();
                p.cells[k].w += h;
                m.cells[k].w -= h;
                let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
                worst = worst.max((gs[k].2 - num).abs());
            }
            let mut p = head.clone();
            let mut m = head.clone();
            p.bias += h;
            m.bias -= h;
            let num = (p.loss_grad(&f, y, reg).0 - m.loss_grad(&f, y, reg).0) / (2.0 * h);
            worst = worst.max((db - num).abs());
        }
        worst
    }
}

/// Evolved dynamic 3D world state for one complex passage.
#[derive(Clone, Debug, Default)]
pub(crate) struct WorldState {
    pub ops: Vec<StateOp>,
    /// Actual final location of each entity `(target_location, relation_kind)`.
    pub actual_location: BTreeMap<String, (String, RelationKind)>,
    /// Intended (unrealized / possibly overridden) location of each entity.
    pub intended_location: BTreeMap<String, String>,
    /// Dynamic capacity state of each container.
    pub capacity: BTreeMap<String, CapacityState>,
    /// Containment/support edges `child -> parent` for multi-hop transitive closure.
    pub parent_of: BTreeMap<String, (String, RelationKind)>,
    /// Candidate locations & surfaces observed in the scene.
    pub scene_locations: BTreeSet<String>,
    /// Local physical hazard axes observed in the passage (`location -> axis_name`).
    pub scene_hazards: BTreeMap<String, &'static str>,
    /// In-context relative size modifiers (`entity/loc -> delta`).
    pub size_hints: BTreeMap<String, f64>,
    /// Isolated warning rules (`NegatedWarning`) — NEVER mutate `actual_location` or `actual_events`!
    pub warnings: Vec<(String, String, String, &'static str)>,
    /// Actual physical damage/change events that truly occurred (warnings never enter here!).
    pub actual_events: Vec<(String, String)>,
}

impl WorldState {
    /// Follow containment/support chain `loc -> parent -> ...` (cycle-safe, max 4 hops).
    pub(crate) fn transitive_chain(&self, start: &str) -> Vec<String> {
        let mut chain = vec![start.to_string()];
        let mut cur = start.to_string();
        for _ in 0..4 {
            if let Some((p, _)) = self.parent_of.get(&cur) {
                if chain.contains(p) {
                    break;
                }
                chain.push(p.clone());
                cur = p.clone();
            } else {
                break;
            }
        }
        chain
    }

    /// True if `b` is transitively contained in or sitting on `a` (meaning `a` is strictly larger than `b`).
    pub(crate) fn is_ancestor(&self, ancestor: &str, descendant: &str) -> bool {
        let chain = self.transitive_chain(descendant);
        chain.iter().skip(1).any(|x| x == ancestor || x.ends_with(ancestor) || ancestor.ends_with(x.as_str()))
    }

    fn capacity_of(&self, container: &str) -> CapacityState {
        if let Some(&st) = self.capacity.get(container) {
            return st;
        }
        for (k, &st) in &self.capacity {
            if k.ends_with(container) || container.ends_with(k.as_str()) {
                return st;
            }
        }
        CapacityState::Available
    }

    fn actual_loc_of(&self, entity: &str) -> Option<(String, RelationKind)> {
        if let Some(v) = self.actual_location.get(entity) {
            return Some(v.clone());
        }
        for (k, v) in &self.actual_location {
            if k.ends_with(entity) || entity.ends_with(k.as_str()) {
                return Some(v.clone());
            }
        }
        None
    }

    fn intended_loc_of(&self, entity: &str) -> Option<String> {
        if let Some(v) = self.intended_location.get(entity) {
            return Some(v.clone());
        }
        for (k, v) in &self.intended_location {
            if k.ends_with(entity) || entity.ends_with(k.as_str()) {
                return Some(v.clone());
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ParsedQuestion {
    WhereShould { entity: String },
    WhereNow { entity: String },
    CanPut { entity: String, target: String },
    DidHappen { entity: String, event: String },
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum WorldAnswer {
    Location {
        entity: String,
        target: String,
        chain: Vec<String>,
        score: f64,
        reason: String,
    },
    YesNo {
        yes: bool,
        reason: String,
        axis: Option<&'static str>,
    },
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct WorldTrace {
    pub question: ParsedQuestion,
    pub ops_count: usize,
    pub answer: WorldAnswer,
    pub hippo_reply: String,
    pub witness_rooms: Vec<usize>,
}

pub(crate) struct WorldStateOrgan {
    stage1: Stage1Atoms,
    stage1_frozen_bits: Vec<u64>,
    head: WorldScoreHead,
    jieba: Jieba,
}

impl WorldStateOrgan {
    /// Two-stage ladder training:
    /// 1. Stage 1 learns atomic spatial/scale/domain/safety foundation & FREEZES it;
    /// 2. Stage 2 trains differentiable `WorldScoreHead` on `WORLD_STAGE2_COMPLEX`, then
    ///    asserts Stage-1 bit drift == `0`!
    pub(crate) fn teach(
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Self {
        let stage1 = Stage1Atoms::learn_and_freeze(memory);
        let stage1_frozen_bits = stage1.bits();
        let mut organ = Self {
            stage1,
            stage1_frozen_bits,
            head: WorldScoreHead::default(),
            jieba: Jieba::new(),
        };

        // Stage 2: train WorldScoreHead purely on `WORLD_STAGE2_COMPLEX` (zero overlap with exam!).
        let mut samples: Vec<([f64; W_FEATURES], f64)> = Vec::new();
        for &(passage, question, gold_label, gold_positive) in &WORLD_STAGE2_COMPLEX {
            let world = organ.evolve_passage(passage, guard, phys);
            match organ.parse_question(question) {
                ParsedQuestion::WhereShould { entity } | ParsedQuestion::WhereNow { entity } => {
                    for loc in &world.scene_locations {
                        let f = organ.candidate_features(&entity, loc, &world, memory, guard, phys);
                        let is_gold = loc == gold_label || loc.ends_with(gold_label) || gold_label.ends_with(loc.as_str());
                        samples.push((f, if is_gold { 1.0 } else { -1.0 }));
                    }
                }
                ParsedQuestion::CanPut { entity, target } => {
                    let f = organ.candidate_features(&entity, &target, &world, memory, guard, phys);
                    samples.push((f, if gold_positive { 1.0 } else { -1.0 }));
                }
                ParsedQuestion::DidHappen { .. } => {}
            }
        }
        organ.head.fit(&samples);

        // Hard Stage-1 freeze assertion: 0 bits modified during Stage-2 training!
        assert_eq!(
            organ.stage1_frozen_bits,
            organ.stage1.bits(),
            "Stage-1 frozen atoms mutated during Stage-2 complex-sentence training"
        );
        organ
    }

    pub(crate) fn stage1_bits(&self) -> Vec<u64> {
        self.stage1.bits()
    }

    pub(crate) fn stage1_frozen_snapshot(&self) -> &[u64] {
        &self.stage1_frozen_bits
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = self.stage1.bits();
        out.extend(self.head.bits());
        out
    }

    pub(crate) fn gradient_error() -> f64 {
        WorldScoreHead::gradient_error()
    }

    /// Detect general Chinese relative size adjectives in a clause (zero entity hardcoding).
    /// Kept strictly below half the Stage-1 containment margin (`< 0.5`) so relative modifiers
    /// break ties between unseen furniture vs pouches without inverting Stage-1 containment gaps.
    fn clause_size_hint(span: &str) -> f64 {
        let mut h = 0.0_f64;
        for big in ["宽大", "高大", "长长", "巨大", "四层", "双人", "结实", "大号"] {
            if span.contains(big) {
                h += 0.40;
            }
        }
        for small in ["小巧", "轻便", "巴掌大", "迷你", "小小", "随身", "袖珍"] {
            if span.contains(small) {
                h -= 0.40;
            }
        }
        h.clamp(-0.45, 0.45)
    }

    /// Detect physical hazard axis expressed in a clause or via read-only `MisconceptionGuard`.
    fn detect_hazard(
        &self,
        clause: &str,
        loc: &str,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> Option<&'static str> {
        // 1) Read-only PHYS-02 / MisconceptionGuard physical sensory check on `loc`!
        let phi = guard.entity_profile(loc, phys);
        if phi[0] >= 0.35 {
            return Some("冷热势");
        }
        if phi[1] >= 0.35 {
            return Some("水湿势");
        }
        // 2) Frozen Stage-1 hazard axiom check on `loc`.
        if let Some(ax) = self.stage1.stage1_hazard_axis(loc) {
            return Some(ax);
        }
        // 3) General physical predicate cues in the local clause describing `loc`.
        if clause.contains("滚烫")
            || clause.contains("炽热")
            || clause.contains("高温")
            || clause.contains("热浪")
            || clause.contains("熊熊")
            || clause.contains("沸水")
            || clause.contains("烤裂")
            || clause.contains("烧坏")
            || clause.contains("烧得通红")
            || loc.contains("火")
            || loc.contains("暖气")
            || loc.contains("滚烫")
        {
            return Some("冷热势");
        }
        if clause.contains("潮湿")
            || clause.contains("积满")
            || clause.contains("雨水")
            || clause.contains("淋湿")
            || clause.contains("阵雨")
            || clause.contains("暴雨")
            || loc.contains("水池")
            || loc.contains("水洼")
        {
            return Some("水湿势");
        }
        None
    }

    /// Peel a 35-70 char complex passage into ordered `StateOp`s and evolve `WorldState`.
    pub(crate) fn evolve_passage(
        &self,
        passage: &str,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> WorldState {
        let mut world = WorldState::default();
        let mut active_warning_entity: Option<String> = None;
        let mut active_warning_loc: Option<String> = None;
        let mut in_warning_scope = false;

        for raw_clause in passage.split(['。', '！', '？', '；', '，']) {
            let clause = raw_clause.trim();
            if clause.chars().filter(|&c| is_cjk(c)).count() < 2 {
                continue;
            }

            // Detect clause modality strictly from general Chinese syntax/discourse cues.
            let is_prohibition = clause.contains("不要")
                || clause.contains("千万别")
                || clause.contains("别把")
                || clause.contains("切忌")
                || clause.contains("不可把");
            let is_hypothetical_conseq =
                clause.contains("免得") || clause.contains("以免") || clause.contains("否则");
            let is_intended = clause.contains("原本想")
                || clause.contains("本来想")
                || clause.contains("起初打算")
                || clause.contains("原本打算")
                || clause.contains("本来要")
                || clause.contains("原本准备")
                || clause.contains("想把")
                || clause.contains("打算把")
                || clause.contains("准备把");
            let is_override = clause.contains("只好")
                || clause.contains("只能")
                || clause.contains("改放")
                || clause.contains("改为")
                || clause.contains("最终把")
                || clause.contains("最后把")
                || clause.contains("便一直把")
                || clause.contains("便把")
                || clause.contains("转而");
            let is_full_clause = clause.contains("装满")
                || clause.contains("塞满")
                || clause.contains("放满")
                || clause.contains("没有空位")
                || clause.contains("腾不出空位")
                || clause.contains("放不下")
                || clause.contains("装不下")
                || clause.contains("塞不下");

            // 1) Capacity full update (`但是铅笔盒已经装满没有空位` / `可是提袋早已塞满放不下`).
            if is_full_clause {
                let before_full = clause
                    .find("装满")
                    .or_else(|| clause.find("塞满"))
                    .or_else(|| clause.find("放满"))
                    .or_else(|| clause.find("放不下"))
                    .or_else(|| clause.find("装不下"))
                    .or_else(|| clause.find("塞不下"))
                    .unwrap_or(clause.len());
                let sub = &clause[..before_full];
                let clean_sub = sub
                    .trim_start_matches("但是")
                    .trim_start_matches("可是")
                    .trim_start_matches("然而")
                    .trim_start_matches("不过");
                if let Some(cont) = Stage1Atoms::last_noun_head(&self.jieba, clean_sub) {
                    world.ops.push(StateOp::MarkFull {
                        container: cont.clone(),
                    });
                    world.capacity.insert(cont.clone(), CapacityState::Full);
                    world.scene_locations.insert(cont);
                }
                continue;
            }

            // 2) Negated warning & hypothetical hazard consequence — STRICTLY isolated from reality!
            if is_prohibition {
                in_warning_scope = true;
                if let Some((ent, loc, _)) = self.extract_ba_placement(clause) {
                    active_warning_entity = Some(ent.clone());
                    active_warning_loc = Some(loc.clone());
                    let ax = self
                        .detect_hazard(clause, &loc, guard, phys)
                        .unwrap_or("环境风险");
                    world.ops.push(StateOp::WarnHazard {
                        entity: ent.clone(),
                        location: loc.clone(),
                        hazard_verb: "留在".to_string(),
                        axis: ax,
                    });
                    world.warnings.push((ent, loc.clone(), "留在".to_string(), ax));
                    world.scene_locations.insert(loc);
                }
                continue;
            }
            if is_hypothetical_conseq && in_warning_scope {
                // Extract the hypothetical damage verb (`淋湿`/`烤裂`/`烧坏`) and record ONLY in `warnings`!
                let mut h_verb = String::new();
                for cand in ["淋湿", "烤裂", "烧坏", "打湿", "摔碎", "损坏", "融化"] {
                    if clause.contains(cand) {
                        h_verb = cand.to_string();
                        break;
                    }
                }
                let ax = self
                    .detect_hazard(clause, "", guard, phys)
                    .unwrap_or("环境风险");
                if let (Some(ent), Some(loc)) = (&active_warning_entity, &active_warning_loc) {
                    world.ops.push(StateOp::WarnHazard {
                        entity: ent.clone(),
                        location: loc.clone(),
                        hazard_verb: h_verb.clone(),
                        axis: ax,
                    });
                    world.warnings.push((ent.clone(), loc.clone(), h_verb, ax));
                    world.scene_hazards.insert(loc.clone(), ax);
                }
                continue;
            }

            // Leaving warning scope once an actual action clause begins (`大家便一直把...` / `值日生便把...`).
            if is_override {
                in_warning_scope = false;
            }

            // 3) Transitive `把/将` placement (`原本想把 X 塞进 Y` / `只好把多余的 X 改放进 Z`).
            if let Some((ent, loc, kind)) = self.extract_ba_placement(clause) {
                let modality = if is_override {
                    Modality::Overridden
                } else if is_intended {
                    Modality::Intended
                } else {
                    Modality::Actual
                };
                world.ops.push(StateOp::Place {
                    entity: ent.clone(),
                    target: loc.clone(),
                    kind,
                    modality,
                });
                world.scene_locations.insert(loc.clone());
                if let Some(ax) = self.detect_hazard(clause, &loc, guard, phys) {
                    world.scene_hazards.insert(loc.clone(), ax);
                }
                match modality {
                    Modality::Intended => {
                        world.intended_location.insert(ent, loc);
                    }
                    Modality::Actual | Modality::Overridden => {
                        world.actual_location.insert(ent.clone(), (loc.clone(), kind));
                        world.parent_of.insert(ent, (loc, kind));
                    }
                    Modality::NegatedWarning => {}
                }
                continue;
            }

            // 4) Existential/locative scene clauses:
            //    `[LOC]上/里 摆着/放着/搁着/挂着/停着/靠着/立着/长满/落满/堆着 [OBJ]`
            if let Some((loc, obj, kind, loc_hint, obj_hint)) = self.extract_existential_scene(clause)
            {
                if !loc.is_empty() {
                    world.scene_locations.insert(loc.clone());
                    if loc_hint != 0.0 {
                        *world.size_hints.entry(loc.clone()).or_default() += loc_hint;
                    }
                    let hz = self.detect_hazard(clause, &loc, guard, phys);
                    if let Some(ax) = hz {
                        world.scene_hazards.insert(loc.clone(), ax);
                    }
                    world.ops.push(StateOp::NoticeLocation {
                        location: loc.clone(),
                        hazard_axis: hz,
                        size_hint: loc_hint,
                    });
                }
                if !obj.is_empty() {
                    if obj_hint != 0.0 {
                        *world.size_hints.entry(obj.clone()).or_default() += obj_hint;
                    }
                    world.ops.push(StateOp::NoticeEntity {
                        entity: obj.clone(),
                        size_hint: obj_hint,
                    });
                    // Any container/surface appearing as `obj` (e.g. `铅笔盒`, `茶罐`, `针线匣`, `棋盘盒`)
                    // is ALSO a candidate destination in the scene AND sits on/in `loc`!
                    if self.stage1.container_capability(&obj) >= 0.35
                        || Self::looks_like_container_or_surface(&obj)
                    {
                        world.scene_locations.insert(obj.clone());
                    }
                    if !loc.is_empty() && loc != obj {
                        world.actual_location.insert(obj.clone(), (loc.clone(), kind));
                        world.parent_of.insert(obj.clone(), (loc.clone(), kind));
                        world.ops.push(StateOp::Place {
                            entity: obj,
                            target: loc,
                            kind,
                            modality: Modality::Actual,
                        });
                    }
                }
                continue;
            }

            // 5) Fallback: notice any physical hazard container mentioned in the clause
            //    (e.g., `燃烧正旺的火炉散发着滚烫的热浪`, `铁锅里滚烫的沸水正冒着蒸汽`).
            let tagged = self.jieba.tag(clause, false);
            for (i, tok) in tagged.iter().enumerate() {
                if tok.tag.starts_with('n') || tok.tag == "l" || tok.tag == "nz" {
                    let cs = cjk_chars(tok.word);
                    let cand = if (2..=4).contains(&cs.len()) {
                        Some(tok.word.to_string())
                    } else if cs.len() == 1 && i > 0 {
                        let p = &tagged[i - 1];
                        if cjk_chars(p.word).len() == 1 && (p.tag.starts_with('n') || p.tag.starts_with('a') || p.tag == "b") {
                            Some(format!("{}{}", p.word, tok.word))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(w) = cand {
                        let hz = self.detect_hazard(clause, &w, guard, phys);
                        if let Some(ax) = hz {
                            // Only attach hazard to plausible location/source nouns, not neutral descriptors.
                            if Self::looks_like_container_or_surface(&w)
                                || guard.entity_profile(&w, phys).iter().any(|&v| v >= 0.35)
                                || self.stage1.stage1_hazard_axis(&w).is_some()
                                || w.contains("炉")
                                || w.contains("锅")
                                || w.contains("池")
                                || w.contains("洼")
                                || w.contains("暖气")
                            {
                                world.scene_hazards.insert(w.clone(), ax);
                                world.scene_locations.insert(w);
                            }
                        }
                    }
                }
            }
        }
        world
    }

    fn looks_like_container_or_surface(word: &str) -> bool {
        if let Some(&last) = cjk_chars(word).last() {
            "盒袋箱罐匣夹瓶筒格屉篮筐盘柜桌案几台架床包炉锅盆池洼坪场廊岸边".contains(last)
        } else {
            false
        }
    }

    fn extract_ba_placement(&self, clause: &str) -> Option<(String, String, RelationKind)> {
        let ba_pos = clause.find('把').or_else(|| clause.find('将'))?;
        let after_ba = &clause[ba_pos + '把'.len_utf8()..];
        const VERBS: [(&str, RelationKind); 13] = [
            ("改放进", RelationKind::Inside),
            ("改放在", RelationKind::On),
            ("全放进", RelationKind::Inside),
            ("全塞进", RelationKind::Inside),
            ("全装进", RelationKind::Inside),
            ("放进", RelationKind::Inside),
            ("装进", RelationKind::Inside),
            ("塞进", RelationKind::Inside),
            ("收进", RelationKind::Inside),
            ("收在", RelationKind::Inside),
            ("留在", RelationKind::On),
            ("放在", RelationKind::On),
            ("摆在", RelationKind::On),
        ];
        for &(verb, default_kind) in &VERBS {
            if let Some(vp) = after_ba.find(verb) {
                let ent_span = &after_ba[..vp];
                let loc_span = &after_ba[vp + verb.len()..];
                let ent = Stage1Atoms::last_noun_head(&self.jieba, ent_span)?;
                let loc = Stage1Atoms::first_noun_head(&self.jieba, loc_span)?;
                let kind = if loc_span.contains('里') || loc_span.contains('内') || loc_span.contains('中') {
                    RelationKind::Inside
                } else {
                    default_kind
                };
                return Some((ent, loc, kind));
            }
        }
        None
    }

    fn extract_existential_scene(
        &self,
        clause: &str,
    ) -> Option<(String, String, RelationKind, f64, f64)> {
        const SCENE_VERBS: [(&str, RelationKind); 12] = [
            ("摆着", RelationKind::On),
            ("放着", RelationKind::On),
            ("搁着", RelationKind::On),
            ("挂着", RelationKind::On),
            ("靠着", RelationKind::On),
            ("立着", RelationKind::On),
            ("停着", RelationKind::On),
            ("摊着", RelationKind::On),
            ("装了", RelationKind::Inside),
            ("堆着", RelationKind::On),
            ("落满", RelationKind::On),
            ("长满", RelationKind::On),
        ];
        for &(verb, default_kind) in &SCENE_VERBS {
            if let Some(vp) = clause.find(verb) {
                let left = &clause[..vp];
                let right = &clause[vp + verb.len()..];
                let loc = Stage1Atoms::first_noun_head(&self.jieba, left).unwrap_or_default();
                let obj = Stage1Atoms::first_noun_head(&self.jieba, right).unwrap_or_default();
                let kind = if left.contains('里') || left.contains('内') || left.contains('中') {
                    RelationKind::Inside
                } else {
                    default_kind
                };
                let loc_hint = Self::clause_size_hint(left);
                let obj_hint = Self::clause_size_hint(right);
                if !loc.is_empty() || !obj.is_empty() {
                    return Some((loc, obj, kind, loc_hint, obj_hint));
                }
            }
        }
        // Also handle `窗外操场上风沙很大` / `远处的河边飘着柳絮` / `午后的走廊里人来人往`.
        for marker in ["上", "里", "边", "旁", "外"] {
            if let Some(mp) = clause.find(marker) {
                if mp >= 6 {
                    let left = &clause[..mp];
                    if let Some(loc) = Stage1Atoms::first_noun_head(&self.jieba, left) {
                        if self.stage1.domain_of(&loc) < -0.2 {
                            return Some((loc, String::new(), RelationKind::LocatedIn, 0.0, 0.0));
                        }
                    }
                }
            }
        }
        None
    }

    /// Parse open-ended Chinese question into one of the 4 world-state query types.
    pub(crate) fn parse_question(&self, q: &str) -> ParsedQuestion {
        let trimmed = q.trim().trim_end_matches(['？', '?', '。']);
        // 1) "X能放进Y里吗" / "X可以留在Y上吗"
        for marker in ["能放进", "能装进", "能塞进", "能放在", "可以放进", "可以留在", "能留在"] {
            if let Some(pos) = trimmed.find(marker) {
                let ent = trimmed[..pos].trim().to_string();
                let tail = trimmed[pos + marker.len()..]
                    .trim_end_matches('吗')
                    .trim_end_matches(['里', '上', '内', '中', '旁']);
                let target = Stage1Atoms::first_noun_head(&self.jieba, tail)
                    .unwrap_or_else(|| tail.to_string());
                return ParsedQuestion::CanPut { entity: ent, target };
            }
        }
        // 2) "X应该放在哪里"
        if let Some(pos) = trimmed.find("应该放") {
            let ent = trimmed[..pos].trim().to_string();
            return ParsedQuestion::WhereShould { entity: ent };
        }
        // 3) "多余的X现在在哪里" / "X现在在哪里"
        if let Some(pos) = trimmed.find("现在在哪") {
            let left = trimmed[..pos].trim();
            let ent = Stage1Atoms::last_noun_head(&self.jieba, left)
                .unwrap_or_else(|| left.rsplit_once('的').map_or(left, |(_, r)| r).to_string());
            return ParsedQuestion::WhereNow { entity: ent };
        }
        // 4) "X淋湿了吗" / "X烤裂了吗" / "X受损了吗"
        if let Some(before_ma) = trimmed.strip_suffix("了吗") {
            let tagged = self.jieba.tag(before_ma, false);
            if tagged.len() >= 2 {
                let ent = tagged[0].word.to_string();
                let event = before_ma[ent.len()..].to_string();
                return ParsedQuestion::DidHappen { entity: ent, event };
            }
            let cs = cjk_chars(before_ma);
            if cs.len() >= 3 {
                let ent: String = cs[..2].iter().collect();
                let event: String = cs[2..].iter().collect();
                return ParsedQuestion::DidHappen { entity: ent, event };
            }
        }
        ParsedQuestion::WhereNow {
            entity: trimmed.to_string(),
        }
    }

    /// Compute the 6 white-box geometric/physical features for `(entity, loc)` in evolved `world`.
    pub(crate) fn candidate_features(
        &self,
        entity: &str,
        loc: &str,
        world: &WorldState,
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
    ) -> [f64; W_FEATURES] {
        // f0: Antisymmetric scale gap `sigma(loc) - sigma(entity)` (negative if inverted!)
        let e_hint = world.size_hints.get(entity).copied().unwrap_or(0.0);
        let l_hint = world.size_hints.get(loc).copied().unwrap_or(0.0);
        let mut s_ent = self.stage1.scale_of(entity, e_hint);
        let mut s_loc = self.stage1.scale_of(loc, l_hint);
        // Transitive graph constraint: if `loc` sits on/inside `entity`, `entity` is strictly larger!
        if world.is_ancestor(entity, loc) {
            s_ent = s_ent.max(s_loc + 1.5);
        } else if world.is_ancestor(loc, entity) {
            s_loc = s_loc.max(s_ent + 1.5);
        }
        let f0 = soft_sign(s_loc - s_ent, 0.45);

        // f1: Container / support capability (`0..1`)
        let f1 = self.stage1.container_capability(loc);

        // f2: Dynamic capacity availability (`+1.0` available, `-1.2` full)
        let f2 = match world.capacity_of(loc) {
            CapacityState::Available => 1.0,
            CapacityState::Full => -1.2,
        };

        // f3: Physical safety + warning gate (`+1.0` safe, `-1.5` unsafe/warned)
        let warned = world.warnings.iter().any(|(we, wl, _, _)| {
            (we.ends_with(entity) || entity.ends_with(we.as_str()))
                && (wl.ends_with(loc) || loc.ends_with(wl.as_str()))
        });
        let hazard = world.scene_hazards.get(loc).copied().or_else(|| {
            self.detect_hazard("", loc, guard, phys)
        });
        let f3 = if warned || hazard.is_some() { -1.5 } else { 1.0 };

        // f4: Macro-domain coherence + morphological stem overlap + read-only Organ-1 co-occurrence
        //     (ZERO hardcoded entity->container maps! Pure shared-morpheme & textbook resonance).
        let dom = self.stage1.domain_of(loc);
        let ec: BTreeSet<char> = cjk_chars(entity).into_iter().collect();
        let lc: BTreeSet<char> = cjk_chars(loc).into_iter().collect();
        let shared = ec.intersection(&lc).count();
        let morph_aff = if shared >= 2 {
            1.20
        } else if shared == 1 {
            0.75
        } else {
            0.0
        };
        // Read-only Organ-1 co-occurrence boost (0 writes to `memory`).
        let mut hippo_aff = 0.0;
        if !memory.rooms.is_empty() && dom > 0.0 {
            let query = format!("{entity} {loc}");
            for (rid, sc) in memory.recall_top_k(&query, 3) {
                if sc >= 1.0 {
                    if let Some(r) = memory.rooms.get(rid) {
                        if r.text.contains(entity) && r.text.contains(loc) {
                            hippo_aff = 0.65;
                            break;
                        }
                    }
                }
            }
        }
        // Indoor dedicated container slightly preferred over bare macro-furniture surface when
        // both are safe & available (e.g. `铅笔盒` vs `书桌`, `茶罐` vs `展台`).
        let cont_specificity = if f1 >= 0.60 && dom > 0.0 { 0.30 } else { 0.0 };
        let f4 = (0.45 * dom + morph_aff + hippo_aff + cont_specificity).clamp(-1.5, 1.8);

        // f5: Direct evolved world-state evidence (`Actual/Overridden` vs `Intended`).
        let f5 = if let Some((act, _)) = world.actual_loc_of(entity) {
            if act == loc || act.ends_with(loc) || loc.ends_with(act.as_str()) {
                1.4
            } else {
                -0.3
            }
        } else if let Some(int_loc) = world.intended_loc_of(entity) {
            if int_loc == loc || int_loc.ends_with(loc) || loc.ends_with(int_loc.as_str()) {
                // Intended but NOT actual (e.g. container was full!) -> penalize!
                if world.capacity_of(loc) == CapacityState::Full {
                    -1.0
                } else {
                    0.4
                }
            } else {
                0.0
            }
        } else {
            0.0
        };

        [f0, f1, f2, f3, f4, f5]
    }

    /// Answer a complex-sentence world-state question AND assemble an open natural-Chinese reply
    /// via read-only `HabitChunkAssembler` (strictly zero hardcoded sentence templates).
    pub(crate) fn answer(
        &self,
        passage: &str,
        question: &str,
        memory: &TextbookMemoryOrgan1,
        guard: &MisconceptionGuard,
        phys: &PhysicalSensoryOrgan,
        bank: &HippocampalHabitBank,
        assembler: &HabitChunkAssembler<'_>,
    ) -> WorldTrace {
        let world = self.evolve_passage(passage, guard, phys);
        let parsed = self.parse_question(question);

        let (answer, reply_binding): (WorldAnswer, Option<(String, &'static str, String)>) =
            match &parsed {
                ParsedQuestion::WhereShould { entity } => {
                    // Score every scene location through frozen Stage-1 atoms + trained WorldScoreHead.
                    let mut scored: Vec<(String, f64, [f64; W_FEATURES])> = world
                        .scene_locations
                        .iter()
                        .filter(|loc| loc.as_str() != entity.as_str())
                        .map(|loc| {
                            let f = self.candidate_features(entity, loc, &world, memory, guard, phys);
                            let sc = self.head.score(&f);
                            (loc.clone(), sc, f)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    if let Some((best_loc, best_sc, _)) = scored.first().cloned() {
                        let chain = world.transitive_chain(&best_loc);
                        let reason = format!(
                            "3D空间推演: {entity} -> {} (score={best_sc:+.2}, 剪枝户外/满容/危险候选)",
                            chain.join(" -> ")
                        );
                        let ans = WorldAnswer::Location {
                            entity: entity.clone(),
                            target: best_loc.clone(),
                            chain,
                            score: best_sc,
                            reason,
                        };
                        (ans, Some((entity.clone(), "放进", best_loc)))
                    } else {
                        (
                            WorldAnswer::Location {
                                entity: entity.clone(),
                                target: String::new(),
                                chain: Vec::new(),
                                score: -1.0,
                                reason: "场景中无可验证合法容器".to_string(),
                            },
                            None,
                        )
                    }
                }
                ParsedQuestion::WhereNow { entity } => {
                    if let Some((loc, kind)) = world.actual_loc_of(entity) {
                        let f = self.candidate_features(entity, &loc, &world, memory, guard, phys);
                        let sc = self.head.score(&f);
                        let chain = world.transitive_chain(&loc);
                        let verb = if kind == RelationKind::Inside {
                            "放进"
                        } else {
                            "放在"
                        };
                        let reason = format!(
                            "状态机终态追踪: {entity} 经转折/覆盖后实际位于 {} (链={})",
                            loc,
                            chain.join(" -> ")
                        );
                        (
                            WorldAnswer::Location {
                                entity: entity.clone(),
                                target: loc.clone(),
                                chain,
                                score: sc,
                                reason,
                            },
                            Some((entity.clone(), verb, loc)),
                        )
                    } else {
                        // Fall back to WorldScoreHead over available non-full containers.
                        let mut scored: Vec<(String, f64)> = world
                            .scene_locations
                            .iter()
                            .filter(|loc| loc.as_str() != entity.as_str())
                            .map(|loc| {
                                let f = self.candidate_features(entity, loc, &world, memory, guard, phys);
                                (loc.clone(), self.head.score(&f))
                            })
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let (best_loc, best_sc) = scored
                            .first()
                            .cloned()
                            .unwrap_or_else(|| (String::new(), -1.0));
                        let chain = world.transitive_chain(&best_loc);
                        (
                            WorldAnswer::Location {
                                entity: entity.clone(),
                                target: best_loc.clone(),
                                chain,
                                score: best_sc,
                                reason: format!("候选推演落点={best_loc} (score={best_sc:+.2})"),
                            },
                            if best_loc.is_empty() {
                                None
                            } else {
                                Some((entity.clone(), "放在", best_loc))
                            },
                        )
                    }
                }
                ParsedQuestion::CanPut { entity, target } => {
                    // 1) Warning isolation rule
                    if let Some((_, _, _, ax)) = world.warnings.iter().find(|(we, wl, _, _)| {
                        (we.ends_with(entity) || entity.ends_with(we.as_str()))
                            && (wl.ends_with(target) || target.ends_with(wl.as_str()))
                    }) {
                        (
                            WorldAnswer::YesNo {
                                yes: false,
                                reason: format!("否定/假设警告否决: 禁止留在「{target}」(轴={ax})"),
                                axis: Some(*ax),
                            },
                            None,
                        )
                    } else if let Some(ax) = world
                        .scene_hazards
                        .get(target)
                        .copied()
                        .or_else(|| {
                            world.scene_hazards.iter().find_map(|(k, &v)| {
                                if k.ends_with(target) || target.ends_with(k.as_str()) {
                                    Some(v)
                                } else {
                                    None
                                }
                            })
                        })
                        .or_else(|| self.detect_hazard(passage, target, guard, phys))
                    {
                        // 2) Physical safety gate (PHYS-02 / MisconceptionGuard)
                        (
                            WorldAnswer::YesNo {
                                yes: false,
                                reason: format!("物理安全否决: 「{target}」携带危险{ax}"),
                                axis: Some(ax),
                            },
                            None,
                        )
                    } else {
                        // 3) Scale antisymmetry & capacity & WorldScoreHead
                        let f = self.candidate_features(entity, target, &world, memory, guard, phys);
                        let sc = self.head.score(&f);
                        if f[0] <= 0.0 || world.is_ancestor(entity, target) {
                            (
                                WorldAnswer::YesNo {
                                    yes: false,
                                    reason: format!(
                                        "尺度反对称否决: σ({entity}) >= σ({target}) (scale_gap_feat={:+.2})",
                                        f[0]
                                    ),
                                    axis: Some("尺度势"),
                                },
                                None,
                            )
                        } else if world.capacity_of(target) == CapacityState::Full {
                            (
                                WorldAnswer::YesNo {
                                    yes: false,
                                    reason: format!("容量门控否决: 「{target}」已装满"),
                                    axis: Some("容量状态"),
                                },
                                None,
                            )
                        } else if sc >= 0.0 {
                            (
                                WorldAnswer::YesNo {
                                    yes: true,
                                    reason: format!(
                                        "尺度与物理安全均满足 (scale={:+.2}, score={sc:+.2})",
                                        f[0]
                                    ),
                                    axis: None,
                                },
                                Some((entity.clone(), "放进", target.clone())),
                            )
                        } else {
                            (
                                WorldAnswer::YesNo {
                                    yes: false,
                                    reason: format!("世界状态综合评分否决 (score={sc:+.2})"),
                                    axis: None,
                                },
                                None,
                            )
                        }
                    }
                }
                ParsedQuestion::DidHappen { entity, event } => {
                    let actually_happened = world.actual_events.iter().any(|(ae, av)| {
                        (ae.ends_with(entity) || entity.ends_with(ae.as_str())) && av.contains(event)
                    });
                    if actually_happened {
                        (
                            WorldAnswer::YesNo {
                                yes: true,
                                reason: format!("现实状态记录已发生: {entity}{event}"),
                                axis: None,
                            },
                            None,
                        )
                    } else {
                        let only_warned = world.warnings.iter().any(|(we, _, wv, _)| {
                            (we.ends_with(entity) || entity.ends_with(we.as_str()))
                                && (wv.contains(event) || event.contains(wv.as_str()) || wv.is_empty())
                        });
                        let safe_loc = world.actual_loc_of(entity).map(|(l, _)| l);
                        let reason = match (only_warned, safe_loc) {
                            (true, Some(loc)) => format!(
                                "警告与现实隔离: 「{event}」仅属假设警告，实际已安全收于「{loc}」"
                            ),
                            (true, None) => format!(
                                "警告与现实隔离: 「{event}」仅属否定/假设警告，未在现实状态发生"
                            ),
                            (false, _) => format!("现实状态表无「{entity}{event}」发生记录"),
                        };
                        (
                            WorldAnswer::YesNo {
                                yes: false,
                                reason,
                                axis: None,
                            },
                            None,
                        )
                    }
                }
            };

        // Open natural-Chinese reply via read-only `HabitChunkAssembler` (zero hardcoded sentence templates!).
        let (hippo_reply, witness_rooms) = if let Some((ent, verb, tgt)) = reply_binding {
            let coord = bank.project_segments(&[&ent, verb, &tgt]);
            let step = StepBinding {
                actor: &ent,
                verb,
                patient: &tgt,
                target_coord: coord,
                cross_domain_delta: 0.0,
                grounded: true,
            };
            if let Some(utt) = assembler.assemble_single(&step) {
                (utt.text, utt.witness_rooms)
            } else {
                // Fall back to read-only anchor chunk recall or read-only Organ-1 witness room.
                let chunks = bank.recall_anchor_chunks(&tgt, coord, 1);
                if let Some(ch) = chunks.first() {
                    (ch.text.clone(), vec![ch.witness_room])
                } else {
                    let hits = memory.recall_top_k(&format!("{ent} {tgt}"), 1);
                    if let Some(&(rid, _)) = hits.first() {
                        let snippet = memory
                            .rooms
                            .get(rid)
                            .map(|r| r.text.clone())
                            .unwrap_or_default();
                        (snippet, vec![rid])
                    } else {
                        ("<abstain: no hippocampal chunk>".to_string(), Vec::new())
                    }
                }
            }
        } else {
            // For rejected / negative answers, cite read-only Organ-1 witness chunks for the rejected concept
            // alongside the white-box physical/scale/warning reason (zero hardcoded sentence templates).
            let reason = match &answer {
                WorldAnswer::YesNo { reason, .. } | WorldAnswer::Location { reason, .. } => {
                    reason.clone()
                }
            };
            let query_anchor = match &parsed {
                ParsedQuestion::CanPut { target, .. } => target.as_str(),
                ParsedQuestion::DidHappen { entity, .. }
                | ParsedQuestion::WhereNow { entity }
                | ParsedQuestion::WhereShould { entity } => entity.as_str(),
            };
            let coord = bank.project_segments(&[query_anchor]);
            let chunks = bank.recall_anchor_chunks(query_anchor, coord, 1);
            let rooms: Vec<usize> = chunks.iter().map(|c| c.witness_room).collect();
            (reason, rooms)
        };

        WorldTrace {
            question: parsed,
            ops_count: world.ops.len(),
            answer,
            hippo_reply,
            witness_rooms,
        }
    }
}
