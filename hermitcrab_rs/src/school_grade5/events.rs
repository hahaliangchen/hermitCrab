//! Open-vocabulary 3D event states learned from independent clause supervision (G5-04).
//! - Narrative: separates `every / initial_focus / final_focus` temporal gates, preserves
//!   intra-sentence comma turns, binds continuations/pronouns without stealing protagonist turns,
//!   and supports frozen-prefix 3D MergeHead growth (`2 -> 3` cells, 0 bit drift on earlier cells).
//! - Process: couples EventEncoder moving-frame Bezier curves with read-only frozen Organ 1
//!   hippocampal memory (0 bits modified), full-position `PROCESS_DEV` structural negatives,
//!   and per-step phase/semantic anchor deviation for accurate anomaly detection & localization.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};

use super::bezier_thought::{
    fit_track, intersection, DistilledBeam, DynamicBezierChain, Point, Trace, Validation,
};
use super::curriculum::{
    EVENTS, NARRATIVE_DEV, NARRATIVE_PROPOSALS, PROCESS, PROCESS_DEV, PROCESS_PROPOSALS, QUERIES,
    STORIES,
};
use crate::math3d::{dot3, norm3, unit3, FastRng};
use crate::school_grade1::{
    add3, is_cjk, scale3, sub3, tokenize_school_text, PureSensoryOrgan3, TextbookMemoryOrgan1,
};

#[derive(Default, Clone)]
struct EventEncoder(BTreeMap<String, Point>);

fn atoms(text: &str) -> BTreeSet<String> {
    let mut words = BTreeSet::new();
    for run in text.split(|c| !is_cjk(c)) {
        let chars: Vec<_> = run.chars().collect();
        for w in chars.windows(2) {
            words.insert(w.iter().collect());
        }
    }
    words
}

impl EventEncoder {
    fn state(&self, tokens: &BTreeSet<String>) -> Point {
        let n = tokens.len().max(1) as f64;
        tokens
            .iter()
            .filter_map(|w| self.0.get(w))
            .fold([0.; 3], |p, &w| add3(p, scale3(w, n.sqrt().recip())))
    }

    fn gradient(&self, tokens: &BTreeSet<String>, target: Point) -> (f64, Point) {
        let e = sub3(self.state(tokens), target);
        (
            0.5 * dot3(e, e),
            scale3(e, (tokens.len().max(1) as f64).sqrt().recip()),
        )
    }

    fn fit(&mut self, rows: &[(&str, Point)]) {
        let rows: Vec<_> = rows.iter().map(|&(s, p)| (atoms(s), p)).collect();
        for _ in 0..36 {
            for (tokens, p) in &rows {
                let (loss, g) = self.gradient(tokens, *p);
                if loss > 0.003 {
                    for w in tokens {
                        let v = self.0.entry(w.clone()).or_default();
                        *v = sub3(*v, scale3(g, 0.24));
                    }
                }
            }
        }
    }

    fn text(&self, text: &str) -> Point {
        self.state(&atoms(text))
    }
}

fn initial_actor<'a>(tags: &[Tag<'a>]) -> Option<&'a str> {
    tags.iter()
        .take(5)
        .take_while(|t| !t.tag.starts_with(['v', 'a', 'p']))
        .find(|t| t.tag.starts_with("nr") || pronoun(t.word))
        .or_else(|| tags.first().filter(|t| t.tag.starts_with('n')))
        .map(|t| t.word)
}

fn pronoun(s: &str) -> bool {
    matches!(s, "他" | "她" | "它" | "他们" | "她们" | "它们")
}

fn is_non_name_char(c: char) -> bool {
    matches!(
        c,
        '不' | '没' | '很' | '都' | '也' | '就' | '才' | '却' | '又' | '再' | '还' | '把' | '被'
            | '在' | '对' | '向' | '从' | '肯' | '愿' | '能' | '会' | '要' | '去' | '来' | '看'
            | '说' | '做' | '帮' | '给' | '起' | '原' | '后' | '最' | '终' | '始' | '一' | '曾'
            | '先' | '已' | '仍' | '总' | '常' | '只' | '刚' | '便' | '于' | '随' | '因' | '但'
            | '可' | '而' | '并' | '且' | '或' | '若' | '如' | '虽' | '既' | '更' | '越' | '太'
            | '真' | '好' | '大' | '多' | '少' | '全' | '各' | '每' | '这' | '那' | '此' | '其'
            | '有' | '无' | '是' | '为' | '让' | '叫' | '请' | '劝' | '问' | '答' | '想' | '觉'
            | '怕' | '嫌' | '赞' | '反' | '拒' | '弃' | '坚' | '持' | '主' | '动' | '耐' | '认'
            | '热' | '乐' | '细' | '放' | '扔' | '撒' | '站' | '转' | '改' | '点' | '摇' | '摆'
            | '连' | '立' | '赶' | '伸' | '留' | '打' | '回' | '听' | '读' | '写' | '交'
            | '归' | '送' | '修' | '整' | '收' | '保' | '照' | '护' | '守' | '按' | '决' | '表'
            | '漠' | '敷' | '袖' | '冷' | '半' | '临' | '心' | '将' | '害' | '担' | '浏' | '逛'
    )
}

fn strip_leading_time_cue(clause: &str) -> &str {
    const LEADING_CUES: &[&str] = &[
        "一开始", "过了一会儿", "后来", "最后", "最终", "终于", "起初", "原先", "起先", "随后",
        "于是", "接着", "但是", "可是", "不过", "然而", "其实", "结果", "从此", "第二天", "次日",
        "当天", "此时", "这时", "那时", "不久", "过后", "之后", "以后", "并且", "而且", "反而",
        "虽然", "尽管", "因为", "所以", "如果", "只要", "直到", "如今", "现在", "当初",
    ];
    let mut s = clause.trim();
    loop {
        let mut advanced = false;
        for &cue in LEADING_CUES {
            if let Some(rest) = s.strip_prefix(cue) {
                let rest = rest.trim_start_matches(['，', '、', '：', ' ']);
                if !rest.is_empty() {
                    s = rest;
                    advanced = true;
                    break;
                }
            }
        }
        if !advanced {
            break;
        }
    }
    s
}

/// Extract the subject name from a query using both jieba POS tags and story occurrence,
/// preventing OOV 2-character Chinese names (split into single chars by jieba) from collapsing.
fn extract_query_subject(story: &str, query: &str, tagger: &Jieba) -> String {
    let q_chars: Vec<char> = query.chars().collect();
    // 1. Check 2-char CJK prefix directly attested in the story (standard 2-char Chinese name).
    if q_chars.len() >= 2 && q_chars[0..2].iter().all(|&c| is_cjk(c)) {
        let cand2: String = q_chars[0..2].iter().collect();
        if !pronoun(&cand2)
            && !matches!(
                cand2.as_str(),
                "后来" | "起初" | "原先" | "始终" | "一直" | "最终" | "最后" | "大家" | "同伴"
            )
            && story.contains(&cand2)
        {
            // Check if a 3-char jieba `nr` name matches even more specifically.
            let tags = tagger.tag(query, true);
            if let Some(first) = tags.first() {
                if first.tag.starts_with("nr")
                    && first.word.chars().count() == 3
                    && story.contains(first.word)
                {
                    return first.word.to_owned();
                }
            }
            return cand2;
        }
    }
    // 2. Fallback to jieba `initial_actor`.
    let tags = tagger.tag(query, true);
    if let Some(a) = initial_actor(&tags) {
        if a.chars().count() >= 2 || pronoun(a) {
            return a.to_owned();
        }
    }
    // 3. Fallback: 2-char CJK prefix if second char is not a common predicate starter.
    if q_chars.len() >= 2 && is_cjk(q_chars[0]) && is_cjk(q_chars[1]) && !is_non_name_char(q_chars[1]) {
        return q_chars[0..2].iter().collect();
    }
    initial_actor(&tags).unwrap_or("").to_owned()
}

/// Discover sentence-initial actor names in a story (handles OOV 2-char names while never
/// misclassifying predicates from `EventEncoder` or `PureSensoryOrgan3` as people).
fn extract_story_actors(
    story: &str,
    subject: &str,
    tagger: &Jieba,
    encoder: &EventEncoder,
    affect: &PureSensoryOrgan3,
) -> BTreeSet<String> {
    let mut actors = BTreeSet::new();
    if !subject.is_empty() && !pronoun(subject) {
        actors.insert(subject.to_owned());
    }
    let is_predicate_word = |w: &str| -> bool {
        encoder.0.contains_key(w)
            || affect.get_polarity(w) != 0.0
            || matches!(
                w,
                "大家" | "同伴" | "人们" | "众人" | "自己" | "心里" | "心中" | "办法" | "方案"
                    | "计划" | "事情" | "问题" | "任务" | "东西" | "工具" | "明白" | "同意"
                    | "愿意" | "支持" | "反对" | "拒绝" | "放弃" | "坚持" | "帮忙" | "协助"
                    | "照料" | "保护" | "旁观" | "犹豫" | "担心" | "怀疑" | "放心" | "仔细"
                    | "认真" | "耐心" | "热心" | "主动" | "高兴" | "安心" | "结果" | "后来"
                    | "起初" | "原先" | "最后" | "最终" | "终于" | "始终" | "一直"
            )
    };
    for sentence in story
        .split(['。', '！', '？', '；'])
        .filter(|s| !s.trim().is_empty())
    {
        for (c_idx, raw_clause) in sentence
            .split(['，', '、', '：'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .enumerate()
        {
            let clause = strip_leading_time_cue(raw_clause);
            let tags = tagger.tag(clause, true);
            if let Some(first) = tags.first() {
                let first_len = first.word.chars().count();
                let next_is_pred = tags.get(1).is_some_and(|t| {
                    t.tag.starts_with(['v', 'd', 'p', 't', 'a', 'c', 'b'])
                        || t.word.chars().next().is_some_and(is_non_name_char)
                });
                if !pronoun(first.word)
                    && (2..=3).contains(&first_len)
                    && first.word.chars().all(is_cjk)
                    && !is_predicate_word(first.word)
                    && (first.tag.starts_with("nr")
                        || (c_idx == 0 && first.tag.starts_with('n') && next_is_pred))
                {
                    actors.insert(first.word.to_owned());
                }
            }
            // Detect OOV 2-char Chinese names (split by jieba into 1+1 CJK chars) followed by a predicate/adverb.
            let chars: Vec<char> = clause.chars().collect();
            if chars.len() >= 3 && is_cjk(chars[0]) && is_cjk(chars[1]) {
                let cand2: String = chars[0..2].iter().collect();
                let split_two_singles = tags.len() >= 3
                    && tags[0].word.chars().count() == 1
                    && tags[1].word.chars().count() == 1;
                let rest_tags_pred = if split_two_singles {
                    tags[2].tag.starts_with(['v', 'd', 'p', 't', 'a', 'c', 'b'])
                        || is_non_name_char(chars[2])
                } else {
                    is_non_name_char(chars[2])
                };
                if !is_predicate_word(&cand2)
                    && !pronoun(&cand2)
                    && !is_non_name_char(chars[0])
                    && (!is_non_name_char(chars[1])
                        || chars[0] == '小'
                        || chars[0] == '老'
                        || chars[0] == '阿')
                    && rest_tags_pred
                    && (c_idx == 0 || split_two_singles)
                {
                    actors.insert(cand2);
                }
            }
        }
    }
    actors
}

fn is_object_position(clause: &str, byte_pos: usize) -> bool {
    if byte_pos == 0 {
        return false;
    }
    let before = &clause[..byte_pos];
    let Some(prev) = before.chars().next_back() else {
        return false;
    };
    matches!(
        prev,
        '把' | '被' | '向' | '对' | '给' | '替' | '劝' | '问' | '跟' | '和' | '同' | '与' | '让'
            | '叫' | '请' | '帮' | '找' | '等' | '看' | '听' | '怕' | '怪' | '谢' | '夸'
    )
}

fn find_actor_subject_pos<'a>(clause: &str, actors: &'a BTreeSet<String>) -> Option<(&'a str, usize)> {
    let mut best: Option<(&str, usize)> = None;
    for a in actors {
        if a.is_empty() {
            continue;
        }
        if let Some(pos) = clause.find(a.as_str()) {
            if is_object_position(clause, pos) {
                continue;
            }
            // Only accept actor mentions near the beginning of the clause (allowing leading time/context adverb).
            let char_pos = clause[..pos].chars().count();
            if char_pos <= 6 {
                match best {
                    None => best = Some((a.as_str(), pos)),
                    Some((prev_a, prev_pos)) => {
                        if pos < prev_pos || (pos == prev_pos && a.len() > prev_a.len()) {
                            best = Some((a.as_str(), pos));
                        }
                    }
                }
            }
        }
    }
    best
}

fn has_turn_marker(clause: &str) -> bool {
    [
        "后来", "最后", "最终", "终于", "却", "但是", "可是", "反而", "转念", "改口", "随后",
        "于是", "便", "还是", "回心转意", "改变主意", "打消顾虑", "放下担心", "想通", "不再",
    ]
    .iter()
    .any(|w| clause.contains(w))
}

fn affinity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    a.intersection(b).count() as f64 / ((a.len().max(1) * b.len().max(1)) as f64).sqrt()
}

fn prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(a, b)| a == b && is_cjk(*a))
        .count()
}

const KEYS: usize = 8;
const MERGE_CELLS: usize = 3;
type Keys = [Point; KEYS];

#[derive(Clone)]
struct MergeCell {
    weights: [[Point; KEYS]; 3],
    bias: Point,
    output: Point,
}

impl MergeCell {
    fn new(rng: &mut FastRng) -> Self {
        Self {
            weights: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| 0.16 * rng.next_normal()))
            }),
            bias: [0.6; 3],
            output: [0.45, -0.45, 0.35],
        }
    }

    fn pre(&self, x: &Keys) -> Point {
        std::array::from_fn(|j| {
            self.bias[j]
                + self.weights[j]
                    .iter()
                    .zip(x)
                    .map(|(&w, &k)| dot3(w, k))
                    .sum::<f64>()
        })
    }

    fn score(&self, x: &Keys) -> f64 {
        dot3(self.output, self.pre(x).map(|a| a.max(0.).powi(2)))
    }

    fn gradient(&self, x: &Keys, slope: f64) -> Self {
        let z = self.pre(x).map(|a| a.max(0.));
        let bias = std::array::from_fn(|j| 2. * slope * self.output[j] * z[j]);
        Self {
            weights: std::array::from_fn(|j| x.map(|p| scale3(p, bias[j]))),
            bias,
            output: z.map(|a| slope * a * a),
        }
    }

    fn params(&self) -> impl Iterator<Item = &f64> {
        self.weights
            .iter()
            .flatten()
            .flatten()
            .chain(&self.bias)
            .chain(&self.output)
    }

    fn params_mut(&mut self) -> impl Iterator<Item = &mut f64> {
        self.weights
            .iter_mut()
            .flatten()
            .flatten()
            .chain(&mut self.bias)
            .chain(&mut self.output)
    }
}

struct MergeHead {
    cells: [MergeCell; MERGE_CELLS],
    active: usize,
}

impl MergeHead {
    fn new() -> Self {
        let mut rng = FastRng::new(0x50218);
        Self {
            cells: std::array::from_fn(|_| MergeCell::new(&mut rng)),
            active: 2,
        }
    }

    fn score(&self, x: &Keys, count: usize) -> f64 {
        self.cells[..count].iter().map(|c| c.score(x)).sum()
    }

    fn cell_bits(&self, idx: usize) -> Vec<u64> {
        self.cells[idx].params().map(|v| v.to_bits()).collect()
    }

    fn learn(&mut self, lessons: &[(Keys, f64)], cell: usize) {
        for epoch in 0..520 {
            let mut writes = 0;
            let lr = 0.055 / (1.0 + 0.002 * epoch as f64);
            for (x, y) in lessons {
                let margin = y * self.score(x, cell + 1);
                if margin >= 1.15 {
                    continue;
                }
                let slope = -y / (1. + margin.exp());
                let g = self.cells[cell].gradient(x, slope);
                let g_norm = g.params().map(|v| v * v).sum::<f64>().sqrt();
                let scale = lr / (1.0 + g_norm);
                for (p, d) in self.cells[cell].params_mut().zip(g.params()) {
                    *p = (*p) * (1.0 - 1.5e-4) - scale * d;
                }
                writes += 1;
            }
            if writes == 0 {
                break;
            }
        }
        self.active = self.active.max(cell + 1);
    }
}

struct MultiBezierBundle {
    tracks: [Vec<Point>; 3],
    alignment: [f64; 2],
}

fn fit_samples(mut track: Vec<Point>) -> Vec<Point> {
    if track.is_empty() {
        track.push([0.; 3]);
    }
    while track.len() < 3 {
        if track.len() == 2 {
            track.insert(1, scale3(add3(track[0], track[1]), 0.5));
        } else {
            track.push(track[0]);
        }
    }
    track
}

fn soft_sign(x: f64) -> f64 {
    x / (0.22 + x.abs())
}

fn resonance(a: Point, b: Point) -> f64 {
    let n = (dot3(a, a) * dot3(b, b)).sqrt();
    if n > 1e-10 {
        (dot3(a, b) / n).max(0.).powi(2)
    } else {
        0.
    }
}

pub(super) struct Narrative<'a> {
    encoder: EventEncoder,
    affect: &'a PureSensoryOrgan3,
    tagger: Jieba,
    pub chain: DynamicBezierChain,
    outcome: DynamicBezierChain,
    distilled: DistilledBeam,
    threshold: f64,
    readout: MergeHead,
}

const CLASSES: [&str; 4] = ["践行", "旁观", "先疑后转", "先赞后弃"];

impl<'a> Narrative<'a> {
    pub fn teach(affect: &'a PureSensoryOrgan3) -> Self {
        let mut encoder = EventEncoder::default();
        encoder.fit(EVENTS);
        let mut out = Self {
            encoder,
            affect,
            tagger: Jieba::new(),
            chain: DynamicBezierChain::default(),
            outcome: DynamicBezierChain::default(),
            distilled: DistilledBeam::default(),
            threshold: 0.,
            readout: MergeHead::new(),
        };
        for &(story, subject, class) in STORIES {
            let b = out.bundle(story, subject);
            out.chain.observe(class, &b.tracks[0]);
            out.outcome.observe(0, &b.tracks[2]);
        }
        let rows = NARRATIVE_DEV
            .iter()
            .flat_map(|&(story, subject, class, _, _)| {
                let track = out.bundle(story, subject).tracks[0].clone();
                // Reversing a nonconstant trajectory is a controlled temporal negative.
                let mut reverse = track.clone();
                reverse.reverse();
                [
                    Validation {
                        class,
                        valid: true,
                        points: track,
                    },
                    Validation {
                        class,
                        valid: false,
                        points: reverse,
                    },
                ]
            })
            .collect::<Vec<_>>();
        let proposals = NARRATIVE_PROPOSALS
            .iter()
            .map(|&(story, subject, class)| {
                let [actor, _, _] = out.bundle(story, subject).tracks;
                (class, actor)
            })
            .collect::<Vec<_>>();
        out.distilled = out
            .chain
            .distill_rounds("narrative", &rows, narrative_gate, &proposals);
        let mut lessons = Vec::new();
        for ((story, _, _), (yes, no)) in STORIES.iter().zip(QUERIES) {
            for (q, label) in [(yes, 1.), (no, -1.)] {
                if let Some((k, _, _)) = out.features(story, q) {
                    lessons.push((k, label));
                }
            }
        }
        out.readout.learn(&lessons, 0);
        let first = out.readout.cell_bits(0);
        out.readout.learn(&lessons, 1);
        assert_eq!(out.readout.cell_bits(0), first);
        let hits_2 = lessons
            .iter()
            .filter(|(k, y)| out.readout.score(k, 2) * y > 0.)
            .count();
        let need_third = hits_2 < lessons.len();
        if need_third {
            let second = out.readout.cell_bits(1);
            out.readout.learn(&lessons, 2);
            assert_eq!(out.readout.cell_bits(0), first);
            assert_eq!(out.readout.cell_bits(1), second);
        }
        let active_cells = out.readout.active;
        let hits = lessons
            .iter()
            .filter(|(k, y)| out.readout.score(k, active_cells) * y > 0.)
            .count();
        println!(
            "[G5 narrative curriculum] {active_cells}-cell merge {hits}/{} (2-cell={hits_2}/{}); earlier cells bit drift=0",
            lessons.len(),
            lessons.len()
        );
        let dev = NARRATIVE_DEV
            .iter()
            .flat_map(|&(story, _, _, yes, no)| {
                [(yes, true), (no, false)]
                    .into_iter()
                    .filter_map(|(q, gold)| {
                        out.features(story, q)
                            .map(|(k, _, _)| (out.readout.score(&k, active_cells), gold))
                    })
            })
            .collect::<Vec<_>>();
        let mut cuts = vec![0.];
        let mut scores = dev.iter().map(|&(s, _)| s).collect::<Vec<_>>();
        scores.sort_by(f64::total_cmp);
        cuts.extend(scores.windows(2).map(|w| 0.5 * (w[0] + w[1])));
        let objective = |cut: f64| {
            let mut class = [(0, 0); 2];
            for &(score, gold) in &dev {
                let row = &mut class[usize::from(gold)];
                row.0 += usize::from((score > cut) == gold);
                row.1 += 1;
            }
            class
                .into_iter()
                .map(|(n, d)| n as f64 / d.max(1) as f64)
                .sum::<f64>()
        };
        let min_gap = |cut: f64| {
            dev.iter()
                .map(|&(s, _)| (s - cut).abs())
                .fold(f64::INFINITY, f64::min)
        };
        out.threshold = cuts
            .into_iter()
            .max_by(|&a, &b| {
                objective(a)
                    .total_cmp(&objective(b))
                    .then_with(|| min_gap(a).total_cmp(&min_gap(b)))
                    .then_with(|| b.abs().total_cmp(&a.abs()))
            })
            .unwrap_or(0.);
        let errors = |cut| {
            dev.iter().fold([0, 0], |mut c, &(s, y)| {
                c[usize::from(y)] += usize::from((s > cut) != y);
                c
            })
        };
        println!(
            "[G5 Narrative dev errors] FP/FN {:?} → {:?}",
            errors(0.),
            errors(out.threshold)
        );
        println!(
            "[G5 Narrative dev calibration] examples={} balanced accuracy {:.3} -> {:.3}; threshold={:+.4}",
            dev.len(),
            0.5 * objective(0.),
            0.5 * objective(out.threshold),
            out.threshold
        );
        out
    }

    fn state(&self, text: &str) -> Point {
        let mut p = self.encoder.text(text);
        let tags = self.tagger.tag(text, true);
        let mut sum = 0.;
        let mut count: usize = 0;
        let mut negate = 0;
        let mut neg_cue_count = 0usize;
        let mut negated_pos_enc = 0.0_f64;
        let mut double_neg_enc = 0.0_f64;
        for (idx, t) in tags.iter().enumerate() {
            let mut word = t.word;
            let is_explicit_neg = matches!(
                word,
                "不" | "没" | "没有" | "未" | "并未" | "绝不" | "从未" | "不再" | "并非"
                    | "不肯" | "不愿" | "不想"
            );
            if is_explicit_neg {
                negate = 3;
                neg_cue_count += 1;
                // Check compositional negation on the following short span in EventEncoder.
                let tail: String = tags
                    .iter()
                    .skip(idx + 1)
                    .take(3)
                    .map(|nt| nt.word)
                    .collect();
                if !tail.is_empty() {
                    let tp = self.encoder.text(&tail);
                    if tp[0] > 0.12 {
                        negated_pos_enc = negated_pos_enc.max(tp[0]);
                    } else if tp[0] < -0.12
                        && matches!(word, "没有" | "并未" | "从未" | "不再" | "绝不" | "并非")
                    {
                        double_neg_enc = double_neg_enc.max(tp[0].abs());
                    }
                }
                continue;
            }
            if let Some(rest) = word
                .strip_prefix("没有")
                .or_else(|| word.strip_prefix("不再"))
                .or_else(|| word.strip_prefix("不肯"))
                .or_else(|| word.strip_prefix("不愿"))
                .or_else(|| word.strip_prefix('不'))
            {
                if self.affect.get_polarity(word) == 0. {
                    let tp = self.encoder.text(rest);
                    if tp[0] > 0.12 {
                        negated_pos_enc = negated_pos_enc.max(tp[0]);
                    }
                    word = rest;
                    negate = 3;
                    neg_cue_count += 1;
                }
            }
            if word.is_empty() {
                continue;
            }
            if t.tag.starts_with(['a', 'v', 'd', 'b']) || (t.tag == "n" && !self.encoder.0.is_empty())
            {
                let sign = self.affect.get_polarity(word);
                if sign != 0. {
                    sum += if negate > 0 { -sign } else { sign };
                    count += 1;
                    negate = 0;
                }
            }
            negate = usize::saturating_sub(negate, 1);
        }
        // Compositional sign flip when EventEncoder lacks the negated bigram or when positive
        // tail bigrams partially cancel a negation prefix (e.g. "不肯帮忙", "不愿意帮忙", "没同意").
        if negated_pos_enc > 0.0 && neg_cue_count % 2 == 1 {
            p[0] = -(p[0].abs().max(negated_pos_enc));
        } else if double_neg_enc > 0.0 && p[0] < 0.0 && negated_pos_enc == 0.0 {
            p[0] = p[0].abs().max(double_neg_enc);
        }
        p[0] += sum / (1 + count) as f64;
        p
    }

    fn bundle(&self, story: &str, query: &str) -> MultiBezierBundle {
        let subject = extract_query_subject(story, query, &self.tagger);
        let query_tokens = atoms(query.strip_prefix(subject.as_str()).unwrap_or(query));
        let known_actors =
            extract_story_actors(story, &subject, &self.tagger, &self.encoder, self.affect);

        let mut previous = [None::<(usize, Point)>; 2];
        let mut tracks: [Vec<Point>; 3] = Default::default();
        let mut alignment = [0.0_f64; 2];
        let mut turn = 0usize;
        for sentence in story
            .split(['。', '！', '？', '；'])
            .filter(|s| !s.trim().is_empty())
        {
            let mut active = None;
            let mut sums = [[0.; 3]; 3];
            let mut counts = [0; 3];
            for (c_idx, clause) in sentence
                .split(['，', '、', '：'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .enumerate()
            {
                turn += 1;
                let stripped = strip_leading_time_cue(clause);
                let tags = self.tagger.tag(stripped, true);
                let actor_hit = find_actor_subject_pos(clause, &known_actors);
                let pronoun_hit = tags
                    .iter()
                    .take(3)
                    .find(|t| pronoun(t.word))
                    .map(|t| t.word);
                let observed = if let Some((a, _)) = actor_hit {
                    Some(a)
                } else if let Some(p) = pronoun_hit {
                    Some(p)
                } else if c_idx == 0 {
                    initial_actor(&tags).filter(|a| known_actors.contains(*a) || pronoun(a))
                } else {
                    None
                };
                let shared = prefix(query, clause);
                let predicate = if let Some((a, pos)) = actor_hit {
                    let after = &clause[pos + a.len()..];
                    if after.is_empty() { clause } else { after }
                } else if shared >= 2 && observed.is_none() {
                    let end = clause
                        .char_indices()
                        .nth(shared.min(3))
                        .map_or(clause.len(), |(i, _)| i);
                    &clause[end..]
                } else {
                    observed
                        .and_then(|a| stripped.strip_prefix(a))
                        .unwrap_or(clause)
                };
                let state = self.state(predicate);
                let event = self.encoder.text(clause);
                sums[2] = add3(sums[2], [event[1], event[1], event[2]]);
                counts[2] += 1;
                let turn_cue = has_turn_marker(clause);
                let side = if (!subject.is_empty()
                    && !pronoun(&subject)
                    && observed == Some(subject.as_str()))
                    || (shared >= 2 && actor_hit.is_none())
                {
                    Some(0)
                } else if observed.is_some_and(pronoun) {
                    if turn_cue {
                        // A temporal/adversative turn pronoun ("她后来...") continues the
                        // immediately preceding subject rather than jumping to an earlier actor.
                        active.or_else(|| match (previous[0], previous[1]) {
                            (Some((i0, _)), Some((i1, _))) => Some(usize::from(i1 > i0)),
                            (Some(_), None) => Some(0),
                            (None, Some(_)) => Some(1),
                            (None, None) => None,
                        })
                    } else {
                        let score = previous.map(|p| {
                            p.map_or(0., |(i, v)| {
                                let q = dot3(state, v);
                                ((1. / (turn - i) as f64).sqrt() / (1. + (-q).max(0.)) + q.max(0.))
                                    .powi(2)
                            })
                        });
                        if score[0] != score[1] {
                            Some(usize::from(score[1] > score[0]))
                        } else {
                            active
                        }
                    }
                } else if let Some(obs) = observed {
                    if known_actors.contains(obs) || c_idx == 0 {
                        Some(1)
                    } else {
                        active.or(Some(1))
                    }
                } else {
                    active.or_else(|| match (previous[0], previous[1]) {
                        (Some((i0, _)), Some((i1, _))) => Some(usize::from(i1 > i0)),
                        (Some(_), None) => Some(0),
                        (None, Some(_)) => Some(1),
                        (None, None) => None,
                    })
                };
                if let Some(side) = side {
                    // Preserve intra-sentence comma turns: if attitude flips sign or crosses a
                    // temporal/adversative turn marker within the same sentence, flush the earlier
                    // half as its own trajectory point instead of averaging the turn away!
                    if counts[side] > 0 {
                        let prev_mean = scale3(sums[side], 1. / counts[side] as f64);
                        let sign_flip = prev_mean[0] * state[0] < -0.02
                            || (prev_mean[0].abs() >= 0.12
                                && (state[0] - prev_mean[0]).abs() >= 0.40);
                        if sign_flip || turn_cue {
                            tracks[side].push(prev_mean);
                            sums[side] = [0.; 3];
                            counts[side] = 0;
                        }
                    }
                    previous[side] = Some((turn, state));
                    active = Some(side);
                    // Attitude inertia: if an actor already has an established trajectory state
                    // and a subsequent clause carries near-zero attitude/event energy (purely
                    // descriptive detail outside EventEncoder & Organ 3), do not overwrite their
                    // attitude with [0,0,0] (which would fake a neg->0 turn or erase a pos decision).
                    let zero_info = state[0].abs() < 0.05 && norm3(state) < 0.08;
                    if !zero_info || (counts[side] == 0 && tracks[side].is_empty()) {
                        sums[side] = add3(sums[side], state);
                        counts[side] += 1;
                    }
                    alignment[side] =
                        alignment[side].max(affinity(&query_tokens, &atoms(predicate)));
                }
            }
            for i in 0..3 {
                if counts[i] > 0 {
                    tracks[i].push(scale3(sums[i], 1. / counts[i] as f64));
                }
            }
        }
        MultiBezierBundle {
            tracks: tracks.map(fit_samples),
            alignment,
        }
    }

    fn features(&self, story: &str, hypothesis: &str) -> Option<(Keys, usize, Trace)> {
        let bundle = self.bundle(story, hypothesis);
        let [actor, other, event] = &bundle.tracks;
        let [a, b, e] = bundle.tracks.each_ref().map(|p| *p.last().unwrap());
        let h_subj = extract_query_subject(story, hypothesis, &self.tagger);
        let h_pred = hypothesis.strip_prefix(h_subj.as_str()).unwrap_or(hypothesis);
        let query = self.state(h_pred);
        let (class, trace) = self.chain.nearest(actor)?;
        let costs = self.chain.class_costs::<4>(actor);
        let [actor_curve, other_curve, event_curve] =
            bundle.tracks.each_ref().map(|p| fit_track(p));
        let subj = intersection(&actor_curve, &event_curve);
        let other_intersection = intersection(&other_curve, &event_curve);
        let shared = (1. - (subj.t - subj.s).abs()) / (1. + dot3(subj.point, subj.point).sqrt());
        let prior = costs.map(|r| 1. / (1. + r));
        let t0 = actor[0];
        let every = f64::from(
            ["始终", "一直", "一向", "从未"]
                .iter()
                .any(|w| hypothesis.contains(w)),
        );
        let initial_focus = f64::from(
            ["起初", "原先", "起先", "一开始", "曾经", "当初"]
                .iter()
                .any(|w| hypothesis.contains(w)),
        );
        let final_focus = f64::from(
            ["后来", "最后", "最终", "终于", "随后"]
                .iter()
                .any(|w| hypothesis.contains(w)),
        );
        let coverage = 1. / (1. + trace.error + trace.closure);
        let other_fit = self
            .chain
            .nearest(other)
            .map_or(0., |(_, t)| 1. / (1. + t.error + t.closure));
        let event_fit = self
            .outcome
            .nearest(event)
            .map_or(0., |(_, t)| 1. / (1. + t.error + t.closure));
        let p_raw = if query[0].abs() > 0.08 {
            query[0]
        } else {
            0.35
        };
        let p = soft_sign(p_raw);
        let s0 = soft_sign(t0[0]);
        let sa = soft_sign(a[0]);
        let sb = soft_sign(b[0]);
        let min_att = (s0 * p).min(sa * p);
        let focused_att = if every > 0.5 {
            min_att
        } else if initial_focus > 0.5 {
            s0 * p
        } else {
            sa * p
        };
        let alignment = bundle.alignment;
        let keys = [
            [prior[0], prior[1], prior[2]],
            [prior[3], coverage, other_fit],
            [s0 * p, sa * p, (sa - s0) * p],
            [(sa - sb) * p, a[1] - b[1], alignment[0] - alignment[1]],
            [
                event_fit * resonance(a, e),
                event_fit * resonance(b, e),
                e[2],
            ],
            [every, initial_focus, final_focus],
            [focused_att, min_att, p],
            [
                subj.distance,
                other_intersection.distance - subj.distance,
                shared * self.distilled.support(class, actor),
            ],
        ];
        Some((keys, class, trace))
    }

    pub fn judge(&self, story: &str, hypothesis: &str) -> (bool, Option<(&'static str, Trace)>) {
        self.features(story, hypothesis)
            .map_or((false, None), |(k, class, trace)| {
                (
                    self.readout.score(&k, self.readout.active) > self.threshold,
                    Some((CLASSES[class], trace)),
                )
            })
    }

    pub fn bits(&self) -> (Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<u64>) {
        let readout = std::iter::once(self.threshold.to_bits())
            .chain(std::iter::once(self.readout.active as u64))
            .chain(
                self.readout
                    .cells
                    .iter()
                    .flat_map(|c| c.params().map(|v| v.to_bits())),
            )
            .collect();
        let mut actors = self.chain.bits();
        actors.extend(self.distilled.bits());
        (actors, self.outcome.bits(), readout)
    }
}

fn narrative_gate(t: Trace) -> bool {
    t.error <= 0.31 && t.closure <= 0.46
}

fn process_gate(t: Trace) -> bool {
    t.error <= 0.25 && t.closure <= 0.55 && t.peak <= 0.44
}

/// Read-only Organ 1 3D projection (0 bits modified in `memory`).
fn organ1_vec(memory: &TextbookMemoryOrgan1, text: &str) -> Point {
    let n_rooms = memory.rooms.len().max(1) as f64;
    let mut sum = [0.; 3];
    let mut seen = BTreeSet::new();
    for tok in tokenize_school_text(text) {
        if !seen.insert(tok.clone()) {
            continue;
        }
        let Some(&wid) = memory.word_to_id.get(&tok) else {
            continue;
        };
        let df = memory.df[wid as usize].max(1) as f64;
        if df / n_rooms > 0.25 {
            continue;
        }
        let idf = ((n_rooms + 1.0) / (df + 1.0)).ln().max(0.1);
        let mult = if tok.chars().count() >= 2 { 1.8 } else { 0.8 };
        let wvec = memory.postings[wid as usize]
            .iter()
            .map(|&(_, v)| v)
            .fold([0.; 3], add3);
        if norm3(wvec) > 1e-10 {
            sum = add3(sum, scale3(unit3(wvec), idf * mult));
        }
    }
    if norm3(sum) > 1e-10 {
        unit3(sum)
    } else {
        [0.; 3]
    }
}

/// Hippocampal episodic-neighborhood ReLU^2 cosine similarity between two read-only Organ 1
/// top-k room recall profiles. Consecutive textbook sentences sit at nearby `rid`s (`|ra-rb|<=20`),
/// so steps from the same science lesson resonate strongly even across different sentences,
/// while an out-of-domain intruder falls into a distant book/lesson (`|ra-rb| >> 20`).
fn room_profile_sim(a: &[(usize, f64)], b: &[(usize, f64)], window: usize) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.;
    }
    let self_energy = |xs: &[(usize, f64)]| -> f64 {
        let mut s = 0.;
        for &(r1, e1) in xs {
            for &(r2, e2) in xs {
                let d = r1.abs_diff(r2);
                if d <= window {
                    s += e1 * e2 / (1.0 + d as f64 / 4.0);
                }
            }
        }
        s.max(0.).sqrt()
    };
    let na = self_energy(a);
    let nb = self_energy(b);
    if na <= 1e-10 || nb <= 1e-10 {
        return 0.;
    }
    let mut dot = 0.;
    for &(ra, sa) in a {
        for &(rb, sb) in b {
            let d = ra.abs_diff(rb);
            if d <= window {
                dot += sa * sb / (1.0 + d as f64 / 4.0);
            }
        }
    }
    (dot / (na * nb)).clamp(0., 1.).powi(2)
}

pub(super) struct Process<'a> {
    encoder: EventEncoder,
    memory: &'a TextbookMemoryOrgan1,
    pub chain: DynamicBezierChain,
    distilled: DistilledBeam,
    axis: Point,
    ref_phases: Vec<[Point; 4]>,
    ref_atoms: Vec<BTreeSet<String>>,
    ref_slot_atoms: Vec<[BTreeSet<String>; 4]>,
    ref_vecs: Vec<[Point; 4]>,
    ref_rooms: Vec<[Vec<(usize, f64)>; 4]>,
    peak_threshold: f64,
    error_threshold: f64,
}

impl<'a> Process<'a> {
    pub fn teach(memory: &'a TextbookMemoryOrgan1) -> Self {
        let mut encoder = EventEncoder::default();
        let rows: Vec<_> = PROCESS
            .iter()
            .flat_map(|(phases, arc)| phases.iter().zip(arc).map(|(&s, &p)| (s, p)))
            .collect();
        encoder.fit(&rows);
        let axis = PROCESS
            .iter()
            .map(|(_, arc)| sub3(arc[arc.len() - 1], arc[0]))
            .fold([0.; 3], add3);
        let mut chain = DynamicBezierChain::relative(axis);
        let mut ref_phases = Vec::with_capacity(PROCESS.len());
        let mut ref_atoms = Vec::with_capacity(PROCESS.len());
        let mut ref_slot_atoms = Vec::with_capacity(PROCESS.len());
        let mut ref_vecs = Vec::with_capacity(PROCESS.len());
        let mut ref_rooms = Vec::with_capacity(PROCESS.len());
        for (i, (phases, _)) in PROCESS.iter().enumerate() {
            let pts = phases.map(|s| Self::phase(&encoder, s));
            chain.observe(i, &pts);
            ref_phases.push(pts);
            let slot_sets = phases.map(atoms);
            let mut cls_atoms = BTreeSet::new();
            for s in &slot_sets {
                cls_atoms.extend(s.iter().cloned());
            }
            ref_atoms.push(cls_atoms);
            ref_slot_atoms.push(slot_sets);
            ref_vecs.push(phases.map(|s| organ1_vec(memory, s)));
            ref_rooms.push(phases.map(|s| memory.recall_top_k(s, 32)));
        }
        let points = |phases: &[&str; 4]| phases.map(|s| Self::phase(&encoder, s)).to_vec();
        let proposals = PROCESS_PROPOSALS
            .iter()
            .enumerate()
            .map(|(class, seq)| (class, points(seq)))
            .collect::<Vec<_>>();
        // Full-position structural negatives in PROCESS_DEV for distillation:
        // swap(0,1), swap(1,2), swap(2,3), plus cross-process step-0 and step-3 corruptions.
        let n_dev = PROCESS_DEV.len();
        let mut dev_cases: Vec<(usize, bool, [&str; 4])> = Vec::new();
        for (class, seq) in PROCESS_DEV.iter().enumerate() {
            dev_cases.push((class, true, *seq));
            let mut s01 = *seq;
            s01.swap(0, 1);
            dev_cases.push((class, false, s01));
            let mut s12 = *seq;
            s12.swap(1, 2);
            dev_cases.push((class, false, s12));
            let mut s23 = *seq;
            s23.swap(2, 3);
            dev_cases.push((class, false, s23));
            let mut bad_first = *seq;
            bad_first[0] = PROCESS_DEV[(class + 1) % n_dev][0];
            dev_cases.push((class, false, bad_first));
            let mut bad_last = *seq;
            bad_last[3] = PROCESS_DEV[(class + 2) % n_dev][3];
            dev_cases.push((class, false, bad_last));
        }
        let rows = PROCESS_DEV
            .iter()
            .enumerate()
            .flat_map(|(class, seq)| {
                let valid = points(seq);
                let mut broken = valid.clone();
                broken.swap(1, 2);
                [
                    Validation {
                        class,
                        valid: true,
                        points: valid,
                    },
                    Validation {
                        class,
                        valid: false,
                        points: broken,
                    },
                ]
            })
            .collect::<Vec<_>>();
        let distilled = chain.distill_rounds("process", &rows, process_gate, &proposals);
        let mut out = Self {
            encoder,
            memory,
            chain,
            distilled,
            axis: unit3(axis),
            ref_phases,
            ref_atoms,
            ref_slot_atoms,
            ref_vecs,
            ref_rooms,
            peak_threshold: 0.48,
            error_threshold: 0.30,
        };
        // Calibrate joint anomaly gate purely on independent PROCESS_DEV full-position cases.
        let scored_dev: Vec<(bool, Trace)> = dev_cases
            .iter()
            .filter_map(|&(_, valid, seq)| out.evaluate_trace(&seq).map(|t| (valid, t)))
            .collect();
        let max_clean_peak = scored_dev
            .iter()
            .filter(|(v, _)| *v)
            .map(|(_, t)| t.peak)
            .fold(0.0_f64, f64::max);
        let max_clean_err = scored_dev
            .iter()
            .filter(|(v, _)| *v)
            .map(|(_, t)| t.error)
            .fold(0.0_f64, f64::max);
        let mut peak_cuts = vec![0.44, 0.50, 0.55];
        let mut peaks: Vec<f64> = scored_dev.iter().map(|(_, t)| t.peak).collect();
        peaks.sort_by(f64::total_cmp);
        peak_cuts.extend(peaks.windows(2).map(|w| 0.5 * (w[0] + w[1])));
        let dev_obj = |p_cut: f64, e_cut: f64| -> f64 {
            let mut cls = [(0usize, 0usize); 2];
            for &(valid, t) in &scored_dev {
                let pred = t.peak <= p_cut && t.error <= e_cut && t.closure <= 0.65;
                let row = &mut cls[usize::from(valid)];
                row.0 += usize::from(pred == valid);
                row.1 += 1;
            }
            0.5 * (cls[0].0 as f64 / cls[0].1.max(1) as f64
                + cls[1].0 as f64 / cls[1].1.max(1) as f64)
        };
        let mut best_obj = -1.0_f64;
        let mut best_gap = -1.0_f64;
        let mut best_pair = (out.peak_threshold, out.error_threshold);
        let err_grid = [0.22, 0.25, 0.28, 0.32, 0.38];
        for &p_cut in &peak_cuts {
            // Preserve paraphrase headroom above the worst clean dev sample and process_gate floor.
            if p_cut < (max_clean_peak + 0.08).max(0.46) {
                continue;
            }
            for &e_cut in &err_grid {
                if e_cut < (max_clean_err + 0.03).max(0.24) {
                    continue;
                }
                let obj = dev_obj(p_cut, e_cut);
                let gap = scored_dev
                    .iter()
                    .map(|(_, t)| (t.peak - p_cut).abs())
                    .fold(f64::INFINITY, f64::min);
                if obj > best_obj + 1e-12
                    || ((obj - best_obj).abs() <= 1e-12 && gap > best_gap)
                {
                    best_obj = obj;
                    best_gap = gap;
                    best_pair = (p_cut, e_cut);
                }
            }
        }
        out.peak_threshold = best_pair.0;
        out.error_threshold = best_pair.1;
        println!(
            "[G5 Process dev calibration] cases={} (all 4 positions) balanced_acc={best_obj:.3} peak_gate={:.3} error_gate={:.3}",
            scored_dev.len(),
            out.peak_threshold,
            out.error_threshold
        );
        out
    }

    fn phase(encoder: &EventEncoder, text: &str) -> Point {
        let known: BTreeSet<String> = atoms(text)
            .into_iter()
            .filter(|k| encoder.0.contains_key(k))
            .collect();
        encoder.state(&known)
    }

    pub fn bits(&self) -> (Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<u64>) {
        (
            self.chain.bits(),
            self.distilled.bits(),
            vec![
                self.peak_threshold.to_bits(),
                self.error_threshold.to_bits(),
            ],
        )
    }

    fn evaluate_trace(&self, text: &[&str]) -> Option<Trace> {
        let n = text.len();
        if n < 3 {
            return None;
        }
        let states: Vec<Point> = text
            .iter()
            .map(|s| Self::phase(&self.encoder, s))
            .collect();
        let step_vecs: Vec<Point> = text.iter().map(|s| organ1_vec(self.memory, s)).collect();
        let step_rooms: Vec<Vec<(usize, f64)>> = text
            .iter()
            .map(|s| self.memory.recall_top_k(s, 32))
            .collect();

        let window = (self.memory.rooms.len() / 250).min(14);
        // 1. Chain-internal leave-one-out Organ 1 episodic-neighborhood cohesion.
        let mut coh = vec![0.; n];
        for k in 0..n {
            let mut sum_r = 0.;
            let mut max_r = 0.0_f64;
            let mut ctx_v = [0.; 3];
            for j in 0..n {
                if j == k {
                    continue;
                }
                let r = room_profile_sim(&step_rooms[k], &step_rooms[j], window);
                sum_r += r;
                max_r = max_r.max(r);
                ctx_v = add3(ctx_v, step_vecs[j]);
            }
            let mean_r = sum_r / (n - 1) as f64;
            let vec_s = if norm3(step_vecs[k]) > 1e-10 && norm3(ctx_v) > 1e-10 {
                resonance(step_vecs[k], unit3(ctx_v))
            } else {
                0.
            };
            coh[k] = 0.55 * max_r + 0.25 * mean_r + 0.20 * vec_s;
        }
        let mut rel_iso = vec![0.; n];
        for k in 0..n {
            let other_coh: f64 = coh
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, &v)| v)
                .sum::<f64>()
                / (n - 1) as f64;
            rel_iso[k] = ((other_coh - coh[k]) / (other_coh + 0.10)).max(0.);
        }

        // 2. Check how many bigrams in each step are known to EventEncoder (and extract unseen tokens
        // for biological Organ-1 novelty checking so shared-noun collisions cannot hide corrupt verbs!).
        let mut known_counts = Vec::with_capacity(n);
        let mut known_ratios = Vec::with_capacity(n);
        let mut unseen_rooms: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
        let mut unseen_has_content = Vec::with_capacity(n);
        for &s in text {
            let all_atoms = atoms(s);
            let k_cnt = all_atoms
                .iter()
                .filter(|w| self.encoder.0.contains_key(*w))
                .count();
            known_counts.push(k_cnt);
            known_ratios.push(k_cnt as f64 / all_atoms.len().max(1) as f64);
            // Collect tokens from `s` that are NOT covered by EventEncoder bigrams.
            let n_rooms_f = self.memory.rooms.len().max(1) as f64;
            let unseen_toks: Vec<String> = tokenize_school_text(s)
                .into_iter()
                .filter(|tok| {
                    tok.chars().count() >= 2
                        && !self.encoder.0.contains_key(tok)
                        && self.memory.word_to_id.get(tok).is_some_and(|&wid| {
                            (self.memory.df[wid as usize].max(1) as f64) / n_rooms_f < 0.08
                        })
                })
                .collect();
            if unseen_toks.is_empty() {
                unseen_has_content.push(false);
                unseen_rooms.push(Vec::new());
            } else {
                unseen_has_content.push(true);
                let joined = unseen_toks.join(" ");
                unseen_rooms.push(self.memory.recall_top_k(&joined, 32));
            }
        }
        let known_steps = known_counts.iter().filter(|&&c| c > 0).count();

        // 3. Match best reference process class combining Bezier curve + Organ 1 step alignment.
        let mut best_class = None;
        let mut best_score = f64::INFINITY;
        let mut best_trace = None;
        let mut best_room_align = 0.0_f64;
        for class in 0..self.ref_phases.len() {
            let trace = self
                .distilled
                .match_class(class, &states)
                .or_else(|| self.chain.nearest(&states).map(|(_, t)| t))?;
            let mut phase_err = 0.;
            let mut room_align = 0.;
            let mut mem_align = 0.;
            for k in 0..n.min(4) {
                let d = sub3(states[k], self.ref_phases[class][k]);
                phase_err += dot3(d, d).sqrt();
                let r_sim = room_profile_sim(&step_rooms[k], &self.ref_rooms[class][k], window);
                let v_sim = resonance(step_vecs[k], self.ref_vecs[class][k]);
                room_align += r_sim;
                mem_align += 0.65 * r_sim + 0.35 * v_sim;
            }
            let denom = n.min(4) as f64;
            phase_err /= denom;
            room_align /= denom;
            mem_align /= denom;
            let score = (trace.error + 0.25 * trace.closure + 0.45 * phase_err)
                / (1.0 + 1.8 * mem_align);
            if score < best_score {
                best_score = score;
                best_class = Some(class);
                best_trace = Some(trace);
                best_room_align = room_align;
            }
        }
        let class = best_class?;
        let base_trace = best_trace?;

        // 4. Per-step Phase-Anchor & Organ-1 Domain/Slot Deviation for all k in 0..n (steps 1..=4).
        let mut slot_align = vec![0.; n];
        let mut domain_align = vec![0.; n];
        let mut slot_swap = vec![0.; n];
        let mut phase_dev = vec![0.; n];
        let mut axis_proj = vec![0.; n];
        for k in 0..n.min(4) {
            let d = sub3(states[k], self.ref_phases[class][k]);
            phase_dev[k] = dot3(d, d).sqrt();
            axis_proj[k] = dot3(states[k], self.axis);
            let own_r = room_profile_sim(&step_rooms[k], &self.ref_rooms[class][k], window);
            let own_v = resonance(step_vecs[k], self.ref_vecs[class][k]);
            slot_align[k] = 0.65 * own_r + 0.35 * own_v;
            let mut best_any = slot_align[k];
            let mut best_other_slot = 0.0_f64;
            for m in 0..4 {
                if m == k {
                    continue;
                }
                let r = room_profile_sim(&step_rooms[k], &self.ref_rooms[class][m], window);
                let v = resonance(step_vecs[k], self.ref_vecs[class][m]);
                let sim_m = 0.65 * r + 0.35 * v;
                best_other_slot = best_other_slot.max(sim_m);
                best_any = best_any.max(sim_m);
            }
            domain_align[k] = best_any;
            slot_swap[k] = (best_other_slot - slot_align[k]).max(0.);
        }

        // Novel unseen-domain process (fewer than 3 steps known to EventEncoder AND low Organ-1
        // room overlap with the curriculum archetypes): evaluate purely in the orthogonal Organ-1
        // sparse room cohesion space without forcing an unrelated Bezier curve!
        let known_class = known_steps >= 3 || best_room_align >= 0.08;
        if !known_class {
            let mut iso_costs = vec![0.; n];
            for k in 0..n {
                iso_costs[k] = 0.90 * rel_iso[k];
            }
            let (best_k, &peak_iso) = iso_costs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
            let mean_iso =
                (iso_costs.iter().map(|c| c * c).sum::<f64>() / n as f64).sqrt();
            return Some(Trace {
                error: mean_iso,
                closure: peak_iso * 0.5,
                step: best_k + 1,
                peak: peak_iso,
            });
        }

        // Paraphrase-invariant order check:
        //   (a) unit-normalized direction backstep along the process axis, AND
        //   (b) pairwise adjacent swap gain (detects swap(0,1), swap(1,2), swap(2,3) even when
        //       MovingFrame shifts the origin at step 0!).
        let mut backstep = vec![0.0_f64; n];
        let mut pair_swap = vec![0.0_f64; n];
        for k in 0..n {
            if k > 0
                && known_counts[k] > 0
                && known_counts[k - 1] > 0
                && norm3(states[k]) > 1e-6
                && norm3(states[k - 1]) > 1e-6
            {
                let p_prev = dot3(unit3(states[k - 1]), self.axis);
                let p_curr = dot3(unit3(states[k]), self.axis);
                let drop = (p_prev - p_curr - 0.16).max(0.);
                backstep[k] = backstep[k].max(drop);
                backstep[k - 1] = backstep[k - 1].max(drop);
            }
            if k + 1 < n.min(4) {
                let d_ab_v = sub3(states[k], self.ref_phases[class][k + 1]);
                let d_ba_v = sub3(states[k + 1], self.ref_phases[class][k]);
                let d_ab = dot3(d_ab_v, d_ab_v).sqrt();
                let d_ba = dot3(d_ba_v, d_ba_v).sqrt();
                // Require genuine mutual crossover (both steps closer to the other's anchor!)
                // so a single noisy paraphrase step never triggers a false swap alarm.
                let phase_gain = if d_ab + 0.05 < phase_dev[k] && d_ba + 0.05 < phase_dev[k + 1] {
                    let own_phase = phase_dev[k] + phase_dev[k + 1];
                    let swp_phase = d_ab + d_ba;
                    ((own_phase - swp_phase) / (own_phase + 0.25)).max(0.)
                } else {
                    0.
                };

                let r_ab = room_profile_sim(&step_rooms[k], &self.ref_rooms[class][k + 1], window);
                let r_ba = room_profile_sim(&step_rooms[k + 1], &self.ref_rooms[class][k], window);
                let v_ab = resonance(step_vecs[k], self.ref_vecs[class][k + 1]);
                let v_ba = resonance(step_vecs[k + 1], self.ref_vecs[class][k]);
                let sim_ab = 0.65 * r_ab + 0.35 * v_ab;
                let sim_ba = 0.65 * r_ba + 0.35 * v_ba;
                let mem_gain = if sim_ab > slot_align[k] + 0.04 && sim_ba > slot_align[k + 1] + 0.04
                {
                    let own_mem = slot_align[k] + slot_align[k + 1];
                    let swp_mem = sim_ab + sim_ba;
                    ((swp_mem - own_mem) / (swp_mem + 0.15)).max(0.)
                } else {
                    0.
                };

                let gain = phase_gain.max(mem_gain);
                if gain > 0.20 {
                    pair_swap[k] = pair_swap[k].max(gain);
                    pair_swap[k + 1] = pair_swap[k + 1].max(gain);
                }
            }
        }

        // Orthogonal detectors (using max instead of summing noises preserves SNR on clean paraphrases!):
        //   - bezier_spike: MovingFrame Bezier peak
        //   - dual_iso[k]: geometric mean of chain-internal Organ-1 isolation AND class-domain drop
        //     (fires strongly on cross-domain intruders even if start/end phase coordinates collide!)
        //   - semantic_spike[k]: combines dual_iso, phase-uncertainty-gated isolation, & unseen-token novelty
        //   - order_spike[k]: pairwise adjacent swap gain + unit-normalized axis backstep
        let mut loc_costs = vec![0.; n];
        let mut peak_per_step = vec![0.; n];
        for k in 0..n {
            let other_dom = domain_align
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, &v)| v)
                .sum::<f64>()
                / (n - 1) as f64;
            let rel_domain_drop = if other_dom >= 0.09 {
                ((other_dom - domain_align[k]) / (other_dom + 0.12)).max(0.)
            } else {
                0.
            };
            let other_slot = slot_align
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, &v)| v)
                .sum::<f64>()
                / (n - 1) as f64;
            let rel_slot_drop = if other_slot >= 0.09 {
                ((other_slot - slot_align[k]) / (other_slot + 0.11)).max(0.)
            } else {
                0.
            };
            let other_phase = phase_dev
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, &v)| v)
                .sum::<f64>()
                / (n - 1) as f64;
            let phase_spike = (phase_dev[k] - other_phase).max(0.);
            let bezier_k = if base_trace.step == k + 1 {
                base_trace.peak
            } else {
                0.
            };
            let dir_dev = if known_counts[k] == 0
                || norm3(states[k]) <= 1e-6
                || norm3(self.ref_phases[class][k]) <= 1e-6
            {
                1.0
            } else {
                (1.0 - dot3(unit3(states[k]), unit3(self.ref_phases[class][k]))).clamp(0., 2.)
            };
            let blindness = (1.0 - known_ratios[k]).powi(2);
            let unseen_novelty = if unseen_has_content[k] && !unseen_rooms[k].is_empty() {
                let mut best_chain_r = 0.0_f64;
                for j in 0..n {
                    if j != k {
                        best_chain_r = best_chain_r
                            .max(room_profile_sim(&unseen_rooms[k], &step_rooms[j], window));
                    }
                }
                let mut best_ref_r = 0.0_f64;
                for m in 0..4 {
                    best_ref_r = best_ref_r
                        .max(room_profile_sim(&unseen_rooms[k], &self.ref_rooms[class][m], window));
                }
                let max_u_sim = best_chain_r.max(best_ref_r);
                let other_coh: f64 = coh
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != k)
                    .map(|(_, &v)| v)
                    .sum::<f64>()
                    / (n - 1) as f64;
                if other_coh >= 0.05 {
                    ((other_coh - max_u_sim) / (other_coh + 0.08)).max(0.) * blindness
                } else {
                    0.
                }
            } else {
                0.
            };
            // Dual Organ-1 isolation: fires when step k is isolated from BOTH the other 3 steps
            // in the chain AND all 4 reference steps of the matched process class.
            // Disambiguate shared-3D endpoint collisions by checking whether step k's known
            // EventEncoder bigrams belong to the matched class `class` itself (clean confirmation)
            // vs a foreign curriculum class (cross-process intrusion!).
            let step_atoms = atoms(text[k]);
            let own_class_hits = step_atoms
                .iter()
                .filter(|w| self.ref_atoms[class].contains(*w))
                .count();
            let own_slot_hits = if k < 4 {
                step_atoms
                    .iter()
                    .filter(|w| self.ref_slot_atoms[class][k].contains(*w))
                    .count()
            } else {
                0
            };
            let foreign_class_hits = step_atoms
                .iter()
                .filter(|w| {
                    !self.ref_atoms[class].contains(*w)
                        && self.ref_atoms.iter().any(|ra| ra.contains(*w))
                })
                .count();
            let raw_dual_iso = (rel_iso[k] * rel_domain_drop).sqrt();
            // Only attenuate Organ-1 dual isolation when BOTH the whole Bezier trajectory fits
            // the distilled core tightly (very small curve error & closure) AND step k matches
            // THIS slot's own phase anchor bigrams; boost when foreign-class bigrams dominate.
            let dual_iso = if base_trace.error <= 0.10
                && base_trace.closure <= 0.08
                && own_slot_hits >= 1
                && (own_class_hits >= 2 || known_ratios[k] >= 0.45)
                && foreign_class_hits == 0
                && dir_dev < 0.10
            {
                0.72 * raw_dual_iso
            } else if foreign_class_hits > own_class_hits && raw_dual_iso >= 0.20 {
                1.15 * raw_dual_iso
            } else {
                raw_dual_iso
            };
            let phase_uncert = if known_counts[k] == 0 {
                1.0
            } else {
                (dir_dev / 0.22).max(0.85 * blindness).clamp(0.18, 1.0)
            };
            let raw_sem = (0.60 * rel_iso[k] + 0.45 * rel_domain_drop)
                .max(0.90 * rel_iso[k])
                .max(if known_counts[k] == 0 || blindness >= 0.55 {
                    0.50 * rel_iso[k] + 0.55 * rel_slot_drop
                } else {
                    0.
                });
            let semantic_spike = (phase_uncert * raw_sem)
                .max(dual_iso)
                .max(0.95 * unseen_novelty);
            let real_slot_swap = if slot_align[k] < 0.25 {
                slot_swap[k] * phase_uncert
            } else {
                0.
            };
            let order_spike = (1.10 * real_slot_swap)
                .max(1.20 * backstep[k])
                .max(1.05 * pair_swap[k]);
            peak_per_step[k] = bezier_k.max(semantic_spike).max(order_spike);
            // Rich localization score combines Bezier detour, dual Organ-1 isolation, phase spike,
            // unseen-token hippocampal novelty, and pairwise swap gain.
            let bezier_loc_w = if base_trace.error > self.error_threshold {
                1.25
            } else {
                0.75
            };
            loc_costs[k] = 0.40 * phase_dev[k]
                + 0.45 * phase_spike
                + 0.85 * dual_iso
                + 0.70 * phase_uncert * rel_iso[k]
                + 0.65 * phase_uncert * rel_slot_drop
                + 0.90 * unseen_novelty
                + 0.85 * pair_swap[k]
                + bezier_loc_w * bezier_k;
        }

        let (best_k, _) = loc_costs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
        let peak_joint = peak_per_step
            .iter()
            .copied()
            .fold(base_trace.peak, f64::max);

        Some(Trace {
            error: base_trace.error,
            closure: base_trace.closure,
            step: best_k + 1,
            peak: peak_joint,
        })
    }

    pub fn judge(&self, text: &[&str]) -> Option<(bool, Trace)> {
        let trace = self.evaluate_trace(text)?;
        let valid = trace.peak <= self.peak_threshold
            && trace.error <= self.error_threshold
            && trace.closure <= 0.65;
        Some((valid, trace))
    }
}

pub(super) fn gradient_error() -> f64 {
    let mut m = EventEncoder::default();
    let text = "河面凝成薄冰";
    let target = [0.2, -0.1, 0.7];
    m.fit(&[(text, [0.1, 0.6, -0.1])]);
    let ts = atoms(text);
    let (_, g) = m.gradient(&ts, target);
    let mut max = 0.0_f64;
    for word in &ts {
        for (i, &a) in g.iter().enumerate() {
            let (mut p, mut n) = (m.clone(), m.clone());
            p.0.get_mut(word).unwrap()[i] += 1e-6;
            n.0.get_mut(word).unwrap()[i] -= 1e-6;
            let d = (p.gradient(&ts, target).0 - n.gradient(&ts, target).0) / 2e-6;
            max = max.max((a - d).abs());
        }
    }
    let mut h = MergeHead::new();
    let inputs: Keys = std::array::from_fn(|i| [0.2 * i as f64, -0.3, 0.08]);
    let objective = |s: f64| s.max(0.) + (-s.abs()).exp().ln_1p();
    let ds = 1. / (1. + (-h.score(&inputs, MERGE_CELLS)).exp());
    for i in 0..MERGE_CELLS {
        let grad = h.cells[i].gradient(&inputs, ds);
        for (j, g) in grad.params().enumerate() {
            *h.cells[i].params_mut().nth(j).unwrap() += 1e-6;
            let plus = objective(h.score(&inputs, MERGE_CELLS));
            *h.cells[i].params_mut().nth(j).unwrap() -= 2e-6;
            let minus = objective(h.score(&inputs, MERGE_CELLS));
            *h.cells[i].params_mut().nth(j).unwrap() += 1e-6;
            max = max.max((g - (plus - minus) / 2e-6).abs());
        }
    }
    max
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::school_grade4::audit::MemoryPrefix;
    use crate::school_grade5::exam;

    #[test]
    fn independent_actor_and_outcome_tracks_reuse_frozen_curves() {
        let affect = PureSensoryOrgan3::new();
        let n = Narrative::teach(&affect);
        let story = "小张耐心修补。小陈站着旁观。小张动手完成。她修好送回。";
        let sealed = n.bits();
        let a = n.bundle(story, "小张耐心修补");
        let b = n.bundle(story, "小陈耐心修补");
        assert_ne!(a.tracks[0], a.tracks[1]);
        assert_eq!(a.tracks[2], b.tracks[2]);
        assert!(n.features(story, "小张耐心修补").is_some());
        assert_eq!(n.bits(), sealed);
    }

    #[test]
    fn open_text_projection_has_exact_gradient() {
        assert!(gradient_error() < 1e-7);
    }

    #[test]
    fn curriculum_has_zero_overlap_with_sealed_exam() {
        let tagger = Jieba::new();
        let extract_names = |text: &str| -> BTreeSet<String> {
            let mut out = BTreeSet::new();
            for s in text.split(['。', '！', '？', '；', '，', '、']) {
                let s = s.trim();
                if s.is_empty() {
                    continue;
                }
                let tags = tagger.tag(s, true);
                for t in &tags {
                    if t.tag.starts_with("nr")
                        && (2..=3).contains(&t.word.chars().count())
                        && t.word.chars().all(is_cjk)
                    {
                        out.insert(t.word.to_owned());
                    }
                }
                if let Some(a) = initial_actor(&tags) {
                    if !pronoun(a) && (2..=3).contains(&a.chars().count()) && a.chars().all(is_cjk)
                    {
                        out.insert(a.to_owned());
                    }
                }
            }
            out
        };
        let split_clauses = |text: &str| -> BTreeSet<String> {
            text.split(['。', '！', '？', '；', '，', '、'])
                .map(str::trim)
                .filter(|s| s.chars().count() >= 4)
                .map(str::to_owned)
                .collect()
        };

        // 1. Sealed exam reading names & clauses
        let mut exam_names = BTreeSet::new();
        let mut exam_clauses = BTreeSet::new();
        for &(story, yes, no) in exam::READING {
            for t in [story, yes, no] {
                exam_clauses.extend(split_clauses(t));
            }
            for q in [yes, no] {
                let tags = tagger.tag(q, true);
                if let Some(a) = initial_actor(&tags) {
                    if !pronoun(a) && (2..=3).contains(&a.chars().count()) {
                        exam_names.insert(a.to_owned());
                    }
                }
            }
            exam_names.extend(extract_names(story));
        }

        // Collect curriculum reading names & clauses
        let mut curr_names = BTreeSet::new();
        let mut curr_clauses = BTreeSet::new();
        for &(e, _) in EVENTS {
            curr_clauses.extend(split_clauses(e));
        }
        for &(story, subj, _) in STORIES {
            curr_names.insert(subj.to_owned());
            curr_names.extend(extract_names(story));
            curr_clauses.extend(split_clauses(story));
        }
        for &(yes, no) in QUERIES {
            curr_clauses.extend(split_clauses(yes));
            curr_clauses.extend(split_clauses(no));
        }
        for &(story, subj, _, yes, no) in NARRATIVE_DEV {
            curr_names.insert(subj.to_owned());
            curr_names.extend(extract_names(story));
            curr_clauses.extend(split_clauses(story));
            curr_clauses.extend(split_clauses(yes));
            curr_clauses.extend(split_clauses(no));
        }
        for &(story, subj, _) in NARRATIVE_PROPOSALS {
            curr_names.insert(subj.to_owned());
            curr_names.extend(extract_names(story));
            curr_clauses.extend(split_clauses(story));
        }

        let name_overlap: Vec<_> = exam_names.intersection(&curr_names).cloned().collect();
        assert!(
            name_overlap.is_empty(),
            "curriculum shares actor names with sealed exam::READING: {name_overlap:?}"
        );
        let clause_overlap: Vec<_> = exam_clauses.intersection(&curr_clauses).cloned().collect();
        assert!(
            clause_overlap.is_empty(),
            "curriculum shares clauses with sealed exam::READING: {clause_overlap:?}"
        );

        // 2. Sealed exam process steps vs curriculum process steps
        let mut exam_steps = BTreeSet::new();
        for &(clean, _, corrupt) in exam::PROCESS {
            for s in clean {
                exam_steps.insert(s);
            }
            exam_steps.insert(corrupt);
        }
        let mut curr_steps = BTreeSet::new();
        for &(phases, _) in PROCESS {
            curr_steps.extend(phases);
        }
        for seq in PROCESS_PROPOSALS {
            curr_steps.extend(*seq);
        }
        for seq in PROCESS_DEV {
            curr_steps.extend(*seq);
        }
        let step_overlap: Vec<_> = exam_steps.intersection(&curr_steps).copied().collect();
        assert!(
            step_overlap.is_empty(),
            "curriculum shares process steps with sealed exam::PROCESS: {step_overlap:?}"
        );
    }

    #[test]
    fn narrative_intra_sentence_turn_and_time_focus_separation() {
        let affect = PureSensoryOrgan3::new();
        let n = Narrative::teach(&affect);
        let story = "小方起初不肯帮忙，后来明白过来，便点头同意并主动动手完成。";
        let (k_init, _, _) = n.features(story, "小方起初不肯帮忙").unwrap();
        let (k_final, _, _) = n.features(story, "小方后来同意帮忙").unwrap();
        let (k_every, _, _) = n.features(story, "小方始终反对帮忙").unwrap();

        // Time focus gates must be cleanly separated: keys[5] = [every, initial_focus, final_focus]
        assert_eq!(k_init[5], [0.0, 1.0, 0.0]);
        assert_eq!(k_final[5], [0.0, 0.0, 1.0]);
        assert_eq!(k_every[5], [1.0, 0.0, 0.0]);

        // Intra-sentence turn must preserve negative initial attitude and positive final attitude.
        let b = n.bundle(story, "小方后来同意帮忙");
        let start_att = b.tracks[0][0][0];
        let end_att = b.tracks[0].last().unwrap()[0];
        assert!(
            start_att < 0.0 && end_att > 0.0,
            "intra-sentence turn was averaged out: start={start_att:.3}, end={end_att:.3}"
        );
        // Focused attitude keys[6][0] should be positive for both true initial & true final queries,
        // and negative for false 'always opposed' query.
        assert!(k_init[6][0] > 0.0, "initial focus failed: {:?}", k_init[6]);
        assert!(k_final[6][0] > 0.0, "final focus failed: {:?}", k_final[6]);
        assert!(k_every[6][0] < 0.0, "every focus failed: {:?}", k_every[6]);

        assert!(n.judge(story, "小方后来同意帮忙").0);
        assert!(!n.judge(story, "小方始终反对帮忙").0);
    }

    #[test]
    fn process_open_organ1_projection_detects_first_and_last_step_corruption() {
        let mut memory = TextbookMemoryOrgan1::new(0x51b0);
        for line in [
            "暖水表面受热蒸发变成水蒸气，水蒸气上升遇冷凝结成云滴，水滴合并降落回地面形成雨水。",
            "河水蒸发后水蒸气升上高空，遇冷凝结成小水滴，云滴合并降落地面。",
            "将花种播入湿土，种子吸水萌芽，新芽长出嫩绿叶片，幼苗生长逐渐开花结果。",
            "把种子埋进湿润泥土里，吸水发芽长出叶片，最后开花。",
            "陶瓷工人揉好陶泥，拉坯成形，放进窑炉高温烧制，冷却取出精美瓷器。",
            "把陶泥揉匀后拉坯做成器形，入窑高温烧制，冷却后取出瓷器。",
            "电池导线开关和小灯泡连成闭合电路，合上开关电流通过灯丝发光。",
            "金属一端接触热水，热量沿金属传递扩散到另一端使其升温。",
            "把纸浆搅匀铺在滤网上，用木板压出水分，晾干揭下成纸。",
            "揉好面粉擀开切条，生面条放入开水煮熟，沥干盛进碗中。",
            "池中藻类依靠光照生长，小虾摄食藻类，小鱼捕食小虾，水鸟取食小鱼。",
        ] {
            memory.store_lesson_line(line);
        }
        let prefix = MemoryPrefix::capture(&memory);
        let proc = Process::teach(&memory);
        let sealed = proc.bits();

        // Novel unseen-domain words (陶泥/拉坯/窑炉/瓷器 vs 电池/开关) are outside EventEncoder!
        let clean = [
            "工人揉好湿润陶泥",
            "转动转盘拉坯成形",
            "坯体放进窑炉烧制",
            "冷却后取出光滑瓷器",
        ];
        let mut bad_first = clean;
        bad_first[0] = "合上开关电流通过灯丝发光";
        let mut bad_last = clean;
        bad_last[3] = "合上开关电流通过灯丝发光";

        let (_, t_clean) = proc.judge(&clean).unwrap();
        let (ok_first, t_first) = proc.judge(&bad_first).unwrap();
        let (ok_last, t_last) = proc.judge(&bad_last).unwrap();

        assert!(
            t_first.peak > t_clean.peak + 0.15,
            "Organ 1 projection must break first-step unknown-word collision: clean={t_clean:?} first={t_first:?}"
        );
        assert!(
            t_last.peak > t_clean.peak + 0.15,
            "Organ 1 projection must break last-step unknown-word collision: clean={t_clean:?} last={t_last:?}"
        );
        assert!(!ok_first && t_first.step == 1, "expected step 1: {t_first:?}");
        assert!(!ok_last && t_last.step == 4, "expected step 4: {t_last:?}");
        assert_eq!(proc.bits(), sealed);
        assert!(
            prefix.verify(&memory).is_ok(),
            "read-only Organ 1 memory must have 0 bits flipped"
        );
    }

    #[test]
    fn narrative_merge_head_growth_freezes_earlier_cells() {
        assert!(gradient_error() < 1e-7);
        let mut head = MergeHead::new();
        let lessons: Vec<(Keys, f64)> = vec![
            (std::array::from_fn(|i| [0.8, 0.2 * i as f64, 0.5]), 1.0),
            (std::array::from_fn(|i| [-0.8, -0.1 * i as f64, -0.5]), -1.0),
            (std::array::from_fn(|i| [0.3, -0.4, 0.2 * i as f64]), 1.0),
            (std::array::from_fn(|i| [-0.3, 0.4, -0.2 * i as f64]), -1.0),
        ];
        head.learn(&lessons, 0);
        let snap0 = head.cell_bits(0);
        head.learn(&lessons, 1);
        assert_eq!(head.cell_bits(0), snap0, "cell 0 drifted when learning cell 1");
        let snap1 = head.cell_bits(1);
        head.learn(&lessons, 2);
        assert_eq!(head.cell_bits(0), snap0, "cell 0 drifted when learning cell 2");
        assert_eq!(head.cell_bits(1), snap1, "cell 1 drifted when learning cell 2");
        assert_eq!(head.active, 3);
    }
}
