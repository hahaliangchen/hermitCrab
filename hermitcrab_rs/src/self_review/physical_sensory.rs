//! Read-only physical sensory organ (PHYS-02):
//! - Splits static property cues from directional action/state-change verbs.
//! - Distinguishes actor vs patient roles (把/被/SVO/objectless patient-change)
//!   and blocks contrast-connector leakage (e.g. "黑暗走向光明").
//! - Enforces the Active-Source-Pole Law with corpus-attested neutral patients,
//!   strict IEEE-754 antisymmetry, and zero audit blacklist inside observe().

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};
use rayon::prelude::*;

use super::homework::Triple;
use crate::school_grade1::is_cjk;

pub(crate) type Sense = [f64; 4];
pub(crate) const AXES: [&str; 4] = ["冷热势", "水湿势", "光源势", "施力轻重势"];

/// Post-learning blind audit table ONLY — never referenced inside `observe()`.
const NEUTRAL_AUDIT_WORDS: [&str; 32] = [
    "琼玛",
    "菲索拉",
    "格涅鲁",
    "阿法克",
    "贝塔",
    "伽马",
    "德尔塔",
    "旃犀",
    "三角形",
    "周长",
    "小数点",
    "分母",
    "方程",
    "书包",
    "铅笔",
    "课桌",
    "教室",
    "城市",
    "数字",
    "问题",
    "答案",
    "句子",
    "文章",
    "故事",
    "朋友",
    "学生",
    "老师",
    "学校",
    "方法",
    "企业",
    "计划",
    "单位",
];

/// Static property cues (adjectives / stative predicates): zero entity nouns.
const PROP_HOT: &[&str] = &[
    "炎热", "炽热", "炙热", "滚烫", "发烫", "发热", "灼热", "温暖", "暖和",
];
const PROP_COLD: &[&str] = &["寒冷", "冰冷", "冰凉", "严寒", "刺骨", "凉爽"];
const PROP_WET: &[&str] = &[
    "潮湿", "湿润", "湿漉", "湿透", "滴水", "渗水", "积水", "降雨", "下雨",
];
const PROP_DRY: &[&str] = &["干燥", "干爽", "干涸"];
const PROP_BRIGHT: &[&str] = &[
    "明亮", "耀眼", "刺眼", "闪亮", "闪烁", "发光", "光芒", "灿烂", "光亮", "透亮",
];
const PROP_DARK: &[&str] = &[
    "黑暗", "昏暗", "阴暗", "漆黑", "幽暗", "暗淡", "背光", "无光",
];
const PROP_FORCE: &[&str] = &["刮风", "劲吹", "呼啸", "席卷", "猛烈", "强劲"];
const PROP_GENTLE: &[&str] = &[
    "轻盈", "轻巧", "轻柔", "飘落", "飘荡", "飘浮", "飘洒", "飞舞", "散落", "撒落", "掉落", "坠落",
    "摇曳", "随风",
];

#[derive(Clone, Copy)]
struct ActionCue {
    word: &'static str,
    actor: Sense,
    patient: Sense,
    patient_change: bool,
}

/// Directional action / state-change verb cues: strictly separate actor vs patient poles.
const ACTION_CUES: &[ActionCue] = &[
    // Axis 0: 冷热势
    ActionCue {
        word: "融化",
        actor: [1., 0., 0., 0.],
        patient: [-1., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "熔化",
        actor: [1., 0., 0., 0.],
        patient: [-1., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "燃烧",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "灼烧",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "炙烤",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "烘烤",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "加热",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "升温",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "沸腾",
        actor: [1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "结冰",
        actor: [-1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "冻结",
        actor: [-1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "制冷",
        actor: [-1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "降温",
        actor: [-1., 0., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "冰冻",
        actor: [-1., 0., 0., 0.],
        patient: [-1., 0., 0., 0.],
        patient_change: true,
    },
    // Axis 1: 水湿势
    ActionCue {
        word: "淋湿",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "打湿",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "浸湿",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "濡湿",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "浸透",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "淋透",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "滋润",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "洒水",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "浇水",
        actor: [0., 1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "晒干",
        actor: [0., -1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "烘干",
        actor: [0., -1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "烤干",
        actor: [0., -1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "吹干",
        actor: [0., -1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "晾干",
        actor: [0., -1., 0., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "脱水",
        actor: [0., -1., 0., 0.],
        patient: [0., 1., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "蒸发",
        actor: [0., -1., 0., 0.],
        patient: [0., 1., 0., 0.],
        patient_change: true,
    },
    // Axis 2: 光源势
    ActionCue {
        word: "照亮",
        actor: [0., 0., 1., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "照耀",
        actor: [0., 0., 1., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "照射",
        actor: [0., 0., 1., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "直射",
        actor: [0., 0., 1., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "反光",
        actor: [0., 0., 1., 0.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    // Axis 3: 施力轻重势
    ActionCue {
        word: "吹拂",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., -1.],
        patient_change: false,
    },
    ActionCue {
        word: "吹动",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., -1.],
        patient_change: false,
    },
    ActionCue {
        word: "冲击",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "冲刷",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "推动",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "吹散",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., -1.],
        patient_change: true,
    },
    ActionCue {
        word: "吹落",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., -1.],
        patient_change: true,
    },
    ActionCue {
        word: "吹走",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., -1.],
        patient_change: true,
    },
    ActionCue {
        word: "吹起",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., -1.],
        patient_change: false,
    },
    ActionCue {
        word: "刮起",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
    ActionCue {
        word: "吹倒",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "吹翻",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: true,
    },
    ActionCue {
        word: "掀起",
        actor: [0., 0., 0., 1.],
        patient: [0., 0., 0., 0.],
        patient_change: false,
    },
];

fn is_contrast_barrier(word: &str) -> bool {
    matches!(
        word,
        "走向"
            | "驱散"
            | "变成"
            | "代替"
            | "告别"
            | "迎来"
            | "脱离"
            | "取代"
            | "转为"
            | "化作"
            | "带来"
            | "变为"
            | "远离"
            | "驱走"
            | "打破"
            | "冲破"
            | "划破"
            | "照破"
            | "战胜"
            | "超过"
            | "与"
            | "和"
            | "对比"
            | "相反"
            | "但是"
            | "却"
            | "而"
    )
}

fn has_any_sensory_word(clause: &str) -> bool {
    [
        PROP_HOT,
        PROP_COLD,
        PROP_WET,
        PROP_DRY,
        PROP_BRIGHT,
        PROP_DARK,
        PROP_FORCE,
        PROP_GENTLE,
    ]
    .into_iter()
    .flatten()
    .any(|w| clause.contains(w))
        || ACTION_CUES.iter().any(|c| clause.contains(c.word))
}

fn property_polarity(word: &str) -> Sense {
    let axes: [(&[&str], &[&str]); 4] = [
        (PROP_HOT, PROP_COLD),
        (PROP_WET, PROP_DRY),
        (PROP_BRIGHT, PROP_DARK),
        (PROP_FORCE, PROP_GENTLE),
    ];
    std::array::from_fn(|axis| {
        if axes[axis].0.contains(&word) {
            1.
        } else if axes[axis].1.contains(&word) {
            -1.
        } else {
            0.
        }
    })
}

fn action_cue(word: &str) -> Option<ActionCue> {
    ACTION_CUES.iter().copied().find(|c| c.word == word)
}

fn is_target_noun(t: &Tag<'_>) -> bool {
    t.tag.starts_with('n')
        && t.word.chars().all(is_cjk)
        && t.word.chars().count() >= 2
}

#[derive(Default)]
struct Votes {
    // One strongest observation per record and axis; tied opposing readings cancel.
    axes: [BTreeMap<usize, (usize, f64, f64)>; 4],
}

#[derive(Default)]
pub(crate) struct PhysicalSensoryOrgan {
    profiles: BTreeMap<String, Sense>,
    verbs: BTreeMap<String, Sense>,
    attested_words: BTreeSet<String>,
}

fn dot(x: Sense, y: Sense) -> f64 {
    x.into_iter().zip(y).map(|(a, b)| a * b).sum()
}

fn difference(a: Sense, b: Sense) -> Sense {
    std::array::from_fn(|i| a[i] - b[i])
}

fn loss_gradient(w: Sense, x: Sense) -> (f64, Sense) {
    let miss = (1.0 - dot(w, x)).max(0.0);
    (0.5 * miss * miss, x.map(|v| -miss * v))
}

pub(super) fn gradient_error() -> f64 {
    let x = [0.23, -0.41, 0.78, -0.32];
    [[0.3, -0.2, 0.1, 0.4], [1., -1., 1., -1.]]
        .into_iter()
        .flat_map(|w| {
            (0..4).map(move |i| {
                let (_, g) = loss_gradient(w, x);
                let (mut a, mut b) = (w, w);
                a[i] += 1e-6;
                b[i] -= 1e-6;
                let err = ((loss_gradient(a, x).0 - loss_gradient(b, x).0) / 2e-6 - g[i]).abs();
                if err.is_finite() {
                    err
                } else {
                    f64::INFINITY
                }
            })
        })
        .fold(0.0, f64::max)
}

fn negator(word: &str) -> bool {
    matches!(word, "不" | "没" | "没有" | "未" | "并不" | "不是" | "并非")
}

/// Record directional votes from a single clause into `out`.
fn collect_clause_votes(clause: &str, tagger: &Jieba, out: &mut Vec<(String, usize, f64)>) {
    let tags = tagger.tag(clause, false);
    let mut emit = |noun: &str, sense: Sense, weight: f64| {
        for (axis, p) in sense.into_iter().enumerate() {
            if p != 0.0 {
                out.push((noun.to_owned(), axis, p * weight));
            }
        }
    };

    let mut i = 0usize;
    while i < tags.len() {
        let tag = &tags[i];
        let mut span_end = i;
        let mut combined_buf = String::new();
        let mut word: &str = tag.word;

        // Structural 1+1 CJK merge when Jieba splits a 2-char cue (e.g. "吹" + "落" -> "吹落").
        if tag.word.chars().count() == 1
            && tag.word.chars().all(is_cjk)
            && tags.get(i + 1).is_some_and(|n| {
                n.word.chars().count() == 1 && n.word.chars().all(is_cjk)
            })
        {
            combined_buf.push_str(tag.word);
            combined_buf.push_str(tags[i + 1].word);
            if action_cue(&combined_buf).is_some()
                || property_polarity(&combined_buf).iter().any(|&v| v != 0.0)
            {
                word = combined_buf.as_str();
                span_end = i + 1;
            }
        }

        let char_len = word.chars().count();
        if !(2..=4).contains(&char_len) || !word.chars().all(is_cjk) {
            i += 1;
            continue;
        }
        let sign = if tags[i.saturating_sub(2)..i].iter().any(|t| negator(t.word)) {
            -1.0
        } else {
            1.0
        };

        // Case 1: Static PropertyCue — direct modifier neighborhood (distance <= 2),
        // strictly blocked by contrast/transition barriers.
        let prop = property_polarity(word);
        if prop.iter().any(|&v| v != 0.0) {
            let signed = prop.map(|v| sign * v);
            for dist in 1..=2usize {
                let Some(idx) = i.checked_sub(dist) else {
                    break;
                };
                let t = &tags[idx];
                if is_contrast_barrier(t.word)
                    || property_polarity(t.word).iter().any(|&v| v != 0.0)
                {
                    break;
                }
                if is_target_noun(t) {
                    emit(t.word, signed, 1.0 / dist as f64);
                    break;
                }
            }
            for dist in 1..=2usize {
                let Some(t) = tags.get(span_end + dist) else {
                    break;
                };
                if is_contrast_barrier(t.word)
                    || property_polarity(t.word).iter().any(|&v| v != 0.0)
                {
                    break;
                }
                if is_target_noun(t) {
                    emit(t.word, signed, 1.0 / dist as f64);
                    break;
                }
            }
            i = span_end + 1;
            continue;
        }

        // Case 2: Directional ActionCue — syntactic actor vs patient separation.
        let Some(cue) = action_cue(word) else {
            i += 1;
            continue;
        };
        let actor_s = cue.actor.map(|v| sign * v);
        let patient_s = cue.patient.map(|v| sign * v);

        // Find nearest 把 / 被 to the left within 5 tokens.
        let left_window_start = i.saturating_sub(5);
        let voice_pos = tags[left_window_start..i]
            .iter()
            .rposition(|t| matches!(t.word, "把" | "被"))
            .map(|rel| left_window_start + rel);

        let mut actor_noun: Option<&str> = None;
        let mut patient_noun: Option<&str> = None;

        if let Some(p_idx) = voice_pos {
            let marker = tags[p_idx].word;
            let pre_noun = tags[p_idx.saturating_sub(3)..p_idx]
                .iter()
                .rev()
                .take_while(|t| !is_contrast_barrier(t.word))
                .find(|t| is_target_noun(t))
                .map(|t| t.word);
            let mid_noun = tags[p_idx + 1..i]
                .iter()
                .rev()
                .take_while(|t| !is_contrast_barrier(t.word))
                .find(|t| is_target_noun(t))
                .map(|t| t.word);
            if marker == "把" {
                actor_noun = pre_noun;
                patient_noun = mid_noun;
            } else {
                // 被: [patient?] 被 [actor] V ([的] [patient?])
                actor_noun = mid_noun;
                patient_noun = pre_noun.or_else(|| {
                    if tags.get(span_end + 1).is_some_and(|t| t.word == "的") {
                        tags.get(span_end + 2)
                            .filter(|t| is_target_noun(t))
                            .map(|t| t.word)
                    } else {
                        None
                    }
                });
            }
        } else {
            let left_noun = tags[i.saturating_sub(3)..i]
                .iter()
                .rev()
                .take_while(|t| !is_contrast_barrier(t.word))
                .find(|t| is_target_noun(t))
                .map(|t| t.word);

            // Relative clause head: "融化的冰雪" / "冰块融化的过程" / "阳光照射的地方"
            if tags.get(span_end + 1).is_some_and(|t| t.word == "的") {
                let head_noun = tags
                    .get(span_end + 2)
                    .filter(|t| is_target_noun(t))
                    .map(|t| t.word);
                if cue.patient_change {
                    if let Some(l) = left_noun {
                        patient_noun = Some(l);
                    } else {
                        patient_noun = head_noun;
                    }
                } else {
                    actor_noun = left_noun;
                    patient_noun = head_noun;
                }
            } else {
                // Look for direct object to the right (skipping aspect/prep/numeral/modifier tags).
                let mut right_noun: Option<&str> = None;
                for dist in 1..=3usize {
                    let Some(t) = tags.get(span_end + dist) else {
                        break;
                    };
                    if is_contrast_barrier(t.word) || t.word == "的" {
                        break;
                    }
                    if is_target_noun(t) {
                        right_noun = Some(t.word);
                        break;
                    }
                    if !matches!(
                        t.tag,
                        "ul" | "uz" | "ug" | "p" | "m" | "q" | "mq" | "a" | "d"
                    ) {
                        break;
                    }
                }
                if let Some(obj) = right_noun {
                    // Transitive active clause: N1 + V + N2
                    actor_noun = left_noun;
                    patient_noun = Some(obj);
                } else if cue.patient_change {
                    // Objectless patient-change clause: e.g. "冰雪融化" / "水分蒸发" / "树叶吹落了"
                    patient_noun = left_noun;
                } else {
                    // Intransitive active source verb: e.g. "火焰燃烧" / "阳光照射"
                    actor_noun = left_noun;
                }
            }
        }

        if let Some(a) = actor_noun {
            emit(a, actor_s, 1.0);
        }
        if let Some(b) = patient_noun {
            emit(b, patient_s, 1.0);
        }
        i = span_end + 1;
    }
}

impl PhysicalSensoryOrgan {
    pub(crate) fn observe<'a>(docs: impl IntoIterator<Item = (usize, usize, &'a str)>) -> Self {
        let docs: Vec<(usize, usize, &'a str)> = docs.into_iter().collect();
        let tagger = Jieba::new();

        // Parallel read-only scan over all docs:
        // 1) collect CJK word tokens per doc for `attested_words` + exact `doc_freq`;
        // 2) extract directional sensory votes from clauses containing sensory cues.
        type DocObs = (usize, usize, Vec<String>, Vec<(String, usize, f64)>);
        let per_doc: Vec<DocObs> = docs
            .par_iter()
            .map(|&(source, group, text)| {
                let mut words_set = BTreeSet::<String>::new();
                for tok in tagger.cut(text, false) {
                    let len = tok.chars().count();
                    if (2..=6).contains(&len) && tok.chars().all(is_cjk) {
                        words_set.insert(tok.to_owned());
                    }
                }
                let mut clause_votes = Vec::new();
                if has_any_sensory_word(text) {
                    for clause in text.split([
                        '。', '！', '？', '，', '；', '：', '\n', ',', '.', ';', '!', '?',
                    ]) {
                        let clause = clause.trim();
                        if clause.chars().count() < 4 || !has_any_sensory_word(clause) {
                            continue;
                        }
                        collect_clause_votes(clause, &tagger, &mut clause_votes);
                    }
                }
                (source, group, words_set.into_iter().collect(), clause_votes)
            })
            .collect();

        // Deterministic sequential fold.
        let mut all_groups = BTreeSet::<usize>::new();
        let mut doc_freq = BTreeMap::<String, BTreeSet<usize>>::new();
        let mut evidence = BTreeMap::<String, Votes>::new();
        let mut axis_groups: [BTreeSet<usize>; 4] = std::array::from_fn(|_| BTreeSet::new());

        for (source, group, words, clause_votes) in per_doc {
            all_groups.insert(group);
            for w in words {
                doc_freq.entry(w).or_default().insert(group);
            }
            for (noun, axis, signed_weight) in clause_votes {
                axis_groups[axis].insert(group);
                let votes = evidence.entry(noun).or_default();
                let row = votes.axes[axis].entry(group).or_insert((source, 0.0, 0.0));
                if signed_weight > 0.0 {
                    row.1 = row.1.max(signed_weight);
                } else {
                    row.2 = row.2.max(-signed_weight);
                }
            }
        }

        let attested_words: BTreeSet<String> = doc_freq
            .iter()
            .filter_map(|(w, groups)| (groups.len() >= 2).then(|| w.clone()))
            .collect();

        let total_groups = all_groups.len().max(1) as f64;
        let profiles = evidence
            .into_iter()
            .filter_map(|(word, votes)| {
                let word_groups = doc_freq.get(&word).map_or(0, BTreeSet::len);
                let phi = std::array::from_fn(|axis| {
                    let rows = &votes.axes[axis];
                    let mut sources = BTreeSet::new();
                    let (mut positive, mut negative) = (0., 0.);
                    let mut independent = 0usize;
                    for &(source, p, n) in rows.values().filter(|(_, p, n)| p != n) {
                        sources.insert(source);
                        independent += 1;
                        positive += (p - n).max(0.);
                        negative += (n - p).max(0.);
                    }
                    let total = positive + negative;
                    let net = positive - negative;
                    let p_cond = independent as f64 / word_groups.max(independent).max(1) as f64;
                    let p_bg = axis_groups[axis].len() as f64 / total_groups;
                    let min_rate = 0.03_f64.max((2.0 * p_bg).min(0.50));
                    if independent < 3
                        || sources.len() < 2
                        || net.abs() < 0.50 * total
                        || p_cond < min_rate
                    {
                        0.0
                    } else {
                        net / (total + 2.)
                    }
                });
                phi.iter().any(|x| *x != 0.).then_some((word, phi))
            })
            .collect();
        Self {
            profiles,
            verbs: BTreeMap::new(),
            attested_words,
        }
    }

    pub(crate) fn profile(&self, word: &str) -> Sense {
        self.profiles.get(word).copied().unwrap_or([0.; 4])
    }

    pub(crate) fn is_attested(&self, word: &str) -> bool {
        self.profiles.contains_key(word) || self.attested_words.contains(word)
    }

    pub(crate) fn profiles_iter(&self) -> impl Iterator<Item = (&str, Sense)> {
        self.profiles.iter().map(|(k, &v)| (k.as_str(), v))
    }

    pub(crate) fn verb_weight(&self, verb: &str) -> Option<Sense> {
        self.verbs.get(verb).copied()
    }

    /// Only overlap-screened independent lessons may set verb weights.
    /// Supports both opposite-pole pairs and active-source + attested-neutral-patient pairs.
    pub(crate) fn teach(&mut self, lessons: &BTreeSet<Triple>) -> Result<(usize, usize), String> {
        let mut drafts = BTreeMap::<&str, (Sense, Vec<Sense>)>::new();
        let mut rejected = 0;
        for (a, v, b) in lessons {
            if !self.is_attested(a) || !self.is_attested(b) {
                rejected += 1;
                continue;
            }
            let left = self.profile(a);
            let right = self.profile(b);
            let x = difference(left, right);
            let both_profiled = self.profiles.contains_key(a)
                && self.profiles.contains_key(b)
                && dot(x, x) >= 0.03;
            let active_source_neutral_patient = (0..4)
                .any(|d| left[d].abs() >= 0.25 && right[d] == 0.0)
                && dot(x, x) >= 0.06;
            if !(both_profiled || active_source_neutral_patient) {
                rejected += 1;
                continue;
            }
            let (old, seen) = drafts.entry(v).or_default();
            let mut w = *old;
            // Provisional local updates only; commit when the old and new margins hold.
            for _ in 0..128 {
                if seen.iter().copied().chain([x]).all(|d| dot(w, d) >= 1.) {
                    break;
                }
                for d in seen.iter().copied().chain([x]) {
                    let (_, grad) = loss_gradient(w, d);
                    let rate = 1.01 / dot(d, d);
                    for i in 0..4 {
                        w[i] -= rate * grad[i];
                    }
                }
            }
            if w.iter().all(|p| p.is_finite())
                && seen.iter().copied().chain([x]).all(|d| dot(w, d) >= 1.)
            {
                *old = w;
                seen.push(x);
            } else {
                rejected += 1;
            }
        }
        let mut accepted = 0;
        for (verb, (w, seen)) in drafts {
            if !seen.is_empty() {
                assert!(seen.iter().all(|&x| dot(w, x) >= 1.));
                accepted += seen.len();
                if self.verbs.insert(verb.into(), w).is_some() {
                    return Err("physical verb already sealed".into());
                }
            }
        }
        Ok((accepted, rejected))
    }

    /// Active-Source-Pole Law: strictly antisymmetric, blocks double-neutral,
    /// same-pole clash, unattested alien words, and absurd non-source traps.
    pub(crate) fn evidence(&self, a: &str, v: &str, b: &str) -> Option<PhysicalEvidence> {
        let w = *self.verbs.get(v)?;
        if !self.is_attested(a) || !self.is_attested(b) {
            return None;
        }
        let left = self.profile(a);
        let right = self.profile(b);
        let x = difference(left, right);
        let d = (0..4).max_by(|&i, &j| w[i].abs().total_cmp(&w[j].abs()))?;
        let s = dot(x, w);
        let w_l1 = w.iter().map(|v| v.abs()).sum::<f64>();
        if w_l1 <= 1e-12 {
            return None;
        }
        let dominant = w[d].abs() / w_l1;
        let src_sign = w[d].signum();
        let left_d = left[d];
        let right_d = right[d];
        let diff_d = left_d - right_d;
        let left_active = left_d * src_sign >= 0.25;
        let right_active = right_d * src_sign >= 0.25;
        if dominant < 0.55
            || diff_d.abs() < 0.25
            || left_d * right_d > 0.0
            || !(left_active ^ right_active)
            || s.abs() < 0.1
            || s * diff_d * w[d] <= 0.0
        {
            return None;
        }
        Some(PhysicalEvidence {
            score: s,
            axis: AXES[d],
            left: left_d,
            right: right_d,
        })
    }

    pub(crate) fn audit(&self) -> Result<(), String> {
        for word in NEUTRAL_AUDIT_WORDS {
            if self.profile(word).map(f64::to_bits) != [0; 4] {
                return Err(format!(
                    "physical neutral audit failed: {word} {:?}",
                    self.profile(word)
                ));
            }
        }
        println!(
            "[PHYS neutral] {}/{} × 4 strict +0.0; attested_words={} observed profiles={} sealed verbs={}",
            NEUTRAL_AUDIT_WORDS.len(),
            NEUTRAL_AUDIT_WORDS.len(),
            self.attested_words.len(),
            self.profiles.len(),
            self.verbs.len()
        );
        for word in [
            "太阳", "阳光", "大风", "雨水", "火焰", "热风", "露珠", "冰块", "积雪", "衣服", "湿布",
            "花瓣", "大地",
        ] {
            println!("[PHYS phi] {word} {:?}", self.profile(word));
        }
        for (d, name) in AXES.into_iter().enumerate() {
            for sign in [1., -1.] {
                let mut top = self
                    .profiles
                    .iter()
                    .filter(|(_, p)| sign * p[d] > 0.)
                    .collect::<Vec<_>>();
                top.sort_by(|(a, p), (b, q)| {
                    (sign * q[d]).total_cmp(&(sign * p[d])).then(a.cmp(b))
                });
                let sample = top
                    .into_iter()
                    .take(12)
                    .map(|(w, p)| format!("{w}:{:+.3}", p[d]))
                    .collect::<Vec<_>>();
                println!("[PHYS axis] {name} {sign:+} {}", sample.join(" "));
            }
        }
        Ok(())
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        let mut out: Vec<u64> = [&self.profiles, &self.verbs]
            .into_iter()
            .flat_map(|map| {
                std::iter::once(map.len() as u64).chain(map.iter().flat_map(|(word, p)| {
                    std::iter::once(word.len() as u64)
                        .chain(word.bytes().map(u64::from))
                        .chain(p.map(f64::to_bits))
                }))
            })
            .collect();
        out.push(self.attested_words.len() as u64);
        out
    }
}

pub(crate) struct PhysicalEvidence {
    pub score: f64,
    pub axis: &'static str,
    pub left: f64,
    pub right: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradients_margin_antisymmetry_and_unknown() {
        assert!(gradient_error() < 1e-7);
        let mut s = PhysicalSensoryOrgan::default();
        s.profiles.insert("暖气".into(), [0.8, 0., 0., 0.]);
        s.profiles.insert("铁板".into(), [-0.5, 0., 0., 0.]);
        s.profiles.insert("水滴".into(), [0., 0.7, 0., 0.]);
        let lesson = BTreeSet::from([("暖气".into(), "烘干".into(), "铁板".into())]);
        assert_eq!(s.teach(&lesson).unwrap(), (1, 0));
        let score = s.evidence("暖气", "烘干", "铁板").unwrap().score;
        assert!(score >= 1.);
        assert_eq!(
            (-score).to_bits(),
            s.evidence("铁板", "烘干", "暖气").unwrap().score.to_bits()
        );
        for (a, v, b) in [
            ("玻璃", "凝结", "月光"),
            ("火炉", "吹散", "衣服"),
            ("水滴", "烘干", "书页"),
        ] {
            for (x, y) in [(a, b), (b, a)] {
                assert_eq!(s.evidence(x, v, y).map_or(0., |e| e.score).to_bits(), 0);
            }
        }
        assert_eq!(s.profile("菲索拉").map(f64::to_bits), [0; 4]);
    }

    #[test]
    fn independent_neighborhoods_and_negation_not_single_mentions() {
        let s = PhysicalSensoryOrgan::observe([
            (1, 0, "钢板滚烫"),
            (1, 1, "钢板滚烫依旧"),
            (2, 2, "钢板滚烫明显"),
            (1, 3, "地面潮湿"),
            (2, 4, "地面潮湿依旧"),
            (2, 5, "地面潮湿明显"),
            (2, 6, "围巾十分温暖"),
            (2, 7, "围巾十分温暖"),
            (2, 8, "围巾十分温暖"),
        ]);
        assert!(s.profile("钢板")[0] > 0.);
        assert!(s.profile("地面")[1] > 0.);
        assert_eq!(s.profile("围巾").map(f64::to_bits), [0; 4]);
        for word in ["明白", "推广", "落实", "干部"] {
            assert_eq!(s.profile(word).map(f64::to_bits), [0; 4]);
        }
    }

    #[test]
    fn patient_change_clause_not_inverted_to_heat_source() {
        let s = PhysicalSensoryOrgan::observe([
            (1, 0, "春天来了，冰雪融化了。"),
            (1, 1, "气温回升，冰雪融化很快。"),
            (2, 2, "正午时分，冰雪融化。"),
            (1, 3, "人们从黑暗走向光明。"),
            (2, 4, "穿越黑暗走向光明。"),
            (2, 5, "告别黑暗走向光明。"),
            (1, 6, "清晨水分蒸发很快。"),
            (2, 7, "热天水分蒸发了。"),
            (2, 8, "空气干燥时水分蒸发。"),
        ]);
        // Objectless patient-change clause: 冰雪 must be cold (< 0), never heat source (> 0).
        assert!(
            s.profile("冰雪")[0] < 0.0,
            "冰雪 should be cold (<0), got {:?}",
            s.profile("冰雪")
        );
        // Contrast barrier "走向": 光明 must NOT be stained negative light (< 0).
        assert!(
            s.profile("光明")[2] >= 0.0,
            "光明 should not be stained dark, got {:?}",
            s.profile("光明")
        );
        assert_eq!(s.profile("光明")[2].to_bits(), 0);
        // 水分蒸发: 水分 is wet patient (> 0), not dry source (< 0).
        assert!(
            s.profile("水分")[1] > 0.0,
            "水分 should be wet (>0), got {:?}",
            s.profile("水分")
        );
    }

    #[test]
    fn active_source_pole_law_and_neutral_patient() {
        let mut s = PhysicalSensoryOrgan::default();
        s.profiles.insert("太阳".into(), [0.0, 0.0, 0.75, 0.0]);
        s.profiles.insert("阳光".into(), [0.0, 0.0, 0.65, 0.0]);
        s.profiles.insert("雨水".into(), [0.0, 0.70, 0.0, 0.0]);
        s.profiles.insert("水滴".into(), [0.0, 0.60, 0.0, 0.0]);
        s.profiles.insert("火炉".into(), [0.75, -0.50, 0.0, 0.0]);
        s.profiles.insert("阵风".into(), [0.0, 0.0, 0.0, 0.70]);
        for w in [
            "太阳", "阳光", "大地", "雨水", "水滴", "衣服", "书页", "玻璃", "月光", "火炉", "阵风",
            "薄雾", "毛巾",
        ] {
            s.attested_words.insert(w.into());
        }
        let lessons = BTreeSet::from([
            ("太阳".into(), "照亮".into(), "大地".into()),
            ("水滴".into(), "打湿".into(), "衣服".into()),
            ("阵风".into(), "吹散".into(), "薄雾".into()),
            ("火炉".into(), "烘干".into(), "毛巾".into()),
        ]);
        assert_eq!(s.teach(&lessons).unwrap(), (4, 0));

        // Active source + attested neutral patient: strict antisymmetry
        let light_fwd = s.evidence("阳光", "照亮", "大地").unwrap();
        let light_rev = s.evidence("大地", "照亮", "阳光").unwrap();
        assert!(light_fwd.score > 0.5);
        assert_eq!((-light_fwd.score).to_bits(), light_rev.score.to_bits());

        let wet_fwd = s.evidence("雨水", "打湿", "衣服").unwrap();
        let wet_rev = s.evidence("衣服", "打湿", "雨水").unwrap();
        assert!(wet_fwd.score > 0.5);
        assert_eq!((-wet_fwd.score).to_bits(), wet_rev.score.to_bits());

        // Same-pole clash must abstain
        assert!(s.evidence("太阳", "照亮", "阳光").is_none());

        // Alien unattested patient must abstain
        assert!(s.evidence("太阳", "照亮", "琼玛").is_none());
        assert!(s.evidence("菲索拉", "照亮", "大地").is_none());

        // Three absurd traps must 100% return None (+0.0) in both directions
        for (a, v, b) in [
            ("玻璃", "凝结", "月光"),
            ("火炉", "吹散", "衣服"),
            ("水滴", "烘干", "书页"),
        ] {
            for (x, y) in [(a, b), (b, a)] {
                assert!(
                    s.evidence(x, v, y).is_none(),
                    "absurd trap {x}/{v}/{y} must abstain"
                );
            }
        }
    }
}
