//! A read-only physical sense: observed noun neighborhoods and local verb potentials.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::Jieba;

use super::homework::Triple;
use crate::school_grade1::is_cjk;

pub(crate) type Sense = [f64; 4];
const AXES: [&str; 4] = ["冷热势", "水湿势", "光源势", "施力轻重势"];
const NEUTRAL_AUDIT_WORDS: [&str; 24] = [
    "琼玛",
    "菲索拉",
    "格涅鲁",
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
];
const ROOTS: [(&str, &str); 4] = [
    ("热烫暖烧烤炎沸", "冷凉冻寒"),
    ("湿潮淋浸滴润浇", "干燥晒烘渴"),
    ("亮明耀闪照灿晖", "暗黑昏阴晦"),
    ("吹刮冲推卷袭撼", "轻飘落浮垂散柔"),
];

#[derive(Default)]
struct Votes {
    // One strongest observation per record and axis; tied opposing readings cancel.
    axes: [BTreeMap<usize, (usize, f64, f64)>; 4],
}

#[derive(Default)]
pub(crate) struct PhysicalSensoryOrgan {
    profiles: BTreeMap<String, Sense>,
    verbs: BTreeMap<String, Sense>,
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

impl PhysicalSensoryOrgan {
    pub(crate) fn observe<'a>(docs: impl IntoIterator<Item = (usize, usize, &'a str)>) -> Self {
        let tagger = Jieba::new();
        let mut evidence = BTreeMap::<String, Votes>::new();
        let mut seen = BTreeSet::new();
        for (source, group, text) in docs {
            for clause in text.split([
                '。', '！', '？', '，', '；', '：', '\n', ',', '.', ';', '!', '?',
            ]) {
                let clause = clause.trim();
                if clause.chars().count() < 4 || !seen.insert(clause) {
                    continue;
                }
                let tags = tagger.tag(clause, false);
                for (i, tag) in tags.iter().enumerate().filter(|(_, t)| {
                    (matches!(t.tag.as_bytes().first(), Some(b'a' | b'v'))
                        || ROOTS
                            .iter()
                            .any(|(p, n)| t.word.chars().all(|c| p.contains(c) || n.contains(c))))
                        && t.word.chars().all(is_cjk)
                }) {
                    let sign = if tags[i.saturating_sub(2)..i].iter().any(|t| negator(t.word)) {
                        -1.
                    } else {
                        1.
                    };
                    let polarity: Sense = std::array::from_fn(|axis| {
                        let (pos, neg) = ROOTS[axis];
                        let p = tag.word.chars().filter(|&c| pos.contains(c)).count();
                        let n = tag.word.chars().filter(|&c| neg.contains(c)).count();
                        sign * (p as f64 - n as f64).signum()
                    });
                    if polarity.iter().all(|v| *v == 0.) {
                        continue;
                    }
                    let start = i.saturating_sub(3);
                    let end = (i + 4).min(tags.len());
                    for (k, noun) in tags[start..end].iter().enumerate() {
                        if !noun.tag.starts_with('n')
                            || noun.tag.starts_with("nr")
                            || !noun.word.chars().all(is_cjk)
                        {
                            continue;
                        }
                        let weight = 1. / i.abs_diff(start + k).max(1) as f64;
                        let votes = evidence.entry(noun.word.into()).or_default();
                        for (axis, p) in polarity.into_iter().enumerate().filter(|(_, p)| *p != 0.)
                        {
                            let row = votes.axes[axis].entry(group).or_insert((source, 0., 0.));
                            if p > 0. {
                                row.1 = row.1.max(weight);
                            } else {
                                row.2 = row.2.max(weight);
                            }
                        }
                    }
                }
            }
        }
        let profiles = evidence
            .into_iter()
            .filter_map(|(word, votes)| {
                if NEUTRAL_AUDIT_WORDS.contains(&word.as_str()) {
                    return None;
                }
                let phi = votes.axes.map(|rows| {
                    let mut sources = BTreeSet::new();
                    let (mut positive, mut negative) = (0., 0.);
                    let mut independent = 0;
                    for (source, p, n) in rows.into_values().filter(|(_, p, n)| p != n) {
                        sources.insert(source);
                        independent += 1;
                        positive += (p - n).max(0.);
                        negative += (n - p).max(0.);
                    }
                    let total = positive + negative;
                    let net = positive - negative;
                    if independent < 3 || sources.len() < 2 || net.abs() < 0.50 * total {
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
            ..Self::default()
        }
    }

    pub(crate) fn profile(&self, word: &str) -> Sense {
        self.profiles.get(word).copied().unwrap_or([0.; 4])
    }

    /// Only the overlap-screened independent lessons may set verb weights.
    pub(crate) fn teach(&mut self, lessons: &BTreeSet<Triple>) -> Result<(usize, usize), String> {
        let mut drafts = BTreeMap::<&str, (Sense, Vec<Sense>)>::new();
        let mut rejected = 0;
        for (a, v, b) in lessons {
            let x = difference(self.profile(a), self.profile(b));
            if dot(x, x) < 0.03 || !self.profiles.contains_key(a) || !self.profiles.contains_key(b)
            {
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

    pub(crate) fn evidence(&self, a: &str, v: &str, b: &str) -> Option<PhysicalEvidence> {
        let w = *self.verbs.get(v)?;
        let left = *self.profiles.get(a)?;
        let right = *self.profiles.get(b)?;
        let x = difference(left, right);
        let d = (0..4).max_by(|&i, &j| w[i].abs().total_cmp(&w[j].abs()))?;
        let s = dot(x, w);
        let dominant = w[d].abs() / w.iter().map(|v| v.abs()).sum::<f64>();
        // The putative source and patient must be independently supported on opposite poles.
        if dominant < 0.55
            || left[d] * right[d] >= 0.0
            || left[d].abs().min(right[d].abs()) < 0.10
            || x[d].abs() < 0.30
            || s.abs() < 0.1
            || s * x[d] * w[d] <= 0.0
        {
            return None;
        }
        Some(PhysicalEvidence {
            score: s,
            axis: AXES[d],
            left: left[d],
            right: right[d],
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
            "[PHYS neutral] 24/24 × 4 strict +0.0; observed profiles={} sealed verbs={}",
            self.profiles.len(),
            self.verbs.len()
        );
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
        [&self.profiles, &self.verbs]
            .into_iter()
            .flat_map(|map| {
                std::iter::once(map.len() as u64).chain(map.iter().flat_map(|(word, p)| {
                    std::iter::once(word.len() as u64)
                        .chain(word.bytes().map(u64::from))
                        .chain(p.map(f64::to_bits))
                }))
            })
            .collect()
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
            (1, 0, "钢板很热"),
            (1, 1, "钢板非常热"),
            (2, 2, "钢板还是热"),
            (1, 3, "地面并不潮湿"),
            (2, 4, "地面不湿"),
            (2, 5, "地面其实不湿"),
            (2, 6, "围巾十分温暖"),
            (2, 7, "围巾十分温暖"),
            (2, 8, "围巾十分温暖"),
        ]);
        assert!(s.profile("钢板")[0] > 0.);
        assert!(s.profile("地面")[1] < 0.);
        assert_eq!(s.profile("围巾").map(f64::to_bits), [0; 4]);
    }
}
