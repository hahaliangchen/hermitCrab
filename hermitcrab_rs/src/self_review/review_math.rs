//! Independent learned operator routes over number-anchored, isolated clauses.
use std::collections::{BTreeMap, BTreeSet};

use crate::school_grade1::{add3, is_cjk, scale3, tokenize_school_text};
use crate::school_grade4::number_spans;

use super::review_head::{error, winner, Keys, LocalHead, EPS};

pub(crate) type Problem = (&'static str, usize, Option<usize>);

const LESSONS: &[Problem] = &[
    ("把63张纸均分进9个文件袋，每袋有几张？", 2, None),
    ("将72个棋子平均放进8只盒子，一只盒子放几个？", 2, None),
    ("把42本练习册分给6个小组，每组同样多，分到几本？", 2, None),
    ("把96颗珠子按同样数量放在12个盘里，每盘有几颗？", 2, None),
    ("用66个橡皮每6个装一袋，可以装几袋？", 2, None),
    ("准备108张贺卡平分给9班，一班可领多少张？", 2, None),
    (
        "每袋装12块饼干，装了6袋，另外添进3块，合起来有几块？",
        1,
        Some(0),
    ),
    ("每套彩纸含15张，买4套，又补进6张，一共有几张？", 1, Some(0)),
    (
        "每个果盘装18颗枣，端来5盘，还多拿来4颗，合起来多少颗？",
        1,
        Some(0),
    ),
    (
        "每箱有8瓶饮料，搬来7箱，取出3瓶，箱里共还有多少瓶？",
        1,
        Some(2),
    ),
    (
        "每袋里有14颗球，带来4袋，用去9颗，现在剩下多少颗？",
        1,
        Some(2),
    ),
    (
        "书签每张4元，买了12张，店家返还6元，实际花多少元？",
        1,
        Some(2),
    ),
    ("一个气球8元，买10个，折价扣除5元，付款多少元？", 1, Some(2)),
    (
        "水彩盒每盒22元，买来6盒，结账省了9元，实际支出几元？",
        1,
        Some(2),
    ),
    (
        "一册图画书17元，一册笔记本9元，配成8套，买这些需多少元？",
        0,
        Some(1),
    ),
    (
        "一碗面12元，一杯豆浆4元，给7位客人各配一份，共需多少元？",
        0,
        Some(1),
    ),
];

#[derive(Debug)]
struct Views<'a> {
    first: [&'a str; 2],
    delta: &'a str,
    tail: &'a str,
    units: [f64; 3],
}

fn dimension_slots(raw: &str, nums: &[std::ops::Range<usize>]) -> [f64; 3] {
    let unit = |i: usize| {
        nums.get(i)
            .and_then(|span| raw[span.end..].trim_start().chars().next())
            .filter(|&c| is_cjk(c))
    };
    let [a, b, c] = [unit(0), unit(1), unit(2)];
    [(a, b), (a, c), (b, c)].map(|(x, y)| f64::from(x.is_some() && x == y))
}

// A small, generic classroom signal. The routes learn how much it matters;
// an unseen expression contributes zero and is still handled by other keys.
const CHANGE_PAIRS: &[(&str, &str)] = &[
    ("增加", "减少"),
    ("加上", "减去"),
    ("添上", "拿走"),
    ("补上", "扣去"),
    ("多出", "少了"),
    ("收入", "支出"),
    ("得到", "用去"),
    ("一共", "还剩"),
    ("总计", "剩余"),
];

fn signed_change(text: &str) -> f64 {
    let (p, n) = CHANGE_PAIRS.iter().fold((0., 0.), |(p, n), (up, down)| {
        (
            p + f64::from(text.contains(up)),
            n + f64::from(text.contains(down)),
        )
    });
    (p - n) / (1. + p + n)
}

fn views(raw: &str) -> Option<Views<'_>> {
    let nums = number_spans(raw);
    if !matches!(nums.len(), 2 | 3) {
        return None;
    }
    let split = |c| {
        matches!(
            c,
            '，' | ',' | '。' | '；' | ';' | '！' | '!' | '？' | '?' | '：' | ':'
        )
    };
    let begin = |i: usize| {
        raw[..i]
            .rfind(split)
            .map_or(0, |k| k + raw[k..].chars().next().unwrap().len_utf8())
    };
    let end = |i: usize| raw[i..].find(split).map_or(raw.len(), |k| i + k);
    let a = begin(nums[0].start);
    let b = begin(nums[1].start);
    let c = nums.get(2).map(|n| begin(n.start));
    // If the second and third quantities share a clause, keep only the text up to the
    // second literal in Step 1; do not let words before the third literal leak backward.
    let b_end = if c == Some(b) {
        nums[1].end
    } else {
        end(nums[1].end)
    };
    let first = if a == b {
        [raw[a..b_end].trim(), ""]
    } else {
        [raw[a..end(nums[0].end)].trim(), raw[b..b_end].trim()]
    };
    let Some(third) = nums.get(2) else {
        return Some(Views {
            first,
            delta: "",
            tail: "",
            units: [0.; 3],
        });
    };
    let c = c.unwrap().max(b_end);
    let delta_end = end(third.end);
    let remainder = raw[delta_end..].trim_matches(|c: char| split(c) || c.is_whitespace());
    let tail = remainder
        .rsplit(split)
        .find(|s| !s.trim().is_empty())
        .unwrap_or("")
        .trim();
    Some(Views {
        first,
        delta: raw[c..delta_end].trim(),
        tail,
        units: dimension_slots(raw, &nums),
    })
}

fn words(input: &str) -> BTreeSet<String> {
    tokenize_school_text(input)
        .into_iter()
        .filter(|token| !token.chars().any(|c| c.is_ascii_digit()))
        .collect()
}

type Terms = [BTreeSet<String>; 4];

impl Views<'_> {
    fn conditions(&self, first: [f64; 3]) -> [[f64; 3]; 3] {
        let delta = signed_change(self.delta);
        let tail = signed_change(self.tail);
        [self.units, first, [delta, tail, (delta + tail) * 0.5]]
    }

    fn setup(&self) -> Terms {
        let a = words(self.first[0]);
        let b = words(self.first[1]);
        let both = a.union(&b).cloned().collect();
        let shared = a.intersection(&b).cloned().collect();
        [a, b, both, shared]
    }

    fn change(&self) -> Terms {
        let delta = words(self.delta);
        let ask = words(self.tail);
        let joint = delta.union(&ask).cloned().collect();
        let background = words(self.first[0])
            .union(&words(self.first[1]))
            .cloned()
            .collect();
        [delta, ask, joint, background]
    }
}

#[derive(Clone)]
struct Route<const S: usize> {
    head: LocalHead<3, S>,
    words: [BTreeMap<String, [f64; 3]>; 4],
    attenuation: [f64; 4],
}

type RouteBits = (Vec<u64>, [BTreeMap<String, [u64; 3]>; 4]);

impl<const S: usize> Route<S> {
    fn new(seed: u64, attenuation: [f64; 4]) -> Self {
        Self {
            head: LocalHead::new(seed),
            words: Default::default(),
            attenuation,
        }
    }

    fn keys(&self, terms: &Terms, conditions: &[[f64; 3]]) -> (Keys<S>, [f64; 4]) {
        let scales =
            std::array::from_fn(|i| self.attenuation[i] / (terms[i].len().max(1) as f64).sqrt());
        debug_assert_eq!(S, 4 + conditions.len());
        let keys = std::array::from_fn(|i| {
            if i >= 4 {
                return conditions[i - 4];
            }
            let sum = terms[i]
                .iter()
                .filter_map(|t| self.words[i].get(t))
                .copied()
                .fold([0.; 3], add3);
            scale3(sum, scales[i])
        });
        (keys, scales)
    }

    fn scores(&self, terms: &Terms, conditions: &[[f64; 3]]) -> [f64; 3] {
        self.head.scores(&self.keys(terms, conditions).0)
    }

    fn step(&mut self, terms: &Terms, conditions: &[[f64; 3]], label: usize) {
        let (x, scales) = self.keys(terms, conditions);
        let (_, dq, dx) = self.head.gradient(&x, label);
        for i in 0..4 {
            for term in &terms[i] {
                let weight = self.words[i].entry(term.clone()).or_default();
                *weight = add3(*weight, scale3(dx[i], -0.075 * scales[i]));
            }
        }
        self.head.step(dq, 0.04);
    }

    fn fit<const C: usize>(&mut self, data: &[(Terms, [[f64; 3]; C], usize)]) -> usize {
        // Online residual writes: only the active route and active words are updated.
        for _ in 0..120 {
            let mut changes = 0;
            for (terms, keys, label) in data {
                let score = self.scores(terms, keys);
                if (0..3).any(|j| j != *label && score[*label] - score[j] < 1.5) {
                    self.step(terms, keys, *label);
                    changes += 1;
                }
            }
            if changes == 0 {
                break;
            }
        }
        data.iter()
            .filter(|(terms, keys, label)| winner(self.scores(terms, keys)) == *label)
            .count()
    }

    fn bits(&self) -> RouteBits {
        (
            self.head
                .bits()
                .chain(self.attenuation.map(f64::to_bits))
                .collect(),
            self.words.each_ref().map(|w| {
                w.iter()
                    .map(|(s, v)| (s.clone(), v.map(f64::to_bits)))
                    .collect()
            }),
        )
    }

    fn gradient_error(&self, terms: &Terms, conditions: &[[f64; 3]], label: usize) -> f64 {
        let (x, scales) = self.keys(terms, conditions);
        let mut worst = self.head.gradient_error(&x, label);
        let (_, _, dx) = self.head.gradient(&x, label);
        let loss = |r: &Self| r.head.gradient(&r.keys(terms, conditions).0, label).0;
        for i in 0..4 {
            for term in &terms[i] {
                for j in 0..3 {
                    let mut trial = self.clone();
                    trial.words[i].entry(term.clone()).or_default()[j] += EPS;
                    let plus = loss(&trial);
                    trial.words[i].get_mut(term).unwrap()[j] -= 2. * EPS;
                    worst = worst.max(error(dx[i][j] * scales[i], plus, loss(&trial)));
                }
            }
        }
        worst
    }
}

pub(crate) struct ReviewMath {
    first: Route<4>,
    second: Route<7>,
}

fn validate(rows: impl IntoIterator<Item = Problem>) -> Result<(), &'static str> {
    for (text, first, second) in rows {
        if first >= 3 || second.is_some_and(|op| op >= 3) || (first == 2 && second.is_some()) {
            return Err("invalid operator or forbidden quotient composition in review curriculum");
        }
        if number_spans(text).len() != 2 + usize::from(second.is_some()) {
            return Err("operator/operand arity mismatch in review curriculum");
        }
    }
    Ok(())
}

pub(crate) fn training_problems<'a>(
    problems: &'a [Problem],
    division: &'a [(&'static str, usize)],
) -> impl Iterator<Item = Problem> + Clone + 'a {
    problems
        .iter()
        .chain(LESSONS)
        .copied()
        .chain(division.iter().map(|&(raw, _)| (raw, 2, None)))
}

fn one_hot(scores: [f64; 3]) -> [f64; 3] {
    let op = winner(scores);
    std::array::from_fn(|i| f64::from(i == op))
}

impl ReviewMath {
    pub(super) fn teach(
        problems: &[Problem],
        division: &[(&'static str, usize)],
    ) -> Result<Self, &'static str> {
        let lessons = training_problems(problems, division);
        validate(lessons.clone())?;
        let rows = lessons
            .map(|(raw, op, later)| Ok((views(raw).ok_or("missing number view")?, op, later)))
            .collect::<Result<Vec<_>, &'static str>>()?;
        let mut model = Self {
            first: Route::new(0x4016, [1., 1., 1., 0.8]),
            second: Route::new(0x4017, [1., 0.75, 1., 0.05]),
        };
        let first = rows
            .iter()
            .map(|(v, op, _)| (v.setup(), [], *op))
            .collect::<Vec<_>>();
        let first_score = model.first.fit(&first);
        let next = rows
            .iter()
            .filter_map(|(v, _, later)| {
                let label = (*later)?;
                // Use the sealed first route's prediction, not the teacher label.
                let op = one_hot(model.first.scores(&v.setup(), &[]));
                Some((v.change(), v.conditions(op), label))
            })
            .collect::<Vec<_>>();
        let second_score = model.second.fit(&next);
        println!("[Review-C16 curriculum] first={first_score}/{} second={second_score}/{}; quotient follow-ups=0",first.len(),next.len());
        Ok(model)
    }

    pub(crate) fn route(&self, raw: &str) -> Option<[[f64; 3]; 2]> {
        if number_spans(raw).len() != 3 {
            return None;
        }
        let v = views(raw)?;
        let first = self.first.scores(&v.setup(), &[]);
        Some([
            first,
            self.second
                .scores(&v.change(), &v.conditions(one_hot(first))),
        ])
    }

    pub(super) fn bits(&self) -> [RouteBits; 2] {
        [self.first.bits(), self.second.bits()]
    }
}

pub(super) fn gradient_error() -> f64 {
    let v = views("每架晾衣架有7根杆，摆了4架，又增添3根，一共多少根？").unwrap();
    let mut first = Route::<4>::new(42, [1., 1., 1., 0.8]);
    let mut second = Route::<7>::new(43, [1., 0.75, 1., 0.05]);
    let (setup, change) = (v.setup(), v.change());
    first.step(&setup, &[], 1);
    let conditions = v.conditions([0.2, 0.7, 0.1]);
    second.step(&change, &conditions, 0);
    first
        .gradient_error(&setup, &[], 1)
        .max(second.gradient_error(&change, &conditions, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_one_cannot_see_delta_or_final_question() {
        let a = views("每只花篮用14枝花，编了7篮，送走6枝，还余多少枝？").unwrap();
        let b = views("每只花篮用14枝花，编了7篮，另添6枝，共计多少枝？").unwrap();
        assert_eq!(a.setup(), b.setup());
        assert_ne!(a.change(), b.change());
        let a = views("用13盒各9个然后再拿来3个，总共有多少？").unwrap();
        assert_eq!(a.first[0], "用13盒各9");
        assert_eq!(a.delta, "个然后再拿来3个");
    }

    #[test]
    fn unit_slots_are_positional_and_do_not_match_missing_units() {
        let eq = |s| views(s).unwrap().units;
        assert_eq!(eq("有1枚，摆了2匣，另有3 枚。"), [0., 1., 0.]);
        assert_eq!(eq("有1袋，另有2袋，放成3组。"), [1., 0., 0.]);
        assert_eq!(eq("有1匣，拿来2袋，又摆3袋。"), [0., 0., 1.]);
        assert_eq!(eq("有1，拿来2，合成3。"), [0.; 3]);
        assert_eq!(eq("有1.2枚，拿来2袋，再用3枚。"), [0., 1., 0.]);
    }

    #[test]
    fn cascade_reads_only_the_predicted_first_operator_and_local_change() {
        let a = views("纸船有6组，每组4只，又增加3只，还剩多少只？").unwrap();
        assert_eq!(a.conditions([0., 1., 0.])[1], [0., 1., 0.]);
        assert_eq!(a.conditions([0., 0., 1.])[1], [0., 0., 1.]);
        assert_eq!(a.conditions([0., 1., 0.])[2], [0.5, -0.5, 0.]);
        let trained = ReviewMath::teach(&[], &[]).unwrap();
        let base = "每架放6盆，摆了4架，";
        let add = format!("{base}再加上3盆，一共有多少盆？");
        let sub = format!("{base}另减少3盆，还剩多少盆？");
        let a = trained.route(&add).unwrap();
        let b = trained.route(&sub).unwrap();
        assert_eq!(a[0], b[0]);
        assert_eq!(winner(a[1]), 0);
        assert_eq!(winner(b[1]), 2);
    }

    #[test]
    fn quotient_followups_are_rejected_and_gradients_are_analytic() {
        validate(LESSONS.iter().copied()).unwrap();
        for label in [0, 2] {
            assert!(validate([("已有48张纸，分进6盒，再拿走2张。", 2, Some(label))]).is_err());
        }
        assert!(gradient_error() < 1e-7);
    }
}
