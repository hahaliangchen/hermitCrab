//! Learn the roles in a Chinese equation, then invert and verify the abacus chain.
use std::collections::{BTreeMap, BTreeSet};

use crate::math3d::dot3;
use crate::school_grade4::number_spans;

use super::decimal_ext::DecimalExt;

// Equidistant class rays. Each feature learns a local 3D association, not a word-to-class switch.
const RAYS: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];

#[derive(Default)]
struct Cell {
    visits: usize,
    axis: [f64; 3],
}

#[derive(Default)]
pub(crate) struct Lexicon(BTreeMap<String, Cell>);

impl Lexicon {
    fn features(text: &str) -> BTreeSet<String> {
        let chars: Vec<_> = text.chars().filter(|c| !c.is_whitespace()).collect();
        let mut keys = BTreeSet::new();
        for n in 1..=4 {
            for word in chars.windows(n) {
                if !(n == 1 && word[0] == '#')
                    && word.iter().all(|c| c.is_alphabetic() || *c == '#')
                {
                    keys.insert(word.iter().copied().collect());
                }
            }
        }
        keys
    }

    fn loss_gradient(axis: [f64; 3], label: usize) -> (f64, [f64; 3]) {
        let mut delta = axis;
        for (value, target) in delta.iter_mut().zip(RAYS[label]) {
            *value -= target;
        }
        (0.5 * dot3(delta, delta), delta)
    }

    pub(crate) fn teach(&mut self, text: &str, label: usize) {
        for feature in Self::features(text) {
            let cell = self.0.entry(feature).or_default();
            cell.visits += 1;
            let (_, gradient) = Self::loss_gradient(cell.axis, label);
            // Exact incremental minimizer for this local quadratic, starting at zero.
            for (weight, derivative) in cell.axis.iter_mut().zip(gradient) {
                *weight -= derivative / cell.visits as f64;
            }
        }
    }

    pub(crate) fn scores(&self, text: &str) -> [f64; 4] {
        let mut evidence = [0.0; 4];
        for feature in Self::features(text) {
            if let Some(cell) = self.0.get(&feature) {
                let len = feature.chars().count() as f64;
                for (score, ray) in evidence.iter_mut().zip(RAYS) {
                    // Local ReLU² alignment; longer observed fragments carry more context.
                    let affinity = (dot3(cell.axis, ray) / 3.0).max(0.0);
                    *score += len * affinity * affinity;
                }
            }
        }
        evidence
    }

    pub(crate) fn best(scores: [f64; 4], classes: usize) -> Option<usize> {
        let mut labels = [0, 1, 2, 3];
        labels[..classes].sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let (first, second) = (scores[labels[0]], scores[labels[1]]);
        (first > 0.15 && first > second * 1.08).then_some(labels[0])
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        self.0
            .values()
            .flat_map(|cell| cell.axis.iter().map(|x| x.to_bits()))
            .collect()
    }

    pub(crate) fn gradient_error() -> f64 {
        let eps = 1e-5;
        let axis = [0.17, -0.23, 0.31];
        let mut error: f64 = 0.0;
        for label in 0..RAYS.len() {
            let (_, analytic) = Self::loss_gradient(axis, label);
            for (i, derivative) in analytic.into_iter().enumerate() {
                let (mut hi, mut lo) = (axis, axis);
                hi[i] += eps;
                lo[i] -= eps;
                let central = (Self::loss_gradient(hi, label).0 - Self::loss_gradient(lo, label).0)
                    / (2.0 * eps);
                error = error.max((central - derivative).abs());
            }
        }
        error
    }
}

#[derive(Clone, Copy)]
enum Sign {
    Plus,
    Minus,
}

struct Equation<'a> {
    a: &'a str,
    b: &'a str,
    c: &'a str,
    sign: Sign,
}

pub(crate) struct EquationSO3 {
    roles: Lexicon,
}

const FACTOR: usize = 0;
const PLUS: usize = 1;
const MINUS: usize = 2;
const EQUAL: usize = 3;

impl EquationSO3 {
    pub(crate) fn teach() -> Self {
        let mut roles = Lexicon::default();
        // Slot-aligned demonstrations of multiplicative, offset and equality roles.
        for (text, label) in [
            ("一个数的#倍", FACTOR),
            ("某个数的#倍", FACTOR),
            ("这个数的#倍", FACTOR),
            ("未知数的#倍", FACTOR),
            ("一个数乘#", FACTOR),
            ("某数乘以#", FACTOR),
            ("#乘以这个数", FACTOR),
            ("#倍的未知数", FACTOR),
            ("一种数量的#倍", FACTOR),
            ("是这个数的#倍", FACTOR),
            ("这个数扩大到#倍", FACTOR),
            ("倍加上", PLUS),
            ("倍再加", PLUS),
            ("倍与", PLUS),
            ("加了", PLUS),
            ("加上", PLUS),
            ("加上常数", PLUS),
            ("增加了", PLUS),
            ("多了", PLUS),
            ("乘以这个数后再加上", PLUS),
            ("倍的未知数加上", PLUS),
            ("倍减去", MINUS),
            ("倍再减", MINUS),
            ("减了", MINUS),
            ("减掉", MINUS),
            ("减去", MINUS),
            ("少了", MINUS),
            ("扣除", MINUS),
            ("扣掉", MINUS),
            ("乘以这个数后减去", MINUS),
            ("倍的未知数减去", MINUS),
            ("等于", EQUAL),
            ("就等于", EQUAL),
            ("的和是", EQUAL),
            ("的差是", EQUAL),
            ("结果为", EQUAL),
            ("结果是", EQUAL),
            ("恰好是", EQUAL),
            ("正好是", EQUAL),
            ("得到", EQUAL),
            ("得", EQUAL),
            ("以后是", EQUAL),
            ("共计", EQUAL),
            ("剩下", EQUAL),
            ("以后剩下", EQUAL),
        ] {
            roles.teach(text, label);
        }
        Self { roles }
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        self.roles.bits()
    }

    pub(crate) fn gradient_error() -> f64 {
        Lexicon::gradient_error()
    }

    fn symbolic(text: &str) -> Option<Equation<'_>> {
        let (left, c) = text.split_once('=')?;
        let (coefficient, rest) = left.split_once('x')?;
        let (a, rest) = if coefficient.is_empty() && rest.starts_with('*') {
            let tail = &rest[1..];
            let (a, rest) = tail.split_at(tail.find(['+', '-']).unwrap_or(tail.len()));
            if a.is_empty() {
                return None;
            }
            (a, rest)
        } else if coefficient.is_empty() {
            ("1", rest)
        } else {
            (coefficient.strip_suffix('*').unwrap_or(coefficient), rest)
        };
        let (sign, b) = if let Some(b) = rest.strip_prefix('+') {
            (Sign::Plus, b)
        } else if let Some(b) = rest.strip_prefix('-') {
            (Sign::Minus, b)
        } else if rest.is_empty() {
            (Sign::Plus, "0")
        } else {
            return None;
        };
        Some(Equation { a, b, c, sign })
    }

    fn chinese<'a>(&self, text: &'a str) -> Option<Equation<'a>> {
        let spans = number_spans(text);
        let [a, b, c] = spans.as_slice() else {
            return None;
        };
        let offset_gap = &text[a.end..b.start];
        let equality_gap = &text[b.end..c.start];
        let prefix = &text[..a.start];
        let after_a: String = offset_gap
            .chars()
            .filter(|c| !c.is_whitespace())
            .take(7)
            .collect();
        let before_a: String = prefix
            .chars()
            .rev()
            .take(12)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let factor = self.roles.scores(&format!("{before_a}#{after_a}"))[FACTOR];
        if factor < 1.5 || Lexicon::best(self.roles.scores(equality_gap), 4)? != EQUAL {
            return None;
        }
        let sign = match Lexicon::best(self.roles.scores(offset_gap), 4)? {
            PLUS => Sign::Plus,
            MINUS => Sign::Minus,
            _ => return None,
        };
        Some(Equation {
            a: &text[a.clone()],
            b: &text[b.clone()],
            c: &text[c.clone()],
            sign,
        })
    }

    fn close(dec: &DecimalExt<'_>, eq: Equation<'_>) -> Result<String, &'static str> {
        if dec.add(eq.a, "0")? == "0" {
            return Err("zero coefficient has no unique solution");
        }
        let target = dec.add(eq.c, "0")?;
        let scaled = match eq.sign {
            Sign::Plus => dec.sub(&target, eq.b)?,
            Sign::Minus => dec.add(&target, eq.b)?,
        };
        let x = dec.div(&scaled, eq.a)?;
        let scaled = dec.mul(eq.a, &x)?;
        let rebuilt = match eq.sign {
            Sign::Plus => dec.add(&scaled, eq.b)?,
            Sign::Minus => dec.sub(&scaled, eq.b)?,
        };
        if rebuilt != target {
            return Err("equation failed forward verification");
        }
        Ok(x)
    }

    pub(crate) fn try_solve(
        &self,
        dec: &DecimalExt<'_>,
        text: &str,
    ) -> Option<Result<String, &'static str>> {
        if text.contains(['=', '＝']) {
            let symbolic: String = text
                .chars()
                .filter(|c| !c.is_whitespace())
                .map(|c| match c {
                    'X' | 'ｘ' | 'Ｘ' => 'x',
                    '×' | '·' | '＊' => '*',
                    '＋' => '+',
                    '－' | '−' => '-',
                    '＝' => '=',
                    _ => c,
                })
                .collect();
            return Some(
                Self::symbolic(&symbolic)
                    .ok_or("expected ax ± b = c")
                    .and_then(|eq| Self::close(dec, eq)),
            );
        }
        self.chinese(text).map(|eq| Self::close(dec, eq))
    }

    pub(crate) fn solve(&self, dec: &DecimalExt<'_>, text: &str) -> Result<String, &'static str> {
        self.try_solve(dec, text)
            .ok_or("could not identify equation roles")?
    }
}

#[cfg(test)]
mod tests {
    use super::super::decimal_ext::test_ring;
    use super::*;

    #[test]
    fn inverse_and_forward_closure() {
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        let eq = EquationSO3::teach();
        assert!(EquationSO3::gradient_error() < 1e-7);
        assert_eq!(eq.solve(&dec, "3x + 12 = 48"), Ok("12".into()));
        assert_eq!(eq.solve(&dec, "4.5x − 9 = 27.0"), Ok("8".into()));
        assert_eq!(eq.solve(&dec, "x × 8 + .2 = 4.2"), Ok("0.5".into()));
        assert_eq!(
            eq.solve(&dec, "某个数的7倍加上8就等于43，求这个数。"),
            Ok("5".into())
        );
        assert_eq!(
            eq.solve(&dec, "一个数乘以2.5，减去3后得到12，求这个数。"),
            Ok("6".into())
        );
        assert!(eq.solve(&dec, "3x + 2 = 3").is_err());
        assert!(eq.solve(&dec, "3x + 5 = 2").is_err());
        assert!(eq.solve(&dec, "0x + 2 = 2").is_err());
        assert!(eq.solve(&dec, "3x + = 2").is_err());
    }
}
