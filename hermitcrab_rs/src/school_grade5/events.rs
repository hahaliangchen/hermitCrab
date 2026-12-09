//! Open-vocabulary 3D event states learned from independent clause supervision.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};

use super::bezier_thought::{DynamicBezierChain, Point, Trace};
use super::curriculum::{EVENTS, PROCESS, QUERIES, STORIES};
use crate::math3d::dot3;
use crate::school_grade1::{add3, is_cjk, scale3, sub3, PureSensoryOrgan3};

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
        for _ in 0..32 {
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

fn affinity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    a.intersection(b).count() as f64 / ((a.len().max(1) * b.len().max(1)) as f64).sqrt()
}

fn prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(a, b)| a == b && is_cjk(*a))
        .count()
}

fn decision_loss(w: Point, keys: Point, label: f64) -> (f64, Point) {
    let margin = label * dot3(w, keys);
    let loss = (-margin).max(0.) + (-margin.abs()).exp().ln_1p();
    (loss, scale3(keys, -label / (1. + margin.exp())))
}

pub(super) struct Narrative<'a> {
    encoder: EventEncoder,
    affect: &'a PureSensoryOrgan3,
    tagger: Jieba,
    pub chain: DynamicBezierChain,
    readout: Point,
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
            readout: [0.; 3],
        };
        for &(story, subject, class) in STORIES {
            let (states, _) = out.trajectory(story, subject);
            out.chain.observe(class, &states);
        }
        let mut lessons = Vec::new();
        for ((story, _, _), (yes, no)) in STORIES.iter().zip(QUERIES) {
            for (q, label) in [(yes, 1.), (no, -1.)] {
                if let Some((k, _, _)) = out.features(story, q) {
                    lessons.push((k, label));
                }
            }
        }
        for _ in 0..64 {
            for &(k, label) in &lessons {
                let (_, g) = decision_loss(out.readout, k, label);
                out.readout = sub3(out.readout, scale3(g, 0.16));
            }
        }
        let hits = lessons
            .iter()
            .filter(|(k, y)| dot3(out.readout, *k) * y > 0.)
            .count();
        println!(
            "[G5 narrative curriculum] learned proposition head {hits}/{}",
            lessons.len()
        );
        out
    }

    fn state(&self, text: &str) -> Point {
        let mut p = self.encoder.text(text);
        let mut sum = 0.;
        let mut count: usize = 0;
        let mut negate = 0;
        for t in self.tagger.tag(text, true) {
            let mut word = t.word;
            if let Some(rest) = word
                .strip_prefix("没有")
                .or_else(|| word.strip_prefix('不'))
            {
                if self.affect.get_polarity(word) == 0. {
                    word = rest;
                    negate = 3;
                }
            }
            if word.is_empty() {
                continue;
            }
            if t.tag.starts_with(['a', 'v', 'd']) {
                let sign = self.affect.get_polarity(word);
                if sign != 0. {
                    sum += if negate > 0 { -sign } else { sign };
                    count += 1;
                    negate = 0;
                }
            }
            negate = usize::saturating_sub(negate, 1);
        }
        p[0] += sum / (1 + count) as f64;
        p
    }

    fn trajectory(&self, story: &str, query: &str) -> (Vec<Point>, f64) {
        let tags = self.tagger.tag(query, true);
        let subject = initial_actor(&tags).unwrap_or("");
        let query_tokens = atoms(query.strip_prefix(subject).unwrap_or(query));
        let mut actor = [None::<(usize, Point)>; 2];
        let (mut matched, mut other) = (0.0_f64, 0.0_f64);
        let mut p = Vec::new();
        let mut turn = 0;
        for sentence in story
            .split(['。', '！', '？', '；'])
            .filter(|s| !s.trim().is_empty())
        {
            let mut current = None;
            let mut event = None;
            for clause in sentence
                .split(['，', '、', '：'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                turn += 1;
                let tags = self.tagger.tag(clause, true);
                let observed = initial_actor(&tags);
                let shared = prefix(query, clause);
                let predicate = observed
                    .and_then(|name| clause.strip_prefix(name))
                    .unwrap_or(clause);
                let state = self.state(predicate);
                let local = if shared >= 2
                    || (!subject.is_empty() && !pronoun(subject) && observed == Some(subject))
                {
                    Some(0)
                } else if observed.is_some_and(pronoun) {
                    let score = actor.map(|a| {
                        a.map_or(0., |(i, p)| {
                            let resonance = dot3(p, state);
                            ((1. / (turn - i) as f64).sqrt() / (1. + (-resonance).max(0.))
                                + resonance.max(0.))
                            .powi(2)
                        })
                    });
                    (score[0] != score[1]).then_some(usize::from(score[1] > score[0]))
                } else if observed.is_some() {
                    Some(1)
                } else {
                    current
                };
                if let Some(side) = local {
                    actor[side] = Some((turn, state));
                    current = Some(side);
                    let k = affinity(&query_tokens, &atoms(predicate));
                    if side == 0 {
                        matched = matched.max(k);
                        event = Some(event.map_or(state, |p| scale3(add3(p, state), 0.5)));
                    } else {
                        other = other.max(k);
                    }
                }
            }
            if let Some(event) = event {
                p.push(event);
            }
        }
        if p.is_empty() {
            p.push([0.; 3]);
        }
        while p.len() < 3 {
            if p.len() == 2 {
                p.insert(1, scale3(add3(p[0], p[1]), 0.5));
            } else {
                p.push(p[0]);
            }
        }
        if p.len() > 5 {
            p = (0..5).map(|i| p[i * (p.len() - 1) / 4]).collect();
        }
        (p, matched - other)
    }

    fn features(&self, story: &str, hypothesis: &str) -> Option<(Point, usize, Trace)> {
        let (states, binding) = self.trajectory(story, hypothesis);
        let tags = self.tagger.tag(hypothesis, true);
        let subject = initial_actor(&tags).unwrap_or("");
        let query = self.state(hypothesis.strip_prefix(subject).unwrap_or(hypothesis));
        let (class, trace) = self.chain.nearest(&states)?;
        let last = states[states.len() - 1];
        let orientation = if query[0].abs() > 0.12 { query[0] } else { 0.4 };
        let confidence = 1. / (1. + trace.error + trace.closure);
        let first = states[0];
        let keys = [
            orientation * (last[0] + 0.45 * last[1]),
            binding,
            orientation * (last[0] - first[0]),
        ];
        Some((scale3(keys, confidence), class, trace))
    }

    pub fn judge(&self, story: &str, hypothesis: &str) -> (bool, Option<(&'static str, Trace)>) {
        self.features(story, hypothesis)
            .map_or((false, None), |(keys, class, trace)| {
                (dot3(self.readout, keys) > 0., Some((CLASSES[class], trace)))
            })
    }
}

pub(super) struct Process {
    encoder: EventEncoder,
    pub chain: DynamicBezierChain,
}

impl Process {
    pub fn teach() -> Self {
        let mut encoder = EventEncoder::default();
        let rows: Vec<_> = PROCESS
            .iter()
            .flat_map(|(phases, arc)| phases.iter().zip(arc).map(|(&s, &p)| (s, p)))
            .collect();
        encoder.fit(&rows);
        let mut chain = DynamicBezierChain::default();
        for (i, (phases, _)) in PROCESS.iter().enumerate() {
            chain.observe(i, &phases.map(|s| encoder.text(s)));
        }
        Self { encoder, chain }
    }

    pub fn judge(&self, text: &[&str]) -> Option<(bool, Trace)> {
        let states: Vec<_> = text.iter().map(|s| self.encoder.text(s)).collect();
        let (_, trace) = self.chain.nearest(&states)?;
        Some((
            trace.error <= 0.36 && trace.closure <= 0.49 && trace.peak <= 0.59,
            trace,
        ))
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
    let w = [0.13, -0.2, 0.7];
    let k = [-0.6, 0.2, 0.5];
    let (_, g) = decision_loss(w, k, -1.);
    for (i, &a) in g.iter().enumerate() {
        let (mut p, mut n) = (w, w);
        p[i] += 1e-6;
        n[i] -= 1e-6;
        let d = (decision_loss(p, k, -1.).0 - decision_loss(n, k, -1.).0) / 2e-6;
        max = max.max((a - d).abs());
    }
    max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_text_projection_has_exact_gradient() {
        assert!(gradient_error() < 1e-7);
    }
}
