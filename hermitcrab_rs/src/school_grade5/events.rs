//! Open-vocabulary 3D event states learned from independent clause supervision.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};

use super::bezier_thought::{
    fit_track, intersection, DistilledBeam, DynamicBezierChain, Point, Trace, Validation,
};
use super::curriculum::{
    EVENTS, NARRATIVE_DEV, NARRATIVE_PROPOSALS, PROCESS, PROCESS_DEV, PROCESS_PROPOSALS, QUERIES,
    STORIES,
};
use crate::math3d::{dot3, FastRng};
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

const KEYS: usize = 7;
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
                std::array::from_fn(|_| std::array::from_fn(|_| 0.35 * rng.next_normal()))
            }),
            bias: [0.25; 3],
            output: std::array::from_fn(|_| 0.45 * rng.next_normal()),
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

struct MergeHead([MergeCell; 2]);

impl MergeHead {
    fn new() -> Self {
        let mut rng = FastRng::new(0x50218);
        Self(std::array::from_fn(|_| MergeCell::new(&mut rng)))
    }

    fn score(&self, x: &Keys, count: usize) -> f64 {
        self.0[..count].iter().map(|c| c.score(x)).sum()
    }

    fn learn(&mut self, lessons: &[(Keys, f64)], cell: usize) {
        for _ in 0..420 {
            let mut writes = 0;
            for (x, y) in lessons {
                let margin = y * self.score(x, cell + 1);
                if margin >= 1. {
                    continue;
                }
                let slope = -y / (1. + margin.exp());
                let g = self.0[cell].gradient(x, slope);
                for (p, d) in self.0[cell].params_mut().zip(g.params()) {
                    *p -= 0.045 * d;
                }
                writes += 1;
            }
            if writes == 0 {
                break;
            }
        }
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
        let first = out.readout.0[0]
            .params()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        out.readout.learn(&lessons, 1);
        assert!(out.readout.0[0].params().map(|v| v.to_bits()).eq(first));
        let hits = lessons
            .iter()
            .filter(|(k, y)| out.readout.score(k, 2) * y > 0.)
            .count();
        println!(
            "[G5 narrative curriculum] two-cell merge {hits}/{}; first cell bit drift=0",
            lessons.len()
        );
        let dev = NARRATIVE_DEV
            .iter()
            .flat_map(|&(story, _, _, yes, no)| {
                [(yes, true), (no, false)]
                    .into_iter()
                    .filter_map(|(q, gold)| {
                        out.features(story, q)
                            .map(|(k, _, _)| (out.readout.score(&k, 2), gold))
                    })
            })
            .collect::<Vec<_>>();
        let mut cuts = vec![0.];
        let mut scores = dev.iter().map(|&(s, _)| s).collect::<Vec<_>>();
        scores.sort_by(f64::total_cmp);
        cuts.extend(
            scores
                .windows(2)
                .map(|w| 0.5 * (w[0] + w[1]))
                .filter(|&cut| cut >= 0.),
        );
        cuts.extend(scores.iter().copied().filter(|&cut| cut >= 0.));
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
        out.threshold = cuts
            .into_iter()
            .max_by(|&a, &b| {
                objective(a)
                    .total_cmp(&objective(b))
                    .then_with(|| {
                        let false_positives =
                            |cut| dev.iter().filter(|&&(s, gold)| !gold && s > cut).count();
                        false_positives(b).cmp(&false_positives(a))
                    })
                    .then_with(|| b.total_cmp(&a))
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
        println!("[G5 Narrative dev calibration] examples={} balanced accuracy {:.3} -> {:.3}; threshold={:+.4}",dev.len(),0.5*objective(0.),0.5*objective(out.threshold),out.threshold);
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

    fn bundle(&self, story: &str, query: &str) -> MultiBezierBundle {
        let tags = self.tagger.tag(query, true);
        let subject = initial_actor(&tags).unwrap_or("");
        let query_tokens = atoms(query.strip_prefix(subject).unwrap_or(query));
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
            for clause in sentence
                .split(['，', '、', '：'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                turn += 1;
                let tags = self.tagger.tag(clause, true);
                let observed = initial_actor(&tags);
                let shared = prefix(query, clause);
                let predicate = if shared >= 2 && observed.is_none() {
                    let end = clause
                        .char_indices()
                        .nth(shared.min(3))
                        .map_or(clause.len(), |(i, _)| i);
                    &clause[end..]
                } else {
                    observed
                        .and_then(|a| clause.strip_prefix(a))
                        .unwrap_or(clause)
                };
                let state = self.state(predicate);
                // The outcome track receives all clauses with no role-label writeback.
                let event = self.encoder.text(clause);
                sums[2] = add3(sums[2], [event[1], event[1], event[2]]);
                counts[2] += 1;
                let side = if shared >= 2
                    || (!subject.is_empty() && !pronoun(subject) && observed == Some(subject))
                {
                    Some(0)
                } else if observed.is_some_and(pronoun) {
                    let score = previous.map(|p| {
                        p.map_or(0., |(i, v)| {
                            let q = dot3(state, v);
                            ((1. / (turn - i) as f64).sqrt() / (1. + (-q).max(0.)) + q.max(0.))
                                .powi(2)
                        })
                    });
                    (score[0] != score[1]).then_some(usize::from(score[1] > score[0]))
                } else if observed.is_some() {
                    Some(1)
                } else {
                    active
                };
                if let Some(side) = side {
                    previous[side] = Some((turn, state));
                    active = Some(side);
                    sums[side] = add3(sums[side], state);
                    counts[side] += 1;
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
        let query = self.state(hypothesis);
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
        let recent = f64::from(
            ["后来", "最后", "最终", "起初", "原先"]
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
        let p = if query[0].abs() > 0.12 {
            query[0]
        } else {
            0.35
        };
        let alignment = bundle.alignment;
        let keys = [
            [prior[0], prior[1], prior[2]],
            [prior[3], coverage, other_fit],
            [t0[0] * p, a[0] * p, (a[0] - t0[0]) * p],
            [(a[0] - b[0]) * p, a[1] - b[1], alignment[0] - alignment[1]],
            [
                event_fit * resonance(a, e),
                event_fit * resonance(b, e),
                e[2],
            ],
            [every, recent, p],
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
                    self.readout.score(&k, 2) > self.threshold,
                    Some((CLASSES[class], trace)),
                )
            })
    }

    pub fn bits(&self) -> (Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<u64>) {
        let readout = std::iter::once(self.threshold.to_bits())
            .chain(
                self.readout
                    .0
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

pub(super) struct Process {
    encoder: EventEncoder,
    pub chain: DynamicBezierChain,
    distilled: DistilledBeam,
}

impl Process {
    pub fn teach() -> Self {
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
        for (i, (phases, _)) in PROCESS.iter().enumerate() {
            chain.observe(i, &phases.map(|s| Self::phase(&encoder, s)));
        }
        let points = |phases: &[&str; 4]| phases.map(|s| Self::phase(&encoder, s)).to_vec();
        let proposals = PROCESS_PROPOSALS
            .iter()
            .enumerate()
            .map(|(class, seq)| (class, points(seq)))
            .collect::<Vec<_>>();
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
        Self {
            encoder,
            chain,
            distilled,
        }
    }

    fn phase(encoder: &EventEncoder, text: &str) -> Point {
        // Match known local fragments without treating unmatched prose as zero-valued votes.
        let known = atoms(text)
            .into_iter()
            .filter(|k| encoder.0.contains_key(k))
            .collect();
        encoder.state(&known)
    }

    pub fn bits(&self) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        (self.chain.bits(), self.distilled.bits())
    }

    pub fn judge(&self, text: &[&str]) -> Option<(bool, Trace)> {
        let states: Vec<_> = text.iter().map(|s| Self::phase(&self.encoder, s)).collect();
        let (class, fallback) = self.chain.nearest(&states)?;
        let trace = self
            .distilled
            .match_class(class, &states)
            .unwrap_or(fallback);
        Some((process_gate(trace), trace))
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
    let inputs = std::array::from_fn(|i| [0.2 * i as f64, -0.3, 0.08]);
    let objective = |s: f64| s.max(0.) + (-s.abs()).exp().ln_1p();
    let ds = 1. / (1. + (-h.score(&inputs, 2)).exp());
    for i in 0..2 {
        let grad = h.0[i].gradient(&inputs, ds);
        for (j, g) in grad.params().enumerate() {
            *h.0[i].params_mut().nth(j).unwrap() += 1e-6;
            let plus = objective(h.score(&inputs, 2));
            *h.0[i].params_mut().nth(j).unwrap() -= 2e-6;
            let minus = objective(h.score(&inputs, 2));
            *h.0[i].params_mut().nth(j).unwrap() += 1e-6;
            max = max.max((g - (plus - minus) / 2e-6).abs());
        }
    }
    max
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
