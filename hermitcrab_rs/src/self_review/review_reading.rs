//! Clause-local actor binding, recency, and independent bipolar attitude evidence.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};

use crate::math3d::{dot3, FastRng};

use crate::school_grade1::{is_cjk, PureSensoryOrgan3};
use crate::school_grade4::sensory_commonsense::{audit_neutral, grow_review_attitudes};

use super::review_head::{error, winner, Keys, LocalHead, EPS};

pub(crate) type Story = (&'static str, &'static str, &'static str);

const ATTITUDES: &[(&str, &str)] = &[
    ("负责", "敷衍"),
    ("留心", "大意"),
    ("看护", "撇下"),
    ("相助", "袖手"),
    ("放心", "担心"),
    ("关心", "冷漠"),
    ("理会", "忽略"),
    ("坚持", "退缩"),
    ("勤快", "偷懒"),
    ("镇定", "慌忙"),
    ("主动", "旁观"),
];

const LESSONS: &[Story] = &[
    (
        "小满起先反对在走廊摆花。阿禾喜欢这主意。小满后来发现还有空地，便赞同了。",
        "小满后来赞同摆花",
        "小满一直反对摆花",
    ),
    (
        "小钟原本赞同把玩具留在班里。小万反对。小钟后来问过同学，改为反对。",
        "小钟最后反对把玩具留在班里",
        "小钟最后赞同把玩具留在班里",
    ),
    (
        "春雨愿意照顾病中的伙伴。冬云不愿意去。她当天就给伙伴送来了饭。",
        "春雨肯照顾伙伴",
        "冬云肯照顾伙伴",
    ),
    (
        "阿梅坚持排练。阿健先认真练习，后来怕累就放弃了。他也没有报名。",
        "阿健后来不愿意排练",
        "阿健没有放弃排练",
    ),
    (
        "小凡说要把木偶还给同桌。阿静却想抢走木偶。放学后小凡把它交还了。",
        "小凡愿意归还木偶",
        "阿静愿意归还木偶",
    ),
    (
        "大勇嫌弃旧球鞋。小叶帮忙洗好了球鞋。第二天她又修好了鞋带。",
        "小叶肯爱护旧鞋",
        "大勇肯爱护旧鞋",
    ),
    (
        "小孙起初喜欢一个人做游戏。小杨想和大家分享玩具。后来小孙也愿意和大家玩了。",
        "小孙后来愿意和大家玩",
        "小孙一直拒绝和大家玩",
    ),
    (
        "小叶本来不肯帮忙。小冬说愿意相助。下课后他又留下看护教室里的金鱼。",
        "小冬愿意相助",
        "小叶愿意相助",
    ),
];

pub(crate) fn training_stories(original: &[Story]) -> impl Iterator<Item = Story> + '_ {
    original.iter().chain(LESSONS).copied()
}

pub(super) struct ReviewOrgan3(PureSensoryOrgan3);

impl ReviewOrgan3 {
    fn with_lessons(mut affect: PureSensoryOrgan3) -> Self {
        for &(positive, negative) in ATTITUDES {
            // Add only unseen poles; a word can already have a different teacher pair.
            let p = affect.get_polarity(positive);
            let n = affect.get_polarity(negative);
            if p < 0. || n > 0. {
                continue;
            }
            if p == 0. {
                affect.polarity.entry(positive.into()).or_insert(1.);
            }
            if n == 0. {
                affect.polarity.entry(negative.into()).or_insert(-1.);
            }
            if !affect.opposite_pair.contains_key(positive)
                && !affect.opposite_pair.contains_key(negative)
            {
                affect
                    .opposite_pair
                    .insert(positive.into(), negative.into());
                affect
                    .opposite_pair
                    .insert(negative.into(), positive.into());
            }
        }
        Self(affect)
    }

    pub fn build<'a>(
        original: &PureSensoryOrgan3,
        tagger: &Jieba,
        documents: impl IntoIterator<Item = (usize, usize, &'a str)>,
    ) -> Result<Self, String> {
        let mut model = Self::with_lessons(original.clone());
        let (p, n) = grow_review_attitudes(&mut model.0, tagger, documents);
        let additions = model
            .0
            .polarity
            .iter()
            .filter(|(w, _)| !original.polarity.contains_key(*w))
            .map(|(w, p)| (w.as_str(), format!("{p:+.3}")))
            .collect::<BTreeMap<_, _>>();
        println!("[ReviewOrgan3] corpus +{p}/-{n}");
        for (label, sign) in [("positive", '+'), ("negative", '-')] {
            let signed = additions
                .iter()
                .filter(|(_, p)| p.starts_with(sign))
                .collect::<BTreeMap<_, _>>();
            println!("[ReviewOrgan3 {label}] {signed:?}");
        }
        println!(
            "[ReviewOrgan3] neutral={}/24, both exact and sentence strictly IEEE +0.0",
            model.neutral()?
        );
        Ok(model)
    }

    pub fn neutral(&self) -> Result<usize, String> {
        let checked = audit_neutral(&self.0)?;
        if checked != 24 {
            return Err(format!("expected 24 audited neutral terms, got {checked}"));
        }
        Ok(checked)
    }

    fn polarity(&self, tags: &[Tag<'_>]) -> f64 {
        let mut sum = 0.;
        let mut mass = 0.;
        let mut negate = 0;
        for token in tags {
            let eligible = token.tag.starts_with(['a', 'v', 'd', 'i', 'l']);
            let mut fragment = token.word;
            for prefix in ["并非", "没有", "没", "不", "未"] {
                if let Some(tail) = fragment.strip_prefix(prefix) {
                    if self.0.get_polarity(fragment) == 0.0 {
                        fragment = tail;
                        negate = 3;
                    }
                    break;
                }
            }
            if fragment.is_empty() {
                continue;
            }
            // Restrict transfer to action and descriptive tokens. A character inside a
            // person or object name is not a lexical attitude observation.
            if eligible {
                let natural = self.0.get_polarity(fragment);
                let inferred = if natural == 0.0 && token.tag.starts_with(['v', 'a']) {
                    fragment
                        .chars()
                        .next()
                        .filter(|_| fragment.chars().count() > 1)
                        .map(|c| 0.4 * self.0.get_polarity(c.encode_utf8(&mut [0; 4])))
                        .unwrap_or(0.)
                } else if token.tag.starts_with('d') && fragment.chars().count() == 1 {
                    0.
                } else {
                    natural
                };
                if inferred != 0. {
                    sum += if negate > 0 { -inferred } else { inferred };
                    mass += inferred.abs();
                    negate = 0;
                    continue;
                }
            }
            negate = (negate - 1).max(0);
        }
        sum / (1. + mass)
    }
}

fn pronoun(word: &str) -> bool {
    matches!(word, "他" | "她" | "它" | "他们" | "她们" | "它们")
}

fn front<'a>(tags: &[Tag<'a>]) -> Vec<&'a str> {
    tags.iter()
        .take_while(|t| !t.tag.starts_with(['v', 'a', 'c', 'p', 'u']) && t.word.chars().all(is_cjk))
        .take(5)
        .map(|t| t.word)
        .collect()
}

fn initial_entity<'a>(tags: &[Tag<'a>]) -> Option<&'a str> {
    tags.iter()
        .take_while(|t| !t.tag.starts_with(['v', 'p']))
        .take(5)
        .find(|t| t.tag.starts_with("nr") || pronoun(t.word))
        .or_else(|| tags.first().filter(|t| t.tag.starts_with(['n', 'r'])))
        .map(|t| t.word)
}

fn shared_prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(x, y)| x == y && is_cjk(*x))
        .count()
}

fn prefix_evidence(hypothesis: &str, clause: &str, proposed: &str, actor: Option<&str>) -> f64 {
    // A tokenizer may join an unseen leading name with its predicate, or split it
    // differently in the two sentences. Use only left-boundary character agreement
    // for that fallback, never a shared name or object in the middle of a sentence.
    if !proposed.is_empty() && !pronoun(proposed) && actor == Some(proposed) {
        1.0
    } else if shared_prefix(hypothesis, clause) >= 2 {
        0.85
    } else {
        0.0
    }
}

fn lexical_alignment(a: &str, b: &str) -> f64 {
    use std::collections::BTreeMap;
    // A character occurrence in an unseen verb can corroborate a small piece of an
    // action, independently of the tagger's segmentation. Longer matches are stronger.
    fn atoms(s: &str) -> BTreeMap<[char; 2], f64> {
        let mut weights = BTreeMap::new();
        let mut prev = None;
        for c in s.chars() {
            if !is_cjk(c) {
                prev = None;
                continue;
            }
            weights.insert(['\0', c], 0.25);
            if let Some(p) = prev {
                weights.insert([p, c], 0.75);
            }
            prev = Some(c);
        }
        weights
    }
    let a = atoms(a);
    let b = atoms(b);
    let shared = a
        .iter()
        .filter_map(|(key, w)| b.get(key).map(|_| *w))
        .sum::<f64>();
    shared / (1. + (a.values().sum::<f64>() * b.values().sum::<f64>()).sqrt())
}

fn action_terms<'a>(tags: &[Tag<'a>]) -> BTreeSet<&'a str> {
    tags.iter()
        .filter(|t| t.tag.starts_with(['v', 'a']) && t.word.chars().count() > 1)
        .map(|t| t.word)
        .collect()
}

#[derive(Default)]
struct Trace {
    first: Option<f64>,
    last: f64,
    weight: f64,
    total: f64,
    overlap: f64,
}

impl Trace {
    fn record(&mut self, p: f64, weight: f64, overlap: f64) {
        self.overlap = self.overlap.max(weight * overlap);
        self.weight += weight;
        if p != 0. {
            self.first.get_or_insert(p);
            self.last = p;
            self.total += weight * p;
        }
    }
}

fn antecedent_weights(seen: [Option<(usize, f64)>; 2], turn: usize, p: f64) -> [f64; 2] {
    let sites = seen.iter().flatten().count();
    let strongest = seen
        .iter()
        .flatten()
        .map(|&(_, prev)| p * prev)
        .fold(0., f64::max);
    seen.map(|site| {
        site.map_or(0., |(at, prev)| {
            let proximity = 1. / (turn - at) as f64;
            let resonance = p * prev;
            let aligned = 1. + resonance.max(0.);
            // With corroborated alignment elsewhere, a disagreeing recent observer
            // loses the proximity advantage. With no corroboration keep recency.
            let inhibition = if sites > 1 && strongest > 0. {
                1. / (1. + (-resonance).max(0.) / strongest)
            } else {
                1.
            };
            let distance = if sites > 1 && strongest > 0. {
                proximity.sqrt()
            } else {
                proximity
            };
            ((distance + resonance.max(0.)) * aligned * inhibition)
                .max(0.)
                .powi(2)
        })
    })
}

fn features(tagger: &Jieba, affect: &ReviewOrgan3, passage: &str, hypothesis: &str) -> ReadingKeys {
    let query = tagger.tag(hypothesis, true);
    let query_front = front(&query);
    let prefix = initial_entity(&query)
        .or_else(|| query_front.first().copied())
        .unwrap_or_default();
    let query_actions = action_terms(&query);
    let hypothesis_p = affect.polarity(&query);
    let (mut matched, mut contrast) = (Trace::default(), Trace::default());
    let mut binding = [0.0_f64; 3];
    let mut seen = [None::<(usize, f64)>; 2];
    let mut turn = 0usize;
    for (sentence, text) in passage
        .split(['。', '；', '！', '？', ';', '!', '?'])
        .filter(|s| !s.trim().is_empty())
        .enumerate()
    {
        let mut previous = None;
        for clause in text
            .split(['，', ',', '：', ':'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            turn += 1;
            let tags = tagger.tag(clause, true);
            let actor = initial_entity(&tags);
            let p = affect.polarity(&tags);
            let actions = action_terms(&tags);
            let shared = shared_prefix(hypothesis, clause);
            let predicate_offset = hypothesis
                .char_indices()
                .nth(shared)
                .map_or(hypothesis.len(), |(i, _)| i);
            let (predicate, body) = if shared >= 2 {
                let body_offset = clause
                    .char_indices()
                    .nth(shared)
                    .map_or(clause.len(), |(i, _)| i);
                (&hypothesis[predicate_offset..], &clause[body_offset..])
            } else {
                (hypothesis, clause)
            };
            let overlap = actions.intersection(&query_actions).count() as f64
                / (1. + actions.union(&query_actions).count() as f64)
                + 0.25 * lexical_alignment(predicate, body);
            let bound = prefix_evidence(hypothesis, clause, prefix, actor);
            let routed = if bound > 0. {
                Some((0, bound))
            } else if actor.is_some_and(pronoun) {
                // Compare prior actors in a two-site local attention pool, never the whole passage.
                let weights = antecedent_weights(seen, turn, p);
                let total = weights.iter().sum::<f64>();
                if total > 0. {
                    for (side, w) in weights.into_iter().enumerate() {
                        let w = w / total;
                        if w == 0. {
                            continue;
                        }
                        let into = if side == 0 {
                            &mut matched
                        } else {
                            &mut contrast
                        };
                        if w > 0.5 {
                            into.record(p, w, overlap);
                        } else {
                            into.total += w * p;
                            into.weight += w;
                        }
                        if side == 0 {
                            binding[sentence.min(2)] = binding[sentence.min(2)].max(w);
                        }
                    }
                    previous = Some((usize::from(weights[1] > weights[0]), 0.5));
                }
                None
            } else if actor.is_some() {
                Some((1, 1.))
            } else {
                previous.map(|(side, w)| (side, w * 0.75))
            };
            if let Some((side, weight)) = routed {
                let into = if side == 0 {
                    &mut matched
                } else {
                    &mut contrast
                };
                into.record(p, weight, overlap);
                if side == 0 {
                    binding[sentence.min(2)] = binding[sentence.min(2)].max(weight);
                }
                seen[side] = Some((turn, into.last));
                previous = Some((side, weight));
            }
        }
    }
    let first = matched.first.unwrap_or_default();
    let other = contrast.last;
    // Local 3D keys: binding, subject trajectory, subject/contrast/hypothesis resonance,
    // isolated action evidence and grammatical scope. No key sets the label.
    let universal = f64::from(
        ["一直", "始终", "一贯", "从不", "从未"]
            .iter()
            .any(|word| hypothesis.contains(word)),
    );
    let reversal = (-first * matched.last).max(0.);
    [
        binding.map(|v| 0.3 * v),
        [
            matched.last - other,
            matched.total / matched.weight.max(1.) - contrast.total / contrast.weight.max(1.),
            first * matched.last,
        ],
        [
            matched.last * hypothesis_p,
            other * hypothesis_p,
            (matched.last - other) * hypothesis_p,
        ],
        [
            matched.overlap,
            contrast.overlap,
            matched.overlap - contrast.overlap,
        ],
        [universal, reversal, universal * reversal],
    ]
}

type ReadingKeys = Keys<5>;

#[derive(Clone)]
struct ResidualCell {
    query: [ReadingKeys; 3],
    bias: [f64; 3],
    output: [[f64; 3]; 2],
}

impl ResidualCell {
    fn new() -> Self {
        let mut rng = FastRng::new(0x401405);
        Self {
            query: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| 0.45 * rng.next_normal()))
            }),
            bias: [0.25; 3],
            output: std::array::from_fn(|_| std::array::from_fn(|_| 0.15 * rng.next_normal())),
        }
    }

    fn preactivation(&self, x: &ReadingKeys) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.bias[i]
                + self.query[i]
                    .iter()
                    .zip(x)
                    .map(|(&q, &k)| dot3(q, k))
                    .sum::<f64>()
        })
    }

    fn scores(&self, x: &ReadingKeys, base: [f64; 2]) -> [f64; 2] {
        let h = self.preactivation(x).map(|z| z.max(0.).powi(2));
        std::array::from_fn(|i| base[i] + dot3(h, self.output[i]))
    }

    fn gradient(&self, x: &ReadingKeys, base: [f64; 2], label: usize) -> (f64, Self, ReadingKeys) {
        let z = self.preactivation(x);
        let h = z.map(|v| v.max(0.).powi(2));
        let scores = self.scores(x, base);
        let mut loss = 0.;
        let mut ds = [0.; 2];
        for c in 0..2 {
            let sign = if c == label { 1. } else { -1. };
            let margin = sign * scores[c];
            loss += (-margin).max(0.) + (-margin.abs()).exp().ln_1p();
            ds[c] = -sign / (1. + margin.exp());
        }
        let bias = std::array::from_fn(|i| {
            2. * z[i].max(0.) * (ds[0] * self.output[0][i] + ds[1] * self.output[1][i])
        });
        let query = std::array::from_fn(|i| x.map(|k| k.map(|v| bias[i] * v)));
        let output = ds.map(|a| h.map(|v| a * v));
        let dx = std::array::from_fn(|k| {
            std::array::from_fn(|j| (0..3).map(|i| bias[i] * self.query[i][k][j]).sum())
        });
        (
            loss,
            Self {
                query,
                bias,
                output,
            },
            dx,
        )
    }

    fn parameters(&self) -> impl Iterator<Item = &f64> {
        self.query
            .iter()
            .flatten()
            .flatten()
            .chain(&self.bias)
            .chain(self.output.iter().flatten())
    }

    fn parameters_mut(&mut self) -> impl Iterator<Item = &mut f64> {
        self.query
            .iter_mut()
            .flatten()
            .flatten()
            .chain(&mut self.bias)
            .chain(self.output.iter_mut().flatten())
    }

    fn step(&mut self, x: &ReadingKeys, base: [f64; 2], label: usize) {
        let (_, gradient, _) = self.gradient(x, base, label);
        for (p, g) in self.parameters_mut().zip(gradient.parameters()) {
            *p -= 0.035 * g;
        }
    }

    fn gradient_error(&self, x: &ReadingKeys, base: [f64; 2], label: usize) -> f64 {
        let (_, grad, dx) = self.gradient(x, base, label);
        let loss = |cell: &Self, x: &ReadingKeys| cell.gradient(x, base, label).0;
        let mut worst: f64 = 0.;
        for (i, g) in grad.parameters().enumerate() {
            let (mut plus, mut minus) = (self.clone(), self.clone());
            *plus.parameters_mut().nth(i).unwrap() += EPS;
            *minus.parameters_mut().nth(i).unwrap() -= EPS;
            worst = worst.max(error(*g, loss(&plus, x), loss(&minus, x)));
        }
        for (i, key) in dx.iter().enumerate() {
            for (j, g) in key.iter().enumerate() {
                let (mut plus, mut minus) = (*x, *x);
                plus[i][j] += EPS;
                minus[i][j] -= EPS;
                worst = worst.max(error(*g, loss(self, &plus), loss(self, &minus)));
            }
        }
        worst
    }
}

pub(crate) struct ReviewReading {
    organ: ReviewOrgan3,
    tagger: Jieba,
    head: LocalHead<2, 5>,
    residual: ResidualCell,
}

impl ReviewReading {
    pub(super) fn teach(
        organ: ReviewOrgan3,
        tagger: Jieba,
        original: &[Story],
        dev: &[Story],
    ) -> Self {
        let mut model = Self {
            organ,
            tagger,
            head: LocalHead::new(0x4014),
            residual: ResidualCell::new(),
        };
        let encode = |&(s, yes, no): &Story| [(model.keys(s, yes), 1), (model.keys(s, no), 0)];
        let rows = original
            .iter()
            .chain(LESSONS)
            .flat_map(encode)
            .collect::<Vec<_>>();
        let development = dev.iter().flat_map(encode).collect::<Vec<_>>();
        let count = |predict: &dyn Fn(&ReadingKeys) -> usize, rows: &[(ReadingKeys, usize)]| {
            let mut counts = [0; 2];
            for (k, gold) in rows {
                counts[*gold] += usize::from(predict(k) == *gold);
            }
            counts
        };

        // Bounded streaming rehearsal: only mistakes or small-margin lessons can write.
        for _ in 0..128 {
            let mut writes = 0;
            for (x, label) in &rows {
                let scores = model.head.scores(x);
                if scores[*label] - scores[1 - *label] < 1. {
                    let (_, dq, _) = model.head.gradient(x, *label);
                    model.head.step(dq, 0.055);
                    writes += 1;
                }
            }
            if writes == 0 {
                break;
            }
        }
        let base_train = count(&|k| model.head.predict(k), &rows);
        let base_dev = count(&|k| model.head.predict(k), &development);
        let sealed = model.head.bits().collect::<Vec<_>>();
        let replay = rows
            .iter()
            .map(|(x, label)| (x, model.head.scores(x), *label))
            .collect::<Vec<_>>();
        // The new cell alone replays unresolved margins; the old cell is read-only.
        for _ in 0..1536 {
            let mut writes = 0;
            for &(x, base, label) in &replay {
                let scores = model.residual.scores(x, base);
                if scores[label] - scores[1 - label] < 1.5 {
                    model.residual.step(x, base, label);
                    writes += 1;
                }
            }
            if writes == 0 {
                break;
            }
        }
        assert!(model.head.bits().eq(sealed));
        let predict = |k: &ReadingKeys| winner(model.scores(k));
        println!("[Review-C14 curriculum] TN/TP {base_train:?} → {:?}/{} per label; independent dev {base_dev:?} → {:?}/{}; base-cell drift=0",
            count(&predict,&rows), rows.len()/2, count(&predict,&development), dev.len());
        model
    }

    pub(crate) fn keys(&self, text: &str, query: &str) -> ReadingKeys {
        features(&self.tagger, &self.organ, text, query)
    }

    pub(crate) fn scores(&self, x: &ReadingKeys) -> [f64; 2] {
        self.residual.scores(x, self.head.scores(x))
    }

    pub(crate) fn neutral(&self) -> Result<usize, String> {
        self.organ.neutral()
    }

    pub(super) fn bits(&self) -> (Vec<u64>, BTreeMap<String, u64>, BTreeMap<String, String>) {
        (
            self.head
                .bits()
                .chain(self.residual.parameters().map(|p| p.to_bits()))
                .collect(),
            self.organ
                .0
                .polarity
                .iter()
                .map(|(w, p)| (w.clone(), p.to_bits()))
                .collect(),
            self.organ
                .0
                .opposite_pair
                .iter()
                .map(|(a, b)| (a.clone(), b.clone()))
                .collect(),
        )
    }
}

pub(super) fn gradient_error() -> f64 {
    let tagger = Jieba::new();
    let organ = ReviewOrgan3::with_lessons(PureSensoryOrgan3::new());
    let x = features(
        &tagger,
        &organ,
        "小李起初敷衍。她后来学会负责。",
        "小李并非一直敷衍",
    );
    let base = LocalHead::<2, 5>::new(19);
    let mut cell = ResidualCell::new();
    cell.step(&x, base.scores(&x), 1);
    base.gradient_error(&x, 1)
        .max(cell.gradient_error(&x, base.scores(&x), 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_and_gradient() {
        let organ = ReviewOrgan3::with_lessons(PureSensoryOrgan3::new());
        assert_eq!(organ.neutral().unwrap(), 24);
        assert!(gradient_error() < 1e-7);
    }

    #[test]
    fn sampling_unseen_predicates_does_not_depend_on_a_dictionary_boundary() {
        let a = lexical_alignment("掸净外套", "掸去雪片");
        assert!(a > lexical_alignment("折小方块", "掸去雪片"));
        assert!(lexical_alignment("掸去雪片", "掸去雪片") > a);
    }

    #[test]
    fn open_subject_binding_survives_inconsistent_token_boundaries() {
        assert!(prefix_evidence("云栗愿意上课", "云栗读了故事", "云栗愿", None) > 0.);
        assert_eq!(
            prefix_evidence("云栗愿意上课", "小周叫云栗上课", "云栗愿", Some("小周")),
            0.
        );
        let organ = ReviewOrgan3::with_lessons(PureSensoryOrgan3::new());
        let tagger = Jieba::new();
        let story = "眠璞找出纸盒。隅翡端来水盆。后来有人开了门。";
        let a = features(&tagger, &organ, story, "眠璞乐于整理纸盒");
        let b = features(&tagger, &organ, story, "隅翡乐于整理纸盒");
        assert!(a[0][0] > b[0][0] && a[0][1] < b[0][1]);
    }

    #[test]
    fn a_contradicting_recent_observer_does_not_capture_pronoun() {
        let sites = [Some((1, 0.5)), Some((2, -0.5))];
        let by_attitude = antecedent_weights(sites, 3, 0.5);
        assert!(by_attitude[0] > by_attitude[1]);
        let only_recent = antecedent_weights(sites, 3, 0.0);
        assert!(only_recent[1] > only_recent[0]);
        let organ = ReviewOrgan3::with_lessons(PureSensoryOrgan3::new());
        let tagger = Jieba::new();
        let a = features(
            &tagger,
            &organ,
            "小王主动。小李旁观。她继续负责。",
            "小王主动",
        );
        assert!(a[0][2] > 0.15, "{a:?}");
    }

    #[test]
    fn temporal_quantifier_exposes_a_reversal_without_setting_the_label() {
        let organ = ReviewOrgan3::with_lessons(PureSensoryOrgan3::new());
        let tagger = Jieba::new();
        let text = "小王起初负责。小王后来敷衍。";
        let universal = features(&tagger, &organ, text, "小王始终负责");
        let later = features(&tagger, &organ, text, "小王后来负责");
        assert!(
            universal[4][1] > 0. && universal[4][2] > 0.,
            "{universal:?}"
        );
        assert_eq!(later[4][2], 0.);
    }

    #[test]
    fn role_swap_temporal_reversal_and_pronoun() {
        let mut organ = ReviewOrgan3::with_lessons(PureSensoryOrgan3::new());
        organ.0.teach_bipolar_pair("赞同", "反对");
        let tagger = Jieba::new();
        let f = |s, h| features(&tagger, &organ, s, h);
        let s = "小王赞同。小李反对。";
        assert!(f(s, "小王赞同")[2][0] > 0.);
        assert!(f(s, "小李赞同")[2][0] < 0.);
        let changed = f("小王赞同。她后来反对。", "小王赞同");
        assert!(changed[0][1] > 0. && changed[1][2] < 0. && changed[2][0] < 0.);
        assert!(f(s, "小王并非赞同")[2][0] < 0.);
    }
}
