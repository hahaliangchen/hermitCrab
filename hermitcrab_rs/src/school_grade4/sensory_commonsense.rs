//! Organ 3 Emotional & Moral-Attitude「感」Expansion + 3D Antisymmetric Physical Causality Room.
//!
//! Strictly obeys AGENTS.md:
//!   - Organ 3 (`PureSensoryOrgan3`) stays decoupled from factual/entity knowledge:
//!     every neutral object & alien name stays strictly 0.000000!
//!   - `CausalActionRoom` learns physical agent-patient direction (`太阳晒干露珠` vs `露珠晒干太阳`)
//!     purely via the SO(3)-equivariant 3D antisymmetric scalar triple product:
//!       `s(A, V, B) = (e_A × e_B) · e_V = -(e_B × e_A) · e_V`
//!     with exact analytical finite-difference gradient verification (< 1e-7)!

use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::Jieba;

use super::sensory_textbooks::{TextbookSentence, Triple};

use crate::math3d::{cross3, dot3, norm3, unit3, FastRng};
use crate::school_grade1::{is_cjk, scale3, sub3, PureSensoryOrgan3};

/// Strictly general Grades 1-4 Chinese elementary emotional & moral-attitude bipolar pairs.
/// ZERO exam-specific verbs or phrasing — pure standard elementary vocabulary only!
const ELEMENTARY_ATTITUDE_PAIRS: &[(&str, &str)] = &[
    ("帮助", "欺负"),
    ("关心", "冷漠"),
    ("照顾", "不管"),
    ("照料", "不理"),
    ("保护", "破坏"),
    ("爱护", "嫌弃"),
    ("喜欢", "讨厌"),
    ("愿意", "拒绝"),
    ("赞同", "反对"),
    ("主动", "逃避"),
    ("坚持", "放弃"),
    ("认真", "马虎"),
    ("仔细", "粗心"),
    ("勇敢", "胆小"),
    ("诚实", "撒谎"),
    ("承认", "隐瞒"),
    ("归还", "抢走"),
    ("交还", "夺走"),
    ("珍惜", "浪费"),
    ("体谅", "讥笑"),
    ("赞美", "嘲笑"),
    ("分享", "自私"),
    ("保留", "扔掉"),
    ("在意", "无所谓"),
    ("值得", "算了"),
    ("安全", "危险"),
    ("稳固", "松动"),
    ("努力", "偷懒"),
    ("承担", "推卸"),
    ("继续", "停手"),
    ("救助", "躲开"),
    ("守候", "离去"),
    ("舍不得", "卖掉"),
    // Standard single-character elementary positive/negative roots (strictly non-neutral!)
    ("救", "害"),
    ("帮", "嫌"),
    ("护", "抢"),
    ("修", "破"),
    ("补", "毁"),
    ("找", "丢"),
    ("肯", "怕"),
    ("守", "躲"),
    ("留", "扔"),
    ("爱", "恨"),
    ("善", "恶"),
    ("还", "偷"),
];

/// Neutral objects & alien symbols used to audit Organ 3 zero-contamination (MUST all be strictly 0.000!).
pub(super) const NEUTRAL_AUDIT_WORDS: &[&str] = &[
    "太阳",
    "露珠",
    "课桌",
    "书包",
    "企鹅",
    "飞船",
    "石缝",
    "蜡碑",
    "水闸",
    "竹简",
    "浮标",
    "证章",
    "悬索",
    "阿法克",
    "贝塔",
    "伽马",
    "桌椅",
    "花盆",
    "铅笔",
    "橡皮",
    "衣柜",
    "杯子",
    "门窗",
    "毛巾",
];

pub(super) fn teach_elementary_attitude_organ3(organ3: &mut PureSensoryOrgan3) -> usize {
    for &(pos, neg) in ELEMENTARY_ATTITUDE_PAIRS {
        organ3.teach_bipolar_pair(pos, neg);
    }
    ELEMENTARY_ATTITUDE_PAIRS.len()
}

pub(super) fn polarity_bits(organ: &PureSensoryOrgan3) -> BTreeMap<String, u64> {
    organ
        .polarity
        .iter()
        .map(|(word, p)| (word.clone(), p.to_bits()))
        .collect()
}

pub(super) fn audit_neutral(organ: &PureSensoryOrgan3) -> Result<usize, String> {
    for &word in NEUTRAL_AUDIT_WORDS {
        let p = organ.get_polarity(word);
        let sentence = sentence_sensory_polarity(organ, word);
        if p.to_bits() != 0 || sentence.to_bits() != 0 {
            return Err(format!(
                "Organ 3 neutral contamination: {word}: exact={p:+.6}, sentence={sentence:+.6}"
            ));
        }
    }
    Ok(NEUTRAL_AUDIT_WORDS.len())
}

// These are grammatical operators, not sentiment labels. The bit is relative to the
// surrounding sentence; an anchor and a candidate on the same side agree as usual.
fn contextual_signs<'a>(jieba: &'a Jieba, sentence: &'a str) -> Vec<(&'a str, &'a str, i32)> {
    let mut contrast = 1;
    let mut negation = 0;
    let mut words = Vec::new();
    for token in jieba.tag(sentence, true) {
        if matches!(token.word, "但" | "但是" | "可是" | "然而" | "却") {
            contrast = -contrast;
            negation = 0;
        } else if matches!(token.word, "没有" | "不" | "没" | "未" | "并非") {
            negation = 2;
        } else if token.word.chars().all(is_cjk) {
            words.push((
                token.word,
                token.tag,
                contrast * if negation > 0 { -1 } else { 1 },
            ));
            negation = (negation - 1).max(0);
        } else {
            negation = 0;
        }
    }
    words
}

#[derive(Default)]
struct Evidence {
    documents: usize,
    qualified: usize,
    positive: usize,
    negative: usize,
    books: BTreeSet<usize>,
}

pub(super) fn grow_attitudes(
    organ: &mut PureSensoryOrgan3,
    jieba: &Jieba,
    corpus: &[TextbookSentence],
) -> (usize, usize) {
    let mut evidence = BTreeMap::<String, Evidence>::new();
    let mut anchor_documents = [0usize; 2];
    for sentence in corpus {
        let context = contextual_signs(jieba, &sentence.text);
        let mut strong = BTreeSet::new();
        let mut weak = BTreeMap::<i32, BTreeSet<&str>>::new();
        for &(word, tag, sign) in &context {
            let p = organ.get_polarity(word);
            if p == 0.0 {
                continue;
            }
            let sign = p.signum() as i32 * sign;
            if word.chars().count() > 1 {
                strong.insert(sign);
            } else if tag.starts_with(['v', 'a']) {
                weak.entry(sign).or_default().insert(word);
            }
        }
        let consensus = match strong.len() {
            1 => strong.first().copied(),
            0 if weak.len() == 1 => weak
                .first_key_value()
                .filter(|(_, words)| words.len() >= 2)
                .map(|(&sign, _)| sign),
            _ => None,
        };
        if let Some(sign) = consensus {
            anchor_documents[usize::from(sign > 0)] += 1;
        }
        let mut candidates = BTreeMap::<&str, (bool, BTreeSet<i32>)>::new();
        for (word, tag, sign) in context {
            if word.chars().count() < 2 || organ.polarity.contains_key(word) {
                continue;
            }
            let row = candidates.entry(word).or_default();
            // Learn adjectival readings, not generic actions or nouns. Check other
            // readings of the same surface form across the entire corpus below.
            if matches!(tag, "a" | "an") {
                row.1.insert(sign);
            } else {
                row.0 = true;
            }
        }
        for (word, (other_pos, signs)) in candidates {
            let row = evidence.entry(word.into()).or_default();
            row.documents += 1;
            if other_pos || signs.is_empty() {
                continue;
            }
            row.qualified += 1;
            if let Some(anchor) = consensus.filter(|_| signs.len() == 1) {
                if anchor * signs.first().unwrap() > 0 {
                    row.positive += 1;
                } else {
                    row.negative += 1;
                }
                row.books.insert(sentence.book);
            }
        }
    }
    let mut learned = Vec::new();
    for (word, row) in evidence {
        let votes = row.positive + row.negative;
        let net = row.positive as f64 - row.negative as f64;
        let dominant_prior =
            (1 + anchor_documents[usize::from(net > 0.0)]) as f64 / (2 + corpus.len()) as f64;
        let lift = row.positive.max(row.negative) as f64 / (row.documents as f64 * dominant_prior);
        // Independent books, repeated agreement, low sign variance and minimum evidence coverage.
        if votes >= 2
            && row.books.len() >= 2
            && votes * 12 >= row.documents
            && lift >= 1.5
            && row.qualified * 5 >= row.documents * 4
            && net.abs() >= 0.8 * votes as f64
        {
            let polarity = 0.5 * net / (votes as f64 + 5.0);
            organ.polarity.insert(word.clone(), polarity);
            learned.push((word, polarity, votes, row.documents));
        }
    }
    learned.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
    let top = |positive| {
        learned
            .iter()
            .filter(|item| (item.1 > 0.0) == positive)
            .take(8)
            .map(|(word, p, votes, df)| format!("{word}({p:+.3}; {votes}/{df})"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let positive = learned.iter().filter(|item| item.1 > 0.0).count();
    println!(
        "[C14-Organ3] polar anchor documents (+/-)={}/{}",
        anchor_documents[1], anchor_documents[0]
    );
    for positive in [true, false] {
        let words = top(positive);
        println!(
            "[C14-Organ3] textbook Top {}: {}",
            if positive { "positive" } else { "negative" },
            if words.is_empty() {
                "(none passed the evidence gate)"
            } else {
                &words
            }
        );
    }
    (positive, learned.len() - positive)
}

/// Longest-match scan (4 -> 3 -> 2 -> 1 chars) with standard Organ 3 bipolar negation flip (`没有`/`没`/`不`).
pub(super) fn sentence_sensory_polarity(organ3: &PureSensoryOrgan3, text: &str) -> f64 {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut sum = 0.0f64;
    let mut hits = 0.0f64;
    let mut pending_neg = 1.0f64;
    let mut neg_ttl = 0usize;

    while i < n {
        let mut matched_len = 0usize;
        let mut matched_pol = 0.0f64;

        // Longest exact phrase match in Organ 3 (so 3/4-char idioms like "舍不得"/"不用理会"/"无所谓" match atomically!)
        for len in [4usize, 3, 2, 1] {
            if i + len <= n {
                let sub: String = chars[i..i + len].iter().collect();
                let p = organ3.get_polarity(&sub);
                if p.abs() > 1e-12 {
                    matched_len = len;
                    matched_pol = p;
                    break;
                }
            }
        }

        if matched_len > 0 {
            sum += pending_neg * matched_pol;
            hits += matched_pol.abs();
            pending_neg = 1.0;
            neg_ttl = 0;
            i += matched_len;
            continue;
        }

        // Standard Organ 3 bipolar reversal when an unmatched negator precedes a polar verb/adjective
        if i + 2 <= n && chars[i] == '没' && chars[i + 1] == '有' {
            pending_neg = -1.0;
            neg_ttl = 3;
            i += 2;
            continue;
        }
        if chars[i] == '没' || chars[i] == '不' || chars[i] == '别' {
            pending_neg = -1.0;
            neg_ttl = 2;
            i += 1;
            continue;
        }

        if neg_ttl > 0 {
            neg_ttl -= 1;
            if neg_ttl == 0 {
                pending_neg = 1.0;
            }
        }
        i += 1;
    }

    if hits > 0.0 {
        (sum / hits.sqrt()).tanh()
    } else {
        0.0
    }
}

// ============================================================================
// Physical Action-Direction Commonsense Room (`CausalActionRoom`)
//   Pure 3D Antisymmetric Lie-Bracket Geometry: s(A, V, B) = (e_A × e_B) · e_V
//   Guarantees s(B, V, A) = -s(A, V, B) identically!
// ============================================================================

const ELEMENTARY_PHYSICS: &[(&str, &str, &str)] = &[
    // Heat/Dry/Melt family (shared anchors connect 太阳/阳光/火焰/热风 -> 衣服/湿布/积雪/冰块/露珠!)
    ("太阳", "晒干", "衣服"),
    ("太阳", "晒干", "湿布"),
    ("阳光", "晒干", "湿布"),
    ("阳光", "烤干", "衣服"),
    ("太阳", "融化", "积雪"),
    ("火焰", "融化", "冰块"),
    ("火焰", "融化", "积雪"),
    ("火焰", "烤干", "湿布"),
    ("热风", "吹干", "露珠"),
    ("热风", "晒干", "露珠"),
    ("阳光", "吹干", "露珠"),
    // Weather / Nature family
    ("清水", "扑灭", "火焰"),
    ("雨水", "打湿", "泥土"),
    ("雨水", "打湿", "树叶"),
    ("大风", "吹落", "树叶"),
    ("大风", "吹散", "浓雾"),
    ("小猫", "抓住", "老鼠"),
    ("太阳", "照亮", "大地"),
];

pub(super) struct CausalActionRoom {
    pub(super) entities: BTreeMap<String, [f64; 3]>,
    pub(super) verbs: BTreeMap<String, [f64; 3]>,
    frozen: bool,
    seen: BTreeMap<String, BTreeMap<String, BTreeSet<String>>>,
}

impl CausalActionRoom {
    pub(super) fn new() -> Self {
        Self {
            entities: BTreeMap::new(),
            verbs: BTreeMap::new(),
            frozen: false,
            seen: BTreeMap::new(),
        }
    }

    fn seed_3d(key: &str, salt: u64) -> [f64; 3] {
        let mut h = 0xcbf29ce484222325_u64 ^ salt;
        for b in key.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        let mut rng = FastRng::new(h);
        scale3(
            unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]),
            0.35,
        )
    }

    fn ensure(&mut self, a: &str, v: &str, b: &str) {
        self.entities
            .entry(a.to_string())
            .or_insert_with(|| Self::seed_3d(a, 0x1111));
        self.entities
            .entry(b.to_string())
            .or_insert_with(|| Self::seed_3d(b, 0x1111));
        self.verbs
            .entry(v.to_string())
            .or_insert_with(|| Self::seed_3d(v, 0x2222));
    }

    /// Antisymmetric 3D scalar triple product: `s(A, V, B) = (e_A × e_B) · e_V`.
    pub(super) fn score(&self, a: &str, v: &str, b: &str) -> f64 {
        let (Some(&ea), Some(&ev), Some(&eb)) = (
            self.entities.get(a),
            self.verbs.get(v),
            self.entities.get(b),
        ) else {
            return 0.0;
        };
        dot3(cross3(ea, eb), ev)
    }

    /// Differentiable logistic loss + exact analytical gradients `(loss, g_ea, g_ev, g_eb)`.
    /// Trains BOTH positive `(A, V, B) -> +1` and reversed `(B, V, A) -> -1` (naturally identical gradient!).
    pub(super) fn loss_and_grad(
        &self,
        a: &str,
        v: &str,
        b: &str,
        label_pos: bool,
    ) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
        let ea = self.entities[a];
        let ev = self.verbs[v];
        let eb = self.entities[b];
        let s = dot3(cross3(ea, eb), ev);
        let y = if label_pos { 1.0 } else { -1.0 };
        let z = y * s;
        let loss = (-z).max(0.0) + (-z.abs()).exp().ln_1p();
        let ds = -y / (1.0 + z.exp());
        // d((ea x eb) . ev) / d(ea) = eb x ev
        // d((ea x eb) . ev) / d(eb) = ev x ea
        // d((ea x eb) . ev) / d(ev) = ea x eb
        let g_ea = scale3(cross3(eb, ev), ds);
        let g_eb = scale3(cross3(ev, ea), ds);
        let g_ev = scale3(cross3(ea, eb), ds);
        (loss, g_ea, g_ev, g_eb)
    }

    /// Exact central finite-difference gradient check (< 1e-7).
    pub(super) fn check_gradient() -> f64 {
        let mut room = Self::new();
        room.ensure("太阳", "晒干", "衣服");
        let (_, g_a, g_v, g_b) = room.loss_and_grad("太阳", "晒干", "衣服", true);
        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for (is_verb, key, ana) in [
            (false, "太阳", g_a),
            (true, "晒干", g_v),
            (false, "衣服", g_b),
        ] {
            for k in 0..3 {
                let map = if is_verb {
                    &mut room.verbs
                } else {
                    &mut room.entities
                };
                let base = map[key][k];
                map.get_mut(key).unwrap()[k] = base + eps;
                let lp = room.loss_and_grad("太阳", "晒干", "衣服", true).0;
                let map = if is_verb {
                    &mut room.verbs
                } else {
                    &mut room.entities
                };
                map.get_mut(key).unwrap()[k] = base - eps;
                let lm = room.loss_and_grad("太阳", "晒干", "衣服", true).0;
                let map = if is_verb {
                    &mut room.verbs
                } else {
                    &mut room.entities
                };
                map.get_mut(key).unwrap()[k] = base;
                let num = (lp - lm) / (2.0 * eps);
                let error = (num - ana[k]).abs();
                max_err = max_err.max(if error.is_finite() {
                    error
                } else {
                    f64::INFINITY
                });
            }
        }
        max_err
    }

    /// One source-ordered pass. Each record only changes its three active 3D slots.
    pub(super) fn train(&mut self, examples: &[Triple]) {
        assert!(!self.frozen);
        for (a, v, b) in ELEMENTARY_PHYSICS.iter().map(|&(a, v, b)| (a, v, b)).chain(
            examples
                .iter()
                .map(|(a, v, b)| (a.as_str(), v.as_str(), b.as_str())),
        ) {
            if !self
                .seen
                .entry(a.into())
                .or_default()
                .entry(v.into())
                .or_default()
                .insert(b.into())
            {
                continue;
            }
            self.ensure(a, v, b);
            // Bounded local correction, not repeated passes over the accumulated corpus.
            for _ in 0..16 {
                if self.score(a, v, b) >= 1.0 {
                    break;
                }
                let (_, ga, gv, gb) = self.loss_and_grad(a, v, b, true);
                let update = |value: &mut [f64; 3], gradient: [f64; 3]| {
                    *value = sub3(*value, scale3(gradient, 0.16));
                    let norm = norm3(*value);
                    if norm > 2.0 {
                        *value = scale3(*value, 2.0 / norm);
                    }
                };
                update(self.entities.get_mut(a).unwrap(), ga);
                update(self.verbs.get_mut(v).unwrap(), gv);
                update(self.entities.get_mut(b).unwrap(), gb);
            }
        }
        self.frozen = true;
        let room = &*self;
        let scores = self.seen.iter().flat_map(|(a, verbs)| {
            verbs
                .iter()
                .flat_map(move |(v, objects)| objects.iter().map(move |b| room.score(a, v, b)))
        });
        let (right, total) = scores.fold((0, 0), |(right, total), s| {
            (right + usize::from(s > 0.0), total + 1)
        });
        println!("[Causal training] {} foundation + {} textbook records; {right}/{total} unique directions retained; {} entities / {} verbs", ELEMENTARY_PHYSICS.len(), examples.len(), self.entities.len(), self.verbs.len());
    }

    pub(super) fn saw(&self, a: &str, v: &str, b: &str) -> bool {
        assert!(self.frozen);
        self.seen
            .get(a)
            .and_then(|verbs| verbs.get(v))
            .is_some_and(|objects| objects.contains(b))
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        self.entities
            .values()
            .chain(self.verbs.values())
            .flat_map(|v| v.map(f64::to_bits))
            .chain([self.frozen.into()])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagates_across_contexts_without_changing_nouns_or_seed_bits() {
        let jieba = Jieba::new();
        let mut organ = PureSensoryOrgan3::new();
        organ.teach_bipolar_pair("喜欢", "讨厌");
        let corpus = [
            "我很喜欢这天气，心情非常愉快。",
            "大家都喜欢这游戏，玩得十分愉快。",
            "虽然喜欢这游戏，但是今天心情很沉重。",
            "我本来喜欢它，然而现在只觉得沉重。",
            "教室有三排窗户。",
            "桌面有一张纸。",
            "列车明天出发。",
            "杯子旁边放着铅笔。",
        ]
        .into_iter()
        .enumerate()
        .map(|(book, text)| TextbookSentence {
            book,
            text: text.into(),
        })
        .collect::<Vec<_>>();
        let context = contextual_signs(&jieba, "他没有喜欢这里。");
        assert!(context
            .iter()
            .any(|&(word, _, sign)| word == "喜欢" && sign == -1));
        let counts = grow_attitudes(&mut organ, &jieba, &corpus);
        assert!(counts.0 >= 1 && counts.1 >= 1, "{counts:?}");
        assert!(organ.get_polarity("愉快") > 0.0);
        assert!(organ.get_polarity("沉重") < 0.0);
        assert_eq!(organ.get_polarity("喜欢").to_bits(), 1.0f64.to_bits());
        assert_eq!(organ.get_polarity("游戏").to_bits(), 0);
        assert_eq!(audit_neutral(&organ).unwrap(), NEUTRAL_AUDIT_WORDS.len());
        organ.polarity.insert(NEUTRAL_AUDIT_WORDS[0].into(), 0.001);
        assert!(audit_neutral(&organ).is_err());
    }

    #[test]
    fn causal_direction_flips_and_unseen_slots_return_zero() {
        let mut room = CausalActionRoom::new();
        let test = ("工人".to_owned(), "搬".to_owned(), "箱子".to_owned());
        room.train(&[test]);
        let forward = room.score("工人", "搬", "箱子");
        assert!(forward > 0.0);
        assert_eq!(forward, -room.score("箱子", "搬", "工人"));
        assert_eq!(room.score("不存在的词", "搬", "工人"), 0.0);
        assert!(room.saw("工人", "搬", "箱子"));
        assert!(!room.saw("箱子", "搬", "工人"));
        assert!(CausalActionRoom::check_gradient() < super::super::language::GRAD_LIMIT);
    }
}
