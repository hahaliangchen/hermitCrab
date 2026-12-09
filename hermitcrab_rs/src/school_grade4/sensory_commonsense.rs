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

use super::sensory_textbooks::TextbookSentence;

use crate::school_grade1::{is_cjk, PureSensoryOrgan3};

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

pub(crate) fn audit_neutral(organ: &PureSensoryOrgan3) -> Result<usize, String> {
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
    by_sign: [BTreeSet<usize>; 2],
}

fn add_observation(
    evidence: &mut BTreeMap<String, Evidence>,
    word: String,
    book: usize,
    qualified: bool,
    vote: u8,
) {
    let row = evidence.entry(word).or_default();
    row.documents += 1;
    if qualified {
        row.qualified += 1;
        match vote {
            1 => row.positive += 1,
            2 => row.negative += 1,
            _ => return,
        }
        row.books.insert(book);
        row.by_sign[usize::from(vote == 1)].insert(book);
    }
}

pub(super) fn grow_attitudes(
    organ: &mut PureSensoryOrgan3,
    jieba: &Jieba,
    corpus: &[TextbookSentence],
) -> (usize, usize) {
    propagate(
        organ,
        jieba,
        corpus
            .iter()
            .enumerate()
            .map(|(i, s)| (s.book, i, s.text.as_str())),
        false,
    )
}

pub(crate) fn grow_review_attitudes<'a>(
    organ: &mut PureSensoryOrgan3,
    jieba: &Jieba,
    corpus: impl IntoIterator<Item = (usize, usize, &'a str)>,
) -> (usize, usize) {
    propagate(organ, jieba, corpus, true)
}

fn balanced_polarity(row: &Evidence, anchors: [usize; 2], documents: usize) -> Option<f64> {
    let prior = anchors.map(|n| (n + 1) as f64 / (documents + 2) as f64);
    let counts = [row.negative, row.positive];
    let rate = std::array::from_fn::<_, 2, _>(|i| counts[i] as f64 / prior[i]);
    let side = usize::from(rate[1] > rate[0]);
    let n = counts[side];
    let total = rate.iter().sum::<f64>();
    // Require two actual independent sources even for the rarest polarity.
    // Compare normalized evidence against expected co-occurrence, not against
    // a coverage percentage determined by the most numerous anchor class.
    let lift = rate[side] / row.documents as f64;
    let consistency = (rate[side] - rate[1 - side]) / total;
    if n < 2
        || row.by_sign[side].len() < 2
        || lift < 2.5
        || consistency < 0.8
        || n * 4 < counts[1 - side] * 5
    {
        return None;
    }
    let shrinkage = n as f64 / (n + 5) as f64;
    Some(if side == 1 { 0.5 } else { -0.5 } * shrinkage * consistency)
}

fn propagate<'a>(
    organ: &mut PureSensoryOrgan3,
    jieba: &Jieba,
    corpus: impl IntoIterator<Item = (usize, usize, &'a str)>,
    grouped: bool,
) -> (usize, usize) {
    let mut evidence = BTreeMap::<String, Evidence>::new();
    let mut corpus_documents = BTreeSet::new();
    let mut anchor_documents = [BTreeSet::new(), BTreeSet::new()];
    let mut records = BTreeMap::<(String, usize, usize), (bool, bool, u8)>::new();
    for (book, document, text) in corpus {
        corpus_documents.insert((book, document));
        let context = contextual_signs(jieba, text);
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
            anchor_documents[usize::from(sign > 0)].insert((book, document));
        }
        let mut candidates = BTreeMap::<&str, (bool, BTreeSet<i32>)>::new();
        for (word, tag, sign) in context {
            if word.chars().count() < 2 || organ.polarity.contains_key(word) {
                continue;
            }
            let row = candidates.entry(word).or_default();
            // The review corpus may also attest stable action predicates. Reject
            // forms that commonly serve as nouns or grammatical particles.
            if matches!(tag, "a" | "an") || (grouped && matches!(tag, "v" | "vi" | "vd")) {
                row.1.insert(sign);
            } else {
                row.0 = true;
            }
        }
        for (word, (other_pos, signs)) in candidates {
            let qualified = !other_pos && !signs.is_empty();
            let vote = if qualified && signs.len() == 1 {
                consensus.map_or(0, |s| if s * signs.first().unwrap() > 0 { 1 } else { 2 })
            } else {
                0
            };
            if grouped {
                let row = records.entry((word.into(), book, document)).or_default();
                row.0 |= !qualified;
                row.1 |= qualified;
                row.2 |= vote;
            } else {
                add_observation(&mut evidence, word.into(), book, qualified, vote);
            }
        }
    }
    for ((word, book, _), (other_pos, qualified, vote)) in records {
        add_observation(&mut evidence, word, book, qualified && !other_pos, vote);
    }
    let anchor_documents = anchor_documents.map(|docs| docs.len());
    let mut learned = Vec::new();
    for (word, row) in evidence {
        let votes = row.positive + row.negative;
        let net = row.positive as f64 - row.negative as f64;
        let dominant_prior = (1 + anchor_documents[usize::from(net > 0.0)]) as f64
            / (2 + corpus_documents.len()) as f64;
        let lift = row.positive.max(row.negative) as f64 / (row.documents as f64 * dominant_prior);
        // Independent books, repeated agreement, low sign variance and minimum evidence coverage.
        let legacy = votes >= 2
            && row.books.len() >= 2
            && votes * 12 >= row.documents
            && lift >= 1.5
            && row.qualified * 5 >= row.documents * 4
            && net.abs() >= 0.8 * votes as f64;
        let polarity = if grouped {
            balanced_polarity(&row, anchor_documents, corpus_documents.len())
                .filter(|_| row.qualified * 5 >= row.documents * 4)
        } else {
            legacy.then_some(0.5 * net / (votes as f64 + 5.0))
        };
        if let Some(polarity) = polarity {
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

pub(super) use super::causal_rooms::MultiCausal3DRooms as CausalActionRoom;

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
    fn review_propagation_keeps_rare_negative_evidence_and_neutrals() {
        let jieba = Jieba::new();
        let mut organ = PureSensoryOrgan3::new();
        organ.teach_bipolar_pair("喜欢", "讨厌");
        let corpus = (0..32)
            .map(|i| (2, i, "我喜欢这里的天气。"))
            .chain((0..100).map(|i| (3, i, "桌上放了两张纸。")))
            .chain([
                (0, 1, "我喜欢这里，心情非常愉快。"),
                (1, 1, "我喜欢这里，大家玩得十分愉快。"),
                (0, 2, "我讨厌这样，心情很沉重。"),
                (1, 2, "我讨厌这样，今天觉得沉重。"),
            ]);
        let (p, n) = grow_review_attitudes(&mut organ, &jieba, corpus);
        assert!(p > 0 && n > 0, "{p}/{n}");
        assert!(organ.get_polarity("愉快") > 0.);
        assert!(organ.get_polarity("沉重") < 0.);
        assert_eq!(audit_neutral(&organ).unwrap(), 24);
        assert_eq!(organ.get_polarity("讨厌").to_bits(), (-1.0_f64).to_bits());
    }

    #[test]
    fn balancing_cannot_reverse_raw_evidence_or_replace_independent_sources() {
        let mut row = Evidence {
            documents: 5,
            qualified: 5,
            negative: 2,
            positive: 3,
            by_sign: [BTreeSet::from([0, 1]), BTreeSet::from([0, 1])],
            ..Default::default()
        };
        assert!(balanced_polarity(&row, [2, 60], 100).is_none());
        row.positive = 0;
        row.by_sign[0] = BTreeSet::from([0]);
        assert!(balanced_polarity(&row, [2, 60], 100).is_none());
        row.by_sign[0].insert(1);
        assert!(balanced_polarity(&row, [2, 60], 100).unwrap() < 0.);
    }

    #[test]
    fn causal_direction_flips_and_unseen_slots_return_zero() {
        let mut room = CausalActionRoom::new();
        let test = ("工人".to_owned(), "搬".to_owned(), "箱子".to_owned());
        room.train(&[test]).unwrap();
        let forward = room.score("工人", "搬", "箱子");
        assert!(forward > 0.0);
        assert_eq!(forward, -room.score("箱子", "搬", "工人"));
        assert_eq!(room.score("不存在的词", "搬", "工人"), 0.0);
        assert!(room.saw("工人", "搬", "箱子"));
        assert!(!room.saw("箱子", "搬", "工人"));
        assert!(CausalActionRoom::check_gradient() < super::super::language::GRAD_LIMIT);
    }
}
