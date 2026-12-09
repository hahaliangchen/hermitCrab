//! Shared, source-ordered Chinese textbook stream for grade-four sensory growth.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};

use crate::school_grade1::{is_cjk, tokenize_school_text};

const BOOKS: &[&str] = &[
    "data/china_textbook/yw_g1_1.txt",
    "data/china_textbook/yw_g2_1.txt",
    "data/china_textbook/yw_g3_1.txt",
    "data/china_textbook/yw_g4_1.txt",
    "data/china_textbook/yw_g4_2.txt",
];

pub(super) struct TextbookSentence {
    pub book: usize,
    pub text: String,
}

impl TextbookSentence {
    pub fn source(&self) -> &'static str {
        BOOKS[self.book]
    }
}

pub(super) fn sentences() -> std::io::Result<Vec<TextbookSentence>> {
    let mut sentences = Vec::new();
    let mut seen = BTreeSet::new();
    for (book, &path) in BOOKS.iter().enumerate() {
        let windows = super::textbook_windows::read(path)
            .map_err(|err| std::io::Error::new(err.kind(), format!("{path}: {err}")))?;
        for sentence in windows
            .iter()
            .flat_map(|line| line.split_inclusive(['。', '！', '？', '!', '?']))
        {
            let text: String = sentence.chars().filter(|c| !c.is_whitespace()).collect();
            if text.chars().filter(|&c| is_cjk(c)).count() >= 4 && seen.insert(text.clone()) {
                sentences.push(TextbookSentence { book, text });
            }
        }
    }
    Ok(sentences)
}

#[derive(Default)]
pub(super) struct DocumentFrequency {
    total: usize,
    counts: BTreeMap<String, usize>,
}

impl DocumentFrequency {
    pub fn observe(&mut self, sentence: &str) {
        self.total += 1;
        for word in tokenize_school_text(sentence)
            .into_iter()
            .collect::<BTreeSet<_>>()
        {
            *self.counts.entry(word).or_default() += 1;
        }
    }

    /// Smooth saturation: at 2% document prevalence a coordinate has half weight.
    pub fn weight(&self, word: &str) -> f64 {
        let count = self.counts.get(word).copied().unwrap_or(0) as f64;
        1.0 / (1.0 + count / (1.0 + 0.02 * self.total as f64))
    }
}

pub(super) type Triple = (String, String, String);

fn nominal(tag: &Tag<'_>) -> bool {
    tag.tag.starts_with('n') && tag.word.chars().all(is_cjk)
}

fn fused_pronoun_modal(jieba: &Jieba, word: &str) -> bool {
    // Segmentation may label a fused pronoun + modal as a nominal acronym.
    word.char_indices().last().is_some_and(|(i, c)| {
        i != 0
            && matches!(c, '会' | '能' | '想' | '要')
            && jieba
                .tag(&word[..i], false)
                .iter()
                .all(|token| token.tag == "r")
    })
}

fn collect_nouns(tags: &[Tag<'_>]) -> Option<String> {
    let name: String = tags.iter().map(|tag| tag.word).collect();
    (1..=8).contains(&name.chars().count()).then_some(name)
}

/// Use POS for span boundaries, not a list of entities or physical verbs. Drop agentless
/// passives, questions, unbound pronouns and clauses with explicit negation/modality.
pub(super) fn extract(jieba: &Jieba, clause: &str) -> Option<Triple> {
    let mut markers = clause.match_indices(['把', '被']);
    let (index, marker) = markers.next()?;
    if markers.next().is_some() {
        return None;
    }
    let modifiers = |tag: &Tag<'_>| {
        matches!(
            tag.tag,
            "d" | "u" | "ud" | "ug" | "uv" | "uz" | "ul" | "uj" | "t"
        )
    };
    let left = jieba.tag(&clause[..index], false);
    let right = jieba.tag(&clause[index + marker.len()..], false);
    if left.iter().chain(&right).any(|t| {
        matches!(
            t.word,
            "不" | "没"
                | "没有"
                | "未"
                | "别"
                | "不要"
                | "想"
                | "要"
                | "会"
                | "可以"
                | "能"
                | "应该"
                | "如果"
        )
    }) {
        return None;
    }
    let mut end = left.len();
    while end > 0 {
        let tag = &left[end - 1];
        if tag.word == "地" && end > 1 {
            end -= 2;
        } else if modifiers(tag) || tag.word == "自己" {
            end -= 1;
        } else {
            break;
        }
    }
    let start = left[..end]
        .iter()
        .rposition(|t| !nominal(t))
        .map_or(0, |i| i + 1);
    if left[..start]
        .iter()
        .any(|t| !modifiers(t) && !t.tag.starts_with('a'))
    {
        return None;
    }
    let first = collect_nouns(&left[start..end])?;
    if fused_pronoun_modal(jieba, &first) {
        return None;
    }

    let start = right.iter().position(nominal)?;
    if right[..start]
        .iter()
        .any(|t| !matches!(t.tag, "m" | "q" | "mq") && !(marker == "把" && t.tag == "r"))
    {
        return None;
    }
    let mut head = start;
    let mut end = start + right[start..].iter().take_while(|t| nominal(t)).count();
    // Possessive NP: use the head noun, not its owner, as the affected participant.
    while right.get(end).is_some_and(|t| t.word == "的") && right.get(end + 1).is_some_and(nominal)
    {
        head = end + 1;
        end = head + right[head..].iter().take_while(|t| nominal(t)).count();
    }
    let second = collect_nouns(&right[head..end])?;
    let predicate_index = end + right[end..].iter().position(|t| !modifiers(t))?;
    let predicate = &right[predicate_index];
    if right
        .get(predicate_index + 1)
        .is_some_and(|t| t.word == "的")
    {
        return None;
    }
    if !predicate.tag.starts_with('v')
        || predicate.tag == "vn"
        || !predicate.word.chars().all(is_cjk)
        || first == second
    {
        return None;
    }
    let verb = predicate.word.to_owned();
    Some(if marker == "把" {
        (first, verb, second)
    } else {
        (second, verb, first)
    })
}

pub(super) fn actions(
    jieba: &Jieba,
    sentences: &[TextbookSentence],
    equivalent: impl Fn(&str, &str) -> bool,
) -> Vec<Triple> {
    let mut seen = BTreeSet::new();
    let mut actions = Vec::new();
    let mut candidates = 0;
    let mut accepted = [0; BOOKS.len()];
    for sentence in sentences.iter().filter(|s| !s.text.ends_with(['？', '?'])) {
        for clause in sentence.text.split([
            '，', ',', '：', ':', '；', '、', '“', '”', '。', '！', '!', '；',
        ]) {
            let Some(triple) = extract(jieba, clause) else {
                continue;
            };
            let (a, v, b) = &triple;
            let active = format!("{a}把{b}{v}了");
            let passive = format!("{b}被{a}{v}了");
            let wrong = format!("{a}被{b}{v}了");
            candidates += 1;
            if !equivalent(&active, &passive)
                || equivalent(&active, &wrong)
                || !seen.insert(triple.clone())
            {
                continue;
            }
            accepted[sentence.book] += 1;
            if actions.len() < 15 {
                println!(
                    "  [Causal textbook {:02}] {} 「{clause}」 → ({a}, {v}, {b})",
                    actions.len() + 1,
                    sentence.source()
                );
            }
            actions.push(triple);
        }
    }
    println!("[Causal textbook] {} unique triples / {candidates} syntax candidates; per book={accepted:?}", actions.len());
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_and_passive_bind_the_same_participants_and_deny_negated_clauses() {
        let jieba = Jieba::new();
        let expected = ("工人".into(), "搬".into(), "箱子".into());
        assert_eq!(extract(&jieba, "工人把箱子搬进屋"), Some(expected.clone()));
        assert_eq!(extract(&jieba, "箱子被工人搬进屋"), Some(expected));
        assert_eq!(extract(&jieba, "工人没有把箱子搬进屋"), None);
        assert_eq!(extract(&jieba, "箱子被搬进屋"), None);
        assert_eq!(extract(&jieba, "他有一把扇子"), None);
        assert_eq!(extract(&jieba, "我会把箱子搬进屋"), None);
        assert_eq!(extract(&jieba, "用一根棍子把箱子推开"), None);
        assert_eq!(extract(&jieba, "仔细地把箱子搬进屋"), None);
        assert_eq!(
            extract(&jieba, "工人把厂长的箱子搬进屋"),
            Some(("工人".into(), "搬".into(), "箱子".into()))
        );
    }

    #[test]
    fn repeated_tokens_count_once_and_unseen_tokens_stay_open() {
        let mut left = DocumentFrequency::default();
        let mut right = DocumentFrequency::default();
        left.observe("雨雨雨");
        right.observe("雨");
        assert_eq!(left.weight("雨"), right.weight("雨"));
        assert!(left.weight("雨") < left.weight("雪"));
        assert_eq!(left.weight("雪"), 1.0);
    }
}
