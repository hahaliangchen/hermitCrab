//! Read-only clause mining. POS and grammatical markers are structural hints, not causal labels.
use std::collections::{BTreeMap, BTreeSet};

use jieba_rs::{Jieba, Tag};

use super::homework::{reverse, Triple};
use crate::domain_mining::{cohesion::Graph, lexicon::SelfMinedLexicon};
use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Form {
    Voice,
    Svo,
    Result,
    Causative,
    Sequence,
}

#[derive(PartialEq, Eq)]
pub(super) struct Witness {
    pub room: usize,
    pub group: usize,
    pub form: Form,
    pub text: String,
    // Outer token immediately to either side of each role (A, V, B).
    pub slots: [[Option<String>; 2]; 3],
}

pub(super) type Rows = BTreeMap<Triple, Vec<Witness>>;

fn noun(t: &Tag<'_>) -> bool {
    t.tag.starts_with('n') && t.word.chars().all(is_cjk)
}

fn verb(t: &Tag<'_>) -> bool {
    matches!(t.tag, "v" | "vi" | "vd") && t.word.chars().all(is_cjk)
}

fn nonasserted(t: &Tag<'_>) -> bool {
    // Negation, modality and question operators change assertion scope.
    matches!(
        t.word,
        "不" | "没"
            | "没有"
            | "未"
            | "别"
            | "不要"
            | "能"
            | "会"
            | "要"
            | "想"
            | "可"
            | "可以"
            | "应该"
            | "如果"
            | "假如"
            | "是否"
            | "吗"
            | "呢"
            | "什么"
            | "怎样"
            | "怎么"
            | "哪"
            | "谁"
    )
}

fn head(tags: &[Tag<'_>]) -> Option<String> {
    let mut tags = tags;
    if let Some(i) = tags.iter().rposition(|t| t.word == "的") {
        // Accept only an NP owner, not a relative clause disguised as a subject.
        if !tags[..i]
            .iter()
            .all(|t| noun(t) || t.tag == "r" || t.word == "的")
        {
            return None;
        }
        tags = &tags[i + 1..];
    }
    let start = tags.iter().position(noun)?;
    if !tags[..start]
        .iter()
        .all(|t| matches!(t.tag, "m" | "q" | "mq" | "r" | "a"))
        || !tags[start..].iter().all(noun)
    {
        return None;
    }
    let word: String = tags[start..].iter().map(|t| t.word).collect();
    (1..=8).contains(&word.chars().count()).then_some(word)
}

fn subject(tags: &[Tag<'_>]) -> Option<String> {
    // Dropping the end of an explicit subject is unsafe unless it is an adjunct.
    let end = tags.iter().rposition(|t| !matches!(t.tag, "d" | "t"))? + 1;
    if tags[..end].last()?.word == "地" {
        return head(tags.get(..end.checked_sub(2)?)?);
    }
    head(&tags[..end])
}

fn complement(word: &str) -> bool {
    matches!(
        word,
        "在" | "到" | "入" | "出" | "满" | "开" | "掉" | "落" | "成" | "住"
    )
}

fn fused_result(tagger: &Jieba, word: &str) -> bool {
    let Some((i, _)) = word.char_indices().last() else {
        return false;
    };
    i > 0
        && complement(&word[i..])
        && matches!(tagger.tag(&word[..i], false).as_slice(), [pred] if verb(pred))
}

fn form(tagger: &Jieba, tags: &[Tag<'_>]) -> Option<(Triple, Form)> {
    if tags
        .iter()
        .any(|t| nonasserted(t) || matches!(t.word, "把" | "被"))
    {
        return None;
    }
    if let Some(i) = tags.iter().position(|t| matches!(t.word, "让" | "使")) {
        let a = subject(&tags[..i])?;
        let tail = &tags[i + 1..];
        let j = tail
            .iter()
            .position(|t| verb(t) || t.tag.starts_with('a'))?;
        let b = head(&tail[..j])?;
        // A stative/result predicate must actually be present; a bare 让/使 is ambiguous.
        let result = tail[j..]
            .iter()
            .take_while(|t| verb(t) || t.tag.starts_with('a'));
        let v: String = std::iter::once(tags[i].word)
            .chain(result.map(|t| t.word))
            .collect();
        return Some(((a, v, b), Form::Causative));
    }
    let i = tags
        .iter()
        .position(|t| verb(t) || fused_result(tagger, t.word))?;
    let a = subject(&tags[..i])?;
    // A one-character apparent noun immediately followed by a result marker can
    // instead be the first half of a headless imperative. Without an explicit
    // noun phrase, reject the ambiguity even if the POS tagger misses the compound.
    if a.chars().count() == 1
        && complement(tags[i].word)
        && tags
            .get(i.wrapping_sub(1))
            .is_some_and(|prior| prior.word == a)
    {
        let joined = format!("{}{}", a, tags[i].word);
        let standalone = tagger.tag(&a, false);
        let compound = tagger.tag(&joined, false);
        if i == 1
            || standalone.iter().any(verb)
            || compound
                .iter()
                .any(|t| t.word == joined && (verb(t) || t.tag == "ad"))
        {
            return None;
        }
    }
    let tail = &tags[i + 1..];
    let mut cursor = 0;
    if tail.first().is_some_and(|t| {
        matches!(
            t.word,
            "在" | "到" | "入" | "出" | "满" | "开" | "掉" | "落" | "成" | "住"
        )
    }) {
        cursor += 1;
    }
    let v: String = std::iter::once(tags[i].word)
        .chain(tail[..cursor].iter().map(|t| t.word))
        .collect();
    if tail
        .get(cursor)
        .is_some_and(|t| matches!(t.word, "了" | "着" | "过"))
    {
        cursor += 1;
    }
    let object = &tail[cursor..];
    let end = object.iter().rposition(|t| t.word != "了")? + 1;
    let b = head(&object[..end])?;
    Some((
        (a, v, b),
        if cursor == 0 && !fused_result(tagger, tags[i].word) {
            Form::Svo
        } else {
            Form::Result
        },
    ))
}

fn sequence(tagger: &Jieba, first: &str, second: &str) -> Option<(Triple, Form)> {
    let (a, trigger) = first.split_once('一')?;
    let (b, outcome) = second.split_once('就')?;
    let left = tagger.tag(a, false);
    let right = tagger.tag(b, false);
    let trigger = tagger.tag(trigger, false);
    let outcome = tagger.tag(outcome, false);
    if left
        .iter()
        .chain(&right)
        .chain(&trigger)
        .chain(&outcome)
        .any(nonasserted)
    {
        return None;
    }
    let a = subject(&left)?;
    let b = head(&right)?;
    let trigger = trigger.first().filter(|t| verb(t))?;
    let outcome = outcome
        .first()
        .filter(|t| verb(t) || t.tag.starts_with('a'))?;
    // Retain both predicates rather than calling temporal succession an ordinary V relation.
    Some((
        (a, format!("一{}就{}", trigger.word, outcome.word), b),
        Form::Sequence,
    ))
}

fn boundary(text: &str, words: &[&str], part: &str) -> Option<[Option<String>; 2]> {
    let base = text.as_ptr() as usize;
    let mut matches = text.match_indices(part).filter_map(|(i, _)| {
        let start = words.iter().position(|t| t.as_ptr() as usize == base + i)?;
        let end = words
            .iter()
            .position(|t| t.as_ptr() as usize + t.len() == base + i + part.len())?;
        (end >= start && words[start..=end].iter().map(|t| t.len()).sum::<usize>() == part.len())
            .then(|| {
                [
                    start.checked_sub(1).and_then(|k| words.get(k)),
                    words.get(end + 1),
                ]
                .map(|w| w.filter(|s| s.chars().all(is_cjk)).map(|s| (*s).to_owned()))
            })
    });
    let found = matches.next()?;
    matches.next().is_none().then_some(found)
}

fn collect(
    text: &str,
    room: usize,
    lex: &SelfMinedLexicon,
    tagger: &Jieba,
    voice: &impl Fn(&Jieba, &str) -> Option<Triple>,
    mut emit: impl FnMut(Triple, Witness),
) {
    let mut save = |text: &str, (t, form): (Triple, Form)| {
        if t.0 == t.2 || [&t.0, &t.1, &t.2].iter().any(|w| !w.chars().all(is_cjk)) {
            return;
        }
        let tokens = lex.segment(text);
        let (Some(left), Some(right)) =
            (boundary(text, &tokens, &t.0), boundary(text, &tokens, &t.2))
        else {
            return;
        };
        let action = match form {
            // Discontinuous constructions have a grammatical predicate but no single outer span.
            Form::Causative | Form::Sequence => [None, None],
            _ => match boundary(text, &tokens, &t.1) {
                Some(s) => s,
                None => return,
            },
        };
        emit(
            t,
            Witness {
                room,
                group: room,
                form,
                text: text.to_owned(),
                slots: [left, action, right],
            },
        );
    };
    for piece in text.split_inclusive(['。', '？', '?', '！', '!', '；', ';']) {
        if piece.trim_end().ends_with(['？', '?']) {
            continue;
        }
        // Only adjacent comma clauses can form a 一…就… pair; don't join across labels/quotes.
        for group in piece.split(['：', ':', '、', '“', '”', '。', '！', '!', '；', ';', '\n'])
        {
            let mut previous: Option<&str> = None;
            for clause in group
                .split(['，', ','])
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let tags = tagger.tag(clause, false);
                if let Some(first) = previous {
                    if let Some(row) = sequence(tagger, first, clause) {
                        save(&format!("{first}，{clause}"), row);
                    }
                }
                if let Some(t) = voice(tagger, clause) {
                    save(clause, (t, Form::Voice));
                } else if let Some(row) = form(tagger, &tags) {
                    save(clause, row);
                }
                previous = Some(clause);
            }
        }
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct Mining {
    // Every structurally extracted triple goes through the exam guard, including rejected rows.
    pub raw: Rows,
    pub hubs: BTreeSet<Triple>,
    pub conflicts: BTreeSet<Triple>,
}

impl Mining {
    pub fn scan(
        memory: &TextbookMemoryOrgan1,
        lex: &SelfMinedLexicon,
        graph: &Graph<'_>,
        voice: impl Fn(&Jieba, &str) -> Option<Triple>,
    ) -> Self {
        let mut raw = Rows::new();
        let tagger = Jieba::new();
        for (room, doc) in memory.rooms.iter().enumerate() {
            collect(&doc.text, room, lex, &tagger, &voice, |t, w| {
                raw.entry(t).or_default().push(w)
            });
        }
        let mut counts = BTreeMap::<&str, BTreeSet<usize>>::new();
        for (t, ws) in &raw {
            for w in [&t.0, &t.1, &t.2] {
                counts
                    .entry(w)
                    .or_default()
                    .extend(ws.iter().map(|w| w.room));
            }
        }
        let hub = |w: &str| {
            let df = graph
                .id(w)
                .map_or(0, |id| graph.df[id] as usize)
                .max(counts[w].len());
            df * 20 >= memory.rooms.len()
        };
        let hubs = raw
            .keys()
            .filter(|t| [&t.0, &t.1, &t.2].into_iter().any(|w| hub(w)))
            .cloned()
            .collect();
        let conflicts = raw
            .keys()
            .filter(|t| raw.contains_key(&reverse(t)))
            .cloned()
            .collect();
        Self {
            raw,
            hubs,
            conflicts,
        }
    }

    pub fn eligible(&self) -> impl Iterator<Item = (&Triple, &[Witness])> {
        self.raw
            .iter()
            .filter(|(t, _)| !self.hubs.contains(*t) && !self.conflicts.contains(*t))
            .map(|(t, w)| (t, w.as_slice()))
    }

    pub fn audit(&self) {
        let mut counts = [0; 5];
        for rows in self.raw.values() {
            for form in rows.iter().map(|w| w.form).collect::<BTreeSet<_>>() {
                counts[form as usize] += 1;
            }
        }
        println!("[SR SVO] unique={} form memberships (overlap possible): voice={} svo={} result/aspect={} causative={} sequence={}; hub={} reverse-conflict={}",
            self.raw.len(), counts[0], counts[1], counts[2], counts[3], counts[4], self.hubs.len(), self.conflicts.len());
        let witnessed = self
            .eligible()
            .filter(|(_, ws)| independent(ws) >= 2)
            .count();
        println!("[SR SVO confidence] ready for independent-witness check={witnessed}");
        let mut sample = self.eligible().collect::<Vec<_>>();
        sample.sort_by_key(|(t, w)| (std::cmp::Reverse(independent(w)), w[0].form, w[0].room, *t));
        let mut displayed = [0; 5];
        for (t, ws) in sample
            .into_iter()
            .filter(|(_, ws)| {
                let i = ws[0].form as usize;
                displayed[i] += 1;
                displayed[i] <= 10
            })
            .take(30)
        {
            let w = &ws[0];
            println!(
                "[SR SVO sample] {t:?} independent={} {:?} room#{} 「{}」",
                independent(ws),
                w.form,
                w.room,
                w.text
            );
        }
    }
}

pub(super) fn distinct(a: &Witness, b: &Witness) -> bool {
    if a.group == b.group {
        return false;
    }
    let norm = |w: &Witness| w.text.chars().filter(|c| is_cjk(*c)).collect::<String>();
    let x = norm(a);
    let y = norm(b);
    !x.contains(&y) && !y.contains(&x)
}

pub(super) fn independent(witnesses: &[Witness]) -> usize {
    // Near-duplicate snippets and multiple parses from the same printed room cannot vote twice.
    let mut rooms = BTreeSet::new();
    let mut text = Vec::<String>::new();
    let mut ordered = witnesses.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|w| (w.text.len(), w.room));
    for w in ordered {
        let normalized: String = w.text.chars().filter(|c| is_cjk(*c)).collect();
        if rooms.contains(&w.group)
            || text
                .iter()
                .any(|s| normalized.contains(s) || s.contains(&normalized))
        {
            continue;
        }
        rooms.insert(w.group);
        text.push(normalized);
    }
    rooms.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain_mining::lexicon::TokenView;

    #[test]
    fn scans_svo_result_causative_sequence_and_refuses_queries() {
        let lex = SelfMinedLexicon::mine([]);
        let mut rows = BTreeMap::new();
        collect(
            "工人修理机器。厨师切开面包。掌声使观众激动。工人一敲，观众就欢呼。工人修理机器吗？",
            0,
            &lex,
            &Jieba::new(),
            &|_, _| None,
            |t, w| {
                rows.insert(t, w.form);
            },
        );
        let triple = |a: &str, v: &str, b: &str| (a.into(), v.into(), b.into());
        assert_eq!(rows.get(&triple("工人", "修理", "机器")), Some(&Form::Svo));
        assert!(
            rows.contains_key(&triple("厨师", "切开", "面包")),
            "{rows:?}; tags={:?}",
            Jieba::new().tag("厨师切开面包", false)
        );
        assert_eq!(
            rows.get(&triple("掌声", "使激动", "观众")),
            Some(&Form::Causative)
        );
        assert_eq!(
            rows.get(&triple("工人", "一敲就欢呼", "观众")),
            Some(&Form::Sequence)
        );
        assert_eq!(rows.len(), 4, "{rows:?}");
    }

    #[test]
    fn result_imperatives_do_not_create_a_verb_subject() {
        let tagger = Jieba::new();
        let lex = SelfMinedLexicon::mine([]);
        let mut found = Vec::new();
        collect(
            "画出它的设计图。写出答案。找出线索。厨师切开面包。",
            0,
            &lex,
            &tagger,
            &|_, _| None,
            |t, _| found.push(t),
        );
        assert_eq!(found, vec![("厨师".into(), "切开".into(), "面包".into())]);
    }

    #[test]
    fn symmetric_rows_are_auditable_but_ineligible() {
        let mut corpus = TextbookMemoryOrgan1::new(10);
        for _ in 0..25 {
            corpus.store_lesson_line("课堂安静。");
        }
        corpus.store_lesson_line("工人帮助农民。");
        corpus.store_lesson_line("农民帮助工人。");
        let lex = SelfMinedLexicon::mine([]);
        let view = TokenView::build(&corpus, &lex);
        let graph = Graph::segmented(&corpus, &view);
        let rows = Mining::scan(&corpus, &lex, &graph, |_, _| None);
        assert_eq!(rows.conflicts.len(), 2);
        assert_eq!(rows.eligible().count(), 0);
    }
}
