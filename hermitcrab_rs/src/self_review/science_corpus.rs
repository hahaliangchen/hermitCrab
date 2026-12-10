//! A disposable, source-labelled extension of the frozen textbook memory.
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{self, BufRead, BufReader};

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};
use crate::school_grade4::textbook_windows;

use super::{
    homework::Triple,
    svo_miner::{independent, Form, Mining, Witness},
};

// These are the two approved local inputs. Do not enumerate neighboring corpora.
const COMMONSENSE: &[(&str, usize, &[&str])] = &[
    ("wikihow_en_zh", usize::MAX, &["zh"]),
    ("zh_commonsense_sft_15k", 2500, &["q", "a"]),
];

fn common_rooms(
    reader: impl BufRead,
    limit: usize,
    fields: &[&str],
    mut add: impl FnMut(usize, &str),
) -> io::Result<usize> {
    let mut records = 0;
    for line in reader.lines().take(limit) {
        let line = line?;
        let row: serde_json::Value = serde_json::from_str(&line).map_err(io::Error::other)?;
        for &field in fields {
            let text = row[field].as_str().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("record {} lacks {field}", records + 1),
                )
            })?;
            for paragraph in text.lines() {
                for sentence in paragraph.split_inclusive(['。', '！', '？', '；', '!', '?', ';'])
                {
                    let sentence = sentence
                        .trim_matches(|c: char| c.is_whitespace() || matches!(c, '-' | '*' | '#'));
                    if (6..=160).contains(&sentence.chars().filter(|&c| is_cjk(c)).count()) {
                        // Keep questions as context, never as asserted cause in the SVO miner.
                        if field == "q" && !sentence.ends_with(['？', '?']) {
                            add(records, &format!("{sentence}？"));
                        } else {
                            add(records, sentence);
                        }
                    }
                }
            }
        }
        records += 1;
    }
    Ok(records)
}

#[derive(Clone)]
pub(crate) struct ScienceCorpus {
    pub memory: TextbookMemoryOrgan1,
    original: usize,
    books: Vec<(usize, String)>,
    science_end: usize,
    sources: Vec<(usize, String)>,
    groups: Vec<usize>,
}

fn native_han(text: &str) -> io::Result<usize> {
    let han = text.chars().filter(|c| is_cjk(*c)).count();
    if han < 1000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("native PDF text has {han} Han characters (<1000)"),
        ));
    }
    Ok(han)
}

impl ScienceCorpus {
    pub fn load(original: &TextbookMemoryOrgan1) -> io::Result<Self> {
        let mut out = Self {
            memory: original.clone(),
            original: original.rooms.len(),
            books: Vec::new(),
            science_end: 0,
            sources: Vec::new(),
            groups: Vec::new(),
        };
        for grade in 1..=4 {
            for term in 1..=2 {
                let id = format!("sci_g{grade}_{term}");
                let prefix = format!("data/china_textbook/{id}");
                let raw = std::fs::read_to_string(format!("{prefix}.txt"))?;
                let source = std::fs::read_to_string(format!("{prefix}.source"))?;
                let (edition, url) = source
                    .trim()
                    .split_once('\n')
                    .filter(|(v, u)| {
                        !v.trim().is_empty()
                            && u.starts_with(
                                "https://raw.githubusercontent.com/TapXWorld/ChinaTextbook/",
                            )
                            && u.ends_with(".pdf")
                    })
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("missing source metadata for {id}"),
                        )
                    })?;
                let han =
                    native_han(&raw).map_err(|e| io::Error::new(e.kind(), format!("{id}: {e}")))?;
                let start = out.memory.rooms.len();
                let windows = textbook_windows::windows(&raw);
                let mut occurrences = BTreeMap::new();
                for w in &windows {
                    *occurrences.entry(w.as_str()).or_insert(0usize) += 1;
                }
                for w in &windows {
                    // Exclude repeated running furniture and fragments lacking a declarative close.
                    if occurrences[w.as_str()] >= 3 || !w.contains(['。', '！', '？', '；']) {
                        continue;
                    }
                    out.memory.store_lesson_line(w);
                }
                let rooms = out.memory.rooms.len() - start;
                if rooms == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{id}: no usable windows"),
                    ));
                }
                println!("[SR Science book] {id} {edition} native-han={han} rooms={rooms} {url}");
                out.books.push((start, id));
            }
        }
        println!(
            "[SR Science corpus] base={} science={}",
            out.original,
            out.memory.rooms.len() - out.original
        );
        out.science_end = out.memory.rooms.len();
        Ok(out)
    }

    pub fn with_commonsense(&self) -> io::Result<Self> {
        let mut output = self.clone();
        output.science_end = output.memory.rooms.len();
        let mut known: HashSet<String> =
            output.memory.rooms.iter().map(|r| r.text.clone()).collect();
        for &(name, limit, fields) in COMMONSENSE {
            let path = format!("data/chinese_open/commonsense/{name}.jsonl");
            let file = std::fs::File::open(&path)?;
            let start = output.memory.rooms.len();
            output.sources.push((start, name.into()));
            let mut current = None;
            let mut group = start;
            let records = common_rooms(BufReader::new(file), limit, fields, |record, text| {
                if current != Some(record) {
                    current = Some(record);
                    group = output.memory.rooms.len();
                }
                if known.insert(text.to_owned()) && output.memory.store_lesson_line(text) > 0 {
                    output.groups.push(group);
                }
            })
            .map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
            let delta = output.memory.rooms.len() - start;
            if records == 0 || delta == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{path}: no usable records"),
                ));
            }
            println!("[SR Commonsense source] {name} records={records} rooms={delta}");
        }
        debug_assert_eq!(
            output.groups.len(),
            output.memory.rooms.len() - output.science_end
        );
        Ok(output)
    }

    pub(crate) fn physical_profiles(
        &self,
        frozen: &crate::school_grade4::Grade4Frozen,
        attach_grade5: bool,
    ) -> Result<super::physical_sensory::PhysicalSensoryOrgan, Box<dyn std::error::Error>> {
        // Grade five can already be present in the read-only original memory prefix.
        let mut grade5 = Vec::new();
        if attach_grade5 {
            for (book, id) in crate::school_grade5::BOOKS.into_iter().enumerate() {
                for line in crate::school_grade5::chapters(id)?.0 {
                    grade5.push((book, line));
                }
            }
        }
        let first = self.memory.rooms.iter().enumerate().map(|(i, room)| {
            (
                self.attitude_book(i, frozen.review_book_group(i)),
                self.group(i),
                room.text.as_str(),
            )
        });
        let offset = self.memory.rooms.len();
        let extra = grade5
            .iter()
            .enumerate()
            .map(|(i, (book, line))| (100 + *book, offset + i, line.as_str()));
        let baike_path = "data/chinese_open/baike_qa2019/baike_qa_train.json";
        let baike_file = std::fs::File::open(baike_path)?;
        let mut baike_answers = Vec::<(usize, String)>::new();
        for (record, line) in std::io::BufRead::lines(std::io::BufReader::new(baike_file))
            .take(10_000)
            .enumerate()
        {
            let line = line?;
            let value: serde_json::Value = serde_json::from_str(&line)?;
            if let Some(answer) = value.get("answer").and_then(|v| v.as_str()) {
                baike_answers.push((record, answer.to_owned()));
            }
        }
        println!(
            "[PHYS corpus] existing rooms={} extra grade5 windows={} baike answers={}",
            offset,
            grade5.len(),
            baike_answers.len()
        );
        let baike_base = offset + grade5.len();
        let baike = baike_answers
            .iter()
            .map(|(record, answer)| (300, baike_base + *record, answer.as_str()));
        Ok(super::physical_sensory::PhysicalSensoryOrgan::observe(
            first.chain(extra).chain(baike),
        ))
    }

    pub fn group(&self, room: usize) -> usize {
        room.checked_sub(self.science_end)
            .and_then(|i| self.groups.get(i))
            .copied()
            .unwrap_or(room)
    }

    /// 0: original books, 1: science, 2: wikiHow, 3: commonsense QA.
    pub fn source(&self, room: usize) -> usize {
        if room < self.original {
            return 0;
        }
        if room < self.science_end {
            return 1;
        }
        2 + self
            .sources
            .iter()
            .skip(1)
            .filter(|(start, _)| room >= *start)
            .count()
    }

    pub fn attitude_book(&self, room: usize, original_group: usize) -> usize {
        if room < self.original {
            return original_group;
        }
        if room < self.science_end {
            return 4 + self.books.partition_point(|(i, _)| *i <= room);
        }
        4 + self.books.len() + self.sources.partition_point(|(i, _)| *i <= room)
    }

    pub fn label(&self, room: usize) -> &str {
        self.books
            .iter()
            .chain(&self.sources)
            .rev()
            .find(|(i, _)| room >= *i)
            .map_or("base 1–4", |(_, id)| id.as_str())
    }
}

pub(super) struct Admission<'a> {
    pub witnesses: Vec<&'a Witness>,
    pub exact: bool,
}

pub(super) fn admissions(rows: &Mining) -> BTreeMap<&Triple, Admission<'_>> {
    let mut bias = BTreeMap::<&str, [BTreeSet<usize>; 2]>::new();
    let mut verbs = BTreeMap::<&str, Vec<(&Triple, &Witness)>>::new();
    for (t, ws) in rows.eligible() {
        for w in ws {
            bias.entry(&t.0).or_default()[0].insert(w.group);
            bias.entry(&t.2).or_default()[1].insert(w.group);
            verbs.entry(&t.1).or_default().push((t, w));
        }
    }
    let mut out = BTreeMap::new();
    for (t, ws) in rows.eligible() {
        if independent(ws) >= 2 {
            out.insert(
                t,
                Admission {
                    witnesses: ws.iter().collect(),
                    exact: true,
                },
            );
            continue;
        }
        let [a, b] = [
            bias[t.0.as_str()][0].len() > bias[t.0.as_str()][1].len(),
            bias[t.2.as_str()][1].len() > bias[t.2.as_str()][0].len(),
        ];
        let strong = ws.iter().any(|w| {
            matches!(
                w.form,
                Form::Voice | Form::Result | Form::Causative | Form::Sequence
            )
        });
        if !(strong || (a && b)) {
            continue;
        }
        // A second clause must support the same predicate with a role-compatible
        // participant. Mere verb frequency or a same-room paraphrase does not vote.
        let mut witnesses: Vec<_> = ws.iter().collect();
        for &(other, w) in &verbs[t.1.as_str()] {
            if other != t
                && (other.0 == t.0 || other.2 == t.2)
                && ws.iter().any(|x| super::svo_miner::distinct(x, w))
            {
                witnesses.push(w);
            }
        }
        if witnesses.len() > ws.len() {
            out.insert(
                t,
                Admission {
                    witnesses,
                    exact: false,
                },
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain_mining::{
        cohesion::Graph,
        lexicon::{SelfMinedLexicon, TokenView},
    };

    #[test]
    fn common_reader_is_bounded_and_does_not_assert_questions() {
        let input = concat!(
            "{\"q\":\"这段只是测试问题\",\"a\":\"这段内容用来做测试。这也是同一条资料。\"}\n",
            "not parsed past limit\n",
        );
        let mut rooms = vec![];
        let n = common_rooms(std::io::Cursor::new(input), 1, &["q", "a"], |id, s| {
            rooms.push((id, s.to_owned()))
        })
        .unwrap();
        assert_eq!(n, 1);
        assert_eq!(rooms.len(), 3);
        assert!(rooms[0].1.ends_with('？'));
        assert!(rooms.iter().all(|(id, _)| *id == 0));
    }

    #[test]
    fn rejects_absent_or_tiny_pdf_text_layer() {
        assert!(native_han("\x0c\x0c扫描").is_err());
        assert_eq!(native_han(&"科学".repeat(500)).unwrap(), 1000);
    }

    #[test]
    fn admits_role_supported_family_but_not_repeat_or_unrelated_verb_neighbor() {
        let mut m = TextbookMemoryOrgan1::new(1);
        for _ in 0..100 {
            m.store_lesson_line("课堂安静。");
        }
        for line in [
            "工人修理机器。",
            "工人修理钟表。",
            "技师修理车轮。",
            "工人修理机器。",
            "农民帮助工人。",
            "工人帮助农民。",
        ] {
            m.store_lesson_line(line);
        }
        let lex = SelfMinedLexicon::mine([]);
        let view = TokenView::build(&m, &lex);
        let graph = Graph::segmented(&m, &view);
        let mining = Mining::scan(&m, &lex, &graph, |_, _| None);
        let a = admissions(&mining);
        assert!(a.keys().any(|t| t.2 == "机器"));
        assert!(a.keys().all(|t| t.2 != "车轮" && t.1 != "帮助"));
        assert!(a.values().all(|d| !d.exact));
    }
}
