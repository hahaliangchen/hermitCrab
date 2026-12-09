//! A disposable, source-labelled extension of the frozen textbook memory.
use std::collections::{BTreeMap, BTreeSet};
use std::io;

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};
use crate::school_grade4::textbook_windows;

use super::{
    homework::Triple,
    svo_miner::{independent, Form, Mining, Witness},
};

pub(super) struct ScienceCorpus {
    pub memory: TextbookMemoryOrgan1,
    original: usize,
    books: Vec<(usize, String)>,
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
            "[SR Science corpus] base={} science={} optional commonsense=0 (not loaded)",
            out.original,
            out.memory.rooms.len() - out.original
        );
        Ok(out)
    }

    pub fn is_science(&self, room: usize) -> bool {
        room >= self.original
    }

    pub fn label(&self, room: usize) -> &str {
        self.books
            .iter()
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
            bias.entry(&t.0).or_default()[0].insert(w.room);
            bias.entry(&t.2).or_default()[1].insert(w.room);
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
