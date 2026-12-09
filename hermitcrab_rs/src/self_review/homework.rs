use std::collections::{BTreeMap, BTreeSet};

use crate::domain_mining::{
    cohesion::Graph,
    controller::{Controller, Outcome},
    cross_domain::{self, Classification},
    lexicon::SelfMinedLexicon,
};
use crate::school_grade1::TextbookMemoryOrgan1;
use crate::school_grade4::Grade4Frozen;

pub type Triple = (String, String, String);

pub fn reverse(t: &Triple) -> Triple {
    (t.2.clone(), t.1.clone(), t.0.clone())
}
pub fn voice(t: &Triple) -> String {
    format!("{}把{}{}了", t.0, t.2, t.1)
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Frame {
    pub left: String,
    pub right: String,
}
impl Frame {
    pub fn fill(&self, word: &str) -> String {
        format!("{}{word}{}", self.left, self.right)
    }
    pub fn display(&self) -> String {
        self.fill("___")
    }
}

#[derive(Clone)]
pub struct Replacement {
    pub frame: Frame,
    pub original: String,
    pub candidate: String,
    pub domain: usize,
}

#[derive(Clone)]
pub struct CrossTask {
    pub from: usize,
    pub to: usize,
    pub attr: Option<usize>,
}

pub struct HomeworkGenerator<'a> {
    pub graph: &'a Graph<'a>,
    pub controller: &'a Controller,
    pub lexicon: &'a SelfMinedLexicon,
}

impl HomeworkGenerator<'_> {
    pub fn actions(
        lex: &SelfMinedLexicon,
        frozen: &Grade4Frozen,
    ) -> BTreeMap<Triple, BTreeSet<String>> {
        let tagger = jieba_rs::Jieba::new();
        let mut found = BTreeMap::<Triple, BTreeSet<String>>::new();
        for room in &frozen.memory().rooms {
            for piece in room
                .text
                .split_inclusive(['。', '？', '?', '！', '!', '；', ';'])
            {
                if piece.ends_with(['？', '?']) {
                    continue;
                }
                for clause in
                    piece.split(['，', ',', '：', ':', '；', '、', '“', '”', '。', '！', '!'])
                {
                    let clause = clause.trim();
                    if !clause.contains(['把', '被']) {
                        continue;
                    }
                    let Some(triple) = frozen.review_action(&tagger, clause) else {
                        continue;
                    };
                    // Require whole mined words, or a continuous sequence of them, at all three
                    // argument/predicate boundaries. A legacy fragment inside a word is not evidence.
                    let tokens = lex.segment(clause);
                    let aligned = |w: &str| {
                        clause.match_indices(w).any(|(i,s)| {
                        let start = clause[i..].as_ptr();
                        let end = s.as_ptr().wrapping_add(s.len());
                        let first = tokens.iter().position(|t| t.as_ptr() == start);
                        let last = tokens.iter().position(|t| t.as_ptr().wrapping_add(t.len()) == end);
                        matches!((first,last), (Some(a),Some(b)) if a <= b && tokens[a..=b].iter().map(|s| s.len()).sum::<usize>() == w.len())
                    })
                    };
                    if [&triple.0, &triple.1, &triple.2].iter().all(|w| aligned(w)) {
                        found.entry(triple).or_default().insert(clause.to_owned());
                    }
                }
            }
        }
        found
    }

    pub fn substitutions(&self, memory: &TextbookMemoryOrgan1) -> Vec<Replacement> {
        let original_texts = memory
            .rooms
            .iter()
            .map(|r| r.text.trim())
            .collect::<BTreeSet<_>>();
        let mut peers = vec![BTreeMap::<usize, usize>::new(); self.graph.names.len()];
        for (room, r) in self.controller.rooms.iter().enumerate() {
            for &u in &r.members {
                let a = self.graph.name(u);
                if a.chars().count() < 2 {
                    continue;
                }
                for &v in &r.members {
                    let b = self.graph.name(v);
                    if a.contains(b)
                        || b.contains(a)
                        || b.chars().count() < 2
                        || self.graph.affinity(u, v) < 0.27
                    {
                        continue;
                    }
                    peers[u].entry(v).or_insert(room);
                }
            }
        }
        let mut jobs = BTreeMap::new();
        for room in &memory.rooms {
            let text = room.text.trim();
            if !(6..=100).contains(&text.chars().count()) {
                continue;
            }
            for original in self.lexicon.segment(text) {
                let Some(id) = self.graph.id(original) else {
                    continue;
                };
                if peers[id].is_empty() {
                    continue;
                }
                let pos = original.as_ptr() as usize - text.as_ptr() as usize;
                let frame = Frame {
                    left: text[..pos].into(),
                    right: text[pos + original.len()..].into(),
                };
                for (&to, &domain) in &peers[id] {
                    let candidate = self.graph.name(to);
                    let proposal = frame.fill(candidate);
                    if original_texts.contains(proposal.as_str()) {
                        continue;
                    }
                    jobs.entry((frame.clone(), candidate.to_owned()))
                        .or_insert_with(|| Replacement {
                            frame: frame.clone(),
                            original: original.to_owned(),
                            candidate: candidate.to_owned(),
                            domain,
                        });
                }
            }
        }
        jobs.into_values().collect()
    }

    pub fn cross_tasks(&self, seeds: impl IntoIterator<Item = (usize, usize)>) -> Vec<CrossTask> {
        let mut tasks = Vec::new();
        for (from, to) in seeds {
            let probe = self.controller.probe(self.graph, from, to);
            if !matches!(probe.outcome, Outcome::Closed)
                || !probe
                    .distance
                    .as_ref()
                    .is_some_and(|d| cross_domain::classify(d) == Classification::CrossDomainBridge)
            {
                continue;
            }
            tasks.push(CrossTask {
                from,
                to,
                attr: None,
            });
            let source = &self.controller.rooms[probe.rooms[0]];
            for &(attr, _) in &self.graph.neighbors[from] {
                if attr != to
                    && !probe.anchors.contains(&attr)
                    && self.graph.name(attr).chars().count() > 1
                    && source.members.contains(&attr)
                {
                    tasks.push(CrossTask {
                        from,
                        to,
                        attr: Some(attr),
                    });
                }
            }
        }
        tasks
    }

    pub fn cross_sentence(&self, task: &CrossTask) -> String {
        let (u, v) = (self.graph.name(task.from), self.graph.name(task.to));
        match task.attr {
            None => format!("可以沿共有组织框架类比「{u}」和「{v}」，但不复制具体属性。"),
            Some(attr) => format!(
                "既然「{u}」可关联「{}」，「{v}」也能继承这一具体属性。",
                self.graph.name(attr)
            ),
        }
    }
}
