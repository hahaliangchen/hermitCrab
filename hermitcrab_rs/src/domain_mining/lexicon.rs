//! Corpus-derived lexicon and non-overlapping, read-only token view.
use std::collections::HashMap;

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};

const MAX_MINED: usize = 5;

#[derive(Default)]
struct Counts {
    n: usize,
    left: HashMap<Option<char>, usize>,
    right: HashMap<Option<char>, usize>,
}

#[derive(Clone, Copy)]
struct Word {
    count: usize,
    cohesion: f64,
    gain: f64,
}

#[derive(Default)]
pub(super) struct SelfMinedLexicon {
    words: HashMap<String, Word>,
    max_len: usize,
    min_support: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Han,
    Number,
    Boundary,
}

fn kind(c: char) -> Kind {
    if is_cjk(c) {
        Kind::Han
    } else if c.is_ascii_digit() {
        Kind::Number
    } else {
        Kind::Boundary
    }
}

fn runs(text: &str) -> impl Iterator<Item = (Kind, &str)> {
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    std::iter::from_fn(move || {
        let (_, c) = chars.next()?;
        let k = kind(c);
        while chars.peek().is_some_and(|&(_, c)| kind(c) == k) {
            chars.next();
        }
        let end = chars.peek().map_or(text.len(), |&(i, _)| i);
        let run = &text[start..end];
        start = end;
        Some((k, run))
    })
}

fn offsets(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect()
}

fn boundary_evidence(counts: &HashMap<Option<char>, usize>, n: usize) -> f64 {
    // A punctuation/line edge is direct boundary evidence even with a single neighbor.
    // Sort counts before accumulation for repeatable floating-point results.
    let mut counts_by_size = counts.values().copied().collect::<Vec<_>>();
    counts_by_size.sort_unstable();
    let entropy = counts_by_size
        .into_iter()
        .map(|k| {
            let p = k as f64 / n as f64;
            -p * p.ln()
        })
        .sum::<f64>();
    entropy + counts.get(&None).copied().unwrap_or(0) as f64 / n as f64
}

impl SelfMinedLexicon {
    pub fn mine<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        let mut counts = HashMap::<&str, Counts>::new();
        let mut chars_seen = 0;
        for text in texts {
            for (_, run) in runs(text).filter(|&(k, _)| k == Kind::Han) {
                let ix = offsets(run);
                let chars = run.chars().collect::<Vec<_>>();
                chars_seen += chars.len();
                for i in 0..chars.len() {
                    for j in i + 1..=(i + MAX_MINED).min(chars.len()) {
                        let c = counts.entry(&run[ix[i]..ix[j]]).or_default();
                        c.n += 1;
                        if j - i >= 2 {
                            *c.left
                                .entry(i.checked_sub(1).map(|k| chars[k]))
                                .or_default() += 1;
                            *c.right.entry(chars.get(j).copied()).or_default() += 1;
                        }
                    }
                }
            }
        }
        let min_support = 2 + chars_seen.max(1).ilog10().saturating_sub(3) as usize;
        let mut words = HashMap::new();
        for (&word, c) in &counts {
            let n = c.n as f64;
            if c.n < min_support || c.left.is_empty() {
                continue;
            }
            let exterior = boundary_evidence(&c.left, c.n).min(boundary_evidence(&c.right, c.n));
            if exterior < 0.30 {
                continue;
            }
            let mut cohesion: f64 = 1.0;
            let mut pmi = f64::INFINITY;
            let mut splits = 0;
            for (i, _) in word.char_indices().skip(1) {
                let l = counts[&word[..i]].n as f64;
                let r = counts[&word[i..]].n as f64;
                cohesion = cohesion.min(n / (l * r).sqrt());
                pmi = pmi.min((n * chars_seen as f64 / (l * r)).ln());
                splits += 1;
            }
            // A recurring whole phrase must not hide a weak adjacent character join.
            let ix = offsets(word);
            let local = ix
                .windows(3)
                .map(|at| {
                    let [a, b, c] = [at[0], at[1], at[2]];
                    counts[&word[a..c]].n as f64
                        / ((counts[&word[a..b]].n as f64) * (counts[&word[b..c]].n as f64)).sqrt()
                })
                .fold(1.0, f64::min);
            let gain = (splits as f64).sqrt()
                * (0.30 * cohesion + 0.70 * local - 0.20)
                * (1.0 + exterior.min(1.0) * 0.20);
            if cohesion >= 0.22 && pmi >= 0.9 && gain > 0.0 {
                words.insert(
                    word.to_owned(),
                    Word {
                        count: c.n,
                        cohesion,
                        gain,
                    },
                );
            }
        }
        Self {
            words,
            max_len: MAX_MINED,
            min_support,
        }
    }

    /// Explicit online observation; old entries and all source rooms are untouched.
    pub fn insert_online(&mut self, word: &str) -> bool {
        let len = word.chars().count();
        if len < 2 || !word.chars().all(is_cjk) || self.words.contains_key(word) {
            return false;
        }
        self.words.insert(
            word.to_owned(),
            Word {
                count: 0,
                cohesion: 0.0,
                gain: 2.0 * len as f64,
            },
        );
        self.max_len = self.max_len.max(len);
        true
    }

    pub fn segment<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut result = Vec::new();
        for (k, run) in runs(text) {
            match k {
                Kind::Boundary => (),
                Kind::Number => result.push(run),
                Kind::Han => {
                    let ix = offsets(run);
                    let n = ix.len() - 1;
                    let mut best = vec![0.0; n + 1];
                    let mut next = vec![0; n];
                    for i in (0..n).rev() {
                        next[i] = i + 1;
                        best[i] = best[i + 1];
                        for j in i + 2..=(i + self.max_len).min(n) {
                            if let Some(w) = self.words.get(&run[ix[i]..ix[j]]) {
                                let score = w.gain + best[j];
                                if score > best[i] {
                                    next[i] = j;
                                    best[i] = score;
                                }
                            }
                        }
                    }
                    let mut i = 0;
                    while i < n {
                        let j = next[i];
                        result.push(&run[ix[i]..ix[j]]);
                        i = j;
                    }
                }
            }
        }
        result
    }

    pub fn audit(&self, used: &TokenView) {
        let mut sizes = [0; 3];
        let mut selected = [0; 3];
        let mut top = self
            .words
            .iter()
            .filter(|(_, w)| w.count > 0)
            .collect::<Vec<_>>();
        for (word, _) in &top {
            let i = (word.chars().count() - 2).min(2);
            sizes[i] += 1;
            selected[i] += usize::from(used.ids.contains_key(word.as_str()));
        }
        top.sort_by(|a, b| {
            b.1.cohesion
                .total_cmp(&a.1.cohesion)
                .then(b.1.count.cmp(&a.1.count))
                .then(a.0.cmp(b.0))
        });
        let top = top
            .iter()
            .filter(|(word, _)| used.ids.contains_key(word.as_str()))
            .take(30)
            .map(|(w, s)| format!("{w}({:.3};{})", s.cohesion, s.count))
            .collect::<Vec<_>>();
        println!(
            "[DM lexicon] support={} accepted={} sizes(2/3/4+)={sizes:?}; emitted={selected:?}",
            self.min_support,
            sizes.iter().sum::<usize>()
        );
        println!("[DM lexicon top] {}", top.join("/"));
    }
}

pub(super) struct TokenView {
    pub ids: HashMap<String, u32>,
    pub names: Vec<String>,
    pub postings: Vec<Vec<u32>>,
}

impl TokenView {
    pub fn build(memory: &TextbookMemoryOrgan1, lexicon: &SelfMinedLexicon) -> Self {
        let mut view = Self {
            ids: HashMap::new(),
            names: Vec::new(),
            postings: Vec::new(),
        };
        for (room, original) in memory.rooms.iter().enumerate() {
            for word in lexicon.segment(&original.text) {
                let id = *view.ids.entry(word.to_owned()).or_insert_with(|| {
                    let id = view.names.len() as u32;
                    view.names.push(word.to_owned());
                    view.postings.push(Vec::new());
                    id
                }) as usize;
                let row = &mut view.postings[id];
                if row.last() != Some(&(room as u32)) {
                    row.push(room as u32);
                }
            }
        }
        view
    }

    pub fn discarded(&self, memory: &TextbookMemoryOrgan1, lexicon: &SelfMinedLexicon) {
        let mut candidates = memory
            .id_to_word
            .iter()
            .zip(&memory.postings)
            .filter(|(w, p)| {
                w.chars().count() == 2
                    && w.chars().all(is_cjk)
                    && p.len() >= 2
                    && !self.ids.contains_key(w.as_str())
            })
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(w, p)| (std::cmp::Reverse(p.len()), w.as_str()));
        let mut printed = 0;
        for (w, p) in candidates {
            let witness = p.iter().find_map(|&(id, _)| {
                let terms = lexicon.segment(&memory.rooms[id as usize].text);
                terms.windows(2).find_map(|pair| {
                    let (a, b) = (pair[0], pair[1]);
                    // Both surfaces must be adjacent in the original, not across punctuation.
                    let adjacent = a.as_ptr().wrapping_add(a.len()) == b.as_ptr();
                    let mut edge = a.chars().next_back()?.to_string();
                    edge.push(b.chars().next()?);
                    (adjacent && edge == *w).then_some((a, b))
                })
            });
            if let Some((a, b)) = witness {
                println!("[DM discarded] {w} DF={} → {a} | {b}", p.len());
                printed += 1;
                if printed == 12 {
                    break;
                }
            }
        }
    }
}

pub(super) fn example(label: &str, lexicon: &SelfMinedLexicon, text: &str) {
    let text = &text[..text.char_indices().nth(84).map_or(text.len(), |(i, _)| i)];
    println!(
        "[{label}] {text}\n  old={:?}\n  new={:?}",
        crate::school_grade1::tokenize_school_text(text),
        lexicon.segment(text)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mines_recurrent_words_not_boundary_fragments() {
        let lex = SelfMinedLexicon::mine([
            "看白鹭飞走",
            "一对白鹭停下",
            "白鹭，白鹭。",
            "晚霞落下",
            "看见晚霞真好",
            "晚霞，晚霞。",
            "白鹭晚霞入画",
            "白鹭晚霞同框",
        ]);
        assert_eq!(lex.segment("白鹭晚霞"), ["白鹭", "晚霞"]);
        assert!(!lex.words.contains_key("鹭晚"));
    }

    #[test]
    fn segmentation_covers_every_character_once_and_respects_run_edges() {
        let mut lex = SelfMinedLexicon::default();
        assert!(lex.insert_online("甲乙"));
        assert!(lex.insert_online("乙丙丁"));
        assert_eq!(
            lex.segment("甲乙丙丁，戊123己"),
            ["甲", "乙丙丁", "戊", "123", "己"]
        );
        assert_eq!(lex.segment("甲，乙"), ["甲", "乙"]);
    }

    #[test]
    fn online_addition_leaves_old_entries_intact_and_never_uses_unknown_token() {
        let mut lex = SelfMinedLexicon::default();
        assert!(lex.insert_online("已有"));
        assert_eq!(lex.segment("已有锚新"), ["已有", "锚", "新"]);
        assert!(lex.insert_online("锚新"));
        assert!(!lex.insert_online("锚新"));
        assert!(!lex.insert_online("锚1"));
        assert_eq!(lex.segment("已有锚新"), ["已有", "锚新"]);
    }
}
