//! Corpus-derived lexicon and non-overlapping, read-only token view.
use std::collections::{HashMap, HashSet};

use crate::school_grade1::{is_cjk, TextbookMemoryOrgan1};

use super::interlock::{self, Peer};

const MAX_MINED: usize = 5;

struct Candidate<'a> {
    word: &'a str,
    len: usize,
    count: usize,
    cohesion: f64,
    local: f64,
    pmi: f64,
    scale: f64,
}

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
    lego: bool,
}

#[derive(Default, Clone)]
pub(crate) struct SelfMinedLexicon {
    words: HashMap<String, Word>,
    suppressed: HashSet<String>,
    max_len: usize,
    min_support: usize,
    nominations: usize,
    rescued: Vec<(String, Vec<(String, Peer)>)>,
    paradigms: Vec<(String, String, f64)>,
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
        let texts = texts.into_iter().collect::<Vec<_>>();
        Self::mine_channels(&texts)
    }

    pub fn cohesion_only(&self) -> Self {
        Self {
            words: self
                .words
                .iter()
                .filter(|(_, word)| !word.lego)
                .map(|(name, word)| (name.clone(), *word))
                .collect(),
            max_len: MAX_MINED,
            min_support: self.min_support,
            ..Self::default()
        }
    }

    fn mine_channels(texts: &[&str]) -> Self {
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
        let mut lex = Self {
            max_len: MAX_MINED,
            min_support,
            ..Self::default()
        };
        let mut candidates = Vec::new();
        let join = |a: &str, b: &str, n: usize| {
            let denom = counts[a].n as f64 * counts[b].n as f64;
            (
                n as f64 / denom.sqrt(),
                (n as f64 * chars_seen as f64 / denom).ln(),
            )
        };
        for (&word, c) in &counts {
            if c.n < min_support || c.left.is_empty() {
                continue;
            }
            let exterior = boundary_evidence(&c.left, c.n).min(boundary_evidence(&c.right, c.n));
            if exterior < 0.30 {
                continue;
            }
            let ix = offsets(word);
            let len = ix.len() - 1;
            let (cohesion, pmi) =
                ix[1..len]
                    .iter()
                    .fold((1.0_f64, f64::INFINITY), |(cmin, pmin), &i| {
                        let (c, p) = join(&word[..i], &word[i..], c.n);
                        (cmin.min(c), pmin.min(p))
                    });
            if pmi < 0.9 {
                continue;
            }
            // A recurring whole phrase must not hide a weak adjacent character join.
            let (local, local_pmi) =
                ix.windows(3)
                    .fold((1.0_f64, f64::INFINITY), |(cmin, pmin), at| {
                        let [a, b, c] = [at[0], at[1], at[2]];
                        let (c, p) = join(&word[a..b], &word[b..c], counts[&word[a..c]].n);
                        (cmin.min(c), pmin.min(p))
                    });
            let scale = ((len - 1) as f64).sqrt() * (1.0 + exterior.min(1.0) * 0.20);
            let glue = 0.30 * cohesion + 0.70 * local - 0.20;
            let strong = cohesion >= 0.22 && glue > 0.0;
            if strong {
                lex.words.insert(
                    word.into(),
                    Word {
                        count: c.n,
                        cohesion,
                        gain: ((len - 1) as f64).sqrt() * glue * (1.0 + exterior.min(1.0) * 0.20),
                        lego: false,
                    },
                );
            }
            if strong || (cohesion < 0.22 && local_pmi > 0.0) {
                candidates.push(Candidate {
                    word,
                    len,
                    count: c.n,
                    cohesion,
                    local,
                    pmi,
                    scale,
                });
            }
        }
        candidates.sort_unstable_by_key(|c| c.word);
        let words = candidates.iter().map(|c| c.word).collect::<Vec<_>>();
        let ids = words
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, i))
            .collect::<HashMap<_, _>>();
        let mut slots = vec![interlock::Counts::default(); words.len()];
        for text in texts {
            for (_, run) in runs(text).filter(|&(k, _)| k == Kind::Han) {
                let ix = offsets(run);
                let chars = run.chars().collect::<Vec<_>>();
                for i in 0..chars.len() {
                    for j in i + 2..=(i + MAX_MINED).min(chars.len()) {
                        if let Some(&id) = ids.get(&run[ix[i]..ix[j]]) {
                            interlock::observe(&mut slots[id], &chars, i, j);
                        }
                    }
                }
            }
        }
        let fits = interlock::build(&words, &slots);
        let witnesses = fits
            .peers
            .iter()
            .map(|row| interlock::witnesses(row, &words))
            .collect::<Vec<_>>();
        let strength = |id: usize| witnesses[id].map_or(0.0, |(a, b)| b.fit.min(a.fit));
        // Evaluate shorter pieces first; the same segmenter measures all legal competing splits.
        let mut order = (0..words.len()).collect::<Vec<_>>();
        order.sort_by_key(|&i| candidates[i].len);
        for id in order {
            let c = &candidates[id];
            if lex.words.contains_key(c.word) {
                continue;
            }
            let Some((a, b)) = witnesses[id] else {
                continue;
            };
            let s = strength(id);
            let ix = offsets(c.word);
            let swallowed =
                [(ix[1], true), (ix[c.len - 1], false)]
                    .into_iter()
                    .any(|(cut, left)| {
                        let (prefix, suffix) = c.word.split_at(cut);
                        let (edge, inner) = if left {
                            (prefix, suffix)
                        } else {
                            (suffix, prefix)
                        };
                        let Some(&inner_id) = ids.get(inner) else {
                            return false;
                        };
                        let boundary_pmi = join(prefix, suffix, c.count).1;
                        let high_df = counts[edge].n as f64 > 0.008 * chars_seen as f64;
                        strength(inner_id) + 0.04 >= s
                            && (high_df || boundary_pmi + 0.5 < candidates[inner_id].pmi)
                    });
            if swallowed {
                continue;
            }
            let gain = c.scale * (0.60 * s + 0.25 * c.local + 0.15 * c.cohesion);
            let split_gain: f64 = lex
                .segment(c.word)
                .iter()
                .filter_map(|&w| lex.words.get(w))
                .map(|w| w.gain)
                .sum();
            if gain <= split_gain + 0.015 {
                continue;
            }
            lex.words.insert(
                c.word.into(),
                Word {
                    count: c.count,
                    cohesion: c.cohesion,
                    gain,
                    lego: true,
                },
            );
            let mut peers = vec![a, b];
            peers.extend(
                fits.peers[id]
                    .iter()
                    .copied()
                    .find(|p| p.id != a.id && p.id != b.id),
            );
            lex.rescued.push((
                c.word.to_owned(),
                peers
                    .into_iter()
                    .map(|p| (words[p.id].to_owned(), p))
                    .collect(),
            ));
        }
        for (a, row) in fits.peers.iter().enumerate() {
            if !lex.words.contains_key(words[a]) {
                continue;
            }
            for p in row
                .iter()
                .filter(|p| p.id > a && lex.words.contains_key(words[p.id]))
            {
                lex.paradigms
                    .push((words[a].to_owned(), words[p.id].to_owned(), p.fit));
            }
        }
        lex.nominations = fits.nominations;
        lex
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
                lego: false,
            },
        );
        self.max_len = self.max_len.max(len);
        true
    }

    // Course-local copy. Older scores and boundaries remain immutable.
    pub(crate) fn inherit(&mut self, old: &Self) {
        for (name, w) in &old.words {
            let entry = self.words.entry(name.clone()).or_insert(*w);
            entry.gain = entry.gain.max(w.gain);
        }
        self.suppressed.extend(old.suppressed.iter().cloned());
        self.max_len = self.max_len.max(old.max_len);
    }

    // Already supported by independent exact substitutions. No length cap.
    pub(crate) fn confirm_block(&mut self, word: &str) {
        self.suppressed.remove(word);
        self.insert_online(word);
        if let Some(entry) = self.words.get_mut(word) {
            entry.gain = entry.gain.max(2.0 * word.chars().count() as f64);
        }
    }

    /// Reasoning-layer reverse feedback ("这个词该这样分"): break a glued composite
    /// block into verified sub-pieces without mutating any frozen memory rooms.
    pub(crate) fn confirm_split(&mut self, word: &str, parts: &[&str]) -> bool {
        if word.chars().count() < 2 || parts.len() < 2 || parts.concat() != word {
            return false;
        }
        let changed = self.suppressed.insert(word.to_owned());
        for &part in parts {
            if part.chars().count() >= 2 {
                self.confirm_block(part);
            }
        }
        changed
    }

    pub fn segment<'a>(&self, text: &'a str) -> Vec<&'a str> {
        self.partition(text, false)
    }

    pub(crate) fn children<'a>(&self, text: &'a str) -> Vec<&'a str> {
        self.partition(text, true)
    }

    fn partition<'a>(&self, text: &'a str, inside: bool) -> Vec<&'a str> {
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
                    let mut coverage = vec![0usize; n + 1];
                    for i in (0..n).rev() {
                        next[i] = i + 1;
                        best[i] = best[i + 1];
                        coverage[i] = 1 + coverage[i + 1];
                        for j in i + 2..=(i + self.max_len).min(n) {
                            if inside && i == 0 && j == n {
                                continue;
                            }
                            let cand = &run[ix[i]..ix[j]];
                            if self.suppressed.contains(cand) {
                                continue;
                            }
                            if let Some(w) = self.words.get(cand) {
                                let score = w.gain + best[j];
                                // Same evidence and coverage: prefer fewer, larger reusable blocks.
                                let size = (j - i).pow(2) + coverage[j];
                                if score > best[i] || (score == best[i] && size > coverage[i]) {
                                    coverage[i] = size;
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

    pub fn audit_paths(&self, used: &TokenView) {
        let mut admitted = [[0; 3]; 2];
        let mut emitted = [[0; 3]; 2];
        for (word, info) in self.words.iter().filter(|(_, info)| info.count > 0) {
            let bucket = (word.chars().count() - 2).min(2);
            let channel = usize::from(info.lego);
            admitted[channel][bucket] += 1;
            emitted[channel][bucket] += usize::from(used.ids.contains_key(word.as_str()));
        }
        println!("[DM lexicon paths] min_support={} sparse comparisons={} A accepted/emitted={:?}/{:?} B accepted/emitted={:?}/{:?} (2/3/4+)",
            self.min_support, self.nominations, admitted[0], emitted[0], admitted[1], emitted[1]);
        let mut ranked = self
            .rescued
            .iter()
            .filter(|(word, _)| used.ids.contains_key(word.as_str()))
            .collect::<Vec<_>>();
        ranked.sort_by_key(|(word, _)| (std::cmp::Reverse(self.words[word].count), word));
        for (word, peers) in ranked.into_iter().take(25) {
            let info = &self.words[word];
            let peers = peers
                .iter()
                .map(|(other, p)| {
                    let slots = p
                        .slots
                        .into_iter()
                        .flatten()
                        .map(|(side, slot)| format!("{}:{slot}", ["L", "R"][side]))
                        .collect::<Vec<_>>()
                        .join("/");
                    format!("{other}({:.3}; {slots})", p.fit)
                })
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "[DM lego rescued] {word} count={} cohesion={:.3} peers=[{peers}]",
                info.count, info.cohesion
            );
        }
    }

    pub fn paradigms(&self, view: &TokenView) -> Vec<(usize, usize, f64)> {
        self.paradigms
            .iter()
            .filter_map(|(a, b, fit)| {
                Some((*view.ids.get(a)? as usize, *view.ids.get(b)? as usize, *fit))
            })
            .collect()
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

pub(crate) struct TokenView {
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
    fn interlocking_recovers_a_weak_join_and_feeds_the_macro_graph() {
        let words = ["甲乙", "丙丁", "戊己"];
        let mut texts = Vec::new();
        for word in words {
            for left in ["描绘", "换用"] {
                for right in ["容器", "记号"] {
                    texts.push(format!("{left}{word}{right}"));
                    texts.push(format!("{left}{word}{right}"));
                }
            }
        }
        // High independent character frequencies make only the first whole a weak join.
        texts.extend(std::iter::repeat_n("甲，乙".to_string(), 43));
        // Independent surface forms also let IDF distinguish a context from a corpus-wide slot.
        for i in 0..180 {
            let a = char::from_u32(0x5100 + i * 2).unwrap();
            let b = char::from_u32(0x5101 + i * 2).unwrap();
            texts.push(format!("{a}{b}。{a}{b}。"));
        }
        let lex = SelfMinedLexicon::mine(texts.iter().map(String::as_str));
        assert_eq!(lex.cohesion_only().segment(words[0]), ["甲", "乙"]);
        assert_eq!(lex.segment(words[0]), [words[0]]);
        assert!(lex.words[words[0]].lego);
        let mut memory = TextbookMemoryOrgan1::new(9);
        for text in &texts {
            memory.store_lesson_line(text);
        }
        let view = TokenView::build(&memory, &lex);
        let syn = super::super::Graph::macro_graph(&memory, &view, &[]);
        let both = super::super::Graph::macro_graph(&memory, &view, &lex.paradigms(&view));
        let a = both.id(words[0]).unwrap();
        let b = both.id(words[1]).unwrap();
        assert_eq!(syn.affinity(a, b).to_bits(), 0);
        assert!(both.affinity(a, b) >= 0.27);
        assert!(both.edge_sources[1] > 0);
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

    #[test]
    fn confirm_split_feedback_breaks_glued_block_and_preserves_parts() {
        let mut lex = SelfMinedLexicon::default();
        lex.confirm_block("圆池");
        lex.confirm_block("慢慢走开");
        assert_eq!(lex.segment("小雀在圆池边"), ["小", "雀", "在", "圆池", "边"]);
        assert!(lex.confirm_split("圆池", &["圆", "池"]));
        assert_eq!(lex.segment("小雀在圆池边"), ["小", "雀", "在", "圆", "池", "边"]);
        assert!(lex.confirm_split("慢慢走开", &["慢慢", "走开"]));
        assert_eq!(lex.segment("慢慢走开"), ["慢慢", "走开"]);
        // A later explicit confirm_block can re-admit a block if ever verified as atomic.
        lex.confirm_block("圆池");
        assert_eq!(lex.segment("小雀在圆池边"), ["小", "雀", "在", "圆池", "边"]);
    }
}
