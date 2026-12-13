//! Observed whole-clause substitution frames. New spans can contain
//! previously learned words. Only literal observations enter this index.
use super::{is_cjk, is_punct_char, SparseRoom3D, SurfaceToken};
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Frame = (String, String);
type Votes = BTreeMap<String, BTreeMap<String, BTreeSet<Frame>>>;

#[derive(Clone, Default)]
pub(crate) struct Frames {
    slots: BTreeMap<String, BTreeMap<String, BTreeSet<String>>>,
    // Preserve partial support across independent single-line stream updates.
    pending: Votes,
}

impl Frames {
    pub fn observe(&mut self, room: &SparseRoom3D) {
        for clause in room.tokens.split(|t| !t.is_word()) {
            let text: String = clause.iter().map(SurfaceToken::as_str).collect();
            let mut start = 0;
            for t in clause {
                let w = t.as_str();
                let end = start + w.len();
                let (l, r) = (&text[..start], &text[end..]);
                if w.chars().count() >= 2 && l.chars().count() + r.chars().count() >= 2 {
                    self.slots
                        .entry(l.to_owned())
                        .or_default()
                        .entry(r.to_owned())
                        .or_default()
                        .insert(w.to_owned());
                }
                start = end;
            }
        }
    }

    fn collect<'a>(
        &self,
        lines: impl Iterator<Item = &'a str>,
        known: &HashMap<String, u32>,
        support: &mut Votes,
    ) {
        for clause in lines.flat_map(|s| s.split(is_punct_char).map(str::trim)) {
            let cuts: Vec<_> = clause
                .char_indices()
                .map(|(i, _)| i)
                .chain([clause.len()])
                .collect();
            if cuts.len() < 5 {
                continue;
            }
            for (i, &start) in cuts.iter().enumerate() {
                let left = &clause[..start];
                let Some(rights) = self.slots.get(left) else {
                    continue;
                };
                for &end in cuts.iter().skip(i + 2) {
                    let right = &clause[end..];
                    let Some(peers) = rights.get(right) else {
                        continue;
                    };
                    let word = &clause[start..end];
                    if known.contains_key(word) || !word.chars().all(is_cjk) {
                        continue;
                    }
                    let row = support.entry(word.to_owned()).or_default();
                    for peer in peers {
                        row.entry(peer.clone())
                            .or_default()
                            .insert((left.to_owned(), right.to_owned()));
                    }
                }
            }
        }
    }

    fn accepted(votes: &Votes) -> BTreeMap<String, BTreeSet<String>> {
        votes
            .iter()
            .filter_map(|(word, row)| {
                let peers: BTreeSet<_> = row
                    .iter()
                    .filter(|(_, f)| f.len() >= 2)
                    .map(|(p, _)| p.clone())
                    .collect();
                (!peers.is_empty()).then(|| (word.clone(), peers))
            })
            .collect()
    }

    pub fn probe<'a>(
        &self,
        lines: impl Iterator<Item = &'a str>,
        known: &HashMap<String, u32>,
    ) -> BTreeMap<String, BTreeSet<String>> {
        let mut support = Votes::new();
        self.collect(lines, known, &mut support);
        Self::accepted(&support)
    }

    pub fn append<'a>(
        &mut self,
        lines: impl Iterator<Item = &'a str>,
        known: &HashMap<String, u32>,
    ) -> BTreeMap<String, BTreeSet<String>> {
        let mut support = std::mem::take(&mut self.pending);
        self.collect(lines, known, &mut support);
        let found = Self::accepted(&support);
        support.retain(|w, _| !known.contains_key(w) && !found.contains_key(w));
        self.pending = support;
        found
    }
}
