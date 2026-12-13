//! An exact substitution is evidence for a boundary, never a teacher label.
//! The frozen book contains training observations only. An opening belongs to
//! one passage and one question and cannot become evidence for another.
use super::super::{discover_pairs, spans_from};
use super::*;
use crate::domain_mining::lexicon::SelfMinedLexicon;
use crate::engine::Dynamic3x6Engine;

type Room = BTreeMap<String, Vector>;

pub(super) fn memory<'a>(
    lines: impl Iterator<Item = &'a str>,
    seed: u64,
    old: Option<&SlimHippocampus>,
) -> SlimHippocampus {
    let lines: Vec<_> = lines.collect();
    let spans = spans_from(lines.iter().copied());
    let blocks = discover_pairs(&spans).into_iter().flatten().collect();
    SlimHippocampus::from_blocks(lines, seed, old, Some(&blocks))
}

#[derive(Clone)]
pub(super) struct Book {
    pub lex: SelfMinedLexicon,
    rooms: Vec<Room>,
    local_rooms: usize,
    pub known: BTreeMap<String, Vec<(usize, Vector)>>,
}

pub(super) struct Opening {
    pub memory: SlimHippocampus,
    pub index: LocalIndex,
    pub coords: BTreeMap<String, Vec<(usize, Vector)>>,
    local_rooms: usize,
}

impl Book {
    pub fn new(h: &SlimHippocampus, brain: &Brain) -> Self {
        let mut known = BTreeMap::<String, Vec<_>>::new();
        let rooms = brain
            .rooms
            .iter()
            .enumerate()
            .map(|(slot, r)| {
                for (w, &v) in &r.vectors {
                    known.entry(w.clone()).or_default().push((slot, v));
                }
                r.vectors.clone()
            })
            .collect();
        Self {
            lex: h.lexicon.clone(),
            local_rooms: brain.rooms.len(),
            rooms,
            known,
        }
    }

    pub fn inherit(&mut self, old: &Self) {
        let offset = self.rooms.len();
        self.rooms.extend(old.rooms.iter().cloned());
        for (w, positions) in &old.known {
            self.known
                .entry(w.clone())
                .or_default()
                .extend(positions.iter().map(|(s, v)| (s + offset, *v)));
        }
    }

    // Query only frames witnessed in the training corpus. Repeated examples
    // of a single frame cannot supply a second vote. Do not count the question
    // as an assertion or the model's own suggestions as anchors.
    pub fn open(&self, h: &SlimHippocampus, passage: &[String], seed: u64) -> Option<Opening> {
        let accepted = h
            .frames
            .as_ref()?
            .probe(passage.iter().map(String::as_str), &h.word_to_id);
        if accepted.is_empty() {
            return None;
        }
        let mut lex = self.lex.clone();
        for w in accepted.keys() {
            lex.confirm_block(w);
        }
        let mut memory = SlimHippocampus::with_lexicon(lex, seed, true);
        for s in passage {
            memory.ingest_line(s);
        }
        memory.rebuild_interface_index();
        let index = LocalIndex::build(&memory);
        let mut coords = BTreeMap::new();
        let mut pending = BTreeMap::<usize, Vec<(&String, Vec<&String>)>>::new();
        for (w, peers) in &accepted {
            if !memory.word_to_id.contains_key(w) {
                continue;
            }
            let mut by_room = BTreeMap::<usize, Vec<_>>::new();
            for p in peers {
                for &(slot, _) in self.known.get(p).into_iter().flatten() {
                    by_room.entry(slot).or_default().push(p);
                }
            }
            for (slot, anchors) in by_room {
                // A single anchor would just duplicate a known coordinate.
                if anchors.len() >= 2 {
                    pending.entry(slot).or_default().push((w, anchors));
                }
            }
        }
        if !pending.is_empty() {
            let mut engine = Dynamic3x6Engine::scratch(seed);
            for (slot, requests) in pending {
                let sid = engine.import_room(self.rooms[slot].iter());
                for (word, anchors) in requests {
                    // Refuse an undefined direction instead of using a random centre.
                    let direction = anchors
                        .iter()
                        .fold([0.; 3], |v, w| add3(v, self.rooms[slot][*w]));
                    if crate::math3d::norm3(direction) <= 1e-6 {
                        continue;
                    }
                    let ids: Vec<_> = anchors.iter().map(|w| engine.word_id(w).unwrap()).collect();
                    let (id, _) = engine.get_or_intern_word(word);
                    if engine.admit_oov_word_into_space(id, &ids, sid, 3, usize::MAX) {
                        let v = engine.spaces[sid as usize]
                            .project_local(engine.get_word_vec(id, sid).unwrap());
                        coords
                            .entry(word.clone())
                            .or_insert_with(Vec::new)
                            .push((slot, v));
                    }
                }
            }
        }
        Some(Opening {
            memory,
            index,
            coords,
            local_rooms: self.local_rooms,
        })
    }
}

pub(super) fn words(lex: &SelfMinedLexicon, s: &str) -> Vec<String> {
    SlimHippocampus::segment_with(lex, s)
        .into_iter()
        .filter(|t| t.is_word() || t.as_str() == "？")
        .map(|t| t.as_str().to_owned())
        .collect()
}

impl Opening {
    // Existing event fields were trained with Frame::Room. The selection
    // graph keeps those coordinates separate from its decoder readout IDs.
    pub fn apply_event(&self, tokens: &mut [Token]) {
        self.apply(tokens);
        for t in tokens {
            for (slot, v) in t.grounded.drain(..) {
                if slot < self.local_rooms {
                    t.prior.push((slot, v));
                }
            }
        }
    }
    pub fn apply(&self, tokens: &mut [Token]) {
        let words: Vec<_> = tokens.iter().map(|t| t.text.clone()).collect();
        for (i, t) in tokens.iter_mut().enumerate() {
            if let Some(v) = self.coords.get(&t.text) {
                t.grounded.extend_from_slice(v);
            }
            // Peer IDs are index-local. Only a position in the normalized
            // sentence basis is portable, never a temporary peer number.
            if t.memory.is_none() {
                t.memory = self.index.lookup(&words, i).map(|(v, _)| (v, None));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math3d::{norm3, unit3};

    #[test]
    fn stream_reuses_distinct_frames_and_keeps_the_original_prefix() {
        let mut h = memory(
            [
                "皮球放在柜子里。",
                "我拿走皮球。",
                "画笔放在柜子里。",
                "我拿走画笔。",
            ]
            .into_iter(),
            31,
            None,
        );
        let before = HippocampusPrefix::capture(&h);
        let word = "彩色积木小火车";
        let a = format!("{word}放在柜子里。");
        let b = format!("我拿走{word}。");
        h.ingest_stream([a.as_str(), a.as_str()]);
        assert!(!h.word_to_id.contains_key(word));
        h.ingest_stream([b.as_str()]);
        assert!(h.word_to_id.contains_key(word));
        assert_eq!(words(&h.lexicon, &a)[0], word);
        before.verify(&h).unwrap();
        let next = memory(["天气变暖了。"].into_iter(), 31, Some(&h));
        assert_eq!(next.word_to_id[word], h.word_to_id[word]);
        assert_eq!(words(&next.lexicon, &a)[0], word);
        assert!(next.rooms_with_word(word).is_empty());
    }

    #[test]
    fn equal_coverage_prefers_a_whole_and_can_reopen_it() {
        let mut lex = SelfMinedLexicon::default();
        for w in ["慢慢", "走开", "慢慢走开"] {
            lex.confirm_block(w);
        }
        assert_eq!(words(&lex, "慢慢走开"), ["慢慢走开"]);
        assert_eq!(lex.children("慢慢走开"), ["慢慢", "走开"]);
        assert_eq!(words(&lex, "慢慢，走开"), ["慢慢", "走开"]);
    }

    #[test]
    fn imported_basis_and_gated_growth_preserve_frozen_positions() {
        let mut engine = Dynamic3x6Engine::new(31);
        let map = Room::from([
            ("甲".to_owned(), [1., 0., 0.]),
            ("乙".to_owned(), [0., 1., 0.]),
        ]);
        let sid = engine.import_room(map.iter());
        let before = engine.snapshot_word_projections(sid);
        let anchors = [engine.word_id("甲").unwrap(), engine.word_id("乙").unwrap()];
        for (i, ratio) in [3, 0].into_iter().enumerate() {
            let (id, _) = engine.get_or_intern_word(&i.to_string());
            assert!(engine.admit_oov_word_into_space(id, &anchors, sid, ratio, 9));
            let v = engine.get_word_vec(id, sid).unwrap();
            assert_eq!(v.len(), 6 + i * 3);
            let projected = engine.spaces[sid as usize].project_local(v);
            assert!(norm3(sub3(projected, unit3([1., 1., 0.]))) < 1e-7);
            assert_eq!(engine.snapshot_word_projections(sid)[..2], before);
        }
    }
}
