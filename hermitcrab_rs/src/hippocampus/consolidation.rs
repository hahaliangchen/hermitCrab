//! Derived memory. A shortcut has a conditional address and a reversible
//! change of basis. It cannot emit text or create a training observation.
use super::*;
use crate::math3d::{align_so3_single, mat3x3_mul_vec3, mat3x3_transpose, norm3};

type V = [f64; 3];
type Rotation = [[f64; 3]; 3];

// Posting coordinates are meaningful only in their original room. Use
// its right-handed basis, never add positions from unrelated rooms.
#[derive(Default)]
pub(crate) struct LocalIndex {
    words: BTreeMap<String, Vec<Occurrence>>,
}
struct Occurrence {
    left: Option<String>,
    right: Option<String>,
    position: V,
    peer: Option<usize>,
}
impl LocalIndex {
    pub(crate) fn build(h: &SlimHippocampus) -> Self {
        let mut result = Self::default();
        let mut slots = BTreeMap::new();
        let mut by_room = vec![BTreeMap::new(); h.rooms.len()];
        for p in h.postings.iter().flatten() {
            by_room[p.room_id as usize].insert(p.tok_pos as usize, p.vec3);
        }
        for (room, points) in h.rooms.iter().zip(by_room) {
            let [a, b, c] = room.e1;
            let [x, y, z] = room.e2;
            let basis = [
                room.e1,
                room.e2,
                [b * z - c * y, c * x - a * z, a * y - b * x],
            ];
            let sets = h.extract_relation_sets(&room.text);
            let ids: Vec<_> = points.keys().copied().collect();
            for (j, &pos) in ids.iter().enumerate() {
                let w = room.tokens[pos].as_str();
                let word = |&i: &usize| room.tokens[i].as_str().to_owned();
                let left = j.checked_sub(1).and_then(|i| ids.get(i)).map(word);
                let right = ids.get(j + 1).map(word);
                // Structural candidates remain provisional. Index by the
                // observed frame, never by a hand-assigned semantic class.
                let peer = sets
                    .iter()
                    .find(|s| s.slot_word == w && s.members.len() > 1)
                    .map(|s| {
                        let next = slots.len();
                        *slots.entry(s.frame_label.clone()).or_insert(next)
                    });
                result
                    .words
                    .entry(w.to_owned())
                    .or_default()
                    .push(Occurrence {
                        left,
                        right,
                        position: mat3x3_mul_vec3(&basis, points[&pos]),
                        peer,
                    });
            }
        }
        result
    }
    // Tied contexts without a unique position abstain. A repeated position
    // may still be shared, without averaging the underlying observations.
    pub(crate) fn lookup(&self, words: &[String], i: usize) -> Option<(V, Option<usize>)> {
        let bucket = self.words.get(&words[i])?;
        let left = i.checked_sub(1).and_then(|j| words.get(j));
        let right = words.get(i + 1);
        let mut best = 0;
        let mut value = None;
        for o in bucket {
            let hits = usize::from(left.is_some() && left == o.left.as_ref())
                + usize::from(right.is_some() && right == o.right.as_ref());
            if hits == 0 || hits < best {
                continue;
            }
            if hits > best {
                best = hits;
                value = Some((o.position, o.peer));
            } else if let Some((v, peer)) = value {
                if norm3(sub3(v, o.position)) > 1e-9 {
                    value = None
                } else if peer != o.peer {
                    value = Some((v, None))
                }
            }
        }
        value
    }
}

pub(crate) type Cues = Vec<(String, Option<isize>)>;
#[derive(Clone, Default)]
pub(crate) struct Shortcuts {
    routes: BTreeMap<usize, BTreeMap<Cues, Route>>,
}
#[derive(Clone)]
struct Route {
    bridge: Rotation,
    witnesses: [BTreeSet<String>; 2],
    failed: BTreeSet<String>,
}
impl Route {
    fn ready(&self) -> bool {
        self.failed.is_empty() && self.witnesses[0].len() >= 2 && !self.witnesses[1].is_empty()
    }
}

impl Shortcuts {
    pub(crate) fn conditions(&self) -> Vec<(usize, Cues)> {
        self.routes
            .iter()
            .flat_map(|(&d, r)| {
                r.iter()
                    .filter(|(_, v)| v.failed.is_empty())
                    .map(move |(c, _)| (d, c.clone()))
            })
            .collect()
    }
    pub(crate) fn veto(&mut self, d: usize, cues: &Cues, source: &str) {
        if let Some(r) = self.routes.get_mut(&d).and_then(|m| m.get_mut(cues)) {
            r.failed.insert(source.to_owned());
        }
    }
    // A verified route can protect its literal cues during the next lexicon
    // update. Never introduce a predicted answer or concatenate separate cues.
    pub(crate) fn verified_words(&self) -> BTreeSet<&str> {
        self.routes
            .values()
            .flat_map(|routes| routes.iter())
            .filter(|(_, route)| route.ready())
            .flat_map(|(cues, _)| cues.iter().map(|(w, _)| w.as_str()))
            .collect()
    }

    pub(crate) fn audit(&self, name: impl Fn(usize) -> String) {
        for (&d, routes) in &self.routes {
            for (cues, r) in routes {
                println!(
                    "海马体条件 {cues:?} 读出 {:?} 发现 {} 复核 {} 否决 {} 可复用 {}",
                    name(d),
                    r.witnesses[0].len(),
                    r.witnesses[1].len(),
                    r.failed.len(),
                    r.ready()
                );
            }
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.routes
            .values()
            .flat_map(|m| m.values())
            .filter(|r| r.ready())
            .count()
    }
    // The caller has checked the surface observation, both readout views
    // and the upstream gates. Retries of a source never cross partitions.
    pub(crate) fn observe(
        &mut self,
        d: usize,
        cues: &Cues,
        anchor: V,
        target: V,
        source: &str,
        check: bool,
        ok: bool,
    ) {
        if cues.is_empty() || norm3(anchor) < 0.99 || norm3(target) < 0.99 {
            return;
        }
        let r = self
            .routes
            .entry(d)
            .or_default()
            .entry(cues.clone())
            .or_insert_with(|| Route {
                bridge: align_so3_single(anchor, target),
                witnesses: Default::default(),
                failed: BTreeSet::new(),
            });
        if !ok || !closes(&r.bridge, anchor, target) {
            r.failed.insert(source.to_owned());
        } else if !r.witnesses[usize::from(!check)].contains(source) {
            r.witnesses[usize::from(check)].insert(source.to_owned());
        }
    }
    pub(crate) fn recognizes(&self, d: usize, at: usize, target: V, t: &[(String, V)]) -> bool {
        self.routes.get(&d).is_some_and(|rules| {
            rules.iter().any(|(cues, r)| {
                if !r.ready() {
                    return false;
                }
                let locate = |(word, delta): &(String, Option<isize>)| match delta {
                    Some(k) => at
                        .checked_add_signed(*k)
                        .and_then(|j| t.get(j))
                        .filter(|x| &x.0 == word),
                    None => t.iter().find(|x| &x.0 == word),
                };
                cues.iter().all(|c| locate(c).is_some())
                    && locate(&cues[0]).is_some_and(|x| closes(&r.bridge, x.1, target))
            })
        })
    }
}
fn closes(m: &Rotation, x: V, y: V) -> bool {
    norm3(sub3(mat3x3_mul_vec3(m, x), y)) < 1e-6
        && norm3(sub3(mat3x3_mul_vec3(&mat3x3_transpose(m), y), x)) < 1e-6
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn occurrence_uses_order_and_abstains_on_ambiguous_positions() {
        let mut index = LocalIndex::default();
        let observations = index.words.entry("x".into()).or_default();
        for (right, value, peer) in [("b", 1., 2), ("c", -1., 3), ("b", 1., 4)] {
            observations.push(Occurrence {
                left: Some("a".into()),
                right: Some(right.into()),
                position: [value, 0., 0.],
                peer: Some(peer),
            });
        }
        let lookup = |l: &str, r: &str| index.lookup(&[l, "x", r].map(str::to_owned), 1);
        assert_eq!(lookup("a", "b"), Some(([1., 0., 0.], None)));
        assert_eq!(lookup("a", "c"), Some(([-1., 0., 0.], Some(3))));
        assert_eq!(lookup("a", "d"), None);
        assert_eq!(lookup("b", "a"), None);
    }

    #[test]
    fn revocation_is_scoped_to_one_cue_and_one_snapshot() {
        let mut s = Shortcuts::default();
        let x = [1., 0., 0.];
        let y = [0., 1., 0.];
        for w in ["a", "b"] {
            let cue = vec![(w.to_owned(), None)];
            for source in ["1", "2", "3"] {
                s.observe(7, &cue, x, y, source, source == "3", true);
            }
        }
        let mut new = s.clone();
        new.veto(7, &vec![("a".to_owned(), None)], "counterexample");
        assert_eq!(s.count(), 2);
        assert_eq!(new.count(), 1);
        assert!(!new.recognizes(7, 0, y, &[("a".into(), x)]));
        assert!(new.recognizes(7, 0, y, &[("b".into(), x)]));
    }
    #[test]
    fn repeated_sources_cannot_consolidate_and_contradictions_reopen_one_route() {
        let mut book = Shortcuts::default();
        let key = vec![("x".into(), Some(-1))];
        let x = [1., 0., 0.];
        let y = [0., 1., 0.];
        let words = [("x".into(), x), ("y".into(), y)];
        for d in 0..2 {
            for (line, held) in [("a", false), ("b", false), ("a", true), ("b", true)] {
                book.observe(d, &key, x, y, line, held, true);
            }
            assert!(!book.recognizes(d, 1, y, &words));
            book.observe(d, &key, x, y, "c", true, true);
            assert!(book.recognizes(d, 1, y, &words));
            assert!(!book.recognizes(d, 0, y, &words));
            assert!(!book.recognizes(d, 1, x, &words));
        }
        book.observe(0, &key, x, y, "d", true, false);
        assert!(!book.recognizes(0, 1, y, &words));
        assert!(book.recognizes(1, 1, y, &words));
        assert_eq!(book.routes[&0][&key].witnesses[0].len(), 2);
    }
}
