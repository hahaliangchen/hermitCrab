//! Two-sided, corpus-only outer-interface fits. The inverted index nominates pairs;
//! the cosine is evaluated in each side's independently normalized space.
use std::collections::HashMap;

const TOP: usize = 16;
pub(super) const FIT: f64 = 0.30;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum Slot {
    Edge,
    One(char),
    Two(char, char),
}

impl std::fmt::Display for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Edge => write!(f, "#"),
            Self::One(a) => write!(f, "{a}"),
            Self::Two(a, b) => write!(f, "{a}{b}"),
        }
    }
}

pub(super) type Counts = [HashMap<Slot, usize>; 2];
type Feature = (Slot, f64);

pub(super) fn observe(counts: &mut Counts, chars: &[char], start: usize, end: usize) {
    for (side, slice) in [(0, &chars[..start]), (1, &chars[end..])] {
        let (near, far) = if side == 0 {
            let mut it = slice.iter().rev();
            (it.next(), it.next())
        } else {
            let mut it = slice.iter();
            (it.next(), it.next())
        };
        *counts[side]
            .entry(near.map_or(Slot::Edge, |&c| Slot::One(c)))
            .or_default() += 1;
        if let (Some(&near), Some(&far)) = (near, far) {
            let slot = if side == 0 {
                Slot::Two(far, near)
            } else {
                Slot::Two(near, far)
            };
            *counts[side].entry(slot).or_default() += 1;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Peer {
    pub id: usize,
    pub fit: f64,
    pub slots: [Option<(usize, Slot)>; 3],
}

pub(super) struct Fits {
    pub peers: Vec<Vec<Peer>>,
    pub nominations: usize,
}

fn disjoint_surfaces(a: &str, b: &str) -> bool {
    !a.contains(b) && !b.contains(a)
}

/// The two witnesses must not be a single word and one of its nested fragments.
pub(super) fn witnesses(row: &[Peer], words: &[&str]) -> Option<(Peer, Peer)> {
    row.iter().enumerate().find_map(|(i, &a)| {
        row[i + 1..]
            .iter()
            .copied()
            .find(|b| disjoint_surfaces(words[a.id], words[b.id]))
            .map(|b| (a, b))
    })
}

fn cosine(a: &[Feature], b: &[Feature]) -> f64 {
    a.iter()
        .filter_map(|&(slot, x)| {
            let i = b.binary_search_by_key(&slot, |&(key, _)| key).ok()?;
            Some(x * b[i].1)
        })
        .sum::<f64>()
        .clamp(0.0, 1.0)
}

pub(super) fn fit(left: f64, right: f64) -> f64 {
    (left.max(0.0) * right.max(0.0)).sqrt()
}

pub(super) fn build(words: &[&str], counts: &[Counts]) -> Fits {
    let n = words.len();
    assert_eq!(n, counts.len());
    let mut df: [HashMap<Slot, usize>; 2] = std::array::from_fn(|_| HashMap::new());
    for row in counts {
        for side in 0..2 {
            for &slot in row[side].keys() {
                *df[side].entry(slot).or_default() += 1;
            }
        }
    }
    let idf = |side: usize, slot: Slot| ((n + 1) as f64 / (df[side][&slot] + 1) as f64).ln();
    let profiles: Vec<[Vec<Feature>; 2]> = counts
        .iter()
        .map(|row| {
            std::array::from_fn(|side| {
                let mut features = row[side]
                    .iter()
                    .filter_map(|(&slot, &tf)| {
                        let weight = (tf as f64).ln_1p() * idf(side, slot);
                        (weight > 0.0).then_some((slot, weight))
                    })
                    .collect::<Vec<_>>();
                features.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                features.truncate(TOP);
                features.sort_unstable_by_key(|x| x.0);
                let norm = features.iter().map(|x| x.1 * x.1).sum::<f64>().sqrt();
                for x in &mut features {
                    x.1 /= norm;
                }
                features
            })
        })
        .collect();
    let mut index: [HashMap<Slot, Vec<usize>>; 2] = std::array::from_fn(|_| HashMap::new());
    // Allow a shared posting in tiny corpora, but still exclude ubiquitous slots there.
    let ceiling = (n / 20).max(3).min(n.saturating_sub(1));
    for (id, row) in profiles.iter().enumerate() {
        for side in 0..2 {
            for &(slot, _) in &row[side] {
                let support = df[side][&slot];
                if slot != Slot::Edge && (2..=ceiling).contains(&support) {
                    index[side].entry(slot).or_default().push(id);
                }
            }
        }
    }
    let mut pairs = vec![Vec::new(); n];
    let mut nominations = 0;
    let mut shared = vec![[0u8; 2]; n];
    let mut touched = Vec::new();
    for (a, row) in profiles.iter().enumerate() {
        for side in 0..2 {
            for &(slot, _) in &row[side] {
                if let Some(posting) = index[side].get(&slot) {
                    let start = posting.partition_point(|&b| b <= a);
                    for &b in &posting[start..] {
                        if shared[b] == [0; 2] {
                            touched.push(b);
                        }
                        shared[b][side] += 1;
                    }
                }
            }
        }
        for b in touched.drain(..) {
            let count = std::mem::take(&mut shared[b]);
            if count.contains(&0) || !disjoint_surfaces(words[a], words[b]) {
                continue;
            }
            nominations += 1;
            let score = fit(
                cosine(&row[0], &profiles[b][0]),
                cosine(&row[1], &profiles[b][1]),
            );
            if score < FIT {
                continue;
            }
            let mut evidence = Vec::new();
            for side in 0..2 {
                for &(slot, _) in &row[side] {
                    if index[side]
                        .get(&slot)
                        .is_some_and(|ids| ids.binary_search(&b).is_ok())
                    {
                        evidence.push((df[side][&slot], side, slot));
                    }
                }
            }
            evidence.sort_unstable();
            let best = |side| {
                evidence
                    .iter()
                    .find(|x| x.1 == side)
                    .map(|&(_, side, slot)| (side, slot))
            };
            let first = [best(0), best(1)];
            let third = evidence
                .iter()
                .map(|&(_, side, slot)| (side, slot))
                .find(|&entry| !first.contains(&Some(entry)));
            let slots = [first[0], first[1], third];
            pairs[a].push(Peer {
                id: b,
                fit: score,
                slots,
            });
            pairs[b].push(Peer {
                id: a,
                fit: score,
                slots,
            });
        }
    }
    for row in &mut pairs {
        row.sort_unstable_by(|a, b| b.fit.total_cmp(&a.fit).then(a.id.cmp(&b.id)));
    }
    Fits {
        peers: pairs,
        nominations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_need_two_sides_and_independent_non_nested_peers() {
        let words = ["甲乙", "丙丁", "戊己", "甲乙庚", "辛壬", "癸子"];
        let mut counts = vec![Counts::default(); words.len()];
        for (i, prefix, suffix) in [
            (0, "上下", "东西"),
            (1, "上下", "东西"),
            (2, "上下", "东西"),
            (3, "上下", "东西"),
            (4, "上下", "南北"),
            (5, "前后", "左右"),
        ] {
            let text = format!("{prefix}{}{suffix}", words[i]);
            let chars: Vec<_> = text.chars().collect();
            observe(&mut counts[i], &chars, 2, chars.len() - 2);
        }
        // Use extra unrelated candidates so that independently recurring slots are not hubs.
        let mut names = words.to_vec();
        for _ in 0..100 {
            names.push("");
            counts.push(Counts::default());
        }
        let matches = build(&names, &counts);
        assert_eq!(
            matches.peers[0].iter().map(|p| p.id).collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(witnesses(&matches.peers[0], &names).is_some());
        assert!(matches.peers[4].is_empty());
        assert_eq!(fit(1.0, 0.0).to_bits(), 0);
        assert!(matches.nominations < 15);
    }
}
