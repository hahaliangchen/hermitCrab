use std::collections::BTreeMap;

use crate::school_grade1::{Atom3DCell, Grade1StudentBrain, TextbookMemoryOrgan1};
use crate::school_grade3::Grade123Bundle;

fn cell_bits(cell: &Atom3DCell) -> Vec<u64> {
    [
        cell.w_l,
        cell.w_m,
        cell.w_r,
        cell.w_prev,
        cell.w_cross,
        cell.w_t,
        cell.w_o,
        cell.w_head,
    ]
    .into_iter()
    .flatten()
    .flatten()
    .chain(cell.bias)
    .chain(cell.b_head)
    .map(f64::to_bits)
    .chain([cell.frozen.into(), cell.has_prev_3d.into()])
    .collect()
}

#[derive(Default)]
pub(super) struct FreezeAudit {
    floors: BTreeMap<usize, Vec<u64>>,
    cells: BTreeMap<(usize, usize), Vec<u64>>,
    rooms: BTreeMap<&'static str, Vec<u64>>,
}

fn floor_bits(brain: &Grade1StudentBrain, i: usize) -> Vec<u64> {
    let floor = &brain.layers[i];
    [
        floor.layer.into(),
        floor.frozen.into(),
        floor.has_prev_3d.into(),
        floor.cells.len() as u64,
        floor.parent_idx.map_or(0, |idx| idx as u64 + 1),
        floor.cross_peer.map_or(0, |idx| idx as u64 + 1),
    ]
    .into_iter()
    .chain(floor.name.bytes().map(u64::from))
    .chain(floor.cells.iter().flat_map(cell_bits))
    .collect()
}

fn fingerprint(bits: &[u64]) -> u64 {
    bits.iter()
        .flat_map(|value| value.to_le_bytes())
        .fold(0xcbf29ce484222325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

impl FreezeAudit {
    pub(super) fn record_frozen_cells(&mut self, brain: &Grade1StudentBrain, i: usize) {
        for (j, cell) in brain.layers[i]
            .cells
            .iter()
            .enumerate()
            .filter(|(_, cell)| cell.frozen)
        {
            self.cells.entry((i, j)).or_insert_with(|| cell_bits(cell));
        }
    }

    pub(super) fn record_floor(&mut self, brain: &Grade1StudentBrain, i: usize) {
        assert!(brain.layers[i].frozen);
        self.floors.entry(i).or_insert_with(|| floor_bits(brain, i));
        self.record_frozen_cells(brain, i);
    }

    pub(super) fn record_rooms(&mut self, rooms: &[(&'static str, Vec<u64>)]) {
        for (name, bits) in rooms {
            self.rooms.entry(name).or_insert_with(|| bits.clone());
        }
    }

    pub(super) fn verify(
        &self,
        brain: &Grade1StudentBrain,
        rooms: &[(&str, Vec<u64>)],
    ) -> Result<(), &'static str> {
        let mut max = 0;
        let mut compare = |name: String, before: &[u64], after: &[u64]| {
            let distance = if before.len() != after.len() {
                64
            } else {
                before
                    .iter()
                    .zip(after)
                    .map(|(a, b)| (a ^ b).count_ones())
                    .max()
                    .unwrap_or(0)
            };
            max = max.max(distance);
            println!(
                "  {name}: {:016x} -> {:016x}, max flipped bits/word={distance}",
                fingerprint(before),
                fingerprint(after)
            );
        };
        for (&i, before) in &self.floors {
            let floor = &brain.layers[i];
            compare(
                format!("floor {} {} {}", i + 1, floor.name, floor.shape_tag()),
                before,
                &floor_bits(brain, i),
            );
        }
        for (&(i, j), before) in &self.cells {
            compare(
                format!("floor {} cell {}", i + 1, j + 1),
                before,
                &cell_bits(&brain.layers[i].cells[j]),
            );
        }
        for (name, now) in rooms {
            let before = self.rooms.get(name).ok_or("missing room snapshot")?;
            compare(format!("SO(3) {name}"), before, now);
        }
        let cell_count: usize = brain.layers.iter().map(|l| l.cells.len()).sum();
        println!(
            "Max Frozen Bit Drift (floors/cells/SO(3)): {:.10}",
            max as f64
        );
        if max != 0
            || self.floors.len() != brain.layers.len()
            || self.cells.len() != cell_count
            || self.rooms.len() != rooms.len()
        {
            return Err("frozen parameter drift or incomplete snapshot");
        }
        Ok(())
    }
}

fn room_bits(omega: [f64; 3], v0: [f64; 3], frozen: bool) -> Vec<u64> {
    omega
        .into_iter()
        .chain(v0)
        .map(f64::to_bits)
        .chain([frozen.into()])
        .collect()
}

pub(super) fn inherited_rooms(graduate: &Grade123Bundle) -> Vec<(&'static str, Vec<u64>)> {
    let brain = graduate.brain();
    let mut rooms: Vec<_> = [
        ("NumberLine", &brain.number_line),
        ("Clock", &brain.clock_room),
    ]
    .into_iter()
    .map(|(n, r)| {
        assert!(r.frozen);
        (n, room_bits(r.omega, r.v0, r.frozen))
    })
    .collect();
    let dec = graduate.decimal();
    let frac = &graduate.frac_so3;
    assert!(dec.frozen && frac.frozen);
    rooms.push(("Decimal", room_bits(dec.omega, dec.v0, dec.frozen)));
    let mut cake = room_bits([0.0; 3], frac.v0, frac.frozen);
    for (&d, omega) in frac.omegas.iter().collect::<BTreeMap<_, _>>() {
        cake.push(d as u64);
        cake.extend(omega.map(f64::to_bits));
    }
    rooms.push(("CakeFraction", cake));
    rooms
}

/// The inverted index can grow, but the old room vectors, text, ids and posting prefixes may not change.
pub(crate) struct MemoryPrefix(TextbookMemoryOrgan1);

impl MemoryPrefix {
    pub(crate) fn capture(memory: &TextbookMemoryOrgan1) -> Self {
        Self(memory.clone())
    }

    pub(crate) fn verify(&self, after: &TextbookMemoryOrgan1) -> Result<(), &'static str> {
        Self::verify_unchanged(&self.0, after)
    }

    pub(super) fn verify_unchanged(
        before: &TextbookMemoryOrgan1,
        after: &TextbookMemoryOrgan1,
    ) -> Result<(), &'static str> {
        let same =
            after.id_to_word.starts_with(&before.id_to_word)
                && before
                    .word_to_id
                    .iter()
                    .all(|(w, id)| after.word_to_id.get(w) == Some(id))
                && after.rooms.len() >= before.rooms.len()
                && before.rooms.iter().zip(&after.rooms).all(|(a, b)| {
                    a.text == b.text && a.e1.map(f64::to_bits) == b.e1.map(f64::to_bits)
                })
                && after.postings.len() >= before.postings.len()
                && before.postings.iter().zip(&after.postings).all(|(a, b)| {
                    let prefix_ok = b.len() >= a.len()
                        && a.iter().zip(b).all(|((i, v), (j, w))| {
                            i == j && v.map(f64::to_bits) == w.map(f64::to_bits)
                        });
                    prefix_ok
                        && b[a.len()..]
                            .iter()
                            .all(|(i, _)| *i as usize >= before.rooms.len())
                });
        if !same {
            return Err("pre-existing memory room or posting changed");
        }
        println!(
            "[Organ 1] {} inherited rooms and their posting prefixes are bit-identical",
            before.rooms.len()
        );
        Ok(())
    }
}

#[cfg(test)]
mod mining_tests {
    use super::*;

    #[test]
    fn inherited_memory_audit_distinguishes_signed_zero() {
        let mut memory = TextbookMemoryOrgan1::new(6);
        memory.store_lesson_line("甲乙丙丁戊");
        memory.rooms[0].e1[0] = 0.0;
        let mut changed = memory.clone();
        assert!(MemoryPrefix::verify_unchanged(&memory, &changed).is_ok());
        changed.rooms[0].e1[0] = -0.0;
        assert!(MemoryPrefix::verify_unchanged(&memory, &changed).is_err());
    }
}
