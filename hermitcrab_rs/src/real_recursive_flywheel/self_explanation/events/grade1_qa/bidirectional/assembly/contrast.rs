//! Recheck the actual signed constraints of a temporary antipodal room.
//! Directed P rooms, incomplete observations and contradictory graphs are ineligible.
use super::*;
use crate::math3d::{dot6, mat3x6_mul_vec6, unit3};
use chunks::QkRoom3x6;

#[derive(Serialize)]
pub(super) struct Check {
    pub space: usize,
    pub before: f64,
    pub after: Option<f64>,
}

// Verify all ordered pairs, including self-pairs. Signs are inferred from
// observations, independently of the question, order of rows and answer.
fn constraints(room: &QkRoom3x6) -> Option<BTreeMap<&str, f64>> {
    let n = room.words.len();
    if room.neg_pairs.is_empty()
        || !room.soft_pairs.is_empty()
        || room.pairs.len() + room.neg_pairs.len() != n * n
    {
        return None;
    }
    let anchor = room.words.keys().next()?;
    let mut signs = BTreeMap::new();
    for word in room.words.keys() {
        let edge = (anchor.clone(), word.clone());
        let s = match (room.pairs.contains(&edge), room.neg_pairs.contains(&edge)) {
            (true, false) => 1.,
            (false, true) => -1.,
            _ => return None,
        };
        signs.insert(word.as_str(), s);
    }
    for (edges, sign) in [(&room.pairs, 1.), (&room.neg_pairs, -1.)] {
        for (a, b) in edges {
            if signs.get(a.as_str())? * signs.get(b.as_str())? != sign {
                return None;
            }
        }
    }
    Some(signs)
}

fn residual(room: &QkRoom3x6) -> Option<f64> {
    let mut worst: f64 = 0.;
    for (edges, sign) in [(&room.pairs, 1.), (&room.neg_pairs, -1.)] {
        for (a, b) in edges {
            let q = room.query_pos(a)?;
            let k = room.key_pos(b)?;
            for error in [
                norm3(sub3(q, scale3(k, sign))),
                (norm3(q) - 1.).abs(),
                (norm3(k) - 1.).abs(),
            ] {
                if !error.is_finite() {
                    return None;
                }
                worst = worst.max(error);
            }
        }
    }
    Some(worst)
}

pub(super) fn recheck(
    space: usize,
    room: &QkRoom3x6,
    checks: &mut Vec<Check>,
) -> Option<QkRoom3x6> {
    let signs = constraints(room)?;
    let before = residual(room)?;
    checks.push(Check {
        space,
        before,
        after: None,
    });
    // Same tolerance as fit_composite for a pure hard-constraint room.
    if before <= 1e-6 {
        return None;
    }
    let anchor = room.words.keys().next()?;
    let u = room.words[anchor];
    let k = room.key_pos(anchor)?;
    if norm3(k) < 1e-6 || (dot6(u, u) - 1.).abs() > 1e-6 {
        return None;
    }
    let axis = unit3(k);
    let mut temp = room.clone();
    // M' = M + (axis - M u) u^T / (u^T u). Minimum-norm correction
    // on this axis only. Orthogonal inputs are unchanged on each face.
    for m in [&mut temp.q, &mut temp.k] {
        let d = sub3(axis, mat3x6_mul_vec6(m, &u));
        for (row, delta) in m.iter_mut().zip(d) {
            for (cell, x) in row.iter_mut().zip(u) {
                *cell += delta * x / dot6(u, u);
            }
        }
    }
    // Only the polarity channel of this copy is rank one. Every lexical
    // occurrence, PS slot, directed P room and the original graph survive.
    for (w, v) in &mut temp.words {
        *v = u.map(|x| x * signs[w.as_str()]);
    }
    let after = residual(&temp)?;
    if after > 1e-6 || after >= before {
        return None;
    }
    checks.last_mut()?.after = Some(after);
    Some(temp)
}

#[test]
fn antipodal_projection_is_local_and_rejects_inconsistent_graphs() {
    let mut room = QkRoom3x6::new("test", 19);
    room.observe_conflict_branches(&["a".into(), "b".into()], &["c".into(), "d".into()]);
    let frozen = room.clone();
    let mut checks = vec![];
    let solved = recheck(0, &room, &mut checks).unwrap();
    assert!(residual(&solved).unwrap() < 1e-12);
    assert!(recheck(0, &solved, &mut checks).is_none());
    assert_eq!(room, frozen);
    let pair = ("c".to_string(), "d".to_string());
    room.pairs.remove(&pair);
    assert!(recheck(0, &room, &mut checks).is_none());
    room.neg_pairs.insert(pair);
    assert!(recheck(0, &room, &mut checks).is_none());
}
