//! Teacher-supervised rotations of observed patient states; action/entity embeddings stay separate.
use std::collections::BTreeMap;

use crate::math3d::{mat3x3_mul_vec3, norm3, unit3};
use crate::school_grade1::sub3;

use super::causal_rooms::MultiCausal3DRooms;
use super::room_rotation::{orthogonality, Mat3, Pair, RotationFit, Vec3};

pub(super) type Observation = (&'static str, &'static str, &'static str, Pair);
type Room = Option<usize>;

// Sensor observations, not verb mappings: coordinates are moisture, backward displacement,
// and condition. The SO(3) model rotates normalized measurements, not absolute magnitudes.
pub(super) const LESSONS: &[Observation] = &[
    (
        "日光",
        "晒干",
        "湿毛巾",
        ([0.75, 0.0, 1.0], [0.09, 0.0, 1.0]),
    ),
    ("晴天", "晒干", "水迹", ([1.0, 0.1, 0.8], [0.26, 0.1, 1.0])),
    (
        "窗边日光",
        "晒干",
        "棉被",
        ([0.55, -0.15, 1.0], [-0.04, -0.18, 1.0]),
    ),
    ("山泉", "打湿", "纸袋", ([0.08, 0.0, 1.0], [0.72, 0.0, 1.0])),
    (
        "浪花",
        "打湿",
        "鞋面",
        ([0.15, 0.14, 1.0], [0.82, 0.15, 1.0]),
    ),
    (
        "水滴",
        "打湿",
        "手帕",
        ([0.01, -0.18, 1.0], [0.65, -0.20, 1.0]),
    ),
    (
        "甲",
        "踹",
        "测试软垫",
        ([0.12, 0.0, 1.0], [0.12, 0.58, 0.84]),
    ),
    (
        "乙",
        "踹",
        "测试模型",
        ([0.0, 0.18, 1.0], [0.0, 0.75, 0.73]),
    ),
    (
        "丙",
        "踹",
        "测试挡板",
        ([-0.12, -0.11, 1.0], [-0.12, 0.48, 0.94]),
    ),
];

pub(super) struct PatientRooms {
    operators: BTreeMap<(Room, &'static str), Mat3>,
}

impl PatientRooms {
    pub(super) fn teach(
        directions: &MultiCausal3DRooms,
        lessons: &[Observation],
    ) -> Result<Self, String> {
        let mut groups = BTreeMap::<_, Vec<Pair>>::new();
        for &(a, verb, b, observation) in lessons {
            if a == b {
                return Err("state lesson has aliased roles".into());
            }
            groups
                .entry((directions.room_for_verb(verb), verb))
                .or_default()
                .push(observation);
        }
        let mut operators = BTreeMap::new();
        for (key, pairs) in groups {
            let fit = RotationFit::fit(&pairs)
                .ok_or_else(|| format!("insufficient state observations: {key:?}"))?;
            if orthogonality(&fit.matrix) > 1e-10 || fit.worst > 0.20 {
                return Err(format!(
                    "state rotation did not fit {key:?}: {:.3e}",
                    fit.worst
                ));
            }
            println!(
                "[Patient room] {key:?}, {} observations, rms={:.3e}",
                pairs.len(),
                fit.rms
            );
            operators.insert(key, fit.matrix);
        }
        Ok(Self { operators })
    }

    /// Inputs are already bound to roles. No direction score or identity is fabricated
    /// for out-of-vocabulary entities; this stage only predicts the bound patient's state.
    pub(super) fn apply(
        &self,
        directions: &MultiCausal3DRooms,
        a: &str,
        verb: &str,
        b: &str,
        states: (Vec3, Vec3),
    ) -> Option<(Vec3, Vec3)> {
        if a == b || !norm3(states.1).is_finite() || norm3(states.1) == 0.0 {
            return None;
        }
        let rotation = self
            .operators
            .get(&(directions.room_for_verb(verb), verb))?;
        Some((states.0, mat3x3_mul_vec3(rotation, states.1)))
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        let mut bits = vec![self.operators.len() as u64];
        for ((room, verb), rotation) in &self.operators {
            bits.extend([room.map_or(0, |i| i as u64 + 1), verb.len() as u64]);
            bits.extend(verb.bytes().map(u64::from));
            bits.extend(rotation.iter().flatten().map(|x| x.to_bits()));
        }
        bits
    }
}

pub(super) fn check_gradient() -> f64 {
    let examples = LESSONS[..3]
        .iter()
        .map(|row| (unit3(row.3 .0), unit3(row.3 .1)))
        .collect::<Vec<_>>();
    super::room_rotation::check_state_gradient(&examples)
}

pub(super) fn evaluate(
    rooms: &PatientRooms,
    directions: &MultiCausal3DRooms,
) -> Result<(usize, usize), String> {
    // Held-out role-bound events; the expected readings are not used to learn operators.
    let cases: &[(Observation, usize, f64)] = &[
        (
            ("我", "踹", "你", ([0.04, 0.08, 1.0], [0.04, 0.65, 0.82])),
            1,
            1.0,
        ),
        (
            (
                "太阳",
                "晒干",
                "露珠",
                ([0.85, 0.04, 1.0], [0.18, 0.04, 1.0]),
            ),
            0,
            -1.0,
        ),
        (
            (
                "雨水",
                "打湿",
                "衣服",
                ([0.06, -0.04, 1.0], [0.70, -0.04, 1.0]),
            ),
            0,
            1.0,
        ),
    ];
    let agent = [0.2, -0.0, 0.9];
    let mut hits = 0;
    for &((a, v, b, (before, gold)), axis, sign) in cases {
        if LESSONS
            .iter()
            .any(|&(x, y, z, _)| y == v && ((x == a && z == b) || (x == b && z == a)))
            || directions.saw(a, v, b)
            || directions.saw(b, v, a)
        {
            return Err(format!("patient holdout overlap: {a}/{v}/{b}"));
        }
        let x = unit3(before);
        let (unchanged, y) = rooms
            .apply(directions, a, v, b, (agent, x))
            .ok_or("missing state operator")?;
        let agent_same = unchanged.map(f64::to_bits) == agent.map(f64::to_bits);
        let error = norm3(sub3(y, unit3(gold)));
        let delta = y[axis] - x[axis];
        let hit = agent_same && sign * delta > 0.0 && error < 0.15;
        hits += usize::from(hit);
        println!("[Patient blind] {a}/{v}/{b}: agent bit-stable={agent_same}, patient Δ={delta:+.3}, directional error={error:.3e}, action score={:+.3}, bridged={}", directions.score(a,v,b), directions.bridge_used(a,v,b));
    }
    Ok((hits, cases.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_bound_patient_rotates_and_aliased_roles_are_rejected() {
        let directions = MultiCausal3DRooms::new();
        let states = PatientRooms::teach(&directions, LESSONS).unwrap();
        let agent = [1.0, -0.0, 0.0];
        let patient = [0.0, 0.0, 1.0];
        let (a, b) = states
            .apply(&directions, "甲", "打湿", "乙", (agent, patient))
            .unwrap();
        assert_eq!(a.map(f64::to_bits), agent.map(f64::to_bits));
        assert!(b[0] > patient[0]);
        assert!((norm3(b) - norm3(patient)).abs() < 1e-12);
        assert!(states
            .apply(&directions, "甲", "打湿", "甲", (agent, patient))
            .is_none());
        assert!(states
            .apply(&directions, "甲", "未知", "乙", (agent, patient))
            .is_none());
        assert!(check_gradient() < 1e-7);
    }
}
