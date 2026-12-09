//! Proper rotations inferred from paired directions; reused for room alignment and sensor transitions.
use crate::math3d::{
    cross3, dot3, mat3x3_mul_mat3x3, mat3x3_mul_vec3, mat3x3_transpose, norm3, unit3,
};
use crate::school_grade1::{cayley_so3, cayley_so3_derivs, scale3, sub3};

pub(super) type Vec3 = [f64; 3];
pub(super) type Mat3 = [[f64; 3]; 3];
pub(super) type Pair = (Vec3, Vec3);
const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn frame(a: Vec3, b: Vec3) -> Mat3 {
    let x = unit3(a);
    let z = unit3(cross3(x, b));
    let y = cross3(z, x);
    mat3x3_transpose(&[x, y, z])
}

fn loss_gradient(base: &Mat3, omega: Vec3, pairs: &[Pair]) -> (f64, Vec3) {
    let rotation = cayley_so3(omega);
    let derivatives = cayley_so3_derivs(omega);
    let mut loss = 0.0;
    let mut grad = [0.0; 3];
    for &(source, destination) in pairs {
        let x = mat3x3_mul_vec3(base, source);
        let e = sub3(mat3x3_mul_vec3(&rotation, x), destination);
        loss += 0.5 * dot3(e, e);
        for (value, derivative) in grad.iter_mut().zip(&derivatives) {
            *value += dot3(e, mat3x3_mul_vec3(derivative, x));
        }
    }
    let gain = 1.0 / pairs.len() as f64;
    (gain * loss, scale3(grad, gain))
}

pub(super) struct RotationFit {
    pub matrix: Mat3,
    pub rms: f64,
    pub worst: f64,
}

impl RotationFit {
    pub fn fit(pairs: &[Pair]) -> Option<Self> {
        if pairs
            .iter()
            .flat_map(|&(a, b)| [a, b])
            .any(|v| !norm3(v).is_finite() || norm3(v) < 1e-8)
        {
            return None;
        }
        let pairs: Vec<_> = pairs.iter().map(|&(a, b)| (unit3(a), unit3(b))).collect();
        // A single axis cannot determine the twist. Find a well-conditioned pair
        // in both rooms, then fit all anchors around its proper frame alignment.
        let (i, j, _) = (0..pairs.len())
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| {
                let rank = norm3(cross3(pairs[i].0, pairs[j].0))
                    .min(norm3(cross3(pairs[i].1, pairs[j].1)));
                (i, j, rank)
            })
            .filter(|&(_, _, q)| q > 0.1)
            .max_by(|a, b| a.2.total_cmp(&b.2))?;
        let base = mat3x3_mul_mat3x3(
            &frame(pairs[i].1, pairs[j].1),
            &mat3x3_transpose(&frame(pairs[i].0, pairs[j].0)),
        );
        let mut omega = [0.0; 3];
        for _ in 0..96 {
            let (loss, grad) = loss_gradient(&base, omega, &pairs);
            if norm3(grad) < 1e-11 {
                break;
            }
            let improved = [0.25, 0.125, 0.0625, 0.03125]
                .into_iter()
                .map(|rate| sub3(omega, scale3(grad, rate)))
                .find(|&next| loss_gradient(&base, next, &pairs).0 < loss);
            let Some(next) = improved else {
                break;
            };
            omega = next;
        }
        let matrix = mat3x3_mul_mat3x3(&cayley_so3(omega), &base);
        let worst = pairs
            .iter()
            .map(|&(a, b)| norm3(sub3(mat3x3_mul_vec3(&matrix, a), b)))
            .fold(0.0, f64::max);
        Some(Self {
            matrix,
            rms: (2.0 * loss_gradient(&base, omega, &pairs).0).sqrt(),
            worst,
        })
    }
}

pub(super) fn orthogonality(matrix: &Mat3) -> f64 {
    let gram = mat3x3_mul_mat3x3(&mat3x3_transpose(matrix), matrix);
    gram.into_iter()
        .flatten()
        .zip(IDENTITY.into_iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .chain([(dot3(matrix[0], cross3(matrix[1], matrix[2])) - 1.0).abs()])
        .fold(0.0, f64::max)
}

fn check(base: Mat3, pairs: &[Pair], omega: Vec3) -> f64 {
    let (_, grad) = loss_gradient(&base, omega, pairs);
    grad.into_iter()
        .enumerate()
        .map(|(i, analytic)| {
            let mut p = omega;
            p[i] += 1e-6;
            let mut m = omega;
            m[i] -= 1e-6;
            let err = ((loss_gradient(&base, p, pairs).0 - loss_gradient(&base, m, pairs).0)
                / 2e-6
                - analytic)
                .abs();
            if err.is_finite() {
                err
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

pub(super) fn check_bridge_gradient() -> f64 {
    check(
        cayley_so3([0.2, 0.1, -0.4]),
        &[
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ],
        [0.13, -0.19, 0.31],
    )
}

pub(super) fn check_state_gradient(pairs: &[Pair]) -> f64 {
    check(IDENTITY, pairs, [0.17, -0.15, 0.2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_anchors_recover_proper_rotation_and_refuse_rank_one() {
        let expected = cayley_so3([0.7, -0.35, 0.2]);
        let pairs = IDENTITY.map(|a| (a, mat3x3_mul_vec3(&expected, a)));
        assert!(RotationFit::fit(&pairs[..1]).is_none());
        let fit = RotationFit::fit(&pairs).unwrap();
        assert!(fit.worst < 1e-12);
        assert!(orthogonality(&fit.matrix) < 1e-12);
        assert!(check_bridge_gradient() < 1e-7);
    }
}
