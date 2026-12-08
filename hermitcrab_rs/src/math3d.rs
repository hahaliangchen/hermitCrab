//! Stack-allocated 3D / 6D / SO(3) / Spherical Bézier linear algebra (zero heap alloc per op!).

pub const GATE_EPS: f64 = 0.05;

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0; 3]
    }
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
pub fn norm6(a: [f64; 6]) -> f64 {
    dot6(a, a).sqrt()
}

#[inline]
pub fn unit6(a: [f64; 6]) -> [f64; 6] {
    let n = norm6(a);
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n, a[3] / n, a[4] / n, a[5] / n]
    } else {
        [0.0; 6]
    }
}

/// Bounded nonlinear transistor gate: g(r) = r / sqrt(r^2 + 0.05) in [0, 1).
#[inline]
pub fn nonlinear_gate(seg_norm: f64) -> f64 {
    if seg_norm <= 1e-12 {
        0.0
    } else {
        seg_norm / (seg_norm * seg_norm + GATE_EPS).sqrt()
    }
}

#[inline]
pub fn mat3x6_mul_vec6(m: &[[f64; 6]; 3], x: &[f64]) -> [f64; 3] {
    let mut y = [0.0; 3];
    for r in 0..3 {
        y[r] = m[r][0] * x[0]
            + m[r][1] * x[1]
            + m[r][2] * x[2]
            + m[r][3] * x[3]
            + m[r][4] * x[4]
            + m[r][5] * x[5];
    }
    y
}

#[inline]
pub fn mat6x3_mul_vec3(m: &[[f64; 3]; 6], y: [f64; 3]) -> [f64; 6] {
    let mut x = [0.0; 6];
    for r in 0..6 {
        x[r] = m[r][0] * y[0] + m[r][1] * y[1] + m[r][2] * y[2];
    }
    x
}

#[inline]
pub fn mat3x3_mul_vec3(m: &[[f64; 3]; 3], x: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * x[0] + m[0][1] * x[1] + m[0][2] * x[2],
        m[1][0] * x[0] + m[1][1] * x[1] + m[1][2] * x[2],
        m[2][0] * x[0] + m[2][1] * x[1] + m[2][2] * x[2],
    ]
}

#[inline]
pub fn mat3x3_mul_mat3x3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

#[inline]
pub fn mat3x3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Exact analytical 3x3 matrix inverse via cofactors.
pub fn inv3x3(a: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

/// Exact Moore-Penrose right pseudoinverse of full-row-rank 3x6 matrix: M^+ = M^T (M M^T)^{-1}.
pub fn pinv3x6(m: &[[f64; 6]; 3]) -> [[f64; 3]; 6] {
    let mut gram = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..6 {
                s += m[i][k] * m[j][k];
            }
            gram[i][j] = s;
        }
        gram[i][i] += 1e-10;
    }
    let g_inv = inv3x3(&gram).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let mut pinv = [[0.0; 3]; 6];
    for k in 0..6 {
        for j in 0..3 {
            pinv[k][j] = m[0][k] * g_inv[0][j] + m[1][k] * g_inv[1][j] + m[2][k] * g_inv[2][j];
        }
    }
    pinv
}

/// Exact Rodrigues SO(3) rotation aligning 3D unit vector u -> v.
pub fn align_so3_single(u_in: [f64; 3], v_in: [f64; 3]) -> [[f64; 3]; 3] {
    let u = unit3(u_in);
    let v = unit3(v_in);
    let d = dot3(u, v).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-8 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (axis, angle) = if d < -1.0 + 1e-8 {
        let ref_v = if u[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        (unit3(cross3(u, ref_v)), std::f64::consts::PI)
    } else {
        (unit3(cross3(u, v)), d.acos())
    };
    rodrigues_so3(axis, angle)
}

pub fn rodrigues_so3(axis_in: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let k = unit3(axis_in);
    if norm3(k) < 1e-10 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let c = angle.cos();
    let s = angle.sin();
    let omc = 1.0 - c;
    let (kx, ky, kz) = (k[0], k[1], k[2]);
    [
        [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
        [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
        [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
    ]
}

/// Deterministic fast SplitMix64 PRNG for zero-dependency reproducible orthogonal space init.
#[derive(Clone)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Box-Muller standard normal sample.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Random row-orthonormal 3x6 matrix via Gram-Schmidt (exact M M^T = I_3!).
    pub fn rand_orthonormal_3x6(&mut self) -> [[f64; 6]; 3] {
        let mut m = [[0.0; 6]; 3];
        for r in 0..3 {
            loop {
                let mut row = [0.0; 6];
                for c in 0..6 {
                    row[c] = self.next_normal();
                }
                for prev in 0..r {
                    let d = dot6(row, m[prev]);
                    for c in 0..6 {
                        row[c] -= d * m[prev][c];
                    }
                }
                let n = norm6(row);
                if n > 1e-4 {
                    for c in 0..6 {
                        m[r][c] = row[c] / n;
                    }
                    break;
                }
            }
        }
        m
    }

    /// Random orthonormal 3x3 matrix via Gram-Schmidt.
    pub fn rand_orthonormal_3x3(&mut self) -> [[f64; 3]; 3] {
        let mut m = [[0.0; 3]; 3];
        for r in 0..3 {
            loop {
                let mut row = [self.next_normal(), self.next_normal(), self.next_normal()];
                for prev in 0..r {
                    let d = dot3(row, m[prev]);
                    for c in 0..3 {
                        row[c] -= d * m[prev][c];
                    }
                }
                let n = norm3(row);
                if n > 1e-4 {
                    m[r] = [row[0] / n, row[1] / n, row[2] / n];
                    break;
                }
            }
        }
        m
    }
}
