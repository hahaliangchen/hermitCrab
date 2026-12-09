//! Grade-four geometric engines. Decimal places borrow the frozen grade-two generator.
use crate::math3d::{dot3, mat3x3_mul_vec3};
use crate::school_grade1::{add3, cayley_so3, cayley_so3_derivs, mat3t_mul_vec3, scale3, sub3};
use crate::school_grade2::DecimalSO3;

const TURN: usize = 360;
const QUARTER: usize = 90;
const HALF: usize = 180;
const ZERO_RAY: [f64; 3] = [1.0, 0.0, 0.0];
const LANDMARKS: [(usize, [f64; 3]); 3] = [
    (QUARTER, [0.0, 1.0, 0.0]),
    (HALF, [-1.0, 0.0, 0.0]),
    (TURN, ZERO_RAY),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AngleKind {
    Acute,
    Right,
    Obtuse,
    Straight,
    Full,
}

#[derive(Clone)]
pub(super) struct AngleSO3 {
    // Optimize in period-scaled coordinates to condition the 360-step chain.
    parameter: [f64; 3],
    pub(super) frozen: bool,
}

impl AngleSO3 {
    pub(super) fn new() -> Self {
        Self {
            parameter: [0.07, -0.09, 2.6],
            frozen: false,
        }
    }

    fn omega(&self) -> [f64; 3] {
        scale3(self.parameter, 1.0 / TURN as f64)
    }

    fn loss_gradient(&self, steps: usize, target: [f64; 3]) -> (f64, [f64; 3]) {
        let r = cayley_so3(self.omega());
        let dr = cayley_so3_derivs(self.omega());
        let mut v = ZERO_RAY;
        let mut jac = [[0.0; 3]; 3];
        for _ in 0..steps {
            for (d, dr) in jac.iter_mut().zip(dr.iter()) {
                *d = add3(
                    mat3x3_mul_vec3(&r, *d),
                    scale3(mat3x3_mul_vec3(dr, v), 1.0 / TURN as f64),
                );
            }
            v = mat3x3_mul_vec3(&r, v);
        }
        let residual = sub3(v, target);
        (
            0.5 * dot3(residual, residual),
            jac.map(|d| dot3(residual, d)),
        )
    }

    pub(super) fn check_gradient() -> f64 {
        let mut room = Self::new();
        let mut max: f64 = 0.0;
        let eps = 1e-5;
        for (steps, goal) in LANDMARKS {
            let (_, analytic) = room.loss_gradient(steps, goal);
            for (i, derivative) in analytic.into_iter().enumerate() {
                let base = room.parameter[i];
                room.parameter[i] = base + eps;
                let plus = room.loss_gradient(steps, goal).0;
                room.parameter[i] = base - eps;
                let minus = room.loss_gradient(steps, goal).0;
                room.parameter[i] = base;
                let err = (derivative - (plus - minus) / (2.0 * eps)).abs();
                max = max.max(if err.is_finite() { err } else { f64::INFINITY });
            }
        }
        max
    }

    pub(super) fn learn(&mut self) {
        if self.frozen {
            return;
        }
        for step in 0..600 {
            let lr = 0.18 * (1.0 - 0.92 * step as f64 / 600.0);
            for (steps, goal) in LANDMARKS {
                let (_, gradient) = self.loss_gradient(steps, goal);
                self.parameter = sub3(self.parameter, scale3(gradient, lr));
            }
        }
        self.frozen = true;
    }

    fn ray(&self, steps: usize) -> [f64; 3] {
        let r = cayley_so3(self.omega());
        (0..steps).fold(ZERO_RAY, |v, _| mat3x3_mul_vec3(&r, v))
    }

    pub(super) fn step_degrees(&self) -> f64 {
        dot3(ZERO_RAY, self.ray(1)).acos().to_degrees()
    }

    pub(super) fn classify(&self, steps: usize) -> Option<AngleKind> {
        if steps == 0 || steps > TURN {
            return None;
        }
        let v = self.ray(steps);
        let cosine = dot3(ZERO_RAY, v);
        // A fraction of the distance to the adjacent tick defines ray equality.
        let tick = sub3(ZERO_RAY, self.ray(1));
        let tolerance = dot3(tick, tick) * 0.25;
        for (ray, kind) in [
            (ZERO_RAY, AngleKind::Full),
            (LANDMARKS[1].1, AngleKind::Straight),
            (LANDMARKS[0].1, AngleKind::Right),
        ] {
            let delta = sub3(ray, v);
            if dot3(delta, delta) < tolerance {
                return Some(kind);
            }
        }
        if dot3(v, LANDMARKS[0].1) < 0.0 {
            return None;
        } // Reflex angles are outside this lesson.
        Some(if cosine > 0.0 {
            AngleKind::Acute
        } else {
            AngleKind::Obtuse
        })
    }

    pub(super) fn third_angle(&self, a: usize, b: usize) -> Option<usize> {
        if !(1..HALF).contains(&a) || !(1..HALF).contains(&b) {
            return None;
        }
        let r = cayley_so3(self.omega());
        let mut v = LANDMARKS[1].1;
        for count in [a, b] {
            for _ in 0..count {
                v = mat3t_mul_vec3(&r, v);
            }
        }
        let mut best = (0, f64::NEG_INFINITY);
        let mut candidate = ZERO_RAY;
        for i in 0..=HALF {
            let score = dot3(candidate, v);
            if score > best.1 {
                best = (i, score);
            }
            candidate = mat3x3_mul_vec3(&r, candidate);
        }
        (best.0 > 0 && best.0 < HALF && best.1 > 0.999_99).then_some(best.0)
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        self.parameter
            .into_iter()
            .map(f64::to_bits)
            .chain([self.frozen.into()])
            .collect()
    }
}

const PLACES: usize = 6;
const FRACTIONAL: usize = 2;
#[derive(Clone, Copy)]
pub(super) struct Abacus([[f64; 3]; PLACES]); // least significant first

type MathResult<T> = Result<T, &'static str>;

pub(super) struct FixedPointDecimalSO3<'a> {
    source: &'a DecimalSO3,
    rotation: [[f64; 3]; 3],
}

impl<'a> FixedPointDecimalSO3<'a> {
    pub(super) fn new(source: &'a DecimalSO3) -> Self {
        assert!(source.frozen);
        Self {
            source,
            rotation: source.step_matrix(),
        }
    }

    fn zero(&self) -> Abacus {
        Abacus([self.source.v0; PLACES])
    }

    pub(super) fn parse(&self, text: &str) -> MathResult<Abacus> {
        let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
        if whole.is_empty()
            || whole.len() > PLACES - FRACTIONAL
            || fraction.len() > FRACTIONAL
            || (text.contains('.') && fraction.is_empty())
        {
            return Err(
                "expected nonnegative decimal with up to four integer and two fractional digits",
            );
        }
        let mut pv = self.zero();
        for (slot, c) in pv.0[FRACTIONAL..].iter_mut().zip(whole.chars().rev()) {
            *slot = self
                .source
                .encode_digit(c.to_digit(10).ok_or("invalid digit")? as usize);
        }
        for (slot, c) in pv.0[..FRACTIONAL].iter_mut().rev().zip(fraction.chars()) {
            *slot = self
                .source
                .encode_digit(c.to_digit(10).ok_or("invalid digit")? as usize);
        }
        Ok(pv)
    }

    pub(super) fn render(&self, pv: Abacus) -> String {
        let mut digits: String =
            pv.0.iter()
                .rev()
                .map(|v| char::from_digit(self.source.decode_digit(*v) as u32, 10).expect("digit"))
                .collect();
        digits.insert(PLACES - FRACTIONAL, '.');
        let readable = digits.trim_start_matches('0');
        if readable.starts_with('.') {
            format!("0{readable}")
        } else {
            readable.to_owned()
        }
    }

    fn is_zero(&self, v: [f64; 3]) -> bool {
        dot3(v, self.source.v0) > 0.99
    }

    fn rotate_place(&self, pv: &mut Abacus, start: usize, inverse: bool) -> MathResult<()> {
        for ring in &mut pv.0[start..] {
            let mut propagate = self.is_zero(*ring);
            if inverse {
                *ring = mat3t_mul_vec3(&self.rotation, *ring);
            } else {
                *ring = mat3x3_mul_vec3(&self.rotation, *ring);
                propagate = self.is_zero(*ring);
            }
            if self.is_zero(*ring) {
                *ring = self.source.v0;
            }
            if !propagate {
                return Ok(());
            }
        }
        Err(if inverse {
            "negative answer outside unsigned abacus"
        } else {
            "abacus overflow"
        })
    }

    fn combine(&self, mut a: Abacus, b: Abacus, inverse: bool) -> MathResult<Abacus> {
        for (place, v) in b.0.into_iter().enumerate() {
            for _ in 0..self.source.decode_digit(v) {
                self.rotate_place(&mut a, place, inverse)?;
            }
        }
        Ok(a)
    }

    pub(super) fn add(&self, a: Abacus, b: Abacus) -> MathResult<Abacus> {
        self.combine(a, b, false)
    }
    pub(super) fn sub(&self, a: Abacus, b: Abacus) -> MathResult<Abacus> {
        self.combine(a, b, true)
    }

    pub(super) fn mul(&self, a: Abacus, b: Abacus) -> MathResult<Abacus> {
        // Either operand can be the integer repeat count. No scaled-integer arithmetic.
        let whole = |p: Abacus| p.0[..FRACTIONAL].iter().all(|&v| self.is_zero(v));
        let (a, b) = if whole(b) {
            (a, b)
        } else if whole(a) {
            (b, a)
        } else {
            return Err("multiplication requires one integer operand");
        };
        let mut result = self.zero();
        // Horner over the integer rings: shift the accumulator one place, then add digit-many copies.
        for v in b.0[FRACTIONAL..].iter().rev() {
            if !self.is_zero(result.0[PLACES - 1]) {
                return Err("abacus overflow");
            }
            result.0.rotate_right(1);
            result.0[0] = self.source.v0;
            for _ in 0..self.source.decode_digit(*v) {
                result = self.add(result, a)?;
            }
        }
        Ok(result)
    }

    pub(super) fn exact_div(&self, mut a: Abacus, b: Abacus) -> MathResult<Abacus> {
        if b.0.iter().all(|&v| self.is_zero(v)) {
            return Err("division by zero");
        }
        let mut q = self.zero();
        loop {
            if a.0.iter().all(|&v| self.is_zero(v)) {
                return Ok(q);
            }
            a = self
                .sub(a, b)
                .map_err(|_| "noninteger quotient outside this lesson")?;
            self.rotate_place(&mut q, FRACTIONAL, false)?;
        }
    }
}
