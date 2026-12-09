//! Unsigned, exact grade-five place values on the frozen grade-two digit ring.
use std::cmp::Ordering;

use crate::math3d::{dot3, mat3x3_mul_vec3};
use crate::school_grade1::mat3t_mul_vec3;
use crate::school_grade2::DecimalSO3;

type MathResult<T> = Result<T, &'static str>;
type Ring = [f64; 3];

const WHOLE: usize = 32;
const FRACTION: usize = 24;
// Two full mantissas for multiplication; division also has room to shift its remainder.
const SLOTS: usize = 2 * (WHOLE + FRACTION) + 1;
const OVERFLOW: &str = "abacus overflow";
const NEGATIVE: &str = "negative answer outside unsigned abacus";

struct Rings {
    slots: [Ring; SLOTS], // least significant first
    len: usize,
}

pub(super) struct DecimalExt<'a> {
    turn: [[f64; 3]; 3],
    rays: [Ring; 10],
    _source: &'a DecimalSO3,
}

impl<'a> DecimalExt<'a> {
    pub(super) fn new(source: &'a DecimalSO3) -> Self {
        assert!(source.frozen, "grade five requires the frozen digit ring");
        Self {
            turn: source.step_matrix(),
            rays: std::array::from_fn(|d| source.encode_digit(d)),
            _source: source,
        }
    }

    fn zero(&self) -> Rings {
        Rings {
            slots: [self.rays[0]; SLOTS],
            len: 0,
        }
    }

    fn digit(&self, ring: Ring) -> usize {
        let mut best = (0, f64::NEG_INFINITY);
        for (i, &ray) in self.rays.iter().enumerate() {
            let score = dot3(ring, ray);
            if score > best.1 {
                best = (i, score);
            }
        }
        best.0
    }

    fn is_zero(&self, ring: Ring) -> bool {
        dot3(ring, self.rays[0]) > 0.99
    }

    fn trim(&self, rings: &mut Rings) {
        while rings.len > 0 && self.is_zero(rings.slots[rings.len - 1]) {
            rings.len -= 1;
        }
    }

    fn shift(&self, rings: &mut Rings, places: usize) -> MathResult<()> {
        if rings.len == 0 || places == 0 {
            return Ok(());
        }
        if rings.len + places > SLOTS {
            return Err(OVERFLOW);
        }
        rings.slots.copy_within(..rings.len, places);
        rings.slots[..places].fill(self.rays[0]);
        rings.len += places;
        Ok(())
    }

    fn push_digit(&self, rings: &mut Rings, ring: Ring) -> MathResult<()> {
        self.shift(rings, 1)?;
        rings.slots[0] = ring;
        rings.len = rings.len.max(usize::from(!self.is_zero(ring)));
        Ok(())
    }

    fn parse(&self, text: &str) -> MathResult<(Rings, usize)> {
        let text = text.trim();
        let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
        if (whole.is_empty() && fraction.is_empty())
            || (text.contains('.') && fraction.is_empty())
            || !whole
                .bytes()
                .chain(fraction.bytes())
                .all(|b| b.is_ascii_digit())
        {
            return Err("expected an unsigned decimal literal");
        }
        let whole = whole.trim_start_matches('0');
        let fraction = fraction.trim_end_matches('0');
        if whole.len() > WHOLE || fraction.len() > FRACTION {
            return Err(OVERFLOW);
        }
        let mut rings = self.zero();
        for (i, b) in whole.bytes().chain(fraction.bytes()).rev().enumerate() {
            rings.slots[i] = self.rays[usize::from(b - b'0')];
            rings.len += 1;
        }
        self.trim(&mut rings);
        Ok((rings, fraction.len()))
    }

    fn render(&self, rings: &Rings, scale: usize) -> MathResult<String> {
        if rings.len == 0 {
            return Ok("0".into());
        }
        let low = (0..scale.min(rings.len))
            .find(|&i| !self.is_zero(rings.slots[i]))
            .unwrap_or(scale);
        if rings.len.saturating_sub(scale) > WHOLE || scale - low > FRACTION {
            return Err(OVERFLOW);
        }
        let mut out = String::new();
        for i in (low..rings.len.max(scale + 1)).rev() {
            if i + 1 == scale {
                out.push('.');
            }
            out.push(b"0123456789"[self.digit(rings.slots[i])] as char);
        }
        Ok(out)
    }

    fn tick(&self, rings: &mut Rings, start: usize, inverse: bool) -> MathResult<()> {
        for i in start..SLOTS {
            let ring = rings.slots[i];
            let (next, propagate) = if inverse {
                (mat3t_mul_vec3(&self.turn, ring), self.is_zero(ring))
            } else {
                let next = mat3x3_mul_vec3(&self.turn, ring);
                (next, self.is_zero(next))
            };
            // Snap to the frozen ray at each tick; error cannot accumulate across operations.
            rings.slots[i] = self.rays[self.digit(next)];
            rings.len = rings.len.max(i + 1);
            if !propagate {
                return Ok(());
            }
        }
        Err(if inverse { NEGATIVE } else { OVERFLOW })
    }

    fn compare(&self, a: &Rings, b: &Rings) -> Ordering {
        a.len.cmp(&b.len).then_with(|| {
            (0..a.len)
                .rev()
                .map(|i| self.digit(a.slots[i]).cmp(&self.digit(b.slots[i])))
                .find(|&cmp| cmp != Ordering::Equal)
                .unwrap_or(Ordering::Equal)
        })
    }

    fn combine(&self, a: &mut Rings, b: &Rings, inverse: bool) -> MathResult<()> {
        if inverse && self.compare(a, b) == Ordering::Less {
            return Err(NEGATIVE);
        }
        for (place, &ring) in b.slots[..b.len].iter().enumerate() {
            for _ in 0..self.digit(ring) {
                self.tick(a, place, inverse)?;
            }
        }
        self.trim(a);
        Ok(())
    }

    fn aligned(&self, a: &str, b: &str) -> MathResult<(Rings, Rings, usize)> {
        let (mut a, a_scale) = self.parse(a)?;
        let (mut b, b_scale) = self.parse(b)?;
        let scale = a_scale.max(b_scale);
        self.shift(&mut a, scale - a_scale)?;
        self.shift(&mut b, scale - b_scale)?;
        Ok((a, b, scale))
    }

    pub(super) fn add(&self, a: &str, b: &str) -> MathResult<String> {
        let (mut a, b, scale) = self.aligned(a, b)?;
        self.combine(&mut a, &b, false)?;
        self.render(&a, scale)
    }

    pub(super) fn sub(&self, a: &str, b: &str) -> MathResult<String> {
        let (mut a, b, scale) = self.aligned(a, b)?;
        self.combine(&mut a, &b, true)?;
        self.render(&a, scale)
    }

    pub(super) fn mul(&self, a: &str, b: &str) -> MathResult<String> {
        let (a, a_scale) = self.parse(a)?;
        let (b, b_scale) = self.parse(b)?;
        let mut product = self.zero();
        // Horner over the multiplier's rings: shift tenfold, then add digit-many copies.
        for &ring in b.slots[..b.len].iter().rev() {
            self.shift(&mut product, 1)?;
            for _ in 0..self.digit(ring) {
                self.combine(&mut product, &a, false)?;
            }
        }
        self.render(&product, a_scale + b_scale)
    }

    pub(super) fn div(&self, a: &str, b: &str) -> MathResult<String> {
        let (a, divisor, _) = self.aligned(a, b)?;
        if divisor.len == 0 {
            return Err("division by zero");
        }
        let mut remainder = self.zero();
        let mut quotient = self.zero();
        let mut scale = 0;
        let mut incoming = a.slots[..a.len].iter().rev();
        loop {
            let next = match incoming.next() {
                Some(&ring) => ring,
                None if remainder.len == 0 => break,
                None if scale == FRACTION => {
                    return Err("quotient does not terminate within the abacus precision")
                }
                None => {
                    scale += 1;
                    self.rays[0]
                }
            };
            self.push_digit(&mut remainder, next)?;
            self.shift(&mut quotient, 1)?;
            // The preceding remainder is smaller than the divisor, so this emits one ring.
            while self.compare(&remainder, &divisor) != Ordering::Less {
                self.combine(&mut remainder, &divisor, true)?;
                self.tick(&mut quotient, 0, false)?;
            }
        }
        self.render(&quotient, scale)
    }
}

#[cfg(test)]
pub(super) fn test_ring() -> DecimalSO3 {
    let mut ring = DecimalSO3::new([0.0, 0.0, (std::f64::consts::PI / 10.0).tan()]);
    ring.frozen = true;
    ring
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_place_values() {
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        assert_eq!(dec.add("9999.999", "0.001"), Ok("10000".into()));
        assert_eq!(dec.sub("10000", ".001"), Ok("9999.999".into()));
        assert_eq!(dec.mul("2.40", "1.50"), Ok("3.6".into()));
        assert_eq!(dec.mul("0.009", "0.09"), Ok("0.00081".into()));
        assert_eq!(dec.mul("000.000", "132.1"), Ok("0".into()));
        assert_eq!(dec.div("7.56", "1.8"), Ok("4.2".into()));
        assert_eq!(dec.div("90090", "9"), Ok("10010".into()));
        assert_eq!(dec.div("0.2", "32"), Ok("0.00625".into()));
        assert_eq!(dec.div("0", "17"), Ok("0".into()));
    }

    #[test]
    fn rejects_unrepresentable_results() {
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        assert!(dec.div("1", "3").is_err());
        assert!(dec.div("2", "0.000").is_err());
        assert!(dec.sub("0.9", "1").is_err());
        assert!(dec.add("1..2", "3").is_err());
        assert!(dec.mul("-1", "3").is_err());
        assert_eq!(dec.add(&"9".repeat(WHOLE), "1"), Err(OVERFLOW));
    }
}
