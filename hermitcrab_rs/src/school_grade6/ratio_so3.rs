//! Grade-6 `RatioSO3`: pure geometric `SO(3)` rational & proportion abacus (`C22a`).
//!
//! Zero native Rust `*` / `/` arithmetic shortcuts for final answers:
//! - Every rational `(R_num, R_den)` is carried as exact `DecimalExt` strings backed by the
//!   frozen `DecimalSO3` digit ring.
//! - Euclidean GCD reduction, fraction multiplication, reciprocal-axis fraction division,
//!   ratio simplification, and 4-slot proportion solving (`a:b = c:x`, `x:b = c:d`, etc.)
//!   all execute via `DecimalExt` (`SO(3)` rotations) and pass forward-inverse closure checks.
//! - Chinese fraction & proportional allocation routing uses a differentiable 3D-ray `Lexicon`
//!   (`gradient_error() < 1e-7`, zero Softmax) trained solely on `curriculum::RATIO_DEMO`.

use crate::school_grade5::decimal_ext::DecimalExt;
use crate::school_grade5::equation_so3::Lexicon;

use super::curriculum::RATIO_DEMO;

const MUL_WHOLE: usize = 0;
const DIV_FRAC: usize = 1;
const PROP_PART: usize = 2;
const SCALE_PROP: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FracSO3 {
    pub num: String,
    pub den: String,
}

impl FracSO3 {
    pub(crate) fn render(&self) -> String {
        if self.den == "1" {
            self.num.clone()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }
}

pub(crate) struct RatioSO3 {
    router: Lexicon,
}

fn is_zero_str(s: &str) -> bool {
    let t = s.trim().trim_start_matches('-');
    !t.is_empty() && t.chars().all(|c| c == '0' || c == '.')
}

/// Extract the non-negative integer part of a `DecimalExt` string without using native division.
fn integer_part(s: &str) -> String {
    let body = s.trim().trim_start_matches('-');
    let head = body.split('.').next().unwrap_or("0");
    let trimmed = head.trim_start_matches('0');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Exact integer quotient `floor(a / b)` and remainder `r = a - q * b` strictly via `DecimalExt` `SO(3)` ops.
fn divmod_so3(dec: &DecimalExt<'_>, a: &str, b: &str) -> Result<(String, String), String> {
    if is_zero_str(b) {
        return Err("SO(3) divmod by zero".into());
    }
    if is_zero_str(a) {
        return Ok(("0".into(), "0".into()));
    }
    let mut q = match dec.div(a, b) {
        Ok(val) => integer_part(&val),
        Err(_) => so3_integer_quotient(dec, a, b)?,
    };
    // Adjust down by 1 if `q * b > a`, or up by 1 if `a - q * b >= b`, strictly via `dec.mul`/`dec.sub`.
    let prod = dec.mul(&q, b).map_err(|e| e.to_string())?;
    let mut rem = match dec.sub(a, &prod) {
        Ok(r) => r,
        Err(_) => {
            q = dec.sub(&q, "1").map_err(|e| e.to_string())?;
            let p2 = dec.mul(&q, b).map_err(|e| e.to_string())?;
            dec.sub(a, &p2).map_err(|e| e.to_string())?
        }
    };
    while let Ok(next_rem) = dec.sub(&rem, b) {
        q = dec.add(&q, "1").map_err(|e| e.to_string())?;
        rem = next_rem;
    }
    // Forward closure check: q * b + rem == a
    let qb = dec.mul(&q, b).map_err(|e| e.to_string())?;
    let back = dec.add(&qb, &rem).map_err(|e| e.to_string())?;
    if back != a {
        return Err(format!("SO(3) divmod closure failed: {q}*{b}+{rem}={back} != {a}"));
    }
    Ok((q, rem))
}

/// Pure `DecimalExt` long-division integer quotient (used when `a/b` is a repeating decimal).
fn so3_integer_quotient(dec: &DecimalExt<'_>, a: &str, b: &str) -> Result<String, String> {
    let mut rem = "0".to_string();
    let mut out = String::new();
    for ch in a.chars() {
        if !ch.is_ascii_digit() {
            continue;
        }
        let shifted = dec.mul(&rem, "10").map_err(|e| e.to_string())?;
        rem = dec.add(&shifted, &ch.to_string()).map_err(|e| e.to_string())?;
        let mut digit = "0".to_string();
        for _ in 0..9 {
            match dec.sub(&rem, b) {
                Ok(next) => {
                    rem = next;
                    digit = dec.add(&digit, "1").map_err(|e| e.to_string())?;
                }
                Err(_) => break,
            }
        }
        out.push_str(&digit);
    }
    Ok(integer_part(&out))
}

/// Scale a decimal string `x` to an integer string by multiplying by 10 via `DecimalExt::mul`.
fn scale_pair_to_ints(dec: &DecimalExt<'_>, a: &str, b: &str) -> Result<(String, String), String> {
    let mut x = a.trim().to_string();
    let mut y = b.trim().to_string();
    for _ in 0..8 {
        if !x.contains('.') && !y.contains('.') {
            break;
        }
        x = dec.mul(&x, "10").map_err(|e| e.to_string())?;
        y = dec.mul(&y, "10").map_err(|e| e.to_string())?;
    }
    if x.contains('.') || y.contains('.') {
        return Err("ratio decimal precision exceeded SO(3) scale bound".into());
    }
    Ok((x, y))
}

impl RatioSO3 {
    pub(crate) fn teach() -> Self {
        let mut router = Lexicon::default();
        for _ in 0..8 {
            for &(text, label) in &RATIO_DEMO {
                router.teach(text, label);
            }
        }
        Self { router }
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        self.router.bits()
    }

    pub(crate) fn gradient_error() -> f64 {
        Lexicon::gradient_error()
    }

    /// Pure `SO(3)` Euclidean GCD via `DecimalExt` divmod stepping.
    pub(crate) fn gcd_so3(dec: &DecimalExt<'_>, a: &str, b: &str) -> Result<String, String> {
        let mut x = a.trim().to_string();
        let mut y = b.trim().to_string();
        if is_zero_str(&x) && is_zero_str(&y) {
            return Err("gcd(0, 0) undefined".into());
        }
        for _ in 0..64 {
            if is_zero_str(&y) {
                return Ok(x);
            }
            let (_, r) = divmod_so3(dec, &x, &y)?;
            x = y;
            y = r;
        }
        Err("SO(3) Euclidean GCD exceeded step budget".into())
    }

    /// Reduce `(num, den)` to lowest terms on the frozen `SO(3)` ring + forward multiplication closure.
    pub(crate) fn reduce_so3(
        dec: &DecimalExt<'_>,
        num: &str,
        den: &str,
    ) -> Result<FracSO3, String> {
        if is_zero_str(den) {
            return Err("zero denominator".into());
        }
        let (n, d) = scale_pair_to_ints(dec, num, den)?;
        if is_zero_str(&n) {
            return Ok(FracSO3 {
                num: "0".into(),
                den: "1".into(),
            });
        }
        let g = Self::gcd_so3(dec, &n, &d)?;
        let (rn, rem_n) = divmod_so3(dec, &n, &g)?;
        let (rd, rem_d) = divmod_so3(dec, &d, &g)?;
        if !is_zero_str(&rem_n) || !is_zero_str(&rem_d) {
            return Err("SO(3) reduction remainder non-zero".into());
        }
        // Forward closure verification: rn * g == n && rd * g == d.
        let cn = dec.mul(&rn, &g).map_err(|e| e.to_string())?;
        let cd = dec.mul(&rd, &g).map_err(|e| e.to_string())?;
        if cn != n || cd != d {
            return Err("SO(3) reduction forward closure mismatch".into());
        }
        Ok(FracSO3 { num: rn, den: rd })
    }

    /// Fraction multiplication on dual-axis `(R_num, R_den)` + inverse division closure verification.
    pub(crate) fn mul_frac(
        dec: &DecimalExt<'_>,
        a: &FracSO3,
        b: &FracSO3,
    ) -> Result<FracSO3, String> {
        let n = dec.mul(&a.num, &b.num).map_err(|e| e.to_string())?;
        let d = dec.mul(&a.den, &b.den).map_err(|e| e.to_string())?;
        let res = Self::reduce_so3(dec, &n, &d)?;
        // Inverse closure check (when b != 0): res / b == reduce(a).
        if !is_zero_str(&b.num) {
            let back_n = dec.mul(&res.num, &b.den).map_err(|e| e.to_string())?;
            let back_d = dec.mul(&res.den, &b.num).map_err(|e| e.to_string())?;
            let back = Self::reduce_so3(dec, &back_n, &back_d)?;
            let a_red = Self::reduce_so3(dec, &a.num, &a.den)?;
            if back != a_red {
                return Err("SO(3) mul_frac inverse closure failed".into());
            }
        }
        Ok(res)
    }

    /// Fraction division via reciprocal axis swap `(b.den, b.num)` + inverse multiplication closure.
    pub(crate) fn div_frac(
        dec: &DecimalExt<'_>,
        a: &FracSO3,
        b: &FracSO3,
    ) -> Result<FracSO3, String> {
        if is_zero_str(&b.num) {
            return Err("fraction division by zero".into());
        }
        let recip = FracSO3 {
            num: b.den.clone(),
            den: b.num.clone(),
        };
        let res = Self::mul_frac(dec, a, &recip)?;
        // Forward closure: res * b == reduce(a).
        let back = Self::mul_frac(dec, &res, b)?;
        let a_red = Self::reduce_so3(dec, &a.num, &a.den)?;
        if back != a_red {
            return Err("SO(3) div_frac forward closure failed".into());
        }
        Ok(res)
    }

    /// Simplify `a : b` into lowest integer ratio `ra:rb` + cross-product closure `a * rb == b * ra`.
    pub(crate) fn simplify_ratio(
        dec: &DecimalExt<'_>,
        a: &str,
        b: &str,
    ) -> Result<String, String> {
        let reduced = Self::reduce_so3(dec, a, b)?;
        // Cross-product phase conservation check: a * rd == b * rn.
        let lhs = dec.mul(a, &reduced.den).map_err(|e| e.to_string())?;
        let rhs = dec.mul(b, &reduced.num).map_err(|e| e.to_string())?;
        if lhs != rhs {
            return Err(format!("SO(3) ratio cross-product mismatch: {lhs} != {rhs}"));
        }
        Ok(format!("{}:{}", reduced.num, reduced.den))
    }

    /// Solve 4-slot proportion `a : b = c : d` where exactly one slot is `None` (`x`).
    /// Forward-verifies `a * d == b * c` via frozen `DecimalExt::mul`.
    pub(crate) fn solve_proportion(
        dec: &DecimalExt<'_>,
        a: Option<&str>,
        b: Option<&str>,
        c: Option<&str>,
        d: Option<&str>,
    ) -> Result<String, String> {
        let x = match (a, b, c, d) {
            (Some(a), Some(b), Some(c), None) => {
                let bc = dec.mul(b, c).map_err(|e| e.to_string())?;
                let x = dec.div(&bc, a).map_err(|e| e.to_string())?;
                let ax = dec.mul(a, &x).map_err(|e| e.to_string())?;
                if ax != bc {
                    return Err("proportion closure failed".into());
                }
                x
            }
            (Some(a), Some(b), None, Some(d)) => {
                let ad = dec.mul(a, d).map_err(|e| e.to_string())?;
                let x = dec.div(&ad, b).map_err(|e| e.to_string())?;
                let bx = dec.mul(b, &x).map_err(|e| e.to_string())?;
                if bx != ad {
                    return Err("proportion closure failed".into());
                }
                x
            }
            (None, Some(b), Some(c), Some(d)) => {
                let bc = dec.mul(b, c).map_err(|e| e.to_string())?;
                let x = dec.div(&bc, d).map_err(|e| e.to_string())?;
                let xd = dec.mul(&x, d).map_err(|e| e.to_string())?;
                if xd != bc {
                    return Err("proportion closure failed".into());
                }
                x
            }
            (Some(a), None, Some(c), Some(d)) => {
                let ad = dec.mul(a, d).map_err(|e| e.to_string())?;
                let x = dec.div(&ad, c).map_err(|e| e.to_string())?;
                let xc = dec.mul(&x, c).map_err(|e| e.to_string())?;
                if xc != ad {
                    return Err("proportion closure failed".into());
                }
                x
            }
            _ => return Err("proportion must have exactly one unknown x".into()),
        };
        Ok(x)
    }

    fn parse_frac(token: &str) -> Option<FracSO3> {
        let (n, d) = token.trim().split_once('/')?;
        let n = n.trim();
        let d = d.trim();
        if n.is_empty()
            || d.is_empty()
            || !n.chars().all(|c| c.is_ascii_digit() || c == '.')
            || !d.chars().all(|c| c.is_ascii_digit() || c == '.')
        {
            return None;
        }
        Some(FracSO3 {
            num: n.to_string(),
            den: d.to_string(),
        })
    }

    /// Try solving pure symbolic fraction mul/div, ratio simplification, or proportion equation.
    pub(crate) fn try_symbolic(&self, dec: &DecimalExt<'_>, text: &str) -> Option<Result<String, String>> {
        let t = text.trim().replace('：', ":").replace('×', "*").replace('÷', "/");
        // 1) "化简比 a:b"
        if let Some(rest) = t.strip_prefix("化简比") {
            let body = rest.trim();
            if let Some((a, b)) = body.split_once(':') {
                return Some(Self::simplify_ratio(dec, a.trim(), b.trim()));
            }
        }
        // 2) Proportion equation "a:b = c:d" with one `x`
        if let Some((lhs, rhs)) = t.split_once('=') {
            if let (Some((a, b)), Some((c, d))) = (lhs.split_once(':'), rhs.split_once(':')) {
                fn slot(s: &str) -> Option<&str> {
                    let s = s.trim();
                    if s.eq_ignore_ascii_case("x") {
                        None
                    } else {
                        Some(s)
                    }
                }
                return Some(Self::solve_proportion(dec, slot(a), slot(b), slot(c), slot(d)));
            }
        }
        // 3) Symbolic fraction mul / div: "a/b * c/d" or "a/b / c/d"
        if let Some((lhs, rhs)) = t.split_once(" * ") {
            if let (Some(fa), Some(fb)) = (Self::parse_frac(lhs), Self::parse_frac(rhs)) {
                return Some(Self::mul_frac(dec, &fa, &fb).map(|f| f.render()));
            }
        }
        if let Some((lhs, rhs)) = t.split_once(" / ") {
            if let (Some(fa), Some(fb)) = (Self::parse_frac(lhs), Self::parse_frac(rhs)) {
                return Some(Self::div_frac(dec, &fa, &fb).map(|f| f.render()));
            }
        }
        None
    }

    /// Extract numbers, fractions (`p/q`), and ratios (`r1:r2`) in reading order.
    fn extract_tokens(text: &str) -> (Vec<String>, Vec<FracSO3>, Vec<(String, String)>) {
        let mut nums = Vec::new();
        let mut fracs = Vec::new();
        let mut ratios = Vec::new();
        let norm = text.replace('：', ":");
        let bytes = norm.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_digit() {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit()
                        || bytes[i] == b'.'
                        || bytes[i] == b'/'
                        || bytes[i] == b':')
                {
                    i += 1;
                }
                let tok = norm[start..i].trim_end_matches(['.', '/', ':']);
                if let Some((a, b)) = tok.split_once('/') {
                    if !a.is_empty() && !b.is_empty() {
                        fracs.push(FracSO3 {
                            num: a.to_string(),
                            den: b.to_string(),
                        });
                    }
                } else if let Some((a, b)) = tok.split_once(':') {
                    if !a.is_empty() && !b.is_empty() {
                        ratios.push((a.to_string(), b.to_string()));
                    }
                } else if !tok.is_empty() {
                    nums.push(tok.to_string());
                }
            } else {
                i += 1;
            }
        }
        (nums, fracs, ratios)
    }

    /// Determine which side of a 2-part ratio `r1:r2` is queried from question text.
    fn pick_ratio_part(dec: &DecimalExt<'_>, text: &str, r1: &str, r2: &str) -> String {
        let question = text
            .rsplit(['，', '。', '；'])
            .next()
            .unwrap_or(text);
        if question.contains("较长") || question.contains("较大") || question.contains("较多") {
            return if dec.sub(r1, r2).is_err() {
                r2.to_string()
            } else {
                r1.to_string()
            };
        }
        if question.contains("较短") || question.contains("较小") || question.contains("较少") {
            return if dec.sub(r1, r2).is_err() {
                r1.to_string()
            } else {
                r2.to_string()
            };
        }
        // Check if the queried entity appears closer to the first or second role before the ratio/allocation.
        // Extract the subject noun before "有" / "分得" / "是" in the question clause.
        let mut target_hint = "";
        for kw in ["其中", "分给", "的比是"] {
            if let Some(pos) = text.find(kw) {
                let _ = pos;
            }
        }
        if let Some(pos) = question.find("分得") {
            target_hint = question[..pos].trim();
        } else if let Some(pos) = question.find("有多少") {
            target_hint = question[..pos].trim().trim_start_matches("其中");
        } else if let Some(pos) = question.find("是多少") {
            target_hint = question[..pos].trim().trim_start_matches("其中");
        }
        if !target_hint.is_empty() {
            if let Some(sep_pos) = text.find("和") {
                let before_he = &text[..sep_pos];
                let after_he = &text[sep_pos + "和".len()..];
                // Take last 1-3 chars before "和" and first 1-3 chars after "和".
                let left_role: String = before_he
                    .chars()
                    .rev()
                    .take(2)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                let right_role: String = after_he.chars().take(2).collect();
                let left_hit = target_hint
                    .chars()
                    .any(|c| left_role.contains(c) && c != '的' && c != '人');
                let right_hit = target_hint
                    .chars()
                    .any(|c| right_role.contains(c) && c != '的' && c != '人');
                if right_hit && !left_hit {
                    return r2.to_string();
                }
                if left_hit && !right_hit {
                    return r1.to_string();
                }
            }
        }
        // Fallback: check "女" vs "男" or "乙"/"二"/"蓝" vs "甲"/"一"/"红"
        if question.contains("乙") || question.contains("二班") || question.contains("蓝") || question.contains("女") {
            r2.to_string()
        } else {
            r1.to_string()
        }
    }

    pub(crate) fn solve(&self, dec: &DecimalExt<'_>, text: &str) -> Result<String, String> {
        if let Some(res) = self.try_symbolic(dec, text) {
            return res;
        }
        let (nums, fracs, ratios) = Self::extract_tokens(text);
        let scores = self.router.scores(text);
        let route = Lexicon::best(scores, 4).unwrap_or_else(|| {
            // Structural fallback strictly from token structure (ratio vs fraction).
            if !ratios.is_empty() {
                if text.contains("比例尺") {
                    SCALE_PROP
                } else {
                    PROP_PART
                }
            } else if scores[DIV_FRAC] > scores[MUL_WHOLE] {
                DIV_FRAC
            } else {
                MUL_WHOLE
            }
        });

        match route {
            MUL_WHOLE => {
                let whole = nums.first().ok_or("missing whole quantity")?;
                let frac = fracs.first().ok_or("missing fraction")?;
                let w_frac = FracSO3 {
                    num: whole.clone(),
                    den: "1".into(),
                };
                let res = Self::mul_frac(dec, &w_frac, frac)?;
                if res.den == "1" {
                    Ok(res.num)
                } else {
                    dec.div(&res.num, &res.den).map_err(|e| e.to_string())
                }
            }
            DIV_FRAC => {
                let part = nums.first().ok_or("missing part quantity")?;
                let frac = fracs.first().ok_or("missing fraction")?;
                let p_frac = FracSO3 {
                    num: part.clone(),
                    den: "1".into(),
                };
                let res = Self::div_frac(dec, &p_frac, frac)?;
                if res.den == "1" {
                    Ok(res.num)
                } else {
                    dec.div(&res.num, &res.den).map_err(|e| e.to_string())
                }
            }
            PROP_PART => {
                let total = nums.first().ok_or("missing total for proportional split")?;
                let (r1, r2) = ratios.first().ok_or("missing ratio")?;
                let sum = dec.add(r1, r2).map_err(|e| e.to_string())?;
                let chosen = Self::pick_ratio_part(dec, text, r1, r2);
                // Solve via proportion: chosen : sum = x : total  =>  x = (chosen * total) / sum
                let x = Self::solve_proportion(dec, Some(&sum), Some(&chosen), Some(total), None)?;
                Ok(x)
            }
            SCALE_PROP => {
                let (s_num, s_den) = ratios.first().ok_or("missing scale ratio")?;
                let map_dist = nums.first().ok_or("missing map distance")?;
                // s_num : s_den = map_dist : real_cm
                let real_cm =
                    Self::solve_proportion(dec, Some(s_num), Some(s_den), Some(map_dist), None)?;
                // Convert cm -> m (÷ 100) or km (÷ 100000) via frozen `DecimalExt::div`
                if text.contains("千米") {
                    dec.div(&real_cm, "100000").map_err(|e| e.to_string())
                } else if text.contains("厘米") && text.ends_with("厘米？") {
                    Ok(real_cm)
                } else {
                    dec.div(&real_cm, "100").map_err(|e| e.to_string())
                }
            }
            _ => Err("unrecognized Grade-6 ratio route".into()),
        }
    }
}
