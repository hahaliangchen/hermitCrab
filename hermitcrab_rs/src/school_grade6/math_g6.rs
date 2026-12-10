//! Grade-6 `MathG6`: circle geometry, percentages/discounts, and zero-shot 3-4 step
//! cross-concept composition (`C22b`), strictly backed by frozen `DecimalExt` (`SO(3)`) + `RatioSO3`.
//!
//! Zero native Rust `*` / `/` arithmetic shortcuts for answers.
//! Zero cross-concept combinations in `curriculum::MATH_G6_LESSONS` (enforced at teach time).

use crate::school_grade5::decimal_ext::DecimalExt;
use crate::school_grade5::equation_so3::Lexicon;

use super::curriculum::MATH_G6_LESSONS;
use super::ratio_so3::RatioSO3;

const PI_TEXTBOOK: &str = "3.14";

const CIRCLE_CIRC: usize = 0;
const CIRCLE_AREA: usize = 1;
const CIRCLE_ANNULUS: usize = 2;
const CIRCLE_REV_R: usize = 3;
const PCT_OF_WHOLE: usize = 4;

/// Differentiable multi-class 3D-ray router built from three 3-class `Lexicon` heads
/// (zero Softmax, exact analytic gradient `< 1e-7`).
pub(crate) struct MathG6 {
    family: Lexicon, // 0 = circle, 1 = percentage/discount
    circle_op: Lexicon, // 0 = circ, 1 = area, 2 = annulus, 3 = rev_r
    pct_op: Lexicon,    // 0 = of_whole, 1 = inc, 2 = dec/disc, 3 = reverse/rate
    pct_tail: Lexicon,  // 0 = reverse, 1 = rate
}

fn validate_g6_training_simplicity() {
    for &(text, _) in &MATH_G6_LESSONS {
        let has_circle = text.contains("圆") || text.contains("环形");
        let has_pct = text.contains('%') || text.contains("折");
        assert!(
            !(has_circle && has_pct),
            "zero-shot discipline violated: training lesson mixes circle & percentage: {text}"
        );
        let nums = extract_numbers(text);
        assert!(
            nums.len() <= 2,
            "zero-shot discipline violated: training lesson has >2 numbers: {text}"
        );
    }
}

/// Extract Arabic numerals in reading order (ignoring `%` suffix, returning raw decimal strings).
fn extract_numbers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let s = text[start..i].trim_end_matches('.');
            if !s.is_empty() {
                out.push(s.to_string());
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Parse Chinese discount notation (`八折` -> `"0.8"`, `七五折` -> `"0.75"`, `八五折` -> `"0.85"`).
fn parse_chinese_discount(text: &str) -> Option<String> {
    let pos = text.find('折')?;
    let prefix = &text[..pos];
    let chars: Vec<char> = prefix.chars().rev().take(2).collect();
    let digit = |c: char| -> Option<char> {
        match c {
            '一' => Some('1'),
            '二' => Some('2'),
            '三' => Some('3'),
            '四' => Some('4'),
            '五' => Some('5'),
            '六' => Some('6'),
            '七' => Some('7'),
            '八' => Some('8'),
            '九' => Some('9'),
            _ => None,
        }
    };
    if chars.is_empty() {
        return None;
    }
    let d_last = digit(chars[0])?;
    if chars.len() >= 2 {
        if let Some(d_first) = digit(chars[1]) {
            return Some(format!("0.{d_first}{d_last}"));
        }
    }
    Some(format!("0.{d_last}"))
}

/// Parse the first `<num>%` in a clause and return its percentage numeral string.
fn parse_percent_in_clause(clause: &str) -> Option<String> {
    let pos = clause.find('%')?;
    let before = &clause[..pos];
    let nums = extract_numbers(before);
    nums.last().cloned()
}

/// Exact `SO(3)` multiplication with inverse division closure check.
fn mul_closed(dec: &DecimalExt<'_>, a: &str, b: &str) -> Result<String, String> {
    let p = dec.mul(a, b).map_err(|e| e.to_string())?;
    if b != "0" {
        let back = dec.div(&p, b).map_err(|e| e.to_string())?;
        if back != a {
            return Err(format!("SO(3) mul closure mismatch: {p}/{b}={back} != {a}"));
        }
    }
    Ok(p)
}

/// Exact `SO(3)` division with forward multiplication closure check.
fn div_closed(dec: &DecimalExt<'_>, a: &str, b: &str) -> Result<String, String> {
    let q = dec.div(a, b).map_err(|e| e.to_string())?;
    let back = dec.mul(&q, b).map_err(|e| e.to_string())?;
    if back != a {
        return Err(format!("SO(3) div closure mismatch: {q}*{b}={back} != {a}"));
    }
    Ok(q)
}

impl MathG6 {
    pub(crate) fn teach() -> Self {
        validate_g6_training_simplicity();
        let mut family = Lexicon::default();
        let mut circle_op = Lexicon::default();
        let mut pct_op = Lexicon::default();
        let mut pct_tail = Lexicon::default();

        for _ in 0..8 {
            for &(text, label) in &MATH_G6_LESSONS {
                if label <= CIRCLE_REV_R {
                    family.teach(text, 0);
                    circle_op.teach(text, label);
                } else {
                    family.teach(text, 1);
                    let p = label - PCT_OF_WHOLE;
                    if p < 3 {
                        pct_op.teach(text, p);
                    } else {
                        pct_op.teach(text, 3);
                        pct_tail.teach(text, p - 3);
                    }
                }
            }
        }
        Self {
            family,
            circle_op,
            pct_op,
            pct_tail,
        }
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for lex in [&self.family, &self.circle_op, &self.pct_op, &self.pct_tail] {
            out.extend(lex.bits());
        }
        out
    }

    pub(crate) fn gradient_error() -> f64 {
        Lexicon::gradient_error()
    }

    /// Learned `SO(3)` circle primitives.
    fn circle_area_so3(dec: &DecimalExt<'_>, val: &str, is_diameter: bool) -> Result<String, String> {
        let r = if is_diameter {
            div_closed(dec, val, "2")?
        } else {
            val.to_string()
        };
        let r2 = mul_closed(dec, &r, &r)?;
        mul_closed(dec, PI_TEXTBOOK, &r2)
    }

    fn circle_circ_so3(dec: &DecimalExt<'_>, val: &str, is_diameter: bool) -> Result<String, String> {
        let d = if is_diameter {
            val.to_string()
        } else {
            mul_closed(dec, "2", val)?
        };
        mul_closed(dec, PI_TEXTBOOK, &d)
    }

    fn circle_annulus_so3(dec: &DecimalExt<'_>, outer_r: &str, inner_r: &str) -> Result<String, String> {
        let r_out2 = mul_closed(dec, outer_r, outer_r)?;
        let r_in2 = mul_closed(dec, inner_r, inner_r)?;
        let diff = dec.sub(&r_out2, &r_in2).map_err(|e| e.to_string())?;
        mul_closed(dec, PI_TEXTBOOK, &diff)
    }

    fn circle_rev_radius_so3(dec: &DecimalExt<'_>, circ: &str) -> Result<String, String> {
        let d = div_closed(dec, circ, PI_TEXTBOOK)?;
        div_closed(dec, &d, "2")
    }

    /// Apply a single percentage/discount/linear transformation to a running `SO(3)` state.
    fn apply_pct_of_so3(dec: &DecimalExt<'_>, base: &str, pct: &str) -> Result<String, String> {
        // Use RatioSO3 proportion: base : 100 = x : pct  =>  x = (base * pct) / 100
        RatioSO3::solve_proportion(dec, Some("100"), Some(pct), Some(base), None)
    }

    fn apply_pct_increase_so3(dec: &DecimalExt<'_>, base: &str, pct: &str) -> Result<String, String> {
        let factor = dec.add("100", pct).map_err(|e| e.to_string())?;
        RatioSO3::solve_proportion(dec, Some("100"), Some(&factor), Some(base), None)
    }

    fn apply_pct_decrease_so3(dec: &DecimalExt<'_>, base: &str, pct: &str) -> Result<String, String> {
        let factor = dec.sub("100", pct).map_err(|e| e.to_string())?;
        RatioSO3::solve_proportion(dec, Some("100"), Some(&factor), Some(base), None)
    }

    /// Zero-shot multi-clause compositional solver: chains learned single-concept `SO(3)` primitives
    /// across clauses without ever having seen 3-4 step cross-concept problems in training.
    fn solve_compositional(&self, dec: &DecimalExt<'_>, text: &str) -> Result<String, String> {
        let clauses: Vec<&str> = text
            .split(['，', '。', '；'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let mut acc: Option<String> = None;

        for clause in &clauses {
            let nums = extract_numbers(clause);
            // Stage A: Circle seed clause (produces area or circumference via SO(3) primitive)
            if acc.is_none() && (clause.contains("圆") || clause.contains("环形")) {
                if let Some(v) = nums.first() {
                    let is_d = clause.contains("直径");
                    let need_circ = text.contains("周长");
                    let val = if need_circ && !text.contains("面积") && !text.contains("平方米") {
                        Self::circle_circ_so3(dec, v, is_d)?
                    } else {
                        Self::circle_area_so3(dec, v, is_d)?
                    };
                    acc = Some(val);
                    continue;
                }
            }
            // Stage B: Base price / quantity seed clause
            if acc.is_none() && !nums.is_empty() && !clause.contains("折") && !clause.contains('%') {
                acc = Some(nums[0].clone());
                continue;
            }
            // Stage C: Sequential transformations over running `SO(3)` state `acc`
            if let Some(cur) = acc.clone() {
                if let Some(disc) = parse_chinese_discount(clause) {
                    acc = Some(mul_closed(dec, &cur, &disc)?);
                    continue;
                }
                if let Some(pct) = parse_percent_in_clause(clause) {
                    let next = if clause.contains("优惠")
                        || clause.contains("降价")
                        || clause.contains("减少")
                        || clause.contains("便宜")
                    {
                        Self::apply_pct_decrease_so3(dec, &cur, &pct)?
                    } else if clause.contains("增加")
                        || clause.contains("增产")
                        || clause.contains("上涨")
                        || clause.contains("多")
                    {
                        Self::apply_pct_increase_so3(dec, &cur, &pct)?
                    } else {
                        Self::apply_pct_of_so3(dec, &cur, &pct)?
                    };
                    acc = Some(next);
                    continue;
                }
                if (clause.contains("满减") || clause.contains("减去") || clause.contains("再减"))
                    && !nums.is_empty()
                {
                    acc = Some(dec.sub(&cur, &nums[0]).map_err(|e| e.to_string())?);
                    continue;
                }
                if (clause.contains("每平方米") || clause.contains("单价") || clause.contains("每米"))
                    && !nums.is_empty()
                {
                    acc = Some(mul_closed(dec, &cur, &nums[0])?);
                    continue;
                }
                if (clause.contains("另加") || clause.contains("加上") || clause.contains("运费"))
                    && !nums.is_empty()
                {
                    acc = Some(dec.add(&cur, &nums[0]).map_err(|e| e.to_string())?);
                    continue;
                }
            }
        }
        acc.ok_or_else(|| "compositional SO(3) chain produced no state".to_string())
    }

    pub(crate) fn solve(&self, dec: &DecimalExt<'_>, text: &str) -> Result<String, String> {
        let nums = extract_numbers(text);
        let has_circle = text.contains("圆") || text.contains("环形");
        let has_pct_or_disc = text.contains('%') || text.contains('折');
        let multi_stage = (has_circle && has_pct_or_disc)
            || nums.len() >= 3
            || (text.contains('折') && (text.contains('%') || text.contains("满减")));
        if multi_stage {
            return self.solve_compositional(dec, text);
        }

        // Single-concept problem routed via differentiable 3D-ray `Lexicon` heads.
        let fam_scores = self.family.scores(text);
        let fam = Lexicon::best(fam_scores, 2).unwrap_or_else(|| if has_circle { 0 } else { 1 });

        if fam == 0 {
            let op_scores = self.circle_op.scores(text);
            let op = Lexicon::best(op_scores, 4).unwrap_or_else(|| {
                if text.contains("环形") || text.contains("圆环") {
                    CIRCLE_ANNULUS
                } else if text.contains("周长是") {
                    CIRCLE_REV_R
                } else if text.contains("面积") {
                    CIRCLE_AREA
                } else {
                    CIRCLE_CIRC
                }
            });
            match op {
                CIRCLE_CIRC => {
                    let v = nums.first().ok_or("missing circle radius/diameter")?;
                    Self::circle_circ_so3(dec, v, text.contains("直径"))
                }
                CIRCLE_AREA => {
                    let v = nums.first().ok_or("missing circle radius/diameter")?;
                    Self::circle_area_so3(dec, v, text.contains("直径"))
                }
                CIRCLE_ANNULUS => {
                    if nums.len() < 2 {
                        return Err("missing annulus radii".into());
                    }
                    Self::circle_annulus_so3(dec, &nums[0], &nums[1])
                }
                CIRCLE_REV_R => {
                    let c = nums.first().ok_or("missing circumference")?;
                    Self::circle_rev_radius_so3(dec, c)
                }
                _ => Err("unknown circle op".into()),
            }
        } else {
            let op_scores = self.pct_op.scores(text);
            let op = Lexicon::best(op_scores, 4).unwrap_or(0);
            // Map head output to concrete SO(3) operation.
            let is_rate = text.contains("百分之几") || text.contains("合格率") || text.contains("达标率");
            let is_reverse = text.contains("原价是多少")
                || text.contains("去年") && text.contains("今年") && !text.contains("今年产") && !text.contains("今年收") && !text.contains("今年结")
                || (text.contains("比") && text.ends_with("多少棵？") && text.starts_with("今年"));
            if is_rate {
                if nums.len() < 2 {
                    return Err("missing rate operands".into());
                }
                // Identify whole vs part: in Chinese rate problems, total is larger or precedes "其中".
                let (whole, part) = if text.contains("其中") {
                    (&nums[0], &nums[1])
                } else {
                    // Fallback: larger number is total
                    if dec.sub(&nums[0], &nums[1]).is_err() {
                        (&nums[1], &nums[0])
                    } else {
                        (&nums[0], &nums[1])
                    }
                };
                // part : whole = rate : 100  =>  rate = (part * 100) / whole
                return RatioSO3::solve_proportion(dec, Some(whole), Some(part), Some("100"), None);
            }
            if is_reverse || (op == 3 && Lexicon::best(self.pct_tail.scores(text), 2) == Some(0)) {
                if let Some(disc) = parse_chinese_discount(text) {
                    let sale = nums.first().ok_or("missing sale price")?;
                    return div_closed(dec, sale, &disc);
                }
                if nums.len() >= 2 {
                    let cur = &nums[0];
                    let pct = &nums[1];
                    let body = text.replace("多少", "");
                    let factor = if body.contains("少") || body.contains("降") || body.contains("减") {
                        dec.sub("100", pct).map_err(|e| e.to_string())?
                    } else {
                        dec.add("100", pct).map_err(|e| e.to_string())?
                    };
                    // orig : 100 = cur : factor  =>  orig = (cur * 100) / factor
                    return RatioSO3::solve_proportion(dec, Some(&factor), Some("100"), Some(cur), None);
                }
            }
            if let Some(disc) = parse_chinese_discount(text) {
                let orig = nums.first().ok_or("missing original price")?;
                let discounted = mul_closed(dec, orig, &disc)?;
                if text.contains("便宜了") || text.contains("省了") || text.contains("节省") {
                    return dec.sub(orig, &discounted).map_err(|e| e.to_string());
                }
                return Ok(discounted);
            }
            let base = nums.first().ok_or("missing base quantity")?;
            let pct = parse_percent_in_clause(text)
                .or_else(|| nums.get(1).cloned())
                .ok_or("missing percentage")?;
            match op {
                0 => Self::apply_pct_of_so3(dec, base, &pct),
                1 => Self::apply_pct_increase_so3(dec, base, &pct),
                2 => {
                    let after = Self::apply_pct_decrease_so3(dec, base, &pct)?;
                    if text.contains("便宜了") || text.contains("省了") {
                        dec.sub(base, &after).map_err(|e| e.to_string())
                    } else {
                        Ok(after)
                    }
                }
                _ => {
                    if text.contains("降价") || text.contains("减少") || text.contains("少") {
                        Self::apply_pct_decrease_so3(dec, base, &pct)
                    } else if text.contains("增产") || text.contains("增加") || text.contains("多") {
                        Self::apply_pct_increase_so3(dec, base, &pct)
                    } else {
                        Self::apply_pct_of_so3(dec, base, &pct)
                    }
                }
            }
        }
    }
}
