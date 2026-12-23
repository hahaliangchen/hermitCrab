//! Deterministic Exact Elementary Math Kernel (`math_kernel.rs`)
//! ==============================================================
//! Zero-dependency pure-Rust symbolic & exact-rational (`i128`) execution organ called by
//! **Math Hippocampus #2** via structured `[CALL: ...]` tool invocations:
//! - `calc(expr)`         : exact integer/decimal/fraction/percentage arithmetic (`+ - * / ^ ( )`)
//! - `frac(expr)`         : exact reduced fraction output (`3/4 + 2/5 -> 23/20`)
//! - `divmod(a, b)`       : exact integer division with remainder (`23, 5 -> 4余3`)
//! - `gcd(a, b)` / `lcm`  : greatest common divisor / least common multiple (Grade 5)
//! - `solve(lhs = rhs)`   : exact 1-variable linear equation solver (`2*x + 4*(35 - x) = 94 -> x = 23`)
//! - `unit(val u1 -> u2)` : exact elementary unit conversion (length, mass, area, volume, time, currency)
//! - `check(lhs op rhs)`  : exact equality / inequality closed-loop verification (`PASS` / `FAIL`)
//!
//! Strictly uses exact `i128` rational arithmetic (`Ratio`) so floating-point artifacts like
//! `0.1 + 0.2 = 0.30000000000000004` are physically impossible!

use std::fmt;

/// Exact reduced rational number `num / den` with `den > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ratio {
    pub num: i128,
    pub den: i128,
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

impl Ratio {
    pub const ZERO: Ratio = Ratio { num: 0, den: 1 };
    pub const ONE: Ratio = Ratio { num: 1, den: 1 };

    pub fn from_int(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn new(num: i128, den: i128) -> Result<Self, String> {
        if den == 0 {
            return Err("除数不能为0".to_string());
        }
        if num == 0 {
            return Ok(Self::ZERO);
        }
        let sign = if den < 0 { -1 } else { 1 };
        let g = gcd_i128(num, den);
        Ok(Self {
            num: (num / g) * sign,
            den: (den / g) * sign,
        })
    }

    pub fn is_zero(self) -> bool {
        self.num == 0
    }

    pub fn neg(self) -> Result<Self, String> {
        self.num
            .checked_neg()
            .map(|n| Self { num: n, den: self.den })
            .ok_or_else(|| "数值溢出".to_string())
    }

    pub fn add(self, other: Self) -> Result<Self, String> {
        let g = gcd_i128(self.den, other.den);
        let d1 = self.den / g;
        let d2 = other.den / g;
        let n1 = self.num.checked_mul(d2).ok_or_else(|| "数值溢出".to_string())?;
        let n2 = other.num.checked_mul(d1).ok_or_else(|| "数值溢出".to_string())?;
        let num = n1.checked_add(n2).ok_or_else(|| "数值溢出".to_string())?;
        let den = d1.checked_mul(other.den).ok_or_else(|| "数值溢出".to_string())?;
        Self::new(num, den)
    }

    pub fn sub(self, other: Self) -> Result<Self, String> {
        self.add(other.neg()?)
    }

    pub fn mul(self, other: Self) -> Result<Self, String> {
        let g1 = gcd_i128(self.num, other.den);
        let g2 = gcd_i128(other.num, self.den);
        let num = (self.num / g1)
            .checked_mul(other.num / g2)
            .ok_or_else(|| "数值溢出".to_string())?;
        let den = (self.den / g2)
            .checked_mul(other.den / g1)
            .ok_or_else(|| "数值溢出".to_string())?;
        Self::new(num, den)
    }

    pub fn div(self, other: Self) -> Result<Self, String> {
        if other.is_zero() {
            return Err("除数不能为0".to_string());
        }
        self.mul(Self::new(other.den, other.num)?)
    }

    pub fn pow_u32(self, exp: u32) -> Result<Self, String> {
        if exp > 12 {
            return Err("指数过大(小学内核限制<=12)".to_string());
        }
        let mut acc = Self::ONE;
        for _ in 0..exp {
            acc = acc.mul(self)?;
        }
        Ok(acc)
    }

    pub fn cmp_ratio(self, other: Self) -> std::cmp::Ordering {
        let diff = self.sub(other);
        match diff {
            Ok(r) => r.num.cmp(&0),
            Err(_) => {
                let fa = (self.num as f64) / (self.den as f64);
                let fb = (other.num as f64) / (other.den as f64);
                fa.total_cmp(&fb)
            }
        }
    }

    /// Format strictly as integer or reduced fraction (`23/20`, `-3/4`, `5`).
    pub fn to_fraction_string(self) -> String {
        if self.den == 1 {
            format!("{}", self.num)
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }

    /// Format as integer, exact terminating decimal (up to 6 decimal places), or reduced fraction.
    pub fn to_pretty_string(self) -> String {
        if self.den == 1 {
            return format!("{}", self.num);
        }
        // Check if `den = 2^a * 5^b` with `max(a, b) <= 6`
        let mut d = self.den;
        let mut c2 = 0u32;
        let mut c5 = 0u32;
        while d % 2 == 0 {
            d /= 2;
            c2 += 1;
        }
        while d % 5 == 0 {
            d /= 5;
            c5 += 1;
        }
        let dec_places = c2.max(c5);
        if d == 1 && dec_places <= 6 {
            let scale = 10i128.pow(dec_places);
            let neg = self.num < 0;
            let abs_scaled = (self.num.abs()) * (scale / self.den);
            let int_part = abs_scaled / scale;
            let frac_part = abs_scaled % scale;
            let frac_raw = format!("{:0width$}", frac_part, width = dec_places as usize);
            let frac_trim = frac_raw.trim_end_matches('0');
            let sign = if neg { "-" } else { "" };
            if frac_trim.is_empty() {
                format!("{}{}", sign, int_part)
            } else {
                format!("{}{}.{}", sign, int_part, frac_trim)
            }
        } else {
            self.to_fraction_string()
        }
    }
}

impl fmt::Display for Ratio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_pretty_string())
    }
}

/// Linear form `a * x + b` over exact rationals.
#[derive(Clone, Copy, Debug)]
struct LinExpr {
    a: Ratio,
    b: Ratio,
}

impl LinExpr {
    fn constant(v: Ratio) -> Self {
        Self { a: Ratio::ZERO, b: v }
    }
    fn var_x() -> Self {
        Self { a: Ratio::ONE, b: Ratio::ZERO }
    }
    fn add(self, o: Self) -> Result<Self, String> {
        Ok(Self { a: self.a.add(o.a)?, b: self.b.add(o.b)? })
    }
    fn sub(self, o: Self) -> Result<Self, String> {
        Ok(Self { a: self.a.sub(o.a)?, b: self.b.sub(o.b)? })
    }
    fn neg(self) -> Result<Self, String> {
        Ok(Self { a: self.a.neg()?, b: self.b.neg()? })
    }
    fn mul(self, o: Self) -> Result<Self, String> {
        if self.a.is_zero() {
            Ok(Self { a: self.b.mul(o.a)?, b: self.b.mul(o.b)? })
        } else if o.a.is_zero() {
            Ok(Self { a: self.a.mul(o.b)?, b: self.b.mul(o.b)? })
        } else {
            Err("暂仅支持一元一次线性方程(不支持x*x)".to_string())
        }
    }
    fn div(self, o: Self) -> Result<Self, String> {
        if !o.a.is_zero() {
            return Err("除数中暂不支持未知数x".to_string());
        }
        if o.b.is_zero() {
            return Err("除数不能为0".to_string());
        }
        Ok(Self { a: self.a.div(o.b)?, b: self.b.div(o.b)? })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Num(Ratio),
    VarX,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
}

fn normalize_math_symbols(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '×' | '·' | '＊' => out.push('*'),
            '÷' | '／' => out.push('/'),
            '＋' => out.push('+'),
            '－' | '−' | '—' => out.push('-'),
            '（' | '[' | '【' => out.push('('),
            '）' | ']' | '】' => out.push(')'),
            '＝' => out.push('='),
            '％' => out.push('%'),
            '，' => out.push(','),
            '：' => out.push(':'),
            ' ' | '\t' | '\n' | '\r' => {}
            _ => out.push(ch),
        }
    }
    out
}

fn tokenize_expr(raw: &str) -> Result<Vec<Tok>, String> {
    let s = normalize_math_symbols(raw);
    let bytes: Vec<char> = s.chars().collect();
    let n = bytes.len();
    let mut i = 0usize;
    let mut toks = Vec::new();
    while i < n {
        let ch = bytes[i];
        if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            let mut dot_cnt = 0usize;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == '.') {
                if bytes[i] == '.' {
                    dot_cnt += 1;
                    if dot_cnt > 1 {
                        return Err(format!("非法小数: {}", raw));
                    }
                }
                i += 1;
            }
            let num_str: String = bytes[start..i].iter().collect();
            let mut r = parse_decimal_ratio(&num_str)?;
            if i < n && bytes[i] == '%' {
                r = r.div(Ratio::from_int(100))?;
                i += 1;
            }
            // Implicit multiplication: `2x` or `2(x+1)`
            toks.push(Tok::Num(r));
            if i < n && (bytes[i] == 'x' || bytes[i] == 'X' || bytes[i] == '(') {
                toks.push(Tok::Star);
            }
        } else if ch == 'x' || ch == 'X' {
            toks.push(Tok::VarX);
            i += 1;
            if i < n && bytes[i] == '(' {
                toks.push(Tok::Star);
            }
        } else {
            let tk = match ch {
                '+' => Tok::Plus,
                '-' => Tok::Minus,
                '*' => Tok::Star,
                '/' => Tok::Slash,
                '^' => Tok::Caret,
                '(' => Tok::LParen,
                ')' => Tok::RParen,
                _ => return Err(format!("算式中含无法识别字符 '{}'", ch)),
            };
            let is_rparen = tk == Tok::RParen;
            toks.push(tk);
            i += 1;
            if is_rparen && i < n && (bytes[i] == '(' || bytes[i] == 'x' || bytes[i] == 'X') {
                toks.push(Tok::Star);
            }
        }
    }
    if toks.is_empty() {
        return Err("空算式".to_string());
    }
    Ok(toks)
}

fn parse_decimal_ratio(s: &str) -> Result<Ratio, String> {
    if let Some(dot) = s.find('.') {
        let int_s = &s[..dot];
        let frac_s = &s[dot + 1..];
        if int_s.is_empty() && frac_s.is_empty() {
            return Err("非法数字 '.'".to_string());
        }
        let dec = frac_s.len() as u32;
        if dec > 12 {
            return Err(format!("小数位过长: {}", s));
        }
        let joined = format!("{}{}", if int_s.is_empty() { "0" } else { int_s }, frac_s);
        let num: i128 = joined.parse().map_err(|_| format!("数字解析失败: {}", s))?;
        let den = 10i128.pow(dec);
        Ratio::new(num, den)
    } else {
        let num: i128 = s.parse().map_err(|_| format!("数字解析失败: {}", s))?;
        Ok(Ratio::from_int(num))
    }
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn parse_add_sub(&mut self) -> Result<LinExpr, String> {
        let mut left = self.parse_mul_div()?;
        while let Some(tk) = self.peek() {
            match tk {
                Tok::Plus => {
                    self.pos += 1;
                    let right = self.parse_mul_div()?;
                    left = left.add(right)?;
                }
                Tok::Minus => {
                    self.pos += 1;
                    let right = self.parse_mul_div()?;
                    left = left.sub(right)?;
                }
                _ => break,
            }
        }
        Ok(left)
    }
    fn parse_mul_div(&mut self) -> Result<LinExpr, String> {
        let mut left = self.parse_unary()?;
        while let Some(tk) = self.peek() {
            match tk {
                Tok::Star => {
                    self.pos += 1;
                    let right = self.parse_unary()?;
                    left = left.mul(right)?;
                }
                Tok::Slash => {
                    self.pos += 1;
                    let right = self.parse_unary()?;
                    left = left.div(right)?;
                }
                _ => break,
            }
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> Result<LinExpr, String> {
        if let Some(Tok::Plus) = self.peek() {
            self.pos += 1;
            return self.parse_unary();
        }
        if let Some(Tok::Minus) = self.peek() {
            self.pos += 1;
            return self.parse_unary()?.neg();
        }
        self.parse_power()
    }
    fn parse_power(&mut self) -> Result<LinExpr, String> {
        let base = self.parse_primary()?;
        if let Some(Tok::Caret) = self.peek() {
            self.pos += 1;
            let exp_expr = self.parse_unary()?;
            if !base.a.is_zero() || !exp_expr.a.is_zero() || exp_expr.b.den != 1 || exp_expr.b.num < 0 {
                return Err("乘方仅支持常数非负整数次幂".to_string());
            }
            let r = base.b.pow_u32(exp_expr.b.num as u32)?;
            return Ok(LinExpr::constant(r));
        }
        Ok(base)
    }
    fn parse_primary(&mut self) -> Result<LinExpr, String> {
        match self.peek().cloned() {
            Some(Tok::Num(r)) => {
                self.pos += 1;
                Ok(LinExpr::constant(r))
            }
            Some(Tok::VarX) => {
                self.pos += 1;
                Ok(LinExpr::var_x())
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.parse_add_sub()?;
                match self.peek() {
                    Some(Tok::RParen) => {
                        self.pos += 1;
                        Ok(inner)
                    }
                    _ => Err("缺少右括号 ')'".to_string()),
                }
            }
            _ => Err("算式语法不完整".to_string()),
        }
    }
}

fn eval_linear(raw: &str) -> Result<LinExpr, String> {
    let toks = tokenize_expr(raw)?;
    let mut p = Parser { toks: &toks, pos: 0 };
    let res = p.parse_add_sub()?;
    if p.pos != toks.len() {
        return Err(format!("算式尾部存在多余符号: {}", raw));
    }
    Ok(res)
}

/// Evaluate a constant arithmetic expression to an exact [`Ratio`].
pub fn eval_exact(expr: &str) -> Result<Ratio, String> {
    let lin = eval_linear(expr)?;
    if !lin.a.is_zero() {
        return Err("calc 算式含未知数 x，请改用 solve(...)".to_string());
    }
    Ok(lin.b)
}

/// Solve an exact 1-variable linear equation `lhs = rhs` for `x`.
pub fn solve_linear_equation(eq: &str) -> Result<Ratio, String> {
    let norm = normalize_math_symbols(eq);
    let parts: Vec<&str> = norm.split('=').collect();
    if parts.len() != 2 {
        return Err(format!("方程必须包含且仅包含一个 '=': {}", eq));
    }
    let lhs = eval_linear(parts[0])?;
    let rhs = eval_linear(parts[1])?;
    let coef = lhs.a.sub(rhs.a)?;
    let rhs_const = rhs.b.sub(lhs.b)?;
    if coef.is_zero() {
        if rhs_const.is_zero() {
            return Err("方程有无穷多解".to_string());
        } else {
            return Err("方程无解(条件矛盾)".to_string());
        }
    }
    rhs_const.div(coef)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitDim {
    Length,
    Mass,
    Area,
    Volume,
    Time,
    Currency,
}

/// Lookup elementary-school unit `(dimension, exact multiplier to base unit)`.
fn lookup_unit(u: &str) -> Option<(UnitDim, Ratio)> {
    let t = u.trim();
    let (dim, num, den) = match t {
        // Length (base = 1 mm)
        "毫米" | "mm" => (UnitDim::Length, 1, 1),
        "厘米" | "cm" => (UnitDim::Length, 10, 1),
        "分米" | "dm" => (UnitDim::Length, 100, 1),
        "米" | "m" => (UnitDim::Length, 1_000, 1),
        "千米" | "公里" | "km" => (UnitDim::Length, 1_000_000, 1),
        // Mass (base = 1 g)
        "克" | "g" => (UnitDim::Mass, 1, 1),
        "千克" | "公斤" | "kg" => (UnitDim::Mass, 1_000, 1),
        "吨" | "t" => (UnitDim::Mass, 1_000_000, 1),
        // Area (base = 1 cm^2)
        "平方厘米" | "cm2" | "cm²" => (UnitDim::Area, 1, 1),
        "平方分米" | "dm2" | "dm²" => (UnitDim::Area, 100, 1),
        "平方米" | "m2" | "m²" => (UnitDim::Area, 10_000, 1),
        "公顷" => (UnitDim::Area, 100_000_000, 1),
        "平方千米" | "平方公里" | "km2" | "km²" => (UnitDim::Area, 10_000_000_000, 1),
        // Volume / Capacity (base = 1 mL = 1 cm^3)
        "毫升" | "ml" | "mL" | "立方厘米" | "cm3" | "cm³" => (UnitDim::Volume, 1, 1),
        "升" | "L" | "l" | "立方分米" | "dm3" | "dm³" => (UnitDim::Volume, 1_000, 1),
        "立方米" | "m3" | "m³" => (UnitDim::Volume, 1_000_000, 1),
        // Time (base = 1 second)
        "秒" | "s" => (UnitDim::Time, 1, 1),
        "分" | "分钟" | "min" => (UnitDim::Time, 60, 1),
        "时" | "小时" | "h" => (UnitDim::Time, 3_600, 1),
        "天" | "日" => (UnitDim::Time, 86_400, 1),
        // Currency (base = 1 fen)
        "分钱" => (UnitDim::Currency, 1, 1),
        "角" => (UnitDim::Currency, 10, 1),
        "元" | "块" => (UnitDim::Currency, 100, 1),
        _ => return None,
    };
    Some((dim, Ratio::new(num, den).ok()?))
}

/// Convert elementary units: e.g. `"2.5 千米 -> 米"`, `"1.5 小时 -> 分钟"`, `"3.2 元 -> 角"`.
pub fn convert_unit_exact(spec: &str) -> Result<(Ratio, String), String> {
    let arrow = spec
        .find("->")
        .or_else(|| spec.find('→'))
        .ok_or_else(|| format!("单位换算缺少 '->': {}", spec))?;
    let arrow_len = if spec[arrow..].starts_with("->") { 2 } else { '→'.len_utf8() };
    let left = spec[..arrow].trim();
    let dst_unit = spec[arrow + arrow_len..].trim();

    // Split `left` into leading numeric expression and trailing unit name
    let split_idx = left
        .char_indices()
        .find(|&(_, c)| {
            !(c.is_ascii_digit() || matches!(c, '.' | '/' | '+' | '-' | ' ' | '（' | '）' | '(' | ')'))
        })
        .map(|(i, _)| i)
        .ok_or_else(|| format!("未找到原单位: {}", spec))?;
    let val_str = left[..split_idx].trim();
    let src_unit = left[split_idx..].trim();

    // Handle ambiguous `"分"` (currency vs time) by checking the partner unit's dimension!
    let resolve_pair = |u1: &str, u2: &str| -> Result<(Ratio, Ratio), String> {
        let is_currency = |u: &str| matches!(u, "元" | "角" | "分钱" | "块");
        let l1 = if u1 == "分" && is_currency(u2) {
            Some((UnitDim::Currency, Ratio::from_int(1)))
        } else {
            lookup_unit(u1)
        };
        let l2 = if u2 == "分" && is_currency(u1) {
            Some((UnitDim::Currency, Ratio::from_int(1)))
        } else {
            lookup_unit(u2)
        };
        let (d1, m1) = l1.ok_or_else(|| format!("未知单位 '{}'", u1))?;
        let (d2, m2) = l2.ok_or_else(|| format!("未知单位 '{}'", u2))?;
        if d1 != d2 {
            return Err(format!("单位量纲不匹配: '{}' 与 '{}' 不能换算", u1, u2));
        }
        Ok((m1, m2))
    };

    let val = eval_exact(val_str)?;
    let (m1, m2) = resolve_pair(src_unit, dst_unit)?;
    let out = val.mul(m1)?.div(m2)?;
    Ok((out, dst_unit.to_string()))
}

/// Evaluate a verification assertion (`==`, `!=`, `<=`, `>=`, `<`, `>`).
pub fn eval_check_relation(expr: &str) -> Result<(bool, Ratio, Ratio), String> {
    let norm = normalize_math_symbols(expr);
    let ops = ["==", "!=", "<=", ">=", "<", ">"];
    for op in ops {
        if let Some(pos) = norm.find(op) {
            let lhs = eval_exact(&norm[..pos])?;
            let rhs = eval_exact(&norm[pos + op.len()..])?;
            let ord = lhs.cmp_ratio(rhs);
            let ok = match op {
                "==" => ord == std::cmp::Ordering::Equal,
                "!=" => ord != std::cmp::Ordering::Equal,
                "<=" => ord != std::cmp::Ordering::Greater,
                ">=" => ord != std::cmp::Ordering::Less,
                "<" => ord == std::cmp::Ordering::Less,
                ">" => ord == std::cmp::Ordering::Greater,
                _ => false,
            };
            return Ok((ok, lhs, rhs));
        }
    }
    Err(format!("check 表达式缺少比较符(==/!=/</<=/>/>=): {}", expr))
}

/// Structured output of a single deterministic tool call from Math Hippocampus #2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MathCallResult {
    pub tool: String,
    pub args: String,
    pub value_str: String,
    pub passed_check: Option<bool>,
}

/// Execute a protocol call string such as:
/// - `calc(3 * 12 + 8)`
/// - `frac(3/4 + 2/5)`
/// - `divmod(23, 5)`
/// - `gcd(24, 36)` / `lcm(12, 18)`
/// - `solve(2*x + 5 = 19)`
/// - `unit(2.5 千米 -> 米)`
/// - `check(36 + 8 + 6 == 50)`
pub fn exec_math_call(raw_call: &str) -> Result<MathCallResult, String> {
    let trimmed = raw_call
        .trim()
        .trim_start_matches("[CALL:")
        .trim_end_matches(']')
        .trim();
    let open = trimmed
        .find('(')
        .or_else(|| trimmed.find('（'))
        .ok_or_else(|| format!("工具调用缺少括号: {}", raw_call))?;
    let close = trimmed
        .rfind(')')
        .or_else(|| trimmed.rfind('）'))
        .ok_or_else(|| format!("工具调用缺少右括号: {}", raw_call))?;
    if close <= open {
        return Err(format!("工具调用括号位置错误: {}", raw_call));
    }
    let tool = trimmed[..open].trim().to_ascii_lowercase();
    let open_len = if trimmed[open..].starts_with('(') { 1 } else { '（'.len_utf8() };
    let args = trimmed[open + open_len..close].trim().to_string();

    match tool.as_str() {
        "calc" => {
            let r = eval_exact(&args)?;
            Ok(MathCallResult {
                tool,
                args,
                value_str: r.to_pretty_string(),
                passed_check: None,
            })
        }
        "frac" => {
            let r = eval_exact(&args)?;
            Ok(MathCallResult {
                tool,
                args,
                value_str: r.to_fraction_string(),
                passed_check: None,
            })
        }
        "divmod" => {
            let norm = normalize_math_symbols(&args);
            let ps: Vec<&str> = norm.split(',').collect();
            if ps.len() != 2 {
                return Err(format!("divmod 需要两个整数参数: {}", args));
            }
            let a = eval_exact(ps[0])?;
            let b = eval_exact(ps[1])?;
            if a.den != 1 || b.den != 1 || b.num == 0 {
                return Err(format!("divmod 参数必须为非零整数: {}", args));
            }
            let q = a.num.div_euclid(b.num.abs());
            let rem = a.num.rem_euclid(b.num.abs());
            let val = if rem == 0 {
                format!("{}", q)
            } else {
                format!("{}余{}", q, rem)
            };
            Ok(MathCallResult { tool, args, value_str: val, passed_check: None })
        }
        "gcd" | "lcm" => {
            let norm = normalize_math_symbols(&args);
            let ps: Vec<&str> = norm.split(',').collect();
            if ps.len() < 2 {
                return Err(format!("{} 至少需要两个正整数参数: {}", tool, args));
            }
            let mut vals = Vec::with_capacity(ps.len());
            for p in ps {
                let r = eval_exact(p)?;
                if r.den != 1 || r.num <= 0 {
                    return Err(format!("{} 参数必须为正整数: {}", tool, args));
                }
                vals.push(r.num);
            }
            let mut acc = vals[0];
            for &v in &vals[1..] {
                acc = if tool == "gcd" {
                    gcd_i128(acc, v)
                } else {
                    (acc / gcd_i128(acc, v))
                        .checked_mul(v)
                        .ok_or_else(|| "最小公倍数溢出".to_string())?
                };
            }
            Ok(MathCallResult { tool, args, value_str: format!("{}", acc), passed_check: None })
        }
        "solve" => {
            let x = solve_linear_equation(&args)?;
            Ok(MathCallResult {
                tool,
                args,
                value_str: x.to_pretty_string(),
                passed_check: None,
            })
        }
        "unit" => {
            let (val, dst_u) = convert_unit_exact(&args)?;
            Ok(MathCallResult {
                tool,
                args,
                value_str: format!("{}{}", val.to_pretty_string(), dst_u),
                passed_check: None,
            })
        }
        "check" => {
            let (ok, l, r) = eval_check_relation(&args)?;
            Ok(MathCallResult {
                tool,
                args,
                value_str: if ok {
                    format!("PASS({} vs {})", l.to_pretty_string(), r.to_pretty_string())
                } else {
                    format!("FAIL({} vs {})", l.to_pretty_string(), r.to_pretty_string())
                },
                passed_check: Some(ok),
            })
        }
        _ => Err(format!("未知数学工具 '{}'", tool)),
    }
}

/// Extract all standalone numeric tokens (integers, decimals, reduced fractions like `23/20`)
/// from Chinese text so `"6"` is NEVER falsely matched inside `"36"` or `"160"`!
pub fn extract_numeric_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < n {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < n
                && (chars[i].is_ascii_digit()
                    || (matches!(chars[i], '.' | '/')
                        && i + 1 < n
                        && chars[i + 1].is_ascii_digit()))
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

/// Closed-loop **bidirectional** numerical audit for Dual-Hippocampus handover:
/// 1. Every critical computed value from Math Hippocampus #2 must appear as an exact standalone
///    numeric token in the Chinese narration (`missing` must be empty);
/// 2. No hallucinated foreign number (absent from both `allowed_values` and `required_values`) may
///    appear in the Chinese narration (`hallucinated` must be empty — catches `120 -> 1200`, `144`, `51`!).
pub fn audit_math_numbers_strict(
    spoken: &str,
    required_values: &[String],
    allowed_context_text: &str,
) -> (bool, Vec<String>, Vec<String>) {
    let spoken_nums = extract_numeric_tokens(spoken);
    let mut missing = Vec::new();
    let mut allowed: Vec<String> = extract_numeric_tokens(allowed_context_text);
    for val in required_values {
        let v = val.trim();
        if v.is_empty() {
            continue;
        }
        let val_nums = extract_numeric_tokens(v);
        for vn in &val_nums {
            if !allowed.contains(vn) {
                allowed.push(vn.clone());
            }
        }
        let ok = if val_nums.is_empty() {
            spoken.contains(v)
        } else {
            val_nums.iter().all(|vn| spoken_nums.iter().any(|sn| sn == vn))
        };
        if !ok {
            missing.push(v.to_string());
        }
    }
    let mut hallucinated = Vec::new();
    for sn in &spoken_nums {
        // Allow small step ordinals `1/2/3` only if in allowed; strictly flag any ungrounded number!
        if !allowed.iter().any(|a| a == sn) && !hallucinated.contains(sn) {
            hallucinated.push(sn.clone());
        }
    }
    (missing.is_empty() && hallucinated.is_empty(), missing, hallucinated)
}

/// Legacy single-direction wrapper kept for existing unit tests.
pub fn audit_math_numbers_in_chinese(spoken: &str, required_values: &[String]) -> (bool, Vec<String>) {
    let (ok, missing, _) = audit_math_numbers_strict(spoken, required_values, spoken);
    (ok, missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_arithmetic_no_float_drift() {
        assert_eq!(exec_math_call("calc(0.1 + 0.2)").unwrap().value_str, "0.3");
        assert_eq!(exec_math_call("calc(378 × 49)").unwrap().value_str, "18522");
        assert_eq!(exec_math_call("calc((12 + 8) × 3 - 15 ÷ 3)").unwrap().value_str, "55");
        assert_eq!(exec_math_call("calc(12.5 ÷ 0.25)").unwrap().value_str, "50");
        assert_eq!(exec_math_call("calc(240 × 25%)").unwrap().value_str, "60");
        assert_eq!(exec_math_call("calc(3^2 + 4^2)").unwrap().value_str, "25");
        assert!(exec_math_call("calc(5 / 0)").is_err());
    }

    #[test]
    fn test_fractions_divmod_gcd_lcm() {
        assert_eq!(exec_math_call("frac(3/4 + 2/5)").unwrap().value_str, "23/20");
        assert_eq!(exec_math_call("frac(1/3 + 1/6)").unwrap().value_str, "1/2");
        assert_eq!(exec_math_call("calc(1/3 + 1/3)").unwrap().value_str, "2/3");
        assert_eq!(exec_math_call("divmod(23, 5)").unwrap().value_str, "4余3");
        assert_eq!(exec_math_call("divmod(24, 6)").unwrap().value_str, "4");
        assert_eq!(exec_math_call("gcd(24, 36)").unwrap().value_str, "12");
        assert_eq!(exec_math_call("lcm(12, 18)").unwrap().value_str, "36");
    }

    #[test]
    fn test_linear_equations_chicken_rabbit_and_age() {
        // Basic linear equation
        assert_eq!(exec_math_call("solve(2*x + 5 = 19)").unwrap().value_str, "7");
        // Classic elementary chicken-and-rabbit (35 heads, 94 legs -> x=23 chickens!)
        assert_eq!(
            exec_math_call("solve(2*x + 4*(35 - x) = 94)").unwrap().value_str,
            "23"
        );
        // Both sides with x + decimals
        assert_eq!(
            exec_math_call("solve(3x - 4.5 = x + 7.5)").unwrap().value_str,
            "6"
        );
        // Contradictory equation
        assert!(exec_math_call("solve(x + 1 = x + 2)").is_err());
    }

    #[test]
    fn test_elementary_units_and_check_loop() {
        assert_eq!(exec_math_call("unit(2.5 千米 -> 米)").unwrap().value_str, "2500米");
        assert_eq!(exec_math_call("unit(1.5 小时 -> 分钟)").unwrap().value_str, "90分钟");
        assert_eq!(exec_math_call("unit(3.2 元 -> 分)").unwrap().value_str, "320分");
        assert_eq!(exec_math_call("unit(2 公顷 -> 平方米)").unwrap().value_str, "20000平方米");
        assert_eq!(exec_math_call("unit(3.5 升 -> 毫升)").unwrap().value_str, "3500毫升");
        assert!(exec_math_call("unit(2 千米 -> 千克)").is_err());

        let chk_ok = exec_math_call("[CALL: check(3*12 + 8 + 6 == 50)]").unwrap();
        assert_eq!(chk_ok.passed_check, Some(true));
        let chk_bad = exec_math_call("check(3*12 + 8 == 50)").unwrap();
        assert_eq!(chk_bad.passed_check, Some(false));
    }

    #[test]
    fn test_dual_hippo_number_audit() {
        let req = vec!["36".to_string(), "44".to_string(), "6".to_string()];
        let (ok, miss) = audit_math_numbers_in_chinese(
            "3本笔记本共花36元，加上8元钢笔一共44元，50元够买，还剩6元。",
            &req,
        );
        assert!(ok && miss.is_empty());
        let (ok2, miss2) = audit_math_numbers_in_chinese(
            "3本笔记本共花36元，加上8元钢笔一共44元，还剩8元。",
            &req,
        );
        assert!(!ok2 && miss2 == vec!["6".to_string()]);
    }
}
