//! Number-anchored Chinese application routes with a learned operator cascade.
use crate::school_grade4::number_spans;

use super::{
    bezier_thought::{path_bend, Point},
    decimal_ext::DecimalExt,
    equation_so3::{EquationSO3, Lexicon},
};

type Answer = Result<String, &'static str>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Op {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
}

impl Op {
    const ALL: [Self; 4] = [Self::Add, Self::Sub, Self::Mul, Self::Div];

    fn run(self, dec: &DecimalExt<'_>, a: &str, b: &str) -> Answer {
        match self {
            Self::Add => dec.add(a, b),
            Self::Sub => dec.sub(a, b),
            Self::Mul => dec.mul(a, b),
            Self::Div => dec.div(a, b),
        }
    }
}

#[derive(Clone, Copy)]
enum Plan {
    Chain = 0,
    Product = 1,
    HalfProduct = 2,
    SumProductHalf = 3,
}

// Interrogative quantity syntax; a glyph is never classified by an inventory of units.
fn unit_at_question(question: &str) -> Option<&str> {
    let (_, suffix) = question
        .rsplit_once("多少")
        .or_else(|| question.rsplit_once('几'))?;
    unit_at(suffix)
}

struct Quantity<'a> {
    value: &'a str,
    local: String,
    unit: Option<&'a str>,
}

struct Problem<'a> {
    quantities: Vec<Quantity<'a>>,
    masked: String,
    question: String,
}

fn clause_break(c: char) -> bool {
    matches!(
        c,
        ',' | '，' | ';' | '；' | '。' | '!' | '！' | '?' | '？' | '、' | '\n'
    )
}

fn unit_at(suffix: &str) -> Option<&str> {
    let s = suffix.trim_start();
    let c = s.chars().next()?;
    if c.is_ascii_alphabetic() {
        let end = s
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(s.len());
        Some(&s[..end])
    } else if c.is_alphabetic() {
        // In unsegmented prose the first adjacent glyph is the positional unit anchor.
        Some(&s[..c.len_utf8()])
    } else {
        None
    }
}

impl<'a> Problem<'a> {
    fn read(raw: &'a str) -> Self {
        let mut problem = Self {
            quantities: Vec::new(),
            masked: String::new(),
            question: String::new(),
        };
        for clause in raw
            .split(clause_break)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let spans = number_spans(clause);
            let mut last = 0;
            for (i, span) in spans.iter().enumerate() {
                problem.masked.push_str(&clause[last..span.start]);
                problem.masked.push('#');
                let before = &clause[last..span.start];
                last = span.end;
                let after = spans
                    .get(i + 1)
                    .map_or(&clause[last..], |n| &clause[last..n.start]);
                let interior = i + 1 < spans.len();
                // A lone intervening glyph can be a conjunction with the unit omitted.
                let unit = if interior && after.trim().chars().count() == 1 {
                    None
                } else {
                    unit_at(after)
                };
                // Do not leak text introducing the next operand back into this operand's view.
                let after = if interior { unit.unwrap_or("") } else { after };
                problem.quantities.push(Quantity {
                    value: &clause[span.clone()],
                    local: format!("{before}#{after}"),
                    unit,
                });
            }
            problem.masked.push_str(&clause[last..]);
            problem.masked.push('，');
            if spans.is_empty() && !problem.quantities.is_empty() {
                problem.question.push_str(clause);
                problem.question.push('，');
            }
        }
        problem
    }

    fn first_view(&self) -> String {
        let a = &self.quantities[0].local;
        let b = &self.quantities[1].local;
        let end = if self.quantities.len() == 2 {
            self.question.as_str()
        } else {
            ""
        };
        format!("{a}，{b}，{end}")
    }

    fn dimension(&self, a: usize, b: usize) -> usize {
        match (self.quantities[a].unit, self.quantities[b].unit) {
            (Some(a), Some(b)) if a == b => 0,
            (Some(_), Some(_)) => 1,
            _ => 2,
        }
    }
}

// Ordinary lessons label an operation per transition, independent of the entities and values.
// For first-step division the final field indicates whether the dividend appears second.
use Op::{Add, Div, Mul, Sub};
const CHAIN_LESSONS: &[(&str, &[Op], bool)] = &[
    (
        "手工作坊原有13.5米丝带，又买来2.5米，现在一共有多长？",
        &[Add],
        false,
    ),
    (
        "上午运来8.4吨沙，下午又运来12.6吨，共运了多少吨？",
        &[Add],
        false,
    ),
    (
        "两段导线分别长16.7米和3.6米，接在一起有多长？",
        &[Add],
        false,
    ),
    (
        "水壶中有0.85升水，又添入0.4升，合计有多少升？",
        &[Add],
        false,
    ),
    ("图书室原有26本画册，借出了8本，还剩几本？", &[Sub], false),
    ("水缸装了19.2升水，用掉了4.9升，剩下多少升？", &[Sub], false),
    ("有30.8米软管，剪去12.5米，还余下多少米？", &[Sub], false),
    ("姐弟身高分别是1.54米和1.28米，相差多少米？", &[Sub], false),
    ("毛巾每条3.6元，买了7条，一共花了多少钱？", &[Mul], false),
    (
        "小舟每小时行4.25千米，行了6小时，一共行了多远？",
        &[Mul],
        false,
    ),
    ("买了9千克米，每千克4.8元，总价多少？", &[Mul], false),
    (
        "每箱有0.65千克种子，装了14箱，总重多少千克？",
        &[Mul],
        false,
    ),
    (
        "抄写机每分钟印8.5页，工作12分钟，印了多少页？",
        &[Mul],
        false,
    ),
    ("每袋豆粉装0.45千克，10袋装多少千克？", &[Mul], false),
    (
        "骑车的速度是每小时15.6千米，骑了2.5小时，路程是多少？",
        &[Mul],
        false,
    ),
    ("36.4千克杏仁平均分给7个组，每组分多少？", &[Div], false),
    ("把15.75升果汁均分成9份，每份有多少升？", &[Div], false),
    ("有6.3米彩带，每段长0.3米，能剪出多少段？", &[Div], false),
    (
        "配送车行了117千米，用了4.5小时，平均每小时行多少千米？",
        &[Div],
        false,
    ),
    ("每只笔0.8元，一共花了12元，买了多少只笔？", &[Div], true),
    (
        "每个小瓶装0.35升，一共有7升溶液，可以装满几个小瓶？",
        &[Div],
        true,
    ),
    (
        "每小时磨4.5千克面粉，要磨36千克，需要几小时？",
        &[Div],
        true,
    ),
    (
        "每份重0.4千克，共有5.6千克杏干，可以分出多少份？",
        &[Div],
        true,
    ),
    ("每卷用0.9米纸，现有9.9米纸，能做出多少卷？", &[Div], true),
    (
        "共有8.4米花边，每份剪成1.2米，可以剪出多少份？",
        &[Div],
        false,
    ),
    (
        "每块木板3.4元，买了6块，另付2.8元运费，一共付多少钱？",
        &[Mul, Add],
        false,
    ),
    (
        "每包里有1.2千克颜料，运来8包，又添了0.9千克，现在有多少？",
        &[Mul, Add],
        false,
    ),
    (
        "每本图册8.6元，买了5本，优惠了3.5元，实付多少钱？",
        &[Mul, Sub],
        false,
    ),
    (
        "每天行12.6千米，走了3天，回头走了6.8千米，距起点多远？",
        &[Mul, Sub],
        false,
    ),
    (
        "有11盒油墨，每盒0.6千克，平均分给4个班，每班多少？",
        &[Mul, Div],
        false,
    ),
    (
        "袋里原有17.2千克谷物，倒入6.8千克，然后平分成5份，每份多少？",
        &[Add, Div],
        false,
    ),
    (
        "先运来了3.4吨饲料，又送来5.6吨，后来用掉1.7吨，还剩多少？",
        &[Add, Sub],
        false,
    ),
    (
        "储物间有41箱器材，搬走17箱，再平均分给6个班，每班多少箱？",
        &[Sub, Div],
        false,
    ),
    (
        "把26.4升染料平均装进8个桶，每桶又加入0.7升水，每桶现有多少升？",
        &[Div, Add],
        false,
    ),
    (
        "把15.6千克茶平均分成6份，每份取走0.4千克，每份还剩多少？",
        &[Div, Sub],
        false,
    ),
    (
        "12.6千克饼干按每盒0.7千克装好，每盒卖4.5元，一共卖多少元？",
        &[Div, Mul],
        false,
    ),
    (
        "零件以每盒0.75千克装箱，共有9千克，又装了3盒，现在有多少盒？",
        &[Div, Add],
        true,
    ),
];

// Matched classroom contrasts: same objects and quantities, different requested roles.
const CONTRAST_LESSONS: &[(&str, &[Op], bool)] = &[
    (
        "合买了6本字帖，合计支付28.8元，每本字帖多少钱？",
        &[Div],
        true,
    ),
    ("字帖每本4.8元，合买了6本，一共支付多少钱？", &[Mul], false),
    (
        "文具店开票53.2元，购买了7盒彩铅，每盒平均多少钱？",
        &[Div],
        false,
    ),
    (
        "文具店彩铅每盒7.6元，购买了7盒，合计多少元？",
        &[Mul],
        false,
    ),
    ("班里为9支胶棒付了24.3元，求每支的价格。", &[Div], true),
    ("班里买9支胶棒，每支2.7元，共付多少元？", &[Mul], false),
    (
        "糕点铺收到货款48.6元，售出9包饼干，每包需付多少钱？",
        &[Div],
        false,
    ),
    ("糕点铺饼干每包5.4元，售出9包，收到多少元？", &[Mul], false),
    (
        "水果铺买进8篮梅子，共付69.6元，每篮的价格是多少？",
        &[Div],
        true,
    ),
    (
        "水果铺每篮梅子8.7元，买进8篮，合计要付多少元？",
        &[Mul],
        false,
    ),
    (
        "每罐装1.8升清水，装了4罐，再添0.8升，现在多少升？",
        &[Mul, Add],
        false,
    ),
    (
        "每罐装1.8升清水，装了4罐，用了0.8升，还剩多少升？",
        &[Mul, Sub],
        false,
    ),
    (
        "把20千克豌豆平均分到5袋，每袋又添0.5千克，每袋现重多少？",
        &[Div, Add],
        false,
    ),
    (
        "把20千克豌豆平均分到5袋，每袋拿走0.5千克，每袋还重多少？",
        &[Div, Sub],
        false,
    ),
    (
        "木盒原有7.5千克石粒，又放入2千克，后来补进0.9千克，共有多少？",
        &[Add, Add],
        false,
    ),
    (
        "木盒原有7.5千克石粒，又放入2千克，后来消耗0.9千克，还剩多少？",
        &[Add, Sub],
        false,
    ),
    (
        "每瓶饮料有1.6升，倒满了4瓶，另外倒入0.7升，共有多少升？",
        &[Mul, Add],
        false,
    ),
    (
        "每瓶饮料有1.6升，倒满了4瓶，另外倒出0.7升，还剩多少升？",
        &[Mul, Sub],
        false,
    ),
];

fn validate_training_arity(count: usize, expected: usize) -> Result<(), &'static str> {
    if !(2..=3).contains(&count) {
        return Err("recursive compositions are held out");
    }
    if count != expected {
        return Err("curriculum label/operand arity mismatch");
    }
    Ok(())
}

// A route label denotes an abacus program. Height annotations teach selection of its role
// independently from operand order. There is no shape-name selector in the parser.
const SHAPE_LESSONS: &[(&str, Plan, Option<usize>)] = &[
    (
        "一块平行四边形木片，底长3.8厘米，高2.5厘米，面积有多大？",
        Plan::Product,
        None,
    ),
    (
        "平行四边形菜地的高是8米，底是13.5米，求面积。",
        Plan::Product,
        None,
    ),
    (
        "一个平行四边形，底为6.9分米，对应的高为3.2分米，算它的面积。",
        Plan::Product,
        None,
    ),
    (
        "有块平行四边形玻璃，底和高分别为6.3米与1.9米，面积是多少？",
        Plan::Product,
        None,
    ),
    ("长方形窗户长1.7米，宽0.9米，求面积。", Plan::Product, None),
    (
        "三角形草坪的底为7.4米，高为6米，面积有多少平方米？",
        Plan::HalfProduct,
        None,
    ),
    (
        "一片三角形警示旗高0.5米，底边0.85米，算它的面积。",
        Plan::HalfProduct,
        None,
    ),
    (
        "求底长11厘米、高4.3厘米的三角形的面积。",
        Plan::HalfProduct,
        None,
    ),
    (
        "一座三角形展台，底和高分别是3.6米和1.5米，面积是多少？",
        Plan::HalfProduct,
        None,
    ),
    (
        "梯形花坛的上底2.7米，下底7.3米，高4.5米，求面积。",
        Plan::SumProductHalf,
        Some(2),
    ),
    (
        "一块梯形地，上下底分别为6.4米和10.2米，高5米，面积是多少？",
        Plan::SumProductHalf,
        Some(2),
    ),
    (
        "梯形纸片高4厘米，上底3.5厘米，下底12.5厘米，算出面积。",
        Plan::SumProductHalf,
        Some(0),
    ),
    (
        "梯形桌面上底1.5米，垂直高度0.6米，下底2.1米，有多大面积？",
        Plan::SumProductHalf,
        Some(1),
    ),
    (
        "算一算上底6分米、下底9分米、高2分米的梯形的面积。",
        Plan::SumProductHalf,
        Some(2),
    ),
    (
        "一个梯形，上底与下底为8米和14米，高度是5.5米，求它的面积。",
        Plan::SumProductHalf,
        Some(2),
    ),
];

const BEAM: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Unit<'a> {
    Unknown,
    Single(&'a str),
    Product(&'a str, &'a str),
    Ratio(&'a str, &'a str),
}

impl<'a> Unit<'a> {
    fn at(unit: Option<&'a str>) -> Self {
        unit.map_or(Self::Unknown, Self::Single)
    }

    fn relation(&self, other: &Self) -> usize {
        if matches!(self, Self::Unknown) || matches!(other, Self::Unknown) {
            2
        } else if self == other {
            0
        } else {
            1
        }
    }

    fn advance(&self, op: Op, rhs: &Self) -> Result<Self, &'static str> {
        use Unit::*;
        match (op, self, rhs) {
            (Add | Sub, l, r) if l.relation(r) == 1 => {
                Err("addition or subtraction changed the positional unit")
            }
            (Add | Sub, Unknown, r) => Ok(r.clone()),
            (Add | Sub, l, _) => Ok(l.clone()),
            (Mul, Ratio(n, d), Single(r)) | (Mul, Single(r), Ratio(n, d)) if d == r => {
                Ok(Single(n))
            }
            (Mul, Single(l), Single(r)) => Ok(Product(l, r)),
            (Div, Product(l, r), Single(d)) if l == d => Ok(Single(r)),
            (Div, Product(l, r), Single(d)) if r == d => Ok(Single(l)),
            (Div, Single(l), Single(r)) if l != r => Ok(Ratio(l, r)),
            (Div, Single(_), Single(_)) => Ok(Unknown),
            _ => Ok(Unknown),
        }
    }

    fn answers(&self, target: Option<&str>) -> bool {
        match (self, target) {
            (Self::Single(u), Some(t)) | (Self::Ratio(u, _), Some(t)) => *u == t,
            (Self::Product(_, _), Some(_)) => false,
            _ => true,
        }
    }
}

#[derive(Clone)]
struct Route<'a> {
    value: String,
    unit: Unit<'a>,
    last: Op,
    cost: f64,
    steps: Vec<String>,
    points: Vec<Point>,
}

// Re-use the exact abacus in both directions. Multiplication by zero is lossy,
// so verify it by its zero result rather than asking for an undefined inverse.
fn closed_step(dec: &DecimalExt<'_>, op: Op, a: &str, b: &str) -> Answer {
    let value = op.run(dec, a, b)?;
    let inverse = match op {
        Add => dec.sub(&value, b),
        Sub => dec.add(&value, b),
        Mul if dec.add(b, "0")?.as_str() == "0" => {
            return if value == "0" {
                Ok(value)
            } else {
                Err("zero-product closure failed")
            };
        }
        Mul => dec.div(&value, b),
        Div => dec.mul(&value, b),
    }?;
    if inverse != dec.add(a, "0")? {
        return Err("abacus inverse did not close");
    }
    Ok(value)
}

fn consider<T>(result: Result<T, &'static str>, step: &str, trace: bool) -> Option<T> {
    match result {
        Ok(x) => Some(x),
        Err(reason) => {
            if trace {
                println!("[G5 branch pruned] {step}: {reason}");
            }
            None
        }
    }
}

fn ranked(scores: [f64; 4], floor: f64) -> Vec<(usize, f64)> {
    let mass = scores.iter().sum::<f64>() + 4. * floor;
    let mut choices = scores
        .into_iter()
        .enumerate()
        .map(|(i, s)| (i, -((s + floor) / mass).ln()))
        .collect::<Vec<_>>();
    choices.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    choices
}

fn trim_beam(routes: &mut Vec<Route<'_>>, trace: bool) {
    routes.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let mut seen = Vec::new();
    routes.retain(|p| {
        let key = (p.value.clone(), p.unit.clone(), p.last);
        let keep = !seen.contains(&key) && seen.len() < BEAM;
        if keep {
            seen.push(key);
        } else if trace {
            println!(
                "[G5 branch pruned] {:?}: duplicate or below beam width",
                p.steps
            );
        }
        keep
    });
}

pub(crate) struct MathG5 {
    plan: Lexicon,
    first: Lexicon,
    next: Lexicon,
    change: Lexicon,
    follow_dimensions: [[usize; 3]; 4],
    cascade: [Lexicon; 4],
    order: Lexicon,
    division_role: Lexicon,
    height: Lexicon,
    dimensions: [[usize; 3]; 4],
    height_positions: [usize; 3],
}

impl MathG5 {
    pub(crate) fn teach() -> Self {
        let mut room = Self {
            plan: Lexicon::default(),
            first: Lexicon::default(),
            next: Lexicon::default(),
            change: Lexicon::default(),
            follow_dimensions: [[0; 3]; 4],
            order: Lexicon::default(),
            division_role: Lexicon::default(),
            height: Lexicon::default(),
            cascade: std::array::from_fn(|_| Lexicon::default()),
            dimensions: [[0; 3]; 4],
            height_positions: [0; 3],
        };
        for (up, down) in [
            ("增加", "减少"),
            ("加上", "减去"),
            ("添入", "取出"),
            ("补上", "扣除"),
            ("又添", "拿走"),
            ("多付", "少付"),
            ("收入", "支出"),
            ("另收", "用掉"),
            ("再添", "用了"),
            ("倒入", "倒出"),
            ("补进", "消耗"),
        ] {
            room.change.teach(up, Add as usize);
            room.change.teach(down, Sub as usize);
        }
        for &(text, ops, reverse) in CHAIN_LESSONS.iter().chain(CONTRAST_LESSONS) {
            let p = Problem::read(text);
            validate_training_arity(p.quantities.len(), ops.len() + 1)
                .expect("invalid chain lesson");
            room.plan.teach(&p.masked, Plan::Chain as usize);
            room.first.teach(&p.first_view(), ops[0] as usize);
            room.dimensions[ops[0] as usize][p.dimension(0, 1)] += 1;
            if matches!(ops[0], Div) {
                room.order.teach(&p.first_view(), usize::from(reverse));
                let dividend = usize::from(reverse);
                room.division_role.teach(&p.quantities[dividend].local, 0);
                room.division_role
                    .teach(&p.quantities[1 - dividend].local, 1);
            }
            for (i, (quantity, &op)) in p.quantities[2..].iter().zip(&ops[1..]).enumerate() {
                room.next.teach(&quantity.local, op as usize);
                let same = p.dimension(0, i + 2).min(p.dimension(1, i + 2));
                room.follow_dimensions[op as usize][same] += 1;
                room.cascade[ops[i] as usize].teach(&quantity.local, op as usize);
            }
        }
        for &(text, plan, height) in SHAPE_LESSONS {
            let p = Problem::read(text);
            let expected = if matches!(plan, Plan::SumProductHalf) {
                3
            } else {
                2
            };
            validate_training_arity(p.quantities.len(), expected).expect("invalid shape lesson");
            room.plan.teach(&p.masked, plan as usize);
            if let Some(height) = height {
                room.height_positions[height] += 1;
                for (i, quantity) in p.quantities.iter().enumerate() {
                    room.height.teach(&quantity.local, usize::from(i == height));
                }
            }
        }
        room
    }

    pub(crate) fn bits(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for lex in [
            &self.plan,
            &self.first,
            &self.next,
            &self.change,
            &self.order,
            &self.division_role,
            &self.height,
        ] {
            out.extend(lex.bits());
        }
        for lex in &self.cascade {
            out.extend(lex.bits());
        }
        out
    }

    pub(crate) fn gradient_error() -> f64 {
        Lexicon::gradient_error()
    }

    fn initial_scores(&self, p: &Problem<'_>, view: &str) -> [f64; 4] {
        let dim = p.dimension(0, 1);
        let mut scores = self.first.scores(view);
        for (score, counts) in scores.iter_mut().zip(self.dimensions) {
            let count: usize = counts.iter().sum();
            *score *= 0.5 + (counts[dim] as f64 + 1.0) / (count as f64 + 3.0);
        }
        scores
    }

    fn next_scores(&self, current: &Route<'_>, q: &Quantity<'_>, question: &str) -> [f64; 4] {
        let general = self.next.scores(&q.local);
        let conditioned = self.cascade[current.last as usize].scores(&q.local);
        let event = self.change.scores(&q.local);
        let tail = self.next.scores(question);
        let relation = current.unit.relation(&Unit::at(q.unit));
        std::array::from_fn(|i| {
            let n: usize = self.follow_dimensions[i].iter().sum();
            let dim = (self.follow_dimensions[i][relation] as f64 + 1.) / (n as f64 + 3.);
            (general[i] + 0.35 * conditioned[i] + 0.8 * event[i] + 0.05 * tail[i]) * (0.5 + dim)
        })
    }

    fn chain<'a>(
        &self,
        dec: &DecimalExt<'_>,
        p: &Problem<'a>,
        plan_cost: f64,
        trace: bool,
    ) -> Option<Route<'a>> {
        let view = p.first_view();
        let start = self.initial_scores(p, &view);
        let contrast = |s: [f64; 4]| (s[0] - s[1]) / (1. + s[0] + s[1]);
        let f = |i: usize| contrast(self.division_role.scores(&p.quantities[i].local));
        let order = (f(0) - f(1) + contrast(self.order.scores(&view))).clamp(-1., 1.);
        let mut routes = Vec::new();
        let target = unit_at_question(&p.question)
            .filter(|&unit| p.quantities.iter().any(|q| q.unit == Some(unit)));
        for (label, cost) in ranked(start, 0.02) {
            let op = Op::ALL[label];
            for &flip in if matches!(op, Div) {
                &[false, true][..]
            } else {
                &[false][..]
            } {
                let (i, j) = if flip { (1, 0) } else { (0, 1) };
                let (a, b) = (&p.quantities[i], &p.quantities[j]);
                let step = format!("{} {op:?} {}", a.value, b.value);
                let lhs = Unit::at(a.unit);
                let rhs = Unit::at(b.unit);
                let Some(value) = consider(closed_step(dec, op, a.value, b.value), &step, trace)
                else {
                    continue;
                };
                // Multiplication of a rate by a count can preserve either factor's
                // positional unit. Keep both possibilities until later dimensional evidence.
                let units = match (&lhs, &rhs, op) {
                    (Unit::Single(l), Unit::Single(r), Mul) if l != r => {
                        vec![lhs.clone(), rhs.clone()]
                    }
                    (_, _, Div) if lhs.relation(&rhs) == 1 => vec![lhs.clone(), Unit::Unknown],
                    _ => consider(lhs.advance(op, &rhs), &step, trace)
                        .into_iter()
                        .collect(),
                };
                for unit in units {
                    let role_cost = if op == Div {
                        0.35 * (if flip { order } else { -order })
                    } else {
                        0.
                    };
                    let anchor = if p.quantities.len() == 2 {
                        target
                    } else {
                        p.quantities[2..]
                            .iter()
                            .filter_map(|q| q.unit)
                            .find(|&u| a.unit == Some(u) || b.unit == Some(u))
                    };
                    let unit_cost = if anchor.is_some() && !unit.answers(anchor) {
                        0.32
                    } else {
                        0.
                    };
                    routes.push(Route {
                        value: value.clone(),
                        unit,
                        last: op,
                        cost: plan_cost + cost + role_cost + unit_cost,
                        steps: vec![step.clone()],
                        points: vec![[0.; 3], [1., (-cost).exp(), 1.]],
                    });
                }
            }
        }
        if p.quantities.len() == 2 {
            routes.retain(|r| {
                consider(
                    r.unit
                        .answers(target)
                        .then_some(())
                        .ok_or("final positional unit contradicts the question"),
                    &format!("{:?}", r.steps),
                    trace,
                )
                .is_some()
            });
        }
        trim_beam(&mut routes, trace);
        for (i, q) in p.quantities.iter().enumerate().skip(2) {
            let mut next = Vec::new();
            for prev in routes {
                for (label, cost) in ranked(self.next_scores(&prev, q, &p.question), 0.02) {
                    let op = Op::ALL[label];
                    let step = format!("{} {op:?} {}", prev.value, q.value);
                    let Some(unit) =
                        consider(prev.unit.advance(op, &Unit::at(q.unit)), &step, trace)
                    else {
                        continue;
                    };
                    if i + 1 == p.quantities.len()
                        && consider(
                            unit.answers(target)
                                .then_some(())
                                .ok_or("final positional unit contradicts the question"),
                            &step,
                            trace,
                        )
                        .is_none()
                    {
                        continue;
                    }
                    let Some(value) =
                        consider(closed_step(dec, op, &prev.value, q.value), &step, trace)
                    else {
                        continue;
                    };
                    let mut path = prev.clone();
                    path.value = value;
                    path.unit = unit;
                    path.last = op;
                    path.cost += cost;
                    path.steps.push(step);
                    path.points.push([
                        i as f64,
                        (-cost).exp(),
                        f64::from(!matches!(path.unit, Unit::Unknown)),
                    ]);
                    next.push(path);
                }
            }
            trim_beam(&mut next, trace);
            routes = next;
            if routes.is_empty() {
                return None;
            }
        }
        routes.into_iter().min_by(|a, b| {
            let cost = |r: &Route<'_>| r.cost + 0.10 * path_bend(&r.points);
            cost(a).total_cmp(&cost(b))
        })
    }

    fn check_dimensions(p: &Problem<'_>) -> Result<(), &'static str> {
        for i in 0..p.quantities.len() {
            for j in 0..i {
                if p.dimension(i, j) == 1 {
                    return Err("inconsistent positional length units");
                }
            }
        }
        Ok(())
    }

    fn height(&self, p: &Problem<'_>) -> usize {
        let score = |i: usize| {
            let votes = self.height.scores(&p.quantities[i].local);
            votes[1] - votes[0]
        };
        (0..p.quantities.len())
            .map(|i| (i, score(i)))
            .max_by(|&(a, x), &(b, y)| {
                x.total_cmp(&y)
                    .then_with(|| self.height_positions[a].cmp(&self.height_positions[b]))
            })
            .expect("three operands for this plan")
            .0
    }

    pub(crate) fn solve(&self, dec: &DecimalExt<'_>, eq: &EquationSO3, text: &str) -> Answer {
        if let Some(answer) = eq.try_solve(dec, text) {
            return answer;
        }
        let p = Problem::read(text);
        let n = p.quantities.len();
        if n < 2 {
            return Err("expected at least two quantities");
        }
        let scores = self.plan.scores(&p.masked);
        // Do not let a generic numeric program erase a known dimensional contradiction.
        if n <= 3 && Lexicon::best(scores, 4).is_some_and(|p| p != Plan::Chain as usize) {
            Self::check_dimensions(&p)?;
        }
        let mut options = Vec::new();
        let value = |i: usize| p.quantities[i].value;
        for (plan, cost) in ranked(scores, 0.02) {
            let is = |kind: Plan| plan == kind as usize;
            if is(Plan::Chain) {
                if let Some(r) = self.chain(dec, &p, cost, true) {
                    options.push((r.cost + 0.10 * path_bend(&r.points), r.value, r.steps));
                }
                continue;
            }
            if (n != 2 || is(Plan::SumProductHalf)) && (n != 3 || !is(Plan::SumProductHalf)) {
                continue;
            }
            let area = || {
                Self::check_dimensions(&p)?;
                if is(Plan::SumProductHalf) {
                    let height = self.height(&p);
                    let mut edges = (0..n).filter(|&i| i != height);
                    let sum = closed_step(
                        dec,
                        Add,
                        value(edges.next().unwrap()),
                        value(edges.next().unwrap()),
                    )?;
                    let product = closed_step(dec, Mul, &sum, value(height))?;
                    closed_step(dec, Div, &product, "2")
                } else {
                    let product = closed_step(dec, Mul, value(0), value(1))?;
                    if is(Plan::HalfProduct) {
                        closed_step(dec, Div, &product, "2")
                    } else {
                        Ok(product)
                    }
                }
            };
            let label = format!("{plan:?} area program");
            if let Some(answer) = consider(area(), &label, true) {
                options.push((cost, answer, vec![label]));
            }
        }
        let (_, answer, steps) = options
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or("no closed calculation path")?;
        println!("[G5 branch closed] {steps:?} -> {answer}");
        Ok(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::super::decimal_ext::test_ring;
    use super::*;

    #[test]
    fn training_rejects_a_four_quantity_row_even_with_matching_labels() {
        let p = Problem::read("放入2盒，搬来3盒，取出1盒，再借走2盒，还剩多少盒？");
        assert_eq!(p.quantities.len(), 4);
        assert!(validate_training_arity(p.quantities.len(), 4).is_err());
        for &(text, ops, _) in CHAIN_LESSONS.iter().chain(CONTRAST_LESSONS) {
            assert!(
                validate_training_arity(Problem::read(text).quantities.len(), ops.len() + 1)
                    .is_ok()
            );
        }
    }

    #[test]
    fn positional_units_and_isolated_views() {
        let p = Problem::read("量了1匣材料和2枚扣子，又运来3匣配件，够用吗？");
        assert_eq!(
            [p.dimension(0, 1), p.dimension(0, 2), p.dimension(1, 2)],
            [1, 0, 1]
        );
        assert!(!p.quantities[0].local.contains("扣子"));
        assert!(!p.first_view().contains("又运来"));
        assert_eq!(Problem::read("3km与2m").dimension(0, 1), 1);
        assert_eq!(Problem::read("3、2").dimension(0, 1), 2);
    }

    #[test]
    fn invalid_calculation_paths_are_pruned_before_ranking() {
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        let huge = "9".repeat(32);
        let attempts = [
            (Div, "1", "3"),
            (Sub, "1", "2"),
            (Mul, huge.as_str(), "9"),
            (Div, "3", "1"),
        ];
        let survivors = attempts
            .iter()
            .filter_map(|&(op, a, b)| {
                consider(closed_step(&dec, op, a, b), "synthetic branch", false)
            })
            .collect::<Vec<_>>();
        assert_eq!(survivors, ["3"]);
        assert!(Unit::Single("匣")
            .advance(Add, &Unit::Single("枚"))
            .is_err());
    }

    #[test]
    fn recursive_chain_consumes_more_than_four_quantities() {
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        let room = MathG5::teach();
        let p = Problem::read(
            "原有8.4升清水，又添入4.8升，取出1.2升，再加上6升，平均分成3份，每份多少升？",
        );
        let route = room.chain(&dec, &p, 0., false).unwrap();
        assert_eq!(route.steps.len(), 4);
        assert_eq!(route.value, "6", "{:?}", route.steps);
    }

    #[test]
    fn learned_programs_compose_on_new_objects() {
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        let eq = EquationSO3::teach();
        let room = MathG5::teach();
        assert!(MathG5::gradient_error() < 1e-7);
        for (text, expected) in [
            ("一块平行四边形展板，底4.4米，高3米，面积多大？", "13.2"),
            ("三角形布标的底为4.2米，高为1.5米，面积是多少？", "3.15"),
            (
                "梯形水槽，高度是3米，上底4.5米，下底6.5米，求面积。",
                "16.5",
            ),
            ("一个梯形，上底与下底分别为4和6米，高5米，求面积。", "25"),
            ("每份0.6千克，共有3.6千克，可分多少份？", "6"),
            (
                "每捆有2.5千克藤料，买了8捆，又添了6千克，再均分成4份，每份多少？",
                "6.5",
            ),
            ("某数的4倍再减5等于7，求这个数。", "3"),
        ] {
            assert_eq!(
                room.solve(&dec, &eq, text).as_deref(),
                Ok(expected),
                "{text}"
            );
        }
        assert!(room
            .solve(&dec, &eq, "三角形的底为4厘米，高为2米，面积是多少？")
            .is_err());
    }
}
