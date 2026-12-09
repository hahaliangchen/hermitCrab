//! Number-anchored Chinese application routes with a learned operator cascade.
use crate::school_grade4::number_spans;

use super::{
    decimal_ext::DecimalExt,
    equation_so3::{EquationSO3, Lexicon},
};

type Answer = Result<String, &'static str>;

#[derive(Clone, Copy)]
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
    (
        "每袋饲料3.2千克，买来5袋，用去2千克，再均分成4份，每份多少？",
        &[Mul, Sub, Div],
        false,
    ),
    (
        "每盒水彩笔2.8元，买了8盒，再加上1.6元包装费，平均由3人分摊，每人付多少钱？",
        &[Mul, Add, Div],
        false,
    ),
    (
        "24千克果料平均分给6人，每人另领1.5千克，每人又用了0.8千克，还剩多少？",
        &[Div, Add, Sub],
        false,
    ),
    (
        "甲车每小时走9.8千米，行驶4小时，又向前行5.6千米，随后倒退2千米，离起点多远？",
        &[Mul, Add, Sub],
        false,
    ),
    (
        "每瓶有2.5升清洁液，买了6瓶，再增加4升，清洗用掉7升，最后剩多少？",
        &[Mul, Add, Sub],
        false,
    ),
    (
        "有72千克糖，按每箱4千克装好，每箱卖7元，还要扣除6元运费，实收多少？",
        &[Div, Mul, Sub],
        false,
    ),
    (
        "仓库原有14.5吨煤，又运进8.5吨，再卖出3吨，剩下的平均分给4处，每处多少？",
        &[Add, Sub, Div],
        false,
    ),
    (
        "有36块磁铁，取走4块，均分给8组，每组另得2块，现在每组几块？",
        &[Sub, Div, Add],
        false,
    ),
];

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

pub(super) struct MathG5 {
    plan: Lexicon,
    first: Lexicon,
    next: Lexicon,
    cascade: [Lexicon; 4],
    order: Lexicon,
    division_role: Lexicon,
    height: Lexicon,
    dimensions: [[usize; 3]; 4],
    height_positions: [usize; 3],
}

impl MathG5 {
    pub(super) fn teach() -> Self {
        let mut room = Self {
            plan: Lexicon::default(),
            first: Lexicon::default(),
            next: Lexicon::default(),
            order: Lexicon::default(),
            division_role: Lexicon::default(),
            height: Lexicon::default(),
            cascade: std::array::from_fn(|_| Lexicon::default()),
            dimensions: [[0; 3]; 4],
            height_positions: [0; 3],
        };
        for &(text, ops, reverse) in CHAIN_LESSONS {
            let p = Problem::read(text);
            assert_eq!(p.quantities.len(), ops.len() + 1);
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
                room.cascade[ops[i] as usize].teach(&quantity.local, op as usize);
            }
        }
        for &(text, plan, height) in SHAPE_LESSONS {
            let p = Problem::read(text);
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

    pub(super) fn gradient_error() -> f64 {
        Lexicon::gradient_error()
    }

    fn initial(&self, p: &Problem<'_>, view: &str) -> Option<Op> {
        let dim = p.dimension(0, 1);
        let mut scores = self.first.scores(view);
        for (score, counts) in scores.iter_mut().zip(self.dimensions) {
            // Smoothed positional equality evidence changes the relative strength of text votes.
            // It cannot select an operation in the absence of learned text evidence.
            let count: usize = counts.iter().sum();
            *score *= 0.5 + (counts[dim] as f64 + 1.0) / (count as f64 + 3.0);
        }
        Lexicon::best(scores, 4).map(|i| Op::ALL[i])
    }

    fn chain(&self, dec: &DecimalExt<'_>, p: &Problem<'_>) -> Answer {
        let view = p.first_view();
        let op = self.initial(p, &view).ok_or("uncertain first operation")?;
        let (mut a, mut b) = (p.quantities[0].value, p.quantities[1].value);
        if matches!(op, Div) {
            let contrast =
                |scores: [f64; 4]| (scores[0] - scores[1]) / (1.0 + scores[0] + scores[1]);
            let first = contrast(self.division_role.scores(&p.quantities[0].local));
            let second = contrast(self.division_role.scores(&p.quantities[1].local));
            if second - first > contrast(self.order.scores(&view)) {
                (a, b) = (b, a);
            }
        }
        let mut result = op.run(dec, a, b)?;
        let mut previous = op as usize;
        for quantity in &p.quantities[2..] {
            let general = self.next.scores(&quantity.local);
            let conditioned = self.cascade[previous].scores(&quantity.local);
            let scores = std::array::from_fn(|i| general[i] + 0.35 * conditioned[i]);
            let next = Lexicon::best(scores, 4).ok_or("uncertain follow-up operation")?;
            result = Op::ALL[next].run(dec, &result, quantity.value)?;
            previous = next;
        }
        Ok(result)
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

    pub(super) fn solve(&self, dec: &DecimalExt<'_>, eq: &EquationSO3, text: &str) -> Answer {
        if let Some(answer) = eq.try_solve(dec, text) {
            return answer;
        }
        let p = Problem::read(text);
        let mut scores = self.plan.scores(&p.masked);
        match p.quantities.len() {
            0 | 1 => return Err("expected at least two quantities"),
            2 => scores[Plan::SumProductHalf as usize] = 0.0,
            3 => {
                scores[Plan::Product as usize] = 0.0;
                scores[Plan::HalfProduct as usize] = 0.0;
            }
            _ => return self.chain(dec, &p),
        }
        let plan = Lexicon::best(scores, 4).unwrap_or(Plan::Chain as usize);
        let value = |i: usize| p.quantities[i].value;
        match plan {
            i if i == Plan::Product as usize || i == Plan::HalfProduct as usize => {
                Self::check_dimensions(&p)?;
                let product = dec.mul(value(0), value(1))?;
                if i == Plan::HalfProduct as usize {
                    dec.div(&product, "2")
                } else {
                    Ok(product)
                }
            }
            i if i == Plan::SumProductHalf as usize => {
                Self::check_dimensions(&p)?;
                let height = self.height(&p);
                let mut edges = (0..3).filter(|&i| i != height);
                let sum = dec.add(value(edges.next().unwrap()), value(edges.next().unwrap()))?;
                let product = dec.mul(&sum, value(height))?;
                dec.div(&product, "2")
            }
            _ => self.chain(dec, &p),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::decimal_ext::test_ring;
    use super::*;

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
