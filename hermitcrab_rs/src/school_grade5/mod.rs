//! Fifth-grade branch over the frozen grade-four graduate.
pub(crate) mod bezier_thought;
mod curriculum;
pub(crate) mod decimal_ext;
pub(crate) mod equation_so3;
pub(crate) mod events;
mod exam;
pub(crate) mod hippo_generator;
pub(crate) mod math_g5;
pub(crate) mod relation_unfold;

use std::error::Error;
use std::fs;
use std::ops::Range;

use crate::school_grade1::is_cjk;
use crate::school_grade4::{graduate_grade1_to_4, recitation, textbook_windows};

use decimal_ext::DecimalExt;
use equation_so3::EquationSO3;
use events::{Narrative, Process};
use math_g5::MathG5;

pub(crate) const BOOKS: [&str; 6] = [
    "yw_g5_1",
    "yw_g5_2",
    "math_g5_1",
    "math_g5_2",
    "sci_g5_1",
    "sci_g5_2",
];

fn check_text(raw: &str) -> Result<usize, &'static str> {
    let count = raw.chars().filter(|&c| is_cjk(c)).count();
    if count < 1_000 {
        return Err("textbook has fewer than 1,000 readable Han characters");
    }
    Ok(count)
}

pub(crate) fn chapters(book: &str) -> Result<(Vec<String>, usize, String), Box<dyn Error>> {
    let path = format!("data/china_textbook/{book}");
    let raw = fs::read_to_string(format!("{path}.txt"))?;
    let count = check_text(&raw)?;
    let metadata = fs::read_to_string(format!("{path}.source"))?;
    let mut lines = metadata.lines();
    let edition = lines
        .next()
        .filter(|s| !s.trim().is_empty())
        .ok_or("missing textbook edition")?;
    let link = lines
        .next()
        .filter(|s| s.starts_with("https://raw.githubusercontent.com/TapXWorld/ChinaTextbook/"))
        .ok_or("missing textbook source provenance")?;
    let words = textbook_windows::windows(&raw);
    if words.is_empty() {
        return Err("textbook yielded no lesson windows".into());
    }
    Ok((words, count, format!("{edition} {link}")))
}

fn summaries(label: &str, chain: &bezier_thought::DynamicBezierChain) {
    let c23 = chain
        .raised
        .iter()
        .filter(|&&(a, b)| (a, b) == (2, 3))
        .count();
    let c34 = chain
        .raised
        .iter()
        .filter(|&&(a, b)| (a, b) == (3, 4))
        .count();
    println!(
        "[G5 Bezier {label}] frames={} raised 2→3={c23}, 3→4={c34}; V splits={}",
        chain.bits().len(),
        chain.splits
    );
}

pub(crate) fn run(curriculum_only: bool) -> Result<(), Box<dyn Error>> {
    let start = std::time::Instant::now();
    for (label, error) in [
        ("Bezier", bezier_thought::gradient_error()),
        ("event/reading", events::gradient_error()),
        ("equation", EquationSO3::gradient_error()),
        ("math routing", MathG5::gradient_error()),
        ("hippo chunk", hippo_generator::gradient_error()),
    ] {
        println!("[G5 gradient {label}] {error:.3e}");
        if !error.is_finite() || error >= 1e-7 {
            return Err(format!("{label} finite-difference gate failed").into());
        }
    }
    let mut frozen = graduate_grade1_to_4(false)?;
    let prefix = frozen.memory().clone();
    let old = (!curriculum_only).then(|| frozen.grade5_retake(&prefix, Some(prefix.rooms.len())));
    let mut bands = Vec::<Range<usize>>::new();
    for book in BOOKS {
        let (lines, count, source) = chapters(book)?;
        let low = frozen.memory().rooms.len();
        frozen.append_grade5_lines(&lines);
        let high = frozen.memory().rooms.len();
        if low == high {
            return Err(format!("no rooms appended from {book}").into());
        }
        println!(
            "[G5 book] {book} han={count} rooms=+{} {source}",
            high - low
        );
        bands.push(low..high);
    }
    frozen.verify_growth(&prefix, true)?;
    relation_unfold::audit(&frozen)?;
    let narrative = Narrative::teach(frozen.review_affect());
    let process = Process::teach(frozen.memory());
    let equation = EquationSO3::teach();
    let math = MathG5::teach();
    let decimal = DecimalExt::new(frozen.grade5_decimal());
    summaries("narrative", &narrative.chain);
    summaries("process", &process.chain);
    if curriculum_only {
        println!("[G5 curriculum only] no sealed grade-four or grade-five exam scored");
        return Ok(());
    }

    frozen.grade5_verify_old_courses()?;
    let end = prefix.rooms.len();
    let after = frozen.grade5_retake(frozen.memory(), Some(end));
    let mixed = frozen.grade5_retake(frozen.memory(), None);
    println!("[G5 Retake recall mixed diagnostic] {mixed:?}");
    let old = old.unwrap();
    println!(
        "[G5 Retake recall R@3] {old:?} -> {after:?}; old / new rooms={}/{}",
        prefix.rooms.len(),
        frozen.memory().rooms.len()
    );
    let retained = after == old;
    let mut recall = [0; 2];
    for (i, (questions, band)) in exam::RECITATION.iter().zip(bands).enumerate() {
        let (coarse, local) = recitation(frozen.memory(), 5, questions, band, true);
        println!(
            "[C17 {}] coarse R@3={}/2 local={}/2",
            BOOKS[i], coarse[1], local[1]
        );
        recall[0] += coarse[1];
        recall[1] += local[1];
    }
    let recall_total = exam::RECITATION.iter().map(|q| q.len()).sum::<usize>();
    println!(
        "[C17] coarse/local R@3={}/{recall_total} / {}/{recall_total}",
        recall[0], recall[1]
    );

    let trajectory_bits = (narrative.bits(), process.bits());
    let mut story_ok = 0;
    let mut story_total = 0;
    for (i, &(story, yes, no)) in exam::READING.iter().enumerate() {
        for (query, gold) in [(yes, true), (no, false)] {
            let (label, trace) = narrative.judge(story, query);
            story_ok += usize::from(label == gold);
            story_total += 1;
            if label != gold {
                let trace = trace.map(|(law, t)| (law, t.error, t.closure, t.step));
                println!("[C18a MISS {}] {query} got={label} expected={gold}; law/error/closure/step={trace:?}", i+1);
            }
        }
    }
    println!("[C18a] reading={story_ok}/{story_total}");
    let (l8, g5, total) = frozen.grade5_reading(|s, h| narrative.judge(s, h).0);
    println!("[C18a grade4 read-only] L8={l8}/{total}; SR-04/05 historical 15/24 and 14/24; trajectory={g5}/{total}");

    let mut process_ok = 0;
    let mut locations = 0;
    for (i, &(clean, at, corrupt)) in exam::PROCESS.iter().enumerate() {
        let mut broken = clean;
        broken[at] = corrupt;
        for (sequence, gold) in [(clean, true), (broken, false)] {
            let (got, t) = process
                .judge(&sequence)
                .ok_or("no process trajectory frame")?;
            process_ok += usize::from(got == gold);
            locations += usize::from(!gold && !got && t.step == at + 1);
            println!("[C18b item {}] expected={gold} got={got}; step {} peak={:.3} residual={:.3} closure={:.3}; corrupt location={:?}",i+1,t.step,t.peak,t.error,t.closure,(!gold).then_some(at+1));
        }
    }
    println!(
        "[C18b] sequences={process_ok}/{}; correctly rejected and localized={locations}/{}",
        exam::PROCESS.len() * 2,
        exam::PROCESS.len()
    );

    let mut decimal_ok = 0;
    for &(a, b, division, gold) in exam::DECIMALS {
        let answer = if division {
            decimal.div(a, b)
        } else {
            decimal.mul(a, b)
        };
        decimal_ok += usize::from(answer.as_deref() == Ok(gold));
        if answer.as_deref() != Ok(gold) {
            println!(
                "[C19a MISS] {a} {} {b} => {answer:?}; expected {gold}",
                if division { "÷" } else { "×" }
            );
        }
    }
    println!(
        "[C19a] DecimalSO3 multiply/divide={decimal_ok}/{}",
        exam::DECIMALS.len()
    );
    let (mut eq_ok, mut sym_ok, mut sym_total) = (0, 0, 0);
    for &(raw, gold) in exam::EQUATIONS {
        let answer = equation.solve(&decimal, raw);
        let hit = answer.as_deref() == Ok(gold);
        eq_ok += usize::from(hit);
        if raw.is_ascii() {
            sym_ok += usize::from(hit);
            sym_total += 1;
        }
        if !hit {
            println!("[C19b MISS] {raw} => {answer:?}; expected {gold}");
        }
    }
    println!(
        "[C19b] inverse and forward closure={eq_ok}/{}; symbolic={sym_ok}/{sym_total}",
        exam::EQUATIONS.len()
    );
    let (mut math_ok, mut combo_ok, mut combo_total) = (0, 0, 0);
    for &(raw, gold, combo) in exam::MATH {
        let answer = math.solve(&decimal, &equation, raw);
        let hit = answer.as_deref() == Ok(gold);
        math_ok += usize::from(hit);
        combo_total += usize::from(combo);
        combo_ok += usize::from(combo && hit);
        if !hit {
            println!("[C19c MISS] {raw} => {answer:?}; expected {gold}; novel-combination={combo}");
        }
    }
    println!(
        "[C19c] application/area={math_ok}/{}; novel combinations={combo_ok}/{combo_total}",
        exam::MATH.len()
    );
    if trajectory_bits != (narrative.bits(), process.bits()) {
        return Err("read-only scoring wrote a trajectory frame".into());
    }
    frozen.verify_growth(&prefix, true)?;
    let targets = retained
        && recall[1] * 100 >= recall_total * 90
        && story_ok * 100 >= story_total * 85
        && process_ok * 16 >= exam::PROCESS.len() * 2 * 14
        && decimal_ok == exam::DECIMALS.len()
        && eq_ok * 100 >= exam::EQUATIONS.len() * 90
        && sym_ok == sym_total
        && math_ok * 100 >= exam::MATH.len() * 85;
    println!(
        "[Grade 5] {}; inherited recall non-regression={retained}; frozen bit audit passed; {:.3}s",
        if targets {
            "course targets met"
        } else {
            "course targets not all met"
        },
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::school_grade1::TextbookMemoryOrgan1;
    use crate::school_grade4::audit::MemoryPrefix;

    #[test]
    fn old_recall_scope_preserves_candidates_and_scores() {
        let mut memory = TextbookMemoryOrgan1::new(19);
        for phrase in [
            "池塘的荷叶长得很大。",
            "门外的风轻轻吹动树枝。",
            "桌上的草稿本写满了字。",
            "远处的山峰覆盖着白雪。",
            "院子中的花朵开了。",
        ] {
            memory.store_lesson_line(phrase);
        }
        let end = memory.rooms.len();
        let query = "池塘 荷叶";
        let prior = memory.recall_top_k_scoped(query, 3, Some(end));
        assert!(!prior.is_empty());
        for _ in 0..28 {
            memory.store_lesson_line("池塘的荷叶长得很大，夕阳落在荷叶上。");
        }
        let after = memory.recall_top_k_scoped(query, 3, Some(end));
        let bits = |rows: Vec<(usize, f64)>| {
            rows.into_iter()
                .map(|(i, s)| (i, s.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(prior), bits(after));
    }

    #[test]
    fn verifies_append_only_text_and_posting_bits() {
        let mut memory = TextbookMemoryOrgan1::new(0x451);
        memory.store_lesson_line("种子躺在松软的泥土里面。");
        let old = MemoryPrefix::capture(&memory);
        memory.store_lesson_line("泥土里的种子后来长出了小叶。");
        assert!(old.verify(&memory).is_ok());
        memory.rooms[0].e1[0] = f64::from_bits(memory.rooms[0].e1[0].to_bits() ^ 1);
        assert!(old.verify(&memory).is_err());
        assert!(check_text(&"。<garbled>".repeat(2000)).is_err());
    }
}
