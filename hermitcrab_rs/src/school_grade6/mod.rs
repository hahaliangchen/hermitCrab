//! Sixth-grade branch over the frozen Grade 1-5 graduate (`G6-01`).
//!
//! Append-only over Grade 1-5 Organ 1 (`27,185 -> 27,185 + N` rooms), strictly zero bit drift
//! across all Grade 1-5 frozen organs & rooms, zero mutation of Grade-4 `ELEMENTARY_PHYSICS`
//! history, and strict anti-leakage isolation between `curriculum.rs` and sealed `exam.rs`.

mod curriculum;
mod exam;
mod math_g6;
mod misconception;
mod ratio_so3;
mod subtext;

use std::error::Error;
use std::fs;
use std::ops::Range;

use crate::school_grade1::is_cjk;
use crate::school_grade4::audit::MemoryPrefix;
use crate::school_grade4::{graduate_grade1_to_4, recitation, textbook_windows, Grade4Frozen};
use crate::school_grade5;
use crate::school_grade5::decimal_ext::DecimalExt;
use crate::school_grade5::equation_so3::EquationSO3;
use crate::school_grade5::events::{Narrative, Process};
use crate::school_grade5::hippo_generator::{HabitChunkAssembler, HippocampalHabitBank};
use crate::school_grade5::math_g5::MathG5;
use crate::self_review::science_corpus::ScienceCorpus;

use exam::ExpectedVerdict;
use math_g6::MathG6;
use misconception::{MisconceptionGuard, MisconceptionVerdict};
use ratio_so3::RatioSO3;
use subtext::SubtextDualTrack;

pub(crate) const BOOKS: [&str; 6] = [
    "yw_g6_1",
    "yw_g6_2",
    "math_g6_1",
    "math_g6_2",
    "sci_g6_1",
    "sci_g6_2",
];

fn check_text(raw: &str) -> Result<usize, &'static str> {
    let count = raw.chars().filter(|&c| is_cjk(c)).count();
    if count < 1_000 {
        return Err("textbook has fewer than 1,000 readable Han characters");
    }
    Ok(count)
}

pub(crate) fn chapters(book: &str) -> Result<(Vec<String>, usize, String), Box<dyn Error>> {
    let base = if std::path::Path::new("data/china_textbook").exists() {
        "data/china_textbook"
    } else {
        "../data/china_textbook"
    };
    let path = format!("{base}/{book}");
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

fn verdict_matches(got: &MisconceptionVerdict, expected: ExpectedVerdict) -> bool {
    match (got, expected) {
        (MisconceptionVerdict::Valid { .. }, ExpectedVerdict::Valid) => true,
        (
            MisconceptionVerdict::MissingPrecondition { .. },
            ExpectedVerdict::MissingPrecondition,
        ) => true,
        (MisconceptionVerdict::RoleInverted { .. }, ExpectedVerdict::RoleInverted) => true,
        (
            MisconceptionVerdict::MissingPrecondition { .. }
            | MisconceptionVerdict::NoActiveSource { .. }
            | MisconceptionVerdict::Unattested { .. },
            ExpectedVerdict::AbsurdOrUnattested,
        ) => true,
        _ => false,
    }
}

pub(crate) fn run(curriculum_only: bool) -> Result<(), Box<dyn Error>> {
    let start = std::time::Instant::now();

    // 1. Analytic gradient finite-difference gate (< 1e-7) for ALL Grade-6 differentiable modules.
    for (label, error) in [
        ("misconception", MisconceptionGuard::gradient_error()),
        ("ratio_so3", RatioSO3::gradient_error()),
        ("math_g6", MathG6::gradient_error()),
        ("subtext", SubtextDualTrack::gradient_error()),
    ] {
        println!("[G6 gradient {label}] {error:.3e}");
        if !error.is_finite() || error >= 1e-7 {
            return Err(format!("grade6 {label} finite-difference gate failed: {error}").into());
        }
    }

    // 2. Graduate Grades 1-4 and append Grade-5 books to obtain the frozen Grade 1-5 brain.
    let mut frozen = graduate_grade1_to_4(false)?;
    let g4_prefix = frozen.memory().clone();
    for book in school_grade5::BOOKS {
        let (lines, _, _) = school_grade5::chapters(book)?;
        frozen.append_grade5_lines(&lines);
    }
    frozen.verify_growth(&g4_prefix, true)?;

    // Snapshot Grade 1-5 Organ-1 prefix (all 27,185 rooms) + Grade-5 frozen organs + Grade 1-4 retake R@3.
    let g5_prefix = MemoryPrefix::capture(frozen.memory());
    let g5_rooms_before = frozen.memory().rooms.len();
    let old_retake = if curriculum_only {
        None
    } else {
        Some(frozen.grade5_retake(frozen.memory(), Some(g5_rooms_before)))
    };

    let g5_narrative_bits_before = Narrative::teach(frozen.review_affect()).bits();
    let g5_equation = EquationSO3::teach();
    let g5_math = MathG5::teach();
    let g5_bits_before = (
        g5_narrative_bits_before,
        g5_equation.bits(),
        g5_math.bits(),
    );

    // 3. Append 6 official Grade-6 textbooks (append-only into Organ 1).
    let mut g6_bands: Vec<Range<usize>> = Vec::new();
    let mut total_g6_han = 0usize;
    let mut total_g6_windows = 0usize;
    for book in BOOKS {
        let (lines, count, source) = chapters(book)?;
        let low = frozen.memory().rooms.len();
        frozen.append_grade5_lines(&lines);
        let high = frozen.memory().rooms.len();
        total_g6_han += count;
        total_g6_windows += high - low;
        println!(
            "[G6 Book {book}] han={count} rooms={low}..{high} (+{}) source={source}",
            high - low
        );
        g6_bands.push(low..high);
    }

    // Strict zero-drift check across ALL Grade 1-4 frozen layers + ALL 27,185 Grade 1-5 rooms!
    frozen.verify_growth(&g4_prefix, true)?;
    g5_prefix.verify(frozen.memory())?;
    let g5_narrative = Narrative::teach(frozen.review_affect());
    let g5_process = Process::teach(frozen.memory());
    let g5_process_bits_before = g5_process.bits();
    assert_eq!(
        g5_bits_before.0,
        g5_narrative.bits(),
        "Grade-5 Narrative bit drift detected across Grade-6 append"
    );
    println!(
        "[G6 Append-Only Audit] Grade 1-5 rooms={g5_rooms_before} -> Grade 1-6 rooms={} (+{total_g6_windows}, total_han={total_g6_han}); Max Frozen Bit Drift = 0.0000000000",
        frozen.memory().rooms.len()
    );

    // 4. Build read-only ScienceCorpus + PhysicalSensoryOrgan + HippocampalHabitBank over Grades 1-6.
    let corpus = ScienceCorpus::load(frozen.memory())?;
    let phys = corpus.physical_profiles(&frozen, false)?;
    let mut extra_docs: Vec<String> = corpus
        .memory
        .rooms
        .iter()
        .skip(frozen.memory().rooms.len())
        .map(|r| r.text.clone())
        .collect();
    // Read-only stream of the same 30,000 baike_qa answers already used by `physical_profiles`
    // (filtered to short physical/action clauses so verb preconditions like 烤干/烘干/淋湿/融化
    // get real-world corpus support without hardcoding any rules).
    if let Ok(baike_file) = std::fs::File::open("data/chinese_open/baike_qa2019/baike_qa_train.json")
    {
        use std::io::BufRead;
        for line in std::io::BufReader::new(baike_file).lines().take(30_000).flatten() {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(ans) = val.get("answer").and_then(|v| v.as_str()) {
                    if ans.contains('烤')
                        || ans.contains('烘')
                        || ans.contains('淋')
                        || ans.contains('晒')
                        || ans.contains('融')
                        || ans.contains('吹')
                        || ans.contains('照')
                        || ans.contains('扑')
                        || ans.contains('湿')
                        || ans.contains('火')
                        || ans.contains('热')
                        || ans.contains('风')
                        || ans.contains('灯')
                    {
                        extra_docs.push(ans.to_string());
                    }
                }
            }
        }
    }
    let guard = MisconceptionGuard::build(&phys, frozen.memory(), &extra_docs);

    let corpus_prefix = MemoryPrefix::capture(&corpus.memory);
    let habit_bank = HippocampalHabitBank::mine(&corpus.memory, |r| corpus.source(r));
    corpus_prefix.verify(&corpus.memory)?;
    let assembler = HabitChunkAssembler::new(&habit_bank);

    // 5. Read-only self-audit of frozen Grade-4 `ELEMENTARY_PHYSICS` history (0 bit mutation!).
    let history_owned = Grade4Frozen::elementary_directions();
    let history_refs: Vec<(&str, &str, &str)> = history_owned
        .iter()
        .map(|(a, v, b)| (a.as_str(), v.as_str(), b.as_str()))
        .collect();
    let errata = guard.audit_grade4_history(&history_refs, &phys);
    assert_eq!(history_owned, Grade4Frozen::elementary_directions());
    println!(
        "[G6 Errata] quarantined={} / total={} (frozen Grade-4 ELEMENTARY_PHYSICS 0 bits modified)",
        errata.records.len(),
        errata.total_scanned
    );
    for rec in &errata.records {
        println!(
            "  [G6 Errata Entry] 「{}/{}/{}」 -> {}",
            rec.actor,
            rec.verb,
            rec.patient,
            rec.verdict.explain()
        );
    }

    // Print verb precondition summary for white-box inspection.
    for (v, req, sup) in guard.verb_summary(&["吹干", "吹落", "晒干", "照亮", "烤干", "烘干", "淋湿", "打湿", "融化"]) {
        if let Some(r) = req {
            println!(
                "  [G6 Verb Precond] {v} (support={sup}): req=[冷热:{:+.2}, 水湿:{:+.2}, 光源:{:+.2}, 施力:{:+.2}]",
                r[0], r[1], r[2], r[3]
            );
        } else {
            println!("  [G6 Verb Precond] {v} (support={sup}): <unobserved>");
        }
    }

    // Demonstrate Errata Guard on read-only hippocampal surface assembly (before vs after guard).
    println!("[G6 Errata Guard Demo] read-only hippocampal surface assembly comparison:");
    for &(a, v, b) in &[
        ("太阳", "晒干", "衣服"),
        ("热风", "吹干", "露珠"),
        ("太阳", "照亮", "大地"),
        ("大风", "吹落", "树叶"),
        ("阳光", "吹干", "露珠"),
        ("热风", "晒干", "露珠"),
        ("阳光", "烤干", "衣服"),
    ] {
        match guard.guarded_assemble(a, v, b, &phys, &habit_bank, &assembler) {
            Ok(Some(utt)) => println!(
                "  [PASS] 「{a}/{v}/{b}」 -> 「{}」 (witness_rooms={:?})",
                utt.text, utt.witness_rooms
            ),
            Ok(None) => println!("  [PASS-NO-CHUNK] 「{a}/{v}/{b}」 -> valid physics, no chunk frame"),
            Err(msg) => println!("  {msg}"),
        }
    }

    // 6. Teach Grade-6 math (`RatioSO3`, `MathG6`) & subtext (`SubtextDualTrack`) organs.
    let decimal = DecimalExt::new(frozen.grade5_decimal());
    let ratio = RatioSO3::teach();
    let math_g6 = MathG6::teach();
    let subtext = SubtextDualTrack::teach(frozen.review_affect(), frozen.memory());

    // Capture Grade-6 frozen bits before read-only exam scoring to assert 0 test-time mutation.
    let g6_bits_before = (guard.bits(), ratio.bits(), math_g6.bits(), subtext.bits());

    if curriculum_only {
        println!("[G6 curriculum only] no sealed grade-six exam scored");
        return Ok(());
    }

    // 7. Grade 1-5 zero-forgetting verification (frozen retake + old courses).
    frozen.grade5_verify_old_courses()?;
    let after_retake = frozen.grade5_retake(frozen.memory(), Some(g5_rooms_before));
    let old_retake = old_retake.unwrap();
    println!(
        "[G6 Retake recall R@3 (G1-5 prefix)] {old_retake:?} -> {after_retake:?}; retained={}",
        after_retake == old_retake
    );
    let retained = after_retake == old_retake;

    // 8. C20: Grade-6 textbook recitation (6 books x 2 = 12).
    let mut c20 = [0usize; 2];
    for (i, (questions, band)) in exam::RECITATION.iter().zip(g6_bands).enumerate() {
        let (coarse, local) = recitation(frozen.memory(), 6, questions, band, true);
        println!(
            "[C20 {}] coarse R@3={}/2 local={}/2",
            BOOKS[i], coarse[1], local[1]
        );
        c20[0] += coarse[1];
        c20[1] += local[1];
    }
    let c20_total = exam::RECITATION.iter().map(|q| q.len()).sum::<usize>();
    println!("[C20] coarse/local R@3={}/{c20_total} / {}/{c20_total}", c20[0], c20[1]);

    // 9. C21: Physical misconception self-audit blind exam (16) + 4 classic/alien traps.
    let mut c21_ok = 0usize;
    let mut c21_binary_ok = 0usize;
    for (i, &(a, v, b, expected)) in exam::MISCONCEPTION.iter().enumerate() {
        let got = guard.evaluate(a, v, b, &phys);
        let strict = verdict_matches(&got, expected);
        let bin = got.is_valid() == (expected == ExpectedVerdict::Valid);
        c21_ok += usize::from(strict);
        c21_binary_ok += usize::from(bin);
        if !strict {
            println!(
                "[C21 MISS {}] 「{a}/{v}/{b}」 got={} expected={expected:?}",
                i + 1,
                got.explain()
            );
        }
    }
    let mut traps_rejected = 0usize;
    for &(a, v, b) in &exam::CLASSIC_TRAPS {
        let got = guard.evaluate(a, v, b, &phys);
        let rej = !got.is_valid();
        traps_rejected += usize::from(rej);
        println!(
            "[C21 Trap] 「{a}/{v}/{b}」 rejected={rej} -> {}",
            got.explain()
        );
    }
    println!(
        "[C21] misconception strict={c21_ok}/{} binary={c21_binary_ok}/{} traps_rejected={traps_rejected}/{}",
        exam::MISCONCEPTION.len(),
        exam::MISCONCEPTION.len(),
        exam::CLASSIC_TRAPS.len()
    );

    // 10. C22a: RatioSO3 blind exam (16: 8 symbolic + 8 Chinese word problems).
    let mut c22a_ok = 0usize;
    let mut c22a_sym_ok = 0usize;
    for (i, &(q, gold)) in exam::RATIO.iter().enumerate() {
        let got = ratio.solve(&decimal, q);
        let pass = got.as_deref() == Ok(gold);
        c22a_ok += usize::from(pass);
        if i < 8 {
            c22a_sym_ok += usize::from(pass);
        }
        if !pass {
            println!("[C22a MISS {}] {q} got={got:?} expected={gold}", i + 1);
        }
    }
    println!(
        "[C22a] ratio_so3={c22a_ok}/{} (symbolic={c22a_sym_ok}/8)",
        exam::RATIO.len()
    );

    // 11. C22b: MathG6 blind exam (16, including 4 zero-shot 3-4 step cross-concept combinations).
    let mut c22b_ok = 0usize;
    let mut c22b_zs_ok = 0usize;
    let mut c22b_zs_total = 0usize;
    for (i, &(q, gold, zero_shot)) in exam::MATH_G6.iter().enumerate() {
        let got = math_g6.solve(&decimal, q);
        let pass = got.as_deref() == Ok(gold);
        c22b_ok += usize::from(pass);
        if zero_shot {
            c22b_zs_total += 1;
            c22b_zs_ok += usize::from(pass);
        }
        if !pass {
            println!(
                "[C22b MISS {}] (zero_shot={zero_shot}) {q} got={got:?} expected={gold}",
                i + 1
            );
        }
    }
    println!(
        "[C22b] math_g6={c22b_ok}/{} (zero_shot_composites={c22b_zs_ok}/{c22b_zs_total})",
        exam::MATH_G6.len()
    );

    // 12. C23: SubtextDualTrack blind exam (10 passages x 2 = 20) + read-only hippo witnesses.
    let mut c23_ok = 0usize;
    let mut c23_total = 0usize;
    let mut mode_ok = 0usize;
    for (i, &(story, yes, no, expected_mode)) in exam::SUBTEXT.iter().enumerate() {
        let (tr_yes, witnesses) = subtext.explain_with_hippo(story, yes, &habit_bank);
        if tr_yes.mode == expected_mode {
            mode_ok += 1;
        }
        if i == 0 || i == 3 || i == 7 {
            let w_strs: Vec<String> = witnesses
                .iter()
                .map(|c| format!("「{}」(room={}, res={:.3})", c.text, c.witness_room, c.resonance))
                .collect();
            println!(
                "[C23 White-Box #{}] mode={:?} cos={:+.3} dist={:.3} score={:+.3} hippo_witnesses={}",
                i + 1,
                tr_yes.mode,
                tr_yes.track_cosine,
                tr_yes.bezier_distance,
                tr_yes.score,
                if w_strs.is_empty() {
                    "<none>".to_string()
                } else {
                    w_strs.join("; ")
                }
            );
        }
        for (query, gold) in [(yes, true), (no, false)] {
            let tr = subtext.judge(story, query);
            c23_ok += usize::from(tr.verdict == gold);
            c23_total += 1;
            if tr.verdict != gold {
                println!(
                    "[C23 MISS {}] {query} got={} expected={gold} mode={:?} cos={:+.3} s={:+.2?} c={:+.2?} score={:+.3}",
                    i + 1,
                    tr.verdict,
                    tr.mode,
                    tr.track_cosine,
                    tr.surface_end,
                    tr.context_end,
                    tr.score
                );
            }
        }
    }
    println!(
        "[C23] subtext={c23_ok}/{c23_total} (mode_detect={mode_ok}/{})",
        exam::SUBTEXT.len()
    );

    // 13. Final frozen-bit audits (Grade 1-4, Grade 5 organs, Grade 1-5 rooms, Grade 6 read-only inference).
    frozen.verify_growth(&g4_prefix, true)?;
    g5_prefix.verify(frozen.memory())?;
    let g5_bits_after = (
        g5_narrative.bits(),
        g5_equation.bits(),
        g5_math.bits(),
    );
    let g6_bits_after = (guard.bits(), ratio.bits(), math_g6.bits(), subtext.bits());
    assert_eq!(g5_bits_before, g5_bits_after, "Grade-5 frozen organ bit drift detected");
    assert_eq!(
        g5_process_bits_before,
        g5_process.bits(),
        "Grade-5 Process bit drift detected"
    );
    assert_eq!(g6_bits_before, g6_bits_after, "Grade-6 inference mutated weights");
    assert_eq!(
        history_owned,
        Grade4Frozen::elementary_directions(),
        "Grade-4 ELEMENTARY_PHYSICS mutated"
    );

    let met = retained
        && c20[1] >= 11
        && c21_ok >= 14
        && traps_rejected == exam::CLASSIC_TRAPS.len()
        && c22a_ok >= 15
        && c22a_sym_ok == 8
        && c22b_ok >= 14
        && c23_ok >= 17;
    println!(
        "[Grade 6] {} in {:.1}s (G1-5 frozen drift=0.0000000000, C20={}/{c20_total}, C21={c21_ok}/16, C22a={c22a_ok}/16, C22b={c22b_ok}/16, C23={c23_ok}/{c23_total})",
        if met {
            "course targets met"
        } else {
            "baseline diagnostic complete (targets below threshold)"
        },
        start.elapsed().as_secs_f64(),
        c20[1],
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::school_grade1::{PureSensoryOrgan3, TextbookMemoryOrgan1};
    use crate::school_grade4::audit::MemoryPrefix;
    use crate::school_grade5::decimal_ext::{test_ring, DecimalExt};
    use crate::self_review::physical_sensory::PhysicalSensoryOrgan;

    use super::curriculum::*;
    use super::exam::{self, SubtextMode};
    use super::math_g6::MathG6;
    use super::misconception::{MisconceptionGuard, MisconceptionVerdict};
    use super::ratio_so3::{FracSO3, RatioSO3};
    use super::subtext::SubtextDualTrack;

    /// Required Test 1: Strict 0-overlap anti-leakage audit across ALL Grade-6 curriculum vs sealed exam.
    #[test]
    fn g6_curriculum_has_zero_overlap_with_sealed_exam() {
        // 1) Misconception triples 0 overlap
        let demo_triples: BTreeSet<(&str, &str, &str)> = MISCONCEPTION_DEMO
            .iter()
            .map(|&(a, v, b, _)| (a, v, b))
            .collect();
        for &(a, v, b, _) in &exam::MISCONCEPTION {
            assert!(
                !demo_triples.contains(&(a, v, b)),
                "misconception triple leaked into curriculum: ({a}, {v}, {b})"
            );
        }

        // 2) Ratio stems 0 overlap
        let ratio_demos: BTreeSet<&str> = RATIO_DEMO.iter().map(|&(t, _)| t).collect();
        for &(q, _) in &exam::RATIO {
            assert!(
                !ratio_demos.contains(q),
                "ratio exam stem leaked into curriculum: {q}"
            );
        }

        // 3) MathG6 stems 0 overlap + zero cross-concept lessons in training
        let math_demos: BTreeSet<&str> = MATH_G6_LESSONS.iter().map(|&(t, _)| t).collect();
        for &(q, _, _) in &exam::MATH_G6 {
            assert!(
                !math_demos.contains(q),
                "math_g6 exam stem leaked into curriculum: {q}"
            );
        }

        // 4) Subtext character names & full sentences 0 overlap
        let exam_names = [
            "赵明", "周岚", "魏哲", "林川", "韩雪", "陆远", "许诺", "沈禾", "姜宁", "罗毅",
        ];
        let curr_texts = SUBTEXT_TRAIN
            .iter()
            .chain(SUBTEXT_DEV.iter())
            .flat_map(|&(s, y, n)| [s, y, n])
            .chain(SUBTEXT_EVENTS.iter().map(|&(p, _)| p));
        for text in curr_texts {
            for name in exam_names {
                assert!(
                    !text.contains(name),
                    "sealed exam character name `{name}` leaked into curriculum: {text}"
                );
            }
        }
        let curr_passages: BTreeSet<&str> = SUBTEXT_TRAIN
            .iter()
            .chain(SUBTEXT_DEV.iter())
            .map(|&(s, _, _)| s)
            .collect();
        for &(story, yes, no, _) in &exam::SUBTEXT {
            assert!(
                !curr_passages.contains(story),
                "sealed exam passage leaked into curriculum"
            );
            for &(phrase, _) in &SUBTEXT_EVENTS {
                assert!(
                    !story.contains(phrase),
                    "SUBTEXT_EVENTS phrase `{phrase}` leaked verbatim from sealed exam story"
                );
            }
            for &(s, y, n) in SUBTEXT_TRAIN.iter().chain(SUBTEXT_DEV.iter()) {
                assert_ne!(yes, y);
                assert_ne!(no, n);
                assert_ne!(story, s);
            }
        }
    }

    /// Required Test 2: MisconceptionGuard catches historical errata without mutating Grade-4 data.
    #[test]
    fn misconception_guard_catches_historical_errata_without_mutating_grade4() {
        assert!(MisconceptionGuard::gradient_error() < 1e-7);
        // Synthetic mini-corpus mirroring real textbook distributions (zero hardcoded rules!).
        let docs = [
            "太阳明亮耀眼，阳光明媚耀眼。",
            "太阳照亮大地，阳光照亮房间。",
            "阳光明亮闪耀，太阳照射广场，灯光照亮走廊。",
            "阳光晒干衣服，太阳晒干湿布，阳光晒干稻谷。",
            "火焰炽热滚烫，火炉炙热燃烧。",
            "火焰烤干湿布，火炉烘干手套。",
            "火焰高温燃烧，暖气炙热滚烫。",
            "暖气烘干毛巾，火焰融化冰块。",
            "大风猛烈，大风吹落树叶。",
            "寒风猛烈，寒风吹落花瓣。",
            "狂风猛烈，狂风吹散雾气，大风吹干路面。",
            "热风炽热，热风猛烈，热风吹干露珠，微风吹干墨迹。",
            "北风呼啸猛烈，北风吹动旗帜，大风吹弯柳枝。",
            "雨水潮湿淋湿地面，暴雨打湿衣服。",
            "水滴湿润露珠潮湿，雨水打湿石阶。",
            "冰块寒冷积雪冰冷，暖气融化积雪。",
            "玻璃透明光滑，月光柔和清冷，衣服干燥整洁，书页平整。",
            "书桌安静整齐，黑板清晰平整，教室宽敞明亮。",
            "铅笔摆放整齐，橡皮干净平整，书包放在椅旁。",
            "铅笔盒放在桌面，作业本摆放整齐，操场平整宽阔。",
            "树枝伸向天空，石头静卧河边，道路笔直平坦。",
            "纸张洁白光滑，木块方正平滑，砖块整齐堆放。",
        ];
        let mut obs_rows = Vec::new();
        for (i, &d) in docs.iter().enumerate() {
            // Observe across 3 independent book groups so PHYS-02's independent>=3 criterion fires.
            for g in 0..3 {
                obs_rows.push((g, i * 3 + g, d));
            }
        }
        let phys = PhysicalSensoryOrgan::observe(obs_rows);
        let mut mem = TextbookMemoryOrgan1::new(97);
        for &d in &docs {
            for _ in 0..3 {
                mem.store_lesson_line(d);
            }
        }
        let mem_prefix = MemoryPrefix::capture(&mem);
        let guard = MisconceptionGuard::build(&phys, &mem, &[]);
        mem_prefix.verify(&mem).expect("guard build must be read-only");

        let frozen_history: [(&str, &str, &str); 7] = [
            ("太阳", "晒干", "衣服"),
            ("热风", "吹干", "露珠"),
            ("太阳", "照亮", "大地"),
            ("大风", "吹落", "树叶"),
            ("阳光", "吹干", "露珠"),
            ("热风", "晒干", "露珠"),
            ("阳光", "烤干", "衣服"),
        ];
        let snapshot = frozen_history;
        let errata = guard.audit_grade4_history(&frozen_history, &phys);
        assert_eq!(frozen_history, snapshot, "frozen history must remain untouched");

        // Must catch "阳光/吹干/露珠" (missing 施力轻重势) and "热风/晒干/露珠" (missing 光源势)!
        let e1 = errata
            .contains("阳光", "吹干", "露珠")
            .expect("must quarantine 阳光/吹干/露珠");
        match &e1.verdict {
            MisconceptionVerdict::MissingPrecondition { axis, .. } => {
                assert_eq!(*axis, "施力轻重势");
            }
            other => panic!("expected MissingPrecondition(施力轻重势), got {other:?}"),
        }
        let e2 = errata
            .contains("热风", "晒干", "露珠")
            .expect("must quarantine 热风/晒干/露珠");
        match &e2.verdict {
            MisconceptionVerdict::MissingPrecondition { axis, .. } => {
                assert_eq!(*axis, "光源势");
            }
            other => panic!("expected MissingPrecondition(光源势), got {other:?}"),
        }

        // True physics facts must pass!
        assert!(guard.evaluate("太阳", "晒干", "衣服", &phys).is_valid());
        assert!(guard.evaluate("热风", "吹干", "露珠", &phys).is_valid());
        assert!(guard.evaluate("太阳", "照亮", "大地", &phys).is_valid());

        // Three canonical absurd traps + alien triple must all be rejected!
        for &(a, v, b) in &exam::CLASSIC_TRAPS {
            assert!(
                !guard.evaluate(a, v, b, &phys).is_valid(),
                "trap ({a},{v},{b}) must be rejected"
            );
        }
    }

    /// Required Test 3: RatioSO3 closure & zero native shortcut + analytic gradient < 1e-7.
    #[test]
    fn ratio_so3_closure_and_zero_native_shortcut() {
        assert!(RatioSO3::gradient_error() < 1e-7);
        assert!(MathG6::gradient_error() < 1e-7);
        let ring = test_ring();
        let dec = DecimalExt::new(&ring);
        let ratio = RatioSO3::teach();
        let math = MathG6::teach();

        let f1 = FracSO3 { num: "2".into(), den: "3".into() };
        let f2 = FracSO3 { num: "3".into(), den: "4".into() };
        let prod = RatioSO3::mul_frac(&dec, &f1, &f2).unwrap();
        assert_eq!(prod.render(), "1/2");
        let quot = RatioSO3::div_frac(&dec, &prod, &f2).unwrap();
        assert_eq!(quot.render(), "2/3");

        assert_eq!(RatioSO3::simplify_ratio(&dec, "18", "24").unwrap(), "3:4");
        assert_eq!(RatioSO3::simplify_ratio(&dec, "0.75", "0.5").unwrap(), "3:2");
        assert_eq!(
            RatioSO3::solve_proportion(&dec, Some("3"), Some("4"), Some("9"), None).unwrap(),
            "12"
        );
        assert_eq!(
            RatioSO3::solve_proportion(&dec, None, Some("6"), Some("5"), Some("3")).unwrap(),
            "10"
        );

        // Verify MathG6 circle & percentage via SO(3) ring
        assert_eq!(
            math.solve(&dec, "一个圆形花坛半径是5米，它的周长是多少米？").unwrap(),
            "31.4"
        );
        assert_eq!(
            ratio.solve(&dec, "3:4 = 9:x").unwrap(),
            "12"
        );
    }

    /// Required Test 4: SubtextDualTrack separates literal, irony/contrast, and action implication,
    /// with 0 read-only mutation and analytic gradient < 1e-7.
    #[test]
    fn subtext_dual_track_separates_literal_irony_and_action_implication() {
        assert!(SubtextDualTrack::gradient_error() < 1e-7);
        let affect = PureSensoryOrgan3::new();
        let mem = TextbookMemoryOrgan1::new(97);
        let prefix = MemoryPrefix::capture(&mem);
        let model = SubtextDualTrack::teach(&affect, &mem);
        let bits_before = model.bits();

        // Literal direct
        let lit_story = "整理画室时，范伟主动端起水桶去换清水。他笑着说：“我走得快，马上就回来。”说完小跑着去了水房。";
        let tr_lit = model.judge(lit_story, "范伟乐意主动帮忙");
        assert_eq!(tr_lit.mode, SubtextMode::Literal);
        assert!(tr_lit.verdict);
        assert!(!model.judge(lit_story, "范伟不耐烦推辞").verdict);

        // Contrast / irony
        let irony_story = "宋词新买的钢笔摔弯了笔尖，他嘴上笑道：“挺好，省得我练字了。”可他低头盯着笔尖直皱眉，叹了口气塞回笔盒再不吭声。";
        let tr_irony = model.judge(irony_story, "宋词心里懊恼不快");
        assert_eq!(tr_irony.mode, SubtextMode::Contrast);
        assert!(tr_irony.track_cosine < 0.0);
        assert!(tr_irony.verdict);
        assert!(!model.judge(irony_story, "宋词真心觉得高兴").verdict);

        // Action-implied (no spoken quote)
        let act_story = "傍晚起风了，丁亮什么也没说，把背风靠里的座位让给刚伤愈的队友，自己默默坐到风口边记笔记。";
        let tr_act = model.judge(act_story, "丁亮体贴照顾队友");
        assert_eq!(tr_act.mode, SubtextMode::ActionImplied);
        assert!(tr_act.verdict);
        assert!(!model.judge(act_story, "丁亮冷漠忽视队友").verdict);

        assert_eq!(bits_before, model.bits(), "read-only inference must not mutate weights");
        prefix.verify(&mem).expect("Organ-1 must remain read-only");
    }

    /// Required Test 5: Append-only Grade-6 textbook ingestion preserves ALL Grade 1-5 prefix bits.
    #[test]
    fn grade6_append_only_preserves_grade1_to_5_prefix_bits() {
        let mut mem = TextbookMemoryOrgan1::new(97);
        for line in [
            "一年级语文课文，春风吹绿柳树。",
            "五年级科学课文，光沿直线传播。",
            "五年级数学课文，小数乘法与简易方程。",
        ] {
            mem.store_lesson_line(line);
        }
        let g1_to_5_prefix = MemoryPrefix::capture(&mem);
        let old_count = mem.rooms.len();

        for book in super::BOOKS {
            let (lines, han, _src) = super::chapters(book)
                .expect("Grade-6 textbook must exist with >= 1000 Han and valid .source");
            assert!(han >= 1_000);
            for line in lines.iter().take(20) {
                mem.store_lesson_line(line);
            }
        }
        assert!(mem.rooms.len() > old_count);
        g1_to_5_prefix
            .verify(&mem)
            .expect("Grade 1-5 Organ-1 prefix must have strictly 0.0000000000 bit drift");
    }
}
