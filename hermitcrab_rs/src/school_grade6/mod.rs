//! Sixth-grade branch over the frozen Grade 1-5 graduate (`G6-01`).
//!
//! Append-only over Grade 1-5 Organ 1 (`27,185 -> 27,185 + N` rooms), strictly zero bit drift
//! across all Grade 1-5 frozen organs & rooms, zero mutation of Grade-4 `ELEMENTARY_PHYSICS`
//! history, and strict anti-leakage isolation between `curriculum.rs` and sealed `exam.rs`.

mod commonsense_audit;
mod curriculum;
mod exam;
mod math_g6;
mod misconception;
mod ratio_so3;
mod subtext;
mod world_state;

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

use commonsense_audit::{AuditVerdict, CommonsenseAudit};
use exam::{CommonsenseDim, ExpectedVerdict, WorldExpected};
use math_g6::MathG6;
use misconception::{MisconceptionGuard, MisconceptionVerdict};
use ratio_so3::RatioSO3;
use subtext::SubtextDualTrack;
use world_state::{WorldAnswer, WorldStateOrgan};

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
        ("world_state", WorldStateOrgan::gradient_error()),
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
                        || ans.contains('光')
                        || ans.contains('雨')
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

    // 6. Teach Grade-6 math (`RatioSO3`, `MathG6`), subtext (`SubtextDualTrack`) & world-state (`WorldStateOrgan`).
    let decimal = DecimalExt::new(frozen.grade5_decimal());
    let ratio = RatioSO3::teach();
    let math_g6 = MathG6::teach();
    let subtext = SubtextDualTrack::teach(frozen.review_affect(), frozen.memory());
    let world_state = WorldStateOrgan::teach(frozen.memory(), &guard, &phys);
    assert_eq!(
        world_state.stage1_frozen_snapshot(),
        world_state.stage1_bits().as_slice(),
        "C24 Stage-1 frozen atoms drifted after Stage-2 training"
    );
    println!(
        "[C24 Stage-1 Freeze] frozen_u64_words={} bit_drift=0.0000000000",
        world_state.stage1_bits().len()
    );

    // Capture Grade-6 frozen bits before read-only exam scoring to assert 0 test-time mutation.
    let g6_bits_before = (
        guard.bits(),
        ratio.bits(),
        math_g6.bits(),
        subtext.bits(),
        world_state.bits(),
    );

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

    // 12b. C24: Complex-sentence world-state reasoning & read-only hippocampal open QA (20 items).
    let mut c24_ok = 0usize;
    let mut c24_by_kind = [0usize; 5];
    for (i, &(passage, question, expected, kind)) in exam::WORLD_STATE.iter().enumerate() {
        let trace = world_state.answer(
            passage,
            question,
            frozen.memory(),
            &guard,
            &phys,
            &habit_bank,
            &assembler,
        );
        let pass = match (&trace.answer, expected) {
            (WorldAnswer::Location { target, .. }, WorldExpected::Location(gold)) => {
                target == gold || target.ends_with(gold)
            }
            (WorldAnswer::YesNo { yes, .. }, WorldExpected::YesNo(gold)) => *yes == gold,
            _ => false,
        };
        c24_ok += usize::from(pass);
        let k_idx = match kind {
            exam::WorldQuestionKind::ImplicitPlacement => 0,
            exam::WorldQuestionKind::ScaleAntisymmetry => 1,
            exam::WorldQuestionKind::CapacityOverride => 2,
            exam::WorldQuestionKind::PhysicalSafety => 3,
            exam::WorldQuestionKind::WarningIsolation => 4,
        };
        c24_by_kind[k_idx] += usize::from(pass);
        // Print white-box trace for representative items (first of each dimension) and any miss.
        if i % 4 == 0 || !pass {
            println!(
                "[C24 {} #{:02}] {:?} | q=「{}」 ops={} ans={:?} | hippo_reply=「{}」 (witness_rooms={:?})",
                if pass { "Trace" } else { "MISS" },
                i + 1,
                kind,
                question,
                trace.ops_count,
                trace.answer,
                trace.hippo_reply,
                trace.witness_rooms
            );
        }
    }
    println!(
        "[C24] world_state={c24_ok}/{} (implicit={}/4, scale={}/4, capacity_override={}/4, safety={}/4, warning={}/4)",
        exam::WORLD_STATE.len(),
        c24_by_kind[0],
        c24_by_kind[1],
        c24_by_kind[2],
        c24_by_kind[3],
        c24_by_kind[4],
    );

    // 12b. C25 Elementary Commonsense Physical Examination (24 items, strictly read-only across existing organs!).
    let c25_audit = CommonsenseAudit::new();
    let c25_summary = c25_audit.run_all(
        &exam::COMMONSENSE_AUDIT,
        frozen.memory(),
        &corpus.memory,
        &phys,
        &guard,
        &world_state,
        frozen.review_affect(),
        &habit_bank,
    );
    corpus_prefix.verify(&corpus.memory)?;
    for (dim, ok, tot) in c25_summary.by_dim {
        if dim == CommonsenseDim::AbsurdAndAlien {
            println!(
                "[C25 {}] {ok}/{tot} (alien_abstained={}/{})",
                dim.label(),
                c25_summary.alien_abstained,
                c25_summary.alien_total
            );
        } else {
            println!("[C25 {}] {ok}/{tot}", dim.label());
        }
    }
    for (idx, dim, q, exp, tr, ok) in &c25_summary.traces {
        if !ok || tr.verdict == AuditVerdict::Abstain {
            println!(
                "  [C25 {} #{:02}] {} | q=「{}」 got={:?} expected={:?} | {} (witness={:?})",
                if *ok { "ABSTAIN_OK" } else { "BLINDSPOT" },
                idx,
                dim.label(),
                q,
                tr.verdict,
                exp,
                tr.reason,
                tr.witness_rooms
            );
        }
    }
    println!(
        "[C25 Summary] total={}/{} (answered_accuracy={}/{}, abstained={}, alien_abstained={}/{})",
        c25_summary.total_ok,
        c25_summary.total_items,
        c25_summary.answered_ok,
        c25_summary.answered_count,
        c25_summary.abstained_count,
        c25_summary.alien_abstained,
        c25_summary.alien_total,
    );

    // 13. Final frozen-bit audits (Grade 1-4, Grade 5 organs, Grade 1-5 rooms, Grade 6 read-only inference).
    frozen.verify_growth(&g4_prefix, true)?;
    g5_prefix.verify(frozen.memory())?;
    let g5_bits_after = (
        g5_narrative.bits(),
        g5_equation.bits(),
        g5_math.bits(),
    );
    let g6_bits_after = (
        guard.bits(),
        ratio.bits(),
        math_g6.bits(),
        subtext.bits(),
        world_state.bits(),
    );
    assert_eq!(g5_bits_before, g5_bits_after, "Grade-5 frozen organ bit drift detected");
    assert_eq!(
        g5_process_bits_before,
        g5_process.bits(),
        "Grade-5 Process bit drift detected"
    );
    assert_eq!(g6_bits_before, g6_bits_after, "Grade-6 inference mutated weights");
    assert_eq!(
        world_state.stage1_frozen_snapshot(),
        world_state.stage1_bits().as_slice(),
        "C24 Stage-1 frozen atoms drifted during C24 inference"
    );
    assert_eq!(
        history_owned,
        Grade4Frozen::elementary_directions(),
        "Grade-4 ELEMENTARY_PHYSICS mutated"
    );

    // Official G6-02 Elementary School Graduation Gate (all 6 subjects + errata precision + 0 drift).
    let errata_gate = errata.contains("阳光", "吹干", "露珠").is_some()
        && errata.contains("热风", "晒干", "露珠").is_some()
        && errata.contains("火焰", "融化", "冰块").is_none()
        && errata.contains("火焰", "烤干", "湿布").is_none()
        && errata.contains("太阳", "晒干", "衣服").is_none()
        && errata.contains("热风", "吹干", "露珠").is_none()
        && errata.contains("太阳", "照亮", "大地").is_none();

    let met = retained
        && c20[1] >= 11
        && c21_ok >= 14
        && c21_binary_ok >= 14
        && traps_rejected == exam::CLASSIC_TRAPS.len()
        && errata_gate
        && c22a_ok >= 15
        && c22a_sym_ok == 8
        && c22b_ok >= 14
        && c22b_zs_ok >= 3
        && c23_ok >= 18
        && c24_ok >= 18
        && c25_summary.alien_abstained == c25_summary.alien_total;
    if met {
        println!(
            "[Grade 6] course targets met; elementary school graduated; inherited G1-5 non-regression=true; frozen bit audit passed in {:.1}s (C20={}/{c20_total}, C21={c21_ok}/16 [bin={c21_binary_ok}/16, traps={traps_rejected}/4], C22a={c22a_ok}/16, C22b={c22b_ok}/16, C23={c23_ok}/{c23_total}, C24={c24_ok}/{}, C25={}/{} [alien={}/{}])",
            start.elapsed().as_secs_f64(),
            c20[1],
            exam::WORLD_STATE.len(),
            c25_summary.total_ok,
            c25_summary.total_items,
            c25_summary.alien_abstained,
            c25_summary.alien_total,
        );
    } else {
        println!(
            "[Grade 6] graduation targets not all met in {:.1}s (G1-5 frozen drift=0.0000000000, errata_gate={errata_gate}, C20={}/{c20_total}, C21={c21_ok}/16 [bin={c21_binary_ok}/16, traps={traps_rejected}/4], C22a={c22a_ok}/16, C22b={c22b_ok}/16, C23={c23_ok}/{c23_total}, C24={c24_ok}/{}, C25={}/{} [alien={}/{}])",
            start.elapsed().as_secs_f64(),
            c20[1],
            exam::WORLD_STATE.len(),
            c25_summary.total_ok,
            c25_summary.total_items,
            c25_summary.alien_abstained,
            c25_summary.alien_total,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::school_grade1::{PureSensoryOrgan3, TextbookMemoryOrgan1};
    use crate::school_grade4::audit::MemoryPrefix;
    use crate::school_grade5::decimal_ext::{test_ring, DecimalExt};
    use crate::school_grade5::hippo_generator::{HabitChunkAssembler, HippocampalHabitBank};
    use crate::self_review::physical_sensory::PhysicalSensoryOrgan;

    use super::commonsense_audit::{AuditVerdict, CommonsenseAudit};
    use super::curriculum::*;
    use super::exam::{self, CommonsenseExpected, SubtextMode};
    use super::math_g6::MathG6;
    use super::misconception::{MisconceptionGuard, MisconceptionVerdict};
    use super::ratio_so3::{FracSO3, RatioSO3};
    use super::subtext::SubtextDualTrack;
    use super::world_state::{WorldAnswer, WorldStateOrgan};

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

        // 5) C24 World-State strict 0 overlap: entities, containers, names, and full sentences!
        let c24_exam_vocab = [
            "铅笔", "铅笔盒", "书桌", "茶叶", "茶罐", "展台", "针线", "针线匣", "边柜",
            "棋子", "棋盘盒", "橱柜", "黑板", "文具袋", "书架", "卡片夹", "木床", "眼镜盒",
            "抽屉", "素描本", "提袋", "拉杆箱", "标本卡片", "展示瓶", "档案袋", "放大镜",
            "仪器盒", "木格", "火炉", "炭火炉", "日记本", "露天水池", "画册", "铁锅", "菜谱",
            "露天草坪", "画筒", "木雕模型", "暖气片", "陈列柜", "林远", "苏晴", "方舟", "孟瑶",
        ];
        let world_curr_texts: Vec<&str> = WORLD_STAGE1_SIMPLE
            .iter()
            .copied()
            .chain(
                WORLD_STAGE2_COMPLEX
                    .iter()
                    .flat_map(|&(p, q, g, _)| [p, q, g]),
            )
            .collect();
        for text in &world_curr_texts {
            for word in &c24_exam_vocab {
                assert!(
                    !text.contains(word),
                    "C24 sealed exam entity/container/name `{word}` leaked into world curriculum: {text}"
                );
            }
        }
        let world_curr_passages: BTreeSet<&str> = WORLD_STAGE1_SIMPLE
            .iter()
            .copied()
            .chain(WORLD_STAGE2_COMPLEX.iter().map(|&(p, _, _, _)| p))
            .collect();
        for &(passage, question, _, _) in &exam::WORLD_STATE {
            assert!(
                !world_curr_passages.contains(passage),
                "C24 sealed passage leaked verbatim into curriculum"
            );
            for &(_, q_curr, _, _) in &WORLD_STAGE2_COMPLEX {
                assert_ne!(question, q_curr, "C24 sealed question leaked into curriculum");
            }
        }

        // 6) C25 Commonsense Audit strict 0 overlap with ALL Grade-6 curricula!
        let all_g6_curr: Vec<&str> = RATIO_DEMO
            .iter()
            .map(|&(t, _)| t)
            .chain(MATH_G6_LESSONS.iter().map(|&(t, _)| t))
            .chain(
                SUBTEXT_TRAIN
                    .iter()
                    .chain(SUBTEXT_DEV.iter())
                    .flat_map(|&(s, y, n)| [s, y, n]),
            )
            .chain(SUBTEXT_EVENTS.iter().map(|&(p, _)| p))
            .chain(WORLD_STAGE1_SIMPLE.iter().copied())
            .chain(
                WORLD_STAGE2_COMPLEX
                    .iter()
                    .flat_map(|&(p, q, g, _)| [p, q, g]),
            )
            .collect();
        let c25_distinct_terms = [
            "冻肉", "冰箱", "厨房", "床铺", "雨具", "绿植", "鱼类", "翅膀",
            "零摄氏度", "铁棒", "厚棉袄", "春发秋落", "红灯停绿灯行", "按时归还",
            "及时看医生", "带电插座", "炉膛", "密闭暗室", "阿法克", "旃犀", "格涅鲁",
            "琼玛", "菲索拉",
        ];
        for text in &all_g6_curr {
            for term in &c25_distinct_terms {
                assert!(
                    !text.contains(term),
                    "C25 sealed term `{term}` leaked into curriculum: {text}"
                );
            }
        }
        for item in &exam::COMMONSENSE_AUDIT {
            for text in &all_g6_curr {
                assert_ne!(
                    *text, item.question,
                    "C25 sealed question leaked verbatim into curriculum: {}",
                    item.question
                );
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

    /// G6-02 Required Test 6: WorldScoreHead analytic gradient matches finite difference (< 1e-7).
    #[test]
    fn world_state_gradient_matches_finite_difference() {
        let err = WorldStateOrgan::gradient_error();
        assert!(
            err.is_finite() && err < 1e-7,
            "WorldScoreHead finite-difference error too large: {err:.3e}"
        );
    }

    /// G6-02 Required Test 7: Stage-1 atoms freeze with 0 bit drift during Stage-2 training,
    /// and scale antisymmetry naturally accepts small-in-big while rejecting big-in-small.
    #[test]
    fn world_state_stage1_freeze_and_size_antisymmetry() {
        let mut mem = TextbookMemoryOrgan1::new(97);
        for line in [
            "粉笔放进粉笔盒里，粉笔盒放在书案上。",
            "小明把粉笔放进粉笔盒，又把画纸放进木屉。",
            "把词典放在货架上，把茶杯放在餐桌上。",
            "把钥匙放进收纳筐，把毛巾放进竹篮。",
        ] {
            for _ in 0..3 {
                mem.store_lesson_line(line);
            }
        }
        let phys = PhysicalSensoryOrgan::observe(std::iter::empty::<(usize, usize, &str)>());
        let guard = MisconceptionGuard::build(&phys, &mem, &[]);
        let mem_prefix = MemoryPrefix::capture(&mem);
        let organ = WorldStateOrgan::teach(&mem, &guard, &phys);

        // Stage-1 frozen atoms MUST be strictly bit-identical after Stage-2 training!
        assert_eq!(
            organ.stage1_frozen_snapshot(),
            organ.stage1_bits().as_slice(),
            "Stage-1 atoms drifted during Stage-2 training"
        );
        mem_prefix.verify(&mem).expect("Organ-1 must remain read-only");

        let bank = HippocampalHabitBank::mine(&mem, |r| r % 3);
        let assembler = HabitChunkAssembler::new(&bank);

        // Scale antisymmetry: big furniture into small container -> false; small item into container -> true!
        let passage = "宽敞的书房里摆着一张结实的实木书案，书案角上放着一只小巧的塑料粉笔盒，里面放着几支彩色粉笔。";
        let tr_big_in_small = organ.answer(
            passage,
            "书案能放进粉笔盒里吗？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match tr_big_in_small.answer {
            WorldAnswer::YesNo { yes, .. } => assert!(!yes, "big furniture must not fit into small box"),
            other => panic!("expected YesNo(false), got {other:?}"),
        }

        let tr_small_in_big = organ.answer(
            passage,
            "粉笔能放进粉笔盒里吗？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match tr_small_in_big.answer {
            WorldAnswer::YesNo { yes, ref reason, .. } => {
                assert!(yes, "small chalk must fit into chalk box: {reason}")
            }
            other => panic!("expected YesNo(true), got {other:?}"),
        }
    }

    /// G6-02 Required Test 8: Complex sentence override, capacity overflow rerouting,
    /// negated warning isolation, and read-only hippocampal reply with real `witness_rooms`.
    #[test]
    fn world_state_complex_sentence_override_capacity_and_warning() {
        let mut mem = TextbookMemoryOrgan1::new(97);
        for line in [
            "周明把胶带放进木屉里。",
            "孙磊把信封放进铁罐里。",
            "陈雪把粉笔放进粉笔盒里。",
            "同学们把文具放进盒子里，把作业本放在桌面上。",
            "老师把直尺放进文具盘里，把词典放在书案上。",
            "火盆滚烫炽热，不要把画纸放进火盆里。",
            "水洼潮湿积满雨水，雨水打湿画纸。",
        ] {
            for _ in 0..3 {
                mem.store_lesson_line(line);
            }
        }
        let obs_rows: Vec<(usize, usize, &str)> = (0..3)
            .flat_map(|g| {
                [
                    (g, g * 2, "火盆滚烫炽热，火盆烘烤木块。"),
                    (g, g * 2 + 1, "水洼潮湿湿润，雨水打湿纸张。"),
                ]
            })
            .collect();
        let phys = PhysicalSensoryOrgan::observe(obs_rows);
        let guard = MisconceptionGuard::build(&phys, &mem, &[]);
        let organ = WorldStateOrgan::teach(&mem, &guard, &phys);
        let bank = HippocampalHabitBank::mine(&mem, |r| r % 3);
        let assembler = HabitChunkAssembler::new(&bank);
        let mem_prefix = MemoryPrefix::capture(&mem);

        // 1) Capacity full + contrast override -> must route to overridden container AND produce hippo witness!
        let p_override = "整理书房时，周明原本想把新领的胶带全塞进白色粉笔盒，但是粉笔盒已经装满没有空位，只好把多余的胶带改放进木屉里。";
        let tr_ov = organ.answer(
            p_override,
            "多余的胶带现在在哪里？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match &tr_ov.answer {
            WorldAnswer::Location { target, .. } => assert_eq!(target, "木屉"),
            other => panic!("expected Location(木屉), got {other:?}"),
        }
        assert!(
            !tr_ov.witness_rooms.is_empty(),
            "hippocampal open answer must cite real witness_rooms, reply={}",
            tr_ov.hippo_reply
        );

        // 2) Negated warning isolated from reality: damaged=false AND safe_to_leave=false!
        let p_warn = "临出门前，吴芳反复叮嘱弟弟千万不要把刚画好的画纸留在潮湿的水洼旁，免得雨水把画纸淋湿，弟弟便把画纸收进了干燥的木屉。";
        let tr_real = organ.answer(
            p_warn,
            "画纸淋湿了吗？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match tr_real.answer {
            WorldAnswer::YesNo { yes, .. } => assert!(!yes, "warning must not mutate reality"),
            other => panic!("expected YesNo(false), got {other:?}"),
        }
        let tr_allow = organ.answer(
            p_warn,
            "画纸可以留在水洼旁吗？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match tr_allow.answer {
            WorldAnswer::YesNo { yes, .. } => assert!(!yes, "leaving in warned hazard must be rejected"),
            other => panic!("expected YesNo(false), got {other:?}"),
        }

        mem_prefix.verify(&mem).expect("Organ-1 must remain read-only");
    }

    /// G6-02 Required Test 9: Whole-word physical profiling + dominant necessary axis purity
    /// preserves valid fire facts (`火焰/烤干/湿布`, `火焰/融化/冰块`) while catching
    /// `阳光/吹干/露珠`, `热风/晒干/露珠`, and `灯光/烤干/布鞋`.
    #[test]
    fn misconception_guard_preserves_valid_fire_and_catches_light_roast() {
        let docs = [
            "太阳明亮耀眼，阳光明媚耀眼，灯光照亮走廊，灯光照明房间。",
            "太阳照亮大地，阳光照亮房间，手电筒发光照明，手电筒照亮走廊。",
            "阳光晒干衣服，太阳晒干湿布，烈日暴晒稻谷，烈日晒干稻谷。",
            "火焰炽热滚烫，火焰烤干湿布，火焰烘烤木块，火焰融化冰块。",
            "炭火滚烫炽热，炭火烤干木柴，炭火烘烤红薯，火炉炙热烘干手套。",
            "暖气炙热滚烫，暖气烘干毛巾，暖气融化积雪，火炉高温烤干湿布。",
            "大风猛烈，大风吹落树叶，狂风呼啸吹落枯叶，大风吹干路面。",
            "热风炽热，热风猛烈，热风吹干露珠，微风吹拂吹干墨迹。",
            "暴雨倾盆淋湿地面，暴雨淋湿操场，雨水潮湿打湿衣服，雨水打湿石阶。",
            "火车飞驰而过，伙伴一起玩耍，日子过得真快，电话铃声响起，电脑打开。",
            "木柴整齐堆放，布鞋干燥整洁，湿布晾在杆上，冰块寒冷积雪冰冷。",
            "露珠晶莹圆润，稻谷金黄饱满，走廊宽敞平整，操场宽阔干净。",
        ];
        let mut obs_rows = Vec::new();
        for (i, &d) in docs.iter().enumerate() {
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
        let guard = MisconceptionGuard::build(&phys, &mem, &[]);

        // Valid fire facts must PASS (not diluted by 火车/伙伴)!
        assert!(
            guard.evaluate("火焰", "烤干", "湿布", &phys).is_valid(),
            "火焰/烤干/湿布 must pass: {:?}",
            guard.evaluate("火焰", "烤干", "湿布", &phys)
        );
        assert!(
            guard.evaluate("火焰", "融化", "冰块", &phys).is_valid(),
            "火焰/融化/冰块 must pass: {:?}",
            guard.evaluate("火焰", "融化", "冰块", &phys)
        );
        assert!(
            guard.evaluate("炭火", "烤干", "木柴", &phys).is_valid(),
            "炭火/烤干/木柴 must pass: {:?}",
            guard.evaluate("炭火", "烤干", "木柴", &phys)
        );
        assert!(
            guard.evaluate("暴雨", "淋湿", "操场", &phys).is_valid(),
            "暴雨/淋湿/操场 must pass: {:?}",
            guard.evaluate("暴雨", "淋湿", "操场", &phys)
        );

        // Historical errata & light-roast misconception must be CAUGHT with exact missing axis!
        match guard.evaluate("阳光", "吹干", "露珠", &phys) {
            MisconceptionVerdict::MissingPrecondition { axis, .. } => assert_eq!(axis, "施力轻重势"),
            other => panic!("expected MissingPrecondition(施力轻重势), got {other:?}"),
        }
        match guard.evaluate("热风", "晒干", "露珠", &phys) {
            MisconceptionVerdict::MissingPrecondition { axis, .. } => assert_eq!(axis, "光源势"),
            other => panic!("expected MissingPrecondition(光源势), got {other:?}"),
        }
        match guard.evaluate("灯光", "烤干", "布鞋", &phys) {
            MisconceptionVerdict::MissingPrecondition { axis, .. } => assert_eq!(axis, "冷热势"),
            other => panic!("expected MissingPrecondition(冷热势), got {other:?}"),
        }
    }

    /// G6-03 Required Test 10: Source-level anti-crutch check + pure zero-suffix synthetic
    /// scenario proving `world_state.rs` operates via pure 3D geometry & Stage-1 learning,
    /// NOT hardcoded container/outdoor/hazard/size-adjective character lists!
    #[test]
    fn world_state_has_no_hardcoded_suffix_crutches() {
        // 1) Source-level verification: ALL 4 banned crutch tables must be completely absent.
        let src = include_str!("world_state.rs");
        for banned in [
            "盒罐袋箱",
            "盒袋箱罐",
            "场园边岸",
            "looks_like_container_or_surface",
            "clause_size_hint",
            "\"宽大\"",
            "\"小巧\"",
            "\"滚烫\"",
            "\"炽热\"",
            "\"暖气\"",
            "\"水池\"",
            "\"水洼\"",
            "\"火炉\"",
            "\"球场\"",
            "\"花园\"",
            "\"溪边\"",
            "\"池塘\"",
            "\"马路\"",
        ] {
            assert!(
                !src.contains(banned),
                "hardcoded crutch `{banned}` must not exist in world_state.rs"
            );
        }

        // 2) Pure zero-suffix synthetic Stage-1 + Stage-2 test (`甲物 / 乙器 / 丁座 / 丙旷`):
        //    ZERO container/outdoor suffixes anywhere!
        let synthetic_stage1 = [
            "甲物放进乙器里。",
            "乙器放在丁座上。",
            "丁座摆在戊居里。",
            "飞鸟停在丙旷上。",
        ];
        let mut mem = TextbookMemoryOrgan1::new(97);
        for line in [
            "人们把甲物放进乙器里，乙器放在丁座上。",
            "屋里的丁座上摆着乙器，冰箱里放着冻肉。",
            "冻肉放进冰箱里，冰箱摆在厨房里。",
            "沙发摆在客厅里，雨伞放在玄关里。",
            "风吹过远处的丙旷，飞鸟停在丙旷上。",
        ] {
            for _ in 0..3 {
                mem.store_lesson_line(line);
            }
        }
        let phys = PhysicalSensoryOrgan::observe(std::iter::empty::<(usize, usize, &str)>());
        let guard = MisconceptionGuard::build(&phys, &mem, &[]);
        let organ = WorldStateOrgan::teach_with_stage1(&synthetic_stage1, &mem, &guard, &phys);
        let bank = HippocampalHabitBank::mine(&mem, |r| r % 3);
        let assembler = HabitChunkAssembler::new(&bank);

        assert_eq!(
            organ.stage1_frozen_snapshot(),
            organ.stage1_bits().as_slice(),
            "Stage-1 synthetic atoms must stay strictly bit-frozen"
        );

        let passage = "远处的丙旷上风沙很大，屋里的丁座上稳稳摆着一只干净的乙器，椅旁靠着鼓囊囊的己布。";
        let tr_place = organ.answer(
            passage,
            "甲物应该放在哪里？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match &tr_place.answer {
            WorldAnswer::Location { target, .. } => assert_eq!(
                target, "乙器",
                "synthetic zero-suffix placement must pick 乙器 without suffix clues, got {:?}",
                tr_place.answer
            ),
            other => panic!("expected Location(乙器), got {other:?}"),
        }

        let tr_big_in_small = organ.answer(
            passage,
            "丁座能放进乙器里吗？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match tr_big_in_small.answer {
            WorldAnswer::YesNo { yes, .. } => {
                assert!(!yes, "antisymmetric scale must reject 丁座 into 乙器")
            }
            other => panic!("expected YesNo(false), got {other:?}"),
        }

        let tr_small_in_big = organ.answer(
            passage,
            "甲物能放进乙器里吗？",
            &mem,
            &guard,
            &phys,
            &bank,
            &assembler,
        );
        match tr_small_in_big.answer {
            WorldAnswer::YesNo { yes, ref reason, .. } => {
                assert!(yes, "small synthetic 甲物 must fit into 乙器: {reason}")
            }
            other => panic!("expected YesNo(true), got {other:?}"),
        }

        // 3) Real suffix-free noun (`冰箱`, `厨房`, `沙发`) via Organ-1 3D geometry (no suffix clues!)
        assert!(
            organ.container_affordance("冰箱", &mem) > 0.30,
            "Organ-1 3D geometry must recognize 冰箱 affordance without suffix list"
        );
        assert!(
            organ.domain_affinity("厨房", &mem) > organ.domain_affinity("丙旷", &mem),
            "indoor 厨房 must have higher indoor domain affinity than outdoor 丙旷"
        );
    }

    /// G6-03 Required Test 11: C25 read-only commonsense audit preserves 0 bit drift across
    /// Organ 1 and strictly abstains (2/2) on alien/unattested terms.
    #[test]
    fn commonsense_audit_abstains_on_alien_and_preserves_freeze() {
        let mut mem = TextbookMemoryOrgan1::new(97);
        for line in [
            "绿色植物生长需要阳光和水分，鱼类离不开水。",
            "水降温到零摄氏度以下结成冰，冰受热融化成水。",
            "太阳每天早晨从东方升起，冬天天气寒冷穿厚棉袄。",
            "过马路要遵守红灯停绿灯行，不能用湿手触摸带电插座和开关。",
            "火炉滚烫炽热，不能把干燥的作业本放进炉膛里。",
            "冰块寒冷冰冷，漆黑无光的暗室里冰块不能照亮房间。",
        ] {
            for _ in 0..3 {
                mem.store_lesson_line(line);
            }
        }
        let obs_rows: Vec<(usize, usize, &str)> = (0..3)
            .flat_map(|g| {
                [
                    (g, g * 3, "火炉滚烫炽热，炉膛高温燃烧。"),
                    (g, g * 3 + 1, "冰块冰冷寒冷，烈日暴晒炎热。"),
                    (g, g * 3 + 2, "漆黑无光黑暗，灯光照亮明亮。"),
                ]
            })
            .collect();
        let phys = PhysicalSensoryOrgan::observe(obs_rows);
        let guard = MisconceptionGuard::build(&phys, &mem, &[]);
        let world_state = WorldStateOrgan::teach(&mem, &guard, &phys);
        let affect = PureSensoryOrgan3::new();
        let bank = HippocampalHabitBank::mine(&mem, |r| r % 3);

        let prefix = MemoryPrefix::capture(&mem);
        let ws_bits_before = world_state.bits();
        let audit = CommonsenseAudit::new();
        let summary = audit.run_all(
            &exam::COMMONSENSE_AUDIT,
            &mem,
            &mem,
            &phys,
            &guard,
            &world_state,
            &affect,
            &bank,
        );

        // Strict read-only invariant (0 bits modified!)
        prefix.verify(&mem).expect("C25 audit must be strictly read-only on Organ 1");
        assert_eq!(ws_bits_before, world_state.bits(), "C25 audit must not mutate WorldStateOrgan");

        // Alien questions MUST abstain 2/2 (100% honest abstention!)
        assert_eq!(summary.alien_total, 2);
        assert_eq!(
            summary.alien_abstained, 2,
            "alien commonsense items must 100% abstain, summary={summary:?}"
        );
        for (_, _, q, exp, tr, _) in &summary.traces {
            if *exp == CommonsenseExpected::Abstain {
                assert_eq!(
                    tr.verdict,
                    AuditVerdict::Abstain,
                    "alien item `{q}` must abstain, got {:?}",
                    tr.verdict
                );
            }
        }
    }
}
