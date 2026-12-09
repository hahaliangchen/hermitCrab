//! Continuous grade-four schooling and a read-only, joint grade 1–4 exam.
pub(crate) mod audit;
mod causal_exam;
pub(crate) mod causal_rooms;
pub(crate) mod curriculum;
mod exam;
mod geometry;
mod language;
mod patient_state;
pub(crate) mod room_rotation;
pub(crate) mod sensory_commonsense;
mod sensory_textbooks;
pub(crate) mod textbook_windows;

use std::time::Instant;

use crate::math3d::dot3;
use crate::school_grade1::{add3, scale3, tokenize_school_text, TextbookMemoryOrgan1};
use crate::school_grade1::{Grade1StudentBrain, PureSensoryOrgan3};
use crate::school_grade3::{
    audit_grade123, graduate_grade1_and_2_and_3, Grade123Bundle, G1_RECITE, G2_RECITE, G3_RECITE,
};
use audit::{inherited_rooms, FreezeAudit, MemoryPrefix};
use geometry::{Abacus, AngleSO3, FixedPointDecimalSO3};
use language::{relu_square, Encoder, QuantityRoles, RoleInput, TextInput, GRAD_LIMIT};
use sensory_textbooks::DocumentFrequency;

const BOOKS: &[&str] = &[
    "data/china_textbook/yw_g4_1.txt",
    "data/china_textbook/yw_g4_2.txt",
    "data/china_textbook/math_g4_1.txt",
    "data/china_textbook/math_g4_2.txt",
];
const CANDIDATES: usize = 32;

fn rerank(
    memory: &TextbookMemoryOrgan1,
    query: &str,
    candidates: &[(usize, f64)],
    end: Option<usize>,
) -> Vec<usize> {
    let mut words: Vec<_> = tokenize_school_text(query)
        .iter()
        .filter_map(|w| memory.word_to_id.get(w).copied())
        .map(|id| id as usize)
        .collect();
    words.sort_unstable();
    words.dedup();
    let mut scored = Vec::with_capacity(candidates.len());
    for &(room, coarse) in candidates {
        let matches: Vec<_> = words
            .iter()
            .filter_map(|&word| {
                let postings = &memory.postings[word];
                let i = postings
                    .binary_search_by_key(&(room as u32), |p| p.0)
                    .ok()?;
                let df = end.map_or(postings.len(), |n| {
                    postings.partition_point(|p| (p.0 as usize) < n)
                });
                let idf =
                    ((end.unwrap_or(memory.rooms.len()) as f64 + 1.0) / (df as f64 + 1.0)).ln();
                Some((postings[i].1, idf))
            })
            .collect();
        let q = matches
            .iter()
            .fold([0.0; 3], |q, &(key, w)| add3(q, scale3(key, w)));
        let magnitude = dot3(q, q).sqrt().max(1e-12);
        // A token must agree with other retrieved token rays, rather than only its own key.
        let resonance: f64 = matches
            .iter()
            .map(|&(key, w)| {
                let other = add3(q, scale3(key, -w));
                w * relu_square(dot3(other, key) / magnitude)
            })
            .sum();
        scored.push((room, coarse + resonance));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut seen = std::collections::HashSet::new();
    scored
        .into_iter()
        .map(|(room, _)| room)
        .filter(|&room| {
            seen.insert(
                memory.rooms[room]
                    .text
                    .split_whitespace()
                    .collect::<String>(),
            )
        })
        .collect()
}

pub(crate) fn recitation(
    memory: &TextbookMemoryOrgan1,
    grade: usize,
    questions: &[(&str, &str)],
    band: std::ops::Range<usize>,
    trace: bool,
) -> ([usize; 2], [usize; 2]) {
    recitation_scoped(memory, grade, questions, band, trace, None)
}

fn recitation_scoped(
    memory: &TextbookMemoryOrgan1,
    grade: usize,
    questions: &[(&str, &str)],
    band: std::ops::Range<usize>,
    trace: bool,
    prefix: Option<usize>,
) -> ([usize; 2], [usize; 2]) {
    let mut coarse = [0; 2];
    let mut local = [0; 2];
    for &(query, fragment) in questions {
        let gold = |&i: &usize| band.contains(&i) && memory.rooms[i].text.contains(fragment);
        let pool = memory.recall_top_k_scoped(query, CANDIDATES, prefix);
        let coarse_ids: Vec<_> = pool.iter().map(|&(i, _)| i).collect();
        let ranked = rerank(memory, query, &pool, prefix);
        for (s, k) in [1, 3].into_iter().enumerate() {
            coarse[s] += usize::from(coarse_ids.iter().take(k).any(gold));
            local[s] += usize::from(ranked.iter().take(k).any(gold));
        }
        if trace && !ranked.iter().take(3).any(gold) {
            let rank = ranked.iter().position(gold).map(|i| i + 1);
            let examples: Vec<_> = ranked
                .iter()
                .take(3)
                .map(|&i| memory.rooms[i].text.as_str())
                .collect();
            println!("  [C13 G{grade} MISS] {query} -> {fragment:?}, gold rank in pool={rank:?}, top={examples:?}");
        }
    }
    println!(
        "[C13 G{grade}] coarse R@1/R@3={}/{} and {}/{}; local R@1/R@3={}/{} and {}/{}",
        coarse[0],
        questions.len(),
        coarse[1],
        questions.len(),
        local[0],
        questions.len(),
        local[1],
        questions.len()
    );
    (coarse, local)
}

/// ASCII literals are syntax, not operator or domain keywords. Keep malformed and signed
/// literals intact so the abacus rejects them rather than silently changing the inputs.
fn number_literals(text: &str) -> Vec<&str> {
    number_spans(text)
        .into_iter()
        .map(|span| &text[span])
        .collect()
}

pub(crate) fn number_spans(text: &str) -> Vec<std::ops::Range<usize>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = if i > 0 && matches!(bytes[i - 1], b'-' | b'.' | b'+') {
                i - 1
            } else {
                i
            };
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            out.push(start..i);
        } else {
            i += 1;
        }
    }
    out
}

fn math_exam(angle: &AngleSO3, dec: &FixedPointDecimalSO3<'_>) -> bool {
    let angles = exam::ANGLES
        .iter()
        .filter(|&&(d, gold)| {
            let got = angle.classify(d);
            if got != gold {
                println!("  [C15a MISS] {d}° -> {got:?}, expected {gold:?}");
            }
            got == gold
        })
        .count();
    let triangles = exam::TRIANGLES
        .iter()
        .filter(|&&(a, b, gold)| {
            let got = angle.third_angle(a, b);
            if got != gold {
                println!("  [C15a MISS] third angle ({a}, {b}) -> {got:?}, expected {gold:?}");
            }
            got == gold
        })
        .count();
    println!(
        "[C15a] {:.8}°/step | angles={}/{} triangles={}/{}",
        angle.step_degrees(),
        angles,
        exam::ANGLES.len(),
        triangles,
        exam::TRIANGLES.len()
    );
    let decimals = exam::DECIMALS
        .iter()
        .filter(|&&(a, b, inverse, gold)| {
            let got = (|| {
                let (a, b) = (dec.parse(a)?, dec.parse(b)?);
                let value = if inverse {
                    dec.sub(a, b)?
                } else {
                    dec.add(a, b)?
                };
                Ok::<_, &str>(dec.render(value))
            })();
            let correct = match &got {
                Ok(value) => value == gold,
                Err(_) => gold == "REJECT",
            };
            if !correct {
                println!("  [C15b MISS] {a}, {b}, inverse={inverse} -> {got:?}, expected {gold}");
            }
            correct
        })
        .count();
    println!(
        "[C15b] decimal addition/subtraction and bounds={decimals}/{}",
        exam::DECIMALS.len()
    );
    let mut laws = [0; 3];
    for &(a, b, c, dist, mul_assoc) in exam::LAWS {
        let (a, b, c) = (
            dec.parse(a).unwrap(),
            dec.parse(b).unwrap(),
            dec.parse(c).unwrap(),
        );
        type Evaluation = Result<Abacus, &'static str>;
        let evaluate = |left: Evaluation, right: Evaluation, gold: &str| {
            let left = left.map(|v| dec.render(v));
            let right = right.map(|v| dec.render(v));
            let correct = match (&left, &right) {
                (Ok(l), Ok(r)) => l == r && (gold.is_empty() || l == gold),
                _ => false,
            };
            if !correct {
                println!("  [C15c MISS] {left:?} vs {right:?}, expected {gold}");
            }
            usize::from(correct)
        };
        laws[0] += evaluate(
            dec.add(a, b).and_then(|s| dec.mul(s, c)),
            dec.mul(a, c)
                .and_then(|x| dec.mul(b, c).and_then(|y| dec.add(x, y))),
            dist,
        );
        laws[1] += evaluate(
            dec.mul(a, b).and_then(|s| dec.mul(s, c)),
            dec.mul(b, c).and_then(|s| dec.mul(a, s)),
            mul_assoc,
        );
        laws[2] += evaluate(
            dec.add(a, b).and_then(|s| dec.add(s, c)),
            dec.add(b, c).and_then(|s| dec.add(a, s)),
            "",
        );
    }
    println!(
        "[C15c] distributivity={}/{} | associativity ×={}/{} +={}/{}",
        laws[0],
        exam::LAWS.len(),
        laws[1],
        exam::LAWS.len(),
        laws[2],
        exam::LAWS.len()
    );
    angles == exam::ANGLES.len()
        && triangles == exam::TRIANGLES.len()
        && decimals == exam::DECIMALS.len()
        && laws.into_iter().all(|n| n == exam::LAWS.len())
}

fn solve(
    dec: &FixedPointDecimalSO3<'_>,
    raw: &str,
    first: usize,
    second: Option<usize>,
    dividend: Option<usize>,
) -> Result<String, &'static str> {
    let operands = number_literals(raw)
        .into_iter()
        .map(|n| dec.parse(n))
        .collect::<Result<Vec<_>, _>>()?;
    let (a, b, c) = match operands.as_slice() {
        [a, b] => (*a, *b, None),
        [a, b, c] => (*a, *b, Some(*c)),
        _ => return Err("expected two or three quantities"),
    };
    let value = match first {
        0 => dec.add(a, b),
        1 => dec.mul(a, b),
        _ => match dividend {
            Some(0) => dec.exact_div(a, b),
            Some(1) => dec.exact_div(b, a),
            _ => Err("division operands have no distinct learned roles"),
        },
    }?;
    let value = match (c, second) {
        (Some(c), Some(0)) => dec.add(value, c)?,
        (Some(c), Some(1)) => dec.mul(value, c)?,
        (Some(c), Some(_)) => dec.sub(value, c)?,
        (None, None) => value,
        _ => return Err("operator and operand counts disagree"),
    };
    Ok(dec.render(value))
}

type FrozenRoute = (usize, Encoder);

fn reading_input(
    story: &str,
    query: &str,
    affect: &PureSensoryOrgan3,
    frequency: Option<&DocumentFrequency>,
) -> TextInput {
    let input = TextInput::reading_with_sensory(story, query, affect);
    match frequency {
        Some(frequency) => input.with_document_frequency(frequency),
        None => input,
    }
}

fn reading_dev(
    brain: &Grade1StudentBrain,
    route: &FrozenRoute,
    affect: &PureSensoryOrgan3,
    frequency: Option<&DocumentFrequency>,
) -> [usize; 2] {
    let mut correct = [0; 2];
    for &(story, positive, negative) in curriculum::READING_DEV {
        for (gold, query) in [negative, positive].into_iter().enumerate() {
            let input = reading_input(story, query, affect, frequency);
            correct[gold] +=
                usize::from(brain.predict_layer(route.0, route.1.features(&input)).0 == gold);
        }
    }
    correct
}

/// Perturb the reading floor on a disposable clone and compare every math lesson's logits.
fn verify_subject_isolation(
    brain: &Grade1StudentBrain,
    reading: &FrozenRoute,
    reading_lessons: &[(TextInput, usize)],
    math: [(&FrozenRoute, &[(TextInput, usize)]); 2],
) -> Result<(), &'static str> {
    let mut probe = brain.clone();
    for cell in &mut probe.layers[reading.0].cells {
        cell.bias[0] += 0.371;
        cell.b_head[1] += 0.237;
    }
    let changed = reading_lessons
        .iter()
        .filter(|(input, _)| {
            let x = reading.1.features(input);
            brain.predict_layer(reading.0, x).1.map(f64::to_bits)
                != probe.predict_layer(reading.0, x).1.map(f64::to_bits)
        })
        .count();
    let mut total = 0;
    for (route, lessons) in math {
        for (input, _) in lessons {
            let x = route.1.features(input);
            if brain.predict_layer(route.0, x).1.map(f64::to_bits)
                != probe.predict_layer(route.0, x).1.map(f64::to_bits)
            {
                return Err("reading floor perturbation changed math probabilities");
            }
            total += 1;
        }
    }
    if changed == 0 || total == 0 {
        return Err("vacuous subject isolation probe");
    }
    println!("[Subject isolation] L8 perturbation changed {changed}/{} reading probabilities; math bit-identical={total}/{total}", reading_lessons.len());
    Ok(())
}

pub(crate) struct Grade4Frozen {
    graduate: Grade123Bundle,
    boundaries: Vec<usize>,
    freeze: FreezeAudit,
    memory_prefix: MemoryPrefix,
    old_scores: [(&'static str, usize, usize); 11],
    frequency: DocumentFrequency,
    affect: PureSensoryOrgan3,
    causal_room: causal_rooms::MultiCausal3DRooms<'static>,
    state_rooms: patient_state::PatientRooms,
    angle: AngleSO3,
    reading: FrozenRoute,
    route_a: FrozenRoute,
    route_b: FrozenRoute,
    roles: QuantityRoles,
    reading_bits: Vec<u64>,
    route_a_bits: Vec<u64>,
    route_b_bits: Vec<u64>,
    role_bits: Vec<u64>,
    affect_bits: std::collections::BTreeMap<String, u64>,
    inherited_affect: std::collections::BTreeMap<String, u64>,
}

impl Grade4Frozen {
    pub(crate) fn review_affect(&self) -> &PureSensoryOrgan3 {
        &self.affect
    }

    pub(crate) fn review_book_group(&self, room: usize) -> usize {
        self.boundaries.partition_point(|&end| end <= room)
    }

    pub(crate) fn review_unchanged_courses(&self) {
        let brain = self.graduate.brain();
        let books = [G1_RECITE, G2_RECITE, G3_RECITE, exam::RECITE];
        let scores = books
            .iter()
            .enumerate()
            .map(|(i, questions)| {
                let start = if i == 0 { 0 } else { self.boundaries[i - 1] };
                recitation(
                    &brain.organ1,
                    i + 1,
                    questions,
                    start..self.boundaries[i],
                    false,
                )
                .1[1]
            })
            .zip(books.iter().map(|q| q.len()))
            .map(|(score, total)| format!("{score}/{total}"))
            .collect::<Vec<_>>();
        println!(
            "[Review C13] G1–G4 R@3 {} → unchanged (same frozen recall)",
            scores.join(", ")
        );
        let all = math_exam(
            &self.angle,
            &FixedPointDecimalSO3::new(self.graduate.decimal()),
        );
        println!("[Review C15] original complete={all} → unchanged (same frozen geometry)");
    }

    pub(crate) fn audit_subject_reviews(
        &self,
        read: &crate::self_review::review_reading::ReviewReading,
        math: &crate::self_review::review_math::ReviewMath,
        verbose: bool,
    ) -> Result<Vec<u64>, String> {
        use crate::self_review::review_head::winner;
        use std::collections::BTreeSet;
        let brain = self.graduate.brain();
        let predict = |route: &FrozenRoute, x: TextInput| {
            brain.predict_layer(route.0, route.1.features(&x)).0
        };
        let decimal = FixedPointDecimalSO3::new(self.graduate.decimal());
        let mut trace = Vec::new();
        let normalize = |text: &str| {
            text.chars()
                .filter(|c| crate::school_grade1::is_cjk(*c) || c.is_ascii_digit())
                .collect::<String>()
        };
        // The holdout is consulted after the models are sealed. No exam material is returned
        // to the training or corpus-loading path, even when this assertion fails.
        if verbose {
            let taught =
                crate::self_review::review_reading::training_stories(curriculum::READING_STORIES)
                    .flat_map(|(s, y, n)| [s, y, n])
                    .map(normalize)
                    .collect::<BTreeSet<_>>();
            let taught_math = crate::self_review::review_math::training_problems(
                curriculum::PROBLEMS,
                curriculum::DIVISION_ROLES,
            )
            .map(|(s, _, _)| normalize(s))
            .collect::<BTreeSet<_>>();
            if exam::READING
                .iter()
                .flat_map(|&(s, y, n)| [s, y, n])
                .any(|s| taught.contains(&normalize(s)))
                || exam::PROBLEMS
                    .iter()
                    .any(|&(s, _, _)| taught_math.contains(&normalize(s)))
            {
                return Err(
                    "review curriculum contains a repeated held-out passage, hypothesis or problem"
                        .into(),
                );
            }
        }
        let mut reading_counts = [[0; 2]; 2];
        let mut collisions = 0;
        for &(s, yes, no) in exam::READING {
            let keys = [read.keys(s, no), read.keys(s, yes)];
            collisions += usize::from(
                keys[0].map(|v| v.map(f64::to_bits)) == keys[1].map(|v| v.map(f64::to_bits)),
            );
            for (gold, query) in [no, yes].into_iter().enumerate() {
                let old = predict(
                    &self.reading,
                    reading_input(s, query, &self.affect, Some(&self.frequency)),
                );
                let scores = read.scores(&keys[gold]);
                if !scores.iter().all(|x| x.is_finite()) {
                    return Err("non-finite review reading score".into());
                }
                let new = winner(scores);
                for (i, label) in [old, new].into_iter().enumerate() {
                    reading_counts[i][gold] += usize::from(label == gold);
                }
                trace.extend(scores.map(f64::to_bits));
                trace.extend([old as u64, new as u64]);
                if verbose {
                    let mark = if new == gold { "OK" } else { "MISS" };
                    println!("[Review-C14 {mark}] {s} => {query}: old={old} review={new} gold={gold}; keys={:?} scores={scores:?}",keys[gold]);
                }
            }
        }
        let n = exam::READING.len();
        let [old_read, new_read] = reading_counts.map(|[tn, tp]| tn + tp);
        if verbose {
            let [[old_tn, old_tp], [tn, tp]] = reading_counts;
            println!("[Review C14] {old_read}/{} (TP={old_tp}/{n}, TN={old_tn}/{n}) → {new_read}/{} (TP={tp}/{n}, TN={tn}/{n}); collisions={collisions}/{n}; neutral={}/24 strictly +0.0",2*n,2*n,read.neutral()?);
        }
        if collisions != 0 {
            return Err(format!(
                "review reading matched/opposed representation collided {collisions} times"
            ));
        }
        let mut math_counts = [0; 2];
        let mut combo = [0; 2];
        let mut combos = 0;
        for &(raw, gold, zero_shot) in exam::PROBLEMS {
            let first = predict(&self.route_a, TextInput::first_operation(raw));
            let later = (number_literals(raw).len() == 3)
                .then(|| predict(&self.route_b, TextInput::problem(raw)));
            let legacy = (first, later);
            let review = if let Some(scores) = math.route(raw) {
                if !scores.iter().flatten().all(|x| x.is_finite()) {
                    return Err("non-finite review math score".into());
                }
                trace.extend(scores.into_iter().flatten().map(f64::to_bits));
                (winner(scores[0]), Some(winner(scores[1])))
            } else {
                legacy
            };
            let evaluate = |(op, followed): (usize, Option<usize>)| {
                let dividend = if op == 2 {
                    RoleInput::from_problem(raw).and_then(|i| self.roles.dividend(&i))
                } else {
                    None
                };
                solve(&decimal, raw, op, followed, dividend)
            };
            let outputs = [evaluate(legacy), evaluate(review)];
            for (i, out) in outputs.iter().enumerate() {
                let hit = out.as_deref() == Ok(gold);
                math_counts[i] += usize::from(hit);
                combo[i] += usize::from(zero_shot && hit);
                let (op, next) = [legacy, review][i];
                trace.extend([op as u64, next.map_or(3, |n| n as u64), hit as u64]);
                let rendered = match out {
                    Ok(s) => s.as_str(),
                    Err(s) => *s,
                };
                trace.push(rendered.len() as u64);
                trace.extend(rendered.bytes().map(u64::from));
            }
            combos += usize::from(zero_shot);
            if verbose {
                let ops = |(a, b): (usize, Option<usize>)| {
                    (["+", "×", "÷"][a], b.map(|op| ["+", "×", "−"][op]))
                };
                let mark = if outputs[1].as_deref() == Ok(gold) {
                    "OK"
                } else {
                    "MISS"
                };
                println!("[Review-C16 {mark}] {raw} | old {:?} {:?} → review {:?} {:?}; gold={gold}, unseen-combo={zero_shot}",ops(legacy),outputs[0],ops(review),outputs[1]);
            }
        }
        if verbose {
            let [old, new] = math_counts;
            let [old_combo, new_combo] = combo;
            let total = exam::PROBLEMS.len();
            println!("[Review C16] {old}/{total} → {new}/{total}; unseen combination {old_combo}/{combos} → {new_combo}/{combos}");
        }
        Ok(trace)
    }

    pub(crate) fn review_patient(&self, a: &str, v: &str, b: &str) -> Option<(f64, bool)> {
        use crate::math3d::norm3;
        let actor = [1., 0., 0.];
        let patient = [0., 1., 0.];
        let (actor_after, patient_after) =
            self.state_rooms
                .apply(&self.causal_room, a, v, b, (actor, patient))?;
        Some((
            norm3(crate::school_grade1::sub3(patient_after, patient)),
            actor.map(f64::to_bits) == actor_after.map(f64::to_bits),
        ))
    }

    pub(crate) fn review_action(
        &self,
        tagger: &jieba_rs::Jieba,
        clause: &str,
    ) -> Option<sensory_textbooks::Triple> {
        let triple = sensory_textbooks::extract(tagger, clause)?;
        let (a, v, b) = &triple;
        let active = format!("{a}把{b}{v}了");
        let passive = format!("{b}被{a}{v}了");
        let wrong = format!("{a}被{b}{v}了");
        (self.graduate.course6_equivalent(&active, &passive)
            && !self.graduate.course6_equivalent(&active, &wrong))
        .then_some(triple)
    }

    /// The sealed evaluator checks both directions before it calls the score closure.
    /// No held-out items are returned to the learner, only scores for post-freeze auditing.
    pub(crate) fn review_exam(
        &self,
        inputs: &std::collections::BTreeSet<sensory_textbooks::Triple>,
        predict: impl Fn(&str, &str, &str) -> f64,
    ) -> Result<(usize, Vec<u64>), String> {
        let out = std::cell::RefCell::new(Vec::new());
        let score = |a: &str, v: &str, b: &str| {
            let s = predict(a, v, b);
            out.borrow_mut().push(s.to_bits());
            s
        };
        let room = self.causal_room.for_review_exam(inputs, &score);
        let (right, total) = causal_exam::evaluate(&room)?;
        let bits = out.into_inner();
        if total != bits.len() || bits.iter().any(|&b| !f64::from_bits(b).is_finite()) {
            return Err("invalid review exam score stream".into());
        }
        Ok((right, bits))
    }

    pub(crate) fn elementary_directions() -> Vec<sensory_textbooks::Triple> {
        causal_rooms::ELEMENTARY_PHYSICS
            .iter()
            .map(|&(a, v, b)| (a.into(), v.into(), b.into()))
            .collect()
    }

    // Use the sealed examiner as a firewall; the reader never gets the exam items.
    pub(crate) fn screen_review_inputs(
        &self,
        trusted: &std::collections::BTreeSet<sensory_textbooks::Triple>,
        candidates: &std::collections::BTreeSet<sensory_textbooks::Triple>,
    ) -> Result<std::collections::BTreeSet<sensory_textbooks::Triple>, String> {
        let mut inputs = trusted
            .union(candidates)
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        let mut quarantined = std::collections::BTreeSet::new();
        loop {
            let found = std::cell::RefCell::new(None);
            let score = |a: &str, v: &str, b: &str| self.original_review_score(a, v, b);
            let mut guard = self.causal_room.for_review_exam(&inputs, &score);
            guard.capture_review_overlap(&found);
            let result = causal_exam::evaluate(&guard);
            match (result, found.into_inner()) {
                (Ok(_), None) => return Ok(quarantined),
                (Err(e), Some(t)) if trusted.contains(&t) => return Err(e),
                (Err(_), Some(t)) => {
                    println!("[SR overlap quarantine] removed corpus observation {t:?} before teaching/indexing");
                    if !inputs.remove(&t) {
                        return Err("exam guard identified a missing corpus row".into());
                    }
                    quarantined.insert(t);
                }
                (Err(e), None) => return Err(e),
                (Ok(_), Some(_)) => return Err("exam did not reject overlap".into()),
            }
        }
    }

    pub(crate) fn original_review_score(&self, a: &str, v: &str, b: &str) -> f64 {
        self.causal_room.score(a, v, b)
    }

    pub(crate) fn review_gradient() -> f64 {
        causal_rooms::MultiCausal3DRooms::check_gradient()
    }

    pub(crate) fn memory(&self) -> &TextbookMemoryOrgan1 {
        &self.graduate.brain().organ1
    }

    pub(crate) fn compare_causality(
        &self,
        locate: impl Fn(&str, &[(String, [f64; 3])]) -> Option<([f64; 3], String)>,
    ) -> Result<(), String> {
        use std::cell::Cell;
        let (before, total) = causal_exam::evaluate(&self.causal_room)?;
        let base_abstentions = Cell::new(0);
        let still_abstains = Cell::new(0);
        let fallback = |a: &str, v: &str, b: &str| {
            base_abstentions.set(base_abstentions.get() + 1);
            match self.causal_room.context_score(a, v, b, &locate) {
                Some((s, trace)) => {
                    println!("[DM C14b closed] {a}/{v}/{b}: {trace}; score={s:+.3}");
                    s
                }
                None => {
                    still_abstains.set(still_abstains.get() + 1);
                    println!("[DM C14b unresolved] {a}/{v}/{b}: no uniquely supported physical-context alignment");
                    0.0
                }
            }
        };
        let probe = self.causal_room.with_fallback(&fallback);
        let (after, after_total) = causal_exam::evaluate(&probe)?;
        if total != after_total {
            return Err("C14b comparison changed exam size".into());
        }
        println!(
            "[DM C14b] before={before}/{total} abstain={} | after={after}/{total} abstain={}",
            base_abstentions.get(),
            still_abstains.get()
        );
        Ok(())
    }

    pub(crate) fn verify_mining(
        &self,
        snapshot: &TextbookMemoryOrgan1,
    ) -> Result<(), &'static str> {
        self.verify_growth(snapshot, false)
    }

    pub(crate) fn append_grade5_lines(&mut self, lines: &[String]) {
        let memory = &mut self.graduate.brain_mut().organ1;
        for line in lines {
            memory.store_lesson_line(line);
        }
    }

    pub(crate) fn grade5_decimal(&self) -> &crate::school_grade2::DecimalSO3 {
        self.graduate.decimal()
    }

    pub(crate) fn grade5_retake(
        &self,
        memory: &TextbookMemoryOrgan1,
        prefix: Option<usize>,
    ) -> [usize; 4] {
        std::array::from_fn(|i| {
            let questions = [G1_RECITE, G2_RECITE, G3_RECITE, exam::RECITE][i];
            let start = if i == 0 { 0 } else { self.boundaries[i - 1] };
            recitation_scoped(
                memory,
                i + 1,
                questions,
                start..self.boundaries[i],
                false,
                prefix,
            )
            .1[1]
        })
    }

    pub(crate) fn grade5_verify_old_courses(&self) -> Result<(), &'static str> {
        let after = audit_grade123(&self.graduate, false);
        if after != self.old_scores {
            return Err("grade 1–3 retake changed");
        }
        for (course, score, total) in after {
            println!("[G5 Retake {course}] {score}/{total} unchanged");
        }
        Ok(())
    }

    pub(crate) fn grade5_reading(&self, f: impl Fn(&str, &str) -> bool) -> (usize, usize, usize) {
        let (mut old, mut new) = (0, 0);
        for &(story, yes, no) in exam::READING {
            for (hypothesis, gold) in [(yes, true), (no, false)] {
                let input = reading_input(story, hypothesis, &self.affect, Some(&self.frequency));
                let x = self.reading.1.features(&input);
                old += usize::from(
                    (self.graduate.brain().predict_layer(self.reading.0, x).0 == 1) == gold,
                );
                new += usize::from(f(story, hypothesis) == gold);
            }
        }
        (old, new, exam::READING.len() * 2)
    }

    pub(crate) fn verify_growth(
        &self,
        snapshot: &TextbookMemoryOrgan1,
        append_only: bool,
    ) -> Result<(), &'static str> {
        let brain = self.graduate.brain();
        if self.reading.1.bits() != self.reading_bits
            || self.route_a.1.bits() != self.route_a_bits
            || self.route_b.1.bits() != self.route_b_bits
            || self.roles.bits() != self.role_bits
            || sensory_commonsense::polarity_bits(&self.affect) != self.affect_bits
            || sensory_commonsense::polarity_bits(&brain.organ3) != self.inherited_affect
        {
            return Err("domain mining changed a frozen encoder or sensory room");
        }
        if !append_only
            && (snapshot.rooms.len() != brain.organ1.rooms.len()
                || snapshot.id_to_word.len() != brain.organ1.id_to_word.len()
                || snapshot.word_to_id.len() != brain.organ1.word_to_id.len()
                || snapshot.df != brain.organ1.df
                || snapshot.postings.len() != brain.organ1.postings.len()
                || snapshot
                    .postings
                    .iter()
                    .zip(&brain.organ1.postings)
                    .any(|(a, b)| a.len() != b.len()))
        {
            return Err("domain mining changed the frozen memory shape");
        }
        MemoryPrefix::verify_unchanged(snapshot, &brain.organ1)?;
        self.causal_room.verify()?;
        let mut rooms = inherited_rooms(&self.graduate);
        rooms.push(("Causal3D", self.causal_room.bits()));
        rooms.push(("PatientState", self.state_rooms.bits()));
        rooms.push(("Angle", self.angle.bits()));
        self.freeze.verify(brain, &rooms)?;
        let cells = brain.layers.iter().map(|l| l.cells.len()).sum::<usize>();
        println!("[DM freeze] {} floors / {cells} cells / {} SO(3) entries / {} physical rooms / {} Organ 1 rooms: 0.0000000000",brain.layers.len(),rooms.len(),self.causal_room.room_count(),brain.organ1.rooms.len());
        Ok(())
    }
}

pub(crate) fn graduate_grade1_to_4(
    curriculum_only: bool,
) -> Result<Grade4Frozen, Box<dyn std::error::Error>> {
    let mut graduate = graduate_grade1_and_2_and_3()?;
    let (grammar, conjunction, math_parent) = graduate.subject_floors();
    let memory_prefix = MemoryPrefix::capture(&graduate.brain().organ1);
    let mut boundaries = graduate.room_boundaries().to_vec();
    let mut freeze = FreezeAudit::default();
    for i in 0..graduate.brain().layers.len() {
        freeze.record_floor(graduate.brain(), i);
    }
    freeze.record_rooms(&inherited_rooms(&graduate));

    let sentences = sensory_textbooks::sentences()?;
    let mut frequency = DocumentFrequency::default();
    for sentence in &sentences {
        frequency.observe(&sentence.text);
    }
    println!(
        "[G4 sensory corpus] {} distinct sentence windows",
        sentences.len()
    );
    let angle_err = AngleSO3::check_gradient();
    let reading_err = language::check_gradient(
        graduate.brain_mut(),
        &TextInput::reading(
            "小丁守着树苗。雨来了，小吴推开门。小丁把树苗抱进门内。",
            "小丁护住树苗",
        )
        .with_document_frequency(&frequency),
    );
    let math_err = language::check_gradient(
        graduate.brain_mut(),
        &TextInput::problem("课桌排了5列，每列摆好4张，还需添2张，一共有多少张？"),
    );
    let role_err = QuantityRoles::check_gradient();
    let cross_err = crate::school_grade1::check_cross_room_gradient();
    let bridge_err = room_rotation::check_bridge_gradient();
    let state_err = patient_state::check_gradient();
    println!("[G4 room gradients] bridge={bridge_err:.3e} | patient={state_err:.3e}");
    let causal_err = sensory_commonsense::CausalActionRoom::check_gradient();
    println!("[G4 gradients] angle={angle_err:.3e} | reading QK→3x12={reading_err:.3e} | math QK→3x12={math_err:.3e} | quantity roles={role_err:.3e} | causal 3D={causal_err:.3e} | floor cross={cross_err:.3e}");
    if ![
        angle_err,
        reading_err,
        math_err,
        role_err,
        causal_err,
        cross_err,
        bridge_err,
        state_err,
    ]
    .into_iter()
    .all(|e| e.is_finite() && e < GRAD_LIMIT)
    {
        return Err("grade-four finite-difference gate failed".into());
    }
    let old_scores = audit_grade123(&graduate, false);
    let old_sets = [G1_RECITE, G2_RECITE, G3_RECITE];
    println!("[C13 inherited retrieval before append, source-grade restricted gold]");
    for (i, questions) in old_sets.iter().enumerate() {
        let low = if i == 0 { 0 } else { boundaries[i - 1] };
        recitation(
            &graduate.brain().organ1,
            i + 1,
            questions,
            low..boundaries[i],
            false,
        );
    }
    for &path in BOOKS {
        let lines = textbook_windows::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        if lines.is_empty() {
            return Err(format!("missing or empty grade-four textbook: {path}").into());
        }
        let added: usize = lines
            .iter()
            .map(|line| graduate.brain_mut().organ1.store_lesson_line(line))
            .sum();
        if added == 0 {
            return Err(format!("no usable grade-four textbook rooms: {path}").into());
        }
        println!("[C13] {path}: +{added} rooms");
    }
    boundaries.push(graduate.brain().organ1.rooms.len());
    println!(
        "[C13] {} rooms / {} dynamic tokens",
        boundaries[3],
        graduate.brain().organ1.id_to_word.len()
    );

    let inherited_affect = sensory_commonsense::polarity_bits(&graduate.brain().organ3);
    let mut affect = graduate.brain().organ3.clone();
    let seeds = sensory_commonsense::teach_elementary_attitude_organ3(&mut affect);
    let jieba = jieba_rs::Jieba::new();
    let (learned_pos, learned_neg) =
        sensory_commonsense::grow_attitudes(&mut affect, &jieba, &sentences);
    let neutral = sensory_commonsense::audit_neutral(&affect)?;
    println!("[C14-Organ3] {seeds} seed pairs; textbook +{learned_pos}/-{learned_neg}; neutral/alien={neutral}/{neutral} exact IEEE +0.0");
    let affect_bits = sensory_commonsense::polarity_bits(&affect);
    let extracted = sensory_textbooks::actions(&jieba, &sentences, |premise, hypothesis| {
        graduate.course6_equivalent(premise, hypothesis)
    });
    if extracted.is_empty() {
        return Err("no textbook action directions passed the extraction gate".into());
    }
    let mut causal_room = sensory_commonsense::CausalActionRoom::new();
    causal_room.train(&extracted)?;
    let state_rooms = patient_state::PatientRooms::teach(&causal_room, patient_state::LESSONS)?;
    freeze.record_rooms(&[
        ("Causal3D", causal_room.bits()),
        ("PatientState", state_rooms.bits()),
    ]);

    let mut angle = AngleSO3::new();
    angle.learn();
    freeze.record_rooms(&[("Angle", angle.bits())]);
    let unweighted = curriculum::reading(&affect);
    if curriculum_only {
        let mut baseline = graduate.brain().clone();
        let baseline = {
            let mut baseline_audit = FreezeAudit::default();
            let route = language::teach(
                &mut baseline,
                "L8:开发对照（无频率抑制）",
                conjunction,
                Some(grammar),
                &unweighted,
                &mut baseline_audit,
            )?;
            reading_dev(&baseline, &route, &affect, None)
        };
        println!(
            "[Curriculum only] Independent reading dev unweighted TP={}/6 TN={}/6",
            baseline[1], baseline[0]
        );
    }
    let reading_lessons: Vec<_> = unweighted
        .into_iter()
        .map(|(input, label)| (input.with_document_frequency(&frequency), label))
        .collect();
    let reading = language::teach(
        graduate.brain_mut(),
        "L8:跨句阅读",
        conjunction,
        Some(grammar),
        &reading_lessons,
        &mut freeze,
    )?;
    let reading_bits = reading.1.bits();
    let (first, next) = curriculum::problems();
    let route_a = language::teach(
        graduate.brain_mut(),
        "L9a:第一步算子",
        math_parent,
        Some(conjunction),
        &first,
        &mut freeze,
    )?;
    let route_a_bits = route_a.1.bits();
    let route_b = language::teach(
        graduate.brain_mut(),
        "L9b:组合算子",
        route_a.0,
        None,
        &next,
        &mut freeze,
    )?;
    let route_b_bits = route_b.1.bits();
    let roles = QuantityRoles::teach(curriculum::DIVISION_ROLES)?;
    let role_bits = roles.bits();
    verify_subject_isolation(
        graduate.brain(),
        &reading,
        &reading_lessons,
        [(&route_a, &first), (&route_b, &next)],
    )?;
    if curriculum_only {
        let mastered = reading_lessons
            .iter()
            .filter(|(input, label)| {
                graduate
                    .brain()
                    .predict_layer(reading.0, reading.1.features(input))
                    .0
                    == *label
            })
            .count();
        let dev = reading_dev(graduate.brain(), &reading, &affect, Some(&frequency));
        println!(
            "[Curriculum only] Independent reading dev weighted TP={}/6 TN={}/6",
            dev[1], dev[0]
        );
        if mastered != reading_lessons.len() {
            return Err(format!(
                "reading curriculum mastery {mastered}/{} below development gate",
                reading_lessons.len()
            )
            .into());
        }
        println!(
            "[Curriculum only] Reading gate {mastered}/{}; grade-four holdout not run",
            reading_lessons.len()
        );
    }
    Ok(Grade4Frozen {
        graduate,
        boundaries,
        freeze,
        memory_prefix,
        old_scores,
        frequency,
        affect,
        causal_room,
        state_rooms,
        angle,
        reading,
        route_a,
        route_b,
        roles,
        reading_bits,
        route_a_bits,
        route_b_bits,
        role_bits,
        affect_bits,
        inherited_affect,
    })
}

pub fn run_grade4_school(curriculum_only: bool) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let enrolled = graduate_grade1_to_4(curriculum_only)?;
    if curriculum_only {
        return Ok(());
    }
    let Grade4Frozen {
        graduate,
        boundaries,
        freeze,
        memory_prefix,
        old_scores,
        frequency,
        affect,
        causal_room,
        state_rooms,
        angle,
        reading,
        route_a,
        route_b,
        roles,
        reading_bits,
        route_a_bits,
        route_b_bits,
        role_bits,
        affect_bits,
        inherited_affect,
    } = enrolled;
    let brain = graduate.brain();
    let predict = |(i, encoder): &FrozenRoute, input: TextInput| {
        brain.predict_layer(*i, encoder.features(&input)).0
    };
    let decimal = FixedPointDecimalSO3::new(graduate.decimal());

    println!("\nGRADE 1 + 2 + 3 + 4 COMBINED GRADUATION AUDIT");
    let current_scores = audit_grade123(&graduate, true);
    for ((course, pre, total), (_, now, _)) in old_scores.into_iter().zip(current_scores) {
        println!("[Retake {course}] {pre}/{total} -> {now}/{total}");
    }
    let mut all_recall = true;
    for (i, questions) in [G1_RECITE, G2_RECITE, G3_RECITE, exam::RECITE]
        .into_iter()
        .enumerate()
    {
        let low = if i == 0 { 0 } else { boundaries[i - 1] };
        let (_, local) = recitation(&brain.organ1, i + 1, questions, low..boundaries[i], true);
        all_recall &= local[1] as f64 / questions.len() as f64 >= 0.90;
    }
    let mut correct_by_label = [0; 2];
    let mut collisions = 0;
    for (story, positive, negative) in exam::READING {
        let features = [positive, negative].map(|query| {
            reading
                .1
                .features(&reading_input(story, query, &affect, Some(&frequency)))
        });
        collisions += usize::from(features[0].map(f64::to_bits) == features[1].map(f64::to_bits));
        for ((query, gold), x) in [(*positive, 1), (*negative, 0)].into_iter().zip(features) {
            let got = brain.predict_layer(reading.0, x).0;
            if got != gold {
                println!("  [C14 MISS] {story} => {query}: {got}, expected {gold}");
            }
            correct_by_label[gold] += usize::from(got == gold);
        }
    }
    let reading_total = 2 * exam::READING.len();
    let correct = correct_by_label.iter().sum::<usize>();
    println!(
        "[C14 labels] TP={}/{} TN={}/{}",
        correct_by_label[1],
        exam::READING.len(),
        correct_by_label[0],
        exam::READING.len()
    );
    println!("[C14] raw Chinese discourse (Organ 3 + QK→L8)={correct}/{reading_total}; bit-identical opposite-label pairs={collisions}/{}", exam::READING.len());
    let (causal_ok, causal_tot) = causal_exam::evaluate(&causal_room)?;
    println!("[C14b] Zero-Shot 3D Physical Causality (太阳晒干露珠 vs 露珠晒干太阳)={causal_ok}/{causal_tot}");
    let (patient_ok, patient_total) = patient_state::evaluate(&state_rooms, &causal_room)?;
    println!("[Patient blind] bound-role state transfer={patient_ok}/{patient_total}");
    let geometry_ok = math_exam(&angle, &decimal);
    let mut score = 0;
    let mut composition = (0, 0);
    for &(raw, gold, zero_shot) in exam::PROBLEMS {
        let first = predict(&route_a, TextInput::first_operation(raw));
        let second =
            (number_literals(raw).len() == 3).then(|| predict(&route_b, TextInput::problem(raw)));
        let dividend = if first == 2 {
            RoleInput::from_problem(raw).and_then(|input| roles.dividend(&input))
        } else {
            None
        };
        let got = solve(&decimal, raw, first, second, dividend);
        let hit = got.as_deref() == Ok(gold);
        let operator = ["+", "×", "÷"][first];
        let follow_up = second.map(|i| ["+", "×", "−"][i]);
        println!(
            "  [C16 {}] {raw} -> {operator} then {follow_up:?} dividend-index={dividend:?}: {got:?}, expected {gold}",
            if hit { "OK" } else { "MISS" }
        );
        score += usize::from(hit);
        if zero_shot {
            composition.0 += usize::from(hit);
            composition.1 += 1;
        }
    }
    println!(
        "[C16] raw Chinese SO(3)={score}/{} | held-out compositions={}/{}",
        exam::PROBLEMS.len(),
        composition.0,
        composition.1
    );

    memory_prefix.verify(&brain.organ1)?;
    if reading.1.bits() != reading_bits
        || route_a.1.bits() != route_a_bits
        || route_b.1.bits() != route_b_bits
        || roles.bits() != role_bits
        || sensory_commonsense::polarity_bits(&affect) != affect_bits
        || sensory_commonsense::polarity_bits(&brain.organ3) != inherited_affect
    {
        return Err("frozen grade-four encoder drift".into());
    }
    let mut rooms = inherited_rooms(&graduate);
    causal_room.verify()?;
    rooms.push(("Causal3D", causal_room.bits()));
    rooms.push(("PatientState", state_rooms.bits()));
    rooms.push(("Angle", angle.bits()));
    println!("[Growth] {} floors / {} horizontal siblings / {} SO(3) generators (fixed point shares Decimal)",
        brain.layers.len(), brain.horiz_growth_count, rooms.len());
    freeze.verify(brain, &rooms)?;
    if old_scores != current_scores {
        return Err("inherited non-retrieval exam scores changed".into());
    }
    let graduated = all_recall
        && correct == reading_total
        && causal_ok == causal_tot
        && patient_ok == patient_total
        && geometry_ok
        && score == exam::PROBLEMS.len();
    println!(
        "[Grade 4] {} in {:.2}s; frozen-parameter audit passed",
        if graduated {
            "all new exam targets met"
        } else {
            "new exam targets not all met"
        },
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::school_grade2::DecimalSO3;

    #[test]
    fn angular_room_gradient_and_degenerate_triangles() {
        assert!(AngleSO3::check_gradient() < GRAD_LIMIT);
        let mut room = AngleSO3::new();
        room.learn();
        assert!(room.frozen);
        assert_eq!(room.third_angle(20, 20), Some(140));
        assert_eq!(room.third_angle(40, 140), None);
        assert_eq!(room.third_angle(20, 162), None);
    }

    #[test]
    fn decimal_rejects_unsupported_arithmetic_without_wrapping() {
        let mut source = DecimalSO3::new([0.02, -0.02, 0.25]);
        source.train_base10_ring(600, 0.025);
        source.frozen = true;
        let d = FixedPointDecimalSO3::new(&source);
        let p = |literal| d.parse(literal).unwrap();
        assert_eq!(d.render(d.add(p("0.99"), p("0.01")).unwrap()), "1.00");
        assert_eq!(d.render(d.sub(p("100"), p("0.02")).unwrap()), "99.98");
        assert!(d.add(p("9999.99"), p("0.01")).is_err());
        assert!(d.sub(p("0.01"), p("0.02")).is_err());
        assert!(d.exact_div(p("5"), p("2")).is_err());
        assert!(d.exact_div(p("5"), p("0")).is_err());
        assert!(solve(&d, "数据是-12.4和2", 0, None, None).is_err());
        assert!(solve(&d, "数据是12.4和2和3和4", 0, Some(1), None).is_err());
    }
}
