//! First reading exercise. Each original sentence in the open passage is a
//! candidate. Reuse the existing 81x81 switch, including its refusal threshold.
//! No lesson ID, sentence number, teacher rationale or task type is a feature.
use super::*;
use std::path::Path;
mod bidirectional;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Table<const N: usize> = Vec<[String; N]>;
type Lessons = BTreeMap<String, Vec<String>>;

fn load<const N: usize>(name: &str) -> Result<Table<N>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../data/grade1_qa")
        .join(format!("{name}.tsv"));
    let raw = std::fs::read_to_string(&path)?;
    let mut rows = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let row: Vec<_> = line.split('\t').map(str::to_owned).collect();
        if row.len() != N || row.iter().any(|s| s.trim().is_empty()) {
            return Err(format!(
                "{} line {} expects {N} nonempty columns",
                path.display(),
                i + 1
            )
            .into());
        }
        rows.push(row.try_into().unwrap());
    }
    if rows.is_empty() {
        return Err(format!("empty {name}").into());
    }
    Ok(rows)
}

fn lessons(name: &str) -> Result<Lessons> {
    let mut out = Lessons::new();
    for [title, text] in load(name)? {
        let parts: Vec<_> = text.split_inclusive('。').map(str::to_owned).collect();
        if !text.ends_with('。')
            || parts.len() < 2
            || parts.iter().collect::<BTreeSet<_>>().len() != parts.len()
            || out.insert(title.clone(), parts).is_some()
        {
            return Err(format!("invalid or duplicate reading {title}").into());
        }
    }
    Ok(out)
}

// Only the training answer text determines membership. Ensure that every
// answer can actually be expressed by the local readout, without a lexicon
// for synonyms or a hidden annotation of which relationship to follow.
fn labels(passage: &[String], answer: &str) -> Result<Vec<bool>> {
    let mut remaining = answer;
    let bits: Vec<_> = passage
        .iter()
        .map(|s| {
            if let Some(tail) = remaining.strip_prefix(s) {
                remaining = tail;
                true
            } else {
                false
            }
        })
        .collect();
    if !remaining.is_empty() || answer.is_empty() {
        return Err(format!("unreadable answer {answer}").into());
    }
    Ok(bits)
}

struct Reader {
    assemble: bool,
    directed_reread: bool,
    inference: Option<bidirectional::inference::Model>,
    silent: Option<bidirectional::seminar::Student>,
    student: Option<bidirectional::seminar::Student>,
    primer: Option<Box<Reader>>,
    memory: SlimHippocampus,
    encoder: Encoder,
    switch: Field,
    cycle: Option<bidirectional::Loop>,
    course: Option<known::Course>,
    verbose: bool,
    reread: bool,
    cross: bool,
}

// Different prompts are different observations. Repeating a character,
// balancing practice or replaying the same question never increases support.
fn curriculum<'a>(train: &'a [[String; 3]], memory: &SlimHippocampus) -> Result<Vec<Story<'a>>> {
    let mut seen = BTreeMap::new();
    let mut rows = Vec::new();
    for [_, q, a] in train {
        if let Some(old) = seen.insert(q, a) {
            if old != a {
                return Err(format!("ambiguous prompt {q}, include context in the prompt").into());
            }
            continue;
        }
        let mut parts = BTreeSet::new();
        for phrase in a
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
        {
            parts.insert(phrase);
            // Keep what the first organ actually segmented. Do not turn
            // every interior character of a learned word into a new task.
            for unit in memory.segment_surface(phrase) {
                let word = unit.as_str();
                if let Some(at) = phrase.find(word) {
                    parts.insert(&phrase[at..at + word.len()]);
                }
            }
        }
        rows.push(Story {
            event: q,
            rest: parts.into_iter().collect(),
        });
    }
    Ok(rows)
}

fn annotate(tokens: &mut [Token], start: usize, reading: &known::Reading, sentence: &str) -> usize {
    let mut count = 0;
    let mut offset = 0;
    for token in &mut tokens[start..] {
        // Locate on the literal sentence. Never join across a discarded comma.
        let Some(skip) = sentence[offset..].find(&token.text) else {
            break;
        };
        offset += skip;
        for (fragment, frame, axis) in &reading.tags {
            // A phrase can cross segmentation boundaries. Keep its
            // address at the occurrence where the phrase begins.
            if token
                .text
                .char_indices()
                .any(|(i, _)| sentence[offset + i..].starts_with(fragment))
            {
                token.prior.push((*frame, *axis));
                count += 1;
            }
        }
        offset += token.text.len();
    }
    count
}

// A prior course may propose extra operands, never training labels.
// Keep its ids outside the new course's range and its evidence separate.
fn prior_reading(
    primer: Option<&Reader>,
    course: Option<&known::Course>,
    q: &str,
    words: &[String],
    passage: &[String],
) -> Result<Option<known::Reading>> {
    let (Some(old), Some(current)) = (primer.and_then(|p| p.course.as_ref()), course) else {
        return Ok(None);
    };
    // Reuse the shared boundaries but project into the old reader's own rooms.
    let opening = primer.and_then(|r| r.open(passage));
    let mut reading = old.read_in(q, Some((words, opening.as_ref())))?;
    for (_, frame, _) in &mut reading.tags {
        *frame += current.frame_count();
    }
    Ok(Some(reading))
}

fn pair_in_stats(
    memory: &SlimHippocampus,
    enc: &Encoder,
    question: &str,
    sentence: &str,
    view: Option<&blocks::Opening>,
) -> Result<(Vec<Token>, chunks::IntersectionStats)> {
    let lex = view.map_or(&memory.lexicon, |v| v.lexicon(&memory.lexicon));
    let mut words = blocks::words(lex, question);
    words.extend(blocks::words(lex, sentence));
    if words.is_empty() || words.len() > MAX_SLOTS {
        return Err(format!(
            "{} slots for {question} {sentence}, cannot read without truncation",
            words.len()
        )
        .into());
    }
    Ok(encode_row_stats(enc, &words, view))
}

fn pair_in(
    memory: &SlimHippocampus,
    enc: &Encoder,
    question: &str,
    sentence: &str,
    view: Option<&blocks::Opening>,
) -> Result<Vec<Token>> {
    Ok(pair_in_stats(memory, enc, question, sentence, view)?.0)
}

fn encode_row_stats(
    enc: &Encoder,
    words: &[String],
    view: Option<&blocks::Opening>,
) -> (Vec<Token>, chunks::IntersectionStats) {
    let mut tokens = enc.occurrences(words, false);
    if let Some(book) = &enc.book {
        for t in &mut tokens {
            if let Some(v) = book.known.get(&t.text) {
                t.grounded.extend_from_slice(v);
            }
        }
    }
    if let Some(view) = view {
        view.apply(&mut tokens);
    }
    let stats = enc
        .book
        .as_ref()
        .map_or_else(Default::default, |book| book.chunks.apply(&mut tokens));
    (tokens, stats)
}

fn encode_row(enc: &Encoder, words: &[String], view: Option<&blocks::Opening>) -> Vec<Token> {
    encode_row_stats(enc, words, view).0
}

// Each positive is paired once with each negative from the same question.
// This changes practice frequency only. No duplicate is a new observation.
fn schedule(bits: &[bool], balanced: bool) -> Vec<usize> {
    let yes = bits.iter().filter(|&&b| b).count();
    if !balanced || yes == 0 || yes == bits.len() {
        return (0..bits.len()).collect();
    }
    bits.iter()
        .enumerate()
        .flat_map(|(i, &hit)| std::iter::repeat_n(i, if hit { bits.len() - yes } else { yes }))
        .collect()
}

impl Reader {
    #[cfg(test)]
    fn learn(
        read: &Lessons,
        train: &[[String; 3]],
        seed: u64,
        balanced: bool,
        keep_rounds_for: Option<usize>,
        hops: usize,
        audit: bool,
        unified: bool,
        feedback: bool,
        primer: Option<Box<Reader>>,
    ) -> Result<Self> {
        Self::learn_with_cross(
            read,
            train,
            seed,
            balanced,
            keep_rounds_for,
            hops,
            audit,
            unified,
            feedback,
            unified,
            primer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn learn_with_cross(
        read: &Lessons,
        train: &[[String; 3]],
        seed: u64,
        balanced: bool,
        keep_rounds_for: Option<usize>,
        hops: usize,
        audit: bool,
        unified: bool,
        feedback: bool,
        cross: bool,
        primer: Option<Box<Reader>>,
    ) -> Result<Self> {
        let lines = read
            .values()
            .flatten()
            .map(String::as_str)
            .chain(train.iter().map(|r| r[1].as_str()));
        let memory = if unified {
            blocks::memory(lines, seed, primer.as_ref().map(|r| &r.memory))
        } else {
            SlimHippocampus::from_corpus(lines, seed)
        };
        let snapshot = HippocampusPrefix::capture(&memory);
        let course = unified
            .then(|| known::Course::fit(&memory, &curriculum(train, &memory)?, seed))
            .transpose()?
            .map(|c| c.audited(audit));
        // No tags, people or conclusions inherited from the Han Xin corpus.
        let mut book = course.as_ref().and_then(known::Course::book);
        if let (Some(b), Some(old)) = (
            &mut book,
            primer.as_ref().and_then(|p| p.encoder.book.as_ref()),
        ) {
            Arc::make_mut(b).inherit(old);
        }
        let encoder = Encoder {
            book,
            memory: course.as_ref().and_then(known::Course::index),
            vocab: Default::default(),
            contexts: Default::default(),
            referents: Default::default(),
            singletons: Default::default(),
            prior: Default::default(),
            inferred: Default::default(),
            seed,
            frozen: Vec::new(),
            relay: false,
        };
        let stub = Story {
            event: "",
            rest: vec![],
        };
        let mut examples = Vec::new();
        let mut targets = Vec::new();
        let mut old_count = None;
        for (idx, [title, q, a]) in train.iter().enumerate() {
            if keep_rounds_for == Some(idx) {
                old_count = Some(targets.len());
            }
            let passage = read
                .get(title)
                .ok_or_else(|| format!("unknown lesson {title}"))?;
            let bits = labels(passage, a)?;
            let opening = encoder
                .book
                .as_ref()
                .and_then(|b| b.open(&memory, passage, seed));
            let view = opening.as_ref();
            let words = blocks::words(
                view.map_or(&memory.lexicon, |v| v.lexicon(&memory.lexicon)),
                q,
            );
            let reading = course
                .as_ref()
                .map(|c| c.read_in(q, Some((&words, view))))
                .transpose()?;
            let prior = prior_reading(primer.as_deref(), course.as_ref(), q, &words, passage)?;
            let start = words.len();
            for i in schedule(&bits, balanced) {
                let mut tokens = pair_in(&memory, &encoder, q, &passage[i], view)?;
                if let Some(r) = &reading {
                    annotate(&mut tokens, start, r, &passage[i]);
                }
                if let Some(r) = &prior {
                    annotate(&mut tokens, start, r, &passage[i]);
                }
                examples.push((tokens.clone(), tokens, &stub));
                targets.push(bits[i]);
            }
        }
        let count = targets.len();
        let rounds = independent::switch_epochs(old_count.unwrap_or(count));
        println!(
            "每轮候选 {count} 其中应选 {} 最大练习轮数 {}",
            targets.iter().filter(|&&b| b).count(),
            rounds
        );
        let switch = independent::continue_switch_cross(
            &examples,
            &encoder,
            &targets,
            seed,
            rounds,
            primer.as_ref().map(|r| &r.switch),
            cross,
        );
        let mut reader = Self {
            assemble: false,
            directed_reread: false,
            inference: None,
            silent: None,
            student: None,
            primer,
            memory,
            encoder,
            switch,
            cycle: None,
            course,
            verbose: false,
            reread: unified,
            cross,
        };
        if hops > 0 {
            reader.cycle = Some(bidirectional::Loop::fit(
                &mut reader,
                read,
                train,
                balanced,
                rounds,
                audit,
                hops,
                feedback && unified,
            )?);
        }
        snapshot.verify(&reader.memory)?;
        Ok(reader)
    }
    fn open(&self, passage: &[String]) -> Option<blocks::Opening> {
        self.encoder
            .book
            .as_ref()?
            .open(&self.memory, passage, self.encoder.seed)
    }
    fn answer(&self, passage: &[String], question: &str) -> Result<String> {
        let mut out = String::new();
        let view = self.open(passage);
        for sentence in passage {
            let tokens = pair_in(
                &self.memory,
                &self.encoder,
                question,
                sentence,
                view.as_ref(),
            )?;
            if self.switch.predict(&tokens).is_some() {
                out.push_str(sentence);
            }
        }
        Ok(out)
    }
}

struct Attempt {
    route: Option<bidirectional::assembly::Trace>,
    paused: Option<Box<bidirectional::PausedAnswer>>,
    /// Non-final snapshot retained separately from `answer` when `paused.is_some()` (B46).
    #[allow(dead_code)]
    partial: Option<String>,
    silent: Option<String>,
    original: Option<String>,
    control: Option<(String, String)>,
    answer: String,
    swapped: String,
    /// True iff this completed attempt received a rotated answer from another completed sibling.
    rotated: bool,
}

fn rotate_answers(questions: &[[String; 2]], attempts: &mut [Attempt]) -> Result<()> {
    let mut by_title = BTreeMap::<&str, (usize, Vec<usize>)>::new();
    for (i, [title, _]) in questions.iter().enumerate() {
        let entry = by_title.entry(title).or_default();
        entry.0 += 1;
        // B46: Exclude paused attempts so non-final snapshots never enter or receive rotation.
        if attempts[i].paused.is_none() {
            entry.1.push(i);
        }
    }
    for (total, completed) in by_title.values() {
        if *total < 2 {
            return Err("need two questions for rotation".into());
        }
        if completed.len() < 2 {
            continue;
        }
        for (j, &i) in completed.iter().enumerate() {
            attempts[i].swapped = attempts[completed[(j + 1) % completed.len()]].answer.clone();
            attempts[i].rotated = true;
        }
    }
    Ok(())
}

fn answer_all(model: &Reader, read: &Lessons, questions: &[[String; 2]]) -> Result<Vec<Attempt>> {
    let mut attempts = Vec::new();
    let mut cost = bidirectional::Cost::default();
    cost.capture = model.student.is_some();
    for [title, q] in questions {
        let passage = read
            .get(title)
            .ok_or_else(|| format!("unknown lesson {title}"))?;
        let mut answer = if let Some(cycle) = &model.cycle {
            match cycle.answer_resumable(model, passage, q, None, &mut cost)? {
                bidirectional::AnswerOutcome::Completed(ans) => ans,
                bidirectional::AnswerOutcome::Paused {
                    partial,
                    checkpoint,
                } => {
                    // B46: Isolate paused runs BEFORE silent/student draft consumption & rotation.
                    cost.draft = None;
                    cost.control = None;
                    attempts.push(Attempt {
                        route: cost.route.take(),
                        paused: Some(checkpoint),
                        partial: Some(partial),
                        silent: None,
                        original: None,
                        control: None,
                        answer: String::new(),
                        swapped: String::new(),
                        rotated: false,
                    });
                    continue;
                }
            }
        } else {
            model.answer(passage, q)?
        };
        let silent = model
            .silent
            .as_ref()
            .map(|s| {
                let draft = cost
                    .draft
                    .as_ref()
                    .ok_or("missing completed draft for silent replay")?
                    .clone();
                s.apply(model, passage, q, draft)
            })
            .transpose()?;
        let original = if let Some(student) = &model.student {
            let draft = cost
                .draft
                .take()
                .ok_or("missing completed draft for student replay")?;
            let replay = student.apply(model, passage, q, draft)?;
            Some(std::mem::replace(&mut answer, replay))
        } else {
            None
        };
        attempts.push(Attempt {
            route: cost.route.take(),
            paused: None,
            partial: None,
            silent,
            original,
            control: cost.control.take(),
            answer,
            swapped: String::new(),
            rotated: false,
        });
    }
    rotate_answers(questions, &mut attempts)?;
    if model.cycle.is_some() {
        cost.report();
    }
    Ok(attempts)
}

fn grade(
    name: &str,
    read: &Lessons,
    qs: &[[String; 2]],
    replies: &[Attempt],
    key: &[[String; 3]],
    verbose: bool,
) -> Result<()> {
    if qs.len() != key.len() || replies.len() != qs.len() {
        return Err("incomplete grading key".into());
    }
    let (mut exact, mut rotated, mut changed, mut silent) = (0, 0, 0, 0);
    let (mut completed_n, mut paused_n, mut rotated_n) = (0usize, 0usize, 0usize);
    let mut paired = [0usize; 5];
    let mut outside = [0usize; 4];
    let mut routed = [0usize; 4];
    let mut inferred = [0usize; 4];
    let mut explored = [0usize; 8];
    let mut term_reasons = BTreeMap::<&'static str, usize>::new();
    let mut stops = BTreeMap::new();
    let (mut correct, mut proposed, mut required) = (0, 0, 0);
    for (([title, q], attempt), [book, prompt, gold]) in qs.iter().zip(replies).zip(key) {
        if (title, q) != (book, prompt) {
            return Err(format!("key does not match {q}").into());
        }
        let expected = labels(&read[title], gold)?;
        if attempt.paused.is_some() {
            // B46: Paused attempts are reported separately and NEVER counted in accuracy, rotation,
            // routing, silent, student-replay, or required-sentence denominators.
            paused_n += 1;
            if let Some(exp) = attempt.route.as_ref().and_then(|r| r.exploration.as_ref()) {
                explored[0] += 1;
                explored[1] += exp.rounds.iter().map(|r| r.proposed).sum::<usize>();
                explored[2] += exp.rounds.iter().map(|r| r.evaluated).sum::<usize>();
                *term_reasons.entry("budget").or_insert(0) += 1;
            }
            if verbose {
                println!("{name}\t{title}\t{q}\t[PAUSED]\t{gold}");
            }
            continue;
        }
        completed_n += 1;
        if let Some(route) = &attempt.route {
            if let Some([count, changed, flipped]) = route.inference_counts() {
                inferred[0] += 1;
                inferred[1] += usize::from(count > 0);
                inferred[2] += changed;
                inferred[3] += flipped;
            }
            if let Some(exp) = &route.exploration {
                explored[0] += 1;
                explored[1] += exp.rounds.iter().map(|r| r.proposed).sum::<usize>();
                explored[2] += exp.rounds.iter().map(|r| r.evaluated).sum::<usize>();
                explored[3] += usize::from(exp.gained_independent_path);
                explored[4] += exp.higher_candidates_count;
                explored[5] += exp.higher_reused_total;
                explored[6] += exp.descent_verified_total;
                explored[7] += usize::from(exp.unchanged_nonempty_with_new_path);
                let reason = match exp.termination {
                    bidirectional::inference::explore::TerminationReason::PoolExhausted => "pool_exhausted",
                    bidirectional::inference::explore::TerminationReason::ZeroSignal => "zero_signal",
                    bidirectional::inference::explore::TerminationReason::AllFalsified => "all_falsified",
                    bidirectional::inference::explore::TerminationReason::RedundantOnly => "redundant_only",
                    bidirectional::inference::explore::TerminationReason::InsufficientEvidence => "insufficient",
                    bidirectional::inference::explore::TerminationReason::MaterialUnverifiedOnly => "material_only",
                    bidirectional::inference::explore::TerminationReason::FixedPointNoProgress => "no_progress",
                    bidirectional::inference::explore::TerminationReason::VerifiedAnswerReady => "verified_ready",
                    bidirectional::inference::explore::TerminationReason::LowResidualStopped => "low_residual",
                    bidirectional::inference::explore::TerminationReason::BudgetReached => "budget",
                };
                *term_reasons.entry(reason).or_insert(0) += 1;
            }
            let idx = if route.accepted() { 0 } else { 2 };
            routed[idx] += 1;
            routed[idx + 1] += usize::from(attempt.original.as_ref().unwrap_or(&attempt.answer) == gold);
            *stops.entry(route.stage).or_insert(0usize) += 1;
        }
        let selected = if attempt.answer.is_empty() {
            vec![false; expected.len()]
        } else {
            labels(&read[title], &attempt.answer)?
        };
        for (a, b) in selected.into_iter().zip(expected) {
            correct += usize::from(a && b);
            proposed += usize::from(a);
            required += usize::from(b);
        }
        let dynamic = attempt.original.as_ref().unwrap_or(&attempt.answer);
        if attempt.original.is_some() {
            outside[0] += usize::from(dynamic == gold);
            outside[1] += usize::from(dynamic != gold && &attempt.answer == gold);
            outside[2] += usize::from(dynamic == gold && &attempt.answer != gold);
            outside[3] += usize::from(dynamic != &attempt.answer);
            if verbose && dynamic != &attempt.answer {
                println!(
                    "经验明细\t{name}\t{title}\t{q}\t{dynamic}\t{}\t{gold}",
                    attempt.answer
                );
            }
        }
        if let Some((coarse, candidate)) = &attempt.control {
            paired[0] += usize::from(coarse == gold);
            paired[1] += usize::from(candidate == gold);
            paired[2] += usize::from(coarse != gold && dynamic == gold);
            paired[3] += usize::from(coarse == gold && dynamic != gold);
            paired[4] += usize::from(candidate != dynamic);
            if verbose && (dynamic != coarse || dynamic != candidate) {
                println!(
                    "对照明细\t{name}\t{title}\t{q}\t{coarse}\t{candidate}\t{}\t{gold}",
                    dynamic
                );
            }
        }
        silent += usize::from(attempt.answer.is_empty());
        exact += usize::from(&attempt.answer == gold);
        if attempt.rotated {
            rotated_n += 1;
            rotated += usize::from(&attempt.swapped == gold);
            changed += usize::from(attempt.swapped != attempt.answer);
        }
        if verbose {
            println!("{name}\t{title}\t{q}\t{}\t{gold}", attempt.answer);
        }
    }
    if inferred[0] > 0 {
        println!(
            "矩阵推新关系 {name} 总题 {} 有候选 {} 回送改分 {} 回送改选 {}",
            inferred[0], inferred[1], inferred[2], inferred[3]
        );
    }
    if explored[0] > 0 || paused_n > 0 {
        println!(
            "矩阵定向探索 {name} 题 {} 提名 {} 实查 {} 独立复现 {} 高层候选 {} 高层复用 {} 下潜验证 {} 非空不变获新路 {} 暂停 {} 停机 {term_reasons:?}",
            explored[0], explored[1], explored[2], explored[3], explored[4], explored[5], explored[6], explored[7], paused_n
        );
    }
    if !stops.is_empty() {
        let counts = |n, correct| if n == 0 { "无".to_owned() } else { format!("{correct}/{n}") };
        println!(
            "关系装配 {name} 下潜全对 {} 回退全对 {} 阶段 {stops:?}",
            counts(routed[0], routed[1]), counts(routed[2], routed[3])
        );
    }
    let replay = completed_n > 0
        && replies
            .iter()
            .filter(|a| a.paused.is_none())
            .all(|a| a.original.is_some());
    if completed_n > 0
        && replies
            .iter()
            .filter(|a| a.paused.is_none())
            .all(|a| a.silent.is_some())
    {
        let mut without = 0;
        let mut changes = 0;
        for (a, [_, _, gold]) in replies.iter().zip(key) {
            if a.paused.is_some() {
                continue;
            }
            let old = a.silent.as_ref().unwrap();
            without += usize::from(old == gold);
            changes += usize::from(old != &a.answer);
        }
        println!(
            "问答对照 {name} 不问 {without} 追问 {exact} 总题 {completed_n} 改答 {changes}"
        );
    }
    if replay {
        println!(
            "课堂对照 {name} 原答 {} 复用 {exact} 总题 {completed_n} 改对 {} 改错 {} 改答 {}",
            outside[0],
            outside[1],
            outside[2],
            outside[3]
        );
    }
    if completed_n > 0
        && replies
            .iter()
            .filter(|a| a.paused.is_none())
            .all(|a| a.control.is_some())
    {
        let initial = if replay { outside[0] } else { exact };
        println!("重读对照 {name} 初读 {} 反哺复算 {} 动态 {initial} 总题 {completed_n} 改对 {} 改错 {} 空答回退 {}",paired[0],paired[1],paired[2],paired[3],paired[4]);
    }
    if paused_n == 0 {
        println!("{name} 整题 {exact}/{completed_n} 命中句 {correct} 提交 {proposed} 目标 {required} 空答 {silent} 轮换后整题 {rotated} 换问改变 {changed}");
    } else {
        println!("{name} 整题 {exact}/{completed_n} 命中句 {correct} 提交 {proposed} 目标 {required} 空答 {silent} 轮换后整题 {rotated}/{rotated_n} 换问改变 {changed} 暂停 {paused_n}");
    }
    Ok(())
}

fn supplement(read: &mut Lessons, train: &mut Table<3>, with_questions: bool) -> Result<()> {
    let extra = lessons("life/read")?;
    if extra.keys().any(|t| read.contains_key(t)) {
        return Err("duplicate supplemental lesson".into());
    }
    if with_questions {
        let more = load::<3>("life/train")?;
        for [title, _, a] in &more {
            let passage = extra
                .get(title)
                .ok_or_else(|| format!("missing supplemental reading {title}"))?;
            labels(passage, a)?;
        }
        train.extend(more);
    }
    read.extend(extra);
    Ok(())
}

// Hold out every fourth passage in teaching order. The reserved text
// and questions never enter mining, initial fitting or consolidation.
fn classroom(
    read: &Lessons,
    train: &Table<3>,
    split: bool,
    reserve: bool,
) -> (Lessons, Table<3>, Table<3>, Table<3>) {
    if !split {
        return (read.clone(), train.clone(), train.clone(), vec![]);
    }
    let mut titles = BTreeMap::new();
    for [title, _, _] in train {
        let next = titles.len();
        titles.entry(title).or_insert(next % 4);
    }
    let (practice, lesson): (Table<3>, Table<3>) = train
        .iter()
        .cloned()
        .partition(|[title, _, _]| titles[title] != 3);
    let (practice, bank) = practice
        .into_iter()
        .partition(|[title, _, _]| !reserve || titles[title] != 2);
    let mut book = read.clone();
    book.retain(|title, _| {
        titles
            .get(title)
            .is_none_or(|&i| i != 3 && (!reserve || i != 2))
    });
    (book, practice, lesson, bank)
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let directed_reread = args.iter().any(|s| s == "--directed-reread");
    let infer = directed_reread || args.iter().any(|s| s == "--infer-relations");
    let assemble = infer || args.iter().any(|s| s == "--assemble");
    let reserve = args.iter().any(|s| s == "--tutor-bank");
    let split = reserve || args.iter().any(|s| s == "--tutor-split");
    let tutor = split || args.iter().any(|s| s == "--tutor");
    let verbose = args.iter().any(|s| s == "--show");
    let balanced = args.iter().any(|s| s == "--balanced");
    let reading = args.iter().any(|s| s == "--life-read");
    let teaching = args.iter().any(|s| s == "--life-qa");
    let check = args.iter().any(|s| s == "--check-context");
    let keep = args.iter().any(|s| s == "--keep-rounds");
    let primer = args.iter().any(|s| s == "--primer");
    let reread = !args.iter().any(|s| s == "--no-reread");
    let no_cross = args.iter().any(|s| s == "--no-cross");
    let viz_path: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--viz")
        .map(|w| w[1].clone());
    let modes = args
        .iter()
        .filter(|s| {
            matches!(
                s.as_str(),
                "--single" | "--one-hop" | "--bidirectional" | "--unified"
            )
        })
        .count();
    if modes > 1 {
        return Err("choose one QA mode".into());
    }
    let hops = if args.iter().any(|s| s == "--one-hop") {
        1
    } else if args.iter().any(|s| s == "--single") {
        0
    } else {
        2
    };
    let unified = modes == 0 || args.iter().any(|s| s == "--unified");
    if infer && no_cross {
        return Err("--infer-relations needs cross-relation attention".into());
    }
    if assemble && !unified {
        return Err("--assemble needs unified passage rooms".into());
    }
    let audit = args.iter().any(|s| s == "--audit");
    if tutor && (!unified || (split && keep)) {
        return Err(
            "whole-answer practice needs unified training and --tutor-split excludes --keep-rounds"
                .into(),
        );
    }
    if primer && !unified {
        return Err("--primer needs unified training".into());
    }
    if audit && hops == 0 {
        return Err("--audit needs a cross-sentence reader".into());
    }
    if keep && !teaching {
        return Err("--keep-rounds requires --life-qa".into());
    }
    if reading && teaching {
        return Err("choose either --life-read or --life-qa".into());
    }
    let mut seeds: Vec<u64> = Vec::new();
    let mut skip_next = false;
    for s in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if s == "--viz" {
            skip_next = true;
            continue;
        }
        if matches!(
            s.as_str(),
            "--show"
                | "--assemble"
                | "--infer-relations"
                | "--directed-reread"
                | "--balanced"
                | "--life-read"
                | "--life-qa"
                | "--check-context"
                | "--keep-rounds"
                | "--bidirectional"
                | "--unified"
                | "--no-feedback"
                | "--no-reread"
                | "--no-cross"
                | "--tutor"
                | "--tutor-split"
                | "--tutor-bank"
                | "--primer"
                | "--single"
                | "--one-hop"
                | "--audit"
        ) {
            continue;
        }
        seeds.push(s.parse()?);
    }
    let seeds = if seeds.is_empty() {
        vec![31, 57, 101, 2048, 20261213]
    } else {
        seeds
    };
    let cross = unified && !no_cross;
    let mut read = lessons("read")?;
    println!("问答模式 统一训练 {unified} 跨句跳数 {hops} 跨关系3D {cross} 全量核对 {audit}");
    let mut train = load::<3>("train")?;
    // The original practice score always uses exactly the same questions.
    let original = train.len();
    if reading || teaching {
        supplement(&mut read, &mut train, teaching)?;
    }
    let practice: Vec<_> = train
        .iter()
        .map(|[t, q, _]| [t.clone(), q.clone()])
        .collect();
    for (seed_idx, &seed) in seeds.iter().enumerate() {
        let mut viz_questions: Vec<independent::VizQuestion> = Vec::new();
        let capture_viz = viz_path.is_some() && seed_idx == 0;
        println!("seed {seed} 平衡练习 {balanced}");
        let feedback = !args.iter().any(|s| s == "--no-feedback");
        let first = if primer {
            let book = lessons("primer/read")?;
            let qa = load::<3>("primer/train")?;
            println!("seed {seed} 启蒙 篇 {} 问答 {}", book.len(), qa.len());
            let (intro, initial, drills, bank) = classroom(&book, &qa, split, reserve);
            let mut first = Reader::learn_with_cross(
                &intro, &initial, seed, balanced, None, hops, audit, true, feedback, cross, None,
            )?;
            first.reread = reread;
            first.assemble = assemble;
            first.directed_reread = directed_reread;
            if directed_reread {
                first.inference = Some(bidirectional::inference::Model::fit_directed(
                    &first, &intro, &initial,
                )?);
            } else if infer {
                first.inference = Some(bidirectional::inference::Model::fit(&first)?);
            }
            if tutor {
                bidirectional::seminar::teach(&mut first, &book, &drills, &bank, verbose)?;
            }
            first.verbose = verbose;
            let practice: Vec<_> = qa.iter().map(|[t, q, _]| [t.clone(), q.clone()]).collect();
            let trained = answer_all(&first, &book, &practice)?;
            let probe = lessons("primer/check_read")?;
            let questions = load("primer/check")?;
            let answers = answer_all(&first, &probe, &questions)?;
            let primer_key = load::<3>("primer/check_key")?;
            grade("启蒙练习", &book, &practice, &trained, &qa, verbose)?;
            grade(
                "启蒙新组合",
                &probe,
                &questions,
                &answers,
                &primer_key,
                verbose,
            )?;
            if capture_viz {
                if let Some(cycle) = &first.cycle {
                    for (([t, q], a), [_, _, gold]) in
                        questions.iter().zip(&answers).zip(&primer_key).take(6)
                    {
                        if a.route.as_ref().is_some_and(|t| t.accepted() || t.inference_counts().is_some()) {
                            println!("旧版可视化略过已装配题 {t} {q}，请用 --show 查看下潜轨迹");
                            continue;
                        }
                        viz_questions.push(cycle.trace_question(
                            &first,
                            "启蒙新组合",
                            t,
                            &probe[t],
                            q,
                            gold,
                            &a.answer,
                        )?);
                    }
                }
            }
            if let Some(cycle) = &first.cycle {
                let applied = cycle.apply_lexicon_feedback(&mut first.memory);
                if applied > 0 {
                    println!("阶段间推理反哺海马体 拆块边界 {applied} 个");
                }
            }
            println!("seed {seed} 一年级 阶段二");
            Some(Box::new(first))
        } else {
            None
        };
        if reading || teaching {
            println!("生活短读 总篇数 {} 总问答 {}", read.len(), train.len());
        }
        let (intro, initial, drills, bank) = classroom(&read, &train, split, reserve);
        let mut model = Reader::learn_with_cross(
            &intro,
            &initial,
            seed,
            balanced,
            keep.then_some(original),
            hops,
            audit,
            unified,
            feedback,
            cross,
            first,
        )?;
        model.reread = unified && reread;
        model.assemble = assemble;
        model.directed_reread = directed_reread;
        if directed_reread {
            model.inference = Some(bidirectional::inference::Model::fit_directed(
                &model, &intro, &initial,
            )?);
        } else if infer {
            model.inference = Some(bidirectional::inference::Model::fit(&model)?);
        }
        if tutor {
            bidirectional::seminar::teach(&mut model, &read, &drills, &bank, verbose)?;
        }
        let fit = answer_all(&model, &read, &practice)?;
        model.verbose = verbose;
        let review = load("review")?;
        let retest = answer_all(&model, &read, &review)?;
        let unseen = lessons("new_read")?;
        if unseen.keys().any(|t| read.contains_key(t)) {
            return Err("overlapping lessons".into());
        }
        let transfer = load("transfer")?;
        let exam = answer_all(&model, &unseen, &transfer)?;
        let context = if check {
            let texts = lessons("life/check_read")?;
            let qs = load("life/check")?;
            let answers = answer_all(&model, &texts, &qs)?;
            Some((texts, qs, answers))
        } else {
            None
        };
        // The teacher opens the keys only after all predictions are final.
        grade(
            "训练",
            &read,
            &practice[..original],
            &fit[..original],
            &train[..original],
            verbose,
        )?;
        if teaching {
            grade(
                "补课",
                &read,
                &practice[original..],
                &fit[original..],
                &train[original..],
                verbose,
            )?;
        }
        let review_key = load::<3>("teacher/review")?;
        grade("同课", &read, &review, &retest, &review_key, verbose)?;
        let transfer_key = load::<3>("teacher/transfer")?;
        grade("新课", &unseen, &transfer, &exam, &transfer_key, verbose)?;
        if let Some((texts, qs, answers)) = context {
            let check_key = load::<3>("life/teacher/check")?;
            grade("换位", &texts, &qs, &answers, &check_key, verbose)?;
            if verbose {
                if let Some(cycle) = &model.cycle {
                    for (([t, q], a), [_, _, gold]) in
                        qs.iter().zip(&answers).zip(&check_key)
                    {
                        if a.route.as_ref().is_some_and(|t| t.accepted() || t.inference_counts().is_some()) {
                            continue; // --show already printed the actual descent.
                        }
                        println!("路径解释\t换位\t{t}\t{q}");
                        for line in cycle.explain_paths(&model, t, &texts[t], q, gold, &a.answer)? {
                            println!("{line}");
                        }
                    }
                }
            }
            if capture_viz {
                if let Some(cycle) = &model.cycle {
                    for (([t, q], a), [_, _, gold]) in
                        qs.iter().zip(&answers).zip(&check_key)
                    {
                        if a.route.as_ref().is_some_and(|t| t.accepted() || t.inference_counts().is_some()) {
                            println!("旧版可视化略过已装配题 {t} {q}，请用 --show 查看下潜轨迹");
                            continue;
                        }
                        viz_questions.push(cycle.trace_question(
                            &model,
                            "换位",
                            t,
                            &texts[t],
                            q,
                            gold,
                            &a.answer,
                        )?);
                    }
                }
            }
        }
        if capture_viz {
            if let Some(cycle) = &model.cycle {
                for (([t, q], a), [_, _, gold]) in
                    review.iter().zip(&retest).zip(&review_key).take(8)
                {
                    if a.route.as_ref().is_some_and(|t| t.accepted() || t.inference_counts().is_some()) {
                        println!("旧版可视化略过已装配题 {t} {q}，请用 --show 查看下潜轨迹");
                        continue;
                    }
                    viz_questions.push(cycle.trace_question(
                        &model,
                        "同课",
                        t,
                        &read[t],
                        q,
                        gold,
                        &a.answer,
                    )?);
                }
                for (([t, q], a), [_, _, gold]) in
                    transfer.iter().zip(&exam).zip(&transfer_key).take(6)
                {
                    if a.route.as_ref().is_some_and(|t| t.accepted() || t.inference_counts().is_some()) {
                        println!("旧版可视化略过已装配题 {t} {q}，请用 --show 查看下潜轨迹");
                        continue;
                    }
                    viz_questions.push(cycle.trace_question(
                        &model,
                        "新课",
                        t,
                        &unseen[t],
                        q,
                        gold,
                        &a.answer,
                    )?);
                }
            }
            if let Some(path) = &viz_path {
                let report = independent::VizReport {
                    seed,
                    questions: viz_questions,
                };
                if let Some(parent) = Path::new(path).parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
                println!("已导出 3D 运算轨迹图数据 -> {path} ({} 题)", report.questions.len());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primer_has_independent_questions_and_extractable_answers() -> Result<()> {
        let book = lessons("primer/read")?;
        let qa = load::<3>("primer/train")?;
        let prompts: BTreeSet<_> = qa.iter().map(|r| &r[1]).collect();
        assert_eq!(prompts.len(), qa.len());
        for [title, _, answer] in &qa {
            let bits = labels(&book[title], answer)?;
            assert!(bits.contains(&false));
        }
        for name in [
            "primer/check",
            "review",
            "transfer",
            "life/check",
            "explain",
        ] {
            for [_, q] in load::<2>(name)? {
                assert!(!prompts.contains(&q), "{q}");
            }
        }
        for [_, q, _] in load::<3>("train")? {
            assert!(!prompts.contains(&q));
        }
        let sentences: BTreeSet<_> = book.values().flatten().collect();
        for name in ["primer/check_read", "read", "new_read", "life/check_read"] {
            let other = lessons(name)?;
            for s in other.values().flatten() {
                assert!(!sentences.contains(s), "{s}");
            }
        }
        let probe = lessons("primer/check_read")?;
        let questions = load::<2>("primer/check")?;
        let key = load::<3>("primer/check_key")?;
        assert_eq!(questions.len(), key.len());
        for ([t, q], [book, question, a]) in questions.iter().zip(&key) {
            assert_eq!((t, q), (book, question));
            labels(&probe[t], a)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "teacher follow-up on frozen primer readers; never train on probes"]
    fn primer_follow_up() -> Result<()> {
        let book = lessons("primer/read")?;
        let qa = load::<3>("primer/train")?;
        let texts = lessons("primer/follow_read")?;
        let questions = load::<2>("primer/follow")?;
        for seed in [31, 57, 101, 2048, 20261213] {
            let reader = Reader::learn(&book, &qa, seed, false, None, 2, true, true, true, None)?;
            let attempts = answer_all(&reader, &texts, &questions)?;
            grade(
                &format!("追测{seed}"),
                &texts,
                &questions,
                &attempts,
                &load("primer/follow_key")?,
                true,
            )?;
        }
        Ok(())
    }

    #[test]
    fn one_prompt_cannot_teach_itself_by_repetition() -> Result<()> {
        let row = ["a", "x？", "日日。"].map(str::to_owned);
        let mut data = vec![row.clone(), row];
        let memory = SlimHippocampus::from_corpus(std::iter::empty(), 31);
        let rows = curriculum(&data, &memory)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].rest, ["日", "日日"]);
        data[1][2] = "月。".into();
        assert!(curriculum(&data, &memory).is_err());
        Ok(())
    }

    #[test]
    fn frozen_course_reads_only_local_material_and_keeps_operands_separate() -> Result<()> {
        let data: Vec<_> = [
            ("甲", "日月"),
            ("乙", "日月"),
            ("丙", "日月"),
            ("丁", "日月"),
            ("戊", "山川"),
            ("己", "山川"),
            ("庚", "山川"),
            ("辛", "山川"),
        ]
        .into_iter()
        .map(|(q, a)| ["课".into(), format!("{q}？"), format!("{a}。")])
        .collect();
        let memory = SlimHippocampus::from_corpus(data.iter().map(|r| r[1].as_str()), 31);
        let course = known::Course::fit(&memory, &curriculum(&data, &memory)?, 31)?.audited(true);
        let first = course.read(&data[0][1])?;
        assert!(!first.tags.is_empty());
        assert!(first.tags.iter().all(|(s, _, _)| data[0][2].contains(s)));
        assert!(first.visited <= first.dense);
        let _ = course.read("从未读过的问题？")?;
        let again = course.read(&data[0][1])?;
        assert_eq!(first.tags, again.tags);
        assert_eq!(first.confirmed, again.confirmed);
        assert_eq!(first.question, again.question);
        Ok(())
    }

    #[test]
    fn supplemental_practice_keeps_old_rows_and_excludes_tests() -> Result<()> {
        let original = load::<3>("train")?;
        let mut read_only = lessons("read")?;
        let mut read_qa = read_only.clone();
        let mut train = original.clone();
        supplement(&mut read_only, &mut train, false)?;
        assert_eq!(train, original);
        supplement(&mut read_qa, &mut train, true)?;
        assert_eq!(read_only, read_qa);
        assert_eq!(&train[..original.len()], original.as_slice());
        assert_eq!((read_qa.len(), train.len() - original.len()), (24, 24));
        let prompts: BTreeSet<_> = train.iter().map(|r| &r[1]).collect();
        assert_eq!(prompts.len(), train.len());
        for name in ["review", "transfer", "explain", "life/check"] {
            for [_, q] in load::<2>(name)? {
                assert!(!prompts.contains(&q));
            }
        }
        for book in [lessons("new_read")?, lessons("life/check_read")?] {
            assert!(book.keys().all(|t| !read_qa.contains_key(t)));
        }
        Ok(())
    }

    #[test]
    fn context_probe_requires_opposite_decisions_on_shared_sentences() -> Result<()> {
        let read = lessons("life/check_read")?;
        let qs = load::<2>("life/check")?;
        let key = load::<3>("life/teacher/check")?;
        assert_eq!((qs.len(), key.len()), (4, 4));
        for ([title, q], [t, p, a]) in qs.iter().zip(&key) {
            assert_eq!((title, q), (t, p));
            let bits = labels(&read[t], a)?;
            let [other, _, answer] = key.iter().find(|[u, r, _]| u != t && r == q).unwrap();
            let other_bits = labels(&read[other], answer)?;
            assert!(read[t].iter().zip(&bits).any(|(s, b)| {
                read[other]
                    .iter()
                    .zip(&other_bits)
                    .any(|(x, y)| x == s && y != b)
            }));
        }
        Ok(())
    }

    #[test]
    fn selection_preserves_original_order_and_multiplicity() {
        let passage = ["甲。".into(), "乙。".into(), "丙。".into()];
        assert_eq!(labels(&passage, "甲。丙。").unwrap(), [true, false, true]);
        for a in ["丙。甲。", "乙。乙。", "甲。丁。", ""] {
            assert!(labels(&passage, a).is_err());
        }
    }

    #[test]
    fn practice_changes_exposure_only() {
        for bits in [
            vec![true, false, false, false],
            vec![true, false, true, false, false],
        ] {
            let ids = schedule(&bits, true);
            assert_eq!(ids.iter().filter(|&&i| bits[i]).count() * 2, ids.len());
            assert_eq!(
                ids.into_iter().collect::<BTreeSet<_>>(),
                (0..bits.len()).collect()
            );
        }
    }

    #[test]
    fn new_lessons_and_questions_are_disjoint_and_keys_align() -> Result<()> {
        let mut read = lessons("read")?;
        let new = lessons("new_read")?;
        assert_eq!((read.len(), new.len()), (16, 4));
        assert!(new.keys().all(|t| !read.contains_key(t)));
        let mut questions = BTreeSet::new();
        let train = load::<3>("train")?;
        assert_eq!(train.len(), 64);
        for [t, q, a] in train {
            labels(&read[&t], &a)?;
            assert!(questions.insert(q));
        }
        let old = read.clone();
        read.extend(new.clone());
        for (name, book, n) in [
            ("review", &old, 32),
            ("transfer", &new, 16),
            ("explain", &read, 20),
        ] {
            let prompts = load::<2>(name)?;
            let key = load::<3>(&format!("teacher/{name}"))?;
            assert_eq!((prompts.len(), key.len()), (n, n));
            for ([t, q], [title, prompt, a]) in prompts.into_iter().zip(key) {
                assert_eq!((&t, &q), (&title, &prompt));
                assert!(book.contains_key(&t) && questions.insert(q));
                if name != "explain" {
                    labels(&book[&t], &a)?;
                }
            }
        }
        assert_eq!(questions.len(), 132);
        Ok(())
    }
}
