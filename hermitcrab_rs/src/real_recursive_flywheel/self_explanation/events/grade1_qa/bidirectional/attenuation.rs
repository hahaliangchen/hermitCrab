//! Frozen, post-grading probe. Keys never enter scoring or feedback.
use super::*;
use independent::attenuation::Gate;
use serde_json::json;
use std::io::{BufWriter, Write};
mod cumulative;

fn replay(r: &Reader, g: &Graph, gate: Gate) -> Vec<f64> {
    let cycle = r.cycle.as_ref().unwrap();
    let raw: Vec<_> = g
        .lower_rows()
        .iter()
        .enumerate()
        .map(|(i, t)| gate.score(&r.switch, i, t))
        .collect();
    let mut rows = Vec::new();
    let mut base = Vec::new();
    for root in 0..raw.len() {
        let mut hidden = raw.clone();
        hidden[root] = 0.; // Existing no-self-relay rule, unrelated to the gate.
        let incoming = (0..raw.len())
            .map(|s| {
                if s == root {
                    0.
                } else {
                    gate.score(cycle.middle.as_ref().unwrap(), s, &g.enrich(&hidden, s))
                }
            })
            .collect::<Vec<_>>();
        let row = g.enrich(&incoming, root);
        base.push(gate.score(&cycle.upper, root, &row));
        rows.push(row);
    }
    let book = r.encoder.book.as_deref().unwrap();
    gate.forward(cycle.dual.as_ref().unwrap(), base, &rows, |id| {
        cycle
            .abstract_bank
            .room_meta
            .get(&id)
            .or_else(|| g.local_meta.get(&id))
            .or_else(|| book.chunks.meta.get(&id))
            .or_else(|| book.meta.get(&id))
    })
}

// Reuse the normal sparse scheduler and second reader. The gate belongs
// to the original tokenization only. A resegmented passage is read normally.
fn submit(
    r: &Reader,
    g: &Graph,
    text: &[String],
    q: &str,
    gate: Gate,
    scores: &[f64],
) -> Result<String> {
    let demand = |field: &Field, i: usize| {
        let mut d = g.demand(field, i);
        d.base = gate.score(field, i, &g.rows[i]);
        for (response, _) in &mut d.terms {
            gate.adjust_response(field, &g.rows[i], response);
        }
        d
    };
    let low = |s: usize| gate.score(&r.switch, s, &g.lower_rows()[s]);
    resubmit(r, text, q, scores, demand, low, &mut Submissions::default())
}

#[derive(Default)]
struct Submissions {
    answers: BTreeMap<(Vec<bool>, Vec<bool>), String>,
    disputed: Vec<bool>,
    base: Vec<f64>,
    pulled: Vec<Option<f64>>,
}
// Diagnostic replays must stop before the legacy answer override.
fn schedule_review<'a>(
    upper: &Field,
    middle: &Field,
    scores: &[f64],
    demand: impl Fn(&Field, usize) -> Demand<'a>,
    low: impl Fn(usize) -> f64 + Copy,
) -> (Vec<bool>, Vec<bool>, Vec<f64>, Vec<Option<f64>>) {
    let mut bottom = vec![None; scores.len()];
    let mut mids = BTreeMap::new();
    let mut cost = Cost::default();
    let bits: Vec<_> = scores.iter().map(|v| *v > 0.5).collect();
    let empty = !bits.contains(&true);
    let mut base = Vec::new();
    for i in 0..scores.len() {
        let d = demand(upper, i);
        base.push(d.base);
        d.resolve(
            &mut vec![None; scores.len()],
            |j| {
                mids.entry(j)
                    .or_insert_with(|| Middle {
                        demand: demand(middle, j),
                        parts: BTreeMap::new(),
                    })
                    .excluding(i, &mut bottom, low)
            },
            &mut cost,
        );
    }
    let disputed: Vec<_> = bits
        .iter()
        .enumerate()
        .map(|(i, &yes)| {
            empty
                || (base[i] > 0.5) != yes
                || bottom[i].map_or_else(|| yes && low(i) <= 0.5, |v| (v > 0.25) != yes)
        })
        .collect();
    (bits, disputed, base, bottom)
}

fn resubmit<'a>(
    r: &Reader,
    text: &[String],
    q: &str,
    scores: &[f64],
    demand: impl Fn(&Field, usize) -> Demand<'a>,
    low: impl Fn(usize) -> f64 + Copy,
    cache: &mut Submissions,
) -> Result<String> {
    let c = r.cycle.as_ref().unwrap();
    let (mut bits, disputed, base, bottom) =
        schedule_review(&c.upper, c.middle.as_ref().unwrap(), scores, demand, low);
    let key = (bits.clone(), disputed.clone());
    cache.disputed.clone_from(&disputed);
    cache.base = base;
    cache.pulled = bottom;
    if let Some(answer) = cache.answers.get(&key) {
        return Ok(answer.clone());
    }
    if disputed.contains(&true) {
        if let Some(detail) = &c.detail {
            detail.legacy_resolve(r, text, q, &disputed, &mut bits)?;
        }
    }
    let answer: String = text
        .iter()
        .zip(bits)
        .filter_map(|(s, b)| b.then_some(s.as_str()))
        .collect();
    cache.answers.insert(key, answer.clone());
    Ok(answer)
}

fn inspect(
    out: &mut impl Write,
    r: &Reader,
    set: &str,
    text: &[String],
    key: &[String; 3],
    attempt: &Attempt,
) -> Result<()> {
    let [title, q, gold] = key;
    let cycle = r.cycle.as_ref().unwrap();
    let book = r.encoder.book.as_deref().unwrap();
    let mut g = Graph::new(r, text, q)?;
    g.apply_abstract(&cycle.abstract_bank, Some(book));
    let raw = g.lower(&r.switch);
    let enriched: Vec<_> = (0..text.len())
        .map(|i| g.enrich(&g.incoming(&raw, cycle.middle.as_ref(), i), i))
        .collect();
    let info = |id: usize| {
        cycle
            .abstract_bank
            .room_meta
            .get(&id)
            .or_else(|| g.local_meta.get(&id))
            .or_else(|| book.chunks.meta.get(&id))
            .or_else(|| book.meta.get(&id))
    };
    let (query, sentences, _) = independent::pack_active_passage(&enriched, info);
    let base = g.scores(&r.switch, cycle.middle.as_ref(), &cycle.upper);
    let scores = cycle
        .dual
        .as_ref()
        .unwrap()
        .forward_passage(&base, &query, &sentences)
        .3;
    let selected: String = scores
        .iter()
        .zip(text)
        .filter(|(x, _)| **x > 0.5)
        .map(|(_, s)| s.as_str())
        .collect();
    assert_eq!(selected, attempt.control.as_ref().unwrap().0);
    let truth = labels(text, gold)?;
    let loss = |y: &[f64]| {
        y.iter()
            .zip(&truth)
            .map(|(v, &t)| 0.5 * (v - f64::from(t)).powi(2))
            .sum::<f64>()
    };
    let mut trials = Vec::new();
    let mut seen = BTreeSet::new();
    let mut best = None;
    let mut verified = Vec::new();
    for (i, row) in g.rows.iter().enumerate() {
        let prefix = row.iter().position(|t| t.text == "？").unwrap() + 1;
        for (token, t) in row.iter().enumerate() {
            let side = (token >= prefix).then_some(i);
            for (k, &(slot, _)) in t.grounded.iter().enumerate() {
                let ordinal = t.grounded[..k].iter().filter(|(s, _)| *s == slot).count();
                if !seen.insert((side, token, slot, ordinal)) {
                    continue;
                }
                let gate = Gate {
                    row: side,
                    token,
                    slot,
                    ordinal,
                    factor: 1.,
                };
                if trials.is_empty() {
                    assert_eq!(replay(r, &g, gate), scores);
                    assert_eq!(submit(r, &g, text, q, gate, &scores)?, attempt.answer);
                }
                let mut curve = Vec::new();
                for factor in [0.95, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1] {
                    let y = replay(r, &g, Gate { factor, ..gate });
                    let l = loss(&y);
                    assert!(l.is_finite());
                    if best.as_ref().is_none_or(|(value, _, _)| l < *value) {
                        best = Some((l, Gate { factor, ..gate }, y.clone()));
                    }
                    if selected != *gold
                        && l < loss(&scores)
                        && y.iter().map(|s| *s > 0.5).eq(truth.iter().copied())
                    {
                        let answer = submit(r, &g, text, q, Gate { factor, ..gate }, &y)?;
                        verified.push(json!([trials.len(), factor, answer]));
                    }
                    curve.push(json!([factor, l, y]));
                }
                trials.push(json!({"s":side,"token":token,"word":t.text,"slot":slot,
                    "ordinal":ordinal,"room":info(slot).map(|m|&m.label),"curve":curve}));
            }
        }
    }
    let (_, gate, y) = best.unwrap();
    let best_answer = submit(r, &g, text, q, gate, &y)?;
    writeln!(
        out,
        "{}",
        json!({"seed":r.encoder.seed,"set":set,"title":title,"q":q,"text":text,
        "gold":gold,"truth":truth,"answer":attempt.answer,"coarse":selected,
        "loss":loss(&scores),"scores":scores,"trials":trials,
        "best_answer":best_answer,"verified":verified})
    )?;
    out.flush()?;
    Ok(())
}

#[test]
#[ignore = "five-seed post-grading diagnostic, run explicitly per seed"]
fn frozen_relation_attenuation() -> Result<()> {
    run_probe("m1_attenuation", inspect)
}

fn run_probe(
    folder: &str,
    mut probe: impl FnMut(
        &mut BufWriter<std::fs::File>,
        &Reader,
        &str,
        &[String],
        &[String; 3],
        &Attempt,
    ) -> Result<()>,
) -> Result<()> {
    let seed = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../outputs")
        .join(folder);
    std::fs::create_dir_all(&path)?;
    let mut out = BufWriter::new(std::fs::File::create(path.join(format!("{seed}.jsonl")))?);
    let first_book = lessons("primer/read")?;
    let first_train = load("primer/train")?;
    let mut first = Reader::learn_with_cross(
        &first_book,
        &first_train,
        seed,
        false,
        None,
        2,
        true,
        true,
        true,
        true,
        None,
    )?;
    first
        .cycle
        .as_ref()
        .unwrap()
        .apply_lexicon_feedback(&mut first.memory);
    let read = lessons("read")?;
    let train = load::<3>("train")?;
    let r = Reader::learn_with_cross(
        &read,
        &train,
        seed,
        false,
        None,
        2,
        true,
        true,
        true,
        true,
        Some(Box::new(first)),
    )?;
    let before = HippocampusPrefix::capture(&r.memory);
    let unseen = lessons("new_read")?;
    let swap = lessons("life/check_read")?;
    let mut submitted = Vec::new();
    for (set, book, qs) in [
        (
            "train",
            &read,
            train
                .iter()
                .map(|[t, q, _]| [t.clone(), q.clone()])
                .collect(),
        ),
        ("review", &read, load("review")?),
        ("transfer", &unseen, load("transfer")?),
        ("swap", &swap, load("life/check")?),
    ] {
        // Archive the pre-feedback submission rule for these historical
        // interventions. Reproduce it before any holdout key is loaded.
        let mut answers = answer_all(&r, book, &qs)?;
        let c = r.cycle.as_ref().unwrap();
        for ([title, q], attempt) in qs.iter().zip(&mut answers) {
            let text = &book[title];
            let mut g = Graph::new(&r, text, q)?;
            g.apply_abstract(&c.abstract_bank, r.encoder.book.as_deref());
            let raw = g.lower(&r.switch);
            let rows: Vec<_> = (0..text.len())
                .map(|i| g.enrich(&g.incoming(&raw, c.middle.as_ref(), i), i))
                .collect();
            let (query, sentences) = c.pack(&r, &g, &rows);
            let base = g.scores(&r.switch, c.middle.as_ref(), &c.upper);
            let scores = c
                .dual
                .as_ref()
                .unwrap()
                .forward_passage(&base, &query, &sentences)
                .3;
            attempt.answer = resubmit(
                &r,
                text,
                q,
                &scores,
                |f, i| g.demand(f, i),
                |i| raw[i],
                &mut Submissions::default(),
            )?;
        }
        rotate_answers(&qs, &mut answers)?;
        submitted.push((set, book, qs, answers));
    }
    for ((set, book, qs, answers), keys) in submitted.into_iter().zip([
        train,
        load("teacher/review")?,
        load("teacher/transfer")?,
        load("life/teacher/check")?,
    ]) {
        grade(set, book, &qs, &answers, &keys, false)?;
        for (key, attempt) in keys.iter().zip(&answers) {
            if set != "train" || attempt.answer != key[2] {
                probe(&mut out, &r, set, &book[&key[0]], key, attempt)?;
            }
        }
    }
    before.verify(&r.memory)?;
    Ok(())
}
