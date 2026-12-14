//! Frozen contrast experiment. Submit baseline and training-only predictions
//! before opening any holdout keys. Per-question oracle directions never persist.
use super::*;
use independent::direction::{chosen, loss, Direction, View};
use serde_json::{json, Value};
use std::io::{BufWriter, Write};

pub(super) mod early;

struct Frames {
    normal: View,
    intact: View,
    masked: View,
}
fn frames(r: &Reader, text: &[String], q: &str) -> Result<Frames> {
    let c = r.cycle.as_ref().unwrap();
    let dual = c.dual.as_ref().unwrap();
    let mut g = Graph::new(r, text, q)?;
    g.apply_abstract(&c.abstract_bank, r.encoder.book.as_deref());
    let raw = g.lower(&r.switch);
    let rows: Vec<_> = (0..text.len())
        .map(|i| g.enrich(&g.incoming(&raw, c.middle.as_ref(), i), i))
        .collect();
    let base: Vec<_> = rows.iter().map(|row| score(&c.upper, row)).collect();
    let masked: Vec<_> = rows
        .iter()
        .map(|row| independent::score_without_shortcuts(&c.upper, row).unwrap())
        .collect();
    let (query, sentences) = c.pack(r, &g, &rows);
    let first = dual.forward_passage(&base, &query, &sentences).3;
    let demands = g.compile(&c.upper);
    let mut cost = Cost::default();
    let (_, bottom) = sparse_read(r, &g, c.middle.as_ref(), &demands, &mut cost);
    let dispute = disputed_rows(r, &g, &chosen(&first), &demands, &bottom, &mut cost);
    let old = dual.with_relation_ports();
    let (q0, s0) = reread::Evidence::default().extend(&query, &sentences);
    let intact = View::freeze(&old, &base, q0.clone(), s0.clone());
    let masked = View::freeze(&old, &masked, q0.clone(), s0.clone());
    let normal = if dispute.contains(&true) {
        let add = reread::Detail::discover(
            r,
            text,
            q,
            &g,
            &c.abstract_bank,
            &dispute,
            &mut cost.close,
            None,
        )?;
        let (q1, s1) = add.extend(&query, &sentences);
        let m = c.detail.as_ref().unwrap().relations.as_ref().unwrap();
        let read = View::freeze(m, &base, q1, s1);
        if !chosen(&read.score(&Direction::default())).contains(&true)
            && chosen(&first).contains(&true)
        {
            View::freeze(&old, &base, q0, s0)
        } else {
            read
        }
    } else {
        View::freeze(&old, &base, q0, s0)
    };
    Ok(Frames {
        normal,
        intact,
        masked,
    })
}

fn maintains(old: &[bool], new: &[bool], t: &[bool]) -> bool {
    old.iter()
        .zip(new)
        .zip(t)
        .all(|((&a, &b), &target)| a != target || b == target)
}

fn train_direction(cases: &[(Frames, Vec<bool>)], project: bool, paired_only: bool) -> Direction {
    let assess = |d: &Direction| {
        let mut check = Check {
            lower: vec![],
            upper: vec![],
            loss: 0.,
        };
        for (frames, t) in cases {
            let s = frames.normal.score(d);
            check
                .upper
                .extend(chosen(&s).iter().zip(t).map(|(p, y)| p == y));
            for alt in [&frames.intact, &frames.masked] {
                let y = alt.score(d);
                check.loss += loss(&y, t);
            }
        }
        check
    };
    let mut d = Direction::default();
    let mut guard = assess(&d);
    let start = guard.loss;
    let mut learned = [0usize; 2];
    let mut seen = [0usize; 2];
    let mut paired = 0;
    for k in 0..2 {
        for (frames, truth) in cases {
            let source = if k == 0 {
                &frames.intact
            } else {
                &frames.masked
            };
            let y = source.score(&d);
            let bits = chosen(&y);
            if bits == *truth {
                continue;
            }
            seen[k] += 1;
            let positive = bits.iter().zip(truth).any(|(&p, &t)| !p && t);
            let negative = bits.iter().zip(truth).any(|(&p, &t)| p && !t);
            paired += usize::from(positive && negative);
            if paired_only && !(positive && negative) {
                continue;
            }
            let diff = source.contrast(&bits, truth, project);
            if paired_only && diff.remaining.contains(&0) {
                continue;
            }
            let contrast = diff.direction(1., -1.);
            if contrast.len() == 0 {
                continue;
            }
            let local = loss(&y, truth);
            known::backtrack(|rate| {
                let candidate = d.advance(&contrast, rate);
                let z = source.score(&candidate);
                if loss(&z, truth) >= local || !maintains(&bits, &chosen(&z), truth) {
                    return false;
                }
                let next = assess(&candidate);
                if !next.preserves(&guard) {
                    return false;
                }
                d = candidate;
                guard = next;
                learned[k] += 1;
                true
            });
        }
    }
    println!("方向学习 投影 {project} 限双侧 {paired_only} 观察 {seen:?} 双侧 {paired} 接受 {learned:?} 块 {} 损失 {start:.6} -> {:.6}",d.len(),guard.loss);
    d
}

fn pick_step(
    view: &View,
    truth: &[bool],
    base: &[f64],
    d: &Direction,
) -> (Vec<f64>, Vec<f64>, f64) {
    let bits = chosen(base);
    let mut best = base.to_vec();
    let mut best_rate = 0.;
    let fixed = view.score(d);
    for k in 0..10 {
        let rate = 0.5_f64.powi(k);
        let y = if k == 0 {
            fixed.clone()
        } else {
            view.score(&Direction::default().advance(d, rate))
        };
        if maintains(&bits, &chosen(&y), truth) && loss(&y, truth) + 1e-12 < loss(&best, truth) {
            best = y;
            best_rate = rate;
        }
    }
    (fixed, best, best_rate)
}

fn trial(view: &View, truth: &[bool], base: &[f64], d: Direction) -> Value {
    let (fixed, best, best_rate) = pick_step(view, truth, base, &d);
    json!({"blocks":d.len(),"full":fixed,"best":best,"rate":best_rate})
}

#[test]
#[ignore = "five-seed grade-1 paired contrast and blind transfer experiment"]
fn frozen_direction_experiment() -> Result<()> {
    experiment(false)
}

#[test]
#[ignore = "observe first errors before the live dual updates"]
fn early_direction_experiment() -> Result<()> {
    experiment(true)
}

fn experiment(early: bool) -> Result<()> {
    let seed = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let primer = lessons("primer/read")?;
    let mut first = Reader::learn_with_cross(
        &primer,
        &load("primer/train")?,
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
    let fit = || {
        Reader::learn_with_cross(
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
        )
    };
    let (r, stream) = if early {
        let (reader, stream) = early::capture(fit);
        (reader?, Some(stream))
    } else {
        (fit()?, None)
    };
    let before = HippocampusPrefix::capture(&r.memory);
    let cases = train
        .iter()
        .map(|[title, q, answer]| -> Result<_> {
            let text = &read[title];
            Ok((frames(&r, text, q)?, labels(text, answer)?))
        })
        .collect::<Result<Vec<_>>>()?;
    assert!(cases
        .iter()
        .all(|(f, t)| chosen(&f.normal.score(&Direction::default())) == *t));
    let output = Path::new(env!("CARGO_MANIFEST_DIR")).join(if early {
        "../outputs/early_direction"
    } else {
        "../outputs/relation_direction"
    });
    std::fs::create_dir_all(&output)?;
    let models = if let Some(stream) = stream {
        stream.finish(&cases, &train, &output.join(format!("{seed}.train.json")))?
    } else {
        vec![
            ("blind".to_string(), train_direction(&cases, true, false)),
            (
                "blind_plain".to_string(),
                train_direction(&cases, false, false),
            ),
            (
                "blind_paired".to_string(),
                train_direction(&cases, true, true),
            ),
            (
                "blind_paired_plain".to_string(),
                train_direction(&cases, false, true),
            ),
        ]
    };
    let unseen = lessons("new_read")?;
    let swap = lessons("life/check_read")?;
    let mut submissions = Vec::new();
    for (set, book, file) in [
        ("review", &read, "review"),
        ("transfer", &unseen, "transfer"),
        ("swap", &swap, "life/check"),
    ] {
        let qs = load::<2>(file)?;
        let normal = answer_all(&r, book, &qs)?;
        let mut sealed = Vec::new();
        for ([title, q], a) in qs.iter().zip(normal) {
            let text = &book[title];
            let v = frames(&r, text, q)?.normal;
            let raw = v.score(&Direction::default());
            let render = |s: &[f64]| {
                text.iter()
                    .zip(s)
                    .filter_map(|(t, &x)| (x > 0.5).then_some(t.as_str()))
                    .collect::<String>()
            };
            assert_eq!(render(&raw), a.answer, "baseline mismatch {q}");
            let scores: BTreeMap<_, _> = models
                .iter()
                .map(|(name, d)| (name.as_str(), v.score(d)))
                .collect();
            sealed.push((v, raw, scores));
        }
        submissions.push((set, book, qs, sealed));
    }
    let mut out = BufWriter::new(std::fs::File::create(output.join(format!("{seed}.jsonl")))?);
    for ((set, book, qs, sealed), keys) in submissions.into_iter().zip([
        load::<3>("teacher/review")?,
        load("teacher/transfer")?,
        load("life/teacher/check")?,
    ]) {
        assert_eq!(keys.len(), sealed.len());
        for (([title, q, gold], prompt), (v, y, scores)) in keys.iter().zip(qs).zip(sealed) {
            assert_eq!(prompt, [title.clone(), q.clone()]);
            let text = &book[title];
            let truth = labels(text, gold)?;
            let p = chosen(&y);
            let mut record = json!({"seed":seed,"set":set,"title":title,"q":q,"text":text,"truth":truth,
                "base":y});
            for (name, scores) in scores {
                record[name] = json!(scores);
            }
            if !early && p != truth {
                let diff = v.contrast(&p, &truth, true);
                let raw = v.contrast(&p, &truth, false);
                record["matches"] = json!(diff.matches);
                record["remaining"] = json!(diff.remaining);
                record["unprojected"] = json!(raw.remaining);
                for (name, d) in [
                    ("both", diff.direction(1., -1.)),
                    ("reverse", diff.direction(-1., 1.)),
                    ("positive", diff.direction(1., 0.)),
                    ("negative", diff.direction(0., -1.)),
                    ("plain", raw.direction(1., -1.)),
                ] {
                    record[name] = trial(&v, &truth, &y, d);
                }
            }
            writeln!(out, "{}", record)?;
        }
    }
    out.flush()?;
    before.verify(&r.memory)?;
    Ok(())
}
