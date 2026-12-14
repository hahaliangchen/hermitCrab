//! Greedy, strictly descending, per-question oracle. No state crosses questions.
use super::*;
mod chain;
use independent::attenuation::cumulative::*;

const FACTORS: [f64; 10] = [0.95, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.01, 0.001];
const NO_CHANGE: Trial = (0, 0.);
struct Replay {
    low: Vec<Kernel>,
    mid: Vec<Kernel>,
    upper: Vec<Kernel>,
    dual: Dual,
    mid_ids: Vec<Vec<usize>>,
    upper_ids: Vec<Vec<usize>>,
}
struct Scratch {
    low: Vec<f64>,
    links: Vec<f64>,
    scores: Vec<f64>,
    alpha: Vec<f64>,
}
impl Scratch {
    fn new(n: usize) -> Self {
        Self {
            low: vec![1.; n + 1],
            links: vec![1.; n * n + 1],
            scores: vec![0.; n],
            alpha: vec![0.; n],
        }
    }
}
impl Replay {
    fn best_move(
        &self,
        w: &mut Scratch,
        truth: &[bool],
        weights: &[f64],
        factors: &[f64],
        loss: f64,
    ) -> Option<(usize, f64, f64)> {
        let mut next = None;
        let mut best = loss;
        for (id, &weight) in weights.iter().enumerate().skip(1) {
            if weight != 1. {
                continue;
            }
            for &factor in factors {
                let value = self.eval((id, factor - 1.), w, truth);
                assert!(value.is_finite());
                if value < best && loss - value > 1e-12 {
                    best = value;
                    next = Some((id, factor, best));
                }
            }
        }
        next
    }
    fn build(c: &Loop, r: &Reader, g: &Graph, ids: &[Ids], count: usize) -> Self {
        Self::with_feedback(c, r, g, ids, count, None)
    }
    fn with_feedback(
        c: &Loop,
        r: &Reader,
        g: &Graph,
        ids: &[Ids],
        count: usize,
        feedback: Option<&reread::Evidence>,
    ) -> Self {
        Self::instrumented(c, r, g, ids, count, feedback, &c.upper, None, None)
    }
    // Optional extra gate IDs exist only in the trace, not in the reader.
    fn instrumented(
        c: &Loop,
        r: &Reader,
        g: &Graph,
        ids: &[Ids],
        count: usize,
        feedback: Option<&reread::Evidence>,
        top: &Field,
        memory: Option<&[Vec<usize>]>,
        fresh: Option<usize>,
    ) -> Self {
        let n = g.rows.len();
        let mut low = Vec::new();
        let mut mid = Vec::new();
        let mut upper = Vec::new();
        let mut mid_ids = Vec::new();
        let mut upper_ids = Vec::new();
        let middle = c.middle.as_ref().unwrap();
        let book = r.encoder.book.as_deref().unwrap();
        let mut rows = Vec::new();
        let mut edge_ids = Vec::new();
        for (i, row) in g.rows.iter().enumerate() {
            let mut edges = vec![vec![]; row.len()];
            assert!(row.iter().all(|t| t.incoming.is_empty()));
            let original = &g.lower_rows()[i];
            for (a, b) in original.iter().zip(row) {
                assert!(b.grounded.starts_with(&a.grounded));
            }
            let mem = memory.map(|m| m[i].as_slice());
            low.push(field_kernel(
                &r.switch, original, &ids[i], &edges, count, mem,
            ));
            let full = g.enrich(&vec![1.; n], i);
            for l in &g.links[i] {
                edges[l.at].extend(l.sources.iter().map(|s| s + 1));
            }
            mid.push(field_kernel(middle, &full, &ids[i], &edges, count, mem));
            for k in edges.iter_mut().flatten() {
                *k += i * n;
            }
            upper.push(field_kernel(top, &full, &ids[i], &edges, count, mem));
            mid_ids.push(response_ids(middle, row, &ids[i], mem));
            upper_ids.push(response_ids(top, row, &ids[i], mem));
            rows.push(full);
            edge_ids.push(edges);
        }
        let additions = feedback.map(|e| e.additions(n));
        let dual = dual_kernels(
            if feedback.is_some() {
                c.detail.as_ref().unwrap().relations.as_ref().unwrap()
            } else {
                c.dual.as_ref().unwrap()
            },
            additions.as_ref(),
            fresh,
            &rows,
            ids,
            &edge_ids,
            count,
            |id| {
                c.abstract_bank
                    .room_meta
                    .get(&id)
                    .or_else(|| g.local_meta.get(&id))
                    .or_else(|| book.chunks.meta.get(&id))
                    .or_else(|| book.meta.get(&id))
            },
        );
        Self {
            low,
            mid,
            upper,
            dual,
            mid_ids,
            upper_ids,
        }
    }
    fn accept(&mut self, t: Trial) {
        for k in self
            .low
            .iter_mut()
            .chain(&mut self.mid)
            .chain(&mut self.upper)
            .chain(&mut self.dual.first)
        {
            k.accept(t);
        }
        for (_, _, k) in &mut self.dual.second {
            k.accept(t);
        }
    }
    fn eval(&self, t: Trial, w: &mut Scratch, truth: &[bool]) -> f64 {
        let n = truth.len();
        for (i, k) in self.low.iter().enumerate() {
            w.low[i + 1] = gain(k.score(t, &[]));
        }
        for root in 0..n {
            // Preserve the production exclusion of self-endorsement.
            let save = w.low[root + 1];
            w.low[root + 1] = 0.;
            for (i, k) in self.mid.iter().enumerate() {
                if i != root {
                    w.links[1 + root * n + i] = gain(k.score(t, &w.low));
                }
            }
            w.low[root + 1] = save;
            let v = self.upper[root].score(t, &w.links) + self.dual.first[root].score(t, &w.links);
            w.alpha[root] = relu2(v - self.dual.tau);
            w.scores[root] = v;
        }
        for (source, dest, k) in &self.dual.second {
            if w.alpha[*source] > 0. {
                w.scores[*dest] += w.alpha[*source] * k.score(t, &w.links);
            }
        }
        w.scores
            .iter()
            .zip(truth)
            .map(|(y, &target)| 0.5 * (y - f64::from(target)).powi(2))
            .sum()
    }
    fn answer(
        &self,
        r: &Reader,
        g: &Graph,
        text: &[String],
        q: &str,
        weights: &[f64],
        scores: &[f64],
        cache: &mut Submissions,
    ) -> Result<String> {
        let cycle = r.cycle.as_ref().unwrap();
        let demand = |f: &Field, i: usize| {
            let mut d = g.demand(f, i);
            let (k, map) = if std::ptr::eq(f, &cycle.upper) {
                (&self.upper[i], &self.upper_ids[i])
            } else {
                (&self.mid[i], &self.mid_ids[i])
            };
            d.base = k.base();
            for (response, _) in &mut d.terms {
                apply_response(response, map, weights);
            }
            d
        };
        resubmit(r, text, q, scores, demand, |i| self.low[i].base(), cache)
    }
}

fn addresses(g: &Graph) -> (Vec<Gate>, Vec<Ids>) {
    let mut gates = vec![];
    let mut seen = BTreeMap::new();
    let mut ids = Vec::new();
    for (i, row) in g.rows.iter().enumerate() {
        let mut id_row = Vec::new();
        let prefix = row.iter().position(|t| t.text == "？").unwrap() + 1;
        for (token, t) in row.iter().enumerate() {
            let side = (token >= prefix).then_some(i);
            let mut indices = Vec::new();
            for (k, &(slot, _)) in t.grounded.iter().enumerate() {
                let ordinal = t.grounded[..k].iter().filter(|(s, _)| *s == slot).count();
                let id = *seen.entry((side, token, slot, ordinal)).or_insert_with(|| {
                    gates.push(Gate {
                        row: side,
                        token,
                        slot,
                        ordinal,
                        factor: 1.,
                    });
                    gates.len()
                });
                indices.push(id);
            }
            id_row.push(indices);
        }
        ids.push(id_row);
    }
    (gates, ids)
}

fn inspect_path(
    out: &mut BufWriter<std::fs::File>,
    r: &Reader,
    set: &str,
    text: &[String],
    key: &[String; 3],
    attempt: &Attempt,
    factors: &[f64],
    trace: bool,
) -> Result<()> {
    assert!(factors.iter().all(|&f| f > 0. && f < 1.));
    let [title, q, gold] = key;
    let truth = labels(text, gold)?;
    let c = r.cycle.as_ref().unwrap();
    let mut g = Graph::new(r, text, q)?;
    let book = r.encoder.book.as_deref().unwrap();
    g.apply_abstract(&c.abstract_bank, Some(book));
    let (gates, ids) = addresses(&g);
    let n = gates.len() + 1;
    let mut weights = vec![1.; n];
    let mut model = Replay::build(c, r, &g, &ids, n);
    let mut cache = Submissions::default();
    let mut w = Scratch::new(text.len());
    let mut loss = model.eval(NO_CHANGE, &mut w, &truth);
    let baseline = loss;
    let original = w.scores.clone();
    let check = |y: &[f64], z: &[f64]| {
        assert!(
            y.iter().zip(z).all(|(a, b)| (a - b).abs() < 1e-9),
            "{q} {y:?} vs {z:?}"
        )
    };
    check(&w.scores, &replay(r, &g, gates[0]));
    assert_eq!(
        model.answer(r, &g, text, q, &weights, &w.scores, &mut cache)?,
        attempt.answer
    );
    let audit = |cache: &Submissions,
                 model: &Replay,
                 y: &[f64],
                 answer: &str|
     -> Result<serde_json::Value> {
        if !trace {
            return Ok(serde_json::Value::Null);
        }
        let mut info =
            c.detail
                .as_ref()
                .unwrap()
                .trace_disputes(r, text, q, y, &cache.disputed, answer)?;
        info["base"] = json!(cache.base);
        info["low"] = json!(model.low.iter().map(Kernel::base).collect::<Vec<_>>());
        info["pulled"] = json!(cache.pulled);
        Ok(info)
    };
    let initial_trace = audit(&cache, &model, &original, &attempt.answer)?;
    let mut steps = Vec::new();
    let mut tests = 0u64;
    loop {
        tests += ((n - 1 - steps.len()) * factors.len()) as u64;
        let Some((id, factor, best)) = model.best_move(&mut w, &truth, &weights, factors, loss)
        else {
            break;
        };
        let gate = Gate {
            factor,
            ..gates[id - 1]
        };
        weights[id] = factor;
        model.accept((id, factor - 1.));
        let value = model.eval(NO_CHANGE, &mut w, &truth);
        assert!(value < loss && (value - best).abs() < 1e-9);
        loss = value;
        let answer = model.answer(r, &g, text, q, &weights, &w.scores, &mut cache)?;
        if steps.is_empty() {
            check(&w.scores, &replay(r, &g, gate));
            assert_eq!(answer, submit(r, &g, text, q, gate, &w.scores)?);
        }
        let info = c
            .abstract_bank
            .room_meta
            .get(&gate.slot)
            .or_else(|| g.local_meta.get(&gate.slot))
            .or_else(|| book.chunks.meta.get(&gate.slot))
            .or_else(|| book.meta.get(&gate.slot));
        let word = &g.rows[gate.row.unwrap_or(0)][gate.token].text;
        steps.push(
            json!({"id":id,"row":gate.row,"token":gate.token,"word":word,"slot":gate.slot,
            "ordinal":gate.ordinal,"room":info.map(|m|&m.label),"factor":factor,
            "loss":loss,"scores":w.scores,"answer":answer}),
        );
    }
    // Check the endpoint in descending id order, independent of the search order.
    let mut reverse = Replay::build(c, r, &g, &ids, n);
    for id in (1..n).rev() {
        if weights[id] < 1. {
            reverse.accept((id, weights[id] - 1.));
        }
    }
    let mut end = Scratch::new(text.len());
    let end_loss = reverse.eval(NO_CHANGE, &mut end, &truth);
    assert!((loss - end_loss).abs() < 1e-9);
    model.eval(NO_CHANGE, &mut w, &truth);
    check(&end.scores, &w.scores);
    let answer = model.answer(r, &g, text, q, &weights, &w.scores, &mut cache)?;
    let final_trace = audit(&cache, &model, &w.scores, &answer)?;
    // Matched controls use the same passage and frozen model. The permutation
    // preserves the complete multiset of retentions (including untouched 1s).
    let mut rng = crate::math3d::FastRng::new(r.encoder.seed ^ n as u64);
    let mut shuffled = Vec::new();
    for _ in 0..10 {
        let mut shuffled_weights = weights.clone();
        for j in (2..n).rev() {
            shuffled_weights.swap(j, 1 + rng.next_u64() as usize % j);
        }
        let mut random = Replay::build(c, r, &g, &ids, n);
        for id in 1..n {
            if shuffled_weights[id] < 1. {
                random.accept((id, shuffled_weights[id] - 1.));
            }
        }
        let l = random.eval(NO_CHANGE, &mut w, &truth);
        let a = random.answer(r, &g, text, q, &shuffled_weights, &w.scores, &mut cache)?;
        shuffled.push(json!({"loss":l,"answer":a}));
    }
    let mut mild = Replay::build(c, r, &g, &ids, n);
    let mut mild_weights = vec![1.; n];
    let mut mild_loss = baseline;
    let mut mild_steps = Vec::new();
    while let Some((id, factor, best)) =
        mild.best_move(&mut w, &truth, &mild_weights, &FACTORS[..3], mild_loss)
    {
        mild_weights[id] = factor;
        mild.accept((id, factor - 1.));
        let value = mild.eval(NO_CHANGE, &mut w, &truth);
        assert!(value < mild_loss && (value - best).abs() < 1e-9);
        mild_loss = value;
        let a = mild.answer(r, &g, text, q, &mild_weights, &w.scores, &mut cache)?;
        mild_steps.push(json!({"id":id,"factor":factor,"loss":value,"answer":a,"scores":w.scores}));
    }
    writeln!(
        out,
        "{}",
        json!({"seed":r.encoder.seed,"set":set,"title":title,"q":q,"text":text,"truth":truth,
        "gold":gold,"answer":attempt.answer,"loss":baseline,"scores":original,"steps":steps,"tests":tests,"atoms":n-1,
        "floor":factors.last(),"initial_trace":initial_trace,"final_trace":final_trace,
        "mild":mild_steps,"shuffled":shuffled})
    )?;
    out.flush()?;
    Ok(())
}

#[test]
#[ignore = "post-grading cumulative nonzero attenuation scan"]
fn cumulative_relation_attenuation() -> Result<()> {
    run_probe("m1_cumulative", |out, r, set, text, key, a| {
        inspect_path(out, r, set, text, key, a, &FACTORS[..7], false)
    })
}

#[test]
#[ignore = "paired nonzero retention floors with independent reread traces"]
fn nonzero_floor_sweep() -> Result<()> {
    run_probe("m1_floor_sweep", |out, r, set, text, key, a| {
        for count in 7..=FACTORS.len() {
            inspect_path(out, r, set, text, key, a, &FACTORS[..count], true)?;
        }
        Ok(())
    })
}

// Post-grading only. Replay the archived intervention, never re-optimize
// against the new reader. The gated M1/M2 kernels remain in force.
#[test]
#[ignore = "requires historical outputs/m1_floor_sweep/<seed>.jsonl"]
fn frozen_feedback_endpoint() -> Result<()> {
    use serde_json::Value;
    let seed = std::env::var("HC_SEED").unwrap_or_else(|_| "31".into());
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../outputs/m1_floor_sweep")
        .join(format!("{seed}.jsonl"));
    let data = std::fs::read_to_string(path)?;
    let mut archived = data
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|v| v["floor"] == 0.001);
    run_probe("m1_mistakes_endpoint", |out, r, set, text, key, attempt| {
        let [title, q, gold] = key;
        let case = archived.next().unwrap();
        assert_eq!(case["title"], *title);
        assert_eq!(case["q"], *q);
        assert_eq!(case["answer"], attempt.answer);
        let c = r.cycle.as_ref().unwrap();
        let mut g = Graph::new(r, text, q)?;
        g.apply_abstract(&c.abstract_bank, r.encoder.book.as_deref());
        let (gates, ids) = addresses(&g);
        let mut model = Replay::build(c, r, &g, &ids, gates.len() + 1);
        let steps = case["steps"].as_array().unwrap();
        for step in steps {
            let id = step["id"].as_u64().unwrap() as usize;
            let factor = step["factor"].as_f64().unwrap();
            assert!(factor > 0. && factor < 1.);
            model.accept((id, factor - 1.));
        }
        let mut w = Scratch::new(text.len());
        let truth = labels(text, gold)?;
        model.eval(NO_CHANGE, &mut w, &truth);
        let expected: Vec<f64> =
            serde_json::from_value(steps.last().unwrap_or(&case)["scores"].clone())?;
        assert_eq!(expected.len(), w.scores.len());
        assert!(w
            .scores
            .iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() < 1e-9));
        let disputed: Vec<bool> = serde_json::from_value(case["final_trace"]["disputed"].clone())?;
        let evidence = reread::Detail::discover(
            r,
            text,
            q,
            &g,
            &c.abstract_bank,
            &disputed,
            &mut reread::Stats::default(),
            None,
        )?;
        let initial: Vec<_> = w.scores.iter().map(|&v| v > 0.5).collect();
        let active = disputed.contains(&true);
        let mut expanded =
            Replay::with_feedback(c, r, &g, &ids, gates.len() + 1, active.then_some(&evidence));
        for step in steps {
            let id = step["id"].as_u64().unwrap() as usize;
            let factor = step["factor"].as_f64().unwrap();
            expanded.accept((id, factor - 1.));
        }
        expanded.eval(NO_CHANGE, &mut w, &truth);
        assert!(w.scores.iter().all(|v| v.is_finite()));
        let mut accepted: Vec<_> = w.scores.iter().map(|&v| v > 0.5).collect();
        if !accepted.contains(&true) {
            accepted = initial.clone();
        }
        if !active
            || (evidence.is_empty()
                && c.detail
                    .as_ref()
                    .unwrap()
                    .relations
                    .as_ref()
                    .unwrap()
                    .mistakes
                    .is_empty())
        {
            assert_eq!(accepted, initial);
        }
        let old = &steps.last().unwrap_or(&case)["answer"];
        writeln!(
            out,
            "{}",
            json!({"set":set,"q":q,"initial":initial==truth,
            "legacy":old==gold,"feedback":accepted==truth, "changed":accepted!=initial})
        )?;
        Ok(())
    })?;
    assert!(archived.next().is_none());
    Ok(())
}
