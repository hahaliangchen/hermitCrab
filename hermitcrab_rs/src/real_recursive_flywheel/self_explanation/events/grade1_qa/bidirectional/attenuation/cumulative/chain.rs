//! Test-only, label-free replay of the current reader. An experiment is a
//! change of operands in a disposable cache, never a change to trained state.
use super::*;
use independent::direction::chosen;
use serde_json::Value;

const HALF: f64 = 0.5;
const SETTLED: usize = 1;
const ABSTRACT: usize = 2;
const FIRST: usize = 4;
const RELAY: usize = 8;
const MEMORY: usize = 16;
const PRIVATE: usize = 32;

fn scale(mask: usize, flag: usize) -> f64 {
    if mask & flag != 0 {
        HALF
    } else {
        1.
    }
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-9, "replay {x} != native {y}");
    }
    assert_eq!(chosen(a), chosen(b));
}

// A layer value is a scalar at one sentence. Each directed edge is kept
// separately so opposing messages cannot be mistaken for an inactive relay.
#[derive(serde::Serialize)]
struct Pass {
    low: Vec<f64>,
    middle: Vec<Vec<f64>>,
    base: Vec<f64>,
    m1: Vec<f64>,
    y1: Vec<f64>,
    alpha: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    m2: Vec<f64>,
    y2: Vec<f64>,
}
fn layers(model: &Replay, t: Trial, mask: usize) -> Pass {
    let n = model.low.len();
    let low: Vec<_> = model.low.iter().map(|k| k.score(t, &[])).collect();
    let mut gains = vec![1.; n + 1];
    for i in 0..n {
        gains[i + 1] = gain(low[i]);
    }
    let mut links = vec![1.; n * n + 1];
    let mut middle = vec![vec![0.; n]; n];
    for root in 0..n {
        let saved = gains[root + 1];
        gains[root + 1] = 0.;
        for (i, k) in model.mid.iter().enumerate() {
            if i != root {
                let z = k.score(t, &gains);
                middle[root][i] = z;
                links[1 + root * n + i] = gain(z);
            }
        }
        gains[root + 1] = saved;
    }
    let base: Vec<_> = model.upper.iter().map(|k| k.score(t, &links)).collect();
    let m1: Vec<_> = model
        .dual
        .first
        .iter()
        .map(|k| scale(mask, FIRST) * k.score(t, &links))
        .collect();
    let y1: Vec<_> = base.iter().zip(&m1).map(|(b, m)| b + m).collect();
    let alpha: Vec<_> = y1.iter().map(|&x| relu2(x - model.dual.tau)).collect();
    let mut m2 = vec![0.; n];
    let mut edges = vec![];
    for (src, dst, k) in &model.dual.second {
        let amount = scale(mask, RELAY) * alpha[*src] * k.score(t, &links);
        m2[*dst] += amount;
        edges.push((*src, *dst, amount));
    }
    let y2 = y1.iter().zip(&m2).map(|(a, b)| a + b).collect();
    Pass {
        low,
        middle,
        base,
        m1,
        y1,
        alpha,
        edges,
        m2,
        y2,
    }
}

fn submitted<'a>(coarse: &'a [f64], revised: &'a [f64]) -> &'a [f64] {
    if revised.iter().any(|s| *s > 0.5) {
        revised
    } else {
        coarse
    }
}

fn delta(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

#[derive(Default)]
struct Index {
    facts: Vec<Value>,
    groups: Vec<usize>,
    memory: Vec<Vec<usize>>,
}

fn index(r: &Reader, g: &Graph, c: &Loop, gates: &[Gate], ev: &reread::Evidence) -> Index {
    let book = r.encoder.book.as_ref().unwrap();
    let info = |id| {
        c.abstract_bank
            .room_meta
            .get(&id)
            .or_else(|| g.local_meta.get(&id))
            .or_else(|| book.chunks.meta.get(&id))
            .or_else(|| book.meta.get(&id))
    };
    let mut out = Index::default();
    let mut overflow = BTreeMap::new();
    for a in gates {
        // A question occurrence can acquire a grounded relation only in
        // some candidate contexts. Only row zero owns the packed question.
        let occurrences: Vec<_> = g
            .rows
            .iter()
            .enumerate()
            .filter(|(i, _)| a.row.is_none() || a.row == Some(*i))
            .filter_map(|(i, row)| {
                row.get(a.token)?
                    .grounded
                    .iter()
                    .filter(|(slot, _)| *slot == a.slot)
                    .nth(a.ordinal)
                    .map(|(_, v)| (i, *v))
            })
            .collect();
        let (i, v) = occurrences[0];
        let tok = &g.rows[i][a.token];
        let room = info(a.slot);
        let label = room.map_or("?", |m| m.label.as_str());
        let channel = if a.row.is_some() || (i == 0 && tok.text != "？") {
            independent::frontier_channel_for_room(a.slot, room, &mut overflow)
        } else {
            None
        };
        let group = if label.starts_with("D#") || label.starts_with("旧D#") {
            SETTLED
        } else if c.abstract_bank.room_meta.contains_key(&a.slot) {
            ABSTRACT
        } else {
            0
        };
        out.groups.push(group);
        out.facts.push(
            json!({"kind":"ground","row":a.row,"token":a.token,"word":tok.text,
            "slot":a.slot,"ordinal":a.ordinal,"room":label,"vector":v,
            "occurrences":occurrences,"channel":channel.map(|x|x*2)}),
        );
    }
    // Memory hits can differ between rows even on a shared question.
    for (i, row) in g.rows.iter().enumerate() {
        let mut ids = vec![0; row.len()];
        for (j, t) in row.iter().enumerate() {
            if let Some((v, peer)) = t.memory {
                out.groups.push(MEMORY);
                ids[j] = out.groups.len();
                out.facts
                    .push(json!({"kind":"memory","row":i,"token":j,"word":t.text,
                    "peer":peer,"vector":v}));
            }
        }
        out.memory.push(ids);
    }
    for (row, start, end, slot, ordinal, ch, v) in ev.origins() {
        out.groups.push(0);
        out.facts
            .push(json!({"kind":"fresh","row":row,"start":start,"end":end,
            "slot":slot,"ordinal":ordinal,"channel":ch,"room":info(slot).map(|m|&m.label),
            "vector":v}));
    }
    out
}

struct Context<'a> {
    reader: &'a Reader,
    cycle: &'a Loop,
    graph: &'a Graph,
    top: &'a Field,
    ids: &'a [Ids],
    index: &'a Index,
    start: usize,
    text: &'a [String],
    question: &'a str,
}
impl Context<'_> {
    fn build(&self, ev: Option<&reread::Evidence>, mask: usize) -> Replay {
        let n = self.start + ev.map_or(0, |e| e.origins().len());
        let mut m = Replay::instrumented(
            self.cycle,
            self.reader,
            self.graph,
            self.ids,
            n,
            ev,
            self.top,
            Some(&self.index.memory),
            ev.map(|_| self.start),
        );
        for (i, group) in self.index.groups[..self.start - 1].iter().enumerate() {
            if mask & group != 0 {
                m.accept((i + 1, HALF - 1.));
            }
        }
        m
    }
    fn disputes(&self, m: &Replay, mask: usize, scores: &[f64]) -> Vec<bool> {
        let weights: Vec<_> = std::iter::once(1.)
            .chain(self.index.groups.iter().map(|&g| scale(mask, g)))
            .collect();
        let demand = |f: &Field, i: usize| {
            let mut d = self.graph.demand(f, i);
            let (k, map) = if std::ptr::eq(f, self.top) {
                (&m.upper[i], &m.upper_ids[i])
            } else {
                (&m.mid[i], &m.mid_ids[i])
            };
            d.base = k.base();
            for (response, _) in &mut d.terms {
                apply_response(response, map, &weights);
            }
            d
        };
        schedule_review(
            self.top,
            self.cycle.middle.as_ref().unwrap(),
            scores,
            demand,
            |i| m.low[i].base(),
        )
        .1
    }
    fn discover(&self, bits: &[bool]) -> Result<reread::Evidence> {
        if !bits.contains(&true) {
            return Ok(Default::default());
        }
        reread::Detail::discover(
            self.reader,
            self.text,
            self.question,
            self.graph,
            &self.cycle.abstract_bank,
            bits,
            &mut reread::Stats::default(),
            None,
        )
    }
    fn variants(
        &self,
        mask: usize,
        disputed: &[bool],
        fixed: &reread::Evidence,
        reference: &[f64],
        out: &mut Vec<Value>,
    ) -> Result<()> {
        let base = self.build(None, mask);
        let active = disputed.contains(&true);
        let revised = active.then(|| self.build(Some(fixed), mask));
        let mut cache = BTreeMap::new();
        for hop in [0, FIRST, RELAY, FIRST | RELAY] {
            let flags = mask | hop;
            let p = layers(&base, NO_CHANGE, flags);
            let f = revised.as_ref().map(|m| layers(m, NO_CHANGE, flags));
            let fixed_answer = f
                .as_ref()
                .map_or(p.y2.as_slice(), |r| submitted(&p.y2, &r.y2));
            let new = self.disputes(&base, mask, &p.y2);
            let dynamic = if new == disputed {
                fixed_answer.to_vec()
            } else if !new.contains(&true) {
                p.y2.clone()
            } else {
                if !cache.contains_key(&new) {
                    let ev = self.discover(&new)?;
                    cache.insert(new.clone(), self.build(Some(&ev), mask));
                }
                let answer = layers(&cache[&new], NO_CHANGE, flags);
                submitted(&p.y2, &answer.y2).to_vec()
            };
            if flags == 0 {
                assert_eq!(new, disputed);
                close(&dynamic, reference);
            }
            out.push(json!({"mask":flags,"first":p.y2,"disputed":new,"fixed":fixed_answer,"dynamic":dynamic}));
        }
        Ok(())
    }
}

// Same graph and same dispute decision. Independent controls for the newly
// discovered relations and the learned retention gates on pre-existing pairs.
fn controls(
    c: &Loop,
    main: &MainRead,
    coarse: &[f64],
    ev: &reread::Evidence,
    active: bool,
) -> Value {
    let expanded = c.detail.as_ref().unwrap().relations.as_ref().unwrap();
    let mut plain = expanded.clone();
    plain.mistakes = Default::default();
    let mut out = json!({});
    let empty = reread::Evidence::default();
    for (key, m, e) in [
        ("neither", &plain, &empty),
        ("new", &plain, ev),
        ("gate", expanded, &empty),
        ("both", expanded, ev),
    ] {
        let (q, ss) = e.extend(&main.1, &main.2);
        let y = m.forward_passage(&main.0, &q, &ss).3;
        assert_eq!(chosen(&y), m.predict_passage_folded(&main.0, &q, &ss));
        if key == "neither" {
            close(&y, coarse);
        }
        out[key] = json!(if active {
            submitted(coarse, &y)
        } else {
            coarse
        });
    }
    out
}

// Probe question A# operands present in a candidate context but absent in
// the first row used by pack_active_passage. Keep the entire original query.
fn local_query(
    ctx: &Context<'_>,
    main: &MainRead,
    demands: &[Demand<'_>],
    bottom: &[Option<f64>],
    fixed: &[bool],
    ev: &reread::Evidence,
    actual: &[f64],
) -> Result<Value> {
    let c = ctx.cycle;
    let mut extra = vec![independent::ActiveDVec::default(); main.2.len()];
    let first = &ctx.graph.rows[0];
    let mut n = 0;
    for (i, row) in ctx.graph.rows.iter().enumerate().skip(1) {
        for (j, tok) in row.iter().take_while(|t| t.text != "？").enumerate() {
            assert_eq!(first[j].text, tok.text);
            for (k, &(slot, v)) in tok.grounded.iter().enumerate() {
                let Some(meta) = c.abstract_bank.room_meta.get(&slot) else {
                    continue;
                };
                let existing = first[j].grounded.iter().filter(|(s, _)| *s == slot).count();
                if tok.grounded[..k].iter().filter(|(s, _)| *s == slot).count() < existing {
                    continue;
                }
                if let Some(ch @ 10..=13) =
                    independent::frontier_channel_for_room(slot, Some(meta), &mut BTreeMap::new())
                {
                    extra[i].push(ch, v);
                    n += 1;
                }
            }
        }
    }
    if n == 0 {
        return Ok(json!({"count":0,"fixed":actual,"dynamic":actual,"disputed":fixed}));
    }
    let init = c
        .dual
        .as_ref()
        .unwrap()
        .local_query_probe(&main.0, &main.1, &main.2, &extra);
    let reroute = disputed_rows(
        ctx.reader,
        ctx.graph,
        &chosen(&init),
        demands,
        bottom,
        &mut Cost::default(),
    );
    let lifted = reread::Evidence::default()
        .extend(&Default::default(), &extra)
        .1;
    let probe = |e: &reread::Evidence, active: bool| {
        if !active {
            return init.clone();
        }
        let (q, ss) = e.extend(&main.1, &main.2);
        let m = c.detail.as_ref().unwrap().relations.as_ref().unwrap();
        let reevaluated = m.local_query_probe(&main.0, &q, &ss, &lifted);
        submitted(&init, &reevaluated).to_vec()
    };
    let held = probe(ev, fixed.contains(&true));
    let updated = if reroute == fixed {
        held.clone()
    } else {
        probe(&ctx.discover(&reroute)?, reroute.contains(&true))
    };
    Ok(json!({"count":n,"fixed":held,"dynamic":updated,"disputed":reroute}))
}

fn trace(r: &Reader, text: &[String], q: &str, attempt: &Attempt) -> Result<Value> {
    let c = r.cycle.as_ref().unwrap();
    let opening = r.open(text);
    let mut g = Graph::with_view(r, text, q, opening.as_ref())?;
    g.apply_abstract(&c.abstract_bank, r.encoder.book.as_deref());
    let low = g.lower(&r.switch);
    let rows: Vec<_> = (0..text.len())
        .map(|i| g.enrich(&g.incoming(&low, c.middle.as_ref(), i), i))
        .collect();
    let base: Vec<_> = rows.iter().map(|s| score(&c.upper, s)).collect();
    let (query, ss) = c.pack(r, &g, &rows);
    let dual = c.dual.as_ref().unwrap();
    let (y1, alpha, m2, y2) = dual.forward_passage(&base, &query, &ss);
    let bits = chosen(&y2);
    assert_eq!(bits, dual.predict_passage_folded(&base, &query, &ss));
    let main = (base, query, ss);
    let demands = g.compile(&c.upper);
    let mut cost = Cost::default();
    let (sparse, bottom) = sparse_read(r, &g, c.middle.as_ref(), &demands, &mut cost);
    assert_eq!(sparse, chosen(&main.0));
    let disputed = disputed_rows(r, &g, &bits, &demands, &bottom, &mut cost);
    let active = disputed.contains(&true);
    let mut stats = reread::Stats::default();
    let ev = if active {
        reread::Detail::discover(
            r,
            text,
            q,
            &g,
            &c.abstract_bank,
            &disputed,
            &mut stats,
            None,
        )?
    } else {
        Default::default()
    };
    let (gates, ids) = addresses(&g);
    let mut index = index(r, &g, c, &gates, &ev);
    let mut position = BTreeMap::<(Option<usize>, usize), usize>::new();
    for fact in &mut index.facts {
        if let Some(channel) = fact["channel"].as_u64() {
            let row = fact["row"].as_u64().map(|v| v as usize);
            let k = position.entry((row, channel as usize)).or_default();
            fact["channel_index"] = json!(*k);
            *k += 1;
        }
    }
    let start = index.groups.len() + 1 - ev.origins().len();
    let ctx = Context {
        reader: r,
        cycle: c,
        graph: &g,
        top: &c.upper,
        ids: &ids,
        index: &index,
        start,
        text,
        question: q,
    };
    let raw = ctx.build(None, 0);
    let revised = active.then(|| ctx.build(Some(&ev), 0));
    let pre = layers(&raw, NO_CHANGE, 0);
    let post = layers(revised.as_ref().unwrap_or(&raw), NO_CHANGE, 0);
    close(&pre.low, &low);
    close(&pre.base, &main.0);
    close(&pre.y1, &y1);
    close(&pre.alpha, &alpha);
    close(&pre.m2, &m2);
    close(&pre.y2, &y2);
    for i in 0..text.len() {
        close(&pre.middle[i], &g.incoming(&low, c.middle.as_ref(), i));
    }
    let model = c.detail.as_ref().unwrap().relations.as_ref().unwrap();
    let (fq, fs) = ev.extend(&main.1, &main.2);
    if active {
        let (u, a, h, y) = model.forward_passage(&main.0, &fq, &fs);
        close(&post.y1, &u);
        close(&post.alpha, &a);
        close(&post.m2, &h);
        close(&post.y2, &y);
    }
    let actual = submitted(&pre.y2, &post.y2);
    let render = |y: &[f64]| {
        text.iter()
            .zip(y)
            .filter_map(|(t, &v)| (v > 0.5).then_some(t.as_str()))
            .collect::<String>()
    };
    assert_eq!(render(actual), attempt.answer, "submission {q}");
    let (original, candidate) = attempt.control.as_ref().unwrap();
    assert_eq!(&render(&pre.y2), original);
    assert_eq!(&render(&post.y2), candidate);
    let ab = controls(c, &main, &y2, &ev, active);
    close(
        actual,
        &serde_json::from_value::<Vec<f64>>(ab["both"].clone())?,
    );
    let wide = ctx.discover(&vec![true; text.len()])?;
    let (wq, ws) = wide.extend(&main.1, &main.2);
    let w = model.forward_passage(&main.0, &wq, &ws).3;
    let forced = submitted(&y2, &w);
    let mut variants = vec![];
    // All 2^6 retentions. Compile each upstream configuration only once,
    // then recompute the four combinations of first hop and relay.
    let private = half_private(&c.upper);
    let alternate = Context {
        top: &private,
        ..ctx
    };
    for mask in 0..64 {
        if mask & (FIRST | RELAY) == 0 {
            let selected = if mask & PRIVATE != 0 {
                &alternate
            } else {
                &ctx
            };
            selected.variants(mask, &disputed, &ev, actual, &mut variants)?;
        }
    }
    let local = local_query(&ctx, &main, &demands, &bottom, &disputed, &ev, actual)?;
    let bridge_audit = opening
        .as_ref()
        .map(|o| o.bridge_audit(r.encoder.book.as_ref().unwrap()));
    // Every intervention is independent, holds the original dispute scope
    // fixed and propagates all the way through both nonlinear hops.
    for (j, fact) in index.facts.iter_mut().enumerate() {
        let t = (j + 1, HALF - 1.);
        let before = (t.0 < start).then(|| layers(&raw, t, 0));
        let a = before.as_ref().unwrap_or(&pre);
        let after = revised.as_ref().map(|m| layers(m, t, 0));
        let b = after.as_ref().unwrap_or(a);
        let decision = submitted(&a.y2, &b.y2);
        fact["id"] = json!(j + 1);
        fact["delta"] = json!({"low":delta(&a.low,&pre.low),
            "base":delta(&a.base,&pre.base),"m1":delta(&b.m1,&post.m1),
            "alpha":delta(&b.alpha,&post.alpha),"m2":delta(&b.m2,&post.m2),
            "coarse":delta(&a.y2,&pre.y2),"candidate":delta(&b.y2,&post.y2),
            "submitted":delta(decision,actual)});
    }
    let bridges: Vec<_> = opening
        .iter()
        .flat_map(|v| &v.bridges)
        .map(|bridge| {
            let hits: Vec<_> = g
                .rows
                .iter()
                .enumerate()
                .flat_map(|(i, row)| {
                    row.iter().enumerate().filter_map(move |(j, t)| {
                        bridge
                            .transferred
                            .iter()
                            .any(|(word, v)| {
                                word == &t.text && t.grounded.contains(&(bridge.dst_slot, *v))
                            })
                            .then_some((i, j))
                    })
                })
                .collect();
            json!({"from":bridge.src_slot,"to":bridge.dst_slot,"anchor":bridge.anchor,
              "rotation":bridge.rotation,"offered":bridge.transferred.len(),"matches":hits})
        })
        .collect();
    let links: Vec<_> = g
        .links
        .iter()
        .map(|ls| ls.iter().map(|l| (l.at, &l.sources)).collect::<Vec<_>>())
        .collect();
    let read = g.reading.as_ref().map(|t| {
        json!({"visited":t.visited,"reopened":t.reopened,
        "reused":t.reused,"confirmed":t.confirmed,"tags":t.tags.len()})
    });
    let route = if active {
        model.audit_pairs(&fq, &fs, &post.alpha, true)
    } else {
        dual.audit_pairs(&main.1, &main.2, &pre.alpha, false)
    };
    let mut rep_cost = Cost::default();
    let repeated = c.answer(r, text, q, &mut rep_cost)?;
    if rep_cost.paused.is_some() {
        return Err(format!("unexpected paused exploration on repeat {q}").into());
    }
    assert_eq!(repeated, attempt.answer, "read-only repeat {q}");
    Ok(
        json!({"text":text,"coarse":pre,"candidate":post,"final":actual,"disputed":disputed,
        "direct":demands.iter().map(|x|x.base).collect::<Vec<_>>(),"pulled":bottom,
        "counts":stats.audit_counts(),"operands":index.facts,"links":links,"pairs":route,
        "bridge_audit":bridge_audit,"local_query":local,"read":read,"attached":g.attached,"previous":g.previous,"bridges":bridges,
        "rooms":g.local_meta.len(),"qk":opening.as_ref().map_or(0,|x|x.qk_rooms.len()),
        "intersection":[g.intersection.checked,g.intersection.closed,g.intersection.recovered,g.intersection.vetoed],
        "controls":ab,"forced":forced,"forced_atoms":wide.origins().len(),"variants":variants}),
    )
}

#[test]
#[ignore = "five-seed end-to-end relation audit, with train and exam kept apart"]
fn frozen_chain_audit() -> Result<()> {
    let seed: u64 = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../outputs/chain_audit");
    std::fs::create_dir_all(&folder)?;
    let (r, read, train, applied) = bridge_probe::trained_reader(seed)?;
    let before = HippocampusPrefix::capture(&r.memory);
    let unseen = lessons("new_read")?;
    let swap = lessons("life/check_read")?;
    let mut pending = Vec::new();
    let mut out = BufWriter::new(std::fs::File::create(folder.join(format!("{seed}.jsonl")))?);
    for (set, book, qs) in [
        (
            "train",
            &read,
            train
                .iter()
                .map(|[t, q, _]| [t.clone(), q.clone()])
                .collect::<Vec<_>>(),
        ),
        ("review", &read, load("review")?),
        ("transfer", &unseen, load("transfer")?),
        ("swap", &swap, load("life/check")?),
    ] {
        let answers = answer_all(&r, book, &qs)?;
        for ([title, q], a) in qs.iter().zip(&answers) {
            let mut data = trace(&r, &book[title], q, a)?;
            data["seed"] = json!(seed);
            data["set"] = json!(set);
            data["title"] = json!(title);
            data["q"] = json!(q);
            data["primer_splits"] = json!(applied);
            writeln!(out, "{}", data)?;
        }
        pending.push((book, qs));
    }
    out.flush()?;
    before.verify(&r.memory)?;
    // All scores, masks and interventions are sealed before reading any key.
    let mut labels_file =
        BufWriter::new(std::fs::File::create(folder.join(format!("{seed}.keys")))?);
    for ((book, qs), keys) in pending.into_iter().zip([
        train,
        load("teacher/review")?,
        load("teacher/transfer")?,
        load("life/teacher/check")?,
    ]) {
        assert_eq!(qs.len(), keys.len());
        for ([title, q], [t, question, gold]) in qs.into_iter().zip(keys) {
            assert_eq!((&title, &q), (&t, &question));
            writeln!(
                labels_file,
                "{}",
                json!([title, q, labels(&book[&title], &gold)?])
            )?;
        }
    }
    labels_file.flush()?;
    Ok(())
}

#[test]
fn unrelated_nodes_keep_full_weight_and_empty_candidate_falls_back() {
    assert_eq!(scale(SETTLED | FIRST, RELAY), 1.);
    assert!(scale(SETTLED | FIRST, FIRST) > 0.);
    assert_eq!(submitted(&[0.6, 0.2], &[0.5, 0.2]), &[0.6, 0.2]);
    assert_eq!(submitted(&[0.6, 0.2], &[0.4, 0.7]), &[0.4, 0.7]);
}
