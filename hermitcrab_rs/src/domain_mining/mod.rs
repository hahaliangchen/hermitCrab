//! Unsupervised mining of frozen school memory. All learned state is disposable.
pub(crate) mod cohesion;
pub(crate) mod controller;
pub(crate) mod cross_domain;
pub(crate) mod interlock;
pub(crate) mod lexicon;
pub(crate) mod sandbox;

use crate::school_grade4::{graduate_grade1_to_4, room_rotation};

use cohesion::{mine, Graph};
use controller::{loop_quality, report, Controller, Outcome};
use lexicon::{SelfMinedLexicon, TokenView};

pub(crate) fn run() -> Result<(), Box<dyn std::error::Error>> {
    let started = std::time::Instant::now();
    let mapping_error = cohesion::check_gradient();
    let rotation_error = room_rotation::check_bridge_gradient();
    println!("[DM gradients] mapping={mapping_error:.3e} rotation={rotation_error:.3e}");
    if ![mapping_error, rotation_error]
        .into_iter()
        .all(|e| e.is_finite() && e < 1e-7)
    {
        return Err("domain mining gradient gate failed".into());
    }
    let frozen = graduate_grade1_to_4(false)?;
    let snapshot = frozen.memory().clone();
    let memory = frozen.memory();
    {
        let before = Graph::build(memory);
        let controller = inspect(&before, "L1")?;
        println!("[DM L1 C14b] read-only comparison");
        frozen
            .compare_causality(|missing, known| controller.context_fit(&before, missing, known))?;
    }
    let texts = || memory.rooms.iter().map(|room| room.text.as_str());
    let lex = SelfMinedLexicon::mine(texts());
    let glue = lex.cohesion_only();
    {
        let view = TokenView::build(memory, &glue);
        glue.audit(&view);
        let graph = Graph::segmented(memory, &view);
        let controller = inspect(&graph, "L2")?;
        println!("[DM L2 C14b] read-only comparison");
        frozen
            .compare_causality(|missing, known| controller.context_fit(&graph, missing, known))?;
    }
    let view = TokenView::build(memory, &lex);
    lex.audit_paths(&view);
    view.discarded(memory, &lex);
    // Choose one corpus witness per contiguous stratum; prefer observable new boundaries.
    for i in 0..8 {
        let n = memory.rooms.len();
        let span = i * n / 8..(i + 1) * n / 8;
        if let Some(id) = span
            .clone()
            .find(|&id| {
                let text = &memory.rooms[id].text;
                let after = lex.segment(text);
                (12..=56).contains(&text.chars().count()) && after != glue.segment(text)
            })
            .or_else(|| {
                span.clone()
                    .find(|&id| memory.rooms[id].text.chars().count() >= 12)
            })
        {
            let text = &memory.rooms[id].text;
            println!("[DM resegment check] room #{id} {text}\n  original 2-gram={:?}\n  DM-02={:?}\n  DM-03={:?}",
                crate::school_grade1::tokenize_school_text(text), glue.segment(text), lex.segment(text));
        }
    }
    // This extra control has the same token view and room capacity as the dual graph.
    inspect(&Graph::macro_graph(memory, &view, &[]), "L2-syn")?;
    let paradigms = lex.paradigms(&view);
    let graph = Graph::macro_graph(memory, &view, &paradigms);
    let controller = inspect(&graph, "L2-Macro")?;
    println!("[DM L2-Macro C14b] read-only comparison");
    frozen.compare_causality(|missing, known| controller.context_fit(&graph, missing, known))?;
    let sandbox_result = sandbox::run();
    frozen.verify_mining(&snapshot)?;
    sandbox_result?;
    println!("[DM total] {:.3}s", started.elapsed().as_secs_f64());
    Ok(())
}

fn inspect(graph: &Graph<'_>, level: &str) -> Result<Controller, String> {
    let hub_words = graph
        .hubs
        .iter()
        .take(16)
        .map(|&i| format!("{}({})", graph.name(i), graph.df[i]))
        .collect::<Vec<_>>();
    println!("[DM {level} DF] {} rooms / {} tokens, {} eligible, {} hubs removed, {} strong edges; top DF hubs={hub_words:?}",
        graph.room_count, graph.names.len(), graph.eligible, graph.hubs.len(), graph.edges);
    let (rooms, splits) = mine(graph);
    if rooms.len() < 2 {
        return Err("full textbook mining did not produce multiple rooms".into());
    }
    let controller = Controller::new(graph, rooms);
    println!(
        "[DM {level} domains] rooms={}, V-splits={splits}, geometric candidates={}, SO(3) max={:.3e}",
        controller.rooms.len(),
        controller.link_count(),
        controller.rotation_error()
    );
    let mut pairs = (0, 0);
    let mut members = 0;
    let mut ranked = controller
        .rooms
        .iter()
        .enumerate()
        .map(|(i, room)| {
            let (good, total) = room.purity_counts(graph);
            pairs.0 += good;
            pairs.1 += total;
            members += room.members.len();
            (
                i,
                room,
                good as f64 / total.max(1) as f64,
                room.cohesion(graph),
            )
        })
        .collect::<Vec<_>>();
    println!(
        "[DM {level} purity] pairs={}/{} ratio={:.6} mean members={:.3}",
        pairs.0,
        pairs.1,
        pairs.0 as f64 / pairs.1.max(1) as f64,
        members as f64 / controller.rooms.len() as f64
    );
    let [syn, par, both] = graph.edge_sources;
    println!("[DM Macro domains] level={level} tokens={} rooms={} mean={:.3} purity={:.6} edges syn/par/both={syn}/{par}/{both} paradigmatic={:.3}% V-splits={splits}",
        graph.names.len(), controller.rooms.len(), members as f64 / controller.rooms.len() as f64,
        pairs.0 as f64 / pairs.1.max(1) as f64, 100.0 * (par + both) as f64 / graph.edges.max(1) as f64);
    ranked.sort_by(|a, b| {
        b.1.members
            .len()
            .cmp(&a.1.members.len())
            .then(b.2.total_cmp(&a.2))
            .then(b.3.total_cmp(&a.3))
            .then(a.0.cmp(&b.0))
    });
    for (i, room, purity, cohesion) in ranked.into_iter().take(20) {
        let mut top = room
            .members
            .iter()
            .map(|&id| (graph.name(id), room.central(graph, id)))
            .collect::<Vec<_>>();
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        let top = top
            .iter()
            .take(16)
            .map(|&(word, _)| word)
            .collect::<Vec<_>>()
            .join("/");
        println!(
            "[DM {level} domain #{i}] n={} cohesion={cohesion:.3} residual={:.3} purity={purity:.3} top={top}",
            room.members.len(),
            room.residual
        );
    }
    let mut stats = [0; 5];
    let mut blocked = 0;
    let mut injected = 0;
    let mut roundtrip_max = 0.0_f64;
    let mut top_cross = Vec::new();
    let mut top_same = Vec::new();
    for (u, v) in controller.examples(graph) {
        let outcome = controller.probe(graph, u, v);
        match outcome.outcome {
            Outcome::Local => {
                stats[0] += 1;
                let r = &controller.rooms[outcome.rooms[0]];
                if let Some(d) = cross_domain::distance(graph, (r, u), (r, v), &[], None) {
                    if d.delta < cross_domain::BOUNDARY {
                        top_same.push((d.delta, u, v, d));
                    }
                }
            }
            Outcome::Closed => {
                stats[outcome.rooms.len() - 1] += 1;
                roundtrip_max = roundtrip_max.max(outcome.return_error);
                if let Some(d) = &outcome.distance {
                    if cross_domain::classify(d) == cross_domain::Classification::CrossDomainBridge
                    {
                        top_cross.push((d.delta, u, v, report(graph, &outcome)));
                    }
                }
                let a = controller.rooms[outcome.rooms[0]].position(graph, u);
                let b = controller.rooms[*outcome.rooms.last().unwrap()].position(graph, v);
                if let (Some(a), Some(b), Some(r)) = (a, b, outcome.rotation) {
                    injected += 1;
                    blocked += usize::from(loop_quality(&r, a, b, 1.0, 0.0).0 == 0.0);
                }
            }
            Outcome::RejectedOpenLoop => stats[3] += 1,
            Outcome::Unreachable => stats[4] += 1,
        }
    }
    println!("[DM {level} paths] local={} closed-2={} closed-3={} rejected-open={} unreachable={} injected open blocked={blocked}/{injected}",stats[0],stats[1],stats[2],stats[3],stats[4]);
    println!("[DM {level} roundtrip] max={roundtrip_max:.3e}");
    if !(roundtrip_max < 1e-12 && controller.rotation_error() < 1e-12) {
        return Err("rotation or round-trip audit failed".into());
    }
    if blocked != injected {
        return Err("open semantic path escaped the loop gate".into());
    }
    top_cross.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    top_same.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for (_, u, v, trace) in top_cross.iter().take(10) {
        println!(
            "[DM {level} top cross] {} → {}: {trace}",
            graph.name(*u),
            graph.name(*v)
        );
    }
    let names = |ids: &[usize]| {
        ids.iter()
            .map(|&i| graph.name(i))
            .collect::<Vec<_>>()
            .join("/")
    };
    for (delta, u, v, d) in top_same.iter().take(10) {
        println!(
            "[DM {level} top same] {} ↔ {} Δ={delta:.3} [{}|{}] → [{}|{}]",
            graph.name(*u),
            graph.name(*v),
            names(&d.raw_left),
            names(&d.raw_right),
            names(&d.left),
            names(&d.right)
        );
    }
    Ok(controller)
}
