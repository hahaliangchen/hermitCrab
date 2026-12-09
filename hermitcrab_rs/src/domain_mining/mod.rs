//! Unsupervised mining of frozen school memory. All learned state is disposable.
mod cohesion;
mod controller;
mod cross_domain;
mod sandbox;

use crate::school_grade4::{graduate_grade1_to_4, room_rotation};

use cohesion::{mine, Graph};
use controller::{loop_quality, report, Controller, Outcome};

pub(crate) fn run() -> Result<(), Box<dyn std::error::Error>> {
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
    let graph = Graph::build(frozen.memory());
    let hub_words = graph
        .hubs
        .iter()
        .take(16)
        .map(|&i| format!("{}({})", graph.name(i), graph.memory.df[i]))
        .collect::<Vec<_>>();
    println!("[DM DF] {} rooms / {} tokens, {} eligible, {} hubs removed, {} strong edges; top DF hubs={hub_words:?}",
        graph.memory.rooms.len(), graph.memory.id_to_word.len(), graph.eligible, graph.hubs.len(), graph.edges);
    let (rooms, splits) = mine(&graph);
    if rooms.len() < 2 {
        return Err("full textbook mining did not produce multiple rooms".into());
    }
    let controller = Controller::new(&graph, rooms);
    println!(
        "[DM domains] rooms={}, V-splits={splits}, geometric candidates={}",
        controller.rooms.len(),
        controller.link_count()
    );
    for (i, room) in controller.rooms.iter().enumerate() {
        let mut top = room
            .members
            .iter()
            .map(|&id| (graph.name(id), room.central(&graph, id)))
            .collect::<Vec<_>>();
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        let top = top
            .iter()
            .take(12)
            .map(|&(word, _)| word)
            .collect::<Vec<_>>()
            .join("/");
        println!(
            "[Domain #{i}] n={} cohesion={:.3} residual={:.3} top={top}",
            room.members.len(),
            room.cohesion(&graph),
            room.residual
        );
    }
    let mut stats = [0; 5];
    let mut blocked = 0;
    let mut injected = 0;
    let mut top_cross = Vec::new();
    let mut top_same = Vec::new();
    for (u, v) in controller.examples(&graph) {
        let outcome = controller.probe(&graph, u, v);
        match outcome.outcome {
            Outcome::Local => {
                stats[0] += 1;
                let r = &controller.rooms[outcome.rooms[0]];
                if let Some(d) = cross_domain::distance(&graph, (r, u), (r, v), &[], None) {
                    if d.delta < cross_domain::BOUNDARY {
                        top_same.push((d.delta, u, v, d));
                    }
                }
            }
            Outcome::Closed => {
                stats[outcome.rooms.len() - 1] += 1;
                if let Some(d) = &outcome.distance {
                    if cross_domain::classify(d) == cross_domain::Classification::CrossDomainBridge
                    {
                        top_cross.push((d.delta, u, v, report(&graph, &outcome)));
                    }
                }
                let a = controller.rooms[outcome.rooms[0]].position(&graph, u);
                let b = controller.rooms[*outcome.rooms.last().unwrap()].position(&graph, v);
                if let (Some(a), Some(b), Some(r)) = (a, b, outcome.rotation) {
                    injected += 1;
                    blocked += usize::from(loop_quality(&r, a, b, 1.0, 0.0).0 == 0.0);
                }
            }
            Outcome::RejectedOpenLoop => stats[3] += 1,
            Outcome::Unreachable => stats[4] += 1,
        }
    }
    println!("[DM paths] local={} closed-2={} closed-3={} rejected-open={} unreachable={} injected open blocked={blocked}/{injected}",stats[0],stats[1],stats[2],stats[3],stats[4]);
    if blocked != injected {
        return Err("open semantic path escaped the loop gate".into());
    }
    top_cross.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    top_same.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for (_, u, v, trace) in top_cross.iter().take(8) {
        println!(
            "[DM top cross] {} → {}: {trace}",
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
    for (delta, u, v, d) in top_same.iter().take(8) {
        println!(
            "[DM top same] {} ↔ {} Δ={delta:.3} [{}|{}] → [{}|{}]",
            graph.name(*u),
            graph.name(*v),
            names(&d.raw_left),
            names(&d.raw_right),
            names(&d.left),
            names(&d.right)
        );
    }
    frozen.compare_causality(|missing, known| controller.context_fit(&graph, missing, known))?;
    let sandbox_result = sandbox::run();
    frozen.verify_mining(&snapshot)?;
    sandbox_result?;
    Ok(())
}
