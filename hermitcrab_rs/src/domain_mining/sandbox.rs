//! Independent raw-text fixture and assertions. None of these labels enter the miner.
use crate::school_grade1::TextbookMemoryOrgan1;

use super::cohesion::{mine, Graph};
use super::controller::{report, Controller, Outcome};
use super::cross_domain::{classify, distance, share_attribute, Classification};
use super::lexicon::{example, SelfMinedLexicon, TokenView};

pub(crate) const LINES: &[&str] = &[
    "果园清晨采摘：苹果、橘子、梨、香蕉，样品留作观察。",
    "把苹果、橘子、梨、香蕉放进果篮，观察样品。",
    "苹果、橘子、梨、香蕉是果园的样品，剥皮后尝尝酸甜。",
    "果园观察：苹果、橘子、梨、香蕉可剥皮吃，味道酸甜。",
    "苹果、橘子、梨、香蕉装进果篮，留下样品，剥皮后吃。",
    "果园里有橘子、梨、香蕉，酸甜可口。",
    "桌上摆着苹果、橘子、梨、香蕉，大家一起剥皮。",
    "样品架上有苹果、华为的手机、电脑，观察屏幕。",
    "观察苹果、华为的手机、电脑样品，检查电池。",
    "苹果、华为的手机、电脑作为样品展示，观察品牌和屏幕。",
    "苹果、华为的手机、电脑样品，要检查屏幕和电池。",
    "观察手机、电脑样品的屏幕，稍后给电池充电。",
    "华为展示手机、电脑、电池，介绍设备品牌。",
    "柜台陈列苹果的手机、电脑样品，电池正在充电。",
    "列车驶过隧道，行人站在桥边。",
    "列车穿过隧道，桥边的行人抬头看。",
    "桥边的行人等列车，远处可以看见隧道。",
    "列车经过隧道，桥边的行人观察车窗。",
];

pub(super) fn run() -> Result<(), String> {
    for line in LINES {
        if line.contains("橘子")
            && ["手机", "品牌", "屏幕", "电池", "充电"]
                .iter()
                .any(|w| line.contains(w))
        {
            return Err("sandbox leaked its held-out pair into training".into());
        }
    }
    let mut memory = TextbookMemoryOrgan1::new(0x444d);
    for line in LINES {
        memory.store_lesson_line(line);
    }
    let old = Graph::build(&memory);
    evaluate(&old, "L1", None)?;
    let mut lexicon = SelfMinedLexicon::mine(memory.rooms.iter().map(|r| r.text.as_str()));
    let view = TokenView::build(&memory, &lexicon);
    for i in [7, 8] {
        example("Sandbox resegmented", &lexicon, LINES[i]);
    }
    let core = [
        "苹果", "橘子", "香蕉", "果园", "剥皮", "酸甜", "华为", "手机", "电脑", "屏幕", "电池",
        "充电", "样品", "列车", "隧道",
    ];
    let missed = core
        .iter()
        .filter(|&&w| !view.ids.contains_key(w))
        .copied()
        .collect::<Vec<_>>();
    let fragments = ["的手", "为的", "脑样"]
        .into_iter()
        .filter(|&w| view.ids.contains_key(w))
        .collect::<Vec<_>>();
    println!(
        "[Sandbox Macro lexicon] core={}/{} missed={missed:?} surviving fragments={fragments:?}",
        core.len() - missed.len(),
        core.len()
    );
    let graph = Graph::macro_graph(&memory, &view, &lexicon.paradigms(&view));
    println!(
        "[Sandbox Macro edges] syn/par/both={:?}",
        graph.edge_sources
    );
    if !["的手", "为的", "脑样"]
        .iter()
        .all(|word| old.id(word).is_some())
    {
        return Err("sandbox legacy index did not reproduce its original fragments".into());
    }
    if !fragments.is_empty() || !missed.is_empty() {
        return Err("sandbox did not clean its held-out fragments or learn all core words".into());
    }
    evaluate(&graph, "L2-Macro", Some(&mut lexicon))
}

fn evaluate(
    graph: &Graph<'_>,
    level: &str,
    online: Option<&mut SelfMinedLexicon>,
) -> Result<(), String> {
    let (rooms, splits) = mine(graph);
    let controller = Controller::new(graph, rooms);
    let token = |word| {
        graph
            .id(word)
            .ok_or_else(|| format!("missing sandbox term {word}"))
    };
    let (u, v, p, w, drift) = (
        token("橘子")?,
        token("手机")?,
        token("苹果")?,
        token("梨")?,
        token("列车")?,
    );
    let local = controller.probe(&graph, u, w);
    let cross = controller.probe(&graph, u, v);
    let off = controller.probe(&graph, u, drift);
    println!(
        "[Sandbox {level}] rooms={}, splits={}, links={}",
        controller.rooms.len(),
        splits,
        controller.link_count()
    );
    println!("[Sandbox {level} same] {}", report(&graph, &local));
    println!("[Sandbox {level} cross] {}", report(&graph, &cross));
    println!("[Sandbox {level} drift] {}", report(&graph, &off));
    if !matches!(cross.outcome, Outcome::Closed) {
        for (i, r) in controller.rooms.iter().enumerate() {
            println!(
                "  [Sandbox {level} room {i}] {:?}",
                r.members.iter().map(|&j| graph.name(j)).collect::<Vec<_>>()
            );
        }
        for id in [u, v, p] {
            println!(
                "  [Sandbox {level} neighbors {}] {:?}",
                graph.name(id),
                graph.neighbors[id]
                    .iter()
                    .map(|&(j, w)| (graph.name(j), w))
                    .collect::<Vec<_>>()
            );
        }
    }
    if controller.rooms.len() < 2 || splits == 0 || !matches!(local.outcome, Outcome::Local) {
        return Err("sandbox did not separate the local relationship".into());
    }
    if !matches!(cross.outcome, Outcome::Closed)
        || cross.rooms.len() != 2
        || !cross.anchors.contains(&p)
    {
        return Err("sandbox missing two-hop closed apple bridge".into());
    }
    let local_room = &controller.rooms[local.rooms[0]];
    let local_distance = distance(&graph, (local_room, u), (local_room, w), &[p], None)
        .ok_or("empty same-domain neighborhood")?;
    let cross_distance = cross
        .distance
        .as_ref()
        .ok_or("empty cross-domain neighborhood")?;
    let class = classify(cross_distance);
    let separate = cross.rooms[0] != cross.rooms[1]
        && !controller
            .rooms
            .iter()
            .any(|r| r.members.contains(&u) && r.members.contains(&v));
    let attribute = share_attribute(&class, graph.affinity(u, token("剥皮")?));
    println!("[Sandbox {level} verdict] same Δ={:.6}, cross Δ={:.6}, distinct rooms={separate}, concrete attribute={attribute:.1}",local_distance.delta,cross_distance.delta);
    if classify(&local_distance) != Classification::SameDomain
        || class != Classification::CrossDomainBridge
        || !separate
        || attribute.to_bits() != 0
    {
        return Err("sandbox distance or attribute isolation failed".into());
    }
    if matches!(off.outcome, Outcome::Closed | Outcome::Local) {
        return Err("sandbox drift was incorrectly accepted".into());
    }
    // Hold geometry fixed and remove the semantic return evidence: a constructed one-way chain.
    let r = cross.rotation.unwrap();
    let a = controller.rooms[cross.rooms[0]]
        .position(&graph, u)
        .unwrap();
    let b = controller.rooms[cross.rooms[1]]
        .position(&graph, v)
        .unwrap();
    if super::controller::loop_quality(&r, a, b, 1.0, 0.0).0 != 0.0 {
        return Err("sandbox accepted one-way semantic evidence".into());
    }
    if !local_distance.delta.is_finite()
        || !cross_distance.delta.is_finite()
        || local_distance.delta > 0.15
        || cross_distance.delta < 0.85
    {
        return Err("sandbox measured deltas are not near their expected endpoints".into());
    }
    let mut query = "琼玛";
    if let Some(lexicon) = online {
        if lexicon.segment(query).len() != 2 || !lexicon.insert_online(query) {
            return Err("sandbox novel token did not start from character fallback".into());
        }
        let tokens = lexicon.segment(query);
        if tokens != [query] {
            return Err("sandbox token did not enter the live segmenter".into());
        }
        println!("[Sandbox {level} online] character fallback → {tokens:?}; closed-form location uses independent context");
        query = tokens[0];
    }
    let novel = controller.probe_with_context(graph, query, w, &["橘子", "香蕉"]);
    let weak = controller.probe_with_context(&graph, "琼玛", w, &["香蕉", "香蕉"]);
    if graph.id("琼玛").is_some()
        || !matches!(novel.outcome, Outcome::Local)
        || !matches!(weak.outcome, Outcome::Unreachable)
    {
        return Err(
            "sandbox novel word could not be located, or reused a single context as two".into(),
        );
    }
    println!("[Sandbox {level}] geometry/isolation checks passed; drift blocked; OOV context located without a graph write");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn independent_raw_text_separates_same_and_cross_domain() {
        super::run().unwrap();
    }
}
