//! Independent raw-text fixture and assertions. None of these labels enter the miner.
use crate::school_grade1::TextbookMemoryOrgan1;

use super::cohesion::{mine, Graph};
use super::controller::{report, Controller, Outcome};
use super::cross_domain::{classify, distance, share_attribute, Classification};

const LINES: &[&str] = &[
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
    let graph = Graph::build(&memory);
    let (rooms, splits) = mine(&graph);
    let controller = Controller::new(&graph, rooms);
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
        "[Sandbox] rooms={}, splits={}, links={}",
        controller.rooms.len(),
        splits,
        controller.link_count()
    );
    println!("[Sandbox same] {}", report(&graph, &local));
    println!("[Sandbox cross] {}", report(&graph, &cross));
    println!("[Sandbox drift] {}", report(&graph, &off));
    if !matches!(cross.outcome, Outcome::Closed) {
        for (i, r) in controller.rooms.iter().enumerate() {
            println!(
                "  [Sandbox room {i}] {:?}",
                r.members.iter().map(|&j| graph.name(j)).collect::<Vec<_>>()
            );
        }
        for id in [u, v, p] {
            println!(
                "  [Sandbox neighbors {}] {:?}",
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
    println!("[Sandbox verdict] same Δ={:.6}, cross Δ={:.6}, distinct rooms={separate}, concrete attribute={attribute:.1}",local_distance.delta,cross_distance.delta);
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
    let novel = controller.probe_with_context(&graph, "琼玛", w, &["橘子", "香蕉"]);
    let weak = controller.probe_with_context(&graph, "琼玛", w, &["香蕉", "香蕉"]);
    if graph.id("琼玛").is_some()
        || !matches!(novel.outcome, Outcome::Local)
        || !matches!(weak.outcome, Outcome::Unreachable)
    {
        return Err(
            "sandbox novel word could not be located, or reused a single context as two".into(),
        );
    }
    println!("[Sandbox] five checks passed; off-topic and constructed one-way drift blocked; OOV context located without insertion");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn independent_raw_text_separates_same_and_cross_domain() {
        super::run().unwrap();
    }
}
